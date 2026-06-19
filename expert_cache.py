"""
ExpertCache — MoE 专家 LRU 缓存 (v3)
=====================================
Phase 3 Route B: 局部接管 accelerate 的专家管理。
批量加载 + CUDA Stream 异步传输，减少同步延迟。
每个 DeepseekV2MLP 专家 ≈ 8.65M params ≈ 17.3 MB BF16。
"""
import torch
import time
from collections import OrderedDict
from typing import Optional


# ═══════════════════════════════════════════════════════════════
# Route B: 从 accelerate 手里接管专家模块
# ═══════════════════════════════════════════════════════════════

def release_experts_from_accelerate(model, moe_start=1):
    """摘掉所有路由专家模块及其子模块上的 accelerate hook，materialize meta 参数到 CPU。

    accelerate 的 hook 挂在两个层级:
      - 专家模块 (DeepseekV2MLP): offload=False, 只管设备对齐
      - 子模块 (gate_proj/up_proj/down_proj Linear): offload=True, weights_map 含权重数据

    递归遍历每个专家的子模块，从 offload=True 的 hook 中 materialize 参数到 CPU 后摘钩。

    调用时机: AutoModelForCausalLM.from_pretrained(..., device_map="auto") 之后。
    调用后: 专家及其子模块恢复为普通 PyTorch nn.Module，可被 ExpertCache 安全管理。

    Returns: (n_removed, n_materialized)
    """
    from accelerate.hooks import remove_hook_from_module
    from accelerate.utils import set_module_tensor_to_device

    n_removed = 0
    n_materialized = 0

    for i, layer in enumerate(model.model.layers):
        if i < moe_start:
            continue
        if not hasattr(layer.mlp, 'experts'):
            continue

        for eid, expert in enumerate(layer.mlp.experts):
            # ── 递归处理所有子模块 (gate_proj, up_proj, down_proj) ──
            for sub_name, sub_mod in expert.named_modules():
                if not hasattr(sub_mod, '_hf_hook') or sub_mod._hf_hook is None:
                    continue

                hook = sub_mod._hf_hook

                # 对于 offload=True 的 hook: 先从 weights_map materialize meta 参数到 CPU
                if hook.offload:
                    wm = hook.weights_map
                    if wm is not None:
                        for p_name, param in sub_mod.named_parameters(recurse=False):
                            if param.device.type != 'meta':
                                continue
                            try:
                                value = wm[p_name]
                                if hasattr(value, 'to'):
                                    value = value.to('cpu')
                                set_module_tensor_to_device(
                                    sub_mod, p_name, 'cpu', value=value)
                                n_materialized += 1
                            except (KeyError, RuntimeError, TypeError):
                                pass

                # 摘掉子模块 hook (不管 offload 状态，全部摘)
                remove_hook_from_module(sub_mod)
                n_removed += 1

            # ── 摘掉专家本身的 hook ──
            if hasattr(expert, '_hf_hook') and expert._hf_hook is not None:
                remove_hook_from_module(expert)
                n_removed += 1

    print(f"  Released {n_removed} hooks from expert modules "
          f"({n_materialized} params meta→CPU)")
    return n_removed, n_materialized


# ═══════════════════════════════════════════════════════════════
# 共享槽池: N 个 GPU 槽位跨 26 层复用——省显存, 靠预取补命中率
# ═══════════════════════════════════════════════════════════════
class SharedSlotPool:
    """全局 GPU 槽池, 所有层共享。"""

    def __init__(self, model, num_slots):
        layer0 = model.model.layers[1].mlp
        template = layer0.experts[0]
        self.slots = []        # [{param_name: gpu_tensor}, ...]
        self.free = []         # [slot_idx, ...]
        self.owner = {}        # slot_idx → (layer_idx, eid)
        for i in range(num_slots):
            slot = {}
            for name, p in template.named_parameters():
                slot[name] = torch.empty(p.shape, dtype=torch.bfloat16, device='cuda:0')
            self.slots.append(slot)
            self.free.append(i)

    def acquire(self):
        if not self.free:
            return None
        return self.free.pop()

    def release(self, slot_idx):
        self.owner.pop(slot_idx, None)
        self.free.append(slot_idx)


class ExpertCache:
    """单层专家的 LRU 缓存，支持批量加载。"""

    def __init__(self, capacity: int = 8, per_submodule: bool = False,
                 use_fixed_slots: bool = False,
                 slot_pool: SharedSlotPool = None, layer_idx: int = None):
        self.capacity = capacity
        self.per_submodule = per_submodule
        self.use_fixed_slots = use_fixed_slots
        self.slot_pool = slot_pool        # 共享槽池 (None=每层独立固定槽)
        self.layer_idx = layer_idx         # 层索引, 用于池的 owner 追踪
        self._cache: OrderedDict[int, None] = OrderedDict()
        self._gpu_experts: set[int] = set()
        self._cpu_backup: dict[int, dict] = {}
        # 固定卡槽 (slot_pool=None 时使用)
        self._slots_initialized = False
        self._free_slots: list[int] = []
        self._slot_data: list[dict] = []
        self._expert_slot: dict[int, int] = {}
        self._my_slots: set[int] = set()   # 从池里借的槽索引
        # PCIe 统计
        self._pcie_rx_bytes = 0
        self._pcie_tx_bytes = 0
        self._pcie_wait_s = 0.0
        self.hit_count = 0
        self.miss_count = 0
        self._total_load_time_s = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hit_count + self.miss_count
        return self.hit_count / total if total > 0 else 0.0

    def _backup_expert(self, expert_module, eid):
        """保险柜: 首次加载前克隆 CPU 参数 (CPU内部, 不走PCIe)。"""
        if eid in self._cpu_backup:
            return
        expert = expert_module[eid]
        backup = {}
        for name, p in expert.named_parameters():
            backup[name] = p.data.cpu().clone()
        self._cpu_backup[eid] = backup

    def _restore_from_backup(self, expert, eid):
        """从保险柜恢复 CPU 参数引用，旧的 GPU tensor 自动释放。"""
        if eid not in self._cpu_backup:
            expert.to("cpu", non_blocking=True)
            return
        for name, p in expert.named_parameters():
            p.data = self._cpu_backup[eid][name]  # 替换为CPU副本, GPU tensor引用归零

    # ── 槽位管理 (V7本地槽 / V9共享池) ───────────────────────
    def _init_slots(self, expert_module):
        """预分配本地槽位 (共享池模式不需要——池已在外部初始化)。"""
        if self.slot_pool is not None:
            return  # 用共享池, 跳过本地初始化
        if self._slots_initialized:
            return
        template = expert_module[0]
        for i in range(self.capacity):
            slot = {}
            for name, p in template.named_parameters():
                slot[name] = torch.empty(p.shape, dtype=torch.bfloat16, device="cuda:0")
            self._slot_data.append(slot)
            self._free_slots.append(i)
        self._slots_initialized = True

    def _acquire_slot(self):
        """获取空闲槽: 共享池有 → 借; 否则从本地拿。"""
        if self.slot_pool is not None:
            idx = self.slot_pool.acquire()
            if idx is not None:
                self._my_slots.add(idx)
            return idx
        return self._free_slots.pop() if self._free_slots else None

    def _release_slot(self, idx):
        """归还槽: 共享池 → 还; 本地 → 放回free列表。"""
        if self.slot_pool is not None:
            self.slot_pool.release(idx)
            self._my_slots.discard(idx)
        else:
            self._free_slots.append(idx)

    def _get_slot_data(self, slot_idx):
        """获取槽位的 GPU tensor dict。"""
        if self.slot_pool is not None:
            return self.slot_pool.slots[slot_idx]
        return self._slot_data[slot_idx]

    def evict_all_fallback(self, expert_module):
        """Prefill 后: 恢复 fallback 专家到 CPU。"""
        fallback_ids = [eid for eid in self._gpu_experts
                        if eid not in self._expert_slot]
        for eid in fallback_ids:
            self._restore_from_backup(expert_module[eid], eid)
            self._gpu_experts.discard(eid)

    def release_all_slots(self, expert_module):
        """V9: 释放本层所有借用的槽, 归还到共享池。V7: no-op。"""
        if self.slot_pool is None:
            return
        # 恢复槽位里的专家到 CPU
        for eid in list(self._expert_slot.keys()):
            self._restore_from_backup(expert_module[eid], eid)
            slot_idx = self._expert_slot.pop(eid)
            self._release_slot(slot_idx)
            self._gpu_experts.discard(eid)
        # 恢复 fallback 专家
        self.evict_all_fallback(expert_module)

    def _load_to_slot(self, expert, eid, stream=None):
        """从保险柜 CPU 备份拷贝到槽位 GPU tensor。stream!=None → 异步偷跑。"""
        slot_idx = self._expert_slot[eid]
        slot = self._get_slot_data(slot_idx)
        backup = self._cpu_backup[eid]
        nbytes = 0
        if stream is not None:
            with torch.cuda.stream(stream):
                for name, p in expert.named_parameters():
                    slot[name].copy_(backup[name], non_blocking=True)
        else:
            for name, p in expert.named_parameters():
                slot[name].copy_(backup[name], non_blocking=True)
        # 参数绑定 (Python操作, 不依赖copy完成)
        for name, p in expert.named_parameters():
            p.data = slot[name]
            nbytes += backup[name].numel() * backup[name].element_size()
        if self.slot_pool is not None:
            self.slot_pool.owner[slot_idx] = (self.layer_idx, eid)
        self._pcie_rx_bytes += nbytes

    def _load_fallback(self, expert, eid, expert_module):
        """无空槽时回退: prefill 溢出用 .to('cuda') 临时分配。"""
        nbytes = sum(p.numel() * p.element_size() for p in expert.parameters())
        if self.per_submodule:
            for sub in [expert.gate_proj, expert.up_proj, expert.down_proj]:
                sub.to("cuda:0", non_blocking=True, dtype=torch.bfloat16)
        else:
            expert.to("cuda:0", non_blocking=True, dtype=torch.bfloat16)
        self._pcie_rx_bytes += nbytes

    # ── ensure_batch ──────────────────────────────────────────
    def ensure_batch(self, expert_ids: list[int], expert_module,
                     stream: Optional[torch.cuda.Stream] = None) -> float:
        """批量确保专家在 GPU 上。

        - 缓存内的专家通过 LRU 管理
        - 超出容量的专家临时加载到 GPU，不加入缓存（prefill 阶段可能激活 >8 个专家）
        - meta-tensor 专家由 accelerate 管理，跳过
        """
        unique_ids = list(set(expert_ids))

        # ── 扫描实际设备: 检测 accelerate 已 materialize 的专家 ──
        cached = []
        needs_load = []
        for eid in unique_ids:
            if eid in self._gpu_experts:
                cached.append(eid)
                continue
            # 检查实际设备
            try:
                p = next(expert_module[eid].parameters())
            except StopIteration:
                continue
            if p.device.type == 'cuda':
                # accelerate 已 materialize，但我们没追踪到
                self._gpu_experts.add(eid)
                cached.append(eid)
            elif p.device.type == 'meta':
                pass  # accelerate disk-offloaded, 跳过
            else:
                needs_load.append(eid)

        self.hit_count += len(cached)
        self.miss_count += len(needs_load)

        # ── 清理临时专家 ──
        temp_to_evict = [eid for eid in self._gpu_experts
                         if eid not in self._cache and eid not in unique_ids]
        for eid in temp_to_evict:
            self._restore_from_backup(expert_module[eid], eid)
            if (self.use_fixed_slots or self.slot_pool is not None) and eid in self._expert_slot:
                self._release_slot(self._expert_slot.pop(eid))
            self._gpu_experts.discard(eid)

        if not needs_load:
            for eid in unique_ids:
                if eid in self._cache:
                    self._cache.move_to_end(eid)
            return 0.0

        t0 = time.perf_counter()

        # 淘汰旧专家 — 但不能淘汰当前激活列表里的 (否则 forward 会失败)
        can_add = self.capacity - len(self._cache)
        if len(needs_load) > can_add and len(self._cache) > 0:
            need_evict = min(len(needs_load) - can_add, len(self._cache))
            # 从最旧的开始，跳过当前需要的专家
            evicted = 0
            for _ in range(len(self._cache)):
                if evicted >= need_evict:
                    break
                oldest_id, _ = next(iter(self._cache.items()))
                if oldest_id in unique_ids:
                    # 当前需要的专家不能淘汰，移到队尾保护
                    self._cache.move_to_end(oldest_id)
                    continue
                self._cache.popitem(last=False)
                self._restore_from_backup(expert_module[oldest_id], oldest_id)
                if (self.use_fixed_slots or self.slot_pool is not None) and oldest_id in self._expert_slot:
                    self._release_slot(self._expert_slot.pop(oldest_id))
                self._gpu_experts.discard(oldest_id)
                evicted += 1

        # 将需要加载的专家分为两组：可缓存的和临时的
        can_add = self.capacity - len(self._cache)
        cache_these = needs_load[:can_add]
        temp_these = needs_load[can_add:]  # 超出容量，临时加载

        # ── 保险柜: 首次加载的专家, 克隆 CPU 副本 ──
        for eid in needs_load:
            self._backup_expert(expert_module, eid)

        # ── 槽位懒初始化 (固定槽 or 共享池) ──
        if (self.use_fixed_slots or self.slot_pool is not None) and not self._slots_initialized:
            self._init_slots(expert_module)
            self._slots_initialized = True

        # ── 同步点 ──
        t_sync = time.perf_counter()
        torch.cuda.synchronize()
        self._pcie_wait_s += time.perf_counter() - t_sync

        # ── 加载到 GPU ──
        for eid in needs_load:
            expert = expert_module[eid]
            if self.use_fixed_slots or self.slot_pool is not None:
                # 槽位路径 (固定槽 or 共享池): 获取槽 → copy_() → 绑定参数
                if eid not in self._expert_slot:
                    slot_idx = self._acquire_slot()
                    if slot_idx is not None:
                        self._expert_slot[eid] = slot_idx
                if eid in self._expert_slot:
                    self._load_to_slot(expert, eid)
                else:
                    # 无空槽 (prefill 专家 > K): 回退到临时分配
                    self._load_fallback(expert, eid, expert_module)
            elif self.per_submodule:
                for sub in [expert.gate_proj, expert.up_proj, expert.down_proj]:
                    sub.to("cuda:0", non_blocking=True, dtype=torch.bfloat16)
            else:
                expert.to("cuda:0", non_blocking=True, dtype=torch.bfloat16)

        # 只将 cache_these 加入缓存
        for eid in cache_these:
            self._cache[eid] = None
            self._gpu_experts.add(eid)
        for eid in unique_ids:
            if eid in self._cache:
                self._cache.move_to_end(eid)

        # 把临时专家也加入 _gpu_experts（但不加入缓存，用完需手动清理）
        self._gpu_experts.update(temp_these)

        elapsed = time.perf_counter() - t0
        self._total_load_time_s += elapsed
        return elapsed

    def prefetch_async(self, expert_ids: list[int], expert_module,
                       stream: torch.cuda.Stream) -> float:
        """异步预取专家 —— 不记录命中/未命中，不阻塞。"""
        needs = [eid for eid in expert_ids if eid not in self._gpu_experts]
        if not needs:
            return 0.0

        t0 = time.perf_counter()
        can_add = self.capacity - len(self._cache)
        if len(needs) > can_add and len(self._cache) > 0:
            for _ in range(min(len(needs) - can_add, len(self._cache))):
                oldest_id, _ = self._cache.popitem(last=False)
                self._gpu_experts.discard(oldest_id)
        needs = needs[:self.capacity - len(self._cache)]

        with torch.cuda.stream(stream):
            for eid in needs:
                expert_module[eid].to("cuda:0", non_blocking=True, dtype=torch.bfloat16)

        for eid in needs:
            self._cache[eid] = None
            self._gpu_experts.add(eid)
        return time.perf_counter() - t0

    def get_stats(self) -> dict:
        return {
            "hit_count": self.hit_count, "miss_count": self.miss_count,
            "hit_rate": round(self.hit_rate, 4),
            "cache_size": len(self._cache), "capacity": self.capacity,
            "total_load_time_s": round(self._total_load_time_s, 3),
            "pcie_rx_mb": round(self._pcie_rx_bytes / (1024*1024), 2),
            "pcie_tx_mb": round(self._pcie_tx_bytes / (1024*1024), 2),
            "pcie_wait_s": round(self._pcie_wait_s, 4),
        }


class GlobalExpertManager:
    """管理所有 MoE 层的专家缓存。支持 V7 每层固定槽 和 V9 共享槽池。"""

    def __init__(self, model, cache_capacity=8, moe_start=1, moe_end=27,
                 skip_offload=False, per_submodule=False, use_fixed_slots=False,
                 use_shared_pool=False, num_shared_slots=15):
        self.model = model
        self.capacity = cache_capacity
        self.moe_start = moe_start
        self.moe_end = moe_end
        self.use_shared_pool = use_shared_pool
        # 共享槽池 (V9): 所有层共用
        self.slot_pool = None
        if use_shared_pool:
            self.slot_pool = SharedSlotPool(model, num_shared_slots)
        # 创建每层缓存
        self.caches = {}
        for i in range(moe_start, moe_end):
            self.caches[i] = ExpertCache(
                cache_capacity, per_submodule=per_submodule,
                use_fixed_slots=use_fixed_slots,
                slot_pool=self.slot_pool, layer_idx=i)
        self._prefetch_stream = torch.cuda.Stream()
        # 预取预测 (V9)
        self._prediction = {}       # 当前 token 的 gate 输出 {layer: [eid...]}
        self._prediction_prev = {}  # 上一 token 的 gate 输出 (用于预取)
        if not skip_offload:
            self._offload_all()

    def _offload_all(self):
        n_offloaded = 0
        n_meta = 0
        n_cpu = 0
        for i in range(self.moe_start, len(self.model.model.layers)):
            mlp = self.model.model.layers[i].mlp
            if not hasattr(mlp, 'experts'):
                continue  # skip dense layers
            n_experts = len(mlp.experts)
            for eid in range(n_experts):
                expert = mlp.experts[eid]
                try:
                    p = next(expert.parameters())
                except StopIteration:
                    continue
                if p.device.type == 'meta':
                    n_meta += 1
                    continue  # disk-offloaded by accelerate, skip
                elif p.device.type == 'cpu':
                    n_cpu += 1
                    continue  # already on CPU
                # On GPU → offload to CPU
                expert.to("cpu")
                n_offloaded += 1
        print(f"  Expert device map: {n_offloaded} GPU→CPU, {n_cpu} already CPU, "
              f"{n_meta} meta (disk-offloaded, skipped)")

    def evict_all_fallback(self):
        """Prefill 后调用: 清理所有层的 fallback 分配。"""
        for layer_idx in self.caches:
            mlp = self.model.model.layers[layer_idx].mlp
            if hasattr(mlp, 'experts'):
                self.caches[layer_idx].evict_all_fallback(mlp.experts)

    def on_layer_done(self, layer_idx: int):
        """V9: 当前层计算完毕, 归还所有借用的槽到共享池。V7: no-op。"""
        if not self.use_shared_pool:
            return
        if layer_idx not in self.caches:
            return
        experts = self.model.model.layers[layer_idx].mlp.experts
        self.caches[layer_idx].release_all_slots(experts)

    def ensure_experts(self, layer_idx: int, expert_ids: list[int]) -> float:
        """V7: 加载指定层专家。V9: 预取 + 加载。返回耗时（秒）。"""
        if layer_idx not in self.caches:
            return 0.0
        cache = self.caches[layer_idx]
        experts = self.model.model.layers[layer_idx].mlp.experts

        # ── V9 新 token 开始: 交换预测 ──
        if self.use_shared_pool and layer_idx == self.moe_start:
            self._prediction_prev = self._prediction
            self._prediction = {}

        # ── V9 预取: 当前层+下一层同步加载 ──
        if self.use_shared_pool and self._prediction_prev:
            prefetch_k = max(1, self.capacity // 2)
            for ahead in range(2):  # 0=当前层, 1=下一层
                target = layer_idx + ahead
                if target >= self.moe_end:
                    break
                if target not in self._prediction_prev:
                    continue
                tc = self.caches[target]
                te = self.model.model.layers[target].mlp.experts
                for eid in self._prediction_prev[target][:prefetch_k]:
                    if eid in tc._gpu_experts:
                        continue
                    tc._backup_expert(te, eid)
                    slot_idx = tc._acquire_slot()
                    if slot_idx is None:
                        break
                    tc._expert_slot[eid] = slot_idx
                    tc._load_to_slot(te[eid], eid)
                    tc._gpu_experts.add(eid)
                    tc._cache[eid] = None
                if not self.slot_pool.free:
                    break

        # ── 加载 (V7和V9共用) ──
        result = cache.ensure_batch(expert_ids, experts)

        # ── V9: 记录 decode gate 用于下一 token 预测 ──
        if self.use_shared_pool and len(expert_ids) <= self.capacity * 2:
            self._prediction[layer_idx] = list(expert_ids)

        return result

    def prefetch_async(self, layer_idx: int, expert_ids: list[int]) -> float:
        """异步预取（不阻塞当前计算）。"""
        if layer_idx not in self.caches:
            return 0.0
        experts = self.model.model.layers[layer_idx].mlp.experts
        return self.caches[layer_idx].prefetch_async(
            expert_ids, experts, self._prefetch_stream
        )

    def sync_prefetch(self):
        """等待异步预取完成。"""
        self._prefetch_stream.synchronize()

    def get_stats(self) -> dict:
        hits = sum(c.hit_count for c in self.caches.values())
        misses = sum(c.miss_count for c in self.caches.values())
        total_load = sum(c._total_load_time_s for c in self.caches.values())
        hit_rate = hits / (hits + misses) if (hits + misses) > 0 else 0
        pcie_rx = sum(c._pcie_rx_bytes for c in self.caches.values()) / (1024*1024)
        pcie_tx = sum(c._pcie_tx_bytes for c in self.caches.values()) / (1024*1024)
        pcie_wait = sum(c._pcie_wait_s for c in self.caches.values())
        return {
            "total_hits": hits, "total_misses": misses,
            "hit_rate": round(hit_rate, 4),
            "total_load_time_s": round(total_load, 3),
            "capacity_per_layer": self.capacity,
            "pcie_rx_mb": round(pcie_rx, 1),    # CPU→GPU 总量
            "pcie_tx_mb": round(pcie_tx, 1),    # GPU→CPU 总量
            "pcie_wait_s": round(pcie_wait, 4), # sync 等待时间
        }

    def reset_stats(self):
        for c in self.caches.values():
            c.hit_count = 0; c.miss_count = 0; c._total_load_time_s = 0.0
            c._pcie_rx_bytes = 0; c._pcie_tx_bytes = 0; c._pcie_wait_s = 0.0
        # V9: 清预测, 避免跨 prompt 污染
        self._prediction = {}
        self._prediction_prev = {}
