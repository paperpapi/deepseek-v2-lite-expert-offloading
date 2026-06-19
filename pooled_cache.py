"""
动态滑动窗口卡槽池 — 15个路由槽 + 10个共享槽, 覆盖5层窗口
"""
import torch, time
from collections import OrderedDict

EXPERT_BYTES = 17311232  # 16.5 MB BF16 per expert

class PooledSlotCache:
    """滑动窗口专家缓存池 — 槽位动态分配给层, PCIe空闲时预载"""

    def __init__(self, model, num_slots=15, shared_slots=10, window=5,
                 capacity=3):
        self.model = model
        self.num_slots = num_slots
        self.shared_slots = shared_slots
        self.window = window
        self.capacity = capacity  # 每层最多占几个槽 (K)
        self.moe_start = 1
        self.moe_end = 27

        # ── 槽位数据 ──
        self.route_slots = []     # [{param_names: gpu_tensor}, ...]
        self.route_owner = {}     # slot_idx → (layer_idx, eid)
        self.route_free = []      # [slot_idx, ...]

        self.shared_slot_data = [] # [{param_names: gpu_tensor}, ...]
        self.shared_owner = {}     # slot_idx → layer_idx
        self.shared_free = []

        # ── 保险柜 (CPU备份) ──
        self._cpu_backup = {}      # (layer_idx, eid) → {name: cpu_tensor}
        self._shared_backup = {}   # layer_idx → {name: cpu_tensor}

        # ── 预取独立流 ──
        self._prefetch_stream = torch.cuda.Stream()

        # ── 预取状态 ──
        self._prediction = {}       # 当前 token 的 gate 输出
        self._prediction_prev = {}  # 上一 token 的 gate 输出 (用于预取)
        self._fallback_ids = {}  # layer_idx → set(eids)  fallback专家
        self._compute_slots = {}    # layer_idx → set(slot_idx)  本层计算槽
        self._protected_slots = {} # layer_idx → set(slot_idx)  跨token保留的命中槽

        # ── 统计 ──
        self.hit_count = 0
        self.miss_count = 0
        self._pcie_rx = 0
        self._pcie_tx = 0
        self._pcie_wait = 0.0
        self._total_load_time = 0.0

        self._init_slots()
        self._init_shared_slots()
        self._offload_all()

    def _init_slots(self):
        """预分配路由槽 GPU 张量"""
        layer0 = self.model.model.layers[1].mlp
        template = layer0.experts[0]
        for i in range(self.num_slots):
            slot = {}
            for name, p in template.named_parameters():
                slot[name] = torch.empty(p.shape, dtype=torch.bfloat16,
                                         device='cuda:0')
            self.route_slots.append(slot)
            self.route_free.append(i)

    def _init_shared_slots(self):
        """预分配共享槽 GPU 张量"""
        layer0 = self.model.model.layers[1].mlp
        template = layer0.shared_experts
        for i in range(self.shared_slots):
            slot = {}
            for name, p in template.named_parameters():
                slot[name] = torch.empty(p.shape, dtype=torch.bfloat16,
                                         device='cuda:0')
            self.shared_slot_data.append(slot)
            self.shared_free.append(i)

    def _offload_all(self):
        """确保路由专家在 CPU 上，共享专家保持 GPU 不变。"""
        from accelerate.hooks import remove_hook_from_module
        n = 0
        for i in range(self.moe_start, self.moe_end):
            mlp = self.model.model.layers[i].mlp
            # routed experts → CPU
            for eid, expert in enumerate(mlp.experts):
                for sub_name, sub_mod in expert.named_modules():
                    if hasattr(sub_mod, '_hf_hook') and sub_mod._hf_hook is not None:
                        remove_hook_from_module(sub_mod); n += 1
                if hasattr(expert, '_hf_hook') and expert._hf_hook is not None:
                    remove_hook_from_module(expert); n += 1
                try:
                    p = next(expert.parameters())
                    if p.device.type == 'cuda':
                        expert.to('cpu'); n += 1
                except StopIteration: pass
        # shared experts → CPU only if managed by shared slots
        if self.shared_slots > 0:
            for i in range(self.moe_start, self.moe_end):
                mlp = self.model.model.layers[i].mlp
                if hasattr(mlp, 'shared_experts') and mlp.shared_experts is not None:
                    try:
                        p = next(mlp.shared_experts.parameters())
                        if p.device.type == 'cuda':
                            mlp.shared_experts.to('cpu')
                            n += 1
                    except StopIteration:
                        pass
        if n:
            print(f"  Released {n} hooks / GPU→CPU offloads")

    # ══════════════════════════════════════════════════════
    # 保险柜
    # ══════════════════════════════════════════════════════
    def _backup_routed(self, layer_idx, eid):
        key = (layer_idx, eid)
        if key in self._cpu_backup:
            return
        expert = self.model.model.layers[layer_idx].mlp.experts[eid]
        self._cpu_backup[key] = {
            name: p.data.cpu().clone()
            for name, p in expert.named_parameters()
        }

    def _backup_shared(self, layer_idx):
        if layer_idx in self._shared_backup:
            return
        sh = self.model.model.layers[layer_idx].mlp.shared_experts
        self._shared_backup[layer_idx] = {
            name: p.data.cpu().clone()
            for name, p in sh.named_parameters()
        }

    # ══════════════════════════════════════════════════════
    # 路由槽管理
    # ══════════════════════════════════════════════════════
    def _acquire_route_slot(self):
        if self.route_free:
            return self.route_free.pop()
        return None

    def _release_route_slot(self, slot_idx, layer_idx, eid):
        """释放槽位: 恢复旧专家到 CPU 备份, 断开 p.data 对槽 tensor 的引用。"""
        key = (layer_idx, eid)
        if key in self._cpu_backup:
            expert = self.model.model.layers[layer_idx].mlp.experts[eid]
            b = self._cpu_backup[key]
            for name, p in expert.named_parameters():
                p.data = b[name]  # 恢复 CPU 引用, 旧 GPU tensor 释放
        del self.route_owner[slot_idx]
        self.route_free.append(slot_idx)

    def _load_routed_to_slot(self, slot_idx, layer_idx, eid, stream=None):
        """将专家从CPU备份加载到槽位"""
        slot = self.route_slots[slot_idx]
        backup = self._cpu_backup[(layer_idx, eid)]
        expert = self.model.model.layers[layer_idx].mlp.experts[eid]
        if stream is not None:
            with torch.cuda.stream(stream):
                for name, slot_tensor in slot.items():
                    slot_tensor.copy_(backup[name], non_blocking=True)
        else:
            for name, slot_tensor in slot.items():
                slot_tensor.copy_(backup[name], non_blocking=True)
        expert.load_state_dict(slot, strict=False, assign=True)
        nbytes = sum(t.numel() * t.element_size() for t in slot.values())
        self.route_owner[slot_idx] = (layer_idx, eid)
        self._pcie_rx += nbytes
        return nbytes

    # ══════════════════════════════════════════════════════
    # 共享槽管理
    # ══════════════════════════════════════════════════════
    def _acquire_shared_slot(self):
        if self.shared_free:
            return self.shared_free.pop()
        return None

    def _release_shared_slot(self, slot_idx):
        if slot_idx in self.shared_owner:
            layer_idx = self.shared_owner.pop(slot_idx)
            # 恢复原层共享专家到 CPU，防止下轮误判为"已在 GPU"
            sh = self.model.model.layers[layer_idx].mlp.shared_experts
            backup = self._shared_backup.get(layer_idx, {})
            if backup:
                for name, p in sh.named_parameters():
                    if name in backup:
                        p.data = backup[name]
        self.shared_free.append(slot_idx)

    def _load_shared_to_slot(self, slot_idx, layer_idx):
        slot = self.shared_slot_data[slot_idx]
        backup = self._shared_backup[layer_idx]
        sh = self.model.model.layers[layer_idx].mlp.shared_experts
        for name, st in slot.items():
            st.copy_(backup[name], non_blocking=True)
        sh.load_state_dict(slot, strict=False, assign=True)
        nbytes = sum(t.numel() * t.element_size() for t in slot.values())
        self.shared_owner[slot_idx] = layer_idx
        self._pcie_rx += nbytes
        return nbytes

    # ══════════════════════════════════════════════════════
    def on_layer_done(self, layer_idx):
        """moe_infer 后: 释放本层所有槽, 为滑动窗口腾出空间."""
        for sidx in list(self.route_owner.keys()):
            l, e = self.route_owner[sidx]
            if l == layer_idx:
                self._release_route_slot(sidx, l, e)
        self._cleanup_fallback(layer_idx)

    def _cleanup_fallback(self, layer_idx):
        if layer_idx not in self._fallback_ids: return
        mlp = self.model.model.layers[layer_idx].mlp
        for eid in list(self._fallback_ids[layer_idx]):
            b = self._cpu_backup.get((layer_idx, eid), {})
            if b:
                for n, p in mlp.experts[eid].named_parameters():
                    if n in b: p.data = b[n]
        del self._fallback_ids[layer_idx]

    def evict_all_fallback(self):
        """恢复所有层 fallback 专家到 CPU, 释放GPU显存。"""
        for i in range(self.moe_start, self.moe_end):
            mlp = self.model.model.layers[i].mlp
            if not hasattr(mlp, 'experts'):
                continue
            for eid in range(len(mlp.experts)):
                expert = mlp.experts[eid]
                try:
                    p = next(expert.parameters())
                except StopIteration:
                    continue
                if p.device.type == 'cuda':
                    b = self._cpu_backup.get((i, eid), {})
                    if b:
                        for n, param in expert.named_parameters():
                            if n in b: param.data = b[n]
        torch.cuda.empty_cache()

    # 核心: ensure_layer
    # ══════════════════════════════════════════════════════
    def ensure_layer(self, layer_idx, active_eids):
        """每层6槽(3预测+3工作), 算完全清, 预载后4层预测"""
        t0 = time.perf_counter()
        # 新 token: 保存上一 token 的 gate 输出
        if layer_idx == self.moe_start:
            self._prediction_prev = self._prediction
            self._prediction = {}
            # L1 cold-start fix: 用上一 token 的 L1 gate 预取, 避免 L1 永远 miss
            if self.moe_start in self._prediction_prev:
                for eid in self._prediction_prev[self.moe_start][:self.capacity]:
                    if not self.route_free:
                        break
                    self._backup_routed(self.moe_start, eid)
                    s = self._acquire_route_slot()
                    if s:
                        self._load_routed_to_slot(s, self.moe_start, eid,
                                                  stream=self._prefetch_stream)
        needed = set(active_eids)
        mlp = self.model.model.layers[layer_idx].mlp

        # ── 0. 清理上一层 ──
        prev = layer_idx - 1
        if prev >= self.moe_start:
            for sidx in list(self.route_owner.keys()):
                l, e = self.route_owner[sidx]
                if l == prev:
                    self._release_route_slot(sidx, l, e)
            self._cleanup_fallback(prev)

        # ── 0.5. 同步预取流 ──
        self._prefetch_stream.synchronize()

        # ── 1. 预测命中检查 ──
        pred_hits = {}
        for sidx in list(self.route_owner.keys()):
            l, e = self.route_owner[sidx]
            if l == layer_idx and e in needed:
                pred_hits[e] = sidx
                self.hit_count += 1
            elif l == layer_idx and e not in needed:
                self._release_route_slot(sidx, l, e)

        # ── 2. 加载 miss ──
        to_load = needed - set(pred_hits.keys())
        for eid in to_load:
            self._backup_routed(layer_idx, eid)
            sidx = self._acquire_route_slot()
            if sidx is not None:
                self._load_routed_to_slot(sidx, layer_idx, eid)
                self.miss_count += 1
            else:
                mlp.experts[eid].to('cuda:0', dtype=torch.bfloat16)
                self._fallback_ids.setdefault(layer_idx, set()).add(eid)
                self.miss_count += 1

        torch.cuda.synchronize()

        # ── 3. 共享专家: 按需加载到共享槽 (shared_slots>0 时) ──
        if self.shared_slots > 0 and hasattr(mlp, 'shared_experts') and mlp.shared_experts is not None:
            self._backup_shared(layer_idx)
            # 清理上一层的共享槽
            for sidx in list(self.shared_owner.keys()):
                if self.shared_owner[sidx] == prev:
                    self._release_shared_slot(sidx)
            # 加载当前层的共享专家
            p = next(mlp.shared_experts.parameters(), None)
            if p is not None and p.device.type != 'cuda':
                sidx = self._acquire_shared_slot()
                if sidx is not None:
                    self._load_shared_to_slot(sidx, layer_idx)
                else:
                    # 抢最远层的共享槽
                    v = max(self.shared_owner.keys(),
                           key=lambda k: abs(self.shared_owner[k] - layer_idx))
                    self._release_shared_slot(v)
                    self._load_shared_to_slot(v, layer_idx)

        # ── 4. 记录 gate 输出 (只记录 decode, prefill 的 20+ 专家不可用于预测) ──
        if len(active_eids) <= self.capacity * 2:  # decode: ≤6 专家; prefill: 20+ 专家
            self._prediction[layer_idx] = list(active_eids)

        # ── 5. 滑动窗口预取: 维护 layer_idx+1 到 furthest+1 的预取覆盖 ──
        # 不贪心一次抢光槽, 而是每次推进一格——前面层释放的槽给后面层用
        pred_src = self._prediction_prev
        furthest = layer_idx
        for l, e in self.route_owner.values():
            if l > furthest:
                furthest = l
        want = 3  # 往前看3层
        for target in range(max(furthest + 1, layer_idx + 1),
                           min(self.moe_end, layer_idx + want + 1)):
            if not self.route_free:
                break
            if target not in pred_src:
                continue
            for eid in pred_src[target][:self.capacity]:
                if not self.route_free:
                    break
                if any(l == target and e == eid for l, e in self.route_owner.values()):
                    continue
                self._backup_routed(target, eid)
                s = self._acquire_route_slot()
                if s:
                    self._load_routed_to_slot(s, target, eid,
                                              stream=self._prefetch_stream)

        # ── 6. 不清理 (下一层 Step 0 清理) ──

        elapsed = time.perf_counter() - t0
        self._total_load_time += elapsed
        return elapsed

    def _prefetch_window(self, current_layer):
        """PCIe 空闲时预载窗口内层的专家 (基于上一token的预测)"""
        for ahead in range(1, self.window + 1):
            target = current_layer + ahead
            if target >= self.moe_end:
                target = self.moe_start + (target - self.moe_end)
                if target >= self.moe_end:
                    continue
            if target in self._preloaded:
                continue
            pred = self._prediction.get(target, set())
            if not pred:
                continue
            # 预取前 capacity 个
            for eid in list(pred)[:self.capacity]:
                self._backup_routed(target, eid)
                sidx = self._acquire_route_slot()
                if sidx is None:
                    return  # 槽满了
                self._load_routed_to_slot(sidx, target, eid)
            self._preloaded.add(target)

    def _restore_expert(self, layer_idx, eid):
        """恢复专家到 CPU 备份 (释放所有绑定的槽)"""
        key = (layer_idx, eid)
        if key not in self._cpu_backup:
            return
        expert = self.model.model.layers[layer_idx].mlp.experts[eid]
        backup = self._cpu_backup[key]
        for name, p in expert.named_parameters():
            p.data = backup[name]

    def evict_all(self):
        """清理所有非当前窗口的槽位"""
        for sidx in list(self.route_owner.keys()):
            l, e = self.route_owner[sidx]
            self._release_route_slot(sidx, l, e)
        for sidx in list(self.shared_owner.keys()):
            self._release_shared_slot(sidx)
        self._preloaded.clear()

    # ══════════════════════════════════════════════════════
    # 统计
    # ══════════════════════════════════════════════════════
    def ensure_experts(self, layer_idx, expert_ids):
        """兼容 ExpertCache API — 委托到 ensure_layer"""
        return self.ensure_layer(layer_idx, expert_ids)

    def get_stats(self):
        total = self.hit_count + self.miss_count
        return {
            "total_hits": self.hit_count, "total_misses": self.miss_count,
            "hit_rate": round(self.hit_count / total, 4) if total else 0,
            "total_load_time_s": round(self._total_load_time, 3),
            "pcie_rx_mb": round(self._pcie_rx / (1024*1024), 1),
            "pcie_tx_mb": round(self._pcie_tx / (1024*1024), 1),
            "pcie_wait_s": round(self._pcie_wait, 4),
            "num_slots": self.num_slots,
            "shared_slots": self.shared_slots,
        }

    def reset_stats(self):
        self.hit_count = 0; self.miss_count = 0
        self._pcie_rx = 0; self._pcie_tx = 0; self._pcie_wait = 0.0
        self._total_load_time = 0.0
