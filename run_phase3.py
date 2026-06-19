"""
Phase 3: 实际专家卸载 — Gate-First 拆分 + 同层保留上一token专家
================================================================
基于 Phase 2 发现:
  1. 跨层独立 → 不做跨层预取
  2. 同层相邻token重叠 1.77/6 (29.5%) → 保留上一token同层专家
  3. Prefill/Decode 时序相关性一致 → 两阶段同策略
  4. 简化策略: K=6, 保留上一token的6个专家, 命中率~30%

对比:
  Phase 1 Baseline: 2.55 tok/s, 0.376 s/tok TPOT (device_map='auto')
  Phase 3 Offload:   Gate-First + ExpertCache K=6
"""
import argparse, json, os, sys, time, threading
from collections import defaultdict
from datetime import datetime

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch, pynvml, psutil
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# ── Import Phase 2/3 modules ──────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from expert_cache import GlobalExpertManager
from pooled_cache import PooledSlotCache

# ── Config ─────────────────────────────────────────────────
MODEL_NAME = "deepseek-ai/DeepSeek-V2-Lite"
CACHE_DIR = "J:/models"
OUTPUT_DIR = "J:/models/phase3/results"
SNAPSHOT = None

PROMPTS = [
    ("G1-北京高校", "北京大学在哪个城市？"),
    ("G1-北京高校", "北大有哪些著名的特色专业？"),
    ("G1-北京高校", "北京还有哪些其他的好大学？"),
    ("G2-Python", "用 Python 如何读取一个 CSV 文件？"),
    ("G2-Python", "如何处理 CSV 中的缺失值？"),
    ("G2-Python", "Python 还有什么其他常用的数据处理库？"),
    ("G3-巴黎", "法国的首都是哪里？"),
    ("G3-巴黎", "巴黎有哪些必去的旅游景点？"),
    ("G3-巴黎", "去巴黎旅游什么季节最合适？"),
    ("G4-健康", "每天走一万步对身体有什么好处？"),
    ("G4-健康", "除了走路，还有哪些适合上班族的运动？"),
    ("G4-健康", "运动后应该怎么补充营养？"),
    ("G5-历史", "秦始皇统一六国是在哪一年？"),
    ("G5-历史", "秦始皇还做了哪些对后世影响深远的事？"),
    ("G5-历史", "秦朝之后是哪个朝代、有什么不同？"),
    ("G6-AI", "什么是大语言模型？"),
    ("G6-AI", "大语言模型和传统的机器学习有什么不同？"),
    ("G6-AI", "目前主流的大语言模型有哪些？"),
    ("G7-金融", "股票和基金有什么区别？"),
    ("G7-金融", "定投指数基金有什么优势？"),
    ("G7-金融", "新手投资应该注意哪些风险？"),
    ("G8-物理", "光到底是波还是粒子？"),
    ("G8-物理", "量子力学里观测会影响结果怎么理解？"),
    ("G8-物理", "量子计算机和普通计算机有什么本质区别？"),
    ("G9-文学", "《红楼梦》的作者是谁？"),
    ("G9-文学", "《红楼梦》里贾宝玉和林黛玉是什么关系？"),
    ("G9-文学", "为什么《红楼梦》被认为是中国古典小说的巅峰？"),
    ("G10-烹饪", "西红柿炒鸡蛋先放鸡蛋还是先放西红柿？"),
    ("G10-烹饪", "怎么让炒出来的鸡蛋更嫩滑？"),
    ("G10-烹饪", "除了西红柿炒蛋，还有什么简单又好吃的家常菜？"),
]
MAX_NEW_TOKENS = 50
TEMPERATURE = 1.0  # 贪婪解码时不起作用
TOP_P = 0.9


# ── VRAM Monitor ───────────────────────────────────────────
class VMon:
    def __init__(self):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.samples = []
        self._run = False

    def start(self):
        self._run = True
        self._t0 = time.perf_counter()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        while self._run:
            i = pynvml.nvmlDeviceGetMemoryInfo(self.h)
            self.samples.append((round(time.perf_counter() - self._t0, 3),
                                 round(i.used / 1024**3, 3)))
            time.sleep(0.1)

    def stop(self):
        self._run = False
        if self._th:
            self._th.join(2)
        pynvml.nvmlShutdown()
        return {
            "peak_gb": max(s[1] for s in self.samples) if self.samples else 0,
            "history": self.samples[::10],
        }


# ── Model Loading (Route A: Manual Device Placement) ──────────
def find_snapshot():
    import glob
    for d in glob.glob(f"{CACHE_DIR}/models--deepseek-ai--DeepSeek-V2-Lite/snapshots/*"):
        if os.path.exists(os.path.join(d, "config.json")):
            return d
    raise FileNotFoundError("Model snapshot not found")


def load_model_route_a(verbose=True):
    """Route A: 全 CPU 加载 + 手动把非专家参数搬到 GPU。
    共享专家留在 GPU，由 PooledSlotCache._offload_all 按需搬至 CPU。
    返回 (model, load_time)。"""
    global SNAPSHOT
    if SNAPSHOT is None:
        SNAPSHOT = find_snapshot()
    t0 = time.time()

    # Step 1: Load entirely on CPU — NO device_map
    model = AutoModelForCausalLM.from_pretrained(
        SNAPSHOT,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    )
    lt1 = time.time() - t0

    # Step 2: Identify expert parameters (routed only; shared stays on GPU)
    expert_param_ids = set()
    for i in range(1, 27):
        mlp = model.model.layers[i].mlp
        if hasattr(mlp, 'experts'):
            for eid in range(len(mlp.experts)):
                for p in mlp.experts[eid].parameters():
                    expert_param_ids.add(id(p))
        # 共享专家留在 GPU, 不纳入槽池管理

    # Step 3: Move non-expert params to GPU
    non_expert_size = 0
    for name, p in model.named_parameters():
        if id(p) not in expert_param_ids:
            non_expert_size += p.numel() * 2
            p.data = p.data.to('cuda:0')

    lt = time.time() - t0
    if verbose:
        print(f"  模型加载: {lt1:.1f}s + 布置: {lt-lt1:.1f}s = {lt:.1f}s")
        print(f"  非专家参数 (GPU): {non_expert_size/1024**3:.1f} GB")
        print(f"  专家参数 (CPU): {(sum(p.numel()*2 for p in model.parameters())-non_expert_size)/1024**3:.1f} GB")
    return model, lt


def patch_model_with_expert_cache(model, cache_size=6, per_submodule=False,
                                  use_fixed_slots=False, use_shared_pool=False):
    """Route A: 挂载 ExpertCache (skip_offload=True, experts 已在 CPU)。"""
    expert_manager = GlobalExpertManager(
        model, cache_capacity=cache_size, skip_offload=True,
        per_submodule=per_submodule, use_fixed_slots=use_fixed_slots,
        use_shared_pool=use_shared_pool
    )
    n_patched = 0
    for i, layer in enumerate(model.model.layers):
        if hasattr(layer.mlp, 'experts'):
            layer.mlp.layer_idx = i
            layer.mlp.expert_manager = expert_manager
            n_patched += 1
    mode = []
    if per_submodule: mode.append("逐子模块")
    if use_fixed_slots: mode.append("固定卡槽")
    mode_s = " + ".join(mode) if mode else "标准"
    print(f"  已挂载 ExpertCache 到 {n_patched} 个 MoE 层 (K={cache_size}, {mode_s})")
    return expert_manager


def inject_device_check_hooks(model):
    """实验2: 在专家子模块 (gate_proj/up_proj/down_proj) 上注入假hook。
    每个 hook 仅遍历参数检查 device.type，不执行传输。
    模拟 accelerate AlignDevicesHook 的函数调用 + 设备检查开销。"""
    def _make_hook():
        def hook(module, input):
            for p in module.parameters():
                _ = p.device.type  # 仅检查，无传输
        return hook

    n_injected = 0
    for layer in model.model.layers:
        if not hasattr(layer.mlp, 'experts'):
            continue
        for expert in layer.mlp.experts:
            for sub_name in ['gate_proj', 'up_proj', 'down_proj']:
                sub = getattr(expert, sub_name, None)
                if sub is not None:
                    sub.register_forward_pre_hook(_make_hook())
                    n_injected += 1
    print(f"  已注入 {n_injected} 个 fake device-check hooks (26层×64专家×3子模块)")
    return n_injected


# ── Inference ──────────────────────────────────────────────
def run_one(model, tok, prompt, expert_manager=None):
    """流式推理，测量性能。"""
    inputs = tok(prompt, return_tensors="pt")
    dev = next(model.parameters()).device
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    # Reset stats if using expert manager
    if expert_manager:
        expert_manager.reset_stats()

    streamer = TextIteratorStreamer(tok, skip_prompt=True,
                                    skip_special_tokens=True, timeout=300)
    vmon = VMon()

    gkw = dict(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
               temperature=TEMPERATURE, top_p=TOP_P,
               pad_token_id=tok.eos_token_id, streamer=streamer)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    vmon.start()

    t0 = time.perf_counter()
    ft = None
    out = ""
    tc = 0

    th = threading.Thread(target=model.generate, kwargs=gkw)
    th.start()

    for txt in streamer:
        if ft is None:
            torch.cuda.synchronize()
            ft = time.perf_counter() - t0
            # prefill 后清池子
            if expert_manager:
                has_slots = (hasattr(expert_manager, 'caches') and
                    next(iter(expert_manager.caches.values())).use_fixed_slots)
                is_pooled = hasattr(expert_manager, 'route_slots')
                is_shared = (hasattr(expert_manager, 'use_shared_pool') and
                             expert_manager.use_shared_pool)
                if has_slots or is_shared:
                    torch.cuda.empty_cache()
                if is_pooled or is_shared:
                    expert_manager.evict_all_fallback()
                    torch.cuda.empty_cache()
        out += txt
        tc += 1

    th.join()
    torch.cuda.synchronize()

    total = time.perf_counter() - t0
    vd = vmon.stop()
    if ft is None:
        ft = total

    peak = torch.cuda.max_memory_allocated(0) / 1024**3
    spd = tc / total if total > 0 else 0
    tpot = (total - ft) / max(tc - 1, 1) if tc > 1 else 0

    # Expert cache stats
    cache_stats = None
    if expert_manager:
        cache_stats = expert_manager.get_stats()

    return {
        "response": out.strip(),
        "num_tokens": tc,
        "total_time_s": round(total, 3),
        "ttft_s": round(ft, 3),
        "tpot_s": round(tpot, 3),
        "tok_per_sec": round(spd, 3),
        "peak_vram_gb": round(peak, 2),
        "vram_peak_gb": round(vd["peak_gb"], 2),
        "vram_history": vd["history"],
        "cache_stats": cache_stats,
    }


# ── Baseline (no offloading) ───────────────────────────────
def run_baseline(model, tok):
    """Phase 1 基线: device_map='auto', 无 ExpertCache."""
    print("\n" + "=" * 60)
    print("  Baseline: device_map='auto' (无专家卸载)")
    print("=" * 60)

    # Ensure no expert_manager on layers
    for layer in model.model.layers:
        if hasattr(layer.mlp, 'expert_manager'):
            del layer.mlp.expert_manager

    runs = []
    for tag, prompt in PROMPTS:
        print(f"  [{tag}] {prompt[:40]}...", end=" ", flush=True)
        try:
            r = run_one(model, tok, prompt)
            r["tag"] = tag
            r["prompt"] = prompt
            runs.append(r)
            print(f"{r['tok_per_sec']:.2f} tok/s, TTFT={r['ttft_s']}s, TPOT={r['tpot_s']}s")
        except Exception as e:
            print(f"ERR: {e}")

    return runs


# ── Offload Mode ───────────────────────────────────────────
def run_offload(model, tok, expert_manager, cache_size=6):
    """Phase 3: Gate-First + ExpertCache K=6."""
    print("\n" + "=" * 60)
    print(f"  Offload: Gate-First + ExpertCache K={cache_size}")
    print("=" * 60)

    runs = []
    for tag, prompt in PROMPTS:
        print(f"  [{tag}] {prompt[:40]}...", end=" ", flush=True)
        try:
            r = run_one(model, tok, prompt, expert_manager=expert_manager)
            r["tag"] = tag
            r["prompt"] = prompt
            cs = r.get("cache_stats", {})
            hr = cs.get("hit_rate", 0)
            print(f"{r['tok_per_sec']:.2f} tok/s, TTFT={r['ttft_s']}s, "
                  f"TPOT={r['tpot_s']}s, cache={hr:.1%}")
            runs.append(r)
        except Exception as e:
            print(f"ERR: {e}")
            import traceback
            traceback.print_exc()

    return runs


# ── Summary ────────────────────────────────────────────────
def summarize(runs, label):
    if not runs:
        return {}
    n = len(runs)
    return {
        "label": label,
        "total_runs": n,
        "avg_tok_per_sec": round(sum(r["tok_per_sec"] for r in runs) / n, 3),
        "avg_ttft_s": round(sum(r["ttft_s"] for r in runs) / n, 3),
        "avg_tpot_s": round(sum(r["tpot_s"] for r in runs) / n, 3),
        "avg_peak_vram_gb": round(sum(r["peak_vram_gb"] for r in runs) / n, 2),
    }


# ── Main ───────────────────────────────────────────────────
def main():
    global SNAPSHOT
    parser = argparse.ArgumentParser(description="Phase 3: Expert Offloading Benchmark")
    parser.add_argument("--cache-size", type=int, default=3,
                        help="ExpertCache capacity per layer (default: 3)")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Only run baseline, skip offloading")
    parser.add_argument("--offload-only", action="store_true",
                        help="Only run offloading, skip baseline")
    parser.add_argument("--skip-warmup", action="store_true",
                        help="Skip warmup inference")
    parser.add_argument("--with-hooks", action="store_true",
                        help="Experiment 2: inject fake device-check hooks on expert submodules")
    parser.add_argument("--per-submodule-load", action="store_true",
                        help="Experiment 3: load experts submodule-by-submodule (simulate accelerate granularity)")
    parser.add_argument("--fixed-slots", action="store_true",
                        help="Use pre-allocated GPU slots (eliminates PyTorch cache pool)")
    parser.add_argument("--shared-pool", action="store_true",
                        help="V9: 全局共享槽池 (SharedSlotPool), 省显存+预取补命中")
    parser.add_argument("--pooled-slots", action="store_true",
                        help="[DEPRECATED] Old V8 pooled slots — use --shared-pool instead")
    args = parser.parse_args()

    print("=" * 60)
    print("Phase 3: Expert Offloading Benchmark")
    print(f"  GPU: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB)")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Prompts: {len(PROMPTS)}, Max tokens: {MAX_NEW_TOKENS}")
    print("=" * 60)

    # Load tokenizer once
    print("\n[0] Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained(
        SNAPSHOT or find_snapshot(),
        trust_remote_code=True, local_files_only=True)
    tok.pad_token_id = tok.eos_token_id

    all_results = {
        "phase": "offload_v3",
        "model": MODEL_NAME,
        "timestamp": datetime.now().isoformat(),
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
            "ram_gb": psutil.virtual_memory().total / 1024**3,
        },
        "config": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "cache_size": args.cache_size,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "do_sample": False,
            "with_hooks": args.with_hooks,
            "per_submodule_load": args.per_submodule_load,
            "fixed_slots": args.fixed_slots,
        },
        "phase1_baseline_ref": {
            "avg_tok_per_sec": 2.55,
            "avg_tpot_s": 0.376,
            "avg_ttft_s": 3.50,
            "note": "Phase 1 results on same hardware (device_map='auto')"
        },
    }

    # ═══════════════════════════════════════════════════════
    # BASELINE (optional — 用 device_map="auto" 做对照)
    # ═══════════════════════════════════════════════════════
    if not args.offload_only:
        if SNAPSHOT is None:
            SNAPSHOT = find_snapshot()
        print("\n[1] Loading model for BASELINE (device_map=auto)...")
        try:
            model_bl = AutoModelForCausalLM.from_pretrained(
                SNAPSHOT, torch_dtype=torch.bfloat16, device_map="auto",
                trust_remote_code=True, local_files_only=True)
            lt_bl = time.time()

            if not args.skip_warmup:
                print("[Warmup]")
                _ = run_one(model_bl, tok, PROMPTS[0][1])

            bl_runs = run_baseline(model_bl, tok)
            bl_summary = summarize(bl_runs, "baseline")
            all_results["baseline"] = {
                "load_time_s": round(lt_bl, 1),
                "runs": bl_runs,
                "summary": bl_summary,
            }
            print(f"\n  Baseline: {bl_summary.get('avg_tok_per_sec', 'N/A')} tok/s, "
                  f"TPOT={bl_summary.get('avg_tpot_s', 'N/A')}s")

            del model_bl
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Baseline skipped: {e}")

    # ═══════════════════════════════════════════════════════
    # ROUTE A: Manual Device Placement
    # ═══════════════════════════════════════════════════════
    if not args.baseline_only:
        print("\n[2] Loading model (Route A — manual placement)...")
        model_ol, lt_ol = load_model_route_a()

        # ── Setup cache ──
        if args.shared_pool:
            print(f"\n[3] Setting up SharedSlotPool (15 slots, capacity={args.cache_size})...")
            expert_mgr = patch_model_with_expert_cache(
                model_ol, cache_size=args.cache_size,
                per_submodule=args.per_submodule_load,
                use_fixed_slots=False, use_shared_pool=True)
        elif args.pooled_slots:
            print("\n[3] Setting up PooledSlotCache (15 route + 10 shared, window=5)...")
            expert_mgr = PooledSlotCache(model_ol, num_slots=15, shared_slots=10, window=5,
                                        capacity=args.cache_size)
            n_patched = 0
            for i, layer in enumerate(model_ol.model.layers):
                if hasattr(layer.mlp, 'experts'):
                    layer.mlp.layer_idx = i
                    layer.mlp.expert_manager = expert_mgr
                    n_patched += 1
            print(f"  已挂载 PooledSlotCache 到 {n_patched} 个 MoE 层")
        else:
            print("\n[3] Setting up ExpertCache...")
            expert_mgr = patch_model_with_expert_cache(model_ol, cache_size=args.cache_size,
                                                       per_submodule=args.per_submodule_load,
                                                       use_fixed_slots=args.fixed_slots)

        if args.with_hooks:
            inject_device_check_hooks(model_ol)

        if not args.skip_warmup:
            print("\n[Warmup]")
            _ = run_one(model_ol, tok, PROMPTS[0][1], expert_manager=expert_mgr)
            cs = expert_mgr.get_stats()
            print(f"  Warmup cache: hits={cs['total_hits']}, "
                  f"misses={cs['total_misses']}, rate={cs['hit_rate']:.1%}")
            if args.fixed_slots:
                # 清掉 warmup prefill 溢出的 fallback 分配, 后续 decode 走纯卡槽
                torch.cuda.empty_cache()
                print(f"  [fixed slots] empty_cache 后 reserved: "
                      f"{torch.cuda.memory_reserved(0)/1024**3:.1f} GB")

        ol_runs = run_offload(model_ol, tok, expert_mgr, cache_size=args.cache_size)
        ol_summary = summarize(ol_runs, "offload")

        total_hits = sum(r.get("cache_stats", {}).get("total_hits", 0) for r in ol_runs)
        total_misses = sum(r.get("cache_stats", {}).get("total_misses", 0) for r in ol_runs)
        agg_hit_rate = total_hits / (total_hits + total_misses) if (total_hits + total_misses) > 0 else 0

        # PCIe aggregate
        total_pcie_rx = sum(r.get("cache_stats", {}).get("pcie_rx_mb", 0) for r in ol_runs)
        total_pcie_tx = sum(r.get("cache_stats", {}).get("pcie_tx_mb", 0) for r in ol_runs)
        total_pcie_wait = sum(r.get("cache_stats", {}).get("pcie_wait_s", 0) for r in ol_runs)

        all_results["offload"] = {
            "load_time_s": round(lt_ol, 1),
            "cache_capacity": args.cache_size,
            "runs": ol_runs,
            "summary": ol_summary,
            "aggregate_cache": {
                "total_hits": total_hits,
                "total_misses": total_misses,
                "hit_rate": round(agg_hit_rate, 4),
                "pcie_rx_mb": round(total_pcie_rx, 1),
                "pcie_tx_mb": round(total_pcie_tx, 1),
                "pcie_wait_s": round(total_pcie_wait, 4),
            },
        }
        print(f"\n  Offload: {ol_summary.get('avg_tok_per_sec', 'N/A')} tok/s, "
              f"TPOT={ol_summary.get('avg_tpot_s', 'N/A')}s, "
              f"cache={agg_hit_rate:.1%}")

        del model_ol
        torch.cuda.empty_cache()

    # ═══════════════════════════════════════════════════════
    # COMPARISON
    # ═══════════════════════════════════════════════════════
    print(f"\n{'=' * 60}")
    print("  Phase 3 vs Phase 1 对比")
    print(f"{'=' * 60}")

    phase1 = all_results["phase1_baseline_ref"]
    if "baseline" in all_results:
        bl = all_results["baseline"]["summary"]
        print(f"  Phase 3 Baseline: {bl['avg_tok_per_sec']} tok/s, "
              f"TPOT={bl['avg_tpot_s']}s, TTFT={bl['avg_ttft_s']}s")
    print(f"  Phase 1 Baseline:  {phase1['avg_tok_per_sec']} tok/s, "
          f"TPOT={phase1['avg_tpot_s']}s, TTFT={phase1['avg_ttft_s']}s")

    if "offload" in all_results:
        ol = all_results["offload"]["summary"]
        speed_delta = ol["avg_tok_per_sec"] - phase1["avg_tok_per_sec"]
        tpot_delta = ol["avg_tpot_s"] - phase1["avg_tpot_s"]
        print(f"  Phase 3 Offload:   {ol['avg_tok_per_sec']} tok/s, "
              f"TPOT={ol['avg_tpot_s']}s, TTFT={ol['avg_ttft_s']}s")
        print(f"  vs Phase 1:        {speed_delta:+.2f} tok/s, "
              f"TPOT {tpot_delta:+.3f}s")
        hr = all_results["offload"]["aggregate_cache"]["hit_rate"]
        print(f"  Cache hit rate:     {hr:.1%}")

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(OUTPUT_DIR, f"phase3_k{args.cache_size}_{ts}.json")

    # Slim vram_history
    for section in ["baseline", "offload"]:
        if section in all_results:
            for r in all_results[section].get("runs", []):
                if "vram_history" in r and len(r["vram_history"]) > 50:
                    r["vram_history"] = r["vram_history"][::5]

    with open(path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n  结果已保存: {path}")
    return all_results


if __name__ == "__main__":
    main()
