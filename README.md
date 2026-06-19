# DeepSeek-V2-Lite Expert Offloading 显存占用降低83%，速度提升77%.

RTX 4080 16 GB 上的 DeepSeek-V2-Lite MoE 推理优化。从显存占用15.8GB到2.7GB， 2.6 tok/s 到 4.6 tok/s，的完整路径。

## 核心文件

- `expert_cache.py` — SharedSlotPool + ExpertCache + GlobalExpertManager
- `modeling_deepseek_modified.py` — chunked prefill + on_layer_done
- `run_phase3.py` — Route A 加载 + 基准测试

## 论文

[docs/MoE_Expert_Offloading_Paper.md](docs/MoE_Expert_Offloading_Paper.md)

## 用法

```bash
# V9 共享槽池 (9 slots, minimal VRAM)
python run_phase3.py --cache-size 6 --shared-pool --offload-only

# V7 固定槽 (K=3, 最快)
python run_phase3.py --cache-size 3 --fixed-slots --offload-only

# V6 固定槽 K=6 (物理上限 ~4.6 tok/s)
python run_phase3.py --cache-size 6 --fixed-slots --offload-only
```
