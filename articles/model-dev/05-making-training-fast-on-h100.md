# Making Training Fast on an H100

*Kile Research · Build a Model: From Pretraining to RL · Part 5 · ~8 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

---

In Part 0 the H100 multiplied matrices at hundreds of TFLOPS. Then in Part 4 we wrote a model in plain PyTorch. If you trained it as written, you would use only a small fraction of that speed.

The gap between "the GPU can do X" and "my training does X" is where a lot of engineering goes. Today we close most of it with five changes, each a line or two of code, and we measure every one.

## Why it matters

Every speed-up here makes every later experiment cheaper and quicker to iterate on. A 5× faster training loop means either a 5× smaller bill or a model trained on 5× more data for the same money. Part 6's token budget depends directly on today's number.

## The concept: five changes, measured one at a time

We train KileGPT-124M on random tokens (the data doesn't affect speed) for 20 timed steps per setting. Each row keeps everything from the row above.

| # | Change | What it does |
|---|---|---|
| 1 | **fp32 baseline** | 32-bit floats everywhere, textbook attention |
| 2 | **TF32** | Lets fp32 matrix multiplies use tensor cores at reduced precision (one line: `allow_tf32 = True`) |
| 3 | **bf16 autocast** | Runs most maths in 16-bit **bfloat16**: half the memory traffic and much faster tensor cores. bf16 keeps fp32's range, so no loss scaling is needed |
| 4 | **Flash attention** | `F.scaled_dot_product_attention` computes attention in tiles without ever storing the full T×T score matrix |
| 5 | **`torch.compile`** | Traces the model and fuses many small operations into fewer, larger GPU kernels |
| 6 | **Fused AdamW** | Updates all parameters in one kernel instead of a loop of small ones |

We report **tokens per second** and **MFU** (model FLOPs utilization): the FLOPs a training step needs (about 6 × parameters per token, plus attention), divided by the GPU's datasheet bf16 peak. MFU tells you how much of the hardware you're using. Large well-tuned training runs commonly report 30–50%.

Our earlier article [Why AI Speed Is a Memory Problem](../05-memory-not-math.md) explains why steps 3 and 4 help so much: GPUs are often waiting on memory, not on maths.

## Hands-on

### What you need

- The pod from Part 0 (this part needs no data)
- About 10 minutes on the H100

### Step 1: Run the benchmark

```bash
cd /workspace/KileResearch/labs/model-dev
bash part05/run.sh
```

✅ **You should see** six lines, one per setting, each with tok/s, ms/step, MFU and peak memory. The `torch_compile` row takes a minute longer to start while it compiles.

### Step 2: Read the chart

Open `results/model-dev/part05/speedups.png`.

✅ **You should see** bars that mostly grow from left to right. Some steps help far more than others.

### Step 3: Find the code for each switch

Open [`kilegpt/train.py`](../../labs/model-dev/kilegpt/train.py) and find `SpeedFlags` and `setup_speed()`. Every speed-up is a flag you can turn on or off.

✅ **You should see** that bf16 is a single `torch.autocast(...)` context, and flash attention is `attn="sdpa"` in `model.py`.

## Expected results

KileGPT-124M, micro-batch {{RESULT: part05.micro_batch}} × {{RESULT: part05.seq_len}} tokens, on {{RESULT: part05.env.gpu_name}} (torch {{RESULT: part05.env.torch}}):

| Setting (cumulative) | tok/s | Speed-up | MFU | Peak memory (GB) |
|---|---|---|---|---|
| 1. fp32 baseline | {{RESULT: part05.results.1_fp32_baseline.tok_per_sec}} | 1.0× | {{RESULT: part05.results.1_fp32_baseline.mfu}} | {{RESULT: part05.results.1_fp32_baseline.peak_mem_gb}} |
| 2. + TF32 | {{RESULT: part05.results.2_tf32.tok_per_sec}} | {{RESULT: part05.results.2_tf32.speedup_vs_baseline}}× | {{RESULT: part05.results.2_tf32.mfu}} | {{RESULT: part05.results.2_tf32.peak_mem_gb}} |
| 3. + bf16 | {{RESULT: part05.results.3_bf16_autocast.tok_per_sec}} | {{RESULT: part05.results.3_bf16_autocast.speedup_vs_baseline}}× | {{RESULT: part05.results.3_bf16_autocast.mfu}} | {{RESULT: part05.results.3_bf16_autocast.peak_mem_gb}} |
| 4. + flash attention | {{RESULT: part05.results.4_flash_attention.tok_per_sec}} | {{RESULT: part05.results.4_flash_attention.speedup_vs_baseline}}× | {{RESULT: part05.results.4_flash_attention.mfu}} | {{RESULT: part05.results.4_flash_attention.peak_mem_gb}} |
| 5. + torch.compile | {{RESULT: part05.results.5_torch_compile.tok_per_sec}} | {{RESULT: part05.results.5_torch_compile.speedup_vs_baseline}}× | {{RESULT: part05.results.5_torch_compile.mfu}} | {{RESULT: part05.results.5_torch_compile.peak_mem_gb}} |
| 6. + fused AdamW | {{RESULT: part05.results.6_fused_adamw.tok_per_sec}} | {{RESULT: part05.results.6_fused_adamw.speedup_vs_baseline}}× | {{RESULT: part05.results.6_fused_adamw.mfu}} | {{RESULT: part05.results.6_fused_adamw.peak_mem_gb}} |

{{FIGURE: part05/speedups.png}}

All together: **{{RESULT: part05.total_speedup}}× faster**, from {{RESULT: part05.baseline_tok_per_sec}} to {{RESULT: part05.final_tok_per_sec}} tokens per second, at an MFU of {{RESULT: part05.final_mfu}}.

**What it means.** {{CHECK: we expect TF32 and bf16 to give the biggest jumps, flash attention to cut peak memory sharply (the T×T matrix disappears), compile to add a moderate gain, and fused AdamW a small one. Rewrite the ranking to match the measured numbers.}}

**Time and cost:** {{RESULT: part05.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate.}}

## Troubleshooting

- **Out of memory on the fp32 baseline**: textbook attention stores a T×T matrix per head per layer. Lower the batch with `bash part05/run.sh --micro-batch 8`.
- **`torch.compile` errors**: compile support varies by torch version. Upgrade torch on the pod, or note the error and compare the other rows.
- **MFU shows `None`**: the script didn't recognize your GPU's name and doesn't know its peak. Add it to `PEAK_BF16_TFLOPS` in `train.py`.

## Key takeaways

- Writing a model and making it fast are separate jobs. Plain PyTorch leaves a lot of speed unused.
- bf16 and flash attention help mainly by moving less data, not by doing less maths.
- Measure one change at a time, so you know what each knob is worth on *your* hardware.
- MFU is the honest speed metric: the share of the GPU's peak that your training actually uses.

## What's next

With a fast loop, we're ready for the real thing. In **Part 6** we pretrain KileGPT on about a billion tokens, with warmup, cosine decay and checkpoints you can resume from.

*Run the benchmark on a different GPU (an A100 or L40S) and post your table. Which speed-up matters most there?*

## References

- Micikevicius et al., [Mixed Precision Training](https://arxiv.org/abs/1710.03740), 2018
- Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135), 2022
- Chowdhery et al., [PaLM](https://arxiv.org/abs/2204.02311) (defines MFU, Appendix B), 2022
- PyTorch, [`torch.compile` tutorial](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
