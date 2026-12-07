# Making Training Fast on an H100

*Kile Research · Build a Model: From Pretraining to RL · Part 5 · ~8 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part05/`](../../results/model-dev/part05/).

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

KileGPT-124M, micro-batch 16 × 1,024 tokens, on NVIDIA H100 80GB HBM3 (torch 2.8.0+cu128):

| Setting (cumulative) | tok/s | Speed-up | MFU | Peak memory (GB) |
|---|---|---|---|---|
| 1. fp32 baseline | 45,973 | 1.0× | 3.6% | 29.4 |
| 2. + TF32 | 104,620 | 2.28× | 8.2% | 29.4 |
| 3. + bf16 | 121,373 | 2.64× | 9.5% | 29.2 |
| 4. + flash attention | 340,120 | 7.4× | 26.6% | 14.7 |
| 5. + torch.compile | 461,412 | 10.04× | 36.1% | 10.4 |
| 6. + fused AdamW | 499,836 | 10.87× | 39.1% | 10.4 |

![Bar chart of KileGPT-124M training throughput as each speed-up is added](../../results/model-dev/part05/speedups.png)

All together: **10.87× faster**, from 45,973 to 499,836 tokens per second, at an MFU of 39.1%.

**What it means.** The ranking isn't what we expected:

- **Flash attention was the single biggest win**: 2.8× on its own (121k → 340k tok/s), and it halved peak memory from 29.2 to 14.7 GB. The textbook attention stores a 1,024 × 1,024 score matrix for every head in every layer, and writing it to memory and reading it back dominated the step time.
- **TF32 gave 2.3× for one line of code.**
- **bf16 autocast added only 16% on top of TF32.** The matmuls were already on tensor cores, and the step was still dominated by that memory-bound attention. Once flash attention removed it, bf16's benefit showed up in the later rows.
- **`torch.compile` added 36%** and cut memory again, to 10.4 GB, by fusing small operations.
- **Fused AdamW added the last 8%.**

The end result is 10.9× faster at an MFU of 39.1%, comfortably inside the 30–50% range well-tuned training runs report. Lesson: measure. Our "obvious" ranking was wrong.

**Time and cost:** 48 s of run time on the H100, about $0.06 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this).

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
