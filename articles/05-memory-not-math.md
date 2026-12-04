# Why AI Speed Is a Memory Problem, Not a Math Problem

*Kile Research · Beginner's Guide to Inference, Week 2 · Part 1 of 4 · ~8 min read*

---

Ask most people why AI needs a GPU and they'll say: "GPUs do lots of math, really fast."

That's true. But while a chatbot is writing its answer, math usually isn't what slows it down. **Memory is.**

In [Part 4](04-quantization-explained.md) we saw that the 16-bit model wrote about 24 tokens per second and the 4-bit model about 57. Today we'll explain *why*, and turn it into a formula. With that formula you can **predict** how fast a model will run on a machine before you download it, or before you buy the machine.

## Why it matters

- **Buying hardware:** for running models, memory bandwidth often matters more than core count or clock speed.
- **Choosing a model:** a model that's twice as big will write about half as fast, on any hardware.
- **Understanding everything that comes next:** the KV cache, batching and quantization are all ways of working around this one limit.

---

## The idea: one trip to memory per token

A model is a big pile of numbers called **parameters** (or weights). Our test model, `qwen2.5:0.5b`, has about 494 million of them.

Every request has two phases (see [Part 3](03-measure-inference-speed.md)):

1. **Prefill (reading):** the model processes your whole prompt in one pass.
2. **Decode (writing):** the model produces the answer one token at a time.

To produce **each** new token, the model must use **every** parameter, and each parameter has to travel from RAM to the processor. So for every token, roughly the **whole model file** gets read from memory.

```
Decode, one token:   RAM ──[ entire model: 0.4–1.0 GB ]──▶ CPU ──▶ 1 token
Prefill, 300 tokens: RAM ──[ entire model, once ]──────────▶ CPU ──▶ 300 tokens processed
```

*Alt text: during decode the whole model crosses from RAM to the CPU for every single token; during prefill one crossing serves the whole prompt.*

The speed at which data moves from RAM to the processor is called **memory bandwidth**, measured in gigabytes per second (GB/s). If each token needs the whole model, the speed limit is simple division:

> **Max writing speed (tokens/s) ≈ memory bandwidth (GB/s) ÷ model size (GB)**

An analogy: the chef (the processor) is fast with a knife, but the pantry is down the hall. Writing a token is like cooking one plate, with a full walk to the pantry and back each time. Reading a prompt is like cooking 300 plates from one pantry trip. (The analogy breaks down a little: real chips have small, fast caches, but a 400 MB model is far too big to fit in them.)

### What about the math?

Each parameter does about two arithmetic operations per token (a multiply and an add). So one token costs about 2 × 0.494 billion ≈ **1 GFLOP** (a **FLOP** is one floating-point operation).

Our test CPU is an Intel Core i9-8950HK: 6 cores at a 2.9 GHz base clock, each able to do 32 single-precision FLOPs per cycle with AVX2. That's roughly **550 GFLOP/s** of peak math. Here's how the two limits compare for the 16-bit model:

| Limit | Calculation | Ceiling |
|---|---|---|
| Math (compute) | 550 GFLOP/s ÷ 1 GFLOP per token | ~550 tokens/s |
| Memory | 38.4 GB/s ÷ 0.99 GB per token | ~39 tokens/s |

The memory limit is about **14× lower**. When writing, the CPU spends most of its time waiting for numbers to arrive. (Both rows are estimates from published specs, not measurements.)

---

## Hands-on: predict, then measure

### What you need

- Ollama and the three Qwen versions from [Part 4](04-quantization-explained.md):
  ```bash
  ollama pull qwen2.5:0.5b
  ollama pull qwen2.5:0.5b-instruct-q8_0
  ollama pull qwen2.5:0.5b-instruct-fp16
  ```
- Python 3 (standard library only)
- Your machine's **memory bandwidth** (Step 1)

### Step 1: Find your memory bandwidth

Look up your RAM type, speed and number of channels.

- **macOS:** `system_profiler SPMemoryDataType`
- **Linux:** `sudo dmidecode -t memory`
- **Windows:** Task Manager → Performance → Memory shows the speed; your laptop or motherboard spec sheet lists the channels.

For regular DDR RAM, the peak is **speed (MT/s) × 8 bytes × channels**. Our laptop has DDR4-2400 in two channels:

```
2400 × 8 × 2 = 38,400 MB/s = 38.4 GB/s
```

Apple Silicon and GPUs list bandwidth directly in their specs (for example, Apple M2: 100 GB/s).

✅ **You should see** one number in GB/s. Write it down.

### Step 2: Predict before you measure

Divide your bandwidth by each model's size (`ollama list` shows the sizes). For our laptop:

| Version | Size | Predicted ceiling |
|---|---|---|
| Q4_K_M (4-bit) | 0.398 GB | 38.4 ÷ 0.398 ≈ **96 tok/s** |
| Q8 (8-bit) | 0.531 GB | 38.4 ÷ 0.531 ≈ **72 tok/s** |
| FP16 (16-bit) | 0.994 GB | 38.4 ÷ 0.994 ≈ **39 tok/s** |

✅ **You should see** the ceiling roughly halve each time the model size doubles.

### Step 3: Measure

Get [`speed_limit.py`](../scripts/speed_limit.py) from the repo and pass it your bandwidth:

```bash
python3 speed_limit.py 38.4
```

For each model, it warms the model up, runs the same ~300-token prompt three times, and reports median reading speed (prefill), median writing speed (decode), and writing speed as a **percentage of your predicted ceiling**. The key lines are:

```python
predicted = BANDWIDTH / size                                 # the speed limit
write_tps = r["eval_count"] / (r["eval_duration"] / 1e9)     # what we measured
print(..., 100 * write_tps / predicted)                      # % of the limit
```

Ollama reports token counts and durations (in nanoseconds) for each phase, so we only have to divide.

✅ **You should see** a table with one row per model. The first run takes longer while each model loads into memory.

---

## Results

**Measured** on our test rig: Intel Core i9-8950HK, 16 GB DDR4-2400 (dual channel), CPU only, macOS, Ollama 0.40.18.

```
Memory bandwidth: 38.4 GB/s

model                        | size GB | predicted | read tok/s | write tok/s | % of limit
qwen2.5:0.5b                 |    0.40 |      96.5 |        367 |        57.1 |        59%
qwen2.5:0.5b-instruct-q8_0   |    0.53 |      72.3 |        315 |        42.0 |        58%
qwen2.5:0.5b-instruct-fp16   |    0.99 |      38.6 |        275 |        23.4 |        61%
```

Here's the same data next to our Part 4 benchmark:

| Version | Size | Predicted ceiling | Part 4 measured | Today measured | Today, % of ceiling |
|---|---|---|---|---|---|
| Q4_K_M | 0.40 GB | 96.5 tok/s | ~57 tok/s | 57.1 tok/s | 59% |
| Q8 | 0.53 GB | 72.3 tok/s | ~47 tok/s | 42.0 tok/s | 58% |
| FP16 | 0.99 GB | 38.6 tok/s | ~24 tok/s | 23.4 tok/s | 61% |

What the numbers show:

**1. The formula predicts the order and the ratios.** FP16 is about 2.5× bigger than Q4, and it writes about 2.4× slower. Speed tracks size, just as the formula says.

**2. Everything lands at roughly 60% of the ceiling.** That's expected. 38.4 GB/s is a theoretical peak that real programs don't fully reach, and the model also reads a few other things per token (more on that in Part 2). The gap is about the same for all three versions, which suggests they're all hitting the same wall.

**3. Reading is far faster than writing.** Prefill runs at hundreds of tokens per second because one trip to memory serves the whole prompt. In our interpretation, prefill is the phase that actually uses the CPU's math power.

**4. Your machine must be quiet.** We ran the script three times. The table above is the quietest run. With a few background jobs running, a second run dropped to 47–56% of the ceiling. With heavy load (other AI jobs on the same machine), we got only 12–15%. The formula gives a **ceiling**, and anything else competing for memory pushes you further below it.

---

## Use it on any machine

Here are ceilings for a 7B model at 4-bit (about 4.7 GB in Ollama), using published bandwidth specs. These are **untested** predictions, not measurements, and real speeds should land below them:

| Hardware | Bandwidth (spec) | Ceiling for a 4.7 GB model |
|---|---|---|
| Our laptop (DDR4-2400, 2 channels) | 38.4 GB/s | ~8 tok/s |
| Apple M2 | 100 GB/s | ~21 tok/s |
| NVIDIA RTX 4090 | 1,008 GB/s | ~214 tok/s |
| NVIDIA H100 SXM | 3,350 GB/s | ~713 tok/s |

So what does a GPU really do for inference? Its many cores make prefill fast. But the main reason it writes faster is that it sits next to **very fast memory**: an RTX 4090 moves data about 26× faster than our laptop.

---

## Troubleshooting

- **`model not found`:** the script uses the exact names from `ollama list`. Pull the missing model, or pass your own names: `python3 speed_limit.py 38.4 qwen2.5:1.5b`.
- **Percentages far below 50%, or jumping around between runs:** something else is using the CPU or memory. Close other apps, check `ollama ps` for other loaded models, and plug in your laptop (battery mode can slow the CPU). We hit this ourselves: with other jobs running on the same machine, our numbers dropped by 4×.
- **Percentages above 100%:** your bandwidth figure is probably too low (check the channel count), or the model runs partly on a GPU. `ollama ps` shows where it runs.
- **`Connection refused`:** Ollama isn't running. Start the app or run `ollama serve`.

## Key takeaways

- **Writing (decode) is limited by memory bandwidth; reading (prefill) is limited by compute.**
- For every new token, roughly the **whole model** is read from memory.
- **Tokens/s ≈ bandwidth ÷ model size.** That's a ceiling: our CPU reached about 60% of it.
- That's why quantization speeds things up: fewer bytes per token.
- When picking hardware for local models, compare **memory bandwidth** and **memory size** before compute.

## What's next

**Part 2: [The KV Cache: Why Long Chats Get Slower](06-kv-cache-explained.md).** We've treated the model as the only thing read from memory per token. It isn't. Every conversation builds up a hidden pile of notes, and it grows with every message.

*What percentage of the ceiling did your machine reach? Post your hardware, bandwidth and numbers in the comments.*

## References

- Ollama API docs, response fields `eval_count`, `eval_duration`, `prompt_eval_duration`: <https://github.com/ollama/ollama/blob/main/docs/api.md>
- Pope et al., *Efficiently Scaling Transformer Inference* (2022), on why decode is memory-bound: <https://arxiv.org/abs/2211.05102>
- Kim et al., *SqueezeLLM: Dense-and-Sparse Quantization* (2023), on memory bandwidth as the bottleneck for single-batch generation: <https://arxiv.org/abs/2306.07629>
- NVIDIA H100 and RTX 4090 memory bandwidth from NVIDIA product pages: <https://www.nvidia.com/en-us/data-center/h100/>, <https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/>
