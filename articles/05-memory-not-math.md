# Your AI Is Waiting on Memory, Not Math: What a GPU Really Does

*By Kile Research · Inference for Beginners, Week 2 · Part 1 of 4 · ~7 min read*

---

Ask most people why AI needs a GPU and they'll say: "GPUs do lots of math, really fast."

That's true, but when a chatbot is writing its answer, math usually isn't the bottleneck. **Memory is.** By the end of this article you'll have measured that on your own machine, and you'll be able to predict roughly how fast *any* computer can run a model before you buy it.

## What you need

- Ollama and `qwen2.5:0.5b` from [Week 1, Part 1](01-run-your-first-llm-locally.md)
- The 8-bit and 16-bit versions from [Week 1, Part 4](04-quantization-explained.md):
  ```bash
  ollama pull qwen2.5:0.5b-instruct-q8_0
  ollama pull qwen2.5:0.5b-instruct-fp16
  ```
- Python 3, nothing to install

---

## Step 1: Remember the two phases

In Week 1 we saw that every request has two phases:

1. **Prefill (reading):** the model reads your whole prompt *at once*.
2. **Decode (writing):** the model writes the answer *one token at a time*.

Here's the key idea. To produce **each** new token, the model has to use **every one of its parameters**. For a 400 MB model, that means pulling roughly 400 MB of numbers out of memory, for every single token.

- When **reading**, it can process hundreds of prompt tokens in one pass. The parameters are fetched once and reused many times. Lots of math per byte fetched.
- When **writing**, there's only one new token per pass. The whole model is fetched for a tiny amount of math.

A kitchen analogy: reading is a chef cooking 300 meals from one trip to the pantry. Writing is a chef who must walk to the pantry and back for every single plate. The chef's knife skills (the math) stop mattering. The walk (memory) is what's slow.

---

## Step 2: Create the script

Save this as `speed_limit.py`. It measures reading and writing speed for each model, then multiplies **model size × writing speed** to estimate how many gigabytes per second are flowing out of memory.

```python
"""Compare reading speed (prefill) and writing speed (decode), and estimate memory bandwidth used."""
import json
import random
import sys
import urllib.request

OLLAMA = "http://localhost:11434"
MODELS = sys.argv[1:] or [
    "qwen2.5:0.5b",                # 4-bit
    "qwen2.5:0.5b-instruct-q8_0",  # 8-bit
    "qwen2.5:0.5b-instruct-fp16",  # 16-bit
]
# A few hundred tokens of input so the prefill phase is long enough to time
PROMPT = "Summarise this in one sentence:\n" + (
    "A GPU is a processor with thousands of small cores and very fast memory. " * 25
)


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def model_size_gb(model: str) -> float:
    with urllib.request.urlopen(OLLAMA + "/api/tags") as resp:
        for m in json.loads(resp.read())["models"]:
            if m["name"] == model:
                return m["size"] / 1e9
    raise SystemExit(f"{model} not found. Run: ollama pull {model}")


print(f"{'model':<28} | {'size GB':>7} | {'read tok/s':>10} | {'write tok/s':>11} | {'GB/s used':>9}")
for model in MODELS:
    size = model_size_gb(model)
    post("/api/generate", {"model": model, "prompt": "hi", "stream": False,
                           "options": {"num_predict": 1}})  # warm-up: load the model
    # A random first line stops Ollama reusing cached work from an earlier run (see Part 2)
    prompt = f"Request {random.randint(0, 10**9)}.\n{PROMPT}"
    r = post("/api/generate", {"model": model, "prompt": prompt, "stream": False,
                               "options": {"temperature": 0, "num_predict": 100}})
    read_tps = r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9)
    write_tps = r["eval_count"] / (r["eval_duration"] / 1e9)
    # Every generated token reads (roughly) the whole model from memory once
    print(f"{model:<28} | {size:>7.2f} | {read_tps:>10.0f} | {write_tps:>11.1f} | {size * write_tps:>9.1f}")
```

Ollama reports how many tokens it read (`prompt_eval_count`) and wrote (`eval_count`), and how long each phase took, in nanoseconds. We just divide.

---

## Step 3: Run it

```bash
python3 speed_limit.py
```

✅ **You should see** something like this (our 2018 Intel i9 test laptop, CPU only, Ollama 0.40.18):

```
model                        | size GB | read tok/s | write tok/s | GB/s used
qwen2.5:0.5b                 |    0.40 |        350 |        57.5 |      22.9
qwen2.5:0.5b-instruct-q8_0   |    0.53 |        335 |        41.8 |      22.2
qwen2.5:0.5b-instruct-fp16   |    0.99 |        330 |        24.9 |      24.8
```

The first run takes longer while each model loads. Your numbers will differ; the *pattern* is what matters.

---

## Step 4: Read the results

**1. Reading is about 6–13× faster than writing.** Same model, same hardware: 350 tokens/s reading versus 25–58 tokens/s writing. Reading does lots of math per trip to memory. Writing doesn't.

**2. Look at the last column.** The models differ in size by 2.5×, and their writing speeds differ by more than 2×. But **GB/s used** barely moves: **22–25 GB/s every time.**

That's the giveaway. Each model is running into the **same wall**: how fast our laptop can move data out of memory. That rate is called **memory bandwidth**.

Our test laptop has DDR4-2400 memory in two channels. On paper that's 38.4 GB/s at most. We're getting about 60–65% of that, which is normal in practice.

---

## Step 5: Predict any machine's speed

This gives you a powerful rule of thumb:

> **Maximum writing speed (tokens/s) ≈ memory bandwidth (GB/s) ÷ model size (GB)**

Let's use it for a popular 7B-parameter model at 4-bit (about 4.7 GB in Ollama). The bandwidth figures below are published specs, and the speeds are our **estimates of the ceiling**, not measurements:

- **Our test laptop** (~24 GB/s measured): about **5** tokens/s
- **Apple M2** (100 GB/s spec): about **21** tokens/s
- **NVIDIA RTX 4090** (~1,000 GB/s spec): about **210** tokens/s
- **NVIDIA H100** (~3,350 GB/s spec): about **700** tokens/s

Expect real numbers to land well below these ceilings, like our 60–65%.

**So what does a GPU really do for inference?** Yes, it has thousands of cores for the math, and that's why prefill flies. But the main reason a GPU writes answers faster is that it sits next to **extremely fast memory**. On paper, an RTX 4090's memory is more than 25× faster than our laptop's.

---

## Recap

- **Reading the prompt** is limited by math (compute). **Writing the answer** is limited by memory bandwidth.
- Each generated token needs roughly the **whole model** read from memory.
- **Tokens/s ≈ bandwidth ÷ model size.** This is why quantization (smaller numbers) made things faster in Week 1.
- When choosing hardware for running models, **memory bandwidth** and **memory size** often matter more than raw compute.

## Try this (optional)

- Look up your computer's memory bandwidth (search "<your CPU or chip> memory bandwidth"). Run the script and see what percentage you get.
- Try a bigger model: `python3 speed_limit.py qwen2.5:1.5b`. Does GB/s used stay about the same?

**Next up, Part 2:** *The KV Cache: Why Long Chats Get Slower.* We've treated the model's size as the only thing in memory. It isn't. Every chat builds up a hidden pile of notes, and it grows with every message.

*What GB/s did you get? Share your number and your hardware in the comments.*
