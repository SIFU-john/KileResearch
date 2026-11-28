# The KV Cache: Why Long Chats Get Slower (and Use More Memory)

*By Kile Research · Inference for Beginners, Week 2 · Part 2 of 4 · ~7 min read*

---

You've probably noticed it: a chat with an AI starts out snappy, and after a long conversation it feels slower. Or a tool warns you that you've "hit the context limit".

Behind both is something called the **KV cache**. It's one of the most important ideas in inference engineering, and today you'll watch it in action with three small experiments.

## What you need

- Ollama and `qwen2.5:0.5b` from [Week 1, Part 1](01-run-your-first-llm-locally.md)
- Python 3, nothing to install
- About 5 minutes. One experiment takes around 20 seconds on purpose.

---

## Step 1: Understand the idea

When the model writes a new token, it needs to "look back" at every token before it: your question, its earlier replies, everything.

Recalculating all of that for every new word would be very wasteful. So the model keeps **notes**. For every token it has already seen, it saves two small lists of numbers at each layer, called a **key** (K) and a **value** (V). New tokens look at those notes instead of re-reading everything.

That stack of notes is the **KV cache**. Two consequences follow:

1. **It takes memory.** One set of notes per token, so longer chats need more memory.
2. **It must be read for every new token.** Remember from [Part 1](05-memory-not-math.md): writing speed is limited by how much data comes out of memory. A bigger cache means more to read, so writing gets slower.

---

## Step 2: Calculate the cache size by hand

Let's work out how big these notes are. Ask Ollama for the model's shape:

```bash
ollama show --verbose qwen2.5:0.5b | grep -E "block_count|head_count|embedding_length"
```

✅ **You should see:**

```
    qwen2.attention.head_count                14
    qwen2.attention.head_count_kv             2
    qwen2.block_count                         24
    qwen2.embedding_length                    896
```

In plain words: 24 layers (`block_count`), with 2 sets of notes per layer (`head_count_kv`), each 896 ÷ 14 = 64 numbers long. Each number takes 2 bytes. And we store both K and V:

```
24 layers × 2 heads × 64 numbers × 2 (K and V) × 2 bytes = 12,288 bytes ≈ 12 KB per token
```

12 KB sounds tiny. But this model can handle 32,768 tokens, and 32,768 × 12 KB ≈ **400 MB**. That's as much as the model itself (397 MB)!

---

## Step 3: Create the script

Save this as `kv_cache.py`. It runs three experiments.

```python
"""See the KV cache at work: memory, speed with longer chats, and reuse of a repeated prompt."""
import json
import random
import sys
import urllib.request

OLLAMA = "http://localhost:11434"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:0.5b"
FILLER = "The quick brown fox jumps over the lazy dog near the river bank. "  # ~14 tokens


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def generate(prompt: str, num_ctx: int, num_predict: int = 100) -> dict:
    return post("/api/generate", {"model": MODEL, "prompt": prompt, "stream": False,
                                  "options": {"temperature": 0, "num_ctx": num_ctx,
                                              "num_predict": num_predict}})


def loaded_size_mb() -> float:
    with urllib.request.urlopen(OLLAMA + "/api/ps") as resp:
        for m in json.loads(resp.read())["models"]:
            if m["name"] == MODEL:
                return m["size"] / 1e6
    return 0.0


# Experiment 1: a bigger context window reserves more memory for the KV cache
print("1) Memory reserved vs. context window")
for num_ctx in (2048, 8192, 32768):
    generate("hi", num_ctx, num_predict=1)
    print(f"   num_ctx={num_ctx:>6}: model uses {loaded_size_mb():>5.0f} MB in memory")

# Experiment 2: the longer the conversation so far, the slower each new token
print("\n2) Writing speed vs. how much text came before")
for repeats in (5, 150, 550):
    prompt = f"Note {random.randint(0, 10**9)}.\n" + FILLER * repeats + "\nWrite a short poem about foxes."
    r = generate(prompt, 16384)
    print(f"   {r['prompt_eval_count']:>5} tokens of history -> "
          f"{r['eval_count'] / (r['eval_duration'] / 1e9):>5.1f} tok/s writing")

# Experiment 3: repeat the same long prompt and the KV cache is reused
print("\n3) Same long prompt, sent twice")
prompt = f"Note {random.randint(0, 10**9)}.\n" + FILLER * 300 + "\nHow many foxes were mentioned?"
for attempt in ("first", "second"):
    r = generate(prompt, 16384, num_predict=20)
    print(f"   {attempt:<6} time: {r['prompt_eval_count']} prompt tokens ready "
          f"in {r['prompt_eval_duration'] / 1e9:>5.2f} s")
```

`num_ctx` is the **context window**: the most tokens the model will hold in memory for this chat. Ollama reserves KV cache space for all of it up front.

---

## Step 4: Run it

```bash
python3 kv_cache.py
```

✅ **You should see** something like this (2018 Intel i9 laptop, CPU only, Ollama 0.40.18):

```
1) Memory reserved vs. context window
   num_ctx=  2048: model uses   459 MB in memory
   num_ctx=  8192: model uses   588 MB in memory
   num_ctx= 32768: model uses   940 MB in memory

2) Writing speed vs. how much text came before
     120 tokens of history ->  58.7 tok/s writing
    2150 tokens of history ->  41.1 tok/s writing
    7750 tokens of history ->  19.6 tok/s writing

3) Same long prompt, sent twice
   first  time: 4249 prompt tokens ready in 20.11 s
   second time: 4249 prompt tokens ready in  0.03 s
```

---

## Step 5: Read the results

**Experiment 1: memory.** Going from a 2K to a 32K context window **doubled** the memory used, from 459 MB to 940 MB. Our hand calculation predicted about 380 MB of extra KV cache. The measured jump was about 480 MB; the rest is working space that also grows with the window.

**Experiment 2: speed.** With 120 tokens of history the model wrote at 59 tokens/s. With 7,750 tokens it fell to about 20, roughly **3× slower**, from the same model on the same machine. (We saw 15–20 across runs.) Every new token has to read through all those notes. That's why long chats slow down.

**Experiment 3: the good news.** The second time, the 4,249-token prompt was ready in **0.03 seconds instead of 20**, hundreds of times faster. Ollama noticed the prompt started with text it already had notes for, and **reused the KV cache** instead of reading it again. This is called **prompt caching**. It's why a chatbot doesn't re-read your whole conversation every time you hit send.

---

## What this means in practice

- **Start a new chat for a new topic.** A fresh chat is a small cache, and that means faster replies.
- **Don't set a bigger context window than you need.** It reserves memory even if you never use it.
- **Put fixed text first.** Instructions and documents that don't change should go at the *start* of the prompt so the cached notes can be reused. Prompt caching only works on a matching beginning.

## Recap

- The **KV cache** is the model's notes about every token so far.
- It grows with every token: about **12 KB per token** for this small model, and far more for big ones.
- A bigger cache means **more memory** and **slower writing**.
- **Prompt caching** reuses the notes when a prompt starts the same way, which can save huge amounts of time.

## Try this (optional)

- Run `python3 kv_cache.py qwen2.5:1.5b` (after `ollama pull qwen2.5:1.5b`). Use `ollama show --verbose` to calculate its KV cache per token first, then check it against the memory numbers.
- In experiment 3, change a word at the very **start** of the second prompt. Does the speed-up disappear?

**Next up, Part 3:** *Serving One Model to Many Users.* What happens when 8 people ask your model a question at the same moment? We'll load-test it and find out.

*Did your long-history speed drop as much as ours? Tell us in the comments.*
