# Serving One Model to Many Users: Batching, Explained With a Load Test

*By Kile Research · Inference for Beginners, Week 2 · Part 3 of 4 · ~7 min read*

---

So far, every experiment in this series has had one user: you. Real AI products don't work like that. Hundreds of people send questions at the same moment.

So what happens when 8 people hit your model at once? Does everyone wait in line? Does the server fall over? Today you'll find out with a **load test**, and you'll discover a trick called **batching** that gets almost 2× more work out of the same laptop for free.

## What you need

- Ollama and `qwen2.5:0.5b` from [Week 1, Part 1](01-run-your-first-llm-locally.md)
- Python 3, nothing to install
- **Two terminal windows**

---

## Step 1: Understand the idea

Remember the big lesson from [Part 1](05-memory-not-math.md): when writing, the model spends most of its time **fetching its own parameters from memory**, not doing math.

Now imagine 4 users are waiting. There are two ways to serve them:

- **One at a time (a taxi):** fetch the whole model, make one token for user A. Fetch it again for user B, and so on.
- **Batching (a bus):** fetch the whole model **once**, and make one token for **all four users** in that same trip.

The trip to memory is the expensive part. With batching, it's shared. The extra math for more users is cheap, at least until the hardware runs out of math power.

In Ollama, the setting that controls this is `OLLAMA_NUM_PARALLEL`: how many requests the model works on at the same time.

---

## Step 2: Create the load-test script

Save this as `load_test.py`. It sends several questions at the **same moment** (using threads), then reports how long users waited and how many tokens per second the server produced in total.

```python
"""Send several requests at the same time and measure what each user and the server experience."""
import json
import sys
import threading
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:11434"
USERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
MODEL = "qwen2.5:0.5b"
QUESTIONS = [
    "Explain what a CPU does in three sentences.",
    "Explain what RAM does in three sentences.",
    "Explain what a hard drive does in three sentences.",
    "Explain what a network card does in three sentences.",
    "Explain what a power supply does in three sentences.",
    "Explain what a motherboard does in three sentences.",
    "Explain what a cooling fan does in three sentences.",
    "Explain what a keyboard does in three sentences.",
]


def ask(question: str, results: list) -> None:
    body = json.dumps({"model": MODEL, "prompt": question, "stream": False,
                       "options": {"temperature": 0, "num_predict": 100}}).encode()
    req = urllib.request.Request(URL + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req) as resp:
        r = json.loads(resp.read())
    results.append({"wait_s": time.perf_counter() - start, "tokens": r["eval_count"]})


ask("hi", [])  # warm-up so model loading isn't counted

results: list = []
threads = [threading.Thread(target=ask, args=(QUESTIONS[i % len(QUESTIONS)], results))
           for i in range(USERS)]
start = time.perf_counter()
for t in threads:
    t.start()
for t in threads:
    t.join()
elapsed = time.perf_counter() - start

waits = sorted(r["wait_s"] for r in results)
total_tokens = sum(r["tokens"] for r in results)
print(f"{USERS} users at once -> all done in {elapsed:.1f} s")
print(f"  fastest user waited {waits[0]:.1f} s, slowest waited {waits[-1]:.1f} s")
print(f"  server throughput: {total_tokens / elapsed:.0f} tokens/s in total")
```

Two words we'll use:

- **Latency:** how long *one user* waits.
- **Throughput:** how much work the *server* gets done per second, across everyone.

---

## Step 3: Start a test server with no batching

We'll run a second, temporary Ollama server on port **11435**, so your normal one stays untouched. In **terminal 1**:

```bash
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=1 ollama serve
```

✅ **You should see** log lines scroll by, ending with something like `Listening on 127.0.0.1:11435`. Leave it running.

---

## Step 4: Load-test it

In **terminal 2**, run the test with 1, 4 and 8 users:

```bash
python3 load_test.py http://127.0.0.1:11435 1
python3 load_test.py http://127.0.0.1:11435 4
python3 load_test.py http://127.0.0.1:11435 8
```

✅ **You should see** something like this (2018 Intel i9 laptop, CPU only, Ollama 0.40.18):

```
1 users at once -> all done in 1.2 s
  fastest user waited 1.2 s, slowest waited 1.2 s
  server throughput: 55 tokens/s in total
4 users at once -> all done in 5.9 s
  fastest user waited 1.6 s, slowest waited 5.9 s
  server throughput: 57 tokens/s in total
8 users at once -> all done in 12.2 s
  fastest user waited 1.4 s, slowest waited 12.2 s
  server throughput: 56 tokens/s in total
```

**Everyone waits in line.** Throughput is stuck at about 56 tokens/s however many users show up. The 8th user waited **12 seconds** for a 1-second answer.

---

## Step 5: Turn on batching

Stop the server in terminal 1 with **Ctrl+C**, then restart it with 4 parallel slots:

```bash
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4 ollama serve
```

Run the same three tests in terminal 2.

✅ **You should see** something like:

```
1 users at once -> all done in 1.2 s
  fastest user waited 1.2 s, slowest waited 1.2 s
  server throughput: 56 tokens/s in total
4 users at once -> all done in 3.6 s
  fastest user waited 2.4 s, slowest waited 3.6 s
  server throughput: 86 tokens/s in total
8 users at once -> all done in 6.9 s
  fastest user waited 1.7 s, slowest waited 6.9 s
  server throughput: 99 tokens/s in total
```

Across repeat runs we got 78–86 tokens/s with 4 users and 92–99 with 8.

---

## Step 6: Read the results

**1. Same hardware, nearly 2× the throughput.** With 8 users, the server went from about 56 to about 95 tokens/s. Nothing changed except sharing each trip to memory between several users.

**2. The slowest user got their answer almost twice as fast**: 12.2 s down to 6.9 s.

**3. But nothing is free.** With batching, the fastest user waited *longer* (1.6 s → 2.4 s with 4 users), because their answer is now made alongside three others. Batching trades a little speed for each person for a lot more speed overall.

**4. It costs memory.** Run `OLLAMA_HOST=127.0.0.1:11435 ollama ps` while the server is up. We saw **682 MB** with 4 slots and **885 MB** with 8. Each slot needs its own KV cache from [Part 2](06-kv-cache-explained.md).

**5. A CPU runs out of math quickly.** Going from 4 to 8 slots added only a little more throughput. Our laptop had no math power left over. GPUs have far more, which is why batching on a GPU can serve dozens of users at once.

Production serving tools like [vLLM](https://docs.vllm.ai/) take this further with **continuous batching**: new requests join the bus at every stop, instead of waiting for the current batch to finish.

When you're done, stop the test server with **Ctrl+C**.

---

## Recap

- **Latency** is one user's wait. **Throughput** is the server's total output. You usually trade one for the other.
- **Batching** shares each trip to memory between several users, so throughput goes up on the same hardware.
- In Ollama, `OLLAMA_NUM_PARALLEL` controls how many requests are batched together.
- Each parallel slot needs its own **KV cache**, so more slots mean more memory.

## Troubleshooting

- **`HTTP Error 404` on the test server:** it can't find your downloaded models. Add `OLLAMA_MODELS=~/.ollama/models` to the start of the `ollama serve` command (on Linux the default folder may be different, for example `/usr/share/ollama/.ollama/models`).
- **`address already in use`:** another server is already on port 11435. Pick another port, like 11436, in both terminals.

## Try this (optional)

- Try 16 users with `OLLAMA_NUM_PARALLEL=8`. Where does throughput stop growing on your machine?
- Change `num_predict` to 300 (longer answers). Does batching help more or less?

**Next up, Part 4:** *Your First Mini-Evaluation.* We've spent two weeks measuring speed. But a fast model that gives wrong answers is useless. Let's test quality.

*What throughput did you get with 8 users? Share your before-and-after numbers in the comments.*
