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
