"""Predict the decode speed limit (bandwidth / model size), then measure it.

Usage: python3 speed_limit.py BANDWIDTH_GBPS [model ...]
Example: python3 speed_limit.py 38.4
"""
import json
import random
import statistics
import sys
import urllib.request

OLLAMA = "http://localhost:11434"
if len(sys.argv) < 2:
    raise SystemExit("Usage: python3 speed_limit.py BANDWIDTH_GBPS [model ...]")
BANDWIDTH = float(sys.argv[1])  # your memory bandwidth in GB/s (spec sheet)
MODELS = sys.argv[2:] or [
    "qwen2.5:0.5b",                # 4-bit
    "qwen2.5:0.5b-instruct-q8_0",  # 8-bit
    "qwen2.5:0.5b-instruct-fp16",  # 16-bit
]
RUNS = 3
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


print(f"Memory bandwidth: {BANDWIDTH} GB/s\n")
print(f"{'model':<28} | {'size GB':>7} | {'predicted':>9} | {'read tok/s':>10} | "
      f"{'write tok/s':>11} | {'% of limit':>10}")
for model in MODELS:
    size = model_size_gb(model)
    predicted = BANDWIDTH / size  # each new token reads the whole model once
    post("/api/generate", {"model": model, "prompt": "hi", "stream": False,
                           "options": {"num_predict": 1}})  # warm-up: load the model
    reads, writes = [], []
    for _ in range(RUNS):
        # A random first line stops Ollama reusing cached work from an earlier run
        prompt = f"Request {random.randint(0, 10**9)}.\n{PROMPT}"
        r = post("/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                   "options": {"temperature": 0, "num_predict": 100}})
        reads.append(r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9))
        writes.append(r["eval_count"] / (r["eval_duration"] / 1e9))
    read_tps, write_tps = statistics.median(reads), statistics.median(writes)
    print(f"{model:<28} | {size:>7.2f} | {predicted:>9.1f} | {read_tps:>10.0f} | "
          f"{write_tps:>11.1f} | {100 * write_tps / predicted:>9.0f}%")
