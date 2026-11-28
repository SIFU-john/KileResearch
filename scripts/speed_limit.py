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
