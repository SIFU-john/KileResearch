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
