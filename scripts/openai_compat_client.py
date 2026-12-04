"""One client, any OpenAI-compatible server (Part 14).

Talks to POST {BASE_URL}/chat/completions and GET {BASE_URL}/models, the
request shape that Ollama, llama.cpp's llama-server, vLLM and many hosted
APIs all accept. To switch servers you change BASE_URL (and maybe MODEL and
API_KEY). The code stays the same. Python standard library only.

Usage:
    python3 openai_compat_client.py                 # Ollama on localhost:11434
    python3 openai_compat_client.py "Your prompt"   # ask your own question
    BASE_URL=http://localhost:8080/v1 MODEL=any python3 openai_compat_client.py
    BASE_URL=https://api.openai.com/v1 API_KEY=sk-... MODEL=gpt-4o-mini \\
        python3 openai_compat_client.py             # hosted (untested by us)
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://localhost:11434/v1").rstrip("/")
# Hosted APIs check the key; local servers ignore it.
API_KEY = os.environ.get("API_KEY", "not-needed-locally")
MODEL = os.environ.get("MODEL", "qwen2.5:1.5b")
PROMPT = sys.argv[1] if len(sys.argv) > 1 else \
    "In one sentence, what is an API?"

HEADERS = {"Content-Type": "application/json",
           "Authorization": f"Bearer {API_KEY}"}


def call(path, body=None):
    """Send a request and return the raw response object."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE_URL + path, data=data, headers=HEADERS)
    try:
        return urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as e:  # show the server's own error message
        detail = e.read().decode()[:300]
        sys.exit(f"HTTP {e.code} from {req.full_url}: {detail}")
    except urllib.error.URLError as e:
        sys.exit(f"Can't reach {BASE_URL}: {e.reason}. Is the server running?")


def list_models():
    with call("/models") as resp:
        return [m["id"] for m in json.load(resp)["data"]]


def chat(messages):
    """Non-streaming: one JSON object comes back when the answer is done."""
    body = {"model": MODEL, "messages": messages,
            "temperature": 0, "max_tokens": 60}
    with call("/chat/completions", body) as resp:
        return json.load(resp)


def chat_stream(messages):
    """Streaming: Server-Sent Events, one 'data: {...}' line per chunk."""
    body = {"model": MODEL, "messages": messages,
            "temperature": 0, "max_tokens": 60, "stream": True}
    start, first, chunks = time.perf_counter(), None, 0
    with call("/chat/completions", body) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue              # skip blank keep-alive lines
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":   # the server's "I'm finished" marker
                break
            chunk = json.loads(payload)
            if not chunk.get("choices"):
                continue              # some servers send a usage-only chunk
            piece = chunk["choices"][0]["delta"].get("content") or ""
            if piece:
                first = first or time.perf_counter()
                chunks += 1
                print(piece, end="", flush=True)
    total = time.perf_counter() - start
    print()
    return (first - start if first else float("nan")), total, chunks


if __name__ == "__main__":
    print(f"Server : {BASE_URL}")
    print(f"Models : {', '.join(list_models())}")
    print(f"Model  : {MODEL}")
    msgs = [{"role": "user", "content": PROMPT}]

    print("\n--- non-streaming ---")
    t0 = time.perf_counter()
    reply = chat(msgs)
    elapsed = time.perf_counter() - t0
    print(reply["choices"][0]["message"]["content"])
    u = reply.get("usage", {})
    print(f"[object={reply.get('object')} model={reply.get('model')} "
          f"finish={reply['choices'][0].get('finish_reason')} "
          f"prompt_tokens={u.get('prompt_tokens')} "
          f"completion_tokens={u.get('completion_tokens')} "
          f"time={elapsed:.2f}s]")

    print("\n--- streaming ---")
    ttft, total, n = chat_stream(msgs)
    print(f"[chunks={n} first_token={ttft:.2f}s total={total:.2f}s]")
