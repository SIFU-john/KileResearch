# The OpenAI-Compatible API: Why Every AI Server Speaks One Language

*Kile Research · Beginner's Guide to Inference, Week 4 · Part 14 · ~8 min read*

<!--
Learning objective: after reading, you can explain why /v1/chat/completions works as a shared standard, and switch one client between two different inference servers by changing only BASE_URL.
Medium subtitle: One small Python client, two different servers, zero code changes
Medium tags: Artificial Intelligence, LLM, API, Ollama, Python
Delete this comment before publishing.
-->

---

So far we've called Ollama's own API: `/api/generate`, `/api/chat`, `/api/embed`. That ties every script we've written to one server.

Now suppose you outgrow Ollama. Maybe you want llama.cpp's server for finer control, vLLM on a GPU box, or a hosted API for production. Do you have to rewrite every client?

Usually you don't. Almost every inference server also speaks a second API with the same request shape: **OpenAI's Chat Completions format**. Today we prove it by running one small script against two different servers on our laptop and changing a single setting.

## Why it matters

- **No lock-in.** If your app speaks the shared format, switching engines is a config change, not a rewrite.
- **Reuse the ecosystem.** SDKs, agent frameworks and chat UIs that "support OpenAI" can usually point at your own server.
- **Fair comparisons.** To compare engines (we'll do that in Part 18), you want the *same* client and the *same* requests. A shared API gives you both.

## The concept: a shared plug shape

An **API** (Application Programming Interface) is the agreed format that two programs use to talk to each other. OpenAI's Chat Completions endpoint became popular early, so many tools were written against it. Server projects then copied its shape so that those tools would work with them too. Nobody had to sign a formal standard. It became a **de facto standard**, one that everyone follows because everyone else does.

*Analogy:* it's like a USB-C port. Different laptops have different insides, but they share the plug. The analogy breaks down at the edges, though: servers copy the core fields closely, but extras like tool calling or logprobs vary from server to server.

The core contract is small:

| Piece | What it is |
|---|---|
| `GET {BASE_URL}/models` | Lists the model names this server accepts |
| `POST {BASE_URL}/chat/completions` | Takes `model` and `messages` and returns `choices[0].message.content` |
| `"stream": true` | Sends the answer in pieces as **Server-Sent Events (SSE)**: lines starting with `data: {...}`, ending with `data: [DONE]` |
| `Authorization: Bearer <key>` | Hosted APIs check it. Local servers usually ignore it |

**`BASE_URL`** is everything before `/chat/completions`. For Ollama it's `http://localhost:11434/v1`. For llama.cpp's server it's `http://localhost:8080/v1`. Change it, and the same code talks to a different engine:

```
          your client (one script)
                 │  POST /chat/completions
       ┌─────────┼──────────────┐
       ▼         ▼              ▼
    Ollama   llama-server   vLLM / hosted API
    :11434      :8080        (untested here)
```

## Hands-on: one client, two servers

### What you need

- Ollama running, with `qwen2.5:0.5b` pulled ([Part 1](01-run-your-first-llm-locally.md))
- Python 3 (standard library only)
- llama.cpp's prebuilt `llama-server` (a 13 MB download). We reuse the model file Ollama already has, so there's no second model download.
- The script: [scripts/openai_compat_client.py](../scripts/openai_compat_client.py)

The script reads three settings from environment variables: `BASE_URL`, `MODEL` and `API_KEY`. It lists models, asks one question without streaming, then asks it again with streaming. Here's the heart of the streaming loop:

```python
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
    print(piece, end="", flush=True)
```

Notice the `or ""`. It matters, as we'll see.

### Step 1: Call Ollama's `/v1` endpoint

```bash
MODEL=qwen2.5:0.5b python3 scripts/openai_compat_client.py
```

✅ **You should see** a list of your local models, then the same one-sentence answer twice: once all at once and once streamed word by word. Each answer is followed by a stats line.

### Step 2: Get llama.cpp's server

Download the prebuilt build for your platform from the [llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases) and unpack it. We used build `b12999`, file `llama-b12999-bin-macos-x64.tar.gz`:

```bash
tar xzf llama-b12999-bin-macos-x64.tar.gz
./llama-b12999/llama-server --version
```

✅ **You should see** `version: ... (build 12999, ...)`. On Apple Silicon, use the `macos-arm64` file instead, or try `brew install llama.cpp` (**untested** by us; see Troubleshooting).

### Step 3: Start it on the same model file

Ollama stores models as GGUF files. Ask Ollama where its copy is:

```bash
ollama show --modelfile qwen2.5:0.5b | grep '^FROM'
```

Then start `llama-server` on that file, on port 8080:

```bash
./llama-b12999/llama-server -m <path-from-FROM-line> \
  --alias qwen2.5-0.5b --port 8080 -c 2048 -t 6
```

✅ **You should see** `curl -s localhost:8080/health` return `{"status":"ok"}`.

### Step 4: Change one setting, run again

```bash
BASE_URL=http://localhost:8080/v1 MODEL=qwen2.5-0.5b \
  python3 scripts/openai_compat_client.py
```

✅ **You should see** `Models : qwen2.5-0.5b` and the same answer as in Step 1. No code changed.

### Step 5 (optional): A hosted API

The same script should work against a hosted provider:

```bash
BASE_URL=https://api.openai.com/v1 API_KEY=sk-... MODEL=gpt-4o-mini \
  python3 scripts/openai_compat_client.py
```

This step is **untested**. We didn't run it, so we can't show you its output. Never paste a real key into a shared script or a screenshot.

## Expected results

Our test rig: Intel Core i9-8950HK (6 cores, CPU only), 16 GB RAM, macOS 15.7.9, Ollama 0.40.18, llama.cpp build b12999, model `qwen2.5:0.5b` (Q4_K_M). Prompt: *"In one sentence, what is an API?"*, `temperature=0`, `max_tokens=60`.

**Measured:** both servers returned the same text, word for word (stats line trimmed):

```
An API (Application Programming Interface) is a set of rules and
protocols that allows different software applications to communicate
with each other.
[object=chat.completion finish=stop prompt_tokens=38 completion_tokens=26]
```

Both reported 38 prompt tokens and 26 completion tokens. That makes sense: both servers loaded the *same GGUF file*, and `temperature=0` makes the output repeatable.

**Measured, but where they differ:**

| What we checked | Ollama | llama-server |
|---|---|---|
| `/v1/models` | all 7 of our local models | just the one loaded (`qwen2.5-0.5b`) |
| A `model` name it doesn't know | `404`, `model 'qwen9:7b' not found` | Ignored. It answered with its loaded model |
| First stream chunk | `{"role":"assistant","content":"Hello"}` | `{"role":"assistant","content":null}` |
| `system_fingerprint` | `fp_ollama` | `b12999-66f43d51f` |

That third row is why we wrote `or ""`. Without it, `print(None)` would crash on llama-server but not on Ollama. **Our interpretation:** "compatible" means the core fields match. Your client should still be forgiving about small details.

We don't compare speed here. Our machine was swapping heavily (about 13 GB of swap in use), and the same warm, non-streaming request on Ollama took anywhere from 1.8 s to 9.0 s. Part 18 is where we benchmark engines properly.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `HTTP 404 ... /models: 404 page not found` | `BASE_URL` is missing `/v1` | Use `http://localhost:11434/v1` |
| `HTTP 404 ... model '...' not found` | Ollama doesn't have that model name | Check `ollama list`. Use the exact tag, e.g. `qwen2.5:0.5b` |
| `Can't reach ...: Connection refused` | Server not running, or wrong port | Start it. Check the port (11434 for Ollama, 8080 for our llama-server) |
| `brew install llama.cpp` fails on an Intel Mac | We hit this: no prebuilt Homebrew package, and the source build needs current Xcode Command Line Tools | Use the prebuilt release from Step 2 |
| macOS blocks `llama-server` from opening | Browser downloads are quarantined by Gatekeeper | Download with `curl` as we did. Allowing it in System Settings → Privacy & Security should also work (**untested**) |

## Key takeaways

- `/v1/chat/completions` is a **de facto standard**: Ollama, llama.cpp, vLLM and many hosted APIs accept the same request shape.
- Swapping backends becomes a **config change**: `BASE_URL`, `MODEL` and sometimes `API_KEY`.
- **Streaming** is just SSE: `data: {...}` lines with a `delta`, ending in `data: [DONE]`.
- "Compatible" isn't "identical." Model names, error handling and stream details differ, so write a tolerant client.
- Same weights and `temperature=0` gave us identical answers from two different engines.

## What's next

**Next up, Part 15:** *Your First Model on Kubernetes.* We'll run Ollama on minikube behind a Service. Because we speak the shared API, this same script will talk to it with one more `BASE_URL` change.

*Try the client against another server, like LM Studio, vLLM or a hosted API, and tell us in the comments what differed.*

---

**References**

1. [Ollama: OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility): which `/v1` endpoints and fields Ollama supports.
2. [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md): `llama-server` flags and its OpenAI-compatible routes.
3. [OpenAI API reference: Chat Completions](https://platform.openai.com/docs/api-reference/chat): the original request and response format.
4. [vLLM: OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html): the same API on a GPU serving engine.
5. [MDN: Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events): the `data:` line format used for streaming.

*Code for this article: [scripts/openai_compat_client.py](https://github.com/SIFU-john/KileResearch/blob/main/scripts/openai_compat_client.py) · MIT licensed*
