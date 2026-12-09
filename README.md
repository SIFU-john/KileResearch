# Kile Research

## Beginner's Guide to Inference

Hands-on, beginner-friendly guides to how AI models actually run. Each article teaches **one idea**, takes 5–10 minutes to follow, and ends with something you built and measured yourself.

The articles are published on Medium. This repo holds the article sources, runnable code and configs, so you can reproduce what you read.

**Who it's for:** developers, IT and cloud folks, and curious learners with a beginner-to-intermediate grasp of AI.
**Cadence:** 4 articles per week (Mon / Tue / Thu / Fri).
**Where we're going:** from "I can run a model" to "I can build, evaluate and deploy a small AI service."

```
Week 1  Run it        → local model, tokens, speed, quantization
Week 2  Understand it → memory bandwidth, KV cache, batching, evals
Week 3  Build with it → embeddings, RAG, chunking, tool calling
Week 4  Deploy it     → Docker, OpenAI-compatible APIs, Kubernetes, production readiness
Week 5  Scale it      → transformer internals, serving engines, speculative decoding, benchmarking
```

**Status key:** ✅ Written (source in this repo) · 📝 Planned

---

## Week 1: Run it ✅

| # | Article | You walk away able to... | Code | Status |
|---|---|---|---|---|
| 1 | [Run Your First AI Model on Your Own Laptop](articles/01-run-your-first-llm-locally.md) | Run a local model and call it from Python | [`hello_llm.py`](scripts/hello_llm.py) | ✅ Written |
| 2 | [Tokens: The Hidden Unit That Controls AI Cost and Speed](articles/02-tokens-explained.md) | Count tokens and explain context windows | [`count_tokens.py`](scripts/count_tokens.py) | ✅ Written |
| 3 | [How Fast Is Your AI, Really?](articles/03-measure-inference-speed.md) | Benchmark TTFT, tok/s and cold starts | [`benchmark.py`](scripts/benchmark.py) | ✅ Written |
| 4 | [Quantization: Make a Model 2× Faster by "Rounding" It](articles/04-quantization-explained.md) | Pick a quantization level with data | [`benchmark.py`](scripts/benchmark.py) | ✅ Written |

Week 1 test rig: Ollama 0.40.11 · Intel Core i9-8950HK (CPU only, no GPU) · macOS · Python 3 standard library.

## Week 2: Understand it (Nov 9–13) 📝

| # | Date | Working title | Status |
|---|---|---|---|
| 5 | Mon 11/9 | Why AI Speed Is a Memory Problem, Not a Math Problem | 📝 Planned |
| 6 | Tue 11/10 | The KV Cache: Why Long Chats Get Slower | 📝 Planned |
| 7 | Thu 11/12 | One Model, Many Users: Batching Explained with a Load Test | 📝 Planned |
| 8 | Fri 11/13 | Your First AI Evaluation: Test Quality, Not Just Speed | 📝 Planned |

## Week 3: Build with it (Nov 16–20) 📝

| # | Date | Working title | Status |
|---|---|---|---|
| 9 | Mon 11/16 | Embeddings: How AI Turns Meaning into Numbers | 📝 Planned |
| 10 | Tue 11/17 | Build a RAG System in ~100 Lines of Python | 📝 Planned |
| 11 | Thu 11/19 | Why Your RAG Gives Wrong Answers: Chunking | 📝 Planned |
| 12 | Fri 11/20 | [Tool Calling: Teaching a Model to Use Functions](articles/11-tool-calling.md) ([`tool_calling.py`](scripts/tool_calling.py), [results](results/11-tool-calling.md)) | ✅ Written |

## Week 4: Deploy it (Nov 23–25) 📝

| # | Date | Working title | Status |
|---|---|---|---|
| 13 | Mon 11/23 | Put Your Model in a Container | 📝 Planned |
| 14 | Tue 11/24 | The OpenAI-Compatible API: Why Every AI Server Speaks One Language | 📝 Planned |
| 15 | Wed 11/25 | Your First Model on Kubernetes | 📝 Planned |
| 16 | Wed 11/25 | Production-Ready Inference: Health Checks, Timeouts and Warm-Up | 📝 Planned |

US Thanksgiving week: Parts 15 and 16 both go out on Wednesday.

## Week 5: Scale it (Nov 30 – Dec 4) 📝

| # | Date | Working title | Status |
|---|---|---|---|
| 17 | Mon 11/30 | Follow One Token Through a Transformer | 📝 Planned |
| 18 | Tue 12/1 | Ollama vs vLLM: What Serving Engines Actually Do Differently | 📝 Planned |
| 19 | Thu 12/3 | Speculative Decoding: Guess Fast, Check Once | 📝 Planned |
| 20 | Fri 12/4 | How to Benchmark AI Like a Researcher | 📝 Planned |

Titles for Weeks 2–5 are working titles and may change before publishing.

---

## Build a Model: From Pretraining to RL 📝 (drafts)

A hands-on series that builds a language model from raw web text to reinforcement learning, one concept per part, on a single rented H100. In Parts 1–7 you pretrain your own ~124M-class GPT (**KileGPT**). In Parts 8–12 the same post-training recipes run on Qwen2.5-0.5B base, with KileGPT alongside for comparison.

**Status:** all 13 parts have run on 1× H100 80GB (SXM), and every number in the articles comes from [`results/model-dev/`](results/model-dev/). The whole series took 3.0 GPU-hours of script time, about $13.36 at $4.40 per GPU-hour. All result checks are resolved; the articles are ready for final review. See the [runbook](labs/model-dev/RUNBOOK.md).

| # | Article | One concept | Lab |
|---|---|---|---|
| 0 | [Your GPU Lab: An H100 on RunPod in 10 Minutes](articles/model-dev/00-your-gpu-lab-runpod-h100.md) | Pods, volumes, cost control | [`part00`](labs/model-dev/part00/) |
| 1 | [Base Model vs Assistant](articles/model-dev/01-base-model-vs-assistant.md) | Pretrain → SFT → preferences → RL | [`part01`](labs/model-dev/part01/) |
| 2 | [Where Pretraining Data Comes From](articles/model-dev/02-where-pretraining-data-comes-from.md) | Filtering, dedup, splits | [`part02`](labs/model-dev/part02/) |
| 3 | [Train Your Own Tokenizer](articles/model-dev/03-train-your-own-tokenizer.md) | BPE | [`part03`](labs/model-dev/part03/) |
| 4 | [A GPT in 200 Lines](articles/model-dev/04-a-gpt-in-200-lines.md) | The transformer, end to end | [`part04`](labs/model-dev/part04/) |
| 5 | [Making Training Fast on an H100](articles/model-dev/05-making-training-fast-on-h100.md) | bf16, flash attention, compile, MFU | [`part05`](labs/model-dev/part05/) |
| 6 | [The Pretraining Run](articles/model-dev/06-the-pretraining-run.md) | AdamW, warmup + cosine, checkpoints | [`part06`](labs/model-dev/part06/) |
| 7 | [Did It Learn?](articles/model-dev/07-did-it-learn.md) | Perplexity, HellaSwag, scaling | [`part07`](labs/model-dev/part07/) |
| 8 | [SFT: Teaching a Base Model the Format](articles/model-dev/08-sft-teaching-the-format.md) | Chat templates, loss masking | [`part08`](labs/model-dev/part08/) |
| 9 | [Rewards: How Do We Score an Answer?](articles/model-dev/09-rewards-scoring-answers.md) | Verifiable rewards, pass@k | [`part09`](labs/model-dev/part09/) |
| 10 | [Preference Tuning With DPO](articles/model-dev/10-preference-tuning-dpo.md) | Chosen/rejected pairs | [`part10`](labs/model-dev/part10/) |
| 11 | [From Policy Gradients to GRPO](articles/model-dev/11-policy-gradients-to-grpo.md) | Advantages, group baselines, KL | [`part11`](labs/model-dev/part11/) |
| 12 | [When RL Goes Wrong](articles/model-dev/12-when-rl-goes-wrong.md) | Reward hacking, the full scoreboard | [`part12`](labs/model-dev/part12/) |

Our trained KileGPT is on the Hugging Face Hub: [`sifujohn/kilegpt-124m`](https://huggingface.co/sifujohn/kilegpt-124m) (pretrained) and [`sifujohn/kilegpt-124m-sft`](https://huggingface.co/sifujohn/kilegpt-124m-sft) (after SFT).

Reference hardware: 1× H100 80GB on RunPod. Labs use PyTorch and the pinned packages in [`labs/model-dev/requirements.txt`](labs/model-dev/requirements.txt).

---

## Repo layout

```
articles/    article sources (Markdown), one file per part: NN-short-name.md (Build a Model: articles/model-dev/)
scripts/     runnable code for each article (Python standard library unless noted)
results/     where to find reported results
deploy/      Docker and Kubernetes files (Week 4)
templates/   article and results-log templates
labs/        GPU labs for Build a Model (labs/model-dev/: kilegpt package, partNN/ scripts, RUNBOOK.md)
STYLE.md     house style and Definition of Done for every article
```

## Run the code

Most scripts need only Python 3 and a local [Ollama](https://ollama.com) install:

```bash
git clone https://github.com/SIFU-john/KileResearch.git
cd KileResearch
ollama pull qwen2.5:0.5b
python3 scripts/hello_llm.py
```

Each article lists its exact prerequisites in a **What you need** section.

## Contributing your numbers

Ran a benchmark on your own machine? Open an issue with your hardware, versions and output. We'd love to compare numbers. Spotted a mistake? Issues and pull requests are welcome.

## License

Code and content are released under the [MIT License](LICENSE). © 2026 Kile Research.
