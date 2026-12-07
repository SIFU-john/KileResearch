# Base Model vs Assistant: The Map of How Models Are Made

*Kile Research · Build a Model: From Pretraining to RL · Part 1 · ~7 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

---

Download a model called `Qwen2.5-0.5B`, ask it "What is the capital of France?", and it may not answer. It might write another question, start a quiz, or ramble on about France.

Now download `Qwen2.5-0.5B-Instruct`. It has the same size and the same architecture, and much of the same training. Ask it the same question and it answers, then stops.

What happened between those two files is the subject of this whole series.

## Why it matters

When people say "an AI model", they usually mean the end product of a long pipeline. Each stage of that pipeline teaches something different, costs a different amount and fails in different ways. If you know which stage gives a model which ability, you can debug models, pick the right one to fine-tune, and see why "just add RL" isn't magic.

## The concept: four stages

```
 raw web text ──► PRETRAINING ──► base model        "continue this text"
                                      │
          example chats ──► SFT ──────┤             "answer in this format"
                                      │
   preferred vs rejected ──► DPO ─────┤             "prefer better answers"
                                      │
      a reward signal ──► RL (GRPO) ──┘             "find what scores well"
```

1. **Pretraining.** The model reads billions of tokens of text and learns to predict the next token. The result is a **base model**: it knows a lot, but its only skill is continuing text. Nearly all of the compute is spent here (Parts 2–7).
2. **Supervised fine-tuning (SFT).** We show it thousands of example conversations so it learns the format: when a question ends, an answer begins, and then it stops (Part 8).
3. **Preference tuning.** We show it pairs of answers, one better than the other, and it learns to lean towards the better kind. We'll use **DPO** (Part 10).
4. **Reinforcement learning (RL).** The model tries answers, a **reward** scores them, and it shifts towards what scores well. We'll use **GRPO**, the method behind DeepSeek's maths and reasoning models (Parts 9, 11, 12).

OpenAI described this SFT → preferences → RL recipe for InstructGPT in 2022, and versions of it are now standard. The labels vary between labs, but the order is the same.

**The plan for this series.** In Parts 2–7 we pretrain our own small model, **KileGPT** (about 124M parameters), so you see every piece. A model that small, trained for an hour, can't do grade-school maths, though, and RL can only amplify abilities that pretraining created. So for Parts 8–12 we switch to Qwen2.5-0.5B base, which has had far more pretraining, and we'll still run the same recipes on KileGPT to show you the difference.

## Hands-on

### What you need

- The pod and volume from [Part 0](00-your-gpu-lab-runpod-h100.md), with `setup_pod.sh` already run
- About 5 minutes, including two model downloads of about 1 GB each

### Step 1: Run the comparison

```bash
cd /workspace/KileResearch/labs/model-dev
bash part01/run.sh
```

The script ([`base_vs_instruct.py`](../../labs/model-dev/part01/base_vs_instruct.py)) asks four questions three ways:

- **base**: the raw question, sent to the base model
- **base, document style**: the same question wrapped as `Question: … Answer:`, sent to the base model
- **instruct**: the question in the Instruct model's **chat template**, the special tokens that mark who is speaking

Every model uses greedy decoding with the same settings, so the only difference is the model.

✅ **You should see** 12 prompt/answer pairs scroll by, each ending with `stopped=True` or `stopped=False`.

### Step 2: Count who stops on their own

Open `results/model-dev/part01/metrics.json` and look at `base_stopped_count`, `base_doc_style_stopped_count` and `instruct_stopped_count`.

✅ **You should see** three counts out of 4. An answer "stopped" if the model ended its turn before the 120-token limit.

## Expected results

Our run, on {{RESULT: part01.env.gpu_name}}:

| Prompt | Base (raw) | Base (document style) | Instruct |
|---|---|---|---|
| "What is the capital of France?" | {{RESULT: part01.samples.0.output}} | {{RESULT: part01.samples.4.output}} | {{RESULT: part01.samples.8.output}} |
| "A shop sells pens at 3 dollars each…" | {{RESULT: part01.samples.2.output}} | {{RESULT: part01.samples.6.output}} | {{RESULT: part01.samples.10.output}} |
| Stopped on its own (of {{RESULT: part01.n_prompts}}) | {{RESULT: part01.base_stopped_count}} | {{RESULT: part01.base_doc_style_stopped_count}} | {{RESULT: part01.instruct_stopped_count}} |

**What it means.** {{CHECK: we expect the base model to continue text instead of answering, and to rarely stop on its own; the document-style prompt to pull out a plausible answer more often; and Instruct to answer and stop every time. Rewrite to match the real outputs.}}

Our interpretation: **the knowledge comes from pretraining, and the behaviour comes from post-training.** The "Question: … Answer:" trick works because the base model has seen many web pages shaped like that. Post-training didn't need to teach it where Paris is. It taught the model when to answer and when to stop.

**Time and cost:** {{RESULT: part01.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate.}}

## Troubleshooting

- **Download is slow or fails**: run `export HF_HOME=/workspace/hf` so models are cached on the volume. Re-running then skips the download.
- **Instruct output includes text like `<|im_start|>`**: you're on an old `transformers` version. Reinstall with `pip install -r requirements.txt`.
- **Outputs differ slightly from ours**: greedy decoding is usually deterministic, but tiny numeric differences between GPUs and library versions can change a token, and then everything after it.

## Key takeaways

- A **base model** continues text. An **assistant** is a base model plus post-training.
- The pipeline is pretraining → SFT → preference tuning → RL, and each stage teaches a different thing.
- Pretraining provides the knowledge and almost all of the compute. Post-training shapes behaviour.
- RL can only amplify what pretraining created, which is why we switch to a stronger base model in Part 8.

## What's next

**Part 2** starts at the very beginning: where does pretraining text come from, and how do you clean a billion tokens of the web?

*Try your own prompts: add them to `PROMPTS` in the script and post the funniest base-model answer in the comments.*

## References

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT), 2022
- Qwen Team, [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115), 2024
- Hugging Face, [Chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating)
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (introduces GRPO), 2024
