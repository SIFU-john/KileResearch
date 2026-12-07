# Base Model vs Assistant: The Map of How Models Are Made

*Kile Research · Build a Model: From Pretraining to RL · Part 1 · ~7 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part01/`](../../results/model-dev/part01/).

---

There are two downloadable files called `Qwen2.5-0.5B` and `Qwen2.5-0.5B-Instruct`. They're the same size and the same architecture, and they went through much of the same training. One is a **base model**; the other is an **assistant**.

We expected the base model to fail a simple question like "What is the capital of France?" by rambling or starting a quiz. It didn't. It answered "The capital of France is Paris." and stopped. Then we changed the prompt slightly, and it started inventing quiz questions.

What separates those two files, and why the difference is subtler than "one can chat and one can't", is the subject of this whole series.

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

Our run, on NVIDIA H100 80GB HBM3:

| Prompt | Base (raw) | Base (document style) | Instruct |
|---|---|---|---|
| "What is the capital of France?" | The capital of France is Paris. | The capital of France is Paris. A single-select problem: Is the question answered in a satisfactory fashion? Available options: (1). yes (2). no (1). | The capital of France is Paris. |
| "A shop sells pens at 3 dollars each…" | "…3 dollars/pen × 7 pens = 21 dollars. Therefore, the cost of 7 pens is `\(\boxed{21}\)` dollars." | "…The cost of 7 pens is 3 * 7 = $21. So the answer is 21. **Question: A certain store sells 200 pencils a day…**" (cut off at the limit) | "…3 dollars/pen × 7 pens = 21 dollars. Therefore, 7 pens would cost 21 dollars." |
| Stopped on its own (of 4) | 4 | 2 | 4 |

**What it means.** This isn't the result we predicted, and it's more interesting for it:

- **The base model answered all four plain questions sensibly and stopped every time**, just like Instruct. Even the haiku came out as a short poem.
- **The "Question: … Answer:" wrapper made it worse.** It stopped only 2 of 4 times. After answering the pens question correctly, it wrote a brand-new practice question and kept going. Its GPU haiku turned into "A Forceful Power" repeated until it hit the limit.

Our interpretation: modern base models aren't the pure "continue the web page" machines of the GPT-2 era. Their pretraining text evidently contains plenty of question-and-answer material, so a plain question often gets a plain answer. But a base model has no stable sense of **where its turn ends**. Give it a prompt that looks like the start of a worksheet, and it does what worksheets do: it writes more questions.

The real gap shows when we need a *specific format*. In Part 9, on 500 maths problems, this base model used the answer format we asked for only 4% of the time. One round of SFT took that to 99%. **The knowledge comes from pretraining; reliable behaviour comes from post-training.**

**Time and cost:** 31 s of run time on the H100, about $0.04 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this).

## Troubleshooting

- **Download is slow or fails**: run `export HF_HOME=/workspace/hf` so models are cached on the volume. Re-running then skips the download.
- **Instruct output includes text like `<|im_start|>`**: you're on an old `transformers` version. Reinstall with `pip install -r requirements.txt`.
- **Outputs differ slightly from ours**: greedy decoding is usually deterministic, but tiny numeric differences between GPUs and library versions can change a token, and then everything after it.

## Key takeaways

- A **base model** continues text, and a modern one often looks like it's answering. An **assistant** is a base model plus post-training, and it follows formats and ends its turn reliably.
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
