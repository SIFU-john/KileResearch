# SFT: Teaching a Base Model the Format

*Kile Research · Build a Model: From Pretraining to RL · Part 8 · ~8 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part08/`](../../results/model-dev/part08/).

---

In Part 1, a base model given a question rambled on instead of answering. That's the problem we fix today.

The fix is **supervised fine-tuning (SFT)**: show the model a few thousand examples of exactly the behaviour you want, and train on them with the same next-token loss as pretraining, with one important twist.

We do it twice: on **Qwen2.5-0.5B base**, the stronger model we'll carry through the rest of the series, and on **our own KileGPT**, to see what SFT can and can't do.

## Why it matters

SFT is the cheapest, most reliable step in post-training. It turns "continues text" into "answers in a fixed format, then stops", and the RL in Parts 11–12 depends on that, because a reward can only score answers it can find. It's also where most fine-tuning projects in industry begin and, often, end.

## The concept: chat templates and loss masking

**Our task.** From here on we use **GSM8K**, grade-school maths word problems whose reference answers end with `#### <number>`. We split it once and keep the split for every later part:

| Split | Problems | Used for |
|---|---|---|
| `sft` | 5,000 training problems with worked solutions | This part |
| `rl` | the other 2,473 training problems | DPO and GRPO (Parts 10–12) |
| `eval` | 500 fixed test problems | Scoring every model (Parts 8–12) |

**Chat templates.** A conversation is flattened into one token sequence with special markers for who is speaking. Qwen's template looks like this:

```
<|im_start|>system\nYou are a helpful assistant.<|im_end|>
<|im_start|>user\n{question}\n\nSolve the problem step by step. Then write the final answer on its own line as '#### <number>'.<|im_end|>
<|im_start|>assistant\n{worked solution ... #### 72}<|im_end|>
```

The model must learn to produce the assistant part and then the `<|im_end|>` token, which is how it learns to **stop**. KileGPT uses the `<|user|>`, `<|assistant|>` and `<|end|>` tokens we reserved in Part 3.

**Loss masking.** In pretraining, every token is a prediction target. In SFT we **mask** the prompt: the loss only counts the assistant's tokens.

```
tokens:  <system> <user> Janet's ducks lay 16 eggs ... <assistant> She has 16-3-4=9 ... #### 18 <end>
loss:      0  0    0    0     0    0   0  0   ...    0           1   1   1  ...  1   1   1   1
```

Our interpretation: we want the model to learn how to *answer*, not to imitate users. Masking also stops long prompts from drowning out the answer tokens in the average. We test the claim by training a second copy *without* masking.

## Hands-on

### What you need

- Parts 6–7 done (for the KileGPT comparison)
- About 22 minutes on the H100 (ours: 21.9 min for all five steps)

### Step 1: Run SFT

```bash
cd /workspace/KileResearch/labs/model-dev
bash part08/run.sh
```

The script ([`sft.py`](../../labs/model-dev/part08/sft.py), loop in [`kilegpt/sft.py`](../../labs/model-dev/kilegpt/sft.py)) does five things in order:

1. Evaluates Qwen base.
2. Runs masked SFT for 2 epochs and saves the result as `/workspace/models/qwen-sft`.
3. Runs unmasked SFT on a fresh copy, for comparison.
4. Evaluates KileGPT.
5. Runs masked SFT on KileGPT and evaluates it again.

✅ **You should see** `eval on 500: strict acc …, format …` lines after each model, and `sft step …` lines with a falling loss.

### Step 2: Compare one answer before and after

In `results/model-dev/part08/metrics.json`, compare `qwen_base.examples` with `qwen_sft.examples`.

✅ **You should see** the same question answered in a rambling style before SFT and in the worked-solution-then-`####` style after.

## Expected results

One training example has 85 prompt tokens and 63 answer tokens, so with masking only 42.6% of its tokens count towards the loss. We trained on 5,000 examples (964,283 tokens per epoch).

Scores on the 500 test problems ("format" = the answer contains `#### <number>`; "accuracy" = that number is correct):

| Model | Format | Accuracy |
|---|---|---|
| Qwen2.5-0.5B base | 4.0% | 1.0% |
| + SFT, masked | 99.0% | **33.6%** |
| + SFT, no masking | 98.6% | 36.4% |
| KileGPT base | 0.0% | 0.0% |
| KileGPT + SFT | 81.0% | 2.6% |

![SFT training loss for Qwen2.5-0.5B and KileGPT](../../results/model-dev/part08/sft_loss.png)

Both answers below are to the first test problem (the correct answer is 18). Both are wrong, but notice the *shape*: worked steps, then `#### <number>`.

Qwen after SFT:

> She eats 3 eggs a day and she has 16 eggs so she eats 3*16 = 48 eggs a day She bakes 4 muffins a day and she has 16 eggs so she bakes 4*16 = 64 muffins a day … *(continues)*

KileGPT after SFT:

> First find the total number of eggs Janet eats each day: 16 eggs/day * 16 eggs/day = 24 eggs Then find the total number of eggs Janet eats each day: 24 eggs * 6 eggs/day = 24 eggs Then add the number of eggs Janet eats each day to find the total number of eggs she makes each day: 24 eggs + 24 eggs = 48 eggs #### 48

**What it means.** Three findings:

- **SFT fixed the format almost completely.** Qwen's format rate went from 4.0% to 99.0%, and accuracy from 1.0% to 33.6%. With the alternative, lenient parser, accuracy also rose from 23.6% to 33.6%. The experiment shows a large gain in format compliance but does not isolate how much of the accuracy gain came from formatting. Average answer length also fell from 411 to 94 tokens.
- **Loss masking made no measurable difference here.** The unmasked copy scored 36.4% against 33.6% for the masked one. That 2.8-point gap is within the noise for 500 problems (about one standard error of a difference is 3 points), so we can't call a winner. Our interpretation: GSM8K prompts are short and similar to each other, so learning to predict them costs the model little. Masking matters more when prompts are long or varied, such as documents in RAG or multi-turn chats. We still mask, because it's the standard default and never hurt.
- **KileGPT learned the format but not the maths.** Its format rate rose from 0% to 81%, but accuracy only reached 2.6% (13 of 500). Its answers look like worked solutions, as you can see above, but the arithmetic is nonsense.

Our interpretation: both models learned the requested format, but their post-training accuracy differed substantially. KileGPT reached 81% format compliance and 2.6% strict accuracy. Qwen reached 99% format compliance and 33.6% strict accuracy.

**Time and cost:** 21.9 min of run time on the H100, about $1.61 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this).

**Try the SFT'd KileGPT yourself:** it's on the Hugging Face Hub as [`sifujohn/kilegpt-124m-sft`](https://huggingface.co/sifujohn/kilegpt-124m-sft), with its chat template included, so `tok.apply_chat_template(...)` produces the `<|user|>…<|end|><|assistant|>` format above.

## Troubleshooting

- **Out of memory**: the vocabulary has 151,936 tokens, so the logits for a long batch are large. Lower the micro-batch in `part08/sft.py` from 8 to 4.
- **Accuracy drops after SFT**: the learning rate is too high, so the model forgets what it knew. Try `--lr 5e-6`.
- **The model never stops (mean length near the limit)**: check that each training answer ends with the end-of-turn token (`policy.eos_id` in `build_examples`).
- **Skip the slow extras**: `--skip-nomask` and `--skip-kilegpt` run only the main Qwen SFT.

## Key takeaways

- SFT is plain next-token training on example conversations, formatted with a chat template.
- Loss masking trains the model on the assistant's tokens only.
- Training on the end-of-turn token is how a model learns to stop.
- SFT can improve format compliance even when task accuracy remains low.

## What's next

To improve a model beyond copying examples, we need a way to **score** its answers automatically. **Part 9** builds that scorer: answer parsing, a reward function, and the evaluation harness every later model is judged by.

*Write your own instruction (for example "answer in one sentence") into 50 SFT examples and fine-tune. How many examples does the model need before it follows it?*

## References

- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) (GSM8K), 2021
- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), 2022
- Hugging Face, [Chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating) and [TRL `SFTTrainer`](https://huggingface.co/docs/trl/sft_trainer) (the production route)
- Qwen Team, [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115), 2024
