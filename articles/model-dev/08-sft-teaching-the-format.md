# SFT: Teaching a Base Model the Format

*Kile Research · Build a Model: From Pretraining to RL · Part 8 · ~8 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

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
- About {{CHECK: real Part 8 duration}} on the H100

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

One training example has {{RESULT: part08.example_prompt_tokens}} prompt tokens and {{RESULT: part08.example_answer_tokens}} answer tokens, so with masking only {{RESULT: part08.example_loss_token_fraction}} of its tokens count towards the loss. We trained on {{RESULT: part08.n_sft_examples}} examples ({{RESULT: part08.sft_tokens_per_epoch}} tokens per epoch).

Scores on the 500 test problems ("format" = the answer contains `#### <number>`; "accuracy" = that number is correct):

| Model | Format | Accuracy |
|---|---|---|
| Qwen2.5-0.5B base | {{RESULT: part08.qwen_base.format_rate}} | {{RESULT: part08.qwen_base.accuracy}} |
| + SFT, masked | {{RESULT: part08.qwen_sft.format_rate}} | **{{RESULT: part08.qwen_sft.accuracy}}** |
| + SFT, no masking | {{RESULT: part08.qwen_sft_nomask.format_rate}} | {{RESULT: part08.qwen_sft_nomask.accuracy}} |
| KileGPT base | {{RESULT: part08.kilegpt_base.format_rate}} | {{RESULT: part08.kilegpt_base.accuracy}} |
| KileGPT + SFT | {{RESULT: part08.kilegpt_sft.format_rate}} | {{RESULT: part08.kilegpt_sft.accuracy}} |

{{FIGURE: part08/sft_loss.png}}

Qwen after SFT:

> {{RESULT: part08.qwen_sft.examples.0.completion}}

KileGPT after SFT:

> {{RESULT: part08.kilegpt_sft.examples.0.completion}}

**What it means.** {{CHECK: expected: SFT pushes Qwen's format rate close to 100% and lifts accuracy; masked vs unmasked differ only slightly on this task (say so plainly if there is no clear difference); KileGPT learns the format but stays near 0% accuracy. Rewrite to match.}}

Our interpretation, which drives the rest of the series: **SFT teaches format, not ability.** KileGPT now writes answers that look like maths solutions, but an hour of pretraining didn't give it arithmetic or reasoning to draw on. Qwen's pretraining did, and SFT makes that ability easy to use.

**Time and cost:** {{RESULT: part08.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate.}}

## Troubleshooting

- **Out of memory**: the vocabulary has 151,936 tokens, so the logits for a long batch are large. Lower the micro-batch in `part08/sft.py` from 8 to 4.
- **Accuracy drops after SFT**: the learning rate is too high, so the model forgets what it knew. Try `--lr 5e-6`.
- **The model never stops (mean length near the limit)**: check that each training answer ends with the end-of-turn token (`policy.eos_id` in `build_examples`).
- **Skip the slow extras**: `--skip-nomask` and `--skip-kilegpt` run only the main Qwen SFT.

## Key takeaways

- SFT is plain next-token training on example conversations, formatted with a chat template.
- Loss masking trains the model on the assistant's tokens only.
- Training on the end-of-turn token is how a model learns to stop.
- SFT teaches format and style. It can't create abilities that pretraining didn't provide.

## What's next

To improve a model beyond copying examples, we need a way to **score** its answers automatically. **Part 9** builds that scorer: answer parsing, a reward function, and the evaluation harness every later model is judged by.

*Write your own instruction (for example "answer in one sentence") into 50 SFT examples and fine-tune. How many examples does the model need before it follows it?*

## References

- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) (GSM8K), 2021
- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), 2022
- Hugging Face, [Chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating) and [TRL `SFTTrainer`](https://huggingface.co/docs/trl/sft_trainer) (the production route)
- Qwen Team, [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115), 2024
