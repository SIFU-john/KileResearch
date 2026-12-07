# Preference Tuning With DPO: Learning From Better and Worse Answers

*Kile Research · Build a Model: From Pretraining to RL · Part 10 · ~8 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

---

SFT taught our model by example: "here is the right answer, copy it." But Part 9 showed something more interesting. Ask the SFT model the same question several times and it's sometimes right and sometimes wrong.

That gives us a new kind of training signal. We don't need a human to write the perfect answer. We can take two of the model's *own* answers, one right and one wrong, and say: **more like this one, less like that one.** That's preference tuning, and today we write the most popular method for it, **DPO**, in about 40 lines.

## Why it matters

Preferences are often much easier to collect than perfect examples. People can usually say which of two answers is better even when they couldn't write the best one. The original ChatGPT-style pipeline used preferences to train a separate reward model and then ran RL against it. DPO, published in 2023, showed you can skip both and train on the pairs directly. It's now a standard tool in open-model post-training.

## The concept: push up the winner, push down the loser, but stay on a leash

**Step 1: build pairs from the model's own samples.** For each problem in our RL split, we sample 4 answers from the SFT model at temperature 0.8 and score them with Part 9's reward. If at least one is right and one is wrong, we keep a pair:

```
question ─► SFT model ×4 ─► [✔ #### 18] [✘ #### 21] [✔ #### 18] [✘ #### 9]
                                  │             │
                              chosen        rejected
```

**Step 2: the DPO loss.** For each pair we compute how much more likely the current model makes each answer than a frozen **reference model** (the SFT model before training):

```
reward(answer) = β × [ log π(answer) − log π_ref(answer) ]
loss = −log σ( reward(chosen) − reward(rejected) )
```

- `log π(answer)` is the total log-probability the model assigns to the answer's tokens. We compute it with the same code as SFT, masked to the answer.
- σ is the sigmoid. The loss is small when the chosen answer's reward is clearly above the rejected one's.
- **β** (we use 0.1) sets how far the model may drift from the reference. A larger β keeps it on a shorter leash.

The rewards here are the paper's **implicit rewards**: no reward model exists, because the policy itself plays that role. Our implementation is in [`kilegpt/dpo.py`](../../labs/model-dev/kilegpt/dpo.py). The reference log-probabilities are computed once before training, so we never need two models in memory.

## Hands-on

### What you need

- Part 8 done (`/workspace/models/qwen-sft`)
- About {{CHECK: real Part 10 duration}} on the H100, mostly spent sampling

### Step 1: Build pairs and train

```bash
cd /workspace/KileResearch/labs/model-dev
bash part10/run.sh
```

✅ **You should see** a `pairs: N usable of 2473 problems (… all-right, … all-wrong)` line, then `dpo step` lines with the loss falling below 0.693 (= ln 2, the loss when the model has no preference) and `pref acc` climbing.

### Step 2: Read the curves

Open `results/model-dev/part10/dpo_curves.png`.

✅ **You should see** the chosen answers' implicit reward rising above the rejected answers'. {{CHECK: in many DPO runs *both* go down, with rejected falling faster. Describe what ours does.}}

### Step 3: Read one pair

`example_pair` in `metrics.json` holds one chosen and one rejected answer.

✅ **You should see** two solutions to the same problem that differ in a calculation step or the final number.

## Expected results

**Pairs:** from {{RESULT: part10.pairs.problems}} problems × {{RESULT: part10.pairs.samples_per_problem}} samples (sample accuracy {{RESULT: part10.pairs.sample_accuracy}}), we kept **{{RESULT: part10.pairs.pairs}} pairs**. {{RESULT: part10.pairs.all_right}} problems were always right and {{RESULT: part10.pairs.all_wrong}} always wrong, so they gave no pair.

**Training:** {{RESULT: part10.steps}} steps. At the end, the model preferred the chosen answer in {{RESULT: part10.final_pref_accuracy}} of a batch's pairs, with a reward margin of {{RESULT: part10.final_margin}}.

{{FIGURE: part10/dpo_curves.png}}

**Did it help?** On the same 500 test problems:

| Model | Accuracy | Format | Mean length |
|---|---|---|---|
| SFT (Part 9) | {{RESULT: part09.eval.sft.accuracy}} | {{RESULT: part09.eval.sft.format_rate}} | {{RESULT: part09.eval.sft.mean_completion_tokens}} |
| SFT + DPO | {{RESULT: part10.dpo.accuracy}} | {{RESULT: part10.dpo.format_rate}} | {{RESULT: part10.dpo.mean_completion_tokens}} |

**What it means.** {{CHECK: expected a small gain or none. DPO here learns from a fixed set of pairs collected once (offline), so it can't explore new answers. If accuracy didn't move, or dropped, say so and explain: preference accuracy on training pairs can rise while test accuracy stays flat, which is the classic sign of a model learning the pairs rather than the skill.}}

**Time and cost:** {{RESULT: part10.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate.}}

## Troubleshooting

- **Very few pairs**: the model is almost always right or almost always wrong. Raise `--k 8`, or raise the sampling temperature in `build_pairs`.
- **Loss stuck at 0.693**: the learning rate is too low to move the model. Try `--lr 3e-6`. If the loss drops to ~0 almost at once, it's too high, and test accuracy usually suffers.
- **Accuracy collapses and answers get very long or very short**: β is too low, so the model drifts too far from the reference. Try `--beta 0.3`.

## Key takeaways

- Preference data says "A is better than B". It's often easier to get than perfect examples.
- DPO trains directly on pairs. It needs no separate reward model and no RL loop.
- The frozen reference model and β keep the policy from drifting into strange text.
- DPO here is **offline**: it learns from answers sampled once. Part 11's RL samples fresh answers as it learns.

## What's next

DPO compares two answers collected in advance. In **Part 11** the model keeps generating new answers, scores them, and learns as it goes: policy gradients, then **GRPO**, the RL method behind DeepSeek's reasoning models.

*Try β = 0.05 and β = 0.5. Which one helps test accuracy, and what happens to answer length?*

## References

- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290), 2023
- Ouyang et al., [InstructGPT](https://arxiv.org/abs/2203.02155) (the RLHF pipeline DPO simplifies), 2022
- Hugging Face, [TRL `DPOTrainer`](https://huggingface.co/docs/trl/dpo_trainer) (the production route)
- Xu et al., [Is DPO Superior to PPO for LLM Alignment?](https://arxiv.org/abs/2404.10719), 2024
