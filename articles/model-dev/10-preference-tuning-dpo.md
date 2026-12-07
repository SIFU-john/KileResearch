# Preference Tuning With DPO: Learning From Better and Worse Answers

*Kile Research · Build a Model: From Pretraining to RL · Part 10 · ~8 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part10/`](../../results/model-dev/part10/).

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
- About 12 minutes on the H100 (ours: 11.8 min), mostly spent sampling

### Step 1: Build pairs and train

```bash
cd /workspace/KileResearch/labs/model-dev
bash part10/run.sh
```

✅ **You should see** a `pairs: N usable of 2473 problems (… all-right, … all-wrong)` line, then `dpo step` lines with the loss falling below 0.693 (= ln 2, the loss when the model has no preference) and `pref acc` climbing.

### Step 2: Read the curves

Open `results/model-dev/part10/dpo_curves.png`.

✅ **You should see** the chosen answers' implicit reward rising above the rejected answers'. In our run, both rewards fell. The chosen answers ended at −0.75 and the rejected ones at −3.17. DPO only cares about the *gap*, and it can widen that gap by making both answers less likely, as long as the rejected one drops faster. This is common in DPO runs, and it comes back to bite us below.

### Step 3: Read one pair

`example_pair` in `metrics.json` holds one chosen and one rejected answer.

✅ **You should see** two solutions to the same problem that differ in a calculation step or the final number.

## Expected results

**Pairs:** from 2,473 problems × 4 samples (sample accuracy 38.6%), we kept **1,233 pairs**. 362 problems were always right and 878 always wrong, so they gave no pair.

**Training:** 76 steps. At the end, the model preferred the chosen answer in 93.8% of a batch's pairs, with a reward margin of 2.425.

![DPO implicit rewards of chosen and rejected answers during training](../../results/model-dev/part10/dpo_curves.png)

**Did it help?** On the same 500 test problems:

| Model | Accuracy | Format | Mean length |
|---|---|---|---|
| SFT (Part 9) | 33.6% | 99.0% | 93.7 |
| SFT + DPO | 23.2% | 97.0% | 136.9 |

**What it means.** **DPO made the model worse.** Test accuracy fell 10.4 points, from 33.6% to 23.2%, far more than the roughly 3 points of noise in a 500-problem comparison. Answers also got about 46% longer (94 → 137 tokens). At the same time, the training metrics looked excellent: the model preferred the right answer in 94% of training pairs.

That contrast is the lesson. Our interpretation:

- **The training numbers measured the pairs, not the skill.** DPO learned to tell our 1,233 particular pairs apart. That doesn't mean it got better at maths.
- **Both answers lost probability.** The model pushed probability away from its *own* typical answers, both right and wrong, and drifted towards longer, less careful solutions. For example, its answer to the first test problem starts by multiplying 16 eggs by "3 days/week" for no reason.
- **The pairs were collected once (offline).** Nothing in training checked whether the new answers were still right.

We kept DPO's default-looking settings (β = 0.1, learning rate 10⁻⁶, 2 epochs) on purpose. Stronger regularization, such as a higher β, one epoch, or adding an SFT loss on the chosen answers, usually helps. Online RL, where the model is re-scored as it changes, avoids the problem entirely. That's Part 11.

**Time and cost:** 11.8 min of run time on the H100, about $0.87 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this).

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
