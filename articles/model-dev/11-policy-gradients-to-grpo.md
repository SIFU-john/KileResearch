# From Policy Gradients to GRPO: RL That Learns by Trying

*Kile Research · Build a Model: From Pretraining to RL · Part 11 · ~8 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

---

DPO learned from answers collected once. Real reinforcement learning works differently: the model **tries**, gets a score, and adjusts, then tries again with the adjusted model, thousands of times.

That loop is how DeepSeek trained its R1 reasoning models, using a method called **GRPO**. It sounds advanced, but the core idea fits in one sentence: *make answers that scored better than average more likely.* Today we build up to it in two steps: a five-armed slot machine on the CPU, then GRPO on our maths model.

## Why it matters

RL is the post-training stage that can go beyond the examples it was given. SFT copies and DPO compares fixed pairs, but RL explores: it can find a solution style nobody wrote down, as long as the reward recognizes it. It's also the hardest stage to get right, so building it by hand is the best way to understand what libraries such as TRL and veRL do for you.

## The concept

**Step 1: REINFORCE on a bandit.** A slot machine has 5 arms. Arm 3 pays out 80% of the time, and the others pay less. Our **policy** is a probability for each arm. **REINFORCE** says: after pulling an arm and getting reward *r*, nudge up the log-probability of that arm in proportion to *r*.

```
loss = −(r × log π(arm))        averaged over pulls
```

With rewards of 0 or 1, every arm that pays gets pushed up, including mediocre ones. Subtracting a **baseline**, the average reward of the batch, fixes that: above-average pulls are pushed up and below-average ones pushed down. That difference, *r − baseline*, is called the **advantage**.

**Step 2: GRPO.** For a language model, an "arm" is a whole answer. GRPO (Group Relative Policy Optimization):

1. Takes 16 questions and samples a **group** of G = 8 answers for each.
2. Scores every answer with our Part 9 reward (1 if correct, else 0).
3. Computes each answer's **advantage** within its group: (reward − group mean) / group standard deviation.
4. Pushes up the log-probability of every token in above-average answers and pushes down below-average ones.
5. Adds a **KL penalty** that keeps the model close to the frozen SFT reference, like DPO's β.

```
question ─► 8 answers ─► rewards [1,0,0,1,0,0,0,1] ─► advantages [+1.3,−0.8,…] ─► update
```

The group is the baseline, so GRPO needs no separate value network, which was the expensive part of the older PPO method. Note the catch from Part 9: **a group that is all right or all wrong has zero advantage everywhere and teaches nothing.** We log that share as `no-signal`.

Our loop is [`kilegpt/rl.py`](../../labs/model-dev/kilegpt/rl.py). We take one gradient step per batch of samples, so PPO-style ratio clipping never activates. We keep the ratio in the code so it matches the paper's formula.

## Hands-on

### What you need

- Part 8 done (`/workspace/models/qwen-sft`); Part 8's KileGPT SFT checkpoint for the box at the end
- About {{CHECK: real Part 11 duration}} on the H100. The timing run set `GRPO_STEPS` to fit about 75 minutes.

### Step 1: Run it

```bash
cd /workspace/KileResearch/labs/model-dev
tmux new -s grpo
bash part11/run.sh
```

✅ **You should see** two bandit lines (`P(best arm) 0.20 -> …`), then one line per GRPO step: `grpo 12/200 reward 0.41 acc 41% len 180 kl 0.0012 no-signal 38% (9s gen / 12s total)`.

### Step 2: Watch the right numbers

- **reward** should trend up (it's noisy step to step, so look at the smoothed plot).
- **kl** should grow slowly from 0. A sudden spike means the model is changing fast.
- **no-signal** is the share of groups that taught nothing.

✅ **You should see** an upward-trending `grpo_reward.png` in `results/model-dev/part11/`.

## Expected results

**The bandit:** P(best arm) after 500 steps is {{RESULT: part11.bandit_no_baseline_final_p_best}} without a baseline and {{RESULT: part11.bandit_group_baseline_final_p_best}} with the group baseline. {{CHECK: expected that the baseline learns faster and more reliably. Confirm from bandit.png.}}

{{FIGURE: part11/bandit.png}}

**GRPO on GSM8K:** {{RESULT: part11.config.steps}} steps, 16 questions × 8 answers each, {{RESULT: part11.mean_step_seconds}} s per step.

| | First 10% of steps | Last 10% of steps |
|---|---|---|
| Training reward | {{RESULT: part11.train_reward_first10pct}} | {{RESULT: part11.train_reward_last10pct}} |
| Groups with no signal | {{RESULT: part11.train_frac_groups_no_signal_first10pct}} | {{RESULT: part11.train_frac_groups_no_signal_last10pct}} |
| Mean answer length | {{RESULT: part11.train_mean_len_first10pct}} | {{RESULT: part11.train_mean_len_last10pct}} |
| KL to the SFT model | — | {{RESULT: part11.train_kl_last10pct}} |

{{FIGURE: part11/grpo_reward.png}}

**On the 500 test problems:** {{RESULT: part11.start.accuracy}} before GRPO → **{{RESULT: part11.grpo.accuracy}}** after (format {{RESULT: part11.grpo.format_rate}}, mean length {{RESULT: part11.grpo.mean_completion_tokens}} tokens).

**What it means.** {{CHECK: expected a modest test-accuracy gain from GRPO, larger than DPO's, plus rising training reward and slowly rising KL. If the gain is within noise (±2 points on 500 problems is about 1 standard error), say so plainly.}}

### Try it on KileGPT

We ran the same GRPO for {{RESULT: part11.kilegpt_box.steps}} steps on our own KileGPT after its Part 8 SFT. Mean reward: **{{RESULT: part11.kilegpt_box.mean_reward}}**. Groups with no signal: **{{RESULT: part11.kilegpt_box.mean_frac_groups_no_signal}}**.

{{CHECK: expected a reward of almost exactly 0 and about 100% no-signal groups. Confirm.}} When every answer in a group is wrong, every advantage is zero, and RL has nothing to amplify. That is the series' central lesson in one number: **RL sharpens abilities that pretraining created. It doesn't create them from nothing.**

**Time and cost:** {{RESULT: part11.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate.}}

## Troubleshooting

- **Steps are slow (more than 60 s)**: most of the time goes on generation. Try `--group-size 4` or `--max-new-tokens 256`, or reduce `--prompts-per-step`. Dedicated engines such as vLLM make this much faster, and that's what production RL libraries use.
- **Reward climbs, then collapses**: the learning rate is too high or the KL too weak. Try `--lr 5e-7` or `--kl-coef 0.1`.
- **No-signal stays near 100%**: the starting model is too weak (as in the KileGPT box) or the problems are too hard. Begin from a stronger SFT model.

## Key takeaways

- Policy gradients push up the log-probability of actions in proportion to their **advantage**: how much better they did than expected.
- GRPO uses the average of a group of answers to the same question as its baseline, so it needs no value network.
- The KL penalty keeps the policy near a trusted reference while it explores.
- Groups that are all right or all wrong teach nothing, and RL can only amplify abilities the model already has.

## What's next

So far our reward has been honest. In **Part 12**, the finale, we break it on purpose, watch the model exploit the loophole, and assemble the full scoreboard: base → SFT → DPO → GRPO.

*Run with `--group-size 4` and `--group-size 16`. How does the no-signal rate change, and does accuracy follow?*

## References

- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (introduces GRPO), 2024
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948), 2025
- Williams, [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://link.springer.com/article/10.1007/BF00992696) (REINFORCE), 1992
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017
- Schulman, [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) (the "k3" estimator we use)
