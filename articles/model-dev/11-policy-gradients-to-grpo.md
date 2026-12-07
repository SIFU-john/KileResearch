# From Policy Gradients to GRPO: RL That Learns by Trying

*Kile Research · Build a Model: From Pretraining to RL · Part 11 · ~8 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part11/`](../../results/model-dev/part11/).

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
- About 33 minutes on the H100 for 200 steps (ours: 32.7 min). If you ran the timing run, `GRPO_STEPS` is sized for your pod; otherwise the default is 200.

### Step 1: Run it

```bash
cd /workspace/KileResearch/labs/model-dev
tmux new -s grpo
bash part11/run.sh
```

✅ **You should see** two bandit lines (`P(best arm) 0.20 -> …`), then one line per GRPO step: `grpo 12/200 reward 0.320 acc 32.0% len 102 kl 0.0071 no-signal 12% (7s gen / 8s total)` (a real line from our run).

### Step 2: Watch the right numbers

- **reward** should trend up (it's noisy step to step, so look at the smoothed plot).
- **kl** should grow slowly from 0. A sudden spike means the model is changing fast.
- **no-signal** is the share of groups that taught nothing.

✅ **You should see** an upward-trending `grpo_reward.png` in `results/model-dev/part11/`.

## Expected results

**The bandit:** P(best arm) after 500 steps is 93.5% without a baseline and 92.4% with the group baseline. **Surprise: the baseline didn't help here.** Both versions found the best arm, and plain REINFORCE was slightly ahead at every checkpoint (42% vs 37% at step 100). The reason is scale, not direction. With 0/1 rewards, subtracting the group mean shrinks every update, so with the same learning rate the baseline version takes smaller steps. A baseline reduces *variance*, and in a 5-arm bandit with 8 pulls per step the variance was already low. With long text answers and noisy rewards, as in GRPO below, that variance reduction is what matters.

![Probability of choosing the best bandit arm over training, with and without a baseline](../../results/model-dev/part11/bandit.png)

**GRPO on GSM8K:** 200 steps, 16 questions × 8 answers each, 8.5 s per step.

| | First 10% of steps | Last 10% of steps |
|---|---|---|
| Training reward | 0.3113 | 0.4496 |
| Groups with no signal | 32.5% | 35.6% |
| Mean answer length | 99.82 | 98.5 |
| KL to the SFT model | — | 0.03 |

![GRPO training reward on GSM8K over training steps](../../results/model-dev/part11/grpo_reward.png)

**On the 500 test problems:** 33.6% before GRPO → **39.2%** after (format 99.4%, mean length 97.7 tokens).

**What it means.** GRPO improved test accuracy by **5.6 points, from 33.6% to 39.2%**, the best score in the series. One standard error of a 500-problem difference is about 3 points, so this is roughly 2 standard errors: probably real, but modest. Training reward rose from 0.31 to 0.45, while answer length stayed flat at about 99 tokens and KL to the SFT model grew slowly to 0.03. Unlike DPO, the model got better without drifting into longer answers. About a third of groups gave no learning signal throughout (32% → 36%), which is the price of 0/1 rewards.

### Try it on KileGPT

We ran the same GRPO for 20 steps on our own KileGPT after its Part 8 SFT. Mean reward: **0.0191**. Groups with no signal: **87.8%**.

Not quite zero: KileGPT got a few answers right (at most 4.7% of a batch), so 12% of groups had *some* signal. But 88% of groups were all wrong, and 20 steps never moved the average reward above a few percent. When every answer in a group is wrong, every advantage is zero and RL has nothing to amplify. When nearly every group is like that, RL can't get started. That is the series' central lesson in one number: **RL sharpens abilities that pretraining created. It doesn't create them from nothing.**

**Time and cost:** 32.7 min of run time on the H100, about $2.40 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this).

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
