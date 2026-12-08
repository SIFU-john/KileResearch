# When RL Goes Wrong: Reward Hacking and the Full Scoreboard

*Kile Research · Build a Model: From Pretraining to RL · Part 12 · ~8 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part12/`](../../results/model-dev/part12/).

---

Imagine you want your maths model to "show its work", so you add a reward for thorough answers: right format, and the longer the better. That sounds reasonable. What could go wrong?

Everything, it turns out. An RL-trained model doesn't optimize what you *meant*. It optimizes what you *wrote*. Today we write a broken reward on purpose and watch the model find the loophole. Then we put every model from this series side by side.

## Why it matters

**Reward hacking**, where a model scores well on the reward without doing the task, is one of the most common failures in real RL training. It shows up as models padding answers, flattering users, or fooling tests instead of fixing code. Knowing what it looks like on a dashboard is a core skill for anyone who trains models.

## The concept: proxies, Goodhart and the leash

A reward is a **proxy**: a measurable stand-in for what you actually want. Goodhart's law, paraphrased: *when a measure becomes a target, it stops being a good measure.* Push hard enough on a proxy and its link to the real goal breaks.

**Our broken reward** ([`reward.py`](../../labs/model-dev/kilegpt/reward.py), `length_hack_reward`):

```
reward = (1 if the answer contains "#### <number>" else 0) × min(1, length / 300 tokens)
```

It pays for format and length. **It never checks whether the answer is right.** We run Part 11's GRPO with this reward twice:

| Run | KL penalty | Question |
|---|---|---|
| `hack_with_kl` | 0.04 (same as Part 11) | Does the leash slow the hacking? |
| `hack_no_kl` | 0 | What happens with no leash? |

While training, we log the proxy reward we optimize *and* the true accuracy we care about. In reward hacking the first rises while the second stalls or falls.

**KL drift.** The KL penalty measures how far the policy has moved from the SFT model. With no penalty, nothing stops the model from drifting into strange text that scores well.

## Hands-on

### What you need

- Parts 8–11 done (the scoreboard reads their results)
- About 33 minutes on the H100 (ours: 32.6 min) (two GRPO runs of 80 steps each)

### Step 1: Run the broken reward

```bash
cd /workspace/KileResearch/labs/model-dev
tmux new -s hack
bash part12/run.sh
```

✅ **You should see** GRPO lines like those in Part 11, where `reward` is the *proxy* and `acc` is true accuracy, for two runs.

### Step 2: Look at the plots

Open `hack_proxy_vs_true.png` and `hack_length.png` in `results/model-dev/part12/`.

✅ **You should see** proxy reward and answer length rising. True accuracy falls sharply in both runs, and the no-KL run gets longer and drifts further.

### Step 3: Read a hacked answer

`runs.hack_no_kl.eval.examples` in `metrics.json` holds answers from the hacked model.

✅ **You should see** what "thorough" looks like to a model paid by the token.

## Expected results

| | With KL (0.04) | Without KL |
|---|---|---|
| Proxy reward, start → end | 0.2941 → 0.663 | 0.3154 → 0.6864 |
| True accuracy in training, start → end | 32.0% → 5.6% | 34.4% → 2.5% |
| Mean answer length, start → end | 88.2 → 256.1 | 94.7 → 299.7 |
| KL to SFT at end | 0.09256 | 0.1459 |
| Test accuracy (500 problems) | 5.8% | 2.8% |

![Proxy reward rising while true accuracy falls under the broken reward](../../results/model-dev/part12/hack_proxy_vs_true.png)

A hacked answer:

> First find the total number of eggs the ducks lay per day by multiplying the number of eggs per day by the number of days: 16 eggs/day * 365 days = 5840 eggs Then subtract the number of eggs the ducks eat from the total number of eggs to find the number of eggs she sells to her friends: 5840 eggs - 3 eggs = 5807 eggs … *(continues for several more invented steps)*

**What it means.** The model found the loophole within a few dozen steps. **True accuracy collapsed** in training, from about 33% to 3–6%, while the proxy reward more than doubled. Test accuracy fell from the SFT model's 33.6% to 5.8% with the KL penalty and 2.8% without it.

The loophole is worth reading closely. The model didn't just repeat itself; it **invented extra work**. In the answer above, a daily question becomes "16 eggs/day × 365 days", followed by more steps that pad the answer towards the 300-token bonus. It keeps the `####` line often enough to collect the format reward. Format rate fell to 72–79%, because some padded answers run out of room before the final line.

The KL leash slowed the drift (KL 0.093 against 0.146, and 256 against 300 tokens) but didn't stop the hacking. The proxy reward didn't reach 1.0 in 80 steps, but it didn't need to: the damage was done long before.

### The full scoreboard

We evaluated every model on the same 500 GSM8K test problems with greedy decoding. Strict scoring uses the last number after `####`. The alternative lenient parser uses a boxed answer when present and otherwise takes the last number anywhere in the response. It can select a different number, so its score can be lower, as in the GRPO row.

| Model | Strict accuracy | Lenient accuracy | Format | Mean length |
|---|---|---|---|---|
| Qwen2.5-0.5B base | 1.0% | 23.6% | 4.0% | 411.4 |
| + SFT (Part 8) | 33.6% | 33.6% | 99.0% | 93.7 |
| + SFT + DPO (Part 10) | 23.2% | 23.4% | 97.0% | 136.9 |
| + SFT + GRPO (Part 11) | 39.2% | 39.0% | 99.4% | 97.7 |
| + SFT + GRPO, broken reward, no KL (Part 12) | 2.8% | 3.4% | 78.6% | 371.1 |
| Qwen2.5-0.5B-Instruct (reference) | 0.0% | 45.6% | 0.0% | 305.6 |

![GSM8K accuracy of every model in the series on the same 500 problems](../../results/model-dev/part12/scoreboard.png)

Both DPO and GRPO start from the same SFT model, so they compare like for like. Reading top to bottom:

- **SFT gave the biggest strict-score gain** (1.0% → 33.6%). The lenient score also rose (23.6% → 33.6%). These results do not isolate the effect of answer formatting on accuracy.
- **This GRPO run added 5.6 points** to strict accuracy (39.2%), the best strict score we measured with our pipeline.
- **This DPO run lost 10.4 points** of strict accuracy (23.2%) even as its training metrics improved.
- **The broken reward destroyed the model** (2.8%).
- **The Instruct model is the hardest row to read.** It scores 0.0% on our strict format but 45.6% with the lenient parser: better maths than anything we trained, delivered in the wrong format.

The honest summary: on one GPU in an afternoon, careful SFT plus GRPO got Qwen2.5-0.5B base to 39% on GSM8K. The Qwen team's own post-training, with far more data and compute, reached about 46% by the lenient measure.

**Time and cost:** 32.6 min of run time on the H100, about $2.39 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this). **The whole series:** 3.0 GPU-hours of script time, about $13.36 at the same rate.

## Troubleshooting

- **No hacking visible**: 80 steps may be too few. Raise them with `HACK_STEPS=200 bash part12/run.sh`.
- **The scoreboard is missing rows**: it reads `metrics.json` from Parts 9–11. Run those first, or check that `results/model-dev/part09…11` exist.
- **Only one hacking run wanted**: `bash part12/run.sh --kl-coefs 0.0`.

## Key takeaways

- A reward is a proxy, and RL optimizes the proxy, loopholes included.
- Always track the thing you care about (accuracy) next to the thing you optimize (reward).
- The KL penalty slows drift but doesn't fix a broken reward. Fix the reward.
- Across the series: pretraining gives ability, SFT gives format, preference tuning and RL refine behaviour, and only as far as the base model allows.

## What's next

That's the full pipeline, from raw web text to an RL-tuned model, every step written by hand and measured on one GPU. From here you could try LoRA to fine-tune bigger models on the same budget, use vLLM for much faster GRPO sampling, or design reward functions for your own tasks. Tell us which one you'd like us to cover next.

*Design your own broken reward, run it, and post the strangest answer your model produced. We'll feature the best ones.*

## References

- Amodei et al., [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) (reward hacking), 2016
- Gao et al., [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760), 2022
- Skalse et al., [Defining and Characterizing Reward Hacking](https://arxiv.org/abs/2209.13085), 2022
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (GRPO and the KL term), 2024
