# When RL Goes Wrong: Reward Hacking and the Full Scoreboard

*Kile Research · Build a Model: From Pretraining to RL · Part 12 · ~8 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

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
- About {{CHECK: real Part 12 duration}} on the H100 (two GRPO runs of {{RESULT: part12.config.steps}} steps each)

### Step 1: Run the broken reward

```bash
cd /workspace/KileResearch/labs/model-dev
tmux new -s hack
bash part12/run.sh
```

✅ **You should see** GRPO lines like those in Part 11, where `reward` is the *proxy* and `acc` is true accuracy, for two runs.

### Step 2: Look at the plots

Open `hack_proxy_vs_true.png` and `hack_length.png` in `results/model-dev/part12/`.

✅ **You should see** proxy reward and answer length rising. {{CHECK: confirm that true accuracy stays flat or falls, and whether the no-KL run moves faster.}}

### Step 3: Read a hacked answer

`runs.hack_no_kl.eval.examples` in `metrics.json` holds answers from the hacked model.

✅ **You should see** what "thorough" looks like to a model paid by the token.

## Expected results

| | With KL (0.04) | Without KL |
|---|---|---|
| Proxy reward, start → end | {{RESULT: part12.runs.hack_with_kl.proxy_reward_first}} → {{RESULT: part12.runs.hack_with_kl.proxy_reward_last10pct}} | {{RESULT: part12.runs.hack_no_kl.proxy_reward_first}} → {{RESULT: part12.runs.hack_no_kl.proxy_reward_last10pct}} |
| True accuracy in training, start → end | {{RESULT: part12.runs.hack_with_kl.train_accuracy_first}} → {{RESULT: part12.runs.hack_with_kl.train_accuracy_last10pct}} | {{RESULT: part12.runs.hack_no_kl.train_accuracy_first}} → {{RESULT: part12.runs.hack_no_kl.train_accuracy_last10pct}} |
| Mean answer length, start → end | {{RESULT: part12.runs.hack_with_kl.mean_len_first}} → {{RESULT: part12.runs.hack_with_kl.mean_len_last10pct}} | {{RESULT: part12.runs.hack_no_kl.mean_len_first}} → {{RESULT: part12.runs.hack_no_kl.mean_len_last10pct}} |
| KL to SFT at end | {{RESULT: part12.runs.hack_with_kl.kl_last10pct}} | {{RESULT: part12.runs.hack_no_kl.kl_last10pct}} |
| Test accuracy (500 problems) | {{RESULT: part12.runs.hack_with_kl.eval.accuracy}} | {{RESULT: part12.runs.hack_no_kl.eval.accuracy}} |

{{FIGURE: part12/hack_proxy_vs_true.png}}

A hacked answer:

> {{RESULT: part12.runs.hack_no_kl.eval.examples.0.completion}}

**What it means.** {{CHECK: expected: the proxy climbs towards 1.0 as answers lengthen to about 300 tokens; true accuracy doesn't improve and may fall; the no-KL run drifts further and faster. If the model found a *different* loophole (such as repeating lines), describe that one instead, since it's more instructive. If 80 steps weren't enough to see hacking, say so.}}

### The full scoreboard

Every model, the same 500 GSM8K test problems, the same greedy decoding and the same strict parser:

| Model | Accuracy | Lenient | Format | Mean length |
|---|---|---|---|---|
| {{RESULT: part12.scoreboard.0.model}} | {{RESULT: part12.scoreboard.0.accuracy}} | {{RESULT: part12.scoreboard.0.accuracy_lenient}} | {{RESULT: part12.scoreboard.0.format_rate}} | {{RESULT: part12.scoreboard.0.mean_completion_tokens}} |
| {{RESULT: part12.scoreboard.1.model}} | {{RESULT: part12.scoreboard.1.accuracy}} | {{RESULT: part12.scoreboard.1.accuracy_lenient}} | {{RESULT: part12.scoreboard.1.format_rate}} | {{RESULT: part12.scoreboard.1.mean_completion_tokens}} |
| {{RESULT: part12.scoreboard.2.model}} | {{RESULT: part12.scoreboard.2.accuracy}} | {{RESULT: part12.scoreboard.2.accuracy_lenient}} | {{RESULT: part12.scoreboard.2.format_rate}} | {{RESULT: part12.scoreboard.2.mean_completion_tokens}} |
| {{RESULT: part12.scoreboard.3.model}} | {{RESULT: part12.scoreboard.3.accuracy}} | {{RESULT: part12.scoreboard.3.accuracy_lenient}} | {{RESULT: part12.scoreboard.3.format_rate}} | {{RESULT: part12.scoreboard.3.mean_completion_tokens}} |
| {{RESULT: part12.scoreboard.4.model}} | {{RESULT: part12.scoreboard.4.accuracy}} | {{RESULT: part12.scoreboard.4.accuracy_lenient}} | {{RESULT: part12.scoreboard.4.format_rate}} | {{RESULT: part12.scoreboard.4.mean_completion_tokens}} |
| {{RESULT: part12.scoreboard.5.model}} | {{RESULT: part12.scoreboard.5.accuracy}} | {{RESULT: part12.scoreboard.5.accuracy_lenient}} | {{RESULT: part12.scoreboard.5.format_rate}} | {{RESULT: part12.scoreboard.5.mean_completion_tokens}} |

{{FIGURE: part12/scoreboard.png}}

Both DPO and GRPO start from the same SFT model, so they compare like for like. {{CHECK: summarize the scoreboard in 2–3 sentences: where the biggest jump came from (we expect SFT, mostly through format), what DPO and GRPO each added, and how far we are from the Instruct model, whose post-training used far more data and compute.}}

**Time and cost:** {{RESULT: part12.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate, plus a total for the whole series.}}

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
