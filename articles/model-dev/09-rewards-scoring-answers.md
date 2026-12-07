# Rewards: How Do We Score an Answer?

*Kile Research · Build a Model: From Pretraining to RL · Part 9 · ~7 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part09/`](../../results/model-dev/part09/).

---

Reinforcement learning sounds like the clever part. In practice the hard part is often much less glamorous: **deciding what counts as a good answer, in code.**

Suppose the right answer is 18 and the model writes "The answer is $18.00." Is that correct? What about "#### 18", "18 eggs", or a solution that says 18 halfway through and finishes with 21? Every rule you choose here becomes what the model optimizes for in Parts 10–12, loopholes included.

## Why it matters

A **reward function** is the only thing an RL-trained model knows about what you want. If it's too strict, good answers score zero and nothing is learned. If it's too lenient, the model learns to exploit the gaps (Part 12 does this on purpose). The same scorer is also our **eval harness**, so every model in the series is judged by identical rules.

## The concept: two kinds of reward

| | **Verifiable reward** | **Learned reward model** |
|---|---|---|
| How | A program checks the answer | A neural network trained on human preferences gives a score |
| Good for | Maths, code with tests, formats | Helpfulness, tone, safety |
| Weakness | Only works when a right answer can be checked | It can be fooled, and it costs a model call |
| In this series | ✅ GSM8K's `#### <number>` | Discussed only |

GSM8K is ideal for learning RL because its reward is **verifiable**: extract the final number and compare it with the reference.

**Two parsers.** We compare a strict parser with a lenient one ([`reward.py`](../../labs/model-dev/kilegpt/reward.py)):

- **Strict:** accept only the format we asked for, `#### <number>`, and use the last one if there are several.
- **Lenient:** use a `\boxed{…}` answer if there is one, otherwise the last number anywhere in the text. This is common in papers.

Our reward is **strict**: 1.0 if the `####` answer matches, otherwise 0.0. That rewards being right *and* following the format. We report lenient accuracy alongside it, so we can see how much of a score is formatting.

**pass@k: is there anything for RL to learn?** RL improves a model by comparing its attempts. If a model gets a problem wrong 8 times out of 8, there's nothing better to move towards. If it gets it right 8 times out of 8, there's nothing to fix. The useful problems are the **mixed** ones. We measure that directly: sample 8 answers per problem and count.

## Hands-on

### What you need

- Part 8 done (`/workspace/models/qwen-sft` exists)
- About 5 minutes on the H100 (ours: 5.3 min)

### Step 1: Run the scorer, the harness and the sampling test

```bash
cd /workspace/KileResearch/labs/model-dev
bash part09/run.sh
```

The script runs three things:

1. The parser unit tests.
2. The eval harness on the base, SFT and Instruct models: greedy decoding, up to 512 new tokens, the same 500 problems.
3. pass@8 for the SFT model on 200 problems from the RL split.

✅ **You should see** `parser tests: N/N passed`, three `eval on 500` lines and one `sampling: {...}` line.

### Step 2: Break the parser yourself

Open `kilegpt/reward.py`, add a case to `PARSER_CASES` (for example `("#### -3", "-3", "-3")`) and re-run the tests:

```bash
python -c "import sys; sys.path.insert(0,'.'); from kilegpt.reward import run_parser_tests as t; print([r for r in t() if not r['pass']])"
```

✅ **You should see** `[]` if every case passes, or the failing cases otherwise.

## Expected results

Parser tests: 10 / 10 passed.

| Model (500 test problems) | Strict accuracy (our reward) | Lenient accuracy | Format rate | Mean length (tokens) |
|---|---|---|---|---|
| Qwen2.5-0.5B base | 1.0% | 23.6% | 4.0% | 411.4 |
| + SFT (Part 8) | 33.6% | 33.6% | 99.0% | 93.7 |
| Qwen2.5-0.5B-Instruct (reference) | 0.0% | 45.6% | 0.0% | 305.6 |

This table is the main lesson of the article. **The scorer, not the model, explains most of these numbers:**

- **Qwen2.5-0.5B-Instruct scores 0.0% on our strict reward, but 45.6% on the lenient parser**, the best maths in the table. It ignored our `####` instruction every time and wrote its answer as `\boxed{38}`, the habit it was trained into. A strict reward would call this model useless; a lenient one calls it the best.
- **The base model jumps from 1.0% to 23.6%** under the lenient parser. It often reaches the right number, but almost never in the requested format.
- **For the SFT model, strict and lenient agree exactly (33.6%)**, because SFT taught it our format.

**Sampling the SFT model** (8 tries on each of 200 problems, temperature 1.0):

| | Share |
|---|---|
| Accuracy of a single sample | 34.6% |
| pass@8 (at least one right) | 76.5% |
| Always wrong | 23.5% |
| Always right | 4.0% |
| **Mixed: useful for RL** | **72.5%** |

**What it means.** Given 8 tries, the SFT model solves 76.5% of problems at least once, more than twice its single-try accuracy of 34.6%. On **72.5% of problems it is sometimes right and sometimes wrong**, and those mixed problems are where RL can learn. Only 4% of problems are always right, and 23.5% always wrong. The model often *can* solve a problem; it just doesn't do so reliably. Closing that gap is the job of DPO and GRPO.

**Time and cost:** 5.3 min of run time on the H100, about $0.39 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this).

## Troubleshooting

- **Every model scores 0% strict**: the eval prompt and the parser disagree. Print one completion (`examples` in `metrics.json`) and check it for `####`.
- **Lenient accuracy is higher than you believe**: "last number in the text" can accidentally match. That's exactly why our reward is strict.
- **Eval is slow**: answers that run to the 512-token limit dominate the time. Check `mean_completion_tokens`.

## Key takeaways

- A reward function is a specification. The model will optimize what you wrote, not what you meant.
- Verifiable rewards (checkable answers) are the simplest, most reliable starting point for RL.
- Report strict and lenient scores together, so you know how much of a score is formatting.
- RL learns from problems a model sometimes gets right: pass@k shows how much room there is.

## What's next

We can now say which of two answers is better. In **Part 10** we turn that into training data: pairs of good and bad answers, and **DPO**, which teaches the model to prefer the good ones.

*Find a GSM8K answer our strict parser marks wrong that a human would accept. Post it, and your fix, in the comments.*

## References

- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) (GSM8K), 2021
- Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (pass@k), 2021
- Lambert et al., [Tülu 3](https://arxiv.org/abs/2411.15124) (RL with verifiable rewards), 2024
- Ouyang et al., [InstructGPT](https://arxiv.org/abs/2203.02155) (learned reward models), 2022
