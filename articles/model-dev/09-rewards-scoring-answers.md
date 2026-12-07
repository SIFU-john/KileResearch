# Rewards: How Do We Score an Answer?

*Kile Research · Build a Model: From Pretraining to RL · Part 9 · ~7 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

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
- About {{CHECK: real Part 9 duration}} on the H100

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

Parser tests: {{RESULT: part09.parser_tests_passed}} / {{RESULT: part09.parser_tests_total}} passed.

| Model (500 test problems) | Strict accuracy (our reward) | Lenient accuracy | Format rate | Mean length (tokens) |
|---|---|---|---|---|
| Qwen2.5-0.5B base | {{RESULT: part09.eval.base.accuracy}} | {{RESULT: part09.eval.base.accuracy_lenient}} | {{RESULT: part09.eval.base.format_rate}} | {{RESULT: part09.eval.base.mean_completion_tokens}} |
| + SFT (Part 8) | {{RESULT: part09.eval.sft.accuracy}} | {{RESULT: part09.eval.sft.accuracy_lenient}} | {{RESULT: part09.eval.sft.format_rate}} | {{RESULT: part09.eval.sft.mean_completion_tokens}} |
| Qwen2.5-0.5B-Instruct (reference) | {{RESULT: part09.eval.instruct.accuracy}} | {{RESULT: part09.eval.instruct.accuracy_lenient}} | {{RESULT: part09.eval.instruct.format_rate}} | {{RESULT: part09.eval.instruct.mean_completion_tokens}} |

{{CHECK: expected: Instruct scores low on strict (it prefers \boxed{} to ####) but much higher on lenient, so the scorer, not ability, explains most of the gap. Base gains a lot from lenient parsing. SFT's strict and lenient scores are close. Rewrite to match, because this is the main lesson of the article.}}

**Sampling the SFT model** ({{RESULT: part09.sampling.k}} tries on each of {{RESULT: part09.sampling.problems}} problems, temperature 1.0):

| | Share |
|---|---|
| Accuracy of a single sample | {{RESULT: part09.sampling.pass_at_1_sampled}} |
| pass@{{RESULT: part09.sampling.k}} (at least one right) | {{RESULT: part09.sampling.pass_at_k}} |
| Always wrong | {{RESULT: part09.sampling.frac_all_wrong}} |
| Always right | {{RESULT: part09.sampling.frac_all_right}} |
| **Mixed: useful for RL** | **{{RESULT: part09.sampling.frac_mixed}}** |

**What it means.** {{CHECK: expected that pass@8 is well above single-sample accuracy, meaning the model often *can* solve a problem and just doesn't do it reliably. That gap is what DPO and GRPO try to close. Quote the measured mixed share.}}

**Time and cost:** {{RESULT: part09.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate.}}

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
