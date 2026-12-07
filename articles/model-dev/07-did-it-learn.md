# Did It Learn? Validation Loss, Perplexity and a Mini Scaling Law

*Kile Research · Build a Model: From Pretraining to RL · Part 7 · ~8 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

---

Part 6 ended with a validation loss of {{RESULT: part06.final_val_loss}}. Is that good?

On its own, a loss number means very little. It depends on the tokenizer, the data and the model size. To judge a model we need numbers we can interpret, a task with a clear right answer, and a way to ask whether a different model would have done better with the same budget.

Today we do all three, and finish with a small version of the experiment that shaped how modern models are sized.

## Why it matters

Every training decision is a bet: bigger model or more data? Train longer or stop? Evaluation is how you check the bet. **Scaling laws**, the observation that loss falls predictably with compute, let labs size multi-million-dollar runs before starting them. We'll do the same at toy scale on one GPU.

## The concept: three lenses

**1. Perplexity.** Perplexity = e^loss. Roughly, it's the number of tokens the model is choosing between at each step. A model guessing uniformly from our 32,768-token vocabulary has a perplexity of 32,768. A perplexity of 30 means it has narrowed each choice to an effective handful of candidates.

**2. A task with right answers: HellaSwag.** Each example gives a short context and four possible endings. One is correct, and three were written to fool models. We don't generate any text. We score each ending by its average log-probability under the model and pick the highest. Random guessing scores 25%. (Our Beginner's Guide [mini-eval](../08-your-first-mini-eval.md) uses the same idea of a fixed test with automatic checking.)

**3. Equal compute, different sizes.** Training compute is roughly **C ≈ 6 × N × D**: six FLOPs per parameter (N) per training token (D). With a fixed C you can train a big model on a few tokens or a small model on many. Which is better? DeepMind's **Chinchilla** paper found that, for compute-optimal training, parameters and tokens should grow together, at about **20 tokens per parameter**.

```
val loss ▲   too small,          too big,
         │   lots of data    ●   too little data
         │        ●                  ●
         │              ● ← the sweet spot for this compute budget
         └──────────────────────────────► model size (log scale)
```

We train three KileGPT sizes, about 20M, 50M and 124M parameters, each with the **same** compute budget, and see which one wins.

## Hands-on

### What you need

- The Part 6 checkpoint (`/workspace/checkpoints/kilegpt-124m/final.pt`)
- About {{CHECK: real Part 7 duration}} on the H100, mostly the three scaling runs

### Step 1: Evaluate and run the scaling experiment

```bash
cd /workspace/KileResearch/labs/model-dev
bash part07/run.sh
```

✅ **You should see** the Part 6 model's validation loss, perplexity and HellaSwag accuracy first, then three short training runs, each introduced by a line like `--- kile-20m: …M params x …M tokens (… tokens/param)`.

### Step 2: Look at the scaling plot

Open `isoflop.png` and `iso_val_curves.png` in `results/model-dev/part07/`.

✅ **You should see** one point per model size. The lowest point is the best size for this budget.

### Step 3 (optional): Only evaluate

```bash
bash part07/run.sh --skip-scaling
```

✅ **You should see** just the evaluation numbers, in a few minutes.

## Expected results

**The Part 6 model**

| Metric | KileGPT | Reference point |
|---|---|---|
| Validation loss | {{RESULT: part07.val_loss}} | — |
| Perplexity | {{RESULT: part07.val_ppl}} | {{RESULT: part07.uniform_ppl}} (uniform guessing) |
| HellaSwag accuracy ({{RESULT: part07.hellaswag_n}} examples) | {{RESULT: part07.hellaswag_acc}} | {{RESULT: part07.hellaswag_random}} (random) |

{{CHECK: we expect HellaSwag a few points above 25%. Above chance is a real signal, but far from strong. State whether the measured gap is meaningful: with about 10,000 examples, a 1-point difference is about 2 standard errors.}}

**Equal compute: {{RESULT: part07.iso_compute_flops}} FLOPs per model**

| Model | Parameters | Tokens | Tokens per parameter | Final val loss |
|---|---|---|---|---|
| kile-20m | {{RESULT: part07.iso_results.0.n_params}} | {{RESULT: part07.iso_results.0.tokens}} | {{RESULT: part07.iso_results.0.tokens_per_param}} | {{RESULT: part07.iso_results.0.final_val_loss}} |
| kile-50m | {{RESULT: part07.iso_results.1.n_params}} | {{RESULT: part07.iso_results.1.tokens}} | {{RESULT: part07.iso_results.1.tokens_per_param}} | {{RESULT: part07.iso_results.1.final_val_loss}} |
| kile-124m | {{RESULT: part07.iso_results.2.n_params}} | {{RESULT: part07.iso_results.2.tokens}} | {{RESULT: part07.iso_results.2.tokens_per_param}} | {{RESULT: part07.iso_results.2.final_val_loss}} |

{{FIGURE: part07/isoflop.png}}

Best size for this budget: **{{RESULT: part07.iso_best_preset}}**. The Chinchilla rule of thumb (D = 20N) predicts about {{RESULT: part07.chinchilla_optimal_params}} parameters.

**What it means.** {{CHECK: compare the measured winner with the Chinchilla estimate. At this tiny scale and short training, expect a rough match at best. Report honestly if the biggest or smallest model wins, and explain why: the smallest model may repeat data, and small runs have noisy losses.}} Three points don't make a law, but they show the method labs use, with more points and much more compute.

**Time and cost:** {{RESULT: part07.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate.}}

## Troubleshooting

- **HellaSwag download fails**: the script loads `Rowan/hellaswag` from the Hugging Face Hub. Check your connection, or set `HF_HOME=/workspace/hf` so a cached copy is reused.
- **Scaling runs take too long**: shrink the budget, for example `bash part07/run.sh --iso-tokens-124m 100000000`.
- **The 20M model's run repeats data**: at a fixed budget, small models read many more tokens. If your corpus is smaller than that, some data is seen twice. This is expected at this scale.

## Key takeaways

- Loss is easier to interpret as perplexity, and easiest next to a baseline such as uniform guessing.
- Benchmarks like HellaSwag can be scored by comparing log-probabilities, with no text generation needed.
- Compute ≈ 6 × parameters × tokens. With a fixed budget, model size and data trade off against each other.
- Chinchilla's ~20 tokens per parameter is a useful starting point, not a law of nature.

## What's next

Our model writes English but can't follow an instruction or solve a maths problem. Post-training fixes the first. In **Part 8** we switch to a stronger base model and teach it the chat format with supervised fine-tuning, then try the same recipe on KileGPT.

*Add a fourth size to `PRESETS` and to the script's list. Does your curve get a clearer minimum? Share the plot.*

## References

- Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361), 2020
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla), 2022
- Zellers et al., [HellaSwag: Can a Machine Really Finish Your Sentence?](https://arxiv.org/abs/1905.07830), 2019
