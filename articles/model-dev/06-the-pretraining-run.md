# The Pretraining Run: A Billion Tokens Into KileGPT

*Kile Research · Build a Model: From Pretraining to RL · Part 6 · ~8 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part06/`](../../results/model-dev/part06/).

---

Everything so far has been preparation. We have data, a tokenizer, a model and a fast training loop. Today we press go: about a billion tokens of educational web text, streamed through KileGPT for roughly an hour.

At the start the model outputs random tokens. By the end it writes fluent, mostly grammatical English, though it often isn't true. Watching that happen is one of the best ways to build intuition for what pretraining actually does.

## Why it matters

Pretraining is where almost all of a model's compute and knowledge come from. The recipe is surprisingly standard: the AdamW optimizer, a learning-rate warmup, a cosine decay and regular checkpoints. Learning to read a loss curve, and to resume after a crash, are skills you'll use on every training job.

## The concept: four ingredients of a training run

**1. Next-token loss.** Every position in every 1,024-token window is a prediction exercise. The loss is the average cross-entropy over all of them (Part 4). Lower means the model is less surprised by real text.

**2. Big batches through gradient accumulation.** We want each update to average over about **0.5M tokens**, the batch size GPT-3 Small used. That doesn't fit in memory at once, so we run 16 micro-batches of 32 × 1,024 tokens, add up their gradients, and only then take one optimizer step.

**3. AdamW with warmup and cosine decay.**

```
lr ▲      ┌──────╮
   │     /        ╲___
   │    /             ╲____
   │   /                   ╲_____  (ends at 10% of peak)
   └──┴────────────────────────────► step
     warmup        cosine decay
```

**AdamW** gives each parameter its own adaptive step size, and its **weight decay** gently pulls weights towards zero. Warmup avoids huge early updates while Adam's statistics are still noisy. The cosine decay then shrinks the steps so the model settles into a good minimum.

**4. Checkpoints and resume.** Every 500 steps we save the model *and* optimizer state to `/workspace`. The save is atomic: we write to a temporary file, then rename it, so a crash never leaves half a checkpoint behind. Re-running the same command continues where it stopped.

We also track **validation loss** on held-out text every 250 steps. If training loss keeps falling while validation loss rises, the model is memorizing instead of learning.

## Hands-on

### What you need

- Parts 2–3 done (token shards in `/workspace/data/tokens`)
- The timing run done, so `PRETRAIN_TOKENS` is set in `/workspace/kile_config.env`
- About 35 minutes on the H100 (ours: 34.1 min for 1B tokens)

### Step 1: Start the run in a session that survives disconnects

```bash
cd /workspace/KileResearch/labs/model-dev
tmux new -s pretrain          # if your SSH drops, re-attach with: tmux attach -t pretrain
bash part06/run.sh
```

✅ **You should see** the model summary, then a line every 10 steps: `step 10/… loss … lr … norm … tok/s MFU …`.

### Step 2: Watch it learn

Every 250 steps a `val loss` line appears, and every 500 steps a sample continuation of "The water cycle is".

✅ **You should see** loss drop fast in the first few hundred steps and then slowly. Samples go from random tokens to word salad to readable sentences.

### Step 3 (optional): Test resume

Press Ctrl-C after a checkpoint (after step 500), then run `bash part06/run.sh` again.

✅ **You should see** `resumed from /workspace/checkpoints/kilegpt-124m/latest.pt at step 500`, and the loss picks up where it left off.

### Step 4: Read the curves

Open `loss_curve.png` and `lr_schedule.png` in `results/model-dev/part06/`.

✅ **You should see** training and validation loss tracking each other closely, and the warmup-then-cosine learning-rate shape.

## Expected results

KileGPT (110,925,312 parameters) trained for 1,907 steps × 524,288 tokens = 1,000,000,000 tokens (0.83 passes over our corpus), with a peak learning rate of 0.0015 and gradient accumulation 16.

| Progress | Training loss |
|---|---|
| 10% | 5.721 |
| 50% | 3.711 |
| 100% | 3.396 |

Final **validation loss 3.436** (perplexity 31.07). Throughput 509,693 tok/s at MFU 39.9%. Total training compute: 7.74 × 10^17 FLOPs.

![Training and validation loss of KileGPT-124M over one billion tokens](../../results/model-dev/part06/loss_curve.png)

**Samples from the final model** (temperature 0.8):

> The water cycle is actually at an equilibrium at the equilibrium at the equilibrium at a very low equilibrium for a very long time, and it begins at the lowest level of entropy, and at a very low entropy level. The very high entropy level causes the water cycle to increase by half. The total entropy of water is about 0.5 =

> In 1905, Albert Einstein was able to predict how the world would look if things could exist. In his famous "Problem Problem" (1933), he used a mathematical model to determine the probabilities of things in the universe. In his paper, Einstein argued that, by the time the universe was still there, there would be no light

> The best way to learn programming is to use the programs in your lessons. It is important that you know about the basics and it is also not a programming language. It is a programming language that you use to program your programs. You can use the programs in your lessons to train your program to do more than you can in your classes.

**What it means.** Validation loss (3.436) ended within 0.04 of training loss (3.396), a small train–validation loss gap after 0.83 passes over the data. These averages cannot tell us whether the model memorised individual training examples. The samples are the classic picture of a small pretrained model. Grammar, punctuation and topic flow are mostly right: "The best way to learn programming is to use the programs in your lessons" reads like a real sentence. Meaning and facts are not: Einstein gets a made-up 1933 "Problem Problem", and the water-cycle sample loops on "at the equilibrium". Our interpretation: the model has learned the *form* of educational English (grammar, topic flow, typical phrasing) much better than facts, which need far more data and parameters.

**Time and cost:** 34.1 min of run time on the H100, about $2.50 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this). This is the most expensive part of the series.

**Try our model without training it.** The KileGPT we trained here is on the Hugging Face Hub as [`sifujohn/kilegpt-124m`](https://huggingface.co/sifujohn/kilegpt-124m). It's stored as a standard GPT-2 model, so it loads with plain `transformers`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("sifujohn/kilegpt-124m")
model = AutoModelForCausalLM.from_pretrained("sifujohn/kilegpt-124m")
inputs = tok("The water cycle is", return_tensors="pt")
print(tok.decode(model.generate(**inputs, max_new_tokens=50, do_sample=True, temperature=0.8, top_k=50)[0]))
```

To publish your own checkpoint the same way, see [`export/to_hf.py`](../../labs/model-dev/export/to_hf.py).

## Troubleshooting

- **Loss is `nan` or explodes**: lower the peak learning rate (`bash part06/run.sh --lr 6e-4`). Our gradient clipping at 1.0 usually prevents this.
- **Out of memory**: use `--micro-batch 16`. Gradient accumulation adjusts automatically, so the effective batch stays at 0.5M tokens.
- **Resumed run starts from scratch**: you passed `--fresh`, or the checkpoint folder isn't on `/workspace`.
- **`training tokens exceed the corpus size` note**: the run repeats some data. That's fine for a lab, but Part 2 can collect more text with `--tokens`.

## Key takeaways

- Pretraining is next-token prediction at scale: the same loss as Part 4, applied to a billion tokens.
- Gradient accumulation gives you large effective batches on one GPU.
- Warmup plus cosine decay is the standard learning-rate schedule. Look at the LR curve as well as the loss curve.
- Checkpoint the optimizer state as well as the model, write checkpoints atomically, and make every long job resumable.

## What's next

The loss went down, but is the model actually *good*? In **Part 7** we evaluate it properly: perplexity, a common-sense benchmark, and a mini scaling experiment that asks whether we picked the right model size.

*Post your final validation loss and your favourite (or worst) sample in the comments.*

## References

- Loshchilov & Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (AdamW), 2019
- Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3; batch sizes and schedules, Table 2.1), 2020
- Loshchilov & Hutter, [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) (cosine schedule), 2017
- Karpathy, [build-nanogpt](https://github.com/karpathy/build-nanogpt): a similar GPT-2-scale training walkthrough
