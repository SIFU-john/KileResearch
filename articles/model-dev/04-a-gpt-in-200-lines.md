# A GPT in 200 Lines

*Kile Research · Build a Model: From Pretraining to RL · Part 4 · ~8 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

---

"Large language model" sounds like something only a big lab could build. The architecture behind GPT-2, though, fits on a couple of screens of PyTorch. The size comes from repeating a small block many times and making it wide.

Today we write that model, KileGPT, count where its parameters live, and run the two sanity checks every model builder runs before spending real GPU hours.

## Why it matters

Once you've written a transformer yourself, a lot of later jargon becomes concrete. "Hidden size", "heads" and "layers" turn into lines of code, and so do memory use and the parameter count. You'll also learn to catch a broken model in seconds, instead of after a wasted hour of training.

## The concept: the GPT pipeline

```
token IDs  [B, T]
   │  token embedding + position embedding           → vectors [B, T, 768]
   ▼
┌─ Block ×12 ─────────────────────────────────────┐
│  x = x + Attention(LayerNorm(x))   tokens look at earlier tokens
│  x = x + MLP(LayerNorm(x))         each token "thinks" on its own
└─────────────────────────────────────────────────┘
   │  final LayerNorm → linear layer to the vocabulary
   ▼
logits  [B, T, 32768]   a score for every possible next token
```

- **Embedding**: a lookup table turns each token ID into a vector of 768 numbers. A second table adds "where am I in the sequence".
- **Causal self-attention**: each position mixes in information from earlier positions, never later ones. The **heads** are 12 independent attention patterns running side by side. (Our Beginner's Guide [KV cache article](../06-kv-cache-explained.md) shows what this costs at inference time.)
- **MLP**: a two-layer network, 4× wider in the middle, applied to each position separately.
- **Residual connections** (`x = x + …`): each block adds a small update to a running stream. This is what lets deep stacks train.
- **Weight tying**: the matrix that turns tokens into vectors is reused, transposed, to turn vectors back into token scores.

The whole thing is [`model.py`](../../labs/model-dev/kilegpt/model.py), including sampling and checkpoint helpers.

**Sanity check 1: the first loss.** Training minimizes **cross-entropy loss**: the negative log of the probability the model gave the correct next token. A freshly initialized model should be equally unsure about all 32,768 tokens, so its loss should be close to ln(32,768) ≈ 10.4. A much higher loss means something is broken, such as bad initialization.

**Sanity check 2: overfit one batch.** Train on the same 16 sequences over and over. A working model memorizes them and the loss heads towards zero. If it can't memorize 16 sequences, it won't learn from a billion tokens.

## Hands-on

### What you need

- The token shards and tokenizer from [Part 3](03-train-your-own-tokenizer.md)
- About 2 minutes on the H100

### Step 1: Read the model

Open `kilegpt/model.py` and find the four classes: `CausalSelfAttention`, `MLP`, `Block` and `GPT`. Every shape comment (`(B, T, C)`) tells you what the tensor holds: batch, time (position) and channels.

✅ **You should see** that `GPT.forward` is just: embed → loop over blocks → norm → project to the vocabulary.

### Step 2: Build it and run the checks

```bash
cd /workspace/KileResearch/labs/model-dev
bash part04/run.sh
```

✅ **You should see** a parameter breakdown, a line like `initial loss 10.4… vs ln(V) = 10.3972`, and overfit losses falling every 10 steps.

### Step 3: Look at the overfit curve

Open `results/model-dev/part04/overfit_one_batch.png`.

✅ **You should see** a steadily falling curve. A flat line means the model isn't learning.

## Expected results

**Where the parameters live** (KileGPT-124M preset: 12 layers, 12 heads, width 768):

| Piece | Parameters |
|---|---|
| Token embedding (shared with the output layer) | {{RESULT: part04.n_params_token_embedding}} |
| Position embedding | {{RESULT: part04.n_params_position_embedding}} |
| One block | {{RESULT: part04.n_params_per_block}} (attention {{RESULT: part04.n_params_attention_per_block}}, MLP {{RESULT: part04.n_params_mlp_per_block}}) |
| **Total** | **{{RESULT: part04.n_params}}** |

{{CHECK: the preset is named 124M after GPT-2, but with our 32,768-token vocabulary (GPT-2 has 50,257) the total should come out nearer 110M. State the real number plainly.}} Notice that the MLP holds about twice as many parameters as attention in every block.

**Sanity checks:** input `{{RESULT: part04.input_shape}}` → logits `{{RESULT: part04.logits_shape}}`. Initial loss **{{RESULT: part04.initial_loss}}** vs ln(V) = {{RESULT: part04.ln_vocab}}. Overfitting one batch for {{RESULT: part04.overfit_steps}} steps took the loss from {{RESULT: part04.overfit_loss_start}} to **{{RESULT: part04.overfit_loss_end}}**.

{{FIGURE: part04/overfit_one_batch.png}}

**What it means.** {{CHECK: expected that the initial loss lands within a few tenths of ln(V) and that the overfit loss falls by several units. If not, investigate before Part 6.}} Both checks pass, so the plumbing works. Whether it learns *general* patterns is Part 6's job.

**Time and cost:** {{RESULT: part04.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate.}}

## Troubleshooting

- **Initial loss far above ln(V)** (for example 15+): the initialization was changed. The output layer must start with small weights (`std=0.02`).
- **Overfit loss stalls**: the learning rate may be too low or too high (the script uses `3e-4`). If you edited the model, check that every block's output is *added* to `x`, not assigned to it.
- **`FileNotFoundError: no val_*.bin shards`**: run Part 3 first.

## Key takeaways

- A GPT is: embeddings → repeated (attention + MLP) blocks with residual connections → a projection to the vocabulary.
- Most parameters sit in the MLPs and the embedding table, so the vocabulary size matters for small models.
- Check that the initial loss is about ln(vocab size) before training.
- Overfit a single batch first. If a model can't memorize, it can't learn.

## What's next

The model works, but how fast? In **Part 5** we add one speed-up at a time (bf16, flash attention, `torch.compile`) and measure how much each one buys on the H100.

*Change `n_layer` or `n_embd` in `PRESETS` and predict the new parameter count before you run it. How close were you?*

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017
- Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2), 2019
- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT): KileGPT follows the same GPT-2-style layout
- Press & Wolf, [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) (weight tying), 2017
