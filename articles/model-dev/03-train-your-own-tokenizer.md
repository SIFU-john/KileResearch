# Train Your Own Tokenizer

*Kile Research · Build a Model: From Pretraining to RL · Part 3 · ~7 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part03/`](../../results/model-dev/part03/).

---

In the Beginner's Guide we counted tokens with someone else's tokenizer. But somebody had to *make* that tokenizer, and it was trained on somebody else's data.

Today we train our own on the corpus from Part 2. It takes a few minutes, and it decides how many tokens every later part has to process. A tokenizer that fits your data turns the same text into fewer tokens, so the model learns faster and its context window holds more.

## Why it matters

A model's speed and memory are measured in tokens (see [Beginner's Guide, Part 2](../02-tokens-explained.md)). If your tokenizer splits text into 10% fewer tokens, pretraining reads the same corpus 10% faster and each 1,024-token window holds 10% more text. The tokenizer also fixes the **vocabulary size**, which sets the size of the model's first and last layers, as you'll see in Part 4.

## The concept: byte-pair encoding

**Byte-pair encoding (BPE)** builds a vocabulary bottom-up:

1. Start with the 256 possible bytes. Any text can be written in these, so nothing is ever "unknown".
2. Count every adjacent pair of symbols in the training text.
3. Merge the most frequent pair into a new symbol, for example `t` + `h` → `th`.
4. Repeat until the vocabulary reaches the size you want.

```
"the cat"   t h e ␣ c a t      after merges:  "the" "␣cat"
```

Frequent words become single tokens, and rare words fall back to pieces. We train with Hugging Face's `tokenizers` library, which runs this loop in Rust at a speed Python can't match. We also add four **special tokens** we'll need later: `<|endoftext|>` (marks the boundary between documents) and `<|user|>`, `<|assistant|>`, `<|end|>` (for chat formatting in Part 8).

**Our choice: 32,768 tokens.** GPT-2 uses 50,257 tokens. A smaller vocabulary means smaller embedding tables in our small model, and 32,768 is 2¹⁵, a size GPUs handle efficiently. It also fits in 16-bit integers, which halves the size of our token files.

## Hands-on

### What you need

- The text shards from [Part 2](02-where-pretraining-data-comes-from.md) in `/workspace/data/text`
- About 5 minutes on a CPU (ours: 28 s to train the BPE, then 4.7 min to tokenize the full corpus)

### Step 1: Train, compare and tokenize

```bash
cd /workspace/KileResearch/labs/model-dev
bash part03/run.sh
```

The script ([`train_tokenizer.py`](../../labs/model-dev/part03/train_tokenizer.py)) does three things:

1. Trains a 32,768-token BPE on the first ~1 GB of training text.
2. Measures **bytes per token** (higher means better compression) on validation text the tokenizer never saw, for our tokenizer and for GPT-2's.
3. Converts the whole corpus into flat arrays of 16-bit token IDs: `train_NNN.bin` and `val_000.bin`.

✅ **You should see** `trained 32768-token BPE in …s`, then a `bytes/token: ours … vs GPT-2 …` line.

### Step 2: Look at one sentence

In `results/model-dev/part03/metrics.json`, compare `sentence_tokens_ours` with `sentence_tokens_gpt2`.

✅ **You should see** the same sentence split two ways. The `Ġ` character is how byte-level BPE shows a leading space.

### Step 3: Check the token shards

```bash
ls -lh /workspace/data/tokens
```

✅ **You should see** `train_*.bin` files of about 200 MB each (100M tokens × 2 bytes) and one smaller `val_000.bin`.

## Expected results

| | Ours (trained here) | GPT-2 |
|---|---|---|
| Vocabulary | 32,768 | 50,257 |
| Bytes per token, held-out text | 4.598 | 4.616 |
| Tokens for our test sentence | 19 | 19 |

On held-out text the two tokenizers come out **almost exactly even**: ours produced 1,092,889 tokens and GPT-2's 1,088,591, so ours needs 0.4% *more*. Two effects cancel out. Our vocabulary is about a third smaller (32,768 against 50,257 entries), which costs compression, but it was trained on the same kind of educational web text it is tested on, which gains it back. Our interpretation: for a small model the trade is worth it. We get GPT-2-level compression with 17,489 fewer rows in the embedding table, about 13M fewer parameters at width 768.

Sentence: "Photosynthesis converts sunlight, water and CO2 into glucose; it's how plants make food."

- Ours: `Phot` `osynthesis` `Ġconverts` `Ġsunlight` `,` `Ġwater` `Ġand` `ĠCO` `2` `Ġinto` `Ġglucose` `;` `Ġit` `'s` `Ġhow` `Ġplants` `Ġmake` `Ġfood` `.`
- GPT-2: `Photos` `ynthesis` ` converts` ` sunlight` `,` ` water` ` and` ` CO` `2` ` into` ` glucose` `;` ` it` `'s` ` how` ` plants` ` make` ` food` `.`

The full corpus became **1,198,827,959 training tokens** and 6,061,684 validation tokens. BPE training took 27.6 s and tokenizing everything took 281.1 s.

**Time and cost:** 5.2 min of run time on the H100, about $0.38 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this).

## Troubleshooting

- **`No text shards found`**: Part 2 hasn't run, or it wrote somewhere else. Check that `/workspace/data/text/train_000.jsonl` exists.
- **Out of memory during BPE training**: lower `--train-chars` (for example `--train-chars 300000000`). BPE doesn't need the whole corpus to learn good merges.
- **`uint16 shards need vocab < 65,536`**: you raised `--vocab` above 65,535. Either stay below it or change the shard dtype to `uint32` in `tokenizer.py` and `data.py`.

## Key takeaways

- A tokenizer is learned from data. BPE repeatedly merges the most frequent pair of symbols.
- Compression (bytes per token) directly affects training speed and how much text fits in context.
- Vocabulary size is a trade-off: bigger compresses better but makes the model's embedding layers larger.
- Special tokens such as `<|endoftext|>` and chat markers are reserved up front, because the model will rely on them later.

## What's next

We have tokens. In **Part 4** we build the model that reads them: a GPT in about 200 lines of PyTorch.

*Train a tokenizer with `--vocab 8192` and `--vocab 65000`. How does compression change? Post your numbers.*

## References

- Sennrich et al., [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (BPE for NLP), 2016
- Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, byte-level BPE), 2019
- Hugging Face, [`tokenizers` documentation](https://huggingface.co/docs/tokenizers)
- OpenAI, [`tiktoken`](https://github.com/openai/tiktoken)
