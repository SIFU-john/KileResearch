# Train Your Own Tokenizer

*Kile Research · Build a Model: From Pretraining to RL · Part 3 · ~7 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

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
- About {{CHECK: fill in the real Part 3 duration}}, mostly spent tokenizing the full corpus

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
| Vocabulary | {{RESULT: part03.vocab_size}} | {{RESULT: part03.gpt2_vocab_size}} |
| Bytes per token, held-out text | {{RESULT: part03.val_bytes_per_token_ours}} | {{RESULT: part03.val_bytes_per_token_gpt2}} |
| Tokens for our test sentence | {{RESULT: part03.sentence_n_tokens_ours}} | {{RESULT: part03.sentence_n_tokens_gpt2}} |

On held-out text, our tokenizer needs **{{RESULT: part03.token_savings_vs_gpt2_pct}}% fewer tokens** than GPT-2's. {{CHECK: we expect a small saving or rough parity. Our vocabulary is smaller (which hurts compression), but it was trained on the same kind of text it is tested on (which helps). Explain whichever effect wins.}}

Sentence: "{{RESULT: part03.sentence}}"

- Ours: {{RESULT: part03.sentence_tokens_ours}}
- GPT-2: {{RESULT: part03.sentence_tokens_gpt2}}

The full corpus became **{{RESULT: part03.train_tokens}} training tokens** and {{RESULT: part03.val_tokens}} validation tokens. BPE training took {{RESULT: part03.bpe_train_seconds}} s and tokenizing everything took {{RESULT: part03.encode_seconds}} s.

**Time and cost:** {{RESULT: part03.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate; like Part 2, this is CPU work.}}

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
