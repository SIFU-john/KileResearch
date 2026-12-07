"""Part 3: train a byte-level BPE tokenizer on our own corpus and turn the corpus into token shards.

We use the Hugging Face `tokenizers` library (Rust, fast) for the BPE training itself. The
algorithm is the one from art. 02: start from bytes, repeatedly merge the most frequent pair.
"""
from pathlib import Path

import numpy as np

SPECIAL = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|end|>"]
EOT = "<|endoftext|>"


def train_bpe(texts, vocab_size, out_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes: nothing is ever "unknown"
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return tok


def load(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def bytes_per_token(texts, encode_fn):
    """Compression: how many UTF-8 bytes each token covers on average. Higher = fewer tokens."""
    n_bytes = n_tok = 0
    for t in texts:
        n_bytes += len(t.encode("utf-8"))
        n_tok += len(encode_fn(t))
    return n_bytes / max(n_tok, 1), n_tok


def write_shards(tok, jsonl_paths, out_dir, prefix, shard_tokens=100_000_000, log=print):
    """Tokenize JSONL docs into flat uint16 arrays: doc tokens, EOT, doc tokens, EOT, ..."""
    from .data import iter_texts
    assert tok.get_vocab_size() < 2 ** 16, "uint16 shards need vocab < 65,536"
    eot = tok.token_to_id(EOT)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buf, n_buf, shard, total = [], 0, 0, 0

    def flush(final=False):
        nonlocal buf, n_buf, shard
        if not buf:
            return
        arr = np.concatenate(buf).astype(np.uint16)
        arr.tofile(out_dir / f"{prefix}_{shard:03d}.bin")
        log(f"  wrote {prefix}_{shard:03d}.bin ({len(arr) / 1e6:.1f}M tokens)")
        buf, n_buf, shard = [], 0, shard + 1

    batch = []
    for text in iter_texts(jsonl_paths):
        batch.append(text)
        if len(batch) == 1000:
            for enc in tok.encode_batch(batch):
                ids = np.array(enc.ids + [eot], dtype=np.uint16)
                buf.append(ids); n_buf += len(ids); total += len(ids)
            batch = []
            if n_buf >= shard_tokens:
                flush()
    for enc in tok.encode_batch(batch):
        ids = np.array(enc.ids + [eot], dtype=np.uint16)
        buf.append(ids); n_buf += len(ids); total += len(ids)
    flush(final=True)
    return total, shard
