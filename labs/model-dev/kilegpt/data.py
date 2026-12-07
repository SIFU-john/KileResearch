"""Part 2 (and reused later): get raw web text, clean it, dedup it, split it, and load token shards.

Pipeline:  stream documents -> quality filters -> exact dedup -> hash-based train/val split
           -> JSONL text shards in <ws>/data/text/   (tokenized into .bin shards in Part 3)
"""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

# ---------------------------------------------------------------- sources

FINEWEB = ("HuggingFaceFW/fineweb-edu", "sample-10BT")


def stream_fineweb():
    """Yield {"text", "url"} dicts from FineWeb-Edu without downloading the whole thing."""
    from datasets import load_dataset
    ds = load_dataset(FINEWEB[0], name=FINEWEB[1], split="train", streaming=True)
    for row in ds:
        yield {"text": row["text"], "url": row.get("url", "")}


_WORDS = ("the model learns patterns from data and every token carries a little information "
          "about language science history water energy cells planets numbers students teachers "
          "read write measure compare explain because therefore however").split()


def synthetic_corpus(n_docs=600, seed=0):
    """Offline stand-in for --smoke runs. Includes junk and duplicates so every filter fires."""
    rng = random.Random(seed)
    docs = []
    for i in range(n_docs):
        sents = []
        for _ in range(rng.randint(4, 20)):
            words = [rng.choice(_WORDS) for _ in range(rng.randint(6, 16))]
            sents.append(" ".join(words).capitalize() + ".")
        docs.append({"text": " ".join(sents), "url": f"https://site{i % 7}.example/{i}"})
    docs += [{"text": "Buy now!!! $$$ ### @@@ 1234 5678 %%% ^^^ &&& *** " * 8, "url": "https://spam.example"}] * 5
    docs += [{"text": "too short", "url": "https://tiny.example"}] * 5
    docs += [dict(d) for d in docs[:40]]                      # exact duplicates
    rng.shuffle(docs)
    yield from docs


# ---------------------------------------------------------------- filters

def quality_reason(text, min_chars=200, max_chars=100_000):
    """Return None if the document passes, else the name of the first rule it fails.

    These are simple heuristics in the spirit of the Gopher/C4 rules. FineWeb-Edu is already
    filtered, so expect few rejections; the point is to see how each rule works.
    """
    n = len(text)
    if n < min_chars:
        return "too_short"
    if n > max_chars:
        return "too_long"
    letters = sum(c.isalpha() for c in text)
    if letters / n < 0.6:
        return "low_alpha_ratio"            # mostly symbols, numbers or markup
    words = text.split()
    mean_len = sum(len(w) for w in words) / max(len(words), 1)
    if not 3 <= mean_len <= 10:
        return "odd_word_length"            # gibberish or long base64-style tokens
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines and len(set(lines)) / len(lines) < 0.7:
        return "repeated_lines"             # boilerplate menus, cookie banners
    return None


_NORM = re.compile(r"[^a-z ]+")


def dedup_key(text):
    """Normalize, then hash: catches copies that differ only in case, digits, punctuation or spacing."""
    norm = " ".join(_NORM.sub(" ", text.lower()).split())
    return hashlib.sha1(norm.encode()).hexdigest()


def is_val(key, val_fraction=0.005):
    """Deterministic split by hash, so a document can never land in both train and val."""
    return int(key[:8], 16) / 0xFFFFFFFF < val_fraction


# ---------------------------------------------------------------- the pipeline

def build_text_corpus(source, out_dir, target_chars, docs_per_shard=50_000, log=print,
                      val_fraction=0.005):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jsonl"):          # re-runs start clean
        old.unlink()
    seen, reasons, domains, lengths = set(), Counter(), Counter(), []
    stats = Counter()
    shard_idx, shard_docs, train_f = 0, 0, None
    val_f = open(out_dir / "val.jsonl", "w")

    def new_shard(i):
        return open(out_dir / f"train_{i:03d}.jsonl", "w")

    train_f = new_shard(0)
    for doc in source:
        stats["docs_seen"] += 1
        text = doc["text"].strip()
        r = quality_reason(text)
        if r:
            reasons[r] += 1
            continue
        key = dedup_key(text)
        if key in seen:
            reasons["duplicate"] += 1
            continue
        seen.add(key)
        stats["docs_kept"] += 1
        stats["chars_kept"] += len(text)
        lengths.append(len(text))
        if doc.get("url"):
            domains[urlparse(doc["url"]).netloc.removeprefix("www.")] += 1
        line = json.dumps({"text": text}) + "\n"
        if is_val(key, val_fraction):
            val_f.write(line)
            stats["val_docs"] += 1
            stats["val_chars"] += len(text)
        else:
            train_f.write(line)
            shard_docs += 1
            if shard_docs >= docs_per_shard:
                train_f.close()
                shard_idx, shard_docs = shard_idx + 1, 0
                train_f = new_shard(shard_idx)
        if stats["docs_seen"] % 100_000 == 0:
            log(f"  seen {stats['docs_seen']:,} docs, kept {stats['docs_kept']:,}, "
                f"{stats['chars_kept'] / 1e9:.2f} GB text")
        if stats["chars_kept"] >= target_chars:
            break
    train_f.close()
    val_f.close()
    lengths = np.array(lengths)
    return {
        "docs_seen": stats["docs_seen"],
        "docs_kept": stats["docs_kept"],
        "kept_fraction": round(stats["docs_kept"] / max(stats["docs_seen"], 1), 4),
        "removed_by_rule": dict(reasons),
        "chars_kept": stats["chars_kept"],
        "val_docs": stats["val_docs"],
        "val_chars": stats["val_chars"],
        "train_shards": shard_idx + 1,
        "doc_chars_p10": int(np.percentile(lengths, 10)),
        "doc_chars_median": int(np.median(lengths)),
        "doc_chars_p90": int(np.percentile(lengths, 90)),
        "top_domains": domains.most_common(10),
    }


def iter_texts(path_or_paths, limit_chars=None):
    """Yield the "text" field from one or more JSONL shards."""
    paths = [path_or_paths] if isinstance(path_or_paths, (str, Path)) else path_or_paths
    total = 0
    for p in paths:
        with open(p) as f:
            for line in f:
                t = json.loads(line)["text"]
                yield t
                total += len(t)
                if limit_chars and total >= limit_chars:
                    return


# ---------------------------------------------------------------- token shards (Parts 3, 5-7)

class TokenLoader:
    """Random (x, y) windows from uint16 token shards written in Part 3.

    Every batch picks random offsets across all shards. With ~1B tokens and one pass that is
    close enough to "each token seen about once" for our purposes, and it makes resume trivial.
    """

    def __init__(self, data_dir, split, batch_size, seq_len, device, seed=0):
        files = sorted(Path(data_dir).glob(f"{split}_*.bin"))
        if not files:
            raise FileNotFoundError(f"no {split}_*.bin shards in {data_dir}. Run Part 3 first.")
        self.shards = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.sizes = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.total_tokens = int(self.sizes.sum())
        self.B, self.T, self.device = batch_size, seq_len, device
        self.rng = np.random.default_rng(seed)

    def next_batch(self):
        import torch
        probs = self.sizes / self.sizes.sum()
        which = self.rng.choice(len(self.shards), size=self.B, p=probs)
        rows = []
        for s in which:
            start = self.rng.integers(0, self.sizes[s] - self.T - 1)
            rows.append(np.asarray(self.shards[s][start:start + self.T + 1], dtype=np.int64))
        buf = torch.from_numpy(np.stack(rows))
        x, y = buf[:, :-1], buf[:, 1:]
        if self.device == "cuda":
            return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x.to(self.device), y.to(self.device)

    def sequential_batches(self, max_batches):
        """Deterministic non-overlapping windows (for validation loss)."""
        import torch
        data = np.concatenate([np.asarray(s) for s in self.shards])
        n = (len(data) - 1) // self.T
        rows = min(n, max_batches * self.B)
        for i in range(0, rows - self.B + 1, self.B):
            chunk = np.stack([data[(i + j) * self.T:(i + j) * self.T + self.T + 1] for j in range(self.B)])
            buf = torch.from_numpy(chunk.astype(np.int64)).to(self.device)
            yield buf[:, :-1], buf[:, 1:]
