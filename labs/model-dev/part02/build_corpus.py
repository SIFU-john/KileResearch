"""Part 2: build our pretraining corpus from FineWeb-Edu.

stream -> filter -> dedup -> train/val split -> <workspace>/data/text/*.jsonl  (+ stats)
The token budget comes from the timing run (PRETRAIN_TOKENS); we collect a little extra text.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kilegpt import data  # noqa: E402
from kilegpt.common import Run, add_common_args, env_int  # noqa: E402
from kilegpt.plots import bar_plot  # noqa: E402

CHARS_PER_TOKEN_GUESS = 4.8   # English web text is ~4-5 characters per token; we measure it in Part 3


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--tokens", type=int, default=env_int("PRETRAIN_TOKENS", 1_000_000_000))
    ap.add_argument("--margin", type=float, default=1.15, help="collect this much extra text")
    args = ap.parse_args()
    run = Run("part02", smoke=args.smoke, config=vars(args))
    out_dir = run.ws / "data" / "text"
    if args.smoke:
        source, target_chars, per_shard = data.synthetic_corpus(), 10**12, 200
    else:
        source = data.stream_fineweb()
        target_chars = int(args.tokens * CHARS_PER_TOKEN_GUESS * args.margin)
        per_shard = 50_000
    run.log(f"target: ~{args.tokens / 1e9:.2f}B tokens -> collecting {target_chars / 1e9:.2f} GB of text")
    stats = data.build_text_corpus(source, out_dir, target_chars, docs_per_shard=per_shard,
                                   log=run.log, val_fraction=0.2 if args.smoke else 0.005)
    run.metrics.update(stats)

    # estimate tokens with GPT-2's tokenizer on a sample (our own tokenizer comes in Part 3)
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        sample = list(data.iter_texts(out_dir / "train_000.jsonl", limit_chars=20_000_000))
        chars = sum(len(t) for t in sample)
        toks = sum(len(enc.encode_ordinary(t)) for t in sample)
        run.metrics["gpt2_chars_per_token"] = round(chars / toks, 3)
        run.metrics["est_gpt2_tokens_total"] = int(stats["chars_kept"] / (chars / toks))
    except ImportError:
        run.log("tiktoken not installed; skipping GPT-2 token estimate")
    for line in open(out_dir / "train_000.jsonl"):
        run.metrics["example_kept_doc"] = json.loads(line)["text"][:400]
        break

    removed = stats["removed_by_rule"]
    if removed:
        bar_plot(run.out / "removed_by_rule.png", list(removed), list(removed.values()),
                 "documents removed", "Why documents were filtered out")
    for k in ("docs_seen", "docs_kept", "kept_fraction", "removed_by_rule", "chars_kept",
              "val_docs", "doc_chars_median", "est_gpt2_tokens_total"):
        run.log(f"{k}: {run.metrics.get(k)}")
    run.finish()


if __name__ == "__main__":
    main()
