"""Part 3: train a 32k-token BPE tokenizer on our corpus, compare it with GPT-2's, write token shards.

Outputs: <workspace>/tokenizer/kile32k.json and <workspace>/data/tokens/{train,val}_NNN.bin
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kilegpt import data, tokenizer  # noqa: E402
from kilegpt.common import Run, add_common_args  # noqa: E402

SENTENCE = "Photosynthesis converts sunlight, water and CO2 into glucose; it's how plants make food."


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--train-chars", type=int, default=1_000_000_000,
                    help="how much text the BPE trainer sees (it does not need the whole corpus)")
    args = ap.parse_args()
    if args.smoke:
        args.vocab, args.train_chars = 512, 10**9
    run = Run("part03", smoke=args.smoke, config=vars(args))
    text_dir = run.ws / "data" / "text"
    train_files = sorted(text_dir.glob("train_*.jsonl"))
    if not train_files:
        sys.exit("No text shards found. Run Part 2 first.")
    tok_path = run.ws / "tokenizer" / "kile32k.json"

    t = time.time()
    tok = tokenizer.train_bpe(data.iter_texts(train_files, limit_chars=args.train_chars), args.vocab, tok_path)
    run.metrics["bpe_train_seconds"] = round(time.time() - t, 1)
    run.metrics["vocab_size"] = tok.get_vocab_size()
    run.log(f"trained {tok.get_vocab_size()}-token BPE in {run.metrics['bpe_train_seconds']}s -> {tok_path}")

    # compression on held-out text the tokenizer never saw
    val_texts = list(data.iter_texts(text_dir / "val.jsonl", limit_chars=5_000_000))
    ours, n_ours = tokenizer.bytes_per_token(val_texts, lambda s: tok.encode(s).ids)
    run.metrics["val_bytes_per_token_ours"] = round(ours, 3)
    run.metrics["val_tokens_ours"] = n_ours
    run.metrics["sentence"] = SENTENCE
    run.metrics["sentence_tokens_ours"] = tok.encode(SENTENCE).tokens
    run.metrics["sentence_n_tokens_ours"] = len(tok.encode(SENTENCE).ids)
    try:
        import tiktoken
        gpt2 = tiktoken.get_encoding("gpt2")
        theirs, n_theirs = tokenizer.bytes_per_token(val_texts, gpt2.encode_ordinary)
        run.metrics["val_bytes_per_token_gpt2"] = round(theirs, 3)
        run.metrics["val_tokens_gpt2"] = n_theirs
        run.metrics["gpt2_vocab_size"] = gpt2.n_vocab
        run.metrics["token_savings_vs_gpt2_pct"] = round(100 * (1 - n_ours / n_theirs), 1)
        ids = gpt2.encode_ordinary(SENTENCE)
        run.metrics["sentence_tokens_gpt2"] = [gpt2.decode([i]) for i in ids]
        run.metrics["sentence_n_tokens_gpt2"] = len(ids)
        run.log(f"bytes/token: ours {ours:.3f} vs GPT-2 {theirs:.3f} "
                f"({run.metrics['token_savings_vs_gpt2_pct']}% fewer tokens)")
    except ImportError:
        run.log("tiktoken not installed; skipping GPT-2 comparison")

    # turn the whole corpus into token shards for Parts 4-7
    tok_dir = run.ws / "data" / "tokens"
    for old in tok_dir.glob("*.bin"):
        old.unlink()
    t = time.time()
    n_train, _ = tokenizer.write_shards(tok, train_files, tok_dir, "train",
                                        shard_tokens=10_000 if args.smoke else 100_000_000, log=run.log)
    n_val, _ = tokenizer.write_shards(tok, [text_dir / "val.jsonl"], tok_dir, "val", log=run.log)
    run.metrics.update({"train_tokens": n_train, "val_tokens": n_val,
                        "encode_seconds": round(time.time() - t, 1)})
    run.log(f"train tokens: {n_train:,}  val tokens: {n_val:,}")
    run.finish()


if __name__ == "__main__":
    main()
