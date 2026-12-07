"""Part 6: the real pretraining run for KileGPT-124M.

Safe to interrupt: a checkpoint is written every 500 steps. Re-run the same command to resume.
Use --fresh to ignore an existing checkpoint and start over.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kilegpt.common import Run, add_common_args, env_int, pick_device  # noqa: E402
from kilegpt.plots import line_plot  # noqa: E402
from kilegpt.tokenizer import load  # noqa: E402
from kilegpt.train import SAMPLE_PROMPTS, SpeedFlags, TrainConfig, pretrain, sample_text  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--tokens", type=int, default=env_int("PRETRAIN_TOKENS", 1_000_000_000))
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    device = pick_device(args.smoke)
    if args.smoke:
        cfg = TrainConfig(preset="smoke", seq_len=64, micro_batch=4, total_batch_tokens=512,
                          total_tokens=512 * 20, warmup_steps=4, eval_every=10, eval_batches=2,
                          ckpt_every=10, sample_every=10, speed=SpeedFlags(compile=False))
    else:
        cfg = TrainConfig(total_tokens=args.tokens, micro_batch=args.micro_batch, max_lr=args.lr)
    run = Run("part06", smoke=args.smoke,
              config={"preset": cfg.preset, "total_tokens": cfg.total_tokens, "seq_len": cfg.seq_len,
                      "total_batch_tokens": cfg.total_batch_tokens, "micro_batch": cfg.micro_batch,
                      "grad_accum": cfg.grad_accum, "max_lr": cfg.max_lr, "warmup_steps": cfg.warmup_steps,
                      "weight_decay": cfg.weight_decay, "max_steps": cfg.max_steps})
    tok = load(run.ws / "tokenizer" / "kile32k.json")
    model = pretrain(run, cfg, run.ws / "data" / "tokens", tok, run.ws / "checkpoints" / "kilegpt-124m",
                     device, resume=not args.fresh)
    if cfg.total_tokens > run.metrics["train_tokens_available"]:
        run.log("NOTE: training tokens exceed the corpus size, so some data was seen more than once.")
    run.metrics["epochs_over_data"] = round(cfg.total_tokens / run.metrics["train_tokens_available"], 2)

    h = run.metrics["history"]
    line_plot(run.out / "loss_curve.png",
              {"train": ([r["tokens"] / 1e6 for r in h], [r["loss"] for r in h]),
               "val": ([r["tokens"] / 1e6 for r in h if "val_loss" in r], [r["val_loss"] for r in h if "val_loss" in r])},
              "tokens seen (millions)", "loss", "KileGPT-124M pretraining")
    line_plot(run.out / "lr_schedule.png", {"lr": ([r["step"] for r in h], [r["lr"] for r in h])},
              "step", "learning rate", "Warmup + cosine decay")
    for frac in (0.1, 0.5, 1.0):
        r = h[min(len(h) - 1, int(len(h) * frac) - 1)]
        run.metrics[f"train_loss_at_{int(frac * 100)}pct"] = r["loss"]
    run.metrics["final_samples"] = sample_text(model, tok, device, SAMPLE_PROMPTS,
                                               max_new=24 if args.smoke else 64)
    for s in run.metrics["final_samples"]:
        run.log(f"sample: {s!r}")
    run.metrics["history"] = h[::max(1, len(h) // 400)] + [h[-1]]    # keep metrics.json small
    run.finish()


if __name__ == "__main__":
    main()
