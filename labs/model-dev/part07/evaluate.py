"""Part 7: did it learn? (a) val loss, perplexity and HellaSwag for the Part 6 model,
(b) a mini scaling experiment: three model sizes trained with the *same* compute budget.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kilegpt import eval as E  # noqa: E402
from kilegpt import model as M  # noqa: E402
from kilegpt.common import Run, add_common_args, autocast_for, env_int, pick_device, read_metrics  # noqa: E402
from kilegpt.data import TokenLoader  # noqa: E402
from kilegpt.plots import line_plot  # noqa: E402
from kilegpt.tokenizer import load  # noqa: E402
from kilegpt.train import SpeedFlags, TrainConfig, eval_loss, pretrain  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--hellaswag-n", type=int, default=0, help="0 = all 10,042 validation examples")
    ap.add_argument("--iso-tokens-124m", type=int, default=env_int("ISO_TOKENS_124M", 200_000_000),
                    help="compute budget, expressed as tokens for the 124M model")
    ap.add_argument("--skip-scaling", action="store_true")
    args = ap.parse_args()
    _previous = read_metrics("part07", args.smoke) or {}      # read before Run() overwrites anything
    run = Run("part07", smoke=args.smoke, config=vars(args))
    device = pick_device(args.smoke)
    ac = autocast_for(device)
    tok = load(run.ws / "tokenizer" / "kile32k.json")
    tokens_dir = run.ws / "data" / "tokens"

    # (a) the Part 6 model
    model, ck = M.load_checkpoint(run.ws / "checkpoints" / "kilegpt-124m" / "final.pt", device)
    T = model.cfg.block_size
    val = TokenLoader(tokens_dir, "val", 4 if args.smoke else 32, T, device)
    vl = eval_loss(model, val, 4 if args.smoke else 200, ac)
    run.metrics.update({"val_loss": round(vl, 4), "val_ppl": round(E.perplexity(vl), 2),
                        "uniform_ppl": tok.get_vocab_size()})
    run.log(f"Part 6 model: val loss {vl:.4f}, perplexity {E.perplexity(vl):.1f} "
            f"(a uniform guess would be {tok.get_vocab_size():,})")
    rows = E.synthetic_hellaswag() if args.smoke else E.load_hellaswag(run.ws / "evals", args.hellaswag_n or None)
    acc = E.hellaswag_accuracy(model, tok, rows, device, ac)
    run.metrics.update({"hellaswag_n": len(rows), "hellaswag_acc": round(acc, 4), "hellaswag_random": 0.25})
    run.log(f"HellaSwag ({len(rows)} examples): {acc:.1%} (random = 25%)")
    run.save()
    del model

    # (b) equal-compute ("IsoFLOP") comparison of three sizes
    if args.skip_scaling:
        # keep the scaling results from an earlier full run instead of wiping them
        for k, v in _previous.items():
            if k.startswith("iso_") or k in ("chinchilla_optimal_params",) or k.startswith("history_kile"):
                run.metrics.setdefault(k, v)
        run.finish()
        return
    presets = ["smoke-xs", "smoke", "smoke-l"] if args.smoke else ["kile-20m", "kile-50m", "kile-124m"]
    ref = M.build("smoke" if args.smoke else "kile-124m", vocab_size=tok.get_vocab_size(),
                  block_size=64 if args.smoke else 1024)
    budget_flops = ref.flops_per_token() * (512 * 8 if args.smoke else args.iso_tokens_124m)
    run.metrics["iso_compute_flops"] = float(budget_flops)
    run.metrics["chinchilla_optimal_params"] = int(math.sqrt(budget_flops / (6 * 20)))   # C = 6ND, D = 20N
    sizes = []
    for preset in presets:
        m = M.build(preset, vocab_size=tok.get_vocab_size(), block_size=64 if args.smoke else 1024)
        tokens = int(budget_flops / m.flops_per_token())
        if args.smoke:
            cfg = TrainConfig(preset=preset, seq_len=64, micro_batch=4, total_batch_tokens=512,
                              total_tokens=tokens, warmup_steps=2, eval_every=4, eval_batches=2,
                              ckpt_every=10**9, sample_every=10**9, speed=SpeedFlags(compile=False))
        else:
            cfg = TrainConfig(preset=preset, total_tokens=tokens, warmup_steps=100,
                              eval_every=100, eval_batches=40, ckpt_every=10**9, sample_every=10**9,
                              max_lr={"kile-20m": 3e-3, "kile-50m": 2e-3, "kile-124m": 1.5e-3}[preset])
        run.log(f"--- {preset}: {m.num_params() / 1e6:.1f}M params x {tokens / 1e6:.0f}M tokens "
                f"({tokens / m.num_params():.1f} tokens/param)")
        pretrain(run, cfg, tokens_dir, tok, run.ws / "checkpoints" / "part07" / preset, device,
                 resume=False, history_key=f"history_{preset}")
        h = run.metrics[f"history_{preset}"]
        sizes.append({"preset": preset, "n_params": m.num_params(), "tokens": tokens,
                      "tokens_per_param": round(tokens / m.num_params(), 1),
                      "final_val_loss": run.metrics["final_val_loss"]})
        run.metrics[f"history_{preset}"] = h[::max(1, len(h) // 200)] + [h[-1]]
        run.save()
    for k in ("final_step", "final_train_loss", "final_val_loss", "final_val_ppl", "median_tok_per_sec",
              "median_mfu", "train_flops", "n_params", "max_steps", "train_tokens_available", "val_tokens"):
        run.metrics.pop(k, None)                   # these belonged to the last size only
    run.metrics["iso_results"] = sizes
    best = min(sizes, key=lambda s: s["final_val_loss"])
    run.metrics["iso_best_preset"] = best["preset"]
    for s in sizes:
        run.log(f"{s['preset']}: val loss {s['final_val_loss']}")
    line_plot(run.out / "isoflop.png",
              {"same compute": ([s["n_params"] / 1e6 for s in sizes], [s["final_val_loss"] for s in sizes])},
              "parameters (millions, log scale)", "final val loss", "Equal compute, three model sizes", logx=True)
    curves = {}
    for p in presets:
        h = run.metrics[f"history_{p}"]
        curves[p] = ([r["tokens"] / 1e6 for r in h if "val_loss" in r], [r["val_loss"] for r in h if "val_loss" in r])
    line_plot(run.out / "iso_val_curves.png", curves, "tokens seen (millions)", "val loss",
              "Validation loss while training (equal total compute)")
    run.finish()


if __name__ == "__main__":
    main()
