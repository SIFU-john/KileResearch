"""Part 4: build KileGPT, count its parameters, check the first loss and overfit one batch.

Two sanity checks every model builder runs before spending real GPU hours:
1. At initialization the model should be "evenly unsure": loss ~= ln(vocab_size).
2. On a single repeated batch, loss should fall towards 0. If it can't memorize 16 sequences,
   it can't learn from a billion tokens.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt import model as M  # noqa: E402
from kilegpt.common import Run, add_common_args, autocast_for, pick_device, seed_everything  # noqa: E402
from kilegpt.data import TokenLoader  # noqa: E402
from kilegpt.plots import line_plot  # noqa: E402
from kilegpt.tokenizer import load  # noqa: E402


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    seed_everything(args.seed)
    run = Run("part04", smoke=args.smoke)
    device = pick_device(args.smoke)
    ac = autocast_for(device)
    tok = load(run.ws / "tokenizer" / "kile32k.json")
    V = tok.get_vocab_size()
    preset, T, B, steps = ("smoke", 64, 4, 30) if args.smoke else ("kile-124m", 1024, 16, 100)
    model = M.build(preset, vocab_size=V, block_size=T).to(device)

    emb = model.wte.weight.numel()
    pos = model.wpe.weight.numel()
    blk = sum(p.numel() for p in model.blocks[0].parameters())
    attn = sum(p.numel() for p in model.blocks[0].attn.parameters())
    mlp = sum(p.numel() for p in model.blocks[0].mlp.parameters())
    run.metrics.update({"preset": preset, "vocab_size": V, "n_params": model.num_params(),
                        "n_params_token_embedding": emb, "n_params_position_embedding": pos,
                        "n_params_per_block": blk, "n_params_attention_per_block": attn,
                        "n_params_mlp_per_block": mlp, "n_layers": model.cfg.n_layer,
                        "n_embd": model.cfg.n_embd, "n_head": model.cfg.n_head})
    run.log(f"{preset}: {model.num_params() / 1e6:.2f}M params "
            f"(token emb {emb / 1e6:.1f}M, per block {blk / 1e6:.2f}M = attn {attn / 1e6:.2f}M + mlp {mlp / 1e6:.2f}M)")

    loader = TokenLoader(run.ws / "data" / "tokens", "val", B, T, device, seed=0)
    x, y = loader.next_batch()
    run.metrics["input_shape"] = list(x.shape)
    with torch.no_grad(), ac():
        logits, loss = model(x, y)
    run.metrics["logits_shape"] = list(logits.shape)
    run.metrics["initial_loss"] = round(loss.item(), 4)
    run.metrics["ln_vocab"] = round(math.log(V), 4)
    run.log(f"logits {tuple(logits.shape)}; initial loss {loss.item():.4f} vs ln(V) = {math.log(V):.4f}")

    opt = model.configure_optimizer(lr=3e-4, weight_decay=0.0, fused=device == "cuda")
    curve = []
    for step in range(steps):
        with ac():
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        curve.append(round(loss.item(), 4))
        if step % 10 == 0:
            run.log(f"  overfit step {step}: loss {loss.item():.4f}")
    run.metrics["overfit_steps"] = steps
    run.metrics["overfit_loss_start"] = curve[0]
    run.metrics["overfit_loss_end"] = curve[-1]
    run.metrics["overfit_curve"] = curve
    line_plot(run.out / "overfit_one_batch.png", {"train loss": (list(range(steps)), curve)},
              "step", "loss", "Overfitting one batch (sanity check)")
    run.finish()


if __name__ == "__main__":
    main()
