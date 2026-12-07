"""Part 8: SFT teaches the format. Run on Qwen2.5-0.5B base (main) and on our KileGPT (comparison).

Three Qwen runs/evals and two KileGPT evals:
  qwen_base -> qwen_sft (loss masked to the answer) and qwen_sft_nomask (loss on everything)
  kilegpt_base -> kilegpt_sft
All are scored on the same 500 GSM8K test problems with the Part 9 harness.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt.common import Run, add_common_args, autocast_for, pick_device, seed_everything  # noqa: E402
from kilegpt.plots import line_plot  # noqa: E402
from kilegpt.policy import HFPolicy, KileGPTPolicy, base_model_path, gen_settings  # noqa: E402
from kilegpt.reward import evaluate, splits  # noqa: E402
from kilegpt.sft import build_examples, collate, train_sft  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kile-epochs", type=int, default=3)
    ap.add_argument("--kile-lr", type=float, default=5e-5)
    ap.add_argument("--skip-nomask", action="store_true")
    ap.add_argument("--skip-kilegpt", action="store_true")
    args = ap.parse_args()
    seed_everything(args.seed)
    run = Run("part08", smoke=args.smoke, config=vars(args))
    device = pick_device(args.smoke)
    ac = autocast_for(device)
    data = splits(args.smoke)
    gs = gen_settings(args.smoke)
    bs, mb = (4, 2) if args.smoke else (32, 8)
    run.metrics["n_sft_examples"] = len(data["sft"])
    run.metrics["n_eval"] = len(data["eval"])
    base_path = base_model_path(run.ws, args.smoke)

    # --- show what one training example looks like, and which tokens get a loss
    pol = HFPolicy(base_path, device)
    ex, _ = build_examples(pol, data["sft"][:1])
    _, _, lm = collate(ex, pol.pad_id, "cpu")
    run.metrics["example_prompt_text"] = pol.prompt_text(data["sft"][0]["question"])
    run.metrics["example_answer_text"] = pol.decode(ex[0][1])
    run.metrics["example_prompt_tokens"] = len(ex[0][0])
    run.metrics["example_answer_tokens"] = len(ex[0][1])
    run.metrics["example_loss_token_fraction"] = round(lm.sum().item() / lm.numel(), 3)

    # --- Qwen base, before SFT
    run.log("evaluating Qwen2.5-0.5B base")
    run.metrics["qwen_base"] = evaluate(pol, data["eval"], log=run.log, **gs)
    run.save()

    # --- Qwen SFT with loss masking (the model we carry forward to Parts 9-12)
    examples, dropped = build_examples(pol, data["sft"])
    run.metrics["sft_tokens_per_epoch"] = sum(len(p) + len(a) for p, a in examples)
    hist = train_sft(pol, examples, epochs=args.epochs, lr=args.lr, batch_size=bs, micro_batch=mb,
                     autocast=ac, log=run.log, mask_prompt=True)
    run.metrics["qwen_sft_history"] = hist
    run.metrics["qwen_sft"] = evaluate(pol, data["eval"], log=run.log, **gs)
    pol.save(run.ws / "models" / "qwen-sft")
    run.log(f"saved {run.ws / 'models' / 'qwen-sft'}")
    run.save()
    del pol
    if device == "cuda":
        torch.cuda.empty_cache()

    # --- ablation: no loss masking
    if not args.skip_nomask:
        pol = HFPolicy(base_path, device)
        hist_nm = train_sft(pol, examples, epochs=args.epochs, lr=args.lr, batch_size=bs, micro_batch=mb,
                            autocast=ac, log=run.log, mask_prompt=False)
        run.metrics["qwen_sft_nomask_history"] = hist_nm
        run.metrics["qwen_sft_nomask"] = evaluate(pol, data["eval"], log=run.log, **gs)
        run.save()
        del pol
        if device == "cuda":
            torch.cuda.empty_cache()

    # --- the same recipe on our own KileGPT-124M
    if not args.skip_kilegpt:
        kpol = KileGPTPolicy(run.ws / "checkpoints" / "kilegpt-124m" / "final.pt",
                             run.ws / "tokenizer" / "kile32k.json", device)
        run.metrics["kilegpt_base"] = evaluate(kpol, data["eval"], log=run.log, **gs)
        kex, kdrop = build_examples(kpol, data["sft"], max_len=kpol.model.cfg.block_size)
        run.metrics["kilegpt_sft_dropped_too_long"] = kdrop
        khist = train_sft(kpol, kex, epochs=args.kile_epochs, lr=args.kile_lr, batch_size=bs,
                          micro_batch=mb * 2, autocast=ac, log=run.log, mask_prompt=True)
        run.metrics["kilegpt_sft_history"] = khist
        run.metrics["kilegpt_sft"] = evaluate(kpol, data["eval"], log=run.log, **gs)
        kpol.save(run.ws / "checkpoints" / "kilegpt-sft.pt")

    curves = {"Qwen SFT (masked)": ([r["step"] for r in hist], [r["loss"] for r in hist])}
    if "kilegpt_sft_history" in run.metrics:
        kh = run.metrics["kilegpt_sft_history"]
        curves["KileGPT SFT"] = ([r["step"] for r in kh], [r["loss"] for r in kh])
    line_plot(run.out / "sft_loss.png", curves, "step", "loss on answer tokens", "SFT training loss")
    for k in ("qwen_sft_history", "qwen_sft_nomask_history", "kilegpt_sft_history"):
        if k in run.metrics:
            h = run.metrics[k]
            run.metrics[k] = h[::max(1, len(h) // 100)]
    run.finish()


if __name__ == "__main__":
    main()
