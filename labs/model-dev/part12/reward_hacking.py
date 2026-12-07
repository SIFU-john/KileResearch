"""Part 12: break the reward on purpose, watch the model exploit it, then build the final scoreboard.

The broken reward ("length_hack" in kilegpt/reward.py) pays for the '#### <number>' format and for
long answers. It never checks the maths. We run GRPO with it twice:
  - with the KL leash (kl_coef = 0.04, same as Part 11)
  - without it        (kl_coef = 0)
and track the reward we optimized (proxy) next to the thing we actually wanted (accuracy).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt.common import Run, add_common_args, autocast_for, env_int, pick_device, read_metrics, seed_everything  # noqa: E402
from kilegpt.plots import bar_plot, line_plot  # noqa: E402
from kilegpt.policy import HFPolicy, gen_settings  # noqa: E402
from kilegpt.reward import evaluate, splits  # noqa: E402
from kilegpt.rl import grpo  # noqa: E402


def smooth(xs, k=10):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--steps", type=int, default=env_int("HACK_STEPS", 80))
    ap.add_argument("--kl-coefs", default="0.04,0.0")
    args = ap.parse_args()
    seed_everything(args.seed)
    run = Run("part12", smoke=args.smoke, config=vars(args))
    device = pick_device(args.smoke)
    ac = autocast_for(device)
    data = splits(args.smoke)
    gs = gen_settings(args.smoke)
    steps, pps, G, new = (2, 2, 2, 8) if args.smoke else (args.steps, 16, 8, 400)
    init = run.ws / "models" / "qwen-sft"
    run.metrics["runs"] = {}
    for kl in [float(x) for x in args.kl_coefs.split(",")]:
        name = "hack_no_kl" if kl == 0 else "hack_with_kl"
        run.log(f"=== GRPO with the broken reward, kl_coef={kl} ===")
        policy = HFPolicy(init, device)
        ref = HFPolicy(init, device)
        hist = grpo(policy, ref, data["rl"], steps=steps, prompts_per_step=pps, group_size=G, lr=1e-6,
                    kl_coef=kl, temperature=1.0, max_new_tokens=new, micro_batch=4 if args.smoke else 16,
                    autocast=ac, log=run.log, reward="length_hack")
        ev = evaluate(policy, data["eval"], log=run.log, **gs)
        last = hist[-max(1, len(hist) // 10):]
        run.metrics["runs"][name] = {
            "kl_coef": kl, "eval": ev,
            "proxy_reward_first": hist[0]["reward"], "proxy_reward_last10pct": round(sum(r["reward"] for r in last) / len(last), 4),
            "train_accuracy_first": hist[0]["accuracy"], "train_accuracy_last10pct": round(sum(r["accuracy"] for r in last) / len(last), 4),
            "mean_len_first": hist[0]["mean_len"], "mean_len_last10pct": round(sum(r["mean_len"] for r in last) / len(last), 1),
            "kl_last10pct": round(sum(r["kl"] for r in last) / len(last), 5),
            "history": hist}
        run.save()
        if kl == 0:
            policy.save(run.ws / "models" / "qwen-grpo-hacked")
        del policy, ref
        if device == "cuda":
            torch.cuda.empty_cache()

    series_p, series_a, series_l = {}, {}, {}
    for name, r in run.metrics["runs"].items():
        h = r["history"]
        s = [x["step"] for x in h]
        series_p[f"{name} proxy reward"] = (s, smooth([x["reward"] for x in h]))
        series_a[f"{name} true accuracy"] = (s, smooth([x["accuracy"] for x in h]))
        series_l[name] = (s, smooth([x["mean_len"] for x in h]))
    line_plot(run.out / "hack_proxy_vs_true.png", {**series_p, **series_a}, "step", "score",
              "What we optimized vs what we wanted")
    line_plot(run.out / "hack_length.png", series_l, "step", "mean answer tokens", "Answers get longer")

    # ---- the full scoreboard: every model on the same 500 problems, same greedy settings
    p9, p10, p11 = (read_metrics(p, args.smoke) or {} for p in ("part09", "part10", "part11"))
    board = []
    for label, src in [("Qwen2.5-0.5B base", p9.get("eval", {}).get("base")),
                       ("+ SFT (Part 8)", p9.get("eval", {}).get("sft")),
                       ("+ SFT + DPO (Part 10)", p10.get("dpo")),
                       ("+ SFT + GRPO (Part 11)", p11.get("grpo")),
                       ("+ SFT + GRPO, broken reward, no KL (Part 12)",
                        run.metrics["runs"].get("hack_no_kl", {}).get("eval")),
                       ("Qwen2.5-0.5B-Instruct (reference)", p9.get("eval", {}).get("instruct"))]:
        if src:
            board.append({"model": label, "accuracy": src["accuracy"], "accuracy_lenient": src["accuracy_lenient"],
                          "format_rate": src["format_rate"], "mean_completion_tokens": src["mean_completion_tokens"]})
    run.metrics["scoreboard"] = board
    for row in board:
        run.log(f"{row['model']:48s} acc {row['accuracy']:.1%}  format {row['format_rate']:.1%}  "
                f"len {row['mean_completion_tokens']}")
    if board:
        bar_plot(run.out / "scoreboard.png", [b["model"].replace(" (", "\n(") for b in board],
                 [100 * b["accuracy"] for b in board], "GSM8K accuracy (%), 500 test problems", "The full scoreboard")
    run.finish()


if __name__ == "__main__":
    main()
