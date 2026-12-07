"""Part 11: policy gradients -> GRPO. (1) a 5-armed bandit on CPU, (2) GRPO on GSM8K from the SFT model,
(3) the "try it on KileGPT" box: the same GRPO on our own 124M model.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt.common import Run, add_common_args, autocast_for, env_int, pick_device, seed_everything  # noqa: E402
from kilegpt.plots import line_plot  # noqa: E402
from kilegpt.policy import HFPolicy, KileGPTPolicy, gen_settings  # noqa: E402
from kilegpt.reward import evaluate, splits  # noqa: E402
from kilegpt.rl import bandit, grpo  # noqa: E402


def smooth(xs, k=10):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--steps", type=int, default=env_int("GRPO_STEPS", 200))
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--init", default="qwen-sft", help="model dir under <workspace>/models to start from")
    ap.add_argument("--kilegpt-steps", type=int, default=20, help="0 = skip the KileGPT box")
    args = ap.parse_args()
    seed_everything(args.seed)
    run = Run("part11", smoke=args.smoke, config=vars(args))
    device = pick_device(args.smoke)
    ac = autocast_for(device)
    data = splits(args.smoke)
    gs = gen_settings(args.smoke)
    if args.smoke:
        args.steps, args.prompts_per_step, args.group_size, args.max_new_tokens = 2, 2, 2, 8
        args.kilegpt_steps = min(args.kilegpt_steps, 1)

    # (1) bandit
    run.metrics["bandit_no_baseline"] = bandit(baseline="none")
    run.metrics["bandit_group_baseline"] = bandit(baseline="group")
    for k in ("bandit_no_baseline", "bandit_group_baseline"):
        c = run.metrics[k]
        run.metrics[f"{k}_final_p_best"] = c[-1]["p_best_arm"]
        run.log(f"{k}: P(best arm) {c[0]['p_best_arm']:.2f} -> {c[-1]['p_best_arm']:.2f}")
    line_plot(run.out / "bandit.png",
              {"REINFORCE, raw reward": ([r["step"] for r in run.metrics["bandit_no_baseline"]],
                                         [r["p_best_arm"] for r in run.metrics["bandit_no_baseline"]]),
               "group baseline (GRPO idea)": ([r["step"] for r in run.metrics["bandit_group_baseline"]],
                                              [r["p_best_arm"] for r in run.metrics["bandit_group_baseline"]])},
              "step", "probability of picking the best arm", "A 5-armed bandit learns by trial and error")

    # (2) GRPO on Qwen SFT
    init = run.ws / "models" / args.init
    policy, ref = HFPolicy(init, device), HFPolicy(init, device)   # ref stays frozen; both fp32 so KL starts at 0
    run.metrics["start"] = evaluate(policy, data["eval"], log=run.log, **gs)
    hist = grpo(policy, ref, data["rl"], steps=args.steps, prompts_per_step=args.prompts_per_step,
                group_size=args.group_size, lr=args.lr, kl_coef=args.kl_coef, temperature=args.temperature,
                max_new_tokens=args.max_new_tokens, micro_batch=4 if args.smoke else 16, autocast=ac,
                log=run.log, on_step=lambda s, r: run.save() if s % 10 == 0 else None)
    run.metrics["history"] = hist
    run.metrics["grpo"] = evaluate(policy, data["eval"], log=run.log, **gs)
    first, last = hist[: max(1, len(hist) // 10)], hist[-max(1, len(hist) // 10):]
    for key in ("reward", "accuracy", "mean_len", "kl", "frac_groups_no_signal"):
        run.metrics[f"train_{key}_first10pct"] = round(sum(r[key] for r in first) / len(first), 4)
        run.metrics[f"train_{key}_last10pct"] = round(sum(r[key] for r in last) / len(last), 4)
    run.metrics["mean_step_seconds"] = round(sum(r["step_seconds"] for r in hist) / len(hist), 1)
    policy.save(run.ws / "models" / "qwen-grpo")
    steps = [r["step"] for r in hist]
    line_plot(run.out / "grpo_reward.png", {"train reward (10-step avg)": (steps, smooth([r["reward"] for r in hist]))},
              "step", "mean reward (fraction correct)", "GRPO on GSM8K: training reward")
    line_plot(run.out / "grpo_kl.png",
              {"KL to reference": (steps, smooth([r["kl"] for r in hist]))}, "step", "KL", "Drift from the SFT model")
    line_plot(run.out / "grpo_length.png",
              {"mean answer length": (steps, smooth([r["mean_len"] for r in hist]))}, "step", "tokens",
              "Answer length during GRPO")
    del policy, ref
    if device == "cuda":
        torch.cuda.empty_cache()

    # (3) the KileGPT box
    if args.kilegpt_steps:
        ck = run.ws / "checkpoints" / "kilegpt-sft.pt"
        tokp = run.ws / "tokenizer" / "kile32k.json"
        kp, kr = KileGPTPolicy(ck, tokp, device), KileGPTPolicy(ck, tokp, device)
        kh = grpo(kp, kr, data["rl"], steps=args.kilegpt_steps, prompts_per_step=args.prompts_per_step,
                  group_size=args.group_size, lr=1e-5, kl_coef=args.kl_coef, temperature=args.temperature,
                  max_new_tokens=min(args.max_new_tokens, 256), micro_batch=4 if args.smoke else 32,
                  autocast=ac, log=run.log)
        run.metrics["kilegpt_box"] = {
            "steps": len(kh), "mean_reward": round(sum(r["reward"] for r in kh) / len(kh), 4),
            "max_reward": max(r["reward"] for r in kh),
            "mean_frac_groups_no_signal": round(sum(r["frac_groups_no_signal"] for r in kh) / len(kh), 3),
            "history": kh}
    run.finish()


if __name__ == "__main__":
    main()
