"""Part 10: preference tuning with hand-written DPO, starting from the Part 8 SFT model.

Pairs come from the model's own samples on the RL split, ranked by the Part 9 reward.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kilegpt.common import Run, add_common_args, autocast_for, pick_device, seed_everything  # noqa: E402
from kilegpt.dpo import build_pairs, train_dpo  # noqa: E402
from kilegpt.plots import line_plot  # noqa: E402
from kilegpt.policy import HFPolicy, gen_settings  # noqa: E402
from kilegpt.reward import evaluate, splits  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--problems", type=int, default=0, help="0 = whole RL split")
    args = ap.parse_args()
    seed_everything(args.seed)
    run = Run("part10", smoke=args.smoke, config=vars(args))
    device = pick_device(args.smoke)
    ac = autocast_for(device)
    data = splits(args.smoke)
    gs = gen_settings(args.smoke)
    probs = data["rl"][: args.problems or None]

    pol = HFPolicy(run.ws / "models" / "qwen-sft", device)
    pairs, stats = build_pairs(pol, probs, k=args.k, temperature=0.8,
                               max_new_tokens=gs["max_new_tokens"], batch_size=128, log=run.log)
    run.metrics["pairs"] = stats
    if pairs:
        p = pairs[0]
        run.metrics["example_pair"] = {"prompt": pol.decode(p["prompt"])[-300:],
                                       "chosen": pol.decode(p["chosen"]), "rejected": pol.decode(p["rejected"])}
    if args.smoke and not pairs:   # a random tiny model never answers right; fake a pair to exercise the loop
        c = pol.generate([pol.prompt_ids(probs[0]["question"])], n=2, temperature=1.0, max_new_tokens=8)
        pairs = [{"prompt": pol.prompt_ids(probs[0]["question"]), "chosen": c[0] or [pol.eos_id],
                  "rejected": c[1] or [pol.eos_id]}]
        run.metrics["example_pair"] = {"prompt": "(smoke)", "chosen": "(smoke)", "rejected": "(smoke)"}
    if not pairs:
        run.save()
        sys.exit("No usable pairs: every problem was all-right or all-wrong. Try --k 8 or more --problems.")
    run.save()
    bs, mb = (2, 1) if args.smoke else (32, 8)
    hist = train_dpo(pol, pairs, beta=args.beta, lr=args.lr, epochs=args.epochs, batch_size=min(bs, len(pairs)),
                     micro_batch=mb, autocast=ac, log=run.log)
    run.metrics["history"] = hist
    run.metrics["final_pref_accuracy"] = hist[-1]["pref_accuracy"]
    run.metrics["final_margin"] = round(hist[-1]["reward_chosen"] - hist[-1]["reward_rejected"], 4)
    run.metrics["final_reward_chosen"] = hist[-1]["reward_chosen"]
    run.metrics["final_reward_rejected"] = hist[-1]["reward_rejected"]
    run.metrics["steps"] = len(hist)
    run.metrics["dpo"] = evaluate(pol, data["eval"], log=run.log, **gs)
    pol.save(run.ws / "models" / "qwen-dpo")
    line_plot(run.out / "dpo_curves.png",
              {"implicit reward: chosen": ([r["step"] for r in hist], [r["reward_chosen"] for r in hist]),
               "implicit reward: rejected": ([r["step"] for r in hist], [r["reward_rejected"] for r in hist])},
              "step", "beta x log-ratio vs reference", "DPO pushes chosen up and rejected down")
    run.finish()


if __name__ == "__main__":
    main()
