"""Part 9: how do we score an answer? Parser tests, the reward function, the official scoreboard
entries for base / SFT / Instruct, and how much learning signal sampling gives us (pass@k).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt.common import Run, add_common_args, pick_device, seed_everything  # noqa: E402
from kilegpt.policy import INSTRUCT_ID, HFPolicy, base_model_path, gen_settings  # noqa: E402
from kilegpt.reward import correctness_reward, evaluate, gold_answer, run_parser_tests, splits  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--k", type=int, default=8, help="samples per problem for pass@k")
    ap.add_argument("--k-problems", type=int, default=200)
    args = ap.parse_args()
    seed_everything(args.seed)
    run = Run("part09", smoke=args.smoke, config=vars(args))
    device = pick_device(args.smoke)
    data = splits(args.smoke)
    gs = gen_settings(args.smoke)

    tests = run_parser_tests()
    run.metrics["parser_tests"] = tests
    run.metrics["parser_tests_passed"] = sum(t["pass"] for t in tests)
    run.metrics["parser_tests_total"] = len(tests)
    run.log(f"parser tests: {run.metrics['parser_tests_passed']}/{len(tests)} passed")

    models = {"base": base_model_path(run.ws, args.smoke),
              "sft": str(run.ws / "models" / "qwen-sft"),
              "instruct": base_model_path(run.ws, True) if args.smoke else INSTRUCT_ID}
    run.metrics["eval"] = {}
    for name, path in models.items():
        run.log(f"evaluating {name}: {path}")
        pol = HFPolicy(path, device)   # fp32 weights, same as Parts 8, 10-12, so scores compare
        run.metrics["eval"][name] = evaluate(pol, data["eval"], log=run.log, **gs)
        run.save()
        if name == "sft":
            # How often does the SFT model get a problem right if it gets k tries at temperature 1?
            # RL can only learn from problems where *some* tries are right and some are wrong.
            probs = data["rl"][: (4 if args.smoke else args.k_problems)]
            prompts = [pol.prompt_ids(p["question"]) for p in probs]
            comps = pol.generate(prompts, n=args.k, temperature=1.0,
                                 max_new_tokens=gs["max_new_tokens"], batch_size=128)
            per_problem = []
            for i, p in enumerate(probs):
                gold = gold_answer(p["answer"])
                per_problem.append(sum(correctness_reward(pol.decode(c), gold)
                                       for c in comps[i * args.k:(i + 1) * args.k]))
            n = len(probs)
            run.metrics["sampling"] = {
                "problems": n, "k": args.k,
                "pass_at_1_sampled": round(sum(per_problem) / (n * args.k), 4),
                "pass_at_k": round(sum(c > 0 for c in per_problem) / n, 4),
                "frac_all_wrong": round(sum(c == 0 for c in per_problem) / n, 4),
                "frac_all_right": round(sum(c == args.k for c in per_problem) / n, 4),
                "frac_mixed": round(sum(0 < c < args.k for c in per_problem) / n, 4),
            }
            run.log(f"sampling: {run.metrics['sampling']}")
        del pol
        if device == "cuda":
            torch.cuda.empty_cache()
    run.finish()


if __name__ == "__main__":
    main()
