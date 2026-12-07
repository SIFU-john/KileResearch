"""Phase C helper: replace {{RESULT: partNN.key}} and {{FIGURE: partNN/file.png}} in the
model-dev articles with values from results/model-dev/partNN/metrics.json. Numbers come only
from those files. {{CHECK: ...}} markers are left for a human (or agent) to resolve by hand.

    python fill_results.py --dry-run   # show what would be filled
    python fill_results.py             # rewrite the articles in place
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_placeholders import FIGURE, RESULT, resolve  # noqa: E402
from kilegpt.common import REPO, results_root  # noqa: E402

PCT_KEYS = ("accuracy", "format_rate", "frac_", "pass_at", "kept_fraction", "pref_accuracy",
            "hellaswag_acc", "hellaswag_random", "mfu", "p_best", "loss_token_fraction")
FIGURE_ALT = {
    "removed_by_rule.png": "Bar chart of how many documents each quality filter removed",
    "overfit_one_batch.png": "Training loss falling while KileGPT memorizes a single batch",
    "speedups.png": "Bar chart of KileGPT-124M training throughput as each speed-up is added",
    "loss_curve.png": "Training and validation loss of KileGPT-124M over one billion tokens",
    "isoflop.png": "Final validation loss of three model sizes trained with the same compute",
    "sft_loss.png": "SFT training loss for Qwen2.5-0.5B and KileGPT",
    "dpo_curves.png": "DPO implicit rewards of chosen and rejected answers during training",
    "bandit.png": "Probability of choosing the best bandit arm over training, with and without a baseline",
    "grpo_reward.png": "GRPO training reward on GSM8K over training steps",
    "hack_proxy_vs_true.png": "Proxy reward rising while true accuracy falls under the broken reward",
    "scoreboard.png": "GSM8K accuracy of every model in the series on the same 500 problems",
}


def fmt(key, v):
    leaf = key.split(".")[-1]
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, str):
        return " ".join(v.split()) if "\n" in v else v
    if isinstance(v, list):
        if v and all(isinstance(x, str) for x in v):
            return " ".join(f"`{x}`" for x in v)
        if v and all(isinstance(x, list) and len(x) == 2 for x in v):          # top_domains
            return ", ".join(f"{a} ({b:,})" for a, b in v)
        return "×".join(str(x) for x in v)                                     # tensor shapes
    if isinstance(v, dict):
        return ", ".join(f"{k.replace('_', ' ')} {val:,}" for k, val in v.items())
    if any(k in leaf for k in PCT_KEYS) and isinstance(v, (int, float)) and v <= 1 and "reward" not in leaf:
        return f"{100 * v:.1f}%"
    if leaf == "iso_compute_flops" or leaf == "train_flops":
        exp = len(str(int(v))) - 1
        return f"{v / 10 ** exp:.2f} × 10^{exp}"
    if leaf == "wall_clock_seconds":
        return f"{v / 60:.1f} min" if v >= 60 else f"{v:.0f} s"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if v.is_integer() and abs(v) >= 1000:
            return f"{int(v):,}"
        return f"{v:,.4g}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = results_root(False)
    cache = {}

    def metrics(part):
        if part not in cache:
            cache[part] = json.loads((root / part / "metrics.json").read_text())
        return cache[part]

    for md in sorted((REPO / "articles" / "model-dev").glob("*.md")):
        text = md.read_text()

        def rep(m):
            part, key = m.group(1), m.group(2)
            return fmt(key, resolve(metrics(part), key))

        def fig(m):
            part, name = m.group(1), m.group(2)
            alt = FIGURE_ALT.get(name, name)
            return f"![{alt}](../../results/model-dev/{part}/{name})"

        new = FIGURE.sub(fig, RESULT.sub(rep, text))
        n = len(RESULT.findall(text)) + len(FIGURE.findall(text))
        print(f"{md.name}: filled {n}")
        if args.dry_run:
            continue
        md.write_text(new)


if __name__ == "__main__":
    main()
