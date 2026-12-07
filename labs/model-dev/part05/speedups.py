"""Part 5: add one speed-up at a time and measure training throughput on the H100.

Each row adds one change on top of the previous row, so the speed-ups stack.
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kilegpt.common import Run, add_common_args, pick_device  # noqa: E402
from kilegpt.plots import bar_plot  # noqa: E402
from kilegpt.train import SpeedFlags, bench_throughput  # noqa: E402

BASELINE = SpeedFlags(tf32=False, bf16=False, attn="manual", compile=False, fused_adamw=False)
STEPS = [
    ("1_fp32_baseline", {}),
    ("2_tf32", {"tf32": True}),
    ("3_bf16_autocast", {"bf16": True}),
    ("4_flash_attention", {"attn": "sdpa"}),
    ("5_torch_compile", {"compile": True}),
    ("6_fused_adamw", {"fused_adamw": True}),
]


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--micro-batch", type=int, default=16)
    args = ap.parse_args()
    run = Run("part05", smoke=args.smoke, config=vars(args))
    device = pick_device(args.smoke)
    preset, T, mb, warm, steps = ("smoke", 64, 4, 1, 2) if args.smoke else ("kile-124m", 1024, args.micro_batch, 10, 20)
    flags = BASELINE
    rows = {}
    for name, change in STEPS:
        flags = replace(flags, **change)
        res = bench_throughput(preset, flags, 32768, device, micro_batch=mb, seq_len=T,
                               warmup=warm, steps=steps)
        rows[name] = res
        run.log(f"{name:20s} {res['tok_per_sec']:>10,} tok/s  {res['ms_per_step']:>8} ms/step  "
                f"MFU {res['mfu']}  peak mem {res['peak_mem_gb']} GB")
        run.metrics["results"] = rows
        run.save()
    base = rows["1_fp32_baseline"]["tok_per_sec"]
    for name in rows:
        rows[name]["speedup_vs_baseline"] = round(rows[name]["tok_per_sec"] / base, 2)
    final = rows[STEPS[-1][0]]
    run.metrics.update({"results": rows, "total_speedup": final["speedup_vs_baseline"],
                        "final_tok_per_sec": final["tok_per_sec"], "final_mfu": final["mfu"],
                        "baseline_tok_per_sec": base, "micro_batch": mb, "seq_len": T})
    bar_plot(run.out / "speedups.png", [n.split("_", 1)[1] for n in rows],
             [r["tok_per_sec"] / 1e3 for r in rows.values()],
             "thousand tokens / second", "KileGPT-124M training throughput, one change at a time")
    run.finish()


if __name__ == "__main__":
    main()
