"""Part 0: is this GPU what we paid for? Versions, a matmul speed test and a persistence check.

    python part00/gpu_check.py                  # first boot: measure + write a marker to /workspace
    python part00/gpu_check.py --verify-persist # after stop -> start: is the marker still there?
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt.common import Run, add_common_args, pick_device  # noqa: E402
from kilegpt.train import peak_tflops  # noqa: E402


def matmul_tflops(n, dtype, device, iters=50):
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    for _ in range(5):                       # warm-up: first calls include one-off setup costs
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t) / iters
    return 2 * n ** 3 / dt / 1e12            # an n x n matmul is n^3 multiply-adds = 2n^3 FLOPs


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--verify-persist", action="store_true")
    args = ap.parse_args()
    run = Run("part00", smoke=args.smoke)
    marker = run.ws / "kile_persist_check.txt"

    if args.verify_persist:
        ok = marker.exists()
        run.metrics["persist_marker_found"] = ok
        run.metrics["persist_marker_content"] = marker.read_text().strip() if ok else None
        run.log(f"marker {'FOUND' if ok else 'MISSING'}: {marker}")
        prev = run.out / "metrics.json"
        if prev.exists():                    # keep the first boot's numbers, add the persistence result
            import json
            old = json.loads(prev.read_text())
            old.update({k: v for k, v in run.metrics.items() if k.startswith("persist")})
            run.metrics = old
        run.finish()
        return

    device = pick_device(args.smoke)
    n = 512 if args.smoke else 8192
    iters = 3 if args.smoke else 50
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    run.metrics["matmul_size"] = n
    run.metrics["matmul_tflops_fp32"] = round(matmul_tflops(n, torch.float32, device, iters), 1)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        run.metrics["matmul_tflops_tf32"] = round(matmul_tflops(n, torch.float32, device, iters), 1)
        run.metrics["matmul_tflops_bf16"] = round(matmul_tflops(n, torch.bfloat16, device, iters), 1)
        peak = peak_tflops(device)
        run.metrics["bf16_peak_tflops_datasheet"] = peak
        if peak:
            run.metrics["bf16_pct_of_peak"] = round(100 * run.metrics["matmul_tflops_bf16"] / peak, 1)
        run.metrics["gpu_name"] = torch.cuda.get_device_name(0)
    else:
        run.metrics.update({"matmul_tflops_tf32": None, "matmul_tflops_bf16": None,
                            "bf16_peak_tflops_datasheet": None, "bf16_pct_of_peak": None,
                            "gpu_name": "cpu (smoke)"})
    for k, v in run.metrics.items():
        if k.startswith("matmul") or k.startswith("bf16"):
            run.log(f"{k}: {v}")
    marker.write_text(f"written {time.strftime('%Y-%m-%d %H:%M:%S')} on first boot\n")
    run.metrics["persist_marker_written"] = str(marker)
    run.log(f"wrote {marker}. Stop the pod, start it again, then run with --verify-persist.")
    run.finish()


if __name__ == "__main__":
    main()
