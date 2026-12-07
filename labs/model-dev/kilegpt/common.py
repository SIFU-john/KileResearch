"""Shared plumbing for every lab: paths, logging, env.json and metrics.json.

Every part's entry script does:

    run = Run("part06", smoke=args.smoke)
    run.log("hello")                      # printed and appended to run.log
    run.metrics["final_val_loss"] = 3.21  # ends up in metrics.json
    run.finish()                          # writes metrics.json + wall-clock time

Paths
-----
- Workspace (big files: data, tokenizer, checkpoints): $KILE_WS, default /workspace.
  On RunPod that is the network volume, so it survives pod restarts.
- Results (small files you send back): $KILE_RESULTS, default <repo>/results/model-dev.
- With --smoke both move under <repo>/.smoke/ so a CPU test never touches real results.
"""
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def workspace(smoke=False):
    if smoke:
        return Path(os.environ.get("KILE_SMOKE_WS", REPO / ".smoke" / "workspace"))
    return Path(os.environ.get("KILE_WS", "/workspace"))


def results_root(smoke=False):
    if smoke:
        return Path(os.environ.get("KILE_SMOKE_RESULTS", REPO / ".smoke" / "results"))
    return Path(os.environ.get("KILE_RESULTS", REPO / "results" / "model-dev"))


def pick_device(smoke=False):
    import torch
    if smoke:
        return "cpu"
    if torch.cuda.is_available():
        # TF32 tensor cores for any fp32 matmuls (Part 0 shows why). Parts 0 and 5 set this explicitly.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return "cuda"
    print("WARNING: no CUDA GPU found, falling back to CPU (this will be very slow).")
    return "cpu"


def seed_everything(seed=1337):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    import torch
    torch.manual_seed(seed)


def env_info():
    """GPU, driver and library versions, so every number has its hardware attached."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname_is_runpod": bool(os.environ.get("RUNPOD_POD_ID")),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        info["gpu_name"] = None
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu_name"] = p.name
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_memory_gb"] = round(p.total_memory / 1e9, 1)
    except ImportError:
        pass
    for lib in ("transformers", "tokenizers", "datasets", "vllm", "numpy"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:
            pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            info["nvidia_smi"] = out.stdout.strip()
    except Exception:
        pass
    return info


class Run:
    """One experiment run: owns the results folder, the log and the metrics."""

    def __init__(self, part, smoke=False, config=None):
        self.part = part
        self.smoke = smoke
        self.ws = workspace(smoke)
        self.ws.mkdir(parents=True, exist_ok=True)
        self.out = results_root(smoke) / part
        self.out.mkdir(parents=True, exist_ok=True)
        self.metrics = {"part": part, "smoke": smoke}
        if config:
            self.metrics["config"] = config
        self.t0 = time.time()
        self._log = open(self.out / "run.log", "a")
        self.log(f"=== {part} started {time.strftime('%Y-%m-%d %H:%M:%S')} "
                 f"(smoke={smoke}) ===")
        self.log(f"workspace: {self.ws}")
        self.log(f"results:   {self.out}")
        env = env_info()
        (self.out / "env.json").write_text(json.dumps(env, indent=2))
        self.metrics["env"] = env
        self.log(f"env: {json.dumps(env)}")

    def log(self, msg):
        line = f"[{time.time() - self.t0:8.1f}s] {msg}"
        print(line, flush=True)
        self._log.write(line + "\n")
        self._log.flush()

    def save(self):
        """Write metrics.json now (call it during long runs so a crash keeps partial results)."""
        self.metrics["wall_clock_seconds"] = round(time.time() - self.t0, 1)
        (self.out / "metrics.json").write_text(json.dumps(self.metrics, indent=2, default=float))

    def finish(self):
        self.save()
        secs = self.metrics["wall_clock_seconds"]
        self.log(f"=== {self.part} finished in {secs / 60:.1f} min "
                 f"({secs / 3600:.2f} GPU-hours; multiply by your pod's $/hr for cost) ===")
        self._log.close()


def read_metrics(part, smoke=False):
    p = results_root(smoke) / part / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def add_common_args(parser):
    parser.add_argument("--smoke", action="store_true",
                        help="tiny CPU-only version to check the code runs (~1-2 min)")
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def autocast_for(device):
    """bf16 autocast on GPU, a no-op context on CPU (smoke tests run in fp32)."""
    import contextlib
    import torch
    if device == "cuda":
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext


def env_int(name, default):
    v = os.environ.get(name)
    return int(float(v)) if v else default
