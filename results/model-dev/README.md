# Results: Build a Model, From Pretraining to RL

One folder per part (`part00/` … `part12/`, plus `timing/`), written by `labs/model-dev/partNN/run.sh` on the H100:

- `env.json`: GPU, driver, torch/CUDA and library versions
- `run.log`: the full timestamped log
- `metrics.json`: every number the article quotes, plus `wall_clock_seconds`
- `*.png`: plots embedded in the article

These are the outputs of our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, 7 December 2026. `part07/metrics.json` was partly overwritten by a later `--skip-scaling` run; its `iso_*` values were recovered from that part's `run.log` (see `iso_recovered_from_run_log`). The code now keeps earlier scaling results when `--skip-scaling` is used.
