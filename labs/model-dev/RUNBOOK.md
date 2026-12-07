# RUNBOOK: Build a Model, From Pretraining to RL

How to run every experiment in the series on **1× H100 80GB on RunPod** and send the results back so the articles can be filled in.

> **Status:** every part has run end to end on 1× H100 80GB HBM3 (SXM), torch 2.8.0 + CUDA 12.8 (7 December 2026); results are in [`results/model-dev/`](../../results/model-dev/). The times in the table are our original estimates. Measured times are in each part's `metrics.json` (`wall_clock_seconds`) and in the articles.

## 0. One-time setup

1. Create a **network volume** (200 GB) in a data center with H100s.
2. Deploy **1× H100 80GB**, using the **PyTorch** template, with the volume mounted at `/workspace`.
3. On the pod:

   ```bash
   cd /workspace
   git clone https://github.com/SIFU-john/KileResearch.git
   cd KileResearch/labs/model-dev
   bash setup_pod.sh
   export HF_HOME=/workspace/hf
   ```

4. Use `tmux` for anything longer than a few minutes (`tmux new -s kile`, detach with Ctrl-b d, re-attach with `tmux attach -t kile`).

Optional: check any part in about 2 minutes before a long run with `bash partNN/run.sh --smoke`. Smoke outputs go to `.smoke/` and never touch real results.

## 1. Run order

Parts **must run in this order**. They pass data, the tokenizer and checkpoints to each other through `/workspace`.

| Step | Command | Est. time | Reads from `/workspace` | Writes to `/workspace` |
|---|---|---|---|---|
| Part 0 | `bash part00/run.sh` | 2 min | — | `kile_persist_check.txt` |
| Part 0b | Terminate the pod, deploy a new one with the same volume, run `setup_pod.sh`, then `bash part00/run.sh --verify-persist` | 10 min | `kile_persist_check.txt` | — |
| **Timing** | `bash timing/run.sh` | 5–10 min | — | **`kile_config.env`** (sets `PRETRAIN_TOKENS`, `GRPO_STEPS`) |
| Part 1 | `bash part01/run.sh` | 5 min | — | `hf/` (model cache) |
| Part 2 | `bash part02/run.sh` | 30–90 min (network) | — | `data/text/` (~5 GB) |
| Part 3 | `bash part03/run.sh` | 20–40 min (CPU) | `data/text/` | `tokenizer/kile32k.json`, `data/tokens/` (~2 GB) |
| Part 4 | `bash part04/run.sh` | 2 min | `tokenizer/`, `data/tokens/` | — |
| Part 5 | `bash part05/run.sh` | 10 min | — | — |
| Part 6 | `bash part06/run.sh` | ~60 min (set by timing) | `tokenizer/`, `data/tokens/` | `checkpoints/kilegpt-124m/` |
| Part 7 | `bash part07/run.sh` | 40–60 min | `checkpoints/kilegpt-124m/final.pt`, `data/tokens/` | `checkpoints/part07/` |
| Part 8 | `bash part08/run.sh` | 40–60 min | `checkpoints/kilegpt-124m/final.pt` | `models/qwen-sft/`, `checkpoints/kilegpt-sft.pt` |
| Part 9 | `bash part09/run.sh` | 15–25 min | `models/qwen-sft/` | — |
| Part 10 | `bash part10/run.sh` | 30–45 min | `models/qwen-sft/` | `models/qwen-dpo/` |
| Part 11 | `bash part11/run.sh` | ~75 min (set by timing) | `models/qwen-sft/`, `checkpoints/kilegpt-sft.pt` | `models/qwen-grpo/` |
| Part 12 | `bash part12/run.sh` | 60–90 min | `models/qwen-sft/`, results of Parts 9–11 | `models/qwen-grpo-hacked/` |

Run every command from `/workspace/KileResearch/labs/model-dev`. `bash run_all.sh` runs everything except Part 0b in one go, but running part by part makes failures easier to handle.

### About the timing run

`timing/run.sh` measures three speeds and writes `/workspace/kile_config.env`. Every later `run.sh` reads that file automatically:

- **`PRETRAIN_TOKENS`**: how many tokens Part 6 trains on (about 1 hour of pretraining, clamped to 0.3B–1.5B). Part 2 also uses it to decide how much text to download, so **run the timing run before Part 2**.
- **`GRPO_STEPS`**: how many GRPO steps fit in about 75 minutes (clamped to 50–300).

To change the budgets, set `PRETRAIN_MINUTES` or `GRPO_MINUTES` before running it, e.g. `PRETRAIN_MINUTES=90 bash timing/run.sh`. You can also edit `kile_config.env` by hand. If the timing run prints `GRPO steps are slow`, follow its suggestion for Part 11.

## 2. What each part writes (to send back)

Every part writes to `results/model-dev/partNN/` in the repo:

- `env.json`: GPU, driver, torch/CUDA and library versions
- `run.log`: everything printed, with timestamps
- `metrics.json`: all numbers the article quotes, plus `wall_clock_seconds`
- `*.png`: the plots the article embeds

These are small files. Checkpoints, data and models stay on `/workspace` and **never go into git**.

## 3. Sending results back

After each part, or all at once:

```bash
cd /workspace/KileResearch
git checkout -b results/model-dev-h100
git add results/model-dev/
git commit -m "model-dev results: parts NN-MM on H100"
git push -u origin results/model-dev-h100
```

Then comment on the task (KILA-46) with the branch name. Attaching the `results/model-dev/partNN/` folders to the task works too.

Please also tell us the pod's **hourly price** and whether it was **SXM or PCIe**, so the articles can state the cost.

## 4. If something fails

- Send that part's `run.log` (it's in `results/model-dev/partNN/`). We fix the code in a follow-up PR, and you re-run **only that part and the parts after it**.
- **Part 6 is resumable**: if it stops, run the same command again and it continues from the last checkpoint (every 500 steps). Use `--fresh` only to start over.
- Out of memory: every training part takes a smaller micro-batch (see each article's Troubleshooting section).

## 5. Optional knobs

| Part | Flag | Effect |
|---|---|---|
| 5 | `--micro-batch 8` | If the fp32 baseline runs out of memory |
| 6 | `--micro-batch 16`, `--lr 6e-4` | Out of memory / loss spikes |
| 7 | `--skip-scaling`, `--iso-tokens-124m 100000000` | Skip or shrink the scaling experiment |
| 8 | `--skip-nomask`, `--skip-kilegpt` | Run only the main Qwen SFT |
| 11 | `--group-size 4`, `--max-new-tokens 256`, `--kilegpt-steps 0` | Faster GRPO steps, skip the KileGPT box |
| 12 | `--kl-coefs 0.0`, `HACK_STEPS=200` | Only the no-KL run, or more steps |

## 6. CPU smoke test (what we ran before handing over)

```bash
cd labs/model-dev
PYTHON=python3 bash smoke_all.sh
```

It runs every part with tiny models and data on the CPU, runs `tests/test_units.py`, then checks that every `{{RESULT: …}}` placeholder in the articles maps to a key in `metrics.json`. It proves the code runs end to end. It says nothing about speed, memory or results on an H100.

## 7. Publish KileGPT to Hugging Face (optional)

`export/to_hf.py` converts a KileGPT checkpoint to a standard `GPT2LMHeadModel`, which has the same architecture with zero biases. It checks that the logits match exactly, saves the model, tokenizer, chat template and a model card, and can push to the Hub. Run it on the pod after Parts 6 and 8:

```bash
cd /workspace/KileResearch/labs/model-dev
huggingface-cli login                      # or: export HF_TOKEN=hf_...   (a token with write access)
python export/to_hf.py --out /workspace/hf-export/kilegpt-124m     --push <you>/kilegpt-124m
python export/to_hf.py --out /workspace/hf-export/kilegpt-124m-sft --push <you>/kilegpt-124m-sft --sft
```

Repos are created **private**. Add `--public` to publish them openly. Without `--push` the files are only saved locally.
