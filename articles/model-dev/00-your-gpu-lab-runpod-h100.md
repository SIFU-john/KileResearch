# Your GPU Lab: An H100 on RunPod in 10 Minutes

*Kile Research · Build a Model: From Pretraining to RL · Part 0 · ~7 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

---

Over the next 12 parts we'll build a language model from scratch, pretrain it, then teach an existing model to follow instructions and solve maths problems with reinforcement learning. A laptop can't do that in a reasonable time. A single rented GPU can.

The catch: rented GPUs bill by the hour, whether you're using them or not. The most expensive mistake in this whole series isn't a bad learning rate. It's a GPU you forgot to turn off.

So before any machine learning, we set up a lab you can trust: a GPU you can start, measure, stop and resume without losing work or money.

## Why it matters

Every number in this series comes with its hardware, because speed depends on it. A result like "training took 40 minutes" means nothing until you know which GPU produced it. Knowing your setup also lets you price an experiment before you run it.

## The concept: what you're actually renting

**RunPod** rents GPUs by the hour. A running GPU machine is called a **pod**. It has two kinds of storage, and mixing them up is how people lose a day's work:

| Storage | Where | Survives a pod restart? | Use it for |
|---|---|---|---|
| **Container disk** | `/` (everything except `/workspace`) | No, it is wiped | Installed packages, scratch files |
| **Network volume** | `/workspace` | Yes. It outlives the pod and attaches to new ones | Data, tokenizers, checkpoints, the repo |

The rule for this series: **anything you'd be sad to lose lives in `/workspace`.** All our scripts write there by default.

We'll also measure one number that matters for every later part: **TFLOPS**, trillions of floating-point operations per second. A matrix multiply of two *n × n* matrices costs about 2*n*³ operations, so timing one tells us how fast the GPU really computes.

## Hands-on

### What you need

- A RunPod account with credit
- An SSH key added in RunPod → Settings → SSH Public Keys (optional; the web terminal also works)
- About 15 minutes of H100 time

### Step 1: Create a network volume

In RunPod → Storage, create a **network volume** of 200 GB in a data center that has H100s. You attach this one volume to every pod in the series.

✅ **You should see** the volume listed with its data center and size.

### Step 2: Launch the pod

Deploy a pod: **1× H100 80GB**, the official **PyTorch** template, with your network volume attached at `/workspace`. Then open a terminal on the pod (web terminal or SSH).

```bash
nvidia-smi
```

✅ **You should see** one H100 with about 80 GB of memory. Note whether it says **SXM** or **PCIe**: they are different products with different speeds.

### Step 3: Get the code and set up

```bash
cd /workspace
git clone https://github.com/SIFU-john/KileResearch.git
cd KileResearch/labs/model-dev
bash setup_pod.sh
```

✅ **You should see** your torch and CUDA versions, `gpu ok: True`, and the free space on `/workspace`.

### Step 4: Measure the GPU

```bash
bash part00/run.sh
```

The script ([`gpu_check.py`](../../labs/model-dev/part00/gpu_check.py)) times an 8192 × 8192 matrix multiply in three number formats, then writes a small marker file to `/workspace`.

✅ **You should see** three TFLOPS numbers, with bf16 by far the largest, and the line `wrote /workspace/kile_persist_check.txt`.

### Step 5: Prove your files survive

Terminate the pod. Deploy a new H100 pod with the **same network volume**, then run:

```bash
cd /workspace/KileResearch/labs/model-dev && bash setup_pod.sh
bash part00/run.sh --verify-persist
```

✅ **You should see** `marker FOUND`. Your repo and marker survived because they live on the volume. The packages had to be reinstalled because they lived on the container disk.

{{CHECK: confirm against RunPod's docs and our pod whether a pod with a network volume can be *stopped* or only *terminated*, and word Step 5 to match.}}

### Step 6: Turn it off

When you finish for the day, **terminate** the pod from the RunPod console. The volume keeps your files, and it bills a small storage fee per GB per month instead of the GPU's hourly rate.

✅ **You should see** no running pods in the console.

## Expected results

Our pod: **{{RESULT: part00.gpu_name}}**, torch {{RESULT: part00.env.torch}}, CUDA {{RESULT: part00.env.cuda}}.

| Format | Measured TFLOPS (8192³ matmul) |
|---|---|
| fp32 | {{RESULT: part00.matmul_tflops_fp32}} |
| TF32 | {{RESULT: part00.matmul_tflops_tf32}} |
| bf16 | {{RESULT: part00.matmul_tflops_bf16}} |

NVIDIA's datasheet lists {{RESULT: part00.bf16_peak_tflops_datasheet}} dense bf16 TFLOPS for this GPU. We measured {{RESULT: part00.bf16_pct_of_peak}}% of that on one large matmul. Persistence check: marker found = {{RESULT: part00.persist_marker_found}}.

**What it means.** {{CHECK: expected that bf16 is roughly an order of magnitude faster than plain fp32 and reaches well under 100% of the datasheet peak. Rewrite if the run says otherwise.}} The gap between formats is why Part 5 trains in bf16. The gap between measured and datasheet numbers is why we'll report **MFU** (model FLOPs utilization, the share of peak speed a real training run achieves) instead of trusting the brochure.

**Time and cost:** {{RESULT: part00.wall_clock_seconds}} s of script time. {{CHECK: add the total pod time for this part and its cost at our pod's hourly rate.}}

## Troubleshooting

- **`gpu ok: False`**: the pod was deployed without a GPU or with a CPU template. Redeploy with the PyTorch template and 1× H100.
- **`marker MISSING`**: the new pod isn't using the same network volume, or the first run wrote to a path outside `/workspace`. Check the volume name on the pod's page.
- **No H100s available**: try another data center. Your network volume is tied to its data center, so create the volume where H100s are usually available.
- **Bill higher than expected**: a pod left running. Set a reminder, or use RunPod's auto-terminate options if your plan has them.

## Key takeaways

- A pod is temporary, and a network volume is permanent: keep data, checkpoints and the repo in `/workspace`.
- Always record the GPU variant (SXM or PCIe) and the torch/CUDA versions next to your numbers.
- bf16 matrix math is far faster than fp32 on an H100. We use that from Part 5 onwards.
- Terminate pods when you're done, because idle GPUs still bill.

## What's next

In **Part 1** we'll put a base model and its chat-tuned version side by side and map the whole journey from pretraining to RL, the route this series follows.

*Post your measured bf16 TFLOPS and GPU variant in the comments. We'd love to see how much pods vary.*

## References

- RunPod docs: [Pods](https://docs.runpod.io/pods/overview) and [Network volumes](https://docs.runpod.io/storage/network-volumes)
- NVIDIA, [H100 Tensor Core GPU datasheet](https://www.nvidia.com/en-us/data-center/h100/)
- PyTorch docs: [TF32 on Ampere and later devices](https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)
