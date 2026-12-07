# Your GPU Lab: An H100 on RunPod in 10 Minutes

*Kile Research · Build a Model: From Pretraining to RL · Part 0 · ~7 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part00/`](../../results/model-dev/part00/).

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

Stop the pod from the RunPod console, then start it again. Or go further: terminate it and deploy a new H100 pod with the **same network volume**. RunPod's docs say `/workspace` on a network volume is preserved either way. Then run:

```bash
cd /workspace/KileResearch/labs/model-dev && bash setup_pod.sh
bash part00/run.sh --verify-persist
```

✅ **You should see** `marker FOUND`. Your repo and marker survived because they live on the volume. The packages had to be reinstalled because they lived on the container disk, which is wiped whenever a pod stops.

### Step 6: Turn it off

When you finish for the day, **stop** the pod (to come back to the same pod) or **terminate** it (if you're done with it). Either way the GPU is released and its hourly billing ends, and the network volume keeps your files. Storage is still billed while no pod is running, at $0.07 per GB per month for standard network storage according to RunPod's docs. That's $14 a month for our 200 GB volume.

✅ **You should see** no running pods in the console.

## Expected results

Our pod: **NVIDIA H100 80GB HBM3**, torch 2.8.0+cu128, CUDA 12.8.

| Format | Measured TFLOPS (8192³ matmul) |
|---|---|
| fp32 | 52 |
| TF32 | 378 |
| bf16 | 759.6 |

NVIDIA's datasheet lists 989 dense bf16 TFLOPS for this GPU. We measured 76.8% of that on one large matmul. **Persistence check:** the marker we wrote at 15:47 was still there at 20:33 that evening (`marker FOUND`), after almost five hours of runs, along with the repo and every part's results on `/workspace`.

**What it means.** bf16 ran about **15× faster than plain fp32** (759.6 against 52.0 TFLOPS), and TF32, which is the same fp32 code with one switch flipped, was already about 7× faster. Even a perfectly shaped matmul reached 76.8% of the datasheet peak, not 100%. The gap between formats is why Part 5 trains in bf16. The gap between measured and datasheet numbers is why we'll report **MFU** (model FLOPs utilization, the share of peak speed a real training run achieves) instead of trusting the brochure.

**Time and cost:** the script itself took 3 s on the H100, under $0.01 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this).

## Troubleshooting

- **`gpu ok: False`**: the pod was deployed without a GPU or with a CPU template. Redeploy with the PyTorch template and 1× H100.
- **`marker MISSING`**: the new pod isn't using the same network volume, or the first run wrote to a path outside `/workspace`. Check the volume name on the pod's page.
- **No H100s available**: try another data center. Your network volume is tied to its data center, so create the volume where H100s are usually available.
- **Bill higher than expected**: a pod left running. Set a reminder, or use RunPod's auto-terminate options if your plan has them.

## Key takeaways

- A pod is temporary, and a network volume is permanent: keep data, checkpoints and the repo in `/workspace`.
- Always record the GPU variant (SXM or PCIe) and the torch/CUDA versions next to your numbers.
- bf16 matrix math is far faster than fp32 on an H100. We use that from Part 5 onwards.
- Stop or terminate pods when you're done, because an idle GPU still bills by the hour.

## What's next

In **Part 1** we'll put a base model and its chat-tuned version side by side and map the whole journey from pretraining to RL, the route this series follows.

*Post your measured bf16 TFLOPS and GPU variant in the comments. We'd love to see how much pods vary.*

## References

- RunPod docs: [Pods](https://docs.runpod.io/pods/overview) and [Network volumes](https://docs.runpod.io/storage/network-volumes)
- NVIDIA, [H100 Tensor Core GPU datasheet](https://www.nvidia.com/en-us/data-center/h100/)
- PyTorch docs: [TF32 on Ampere and later devices](https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)
