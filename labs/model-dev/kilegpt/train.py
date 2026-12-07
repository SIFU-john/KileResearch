"""Parts 5-7: the pretraining loop, plus the speed knobs and the throughput benchmark.

One optimizer step = `grad_accum` micro-batches of (micro_batch x seq_len) tokens.
Learning rate: linear warmup, then cosine decay to 10% of the peak.
"""
import contextlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from . import model as M
from .data import TokenLoader

# Dense bf16 tensor-core peaks from NVIDIA's H100 datasheet (without sparsity).
PEAK_BF16_TFLOPS = {"H100 SXM": 989.0, "H100 PCIe": 756.0, "H100 NVL": 835.0, "A100": 312.0}


def peak_tflops(device):
    if device != "cuda":
        return None
    name = torch.cuda.get_device_name(0)
    if "H100" in name:
        if "PCIe" in name:
            return PEAK_BF16_TFLOPS["H100 PCIe"]
        if "NVL" in name:
            return PEAK_BF16_TFLOPS["H100 NVL"]
        return PEAK_BF16_TFLOPS["H100 SXM"]
    if "A100" in name:
        return PEAK_BF16_TFLOPS["A100"]
    return None


@dataclass
class SpeedFlags:
    tf32: bool = True          # let fp32 matmuls use TF32 tensor cores
    bf16: bool = True          # autocast activations to bfloat16
    attn: str = "sdpa"         # "sdpa" = fused flash attention, "manual" = textbook attention
    compile: bool = True       # torch.compile: fuse small ops into bigger GPU kernels
    fused_adamw: bool = True   # one kernel for the whole optimizer update


@dataclass
class TrainConfig:
    preset: str = "kile-124m"
    seq_len: int = 1024
    micro_batch: int = 32
    total_batch_tokens: int = 524_288          # ~0.5M tokens per optimizer step (GPT-3 small)
    total_tokens: int = 1_000_000_000          # set from the timing run
    max_lr: float = 1.5e-3
    min_lr_frac: float = 0.1
    warmup_steps: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 40
    ckpt_every: int = 500
    sample_every: int = 500
    speed: SpeedFlags = field(default_factory=SpeedFlags)

    @property
    def grad_accum(self):
        per_micro = self.micro_batch * self.seq_len
        assert self.total_batch_tokens % per_micro == 0, "total_batch_tokens must divide evenly"
        return self.total_batch_tokens // per_micro

    @property
    def max_steps(self):
        return max(1, self.total_tokens // self.total_batch_tokens)


def lr_at(step, cfg):
    max_steps = cfg.max_steps
    if step < cfg.warmup_steps:
        return cfg.max_lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, max_steps - cfg.warmup_steps))
    min_lr = cfg.max_lr * cfg.min_lr_frac
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg.max_lr - min_lr)


def setup_speed(flags, device):
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = flags.tf32
        torch.backends.cudnn.allow_tf32 = flags.tf32
    if flags.bf16 and device == "cuda":
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext


def make_model(cfg, vocab_size, device):
    # block_size >= 256 so even the --smoke model can hold a GSM8K prompt in Parts 8-11
    model = M.build(cfg.preset, vocab_size=vocab_size, block_size=max(cfg.seq_len, 256),
                    attn=cfg.speed.attn).to(device)
    return model


def make_optimizer(model, cfg, device):
    raw = getattr(model, "_orig_mod", model)
    return raw.configure_optimizer(cfg.max_lr, cfg.weight_decay,
                                   fused=cfg.speed.fused_adamw and device == "cuda")


@torch.no_grad()
def eval_loss(model, loader, n_batches, autocast):
    model.eval()
    losses = []
    for x, y in loader.sequential_batches(n_batches):
        with autocast():
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def sample_text(model, tok, device, prompts, max_new=48, temperature=0.8):
    raw = getattr(model, "_orig_mod", model)
    raw.eval()
    outs = []
    for p in prompts:
        ids = torch.tensor([tok.encode(p).ids], device=device)
        gen = raw.generate(ids, max_new, temperature=temperature, top_k=50)
        outs.append(tok.decode(gen[0].tolist()))
    raw.train()
    return outs


SAMPLE_PROMPTS = ["The water cycle is", "In 1905, Albert Einstein", "The best way to learn programming is"]


def pretrain(run, cfg, data_dir, tok, ckpt_dir, device, resume=True, history_key="history"):
    """Train from scratch (or resume) and log everything into run.metrics."""
    torch.manual_seed(1337)
    vocab = tok.get_vocab_size()
    autocast = setup_speed(cfg.speed, device)
    train_loader = TokenLoader(data_dir, "train", cfg.micro_batch, cfg.seq_len, device, seed=1337)
    val_loader = TokenLoader(data_dir, "val", cfg.micro_batch, cfg.seq_len, device)
    model = make_model(cfg, vocab, device)
    opt = make_optimizer(model, cfg, device)
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest = ckpt_dir / "latest.pt"
    step = 0
    history = run.metrics.setdefault(history_key, [])
    if resume and latest.exists():
        _, ck = M.load_checkpoint(latest, device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        train_loader.rng = __import__("numpy").random.default_rng(1337 + step)   # new data order after resume
        run.log(f"resumed from {latest} at step {step}")
        run.metrics["resumed_from_step"] = step
    n_params = model.num_params()
    fpt = model.flops_per_token(cfg.seq_len)
    peak = peak_tflops(device)
    run.log(f"model {cfg.preset}: {n_params / 1e6:.1f}M params, vocab {vocab}, "
            f"{cfg.max_steps} steps x {cfg.total_batch_tokens:,} tokens, grad_accum {cfg.grad_accum}")
    if cfg.speed.compile and device == "cuda":
        model = torch.compile(model)
    run.metrics.update({"n_params": n_params, "max_steps": cfg.max_steps,
                        "train_tokens_available": train_loader.total_tokens,
                        "val_tokens": val_loader.total_tokens})

    model.train()
    t_last = time.time()
    while step < cfg.max_steps:
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for _ in range(cfg.grad_accum):
            x, y = train_loader.next_batch()
            with autocast():
                _, loss = model(x, y)
            (loss / cfg.grad_accum).backward()
            loss_acc += loss.item() / cfg.grad_accum
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t_last
        t_last = time.time()
        step += 1
        tps = cfg.total_batch_tokens / dt
        mfu = (fpt * tps / 1e12 / peak) if peak else None
        rec = {"step": step, "tokens": step * cfg.total_batch_tokens, "loss": round(loss_acc, 4),
               "lr": lr, "grad_norm": round(norm, 3), "tok_per_sec": round(tps), "mfu": mfu and round(mfu, 4)}
        if step % 10 == 0 or step == 1:
            run.log(f"step {step:5d}/{cfg.max_steps} loss {loss_acc:.4f} lr {lr:.2e} "
                    f"norm {norm:.2f} {tps / 1e3:.0f}k tok/s" + (f" MFU {mfu:.1%}" if mfu else ""))
        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            rec["val_loss"] = round(eval_loss(model, val_loader, cfg.eval_batches, autocast), 4)
            run.log(f"  val loss {rec['val_loss']:.4f}")
        if step % cfg.sample_every == 0 or step == cfg.max_steps:
            rec["samples"] = sample_text(model, tok, device, SAMPLE_PROMPTS[:1])
            run.log(f"  sample: {rec['samples'][0]!r}")
        history.append(rec)
        if step % cfg.ckpt_every == 0 or step == cfg.max_steps:
            M.save_checkpoint(latest, model, opt, step)
            run.save()
    if not any("val_loss" in r for r in history):          # e.g. resumed a run that had already finished
        history.append({"step": step, "tokens": step * cfg.total_batch_tokens, "loss": float("nan"),
                        "lr": 0.0, "grad_norm": 0.0, "tok_per_sec": 0, "mfu": None,
                        "val_loss": round(eval_loss(model, val_loader, cfg.eval_batches, autocast), 4)})
    final_val = next(r["val_loss"] for r in reversed(history) if "val_loss" in r)
    timed = [r["tok_per_sec"] for r in history[5:]] or [history[-1]["tok_per_sec"]]
    mfus = [r["mfu"] for r in history[5:] if r["mfu"]]
    run.metrics.update({
        "final_step": step,
        "final_train_loss": history[-1]["loss"],
        "final_val_loss": final_val,
        "final_val_ppl": round(math.exp(final_val), 2),
        "median_tok_per_sec": sorted(timed)[len(timed) // 2],
        "median_mfu": sorted(mfus)[len(mfus) // 2] if mfus else None,
        "train_flops": fpt * step * cfg.total_batch_tokens,
    })
    M.save_checkpoint(ckpt_dir / "final.pt", model, None, step)
    return model


# ---------------------------------------------------------------- Part 5 benchmark

def bench_throughput(preset, flags, vocab, device, micro_batch=16, seq_len=1024,
                     warmup=10, steps=20, log=print):
    """Train steps on random tokens and time them. Data does not change the speed."""
    torch.manual_seed(0)
    torch._dynamo.reset() if hasattr(torch, "_dynamo") else None
    cfg = TrainConfig(preset=preset, seq_len=seq_len, micro_batch=micro_batch,
                      total_batch_tokens=micro_batch * seq_len, speed=flags)
    autocast = setup_speed(flags, device)
    model = make_model(cfg, vocab, device)
    fpt = model.flops_per_token(seq_len)
    opt = make_optimizer(model, cfg, device)
    if flags.compile and device == "cuda":
        model = torch.compile(model)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x = torch.randint(0, vocab, (micro_batch, seq_len), device=device)
    y = torch.randint(0, vocab, (micro_batch, seq_len), device=device)
    times = []
    for i in range(warmup + steps):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        with autocast():
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.time() - t)
    dt = sorted(times)[len(times) // 2]
    tps = micro_batch * seq_len / dt
    peak = peak_tflops(device)
    out = {"tok_per_sec": round(tps), "ms_per_step": round(dt * 1000, 1),
           "mfu": round(fpt * tps / 1e12 / peak, 4) if peak else None,
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if device == "cuda" else None}
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return out
