"""Timing run (not published). Measures three speeds and writes the budget for later parts.

1. KileGPT-124M pretraining throughput (tokens/sec, MFU)   -> PRETRAIN_TOKENS for Parts 2 and 6
2. Qwen2.5-0.5B fine-tuning throughput (tokens/sec)          -> sanity check for Parts 8-12
3. Qwen2.5-0.5B sampling speed for one GRPO step (16 prompts x 8 samples x 400 tokens)             -> GRPO_STEPS for Part 11

Writes <workspace>/kile_config.env. Every later run.sh sources it automatically.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt.common import Run, add_common_args, autocast_for, env_int, pick_device  # noqa: E402
from kilegpt.policy import BASE_ID, HFPolicy, make_smoke_qwen  # noqa: E402
from kilegpt.reward import splits  # noqa: E402
from kilegpt.train import SpeedFlags, bench_throughput  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--pretrain-hours", type=float, default=float(env_int("PRETRAIN_MINUTES", 60)) / 60)
    ap.add_argument("--grpo-hours", type=float, default=float(env_int("GRPO_MINUTES", 75)) / 60)
    args = ap.parse_args()
    run = Run("timing", smoke=args.smoke)
    device = pick_device(args.smoke)
    ac = autocast_for(device)

    # 1. pretraining throughput
    preset, mb, T = ("smoke", 4, 64) if args.smoke else ("kile-124m", 32, 1024)
    flags = SpeedFlags(compile=device == "cuda")
    res = bench_throughput(preset, flags, 32768, device, micro_batch=mb, seq_len=T,
                           warmup=2 if args.smoke else 10, steps=2 if args.smoke else 20, log=run.log)
    run.metrics["pretrain"] = res
    run.log(f"pretrain {preset}: {res}")

    # 2. fine-tuning throughput (forward + backward on random tokens)
    model_id = make_smoke_qwen(run.ws / "hf-smoke-qwen") if args.smoke else BASE_ID
    pol = HFPolicy(model_id, device)
    B, L = (2, 32) if args.smoke else (8, 512)
    x = torch.randint(0, 1000, (B, L), device=device)
    opt = torch.optim.AdamW(pol.model.parameters(), lr=1e-6)
    times = []
    for i in range(3 if args.smoke else 8):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        with ac():
            loss = pol.model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= 2:
            times.append(time.time() - t)
    run.metrics["finetune_tok_per_sec"] = round(B * L / (sum(times) / len(times)))
    del opt
    if device == "cuda":
        torch.cuda.empty_cache()

    # 3. one GRPO step's worth of sampling: 16 questions x 8 answers x up to 400 tokens
    probs = splits(args.smoke)["rl"][: (2 if args.smoke else 16)]
    G, new = (2, 8) if args.smoke else (8, 400)
    prompts = [pol.prompt_ids(p["question"]) for p in probs]
    t = time.time()
    comps = pol.generate(prompts, n=G, temperature=1.0, max_new_tokens=new, batch_size=128)
    gen_s = time.time() - t
    gen_tokens = sum(len(c) for c in comps)
    run.metrics["grpo_gen_seconds_per_step"] = round(gen_s, 1)
    run.metrics["grpo_gen_tokens_per_step"] = gen_tokens
    # training on those samples: policy fwd+bwd plus a reference forward (~4/3 of fwd+bwd)
    train_s = gen_tokens * (4 / 3) / run.metrics["finetune_tok_per_sec"]
    step_s = gen_s + train_s
    run.metrics["grpo_est_seconds_per_step"] = round(step_s, 1)

    # budgets
    tps = res["tok_per_sec"]
    pretrain_tokens = int(tps * 3600 * args.pretrain_hours * 0.9)        # 10% for evals/checkpoints
    pretrain_tokens = max(300_000_000, min(1_500_000_000, pretrain_tokens))
    pretrain_tokens = (pretrain_tokens // 524_288) * 524_288
    grpo_steps = int(max(50, min(300, args.grpo_hours * 3600 / step_s)))
    run.metrics["recommended"] = {"PRETRAIN_TOKENS": pretrain_tokens, "GRPO_STEPS": grpo_steps}
    if args.smoke:
        run.metrics["recommended"] = {"PRETRAIN_TOKENS": 20 * 512, "GRPO_STEPS": 2}
    env = "\n".join(f"export {k}={v}" for k, v in run.metrics["recommended"].items())
    (run.ws / "kile_config.env").write_text(env + "\n")
    run.log(f"pretraining: {tps:,.0f} tok/s -> PRETRAIN_TOKENS={pretrain_tokens:,} "
            f"(~{pretrain_tokens / tps / 3600:.2f} h)")
    run.log(f"GRPO: ~{step_s:.0f}s/step ({gen_s:.0f}s sampling) -> GRPO_STEPS={grpo_steps} "
            f"(~{grpo_steps * step_s / 3600:.2f} h)")
    if step_s > 90:
        run.log("NOTE: GRPO steps are slow. Consider --group-size 4 or --max-new-tokens 256 in Part 11.")
    run.log(f"wrote {run.ws / 'kile_config.env'}")
    run.finish()


if __name__ == "__main__":
    main()
