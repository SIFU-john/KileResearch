"""Parts 11-12: policy gradients, from a 5-armed bandit to GRPO on GSM8K.

GRPO (Shao et al., 2024, DeepSeekMath) in one paragraph:
for each question, sample a *group* of G answers. Score each one. An answer's advantage is how
much better it scored than its group's average (divided by the group's spread). Push up the
log-probability of above-average answers, push down below-average ones, and add a KL penalty
that keeps the policy close to a frozen reference model. No value network is needed.
"""
import random
import time

import torch

from .policy import completion_logprobs
from .reward import REWARDS, correctness_reward, format_ok, gold_answer

# ---------------------------------------------------------------- toy bandit (Part 11, step 1)


def bandit(steps=500, lr=0.1, baseline="none", group=8, seed=0):
    """A slot machine with 5 arms. Arm 3 pays best. Can REINFORCE find it?

    baseline: "none"  -> REINFORCE with the raw reward
              "group" -> sample `group` pulls, use reward - group mean (the GRPO idea)
    """
    g = torch.Generator().manual_seed(seed)
    true_means = torch.tensor([0.2, 0.4, 0.1, 0.8, 0.5])
    logits = torch.zeros(5, requires_grad=True)
    opt = torch.optim.SGD([logits], lr=lr)
    curve = []
    for step in range(steps):
        probs = torch.softmax(logits, 0)
        arms = torch.multinomial(probs, group, replacement=True, generator=g)
        rewards = torch.bernoulli(true_means[arms], generator=g)          # each pull pays 1 or 0
        adv = rewards - rewards.mean() if baseline == "group" else rewards
        loss = -(adv * torch.log(probs[arms])).mean()                     # REINFORCE
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == steps - 1:
            curve.append({"step": step, "p_best_arm": round(probs[3].item(), 4),
                          "expected_reward": round((probs * true_means).sum().item(), 4)})
    return curve


# ---------------------------------------------------------------- GRPO


def group_advantages(rewards, G, eps=1e-4):
    r = torch.tensor(rewards, dtype=torch.float32).view(-1, G)
    mean, std = r.mean(1, keepdim=True), r.std(1, keepdim=True)
    return ((r - mean) / (std + eps)).view(-1), (std.squeeze(1) == 0).float().mean().item()


def grpo(policy, ref, problems, *, steps, prompts_per_step, group_size, lr, kl_coef,
         temperature, max_new_tokens, micro_batch, autocast, log, reward="correct",
         gen_batch_size=128, seed=0, on_step=None):
    """Hand-written GRPO with one gradient step per batch (so the PPO ratio is always 1 and
    clipping never triggers; we keep the ratio form so it matches the paper's loss)."""
    rng = random.Random(seed)
    reward_fn = REWARDS[reward]
    opt = torch.optim.AdamW(policy.model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    ref.model.eval()
    for p in ref.model.parameters():
        p.requires_grad_(False)
    history = []
    for step in range(1, steps + 1):
        t0 = time.time()
        batch = rng.sample(problems, prompts_per_step)
        prompts = [policy.prompt_ids(p["question"]) for p in batch]
        comps = policy.generate(prompts, n=group_size, temperature=temperature,
                                max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
        t_gen = time.time() - t0
        texts = [policy.decode(c) for c in comps]
        golds = [gold_answer(batch[i // group_size]["answer"]) for i in range(len(comps))]
        rewards = [reward_fn(t, g, len(c)) for t, g, c in zip(texts, golds, comps)]
        correct = [correctness_reward(t, g) for t, g in zip(texts, golds)]
        adv, frac_zero = group_advantages(rewards, group_size)
        flat_prompts = [prompts[i // group_size] for i in range(len(comps))]
        comps = [c if c else [policy.eos_id] for c in comps]

        # ---- policy update
        stats = {"loss": 0.0, "kl": 0.0}
        n = len(comps)
        for i in range(0, n, micro_batch):
            sl = slice(i, i + micro_batch)
            P, C, A = flat_prompts[sl], comps[sl], adv[sl].to(policy.device)
            logp, mask = completion_logprobs(policy, P, C, autocast)
            with torch.no_grad():
                ref_logp, _ = completion_logprobs(ref, P, C, autocast)
            ratio = torch.exp(logp - logp.detach())                        # = 1, but carries the gradient
            pg = -ratio * A[:, None]
            d = ref_logp - logp
            kl = torch.exp(d) - d - 1                                        # "k3" estimator, always >= 0
            per_tok = pg + kl_coef * kl
            per_seq = (per_tok * mask).sum(1) / mask.sum(1).clamp(min=1)     # average over each answer
            loss = per_seq.sum() / n
            loss.backward()
            stats["loss"] += loss.item()
            stats["kl"] += ((kl * mask).sum(1) / mask.sum(1).clamp(min=1)).sum().item() / n
        torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        rec = {"step": step, "reward": round(sum(rewards) / n, 4), "accuracy": round(sum(correct) / n, 4),
               "format_rate": round(sum(format_ok(t) for t in texts) / n, 4),
               "mean_len": round(sum(len(c) for c in comps) / n, 1), "kl": round(stats["kl"], 5),
               "frac_groups_no_signal": round(frac_zero, 3), "loss": round(stats["loss"], 5),
               "gen_seconds": round(t_gen, 1), "step_seconds": round(time.time() - t0, 1)}
        history.append(rec)
        log(f"  grpo {step}/{steps} reward {rec['reward']:.3f} acc {rec['accuracy']:.1%} "
            f"len {rec['mean_len']:.0f} kl {rec['kl']:.4f} no-signal {frac_zero:.0%} "
            f"({rec['gen_seconds']:.0f}s gen / {rec['step_seconds']:.0f}s total)")
        if on_step:
            on_step(step, rec)
    return history
