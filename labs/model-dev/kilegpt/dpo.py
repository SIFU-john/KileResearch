"""Part 10: Direct Preference Optimization (Rafailov et al., 2023), written by hand.

1. Sample k answers per problem from the SFT model and score them with the Part 9 reward.
2. Keep problems with at least one right and one wrong answer: (chosen=right, rejected=wrong).
3. Train so the policy raises log p(chosen) relative to log p(rejected), measured against a frozen
   reference (the SFT model itself):

   loss = -log sigmoid( beta * [ (log pi(c) - log ref(c)) - (log pi(r) - log ref(r)) ] )
"""
import random

import torch
import torch.nn.functional as F

from .policy import completion_logprobs
from .reward import correctness_reward, gold_answer


def build_pairs(policy, problems, k=4, temperature=0.8, max_new_tokens=320, batch_size=64,
                seed=0, log=print):
    rng = random.Random(seed)
    prompts = [policy.prompt_ids(p["question"]) for p in problems]
    comps = policy.generate(prompts, n=k, temperature=temperature, max_new_tokens=max_new_tokens,
                            batch_size=batch_size)
    pairs, all_right, all_wrong = [], 0, 0
    for i, p in enumerate(problems):
        gold = gold_answer(p["answer"])
        group = comps[i * k:(i + 1) * k]
        right = [c for c in group if correctness_reward(policy.decode(c), gold) == 1.0]
        wrong = [c for c in group if correctness_reward(policy.decode(c), gold) == 0.0]
        if right and wrong:
            pairs.append({"prompt": prompts[i], "chosen": rng.choice(right), "rejected": rng.choice(wrong)})
        elif right:
            all_right += 1
        else:
            all_wrong += 1
    stats = {"problems": len(problems), "samples_per_problem": k, "pairs": len(pairs),
             "all_right": all_right, "all_wrong": all_wrong,
             "sample_accuracy": None}
    n_correct = sum(correctness_reward(policy.decode(c), gold_answer(problems[j // k]["answer"]))
                    for j, c in enumerate(comps))
    stats["sample_accuracy"] = round(n_correct / len(comps), 4)
    log(f"  pairs: {len(pairs)} usable of {len(problems)} problems "
        f"({all_right} all-right, {all_wrong} all-wrong); sample acc {stats['sample_accuracy']:.1%}")
    return pairs, stats


@torch.no_grad()
def reference_logps(policy, pairs, autocast, micro_batch=8):
    """Log-probs under the frozen reference = the SFT model *before* any DPO update."""
    policy.model.eval()
    for i in range(0, len(pairs), micro_batch):
        mb = pairs[i:i + micro_batch]
        for side in ("chosen", "rejected"):
            lp, m = completion_logprobs(policy, [p["prompt"] for p in mb], [p[side] for p in mb], autocast)
            for p, v in zip(mb, (lp * m).sum(1).tolist()):
                p[f"ref_{side}"] = v
    policy.model.train()


def dpo_loss(policy, mb, beta, autocast):
    prompts = [p["prompt"] for p in mb]
    lp_c, m_c = completion_logprobs(policy, prompts, [p["chosen"] for p in mb], autocast)
    lp_r, m_r = completion_logprobs(policy, prompts, [p["rejected"] for p in mb], autocast)
    pi_c, pi_r = (lp_c * m_c).sum(1), (lp_r * m_r).sum(1)
    ref_c = torch.tensor([p["ref_chosen"] for p in mb], device=pi_c.device)
    ref_r = torch.tensor([p["ref_rejected"] for p in mb], device=pi_c.device)
    reward_c = beta * (pi_c - ref_c)          # DPO's "implicit reward" of each answer
    reward_r = beta * (pi_r - ref_r)
    loss = -F.logsigmoid(reward_c - reward_r).mean()
    return loss, {"reward_chosen": reward_c.mean().item(), "reward_rejected": reward_r.mean().item(),
                  "pref_accuracy": (reward_c > reward_r).float().mean().item()}


def train_dpo(policy, pairs, *, beta, lr, epochs, batch_size, micro_batch, autocast, log, seed=0):
    reference_logps(policy, pairs, autocast, micro_batch)
    opt = torch.optim.AdamW(policy.model.parameters(), lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    history, step = [], 0
    steps_per_epoch = max(1, len(pairs) // batch_size)
    total = steps_per_epoch * epochs
    for ep in range(epochs):
        rng.shuffle(pairs)
        for s in range(steps_per_epoch):
            batch = pairs[s * batch_size:(s + 1) * batch_size]
            lr_now = lr * min(1.0, (step + 1) / max(1, total // 10))   # 10% linear warmup, then flat
            for g in opt.param_groups:
                g["lr"] = lr_now
            micro = [batch[i:i + micro_batch] for i in range(0, len(batch), micro_batch)]
            agg = {"loss": 0.0, "reward_chosen": 0.0, "reward_rejected": 0.0, "pref_accuracy": 0.0}
            for mb in micro:
                loss, st = dpo_loss(policy, mb, beta, autocast)
                (loss / len(micro)).backward()
                agg["loss"] += loss.item() / len(micro)
                for key, v in st.items():
                    agg[key] += v / len(micro)
            torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, **{k2: round(v, 4) for k2, v in agg.items()}}
            history.append(rec)
            if step % 10 == 0 or step == 1:
                log(f"  dpo step {step}/{total} loss {rec['loss']:.4f} "
                    f"margin {rec['reward_chosen'] - rec['reward_rejected']:.3f} "
                    f"pref acc {rec['pref_accuracy']:.0%}")
    return history
