"""Part 8: supervised fine-tuning (SFT) with a chat template and loss masking.

Each example = prompt tokens (chat template + question) + answer tokens + end-of-turn token.
Loss masking: we only compute the loss on the answer tokens. The model is graded on what the
assistant says, not on re-predicting the user's question.
"""
import math
import random

import torch

from .reward import clean_solution


def build_examples(policy, problems, max_len=None):
    examples, dropped = [], 0
    for p in problems:
        prompt = policy.prompt_ids(p["question"])
        answer = policy.encode(clean_solution(p["answer"])) + [policy.eos_id]
        if max_len and len(prompt) + len(answer) > max_len:
            dropped += 1
            continue
        examples.append((prompt, answer))
    return examples, dropped


def collate(batch, pad_id, device, mask_prompt=True):
    seqs = [p + a for p, a in batch]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    attn = torch.zeros(len(seqs), L, dtype=torch.long)
    labels_mask = torch.zeros(len(seqs), L, dtype=torch.float)   # 1 where we compute the loss
    for i, (p, a) in enumerate(batch):
        n = len(p) + len(a)
        ids[i, :n] = torch.tensor(p + a)
        attn[i, :n] = 1
        start = len(p) if mask_prompt else 0
        labels_mask[i, start:n] = 1
    return ids.to(device), attn.to(device), labels_mask.to(device)


def sft_loss(policy, ids, attn, labels_mask, autocast):
    with autocast():
        logits = policy.logits(ids, attn)
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    tok_logp = logp.gather(2, ids[:, 1:, None]).squeeze(2)
    m = labels_mask[:, 1:]                         # label at position t+1 is predicted at t
    return -(tok_logp * m).sum() / m.sum().clamp(min=1)


def train_sft(policy, examples, *, epochs, lr, batch_size, micro_batch, autocast, log,
              mask_prompt=True, warmup_frac=0.05, seed=0):
    model = policy.model
    model.train()
    if not examples:
        log("  no training examples fit in the context window; skipping SFT")
        return []
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    steps_per_epoch = max(1, len(examples) // batch_size)
    total = steps_per_epoch * epochs
    warmup = max(1, int(total * warmup_frac))
    rng = random.Random(seed)
    history, step = [], 0
    for ep in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for s in range(steps_per_epoch):
            batch = [examples[i] for i in order[s * batch_size:(s + 1) * batch_size]]
            lr_now = lr * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / total))
            for g in opt.param_groups:
                g["lr"] = lr_now
            loss_acc = 0.0
            micro = [batch[i:i + micro_batch] for i in range(0, len(batch), micro_batch)]
            for mb in micro:
                ids, attn, lm = collate(mb, policy.pad_id, policy.device, mask_prompt)
                loss = sft_loss(policy, ids, attn, lm, autocast)
                (loss / len(micro)).backward()
                loss_acc += loss.item() / len(micro)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            history.append({"step": step, "epoch": ep, "loss": round(loss_acc, 4), "lr": lr_now})
            if step % 20 == 0 or step == 1:
                log(f"  sft step {step}/{total} epoch {ep} loss {loss_acc:.4f} lr {lr_now:.2e}")
    return history
