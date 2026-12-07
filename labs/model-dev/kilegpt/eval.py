"""Part 7: did pretraining work? Validation loss, perplexity and a HellaSwag-style multiple-choice eval.

HellaSwag (Zellers et al., 2019): a context plus 4 possible endings. We score each ending by the
average log-probability the model gives its tokens, and pick the most likely one. Random = 25%.
"""
import math

import torch
import torch.nn.functional as F

HELLASWAG = ("Rowan/hellaswag", "validation")     # 10,042 validation examples on the Hugging Face Hub


def load_hellaswag(cache_dir=None, n=None):
    from datasets import load_dataset
    ds = load_dataset(HELLASWAG[0], split=HELLASWAG[1], cache_dir=cache_dir)
    rows = [{"ctx": r["ctx"], "endings": r["endings"], "label": int(r["label"])} for r in ds]
    return rows[:n] if n else rows


def synthetic_hellaswag(n=8):
    """Offline stand-in for --smoke runs."""
    return [{"ctx": "The student opened the book and", "label": 0,
             "endings": ["started to read the first page.", "the planet water seven.",
                         "however because measure.", "teachers cells the the."]}] * n


@torch.no_grad()
def hellaswag_accuracy(model, tok, rows, device, autocast):
    model.eval()
    correct = 0
    for ex in rows:
        ctx = tok.encode(ex["ctx"]).ids
        scores = []
        for ending in ex["endings"]:
            end = tok.encode(" " + ending).ids
            ids = torch.tensor([(ctx + end)[-model.cfg.block_size:]], device=device)
            with autocast():
                logits, _ = model(ids)
            logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
            tgt = ids[0, 1:]
            tok_logp = logp.gather(1, tgt[:, None]).squeeze(1)[-len(end):]
            scores.append(tok_logp.mean().item())                 # length-normalized
        correct += int(max(range(4), key=lambda i: scores[i]) == int(ex["label"]))
    return correct / len(rows)


def perplexity(loss):
    """Perplexity = e^loss: roughly 'how many tokens the model is choosing between' at each step."""
    return math.exp(loss)
