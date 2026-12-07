"""Part 4: a GPT in ~200 lines. Same architecture family as GPT-2.

tokens -> token embedding + position embedding
       -> N x [ LayerNorm -> causal self-attention -> add ]
             [ LayerNorm -> MLP (4x wider, GELU)  -> add ]
       -> final LayerNorm -> linear "unembedding" -> logits over the vocabulary
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 32768
    block_size: int = 1024     # max context length
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    attn: str = "sdpa"         # "sdpa" (fused / flash) or "manual" (the textbook version)


PRESETS = {
    "kile-124m": dict(n_layer=12, n_head=12, n_embd=768),
    "kile-50m": dict(n_layer=8, n_head=8, n_embd=512),
    "kile-20m": dict(n_layer=6, n_head=6, n_embd=384),
    "smoke": dict(n_layer=2, n_head=2, n_embd=64, block_size=64),        # --smoke tests only
    "smoke-xs": dict(n_layer=1, n_head=2, n_embd=32, block_size=64),
    "smoke-l": dict(n_layer=3, n_head=2, n_embd=96, block_size=64),
}


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head, self.attn = cfg.n_head, cfg.attn
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)   # one matmul for Q, K and V
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.proj.RESIDUAL = True
        self.dropout = cfg.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim): each head attends independently
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if self.attn == "sdpa":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))           # (B, h, T, T) scores
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            att = att.masked_fill(~mask, float("-inf"))                      # no peeking ahead
            y = F.softmax(att, dim=-1) @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)                     # re-join the heads
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.down = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.down.RESIDUAL = True

    def forward(self, x):
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.n_embd), CausalSelfAttention(cfg)
        self.ln2, self.mlp = nn.LayerNorm(cfg.n_embd), MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))    # "pre-norm" residual: x stays a clean highway
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight     # weight tying: one matrix to embed and un-embed
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02
            if getattr(m, "RESIDUAL", False):     # GPT-2 trick: keep the residual stream from growing
                std *= (2 * self.cfg.n_layer) ** -0.5
            nn.init.normal_(m.weight, 0.0, std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None, loss_mask=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence {T} > block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1),
                               reduction="none")
        if loss_mask is None:
            return logits, loss.mean()
        m = loss_mask.reshape(-1).float()
        return logits, (loss * m).sum() / m.sum().clamp(min=1)

    # ------------------------------------------------------------- accounting

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())    # tied weights are counted once
        if non_embedding:
            n -= self.wpe.weight.numel() + self.wte.weight.numel()
        return n

    def flops_per_token(self, seq_len=None):
        """Training FLOPs per token: 6N for the weights + attention scores (PaLM paper, App. B)."""
        T = seq_len or self.cfg.block_size
        N = self.num_params(non_embedding=True) + self.wte.weight.numel()   # lm_head matmul counts
        return 6 * N + 12 * self.cfg.n_layer * self.cfg.n_embd * T

    def configure_optimizer(self, lr, weight_decay, betas=(0.9, 0.95), fused=False):
        """AdamW. Weight decay on 2-D matrices (linear layers, embeddings); none on LayerNorm params."""
        decay = [p for p in self.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8,
                                 fused=fused)

    # ------------------------------------------------------------- sampling

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_id=None):
        """Simple sampling without a KV cache (fine for a 124M model; see art. 06 for why caches help).

        All rows in `idx` must have the same length (we only batch copies of one prompt).
        Rows that hit `stop_id` keep emitting it so the batch stays rectangular.
        """
        done = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.block_size:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :].float()
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            if stop_id is not None:
                nxt[done] = stop_id
                done |= nxt.squeeze(1) == stop_id
            idx = torch.cat([idx, nxt], dim=1)
            if stop_id is not None and done.all():
                break
        return idx


def build(preset="kile-124m", **overrides):
    kw = dict(PRESETS[preset])
    kw.update(overrides)
    return GPT(GPTConfig(**kw))


def save_checkpoint(path, model, optimizer=None, step=0, extra=None):
    raw = getattr(model, "_orig_mod", model)      # unwrap torch.compile
    ckpt = {"model": raw.state_dict(), "config": asdict(raw.cfg), "step": step, "extra": extra or {}}
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    tmp = str(path) + ".tmp"
    torch.save(ckpt, tmp)
    import os
    os.replace(tmp, path)                          # atomic: a crash never leaves half a checkpoint


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device), ckpt
