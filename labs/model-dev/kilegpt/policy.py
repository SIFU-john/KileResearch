"""Parts 8-12: one small interface over two very different models.

- HFPolicy     wraps a Hugging Face causal LM (Qwen2.5-0.5B base and its fine-tuned copies)
- KileGPTPolicy wraps our own pretrained KileGPT from Parts 4-7

Both expose: prompt_ids(question) / encode / decode / generate / logits / save, so the SFT,
DPO and GRPO loops are written once and run on either model.
"""
from pathlib import Path

import torch

BASE_ID = "Qwen/Qwen2.5-0.5B"
INSTRUCT_ID = "Qwen/Qwen2.5-0.5B-Instruct"

INSTRUCTION = ("Solve the problem step by step. "
               "Then write the final answer on its own line as '#### <number>'.")


def user_message(question):
    return f"{question}\n\n{INSTRUCTION}"


def _chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _cut_at_stop(ids, stop_ids):
    for i, t in enumerate(ids):
        if t in stop_ids:
            return ids[:i + 1], True     # keep the stop token: the model must learn to stop
    return ids, False


class HFPolicy:
    def __init__(self, name_or_path, device, dtype=torch.float32, tokenizer_from=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = str(name_or_path)
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(tokenizer_from or name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype).to(device)
        self.model.config.use_cache = True
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.stop_ids = {i for i in (end, self.tok.eos_token_id) if isinstance(i, int) and i >= 0}
        self.eos_id = end if isinstance(end, int) and end >= 0 else self.tok.eos_token_id

    # ---- text <-> ids
    def prompt_text(self, question):
        msgs = [{"role": "user", "content": user_message(question)}]
        if self.tok.chat_template:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

    def prompt_ids(self, question):
        return self.encode(self.prompt_text(question))

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    # ---- model calls
    def logits(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    @torch.no_grad()
    def generate(self, prompts, n=1, temperature=0.0, max_new_tokens=320, batch_size=64):
        """prompts: list of token-id lists. Returns a list (len(prompts)*n) of completion-id lists."""
        self.model.eval()
        out = []
        per_batch = max(1, batch_size // n)
        for chunk in _chunks(prompts, per_batch):
            L = max(len(p) for p in chunk)
            ids = torch.tensor([[self.pad_id] * (L - len(p)) + p for p in chunk], device=self.device)
            mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in chunk], device=self.device)
            # Override the model's generation_config (Qwen-Instruct ships temperature/top_p/top_k and a
            # repetition penalty) so every model in the series is decoded exactly the same way.
            kw = dict(do_sample=temperature > 0, max_new_tokens=max_new_tokens, num_return_sequences=n,
                      eos_token_id=sorted(self.stop_ids), pad_token_id=self.pad_id,
                      repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
            if temperature > 0:
                kw.update(temperature=temperature, top_p=1.0, top_k=0)
            seqs = self.model.generate(input_ids=ids, attention_mask=mask, **kw)
            for row in seqs[:, L:].tolist():
                out.append(_cut_at_stop(row, self.stop_ids)[0])
        self.model.train()
        return out

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path, safe_serialization=True)
        self.tok.save_pretrained(path)


class KileGPTPolicy:
    """Our own model. Chat format: <|user|>question<|end|><|assistant|>answer<|end|>"""

    def __init__(self, ckpt_path, tokenizer_path, device):
        from . import model as M
        from .tokenizer import load
        self.name = str(ckpt_path)
        self.device = device
        self.model, _ = M.load_checkpoint(ckpt_path, device)
        self.tok = load(tokenizer_path)
        self.eos_id = self.tok.token_to_id("<|end|>")
        self.pad_id = self.tok.token_to_id("<|endoftext|>")
        self.stop_ids = {self.eos_id, self.pad_id}

    def prompt_text(self, question):
        return f"<|user|>{user_message(question)}<|end|><|assistant|>"

    def prompt_ids(self, question):
        return self.encode(self.prompt_text(question))

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode([i for i in ids if i not in self.stop_ids])

    def logits(self, input_ids, attention_mask):
        return self.model(input_ids)[0]     # right padding is harmless: attention is causal

    @torch.no_grad()
    def generate(self, prompts, n=1, temperature=0.0, max_new_tokens=320, batch_size=64):
        self.model.eval()
        out = []
        room = self.model.cfg.block_size
        for p in prompts:
            p = p[-(room - max_new_tokens):] if len(p) + max_new_tokens > room else p
            ids = torch.tensor([p] * n, device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                seqs = self.model.generate(ids, max_new_tokens, temperature=temperature or 0,
                                           top_k=None, stop_id=self.eos_id)
            for row in seqs[:, len(p):].tolist():
                out.append(_cut_at_stop(row, self.stop_ids)[0])
        self.model.train()
        return out

    def save(self, path):
        from . import model as M
        M.save_checkpoint(path, self.model)


def load_policy(kind, path, device, smoke=False, tokenizer_path=None):
    if kind == "kilegpt":
        return KileGPTPolicy(path, tokenizer_path, device)
    return HFPolicy(path, device)


def make_smoke_qwen(out_dir):
    """A tiny randomly initialised Qwen2 with the real Qwen tokenizer, for CPU smoke tests."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    out_dir = Path(out_dir)
    if (out_dir / "config.json").exists():
        return str(out_dir)
    from transformers import Qwen2Config
    real = AutoConfig.from_pretrained(BASE_ID)
    cfg = Qwen2Config(vocab_size=real.vocab_size, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=2048, tie_word_embeddings=True,
                      bos_token_id=real.bos_token_id, eos_token_id=real.eos_token_id)
    model = AutoModelForCausalLM.from_config(cfg)
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return str(out_dir)


# ---------------------------------------------------------------- shared tensor helpers

def pad_right(seqs, pad_id, device):
    L = max(len(s) for s in seqs)
    ids = torch.tensor([s + [pad_id] * (L - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=device)
    return ids, mask


def completion_logprobs(policy, prompts, completions, autocast):
    """Per-token log-probs of each completion given its prompt.

    Returns (logp [B, Lc], mask [B, Lc]) where row i holds the log-probs of completions[i]'s tokens.
    """
    seqs = [p + c for p, c in zip(prompts, completions)]
    ids, attn = pad_right(seqs, policy.pad_id, policy.device)
    with autocast():
        logits = policy.logits(ids, attn)
    logp_all = torch.log_softmax(logits[:, :-1].float(), dim=-1)           # position t predicts token t+1
    tok_logp = logp_all.gather(2, ids[:, 1:, None]).squeeze(2)
    Lc = max(len(c) for c in completions)
    out = torch.zeros(len(seqs), Lc, device=policy.device)
    mask = torch.zeros(len(seqs), Lc, device=policy.device)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        s = len(p) - 1
        out[i, :len(c)] = tok_logp[i, s:s + len(c)]
        mask[i, :len(c)] = 1
    return out, mask


def base_model_path(ws, smoke):
    """The starting model for Parts 8-12: Qwen2.5-0.5B base, or a tiny random copy for --smoke."""
    return make_smoke_qwen(Path(ws) / "hf-smoke-qwen") if smoke else BASE_ID


def gen_settings(smoke):
    """Generation settings shared by Parts 8-12 so every eval is comparable."""
    return {"max_new_tokens": 16, "batch_size": 4} if smoke else {"max_new_tokens": 512, "batch_size": 64}
