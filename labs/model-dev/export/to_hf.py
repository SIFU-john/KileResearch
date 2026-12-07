"""Export a KileGPT checkpoint to the Hugging Face format, and optionally push it to the Hub.

KileGPT has exactly GPT-2's layout (learned positions, pre-LayerNorm blocks, tanh-GELU MLP,
tied embeddings), minus the linear-layer biases. So we load it into transformers'
GPT2LMHeadModel with those biases set to zero. Anyone can then use it with plain transformers:

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("<you>/kilegpt-124m")
    model = AutoModelForCausalLM.from_pretrained("<you>/kilegpt-124m")

Usage (on the pod, after Parts 6 and 8):

    python export/to_hf.py --ckpt /workspace/checkpoints/kilegpt-124m/final.pt --out /workspace/hf-export/kilegpt-124m
    python export/to_hf.py --ckpt /workspace/checkpoints/kilegpt-sft.pt --out /workspace/hf-export/kilegpt-124m-sft --sft
    # add --push <username>/<repo> to upload (needs HF_TOKEN in the environment or `huggingface-cli login`)

The script checks that the exported model gives the same logits as the original before saving.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt import model as M  # noqa: E402
from kilegpt.common import REPO, workspace  # noqa: E402

CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'user' %}<|user|>{{ m['content'] }}<|end|>"
    "{% elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'] }}<|end|>{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def to_gpt2(kmodel):
    from transformers import GPT2Config, GPT2LMHeadModel
    c = kmodel.cfg
    cfg = GPT2Config(vocab_size=c.vocab_size, n_positions=c.block_size, n_embd=c.n_embd,
                     n_layer=c.n_layer, n_head=c.n_head, n_inner=4 * c.n_embd,
                     activation_function="gelu_new", resid_pdrop=0.0, embd_pdrop=0.0,
                     attn_pdrop=0.0, layer_norm_epsilon=1e-5, tie_word_embeddings=True)
    hf = GPT2LMHeadModel(cfg)
    sd = kmodel.state_dict()
    new = {"transformer.wte.weight": sd["wte.weight"], "transformer.wpe.weight": sd["wpe.weight"],
           "transformer.ln_f.weight": sd["ln_f.weight"], "transformer.ln_f.bias": sd["ln_f.bias"],
           "lm_head.weight": sd["wte.weight"]}
    E = c.n_embd
    for i in range(c.n_layer):
        k, h = f"blocks.{i}.", f"transformer.h.{i}."
        for a, b in (("ln1", "ln_1"), ("ln2", "ln_2")):
            new[h + b + ".weight"] = sd[k + a + ".weight"]
            new[h + b + ".bias"] = sd[k + a + ".bias"]
        # GPT-2 uses Conv1D layers, which store weights as (in, out): the transpose of nn.Linear
        new[h + "attn.c_attn.weight"] = sd[k + "attn.qkv.weight"].t().contiguous()
        new[h + "attn.c_attn.bias"] = torch.zeros(3 * E)
        new[h + "attn.c_proj.weight"] = sd[k + "attn.proj.weight"].t().contiguous()
        new[h + "attn.c_proj.bias"] = torch.zeros(E)
        new[h + "mlp.c_fc.weight"] = sd[k + "mlp.up.weight"].t().contiguous()
        new[h + "mlp.c_fc.bias"] = torch.zeros(4 * E)
        new[h + "mlp.c_proj.weight"] = sd[k + "mlp.down.weight"].t().contiguous()
        new[h + "mlp.c_proj.bias"] = torch.zeros(E)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    missing = [m for m in missing if not m.endswith(".attn.bias") and not m.endswith(".attn.masked_bias")]
    assert not missing and not unexpected, (missing, unexpected)
    return hf.eval()


def make_tokenizer(tok_path):
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_path), bos_token="<|endoftext|>",
                                  eos_token="<|endoftext|>", unk_token="<|endoftext|>",
                                  pad_token="<|endoftext|>",
                                  additional_special_tokens=["<|user|>", "<|assistant|>", "<|end|>"])
    tok.chat_template = CHAT_TEMPLATE
    return tok


def model_card(args, n_params, metrics):
    kind = "SFT on 5,000 GSM8K problems (chat format)" if args.sft else "pretrained only (base model)"
    lines = [
        "---", "license: mit", "library_name: transformers", "pipeline_tag: text-generation",
        "datasets:", "- HuggingFaceFW/fineweb-edu" + ("\n- openai/gsm8k" if args.sft else ""),
        "language:", "- en", "tags:", "- gpt2", "- education", "- kile-research", "---", "",
        f"# KileGPT-124M{' SFT' if args.sft else ''}",
        "",
        f"A small GPT-2-style language model ({n_params / 1e6:.1f}M parameters) trained from scratch in the "
        "Kile Research hands-on series **Build a Model: From Pretraining to RL**. "
        f"This checkpoint is **{kind}**. It is a teaching model: it writes fluent-looking English but "
        "gets facts and maths wrong. Don't use it for anything that matters.",
        "",
        "- Code and articles: https://github.com/SIFU-john/KileResearch (`labs/model-dev/`, `articles/model-dev/`)",
        "- Architecture: 12 layers, 12 heads, width 768, context 1,024, tied embeddings, no linear biases "
        "(stored here as GPT-2 with zero biases, so it loads with plain `transformers`)",
        "- Tokenizer: our own 32,768-token byte-level BPE trained on the same data (Part 3)",
        "- Pretraining data: ~1B tokens from FineWeb-Edu `sample-10BT` (ODC-By), filtered and deduplicated (Part 2)",
        "- Hardware: 1× H100 80GB SXM on RunPod, about 34 minutes of pretraining (Part 6)",
        "", "## Results (from our run)", "",
    ]
    for label, value in metrics:
        lines.append(f"- {label}: {value}")
    lines += ["", "## Use", "", "```python",
              "from transformers import AutoModelForCausalLM, AutoTokenizer",
              f"repo = \"{args.push or '<you>/kilegpt-124m'}\"",
              "tok = AutoTokenizer.from_pretrained(repo)",
              "model = AutoModelForCausalLM.from_pretrained(repo)"]
    if args.sft:
        lines += ["msgs = [{\"role\": \"user\", \"content\": \"Tom has 3 apples and buys 4 more. How many?\"}]",
                  "inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors=\"pt\", return_dict=True)",
                  "out = model.generate(**inputs, max_new_tokens=100, eos_token_id=tok.convert_tokens_to_ids(\"<|end|>\"))"]
    else:
        lines += ["inputs = tok(\"The water cycle is\", return_tensors=\"pt\")",
                  "out = model.generate(**inputs, max_new_tokens=50, do_sample=True, temperature=0.8, top_k=50)"]
    lines += ["print(tok.decode(out[0]))", "```", ""]
    return "\n".join(lines)


def collect_metrics(sft):
    res = REPO / "results" / "model-dev"
    out = []
    try:
        m6 = json.loads((res / "part06" / "metrics.json").read_text())
        m7 = json.loads((res / "part07" / "metrics.json").read_text())
        out += [("Validation loss (FineWeb-Edu held-out)", f"{m6['final_val_loss']:.3f} (perplexity {m6['final_val_ppl']:.1f})"),
                ("HellaSwag, 10,042 validation examples", f"{100 * m7['hellaswag_acc']:.1f}% (random = 25%)")]
        if sft:
            m8 = json.loads((res / "part08" / "metrics.json").read_text())
            out.append(("GSM8K, 500 test problems (strict `####` answer)",
                        f"{100 * m8['kilegpt_sft']['accuracy']:.1f}% accuracy, "
                        f"{100 * m8['kilegpt_sft']['format_rate']:.0f}% correct format"))
    except (FileNotFoundError, KeyError):
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="KileGPT checkpoint (.pt)")
    ap.add_argument("--tokenizer", default=None, help="kile32k.json (default: <workspace>/tokenizer/kile32k.json)")
    ap.add_argument("--out", required=True, help="output folder for the Hugging Face files")
    ap.add_argument("--sft", action="store_true", help="this is the Part 8 SFT checkpoint")
    ap.add_argument("--push", default=None, help="Hub repo id, e.g. yourname/kilegpt-124m")
    ap.add_argument("--public", action="store_true", help="make the Hub repo public (default: private)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ws = workspace(args.smoke)
    ckpt = Path(args.ckpt or ws / "checkpoints" / ("kilegpt-sft.pt" if args.sft else "kilegpt-124m/final.pt"))
    tok_path = Path(args.tokenizer or ws / "tokenizer" / "kile32k.json")

    kmodel, _ = M.load_checkpoint(ckpt, "cpu")
    kmodel.eval()
    hf = to_gpt2(kmodel)

    # equivalence check: same tokens in, same logits out
    torch.manual_seed(0)
    T = min(64, kmodel.cfg.block_size)
    x = torch.randint(0, kmodel.cfg.vocab_size, (2, T))
    with torch.no_grad():
        ref = kmodel(x)[0]
        got = hf(input_ids=x).logits
    diff = (ref - got).abs().max().item()
    print(f"max |logit difference| KileGPT vs GPT2LMHeadModel: {diff:.2e}")
    assert diff < 1e-3, "conversion mismatch, not saving"

    tok = make_tokenizer(tok_path)
    hf.config.bos_token_id = hf.config.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    hf.generation_config.bos_token_id = hf.generation_config.eos_token_id = hf.config.eos_token_id
    hf.generation_config.pad_token_id = hf.config.eos_token_id
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hf.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    (out / "README.md").write_text(model_card(args, kmodel.num_params(), collect_metrics(args.sft)))
    print(f"saved {out} ({kmodel.num_params() / 1e6:.1f}M params)")

    if args.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push, private=not args.public, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.push,
                          commit_message="Upload KileGPT from Kile Research's Build a Model series")
        print(f"pushed to https://huggingface.co/{args.push} ({'public' if args.public else 'private'})")


if __name__ == "__main__":
    main()
