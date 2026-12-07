"""Part 1: same size, same architecture, very different behaviour. Base vs Instruct.

Qwen2.5-0.5B (base) only went through pretraining. Qwen2.5-0.5B-Instruct went through
pretraining + post-training (SFT, preference tuning, RL). We give both the same questions.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt.common import Run, add_common_args, pick_device, seed_everything  # noqa: E402
from kilegpt.policy import BASE_ID, INSTRUCT_ID, make_smoke_qwen  # noqa: E402

PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about a GPU.",
    "A shop sells pens at 3 dollars each. How much do 7 pens cost?",
    "Explain photosynthesis to a 10-year-old in two sentences.",
]


def chat(tok, model, device, text, use_template, max_new):
    if use_template:
        text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,   # greedy: same decoding for both
                         repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    new = out[0, ids["input_ids"].shape[1]:]
    stopped = len(new) < max_new                      # did the model end its own turn?
    return tok.decode(new, skip_special_tokens=True).strip(), stopped


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    seed_everything(args.seed)
    run = Run("part01", smoke=args.smoke)
    device = pick_device(args.smoke)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.smoke:
        base_id = instruct_id = make_smoke_qwen(run.ws / "hf-smoke-qwen")
    else:
        base_id, instruct_id = BASE_ID, INSTRUCT_ID
    max_new = 16 if args.smoke else 120
    dtype = torch.float32 if args.smoke else torch.bfloat16
    rows = []
    for label, mid, template in [("base", base_id, False), ("base_doc_style", base_id, False),
                                 ("instruct", instruct_id, True)]:
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype).to(device).eval()
        for p in PROMPTS:
            text = f"Question: {p}\nAnswer:" if label == "base_doc_style" else p
            with torch.no_grad():
                out, stopped = chat(tok, model, device, text, template, max_new)
            rows.append({"model": label, "prompt": p, "output": out, "stopped_on_its_own": stopped})
            run.log(f"[{label}] {p!r}\n    -> {out[:300]!r} (stopped={stopped})")
        del model
    run.metrics["max_new_tokens"] = max_new
    run.metrics["samples"] = rows
    for label in ("base", "base_doc_style", "instruct"):
        r = [x for x in rows if x["model"] == label]
        run.metrics[f"{label}_stopped_count"] = sum(x["stopped_on_its_own"] for x in r)
    run.metrics["n_prompts"] = len(PROMPTS)
    run.finish()


if __name__ == "__main__":
    main()
