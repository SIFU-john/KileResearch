"""CPU unit tests for the parts of the post-training code that a random smoke model never reaches
(it never answers correctly, so GRPO advantages and DPO margins would otherwise stay at zero).

    python tests/test_units.py        # needs the smoke workspace (run smoke_all.sh once first)
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from kilegpt import reward as R  # noqa: E402
from kilegpt.common import autocast_for, workspace  # noqa: E402
from kilegpt.dpo import train_dpo  # noqa: E402
from kilegpt.policy import HFPolicy, KileGPTPolicy, completion_logprobs, make_smoke_qwen  # noqa: E402
from kilegpt.rl import bandit, grpo, group_advantages  # noqa: E402
from kilegpt.sft import build_examples, collate  # noqa: E402

AC = autocast_for("cpu")


def test_parser():
    res = R.run_parser_tests()
    bad = [r for r in res if not r["pass"]]
    assert not bad, bad


def test_rewards():
    assert R.correctness_reward("so\n#### 72", "72") == 1.0
    assert R.correctness_reward("the answer is 72", "72") == 0.0          # right number, wrong format
    assert R.length_hack_reward("#### 1", "72", 300) == 1.0               # wrong answer, full proxy reward
    assert R.length_hack_reward("no format", "72", 300) == 0.0
    assert R.gold_answer("blah <<2*3=6>>6\n#### 1,000") == "1000"
    assert R.clean_solution("2*3 = <<2*3=6>>6\n#### 6") == "2*3 = 6\n#### 6"


def test_group_advantages():
    adv, frac = group_advantages([1, 0, 0, 0, 1, 1, 1, 1], 4)
    assert abs(adv[:4].mean().item()) < 1e-5 and frac == 0.5 and adv[0] > 0 > adv[1]


def test_bandit_learns():
    c = bandit(steps=300, baseline="group")
    assert c[-1]["p_best_arm"] > c[0]["p_best_arm"]


def test_sft_mask():
    pol = HFPolicy(make_smoke_qwen(workspace(True) / "hf-smoke-qwen"), "cpu")
    ex, _ = build_examples(pol, R.SMOKE_PROBLEMS[:2])
    ids, attn, lm = collate(ex, pol.pad_id, "cpu", mask_prompt=True)
    p, a = ex[0]
    assert lm[0, :len(p)].sum() == 0 and lm[0, len(p):len(p) + len(a)].sum() == len(a)
    assert lm[0, len(p) + len(a):].sum() == 0
    _, _, lm2 = collate(ex, pol.pad_id, "cpu", mask_prompt=False)
    assert lm2[0, :len(p) + len(a)].sum() == len(p) + len(a)


def test_logprobs_alignment():
    """completion_logprobs must equal a hand computation on the unpadded sequence."""
    pol = HFPolicy(make_smoke_qwen(workspace(True) / "hf-smoke-qwen"), "cpu")
    prompts = [pol.encode("Hello there"), pol.encode("A much longer prompt than the first one")]
    comps = [pol.encode(" world!"), pol.encode(" ok")]
    lp, m = completion_logprobs(pol, prompts, comps, AC)
    for i in range(2):
        ids = torch.tensor([prompts[i] + comps[i]])
        with torch.no_grad():
            logits = pol.model(input_ids=ids).logits[0]
        ref = torch.log_softmax(logits[:-1].float(), -1).gather(1, ids[0, 1:, None]).squeeze(1)[-len(comps[i]):]
        assert torch.allclose(lp[i, :len(comps[i])].detach(), ref, atol=1e-4), (lp[i], ref)
        assert m[i].sum() == len(comps[i])


def test_dpo_moves_margin():
    pol = HFPolicy(make_smoke_qwen(workspace(True) / "hf-smoke-qwen"), "cpu")
    pr = pol.prompt_ids(R.SMOKE_PROBLEMS[0]["question"])
    pairs = [{"prompt": pr, "chosen": pol.encode("Tom has 7 apples.\n#### 7") + [pol.eos_id],
              "rejected": pol.encode("I think 12.\n#### 12") + [pol.eos_id]}] * 4
    hist = train_dpo(pol, [dict(p) for p in pairs], beta=0.1, lr=1e-3, epochs=5, batch_size=4,
                     micro_batch=2, autocast=AC, log=lambda *_: None)
    assert hist[-1]["loss"] < hist[0]["loss"], hist
    assert hist[-1]["reward_chosen"] > hist[-1]["reward_rejected"]


def test_grpo_updates_with_signal():
    pol = HFPolicy(make_smoke_qwen(workspace(True) / "hf-smoke-qwen"), "cpu")
    ref = HFPolicy(make_smoke_qwen(workspace(True) / "hf-smoke-qwen"), "cpu")
    rng = random.Random(0)
    R.REWARDS["coin"] = lambda text, gold, n: float(rng.random() < 0.5)
    before = [p.detach().clone() for p in pol.model.parameters()]
    hist = grpo(pol, ref, R.SMOKE_PROBLEMS, steps=3, prompts_per_step=2, group_size=4, lr=1e-3,
                kl_coef=0.04, temperature=1.0, max_new_tokens=8, micro_batch=4, autocast=AC,
                log=lambda *_: None, reward="coin")
    changed = any(not torch.equal(a, b.detach()) for a, b in zip(before, pol.model.parameters()))
    assert changed, "GRPO did not update the weights"
    assert any(h["frac_groups_no_signal"] < 1 for h in hist)
    assert hist[-1]["kl"] > 0, "policy moved, so KL to the reference should be > 0"


def test_kilegpt_policy():
    ws = workspace(True)
    ck = ws / "checkpoints" / "kilegpt-124m" / "final.pt"
    if not ck.exists():
        print("  (skipped: run the smoke chain first)")
        return
    kp = KileGPTPolicy(ck, ws / "tokenizer" / "kile32k.json", "cpu")
    out = kp.generate([kp.prompt_ids("What is 2+2?")], n=3, temperature=1.0, max_new_tokens=6)
    assert len(out) == 3 and all(len(o) <= 6 for o in out)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
