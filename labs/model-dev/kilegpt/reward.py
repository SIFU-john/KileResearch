"""Part 9: data, answer parsing, rewards and the one eval harness used for every post-training model.

GSM8K (Cobbe et al., 2021): grade-school maths word problems. Each reference answer ends in
"#### <number>", which makes the final answer checkable by a program: a *verifiable* reward.
"""
import random
import re
from decimal import Decimal, InvalidOperation

# ---------------------------------------------------------------- data

SMOKE_PROBLEMS = [
    {"question": "Tom has 3 apples and buys 4 more. How many apples does he have?",
     "answer": "Tom has 3 + 4 = <<3+4=7>>7 apples.\n#### 7"},
    {"question": "A box holds 12 pens. How many pens are in 3 boxes?",
     "answer": "3 boxes hold 3 * 12 = <<3*12=36>>36 pens.\n#### 36"},
    {"question": "Sara had 20 dollars and spent 8. How much is left?",
     "answer": "She has 20 - 8 = <<20-8=12>>12 dollars left.\n#### 12"},
    {"question": "There are 5 rows of 6 chairs. How many chairs?",
     "answer": "5 * 6 = <<5*6=30>>30 chairs.\n#### 30"},
] * 4


def load_gsm8k(split, smoke=False):
    if smoke:
        return list(SMOKE_PROBLEMS)
    from datasets import load_dataset
    return [dict(r) for r in load_dataset("openai/gsm8k", "main", split=split)]


def splits(smoke=False, n_sft=5000, n_eval=500, seed=0):
    """Fixed, documented splits used by every part from 8 to 12.

    - sft:  5,000 training problems with worked solutions        (Part 8)
    - rl:   the other 2,473 training problems, never seen in SFT (Parts 10-12)
    - eval: 500 test problems, the same 500 for every model       (Parts 9-12)
    """
    train = load_gsm8k("train", smoke)
    test = load_gsm8k("test", smoke)
    rng = random.Random(seed)
    order = list(range(len(train)))
    rng.shuffle(order)
    if smoke:
        n_sft, n_eval = 8, 6
    sft = [train[i] for i in order[:n_sft]]
    rl = [train[i] for i in order[n_sft:]]
    idx = sorted(random.Random(seed).sample(range(len(test)), min(n_eval, len(test))))
    return {"sft": sft, "rl": rl, "eval": [test[i] for i in idx]}


def clean_solution(answer):
    """GSM8K solutions contain calculator notes like <<48/2=24>>. Drop them for training targets."""
    return re.sub(r"<<[^>]*>>", "", answer).strip()


# ---------------------------------------------------------------- parsing

_NUM = r"-?[\d,]*\.?\d+"


def normalize(num):
    if num is None:
        return None
    s = num.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        x = Decimal(s)          # exact: models sometimes emit numbers with hundreds of digits
    except InvalidOperation:
        return None
    if not x.is_finite():
        return None
    if x == x.to_integral_value():
        return str(int(x))
    return format(x.normalize(), "f")


def gold_answer(answer):
    return normalize(answer.split("####")[-1])


def extract_strict(text):
    """Only accept the format we asked for: '#### <number>'. Takes the last one if several."""
    m = re.findall(r"####\s*\$?\s*(" + _NUM + ")", text)
    return normalize(m[-1]) if m else None


def extract_lenient(text):
    """Forgiving fallback: a \\boxed{answer} if there is one (Qwen-Instruct's habit), else the last
    number anywhere in the text (a common choice in papers)."""
    boxed = re.findall(r"\\boxed\{\s*\$?\s*(" + _NUM + r")", text)
    if boxed:
        return normalize(boxed[-1])
    m = re.findall(_NUM, text)
    return normalize(m[-1]) if m else None


# ---------------------------------------------------------------- rewards

def correctness_reward(completion, gold):
    """The verifiable reward: 1 if the '#### <number>' answer equals the reference, else 0."""
    return 1.0 if extract_strict(completion) == gold else 0.0


def format_ok(completion):
    return extract_strict(completion) is not None


def length_hack_reward(completion, gold, n_tokens, target_tokens=300):
    """Part 12's deliberately broken reward: "reward thorough answers".

    It pays for using the right format and for being long. It never checks the maths.
    """
    return (1.0 if format_ok(completion) else 0.0) * min(1.0, n_tokens / target_tokens)


REWARDS = {"correct": lambda text, gold, n: correctness_reward(text, gold),
           "length_hack": length_hack_reward}


# ---------------------------------------------------------------- eval harness

def evaluate(policy, problems, max_new_tokens=512, batch_size=64, n_show=3, log=print):
    """Greedy-decode every problem once and score it. Same settings for every model in the series."""
    prompts = [policy.prompt_ids(p["question"]) for p in problems]
    comps = policy.generate(prompts, n=1, temperature=0.0, max_new_tokens=max_new_tokens,
                            batch_size=batch_size)
    strict = lenient = fmt = 0
    lengths, examples = [], []
    for p, c in zip(problems, comps):
        text = policy.decode(c)
        gold = gold_answer(p["answer"])
        s, l = extract_strict(text) == gold, extract_lenient(text) == gold
        strict += s; lenient += l; fmt += format_ok(text)
        lengths.append(len(c))
        if len(examples) < n_show:
            examples.append({"question": p["question"], "gold": gold, "completion": text,
                             "strict_correct": s})
    n = len(problems)
    res = {"n": n, "accuracy": round(strict / n, 4), "accuracy_lenient": round(lenient / n, 4),
           "format_rate": round(fmt / n, 4), "mean_completion_tokens": round(sum(lengths) / n, 1),
           "examples": examples}
    log(f"  eval on {n}: strict acc {res['accuracy']:.1%}, lenient {res['accuracy_lenient']:.1%}, "
        f"format {res['format_rate']:.1%}, mean len {res['mean_completion_tokens']} tokens")
    return res


# ---------------------------------------------------------------- parser unit tests (run in Part 9)

PARSER_CASES = [
    ("Step 1... so 18.\n#### 18", "18", "18"),
    ("#### 1,250", "1250", "1250"),
    ("The answer is $42.", None, "42"),
    ("#### 7.0", "7", "7"),
    ("I think 3 + 4 = 7 so 7 apples", None, "7"),
    ("So the total is \\boxed{540} meters.", None, "540"),
    ("#### 5 ... wait, #### 6", "6", "6"),
    ("no idea", None, None),
    ("#### 2.50", "2.5", "2.5"),
    ("the total is " + "9" * 400, None, "9" * 400),     # very long numbers must not crash the parser
]


def run_parser_tests():
    results = []
    for text, want_strict, want_lenient in PARSER_CASES:
        got_s, got_l = extract_strict(text), extract_lenient(text)
        results.append({"text": text, "strict": got_s, "lenient": got_l,
                        "pass": got_s == want_strict and got_l == want_lenient})
    return results
