"""Tune the notes app: compare models and how many notes they read, measuring quality and speed."""
import rag_notes as app  # reuses NOTES, embed(), retrieve() and rag_prompt() from Part 2

MODELS = ["qwen2.5:0.5b", "qwen2.5:1.5b"]
TOP_KS = [1, 3, 6]

# (question, words that count as a correct answer; "|" separates alternatives)
TESTS = [
    ("What time does the Elm Street shop open on Saturday?", "9"),
    ("How much extra does soy milk cost?", "50"),
    ("Who founded Brightleaf Coffee?", "ana ruiz"),
    ("Which day is the Harbor Road shop closed?", "monday"),
    ("What is the house espresso blend called?", "night owl"),
    ("What discount do staff get on beans?", "15"),
    ("How many drinks do I need to buy before I get a free one?", "9"),
    ("How many days do I have to return a bag of beans?", "14"),
    ("Where can I find the Wi-Fi password?", "receipt"),
    ("Do you sell gift cards?", "don't know|do not know"),  # not in the notes: should refuse
]


def run(model: str, k: int, note_vectors: list) -> tuple:
    correct, prompt_tokens, seconds, misses = 0, 0, 0.0, []
    for question, expected in TESTS:
        ids = app.retrieve(question, note_vectors, k)
        r = app.post("/api/generate", {"model": model, "prompt": app.rag_prompt(question, ids),
                                       "stream": False, "options": {"temperature": 0, "num_predict": 80}})
        answer = r["response"].strip()
        ok = any(word in answer.lower().replace("’", "'") for word in expected.split("|"))
        correct += ok
        prompt_tokens += r["prompt_eval_count"]
        seconds += r["total_duration"] / 1e9
        if not ok:
            misses.append(f"{question} -> {answer[:70]!r}")
    n = len(TESTS)
    return correct, prompt_tokens / n, seconds / n, misses


note_vectors = app.embed(app.NOTES)
for model in MODELS:  # warm-up, so model loading time isn't counted
    app.post("/api/generate", {"model": model, "prompt": "hi", "stream": False, "options": {"num_predict": 1}})

print(f"{'model':<14} {'notes':>5} {'score':>6} {'prompt tokens':>14} {'sec/answer':>11}")
all_misses = []
for model in MODELS:
    for k in TOP_KS:
        correct, tokens, secs, misses = run(model, k, note_vectors)
        print(f"{model:<14} {k:>5} {correct:>3}/{len(TESTS)} {tokens:>14.0f} {secs:>11.2f}")
        all_misses += [f"[{model}, {k} notes] {m}" for m in misses]

print("\nWrong answers:")
for m in all_misses:
    print("  " + m)
