"""A tiny quality test: ask every model the same questions and auto-check the answers."""
import json
import sys
import urllib.request

MODELS = sys.argv[1:] or ["qwen2.5:0.5b", "gemma3:1b", "qwen2.5:1.5b"]

# (question, words that must appear in a correct answer). Keep questions short and checkable.
TESTS = [
    ("What is the capital of Australia? Answer with one word.", ["canberra"]),
    ("How many legs does a spider have? Answer with a number.", ["8"]),
    ("What is 17 + 26? Answer with just the number.", ["43"]),
    ("What is 12 * 11? Answer with just the number.", ["132"]),
    ("Which planet is closest to the Sun? Answer with one word.", ["mercury"]),
    ("What gas do plants absorb from the air? Answer in a few words.", ["carbon dioxide|co2"]),
    ("Who wrote 'Romeo and Juliet'? Answer with the name only.", ["shakespeare"]),
    ("Reply with only the word YES in capital letters.", ["YES"]),
    ("Sort these numbers from smallest to largest: 9, 2, 7. Reply with the numbers only.", ["2, 7, 9|2,7,9|2 7 9"]),
    ("If a train leaves at 3 pm and the trip takes 2 hours, what time does it arrive?", ["5 pm|5pm|5:00|17:00"]),
]


def ask(model: str, question: str) -> str:
    body = json.dumps({"model": model, "prompt": question, "stream": False,
                       "options": {"temperature": 0, "num_predict": 60}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())["response"].strip()


def passes(answer: str, required: list) -> bool:
    # Each required item can list alternatives separated by "|". "YES" is case-sensitive on purpose.
    for item in required:
        options = item.split("|")
        text = answer if item.isupper() else answer.lower()
        if not any(opt in text for opt in options):
            return False
    return True


scores = {}
for model in MODELS:
    print(f"\n=== {model} ===")
    score = 0
    for question, required in TESTS:
        answer = ask(model, question)
        ok = passes(answer, required)
        score += ok
        print(f"{'PASS' if ok else 'FAIL'} | {question[:45]:<45} | {answer[:50]!r}")
    scores[model] = score

print("\nScoreboard")
for model, score in scores.items():
    print(f"  {model:<14} {score}/{len(TESTS)}")
