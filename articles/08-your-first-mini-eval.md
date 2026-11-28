# Your First Mini-Evaluation: Test Quality, Not Just Speed

*By Kile Research · Inference for Beginners, Week 2 · Part 4 of 4 · ~7 min read*

---

For two weeks we've measured speed: tokens per second, cold starts, memory bandwidth, batching. But here's an uncomfortable truth:

**A model that answers in 0.1 seconds and gets the answer wrong is worse than useless.**

Back in Week 1, our tiny model confidently made up a "fact" about octopuses. So how do you know if a model is *good enough* for your job? You test it. That's called an **evaluation** (or "eval"). Today you'll build one in about 50 lines of Python, and learn three lessons that trip up even professionals.

## What you need

- Ollama with three models (about 2.2 GB of downloads in total):
  ```bash
  ollama pull qwen2.5:0.5b
  ollama pull gemma3:1b
  ollama pull qwen2.5:1.5b
  ```
- Python 3, nothing to install

---

## Step 1: Understand the idea

An eval is just an exam for a model:

1. Write a list of **questions with known answers**.
2. Ask every model the **same questions** in the **same way**.
3. **Check** each answer automatically and count the score.

The key rule: **test what you actually need.** If you're building a homework helper, test arithmetic. If you're building a customer-service bot, test your product questions. Our exam today is a general mix: facts, arithmetic, and following instructions.

---

## Step 2: Create the eval script

Save this as `mini_eval.py`:

```python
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
```

**How the checking works:** each test lists words that *must* appear in a correct answer. `"5 pm|5pm|5:00|17:00"` means "any one of these counts". This simple method is called **keyword matching**. It's crude, but it's fast, free and easy to understand.

---

## Step 3: Run it

```bash
python3 mini_eval.py
```

✅ **You should see** a PASS/FAIL line for each question, then a scoreboard. Here is what we got on our first run (2018 Intel i9 test laptop, CPU only, Ollama 0.40.18), trimmed to the interesting lines:

```
=== qwen2.5:0.5b ===
FAIL | What is the capital of Australia? Answer with | 'Sydney.'
FAIL | How many legs does a spider have? Answer with | 'A spider has eight legs.'
PASS | What is 17 + 26? Answer with just the number. | '43'
...
=== gemma3:1b ===
PASS | What is the capital of Australia? Answer with | 'Canberra'
PASS | How many legs does a spider have? Answer with | '8'
...
=== qwen2.5:1.5b ===
PASS | What is the capital of Australia? Answer with | 'Canberra'
FAIL | How many legs does a spider have? Answer with | 'A spider has eight legs.'
...
Scoreboard
  qwen2.5:0.5b   8/10
  gemma3:1b      10/10
  qwen2.5:1.5b   9/10
```

It takes about a minute. Your answers may differ slightly.

---

## Step 4: Read the failures (lesson 1: check the checker)

Never trust a score without reading the FAIL lines. We have two very different kinds of failure:

- **"Sydney."** A genuine **wrong answer**. The capital of Australia is Canberra. This is the model making things up.
- **"A spider has eight legs."** That's **correct**! It failed because the model wrote "eight" instead of the number "8", and we asked for a number. Is that a failure? It depends on your job. If another program needs to read the number, yes. If a person is reading, no.

So one FAIL is about **knowledge** and the other is about **following instructions**. They need different fixes. Some evals count them separately for exactly this reason.

---

## Step 5: Run it again (lesson 2: one run isn't enough)

Run the same command two more times:

```bash
python3 mini_eval.py
```

✅ **You should see** mostly the same results. But in our case, **"Sydney" only appeared on the first run.** In the next three runs, `qwen2.5:0.5b` answered "Canberra" and scored 9/10.

Even at `temperature: 0` (which we set to make answers repeatable), small differences can happen, especially on the first request after a model loads. We saw the same effect in [Week 1, Part 3](03-measure-inference-speed.md). **A model that's right 3 times out of 4 is not a model you can trust for that question.** Real evals run each question several times.

---

## Step 6: Put quality next to speed (lesson 3: pick by both)

Now combine today's scores with the writing speeds we measured using `speed_limit.py` from [Part 1](05-memory-not-math.md):

- **qwen2.5:0.5b**: 9/10 most runs, about **56 tokens/s**, 0.4 GB
- **gemma3:1b**: 10/10, about **27 tokens/s**, 0.8 GB
- **qwen2.5:1.5b**: 9/10, about **24 tokens/s**, 1.0 GB

Notice: the **biggest** model didn't win. gemma3:1b beat qwen2.5:1.5b while being smaller and a bit faster. And the tiniest model is **twice as fast** as both.

So which is "best"? The engineer's answer: **the fastest model that's good enough for your task.** If your app only does arithmetic, qwen2.5:0.5b passed all of it at double the speed. If it answers factual questions, gemma3:1b is the safer pick.

One honest warning: **10 questions is far too few** to declare a winner. Use this as a quick check, not a final ranking. Professional evaluations use hundreds or thousands of questions.

---

## Recap

- An **eval** is an exam for a model: fixed questions, known answers, automatic checking.
- **Read every failure.** Some are wrong answers; some are your checker being too strict.
- **Run more than once.** A model that's sometimes wrong can still score perfectly on a single run.
- **Choose by quality *and* speed**: the fastest model that's good enough wins.

## Try this (optional)

- Replace the questions with 10 from **your** work or hobby. Which model wins now?
- Test the quantized models from Week 1: `python3 mini_eval.py qwen2.5:0.5b qwen2.5:0.5b-instruct-fp16`. Does 4-bit lose any points?

---

## Week 2 recap: what you can do now

1. ✅ Explain why writing speed is limited by **memory bandwidth**, and estimate tokens/s for any hardware
2. ✅ Calculate a **KV cache** and see why long chats get slower
3. ✅ **Load-test** a model server and use **batching** to nearly double throughput
4. ✅ Build an **eval** and choose a model by quality *and* speed

That's a real inference engineer's toolkit: **measure speed, measure quality, understand the trade-offs.**

*Run the eval with your own questions and share your scoreboard in the comments. We'd love to see which model wins for your use case.*
