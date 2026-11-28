# Case Study: Tuning Your Notes Assistant With Real Measurements

*By Kile Research · Inference for Beginners, Week 3 · Part 4 of 4 · ~8 min read*

---

On Tuesday we built a notes assistant, and it got every question right. Then we swapped in a smaller model and it said the shop opens at 7 am on Saturday. It doesn't.

So which settings should a real assistant use? A bigger model or a smaller one? Three notes in the prompt, or more? "More context is always better" sounds sensible. Is it true?

Today we stop guessing and **measure**. This is the engineer's habit that ties the whole series together: **change one thing at a time, and measure quality and speed together.**

## What you need

- Everything from [Part 2](10-tiny-rag.md): `rag_notes.py` in the same folder, plus `nomic-embed-text` and `qwen2.5:1.5b`
- `qwen2.5:0.5b` from Week 1 (no new downloads)
- Python 3, nothing to install
- About 1 minute of running time

---

## Step 1: Decide what to measure

We'll change two settings:

- **The model:** `qwen2.5:0.5b` (fast, small) vs `qwen2.5:1.5b` (slower, bigger)
- **Notes per question (`k`):** 1, 3 or 6

That's 2 × 3 = 6 combinations. For each one we record:

- **Score:** correct answers out of 10, checked the same way as our [Week 2 mini-eval](08-your-first-mini-eval.md)
- **Prompt tokens:** how much text the model has to read ([Week 1, Part 2](02-tokens-explained.md))
- **Seconds per answer:** how long a user waits

One question has no answer in the notes ("Do you sell gift cards?"). The only correct reply is "I don't know".

---

## Step 2: Create the script

Save this as `rag_eval.py`, in the same folder as `rag_notes.py`:

```python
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
```

Notice the first line: we **import** Tuesday's app instead of copying it. We're testing the real thing, not a lookalike.

---

## Step 3: Run it

```bash
python3 rag_eval.py
```

✅ **You should see** something like this (2018 Intel i9 test laptop, CPU only, Ollama 0.40.18):

```
model          notes  score  prompt tokens  sec/answer
qwen2.5:0.5b       1   9/10             95        0.68
qwen2.5:0.5b       3   6/10            136        0.79
qwen2.5:0.5b       6   6/10            200        0.71
qwen2.5:1.5b       1  10/10             95        1.00
qwen2.5:1.5b       3  10/10            136        1.27
qwen2.5:1.5b       6  10/10            200        1.37

Wrong answers:
  [qwen2.5:0.5b, 1 notes] Where can I find the Wi-Fi password? -> 'You can find the Wi-Fi password at every shop, as the notes indicate.'
  [qwen2.5:0.5b, 3 notes] What time does the Elm Street shop open on Saturday? -> 'The Elm Street shop opens at 7 am on Saturday.'
  [qwen2.5:0.5b, 3 notes] What discount do staff get on beans? -> 'Staff get a 30% discount on beans.'
  [qwen2.5:0.5b, 3 notes] How many days do I have to return a bag of beans? -> "I don't know."
  ...
```

We ran it three times. **The scores were identical every time.** The timings moved around: 0.5–0.8 s per answer for the small model and 0.8–1.4 s for the bigger one.

---

## Step 4: Read the results

**1. The bigger model was perfect at every setting.** 10/10 with 1, 3 or 6 notes, in all three runs.

**2. For the small model, more notes made things *worse*.** 9/10 with one note, 6/10 with three or six. That's the opposite of "more context is better".

**3. Search wasn't the problem.** We checked: for all 9 answerable questions, the right note was ranked **first**. Every mistake was the model **misreading** notes it already had.

Look at *how* the small model failed:

- **Mixing up details:** "30% discount on beans". The note says 30% on *drinks*, 15% on *beans*.
- **Mixing up days:** "7 am on Saturday". 7 am is the *weekday* time.
- **Giving up wrongly:** "I don't know" about refunds, with the refund note right there.
- **Being vague:** "at every shop" for the Wi-Fi password, instead of "on the receipt".

The extra notes act as **distractors**. A small model has more chances to grab the wrong number.

**4. More notes cost tokens.** The prompt grew from 95 to 200 tokens as notes went from 1 to 6. At this tiny size the timing difference was lost in the noise. But with real documents, notes are paragraphs, not sentences. Remember [Week 2](06-kv-cache-explained.md): a longer prompt means more to read and a bigger KV cache.

---

## Step 5: Make the decision

The engineer's rule from Week 2 still applies: **the fastest setup that's good enough wins.** Here, that's:

> **qwen2.5:1.5b with 3 notes.**

Why not 1 note? It scored the same 10/10. But in our test the right note was always ranked first, and that won't always be true with messy real-world documents. Three notes give a safety margin if search ranks the right note second. That costs about 40 extra prompt tokens.

Why not the small model? It's roughly 1.5× faster. But it gave wrong answers to 4 out of 10 questions with 3 notes, and wrong answers that *sound* confident are the worst kind for an assistant.

One honest warning, as always: **10 questions is a quick check, not proof.** Before trusting an assistant with real users, test it with many more questions, written by people who'll actually use it.

---

## Recap

- **Change one setting at a time** and measure **quality and speed** together.
- **More context isn't always better.** Extra notes distracted the small model.
- **Check where failures come from.** Here, search was perfect and every error was misreading.
- Pick the **fastest setup that's good enough**, with a safety margin for real-world mess.

## Try this (optional)

- Add `"qwen2.5:0.5b-instruct-fp16"` to `MODELS`. Does the 16-bit version of the small model misread less than the 4-bit one ([Week 1, Part 4](04-quantization-explained.md))?
- Write 5 harder questions of your own, like "Is soy milk cheaper than oat milk?", that need two notes to answer.

---

## Week 3 recap: what you can do now

1. ✅ Turn text into **embeddings** and search by meaning
2. ✅ Build a **RAG** app that answers from your own notes
3. ✅ Give a model **tools** safely, and see why it needs them
4. ✅ **Tune** an AI app with measurements instead of guesses

You've gone from running a model to building, testing and tuning a real AI app on your own laptop.

*What setting won for your notes? Share your scoreboard in the comments.*
