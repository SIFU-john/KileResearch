# Build a Tiny RAG App: Let a Local Model Answer From Your Own Notes

*By Kile Research · Inference for Beginners, Week 3 · Part 2 of 4 · ~8 min read*

---

Ask a chat model about your company's opening hours, your team's holiday policy, or last week's meeting, and it has no idea. Those facts were never in its training data.

You could retrain the model, but that's slow and expensive. There's a much simpler trick that most real AI assistants use: **find the right notes first, then paste them into the prompt**. That's called **RAG**, and today you'll build one in about 75 lines of Python.

## What you need

- Ollama with two models:
  ```bash
  ollama pull nomic-embed-text   # 274 MB, from Part 1
  ollama pull qwen2.5:1.5b       # 986 MB, from Week 2, Part 4
  ```
- Python 3, nothing to install
- The idea of embeddings from [Part 1](09-embeddings-explained.md)

---

## Step 1: Understand the idea

**RAG** stands for **Retrieval-Augmented Generation**. In plain words: *search first, then answer*.

1. **Retrieve:** turn the question into an embedding and find the notes closest to it in meaning (exactly what we built in Part 1).
2. **Augment:** paste those notes into the prompt, with an instruction to use only them.
3. **Generate:** the chat model writes an answer from the notes.

An analogy: it's an open-book exam. The model doesn't need to have memorised the answer. It needs to read the right page.

We'll use notes about **Brightleaf Coffee**, a company we made up. That way we know for certain the model can't already know the answers.

---

## Step 2: Create the script

Save this as `rag_notes.py`:

```python
"""A tiny RAG app: find the most relevant notes, then let a local model answer from them."""
import json
import math
import sys
import urllib.request

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:1.5b"
TOP_K = 3

# Notes for a made-up company, so the model can't already know the answers
NOTES = [
    "Brightleaf Coffee was founded in 2019 by Ana Ruiz in Portland.",
    "The Elm Street shop opens at 7 am on weekdays and 9 am on weekends.",
    "The Harbor Road shop is closed on Mondays for deep cleaning.",
    "Our house espresso blend is called Night Owl. It mixes Colombian and Ethiopian beans.",
    "Loyalty card: buy 9 drinks and the 10th is free.",
    "Oat milk and almond milk are free. Soy milk costs 50 cents extra.",
    "Staff get a 30% discount on drinks and 15% on beans.",
    "The Wi-Fi password at every shop is printed on the bottom of the receipt.",
    "Refunds on bags of beans are accepted within 14 days with a receipt.",
    "Brightleaf roasts its beans every Tuesday and Thursday at the Harbor Road shop.",
]


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def embed(texts: list) -> list:
    return post("/api/embed", {"model": EMBED_MODEL, "input": texts})["embeddings"]


def cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def ask(prompt: str) -> str:
    r = post("/api/generate", {"model": CHAT_MODEL, "prompt": prompt, "stream": False,
                               "options": {"temperature": 0, "num_predict": 80}})
    return r["response"].strip()


def retrieve(question: str, note_vectors: list, k: int = TOP_K) -> list:
    q = embed([question])[0]
    scored = sorted(range(len(NOTES)), key=lambda i: cosine(q, note_vectors[i]), reverse=True)
    return scored[:k]


def rag_prompt(question: str, note_ids: list) -> str:
    context = "\n".join(f"Note {i + 1}: {NOTES[i]}" for i in note_ids)
    return ("Answer the question in one short sentence, using ONLY the notes below. "
            "If the notes don't contain the answer, say \"I don't know.\"\n\n"
            f"Notes:\n{context}\n\nQuestion: {question}\nAnswer:")


if __name__ == "__main__":
    note_vectors = embed(NOTES)  # step 1: embed every note once, up front
    questions = sys.argv[1:] or [
        "What time does the Elm Street shop open on Saturday?",
        "How much extra is soy milk?",
        "Who started Brightleaf Coffee?",
        "Do you sell gift cards?",
    ]
    for question in questions:
        print(f"\nQ: {question}")
        print(f"  Without notes: {ask(question)[:150]!r}")
        ids = retrieve(question, note_vectors)  # step 2: find the most relevant notes
        print(f"  Notes found:   {[i + 1 for i in ids]}")
        print(f"  With notes:    {ask(rag_prompt(question, ids))[:150]!r}")  # step 3: answer
```

Two details matter:

- **`TOP_K = 3`:** we paste the 3 closest notes, not all of them. Real apps can have millions of notes, far too many for one prompt (remember context windows from [Week 1, Part 2](02-tokens-explained.md)).
- **The "I don't know" rule:** without it, a model that can't find the answer tends to guess.

---

## Step 3: Run it

```bash
python3 rag_notes.py
```

✅ **You should see** something like this (2018 Intel i9 test laptop, CPU only, Ollama 0.40.18, trimmed):

```
Q: What time does the Elm Street shop open on Saturday?
  Without notes: "I'm sorry, but I don't have any specific information about the Elm Street shop opening time on Saturday. ..."
  Notes found:   [2, 3, 10]
  With notes:    'The Elm Street shop opens at 9 am on Saturdays.'

Q: How much extra is soy milk?
  Without notes: 'Sorry, I don\'t quite understand what you mean by "extra soy milk". ...'
  Notes found:   [6, 7, 4]
  With notes:    'Soy milk costs 50 cents extra.'

Q: Who started Brightleaf Coffee?
  Without notes: "I'm sorry, but I can't answer this question. ..."
  Notes found:   [1, 10, 4]
  With notes:    'Ana Ruiz started Brightleaf Coffee in 2019 in Portland.'

Q: Do you sell gift cards?
  Without notes: "I'm sorry, but as an AI assistant, I don't have the ability to sell gift cards. ..."
  Notes found:   [5, 2, 7]
  With notes:    "I don't know."
```

The 4 questions took 10–13 seconds in total across our runs.

---

## Step 4: Read the results

**1. Retrieval found the right note every time.** For each question, the note with the answer came **first** in "Notes found". Part 1's meaning search did its job.

**2. With notes, every answer was correct.** Note that "Saturday" never appears in the notes. The model worked out that Saturday counts as a weekend.

**3. It said "I don't know" when it should.** Gift cards aren't in the notes, so the honest answer is "I don't know". That's exactly what we want, and it's thanks to the rule in our prompt.

**4. Without notes, this model refused rather than making things up.** That's the safe failure. Other models, as we saw in Week 1, will confidently invent an answer instead. Either way, it can't *help* you without the notes.

---

## Step 5: One warning before you trust it

Change `CHAT_MODEL` to `"qwen2.5:0.5b"` and run the script again. In our test, retrieval found the same correct note, but the smaller model answered:

```
With notes:    'The Elm Street shop opens at 7 am on Saturday.'
```

That's **wrong**: 7 am is the weekday time. The right page was open in front of it, and it still misread it.

**RAG has two parts that can each fail: finding the right notes, and reading them correctly.** In Part 4, we'll measure both.

---

## Recap

- **RAG = search first, then answer.** Retrieve the closest notes, paste them into the prompt, let the model answer.
- It lets a model answer about **your** data without retraining.
- Keep only the **top few** notes to fit the context window.
- Tell the model to say **"I don't know"** when the notes don't help.
- Finding the right note doesn't guarantee a right answer. **Smaller models misread more.**

## Try this (optional)

- Ask your own questions: `python3 rag_notes.py "Is the Harbor Road shop open on Monday?"`
- Replace `NOTES` with 10 facts about your own team or hobby.

**Next up, Part 3:** *Tool Calling.* RAG gives a model facts. Next we'll give it a calculator, and see what happens to its maths.

*What did you load into your notes? Tell us in the comments.*
