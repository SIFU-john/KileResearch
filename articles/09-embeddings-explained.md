# Embeddings: How AI Turns Words Into Numbers You Can Search

*By Kile Research · Inference for Beginners, Week 3 · Part 1 of 4 · ~7 min read*

---

Type "I can't sign in" into a normal search box, and it looks for those exact words. If your help page says "forgot the login details", the search finds nothing, even though both mean the same thing.

AI search doesn't have this problem. It searches by **meaning**, not by spelling. The trick behind it is called an **embedding**, and it's the foundation of almost every AI app that "knows" about your documents.

This week we move from *how models run* to *building things with them*. Today you'll turn sentences into numbers and build a 50-line search that understands meaning.

## What you need

- Ollama from [Week 1, Part 1](01-run-your-first-llm-locally.md)
- An embedding model (274 MB):
  ```bash
  ollama pull nomic-embed-text
  ```
- Python 3, nothing to install

---

## Step 1: Understand the idea

An **embedding** is a list of numbers that describes what a piece of text *means*.

Think of a map. Every city has coordinates, and cities that are close on the map are close in real life. An embedding model gives every sentence coordinates in a "meaning map". Sentences about cats land near each other. Sentences about passwords land somewhere else.

The difference from a real map is size. A real map has 2 coordinates. Our embedding model uses **768**. Nobody can picture 768 dimensions, but the idea is exactly the same: **close together means similar in meaning**.

To measure "close", we use **cosine similarity**. It compares the *direction* two lists of numbers point in:

- Near **1.0**: very similar meaning
- Near **0**: unrelated

Note that an embedding model is a different kind of model from the chat models we've used. It doesn't write text. It only turns text into numbers.

---

## Step 2: Create the script

Save this as `embed_search.py`:

```python
"""Turn sentences into embeddings, compare them, and search by meaning."""
import json
import math
import sys
import urllib.request

OLLAMA = "http://localhost:11434"
MODEL = "nomic-embed-text"
SENTENCES = [
    "A kitten is sleeping on the rug.",
    "The dog chased a ball across the park.",
    "Our cat naps by the window every afternoon.",
    "How do I reset my email password?",
    "I forgot the login details for my account.",
    "The bank raised interest rates again this month.",
    "We sat on the river bank and watched the boats.",
    "This pasta recipe needs garlic, tomatoes and basil.",
    "Add a pinch of salt before boiling the noodles.",
    "The GPU ran out of memory while loading the model.",
    "Training a neural network needs a lot of compute.",
    "The weather will be sunny and warm tomorrow.",
]


def embed(texts: list) -> list:
    req = urllib.request.Request(OLLAMA + "/api/embed",
                                 data=json.dumps({"model": MODEL, "input": texts}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())["embeddings"]


def cosine(a: list, b: list) -> float:
    # 1.0 = pointing the same way (same meaning), around 0 = unrelated
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


vectors = embed(SENTENCES)
print(f"Each sentence became a list of {len(vectors[0])} numbers.")
print("First 5 numbers of sentence 1:", [round(x, 3) for x in vectors[0][:5]])

query = " ".join(sys.argv[1:]) or "a small cat resting"
q = embed([query])[0]
ranked = sorted(zip(SENTENCES, vectors), key=lambda sv: cosine(q, sv[1]), reverse=True)
print(f"\nSearch: {query!r}")
for sentence, v in ranked[:3]:
    print(f"  {cosine(q, v):.3f}  {sentence}")
print(f"  ...least similar: {cosine(q, ranked[-1][1]):.3f}  {ranked[-1][0]}")
```

Three steps happen here: embed all 12 sentences once, embed the search query, then sort the sentences by how close they are to the query.

---

## Step 3: Run it

```bash
python3 embed_search.py
```

✅ **You should see** something like this (our 2018 Intel i9 test laptop, CPU only, Ollama 0.40.18):

```
Each sentence became a list of 768 numbers.
First 5 numbers of sentence 1: [0.03, 0.036, -0.12, -0.042, -0.014]

Search: 'a small cat resting'
  0.659  A kitten is sleeping on the rug.
  0.630  Our cat naps by the window every afternoon.
  0.430  The weather will be sunny and warm tomorrow.
  ...least similar: 0.257  The bank raised interest rates again this month.
```

The whole run took under a second.

Look at the top result. The query and the sentence share **no words at all**: "small cat resting" versus "kitten sleeping". The model still knows they mean nearly the same thing.

---

## Step 4: Try your own searches

Add any search after the script name:

```bash
python3 embed_search.py "I can't sign in"
python3 embed_search.py "money and loans"
python3 embed_search.py "sitting by the water"
```

✅ **You should see** the right sentences rise to the top. Here are our top results:

- **"I can't sign in"** → *I forgot the login details for my account.* (0.584), then *How do I reset my email password?* (0.564)
- **"money and loans"** → *The bank raised interest rates again this month.* (0.531)
- **"sitting by the water"** → *We sat on the river bank and watched the boats.* (0.647). The money "bank" sentence came **last**, at 0.303.

That last pair is the clever part. Two sentences contain the word "bank", and the model put them in very different places on the meaning map. A keyword search can't tell them apart.

---

## Step 5: Read the scores honestly

Two things to notice:

1. **Scores are relative, not absolute.** Unrelated sentences still scored around 0.25–0.45, not 0. Don't treat 0.5 as "the cut-off for a match". What matters is the **ranking**: the right answer scores clearly higher than the rest.
2. **Close calls happen.** For "money and loans", the second result was the neural network sentence (0.458), only just ahead of the river bank (0.447). Neither is about money. With only 12 sentences, something weakly related always has to come second.

---

## Recap

- An **embedding** is a list of numbers (768 here) that captures what text means.
- Similar meanings get **similar numbers**, which we measure with **cosine similarity**.
- That lets you **search by meaning**, even when no words match, and tell apart words like "bank" from context.
- Embedding models are small (274 MB) and fast: 13 sentences took under a second on a laptop CPU.

## Try this (optional)

- Add 5 sentences about your own hobby to `SENTENCES` and search them.
- `nomic-embed-text` was trained to work best when searches start with `search_query: ` and documents start with `search_document: ` ([model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)). Add those prefixes and see if the rankings change.

**Next up, Part 2:** *Build a Tiny RAG App.* We'll use this exact search to find the right notes, then hand them to a chat model so it can answer questions about things it was never trained on.

*What's the most surprising match you found? Share it in the comments.*
