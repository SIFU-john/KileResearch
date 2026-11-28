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
