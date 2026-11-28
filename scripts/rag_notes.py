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
