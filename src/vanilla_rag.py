import json
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import GROQ_API_KEY

load_dotenv()

DOCS_PATH = Path("docs_tweets.json")


def build_index(docs):
    texts = [d["text"] for d in docs]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",   # you can remove if tweets are French
        max_features=50000,
        ngram_range=(1, 2)
    )
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


def retrieve(docs, vectorizer, X, question, top_k=5, stock=None):
    q = question
    qv = vectorizer.transform([q])
    sims = cosine_similarity(qv, X)[0]

    # filter by stock if provided
    candidates = list(range(len(docs)))
    if stock:
        candidates = [i for i in candidates if docs[i]["meta"].get("stock") == stock]

    ranked = sorted(candidates, key=lambda i: sims[i], reverse=True)[:top_k]
    return [(docs[i], float(sims[i])) for i in ranked]


def ask_groq(question, context, temperature=0.2, top_p=0.9, max_tokens=400):
    llm = Groq(api_key=GROQ_API_KEY)
    system = (
  "You are a finance assistant. Use ONLY the provided context. "
  "Write answers as bullet points. "
  "After each bullet, add (Source #). "
  "If the context does not support a claim, say: 'Not supported by context.'"
)
    user = f"Question: {question}\n\nContext:\n{context}"

    resp = llm.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


def main():
    if not GROQ_API_KEY:
        raise ValueError("Missing GROQ_API_KEY in .env")

    if not DOCS_PATH.exists():
        raise FileNotFoundError("docs_tweets.json not found. Run: python src/ingest_text.py")

    docs = json.loads(DOCS_PATH.read_text(encoding="utf-8"))

    print("Building TF-IDF index...")
    vectorizer, X = build_index(docs)

    stock = input("Optional ticker filter (e.g., TSLA) or Enter: ").strip() or None
    question = input("Your question: ").strip()

    # hyperparameters to test later
    top_k = 5
    temperature = 0.2
    top_p = 0.9
    max_tokens = 400

    hits = retrieve(docs, vectorizer, X, question, top_k=top_k, stock=stock)

    context_blocks = []
    for i, (d, score) in enumerate(hits, start=1):
        m = d["meta"]
        header = f"Source {i} | score={score:.3f} | {m.get('stock')} | {m.get('start_date')}→{m.get('end_date')} | tweets={m.get('tweets_count')}"
        context_blocks.append(header + "\n" + d["text"])

    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "No context."
    answer = ask_groq(question, context, temperature, top_p, max_tokens)

    print("\n================ ANSWER ================\n")
    print(answer)
    print("\n================ SOURCES ===============\n")
    for i, (d, score) in enumerate(hits, start=1):
        m = d["meta"]
        print(f"{i}) score={score:.3f} {m.get('stock')} {m.get('start_date')}→{m.get('end_date')}")


if __name__ == "__main__":
    main()