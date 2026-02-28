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
        stop_words="english",   # remove if your tweets are mostly French
        max_features=50000,
        ngram_range=(1, 2)
    )
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


def retrieve(docs, vectorizer, X, question, top_k=5, stock=None):
    qv = vectorizer.transform([question])
    sims = cosine_similarity(qv, X)[0]

    idxs = list(range(len(docs)))
    if stock:
        idxs = [i for i in idxs if docs[i]["meta"].get("stock") == stock]

    ranked = sorted(idxs, key=lambda i: sims[i], reverse=True)[:top_k]
    return [(docs[i], float(sims[i])) for i in ranked]


def build_context_with_limit(hits, max_chars=12000):
    """
    Prevent Groq 413 errors by limiting prompt size.
    max_chars controls how much retrieved text we send to the LLM.
    """
    parts = []
    total = 0
    for i, (d, score) in enumerate(hits, start=1):
        m = d["meta"]
        header = (
            f"Source {i} | score={score:.3f} | {m.get('stock')} | "
            f"{m.get('start_date')}→{m.get('end_date')}\n"
        )
        block = header + d["text"] + "\n\n---\n\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "".join(parts)


def ask_groq(question, context, temperature=0.2, top_p=0.9, max_tokens=400):
    llm = Groq(api_key=GROQ_API_KEY)

    system = (
        "You are a finance assistant. Use ONLY the provided context. "
        "Write answers as bullet points. After each bullet, add (Source #). "
        "If the context does not support a claim, say: 'Not supported by context.'"
    )

    user = f"Question: {question}\n\nContext:\n{context}"

    resp = llm.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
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

    # You can change these later
    question = (
        "Summarize the main themes and concerns in the tweets. "
        "Give bullet points and mention whether sentiment is positive or negative."
    )
    stock = None  # set "TSLA" to restrict

    configs = [
        {"name": "factual_low_temp", "top_k": 3, "temperature": 0.1, "top_p": 0.7, "max_tokens": 250},
        {"name": "balanced",         "top_k": 5, "temperature": 0.3, "top_p": 0.9, "max_tokens": 400},
        {"name": "creative",         "top_k": 7, "temperature": 0.9, "top_p": 0.95, "max_tokens": 500},
    ]

    results = []

    for cfg in configs:
        hits = retrieve(docs, vectorizer, X, question, top_k=cfg["top_k"], stock=stock)

        # limit total context size to avoid 413
        context = build_context_with_limit(hits, max_chars=12000)

        answer = ask_groq(
            question=question,
            context=context,
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            max_tokens=cfg["max_tokens"]
        )

        print(f"\n\n===== {cfg['name']} =====\n{answer}\n")

        results.append({
            "config": cfg,
            "question": question,
            "stock_filter": stock,
            "used_sources": [
                {
                    "stock": h[0]["meta"].get("stock"),
                    "start_date": h[0]["meta"].get("start_date"),
                    "end_date": h[0]["meta"].get("end_date"),
                    "tweets_count": h[0]["meta"].get("tweets_count"),
                    "score": h[1],
                }
                for h in hits
            ],
            "answer": answer,
        })

    Path("experiments_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n Saved: experiments_results.json")


if __name__ == "__main__":
    main()