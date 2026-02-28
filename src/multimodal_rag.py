import json
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import GROQ_API_KEY

load_dotenv()

TWEETS_PATH = Path("docs_tweets.json")
MARKET_PATH = Path("docs_market.json")


def build_index(docs):
    texts = [d["text"] for d in docs]
    vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=50000, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    return vec, X


def retrieve(docs, vec, X, query, top_k=3, stock=None):
    qv = vec.transform([query])
    sims = cosine_similarity(qv, X)[0]

    idxs = list(range(len(docs)))
    if stock:
        idxs = [i for i in idxs if docs[i]["meta"].get("stock") == stock]

    ranked = sorted(idxs, key=lambda i: sims[i], reverse=True)[:top_k]
    return [(docs[i], float(sims[i])) for i in ranked]


def ask_groq(question, tweets_ctx, market_ctx, temperature=0.2, top_p=0.9, max_tokens=500):
    llm = Groq(api_key=GROQ_API_KEY)
    system = (
        "You are a finance assistant. You receive TWO modalities:\n"
        "A) Social media text (tweets)\n"
        "B) Market chart-derived summary (computed from price chart)\n"
        "Answer using BOTH when possible. If a claim is not supported, say 'Not supported by context'.\n"
        "Output:\n"
        "1) Answer (bullets)\n"
        "2) Evidence: list which sources you used (Tweets / Market)\n"
        "3) If conflict exists between tweets and market summary, mention it.\n"
    )

    user = (
        f"Question: {question}\n\n"
        f"=== Tweets Context ===\n{tweets_ctx}\n\n"
        f"=== Market (Chart-derived) Context ===\n{market_ctx}\n"
    )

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

    if not TWEETS_PATH.exists():
        raise FileNotFoundError("docs_tweets.json missing. Run python src/ingest_text.py")
    if not MARKET_PATH.exists():
        raise FileNotFoundError("docs_market.json missing. Run python src/ingest_market.py")
    if not Path("charts").exists():
        print("⚠️ charts/ folder missing. Run python src/generate_charts.py")

    tweets_docs = json.loads(TWEETS_PATH.read_text(encoding="utf-8"))
    market_docs = json.loads(MARKET_PATH.read_text(encoding="utf-8"))

    tweets_vec, tweets_X = build_index(tweets_docs)
    market_vec, market_X = build_index(market_docs)

    stock = input("Ticker filter (e.g., TSLA) or Enter: ").strip() or None
    question = input("Your question: ").strip()

    tweets_hits = retrieve(tweets_docs, tweets_vec, tweets_X, question, top_k=5, stock=stock)
    market_hits = retrieve(market_docs, market_vec, market_X, question, top_k=2, stock=stock)

    tweets_ctx = "\n\n---\n\n".join(
        [f"TweetSource {i} score={s:.3f}\n{d['text']}" for i, (d, s) in enumerate(tweets_hits, start=1)]
    )[:12000]

    market_ctx = "\n\n---\n\n".join(
        [f"MarketSource {i} score={s:.3f} chart={d['meta'].get('chart_path')}\n{d['text']}"
         for i, (d, s) in enumerate(market_hits, start=1)]
    )[:6000]

    answer = ask_groq(question, tweets_ctx, market_ctx, temperature=0.3, top_p=0.9, max_tokens=600)
    print("\n================ MULTIMODAL ANSWER ================\n")
    print(answer)

    print("\n================ CHART FILES ================\n")
    for i, (d, s) in enumerate(market_hits, start=1):
        print(f"{i}) {d['meta'].get('stock')} chart -> {d['meta'].get('chart_path')}")

if __name__ == "__main__":
    main()