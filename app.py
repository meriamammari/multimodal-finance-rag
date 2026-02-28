import json
from pathlib import Path

import streamlit as st
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import GROQ_API_KEY

TWEETS_PATH = Path("docs_tweets.json")
MARKET_PATH = Path("docs_market.json")
CHARTS_DIR = Path("charts")


# ---------- Helpers ----------
@st.cache_data
def load_docs():
    tweets_docs = json.loads(TWEETS_PATH.read_text(encoding="utf-8"))
    market_docs = json.loads(MARKET_PATH.read_text(encoding="utf-8"))
    return tweets_docs, market_docs


@st.cache_resource
def build_index(docs):
    texts = [d["text"] for d in docs]
    vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=50000, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    return vec, X


def retrieve(docs, vec, X, query, top_k=5, stock=None):
    qv = vec.transform([query])
    sims = cosine_similarity(qv, X)[0]

    idxs = list(range(len(docs)))
    if stock:
        idxs = [i for i in idxs if docs[i]["meta"].get("stock") == stock]

    ranked = sorted(idxs, key=lambda i: sims[i], reverse=True)[:top_k]
    return [(docs[i], float(sims[i])) for i in ranked]


def ask_groq(question, tweets_ctx, market_ctx, temperature=0.3, top_p=0.9, max_tokens=600):
    if not GROQ_API_KEY:
        raise ValueError("Missing GROQ_API_KEY in .env")

    llm = Groq(api_key=GROQ_API_KEY)

    system = (
        "You are a finance assistant. You receive TWO modalities:\n"
        "A) Social media text (tweets)\n"
        "B) Market chart-derived summary (computed from price chart)\n"
        "Use BOTH when possible. If a claim is not supported, say 'Not supported by context'.\n"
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


# ---------- UI ----------
st.set_page_config(page_title="Multimodal Finance RAG", layout="wide")
st.title("📈 Multimodal Finance RAG (Tweets + Market Chart Summary)")

if not TWEETS_PATH.exists() or not MARKET_PATH.exists():
    st.error("Missing docs files. Run:\n- python src/ingest_text.py\n- python src/generate_charts.py\n- python src/ingest_market.py")
    st.stop()

tweets_docs, market_docs = load_docs()

# Build indexes once
tweets_vec, tweets_X = build_index(tweets_docs)
market_vec, market_X = build_index(market_docs)

all_tickers = sorted(list({d["meta"].get("stock") for d in market_docs if d.get("meta")}))

with st.sidebar:
    st.header(" Controls")
    ticker = st.selectbox("Ticker", options=["(All)"] + all_tickers, index=0)
    ticker_filter = None if ticker == "(All)" else ticker

    top_k_tweets = st.slider("Top-K Tweets", 1, 10, 5)
    top_k_market = st.slider("Top-K Market", 1, 5, 2)

    st.subheader("Groq generation")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.05)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
    max_tokens = st.slider("Max tokens", 100, 1500, 600, 50)

question = st.text_area(
    "Your question",
    value="Do the tweets sentiment align with the actual market trend? Explain using evidence.",
    height=90,
)

colA, colB = st.columns([2, 1])

run = st.button("Run Multimodal RAG")

if run:
    with st.spinner("Retrieving & generating..."):
        tweets_hits = retrieve(tweets_docs, tweets_vec, tweets_X, question, top_k=top_k_tweets, stock=ticker_filter)
        market_hits = retrieve(market_docs, market_vec, market_X, question, top_k=top_k_market, stock=ticker_filter)

        tweets_ctx = "\n\n---\n\n".join(
            [f"TweetSource {i} score={s:.3f}\n{d['text']}" for i, (d, s) in enumerate(tweets_hits, start=1)]
        )[:12000]

        market_ctx = "\n\n---\n\n".join(
            [f"MarketSource {i} score={s:.3f} chart={d['meta'].get('chart_path')}\n{d['text']}"
             for i, (d, s) in enumerate(market_hits, start=1)]
        )[:6000]

        try:
            answer = ask_groq(question, tweets_ctx, market_ctx, temperature, top_p, max_tokens)
        except Exception as e:
            st.error(f"Groq error: {e}")
            st.stop()

    with colA:
        st.subheader(" Answer")
        st.write(answer)

        st.subheader(" Sources")
        st.markdown("**Tweets Sources:**")
        for i, (d, s) in enumerate(tweets_hits, start=1):
            meta = d.get("meta", {})
            st.write(f"{i}) score={s:.3f} stock={meta.get('stock')} date={meta.get('start_date','?')} → {meta.get('end_date','?')}")
            st.caption(d["text"][:400] + ("..." if len(d["text"]) > 400 else ""))

        st.markdown("**Market Sources:**")
        for i, (d, s) in enumerate(market_hits, start=1):
            meta = d.get("meta", {})
            st.write(f"{i}) score={s:.3f} stock={meta.get('stock')} {meta.get('start_date')} → {meta.get('end_date')}")
            st.caption(d["text"])

    with colB:
        st.subheader("🖼️ Charts")
        if market_hits:
            for d, s in [x for x in market_hits]:
                chart_path = d["meta"].get("chart_path")
                if chart_path:
                    p = Path(chart_path)
                    if p.exists():
                        st.image(str(p), caption=f"{d['meta'].get('stock')} ({p.name})", use_container_width=True)
                    else:
                        st.warning(f"Missing chart file: {chart_path}")
        else:
            st.info("No market source returned.")