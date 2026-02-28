# Multimodal Finance RAG – Tweets Sentiment and Market Data Fusion using TF‑IDF and Groq LLM

## Project Overview

This repository implements a **Multimodal Retrieval‑Augmented Generation (RAG)** system tailored for financial analysis.  
It fuses natural‑language signals from stock‑related tweets with structured historical market data.  
Retrieval is performed with TF‑IDF on both modalities; the retrieved evidence is concatenated and supplied to a Groq LLaMA‑3.1‑8B model, which produces an answer grounded in the data.

## Datasets

- **Stock tweets** – raw messages capturing sentiment, narratives, and market reactions.  
- **Historical market data** – OHLCV records; each day's values are converted into textual summaries (price change, volatility, volume trend).

Both sources are indexed with TF‑IDF and queried in parallel.

## System Architecture

1. **Ingestion**  
   - `ingest_text.py` processes tweets.  
   - `ingest_market.py` reads CSV market data and generates textual summaries.
2. **Indexing**  
   - Separate TF‑IDF indices for tweets and market summaries.
3. **Retrieval & Fusion**  
   - For a given query, retrieve Top‑K documents from each index.  
   - Late fusion: concatenate retrieved tweets and market summaries in the prompt.
4. **Generation**  
   - Prompt passed to Groq LLaMA‑3.1‑8B via the multimodal RAG script (`multimodal_rag.py` or `vanilla_rag.py`).

## Project Structure

```
.
├── app.py
├── docs_market.json
├── docs_tweets.json
├── experiments_results.json
├── README.md
├── requirements.txt
├── charts/
├── chroma_db/
│   └── chroma.sqlite3
├── Data/
│   ├── stock_tweets.csv
│   └── stock_yfinance_data.csv
└── src/
    ├── config.py
    ├── experiments.py
    ├── generate_charts.py
    ├── ingest_market.py
    ├── ingest_text.py
    ├── multimodal_rag.py
    ├── vanilla_rag.py
    └── __pycache__/
```

## Installation

1. Clone the repository.
2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## Running the Pipeline

1. **Ingest data**  
   - Tweets: `python src\ingest_text.py`  
   - Market: `python src\ingest_market.py`
2. **Build indices** – executed within the ingestion scripts or via a separate indexing utility.
3. **Execute retrieval‑generation**  
   - For multimodal RAG: `python src\multimodal_rag.py`  
   - For baseline (text‑only): `python src\vanilla_rag.py`
4. **Analyze results** – use `src\experiments.py` or inspect `experiments_results.json` and generated charts.

## Experiments

- Various Top‑K settings for tweets and market summaries.
- Comparative runs with/without market data fusion.
- Metrics recorded in `experiments_results.json`; visualization via `generate_charts.py`.

## Limitations

- **Data quality** – noisy tweets may degrade retrieval relevance.  
- **Temporal alignment** – ensuring tweets and market summaries correspond to the same trading windows is non‑trivial.  
- **Model constraints** – generation depends on Groq's LLaMA‑3.1‑8B capacity and token limits.  
- **Scalability** – TF‑IDF indices may become large; no distributed retrieval implemented.

## Conclusion

This project demonstrates a structured approach to merging sentiment‑rich social media content with quantitative market data within a RAG framework.  
By transforming market records into text and employing late fusion, the system enables evidence‑based responses from a powerful LLM, offering a foundation for further academic study and practical financial analysis.
