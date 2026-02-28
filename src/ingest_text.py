import json
import pandas as pd
from pathlib import Path

from config import TWEETS_CSV

TWEETS_PER_DOC = 10
OUT_PATH = Path("docs_tweets.json")


def main():
    df = pd.read_csv(TWEETS_CSV)
    df.columns = [c.strip() for c in df.columns]

    date_col = "Date"
    tweet_col = "Tweet"
    stock_col = "Stock Name"
    company_col = "Company Name"

    for c in [date_col, tweet_col, stock_col, company_col]:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}'. Found: {df.columns.tolist()}")

    df[tweet_col] = df[tweet_col].astype(str).str.replace("\n", " ").str.strip()
    df = df[df[tweet_col].str.len() > 0]

    docs = []
    for stock, g in df.groupby(stock_col):
        g = g.sort_values(date_col)
        rows = g[[date_col, tweet_col, company_col]].to_dict("records")

        for i in range(0, len(rows), TWEETS_PER_DOC):
            batch = rows[i:i + TWEETS_PER_DOC]
            text = "\n".join([f"[{r[date_col]}] {r[tweet_col]}" for r in batch])
            meta = {
                "stock": stock,
                "company": batch[0][company_col],
                "start_date": str(batch[0][date_col]),
                "end_date": str(batch[-1][date_col]),
                "tweets_count": len(batch),
                "source": "stock_tweets.csv",
            }
            docs.append({"id": f"{stock}_{i}", "text": text, "meta": meta})

    OUT_PATH.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f" Built {len(docs)} docs and saved to {OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()