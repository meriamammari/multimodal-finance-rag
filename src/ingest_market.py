import json
import pandas as pd
from pathlib import Path

from config import YFIN_CSV

OUT_PATH = Path("docs_market.json")

def summarize_series(g, date_col, close_col, vol_col=None):
    g = g.sort_values(date_col).tail(180)
    first = float(g[close_col].iloc[0])
    last = float(g[close_col].iloc[-1])
    pct = (last - first) / first * 100 if first != 0 else 0.0

    min_p = float(g[close_col].min())
    max_p = float(g[close_col].max())
    std_p = float(g[close_col].std()) if len(g) > 1 else 0.0

    text = (
        f"Price trend summary: start={first:.2f}, end={last:.2f}, change={pct:.2f}%. "
        f"min={min_p:.2f}, max={max_p:.2f}, volatility(std)={std_p:.2f}. "
    )

    if vol_col and vol_col in g.columns:
        v_first = float(g[vol_col].iloc[0])
        v_last = float(g[vol_col].iloc[-1])
        v_pct = (v_last - v_first) / v_first * 100 if v_first != 0 else 0.0
        v_avg = float(g[vol_col].mean())
        text += f"Volume: avg={v_avg:.0f}, start={v_first:.0f}, end={v_last:.0f}, change={v_pct:.2f}%."

    return text, str(g[date_col].iloc[0]), str(g[date_col].iloc[-1])


def main():
    df = pd.read_csv(YFIN_CSV)
    df.columns = [c.strip() for c in df.columns]

    date_col = "Date" if "Date" in df.columns else df.columns[0]
    ticker_col = "Ticker" if "Ticker" in df.columns else ("Stock Name" if "Stock Name" in df.columns else None)

    close_col_candidates = ["Close", "Adj Close", "close", "adj_close"]
    close_col = next((c for c in close_col_candidates if c in df.columns), None)

    vol_col = "Volume" if "Volume" in df.columns else None

    if ticker_col is None:
        raise ValueError(f"Could not find ticker column. Columns: {df.columns.tolist()}")
    if close_col is None:
        raise ValueError(f"Could not find close column. Columns: {df.columns.tolist()}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])

    docs = []
    for ticker, g in df.groupby(ticker_col):
        g = g.sort_values(date_col)
        if len(g) < 20:
            continue

        summary, start_date, end_date = summarize_series(g, date_col, close_col, vol_col)
        docs.append({
            "id": f"{ticker}_market",
            "text": f"{ticker}: {summary}",
            "meta": {
                "stock": ticker,
                "start_date": start_date,
                "end_date": end_date,
                "source": "stock_yfinance_data.csv",
                "chart_path": f"charts/{ticker}.png"
            }
        })

    OUT_PATH.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f" Market docs saved to: {OUT_PATH.resolve()} ({len(docs)} docs)")

if __name__ == "__main__":
    main()