import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from config import YFIN_CSV

OUT_DIR = Path("charts")
OUT_DIR.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(YFIN_CSV)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    for ticker, g in df.groupby("Stock Name"):
        g = g.tail(180)

        if len(g) < 20:
            continue

        plt.figure()
        plt.plot(g["Date"], g["Close"])
        plt.title(f"{ticker} Close Price")
        plt.xlabel("Date")
        plt.ylabel("Close")
        plt.xticks(rotation=45)
        plt.tight_layout()

        out_path = OUT_DIR / f"{ticker}.png"
        plt.savefig(out_path)
        plt.close()

    print(" Charts generated in /charts")

if __name__ == "__main__":
    main()