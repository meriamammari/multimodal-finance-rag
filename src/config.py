import os
from dotenv import load_dotenv


load_dotenv()

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "Data")  # NOTE: your folder is "Data" (capital D)

CHROMA_DIR = os.path.join(ROOT, "chroma_db")

TWEETS_CSV = os.path.join(DATA_DIR, "stock_tweets.csv")
YFIN_CSV = os.path.join(DATA_DIR, "stock_yfinance_data.csv")

COL_TWEETS = "tweets"

TEXT_EMB_MODEL = "all-MiniLM-L6-v2"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")