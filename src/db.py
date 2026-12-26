import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("data/mandi.db")
CSV_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
MARKET = "APMC Hubballi"
VARIETY = "Puna"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                market TEXT NOT NULL,
                variety TEXT NOT NULL,
                date TEXT NOT NULL,
                modal_price REAL,
                is_observed INTEGER NOT NULL DEFAULT 0,
                UNIQUE(market, variety, date)
            )
            """
        )
        conn.commit()


def seed_from_csv() -> int:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing processed CSV: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH, parse_dates=["date"]).sort_values("date")
    rows = [
        (
            MARKET,
            VARIETY,
            d.strftime("%Y-%m-%d"),
            None if pd.isna(p) else float(p),
            0 if pd.isna(p) else 1,
        )
        for d, p in zip(df["date"], df["Modal_Price"])
    ]

    with get_conn() as conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO prices (market, variety, date, modal_price, is_observed)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
    return count


if __name__ == "__main__":
    init_db()
    total = seed_from_csv()
    print(f"SQLite ready at {DB_PATH} | Total rows in prices: {total}")