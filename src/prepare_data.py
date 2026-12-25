from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/Agriculture_price_dataset.csv")
OUT_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# 1. Load raw data and clean column names
df = pd.read_csv(RAW_PATH)
df.columns = [c.strip() for c in df.columns]
df["Price Date"] = pd.to_datetime(df["Price Date"], errors="coerce")

# 2. Filter strictly to Hubli (Amaragol) - Onion - Puna
puna = df[
    (df["STATE"].astype(str).str.strip().str.lower() == "karnataka")
    & (df["Market Name"].astype(str).str.strip() == "Hubli (Amaragol)")
    & (df["Commodity"].astype(str).str.strip() == "Onion")
    & (df["Variety"].astype(str).str.strip() == "Puna")
].copy()

puna = puna.sort_values("Price Date").reset_index(drop=True)

# 3. Verify 1 row per date (no hidden duplicates)
dups = puna["Price Date"].duplicated().sum()
print(f"Observed Puna rows: {len(puna)} | Duplicate dates: {dups}")
if dups > 0:
    puna = puna.groupby("Price Date", as_index=False).agg(
        Min_Price=("Min_Price", "median"),
        Max_Price=("Max_Price", "median"),
        Modal_Price=("Modal_Price", "median"),
    )

# Keep only the columns we need for forecasting
puna = puna[["Price Date", "Min_Price", "Max_Price", "Modal_Price"]].copy()
puna = puna.rename(columns={"Price Date": "date"})

# 4. Reindex onto a full daily calendar grid
full_dates = pd.date_range(puna["date"].min(), puna["date"].max(), freq="D")
daily = puna.set_index("date").reindex(full_dates)
daily.index.name = "date"
daily = daily.reset_index()

# Mark genuinely observed trading days (1) vs missing/holiday days (0)
daily["is_observed"] = daily["Modal_Price"].notna().astype(int)

# Keep a separate forward-filled column strictly for lag features later
# (so we NEVER evaluate predictions against a fabricated price)
daily["modal_price_ffill"] = daily["Modal_Price"].ffill()

# Print quick sanity report
total_days = len(daily)
obs_days = int(daily["is_observed"].sum())
missing_days = total_days - obs_days

print(f"Full calendar range: {daily['date'].min().date()} to {daily['date'].max().date()} ({total_days} days)")
print(f"Observed days: {obs_days} | Missing days: {missing_days} ({missing_days / total_days * 100:.1f}%)")
print("\nFirst 10 rows:")
print(daily.head(10).to_string(index=False))

# 5. Save processed daily dataset
daily.to_csv(OUT_PATH, index=False)
print(f"\nSaved clean daily dataset to: {OUT_PATH}")