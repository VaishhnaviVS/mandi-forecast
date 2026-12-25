import glob
from pathlib import Path
import pandas as pd

# 1. Kaggle training Bengaluru series
k = pd.read_csv(Path("data/raw/Agriculture_price_dataset.csv"))
k["date"] = pd.to_datetime(k["Price Date"], format="mixed", dayfirst=True)
k_blr = k[
    k["STATE"].astype(str).str.contains("karnataka", case=False, na=False)
    & k["Commodity"].astype(str).str.contains("onion", case=False, na=False)
    & k["Market Name"].astype(str).str.contains("bangalore", case=False, na=False)
].copy()

print("=== KAGGLE (TRAIN) BENGALURU ===")
print("Markets:  ", k_blr["Market Name"].unique())
print("Varieties:", k_blr["Variety"].value_counts().to_dict())
print(f"Rows: {len(k_blr)} | Dates: {k_blr['date'].min().date()} -> {k_blr['date'].max().date()}")
print(f"Modal_Price (Rs/q) | min={k_blr['Modal_Price'].min():.0f}, median={k_blr['Modal_Price'].median():.0f}, max={k_blr['Modal_Price'].max():.0f}")

# 2. Agmarknet 2.0 holdout Bengaluru series
records = []
for f in sorted(glob.glob("data/raw/Date_wise_Prices_for_Specified_Commodity_*.csv")):
    current_market = None
    with open(f, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("Market Name"):
                current_market = line.split(":", 1)[1].strip()
                continue
            if line.startswith(("Date Wise", "Commodity", "Arrival Date")):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6 or current_market is None:
                continue
            if "bengaluru" in current_market.lower() or "bangalore" in current_market.lower():
                records.append({
                    "market": current_market,
                    "date": pd.to_datetime(parts[0], format="%d/%m/%Y", errors="coerce"),
                    "variety": parts[2],
                    "Modal_Price": pd.to_numeric(parts[5], errors="coerce"),
                })

h_blr = pd.DataFrame(records).dropna(subset=["date", "Modal_Price"])
print("\n=== AGMARKNET 2.0 (HOLDOUT) BENGALURU ===")
print("Markets:  ", h_blr["market"].unique())
print("Varieties:", h_blr["variety"].value_counts().to_dict())
print(f"Rows: {len(h_blr)} | Dates: {h_blr['date'].min().date()} -> {h_blr['date'].max().date()}")
print(f"Modal_Price (Rs/q) | min={h_blr['Modal_Price'].min():.0f}, median={h_blr['Modal_Price'].median():.0f}, max={h_blr['Modal_Price'].max():.0f}")