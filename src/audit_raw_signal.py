from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/Agriculture_price_dataset.csv")
df = pd.read_csv(RAW_PATH)

print("Columns:", list(df.columns))
print(f"Total rows: {len(df):,}")

# Filter Karnataka + Onion
ka_col = [c for c in df.columns if "state" in c.lower()][0]
comm_col = [c for c in df.columns if "comm" in c.lower() or "crop" in c.lower()][0]
mkt_col = [c for c in df.columns if "market" in c.lower()][0]
date_col = [c for c in df.columns if "date" in c.lower()][0]

ka_onion = df[
    df[ka_col].astype(str).str.contains("karnataka", case=False, na=False)
    & df[comm_col].astype(str).str.contains("onion", case=False, na=False)
].copy()

print(f"\nKarnataka Onion rows: {len(ka_onion):,}")
print(f"Date range: {ka_onion[date_col].min()} -> {ka_onion[date_col].max()}")

print("\nTop 10 Karnataka Onion Markets by Row Count:")
print(ka_onion[mkt_col].value_counts().head(10).to_string())

# Check if arrival quantity or min/max price spread exists
for col in df.columns:
    if any(k in col.lower() for k in ["arriv", "qty", "ton", "min", "max"]):
        print(f"Found signal column: '{col}' | Non-null: {ka_onion[col].notna().sum():,}")