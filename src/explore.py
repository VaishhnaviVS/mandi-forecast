from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found in data/raw/ — check your folder!")

print(f"Found {len(csv_files)} CSV file(s):")
for f in csv_files:
    print(f"  - {f.name}")

# Load and concatenate all CSVs in data/raw/
dfs = []
for f in csv_files:
    df_part = pd.read_csv(f)
    df_part["source_file"] = f.name
    dfs.append(df_part)

df = pd.concat(dfs, ignore_index=True)

print("\n--- 1. Columns & Shape ---")
print("Shape:", df.shape)
print("Columns:", list(df.columns))

# Strip extra whitespace from column names just in case
df.columns = [c.strip() for c in df.columns]

# Standardize date column
date_col = "Price Date" if "Price Date" in df.columns else df.columns[-1]
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

# Filter to Karnataka only (case-insensitive)
state_col = "STATE" if "STATE" in df.columns else "State"
ka = df[df[state_col].astype(str).str.strip().str.lower() == "karnataka"].copy()

print(f"\n--- 2. Karnataka Summary ---")
print(f"Karnataka rows: {len(ka):,}")
print(f"Date range: {ka[date_col].min().date()} to {ka[date_col].max().date()}")
print("Commodities:", sorted(ka["Commodity"].dropna().unique().tolist()))

# Audit our candidate markets: Bengaluru, Hubballi/Hubli, Kolar
market_col = "Market Name" if "Market Name" in ka.columns else "Market"
pattern = "bangalore|bengaluru|binny|hubli|hubballi|amaragol|kolar"
matches = sorted(
    m for m in ka[market_col].dropna().unique().tolist()
    if pd.Series([m]).str.contains(pattern, case=False, regex=True).iloc[0]
)

print("\n--- 3. Matching Market Names (check for spelling duplicates!) ---")
for m in matches:
    print(f"  - {m}")

# Coverage table for candidate crops in those markets
target_crops = ["Onion", "Tomato", "Potato"]
sub = ka[
    ka[market_col].isin(matches) &
    ka["Commodity"].astype(str).str.strip().isin(target_crops)
].copy()

print("\n--- 4. Coverage & Missing-Date Audit ---")
rows = []
for (market, crop), grp in sub.groupby([market_col, "Commodity"]):
    dates = grp[date_col].dropna().sort_values().unique()
    if len(dates) == 0:
        continue
    min_d, max_d = dates[0], dates[-1]
    total_calendar_days = (max_d - min_d).days + 1
    observed_days = len(dates)
    missing_days = total_calendar_days - observed_days
    missing_pct = (missing_days / total_calendar_days) * 100
    modal_col = "Modal_Price"
    zero_prices = (pd.to_numeric(grp[modal_col], errors="coerce") <= 0).sum()
    rows.append({
        "market": market,
        "crop": crop,
        "rows": len(grp),
        "observed_days": observed_days,
        "missing_pct": round(missing_pct, 1),
        "zero_prices": int(zero_prices),
        "min_date": min_d.date(),
        "max_date": max_d.date(),
    })

audit_df = pd.DataFrame(rows).sort_values(["crop", "observed_days"], ascending=[True, False])
print(audit_df.to_string(index=False))

# Investigate multiple records per date

hubli_onion = ka[
    (ka[market_col] == "Hubli (Amaragol)") &
    (ka["Commodity"] == "Onion")
].copy()

print("\n--- Variety Analysis: Hubli Onion ---")

print("\nAvailable Varieties:")
print(hubli_onion["Variety"].value_counts())

print("\nAvailable Grades:")
print(hubli_onion["Grade"].value_counts())

print("\nRecords per Date:")
print(
    hubli_onion.groupby(date_col)
    .size()
    .value_counts()
    .sort_index()
)

print("\nSample Multiple Records:")
print(
    hubli_onion[
        hubli_onion.duplicated(subset=[date_col], keep=False)
    ][[date_col, "Variety", "Grade", "Modal_Price"]]
    .sort_values(date_col)
    .head(20)
)

print("\n--- Variety-wise Coverage ---")

variety_summary = (
    hubli_onion.groupby("Variety")
    .agg(
        total_records=("Modal_Price", "count"),
        unique_dates=(date_col, "nunique"),
        first_date=(date_col, "min"),
        last_date=(date_col, "max"),
        missing_prices=("Modal_Price", lambda x: x.isna().sum())
    )
)

print(variety_summary)

print("\n--- Detailed Variety Analysis ---")

for variety in ["Puna", "Telagi", "Local"]:

    temp = hubli_onion[
        hubli_onion["Variety"] == variety
    ].copy()

    temp = temp.sort_values(date_col)

    # Calculate calendar coverage
    total_days = (
        temp[date_col].max() - temp[date_col].min()
    ).days + 1

    observed_days = temp[date_col].nunique()

    missing_pct = (
        (total_days - observed_days) / total_days
    ) * 100

    print(f"\nVariety: {variety}")
    print("Total records:", len(temp))
    print("Observed dates:", observed_days)
    print("Calendar days:", total_days)
    print("Non-observed calendar days (%):", round(missing_pct, 2))

    # Check price behaviour
    print("\nPrice Statistics:")
    print(temp["Modal_Price"].describe())

    # Check date gaps
    date_gaps = temp[date_col].diff().dt.days

    print("\nDate Gap Distribution:")
    print(date_gaps.value_counts().sort_index().head(10))

    print("\nInvalid Prices:", (temp["Modal_Price"] <= 0).sum())

