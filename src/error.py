from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = Path("data/processed/hubli_onion_puna_daily.csv")
HORIZON = 7

df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

# Calculate the 7-calendar-day rolling mean prediction and actual future target
df["target_price"] = df["Modal_Price"].shift(-HORIZON)
df["pred_roll7"] = df["modal_price_ffill"].rolling(window=7, min_periods=7).mean()
df["abs_error"] = (df["target_price"] - df["pred_roll7"]).abs()

# Keep only genuinely observed target dates for plotting error spikes
obs = df[df["Modal_Price"].notna()].copy()
high_err = df[df["abs_error"] > 600].copy()  # Flag days where error > ₹600/quintal

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

# Top plot: Actual observed Puna prices
ax1.plot(obs["date"], obs["Modal_Price"], marker=".", markersize=3, linewidth=1, label="Observed Modal Price")
ax1.set_title("Hubli Onion (Puna) - Observed Prices vs. 7-Calendar-Day Rolling Mean Errors")
ax1.set_ylabel("Price (₹ / Quintal)")
ax1.grid(True, alpha=0.3)
ax1.legend()

# Bottom plot: Absolute error of the 7-calendar-day rolling mean
valid_err = df.dropna(subset=["abs_error"])
ax2.plot(valid_err["date"], valid_err["abs_error"], color="tab:red", linewidth=1, label="Absolute Error (₹/q)")
ax2.axhline(346.21, color="black", linestyle="--", linewidth=1, label="Avg MAE (₹346.21)")
ax2.set_ylabel("Abs Error (₹ / Quintal)")
ax2.set_xlabel("Prediction Origin Date")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()

print(f"Days with error > ₹600/quintal: {len(high_err)}")
print(high_err[["date", "Modal_Price", "pred_roll7", "target_price", "abs_error"]].head(10).to_string(index=False))