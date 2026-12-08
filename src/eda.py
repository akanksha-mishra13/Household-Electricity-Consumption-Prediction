
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_hourly_data.csv"
GRAPH_DIR = BASE_DIR / "graphs"

GRAPH_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, parse_dates=["datetime"], index_col="datetime")

sns.set_theme(style="whitegrid")

print("Generating EDA graphs...")

# 1. Electricity consumption over time
plt.figure(figsize=(14, 5))
plt.plot(df.index, df["Global_active_power"], linewidth=0.6)
plt.title("Household Electricity Consumption Over Time")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "consumption_over_time.png")
plt.close()

# 2. Hourly electricity usage profile
hourly = df.groupby(df.index.hour)["Global_active_power"].mean()

plt.figure(figsize=(10, 5))
hourly.plot(kind="bar")
plt.title("Average Hourly Electricity Usage")
plt.xlabel("Hour of Day")
plt.ylabel("Average Global Active Power (kW)")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "hourly_usage.png")
plt.close()

# 3. Monthly electricity consumption
monthly = df.groupby(df.index.month)["Global_active_power"].mean()

plt.figure(figsize=(10, 5))
monthly.plot(kind="bar")
plt.title("Monthly Electricity Consumption")
plt.xlabel("Month")
plt.ylabel("Average Global Active Power (kW)")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "monthly_usage.png")
plt.close()

# 4. Correlation heatmap
plt.figure(figsize=(11, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "correlation_heatmap.png")
plt.close()

print("EDA completed!")
print("All graphs saved in graphs folder.")
