
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "household_power_consumption.txt"
OUTPUT_PATH = BASE_DIR / "data"

print("Loading household electricity dataset...")

# Load dataset
df = pd.read_csv(
    DATA_PATH,
    sep=";",
    na_values=["?"],
    low_memory=False
)

print("Original shape:", df.shape)

# Combine Date and Time
df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True,
    errors="coerce"
)

df.drop(columns=["Date", "Time"], inplace=True)
df.dropna(subset=["datetime"], inplace=True)

# Convert columns into numeric format
for col in df.columns:
    if col != "datetime":
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Set datetime as index
df.set_index("datetime", inplace=True)
df.sort_index(inplace=True)

# Handle missing values using time interpolation
df = df.interpolate(method="time").ffill().bfill()

print("Missing values handled.")

# Convert minute-wise data into hourly averages
hourly = df.resample("h").mean()

# Save cleaned hourly dataset
hourly.to_csv(OUTPUT_PATH / "cleaned_hourly_data.csv")

# Feature engineering
data = hourly.copy()

# Previous consumption values
for lag in [1, 2, 3, 24, 168]:
    data[f"power_lag_{lag}"] = (
        data["Global_active_power"].shift(lag)
    )

# Rolling averages using past consumption
data["rolling_mean_3"] = (
    data["Global_active_power"].shift(1).rolling(3).mean()
)

data["rolling_mean_24"] = (
    data["Global_active_power"].shift(1).rolling(24).mean()
)

# Time-based features
data["hour"] = data.index.hour
data["day"] = data.index.day
data["month"] = data.index.month
data["day_of_week"] = data.index.dayofweek
data["is_weekend"] = (data.index.dayofweek >= 5).astype(int)

# Predict NEXT hour's Global Active Power
data["target"] = data["Global_active_power"].shift(-1)

# Remove rows with missing lag/target values
data.dropna(inplace=True)

# Save final ML dataset
data.to_csv(OUTPUT_PATH / "modeling_dataset.csv")

print("\nPreprocessing completed successfully!")
print("Hourly dataset shape:", hourly.shape)
print("Final ML dataset shape:", data.shape)
print("\nFeatures:", data.shape[1] - 1)
print("\nTarget: Next hour Global_active_power")
print("\nFirst five rows:")
print(data.head())

print("\nFiles saved in data folder.")
