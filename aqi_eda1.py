import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ========================
# Config
# ========================
DATA_FILE = "combined_with_aqi_change.xlsx"
EDA_DIR = "EDA"
os.makedirs(EDA_DIR, exist_ok=True)

# ========================
# Load dataset
# ========================
df = pd.read_excel(DATA_FILE)

# ========================
# 1. Data Summary
# ========================
summary_file = os.path.join(EDA_DIR, "EDA_Summary.txt")
with open(summary_file, "w", encoding="utf-8") as f:
    f.write("BASIC DATA INFO:\n")
    f.write(str(df.info()) + "\n\n")

    f.write("MISSING VALUES:\n")
    f.write(str(df.isnull().sum()) + "\n\n")

    f.write("DESCRIPTIVE STATS:\n")
    f.write(str(df.describe()) + "\n\n")

    if "aqi" in df.columns:
        corr_aqi = df.corr(numeric_only=True)["aqi"].sort_values(ascending=False)
        f.write("CORRELATION WITH AQI:\n")
        f.write(str(corr_aqi) + "\n\n")

# ========================
# 2. Correlation Heatmap
# ========================
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=False, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "correlation_heatmap.png"))
plt.close()

# ========================
# 3. Time Series Plot (AQI & Key Pollutants)
# ========================
if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp")

    plt.figure(figsize=(12, 6))
    plt.plot(df["timestamp"], df["aqi"], label="AQI", color="red")
    if "pm2_5" in df.columns:
        plt.plot(df["timestamp"], df["pm2_5"], label="PM2.5", color="blue", alpha=0.6)
    if "pm10" in df.columns:
        plt.plot(df["timestamp"], df["pm10"], label="PM10", color="green", alpha=0.6)
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.title("AQI and Pollutants Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "time_series_aqi_pollutants.png"))
    plt.close()

# ========================
# 4. Boxplot for Outliers
# ========================
plt.figure(figsize=(10, 6))
key_columns = ["aqi", "so2", "no2", "o3", "co"]
existing_columns = [col for col in key_columns if col in df.columns]
sns.boxplot(data=df[existing_columns])
plt.title("Boxplot - AQI and Pollutants")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "boxplot_aqi_pollutants.png"))
plt.close()

print(f" EDA completed! Plots & summary saved in '{EDA_DIR}' folder.")
