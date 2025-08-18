import os
import pandas as pd

ARTIFACT_DIR = "artifacts"
combined_df = pd.DataFrame()

# Step 1: Traverse each run_id folder
for run_id in os.listdir(ARTIFACT_DIR):
    run_path = os.path.join(ARTIFACT_DIR, run_id)
    inner_folder = f"feature-data-{run_id}"
    csv_path = os.path.join(run_path, inner_folder, "feature_store.csv")

    if os.path.isfile(csv_path):
        try:
            df = pd.read_csv(csv_path)
            print(f" Loaded: {csv_path}")
            df["run_id"] = run_id  # Add run ID for reference
            
            # Ensure timestamp is datetime before combining
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            elif "datetime" in df.columns:
                df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
            
            combined_df = pd.concat([combined_df, df], ignore_index=True)
        except Exception as e:
            print(f" Error reading {csv_path}: {e}")
    else:
        print(f"⚠ Missing CSV at {csv_path}")

# Step 2: Identify time column
time_col = None
if "timestamp" in combined_df.columns:
    time_col = "timestamp"
elif "datetime" in combined_df.columns:
    time_col = "datetime"
else:
    raise ValueError("No 'timestamp' or 'datetime' column found.")

# Step 3: Sort by time & remove duplicates
combined_df = combined_df.sort_values(time_col).drop_duplicates(subset=[time_col], keep="first")

# Step 4: Calculate AQI change rate
if "aqi" in combined_df.columns:
    combined_df["aqi_change_rate"] = combined_df["aqi"].diff()
else:
    raise ValueError("'aqi' column missing in the data.")

# Step 5: Save to Excel
combined_df.to_excel("combined_with_aqi_change.xlsx", index=False)
print(" Done! Excel saved as combined_with_aqi_change.xlsx")
