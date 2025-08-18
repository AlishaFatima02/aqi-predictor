import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# Load dataset
df = pd.read_excel("combined_with_aqi_change.xlsx")

# Create target for AQI 3 days ahead (3 days × 48 half-hour intervals = 144)
df["aqi_3_days_ahead"] = df["aqi"].shift(-144)

# Remove rows where target is NaN
df = df.dropna(subset=["aqi_3_days_ahead"])

# Drop columns not used as features
df = df.drop(columns=["timestamp", "aqi", "aqi_change_rate", "datetime"], errors='ignore')

# Features (X) and Target (y)
X = df.drop(columns=["aqi_3_days_ahead"])
y = df["aqi_3_days_ahead"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"R²: {r2:.4f}")
