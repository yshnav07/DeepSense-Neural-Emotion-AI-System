import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # eegproj folder
PROJECT_DIR = os.path.dirname(BASE_DIR)               # eeg-model-app folder

CSV_PATH = os.path.join(BASE_DIR, "data", "knowledge", "eeg_features_augmented.csv")
SCALER_PATH = os.path.join(PROJECT_DIR, "models", "scaler.pkl")

print("🔍 CSV PATH:", CSV_PATH)
print("📁 Saving scaler to:", SCALER_PATH)

df = pd.read_csv(CSV_PATH)
feature_cols = [c for c in df.columns if c.startswith("f")]
X = df[feature_cols].values.astype(float)

scaler = StandardScaler().fit(X)

os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
joblib.dump(scaler, SCALER_PATH)

print("✅ DONE — scaler.pkl saved at:", SCALER_PATH)
