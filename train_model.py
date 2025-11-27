import os
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pandas as pd
import numpy as np
from sklearn.utils import resample

from eegapp.eeg_model import EEGCNNLSTM  # correct import

# ---------- PATHS ----------
CSV_PATH = "data/knowledge/eeg_features_augmented.csv"
MODEL_PATH = "models/eeg_cnn_lstm.pth"
SCALER_PATH = "models/scaler.pkl"


# ---------- LABEL CREATION ----------
def create_labels(df):
    """Create emotion labels using valence & arousal threshold."""
    labels = []
    for v, a in zip(df["valence"], df["arousal"]):

        if v >= 4 and a >= 4:
            labels.append(0)   # Happy
        elif v >= 4 and a < 4:
            labels.append(1)   # Calm
        elif v < 4 and a >= 4:
            labels.append(2)   # Angry
        else:
            labels.append(3)   # Sad

    return np.array(labels)


# ---------- LOAD CSV ----------
def load_feature_csv(path):
    df = pd.read_csv(path)

    # Feature columns
    feature_cols = [c for c in df.columns if c.startswith("f")]
    X = df[feature_cols].values.astype(float)

    # Create labels from valence + arousal
    y = create_labels(df)

    print("\nOriginal label counts:", np.bincount(y))

    return X, y, df, feature_cols


# ---------- MAIN TRAINING ----------
def main():
    print("🔍 Loading CSV:", CSV_PATH)

    X, y, df, feature_cols = load_feature_csv(CSV_PATH)

    # Attach labels to df for oversampling
    df["label"] = y

    # ---- OVERSAMPLING ----
    max_count = df["label"].value_counts().max()
    balanced_df = []

    for label in df["label"].unique():
        group = df[df["label"] == label]
        if len(group) < max_count:
            group = resample(
                group,
                replace=True,
                n_samples=max_count,
                random_state=42
            )
        balanced_df.append(group)

    df_balanced = pd.concat(balanced_df)
    df_balanced = df_balanced.sample(frac=1, random_state=42)  # shuffle

    print("\nBalanced label counts:", np.bincount(df_balanced["label"]))

    # Extract final X, y
    feature_cols = [c for c in df_balanced.columns if c.startswith("f")]
    X = df_balanced[feature_cols].values.astype(float)
    y = df_balanced["label"].values.astype(int)

    # ---------- SCALING ----------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"✅ Saved scaler → {SCALER_PATH}")

    # ---------- TENSORS ----------
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)
    y_tensor = torch.tensor(y, dtype=torch.long)

    dataset = TensorDataset(X_tensor, y_tensor)

    # ---------- TRAIN-TEST SPLIT ----------
    train_size = int(0.8 * len(dataset))
    train_ds, val_ds = random_split(dataset, [train_size, len(dataset) - train_size])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    # ---------- MODEL ----------
    model = EEGCNNLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    EPOCHS = 60
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []

        for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        print(f"Train Loss: {np.mean(losses):.4f}")

    # ---------- SAVE MODEL ----------
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"🎉 Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    main()
