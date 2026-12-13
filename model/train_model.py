import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

def train():
    # 1. Load data
    df = pd.read_csv("data/loan_data.csv")
    print(f"Loaded {df.shape[0]} rows")

    # 2. Features & target
    X = df.drop("approved", axis=1)
    y = df["approved"]

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Pipeline: scaler + model
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    # 5. Train
    pipeline.fit(X_train, y_train)

    # 6. Evaluate
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\n✅ Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, preds))

    # 7. Save model
    joblib.dump(pipeline, "model/loan_model.pkl")
    print("✅ Model saved to model/loan_model.pkl")

if __name__ == "__main__":
    train()