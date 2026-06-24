"""
train.py
--------
Teaches the model. ELI5: we show XGBoost ~48,000 OLD matches where we already
know who won, so it learns the patterns. Then we save the trained brain to disk.

Run:  python train.py
Needs: data/results.csv  (Kaggle "International football results 1872-present")
"""

import pickle
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss

from features import build_features, FEATURE_COLS


def main():
    print("Loading match history...")
    df = pd.read_csv("data/results.csv", parse_dates=["date"])

    # Kaggle columns: date, home_team, away_team, home_score, away_score, tournament, neutral
    print(f"  {len(df):,} matches loaded")

    # drop unplayed/future fixtures (missing scores) - they break form averages
    df = df.dropna(subset=["home_score", "away_score"]).reset_index(drop=True)
    print(f"  {len(df):,} with valid scores")

    print("Building features (Elo + form)... this takes a moment")
    df, final_elos, hist = build_features(df)

    X = df[FEATURE_COLS]
    y = df["result"]  # 0 home win / 1 draw / 2 away win

    # split: train on older games, test on a held-out chunk we never trained on
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)

    print("Training XGBoost...")
    model = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        objective="multi:softprob",  # gives probabilities, not just a guess
        eval_metric="mlogloss",
    )
    model.fit(X_tr, y_tr)

    # how good is it?
    preds = model.predict(X_te)
    proba = model.predict_proba(X_te)
    print(f"\n  Accuracy: {accuracy_score(y_te, preds):.1%}")
    print(f"  Log loss: {log_loss(y_te, proba):.3f}  (lower = better calibrated)")
    # ~52-56% accuracy is normal & good for football — draws make it hard.

    # save everything we need to predict later
    with open("model.pkl", "wb") as f:
        pickle.dump({"model": model, "elos": dict(final_elos), "hist": dict(hist)}, f)
    print("\nSaved -> model.pkl")


if __name__ == "__main__":
    main()
