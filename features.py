"""
features.py
-----------
Turns raw match history into the "stats card" the model learns from.

ELI5: a model can't read "Uruguay beat USA 2-0". It only understands numbers.
So for every match we build numbers that describe the two teams *before* the
match: their recent form, goals, and Elo rating. Those numbers are the FEATURES.
"""

import pandas as pd
import numpy as np
from collections import defaultdict


def add_elo_ratings(df, k=40, base=1500):
    """
    Elo rating: the chess system, applied to football.

    Every team starts at 1500. After each match the winner takes points from
    the loser. Beating a strong team -> big gain. Losing to a weak team -> big drop.
    We store each team's Elo *going into* every match -> that becomes a feature.
    """
    elos = defaultdict(lambda: base)
    home_elo, away_elo = [], []

    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        eh, ea = elos[h], elos[a]

        # record the rating BEFORE this match (no peeking at the result)
        home_elo.append(eh)
        away_elo.append(ea)

        # expected win chance from the rating gap
        expected_h = 1 / (1 + 10 ** ((ea - eh) / 400))

        # actual result: 1 win, 0.5 draw, 0 loss
        if row["home_score"] > row["away_score"]:
            score_h = 1.0
        elif row["home_score"] == row["away_score"]:
            score_h = 0.5
        else:
            score_h = 0.0

        # update both teams
        elos[h] = eh + k * (score_h - expected_h)
        elos[a] = ea + k * ((1 - score_h) - (1 - expected_h))

    df["home_elo"] = home_elo
    df["away_elo"] = away_elo
    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    return df, elos  # return final elos so we can reuse them for live predictions


def rolling_form(df, n=10):
    """
    Recent form: for each team, look at their last `n` games and compute
    average goals scored, goals conceded, and points (3 win / 1 draw / 0 loss).
    """
    hist = defaultdict(list)  # team -> list of (scored, conceded, points)
    cols = {k: [] for k in
            ["home_gf", "home_ga", "home_pts", "away_gf", "away_ga", "away_pts"]}

    def form(team):
        games = hist[team][-n:]
        if not games:
            return 0.0, 0.0, 0.0
        arr = np.array(games)
        return arr[:, 0].mean(), arr[:, 1].mean(), arr[:, 2].mean()

    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        hg, ha = form(h), form(a)
        cols["home_gf"].append(hg[0]); cols["home_ga"].append(hg[1]); cols["home_pts"].append(hg[2])
        cols["away_gf"].append(ha[0]); cols["away_ga"].append(ha[1]); cols["away_pts"].append(ha[2])

        # now update history with this match's actual result
        hs, as_ = row["home_score"], row["away_score"]
        hp = 3 if hs > as_ else (1 if hs == as_ else 0)
        ap = 3 if as_ > hs else (1 if hs == as_ else 0)
        hist[h].append((hs, as_, hp))
        hist[a].append((as_, hs, ap))

    for k, v in cols.items():
        df[k] = v
    return df, hist


FEATURE_COLS = [
    "elo_diff", "home_elo", "away_elo",
    "home_gf", "home_ga", "home_pts",
    "away_gf", "away_ga", "away_pts",
    "neutral",
]


def build_features(df):
    """Run the full feature pipeline on a results dataframe (sorted by date)."""
    df = df.sort_values("date").reset_index(drop=True)
    if "neutral" not in df.columns:
        df["neutral"] = 0
    df["neutral"] = df["neutral"].astype(int)
    df, final_elos = add_elo_ratings(df)
    df, hist = rolling_form(df)

    # LABEL: what we want the model to predict. 0=home win, 1=draw, 2=away win
    def label(r):
        if r["home_score"] > r["away_score"]:
            return 0
        return 1 if r["home_score"] == r["away_score"] else 2
    df["result"] = df.apply(label, axis=1)
    return df, final_elos, hist
