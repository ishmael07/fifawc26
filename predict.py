"""
predict.py
----------
Ask it any matchup. ELI5: we build the same "stats card" for the two teams
using their latest Elo + form, hand it to the trained model, and get back
Win / Draw / Loss %. A Poisson layer turns expected goals into a likely score.

Run:  python predict.py "Uruguay" "USA"
"""

import sys
import pickle
import numpy as np
from scipy.stats import poisson

from features import FEATURE_COLS

# The live API spells a few countries differently than the Kaggle training data.
# Map API name -> model name so they aren't treated as unknown 1500-Elo teams.
NAME_MAP = {
    "Czechia": "Czech Republic",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Cape Verde Islands": "Cape Verde",
    "Congo DR": "DR Congo",
}


def norm(name):
    """Translate an API team name to the name the model knows."""
    return NAME_MAP.get(name, name)


def load():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


# Elo update constants - must match features.add_elo_ratings so live updates
# are on the same scale as the ratings the model was trained on.
ELO_K = 40


def apply_results(bundle, results):
    """Return a COPY of the bundle with Elo + recent form rolled forward through
    the given finished matches (from live.finished_results).

    ELI5: the model's ratings are frozen at training time. This nudges them with
    what's actually happened at the World Cup - a team that wins climbs, a team
    that loses drops - so predictions CHANGE as new scores come in. Predictions
    made before and after a result will differ, which is the whole point.
    """
    if not results:
        return bundle

    elos = dict(bundle["elos"])           # copy so we never mutate the frozen base
    hist = {k: list(v) for k, v in bundle["hist"].items()}

    for m in results:
        h, a = norm(m["home"]), norm(m["away"])
        hs, as_ = m["home_score"], m["away_score"]

        # --- Elo update (same formula as features.add_elo_ratings) ---
        eh, ea = elos.get(h, 1500), elos.get(a, 1500)
        expected_h = 1 / (1 + 10 ** ((ea - eh) / 400))
        if hs > as_:
            score_h = 1.0
        elif hs == as_:
            score_h = 0.5
        else:
            score_h = 0.0
        elos[h] = eh + ELO_K * (score_h - expected_h)
        elos[a] = ea + ELO_K * ((1 - score_h) - (1 - expected_h))

        # --- recent-form update (same shape as features.rolling_form) ---
        hp = 3 if hs > as_ else (1 if hs == as_ else 0)
        ap = 3 if as_ > hs else (1 if hs == as_ else 0)
        hist.setdefault(h, []).append((hs, as_, hp))
        hist.setdefault(a, []).append((as_, hs, ap))

    updated = dict(bundle)
    updated["elos"], updated["hist"] = elos, hist
    return updated


def team_form(hist, team, n=10):
    games = hist.get(team, [])[-n:]
    if not games:
        return 0.0, 0.0, 0.0
    arr = np.array(games)
    return arr[:, 0].mean(), arr[:, 1].mean(), arr[:, 2].mean()


def make_row(bundle, home, away, neutral=1):
    """Build the feature row for an upcoming match (neutral=1 for a World Cup)."""
    elos, hist = bundle["elos"], bundle["hist"]
    home, away = norm(home), norm(away)  # translate API names to model names
    he, ae = elos.get(home, 1500), elos.get(away, 1500)
    hgf, hga, hpts = team_form(hist, home)
    agf, aga, apts = team_form(hist, away)
    return {
        "elo_diff": he - ae, "home_elo": he, "away_elo": ae,
        "home_gf": hgf, "home_ga": hga, "home_pts": hpts,
        "away_gf": agf, "away_ga": aga, "away_pts": apts,
        "neutral": neutral,
    }


def predict_match(bundle, home, away, neutral=1):
    row = make_row(bundle, home, away, neutral)
    X = np.array([[row[c] for c in FEATURE_COLS]])
    p_home, p_draw, p_away = bundle["model"].predict_proba(X)[0]

    # Poisson scoreline: estimate each team's expected goals from recent form,
    # nudged by the Elo gap, then find the single most likely scoreline.
    exp_h = max(0.2, row["home_gf"] * 0.6 + 1.3 + row["elo_diff"] / 600)
    exp_a = max(0.2, row["away_gf"] * 0.6 + 1.1 - row["elo_diff"] / 600)
    best, best_p = (0, 0), 0.0
    for hg in range(6):
        for ag in range(6):
            p = poisson.pmf(hg, exp_h) * poisson.pmf(ag, exp_a)
            if p > best_p:
                best_p, best = p, (hg, ag)

    return {"home": home, "away": away,
            "p_home": p_home, "p_draw": p_draw, "p_away": p_away,
            "score": best}


def show(r):
    print(f"\n  {r['home']}  vs  {r['away']}   (neutral venue)")
    print("  " + "-" * 34)
    print(f"  {r['home']:<14} win  {r['p_home']:.0%}")
    print(f"  Draw{'':<11}      {r['p_draw']:.0%}")
    print(f"  {r['away']:<14} win  {r['p_away']:.0%}")
    print(f"\n  Predicted score: {r['home']} {r['score'][0]}-{r['score'][1]} {r['away']}\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print('Usage: python predict.py "Uruguay" "USA"')
        sys.exit(1)
    bundle = load()
    show(predict_match(bundle, sys.argv[1], sys.argv[2]))
