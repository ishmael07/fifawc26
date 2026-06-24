# World Cup 2026 ML Predictor 🏆

Predicts FIFA World Cup matches and simulates who wins the whole tournament —
using real match history, a machine-learning model, and Monte Carlo simulation.
Comes with a clean web app (Streamlit) and command-line tools.

![UI](https://img.shields.io/badge/UI-Streamlit-ff4b4b) ![model](https://img.shields.io/badge/model-XGBoost-blue) ![sim](https://img.shields.io/badge/sim-Monte%20Carlo-green)

---

## What it does

- **Match-up predictor** — pick any two countries, get Win / Draw / Loss % + a predicted scoreline.
- **Trophy odds** — runs the entire tournament 50,000 times and ranks every team by how often it wins.
- **Monte Carlo histogram** — for one team, the full distribution of how far it goes (group exit → champion).
- **Animated convergence curve** — watch the odds settle as the number of simulations grows.
- **Live bracket** — simulate one tournament and watch it fill in round by round.
- **Live data** — real current standings, results, and matches being played right now, from football-data.org.

It uses the **real 2026 format**: 48 teams, 12 groups of 4, top 2 + the 8 best
3rd-place teams advancing to a 32-team knockout. It also reads the **real
results so far** and only simulates the games that haven't been played yet.

---

## How it works (simple)

```
Match history (49k games)  ->  Features  ->  XGBoost model  ->  Match win %
                                                                     |
football-data.org (live)  -->  real results so far  ----------------+--> Monte Carlo --> Trophy odds
                                                                     |
                                                          Poisson layer --> exact score
```

1. **Data** — ~49,000 past international matches (free, public dataset).
2. **Features** — each match becomes numbers the model can learn from:
   **Elo rating** (the chess system, applied to football), recent form, goals
   scored/conceded, and home/away/neutral.
3. **XGBoost** — a gradient-boosted tree model. It studied all those past games
   and learned the patterns of what makes a team win. Give it any matchup and it
   returns three probabilities: home win / draw / away win (~60% accuracy on a
   3-way outcome, which is solid for football).
4. **Poisson layer** — turns expected goals into a likely exact scoreline.
5. **Monte Carlo** — plays the whole tournament tens of thousands of times,
   rolling the dice on each match using the model's probabilities, then counts
   how often each team lifts the trophy. That count = the title odds.

> **The mental model:** XGBoost is the *scout* that rates one match. Monte Carlo
> is the *dice* that plays the bracket 50,000 times. Together they turn "who's
> better" into "who actually wins it all."

---

## Setup

```bash
pip install -r requirements.txt   # pandas, scikit-learn, xgboost, streamlit, ...
bash get_data.sh                  # downloads training data (no login needed)
python3 train.py                  # trains the model -> model.pkl
```

On macOS, XGBoost needs OpenMP once: `brew install libomp`.

For the **Live** features, get a free API key at
[football-data.org](https://www.football-data.org/) and set it:

```bash
cp .env.example .env              # then edit .env and paste your key
# or:
export FOOTBALL_DATA_TOKEN=your_key_here
```

---

## Use

### Web app (recommended)

```bash
bash run_app.sh                   # opens at http://localhost:8501
```

Tabs: **Match-up · Trophy odds · Monte Carlo · Bracket · Live**

### Command line

```bash
python3 predict.py "Uruguay" "United States"   # win %, draw %, predicted score
python3 simulate.py                            # full tournament trophy odds (live-accurate)
python3 simulate.py --no-live                  # ignore results so far, simulate from scratch
python3 live.py matches                        # all 104 matches + scores
python3 live.py standings                      # current group tables
```

---

## Project layout

| File | What it does |
|------|--------------|
| `features.py` | Builds the "stats card" for each match — Elo ratings + rolling form. |
| `train.py` | Trains the XGBoost model on the match history, saves `model.pkl`. |
| `predict.py` | Predicts any matchup: win/draw/loss % + Poisson scoreline. |
| `simulate.py` | The 2026 tournament: real groups → knockouts → Monte Carlo trophy odds. |
| `live.py` | Pulls live standings, matches, and results from football-data.org. |
| `app.py` | The Streamlit web UI (all five tabs). |
| `get_data.sh` | Downloads the training dataset (no login required). |
| `run_app.sh` | Launches the web app. |

---

## Notes & honest limitations

- Team names from the live API are mapped to the training-data names (e.g.
  *Czechia → Czech Republic*) so every team gets a real rating.
- Knockout pairings are seeded by team strength, **not** the official
  cross-bracket draw — the *trophy odds* are reliable, but the specific
  "who plays who" path is approximate until the group stage ends.
- The Poisson scoreline is a simple estimate, good for fun/illustration — not
  for betting.
- Accuracy (~60% on a 3-way outcome) beats a coin flip, but football is genuinely
  hard to predict. Treat the numbers as informed odds, not certainties.

---

## Data & credits

- Training data: [International football results 1872–present](https://github.com/martj42/international_results) (public dataset).
- Live data: [football-data.org](https://www.football-data.org/) (free tier).
- Model: [XGBoost](https://xgboost.readthedocs.io/). UI: [Streamlit](https://streamlit.io/).
