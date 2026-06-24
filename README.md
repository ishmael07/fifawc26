# World Cup 2026 ML Predictor 🏆

Predicts FIFA World Cup matches and simulates who wins the whole tournament.

## The pipeline (how it works, simple)

```
Kaggle history (48k games)  ->  Features  ->  XGBoost model  ->  Match win %
                                                                      |
football-data.org (live WC) -------------------------------------------+--> Monte Carlo --> Trophy odds
                                                                      |
                                                             Poisson layer --> exact score
```

1. **Train** on ~48,000 past international matches (free Kaggle CSV).
2. **Features** = each match turned into numbers (form, goals, Elo gap, home/away).
3. **XGBoost** learns the patterns of what makes a team win.
4. **Predict** any matchup -> Win / Draw / Loss %.
5. **Poisson** layer -> predicted exact scoreline.
6. **Monte Carlo** -> play the tournament 50,000 times -> live trophy odds.

## Setup

```bash
pip install -r requirements.txt
```

Get data:
- Training: download "International football results from 1872 to present" from Kaggle -> save as `data/results.csv`
- Live WC: get a free API key at football-data.org -> put it in `.env` as `FOOTBALL_DATA_TOKEN=...`

## Use

```bash
python train.py                      # trains + saves the model
python predict.py "Uruguay" "USA"    # win %, draw %, predicted score
python simulate.py                   # trophy odds for every team
```
