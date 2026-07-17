"""
simulate.py
-----------
The trophy tracker. ELI5: we play the ENTIRE World Cup 50,000 times in code.
Each match is decided by the model's win probabilities (with a coin-flip on
the result). We count how often each team lifts the trophy -> those counts
become "title odds". Re-run it after every match day and the odds shift live.

Run:  python simulate.py            # uses fallback teams below
      python simulate.py --live     # auto-fills bracket from the LIVE tournament
"""

import sys
import pickle
import random
from collections import Counter

from predict import predict_match

# The REAL 2026 World Cup: 12 groups of 4 (names use the live-API spelling).
GROUPS = {
    "A": ["Mexico", "South Korea", "Czechia", "South Africa"],
    "B": ["Canada", "Switzerland", "Bosnia-Herzegovina", "Qatar"],
    "C": ["Brazil", "Morocco", "Scotland", "Haiti"],
    "D": ["United States", "Australia", "Paraguay", "Turkey"],
    "E": ["Germany", "Ivory Coast", "Ecuador", "Curaçao"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Egypt", "Iran", "Belgium", "New Zealand"],
    "H": ["Spain", "Uruguay", "Cape Verde Islands", "Saudi Arabia"],
    "I": ["France", "Norway", "Senegal", "Iraq"],
    "J": ["Argentina", "Austria", "Algeria", "Jordan"],
    "K": ["Portugal", "Colombia", "Congo DR", "Uzbekistan"],
    "L": ["England", "Ghana", "Croatia", "Panama"],
}

# Flat list of all 48 teams (used as the fallback knockout field if needed).
KNOCKOUT_32 = [t for group in GROUPS.values() for t in group]

N_SIMS = 50_000

# round names by how many teams remain, just for pretty progress printing
ROUND_NAMES = {32: "Round of 32", 16: "Round of 16", 8: "Quarter-finals",
               4: "Semi-finals", 2: "Final"}


def get_teams(use_live):
    """Pick the bracket: live advancing teams, or the fallback list."""
    if not use_live:
        return KNOCKOUT_32
    # pull the real teams still alive from football-data.org
    from live import advanced_teams
    teams = advanced_teams()
    if len(teams) < 2:
        print("  (live returned too few teams - using fallback list)")
        return KNOCKOUT_32
    print(f"  Live bracket: {len(teams)} teams pulled from football-data.org")
    return teams


_PROB_CACHE = {}  # (bundle_id, a, b) -> (p_home, p_draw, p_away). Same matchup =
                  # same odds, so we compute it ONCE instead of millions of times.
                  # Keyed by bundle identity so a live-UPDATED bundle (ratings
                  # rolled forward through real results) never reuses stale odds.


def match_probs(bundle, a, b):
    key = (id(bundle), a, b)
    if key not in _PROB_CACHE:
        r = predict_match(bundle, a, b, neutral=1)
        _PROB_CACHE[key] = (r["p_home"], r["p_draw"], r["p_away"])
    return _PROB_CACHE[key]


def win_share(bundle, a, b):
    """Knockout win chance for a (the draw is split between the two teams)."""
    ph, pd, pa_ = match_probs(bundle, a, b)
    home = ph + pd / 2
    return home / (home + pa_ + pd / 2)


def play(bundle, a, b):
    """Decide one knockout match (no draws in knockouts)."""
    return a if random.random() < win_share(bundle, a, b) else b


def match_outcome(bundle, a, b):
    """Group match WITH draws: return points for (a, b) -> (3,0)/(1,1)/(0,3)."""
    ph, pd, pa_ = match_probs(bundle, a, b)
    x = random.random()
    if x < ph:           # a wins
        return 3, 0
    if x < ph + pd:      # draw
        return 1, 1
    return 0, 3          # b wins


def simulate_groups(bundle, groups, live_state=None):
    """Play every group and return the 32-team knockout field:
    top 2 of each group + the 8 best 3rd-place teams (real 2026 rules).

    If `live_state` is given (from live.group_state), real points-so-far are
    used and ONLY the unplayed fixtures are simulated - so the odds reflect
    what's actually happened in the tournament.
    """
    advanced, thirds = [], []
    for letter, teams in groups.items():
        if live_state and letter in live_state:
            # start from real standings, simulate only the remaining games
            pts = dict(live_state[letter]["points"])
            for t in teams:
                pts.setdefault(t, 0)
            for home, away in live_state[letter]["remaining"]:
                pa, pb = match_outcome(bundle, home, away)
                pts[home] += pa
                pts[away] += pb
        else:
            # no live data: simulate the full round-robin from scratch
            pts = {t: 0 for t in teams}
            for i in range(len(teams)):
                for j in range(i + 1, len(teams)):
                    pa, pb = match_outcome(bundle, teams[i], teams[j])
                    pts[teams[i]] += pa
                    pts[teams[j]] += pb
        ranked = sorted(teams, key=lambda t: pts[t] + random.random(), reverse=True)
        advanced.extend(ranked[:2])     # top 2 go through
        thirds.append((pts[ranked[2]] + random.random(), ranked[2]))
    # 8 best 3rd-place teams join them
    thirds.sort(reverse=True)
    advanced.extend(name for _, name in thirds[:8])
    return advanced


def simulate_once(bundle, teams, semis, finals):
    """Play one tournament. Bump semis/finals counters for teams that get there."""
    bracket = teams[:]
    # if the field isn't a power of 2, pad with byes so real teams auto-advance
    while len(bracket) & (len(bracket) - 1) != 0:
        bracket.append(None)  # None = a "bye"

    while len(bracket) > 1:
        if len(bracket) == 4:
            for t in bracket:
                if t: semis[t] += 1
        if len(bracket) == 2:
            for t in bracket:
                if t: finals[t] += 1
        nxt = []
        for i in range(0, len(bracket), 2):
            a, b = bracket[i], bracket[i + 1]
            if a is None:   nxt.append(b)
            elif b is None: nxt.append(a)
            else:           nxt.append(play(bundle, a, b))
        bracket = nxt
    return bracket[0]


def run_simulation(bundle, teams=None, n_sims=N_SIMS, groups=None, live_state=None):
    """Run the full Monte Carlo and RETURN results (used by CLI + the UI).

    If `groups` is given, each sim plays the REAL tournament: group stage ->
    top 2 + 8 best 3rds -> knockouts. Pass `live_state` to use real results so
    far. Otherwise it runs knockouts on `teams`.

    Returns a list of dicts sorted by title odds:
      [{team, win, final, semi}, ...]  where each value is a probability 0-1.
    """
    wins, semis, finals = Counter(), Counter(), Counter()
    for _ in range(n_sims):
        field = simulate_groups(bundle, groups, live_state) if groups else teams
        wins[simulate_once(bundle, field, semis, finals)] += 1
    rows = [{"team": t, "win": n / n_sims,
             "final": finals[t] / n_sims, "semi": semis[t] / n_sims}
            for t, n in wins.most_common()]
    return rows


def convergence(bundle, groups, live_state=None, n_sims=N_SIMS, step=250, top=5):
    """Track how each top team's title odds SETTLE as sims accumulate.

    Plays n_sims tournaments and, every `step` sims, records the running
    title-odds for the current top `top` teams. Returns:
      {"teams": [...], "points": [{"sims": k, "team": name, "odds": p}, ...]}
    Perfect for a convergence line chart - wobbly early, smooth at the end.
    """
    wins = Counter()
    s2, f2 = Counter(), Counter()  # unused detail counters, kept for reuse
    history = []  # (sims_so_far, {team: running_odds})
    for i in range(1, n_sims + 1):
        field = simulate_groups(bundle, groups, live_state)
        wins[simulate_once(bundle, field, s2, f2)] += 1
        if i % step == 0 or i == n_sims:
            snap = {t: n / i for t, n in wins.items()}
            history.append((i, snap))

    leaders = [t for t, _ in wins.most_common(top)]
    points = [{"sims": k, "team": t, "odds": snap.get(t, 0.0)}
              for k, snap in history for t in leaders]
    return {"teams": leaders, "points": points}


def convergence_stream(bundle, groups, live_state=None, n_sims=10000, step=200, top=5):
    """Generator for a LIVE-drawing convergence chart.

    Yields after every `step` sims: (sims_so_far, [{sims, team, odds}, ...])
    using a stable team order (the eventual top `top`). The app re-renders the
    chart on each yield, so points/lines appear to draw themselves.
    """
    wins = Counter()
    s2, f2 = Counter(), Counter()
    snaps = []  # (sims, {team: odds}) accumulated so far

    # warm-up so the legend/order is stable from the first frame
    warm = max(step, n_sims // 20)
    for _ in range(warm):
        field = simulate_groups(bundle, groups, live_state)
        wins[simulate_once(bundle, field, s2, f2)] += 1
    leaders = [t for t, _ in wins.most_common(top)]

    def emit(i):
        snaps.append((i, {t: wins[t] / i for t in leaders}))
        return [{"sims": k, "team": t, "odds": snap[t]}
                for k, snap in snaps for t in leaders]

    yield warm, emit(warm)
    for i in range(warm + 1, n_sims + 1):
        field = simulate_groups(bundle, groups, live_state)
        wins[simulate_once(bundle, field, s2, f2)] += 1
        if i % step == 0 or i == n_sims:
            yield i, emit(i)


# the 7 possible outcomes for a team, deepest stage reached (group exit -> champ)
STAGE_LABELS = ["Out in groups", "Round of 32", "Round of 16", "Quarter-finals",
                "Semi-finals", "Runner-up", "Champion"]


def _knockout_stage(bundle, field, team):
    """How deep `team` goes in the knockout bracket. 1=out in R32 ... 6=champion."""
    bracket = field[:]
    while len(bracket) & (len(bracket) - 1) != 0:
        bracket.append(None)
    won = 0
    while len(bracket) > 1:
        nxt = []
        for i in range(0, len(bracket), 2):
            a, b = bracket[i], bracket[i + 1]
            if a is None:   w = b
            elif b is None: w = a
            else:           w = play(bundle, a, b)
            nxt.append(w)
        if team in nxt:
            won += 1
        else:
            break               # team lost this round
        bracket = nxt
    return 1 + won


def team_run_stream(bundle, groups, team, live_state=None, n_sims=10000, step=400):
    """Generator for an ANIMATED outcome histogram for ONE team.

    Yields after every `step` sims: (sims_so_far, counts) where counts is a
    list of 7 frequencies over STAGE_LABELS (group-exit -> champion). Plot it on
    each yield and the bars rise as the distribution fills in.
    """
    counts = [0] * 7
    for i in range(1, n_sims + 1):
        field = simulate_groups(bundle, groups, live_state)
        if team not in field:
            counts[0] += 1                                  # didn't reach knockouts
        else:
            counts[_knockout_stage(bundle, field, team)] += 1
        if i % step == 0 or i == n_sims:
            yield i, list(counts)


def simulate_bracket(bundle, teams=None, groups=None, live_state=None):
    """Play ONE tournament and return each round's winners (for the UI bracket).

    With `groups`, it plays the real group stage first, then knockouts.
    Pass `live_state` to honor real results so far.
    Returns a list of rounds: [[r32 winners], [r16 winners], ..., [champion]].
    """
    bracket = simulate_groups(bundle, groups, live_state) if groups else teams[:]
    while len(bracket) & (len(bracket) - 1) != 0:
        bracket.append(None)
    rounds = []
    while len(bracket) > 1:
        nxt = []
        for i in range(0, len(bracket), 2):
            a, b = bracket[i], bracket[i + 1]
            if a is None:   nxt.append(b)
            elif b is None: nxt.append(a)
            else:           nxt.append(play(bundle, a, b))
        rounds.append(nxt)
        bracket = nxt
    return rounds


def simulate_bracket_pairs(bundle, groups=None, teams=None, live_state=None):
    """Like simulate_bracket but returns the MATCHUPS, for a real bracket UI.

    Returns (seeds, rounds) where:
      seeds  = the 32-team knockout field (in bracket order)
      rounds = [[(a, b, winner), ...] per round]  from R32 down to the Final.
    """
    seeds = simulate_groups(bundle, groups, live_state) if groups else teams[:]
    bracket = seeds[:]
    while len(bracket) & (len(bracket) - 1) != 0:
        bracket.append(None)

    rounds = []
    while len(bracket) > 1:
        pairs, nxt = [], []
        for i in range(0, len(bracket), 2):
            a, b = bracket[i], bracket[i + 1]
            if a is None:   w = b
            elif b is None: w = a
            else:           w = play(bundle, a, b)
            pairs.append((a, b, w))
            nxt.append(w)
        rounds.append(pairs)
        bracket = nxt
    return seeds, rounds


def main():
    with open("model.pkl", "rb") as f:
        bundle = pickle.load(f)

    # try to use REAL results so far; fall back to from-scratch if API is down
    live_state = None
    if "--no-live" not in sys.argv:
        try:
            from live import group_state, finished_results
            from predict import apply_results
            live_state = group_state()
            remaining = sum(len(g["remaining"]) for g in live_state.values())
            # roll team ratings forward through results played so far, so the
            # win probabilities themselves shift as the tournament unfolds
            results = finished_results()
            bundle = apply_results(bundle, results)
            print(f"Using REAL results so far ({len(results)} matches applied to "
                  f"ratings, {remaining} group games left to sim).")
        except Exception as e:
            print(f"(couldn't reach API - simulating from scratch: {e})")

    print(f"Simulating the FULL World Cup {N_SIMS:,} times "
          f"(group stage + knockouts, {len(KNOCKOUT_32)} teams)...\n")
    rows = run_simulation(bundle, groups=GROUPS, live_state=live_state)

    print("  TROPHY ODDS        win%    reach final   reach semis")
    print("  " + "-" * 52)
    for r in rows:
        print(f"  {r['team']:<16} {r['win']:6.1%}     {r['final']:6.1%}        "
              f"{r['semi']:6.1%}")


if __name__ == "__main__":
    main()
