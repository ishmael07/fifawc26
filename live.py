"""
live.py
-------
Pulls the ONGOING World Cup from football-data.org (free tier).
ELI5: this is the "what's happening right now" feed. It gets played matches,
group standings, and which teams advanced -> so your bracket reflects reality.

Setup: free key at football-data.org, then:  export FOOTBALL_DATA_TOKEN=yourkey
Run:    python live.py standings
        python live.py matches
"""

import os
import sys
import requests

BASE = "https://api.football-data.org/v4"
WORLD_CUP = "WC"  # football-data.org competition code for the World Cup
TOKEN = os.environ.get("FOOTBALL_DATA_TOKEN", "")


def _get(path, **params):
    if not TOKEN:
        # raise (not sys.exit) so callers' `except Exception` can catch it and
        # fall back gracefully - a SystemExit would blank the whole Streamlit app.
        raise RuntimeError("Set FOOTBALL_DATA_TOKEN (free key from football-data.org)")
    r = requests.get(f"{BASE}{path}", headers={"X-Auth-Token": TOKEN}, params=params)
    r.raise_for_status()  # free tier ~10 req/min; don't hammer it
    return r.json()


def standings():
    """Current group tables."""
    data = _get(f"/competitions/{WORLD_CUP}/standings")
    for group in data.get("standings", []):
        print(f"\n  {group.get('group', 'Table')}")
        for row in group["table"]:
            print(f"   {row['position']:>2}. {row['team']['name']:<16} "
                  f"{row['points']} pts  ({row['playedGames']} pl)")


def matches():
    """All World Cup matches with status + score."""
    data = _get(f"/competitions/{WORLD_CUP}/matches")
    for m in data["matches"]:
        h, a = m["homeTeam"]["name"], m["awayTeam"]["name"]
        st = m["status"]
        sc = m["score"]["fullTime"]
        score = f"{sc['home']}-{sc['away']}" if sc["home"] is not None else "vs"
        print(f"  [{st:<9}] {h} {score} {a}")


def advanced_teams():
    """
    Build the 32-team Round-of-32 field using the real 2026 rules:
      - top 2 from each of the 12 groups  (= 24 teams)
      - + the 8 BEST 3rd-place teams      (= 8 teams)  -> 32 total

    Ranking for 3rd-place teams (and the sort within each tier) uses
    points, then goal difference, then goals scored - same tiebreakers FIFA uses.
    """
    data = _get(f"/competitions/{WORLD_CUP}/standings")

    def key(row):
        return (row["points"], row["goalDifference"], row["goalsFor"])

    qualified, thirds = [], []
    for group in data.get("standings", []):
        table = group["table"]
        for row in table[:2]:                 # top 2 -> straight through
            qualified.append((key(row), row["team"]["name"]))
        if len(table) >= 3:                   # 3rd place -> into the pool
            thirds.append((key(row := table[2]), row["team"]["name"]))

    # pick the 8 best 3rd-place teams
    thirds.sort(reverse=True)
    qualified.extend(thirds[:8])

    # sort the whole field strongest-first so the bracket seeds sensibly
    qualified.sort(reverse=True)
    return [name for _, name in qualified]


def standings_data():
    """Return standings as data for the UI: [{group, table:[{pos,team,pts,played}]}]."""
    data = _get(f"/competitions/{WORLD_CUP}/standings")
    out = []
    for group in data.get("standings", []):
        out.append({
            "group": group.get("group", "Table"),
            "table": [{"pos": r["position"], "team": r["team"]["name"],
                       "pts": r["points"], "played": r["playedGames"],
                       "gd": r["goalDifference"]} for r in group["table"]],
        })
    return out


def group_state():
    """
    Real state of the group stage for the simulator.

    Returns {group_letter: {"teams": [...], "points": {team: pts_so_far},
                            "remaining": [(home, away), ...]}}
    Finished matches contribute real points; unplayed matches are listed so the
    simulator only rolls dice for games that HAVEN'T happened yet.
    """
    data = _get(f"/competitions/{WORLD_CUP}/matches")
    groups = {}
    for m in data["matches"]:
        if m.get("stage") != "GROUP_STAGE":
            continue
        g = (m.get("group") or "").replace("GROUP_", "")
        h, a = m["homeTeam"]["name"], m["awayTeam"]["name"]
        st = groups.setdefault(g, {"teams": set(), "points": {}, "remaining": []})
        st["teams"].update([h, a])
        st["points"].setdefault(h, 0)
        st["points"].setdefault(a, 0)

        sc = m["score"]["fullTime"]
        if m["status"] == "FINISHED" and sc["home"] is not None:
            if sc["home"] > sc["away"]:
                st["points"][h] += 3
            elif sc["home"] < sc["away"]:
                st["points"][a] += 3
            else:
                st["points"][h] += 1
                st["points"][a] += 1
        else:
            st["remaining"].append((h, a))  # not played yet -> simulate it

    for st in groups.values():
        st["teams"] = sorted(st["teams"])
    return groups


def finished_results():
    """Every FINISHED World Cup match with its real scoreline, oldest first.

    Used to UPDATE team Elo ratings + recent form so predictions reflect what
    has ACTUALLY happened in the tournament - not just frozen pre-tournament
    ratings. A team overperforming climbs; a team losing drops. Returns:
      [{date, home, away, home_score, away_score}, ...]
    """
    data = _get(f"/competitions/{WORLD_CUP}/matches")
    out = []
    for m in data["matches"]:
        sc = m["score"]["fullTime"]
        if m["status"] != "FINISHED" or sc["home"] is None:
            continue
        out.append({
            "date": m["utcDate"],
            "home": m["homeTeam"]["name"], "away": m["awayTeam"]["name"],
            "home_score": sc["home"], "away_score": sc["away"],
        })
    out.sort(key=lambda r: r["date"])  # apply chronologically, like training
    return out


def matches_data():
    """Return matches as data for the UI: [{date,home,away,status,score}]."""
    data = _get(f"/competitions/{WORLD_CUP}/matches")
    out = []
    for m in data["matches"]:
        sc = m["score"]["fullTime"]
        out.append({
            "date": m["utcDate"][:10],
            "home": m["homeTeam"]["name"], "away": m["awayTeam"]["name"],
            "status": m["status"],
            "score": f"{sc['home']}-{sc['away']}" if sc["home"] is not None else "—",
        })
    return out


# statuses the API uses for a match that's currently being played
LIVE_STATUSES = {"LIVE", "IN_PLAY", "PAUSED"}


def live_matches():
    """Return ONLY the matches being played right now (for a top highlight bar)."""
    data = _get(f"/competitions/{WORLD_CUP}/matches")
    out = []
    for m in data["matches"]:
        if m["status"] not in LIVE_STATUSES:
            continue
        sc = m["score"]["fullTime"]
        h, a = sc["home"] or 0, sc["away"] or 0
        out.append({
            "home": m["homeTeam"]["name"], "away": m["awayTeam"]["name"],
            "home_score": h, "away_score": a,
            "minute": m.get("minute") or "LIVE",
        })
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "matches"
    try:
        {"standings": standings, "matches": matches}.get(cmd, matches)()
    except RuntimeError as e:
        sys.exit(str(e))  # clean one-line message on the CLI (no traceback)
