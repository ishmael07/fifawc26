"""
app.py - the clean web UI for the World Cup predictor.
Run:  streamlit run app.py     (opens in your browser at localhost:8501)

Four tabs:
  1. Match-up   - pick 2 countries -> win % + predicted score
  2. Trophy odds - run the Monte Carlo sim -> bar chart of title odds
  3. Bracket     - watch ONE simulated tournament play out
  4. Live        - current World Cup standings + results from the API
"""

import pickle
import pandas as pd
import altair as alt
import streamlit as st

import time
from predict import predict_match, apply_results
from simulate import (GROUPS, run_simulation, simulate_bracket_pairs,
                      convergence_stream, team_run_stream, STAGE_LABELS)


@st.cache_data(ttl=300)
def cached_group_state():
    """Real results so far (cached 5 min so we don't spam the API)."""
    try:
        from live import group_state
        return group_state()
    except Exception:
        return None  # API down -> sims fall back to from-scratch


@st.cache_data(ttl=300)
def cached_results():
    """Finished World Cup matches (cached 5 min). Used to update ratings."""
    try:
        from live import finished_results
        return finished_results()
    except Exception:
        return []

st.set_page_config(page_title="World Cup 2026 Predictor", page_icon="🏆",
                   layout="centered")

# minimal styling - lots of whitespace, one accent colour
st.markdown("""
<style>
  .stApp { max-width: 820px; margin: 0 auto; }
  h1, h2, h3 { font-weight: 700; }
  [data-testid="stMetricValue"] { font-size: 2rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model once and keep it in memory (fast reruns)."""
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


base_bundle = load_model()
# Roll ratings forward through results played so far, so EVERY prediction
# (match-up + sims) reflects what's actually happened. Recomputed when the
# cached results change (i.e. after new scores come in) - apply_results is
# cheap and never mutates the frozen base bundle.
RESULTS = cached_results()
bundle = apply_results(base_bundle, RESULTS)
TEAMS = sorted(bundle["elos"].keys())

st.title("🏆 World Cup 2026 Predictor")
st.caption("XGBoost match model + Monte Carlo tournament simulation")

tab1, tab2, tab5, tab3, tab4 = st.tabs(
    ["⚔️ Match-up", "📊 Trophy odds", "🎲 Monte Carlo", "🗂️ Bracket", "📡 Live"])


# ---------------------------------------------------------------- Match-up
with tab1:
    st.subheader("Pick two countries")
    if RESULTS:
        st.caption(f"✅ Ratings updated through {len(RESULTS)} World Cup matches "
                   "played so far — predictions shift as new results come in.")
    c1, c2 = st.columns(2)
    home = c1.selectbox("Team A", TEAMS, index=TEAMS.index("Argentina"))
    away = c2.selectbox("Team B", TEAMS, index=TEAMS.index("Brazil"))

    if home == away:
        st.warning("Pick two different teams.")
    else:
        r = predict_match(bundle, home, away, neutral=1)
        a, b, c = st.columns(3)
        a.metric(f"{home} win", f"{r['p_home']:.0%}")
        b.metric("Draw", f"{r['p_draw']:.0%}")
        c.metric(f"{away} win", f"{r['p_away']:.0%}")
        st.markdown(f"### Predicted score: **{home} {r['score'][0]}–"
                    f"{r['score'][1]} {away}**")

        chart_df = pd.DataFrame({
            "outcome": [f"{home} win", "Draw", f"{away} win"],
            "prob": [r["p_home"], r["p_draw"], r["p_away"]],
        })
        st.altair_chart(
            alt.Chart(chart_df).mark_bar().encode(
                x=alt.X("prob:Q", axis=alt.Axis(format="%"), title=None),
                y=alt.Y("outcome:N", sort="-x", title=None),
                color=alt.value("#e63946"),
            ).properties(height=140),
            use_container_width=True)


# ------------------------------------------------------------- Trophy odds
with tab2:
    st.subheader("Who wins it all?")
    live_state = cached_group_state()
    if live_state:
        left = sum(len(g["remaining"]) for g in live_state.values())
        st.caption(f"✅ Live: using real results so far, simulating the {left} "
                   "remaining group games + knockouts.")
    else:
        st.caption("Each sim plays the group stage → top 2 + 8 best 3rd-place "
                   "→ knockouts. All 48 teams.")
    n_sims = st.select_slider("Simulations", [1000, 5000, 10000, 25000, 50000],
                              value=10000)

    if st.button("🎲 Run simulation", type="primary"):
        with st.spinner(f"Playing the World Cup {n_sims:,} times..."):
            rows = run_simulation(bundle, n_sims=n_sims, groups=GROUPS,
                                  live_state=live_state)
        df = pd.DataFrame(rows)
        st.altair_chart(
            alt.Chart(df.head(12)).mark_bar().encode(
                x=alt.X("win:Q", axis=alt.Axis(format="%"), title="Title odds"),
                y=alt.Y("team:N", sort="-x", title=None),
                color=alt.value("#457b9d"),
            ).properties(height=380),
            use_container_width=True)
        st.dataframe(
            df.assign(win=(df.win * 100).round(1), final=(df["final"] * 100).round(1),
                      semi=(df.semi * 100).round(1))
              .rename(columns={"win": "Win %", "final": "Final %", "semi": "Semis %"}),
            hide_index=True, use_container_width=True)

    st.divider()
    st.markdown("##### 📈 How the odds settle (Monte Carlo convergence)")
    st.caption("Watch the curves draw themselves: title odds start wobbly and "
               "smooth out as the sims pile up — this is *why* we run so many.")
    if st.button("📈 Animate convergence curve"):
        chart_box = st.empty()
        prog = st.progress(0.0)
        TOTAL = 10000
        for done, points in convergence_stream(bundle, GROUPS,
                                                live_state=live_state,
                                                n_sims=TOTAL, step=200, top=5):
            cdf = pd.DataFrame(points)
            line = alt.Chart(cdf).mark_line(point=True).encode(
                x=alt.X("sims:Q", title="Simulations run",
                        scale=alt.Scale(domain=[0, TOTAL])),
                y=alt.Y("odds:Q", axis=alt.Axis(format="%"), title="Title odds",
                        scale=alt.Scale(zero=True)),
                color=alt.Color("team:N", title="Team"),
                tooltip=["team", "sims", alt.Tooltip("odds:Q", format=".1%")],
            ).properties(height=340)
            chart_box.altair_chart(line, use_container_width=True)
            prog.progress(done / TOTAL)
            time.sleep(0.04)  # small pause so the eye sees the draw
        prog.empty()


# -------------------------------------------------------- Monte Carlo (histogram)
GROUP_TEAMS = sorted(t for teams in GROUPS.values() for t in teams)

with tab5:
    st.subheader("🎲 Monte Carlo: how far does a team go?")
    st.caption("Pick a team, hit start, and watch the distribution build as "
               "thousands of simulated tournaments roll in.")
    team = st.selectbox("Team", GROUP_TEAMS,
                        index=GROUP_TEAMS.index("Argentina"))
    total = st.select_slider("Simulations", [2000, 5000, 10000, 25000],
                             value=10000, key="mc_total")

    if st.button("▶️ Start simulation", type="primary"):
        live_state = cached_group_state()
        chart_box = st.empty()
        caption = st.empty()
        prog = st.progress(0.0)
        last = None
        for done, counts in team_run_stream(bundle, GROUPS, team,
                                             live_state=live_state,
                                             n_sims=total, step=max(200, total // 25)):
            hdf = pd.DataFrame({
                "stage": STAGE_LABELS,
                "order": list(range(7)),
                "freq": counts,
                "prob": [c / done for c in counts],
            })
            bars = alt.Chart(hdf).mark_bar(cornerRadiusTopLeft=3,
                                           cornerRadiusTopRight=3).encode(
                x=alt.X("stage:N", sort=STAGE_LABELS, title=None,
                        axis=alt.Axis(labelAngle=-30)),
                y=alt.Y("freq:Q", title="Frequency (number of sims)"),
                color=alt.value("#6f9ce8"),
                tooltip=[alt.Tooltip("stage:N", title="Stage"),
                         alt.Tooltip("freq:Q", title="Frequency"),
                         alt.Tooltip("prob:Q", title="Probability", format=".2%")],
            ).properties(height=360)
            chart_box.altair_chart(bars, use_container_width=True)
            prog.progress(done / total)
            last = hdf
            time.sleep(0.05)
        prog.empty()
        # headline takeaways under the chart
        champ = last.loc[last.stage == "Champion", "prob"].iloc[0]
        final = (last.loc[last.stage == "Runner-up", "prob"].iloc[0] + champ)
        caption.markdown(
            f"**{team}** — wins it all **{champ:.1%}**, reaches the final "
            f"**{final:.1%}**, across {total:,} simulations.")


# ----------------------------------------------------------------- Bracket
def bracket_html(rounds, labels, reveal):
    """Render the knockout rounds as a real side-by-side bracket.
    `reveal` = how many rounds to show winners for (the rest show 'vs')."""
    cols = []
    for r, (pairs, label) in enumerate(zip(rounds, labels)):
        cards = []
        for a, b, w in pairs:
            a, b = a or "—", b or "—"
            shown = r < reveal
            wa = "win" if shown and w == a else ""
            wb = "win" if shown and w == b else ""
            cards.append(
                f"<div class='match'>"
                f"<div class='team {wa}'>{a}</div>"
                f"<div class='team {wb}'>{b}</div></div>")
        cols.append(f"<div class='round'><div class='rlabel'>{label}</div>"
                    f"{''.join(cards)}</div>")
    champ = rounds[-1][0][2] if reveal > len(rounds) - 1 else None
    champ_col = (f"<div class='round'><div class='rlabel'>🏆 Champion</div>"
                 f"<div class='match'><div class='team win champ'>{champ}</div></div></div>"
                 if champ else "")
    return f"<div class='bracket'>{''.join(cols)}{champ_col}</div>"


BRACKET_CSS = """
<style>
.bracket { display:flex; gap:14px; overflow-x:auto; padding:6px 2px 14px; }
.round { display:flex; flex-direction:column; justify-content:space-around;
         min-width:130px; gap:8px; }
.rlabel { font-size:.72rem; font-weight:700; text-transform:uppercase;
          color:#888; text-align:center; margin-bottom:4px; }
.match { display:flex; flex-direction:column; gap:2px;
         border:1px solid #e3e3e3; border-radius:8px; overflow:hidden; }
.team { padding:6px 8px; font-size:.8rem; background:#fafafa; }
.team.win { background:#457b9d; color:#fff; font-weight:700; }
.team.champ { background:#e63946; font-size:.9rem; text-align:center; }
</style>
"""

with tab3:
    st.subheader("Watch one tournament play out")
    st.caption("One random simulation, real group stage + knockouts - "
               "click again for a different outcome.")
    st.markdown(BRACKET_CSS, unsafe_allow_html=True)

    if st.button("🎬 Simulate one bracket", type="primary"):
        seeds, rounds = simulate_bracket_pairs(bundle, groups=GROUPS,
                                               live_state=cached_group_state())
        labels = ["Round of 32", "Round of 16", "Quarter-finals",
                  "Semi-finals", "Final"]
        box = st.empty()
        # animate: reveal one more round of winners each step
        for reveal in range(len(rounds) + 2):
            box.markdown(bracket_html(rounds, labels, reveal),
                         unsafe_allow_html=True)
            time.sleep(0.55)
        champ = rounds[-1][0][2]
        st.success(f"🏆 Champion: **{champ}**")


# -------------------------------------------------------------------- Live
with tab4:
    st.subheader("Live tournament")

    # --- top highlight bar: matches being played RIGHT NOW ---
    try:
        from live import live_matches
        now = live_matches()
        if now:
            st.markdown("#### 🔴 Live right now")
            cols = st.columns(len(now))
            for col, m in zip(cols, now):
                col.markdown(
                    f"<div style='background:#fff0f0;border:1px solid #e63946;"
                    f"border-radius:10px;padding:10px;text-align:center'>"
                    f"🔴 <b>{m['minute']}</b><br>{m['home']} "
                    f"<b>{m['home_score']}–{m['away_score']}</b> {m['away']}</div>",
                    unsafe_allow_html=True)
            st.divider()
        else:
            st.info("No matches being played right now.")
    except Exception:
        pass  # live bar is a bonus; never block the rest of the tab

    view = st.radio("View", ["Standings", "Matches"], horizontal=True)
    try:
        if view == "Standings":
            from live import standings_data
            for g in standings_data():
                st.markdown(f"**{g['group']}**")
                st.dataframe(pd.DataFrame(g["table"]), hide_index=True,
                             use_container_width=True)
        else:
            from live import matches_data
            st.dataframe(pd.DataFrame(matches_data()), hide_index=True,
                         use_container_width=True)
    except Exception as e:
        st.error(f"Couldn't reach the API. Is FOOTBALL_DATA_TOKEN set?\n\n{e}")
