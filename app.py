import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from core import load_matches, build_live_state, live_feature, score_matrix, outcomes, NUM, CAT
from football_api import DEFAULT_COMPETITIONS, fetch_matches, completed_to_frame, fixtures_to_frame

BASE = Path(__file__).parent
DATA_PATH = BASE / "match_history.csv"
MODEL_PATH = BASE / "scoremaster_v3.joblib"
REPORT_PATH = BASE / "evaluation_report.json"

st.set_page_config(page_title="SCOREMASTER", page_icon="⚽", layout="wide")

@st.cache_data(show_spinner=False)
def load_data(path_string, modified):
    return load_matches(path_string)

def get_data():
    return load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)

def get_model():
    """Load the bundled model, even if the hosting platform placed files in a subfolder.
    If the model file was omitted during upload, train it from the bundled match history.
    """
    candidates = [MODEL_PATH, Path.cwd() / "scoremaster_v3.joblib"]
    candidates.extend(BASE.rglob("scoremaster_v3.joblib"))
    model_file = next((p for p in candidates if p.is_file()), None)
    if model_file is not None:
        return joblib.load(model_file)

    data_file = DATA_PATH if DATA_PATH.is_file() else next(iter(BASE.rglob("match_history.csv")), None)
    train_file = BASE / "train.py"
    if data_file is None or not train_file.is_file():
        st.error("SCOREMASTER is missing its trained model and cannot find match_history.csv/train.py. Upload the complete app package files together.")
        st.stop()

    output_file = BASE / "scoremaster_v3.joblib"
    st.warning("The trained model file was not included in the deployment. SCOREMASTER is rebuilding it from the bundled historical matches now. This may take a few minutes.")
    try:
        proc = subprocess.run(
            [sys.executable, str(train_file), "--data", str(data_file), "--out", str(output_file)],
            cwd=str(BASE), capture_output=True, text=True, timeout=900
        )
        if proc.returncode != 0 or not output_file.is_file():
            st.error("Automatic model recovery failed. Training output:")
            st.code((proc.stderr or proc.stdout)[-6000:])
            st.stop()
        st.success("SCOREMASTER model rebuilt successfully. Reloading the app.")
        st.rerun()
    except subprocess.TimeoutExpired:
        st.error("Model rebuilding took longer than 15 minutes. Please try again later.")
        st.stop()

def get_report():
    return json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {}

def make_prediction(model, state, league, home, away, match_date):
    dt = pd.Timestamp(match_date)
    if dt.tzinfo is None:
        dt = dt.tz_localize("UTC")
    x = live_feature(state, league, home, away, dt)
    X = x[CAT + NUM]
    lh = float(np.clip(model["home_model"].predict(X)[0], .05, 7))
    la = float(np.clip(model["away_model"].predict(X)[0], .05, 7))
    matrix = score_matrix(lh, la, rho=model.get("rho", -0.06), max_goals=9)
    flat = np.argsort(matrix.ravel())[::-1][:5]
    scores = [(int(i // matrix.shape[1]), int(i % matrix.shape[1]), float(matrix.ravel()[i])) for i in flat]
    hw, draw, aw = outcomes(matrix)
    btts = float(matrix[1:, 1:].sum())
    over25 = float(sum(matrix[i, j] for i in range(10) for j in range(10) if i + j >= 3))
    return x, lh, la, scores, hw, draw, aw, btts, over25

def get_api_token():
    try:
        return st.secrets.get("FOOTBALL_DATA_TOKEN", "")
    except Exception:
        return ""

st.title("⚽ SCOREMASTER")
st.caption("Football scoreline modelling • live fixtures • verified results • model evaluation")

d = get_data()
model = get_model()
state = build_live_state(d)
report = get_report()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Historical matches", f"{len(d):,}")
m2.metric("Competitions in history", f"{d.league.nunique():,}")
m3.metric("Latest stored result", f"{d.date.max():%d %b %Y}")
m4.metric("Model trained through", str(model.get("data_end", "unknown"))[:10])

st.info("Live data requires a free football-data.org API token. The connector only uses competitions included in your provider plan. Live fixtures are not predictions until you press Predict.")

with st.sidebar:
    st.header("Live data connection")
    saved_token = get_api_token()
    api_token = st.text_input("football-data.org API token", value=saved_token, type="password", help="Create a token at football-data.org. You can also store it as FOOTBALL_DATA_TOKEN in Streamlit Secrets.")
    competition_codes = st.text_input("Competition codes", value=DEFAULT_COMPETITIONS, help="Examples: PL,PD,BL1,SA,FL1,DED,PPL,BSA. Availability depends on your API plan.")
    st.caption("The provider applies request limits and competition access rules.")

# DATA UPDATE
st.header("1. Update verified match results")
st.write("Fetches completed results since the latest date in your local history, merges duplicates safely, and lets you download the updated database.")
if st.button("Fetch latest results", type="primary", disabled=not bool(api_token.strip())):
    try:
        start_date = max(d.date.max().date() + timedelta(days=1), date(2020, 1, 1))
        end_date = date.today()
        if start_date > end_date:
            st.success("Your stored history is already current through today. No results needed updating.")
        else:
            with st.spinner(f"Requesting completed matches from {start_date} to {end_date}..."):
                raw = fetch_matches(api_token, competition_codes, start_date, end_date)
                fresh = completed_to_frame(raw, d)
            if fresh.empty:
                st.warning("The API returned no completed results for those competitions and dates. Check plan coverage and competition codes.")
            else:
                old = pd.read_csv(DATA_PATH)
                merged = pd.concat([old, fresh.drop(columns=["source"], errors="ignore")], ignore_index=True)
                merged["date"] = pd.to_datetime(merged["date"], utc=True, errors="coerce")
                merged = merged.dropna(subset=["date", "league", "home_team", "away_team", "home_goals", "away_goals"])
                merged = merged.drop_duplicates(subset=["date", "league", "home_team", "away_team"], keep="last")
                merged = merged.sort_values("date")
                merged.to_csv(DATA_PATH, index=False)
                load_data.clear()
                st.success(f"Added/updated {len(fresh):,} completed results. Database now has {len(merged):,} matches through {merged.date.max().date()}.")
                st.download_button("Download updated historical database", merged.to_csv(index=False).encode(), "scoremaster_updated_history.csv", "text/csv")
                st.warning("New results have been saved in this app's current environment. Retrain the model below before using them for predictions. On free cloud hosting, local file changes may not survive a rebuild/restart, so download the updated CSV. The new data will be loaded on the next app interaction.")
    except Exception as exc:
        st.error(f"Could not update results: {exc}")

st.divider()
st.header("2. Upcoming fixtures")
col_a, col_b = st.columns([1, 2])
fixture_days = col_a.selectbox("Look ahead", [3, 7, 14], index=1, format_func=lambda x: f"Next {x} days")
if col_b.button("Load upcoming fixtures", disabled=not bool(api_token.strip())):
    try:
        raw_fixtures = fetch_matches(api_token, competition_codes, date.today(), date.today() + timedelta(days=fixture_days))
        st.session_state["live_fixtures"] = fixtures_to_frame(raw_fixtures, d)
    except Exception as exc:
        st.error(f"Could not load fixtures: {exc}")

fixtures = st.session_state.get("live_fixtures", pd.DataFrame())
if not fixtures.empty:
    st.dataframe(fixtures.assign(kickoff=fixtures.kickoff.dt.strftime("%d %b %Y %H:%M UTC")), use_container_width=True, hide_index=True)
    labels = [f"{r.kickoff:%d %b %H:%M UTC} | {r.league} | {r.home_team} vs {r.away_team}" for r in fixtures.itertuples()]
    selected = st.selectbox("Choose a fixture to predict", range(len(labels)), format_func=lambda i: labels[i])
    if st.button("Predict selected fixture", type="primary"):
        r = fixtures.iloc[selected]
        x, lh, la, scores, hw, draw, aw, btts, over25 = make_prediction(model, state, r.league, r.home_team, r.away_team, r.kickoff)
        st.subheader(f"{r.home_team} vs {r.away_team}")
        a, b = st.columns(2); a.metric(f"{r.home_team} expected goals", f"{lh:.2f}"); b.metric(f"{r.away_team} expected goals", f"{la:.2f}")
        st.markdown("#### Most likely scorelines")
        for rank, (hg, ag, prob) in enumerate(scores, 1):
            st.write(f"**{rank}. {hg}–{ag}** — {prob:.1%}")
        a, b, c = st.columns(3); a.metric("Home win", f"{hw:.1%}"); b.metric("Draw", f"{draw:.1%}"); c.metric("Away win", f"{aw:.1%}")
        a, b = st.columns(2); a.metric("Both teams to score", f"{btts:.1%}"); b.metric("Over 2.5 goals", f"{over25:.1%}")
        st.caption("Predictions are based on stored historical results and the current model. If the database is stale or a team has little history, reliability is reduced.")
else:
    st.caption("No live fixture list loaded yet. Connect your API token and press Load upcoming fixtures.")

st.divider()
st.header("3. Manual match prediction")
leagues = sorted(d.league.unique())
with st.form("manual_prediction"):
    c1, c2, c3 = st.columns(3)
    league = c1.selectbox("Competition", leagues)
    teams = sorted(set(d.loc[d.league == league, "home_team"]) | set(d.loc[d.league == league, "away_team"]))
    home = c2.selectbox("Home team", teams)
    away = c3.selectbox("Away team", [t for t in teams if t != home])
    match_date = st.date_input("Match date", value=date.today() + timedelta(days=1))
    go = st.form_submit_button("Predict match", use_container_width=True)
if go:
    _, lh, la, scores, hw, draw, aw, btts, over25 = make_prediction(model, state, league, home, away, match_date)
    a, b = st.columns(2); a.metric(f"{home} expected goals", f"{lh:.2f}"); b.metric(f"{away} expected goals", f"{la:.2f}")
    st.write("**Top five exact scores**")
    for rank, (hg, ag, prob) in enumerate(scores, 1): st.write(f"{rank}. {home} {hg}–{ag} {away} — {prob:.1%}")
    a, b, c = st.columns(3); a.metric("Home win", f"{hw:.1%}"); b.metric("Draw", f"{draw:.1%}"); c.metric("Away win", f"{aw:.1%}")
    a, b = st.columns(2); a.metric("BTTS", f"{btts:.1%}"); b.metric("Over 2.5", f"{over25:.1%}")

st.divider()
st.header("4. Retrain and verify")
st.write("Retraining performs chronological train/validation/test evaluation and selects the regularisation setting using validation data. It does not guarantee improved accuracy.")
if st.button("Retrain SCOREMASTER on stored results", type="primary"):
    try:
        with st.spinner("Training and evaluating. This may take a few minutes..."):
            proc = subprocess.run([sys.executable, "train.py", "--data", str(DATA_PATH), "--out", str(MODEL_PATH)], cwd=BASE, capture_output=True, text=True, timeout=900)
        if proc.returncode != 0:
            st.error("Training failed. See details below.")
            st.code(proc.stderr[-6000:] or proc.stdout[-6000:])
        else:
            st.success("Training and holdout evaluation completed. The app will reload with the newly trained model.")
            st.code(proc.stdout[-5000:])
            st.rerun()
    except subprocess.TimeoutExpired:
        st.error("Training exceeded the 15-minute limit. Try a smaller dataset or run train.py on a machine with more resources.")

if report:
    st.header("5. Historical performance (last recorded evaluation)")
    a, b, c, e = st.columns(4)
    a.metric("Exact-score accuracy", f"{report.get('exact_score_accuracy', 0):.1%}")
    b.metric("Top-three coverage", f"{report.get('top_3_scoreline_coverage', 0):.1%}")
    c.metric("1X2 accuracy", f"{report.get('home_draw_away_accuracy', 0):.1%}")
    e.metric("Always 1–1 baseline", f"{report.get('always_predict_1_1_baseline', 0):.1%}")
    st.caption(f"Holdout: {report.get('test_matches', 0):,} matches, {str(report.get('test_start', ''))[:10]} to {str(report.get('test_end', ''))[:10]}. These are historical test results, not a guarantee of future performance.")

st.caption("SCOREMASTER is an experimental statistical prediction tool, not betting advice. Exact-score predictions are inherently difficult; never treat probabilities as guarantees.")
