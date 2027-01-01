"""football-data.org v4 connector for SCOREMASTER.
Requires a personal API token from football-data.org.
"""
from datetime import date
import difflib
import re
import unicodedata
import requests
import pandas as pd

BASE_URL = "https://api.football-data.org/v4"
DEFAULT_COMPETITIONS = "PL,PD,BL1,SA,FL1,DED,PPL,BSA"
# Names used by the bundled historical results for these domestic leagues.
LEAGUE_SLUGS = {"PL": "premier", "PD": "spain1", "BL1": "germany1", "SA": "italy1",
                "FL1": "france1", "DED": "holland1", "PPL": "portugal1", "BSA": "brazil1"}
FINISHED = {"FINISHED", "AET", "PEN"}


def _get(endpoint: str, token: str, params=None):
    response = requests.get(
        f"{BASE_URL}/{endpoint.lstrip('/')}",
        headers={"X-Auth-Token": token.strip()},
        params=params or {},
        timeout=35,
    )
    if response.status_code == 401:
        raise RuntimeError("The football-data.org token was rejected. Check the token and try again.")
    if response.status_code == 403:
        raise RuntimeError("Your API plan may not include one or more selected competitions or this date range.")
    if response.status_code == 429:
        raise RuntimeError("The football-data.org request limit was reached. Wait before trying again.")
    response.raise_for_status()
    return response.json()


def fetch_matches(token: str, competitions: str, start: date, end: date) -> list[dict]:
    codes = ",".join(x.strip().upper() for x in competitions.split(",") if x.strip())
    if not codes:
        raise ValueError("Enter at least one competition code, for example PL,PD,BL1.")
    payload = _get("matches", token, {
        "competitions": codes,
        "dateFrom": start.isoformat(),
        "dateTo": end.isoformat(),
    })
    return payload.get("matches", [])


def _normalise_name(value: str) -> str:
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"\b(fc|cf|afc|sc|ac|club)\b", "", value.lower())
    return re.sub(r"[^a-z0-9]", "", value)


def _canonical_team(team_obj: dict, league: str, history: pd.DataFrame | None) -> str:
    name = (team_obj or {}).get("name") or "Unknown"
    short = (team_obj or {}).get("shortName")
    if history is None or history.empty or league not in set(history.league.astype(str)):
        return short or name
    known = sorted(set(history.loc[history.league.astype(str) == league, "home_team"].astype(str)) |
                   set(history.loc[history.league.astype(str) == league, "away_team"].astype(str)))
    candidates = [x for x in (short, name) if x]
    normalised = {_normalise_name(x): x for x in known}
    for candidate in candidates:
        key = _normalise_name(candidate)
        if key in normalised:
            return normalised[key]
    # Only use a fuzzy alias when the match is reasonably strong; otherwise
    # retain the API's short name so the app transparently treats it as new.
    best_name, best_ratio = None, 0.0
    for candidate in candidates:
        key = _normalise_name(candidate)
        for old_key, old_name in normalised.items():
            ratio = difflib.SequenceMatcher(None, key, old_key).ratio()
            if ratio > best_ratio:
                best_name, best_ratio = old_name, ratio
    return best_name if best_ratio >= 0.78 else (short or name)


def _league_name(competition: dict) -> str:
    code = (competition or {}).get("code") or ""
    return LEAGUE_SLUGS.get(code, (competition or {}).get("name") or code or "Unknown")


def completed_to_frame(matches: list[dict], history: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for m in matches:
        if m.get("status") not in FINISHED:
            continue
        score = (m.get("score") or {}).get("fullTime") or {}
        hg, ag = score.get("homeTeam"), score.get("awayTeam")
        comp = m.get("competition") or {}
        league = _league_name(comp)
        home_obj, away_obj = m.get("homeTeam") or {}, m.get("awayTeam") or {}
        home = _canonical_team(home_obj, league, history)
        away = _canonical_team(away_obj, league, history)
        if hg is None or ag is None or not home or not away:
            continue
        rows.append({
            "date": m.get("utcDate"),
            "league": league,
            "home_team": home,
            "away_team": away,
            "home_goals": int(hg),
            "away_goals": int(ag),
            "source": "football-data.org",
        })
    if not rows:
        return pd.DataFrame(columns=["date", "league", "home_team", "away_team", "home_goals", "away_goals", "source"])
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="coerce")
    return frame.dropna(subset=["date"]).reset_index(drop=True)


def fixtures_to_frame(matches: list[dict], history: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for m in matches:
        if m.get("status") not in {"SCHEDULED", "TIMED", "IN_PLAY", "PAUSED"}:
            continue
        comp = m.get("competition") or {}
        league = _league_name(comp)
        home = _canonical_team(m.get("homeTeam") or {}, league, history)
        away = _canonical_team(m.get("awayTeam") or {}, league, history)
        if not home or not away:
            continue
        rows.append({
            "kickoff": m.get("utcDate"),
            "league": league,
            "competition_code": comp.get("code") or "",
            "home_team": home,
            "away_team": away,
            "status": m.get("status"),
        })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["kickoff"] = pd.to_datetime(frame["kickoff"], utc=True, errors="coerce")
        frame = frame.dropna(subset=["kickoff"]).sort_values("kickoff")
    return frame.reset_index(drop=True)
