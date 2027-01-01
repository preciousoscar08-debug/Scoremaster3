import pandas as pd
from core import load_matches, build_live_state, live_feature, score_matrix
from football_api import completed_to_frame, fixtures_to_frame

history = load_matches("match_history.csv")
mock = [{
    "status": "FINISHED", "utcDate": "2026-07-06T15:00:00Z",
    "competition": {"code": "PL", "name": "Premier League"},
    "homeTeam": {"name": "Arsenal FC", "shortName": "Arsenal"},
    "awayTeam": {"name": "Chelsea FC", "shortName": "Chelsea"},
    "score": {"fullTime": {"homeTeam": 2, "awayTeam": 1}},
}, {
    "status": "SCHEDULED", "utcDate": "2027-01-02T15:00:00Z",
    "competition": {"code": "PL", "name": "Premier League"},
    "homeTeam": {"name": "Arsenal FC", "shortName": "Arsenal"},
    "awayTeam": {"name": "Chelsea FC", "shortName": "Chelsea"},
    "score": {"fullTime": {"homeTeam": None, "awayTeam": None}},
}]
results = completed_to_frame(mock, history)
fixtures = fixtures_to_frame(mock, history)
assert len(results) == 1 and results.iloc[0].league == "premier"
assert len(fixtures) == 1 and fixtures.iloc[0].home_team == "Arsenal"
state = build_live_state(history)
features = live_feature(state, "premier", "Arsenal", "Chelsea", pd.Timestamp("2027-01-02", tz="UTC"))
assert len(features) == 1
matrix = score_matrix(1.4, 1.1)
assert abs(float(matrix.sum()) - 1.0) < 1e-8
print("SCOREMASTER V4 offline smoke tests passed.")
