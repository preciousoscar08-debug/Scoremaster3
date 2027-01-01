from collections import defaultdict, deque
import numpy as np
import pandas as pd
from scipy.stats import poisson

NUM = ['h_gf5','h_ga5','h_gf10','h_ga10','h_home_gf5','h_home_ga5','a_gf5','a_ga5','a_gf10','a_ga10','a_away_gf5','a_away_ga5','h_mean_gf','h_mean_ga','a_mean_gf','a_mean_ga','h_played','a_played','league_home_avg','league_away_avg','h_rest','a_rest','elo_home','elo_away','elo_diff','elo_home_win_expect','elo_away_win_expect']
CAT = ['league','home_team','away_team']

def load_matches(path_or_buffer):
    d = pd.read_csv(path_or_buffer)
    required = ['date','league','home_team','away_team','home_goals','away_goals']
    missing = [c for c in required if c not in d.columns]
    if missing: raise ValueError("Missing required columns: " + ", ".join(missing))
    d['date'] = pd.to_datetime(d.date, utc=True, errors='coerce')
    d['home_goals'] = pd.to_numeric(d.home_goals, errors='coerce')
    d['away_goals'] = pd.to_numeric(d.away_goals, errors='coerce')
    d = d.dropna(subset=required).copy()
    d = d[(d.home_goals >= 0) & (d.away_goals >= 0)]
    d[['home_goals','away_goals']] = d[['home_goals','away_goals']].astype(int)
    d[['league','home_team','away_team']] = d[['league','home_team','away_team']].astype(str)
    return d.sort_values('date', kind='stable').reset_index(drop=True)

def build_features(df):
    """Build leakage-safe pre-match features. Fixtures on the same UTC date
    all see the state from before that date; their results are applied afterward.
    """
    teams = defaultdict(lambda: {'gf':deque(maxlen=10),'ga':deque(maxlen=10),
        'hgf':deque(maxlen=5),'hga':deque(maxlen=5),'agf':deque(maxlen=5),'aga':deque(maxlen=5),
        'n':0,'sgf':0.0,'sga':0.0,'last':None,'elo':1500.0})
    leagues = defaultdict(lambda: {'h':deque(maxlen=100),'a':deque(maxlen=100)})
    all_h, all_a, rows = [], [], []
    d = df.sort_values('date', kind='stable').reset_index(drop=True)
    for _, day in d.groupby(d.date.dt.date, sort=True):
        pending = []
        for r in day.itertuples(index=False):
            lg, ht, at, dt = str(r.league), str(r.home_team), str(r.away_team), r.date
            hg, ag = int(r.home_goals), int(r.away_goals)
            H, A, L = teams[(lg,ht)], teams[(lg,at)], leagues[lg]
            lha = float(np.mean(L['h'])) if L['h'] else (float(np.mean(all_h)) if all_h else 1.35)
            laa = float(np.mean(L['a'])) if L['a'] else (float(np.mean(all_a)) if all_a else 1.10)
            eh = 1/(1+10**((A['elo']-(H['elo']+65))/400))
            def rest(S):
                return min(max((dt-S['last']).total_seconds()/86400,0),60) if S['last'] is not None else 7.0
            rows.append({'date':dt,'league':lg,'home_team':ht,'away_team':at,'home_goals':hg,'away_goals':ag,
              'h_gf5':float(np.mean(list(H['gf'])[-5:])) if H['gf'] else lha,
              'h_ga5':float(np.mean(list(H['ga'])[-5:])) if H['ga'] else laa,
              'h_gf10':float(np.mean(H['gf'])) if H['gf'] else lha,
              'h_ga10':float(np.mean(H['ga'])) if H['ga'] else laa,
              'h_home_gf5':float(np.mean(H['hgf'])) if H['hgf'] else lha,
              'h_home_ga5':float(np.mean(H['hga'])) if H['hga'] else laa,
              'a_gf5':float(np.mean(list(A['gf'])[-5:])) if A['gf'] else laa,
              'a_ga5':float(np.mean(list(A['ga'])[-5:])) if A['ga'] else lha,
              'a_gf10':float(np.mean(A['gf'])) if A['gf'] else laa,
              'a_ga10':float(np.mean(A['ga'])) if A['ga'] else lha,
              'a_away_gf5':float(np.mean(A['agf'])) if A['agf'] else laa,
              'a_away_ga5':float(np.mean(A['aga'])) if A['aga'] else lha,
              'h_mean_gf':H['sgf']/H['n'] if H['n'] else lha,
              'h_mean_ga':H['sga']/H['n'] if H['n'] else laa,
              'a_mean_gf':A['sgf']/A['n'] if A['n'] else laa,
              'a_mean_ga':A['sga']/A['n'] if A['n'] else lha,
              'h_played':H['n'],'a_played':A['n'],'league_home_avg':lha,'league_away_avg':laa,
              'h_rest':rest(H),'a_rest':rest(A),'elo_home':H['elo'],'elo_away':A['elo'],
              'elo_diff':H['elo']-A['elo'],'elo_home_win_expect':eh,'elo_away_win_expect':1-eh})
            pending.append((lg,ht,at,dt,hg,ag))
        for lg,ht,at,dt,hg,ag in pending:
            H,A,L=teams[(lg,ht)],teams[(lg,at)],leagues[lg]
            eh=1/(1+10**((A['elo']-(H['elo']+65))/400))
            result=1.0 if hg>ag else (0.5 if hg==ag else 0.0)
            delta=22*(result-eh); H['elo']+=delta; A['elo']-=delta
            H['gf'].append(hg); H['ga'].append(ag); H['hgf'].append(hg); H['hga'].append(ag)
            A['gf'].append(ag); A['ga'].append(hg); A['agf'].append(ag); A['aga'].append(hg)
            for S,gf,ga in ((H,hg,ag),(A,ag,hg)):
                S['n']+=1; S['sgf']+=gf; S['sga']+=ga; S['last']=dt
            L['h'].append(hg); L['a'].append(ag); all_h.append(hg); all_a.append(ag)
    return pd.DataFrame(rows)

def build_live_state(df):
    # A state-only version: add a dummy feature pass then return the last state.
    teams = defaultdict(lambda: {'gf':deque(maxlen=10),'ga':deque(maxlen=10),
        'hgf':deque(maxlen=5),'hga':deque(maxlen=5),'agf':deque(maxlen=5),'aga':deque(maxlen=5),
        'n':0,'sgf':0.0,'sga':0.0,'last':None,'elo':1500.0})
    leagues = defaultdict(lambda: {'h':deque(maxlen=100),'a':deque(maxlen=100)})
    all_h, all_a = [], []
    for r in df.itertuples(index=False):
        lg, ht, at, dt = str(r.league), str(r.home_team), str(r.away_team), r.date
        hg, ag = int(r.home_goals), int(r.away_goals)
        H, A, L = teams[(lg,ht)], teams[(lg,at)], leagues[lg]
        eh = 1/(1+10**((A['elo']-(H['elo']+65))/400))
        result = 1.0 if hg>ag else (0.5 if hg==ag else 0.0)
        delta = 22*(result-eh); H['elo']+=delta; A['elo']-=delta
        H['gf'].append(hg); H['ga'].append(ag); H['hgf'].append(hg); H['hga'].append(ag)
        A['gf'].append(ag); A['ga'].append(hg); A['agf'].append(ag); A['aga'].append(hg)
        for S,gf,ga in ((H,hg,ag),(A,ag,hg)):
            S['n']+=1; S['sgf']+=gf; S['sga']+=ga; S['last']=dt
        L['h'].append(hg); L['a'].append(ag); all_h.append(hg); all_a.append(ag)
    return teams, leagues, (float(np.mean(all_h)) if all_h else 1.35), (float(np.mean(all_a)) if all_a else 1.10)

def live_feature(state, league, home, away, match_date):
    teams, leagues, gh, ga = state
    H, A, L = teams[(league,home)], teams[(league,away)], leagues[league]
    lha = float(np.mean(L['h'])) if L['h'] else gh
    laa = float(np.mean(L['a'])) if L['a'] else ga
    eh = 1/(1+10**((A['elo']-(H['elo']+65))/400))
    def rest(S):
        return min(max((match_date-S['last']).total_seconds()/86400,0),60) if S['last'] is not None else 7.0
    row={'league':league,'home_team':home,'away_team':away,
      'h_gf5':float(np.mean(list(H['gf'])[-5:])) if H['gf'] else lha,
      'h_ga5':float(np.mean(list(H['ga'])[-5:])) if H['ga'] else laa,
      'h_gf10':float(np.mean(H['gf'])) if H['gf'] else lha,
      'h_ga10':float(np.mean(H['ga'])) if H['ga'] else laa,
      'h_home_gf5':float(np.mean(H['hgf'])) if H['hgf'] else lha,
      'h_home_ga5':float(np.mean(H['hga'])) if H['hga'] else laa,
      'a_gf5':float(np.mean(list(A['gf'])[-5:])) if A['gf'] else laa,
      'a_ga5':float(np.mean(list(A['ga'])[-5:])) if A['ga'] else lha,
      'a_gf10':float(np.mean(A['gf'])) if A['gf'] else laa,
      'a_ga10':float(np.mean(A['ga'])) if A['ga'] else lha,
      'a_away_gf5':float(np.mean(A['agf'])) if A['agf'] else laa,
      'a_away_ga5':float(np.mean(A['aga'])) if A['aga'] else lha,
      'h_mean_gf':H['sgf']/H['n'] if H['n'] else lha,
      'h_mean_ga':H['sga']/H['n'] if H['n'] else laa,
      'a_mean_gf':A['sgf']/A['n'] if A['n'] else laa,
      'a_mean_ga':A['sga']/A['n'] if A['n'] else lha,
      'h_played':H['n'],'a_played':A['n'],'league_home_avg':lha,'league_away_avg':laa,
      'h_rest':rest(H),'a_rest':rest(A),'elo_home':H['elo'],'elo_away':A['elo'],
      'elo_diff':H['elo']-A['elo'],'elo_home_win_expect':eh,'elo_away_win_expect':1-eh}
    return pd.DataFrame([row])

def score_matrix(lh, la, rho=-0.06, max_goals=9):
    m=np.outer(poisson.pmf(np.arange(max_goals+1),max(lh,0.05)),
               poisson.pmf(np.arange(max_goals+1),max(la,0.05)))
    m[0,0]*=max(.01,1-lh*la*rho)
    m[0,1]*=max(.01,1+lh*rho)
    m[1,0]*=max(.01,1+la*rho)
    m[1,1]*=max(.01,1-rho)
    return m/m.sum()

def outcomes(m):
    hw=sum(m[i,j] for i in range(m.shape[0]) for j in range(m.shape[1]) if i>j)
    dr=float(np.trace(m))
    aw=sum(m[i,j] for i in range(m.shape[0]) for j in range(m.shape[1]) if i<j)
    s=hw+dr+aw
    return hw/s, dr/s, aw/s
