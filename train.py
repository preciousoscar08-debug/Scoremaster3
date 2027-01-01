import argparse, json, joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error
from core import load_matches, build_features, NUM, CAT, score_matrix, outcomes

def model(alpha):
    prep=ColumnTransformer([
      ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),
      ('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=2),CAT)])
    return Pipeline([('prep',prep),('reg',PoissonRegressor(alpha=alpha,max_iter=700,tol=1e-7))])

def evaluate(ph,pa,actual):
    mats=[score_matrix(x,y,rho=-0.06,max_goals=9) for x,y in zip(ph,pa)]
    top3=[[(int(i//m.shape[1]),int(i%m.shape[1])) for i in np.argsort(m.ravel())[::-1][:3]] for m in mats]
    pred=[x[0] for x in top3]
    probs=np.array([outcomes(m) for m in mats])
    y=np.array([0 if h>a else 1 if h==a else 2 for h,a in actual])
    return {'exact_score_accuracy':float(np.mean([x==z for x,z in zip(pred,actual)])),
      'top_3_scoreline_coverage':float(np.mean([actual[i] in top3[i] for i in range(len(actual))])),
      'home_goal_MAE':float(mean_absolute_error([x[0] for x in actual],ph)),
      'away_goal_MAE':float(mean_absolute_error([x[1] for x in actual],pa)),
      'home_draw_away_accuracy':float(np.mean(np.argmax(probs,axis=1)==y))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='match_history.csv'); ap.add_argument('--out',default='scoremaster_final.joblib'); args=ap.parse_args()
    d=load_matches(args.data); f=build_features(d); n=len(f); c1=int(n*.70); c2=int(n*.80)
    tr,va,te=f.iloc[:c1],f.iloc[c1:c2],f.iloc[c2:]
    # Alpha is selected on validation only using Poisson deviance proxy (goal MAE average).
    trials=[]
    for alpha in [0.05,0.15,0.3,0.6,1.2,2.5]:
        h,a=model(alpha),model(alpha); h.fit(tr[NUM+CAT],tr.home_goals); a.fit(tr[NUM+CAT],tr.away_goals)
        ph=np.clip(h.predict(va[NUM+CAT]),.05,7); pa=np.clip(a.predict(va[NUM+CAT]),.05,7)
        score=float(mean_absolute_error(va.home_goals,ph)+mean_absolute_error(va.away_goals,pa))
        trials.append({'alpha':alpha,'validation_goal_MAE_sum':score})
    best=min(trials,key=lambda x:x['validation_goal_MAE_sum'])['alpha']
    h,a=model(best),model(best); h.fit(f.iloc[:c2][NUM+CAT],f.iloc[:c2].home_goals); a.fit(f.iloc[:c2][NUM+CAT],f.iloc[:c2].away_goals)
    ph=np.clip(h.predict(te[NUM+CAT]),.05,7); pa=np.clip(a.predict(te[NUM+CAT]),.05,7)
    actual=list(zip(te.home_goals.astype(int),te.away_goals.astype(int))); ev=evaluate(ph,pa,actual)
    always11=float(np.mean([x==(1,1) for x in actual]))
    report={'matches':n,'leagues':int(d.league.nunique()),'data_start':str(d.date.min()),'data_end':str(d.date.max()),
      'train_matches':len(tr),'validation_matches':len(va),'test_matches':len(te),'test_start':str(te.date.min()),'test_end':str(te.date.max()),
      'selected_alpha':best,'validation_trials':trials,**ev,'always_predict_1_1_baseline':always11,
      'model':'Separate Poisson goal models with pre-match rolling form, home/away splits, league context and Elo.',
      'leakage_control':'Fixtures on the same UTC date use a shared pre-date snapshot; results from that date are applied only after all same-day features are built.',
      'limitations':'Historical data included in this package ends 2026-07-05. This is a small and stale sample for January 2027. Exact-score accuracy is not 90% and must not be treated as guaranteed.'}
    # Refit prospective models on all available history after evaluation.
    fh,fa=model(best),model(best); fh.fit(f[NUM+CAT],f.home_goals); fa.fit(f[NUM+CAT],f.away_goals)
    joblib.dump({'home_model':fh,'away_model':fa,'numeric_features':NUM,'categorical_features':CAT,'trained_rows':len(f),'data_start':str(d.date.min()),'data_end':str(d.date.max()),'alpha':best,'rho':-0.06},args.out)
    with open('evaluation_report.json','w') as fp: json.dump(report,fp,indent=2)
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
