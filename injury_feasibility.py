import pandas as pd, numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import xgboost as xgb
pg=pd.read_pickle("/tmp/injfeas/pg.pkl"); inj=pd.read_pickle("/tmp/injfeas/inj.pkl")
bad=inj[inj.current_status.isin(["Out","Doubtful"])].sort_values(["person_id","game_date"])
listed=set(zip(inj.person_id,inj.game_date))
bad_dates={p:np.array(sorted(g.game_date.values)) for p,g in bad.groupby("person_id")}
df=pd.read_pickle("/tmp/injfeas/df.pkl")
FEATS=["mins_last","mins_7d","mins_14d","games_7d","games_14d","spike","rest","distance_km","tz_shift","altitude","b2b","travel_7d","travel_14d","prior_spells","days_since_listing"]
tr=df[df.season_start<=2023]; va=df[df.season_start==2024]; te=df[df.season_start==2025]
def metrics(y,p):
    p=np.asarray(p); dec=pd.qcut(pd.Series(p).rank(method="first"),10,duplicates="drop").values
    cal=pd.DataFrame({"y":y,"p":p}).groupby(dec,observed=True).agg(n=("y","size"),pred=("p","mean"),actual=("y","mean"))
    top=cal.iloc[-1]
    return dict(auc=roc_auc_score(y,p),pr_auc=average_precision_score(y,p),brier=brier_score_loss(y,p),
        lift_top_decile=float(top.actual/y.mean()),calibration=cal.round(4).to_dict("records"))
res={}
res["base_rate"]=metrics(te.y,np.full(len(te),tr.y.mean()))
lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=0.1))
lr.fit(tr[FEATS].fillna(tr[FEATS].median()),tr.y)
res["logistic"]=metrics(te.y,lr.predict_proba(te[FEATS].fillna(tr[FEATS].median()))[:,1])
# xgb tune on validation small grid
best=None
for depth in [2,3]:
 for lr_ in [0.03,0.06]:
  m=xgb.XGBClassifier(n_estimators=400,max_depth=depth,learning_rate=lr_,subsample=0.8,colsample_bytree=0.8,eval_metric="logloss",n_jobs=2)
  m.fit(tr[FEATS],tr.y); pv=m.predict_proba(va[FEATS])[:,1]; a=roc_auc_score(va.y,pv)
  print("xgb",depth,lr_,"va auc",round(a,4))
  if best is None or a>best[0]: best=(a,m,depth,lr_)
res["xgboost"]=metrics(te.y,best[1].predict_proba(te[FEATS])[:,1]); res["xgb_params"]=dict(depth=best[2],lr=best[3],va_auc=best[0])
imp=pd.Series(best[1].feature_importances_,index=FEATS).sort_values(ascending=False)
res["importance"]=imp.round(3).to_dict()
# group rates test+all
for name,sub in [("all",df),("test",te)]:
    hi=sub[(sub.games_7d>=4)|(sub.mins_7d>=140)]; lo=sub[(sub.games_7d<=2)&(sub.mins_7d<80)]
    res[f"group_{name}"]=dict(high_n=len(hi),high_rate=float(hi.y.mean()),low_n=len(lo),low_rate=float(lo.y.mean()))
    ps=sub[sub.prior_spells>0]; ns=sub[sub.prior_spells==0]
    res[f"prior_{name}"]=dict(prior_n=len(ps),prior_rate=float(ps.y.mean()),none_n=len(ns),none_rate=float(ns.y.mean()))
res["n"]=dict(train=len(tr),validation=len(va),test=len(te),rate_train=float(tr.y.mean()),rate_test=float(te.y.mean()))
print(json.dumps(res,indent=1,default=float))
json.dump(res,open("/tmp/injfeas/results.json","w"),indent=1,default=float)

# Ablations: what carries it?
SETS={"load_only":[f for f in FEATS if f not in ("prior_spells","days_since_listing")],
 "prior_only":["prior_spells","days_since_listing"],
 "minutes_only":["mins_last","mins_7d","mins_14d","spike"]}
for name,fs in SETS.items():
    m=xgb.XGBClassifier(n_estimators=400,max_depth=3,learning_rate=0.06,subsample=0.8,colsample_bytree=0.8,eval_metric="logloss",n_jobs=2)
    m.fit(tr[fs],tr.y); res[name]=metrics(te.y,m.predict_proba(te[fs])[:,1])
    print(name,round(res[name]["auc"],4),round(res[name]["pr_auc"],4),round(res[name]["lift_top_decile"],2))
json.dump(res,open("/tmp/injfeas/results.json","w"),indent=1,default=float)
