"""Offline, chronological backtest and next-month queue builder."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import engineer, simulate, FEATURES, SEED

X = list(FEATURES)
MODELS = ['rule','logistic','xgboost']
K = 20


def fit(df):
    if df.target.isna().any() or df.target.nunique()!=2:
        raise ValueError("Training needs known labels and both outcomes")
    y = df.target.astype(int)
    linear = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    tree = xgb.XGBClassifier(n_estimators=85,learning_rate=.055,max_depth=3,min_child_weight=8,
                             reg_lambda=3,random_state=SEED,n_jobs=1,tree_method="hist")
    return {"logistic":linear.fit(df[X],y),"xgboost":tree.fit(df[X],y)}


def scores(df, models):
    out = df.copy()
    out["rule"] = 2*df.overdue + 3*df.incidents + df.exceptions
    for name,model in models.items():
        out[name] = model.predict_proba(df[X])[:,1].astype(float)
    return out


def top(df, field, k):
    if type(k) is not int or not 1<=k<=df.groupby("forecast").size().min():
        raise ValueError("Review capacity outside available population")
    return df.sort_values(["forecast",field,"control"],ascending=[True,False,True]).groupby("forecast").head(k)


def metrics(df,field,k=K):
    if df.target.isna().any():
        raise ValueError("Cannot evaluate unknown outcomes")
    selected = top(df,field,k)
    hits = int(selected.target.sum())
    total = int(df.target.sum())
    return dict(hits=hits, missed=total-hits, false_alarms=len(selected)-hits, reviewed=len(selected),
                recall=hits/total if total else None, precision=hits/len(selected),
                auc=roc_auc_score(df.target,df[field]) if df.target.nunique()==2 else None,
                ap=average_precision_score(df.target,df[field]) if total else None,
                brier=brier_score_loss(df.target,df[field]) if field!="rule" else None)


def choose(validation):
    return max(["logistic","xgboost"],key=lambda name:metrics(validation,name)["hits"])


def explain(frame,models,field):
    if field=="logistic":
        scale,clf = models[field].steps[0][1], models[field].steps[1][1]
        return scale.transform(frame[X])*clf.coef_[0], float(clf.intercept_[0])
    matrix = xgb.DMatrix(frame[X])
    terms = models[field].get_booster().predict(matrix,pred_contribs=True)
    return terms[:,:-1], float(terms[0,-1])


def drift(train,test):
    result = []
    for f in X:
        base = train[f].mean()
        recent = test[f].mean()
        z = (recent-base)/train[f].std()
        result.append(dict(name=FEATURES[f],train=base,recent=recent,shift=z,flag=bool(abs(z)>=.5)))
    return sorted(result,key=lambda r:-abs(r["shift"]))


def monitoring(df,name):
    bands = pd.cut(df[name],[-1,.05,.10,.20,.40,1])
    return [dict(count=len(g),expected=g[name].mean(),actual=g.target.mean())
            for _,g in df.groupby(bands,observed=True)]


def forecast(history,queue,chosen):
    models = fit(history)
    ranked = scores(queue, models).sort_values([chosen,"control"],ascending=[False,True])
    anomaly = IsolationForest(n_estimators=100,contamination=.05,random_state=SEED,n_jobs=1)
    anomaly.fit(history[X])
    ranked["unusual"] = anomaly.predict(ranked[X])==-1
    terms,bias = explain(ranked,models,chosen)
    if not np.allclose(1/(1+np.exp(-(terms.sum(axis=1)+bias))),ranked[chosen],atol=1e-5):
        raise ValueError("Explanation does not reconstruct probability")
    records = []
    for i,(_,r) in enumerate(ranked.iterrows()):
        records.append(dict(control=r.control,domain=r.domain,probability=r[chosen],
                            anomaly=bool(r.unusual),values=[int(r[x]) for x in X],
                            effects=terms[i].astype(float).tolist()))
    return records,bias


def build():
    raw = simulate()
    frame = engineer(raw)
    train = frame[frame.forecast<"2024-07"]
    val = frame[frame.forecast.between("2024-07","2024-12")]
    development = frame[frame.forecast<"2025-01"]
    test = frame[frame.forecast.between("2025-01","2025-12")]
    validation = scores(val,fit(train))
    winner = choose(validation)
    scored = scores(test,fit(development))
    queue,bias = forecast(frame[frame.target.notna()],frame[frame.forecast=="2026-01"],winner)
    report = dict(seed=SEED,features=list(FEATURES.values()),chosen=winner,capacity=K,
                  samples=dict(training=len(train),validation=len(val),holdout=len(test)),
                  validation={k:metrics(validation,k) for k in MODELS},
                  holdout={k:metrics(scored,k) for k in MODELS},bias=bias,queue=queue,
                  drift=drift(development,test[test.forecast>="2025-10"]),
                  calibration=monitoring(scored,winner),
                  traces=scored[["forecast","control","domain","target",*MODELS]].sort_values(
                      ["forecast","control"]).to_dict(orient="records"))
    return raw,scored,report


def track(results,folder):
    import mlflow
    mlflow.set_tracking_uri((folder/"mlruns").resolve().as_uri())
    mlflow.set_experiment("operational-risk")
    with mlflow.start_run(run_name="fixed-window-backtest"):
        mlflow.log_params(dict(seed=SEED, chosen=results["chosen"], capacity=K, holdout="2025"))
        for stage in ["validation","holdout"]:
            for name,m in results[stage].items():
                mlflow.log_metrics({f"{stage}.{name}.{k}":v for k,v in m.items() if v is not None})
        mlflow.log_artifact(str(folder/"report.json"))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--track",action="store_true",help="Record a local MLflow experiment")
    args.add_argument("--out",type=Path,default=Path("output"))
    opts=args.parse_args()
    raw,scored,result=build()
    opts.out.mkdir(parents=True,exist_ok=True)
    raw.to_csv(opts.out/"synthetic.csv",index=False)
    scored[["forecast","control","domain","target",*MODELS]].to_csv(opts.out/"predictions.csv",index=False)
    (opts.out/"report.json").write_text(json.dumps(result,allow_nan=False),encoding="utf8")
    if opts.track:
        track(result,opts.out)
    print("Validation choice:",result["chosen"])
    print(json.dumps(result["holdout"],indent=2))
