"""Train and evaluate the models with a temporal design (the backbone of the evaluation).

An early-warning model must work on a period it has never seen. We therefore split by TIME:

    train       features May 2016 -> target change 2016-2019   (trend 2013-2016)
    validation  features May 2019 -> target change 2019-2022   (tuning, calibration, threshold)
    test        features May 2022 -> target change 2022-2025   (touched once, at the end)

Each model (logistic regression baseline, LightGBM) is trained with and without the AI exposure
features. Hyperparameters are chosen on the validation period. The final models are trained on the
training period only, so the test result is a true "predict the future from the past" result.
A second variant, retrained on 2016-2019 + 2019-2022 with the same settings, shows what retraining
with the newest BLS release would add.
"""
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as C
from src.periods import AI, CATEGORICAL, NUMERIC, build_period

FEATURE_SETS = {"without_ai": NUMERIC + CATEGORICAL, "with_ai": NUMERIC + CATEGORICAL + AI}
PERIODS = {"train": (2013, 2016, 2019), "valid": (2016, 2019, 2022), "test": (2019, 2022, 2025)}

LGBM_GRID = {
    "n_estimators": [200, 400, 700],
    "learning_rate": [0.02, 0.05],
    "num_leaves": [15, 31, 63],
    "min_child_samples": [50, 200, 500],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "subsample": [0.8, 1.0],
    "subsample_freq": [1],
    "reg_lambda": [0.0, 1.0, 5.0],
}
LOGREG_GRID = [{"clf__C": c} for c in [0.01, 0.1, 1.0]]


def load_periods():
    """Build (or read cached) modelling tables for the three periods, with aligned categories."""
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (tp, t0, t1) in PERIODS.items():
        path = C.PROCESSED / f"period_{t0}_{t1}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
        else:
            df = build_period(tp, t0, t1)
            df.to_parquet(path, index=False)
        df["period"] = f"{t0}-{t1}"
        out[name] = df
    cats = sorted(set().union(*[set(d["major_group"].astype(str)) for d in out.values()]))
    for d in out.values():
        d["major_group"] = pd.Categorical(d["major_group"].astype(str), categories=cats)
    return out


def _logreg_for(features):
    num = [f for f in features if f not in CATEGORICAL]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(class_weight="balanced", max_iter=3000))])


def lgbm(**params):
    return LGBMClassifier(class_weight="balanced", random_state=C.SEED, verbose=-1, n_jobs=-1, **params)


def candidates(model_name, features):
    if model_name == "logreg":
        return [(_logreg_for(features).set_params(**p), p) for p in LOGREG_GRID]
    grid = ParameterSampler(LGBM_GRID, n_iter=20, random_state=C.SEED)
    return [(lgbm(**p), p) for p in grid]


def metrics(y, p, thr=0.5):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "f1": f1_score(y, p >= thr), "accuracy": accuracy_score(y, p >= thr)}


def bootstrap_auc_diff(df, p_a, p_b, n=500):
    """95 % CI of AUC(b) - AUC(a), resampling occupations (the unit of dependence)."""
    rng = np.random.default_rng(C.SEED)
    idx_by_occ = df.groupby(C.GROUP_COL).indices
    occs = np.array(list(idx_by_occ))
    y = df[C.TARGET].values
    point = roc_auc_score(y, p_b) - roc_auc_score(y, p_a)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([idx_by_occ[o] for o in rng.choice(occs, len(occs), replace=True)])
        diffs.append(roc_auc_score(y[idx], p_b[idx]) - roc_auc_score(y[idx], p_a[idx]))
    return [float(point), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def error_analysis(test, p, thr):
    t = test.assign(pred=p, wrong=((p >= thr).astype(int) != test[C.TARGET]).astype(int))
    t["metro_size"] = pd.qcut(t["log_area_emp"], 3, labels=["small", "medium", "large"])
    t["seen_in_training"] = t["seen_in_training"].map({1: "occupation in 2016-19 data", 0: "new / recoded occupation"})

    def agg(g):
        auc = roc_auc_score(g[C.TARGET], g["pred"]) if g[C.TARGET].nunique() > 1 else np.nan
        return pd.Series({"rows": len(g), "occupations": g[C.GROUP_COL].nunique(),
                          "decline_rate": g[C.TARGET].mean(), "error_rate": g["wrong"].mean(), "roc_auc": auc})

    out = []
    for col in ["major_group", "metro_size", "nonmetro", "ai_imputed", "seen_in_training"]:
        r = t.groupby(col, observed=True).apply(agg, include_groups=False).reset_index() \
            .rename(columns={col: "value"})
        r["value"] = r["value"].astype(str)
        r.insert(0, "dimension", col)
        out.append(r)
    return pd.concat(out).round(3)


def run():
    C.REPORTS.mkdir(exist_ok=True)
    (C.ROOT / "models").mkdir(exist_ok=True)
    P = load_periods()
    tr, va, te = P["train"], P["valid"], P["test"]
    for n, d in P.items():
        print(f"    {n:5s} {d['period'].iloc[0]}: {len(d):,} rows, {d[C.GROUP_COL].nunique()} occupations, "
              f"decline share {d[C.TARGET].mean():.1%}")

    results, preds_va, preds_te, final = [], {}, {}, {}
    for model_name in ["logreg", "lightgbm"]:
        for fs_name, feats in FEATURE_SETS.items():
            # 1) tuning: fit on 2016-19, score on 2019-22
            scored = []
            for est, params in candidates(model_name, feats):
                m = clone(est).fit(tr[feats], tr[C.TARGET])
                scored.append((roc_auc_score(va[C.TARGET], m.predict_proba(va[feats])[:, 1]), params, m))
            val_auc, params, model = max(scored, key=lambda s: s[0])
            key = f"{model_name}_{fs_name}"
            preds_va[key] = model.predict_proba(va[feats])[:, 1]
            # 2) test: the same model (trained on 2016-19 only) predicts 2022-25
            preds_te[key] = model.predict_proba(te[feats])[:, 1]
            # 3) variant: retrain on 2016-19 + 2019-22 with the chosen settings
            both = pd.concat([tr, va], ignore_index=True)
            m2 = clone(model).fit(both[feats], both[C.TARGET])
            auc_retrained = roc_auc_score(te[C.TARGET], m2.predict_proba(te[feats])[:, 1])
            final[key] = model
            joblib.dump(model, C.ROOT / "models" / f"{key}.joblib")
            results.append({"model": model_name, "features": fs_name, "valid_roc_auc": val_auc,
                            **metrics(te[C.TARGET], preds_te[key]),
                            "test_roc_auc_retrained_2016_2022": auc_retrained, "best_params": params})
            print(f"    {key:24s} valid_auc={val_auc:.3f} test_auc={results[-1]['roc_auc']:.3f}"
                  f" (retrained on 2016-22: {auc_retrained:.3f})")

    res = pd.DataFrame(results)
    res.drop(columns="best_params").round(4).to_csv(C.REPORTS / "model_comparison.csv", index=False)

    train_occ = set(tr[C.GROUP_COL])
    te = te.assign(seen_in_training=te[C.GROUP_COL].isin(train_occ).astype(int))
    unseen = te["seen_in_training"].values == 0
    best = preds_te["lightgbm_with_ai"]
    summary = {
        "design": "temporal: train 2016->2019, validate 2019->2022, test 2022->2025",
        "periods": {n: {"rows": len(d), "occupations": int(d[C.GROUP_COL].nunique()),
                        "areas": int(d["AREA"].nunique()), "decline_share": float(d[C.TARGET].mean())}
                    for n, d in P.items()},
        "n_test_rows": len(te), "n_test_occupations": int(te[C.GROUP_COL].nunique()),
        "test_decline_share": float(te[C.TARGET].mean()),
        "test_rows_new_occupations": int(unseen.sum()),
        "test_auc_new_occupations_lgbm": float(roc_auc_score(te.loc[unseen, C.TARGET], best[unseen]))
        if unseen.sum() > 100 else None,
        "results": res.to_dict(orient="records"),
        "lgbm_auc_gain_from_ai": bootstrap_auc_diff(te, preds_te["lightgbm_without_ai"], best),
        "lgbm_vs_logreg_auc_gain": bootstrap_auc_diff(te, preds_te["logreg_with_ai"], best),
    }
    (C.REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))

    # predictions for calibration: out-of-fold on the training period (occupation-grouped CV)
    feats, model = FEATURE_SETS["with_ai"], final["lightgbm_with_ai"]
    oof = np.zeros(len(tr))
    for i, j in GroupKFold(n_splits=C.N_FOLDS).split(tr, groups=tr[C.GROUP_COL]):
        oof[j] = clone(model).fit(tr.iloc[i][feats], tr.iloc[i][C.TARGET]).predict_proba(tr.iloc[j][feats])[:, 1]
    tr.assign(risk_raw=oof).to_parquet(C.PROCESSED / "train_oof.parquet", index=False)
    va.assign(risk_raw=preds_va["lightgbm_with_ai"]).to_parquet(C.PROCESSED / "valid_scored.parquet", index=False)
    scored_te = te.assign(risk_raw=best, risk=best)
    scored_te.to_parquet(C.PROCESSED / "scored.parquet", index=False)
    return summary, final["lightgbm_with_ai"], scored_te


def write_error_analysis(thr):
    te = pd.read_parquet(C.PROCESSED / "scored.parquet")
    error_analysis(te, te["risk"].values, thr).to_csv(C.REPORTS / "error_analysis.csv", index=False)


if __name__ == "__main__":
    run()
