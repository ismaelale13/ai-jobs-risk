"""Feature-group ablation: train LightGBM on 2016->2019 without one feature group at a time and
evaluate on 2022->2025. Uses the hyperparameters chosen in src/train.py.

Run:  python -m src.ablation
"""
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from src import config as C
from src.periods import AI, CATEGORICAL, NUMERIC
from src.train import load_periods

GROUPS = {
    "local market": ["log_emp", "log_wage", "lq", "jobs_1000", "rse", "log_area_emp", "nonmetro"],
    "trends": ["prior_local", "has_prior", "prior_national"],
    "task content (O*NET)": ["job_zone"] + list(C.WORK_ACTIVITIES.values()),
    "occupation group": ["major_group"],
    "AI exposure": AI,
}
ALL = NUMERIC + CATEGORICAL + AI


def auc_ci(y, p, groups, n=300):
    rng = np.random.default_rng(C.SEED)
    idx = pd.Series(np.arange(len(y))).groupby(groups.values).indices
    occs = np.array(list(idx))
    vals = []
    for _ in range(n):
        i = np.concatenate([idx[o] for o in rng.choice(occs, len(occs), replace=True)])
        vals.append(roc_auc_score(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def run():
    P = load_periods()
    tr, te = P["train"], P["test"]
    params = joblib.load(C.ROOT / "models" / "lightgbm_with_ai.joblib").get_params()
    y = te[C.TARGET].values
    rows = []
    for name, cols in [("all features", [])] + [(f"without {g}", c) for g, c in GROUPS.items()] \
            + [("only trends + location quotient", None)]:
        feats = ["prior_local", "has_prior", "prior_national", "lq"] if cols is None \
            else [f for f in ALL if f not in cols]
        p = LGBMClassifier(**params).fit(tr[feats], tr[C.TARGET]).predict_proba(te[feats])[:, 1]
        lo, hi = auc_ci(y, p, te[C.GROUP_COL])
        rows.append({"model": name, "n_features": len(feats), "test_auc": roc_auc_score(y, p),
                     "ci_low": lo, "ci_high": hi})
        print(f"  {name:36s} AUC {rows[-1]['test_auc']:.3f} [{lo:.3f}, {hi:.3f}]")
    out = pd.DataFrame(rows).round(4)
    out.to_csv(C.REPORTS / "ablation.csv", index=False)
    return out


if __name__ == "__main__":
    run()
