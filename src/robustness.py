"""Additional validation on top of the temporal backbone (train 2016->19, test 2022->25).

1. Placebo (pre-ChatGPT): does AI exposure add predictive value for 2019 -> 2022, a period before
   ChatGPT? We compare the AUC gain from the AI features on 2019 -> 2022 with the gain on 2022 -> 2025.
   If it helps equally before and after, the AI score captures older trends, not a ChatGPT effect.
2. Robustness (test 2022 -> 2025): other decline thresholds, single AI measures, employment weighting,
   model without O*NET task features. All models are trained on 2016 -> 2019 only.
3. Training window: which past period gives the best forecast of 2022 -> 2025? (2016-19, 2019-22,
   both pooled), compared with an optimistic same-period cross-validation as a reference.

LightGBM uses the hyperparameters chosen in src/train.py on the validation period.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src import config as C
from src.periods import AI, CATEGORICAL, NUMERIC
from src.train import load_periods

OUT = C.REPORTS / "robustness"
BASE = NUMERIC + CATEGORICAL
WITH_AI = BASE + AI


def lgbm():
    return LGBMClassifier(**joblib.load(C.ROOT / "models" / "lightgbm_with_ai.joblib").get_params())


def fit_predict(train, test, features, target=C.TARGET):
    m = lgbm().fit(train[features], train[target])
    return m.predict_proba(test[features])[:, 1]


def oof_predictions(df, features, target=C.TARGET):
    """Same-period out-of-fold probabilities (occupation-grouped 5-fold CV) - an optimistic reference."""
    p = np.zeros(len(df))
    for tr, va in GroupKFold(n_splits=C.N_FOLDS).split(df, groups=df[C.GROUP_COL]):
        p[va] = lgbm().fit(df.iloc[tr][features], df.iloc[tr][target]).predict_proba(df.iloc[va][features])[:, 1]
    return p


def auc_gain_ci(df, p_a, p_b, target=C.TARGET, weights=None, n=300):
    """AUC(b) - AUC(a) with a 95 % bootstrap CI over occupations."""
    rng = np.random.default_rng(C.SEED)
    idx_by_occ = df.groupby(C.GROUP_COL).indices
    occs = np.array(list(idx_by_occ))
    y = df[target].values
    w = None if weights is None else np.asarray(weights)

    def auc(i, p):
        return roc_auc_score(y[i], p[i], sample_weight=None if w is None else w[i])

    full = np.arange(len(df))
    diffs = []
    for _ in range(n):
        i = np.concatenate([idx_by_occ[o] for o in rng.choice(occs, len(occs), replace=True)])
        diffs.append(auc(i, p_b) - auc(i, p_a))
    return {"auc_without_ai": auc(full, p_a), "auc_with_ai": auc(full, p_b), "gain": auc(full, p_b) - auc(full, p_a),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5))}


def placebo(tr, va, te):
    rows = []
    for name, d in [("2019 -> 2022 (before ChatGPT)", va), ("2022 -> 2025 (after ChatGPT)", te)]:
        pa, pb = fit_predict(tr, d, BASE), fit_predict(tr, d, WITH_AI)
        rows.append({"period": name, "rows": len(d), "decline_share": d[C.TARGET].mean(), **auc_gain_ci(d, pa, pb)})
    res = pd.DataFrame(rows)

    q = []
    for name, d in [("2016-2019", tr), ("2019-2022", va), ("2022-2025", te)]:
        occ = d.groupby(C.GROUP_COL)["ai_gpt4_beta"].first()
        bins = pd.qcut(occ, 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
        t = d.assign(q=d[C.GROUP_COL].map(bins))
        g = t.groupby("q", observed=True).agg(decline_share=(C.TARGET, "mean"), e0=("emp0", "sum"), e1=("emp1", "sum"))
        g["growth"] = g["e1"] / g["e0"] - 1
        q.append(g[["decline_share", "growth"]].add_prefix(f"{name} "))
    return res, pd.concat(q, axis=1)


def robustness(tr, te):
    rows = []
    for thr in [0.0, -0.05, -0.10]:
        a, b = tr.assign(y=(tr["pct_change"] < thr).astype(int)), te.assign(y=(te["pct_change"] < thr).astype(int))
        pa, pb = fit_predict(a, b, BASE, "y"), fit_predict(a, b, WITH_AI, "y")
        rows.append({"check": f"decline threshold {thr:+.0%}", "positive_share": b["y"].mean(),
                     **auc_gain_ci(b, pa, pb, target="y")})
    base_p = fit_predict(tr, te, BASE)
    for label, cols in [("only GPT-4 exposure (beta)", ["ai_gpt4_beta"]),
                        ("only human-rated exposure (beta)", ["ai_human_beta"])]:
        rows.append({"check": label, "positive_share": te[C.TARGET].mean(),
                     **auc_gain_ci(te, base_p, fit_predict(tr, te, BASE + cols))})
    rows.append({"check": "employment-weighted AUC", "positive_share": te[C.TARGET].mean(),
                 **auc_gain_ci(te, base_p, fit_predict(tr, te, WITH_AI), weights=te["emp0"])})
    no_onet = [f for f in BASE if not f.startswith("wa_") and f != "job_zone"]
    rows.append({"check": "without O*NET task features", "positive_share": te[C.TARGET].mean(),
                 **auc_gain_ci(te, fit_predict(tr, te, no_onet), fit_predict(tr, te, no_onet + AI))})
    return pd.DataFrame(rows)


def training_window(tr, va, te):
    both = pd.concat([tr, va], ignore_index=True)
    rows = []
    for name, d in [("2016-2019 (main model)", tr), ("2019-2022", va), ("2016-2022 pooled", both)]:
        p = fit_predict(d, te, WITH_AI)
        rows.append({"trained_on": name, "test_auc_2022_2025": roc_auc_score(te[C.TARGET], p)})
    p = oof_predictions(te, WITH_AI)
    rows.append({"trained_on": "2022-2025 itself (CV, optimistic reference)",
                 "test_auc_2022_2025": roc_auc_score(te[C.TARGET], p)})
    return pd.DataFrame(rows)


def plot(plac, win):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    blue, orange, grid = "#2a78d6", "#eb6834", "#e6e5e1"
    ax = axes[0]
    x = np.arange(len(plac))
    ax.bar(x, plac["gain"], color=[blue, orange], width=0.5)
    ax.errorbar(x, plac["gain"], yerr=[plac["gain"] - plac["ci_low"], plac["ci_high"] - plac["gain"]],
                fmt="none", ecolor="#333", capsize=6, linewidth=1.2)
    ax.axhline(0, color="#888", linewidth=1)
    ax.set_xticks(x, ["2019→2022\nbefore ChatGPT", "2022→2025\nafter ChatGPT"])
    ax.set_title("Placebo: AUC gain from AI exposure (95 % CI)", loc="left", fontsize=11)
    ax.set_ylabel("Δ ROC-AUC (LightGBM, trained 2016→2019)")
    ax = axes[1]
    x = np.arange(len(win))
    ax.bar(x, win["test_auc_2022_2025"], width=0.55, color=[blue, blue, blue, "#b8b6ae"])
    ax.axhline(0.5, color="#888", linestyle="--", linewidth=1)
    ax.set_xticks(x, ["2016→19\n(main)", "2019→22", "2016→22\npooled", "same period\n(CV ref.)"])
    ax.set_ylim(0.45, max(0.75, win["test_auc_2022_2025"].max() + 0.03))
    ax.set_title("Which training window predicts 2022→2025 best?", loc="left", fontsize=11)
    ax.set_ylabel("ROC-AUC on 2022→2025")
    for a in axes:
        for s in ["top", "right"]:
            a.spines[s].set_visible(False)
        a.grid(axis="y", color=grid)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "robustness_summary.png", dpi=160)
    plt.close(fig)


def report(plac, quint, rob, win):
    L = ["=" * 72, "VALIDATION: PLACEBO, ROBUSTNESS, TRAINING WINDOW", "=" * 72]
    L.append("\n1) PLACEBO - does AI exposure help predict decline before ChatGPT as well? (trained on 2016-19)")
    for _, r in plac.iterrows():
        L.append(f"   {r['period']:<32s} AUC without AI {r['auc_without_ai']:.3f} | with AI {r['auc_with_ai']:.3f}"
                 f" | gain {r['gain']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")
    L.append("   Decline share and employment growth by AI exposure quintile:")
    L.append("   " + quint.round(3).to_string().replace("\n", "\n   "))
    L.append("\n2) ROBUSTNESS (train 2016-19, test 2022-25) - AUC gain from AI features")
    for _, r in rob.iterrows():
        L.append(f"   {r['check']:<36s} AUC {r['auc_without_ai']:.3f} -> {r['auc_with_ai']:.3f}"
                 f"  gain {r['gain']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")
    L.append("\n3) TRAINING WINDOW - LightGBM with AI, evaluated on 2022-25")
    for _, r in win.iterrows():
        L.append(f"   {r['trained_on']:<44s} AUC {r['test_auc_2022_2025']:.3f}")
    L.append("\nFiles: reports/robustness/*.csv, robustness_summary.png")
    L.append("=" * 72)
    return "\n".join(L)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    P = load_periods()
    tr, va, te = P["train"], P["valid"], P["test"]
    plac, quint = placebo(tr, va, te)
    rob = robustness(tr, te)
    win = training_window(tr, va, te)
    plac.round(4).to_csv(OUT / "placebo.csv", index=False)
    quint.round(4).to_csv(OUT / "placebo_quintiles.csv")
    rob.round(4).to_csv(OUT / "robustness_checks.csv", index=False)
    win.round(4).to_csv(OUT / "training_window.csv", index=False)
    (OUT / "out_of_time.csv").unlink(missing_ok=True)
    plot(plac, win)
    text = report(plac, quint, rob, win)
    (OUT / "robustness_report.txt").write_text(text)
    (OUT / "robustness_summary.json").write_text(json.dumps(
        {"placebo": plac.to_dict(orient="records"), "robustness": rob.to_dict(orient="records"),
         "training_window": win.to_dict(orient="records")}, indent=2, default=float))
    print(text)
    return plac, rob, win


if __name__ == "__main__":
    run()
