"""Probability calibration and decision threshold.

The models use class_weight="balanced", which pushes predicted probabilities up. We fit Platt scaling
on out-of-fold predictions for the TRAINING period (2016 -> 2019) and apply it to the test period
(2022 -> 2025), which is untouched by the fit. The decision threshold flags the same share of cells as
actually declined in the training period.
We do not calibrate on the validation period 2019 -> 2022: its decline share (46 %) is inflated by
COVID and would push all test probabilities up (tried: mean predicted 46 % vs. 38 % actual).
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

from src import config as C
from src.train import write_error_analysis


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def run():
    va = pd.read_parquet(C.PROCESSED / "train_oof.parquet")
    te = pd.read_parquet(C.PROCESSED / "scored.parquet")

    platt = LogisticRegression(C=1e6).fit(_logit(va["risk_raw"].values), va[C.TARGET])
    joblib.dump(platt, C.ROOT / "models" / "calibrator.joblib")
    va_cal = platt.predict_proba(_logit(va["risk_raw"].values))[:, 1]
    te["risk"] = platt.predict_proba(_logit(te["risk_raw"].values))[:, 1]
    threshold = float(np.quantile(va_cal, 1 - va[C.TARGET].mean()))

    y = te[C.TARGET]
    cal = {
        "fitted_on": "training period 2016->2019, out-of-fold",
        "threshold": threshold,
        "test_accuracy_at_threshold": float(((te["risk"] >= threshold) == y).mean()),
        "test_f1_at_threshold": float(f1_score(y, te["risk"] >= threshold)),
        "test_share_flagged_at_threshold": float((te["risk"] >= threshold).mean()),
        "test_mean_predicted_raw": float(te["risk_raw"].mean()),
        "test_mean_predicted_calibrated": float(te["risk"].mean()),
        "test_decline_share": float(y.mean()),
        "test_brier_raw": float(brier_score_loss(y, te["risk_raw"])),
        "test_brier_calibrated": float(brier_score_loss(y, te["risk"])),
        "test_roc_auc": float(roc_auc_score(y, te["risk"])),  # unchanged: calibration is monotone
    }
    metrics = json.loads((C.REPORTS / "metrics.json").read_text())
    metrics["calibration"] = cal
    (C.REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    te.to_parquet(C.PROCESSED / "scored.parquet", index=False)
    write_error_analysis(threshold)

    fig, ax = plt.subplots(figsize=(5, 5))
    for col, lab in [("risk_raw", "before calibration"), ("risk", "after calibration")]:
        pt, pp = calibration_curve(y, te[col], n_bins=10, strategy="quantile")
        ax.plot(pp, pt, marker="o", label=lab)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax.set_xlabel("Predicted probability of decline")
    ax.set_ylabel("Observed share declined")
    ax.set_title("Calibration on the test period 2022–2025")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.REPORTS / "calibration.png", dpi=150)
    plt.close(fig)
    return cal


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
