"""Prepare the compact table the dashboard reads: test-period (2022 -> 2025) predictions + SHAP values."""
import pandas as pd

from src import config as C
from src.geo import metro_coordinates

RENAME = {"emp0": "emp_2022", "emp1": "emp_2025", "log_wage": "log_median_wage_2022"}


def run():
    scored = pd.read_parquet(C.PROCESSED / "scored.parquet").rename(columns=RENAME)
    shap_df = pd.read_parquet(C.PROCESSED / "shap_values.parquet")
    keep = ["AREA", "AREA_TITLE", "OCC_CODE", "OCC_TITLE", "emp_2022", "emp_2025", "pct_change", C.TARGET,
            "risk", "risk_raw", "seen_in_training", "log_median_wage_2022", "job_zone", "ai_gpt4_beta",
            "ai_imputed", "wa_computers", "wa_documenting", "wa_creative", "wa_physical", "wa_public"]
    out = pd.concat([scored[keep].reset_index(drop=True), shap_df.astype("float32")], axis=1)
    out.to_parquet(C.PROCESSED / "dashboard.parquet", index=False)
    metro_coordinates(out).to_csv(C.PROCESSED / "metro_coords.csv", index=False)
    return out


if __name__ == "__main__":
    print(run().shape)
