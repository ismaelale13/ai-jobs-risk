# Which Jobs Are at Risk? An Early-Warning Model for Local Employment Decline in the U.S.

Practical Data Science, WS 2026/27 – Group 5

An early-warning model that uses only information available in May 2022 to predict whether employment
in a U.S. occupation × metro area falls by more than 5 % by May 2025. Since ChatGPT appeared in late
2022, AI exposure scores are often used to judge which jobs are at risk, so the project also tests
whether these scores improve the prediction beyond classic labor-market features.

**Evaluation design (temporal).** The model learns only from the past and is tested on a period it has
never seen:

| Role | Features measured in | Target: change | Trend feature |
|---|---|---|---|
| Training | May 2016 | 2016 → 2019 | 2013 → 2016 |
| Validation (tuning) | May 2019 | 2019 → 2022 | 2016 → 2019 |
| Test (used once) | May 2022 | 2022 → 2025 | 2019 → 2022 |

**Main results (test period 2022 → 2025, 78,413 cells):** LightGBM ROC-AUC 0.66 vs. 0.63 for logistic
regression. Adding AI exposure raises the AUC by only +0.004 (95 % CI +0.001 to +0.006); before
ChatGPT (2019 → 2022) the gain is +0.001 (CI −0.001 to +0.002). Calibrated mean risk 39 % vs. 38 % actual.

**Live dashboard (no installation needed):** https://ai-jobs-risk-jqxycr4vdbhrus6brfaqxh.streamlit.app/

## Run the code

Requirements: Python 3.11 or newer. Everything else is installed from `requirements.txt`
(exact versions pinned). The repository already contains the cached data extracts
(`data/interim/`), so the raw downloads are **not** needed.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py          # ~7 min: dataset, EDA, models, calibration, SHAP, dashboard data, validation
# python run_pipeline.py --skip-robustness   # ~4 min, without step 7
streamlit run app/dashboard.py  # dashboard on http://localhost:8501
```

Single steps can be run on their own, e.g. only the exploratory analysis (~20 s, prints the results and
writes figures to `reports/eda/`):

```bash
python -m src.eda
```

The dashboard can also be started directly (results are included in the repository) without running
the pipeline first.

## Data sources

| Source | Content | License |
|---|---|---|
| BLS OEWS, May 2013, 2016, 2019, 2022, 2025 ("All data"), https://www.bls.gov/oes/tables.htm | Employment and wages by occupation and area | Public domain |
| O\*NET 30.3 Database, https://www.onetcenter.org/database.html | Job zones, work activities | CC BY 4.0 |
| Eloundou et al. (2024), *GPTs are GPTs*, https://github.com/openai/GPTs-are-GPTs | LLM exposure scores per occupation | MIT |
| GeoNames (via `geonamescache`) | Coordinates of principal cities for the map | CC BY 4.0 |

`data/interim/` holds reduced extracts of these files. To rebuild them from scratch, put the original
downloads (`oesm13all.zip`, `oesm16all.zip`, `oesm19all.zip`, `oesm22all.zip`, `oesm25all.zip`, `db_30_3_excel.zip`,
`GPTs-are-GPTs-main.zip`) into `data/raw/` and delete `data/interim/`.

## Pipeline

| Step | File | What it does |
|---|---|---|
| 1 | `src/load.py` | Reads the raw ZIPs, or the cached extracts in `data/interim/` |
| 2 | `src/build_dataset.py` | Merges OEWS 2022/2025 on area + SOC code; keeps metro areas with unchanged definitions, cells with ≥ 100 employees and a reliable 2022 estimate (relative standard error ≤ 20 %); adds 2019→2022 local and national trends, O\*NET features and AI exposure; builds the target |
| 2b | `src/eda.py` | Exploratory analysis: 6 figures, descriptive statistics and summary → `reports/eda/` |
| 3 | `src/periods.py`, `src/train.py` | Builds the same features for 2016→19, 2019→22 and 2022→25; trains on 2016→19, tunes on 2019→22, tests once on 2022→25; logistic regression vs. LightGBM, each without and with AI features; variant retrained on 2016→22; bootstrap CIs over occupations |
| 4 | `src/calibrate.py` | Platt scaling on out-of-fold predictions of the training period; decision threshold; reliability diagram; error analysis |
| 5 | `src/explain.py` | SHAP values, global importance and plots |
| 6 | `src/dashboard_data.py`, `src/geo.py` | Compact table and metro coordinates for the dashboard |
| 7 | `src/robustness.py` | Placebo test (AI gain on 2019→2022 vs. 2022→2025), robustness checks (decline thresholds, single AI measures, employment weighting, without O\*NET), training-window comparison → `reports/robustness/`; `src/ablation.py`: feature-group ablation → `reports/ablation.csv` |
| – | `app/dashboard.py` | Streamlit app (two views: occupation × metro with SHAP reasons, and a map) |

Missing occupation scores (mostly "All Other" and aggregated OEWS codes) are imputed with the mean of
the SOC broad group, then minor group, then major group; the flag `ai_imputed` marks them.

## Outputs (`reports/`)

`dataset_stats.json`, `model_comparison.csv`, `metrics.json`, `error_analysis.csv`,
`shap_importance.csv`, `shap_summary.png`, `shap_ai_gpt4_beta.png`, `calibration.png`.
`*_v1` files hold the first model version (random occupation split, without trends and reliability filter).

**Note on SOC codes:** BLS switched from SOC 2010 to SOC 2018 codes between the 2016 and 2019 files.
Occupations whose code changed drop out of the training period; in the test period 12,976 cells belong to
such codes (AUC 0.64 for them, see `metrics.json`).
