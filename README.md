# Precision Agriculture Monitoring – Binôme 9-10: Boosting (XGBoost / LightGBM)

**Team:** HAMADI Imededdine & HOUACHE Hammou (G2) – ENSTA, Master 1, Machine Learning mini-project, 2026-2027

**Task:** supervised multi-class classification of `environmental_condition`
(Optimal, Dry_Stress, Adverse, High_Humidity, Heat_Stress) from IoT soil and weather sensors.

**Dataset:** Kaggle `colabsss/precision-agriculture-monitoring-dataset`, file
`Data/raw/precision_agriculture_dataset.csv` (15,000 rows, 32 columns, one reading every 30 min, 2024-01-01 → 2024-11-08).
The raw file is never modified (SHA-256 in `Data/dataset_manifest.json`). Target column: `environmental_condition`.

**Status:** Part 1 (Steps 1-11) and the final part (Steps A-E) are complete. See `RESULTS_SUMMARY.md` for the
plain-language results, `Report/B09-10_Report.pdf` for the technical report, and
`Learning_Guide/B09-10_Learning_Guide_EN_AR.pdf` for the bilingual (English/Arabic) explanation of everything.

## Where to start (for both of us)

1. `Learning_Guide/B09-10_Learning_Guide_EN_AR.pdf`: read it first. It explains every concept and every step, paragraph by paragraph in English then Arabic, with the questions the teacher may ask.
2. `Web/index.html`: open it in a browser for a visual overview and the quiz.
3. `Presentation/B09-10_Boosting_Presentation.pptx` with `Presentation/PRESENTER_GUIDE.md`: the oral of 15 December (what to say on each slide, who says what, likely questions).
4. `Report/B09-10_Report.pdf`: the technical report (Part 1 + final part A-E).
5. `RESULTS_SUMMARY.md`: all the numbers on two pages.

Before the oral, run at least one script yourself (for example `.venv\Scripts\python Source_Code\run_all.py 06`) and open its output tables, so you can show the code working if asked.

## Installation

Python 3.14 (64-bit). scikit-learn is pinned to 1.7.2 because the newest release's compiled library was blocked by
Windows Smart App Control on our machine. All versions are pinned in `requirements.txt`.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Reproduce everything

```powershell
.venv\Scripts\python Source_Code\run_all.py          # all steps in order (about 2 hours on a laptop)
.venv\Scripts\python Source_Code\run_all.py 08 09    # only some steps, by number prefix
.venv\Scripts\python Source_Code\build_documents.py  # rebuild the report and the learning guide PDFs
```

`run_all.py` runs the scripts below in this order, logs the console output to `Results/run_log.txt` and the start/end
time of each script to `Results/Tables/script_runs.csv`. `random_state = 42` is used for every split, model,
Isolation Forest, DummyClassifier, t-SNE, random search, bootstrap and permutation test.

| Order | Script | What it does |
|---|---|---|
| 1 | `01_clean_eda.py` | Audit, leakage check, univariate/bivariate EDA, outliers (IQR, z, IF, LOF), VIF, clean dataset, `Exploratory_Data.csv` |
| 2 | `02_temporal_spatial.py` | Time axis, sensors/zones, ACF/PACF, Ljung-Box, ADF, seasonality, drift, lead-lag, `Exploratory_temporal.csv` |
| 3 | `03_splits.py` | Development / 24 h gap / locked test, plus stratified 10×3, stratified 5, temporal and group folds |
| 4 | `temporal_features.py` | Causal temporal features (config C5) + `temporal_feature_manifest.json` |
| 5 | `07_multivariate_separability.py` | Correlated pairs > 0.9, PCA, t-SNE, Fisher ratio, silhouette and neighbour overlap per class |
| 6 | `04_train_cv.py` | Step 11: baselines B1-B4, logistic regression, XGBoost, LightGBM × configs C1/C3/C4/C5/CW × 5 CV schemes |
| 7 | `05_ablation.py` | Ablation: n_estimators × learning_rate, max_depth / num_leaves |
| 8 | `06_target_rule_check.py` | Why ~0.99? The target is a threshold rule on 3 sensors |
| 9 | `08_tuning.py` | **A** RandomizedSearchCV, tuned models on 10×3, boosting-round curves, cost analysis |
| 10 | `09_final_test.py` | **B** single evaluation on the locked test set, bootstrap CI, errors, McNemar, calibration |
| 11 | `10_robustness.py` | **C** fold dispersion, schemes, sensor noise, months, zones, distance to thresholds |
| 12 | `11_statistical_tests.py` | **D** Wilcoxon + Holm (3 repetitions), permutation/bootstrap (30 folds), Friedman, McNemar |
| 13 | `12_explainability.py` | **E** permutation importance, TreeSHAP, gain, ranking stability, local explanations, top-k check |
| 14 | `13_consolidate.py` | Writes the 7 standardized CSV files to `Results/B09-10/` and checks their columns |

Shared modules: `config.py` (paths, seed, column lists), `common.py` (leak-free pipelines, Winsorizer, metrics),
`temporal_features.py`.

## Folder contents

| Path | Content |
|---|---|
| `Report/` | `B09-10_Report.pdf` (technical report, English, 15 sections) and its HTML source |
| `Presentation/` | Slides (`.pptx` + `.pdf`), `PRESENTER_GUIDE.md` (what to say on each slide), `build_slides.js` |
| `Learning_Guide/` | `B09-10_Learning_Guide_EN_AR.pdf`: every concept and step explained in English, then Arabic |
| `Source_Code/` | All scripts listed above |
| `Data/raw/` | Original Kaggle file (CSV and zip) |
| `Data/` | Clean data, metadata, cleaning decisions, manifest, temporal features and manifest, split indices, all `splits_*.csv/json`, CV configurations, `final_model_config.json` |
| `Results/B09-10/` | The 7 standardized files: `Exploratory_Data.csv`, `Exploratory_temporal.csv`, `results.csv`, `hyperparameters.csv`, `feature_importance.csv`, `comparisons.csv`, `experiments.csv` |
| `Results/Tables/` | Every other table (EDA, folds, predictions, ablation, tuning, test, robustness, statistics, explanations) |
| `Results/Figures/` | Every figure |
| `Web/index.html` | Interactive project overview with a 26-question quiz (open in a browser) |
| `Course_Documents/` | The instructor's PDF documents |

## Key decisions

- **Target leakage:** `irrigation_status` is `On` for 100% of Dry_Stress rows and 0% of all other rows (Cramér's V = 1.0). It, along with `irrigation_amount_l` and `water_flow_rate_l_min`, which are non-zero only when irrigation is On, is removed from the predictors.
- **Not predictors:** device-health columns (`battery_level_pct`, `signal_strength_dbm`, `sensor_status`) and spatial metadata (`sensor_node_id`, `field_zone`, latitude, longitude). They are kept in `data_metadata.csv`.
- **Outliers:** all values are within physical limits, so nothing is removed. Clipping is tested as config C4, with thresholds learned on training folds only.
- **Splits:** chronological 80% development, a 48-row (24 h) gap, then a 20% final test, used only once in step B. The main CV is stratified 10 folds × 3 repetitions. We also run stratified 5-fold (Step 11 reference), TimeSeriesSplit (5 folds, gap 48) and GroupKFold (5) by sensor and by zone.
- **Spatial groups are not reliable:** every sensor ID appears in all 5 zones, and its coordinates move by up to 2.4°. Group CV is therefore only "unseen label" validation (see `Data/spatial_group_decision.md`).
- **Temporal features:** past values only (lag 1, difference, 3 h past mean) and calendar sin/cos, on the global series (sensor IDs are not stable locations).
- **Leakage prevention:** all learned steps (imputer, winsorizer, scaler, one-hot encoder) live inside a scikit-learn `Pipeline` that is fitted on each training fold.
- **Tuning** is done on the development set only; the final configuration is frozen in `Data/final_model_config.json` before the test set is opened.
- **Statistics** follow section 8 of the assignment (repetition level first). Binôme 15 recomputes the class-wide aggregates; ours are for our own report.

## Git

This folder is a local Git repository. Nothing has been pushed. To publish it to the course repository:

```powershell
git remote add origin <url given by the teacher>
git push -u origin main
```
