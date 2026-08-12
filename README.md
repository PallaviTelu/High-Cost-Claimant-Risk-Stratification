# High-Cost Claimant Risk Stratification — Oscar Health Portfolio Project

Member-level risk model predicting which health plan members become
high-cost claimants (top 20% of spend) the following year, built on
synthetic multi-payer claims data, served via a FastAPI endpoint and
visualized in a standalone dashboard.

## Why this project
Built to demonstrate claims-data pipeline, risk-modeling, and validation
skills relevant to health insurance data science work: multi-source
claims ingestion, SQL feature engineering with CTEs/window functions,
imbalanced-classification handling, SHAP interpretability, and a served
model with a dashboard view.

## Data source
Generated locally with **Synthea** (https://github.com/synthetichealth/synthea),
an open-source synthetic patient/claims simulator (MITRE). Simulated a
population of 400 Indiana patients (459 total records with full lifetime
histories), producing realistic claims, encounters, conditions, and
payer-transition data across mixed payers — Medicare, Medicaid, Dual
Eligible, and a commercial payer (Humana) — rather than single-payer
Medicare-only data.

### Reproduce the raw data
```bash
git clone https://github.com/synthetichealth/synthea.git
cd synthea
# enable CSV export in src/main/resources/synthea.properties:
#   exporter.csv.export = true
./gradlew build -x test
java -jar build/libs/synthea-with-dependencies.jar -p 400 Indiana
```
Or download a prebuilt jar from the project's GitHub Releases (e.g. v3.3.0)
and skip the Gradle build. Output lands in `output/csv/`.

## Pipeline

```
Synthea CSVs → load_db.py → SQLite (claims.db)
                                 │
                                 ▼
                    sql/build_features.sql (CTEs + window functions)
                                 │
                                 ▼
                    patient_year_panel (6,299 rows, 453 patients)
                                 │
                                 ▼
                         train_model.py (XGBoost)
                                 │
                    ┌────────────┴────────────┐
                    ▼                          ▼
           shap_analysis.py            model.joblib
           (interpretability)                 │
                                               ▼
                                    app/main.py (FastAPI)
                                               │
                                               ▼
                                     dashboard.html
```

### 1. `load_db.py`
Loads Synthea CSV output into a SQLite database with indexes on join keys.

### 2. `sql/build_features.sql`
CTE + window-function pipeline turning per-claim/per-encounter rows into
a patient-year panel: annual utilization (encounters, inpatient/ER
counts), cost, active chronic condition counts, and prior-year lag
features (`LAG()`), with a forward-looking `next_year_cost` (`LEAD()`)
for labeling.

### 3. `train_model.py`
Labels each patient-year as high-cost-claimant if `next_year_cost` falls
in the top 20% for that calendar year (computed within-year to control
for cost inflation across decades of simulated history). Trains an
XGBoost classifier with `scale_pos_weight` for class imbalance, 5-fold
cross-validation, and evaluates at a top-20%-predicted-risk operating
threshold instead of the default (and wrong, for this imbalance) 0.5 cutoff.

**Results:** Test ROC-AUC 0.79 &middot; at the top-20%-risk threshold: precision 0.52, recall 0.54

### 4. `shap_analysis.py`
SHAP TreeExplainer on the held-out test set. Top drivers: total payer
coverage, total claim cost, age, gender, prior-year cost, active
condition count — consistent with how real payer risk-adjustment models
weight utilization history.

### 5. `app/main.py` — FastAPI service
```bash
uvicorn app.main:app --reload --port 8000
# docs at http://localhost:8000/docs
```
- `GET /health`
- `POST /predict` — takes member features, returns risk score + tier
- `GET /risk-summary` — aggregate population stats

### 6. `dashboard.html`
Standalone, self-contained dashboard (Chart.js via CDN, no build step,
no server needed) showing population risk distribution, SHAP drivers,
and cost/risk by age band and condition burden. Open directly in any
browser.

## Files
```
README.md
requirements.txt
load_db.py                     -- Synthea CSV -> SQLite
sql/build_features.sql         -- feature engineering (CTEs, window functions)
train_model.py                 -- XGBoost training + evaluation
shap_analysis.py               -- SHAP interpretability
app/main.py                    -- FastAPI service
dashboard.html                 -- standalone results dashboard
model.joblib                   -- trained model
shap_summary_bar.png
shap_summary_dot.png
shap_feature_importance.csv
full_panel_with_labels.csv     -- final patient-year dataset (917 KB)
```

## Not included (regenerate locally — see commands above)
- `claims.db` (235 MB full SQLite database)
- Raw Synthea CSV exports (530 MB, dominated by claims_transactions.csv and observations.csv)
