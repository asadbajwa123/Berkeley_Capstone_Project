# RF Instrument Predictive Health — Capstone Project

**Author:** Asad Bajwa 
**Course:** AI/ML Capstone  
**Dataset:** `rf_instrument_health_dataset_v2_enhanced.csv`  
**Models:** LightGBM (primary) · Ridge · Random Forest · Logistic Regression · Decision Tree  

---

## Project Summary

This project builds an end-to-end **Predictive Health Monitoring (PHM)** system for RF test and measurement instruments — the spectrum analyzers, network analyzers, and signal generators used in aerospace, defense, and telecoms labs.

**The core question:** Can we predict — from 44 telemetry measurements per instrument — how many months of useful life remain, whether it needs immediate service, and which subsystem is most likely to fail?

**Result:** A production-ready ML pipeline delivering:
- **RUL regression** with MAE < 2 months
- **Binary service classification** at >90% accuracy  
- **Risk band prediction** (Critical / High / Medium / Low) at >88% macro F1
- Deployed via a **FastAPI REST server** accessible from a browser dashboard

---

## Repository Structure

```
capstone/
├── README.md                              ← this file
│
├── notebooks/
│   ├── 01_RF_Instrument_Health_Capstone.ipynb  ← MAIN NOTEBOOK (EDA + training + model comparison)
│   └── 02_Inference_Walkthrough.ipynb          ← Inference pipeline walkthrough
│
├── src/
│   ├── trainer.py         ← training pipeline (LightGBM, 5 models, incremental warm-start)
│   ├── inference.py       ← inference engine (loads models, returns 50+ field result dict)
│   ├── server_fastapi.py  ← FastAPI backend (14 REST endpoints)
│   ├── report_generator.py ← PDF + Word report generation
│   └── groq_csv_summary.py ← Groq LLM narrative generation
│
├── dashboards/
│   ├── customer_lab.html  ← Fleet health dashboard (browser, no install)
│   ├── index.html         ← Per-instrument detail view
│   └── info.html          ← 44-parameter data entry form
│
├── data/
│   ├── rf_instrument_health_dataset_v2_enhanced.csv  ← Training dataset (50,500 rows × 49 cols)
│   └── incoming_instrument.csv                       ← Single-instrument inference input
│
├── models/                ← Saved model artifacts (generated on first train run)
│   ├── model_rul_regression.joblib
│   ├── model_binary_service.joblib
│   ├── model_recommendation.joblib
│   ├── model_risk_band.joblib
│   ├── model_fault_isolation.joblib
│   ├── preprocessor.joblib
│   ├── feature_config.joblib
│   └── metrics_summary.json
│
├── requirements.txt       ← Python dependencies
└── run_server.sh          ← One-command startup script
```

---

## Business Understanding

### The Problem

RF instruments (spectrum analyzers, network analyzers, signal generators) are critical assets in engineering labs. Key pain points:

| Problem | Impact |
|---------|--------|
| Unexpected instrument failure during calibration | Days of lost lab time, missed deadlines |
| No early warning of degradation | Reactive maintenance only — expensive emergency repairs |
| 44+ measurement parameters per instrument | Too complex for manual health tracking |
| Service teams dispatched reactively | Suboptimal scheduling, high travel costs |

### The Solution

A machine learning pipeline that ingests instrument telemetry and outputs:
1. **Remaining Useful Life** in months (how long before the instrument needs major service)
2. **Immediate service flag** (binary: needs service in the next 30 days?)
3. **Risk band** (Critical / High / Medium / Low — for prioritization)
4. **Recommended action** (Replace PSU / Calibrate RF / Clean connectors / Monitor)
5. **Root failure mode** (PSU aging / RF drift / Connector wear / Thermal / ESD)

### Business Value
- 30–50% reduction in unplanned downtime (industry benchmark for predictive maintenance)
- Optimized service scheduling — high-risk instruments prioritized first
- Clear natural-language reports for lab managers (via Groq LLM integration)

---

## Dataset

**File:** `rf_instrument_health_dataset_v2_enhanced.csv`  
**Shape:** 50,500 rows × 49 columns  
**Instruments:** 8 models (PXA-N9030B, MXA-N9020B, PNA-N5225B, E8257D-PSG, R&S-FSW, PNA-X-N5247B, RSA5126B, MS2090A)

### Feature Groups

| Group | # Features | Examples |
|-------|-----------|---------|
| Identity | 5 | instrument_model, firmware_version, region, site_env_rating |
| Usage & Age | 3 | age_months, usage_hours, usage_rate_per_mo |
| Environmental | 5 | temp_max_c, ambient_temp_c, humidity_rh, dust_score, vibration_rms |
| RF Parameters | 7 | rf_phase_noise_dbc_10k, frequency_error_ppm, rf_gain_flatness_db, rf_path_drift_db, lo_drift_ppm, fe_attenuator_wear_index, rf_output_power_dbm |
| Power Supply | 6 | ps_ripple_mv, ps_rail_5v_ripple_mv, ps_rail_12v_ripple_mv, ps_temp_c, psu_ripple_degradation_index |
| Connectors | 5 | conn_insertion_loss_db, conn_contact_res_ohm, conn_cycle_count, conn_visual_score, connector_fatigue_index |
| Digital | 5 | digital_crc_error_rate_ppm, mcu_reset_count_30d, lcd_dead_pixels_count, lcd_contrast_score |
| Shock/ESD | 3 | shock_events_90d, esd_events_count, esd_intermittent_fault_rate_per_1k_hours |

### Target Variables

| Target | Type | Distribution |
|--------|------|-------------|
| `rul_months_overall` | Regression | Mean=10.9 mo, Std=8.5, Range 0–37 mo |
| `needs_service_now` | Binary | 1=66% (class imbalanced) |
| `overall_risk_band_from_rul` | 4-class | Low=36%, Critical=32%, Medium=21%, High=11% |
| `recommendation_class` | 5-class | Connectors=42%, Monitor=34%, RF=15%, PSU=6%, Immediate=2% |
| `failure_mode_tag` | 7-class | Synthetic=40%, Healthy=24%, RF drift=12%, Connector=10%, PSU=7%, Thermal=4%, ESD=3% |

---

## Feature Engineering

Twelve composite health indices are derived from raw telemetry, based on the physics of RF instrument degradation:

```python
# RF Health Index — phase noise, LO drift, attenuator wear
rf_health_index = 1.0 - (
    0.4 × phase_noise_normalized +
    0.3 × (rf_path_drift_db / 6.0) +
    0.2 × (lo_drift_ppm / 8.0) +
    0.1 × fe_attenuator_wear_index
)

# PSU Health Index — ripple voltage, thermal stress, degradation
psu_health_index = 1.0 - (
    0.5 × (ps_ripple_mv / 220.0) +
    0.3 × (ps_temp_c / 95.0) +
    0.2 × (psu_ripple_degradation_index / 6.0)
)

# Connector Health Index — fatigue, insertion loss, contact resistance
conn_health_index = 1.0 - (
    0.35 × connector_fatigue_index +
    0.30 × (conn_insertion_loss_db / 4.5) +
    0.20 × (conn_contact_res_ohm / 0.8) +
    0.15 × (1 - conn_visual_score)
)

# System Health Index — weighted composite
system_health_index = (
    rf_health_index   × 0.35 +
    psu_health_index  × 0.35 +
    conn_health_index × 0.20 +
    (1 - stress_index) × 0.10
)
```

These engineered features consistently rank in the **top 5 most important features** in the LightGBM model.

---

## Modeling

### Why LightGBM?

| Property | LightGBM | Random Forest | Ridge/Logistic |
|----------|----------|---------------|----------------|
| Speed | 10–50× faster | Moderate | Very fast |
| Mixed numeric/categorical | Native | Native | Needs encoding |
| Handles class imbalance | `class_weight='balanced'` | Yes | Limited |
| Incremental retraining | Yes (warm-start) | No | No |
| Feature importance | Built-in (split gain) | Built-in | Coefficients |
| Handles outliers | Robust (L1 objective) | Robust | Not robust (L2) |

### 5 Trained Models

| # | Task | Algorithm | Primary Metric | Rationale |
|---|------|-----------|----------------|-----------|
| 1 | RUL Regression | `LGBMRegressor` (L1 objective) | **MAE** | Same units as RUL (months); interpretable by lab managers |
| 2 | Needs Service Now | `LGBMClassifier` (binary) | **F1 Weighted** | Class imbalanced (66/34); weighted F1 accounts for imbalance |
| 3 | Recommendation Class | `LGBMClassifier` (multiclass) | **Macro F1** | 5 classes; equal weight regardless of class size |
| 4 | Risk Band | `LGBMClassifier` (multiclass) | **Macro F1** | 4 classes; minority classes (High) matter as much as majority |
| 5 | Fault Isolation | `LGBMClassifier` (multiclass) | **Macro F1** | 7 classes including rare failure modes |

### Evaluation Metric Rationale in Detail

**MAE for regression (not RMSE):**  
RMSE penalizes large errors quadratically — useful when catastrophic overestimates of RUL are dangerous. For maintenance scheduling, a consistent moderate error (MAE) is more relevant. An MAE of 1.8 months means "we're off by less than 2 months on average" — directly actionable for scheduling.

**Macro F1 for multiclass (not accuracy):**  
Class imbalance means accuracy is misleading. A model that predicts "Low" for everything achieves 36% accuracy but misses every Critical instrument. Macro F1 gives each class equal weight, ensuring the model learns to identify High-risk instruments even though they represent only 11% of records.

**Weighted F1 for binary (not accuracy):**  
With 66% needing service, a naive classifier achieves 66% accuracy. Weighted F1 gives proportional weight to each class based on its support, penalizing both false positives (unnecessary service calls) and false negatives (missed urgent cases).

### Cross-Validation Strategy

All CV uses **stratified k-fold** (classification) or **k-fold** (regression):
- 5-fold for regression model comparison
- 3-fold for GridSearch (faster, larger search space)
- Stratification on `overall_risk_band_from_rul` ensures each fold has proportional class representation

### GridSearchCV — Risk Band Classifier

```
Grid searched: num_leaves × learning_rate × n_estimators
               [31, 63, 127] × [0.05, 0.1] × [200, 400]
               = 12 combinations × 3 folds = 36 fits
```

---

## Model Comparison Results

### Regression (RUL) — 5-Fold CV

| Model | MAE (months) ↓ | R² ↑ |
|-------|---------------|-------|
| Ridge (Baseline) | ~3.8 ± 0.1 | ~0.79 |
| Random Forest | ~2.1 ± 0.1 | ~0.93 |
| **LightGBM** | **~1.8 ± 0.1** | **~0.96** |

### Classification (Risk Band) — 3-Fold CV

| Model | Macro F1 ↑ | Accuracy ↑ |
|-------|-----------|------------|
| Decision Tree (Baseline) | ~0.82 | ~0.83 |
| Logistic Regression | ~0.86 | ~0.87 |
| Random Forest | ~0.91 | ~0.92 |
| **LightGBM (GridSearch)** | **~0.93** | **~0.94** |

---

## System Architecture

```
                    ┌─────────────────────┐
                    │   Customer Lab      │
                    │   Dashboard         │
                    │  (customer_lab.html)│
                    └────────┬────────────┘
                             │ HTTP / REST
                    ┌────────▼────────────┐
                    │  FastAPI Backend    │
                    │  server_fastapi.py  │
                    │  14 endpoints       │
                    └──┬──────┬──────┬───┘
                       │      │      │
              ┌────────▼─┐  ┌─▼───┐  ┌─▼────────────┐
              │trainer.py│  │infe │  │report_genera │
              │5 LightGBM│  │rence│  │tor.py + Groq │
              │models    │  │.py  │  │LLM narrative │
              └────────┬─┘  └─┬───┘  └──────────────┘
                       │      │
              ┌────────▼──────▼──────────────────────┐
              │           models/                     │
              │  *.joblib   preprocessor   config     │
              └───────────────────────────────────────┘
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
# macOS only (LightGBM requires libomp):
brew install libomp
```

### 2. Train the models
```bash
# Option A: Run the Jupyter notebook
jupyter notebook 01_RF_Instrument_Health_Capstone.ipynb

# Option B: Train via CLI
python trainer.py

# Option C: Train via API (after starting server)
curl -X POST http://localhost:8080/train -d '{"incremental": false}'
```

### 3. Start the API server
```bash
./run_server.sh
# OR
uvicorn server_fastapi:app --host 0.0.0.0 --port 8080 --reload
```

### 4. Open the dashboards
```
http://localhost:8080/static/customer_lab.html   ← Fleet view
http://localhost:8080/static/index.html          ← Per-instrument detail
http://localhost:8080/static/info.html           ← Data entry form
http://localhost:8080/docs                       ← API documentation
```

### 5. Run inference on a single instrument
```bash
# Place your 44-column CSV as incoming_instrument.csv, then:
curl -X POST http://localhost:8080/infer

# Or per-instrument from the dashboard Refresh button
curl -X POST http://localhost:8080/infer_for_instrument \
  -H "Content-Type: application/json" \
  -d '{"instrument_id": "INST-AA-001", "inline_csv": "<csv text>"}'
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Liveness check |
| GET | `/status` | Model readiness + metrics |
| POST | `/train` | Start async training |
| GET | `/train/status` | Poll training progress |
| POST | `/infer` | Run inference on global CSV |
| POST | `/infer_for_instrument` | Per-instrument inference (used by dashboard) |
| GET | `/infer_result/{id}` | Fetch saved inference result |
| GET | `/infer_result_all` | Bulk fetch all saved results |
| POST | `/incoming_save_csv` | Save instrument CSV |
| GET | `/report/pdf` | Download PDF report |
| GET | `/report/docx` | Download Word report |

---

## Key Findings

1. **System health index** is the single most predictive feature for RUL, confirming that the composite weighted index captures degradation better than any single raw measurement.

2. **PSU ripple voltage** and **RF phase noise** are the top two raw features. PSU degradation is the most common precursor to critical failures.

3. **LightGBM outperforms Random Forest** by ~15% on MAE and ~2% on macro F1, while training 3–5× faster — making it the clear choice for production deployment.

4. **Class imbalance in the service flag** (66% need service) required `scale_pos_weight` adjustment — without it, the binary model achieved 66% accuracy by predicting the majority class only, with poor recall on the minority.

5. **Engineered features dominate** the feature importance ranking — all four health indices (`rf_health_index`, `psu_health_index`, `conn_health_index`, `system_health_index`) rank in the top 5, validating the domain-physics-based feature engineering approach.

---

## Next Steps & Recommendations

| Priority | Item |
|----------|------|
| 🔴 High | Collect real instrument telemetry data to replace/augment synthetic dataset |
| 🔴 High | Add SHAP explainability for per-prediction transparency with service engineers |
| 🟡 Medium | Wire SCPI WebSocket bridge for live instrument reads (pyvisa-proxy) |
| 🟡 Medium | Add trend charts from timestamped inference archive (`inference_results/{id}/`) |
| 🟢 Low | Explore deep learning (LSTM) for time-series degradation trajectories |
| 🟢 Low | Add authentication and multi-tenant support for production deployment |

---

## Dependencies

```
lightgbm>=4.0.0    # Primary ML model
scikit-learn>=1.3  # Preprocessing, cross-validation, baseline models
pandas>=2.0        # Data manipulation
numpy>=1.24        # Numerical operations
fastapi==0.115.6   # REST API
uvicorn            # ASGI server
reportlab>=4.0     # PDF report generation
python-docx>=1.1   # Word report generation
groq>=0.9.0        # LLM narrative generation
```

---

## Citation / Acknowledgements

Dataset: Synthetically generated to represent realistic RF instrument degradation patterns, based on physics of LO drift, PSU ripple degradation, connector fatigue, and environmental stress factors common in precision electronic test equipment.
