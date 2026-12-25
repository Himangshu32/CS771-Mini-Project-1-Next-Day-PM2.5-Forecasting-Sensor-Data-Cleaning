# CS771 Mini-Project 1: Next-Day PM2.5 Forecasting & Sensor Data Cleaning

**Course:** CS771  
**Scope:** Raw sensor data cleaning (Kanpur, 76 sensors) and next-day PM2.5 forecasting & spatial mapping (Bihar, 468 stations). All errors reported in µg/m³.

## Repository Structure

| File / Folder | Description |
| :--- | :--- |
| `report.pdf` | 4-page project report covering methodology, results, ablations, maps, and AI tool statement |
| `part0_kanpur_cleaning.ipynb` | Part 0 — Kanpur raw sensor data cleaning and calibration analysis (runs top to bottom) |
| `kanpur_hourly_clean.csv` | Part 0 output: hourly long table with `flag` (`ok`, `missing`, `outage`, `dropped_sensor`, `stuck`, `error_code`, `spike`, `zero`) and `low_network_agreement`; gaps left empty |
| `mp1_main.ipynb` | Parts 1–5 — Forecasting, ablations, lead-time analysis, IDW mapping, and submission export (runs top to bottom, seed `0`) |
| `submission/` | Part 5 forecaster: `forecast.py`, `model.pkl`, `bihar_stations.csv` |
| `figures/` | Figures generated for the report |

## Project Overview

### Part 0: Cleaning the Raw Kanpur Sensor Data
- **Dataset:** 76 sensors on a 15-min UTC grid (1 Jul – 31 Aug 2026, 1,488 hours) across three ID styles (44 10-digit, 31 8-character, 1 12-char hex).
- **Flagging & Outages:** Nothing is deleted; each reading receives a single final flag by precedence (`error_code`: 999 sentinel, `zero`, `stuck` ≥ 24 h, `spike` > 4× and > 200 above ±3 h median, `outage` < 10% reporting sensors for 117 h, `dropped_sensor` > 50% flagged).
  - **Before → After:** 76 sensors / 82,131 readings / 27.4% missing → **74 sensors / 79,553 `ok` readings / 29.7% not usable**.
- **Network Agreement:** Sensors are tagged with `low_network_agreement` based on Spearman correlation with the leave-one-out network median (median `0.78`; hex sensor `0.32`).
- **Calibration Check:** OLS cross-family calibration worsens August disagreement due to regression dilution and site-specific offsets rather than a device-type bias.

### Parts 1–2: Forecasting & Feature Ablation (Bihar)
- **Protocol:** Issue at `12:00 IST` day *d*, target `12:00 IST` day *d+1*. Training: 1 Jan – 31 Aug; Validation: 1 Sep – 30 Nov (468 stations × 91 days = 42,588 forecasts). Verified leakage-free by scrambling future rows.
- **Final Model:** Standardised `Ridge(alpha = 1)` on 4 feature groups (**50 features**): `lags24` (24), `neigh` (13), `trend` (5), and multiplicative `region` (8 k-means regions scaled by the station's 7-day level relative to the network).

| Model (Sep–Nov Validation) | Overall RMSE | Overall MAE | Sep RMSE / MAE | Oct RMSE / MAE | Nov RMSE / MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Persistence | 32.75 | 17.47 | 23.33 / 8.91 | 20.22 / 11.97 | 47.81 / 31.70 |
| Ridge baseline (Part 1, 29 raw features) | 29.58 | 18.16 | 20.34 / 10.35 | 19.36 / 13.46 | 43.06 / 30.81 |
| **Final model (Part 2, 50 features)** | **27.56** | **15.96** | **19.75 / 7.88** | **18.28 / 11.95** | **39.60 / 28.19** |

- A Random Forest on the same features over-fits the Jan–Aug season and does not beat Ridge under the autumn distribution shift (val RMSE 29.7–30.1 vs. 27.6).

### Part 3: Lead-Time Analysis
Evaluated at leads of 1 h, 3 h, 6 h, 12 h, and 24 h targeting `12:00 IST` on day *d+1*:
- **1 h nowcast:** Ridge baseline (`18.95`) and Final model (`18.88`) beat Persistence (`23.95`).
- **24 h forecast:** Final model (`27.56`) < Ridge baseline (`29.58`) < Persistence (`32.75`). Persistence peaks sharply at 6–12 h due to the diurnal PM2.5 cycle, while learned models stay smooth across lead times.

### Part 4: Spatial Mapping (IDW)
Generated Inverse Distance Weighting (`p = 2`, 0.05° grid, all 468 stations) maps over the 91 validation days:
- **Final model:** Map RMSE `13.76` | Pattern corr. `0.60` | Daily mean station RMSE `24.67` | Pooled station RMSE `27.56`.
- Clean days show clear improvement over persistence; extreme episode peaks (27–28 Nov) retain spatial structure but under-predict southern peak magnitudes.

### Part 5: Hidden December Test (`submission/`)
- Final model refit on targets **9 Jan – 30 Nov** (327 days × 468 = 153,036 rows).
- `submission/forecast.py` loads `model.pkl` and `bihar_stations.csv` once, reads only the 168 hours ending at `issue_time`, never refits, and returns 468 non-negative forecasts.
- Verified with `check_submission.py`: median `0.10 s`, max `0.15 s` per call (limit `10 s`).

## How to Run

1. Place this folder inside the original student package (next to `data/` and `starter/`).
2. Install the packages listed in the package's `requirements.txt`.
3. Run `part0_kanpur_cleaning.ipynb` and `mp1_main.ipynb` from top to bottom.
4. Verify the submission pipeline with:
   ```bash
   python starter/check_submission.py deliverables/submission
