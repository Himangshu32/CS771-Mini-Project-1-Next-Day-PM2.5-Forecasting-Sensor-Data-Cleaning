# CS771 Mini-Project 1 — submission

| File | Content |
|---|---|
| `report.pdf` | Report (4 pages): answers to every question, ends with the Use of AI tools statement |
| `part0_kanpur_cleaning.ipynb` | Part 0 — Kanpur cleaning (runs top to bottom) |
| `kanpur_hourly_clean.csv` | Part 0 output: hourly long table with `flag` (ok, missing, outage, dropped_sensor, stuck, error_code, spike, zero) and `low_network_agreement`; gaps left empty |
| `mp1_main.ipynb` | Parts 1–5 (runs top to bottom, seed 0); writes `submission/` and `figures/` |
| `submission/` | `forecast.py`, `model.pkl`, `bihar_stations.csv` — Part 5 forecaster |
| `figures/` | All figures used in the report |

Running: place this folder inside the original student package (next to `data/` and `starter/`), then run
both notebooks. Python packages: those in the package's `requirements.txt`.
Check the submission with `python starter/check_submission.py deliverables/submission`.
