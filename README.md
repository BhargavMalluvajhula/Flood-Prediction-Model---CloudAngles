# Quantum-Assisted Flood Prediction
### NEAT Neuroevolution + MerLin Photonic QML · Telangana & Odisha River Basins

> **Title:** *Quantum-Assisted Flood Prediction Using NEAT Neuroevolution and MerLin Photonic QML for Telangana and Odisha River Basins, India*
> **Author:** Sri Bhargav Malluvajhula

![QML vs Classical](qml_pipeline/results/qml_vs_classical.png)

---

## Overview

This project implements a hybrid quantum-classical machine learning pipeline for real-time flood risk assessment across 8 CWC gauge stations in India. Hydro-meteorological features derived from ERA5-Land reanalysis data are fed through a NEAT-evolved feature selector and a MerLin photonic quantum layer (Quandela Perceval SLOS backend) to produce calibrated flood-probability estimates.

A FastAPI backend serves live predictions; a single-page dashboard renders satellite imagery (Himawari-9), station risk cards, and 5-year ERA5 history charts.

---

## Model Architecture

```
11 ERA5-Land features
        │
  Linear(11 → 8) → ReLU
  Linear(8  → 2) → Sigmoid          ← classical encoder
        │
  ML.QuantumLayer.simple(2 → 2)     ← MerLin photonic QML (Quandela)
        │
  Linear(2 → 4) → ReLU
  Linear(4 → 1) → Sigmoid           ← output head
        │
  threshold = 0.30                  ← tuned for imbalanced classes
```

NEAT (neat-python) evolves a separate feed-forward network on the same features and provides an independent risk signal used for ensemble confidence scoring.

---

## Results

| Metric    | QML (MerLin) | Classical MLP | Δ        |
|-----------|:------------:|:-------------:|:--------:|
| F1        | **0.7307**   | 0.7153        | +0.0154  |
| AUC-ROC   | **0.9842**   | 0.9804        | +0.0039  |
| Recall    | **0.9615**   | 0.9698        | −0.0082  |
| Precision | **0.5892**   | 0.5666        | +0.0226  |
| Accuracy  | **0.9172**   | 0.9098        | +0.0074  |

*Test set: chronological 20% holdout (2022-06-01 – 2023-09-30) · threshold = 0.30 · 143 QML params vs 137 classical params*

NEAT evolution: **40 generations** · best train F1 = 0.8584 · test F1 = 0.8090

---

## Data

**Source:** [Open-Meteo Archive API](https://archive-api.open-meteo.com) (ERA5-Land reanalysis, no API key required)
**Period:** 2018-06-01 → 2023-09-30 · **15,584 station-days**

**11 Hydro-Meteorological Features**

| Feature | ERA5-Land Variable |
|---|---|
| `rainfall_mm` | `precipitation_sum` |
| `temp_max_c` | `temperature_2m_max` |
| `temp_min_c` | `temperature_2m_min` |
| `et0_mm` | `et0_fao_evapotranspiration` |
| `wind_max_kmh` | `windspeed_10m_max` |
| `solar_rad_mj` | `shortwave_radiation_sum` |
| `precip_hours` | `precipitation_hours` |
| `antecedent_7d` | 7-day rolling mean of `rainfall_mm` (per station) |
| `antecedent_30d` | 30-day rolling mean of `rainfall_mm` (per station) |
| `moisture_deficit` | `et0_mm − rainfall_mm` |
| `diurnal_range` | `temp_max_c − temp_min_c` |

**Flood labelling:** 90th-percentile rainfall threshold per station + CWC documented flood dates

---

## CWC Gauge Stations

| ID | River | State |
|---|---|---|
| `Bhadrachalam_Godavari_TG` | Godavari | Telangana |
| `Nalgonda_Krishna_TG` | Krishna | Telangana |
| `Hyderabad_Musi_TG` | Musi | Telangana |
| `Warangal_Godavari_TG` | Godavari | Telangana |
| `Cuttack_Mahanadi_OD` | Mahanadi | Odisha |
| `Rourkela_Brahmani_OD` | Brahmani | Odisha |
| `Bhubaneswar_Daya_OD` | Daya | Odisha |
| `Balangir_Tel_OD` | Tel | Odisha |

---

## Project Structure

```
.
├── index.html                          # Live dashboard (Chart.js 4, Himawari-9)
├── api/
│   ├── main.py                         # FastAPI backend — QML inference
│   └── requirements.txt
└── qml_pipeline/
    ├── fetch_india_data.py             # ERA5-Land fetcher (Open-Meteo)
    ├── step1_data_acquisition.py       # Original acquisition script
    ├── step2_neat_model.py             # NEAT training (40 generations)
    ├── step3_merlin_qml.py             # MerLin QML training (100 epochs)
    ├── verify_models.py                # Post-training sanity check
    ├── neat_config.ini                 # NEAT hyperparameters
    ├── data/
    │   ├── flood_features_8stations_11features.csv   # 15,584 ERA5 rows
    │   ├── X_train.npy / X_test.npy
    │   ├── y_train.npy / y_test.npy
    │   ├── scaler.pkl                  # MinMaxScaler (train-fit only)
    │   ├── neat_winner.pkl             # NEAT genome + config
    │   └── meta.json
    └── results/
        ├── qml_model.pt                # MerLin QML weights (143 params)
        ├── cls_model.pt                # Classical baseline weights
        ├── qml_results.json            # Test metrics
        ├── neat_results.json
        ├── qml_vs_classical.png        # Head-to-head comparison chart
        └── neat_evolution.png          # Fitness over 40 generations
```

---

## Running Locally

### Prerequisites

```
Python 3.10+
merlinquantum==0.3.2
neat-python==2.0.0
torch>=2.0
fastapi uvicorn[standard]
scikit-learn pandas numpy requests
```

```bash
pip install merlinquantum==0.3.2 neat-python==2.0.0 torch fastapi "uvicorn[standard]" scikit-learn pandas numpy requests
```

### 1 · Re-fetch ERA5 data (optional — pre-fetched CSVs included)

```bash
cd qml_pipeline
python fetch_india_data.py
```

### 2 · Re-train models (optional — trained weights included)

```bash
# Windows — set UTF-8 to avoid Unicode crash on NEAT output glyphs
set PYTHONUTF8=1
python step2_neat_model.py
python step3_merlin_qml.py
```

### 3 · Start the API

```bash
cd api
uvicorn main:app --host 127.0.0.1 --port 8000
```

### 4 · Serve the dashboard

```bash
# From project root
python -m http.server 3000
# then open http://localhost:3000
```

### 5 · Verify models

```bash
cd qml_pipeline
python verify_models.py
```

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check + model load status |
| `GET /metrics` | QML/NEAT F1, AUC, Recall, Precision |
| `GET /stations` | All 8 stations with live flood probability |
| `GET /station/{id}` | Single station detail |
| `GET /history/{id}?days=90` | ERA5 history + QML predictions |
| `GET /satellite-frames` | Himawari-9 JMA live imagery URLs |
| `GET /rainfall/current` | Current rainfall per station |
| `GET /cloud-cover` | Cloud cover + trend data |
| `GET /weather-commentary` | AI weather briefing (requires `ANTHROPIC_API_KEY`) |

---

## Attribution

| Component | Source |
|---|---|
| Photonic QML | [MerLin · Quandela](https://github.com/Quandela/MerLin) · Perceval SLOS backend |
| Neuroevolution | [neat-python](https://github.com/CodeReclaimers/neat-python) |
| ERA5-Land data | [Open-Meteo Archive API](https://open-meteo.com) |
| Satellite imagery | Himawari-9 · JMA · Band 13 thermal IR |
| Dashboard charts | [Chart.js 4.4.7](https://www.chartjs.org) |

---

*Sri Bhargav Malluvajhula · CloudAngles · 2026*
