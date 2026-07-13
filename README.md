# CloudAngles Flood Intelligence

Flood-risk research and a live dashboard for eight monitored stations in Telangana and Odisha, India. The pipeline uses ERA5-Land-derived hydro-meteorological features, a MerLin photonic QML model, a classical MLP baseline, and a FastAPI service for model metrics, historical views, current feature retrieval, and Himawari-9 satellite frames.

## Evidence update

The previous performance narrative has been corrected to reflect the repository artefacts and the five-seed robustness experiment.

- Read the rendered report: [CloudAngles evidence update](reports/CloudAngles_Flood_Intelligence_Architecture.pdf)
- Reproduce the robustness evaluation: `python qml_pipeline/run_seeds.py`
- Inspect the exact multi-seed metrics: [seed_results.json](qml_pipeline/results/seed_results.json)

### Stored single-run result

`qml_pipeline/results/qml_results.json` records the following persisted test metrics. These are for the existing positional split and are not a multi-seed or chronological benchmark.

| Metric | MerLin QML | Classical MLP | QML - Classical |
|---|---:|---:|---:|
| F1 | 0.7307 | 0.7153 | +0.0154 |
| Precision | 0.5892 | 0.5666 | +0.0226 |
| Recall | 0.9615 | 0.9698 | -0.0082 |
| ROC-AUC | 0.9842 | 0.9804 | +0.0039 |
| Accuracy | 0.9172 | 0.9098 | +0.0074 |

### Five-seed chronological evaluation

The multi-seed experiment date-sorts the feature CSV, holds out the final 20% of rows (3,117 rows, 2022-09-06 through 2023-09-30), fits the scaler on the training rows only, and retrains both models for 100 epochs at seeds 42, 7, 123, 256, and 999.

| Seed | QML F1 | Classical F1 | Delta F1 |
|---|---:|---:|---:|
| 42 | 0.7322 | 0.6984 | +0.0338 |
| 7 | 0.7269 | 0.7413 | -0.0144 |
| 123 | 0.2086 | 0.7429 | -0.5342 |
| 256 | 0.2086 | 0.7557 | -0.5471 |
| 999 | 0.7597 | 0.7400 | +0.0198 |

QML mean F1 is 0.5272 +/- 0.2604; the classical MLP mean F1 is 0.7356 +/- 0.0194. QML wins 2 of 5 seeds. The two QML results with AUC 0.5000, recall 1.0000, and precision equal to the test flood rate are consistent with a degenerate all-positive decision pattern. These results do not demonstrate a reliable QML advantage.

Important split caveat: `step1_data_acquisition.py` uses a positional 80/20 slice of a station-stacked CSV. It is therefore a station-holdout-style split, not the chronological split used by `run_seeds.py`; do not compare those test scores as if they came from one common test set.

### Satellite source

The recorded INSAT-3DR accessibility check found no usable image frames: MOSDAC returned HTML soft-404 responses and IMD returned HTTP 404. The API therefore keeps Himawari-9 as its primary satellite-frame source.

## Architecture

```
11 ERA5-Land-derived features
        |
Linear(11 -> 8) -> ReLU -> Linear(8 -> 2) -> Sigmoid
        |
MerLin QuantumLayer.simple(2 -> 2)
        |
Linear(2 -> 4) -> ReLU -> Linear(4 -> 1) -> Sigmoid
        |
Flood probability; threshold = 0.30
```

The classical baseline is a separate `11 -> 8 -> 4 -> 1` MLP trained in the same multi-seed experiment loop. The FastAPI service loads the persisted QML model and exposes its stored single-run metrics; it does not substitute the multi-seed means for deployment metrics.

## Data

- Source: [Open-Meteo Archive API](https://archive-api.open-meteo.com) using ERA5-Land reanalysis.
- Coverage: 15,584 station-days from 2018-06-01 through 2023-09-30.
- Inputs: rainfall, temperature extrema, evapotranspiration, wind, solar radiation, precipitation duration, antecedent rainfall windows, moisture deficit, and diurnal temperature range.
- Labels: station-specific rainfall threshold plus documented flood dates, as implemented by the existing data-preparation code.

## Project structure

```
api/main.py                         FastAPI backend and QML inference
index.html                          Static dashboard
qml_pipeline/run_seeds.py           Five-seed chronological evaluation
qml_pipeline/results/seed_results.json
                                    Persisted multi-seed results
qml_pipeline/results/qml_results.json
                                    Persisted single-run QML/baseline metrics
reports/CloudAngles_Flood_Intelligence_Architecture.tex
                                    Evidence-traceable LaTeX report source
reports/CloudAngles_Flood_Intelligence_Architecture.pdf
                                    Rendered report
reports/generate_multiseed_figure.py
                                    Rebuilds the report figure from JSON
```

## Run locally

```bash
pip install merlinquantum==0.3.2 neat-python==2.0.0 torch fastapi "uvicorn[standard]" scikit-learn pandas numpy requests

# Reproduce the five-seed experiment
python qml_pipeline/run_seeds.py

# Start the API
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

## API endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check and persisted model status |
| `GET /metrics` | Persisted single-run QML and NEAT metrics |
| `GET /stations` | Current features and QML inference for all stations |
| `GET /station/{id}` | Current features and inference for one station |
| `GET /history/{id}` | Historical predictions |
| `GET /satellite-frames` | Himawari-9 image-frame URLs |

## Attribution

- MerLin / Quandela Perceval SLOS for the photonic layer.
- neat-python for neuroevolution code used elsewhere in the project.
- Open-Meteo Archive API and ERA5-Land for reanalysis inputs.
- Himawari-9 / JMA / NOAA for the retained satellite-frame path.
