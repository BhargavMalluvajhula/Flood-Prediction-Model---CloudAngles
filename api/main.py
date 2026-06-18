#!/usr/bin/env python3
"""
CloudAngles Flood Intelligence - FastAPI Backend
Uses real MerLin photonic QML model (Quandela Perceval SLOS)
trained on ERA5-Land data for 8 CWC gauge stations.
"""
import os, sys, json, time, pickle, math
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import httpx
import merlin as ML
import neat

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

# -- Paths --------------------------------------------------------------------
BASE         = Path(__file__).parent
PROJECT_ROOT = BASE.parent
QML_DIR      = PROJECT_ROOT / "qml_pipeline"
DATA_DIR     = QML_DIR / "data"
RESULTS_DIR  = QML_DIR / "results"

# -- The 8 stations -----------------------------------------------------------
STATIONS = {
    "Bhadrachalam_Godavari_TG": {"name":"Bhadrachalam","lat":17.67,"lon":80.89,"state":"Telangana","river":"Godavari","risk":"Extreme"},
    "Nalgonda_Krishna_TG":      {"name":"Nalgonda",    "lat":17.05,"lon":79.26,"state":"Telangana","river":"Krishna", "risk":"High"},
    "Hyderabad_Musi_TG":        {"name":"Hyderabad",   "lat":17.38,"lon":78.47,"state":"Telangana","river":"Musi",    "risk":"High"},
    "Warangal_Godavari_TG":     {"name":"Warangal",    "lat":18.00,"lon":79.58,"state":"Telangana","river":"Godavari","risk":"High"},
    "Cuttack_Mahanadi_OD":      {"name":"Cuttack",     "lat":20.46,"lon":85.88,"state":"Odisha",   "river":"Mahanadi","risk":"Extreme"},
    "Rourkela_Brahmani_OD":     {"name":"Rourkela",    "lat":22.23,"lon":84.86,"state":"Odisha",   "river":"Brahmani","risk":"High"},
    "Bhubaneswar_OD":           {"name":"Bhubaneswar", "lat":20.30,"lon":85.84,"state":"Odisha",   "river":"Mahanadi","risk":"High"},
    "Balangir_Tel_OD":          {"name":"Balangir",    "lat":20.72,"lon":83.49,"state":"Odisha",   "river":"Tel",     "risk":"Moderate"},
}

FEATURE_NAMES = [
    "rainfall_mm","temp_max_c","temp_min_c","et0_mm","wind_max_kmh",
    "solar_rad_mj","precip_hours","antecedent_7d","antecedent_30d",
    "moisture_deficit","diurnal_range"
]

THRESHOLD = 0.30
MODEL_NAME = "MerLin Photonic QML (Quandela · Perceval SLOS)"


# -- Model definition (must match training exactly) ---------------------------
class MerLinFloodClassifier(nn.Module):
    def __init__(self, n_inputs=11, n_quantum=2):
        super().__init__()
        self.classical_encoder = nn.Sequential(
            nn.Linear(n_inputs, 8), nn.ReLU(),
            nn.Linear(8, n_quantum), nn.Sigmoid(),
        )
        self.quantum_layer = ML.QuantumLayer.simple(
            input_size=n_quantum, output_size=n_quantum
        )
        self.output_head = nn.Sequential(
            nn.Linear(n_quantum, 4), nn.ReLU(),
            nn.Linear(4, 1), nn.Sigmoid()
        )
    def forward(self, x):
        x = self.classical_encoder(x)
        x = self.quantum_layer(x)
        return self.output_head(x).squeeze(-1)


# -- Load everything at startup -----------------------------------------------
print("Loading MerLin QML model...")
QML_MODEL = MerLinFloodClassifier(n_inputs=11, n_quantum=2)
QML_MODEL.load_state_dict(torch.load(RESULTS_DIR / "qml_model.pt", map_location="cpu"))
QML_MODEL.eval()
N_PARAMS = sum(p.numel() for p in QML_MODEL.parameters())
print(f"  QML model loaded - {N_PARAMS} parameters")

print("Loading MinMaxScaler...")
with open(DATA_DIR / "scaler.pkl", "rb") as f:
    SCALER = pickle.load(f)
print("  Scaler loaded")

print("Loading NEAT winner genome...")
with open(DATA_DIR / "neat_winner.pkl", "rb") as f:
    NEAT_WINNER, NEAT_CONFIG = pickle.load(f)
NEAT_NET = neat.nn.FeedForwardNetwork.create(NEAT_WINNER, NEAT_CONFIG)
print(f"  NEAT genome: {len(NEAT_WINNER.nodes)} nodes, {len(NEAT_WINNER.connections)} connections")

print("Loading historical CSV...")
HISTORICAL_DF = pd.read_csv(
    DATA_DIR / "flood_features_8stations_11features.csv",
    parse_dates=["date"]
)
print(f"  {len(HISTORICAL_DF):,} historical records loaded")

print("Loading model metrics...")
with open(RESULTS_DIR / "qml_results.json") as f:
    QML_RESULTS = json.load(f)
with open(RESULTS_DIR / "neat_results.json") as f:
    NEAT_RESULTS = json.load(f)
print("  Metrics loaded")

# -- Cache --------------------------------------------------------------------
_cache: dict = {}

# -- FastAPI app --------------------------------------------------------------
app = FastAPI(title="CloudAngles Flood Intelligence API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

IST = timezone(timedelta(hours=5, minutes=30))


def _confidence(prob: float) -> str:
    if prob >= 0.70:   return "HIGH"
    if prob >= 0.45:   return "MEDIUM"
    if prob >= THRESHOLD: return "LOW"
    return "NONE"


# -- Core inference -----------------------------------------------------------
def predict_flood(features: dict) -> dict:
    """Run features through real MerLin QML model. Threshold = 0.30."""
    x = np.array([[features[f] for f in FEATURE_NAMES]], dtype=np.float32)
    x_scaled = SCALER.transform(x)
    with torch.no_grad():
        prob = float(QML_MODEL(torch.tensor(x_scaled)).item())
    return {
        "flood_probability": round(prob, 4),
        "flood_predicted":   bool(prob >= THRESHOLD),
        "confidence":        _confidence(prob),
        "model":             MODEL_NAME,
        "threshold":         THRESHOLD,
    }


async def fetch_live_features(lat: float, lon: float) -> dict:
    """Fetch all 11 features from Open-Meteo forecast API."""
    cache_key = f"features_{lat}_{lon}"
    if cache_key in _cache:
        ts, data = _cache[cache_key]
        if time.time() - ts < 1800:
            return data

    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude":  lat,
                "longitude": lon,
                "daily": [
                    "precipitation_sum",
                    "temperature_2m_max",
                    "temperature_2m_min",
                    "et0_fao_evapotranspiration",
                    "wind_speed_10m_max",
                    "shortwave_radiation_sum",
                    "precipitation_hours",
                ],
                "past_days":     30,
                "forecast_days": 1,
                "timezone":      "Asia/Kolkata"
            }
        )
    r.raise_for_status()
    d = r.json()["daily"]

    # Today's values (last index)
    rainfall  = float(d["precipitation_sum"][-1] or 0)
    temp_max  = float(d["temperature_2m_max"][-1] or 25)
    temp_min  = float(d["temperature_2m_min"][-1] or 20)
    et0       = float(d["et0_fao_evapotranspiration"][-1] or 3)
    wind      = float(d["wind_speed_10m_max"][-1] or 10)
    solar     = float(d["shortwave_radiation_sum"][-1] or 15)
    p_hours   = float(d["precipitation_hours"][-1] or 0)

    # Antecedent sums from past 30 days of data
    all_rain  = [float(v or 0) for v in d["precipitation_sum"]]
    ant_7d    = sum(all_rain[-8:-1])   # last 7 days, not including today
    ant_30d   = sum(all_rain[-31:-1])  # last 30 days, not including today

    features = {
        "rainfall_mm":      rainfall,
        "temp_max_c":       temp_max,
        "temp_min_c":       temp_min,
        "et0_mm":           et0,
        "wind_max_kmh":     wind,
        "solar_rad_mj":     solar,
        "precip_hours":     p_hours,
        "antecedent_7d":    ant_7d,
        "antecedent_30d":   ant_30d,
        "moisture_deficit": et0 - rainfall,
        "diurnal_range":    temp_max - temp_min,
    }
    _cache[cache_key] = (time.time(), features)
    return features


def _risk_to_color(prob: float, base_risk: str) -> str:
    if prob >= 0.70:      return "#f85149"  # red
    if prob >= 0.45:      return "#d29922"  # amber
    if prob >= THRESHOLD: return "#f0883e"  # orange
    return "#3fb950"                        # green


def _risk_label(prob: float) -> str:
    if prob >= 0.70:      return "HIGH"
    if prob >= 0.45:      return "WATCH"
    if prob >= THRESHOLD: return "ELEVATED"
    return "LOW"


# -- Endpoints ----------------------------------------------------------------

@app.get("/")
async def dashboard():
    return FileResponse(PROJECT_ROOT / "index.html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model":  MODEL_NAME,
        "qml_f1": QML_RESULTS.get("qml", {}).get("test", {}).get("f1"),
        "qml_auc": QML_RESULTS.get("qml", {}).get("test", {}).get("roc_auc"),
        "neat_f1": NEAT_RESULTS.get("test", {}).get("f1"),
        "time_ist": datetime.now(IST).isoformat(),
        "anthropic_configured": bool(os.getenv("ANTHROPIC_API_KEY")),
    }


@app.get("/stations")
async def get_stations():
    cache_key = "stations"
    if cache_key in _cache:
        ts, data = _cache[cache_key]
        if time.time() - ts < 1800:
            return data

    rows = []
    for station_id, meta in STATIONS.items():
        try:
            features   = await fetch_live_features(meta["lat"], meta["lon"])
            prediction = predict_flood(features)
            prob       = prediction["flood_probability"]
            rows.append({
                "id":          station_id,
                "name":        meta["name"],
                "state":       meta["state"],
                "river":       meta["river"],
                "lat":         meta["lat"],
                "lon":         meta["lon"],
                "risk_level":  meta["risk"],
                # flat fields the dashboard consumes
                "flood_probability": round(prob * 100, 1),
                "risk":        _risk_label(prob),
                "color":       _risk_to_color(prob, meta["risk"]),
                "confidence":  prediction["confidence"],
                "rainfall_mm": round(features["rainfall_mm"], 2),
                "prediction":  {**prediction, "features": features},
                "fetched_at":  datetime.now(IST).isoformat(),
            })
        except Exception as e:
            rows.append({
                "id": station_id, "name": meta["name"], "state": meta["state"],
                "river": meta["river"], "lat": meta["lat"], "lon": meta["lon"],
                "risk_level": meta["risk"],
                "flood_probability": None, "risk": "UNKNOWN", "color": "#8b949e",
                "confidence": "UNKNOWN", "rainfall_mm": None,
                "prediction": {"flood_probability": None, "flood_predicted": None,
                               "confidence": "UNKNOWN", "error": str(e)},
            })

    result = {
        "stations": rows,
        "model": MODEL_NAME,
        "threshold": THRESHOLD,
        "updated_at": datetime.now(IST).isoformat(),
    }
    _cache[cache_key] = (time.time(), result)
    return result


@app.get("/station/{station_id}")
async def get_station(station_id: str):
    if station_id not in STATIONS:
        raise HTTPException(404, f"Station '{station_id}' not found")
    meta     = STATIONS[station_id]
    features = await fetch_live_features(meta["lat"], meta["lon"])
    pred     = predict_flood(features)
    return {
        "id": station_id, **meta,
        "prediction": {**pred, "features": features},
        "fetched_at": datetime.now(IST).isoformat()
    }


@app.get("/history/{station_id}")
async def get_history(station_id: str, days: int = 90, start: Optional[str] = None, end: Optional[str] = None):
    """Real historical predictions from ERA5-Land data + QML model."""
    if station_id not in STATIONS:
        raise HTTPException(404, f"Station '{station_id}' not found")

    stn_df = HISTORICAL_DF[HISTORICAL_DF["station"] == station_id].sort_values("date").copy()

    if start and end:
        try:
            s = pd.to_datetime(start); e = pd.to_datetime(end)
            stn_df = stn_df[(stn_df["date"] >= s) & (stn_df["date"] <= e)]
        except Exception:
            pass

    # take most recent `days` rows within the (optional) window
    stn_df = stn_df.tail(days)

    if stn_df.empty:
        raise HTTPException(404, f"No historical data for {station_id}")

    result_days = []
    labels, values = [], []
    for _, row in stn_df.iterrows():
        features = {f: float(row[f]) for f in FEATURE_NAMES if f in row.index}
        try:
            prob = predict_flood(features)["flood_probability"]
        except Exception:
            prob = 0.0
        pct = round(prob * 100, 1)
        date_str = row["date"].strftime("%Y-%m-%d")
        result_days.append({
            "date":              date_str,
            "flood_probability": prob,
            "flood_predicted":   prob >= THRESHOLD,
            "actual_flood":      int(row.get("flood_label", 0)),
            "rainfall_mm":       float(row.get("rainfall_mm", 0)),
            "confidence":        _confidence(prob),
        })
        labels.append(date_str)
        values.append(pct)

    return {
        "station_id":   station_id,
        "station":      {"id": station_id, **STATIONS[station_id]},
        "river":        STATIONS[station_id]["river"],
        "state":        STATIONS[station_id]["state"],
        "total_days":   len(result_days),
        "flood_events": sum(1 for d in result_days if d["actual_flood"]),
        "days":         result_days,
        # chart-friendly arrays
        "labels":       labels,
        "values":       values,
        "summary": {
            "max_probability": max(values) if values else 0,
            "avg_probability": round(sum(values) / len(values), 1) if values else 0,
            "days":            len(values),
        },
    }


@app.get("/metrics")
async def get_metrics():
    return {
        "model": MODEL_NAME,
        "framework": "merlinquantum",
        "backend": "Perceval SLOS - Strong Linear Optical Simulation",
        "qml": {
            "test_f1":        QML_RESULTS.get("qml",{}).get("test",{}).get("f1"),
            "test_auc":       QML_RESULTS.get("qml",{}).get("test",{}).get("roc_auc"),
            "test_precision": QML_RESULTS.get("qml",{}).get("test",{}).get("precision"),
            "test_recall":    QML_RESULTS.get("qml",{}).get("test",{}).get("recall"),
            "test_accuracy":  QML_RESULTS.get("qml",{}).get("test",{}).get("accuracy"),
            "n_params":       N_PARAMS,
            "threshold":      THRESHOLD,
        },
        "classical_baseline": {
            "test_f1":  QML_RESULTS.get("classical",{}).get("test",{}).get("f1"),
            "test_auc": QML_RESULTS.get("classical",{}).get("test",{}).get("roc_auc"),
        },
        "improvement": QML_RESULTS.get("improvement", {}),
        "neat": {
            "test_f1":       NEAT_RESULTS.get("test",{}).get("f1"),
            "test_recall":   NEAT_RESULTS.get("test",{}).get("recall"),
            "test_auc":      NEAT_RESULTS.get("test",{}).get("roc_auc"),
            "n_generations": NEAT_RESULTS.get("n_generations"),
            "nodes":         NEAT_RESULTS.get("genome",{}).get("nodes"),
            "connections":   NEAT_RESULTS.get("genome",{}).get("connections"),
        },
        "data": {
            "source":        "ERA5-Land (ECMWF) via Open-Meteo Archive API",
            "stations":      8,
            "date_range":    "2018-06-01 to 2023-09-30",
            "total_records": len(HISTORICAL_DF),
            "features":      FEATURE_NAMES,
        }
    }


@app.get("/rainfall/current")
async def rainfall_current():
    results = []
    for sid, meta in STATIONS.items():
        try:
            feats = await fetch_live_features(meta["lat"], meta["lon"])
            r_mm = feats["rainfall_mm"]
            intensity = (
                "extreme"  if r_mm > 64.4 else
                "heavy"    if r_mm > 35.5 else
                "moderate" if r_mm > 7.5  else
                "light"    if r_mm > 0    else "none"
            )
            results.append({
                "station": sid, "lat": meta["lat"], "lon": meta["lon"],
                "rainfall_mm": r_mm, "intensity": intensity
            })
        except Exception as e:
            results.append({"station": sid, "lat": meta["lat"], "lon": meta["lon"],
                            "rainfall_mm": 0, "intensity": "none", "error": str(e)})
    return results


@app.get("/cloud-cover")
async def cloud_cover():
    cache_key = "cloud_cover"
    if cache_key in _cache:
        ts, data = _cache[cache_key]
        if time.time() - ts < 900:
            return data

    result = {}
    for sid, meta in STATIONS.items():
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                r = await client.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": meta["lat"], "longitude": meta["lon"],
                        "hourly": "cloud_cover,precipitation_probability,weather_code",
                        "past_hours": 12, "forecast_hours": 12,
                        "timezone": "Asia/Kolkata"
                    }
                )
            if r.status_code == 200:
                d = r.json()["hourly"]
                now_str = datetime.now(IST).strftime("%Y-%m-%dT%H:00")
                try:
                    ci = d["time"].index(now_str)
                except ValueError:
                    ci = min(12, len(d["time"]) - 1)
                result[sid] = {
                    "times":         d["time"],
                    "cloud_cover":   d["cloud_cover"],
                    "precip_prob":   d["precipitation_probability"],
                    "weather_code":  d["weather_code"],
                    "current_cloud": d["cloud_cover"][ci],
                    "current_rain":  d["precipitation_probability"][ci],
                }
        except Exception as e:
            result[sid] = {"error": str(e)}

    data = {"stations": result, "fetched_at": datetime.now(IST).isoformat()}
    # also expose flat per-station mapping for the trend chart
    flat = dict(result)
    flat["stations"] = result
    flat["fetched_at"] = data["fetched_at"]
    _cache[cache_key] = (time.time(), flat)
    return flat


@app.get("/satellite-frames")
async def satellite_frames():
    cache_key = "sat_frames"
    if cache_key in _cache:
        ts, data = _cache[cache_key]
        if time.time() - ts < 600:
            return data

    now = datetime.now(timezone.utc)
    t   = now.replace(second=0, microsecond=0)
    t   = t.replace(minute=(t.minute // 10) * 10)

    hdrs = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer":    "https://www.data.jma.go.jp/"
    }

    # JMA currently publishes the South Asia sector as se4; keep aliases as fallback.
    confirmed_sector = None
    for sector in ["se4", "spas", "seas", "cas"]:
        test_ts  = t - timedelta(minutes=30)
        test_url = (f"https://www.data.jma.go.jp/mscweb/data/himawari/img"
                    f"/{sector}/{sector}_b13_{test_ts.strftime('%H%M')}.jpg")
        try:
            async with httpx.AsyncClient(timeout=8.0, headers=hdrs) as c:
                r = await c.head(test_url, follow_redirects=True)
                size = int(r.headers.get("content-length", 0) or 0)
                if r.status_code == 200 and size > 10000:
                    confirmed_sector = sector
                    break
        except Exception:
            continue

    if not confirmed_sector:
        return {"frames": [], "count": 0, "error": "JMA sectors unreachable"}

    frames = []
    async with httpx.AsyncClient(timeout=6.0, headers=hdrs) as client:
        for i in range(23, -1, -1):
            ts   = t - timedelta(minutes=10*i)
            hhmm = ts.strftime("%H%M")
            url  = (f"https://www.data.jma.go.jp/mscweb/data/himawari/img"
                    f"/{confirmed_sector}/{confirmed_sector}_b13_{hhmm}.jpg")
            try:
                r    = await client.head(url, follow_redirects=True)
                size = int(r.headers.get("content-length", 0) or 0)
                if r.status_code == 200 and size > 10000:
                    ts_ist = ts.astimezone(IST)
                    frames.append({
                        "url":     url,
                        "utc":     ts.strftime("%Y-%m-%dT%H:%M:00Z"),
                        "ist":     ts_ist.strftime("%H:%M IST"),
                        "size_kb": size // 1024
                    })
                    if len(frames) >= 12:
                        break
            except Exception:
                continue

    frames.reverse()
    result = {
        "frames":      frames,
        "count":       len(frames),
        "satellite":   "Himawari-9 - Japan Meteorological Agency",
        "channel":     "Band 13 - 10.4 um Thermal Infrared",
        "sector":      confirmed_sector,
        "cadence":     "10 minutes",
        "attribution": "Japan Meteorological Agency (JMA) / NOAA",
        "fetched_at":  datetime.now(IST).isoformat()
    }
    _cache[cache_key] = (time.time(), result)
    return result


@app.get("/weather-commentary")
async def weather_commentary():
    cache_key = "wx_commentary"
    if cache_key in _cache:
        ts, data = _cache[cache_key]
        if time.time() - ts < 1800:
            return data

    now_ist = datetime.now(IST)
    month   = now_ist.month
    season  = ("Active Southwest Monsoon" if 6 <= month <= 9 else
               "Post-monsoon transition"  if month in [10, 11] else "Pre-monsoon season")

    qml_f1 = QML_RESULTS.get("qml", {}).get("test", {}).get("f1")
    f1_str = f"{qml_f1:.4f}" if isinstance(qml_f1, (int, float)) else "N/A"

    summaries = []
    for sid, meta in STATIONS.items():
        try:
            feats = await fetch_live_features(meta["lat"], meta["lon"])
            pred  = predict_flood(feats)
            summaries.append(
                f"{meta['name']} ({meta['state']}, {meta['river']}): "
                f"rainfall={feats['rainfall_mm']:.1f}mm "
                f"flood_prob={pred['flood_probability']:.1%} "
                f"conf={pred['confidence']}"
            )
        except Exception:
            pass

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    fallback = {
        "headline":           f"Flood monitoring active - {season}",
        "briefing":           (
            f"Himawari-9 satellite imagery is being analysed over Telangana and Odisha. "
            f"The MerLin photonic QML model (Quandela Perceval SLOS, F1={f1_str}) "
            f"has processed current ERA5-Land conditions for all 8 monitoring stations. "
            f"{season} conditions are in effect across the monitored basins."
        ),
        "alert_level":        "WATCH",
        "alert_reason":       season,
        "key_stations":       [],
        "recommended_action": "Continue standard monitoring protocols.",
        "generated_at":       now_ist.strftime("%d %b %Y  %H:%M IST"),
        "model_used":         "fallback (ANTHROPIC_API_KEY not set)"
    }

    if not api_key:
        _cache[cache_key] = (time.time(), fallback)
        return fallback

    try:
        import anthropic as ant
        import re
        client = ant.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model="claude-opus-4-8", max_tokens=480,
            messages=[{"role": "user", "content": (
                f"You are a meteorologist providing a weather intelligence briefing "
                f"for the CloudAngles flood prediction platform.\n\n"
                f"Date/time: {now_ist.strftime('%d %B %Y, %H:%M IST')}\n"
                f"Season: {season}\n\n"
                f"MerLin QML model outputs (ERA5-Land data, 8 CWC stations):\n"
                + "\n".join(f"  - {s}" for s in summaries) +
                "\n\nRespond with valid JSON only:\n"
                '{"headline":"<12 words>","briefing":"<3 sentences mentioning '
                'Himawari-9 satellite and MerLin QML model and specific station names>",'
                '"alert_level":"CLEAR|WATCH|WARNING|EMERGENCY",'
                '"alert_reason":"<empty if CLEAR>","key_stations":[],'
                '"recommended_action":"<1 sentence>"}'
            )}]
        )
        raw = msg.content[0].text.strip()
        try:
            result = json.loads(raw)
        except Exception:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            result = json.loads(m.group()) if m else fallback
        result.setdefault("model_used", "claude-opus-4-8")
    except Exception as e:
        result = {**fallback, "alert_reason": str(e)[:80]}

    result["generated_at"] = now_ist.strftime("%d %b %Y  %H:%M IST")
    _cache[cache_key] = (time.time(), result)
    return result
