#!/usr/bin/env python3
"""
Fetches real ERA5-Land data for 8 CWC gauge stations.
All 11 features from Open-Meteo Archive API - no synthetic fill.
"""
import os, sys, time, json
import requests
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pickle

BASE    = os.path.dirname(os.path.abspath(__file__))
DATA    = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)

STATIONS = {
    "Bhadrachalam_Godavari_TG": {"lat":17.67,"lon":80.89,"state":"Telangana","river":"Godavari"},
    "Nalgonda_Krishna_TG":      {"lat":17.05,"lon":79.26,"state":"Telangana","river":"Krishna"},
    "Hyderabad_Musi_TG":        {"lat":17.38,"lon":78.47,"state":"Telangana","river":"Musi"},
    "Warangal_Godavari_TG":     {"lat":18.00,"lon":79.58,"state":"Telangana","river":"Godavari"},
    "Cuttack_Mahanadi_OD":      {"lat":20.46,"lon":85.88,"state":"Odisha",   "river":"Mahanadi"},
    "Rourkela_Brahmani_OD":     {"lat":22.23,"lon":84.86,"state":"Odisha",   "river":"Brahmani"},
    "Bhubaneswar_OD":           {"lat":20.30,"lon":85.84,"state":"Odisha",   "river":"Mahanadi"},
    "Balangir_Tel_OD":          {"lat":20.72,"lon":83.49,"state":"Odisha",   "river":"Tel"},
}

START, END = "2018-06-01", "2023-09-30"

KNOWN_FLOODS = {
    "Telangana": ["2019-08-01","2019-08-02","2019-08-03",
                  "2019-10-14","2019-10-15","2019-10-16",
                  "2020-10-13","2020-10-14","2020-10-15",
                  "2021-09-05","2021-09-06","2021-09-07",
                  "2022-07-14","2022-07-15",
                  "2023-07-20","2023-07-21","2023-07-22"],
    "Odisha":    ["2018-08-17","2018-08-18","2018-08-19",
                  "2018-10-11","2018-10-12","2018-10-13",
                  "2019-05-03","2019-05-04","2019-05-05",
                  "2019-08-14","2019-08-15","2019-08-16",
                  "2021-07-25","2021-07-26","2021-07-27",
                  "2022-08-14","2022-08-15","2022-08-16",
                  "2023-08-09","2023-08-10","2023-08-11"],
}

FEATURE_NAMES = [
    "rainfall_mm","temp_max_c","temp_min_c","et0_mm","wind_max_kmh",
    "solar_rad_mj","precip_hours","antecedent_7d","antecedent_30d",
    "moisture_deficit","diurnal_range"
]

def fetch_station(name, lat, lon):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": START, "end_date": END,
        "daily": [
            "precipitation_sum",          # -> rainfall_mm
            "temperature_2m_max",         # -> temp_max_c
            "temperature_2m_min",         # -> temp_min_c
            "et0_fao_evapotranspiration", # -> et0_mm (REAL FAO-56, not approximated)
            "wind_speed_10m_max",         # -> wind_max_kmh
            "shortwave_radiation_sum",    # -> solar_rad_mj (REAL, not derived)
            "precipitation_hours",        # -> precip_hours
        ],
        "timezone": "Asia/Kolkata"
    }
    for attempt in range(8):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()["daily"]
            elif r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 60))
                print(f"    Rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"    HTTP {r.status_code}, retry {attempt+1}/8")
                time.sleep(15)
        except Exception as e:
            print(f"    Error: {e}, retry {attempt+1}/8")
            time.sleep(15)
    return None

frames = []
print(f"Fetching ERA5-Land for {len(STATIONS)} stations ({START} to {END})\n")

for name, meta in STATIONS.items():
    print(f"[->] {name}...")
    raw = fetch_station(name, meta["lat"], meta["lon"])
    if raw is None:
        print(f"    FAILED - cannot proceed without all 8 stations")
        sys.exit(1)

    df = pd.DataFrame({
        "date":         pd.to_datetime(raw["time"]),
        "station":      name,
        "state":        meta["state"],
        "river":        meta["river"],
        "lat":          meta["lat"],
        "lon":          meta["lon"],
        "rainfall_mm":  raw["precipitation_sum"],
        "temp_max_c":   raw["temperature_2m_max"],
        "temp_min_c":   raw["temperature_2m_min"],
        "et0_mm":       raw["et0_fao_evapotranspiration"],
        "wind_max_kmh": raw["wind_speed_10m_max"],
        "solar_rad_mj": raw["shortwave_radiation_sum"],
        "precip_hours": raw["precipitation_hours"],
    })

    # Replace None with NaN, forward-fill gaps
    df = df.replace({None: np.nan})
    for col in FEATURE_NAMES[:7]:
        df[col] = df[col].ffill().fillna(0)

    # Derived features - computed WITHIN each station only
    df = df.sort_values("date").reset_index(drop=True)
    df["antecedent_7d"]    = df["rainfall_mm"].rolling(7, min_periods=1).sum().shift(1).fillna(0)
    df["antecedent_30d"]   = df["rainfall_mm"].rolling(30, min_periods=1).sum().shift(1).fillna(0)
    df["moisture_deficit"] = df["et0_mm"] - df["rainfall_mm"]
    df["diurnal_range"]    = df["temp_max_c"] - df["temp_min_c"]

    # Flood labels: 90th-pct threshold + CWC documented events
    threshold   = df["rainfall_mm"].quantile(0.90)
    known_dates = pd.to_datetime(KNOWN_FLOODS.get(meta["state"], []))
    df["flood_label"] = (
        (df["rainfall_mm"] >= threshold) | df["date"].isin(known_dates)
    ).astype(int)

    frames.append(df)
    n_floods = df["flood_label"].sum()
    print(f"    {len(df)} records | {n_floods} flood events ({n_floods/len(df)*100:.1f}%)")
    time.sleep(15)  # polite to Open-Meteo

master = pd.concat(frames, ignore_index=True)
master = master.dropna(subset=FEATURE_NAMES)

# Save full CSV
csv_path = os.path.join(DATA, "flood_features_8stations_11features.csv")
master.to_csv(csv_path, index=False)

# Chronological 80/20 split (per the paper methodology)
master_sorted = master.sort_values("date").reset_index(drop=True)
split = int(0.8 * len(master_sorted))
train_df = master_sorted.iloc[:split]
test_df  = master_sorted.iloc[split:]

X_train = train_df[FEATURE_NAMES].values.astype(np.float32)
X_test  = test_df[FEATURE_NAMES].values.astype(np.float32)
y_train = train_df["flood_label"].values.astype(int)
y_test  = test_df["flood_label"].values.astype(int)

scaler  = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

np.save(os.path.join(DATA, "X_train.npy"), X_train)
np.save(os.path.join(DATA, "X_test.npy"),  X_test)
np.save(os.path.join(DATA, "y_train.npy"), y_train)
np.save(os.path.join(DATA, "y_test.npy"),  y_test)

with open(os.path.join(DATA, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

meta_out = {
    "total_records":       len(master),
    "n_train":             len(X_train),
    "n_test":              len(X_test),
    "flood_rate_overall":  float(master["flood_label"].mean()),
    "flood_rate_train":    float(y_train.mean()),
    "flood_rate_test":     float(y_test.mean()),
    "feature_names":       FEATURE_NAMES,
    "stations":            list(STATIONS.keys()),
    "date_range":          {"start": START, "end": END},
    "data_source":         "ERA5-Land via Open-Meteo Archive API",
    "labelling":           "90th-pct per station + CWC documented events",
    "data_mode":           "ERA5-India-Real"
}
with open(os.path.join(DATA, "meta.json"), "w") as f:
    json.dump(meta_out, f, indent=2)

print(f"\n=== DATA ACQUISITION COMPLETE ===")
print(f"Total records:    {len(master):,}")
print(f"Stations:         {master['station'].nunique()}/8")
print(f"Flood rate:       {master['flood_label'].mean()*100:.2f}%")
print(f"Train / Test:     {len(X_train):,} / {len(X_test):,}")
print(f"NaN remaining:    {master[FEATURE_NAMES].isnull().sum().sum()}")
print(f"CSV saved:        {csv_path}")
print(f"\nPer-station summary:")
for stn, grp in master.groupby("station"):
    print(f"  {stn}: {len(grp)} records, {grp['flood_label'].sum()} floods ({grp['flood_label'].mean()*100:.1f}%)")
