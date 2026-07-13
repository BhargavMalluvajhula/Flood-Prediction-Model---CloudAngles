"""
=============================================================================
MULTI-SEED CLASS BALANCE ANALYSIS
Flood Prediction: MerLin Photonic QML (Quandela) vs Classical MLP

Retrains and evaluates both models across 5 seeds to test whether the QML
advantage reported in step3_merlin_qml.py is a real effect or seed noise.

Split policy
------------
CHRONOLOGICAL 80/20: the CSV is sorted by date (stable, so station order is
preserved within a date), then cut at the 80% row. Train = 2018-06-01 to
2022-09-06, Test = 2022-09-06 to 2023-09-30.

NOTE: this differs from step1_data_acquisition.preprocess(), which splits the
CSV positionally. Because the CSV is stacked station-by-station rather than
date-sorted, that positional split is a *station holdout* (train on 7 stations,
test on Balangir + the tail of Bhubaneswar), not a time split. The saved
X_train.npy / X_test.npy artefacts use the positional split, so the numbers
here are NOT directly comparable to results/qml_results.json.

Seed policy
-----------
The chronological split is deterministic, so the seed does not change which
rows land in train/test, and MinMaxScaler has no stochastic component. The
seed therefore only affects model weight init and mini-batch shuffling. Train
and test flood rates are consequently identical across all 5 seeds -- that is
expected, and it is what makes this a clean test of the QML-vs-classical gap.

Usage:  python qml_pipeline/run_seeds.py
=============================================================================
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.preprocessing import MinMaxScaler

import merlin as ML

warnings.filterwarnings("ignore")

# The Windows console defaults to cp1252, which cannot encode the +/- and delta
# glyphs used in the summary table.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "flood_features_8stations_11features.csv")
OUT_PATH = os.path.join(RESULTS_DIR, "seed_results.json")

SEEDS      = [42, 7, 123, 256, 999]
EPOCHS     = 100
LR         = 0.005
BATCH_SIZE = 32
THRESHOLD  = 0.30          # same operating point as step3_merlin_qml.py
TRAIN_FRAC = 0.80

FEATURE_NAMES = [
    "rainfall_mm", "temp_max_c", "temp_min_c", "et0_mm", "wind_max_kmh",
    "solar_rad_mj", "precip_hours", "antecedent_7d", "antecedent_30d",
    "moisture_deficit", "diurnal_range",
]


# ─────────────────────────────────────────────────────────────────────────────
# Models — architectures identical to step3_merlin_qml.py
# ─────────────────────────────────────────────────────────────────────────────
class MerLinFloodClassifier(nn.Module):
    """11 features → Linear(11→8→2) → MerLin QuantumLayer → head → P(flood)."""

    def __init__(self, n_inputs=11, n_quantum=2):
        super().__init__()
        self.classical_encoder = nn.Sequential(
            nn.Linear(n_inputs, 8), nn.ReLU(),
            nn.Linear(8, n_quantum), nn.Sigmoid(),
        )
        self.quantum_layer = ML.QuantumLayer.simple(
            input_size=n_quantum, output_size=n_quantum,
        )
        self.output_head = nn.Sequential(
            nn.Linear(n_quantum, 4), nn.ReLU(),
            nn.Linear(4, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.classical_encoder(x)
        x = self.quantum_layer(x)
        return self.output_head(x).squeeze(-1)


class ClassicalBaseline(nn.Module):
    """Same capacity, no quantum layer."""

    def __init__(self, n_inputs=11):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, 8), nn.ReLU(),
            nn.Linear(8, 4), nn.ReLU(),
            nn.Linear(4, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
def chronological_split(csv_path, train_frac=TRAIN_FRAC):
    """Date-sort the CSV, cut at train_frac. Deterministic — no seed involved."""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["flood_label"].values.astype(int)

    split = int(train_frac * len(df))
    bounds = {
        "train_start": str(df["date"].iloc[0].date()),
        "train_end":   str(df["date"].iloc[split - 1].date()),
        "test_start":  str(df["date"].iloc[split].date()),
        "test_end":    str(df["date"].iloc[-1].date()),
    }
    return X[:split], X[split:], y[:split], y[split:], bounds


def train(model, X, y, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE):
    """Weighted BCE (positives upweighted by the neg/pos ratio), Adam + cosine LR."""
    n_neg = (y == 0).sum().item()
    n_pos = (y == 1).sum().item()
    weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
    ones = torch.ones(1)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    n = len(X)

    for _ in range(epochs):
        model.train()
        idx = torch.randperm(n)
        for s in range(0, n, batch_size):
            bi = idx[s:s + batch_size]
            xb, yb = X[bi], y[bi]
            optimizer.zero_grad()
            out = model(xb)
            w = torch.where(yb == 1, weight, ones)
            loss = (w * nn.functional.binary_cross_entropy(
                out, yb, reduction="none")).mean()
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        probas = model(X).numpy()
    preds = (probas >= THRESHOLD).astype(int)
    y_np = y.numpy().astype(int)
    return {
        "f1":        float(f1_score(y_np, preds, zero_division=0)),
        "precision": float(precision_score(y_np, preds, zero_division=0)),
        "recall":    float(recall_score(y_np, preds, zero_division=0)),
        "auc":       float(roc_auc_score(y_np, probas)) if len(np.unique(y_np)) > 1 else 0.5,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("MULTI-SEED ANALYSIS — MerLin QML vs Classical MLP")
    print("=" * 65)

    X_train_raw, X_test_raw, y_train, y_test, bounds = chronological_split(CSV_PATH)
    print(f"Split: chronological 80/20 (date-sorted CSV)")
    print(f"  Train: {X_train_raw.shape[0]:,} rows  {bounds['train_start']} -> {bounds['train_end']}")
    print(f"  Test : {X_test_raw.shape[0]:,} rows  {bounds['test_start']} -> {bounds['test_end']}")
    print(f"  Flood rate — train {y_train.mean():.2%} | test {y_test.mean():.2%}")
    print(f"  Seeds: {SEEDS} | {EPOCHS} epochs | threshold {THRESHOLD}\n")

    results = {}
    for seed in SEEDS:
        print(f"[seed {seed}] training...", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Scaler refit on this seed's train set only (deterministic, but kept
        # inside the loop so the whole pipeline is reproduced per seed).
        scaler = MinMaxScaler()
        X_tr = torch.tensor(scaler.fit_transform(X_train_raw).astype(np.float32))
        X_te = torch.tensor(scaler.transform(X_test_raw).astype(np.float32))
        y_tr = torch.tensor(y_train, dtype=torch.float32)
        y_te = torch.tensor(y_test, dtype=torch.float32)

        qml = train(MerLinFloodClassifier(n_inputs=len(FEATURE_NAMES), n_quantum=2), X_tr, y_tr)
        qml_m = evaluate(qml, X_te, y_te)

        cls = train(ClassicalBaseline(n_inputs=len(FEATURE_NAMES)), X_tr, y_tr)
        cls_m = evaluate(cls, X_te, y_te)

        results[str(seed)] = {
            "train_flood_rate": float(y_train.mean()),
            "test_flood_rate":  float(y_test.mean()),
            "qml":              qml_m,
            "classical":        cls_m,
            "delta_f1":         float(qml_m["f1"] - cls_m["f1"]),
        }
        print(f"           QML F1={qml_m['f1']:.4f}  CLS F1={cls_m['f1']:.4f}  "
              f"Delta={qml_m['f1'] - cls_m['f1']:+.4f}\n", flush=True)

    qml_f1s = np.array([results[str(s)]["qml"]["f1"] for s in SEEDS])
    cls_f1s = np.array([results[str(s)]["classical"]["f1"] for s in SEEDS])

    payload = {
        "seeds": SEEDS,
        "results": results,
        "summary": {
            "qml_f1_mean":       float(qml_f1s.mean()),
            "qml_f1_std":        float(qml_f1s.std()),
            "cls_f1_mean":       float(cls_f1s.mean()),
            "cls_f1_std":        float(cls_f1s.std()),
            "qml_wins_all_seeds": bool(np.all(qml_f1s > cls_f1s)),
        },
        "config": {
            "split":       "chronological 80/20 on date-sorted CSV",
            "split_dates": bounds,
            "epochs":      EPOCHS,
            "lr":          LR,
            "batch_size":  BATCH_SIZE,
            "threshold":   THRESHOLD,
            "note": (
                "Seed affects model weight init and batch shuffling only. The "
                "chronological split and MinMaxScaler are deterministic, so "
                "train/test flood rates are identical across seeds. This split "
                "differs from the positional one used by step1_data_acquisition, "
                "which is a station holdout, so these numbers are not directly "
                "comparable to results/qml_results.json."
            ),
        },
    }
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print("=== SEED ANALYSIS COMPLETE ===")
    for s in SEEDS:
        r = results[str(s)]
        print(f"Seed {str(s) + ':':<5} QML F1={r['qml']['f1']:.4f}  "
              f"CLS F1={r['classical']['f1']:.4f}  Delta={r['delta_f1']:+.4f}")
    print(f"QML Mean F1: {qml_f1s.mean():.4f} ± {qml_f1s.std():.4f}")
    print(f"CLS Mean F1: {cls_f1s.mean():.4f} ± {cls_f1s.std():.4f}")
    print(f"QML wins all seeds: {'YES' if payload['summary']['qml_wins_all_seeds'] else 'NO'}")
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
