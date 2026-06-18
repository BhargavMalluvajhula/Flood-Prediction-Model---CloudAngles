"""
=============================================================================
STEP 2 — NEAT MODEL (NeuroEvolution of Augmenting Topologies)
Flood Prediction: Telangana + Odisha

NEAT (Stanley & Miikkulainen, 2002) evolves both weights AND topology of
neural networks using a genetic algorithm with:
  - Innovation tracking for crossover across different topologies
  - Speciation to protect novel structures from early elimination
  - Incremental complexity growth from minimal initial genomes

Pipeline Role:
  NEAT → shortlists the most predictive feature combinations and
         discovers effective non-linear activation patterns → passes
         the best genome's hidden-layer activations to the QML model.

Fitness metric: F1-score (handles class imbalance in flood data)
=============================================================================
"""

import neat
import numpy as np
import json
import pickle
import os
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, accuracy_score, precision_score,
                              recall_score, confusion_matrix, roc_auc_score)

warnings.filterwarnings("ignore")

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FEATURE_NAMES = [
    "rainfall_mm", "temp_max_c", "temp_min_c", "et0_mm",
    "wind_max_kmh", "solar_rad_mj", "precip_hours",
    "antecedent_7d", "antecedent_30d", "moisture_deficit", "diurnal_range"
]


# ─────────────────────────────────────────────────────────────────────────────
# Load preprocessed data
# ─────────────────────────────────────────────────────────────────────────────
X_train = np.load(f"{DATA_DIR}/X_train.npy")
X_test  = np.load(f"{DATA_DIR}/X_test.npy")
y_train = np.load(f"{DATA_DIR}/y_train.npy")
y_test  = np.load(f"{DATA_DIR}/y_test.npy")

print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"Flood rate — Train: {y_train.mean():.1%}  Test: {y_test.mean():.1%}")


# ─────────────────────────────────────────────────────────────────────────────
# NEAT genome → prediction
# ─────────────────────────────────────────────────────────────────────────────
def predict_neat(genome, config, X):
    """Run NEAT network on feature matrix X → binary predictions."""
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    preds = []
    for row in X:
        output = net.activate(row.tolist())
        preds.append(1 if output[0] >= 0.5 else 0)
    return np.array(preds)


def predict_neat_proba(genome, config, X):
    """Raw NEAT network output (0–1 probability)."""
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    return np.array([net.activate(row.tolist())[0] for row in X])


# ─────────────────────────────────────────────────────────────────────────────
# Fitness function (called by NEAT on each genome)
# ─────────────────────────────────────────────────────────────────────────────
GEN_STATS = []  # track best fitness per generation

def eval_genomes(genomes, config):
    for genome_id, genome in genomes:
        try:
            preds = predict_neat(genome, config, X_train)
            # Use F1 as fitness → prioritises flood recall over accuracy
            f1 = f1_score(y_train, preds, zero_division=0)
            genome.fitness = float(f1)
        except Exception:
            genome.fitness = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Reporter to capture generation stats
# ─────────────────────────────────────────────────────────────────────────────
class GenReporter(neat.reporting.BaseReporter):
    def post_evaluate(self, config, population, species, best_genome):
        fitnesses = [g.fitness for g in population.values() if g.fitness is not None]
        GEN_STATS.append({
            "best":  best_genome.fitness,
            "mean":  float(np.mean(fitnesses)),
            "nodes": len(best_genome.nodes),
            "conns": len(best_genome.connections),
        })
        if len(GEN_STATS) % 5 == 0:
            print(f"  Gen {len(GEN_STATS):3d} | Best F1: {best_genome.fitness:.4f} "
                  f"| Mean: {np.mean(fitnesses):.4f} | Nodes: {len(best_genome.nodes)}")


# ─────────────────────────────────────────────────────────────────────────────
# Run NEAT
# ─────────────────────────────────────────────────────────────────────────────
def run_neat(config_path, n_generations=40):
    config = neat.Config(
        neat.DefaultGenome, neat.DefaultReproduction,
        neat.DefaultSpeciesSet, neat.DefaultStagnation,
        config_path
    )
    pop = neat.Population(config)
    pop.add_reporter(neat.StdOutReporter(False))
    pop.add_reporter(neat.StatisticsReporter())
    pop.add_reporter(GenReporter())

    print("\n" + "="*60)
    print("NEAT EVOLUTION — Flood Prediction")
    print(f"Population: {config.pop_size}  |  Generations: {n_generations}")
    print(f"Inputs: {len(FEATURE_NAMES)} flood factors")
    print("="*60)

    winner = pop.run(eval_genomes, n_generations)

    print(f"\n[✓] Best genome:")
    print(f"    Nodes: {len(winner.nodes)} | Connections: {len(winner.connections)}")
    print(f"    Train F1: {winner.fitness:.4f}")
    return winner, config, pop


# ─────────────────────────────────────────────────────────────────────────────
# Evaluate best genome
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(genome, config, X, y, split_name="Test"):
    preds = predict_neat(genome, config, X)
    probas = predict_neat_proba(genome, config, X)

    metrics = {
        "accuracy":  float(accuracy_score(y, preds)),
        "f1":        float(f1_score(y, preds, zero_division=0)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall":    float(recall_score(y, preds, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y, probas)) if len(np.unique(y)) > 1 else 0.0,
    }

    print(f"\n[{split_name}] Results:")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")

    cm = confusion_matrix(y, preds)
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"    FN={cm[1,0]}  TP={cm[1,1]}")
    return metrics, cm


# ─────────────────────────────────────────────────────────────────────────────
# Extract NEAT hidden-layer features for QML pipeline
# ─────────────────────────────────────────────────────────────────────────────
def extract_neat_features(genome, config, X, n_hidden_features=2):
    """
    Extract intermediate activations from NEAT network.
    These compressed features flow into the MerLin QML layer.
    Strategy: use the first n_hidden_features node outputs after input nodes.
    Falls back to PCA-projected raw inputs if no hidden nodes.
    """
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    input_keys  = config.genome_config.input_keys
    output_keys = config.genome_config.output_keys
    node_evals  = net.node_evals  # [(node_key, act_fn, agg_fn, bias, resp, links)]

    # Identify hidden nodes (not input, not output)
    all_node_keys = [n[0] for n in node_evals]
    hidden_keys   = [k for k in all_node_keys if k not in output_keys]

    if len(hidden_keys) >= n_hidden_features:
        target_keys = hidden_keys[:n_hidden_features]
        # Partial forward pass – run full network, grab target node activations
        features = []
        for row in X:
            values = {k: v for k, v in zip(input_keys, row.tolist())}
            for node_key, act_fn, agg_fn, bias, resp, links in node_evals:
                node_inputs = [values[i] * w for i, w in links if i in values]
                s = bias + resp * agg_fn(node_inputs) if node_inputs else bias
                values[node_key] = act_fn(s)
            features.append([values.get(k, 0.0) for k in target_keys])
        return np.array(features, dtype=np.float32)
    else:
        # No hidden nodes → project raw inputs to 2D via top-weight PCA
        print("  [!] No hidden nodes in winner — using weight-projected features")
        conn_weights = np.zeros((len(input_keys), 1))
        for (i, o), gene in genome.connections.items():
            if o in output_keys and gene.enabled:
                idx = list(input_keys).index(i) if i in input_keys else -1
                if idx >= 0:
                    conn_weights[idx, 0] = gene.weight
        # Use top-2 weighted inputs as proxy features
        top2 = np.argsort(np.abs(conn_weights.ravel()))[-n_hidden_features:]
        return X[:, top2].astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────
def plot_evolution(gen_stats):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    gens = range(1, len(gen_stats) + 1)

    axes[0].plot(gens, [g["best"]  for g in gen_stats], label="Best F1",  color="#2ecc71", lw=2)
    axes[0].plot(gens, [g["mean"]  for g in gen_stats], label="Mean F1",  color="#3498db", lw=1.5, ls="--")
    axes[0].set_title("NEAT Fitness Evolution (Flood F1-Score)", fontsize=13)
    axes[0].set_xlabel("Generation"); axes[0].set_ylabel("F1 Score")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(gens, [g["nodes"] for g in gen_stats], label="Nodes", color="#e74c3c", lw=2)
    axes[1].plot(gens, [g["conns"] for g in gen_stats], label="Conns", color="#9b59b6", lw=2)
    axes[1].set_title("Genome Complexity Growth", fontsize=13)
    axes[1].set_xlabel("Generation"); axes[1].set_ylabel("Count")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = f"{RESULTS_DIR}/neat_evolution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Evolution plot: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    winner, config, pop = run_neat(os.path.join(BASE_DIR, "neat_config.ini"), n_generations=40)

    train_metrics, train_cm = evaluate(winner, config, X_train, y_train, "Train")
    test_metrics,  test_cm  = evaluate(winner, config, X_test,  y_test,  "Test")

    # Extract NEAT compressed features → QML input
    print("\n[→] Extracting NEAT hidden-layer features for QML pipeline...")
    X_train_neat = extract_neat_features(winner, config, X_train, n_hidden_features=2)
    X_test_neat  = extract_neat_features(winner, config, X_test,  n_hidden_features=2)

    np.save(f"{DATA_DIR}/X_train_neat.npy", X_train_neat)
    np.save(f"{DATA_DIR}/X_test_neat.npy",  X_test_neat)

    print(f"  NEAT features shape — train: {X_train_neat.shape}  test: {X_test_neat.shape}")
    print(f"  Feature range — min: {X_train_neat.min():.3f}  max: {X_train_neat.max():.3f}")

    # Save best genome
    with open(f"{DATA_DIR}/neat_winner.pkl", "wb") as f:
        pickle.dump((winner, config), f)

    # Save results
    results = {
        "model": "NEAT",
        "train": train_metrics,
        "test":  test_metrics,
        "genome": {
            "nodes":       len(winner.nodes),
            "connections": len(winner.connections),
            "fitness":     float(winner.fitness),
        },
        "n_generations": len(GEN_STATS),
    }
    with open(f"{RESULTS_DIR}/neat_results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_evolution(GEN_STATS)
    print(f"\n[✓] NEAT complete — results in {RESULTS_DIR}/")
