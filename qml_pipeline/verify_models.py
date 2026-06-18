import os, torch, pickle, numpy as np
import torch.nn as nn, merlin as ML
import neat
from sklearn.metrics import f1_score, roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))

class MerLinFloodClassifier(nn.Module):
    def __init__(self, n_inputs=11, n_quantum=2):
        super().__init__()
        self.classical_encoder = nn.Sequential(
            nn.Linear(n_inputs, 8), nn.ReLU(),
            nn.Linear(8, n_quantum), nn.Sigmoid(),
        )
        self.quantum_layer = ML.QuantumLayer.simple(input_size=n_quantum, output_size=n_quantum)
        self.output_head   = nn.Sequential(
            nn.Linear(n_quantum, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid()
        )
    def forward(self, x):
        x = self.classical_encoder(x)
        x = self.quantum_layer(x)
        return self.output_head(x).squeeze(-1)

qml = MerLinFloodClassifier()
qml.load_state_dict(torch.load(f"{BASE}/results/qml_model.pt", map_location="cpu"))
qml.eval()

X_test = torch.tensor(np.load(f"{BASE}/data/X_test.npy"), dtype=torch.float32)
y_test = np.load(f"{BASE}/data/y_test.npy")

with torch.no_grad():
    probs = qml(X_test).numpy()
preds = (probs >= 0.30).astype(int)

print(f"QML F1:        {f1_score(y_test, preds):.4f}")
print(f"QML AUC:       {roc_auc_score(y_test, probs):.4f}")
print(f"QML Recall:    {preds[y_test==1].mean():.4f}")
print(f"QML Precision: {preds[y_test==1].sum()/max(preds.sum(),1):.4f}")
print(f"QML params:    {sum(p.numel() for p in qml.parameters())}")

with open(f"{BASE}/data/neat_winner.pkl","rb") as f:
    winner, config = pickle.load(f)
net = neat.nn.FeedForwardNetwork.create(winner, config)
neat_preds = np.array([(1 if net.activate(r.numpy().tolist())[0] >= 0.5 else 0) for r in X_test])
print(f"NEAT F1:       {f1_score(y_test, neat_preds):.4f}")
print(f"NEAT Recall:   {neat_preds[y_test==1].mean():.4f}")
print(f"NEAT nodes:    {len(winner.nodes)}  connections: {len(winner.connections)}")
