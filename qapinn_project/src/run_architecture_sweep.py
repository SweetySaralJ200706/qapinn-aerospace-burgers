import json, time
import numpy as np
import torch

from data_utils import load_reference_solution, make_training_data, full_grid_tensors
from qapinn import QAPINN
from classical_pinn import total_loss
from metrics import count_params

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")
SEED = 0
N_U, N_F = 100, 500      # small budget: this sweep studies TRAINING DYNAMICS, not final accuracy
EPOCHS = 120
LR = 1e-2

CONFIGS = [
    {"name": "q2_d2_ring",    "n_qubits": 2, "q_depth": 2, "entanglement": "ring"},
    {"name": "q4_d2_ring",    "n_qubits": 4, "q_depth": 2, "entanglement": "ring"},
    {"name": "q6_d2_ring",    "n_qubits": 6, "q_depth": 2, "entanglement": "ring"},
    {"name": "q4_d1_ring",    "n_qubits": 4, "q_depth": 1, "entanglement": "ring"},
    {"name": "q4_d3_ring",    "n_qubits": 4, "q_depth": 3, "entanglement": "ring"},
    {"name": "q4_d2_linear",  "n_qubits": 4, "q_depth": 2, "entanglement": "linear"},
    {"name": "q4_d2_full",    "n_qubits": 4, "q_depth": 2, "entanglement": "full"},
]


def run_config(cfg, X_u, u_true, X_f, X_star_t, u_star_t):
    torch.manual_seed(SEED)
    model = QAPINN(n_qubits=cfg["n_qubits"], q_depth=cfg["q_depth"], entanglement=cfg["entanglement"])
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"total": [], "data": [], "pde": []}
    t0 = time.time()
    for ep in range(EPOCHS):
        optimizer.zero_grad()
        loss, l_data, l_pde = total_loss(model, X_u, u_true, X_f)
        loss.backward()
        optimizer.step()
        history["total"].append(loss.item())
        history["data"].append(l_data)
        history["pde"].append(l_pde)
    elapsed = time.time() - t0

    idx = torch.randperm(X_star_t.shape[0])[:3000]
    with torch.no_grad():
        u_pred = model(X_star_t[idx, 0:1], X_star_t[idx, 1:2])
    l2_sub = (torch.norm(u_pred - u_star_t[idx]) / torch.norm(u_star_t[idx])).item()

    params = count_params(model)
    print(f"[{cfg['name']}] final_loss={history['total'][-1]:.4e}  L2(subsample)={l2_sub:.4e}  "
          f"time={elapsed:.1f}s  q_params={params['quantum_params']}")

    return {"config": cfg, "history": history, "final_L2_subsample": l2_sub,
            "train_time_sec": elapsed, "params": params}


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    x, t, usol, X_star, u_star = load_reference_solution()
    X_u, u_true, X_f, lb, ub = make_training_data(x, t, usol, N_u=N_U, N_f=N_F, seed=SEED)
    X_star_t, u_star_t = full_grid_tensors(X_star, u_star)

    import os, sys
    out_path = f"{RESULTS_DIR}/architecture_sweep.json"
    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)

    only = sys.argv[1:] if len(sys.argv) > 1 else None  # optional: run only named configs
    for cfg in CONFIGS:
        if cfg["name"] in results:
            print(f"Skipping {cfg['name']} (already done)")
            continue
        if only and cfg["name"] not in only:
            continue
        results[cfg["name"]] = run_config(cfg, X_u, u_true, X_f, X_star_t, u_star_t)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    print("\nSaved architecture sweep results so far:", list(results.keys()))


if __name__ == "__main__":
    main()
