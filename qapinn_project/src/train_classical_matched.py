import json, time
import numpy as np
import torch

from data_utils import load_reference_solution, make_training_data, full_grid_tensors
from classical_pinn import ClassicalPINN, train as train_classical
from metrics import count_params, evaluate

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")
SEED = 0
N_U, N_F = 100, 1500   # matched to the QAPINN's collocation budget
ADAM_EPOCHS = 1353     # matched to total QAPINN Adam epochs

torch.manual_seed(SEED); np.random.seed(SEED)
x, t, usol, X_star, u_star = load_reference_solution()
X_u, u_true, X_f, lb, ub = make_training_data(x, t, usol, N_u=N_U, N_f=N_F, seed=SEED)
X_star_t, u_star_t = full_grid_tensors(X_star, u_star)
rng = np.random.default_rng(123)
X_f_eval = torch.tensor(lb + (ub - lb) * rng.random((1000, 2)), dtype=torch.float32)

print(f"Training classical PINN (Adam-only, matched budget: N_f={N_F}, epochs={ADAM_EPOCHS})...")
torch.manual_seed(SEED)
model = ClassicalPINN(layers=(2, 20, 20, 20, 20, 1))
t0 = time.time()
hist = train_classical(model, X_u, u_true, X_f, epochs=ADAM_EPOCHS, lr=5e-3, lbfgs_steps=0, log_every=200)
elapsed = time.time() - t0
metrics = evaluate(model, X_star_t, u_star_t, X_f_eval)
params = count_params(model)
print("Classical PINN (Adam-only, matched):", metrics, params, f"time={elapsed:.1f}s")

torch.save(model.state_dict(), f"{RESULTS_DIR}/classical_adam_only_state.pt")
with torch.no_grad():
    u_pred_c = model(X_star_t[:, 0:1], X_star_t[:, 1:2]).numpy().reshape(usol.shape[1], usol.shape[0]).T
np.savez(f"{RESULTS_DIR}/classical_adam_only_prediction.npz", x=x, t=t, usol=usol, u_pred=u_pred_c)

out = {"history": hist, "metrics": metrics, "params": params, "train_time_sec": elapsed,
       "config": {"layers": [2, 20, 20, 20, 20, 1], "adam_epochs": ADAM_EPOCHS, "lr": 5e-3, "N_f": N_F}}
with open(f"{RESULTS_DIR}/classical_adam_only_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("Saved matched-budget classical results.")
