import json, time, os
import numpy as np
import torch

from data_utils import load_reference_solution, make_training_data, full_grid_tensors
from qapinn import QAPINN
from classical_pinn import total_loss
from metrics import count_params, evaluate

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")
CKPT = f"{RESULTS_DIR}/qapinn_checkpoint.pt"
HIST_PATH = f"{RESULTS_DIR}/qapinn_history.json"

SEED = 0
N_U, N_F = 100, 1500
LR = 5e-3
TIME_BUDGET_SEC = 230  # stay safely under the per-call execution limit

torch.manual_seed(SEED)
np.random.seed(SEED)

x, t, usol, X_star, u_star = load_reference_solution()
X_u, u_true, X_f, lb, ub = make_training_data(x, t, usol, N_u=N_U, N_f=N_F, seed=SEED)
X_star_t, u_star_t = full_grid_tensors(X_star, u_star)
rng = np.random.default_rng(123)
X_f_eval = torch.tensor(lb + (ub - lb) * rng.random((1000, 2)), dtype=torch.float32)

model = QAPINN(n_qubits=4, q_depth=2, entanglement="ring")
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=300, gamma=0.5)
history = {"total": [], "data": [], "pde": []}
start_epoch = 0

if os.path.exists(CKPT):
    ckpt = torch.load(CKPT)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_epoch = ckpt["epoch"]
    for _ in range(start_epoch):
        scheduler.step()
    print(f"Resumed from checkpoint at epoch {start_epoch}, lr={optimizer.param_groups[0]['lr']:.2e}")
if os.path.exists(HIST_PATH):
    with open(HIST_PATH) as f:
        history = json.load(f)

t0 = time.time()
ep = start_epoch
while time.time() - t0 < TIME_BUDGET_SEC:
    optimizer.zero_grad()
    loss, l_data, l_pde = total_loss(model, X_u, u_true, X_f)
    loss.backward()
    optimizer.step()
    scheduler.step()
    history["total"].append(loss.item())
    history["data"].append(l_data)
    history["pde"].append(l_pde)
    if ep % 20 == 0:
        print(f"[epoch {ep:5d}] total={loss.item():.6e}  data={l_data:.6e}  pde={l_pde:.6e}  "
              f"elapsed={time.time()-t0:.0f}s")
    ep += 1

torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": ep}, CKPT)
with open(HIST_PATH, "w") as f:
    json.dump(history, f)
print(f"Checkpoint saved at epoch {ep}. This session ran {ep - start_epoch} epochs in "
      f"{time.time()-t0:.1f}s.")

# quick metrics on a subsample so we can watch progress without paying full-grid quantum cost each time
idx = torch.randperm(X_star_t.shape[0])[:3000]
with torch.no_grad():
    u_pred = model(X_star_t[idx, 0:1], X_star_t[idx, 1:2])
l2_sub = (torch.norm(u_pred - u_star_t[idx]) / torch.norm(u_star_t[idx])).item()
print(f"Subsample relative L2 error (3000 pts): {l2_sub:.4e}")
