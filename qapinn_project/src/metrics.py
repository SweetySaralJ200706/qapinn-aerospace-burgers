import time
import torch
from classical_pinn import pde_residual
from data_utils import NU


def count_params(model):
    n_classical = sum(p.numel() for n, p in model.named_parameters() if "qlayer" not in n)
    n_quantum = sum(p.numel() for n, p in model.named_parameters() if "qlayer" in n)
    return {"classical_params": n_classical, "quantum_params": n_quantum,
            "total_params": n_classical + n_quantum}


def evaluate(model, X_star_t, u_star_t, X_f_eval, nu=NU, batch=5000):
    """Compute relative L2 error and mean |PDE residual| on held-out points."""
    with torch.no_grad():
        preds = []
        for i in range(0, X_star_t.shape[0], batch):
            xb = X_star_t[i:i + batch, 0:1]
            tb = X_star_t[i:i + batch, 1:2]
            preds.append(model(xb, tb))
        u_pred = torch.cat(preds, dim=0)
    rel_l2 = (torch.norm(u_pred - u_star_t) / torch.norm(u_star_t)).item()

    f = pde_residual(model, X_f_eval, nu=nu)
    mean_abs_residual = torch.mean(torch.abs(f)).item()

    return {"relative_L2_error": rel_l2, "mean_abs_pde_residual": mean_abs_residual}


def timed_train(train_fn, *args, **kwargs):
    t0 = time.time()
    history = train_fn(*args, **kwargs)
    elapsed = time.time() - t0
    return history, elapsed
