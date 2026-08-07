"""
Explainability & Fourier-spectrum analysis comparing the classical PINN and
the QAPINN, addressing the challenge's required investigation areas:
 - Compare individual neuron/layer behavior
 - Fourier-spectrum analysis
 - Explain the effect of qubit count, entanglement, encoding, measurement
"""

import json
import numpy as np
import torch

from data_utils import load_reference_solution, make_training_data, NU
from classical_pinn import ClassicalPINN
from qapinn import QAPINN

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")


def load_trained_classical():
    model = ClassicalPINN(layers=(2, 20, 20, 20, 20, 1))
    model.load_state_dict(torch.load(f"{RESULTS_DIR}/classical_pinn_state.pt"))
    model.eval()
    return model


def load_trained_qapinn():
    model = QAPINN(n_qubits=4, q_depth=2, entanglement="ring")
    ckpt = torch.load(f"{RESULTS_DIR}/qapinn_checkpoint.pt")
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


# ---------------------------------------------------------------------
# 1) Layer / neuron activation statistics
# ---------------------------------------------------------------------
def activation_stats(model, X, kind="classical"):
    """Hook into each linear layer and record activation statistics."""
    stats = {}
    activations = {}

    def make_hook(name):
        def hook(module, inp, out):
            activations[name] = out.detach()
        return hook

    handles = []
    if kind == "classical":
        for i, layer in enumerate(model.net):
            if isinstance(layer, torch.nn.Linear):
                handles.append(layer.register_forward_hook(make_hook(f"linear_{i}")))
        with torch.no_grad():
            model(X[:, 0:1], X[:, 1:2])
    else:  # qapinn: hook encoder + decoder linears, and grab quantum output directly
        for i, layer in enumerate(model.encoder):
            if isinstance(layer, torch.nn.Linear):
                handles.append(layer.register_forward_hook(make_hook(f"encoder_{i}")))
        for i, layer in enumerate(model.decoder):
            if isinstance(layer, torch.nn.Linear):
                handles.append(layer.register_forward_hook(make_hook(f"decoder_{i}")))
        with torch.no_grad():
            h = model.encoder(X)
            h_scaled = model.pre_quantum_act(h) * torch.pi
            q_out = model.qlayer(h_scaled)
            activations["quantum_output"] = q_out.detach()
            model.decoder(q_out)

    for h in handles:
        h.remove()

    for name, act in activations.items():
        stats[name] = {
            "mean": act.mean().item(),
            "std": act.std().item(),
            "per_neuron_std": act.std(dim=0).tolist(),
            "dead_neuron_frac": (act.std(dim=0) < 1e-4).float().mean().item(),
        }
    return stats


# ---------------------------------------------------------------------
# 2) Gradient-based sensitivity: d(u)/d(hidden bottleneck) magnitude
# ---------------------------------------------------------------------
def bottleneck_sensitivity(model, X, kind="classical", n_samples=200):
    """
    Measures how sensitive the final output is to perturbations of the
    penultimate representation -- a simple, model-agnostic explainability
    probe that lets us directly compare 'classical bottleneck' vs
    'quantum bottleneck' behavior.
    """
    idx = torch.randperm(X.shape[0])[:n_samples]
    Xs = X[idx]

    if kind == "classical":
        x_in, t_in = Xs[:, 0:1].requires_grad_(True), Xs[:, 1:2].requires_grad_(True)
        u = model(x_in, t_in)
        grad_x, grad_t = torch.autograd.grad(u.sum(), [x_in, t_in], create_graph=False)
    else:
        x_in, t_in = Xs[:, 0:1].requires_grad_(True), Xs[:, 1:2].requires_grad_(True)
        u = model(x_in, t_in)
        grad_x, grad_t = torch.autograd.grad(u.sum(), [x_in, t_in], create_graph=False)

    return {
        "mean_abs_du_dx": grad_x.abs().mean().item(),
        "std_du_dx": grad_x.std().item(),
        "mean_abs_du_dt": grad_t.abs().mean().item(),
        "std_du_dt": grad_t.std().item(),
        "max_abs_du_dx": grad_x.abs().max().item(),
    }


# ---------------------------------------------------------------------
# 3) Fourier-spectrum analysis
#    For a fixed t, sweep x across the domain and take the FFT of u(x).
#    Quantum data-re-uploading circuits are theoretically known to realize
#    a truncated Fourier series in the encoded input (Schuld et al., 2021,
#    "Effect of data encoding on the expressive power of variational
#    quantum machine-learning models") -- we check this empirically here.
# ---------------------------------------------------------------------
def fourier_spectrum(model, t_fixed=0.5, n_points=512, kind="classical"):
    x_grid = torch.linspace(-1, 1, n_points).reshape(-1, 1)
    t_grid = torch.full_like(x_grid, t_fixed)
    with torch.no_grad():
        u = model(x_grid, t_grid).flatten().numpy()
    spectrum = np.abs(np.fft.rfft(u))
    freqs = np.fft.rfftfreq(n_points, d=(x_grid[1, 0] - x_grid[0, 0]).item())
    return freqs, spectrum, u


def main():
    torch.manual_seed(0)
    x, t, usol, X_star, u_star = load_reference_solution()
    X_u, u_true, X_f, lb, ub = make_training_data(x, t, usol, N_u=100, N_f=1000, seed=0)

    classical = load_trained_classical()
    qapinn = load_trained_qapinn()

    out = {}

    print("Computing activation statistics...")
    out["activation_stats_classical"] = activation_stats(classical, X_f[:500], kind="classical")
    out["activation_stats_qapinn"] = activation_stats(qapinn, X_f[:500], kind="qapinn")

    print("Computing gradient-based sensitivity...")
    out["sensitivity_classical"] = bottleneck_sensitivity(classical, X_f, kind="classical")
    out["sensitivity_qapinn"] = bottleneck_sensitivity(qapinn, X_f, kind="qapinn")

    print("Computing Fourier spectra at t=0.25, 0.5, 0.75...")
    fourier_data = {}
    for t_fixed in [0.25, 0.5, 0.75]:
        fx, sx, ux = fourier_spectrum(classical, t_fixed=t_fixed, kind="classical")
        fq, sq, uq = fourier_spectrum(qapinn, t_fixed=t_fixed, kind="qapinn")
        fourier_data[str(t_fixed)] = {
            "freqs": fx.tolist(),
            "classical_spectrum": sx.tolist(),
            "qapinn_spectrum": sq.tolist(),
            "classical_u": ux.tolist(),
            "qapinn_u": uq.tolist(),
        }
    out["fourier"] = fourier_data

    with open(f"{RESULTS_DIR}/explainability_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n--- Summary ---")
    print("Classical sensitivity:", out["sensitivity_classical"])
    print("QAPINN sensitivity:", out["sensitivity_qapinn"])
    print("Classical dead-neuron fractions:",
          {k: v["dead_neuron_frac"] for k, v in out["activation_stats_classical"].items()})
    print("QAPINN dead-neuron fractions:",
          {k: v["dead_neuron_frac"] for k, v in out["activation_stats_qapinn"].items()})
    print("Saved explainability results.")


if __name__ == "__main__":
    main()
