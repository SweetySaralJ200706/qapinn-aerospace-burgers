import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")
FIG_DIR = f"{RESULTS_DIR}/figures"

plt.rcParams.update({"font.size": 11, "figure.dpi": 140})


def load_json(name):
    with open(f"{RESULTS_DIR}/{name}") as f:
        return json.load(f)


# ---------------------------------------------------------------------
# 1) Loss curves: classical (Adam+LBFGS, best) vs classical (Adam-only,
#    matched) vs QAPINN (Adam-only, matched)
# ---------------------------------------------------------------------
def plot_loss_curves():
    classical_best = load_json("classical_results.json")
    classical_matched = load_json("classical_adam_only_results.json")
    with open(f"{RESULTS_DIR}/qapinn_history.json") as f:
        qapinn_hist = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.semilogy(classical_best["history"]["total"], label="Classical PINN (Adam+L-BFGS, best)",
                color="tab:blue", lw=1.2)
    n_adam = classical_best["config"]["adam_epochs"]
    ax.axvline(n_adam, color="tab:blue", ls=":", lw=1, alpha=0.6)
    ax.text(n_adam, ax.get_ylim()[1], " L-BFGS starts", color="tab:blue", fontsize=8, va="top")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Total loss (log scale)")
    ax.set_title("Classical PINN: full training trajectory")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.semilogy(classical_matched["history"]["total"], label="Classical PINN (Adam-only, matched budget)",
                color="tab:blue", lw=1.2)
    ax.semilogy(qapinn_hist["total"], label="QAPINN (Adam-only, matched budget)",
                color="tab:red", lw=1.2)
    ax.set_xlabel("Epoch (Adam)")
    ax.set_ylabel("Total loss (log scale)")
    ax.set_title("Matched-budget comparison\n(same optimizer, same N_f, same epochs)")
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/loss_curves.png", bbox_inches="tight")
    plt.close()
    print("Saved loss_curves.png")


# ---------------------------------------------------------------------
# 2) Shock prediction heatmaps: true vs classical (best) vs QAPINN
# ---------------------------------------------------------------------
def plot_prediction_heatmaps():
    d = np.load(f"{RESULTS_DIR}/classical_prediction.npz")
    x, t, usol, u_pred_c = d["x"].flatten(), d["t"].flatten(), d["usol"], d["u_pred"]

    # QAPINN predictions: regenerate from checkpoint for the full grid
    import torch, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from qapinn import QAPINN
    from data_utils import full_grid_tensors, load_reference_solution

    _, _, _, X_star, u_star = load_reference_solution()
    X_star_t, u_star_t = full_grid_tensors(X_star, u_star)

    qmodel = QAPINN(n_qubits=4, q_depth=2, entanglement="ring")
    ckpt = torch.load(f"{RESULTS_DIR}/qapinn_checkpoint.pt")
    qmodel.load_state_dict(ckpt["model"])
    qmodel.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, X_star_t.shape[0], 5000):
            preds.append(qmodel(X_star_t[i:i+5000, 0:1], X_star_t[i:i+5000, 1:2]))
        u_pred_q = torch.cat(preds, 0).numpy().reshape(usol.shape[1], usol.shape[0]).T

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    titles = ["Real reference solution\n(Cole-Hopf spectral, Raissi et al.)",
              "Classical PINN prediction\n(Adam+L-BFGS)",
              "QAPINN prediction\n(Adam-only, 4 qubits)"]
    data = [usol, u_pred_c, u_pred_q]
    for ax, d_, title in zip(axes, data, titles):
        im = ax.pcolormesh(t, x, d_, cmap="RdBu_r", shading="auto", vmin=-1, vmax=1)
        ax.set_xlabel("t")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("x")
    fig.colorbar(im, ax=axes, label="u(x,t)", shrink=0.85)
    plt.savefig(f"{FIG_DIR}/prediction_heatmaps.png", bbox_inches="tight")
    plt.close()

    # Error heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, d_, title in zip(axes, [u_pred_c - usol, u_pred_q - usol],
                              ["Classical PINN error", "QAPINN error"]):
        im = ax.pcolormesh(t, x, d_, cmap="coolwarm", shading="auto", vmin=-1.5, vmax=1.5)
        ax.set_xlabel("t")
        ax.set_title(title)
    axes[0].set_ylabel("x")
    fig.colorbar(im, ax=axes, label="prediction - true", shrink=0.85)
    plt.savefig(f"{FIG_DIR}/error_heatmaps.png", bbox_inches="tight")
    plt.close()
    print("Saved prediction_heatmaps.png, error_heatmaps.png")

    return u_pred_c, u_pred_q, usol, x, t


# ---------------------------------------------------------------------
# 3) Cross-section slices at fixed t (shows shock steepness fitting)
# ---------------------------------------------------------------------
def plot_slices(u_pred_c, u_pred_q, usol, x, t):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, t_target in zip(axes, [0.25, 0.5, 0.75]):
        j = np.argmin(np.abs(t - t_target))
        ax.plot(x, usol[:, j], "k-", lw=2, label="Real reference")
        ax.plot(x, u_pred_c[:, j], "b--", lw=1.5, label="Classical PINN")
        ax.plot(x, u_pred_q[:, j], "r-.", lw=1.5, label="QAPINN")
        ax.set_title(f"t = {t[j]:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x,t)")
    axes[0].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/slices_shock_profile.png", bbox_inches="tight")
    plt.close()
    print("Saved slices_shock_profile.png")


# ---------------------------------------------------------------------
# 4) Fourier spectrum comparison
# ---------------------------------------------------------------------
def plot_fourier():
    d = load_json("explainability_results.json")
    fourier = d["fourier"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (t_key, fd) in zip(axes, fourier.items()):
        freqs = np.array(fd["freqs"])
        ax.plot(freqs, fd["classical_spectrum"], "b-", lw=1.3, label="Classical PINN")
        ax.plot(freqs, fd["qapinn_spectrum"], "r-", lw=1.3, label="QAPINN")
        ax.set_yscale("log")
        ax.set_xlim(0, 30)
        ax.set_xlabel("Spatial frequency")
        ax.set_title(f"t = {t_key}")
    axes[0].set_ylabel("|FFT amplitude| (log)")
    axes[0].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fourier_spectrum.png", bbox_inches="tight")
    plt.close()
    print("Saved fourier_spectrum.png")


# ---------------------------------------------------------------------
# 5) Architecture sweep bar charts
# ---------------------------------------------------------------------
def plot_architecture_sweep():
    d = load_json("architecture_sweep.json")

    names = list(d.keys())
    final_losses = [d[n]["history"]["total"][-1] for n in names]
    l2_errs = [d[n]["final_L2_subsample"] for n in names]
    times = [d[n]["train_time_sec"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, vals, title, color in zip(
        axes, [final_losses, l2_errs, times],
        ["Final training loss\n(120 epochs, fixed budget)", "Relative L2 error (subsample)",
         "Wall-clock training time (s)"],
        ["tab:purple", "tab:red", "tab:green"],
    ):
        ax.bar(names, vals, color=color, alpha=0.75)
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/architecture_sweep.png", bbox_inches="tight")
    plt.close()
    print("Saved architecture_sweep.png")

    # Loss curves overlay for the sweep
    fig, ax = plt.subplots(figsize=(7, 5))
    for n in names:
        ax.plot(d[n]["history"]["total"], label=n, lw=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Total loss (log)")
    ax.set_title("QAPINN architecture sweep: training dynamics\n(120-epoch fixed budget, N_f=500)")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/architecture_sweep_curves.png", bbox_inches="tight")
    plt.close()
    print("Saved architecture_sweep_curves.png")


if __name__ == "__main__":
    plot_loss_curves()
    u_pred_c, u_pred_q, usol, x, t = plot_prediction_heatmaps()
    plot_slices(u_pred_c, u_pred_q, usol, x, t)
    plot_fourier()
    plot_architecture_sweep()
    print("\nAll figures generated in", FIG_DIR)
