"""
Data utilities for Quantum-Assisted PINN (QAPINN) — Aerospace Burgers' Flow.

Real dataset source (public, open-source, peer-reviewed):
    Raissi, M., Perdikaris, P., & Karniadakis, G.E. (2019).
    "Physics-informed neural networks: A deep learning framework for solving
    forward and inverse problems involving nonlinear partial differential
    equations." Journal of Computational Physics, 378, 686-707.
    Dataset: https://github.com/maziarraissi/PINNs
    File: appendix/Data/burgers_shock.mat

Physical setup (aerospace framing):
    1D viscous Burgers' equation models the formation of a compression shock
    in a simplified transonic flow / nozzle-flow slice:
        u_t + u * u_x = nu * u_xx,   x in [-1, 1], t in [0, 1]
        nu = 0.01 / pi   (small viscosity -> sharp shock formation)
        IC: u(x, 0) = -sin(pi * x)
        BC: u(-1, t) = u(1, t) = 0

    u(x,t) can be interpreted as a normalized velocity/Mach-like field along
    a 1D flow slice; the steepening front models shock formation, directly
    relevant to transonic aerodynamics and nozzle flow analysis.
"""
import os
import numpy as np
from scipy.io import loadmat
import torch

NU = 0.01 / np.pi

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_MAT_PATH = os.path.join(_BASE_DIR, "..", "data", "burgers_shock.mat")

def load_reference_solution(mat_path=_DEFAULT_MAT_PATH):
    """Load the real, public Cole-Hopf spectral reference solution."""
    d = loadmat(mat_path)
    x = d["x"].flatten()[:, None]        # (256, 1)
    t = d["t"].flatten()[:, None]        # (100, 1)
    usol = d["usol"]                     # (256, 100)  u(x, t)
    X, T = np.meshgrid(x, t)             # (100, 256)
    X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))  # (25600, 2)
    u_star = usol.T.flatten()[:, None]                                 # (25600, 1)
    return x, t, usol, X_star, u_star


def make_training_data(x, t, usol, N_u=100, N_f=10000, seed=0):
    """
    Build the standard PINN training set from the REAL reference solution:
      - N_u points sampled from the true IC + BC (real data supervision)
      - N_f collocation points (unlabeled) for the physics residual loss

    This mirrors the original Raissi et al. experimental protocol so results
    are directly comparable to the published classical-PINN benchmark.
    """
    rng = np.random.default_rng(seed)
    X, T = np.meshgrid(x.flatten(), t.flatten())  # (100, 256)

    # Initial condition row (t = 0): real data
    xx1 = np.hstack((X[0:1, :].T, T[0:1, :].T))
    uu1 = usol[:, 0:1]
    # Lower boundary (x = -1): real data
    xx2 = np.hstack((X[:, 0:1], T[:, 0:1]))
    uu2 = usol[0:1, :].T
    # Upper boundary (x = 1): real data
    xx3 = np.hstack((X[:, -1:], T[:, -1:]))
    uu3 = usol[-1:, :].T

    X_u_train = np.vstack([xx1, xx2, xx3])
    u_train = np.vstack([uu1, uu2, uu3])

    idx = rng.choice(X_u_train.shape[0], N_u, replace=False)
    X_u_train = X_u_train[idx]
    u_train = u_train[idx]

    lb = np.array([x.min(), t.min()])
    ub = np.array([x.max(), t.max()])
    X_f_train = lb + (ub - lb) * rng.random((N_f, 2))
    X_f_train = np.vstack([X_f_train, X_u_train])  # add labeled points to collocation set too

    return (
        torch.tensor(X_u_train, dtype=torch.float32),
        torch.tensor(u_train, dtype=torch.float32),
        torch.tensor(X_f_train, dtype=torch.float32),
        lb, ub,
    )


def full_grid_tensors(X_star, u_star):
    return (
        torch.tensor(X_star, dtype=torch.float32),
        torch.tensor(u_star, dtype=torch.float32),
    )


if __name__ == "__main__":
    x, t, usol, X_star, u_star = load_reference_solution()
    print("x:", x.shape, "t:", t.shape, "usol:", usol.shape)
    print("Full grid:", X_star.shape, u_star.shape)
    Xu, uu, Xf, lb, ub = make_training_data(x, t, usol)
    print("Training data:", Xu.shape, uu.shape, "Collocation:", Xf.shape)
    print("Domain bounds lb/ub:", lb, ub)
