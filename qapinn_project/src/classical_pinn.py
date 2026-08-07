"""
Classical Physics-Informed Neural Network (PINN) baseline for the
viscous Burgers' equation:   u_t + u*u_x - nu*u_xx = 0
"""

import torch
import torch.nn as nn

from data_utils import NU


class ClassicalPINN(nn.Module):
    def __init__(self, layers=(2, 20, 20, 20, 20, 1), activation=nn.Tanh):
        super().__init__()
        mods = []
        for i in range(len(layers) - 2):
            mods.append(nn.Linear(layers[i], layers[i + 1]))
            mods.append(activation())
        mods.append(nn.Linear(layers[-2], layers[-1]))
        self.net = nn.Sequential(*mods)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


def pde_residual(model, X_f, nu=NU):
    """Compute PDE residual f = u_t + u*u_x - nu*u_xx at collocation points."""
    x = X_f[:, 0:1].clone().requires_grad_(True)
    t = X_f[:, 1:2].clone().requires_grad_(True)
    u = model(x, t)

    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]

    f = u_t + u * u_x - nu * u_xx
    return f


def total_loss(model, X_u, u_true, X_f, nu=NU):
    u_pred = model(X_u[:, 0:1], X_u[:, 1:2])
    loss_data = torch.mean((u_pred - u_true) ** 2)

    f_pred = pde_residual(model, X_f, nu=nu)
    loss_pde = torch.mean(f_pred ** 2)

    return loss_data + loss_pde, loss_data.item(), loss_pde.item()


def train(model, X_u, u_true, X_f, epochs=3000, lr=1e-3, nu=NU, log_every=500, verbose=True,
          lbfgs_steps=0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"total": [], "data": [], "pde": []}
    for ep in range(epochs):
        optimizer.zero_grad()
        loss, l_data, l_pde = total_loss(model, X_u, u_true, X_f, nu=nu)
        loss.backward()
        optimizer.step()
        history["total"].append(loss.item())
        history["data"].append(l_data)
        history["pde"].append(l_pde)
        if verbose and ep % log_every == 0:
            print(f"[epoch {ep:5d}] total={loss.item():.6e}  data={l_data:.6e}  pde={l_pde:.6e}")

    if lbfgs_steps > 0:
        # Standard second-stage fine-tuning used in the original PINN literature:
        # L-BFGS squeezes out much lower residuals than Adam alone.
        lbfgs = torch.optim.LBFGS(
            model.parameters(), max_iter=lbfgs_steps, history_size=50,
            tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe",
        )
        step_counter = {"n": 0}

        def closure():
            lbfgs.zero_grad()
            loss, l_data, l_pde = total_loss(model, X_u, u_true, X_f, nu=nu)
            loss.backward()
            history["total"].append(loss.item())
            history["data"].append(l_data)
            history["pde"].append(l_pde)
            if verbose and step_counter["n"] % log_every == 0:
                print(f"[lbfgs {step_counter['n']:5d}] total={loss.item():.6e}  "
                      f"data={l_data:.6e}  pde={l_pde:.6e}")
            step_counter["n"] += 1
            return loss

        lbfgs.step(closure)

    return history


if __name__ == "__main__":
    from data_utils import load_reference_solution, make_training_data, full_grid_tensors

    torch.manual_seed(0)
    x, t, usol, X_star, u_star = load_reference_solution()
    X_u, u_true, X_f, lb, ub = make_training_data(x, t, usol, N_u=100, N_f=10000, seed=0)

    model = ClassicalPINN()
    hist = train(model, X_u, u_true, X_f, epochs=2000, lr=1e-3, lbfgs_steps=2000, log_every=200)

    X_star_t, u_star_t = full_grid_tensors(X_star, u_star)
    with torch.no_grad():
        u_pred = model(X_star_t[:, 0:1], X_star_t[:, 1:2])
    l2_err = torch.norm(u_pred - u_star_t) / torch.norm(u_star_t)
    print(f"Relative L2 error on full grid (vs real reference solution): {l2_err.item():.4e}")
