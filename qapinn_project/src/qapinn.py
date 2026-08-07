"""
Quantum-Assisted Physics-Informed Neural Network (QAPINN).

Architecture:
    (x, t)  -->  classical encoder (Linear+Tanh)  -->  n_qubits features
              -->  Variational Quantum Circuit layer (PennyLane, simulator)
              -->  classical decoder (Linear+Tanh...Linear)  -->  u(x, t)

The quantum layer sits at a chosen bottleneck in the network (a hybrid
"quantum-in-the-loop" design), letting us isolate exactly what changes when
the quantum block is inserted, following the challenge's stated goal:
compare identical classical scaffolding with vs. without the quantum layer.
"""

import torch
import torch.nn as nn

from data_utils import NU
from quantum_layer import build_quantum_layer


class QAPINN(nn.Module):
    def __init__(self, n_qubits=4, q_depth=2, entanglement="ring",
                 encoder_layers=None, decoder_layers=None,
                 activation=nn.Tanh, seed=0):
        super().__init__()
        if encoder_layers is None:
            encoder_layers = (2, 20, n_qubits)
        if decoder_layers is None:
            decoder_layers = (n_qubits, 20, 1)
        assert encoder_layers[-1] == n_qubits, \
            "encoder output width must equal n_qubits (classical bottleneck feeding the VQC)"
        assert decoder_layers[0] == n_qubits, \
            "decoder input width must equal n_qubits (VQC output width)"

        enc = []
        for i in range(len(encoder_layers) - 1):
            enc.append(nn.Linear(encoder_layers[i], encoder_layers[i + 1]))
            if i < len(encoder_layers) - 2:
                enc.append(activation())
        self.encoder = nn.Sequential(*enc)

        # squash encoder output to a bounded range before angle-encoding into the VQC
        self.pre_quantum_act = nn.Tanh()

        self.qlayer, self.dev, self.circuit = build_quantum_layer(
            n_qubits=n_qubits, depth=q_depth, entanglement=entanglement, seed=seed
        )

        dec = []
        for i in range(len(decoder_layers) - 1):
            dec.append(nn.Linear(decoder_layers[i], decoder_layers[i + 1]))
            if i < len(decoder_layers) - 2:
                dec.append(activation())
        self.decoder = nn.Sequential(*dec)

        for m in list(self.encoder) + list(self.decoder):
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        self.n_qubits = n_qubits
        self.q_depth = q_depth
        self.entanglement = entanglement

    def forward(self, x, t):
        h = self.encoder(torch.cat([x, t], dim=1))
        h = self.pre_quantum_act(h) * torch.pi  # scale to a sensible angle range
        q_out = self.qlayer(h)
        u = self.decoder(q_out)
        return u

    def param_counts(self):
        n_classical = sum(p.numel() for n, p in self.named_parameters() if "qlayer" not in n)
        n_quantum = sum(p.numel() for n, p in self.named_parameters() if "qlayer" in n)
        return {"classical": n_classical, "quantum": n_quantum, "total": n_classical + n_quantum}


if __name__ == "__main__":
    from data_utils import load_reference_solution, make_training_data, full_grid_tensors
    from classical_pinn import train  # reuse the same physics-loss training loop (model-agnostic)

    torch.manual_seed(0)
    x, t, usol, X_star, u_star = load_reference_solution()
    X_u, u_true, X_f, lb, ub = make_training_data(x, t, usol, N_u=100, N_f=2000, seed=0)

    model = QAPINN(n_qubits=4, q_depth=2, entanglement="ring")
    print("Param counts:", model.param_counts())

    hist = train(model, X_u, u_true, X_f, epochs=200, lr=5e-3, log_every=50, lbfgs_steps=0)

    X_star_t, u_star_t = full_grid_tensors(X_star, u_star)
    idx = torch.randperm(X_star_t.shape[0])[:2000]  # quick subsample for a fast sanity check
    with torch.no_grad():
        u_pred = model(X_star_t[idx, 0:1], X_star_t[idx, 1:2])
    l2_err = torch.norm(u_pred - u_star_t[idx]) / torch.norm(u_star_t[idx])
    print(f"[sanity check, 200 epochs] Relative L2 error (subsample): {l2_err.item():.4e}")
