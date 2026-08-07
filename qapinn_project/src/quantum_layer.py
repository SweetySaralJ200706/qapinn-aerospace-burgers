"""
Variational Quantum Circuit (VQC) layer for the QAPINN, built with PennyLane
and wrapped as a differentiable torch.nn.Module via qml.qnn.TorchLayer.

Design (configurable — this is the core object of the "how should the
quantum layer be designed" investigation):
    1. Data re-uploading angle encoding (RY + RZ) of the classical features
       coming out of the preceding classical dense layer.
    2. An entangling ansatz of `depth` layers: single-qubit rotations
       (trainable) + an entangling block (ring of CNOTs, configurable).
    3. Measurement: expectation values of Pauli-Z on every qubit, giving an
       `n_qubits`-dimensional output vector fed back into classical layers.

All quantum computation is done on `default.qubit`, a classical simulator —
compliant with "all quantum work may be completed using simulators".
"""

import pennylane as qml
import torch
import torch.nn as nn


def build_quantum_layer(n_qubits=4, depth=2, entanglement="ring", seed=0):
    """
    Returns a torch.nn.Module wrapping a variational quantum circuit.

    n_qubits : number of qubits (= dimensionality of the classical bottleneck
               feeding the quantum layer, and of its output).
    depth    : number of trainable entangling layers.
    entanglement : "ring", "linear", or "full" (all-to-all) CNOT pattern.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    def entangle(wires):
        if entanglement == "ring":
            for i in range(len(wires)):
                qml.CNOT(wires=[wires[i], wires[(i + 1) % len(wires)]])
        elif entanglement == "linear":
            for i in range(len(wires) - 1):
                qml.CNOT(wires=[wires[i], wires[i + 1]])
        elif entanglement == "full":
            for i in range(len(wires)):
                for j in range(i + 1, len(wires)):
                    qml.CNOT(wires=[wires[i], wires[j]])
        else:
            raise ValueError(f"Unknown entanglement pattern: {entanglement}")

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        # --- Data encoding (angle encoding, re-uploaded each layer) ---
        wires = range(n_qubits)
        for d in range(depth):
            for i in wires:
                qml.RY(inputs[..., i % inputs.shape[-1]], wires=i)
                qml.RZ(inputs[..., i % inputs.shape[-1]], wires=i)
            # --- Trainable rotation block ---
            for i in wires:
                qml.RX(weights[d, i, 0], wires=i)
                qml.RY(weights[d, i, 1], wires=i)
                qml.RZ(weights[d, i, 2], wires=i)
            # --- Entangling block ---
            entangle(list(wires))
        return [qml.expval(qml.PauliZ(i)) for i in wires]

    weight_shapes = {"weights": (depth, n_qubits, 3)}
    torch.manual_seed(seed)
    qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
    return qlayer, dev, circuit


if __name__ == "__main__":
    qlayer, dev, circuit = build_quantum_layer(n_qubits=4, depth=2)
    x = torch.rand(5, 4)  # batch of 5, 4 classical features
    out = qlayer(x)
    print("Quantum layer output shape:", out.shape)
    print(out)

    n_params = sum(p.numel() for p in qlayer.parameters())
    print("Trainable quantum parameters:", n_params)

    # Draw the circuit for the report
    print(qml.draw(circuit)(torch.rand(4), torch.rand(2, 4, 3)))
