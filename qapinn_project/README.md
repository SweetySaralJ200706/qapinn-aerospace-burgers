# Quantum-Assisted Physics-Informed Neural Networks for Aerospace Flow Simulation Using Burgers' Equation

Investigating how a variational quantum circuit (VQC) changes the learning behavior of a Physics-Informed Neural Network (PINN), using the 1D viscous Burgers' equation as an aerospace shock-formation benchmark.

**Full technical report:** [`report/technical_report.md`](report/technical_report.md)
**Slides:** [`report/QAPINN_slides.pptx`](report/QAPINN_slides.pptx)

## Key Finding

Under a matched compute budget, a 4-qubit QAPINN reaches generalization accuracy statistically indistinguishable from a classical PINN (56.8% vs. 56.7% relative L2 error), but produces a qualitatively different, **band-limited** error profile that fails specifically at the shock — smoothing the near-discontinuous front rather than resolving it. We trace this to a concrete, theoretically-grounded cause: an angle-encoded VQC's output is a truncated Fourier series in the input, with a hard bandwidth ceiling set by encoding depth. See the report for full analysis, the architecture sweep (qubit count / depth / entanglement), explainability results, and design recommendations.

## Repository Structure

```
.
├── README.md                      <- this file
├── data/
│   └── burgers_shock.mat          <- real, public reference dataset (Raissi et al. 2019)
├── src/
│   ├── data_utils.py              <- dataset loading + training point generation
│   ├── classical_pinn.py          <- classical PINN model + training loop
│   ├── quantum_layer.py           <- PennyLane variational quantum circuit (TorchLayer)
│   ├── qapinn.py                  <- QAPINN hybrid model (classical encoder/decoder + VQC)
│   ├── metrics.py                 <- L2 error, PDE residual, param counting
│   ├── train_classical_only.py    <- classical PINN "best" run (Adam+L-BFGS, N_f=10,000)
│   ├── train_classical_matched.py <- classical PINN "matched" run (Adam-only, N_f=1,500)
│   ├── train_qapinn_only.py       <- QAPINN checkpointed training (Adam-only, N_f=1,500)
│   ├── run_architecture_sweep.py  <- qubit count / depth / entanglement sweep
│   ├── explainability.py          <- activation stats, gradient sensitivity, Fourier analysis
│   ├── visualize.py               <- generates all report figures
│   └── make_slides.js             <- generates the presentation deck
├── results/
│   ├── classical_results.json, classical_adam_only_results.json
│   ├── qapinn_history.json, qapinn_checkpoint.pt
│   ├── architecture_sweep.json
│   ├── explainability_results.json
│   ├── *_prediction.npz           <- saved prediction grids
│   └── figures/                   <- all generated plots (PNG)
└── report/
    ├── technical_report.md        <- full technical report
    ├── QAPINN_slides.pptx         <- presentation deck
    └── figures/                   <- copies of figures used in the report
```

## Reproducibility Instructions

### 1. Environment

```bash
pip install torch pennylane numpy scipy matplotlib --break-system-packages
```

Tested with: `torch==2.13.0`, `pennylane==0.45.1`, Python 3.12.

### 2. Get the real reference dataset

The dataset is already included at `data/burgers_shock.mat`. To re-download it from source:

```bash
curl -sL -o pinns.zip "https://codeload.github.com/maziarraissi/PINNs/zip/refs/heads/master"
python3 -c "import zipfile; zipfile.ZipFile('pinns.zip').extract('PINNs-master/appendix/Data/burgers_shock.mat', '.')"
mv PINNs-master/appendix/Data/burgers_shock.mat data/burgers_shock.mat
rm -rf PINNs-master pinns.zip
```

### 3. Run the experiments (in order)

```bash
cd src

# Classical PINN, best-achievable baseline (Adam + L-BFGS, N_f=10,000)
python3 train_classical_only.py

# Classical PINN, matched-budget baseline (Adam-only, N_f=1,500) — for fair QAPINN comparison
python3 train_classical_matched.py

# QAPINN training — checkpointed; run this command multiple times to keep extending training
# (each call trains for ~230s and resumes automatically from the last checkpoint)
python3 train_qapinn_only.py     # run repeatedly until loss plateaus (~1,350 epochs used in the report)

# Architecture sweep: qubit count / circuit depth / entanglement pattern
python3 run_architecture_sweep.py            # runs all configs
# — or run configs individually / in batches to manage wall-clock time:
python3 run_architecture_sweep.py q2_d2_ring q4_d2_ring
python3 run_architecture_sweep.py q6_d2_ring   # most expensive config, isolated

# Explainability + Fourier-spectrum analysis (requires the trained checkpoints above)
python3 explainability.py

# Generate all report figures
python3 visualize.py
```

### 4. Regenerate the slide deck

```bash
cd src && node make_slides.js
```

### Notes on compute budget

Quantum circuit simulation (via PennyLane's `default.qubit` statevector simulator) is the dominant cost — roughly 50-100x slower per training epoch than the equivalent classical layer at 4 qubits, and scales further with qubit count (see `results/architecture_sweep.json` for measured wall-clock costs per configuration). `train_qapinn_only.py` is checkpointed specifically to make this tractable on modest hardware: each invocation trains for a fixed wall-clock budget and resumes from where it left off.

All quantum computation in this project uses classical simulators only — no real quantum hardware is required to reproduce any result.

## Data & Compliance

- **Reference solution:** public, open-source, peer-reviewed dataset from Raissi, Perdikaris & Karniadakis (2019), *Journal of Computational Physics* — `github.com/maziarraissi/PINNs`.
- **Collocation points:** self-generated (uniform random sampling over the domain), used only to enforce the PDE residual, per the challenge's allowed data categories.
- No confidential, personal, classified, or export-controlled data was used anywhere in this project.

## Summary of Findings

| Question | Answer |
|---|---|
| When does the quantum layer change learning behavior? | Primarily for high-frequency / near-discontinuous features (the shock); low-frequency trend is matched well. |
| Why? | Angle-encoded VQC output is a truncated Fourier series with bandwidth set by encoding depth — an architectural ceiling, not an optimization failure (confirmed via Fourier-spectrum + gradient-sensitivity analysis). |
| How should the circuit be designed per PDE class? | Increase **encoding depth** (not qubit count or entanglement) for shock-dominated problems; shallow circuits suffice for smooth, diffusion-dominated fields. |
| What is gained / lost? | Gained: ~4.6x fewer parameters, comparable accuracy on smooth regions. Lost: shock resolution without deeper encoding, and ~50x wall-clock training time on classical simulators. |

See [`report/technical_report.md`](report/technical_report.md) for full derivations, all figures, the architecture sweep, and detailed recommendations for future research.
