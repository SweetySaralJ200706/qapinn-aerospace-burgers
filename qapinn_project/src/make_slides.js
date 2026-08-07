const pptxgen = require("pptxgenjs");

const path = require("path");
const FIG = path.join(__dirname, "..", "report", "figures");
const NAVY = "0B1F3A";
const ACCENT = "F2994A";
const TEAL = "2D9CDB";
const RED = "EB5757";
const LIGHT = "F7F8FA";
const DARK_TEXT = "1B1F27";
const GRAY = "6B7280";

let pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.3 x 7.5 in

function titleSlide() {
  let s = pres.addSlide();
  s.background = { color: NAVY };
  s.addText("Quantum-Assisted Physics-Informed\nNeural Networks", {
    x: 0.7, y: 1.5, w: 11.9, h: 1.8, fontSize: 40, bold: true, color: "FFFFFF", fontFace: "Arial",
  });
  s.addText("for Aerospace Flow Simulation Using Burgers' Equation", {
    x: 0.7, y: 3.15, w: 11.9, h: 0.6, fontSize: 20, color: TEAL, fontFace: "Arial",
  });
  s.addText("When, why, and how a variational quantum circuit changes what a PINN can learn", {
    x: 0.7, y: 4.0, w: 10.5, h: 0.5, fontSize: 14, italic: true, color: "C7CCD6", fontFace: "Arial",
  });
  s.addText("QAPINN Research Challenge  |  Aerospace Track", {
    x: 0.7, y: 6.7, w: 8, h: 0.4, fontSize: 12, color: "8A93A6", fontFace: "Arial",
  });
}

function motivationSlide() {
  let s = pres.addSlide();
  s.background = { color: LIGHT };
  s.addText("Why Burgers' Equation for Aerospace?", { x: 0.6, y: 0.4, w: 12, h: 0.7, fontSize: 28, bold: true, color: NAVY });

  const items = [
    { t: "Shock formation model", d: "1D viscous Burgers' equation retains the nonlinear convective term (u·u_x) responsible for shock steepening in transonic/supersonic flow." },
    { t: "Standard CFD stepping stone", d: "Widely used benchmark en route to full compressible Euler/Navier-Stokes solvers used in real aerospace CFD." },
    { t: "Deliberately hard PINN test", d: "Low viscosity (nu = 0.01/pi) produces a near-discontinuous compression front — exactly where neural network expressivity is stressed." },
  ];
  let y = 1.5;
  items.forEach((it) => {
    s.addShape(pres.ShapeType.roundRect, { x: 0.6, y, w: 12.1, h: 1.55, fill: { color: "FFFFFF" }, line: { color: "E3E6EC", width: 1 }, rectRadius: 0.08 });
    s.addText(it.t, { x: 0.95, y: y + 0.15, w: 11.4, h: 0.4, fontSize: 17, bold: true, color: ACCENT });
    s.addText(it.d, { x: 0.95, y: y + 0.6, w: 11.4, h: 0.8, fontSize: 13.5, color: DARK_TEXT });
    y += 1.85;
  });
}

function problemSlide() {
  let s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  s.addText("Problem Formulation", { x: 0.6, y: 0.4, w: 12, h: 0.7, fontSize: 28, bold: true, color: NAVY });

  s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 1.4, w: 6.0, h: 4.8, fill: { color: NAVY }, rectRadius: 0.1 });
  s.addText("Governing Equation", { x: 0.9, y: 1.65, w: 5.4, h: 0.4, fontSize: 15, bold: true, color: TEAL });
  s.addText([
    { text: "u_t + u·u_x − ν·u_xx = 0\n", options: { fontSize: 18, color: "FFFFFF", bold: true, fontFace: "Courier New" } },
    { text: "ν = 0.01/π  (low viscosity → sharp shock)\n\n", options: { fontSize: 13, color: "C7CCD6" } },
    { text: "Initial condition:\n", options: { fontSize: 13, color: TEAL, bold: true } },
    { text: "u(x,0) = −sin(πx)\n\n", options: { fontSize: 15, color: "FFFFFF", fontFace: "Courier New" } },
    { text: "Boundary conditions:\n", options: { fontSize: 13, color: TEAL, bold: true } },
    { text: "u(−1,t) = u(1,t) = 0", options: { fontSize: 15, color: "FFFFFF", fontFace: "Courier New" } },
  ], { x: 0.9, y: 2.15, w: 5.4, h: 3.9 });

  s.addText("Aerospace Interpretation", { x: 6.9, y: 1.4, w: 5.8, h: 0.4, fontSize: 15, bold: true, color: ACCENT });
  s.addText([
    { text: "u(x,t) ", options: { bold: true } },
    { text: "represents a normalized velocity/Mach-like field along a 1D flow slice (e.g. a simplified nozzle or duct cross-section).\n\n", options: {} },
    { text: "The steepening front models ", options: {} },
    { text: "shock formation", options: { bold: true, color: ACCENT } },
    { text: " — directly analogous to a compression shock ahead of a nozzle throat or over a transonic wing.\n\n", options: {} },
    { text: "Resolving this shock sharply requires representing very high local gradient — the key stress-test for any function approximator, classical or quantum.", options: {} },
  ], { x: 6.9, y: 1.9, w: 5.8, h: 4.2, fontSize: 14, color: DARK_TEXT, valign: "top" });
}

function datasetSlide() {
  let s = pres.addSlide();
  s.background = { color: LIGHT };
  s.addText("Real, Public Reference Dataset", { x: 0.6, y: 0.4, w: 12, h: 0.7, fontSize: 28, bold: true, color: NAVY });
  s.addImage({ path: `${FIG}/prediction_heatmaps.png`, x: 0.6, y: 1.3, w: 12.1, h: 3.35 });

  s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 4.9, w: 12.1, h: 1.9, fill: { color: "FFFFFF" }, line: { color: "E3E6EC", width: 1 }, rectRadius: 0.08 });
  s.addText([
    { text: "Source: ", options: { bold: true, color: NAVY } },
    { text: "Raissi, Perdikaris & Karniadakis (2019), Journal of Computational Physics — the Cole-Hopf spectral solution used as the standard PINN benchmark.\n", options: { color: DARK_TEXT } },
    { text: "Compliance: ", options: { bold: true, color: NAVY } },
    { text: "public, open-source, peer-reviewed dataset (github.com/maziarraissi/PINNs) — not synthetic data invented for this submission.\n", options: { color: DARK_TEXT } },
    { text: "Grid: ", options: { bold: true, color: NAVY } },
    { text: "256 spatial points × 100 time points, x ∈ [−1,1], t ∈ [0, 0.99].", options: { color: DARK_TEXT } },
  ], { x: 0.9, y: 5.08, w: 11.5, h: 1.6, fontSize: 13 });
}

function methodologySlide() {
  let s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  s.addText("Methodology: Classical PINN vs. QAPINN", { x: 0.6, y: 0.4, w: 12, h: 0.7, fontSize: 26, bold: true, color: NAVY });

  // classical path
  s.addText("Classical PINN", { x: 0.6, y: 1.35, w: 5.8, h: 0.4, fontSize: 16, bold: true, color: TEAL });
  const cbox = { fill: { color: "EAF4FC" }, line: { color: TEAL, width: 1.25 }, rectRadius: 0.06 };
  const steps_c = ["(x, t)", "Linear+tanh ×4\n(20 units)", "u(x, t)"];
  let cx = 0.6;
  steps_c.forEach((txt, i) => {
    s.addShape(pres.ShapeType.roundRect, { x: cx, y: 1.9, w: 1.75, h: 0.95, ...cbox });
    s.addText(txt, { x: cx, y: 1.9, w: 1.75, h: 0.95, fontSize: 11, align: "center", valign: "middle", color: NAVY });
    if (i < steps_c.length - 1) {
      s.addText("→", { x: cx + 1.75, y: 1.9, w: 0.45, h: 0.95, fontSize: 20, align: "center", valign: "middle", color: GRAY });
    }
    cx += 2.2;
  });
  s.addText("1,341 trainable parameters", { x: 0.6, y: 3.0, w: 5.8, h: 0.35, fontSize: 12, italic: true, color: GRAY });

  // quantum path
  s.addText("QAPINN", { x: 0.6, y: 3.7, w: 5.8, h: 0.4, fontSize: 16, bold: true, color: ACCENT });
  const qbox = { fill: { color: "FDEEE3" }, line: { color: ACCENT, width: 1.25 }, rectRadius: 0.06 };
  const steps_q = ["(x, t)", "Encoder\n(2→20→4)", "VQC\n4 qubits", "Decoder\n(4→20→1)", "u(x, t)"];
  let qx = 0.6, qw = 2.15;
  steps_q.forEach((txt, i) => {
    let fillOpt = txt.includes("VQC") ? qbox : cbox;
    s.addShape(pres.ShapeType.roundRect, { x: qx, y: 4.25, w: qw, h: 0.95, ...fillOpt });
    s.addText(txt, { x: qx, y: 4.25, w: qw, h: 0.95, fontSize: 10.5, align: "center", valign: "middle", color: NAVY });
    if (i < steps_q.length - 1) {
      s.addText("→", { x: qx + qw, y: 4.25, w: 0.3, h: 0.95, fontSize: 16, align: "center", valign: "middle", color: GRAY });
    }
    qx += qw + 0.3;
  });
  s.addText("289 parameters (265 classical + 24 quantum)  |  PennyLane default.qubit simulator", { x: 0.6, y: 5.35, w: 9, h: 0.35, fontSize: 12, italic: true, color: GRAY });

  s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 5.95, w: 12.1, h: 1.15, fill: { color: NAVY }, rectRadius: 0.08 });
  s.addText("VQC design: data re-uploading angle encoding (RY, RZ) → trainable rotations (RX,RY,RZ) → entangling block (ring / linear / full CNOT) → ⟨Z⟩ measurement, repeated for D layers.", {
    x: 0.9, y: 6.1, w: 11.5, h: 0.9, fontSize: 12.5, color: "FFFFFF", valign: "middle",
  });
}

function resultsTableSlide() {
  let s = pres.addSlide();
  s.background = { color: LIGHT };
  s.addText("Headline Results", { x: 0.6, y: 0.4, w: 12, h: 0.7, fontSize: 28, bold: true, color: NAVY });

  const rows = [
    [
      { text: "Model", options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } },
      { text: "Rel. L2 Error", options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } },
      { text: "PDE Residual", options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } },
      { text: "Params", options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } },
      { text: "Train Time", options: { bold: true, color: "FFFFFF", fill: { color: NAVY } } },
    ],
    ["Classical PINN (best: Adam+L-BFGS)", "7.9%", "0.0076", "1,341", "180.6 s"].map((t) => ({ text: t, options: { color: DARK_TEXT } })),
    ["Classical PINN (matched budget)", "56.7%", "0.0604", "1,341", "18.2 s"].map((t) => ({ text: t, options: { color: DARK_TEXT } })),
    ["QAPINN (matched budget, 4 qubits)", "56.8%", "0.0908", "289", "≈940 s"].map((t) => ({ text: t, options: { color: DARK_TEXT, bold: true } })),
  ];
  s.addTable(rows, {
    x: 0.6, y: 1.5, w: 12.1,
    colW: [4.3, 2.0, 2.0, 1.6, 2.2],
    border: { type: "solid", color: "E3E6EC", pt: 1 },
    fontSize: 13, autoPage: false, rowH: 0.55,
  });

  s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 4.0, w: 12.1, h: 2.7, fill: { color: "FFFFFF" }, line: { color: "E3E6EC", width: 1 }, rectRadius: 0.08 });
  s.addText([
    { text: "Key finding:  ", options: { bold: true, color: ACCENT, fontSize: 15 } },
    { text: "Under a matched optimizer/data budget, QAPINN and classical PINN reach nearly identical relative L2 error (56.8% vs. 56.7%) — the quantum layer does not hurt accuracy at this budget. But the QAPINN needs ~50× more wall-clock time, purely from quantum-circuit simulation cost.\n\n", options: { fontSize: 14, color: DARK_TEXT } },
    { text: "The classical 'best' baseline (7.9%) shows what's achievable with L-BFGS refinement — impractical for the QAPINN since each L-BFGS line-search closure re-runs the quantum circuit.", options: { fontSize: 13, italic: true, color: GRAY } },
  ], { x: 0.95, y: 4.2, w: 11.4, h: 2.3, valign: "top" });
}

function shockSlide() {
  let s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  s.addText("Same Aggregate Error, Different Failure Mode", { x: 0.6, y: 0.35, w: 12, h: 0.6, fontSize: 24, bold: true, color: NAVY });
  s.addImage({ path: `${FIG}/slices_shock_profile.png`, x: 0.5, y: 1.05, w: 12.3, h: 3.0 });
  s.addText([
    { text: "Classical PINN ", options: { bold: true, color: TEAL } },
    { text: "(fully converged) tracks the true shock almost exactly.  ", options: { color: DARK_TEXT } },
    { text: "QAPINN ", options: { bold: true, color: ACCENT } },
    { text: "learns the correct large-scale trend but smooths the shock into a soft transition — its error is concentrated exactly where the gradient is steepest.", options: { color: DARK_TEXT } },
  ], { x: 0.6, y: 4.25, w: 12.1, h: 0.9, fontSize: 14, valign: "top" });
  s.addImage({ path: `${FIG}/error_heatmaps.png`, x: 1.8, y: 5.05, w: 9.7, h: 2.15 });
}

function explainabilitySlide() {
  let s = pres.addSlide();
  s.background = { color: LIGHT };
  s.addText("Why: A Measurable Bandwidth Limit", { x: 0.6, y: 0.4, w: 12, h: 0.6, fontSize: 26, bold: true, color: NAVY });

  s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 1.2, w: 5.7, h: 2.55, fill: { color: "FFFFFF" }, line: { color: "E3E6EC", width: 1 }, rectRadius: 0.08 });
  s.addText("Gradient sensitivity  |du/dx|", { x: 0.9, y: 1.35, w: 5.1, h: 0.4, fontSize: 15, bold: true, color: NAVY });
  s.addText([
    { text: "Classical PINN max:  ", options: { fontSize: 15, color: DARK_TEXT } },
    { text: "129.7\n", options: { fontSize: 15, color: TEAL, bold: true } },
    { text: "QAPINN max:  ", options: { fontSize: 15, color: DARK_TEXT } },
    { text: "4.63\n\n", options: { fontSize: 15, color: ACCENT, bold: true } },
    { text: "The classical network can represent local slopes ~28× steeper than the QAPINN — directly explaining its ability to fit the shock.", options: { fontSize: 12.5, color: GRAY } },
  ], { x: 0.9, y: 1.85, w: 5.1, h: 1.8, valign: "top" });

  s.addShape(pres.ShapeType.roundRect, { x: 6.6, y: 1.2, w: 6.1, h: 2.55, fill: { color: NAVY }, rectRadius: 0.08 });
  s.addText("The theory (Schuld et al., 2021)", { x: 6.9, y: 1.35, w: 5.5, h: 0.4, fontSize: 15, bold: true, color: TEAL });
  s.addText([
    { text: "An angle-encoded VQC's output is exactly a ", options: { fontSize: 13, color: "FFFFFF" } },
    { text: "truncated Fourier series", options: { fontSize: 13, color: ACCENT, bold: true } },
    { text: " in the input, with max frequency K bounded by encoding depth. A shock needs unbounded high-frequency content — so this is an architectural ceiling, not a training failure.", options: { fontSize: 13, color: "FFFFFF" } },
  ], { x: 6.9, y: 1.85, w: 5.5, h: 1.8, valign: "top" });

  s.addImage({ path: `${FIG}/fourier_spectrum.png`, x: 0.6, y: 4.0, w: 12.1, h: 3.05 });
}

function sweepSlide() {
  let s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  s.addText("Architecture Sweep: Qubits, Depth, Entanglement", { x: 0.6, y: 0.35, w: 12, h: 0.6, fontSize: 24, bold: true, color: NAVY });
  s.addImage({ path: `${FIG}/architecture_sweep_curves.png`, x: 0.7, y: 1.05, w: 6.4, h: 5.0 });

  const findings = [
    { t: "Depth matters most", d: "Depth-3 converges fastest — more encoding repetitions raise the frequency ceiling." },
    { t: "Qubit count: diminishing, costly", d: "2→4→6 qubits gives non-monotonic accuracy gains but exponential simulation cost (177s vs 47s for 6 vs 4 qubits)." },
    { t: "Entanglement: second-order", d: "Ring / linear / full topologies perform similarly for this 1-feature encoding." },
  ];
  let y = 1.3;
  findings.forEach((f) => {
    s.addShape(pres.ShapeType.roundRect, { x: 7.35, y, w: 5.35, h: 1.55, fill: { color: "F7F8FA" }, line: { color: "E3E6EC", width: 1 }, rectRadius: 0.07 });
    s.addText(f.t, { x: 7.6, y: y + 0.13, w: 4.9, h: 0.4, fontSize: 14.5, bold: true, color: ACCENT });
    s.addText(f.d, { x: 7.6, y: y + 0.58, w: 4.9, h: 0.9, fontSize: 12, color: DARK_TEXT, valign: "top" });
    y += 1.8;
  });
}

function conclusionsSlide() {
  let s = pres.addSlide();
  s.background = { color: NAVY };
  s.addText("Conclusions & Recommendations", { x: 0.6, y: 0.4, w: 12, h: 0.6, fontSize: 26, bold: true, color: "FFFFFF" });

  const left = [
    "Under matched budget, QAPINN ≈ classical accuracy, but ~50× slower (simulation cost)",
    "Bandwidth limit is architectural (Fourier series), not an optimization pathology",
    "Circuit depth — not qubit count or entanglement — is the main lever for expressivity",
  ];
  const right = [
    "Best fit: smooth, diffusion-dominated aerospace fields (fewer params, comparable accuracy)",
    "For shocks: pair quantum layer with a classical shock-capturing component, or use much deeper encoding",
    "Future work: hybrid decomposition, encoding-depth sweep, 2D/3D Euler extension, NISQ hardware noise",
  ];

  s.addText("What we found", { x: 0.6, y: 1.3, w: 5.9, h: 0.4, fontSize: 16, bold: true, color: TEAL });
  let y = 1.85;
  left.forEach((t) => {
    s.addText("•  " + t, { x: 0.6, y, w: 5.9, h: 1.1, fontSize: 13.5, color: "E3E6EC", valign: "top" });
    y += 1.25;
  });

  s.addText("What we recommend", { x: 6.85, y: 1.3, w: 5.9, h: 0.4, fontSize: 16, bold: true, color: ACCENT });
  y = 1.85;
  right.forEach((t) => {
    s.addText("•  " + t, { x: 6.85, y, w: 5.9, h: 1.1, fontSize: 13.5, color: "E3E6EC", valign: "top" });
    y += 1.25;
  });

  s.addText("Full report, source code, and reproducibility instructions in the project repository.", {
    x: 0.6, y: 6.7, w: 12.1, h: 0.4, fontSize: 12, italic: true, color: "8A93A6",
  });
}

titleSlide();
motivationSlide();
problemSlide();
datasetSlide();
methodologySlide();
resultsTableSlide();
shockSlide();
explainabilitySlide();
sweepSlide();
conclusionsSlide();

pres.writeFile({ fileName: path.join(__dirname, "..", "report", "QAPINN_slides.pptx") }).then(() => {
  console.log("Slides written.");
});
