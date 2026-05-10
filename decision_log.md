# Decision Log — Hybrid QML Classifier (Breast Cancer Wisconsin)

> Cumulative working document. Each section records a key decision,
> the alternatives considered, and the rationale. This material directly
> feeds the final report.

---

## 1. Task selection

**Decision:** Supervised — hybrid classifier on Breast Cancer Wisconsin.

**Rationale:**
- Prior background in medical classification (brain tumor classification
  from MRI scans): familiarity with the pitfalls of medical datasets and
  with proper evaluation protocols.
- The dataset is small enough that the evaluation protocol — not absolute
  accuracy — is the real challenge. Familiar territory.
- The "quantum vs classical" comparison is genuinely meaningful here:
  a well-tuned RBF-SVM reaches ~97%, so there is a solid baseline to
  measure against rather than a strawman.

**Alternatives rejected:**
- CartPole: interesting, but less leveraged by a classical-ML background.
- UnitarySynth: the hardest of the three, would have required too much
  time on new quantum concepts at the cost of overall quality.

---

## 2. Centre of gravity

**Decision:** Part A and Part B as co-centres. Part C lighter (C1: T-gate counting).

**Rationale:**
- Part A provides the software-engineering signal — a clean, extensible,
  tested package.
- Part B is the central research question — without solid experimental
  evidence the project has no answer to the headline question.
- Part C (option C1) is feasible in a few hours without compromising A
  and B: decompose the trained circuit into Clifford+T and analyse
  the T-count.

**Alternative rejected:**
- Part C2 (discrete-parameter QML): requires a full retraining loop with
  discretised parameters, too expensive given the time budget.

---

## 3. QML approach: VQC vs Quantum Kernel

**Decision:** Variational Quantum Classifier (VQC).

**Rationale:**
- Scales better: O(n) cost per sample versus O(n²) for kernel methods.
  On larger datasets the kernel approach becomes computationally
  unusable.
- End-to-end trainable: more flexible, closer to the deep learning
  paradigm.
- More naturally extensible to other tasks (RL, generative models,
  etc.).
- Recent QML literature is moving consistently in this direction.
- Greater personal experience with the variational paradigm.

**Alternatives considered:**
- Quantum Kernel Method (e.g. ZZFeatureMap + SVM): a more surgical
  comparison against RBF-SVM, convex training (no barren plateaus),
  theoretically grounded (Havlíček et al. 2019). Rejected for
  scalability and because it does not transfer practically to the
  team's other directions.

**Known risks to monitor:**
- Barren plateaus on deeper circuits: keep depth low, monitor gradients.
- Parameter matching against the classical baseline: document carefully.

**Design note:** the framework is built so that a Quantum Kernel can be
added as an alternative model via configuration, without touching the
evaluation code. This demonstrates extensibility without paying the
implementation cost up front.

---

## 4. Exploratory data analysis

**Feature structure:**
- 30 features = 10 cellular characteristics × 3 statistics (mean,
  standard error, worst).
- Highly correlated by construction: radius, perimeter, and area show
  correlations of 0.987–0.998 (geometrically linked: perimeter ≈ 2π·radius).
- Continuous, normalisable features — no categorical or sparse columns.

**PCA variance explained:**
- 1 PC → 44.3%
- 4 PC → 79.2%
- 7 PC → 91.0%
- 10 PC → 95.2%
- The natural elbow sits between 4 and 7 components.

**Class separability:**
- PC1 vs PC2 already shows clear visual separation between malignant
  and benign.
- Confirms that the classical baseline (RBF-SVM ~97%) is a serious
  target.
- The challenge for the VQC is real: the classes are linearly
  separable in just a few PCA dimensions.

**Implication:** PCA is the natural reduction choice for this dataset
given its high internal correlation. Feature selection would be less
effective because the redundant features still carry aggregated
information.

---

## 5. Feature reduction and qubit count

**Decision:** PCA as the reduction method. Two configurations for the
architecture study:
- **4 PCs → 4 qubits** (79.2% variance): aggressive, fast, the
  architecture-search baseline.
- **7 PCs → 7 qubits** (91.0% variance): the primary configuration,
  a good quality/cost trade-off.

**Rationale:**
- PCA is the natural choice: the features are highly correlated by
  construction, and PCA decorrelates them while concentrating variance
  along a few principal directions.
- The 4-vs-7 qubit comparison provides one dimension of the architecture
  study almost for free, and lets us measure the impact of qubit count
  on performance.
- Amplitude encoding (which would let 5 qubits hold all 30 features)
  was rejected: preparing arbitrary states requires exponentially deep
  circuits, which is not practical here.

**Critical implementation discipline:**
- StandardScaler and PCA must be fit **on the training set only**.
- Transforms applied separately on train and test.
- This must be tested explicitly to prevent data leakage.

**Alternatives rejected:**
- Feature selection (e.g. mutual information): less effective here
  because redundant features still carry aggregated information.
- Amplitude encoding: compact but the circuits are too deep, not
  realistic.
- Keeping all 30 features: not feasible on a low-qubit simulator.

---

## 6. Encoding design

**Decision:** Angle Encoding with MinMax scaling → [0, π] as the primary
encoding. IQP Encoding as the second encoding for the architecture study
(only at 4 qubits).

**Data-driven rationale:**

*PC distributions:*
- PC1 has skewness 1.014 and range [-5.6, +13.5]: asymmetric with a long
  tail on malignant samples.
- Without scaling, naive angle encoding would saturate rotations outside
  [-π, π], losing discriminative information exactly where it matters.
- MinMax → [0, π] solves the range problem (no values out of range
  after scaling).
- The residual skewness of PC1 is acceptable and carries useful
  information.

*Class separability per component (Cohen's d):*
- PC1: d = 2.49 — dominant, almost all of the discriminative signal.
- PC2–PC4: d = 0.23–0.47 — moderate contribution.
- PC5–PC7: d = 0.07–0.24 — almost no discriminative power.
- → 4 qubits already capture nearly all of the classification-relevant
  information.

*Why IQP is not the primary encoding:*
- The PCA components are decorrelated by construction. The ZZ(PCi · PCj)
  gates in IQP encode interactions between features that are already
  independent → unnecessary overhead.
- IQP deepens the circuit without an expected benefit on this dataset.
- Greater barren-plateau risk with deeper circuits.

*Why re-uploading is not in the primary comparison:*
- Interesting for expressivity, but introduces an extra hyperparameter
  (n_uploads) that complicates the architecture-study comparison.
- A candidate for future work.

**Encoding configurations in the architecture study:**

| Config | Qubits | Encoding | Rationale |
|--------|--------|----------|-----------|
| A      | 4      | Angle    | primary baseline |
| B      | 4      | IQP      | encoding comparison, same dimensionality |
| C      | 7      | Angle    | qubit-count impact, same encoding |

**Implementation discipline:**
- MinMaxScaler must be fit on the training set only (same principle as
  StandardScaler and PCA).
- The [0, π] range is chosen for Ry rotations: it covers the full
  meaningful rotation range without wraparound (Ry is 2π-periodic).

**Choice of rotation gate (Ry vs Rx vs Rz):**

To encode a scalar feature on a single qubit, the natural options are
Rx, Ry, and Rz. **Ry** is chosen because:

- *Rz is useless as a standalone encoding:* Rz(θ)|0⟩ = e^(-iθ/2)|0⟩
  produces only a global phase, which is physically unobservable. All
  features would map to the same observable state → total loss of
  discriminative information.
- *Rx and Ry carry equivalent information,* both mapping θ ∈ [0, π]
  bijectively from |0⟩ to |1⟩.
- *Ry produces real coefficients:* Ry(θ)|0⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩,
  while Rx introduces an −i factor. Standard measurements (e.g. ⟨Z⟩)
  yield real, monotone outputs with Ry → cleaner and more interpretable
  diagnostics.
- *QML literature convention:* Schuld et al., Pérez-Salinas et al., and
  Havlíček et al. all use Ry for angle encoding. Aligning with the
  convention eases comparison with published results and external review.
- *T-gate counting (Part C):* Ry and Rx have similar Clifford+T
  decomposition costs, but the standard decompositions are slightly
  cleaner for Ry.

**Encoding diagnostics (for tests and report):**

Correctness checks built in as both tests and a figure in the report:
- Analytical test: ⟨Z⟩(θ=0) = +1, ⟨Z⟩(θ=π) = −1. Sanity check on
  monotonicity.
- State test: for known inputs, the resulting state must equal
  ⊗ᵢ (cos(θᵢ/2)|0⟩ + sin(θᵢ/2)|1⟩) within float64 tolerance.
- Report figure: distribution of ⟨Z⟩ per qubit after encoding,
  separated by class (malignant vs benign) on real samples. This
  shows how much the classes already separate at the encoding stage,
  before the ansatz acts. If separation is already present, the
  ansatz has less work to do; if not, this becomes the indicator of
  how much the variational part has to "make up for" the encoding.

**Connection to barren plateaus:**
- With 4 qubits and a shallow ansatz, the risk is low.
- With 7 qubits + IQP the circuit becomes significantly deeper —
  this configuration is excluded from the architecture study for
  exactly this reason.
- Monitor gradient norms during training as a diagnostic.

---

## 7. Ansatz design

**Decision:** Hardware Efficient Ansatz (HEA) as the primary ansatz.
Strongly Entangling Layers (SEL) at L=1 as the second point in the
architecture study.

**Rationale for HEA:**

*Adaptability across qubit-count configurations:*
- Scales coherently with qubit count: at fixed layer depth, adding
  qubits adds rotations and CNOTs in a systematic way.
- Parameter count grows linearly with qubits → the classical baseline
  can be scaled accordingly, keeping the comparison honest.
- A problem-specific ansatz would require a redesign for each
  configuration.

*Effect on results, with literature in mind:*
- Papers reporting suspiciously high accuracy on this dataset almost
  always use overparameterised ansätze that memorise the small
  training set.
- Cerezo et al. 2021: deep ansätze with many qubits have gradients
  that vanish exponentially — training converges for the wrong reasons.
- Defensible choice: L=1 or L=2, parameter count documented
  explicitly and matched against the baseline → the opposite of what
  the suspicious papers do.
- With ~455 training samples, parameter counts in the tens are
  appropriate, not the hundreds.

*Future scalability and fault-tolerance compatibility:*
- HEA is designed for real hardware: every gate maps onto native
  operations.
- Ry/Rz rotations + CNOTs decompose into Clifford+T in a standard
  way → compatible with Part C (T-gate counting) without extra
  preprocessing.
- SEL uses arbitrary 3-parameter rotations per qubit → higher T-count.

**Architecture study — full configuration grid:**

| Config | Qubits | Encoding | Ansatz   | Parameters (approx) |
|--------|--------|----------|----------|--------------------|
| A      | 4      | Angle    | HEA L=1  | ~8                 |
| B      | 4      | IQP      | HEA L=1  | ~8                 |
| C      | 7      | Angle    | HEA L=1  | ~14                |
| D      | 4      | Angle    | SEL L=1  | ~12                |

Config A is the primary reference point.
A vs B → encoding impact.
A vs C → qubit-count impact.
A vs D → ansatz impact.

**Parameters and classical baseline:**
- HEA 4 qubits L=1: ~8 parameters → baseline: a 4→4→1 neural network
  (≈24 parameters) or a tuned-regularisation logistic regression.
- The baseline must be tuned (grid search over C for LR, over kernel
  hyperparameters for SVM).
- Parameter matching documented explicitly in the report.

**Implementation discipline:**
- Maximum depth L=2 to avoid barren plateaus.
- Monitor gradient norms during training as a diagnostic.
- Measure a single qubit (local measurement) to further reduce the
  barren-plateau risk relative to global measurements.

---

## 8. Evaluation metrics

**Decision:** Explicit distinction between classification metrics
(Level 1) and "quantum usefulness" metrics (Level 2).

### Level 1 — Classification metrics

**Selection:** AUC-ROC, recall on malignant (sensitivity), MCC.

**Rationale:**
- Accuracy alone is unreliable: the dataset is imbalanced (37%
  malignant, 63% benign), and a constant classifier already reaches 63%.
- *AUC-ROC*: threshold-independent, robust to imbalance, comparable
  across models.
- *Recall on malignant*: in a medical context this is the clinically
  most relevant metric — a false negative (a missed tumour) is far
  more costly than a false positive.
- *MCC (Matthews Correlation Coefficient)*: a single number that
  captures all four quadrants of the confusion matrix, robust to
  imbalance, complementary to AUC-ROC.

**Accuracy is also reported** for comparison with the literature, but
not as the primary metric.

### Level 2 — Quantum usefulness metrics

**Selection:** Learning curve over training size (primary) +
Effective dimension (supplementary).

**Rationale:**

*Learning curve over training size:*
- Direct and interpretable: train on increasing fractions of the
  training set (50/100/200/300/400 samples) and measure AUC-ROC.
- Visually answers the research question: *"at equal data, who
  learns more?"*
- Comparable across all VQC configurations and against the classical
  baseline on the same plot.
- If the curves cross (VQC better with little data, classical better
  with more), this becomes an interesting story.
- Cost: high but manageable (~500 trainings total with a lightweight
  HEA).

*Effective dimension (Abbas et al. 2021, "The power of quantum neural
networks"):*
- Direct measure of how much of the model's capacity is actually used,
  via Fisher Information.
- Normalised by parameter count → comparable across architectures.
- Computed identically for VQC and classical neural networks → clean
  comparison.
- Computed only on the winning model from Part B (not over the full
  grid) for cost reasons.
- Rigorous confirmation: *"at matched parameter count, the VQC has
  higher effective dimension than the classical baseline"* would be
  strong evidence of usefulness.

**Metrics rejected or relegated to diagnostics:**
- *Expressibility (Sim et al. 2019)*: used as a diagnostic in the
  architecture study (HEA vs SEL), not as a primary metric. Measures
  the circuit's potential, not its actual contribution on the data.
- *Gradient norm comparison*: used as a barren-plateau diagnostic
  during training, not as a reported result. Indicates training
  health, not quantum utility.
- *Quantum kernel alignment*: only relevant for kernel methods,
  rejected together with the kernel approach.

### Critical prerequisite for Level 2 validity

**Parameter matching against the classical baseline is a prerequisite,
not a detail:**
- Level 2 metrics depend on model capacity.
- A valid comparison requires: same parameter count ± a small
  tolerance.
- Documented explicitly in the report as a table: *"VQC config X has
  N parameters; the classical baseline has N±δ parameters."*
- Baseline hyperparameter tuning (regularisation, learning rate)
  performed under the same protocol.

---

## 9. Evaluation protocol

**Decision:** Repeated stratified k-fold cross-validation with a
hold-out test set, multiple seeds for training stochasticity, and
hyperparameter tuning of the baseline inside the CV loop.

### Protocol structure

```
For each configuration (A, B, C, D + baseline):
  Outer seed × 10 (training stochasticity):
    Hold-out test set: 20% stratified (~114 samples)
    Training pool:     80% (~455 samples)

    Repeated stratified 5-fold CV (3 repetitions, different shuffle):
      For each fold:
        - Fit StandardScaler + PCA + MinMaxScaler on training fold ONLY
        - Transform on validation fold (no leakage)
        - Hyperparameter tuning of the baseline (grid search) within fold
        - Train VQC and baseline
        - Evaluate on validation fold
      Aggregate: mean ± std over 15 measurements (5 folds × 3 reps)

  Select winning configuration: best mean AUC-ROC
  Final evaluation on hold-out test (touched once, on the winner)

Per-configuration result: mean ± std over 10 seeds × 15 CV measurements
                          = 150 measurements
```

### Rationale

*Why repeated stratified k-fold:*
- The dataset is small (569 samples): a single fold split can give
  misleading results, repetition stabilises the estimate.
- Stratification is mandatory given the 37/63 imbalance.

*Why a separate hold-out test set:*
- The architecture study selects the configuration via CV → reporting
  the same numbers as "final performance" is data snooping.
- The test set is touched once on the winning configuration → honest.

*Why 10 seeds:*
- The QML literature standard is 5–10. Available hardware allows 10
  without penalty.
- Tighter error bars → statistically more solid conclusions.

*Why hyperparameter tuning inside the CV loop:*
- Tuning before CV sees data it should not → leakage.
- The RBF-SVM baseline runs a 5×5 grid search (C, gamma) inside each
  fold.
- Any VQC hyperparameters (learning rate, n_epochs) are tuned under
  the same logic.

### Computational considerations

**Available hardware:** workstation with i9-13900KF (24 threads),
64 GB RAM, RTX 5080 + RTX 3090.

**Real bottleneck:** not the single training (PennyLane on CPU is
fast below ~12 qubits, and GPUs do not help below ~15–20 qubits for
quantum simulators) but the total number of experiments.

**Strategy:** parallelise across 24 CPU threads via multiprocessing.
GPUs used only for the classical NN baseline if needed.

**Total cost estimate:**
- 4 VQC configs × 10 seeds × 15 CV measurements = 600 trainings
- Learning curve: 8 points × 4 configs × 10 seeds = 320 extra trainings
- Effective dimension only on the winning config
- With HEA 4 qubits L=1 (~30–60 s per training on a single CPU): a
  few hours when parallelised.

### Rigor vs breadth

Given access to sufficient hardware, the deliberate choice is to
invest extra compute in **statistical rigor** (more seeds, repeated
CV, more granular learning curves) rather than in **breadth of the
architecture study** (more configurations).

Rationale: the task explicitly evaluates the calibration of conclusions
and the quality of the evaluation protocol more than the breadth of
the configuration grid. The research question requires tight error
bars to be answered defensibly.

---

## 10. Python package structure

**Decision:** Installable package with clean separation of concerns,
config-driven via YAML, sklearn-like interface for models.

### Layout

```
qml_classifier/
├── pyproject.toml              # installable package
├── README.md
├── report.md
├── decision_log.md
│
├── src/qml_classifier/
│   ├── data/
│   │   ├── loader.py           # load_breast_cancer wrapper
│   │   └── preprocessing.py    # StandardScaler + PCA + MinMaxScaler pipeline
│   │
│   ├── encoding/
│   │   ├── base.py             # BaseEncoding abstract class
│   │   ├── angle.py            # AngleEncoding
│   │   └── iqp.py              # IQPEncoding
│   │
│   ├── ansatz/
│   │   ├── base.py             # BaseAnsatz abstract class
│   │   ├── hea.py              # HardwareEfficientAnsatz
│   │   └── sel.py              # StronglyEntanglingLayers
│   │
│   ├── models/
│   │   ├── base.py             # BaseClassifier (fit/predict/predict_proba)
│   │   ├── vqc.py              # VQC: assembles encoding + ansatz + measurement
│   │   ├── classical_nn.py     # parameter-matched NN baseline
│   │   └── classical_svm.py    # tuned RBF-SVM baseline
│   │
│   ├── evaluation/
│   │   ├── crossval.py         # repeated stratified k-fold + nested loop
│   │   ├── metrics.py          # AUC-ROC, recall, MCC + helpers
│   │   ├── learning_curve.py   # learning curve generator
│   │   └── effective_dim.py    # Fisher info + effective dimension
│   │
│   └── utils/
│       ├── seeding.py
│       └── parallel.py
│
├── configs/
│   ├── base.yaml               # shared config (dataset, splits, seeds)
│   ├── vqc_4q_angle_hea.yaml   # config A
│   ├── vqc_4q_iqp_hea.yaml     # config B
│   ├── vqc_7q_angle_hea.yaml   # config C
│   ├── vqc_4q_angle_sel.yaml   # config D
│   └── baseline_svm.yaml
│
├── experiments/
│   ├── run_experiment.py       # entry point: YAML → results
│   ├── run_architecture_study.py
│   ├── run_learning_curves.py
│   └── run_part_c.py           # T-gate counting
│
├── tests/                      # unit + integration tests
│
└── results/
    ├── figures/
    └── tables/
```

### Key abstractions

**BaseClassifier (sklearn-like interface):**
- `fit(X, y)` / `predict(X)` / `predict_proba(X)`
- Implemented by VQC, ClassicalNN, ClassicalSVM.
- This is what enables "config change, not code change": the CV loop
  is agnostic to the model class.

**BaseEncoding and BaseAnsatz:**
- Separate abstract classes → VQC composes them.
- Allows surgical comparisons: switching encoding (A vs B) or ansatz
  (A vs D) is a single line of YAML.
- Each encoding/ansatz exposes an `n_params(...)` method for
  parameter matching.

**Config-driven via YAML:**
- One experiment = one YAML file.
- Every run is reproducible: `python run_experiment.py --config configs/X.yaml`
- No hardcoded hyperparameters anywhere.

### Deliberately NOT abstracted

To be documented explicitly in the report as conscious choices:

- **Dataset:** hardcoded to Breast Cancer Wisconsin (the task requires
  it).
- **Primary metric:** AUC-ROC fixed (a motivated choice, not a runtime
  option).
- **Quantum backend:** PennyLane (the framework required by the task).

Abstracting these would be over-engineering — flexibility for cases
that do not arise here.

### Meaningful tests (no coverage theatre)

| Test | What it verifies |
|------|------------------|
| test_preprocessing | No leakage: fit on train only, transform on test |
| test_encoding | Correct output shape, consistent n_params |
| test_ansatz | Unitary state, parameters initialised correctly |
| test_models | Common interface (fit/predict), reproducibility under fixed seed |
| test_metrics | AUC-ROC and MCC verified against sklearn |
| test_crossval | Correct stratification, no sample shared across folds |

### Dependency stack (versions to pin)

- pennylane (quantum circuits)
- numpy, scipy
- scikit-learn (classical baselines, preprocessing, metrics)
- pyyaml (config)
- pytest (tests)
- matplotlib, seaborn (plots)

Decision on the classical ML framework: **scikit-learn + PyTorch**.
- scikit-learn for SVM, preprocessing, metrics, CV (it is the standard).
- PyTorch for the neural-network baseline and for integration with
  PennyLane (PennyLane interfaces cleanly with `torch.nn.Module` for
  the VQC).

---

## Status

All design decisions are in place. Ready for implementation in
Claude Code.