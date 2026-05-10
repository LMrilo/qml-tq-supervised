# CLAUDE.md

> Persistent instructions for Claude Code on this project.
> Read this file at the start of every session.

---

## Project context

This is a take-home assignment for a **Quantum Machine Learning Researcher** role
at Terra Quantum. The task is to build a hybrid quantum-classical classifier on
the Breast Cancer Wisconsin (Diagnostic) dataset and determine, with evidence,
whether the quantum component contributes anything beyond a parameter-matched
classical baseline.

**Time budget:** ~24 hours of focused work total. Prioritize correctness,
rigor, and clarity over scope. If a feature would push past the budget,
flag it and propose to cut.

**Submission:** a git repository with code, tests, configs, and a written
report (`report.md` or `report.pdf`).

---

## Authoritative reference

**`decision_log.md`** in the repo root contains every design decision already
made, their alternatives, and their motivations. It is the source of truth.

- Do not deviate from it without explicitly flagging the deviation and asking
  before proceeding.
- If something is ambiguous in the log, ask rather than guess.
- When implementing a module, re-read the relevant section of the log first.

The decision log will become the backbone of the final report. Keep it
updated if a decision changes during implementation.

---

## Centre of gravity

**Part A (framework) + Part B (research question)** are co-centres.
**Part C (T-gate counting, option C1)** is intentionally lighter.

This means:
- The package design must be clean, tested, extensible (Part A signal).
- The empirical study must have honest error bars and a defensible
  conclusion (Part B signal).
- Part C is a focused probe, not polished research.

---

## Hard constraints

### Required tooling
- **Quantum framework:** PennyLane (required by the task spec).
- **Classical ML:** scikit-learn for baselines/preprocessing/metrics,
  PyTorch for the neural network baseline and VQC integration.
- **Config format:** YAML.
- **Tests:** pytest.

### Required behaviours
- **No data leakage.** All preprocessing (StandardScaler, PCA, MinMaxScaler)
  must be fit only on training data within each CV fold. There must be
  a test that explicitly verifies this.
- **Config-driven experiments.** No hyperparameters hardcoded in scripts.
  Every experiment runs from a YAML file.
- **Reproducibility.** All randomness must accept a seed. Running the same
  config twice must produce the same results.
- **One command setup, one command per experiment.** From a fresh clone,
  `pip install -e .` (or equivalent) sets up the env. Each figure in the
  report must be reproducible by a single documented command.
- **Model interchangeability.** Switching VQC ↔ classical baseline must be
  a config change, not a code change. The CV loop must be agnostic to the
  model class.

---

## Architecture (from decision log)

### Configurations under study
| Config | Qubits | Encoding | Ansatz  | Purpose                  |
|--------|--------|----------|---------|--------------------------|
| A      | 4      | Angle    | HEA L=1 | primary baseline         |
| B      | 4      | IQP      | HEA L=1 | encoding comparison      |
| C      | 7      | Angle    | HEA L=1 | qubit count comparison   |
| D      | 4      | Angle    | SEL L=1 | ansatz comparison        |
| —      | —      | —        | —       | classical: SVM-RBF + NN  |

### Pipeline order
`load → StandardScaler → PCA → MinMaxScaler[0, π] → encoding → ansatz → measurement → classical head (optional)`

### Evaluation protocol
- 10 outer seeds × repeated stratified 5-fold CV (3 repetitions).
- 20% stratified hold-out test set, touched once on the winning config.
- Hyperparameter tuning of the baseline inside the CV loop (no leakage).
- Metrics: AUC-ROC (primary), recall on malignant, MCC, plus learning curve
  and effective dimension as Level-2 "quantum usefulness" metrics.

---

## Working style

### Before writing code
For each module, propose:
1. Class/function structure and public interface (with type hints).
2. What the tests will verify.
3. Any deviation from the decision log.

Wait for confirmation before implementing.

### While writing code
- Type hints on all public APIs.
- Google-style docstrings on all public functions and classes.
- Raise informative exceptions on invalid inputs; do not fail silently.
- Keep functions small and single-purpose.
- Prefer composition over inheritance; abstract base classes only where
  the decision log calls for them (`BaseEncoding`, `BaseAnsatz`,
  `BaseClassifier`).

### After writing code
- Run the module's tests before moving to the next module.
- Commit atomically with conventional commit messages
  (`feat(...)`, `test(...)`, `fix(...)`, `docs(...)`).
- No commits with names like `final_v2_FINAL.ipynb`.

### Commit attribution (Co-Authored-By policy)

Use `Co-Authored-By: Claude` only when Claude meaningfully contributed
to the design or implementation of that specific commit. **Do NOT include
the tag by default on every commit.** Default-tagging overclaims
contribution and distorts the git log against the candidate.

**Include the tag when:**
- Claude proposed the implementation design that was adopted (e.g. the
  three-layer leakage protection, the type-tagged seed derivation,
  the synthetic-extreme no-clipping test)
- Claude wrote non-trivial code that the user reviewed and approved
- Claude proposed a test strategy or specific test that was implemented

**Omit the tag when:**
- The user gave a detailed spec and Claude only typed it out
- The commit is a small fix the user identified and directed
- The commit is formatting, comments, README, or git plumbing
- The commit modifies `report.md` or `decision_log.md` (user's voice)
- The user wrote the code themselves with Claude only as syntax helper

When in doubt, ask before committing. Default toward omission unless
Claude's contribution is substantive.

The git log will be read alongside the LLM disclosure paragraph in the
report. The two must tell a consistent story: tags appear where Claude
substantively contributed, are absent where the user drove the work.

---

## Implementation order

Follow the dependency chain, not alphabetical order:

1. `utils/seeding.py` — base for everything
2. `data/loader.py` + `data/preprocessing.py`
3. `encoding/` (base + AngleEncoding + IQPEncoding)
4. `ansatz/` (base + HEA + SEL)
5. `models/vqc.py`
6. `models/classical_nn.py` + `models/classical_svm.py`
7. `evaluation/metrics.py`
8. `evaluation/crossval.py`
9. `evaluation/learning_curve.py` + `evaluation/effective_dim.py`
10. `experiments/run_experiment.py`
11. `configs/*.yaml`
12. `experiments/run_part_c.py` (T-gate counting)

Implement, test, and commit each step before moving on.

---

## Tests that matter

These are non-negotiable and must be present:

| Test                         | What it verifies                                   |
|------------------------------|----------------------------------------------------|
| `test_preprocessing_no_leakage` | Scaler/PCA fit only on train, transform on test |
| `test_encoding_n_params`     | `n_params()` matches actual parameter count        |
| `test_ansatz_unitarity`      | Resulting circuit produces a unitary state         |
| `test_models_common_interface` | All classifiers expose fit/predict/predict_proba |
| `test_models_reproducibility`  | Same seed → same output                          |
| `test_crossval_stratification` | Class proportions preserved across folds         |
| `test_crossval_no_overlap`   | No sample appears in both train and test of a fold |
| `test_metrics_against_sklearn` | Custom metric implementations match sklearn      |

Avoid coverage theatre — tests that just call functions without checking
meaningful behaviour are not useful.

---

## Hardware available

Workstation with i9-13900KF (24 threads), 64 GB RAM, RTX 5080 + RTX 3090.

- PennyLane on CPU is fast enough for 4–7 qubit circuits; GPUs do not help
  significantly below ~15 qubits.
- Use multiprocessing across CPU threads for parallelizing seeds and folds.
- GPUs may be used for the classical NN baseline if needed.

The hardware budget allows the rigorous evaluation protocol described above
without compromise. Spend compute on rigor (more seeds, repeated CV), not
on broader architecture sweeps.

---

## Things deliberately NOT abstracted

Document these in the report as conscious choices, not oversights:

- **Dataset:** hardcoded to Breast Cancer Wisconsin (task requires it).
- **Primary metric:** AUC-ROC fixed (not a runtime option).
- **Quantum backend:** PennyLane (task requires it).

Abstracting these would be over-engineering — flexibility for cases that
do not arise.

---

## Report

The report (`report.md` or `report.pdf`, ~8–12 pages including figures) will
be assembled from the decision log + experimental results. Sections required
by the task spec:

1. Framing
2. Framework design
3. Data handling
4. Experimental setup
5. Usefulness metrics
6. Results (with error bars, calibrated answer to the research question)
7. Fault-tolerance probe (Part C)
8. Limitations and next steps
9. LLM usage disclosure

The report must not read as a chronological lab notebook. It must be
self-contained, honest about limitations, and curated.

---

## On asking questions

When in doubt, ask. The task spec explicitly invites this:
> *"It is also fine to write 'I assumed X because the spec was ambiguous,
> and here is why' in the report and carry on."*

The same applies to the user during implementation: flag ambiguities
rather than guessing.

---

## On LLM usage disclosure

This file and `decision_log.md` were produced collaboratively with Claude
(web interface) acting as a sparring partner during the design phase.
The implementation uses Claude Code with the opusplan model.

The final report must include a disclosure paragraph that is **specific
and honest**, not generic. Track during implementation:

- **What Claude proposed and was adopted** — e.g. specific design patterns,
  test strategies, error-handling choices.
- **What the user designed independently** — e.g. metric choices, encoding
  rationale, evaluation protocol, EDA-driven decisions.
- **Errors the user caught and corrected.** These are concrete evidence
  of active judgment. Running list:
  - Hallucinated setuptools `build-backend` string (`setuptools.backends.legacy:build`)
  - Overly broad `.gitignore` that would have excluded report figures
  - Missing virtualenv discipline (initial install into system Python)
  - Inconsistent seed validation between `seeding.py` and `loader.py`
  - Lazy 4.0 tolerance fix in a float-precision test (would have masked real misconfiguration)

The disclosure paragraph should describe **what** was used (Claude, Claude
Code) and **how** it was used, as the task spec requests. Tier/subscription
details are not explicitly requested by the spec and do not need to be
volunteered. If asked directly in follow-up, answer truthfully.

The git log (read alongside this disclosure) should tell a consistent
story with the Co-Authored-By tags. See "Commit attribution" above.