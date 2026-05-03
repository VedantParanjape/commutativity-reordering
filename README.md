# Commutation Reorder

A new MLIR pass for the [Catalyst](https://github.com/PennyLaneAI/catalyst)
quantum compiler that reorders commuting gates to expose latent
optimization opportunities for downstream peephole and phase-polynomial
passes.

## Clone

Catalyst, QASMBench, and the qqq-wisc benchmark suite are tracked as
git submodules, so clone recursively:

```bash
git clone --recurse-submodules https://github.com/VedantParanjape/commutativity-reordering.git
cd commutativity-reordering
```

If you already cloned without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

## Repository layout

```
benchmark_commutation_reorder.py   # benchmark harness (5 pipelines x 4 metrics)
catalyst/                           # Catalyst source (with the new pass applied)
QASMBench/                          # QASMBench circuit suite
quantum-compiler-benchmark-circuits/# qqq-wisc benchmark suite
synthetic_circuits/                 # hand-written stress tests
```

## 1. Build Catalyst (with the commutation-reorder pass)

The `catalyst/` subdirectory is a checkout of Catalyst that already
contains the new pass. Build it from source:

```bash
cd catalyst

# System prerequisites: a recent clang/gcc, cmake >= 3.20, ninja, and
# Python 3.10+. On macOS you'll also want llvm@16 from Homebrew.
pip install -r requirements.txt

# Build the MLIR dialects, runtime, and Python frontend.
# This compiles LLVM/MLIR + Catalyst and takes a while (~30-60 min cold).
make all -j$(nproc)

# Make the in-tree build importable as `catalyst` and `pennylane_catalyst`.
pip install -e frontend
```

Sanity-check the build:

```bash
python -c "from catalyst import qjit; print('catalyst OK')"
```

If the MLIR pass shared library is missing, rerun `make dialects` and
`make runtime` from inside `catalyst/`.

## 2. Run the benchmark

From the repository root

```bash
python3 benchmark_commutation_reorder.py small
```

The script compiles each circuit through five Catalyst pipeline
configurations (Baseline, P, P+CR+P, P+PS, Full), counts gates from the
post-pipeline MLIR, and reports gate-count, CNOT, largest
$\{\text{CNOT}, R_z\}$ block, and depth metrics. Compile time is
measured via Catalyst's explicit `aot_compile()` entry point;
execution time is averaged over warm runs.

### Common flags

```bash
# Run a specific size class (small | medium | large | synthetic | all)
python3 benchmark_commutation_reorder.py medium

# Multiple sizes
python3 benchmark_commutation_reorder.py small medium

# Per-circuit timeout (seconds)
python3 benchmark_commutation_reorder.py small --timeout 300

# Save the formatted table to a file
python3 benchmark_commutation_reorder.py small -o runs/small.txt

# Run circuits in parallel worker processes
python3 benchmark_commutation_reorder.py small -j 4
```

Per-circuit MLIR dumps for each pipeline land in `runs/`.
