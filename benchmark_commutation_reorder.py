#!/usr/bin/env python3
"""
Benchmark script for the commutation-reorder pass.

Compares gate counts with and without the commutation-reorder pass
on QASMBench circuits, using Catalyst's pipeline API.

Usage:
    python benchmark_commutation_reorder.py [small|medium|large|all]

    Defaults to 'small' if no argument given.
"""

import argparse
import os
import re
import shutil
import signal
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
CATALYST_DIR = SCRIPT_DIR / "catalyst"
QASMBENCH_DIR = SCRIPT_DIR / "QASMBench"
COMPILER_BENCH_DIR = SCRIPT_DIR / "quantum-compiler-benchmark-circuits"
SYNTHETIC_DIR = SCRIPT_DIR / "synthetic_circuits"
RUNS_DIR = SCRIPT_DIR / "runs"

# Enable OMP parallelization for lightning.qubit (must be set before importing pennylane).
# This speeds up the simulation portion of each circuit() call.
os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) // 2)))

import pennylane as qml
from catalyst import pipeline, qjit
from catalyst.debug import get_compilation_stage
from catalyst.passes.pass_api import transform, BoundTransform, CompilePipeline
from qiskit import QuantumCircuit, transpile
from qiskit.qasm2 import dumps as qasm2_dumps

# Gate names we count in the MLIR output
GATE_NAMES = ["CNOT", "RZ", "RX", "RY", "Hadamard", "PauliX", "PauliY", "PauliZ",
              "T", "S", "SX", "CZ", "SWAP", "PhaseShift", "Rot"]

TARGETS = {
    # All circuits unified by qubit count.
    # Prefixes: qbs/qbm/qbl = QASMBench small/medium/large dirs;
    #          quarl/quest/qaoa/arithmetic/mctoffoli/msd/shor/grover/vqe/queko = quantum-compiler-benchmark-circuits
    "small": [
        # QASMBench (≤10 qubits)
        "qbs:grover_n2", "qbs:dnn_n2",
        "qbs:basis_change_n3", "qbs:linearsolver_n3",
        "qbs:qft_n4", "qbs:vqe_n4", "qbs:adder_n4", "qbs:basis_trotter_n4",
        "qbs:variational_n4", "qbs:vqe_uccsd_n4",
        "qbs:pea_n5",
        "qbs:qaoa_n6", "qbs:vqe_uccsd_n6",
        "qbs:hhl_n7",
        "qbs:dnn_n8", "qbs:vqe_uccsd_n8", "qbs:bb84_n8",
        "qbs:qpe_n9",
        "qbs:ising_n10", "qbs:hhl_n10",
        # compiler_bench (≤10 qubits)
        # 4 qubits
        "qaoa:qaoa_n4_p4",
        "quest:adder_4",
        "quest:heisenberg_step_5_4", "quest:heisenberg_step_10_4",
        "quest:heisenberg_step_20_4", "quest:heisenberg_step_50_4",
        "quest:vqe_4",
        "vqe:vqe_uccsd_n4",
        # 5 qubits
        "arithmetic:mod5_4",
        "mctoffoli:barenco_tof_3", "mctoffoli:tof_3",
        "quest:hlf_5", "quest:qaoa_5", "quest:qft_5",
        # 6 qubits
        "grover:grover_pigeon2", "grover:grover_pigeon3",
        "qaoa:qaoa_n6_p4",
        "vqe:vqe_uccsd_n6",
        # 7 qubits
        "mctoffoli:barenco_tof_4", "mctoffoli:tof_4",
        "quarl:hwb6",
        # 8 qubits
        "qaoa:qaoa_n8_p4",
        "quarl:ae_nativegates_ibm_tket_8",
        "quarl:portfolioqaoa_nativegates_ibm_tket_8",
        "quarl:portfoliovqe_nativegates_ibm_tket_8",
        "quarl:qaoa_nativegates_ibm_tket_8",
        "quarl:qft_nativegates_ibm_tket_8",
        "quarl:qftentangled_nativegates_ibm_tket_8",
        "quarl:qgan_nativegates_ibm_tket_8",
        "quarl:qpeexact_nativegates_ibm_tket_8",
        "quarl:qpeinexact_nativegates_ibm_tket_8",
        "quarl:vqe_nativegates_ibm_tket_8",
        "quest:TFIM_step_100_8",
        "vqe:vqe_uccsd_n8",
        # 9 qubits
        "arithmetic:mod_mult_55",
        "mctoffoli:barenco_tof_5", "mctoffoli:tof_5",
        "quest:adder_9",
        # 10 qubits
        "arithmetic:vbe_adder_3",
        "qaoa:qaoa_n10_p4",
        "quest:hlf_10", "quest:multiply_10", "quest:qaoa_10", "quest:qft_10",
    ],
    "medium": [
        # QASMBench (11-20 qubits)
        "qbm:sat_n11",                 # 11q
        "qbm:bv_n14",                  # 14q
        "qbm:multiplier_n15", "qbm:qf21_n15",  # 15q
        "qbm:dnn_n16",                 # 16q
        "qbm:qft_n18", "qbm:bigadder_n18",  # 18q
        # compiler_bench (11-20 qubits)
        "arithmetic:mod_red_21",        # 11q
        "arithmetic:gf2^4_mult",        # 12q
        "shor:shor_15_7",               # 12q
        "arithmetic:rc_adder_6",        # 14q
        "qaoa:qaoa_n14_p2",             # 14q
        "arithmetic:csla_mux_3",        # 15q
        "arithmetic:gf2^5_mult",        # 15q
        "msd:msd",                       # 16q
        "quarl:ham15-low", "quarl:ham15-med",  # 17q
        "arithmetic:gf2^6_mult",        # 18q
        "mctoffoli:barenco_tof_10", "mctoffoli:tof_10",  # 19q
        "quarl:ham15-high",             # 20q
    ],
    "large": [
        # QASMBench (>20 qubits)
        "qbm:cat_state_n22",            # 22q
        "qbm:ising_n26",                # 26q
        "qbm:wstate_n27",               # 27q
        "qbl:bv_n30",                   # 30q
        "qbl:knn_n31",                  # 31q
        "qbl:cat_n35", "qbl:wstate_n36", "qbl:adder_n28",
        "qbl:bv_n70",                   # 70q
        # compiler_bench (>20 qubits)
        "arithmetic:adder_8",           # 24q
        "arithmetic:qcla_com_7",        # 24q
        "arithmetic:qcla_mod_7",        # 26q
        "arithmetic:csum_mux_9",        # 30q
    ],
    # Hand-crafted synthetic circuits to validate the pass on known patterns
    "synthetic": [
        "synthetic:cnot_pair_simple",      # 2 CNOTs, 1 RZ between (commutes on control)
        "synthetic:cnot_diag_target",      # 2 CNOTs with RZ+RX commutable gates between
        "synthetic:cnot_chain_4",          # 4 CNOTs interleaved with RZ/RX
        "synthetic:cnot_uncompute_3q",     # compute/uncompute 3-qubit pattern
        "synthetic:cnot_blocked_by_h",     # negative case: H blocks cancellation
    ],
    # Circuits that use unsupported features (reset, if-else, cswap)
    "problematic": [
        "qbs:ipea_n2",                   # uses reset and if-else (classical control)
        "qbs:inverseqft_n4",             # uses undefined classical register
        "qbm:square_root_n18",           # uses reset (unsupported)
        "qbl:bwt_n21", "qbl:bwt_n37", "qbl:bwt_n57",  # uses reset (unsupported)
        # queko files have stray leading `"` that breaks QASM parsing
        "queko:queko_linear_5", "queko:queko_linear_10", "queko:queko_linear_15",
        "queko:queko_mesh_5", "queko:queko_tor_5",
    ],
    # Circuits that OOM or timeout due to size (>30 qubits or millions of gates)
    "too_large": [
        "ising_n34", "ising_n66",   # large: OOM at 34+ qubits
        "qft_n29",                   # large: OOM at 29 qubits
        "dnn_n33",                   # large: OOM at 33 qubits
        "vqe_n24",                   # medium: 2.3M lines, timeout
        "hhl_n14",                   # medium: 3.7M lines, timeout
    ],
}


def count_gates_in_mlir(mlir_str):
    """Count quantum gate occurrences in MLIR string."""
    counts = {}
    total = 0
    for name in GATE_NAMES:
        n = len(re.findall(rf'quantum\.custom "{name}"', mlir_str))
        if n > 0:
            counts[name] = n
            total += n
    return counts, total


# Matches lines like:
#   %out_qubits = quantum.custom "Hadamard"() %1 : !quantum.bit
#   %out_qubits_3:2 = quantum.custom "CNOT"() %3, %out_qubits_2 : !quantum.bit, !quantum.bit
_CUSTOM_RE = re.compile(
    r'^\s*%([A-Za-z0-9_]+)(?::(\d+))?\s*=\s*quantum\.custom\s+"(\w+)"\([^)]*\)\s+([^:]+):'
)
_SSA_RE = re.compile(r'%[A-Za-z0-9_#]+')


def analyze_mlir(mlir_str):
    """Parse MLIR and compute: total gates, CNOT count, largest {CNOT,RZ}
    contiguous block (in textual op order), and circuit depth via SSA-aware
    longest-path propagation through quantum.custom ops."""
    total = 0
    cnot = 0
    pp_run = 0
    max_pp = 0
    depth_of = {}
    max_depth = 0
    counts = {}

    for line in mlir_str.splitlines():
        m = _CUSTOM_RE.match(line)
        if not m:
            continue
        out_base, multi_n, gate, inputs_str = m.groups()

        total += 1
        counts[gate] = counts.get(gate, 0) + 1
        if gate == "CNOT":
            cnot += 1

        if gate in ("CNOT", "RZ"):
            pp_run += 1
            if pp_run > max_pp:
                max_pp = pp_run
        else:
            pp_run = 0

        in_vals = _SSA_RE.findall(inputs_str)
        in_depth = max((depth_of.get(v, 0) for v in in_vals), default=0)
        new_depth = in_depth + 1
        if new_depth > max_depth:
            max_depth = new_depth

        if multi_n is not None:
            n = int(multi_n)
            for i in range(n):
                depth_of[f"%{out_base}#{i}"] = new_depth
        else:
            depth_of[f"%{out_base}"] = new_depth

    return {
        "total": total,
        "cnot": cnot,
        "pp_block": max_pp,
        "depth": max_depth,
        "counts": counts,
    }


def fix_qasm_measures(qasm_str):
    """Fix broken QASM files where measure references undefined registers."""
    # Strip measure and barrier lines, and creg declarations
    lines = []
    for line in qasm_str.split('\n'):
        stripped = line.strip()
        if stripped.startswith('measure') or stripped.startswith('barrier') or stripped.startswith('creg'):
            continue
        lines.append(line)
    return '\n'.join(lines)


def qasm_to_pennylane_via_qiskit(qasm_str, n_wires, optimization_level=0):
    """Load QASM via Qiskit (handles custom gates), transpile to basis gates
    with the given optimization level, then convert back to QASM for PennyLane."""
    # Fix broken measure/creg references
    fixed = fix_qasm_measures(qasm_str)
    qc = QuantumCircuit.from_qasm_str(fixed)

    # Transpile to basis gates with no optimization (just decomposition)
    basis = ['cx', 'rz', 'ry', 'rx', 'x', 'h', 'sx']
    qc_t = transpile(qc, basis_gates=basis, optimization_level=optimization_level)

    # Convert back to QASM for PennyLane
    qasm_out = qasm2_dumps(qc_t)
    return qasm_out, qc_t.num_qubits


def load_qasm_circuits(sizes):
    """Load QASMBench circuits for the given size categories."""
    circuits = []

    # All circuits use "prefix:name" format. Prefix maps to source location:
    qbench_prefix_map = {"qbs": "small", "qbm": "medium", "qbl": "large"}
    compiler_suite_map = {
        "quarl": "quarl_suite",
        "quest": "quest_suite",
        "qaoa": "qaoa",
        "arithmetic": "arithmetic",
        "mctoffoli": "mctoffoli",
        "msd": "msd",
        "shor": "shor",
        "grover": "grover",
        "vqe": "vqe",
        "queko": "queko",
    }

    for category in sizes:
        names = TARGETS.get(category, [])
        for name in names:
            if ":" not in name:
                # Bare names (e.g. problematic category) — try QASMBench dirs
                qasm_path = None
                for sub in ("small", "medium", "large"):
                    p = QASMBENCH_DIR / sub / name / f"{name}.qasm"
                    if p.exists():
                        qasm_path = p
                        break
                if qasm_path is None:
                    continue
            else:
                prefix, circuit_name = name.split(":", 1)
                if prefix in qbench_prefix_map:
                    sub = qbench_prefix_map[prefix]
                    qasm_path = QASMBENCH_DIR / sub / circuit_name / f"{circuit_name}.qasm"
                elif prefix in compiler_suite_map:
                    suite_dir = compiler_suite_map[prefix]
                    qasm_path = COMPILER_BENCH_DIR / suite_dir / f"{circuit_name}.qasm"
                elif prefix == "synthetic":
                    qasm_path = SYNTHETIC_DIR / f"{circuit_name}.qasm"
                else:
                    continue
            if not qasm_path.exists():
                continue
            qasm_str = qasm_path.read_text()

            qreg_matches = re.findall(r'qreg \w+\[(\d+)\]', qasm_str)
            if not qreg_matches:
                continue
            n_wires = sum(int(m) for m in qreg_matches)

            # Load via Qiskit to handle custom gates, transpile to basis gates
            try:
                qasm_t, n_wires_t = qasm_to_pennylane_via_qiskit(qasm_str, n_wires, optimization_level=0)
                circuits.append((name, qasm_t, n_wires_t, True))
            except Exception as e:
                # Fall back to raw QASM if Qiskit fails
                print(f"  Warning: Qiskit transpile failed for {name}, using raw: {e}")
                circuits.append((name, qasm_str, n_wires, False))

    return circuits


TIMEOUT_SEC = 120


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("timed out")


def benchmark_circuit(name, qasm_str, n_wires, already_clean=False):
    """Run a single circuit through both pipelines and compare gate counts + timing."""
    import time
    # batch_obs=True reduces memory for large circuits at small compute cost.
    dev = qml.device("lightning.qubit", wires=n_wires, batch_obs=True)

    try:
        if already_clean:
            # Already processed by Qiskit, should parse cleanly
            circuit_fn = qml.from_qasm(qasm_str, measurements=[qml.expval(qml.PauliZ(0))])
        else:
            circuit_fn = qml.from_qasm(qasm_str, measurements=[qml.expval(qml.PauliZ(0))])
    except Exception as e:
        return None, f"from_qasm failed: {e}"

    def make_pipeline(pass_names):
        passes = []
        for name in pass_names:
            t = transform(pass_name=name)
            passes.append(BoundTransform(t))
        return CompilePipeline(passes)

    pipelines = [
        ("baseline", make_pipeline([])),
        ("peephole", make_pipeline(["cancel-inverses", "merge-rotations"])),
        ("peep_cr_peep", make_pipeline([
            "cancel-inverses", "merge-rotations",
            "commutation-reorder",
            "cancel-inverses", "merge-rotations",
        ])),
        ("peephole_ps", make_pipeline([
            "cancel-inverses", "merge-rotations", "parity-synth",
        ])),
        ("full", make_pipeline([
            "cancel-inverses", "merge-rotations",
            "commutation-reorder",
            "cancel-inverses", "merge-rotations",
            "parity-synth",
        ])),
    ]

    results = {}
    for label, pipe in pipelines:
        try:
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(TIMEOUT_SEC)

            @qjit(keep_intermediate=True)
            @pipeline(pipe)
            @qml.qnode(dev)
            def circuit():
                circuit_fn()
                return qml.expval(qml.PauliZ(0))

            # Explicit compile via aot_compile gives a clean compile-time
            # measurement. The first run after compile still has one-time
            # warmup overhead, so we discard it and average a few warm runs
            # for the exec-time measurement.
            t0 = time.perf_counter()
            circuit.aot_compile()
            compile_time = time.perf_counter() - t0
            circuit()  # warmup, discarded
            warm_times = []
            for _ in range(3):
                tw = time.perf_counter()
                circuit()
                warm_times.append(time.perf_counter() - tw)
            exec_time = sum(warm_times) / len(warm_times)
            signal.alarm(0)
            mlir_ir = get_compilation_stage(circuit, stage="QuantumCompilationStage")
            metrics = analyze_mlir(mlir_ir)
            results[label] = {
                "counts": metrics["counts"],
                "total": metrics["total"],
                "cnot": metrics["cnot"],
                "pp_block": metrics["pp_block"],
                "depth": metrics["depth"],
                "compile_time": compile_time,
                "exec_time": exec_time,
            }
        except TimeoutError:
            signal.alarm(0)
            return None, f"{label} timed out ({TIMEOUT_SEC}s)"
        except Exception as e:
            signal.alarm(0)
            return None, f"{label} pipeline failed: {e}"

    return results, None


def _worker(args):
    """Top-level worker for ProcessPoolExecutor (must be picklable)."""
    name, qasm_str, n_wires, already_clean, runs_root, timeout_sec = args
    # Each worker writes intermediates to its own subdir to avoid file collisions.
    work_dir = Path(runs_root) / f"worker_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(work_dir)
    global TIMEOUT_SEC
    TIMEOUT_SEC = timeout_sec
    results, error = benchmark_circuit(name, qasm_str, n_wires, already_clean)
    return name, n_wires, results, error


PIPELINE_LABELS = ["baseline", "peephole", "peep_cr_peep", "peephole_ps", "full"]
PIPELINE_SHORT = {
    "baseline": "Base", "peephole": "Peep", "peep_cr_peep": "P+CR+P",
    "peephole_ps": "P+PS", "full": "Full",
}


def print_results(all_results):
    """Print 4-pipeline x 4-metric comparison tables per the proposal §5."""
    print("\n" + "=" * 80)
    print("Commutation-Reorder Pass Benchmark Results (5 pipelines x 4 metrics)")
    print("Pipelines: Base=no-opt, Peep=cancel+merge,")
    print("           P+CR+P=Peep+commute-reorder+Peep (standalone reorder),")
    print("           P+PS=Peep+parity-synth, Full=P+CR+P+parity-synth")
    print("Δ column = P+CR+P vs Peep (marginal value of the reorder pass)")
    print("=" * 80)

    metric_keys = [("total", "Total Gates"), ("cnot", "CNOT Count"),
                   ("pp_block", "Largest {CNOT,RZ} Block"), ("depth", "Circuit Depth")]

    for mkey, mlabel in metric_keys:
        print(f"\n--- {mlabel} ---")
        header = f"{'Circuit':<45}" + "".join(f" {PIPELINE_SHORT[p]:>7}" for p in PIPELINE_LABELS) + f" {'Δ P+CR+P vs Peep':>17}"
        print(header)
        print("-" * len(header))

        totals = {p: 0 for p in PIPELINE_LABELS}
        for name, results in all_results:
            row_vals = [results[p].get(mkey, 0) for p in PIPELINE_LABELS]
            for p, v in zip(PIPELINE_LABELS, row_vals):
                totals[p] += v
            peep = results["peephole"].get(mkey, 0)
            pcr = results["peep_cr_peep"].get(mkey, 0)
            delta = pcr - peep
            dpct = (delta / peep * 100) if peep > 0 else 0
            marker = " *" if delta < 0 else ""
            cells = "".join(f" {v:>7}" for v in row_vals)
            print(f"{name:<45}{cells} {delta:>+6} ({dpct:>+5.1f}%){marker}")

        print("-" * len(header))
        peep_t = totals["peephole"]
        pcr_t = totals["peep_cr_peep"]
        delta_t = pcr_t - peep_t
        dpct_t = (delta_t / peep_t * 100) if peep_t > 0 else 0
        cells = "".join(f" {totals[p]:>7}" for p in PIPELINE_LABELS)
        print(f"{'TOTAL':<45}{cells} {delta_t:>+6} ({dpct_t:>+5.1f}%)")

    # Detailed per-gate breakdown for circuits where P+CR+P < Peephole
    # (i.e. the reorder pass alone reduced gate count)
    print("\n\nDetailed gate counts (circuits where P+CR+P < Peephole on total gates):")
    print("=" * 80)
    for name, results in all_results:
        if results["peep_cr_peep"]["total"] >= results["peephole"]["total"]:
            continue
        print(f"\n  {name}:")
        all_gates = set(results["peephole"]["counts"].keys()) | set(results["peep_cr_peep"]["counts"].keys())
        for gate in sorted(all_gates):
            pc = results["peephole"]["counts"].get(gate, 0)
            cc = results["peep_cr_peep"]["counts"].get(gate, 0)
            diff = pc - cc
            diff_str = f"({-diff:+d})" if diff != 0 else ""
            print(f"    {gate:<15} {pc:>5} -> {cc:>5}  {diff_str}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark the commutation-reorder pass")
    parser.add_argument(
        "size", nargs="+", default=["small"],
        choices=["small", "medium", "large", "synthetic", "problematic", "too_large", "all"],
        help="QASMBench categories to run (default: small)",
    )
    parser.add_argument(
        "--timeout", type=int, default=120,
        help="Timeout per circuit in seconds (default: 120)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Write results to a text file",
    )
    parser.add_argument(
        "-j", "--jobs", type=int, default=1,
        help="Number of parallel worker processes (default: 1, sequential)",
    )
    args = parser.parse_args()

    global TIMEOUT_SEC
    TIMEOUT_SEC = args.timeout

    if "all" in args.size:
        sizes = list(TARGETS.keys())
    else:
        sizes = args.size

    # Clean up and create runs directory
    if RUNS_DIR.exists():
        shutil.rmtree(RUNS_DIR)
    RUNS_DIR.mkdir()
    os.chdir(RUNS_DIR)

    print(f"Loading QASMBench circuits ({', '.join(sizes)})...")
    circuits = load_qasm_circuits(sizes)
    print(f"Found {len(circuits)} circuits\n")

    all_results = []
    failed = []

    if args.jobs <= 1:
        for name, qasm_str, n_wires, already_clean in circuits:
            print(f"  Benchmarking {name} ({n_wires} qubits)...", end=" ", flush=True)
            results, error = benchmark_circuit(name, qasm_str, n_wires, already_clean)
            if error:
                print(f"FAILED: {error}")
                failed.append((name, error))
            else:
                p = results["peephole"]["total"]
                cr = results["peep_cr_peep"]["total"]
                pc = results["peephole"]["cnot"]
                crc = results["peep_cr_peep"]["cnot"]
                saved = p - cr
                csaved = pc - crc
                print(f"peep={p} (cnot={pc}), p+cr={cr} (cnot={crc}), saved={saved} cnots={csaved:+d}")
                all_results.append((name, results))
    else:
        # Parallel: each worker chdirs into its own subdir
        runs_root = str(RUNS_DIR.resolve())
        tasks = [
            (name, qasm_str, n_wires, already_clean, runs_root, args.timeout)
            for name, qasm_str, n_wires, already_clean in circuits
        ]
        print(f"Running with {args.jobs} parallel workers...\n")
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(_worker, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                name, n_wires, results, error = fut.result()
                if error:
                    print(f"  {name} ({n_wires}q): FAILED: {error}")
                    failed.append((name, error))
                else:
                    p = results["peephole"]["total"]
                    cr = results["peep_cr_peep"]["total"]
                    pc = results["peephole"]["cnot"]
                    crc = results["peep_cr_peep"]["cnot"]
                    saved = p - cr
                    csaved = pc - crc
                    print(f"  {name} ({n_wires}q): peep={p} (cnot={pc}), p+cr={cr} (cnot={crc}), saved={saved} cnots={csaved:+d}")
                    all_results.append((name, results))
        # Sort results by circuit name in TARGETS order
        order = {n: i for i, (n, _, _, _) in enumerate(circuits)}
        all_results.sort(key=lambda x: order.get(x[0], 1e9))

    if all_results:
        print_results(all_results)

    if failed:
        print(f"\n\nFailed circuits ({len(failed)}):")
        for name, error in failed:
            print(f"  {name}: {error}")

    if args.output:
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if all_results:
                print_results(all_results)
            if failed:
                print(f"\n\nFailed circuits ({len(failed)}):")
                for name, error in failed:
                    print(f"  {name}: {error}")
        out_path = Path(args.output)
        out_path.write_text(buf.getvalue())
        print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
