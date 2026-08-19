#!/usr/bin/env python3
"""Generate MQT Bench circuits, synthesize them to Clifford+T with
Ross-Selinger, and benchmark TopoLS Part-Opt vs Full-Opt.

Place this file in TopoLS/docs/ (you may rename it to run_mqt_topols.py) and
run it from the TopoLS repository root with:

    uv run python docs/run_mqt_topols.py

Useful options:

    # Change Ross-Selinger approximation precision.
    uv run python docs/run_mqt_topols.py --epsilon 1e-3

    # Generate QASM/statistics only; do not run TopoLS.
    uv run python docs/run_mqt_topols.py --generate-only

    # Change the automatic TopoLS gate-count cutoff.
    uv run python docs/run_mqt_topols.py --max-gates 1500

    # Run even circuits above the cutoff.
    uv run python docs/run_mqt_topols.py --force-oversized

The script generates *all* benchmark QASM files first, prints a summary table,
and only then starts TopoLS. Circuits exceeding --max-gates are skipped unless
--force-oversized is supplied.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from mqt.bench import BenchmarkLevel, get_benchmark
import pyzx as zx
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import BasisTranslator, UnitarySynthesis
from qiskit.transpiler.passes.synthesis.plugin import unitary_synthesis_plugin_names


DOCS_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = DOCS_DIR / "benchmark"
RESULT_DIR = DOCS_DIR / "result" / "mqt_experiments"
RAW_DIR = RESULT_DIR / "raw_topols"
JSON_PATH = RESULT_DIR / "mqt_topols_results.json"

# Start small. MQT Bench's circuit_size parameter is benchmark-specific and is
# not guaranteed to mean exactly the same thing for every benchmark.
CASES = [
    {"name": "qft", "size": 6, "logical_per_row": 2, "b0": 1},
    {"name": "qpeexact", "size": 6, "logical_per_row": 2, "b0": 0},
    {"name": "grover", "size": 6, "logical_per_row": 2, "b0": 0},
    {"name": "draper_qft_adder", "size": 6, "logical_per_row": 2, "b0": 0},
]

# TopoLS paper/repository mapping:
#   Part-Opt: topology-aware partitioning, placement/direction optimization off.
#   Full-Opt: all TopoLS optimizations, including placement/direction optimization.
# The repository's exp.py uses the same shared settings and toggles -dir 0/1.
METHODS = [
    {"name": "part_opt", "label": "Part-Opt", "dir_opt": 0},
    {"name": "full_opt", "label": "Full-Opt", "dir_opt": 1},
]

# Shared TopoLS settings matching the repository's experiment driver.
BLOCK_SIZE_MAX = 20
ZX_OPT = 1
NUM_SEEDS = 2
MCTS_TIME_BOUND_S = 2
MCTS_ITERATIONS = 1000
SPREAD = 0
SEED_INIT = 0

# First lower the algorithm to an epsilon-independent continuous basis.
# Then invoke Qiskit's UnitarySynthesis pass with the official gridsynth
# plugin on the RZ gates. Any remaining exact Clifford gates are translated
# to the final Clifford+T basis by Qiskit's BasisTranslator.
PRE_SYNTHESIS_BASIS = ["rz", "sx", "x", "cx"]
CLIFFORD_T_BASIS = ["x", "z", "h", "s", "sdg", "t", "tdg", "cx"]
TOPOLS_COMPATIBLE_GATES = set(CLIFFORD_T_BASIS) | {"barrier"}

DEFAULT_EPSILON = 1e-3
DEFAULT_MAX_GATES = 2000
QISKIT_SEED = 10


METRIC_PATTERNS = {
    "volume": re.compile(r"Space-time volume:\s*([0-9.eE+-]+)"),
    "time": re.compile(r"^Time:\s*([0-9.eE+-]+)", re.MULTILINE),
    "space": re.compile(r"^Space:\s*([0-9.eE+-]+)", re.MULTILINE),
    "compilation_time_s": re.compile(r"Compilation time:\s*([0-9.eE+-]+)"),
}

DIM_PATTERN = re.compile(
    r"x_length:\s*([0-9.eE+-]+)\s+"
    r"y_length:\s*([0-9.eE+-]+)\s+"
    r"z_length:\s*([0-9.eE+-]+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate MQT Bench Clifford+T circuits and compare TopoLS "
            "Part-Opt against Full-Opt."
        )
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=DEFAULT_EPSILON,
        help=(
            "Ross-Selinger approximation error for each RZ synthesis "
            f"(default: {DEFAULT_EPSILON:g})."
        ),
    )
    parser.add_argument(
        "--max-gates",
        type=int,
        default=DEFAULT_MAX_GATES,
        help=(
            "Skip TopoLS for circuits with more than this many non-barrier "
            f"gates (default: {DEFAULT_MAX_GATES}). QASM is still generated."
        ),
    )
    parser.add_argument(
        "--force-oversized",
        action="store_true",
        help="Run TopoLS even when a circuit exceeds --max-gates.",
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Generate all QASM files and print statistics, but do not run TopoLS.",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=JSON_PATH,
        help=f"JSON output path (default: {JSON_PATH}).",
    )

    args = parser.parse_args()

    if not (0.0 < args.epsilon < 1.0):
        parser.error("--epsilon must satisfy 0 < epsilon < 1")
    if args.max_gates <= 0:
        parser.error("--max-gates must be positive")

    return args


def ensure_dirs(results_file: Path) -> None:
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)


def check_gridsynth_available() -> None:
    names = set(unitary_synthesis_plugin_names())
    if "gridsynth" not in names:
        raise RuntimeError(
            "Qiskit's Ross-Selinger unitary-synthesis plugin ('gridsynth') "
            "is not available in this environment.\n"
            f"Installed unitary synthesis plugins: {sorted(names)}"
        )


def synthesize_with_gridsynth(qc: QuantumCircuit, epsilon: float) -> QuantumCircuit:
    """Use Qiskit's UnitarySynthesis pass to Ross-Selinger-synthesize RZ gates."""
    lowered = transpile(
        qc,
        basis_gates=PRE_SYNTHESIS_BASIS,
        optimization_level=2,
        seed_transpiler=QISKIT_SEED,
    )

    synthesis_pm = PassManager(
        [
            UnitarySynthesis(
                basis_gates=CLIFFORD_T_BASIS,
                method="gridsynth",
                synth_gates=["rz"],
                plugin_config={"epsilon": epsilon},
                fallback_on_default=False,
            ),
            BasisTranslator(SessionEquivalenceLibrary, CLIFFORD_T_BASIS),
        ]
    )
    return synthesis_pm.run(lowered)


def generate_mqt_qasm(case: dict, epsilon: float) -> dict:
    name = case["name"]
    size = case["size"]

    print(f"\n=== Generating {name}, size={size} ===")

    # MQT Bench supplies the algorithm-level benchmark. We intentionally do
    # not use MQT Bench's NATIVEGATES Clifford+T path because that path caused
    # the BasisTranslator/U-gate compatibility failure in this environment.
    alg = get_benchmark(
        benchmark=name,
        level=BenchmarkLevel.ALG,
        circuit_size=size,
    )

    # TopoLS compiles the unitary program, not benchmark readout measurements.
    qc = alg.remove_final_measurements(inplace=False)

    # Avoid the preset Clifford+T transpilation path. First lower to the
    # continuous RZ/SX/X/CX basis, then explicitly run Qiskit's
    # UnitarySynthesis pass with method="gridsynth" on the RZ gates.
    qc = synthesize_with_gridsynth(qc, epsilon)

    gate_counts = {str(k): int(v) for k, v in qc.count_ops().items()}
    unexpected = sorted(set(gate_counts) - TOPOLS_COMPATIBLE_GATES)
    if unexpected:
        raise RuntimeError(
            f"{name}: Clifford+T output contains gates outside the conservative "
            f"TopoLS compatibility set: {unexpected}.\n"
            f"Gate counts: {gate_counts}\n"
            "Stopping instead of silently changing the resource accounting."
        )

    # Barriers are compiler directives rather than logical gates, so the gate
    # cutoff excludes them. We still record the full operation count as well.
    operation_count = int(sum(gate_counts.values()))
    gate_count = int(
        sum(count for gate, count in gate_counts.items() if gate != "barrier")
    )
    t_count = int(gate_counts.get("t", 0) + gate_counts.get("tdg", 0))

    stem = f"mqt_{name}_{size}"
    qasm_path = BENCHMARK_DIR / f"{stem}.qasm"
    qasm_path.write_text(qasm2.dumps(qc), encoding="utf-8")

    # Validate the exact serialized file through the same PyZX loader used by
    # TopoLS's prog.py before starting a potentially long compilation.
    try:
        zx.Circuit.load(str(qasm_path))
    except Exception as exc:
        raise RuntimeError(
            f"{name}: generated QASM was not accepted by PyZX/TopoLS: {qasm_path}"
        ) from exc

    print(f"Saved {qasm_path}")
    print(
        f"Qubits: {qc.num_qubits}; depth: {qc.depth()}; "
        f"gates: {gate_count}; T/Tdg: {t_count}; gate counts: {gate_counts}"
    )

    return {
        "stem": stem,
        "display_name": f"{name}-{size}",
        "mqt_name": name,
        "requested_size": size,
        "num_qubits": int(qc.num_qubits),
        "depth": int(qc.depth()),
        "gate_count": gate_count,
        "operation_count": operation_count,
        "gate_counts": gate_counts,
        "t_count": t_count,
        "qasm_path": str(qasm_path.relative_to(DOCS_DIR)),
        "synthesis": {
            "method": "Ross-Selinger / gridsynth",
            "epsilon": epsilon,
            "qiskit_seed_transpiler": QISKIT_SEED,
            "basis_gates": CLIFFORD_T_BASIS,
        },
    }


def print_generation_summary(generated_circuits: list[dict], max_gates: int) -> None:
    print("\n" + "=" * 88)
    print("GENERATED CIRCUIT SUMMARY")
    print("=" * 88)

    headers = ("Benchmark", "Qubits", "Gates", "Depth", "T/Tdg", "TopoLS")
    rows: list[tuple[str, str, str, str, str, str]] = []

    for circuit in generated_circuits:
        status = "RUN" if circuit["gate_count"] <= max_gates else f"SKIP > {max_gates}"
        rows.append(
            (
                circuit["display_name"],
                str(circuit["num_qubits"]),
                str(circuit["gate_count"]),
                str(circuit["depth"]),
                str(circuit["t_count"]),
                status,
            )
        )

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]

    def fmt(row: tuple[str, ...]) -> str:
        return "  ".join(value.ljust(widths[i]) for i, value in enumerate(row))

    print(fmt(headers))
    print(fmt(tuple("-" * width for width in widths)))
    for row in rows:
        print(fmt(row))

    print("=" * 88)


def parse_topols_stdout(stdout: str) -> dict:
    metrics: dict[str, float] = {}

    for key, pattern in METRIC_PATTERNS.items():
        match = pattern.search(stdout)
        if not match:
            raise RuntimeError(
                f"Could not parse TopoLS metric '{key}' from output.\n{stdout}"
            )
        metrics[key] = float(match.group(1))

    dim_match = DIM_PATTERN.search(stdout)
    if dim_match:
        metrics["x_length"] = float(dim_match.group(1))
        metrics["y_length"] = float(dim_match.group(2))
        metrics["z_length"] = float(dim_match.group(3))

    return metrics


def run_topols(case: dict, generated: dict, method: dict) -> dict:
    stem = generated["stem"]

    command = [
        sys.executable,
        "prog.py",
        "-f", stem,
        "-b", str(BLOCK_SIZE_MAX),
        "-zx", str(ZX_OPT),
        "-dir", str(method["dir_opt"]),
        "-l", str(case["logical_per_row"]),
        "-r", str(SEED_INIT),
        "-s", str(NUM_SEEDS),
        "-t", str(MCTS_TIME_BOUND_S),
        "-i", str(MCTS_ITERATIONS),
        "-csv", f"mqt_{method['name']}",
        "-sp", str(SPREAD),
        "-b0", str(case["b0"]),
    ]

    print(f"\n--- {generated['display_name']} | {method['label']} ---")
    print(" ".join(command))

    start = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=DOCS_DIR,
        text=True,
        capture_output=True,
    )
    wall_time_s = time.perf_counter() - start

    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr, file=sys.stderr)
        raise RuntimeError(
            f"TopoLS failed for {stem} / {method['name']} "
            f"with exit code {completed.returncode}."
        )

    # Preserve stdout/stderr for debugging and reproducibility.
    log_base = RAW_DIR / f"{stem}__{method['name']}"
    log_base.with_suffix(".stdout.txt").write_text(
        completed.stdout, encoding="utf-8"
    )
    log_base.with_suffix(".stderr.txt").write_text(
        completed.stderr, encoding="utf-8"
    )

    metrics = parse_topols_stdout(completed.stdout)
    metrics["wall_time_s"] = wall_time_s

    # prog.py writes result/topols/<stem>.pkl. Preserve a method-specific copy
    # before the next method overwrites it.
    pkl_source = DOCS_DIR / "result" / "topols" / f"{stem}.pkl"
    copied_pkl = None
    if pkl_source.exists():
        pkl_dest = RAW_DIR / f"{stem}__{method['name']}.pkl"
        shutil.copy2(pkl_source, pkl_dest)
        copied_pkl = str(pkl_dest.relative_to(DOCS_DIR))

    print(
        f"space={metrics['space']}, time={metrics['time']}, "
        f"volume={metrics['volume']}, "
        f"compile={metrics['compilation_time_s']:.3f}s, "
        f"wall={metrics['wall_time_s']:.3f}s"
    )

    return {
        "method": method["name"],
        "label": method["label"],
        "dir_opt": method["dir_opt"],
        "metrics": metrics,
        "topols_pickle": copied_pkl,
        "command": command,
    }


def write_payload(results_file: Path, payload: dict) -> None:
    results_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    results_file = args.results_file.resolve()
    ensure_dirs(results_file)
    check_gridsynth_available()

    payload = {
        "schema_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "MQT Bench algorithm circuits -> RZ/SX/X/CX lowering -> explicit "
            "Ross-Selinger RZ synthesis -> Clifford+T "
            "synthesis -> TopoLS Part-Opt vs Full-Opt."
        ),
        "generation_config": {
            "synthesis_method": "Ross-Selinger / gridsynth",
            "epsilon": args.epsilon,
            "max_gates": args.max_gates,
            "force_oversized": bool(args.force_oversized),
            "generate_only": bool(args.generate_only),
        },
        "shared_topols_config": {
            "block_size_max": BLOCK_SIZE_MAX,
            "zx_opt": ZX_OPT,
            "num_seeds": NUM_SEEDS,
            "mcts_time_bound_s": MCTS_TIME_BOUND_S,
            "mcts_iterations": MCTS_ITERATIONS,
            "spread": SPREAD,
            "seed_init": SEED_INIT,
        },
        # Every generated circuit is recorded here, including circuits that are
        # later skipped due to the gate-count cutoff.
        "generated_circuits": [],
        # Only circuits actually sent to TopoLS are placed here. This preserves
        # compatibility with plot_topols_results.py, which expects completed runs.
        "benchmarks": [],
        "skipped": [],
    }

    # ------------------------------------------------------------------
    # Phase 1: Generate ALL QASM files before starting TopoLS.
    # ------------------------------------------------------------------
    generated_by_case: list[tuple[dict, dict]] = []
    for case in CASES:
        generated = generate_mqt_qasm(case, args.epsilon)
        generated_by_case.append((case, generated))
        payload["generated_circuits"].append(generated)

    print_generation_summary(
        [generated for _, generated in generated_by_case],
        args.max_gates,
    )

    # Save the generation-stage data immediately.
    write_payload(results_file, payload)
    print(f"\nSaved generation metadata to: {results_file}")

    if args.generate_only:
        print("\n--generate-only specified; no TopoLS compilations were started.")
        return

    # ------------------------------------------------------------------
    # Phase 2: Run only circuits that pass the size guard (unless forced).
    # ------------------------------------------------------------------
    for case, generated in generated_by_case:
        oversized = generated["gate_count"] > args.max_gates
        if oversized and not args.force_oversized:
            reason = (
                f"gate_count={generated['gate_count']} exceeds "
                f"max_gates={args.max_gates}"
            )
            print(f"\nSkipping {generated['display_name']}: {reason}")
            payload["skipped"].append(
                {
                    "display_name": generated["display_name"],
                    "stem": generated["stem"],
                    "reason": reason,
                }
            )
            write_payload(results_file, payload)
            continue

        entry = {
            **generated,
            "logical_per_row": case["logical_per_row"],
            "b0": case["b0"],
            "runs": [],
        }

        for method in METHODS:
            entry["runs"].append(run_topols(case, generated, method))

            # Save after every individual method, so a later failure does not
            # discard an already-completed Part-Opt or Full-Opt result.
            existing_index = next(
                (
                    i
                    for i, benchmark in enumerate(payload["benchmarks"])
                    if benchmark["stem"] == entry["stem"]
                ),
                None,
            )
            if existing_index is None:
                payload["benchmarks"].append(entry)
            else:
                payload["benchmarks"][existing_index] = entry
            write_payload(results_file, payload)

    print(f"\nSaved JSON results to: {results_file}")
    if payload["benchmarks"]:
        print("Now run: uv run python docs/plot_topols_results.py")
    else:
        print(
            "No circuits were compiled by TopoLS. Inspect the generation summary "
            "and either change --epsilon/--max-gates or use --force-oversized."
        )


if __name__ == "__main__":
    main()
