#!/usr/bin/env python3
"""Generate MQT Bench circuits, run two TopoLS direction-optimization modes,
and save all metrics to one JSON file.

Place this file in TopoLS/docs/ and run it from the TopoLS repository with:
    uv run python docs/run_mqt_topols.py
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from mqt.bench import BenchmarkLevel, get_benchmark
from mqt.bench.targets import get_target_for_gateset
from qiskit import qasm2


DOCS_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = DOCS_DIR / "benchmark"
RESULT_DIR = DOCS_DIR / "result" / "mqt_experiments"
RAW_DIR = RESULT_DIR / "raw_topols"
JSON_PATH = RESULT_DIR / "mqt_topols_results.json"

# Keeping all of these at nominal size 6 makes the first comparison relatively
# small and gives a consistent starting architecture. Adjust after the pipeline
# is working.
CASES = [
    {"name": "qft", "size": 6, "logical_per_row": 2, "b0": 1},
    {"name": "qpeexact", "size": 6, "logical_per_row": 2, "b0": 0},
    {"name": "grover", "size": 6, "logical_per_row": 2, "b0": 0},
    {"name": "draper_qft_adder", "size": 6, "logical_per_row": 2, "b0": 0},
]

# TopoLS does not name these "fast" and "slow". This is the cleanest public
# driver ablation: direction optimization off vs. on.
METHODS = [
    {"name": "direction_off", "label": "Direction opt OFF", "dir_opt": 0},
    {"name": "direction_on", "label": "Direction opt ON", "dir_opt": 1},
]

# Shared TopoLS settings, matching the scale of the repository's experiments.
BLOCK_SIZE_MAX = 20
ZX_OPT = 1
NUM_SEEDS = 2
MCTS_TIME_BOUND_S = 2
MCTS_ITERATIONS = 1000
SPREAD = 0
SEED_INIT = 0

# Do not silently rewrite unexpected gates because doing so can change T-count
# accounting. MQT Bench's Clifford+T target should normally reduce to a small
# generator set. If this assertion fails, inspect the printed gate counts first.
TOPOLS_COMPATIBLE_GATES = {"h", "s", "t", "cx", "barrier"}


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


def ensure_dirs() -> None:
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)


def generate_mqt_qasm(case: dict) -> dict:
    name = case["name"]
    size = case["size"]

    print(f"\n=== Generating {name}, size={size} ===")

    alg = get_benchmark(
        benchmark=name,
        level=BenchmarkLevel.ALG,
        circuit_size=size,
    )

    target = get_target_for_gateset("clifford+t", alg.num_qubits)
    qc = get_benchmark(
        benchmark=alg,
        level=BenchmarkLevel.NATIVEGATES,
        target=target,
        opt_level=2,
    )

    qc = qc.remove_final_measurements(inplace=False)

    gate_counts = {str(k): int(v) for k, v in qc.count_ops().items()}
    unexpected = sorted(set(gate_counts) - TOPOLS_COMPATIBLE_GATES)
    if unexpected:
        raise RuntimeError(
            f"{name}: Clifford+T output contains gates not in the conservative "
            f"TopoLS compatibility set: {unexpected}.\n"
            f"Gate counts: {gate_counts}\n"
            "Do not silently decompose them yet; inspect the generated basis so "
            "the T-count/resource accounting remains intentional."
        )

    stem = f"mqt_{name}_{size}"
    qasm_path = BENCHMARK_DIR / f"{stem}.qasm"
    qasm_path.write_text(qasm2.dumps(qc), encoding="utf-8")

    print(f"Saved {qasm_path}")
    print(f"Qubits: {qc.num_qubits}; depth: {qc.depth()}; gates: {gate_counts}")

    return {
        "stem": stem,
        "display_name": f"{name}-{size}",
        "mqt_name": name,
        "requested_size": size,
        "num_qubits": int(qc.num_qubits),
        "depth": int(qc.depth()),
        "gate_counts": gate_counts,
        "t_count": int(gate_counts.get("t", 0)),
        "qasm_path": str(qasm_path.relative_to(DOCS_DIR)),
    }


def parse_topols_stdout(stdout: str) -> dict:
    metrics: dict[str, float] = {}

    for key, pattern in METRIC_PATTERNS.items():
        match = pattern.search(stdout)
        if not match:
            raise RuntimeError(f"Could not parse TopoLS metric '{key}' from output.\n{stdout}")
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

    # Preserve stdout/stderr for later debugging/reproducibility.
    log_base = RAW_DIR / f"{stem}__{method['name']}"
    log_base.with_suffix(".stdout.txt").write_text(completed.stdout, encoding="utf-8")
    log_base.with_suffix(".stderr.txt").write_text(completed.stderr, encoding="utf-8")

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


def main() -> None:
    ensure_dirs()

    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "MQT Bench -> Clifford+T -> TopoLS comparison of direction "
            "optimization OFF vs ON."
        ),
        "shared_topols_config": {
            "block_size_max": BLOCK_SIZE_MAX,
            "zx_opt": ZX_OPT,
            "num_seeds": NUM_SEEDS,
            "mcts_time_bound_s": MCTS_TIME_BOUND_S,
            "mcts_iterations": MCTS_ITERATIONS,
            "spread": SPREAD,
            "seed_init": SEED_INIT,
        },
        "benchmarks": [],
    }

    for case in CASES:
        generated = generate_mqt_qasm(case)
        entry = {
            **generated,
            "logical_per_row": case["logical_per_row"],
            "b0": case["b0"],
            "runs": [],
        }

        for method in METHODS:
            entry["runs"].append(run_topols(case, generated, method))

        payload["benchmarks"].append(entry)

        # Save after every benchmark so completed work survives a later failure.
        JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nSaved JSON results to: {JSON_PATH}")
    print("Now run: uv run python docs/plot_topols_results.py")


if __name__ == "__main__":
    main()
