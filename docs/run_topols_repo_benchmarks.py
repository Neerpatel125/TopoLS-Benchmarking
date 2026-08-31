#!/usr/bin/env python3
"""Benchmark TopoLS on the shared LS-Benchmarking QASM circuits.

Place this file in TopoLS/docs/ and run it from the TopoLS repository root:

    uv run python docs/run_topols_repo_benchmarks.py

By default, circuits above 25,000 gates are skipped. Change the cutoff with
``--max-gates``; use 0 to disable it. Other useful invocations:

Each benchmark/method subprocess has a two-hour wall-time limit by default.
Timed-out and failed runs are recorded and the runner continues with the next
run. ``--resume`` skips successful and RuntimeError runs. It also skips
timed-out runs unless ``--timeout-s`` changed, in which case those runs are
retried. Changing ``--max-gates`` only changes circuit eligibility.

    # Choose exact circuits
    uv run python docs/run_topols_repo_benchmarks.py \
        --benchmarks mqt_bv_150 ftcb_qft_4q

    # Run only one TopoLS method
    uv run python docs/run_topols_repo_benchmarks.py --methods part_opt
    uv run python docs/run_topols_repo_benchmarks.py --methods full_opt

Results are saved after every terminal method result, so an interrupted long
run keeps all results recorded so far. The JSON is written directly to the sibling
LS-Benchmarking-Results repository by default.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pyzx as zx


DOCS_DIR = Path(__file__).resolve().parent
DEFAULT_BENCHMARK_DIR = (
    DOCS_DIR.parent.parent / "LS-Benchmarking-Results" / "Benchmarks" / "QASM"
)
RESULT_DIR = DOCS_DIR / "result" / "repo_experiments"
RAW_DIR = RESULT_DIR / "raw_topols"
DEFAULT_JSON = (
    DOCS_DIR.parent.parent
    / "LS-Benchmarking-Results"
    / "results"
    / "topols_repo_results.json"
)

METHODS = {
    # In TopoLS/docs/exp.py, topology-aware partitioning with direction
    # optimization disabled is the Part-Opt-style configuration.
    "part_opt": {"label": "Part-Opt", "dir_opt": 0},
    # Full-Opt enables direction/placement optimization as well.
    "full_opt": {"label": "Full-Opt", "dir_opt": 1},
}

# Shared parameters used by the repository's exp.py.
BLOCK_SIZE_MAX = 20
ZX_OPT = 1
NUM_SEEDS = 2
MCTS_TIME_BOUND_S = 2
MCTS_ITERATIONS = 1000
SPREAD = 0
SEED_INIT = 0
BV_FULL_OPT_SEED_INIT = 1
DEFAULT_TIMEOUT_S = 7200.0

METRIC_PATTERNS = {
    "volume": re.compile(r"Space-time volume:\s*([0-9.eE+-]+)"),
    "time": re.compile(r"^Time:\s*([0-9.eE+-]+)", re.MULTILINE),
    "space": re.compile(r"^Space:\s*([0-9.eE+-]+)", re.MULTILINE),
    "compilation_time_s": re.compile(r"Compilation time:\s*([0-9.eE+-]+)"),
    "wall_time_s": re.compile(r"Benchmark wall time:\s*([0-9.eE+-]+)"),
}

DIM_PATTERN = re.compile(
    r"x_length:\s*([0-9.eE+-]+)\s+"
    r"y_length:\s*([0-9.eE+-]+)\s+"
    r"z_length:\s*([0-9.eE+-]+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TopoLS Part-Opt vs Full-Opt on the shared QASM circuits."
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        help="QASM stems to consider (default: every QASM in --benchmark-dir).",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help=f"Directory containing shared QASM files (default: {DEFAULT_BENCHMARK_DIR}).",
    )
    parser.add_argument(
        "--max-gates",
        type=int,
        default=25_000,
        help="Skip circuits above this gate count (default: 25000; 0 disables).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS.keys()),
        default=list(METHODS.keys()),
        help="TopoLS configurations to run (default: part_opt full_opt).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="Maximum wall time for each benchmark/method subprocess (default: 7200 seconds / 2 hours).",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=DEFAULT_JSON,
        help=f"JSON output path (default: {DEFAULT_JSON}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip successful and RuntimeError benchmark/method results. Timed-out "
            "results are skipped unless --timeout-s changed, in which case they are retried."
        ),
    )
    return parser.parse_args()


def ensure_dirs(benchmark_dir: Path, results_file: Path) -> None:
    if not benchmark_dir.is_dir():
        raise RuntimeError(
            f"Benchmark directory not found: {benchmark_dir}"
        )
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)


def qasm_metadata(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing benchmark: {path}")

    circuit = zx.Circuit.load(str(path))

    gates = getattr(circuit, "gates", [])
    gate_count = len(gates)
    gate_counts: dict[str, int] = {}
    for gate in gates:
        name = getattr(gate, "name", gate.__class__.__name__)
        name = str(name)
        gate_counts[name] = gate_counts.get(name, 0) + 1

    # PyZX gate naming can vary by version, so record a conservative T-like count.
    t_count = sum(
        count
        for name, count in gate_counts.items()
        if name.lower() in {"t", "tdg", "t*", "t†"}
    )

    depth = None
    depth_fn = getattr(circuit, "depth", None)
    if callable(depth_fn):
        try:
            depth = int(depth_fn())
        except Exception:
            depth = None

    return {
        "qasm_path": str(path.resolve()),
        "num_qubits": int(circuit.qubits),
        "gate_count": int(gate_count),
        "depth": depth,
        "gate_counts": gate_counts,
        "t_count": int(t_count),
    }


def benchmark_paths(benchmark_dir: Path, requested: list[str] | None) -> list[Path]:
    if requested:
        paths = [benchmark_dir / f"{stem}.qasm" for stem in requested]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing benchmark: {missing[0]}")
        return paths
    paths = sorted(benchmark_dir.glob("*.qasm"))
    if not paths:
        raise RuntimeError(f"No QASM files found in {benchmark_dir}")
    return paths


def case_config(stem: str) -> dict:
    lowered = stem.lower()
    return {
        "display_name": stem,
        "logical_per_row": 2 if "grover" in lowered else 4,
        "b0": 1 if "qft" in lowered else 0,
    }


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


def _timeout_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def run_topols(
    stem: str,
    qasm: Path,
    case: dict,
    method_name: str,
    timeout_s: float,
) -> dict:
    method = METHODS[method_name]

    # Match TopoLS's repository experiment setup: BV Full-Opt uses seed 1.
    # All other benchmark/method combinations use the default seed 0.
    seed_init = (
        BV_FULL_OPT_SEED_INIT
        if "bv" in stem.lower() and method_name == "full_opt"
        else SEED_INIT
    )

    command = [
        sys.executable,
        "prog.py",
        "-f", stem,
        "--qasm-path", str(qasm),
        "-b", str(BLOCK_SIZE_MAX),
        "-zx", str(ZX_OPT),
        "-dir", str(method["dir_opt"]),
        "-l", str(case["logical_per_row"]),
        "-r", str(seed_init),
        "-s", str(NUM_SEEDS),
        "-t", str(MCTS_TIME_BOUND_S),
        "-i", str(MCTS_ITERATIONS),
        "-csv", f"repo_{method_name}",
        "-sp", str(SPREAD),
        "-b0", str(case["b0"]),
    ]

    print(f"\n--- {case['display_name']} | {method['label']} ---")
    print(" ".join(command))

    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=DOCS_DIR,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        log_base = RAW_DIR / f"{stem}__{method_name}"
        log_base.with_suffix(".stdout.txt").write_text(
            _timeout_output(exc.stdout), encoding="utf-8"
        )
        log_base.with_suffix(".stderr.txt").write_text(
            _timeout_output(exc.stderr), encoding="utf-8"
        )
        raise TimeoutError(
            f"TopoLS timed out after {timeout_s:.0f}s for {stem} / {method_name}; "
            f"partial logs are under {log_base}."
        ) from exc
    process_wall_time_s = time.perf_counter() - start

    log_base = RAW_DIR / f"{stem}__{method_name}"
    log_base.with_suffix(".stdout.txt").write_text(completed.stdout, encoding="utf-8")
    log_base.with_suffix(".stderr.txt").write_text(completed.stderr, encoding="utf-8")

    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr, file=sys.stderr)
        raise RuntimeError(
            f"TopoLS failed for {stem} / {method_name} "
            f"with exit code {completed.returncode}."
        )

    metrics = parse_topols_stdout(completed.stdout)
    # `wall_time_s` is parsed from prog.py and stops before pickle/CSV serialization.
    # Keep full process elapsed time separately as a diagnostic.
    metrics["process_wall_time_s"] = process_wall_time_s

    # prog.py overwrites result/topols/<stem>.pkl on the next method, so keep
    # one method-specific copy for later inspection.
    pkl_source = DOCS_DIR / "result" / "topols" / f"{stem}.pkl"
    copied_pkl = None
    if pkl_source.exists():
        pkl_dest = RAW_DIR / f"{stem}__{method_name}.pkl"
        shutil.copy2(pkl_source, pkl_dest)
        copied_pkl = str(pkl_dest.relative_to(DOCS_DIR))

    print(
        f"space={metrics['space']}, time={metrics['time']}, "
        f"space-time={metrics['volume']}, "
        f"compile={metrics['compilation_time_s']:.3f}s, "
        f"fair-wall={metrics['wall_time_s']:.3f}s, process-wall={metrics['process_wall_time_s']:.3f}s"
    )

    return {
        "method": method_name,
        "label": method["label"],
        "status": "ok",
        "dir_opt": method["dir_opt"],
        "seed_init": seed_init,
        "metrics": metrics,
        "topols_pickle": copied_pkl,
        "command": command,
    }


def write_payload(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def new_payload(
    selected_benchmarks: list[str],
    selected_methods: list[str],
    benchmark_dir: Path,
    max_gates: int,
    timeout_s: float,
) -> dict:
    return {
        "schema_version": 3,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "TopoLS Part-Opt vs Full-Opt on the shared LS-Benchmarking circuits."
        ),
        "selected_benchmarks": selected_benchmarks,
        "selected_methods": selected_methods,
        "benchmark_source_dir": str(benchmark_dir),
        "shared_topols_config": {
            "max_gates": max_gates,
            "timeout_s_per_benchmark_method": timeout_s,
            "block_size_max": BLOCK_SIZE_MAX,
            "zx_opt": ZX_OPT,
            "num_seeds": NUM_SEEDS,
            "mcts_time_bound_s": MCTS_TIME_BOUND_S,
            "mcts_iterations": MCTS_ITERATIONS,
            "spread": SPREAD,
            "default_seed_init": SEED_INIT,
            "bv_full_opt_seed_init": BV_FULL_OPT_SEED_INIT,
            "runtime_definition": {
                "wall_time_s": (
                    "Fair compiler wall-clock time measured inside prog.py from QASM parsing through "
                    "creation of the final in-memory compiled geometry/resource metrics; excludes pickle/CSV serialization."
                ),
                "process_wall_time_s": (
                    "Full subprocess elapsed time, including Python startup and result serialization; "
                    "kept only as an end-to-end diagnostic."
                ),
                "compilation_time_s": (
                    "TopoLS operation() timer (MCTS/layout stage only); useful diagnostically but not the primary cross-compiler runtime metric."
                ),
            },
        },
        "benchmarks": [],
    }


def find_benchmark_entry(payload: dict, stem: str) -> dict | None:
    for entry in payload.get("benchmarks", []):
        if entry.get("stem") == stem:
            return entry
    return None


def completed_method(
    entry: dict, method_name: str, *, timeout_s_changed: bool = False
) -> bool:
    runs = [
        run for run in entry.get("runs", []) if run.get("method") == method_name
    ]
    if any(run.get("status") == "ok" for run in runs):
        return True
    if any(run.get("error_type") == "RuntimeError" for run in runs):
        return True
    return not timeout_s_changed and any(
        run.get("status") == "timeout"
        or run.get("error_type") == "TimeoutError"
        for run in runs
    )


def unsuccessful_run(
    stem: str,
    method_name: str,
    status: str,
    error: Exception,
    *,
    timeout_s: float | None = None,
) -> dict:
    method = METHODS[method_name]
    log_base = RAW_DIR / f"{stem}__{method_name}"
    run = {
        "method": method_name,
        "label": method["label"],
        "status": status,
        "error_type": type(error).__name__,
        "error": str(error),
        "artifacts": {
            "stdout_log": str(log_base.with_suffix(".stdout.txt").resolve()),
            "stderr_log": str(log_base.with_suffix(".stderr.txt").resolve()),
        },
    }
    if timeout_s is not None:
        run["timeout_s"] = timeout_s
    return run


def main() -> None:
    args = parse_args()
    benchmark_dir = args.benchmark_dir.expanduser().resolve()
    results_file = args.results_file.expanduser().resolve()
    selected_methods = args.methods

    if args.max_gates < 0:
        raise ValueError("--max-gates must be >= 0")
    if args.timeout_s <= 0:
        raise ValueError("--timeout-s must be positive")
    if not benchmark_dir.is_dir():
        raise FileNotFoundError(f"Benchmark directory not found: {benchmark_dir}")

    metadata: dict[str, dict] = {}
    cases: dict[str, dict] = {}
    paths = benchmark_paths(benchmark_dir, args.benchmarks)
    print("\nSource:    ", benchmark_dir)
    print("Max gates: ", args.max_gates or "disabled")
    print("\n" + "=" * 76)
    print("INPUT CIRCUIT SUMMARY")
    print("=" * 76)
    for qasm in paths:
        stem = qasm.stem
        meta = qasm_metadata(qasm)
        if args.max_gates and meta["gate_count"] > args.max_gates:
            print(
                f"SKIP {stem:<36} gates={meta['gate_count']:<7} "
                f"(limit {args.max_gates})"
            )
            continue
        metadata[stem] = meta
        cases[stem] = case_config(stem)
        depth_text = "?" if meta["depth"] is None else str(meta["depth"])
        print(
            f"RUN  {stem:<36} "
            f"qubits={meta['num_qubits']:<3} "
            f"gates={meta['gate_count']:<5} "
            f"depth={depth_text:<5}"
        )
    print("=" * 76)

    selected_benchmarks = list(metadata)
    if not selected_benchmarks:
        print("\nNo circuits are within the gate limit; nothing to run.")
        return

    ensure_dirs(benchmark_dir, results_file)
    timeout_s_changed = False
    if args.resume and results_file.exists():
        payload = json.loads(results_file.read_text(encoding="utf-8"))
        config = payload.setdefault("shared_topols_config", {})
        configured_timeout_s = config.get("timeout_s_per_benchmark_method")
        timeout_s_changed = configured_timeout_s != args.timeout_s
        payload["selected_benchmarks"] = list(
            dict.fromkeys(
                payload.get("selected_benchmarks", []) + selected_benchmarks
            )
        )
        payload["selected_methods"] = list(
            dict.fromkeys(payload.get("selected_methods", []) + selected_methods)
        )
        write_payload(results_file, payload)
        print(f"Resuming from {results_file}")
        if timeout_s_changed:
            configured_label = (
                "unknown" if configured_timeout_s is None else f"{configured_timeout_s:g}s"
            )
            print(
                "Timeout changed: "
                f"{configured_label} -> {args.timeout_s:g}s; "
                "timed-out results will be retried."
            )
    else:
        payload = new_payload(
            selected_benchmarks,
            selected_methods,
            benchmark_dir,
            args.max_gates,
            args.timeout_s,
        )

    print("\nBenchmarks:", ", ".join(selected_benchmarks))
    print("Methods:   ", ", ".join(METHODS[m]["label"] for m in selected_methods))
    print("Timeout:   ", f"{args.timeout_s:.0f}s per benchmark/method")

    for stem in selected_benchmarks:
        case = cases[stem]
        entry = find_benchmark_entry(payload, stem)

        if entry is None:
            entry = {
                "stem": stem,
                "display_name": case["display_name"],
                "logical_per_row": case["logical_per_row"],
                "b0": case["b0"],
                **metadata[stem],
                "runs": [],
            }
            payload["benchmarks"].append(entry)
            write_payload(results_file, payload)

        for method_name in selected_methods:
            if args.resume and completed_method(
                entry,
                method_name,
                timeout_s_changed=timeout_s_changed,
            ):
                print(
                    "\nSkipping successful/unchanged-timeout/RuntimeError result "
                    f"{case['display_name']} | "
                    f"{METHODS[method_name]['label']}"
                )
                continue

            try:
                run = run_topols(
                    stem,
                    benchmark_dir / f"{stem}.qasm",
                    case,
                    method_name,
                    args.timeout_s,
                )
            except TimeoutError as exc:
                print(f"TIMEOUT: {exc}")
                print("Continuing to the next benchmark/method.")
                run = unsuccessful_run(
                    stem,
                    method_name,
                    "timeout",
                    exc,
                    timeout_s=args.timeout_s,
                )
            except Exception as exc:
                print(
                    f"FAILED: {case['display_name']} | "
                    f"{METHODS[method_name]['label']}: {exc}",
                    file=sys.stderr,
                )
                print("Continuing to the next benchmark/method.")
                run = unsuccessful_run(stem, method_name, "failed", exc)

            # Keep at most one record for each benchmark/method combination.
            entry["runs"] = [
                previous
                for previous in entry.get("runs", [])
                if previous.get("method") != method_name
            ]
            entry["runs"].append(run)

            # Persist after every terminal method result.
            write_payload(results_file, payload)

    # Commit the new timeout only after the pass completes. If this process is
    # interrupted, the next resume still retries timeouts it did not reach.
    config = payload.setdefault("shared_topols_config", {})
    config["max_gates"] = args.max_gates
    config["timeout_s_per_benchmark_method"] = args.timeout_s
    write_payload(results_file, payload)
    print(f"\nSaved JSON results to: {results_file}")
    print("\nCreate plots with:")
    print(
        "uv run python docs/plot_topols_results.py "
        f"--results-file {results_file}"
    )


if __name__ == "__main__":
    main()
