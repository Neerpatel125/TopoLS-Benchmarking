#!/usr/bin/env python3
"""Create grouped bar plots from run_mqt_topols.py JSON output.

Place this file in TopoLS/docs/ and run:
    uv run python docs/plot_topols_results.py
or:
    uv run python docs/plot_topols_results.py --results-file path/to/results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DOCS_DIR = Path(__file__).resolve().parent
DEFAULT_JSON = DOCS_DIR / "result" / "mqt_experiments" / "mqt_topols_results.json"

PLOTS = [
    ("space", "Space", "space"),
    ("time", "Time", "time"),
    ("volume", "Space-time volume", "spacetime_volume"),
    ("compilation_time_s", "TopoLS compilation time (s)", "compilation_time"),
    ("wall_time_s", "End-to-end wall time (s)", "wall_time"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-file", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def make_grouped_bar(payload: dict, metric: str, ylabel: str, filename: str, output_dir: Path, show: bool) -> None:
    benchmarks = payload["benchmarks"]
    if not benchmarks:
        return

    labels = [b["display_name"] for b in benchmarks]

    successful_runs = [
        run
        for benchmark in benchmarks
        for run in benchmark.get("runs", [])
        if run.get("status", "ok") == "ok"
    ]
    if not successful_runs:
        return

    # Preserve the configured method order while omitting methods with no
    # completed result. Timeout and failure records intentionally have no metrics.
    configured_methods = payload.get("selected_methods") or list(
        dict.fromkeys(run["method"] for run in successful_runs)
    )
    successful_methods = {run["method"] for run in successful_runs}
    method_order = [method for method in configured_methods if method in successful_methods]
    method_labels = {run["method"]: run["label"] for run in successful_runs}

    x = np.arange(len(labels), dtype=float)
    n_methods = len(method_order)
    width = 0.78 / max(n_methods, 1)

    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(labels)), 5.2))

    for idx, method in enumerate(method_order):
        values = []
        for benchmark in benchmarks:
            matches = [
                run
                for run in benchmark.get("runs", [])
                if run.get("method") == method and run.get("status", "ok") == "ok"
            ]
            values.append(
                matches[0].get("metrics", {}).get(metric, np.nan)
                if len(matches) == 1
                else np.nan
            )

        offset = (idx - (n_methods - 1) / 2.0) * width
        ax.bar(x + offset, values, width=width, label=method_labels[method])

    ax.set_xlabel("Benchmark")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{filename}.png"
    pdf_path = output_dir / f"{filename}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    args = parse_args()
    results_file = args.results_file.resolve()
    payload = json.loads(results_file.read_text(encoding="utf-8"))

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = results_file.parent / "plots"
    output_dir = output_dir.resolve()

    for metric, ylabel, filename in PLOTS:
        make_grouped_bar(payload, metric, ylabel, filename, output_dir, args.show)


if __name__ == "__main__":
    main()
