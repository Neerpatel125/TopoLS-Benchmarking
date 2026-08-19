#!/usr/bin/env python3
"""Create grouped comparison plots from TopoLS and myTopoLS JSON files.

Suggested layout in the private benchmarking repository:

    TopoLS-Benchmarks/
      results/
        topols_repo_results.json
        mytopols_repo_results.json
      plot_topols_vs_mytopols.py

Example:
    uv run python plot_topols_vs_mytopols.py \
        --topols-results ~/Desktop/TopoLS/docs/result/repo_experiments/topols_repo_results.json \
        --mytopols-results ~/Desktop/myTopoLS/result/benchmarking/mytopols_repo_results.json

By default the script compares TopoLS Part-Opt, TopoLS Full-Opt, and myTopoLS
Part A on the benchmarks present in both files, producing space-time-volume and
end-to-end-wall-time figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    "volume": ("Space-time volume", "spacetime_volume_comparison"),
    "time": ("Time", "time_comparison"),
    "space": ("Space", "space_comparison"),
    "wall_time_s": ("End-to-end wall time (s)", "wall_time_comparison"),
    "compilation_time_s": (
        "Internal compilation time (s)",
        "compilation_time_comparison",
    ),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare TopoLS and myTopoLS benchmark JSON results.")
    p.add_argument("--topols-results", type=Path, required=True)
    p.add_argument("--mytopols-results", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("comparison_plots"))
    p.add_argument(
        "--topols-methods",
        nargs="+",
        default=["part_opt", "full_opt"],
        help="TopoLS method keys to include (default: part_opt full_opt).",
    )
    p.add_argument(
        "--mytopols-method",
        default="mytopols_part_a",
        help="myTopoLS method key (default: mytopols_part_a).",
    )
    p.add_argument(
        "--metrics",
        nargs="+",
        choices=list(METRICS),
        default=["volume", "wall_time_s"],
        help="Metrics to plot (default: volume wall_time_s).",
    )
    p.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        help="Optional benchmark stems/order, e.g. bv_16 dj_16 ghz_16.",
    )
    p.add_argument("--log-y", action="store_true", help="Use logarithmic y-axis.")
    p.add_argument("--show", action="store_true")
    return p.parse_args()


def load(path: Path) -> dict:
    path = path.expanduser().resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def entries_by_stem(payload: dict) -> dict[str, dict]:
    return {b["stem"]: b for b in payload.get("benchmarks", [])}


def run_by_method(entry: dict, method: str) -> dict | None:
    for run in entry.get("runs", []):
        if run.get("method") == method and run.get("status", "ok") == "ok":
            return run
    return None


def common_benchmarks(topols: dict, mytopols: dict, requested: list[str] | None) -> list[str]:
    t = entries_by_stem(topols)
    m = entries_by_stem(mytopols)
    if requested:
        missing = [s for s in requested if s not in t or s not in m]
        if missing:
            raise RuntimeError(f"Requested benchmarks missing from one or both JSON files: {missing}")
        return requested

    # Preserve TopoLS JSON order, but only retain circuits present in myTopoLS too.
    return [b["stem"] for b in topols.get("benchmarks", []) if b["stem"] in m]


def validate_qasm_identity(topols_entry: dict, mytopols_entry: dict) -> None:
    """Use hashes when both JSON schemas provide them; otherwise names are the join key."""
    th = topols_entry.get("qasm_sha256")
    mh = mytopols_entry.get("qasm_sha256")
    if th and mh and th != mh:
        raise RuntimeError(
            f"QASM mismatch for {topols_entry['stem']}: TopoLS hash {th} != myTopoLS hash {mh}"
        )


def collect_series(
    topols: dict,
    mytopols: dict,
    stems: list[str],
    topols_methods: list[str],
    mytopols_method: str,
    metric: str,
) -> tuple[list[str], list[tuple[str, str, list[float]]]]:
    tmap = entries_by_stem(topols)
    mmap = entries_by_stem(mytopols)

    labels = [tmap[s].get("display_name", s) for s in stems]
    series: list[tuple[str, str, list[float]]] = []

    for method in topols_methods:
        values: list[float] = []
        label = method
        for stem in stems:
            validate_qasm_identity(tmap[stem], mmap[stem])
            run = run_by_method(tmap[stem], method)
            if run is None:
                raise RuntimeError(f"Missing TopoLS method={method} for benchmark={stem}")
            label = run.get("label", method)
            values.append(float(run["metrics"][metric]))
        series.append((f"topols:{method}", label, values))

    my_values: list[float] = []
    my_label = mytopols_method
    for stem in stems:
        run = run_by_method(mmap[stem], mytopols_method)
        if run is None:
            raise RuntimeError(f"Missing myTopoLS method={mytopols_method} for benchmark={stem}")
        my_label = run.get("label", mytopols_method)
        my_values.append(float(run["metrics"][metric]))
    series.append((f"mytopols:{mytopols_method}", my_label, my_values))

    return labels, series


def make_plot(
    metric: str,
    labels: list[str],
    series: list[tuple[str, str, list[float]]],
    output_dir: Path,
    log_y: bool,
    show: bool,
) -> None:
    ylabel, basename = METRICS[metric]
    x = np.arange(len(labels), dtype=float)
    width = 0.78 / len(series)

    fig, ax = plt.subplots(figsize=(max(8.5, 1.45 * len(labels)), 5.4))
    for i, (_key, label, values) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * width
        ax.bar(x + offset, values, width=width, label=label)

    ax.set_xlabel("Benchmark")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    if log_y:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    if metric == "compilation_time_s":
        ax.set_title("Internal compiler timers (timed regions differ between implementations)")
    elif metric == "wall_time_s":
        ax.set_title("End-to-end compiler runtime")
    elif metric == "volume":
        ax.set_title("Lattice-surgery space-time volume")

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_log" if log_y else ""
    png = output_dir / f"{basename}{suffix}.png"
    pdf = output_dir / f"{basename}{suffix}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Saved {png}")
    print(f"Saved {pdf}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    args = parse_args()
    topols = load(args.topols_results)
    mytopols = load(args.mytopols_results)
    stems = common_benchmarks(topols, mytopols, args.benchmarks)
    if not stems:
        raise RuntimeError("No common completed benchmarks found in the two JSON files.")

    print("Comparing benchmarks:", ", ".join(stems))
    for metric in args.metrics:
        labels, series = collect_series(
            topols,
            mytopols,
            stems,
            args.topols_methods,
            args.mytopols_method,
            metric,
        )
        make_plot(metric, labels, series, args.output_dir.resolve(), args.log_y, args.show)


if __name__ == "__main__":
    main()
