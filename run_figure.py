#!/usr/bin/env python3
"""Run data-generation or plotting scripts for the current manuscript figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent

FIGURES = {
    "1": {
        "directory": "fig01_network_examples",
        "description": "Network and point-pattern examples",
        "generate": None,
        "plot": None,
        "output": "network_visualizations_rows.png",
    },
    "2": {
        "directory": "fig02_ter_vs_disorder",
        "description": "Normalized TER versus disorder strength",
        "generate": "generate_data.py",
        "plot": "plot.py",
        "output": "plots/TER_vs_alpha.png",
    },
    "3": {
        "directory": "fig03_ter_vs_size",
        "description": "Normalized TER versus network size",
        "generate": "generate_data.py",
        "plot": "plot.py",
        "output": "plots/TER_vs_size.png",
    },
    "4": {
        "directory": "fig04_mixing_vs_disorder",
        "description": "Random-walk mixing time versus disorder strength",
        "generate": "generate_data.py",
        "plot": "plot.py",
        "output": "plots/mixing_times_vs_alpha_log.png",
    },
    "5": {
        "directory": "fig05_network_hyperuniformity",
        "description": "Network hyperuniformity index versus disorder strength",
        "generate": "generate_data.py",
        "plot": "plot.py",
        "output": "plots/network_hyperuniformity_H_vs_alpha.pdf",
    },
    "6": {
        "directory": "fig06_orc_distributions",
        "description": "ORC distributions",
        "generate": "generate_data.py",
        "plot": "plot.py",
        "output": "plots/ORC_distributions.png",
    },
    "7": {
        "directory": "fig07_mean_orc_vs_disorder",
        "description": "Mean ORC versus disorder strength",
        "generate": "generate_data.py",
        "plot": "plot.py",
        "output": "plots/mean_ORC_vs_alpha.png",
    },
    "8": {
        "directory": "fig08_mean_orc_vs_size",
        "description": "Mean ORC versus network size",
        "generate": "generate_data.py",
        "plot": "plot.py",
        "output": "plots/mean_ORC_vs_nodes.png",
    },
    "9": {
        "directory": "fig09_orc_ter_correlation",
        "description": "ORC versus TER edge contribution",
        "generate": "generate_data.py",
        "plot": "plot.py",
        "output": "plots/combined_correlation_plots.png",
    },
    "10": {
        "directory": "fig10_robustness",
        "description": "Robustness under edge removal",
        "generate": "generate_data.py",
        "plot": "plot.py",
        "output": "plots/robustness_combined_AB.png",
    },
}


def run_script(directory: Path, script_name: str) -> bool:
    script = directory / script_name
    if not script.is_file():
        print(f"Missing script: {script}", file=sys.stderr)
        return False
    print(f"Running {script.relative_to(ROOT)}", flush=True)
    result = subprocess.run([sys.executable, script.name], cwd=directory)
    return result.returncode == 0


def list_figures() -> None:
    for number, record in FIGURES.items():
        print(f"{number:>4}  {record['directory']:<36} {record['description']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", nargs="?", choices=FIGURES)
    parser.add_argument(
        "action",
        nargs="?",
        choices=("generate", "plot", "both"),
        default="both",
    )
    parser.add_argument(
        "--list", action="store_true", help="Show the current figure mapping and exit."
    )
    args = parser.parse_args()

    if args.list:
        list_figures()
        return 0
    if args.figure is None:
        parser.error("a figure number is required unless --list is used")

    record = FIGURES[args.figure]
    directory = ROOT / record["directory"]
    print(f"Figure {args.figure}: {record['description']}")

    if args.figure == "1":
        output = directory / record["output"]
        if not output.is_file():
            print(f"Missing static Figure 1 asset: {output}", file=sys.stderr)
            return 1
        print("Figure 1 static composite is present.")
        return 0

    actions = ("generate", "plot") if args.action == "both" else (args.action,)
    for action in actions:
        script_name = record[action]
        if script_name is None or not run_script(directory, script_name):
            return 1

    output = directory / record["output"]
    if args.action in ("plot", "both") and not output.is_file():
        print(f"Expected output was not created: {output}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
