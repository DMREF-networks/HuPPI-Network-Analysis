#!/usr/bin/env python3
"""Recompute all ORC-dependent manuscript data from existing graph files."""

from __future__ import annotations

import os

# Each process handles one graph. Prevent numerical libraries from creating a
# second layer of threads inside every worker.
for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import pickle
import re
import time

import networkx as nx
import numpy as np

from utils.network.measures import Network_Measures


ROOT = Path(__file__).resolve().parent
FILE_BASED_FIGURES = {
    "6": ROOT / "fig06_orc_distributions",
    "7": ROOT / "fig07_mean_orc_vs_disorder",
    "8": ROOT / "fig08_mean_orc_vs_size",
}
GRAPH_TYPES = ("delaunay_centroidal", "delaunay", "gabriel", "voronoi")


def _atomic_save_npy(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, value)
    os.replace(temporary, path)


def _compute_curvature_file(task: tuple[str, str]) -> str:
    edge_path = Path(task[0])
    output_path = Path(task[1])
    edges = np.load(edge_path)
    curvature = Network_Measures().ollivier_ricci_curvature(edges, alpha=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_save_npy(output_path, curvature)
    return str(output_path)


def _run_tasks(tasks, worker, workers: int, label: str):
    tasks = list(tasks)
    total = len(tasks)
    print(f"{label}: {total} graphs with {workers} workers", flush=True)
    started = time.monotonic()
    progress_interval = max(1, total // 20)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if completed % progress_interval == 0 or completed == total:
                elapsed = time.monotonic() - started
                eta = elapsed / completed * (total - completed)
                print(
                    f"  {completed}/{total} complete; "
                    f"elapsed {elapsed:.1f}s; ETA {eta:.1f}s",
                    flush=True,
                )
    return results


def recompute_file_based_figure(number: str, workers: int) -> None:
    figure_dir = FILE_BASED_FIGURES[number]
    graph_dir = figure_dir / "data" / "graphs"
    curvature_dir = figure_dir / "data" / "curvature"
    edge_paths = sorted(graph_dir.glob("*_edges.npy"))
    if not edge_paths:
        raise FileNotFoundError(f"no graph edge files found in {graph_dir}")

    tasks = []
    for edge_path in edge_paths:
        base = edge_path.name.removesuffix("_edges.npy")
        output_path = curvature_dir / f"{base}_ollivier.npy"
        tasks.append((str(edge_path), str(output_path)))
    _run_tasks(tasks, _compute_curvature_file, workers, f"Figure {number}")


def _compute_embedded_curvature(task):
    network_class, graph_type, ensemble_index, edges = task
    curvature = Network_Measures().ollivier_ricci_curvature(edges, alpha=0)
    return network_class, graph_type, ensemble_index, curvature


def recompute_figure_9(workers: int) -> None:
    data_path = (
        ROOT
        / "fig09_orc_ter_correlation"
        / "data"
        / "plot7_data"
        / "plot7_data.pkl"
    )
    with data_path.open("rb") as stream:
        data = pickle.load(stream)

    tasks = []
    for network_class, graph_data in data.items():
        for graph_type, records in graph_data.items():
            for ensemble_index, record in enumerate(records):
                tasks.append(
                    (network_class, graph_type, ensemble_index, record["edges"])
                )

    results = _run_tasks(tasks, _compute_embedded_curvature, workers, "Figure 9")
    for network_class, graph_type, ensemble_index, curvature in results:
        data[network_class][graph_type][ensemble_index]["curvature"] = curvature

    temporary = data_path.with_suffix(".tmp.pkl")
    with temporary.open("wb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, data_path)


def _identify_graph_type(filename: str) -> str:
    for graph_type in GRAPH_TYPES:
        if filename.endswith(f"_{graph_type}_edges.npy"):
            return graph_type
    raise ValueError(f"cannot identify graph type from {filename}")


def _compute_targeted_removal(task):
    network_class, graph_type, ensemble_index, edge_path_string = task
    edge_path = Path(edge_path_string)
    node_path = edge_path.with_name(
        edge_path.name.removesuffix("_edges.npy") + "_nodes.npy"
    )
    edges = np.load(edge_path)
    nodes = np.load(node_path)
    curvature = Network_Measures().ollivier_ricci_curvature(edges, alpha=0)

    graph = nx.Graph()
    graph.add_nodes_from(range(len(nodes)))
    graph.add_edges_from(
        (int(source), int(target)) for source, target in edges[:, :2]
    )
    removal_order = [
        (int(source), int(target))
        for source, target, _ in curvature[np.argsort(curvature[:, 2])]
    ]

    phi_values = np.linspace(0.0, 1.0, 21)
    lcc_fractions = []
    removed = 0
    for phi in phi_values:
        target = int(np.floor(phi * len(removal_order)))
        while removed < target:
            graph.remove_edge(*removal_order[removed])
            removed += 1
        if graph.number_of_edges() == 0:
            lcc_fractions.append(0.0)
        else:
            largest_component = max(nx.connected_components(graph), key=len)
            lcc_fractions.append(len(largest_component) / len(nodes))

    return (
        network_class,
        graph_type,
        ensemble_index,
        (phi_values, np.asarray(lcc_fractions)),
    )


def recompute_figure_10(workers: int) -> None:
    figure_dir = ROOT / "fig10_robustness"
    data_path = figure_dir / "robustness_data.npy"
    results = np.load(data_path, allow_pickle=True).item()
    edge_paths = sorted((figure_dir / "data" / "raw" / "graphs").glob("*_edges.npy"))
    if not edge_paths:
        raise FileNotFoundError("no Figure 10 raw graph files found")

    tasks = []
    for edge_path in edge_paths:
        match = re.search(r"_ens(\d+)_", edge_path.name)
        if match is None:
            raise ValueError(f"cannot identify ensemble index from {edge_path.name}")
        ensemble_index = int(match.group(1))
        network_class = "classI" if edge_path.name.startswith("classI_") else "random"
        graph_type = _identify_graph_type(edge_path.name)
        tasks.append(
            (network_class, graph_type, ensemble_index, str(edge_path))
        )

    updated = _run_tasks(tasks, _compute_targeted_removal, workers, "Figure 10")
    for network_class, graph_type, ensemble_index, removal_curve in updated:
        results["lowest"][graph_type][network_class][ensemble_index] = removal_curve
    _atomic_save_npy(data_path, results)


def _compute_rsa_curvature(task):
    graph_type, edge_path_string, output_path_string = task
    edges = np.load(edge_path_string)
    curvature = Network_Measures().ollivier_ricci_curvature(edges, alpha=0)
    _atomic_save_npy(Path(output_path_string), curvature)
    return graph_type, float(np.mean(curvature[:, 2]))


def recompute_rsa(workers: int) -> None:
    rsa_dir = ROOT / "data" / "rsa"
    graph_dir = rsa_dir / "graphs"
    curvature_dir = rsa_dir / "curvature"
    curvature_dir.mkdir(parents=True, exist_ok=True)
    edge_paths = sorted(graph_dir.glob("*_edges.npy"))
    if not edge_paths:
        raise FileNotFoundError(f"no RSA graph files found in {graph_dir}")

    tasks = []
    for edge_path in edge_paths:
        graph_type = _identify_graph_type(edge_path.name)
        output_path = curvature_dir / edge_path.name.replace(
            "_edges.npy", "_ollivier.npy"
        )
        tasks.append((graph_type, str(edge_path), str(output_path)))
    values = _run_tasks(tasks, _compute_rsa_curvature, workers, "RSA overlay")

    by_graph_type = {graph_type: [] for graph_type in GRAPH_TYPES}
    for graph_type, mean_curvature in values:
        by_graph_type[graph_type].append(mean_curvature)

    summary_path = rsa_dir / "rsa_network_properties.json"
    with summary_path.open() as stream:
        summary = json.load(stream)
    phi_key = next(key for key in summary if key.startswith("phi_"))
    for graph_type, graph_values in by_graph_type.items():
        summary[phi_key][graph_type]["orc_mean"] = float(np.mean(graph_values))
        summary[phi_key][graph_type]["orc_std"] = float(np.std(graph_values))
        summary[phi_key][graph_type]["n_success"] = len(graph_values)

    temporary = summary_path.with_suffix(".tmp.json")
    with temporary.open("w") as stream:
        json.dump(summary, stream, indent=2)
    os.replace(temporary, summary_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=("6", "7", "8", "9", "10", "rsa"),
        default=("6", "7", "8", "9", "10", "rsa"),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, os.cpu_count() or 1),
        help="Number of graph-level worker processes (default: up to 64).",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    for target in args.targets:
        if target in FILE_BASED_FIGURES:
            recompute_file_based_figure(target, args.workers)
        elif target == "9":
            recompute_figure_9(args.workers)
        elif target == "10":
            recompute_figure_10(args.workers)
        elif target == "rsa":
            recompute_rsa(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
