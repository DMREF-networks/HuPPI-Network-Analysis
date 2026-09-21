#!/usr/bin/env python3
"""
generate_rsa_data.py — Generate RSA packings near saturation and compute network properties.

Method:
  - Single high target packing fraction (phi = 0.53, ~97% of the 2D saturation
    limit phi_sat ~ 0.547). Each accepted realization contains exactly
    N = LATTICE_SIZE^2 particles at the corresponding fixed radius. If a
    packing attempt stops early, the entire RSA history is retried.
  - 100 independent ensemble realizations.
  - Each realization: generate one RSA point pattern, then construct all four
    network types (Gabriel, Delaunay, Delaunay-centroidal, Voronoi) from the
    same points and compute TER and mean ORC for each. The graph files are then
    reprocessed by the Figure 4 workflow using its exact mixing-time method.
  - The reported uncertainty is the ensemble standard deviation across the
    100 realizations.
"""

import os
import sys
import json
import time
from collections import Counter
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))

from utils.network.generators import LatticeGenerator, GraphGenerator
from utils.network.measures import Network_Measures

# ── Configuration ────────────────────────────────────────────────────

LATTICE_SIZE = 15           # 15x15 = 225 target points (matches HuPPI/PoPPI)
DIMENSIONS = 2
ENSEMBLE_SIZE = 100         # realizations
PHI_TARGET = 0.53           # ~97% of 2D RSA saturation limit (phi_sat ~ 0.547)
MAX_ATTEMPTS_FACTOR = 500   # consecutive rejections allowed per packing attempt
MAX_REALIZATION_ATTEMPTS = 50  # bounded whole-history attempts per realization
BASE_SEED = 20260427

GRAPH_TYPES = ["gabriel", "delaunay", "delaunay_centroidal", "voronoi"]

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data", "rsa")

# Worker count — leave room for OS / other users
N_WORKERS = min(32, os.cpu_count() or 1)


# ── Helpers ──────────────────────────────────────────────────────────

def packing_fraction_to_radius(phi, N, L, d=2):
    """phi = N * v_particle / V_box; in 2D returns r = sqrt(phi * L^2 / (N * pi))."""
    V_box = L ** d
    if d == 2:
        return np.sqrt(phi * V_box / (N * np.pi))
    return (3 * phi * V_box / (4 * N * np.pi)) ** (1.0 / 3.0)


def realization_attempt_seeds(base_seed, max_attempts):
    """Return deterministic seeds while preserving the original first attempt."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    seeds = [int(base_seed)]
    if max_attempts > 1:
        children = np.random.SeedSequence(int(base_seed)).spawn(max_attempts - 1)
        seeds.extend(int(child.generate_state(1)[0]) for child in children)
    return seeds


def generate_exact_rsa_pattern(
    base_seed, max_realization_attempts=MAX_REALIZATION_ATTEMPTS
):
    """Generate a fixed-radius RSA pattern with exactly ``LATTICE_SIZE**2`` disks.

    Each unsuccessful attempt is discarded in full. The retry limit keeps the
    procedure bounded and makes an infeasible parameter choice fail loudly.
    """
    best_count = 0
    for attempt_number, attempt_seed in enumerate(
        realization_attempt_seeds(base_seed, max_realization_attempts), start=1
    ):
        np.random.seed(attempt_seed)
        lattice = LatticeGenerator(
            LATTICE_SIZE, dimensions=DIMENSIONS, C=1
        )
        target_count = lattice.num_points
        radius = packing_fraction_to_radius(
            PHI_TARGET, target_count, lattice.box_size[0], DIMENSIONS
        )
        points = lattice.generate_rsa(
            radius, max_attempts=MAX_ATTEMPTS_FACTOR * target_count
        )
        best_count = max(best_count, len(points))
        if points.shape == (target_count, DIMENSIONS):
            return lattice, points, attempt_number, attempt_seed, radius

    raise RuntimeError(
        "RSA generation did not place "
        f"{LATTICE_SIZE**2} disks after {max_realization_attempts} complete "
        f"attempts (best count: {best_count}; base seed: {base_seed})"
    )


def generate_network(points, box_size, graph_type):
    gg = GraphGenerator(points, box_size)
    dispatch = {
        "gabriel":             gg.periodic_gabriel_graph,
        "delaunay":            gg.periodic_delaunay_tessellation,
        "delaunay_centroidal": gg.periodic_delaunay_centroidal,
        "voronoi":             gg.periodic_voronoi_tessellation,
    }
    return dispatch[graph_type]()


RAW_POINTS_DIR = os.path.join(OUTPUT_DIR, "points")
RAW_GRAPHS_DIR = os.path.join(OUTPUT_DIR, "graphs")


def run_one_ensemble(args):
    """
    Generate one RSA realization, build all four networks, save per-realization
    point + node + edge .npy files, return per-gtype measures.

    Returns: dict {gtype: {ter, orc, n_nodes}} plus generation metadata.
    """
    ens_idx, seed = args

    nm = Network_Measures()

    lg, points, generation_attempts, accepted_seed, radius = (
        generate_exact_rsa_pattern(seed)
    )

    n_placed = len(points)
    out = {
        "ens_idx": ens_idx,
        "n_placed": int(n_placed),
        "generation_attempts": generation_attempts,
        "accepted_seed": int(accepted_seed),
        "particle_radius": float(radius),
        "results": {},
    }

    # Save per-realization point pattern
    points_fname = f"rsa_phi{PHI_TARGET:.2f}_ens{ens_idx}_points.npy"
    np.save(os.path.join(RAW_POINTS_DIR, points_fname), points)

    box_size = lg.box_size

    for gtype in GRAPH_TYPES:
        try:
            nodes, edges = generate_network(points, box_size, gtype)
            if len(edges) == 0:
                continue
            n_nodes = len(nodes)

            # Save per-realization nodes + edges
            base = f"rsa_phi{PHI_TARGET:.2f}_ens{ens_idx}_{gtype}"
            np.save(os.path.join(RAW_GRAPHS_DIR, base + "_nodes.npy"), nodes)
            np.save(os.path.join(RAW_GRAPHS_DIR, base + "_edges.npy"), edges)

            ter = nm.compute_effective_resistance(edges)
            ter_norm = ter / (n_nodes ** 2 * np.log(n_nodes)) if n_nodes > 1 else np.nan

            orc_data = nm.ollivier_ricci_curvature(edges, proc=1)
            orc_mean = float(np.mean(orc_data[:, 2])) if len(orc_data) > 0 else None

            out["results"][gtype] = {
                "ter": float(ter_norm),
                "orc": orc_mean,
                "n_nodes": int(n_nodes),
            }
        except Exception as e:
            out["results"][gtype] = {"error": str(e)}

    return out


def aggregate(per_ensemble_results):
    """Aggregate per-ensemble measures into mean/std/n_success per graph type."""
    per_ensemble_results = sorted(
        per_ensemble_results, key=lambda result: result["ens_idx"]
    )
    incomplete = [
        result for result in per_ensemble_results
        if result["n_placed"] != LATTICE_SIZE**2
    ]
    if incomplete:
        details = [
            (result["ens_idx"], result["n_placed"]) for result in incomplete
        ]
        raise ValueError(f"incomplete RSA realizations cannot be aggregated: {details}")

    n_placed_vals = [r["n_placed"] for r in per_ensemble_results]
    generation_attempts = [
        r["generation_attempts"] for r in per_ensemble_results
    ]

    aggregated = {}
    for gtype in GRAPH_TYPES:
        ter_vals, orc_vals = [], []
        failures = []
        for r in per_ensemble_results:
            entry = r["results"].get(gtype)
            if not entry or "error" in entry:
                failures.append((r["ens_idx"], entry))
                continue
            if entry.get("ter") is not None and np.isfinite(entry["ter"]):
                ter_vals.append(entry["ter"])
            else:
                failures.append((r["ens_idx"], entry))
            if entry.get("orc") is not None:
                orc_vals.append(entry["orc"])
            else:
                failures.append((r["ens_idx"], entry))

        if (
            failures
            or len(ter_vals) != len(per_ensemble_results)
            or len(orc_vals) != len(per_ensemble_results)
        ):
            raise ValueError(
                f"RSA {gtype} measurement failures cannot be aggregated: "
                f"{failures}"
            )

        aggregated[gtype] = {
            "n_success":   len(ter_vals),
            "ter_mean":    float(np.mean(ter_vals)) if ter_vals else None,
            "ter_std":     float(np.std(ter_vals)) if ter_vals else None,
            "orc_mean":    float(np.mean(orc_vals)) if orc_vals else None,
            "orc_std":     float(np.std(orc_vals)) if orc_vals else None,
        }

    radius = packing_fraction_to_radius(
        PHI_TARGET, LATTICE_SIZE**2, LATTICE_SIZE, DIMENSIONS
    )
    attempts_histogram = Counter(generation_attempts)
    aggregated["_meta"] = {
        "phi_target":      PHI_TARGET,
        "lattice_size":    LATTICE_SIZE,
        "n_target":        LATTICE_SIZE**2,
        "ensemble_size":   ENSEMBLE_SIZE,
        "particle_radius": float(radius),
        "base_seed":       BASE_SEED,
        "max_consecutive_rejections": MAX_ATTEMPTS_FACTOR * LATTICE_SIZE**2,
        "max_realization_attempts": MAX_REALIZATION_ATTEMPTS,
        "generation_attempts_mean": float(np.mean(generation_attempts)),
        "generation_attempts_max": int(np.max(generation_attempts)),
        "generation_attempts_histogram": {
            str(attempt): int(count)
            for attempt, count in sorted(attempts_histogram.items())
        },
        "generation_attempts_by_ensemble": generation_attempts,
        "accepted_seeds_by_ensemble": [
            r["accepted_seed"] for r in per_ensemble_results
        ],
        "n_placed_mean":   float(np.mean(n_placed_vals)),
        "n_placed_std":    float(np.std(n_placed_vals)),
        "n_placed_min":    int(np.min(n_placed_vals)),
        "n_placed_max":    int(np.max(n_placed_vals)),
    }
    return aggregated


# ── Main ─────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RAW_POINTS_DIR, exist_ok=True)
    os.makedirs(RAW_GRAPHS_DIR, exist_ok=True)

    print(f"RSA generation: phi_target = {PHI_TARGET}, "
          f"{ENSEMBLE_SIZE} ensembles, {N_WORKERS} workers")

    seeds = np.random.SeedSequence(BASE_SEED).generate_state(ENSEMBLE_SIZE)
    args_list = [(i, int(seeds[i])) for i in range(ENSEMBLE_SIZE)]

    t0 = time.time()
    per_ensemble = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(run_one_ensemble, a): a for a in args_list}
        for k, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            per_ensemble.append(res)
            if k % 10 == 0 or k == ENSEMBLE_SIZE:
                elapsed = time.time() - t0
                eta = elapsed / k * (ENSEMBLE_SIZE - k)
                print(f"  done {k}/{ENSEMBLE_SIZE}  "
                      f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s")

    if len(per_ensemble) != ENSEMBLE_SIZE:
        raise RuntimeError(
            f"expected {ENSEMBLE_SIZE} RSA results, received {len(per_ensemble)}"
        )
    aggregated = aggregate(per_ensemble)

    output = {f"phi_{PHI_TARGET:.2f}": aggregated}
    output_path = os.path.join(OUTPUT_DIR, "rsa_network_properties.json")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved RSA results to {output_path}")

    # Summary
    meta = aggregated["_meta"]
    print(f"\n{'='*70}")
    print(f"RSA RESULTS SUMMARY  (phi_target = {PHI_TARGET}, "
          f"n_placed = {meta['n_placed_mean']:.1f} ± {meta['n_placed_std']:.1f}, "
          f"range [{meta['n_placed_min']}, {meta['n_placed_max']}])")
    print(
        "Whole-realization attempts: "
        f"mean {meta['generation_attempts_mean']:.2f}, "
        f"maximum {meta['generation_attempts_max']}, "
        f"histogram {meta['generation_attempts_histogram']}"
    )
    print(f"{'='*70}")
    print(f"{'Graph':<22} {'TER (mean±std)':>22} {'ORC (mean±std)':>22}")
    print("-" * 68)
    for gtype in GRAPH_TYPES:
        r = aggregated[gtype]
        ter_s = (f"{r['ter_mean']:.4f}±{r['ter_std']:.4f}"
                 if r['ter_mean'] is not None else "N/A")
        orc_s = (f"{r['orc_mean']:.4f}±{r['orc_std']:.4f}"
                 if r['orc_mean'] is not None else "N/A")
        print(f"{gtype:<22} {ter_s:>22} {orc_s:>22}  "
              f"({r['n_success']} configs)")


if __name__ == "__main__":
    main()
