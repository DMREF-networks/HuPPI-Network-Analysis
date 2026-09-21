#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
LOG="${LOG:-$ROOT/regenerate_figures.log}"
MANUSCRIPT_IMG_DIR="${MANUSCRIPT_IMG_DIR:-}"

if ! "$PYTHON" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 10))'; then
    printf 'ERROR: Python 3.10 is required. Activate the documented virtual environment or set PYTHON=/path/to/python3.10.\n' >&2
    exit 1
fi

if [[ -n "$MANUSCRIPT_IMG_DIR" && ! -d "$MANUSCRIPT_IMG_DIR" ]]; then
    printf 'ERROR: MANUSCRIPT_IMG_DIR does not exist: %s\n' \
        "$MANUSCRIPT_IMG_DIR" >&2
    exit 1
fi

run_step() {
    local label="$1"
    shift
    printf '\n>>> [%s] Starting at %s\n' "$label" "$(date)" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
    printf '>>> [%s] Finished at %s\n' "$label" "$(date)" | tee -a "$LOG"
}

run_figure() {
    "$PYTHON" "$ROOT/run_figure.py" "$1" "$2"
}

printf 'Full figure regeneration started at %s\n' "$(date)" | tee -a "$LOG"

run_step "Figure 1 asset" run_figure 1 plot
run_step "RSA data" "$PYTHON" "$ROOT/generate_rsa_data.py"

for figure in 2 3 4 6 7 8 9 10; do
    run_step "Figure $figure data" run_figure "$figure" generate
done

HU_DATA="$ROOT/fig05_network_hyperuniformity/data/h_vs_alpha_v1"
if [[ -d "$HU_DATA" && "${OVERWRITE_HU_DATA:-0}" != "1" ]]; then
    printf '\n>>> [Figure 5 data] Existing multi-gigabyte working dataset preserved.\n' | tee -a "$LOG"
    printf 'Set OVERWRITE_HU_DATA=1 to replace it intentionally.\n' | tee -a "$LOG"
else
    if [[ -d "$HU_DATA" ]]; then
        run_step "Figure 5 data" bash -c \
            'cd "$1" && "$2" generate_data.py --overwrite' _ \
            "$ROOT/fig05_network_hyperuniformity" "$PYTHON"
    else
        run_step "Figure 5 data" run_figure 5 generate
    fi
fi

for figure in 2 3 4 5 6 7 8 9 10; do
    run_step "Figure $figure plot" run_figure "$figure" plot
done

copy_if_present() {
    local source="$1"
    local name="$2"
    if [[ -f "$source" ]]; then
        cp "$source" "$MANUSCRIPT_IMG_DIR/$name"
        printf 'Copied %s\n' "$name" | tee -a "$LOG"
    else
        printf 'ERROR: missing generated figure %s\n' "$source" | tee -a "$LOG" >&2
        return 1
    fi
}

if [[ -n "$MANUSCRIPT_IMG_DIR" ]]; then
    copy_if_present "$ROOT/fig01_network_examples/network_visualizations_rows.png" "network_visualizations_rows.png"
    copy_if_present "$ROOT/fig02_ter_vs_disorder/plots/TER_vs_alpha.png" "TER_vs_alpha.png"
    copy_if_present "$ROOT/fig03_ter_vs_size/plots/TER_vs_size.png" "TER_vs_size.png"
    copy_if_present "$ROOT/fig04_mixing_vs_disorder/plots/mixing_times_vs_alpha_log.png" "mixing_times_vs_alpha_log.png"
    copy_if_present "$ROOT/fig05_network_hyperuniformity/plots/network_hyperuniformity_H_vs_alpha.pdf" "network_hyperuniformity_H_vs_alpha.pdf"
    copy_if_present "$ROOT/fig06_orc_distributions/plots/ORC_distributions.png" "ORC_distributions.png"
    copy_if_present "$ROOT/fig07_mean_orc_vs_disorder/plots/mean_ORC_vs_alpha.png" "mean_ORC_vs_alpha.png"
    copy_if_present "$ROOT/fig08_mean_orc_vs_size/plots/mean_ORC_vs_nodes.png" "mean_ORC_vs_nodes.png"
    copy_if_present "$ROOT/fig09_orc_ter_correlation/plots/combined_correlation_plots.png" "combined_correlation_plots.png"
    copy_if_present "$ROOT/fig10_robustness/plots/robustness_combined_AB.png" "robustness_combined_AB.png"
else
    printf 'MANUSCRIPT_IMG_DIR is not set; generated figures remain in their plot directories.\n' \
        | tee -a "$LOG"
fi

printf '\nFull figure regeneration finished at %s\n' "$(date)" | tee -a "$LOG"
