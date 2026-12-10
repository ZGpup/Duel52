#!/bin/bash
# Item 3: R-NaD on the base (shared-deck) rules, 24 h on one GPU with 40 GB.
# SUBMIT FROM THE `rnad` CHECKOUT: configs/rnad-24h-base.toml exists only on that branch.
#
# Same as 30-rnad-canonical.sbatch apart from the config, which is at the same
# `encoding_slots = 21`, so memory matches the canonical run's. If it does run out of memory,
# set `learner_chunk = 12000` in the config and resubmit. Gradients accumulate exactly, so that
# changes speed only.
#
# Adjust --gres to the cluster's name for a 40 GB card, e.g. --gres=gpu:a100:1.
#
#SBATCH --job-name=d52-rnad-base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=1-03:00:00
#SBATCH --output=slurm-logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR" && source run-plans/2026-09-29/slurm/lib.sh
banner

CONFIG=configs/rnad-24h-base.toml
RUN_DIR=runs/rnad-24h-base

.venv/bin/python -m duel52.rnad check --config "$CONFIG"

EXTRA=()
if [ -f "$RUN_DIR/state.pt" ]; then
    echo "resuming $RUN_DIR"
    EXTRA+=(--resume)
else
    .venv/bin/python -m duel52.rnad bench --config "$CONFIG" --steps 5
fi

exec .venv/bin/python -m duel52.rnad run --config "$CONFIG" --run-dir "$RUN_DIR" "${EXTRA[@]}"
