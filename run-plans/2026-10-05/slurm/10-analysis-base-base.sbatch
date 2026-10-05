#!/bin/bash
# The base-rules agent (base-32c-24h-gen025) playing itself at 4096 sims under its OWN rules
# (configs/rules/base.toml, the shared deck). No cross-ruleset flag: the checkpoint is stamped
# base-2026-09/8e5b455c61d08e5d, which is what this config resolves to.
#
# ⚠️ --encoding-slots 34, not 21. That is the shared deck's legality bound and what the
# checkpoint was trained at; 21 is refused at load.
#
# Estimated ~0.065 games/sec on 32 cores, so 6,144 games is ~26 h. Measured on the laptop at
# @64, 128 games each: base-gen025 1.31 g/s against 32c-24h-best (same 128 x 6 trunk) on
# split rules 0.97 g/s, 1.35x. Job 10 of 2026-09-29 ran 32c-24h-best@4096 at 0.047-0.049 g/s on
# this cluster, and 1.35x of that is 0.065. The ratio is from @64, so read the first chunk's
# meta.json before trusting the total.
#
# Resumable: a finished chunk has a meta.json and is skipped on a re-run, and a killed chunk
# has none and is replayed. If the time limit hits, resubmit this file unchanged. For MORE
# games afterwards, raise GAMES (keep it a multiple of 1,024) and resubmit, and only the new
# chunks are played.
#
#SBATCH --job-name=d52-an-base-base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR" && source run-plans/2026-10-05/slurm/lib.sh
banner

GAMES=${GAMES:-6144}

# --chunk 1024 = 32 threads x 32 in flight, so the eval batch is never clamped (CLAUDE.md,
# "Size the chunk so the batch is not clamped").
#
# --card-value-games: rendered once after the last chunk; minutes, not hours. Under the shared
# deck ~95% of sampled positions admit all 13 swaps (against ~8% under split), so 2,000
# positions here is a much tighter table than the split documents carry. The laptop render
# must pass the same number, or it recomputes at 400.
CARD_VALUE_GAMES=${CARD_VALUE_GAMES:-2000}

exec .venv/bin/python -m duel52.analysis \
    --config configs/rules/base.toml \
    --dataset base-4096 \
    --agents netmcts:models/duel52-base-32c-24h-gen025.d52nn@4096 \
    --games "$GAMES" --chunk 1024 --seed 1 \
    --threads 32 --eval-batch 32 --encoding-slots 34 \
    --card-value-games "$CARD_VALUE_GAMES"
