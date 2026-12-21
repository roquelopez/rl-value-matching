#!/bin/bash
# Run the whole sweep as a SLURM job array (CPU only: the networks are tiny).
#
#   sbatch scripts/sweep.sbatch
#   python -m selector.aggregate        # once every task has finished
#
# Each array task trains one slice of the runs; finished runs are skipped, so
# resubmitting after a failure only redoes what is missing.
#
# Note: on a laptop the full sweep (about 1,400 runs of a few seconds each)
# finishes in roughly half an hour with `python -m selector.sweep --workers 8`,
# so the cluster is optional.

#SBATCH --job-name=rl_selector
#SBATCH --array=0-15
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sweep_%A_%a.out

set -euo pipefail
mkdir -p logs

# Adjust to your cluster's way of activating the environment.
# module load anaconda3 && conda activate rl_selector

python -m selector.sweep \
    --shard "${SLURM_ARRAY_TASK_ID}" \
    --num-shards "${SLURM_ARRAY_TASK_COUNT}" \
    --workers "${SLURM_CPUS_PER_TASK}"
