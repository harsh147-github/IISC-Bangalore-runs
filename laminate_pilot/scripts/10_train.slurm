#!/bin/bash
#SBATCH --job-name=lam_train
#SBATCH --partition=CHANGE_ME
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --array=1-55%4
#SBATCH --output=logs/train_%A_%a.out
source scripts/env.sh
read -r VARIANT OP SEED <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" scripts/runs.txt)"
# Resumable: if the wall time is hit, submit the same array again.
python -u -m src.train --variant "$VARIANT" --op "$OP" --seed "$SEED" --max-hours 11.5
