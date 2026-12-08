#!/bin/bash
#SBATCH --job-name=lam_data
#SBATCH --partition=CHANGE_ME
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/data_%j.out
source scripts/env.sh
set -e
python -u -m src.truth sweep --workers "$SLURM_CPUS_PER_TASK"
# single core: these times are C_data in the break-even count
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u -m src.data build
