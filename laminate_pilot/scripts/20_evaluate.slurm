#!/bin/bash
#SBATCH --job-name=lam_eval
#SBATCH --partition=CHANGE_ME
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --exclusive
#SBATCH --output=logs/eval_%j.out
source scripts/env.sh
set -e
n_done=$(ls runs/*/done.json | wc -l)
n_want=$(grep -c . scripts/runs.txt)
[ "$n_done" -eq "$n_want" ] || { echo "only $n_done of $n_want runs finished"; exit 1; }
python -u -m src.evaluate
python -u -m src.design
python -u -m src.breakeven
python -u -m src.report
