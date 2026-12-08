# Sourced by every job. EDIT for your cluster.
# module load python/3.11 cuda/12.1
cd "$SLURM_SUBMIT_DIR"                 # submit from laminate_pilot/
source ../.venv/bin/activate
mkdir -p logs
