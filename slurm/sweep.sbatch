#!/bin/bash
# Run one line of sweep/jobs.txt per array task, on Northeastern's Explorer cluster.
#   python scripts/make_sweep.py                       # writes sweep/jobs.txt and prints the sbatch line
#   sbatch --array=1-N%60 slurm/sweep.sbatch           # N = number of lines; %60 = at most 60 at once
#SBATCH --job-name=td-sweep
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="${TD_PYTHON:-$HOME/envs/td/bin/python}"        # the conda env created in the setup steps
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

CMD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${JOBS_FILE:-sweep/jobs.txt}")
CMD="${CMD/#python/$PY}"
echo "[$(date)] task $SLURM_ARRAY_TASK_ID on $(hostname): $CMD"
eval "$CMD"
echo "[$(date)] done"
