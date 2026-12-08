#!/bin/bash
# One line of the jobs file per array task. Each task unpacks the packed environment onto its node's
# local disk (~11 s), runs, then deletes it, so slow shared storage is never read file by file.
#   JOBS_FILE=sweep/smoke.txt sbatch --array=1-4 slurm/sweep.sbatch     (smoke test)
#   sbatch --array=1-N%60 slurm/sweep.sbatch                            (full sweep; N = lines in sweep/jobs.txt)
#SBATCH --job-name=td-sweep
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ENV_TAR="${ENV_TAR:-/scratch/bhardwaj.maya/rlproj/rlenv.tar.gz}"
WORK="${TMPDIR:-/tmp}/td_${SLURM_JOB_ID}"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
tar -C "$WORK" -xzf "$ENV_TAR"
PY="$WORK/rlenv/bin/python"
export PYTHONUNBUFFERED=1   # log lines appear as they happen
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
CMD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${JOBS_FILE:-sweep/jobs.txt}")
CMD="${CMD/#python/$PY}"
echo "[$(date)] task $SLURM_ARRAY_TASK_ID on $(hostname): $CMD"
eval "$CMD"
echo "[$(date)] done"
