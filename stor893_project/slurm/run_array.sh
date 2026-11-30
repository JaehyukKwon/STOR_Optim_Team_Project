#!/bin/bash
# SLURM array job: one (set, problem, method) job per array task.
#
# 1) See how many jobs your options produce:
#      python run_experiments.py --sets all --nprobs 10 --methods all --list-jobs
#    The last line prints the --array range to use.
# 2) Submit with the same options (edit OPTS below), e.g.:
#      sbatch --array=0-209 slurm/run_array.sh
#
#SBATCH --job-name=stor893
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=02:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

OPTS="--sets all --nprobs 10 --methods all --quiet"

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per task
python run_experiments.py $OPTS --index "$SLURM_ARRAY_TASK_ID"
