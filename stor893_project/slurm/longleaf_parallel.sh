#!/bin/bash
# One Longleaf job on 8 cores: all (set, problem, method) jobs go through a pool of 8 workers,
# so the methods for a problem run side by side (see parallel_run.py).
#
#   mkdir -p logs                          # SLURM does not create the -o folder
#   sbatch slurm/longleaf_parallel.sh
#   squeue -u $USER                        # check the job;  tail -f logs/stor893_<jobid>.out
#
# No partition is given, so the job runs in Longleaf's default 'general' (CPU) partition.
#SBATCH -J stor893
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16g
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x_%j.out
##SBATCH --mail-type=end,fail
##SBATCH --mail-user=<onyen>@email.unc.edu

module purge
module load anaconda          # check the exact name with:  module avail anaconda   (or: module avail python)
# or activate your own environment instead, e.g.:  source activate stor893

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # each job uses exactly one core

# Options after "--" go to run_experiments.py; --job_timeout is per (problem, method) job, in seconds.
python parallel_run.py --workers "$SLURM_CPUS_PER_TASK" --job_timeout 3600 -- \
    --sets all --nprobs 10 --methods all --store_x --outdir results
