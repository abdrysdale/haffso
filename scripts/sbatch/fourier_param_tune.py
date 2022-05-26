#!/bin/bash --login

# Job name
#SBATCH --job-name=PARAM_TUNE
# Job stdout file
#SBATCH --output=sbatch_out_param_tune.out.%J
# Job stderr file
#SBATCH --error=sbatch_out_param_tune.err.%J
# Number of tasks
#SBATCH --ntasks=1
# Account name
#SBATCH --account=scw1706
# Array of nodes
#SBATCH --array=0-24
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

# Loads modules
module load singularity/3.8.5

srun singularity run --bind "$(pwd)":/app --bind "$(pwd)/data":/data haffso.sif python3 scripts/fourier_net_4bif.py -n "$SLURM_ARRAY_TASK_ID" -m 25

