#!/bin/bash --login

# Job name
#SBATCH --job-name=NN_TRAIN
# Job stdout file
#SBATCH --output=nn_train%J
# Job stderr file
#SBATCH --error=nn_train%J
# Number of tasks
#SBATCH --ntasks=1
# Account name
#SBATCH --account=scw1706
#SBATCH --array=1
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

srun singularity run --bind "$(pwd)":/app python.sif python scripts/nn_train.py
