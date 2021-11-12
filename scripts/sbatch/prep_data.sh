#!/bin/bash --login

# Job name
#SBATCH --job-name=PREP_DATA
# Job stdout file
#SBATCH --output=sbatch_out_prep_data.out.%J
# Job stderr file
#SBATCH --error=sbatch_out_prep_data.err.%J
# Number of tasks
#SBATCH --ntasks=1
# Account name
#SBATCH --account=scw1706
#SBATCH --array=1
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

srun singularity run --bind "$(pwd)":/app python.sif python scripts/nn_prep_data.py
