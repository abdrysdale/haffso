#!/usr/bin/env sh
# Job name
#SBATCH --job-name=VPD_PRUNE
# Job stdout file
#SBATCH --output=vpd_prune.out.%J
# Job stderr file
#SBATCH --error=vpd_prune.err.%J
# Number of tasks
#SBATCH --ntasks=1
# Account name
#SBATCH --account=scw1706
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

no=({1..25})

module load singularity/3.8.5

srun singularity run --bind "$(pwd)":/app --bind "$(pwd)"/data:/data haffso.sif python haffso/prune.py
