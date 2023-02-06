#!/bin/bash --login

# Job name
#SBATCH --job-name=VPD_BUILD
# Job stdout file
#SBATCH --output=vpd_build.out.%J
# Job stderr file
#SBATCH --error=vpd_build.err.%J
# Number of tasks
#SBATCH --ntasks=1
# Account name
#SBATCH --account=scw1706
#SBATCH --array=0-24
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

no=({1..25})

srun singularity run --bind "$(pwd)":/app --bind "$(pwd)"/data:/data haffso.sif python scripts/VPD_ADAN56.py -n "${no[$SLURM_ARRAY_TASK_ID]}" -m 25
