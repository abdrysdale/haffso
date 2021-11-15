#!/bin/bash --login

# Job name
#SBATCH --job-name=VPD_TO_HDF5
# Job stdout file
#SBATCH --output=sbatch_out_hdf5.out.%J
# Job stderr file
#SBATCH --error=sbatch_out_hdf5.err.%J
# Number of tasks
#SBATCH --ntasks=1
# Account name
#SBATCH --account=scw1706
#SBATCH --array=1
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

srun singularity run --bind "$(pwd)":/app python.sif python scripts/VPD_to_hdf5.py
