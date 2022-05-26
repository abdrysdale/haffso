#!/bin/bash --login

# Job name
#SBATCH --job-name=PARAM_TUNE
# Job stdout file
#SBATCH --output=sbatch_out_param_tune.out.%J
# Job stderr file
#SBATCH --error=sbatch_out_param_tune.err.%J
# Number of tasks
#SBATCH --ntasks=24
# Account name
#SBATCH --account=scw1706
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

# Loads modules
module load parallel
module load singularity/3.8.5
module load CUDA/11.3

# Only use one thread per copy of Python
export OMP_NUM_THREADS=1

# Define srun arguments
srun="srun --nodes 1 --ntasks 1" # Allocates a single core to each task

# Define parallel arguments
parallel="parallel --max-procs ${SLURM_NTASKS} --joblog parallel_param_tune.log"


# Parallel parameter tuning
no=($(seq 0 1 $((SLURM_NTASKS - 1))))
$parallel "$srun singularity run --bind "$(pwd)":/app --bind "$(pwd)"/data:/data --nv haffso.sif python3 \
	scripts/fourier_net_4bif.py -n {1} -m ${SLURM_NTASKS}" :::: ${no}
