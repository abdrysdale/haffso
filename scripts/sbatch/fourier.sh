#!/bin/bash --login

# Job name
#SBATCH --job-name=HYDRA_TRAIN
# Job stdout file
#SBATCH --output=hydra_train.out.%J
# Job stderr file
#SBATCH --error=hydra_train.err.%J
# Number of nodes
#SBATCH --nodes=1
# Number of task
#SBATCH --ntasks=1
# Number of CPUs per task
#SBATCH --cpus-per-task=24
# Number of GPUs per task
#SBATCH --gres=gpu:0
# Account name
#SBATCH --account=scw1706
# Parition
#SBATCH --partition=s_gpu_eng
# Time Limit (1440 = 24hrs)
#SBATCH --time=2880
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

# Loads modules
module load singularity/3.8.5

srun singularity exec --bind "$(pwd)":/app --bind "$(pwd)/data":/data haffso.sif \
python3 haffso/nn/train.py -m hydra.verbose=true \
data=bif4 \
model=fourier_pres \
train=hpc \
file.name=bif4_pres_fourier_periodic \
model.layers.depth=3,5,7 \
data.dset_kwargs.num_coefs=6 \
train.learning_rate=1e-3,1e-6,1e-9 \
train.epochs=150000 \
train.criterion=wmse,wmse_a0bias
