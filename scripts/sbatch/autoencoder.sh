#!/bin/bash --login

# Job name
#SBATCH --job-name=HYDRA_TRAIN
# Job stdout file
#SBATCH --output=auto_encoder.out.%J
# Job stderr file
#SBATCH --error=auto_encoder.err.%J
# Number of nodes
#SBATCH --nodes=1
# Number of task
#SBATCH --ntasks=1
# Number of CPUs per task
#SBATCH --cpus-per-task=16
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
data=bif4_autoencoder \
model=autoencoder_pres \
train=hpc \
file.name=bif4_pres_autoencoder \
data.path="/data/VPD_bifurcation" \
data.dset_kwargs.index="params" \
model.layers.depth=1,2 \
model.layers.encoded_size=2,3 \
train.learning_rate=1e-3,1e-6,1e-9,1e-12 \
train.epochs=10000 \
train.criterion=mse
