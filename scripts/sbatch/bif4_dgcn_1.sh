#!/bin/bash --login

# Job name
#SBATCH --job-name=DGCN_BIF4
# Job stdout file
#SBATCH --output=bif4_dgcn.out.%J
# Job stderr file
#SBATCH --error=bif4_dgcn.err.%J
# Number of nodes
#SBATCH --nodes=1
# Number of task
#SBATCH --ntasks=1
# Number of CPUs per task
#SBATCH --cpus-per-task=16
# Number of GPUs per task
#SBATCH --gres=gpu:0
# Account name 
#SBATCH --account=scw1901
# Parition
#SBATCH --partition=accel_ai
# Time Limit (1440 = 24hrs)
#SBATCH --time=2880
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

# Loads modules
module load singularity/3.8.5
module load CUDA/11.7
module load parallel

srun singularity exec --bind "$(pwd)":/app --bind "$(pwd)/data":/data haffso.sif \
python3 haffso/nn/train.py -m hydra.verbose=true \
data=pres_index_graph \
data.num_patients=899 \
model=dgcn \
train=hpc \
file.name="bif4_mesh_dgcn" \
data.path="/data/VPD_bifurcation_periodic_pruned" \
data.dloader_kwargs.batch_size=899 \
model.layers.channels=[30,16,4,1],[30,16,8,4,1] \
model.dropout=0.0 \
model.activation="ReLU","LeakyReLU" \
train.learning_rate=1e-3,1e-2,1e-1 \
train.optim_kwargs.weight_decay=1e-1,1e-2 \
train.criterion="mse" \
train.epochs=100000
