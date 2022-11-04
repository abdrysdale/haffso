#!/bin/bash --login

# Job name
#SBATCH --job-name=GAE_ADAN56
# Job stdout file
#SBATCH --output=adan56_gae.out.%J
# Job stderr file
#SBATCH --error=adan56_gae.err.%J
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
module load CUDA/11.7

srun singularity exec --bind "$(pwd)":/app --bind "$(pwd)/data":/data haffso.sif \
python3 haffso/nn/train.py -m hydra.verbose=true \
data=adan56_vgae \
data.num_patients=1000 \
model=vgae_mesh \
train=hpc \
file.name="adan56_mesh_gae_binary_sparse" \
data.path="/data/VPD_ADAN56" \
data.dset_kwargs.norm_output=false \
data.dset_kwargs.weight_col=null \
data.dloader_kwargs.batch_size=1000 \
model.layers.channels=[3,1],[2,1] \
model.dropout=0.0,0.1 \
model.class_name="SparseGAEBinary" \
train.learning_rate=1e-3,1e-6 \
train.optim_kwargs.weight_decay=1e-2,1e-3 \
train.criterion="gae_loss" \
train.epochs=10000
