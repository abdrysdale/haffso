#!/bin/bash --login

# Job name
#SBATCH --job-name=ADAN56_DRAGN_V4_GPU2
# Job stdout file
#SBATCH --output=adan56_dragn_v4_GPU2.out.%J
# Job stderr file
#SBATCH --error=adan56_dragn_v4_GPU2.err.%J
# Number of nodes
#SBATCH --nodes=1
# Number of task
#SBATCH --ntasks=1
# Number of CPUs per task
#SBATCH --cpus-per-task=2
# Number of GPUs per task
#SBATCH --gres=gpu:2
# Account name 
#SBATCH --account=scw1901
# Parition
#SBATCH --partition=gpu
# Time Limit (1440 = 24hrs)
#SBATCH --time=2880
# Email alerts
#SBATCH --mail-user=2026353@swansea.ac.uk
#SBATCH --mail-type=ALL

# Loads modules
module load singularity/3.8.5
module load CUDA/11.7

# Sweeps over parameters
srun singularity exec --bind "$(pwd)":/app --bind "$(pwd)/data":/data haffso.sif \
python3 haffso/nn/train.py -m hydra.verbose=true \
data=pres_index_graph \
data.num_patients=1000 \
model=lingres \
train=hpc \
file.name="adan56_mesh_lingresnet_v4" \
data.path="/data/VPD_ADAN56_physiological" \
data.dloader_kwargs.batch_size=1000 \
+data.dset_kwargs.vessel=4 \
+model.vessel=4 \
model.layers.channels=[[60,60,60,60,60,60],[60,60,60,60,60,60],[60,60,60,60,60,60]],\
[[60,60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60,60]] \
model.dropout=0 \
model.layers.lin_fin=4 \
+model.layers.vessel_lin=308 \
model.activation="LeakyReLU" \
train.learning_rate=1e-3 \
train.optim="adamW" \
train.optim_kwargs.weight_decay=1e-2 \
train.criterion="mse" \
train.epochs=60000
