#!/bin/bash --login

# Job name
#SBATCH --job-name=ADAN56_DRAGN_V4
# Job stdout file
#SBATCH --output=adan56_dragn_v4.out.%J
# Job stderr file
#SBATCH --error=adan56_dragn_v4.err.%J
# Number of nodes
#SBATCH --nodes=1
# Number of task
#SBATCH --ntasks=1
# Number of CPUs per task
#SBATCH --cpus-per-task=9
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

# Sweeps over parameters
srun singularity exec --bind "$(pwd)":/app --bind "$(pwd)/data":/data haffso.sif \
python3 haffso/nn/train.py -m hydra.verbose=true \
data=pres_index_graph \
data.num_patients=1000 \
model=lingres \
train=hpc \
file.name="adan56_mesh_lingresnet_v4" \
data.path="/data/VPD_ADAN56" \
data.dloader_kwargs.batch_size=1000 \
+data.dset_kwargs.vessel=4 \
+model.vessel=4 \
model.layers.channels=[[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30,30]],\
[[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60,60]],\
[[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90,90]],\
[[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30,30]],\
[[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60,60]],\
[[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90,90]],\
[[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30],[30,30,30,30,30,30,30,30,30,30]],\
[[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60],[60,60,60,60,60,60,60,60,60,60]],\
[[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90],[90,90,90,90,90,90,90,90,90,90]] \
model.dropout=1e-2 \
model.layers.lin_fin=3 \
model.activation="LeakyReLU" \
+model.layers.vessel_lin=231 \
train.learning_rate=1e-3 \
train.optim="adamW" \
train.optim_kwargs.weight_decay=1e-2 \
train.criterion="mse" \
train.epochs=20000
