#!/bin/bash --login

# Job name
#SBATCH --job-name=LINGRES_ADAN56_v72
# Job stdout file
#SBATCH --output=adan56_lingres_v72.out.%J
# Job stderr file
#SBATCH --error=adan56_lingres_v72.err.%J
# Number of nodes
#SBATCH --nodes=1
# Number of task
#SBATCH --ntasks=1
# Number of CPUs per task
#SBATCH --cpus-per-task=32
# Number of GPUs per task
#SBATCH --gres=gpu:0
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

srun singularity exec --bind "$(pwd)":/app --bind "$(pwd)/data":/data haffso.sif \
python3 haffso/nn/train.py -m hydra.verbose=true \
data=pres_index_graph \
data.num_patients=1000 \
model=lingres \
train=hpc \
file.name="adan56_mesh_lingresnet_v72" \
data.path="/data/VPD_ADAN56" \
data.dloader_kwargs.batch_size=1000 \
+data.dset_kwargs.vessel=72 \
+model.vessel=72 \
model.layers.channels=[[30,30,30,30,30],[30,30,30,30,30],[30,26,22,18,14,10]],[[30,30,30,30,30],[30,30,30,30,30],[30,30,30,30,30,30]] \
model.dropout=0.0,0.1,0.2,0.3 \
model.activation="LeakyReLU" \
+model.layers.vessel_lin=77 \
train.learning_rate=1e-3,1e-6 \
train.optim="adamW" \
train.optim_kwargs.weight_decay=1e-2,1e-3 \
train.criterion="mse" \
train.epochs=170000
