singularity exec --bind "$(pwd)":/app --bind "$(pwd)/data":/data haffso.sif \
python3 haffso/nn/train.py -m hydra.verbose=true \
data=pres_index_graph \
data.num_patients=1000 \
model=gresnet32 \
train=hpc \
file.name="adan56_mesh_gresnet" \
data.path="/data/VPD_ADAN56" \
data.dloader_kwargs.batch_size=1000 \
model.dropout=0.0,0.1 \
model.activation="LeakyReLU" \
train.learning_rate=1e-3,1e-6 \
train.optim="adamW" \
train.optim_kwargs.weight_decay=1e-1,1e-2,1e-3,1e-4 \
train.criterion="mse" \
train.epochs=30000 \
