singularity exec --bind "$(pwd)":/app --bind "$(pwd)/data":/data haffso.sif \
python3 haffso/nn/train.py hydra.verbose=true ${@}
