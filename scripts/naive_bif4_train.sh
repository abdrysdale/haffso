#! /usr/bin/env sh

./run.sh haffso/nn/train.py -m hydra.verbose=true model=time_pres train=hpc file.name=bif4_pres_time_test data=bif4 model.layers.shape=linear model.layers.depth=2 data.vessel_x_pos=0.5 train.learning_rate=1e-3 train.epochs=1 train.criterion=mse 
