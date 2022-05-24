"""A script to launch an interactive site for the 4 vessel bifurcation neural network problem"""
#! /usr/bin/env python

# Python imports
import sys
import os

# Module imports
import numpy as np
import pandas as pd
import torch

# Local imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
import visvasc
import haffso

# Sets pandas plotting backend
pd.options.plotting.backend = "plotly"

# Loads the database and selects the top model
db_path = "/app/data/models/bifurcation_full_network.sqlite3"
table_name = db_path.split("/")[-1].split(".")[0]

# Loads database of statistics.
stats_db = haffso.nn.evaluate.StatsDB(db_path, table_name=table_name)

# Hacky way of "get all" as the same number of features were used for each trianing run.
table = stats_db.get({"no_features" : 43})
df = pd.DataFrame(table)
sorted_df = df.sort_values(by=["cv_score"])

# Gets the top performing model
top_df = sorted_df.iloc[0]
top_dict = stats_db.load(str(top_df["rowid"]))

# Data was in a different location during training so requires some subsitution.
dset_path = f"/app/{top_dict['dataset_path']}"
test_patients = np.load(f"/app/{top_dict['test_patients']}")
test_patients = [s.replace("/app", "") for s in test_patients]
dset = haffso.nn.dataset.pointwise_from_hdf5(
    dset_path,
    patient_dir_list=test_patients,
)

# Loads the model for evaluation mode
model = haffso.nn.network.FFNN(**top_dict)
model.load_state_dict(torch.load(f"/app/{top_dict['model_path']}"))
model.eval()

# Loads a scaling function
input_dist = np.concatenate((dset.mp_dist, dset.mesh_dist, dset.x_dist, dset.t_dist))
scale_inputs = haffso.nn.evaluate.scale_function(input_dist[:, 0], input_dist[:, 1])
scale_outputs = haffso.nn.evaluate.scale_function(dset.var_mean, dset.var_stdev)

# Prediction wrapping function

# Distributed prediction wrapping function

# Static x plotting function

# Static t plotting function

# Site input dictionary list

# Vessel positions

# Loads and launches site
