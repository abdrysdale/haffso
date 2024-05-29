"""Module for neural network loading"""

#! /usr/bin/env python3

# Python imports
import sys
import os
import logging

# Module imports
import torch

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso

logger = logging.getLogger(__name__)


def model_from_database(
    stats_db,
    model_dict,
    query_dict,
    sort_by="epochs",
    path_field="model_path",
    saved_field="model_saved",
    model_class=haffso.nn.network.DNN,
    load_pickle=False,
    optim_field=None,
):
    """Finds the model from the database

    Finds and returns a model from a stats_db object.
    If no model is found, the model is loaded from the parameters and returned.

    Args:
        stats_db (haffso.sql.StatsDB object) : The stats database object.
        model_dict (dict) : The model dictionary of parameters to find.
        query_dict (dict) : The dictionary to query the database with.
        sort_by (str, optional) : Selects the top match result sorted by this field.
            Defaults to "epochs".
        path_field (str, optional): Field containing the model path. Defaults to "model_path".
        saved_field (str, optional) : Field containing the save state of the model.
            Defaults to "model_saved".
        model_class (neural network class, optional) : The class of the neural network to load.
            Defaults to haffso.nn.network.DNN
        optim_field (str, optional) : The field of the optimiser state dict path in the database.
            If None will return None as the state dict.
            Defaults to None.

    Returns:
        model (torch.nn model) : The pytorch neural network model.
    """
    logger.debug(f"Will load a model with the follow parameters:\n{model_dict}")
    model = model_class(**model_dict)
    optim_state_dict = None

    results_dict = stats_db.get(query_dict)
    saved_models = [r for r in results_dict if r[saved_field] == 1]
    logger.debug(f"Found {len(saved_models)} matching models.")
    if len(saved_models) > 0:
        top_dict = saved_models[0]
        for result in saved_models:
            if result[sort_by] > top_dict[sort_by]:
                top_dict = result
        if not load_pickle:
            model.load_state_dict(torch.load(top_dict[path_field]))
        else:
            model = torch.load(top_dict[path_field])

        if optim_field is not None:
            optim_state_dict = torch.load(top_dict[optim_field])

    else:
        logger.warning("No model found, treating as a new model")
        top_dict = query_dict

    return model, top_dict, optim_state_dict
