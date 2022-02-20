"""Module for neural network loading"""
#! /usr/bin/env python3

# Python imports
import sys
import os

# Module imports
import torch
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso


def model_from_database(
    stats_db,
    model_dict,
    query_fields,
    sort_by="epochs",
    model_class=haffso.nn.network.FFNN,
):
    """Finds the model from the database

    Finds and returns a model from a stats_db object.
    If no model is found, the model is loaded from the parameters and returned.

    Args:
        stats_db (haffso.sql.StatsDB object) : The stats database object.
        model_dict (dict) : The model dictionary of parameters to find.
        query_fields (list) : The fields to query the database for a match.
        sort_by (str) : Selects the top match result sorted by this field.
        model_class (neural network class, optional) : The class of the neural network to load.
            Defaults to haffso.nn.network.FFNN.

    Returns:
        model (torch.nn model) : The pytorch neural network model.
    """

    model = model_class(**model_dict)

    query_dict = {key: model_dict[key] for key in query_fields}
    results_dict = stats_db.get(query_dict)
    if len(results_dict) > 0:
        top_dict = results_dict[0]
        for result in results_dict:
            if result[sort_by] > top_dict[sort_by]:
                top_dict = result
        model.load_state_dict(torch.load(f"/app/{top_dict['model_path']}"))
    else:
        logger.warning("No model found, treating as a new model")
        top_dict = model_dict

    return model, top_dict
