#! /usr/bin/env python
""" Compares the model results with the physics simulation"""

# Python imports
import os
import ast
import json
import logging

# Module imports
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from tqdm import tqdm

# Local imports
from haffso import sql

logger = logging.getLogger(__name__)


class StatsDB:
    """Class for the model statistics database"""

    def __init__(
        self,
        db_path,
        table_name="stats",
        table_dict=None,
        fail_on_nonexists=False,
    ):
        """Creates a database for model stats

        Args:
            db_path (str) : Path to model stats database.
            image_table_name (str, optional) : The name for the images table.
                Defaults to 'images'.
            table_dict (dict, optional) : A dictionary containing the "table header" : "data type".
                If None, defaults to:
                table_dict = {
                    "model_path" : "TEXT",
                    "dataset_path" : "TEXT",
                    "no_patients" : "INTEGER",
                    "batch_size" : "INTEGER",
                    "no_features" : "TEXT",
                    "train_size" : "INTEGER",
                    "cv_size" : "INTEGER",
                    "test_size" : "INTEGER",
                    "epochs" : "INTEGER",
                    "criterion" : "TEXT",
                    "learning_rate" : "REAL",
                    "layers" : "TEXT",
                    "dropout_prob" : "REAL",
                    "tolerance" : "REAL",
                    "train_score" : "REAL",
                    "cv_score" : "REAL",
                    "test_score" : "REAL",
                    "running_loss" : "array",
                }
                Defaults to None.
            fail_on_nonexists (bool, optional) : If True, will fail if the database doesn't exists.
                Defaults to False.
        """

        # Sets internal values
        self.db_path = db_path
        self.table_name = table_name
        self.index = True

        self.connection = sql.connect_to_database(db_path)

        # Creates the database (if it doesn't exist)
        if os.path.exists(db_path) and table_name in sql.get_tables(self.connection):
            headers = sql.get_headers(self.connection, table_name=table_name)
            table_dict = {}
            col_types = sql.get_column_types(self.connection, table_name=table_name)
            for i, header in enumerate(headers):
                table_dict[header] = col_types[i]
        elif fail_on_nonexists:
            logger.critical("%s doesn't exist with table %s" % (db_path, table_name))
            raise FileNotFoundError(
                "%s doesn't exist with table %s" % (db_path, table_name)
            )
        else:
            if isinstance(table_dict, type(None)):
                table_dict = {
                    "rowid": "INTEGER UNIQUE",
                    "model_path": "TEXT",
                    "dataset_path": "TEXT",
                    "no_patients": "INTEGER",
                    "batch_size": "INTEGER",
                    "no_features": "TEXT",
                    "train_size": "INTEGER",
                    "cv_size": "INTEGER",
                    "test_size": "INTEGER",
                    "epochs": "INTEGER",
                    "criterion": "TEXT",
                    "learning_rate": "REAL",
                    "layers": "TEXT",
                    "dropout_prob": "REAL",
                    "tolerance": "REAL",
                    "train_score": "REAL",
                    "cv_score": "REAL",
                    "test_score": "REAL",
                    "running_loss": "array",
                }
            sql.create_database(
                self.connection,
                table_name=table_name,
                table_dict=table_dict,
                index=self.index,
            )

        self.table_dict = table_dict

    def _check_keys(self, keys):
        """Checks the keys exist in the database

        Args:
            keys (list) : A list of keys to check.
        """

        # Checks if the data_dict keys are in the database
        for key in keys:
            if key not in list(self.table_dict.keys()):
                logger.critical(f"Key {key} not in database {self.db_path}")
                raise ValueError(f"Key {key} not in database {self.db_path}")

        return True

    def _serialise(self, data_dict, unserialise=False):
        """Serialises the TEXT fields via json dumps/loads

        Args:
            data_dict (dict) : Dictionary of headers expected to find in self.table_dict.
            unserialise (bool, optional) : If True, converts from text back to object.
                Defaults to False.

        Returns:
            rtn_dict (dict) : Dictionary with serialised/unserialised inputs.
        """
        rtn_dict = data_dict.copy()
        for key in list(data_dict.keys()):
            if self.table_dict[key].upper() == "TEXT":
                if not unserialise:
                    rtn_dict[key] = json.dumps(data_dict[key])
                else:
                    rtn_dict[key] = json.loads(data_dict[key])
        return rtn_dict

    def add(self, data_dict):
        """Adds a value to the database

        Args:
            data_dict (dict) : A dictionary containing the data to add.
        """

        # Checks if the data_dict keys are in the database
        self._check_keys(list(data_dict.keys()))
        data_dict = self._serialise(data_dict)
        return sql.add_to_database(self.connection, data_dict, self.table_name)

    def get(self, query_dict):
        """Queries the database and returns the results

        Args:
            query_dict (dict) : Dictionary of the form { "col_id" : "value" } to be retrieved.
        """

        self._check_keys(list(query_dict.keys()))
        query_dict = self._serialise(query_dict)
        results = sql.get_from_db(self.connection, self.table_name, query_dict)

        results_dict_list = []
        for result in results:
            result_dict = self.table_dict.copy()
            for i, key in enumerate(list(result_dict.keys())):
                result_dict[key] = result[i]
            result_dict = self._serialise(result_dict, unserialise=True)
            results_dict_list.append(result_dict)

        return results_dict_list

    def update(self, index, data_dict):
        """Updates a specific index of the database

        Args:
            index (int) : Index of row entry.
            data_dict (dict) : Values to be updated in the form {"field" : new_value}.

        Returns:
            return value (bool) : True if successful, False otherwise.
        """

        self._check_keys(list(data_dict.keys()))
        data_dict = self._serialise(data_dict)
        return sql.update_value(
            self.connection, index, data_dict, table_name=self.table_name
        )

    def load(self, index):
        """Loads and formats a specific stats entry

        Args:
            index (int) : Index of the entry in the database.

        Returns:
            stats_dict (dict) : A dictionary of the model stats.
        """

        stats_dict = self.get({"rowid": str(index)})[0]

        for key in list(stats_dict.keys()):
            if self.table_dict[key].lower() != "text" and isinstance(
                stats_dict[key], str
            ):
                stats_dict[key] = ast.literal_eval(stats_dict[key])

        return stats_dict


class TrainingStats:
    def __init__(self, path):
        """Loads in model training stats from a stats file

        Args:
            path (str) : Path to a csv stats file.
        """

        self.path = path
        self.data = pd.read_csv(path)

    def top(self, field, number=10):
        """Gets the top models.

        Args:
            fields (str) : The field to sort by
            number (int, optional) : The number of results to be included.
                Defaults to 10.

        Returns:
            sorted_data (pandas dataframe) : Sorted dataframe.
        """

        sorted_data = self.data.sort_values(field, axis=0, ascending=True)
        return sorted_data.iloc[:number, :]

    def get_top_models(
        self,
        field,
        number=10,
        model_field="model_filename",
        data_field="data_path",
    ):
        """Gets the top models path and hdf5 file.

        Args:
            fields (str) : The field to sort by
            number (int, optional) : The number of results to be included.
                Defaults to 10.
            model_field (str, optional) : The field of the model path in the csv file.
                Defaults to "model_path".
            data_field (str, optional) : The field of the data path in the csv file.
                Defaults to "data_path".

        Returns:
            sorted_data (list) : Sorted list of the model paths and fields.
        """

        top_df = self.top(field, number=number)

        sorted_data = []
        for i in range(top_df.shape[0]):
            sorted_data.append(
                [top_df[model_field].iloc[i], top_df[data_field].iloc[i]]
            )

        return sorted_data


# Function for testing the model
def test_model(
    model,
    dataloader,
    **kwargs,
):
    """Function for testing the model

    Args:
        model (torch nn model) : Trained torch nn model
        dataloader (torch dataloader) : A dataloader object.

    Returns:
        test_score (float) : Test score for the test examples
    """
    logger.debug("Testing model...")
    scores = test_model_raw(model, dataloader, **kwargs)
    final_score = np.mean(scores)

    logger.info(f"Model accuracy: {100 * final_score:.4f}%")
    return final_score


# Function for testing the model
def test_model_raw(
    model,
    dataloader,
    **kwargs,
):
    """Function for testing the model

    Args:
        model (torch nn model) : Trained torch nn model
        dataloader (torch dataloader) : A dataloader object.

    Returns:
        test_score (float) : Test score for the test examples
    """
    # Gets the default arguments
    criterion = kwargs.get("criterion", torch.nn.L1Loss())

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    scores = np.zeros(len(dataloader))
    with torch.no_grad():
        for i, data in enumerate(dataloader):  # plant: disable=invalid-name
            # Transfers to device (hopefully GPU)
            batch, true_outputs = data

            if isinstance(true_outputs, (tuple, list)):
                local_outputs = [b.float().to(device) for b in true_outputs]
            else:
                local_outputs = true_outputs.float().to(device)

            if isinstance(batch, (tuple, list)):
                local_batch = [b.float().to(device) for b in batch]
            else:
                local_batch = batch.float().to(device)

            # Gets the prediction
            if isinstance(local_batch, (list, tuple)):
                outputs = model(*local_batch)
            else:
                outputs = model(local_batch)

            loss = criterion(outputs, local_outputs)

            scores[i] = np.abs(loss.item() / local_outputs.mean().cpu())

    return scores


def scale_function(means, ranges):
    """Returns a f function that mean normalises and feature scales inputs from means and ranges

    Args:
        input_vec (ndarray) : Input vector for the machine learning model.
        means (ndarray) : Column means.
        ranges (ndarray) : Column ranges.

    Returns:
        scale_norm_inputs (function) : A scale function.
    """

    def scale_norm_inputs(input_vec, inverse=False):
        """Mean normalises and feature scales inputs from column means and ranges

        Args:
            input_vec (ndarray) : Input vector for the machine learning model.
            means (ndarray) : Column means.
            ranges (ndarray) : Column ranges.
            inverse (bool, optional) : If true, calculates the inverse.

        Returns:
            scaled_input_vec (ndarray) : A mean normalised and feature scaled input vector.
        """

        if not inverse:
            input_vec -= means
            input_vec[ranges != 0] /= ranges[ranges != 0]
        else:
            input_vec *= ranges
            input_vec += means

        return input_vec

    return scale_norm_inputs


def compare_plot(model, X, y, t, display=True, ylabel=None, scale_fn=None):
    """Displays a graph comparing the model output to the labels

    Args:
        model (torch nn model) : A trained pytorch model.
        X (tensor) : A tensor of input values.
        y (tensor) : A tensor of labels.
        t (ndarray) : An array of the time points.
        display (bool, optional) : Whether to display the plot.
            Defaults to True.
        ylabel (str) : Label for the y axis.
        scale_fn (function) : Function to scale outputs for plots.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    with torch.no_grad():
        y_pred = model(X).numpy()

    # Scales outputs
    if scale_fn:
        y = scale_fn(y, inverse=True)
        y_pred = scale_fn(y_pred, inverse=True)

    # Plots
    plt.plot(t, y, "b", label="data")
    plt.plot(t, y_pred, "g", label="pred")

    # Labels
    plt.xlabel("Time (s)")
    if ylabel:
        plt.ylabel(ylabel)
    plt.title("Comparison of neural network prediction vs data")
    plt.legend()

    if display:
        plt.show()

    return True


def explain_model(model, X):
    """Explains the model using feature attributions

    Args:
        model (torch nn model) : Trained torch nn model
        X (torch tensor) : Input feature matrix of the test samples

    Returns:
        attributions (ndarray) : An array of model attributions.
    """

    if not isinstance(X, torch.Tensor):
        X = torch.tensor(X)

    X = X.float()
    ig = IntegratedGradients(model)
    attributions = ig.attribute(X)

    return attributions.numpy()


def plot_total_attributions(attributions, headers):
    x = np.arange(attributions.size)
    plt.scatter(x, attributions)
    plt.xticks(x, headers, rotation=90)
    plt.ylabel("Attribution score")
    plt.xlabel("Feature")
    plt.title("Total attribution score")
    plt.show()


def top_total_attributions(attributions, headers, N=30):
    """Gets the top total attributions

    Args:
        attributions (ndarray) : Attribution scores.
        headers (ndarray) : Feature headers.
        N (int) : Top N elements to display.
            Defaults to 30.
    Returns:
        top_attr (ndarray) : Top N attribution scores.
        top_headers (ndarray) : Top N features with the highest attributions scores.
    """

    ttl_attributions = np.sum(attributions, axis=0)
    sort_indexes = np.argsort(ttl_attributions)
    top_attr = ttl_attributions[sort_indexes[-N:]]
    top_headers = headers[sort_indexes[-N:]]

    return top_attr, top_headers


def get_prediction(inputs, model, scale_fn=None):
    """Gets a single prediction from the model

    Args:
        inputs (ndarray) : Model inputs.
        model (torch.nn) : Trained neural network.
        scale_fn (function) : A function to scale the predicted outputs.
            If None, will not scale outputs.
            Defaults to None.

    Returns:
        outputs (ndarray) : Predicted model outputs.
    """

    inputs = np.array(inputs, ndmin=2)
    inputs = torch.tensor(inputs).float()

    with torch.no_grad():
        outputs = model(inputs).numpy()

    if not isinstance(scale_fn, type(None)):
        outputs = scale_fn(outputs, inverse=True)

    return outputs


def dist_predict(inputs, model, fix_loc=None, scale_fn=None, no_ittrs=1000, stdev=0.1):
    """Gets a distribution of inputs from a normal distribution

    Args:
        inputs (ndarray) : A numpy array of the inputs.
        model (torch.nn) : A trained torch neural network.
        fix_loc (ndarray) : Locations of inputs not to be sampled from a distribution but fixed.
            If None, will not fix any inputs.
            Defaults to None.
        scale_fn (function) : A function to scale the predicted outputs.
            If None, will not scale outputs.
            Defaults to None.
        no_ittrs (int, optional) : Number of samples from distribution.
            Defaults to 1000.
        stdev (float, optional) :  The standard deviation of each of the means.

    Returns:
        dist_inputs (ndarray) : A 2D matrix of inputs sampled from a distribution.
    """

    dist_inputs = np.random.default_rng().normal(
        loc=inputs,
        scale=np.abs(stdev),
        size=(no_ittrs, inputs.size),
    )

    if not isinstance(fix_loc, type(None)):
        dist_inputs[:, fix_loc] = inputs[fix_loc]

    return get_prediction(dist_inputs, model, scale_fn=scale_fn)


def dist_pred_graph(feat, adj, model, num_iter=1000, stdev=0.1):
    """Gets a distribution of inputs from a normal distribution for a graph neural network

    Args:
        feat (torch tensor) : A torch tensor of the feature matrix.
        adj (torch tensor) : A torch tensor of the adjacency matrix.
        model (torch.nn) : A trained torch neural network.
        num_iter (int, optional) : Number of samples from distribution.
            Defaults to 1000.
        stdev (float, optional) :  The standard deviation of each of the means.

    Returns:
        dist_outputs (torch tensor) : Distributed output predictions
    """

    # Perturbs the feature matrix
    perturbation = torch.normal(0, stdev, (num_iter, *feat.shape)) * feat

    # Fixes the global features to be constant per predictions (as they would be)
    global_feat_pos = torch.max(feat, axis=0)[0] - torch.min(feat, axis=0)[0] == 0
    perturbation[:, :, global_feat_pos] = perturbation[:, 0, global_feat_pos].unsqueeze(
        1
    )

    # Constructs the distributed feature and adjacency matrix
    feat_dist = feat + perturbation
    adj = torch.zeros((num_iter, *adj.shape)) + adj

    # Gets the model prediction
    model.eval()
    return model(feat_dist, adj)


def parameter_stability(
    inputs,
    model,
    parameter_loc=None,
    scale_fn=None,
    no_ittrs=10000,
    stdev=0.1,
):
    """Asses the stability of each parameter in the inputs

    Args:
        inputs (ndarray) : A numpy array of the input means.
        model (torch.nn) : A trained torch neural network.
        parameter_loc (ndarray) : Locations of parameters to perturb .
            If None, will perturb all inputs.
            Defaults to None.
        scale_fn (function) : A function to scale the predicted outputs.
            If None, will not scale outputs.
            Defaults to None.
        no_ittrs (int, optional) : Number of samples from distribution.
            Defaults to 1000.
        stdev (float, optional) :  The standard deviation of each of the means.

    Returns:
        parameter_dist (ndarray) : A 2D matrix of the parameter distributions.
    """

    if isinstance(parameter_loc, type(None)):
        parameter_loc = np.arange(inputs.size)

    parameter_dist = np.zeros((parameter_loc.size, no_ittrs))
    all_input_pos = np.arange(inputs.size)
    for i in range(parameter_loc.size):
        fixed_inputs = all_input_pos[all_input_pos != parameter_loc[i]]
        parameter_dist[i, :] = dist_predict(
            inputs,
            model,
            fix_loc=fixed_inputs,
            scale_fn=scale_fn,
            no_ittrs=no_ittrs,
            stdev=stdev,
        ).flatten()

    return parameter_dist


def sample_deviation(inputs, stdev=1, mean=0, weights=None):
    """Gets the average distance (in stdev) between each feature and the mean

    Args:
        inputs (ndarray) : A 1D array of the input vector.
        stdev (ndarray, optional) : The standard deviations of each of the inputs
            (used in training). Defaults to 1.
        mean (ndarray, optional) :  The means of each input (used in training).
            Defaults to 0.
        weights (ndarray, optional) : The weights for each feature. If None, will assume even
            weighting. Defaults to None.

    Returns:
        deviation (float) : Deviation of the sample from the mean in units of standard deviation.
    """

    # Creates and normalises weights if needs be
    if isinstance(weights, type(None)):
        weights = np.ones(inputs.size) / inputs.size
    else:
        weights /= np.sum(weights)

    # Checks if standard deviation is numpy array
    if not isinstance(stdev, np.ndarray):
        stdev = np.ones(inputs.size) * stdev

    deviation_ary = np.zeros(inputs.size)
    deviation_ary = ((inputs[stdev != 0] - mean) / stdev[stdev != 0]) * weights

    return np.sum(np.abs(deviation_ary))


def get_attributions_from_random_samples(
    model, dset, no_samples=1000, display_progress=False
):
    """Gets attribution scores by sampling random points from dataset

    Args:
        model (torch.nn) : A trained torch neural network.
        dset (torch dataset) : Dataset of point wise dataset.
        no_samples (int, optional) : Number of random points to sample from the dataset.
        display_progress (bool, optional) : Whether to display a progress bar.
            Defaults to False.

    Returns:
        attributions (ndarray) : Attributions for the sampled points.
    """

    random_idxs = np.random.choice(np.arange(len(dset)), size=no_samples, replace=False)
    attributions = np.zeros((dset[0][0].size, no_samples))

    if display_progress:
        pbar = tqdm(total=no_samples, desc="Getting attributions")

    for i, idx in enumerate(random_idxs):
        attributions[:, i] = explain_model(model, np.array(dset[idx][0], ndmin=2))
        if display_progress:
            pbar.update(1)

    return attributions


def get_perturbation(
    dset,
    model,
    scale_fn=None,
    p_pred=0.01,
    tol=0.01,
    no_iters=100,
    no_samples=100,
    **kwargs,
):
    """Gets the perturbation value needed for data to accurately lie within two sigma

    Gets the amount that the inputs need to be perturbed by to ensure that 95.4499736%
    of the correct values lies within a 2 sigma range of the perturbation.

    Args:
        dset (torch dataset) : Dataset of the samples.
        model (torch.nn model) : Trained pytorch neural network model.
        scale_fn (function) : A function to scale the predicted outputs.
            If None, will not scale outputs.
            Defaults to None.
        p_pred (float, optional) : The first guess at the correct perturbation.
            Defaults to 0.01.
        tol (float, optional) : The tolerance of the search.
            Defaults to 0.01.
        no_iters (int, optional) : The number of iterations to perform for each perturbation.
            Defaults to 100.
        no_samples (int, optional) : The number of samples to take per dataset.
            Defaults to 100.
    Kwargs:
        log (bool, optional) : Whether to log output.
            Defaults to False.

    Returns:
        perturbation_val (float) : The value to perturb the inputs by.
    """

    log = kwargs.get("log", False)

    prev_p = 0
    interval = 0.954499736
    prev_sign_positive = True

    while True:
        random_indexes = np.random.choice(
            np.arange(len(dset)), size=no_samples, replace=False
        )
        dist_outputs = np.zeros((no_samples, no_iters))
        y_predict = np.zeros((no_samples))
        y_outputs = np.zeros((no_samples))
        for i, index in enumerate(random_indexes):
            inputs, output = dset[index]
            dist_outputs[i, :] = dist_predict(
                inputs,
                model,
                scale_fn=scale_fn,
                no_ittrs=no_iters,
                stdev=p_pred,
            ).flatten()
            y_predict[i] = get_prediction(inputs, model, scale_fn=scale_fn)
            if not isinstance(scale_fn, type(None)):
                y_outputs[i] = scale_fn(output, inverse=True)
            else:
                y_outputs[i] = output

        y_lower = y_predict - 2 * np.std(dist_outputs, axis=1)
        y_upper = y_predict + 2 * np.std(dist_outputs, axis=1)

        percent_in_interval = np.where(
            (y_outputs < y_upper) & (y_outputs > y_lower), True, False
        )
        percent_in_interval = np.sum(percent_in_interval) / percent_in_interval.size

        if log:
            logger.debug(
                f"Guessed {p_pred} "
                f"with a percentage in interval of {percent_in_interval}"
                f"+-{tol}"
            )

        if np.abs(percent_in_interval - interval) < tol:
            break

        if percent_in_interval - interval < 0:
            if prev_sign_positive:
                new_pred = p_pred + np.abs(p_pred - prev_p)
            else:
                new_pred = p_pred + np.abs(p_pred - prev_p) / 2
            prev_sign_positive = True
        else:
            if prev_sign_positive:
                new_pred = p_pred - np.abs(p_pred - prev_p) / 2
            else:
                new_pred = p_pred - np.abs(p_pred - prev_p)
            prev_sign_positive = False
        prev_p = p_pred
        p_pred = new_pred

    return p_pred
