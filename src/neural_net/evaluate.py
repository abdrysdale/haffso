#! /usr/bin/env python
""" Compares the model results with the physics simulation"""

# Module imports
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch
from loguru import logger
from captum.attr import IntegratedGradients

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

    # Gets the default arguments
    criterion = kwargs.get("criterion", torch.nn.MSELoss())

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    scores = []
    with torch.no_grad():
        for _, (X, Y) in enumerate(dataloader):  # pylint: disable=invalid-name

            # Transfers to device (hopefully GPU)
            local_batch = X.float().to(device)
            local_labels = Y.float().to(device)

            outputs = model(local_batch)
            loss = criterion(outputs, local_labels)
            score = np.abs(loss.item() / local_labels.mean().cpu())
            scores.append(score)

    final_score = np.mean(scores)

    logger.info(f"Model accuracy: {100 * final_score:.4f}%")
    return final_score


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

    logger.debug("Explaining model...")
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
