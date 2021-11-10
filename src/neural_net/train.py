#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Module imports
import numpy as np
import torch
from torch import nn
import tqdm
import h5py
from loguru import logger

# Defines the Neural network class
class NeuralNetwork(nn.Module):
    """ Defines the neural network class

    Attributes:
        in_features (int) : Number of input features.
        out_features (int, optional) : Number of output features.
        hidden_size (int, optional) : Number of nodes per hidden layer.
            Defaults to 512.
        hidden_layers (int, optional) : Number of hidden layers.
            Defaults to 5.
        p (float, optional) : Drop out probability applied to each hidden layer.
            Expected values are between 0 (no drop out) and 1 (drops every node).
            Defaults to 0.
    """
    def __init__(
        self, in_features, out_features=1, hidden_size=512, hidden_layers=5, p=0
    ):
        super(NeuralNetwork, self).__init__()
        self.flatten = nn.Flatten()

        # Initial layer
        layers = [nn.Linear(in_features, hidden_size), nn.ReLU()]

        # Hidden layers
        for i in range(hidden_layers):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=p))

        # Output layer
        layers.append(nn.Linear(hidden_size, out_features))

        self.linear_relu_stack = nn.Sequential(*layers)

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


def split_data(data, labels, split_frac=None, seed=0):
    """Splits the data (and headers) according to the split fraction

    Args:
        data (torch tensor) : A numpy array of the training data to split
        labels (ndarray) : A numpy array of labels.
        split_frac (ndarray, optional) : A numpy array of the split fractions in the order:
            [training, cross validation, test].
            If None, defaults to [0.8, 0.1, 0.1].
            Defaults to None.
        seed (int) : A seed for the torch random split.
            Defaults to 0.

    Returns
        X, Y (torch tensor) : A pytorch tensor of the split data.
    """

    if not np.any(split_frac):
        split_frac = np.array([0.8, 0.1, 0.1])
    else:
        split_frac = np.array(split_frac)

    # Initialises random seed
    torch.manual_seed(seed)

    # Gets the split sizes
    split_sizes = split_frac * data.shape[0]
    split_sizes = split_sizes.astype(np.int32)
    split_sizes[2] = data.shape[0] - split_sizes[0] - split_sizes[1]

    # Splits the labels
    labels = labels[torch.randperm(len(labels))]
    Y_train = labels[: split_sizes[0]]
    Y_cv = labels[split_sizes[0] : split_sizes[0] + split_sizes[1]]
    Y_test = labels[split_sizes[0] + split_sizes[1] :]

    # Splits the data
    X_train = data[: split_sizes[0], :]
    X_cv = data[split_sizes[0] : split_sizes[0] + split_sizes[1], :]
    X_test = data[split_sizes[0] + split_sizes[1] :, :]

    logger.debug(
        f"Samples in training set {split_sizes[0]}\n"
        f"Samples in cv set {split_sizes[1]}\n"
        f"Samples in test set {split_sizes[2]}\n"
    )

    X = (X_train, X_cv, X_test)
    Y = (Y_train, Y_cv, Y_test)

    return X, Y


def train_model(
    X,
    Y,
    criterion=nn.MSELoss(),
    lr=0.01,
    epochs=100000,
    hidden_size=36,
    hidden_layers=3,
    p=0.2,
    tol=1e-4,
):
    """Trains the neural network model

    Args:
        X (torch tensor) : Input feature matrix.
        Y (torch tensor) : Correct labels.
        criterion (torch loss object, optional) : The loss criterion.
            Defaults to torch.nn.CrossEntropyLoss()
        lr (float, optional) : The learning rate. Defaults to 0.01
        epochs (int, optional) : The number of epochs to train the model.
            Defaults to 100,000.
        hidden_size (int, optional) : Number of neurons in each hidden layer. Defaults to 36.
        hidden_layers (int, optional) : Number of hidden layers. Defaults to 3.
        p (float, optional) : The dropout probability for each hidden layer.
        tol (float, optional) : Tolerance for minimum loss function. Defaults to 1e-4.
    Returns:
        model (torch nn model) : the final trained model.
    """

    X, Y = X.float(), Y.float()

    # Checks if cuda is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Initialises model
    in_features = X.shape[1]
    out_features = 1
    logger.debug(
        "Initialising a regression model with {} input features.",
        in_features,
    )
    model = NeuralNetwork(
        in_features=in_features,
        out_features=out_features,
        hidden_size=hidden_size,
        hidden_layers=hidden_layers,
        p=p,
    ).to(device)
    logger.info("Model initialised:\n{}", model)

    # Initialises optimiser
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr)

    loss = 0
    running_loss = 0
    update_loss_freq = 100

    print("Training model...")
    t = tqdm.trange(epochs, desc=f"Calculating loss...")
    for i in t:

        optimiser.zero_grad()
        output = model(X)
        loss = criterion(output, Y)
        loss.backward()
        optimiser.step()

        running_loss += loss.item()
        if i % update_loss_freq == update_loss_freq - 1:
            loss = running_loss / update_loss_freq
            t.set_description(f"Loss: {loss:.4f} ")
            t.refresh()
            running_loss = 0
            if loss < tol:
                break

    print(f"Finished training with loss: {loss}")

    return model


# Function for testing the model
def test_model(model, X_test, Y_test):
    """Function for testing the model

    Args:
        model (torch nn model) : Trained torch nn model
        X_test (torch tensor) : Input feature matrix of the test samples
        Y_test (torch tensor) : Vector of the correct labels for the test samples

    Returns:
        test_score (float) : Test score for the test examples
    """

    logger.debug(f"Testing model...")
    X_test, Y_test = X_test.float(), Y_test.float()

    with torch.no_grad():
        outputs = model(X_test)
        score = torch.abs(outputs - Y_test)
        score[Y_test != 0] /= torch.abs(Y_test[Y_test != 0])
        score = 1 - score.mean().item()

    logger.info(f"Model accuracy: {100 * score:.4f}%")
    return score
