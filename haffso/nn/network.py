#! /usr/bin/env python
"""Defines the neural network classes"""

# Python Imports
import os
import sys
import collections

# Module imports
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from torch import nn
import tqdm
import h5py
import toml
from loguru import logger

# Local imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
import haffso

## Defines a deep neural network block
class DNN(torch.nn.Module):
    """Basic deep neural network class"""

    def __init__(self, layers, **kwargs):
        """Deep Neural Network Class

        Args:
            layers (list) : A list of the size of each layer.

        Kwargs:
            activation (torch.nn activation function) : Module activation function.
                Defaults to torch.nn.ReLU
            device (str) : Device to store tensors. Defaults to "cpu".
            mid (tensor) : Vector of feature mid point values (used for scaling).
                Defaults to 0.
            range (tensor) : Vector of feature ranges (used for scaling).
                Defaults to 1.
        """
        super().__init__()

        # Keyword arguments
        self.activation = kwargs.get("activation", torch.nn.ReLU)
        device = kwargs.get("device", "cpu")
        self.mid = kwargs.get("mid", 0)
        self.range = kwargs.get("range", 1)

        # Parameters
        self.depth = len(layers) - 1

        # Set up network layers
        layer_list = []
        for i in range(self.depth - 1):
            layer_list.append((f"layer_{i}", torch.nn.Linear(layers[i], layers[i + 1])))
            layer_list.append((f"activation_{i}", self.activation()))

        layer_list.append(
            (f"layer_{self.depth - 1}", torch.nn.Linear(layers[-2], layers[-1]))
        )
        layer_dict = collections.OrderedDict(layer_list)

        self.layers = torch.nn.Sequential(layer_dict)

        # Transfers model to device
        self.to(device)

        # Checks mids and ranges are the correct format
        if isinstance(self.mid, tuple) or isinstance(self.mid, list):
            self.mid = torch.tensor(self.mid).float().to(device)
        if isinstance(self.range, tuple) or isinstance(self.range, list):
            self.range = torch.tensor(self.range).float().to(device)

        # Checks for dividing by zero errors
        if not isinstance(self.range, int) and not isinstance(self.range, float):
            self.range[self.range == 0] = 1

    def scale_input(self, x):
        """Scales the input

        x_scaled = (x - mid) / range
        """
        return (x - self.mid) / self.range

    def forward(self, x):
        """Performs one forward pass"""
        out = self.layers(self.scale_input(x))
        return out


class FFNN(nn.Module):
    """Defines the Feedforward neural network class

    Attributes:
        no_features (int) : Number of input features.
        out_features (int, optional) : Number of output features.
        hidden_size (int, optional) : Number of nodes per hidden layer.
            If None, linearly decreases hidden layer size from in_features to out_features.
            Defaults to 512.
        hidden_layers (int, optional) : Number of hidden layers.
            Defaults to 5.
        p (float, optional) : Drop out probability applied to each hidden layer.
            Expected values are between 0 (no drop out) and 1 (drops every node).
            Defaults to 0.
    """

    def __init__(self, **kwargs):
        in_features = kwargs.get("no_features", 128)
        out_features = kwargs.get("out_features", 1)
        hidden_size = kwargs.get("hidden_size", None)
        hidden_layers = kwargs.get("hidden_layers", 1)
        dropout_prob = kwargs.get("dropout_prob", 0)

        super().__init__()
        self.flatten = nn.Flatten()

        if hidden_size:
            # Initial layer
            layers = [nn.Linear(in_features, hidden_size), nn.ReLU()]

            # Hidden layers
            for i in range(hidden_layers):
                layers.append(nn.Linear(hidden_size, hidden_size))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(p=dropout_prob))

            # Output layer
            layers.append(nn.Linear(hidden_size, out_features))
        else:
            # Initial layer
            layers = [nn.Linear(in_features, in_features), nn.ReLU()]

            layer_diff = int((in_features - out_features) / hidden_layers)
            prev_layer_size = in_features
            for i in range(hidden_layers):
                layer_size = in_features - i * layer_diff
                layers.append(nn.Linear(prev_layer_size, layer_size))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(p=dropout_prob))
                prev_layer_size = layer_size

            # Output layer
            layers.append(nn.Linear(layer_size, out_features))

        self.linear_relu_stack = nn.Sequential(*layers)

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


class Block(nn.Module):
    """Class for individual blocks that contain perform relu(conv2(relu(conv1(x))))"""

    def __init__(self, in_ch, out_ch, kernel_size=3):
        """
        Args:
            in_ch (int) : Number of input channels.
            out_ch (int) : Output number of channels
            kernel_size (int, optional) : Size of the kernel.
                Defaults to 3.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=kernel_size)

    def forward(self, x):
        return self.relu(self.conv2(self.relu(self.conv1(x))))


class Encoder(nn.Module):
    def __init__(
        self,
        chs=(3, 64, 128, 256, 512, 1024),
        kernel_size=3,
        pool_size=2,
        pool_fn=nn.MaxPool2d,
    ):
        """Encoder module

        Args:
            chs (tuple, optional) : List of channels sizes in encoder.
                Defaults to (3, 64, 128, 265, 512, 1024).
            kernel_size (int, optional) : Size of the kernel.
                Defaults to 3.
            pool_size (int, optional) : Pooling size.
                Defaults to 2.
            pool_fn (torch pool function, optional) : Pooling function.
                Defaults to torch.nn.MaxPool2d
        """
        super().__init__()
        self.enc_blocks = nn.ModuleList(
            [Block(chs[i], chs[i + 1], kernel_size) for i in range(len(chs) - 1)]
        )
        self.pool = pool_fn(pool_size)

    def forward(self, x):
        ftrs = []
        for block in self.enc_blocks:
            x = block(x)
            x = self.pool(x)
            ftrs.append(x)
        return ftrs


class Encoder_FC(nn.Module):
    def __init__(
        self,
        in_dims,
        no_outputs=1,
        chs=(3, 64, 128, 256, 512, 1024),
        kernel_size=3,
        pool_size=2,
        pool_fn=nn.MaxPool2d,
        dense_sizes=None,
        dropout_prob=0.2,
    ):
        """Neural Network that includes encoder plus a fully connected layer

        Args:
            in_dims (list) : The input dimensions of the data passed to the NeuralNet.
            no_outputs (int, optional) : The number of outputs.
                Defaults to 1.
            chs (tuple, optional) : List of channels sizes in encoder.
                Defaults to (3, 64, 128, 265, 512, 1024).
            kernel_size (int, optional) : Size of the kernel.
                Defaults to 3.
            pool_size (int, optional) : Pooling size.
                Defaults to 2.
            pool_fn (torch pool function, optional) : Pooling function.
                Defaults to torch.nn.MaxPool2d
            dense_sizes (list, optional) : Sizes of the dense layers.
                If None, just creates a single dense layer connecting the CNN to the output.
                Defaults to None.
            dropout_prob (float, optional) : The dropout probability of the dense layers.
                Defaults to 0.2.
        """
        super().__init__()
        self.encoder = Encoder(
            chs=chs,
            kernel_size=kernel_size,
            pool_size=pool_size,
            pool_fn=pool_fn,
        )
        self.flatten = nn.Flatten()
        self.relu = nn.ReLU()

        # Sets up the dense layers
        in_features = np.prod(
            self.encoder(torch.randn(1, 1, in_dims[0], in_dims[1]))[-1].shape
        )
        dense_layers = []
        prev_size = in_features
        if not isinstance(dense_sizes, type(None)):
            for size in dense_sizes:
                dense_layers.append(nn.Linear(prev_size, size))
                dense_layers.append(nn.ReLU())
                dense_layers.append(nn.Dropout(p=dropout_prob))
                prev_size = size
        dense_layers.append(nn.Linear(prev_size, no_outputs))
        self.dense_layers = nn.Sequential(*dense_layers)

    def forward(self, x):
        x = self.encoder(x)[-1]
        x = self.flatten(x)
        x = self.dense_layers(x)
        return x


# Fourier Neural Network class
class FourierNet(torch.nn.Module):
    """Fourier Neural Network Class"""

    def __init__(
        self,
        layers,
        use_basis_in_training=False,
        output_mid=0,
        output_range=1,
        **kwargs,
    ):
        """Class for Fourier Neural Network

        Args:
            layers (list) : A list of the size of each layer.
            use_basis_in_training (bool, optional) : Whether to uses the basis function during
                training. Defaults to False.
            output_mid (tensor) : Midpoint of standardised output - used for rescaling predictions.
                Defaults to 0.
            output_range (tensor) : Range of standardised output - used for rescaling predictions.
                Default 1.

        Kwargs:
            activation (torch.nn activation function) : Module activation function.
                Defaults to torch.nn.ReLU
            device (str) : Device to store tensors. Defaults to "cpu".
            mid (tensor) : Vector of feature mid point values (used for scaling).
                Defaults to 0.
            range (tensor) : Vector of feature ranges (used for scaling).
                Defaults to 1.
        """
        super().__init__()

        self.dnn = DNN(layers, **kwargs)
        self.basis = haffso.basis.fourier

        self.use_basis_in_training = use_basis_in_training

        if not isinstance(output_mid, torch.Tensor):
            output_mid = torch.tensor(output_mid)
        if not isinstance(output_range, torch.Tensor):
            output_range = torch.tensor(output_range)
        self.output_mid = output_mid
        self.output_range = output_range

    def scale_output(self, output, output_mid=None, output_range=None):
        """Scales the output for predictions

        Args:
            output_mid (tensor) : Midpoint of standardised output - used for rescaling predictions.
                Defaults to 0.
            output_range (tensor) : Range of standardised output - used for rescaling predictions.
                Default 1.
        """

        if output_mid is None:
            output_mid = self.output_mid
        if output_range is None:
            output_range = self.output_range

        return output_range * output + output_mid

    def forward(self, *args):
        """Defines a fowrard pass"""
        if self.use_basis_in_training:
            return self.basis_forward(*args)
        return self.dnn_forward(*args)

    def dnn_forward(self, data, vessel, x):
        """Returns a forward pass of the DNN block"""
        return self.dnn(torch.cat([data, vessel, x], dim=1))

    def basis_forward(self, data, vessel, x, t):
        """Forward pass including basis function predictions"""
        return self.basis(self.dnn_forward(data, vessel, x)[0], t)

    def predict(self, data, vessel, x, t=None, **kwargs):
        """Evaluates the network

        Args:
            data (tensor) : Tensor of feature values.
            vessel (int) : Index of vessel.
            x (float) : Axial position along vessel in which to evaluate.
                0 for the start of the vessel and 1 for the end of the vessel.
            t (tensor) : Time axis to evaluate the Fourier series.
                If None, then will return Fourier coefficients.
                Defaults to None.
            **output_mid (tensor) : Midpoint of standardised output - used for rescaling
                predictions.  Defaults to 0.
            **output_range (tensor) : Range of standardised output - used for rescaling predictions.
                Default 1.

        Returns:
            ves_pres (tensor) : Vessel pressure at position x evaluated at t.
        """
        self.dnn.eval()

        def _format_dims(args):
            rtn_args = []
            for arg in args:
                if len(arg.size()) <= 1:
                    rtn_args.append(arg.unsqueeze(0))
                else:
                    rtn_args.append(arg)
            return rtn_args

        data, vessel, x = _format_dims((data, vessel, x))

        # Converts objects to tensors of the correct format
        pred_data = data.clone().requires_grad_().float()
        pred_vessel = vessel.clone().requires_grad_().float()
        pred_x = x.clone().requires_grad_().float()

        # Gets the forward pass
        if not isinstance(t, type(None)):
            pred_t = t.clone().requires_grad_().float()

            if self.use_basis_in_training:
                pred_pres = self.scale_output(
                    self.basis_forward(pred_data, pred_vessel, pred_x, pred_t),
                    **kwargs,
                )
            else:
                pred_pres = self.basis(
                    self.scale_output(
                        self.dnn_forward(pred_data, pred_vessel, pred_x),
                        **kwargs,
                    )[0],
                    pred_t,
                )

        else:  # Returns just the Fourier coefficients
            pred_pres = self.dnn_forward(pred_data, pred_vessel, pred_x)
            if not self.use_basis_in_training:
                pred_pres = self.scale_output(pred_pres, **kwargs)

        return pred_pres.detach().cpu().numpy()
