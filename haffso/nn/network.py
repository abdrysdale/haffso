#! /usr/bin/env python
"""Defines the neural network classes"""

# Python Imports
import os
import sys
import collections
import logging

# Module imports
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from torch import nn
import tqdm
import h5py
import toml

# Local imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
import haffso

logger = logging.getLogger(__name__)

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


class TimeNet(nn.Module):
    """Defines the time series Feedforward neural network class"""

    def __init__(self, layers, **kwargs):
        """Class for time series Neural Network

        Args:
            layers (list) : A list of the size of each layer.

        Kwargs:
            activation (torch.nn activation function) : Module activation function.
                Defaults to torch.nn.ReLU
            device (str) : Device to store tensors. Defaults to "cpu".
        """

        super().__init__()
        self.dnn = DNN(layers, **kwargs)

    def forward(self, data, vessel, x, t):
        """Concatenates and performs a forward pass"""
        return self.dnn(torch.cat([data, vessel, x, t], dim=1))

    def predict(self, *args):
        """Prediction function"""
        self.dnn.eval()
        return self.forward(*args)


class CNNBlock(nn.Module):
    """Class for individual CNN blocks"""

    def __init__(
        self,
        in_ch,
        out_ch,
        dim=2,
        conv_kernel_size=3,
        conv_kwargs=None,
        activation=nn.ReLU(),
        apply_pooling=True,
        pool_kernel_size=3,
        pool_kwargs=None,
    ):
        """
        Args:
            in_ch (int) : Number of input channels.
            out_ch (int) : Output number of channels
            dim (int, optional) : Number of dimensions for the input data.
            conv_kernel_size (int, optional) : Size of the kernel.
                Defaults to 3.
            conv_kwargs (dict, optional) : Optional keyword arguments to be passed to the pytorch
                convolution function.
            activation (torch nn module) : Activation function. Defaults to nn.ReLU().
            apply_pooling (bool, optional) : If False, does not apply max pooling.
                Defaults to True.
            pool_kernel_size (int, optional) : Size of the max pooling kernel.
                Defaults to 3.
            pool_kwargs (dict, optional) : Optional keyword arguments to be passed to the pytorch
                max pooling function.
        """
        super().__init__()

        # Formats inputs
        if conv_kwargs is None:
            conv_kwargs = {}
        if pool_kwargs is None:
            pool_kwargs = {}
        self.apply_pooling = apply_pooling

        if dim == 2:
            conv = nn.Conv2d
            pool = nn.MaxPool2d
        elif dim == 1:
            conv = nn.Conv1d
            pool = nn.MaxPool1d
        else:
            logger.warning(f"{dim}D Convolutional Blocks are not supported.")
            raise NotImplementedError("Only 1D and 2D CNN blocks are supported.")

        # Sets up the blocks
        self.conv = conv(in_ch, out_ch, kernel_size=conv_kernel_size, **conv_kwargs)
        self.activation = activation
        self.pool = pool(pool_kernel_size, **pool_kwargs)

    def forward(self, x):
        if self.apply_pooling:
            return self.pool(self.activation(self.conv(x)))
        return self.activation(self.conv(x))


class MeshCNN(nn.Module):
    """Class for the 1D Mesh CNN"""

    def __init__(
        self,
        init_kernel_width=6,
        channels=(1, 4, 96, 256, 384),
        **kwargs,
    ):
        """
        Args:
            init_kernel_width (int, optional) : Width of the initial kernel.
                Defaults to 6.
            channels (tuple, optional) : List of channels sizes in MeshCNN.
                Defaults to (3, 64, 128, 265, 512, 1024).
        """
        super().__init__()

        # Gets the kernel size for the first block
        conv_kernel_size = kwargs.get("conv_kernel_size", 3)
        kwargs["pool_kernel_size"] = (kwargs.get("pool_kernel_size", 3), 1)

        # Resets kernel size for remaining blocks
        blocks = []
        for i in range(len(channels) - 1):
            if i == 0:
                kwargs["conv_kernel_size"] = (conv_kernel_size, init_kernel_width)

            blocks.append(CNNBlock(channels[i], channels[i + 1], dim=2, **kwargs))

            if i == 0:
                kwargs["conv_kernel_size"] = (conv_kernel_size, 1)

        self.blocks = nn.ModuleList(blocks)

    def _forward(self, x):
        block_outputs = []
        for block in self.blocks:
            x = block(x)
            block_outputs.append(x)
        return block_outputs

    def forward(self, x):
        return self._forward(x)[-1]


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

    def predict(self, data, vessel, x, t=None, use_numpy=False, **kwargs):
        """Evaluates the network

        Args:
            data (tensor) : Tensor of feature values.
            vessel (int) : Index of vessel.
            x (float) : Axial position along vessel in which to evaluate.
                0 for the start of the vessel and 1 for the end of the vessel.
            t (tensor) : Time axis to evaluate the Fourier series.
                If None, then will return Fourier coefficients.
                Defaults to None.
            use_numpy (bool) : If True, returns results as a numpy array, else returns a torch
                tensor. Defaults to False.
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

        if use_numpy:
            return pred_pres.detach().cpu().numpy()
        return pred_pres
