#! /usr/bin/env python
"""Defines the neural network classes"""

# Python Imports
import os
import sys
import collections
import logging
from math import ceil
import types

# Module imports
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import tqdm
import h5py
import toml

# Local imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
import haffso

logger = logging.getLogger(__name__)


def get_act_str(activation):
    """Returns the activation function string to be passed to calculate gain

    Args:
        activation (function) : The activation function.

    Returns:
        return_val (str) : Either "leaky_relu", "relu", "tanh", "selu" or "linear".
    """
    act = str(activation).lower()
    if "leaky" in act:
        return "leaky_relu"
    if "relu" in act:
        return "relu"
    if "tanh" in act:
        return "tanh"
    if "selu" in act:
        return "selu"
    return "linear"


class WeightedSum(nn.Module):
    """Performs a weighted sum of multiple vectors"""

    def __init__(self, N=2):
        """

        Args:
            N (int) : Number of vector to include in the weighted sum
        """
        super().__init__()
        self.weights = nn.Parameter(torch.randn(N))

    def forward(self, *args):
        weighted_inputs = self.weights * torch.stack(args, dim=-1)
        wsum = torch.sum(weighted_inputs, dim=-1)
        return wsum


class GCN(nn.Module):
    """Simple GCN layer based off of https://arxiv.org/abs/1609.02907"""

    def __init__(
        self,
        in_features,
        out_features,
        dropout=float(0),
        activation=None,
        nonlinearity=None,
        device=None,
    ):
        """Returns a GCN layer

        Args:
            in_features (int) : Number of input features.
            out_features (int) : Number of output features.
            dropout (float, optional) : Dropout value between 0 and 1. Defaults to 0.
            activation (function, optional) : Activation function.
                If None, no activation function is used.
                Defaults to None.
            nonlinearity (str, optional) : The nonlinearity of the activation function.
                For more details see:
                https://pytorch.org/docs/stable/nn.init.html#torch.nn.init.calculate_gain
                as the nonlinearity is passed directly to calculate_gain()
                If None, will determine the activation automatically.
                Defaults to None.
        """
        super().__init__()

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.in_features = in_features
        self.out_features = out_features
        self.act = activation if activation is not None else lambda x: x
        self.dropout = dropout

        if self.device == "cpu":
            self.weight = nn.parameter.Parameter(
                torch.FloatTensor(in_features, out_features)
            )
        else:
            self.weight = nn.parameter.Parameter(
                torch.cuda.FloatTensor(in_features, out_features)
            )
        if nonlinearity is None:
            nonlinearity = get_act_str(self.act)
        self.reset_parameters(nonlinearity=nonlinearity)

    def reset_parameters(self, nonlinearity="linear"):
        nn.init.xavier_uniform_(self.weight, nn.init.calculate_gain(nonlinearity))

    def forward(self, feat, adj):
        """Forward pass of the graph convolutional network

        .. math::
                        H^{l + 1} =
                                \sigma \big(
                                        \tilde{D}^{-\frac{1}{2}}
                                        \tilde{A}
                                        \tilde{D}^{-\frac{1}{2}}
                                        H^{(l)}
                                        W^{(l)}
                                \big)
        Args:
            feat (torch.tensor) : Feature matrix, denoted :math:`H^{(l)})`, in the paper.
            adj (torch.tensor) : :math:`D^{-1/2} A D^{-1/2}`. Where A is the adjacency matrix
                with added self connections and D is the degree matrix of A.
        """
        feat = F.dropout(feat, self.dropout, self.training)
        support = torch.matmul(feat, self.weight)
        return self.act(torch.matmul(adj, support))

    def __str__(self):
        return f"{self.__class__.__name__} ({self.in_features} -> {self.out_features})"

    def __repr__(self):
        return str(self)


class GraphConv(nn.Module):
    """Simple graph convolution module"""

    def __init__(
        self,
        in_features,
        out_features,
        nonlinearity="linear",
        device=None,
    ):
        """Performs a graph convolution

        Args:
            in_features (int) : Number of input features.
            out_features (int) : Number of output features.
            nonlinearity (str, optional) : Non-linearity for weight initialisation.
            device (str, optional) : Device to use for Pytorch. Defaults to "cpu"
                if no CUDA is present, else "cuda:0".
        """
        super().__init__()

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if self.device == "cpu":
            self.weight = nn.parameter.Parameter(
                torch.FloatTensor(in_features, out_features)
            )
        else:
            self.weight = nn.parameter.Parameter(
                torch.cuda.FloatTensor(in_features, out_features)
            )
        self.reset_parameters(nonlinearity=nonlinearity)

    def reset_parameters(self, nonlinearity="linear"):
        nn.init.xavier_uniform_(self.weight, nn.init.calculate_gain(nonlinearity))

    def forward(self, feat, adj):
        """Forward pass of the graph convolutional network

        .. math::
                        H^{l + 1} =
                                \sigma \big(
                                        \tilde{D}^{-\frac{1}{2}}
                                        \tilde{A}
                                        \tilde{D}^{-\frac{1}{2}}
                                        H^{(l)}
                                        W^{(l)}
                                \big)

        Args:
            feat (torch.tensor) : Feature matrix, denoted :math:`H^{(l)})`, in the paper.
            adj (torch.tensor) : :math:`D^{-1/2} A D^{-1/2}`. Where A is the adjacency matrix
                with added self connections and D is the degree matrix of A.
        """
        support = torch.matmul(feat, self.weight)
        return torch.matmul(adj, support)


class GCNBlock(nn.Module):
    """Simple block of GCNs"""

    def __init__(
        self,
        in_features,
        hidden_sizes,
        out_features,
        dropout=float(0),
        activation=None,
        nonlinearity=None,
        conv_only=False,
        device=None,
    ):
        """Returns a GCN Block layer

        Args:
            in_features (int) : Number of input features.
            hidden_sizes (list) : List of hidden sizes.
            out_features (int) : Number of output features.
            dropout (float, optional) : Dropout value between 0 and 1. Defaults to 0.
            activation (function, optional) : Activation function.
                If None, no activation function is used.
                Defaults to None.
            nonlinearity (str, optional) : The nonlinearity of the activation function.
                For more details see:
                https://pytorch.org/docs/stable/nn.init.html#torch.nn.init.calculate_gain
                as the nonlinearity is passed directly to calculate_gain()
                If None, will determine the activation automatically.
                Defaults to None.
            conv_only (bool, optional) : If True, will not perform batch normalisation or
                activation on the last convolutional layer. Defaults to False.
            device (str, optional) : Device to use for Pytorch. Defaults to "cuda:0" if
                available, else will use "cpu".
        """
        super().__init__()

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.in_features = in_features
        self.hidden_sizes = hidden_sizes
        self.out_features = out_features
        self.act = activation if activation is not None else lambda x: x
        self.dropout = dropout
        self.conv_only = conv_only

        nl = get_act_str(self.act)
        self.gcns, self.batch_norms = nn.ModuleList(), nn.ModuleList()
        for idx, hidden_size in enumerate(hidden_sizes):
            if idx == 0:
                self.gcns.append(
                    GraphConv(
                        in_features,
                        hidden_size,
                        nonlinearity=nl,
                        device=self.device,
                    )
                )
            else:
                self.gcns.append(
                    GraphConv(
                        hidden_sizes[idx - 1],
                        hidden_size,
                        nonlinearity=nl,
                        device=self.device,
                    )
                )
            self.batch_norms.append(nn.BatchNorm1d(hidden_size, device=self.device))
        self.gcns.append(
            GraphConv(
                hidden_sizes[-1],
                out_features,
                nonlinearity=nl,
                device=self.device,
            )
        )
        if not self.conv_only:
            self.batch_norms.append(nn.BatchNorm1d(out_features, device=self.device))

    def forward(self, feat, adj):
        """Forward pass of the graph convolutional network

        .. math::
                        H^{l + 1} =
                                \sigma \big(
                                        \tilde{D}^{-\frac{1}{2}}
                                        \tilde{A}
                                        \tilde{D}^{-\frac{1}{2}}
                                        H^{(l)}
                                        W^{(l)}
                                \big)

        Args:
            feat (torch.tensor) : Feature matrix, denoted :math:`H^{(l)})`, in the paper.
            adj (torch.tensor) : :math:`D^{-1/2} A D^{-1/2}`. Where A is the adjacency matrix
                with added self connections and D is the degree matrix of A.
        """

        h = [feat]  # Latent space
        for idx, (gcn, batch_norm) in enumerate(zip(self.gcns, self.batch_norms)):
            # Dropout
            h.append(F.dropout(h[-1], self.dropout, self.training))

            # Graph Convolution
            h.append(gcn(h[-1], adj))

            # Batch norm
            if len(h[-1].shape) > 2:
                h.append(batch_norm(h[-1].transpose(1, -1)).transpose(1, -1))
            else:
                h.append(batch_norm(h[-1]))

            # Activation
            h.append(self.act(h[-1]))

        if len(self.gcns) > len(self.batch_norms):
            h.append(self.gcns[-1](h[-1], adj))

        return h[-1]

    def __str__(self):
        h_str = [f"{hs} ->" for hs in self.hidden_sizes]
        return f"{self.__class__.__name__} ({self.in_features} -> {h_str} {self.out_features})"

    def __repr__(self):
        return str(self)


class StackedGCNBlocks(nn.ModuleList):
    """Stacks a block of GCN nets together."""

    def __init__(self, *args, connection=None, device=None, **kwargs):
        """Stack GCN Blocks together.

        Args:
            connection (str, optional) : The type of conenction to use for the residual blocks.
                With can either be 'in2all', where the feature matrix is add the input of all
                convolutional blocks; 'all2end' where the the output of each block is added to the
                input of the final block; 'all2all' where the output of each block is added to the
                input of all deeper blocks. If connection is anything else, then the output of a
                block is added to the input for a block before being passed to a deeper block.
                Defaults to None.
        """
        super().__init__(*args, **kwargs)

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.connection = connection
        if connection not in {"in2all", "all2end", None, False, "all2all", "default"}:
            logger.error(f"Connection type {connection} is not recognised.")
            raise NotImplementedError("Unrecognised connection type")

    def forward(
        self,
        feat,
        adj,
        gates=None,
        wsum=None,
        feat_wk=None,
        terminal_idx=None,
        debug=False,
    ):
        """Forward pass through all the modules."""

        def _match_tensor_size(m1, m2):
            # Reduces the size of the (latent space) feature matrix
            if debug:
                logger.debug(f"Matching tensors {m1.shape} & {m2.shape}")
            if m1.shape != m2.shape:
                scale = m1.shape[-1] / m2.shape[-1]
                ch_list = list(range(0, m1.shape[-1], ceil(scale)))
                offset = 1
                while len(ch_list) < m2.shape[-1]:
                    ch_list_offset = list(range(offset, m1.shape[-1], ceil(scale)))
                    ch_list += ch_list_offset[: m2.shape[-1] - len(ch_list)]
                    offset += 1
                ch_list.sort()
                ch_list = torch.tensor(ch_list, device=self.device)

                if len(m1.shape) == 2:
                    return m1[:, ch_list]
                if len(m1.shape) == 3:
                    return m1[:, :, ch_list]
                else:
                    return m1[:, :, :, ch_list]
            return m1

        h = [feat]
        out = []

        for idx, module in enumerate(self[:-1]):
            if (
                gates is not None
                and wsum is not None
                and feat_wk is not None
                and terminal_idx is not None
            ):
                for i, g in enumerate(gates[idx]):
                    if debug:
                        logger.debug(f"Passing through gate {i}: {g}")
                    if len(gates[idx]) == 1:
                        wk_out = g(feat_wk[:, terminal_idx, :])
                        if debug:
                            logger.debug(
                                "Passed through gate, summing ...\n"
                                f"{wk_out.shape} + {h[-1][:, terminal_idx, :].shape}"
                            )
                        weighted_sum = wsum[idx][0](
                            wk_out, h[-1][:, terminal_idx, :]
                        )
                        h[-1][:, terminal_idx, :] = (
                            h[-1][:, terminal_idx, :] + weighted_sum
                        )
                    else:
                        wk_out_i = g(feat_wk[:, [terminal_idx[i]], :])[:, 0, :]
                        if debug:
                            logger.debug("Passed through gate, summing ... ")
                        h[-1][:, terminal_idx[i], :] = h[-1][
                            :, terminal_idx[i], :
                        ] + wsum[idx][i](wk_out_i, h[-1][:, terminal_idx[i], :])

            if debug:
                logger.debug(f"Passing the GCN block {idx}")
            out.append(module(h[-1], adj))

            if debug:
                logger.debug("Matching tensor sizes")
            h_last = _match_tensor_size(h[-1], out[-1])

            if debug:
                logger.debug("Apply connections.")
            if idx != 0:
                if self.connection == "in2all":
                    h_init = _match_tensor_size(h[0], out[-1])
                    h.append(h_last + out[-1] + h_init)
                elif self.connection == "all2all":
                    h_init = _match_tensor_size(h[0], out[-1])
                    out_all = torch.zeros_like(out[-1], device=self.device)
                    for o in out:
                        out_all += _match_tensor_size(o, out_all)
                    h.append(h_init + out_all)
                else:
                    h.append(h_last + out[-1])
            else:
                h.append(h_last + out[-1])
        if self.connection == "all2end":
            out_all = torch.zeros_like(out[-1], device=self.device)
            for o in out:
                out_all += _match_tensor_size(o, out_all)
            h.append(self[-1](out_all + h_init, adj))
        else:
            h.append(self[-1](h[-1], adj))
        return h[-1]


def GRESNetWrapper(sep="__", **kwargs):
    kwargs = {k.split(sep)[-1]: kwargs[k] for k in list(kwargs.keys())}
    kwargs.pop("input_size")
    channels = kwargs.pop("channels")
    if not isinstance(kwargs["activation"], types.FunctionType):
        kwargs["activation"] = kwargs["activation"]()
    if kwargs.get("vessel_lin", None) is not None:
        if kwargs["vessel_lin"] % kwargs["lin_fin"] != 0:
            logger.warning(
                "vessel_lin % lin_fin should equal 0 but got "
                f"{kwargs['vessel_lin']} % {kwargs['lin_fin']}"
                f" = {kwargs['vessel_lin'] % kwargs['lin_fin']}"
                f"Changing vessel_lin to be {kwargs['lin_fin'] * 77}."
            )
        kwargs["vessel_lin"] = 77 * kwargs["lin_fin"]

    return GRESNet(channels, **kwargs)


class GRESNet(nn.Module):
    """Residual Graph Convolutional Neural Network"""

    def __init__(
        self,
        channels,
        lin_init=None,
        lin_fin=None,
        vessel=None,
        vessel_lin=None,
        connection=None,
        linear_dropout=False,
        device=None,
        global_layers=None,
        num_gates=0,
        terminal_features=2,
        **kwargs,
    ):
        """Residual Graph Convolutional Neural Network

        Args:
            channels (list) : A list of lists for each blocks channel sizes.
            lin_init (int, optional) : Size of initial linear layer. If None, will not have a
                linear layer before the convolutional network.
                If lin_init is a list, will create a linear network before the
                convolutional network. Defaults to None.
            lin_fin (int, optional) : Size of final linear layer. If None, will not have a
                linear layer after the convolutional network.
                If lin_fin is a list, will create a linear network after the convolutional
                network. Defaults to None.
            vessel (int, optional) : The index of the vessel.
                If None, will use all the vessels.
            vessel_lin (int, optional) : Whether to reduce the number of vessels to the
                number of target vessels with a linear layer. If None, or if vessel is None
                then no linear layer will be added. Else, vessel_lin must be the initial
                number of vessels.
                Defaults to None.
            connection (str, optional) : The type of conenction to use for the residual blocks.
                With can either be 'in2all', where the feature matrix is add the input of all
                convolutional blocks; 'all2end' where the the output of each block is added to the
                input of the final block; 'all2all' where the output of each block is added to the
                input of all deeper blocks. If connection is anything else, then the output of a
                block is added to the input for a block before being passed to a deeper block.
                Defaults to None.
            linear_dropout (bool, optional) : If True, applies dropout to the linear layers as well
                as the graph convolutional layers. Else just applies to the graph convolutional
                layers.
                Defaults to False.
            device (str, optional) : The device to use. If None will use "cuda:0" if
                        if cuda is available. Else will use "cpu".
            global_layers (list, optional) : If not None, will separate the global features
                into local and global. The local features will be passed through the GCN
                whereas the global features will be passed a fully connected network.
                global_layers determines the size of those layers.
                If global layers are used, the output of the global layers and the GCN
                will be concatenated and passed through a final FC layer.
            num_gates (int, optional) : If 0, no gating for the global features.
                If 1 uses gated fusion, if > 1 uses attension fusion and num_gates
                is excpeted to be the number of terminal vessels.
            terminal_features (int, optional) : Number of terminal features.
        """
        super().__init__()
        self.num_passes = 0

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        logger.debug(f"Model loaded on {self.device}")

        # Assemble the gated mechanism / attension fusion
        self.num_gates = num_gates
        if num_gates > 0:
            self.gates = nn.ModuleList()
            self.wsum = nn.ModuleList()
            for c in channels[:-1]:
                block_gates = nn.ModuleList()
                block_wsum = nn.ModuleList()
                for _ in range(num_gates):
                    block_gates.append(nn.Linear(terminal_features, c[0]))
                    block_wsum.append(WeightedSum())
                self.gates.append(block_gates)
                self.wsum.append(block_wsum)
        self.terminal_features = terminal_features

        # Dropout
        self.dropout = kwargs.get("dropout", float(0))
        self.use_dropout = False

        # Sets up scaling
        self.mid = kwargs.pop("mid", 0)
        self.range = kwargs.pop("range", 1)

        # Checks mids and ranges are the correct format
        self.mid = torch.tensor(self.mid).float().to(self.device)
        self.range = torch.tensor(self.range).float().to(self.device)
        self.range[self.range == 0] = 1

        # Linear layers
        self.lin_init = lin_init
        self.lin_fin = lin_fin
        self.layers = nn.ModuleList()
        for l, lin in enumerate([lin_init, lin_fin]):
            if isinstance(lin, int):
                if l == 0:
                    self.layers.append(
                        nn.Linear(lin, channels[0][0], device=self.device)
                    )
                else:
                    if global_layers is not None:
                        logger.critical(
                            "If using global layers, lin_fin must be a list"
                            f" but got {lin}"
                        )
                        raise TypeError("lin_fin cannot be an int with global_layers")
                    self.layers.append(
                        nn.Linear(channels[-1][-1], lin, device=self.device)
                    )
            elif isinstance(lin, list):
                layers = [
                    nn.Linear(lin[i], lin[i + 1], device=self.device)
                    for i in range(len(lin) - 1)
                ]
                self.layers.append(nn.Sequential(*layers))
            elif lin is None:
                self.layers.append(nn.Identity())
            else:
                logger.critical(
                    f"Unrecognised layer argument type: {lin}" f"(type = {type(lin)})"
                )
                raise TypeError("Expected layer size type to be int, list or None")
            if linear_dropout and self.dropout > 0:
                layers = [[layer, nn.Dropout(p=self.dropout)] for layer in layers]
                self.layers = [item for row in layers for item in row]

        # Convolutional blocks
        blocks = []
        for idx, c in enumerate(channels):
            if idx == len(channels) - 1:
                blocks.append(
                    GCNBlock(
                        c[0],
                        c[1:-1],
                        c[-1],
                        conv_only=True,
                        device=self.device,
                        **kwargs,
                    )
                )
            else:
                blocks.append(
                    GCNBlock(
                        c[0],
                        c[1:-1],
                        c[-1],
                        device=self.device,
                        **kwargs,
                    )
                )
        self.blocks = StackedGCNBlocks(
            blocks,
            connection=connection,
            device=self.device,
        )

        # Uses the global layers
        # inspired by: https://doi.org/10.1109/MDM.2019.00-52
        if global_layers is not None:
            self.global_layers = nn.Sequential(
                *[
                    nn.Linear(l, global_layers[i + 1], device=self.device)
                    for i, l in enumerate(global_layers[:-1])
                ]
            )
            self.post_gcn_layer = nn.Linear(
                channels[-1][-1], channels[-1][-1], device=self.device
            )
            self.num_g_feats = global_layers[0]
        else:
            self.global_layers = None
            self.post_gcn_layer = None
            self.num_g_feats = None

        # Target vessel reduction
        self.vessel = vessel
        if vessel_lin is not None and vessel is not None:
            num_fin_vessels = 1 if not isinstance(vessel, list) else len(vessel)
            self.vessel_reduction_layer = nn.Sequential(
                nn.Flatten(),
                nn.Linear(vessel_lin, num_fin_vessels, device=self.device),
            )
        else:
            self.vessel_reduction_layer = lambda x: x[
                (slice(None),) * (len(x.shape) - 2) + (self.vessel, [0])
            ]

    def scale_input(self, x):
        """Scales the input

        x_scaled = (x - mid) / range
        """

        return (x - self.mid) / self.range

    def forward(self, feat, adj):
        """Forward pass for the Residual Graph Neural Network"""

        use_dropout = self.training or self.use_dropout

        feat = self.scale_input(feat)
        if self.num_passes < 1:
            logger.debug("Scaled inputs")

        # Splits the data into local and global if using a global layer
        if self.global_layers is not None:
            feat_g = feat[:, [0], -self.num_g_feats :]
            feat = feat[:, :, : -self.num_g_feats]

            global_out = feat_g
            for gl in self.global_layers:
                global_out = F.dropout(
                    gl(global_out),
                    self.dropout,
                    use_dropout,
                )

            global_out = (
                torch.zeros(
                    feat.shape[0],
                    feat.shape[1],
                    global_out.shape[2],
                    device=self.device,
                )
                + global_out
            )
            if self.num_passes < 1:
                logger.debug("Data gone through global layer")

        # Splits the local features into vessel and windkessel features
        if self.num_gates > 0:
            feat_wk = feat[:, :, -self.terminal_features :]
            feat = feat[:, :, : -self.terminal_features]

            terminal_idx = torch.where(feat_wk[0, :, 0] >= 0)[0]

        # Initial linear layer
        conv_out = self.layers[0](feat)
        if self.num_passes < 1:
            logger.debug("Data gone through initial FC layer")

        debug = True if self.num_passes < 1 else False
        if self.num_gates > 0:
            conv_out = self.blocks(
                conv_out,
                adj,
                gates=self.gates,
                wsum=self.wsum,
                feat_wk=feat_wk,
                terminal_idx=terminal_idx,
                debug=debug
            )
        else:
            conv_out = self.blocks(conv_out, adj, debug=debug)

        if self.num_passes < 1:
            logger.debug("Data gone through GCN blocks")

        if self.global_layers is not None:
            conv_out = self.post_gcn_layer(conv_out)
            conv_out = torch.concatenate((conv_out, global_out), axis=2)

            if self.num_passes < 1:
                logger.debug("Data gone through post GCN")

        # Final linear layer
        out = self.layers[1](F.dropout(conv_out, self.dropout, use_dropout))
        if self.num_passes < 1:
            logger.debug("Data gone through final linear layer")

        # Applies vessel reduction scheme (if necessary)
        self.num_passes += 1
        if self.vessel is not None:
            return self.vessel_reduction_layer(out)
        return out

    def set_dropout(self, val=None):
        """Enables/disables the use of dropout"""
        if val == 0:
            self.use_dropout = False
        elif val is not None:
            self.dropout = val
            self.use_dropout = True
        else:
            self.use_dropout = True
        return self.use_dropout

    def predict(self, *args):
        """Runs a forward pass in evaluation mode"""
        self.eval()
        return self.forward(*args)


def VGAEWrapper(**layer_dict):
    layers = [layer_dict.pop("layers__input_size"), *layer_dict.pop("layers__channels")]
    return VGAE(*layers, **layer_dict)


def VGAEWrapperBinary(**layer_dict):
    layers = [layer_dict.pop("layers__input_size"), *layer_dict.pop("layers__channels")]
    return VGAE(*layers, **layer_dict, decoder_act=torch.sigmoid)


class VGAE(nn.Module):
    """Variation Graph Auto-Encoder based off: https://arxiv.org/abs/1611.07308#"""

    def __init__(
        self,
        input_feat_dim,
        hidden_dim1,
        hidden_dim2,
        dropout=0,
        mode="auto",
        decoder_act=None,
        **kwargs,
    ):
        """Variational Graph Auto-Encoder

        Args:
            input_feat_dim (int) : The number of input features.
            hidden_dim1 (int) : The size of the first hidden layer.
            hidden_dim2 (int) : The size of the output hidden layer.
            dropout (float, optional) : The dropout of each layer between 0 and 1.
                Defaults to 0.
            mode (str, optional) : Whether to act as an auto-encoder ('auto'), encoder ('encode'),
                decoder ('decode') or return the hidden state ('hidden'). Defaults to 'auto'.
            decoder_act (function, optional) : The activation function for the decoder.
                Defaults to None.
        """
        super().__init__()
        self.gc1 = GCN(input_feat_dim, hidden_dim1, dropout, activation=F.relu)
        self.gc2 = GCN(hidden_dim1, hidden_dim2, dropout, activation=None)
        self.gc3 = GCN(hidden_dim1, hidden_dim2, dropout, activation=None)
        self.dc = InnerProductDecoder(dropout, activation=decoder_act)

        self.mode = mode

        self.batch_norm = nn.BatchNorm1d(input_feat_dim)

    def encode(self, x, adj):
        hidden1 = self.gc1(x, adj)
        return self.gc2(hidden1, adj), self.gc3(hidden1, adj)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)
        else:
            return mu

    def forward(self, x, adj):
        # Decodes
        if self.mode == "decode":
            return self.dc(self.reparameterize(x, adj))

        elif self.mode == "hidden":
            return self.gc1(x, adj)

        x = torch.swapdims(self.batch_norm(torch.swapdims(x, 1, 2)), 1, 2)
        mu, logvar = self.encode(x, adj)

        # Encodes
        if self.mode == "encode":
            return mu, logvar

        z = self.reparameterize(mu, logvar)
        return (self.dc(z), mu, logvar)

    def predict(self, *args):
        self.eval()
        return self.forward(*args)[0]


class InnerProductDecoder(nn.Module):
    """Decoder for using inner product for prediction."""

    def __init__(self, dropout, activation=None):
        """Inner Product Decoder

        Args:
            dropout (float) : Dropout probability between 0 and 1.
            activation (function, optional) : Activation function.
                If None, no activation function is used. Defaults to None.
        """
        super().__init__()
        self.dropout = dropout
        self.act = activation if activation is not None else lambda x: x

    def forward(self, z):
        z = F.dropout(z, self.dropout, training=self.training)
        adj = self.act(torch.matmul(z, torch.transpose(z, -2, -1)))
        return adj


def SparseGAEWrapper(**layer_dict):
    layers = [layer_dict.pop("layers__input_size"), *layer_dict.pop("layers__channels")]
    num_nodes = layer_dict.pop("layers__num_nodes")
    return SparseGAE(*layers, num_nodes, **layer_dict)


def SparseGAEWrapperBinary(**layer_dict):
    layers = [layer_dict.pop("layers__input_size"), *layer_dict.pop("layers__channels")]
    num_nodes = layer_dict.pop("layers__num_nodes")
    return SparseGAE(*layers, num_nodes, **layer_dict, decoder_act=torch.sigmoid)


class SparseGAE(nn.Module):
    """Graph Auto-Encoder based off: https://arxiv.org/abs/1611.07308#

    with a decoder from:
    https://proceedings.neurips.cc/paper/2019/hash/fd4771e85e1f916f239624486bff502d-Abstract.html
    """

    def __init__(
        self,
        input_feat_dim,
        hidden_dim1,
        hidden_dim2,
        input_dim,
        dropout=0,
        mode="auto",
        decoder_act=None,
        **kwargs,
    ):
        """Variational Graph Auto-Encoder

        Args:
            input_feat_dim (int) : The number of input features.
            hidden_dim1 (int) : The size of the first hidden layer.
            hidden_dim2 (int) : The size of the output hidden layer.
            input_dim (int) : The input dimension (number of nodes).
            dropout (float, optional) : The dropout of each layer between 0 and 1.
                Defaults to 0.
            mode (str, optional) : Whether to act as an auto-encoder ('auto'), encoder ('encode'),
                decoder ('decode') or return the hidden state ('hidden'). Defaults to 'auto'.
            decoder_act (function, optional) : The activation function for the decoder.
                Defaults to None.
        """
        super().__init__()
        self.gc1 = GCN(input_feat_dim, hidden_dim1, dropout, activation=F.relu)
        self.gc2 = GCN(hidden_dim1, hidden_dim2, dropout, activation=None)
        self.dc = BernoulliPoissonLinkDecoder(
            input_dim,
            dropout=dropout,
            activation=decoder_act,
        )

        self.mode = mode

        self.batch_norm = nn.BatchNorm1d(input_feat_dim)

    def encode(self, x, adj):
        hidden1 = self.gc1(x, adj)
        return self.gc2(hidden1, adj)

    def forward(self, x, adj):
        # Decodes
        if self.mode == "decode":
            return self.dc(self.reparameterize(x, adj))

        elif self.mode == "hidden":
            return self.gc1(x, adj)

        x = torch.swapdims(self.batch_norm(torch.swapdims(x, 1, 2)), 1, 2)
        z = self.encode(x, adj)

        # Encodes
        if self.mode == "encode":
            return z

        return self.dc(z)

    def predict(self, *args):
        self.eval()
        return self.forward(*args)


def SparseVGAEWrapper(**layer_dict):
    layers = [layer_dict.pop("layers__input_size"), *layer_dict.pop("layers__channels")]
    num_nodes = layer_dict.pop("layers__num_nodes")
    return SparseVGAE(*layers, num_nodes, **layer_dict)


def SparseVGAEWrapperBinary(**layer_dict):
    layers = [layer_dict.pop("layers__input_size"), *layer_dict.pop("layers__channels")]
    num_nodes = layer_dict.pop("layers__num_nodes")
    return SparseVGAE(*layers, num_nodes, **layer_dict, decoder_act=torch.sigmoid)


class SparseVGAE(nn.Module):
    """Variation Graph Auto-Encoder based off: https://arxiv.org/abs/1611.07308#

    with a decoder from:
    https://proceedings.neurips.cc/paper/2019/hash/fd4771e85e1f916f239624486bff502d-Abstract.html
    """

    def __init__(
        self,
        input_feat_dim,
        hidden_dim1,
        hidden_dim2,
        input_dim,
        dropout=0,
        mode="auto",
        decoder_act=None,
        **kwargs,
    ):
        """Variational Graph Auto-Encoder

        Args:
            input_feat_dim (int) : The number of input features.
            hidden_dim1 (int) : The size of the first hidden layer.
            hidden_dim2 (int) : The size of the output hidden layer.
            input_dim (int) : The input dimension (number of nodes).
            dropout (float, optional) : The dropout of each layer between 0 and 1.
                Defaults to 0.
            mode (str, optional) : Whether to act as an auto-encoder ('auto'), encoder ('encode'),
                decoder ('decode') or return the hidden state ('hidden'). Defaults to 'auto'.
            decoder_act (function, optional) : The decoder activation function. Defaults to None.
        """
        super().__init__()
        self.gc1 = GCN(input_feat_dim, hidden_dim1, dropout, activation=F.relu)
        self.gc2 = GCN(hidden_dim1, hidden_dim2, dropout, activation=None)
        self.gc3 = GCN(hidden_dim1, hidden_dim2, dropout, activation=None)
        self.dc = BernoulliPoissonLinkDecoder(
            input_dim,
            dropout=dropout,
            activation=decoder_act,
        )

        self.mode = mode

        self.batch_norm = nn.BatchNorm1d(input_feat_dim)

    def encode(self, x, adj):
        hidden1 = self.gc1(x, adj)
        return self.gc2(hidden1, adj), self.gc3(hidden1, adj)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)
        else:
            return mu

    def forward(self, x, adj):
        # Decodes
        if self.mode == "decode":
            return self.dc(self.reparameterize(x, adj))

        elif self.mode == "hidden":
            return self.gc1(x, adj)

        x = torch.swapdims(self.batch_norm(torch.swapdims(x, 1, 2)), 1, 2)
        mu, logvar = self.encode(x, adj)

        # Encodes
        if self.mode == "encode":
            return mu, logvar

        z = self.reparameterize(mu, logvar)
        return (self.dc(z), mu, logvar)

    def predict(self, *args):
        self.eval()
        return self.forward(*args)[0]


class BernoulliPoissonLinkDecoder(nn.Module):
    """Bernoulli-Poission Link Decoder as specified in:

    https://proceedings.neurips.cc/paper/2019/hash/fd4771e85e1f916f239624486bff502d-Abstract.html
    """

    def __init__(self, input_dim, dropout=0, activation=None):
        """Bernoulli-Poission link Decoder

        Args:
            input_dim (int) : The dimension of the input.
            dropout (float, optional) : Dropout probability between 0 and 1.
                Defaults to 0.
            activation (function, optional) : Activation function.
                If None, no activation function is used. Defaults to None.

        """
        super().__init__()

        self.dropout = dropout
        self.act = activation if activation is not None else lambda x: x

        device = "cuda:0" if torch.cuda.is_available() else "CPU"
        self.rk = nn.parameter.Parameter(torch.FloatTensor(input_dim))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.uniform_(self.rk, a=-6, b=0)

    def forward(self, inputs):
        z = F.dropout(inputs, self.dropout, training=self.training)
        z = torch.matmul(torch.diag(torch.sigmoid(self.rk)), z)
        z = torch.transpose(z, -2, -1)
        z = torch.matmul(inputs, z)
        outputs = self.act(1 - torch.exp(-torch.exp(z)))
        return outputs


class DGCN(nn.Module):
    """Deep Graph Convolutional Network"""

    def __init__(self, channels, **kwargs):
        super().__init__()

        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # Sets up scaling
        self.mid = kwargs.pop("mid", 0)
        self.range = kwargs.pop("range", 1)

        # Checks mids and ranges are the correct format
        if isinstance(self.mid, tuple) or isinstance(self.mid, list):
            self.mid = torch.tensor(self.mid).float().to(device)
        if isinstance(self.range, tuple) or isinstance(self.range, list):
            self.range = torch.tensor(self.range).float().to(device)

        # Checks for dividing by zero errors
        if not isinstance(self.range, int) and not isinstance(self.range, float):
            self.range[self.range == 0] = 1

        # Sets up network
        self.depth = len(channels) - 1
        self.layers = nn.ModuleDict(
            {
                f"l{i}": GCN(channels[i], channels[i + 1], **kwargs)
                for i in range(self.depth)
            }
        )
        # Removes the activation function
        kwargs["activation"] = None
        self.layers.update(
            {
                f"l{self.depth - 1}": GCN(
                    channels[self.depth - 1], channels[self.depth], **kwargs
                )
            }
        )

    def scale_input(self, x):
        """Scales the input

        x_scaled = (x - mid) / range
        """
        return (x - self.mid) / self.range

    def forward(self, feat, adj):
        """Forward pass of the deep graph convolutional network"""

        x = self.scale_input(feat)
        for gcn in self.layers.values():
            x = gcn(x, adj)
        return x

    def predict(self, *args):
        """Prediction for the network"""
        self.eval()
        return self.forward(*args)


def DGCNWrapper(sep="__", **kwargs):
    kwargs = {k.split(sep)[-1]: kwargs[k] for k in list(kwargs.keys())}
    if kwargs["channels"][0] != kwargs["input_size"]:
        kwargs["channels"].insert(0, kwargs["input_size"])
    kwargs.pop("input_size")
    if not isinstance(kwargs["activation"], types.FunctionType):
        kwargs["activation"] = kwargs["activation"]()
    return DGCN(**kwargs)


## Defines a deep neural network block
class DNN(nn.Module):
    """Basic deep neural network class"""

    def __init__(self, layers, **kwargs):
        """Deep Neural Network Class

        Args:
            layers (list) : A list of the size of each layer.

        Kwargs:
            activation (nn activation function) : Module activation function.
                Defaults to nn.ReLU
            device (str) : Device to store tensors. Defaults to "cpu".
            mid (tensor) : Vector of feature mid point values (used for scaling).
                Defaults to 0.
            range (tensor) : Vector of feature ranges (used for scaling).
                Defaults to 1.
        """
        super().__init__()

        # Keyword arguments
        self.activation = kwargs.get("activation", nn.ReLU)
        device = kwargs.get("device", "cpu")
        self.mid = kwargs.get("mid", 0)
        self.range = kwargs.get("range", 1)

        # Parameters
        self.depth = len(layers) - 1

        # Set up network layers
        layer_list = []
        for i in range(self.depth - 1):
            layer_list.append((f"layer_{i}", nn.Linear(layers[i], layers[i + 1])))
            layer_list.append((f"activation_{i}", self.activation()))

        layer_list.append(
            (f"layer_{self.depth - 1}", nn.Linear(layers[-2], layers[-1]))
        )
        layer_dict = collections.OrderedDict(layer_list)

        self.layers = nn.Sequential(layer_dict)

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


class CNN1DBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        activation=None,
        pool=None,
        pool_kernel_size=None,
        conv=None,
        **kwargs,
    ):
        """1D CNN block

        All keyword arguments not listed will be passed to nn.Conv1d

        Args:
        in_channels (int) : Number of input channels.
        out_channels (int) : Number of output channels.
        kernel_size (int) : Size of convolutional kernel.
        activation (function, optional) : Activation function.
            If None, will use nn.ReLU. Defaults to None.
        pool (function, optional) : Pooling function.
            If None, will use nn.MaxPool1D. Defaults to None.
        pool_kernel_size (int, optional) : Pool kernel size.
            If None, will use the convolutional kernel size.
            Defaults to None.
        conv (function, optional) : Convolutional function.
            If None, will use nn.Conv1d.
            Defaults to None.
        """
        super().__init__()

        if activation is None:
            activation = nn.ReLU()
        else:
            activation = activation()

        pool_kernel_size = kernel_size if pool_kernel_size is None else pool_kernel_size
        if pool is None:
            pool = nn.MaxPool1d(pool_kernel_size)
        else:
            pool = pool(pool_kernel_size)

        if conv is None:
            conv = nn.Conv1d

        conv = conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            **kwargs,
        )

        layer = collections.OrderedDict(
            [("conv", conv), ("pool", pool), ("activation", activation)]
        )
        self.layers = nn.Sequential(layer)

    def forward(self, data):
        """Forward pass of the neural network"""
        return self.layers(data)


class CNN1DNet(nn.Module):
    """Class for a 1D CNN network"""

    def __init__(
        self,
        channels,
        kernel_size,
        activation=None,
        pool=None,
        pool_kernel_size=None,
        conv=None,
        **kwargs,
    ):
        """1D CNN Network

        Args:
            channels (list) : List of channel sizes.
            kernel_size (list) : List of 1D CNN kernel sizes.
            activation (function, optional) : Activation function.
                If None, will use nn.ReLU. Defaults to None.
            pool (function, optional) : Pooling function.
                If None, will use nn.MaxPool1D. Defaults to None.
            pool_kernel_size (int, optional) : Pool kernel size.
                If None, will use the convolutional kernel size.
                Defaults to None.
            conv (function, optional) : Convolutional function.
                If None, will use nn.Conv1d.
                Defaults to None.
        """
        super().__init__()

        layer_dict = collections.OrderedDict(
            [
                (
                    f"block_{i}",
                    CNN1DBlock(
                        channels[i],
                        channels[i + 1],
                        kernel_size,
                        activation=activation,
                        pool=pool,
                        pool_kernel_size=pool_kernel_size,
                        conv=conv,
                        **kwargs,
                    ),
                )
                for i, _ in enumerate(channels[:-1])
            ]
        )
        self.layers = nn.Sequential(layer_dict)

    def forward(self, data):
        """Forward pass of the 1D CNN Network"""
        out = []
        for layer in self.layers:
            data = layer(data)
            out.append(data)
        return out[-1]


class CNN1DEncoder(nn.Module):
    """1D CNN Encoder Network"""

    def __init__(
        self,
        channels,
        kernel_size,
        layers,
        activation=None,
        pool=None,
        pool_kernel_size=None,
        conv=None,
        **kwargs,
    ):
        """1D CNN Encoder

        Args:
            channels (list) : List of channel sizes.
            kernel_size (list) : List of 1D CNN kernel sizes.
            activation (function, optional) : Activation function.
                If None, will use nn.ReLU. Defaults to None.
            pool (function, optional) : Pooling function.
                If None, will use nn.MaxPool1D. Defaults to None.
            pool_kernel_size (int, optional) : Pool kernel size.
                If None, will use the convolutional kernel size.
                Defaults to None.
            conv (function, optional) : Convolutional function.
                If None, will use nn.Conv1d.
                Defaults to None.
        """
        super().__init__()

        layer_list = [
            (
                "conv",
                CNN1DNet(
                    channels,
                    kernel_size,
                    activation=activation,
                    pool=pool,
                    pool_kernel_size=pool_kernel_size,
                    conv=conv,
                    **kwargs,
                ),
            ),
            ("flat", nn.Flatten()),
        ]

        activation = nn.ReLU() if activation is None else activation()
        for i, layer in enumerate(layers[:-1]):
            layer_list.append((f"linear_{i}", nn.Linear(layer, layers[i + 1])))
            if i != len(layers) - 2:
                layer_list.append((f"activation_{i}", activation))
        layer_dict = collections.OrderedDict(layer_list)

        self.layers = nn.Sequential(layer_dict)

    def forward(self, data):
        """Forward pass of the 1D Convolution Encoder"""
        return self.layers(data)


def CNN1DAutoEncoderWrapper(sep="__", **kwargs):
    """Wraps around the CNN1DAutoEncoder class for training script integration"""
    kwargs = {k.split(sep)[-1]: kwargs[k] for k in list(kwargs.keys())}
    return CNN1DAutoEncoder(**kwargs)


class CNN1DAutoEncoder(nn.Module):
    """Class for the 1D CNN auto-encoder"""

    def __init__(
        self,
        channels,
        kernel_size,
        encoded_size,
        input_size,
        activation=None,
        pool_kernel_size=None,
        mode="auto",
        **kwargs,
    ):
        """1D CNN AutoEncoder

        Args:
            channels (list) : List of channel sizes.
            kernel_size (list) : List of 1D CNN kernel sizes.
            encoded_size (int, float) : The size of the encoded network.
                If 0 < encoded_size < 1 then will reduce the output dimension by a fraction.
            input_size (int) : The size of the input vector.
            activation (function, optional) : Activation function.
                If None, will use nn.ReLU. Defaults to None.
            pool_kernel_size (int, optional) : Pool kernel size.
                If None, will use the convolutional kernel size.
                Defaults to None.
            mode (str, optional) : Whether to use the network as an auto-encoder ('auto'),
                encoder ('encode') or decoder ('decode'). Defaults to 'auto'.
        """
        super().__init__()

        # Assigns attributes
        self.channels = channels
        self.mode = mode
        self.mid = kwargs.pop("mid", 0)
        self.range = kwargs.pop("range", 1)

        # Sets device
        device = kwargs.pop("device", "cuda:0" if torch.cuda.is_available() else "cpu")

        # Checks mids and ranges are the correct format
        if isinstance(self.mid, tuple) or isinstance(self.mid, list):
            self.mid = torch.tensor(self.mid).float()
        if isinstance(self.range, tuple) or isinstance(self.range, list):
            self.range = torch.tensor(self.range).float()

        # Checks for dividing by zero errors
        if not isinstance(self.range, int) and not isinstance(self.range, float):
            self.range[self.range == 0] = 1

        # Pooling
        pool_kernel_size = kernel_size if pool_kernel_size is None else pool_kernel_size
        self.pool = nn.MaxPool1d(pool_kernel_size, return_indices=True)
        self.unpool = nn.MaxUnpool1d(pool_kernel_size)

        # Activation
        self.activation = nn.ReLU() if activation is None else activation()

        # Flat
        self.flat = nn.Flatten()

        # Convolutional layers
        self.conv_layers = nn.Sequential(
            *[
                nn.Conv1d(
                    in_channels=channels[i],
                    out_channels=channels[i + 1],
                    kernel_size=kernel_size,
                    padding=1,
                    device=device,
                    **kwargs,
                )
                for i, _ in enumerate(channels[:-1])
            ]
        )
        self.deconv_layers = nn.Sequential(
            *[
                nn.ConvTranspose1d(
                    in_channels=channels[i],
                    out_channels=channels[i - 1],
                    kernel_size=kernel_size,
                    padding=1,
                    device=device,
                    **kwargs,
                )
                for i in range(len(channels) - 1, 0, -1)
            ]
        )

        # Padding for the number of features
        self.num_feat_pad = int(
            2 ** len(self.conv_layers)
            * ceil((input_size / channels[0]) / 2 ** len(self.conv_layers))
            - (input_size // channels[0])
        )

        # Fully connected network
        out_features = input_size // channels[0] + self.num_feat_pad
        for _ in channels[1:]:
            out_features = out_features // pool_kernel_size
        out_features *= channels[-1]

        if 0 < encoded_size < 1:
            encoded_size = int(encoded_size * out_features)

        self.fc_encode = nn.Linear(out_features, encoded_size, device=device)
        self.fc_decode = nn.Linear(encoded_size, out_features, device=device)

    def scale_input(self, x):
        """Scales the input

        x_scaled = (x - mid) / range
        """
        return (x - self.mid) / self.range

    def encode(self, data):
        """Encodes the data"""

        pool_indexes = []
        out = []

        # Convolution
        for conv in self.conv_layers:
            data = conv(data)
            data = self.activation(data)
            data, p_idx = self.pool(data)

            out.append(data)
            pool_indexes.append(p_idx)

        # Flattens and passes through a fully connected layer
        out.append(self.fc_encode(self.flat(out[-1])))

        return out, pool_indexes

    def decode(self, data, pool_indexes):
        """Decodes the data"""

        out = []

        # Deconvolution
        out.append(self.fc_decode(data).reshape(data.shape[0], self.channels[-1], -1))
        data = out[-1]
        for i, deconv in enumerate(self.deconv_layers):
            data = self.unpool(data, pool_indexes[-(i + 1)])
            data = self.activation(data)
            data = deconv(data)

            out.append(data)

        return out

    def forward(self, data, pool_indexes=None):
        """Forward pass of the auto-encoder

        Args:
            data (tensor) : Input data.
            pool_indexes (tensor) : Pooling indexes. Must be supplied if
                self.mode == 'decode'. Otherwise, not used.
        """

        data = self.scale_input(data)
        swap_dims = False
        if len(data.shape) < 3:
            swap_dims = True
            data = torch.swapdims(
                data.reshape(data.shape[0], -1, self.channels[0]), 1, 2
            )
        if self.num_feat_pad != 0:
            pad = torch.zeros(data.shape[0], data.shape[1], self.num_feat_pad)
            data = torch.cat((data, pad), dim=2)
        if self.mode == "auto":
            out, pool_indexes = self.encode(data)
            out += self.decode(out[-1], pool_indexes)
        elif self.mode == "encode":
            out, _ = self.encode(data)
        elif self.mode == "decode":
            out = self.decode(data, pool_indexes)
        else:
            msg = f"Mode {self.mode} is not recognised"
            logger.critical(msg)
            raise ValueError(msg)

        if self.num_feat_pad:
            out[-1] = out[-1][:, :, : -self.num_feat_pad]
        if swap_dims:
            out[-1] = out[-1].reshape(data.shape[0], -1)

        return out[-1]

    def predict(self, data):
        self.eval()
        return self.forward(data)


class AutoEncoderFC(nn.Module):
    """Defines an auto-encoder class"""

    def __init__(self, layers, mode="auto", **kwargs):
        """Auto-Encoder Class"""
        super().__init__()

        self.mode = mode
        self.encode = DNN(
            layers,
            mid=kwargs.pop("mid", 0),
            range=kwargs.pop("range", 1),
            **kwargs,
        )
        self.decode = DNN(list(reversed(layers)), **kwargs)

    def forward(self, X):
        """Forward step of the auto-encoder"""

        if self.mode == "auto":
            return self.decode(self.encode(X))
        if self.mode == "encode":
            return self.encode(X)
        if self.mode == "decode":
            return self.decode(X)

        logger.critical("Mode %s not recognised." % self.mode)
        raise ValueError("Unrecognised auto-encoder mode.")

    def predict(self, X):
        self.encode.eval()
        self.decode.eval()
        return self.forward(X)


class MetaNet(nn.Module):
    """Joins multiple networks together"""

    def __init__(self, layers, **kwargs):
        """Class to join multiple networks together

        **kwargs are passed to all neural networks.

        Args:
            layers (tuple) : Expects to be of the format:
                ([list, of, paths, to, load], list, of, final, network, layer, sizes)
                or
                ([list, of, models], list, of, the, final, network, layer, sizes)
        """
        super().__init__()

        models = layers.pop(0)
        self.final_layers = layers

        if isinstance(models[0], str):
            self.nets = []
            for path in models:
                self.nets.append(torch.load(path))
        else:
            self.nets = models

        # Auto encoders are common with this class so this manually sets the mode
        mode = kwargs.pop("mode", False)
        if mode:
            for i, _ in enumerate(self.nets):
                self.nets[i].mode = mode

        # Freezes the nets
        freeze = kwargs.pop("freeze", True)
        if freeze:
            self.freeze()

        self.mid = kwargs.pop("mid", 0)
        self.range = kwargs.pop("range", 1)

        self.final = DNN(layers, **kwargs)

    def freeze(self):
        """Freezes the sub networks of the meta-encoder"""
        for i, _ in enumerate(self.nets):
            self.nets[i].eval()

    def unfreeze(self):
        """Unfreezes the sub networks of the meta-encoder"""
        for i, _ in enumerate(self.nets):
            self.nets[i].train()

    def normalise(self, data, mid, _range):
        """Normalises the data"""
        _norm = data - torch.tensor(mid)
        r = torch.tensor(_range)
        r[r == 0] = 1
        _norm /= r
        return _norm

    def forward(self, *args):
        """Forward step through the MetaNet"""

        net_outputs = []
        for i, arg in enumerate(args):
            if i < len(self.nets):
                net_outputs.append(self.nets[i](arg))
            else:
                # Only normalises the data for the final network
                if self.mid != 0 and self.range != 1:
                    arg = self.normalise(arg, self.mid[i], self.range[i])
                net_outputs.append(arg)

        return self.final(torch.cat(net_outputs, dim=1))

    def predict(self, *args):
        """Switches networks to evaluate mode an makes a prediction"""
        for i in range(len(self.nets)):
            self.nets[i].eval()
        self.final.eval()
        return self.forward(*args)


class TimeNet(nn.Module):
    """Defines the time series Feedforward neural network class"""

    def __init__(self, layers, **kwargs):
        """Class for time series Neural Network

        Args:
            layers (list) : A list of the size of each layer.

        Kwargs:
            activation (nn activation function) : Module activation function.
                Defaults to nn.ReLU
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
        return self.forward(args)


# Fourier Neural Network class
class FourierNet(nn.Module):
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
            activation (nn activation function) : Module activation function.
                Defaults to nn.ReLU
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
