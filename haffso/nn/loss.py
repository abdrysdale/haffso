#! /usr/bin/env python
"""Custom loss functions"""

# Module imports
import torch


class WMSELoss(torch.nn.MSELoss):
    """Wraps around torch.nn.MSELoss and applies weighting

    Args:
        weight (torch tensor, optional) : Weights for the inputs and targets.
            If None, defaults to a linear weighting. Defaults to None.
        density (bool, optional) : Whether to normalise the weights such that
            sum(weights) = 1.
    """

    def __init__(self, weight=None, density=False, **kwargs):
        super().__init__()
        self.mse_loss = torch.nn.MSELoss(**kwargs)
        if density and weight is not None:
            weight /= torch.sum(weight)
        self.weight = weight
        self.__name__ = "WMSELoss"

    def forward(self, inputs, targets):
        """Forward pass of loss function"""
        if self.weight is None:
            self.weight = torch.arange(inputs.shape[-1] + 1, 1)
            self.weight /= torch.sum(self.weight)
        return self.mse_loss(inputs * self.weight, targets * self.weight)
