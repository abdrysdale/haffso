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

        # Gets a linear density weighting
        # Equivalent of doing:
        # self.weight = arange(N, 0, -1)
        # self.weight /= sum(self.weight)
        if self.weight is None:
            N = inputs.shape[-1]
            self.weight = torch.linspace(2 / (N + 1), 2 / (N**2 + N), N)
        return self.mse_loss(inputs * self.weight, targets * self.weight)


class WMSELoss_exp(WMSELoss):
    """Wraps around torch.nn.MSELoss and applies an exponential weighting

    Args:
        density (bool, optional) : Whether to normalise the weights such that
            sum(weights) = 1.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.mse_loss = torch.nn.MSELoss(**kwargs)
        self.__name__ = "WMSELoss_exp"
        self.weights = None

    def forward(self, inputs, targets):
        """Forward pass of loss function"""

        # Gets an exponential density weighting
        # Equivalent of doing:
        # weight = torch.exp(torch.linspace(0, -N, N))
        # weight /= sum(weight)
        if self.weights is None:
            exp = torch.exp
            N = inputs.shape[-1]
            self.weights = (
                (exp(1) - 1)
                / (exp(-N) * (exp(N + 1) - 1))  # 1 / Sum of e^(-1) .. e^(-N)
                * torch.exp(torch.linspace(0, -N, N))
            )
        return self.mse_loss(inputs * self.weights, targets * self.weights)
