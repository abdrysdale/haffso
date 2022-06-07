#! /usr/bin/env python
"""Custom loss functions"""

# Module imports
import torch


class WMSELoss(torch.nn.MSELoss):
    def __init__(self, weight, density=False, **kwargs):
        super().__init__()
        self.MSELoss = torch.nn.MSELoss(**kwargs)
        if density:
            weight /= torch.sum(weight)
        self.weight = weight
        self.__name__ = "WMSELoss"

    def forward(self, inputs, targets):
        return self.MSELoss(inputs * self.weight, targets * self.weight)
