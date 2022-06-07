"""Loss function tests"""

# Python imports
import os
import sys

# Module imports
import torch
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_PATH)
from haffso.nn import loss


def test_WMSELoss():

    size = 10
    weights = torch.arange(size)
    inputs = torch.rand(size)
    targets = torch.rand(size)

    WMSELoss = loss.WMSELoss(weights)
    weighted_loss = WMSELoss(inputs, targets)

    MSELoss = torch.nn.MSELoss()
    running_loss = torch.zeros(size)
    for i in range(size):
        running_loss[i] = MSELoss(weights[i] * inputs[i], weights[i] * targets[i])
    assert torch.mean(running_loss) == weighted_loss


if __name__ == "__main__":
    print("Running loss function tests...")
    test_WMSELoss()
    print("Loss function tests passed!")
