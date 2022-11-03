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

    tol = 1e-6

    size = 10
    inputs = torch.rand(size)
    targets = torch.rand(size)

    def _check_loss(weights, WMSELoss):

        assert torch.abs(torch.sum(weights) - 1) < tol

        weighted_loss = WMSELoss(inputs, targets)

        MSELoss = torch.nn.MSELoss()
        running_loss = torch.zeros(size)
        for i in range(size):
            running_loss[i] = MSELoss(weights[i] * inputs[i], weights[i] * targets[i])
        assert torch.abs(torch.mean(running_loss) - weighted_loss) < tol

    # Linear weighting
    WMSELoss = loss.WMSELoss()

    weights = torch.linspace(size, 1, size)
    weights /= torch.sum(weights)

    _check_loss(weights, WMSELoss)

    # Exponential weighting
    WMSELoss = loss.WMSELoss_exp()

    weights = torch.exp(torch.linspace(0, -(size - 1), size))
    weights /= torch.sum(weights)

    _check_loss(weights, WMSELoss)

    # a0 biased weighting
    WMSELoss = loss.WMSELoss_a0bias()

    weights = torch.ones(size) * 0.5 / (size - 1)
    weights[0] = 0.5

    _check_loss(weights, WMSELoss)


def test_vgae_loss():

    size = 100
    a = torch.ones((size, size))
    mu = torch.zeros((size, 1))
    logvar = torch.zeros((size, 1))

    l_fn = loss.Wrapper(loss.vgae_mse_loss)()
    assert torch.all(l_fn((a, mu, logvar), a) == 0)
    assert torch.all(l_fn((a, mu, logvar), a, weight=0.3) == 0)

    l_fn = loss.Wrapper(loss.vgae_mse_loss, weight=0.5)()

    assert l_fn.kwargs["weight"] == 0.5


if __name__ == "__main__":
    print("Running loss function tests...")
    test_WMSELoss()
    test_vgae_loss()
    print("Loss function tests passed!")
