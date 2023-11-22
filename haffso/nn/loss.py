#! /usr/bin/env python
"""Custom loss functions"""

# Module imports
import torch
from abel import ABEL


class Wrapper:
    """Wraps around functions to specify default values"""

    def __init__(self, func, call_after=1, **kwargs):
        """Wraps around functions to specify default values

        Args:
            func (function) : Function to wrap around.
            call_after (int, optional) : The number of calls before the result of the function
                is returned. Prior to this self is returned. Used to mimic object initialisation.
                Defaults to 1.
            **kwargs (dict, optional) : Default keyword arguments for the function.
        """
        self.func = func
        self.kwargs = kwargs

        # Number of function calls
        self.calls = 0
        self.call_after = call_after

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls > self.call_after:
            return self.func(*args, **self.kwargs, **kwargs)
        return self

    def __str__(self):
        return f"{str(self.func)}(*args, kwargs={self.kwargs})"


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


class WMSELoss_exp(torch.nn.MSELoss):
    """Wraps around torch.nn.MSELoss and applies an exponential weighting"""

    def __init__(self, **kwargs):
        super().__init__()
        self.mse_loss = torch.nn.MSELoss(**kwargs)
        self.__name__ = "WMSELoss_exp"
        self.weights = None

    def forward(self, inputs, targets):
        """Forward pass of loss function"""

        # Gets an exponential density weighting
        # Equivalent of doing:
        # weight = torch.exp(torch.line space(0, -(N-1), N))
        # weight /= sum(weight)
        if self.weights is None:
            exp = torch.exp
            N = torch.tensor(inputs.shape[-1]) - 1
            self.weights = (
                (exp(torch.tensor(1)) - 1)
                / (exp(-N) * (exp(N + 1) - 1))  # 1 / Sum of e^(-1) .. e^(-N)
                * exp(torch.linspace(0, -N, N + 1))
            )
        return self.mse_loss(inputs * self.weights, targets * self.weights)


class WMSELoss_a0bias(torch.nn.MSELoss):
    """Wraps around torch.nn.MSELosss and applies a biased weighting to the first coefficient

    The weighting for N coefficients is:

    0.5, 0.5/(N-1), ..., 0.5/(N-1)

    The idea being that the first coefficient is responsible for half the weighting and the
    remaining coefficients contribute equally to the weighting.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.mse_loss = torch.nn.MSELoss(**kwargs)
        self.__name__ = "WMSELoss_a0bias"
        self.weights = None

    def forward(self, inputs, targets):
        """Forward pass of the loss function"""

        if self.weights is None:
            N = inputs.shape[-1]
            self.weights = torch.ones(N) * 0.5 / (N - 1)
            self.weights[0] = 0.5
        return self.mse_loss(inputs * self.weights, targets * self.weights)


def gae_loss(adj_recon, adj, weight=None):
    """Graph Auto-Encoder Loss with binary cross entropy with logits + KL divergence

    Args:
        adj_recon (tensor) : Reconstructed adjacency matrix.
        adj (tensor) : The original adjacency matrix.
        weight (float, optional) : Weighting to apply to non-zero elements.
            For example, weight=0.7 would split the reconstruction loss as:
                0.7 * non_zero_elements_loss + 0.3 * zero_elements_loss
            If None, then no such weighting will be applied.
    """
    norm = (
        adj.shape[-2]
        * adj.shape[-2]
        / float((adj.shape[-2] * adj.shape[-2] - adj.sum()) * 2)
    )

    n_nodes = adj.shape[-2]

    # Reconstruction loss
    if weight is None:
        cost = norm * torch.nn.functional.binary_cross_entropy_with_logits(
            adj_recon, adj
        )
    else:
        pos_z = adj == 0
        pos_nz = adj != 0
        cost = (
            (1 - weight)
            * norm
            * torch.nn.functional.binary_cross_entropy_with_logits(
                adj_recon[pos_z],
                adj[pos_z],
            )
        )
        cost = (
            weight
            * norm
            * torch.nn.functional.binary_cross_entropy_with_logits(
                adj_recon[pos_nz],
                adj[pos_nz],
            )
        )

    return cost


def vgae_loss(outputs, adj, weight=None):
    """Variational Graph Auto-Encoder Loss with binary cross entropy with logits + KL divergence

    Args:
        ouptuts (list) : A list containing reconstructed adjacency matrix, latent mean and
            latent variance.
        adj (tensor) : The original adjacency matrix.
        weight (float, optional) : Weighting to apply to non-zero elements.
            For example, weight=0.7 would split the reconstruction loss as:
                0.7 * non_zero_elements_loss + 0.3 * zero_elements_loss
            If None, then no such weighting will be applied.
    """

    # Unpacks data
    dc_z, mu, logvar = outputs

    cost = gae_loss(dc_z, adj, weight=weight)

    # Kulback-Leilber divergence
    n_nodes = adj.shape[-2]
    KLD = (
        -0.5
        / n_nodes
        * torch.mean(torch.sum(1 + 2 * logvar - mu.pow(2) - logvar.exp().pow(2), 1))
    )

    return cost + KLD


def vgae_mse_loss(outputs, adj, weight=None):
    """Variational Graph Auto-Encoder Loss with MSE + KL divergence

    Args:
        ouptuts (list) : A list containing reconstructed adjacency matrix, latent mean and
            latent variance.
        adj (tensor) : The original adjacency matrix.
        weight (float, optional) : Weighting to apply to non-zero elements.
            For example, weight=0.7 would split the reconstruction loss as:
                0.7 * non_zero_elements_loss + 0.3 * zero_elements_loss
            If None, then no such weighting will be applied.
    """

    # Unpacks data
    dc_z, mu, logvar = outputs

    # Reconstruction loss
    if weight is None:
        cost = torch.nn.functional.mse_loss(dc_z, adj)
    else:
        pos_z = adj == 0
        pos_nz = adj != 0
        cost = (1 - weight) * torch.nn.functional.mse_loss(dc_z[pos_z], adj[pos_z])
        cost = weight * torch.nn.functional.mse_loss(dc_z[pos_nz], adj[pos_nz])

    # Kulback-Leilber divergence
    KLD = -0.5 * torch.mean(
        torch.sum(1 + 2 * logvar - mu.pow(2) - logvar.exp().pow(2), 1)
    )

    return cost + KLD


class AdamABEL:
    """Wraps around the torch Adam optimiser with ABEL scheduling."""

    def __init__(self, *args, decay=0.1, **kwargs):
        """Initialise the scheduler and optimiser.

        Apart from decay, all args and kwargs are passed to the optimiser.

        Args:
                decay (float, optional) : Scheduler decay. Defaults to 0.1
        """
        self.optim = torch.optim.Adam(*args, **kwargs)
        self.scheduler = ABEL(self.optim, decay)

    def step(self, *args, **kwargs):
        """Step forward the optimiser and scheduler."""
        self.optim.step(*args, **kwargs)
        self.scheduler.step()

    def zero_grad(self, *args, **kwargs):
        """Zeros the optimiser gradient."""
        self.optim.zero_grad(*args, **kwargs)

    def state_dict(self, *args, **kwargs):
        """Return the state dict."""
        optim_sd = self.optim.state_dict(*args, **kwargs)
        scheduler_sd = self.scheduler.state_dict()
        return {"optim": optim_sd, "scheduler": scheduler_sd}

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Load the state dict."""
        self.optim.load_state_dict(state_dict["optim"], *args, **kwargs)
        self.scheduler.load_state_dict(state_dict["scheduler"])
