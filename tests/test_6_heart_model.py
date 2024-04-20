# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso
from haffso import heart


def test_fourier_series():
    # Defines parameters
    num = 200
    num_coefs = 40
    period = 1.2
    tol = 1e-3
    seed = 42

    aorta_inflow = heart.AortaInflow(num_coefs=num_coefs)
    inflow, t = aorta_inflow.gen_synthetic_signal(
        period=period,
        num=num,
        return_time=True,
        seed=seed,
    )
    coefs = haffso.basis.get_fourier_fit(inflow, max_coefs=num_coefs)
    reconstructed_inflow = haffso.basis.fourier(coefs, t)

    error = np.abs(reconstructed_inflow - inflow)
    error[inflow != 0] /= inflow[inflow != 0]

    assert np.mean(error) < tol


if __name__ == "__main__":
    logger.debug("Testing heart model...")
    test_fourier_series()
    logger.info("Heart models all passed!")
