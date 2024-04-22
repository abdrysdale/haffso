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
    recon_inflow, recon_t = aorta_inflow.get_synthetic_signal(
        coefs,
        t_axis=t,
        period=period,
    )

    error = np.abs(recon_inflow - inflow)
    error[inflow != 0] /= inflow[inflow != 0]

    assert np.mean(error) < tol

    error = np.abs(recon_t - t)
    error[t != 0] /= inflow[t != 0]

    assert np.mean(error) < tol

    # Checks storke volume prescription #
    period = 0.5
    stroke_volume = 50
    cardiac_output = (stroke_volume / 1000) * (60 / period)
    inflow, t = aorta_inflow.gen_synthetic_signal(
        period=period,
        return_time=True,
        co=cardiac_output,
    )

    inflow_sv = np.sum(inflow * np.mean(np.diff(t)))
    assert np.abs(inflow_sv - stroke_volume) / stroke_volume < tol

    # Checks seed #
    seed = 20240422
    signal_1 = aorta_inflow.gen_synthetic_signal(seed=seed)
    l_idx_1 = aorta_inflow.last_index
    signal_2 = aorta_inflow.gen_synthetic_signal(seed=seed)
    l_idx_2 = aorta_inflow.last_index

    assert np.all(signal_1 == signal_2)
    assert l_idx_1 == l_idx_2

    signal_1 = aorta_inflow.gen_synthetic_signal(seed=440)
    l_idx_1 = aorta_inflow.last_index
    signal_2 = aorta_inflow.gen_synthetic_signal(seed=471)
    l_idx_2 = aorta_inflow.last_index

    assert np.any(signal_1 != signal_2)
    assert l_idx_1 != l_idx_2


if __name__ == "__main__":
    logger.debug("Testing heart model...")
    test_fourier_series()
    logger.info("Heart models all passed!")
