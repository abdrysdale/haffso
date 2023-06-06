"""Tests for data pruning"""

# Local imports
import os
import sys
import logging

# Module imports
import numpy as np
import pytest

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso import prune

logging.basicConfig(level=logging.DEBUG)


def test_check_realistic():
    """Tests if check_realistic works"""

    # Tests single sample
    sample_len = 100
    x = np.linspace(0, 2 * np.pi, sample_len)
    signal = np.sin(x)
    assert prune.check_realistic(signal)

    # Tests multiple samples
    num_samples = 1000
    freq = np.ones((num_samples, 1))
    x = x.reshape(1, -1)
    signal = np.sin(freq * x)
    assert prune.check_realistic(signal)

    # Tests for not periodic
    x = np.linspace(0, np.pi, sample_len)
    assert prune.check_realistic(x) == False

    # Tests for maximum turning points
    sample_len = 1000
    x = np.linspace(0, 10 * np.pi, sample_len)
    signal = np.sin(x)
    assert prune.check_realistic(signal) == False

    # Tests for exceptions (incorrect axis)
    with pytest.raises(NotImplementedError) as exp:
        prune.check_periodic(signal.reshape(-1, 1), axis=2)
    assert str(exp.value) == "Axis 2 is not supported"
    with pytest.raises(NotImplementedError) as exp:
        prune.check_turning_points(signal.reshape(-1, 1), axis=2)
    assert str(exp.value) == "Axis 2 is not supported"

    # Tests for exceptions (incorrect shape)
    with pytest.raises(NotImplementedError) as exp:
        prune.check_periodic(signal.reshape(-1, 1, 1))
    assert str(exp.value) == "3D arrays are not supported"
    with pytest.raises(NotImplementedError) as exp:
        prune.check_turning_points(signal.reshape(-1, 1, 1))
    assert str(exp.value) == "3D arrays are not supported"


if __name__ == "__main__":
    print("Testing pruning functions...")
    test_check_realistic()
    print(f"{__file__} has passed!")
