"""Tests for the vessel graphs"""

# Local imports
import os
import sys

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from haffso import graphs as vg


def test_graph_from_df():
    pass


if __name__ == "__main__":
    print(f"Testing {__file__} ...")
    print(f"{__file__} passed!")
