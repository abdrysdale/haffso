"""Tests for re meshing"""

# Local imports
import os
import sys

# Module imports
import pandas as pd
import pytest

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso import remesh


def test_get_target_size():

    num_vessels = 77
    assert remesh.get_target_size(num_vessels, base=2, rounding="nearest") == 64
    assert remesh.get_target_size(num_vessels, base=2, rounding="floor") == 64
    assert remesh.get_target_size(num_vessels, base=2, rounding="ceil") == 128

    num_vessels = 17
    assert remesh.get_target_size(num_vessels, base=3, rounding="nearest") == 9
    assert remesh.get_target_size(num_vessels, base=4, rounding="nearest") == 16
    assert remesh.get_target_size(num_vessels, base=5, rounding="nearest") == 25


def test_split_vessels():

    # Two vessel mesh
    mesh = pd.DataFrame(
        {
            "Vessel": [1, 2],
            "Vessel name": ["a", "b"],
            "Length (cm)": [1, 1],
            "Daughter 1": [2, 0],
            "Daughter 2": [0, 0],
            "Daughter 3": [0, 0],
            "Beta_start": [2, 4],
            "Beta_end": [4, 8],
            "Initial radius (cm)": [3.14, 0.314],
            "Final radius (cm)": [0.314, 3.14],
            "Terminal": [0, 1],
            "Z": [-1, 1e3],
            "R": [-1, 1e6],
            "C": [-1, 1e-9],
        }
    )

    mesh_dict = {
        "daughters": ["Daughter 1", "Daughter 2", "Daughter 3"],
        "length": "Length (cm)",
        "v_idx": "Vessel",
        "v_name": "Vessel name",
        "linear_cols": {
            "beta": ["Beta_start", "Beta_end"],
            "radius": ["Initial radius (cm)", "Final radius (cm)"],
        },
        "windkessel": ["Z", "R", "C"],
        "terminal": "Terminal",
    }

    target_size = 3
    new_mesh = remesh.split_vessels(mesh, target_size, mesh_dict=mesh_dict)

    # Checks remesh values
    assert mesh.iloc[1].equals(new_mesh.iloc[1])
    assert mesh["Beta_start"].iloc[0] == new_mesh["Beta_start"].iloc[0]
    assert mesh["Beta_end"].iloc[0] == new_mesh["Beta_end"].iloc[-1]
    assert (
        mesh["Initial radius (cm)"].iloc[0] == new_mesh["Initial radius (cm)"].iloc[0]
    )
    assert mesh["Final radius (cm)"].iloc[0] == new_mesh["Final radius (cm)"].iloc[-1]
    assert sum(mesh["Length (cm)"]) == sum(new_mesh["Length (cm)"])


if __name__ == "__main__":

    print(f"Testing {__file__}...")
    test_get_target_size()
    test_split_vessels()
    print(f"{__file__} passed all the tests!")
