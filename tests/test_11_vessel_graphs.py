"""Tests for the vessel graphs"""

# Python imports
import os
import sys

# Module imports
import pandas as pd

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from haffso import graphs


def test_graph_from_df():

    # Loads a sample mesh file
    df = pd.read_csv("/app/tests/test_data/patient_0001/mesh.csv")

    ### Single Weighted Graph ###
    # Loads the vessel graph
    vg = graphs.graph_from_df(
        df,
        index_col="Vessel",
        daughter_cols=["Daughter 1", "Daughter 2", "Daughter 3"],
        weight_cols=["Length (cm)"],
    )

    # Checks
    assert list(vg.edges[1, 2].keys())[0] == "Length (cm)"
    assert vg.edges[0, 1]["Length (cm)"] == 7.4413765495
    assert vg.edges[1, 2]["Length (cm)"] == 4.7351277755000005
    assert vg.edges[1, 3]["Length (cm)"] == 0.9603836388
    assert vg.edges[2, 4]["Length (cm)"] == 1.5740629027000002


if __name__ == "__main__":
    print(f"Testing {__file__} ...")
    test_graph_from_df()
    print(f"{__file__} passed!")
