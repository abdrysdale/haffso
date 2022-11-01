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
    graph_dict = graphs.graph_from_df(
        df,
        index_col="Vessel",
        daughter_cols=["Daughter 1", "Daughter 2", "Daughter 3"],
        weight_cols=["Length (cm)"],
    )

    # Checks
    vg = graph_dict["Length (cm)"]
    assert vg.edges[0, 1]["key"] == "Length (cm)"
    assert vg.edges[0, 1]["weight"] == 7.4413765495
    assert vg.edges[1, 2]["weight"] == 4.7351277755000005
    assert vg.edges[1, 3]["weight"] == 0.9603836388
    assert vg.edges[2, 4]["weight"] == 1.5740629027000002

    ### Multi Weighted Graph ###
    # Loads the vessel graph
    graph_dict = graphs.graph_from_df(
        df,
        index_col="Vessel",
        daughter_cols=["Daughter 1", "Daughter 2", "Daughter 3"],
        weight_cols=["Length (cm)", "Initial radius (cm)"],
    )

    # Checks
    vg = graph_dict["Length (cm)"]
    assert vg.edges[0, 1]["weight"] == 7.4413765495
    assert vg.edges[1, 2]["weight"] == 4.7351277755000005
    assert vg.edges[1, 3]["weight"] == 0.9603836388
    assert vg.edges[2, 4]["weight"] == 1.5740629027000002

    vg = graph_dict["Initial radius (cm)"]
    assert vg.edges[0, 1]["weight"] == 1.595
    assert vg.edges[1, 2]["weight"] == 0.672809
    assert vg.edges[1, 3]["weight"] == 1.2952439865
    assert vg.edges[2, 4]["weight"] == 0.4895629999999999

    # Check binary graph
    graph_dict = graphs.graph_from_df(
        df,
        index_col="Vessel",
        daughter_cols=["Daughter 1", "Daughter 2", "Daughter 3"],
        weight_cols=None,
    )

    # Checks
    vg = graph_dict[None]
    assert vg.edges[0, 1]["weight"] == 1
    assert vg.edges[1, 2]["weight"] == 1
    assert vg.edges[1, 3]["weight"] == 1
    assert vg.edges[2, 4]["weight"] == 1


if __name__ == "__main__":
    print(f"Testing {__file__} ...")
    test_graph_from_df()
    print(f"{__file__} passed!")
