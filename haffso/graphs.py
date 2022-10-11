"""Functions for converting the vessel mesh to a graph"""

# Python imports
import os
import sys

# Module imports
import networkx as nx
import pandas as pd


def load_dataframe(file):
    """Loads a pandas dataframe from a file"""

    if file.split(".")[-1] == "csv":
        return pd.read_csv(file)
    return pd.read_excel(file)


def graph_from_df(
    df,
    index_col="Vessel",
    daughter_cols=None,
    weight_cols=None,
):
    """Loads a graph from an input file

    Args:
        df (pandas dataframe) : pandas DataFrame of input file.
        index_col (str, optional) : Name of indexing column.
            Defaults to "Vessel"
        daugheter_cols (str or list of strings, optional) : List of daughter column headers.
            If None, uses ["Daughter 1", "Daughter 2", "Daughter 3"].
            Defaults to None.
        weight_cols (str or list of lists, optional) : The column values to use as the edge
            weighting.
            If None, defaults to
            ["Length (cm)", "Young's Modulus", "Initial radius", "Delta radius"].
            Defaults to None.

    Returns:
        graph_dict (dict of nx Graph) : Dictionary of nx Graphs.
            Dictionary is of the format weight_col : graph.
    """

    # Sets default values
    if daughter_cols is None:
        daughter_cols = ["Daughter 1", "Daughter 2", "Daughter 3"]
    if weight_cols is None:
        weight_cols = [
            "Length (cm)",
            "Young's Modulus",
            "Initial radius",
            "Delta radius",
        ]
    elif not isinstance(weight_cols, list or tuple):
        weight_cols = [weight_cols]

    # Initialises the graph
    graph_dict = {}
    for col in weight_cols:
        graph_dict[col] = nx.Graph()
        graph_dict[col].add_nodes_from(df[index_col])

    # Adds the weight column information
    for dcol in daughter_cols:
        for i, vessel in enumerate(df[index_col][df[dcol] != 0]):

            # Gets the row position of the parent and daughter vessels
            par_idx = df[index_col] == vessel
            dau_idx = df[index_col] == df[dcol][par_idx].item()

            # Assigns daughter weights to edge between parent and daughter
            for col in weight_cols:
                graph_dict[col].add_edge(
                    vessel,
                    df[dcol][par_idx].item(),
                    weight=df[col][dau_idx].item(),
                    key=col,
                )

                # Adds a node for the inlet
                if i == 0:
                    graph_dict[col].add_edge(
                        vessel - 1,
                        vessel,
                        weight=df[col][par_idx].item(),
                        key=col,
                    )

    return graph_dict
