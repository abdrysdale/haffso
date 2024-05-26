#! /usr/bin/env python
""" Module containing the dataset classes and functions. """

# Python Imports
import os
import sys
import logging
import copy
import sqlite3

# Module imports
import numpy as np
import scipy as sp
import pandas as pd
import networkx as nx
import torch
import torch.utils.data
from torch import nn
import tqdm
import h5py
import toml

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso

logger = logging.getLogger(__name__)

################# CLASSES #################


class TensorList(list):
    def __init__(self, tensor_list):
        super().__init__(tensor_list)
        self.tensor_list = tensor_list

    def tolist(self):
        return [tensor.tolist() for tensor in self.tensor_list]


class RawDataSQL(torch.utils.data.Dataset):
    """Class for raw data with an SQLite3 backend"""

    def __init__(self, db_path, tables=None):
        """Initialises raw dataset with an SQL backend

        Args:
            db_path (str) : Path to the database file.
            tables (dict, optional) : Names of the tables.
                Expects a dictionary with keys: "continuous_solution", "vessel_features", "global_features",
                "vessel_info" and "pulse_coefficients".
                If None, then values will have the same name as the above keys.
                Defaults to None.
        """
        if tables is None:
            tables = dict()
        tables["continuous_solution"] = tables.get(
            "continuous_solution", "continuous_solution"
        )
        tables["vessel_info"] = tables.get("vessel_info", "vessel_info")
        tables["vessel_features"] = tables.get("vessel_features", "vessel_features")
        tables["global_features"] = tables.get("global_features", "global_features")
        tables["pulse_coefficients"] = tables.get(
            "pulse_coefficients", "pulse_coefficients"
        )

        self.con = haffso.sql.connect_to_database(db_file)


class RawData(torch.utils.data.Dataset):
    """Class for the raw data"""

    def __init__(
        self,
        patient_dir_list,
        model_params_file="model_params.toml",
        mesh_file="mesh.csv",
        solutions_file="solution.hdf5",
        mesh_cols=None,
        fields=None,
        soln_fields=["P", "t"],
        flat_params=True,
        patients_in_RAM=None,
        device=None,
        default_r_val=None,
        default_r_col=None,
        default_c_val=None,
        default_c_col=None,
        use_area=False,
        radius_cols=None,
        use_beta=False,
        separate_wk=False,
        **kwargs,
    ):
        """Returns the raw data

        Args:
            patient_dir_list (list) : A list of the patient directories in the dataset.
            model_params_file (str) : The filename of the patient model parameters toml file in
                the patient directory.
                Defaults to "model_params_file".
            mesh_file (str) : The filename of the patient mesh csv file in the patient
                directory.
                Defaults to "mesh.csv".
            solutions_file (str) : The filename of the patient solutions hdf5 file in the patient
                directory.
                Defaults to "solution.hdf5".
            mesh_cols (list, optional) : A list of the mesh columns to include.
                If None, includes all columns.
                Defaults to None.
            fields (list, optional) : List of model parameter fields to include
                as an output.
                If None, then includes all fields.
                Defaults to None.
            soln_fields (list, optional) : List of headers to load from the solution file.
                Defaults to ["P", "t"].
            flat_params (bool, optional) : Whether to flatten the model parameter dictionary or
                return unchanged. If True, flattens the dictionary. Defaults to True.
            default_r_val (float, optional) : Default R value for non-terminal vessels' Windkessel.
                If None, will use whatever is in the mesh file.
            default_r_col (str, optional) : Default WK-R column name.
            default_c_val (float, optional) : Default C value for non-terminal vessels' Windkessel.
                If None, will use whatever is in the mesh file.
            default_c_col (str, optional) : Default WK-C column name.
            use_area (bool, optional) : If True, will use area instead of radius.
                Defaults to False.
            radius_cols (list, optional) : Name of the radius columns to convert to area. If None,
                will use all columns with the substring "radius".
            use_beta (bool, optional) : If True, will calculate and include the beta
                values in the mesh.
            separate_wk (bool, optional) : If True, will sperated the WK parameters.
        """

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.patient_dir_list = patient_dir_list
        self.model_params_file = model_params_file
        self.mesh_file = mesh_file
        self.solutions_file = solutions_file
        self.mesh_cols = mesh_cols
        self.use_area = use_area
        self.radius_cols = radius_cols
        self.fields = fields
        self.soln_fields = soln_fields
        self.flat_params = flat_params
        self.use_beta = use_beta
        self.patients_in_RAM = (
            len(patient_dir_list) if patients_in_RAM is None else patients_in_RAM
        )
        self.separate_wk = separate_wk

        self.default_r_val = default_r_val
        self.default_r_col = "R" if default_r_col is None else default_r_col
        self.default_c_val = default_c_val
        self.default_c_col = "C" if default_c_col is None else default_c_col

        self.prev_output = []
        self.prev_output_idx = set()
        self.prev_output_idx_map = np.zeros(len(self.patient_dir_list), dtype=int)

    def __len__(self):
        """Gets the lenght"""
        return len(self.patient_dir_list)

    def __getitem__(self, idx):
        """Gets a item from the dataset"""

        # Loads the files
        if idx not in self.prev_output_idx:
            param_file = os.path.join(
                self.patient_dir_list[idx], self.model_params_file
            )
            mesh_file = os.path.join(self.patient_dir_list[idx], self.mesh_file)
            soln_file = os.path.join(self.patient_dir_list[idx], self.solutions_file)

            params = _get_model_params(
                param_file, fields=self.fields, flat=self.flat_params
            )
            mesh = _read_tabular(mesh_file, cols=self.mesh_cols)

            # Sets the default RC values
            for v, c in (
                (self.default_r_val, self.default_r_col),
                (self.default_c_val, self.default_c_col),
            ):

                if v is not None:
                    mesh[c] = v

            # Changes radius to area
            if self.use_area:
                if self.radius_cols is None:
                    self.radius_cols = [
                        c for c in self.mesh_cols if "radius" in c.lower()
                    ]
                if len(self.radius_cols) < 1:
                    logger.error("No radius columns specified, won't convert to area.")
                    self.use_area = False
                else:
                    for c in self.radius_cols:
                        mesh[c] = np.pi * mesh[c] ** 2

            # Adds the beta columns to the mesh
            if self.use_beta:
                if self.radius_cols is None:
                    self.radius_cols = [
                        c for c in self.mesh_cols if "radius" in c.lower()
                    ]
                if len(self.radius_cols) < 1:
                    logger.error("No radius columns specified, won't convert to area.")
                    self.use_area = False
                else:
                    for i, c in enumerate(self.radius_cols):
                        mesh[f"beta {i}"] = haffso.Parameter_Estimations.calc_beta(
                            mesh[c],
                            params["youngs_mod"],
                        )

            # Separates the Windkessel values (if needed)
            if self.separate_wk:
                wk_mesh = mesh.get(["R", "C"])
                mesh.drop(columns=["R", "C"])
                mesh = (mesh, wk_mesh)

            solns = {}
            with h5py.File(soln_file, mode="r") as file:
                for field in self.soln_fields:
                    solns[field] = torch.tensor(file[field][:], device=self.device)

            rtn_dict = {
                "params": params,
                "mesh": mesh,
                "solns": solns,
            }

            # Checks if too many patients are being stored in RAM
            if len(self.prev_output) >= self.patients_in_RAM:
                self.prev_output.pop(0)
                self.prev_output_idx.discard(idx)
                self.prev_output_idx_map -= 1
                self.prev_output_idx_map[self.prev_output_idx_map < 0] = 0

            # Adds patient to RAM
            self.prev_output.append(copy.deepcopy(rtn_dict))
            self.prev_output_idx.add(idx)
            self.prev_output_idx_map[idx] = len(self.prev_output) - 1

        # Gets the return dictionary from memory
        else:
            rtn_dict = self.prev_output[self.prev_output_idx_map[idx]]

        return copy.deepcopy(rtn_dict)


class GraphData(RawData):
    """Returns the feature matrix and normalised adjacency matrix and adjacency matrix for a vasculature mesh

    All other arguments are passed to RawData

    """

    def __init__(
        self,
        *args,
        index_col="Vessel",
        daughter_cols=["Daughter 1", "Daughter 2", "Daughter 3"],
        weight_col="Length (cm)",
        norm_output=False,
        augmented=False,
        vessel=None,
        **kwargs,
    ):
        """Feature matrix and distance matrix for a vasculature mesh

        Args:
            index_col (str, optional) : The index column name.
                Defaults to "Vessel".
            daughter_cols (list, optional) : The daughter column names.
                Defaults to ["Daughter 1", "Daughter 2", "Daughter 3"].
            weight_col (str, optional) : The weight column name.
                Defaults to "Length (cm)".
            patients_in_RAM (int, optional) : The number of patients to store in RAM.
                If None, will store all.
                Defaults to None.
            norm_output (bool, optional) : If True, will return the normalised adjacency matrix
                calculated by D^{-1/2} A D^{-1/2}. Else will return the adjacency matrix.
                Defaults to False.
            augmented (bool, optional) : If True, will augment the feature matrix with the other parameters.
                Defaults to True.
        """
        # If true, will return a feature matrix. Else returns an identity matrix.
        self.rtn_feat_mat = bool(kwargs["mesh_cols"])
        if not self.rtn_feat_mat:
            kwargs["mesh_cols"] = []

        # Adds required columns
        self.drop_cols = []
        if "mesh_cols" in list(kwargs.keys()):
            mesh_cols = copy.deepcopy(kwargs["mesh_cols"])
            if weight_col not in mesh_cols and weight_col is not None:
                mesh_cols.append(weight_col)
                self.drop_cols.append(weight_col)
            if index_col not in mesh_cols:
                mesh_cols.append(index_col)
                self.drop_cols.append(index_col)
            for col in daughter_cols:
                if col not in mesh_cols:
                    mesh_cols.append(col)
                    self.drop_cols.append(col)
            kwargs["mesh_cols"] = mesh_cols

        # Gets normalisation flag
        self.norm_output = norm_output
        self.augmented = kwargs.pop("augmented", False)

        super().__init__(*args, **kwargs)

        # Assigns attributes
        self.index_col = index_col
        self.daughter_cols = daughter_cols
        self.weight_col = weight_col

        # Stores data in RAM for the graph outputs
        self.g_prev_output = []
        self.g_prev_output_idx = set()
        self.g_prev_output_idx_map = np.zeros(len(self.patient_dir_list), dtype=int)

    def __getitem__(self, idx):
        if idx not in self.g_prev_output_idx:
            d = super().__getitem__(idx)
            graph = haffso.graphs.graph_from_df(
                d["mesh"],
                index_col=self.index_col,
                daughter_cols=self.daughter_cols,
                weight_cols=self.weight_col,
            )[self.weight_col]

            # Adjacency and degree matrix
            adj = nx.to_scipy_sparse_matrix(graph)
            adj += sp.sparse.eye(adj.shape[0])
            deg = np.array(adj.sum(1))

            # Calculating D^(-1/2) A D^(-1/2)
            # For now, uses dense matrix representation rather than sparse.
            # Although a sparse representation seems like the clearer choice
            # torch.sparse is currently in beta and moreover doesn't support torch.as_stridded
            # which is essential to the torch.matmul method, torch.spmm can be used but this
            # doesn't support batching.
            # Moreover the sparse matrix backend (SparseCPU) doesn't support GPU.
            # The options were as follows:
            #   1) Use SpraseCPU backend without batched data and GPU.
            #   2) Use CUDA backend with batched data but with out sparse matrix multiplication
            # Option 2 seems like the better option for now.
            deg_inv_sqrt = sp.sparse.diags(np.power(deg, -0.5).flatten())
            adj_norm = torch.tensor(
                adj.dot(deg_inv_sqrt).transpose().dot(deg_inv_sqrt).toarray(),
                dtype=torch.float,
            )
            adj = torch.tensor(adj.toarray(), dtype=torch.float)

            # Feature matrix
            if self.rtn_feat_mat:
                feat_mat = torch.tensor(
                    d["mesh"].drop(columns=[*self.drop_cols]).to_numpy(),
                    dtype=torch.float,
                )

                # Augments the feature matrix with static values
                if self.augmented:
                    static_vals = torch.tensor(
                        [v for v in d["params"].values()]
                    ).unsqueeze(0)
                    feat_mat = torch.cat(
                        (
                            feat_mat,
                            torch.ones((feat_mat.shape[0], static_vals.shape[1]))
                            * static_vals,
                        ),
                        dim=1,
                    )

            else:
                feat_mat = torch.diag(torch.diag(torch.ones_like(adj)))

            # Pads with inlet feature (if needed)
            if feat_mat.shape[0] == adj_norm.shape[0] - 1:
                feat_mat = torch.cat(
                    (torch.zeros((1, feat_mat.shape[1])), feat_mat),
                    dim=0,
                )

            # Checks if too many patients are being stored in RAM
            if len(self.g_prev_output) >= self.patients_in_RAM:
                self.g_prev_output.pop(0)
                self.g_prev_output_idx.discard(idx)
                self.g_prev_output_idx_map -= 1
                self.g_prev_output_idx_map[self.g_prev_output_idx_map < 0] = 0

            # Adds patient to RAM
            self.g_prev_output.append(copy.deepcopy(((feat_mat, adj_norm), adj)))
            self.g_prev_output_idx.add(idx)
            self.g_prev_output_idx_map[idx] = len(self.prev_output) - 1

        else:
            (feat_mat, adj_norm), adj = self.g_prev_output[
                self.g_prev_output_idx_map[idx]
            ]

        if self.norm_output:
            return (feat_mat, adj_norm), adj_norm
        return (feat_mat, adj_norm), adj

    def get_input_size(self):
        """Returns the number of channels of the feature matrix"""
        return self[0][0][0].shape[1]

    def get_norm_input(self, num_patients=None):
        if num_patients is None:
            num_patients = len(self)
        inputs = torch.zeros(
            (num_patients, self[0][0][0].shape[0], self[0][0][0].shape[1])
        )
        for i, data in enumerate(self):
            inputs[i, :, :] = data[0][0]
        self.target_mids = torch.mean(inputs, dim=(0, 1))
        self.target_ranges = torch.std(inputs, dim=(0, 1))
        return self.target_mids, self.target_ranges

    def to_hdf5(self, path, save_attrs=None):
        """Saves dataset attributes to a hdf5 file

        Returns:
            return value (bool) : True if successful, False otherwise.
        """
        ignore_keys = {
            "prev_output",
            "prev_output_idx",
            "prev_output_idx_map",
            "g_prev_output",
            "g_prev_output_idx",
            "g_prev_output_idx_map",
        }
        if save_attrs is None:
            save_attrs = [k for k in vars(self).keys() if k not in ignore_keys]
        return to_hdf5(self, path, save_attrs=save_attrs)


def pres_index(d, feat_mat, method="max"):
    """Calculate the pressure index (ignores Windkessel pressures).

    Args:
        d (dict) : A dictionary containing the model solutions ("solns") which in turn contains the pressure
            values ("P"). This is the dictionary returned by the RawData class.
        feat_mat (torch tensor) : The feature matrix for the patient.
        method (str, optional) : If "mean", calculates the pressure index by dividing the pressure range by
            the mean pressure. If "max", divides the pressure range by the maximum pressure.
    """
    mp_idx = get_vessel_midpoints(d["solns"]["global_elems"], offset=-1)
    p_mat = d["solns"]["P"][mp_idx, :]
    index = torch.max(p_mat, 1)[0] - torch.min(p_mat, 1)[0]
    if method == "max":
        div = torch.max
    elif method == "mean":
        div = torch.mean
    else:
        logger.error(f"Unrecognised method: {method}.")
        raise ValueError("Unrecognised method")
    div_nz = div(p_mat, 1)[0] != 0
    index[div_nz] /= div(p_mat, 1)[0][div_nz]
    index = index.unsqueeze(1).float()
    return index


def GraphPressureIndex(*args, **kwargs):
    """Get the pressure resistivity index dataset."""
    kwargs["soln_fields"] = ["P", "t", "global_elems"]
    return GraphMetricIndex(*args, metric=pres_index, **kwargs)


def GraphPressurePulsatilityIndex(*args, **kwargs):
    """Get the pressure pulsitility index dataset."""
    kwargs["soln_fields"] = ["P", "t", "global_elems"]

    def metric(*margs):
        return pres_index(*margs, method="mean")

    return GraphMetricIndex(*args, metric=metric, **kwargs)


def res_index(d, feat_mat, method="max"):
    """Calculate the resitivity/pulsitility index (ignores Windkessel pressures).

    Args:
        d (dict) : A dictionary containing the model solutions ("solns") which in turn contains the flow
            values ("Q"). This is the dictionary returned by the RawData class.
        feat_mat (torch tensor) : The feature matrix for the patient.
        method (str, optional) : If "mean", calculates the index by dividing the range by
            the mean. If "max", divides the range by the maximum.
    """
    # Calculates the resistivity index
    mp_idx = get_vessel_midpoints(d["solns"]["global_nodes"], offset=0)
    r_mat = d["solns"]["Q"][mp_idx, :]
    index = torch.max(r_mat, 1)[0] - torch.min(r_mat, 1)[0]
    max_nz = torch.max(r_mat, 1)[0] != 0
    if method == "max":
        div = torch.max
    elif method == "mean":
        div = torch.mean
    else:
        logger.error(f"Unrecognised method: {method}.")
        raise ValueError("Unrecognised method")
    index[max_nz] /= div(r_mat, 1)[0][max_nz]
    index = index.unsqueeze(1).float()
    return index


def GraphResistivityIndex(*args, **kwargs):
    """Get the resitivity index dataset."""
    kwargs["soln_fields"] = ["Q", "t", "global_nodes"]
    return GraphMetricIndex(*args, metric=res_index, **kwargs)


def GraphPulsatilityIndex(*args, **kwargs):
    """Get the pulsatility index dataset."""

    def metric(*margs):
        return res_index(*margs, method="mean")

    kwargs["soln_fields"] = ["Q", "t", "global_nodes"]
    return GraphMetricIndex(*args, metric=res_index, **kwargs)


class GraphMetricIndex(RawData):
    """Return the Pressure index for graph networks.

    All other arguments are passed to RawData

    """

    def __init__(
        self,
        *args,
        index_col="Vessel",
        daughter_cols=["Daughter 1", "Daughter 2", "Daughter 3"],
        weight_col="Length (cm)",
        norm_output=False,
        vessel=None,
        metric=pres_index,
        device=None,
        **kwargs,
    ):
        """Metric index for graph networks.

        Args:
            index_col (str, optional) : The index column name.
                Defaults to "Vessel".
            daughter_cols (list, optional) : The daughter column names.
                Defaults to ["Daughter 1", "Daughter 2", "Daughter 3"].
            weight_col (str, optional) : The weight column name.
                Defaults to "Length (cm)".
            patients_in_RAM (int, optional) : The number of patients to store in RAM.
                If None, will store all.
                Defaults to None.
            norm_output (bool, optional) : If True, will return the normalised feature matrix
                Defaults to False.
                Currently doesn't do anything and will return an error.
            vessel (int, optional) : The index of the vessel to return.
                If None, will return all vessels. Defaults to None.
            metric (function, optional) : The metric to return. Defaults to pres_index.
                The metric function must take the return dictionary and the feature matrix as
                an input and return an output.
        """

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Adds required columns
        self.drop_cols = []
        if "mesh_cols" in list(kwargs.keys()):
            mesh_cols = copy.deepcopy(kwargs["mesh_cols"])
            if weight_col not in mesh_cols and weight_col is not None:
                mesh_cols.append(weight_col)
                self.drop_cols.append(weight_col)
            if index_col not in mesh_cols:
                mesh_cols.append(index_col)
                self.drop_cols.append(index_col)
            for col in daughter_cols:
                if col not in mesh_cols:
                    mesh_cols.append(col)
                    self.drop_cols.append(col)
            kwargs["mesh_cols"] = mesh_cols

        # Gets normalisation flag
        self.norm_output = norm_output
        if norm_output:
            raise NotImplementedError("norm_output has not yet been implemented.")

        kwargs["flat_params"] = True
        kwargs["device"] = self.device
        super().__init__(*args, **kwargs)

        # Assigns attributes
        self.index_col = index_col
        self.daughter_cols = daughter_cols
        self.weight_col = weight_col
        self.vessel = vessel
        self.metric = metric

        # Stores data in RAM for the graph outputs
        self.g_prev_output = []
        self.g_prev_output_idx = set()
        self.g_prev_output_idx_map = np.zeros(len(self.patient_dir_list), dtype=int)

    def __getitem__(self, idx):
        if idx not in self.g_prev_output_idx:
            d = super().__getitem__(idx)
            graph = haffso.graphs.graph_from_df(
                d["mesh"],
                index_col=self.index_col,
                daughter_cols=self.daughter_cols,
                weight_cols=self.weight_col,
                add_inlet=False,
            )[self.weight_col]

            # Adjacency and degree matrix
            adj = nx.to_scipy_sparse_matrix(graph)
            adj += sp.sparse.eye(adj.shape[0])
            deg = np.array(adj.sum(1))

            # Calculating D^(-1/2) A D^(-1/2)
            # For now, uses dense matrix representation rather than sparse.
            # Although a sparse representation seems like the clearer choice
            # torch.sparse is currently in beta and moreover doesn't support torch.as_stridded
            # which is essential to the torch.matmul method, torch.spmm can be used but this
            # doesn't support batching.
            # Moreover the sparse matrix backend (SparseCPU) doesn't support GPU.
            # The options were as follows:
            #   1) Use SpraseCPU backend without batched data and GPU.
            #   2) Use CUDA backend with batched data but with out sparse matrix multiplication
            # Option 2 seems like the better option for now.
            deg_inv_sqrt = sp.sparse.diags(np.power(deg, -0.5).flatten())
            adj_norm = torch.tensor(
                adj.dot(deg_inv_sqrt).transpose().dot(deg_inv_sqrt).toarray(),
                dtype=torch.float,
                device=self.device,
            )
            adj = torch.tensor(adj.toarray(), dtype=torch.float, device=self.device)

            # Feature matrix
            feat_mat = torch.tensor(
                d["mesh"].drop(columns=[*self.drop_cols]).to_numpy(),
                dtype=torch.float,
                device=self.device,
            )

            # Augments the feature matrix with static values
            static_vals = torch.tensor(
                [v for v in d["params"].values()],
                device=self.device,
            ).unsqueeze(0)
            feat_mat = torch.cat(
                (
                    feat_mat,
                    torch.ones(
                        (feat_mat.shape[0], static_vals.shape[1]),
                        device=self.device,
                    )
                    * static_vals,
                ),
                dim=1,
            )

            metric = self.metric(d, feat_mat)

            # Checks if too many patients are being stored in RAM
            if len(self.g_prev_output) >= self.patients_in_RAM:
                self.g_prev_output.pop(0)
                self.g_prev_output_idx.discard(idx)
                self.g_prev_output_idx_map -= 1
                self.g_prev_output_idx_map[self.g_prev_output_idx_map < 0] = 0

            # Adds patient to RAM
            self.g_prev_output.append(copy.deepcopy(((feat_mat, adj_norm), metric)))
            self.g_prev_output_idx.add(idx)
            self.g_prev_output_idx_map[idx] = len(self.prev_output) - 1

        else:
            (feat_mat, adj_norm), metric = self.g_prev_output[
                self.g_prev_output_idx_map[idx]
            ]

        if self.vessel is not None:
            return (feat_mat, adj_norm), metric[self.vessel]
        return (feat_mat, adj_norm), metric

    def get_input_size(self):
        """Returns the number of channels of the feature matrix"""
        return self[0][0][0].shape[1]

    def get_norm_input(self, num_patients=None):
        if num_patients is None:
            num_patients = len(self)
        inputs = torch.zeros(
            (num_patients, self[0][0][0].shape[0], self[0][0][0].shape[1])
        )
        for i, data in zip(range(num_patients), self):
            inputs[i, :, :] = data[0][0]
        self.target_mids = torch.mean(inputs, dim=(0, 1))
        self.target_ranges = torch.std(inputs, dim=(0, 1))
        return self.target_mids, self.target_ranges

    def to_hdf5(self, path, save_attrs=None):
        """Saves dataset attributes to a hdf5 file

        Returns:
            return value (bool) : True if successful, False otherwise.
        """
        ignore_keys = {
            "prev_output",
            "prev_output_idx",
            "prev_output_idx_map",
            "g_prev_output",
            "g_prev_output_idx",
            "g_prev_output_idx_map",
            "metric",
        }
        if save_attrs is None:
            save_attrs = [k for k in vars(self).keys() if k not in ignore_keys]
        return to_hdf5(self, path, save_attrs=save_attrs)


class DistanceMatrixMesh(RawData):
    """Returns the mesh distance matrix

    All other arguments are passed to RawData

    Args:
        channels (list) : List of channel column names.
        index_col (str, optional) : The index column name.
            Defaults to "Vessel".
        daughter_cols (list, optional) : The daughter column names.
            Defaults to None.
    """

    def __init__(
        self,
        channels,
        *args,
        index_col="Vessel",
        daughter_cols=None,
        **kwargs,
    ):
        """Initialises the DistanceMatrixMesh"""

        super().__init__(*args, **kwargs)

        # Assigns attributes
        self.index_col = index_col
        self.daughter_cols = daughter_cols
        self.channels = channels if isinstance(channels, list or tuple) else [channels]

    def __getitem__(self, idx):
        d = super().__getitem__(idx)
        graph_dict = haffso.graphs.graph_from_df(
            d["mesh"],
            index_col=self.index_col,
            daughter_cols=self.daughter_cols,
            weight_cols=self.channels,
        )

        dist_mesh = torch.zeros(
            (len(self.channels), len(d["mesh"]) + 1, len(d["mesh"]) + 1),
            dtype=torch.float,
        )
        for i, col in enumerate(self.channels):
            dist_mesh[i, :, :] = torch.tensor(nx.floyd_warshall_numpy(graph_dict[col]))

        return dist_mesh

    def get_input_size(self):
        return self[0].shape

    def get_norm_input(self, num_patients=None):
        if num_patients is None:
            num_patients = len(self)
        inputs = torch.zeros((num_patients, *self.get_input_size()))
        for i, data in enumerate(self):
            inputs[i] = data
        self.target_mids = torch.mean(inputs, dim=0)
        self.target_ranges = torch.std(inputs, dim=0)
        return self.target_mids, self.target_ranges

    def to_hdf5(self, path, save_attrs=None):
        """Saves dataset attributes to a hdf5 file

        Returns:
            return value (bool) : True if successful, False otherwise.
        """
        ignore_keys = {"prev_output", "prev_output_idx", "prev_output_idx_map"}
        if save_attrs is None:
            save_attrs = [k for k in vars(self).keys() if k not in ignore_keys]
        return to_hdf5(self, path, save_attrs=save_attrs)


class AutoEncoderDataset(RawData):
    """Wraps around RawData class but outputs inflow coefficient data as separate data"""

    def __init__(
        self,
        *args,
        index=None,
        return_output=False,
        inflow_fields=None,
        target_mids=0,
        target_ranges=1,
        norm_output=False,
        **kwargs,
    ):
        """Data class for auto-encoders

        All non-recognised args and kwargs are passed to the RawData class

        Args:
            index (int, optional) : Input index to return. If None, returns all inputs. Else, will
                return a specific index only. Defaults to None.
            return_output (bool, optional) : If True, will return (inputs, inputs). Else will
                return inputs. This is to be used with supervised loss functions.
                Defaults to False.
            inflow_fields (list, optional) : The fields to extract to form the inflow data.
                If None, will set to:
                    inflow_fields = [
                        "delay_dur",
                        "pulse_dur",
                        "pulse_coef",
                        "sigma",
                        "notch_sharp",
                   ]
            target_mids (int, optional) : The mean to normalise the data by.
                Defaults to 0 (no normalisation).
            target_ranges (int, optional) : The range to normalise the data by.
                Defaults to 1 (no normalisation).
            norm_output (bool, optional) : If True, will normalise the output and update the
                target_mids and target_ranges.
        """

        if isinstance(index, str):
            index = ["params", "inflow", "mesh"].index(index)

        self.index = index
        self.return_output = return_output

        # Ensures that the parameters model parameters are not flattened
        kwargs["flat_params"] = False
        super().__init__(*args, **kwargs)
        if inflow_fields is None:
            self.inflow_fields = [
                "delay_dur",
                "pulse_dur",
                "pulse_coef",
            ]
        else:
            self.inflow_fields = inflow_fields

        # Scales the output
        # Temporarily defines target_mids and target_ranges for scaling
        t0, t1 = torch.tensor(0), torch.tensor(1)
        if self.index is None:
            self.target_mids, self.target_ranges = [t0, t0, t0], [t1, t1, t1]
        else:
            self.target_mids, self.target_ranges = t0, t1
        if norm_output and target_mids == 0 and target_ranges == 1:
            self.target_mids, self.target_ranges = self.get_norm_input()
        else:
            self.target_mids = self._format_scaling(target_mids)
            self.target_ranges = self._format_scaling(target_ranges)

    def normalise(self, inputs, mids, ranges):
        def _norm(x, m, r):
            norm = x - m
            norm[r != 0] /= r[r != 0]
            return norm

        if self.index is None:
            return [_norm(x, mids[i], ranges[i]) for i, x in enumerate(inputs)]
        return _norm(inputs, torch.tensor(mids.tolist()), torch.tensor(ranges.tolist()))

    def _format_scaling(self, param):
        if isinstance(param, (int, float)):
            if self.index is None:
                return TensorList([torch.tensor(param) for _ in range(3)])
            elif self.return_output:
                return torch.ones(self[0][0].size()[0]) * param
            return torch.ones(self[0].size()[0]) * param
        return torch.tensor(param)

    def __getitem__(self, *args):
        # Gets Raw output and splits into "params", "mesh" and "inflow"
        d = super().__getitem__(*args)
        d["inflow"] = _get_model_params(
            {f: d["params"].pop(f) for f in self.inflow_fields},
            flat=True,
        )
        d.pop("solns")

        rtn = [
            torch.tensor(list(d["params"].values())),
            torch.tensor(list(d["inflow"].values())),
        ]
        rtn.append(torch.tensor(d["mesh"].values.flatten()))

        if self.index is None:
            rtn = tuple(rtn)
        else:
            rtn = rtn[self.index]

        if self.return_output:
            return (rtn, self.normalise(rtn, self.target_mids, self.target_ranges))
        return rtn

    def get_input_size(self):
        if self.return_output:
            inputs, _ = self[0]
        else:
            inputs = self[0]
        if self.index is None:
            return [d.size()[0] for d in inputs]
        return inputs.size()[0]

    def get_norm_input(self, num_patients=None):
        if num_patients is None:
            num_patients = len(self)
        indexes = range(num_patients)
        input_size = self.get_input_size()
        input_size = [input_size] if not isinstance(input_size, list) else input_size
        num_inputs = len(input_size)
        input_samples = [
            torch.zeros((len(indexes), input_size[i])) for i in range(num_inputs)
        ]
        if num_inputs == 1:
            for idx in indexes:
                if self.return_output:
                    input_samples[0][idx, :] = self[idx][0]
                else:
                    input_samples[0][idx, :] = self[idx]
        else:
            for i in range(num_inputs):
                for idx in indexes:
                    if self.return_output:
                        input_samples[i][idx, :] = self[idx][0][i]
                    else:
                        input_samples[i][idx, :] = self[idx][i]

        mids = [torch.mean(s, dim=0) for s in input_samples]
        ranges = [torch.std(s, dim=0) for s in input_samples]
        return (TensorList(mids), TensorList(ranges))

    def to_hdf5(self, path, save_attrs=None):
        """Saves dataset attributes to a hdf5 file

        Returns:
            return value (bool) : True if successful, False otherwise.
        """
        ignore_keys = {"prev_output", "prev_output_idx", "prev_output_idx_map"}
        if save_attrs is None:
            save_attrs = [k for k in vars(self).keys() if k not in ignore_keys]
        return to_hdf5(self, path, save_attrs=save_attrs)


class PointwiseMetaEncoderData(RawData):
    """Wraps around the RawData formatting for auto-encoders"""

    def __init__(
        self,
        *args,
        inflow_fields=None,
        target_mids=0,
        target_ranges=1,
        vessels=None,
        vessel_x_pos=None,
        patients_in_RAM=None,
        **kwargs,
    ):
        """Data class for Pointwise MetaNet encoders

        All non-recognised args and kwargs are passed to the RawData class

        Args:
            target_mids (int, optional) : The mean to normalise the data by.
                Defaults to 0 (no normalisation).
            target_ranges (int, optional) : The range to normalise the data by.
                Defaults to 1 (no normalisation).
            norm_output (bool, optional) : If True, will normalise the output and update the
                target_mids and target_ranges.
        """
        kwargs["flat_params"] = False
        kwargs["soln_fields"] = ["P", "t", "global_elems"]
        super().__init__(*args, **kwargs)

        # Defines inflow fields
        if inflow_fields is None:
            self.inflow_fields = [
                "delay_dur",
                "pulse_dur",
                "pulse_coef",
            ]
        else:
            self.inflow_fields = inflow_fields

        # Gets overview of data shape
        self.num_t_per_patient = torch.zeros(super().__len__(), dtype=torch.long)
        self.num_x_per_patient = torch.zeros(super().__len__(), dtype=torch.long)
        self.num_elems_per_patient = torch.zeros(super().__len__(), dtype=torch.long)
        self.vessel_boundaries, offset = [], -1
        for i in range(super().__len__()):
            # Number of elements
            vessel_boundaries = super().__getitem__(i)["solns"]["global_elems"] + offset
            soln = super().__getitem__(i)["solns"]["P"][: vessel_boundaries[-1, -1], :]
            self.num_t_per_patient[i] = soln.shape[1]

            # Vessel boundaries
            if vessels is not None:
                vessel_boundaries = vessel_boundaries[vessels]
            self.vessel_boundaries.append(vessel_boundaries)

            # Vessel axial position
            if vessel_x_pos is not None:
                self.num_x_per_patient[i] = vessel_boundaries.shape[0]
            else:
                self.num_x_per_patient[i] = torch.sum(
                    vessel_boundaries[:, 1] - vessel_boundaries[:, 0] + 1
                )

            # Total number of elements per patient
            self.num_elems_per_patient[i] = (
                self.num_x_per_patient[i] * self.num_t_per_patient[i]
            )

        # Target mids currently do nothing as there shouldn't be any need to normalise the
        # output data.
        if target_mids != 0 or target_ranges != 1:
            logger.warning(
                "Currently target_mids and target_ranges do nothing "
                "but are left as placeholders for potential future usage "
                "and for integration into the current training script."
            )
        self.target_mids = torch.zeros(1)
        self.target_ranges = torch.ones(1)

        # Stores previous patient data to avoid high I/O
        self.patients_in_RAM = (
            patients_in_RAM if patients_in_RAM is not None else super().__len__()
        )
        self.prev_p_idx = []
        self.prev_p_idx_mapping = np.zeros(len(self.patient_dir_list), dtype=int)
        self.prev_rawdict = []

    def __len__(self):
        return torch.sum(self.num_elems_per_patient)

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)

        # Gets associated indexes
        cum_elems_per_patient = torch.cumsum(self.num_elems_per_patient, dim=0)
        patient_idx = torch.sum(idx - cum_elems_per_patient >= 0, dtype=torch.long)
        flat_idx = (
            idx - cum_elems_per_patient[patient_idx - 1] if patient_idx != 0 else idx
        )
        t_idx = flat_idx % self.num_t_per_patient[patient_idx]

        x_segment = torch.div(
            flat_idx, self.num_t_per_patient[patient_idx], rounding_mode="floor"
        )
        vessel = torch.sum(self.vessel_boundaries[patient_idx][:, 0] <= x_segment) - 1
        vessel_x_pos = torch.div(
            x_segment - self.vessel_boundaries[patient_idx][vessel, 0],
            (
                1
                + self.vessel_boundaries[patient_idx][vessel, 1]
                - self.vessel_boundaries[patient_idx][vessel, 0]
            ),
        )

        if patient_idx in self.prev_p_idx:
            # Loads the inputs and outputs
            list_idx = self.prev_p_idx_mapping[patient_idx]
            raw_dict = self.prev_rawdict[list_idx]

        else:
            # Gets the inputs and outputs
            raw_dict = super().__getitem__(patient_idx)
            raw_dict["inflow"] = _get_model_params(
                {f: raw_dict["params"].pop(f) for f in self.inflow_fields},
                flat=True,
            )

            # Checks if the list is too long
            if len(self.prev_p_idx) >= self.patients_in_RAM:
                self.prev_p_idx.pop(0)
                self.prev_p_idx_mapping -= 1
                self.prev_p_idx_mapping[self.prev_p_idx_mapping < 0] = 0

                self.prev_rawdict.pop(0)

            # Adds to list
            self.prev_p_idx.append(patient_idx)
            self.prev_p_idx_mapping[patient_idx] = len(self.prev_p_idx) - 1
            self.prev_rawdict.append(copy.deepcopy(raw_dict))

        inputs = [
            torch.tensor(list(raw_dict["params"].values())),
            torch.tensor(list(raw_dict["inflow"].values())),
            torch.tensor(raw_dict["mesh"].values.flatten()),
            vessel.unsqueeze(0),
            vessel_x_pos.unsqueeze(0),
            raw_dict["solns"]["t"][t_idx].clone().detach().unsqueeze(0),
        ]

        output = raw_dict["solns"]["P"].flatten()[flat_idx]

        return (inputs, output)

    def get_input_size(self):
        """Gets the size of each item in the input"""
        return [i.size()[0] for i in self[0][0]]

    def get_norm_input(self):
        """Gets the mean and std of each item in the input"""
        norm_inputs = []
        indexes = self.num_elems_per_patient - 1
        for input_size in self.get_input_size():
            norm_inputs.append(torch.zeros((len(indexes), input_size)))

        for t, idx in enumerate(indexes):
            for i, _input in enumerate(self[idx][0]):
                norm_inputs[i][t, :] = _input

        mids = []
        ranges = []
        for _input in norm_inputs:
            mids.append(torch.mean(_input, dim=0))
            ranges.append(torch.std(_input, dim=0))

        return (TensorList(mids), TensorList(ranges))

    def to_hdf5(self, path, save_attrs=None):
        """Saves the data class to a hdf5 file"""
        ignore_keys = {
            "prev_output",
            "prev_output_idx",
            "prev_output_idx_map",
            "prev_p_idx",
            "prev_p_idx_mapping",
            "prev_rawdict",
        }
        if save_attrs is None:
            save_attrs = [k for k in vars(self).keys() if k not in ignore_keys]
        return to_hdf5(self, path, save_attrs=save_attrs)


class Full_Field_Dataset(torch.utils.data.Dataset):
    """Loads in point wise pressure/flow values."""

    def __init__(
        self,
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        use_pressure=True,
        model_params_file="model_params.toml",
        mesh_file="mesh.csv",
        solutions_file="solution.hdf5",
        variable_cols=[
            ["Initial radius (cm)", "Initial radius STDEV (cm)"],
            ["Final radius (cm)", "Final radius STDEV (cm)"],
        ],
        var_mean=None,
        var_stdev=None,
        fields=None,
        output_dims=None,
    ):
        """
        Args:
            patient_dir_list (list) : A list of the patient directories in the dataset.
            global_model_params_path (str) : Path to the global model parameters file - used
                for mean normalisation and feature scaling.
            global_mesh_path (str) : Path to the global mesh file - used for mean normalisation
                and feature scaling.
            use_pressure (bool) : If true, loads pressure values, else loads flow values.
                Defaults to True.
            model_params_file (str) : The filename of the patient model parameters toml file in
                the patient directory.
                Defaults to "model_params_file".
            mesh_file (str) : The filename of the patient mesh csv file in the patient
                directory.
                Defaults to "mesh.csv".
            solutions_file (str) : The filename of the patient solutions hdf5 file in the patient
                directory.
                Defaults to "solution.hdf5".
            variable_cols (list, optional) : A list of the variable columns.
                List is expect to be a list of lists. That is, each item in
                variable_cols is expected to have the format:
                    [mean_col_index, stdev_col_index].
                Index can either be int or string.
                Defaults to
                [
                    ["Initial radius (cm)", "Initial radius STDEV (cm)"],
                    ["Final radius (cm)", "Final radius STDEV (cm)"],
                ]
            var_mean (float, optional) : The mean for the variable output.
                If None, will calculate the mean from the first patient.
                Defaults to None.
            var_stdev (float, optional) : The standard deviation for the variable output.
                If None, will calculate the standard deviation from the first patient.
                Defaults to None.
            fields (list, optional) : List of model parameter fields to include
                as an output.
                If None, then includes all fields.
                Defaults to None.
            output_dims (list, optional) : The desired output dimensions of the image.
                If None, will use the loaded in image size.
                If not None, will interpolate the image to obtain the desired size.
                Defaults to None.
        """

        # Assigns class parameters
        self.patient_dir_list = patient_dir_list
        self.global_model_params_path = global_model_params_path
        self.global_mesh_path = global_mesh_path
        self.use_pressure = use_pressure
        self.toml_file = model_params_file
        self.mesh_file = mesh_file
        self.soln_file = solutions_file
        self.variable_cols = np.array(variable_cols)
        if (
            not isinstance(fields, np.ndarray)
            and not isinstance(fields, list)
            and not isinstance(fields, tuple)
            and not isinstance(fields, type(None))
        ):
            fields = [fields]
        self.fields = fields
        self.output_dims = output_dims

        # Loads in model and mesh parameters
        # Gets mean and stdev
        self.mp_dist = self.get_distribution_from_toml(
            global_model_params_path, get_headers=True
        )
        self.mesh_dist = self.get_distribution_from_excel(
            global_mesh_path, variable_cols
        )

        # Sets whether to predict pressure or flow and the accompanying vessel
        # boundary positions
        self.var, v_bound = (
            ("P", "global_elems") if use_pressure else ("Q", "global_nodes")
        )

        # Loads in shapes for all patients
        self.no_samples_per_patient = np.zeros(len(patient_dir_list), dtype=int)
        patient_soln_file = os.path.join(patient_dir_list[0], solutions_file)
        with h5py.File(patient_soln_file, mode="r") as f:
            # Gets the mean and stdev for the first patient
            self.var_mean = var_mean if var_mean else np.mean(f[self.var])
            self.var_stdev = var_stdev if var_stdev else np.std(f[self.var])

        self.no_patients = len(patient_dir_list)

        # TODO:Saves the headers for later interpretation
        self.headers = self.get_headers()

    def __len__(self):
        return self.no_patients

    def __getitem__(self, idx):
        # Loads patient parameters from file
        soln_file = os.path.join(self.patient_dir_list[idx], self.soln_file)

        with h5py.File(soln_file, mode="r") as f:
            p_input = np.array(f[self.var])

        # Mean normalises and feature scales
        p_input -= self.var_mean
        p_input /= self.var_stdev

        # Gets the outputs
        toml_file = os.path.join(self.patient_dir_list[idx], self.toml_file)

        # Gets the relevant fields
        if isinstance(self.fields, type(None)):
            p_output = self.get_distribution_from_toml(toml_file)[:, 0]
            p_output -= self.mp_dist[:, 0]
            p_output /= self.mp_dist[:, 1]

        else:
            mp_output = toml.load(toml_file)
            p_output = np.array([mp_output[field] for field in self.fields])
            field_pos = np.array(
                [i for i, val in enumerate(mp_output) if val in self.fields]
            )
            p_output -= self.mp_dist[field_pos, 0]
            p_output /= self.mp_dist[field_pos, 1]

        # Interpolates the image into the correct shape (if needed)
        if not isinstance(self.output_dims, type(None)):
            p_input = interpolate_image(p_input, self.output_dims)

        # Reshape to have a channel
        p_input = p_input[None, :, :]

        return p_input, p_output

    def get_distribution_from_toml(self, toml_file, get_headers=False):
        return get_distribution_from_toml(self, toml_file, get_headers)

    def get_distribution_from_excel(self, mesh_file, variable_cols, sheet=0):
        return get_distribution_from_excel(self, mesh_file, variable_cols, sheet=sheet)

    def get_mesh_headers(self, column_headers, vessel_indexes):
        """Gets the mesh headers.

        Args:
            column_headers (ndarray) : Numpy array of the column headers.
            vessel_indexes (ndarray) : Numpy array of the vessel_indexes.

        Returns:
            mesh_headers (ndarray) : Headers for mesh file
        """

        mesh_headers = []
        for header in column_headers:
            for idx in vessel_indexes:
                mesh_headers.append(f"{header}_v{str(idx)}")

        return np.array(mesh_headers)

    def get_headers(self):
        """Gets the input headers"""

        mesh_headers = self.get_mesh_headers(
            self.variable_cols[:, 0], self.vessel_indexes
        )
        headers = np.concatenate(
            (
                self.mp_headers,
                mesh_headers,
                np.array(["x"]),
                np.array(["t"]),
            )
        )

        return headers

    def to_hdf5(self, filename, save_attrs=None):
        """Saves dataset attributes to a hdf5 file

        Returns:
            return value (bool) : True if successful, False otherwise.
        """

        if isinstance(save_attrs, type(None)):
            save_attrs = [
                "patient_dir_list",
                "global_model_params_path",
                "global_mesh_path",
                "use_pressure",
                "toml_file",
                "mesh_file",
                "soln_file",
                "variable_cols",
                "headers",
                "var_mean",
                "var_stdev",
                "fields",
            ]

        return to_hdf5(self, filename, save_attrs)


class FourierPressureData(torch.utils.data.Dataset):
    """Class for the Fourier dataset"""

    def __init__(
        self,
        patient_dir_list,
        model_params_file="model_params.toml",
        mesh_file="mesh.csv",
        solutions_file="solution.hdf5",
        mesh_cols=None,
        fields=None,
        vessels=None,
        vessel_x_pos=None,
        patients_in_RAM=None,
        num_coefs=None,
        target_mids=0,
        target_ranges=1,
        norm_output=False,
    ):
        """
        Args:
            patient_dir_list (list) : A list of the patient directories in the dataset.
            model_params_file (str) : The filename of the patient model parameters toml file in
                the patient directory.
                Defaults to "model_params_file".
            mesh_file (str) : The filename of the patient mesh csv file in the patient
                directory.
                Defaults to "mesh.csv".
            solutions_file (str) : The filename of the patient solutions hdf5 file in the patient
                directory.
                Defaults to "solution.hdf5".
            mesh_cols (list, optional) : A list of the mesh columns to include.
                If None, includes all columns.
                Defaults to None.
            fields (list, optional) : List of model parameter fields to include
                as an output.
                If None, then includes all fields.
                Defaults to None.
            vessels (list, optional) : A list of vessels indexes to include in the dataset.
                If None, then uses all vessels.
                Defaults to None.
            vessel_x_pos (float, optional) : Only gets x at a specific point along each vessel.
                If None, then gets the entirety of the vessel.
                Defaults to None.
            patients_in_RAM (int, optional) : Number of patients to store in RAM
                Defaults to 100.
            num_coefs (int, optional) : How many Fourier coefficients to fit to the pressure wave.
                If None, will output transient (time series) signal.
                Defaults to None.
        """
        self.patient_dir_list = patient_dir_list
        self.model_params_file = model_params_file
        self.mesh_file = mesh_file
        self.solutions_file = solutions_file
        self.mesh_cols = mesh_cols
        self.fields = _get_fields(fields)
        self.vessels = vessels
        self.vessel_x_pos = vessel_x_pos
        self.patients_in_RAM = (
            patients_in_RAM if patients_in_RAM is not None else len(patient_dir_list)
        )
        self.num_coefs = num_coefs

        # Gets the dataset shape
        self.vessel_boundaries = []
        self.num_elems_per_patient = []
        self.var, v_bound, bound_offset = "P", "global_elems", -1
        for p_dir in patient_dir_list:
            patient_soln_file = os.path.join(p_dir, solutions_file)
            with h5py.File(patient_soln_file, mode="r") as f:
                vessel_boundaries = torch.tensor(f[v_bound][:] + bound_offset)
                if vessels is not None:
                    vessel_boundaries = vessel_boundaries[vessels]
                self.vessel_boundaries.append(vessel_boundaries)
                if vessel_x_pos is not None:
                    self.num_elems_per_patient.append(vessel_boundaries.shape[0])
                else:
                    self.num_elems_per_patient.append(
                        torch.sum(vessel_boundaries[:, 1] - vessel_boundaries[:, 0] + 1)
                    )

        self.no_patients = len(patient_dir_list)

        # Stores previous patient data to avoid high I/O
        self.prev_p_idx = []
        self.prev_p_idx_mapping = np.zeros(len(patient_dir_list), dtype=int)
        self.prev_t = []
        self.prev_inputs = []
        self.prev_p_outputs = []

        # Scales outputs
        if not isinstance(target_ranges, (float, int)):
            target_ranges[target_ranges == 0] = 1
        elif num_coefs is not None:
            target_ranges = torch.zeros(num_coefs) + target_ranges
        else:
            target_ranges = torch.tensor(target_ranges)

        if isinstance(target_mids, (float, int)):
            if num_coefs is not None:
                target_mids = torch.zeros(num_coefs) + target_mids
            else:
                target_mids = torch.tensor(target_mids)

        if not isinstance(target_ranges, torch.Tensor):
            target_ranges = torch.tensor(target_ranges)
        if not isinstance(target_mids, torch.Tensor):
            target_mids = torch.tensor(target_mids)

        self.target_ranges = target_ranges
        self.target_mids = target_mids

        # Calculates the normalisation of the output and updates mids and ranges
        if norm_output:
            self.norm_output()

    def norm_output(self, num_patients=None):
        """Normalises the output"""

        if num_patients is None:
            num_patients = len(self.patient_dir_list)
        indexes = range(sum(self.num_elems_per_patient[:num_patients]))
        output_sample = torch.zeros((len(indexes), self.num_coefs))
        for idx in indexes:
            _, output_sample[idx, :] = self[idx]

        self.target_mids = torch.mean(output_sample, dim=0)
        self.target_ranges = torch.std(output_sample, dim=0)
        self.target_ranges[self.target_ranges == 0] = 1
        return (self.target_mids, self.target_ranges)

    def get_norm_input(self, num_patients=None):
        """Gets the normalisation of the input"""
        if num_patients is None:
            num_patients = len(self.patient_dir_list)
        indexes = range(num_patients)
        input_sample = torch.zeros((len(indexes), self.get_input_size()))
        for idx in indexes:
            input_sample[idx, :] = torch.cat(self.get_data(idx, 0)[0][:3])

        mids = torch.mean(input_sample, dim=0)
        ranges = torch.std(input_sample, dim=0)
        ranges[ranges == 0] = 1
        return (mids, ranges)

    def get_input_size(self):
        """Gets the input size"""
        inputs, _ = self[0]
        if self.num_coefs is None:
            inputs = inputs[
                :-1
            ]  # Removes time from input (as passed directly to basis function).
        return sum([item.size()[0] for item in inputs])

    def scale_target(self, target):
        """Scales the target according to target midpoints and ranges"""
        return (target - self.target_mids) / self.target_ranges

    def __len__(self):
        """Gets the dataset length"""
        return sum(self.num_elems_per_patient)

    def get_x_index(self, patient_idx, x_pos):
        vb = self.vessel_boundaries[patient_idx]
        indexes = list((x_pos * (vb[:, 1] - vb[:, 0]) + vb[:, 0]).int().detach().cpu())
        return indexes

    def get_data(self, patient_idx, x_idx):
        # Uses previous patient if possible
        if patient_idx in self.prev_p_idx:
            # Gets patient inputs
            list_idx = self.prev_p_idx_mapping[patient_idx]
            inputs = torch.clone(self.prev_inputs[list_idx])
            t_axis = torch.clone(self.prev_t[list_idx])

            # Gets outputs
            output = self.prev_p_outputs[list_idx][x_idx, :]
            if self.num_coefs is not None:
                output = haffso.basis.get_fourier_fit(output, max_coefs=self.num_coefs)

        # Loads patient data from file
        else:
            toml_file = os.path.join(
                self.patient_dir_list[patient_idx], self.model_params_file
            )
            mesh_file = os.path.join(self.patient_dir_list[patient_idx], self.mesh_file)
            soln_file = os.path.join(
                self.patient_dir_list[patient_idx], self.solutions_file
            )

            model_param_inputs = get_distribution_from_toml(self, toml_file)[:, 0]
            mesh_inputs = _get_mesh_cols(self.mesh_cols, mesh_file)

            inputs = torch.cat(
                (torch.tensor(model_param_inputs), torch.tensor(mesh_inputs))
            ).float()
            with h5py.File(soln_file, mode="r") as file:
                patient_output = torch.tensor(file[self.var][:], dtype=torch.float)
                t_axis = torch.tensor(file["t"], dtype=torch.double)[:]

            output = patient_output[x_idx, :]
            if self.num_coefs is not None:
                output = haffso.basis.get_fourier_fit(output, max_coefs=self.num_coefs)

            # Pops the list
            if len(self.prev_p_idx) >= self.patients_in_RAM:
                self.prev_p_idx.pop(0)
                self.prev_p_idx_mapping -= 1
                self.prev_p_idx_mapping[self.prev_p_idx_mapping < 0] = 0

                self.prev_inputs.pop(0)
                self.prev_t.pop(0)
                self.prev_p_outputs.pop(0)

            # Adds to list
            self.prev_p_idx.append(patient_idx)
            self.prev_p_idx_mapping[patient_idx] = len(self.prev_p_idx) - 1

            self.prev_inputs.append(torch.clone(inputs))
            self.prev_p_outputs.append(torch.clone(patient_output))
            self.prev_t.append(torch.clone(t_axis))

        # Gets vessel position and axial position along vessel
        vessel_idx = (
            torch.sum(
                x_idx > self.vessel_boundaries[patient_idx][:, 1],
            )
            .unsqueeze(0)
            .float()
        )
        v_idx = vessel_idx.long()
        vessel_x_pos = torch.tensor(
            [  # Gets axial position along vessel (0 for start 1 for end).
                (x_idx - self.vessel_boundaries[patient_idx][v_idx, 0])
                / (
                    self.vessel_boundaries[patient_idx][v_idx, 1]
                    - self.vessel_boundaries[patient_idx][v_idx, 0]
                )
            ]
        ).float()

        # Scales the target
        output = self.scale_target(output)

        if self.num_coefs is not None:
            return (inputs, vessel_idx, vessel_x_pos), output
        return (inputs, vessel_idx, vessel_x_pos, t_axis), output

    def __getitem__(self, idx):
        """Gets an item from the dataset"""
        # Re-indexes for negative indexes
        if idx < 0:
            idx = self.__len__() + idx

        # Gets the patient and x index
        cum_elems_per_patient = np.cumsum(self.num_elems_per_patient)
        patient_idx = np.sum(idx - cum_elems_per_patient >= 0, dtype=int)
        x_idx = idx - np.sum(self.num_elems_per_patient[:patient_idx], dtype=int)

        return self.get_data(patient_idx, x_idx)

    def to_hdf5(self, filename, save_attrs=None):
        """Saves dataset attributes to a hdf5 file

        Returns:
            return value (bool) : True if successful, False otherwise.
        """

        if isinstance(save_attrs, type(None)):
            save_attrs = [
                "patient_dir_list",
                "model_params_file",
                "mesh_file",
                "solutions_file",
                "mesh_cols",
                "fields",
                "vessels",
                "vessel_x_pos",
            ]

        return to_hdf5(self, filename, save_attrs)


class PointwisePresData(FourierPressureData):
    """Loads in point wise pressure/flow values."""

    def __init__(
        self,
        patient_dir_list,
        **kwargs,
    ):
        """
        Args:
            patient_dir_list (list) : A list of the patient directories in the dataset.
            **model_params_file (str, optional) : Filename of the patient model parameters toml
                file in the patient directory.  Defaults to "model_params_file".
            **mesh_file (str) : The filename of the patient mesh csv file in the patient directory.
                Defaults to "mesh.csv".
            **solutions_file (str) : The filename of the patient solutions hdf5 file in the patient
                directory.
                Defaults to "solution.hdf5".
            **mesh_cols (list, optional) : A list of the mesh columns to include.
                If None, includes all columns.
                Defaults to None.
            **fields (list, optional) : List of model parameter fields to include
                as an output.  If None, then includes all fields.
                Defaults to None.
            **vessels (list, optional) : A list of vessels indexes to include in the dataset.
                If None, then uses all vessels.
                Defaults to None.
            **vessel_x_pos (float, optional) : Only gets x at a specific point along each vessel.
                If None, then gets the entirety of the vessel.
                Defaults to None.
            **patients_in_RAM (int, optional) : Number of patients to store in RAM
                Defaults to 10.
        """
        super().__init__(patient_dir_list, **kwargs, num_coefs=None)
        self.fourier = FourierPressureData(patient_dir_list, **kwargs, num_coefs=None)

        # Gets number of time axis per patient
        self.num_t_per_patient = []
        t_field = "t"
        for p_dir in patient_dir_list:
            patient_soln_file = os.path.join(p_dir, self.solutions_file)
            with h5py.File(patient_soln_file, mode="r") as file:
                self.num_t_per_patient.append(
                    torch.numel(torch.tensor(file[t_field][:]))
                )
        self.num_ttl_per_patient = []
        for i, num_t in enumerate(self.num_t_per_patient):
            self.num_ttl_per_patient.append(num_t * self.num_elems_per_patient[i])

    def get_norm_input(self, num_patients=None):
        """Gets the normalisation of the input"""
        if num_patients is None:
            num_patients = len(self.patient_dir_list)
        indexes = torch.multinomial(
            torch.arange(len(self), dtype=torch.float),
            num_samples=num_patients,
            replacement=False,
        )
        input_sample = torch.zeros((len(indexes), self.get_input_size()))
        for i, idx in enumerate(indexes):
            input_sample[i, :] = torch.cat(self[idx][0])

        mids = torch.mean(input_sample, dim=0)
        ranges = torch.std(input_sample, dim=0)
        ranges[ranges == 0] = 1
        return (mids, ranges)

    def get_input_size(self):
        """Gets the input size"""
        inputs, _ = self[0]
        return sum([item.size()[0] for item in inputs])

    def __len__(self):
        """Gets the dataset length"""
        return sum(self.num_ttl_per_patient)

    def __getitem__(self, idx):
        # Re-indexes for negative indexes
        if idx < 0:
            idx = len(self) + idx

        # Gets the patient, x and t index
        num_ttl_per_patient = torch.tensor(self.num_ttl_per_patient)
        cum_ttl_per_patient = torch.cumsum(num_ttl_per_patient, 0)
        p_idx = torch.sum(idx - cum_ttl_per_patient >= 0, dtype=int)
        x_idx = torch.div(
            idx - torch.sum(num_ttl_per_patient[:p_idx], dtype=int),
            self.num_t_per_patient[p_idx],
            rounding_mode="trunc",
        )
        t_idx = (
            idx
            - torch.sum(num_ttl_per_patient[:p_idx], dtype=int)
            - x_idx * self.num_t_per_patient[p_idx]
        )

        (inputs, vessel_idx, vessel_x_pos, t_axis), output = self.get_data(p_idx, x_idx)

        # Formats dimensions
        t_val = t_axis[t_idx].unsqueeze(0)
        output_val = output[t_idx].unsqueeze(0)

        return (inputs, vessel_idx, vessel_x_pos, t_val), output_val


################### FUNCTIONS ###################


def _get_model_params(file, fields=None, sep="_", flat=True):
    # If file is a string, opens the file if a dict
    if isinstance(file, str):
        param_dict = toml.load(file)
    elif isinstance(file, dict):
        param_dict = file
    else:
        logger.critical(
            "Can not interpret %s (type = %s) expected type to be dict or string."
            % (file, type(file))
        )
        raise TypeError("Unexpected type")

    # Selects only desired fields
    if fields is None:
        fields = param_dict.keys()
    param_dict = {f: param_dict[f] for f in fields}

    if flat:
        for field in list(param_dict.keys()):
            if isinstance(param_dict[field], list):
                param_dict[field] = {i: val for i, val in enumerate(param_dict[field])}
        return pd.json_normalize(param_dict, sep=sep).to_dict(orient="records")[0]
    return param_dict


def _read_tabular(file, cols=None, sheet=0):
    if file.split(".")[-1] == "csv":
        table = pd.read_csv(file)
    else:
        table = pd.read_excel(file, sheet_name=sheet)

    if isinstance(cols, type(None)):
        cols = table.columns

    return table[cols]


def _get_mesh_cols(cols, file, sheet=0):
    """Gets a vector of all the mesh columns from a file"""

    # Gets file name
    mesh = _read_tabular(file, cols, sheet)

    return mesh.values.flatten()


def _get_fields(fields):
    """Formats variable fields"""
    if (
        not isinstance(fields, np.ndarray)
        and not isinstance(fields, list)
        and not isinstance(fields, tuple)
        and not isinstance(fields, type(None))
    ):
        fields = [fields]
    return fields


def get_distribution_from_toml(dset, toml_file, get_headers=False):
    """Gets mean and standard deviation form the global model parameters toml file.

    Args:
        toml_file (str) : Path to the toml file.
        get_headers (bool) : Whether to get the distribution headers.

    Returns:
        dist_array (ndarray) : An array where each column is a [mean, stdev] pair and
            for a given key.
    """

    dist_dict = toml.load(toml_file)
    dist_list = []

    if get_headers:
        dist_headers = []

    for key in dist_dict:
        value = dist_dict[key]

        # Checks if the value is a variable
        if isinstance(value, list):
            if len(value) == 2:
                dist_list.append(value)
                if get_headers:
                    dist_headers.append(key)

            elif len(value) == 1:
                # stdev could be any number as mean will be zero
                dist_list.append([value, 1])
                if get_headers:
                    dist_headers.append(key)

            # Assumes value is list of lists
            else:
                for i, item in enumerate(value):
                    if isinstance(item, list):
                        if len(item) == 2:
                            dist_list.append(item)
                        elif len(item) == 1:
                            dist_list.append([item, 1])

                        else:
                            logger.critical(
                                f"{key} has value {value}\n"
                                f"Expected size of 1 or 2 but got {len(value)}\n"
                            )
                            raise NotImplementedError
                    else:
                        dist_list.append([item, 1])

                    if get_headers:
                        dist_headers.append(f"{key}_{i}")
        else:
            dist_list.append([value, 1])
            if get_headers:
                dist_headers.append(key)

    if get_headers:
        dset.mp_headers = np.array(dist_headers)
    return np.array(dist_list, ndmin=2)


def get_distribution_from_excel(dset, mesh_file, variable_cols, sheet=0):
    """Gets a distribution of means and standard deviations from an excel file.

    Args:
        mesh_file (str) : Path to the global mesh file.
        variable_cols (list) : A list of the variable columns where each item is of the format
            [mean column name, associated standard deviation column name].
        sheet (int) : Index of the mesh data in the excel file.
            Defaults to 0.
    Returns:
        dist_array (ndarray) : An array where each column is a [mean, stdev] pair and
            for a given feature.
    """

    if mesh_file.split(".")[-1] == "csv":
        mesh = pd.read_csv(mesh_file)
    else:
        mesh = pd.read_excel(mesh_file, sheet_name=sheet)

    v_indexes = np.array(mesh.index)

    # Assumes list elements are all of the same size/length
    dist_array = np.zeros(
        (len(variable_cols), v_indexes.size, np.size(variable_cols[0]))
    )

    for i in range(len(variable_cols)):
        dist_array[i, :, :] = np.array(mesh[variable_cols[i]]).reshape(
            (dist_array.shape[1], dist_array.shape[2]),
            order="C",
        )
    dist_array = dist_array.reshape(
        (int(len(variable_cols) * v_indexes.size), np.size(variable_cols[0])),
        order="C",
    )

    dset.vessel_indexes = v_indexes

    return dist_array


def to_hdf5(dset, filename, save_attrs=None):
    """Saves dataset attributes to a hdf5 file

    Saves the following features to a hdf5 file:
        - patient_dir_list
        - global_model_params_path
        - global_mesh_path
        - use_pressure
        - toml_file
        - mesh_file
        - soln_file
        - variable_cols
        - headers
        - var_mean
        - var_stdev

    Args
        filename (str) : Path of the hdf5 file to save.
        save_attrs (list) : A list of attributes to save.
            If None, loads the default save attributes.
            Defaults to None.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    if isinstance(save_attrs, type(None)):
        save_attrs = [
            "patient_dir_list",
            "global_model_params_path",
            "global_mesh_path",
            "use_pressure",
            "toml_file",
            "mesh_file",
            "soln_file",
            "variable_cols",
            "headers",
            "var_mean",
            "var_stdev",
        ]

    def _format(data):
        if isinstance(data, np.ndarray):
            if np.any([isinstance(i, np.unicode_) for i in data.flatten()]):
                data = np.char.encode(data, "utf-8")
        elif isinstance(data, type(None)):
            data = False
        elif isinstance(data, torch.Tensor):
            if data.is_sparse:
                data = data.dense()
            data = data.numpy()
        elif isinstance(data, list):
            data = [_format(d) for d in data]
        return data

    with h5py.File(filename, "w") as file:
        for key in save_attrs:
            data = dset.__dict__[key]
            file.create_dataset(key, data=_format(data))

    return True


def fullfield_from_hdf5(filename, **kwargs):
    """Loads in full field dataset from a previous hdf5 file

    Args:
        filename (str) : Path to the hdf5 file.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """
    with h5py.File(filename, mode="r") as file:
        patient_dir_list = kwargs.get(
            "patient_dir_list",
            np.char.decode(file["patient_dir_list"][()]),
        )
        global_model_params_path = kwargs.get(
            "global_model_params_path",
            str(np.char.decode(file["global_model_params_path"][()])),
        )
        global_mesh_path = kwargs.get(
            "global_mesh_path",
            str(np.char.decode(file["global_mesh_path"][()])),
        )

        use_pressure = kwargs.get("use_pressure", file["use_pressure"][()])
        toml_file = kwargs.get("toml_file", str(np.char.decode(file["toml_file"][()])))
        mesh_file = kwargs.get("mesh_file", str(np.char.decode(file["mesh_file"][()])))
        soln_file = kwargs.get("soln_file", str(np.char.decode(file["soln_file"][()])))

        variable_cols = kwargs.get(
            "variable_cols",
            np.char.decode(file["variable_cols"][()]),
        )

        var_mean = kwargs.get("var_mean", file["var_mean"][()])
        var_stdev = kwargs.get("var_stdev", file["var_stdev"][()])

        fields = kwargs.get(
            "fields",
            [field.decode("utf-8") for field in file["fields"][()]],
        )

    dset = Full_Field_Dataset(
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        use_pressure=use_pressure,
        model_params_file=toml_file,
        mesh_file=mesh_file,
        solutions_file=soln_file,
        variable_cols=variable_cols,
        var_mean=var_mean,
        var_stdev=var_stdev,
        fields=fields,
    )

    return dset


def pointwise_from_hdf5(filename, patient_dir_list=None):
    """Loads in pointwise dataset from a previous hdf5 file

    Args:
        filename (str) : Path to the hdf5 file.
        patient_dir_list (list) : A list of patient directories to load.
            If None, will load the directories used by saved dataset.
            Defaults to None.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    with h5py.File(filename, mode="r") as f:
        if isinstance(patient_dir_list, type(None)):
            patient_dir_list = np.char.decode(f["patient_dir_list"][()])
        global_model_params_path = str(
            np.char.decode(f["global_model_params_path"][()])
        )
        global_mesh_path = str(np.char.decode(f["global_mesh_path"][()]))

        use_pressure = f["use_pressure"][()]
        toml_file = str(np.char.decode(f["toml_file"][()]))
        mesh_file = str(np.char.decode(f["mesh_file"][()]))
        soln_file = str(np.char.decode(f["soln_file"][()]))

        variable_cols = np.char.decode(f["variable_cols"][()])

        var_mean = f["var_mean"][()]
        var_stdev = f["var_stdev"][()]
        vessels = f["vessels"][()]
        vessels = None if np.all(vessels == False) else vessels
        vessel_x_pos = f["vessel_x_pos"][()]
        vessel_x_pos = None if np.all(vessel_x_pos == False) else vessel_x_pos

    dset = Pointwise_Dataset(
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        use_pressure=use_pressure,
        model_params_file=toml_file,
        mesh_file=mesh_file,
        solutions_file=soln_file,
        variable_cols=variable_cols,
        var_mean=var_mean,
        var_stdev=var_stdev,
        vessels=vessels,
        vessel_x_pos=vessel_x_pos,
    )

    return dset


def get_patient_dir_list(path_to_dirs, no_patients):
    """Gets a list of patient directories.

    Args:
        path_to_dirs (str) : Path to the directory containing all the patient directories.
        no_patients (int) : Number of patient directories to get.

    Returns:
        dir_list (list) : A list of patient directories.
    """
    dirs = sorted(next(os.walk(path_to_dirs))[1])[:no_patients]
    dir_list = [os.path.join(path_to_dirs, _dir) for _dir in dirs]
    return dir_list


def split_data(total_length, split_frac=None, seed=0):
    """Splits the data (and headers) according to the split fraction

    Args:
        total_length (int) : The total number of indexes for the complete dataset.
        split_frac (ndarray, optional) : A numpy array of the split fractions in the order:
            [training, cross validation, test].
            If None, defaults to [0.8, 0.1, 0.1].
            Defaults to None.
        seed (int) : A seed for the torch random split.
            Defaults to 0.

    Returns
        train_idx (ndarray) : An ndarray of the train indexes.
        cv_idx (ndarray) : An ndarray of the cv indexes.
        test_idx (ndarray) : An ndarray of the test indexes.
    """

    if not np.any(split_frac):
        split_frac = np.array([0.8, 0.1, 0.1])
    else:
        split_frac = np.array(split_frac)

    # Initialises random seed
    torch.manual_seed(seed)

    # Gets the split sizes
    split_sizes = (split_frac * total_length).astype(np.int32)
    split_sizes[2] = total_length - split_sizes[0] - split_sizes[1]

    # Splits the indexes
    rand_perm = torch.randperm(total_length).numpy()
    train_idx = rand_perm[: split_sizes[0]]
    cv_idx = rand_perm[split_sizes[0] : split_sizes[0] + split_sizes[1]]
    test_idx = rand_perm[split_sizes[0] + split_sizes[1] :]

    logger.debug(
        f"Samples in training set {split_sizes[0]}\n"
        f"Samples in cv set {split_sizes[1]}\n"
        f"Samples in test set {split_sizes[2]}\n"
    )

    return np.sort(train_idx), np.sort(cv_idx), np.sort(test_idx)


def interpolate_image(image, new_dims):
    """Interpolates the image to conform to new dimension size

    Args:
        image (ndarray) : ndarray of the input image.
        new_dims (ndarray) : New size of each dimension.

    Returns:
        new_image (ndarray) : Interpolated version of image with
            a shape of new_dims.
    """

    y_old = np.linspace(0, image.shape[0], num=image.shape[0])
    x_old = np.linspace(0, image.shape[1], num=image.shape[1])
    f_int = sp.interpolate.RectBivariateSpline(y_old, x_old, image)

    y_new = np.linspace(0, image.shape[0], num=new_dims[0])
    x_new = np.linspace(0, image.shape[1], num=new_dims[1])
    new_image = f_int(y_new, x_new)

    return new_image


def multiarg_collate(batch):
    """Collates batches with multiple input arguments

    Args:
        batch (list or tuple) : A list of samples to collate. Expected in the format
            [((*inputs_1), true_outputs_1), ..., ((*inputs_N), true_outputs_N)].

    Returns:
        collated_batch (tuple) : A tuple of the same format but the arguments collated along
            the first dimension. That is:
            ((*inputs_all), true_outputs_all)
    """

    # Prepends a first dimension if need be
    collated_batch = []
    for i, arg in enumerate(batch[0]):
        if isinstance(arg, torch.Tensor):
            sample_list = [_check_dims(s[i]) for s in batch]
            collated_batch.append(torch.cat(sample_list, dim=0))
        else:
            subarg_list = []
            for j, subarg in enumerate(arg):
                if isinstance(subarg, torch.Tensor):
                    sample_list = [_check_dims(s[i][j]) for s in batch]
                    subarg_list.append(torch.cat(sample_list, dim=0))
            collated_batch.append(subarg_list)
    return collated_batch


def _check_dims(tensor):
    """Prepends a leading dimension if necessary"""

    if tensor.size()[0] != 1 or len(tensor.size()) <= 1:
        return tensor.unsqueeze(0)
    return tensor


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
    )
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def get_vessel_midpoints(indexes, offset=-1):
    """Gets the midpoint positions of each vessel

    Args:
        indexes (numpy array) : The global vessel element or node positions.
        offset (int, optional) : The offset used for matlab backwards compatibility.
            Defaults to -1.
    Returns:
        mp (numpy array) : The midpoint index for each vessel.
    """
    idx_adj = indexes + offset
    return (idx_adj[:, 0] / 2 + idx_adj[:, 1] / 2).long()
