""" A set of functions used to build a virtual patient database """

#! /usr/bin/env python

# Python imports
import sys
import os

# Module imports
import numpy as np
import pandas as pd
import toml
from loguru import logger
from tqdm import tqdm

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

# Generates model parameter files from main toml file.
def get_sample_from_distribution_dict(distrubition_dict):
    """Gets a sample from a distribution.

    Args:
        distrubition_dict (dict) : A dictionary to represent the distribution.
            Single valued variables are taken as constants.
            Two valued list variables are taken as mean and standard deviation respectively.
    Returns:
        sample_dict (dict) : A dictionary as a sample from the distribution.
    """

    # Iterates over the dictionary checking if the keys are constants or variables
    # For variables, fills the sample dictionary with a sample from the distribution.
    # For constants, fills the sample dictionary with the constant value.
    sample_dict = dict(distrubition_dict)
    for key in distrubition_dict:
        value = distrubition_dict[key]

        # Checks if the value is a variable
        if isinstance(value, list):
            if len(value) == 2:
                sample_dict[key] = np.random.default_rng().normal(
                    loc=value[0],
                    scale=value[1],
                    size=None,
                )

            # Currently, only values of length 1 or 2 make sense
            elif len(value) > 2:
                logger.critical(
                    f"{key} has value {value}\n"
                    f"Expected size of 1 or 2 but got {len(value)}\n"
                )
                raise NotImplementedError

    return sample_dict


def get_sample_from_distribution_array(distribution_array):
    """Gets a single sample from a distribution array

    Args:
        distribution_array (ndarray) : A Nx2 array containing the means and
            standard deviations for a parameter.

    Returns:
        sample_array (ndarray) A Nx1 array containing the samples.
    """

    sample_array = np.random.default_rng().normal(
        loc=distribution_array[:, 0],
        scale=distribution_array[:, 1],
        size=distribution_array.shape[0],
    )

    return sample_array


def generate_virtual_patient(
    global_model_params,
    global_mesh,
    variable_cols=[
        ["Initial radius (cm)", "Initial radius STDEV (cm)"],
        ["Final radius (cm)", "Final radius STDEV (cm)"],
    ],
    length_col="Length (cm)",
    model_param_length_field=False,
):
    """Generates a virtual patient from global values.

    Args:
        global_model_params (dict) : A dictionary of global model parameters.
            Single valued entries are taken as constants.
            2 valued list entries are taken to be [mean, stdev].
        global_mesh (dataframe) :  A pandas dataframe of the global mesh.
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
        length_col (str, optional) : The name of the length column to be scaled.
            Defaults to "Length (cm)".
        model_param_length_field (str, optional) : The field containing the length scaling value.
            False disables length scaling.
            Defaults to False.

    Returns:
        patient_model_params (dict) : A diction of the patient model parameters.
        patient_mesh (dataframe) : A pandas dataframe of the patient mesh.

    """

    # Converts variable_cols to numpy array
    variable_cols = np.array(variable_cols)

    # Gets a sample of the model parameters
    patient_model_params = get_sample_from_distribution_dict(
        global_model_params,
    )

    # Gets a sample of the mesh
    patient_mesh = global_mesh.copy()
    for i in range(len(variable_cols)):

        # Gets a sample from the relevant columns
        mean_stdev_cols = global_mesh[variable_cols[i, :]].to_numpy()
        col_sample = get_sample_from_distribution_array(mean_stdev_cols)

        # Updates the mean column with the sampled value
        patient_mesh[variable_cols[i][0]] = col_sample

    # Deletes the standard deviation columns
    patient_mesh = patient_mesh.drop(variable_cols[:, 1], axis=1)

    # Scales length
    if model_param_length_field != False:
        patient_mesh[length_col] = (
            patient_mesh[length_col] * patient_model_params[model_param_length_field]
        )

    return patient_model_params, patient_mesh


def generate_vpd_input_files(
    global_model_params_file="data/VPD_ADAN56/global_model_params.toml",
    global_mesh_file="data/VPD_ADAN56/global_mesh.xls",
    no_patients=10,
    VPD_dir="data/VPD_ADAN56/",
):
    """Generates virtual patient database input files from global files

    Args:
        global_model_params_file (string, optional) : Path to global model parameters toml file.
            Defaults to "data/VPD_ADAN56/global_model_params.toml".
        global_mesh_file (string, optional) : Path to global mesh xls file.
            Defaults to "data/VPD_ADAN56/global_mesh.xls".
        no_patients (int) : Number of patients to generate in the virtual patient database.
            Defaults to 10.
        VPD_dir (string) : Path to the VPD output directory.
            Defaults to "data/VPD_ADAN56/".

    Returns
        patient_dir_list (list) : A list of the paths to the patient directories.
    """

    # Loads the toml file
    global_model_params = toml.load(global_model_params_file)

    # Loads in mesh file
    global_mesh = pd.read_excel(global_mesh_file, sheet_name=0)
    variable_cols = [
        ["Initial radius (cm)", "Initial radius STDEV (cm)"],
        ["Final radius (cm)", "Final radius STDEV (cm)"],
    ]

    # Generates VPD
    patient_dir_list = []
    for i in tqdm(range(no_patients)):
        patient_model_params, patient_mesh = generate_virtual_patient(
            global_model_params,
            global_mesh,
            variable_cols=variable_cols,
            length_col="Length (cm)",
            model_param_length_field="vessel_length_scale",
        )

        # Creates a directory name of the format 001 instead of 1.
        patient_dir_name = f"patient_{str(i+1).zfill(len(str(no_patients)))}"
        patient_dir_path = os.path.join(VPD_dir, patient_dir_name)
        patient_dir_list.append(patient_dir_path)
        try:
            os.mkdir(patient_dir_path)
        except:
            logger.warning(f"{patient_dir_path} already exists. Should it?!\n")

        # Gets the paths for the model parameters and mesh
        patient_model_params_path = os.path.join(patient_dir_path, "model_params.toml")
        patient_mesh_path = os.path.join(patient_dir_path, "mesh.xls")

        # Saves the results to the directory
        with open(patient_model_params_path, "w") as toml_file:
            toml.dump(patient_model_params, toml_file)
        patient_mesh.to_csv(patient_mesh_path)

    return patient_dir_list
