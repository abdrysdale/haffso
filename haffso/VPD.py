""" A set of functions used to build a virtual patient database """

#! /usr/bin/env python

# Python imports
import sys
import os
import time
import multiprocessing as mp
import itertools
import copy
import tomli
import tomli_w
import traceback
import sqlite3
import random

# Module imports
import numpy as np
import pandas as pd
from scipy.stats import nct
import h5py
from loguru import logger
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso import Vasculature_Mesh
from haffso import Solver
from haffso import heart
from haffso import optimiser


class RNGFromSQLite:

    def __init__(self):
        self.cols = list()
        self.counts = dict()
        self.prev_ids = []
        self.db_path = None
        self.replace = False

    def sample(self, col, id_col, table, db_path):

        # Connects to the database
        con = sqlite3.connect(db_path)
        cur = con.cursor()

        # Gets list of all row ids
        query = f"SELECT DISTINCT({id_col}) FROM {table}"
        cur.execute(query)
        ids = [id[0] for id in cur.fetchall()]

        # Don't sample the same row more than once if replace is False
        if self.replace is False:
            ids = list(set(ids) - set(self.prev_ids))

        # Column not be used before
        if col not in self.cols:
            self.cols.append(col)
            self.counts[col] = 0

        # Pick a new column if all columns have been called previously
        # This also gets called at the first run of this method.
        if sum(self.counts.values()) % len(self.cols) == 0:
            self.prev_ids.append(random.choice(ids))

        query = f"SELECT {col} FROM {table} " f"WHERE {id_col} == {self.prev_ids[-1]}"
        cur.execute(query)
        val = cur.fetchone()[0]
        con.close()
        self.counts[col] += 1
        return val


def smart_rng(rng_dict, default_key):
    """Smart handling of random number generators

    Args:
       rng_dict (dict) : A dictionary consiting of rng_str : rng
           The rng_str is expected to be the last item in the list.
           If the rng_str matches the last item in the list then that
           corresponding rng is used.
       default_key (str) : The default rng_str to use in the event no
           match is found.
    Returns:
        rng_fn (function) : Returns a random number function that matches the
            last item in the input to the appropriate rng.
    """

    def rng(*args, **kwargs):
        if isinstance(args[-1], str):
            *args, rng_key = args
            for key in list(rng_dict.keys()):
                if key == rng_key:
                    return rng_dict[key](*args, **kwargs)
            logger.warning(f"Key {rng_key} not found in rng dictionary")
        return rng_dict[default_key](*args, **kwargs)

    return rng


def load_default_rng(seed=None, default_key="norm"):
    """Loads the default random number generator"""
    dflt_rng = np.random.default_rng(seed)
    rngsql = RNGFromSQLite()

    def nct_rand(*args, **kwargs):
        return nct.rvs(*args, **kwargs, random_state=dflt_rng.integers(1, 1e9))

    def sqlite_rand(*args, **kwargs):
        return rngsql.sample(*args, **kwargs)

    rng_dict = {
        "norm": dflt_rng.normal,
        "uniform": dflt_rng.uniform,
        "nct": nct_rand,
        "sqlite": sqlite_rand,
    }
    return smart_rng(rng_dict, default_key)


# Generates model parameter files from main toml file.
def get_sample_from_distribution_dict(distrubition_dict, rng=None, seed=42, **kwargs):
    """Gets a sample from a distribution.

    Defaults to a normal distribution but any can be passed. The values from the distribution dict are passed
    to the random number generator along with all key word arguments.

    Args:
        distrubition_dict (dict) : A dictionary to represent the distribution.
            Single valued variables are taken as constants.
            Two valued list variables are taken as mean and standard deviation respectively.
        rng (function) : Random number generator. Defaults to numpy.random.default_rng().normal.

    Returns:
        sample_dict (dict) : A dictionary as a sample from the distribution.
    """

    # Iterates over the dictionary checking if the keys are constants or variables
    # For variables, fills the sample dictionary with a sample from the distribution.
    # For constants, fills the sample dictionary with the constant value.
    if rng is None:
        rng = load_default_rng(seed=seed + os.getpid())
        logger.info("Generating patients with random seed {}", seed + os.getpid())
    sample_dict = dict(copy.deepcopy(distrubition_dict))
    sample_dict.pop(
        "pres_sysdia_rel", None
    )  # Hard coded I know! But diastolic is related to systolic so
    # this is handled else where and this key is removed to keep flexibility to input distributions.
    for key in sample_dict:
        value = distrubition_dict[key]

        # Checks if the value is a variable
        if isinstance(value, list):
            if len(value) == 2:
                sample_dict[key] = rng(*value, **kwargs)
            # If the last element of a list is a string, pass the whole
            # list to the random number generator. This allows for
            # individual specification of distributions through a custom random
            # random number generator.
            elif isinstance(value[-1], str):
                sample_dict[key] = rng(*value, **kwargs)

            # Currently, only values of length 1 or 2 make sense
            elif len(value) > 2:
                logger.warning(f"Trying {key} as a list of lists...")
                value_list = []
                for l in value:
                    if isinstance(l, list):
                        if len(l) == 2:
                            value_list.append(rng(*l, **kwargs))

                        elif len(l) == 1:
                            value_list.append(l)
                        elif isinstance(l[-1], str):
                            value_list.append(rng(*l, **kwargs))

                        else:
                            logger.critical(
                                f"{key} has value {value}\n"
                                f"Expected size of 1 or 2 but got {len(value)}\n"
                                "Alternatively the last item of the list must be a"
                                f" string but got {type(l[-1])}"
                            )
                            raise NotImplementedError
                    else:
                        value_list.append(l)

                sample_dict[key] = value_list

    return sample_dict


def get_sample_from_distribution_array(
    distribution_array,
    rng=np.random.default_rng().normal,
    **kwargs,
):
    """Gets a single sample from a distribution array

    Args:
        distribution_array (ndarray) : A NxM array containing the M arguments to be passed
            to the random number generator.

    Returns:
        sample_array (ndarray) A Nx1 array containing the samples.
    """

    args = [distribution_array[:, i] for i in range(distribution_array.shape[1])]
    sample_array = rng(*args, **kwargs)

    return sample_array


def generate_heart_fit(hr, co, num_coefs=20):
    """Generates a heart fit.

    Args:
        hr (float) : The prescribed heart rate.
        co (float) : The prescribed cardiac output.

    Returns:
        coefs (ndarray) : Fourier coefficients.
    """

    # Gets inflow coefficients
    aorta_inflow = heart.AortaInflow(num_coefs=num_coefs)
    coefs = aorta_inflow.gen_synthetic_fit(co=co, hr=hr)

    return coefs.tolist()


def generate_virtual_patient(
    global_model_params,
    global_mesh,
    variable_cols=[
        ["Initial radius (cm)", "Initial radius STDEV (cm)"],
        ["Final radius (cm)", "Final radius STDEV (cm)"],
    ],
    length_col="Length (cm)",
    model_param_length_field=False,
    heart_dict=None,
    **kwargs,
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
        heart_dict (dict, optional) : A dictionary containing the following:
            {
                "input_key" : model parameters key for the heart_fit dictionary.
                    Defaults to "heart_fit".
                "coef_field" : The output field to save the coefficients as.
                    Defaults to hf_coef_i where i is the coefficient number.
                "sigma_field" : The output field to save the smoothing standard deviation value.
                    Defaults to "sigma".
                "notch_sharp_field" : The output field to save the notch sharpening value.
                    Defaults to "notch_sharp".
            }
            If None, populates with default values. Defaults to None.
        **rng (function) : Random number generator.
        **kwargs passed directly to the random number generator.

    Returns:
        patient_model_params (dict) : A diction of the patient model parameters.
        patient_mesh (dataframe) : A pandas dataframe of the patient mesh.

    """
    g_model_params = copy.deepcopy(global_model_params)

    # Initialises heart fit
    if heart_dict is None:
        heart_dict = {}
    h_dict = copy.deepcopy(heart_dict)
    h_input_key = h_dict.pop("input_key", "heart_fit")
    g_model_params.pop(h_input_key)
    hr_key = h_dict.pop("hr", "bpm")
    co_key = h_dict.pop("co", "cardiac_output")

    # Gets a sample of the model parameters
    patient_model_params = get_sample_from_distribution_dict(
        g_model_params,
        **kwargs,
    )

    # Generates heart fit
    hr = patient_model_params[hr_key]
    co = patient_model_params[co_key]
    h_dict["coefs"] = generate_heart_fit(hr, co, **heart_dict)

    # Handles dependency of systolic and pulse pressure
    if "pres_pulse" not in patient_model_params.keys():
        patient_model_params["pres_pulse"] = np.random.default_rng().normal(
            loc=patient_model_params["pres_sys"] * g_model_params["pres_sysdia_rel"][0],
            scale=g_model_params["pres_sys"][1] * g_model_params["pres_sysdia_rel"][1],
        )
        patient_model_params.pop("pres_sysdia_rel", None)

    # Adds heart fit into the main model parameters dictionary
    for key in list(h_dict.keys()):
        patient_model_params[key] = h_dict[key]

    # Gets a sample of the mesh
    variable_cols = np.array(variable_cols)
    patient_mesh = global_mesh.copy()
    for i in range(len(variable_cols)):
        # Gets a sample from the relevant columns
        mean_stdev_cols = global_mesh[variable_cols[i, :]].to_numpy()
        col_sample = get_sample_from_distribution_array(mean_stdev_cols, **kwargs)

        # Updates the mean column with the sampled value
        patient_mesh[variable_cols[i][0]] = col_sample

    # Deletes the standard deviation columns
    patient_mesh = patient_mesh.drop(variable_cols[:, 1], axis=1)

    # Matches the parent and daughter areas
    patient_mesh = match_areas(patient_mesh)

    # Scales length
    if model_param_length_field != False:
        patient_mesh[length_col] = (
            patient_mesh[length_col] * patient_model_params[model_param_length_field]
        )

    return patient_model_params, patient_mesh


def generate_patient_files(
    i,
    global_model_params,
    global_mesh,
    no_patients=10,
    VPD_dir="data/VPD_ADAN56/",
    variable_cols=[
        ["Initial radius (cm)", "Initial radius STDEV (cm)"],
        ["Final radius (cm)", "Final radius STDEV (cm)"],
    ],
    rng_params=None,
    heart_dict=None,
):
    """Generates virtual patient input files from global files

    Args:
        index (int) : The patient index.
        global_model_params (dict) : A dictionary of global model parameters.
        global_mesh_file (dataframe) : A pandas dataframe of global mesh.
        no_patients (int) : Number of patients to generate in the virtual patient database.
            Defaults to 10.
        VPD_dir (string) : Path to the VPD output directory.
            Defaults to "data/VPD_ADAN56/".
        variable_cols (list, optional) : A list of the columns to vary.
            variable_cols is expected to have the format:
                [mean_col_index, stdev_col_index].
            Index can either be int or string.
            Defaults to
            [
                ["Initial radius (cm)", "Initial radius STDEV (cm)"],
                ["Final radius (cm)", "Final radius STDEV (cm)"],
            ]
        rng_params (dict, optional) : A dictionary of random number parameters.
            If passing, rng_params["rng"] is the random number generator function and all
            other keys are passed as keyword arguments to the random number generator.
            If None, uses a smart generator of random number functions.
        heart_dict (dict, optional) : A dictionary containing the following:
            {
                "input_key" : model parameters key for the heart_fit dictionary.
                    Defaults to "heart_fit".
                "coef_field" : The output field to save the coefficients as.
                    Defaults to hf_coef_i where i is the coefficient number.
                "sigma_field" : The output field to save the smoothing standard deviation value.
                    Defaults to "sigma".
                "notch_sharp_field" : The output field to save the notch sharpening value.
                    Defaults to "notch_sharp".
            }
            If None, populates with default values. Defaults to None.

    Returns
        return value (bool) : True if successful, False otherwise.
    """
    if isinstance(rng_params, type(None)):
        rng_params = dict()

    patient_model_params, patient_mesh = generate_virtual_patient(
        global_model_params,
        global_mesh,
        variable_cols=variable_cols,
        length_col="Length (cm)",
        model_param_length_field="vessel_length_scale",
        heart_dict=heart_dict,
        **rng_params,
    )

    # Creates a directory name of the format 001 instead of 1.
    patient_dir_name = f"patient_{str(i+1).zfill(len(str(no_patients)))}"
    patient_dir_path = os.path.join(VPD_dir, patient_dir_name)
    try:
        os.mkdir(patient_dir_path)
    except:
        logger.warning(f"{patient_dir_path} already exists. Should it?!\n")

    # Gets the paths for the model parameters and mesh
    patient_model_params_path = os.path.join(patient_dir_path, "model_params.toml")
    patient_mesh_path = os.path.join(patient_dir_path, "mesh.csv")

    # Saves the results to the directory
    with open(patient_model_params_path, "wb") as toml_file:
        tomli_w.dump(patient_model_params, toml_file)
    patient_mesh.to_csv(patient_mesh_path)

    return True


def generate_vpd_input_files(
    global_model_params_file="data/VPD_ADAN56/global_model_params.toml",
    global_mesh_file="data/VPD_ADAN56/global_mesh.xls",
    no_patients=10,
    VPD_dir="data/VPD_ADAN56/",
    ntask=1,
    max_task=1,
    variable_cols=[
        ["Initial radius (cm)", "Initial radius STDEV (cm)"],
        ["Final radius (cm)", "Final radius STDEV (cm)"],
    ],
    rng_params=None,
    heart_dict=None,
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
        ntask (int, optional) : Current task number (used for batch processing).
            Defaults to 1.
        max_task (int, optional) : Maximum task number (used for batch processing).
            Defaults to 1.
        variable_cols (list, optional) : A list of the columns to vary.
            variable_cols is expected to have the format:
                [mean_col_index, stdev_col_index].
            Index can either be int or string.
            Defaults to
            [
                ["Initial radius (cm)", "Initial radius STDEV (cm)"],
                ["Final radius (cm)", "Final radius STDEV (cm)"],
            ]
        rng_params (dict, optional) : A dictionary of random number parameters.
            If passing, rng_params["rang"] is the random number generator function and all
            other keys are passed as keyword arguments to the random number generator.
            Defaults to None.
        heart_dict (dict, optional) : A dictionary containing the following:
            {
                "input_key" : model parameters key for the heart_fit dictionary.
                    Defaults to "heart_fit".
                "coef_field" : The output field to save the coefficients as.
                    Defaults to hf_coef_i where i is the coefficient number.
                "sigma_field" : The output field to save the smoothing standard deviation value.
                    Defaults to "sigma".
                "notch_sharp_field" : The output field to save the notch sharpening value.
                    Defaults to "notch_sharp".
            }
            If None, populates with default values. Defaults to None.

    Returns
        patient_dir_list (list) : A list of the paths to the patient directories.
    """

    # Loads the toml file
    with open(global_model_params_file, "rb") as file:
        global_model_params = tomli.load(file)

    # Loads in mesh file
    global_mesh = pd.read_excel(global_mesh_file, sheet_name=0)

    # Generates VPD file list
    no_workers = mp.cpu_count() - 1
    pool = mp.Pool(no_workers)
    logger.info(f"Generating initial patient files using {no_workers} workers.\n")
    patients_per_task = int(no_patients / max_task)
    patient_indexes = range(
        (ntask - 1) * patients_per_task, ntask * patients_per_task, 1
    )
    input_fields = [
        global_model_params,
        global_mesh,
        no_patients,
        VPD_dir,
        variable_cols,
        rng_params,
        heart_dict,
    ]
    inputs = zip(
        patient_indexes,
        *[itertools.repeat(f) for f in input_fields],
    )
    pool.starmap(
        generate_patient_files,
        inputs,
    )

    # Gets the list of patient directories
    # This should be very quick so it's okay to run outside of the main loop
    patient_dir_list = []
    for i in patient_indexes:
        patient_dir_name = f"patient_{str(i+1).zfill(len(str(no_patients)))}"
        patient_dir_path = os.path.join(VPD_dir, patient_dir_name)
        patient_dir_list.append(patient_dir_path)

    return patient_dir_list


def solve_patient_wrapper(args):
    """Wraps around solve_patient to unpack arguments

    Args:
        args (tuple or list) : args[0] is the patient dir and args[1]
            is all other keyword arguments.
    """
    return solve_patient(args[0], **args[1])


def solve_patient(
    patient_dir,
    inflow_filename=None,
    mesh_file="mesh.csv",
    model_params_file="model_params.toml",
    output_file="solution.hdf5",
    opt_max=20,
    opt_tol=3e-2,
):
    """Solves for the flows and pressures of a single patient

    Args:
        patient_dir (string) : Path to the patient directory containing the input files.
            Defaults to "data/VPD_ADAN56/".
        inflow_filename (string, optional) : Path to inflow filename.
            Defaults to None.
        mesh_file (string, optional) : The name of the mesh file in the patient directory.
            Defaults to "mesh.csv".
        model_params_file (string, optional) : The name of the model parameters file in the patient directory.
            Defaults to "model_params.toml".
        output_file (string, optional) : The name of the output file to save the calculated pressures, flows, etc.
            Defaults to "solution.hdf5".
        opt_max (int) : Maximum number of optimisation runs.
            Defaults to 10.
        opt_tol (float) : Percentage tolerance of the optimiser.
            Defaults to 3e-2.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    fail_count = 0
    count = -1

    mesh_path = os.path.join(patient_dir, mesh_file)
    model_params_path = os.path.join(patient_dir, model_params_file)
    for _ in range(opt_max):
        count += 1
        # Tunes R and C values to get prescribed pressure
        if count == 1:
            tuner = optimiser.PresTunerWK3(
                vasc_mesh.pres_sys,
                vasc_mesh.pres_dia,
                vasc_mesh.R2,
                vasc_mesh.C1,
                vasc_mesh.rads_init,
                vasc_mesh.rads_fin,
                vasc_mesh.youngs_mod,
                max_iter=opt_max,
                tol=opt_tol,
                min_scale=0.1,
                max_scale=10,
            )
        elif count > 1:
            brachial_idx = int(global_elems[9, 0] / 2 + global_elems[9, 1])
            wk_R, wk_C, rads_init, rads_fin, youngs_mod = tuner.tune(P[brachial_idx, :])
            optimiser.update_RC_mesh_file(mesh_path, {"R": "R", "C": "C"}, wk_R, wk_C)
            optimiser.update_RC_mesh_file(
                mesh_path,
                {"R": "Initial radius (cm)", "C": "Final radius (cm)"},
                rads_init,
                rads_fin,
            )
            optimiser.update_toml_file(
                model_params_path, youngs_mod, header="youngs_mod"
            )

        # Tries to solve
        try:
            # Initialises the vascular mesh object
            vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(
                model_param_filename=model_params_path,
                mesh_filename=mesh_path,
                inflow_filename=inflow_filename,
                load_names=True,
                scenario="ADAN56",
                wk_model=3,
                load_wk_values=True,
                load_params=True,
            )
            vessel_names = vasc_mesh.vessel_names

            # Sets up the vascular mesh
            vasc_mesh.setup()

            # Solves the system
            Q, P, FFR, t, global_nodes, global_elems = Solver.solver(
                vasc_mesh, progress_bar=False
            )
        # Resets solver if error occures
        except (ValueError, IndexError, pd.errors.InvalidIndexError) as error:
            # This mainly occures when the compliance is set to below 0
            # (I don't know how)
            # which results in a 1 element windkessel model which is not
            # supported.
            # Hence, I just catch the errors and reset the optimisation.
            # Special case for the first run.
            logger.debug(f"Count: {count}\nFail count: {fail_count}")
            logger.debug(traceback.format_exc())
            if count < 2:
                fail_count += 1
                count = -1
                # Increases the cardiac output - low values can cause a problem
                if fail_count % 2 == 0:
                    with open(model_params_path, "rb") as file:
                        co = tomli.load(file)["cardiac_output"]
                    logger.debug(f"Increasing cardiac output from {co} to {co * 1.2}")
                    optimiser.update_toml_file(
                        model_params_path,
                        co * 1.2,
                        header="bpm",
                    )
                # Increases Young's modulus - can be another cause for problems
                elif fail_count % 2 == 1:
                    with open(model_params_path, "rb") as file:
                        youngs_mod = tomli.load(file)["youngs_mod"]
                    logger.debug(
                        "Increasing Young's modulus from "
                        f"{youngs_mod} to {youngs_mod * 1.1}"
                    )
                    optimiser.update_toml_file(
                        model_params_path,
                        youngs_mod * 1.1,
                        header="youngs_mod",
                    )
                # Give up, this patient likely to be saved.
                if fail_count >= 5:
                    logger.error(
                        "Failed to even start solving the patient. I quit!\n"
                        f"Last error:\n{error}"
                    )
                    return False

            else:
                wk_R, wk_C, rads_init, rads_fin, youngs_mod = tuner.reset()
                optimiser.update_RC_mesh_file(
                    mesh_path, {"R": "R", "C": "C"}, wk_R, wk_C
                )
                optimiser.update_RC_mesh_file(
                    mesh_path,
                    {"R": "Initial radius (cm)", "C": "Final radius (cm)"},
                    rads_init,
                    rads_fin,
                )
                optimiser.update_toml_file(
                    model_params_path, youngs_mod, header="youngs_mod"
                )

        if count == opt_max - 1:
            logger.info("Didn't converge after {} iterations.", opt_max)
    b2m = 0.000750062
    logger.info(
        "sys / dia (target): {} / {}\n"
        "sys / dia (actual): {} / {}\n"
        "R scale: {}\n"
        "C scale: {}\n"
        "Rad scale: {}\n"
        "Young's Modulus: {}\n",
        tuner.pres_sys * b2m,
        tuner.pres_dia * b2m,
        tuner.pres_max_list[-1] * b2m,
        tuner.pres_min_list[-1] * b2m,
        tuner.scale_R_list[-1],
        tuner.scale_C_list[-1],
        tuner.scale_rad_list[-1],
        tuner.youngs_mod_list[-1],
    )

    # Saves the result
    output_path = os.path.join(patient_dir, output_file)
    with h5py.File(output_path, "w") as f:
        f.create_dataset("Q", data=Q)
        f.create_dataset("P", data=P)
        f.create_dataset("t", data=t)
        f.create_dataset("global_nodes", data=global_nodes)
        f.create_dataset("global_elems", data=global_elems)

    return True


def generate_vpd(
    no_patients=10,
    VPD_dir="data/VPD_ADAN56/",
    patient_dirs=False,
    global_model_params_file="data/VPD_ADAN56/global_model_params.toml",
    global_mesh_file="data/VPD_ADAN56/global_mesh.xls",
    inflow_filename=None,
    ntask=1,
    max_task=1,
    variable_cols=[
        ["Initial radius (cm)", "Initial radius STDEV (cm)"],
        ["Final radius (cm)", "Final radius STDEV (cm)"],
    ],
    rng_params=None,
    heart_dict=None,
    opt_max=20,
    opt_tol=3e-2,
):
    """Generates a virtual patient database

    Args:
        no_patients (int) : Number of patients to generate in the virtual patient database.
            Defaults to 10.
        VPD_dir (string) : Path to the VPD output directory.
            Defaults to "data/VPD_ADAN56/".
        patient_dirs (list or bool, optional) : A list of the paths of each virtual patient.
            False generates the virtual patients from scratch.
            Defaults to False.
        global_model_params_file (string, optional) : Path to global model parameters toml file.
            Defaults to "data/VPD_ADAN56/global_model_params.toml".
        global_mesh_file (string, optional) : Path to global mesh xls file.
            Defaults to "data/VPD_ADAN56/global_mesh.xls".
        ntask (int, optional) : Current task number (used for batch processing).
            Defaults to 1.
        max_task (int, optional) : Maximum task number (used for batch processing).
            Defaults to 1.
        variable_cols (list, optional) : A list of the columns to vary.
            variable_cols is expected to have the format:
                [mean_col_index, stdev_col_index].
            Index can either be int or string.
            Defaults to
            [
                ["Initial radius (cm)", "Initial radius STDEV (cm)"],
                ["Final radius (cm)", "Final radius STDEV (cm)"],
            ]
        rng_params (dict, optional) : A dictionary of random number parameters.
            If passing, rng_params["rang"] is the random number generator function and all
            other keys are passed as keyword arguments to the random number generator.
            Defaults to None.
        heart_dict (dict, optional) : A dictionary containing the following:
            {
                "input_key" : model parameters key for the heart_fit dictionary.
                    Defaults to "heart_fit".
                "coef_field" : The output field to save the coefficients as.
                    Defaults to hf_coef_i where i is the coefficient number.
                "sigma_field" : The output field to save the smoothing standard deviation value.
                    Defaults to "sigma".
                "notch_sharp_field" : The output field to save the notch sharpening value.
                    Defaults to "notch_sharp".
            }
            If None, populates with default values. Defaults to None.
        opt_max (int, optional) : Maximum Number of optimisation iterations.
            Defaults to 20.
        opt_tol (float, optional) : Optimisation early stopping tolerance.
            Defaults to 3e-2.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    # Generates input files
    if isinstance(patient_dirs, list):
        patient_dir_list = list(patient_dirs)
    else:
        if patient_dirs != False:
            logger.warning(
                f"patient_dirs={patient_dirs} is not a list nor False.\n"
                "I'm guessing you didn't read the docstring...\n"
                "Not to worry, I shall generate the input files for you."
            )

        # Generates input files
        patient_dir_list = generate_vpd_input_files(
            global_model_params_file=global_model_params_file,
            global_mesh_file=global_mesh_file,
            no_patients=no_patients,
            VPD_dir=VPD_dir,
            ntask=ntask,
            max_task=max_task,
            variable_cols=variable_cols,
            rng_params=rng_params,
            heart_dict=heart_dict,
        )

    # Sets up multiprocessing
    no_workers = mp.cpu_count() - 1
    logger.info(f"Beginning creation of VPD with {no_workers} workers.")

    # Iterates over each patient calculating their flows and pressures
    args = list(
        zip(
            patient_dir_list,
            itertools.repeat({"opt_max": opt_max, "opt_tol": opt_tol}),
        )
    )
    time_start = time.time()
    process_map(
        solve_patient_wrapper,
        args,
        max_workers=no_workers,
        desc=f"Building VPD ({no_workers} workers)",
        chunksize=1,
    )
    time_end = time.time()

    logger.info(
        f"A {no_patients} patient VPD has been created in {VPD_dir}\n"
        f"Total time: {time_end - time_start:.3f}s\n"
    )

    return True


def get_patient_data(patient_dir):
    """Gets the patient data from a directory

    Args:
        patient_dir (str) : Path to the patient directory.
    Returns:
        patient_outputs (tuple) : A tuple containing the
            patient mesh, patient model parameters and
            pressure and flow solutions.
    """

    # Gets the mesh
    mesh_filename = os.path.join(patient_dir, "mesh.csv")
    patient_mesh = pd.read_csv(mesh_filename)

    # Gets the model parameters
    mp_filename = os.path.join(patient_dir, "model_params.toml")
    with open(mp_filename, "rb") as file:
        patient_model_params = tomli.load(file)

    # Gets the solutions
    soln_filename = os.path.join(patient_dir, "solution.hdf5")
    patient_solns = {}
    with h5py.File(soln_filename, mode="r") as f:
        patient_solns["Q"] = np.array(f["Q"][:])
        patient_solns["P"] = np.array(f["P"][:])
        patient_solns["t"] = np.array(f["t"][:])
        patient_solns["global_nodes"] = np.array(f["global_nodes"][:])
        patient_solns["global_elems"] = np.array(f["global_elems"][:])

    return patient_mesh, patient_model_params, patient_solns


def convert_patient_data_to_linear_entries(
    patient_data,
    patient_idx,
    single_cardiac_cycle=False,
    vessel=0,
):
    """Converts the loaded patient data into appropriate format for hdf5

    Args:
        patient_data (tuple) : A tuple containing the patient mesh, model parameters
            and solutions.
        patient_idx (int) : Index of the patient.
        single_cardiac_cycle (bool, optional) : If true, extracts a single cardiac cycle only.
            Else extracts full results from VPD dir.
            Defaults to False.
        vessel (int) : The vessel midpoint to extract pressure and flow information from.
            This is due to only supporting single vessels at the current time.
            Defaults to 0.

    Returns:
        patient_array (ndarray) : A single numpy array of the patient values.
        headers (ndarray) : A numpy array of the column headers.
    """

    # Linearises the mesh
    patient_mesh = patient_data[0].copy()
    drop_cols = [
        "Unnamed: 0",
        "Vessel",
        "Vessel name",
        "Daughter 1",
        "Daughter 2",
        "Daughter 3",
        "Beta_start",
        "Beta_end",
        "Vnelem",
        "Terminal",
        "Fraction",
        "Valve",
        "BP",
        "RA",
        "Vein",
        "Type",
    ]
    patient_mesh = patient_mesh.drop(drop_cols, axis=1)  # Deletes redundant columns
    mesh_array = patient_mesh.to_numpy()
    mesh_flat = mesh_array.flatten("C")  # Flattens the mesh
    mesh_headers = []
    for i in range(mesh_array.shape[0]):  # Flattens the list of headers
        mesh_headers.append([f"{header}_{i}" for header in patient_mesh.columns.values])
    mesh_headers = [x for sublist in mesh_headers for x in sublist]

    # Flattens model parameters
    mp_headers = [header for header in patient_data[1].keys()]
    mp_flat = np.array([elem for elem in patient_data[1].values()])

    # Extracts a single cardiac cycle only
    if single_cardiac_cycle:
        t_start = -int(patient_data[2]["t"].size / patient_data[1]["ncycle"])
    else:
        t_start = 0

    # Formats solution: labels
    # TODO: Add flow output
    elems = patient_data[2]["global_elems"]
    elems[:, 1] += 1
    P = patient_data[2]["P"][: elems[-1, 1], t_start:]
    t = patient_data[2]["t"][t_start:]
    t_labels = (np.zeros((t.size, P.shape[0])) + t[:, None]).flatten("C")
    label_headers = ["Patient Index", "Time (s)", "Vessel", "P"]
    vessel_idx = np.zeros((elems[-1, 1]))
    for i in range(elems.shape[0]):
        no_elems = elems[i, 1] - elems[i, 0]
        vessel_idx[elems[i, 0] : elems[i, 1]] = i + np.arange(no_elems) / no_elems
    vessel_idx_flat = (
        np.zeros((vessel_idx.size, t.size)) + vessel_idx[:, None]
    ).flatten("C")
    labels = np.concatenate(
        (
            np.zeros((t_labels.size, 1)) + patient_idx,
            t_labels[:, None],
            vessel_idx_flat[:, None],
            P.flatten("C")[:, None],
        ),
        axis=1,
    )

    # Formats solution: data
    data_headers = ["Patient Index"] + mesh_headers + mp_headers
    patient_array = np.concatenate(
        (
            np.zeros((1, 1)) + patient_idx,  # Patient index
            np.zeros((1, mesh_flat.size)) + mesh_flat,  # Mesh values
            np.zeros((1, mp_flat.size)) + mp_flat,  # Model parameter values
        ),
        axis=1,
    )
    # t[:, None],  # Time
    # P[:, None],  # Pressure values
    # Q[:, None],  # Flow values

    return patient_array, headers


def append_patient_data_to_hdf5(
    patient_data,
    patient_idx,
    file_path,
    single_cardiac_cycle=False,
    vessel=0,
):
    """Appends patient data to a hdf5 file

    Args:
        patient_data (tuple) : A tuple containing the patient mesh,
            patient model parameters and patient solutions.
        patient_idx (int) : Index of the patient.
        file_path (str) : Path to the hdf5 output file.
        single_cardiac_cycle (bool, optional) : If true, extracts a single cardiac cycle only.
            Else extracts full results from VPD dir.
            Defaults to False.
        vessel (int) : The vessel midpoint to extract pressure and flow information from.
            This is due to only supporting single vessels at the current time.
            Defaults to 0.

    Returns
        return value (bool) : True if successful, False otherwise.
    """

    # Gets the data as a data frame
    patient_array, headers = convert_patient_data_to_linear_entries(
        patient_data,
        patient_idx,
        single_cardiac_cycle=single_cardiac_cycle,
    )

    # Writes/appends to file
    if patient_idx > 0:
        with h5py.File(file_path, "a") as f:
            f["data"].resize((f["data"].shape[0] + patient_array.shape[0]), axis=0)
            f["data"][-patient_array.shape[0] :, :] = patient_array
    else:
        with h5py.File(file_path, "w") as f:
            dset = f.create_dataset(
                "data",
                data=patient_array,
                chunks=True,
                maxshape=(None, patient_array.shape[1]),
            )
            dset = f.create_dataset("headers", data=headers)

    return True


def gen_hdf5_from_dirs(
    filename,
    path_to_dirs="data/VPD_ADAN56_SIMPLE/",
    no_patients=None,
    single_cardiac_cycle=False,
    vessel=0,
):
    """Generates a hdf5 file from a directory of patients

    Args:
        filename (str) : Name of the hdf5 file. It will be stored as
            path_to_dirs/filename.
        path_to_dirs (str, optional) : Path to the patient directories.
            Defaults to 'data/VPD_ADAN56/'.
        no_patients (int) : Number of patients to generate include in the hdf5 file.
            If None or if no_patients > number of patient directories, then will default
            to all the patients in the directory.
            Else just includes the first no_patient number of patients.
        single_cardiac_cycle (bool, optional) : If true, extracts a single cardiac cycle only.
            Else extracts full results from VPD dir.
            Defaults to False.
        vessel (int) : The vessel midpoint to extract pressure and flow information from.
            This is due to only supporting single vessels at the current time.
            Defaults to 0.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    # Gets a list of directories
    logger.debug("Getting list of directories...")
    dir_list = []
    for (
        _dir,
        _,
        _,
    ) in os.walk(path_to_dirs):
        if os.path.isdir(_dir) and not os.path.samefile(_dir, path_to_dirs):
            dir_list.append(_dir)
        if no_patients:
            if len(dir_list) == no_patients:
                break

    # Limits directories to no_patients (if needed)
    if no_patients and no_patients < len(dir_list):
        dir_list = dir_list[:no_patients]

    # Converts to hdf5 file
    logger.debug("Converting to hdf5...")
    for i, directory in enumerate(tqdm(dir_list)):
        patient_data = get_patient_data(directory)
        append_patient_data_to_hdf5(
            patient_data,
            i,
            filename,
            single_cardiac_cycle=single_cardiac_cycle,
        )

    return True


def _get_dir_list(root_dir):
    dir_list = []
    for (
        _dir,
        _,
        _,
    ) in os.walk(root_dir):
        if os.path.isdir(_dir) and not os.path.samefile(_dir, root_dir):
            dir_list.append(_dir)
    return dir_list


def add_fit_coefs_to_vpd(root_dir, vpd_dict=None, fit_dict=None, idx=0, max_idx=1):
    """Adds fit coefficients to a virtual patient database

    Args:
        root_dir (str) : Root directory for the virtual patient database.
        vpd_dict (dict) : A dictionary containing the VPD parameters.
            If None, defaults to:
                vpd_dict = {
                    "independent_field" : "t",
                    "dependent_field" : "P",
                    "coef_field" : "fs_fit_P",
                }
            Defaults to None.
        fit_dict (dict) : A dictionary containing the fit parameters.
            If None, defaults to:
                fit_dict = {
                    "func" : haffso.basis.get_fourier_fit,
                    "num_coefs" : 4,
                }
            Defaults to None.
        idx (int, optional) : Current index (used for parallel implementation). Defaults to 0.
        max_idx (int, optional) : Maximum index (used for parallel implementation).
            Defaults to 1.

    Returns:
        return value (bool) : True if successful, False otherwise.

    """

    if vpd_dict is None:
        vpd_dict = {
            "independent_field": "t",
            "dependent_field": "P",
            "coef_field": "fs_fit_P",
        }

    if fit_dict is None:
        fit_dict = {
            "func": haffso.basis.get_fourier_fit,
            "num_coefs": 4,
        }
    fn = fit_dict.pop("func")
    dir_list = _get_dir_list(root_dir)
    dir_list = [d for i, d in enumerate(dir_list) if (i - idx) % max_idx == 0]

    for _dir in tqdm(dir_list):
        _, _, solns = get_patient_data(_dir)
        for row in range(solns[vpd_dict["dependent_field"]].shape[0]):
            fn_output = fn(
                solns[vpd_dict["independent_field"]],
                solns[vpd_dict["dependent_field"]][row, :],
                **fit_dict,
            )
            if row == 0:
                coefs = np.zeros(
                    (solns[vpd_dict["dependent_field"]].shape[0], fn_output.shape[0])
                )
            coefs[row, :] = fn_output

        soln_file = os.path.join(_dir, "solution.hdf5")
        with h5py.File(soln_file, mode="a") as file:
            if vpd_dict["coef_field"] in list(file.keys()):
                del file[vpd_dict["coef_field"]]
            file[vpd_dict["coef_field"]] = coefs

    return True


def match_areas(patient_mesh, cols=None):
    """Matches the start and end areas of each vessel

    That is, scales both the final area of the parent and the initial area
    of the daughters such that area is conserved.

    The areas are scalled to "meet in the middle".

    Args:
        patient_mesh (pandas DataFrame) : Dataframe containing the initial vessel areas, final vessel
            areas and daughter columns.
        cols (dict, optional) : Column headers. Expects to have keys, "vessel", "rad_init", "rad_fin", "d1", "d2", "d3"
            for the vessel index, initial radius, final radius and daughter columns 1, 2 and 3 respectively.
            If None, will assume headers are "Vessel", "Initial radius (cm)", "Final radius (cm)", "Daughter 1",
            "Daughter 2", "Daughter 3" respectively.

    Returns:
        mesh (pandas DataFrame) : A Dataframe with areas at junctions conserved.
    """

    # Gets initial values
    if cols is None:
        cols = dict()

    rad_init = cols.get("rad_init", "Initial radius (cm)")
    rad_fin = cols.get("rad_fin", "Final radius (cm)")
    d1 = cols.get("d1", "Daughter 1")
    d2 = cols.get("d2", "Daughter 2")
    d3 = cols.get("d3", "Daughter 3")

    mesh = patient_mesh.copy()

    # Scales the areas such that the area of the parents matches the total area of the daughters.
    for p_idx in range(len(mesh)):
        # Assumes d1, d2, d3 are always filled out in order.`
        d_idxs = [
            mesh[d].iloc[p_idx] - 1 for d in [d1, d2, d3] if mesh[d].iloc[p_idx] != 0
        ]
        if d_idxs:
            p_area = np.pi * mesh[rad_fin].iloc[p_idx] ** 2
            d_area = np.pi * np.sum([mesh[rad_init].iloc[i] ** 2 for i in d_idxs])
            mesh[rad_fin].iloc[p_idx] = np.sqrt((p_area + d_area) / (2 * np.pi))

            d_scale = np.sqrt(
                (p_area + d_area)
                / (2 * np.pi * np.sum([mesh[rad_init].iloc[i] ** 2 for i in d_idxs]))
            )
            for i in d_idxs:
                mesh[rad_init].iloc[i] *= d_scale
    return mesh
