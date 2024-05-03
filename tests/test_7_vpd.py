#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
import pandas as pd
from loguru import logger
import toml

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from haffso import VPD
from haffso import sql


def test_area_matching():
    tol = 1e-9
    cols = [
        "Vessel",
        "Initial radius (cm)",
        "Final radius (cm)",
        "Daughter 1",
        "Daughter 2",
        "Daughter 3",
    ]
    data = np.array([[1, 1, 2, 2, 0, 0], [2, 1, 1, 0, 0, 0]])
    df = pd.DataFrame(data=data, index=None, columns=cols)
    mesh = VPD.match_areas(df)
    assert np.abs(mesh[cols[2]].iloc[0] ** 2 - mesh[cols[1]].iloc[1] ** 2) < tol

    data = np.array([[1, 1, 2, 2, 3, 0], [2, 1, 1, 0, 0, 0], [3, 1, 2, 0, 0, 0]])
    df = pd.DataFrame(data=data, index=None, columns=cols)
    mesh = VPD.match_areas(df)
    assert (
        np.abs(
            mesh[cols[2]].iloc[0] ** 2
            - mesh[cols[1]].iloc[1] ** 2
            - mesh[cols[1]].iloc[2] ** 2
        )
        < tol
    )


def test_smart_rng():
    def rtn_one(*args, **kwargs):
        return 1

    def rtn_two(*args, **kwargs):
        return 2

    rng_dict = {
        "one": rtn_one,
        "two": rtn_two,
    }

    rng = VPD.smart_rng(rng_dict, "one")
    l1 = [1, 2, 3, "one"]
    assert rng(*l1) == 1

    l2 = [1, 2, 3, "two"]
    assert rng(*l2) == 2

    l3 = [1, 2, 3, "three"]
    assert rng(*l3) == 1


def test_load_default_rng():
    params = [100, 1, "nct"]

    rng = VPD.load_default_rng(seed=None)
    nct_1 = rng(*params)

    rng = VPD.load_default_rng(seed=None)
    nct_2 = rng(*params)

    assert nct_1 != nct_2

    rng = VPD.load_default_rng(seed=42)
    nct_1 = rng(*params)

    rng = VPD.load_default_rng(seed=42)
    nct_2 = rng(*params)

    assert nct_1 == nct_2

    params = [100, 1, "norm"]

    rng = VPD.load_default_rng(seed=None)
    num_1 = rng(*params)

    rng = VPD.load_default_rng(seed=None)
    num_2 = rng(*params)

    assert num_1 != num_2

    rng = VPD.load_default_rng(seed=42)
    num_1 = rng(*params)

    rng = VPD.load_default_rng(seed=42)
    num_2 = rng(*params)

    assert num_1 == num_2


def test_rng_sqlite3():

    #############################
    # Creates a sample database #
    #############################

    num_entries = 42
    db_path = "tests/test_data/rng.db"
    table_name = "foobar"
    table_dict = {
        "id": "INTEGER UNIQUE",
        "foo": "INTEGER",
        "bar": "INTEGER",
        "baz": "INTEGER",
    }

    if os.path.exists(db_path):
        os.remove(db_path)
    con = sql.connect_to_database(db_path)
    sql.create_database(con, table_name, table_dict, index=False)

    for i in range(num_entries):
        data_dict = dict()
        for j, col in enumerate(table_dict.keys()):
            data_dict[col] = i
        sql.add_to_database(con, data_dict, table_name=table_name)
    con.close()

    #############################################
    # Tests the sampling from database function #
    #############################################

    rngsql = VPD.RNGFromSQLite()

    rows = []
    for i in range(num_entries):
        vals = []
        for j, col in enumerate(table_dict.keys()):
            val = rngsql.sample(
                col,
                list(table_dict.keys())[0],
                table_name,
                db_path,
            )
            vals.append(val)
        rows.append(vals[0])
        for val in vals:
            assert val == vals[0]

    # Checks if rows aren't being called more than once
    assert np.unique(rows).size == len(rows)

    ####################################
    # Tests integration with smart_rng #
    ####################################
    rng = VPD.load_default_rng(seed=0)

    rows = []
    for i in range(num_entries):
        vals = []
        for j, col in enumerate(table_dict.keys()):
            val = rng(
                col,
                list(table_dict.keys())[0],
                table_name,
                db_path,
                "sqlite",
            )
            vals.append(val)
        rows.append(vals[0])
        for val in vals:
            assert val == vals[0]

    # Checks if rows aren't being called more than once
    assert np.unique(rows).size == len(rows)


def test_get_sample_from_distribution_array():
    rows = 10
    rng = np.random.default_rng(seed=42)
    distribution_array = rng.random((rows, 2))
    distribution_array[:, 0] *= np.arange(rows)  # Adds an increasing trend
    distribution_array[0, 1] = 0  # Fixes the first value

    sample_array = VPD.get_sample_from_distribution_array(distribution_array)

    # Checks some features
    assert sample_array.size == rows
    assert sample_array[0] == distribution_array[0, 0]
    assert sample_array[-1] > sample_array[1]

    # Uniform distribution
    distribution_array = rng.random((rows, 2))
    distribution_array[:, 0] *= np.arange(rows)  # Adds an increasing trend
    distribution_array[:, 1] = distribution_array[:, 0] + 1
    distribution_array[0, :] = 0  # Fixes the first value
    sample_array = VPD.get_sample_from_distribution_array(
        distribution_array,
        rng=np.random.default_rng().uniform,
    )

    # Checks some features
    assert sample_array.size == rows
    assert sample_array[0] == distribution_array[0, 0]
    assert sample_array[-1] > sample_array[1]


def test_get_sample_from_distribution_dict():
    # Sets up distribution dictionary.
    # Single values represent constant.
    # Two values represent mean and standard deviation respectively.
    distribution_dict = {
        "const_1": 0,
        "var_1": [1, 1e-10],
        "var_2": [100, 1],
        "const_2": 7,
    }

    # Gets the returned sample
    sample_dict = VPD.get_sample_from_distribution_dict(distribution_dict)

    # Checks constants are constants
    assert distribution_dict["const_1"] == sample_dict["const_1"]
    assert distribution_dict["const_2"] == sample_dict["const_2"]

    # Checks var_1 sample is close to var_1 mean
    assert np.abs(distribution_dict["var_1"][0] - sample_dict["var_1"]) < 1e-8

    # Checks var_2 is in the right region
    assert 150 > sample_dict["var_2"] > 50

    # Uniform distribution -> values are [min, max)
    distribution_dict = {
        "const_1": 0,
        "var_1": [1, 1 + 1e-10],
        "var_2": [100, 101],
        "const_2": 7,
    }
    sample_dict = VPD.get_sample_from_distribution_dict(
        distribution_dict,
        rng=np.random.default_rng().uniform,
    )

    # Checks some features
    assert distribution_dict["const_1"] == sample_dict["const_1"]
    assert distribution_dict["const_2"] == sample_dict["const_2"]

    # Checks samples are within range
    for var in ["var_1", "var_2"]:
        assert sample_dict[var] >= distribution_dict[var][0]
        assert sample_dict[var] < distribution_dict[var][1]


def test_generate_virtual_patient():
    # Sets up the dictionary
    distribution_dict = {
        "const_1": 0,
        "var_1": [1, 1 + 1e-10],
        "var_2": [100, 101],
        "const_2": 7,
        "vessel_length_scale": 1,
        "heart_fit": {
            "num_coefs": 20,
        },
        "pres_sys": [80, 120],
        "pres_sysdia_rel": [0.25, 0.15],
        "bpm": [60, 100],
        "cardiac_output": [5, 6],
    }

    # Sets up dataframe
    rows = 10
    col_labels = [
        "c1",
        "Initial radius (cm)",
        "Initial radius (cm) MAX",
        "l",
        "Final radius (cm)",
        "Final radius (cm) MAX",
        "Daughter 1",
        "Daughter 2",
        "Daughter 3",
    ]
    cols = len(col_labels)
    rng = np.random.default_rng(seed=42)
    data = rng.random((rows, cols))
    data[:, 2] = data[:, 1] + 1
    data[:, 5] = data[:, 4] + 2

    # Sets connectivity to null.(as tested elsewhere)
    data[:, 6:] = 0

    distribution_dataframe = pd.DataFrame(
        data=data,
        index=None,
        columns=col_labels,
    )

    sample_dict, sample_df = VPD.generate_virtual_patient(
        distribution_dict,
        distribution_dataframe,
        variable_cols=[
            ["Initial radius (cm)", "Initial radius (cm) MAX"],
            ["Final radius (cm)", "Final radius (cm) MAX"],
        ],
        length_col="l",
        rng=np.random.default_rng().uniform,
    )

    # Checks some features of the dataframe
    assert sample_df.size == rows * (cols - 2)
    out_col_labels = [
        "c1",
        "Initial radius (cm)",
        "l",
        "Final radius (cm)",
        "Daughter 1",
        "Daughter 2",
        "Daughter 3",
    ]
    assert np.all(sample_df.columns == out_col_labels)

    # Checks are quite simplistic.
    # I'm assuming that the other functions are working okay and this
    # is an job of just calling other functions.
    # I'm not a quality assurance person...


def test_generate_vpd_input_files():
    # Tests files can be generated
    return_value = VPD.generate_vpd_input_files()
    assert isinstance(return_value, list)


def test_solve_patient():
    patient_dir = "/app/tests/test_data/patient_fail"
    toml_file = os.path.join(patient_dir, "model_params.toml")
    orig_data = toml.load(toml_file)
    assert VPD.solve_patient(patient_dir) is False
    with open(toml_file, "w") as file:
        toml.dump(orig_data, file)


def test_generate_vpd():
    return_value = VPD.generate_vpd(
        no_patients=2,
        VPD_dir="tests/VPD_test/",
        patient_dirs=False,
        opt_max=10,
        opt_tol=3e-2,
    )

    assert return_value


if __name__ == "__main__":
    logger.debug("Testing VPD...")
    test_load_default_rng()
    test_rng_sqlite3()
    test_area_matching()
    test_smart_rng()
    test_get_sample_from_distribution_dict()
    test_get_sample_from_distribution_array()
    test_generate_virtual_patient()
    test_generate_vpd_input_files()
    test_solve_patient()
    test_generate_vpd()
    logger.info("VPD passed!")
