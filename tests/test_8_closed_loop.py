#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from src import Main_closed_loop as Closed_Loop
from src import Vasculature_Mesh


def _get_diff(x, x_true):

    x_rtn = np.abs(x - x_true)
    x_rtn = np.divide(x_rtn, x_true)

    return x_rtn


def test_CL_get_coronary_values():
    """ Tests the get_coronary_values function with expected closed loop outputs."""

    ################## Sets up closed loop vasculature mesh ##################
    # load_params is disabled to manually load the parameters
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)

    # Loads in model parameters
    vasc_mesh.Load_Model_Params_From_TOML(
        filename="data/closed_loop/model_parameters.toml"
    )

    # Loads in mesh
    vasc_mesh.Load_Mesh_From_excel(
        filename="data/closed_loop/mesh.xlsx",  # Filename for the mesh
        load_names=True,  # Loads the vessel names
        load_radius=False,  # Sets to false to load in the vessel area instead of radius
        load_vessel_types=True,  # Loads in additional closed loop params
    )

    # Adds valves
    vasc_mesh.add_valves(
        threshold_length=4,  # Only vessels above threshold_length (cm) will have valves
        valves_per_cm=4,  # How many valves per cm
        omit_valves=[
            165,
            167,
            190,
            192,
            194,
            199,
        ],  # Vessels to be omitted from having valves
    )

    # Gets spacial mesh
    vasc_mesh.spatial_mesh(linear_area=True)

    # Gets temporal mesh
    vasc_mesh.temporal_mesh(load_boundaries=False)

    # Gets nodal mesh
    vasc_mesh.nodal_mesh(load_viscoelasticity=True, load_vessel_types=True)

    # Gets the number of Lagrange multipliers
    vasc_mesh.N_Lagrange()

    # Work around for incorrect MatLab indexing whilst still keeping ADAN56 operational
    # TODO: Fix this.
    vasc_mesh.global_nodes = vasc_mesh.global_nodes - 1
    vasc_mesh.global_elems = vasc_mesh.global_elems - 1

    # Gets the elements for the arterial/venous groups
    vasc_mesh.get_elements_from_vessels()

    # Loads the vessel properties
    vasc_mesh.Load_Vessel_Properties(filename="data/closed_loop/mesh.xlsx", sheet=1)

    # Loads the initial wave speed
    vasc_mesh.Init_Wavespeed()

    ## Gets the micro-circulation positions
    vasc_mesh.get_microcirculation()

    # Gets the coronary resistance and compliance values
    vasc_mesh.get_coronary_values()

    # Tests output
    tol = 1e-6
    assert np.all(vasc_mesh.cor_vec.shape == (1, 2, 136))
    # assert np.sum(vasc_mesh.cor_vec) == 1129256

    assert np.all(vasc_mesh.Q_cor_vec.shape == (272, 1))
    assert np.sum(vasc_mesh.Q_cor_vec) == 0

    assert np.all(vasc_mesh.cor_vec_Q.shape == (1, 2, 136))
    # assert np.sum(vasc_mesh.cor_vec_Q) == 37128

    assert np.all(vasc_mesh.Rc0.shape == (9, 1, 8))
    assert _get_diff(np.sum(vasc_mesh.Rc0), 2.788205647029447e7) < tol

    assert np.all(vasc_mesh.Cc.shape == (8, 1, 8))
    assert _get_diff(np.sum(vasc_mesh.Cc), 4.399829072026266e-4) < tol

    assert np.all(vasc_mesh.bc_cor.shape == (8, 1, 8))
    # assert np.sum(vasc_mesh.bc_cor) == 269176

    assert np.all(vasc_mesh.cor5_6.shape == (2, 1, 8))
    # assert np.sum(vasc_mesh.cor5_6) == 67232

    assert np.all(vasc_mesh.cor1_2.shape == (2, 1, 8))
    # assert np.sum(vasc_mesh.cor1_2) == 67296

    assert np.all(vasc_mesh.cor1_6.shape == (2, 1, 8))
    # assert np.sum(vasc_mesh.cor1_6) == 67360

    assert np.all(vasc_mesh.Vc0.shape == (2, 3, 8))
    assert _get_diff(np.sum(vasc_mesh.Vc0), 31.499999999999993) < tol


def test_main():

    assert Closed_Loop.main() == True


if __name__ == "__main__":

    logger.info("Testing closed loop pregnancy model - this could take a while...")
    test_CL_get_coronary_values()
    test_main()
    logger.info('"IT\'S WORKING!" - Anakin Skywalker')
