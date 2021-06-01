#! /usr/bin/env python
"""Code for loading in inputs."""

# Module imports
import numpy as np
import pandas as pd
import scipy
import toml
from loguru import logger

# Class for model parameters
class Model_Parameters:
    """Model parameters

    Args:
        rho (float) : Blood density.
        mu (float) : Blood dynamic viscosity.
        xi (float) : Friction coefficient.
        max_cycle (int) : max number of cardiac cycles.
        ncycle (int) : number of cardiac cycles.
        tol (float) : convergence tolerance.
    """

    def __init__(
        self,
        rho,
        mu,
        xi,
        max_cycle,
        ncycle,
        tol,
    ):
        self.rho = rho
        self.mu = mu
        self.xi = xi
        self.max_cycle = max_cycle
        self.ncycle = ncycle
        self.tol = tol


# Loads in vessels from a spread sheet
def Load_Mesh_From_excel(filename="data/ADAN56/mesh.xlsx", dx=0.5, load_names=True):
    """Loads vessels from an excel file.

    Loads the vessel connection information, vessel lengths, vessel indexes, element lengths and radii.
    Consider representing the following structure:
        - Vessel 1 bifurcates into vessels 2 and 3.
        - Vessel 2 leads solely into vessel 4.
        - Vessel 3 trifurcates into vessels 5, 6 and 7.
        - Vessels 4, 5, and 6 all terminate.
        - Vessel 7 leads solely into vessel 8.
    This would be represented by the following:
        - Vessel    = [1, 2, 3, 4, 5, 6, 7, 8]
        - Daughter1 = [2, 4, 5, 0, 0, 0, 8, 0]
        - Daughter2 = [3, 0, 6, 0, 0, 0, 0, 0]
        - Daughter3 = [0, 0, 7, 0, 0, 0, 0, 0]

    That is, the daughters of Vessel[i] are Daughter1[i], Daughter2[i] and Daughter3[i].
    Currently only a maximum of 3 daughter vessels are supported.
    Daughter1 is read first, so Daughter's 2 and 3 must only be used for bi- and trifurcations respectively.

    Args:

        filename (str, optional) : The filename for the excel file.
            Defaults to 'data/ADAN56/mesh.xlsx'.
        dx (float, optional) : The desired maximum spacial step in cm.
            Defaults to 0.5.

    Returns:

        Daughter1 (ndarray) : A 1D array of integers containing the daughter vessels.
            Each integer in a column represents the daughter of that particular vessel.
        Daughter2 (ndarray) : A 1D array of integers containing any bifurcations.
            Each integer in a column represents the daughter of that particular vessel.
        Daughter3 (ndarray) : A 1D array of integers containing any trifurcations.
            Each integer in a column represents the daughter of that particular vessel.
        Length (ndarray) : An N by 1D array of the total length of each vessel, where N is the number of vessels.
        Vessel_Indexes (ndarry) : An N by 1D array of the vessel indexes, where N is the number of vessels.
        elem_lengths (dict) : A dictionary containing the element lengths (floats) for each vessel.
            The dictionary has the format "VESSEL INDEX" : "VESSEL LENGTHS", where "VESSEL LENGTHS" is an ndarry of element lengths.
        elem_rads_dict (dict) : A dictionary containing the element radius (floats) for each vessel.
            The dictionary has the format "VESSEL INDEX" : "VESSEL RADII", where "VESSEL RADII" is an ndarry of element radii.
    """

    # Gets the vessel connection structure
    data = pd.read_excel(filename, sheet_name=1)
    Daughter1_str = data["Daughter 1"].to_numpy(dtype=str)
    Daughter2_str = data["Daughter 2"].to_numpy(dtype=str)
    Daughter3_str = data["Daughter 3"].to_numpy(dtype=str)

    # Gets the indexes, lengths, initial radius and final radius
    data = pd.read_excel(filename, sheet_name=0)
    Length = data["Length (cm)"].to_numpy()
    Vessel_Indexes_str = data["Vessel"].to_numpy(dtype=str)
    rads_init = data["Initial radius (cm)"].to_numpy()
    rads_fin = data["Final radius (cm)"].to_numpy()

    # Converts the vessel indexes to int
    vessel_str2int_dict = {}
    Vessel_Indexes = np.arange(np.size(Vessel_Indexes_str)) + 1
    for i, index in enumerate(Vessel_Indexes_str):
        vessel_str2int_dict[index] = Vessel_Indexes[i]
    Daughter1 = np.zeros(np.size(Daughter1_str), dtype=int)
    for i, index in enumerate(Daughter1_str):
        if index != "0":
            Daughter1[i] = vessel_str2int_dict[index]
    Daughter2 = np.zeros(np.size(Daughter2_str), dtype=int)
    for i, index in enumerate(Daughter2_str):
        if index != "0":
            Daughter2[i] = vessel_str2int_dict[index]
    Daughter3 = np.zeros(np.size(Daughter3_str), dtype=int)
    for i, index in enumerate(Daughter3_str):
        if index != "0":
            Daughter3[i] = vessel_str2int_dict[index]

    # Calculates the element lengths and radius
    no_vessel_elems = np.ceil(Length / dx).astype(int)
    vessel_dx = Length / no_vessel_elems
    elem_lengths = {}
    elem_rads_dict = {}
    for i, vessel in enumerate(Vessel_Indexes):
        elem_lengths[vessel] = np.ones(no_vessel_elems[i]) * vessel_dx[i]
        elem_rads_dict[vessel] = np.linspace(
            rads_init[i],
            rads_fin[i],
            num=no_vessel_elems[i] + 1,
            endpoint=True,
        )

    # Concatenates vessels with a single daughter into one vessel
    vessels_to_delete = []
    for i, vessel in enumerate(Vessel_Indexes):
        if Daughter1[i] != 0 and Daughter2[i] == 0 and Daughter3[i] == 0:
            vessels_to_delete.append(i)

            # Gets the index of the vessel that is the daughter of the current vessel
            index = np.where(Vessel_Indexes == Daughter1[i])
            if np.size(index) != 1:
                logger.critical(
                    f"Vessels {index} all have the same name.\n"
                    "Please change this and try again.\n"
                )
                raise ValueError
            else:
                index = index[0][0]

            elem_lengths[index] = np.concatenate(
                (
                    elem_lengths[i],
                    elem_lengths[index],
                )
            )
            elem_rads_dict[index] = np.concatenate(
                (
                    elem_rads_dict[i],
                    elem_rads_dict[index][1:],
                )
            )

            Length[index] = Length[i] + Length[index]

            # Updates Daughters to point to the new daughter
            # We're concatenating parents with a single daughter into their daughter
            # So we need to update any other parents that pointed to the old daughter
            # to instead point to the new daughter.
            for daughter in (Daughter1, Daughter2, Daughter3):
                daughter[np.where(daughter == vessel)] = Vessel_Indexes[index]

    Vessel_Indexes = np.delete(Vessel_Indexes, vessels_to_delete)
    Daughter1 = np.delete(Daughter1, vessels_to_delete)
    Daughter2 = np.delete(Daughter2, vessels_to_delete)
    Daughter3 = np.delete(Daughter3, vessels_to_delete)
    Length = np.delete(Length, vessels_to_delete)
    for i in vessels_to_delete:
        del elem_lengths[i]
        del elem_rads_dict[i]

    # Re-indexes vessels from 1 to number of vessels
    old2new_index_dict = {0: 0}
    for i, vessel in enumerate(Vessel_Indexes):
        old2new_index_dict[vessel] = i + 1
    Vessel_Indexes = np.arange(np.size(Vessel_Indexes))
    for i in range(np.size(Daughter1)):
        Daughter1[i] = old2new_index_dict[Daughter1[i]]
        Daughter2[i] = old2new_index_dict[Daughter2[i]]
        Daughter3[i] = old2new_index_dict[Daughter3[i]]

    logger.debug(
        f"{filename} loaded with the following parameters:\n"
        f"Daughter1 shape:\n{Daughter1.shape}\n"
        f"Daughter2 shape:\n{Daughter2.shape}\n"
        f"Daughter3 shape:\n{Daughter3.shape}\n"
        f"Length shape:\n{Length.shape}\n"
        f"Vessel_Indexes shape:\n{Vessel_Indexes.shape}\n"
        f"elem_lengths shape:\t{len(elem_lengths)}\n"
        f"elem_rads_dict shape:\t{len(elem_rads_dict)}\n"
    )

    if (
        Daughter1.shape != Vessel_Indexes.shape
        or Daughter2.shape != Vessel_Indexes.shape
        or Daughter3.shape != Vessel_Indexes.shape
        or Length.shape != Vessel_Indexes.shape
        or len(elem_lengths) != Vessel_Indexes.shape[0]
        or len(elem_rads_dict) != Vessel_Indexes.shape[0]
    ):
        logger.critical(
            "All outputs should have the same length.\n"
            f"Please check the input file {filename} for errors.\n"
        )
        raise ValueError

    # Loads the vessel names
    if load_names:
        vessel_names = data["Vessel name"]

        return (
            Daughter1,
            Daughter2,
            Daughter3,
            Length,
            Vessel_Indexes,
            elem_lengths,
            elem_rads_dict,
            vessel_names,
        )

    return (
        Daughter1,
        Daughter2,
        Daughter3,
        Length,
        Vessel_Indexes,
        elem_lengths,
        elem_rads_dict,
    )


def Load_Model_Params_From_TOML(filename="data/ADAN56/model_parameters.toml"):
    """Loads in model parameters from a TOML file.

    Loads in general variables related to properties of the solver and blood.

    Args:
        filename (str, optional) : Relative path to TOML file for user variables.

    Returns:
        dx (float) : Desired maximum dx (cm).
        dt (float) : Time step (s).
        rho (float) : Blood density (kg m^(-3)).
        mu (float) : Blood dynamic viscosity (Pa s).
        xi (float) : Friction coefficient.
        eta (int) : Velocity profile.
        youngs_mod (float) : Young's modulus (kPa).
        pres_sys (float) : Systolic pressure (kPa).
        pres_ext (float) : External pressure (kPa).
        pres_out (float) : Outflow pressure (kPa).
        max_cycle (int) : max number of cardiac cycles.
        ncycle (int) : number of cardiac cycles.
        tol (float) : convergence tolerance.
    """

    data = toml.load(filename)

    dx = data["dx"]
    dt = data["dt"]
    rho = data["rho"]
    mu = data["mu"]
    xi = data["xi"]
    eta = data["eta"]
    youngs_mod = data["youngs_mod"]
    pres_sys = data["pres_sys"]
    pres_ext = data["pres_ext"]
    pres_out = data["pres_out"]
    max_cycle = data["max_cycle"]
    ncycle = data["ncycle"]
    tol = data["tol"]

    logger.debug(
        f"Loaded the following variables from {filename}:\n"
        f"dx:\t\t{dx}\n"
        f"dt:\t\t{dt}\n"
        f"rho:\t\t{rho}\n"
        f"mu:\t\t{mu}\n"
        f"xi:\t\t{xi}\n"
        f"eta:\t\t{eta}\n"
        f"youngs_mod:\t{youngs_mod}\n"
        f"pres_sys:\t{pres_sys}\n"
        f"pres_ext:\t{pres_ext}\n"
        f"pres_out:\t{pres_out}\n"
        f"max_cycle:\t{max_cycle}\n"
        f"ncycle:\t\t{ncycle}\n"
        f"tol:\t\t{tol}\n"
    )

    return (
        dx,
        dt,
        rho,
        mu,
        xi,
        eta,
        youngs_mod,
        pres_sys,
        pres_ext,
        pres_out,
        max_cycle,
        ncycle,
        tol,
    )


def Load_Inflow_Params(filename="data/ADAN56/mesh.xlsx"):
    """Loads input parameters from an excel file.

    Loads in dt, total time at each interval, inflow pressures, left aortic pressures, left ventricle pressure.

    Args:
        filename (str, optional) : Path to the input variables matlab file.

    Returns:
        time (float) : The running time at each interval.
        inflow (float) : The inflow pressure.
        LA_pres (float) : The Left Aortic Pressure.
        LV_pres (float) : The Left Ventricle pressure.
    """

    # Currently gets the LA, LV pressure from a matlab file!
    mat = scipy.io.loadmat("data/Input_Variables.mat")

    LA_pres = mat["Aortic_Pressure_L"].squeeze()
    LV_pres = mat["LV_Pressure"].squeeze()
    LV_pres = LV_pres * 5 / 6

    inflow = mat["Flow_LCA"].squeeze()
    time = mat["t"].squeeze()

    logger.debug(
        f"Loaded the following input parameters from {filename}\n"
        "---Shapes---\n"
        f"time:\t\t{time.shape}\n"
        f"inflow:\t\t{inflow.shape}\n"
        f"LA_pres:\t{LA_pres.shape}\n"
        f"LV_pres:\t{LV_pres.shape}\n"
    )
    logger.warning(
        "Currently, LA_pres and LV_pres are loaded from an FFR matlab file!\n"
    )

    return time, inflow, LA_pres, LV_pres


# Loading matlab files
def Load_FFR_mat_mesh(filename="data/MatInput.mat"):
    """Loads vessels from a Matlab file.

    Loads the vessel connection information, vessel lengths, vessel indexes, element lengths and radii.
    Consider representing the following structure:
        - Vessel 1 bifurcates into vessels 2 and 3.
        - Vessel 2 leads solely into vessel 4.
        - Vessel 3 trifurcates into vessels 5, 6 and 7.
        - Vessels 4, 5, and 6 all terminate.
        - Vessel 7 leads solely into vessel 8.
    This would be represented by the following:
        - Vessel    = [1, 2, 3, 4, 5, 6, 7, 8]
        - Daughter1 = [2, 4, 5, 0, 0, 0, 8, 0]
        - Daughter2 = [3, 0, 6, 0, 0, 0, 0, 0]
        - Daughter3 = [0, 0, 7, 0, 0, 0, 0, 0]

    That is, the daughters of Vessel[i] are Daughter1[i], Daughter2[i] and Daughter3[i].
    Currently only a maximum of 3 daughter vessels are supported.
    Daughter1 is read first, so Daughter's 2 and 3 must only be used for bi- and trifurcations respectively.

    Args:

        filename (str, optional) : The filename for the matlab file. Defaults to 'data/MatInput.mat'.

    Returns:

        Daughter1 (ndarray) : A 1D array of integers containing the daughter vessels.
            Each integer in a column represents the daughter of that particular vessel.
        Daughter2 (ndarray) : A 1D array of integers containing any bifurcations.
            Each integer in a column represents the daughter of that particular vessel.
        Daughter3 (ndarray) : A 1D array of integers containing any trifurcations.
            Each integer in a column represents the daughter of that particular vessel.
        Length (ndarray) : An N by 1D array of the total length of each vessel, where N is the number of vessels.
        Vessel_Indexes (ndarry) : An N by 1D array of the vessel indexes, where N is the number of vessels.
        elem_lengths (dict) : A dictionary containing the element lengths (floats) for each vessel.
            The dictionary has the format "VESSEL INDEX" : "VESSEL LENGTHS", where "VESSEL LENGTHS" is an ndarry of element lengths.
        elem_rads_dict (dict) : A dictionary containing the element radius (floats) for each vessel.
            The dictionary has the format "VESSEL INDEX" : "VESSEL RADII", where "VESSEL RADII" is an ndarry of element radii.
    """

    mat = scipy.io.loadmat(filename)

    Daughter1 = mat["Daughter1"]
    Daughter2 = mat["Daughter2"]
    Daughter3 = mat["Daughter3"]

    Length = np.divide(mat["Length"], 10)

    Vessel_Indexes = mat["Vessel"]

    elem_lengths = {
        "1": mat["l1"],
        "2": mat["l2"],
        "3": mat["l3"],
        "4": mat["l4"],
        "5": mat["l5"],
    }
    elem_lengths = {key: elem_lengths[key] / 10 for key in elem_lengths.keys()}
    elem_rads_dict = {
        "1": mat["r1"],
        "2": mat["r2"],
        "3": mat["r3"],
        "4": mat["r4"],
        "5": mat["r5"],
    }
    elem_rads_dict = {key: elem_rads_dict[key] / 10 for key in elem_rads_dict.keys()}

    logger.debug(
        f"{filename} loaded with the following parameters:\n"
        f"Daughter1:\n{Daughter1}\n"
        f"Daughter2:\n{Daughter2}\n"
        f"Daughter3:\n{Daughter3}\n"
        f"Length:\n{Length}\n"
        f"Vessel_Indexes:\n{Vessel_Indexes}\n"
        f"elem_lengths shape:\t{len(elem_lengths)}\n"
        f"elem_rads_dict shape:\t{len(elem_rads_dict)}\n"
    )

    return (
        Daughter1,
        Daughter2,
        Daughter3,
        Length,
        Vessel_Indexes,
        elem_lengths,
        elem_rads_dict,
    )


def Load_FFR_inflow_params(filename="data/Input_Variables.mat"):
    """Loads input parameters from a matlab file.

    Loads in dt, total time at each interval, inflow pressures, left aortic pressures, left ventricle pressure.

    Args:
        filename (str, optional) : Path to the input variables matlab file.

    Returns:
        dt (float) : The time interval step size.
        time (float) : The running time at each interval.
        inflow (float) : The inflow pressure.
        LA_pres (float) : The Left Aortic Pressure.
        LV_pres (float) : The Left Ventricle pressure.
    """

    mat = scipy.io.loadmat(filename)

    LA_pres = mat["Aortic_Pressure_L"].squeeze()
    inflow = mat["Flow_LCA"].squeeze()
    LV_pres = mat["LV_Pressure"].squeeze()
    LV_pres = LV_pres * 5 / 6
    time = mat["t"].squeeze()
    dt = mat["dt"].squeeze()

    logger.debug(
        f"Loaded the following input parameters from {filename}\n"
        f"dt:\t\t{dt}\n"
        "---Shapes---\n"
        f"time:\t\t{time.shape}\n"
        f"inflow:\t\t{inflow.shape}\n"
        f"LA_pres:\t{LA_pres.shape}\n"
        f"LV_pres:\t{LV_pres.shape}\n"
    )

    return dt, time, inflow, LA_pres, LV_pres
