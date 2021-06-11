#! /usr/bin/env python
"""Code for loading in inputs."""

# Module imports
import numpy as np
import pandas as pd
import scipy
import toml
from loguru import logger

# Class for model
class Load_Inputs:
    """Model parameters

    Args:
        model_param_filename (str, optional) : Path to the TOML file containing the model parameters.
            Defaults to 'data/ADAN56/model_parameters.toml'.
        mesh_filename (str, optional) : Path to the mesh parameters file.
            Defaults to 'data/ADAN56/mesh.xlsx'.
            For 'ADAN56' this must be an excel file. For 'FFR' this must be a matlab file.
            For 'ADAN56' please follow the format in 'data/ADAN56/mesh.xlsx'.
        inflow_filename (str, optional) : Path to the inflow parameters.
            Defaults to 'data/ADAN56/mesh.xlsx'.
            For 'ADAN56' this is sheet 3 in the 'mesh.xlsx' file.
        load_names (bool, optional) : If True loads in the vessel names. Default is True.
        scenario (str, optional) : Currently either 'ADAN56' or 'FFR'. Defaults to 'ADAN56'.
            If an unrecognised scenario is passed the user is expected to set up there own scenario.
            This is done by manually calling methods, assigning model variables and writing input files.
        windkessel_model (int, optional) : The type of Windkessel model to implement.
            Currently only 3- and 5-element Windkessel models are supported.
            Defaults to 5.
        Load_wk_values (bool, optional) : Whether to load the in the Windkessel values from an excel sheet.
            Defaults to False.

    Attributes:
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
        Daughter1 (ndarray) : A 1D array of integers containing the daughter vessels.
            Each integer in a column represents the daughter of that particular vessel.
        Daughter2 (ndarray) : A 1D array of integers containing any bifurcations.
            Each integer in a column represents the daughter of that particular vessel.
        Daughter3 (ndarray) : A 1D array of integers containing any trifurcations.
            Each integer in a column represents the daughter of that particular vessel.
        Length (ndarray) : An N by 1D array of the total length of each vessel, where N is the number of vessels.
        Vessel_Indexes (ndarry) : An N by 1D array of the vessel indexes, where N is the number of vessels.
        elem_lengths_dict (dict) : A dictionary containing the element lengths (floats) for each vessel.
            The dictionary has the format "VESSEL INDEX" : "VESSEL LENGTHS", where "VESSEL LENGTHS" is an ndarry of element lengths.
        elem_rads_dict (dict) : A dictionary containing the element radius (floats) for each vessel.
            The dictionary has the format "VESSEL INDEX" : "VESSEL RADII", where "VESSEL RADII" is an ndarry of element radii.
        t (float) : The running time at each interval.
        inflow (float) : The inflow rate.
        inlet_pres (float) : The Left Aortic Pressure.
        outlet_pres (float) : The Left Ventricle pressure.
        p0arterys (float) : Initial pressure of the arteries in Ba.
        p0veins (float) : Initial pressure of the veins in Ba.
        p0arteryp (float) : Initial pressure of the pulmonary arteries in Ba.
        p0veinp (float) : Initial pressure of the pulmonary veins in Ba.
        p0hepven (float) : Initial pressure of the hepatic veins in Ba.
        wk_model (int) : Windkessel model type.
        load_wk (bool) : Whether to read in Windkessel values from an excel sheet.
    """

    def __init__(
        self,
        model_param_filename="data/ADAN56/model_parameters.toml",
        mesh_filename="data/ADAN56/mesh.xlsx",
        inflow_filename="data/ADAN56/mesh.xlsx",
        load_names=True,
        scenario="ADAN56",
        windkessel_model=5,
        load_wk_values=False,
    ):
        # Loads in model parameters
        self.Load_Model_Params_From_TOML(filename=model_param_filename)

        # Sets the Windkessel Parameters
        self.wk_model = windkessel_model
        self.load_wk = load_wk_values
        if load_wk_values:
            self.Load_Windkessel(
                filename="data/ADAN56/Adan56.xls",
                no_elemements=windkessel_model,
                R1_header="Z",
                R2_header="R",
                C1_header="C",
            )

        if scenario == "ADAN56":
            # Loads in mesh parameters
            self.Load_Mesh_From_excel(
                filename=mesh_filename, dx=self.dx, load_names=load_names
            )

            # Loads in inflow parameters (for ADAN inflow is excepted in sheet 3 of the mesh excel sheet).
            self.Load_Inflow_Params(filename=inflow_filename)

        elif scenario == "FFR":
            # Loads in mesh parameters
            self.Load_FFR_mat_mesh(filename=mesh_filename)

            # Loads in model parameters
            self.Load_FFR_inflow_params(filename=inflow_filename)

        else:
            logger.warning(
                f"Scenario {scenario} not recognised.\n"
                "Please manually load in mesh, model and inflow parameters."
            )

    # Loads in model parameters from a TOML file
    def Load_Model_Params_From_TOML(self, filename="data/ADAN56/model_parameters.toml"):
        """Loads in model parameters from a TOML file.

        Loads in general variables related to properties of the solver and blood.

        Args:
            filename (str, optional) : Relative path to TOML file for user variables.

        Returns:
            bool : Returns True if successful. False otherwise.
        """

        data = toml.load(filename)

        # Updates internal variables
        self.dx = data["dx"]
        self.dt = data["dt"]
        self.rho = data["rho"]
        self.mu = data["mu"]
        self.xi = data["xi"]
        self.eta = data["eta"]
        self.youngs_mod = data["youngs_mod"]
        self.wall_const_a = data["a"]
        self.wall_const_b = data["b"]
        self.wall_const_c = data["c"]
        self.wall_const_d = data["d"]
        self.pres_sys = data["pres_sys"]
        self.pres_ext = data["pres_ext"]
        self.pres_out = data["pres_out"]
        self.p0_arterys = data["p0_arterys"]
        self.p0_veins = data["p0_veins"]
        self.max_cycle = data["max_cycle"]
        self.ncycle = data["ncycle"]
        self.tol = data["tol"]

        logger.debug(
            f"Loaded the following variables from {filename}:\n"
            f"dx:\t\t{self.dx}\n"
            f"dt:\t\t{self.dt}\n"
            f"rho:\t\t{self.rho}\n"
            f"mu:\t\t{self.mu}\n"
            f"xi:\t\t{self.xi}\n"
            f"eta:\t\t{self.eta}\n"
            f"youngs_mod:\t{self.youngs_mod}\n"
            f"pres_sys:\t{self.pres_sys}\n"
            f"pres_ext:\t{self.pres_ext}\n"
            f"pres_out:\t{self.pres_out}\n"
            f"max_cycle:\t{self.max_cycle}\n"
            f"ncycle:\t\t{self.ncycle}\n"
            f"tol:\t\t{self.tol}\n"
        )

        return True

    # Loads in vessels from a spread sheet
    def Load_Mesh_From_excel(
        self, filename="data/ADAN56/mesh.xlsx", dx=0.5, load_names=True
    ):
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
            load_names (bool, optional) : Whether to load the vessel names.
                Defaults to True.

        Returns:
            bool : True if successful. False otherwise.
        """

        logger.debug(f"Reading mesh from {filename}.\n")

        # Gets the vessel connection structure
        data = pd.read_excel(filename, sheet_name=0)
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

        # Calculates the element lengths and area
        no_vessel_elems = np.ceil(Length / dx).astype(int)
        vessel_dx = Length / no_vessel_elems
        elem_lengths_dict = {}
        elem_area_dict = {}
        area_init = (rads_init ** 2) * np.pi
        area_fin = (rads_fin ** 2) * np.pi
        for i, vessel in enumerate(Vessel_Indexes):
            elem_lengths_dict[vessel] = np.ones(no_vessel_elems[i]) * vessel_dx[i]
            elem_area_dict[vessel], step = np.linspace(
                area_init[i],
                area_fin[i],
                num=no_vessel_elems[i]+1,
                endpoint=False,
                retstep=True,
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

                elem_lengths_dict[index] = np.concatenate(
                    (
                        elem_lengths_dict[i],
                        elem_lengths_dict[index],
                    )
                )
                elem_area_dict[index] = np.concatenate(
                    (
                        elem_area_dict[i],
                        elem_area_dict[index][1:],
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
            del elem_lengths_dict[i]
            del elem_area_dict[i]

        # Re-indexes vessels from 1 to number of vessels
        old2new_index_dict = {0: 0}
        for i, vessel in enumerate(Vessel_Indexes):
            old2new_index_dict[vessel] = i + 1
        Vessel_Indexes = np.arange(1, np.size(Vessel_Indexes) + 1)
        for i in range(np.size(Daughter1)):
            Daughter1[i] = old2new_index_dict[Daughter1[i]]
            Daughter2[i] = old2new_index_dict[Daughter2[i]]
            Daughter3[i] = old2new_index_dict[Daughter3[i]]

        if (
            Daughter1.shape != Vessel_Indexes.shape
            or Daughter2.shape != Vessel_Indexes.shape
            or Daughter3.shape != Vessel_Indexes.shape
            or Length.shape != Vessel_Indexes.shape
            or len(elem_lengths_dict) != Vessel_Indexes.shape[0]
            or len(elem_area_dict) != Vessel_Indexes.shape[0]
        ):
            logger.critical(
                "All outputs should have the same length.\n"
                f"Please check the input file {filename} for errors.\n"
            )
            raise ValueError

        # Loads the vessel names
        if load_names:
            vessel_names = data["Vessel name"].to_numpy()
            np.delete(vessel_names, vessels_to_delete)

        # Updates internal values
        self.Daughter1 = Daughter1
        self.Daughter2 = Daughter2
        self.Daughter3 = Daughter3
        self.Length = Length
        self.Vessel_Indexes = Vessel_Indexes
        self.elem_lengths_dict = elem_lengths_dict
        self.elem_area_dict = elem_area_dict
        self.vessel_names = vessel_names

        logger.debug(
            f"{filename} loaded with the following parameters:\n"
            f"Daughter1 shape:\n{Daughter1.shape}\n"
            f"Daughter2 shape:\n{Daughter2.shape}\n"
            f"Daughter3 shape:\n{Daughter3.shape}\n"
            f"Length shape:\n{Length.shape}\n"
            f"Vessel_Indexes shape:\n{Vessel_Indexes.shape}\n"
            f"elem_lengths_dict shape:\t{len(elem_lengths_dict)}\n"
            f"elem_area_dict shape:\t{len(elem_area_dict)}\n"
        )

        return True

    # Loads inflow parameters from an excel sheet.
    def Load_Inflow_Params(self, filename="data/ADAN56/mesh.xlsx"):
        """Loads input parameters from an excel file.

        Loads in total time at each interval, inflow rate.

        Args:
            filename (str, optional) : Path to the input variables matlab file.

        Returns:
            bool
        """

        logger.debug(f"Reading in inflow parameters from {filename}.\n")

        # Reads in inflow data from excel sheet
        data = pd.read_excel(filename, sheet_name=2)
        t = data["Time (s)"].to_numpy()
        inflow = data["Flow rate (ml/s)"].to_numpy()

        # Updates internal variables
        self.t = t
        self.inflow = inflow

        # Sets left aortic and Left ventricle pressure
        # Currently outlet_pres and inlet_pres are used as the inlet and outlet pressure respectively.
        try:
            self.inlet_pres = np.ones(np.size(inflow)) * self.pres_sys
            self.outlet_pres = np.ones(np.size(inflow)) * self.pres_ext
        except:
            logger.critical(
                "pres_sys is not defined.\n"
                "Model parameters must be loaded before inflow parameters."
            )
            raise ValueError

        # Updates logger with output
        logger.debug(
            f"Loaded the following input parameters from {filename}\n"
            "---Shapes---\n"
            f"t:\t\t{t.shape}\n"
            f"inflow:\t\t{inflow.shape}\n"
        )

        return True

    # Loads in Windkessel parameters
    def Load_Windkessel(
        self,
        filename="data/ADAN56/mesh.xlsx",
        sheet=0,
        no_elemements=3,
        R1_header="R1 (dyne*s/cm5)",
        R2_header="R2 (dyne*s/cm5)",
        R3_header="R3 (dyne*s/cm5)",
        C1_header="Compliance (cm5/dyne)",
        C2_header="Compliance 2(cm5/dyne)",
    ):
        """Loads in the Windkessel resistances and compliance(s).

        Args:
            filename (str, optional) : Path to Excel containing the Windkessel Parameters.
                Defaults to "data/ADAN56/mesh.xlsx".
            sheet (int, optional) : The sheet name of the excel file.
                This can also be a string.
                Defaults to 1.
            no_elemements (int, optional) The number of elements in the Windkessel model.
                Currently only 3-element and 5-element are supported.
                Defaults to 3.
            R1_header (str, optional) : The header for the arterial characteristic impedance.
                Defaults to "R1 (dyne*s/cm5)".
            R2_header (str, optional) : The header for the arterial to venous vascular bed resistance.
                Defaults to "R2 (dyne*s/cm5)".
            R3_header (str, optional) : The header for the vascular bed to veins impedance.
                Defaults to "R3 (dyne*s/cm5)".
            C1_header (str, optional) : The header for the arterial side vascular bed compliance.
                Defaults to "Compliance (cm5/dyne)".
            C2_header (str, optional) : The header for the venous side vascular bed compliance.
                Defaults to "Compliance 2(cm5/dyne)".

        """

        logger.debug(
            f"Loading a {no_elemements} Windkessel model from {filename} (sheet {sheet})\n"
            "Headers are:\n"
            f"R1_header:\t{R1_header}\n"
            f"R2_header:\t{R2_header}\n"
            f"R3_header:\t{R3_header}\n"
            f"C1_header:\t{C1_header}\n"
            f"C2_header:\t{C2_header}\n"
        )

        # Checks the model type
        if no_elemements != self.wk_model:
            logger.warning(
                f"Loading a {no_elemements} Windkessel model which is different to the initially specified value of a {self.wk_model} element model.\n"
                f"Updating the object Windkessel model type to be a {no_elemements} model.\n"
                "Not really an issue, but just keeping you in the loop.\n"
            )
            self.wk_model = no_elemements

        # Reads in the Windkessel values
        data = pd.read_excel(filename, sheet_name=sheet)

        R1 = data[R1_header].to_numpy()
        self.R1 = R1[R1 > 0]
        R2 = data[R2_header].to_numpy()
        self.R2 = R2[R2 > 0]
        C1 = data[C1_header].to_numpy()
        self.C1 = C1[C1 > 0]

        # Reads additional values if necessary
        # For 3 element, sets R3 to be very high and C3 to be very low.
        if no_elemements == 3:
            self.R3 = 1e16 * np.ones(self.R1.shape)
            self.C2 = 0 * np.ones(self.R1.shape)
        elif no_elemements == 5:
            R3 = data[R3_header].to_numpy()
            self.R3 = R3[R3 > 0]
            C2 = data[C2_header].to_numpy()
            self.C2 = C2[C2 > 0]
        else:
            logger.critical(
                f"A {no_elemements} element Windkessel model has not been implemented yet!\n"
            )
            raise NotImplemented

        return True

    # Loading matlab files
    def Load_FFR_mat_mesh(self, filename="data/MatInput.mat"):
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

            bool : True if successful. False otherwise.

        """

        mat = scipy.io.loadmat(filename)

        Daughter1 = mat["Daughter1"]
        Daughter2 = mat["Daughter2"]
        Daughter3 = mat["Daughter3"]

        Length = np.divide(mat["Length"], 10)

        Vessel_Indexes = mat["Vessel"]

        elem_lengths_dict = {
            "1": mat["l1"],
            "2": mat["l2"],
            "3": mat["l3"],
            "4": mat["l4"],
            "5": mat["l5"],
        }
        elem_lengths_dict = {
            key: elem_lengths_dict[key] / 10 for key in elem_lengths_dict.keys()
        }
        elem_rads_dict = {
            "1": mat["r1"],
            "2": mat["r2"],
            "3": mat["r3"],
            "4": mat["r4"],
            "5": mat["r5"],
        }
        elem_rads_dict = {
            key: elem_rads_dict[key] / 10 for key in elem_rads_dict.keys()
        }

        elem_area_dict = {
            key: np.pi * (elem_rads_dict[key] ** 2) for key in elem_rads_dict.keys()
        }

        # Updates internal parameters
        self.Daughter1 = Daughter1
        self.Daughter2 = Daughter2
        self.Daughter3 = Daughter3
        self.Length = Length
        self.Vessel_Indexes = Vessel_Indexes
        self.elem_lengths_dict = elem_lengths_dict
        self.elem_rads_dict = elem_rads_dict
        self.elem_area_dict = elem_area_dict

        logger.debug(
            f"{filename} loaded with the following parameters:\n"
            f"Daughter1:\n{Daughter1}\n"
            f"Daughter2:\n{Daughter2}\n"
            f"Daughter3:\n{Daughter3}\n"
            f"Length:\n{Length}\n"
            f"Vessel_Indexes:\n{Vessel_Indexes}\n"
            f"elem_lengths_dict shape:\t{len(elem_lengths_dict)}\n"
            f"elem_rads_dict shape:\t{len(elem_rads_dict)}\n"
        )

        return True

    # Loads in inflow parameters for FFR
    def Load_FFR_inflow_params(self, filename="data/Input_Variables.mat"):
        """Loads input parameters from a matlab file.

        Loads in dt, total time at each interval, inflow pressures, left aortic pressures, left ventricle pressure.

        Args:
            filename (str, optional) : Path to the input variables matlab file.

        Returns:
            bool : True if successful. False otherwise.
        """

        mat = scipy.io.loadmat(filename)

        inlet_pres = mat["Aortic_Pressure_L"].squeeze()
        inflow = mat["Flow_LCA"].squeeze()
        outlet_pres = mat["LV_Pressure"].squeeze()
        outlet_pres = outlet_pres * 5 / 6
        t = mat["t"].squeeze()
        dt = mat["dt"].squeeze()

        self.dt = dt
        self.t = t
        self.inflow = inflow
        self.inlet_pres = inlet_pres
        self.outlet_pres = outlet_pres

        logger.debug(
            f"Loaded the following input parameters from {filename}\n"
            f"dt:\t\t{dt}\n"
            "---Shapes---\n"
            f"t:\t\t{t.shape}\n"
            f"inflow:\t\t{inflow.shape}\n"
            f"inlet_pres:\t{inlet_pres.shape}\n"
            f"outlet_pres:\t{outlet_pres.shape}\n"
        )

        return True
