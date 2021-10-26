#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger
import scipy.io
from scipy import interpolate

# Local imports
from src import Load_Inputs
from src import Parameter_Estimations
from src import Heart_Model
from src import log

# Global Values
mmHg_TO_BARYE = Parameter_Estimations.mmHg_TO_BARYE

# Class for vasculature mesh
class Vasculature_Mesh(Load_Inputs.Load_Inputs):
    """Vasculature Mesh class

    Args:
        load_params (bool, optional) : Whether to load inputs or manually set all values.
            Defaults to True.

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
        k (ndarray) : Constants (floats) for second order backward difference in time.
        x_uniform (ndarry) : A 1D float array of the uniformly spaced spatial mesh.
        position (list) : A list of the uniformly spaced spatial meshes for each vessel.
            Where each item in the list is a 1D float array of the vessel's spacial mesh.
        rad (list) : A list of the interpolated radii at each point in position.
            Where each item in the list is a 1D float array of the vessel's radii.
        rad_all (list float) : A list of all the radii.
        no_v_elem (list int) : The number of spacial steps in each vessel.
        A0 (array float) : The vessel area at each element.
        no_pres_node (array float) : The number of total elements plus the number of vessels.
        no_flow_node (array float) : Twice the number of total elements. Number of flow nodes.
        no_ttl_elem (int) : The number of total elements in of the vessels.
        La (array float) : The element lengths of all the vessels.
        global_nodes (array int) : The start and end nodes for each vessel.
        global_elems (array int) : The start and end elements for each vessel.
        Pvec (array int) : A list from zero to the total number of elements.
        upw (array int) : A list from zero to the total number of elements with duplicated values at vessel junction elements.
        dnw (array int) : A list from zero to the total number of elements with duplicated values at vessel junction nodes.
        inode (array int) : A list from zero to the total number of elements omitting the values at vessel junction elements.
        Qvec (array int) : A list from zero to the total number of elements plus the number of vessels.
        Parents (array int) : The parent vessel indexes.
        Daughters (array int) : The daughter vessel indexes.
        no_lagrange_mult (int) : Number of Lagrange multipliers.
        no_junct (int) : The number of junctions.
        c0sq (array float) : Reference wave speed squared.
        Z0 (array float) : Characteristic impedance at rest state (P - P0 - P_ext).
        KLM (array int) : A vectorisation parameter.
        ILM (array int) : A vectorisation parameter.
        JLM (array int) : A vectorisation parameter.
        HLM (array int) : A vectorisation parameter.
        FLMvecq (array int) : A vectorisation parameter.
        FLMvecp (array int) : A vectorisation parameter.

    """

    def __init__(
        self,
        model_param_filename="data/ADAN56/model_parameters.toml",
        mesh_filename="data/ADAN56/Adan56.xls",
        inflow_filename="data/ADAN56/mesh.xlsx",
        load_names=True,
        scenario="ADAN56",
        wk_model=5,
        load_wk_values=False,
        load_params=False,  # Currently does nothing
    ):

        # Defaults to not using vessel properties for k1, k2 and k3
        # This is enabled when Load_Vessel_Properties is called.
        self.use_vessel_properties = False

        # This is enabled after valves are added
        self.use_valves = False

        # This is enabled after closed loop parameters are loaded.
        self.load_vessel_types = False

        # This is enabled after a coronary model is loaded
        self.use_coronary_model = False

        # This is enabled after characteristic impedance is calculated
        self.use_characteristic_impedence = False

        # This is enabled after the liver model has been created
        self.use_liver_model = False

        super().__init__(
            model_param_filename=model_param_filename,
            mesh_filename=mesh_filename,
            inflow_filename=inflow_filename,
            load_names=load_names,
            scenario=scenario,
            wk_model=wk_model,
            load_wk_values=load_wk_values,
        )

    def _split_vessels(self, valves):
        """Splits the vessels according the valve position.

        Args:
            valves (ndarray) : The number of valves per vessel.

        Returns:
            return value (bool) : True if successful, False otherwise.
        """

        # Gets the new total number of vessels
        new_total_vessels = int(valves.size + np.sum(valves))

        # Initialises variables
        old = np.zeros(valves.size)
        new = np.zeros(new_total_vessels)
        new_valves_1 = np.zeros((new_total_vessels))
        new_valves_2 = np.zeros((new_total_vessels))
        new_vessel_indexes = np.zeros((new_total_vessels), dtype=int)
        new_length = np.zeros((new_total_vessels))
        new_daughter_1 = np.zeros((new_total_vessels), dtype=int)
        new_daughter_2 = np.zeros((new_total_vessels), dtype=int)
        new_daughter_3 = np.zeros((new_total_vessels), dtype=int)
        new_area_start = np.zeros((new_total_vessels))
        new_area_end = np.zeros((new_total_vessels))
        new_terminal = np.zeros((new_total_vessels), dtype=int)
        new_VB = np.empty((new_total_vessels), dtype=self.VB.dtype)
        new_vessel_type = np.zeros((new_total_vessels), dtype=int)
        new_heart = np.zeros((new_total_vessels), dtype=int)
        new_vessel_names = np.zeros((new_total_vessels), dtype=str)
        extra_vessels = np.zeros((new_total_vessels), dtype=int)

        # Initialises indexing variables
        j = 0
        extra = 0

        # Loops over all vessels and splits if they have a valve
        for i, vessel_idx in enumerate(self.Vessel_Indexes):

            # Case for no valves (copies old values into new arrays)
            if valves[i] == 0:
                old[i] = i
                new[i] = j
                new_valves_1[j] = 0
                new_valves_2[j] = 0
                new_vessel_indexes[j] = vessel_idx + extra
                new_length[j] = self.Length[i]
                new_daughter_1[j] = self.Daughter1[i]
                new_daughter_2[j] = self.Daughter2[i]
                new_daughter_3[j] = self.Daughter3[i]
                new_area_start[j] = self.area_init[i]
                new_area_end[j] = self.area_fin[i]
                new_terminal[j] = self.terminal[i]
                new_VB[j] = self.VB[i]
                new_heart[j] = self.heart[i]
                new_vessel_type[j] = self.vessel_type[i]
                new_vessel_names[j] = self.vessel_names[i]
                extra_vessels[j] = extra
                j += 1

            elif valves[i] > 0:

                # Splits the values
                vessel_split = int(valves[i] + 1)
                L = self.Length[i] / vessel_split
                old[i] = i
                new[i] = j

                # Gets the difference in area.
                # If the difference is zero dA = 0 and the code should still work fine.
                dA = (self.area_fin[i] - self.area_init[i]) / vessel_split
                A = self.area_init[i] - dA

                for h in range(vessel_split):
                    A += dA
                    new_length[j] = L
                    new_vessel_names[j] = self.vessel_names[i]
                    new_vessel_indexes[j] = vessel_idx + extra
                    new_area_start[j] = A
                    new_area_end[j] = A + dA
                    extra_vessels[j] = extra
                    new_vessel_type[j] = self.vessel_type[i]
                    new_terminal[j] = self.terminal[i]

                    if h == 0:
                        new_heart[j] = 0
                        new_valves_1[j] = 0
                        new_valves_2[j] = 1
                        new_VB[j] = self.VB[i]
                        extra += 1
                    elif h < (vessel_split - 1):
                        new_heart[j] = 0
                        new_valves_1[j] = 1
                        new_valves_2[j] = 1
                        new_VB[j] = "0"
                        extra += 1
                    else:
                        new_heart[j] = self.heart[i]
                        new_valves_1[j] = 1
                        new_valves_2[j] = 0
                        new_VB[j] = "0"
                        new_daughter_1[j] = self.Daughter1[i]
                        new_daughter_2[j] = self.Daughter2[i]
                        new_daughter_3[j] = self.Daughter3[i]

                    j += 1

        # Updates daughters
        old = np.delete(old, 0)
        new = np.delete(new, 0)
        new_Daughter1 = np.zeros((new_daughter_1.size))
        new_Daughter2 = np.zeros((new_daughter_2.size))
        new_Daughter3 = np.zeros((new_daughter_3.size))
        for i in range(old.size):
            # Daughter1
            n = np.flatnonzero(new_daughter_1 == old[i])
            new_Daughter1[n] = new[i]
            # Daughter2
            n = np.flatnonzero(new_daughter_2 == old[i])
            new_Daughter2[n] = new[i]
            # Daughter3
            n = np.flatnonzero(new_daughter_3 == old[i])
            new_Daughter3[n] = new[i]

        # Updates vales
        new_valves_2[np.flatnonzero(new_valves_2 > 0)] = np.flatnonzero(
            new_valves_1 > 0
        )

        # Assigns outputs
        self.valves = new_valves_2
        self.Vessel_Indexes = new_vessel_indexes
        self.Daughter1 = new_Daughter1
        self.Daughter2 = new_Daughter2
        self.Daughter3 = new_Daughter3
        self.Length = new_length
        self.area_init = new_area_start
        self.area_fin = new_area_start
        self.Terminal = new_terminal
        self.VB = new_VB
        self.heart = new_heart
        self.vessel_type = new_vessel_type
        self.vessel_names = new_vessel_names

        return True

    def _create_area_and_length_dict(self):
        """Creates area and length vessel dictionaries

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        # Calculates the element lengths and area
        no_vessel_elems = np.ceil(self.Length / self.dx).astype(int)
        vessel_dx = self.Length / no_vessel_elems
        self.elem_lengths_dict = {}
        self.elem_area_dict = {}
        for i, vessel in enumerate(self.Vessel_Indexes):

            self.elem_lengths_dict[vessel] = np.ones(no_vessel_elems[i]) * vessel_dx[i]
            self.elem_area_dict[vessel] = np.linspace(
                self.area_init[i],
                self.area_fin[i],
                num=no_vessel_elems[i] + 1,
                endpoint=False,
                retstep=False,
            )

    def add_valves(
        self,
        threshold_length=4,
        valves_per_cm=4,
        omit_valves=[165, 167, 190, 192, 194, 199],
    ):
        """Adds valves to systemic and head/neck arteries.

        Works by splitting up systemic venous vessels.

        Args:
            threshold_length (float, optional) : The length threshold (cm) to add valves.
                Defaults to 4.
            valves_per_cm (float, optional) : The number of valves per cm for vessels with
                a length greater than the threshold_length.
                Defaults to 1.
            omit_valves (ndarray, optional) : The positions of the vessels to omit from
                valve assignment.
                Defaults to [166, 168, 191, 193, 195, 200].
                These are the inferior and superior vena cava vessel locations.

        Returns:
            return value (bool) : True if successful, False otherwise.
        """

        # Finds vessels to add valves
        vessel_pos = np.arange(self.Vessel_Indexes.size)
        systemic_veins = np.flatnonzero(
            np.isin(vessel_pos, self.sys_ven_pos)
            + np.isin(vessel_pos, self.headneck_ven_pos)
        )
        valve_vessels = np.flatnonzero(self.Length[systemic_veins] > threshold_length)
        valves = np.zeros((self.Length.size))

        # Calculates the number of valves for each vessel
        no_valves = np.round(self.Length[systemic_veins[valve_vessels]] / valves_per_cm)
        valves[systemic_veins[valve_vessels]] = no_valves

        # Omits specified values
        omit_valves = np.array(omit_valves)
        valves[omit_valves] = 0

        # Splits the vessels
        self._split_vessels(valves)

        # Re-creates vessel indexing
        self._create_area_and_length_dict()

        # Re-gets vessel positions
        self.get_vessel_types(self.vessel_type)

        return True

    def temporal_mesh(self, load_boundaries=True):
        """Creates a time uniform mesh from original data via interpolation

        Args:
            load_boundaries (bool, optional) : If True, loads, inflow, inlet pressure and
                outline pressure as boundary conditions.
                If False, gets the time array from the period.
                Defaults to True.

        Returns:
            bool : True if successful. False otherwise.
        """

        dt = self.dt

        # Interpolates the boundary conditions
        if load_boundaries:
            t = self.t
            no_steps = int(np.ceil(t[-1] / dt)) + 1
            t_new = np.linspace(
                0,
                t[-1],
                num=no_steps,
                endpoint=True,
            )

            inflow = self.inflow
            inlet_pres = self.inlet_pres
            outlet_pres = self.outlet_pres

            f_inflow = interpolate.PchipInterpolator(t, inflow)
            f_inlet_pres = interpolate.PchipInterpolator(t, inlet_pres)
            f_lv_press = interpolate.PchipInterpolator(t, outlet_pres)

            inflow_interpolated = f_inflow(t_new)
            inlet_pres_interpolated = f_inlet_pres(t_new)
            outlet_pres_interpolated = f_lv_press(t_new)

        # Gets the time array from the period
        else:
            no_steps = int(np.ceil(self.period / dt)) + 1
            t_new = np.linspace(
                0,
                self.period,
                num=no_steps,
                endpoint=True,
            )

        # Second order backward difference in time
        k = np.array([3 / (2 * dt), -2 / dt, 1 / (2 * dt)])

        # Updates internal parameters
        self.dt = dt
        self.t = t_new
        self.k = k

        if load_boundaries:
            self.inflow = inflow_interpolated
            self.inlet_pres = inlet_pres_interpolated
            self.outlet_pres = outlet_pres_interpolated

        log.inspect_variables(
            {
                "dt": self.dt,
                "t": self.t,
                "k": self.k,
            }
        )
        return True

    # Creates a spatial mesh
    def spatial_mesh(self, linear_area=False):
        """Creates a spatial mesh

        Uses interpolation to sample radius at uniformly spaced intervals.

        Args:
            linear_area (bool, optional) : If true, assumes A increases linearly with x.
                If false, interpolates to obtain area.

        Returns:
            return value (bool) : True if successful, False otherwise

        Todo:
            * @todo Change function to be 0 indexed @ts.
        """

        # Assigns internal variables
        a = self.elem_area_dict
        L = self.elem_lengths_dict
        dx = self.dx
        vessel_ttl_length = self.Length

        logger.debug(
            "spatial_mesh called with arguments:\n"
            f"a ({type(a)}), size:\t {len(a)}\n"
            f"L ({type(L)}), size:\t {len(L)}\n"
            f"dx:\t {dx}\n"
            f"vessel_ttl_length:\t {vessel_ttl_length}\n"
        )

        # Gets the total number of elements in each vessel
        # If the number of elements is odd, add 1 to make even
        el = np.ceil(vessel_ttl_length / dx)
        m = np.mod(el, 2)
        v = el + m

        # Makes node spacing equidistant
        for t, i in enumerate(L):

            # Converts element wise distance into cumulative distance
            xold = L[i]
            x = np.zeros((np.size(xold, axis=0) + 1))
            x[1:] = np.cumsum(xold)

            # Assigns x_uniform as uniform spacial mesh
            x_uniform = np.linspace(
                x[0],
                x[-1],
                num=int(v[t]) + 1,
                endpoint=True,
            )

            # Gets a at x_uniform points from interpolation
            a_array = np.asarray(a[i]).squeeze()
            if linear_area:
                a_uniform = np.linspace(
                    a_array[0], a_array[-1], num=int(v[t]) + 1, endpoint=True
                )

            else:
                f = interpolate.PchipInterpolator(x, a_array)
                a_uniform = f(x_uniform)

            if t == 0:
                position = [x_uniform]
                area = [a_uniform]
                area_all = [*a_uniform]
            else:
                position.append(x_uniform)
                area.append(a_uniform)
                area_all.extend(a_uniform)

        # Updates internal variables
        area_all = np.array(area_all)
        self.x_uniform = x_uniform
        self.position = position
        self.area_dict = area
        self.A0 = area_all
        self.no_v_elem = v

        logger.debug(
            "spatial_mesh() finished, returning arguments:\n"
            f"x_uniform \t({type(x_uniform)}), \tsize: {np.shape(x_uniform)}\n"
            f"position \t({type(position)}), \t\tsize: {np.shape(position)}\n"
            f"area \t\t({type(area)}), \t\tsize: {np.shape(area)}\n"
            f"area_all \t({type(area_all)}), \t\tsize: {np.shape(area_all)}\n"
            f"v \t\t({type(v)}), \tsize: {np.shape(v)}\n"
        )
        return True

    def viscoelasticity_pos_vector(self):
        """Creates a viscoelasticity position vector

        Based on the viscoelasticity model by Maynard and Smolich 2015:

        Gamma = b1/D + b0

        where Gamma is the wall viscosity coefficient,
        b1 = 100 g cm /s,
        b0 = 400 g/s,
        and D is the vessel diameter.

        For systemic and pulmonary veins:

        Gamma = 200 g/s

        The purpose of this function is to calculate the positions of the element nodes.
        That is, the nodes used in the area, flow and length component of the viscosity
        calculation.
        """

        # Assigns internal variables
        no_vessels = self.no_vessels
        Length = self.Length
        vessel_type = self.vessel_type
        global_elems = self.global_elems
        global_nodes = self.global_nodes

        # Main code to get position
        # TODO: Very inefficient and confusing. Replace this!
        pos = 0
        IN = 0
        max_pos = global_elems[-1, 1] - no_vessels
        cdv = np.zeros((max_pos, 4, 1))
        Lsolveb = np.zeros((max_pos, 1))
        b0b = np.zeros((max_pos, 1))
        b1b = np.zeros((max_pos, 1))
        for i in range(no_vessels):
            nel = np.arange(2 * global_elems[i, 0] - 1, 2 * global_elems[i, 1])
            IN += nel.size - 2  # Number of internal nodes (used for viscoelasticity)

            posb = 0
            for internal in range(int((nel.size - 2) / 2)):
                cdv[pos, :, 0] = nel[posb : posb + 4]
                Lsolveb[pos, :] = Length[i]

                if vessel_type[i] in [1, 2, 3]:
                    b0b[pos, 0] = 400
                    b1b[pos, 0] = 100
                else:
                    b0b[pos, 0] = 200
                    b1b[pos, 0] = 0

                pos += 1
                posb += 2

        cd = np.zeros((1, 4, IN))
        b0 = np.zeros((1, 1, IN))
        b1 = np.zeros((1, 1, IN))
        Lsolve = np.zeros((1, 1, IN))
        Qsolve = np.zeros((1, 1, IN))
        pos = 0
        posb = 1
        for i in range(int(IN / 2)):
            cd[0, :, pos : pos + 2] = cdv[i, :]
            b0[0, 0, pos : pos + 2] = b0b[i]
            b1[0, 0, pos : pos + 2] = b1b[i]
            Lsolve[0, 0, pos : pos + 2] = Lsolveb[i]
            Qsolve[0, 0, pos : pos + 2] = cdv[i, 1:3, 0]
            pos += 2

        # Assigns return variables
        self.viscoelas_cd = cd
        self.viscoelas_b0 = b0
        self.viscoelas_b1 = b1
        self.viscoelas_Lsolve = Lsolve
        self.viscoelas_Qsolve = Qsolve

    # Creates a nodal mesh
    def nodal_mesh(self, load_viscoelasticity=False, load_vessel_types=False):
        """Creates a nodal mesh

        Args:
            load_viscoelasticity (bool, optional) : Whether to load the viscoelasticity
                position vector.
                Defaults to False.
            load_vessel_types (bool, optional) : Whether to connect the vessels to a heart.
                If true, expects self.heart to be defined.
                Defaults to False.

        Returns:
            bool : True if successful. False otherwise.

        Todo:
            * @todo Update function description @ts @el.
            * @todo implement upw and dwn in more of a numpy way.
        """

        # Assigns internal variables
        Vessel = self.Vessel_Indexes
        no_v_elem = self.no_v_elem
        L = self.Length
        Daughter1 = self.Daughter1
        Daughter2 = self.Daughter2
        Daughter3 = self.Daughter3

        logger.debug(
            "nodal_mesh() called with arguments:\n"
            f"Vessel\t({type(Vessel)})\t{Vessel}\n"
            f"no_v_elem\t({type(no_v_elem)})\t{no_v_elem}\n"
            f"L\t({type(L)})\t{L}\n"
            f"Daughter1\t({type(Daughter1)})\t{Daughter1}\n"
            f"Daughter2\t({type(Daughter2)})\t{Daughter2}\n"
            f"Daughter3\t({type(Daughter3)})\t{Daughter3}\n"
        )
        no_vessels = np.size(Vessel)
        no_ttl_elem = int(np.sum(no_v_elem))
        no_pres_node = int(no_ttl_elem + no_vessels)
        no_flow_node = int(np.multiply(2, no_ttl_elem))

        # Gets the spacial step for each vessel
        Length = L / no_v_elem

        # Gets the global start and end element (and node) index for each vessel
        global_nodes = np.zeros([no_vessels, 2], dtype=np.intc)
        global_elems = np.zeros([no_vessels, 2], dtype=np.intc)
        k = 0
        j = 0
        Vnodes = no_v_elem + 1
        for i in range(0, no_vessels):
            global_nodes[i, 0] = k + 1
            global_nodes[i, 1] = k + Vnodes[i]
            global_elems[i, 0] = j + 1
            global_elems[i, 1] = j + no_v_elem[i]
            k = k + Vnodes[i]
            j = j + no_v_elem[i]

        Pvec = np.zeros([no_pres_node, 1], dtype=np.intc)
        upw = np.zeros([no_pres_node, 1])
        dnw = np.zeros([no_pres_node, 1])
        Qvec = np.arange(0, no_flow_node).T

        # Initialise vector for first vessel
        nodes = np.arange(global_nodes[0, 0] - 1, global_nodes[0, 1])
        nel = np.arange(global_elems[0, 0] - 1, global_elems[0, 1])
        d = np.array([Daughter1.squeeze(), Daughter2.squeeze(), Daughter3.squeeze()]).T

        # Loads in heart types or sets to zero for no heart
        if load_vessel_types:
            heart = self.heart
        else:
            heart = np.zeros(no_vessels)

        # Creates the upw and dnw arrays @todo implement this in a more numpy/python way.
        for i, V in enumerate(range(1, no_vessels + 1)):

            # Find the parents to the current vessel
            a = Daughter1 == V
            b = Daughter2 == V
            c = Daughter3 == V
            e = np.asarray(a) | np.asarray(b) | np.asarray(c)
            Parent = np.array(e).squeeze().T
            s = d[Parent]

            if Parent.any() == False and (V == 1 or heart[i] == 1):
                Pvec[global_nodes[0, 0] - 1 : global_nodes[0, 1], 0] = nodes
                nel1 = list(nel)
                nel1.insert(0, nel[0])
                nel2 = list(nel)
                nel2.append(nel[-1])
                upw[global_nodes[0, 0] - 1 : global_nodes[0, 1], 0] = np.array(nel1)
                dnw[global_nodes[0, 0] - 1 : global_nodes[0, 1], 0] = np.array(nel2)

            else:
                nodes = range(int(nodes[-1] + 1), int(nodes[-1] + 1 + Vnodes[i]))
                Pvec[global_nodes[i, 0] - 1 : global_nodes[i, 1], 0] = nodes
                nel = range(int(nel[-1] + 1), int(nel[-1] + Vnodes[i]))
                nel1 = list(nel)
                nel1.insert(0, nel[0])
                nel2 = list(nel)
                nel2.append(nel[-1])
                upw[global_nodes[i, 0] - 1 : global_nodes[i, 1], 0] = np.array(nel1)
                dnw[global_nodes[i, 0] - 1 : global_nodes[i, 1], 0] = np.array(nel2)

        # Section for Viscoelasticity position vector (node before, actual node, node after)
        if load_viscoelasticity:
            self.no_vessels = no_vessels
            self.global_elems = global_elems
            self.global_nodes = global_nodes
            self.viscoelasticity_pos_vector()

        # Finds first pressure node of each element
        # Creates an ordered list of elements, skipping the junctions
        inode = np.zeros([int(no_ttl_elem), 1])
        p = 1
        for i in range(0, int(no_ttl_elem)):
            inode[i] = p
            p = p + 1
            if any(global_elems[:, 1] - 1 == i):
                p = p + 1

        # Element spatial steps
        La = np.zeros([int(no_ttl_elem), 1])
        for i in range(0, no_vessels):
            La[global_elems[i, 0] - 1 : global_elems[i, 1], 0] = Length[i]

        # Converts indexing variables to integers
        inode = inode.astype(int)
        global_nodes = global_nodes.astype(int)
        global_elems = global_elems.astype(int)
        upw = upw.astype(int)
        dnw = dnw.astype(int)

        # Updates internal variables
        self.no_pres_node = no_pres_node
        self.no_flow_node = no_flow_node
        self.no_ttl_elem = no_ttl_elem
        self.La = La
        self.global_nodes = global_nodes
        self.global_elems = global_elems
        self.Pvec = Pvec
        self.upw = upw
        self.dnw = dnw
        self.inode = inode
        self.Qvec = Qvec

        logger.debug(
            "nodal_mesh() finished, returning:\n"
            f"no_pres_node:\t({type(no_pres_node)})\t\tvalue {no_pres_node}\n"
            f"no_flow_node:\t({type(no_flow_node)})\t\tvalue {no_flow_node}\n"
            f"no_ttl_elem:\t({type(no_ttl_elem)})\tvalue {no_ttl_elem}\n"
            f"La:\t({type(La)})\tshape {np.shape(La)}\n"
            f"global_nodes:\t({type(global_nodes)})\tshape {np.shape(global_nodes)}\n"
            f"global_elems:\t({type(global_elems)})\tshape {np.shape(global_elems)}\n"
            f"Pvec:\t({type(Pvec)})\tshape {np.shape(Pvec)}\n"
            f"upw:\t({type(upw)})\tshape {np.shape(upw)}\n"
            f"dnw:\t({type(dnw)})\tshape {np.shape(dnw)}\n"
            f"inode:\t({type(inode)})\tshape {np.shape(inode)}\n"
            f"Qvec:\t({type(Qvec)})\tshape {np.shape(Qvec)}\n"
        )

        return True

    def N_Lagrange(self):
        """Calculates the number of Lagrange multipliers within the system.

        Returns:
            bool : True if successful. False otherwise.
        """

        # Assigns internal variables
        Daughter1 = self.Daughter1
        Daughter2 = self.Daughter2
        Daughter3 = self.Daughter3
        vessel_indexes = self.Vessel_Indexes

        logger.debug(
            "N_Lagrange called with arguments:\n"
            f"Daughter1:\t\t{Daughter1}\n"
            f"Daughter2:\t\t{Daughter2}\n"
            f"Daughter3:\t\t{Daughter3}\n"
            f"vessel_indexes:\t\t{vessel_indexes}\n"
        )

        # Gets an array containing only the parent vessels
        d = np.array([Daughter1.squeeze(), Daughter2.squeeze(), Daughter3.squeeze()]).T
        da = d > 0
        da = da[:, 0] + da[:, 1] + da[:, 2]
        TP = np.arange(1, da.shape[0] + 1)[da == True]
        Parents = vessel_indexes[da]

        # Gets an array containing only the daughter vessels
        Daught = d[da, :]

        # Gets the position of the junctions and the corresponding daughters
        Dau, idx, rev_idx = np.unique(
            Daught, axis=0, return_index=True, return_inverse=True
        )
        no_junct = Dau.shape[0]

        # Gets the position of the parents
        Par = np.zeros(Dau.shape)
        Par[:, 0] = TP[idx]

        # Gets the position of the junction parents
        no_lagrange_mult = 0
        for i in range(idx.size):
            parents = TP[np.flatnonzero(i == rev_idx)]
            if parents.size == 1:  # 1 parent
                no_lagrange_mult += np.sum(Dau[i, :] > 0)
            elif parents.size == 2:  # 2 parents
                Par[i, 1] = parents[1]
                no_lagrange_mult += np.sum(Dau[i, :] > 0) + 1
            elif parents.size == 3:  # 3 parents
                Par[i, 1] = parents[1]
                Par[i, 2] = parents[2]
                no_lagrange_mult += np.sum(Dau[i, :] > 0) + 2

        # Gets the number of Lagrange multipliers
        # Updates internal variables
        self.Parents = Par
        self.Daughters = Dau
        self.no_lagrange_mult = no_lagrange_mult
        self.no_junct = no_junct

        # Logs
        logger.debug(
            "N_Lagrange finished, updating variables:\n"
            f"Parents:\t{Par}\n"
            f"Daughters:\t{Dau}\n"
            f"no_lagrange_mult:\t{no_lagrange_mult}\n"
            f"no_junct:\t{no_junct}\n"
        )

        return True

    def get_elements_from_vessel_index_list(self, vessel_index_list):
        """Gets all the elements present for a given list of vessel indexes.

        Args:
            vessel_indexes_list (list) : A list of vessel indexes.

        Returns:
            vessel_elements (ndarray) : All the elements associated with each vessel within
                vessel_indexes_list.
        """

        for i in range(vessel_index_list.size):
            ith_vessel_elems = np.arange(
                self.global_nodes[vessel_index_list[i], 0],
                self.global_nodes[vessel_index_list[i], 1] + 1,
            )

            if i == 0:
                vessel_elements = np.copy(ith_vessel_elems)
            else:
                vessel_elements = np.concatenate(
                    (vessel_elements, ith_vessel_elems),
                    axis=None,
                )

        return vessel_elements

    def get_elements_from_vessels(self):
        """Gets the elements from a selection of vessel groups.

        The groups are:
            Systemic arteries (excluding the coronary arteries).
            Systemic veins (excluding the coronary veins).
            Coronary arteries.
            Coronary veins.
            Pulmonary arteries.
            Pulmonary veins.
            Hepatic portal veins.

        Returns:
            return value (bool) : True if successful. False otherwise.

        """

        # Gets systemic arterial and venous groups (excluding coronaries)
        self.sys_art_group_pos = np.concatenate(
            (self.sys_art_pos, self.headneck_art_pos)
        )
        self.sys_ven_group_pos = np.concatenate(
            (
                self.sys_ven_pos,
                self.hepport_ven_pos,
                self.headneck_ven_pos,
            )
        )
        self.sys_art_nodes = self.get_elements_from_vessel_index_list(
            self.sys_art_group_pos
        )
        self.sys_ven_nodes = self.get_elements_from_vessel_index_list(
            self.sys_ven_group_pos
        )

        # Gets the remain elements from the vessel group.
        self.cor_art_nodes = np.arange(  # Coronary arteries
            self.global_nodes[self.cor_art_pos[0], 0],
            self.global_nodes[self.cor_art_pos[-1], 1] + 1,
        )
        self.cor_ven_nodes = np.arange(  # Coronary veins
            self.global_nodes[self.cor_ven_pos[0], 0],
            self.global_nodes[self.cor_ven_pos[-1], 1] + 1,
        )
        self.pul_art_nodes = np.arange(  # Pulmonary arteries
            self.global_nodes[self.pul_art_pos[0], 0],
            self.global_nodes[self.pul_art_pos[-1], 1] + 1,
        )
        self.pul_ven_nodes = np.arange(  # Pulmonary veins
            self.global_nodes[self.pul_ven_pos[0], 0],
            self.global_nodes[self.pul_ven_pos[-1], 1] + 1,
        )
        self.hepport_ven_nodes = np.arange(  # Hepatic portal veins
            self.global_nodes[self.hepport_ven_pos[0], 0],
            self.global_nodes[self.hepport_ven_pos[-1], 1] + 1,
        )

        return True

    def Init_Wavespeed(self, k1=20, k2=-22.5, k3=86.5):
        """Initialises wave speed

        Args:
            k1 (float, optional) : Literature values. Defaults to 20.
            k2 (float, optional) : Literature values. Defaults to -22.5
            k3 (float, optional) : Literature values. Defaults to 86.5

        Returns:
            bool : True if successful. False otherwise.
        Todo:
            * @todo Add a more detailed function description. @ts @el

        """

        def _load_k_vales(k):
            """Returns the k values for each element.

            Args:
                k (ndarray) : A list of the k values for each vessel type in the following order:
                    - systemic arteries,
                    - systemic veins,
                    - pulmonary arteries,
                    - pulmonary veins,
                    - coronary arteries,
                    - coronary veins.

            Returns:
                k_return (ndarray) : The k values for each element.

            """

            k_return = np.zeros((self.global_nodes[-1, 1] + 1))

            k_return[self.sys_art_nodes] = k[0]  # Systemic arteries
            k_return[self.sys_ven_nodes] = k[1]  # Systemic veins
            k_return[self.pul_art_nodes] = k[2]  # Pulmonary arteries
            k_return[self.pul_ven_nodes] = k[3]  # Pulmonary veins
            k_return[self.cor_art_nodes] = k[4]  # Coronary arteries
            k_return[self.cor_ven_nodes] = k[5]  # Coronary veins

            return k_return

        # Assigns internal variables
        A0 = self.A0
        rho = self.rho

        # Loads k1, k2 and k3 from vessel types
        if self.use_vessel_properties:
            k1 = _load_k_vales(self.vessel_k1)
            k2 = _load_k_vales(self.vessel_k2)
            k3 = _load_k_vales(self.vessel_k3)

        r0 = np.sqrt(np.divide(A0, np.pi))
        # c0sq = 2/(3*rho) * (k1 * exp(k2*r0) * 1e6 + k3 * 1e4)
        c0sq = 2 / (3 * rho) * (1e6 * k1 * np.exp(k2 * r0) + 1e4 * k3)

        # Z0 = rho * sqrt(c0sq)/A0
        Z0 = rho * np.sqrt(c0sq) / A0

        self.c0sq = c0sq
        self.Z0 = Z0

        logger.info(
            "Init_wavespeed successful. Updated parameters:\n"
            f"c0sq:\t {c0sq.shape}\n"
            f"Z0:\t {Z0.shape}\n"
        )

        return True

    def _link_vessels_to_vasc_bed(self):
        """ Links vessels to vascular beds."""

        # Gets number of vascular beds
        unique_vb = np.unique(self.VB.astype(str))
        unique_vb = np.delete(unique_vb, np.flatnonzero(unique_vb == "0"))

        # Gets a truth array mapping each vessel to each vascular bed
        terminal_vessels = np.zeros((self.VB.size, unique_vb.size))
        for i in range(unique_vb.size):
            terminal_vessels[:, i] = (self.VB == unique_vb[i]) * (i + 1)

        # Removes vessels that aren't terminal
        terminal_vessels = terminal_vessels[np.any(terminal_vessels != 0, axis=1)]

        # Links each vessel to its vascular bed (in numeric form)
        terminal_vessels = np.sum(terminal_vessels, axis=1)

        # Finds the position of each vessel connected to vascular beds
        attached = self.VB != "0"  # Elements attached to a vascular bed.
        exclude_liver = self.VB != "Liver"  # Elements not connected to the liver.
        attached_elem = np.flatnonzero(attached == True)
        liver_elem = np.flatnonzero(exclude_liver == False)
        VB_attached = self.VB[attached]
        VB_no = np.zeros(self.VB.size)
        VB_no[attached] = terminal_vessels

        self.LIVER_pos = np.flatnonzero(unique_vb == "Liver") + 1

        VB_hepport = self.VB[self.hepport_ven_pos]  # Hepatic portal veins
        VB_hepport_no = VB_no[self.hepport_ven_pos]  # Hepatic portal veins
        port_liver_connection = (
            VB_hepport == "Liver"
        )  # Liver connection to portal veins
        port_not_liver_connection = (VB_hepport != "0") & (
            VB_hepport != "Liver"
        )  # Non-liver portal vein connections
        port_liver_connection_no = VB_hepport_no[port_liver_connection]
        port_not_liver_connection_no = VB_hepport_no[port_not_liver_connection]
        hepport_liver_ven_pos = self.hepport_ven_pos[port_liver_connection]
        hepport_not_liver_ven_pos = self.hepport_ven_pos[port_not_liver_connection]

        # Gets the vascular bed connections
        self.VB_art_no = np.delete(  # Arterial connections
            self.VB,
            np.concatenate(
                (
                    self.sys_ven_pos,
                    self.cor_ven_pos,
                    self.pul_ven_pos,
                    self.headneck_ven_pos,
                    self.hepport_ven_pos,
                )
            ),
        )
        self.VB_ven_no = np.delete(  # Venous connections
            self.VB,
            np.concatenate(
                (
                    self.sys_art_pos,
                    self.cor_art_pos,
                    self.pul_art_pos,
                    self.headneck_art_pos,
                    self.hepport_ven_pos,
                )
            ),
        )
        self.VB_hepport_no = np.delete(  # Hepatic portal connections
            self.VB,
            np.concatenate(
                (
                    self.sys_ven_pos,
                    self.cor_ven_pos,
                    self.pul_ven_pos,
                    self.headneck_ven_pos,
                    self.sys_art_pos,
                    self.cor_art_pos,
                    self.pul_art_pos,
                    self.headneck_art_pos,
                )
            ),
        )

        # Assigns outputs
        self.terminal_vessels = terminal_vessels
        self.attached = attached
        self.attached_elem = attached_elem
        self.unique_vb = unique_vb
        self.VB_no = VB_no
        self.hepport_liver_ven_pos = hepport_liver_ven_pos
        self.hepport_not_liver_ven_pos = hepport_not_liver_ven_pos
        self.port_liver_connection = port_liver_connection
        self.port_not_liver_connection = port_not_liver_connection

        return True

    def _vasc_bed_character_impedence(self):
        """Gets the character impedance of the vascular bed.

        Returns:
            return value (bool) : True if successful, False otherwise.

        """

        # Initialisation
        CI_vec = np.zeros((1, 2, self.terminal_vessels.size))
        Z0_vec = np.zeros((1, 1, self.terminal_vessels.size))
        no_cor_art_attached = np.sum(self.attached[self.cor_art_pos])
        self.WKvec = np.zeros((1, 4, self.unique_vb.size - no_cor_art_attached - 1))
        connection = np.zeros((self.terminal_vessels.shape[0], 37))  # TODO: Why 37?
        connections_dict = {}
        z0_vessels = np.zeros((1, 1, self.terminal_vessels.size))

        # Assigns as an array for later concatenation
        max_pres = np.array(np.max(self.Pvec) + 1, ndmin=1)

        # Groups vessels for easy checking
        arteries = np.concatenate(
            (
                self.sys_art_pos,
                self.cor_art_pos,
                self.pul_art_pos,
                self.headneck_art_pos,
            )
        )
        veins = np.concatenate(
            (
                self.sys_ven_pos,
                self.cor_ven_pos,
                self.pul_ven_pos,
                self.headneck_ven_pos,
                self.hepport_ven_pos,
            )
        )

        # Calculates characteristic impedance
        for i in range(self.terminal_vessels.size):

            current_vessels = np.flatnonzero(
                self.VB_no == self.VB_no[self.attached_elem[i]]
            )
            connection[i, : current_vessels.size] = current_vessels

            if self.attached_elem[i] in arteries:  # Is an artery

                # Removes veins
                current_vessels = np.delete(
                    current_vessels,
                    np.isin(current_vessels, veins),
                )

                # Updates dictionary with vessel connections
                connections_dict[i] = current_vessels

                if current_vessels[0] == self.attached_elem[i]:
                    CI_vec[0, :, i] = np.concatenate(
                        (
                            self.Pvec[self.global_nodes[self.attached_elem[i], 1]],
                            max_pres,
                        )
                    )
                    Z0_vec[0, :, i] = self.Z0[
                        self.Pvec[self.global_nodes[self.attached_elem[i], 1]]
                    ]
                    z0_vessels[0, 0, i] = self.attached_elem[i]
                    max_pres += 1

                elif current_vessels[0] < self.attached_elem[i]:
                    p = np.flatnonzero(self.attached_elem == current_vessels[0])
                    CI_vec[0, :, i] = np.concatenate(
                        [
                            self.Pvec[self.global_nodes[self.attached_elem[i], 1]],
                            CI_vec[0, 1, p],
                        ]
                    )
                    Z0_vec[0, :, i] = self.Z0[
                        self.Pvec[self.global_nodes[self.attached_elem[i], 1]]
                    ]
                    z0_vessels[0, 0, i] = self.attached_elem[i]
                else:
                    logger.critical(
                        f"Error: {current_vessels[0]} > {self.attached_elem[i]}"
                    )
                    raise ValueError

            elif (self.attached_elem[i] in veins) and (
                self.attached_elem[i] not in self.hepport_ven_pos
            ):  # Is a vein (but not hepatic portal vein)

                # Removes arteries and hepatic portal veins
                current_vessels = np.delete(
                    current_vessels,
                    (
                        np.isin(current_vessels, arteries)
                        + np.isin(current_vessels, self.hepport_ven_pos)
                    ),
                )
                # Updates dictionary with vessel connections
                connections_dict[i] = current_vessels

                if current_vessels[0] == self.attached_elem[i]:
                    CI_vec[0, :, i] = np.concatenate(
                        (
                            max_pres,
                            self.Pvec[self.global_nodes[self.attached_elem[i], 0]],
                        )
                    )
                    Z0_vec[0, :, i] = self.Z0[
                        self.Pvec[self.global_nodes[self.attached_elem[i], 0]]
                    ]
                    z0_vessels[0, 0, i] = self.attached_elem[i]
                    max_pres += 1

                elif current_vessels[0] < self.attached_elem[i]:
                    p = np.flatnonzero(self.attached_elem == current_vessels[0])
                    CI_vec[0, :, i] = [
                        CI_vec[0, 0, p],
                        self.Pvec[self.global_nodes[self.attached_elem[i], 0]],
                    ]
                    Z0_vec[0, :, i] = self.Z0[
                        self.Pvec[self.global_nodes[self.attached_elem[i], 0]]
                    ]
                    z0_vessels[0, 0, i] = self.attached_elem[i]

                else:
                    logger.critical(
                        f"Error: {current_vessels[0]} > {self.attached_elem[i]}"
                    )
                    raise ValueError

            elif (
                self.attached_elem[i] in self.hepport_ven_pos
            ):  # Is a hepatic portal vein

                # Removes all non hepatic portal veins
                current_vessels = np.delete(
                    current_vessels,
                    np.isin(current_vessels, self.hepport_ven_pos, invert=True),
                )
                # Updates dictionary with vessel connections
                connections_dict[i] = current_vessels

                if (
                    self.attached_elem[i] in self.hepport_liver_ven_pos
                ):  # Attached to liver

                    if current_vessels[0] == self.attached_elem[i]:
                        CI_vec[0, :, i] = np.concatenate(
                            (
                                self.Pvec[self.global_nodes[self.attached_elem[i], 1]],
                                max_pres,
                            )
                        )
                        Z0_vec[0, :, i] = self.Z0[
                            self.Pvec[self.global_nodes[self.attached_elem[i], 1]]
                        ]
                        z0_vessels[0, 0, i] = self.attached_elem[i]
                        max_pres += 1

                    elif current_vessels[0] < self.attached_elem[i]:
                        p = np.flatnonzero(self.attached_elem == current_vessels[0])
                        CI_vec[0, :, i] = [
                            self.Pvec[self.global_nodes[self.attached_elem[i], 1]],
                            CI_vec[0, 1, p],
                        ]
                        Z0_vec[0, :, i] = self.Z0[
                            self.Pvec[self.global_nodes[self.attached_elem[i], 1]]
                        ]
                        z0_vessels[0, 0, i] = self.attached_elem[i]

                    else:
                        logger.critical(
                            f"Error: {current_vessels[0]} > {self.attached_elem[i]}"
                        )
                        raise ValueError

                elif (
                    self.attached_elem[i] in self.hepport_not_liver_ven_pos
                ):  # Not attached to liver

                    if current_vessels[0] == self.attached_elem[i]:
                        CI_vec[0, :, i] = np.concatenate(
                            (
                                max_pres,
                                self.Pvec[self.global_nodes[self.attached_elem[i], 0]],
                            )
                        )
                        Z0_vec[0, :, i] = self.Z0[
                            self.Pvec[self.global_nodes[self.attached_elem[i], 0]]
                        ]
                        z0_vessels[0, 0, i] = self.attached_elem[i]
                        max_pres += 1

                    elif current_vessels[0] < self.attached_elem[i]:
                        p = np.flatnonzero(self.attached_elem == current_vessels[0])
                        CI_vec[0, :, i] = [
                            CI_vec[0, 0, p],
                            self.Pvec[self.global_nodes[self.attached_elem[i], 0]],
                        ]
                        Z0_vec[0, :, i] = self.Z0[
                            self.Pvec[self.global_nodes[self.attached_elem[i], 0]]
                        ]
                        z0_vessels[0, 0, i] = self.attached_elem[i]

                    else:
                        logger.critical(
                            f"Error: {current_vessels[0]} > {self.attached_elem[i]}"
                        )
                        raise ValueError

        # Assigns variables
        self.max_pres = np.array(np.max(CI_vec) + 1, ndmin=1)
        self.CI_vec = CI_vec.astype(int)
        self.Z0_vec = Z0_vec.astype(int)
        self.Z0_vessels = z0_vessels.astype(int)
        self.connection = connection

        return True

    def _microcirculation_windkessel(self):
        """ Gets the micro-circulation Windkessel position. """

        # Assigns variables for method use.
        max_pres = self.max_pres
        self.unique_VB_no = np.unique(self.VB_no)[1:]
        self.bcwk = np.zeros((1, 3, self.WKvec.shape[2]))
        self.evec = np.zeros((1, 2, self.WKvec.shape[2]), dtype=int)

        j = 0
        for VB in self.unique_VB_no:
            if VB in self.LIVER_pos:  # Ignores the liver connection
                pass
            elif VB not in self.LIVER_pos:

                # Vessels connected to the ith Vascular bed
                vbed = np.flatnonzero(self.VB_no == VB)

                vbed_art = vbed[
                    np.isin(vbed, self.sys_art_pos)
                    + np.isin(vbed, self.pul_art_pos)
                    + np.isin(vbed, self.headneck_art_pos)
                ]
                vbed_ven = vbed[
                    np.isin(vbed, self.sys_ven_pos)
                    + np.isin(vbed, self.pul_ven_pos)
                    + np.isin(vbed, self.headneck_ven_pos)
                    + np.isin(vbed, self.hepport_ven_pos)
                ]

                if vbed_art.size and vbed_ven.size:

                    p = np.flatnonzero(self.attached_elem == vbed_art[0])
                    q = np.flatnonzero(self.attached_elem == vbed_ven[0])

                    # Defined but unused: VBname
                    self.WKvec[0, :, j] = np.concatenate(
                        (
                            self.CI_vec[0, 1, p],
                            max_pres,
                            max_pres + 1,
                            self.CI_vec[0, 0, q],
                        )
                    )
                    self.bcwk[0, :2, j] = np.concatenate((max_pres, max_pres + 1))
                    self.evec[0, :, j] = np.concatenate(
                        (self.CI_vec[0, 1, p], self.CI_vec[0, 0, q])
                    )
                    max_pres += 2
                    j += 1

                elif (
                    vbed_ven.size
                ):  # No arteries (veins connected to passive Windkessel)
                    q = np.flatnonzero(self.attached_elem == vbed_ven[0])

                    self.WKvec[0, :, j] = np.concatenate(
                        (
                            self.max_pres,
                            self.max_pres + 1,
                            self.max_pres + 2,
                            self.CI_vec[0, 0, q],
                        )
                    )
                    self.bcwk[0, :, j] = np.concatenate(
                        (max_pres, max_pres + 1, max_pres + 2)
                    )
                    self.evec[0, :, j] = np.concatenate(
                        (max_pres, self.CI_vec[0, 0, q])
                    )
                    max_pres += 3
                    j += 1

                elif (
                    vbed_art.size
                ):  # No veins (arteries connected to passive Windkessel)
                    p = np.flatnonzero(self.attached_elem == vbed_art[0])

                    self.WKvec[0, :, j] = np.concatenate(
                        (
                            self.CI_vec[0, 1, p],
                            max_pres,
                            max_pres + 1,
                            max_pres + 2,
                        )
                    )
                    self.bcwk[0, :, j] = np.concatenate(
                        (max_pres, max_pres + 1, max_pres + 2)
                    )
                    self.evec[0, :, j] = np.concatenate(
                        (self.CI_vec[0, 1, p], max_pres + 2)
                    )

                    max_pres += 3
                    j += 1

            else:
                logger.critical("Vascular bed {VB} unknown!")
                raise ValueError

        # Removes third dimension if it isn't used
        if np.all(self.bcwk[0, 2, :] == 0):
            self.bcwk = self.bcwk[:, :2, :]

        return True

    def _liver_model(self):
        """Gets the position of the liver model

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        self.use_liver_model = True

        max_pres = np.array(np.max(self.WKvec) + 1, ndmin=1)
        vbed = np.flatnonzero(self.VB_no == self.LIVER_pos)

        liver_art_pos = vbed[
            np.isin(vbed, self.sys_art_pos)
            + np.isin(vbed, self.cor_art_pos)
            + np.isin(vbed, self.pul_art_pos)
            + np.isin(vbed, self.headneck_art_pos)
        ]

        liver_hepport_pos = vbed[np.isin(vbed, self.hepport_ven_pos)]

        liver_ven_pos = vbed[
            np.isin(vbed, self.sys_ven_pos)
            + np.isin(vbed, self.cor_ven_pos)
            + np.isin(vbed, self.pul_ven_pos)
            + np.isin(vbed, self.headneck_ven_pos)
        ]

        self.bc_liver = np.arange(max_pres, max_pres + 3).reshape(1, 3, 1)

        if liver_art_pos.size and liver_hepport_pos.size and liver_ven_pos.size:

            p = np.flatnonzero(self.attached_elem == liver_art_pos[0])
            q = np.flatnonzero(self.attached_elem == liver_hepport_pos[0])
            r = np.flatnonzero(self.attached_elem == liver_ven_pos[0])

            liver_pos = np.concatenate(
                (
                    self.CI_vec[0, 1, p],
                    self.CI_vec[0, 1, q],
                    max_pres,
                    max_pres + 1,
                    max_pres + 2,
                    self.CI_vec[0, 0, r],
                )
            )
            self.liver_pos = liver_pos.reshape(1, liver_pos.size, 1)
            self.evec_liver = self.CI_vec[0, 1, q]

        # Only veins (no hepatic portal veins or arteries)
        elif (
            not liver_art_pos.size and not liver_hepport_pos.size and liver_ven_pos.size
        ):

            r = np.flatnonzero(self.attached_elem == liver_ven_pos[0])
            liver_pos = np.concatenate(
                (
                    max_pres,
                    max_pres + 1,
                    max_pres + 2,
                    self.CI_vec[0, 0, r],
                )
            )
            self.liver_pos = liver_pos.reshape(1, liver_pos.size, 1)
            self.evec_liver = max_pres

        # Only arteries (no veins)
        elif (
            liver_art_pos.size and not liver_hepport_pos.size and not liver_ven_pos.size
        ):

            p = np.flatnonzero(self.attached_elem == liver_art_pos[0])

            liver_pos = np.concatenate(
                (
                    self.CI_vec[0, 1, p],
                    max_pres,
                    max_pres + 1,
                    max_pres + 2,
                )
            )
            self.liver_pos = liver_pos.reshape(1, liver_pos.size, 1)
            self.evec_liver = max_pres

        else:
            logger.critical(
                "No vessels connected to the liver! That's not how livers work."
            )
            raise ValueError

        # Assigns variables
        self.liver_hepport_pos = liver_hepport_pos

        return True

    def _order_vasc_bed_names(self):
        """Orders the vascular bed names

         Makes unique abbreviations and unique vascular bed number follow the same order.

        Returns:
         return value (bool) : True if successful, False otherwise.

        """

        m = 0
        p = -1

        self.order = np.zeros(self.vascbed_dat_abbrev.size, dtype=np.intc)

        for abbrev in self.unique_vb:
            vessels_with_VB = np.flatnonzero(self.vascbed_dat_abbrev == abbrev)
            if vessels_with_VB.size:
                p += 1
                self.order[p : p + vessels_with_VB.size] = vessels_with_VB

                if vessels_with_VB.size > 1:
                    self.liver_connections = vessels_with_VB  # Liver connection
                    self.liver_vb_pos = np.arange(p, p + vessels_with_VB.size)
                    p += 1

        self.order = self.order[: p + 1]

        return True

    def _update_micocirculation_R_and_C(self):
        """Updates the micro-circulation to a standardised order.

        Based of the order obtained from _order_vascbed_names()

        Returns:
            return value (bool) : True if successful, False otherwise.
        """

        def _get_vascbed_value(VB_property):

            VB_property_rtn = VB_property[self.order]
            VB_property_rtn = np.delete(
                VB_property_rtn, self.liver_vb_pos
            )  # Removes Liver
            liver_property_rtn = VB_property[self.liver_connections[0]]

            return VB_property_rtn, liver_property_rtn

        ven_C, ven_C_liver = _get_vascbed_value(self.vascbed_dat_ven_C)
        art_C, art_C_liver = _get_vascbed_value(self.vascbed_dat_art_C)
        R, R_liver = _get_vascbed_value(self.vascbed_dat_R)

        # Updates internal variables
        self.Cv = ven_C / mmHg_TO_BARYE
        self.Ca = art_C / mmHg_TO_BARYE
        self.R = R * mmHg_TO_BARYE

        self.liver_lumped = np.array(
            [
                R_liver * mmHg_TO_BARYE,
                art_C_liver / mmHg_TO_BARYE,
                ven_C_liver / mmHg_TO_BARYE,
            ]
        )
        self.liver_lumped = self.liver_lumped[self.liver_lumped != 0]
        self.liver_lumped0 = np.copy(self.liver_lumped)

        return True

    def _get_coronary_vec(self):
        """Gets the coronary vascular bed connection vector

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        cor_art_VB = self.VB_no[
            self.cor_art_pos[self.attached[self.cor_art_pos]]
        ].astype(int)
        m = 0
        self.coronary_vec = np.zeros((1, 2, cor_art_VB.size))

        if cor_art_VB.size:
            for i in cor_art_VB:

                # Vessels connected to the ith vascular bed
                vbed = np.flatnonzero(self.VB_no == self.unique_VB_no[i])
                vbed_art = vbed[np.isin(vbed, self.cor_art_pos)]
                vbed_ven = vbed[np.isin(vbed, self.cor_ven_pos)]

                if vbed_art.size:
                    p = np.flatnonzero(self.attached_elem == vbed_art[0])
                    q = np.flatnonzero(self.attached_elem == vbed_ven[0])
                    self.coronary_vec[0, :, m] = [
                        self.CI_vec[0, 1, p],
                        self.CI_vec[0, 0, q],
                    ]
                    m += 1

        else:
            self.coronary_vec = np.array([])

        # Sets up the coronary Windkessel vector
        not_order = np.arange(np.max(self.order) + 1)
        not_order = np.delete(not_order, self.order)
        coronary_Cv = self.vascbed_dat_ven_C[not_order] / mmHg_TO_BARYE
        coronary_Ca = self.vascbed_dat_art_C[not_order] / mmHg_TO_BARYE
        coronary_R = self.vascbed_dat_R[not_order] * mmHg_TO_BARYE

        self.coronary_wk = np.zeros((coronary_Cv.size, 1, 3))
        self.coronary_wk[:, 0, 0] = coronary_R
        self.coronary_wk[:, 0, 1] = coronary_Ca
        self.coronary_wk[:, 0, 2] = coronary_Cv

        return True

    def _correct_form_WK(self):
        """Puts the Windkessel vector into the correct form

        Each element individually with the order: Ca, Rvb, Cv

        Returns:
                    # Flow
        WKvec_rtn = np.zeros((1, 2, max_step))
        """

        self.ila = np.arange(self.WKvec.shape[2])
        max_step = 3 * self.WKvec.shape[2]
        self.ilb = np.arange(0, max_step, 3)
        self.ilc = np.arange(1, max_step, 3)
        self.ild = np.arange(2, max_step, 3)
        WKvec_rtn = np.zeros((1, 2, max_step), dtype=int)

        WKvec_rtn[:, :, self.ilb] = np.array((self.WKvec[0, 0, :], self.WKvec[0, 1, :]))
        WKvec_rtn[:, :, self.ilc] = np.array((self.WKvec[0, 0, :], self.WKvec[0, 3, :]))
        WKvec_rtn[:, :, self.ild] = np.array((self.WKvec[0, 3, :], self.WKvec[0, 2, :]))

        self.WKvec = WKvec_rtn

        # Vectorises Windkessel vector
        self.Iwk = np.array(
            [
                [self.WKvec[0, 0, :]],
                [self.WKvec[0, 1, :]],
                [self.WKvec[0, 0, :]],
                [self.WKvec[0, 1, :]],
            ],
            ndmin=3,
        )
        self.Jwk = np.array(
            [
                [self.WKvec[0, 0, :]],
                [self.WKvec[0, 0, :]],
                [self.WKvec[0, 1, :]],
                [self.WKvec[0, 1, :]],
            ],
            ndmin=3,
        )
        self.Hwk = np.array(
            [
                [self.WKvec[0, 0, :]],
                [self.WKvec[0, 1, :]],
            ],
            ndmin=3,
        )

        return True

    def _correct_form_liver(self):
        """Puts the liver vector into the correct form

        Each element individually with the order: C_art, R_art, Ca, Rvb, Cv

        Returns:
            return value (bool) : True if successful, False otherwise.
        """

        if self.liver_hepport_pos.size:
            liver_pos_rtn = np.zeros((1, 2, 5))

            liver_pos_rtn[0, :, 0] = [self.liver_pos[0, 0, 0], self.liver_pos[0, 2, 0]]
            liver_pos_rtn[0, :, 1] = [self.liver_pos[0, 0, 0], self.liver_pos[0, 1, 0]]
            liver_pos_rtn[0, :, 2] = [self.liver_pos[0, 1, 0], self.liver_pos[0, 3, 0]]
            liver_pos_rtn[0, :, 3] = [self.liver_pos[0, 1, 0], self.liver_pos[0, 5, 0]]
            liver_pos_rtn[0, :, 4] = [self.liver_pos[0, 5, 0], self.liver_pos[0, 4, 0]]

        else:
            liver_pos_rtn = np.zeros((1, 2, 3))

            liver_pos_rtn[0, :, 0] = [self.liver_pos[0, 0, 0], self.liver_pos[0, 1, 0]]
            liver_pos_rtn[0, :, 1] = [self.liver_pos[0, 0, 0], self.liver_pos[0, 3, 0]]
            liver_pos_rtn[0, :, 2] = [self.liver_pos[0, 3, 0], self.liver_pos[0, 2, 0]]

        self.liver_pos = liver_pos_rtn

        return True

    def _get_characteristic_impedence_R_contribution(self):
        """Gets the resistance contribution for characteristic impedance

        Returns:
            return value (biol) : True if successful, False otherwise.
        """

        # Assigns initial variables
        self.unique_connection = np.unique(self.connection, axis=0)
        self.Rz_art = np.zeros((1, 1, self.unique_connection.shape[0]))
        self.Rz_ven = np.zeros((1, 1, self.unique_connection.shape[0]))
        self.Rz_hepport = np.zeros((1, 1, self.unique_connection.shape[0]))
        self.vascular = np.empty(
            (1, 1, self.unique_connection.shape[0]), dtype=self.VB.dtype
        )

        # Loops over unique connections calculating resistance contribution
        # for characteristic impedance
        for i in range(self.unique_connection.shape[0]):

            m = self.unique_connection[i, self.unique_connection[i, :] > 0].astype(int)

            Rz_a = 0  # Arteries
            Rz_v = 0  # Veins
            Rz_hp = 0  # Hepatic Portal Veins

            for j in range(m.size):

                indexes = np.flatnonzero(m[j] == self.Z0_vessels)

                # Connected to systemic arteries or head/neck arteries.
                if np.isin(m[j], self.sys_art_pos) or np.isin(
                    m[j], self.headneck_art_pos
                ):
                    Rz_a += 1 / self.Z0_vec[:, :, indexes]

                    if m[j] == 37:  # TODO: Is this really right? 34?!
                        Rz_a += 34 / self.Z0_vec[:, :, indexes]
                    elif m[j] == 12 or m[j] == 31:
                        Rz_a += 3 / self.Z0_vec[:, :, indexes]

                # Connected to any vein (except hepatic portal)
                elif (
                    np.isin(m[j], self.sys_ven_pos)
                    or np.isin(m[j], self.headneck_ven_pos)
                    or np.isin(m[j], self.cor_ven_pos)
                    or np.isin(m[j], self.pul_ven_pos)
                ):
                    Rz_v += 1 / self.Z0_vec[:, :, indexes]

                # Connected to any other artery
                elif np.isin(m[j], self.cor_art_pos) or np.isin(m[j], self.pul_art_pos):
                    Rz_a += 1 / self.Z0_vec[:, :, indexes]

                # Connected to hepatic portal vein
                elif np.isin(m[j], self.hepport_ven_pos):
                    Rz_hp += 1 / self.Z0_vec[:, :, indexes]

                else:
                    logger.critical(f"Vessel {m[j]} not connected to any other vessel")
                    raise ValueError

            self.Rz_art[0, 0, i] = np.divide(1, Rz_a)  # Arteries
            self.Rz_ven[0, 0, i] = np.divide(1, Rz_v)  # Veins (not hepatic portal)
            self.Rz_hepport[0, 0, i] = np.divide(1, Rz_hp)  # Hepatic portal veins
            self.vascular[0, 0, i] = self.VB[m[0]]

        return True

    def _get_hepport_resistance(self):
        """Gets the resistance of the hepatic portal system

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        # Gets initial indexes
        idx = 0
        idx_liv = np.flatnonzero(self.vascular == "Liver")
        idx_spl = np.flatnonzero(self.vascular == "Spleen")
        idx_sto = np.flatnonzero(self.vascular == "Stomach")
        idx_int = np.flatnonzero(self.vascular == "Intestines")

        # Assigns initial variables
        RT = np.zeros((1, 1, self.unique_connection.shape[0]))
        vb_list = [
            "Liver",
            "Lvmyo1",
            "Lvmyo2",
            "Lvmyo3",
            "Lvmyo4",
            "Rvmyo1",
            "Rvmyo2",
            "Septalvmyo1",
            "Septalvmyo2",
        ]
        max_j = self.unique_connection.shape[0] - np.sum(
            np.isin(self.vascular, vb_list)
        )
        R1 = np.zeros((max_j))

        # Adds capillary resistance contribution
        j = 0
        for i in range(self.unique_connection.shape[0]):

            m = self.unique_connection[i, self.unique_connection[i, :] > 0]

            if self.vascular[0, 0, i] == "Liver":
                pass

            elif (
                self.vascular[0, 0, i] == "Spleen"
                or self.vascular[0, 0, i] == "Stomach"
                or self.vascular[0, 0, i] == "Intestines"
            ):
                RT[0, 0, i] = (
                    self.R[j]
                    - self.Rz_art[0, 0, i]
                    - self.Rz_ven[0, 0, i]
                    - self.Rz_hepport[0, 0, i]
                )
                R1[j] = RT[0, 0, i]
                j += 1

            elif (
                self.vascular[0, 0, i] == "Lvmyo1"
                or self.vascular[0, 0, i] == "Lvmyo2"
                or self.vascular[0, 0, i] == "Lvmyo3"
                or self.vascular[0, 0, i] == "Lvmyo4"
                or self.vascular[0, 0, i] == "Rvmyo1"
                or self.vascular[0, 0, i] == "Rvmyo2"
                or self.vascular[0, 0, i] == "Septalmyo1"
                or self.vascular[0, 0, i] == "Septalmyo2"
            ):
                pass

            else:
                RT[0, 0, i] = self.R[j] - self.Rz_art[0, 0, i] - self.Rz_ven[0, 0, i]
                R1[j] = RT[0, 0, i]
                j += 1

        self.R = R1[:j]

        # Unused variables: mliv, mpsl, msto, mint, Ra, Rb, RLiver, RT

        return True

    def get_microcirculation(
        self,
        VB_filename="data/closed_loop/mesh.xlsx",
        VB_sheet=2,
    ):
        """Gets the micro-circulation vectors.

        Args:
            VB_filename (str, optional) : The path to the vascular bed data file.
                Defaults to "data/closed_loop/mesh.xlsx".
            VB_sheet (int, optional) : The sheet number for the vascular bed data within
                the excel file. If VB_filename is csv file, VB_sheet will be ignored.
                Defaults to 2.

        Returns:

            return value (bool) : True if successful, False otherwise.
        """

        self.use_characteristic_impedence = True

        self._link_vessels_to_vasc_bed()
        self._vasc_bed_character_impedence()
        self._microcirculation_windkessel()
        self._liver_model()
        self.load_vasc_bed_data(filename=VB_filename, sheet=VB_sheet)
        self._order_vasc_bed_names()
        self._update_micocirculation_R_and_C()
        self._get_coronary_vec()
        self._correct_form_WK()
        self._correct_form_liver()
        self._get_characteristic_impedence_R_contribution()
        self._get_hepport_resistance()

        return True

    def _init_coronary_pos(self):
        """Initialises values for the coronary position vector

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        # Initialises variables
        k = self.coronary_vec.shape[2]
        no_cor_elem = k * 17
        self.cor_vec = np.zeros((1, 2, no_cor_elem))
        P_cor_vec = np.zeros((16, 1, k))
        self.Q_cor_vec = np.zeros((no_cor_elem * 2, 1))
        self.Vc = np.zeros((2, 1, k))
        j = np.max(self.liver_pos) + 1

        self.bc_cor = np.zeros((8, 1, k))
        self.cor5_6 = np.zeros((2, 1, k))
        self.cor1_2 = np.zeros((2, 1, k))
        self.cor1_6 = np.zeros((2, 1, k))

        no_q = np.arange(0, no_cor_elem * 2, 2)
        self.cor_vec_Q = np.zeros((1, 2, no_q.size))
        self.cor_vec_Q[0, 0, :] = no_q
        self.cor_vec_Q[0, 1, :] = no_q + 1

        NP = np.arange(16)
        node1 = np.array([0, 0, 2, 2, 4, 4, 0, 7, 7, 9, 9, 0, 11, 11, 13, 13, 6])
        node2 = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 6, 11, 12, 13, 14, 6, 15])

        # Gets the coronary boundary condition positions
        for i in range(k):

            P_cor_vec[NP[0], 0, i] = self.coronary_vec[0, 0, i]
            P_cor_vec[NP[1] : NP[6], 0, i] = np.arange(j, j + 5)
            P_cor_vec[NP[7] :, 0, i] = np.arange(j + 5, j + 14)
            P_cor_vec[NP[6], 0, i] = self.coronary_vec[0, 1, i]

            self.bc_cor[:, 0, i] = [
                P_cor_vec[1, 0, i],
                P_cor_vec[3, 0, i],
                P_cor_vec[5, 0, i],
                P_cor_vec[8, 0, i],
                P_cor_vec[10, 0, i],
                P_cor_vec[12, 0, i],
                P_cor_vec[14, 0, i],
                P_cor_vec[15, 0, i],
            ]

            self.cor5_6[:, 0, i] = [P_cor_vec[3, 0, i], P_cor_vec[5, 0, i]]
            self.cor1_2[:, 0, i] = [P_cor_vec[8, 0, i], P_cor_vec[11, 0, i]]
            self.cor1_6[:, 0, i] = [P_cor_vec[12, 0, i], P_cor_vec[14, 0, i]]

            j += 14

        # Gets the coronary vector positions
        elem = np.arange(17)
        for i in range(k):
            self.cor_vec[0, 0, elem] = P_cor_vec[node1, 0, i]
            self.cor_vec[0, 1, elem] = P_cor_vec[node2, 0, i]
            elem += 17

        # Reference volumes
        self.Vc1 = np.ones((3, 1, 3)) * 2.5 / 3
        self.Vc2 = np.ones((3, 1, 3)) * 8 / 3

        return True

    def _get_coronary_resistance(self):
        """Gets the coronary resistance

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        # Initial parameters
        Rc = np.zeros((9, 1, 8))

        # Resistance positions
        rmpos = np.array([1, 4, 7])
        r1pos = np.array([0, 3, 6])
        r2pos = np.array([2, 5, 8])

        # Resistance in LVmyo
        RLVmyo1 = 1 / 0.2085 * self.coronary_wk[:3, 0, 0]
        RLVmyo2 = 1 / 0.3529 * self.coronary_wk[:3, 0, 0]
        RLVmyo3 = 1 / 0.1781 * self.coronary_wk[:3, 0, 0]
        RLVmyo4 = 1 / 0.2605 * self.coronary_wk[:3, 0, 0]

        RLVmyo1m = RLVmyo1 / 2.7
        RLVmyo2m = RLVmyo2 / 2.7
        RLVmyo3m = RLVmyo3 / 2.7
        RLVmyo4m = RLVmyo4 / 2.7

        Rc[rmpos, 0, 0] = RLVmyo1m
        Rc[r1pos, 0, 0] = RLVmyo1m * 1.2
        Rc[r2pos, 0, 0] = RLVmyo1m * 0.5

        Rc[rmpos, 0, 1] = RLVmyo2m
        Rc[r1pos, 0, 1] = RLVmyo2m * 1.2
        Rc[r2pos, 0, 1] = RLVmyo2m * 0.5

        Rc[rmpos, 0, 2] = RLVmyo3m
        Rc[r1pos, 0, 2] = RLVmyo3m * 1.2
        Rc[r2pos, 0, 2] = RLVmyo3m * 0.5

        Rc[rmpos, 0, 4] = RLVmyo4m
        Rc[r1pos, 0, 4] = RLVmyo4m * 1.2
        Rc[r2pos, 0, 4] = RLVmyo4m * 0.5

        # Resistance in RVmyo
        RRVmyo1 = 1 / 0.2928 * self.coronary_wk[3:6, 0, 0]
        RRVmyo2 = 1 / 0.7072 * self.coronary_wk[3:6, 0, 0]

        RRVmyo1m = RRVmyo1 / 2.7
        RRVmyo2m = RRVmyo2 / 2.7

        Rc[rmpos, 0, 5] = RRVmyo1m
        Rc[r1pos, 0, 5] = RRVmyo1m * 1.2
        Rc[r2pos, 0, 5] = RRVmyo1m * 0.5

        Rc[rmpos, 0, 6] = RRVmyo2m
        Rc[r1pos, 0, 6] = RRVmyo2m * 1.2
        Rc[r2pos, 0, 6] = RRVmyo2m * 0.5

        # Resistance in Septmyo
        RSeptmyo1 = 1 / 0.6307 * self.coronary_wk[6:9, 0, 0]
        RSeptmyo2 = 1 / 0.3693 * self.coronary_wk[6:9, 0, 0]

        RSeptmyo1m = RSeptmyo1 / 2.7
        RSeptmyo2m = RSeptmyo2 / 2.7

        Rc[rmpos, 0, 3] = RSeptmyo1m
        Rc[r1pos, 0, 3] = RSeptmyo1m * 1.2
        Rc[r2pos, 0, 3] = RSeptmyo1m * 0.5

        Rc[rmpos, 0, 7] = RSeptmyo2m
        Rc[r1pos, 0, 7] = RSeptmyo2m * 1.2
        Rc[r2pos, 0, 7] = RSeptmyo2m * 0.5

        # Assigns output variables
        self.Rc0 = Rc
        self.RLVmyo1 = RLVmyo1
        self.RLVmyo2 = RLVmyo2
        self.RLVmyo3 = RLVmyo3
        self.RLVmyo4 = RLVmyo4
        self.RRVmyo1 = RRVmyo1
        self.RRVmyo2 = RRVmyo2
        self.RSeptmyo1 = RSeptmyo1
        self.RSeptmyo2 = RSeptmyo2

        return True

    def _get_coronary_compliance(self):
        """Gets the coronary compliance values

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        # Initial parameters
        Cc = np.zeros((8, 1, 8))
        RLVmyo_sum = self.RLVmyo1 + self.RLVmyo2 + self.RLVmyo3 + self.RLVmyo4
        RRVmyo_sum = self.RRVmyo1 + self.RRVmyo2
        RSeptmyo_sum = self.RSeptmyo1 + self.RSeptmyo2

        # Compliance positions
        capos = np.array([0])
        cvpos = np.array([7])
        c1pos = np.array([1, 3, 5])
        c2pos = np.array([2, 4, 6])

        # Compliance in LVmyo
        CaLVmyo1 = self.RLVmyo1 / RLVmyo_sum * self.coronary_wk[:3, 0, 1]
        CvLVmyo1 = self.RLVmyo1 / RLVmyo_sum * self.coronary_wk[:3, 0, 2]
        CaLVmyo2 = self.RLVmyo2 / RLVmyo_sum * self.coronary_wk[:3, 0, 1]
        CvLVmyo2 = self.RLVmyo2 / RLVmyo_sum * self.coronary_wk[:3, 0, 2]
        CaLVmyo3 = self.RLVmyo3 / RLVmyo_sum * self.coronary_wk[:3, 0, 1]
        CvLVmyo3 = self.RLVmyo3 / RLVmyo_sum * self.coronary_wk[:3, 0, 2]
        CaLVmyo4 = self.RLVmyo4 / RLVmyo_sum * self.coronary_wk[:3, 0, 1]
        CvLVmyo4 = self.RLVmyo4 / RLVmyo_sum * self.coronary_wk[:3, 0, 2]

        VacL1 = self.RLVmyo1 / RLVmyo_sum * self.Vc1[:, 0, 0]
        VvcL1 = self.RLVmyo1 / RLVmyo_sum * self.Vc2[:, 0, 0]
        VacL2 = self.RLVmyo2 / RLVmyo_sum * self.Vc1[:, 0, 0]
        VvcL2 = self.RLVmyo2 / RLVmyo_sum * self.Vc2[:, 0, 0]
        VacL3 = self.RLVmyo3 / RLVmyo_sum * self.Vc1[:, 0, 0]
        VvcL3 = self.RLVmyo3 / RLVmyo_sum * self.Vc2[:, 0, 0]
        VacL4 = self.RLVmyo4 / RLVmyo_sum * self.Vc1[:, 0, 0]
        VvcL4 = self.RLVmyo4 / RLVmyo_sum * self.Vc2[:, 0, 0]

        Cc[c1pos, 0, 0] = CaLVmyo1
        Cc[capos, 0, 0] = 0.1 * np.sum(Cc[c1pos, 0, 0])
        Cc[c2pos, 0, 0] = CvLVmyo1
        Cc[cvpos, 0, 0] = 0.1 * np.sum(Cc[c2pos, 0, 0])

        Cc[c1pos, 0, 1] = CaLVmyo2
        Cc[capos, 0, 1] = 0.1 * np.sum(Cc[c1pos, 0, 1])
        Cc[c2pos, 0, 1] = CvLVmyo2
        Cc[cvpos, 0, 1] = 0.1 * np.sum(Cc[c2pos, 0, 1])

        Cc[c1pos, 0, 2] = CaLVmyo3
        Cc[capos, 0, 2] = 0.1 * np.sum(Cc[c1pos, 0, 2])
        Cc[c2pos, 0, 2] = CvLVmyo3
        Cc[cvpos, 0, 2] = 0.1 * np.sum(Cc[c2pos, 0, 2])

        Cc[c1pos, 0, 4] = CaLVmyo4
        Cc[capos, 0, 4] = 0.1 * np.sum(Cc[c1pos, 0, 4])
        Cc[c2pos, 0, 4] = CvLVmyo4
        Cc[cvpos, 0, 4] = 0.1 * np.sum(Cc[c2pos, 0, 4])

        # Compliance in RVmyo
        CaRVmyo1 = self.RRVmyo1 / RRVmyo_sum * self.coronary_wk[3:6, 0, 1]
        CvRVmyo1 = self.RRVmyo1 / RRVmyo_sum * self.coronary_wk[3:6, 0, 2]
        CaRVmyo2 = self.RRVmyo2 / RRVmyo_sum * self.coronary_wk[3:6, 0, 1]
        CvRVmyo2 = self.RRVmyo2 / RRVmyo_sum * self.coronary_wk[3:6, 0, 2]

        VacR1 = self.RRVmyo1 / RRVmyo_sum * self.Vc1[:, 0, 1]
        VvcR1 = self.RRVmyo1 / RRVmyo_sum * self.Vc2[:, 0, 1]
        VacR2 = self.RRVmyo2 / RRVmyo_sum * self.Vc1[:, 0, 1]
        VvcR2 = self.RRVmyo2 / RRVmyo_sum * self.Vc2[:, 0, 1]

        Cc[c1pos, 0, 5] = CaRVmyo1
        Cc[capos, 0, 5] = 0.1 * np.sum(Cc[c1pos, 0, 0])
        Cc[c2pos, 0, 5] = CvRVmyo1
        Cc[cvpos, 0, 5] = 0.1 * np.sum(Cc[c2pos, 0, 0])

        Cc[c1pos, 0, 6] = CaRVmyo2
        Cc[capos, 0, 6] = 0.1 * np.sum(Cc[c1pos, 0, 1])
        Cc[c2pos, 0, 6] = CvRVmyo2
        Cc[cvpos, 0, 6] = 0.1 * np.sum(Cc[c2pos, 0, 1])

        # Compliance in Septmyo
        CaSeptmyo1 = self.RSeptmyo1 / RSeptmyo_sum * self.coronary_wk[6:9, 0, 1]
        CvSeptmyo1 = self.RSeptmyo1 / RSeptmyo_sum * self.coronary_wk[6:9, 0, 2]
        CaSeptmyo2 = self.RSeptmyo2 / RSeptmyo_sum * self.coronary_wk[6:9, 0, 1]
        CvSeptmyo2 = self.RSeptmyo2 / RSeptmyo_sum * self.coronary_wk[6:9, 0, 2]

        VacS1 = self.RSeptmyo1 / RSeptmyo_sum * self.Vc1[:, 0, 2]
        VvcS1 = self.RSeptmyo1 / RSeptmyo_sum * self.Vc2[:, 0, 2]
        VacS2 = self.RSeptmyo2 / RSeptmyo_sum * self.Vc1[:, 0, 2]
        VvcS2 = self.RSeptmyo2 / RSeptmyo_sum * self.Vc2[:, 0, 2]

        Cc[c1pos, 0, 3] = CaSeptmyo1
        Cc[capos, 0, 3] = 0.1 * np.sum(Cc[c1pos, 0, 0])
        Cc[c2pos, 0, 3] = CvSeptmyo1
        Cc[cvpos, 0, 3] = 0.1 * np.sum(Cc[c2pos, 0, 0])

        Cc[c1pos, 0, 7] = CaSeptmyo2
        Cc[capos, 0, 7] = 0.1 * np.sum(Cc[c1pos, 0, 1])
        Cc[c2pos, 0, 7] = CvSeptmyo2
        Cc[cvpos, 0, 7] = 0.1 * np.sum(Cc[c2pos, 0, 1])

        # Reference volumes
        Vc = np.zeros((2, 3, self.coronary_vec.shape[2]))
        Vc[:, :, 0] = np.array([VacL1, VvcL1])
        Vc[:, :, 1] = np.array([VacL2, VvcL2])
        Vc[:, :, 2] = np.array([VacL3, VvcL3])
        Vc[:, :, 3] = np.array([VacS1, VvcS1])
        Vc[:, :, 4] = np.array([VacL4, VvcL4])
        Vc[:, :, 5] = np.array([VacR1, VvcR1])
        Vc[:, :, 6] = np.array([VacR2, VvcR2])
        Vc[:, :, 7] = np.array([VacS2, VvcS2])

        # Assigns values
        self.Vc0 = Vc
        self.Cc = Cc

    def get_coronary_values(self):
        """Gets the coronary position vector

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        self.use_coronary_model = True

        self._init_coronary_pos()
        self._get_coronary_resistance()
        self._get_coronary_compliance()

    def Windkessel_5elem(self):
        """Wraps around the external 5 element Windkessel Model flow distribution

        Returns:

            bool : True if successful. False otherwise.

        """

        (
            self.ratio,
            self.Terminal,
            self.VB,
            R1,
            R2,
            R3,
            C1,
            C2,
        ) = Parameter_Estimations.flow_distribution(
            self.Parents,
            self.Daughters,
            self.global_nodes,
            self.A0,
            self.Vessel_Indexes,
            self.Daughter1,
            self.Daughter2,
            self.Daughter3,
            self.no_junct,
            self.inflow,
            self.rho,
            E=self.youngs_mod,
            wall_const_a=self.wall_const_a,
            wall_const_b=self.wall_const_b,
            wall_const_c=self.wall_const_c,
            wall_const_d=self.wall_const_d,
        )

        # Updated internal resistance values if not set to load Windkessel values from file.
        # Otherwise just leaves them as they are.
        if self.load_wk == False:
            self.R1 = R1
            self.R2 = R2
            self.R3 = R3
            self.C1 = C1
            self.C2 = C2

        return True

    def Windkessel_Position(self):
        """Returns the position for the Windkessel models.

        Returns:

            WKvec (array float) : The Windkessel node positions.
            R1 (array float) : Artery resistance.
            R2 (array float) : Capillary resistance.
            R3 (array float) : Vein resistance.
            C1 (array float) : Artery compliance.
            C2 (array float) : Vein compliance.
            boundary_condition_cor1 (array int) : A vectorisation parameter
            boundary_condition_cor2 (array int) : A vectorisation parameter
            boundary_condition_cor3 (array int) : A vectorisation parameter
            Iwk (array int) : A vectorisation parameter
            Jwk (array int) : A vectorisation parameter
            Hwk (array int) : A vectorisation parameter
            ila (list) : A vectorisation parameter
            ilb (list) : A vectorisation parameter
            ilc (list) : A vectorisation parameter
            ild (list) : A vectorisation parameter
            ile (list) : A vectorisation parameter
            ilf (list) : A vectorisation parameter
            ilg (list) : A vectorisation parameter
            IP (array int) : A vectorisation parameter

        """

        # Assigns internal variables
        Vessel = self.Vessel_Indexes
        global_nodes = self.global_nodes
        global_elems = self.global_elems
        VB = self.VB
        Pvec = self.Pvec
        Terminal = self.Terminal
        wk_elem = self.wk_model

        logger.debug(
            "Windkessel_Position called with arguments:\n"
            f"Vessel:\t{Vessel}\n"
            f"global_nodes:\t{global_nodes}\n"
            f"global_elems:\t{global_elems}\n"
            f"VB:\t{VB}\n"
            f"Pvec:\t{type(Pvec), Pvec.shape}\n"
            f"Terminal:\t{Terminal}\n"
        )

        # Gets the indexes of the vessels that are attached and not attached to a Windkessel model
        VB_attached = Terminal == 1
        VB_notattached = Terminal == 0
        size_att = np.count_nonzero(VB_attached)

        # Gets the indexes of the vessels attached to Windkessel models
        res = np.argwhere(VB_attached == True).squeeze()

        # Gets the position of the Windkessel models
        ap = int(max(Pvec) + 1)
        mp = 0
        boundary_condition_cor1 = np.zeros((1, 1, size_att), int)
        boundary_condition_cor2 = np.zeros((1, 1, size_att), int)
        boundary_condition_cor3 = np.zeros((1, 1, size_att), int)
        IP = np.zeros((size_att, 2), int)

        WKvec = np.zeros((1, 2, size_att * wk_elem), int)
        WKvec_indexes = np.arange(wk_elem)
        if wk_elem == 5:
            WK_global_indexes = np.array(
                [
                    [0, ap],  # R1
                    [ap, ap + 2],  # R2
                    [ap + 2, ap + 4],  # R3
                    [ap, ap + 1],  # C1
                    [ap + 2, ap + 3],  # C2
                ]
            )
            boundary_cond_array = np.array([ap + 1, ap + 3, ap + 4])
        elif wk_elem == 3:
            WK_global_indexes = np.array(
                [
                    [0, ap],  # R1
                    [ap, ap + 2],  # R2
                    [ap, ap + 1],  # C1
                ]
            )
            boundary_cond_array = np.array([ap + 1, ap + 2, ap + 2])

        else:
            logger.critical(
                f"A {wk_elem} element Windkessel model has not been implemented yet."
            )
            raise NotImplementedError

        for i in range(0, (size_att)):
            WK_global_indexes[0, 0] = global_nodes[res[i], 1] - 1
            WKvec[0, :, WKvec_indexes] = WK_global_indexes
            boundary_condition_cor1[0, :, i] = boundary_cond_array[0]
            boundary_condition_cor2[0, :, i] = boundary_cond_array[1]
            boundary_condition_cor3[0, :, i] = boundary_cond_array[2]
            IP[i, 0] = ap
            IP[i, 1] = ap + 2
            ap = ap + wk_elem
            WKvec_indexes += wk_elem
            WK_global_indexes += wk_elem
            boundary_cond_array += wk_elem

        # Gets indexes for Windkessel parameters
        ila = np.arange(0, WKvec.shape[2], 1)
        ilb = np.arange(0, WKvec.shape[2], wk_elem)
        ilc = np.arange(1, WKvec.shape[2], wk_elem)
        ild = np.arange(2, WKvec.shape[2], wk_elem)
        ile = np.arange(3, WKvec.shape[2], wk_elem)
        ilf = np.arange(4, WKvec.shape[2], wk_elem)
        ilg = np.arange(0, size_att, 1)

        Iwk = np.zeros((4, 1, WKvec.shape[2]), int)
        Jwk = np.zeros((4, 1, WKvec.shape[2]), int)
        Hwk = np.zeros((2, 1, WKvec.shape[2]), int)
        Iwk[:, :, ila] = [
            [WKvec[0, 0, ila]],
            [WKvec[0, 1, ila]],
            [WKvec[0, 0, ila]],
            [WKvec[0, 1, ila]],
        ]
        Jwk[:, :, ila] = [
            [WKvec[0, 0, ila]],
            [WKvec[0, 0, ila]],
            [WKvec[0, 1, ila]],
            [WKvec[0, 1, ila]],
        ]
        Hwk[:, :, ila] = [[WKvec[0, 0, ila]], [WKvec[0, 1, ila]]]

        # Updates internal variables
        self.WKvec = WKvec
        self.boundary_condition_cor1 = boundary_condition_cor1
        self.boundary_condition_cor2 = boundary_condition_cor2
        self.boundary_condition_cor3 = boundary_condition_cor3
        self.Iwk = Iwk
        self.Jwk = Jwk
        self.Hwk = Hwk
        self.ila = ila
        self.ilb = ilb
        self.ilc = ilc
        self.ild = ild
        self.ile = ile
        self.ilf = ilf
        self.ilg = ilg
        self.IP = IP

        logger.info(
            "Windkessel Position successfully called. Returning...\n"
            f"WKvec:\t{WKvec.shape}\n"
            f"boundary_condition_cor1:\t{boundary_condition_cor1.shape}\n"
            f"boundary_condition_cor2:\t{boundary_condition_cor2.shape}\n"
            f"boundary_condition_cor3:\t{boundary_condition_cor3.shape}\n"
            f"Iwk:\t{len(Iwk)}\n"
            f"Jwk:\t{len(Jwk)}\n"
            f"Hwk:\t{len(Hwk)}\n"
            f"ila:\t{len(ila)}\n"
            f"ilb:\t{len(ilb)}\n"
            f"ilc:\t{len(ilc)}\n"
            f"ild:\t{len(ild)}\n"
            f"ile:\t{len(ile)}\n"
            f"ilf:\t{len(ilf)}\n"
            f"ilg:\t{len(ilg)}\n"
            f"IP:\t{IP.shape}\n"
        )
        return True

    def allelem(self):
        """Converts variables into the correct format for vectorisation.

        Returns:

            A (array float) : The area of each element.
            Le (array float) : An array of each vessel's (element-wise) length.
            inode1 (array int) : A list from zero to the total number of elements omitting the values at vessel junction elements.
            Avec1 (array int) : A list from zero to the total number of elements, missing values at vessel junctions.
            Qvec1 (array int) : An array containing a list up to twice the number of elements. Odd numbers in one row and even in another.
            upwind (array int) : An array containing a list from -1 to the number of elements in one row and incremented by 1 in another row.
            downwind (array int) : An array containing a list from 0 to the number of elements in one row and incremented by 1 in another row.
        """

        # Assigns internal variables
        A0 = self.A0
        no_ttl_elem = self.no_ttl_elem
        L = self.La
        inode = self.inode
        Qvec = self.Qvec
        Pvec = self.Pvec
        upw = self.upw
        dnw = self.dnw

        logger.debug(
            "allelem called with variable values (shapes) :\n"
            f"A0:\t\t{A0.shape}\n"
            f"no_ttl_elem:\t{no_ttl_elem}\n"
            f"L:\t\t{L.shape}\n"
            f"inode:\t\t{inode.shape}\n"
            f"Qvec:\t\t{Qvec.shape}\n"
            f"Pvec:\t\t{Pvec.shape}\n"
            f"upw:\t\t{upw.shape}\n"
            f"dnw:\t\t{dnw.shape}\n"
        )

        no_ttl_elem = int(no_ttl_elem)

        # Vectorises variables into 3D.
        # @todo implement this in a more numpy way.
        Le = np.zeros((1, 1, no_ttl_elem), float)
        inode1 = np.zeros((1, 1, no_ttl_elem), int)
        upwind = np.zeros((1, 2, no_ttl_elem), int)
        downwind = np.zeros((1, 2, no_ttl_elem), int)
        Qvec1 = np.zeros((1, 2, no_ttl_elem), int)
        Avec1 = np.zeros((1, 2, no_ttl_elem), int)
        k = np.array([0, 1])
        for i in range(0, no_ttl_elem):
            Le[0, 0, i] = L[i]
            inode1[0, 0, i] = inode[i] - 1
            upwind[0, :, i] = [upw[inode[i]] - 1, upw[inode[i]]]
            downwind[0, :, i] = [dnw[inode[i]] - 1, dnw[inode[i]]]
            Qvec1[0, :, i] = k
            k += 2

        P1 = Pvec[inode1]
        P2 = Pvec[inode1] + 1
        Avec1[0, 0, :] = P1[0, 0, :, 0]
        Avec1[0, 1, :] = P2[0, 0, :, 0]

        A = A0[Avec1]

        # Vectorises closed loop elements
        if self.load_vessel_types:
            self.orientation = self.orientation.reshape((1, 1, self.orientation.size))
            self.c0sq = self.c0sq[Avec1]
            self.dbdx = (self.c0sq[0, 1, :] - self.c0sq[0, 0, :]) / Le[0, 0, :]
            self.da0dx = (A[0, 1, :] - A[0, 0, :]) / Le[0, 0, :]

        self.A0 = A
        self.elem_lengths = Le
        self.inode1 = inode1
        self.nvec = Avec1
        self.nvecq = Qvec1
        self.upw = upwind
        self.dnw = downwind

    # Vectorises the variables for the solver
    def vectorise_wk(self):
        """Vectorises Windkessel variables for the solver

        Returns:

            bool : True if successful. False otherwise.

        """

        # Assigns internal variables
        A0 = self.A0
        no_ttl_elem = self.no_ttl_elem
        nvec = self.nvec
        k = self.k
        E = self.youngs_mod
        a = self.wall_const_a
        b = self.wall_const_b
        c = self.wall_const_c
        d = self.wall_const_d
        ila = self.ila
        ilb = self.ilb
        ilc = self.ilc
        ild = self.ild

        # Calculates beta and R0
        R0 = np.sqrt(A0 / np.pi)
        beta = Parameter_Estimations.calc_beta(
            R0,
            E=E,
            a=a,
            b=b,
            c=c,
            d=d,
        )

        # 1D Blood Flow
        i = np.arange(no_ttl_elem)
        I = np.zeros((4, 1, no_ttl_elem), int)
        J = np.zeros((4, 1, no_ttl_elem), int)
        H = np.zeros((2, 1, no_ttl_elem), int)
        I[:, :, :] = [
            [nvec[0, 0, :]],
            [nvec[0, 1, :]],
            [nvec[0, 0, :]],
            [nvec[0, 1, :]],
        ]
        J[:, :, :] = [
            [nvec[0, 0, :]],
            [nvec[0, 0, :]],
            [nvec[0, 1, :]],
            [nvec[0, 1, :]],
        ]
        H[:, :, :] = [[nvec[0, 0, :]], [nvec[0, 1, :]]]

        if self.use_coronary_model:
            self.Ic = [
                [self.cor_vec[0, 0, :]],
                [self.cor_vec[0, 1, :]],
                [self.cor_vec[0, 0, :]],
                [self.cor_vec[0, 1, :]],
            ]
            self.Jc = [
                [self.cor_vec[0, 0, :]],
                [self.cor_vec[0, 0, :]],
                [self.cor_vec[0, 1, :]],
                [self.cor_vec[0, 1, :]],
            ]
            self.Hc = [
                [self.cor_vec[0, 0, :]],
                [self.cor_vec[0, 1, :]],
            ]

        if self.use_characteristic_impedence:

            self.Iz = np.array(
                [
                    [self.CI_vec[0, 0, :]],
                    [self.CI_vec[0, 1, :]],
                    [self.CI_vec[0, 0, :]],
                    [self.CI_vec[0, 1, :]],
                ],
                ndmin=3,
            )
            self.Jz = np.array(
                [
                    [self.CI_vec[0, 0, :]],
                    [self.CI_vec[0, 0, :]],
                    [self.CI_vec[0, 1, :]],
                    [self.CI_vec[0, 1, :]],
                ],
                ndmin=3,
            )
            self.Kz = np.array(
                [
                    [np.divide(1, self.Z0)],
                    [np.divide(-1, self.Z0)],
                    [np.divide(-1, self.Z0)],
                    [np.divide(1, self.Z0)],
                ],
                ndmin=3,
            )

        if self.use_liver_model:

            self.IL = np.array(
                [
                    [self.liver_pos[0, 0, :]],
                    [self.liver_pos[0, 1, :]],
                    [self.liver_pos[0, 0, :]],
                    [self.liver_pos[0, 1, :]],
                ],
                ndmin=3,
            )
            self.JL = np.array(
                [
                    [self.liver_pos[0, 0, :]],
                    [self.liver_pos[0, 0, :]],
                    [self.liver_pos[0, 1, :]],
                    [self.liver_pos[0, 1, :]],
                ],
                ndmin=3,
            )
            self.HL = np.array(
                [
                    [self.liver_pos[0, 0, :]],
                    [self.liver_pos[0, 1, :]],
                ],
                ndmin=3,
            )

        # Vectorises the Kwk vector
        Kwk = np.zeros((4, 1, self.WKvec.shape[2]))
        if self.load_vessel_types:

            # Arterial compliance elements
            Kwk[0, 0, ilb] = k[0] * self.Ca
            Kwk[1, 0, ilb] = -k[0] * self.Ca
            Kwk[2, 0, ilb] = -k[0] * self.Ca
            Kwk[3, 0, ilb] = k[0] * self.Ca

            # Vascular bed resistance
            Kwk[0, 0, ilc] = np.divide(1, self.R)
            Kwk[1, 0, ilc] = -np.divide(1, self.R)
            Kwk[2, 0, ilc] = -np.divide(1, self.R)
            Kwk[3, 0, ilc] = np.divide(1, self.R)

            # Venous compliance elements
            Kwk[0, 0, ild] = k[0] * self.Cv
            Kwk[1, 0, ild] = -k[0] * self.Cv
            Kwk[2, 0, ild] = -k[0] * self.Cv
            Kwk[3, 0, ild] = k[0] * self.Cv

        else:

            R1 = self.R1
            R2 = self.R2
            R3 = self.R3
            C1 = self.C1
            C2 = self.C2
            ile = self.ile
            ilf = self.ilf
            ilg = self.ilg

            # R1 Elements
            Kwk[0, 0, ilb] = np.divide(1, R1[ilg])
            Kwk[1, 0, ilb] = -np.divide(1, R1[ilg])
            Kwk[2, 0, ilb] = -np.divide(1, R1[ilg])
            Kwk[3, 0, ilb] = np.divide(1, R1[ilg])
            # R2 Elements
            Kwk[0, 0, ilc] = np.divide(1, R2[ilg])
            Kwk[1, 0, ilc] = -np.divide(1, R2[ilg])
            Kwk[2, 0, ilc] = -np.divide(1, R2[ilg])
            Kwk[3, 0, ilc] = np.divide(1, R2[ilg])

            if self.wk_model == 5:
                # R3 Elements
                Kwk[0, 0, ild] = np.divide(1, R3[ilg])
                Kwk[1, 0, ild] = -np.divide(1, R3[ilg])
                Kwk[2, 0, ild] = -np.divide(1, R3[ilg])
                Kwk[3, 0, ild] = np.divide(1, R3[ilg])
                # C1 Elements
                Kwk[0, 0, ile] = np.multiply(k[0], C1[ilg])
                Kwk[1, 0, ile] = -np.multiply(k[0], C1[ilg])
                Kwk[2, 0, ile] = -np.multiply(k[0], C1[ilg])
                Kwk[3, 0, ile] = np.multiply(k[0], C1[ilg])
                # C2 Elements
                Kwk[0, 0, ilf] = np.multiply(k[0], C2[ilg])
                Kwk[1, 0, ilf] = -np.multiply(k[0], C2[ilg])
                Kwk[2, 0, ilf] = -np.multiply(k[0], C2[ilg])
                Kwk[3, 0, ilf] = np.multiply(k[0], C2[ilg])

            elif self.wk_model == 3:
                # C1 Elements
                Kwk[0, 0, ild] = np.multiply(k[0], C1[ilg])
                Kwk[1, 0, ild] = -np.multiply(k[0], C1[ilg])
                Kwk[2, 0, ild] = -np.multiply(k[0], C1[ilg])
                Kwk[3, 0, ild] = np.multiply(k[0], C1[ilg])

            else:
                logger.critical(
                    f"A {self.wk_model} element model hasn't been implemented yet.\n"
                )
                raise NotImplementedError

        # Updates internal values
        self.beta = beta
        self.R0 = R0
        self.i = i
        self.I = I
        self.J = J
        self.H = H
        self.Kwk = Kwk

        logger.info(
            "Function vectorise_wk successfully run, updating:\n"
            f"I:\t{I.shape}\n"
            f"J:\t{J.shape}\n"
            f"H:\t{H.shape}\n"
            f"Kwk:\t{Kwk.shape}\n"
        )

        return True

    def get_valve_pos(self):
        """Gets the valve positions

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        vva = np.flatnonzero(self.valves > 0)
        vvb = self.valves[vva].astype(int)
        max_pres = np.max(self.cor_vec).astype(int) + 1
        ne = np.array([0, 1])

        nvecpvv = np.zeros((1, 2, 2 * vva.size))

        for i in range(vva.size):
            nvecpvv[0, :, ne[0]] = [
                self.nvec[0, 1, self.global_elems[vva[i], 1]],
                max_pres,
            ]
            nvecpvv[0, :, ne[1]] = [
                max_pres,
                self.nvec[0, 1, self.global_elems[vvb[i], 0]],
            ]

            ne += 2
            max_pres += 1

        self.nvecqvv = np.zeros((1, 2, nvecpvv.shape[2]))
        self.nvecqvv[0, 0, :] = np.arange(nvecpvv.shape[2]) - 1
        self.nvecqvv[0, 1, :] = np.arange(nvecpvv.shape[2])

        self.iv = np.arange(nvecpvv.shape[2])
        self.Ivv = np.array(
            [
                [nvecpvv[0, 0, :]],
                [nvecpvv[0, 1, :]],
                [nvecpvv[0, 0, :]],
                [nvecpvv[0, 1, :]],
            ],
            ndmin=3,
        )
        self.Jvv = np.array(
            [
                [nvecpvv[0, 0, :]],
                [nvecpvv[0, 0, :]],
                [nvecpvv[0, 1, :]],
                [nvecpvv[0, 1, :]],
            ],
            ndmin=3,
        )
        self.Hvv = np.array(
            [
                [nvecpvv[0, 0, :]],
                [nvecpvv[0, 1, :]],
            ],
            ndmin=3,
        )

        self.nvecpvv = nvecpvv

        return True

    def _lagrange_mult_heart(self):
        """Gets the lagrange multipliers for the heart position

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        self.IHJ = np.array(
            (
                self.hvec[0, 1, 5],
                self.hvec[0, 0, 15],
                self.hvec[0, 1, 9],
                self.hvec[0, 0, 19],
                self.hvec[0, 1, 16],
                self.hvec[0, 0, 4],
                self.hvec[0, 1, 20],
                self.hvec[0, 0, 8],
            )
        )

        max_IH = np.max(self.IH)
        self.IHI = np.array(
            (
                max_IH + 1,
                max_IH + 1,
                max_IH + 2,
                max_IH + 2,
                max_IH + 3,
                max_IH + 3,
                max_IH + 4,
                max_IH + 4,
            )
        )

        self.HIH = np.array(
            (
                max_IH + 1,
                max_IH + 2,
                max_IH + 3,
                max_IH + 4,
            )
        )

        return True

    def get_heart_pos(self):
        """Gets the position of the heart

        Returns:
                return value (bool) : True if successful, False otherwise.
        """

        # Gets the heart chamber positions
        LA = np.flatnonzero(self.heart == 4)  # Left atrium
        LV = np.flatnonzero(self.heart == 1)[0]  # Left ventricle
        RA = np.flatnonzero(self.heart == 2)  # Right atrium
        RV = np.flatnonzero(self.heart == 3)[0]  # Right ventricle

        # Number of resistances for end of veins (one per heart connection)
        Rh = np.ones((LA.size + RA.size, 1))
        Atriacon = np.concatenate((LA, RA))

        # Number of extra pressure nodes and elements to consider for the heart
        j = np.max(self.Ivv).astype(int) + 1
        nh = np.arange(j, j + 16)[..., None]
        ne = np.arange(Rh.size + 16)

        # Sets up heart vector
        self.hvec = np.zeros((1, 2, 23), dtype=int)
        self.hvec[0, :, 0] = np.concatenate(
            (self.Pvec[self.global_nodes[Atriacon[0], 1]], nh[0])
        )
        self.hvec[0, :, 1] = np.concatenate(
            (self.Pvec[self.global_nodes[Atriacon[1], 1]], nh[0])
        )
        self.hvec[0, :, 2] = np.concatenate(
            (self.Pvec[self.global_nodes[Atriacon[2], 1]], nh[0])
        )
        self.hvec[0, :, 3] = np.concatenate(
            (self.Pvec[self.global_nodes[Atriacon[3], 1]], nh[0])
        )

        self.hvec[0, :, 4] = np.concatenate((nh[0], nh[1]))
        self.hvec[0, :, 5] = np.concatenate((nh[1], nh[2]))
        self.hvec[0, :, 6] = np.concatenate((nh[0], nh[3]))
        self.hvec[0, :, 7] = np.concatenate((nh[3], nh[4]))
        self.hvec[0, :, 8] = np.concatenate((nh[4], nh[5]))
        self.hvec[0, :, 9] = np.concatenate((nh[5], nh[6]))
        self.hvec[0, :, 10] = np.concatenate((nh[4], nh[7]))
        self.hvec[0, :, 11] = np.concatenate(
            (nh[7], self.Pvec[self.global_nodes[LV, 0]])
        )

        self.hvec[0, :, 12] = np.concatenate(
            (self.Pvec[self.global_nodes[Atriacon[4], 1]], nh[8])
        )
        self.hvec[0, :, 13] = np.concatenate(
            (self.Pvec[self.global_nodes[Atriacon[5], 1]], nh[8])
        )
        self.hvec[0, :, 14] = np.concatenate(
            (self.Pvec[self.global_nodes[Atriacon[6], 1]], nh[8])
        )

        self.hvec[0, :, 15] = np.concatenate((nh[8], nh[9]))
        self.hvec[0, :, 16] = np.concatenate((nh[9], nh[10]))
        self.hvec[0, :, 17] = np.concatenate((nh[8], nh[11]))
        self.hvec[0, :, 18] = np.concatenate((nh[11], nh[12]))
        self.hvec[0, :, 19] = np.concatenate((nh[12], nh[13]))
        self.hvec[0, :, 20] = np.concatenate((nh[13], nh[14]))
        self.hvec[0, :, 21] = np.concatenate((nh[12], nh[15]))
        self.hvec[0, :, 22] = np.concatenate(
            (nh[15], self.Pvec[self.global_nodes[RV, 0]])
        )

        self.hvecq = np.array(
            [
                [np.arange(0, 2 * ne.size, 2)],
                [np.arange(1, 2 * ne.size, 2)],
            ],
            ndmin=3,
        )

        self.IH = np.array(
            [
                self.hvec[0, 0, ne],
                self.hvec[0, 1, ne],
                self.hvec[0, 0, ne],
                self.hvec[0, 1, ne],
            ],
            ndmin=3,
        )
        self.JH = np.array(
            [
                self.hvec[0, 0, ne],
                self.hvec[0, 0, ne],
                self.hvec[0, 1, ne],
                self.hvec[0, 1, ne],
            ],
            ndmin=3,
        )
        self.HH = np.array(
            [
                self.hvec[0, 0, ne],
                self.hvec[0, 1, ne],
            ],
            ndmin=3,
        )

        self.Qh = np.zeros((2 * ne.size, 1))

        # Gets the Lagrange multiplier positions for the heart
        self._lagrange_mult_heart()

        return True

    def lagrange_multipliers(self):
        """Calculates the Lagrange multipliers of the system.

        Returns:
            return value (bool) : True if successful, False otherwise.:
        """

        # Assigns internal variables
        Pvec = self.Pvec
        Dau = self.Daughters
        Par = self.Parents
        maxPvec = int(np.max(self.Hwk))
        global_nodes = self.global_nodes
        global_elems = self.global_elems
        nojunct = self.no_junct
        nolag = self.no_lagrange_mult

        logger.debug(
            "Lagrange multipliers called with arguments:\n"
            f"Pvec:\t{Pvec.shape}\n"
            f"Dau:\t{Dau.shape}\n"
            f"Par:\t{Par.shape}\n"
            f"maxPvec:\t{maxPvec}\n"
            f"global_nodes:\t{global_nodes.shape}\n"
            f"global_elems:\t{global_elems.shape}\n"
            f"nojunct:\t{nojunct}\n"
            f"nolag:\t{nolag}\n"
        )

        # Ensures that the daughter and parent areas don't contain empty entries.
        d = Dau[:, 0] > 0
        Dau = Dau[d, :]
        p = Par[:, 0] > 0
        Par = Par[p, :]
        Dau = np.array(Dau, int)
        Par = np.array(Par, int)

        j = 0
        k = maxPvec + 1
        l = 0
        KLM = []
        ILM = []
        JLM = []
        HLM = []
        FLMvecq = []
        FLMvecp = []

        for i in range(0, nojunct):

            no_c = np.size([n for n, val in enumerate(Dau[i, :]) if val])
            no_p = np.size([m for m, val in enumerate(Par[i, :]) if val])

            # Checks max number of parents and child are 3
            if no_c > 3 or no_p > 3:
                logger.critical(
                    "Max number of parents/daughters is 3.\n"
                    f"Got {no_c} children and {no_p} parents and junction {i}"
                )
                raise ValueError("Incorrect number of parents/daughters.")

            # For 1 Daughter
            if no_c == 1:

                # For 1 Parent
                if no_p == 1:

                    d = global_elems[Dau[i, 0] - 1, 0]
                    par = global_elems[Par[i, 0] - 1, 1]
                    idx = [
                        global_nodes[Par[i, 0] - 1, 1],
                        global_nodes[Dau[i, 0] - 1, 0],
                    ]
                    idy = [par * 2, d * 2 - 1]

                    KLM.append([1, -1])
                    ILM.append([k, k])
                    JLM.append([idx[0], idx[1]])

                    HLM.append([k])
                    FLMvecq.append([idy[0], idy[1]])
                    FLMvecp.append([idx[0], idx[1]])
                    j = j + 2
                    k = k + 1
                    l = l + 1

                # For 2 Parents
                elif no_p == 2:
                    d = global_elems[Dau[i, 0] - 1, 0]
                    par = global_elems[Par[i, :2] - 1, 1]
                    idx = [
                        global_nodes[Par[i, 0] - 1, 1],
                        global_nodes[Par[i, 1] - 1, 1],
                        global_nodes[Dau[i, 0] - 1, 0],
                    ]
                    idy = [par[0] * 2, par[1] * 2, d * 2 - 1]

                    KLM.append([1, -1, 1, -1])
                    ILM.append([k, k, k + 1, k + 1])
                    JLM.append([idx[0], idx[1], idx[0], idx[2]])

                    HLM.append([k, k + 1])
                    FLMvecq.append([idy[0], idy[1], idy[0], idy[2]])
                    FLMvecp.append([idx[0], idx[1], idx[0], idx[2]])
                    j = j + 4
                    k = k + 2
                    l = l + 2

                # For 3 Parents
                elif no_p == 3:
                    d = global_elems[Dau[i, 0] - 1, 0]
                    par = global_elems[Par[i, :3] - 1, 1]
                    idx = [
                        global_nodes[Par[i, 0] - 1, 1],
                        global_nodes[Par[i, 1] - 1, 1],
                        global_nodes[Par[i, 2] - 1, 1],
                        global_nodes[Dau[i, 0] - 1, 0],
                    ]
                    idy = [par[0] * 2, par[1] * 2, par[2] * 2, d * 2 - 1]

                    KLM.append([1, -1, 1, -1, 1, -1])
                    ILM.append([k, k, k + 1, k + 1, k + 2, k + 2])
                    JLM.append([idx[0], idx[1], idx[0], idx[2], idx[0], idx[3]])

                    HLM.append([k, k + 1, k + 2])
                    FLMvecq.append([idy[0], idy[1], idy[0], idy[2], idy[0], idy[3]])
                    FLMvecp.append([idx[0], idx[1], idx[0], idx[2], idx[0], idx[3]])
                    j = j + 6
                    k = k + 3
                    l = l + 3

            # For 2 Daughters
            elif no_c == 2:

                # For 1 parent
                if no_p == 1:

                    d = global_elems[Dau[i, :2] - 1, 0]
                    par = global_elems[Par[i, 0] - 1, 1]
                    idx = [
                        global_nodes[Par[i, 0] - 1, 1],
                        global_nodes[Dau[i, 0] - 1, 0],
                        global_nodes[Dau[i, 1] - 1, 0],
                    ]
                    idy = [par * 2, d[0] * 2 - 1, d[1] * 2 - 1]

                    KLM.append([1, -1, 1, -1])
                    ILM.append([k, k, k + 1, k + 1])
                    JLM.append([idx[0], idx[1], idx[0], idx[2]])

                    HLM.append([k, k + 1])
                    FLMvecq.append([idy[0], idy[1]])
                    FLMvecq.append([idy[0], idy[2]])

                    FLMvecp.append([idx[0], idx[1]])
                    FLMvecp.append([idx[0], idx[2]])

                    j = j + 4
                    k = k + 2
                    l = l + 2

                # 2 parents
                elif no_p == 2:

                    d = global_elems[Dau[i, :2] - 1, 0]
                    par = global_elems[Par[i, :2] - 1, 1]
                    idx = [
                        global_nodes[Par[i, 0] - 1, 1],
                        global_nodes[Par[i, 1] - 1, 1],
                        global_nodes[Dau[i, 0] - 1, 0],
                        global_nodes[Dau[i, 1] - 1, 0],
                    ]
                    idy = [par[0] * 2, par[1] * 2, d[0] * 2 - 1, d[1] * 2 - 1]

                    KLM.append([1, -1, 1, -1, 1, -1])
                    ILM.append([k, k, k + 1, k + 1, k + 2, k + 2])
                    JLM.append([idx[0], idx[1], idx[0], idx[2], idx[0], idx[3]])

                    HLM.append([k, k + 1, k + 2])
                    FLMvecq.append([idy[0], idy[1], idy[0], idy[2], idy[0], idy[3]])
                    FLMvecp.append([idx[0], idx[1], idx[0], idx[2], idx[0], idx[3]])

                    j = j + 6
                    k = k + 3
                    l = l + 3

                # 3 parents
                elif no_p == 3:

                    d = global_elems[Dau[i, :2] - 1, 0]
                    par = global_elems[Par[i, :3] - 1, 1]
                    idx = [
                        global_nodes[Par[i, 0] - 1, 1],
                        global_nodes[Par[i, 1] - 1, 1],
                        global_nodes[Par[i, 2] - 1, 1],
                        global_nodes[Dau[i, 0] - 1, 0],
                        global_nodes[Dau[i, 1] - 1, 0],
                    ]
                    idy = [
                        par[0] * 2,
                        par[1] * 2,
                        par[2] * 2,
                        d[0] * 2 - 1,
                        d[1] * 2 - 1,
                    ]

                    KLM.append([1, -1, 1, -1, 1, -1, 1, -1])
                    ILM.append([k, k, k + 1, k + 1, k + 2, k + 2, k + 3, k + 3])
                    JLM.append(
                        [
                            idx[0],
                            idx[1],
                            idx[0],
                            idx[2],
                            idx[0],
                            idx[3],
                            idx[0],
                            idx[4],
                        ]
                    )

                    HLM.append([k, k + 1, k + 2, k + 3])
                    FLMvecq.append(
                        [
                            idy[0],
                            idy[1],
                            idy[0],
                            idy[2],
                            idy[0],
                            idy[3],
                            idy[0],
                            idy[4],
                        ]
                    )
                    FLMvecp.append(
                        [
                            idx[0],
                            idx[1],
                            idx[0],
                            idx[2],
                            idx[0],
                            idx[3],
                            idx[0],
                            idx[4],
                        ]
                    )

                    j = j + 8
                    k = k + 4
                    l = l + 4

            # For 3 Daughters
            elif no_c == 3:

                # For 1 parent
                if no_p == 1:

                    d = global_elems[Dau[i, :3] - 1, 0]
                    par = global_elems[Par[i, 0] - 1, 1]
                    idx = [
                        global_nodes[Par[i, 0] - 1, 1],
                        global_nodes[Dau[i, 0] - 1, 0],
                        global_nodes[Dau[i, 1] - 1, 0],
                        global_nodes[Dau[i, 2] - 1, 0],
                    ]
                    idy = [par * 2, d[0] * 2 - 1, d[1] * 2 - 1, d[2] * 2 - 1]

                    KLM.append([1, -1, 1, -1, 1, -1])
                    ILM.append([k, k, k + 1, k + 1, k + 2, k + 2])
                    JLM.append([idx[0], idx[1], idx[0], idx[2], idx[0], idx[3]])

                    HLM.append([k, k + 1, k + 2])
                    FLMvecq.append([idy[0], idy[1]])
                    FLMvecq.append([idy[0], idy[2]])
                    FLMvecq.append([idy[0], idy[3]])

                    FLMvecp.append([idx[0], idx[1]])
                    FLMvecp.append([idx[0], idx[2]])
                    FLMvecp.append([idx[0], idx[3]])

                    j = j + 6
                    k = k + 3
                    l = l + 3

                # 2 parents
                elif no_p == 2:

                    d = global_elems[Dau[i, :3] - 1, 0]
                    par = global_elems[Par[i, :2] - 1, 1]
                    idx = [
                        global_nodes[Par[i, 0] - 1, 1],
                        global_nodes[Par[i, 1] - 1, 1],
                        global_nodes[Dau[i, 0] - 1, 0],
                        global_nodes[Dau[i, 1] - 1, 0],
                        global_nodes[Dau[i, 2] - 1, 0],
                    ]
                    idy = [
                        par[0] * 2,
                        par[1] * 2,
                        d[0] * 2 - 1,
                        d[1] * 2 - 1,
                        d[2] * 2 - 1,
                    ]

                    KLM.append([1, -1, 1, -1, 1, -1, 1, -1])
                    ILM.append([k, k, k + 1, k + 1, k + 2, k + 2, k + 3, k + 3])
                    JLM.append(
                        [
                            idx[0],
                            idx[1],
                            idx[0],
                            idx[2],
                            idx[0],
                            idx[3],
                            idx[0],
                            idx[4],
                        ]
                    )

                    HLM.append([k, k + 1, k + 2, k + 3])
                    FLMvecq.append(
                        [
                            idy[0],
                            idy[1],
                            idy[0],
                            idy[2],
                            idy[0],
                            idy[3],
                            idy[0],
                            idy[4],
                        ]
                    )
                    FLMvecp.append(
                        [
                            idx[0],
                            idx[1],
                            idx[0],
                            idx[2],
                            idx[0],
                            idx[3],
                            idx[0],
                            idx[4],
                        ]
                    )

                    j = j + 8
                    k = k + 4
                    l = l + 4

                # 3 parents
                elif no_p == 3:

                    d = global_elems[Dau[i, :3] - 1, 0]
                    par = global_elems[Par[i, :3] - 1, 1]
                    idx = [
                        global_nodes[Par[i, 0] - 1, 1],
                        global_nodes[Par[i, 1] - 1, 1],
                        global_nodes[Par[i, 2] - 1, 1],
                        global_nodes[Dau[i, 0] - 1, 0],
                        global_nodes[Dau[i, 1] - 1, 0],
                        global_nodes[Dau[i, 2] - 1, 0],
                    ]
                    idy = [
                        par[0] * 2,
                        par[1] * 2,
                        par[2] * 2,
                        d[0] * 2 - 1,
                        d[1] * 2 - 1,
                        d[2] * 2 - 1,
                    ]

                    KLM.append([1, -1, 1, -1, 1, -1, 1, -1, 1, -1])
                    ILM.append(
                        [k, k, k + 1, k + 1, k + 2, k + 2, k + 3, k + 3, k + 4, k + 4]
                    )
                    JLM.append(
                        [
                            idx[0],
                            idx[1],
                            idx[0],
                            idx[2],
                            idx[0],
                            idx[3],
                            idx[0],
                            idx[4],
                            idx[0],
                            idx[5],
                        ]
                    )

                    HLM.append([k, k + 1, k + 2, k + 3, k + 4])
                    FLMvecq.append(
                        [
                            idy[0],
                            idy[1],
                            idy[0],
                            idy[2],
                            idy[0],
                            idy[3],
                            idy[0],
                            idy[4],
                            idy[0],
                            idy[5],
                        ]
                    )
                    FLMvecp.append(
                        [
                            idx[0],
                            idx[1],
                            idx[0],
                            idx[2],
                            idx[0],
                            idx[3],
                            idx[0],
                            idx[4],
                            idx[0],
                            idx[5],
                        ]
                    )

                    j = j + 10
                    k = k + 5
                    l = l + 5

        # Unravels lists and converts to a numpy array
        KLM = [val for sublist in KLM for val in sublist]
        ILM = [val for sublist in ILM for val in sublist]
        JLM = [val for sublist in JLM for val in sublist]
        HLM = [val for sublist in HLM for val in sublist]
        KLM = np.array(KLM).flatten()
        ILM = np.array(ILM).flatten()
        JLM = np.array(JLM).flatten() - 1
        HLM = np.array(HLM).flatten()

        # Puts into format:
        # idx_0[0], idx_0[1]
        # ...       ...
        # idx_0[0], idx_0[i]
        # ...       ...
        # idx_n[0], idx_n[j]
        # For n junctions with i and j Lagrange multipliers for the 1st and last junctions
        # respectively
        FLMvecq = np.array([val for sublist in FLMvecq for val in sublist])
        FLMvecq = FLMvecq.reshape(int(FLMvecq.size / 2), 2, order="C")
        FLMvecp = np.array([val for sublist in FLMvecp for val in sublist])
        FLMvecp = FLMvecp.reshape(int(FLMvecp.size / 2), 2, order="C")

        # Updates internal variables
        self.KLM = KLM
        self.ILM = ILM
        self.JLM = JLM
        self.HLM = HLM
        self.fLMvecq = FLMvecq
        self.fLMvecp = FLMvecp

        logger.info(
            "Lagrange multipliers finished, returning:\n"
            f"KLM:\t{KLM.shape}\n"
            f"ILM:\t{ILM.shape}\n"
            f"JLM:\t{JLM.shape}\n"
            f"HLM:\t{HLM.shape}\n"
            f"FLMvecq:\t{FLMvecq.shape}\n"
            f"FLMvecp:\t{FLMvecp.shape}\n"
        )
        return True

    # Sets up the boundary conditions
    def boundary_conditions(
        self,
    ):
        """Sets up the boundary conditions

        Args:

        Returns:

            bool : True if successful. False otherwise.

        """

        # Assigns internal variables
        p0arterys = self.p0_artery_sys
        p0veins = self.p0_vein_sys
        WKvec = self.WKvec
        wk_elem = self.wk_model
        no_lagrange_mult = self.no_lagrange_mult

        if self.use_vessel_properties:
            bcw = np.concatenate(
                (
                    self.bcwk.flatten(),
                    self.bc_liver.flatten(),
                    self.bc_cor.flatten(),
                )
            ).astype(int)
            pn = np.arange(np.max(self.IH) + no_lagrange_mult + 4)

        else:
            # Loads in params
            bc_cor1 = self.boundary_condition_cor1
            bc_cor2 = self.boundary_condition_cor2
            bc_cor3 = self.boundary_condition_cor3
            R1 = self.R1
            R2 = self.R2
            R3 = self.R3
            C1 = self.C1
            C2 = self.C2
            IP = self.IP

            if wk_elem == 5:
                bcw = np.sort(
                    np.concatenate(
                        ([0], bc_cor1.flatten(), bc_cor2.flatten(), bc_cor3.flatten())
                    )
                )
            elif wk_elem == 3:
                bcw = np.sort(np.concatenate((bc_cor1.flatten(), bc_cor2.flatten())))
            else:
                logger.critical(
                    f"A {wk_elem} element Windkessel model hasn't been implemented yet.\n"
                    "Also, something should have failed by now. What gives?!\n"
                )
                raise NotImplementedError

            pn = np.arange(np.max(WKvec) + no_lagrange_mult + 1)

        pn = np.delete(pn, bcw, 0)

        if self.use_vessel_properties:
            (
                self.elast,
                self.V0,
                self.V,
                self.dE,
                self.mue,
                self.Ks,
            ) = Heart_Model.elastance_curve(
                self.period,
                self.t,
            )
            self.Vm1 = np.copy(self.V)
            self.Vm2 = np.copy(self.V)

        if self.use_valves:

            # Aortic, tricuspid, pulmonary and mitral flow and valve opening
            self.Qhm1 = np.copy(self.Qh)
            self.Qhm2 = np.copy(self.Qhm1)
            self.zetah = np.zeros((4, 1))
            self.zetahm1 = np.copy(self.zetah)
            self.zetahm1 = np.copy(self.zetah)

            # Venous valve parameters
            no_valves_loc = self.valves[self.valves > 0].size
            self.zeta = np.ones((1, 1, no_valves_loc))
            self.zetam1 = np.copy(self.zeta)
            self.Ko = 0.03 * np.ones((1, 1, no_valves_loc))
            self.Kc = 0.03 * np.ones((1, 1, no_valves_loc))
            self.Av = self.A0[0, 1, self.global_elems[self.vva, 1]]

            # Coronary interaction and heart valve parameters
            self.alpha = 8.2
            self.Kvo = np.array((0.02, 0.02, 0.03, 0.02))
            self.Kvc = np.array((0.04, 0.02, 0.04, 0.02))
            self.Ah = np.array((5.1, 6.9, 6.0, 5.7))

            # Coronary volume
            self.Vc = np.copy(self.Vc0)
            self.Rc = np.copy(self.Rc0)

        if not self.use_vessel_properties:

            pp = np.zeros((np.shape(IP)[0], 2), int)

            for j in range(0, np.size(R1)):
                K = np.array(
                    [
                        [1 / R1[j], -1 / R1[j], 0, 0],
                        [-1 / R1[j], 1 / R1[j] + 1 / R2[j], -1 / R2[j], 0],
                        [0, -1 / R2[j], 1 / R2[j] + 1 / R3[j], -1 / R3[j]],
                        [0, 0, -1 / R3[j], 1 / R3[j]],
                    ]
                )
            f = np.zeros((4, 1))
            f = f - np.matmul(K[:, [0, 3]], [[p0arterys], [p0veins]])
            f = np.delete(f, [0, 3], 0)
            K = np.delete(K, [0, 3], 0)
            K = np.delete(K, [0, 3], 1)
            pp1 = np.linalg.solve(K, f)
            pp[j, 0] = pp1[0]
            pp[j, 1] = pp1[1]

            self.pp = pp
            self.f = f
            self.K = K

        # Updates internal variables
        self.bcw = bcw
        self.pn = pn

        return True

    # Initialises the system
    def initialise(self, mat_pres_file=None):
        """Initialises the system

        Args:
            mat_pres_file (str) : The path to the matlab file containing the pressure inputs.
                Defaults to None.

        Returns:

            bool : True if successful. False otherwise.

        """

        # Assigns internal variables
        ILM = self.ILM
        JLM = self.JLM
        KLM = self.KLM
        HLM = self.HLM
        p0arterys = self.p0_artery_sys
        p0veins = self.p0_vein_sys
        Qvec = self.Qvec
        WKvec = self.WKvec
        wk_model = self.wk_model
        A0 = self.A0
        nvec = self.nvec
        I = self.I
        J = self.J
        H = self.H
        Iwk = self.Iwk
        Jwk = self.Jwk
        Hwk = self.Hwk
        Kwk = self.Kwk
        global_nodes = self.global_nodes
        global_elems = self.global_elems

        if not self.use_vessel_properties:
            beta = self.beta
            pp = self.pp
            bc_cor1 = self.boundary_condition_cor1
            bc_cor2 = self.boundary_condition_cor2
            bc_cor3 = self.boundary_condition_cor3
            IP = self.IP

            # Assigns pressure boundary conditions
            artc = np.arange(int(global_nodes[0, 0] - 1), int(global_nodes[-1, -1]))
            P = np.zeros((np.max(ILM) + 1, 1))
            P[: np.max(WKvec)] = p0arterys
            P[artc] = p0arterys
            P[bc_cor1.flatten()] = 0
            P[bc_cor2.flatten()] = 0
            P[bc_cor3.flatten()] = p0veins

            if wk_model == 5:
                P[IP, 0] = pp

        else:
            P = np.zeros((int(np.max(self.IH) + 1), 1))  # Pressure at t_(n+1)
            sys_cor_art_nodes = np.concatenate((self.sys_art_nodes, self.cor_art_nodes))
            sys_cor_ven_nodes = np.concatenate((self.sys_ven_nodes, self.cor_ven_nodes))
            P[sys_cor_art_nodes] = self.p0_artery_sys  # Pressure at t=0
            P[sys_cor_ven_nodes] = self.p0_vein_sys  # Pressure at t=0
            P[self.pul_art_nodes] = self.p0_artery_pul  # Pressure at t=0
            P[self.pul_ven_nodes] = self.p0_vein_pul  # Pressure at t=0
            P[self.hepport_ven_nodes] = self.p0_vein_hep  # Pressure at t=0

            # Heart pressure
            P[self.hvec[0, :, :8]] = self.elast[0, 0] * (self.V[0] - self.V0[0])
            P[self.hvec[0, :, 8:11]] = self.elast[1, 0] * (self.V[1] - self.V0[1])
            P[self.hvec[0, :, 12:19]] = self.elast[2, 0] * (self.V[2] - self.V0[2])
            P[self.hvec[0, :, 19:22]] = self.elast[3, 0] * (self.V[3] - self.V0[3])
            P[self.bcw] = 0

            # Pressure in Windkessel
            pos1b = np.flatnonzero(P[self.CI_vec[0, 0, :]] == 0)
            pos2a = np.flatnonzero(P[self.CI_vec[0, 1, :]] > 0)
            self.load_pressures(mat_pres_file)
            P[self.PPa[:, 0], 0] = self.PPb[:, 0]
            P[self.CI_vec[0, 0, pos1b]] = P[self.CI_vec[0, 0, pos2a]] * 1.2
            self.Pzf = np.zeros(P[self.evec[0, 0, :]].shape) + 5 * mmHg_TO_BARYE
            self.PzfL = 5 * mmHg_TO_BARYE

        p0 = np.copy(P)
        p_icycle = np.copy(P)
        pext = np.zeros(p0.shape)
        Pm1 = np.copy(P)
        Pm2 = np.copy(P)

        # Assigns flow boundary conditions
        Q = np.zeros((int(Qvec[-1]) + 1, 1))
        Qm1 = np.copy(Q)  # Flow solutions at t_n
        Qm2 = np.copy(Q)  # Flow solutions at t_n
        qext = np.zeros((np.max(ILM) + 1, 1))  # External (prescribed) flows
        Qwk = np.zeros((np.size(WKvec, 2) * 2, 1))
        Qwkm1 = np.copy(Qwk)
        Qwkm2 = np.copy(Qwkm1)

        if self.use_vessel_properties:
            self.Qv = np.zeros((self.nvecqvv.size, 1))
            self.Qvm1 = np.copy(self.Qv)
            self.Qvm2 = np.copy(self.Qv)

            self.Qci = np.zeros((self.CI_vec.shape[2], 1))
            self.Qcim1 = np.copy(self.Qci)
            self.Qcim2 = np.copy(self.Qci)

            self.Ql = np.zeros((self.liver_pos.shape[2], 1))
            self.Qlm1 = np.copy(self.Ql)
            self.Qlm2 = np.copy(self.Ql)

            nq = np.arange(0, self.liver_pos.shape[2] * 2, 2)
            self.nvecciq = np.array((nq, nq + 1), ndmin=3)

            nq = np.arange(0, self.WKvec.shape[2] * 2, 2)
            self.nvecwkq = np.array((nq, nq + 1), ndmin=3)

            nq = np.arange(0, self.liver_pos.shape[2] * 2, 2)
            self.nveclq = np.array((nq, nq + 1), ndmin=3)

            # Collapse term
            Pcollapse = -10 * mmHg_TO_BARYE
            self.b = 2 * self.rho * self.c0sq / (p0[self.nvec, 0] - Pcollapse)

            # Initial area and compliance
            A = A0 * (
                (P[nvec, 0] - pext[nvec, 0] - p0[nvec, 0])
                * self.b
                / (2 * self.rho * self.c0sq)
                + 1
            ) ** (2 / self.b)
            Ca = (
                A0
                / (self.rho * self.c0sq)
                * (
                    (P[nvec, 0] - pext[nvec, 0] - p0[nvec, 0])
                    * self.b
                    / (2 * self.rho / self.c0sq)
                    + 1
                )
                ** (2 / self.b - 1)
            )

            # Collapse (col) or does not collapse (ncol)
            col = np.empty(0, dtype=int)
            sysvenc = np.concatenate((self.sys_ven_pos, self.headneck_ven_pos))
            for j in range(sysvenc.size):
                col = np.append(
                    col,
                    np.arange(
                        global_elems[sysvenc[j], 0], global_elems[sysvenc[j], 1] + 1
                    ),
                )
            col = np.unique(col)
            self.col = col
            self.ncol = np.arange(np.max(global_elems))
            self.ncol = np.delete(self.ncol, col)

            # Numerically calculate compliance
            self.epsilon = 1e-12
            self.Pk = np.zeros((2, 2, np.max(col) + 1))
            self.Pk[0, 0, col] = (  # Node 1 -delta epsilon
                (2 * self.rho * self.c0sq[0, 0, col])
                / self.b[0, 0, col]
                * (
                    ((A[0, 0, col] - self.epsilon) / A0[0, 0, col])
                    ** (self.b[0, 0, col] / 2)
                    - ((A[0, 0, col] - self.epsilon) / A0[0, 0, col])
                    ** (-3 / 2 + 3 / self.b[0, 0, col])
                )
            )
            self.Pk[0, 1, col] = (  # Node 1 +delta epsilon
                (2 * self.rho * self.c0sq[0, 0, col])
                / self.b[0, 0, col]
                * (
                    ((A[0, 0, col] + self.epsilon) / A0[0, 0, col])
                    ** (self.b[0, 0, col] / 2)
                    - ((A[0, 0, col] + self.epsilon) / A0[0, 0, col])
                    ** (-3 / 2 + 3 / self.b[0, 0, col])
                )
            )
            self.Pk[1, 0, col] = (  # Node 2 -delta epsilon
                (2 * self.rho * self.c0sq[0, 1, col])
                / self.b[0, 1, col]
                * (
                    ((A[0, 1, col] - self.epsilon) / A0[0, 1, col])
                    ** (self.b[0, 1, col] / 2)
                    - ((A[0, 1, col] - self.epsilon) / A0[0, 1, col])
                    ** (-3 / 2 + 3 / self.b[0, 1, col])
                )
            )
            self.Pk[1, 1, col] = (  # Node 2 +delta epsilon
                (2 * self.rho * self.c0sq[0, 1, col])
                / self.b[0, 1, col]
                * (
                    ((A[0, 1, col] + self.epsilon) / A0[0, 1, col])
                    ** (self.b[0, 1, col] / 2)
                    - ((A[0, 1, col] + self.epsilon) / A0[0, 1, col])
                    ** (-3 / 2 + 3 / self.b[0, 1, col])
                )
            )

            Ca[0, 0, col] = (
                (A[0, 0, col] + self.epsilon) - (A[0, 0, col] - self.epsilon)
            ) / (self.Pk[0, 1, col] - self.Pk[0, 0, col])
            Ca[0, 1, col] = (
                (A[0, 1, col] + self.epsilon) - (A[0, 1, col] - self.epsilon)
            ) / (self.Pk[1, 1, col] - self.Pk[1, 0, col])

            # Updates areas
            self.Am1 = np.copy(A)
            self.Am2 = np.copy(A)
            Alm = np.copy(A)

            # Extra vessels
            ExtraVstart = global_nodes[[12, 31, 37], 0] - 1
            ExtraVend = global_nodes[[12, 31, 37], 1] - 1
            number = np.array([3, 3, 34]) - 1

            # Initialises variables for for loop
            numberVB = np.zeros(ExtraVend.size, dtype=int)
            element = np.zeros(ExtraVend.size, dtype=int)
            element_vascular = np.zeros(ExtraVend.size, dtype=int)
            self.JE = np.zeros((2, 1, ExtraVend.size))
            self.IE = np.zeros((2, 1, ExtraVend.size))
            self.HE = np.zeros((1, 1, ExtraVend.size))
            self.JEvb = np.zeros((2, 1, ExtraVend.size))
            self.IEvb = np.zeros((2, 1, ExtraVend.size))
            self.HEvb = np.zeros((1, 1, ExtraVend.size))

            for j in range(ExtraVend.size):

                numberVB[j] = np.flatnonzero(self.CI_vec == ExtraVend[j]) + 1
                element[j] = (np.flatnonzero(self.H == ExtraVstart[j]) + 1) / 2
                element_vascular[j] = numberVB[j] / 2
                self.JE[:, 0, j] = np.array(
                    (self.nvec[0, 0, element[j]], self.nvec[0, 1, element[j]])
                )
                self.IE[:, 0, j] = np.array(
                    (self.nvec[0, 0, element[j]], self.nvec[0, 0, element[j]])
                )
                self.HE[:, 0, 0] = self.nvec[0, 0, element[j]]
                self.JEvb[:, 0, j] = np.array(
                    (self.CI_vec[0, 0, element[j]], self.CI_vec[0, 1, element[j]])
                )
                self.IEvb[:, 0, j] = np.array(
                    (self.CI_vec[0, 0, element[j]], self.CI_vec[0, 0, element[j]])
                )
                self.HEvb[:, 0, 0] = self.CI_vec[0, 0, element[j]]

            self.numberV = number.reshape(1, 1, number.size)

            # Total volume (mass conservation check)
            # TODO: These are set to 0 for some reason...
            self.V1De = np.zeros((1, 1, A.shape[2]))
            self.Vwk = np.zeros((1, 1, self.WKvec.shape[2]))  # Windkessel volume
            self.Vci = np.zeros(
                (1, 1, self.CI_vec.shape[2])
            )  # Characteristic impedance
            self.VL = np.zeros((1, 1, 5))  # Liver volume
            self.Vh = np.sum(self.V)  # Heart volume
            self.V1Dem1 = np.copy(self.V1De)
            self.Vwkm1 = np.copy(self.Vwk)
            self.Vcim1 = np.copy(self.Vci)
            self.VLm1 = np.copy(self.VL)
            self.vc1 = np.zeros((1, 1, int(self.WKvec.shape[2] / 3)))
            self.vc2 = np.zeros((1, 1, int(self.WKvec.shape[2] / 3)))
            self.vc1m1 = np.copy(self.vc1)
            self.vc1m2 = np.copy(self.vc2)

            # Changes capillary resistance and compliance
            self.R0 = np.copy(self.R)

            # Arterial compliance elements
            self.Kwk[0, 0, self.ilb] = self.k[0] * self.Ca
            self.Kwk[1, 0, self.ilb] = -self.k[0] * self.Ca
            self.Kwk[2, 0, self.ilb] = -self.k[0] * self.Ca
            self.Kwk[3, 0, self.ilb] = self.k[0] * self.Ca

            # Vascular bed resistance
            self.Kwk[0, 0, self.ilc] = np.divide(1, self.R)
            self.Kwk[1, 0, self.ilc] = -np.divide(1, self.R)
            self.Kwk[2, 0, self.ilc] = -np.divide(1, self.R)
            self.Kwk[3, 0, self.ilc] = np.divide(1, self.R)

            # Venous compliance elements
            self.Kwk[0, 0, self.ild] = self.k[0] * self.Cv
            self.Kwk[1, 0, self.ild] = -self.k[0] * self.Cv
            self.Kwk[2, 0, self.ild] = -self.k[0] * self.Cv
            self.Kwk[3, 0, self.ild] = self.k[0] * self.Cv

        else:

            # Inital Area and Compliance
            A = (
                A0 * (P[nvec, 0] - p0[nvec, 0] - pext[nvec, 0]) / beta + np.sqrt(A0)
            ) ** 2
            Ca = (
                2
                * A0
                * (A0 * (P[nvec, 0] - p0[nvec, 0] - pext[nvec, 0]) + np.sqrt(A0) * beta)
                / (beta ** 2)
            )
            Alm = A.flatten("F")

            Kwk = Kwk.flatten("F")

        # Flatten indices
        I = I.flatten("F")
        J = J.flatten("F")
        H = H.flatten("F")
        Iwk = Iwk.flatten("F")
        Jwk = Jwk.flatten("F")
        Hwk = Hwk.flatten("F")

        all_I = np.concatenate((I, Iwk, ILM, JLM))
        all_J = np.concatenate((J, Jwk, JLM, ILM))
        all_H = np.concatenate((H, Hwk, HLM))

        # all_Hb=all_H*0+1
        global_nodes = np.subtract(global_nodes, 1)

        # Updates internal variables
        self.P = P
        self.p0 = p0
        self.p_icycle = p_icycle
        self.pext = pext
        self.Pm1 = Pm1
        self.Pm2 = Pm2
        self.Q = Q
        self.Qm1 = Qm1
        self.Qm2 = Qm2
        self.qext = qext
        self.Qwk = Qwk
        self.Qwkm1 = Qwkm1
        self.Qwkm2 = Qwkm2
        self.A = A
        self.Ca = Ca
        self.Alm = Alm
        self.I = I
        self.J = J
        self.H = H
        self.Kwk = Kwk
        self.Iwk = Iwk
        self.Jwk = Jwk
        self.Hwk = Hwk
        self.all_I = all_I
        self.all_J = all_J
        self.all_H = all_H
        self.global_nodes = global_nodes

    # Sets up the mesh
    def setup(self):
        """Sets up the network for the solver

        Returns:
            bool : True if successful. False otherwise.
        """

        # Redefines inflow, inlet_pres and outlet_pres with uniform time steps
        self.temporal_mesh()

        # Gets x and radius with uniform spacial steps.
        self.spatial_mesh()

        # Gets a nodal mesh.
        self.nodal_mesh()

        # Gets the indexes for the parent and daughter vessels along with junction indexes
        self.N_Lagrange()

        # Sets the initial wave speed for each element.
        self.Init_Wavespeed()

        # Gets the flow distribution parameters.
        self.Windkessel_5elem()

        # Gets the position of the Windkessel models.
        self.Windkessel_Position()

        # Vectorisation
        self.allelem()

        # Vectorises Windkessel Parameters
        self.vectorise_wk()

        # Calculates the Lagrange multipliers
        self.lagrange_multipliers()

        # Boundary and Initial Conditions
        self.boundary_conditions()

        # Initialisation
        self.initialise()

        return True
