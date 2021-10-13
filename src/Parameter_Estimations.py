#! /usr/bin/env python
"""Parameter Estimation functions

This module contains a single function (flow_distribution) that calculates the Windkessel parameters of a system.
"""

# Module Imports
import numpy as np
from scipy import interpolate
import scipy.io
from loguru import logger

# Global variables
mmHg_TO_BARYE = 1333.22


def calc_beta(R0, E=225e4, a=0.2802, b=-5.053, c=0.1324, d=-0.1114):
    """beta term that accounts for the material properties of the arterial wall

    beta = (4/3) * sqrt(pi) * E * h

    where,

    h = R0 * (a * exp(b * R0) + c * exp(d * R0))

    Args:
        R0 (float) : Radius (cm).
        E (float, optional) : Elastic modulus (Ba).
            Defaults to 225e4.
        a (float, optional) : Constant in determining wall thickness from radius.
            Defaults to 0.2802
        b (float, optional) : Constant in determining wall thickness from radius.
            Defaults to -5.053.
        c (float, optional) : Constant in determining wall thickness from radius.
            Defaults to 0.1324.
        d (float, optional) : Constant in determining wall thickness from radius.
            Defaults to - 0.1114.

    Returns:

        beta (float) : beta term that accounts for material properties of the arterial wall.

    """

    h = R0 * (a * np.exp(b * R0) + c * np.exp(d * R0))

    return (4 / 3) * np.sqrt(np.pi) * E * h


def flow_distribution(
    Par,
    Dau,
    global_nodes,
    A0,
    v,
    Daughter1,
    Daughter2,
    Daughter3,
    no_junct,
    inflow,
    rho,
    E=225e4,
    wall_const_a=0.2802,
    wall_const_b=-5.053,
    wall_const_c=0.1324,
    wall_const_d=-0.1114,
    murray_law_const=2.27,
    systolic_pressure=120.0,
    diastolic_pressure=80.0,
    vascular_bed_resistance_estimate=20,
):
    """Returns the Windkessel parameters (R1, R2, R3, C1, C2).

    Args:
        Par (array int) : The parent vessel indexes.
        Dau (array int) : The daughter vessel indexes.
        global_nodes (array int) : The start and end nodes for each vessel.
        A0 (array float) : The vessel radius at each element.
        v (array int) : The vessel indexes.
        Daughter1 (array int) : The daughter vessels of vessel 1.
        Daughter2 (array int) : The daughter vessels of vessel 2.
        Daughter3 (array int) : The daughter vessels of vessel 3.
        no_junct (int) : The number of junctions.
        inflow (array float) : The inflow pressures for each element..
        rho (float) : Blood density.
        E (float, optional) : Young's modulus of arterial wall in Ba.
            Defaults to 225e4.
        wall_const_a (float, optional) : Constant in determining wall thickness from radius.
            Defaults to 0.2802
        wall_const_b (float, optional) : Constant in determining wall thickness from radius.
            Defaults to -5.053.
        wall_const_c (float, optional) : Constant in determining wall thickness from radius.
            Defaults to 0.1324.
        wall_const_d (float, optional) : Constant in determining wall thickness from radius.
            Defaults to - 0.1114.
        murray_law_const (float, optional) : The power ratio between parent and daughter flow.
            Taken from Murray's law. Default is 2.27
        systolic_pressure (float, optional) : Healthy systolic blood pressure in mmHg.
            Default is 120.0.
        diastolic_pressure (float, optional) Healthy diastolic blood pressure in mmHg.
            Default is 80.0.
        vascular_bed_resistance_estimate (int, optional) : Percentage of resistance in vascular bed.
            Default is 20.

    Returns:

        ratio (array float) : Ratio of the junction radii.
        Terminal (array int) : Index of the terminal vessels.
        VB (array int) : Index of the terminal vessels.
        R1 (array float) : Arterial characteristic impedance.
            This minimises wave reflections at 0D-1D interfaces from arteries to vascular beds.
        R2 (array float) : Total vascular bed resistance from arterial to venous side
        R3 (array float) : Venous characteristic impedance.
            This minimises wave reflections at 0D-1D interfaces from vascular beds to veins.
        C1 (array float) : Compliance of the vascular bed on the arterial side (arterioles and capillaries).
        C2 (array float) : Compliance of the vascular bed on the venous side (venous capillaries and venules).
    """

    no_vessels = np.size(v)
    Terminal = np.zeros(no_vessels)
    term_pos = (Daughter1 + Daughter2 + Daughter3 == 0).squeeze()
    Terminal[term_pos] = 1
    VB = Terminal

    ratio = np.zeros(no_vessels)
    ratio[0] = 1

    for j in range(0, no_junct):
        Pars = Par[j, :]
        Daus = Dau[j, :]

        Ad = []
        Ap = []
        parents = Pars[Pars > 0].squeeze()
        daughters = Daus[Daus > 0].squeeze()

        # Gets the radius (to the power of 2.27) at the node junction for the parents.
        for j1 in range(0, np.size(parents)):
            a = (
                np.sqrt(
                    np.divide(A0[int(global_nodes[int(Pars[j1]) - 1, 1]) - 1], np.pi)
                )
                ** murray_law_const
            )
            Ap.append(a)

        # Gets the radius (to the power of 2.27) at the node junction for the daughters.
        for j1 in range(0, np.size(daughters)):
            b = (
                np.sqrt(
                    np.divide(A0[int(global_nodes[int(Daus[j1]) - 1, 0]) - 1], np.pi)
                )
                ** murray_law_const
            )
            Ad.append(b)

        # Finds the ratio between the parent and daughter vessel radii
        # using Murray's law.
        for j1 in range(0, np.size(daughters)):
            ratio[int(Daus[j1] - 1)] = ratio[int(parents) - 1] * (Ad[j1]) / np.sum(Ad)

    # Mean blood pressure in Pa taken a weighted average of 1/3 sys and 2/3 dia
    meanQ = np.mean(inflow)
    R = (
        mmHg_TO_BARYE
        * (
            (systolic_pressure + 2 * diastolic_pressure) / 3
            - vascular_bed_resistance_estimate
        )
        / meanQ
    )
    Rv = (vascular_bed_resistance_estimate / meanQ) * mmHg_TO_BARYE

    # Total resistance
    RT = np.divide((R + Rv), ratio[Terminal == 1])

    # Venous impedance
    R3 = np.divide(Rv, ratio[Terminal == 1])

    # Vessel Radii and beta
    R0 = np.sqrt(A0[global_nodes[Terminal == 1, 1] - 1] / np.pi)
    beta = calc_beta(
        R0,
        E=E,
        a=2e7 / E,
        b=-22.53,
        c=8.65e5 / E,
        d=0,
    )

    # Arterial impedance
    R1 = (
        rho
        * np.sqrt(2 / 3 / rho * ((2e7 * np.exp(-22.53 * R0) + 8.65e5)))
        / A0[global_nodes[Terminal == 1, 1] - 1]
    )

    # If characteristic impedance is not realistic.
    if np.any(R1 > RT * 0.8):
        R1[R1 > (RT * 0.8)] = RT[R1 > (RT * 0.8)] * 0.8
        logger.warning(
            "Characteristic impedance are not realistic.\n"
            "Reduced unrealistic resistances by 20%.\n"
        )

    # Total vascular bed resistance from arterial to venous side.
    R2 = RT - R1

    mea = (
        systolic_pressure + 2 * diastolic_pressure
    ) / 3 - vascular_bed_resistance_estimate
    tot = (systolic_pressure + 2 * diastolic_pressure) / 3
    Per1 = vascular_bed_resistance_estimate / tot
    Per2 = mea / tot

    # Scales R3 and R2
    R3 = R2 * Per1
    R2 = R2 * Per2

    # Compliances
    C1 = 1.3 / R2 / 100  # 1.3 is an estimation of RC constant. 100 is for units.
    C2 = 1.3 / R2 * 20 / 100

    return ratio, Terminal, VB, R1, R2, R3, C1, C2


def get_microcirculation_pos():
    """Gets the position of the micro-circulation vectors.

    Args:


    Returns:

    """
