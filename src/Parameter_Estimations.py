#! /usr/bin/env python
"""Parameter Estimation functions

This module contains a single function (flow_distribution) that calculates the Windkessel parameters of a system.
"""

# Module Imports
import numpy as np
from scipy import interpolate
import scipy.io


# Global variables
mmHg_TO_PASCAL = 1333.22  # @todo shouldn't this be 133.32239?


def flow_distribution(
    Par,
    Dau,
    global_nodes,
    A0,
    v,
    Daughter1,
    Daughter2,
    Daughter3,
    njunction,
    inflow,
    rho,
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
        njunction (int) : The number of junctions.
        inflow (array float) : The inflow pressures for each element..
        rho (float) : Blood density.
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
        R1 (array float) : Artery resistance.
        R2 (array float) : Capillary resistance.
        R3 (array float) : Vein resistance.
        C1 (array float) : Artery compliance.
        C2 (array float) : Vein compliance.
    """

    Terminal = np.zeros([np.size(v), 1]).squeeze()
    term_pos = (Daughter1 + Daughter2 + Daughter3 == 0).squeeze()
    Terminal[term_pos] = 1
    VB = Terminal

    ratio = np.zeros([np.size(v), 1]).squeeze()
    ratio[0] = 1

    for j in range(0, njunction):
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

        for j1 in range(0, np.size(daughters)):
            ratio[int(Daus[j1] - 1)] = ratio[int(parents) - 1] * (Ad[j1]) / np.sum(Ad)

    meanQ = np.mean(inflow)
    # Mean blood pressure in Pa taken a weighted average of 1/3 sys and 2/3 dia
    R = (
        mmHg_TO_PASCAL
        * (
            (systolic_pressure + 2 * diastolic_pressure) / 3
            - vascular_bed_resistance_estimate
        )
        / meanQ
    )
    Rv = (vascular_bed_resistance_estimate / meanQ) * mmHg_TO_PASCAL

    RT = np.divide((R + Rv), ratio[Terminal == 1])
    R3 = np.divide(Rv, ratio[Terminal == 1])
    R0 = np.sqrt(A0[global_nodes[Terminal == 1, 1] - 1] / np.pi)
    beta = (
        4 / 3 * np.sqrt(np.pi) * (R0 * (2e7 * np.exp(-22.53 * R0) + 8.65e5))
    )  # @todo what are these numbers?
    R1 = (
        rho
        * np.sqrt(2 / 3 / rho * ((2e7 * np.exp(-22.53 * R0) + 8.65e5)))
        / A0[global_nodes[Terminal == 1, 1] - 1]
    )
    R1[R1 > (RT * 0.8)] = (
        RT[R1 > (RT * 0.8)] * 0.8
    )  # If characteristic impedance is not realistic.
    R2 = RT - R1
    mea = (
        systolic_pressure + 2 * diastolic_pressure
    ) / 3 - vascular_bed_resistance_estimate
    tot = (systolic_pressure + 2 * diastolic_pressure) / 3
    Per1 = vascular_bed_resistance_estimate / tot
    Per2 = mea / tot
    R3 = R2 * Per1
    R2 = R2 * Per2
    C1 = 1.3 / R2 / 100  # 1.3 is an estimation of RC constant. 100 is for units.
    C2 = 1.3 / R2 * 20 / 100

    return ratio, Terminal, VB, R1, R2, R3, C1, C2
