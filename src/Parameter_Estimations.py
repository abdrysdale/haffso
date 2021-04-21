import numpy as np
from scipy import interpolate

# import pandas as pd
import scipy.io


def flow_distribution(
    Par, Dau, gnode, A0, v, Daughter1, Daughter2, Daughter3, njunction, inflow, rho
):
    """@todo Add a function description for flow distribution

    @todo is the function flow distribution getting the parameters for a 3-element windkessel model? If so, what are R3 and C2?

    Args:
        Par (array int) : The parent vessel indexes.
        Dau (array int) : The daughter vessel indexes.
        gnode (array int) : The start and end nodes for each vessel.
        A0 (array float) : The vessel radius at each element.
        v (array int) : The vessel indexes.
        Daughter1 (array int) : The daughter vessels of vessel 1.
        Daughter2 (array int) : The daughter vessels of vessel 2.
        Daughter3 (array int) : The daughter vessels of vessel 3.
        njunction (int) : The number of junctions.
        inflow (array float) : The inflow pressures for each element..
        rho (float) : Blood density.

    Returns:

        ratio (array float) : Ratio of the junction radii.
        Terminal (array int) : Index of the terminal.
        VB (array int) : Index of the terminal. @todo Is this the same  as Terminal?
        R1 (array float) : @todo what is this variable?
        R2 (array float) : @todo what is this variable?
        R3 (array float) : @todo what is this variable?
        C1 (array float) : @todo what is this variable?
        C2 (array float) : @todo what is this variable?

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
                np.sqrt(np.divide(A0[int(gnode[int(Pars[j1]) - 1, 1]) - 1], np.pi))
                ** 2.27  # @todo where does this 2.27 come from? Murray's law pg 164 in JC thesis pg 116
            )
            Ap.append(a)

        # Gets the radius (to the power of 2.27) at the node junction for the daughters.
        for j1 in range(0, np.size(daughters)):

            b = (
                np.sqrt(np.divide(A0[int(gnode[int(Daus[j1]) - 1, 0]) - 1], np.pi))
                ** 2.27  # @todo where does this 2.27 come from?
            )
            Ad.append(b)

        for j1 in range(0, np.size(daughters)):
            ratio[int(Daus[j1] - 1)] = ratio[int(parents) - 1] * (Ad[j1]) / np.sum(Ad)

    meanQ = np.mean(inflow)
    R = (
        (120 * 1333.22 + 2 * 80 * 1333.22) / 3
        - 20
        * 1333.22  # -20 is an estimate of 80 of Z in arterial resistance, and 20 in vascular bed
    ) / meanQ  # @todo what are these numbers? Mean blood pressure in Pa (not mmHg) taken a weighted avg of 1/3 sys and 2/3 dia
    Rv = (20 * 1333.22) / meanQ  # @todo what are these numbers?

    RT = np.divide((R + Rv), ratio[Terminal == 1])
    R3 = np.divide(Rv, ratio[Terminal == 1])
    R0 = np.sqrt(A0[gnode[Terminal == 1, 1] - 1] / np.pi)
    beta = (
        4 / 3 * np.sqrt(np.pi) * (R0 * (2e7 * np.exp(-22.53 * R0) + 8.65e5))
    )  # @todo what are these numbers?
    R1 = (
        rho
        * np.sqrt(2 / 3 / rho * ((2e7 * np.exp(-22.53 * R0) + 8.65e5)))
        / A0[gnode[Terminal == 1, 1] - 1]
    )
    R1[R1 > (RT * 0.8)] = (
        RT[R1 > (RT * 0.8)] * 0.8
    )  # If characteristic impedance is not realistic.
    R2 = RT - R1
    mea = (120 + 2 * 80) / 3 - 20  # @todo what are these numbers?
    tot = (120 + 2 * 80) / 3
    Per1 = 20 / tot  # @todo what is this 20?
    Per2 = mea / tot
    R3 = R2 * Per1
    R2 = R2 * Per2
    C1 = 1.3 / R2 / 100  # 1.3 is an estimation of RC constant. 100 is for units.
    C2 = 1.3 / R2 * 20 / 100  # @todo what is the 20/100 representing?

    return ratio, Terminal, VB, R1, R2, R3, C1, C2
