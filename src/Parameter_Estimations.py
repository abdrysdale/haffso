import numpy as np
from scipy import interpolate

# import pandas as pd
import scipy.io


def flow_distribution(Par, Dau, gnode, A0, v, d1, d2, d3, nojunct, inflow, rho):

    Terminal = np.zeros([np.size(v), 1]).squeeze()
    term_pos = (d1 + d2 + d3 == 0).squeeze()
    Terminal[term_pos] = 1
    VB = Terminal

    ratio = np.zeros([np.size(v), 1]).squeeze()
    ratio[0] = 1

    for j in range(0, nojunct):
        Pars = Par[j, :]
        Daus = Dau[j, :]

        Ad = []
        Ap = []
        parents = Pars[Pars > 0].squeeze()
        daughters = Daus[Daus > 0].squeeze()

        for j1 in range(0, np.size(parents)):
            a = (
                np.sqrt(np.divide(A0[int(gnode[int(Pars[j1]) - 1, 1]) - 1], np.pi))
                ** 2.27
            )
            Ap.append(a)

        for j1 in range(0, np.size(daughters)):

            b = (
                np.sqrt(np.divide(A0[int(gnode[int(Daus[j1]) - 1, 0]) - 1], np.pi))
                ** 2.27
            )
            Ad.append(b)

        for j1 in range(0, np.size(daughters)):
            ratio[int(Daus[j1] - 1)] = ratio[int(parents) - 1] * (Ad[j1]) / np.sum(Ad)

    meanQ = np.mean(inflow)
    R = ((120 * 1333.22 + 2 * 80 * 1333.22) / 3 - 20 * 1333.22) / meanQ
    Rv = (20 * 1333.22) / meanQ

    RT = np.divide((R + Rv), ratio[Terminal == 1])
    R3 = np.divide(Rv, ratio[Terminal == 1])
    R0 = np.sqrt(A0[gnode[Terminal == 1, 1] - 1] / np.pi)
    beta = 4 / 3 * np.sqrt(np.pi) * (R0 * (2e7 * np.exp(-22.53 * R0) + 8.65e5))
    R1 = (
        rho
        * np.sqrt(2 / 3 / rho * ((2e7 * np.exp(-22.53 * R0) + 8.65e5)))
        / A0[gnode[Terminal == 1, 1] - 1]
    )
    R1[R1 > (RT * 0.8)] = RT[R1 > (RT * 0.8)] * 0.8
    R2 = RT - R1
    mea = (120 + 2 * 80) / 3 - 20
    tot = (120 + 2 * 80) / 3
    Per1 = 20 / tot
    Per2 = mea / tot
    R3 = R2 * Per1
    R2 = R2 * Per2
    C1 = 1.3 / R2 / 100
    C2 = 1.3 / R2 * 20 / 100

    return ratio, Terminal, VB, R1, R2, R3, C1, C2
