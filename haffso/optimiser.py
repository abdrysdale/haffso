"""Optimiser functions"""

# Module imports
from loguru import logger
import pandas as pd


def _mape(x1, x2):
    return np.mean(np.abs(x1 - x2) / x2)


def tune_RC_wk3(pres_brach, pres_sys, pres_dia, wk_R, wk_C, decay=0, tol=1e-2):
    """Tunes the R and C values in the 3 element Windkessel models to achieve the target pressures

    Args:
        pres_brach (numpy array) : A 1D vector of the Brachial pressure.
        pres_sys (float) : Prescribed Brachial systolic pressure.
        pres_dia (float) : Prescribed Brachial diastolic pressure.
        wk_R (numpy array) : The Windkessel resistances for each terminal vessel.
        wk_C (numpy array) : The Windkessel compliances for each terminal vessel.

    Returns:
        new_wk_R (numpy array) : New Windkessel resistances for each terminal vessel.
        new_wk_C (numpy array) : New Windkessel compliances for each terminal vessel.
    """
    pres_max = np.max(pres_brach)
    pres_min = np.min(pres_brach)
    pulse_pres = pres_max - pres_min

    if _mape(pres_max, pres_sys) < tol and _mape(pres_min, pres_dia) < tol:
        return wk_R, wk_C

    scale_C = (pulse_pres / (pres_sys - pres_dia)) * np.exp(decay)
    scale_R = 1 + (pres_sys / pres_max - 1) * 10 * np.exp(decay)

    new_wk_R = np.copy(wk_R)
    new_wk_C = np.copy(wk_C)
    new_wk_R[wk_R > 0] = scale_R * wk_R[wk_R > 0]
    new_wk_C[wk_C > 0] = scale_C * wk_C[wk_C > 0]

    logger.debug(
        "Min Pressure: {} (target: {})\n"
        "Max Pressure: {} (target: {})\n"
        "R Scale: {}\n"
        "C Scale: {}",
        pres_min,
        pres_dia,
        pres_max,
        pres_sys,
        scale_R,
        scale_C,
    )

    return (new_wk_R, new_wk_C)


def update_RC_mesh_file(file, headers, wk_R, wk_C):
    """Updates the mesh file with new R and C values

    Args:
    file (str) : The path to the mesh file.
    headers (dict) : A diction for the Windkessel R and C values.
    Expects the format {"R" : "Resistance header", "C" : "Compliance header"}.
    wk_R (numpy array) : The Windkessel resistances for each terminal vessel.
    wk_C (numpy array) : The Windkessel compliances for each terminal vessel.

    Returns:
    return value (bool) : True if successful, False otherwise.
    """
    df = pd.read_csv(file)
    df[headers["R"]] = wk_R
    df[headers["C"]] = wk_C
    df.to_csv(file)
    return True
