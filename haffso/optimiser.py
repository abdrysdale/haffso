"""Optimiser functions"""

# Module imports
from loguru import logger
import numpy as np
import pandas as pd


def _mape(x1, x2):
    return np.mean(np.abs(x1 - x2) / x2)


def secant(target, val_list, variable_list, pos=True):
    """Uses secant method for convergence

    Args:
        target (float) : Target value.
        val_list (list) : Previous values.
        variable_list (list) : Previous variables.
        pos (bool, optional) : Whether a positive relationship is expected.
            Defaults to True.

    Returns:
        next_variable (float) : Next variable to try.
    """
    return (
        variable_list[-2] * (val_list[-1] - target)
        - variable_list[-1] * (val_list[-2] - target)
    ) / (val_list[-1] - val_list[-2])


class TunerRCWK3:
    def __init__(self, pres_sys, pres_dia, wk_R, wk_C, max_iter=10, tol=1e-2):
        """Tunes the R and C values in the 3 element Windkessel models to achieve the target pressures

        Args:
            pres_sys (float) : Prescribed Brachial systolic pressure.
            pres_dia (float) : Prescribed Brachial diastolic pressure.
        """
        self.wk_R = wk_R
        self.wk_C = wk_C

        self.scale_R_list = [1]  # Initial scales of 1
        self.scale_C_list = [1]

        self.pres_max_list = []
        self.pres_min_list = []
        self.pres_pulse_list = []

        self.pres_sys = pres_sys
        self.pres_dia = pres_dia
        self.pres_pulse = pres_sys - pres_dia
        self.tol = tol
        self.max_iter = max_iter
        self.iter = 0
        self.mode = 0

    def tune(self, pres_brach):
        """Tunes the R and C values in the 3 element Windkessel models to achieve the target pressures

        Args:
            pres_brach (numpy array) : A 1D vector of the Brachial pressure.
            wk_R (numpy array) : The Windkessel resistances for each terminal vessel.
            wk_C (numpy array) : The Windkessel compliances for each terminal vessel.

        Returns:
            new_wk_R (numpy array) : New Windkessel resistances for each terminal vessel.
            new_wk_C (numpy array) : New Windkessel compliances for each terminal vessel.
        """
        pres_max = np.max(pres_brach)
        pres_min = np.min(pres_brach)
        pres_pulse = pres_max - pres_min

        # Adds to instance
        self.pres_max_list.append(pres_max)
        self.pres_min_list.append(pres_min)
        self.pres_pulse_list.append(pres_pulse)

        # Early stopping if within tolerance
        if (
            _mape(pres_max, self.pres_sys) < self.tol
            and _mape(pres_min, self.pres_dia) < self.tol
        ):
            self.iter = self.max_iter
            return self.eval()

        # Unless pressures are within tolerance, ignores first run to gather data
        if self.iter <= 1:
            # Initial estimate for R and C scales
            scale_C = 1
            scale_R = 1 + (self.pres_sys / pres_max - 1)

        elif self.iter < self.max_iter - 1:
            # Uses secant method for convergence
            if _mape(pres_max, self.pres_sys) <= self.tol and self.mode == 0:
                self.mode = 1
            elif _mape(pres_pulse, self.pres_pulse) <= self.tol and self.mode == 1:
                self.mode = 0

            if self.mode == 0:
                if self.scale_R_list[-1] == self.scale_R_list[-2]:
                    scale_R = 1 + (self.pres_sys / pres_max - 1) / 10
                else:
                    scale_R = secant(
                        self.pres_sys, self.pres_max_list, self.scale_R_list
                    )
                scale_C = self.scale_C_list[-1]
            else:
                scale_R = self.scale_R_list[-1]
                if self.scale_C_list[-1] == self.scale_C_list[-2]:
                    scale_C = 1 + (pres_pulse / self.pres_pulse - 1) / 10
                else:
                    scale_C = secant(
                        self.pres_pulse, self.pres_pulse_list, self.scale_C_list
                    )
        else:
            self.iter = self.max_iter
            return self.eval()

        # Adds scales to instance
        if scale_R < 0:
            scale_R = np.exp(scale_R)
        if scale_C < 0:
            scale_C = np.exp(scale_C)
        self.scale_R_list.append(scale_R)
        self.scale_C_list.append(scale_C)

        self.iter += 1

        logger.info(
            "Min Pressure: {} (target: {})\n"
            "Max Pressure: {} (target: {})\n"
            "R Scale: {}\n"
            "C Scale: {}",
            pres_min,
            self.pres_dia,
            pres_max,
            self.pres_sys,
            scale_R,
            scale_C,
        )

        return self.eval()

    def eval(self):
        new_wk_R = np.copy(self.wk_R)
        new_wk_C = np.copy(self.wk_C)
        new_wk_R[self.wk_R > 0] = self.scale_R_list[-1] * self.wk_R[self.wk_R > 0]
        new_wk_C[self.wk_C > 0] = self.scale_C_list[-1] * self.wk_C[self.wk_C > 0]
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
    df[headers["R"]][df[headers["R"]] > 0] = wk_R
    df[headers["C"]][df[headers["C"]] > 0] = wk_C
    df.to_csv(file)
    return True
