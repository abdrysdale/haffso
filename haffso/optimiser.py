"""Optimiser functions"""

# Module imports
from loguru import logger
import numpy as np
import pandas as pd
from scipy.special import lambertw
import toml


def _mape(x1, x2):
    return np.mean(np.abs(x1 - x2) / x2)


def pulse_from_rc(R, C):
    """Calculates the pulse pressure for a given compliance value

    These values where obtained by running numerous forward cases on a 0D lumped parameter
    model, fitting models to predict systolic and pulse pressure from R and C scaling terms.

    Args:
        R (float) : Resistance scaling term.
        C (float) : Compliance scaling term.

    Returns:
        pulse_pres (float) : Pulse pressure
    """
    b = [82.321881, -17.992248, -6.798423, -18.710716, 7.985376, 5.028106, -9.018473]

    pulse_pres = (
        b[0]
        + b[1] * C
        + b[2] * np.log(C)
        + b[3] * R
        + b[4] * np.log(R)
        + b[5] * C * R
        + b[6] * np.log(C) * np.log(R)
    )

    return pulse_pres


def sys_from_rc(R, C):
    """Calculates the systolic pressure for a given resistance and compliance value

    These values where obtained by running numerous forward cases on a 0D lumped parameter
    model, fitting models to predict systolic and pulse pressure from R and C scaling terms.

    Args:
        R (float) : Resistance scaling term.
        C (float) : Compliance scaling term.

    Returns:
        sys (float) : Systolic pressure.
    """
    a = [149.227965, -2.963397, 24.456964, -14.322818, 24.275933, -6.222606, 1.889724]
    sys = (
        a[0]
        + a[1] * R
        + a[2] * np.log(R)
        + a[3] * C
        + a[4] * np.log(C)
        + a[5] * C * R
        + a[6] * np.log(C) * np.log(R)
    )
    return sys


def rc_from_pulse_and_sys(dia, sys):
    """Returns an initial estimate of R and C scaling terms from pulse and systolic pressure

    Args:
        dia (float) : The Brachial diastolic pressure.
        sys (float) : The Brachial systolic pressure.

    Returns:
        R (float) : Estimate for the R scaling term.
        C (float) : Estimate for the C scaling term.
    """
    pulse = sys - dia
    size = 28
    c_vals = np.linspace(0.3, 3, size)
    r_vals = np.linspace(0.3, 3, size)

    pulse_vals = np.zeros((size, size))
    sys_vals = np.zeros((size, size))
    for i, c in enumerate(c_vals):
        for j, r in enumerate(r_vals):
            pulse_vals[i, j] = pulse_from_rc(r, c)
            sys_vals[i, j] = sys_from_rc(r, c)
    pulse_error = np.abs(pulse_vals - pulse) / pulse
    sys_error = np.abs(sys_vals - sys) / sys
    error = pulse_error + sys_error
    idx = np.argmin(error)
    c_idx = int(idx / size)
    r_idx = idx % size
    return r_vals[r_idx], c_vals[c_idx]


def secant(target, val_list, variable_list):
    """Uses secant method for convergence

    Args:
        target (float) : Target value.
        val_list (list) : Previous values.
        variable_list (list) : Previous variables.

    Returns:
        next_variable (float) : Next variable to try.
    """
    return (
        variable_list[-2] * (val_list[-1] - target)
        - variable_list[-1] * (val_list[-2] - target)
    ) / (val_list[-1] - val_list[-2])


class PresTunerWK3:
    def __init__(
        self,
        pres_sys,
        pres_dia,
        wk_R,
        wk_C,
        E,
        a0,
        max_iter=10,
        tol=1e-2,
        min_scale=0.01,
        max_scale=100,
    ):
        """Tunes R, C and heart rate values in the 3 element Windkessel models to achieve the target pressures

        Args:
            pres_sys (float) : Prescribed Brachial systolic pressure.
            pres_dia (float) : Prescribed Brachial diastolic pressure.
            wk_R (numpy array) : Windkessel resistance values.
            wk_C (numpy array) : Windkessel compliance values.
            E (float) : Vessel Young's modulus.
            a0 (float) : Aortic inflow A0 coefficient.
            max_iter (int, optional) : Maximum number of iterations. Defaults to 10.
            tol (float, optional) : Percentage tolerance for early stopping. Defaults to 1e-2.
            min_scale (float, optional) : Minimum scaling value for the Windkessel elements. Defaults to 1e-2.
            max_scale (float, optional) : Maximum scaling value for the Windkessel elements. Defaults to 100.
        """
        self.wk_R = wk_R
        self.wk_C = wk_C

        self.min_scale = min_scale
        self.max_scale = max_scale

        self.scale_R_list = [1]  # Initial scales of 1
        self.scale_C_list = [1]
        self.youngs_mod_list = [E]
        self.inflow_a0_list = [a0]

        self.pres_max_list = []
        self.pres_min_list = []

        self.pres_sys = pres_sys
        self.pres_dia = pres_dia
        self.tol = tol
        self.max_iter = max_iter
        self.iter = 0
        self.mode = 0

    def _check_output(self):
        """Alters the values to ensure all are above 0"""

        # Checks all values are positive and handles if not
        if self.scale_R_list[-1] <= 0:
            scale_R = np.exp(scale_R)
            logger.debug("Changing scale_R {} -> {}", self.scale_R_list[-1], scale_R)
            self.scale_R_list[-1] = scale_R
        if self.scale_C_list[-1] <= 0:
            scale_C = np.exp(scale_C)
            logger.debug("Changing scale_C {} -> {}", self.scale_C_list[-1], scale_C)
            self.scale_C_list[-1] = scale_C
        if self.youngs_mod_list[-1] <= 0:
            youngs_mod = np.abs(self.youngs_mod_list[-2]) * 0.9
            logger.debug(
                "Changing youngs_mod {} -> {}", self.youngs_mod_list[-1], youngs_mod
            )
            self.youngs_mod_list[-1] = youngs_mod
        if self.inflow_a0_list[-1] <= 0:
            inflow_a0 = np.abs(self.inflow_a0_list[-2]) * 0.9
            logger.debug(
                "Changing inflow_a0 {} -> {}", self.inflow_a0_list[-1], inflow_a0
            )
            self.inflow_a0_list[-1] = inflow_a0

    def tune(self, pres_brach):
        """Tunes the R and C values in the 3 element Windkessel models to achieve the target pressures

        Args:
            pres_brach (numpy array) : A 1D vector of the Brachial pressure.
            wk_R (numpy array) : The Windkessel resistances for each terminal vessel.
            wk_C (numpy array) : The Windkessel compliances for each terminal vessel.

        Returns:
            new_wk_R (numpy array) : New Windkessel resistances for each terminal vessel.
            new_we_C (numpy array) : New Windkessel compliances for each terminal vessel.
        """
        pres_max = np.max(pres_brach)
        pres_min = np.min(pres_brach)

        # Adds to instance
        self.pres_max_list.append(pres_max)
        self.pres_min_list.append(pres_min)

        # Early stopping if within tolerance
        if (
            _mape(pres_max, self.pres_sys) < self.tol
            and _mape(pres_min, self.pres_dia) < self.tol
        ):
            self.iter = self.max_iter
            return self.eval()

        # Unless pressures are within tolerance, ignores first run to gather data
        if self.iter <= 1:
            # First scales the inflow before scaling R and C
            scale = self.pres_sys / pres_max
            if pres_max * 1.1 < self.pres_sys:
                scale = 3 if scale > 3 else scale
                self.inflow_a0_list.append(self.inflow_a0_list[-1] * scale)
                logger.debug(
                    "Systolic pressure is {} of target pressure.\n Increasing inflow A0 coefficient: {} -> {}",
                    pres_max / self.pres_sys,
                    self.inflow_a0_list[-2],
                    self.inflow_a0_list[-1],
                )
                return self.eval()
            elif pres_max > self.pres_sys * 1.1:
                scale = 0.3 if scale < 0.3 else scale
                self.inflow_a0_list.append(self.inflow_a0_list[-1] * scale)
                logger.debug(
                    "Systolic pressure is {} of target pressure.\n Decreasing inflow A0 coefficient: {} -> {}",
                    pres_max / self.pres_sys,
                    self.inflow_a0_list[-2],
                    self.inflow_a0_list[-1],
                )
                return self.eval()

            else:
                # Initial estimate for R and C scales
                scale_R, scale_C = (self.scale_R_list[-1], self.scale_C_list[-1])

        elif self.iter < self.max_iter - 1:
            # Sets mode to adjust either R or C
            if _mape(pres_min, self.pres_dia) <= self.tol and self.mode == 0:
                self.mode = 1
            elif _mape(pres_max, self.pres_sys) <= self.tol and self.mode % 2 == 1:
                self.mode = 0

            # Adjusts R
            if self.mode == 0:
                if self.scale_R_list[-1] == self.scale_R_list[-2]:
                    # Set an initial guess for resistance if C has previously been scaled.
                    # If min pressure is too low -> increase resistance
                    # Else decrease resistance
                    if pres_min < self.pres_dia:
                        scale_R = self.scale_R_list[-1] * 1.1
                    else:
                        scale_R = self.scale_R_list[-1] * 0.9
                else:
                    scale_R = secant(
                        self.pres_dia, self.pres_min_list, self.scale_R_list
                    )
                scale_C = self.scale_C_list[-1]
            elif self.mode == 1:
                if self.scale_C_list[-1] == self.scale_C_list[-2]:
                    # Set an initial guess for compliance if R has previously been scaled.
                    # If max pressure is too low -> decrease compliance resistance
                    # Else increase compliance
                    if pres_max < self.pres_sys:
                        scale_C = self.scale_C_list[-1] * 0.9
                    else:
                        scale_C = self.scale_C_list[-1] * 1.1
                else:
                    scale_C = secant(
                        self.pres_sys, self.pres_max_list, self.scale_C_list
                    )
                scale_R = self.scale_R_list[-1]
        else:
            self.iter = self.max_iter
            return self.eval()

        # Adjusts young's modulus if resistance is getting too high/low.
        if scale_R > self.max_scale:
            logger.debug(
                "scale_R too high ({})! Increasing arterial Young's modulus.", scale_R
            )
            scale_R = self.scale_R_list[-1]
            self.youngs_mod_list.append(
                self.youngs_mod_list[-1] * (1 + (self.pres_dia / pres_min) / 10)
            )
            logger.debug(
                "E: {} -> {}", self.youngs_mod_list[-2], self.youngs_mod_list[-1]
            )
            self.mode = 1
        elif scale_R < self.min_scale:
            logger.debug(
                "scale_R too low ({})! Decreasing arterial Young's modulus.", scale_R
            )
            scale_R = self.scale_R_list[-1]
            self.youngs_mod_list.append(
                self.youngs_mod_list[-1] * (1 - (self.pres_dia / pres_min) / 10)
            )
            logger.debug(
                "E: {} -> {}", self.youngs_mod_list[-2], self.youngs_mod_list[-1]
            )
            self.mode = 1

        if scale_C > self.max_scale or scale_C < self.min_scale:
            logger.debug("scale_C ({}) requires inflow adjustment.", scale_C)
            self.max_iter -= self.iter
            self.iter = 0
            return self.eval()

        self.scale_R_list.append(scale_R)
        self.scale_C_list.append(scale_C)

        # Checks and corrects all outputs to be above zero
        self._check_output()

        self.iter += 1

        return self.eval()

    def eval(self):
        self._check_output()

        logger.info(
            "Min Pressure: {} (target: {})\n"
            "Max Pressure: {} (target: {})\n"
            "R Scale: {}\n"
            "C Scale: {}\n"
            "E: {}\n"
            "A0: {}\n"
            "Mode: {}",
            self.pres_min_list[-1],
            self.pres_dia,
            self.pres_max_list[-1],
            self.pres_sys,
            self.scale_R_list[-1],
            self.scale_C_list[-1],
            self.youngs_mod_list[-1],
            self.inflow_a0_list[-1],
            self.mode,
        )

        new_wk_R = np.copy(self.wk_R)
        new_wk_C = np.copy(self.wk_C)
        new_wk_R[self.wk_R > 0] = self.scale_R_list[-1] * self.wk_R[self.wk_R > 0]
        new_wk_C[self.wk_C > 0] = self.scale_C_list[-1] * self.wk_C[self.wk_C > 0]
        return (new_wk_R, new_wk_C, self.youngs_mod_list[-1], self.inflow_a0_list[-1])

    def reset(self, mean=1, sd=0.05, seed=None):
        """Resets the optimisation to a random state near the initial state

        Args:
            mean (float, optional) : Mean value relative to the initial state.
                1 is the same as the initial state. Defaults to 1.
            sd (float, optional) : Standard deviation. Setting this to 0 and mean
                to 1 will reset to the initial state.
                Defaults to 0.05.
            seed (int, optional) : Seed for the random number generator.
                Defaults to None.

        """
        rng = np.random.default_rng(seed)
        self.scale_R_list[-1] = rng.normal(loc=mean, scale=sd)
        self.scale_C_list[-1] = rng.normal(loc=mean, scale=sd)
        self.youngs_mod_list[-1] = self.youngs_mod_list[0] * rng.normal(
            loc=mean, scale=sd
        )
        self.inflow_a0_list[-1] = self.inflow_a0_list[0] * rng.normal(
            loc=mean, scale=sd
        )
        logger.warning(
            "Error occured, optimiser is being reset\n"
            "scale_R: {} -> {}\n"
            "scale_C: {} -> {}\n"
            "youngs_mod: {} -> {}\n"
            "inflow_a0: {} -> {}",
            self.scale_R_list[-2],
            self.scale_R_list[-1],
            self.scale_C_list[-2],
            self.scale_C_list[-1],
            self.youngs_mod_list[-2],
            self.youngs_mod_list[-1],
            self.inflow_a0_list[-2],
            self.inflow_a0_list[-1],
        )
        return self.eval()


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


def update_toml_file(file, val, header="youngs_mod", index=None):
    """Updates the toml file with new values

    Args:
        file (str) : The path to the toml file.
        val (float) : New value to be updated.
        header (str, optional) : Header for the value to be updated. Defaults to 'youngs_mod'.
        index (int, optional) : If the dictionary value is a list, only updates the index of that list.
            If None, assumes dictionary value is a float.
            Defaults to float.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """
    d = toml.load(file)
    if index is None:
        d[header] = float(val)
    else:
        d[header][index] = float(val)
    with open(file, "w") as f:
        toml.dump(d, f)
    return True
