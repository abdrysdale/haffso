""" A module containing heart model functions """

#! /usr/bin/env py

# Python imports
import os
import sys
import copy
import logging

# Module imports
import numpy as np
import pandas as pd
import scipy.ndimage
from scipy.interpolate import PchipInterpolator
import matplotlib
import matplotlib.pyplot as plt
import skimage.filters
import h5py

# Local imports
BASE_DIR = os.path.dirname(os.getcwd())
sys.path.append(BASE_DIR)
import haffso

logger = logging.getLogger(__file__)


class AortaInflow:
    """Class for generating Aorta Inflow signals and fits"""

    def __init__(
        self,
        inflow_file="data/aorta_inflow/inflow.hdf5",
        group="inflow",
        num_coefs=20,
        inflow_scale=1,
        scale=10,
        corng=None,
    ):
        """
        Args:
            inflow_file (str, optional) : Path to the hdf5 containing the inflow, sigma and notch
                data.  Defaults to "data/aorta_inflow/inflow.hdf5".
            group (str, optional) : Group where individual inflow data is stored in hdf5 file.
                Defaults to "inflow".
            num_coefs (int, optional) : Default number of Fourier coefficients to fit to the signal
                pulse. Defaults to 20.
            inflow_scale (float, optional) : Scales the inflow by a value.
                Defaults to 1 to account for non-pregnant individuals. For pregnant individuals,
                increase.
            scale (float, optional) : Value are obtain from a Gaussian distribution with a
                standard deviation of abs(u/scale) where u is the mean.
                Defaults to 10.
            corng (function, optional) : If None, no random number generator is used.
                Else, samples cardiac output from the random number generator and adjusts inflow
                parameters to conform to the applied cardiac output.
                If corng is a list or tuple, calls haffso.VPD.load_default_rng and then defines
                a function whereby the resulting random number generator is always called with the
                arguments passed to corng.
        """
        # Cardiac output Random Number Generator
        # If a list, loads one of the default generators.
        if isinstance(corng, (list, tuple)):
            rng = haffso.VPD.load_default_rng()
            co_args = copy.deepcopy(corng)

            def corng():
                return rng(*co_args)

        # Else, assumes that corng is function.
        self.corng = corng

        self.scale = scale

        # Reads in Aorta Inflow values
        self.flow_data = []
        self.inflow_scale = inflow_scale
        with h5py.File(inflow_file, "r") as file:
            # Flow
            inflow_headers = [h[0] for h in file.get(group).items()]
            for header in inflow_headers:
                self.flow_data.append(
                    np.array(file.get(f"{group}/{header}")[:]) * inflow_scale
                )

            # Stroke volume
            self.stroke_volume = np.array(file.get("stroke_volume"))

            # Time axis
            self.t_axis = np.array(file.get("t_axis"))

        self.sv_indexes = np.arange(self.stroke_volume.size)
        self.sv_idx_rng = np.random.default_rng()

        self.num_coefs = num_coefs
        self.coefs = self._get_fit_dist(num_coefs=num_coefs)

    def _get_fit_dist(self, num_coefs=20):
        # Defines the arrays
        self.coefs = np.zeros((num_coefs, len(self.flow_data)))

        # Gets the fits
        for i, data in enumerate(self.flow_data):
            self.coefs[:, i] = haffso.basis.get_fourier_fit(
                data,
                max_coefs=num_coefs,
            )

        return self.coefs

    def gen_synthetic_fit(
        self,
        seed=None,
        num_coefs=None,
        scale=None,
        co=None,
        hr=None,
    ):
        """Generates a synthetic fit to a heart signal

        Args:
            seed (int, optional) : Seed used for reproducibility.
                Defaults to None.
            num_coefs (int) : Number of coefficients to fit.
                If None, will used the internal attribute self.num_coefs.
                Defaults to None.
            scale (float, optional) : Value are obtain from a Gaussian distribution with a
                standard deviation of abs(u/scale) where u is the mean.
                Defaults to 10.
            co (float, optional) : Prescibed cardiac output.
                If None, and self.corng is None, then no cardiac output is prescribed.
                If None, and self.corng not None, then a random cardiac output is generated
                and then prescribed. If co is not None, then co is the prescribed cardiac output.
            hr (float, optional) : Heart rate (required to prescribe cardiac output). If None,
                will not prescribe cardiac output. Defaults to None.


        Returns:
            coefs (ndarray) : Fourier coefficients for the fit.
        """

        scale = self.scale if scale is None else scale

        if num_coefs is None:
            num_coefs = self.num_coefs
        elif num_coefs != self.num_coefs:
            self._get_fit_dist(num_coefs=num_coefs)

        # Cardiac output
        if self.corng is not None and co is None:
            co = self.corng()
        if hr is None and co is not None:
            logger.warning(
                "Cardiac output was attempted to be prescribed without specifying heart rate.  "
                "This is not possible so cardiac output will not be prescribed.  "
                "Please specify a heart rate by using the `hr` keyword argument"
            )
        elif hr is not None and co is not None:
            sv = 1000 * co / hr
            probs = 1 / ((sv - self.stroke_volume) ** 2)
            period = 60 / hr

        else:
            probs = np.ones(self.sv_indexes.size) / self.sv_indexes.size
            period = None

        idx = self.sv_idx_rng.choice(
            self.sv_indexes,
            replace=True,
            p=probs,
        )

        coefs = self.coefs[idx, :]

        if hr is not None and co is not None:
            inflow, t = self.get_synthetic_signal(
                coefs,
                self.t_axis,
                period=period,
            )
            co_of_fit = calc_cardiac_output(inflow, t, hr)

            new_inflow = inflow * (co / co_of_fit)
            coefs = haffso.basis.get_fourier_fit(
                new_inflow,
                num_coefs=self.num_coefs,
            )

        return coefs

    def get_synthetic_signal(self, coefs, t_axis, length=None, period=None):
        """Gets a synthetic aorta inflow signal from a fit

        Args:
            coefs (ndarray) : Fourier coefficients.
            t_axis (float, optional) : Time axis.
            length (int, optional) : Number of time step points.
            period (float, optional) : Length of period.

        Returns:
            signal (ndarray) : 1D transient heart outlet flow signal.
        """

        signal = haffso.basis.fourier(coefs, t_axis)

        # Rescales to desired length
        if length is not None:
            f = PchipInterpolator(t_axis, signal, extrapolate=True)
            t_interp = np.linspace(t_axis[0], t_axis[-1], length)
            signal = f(t_interp)
            t_axis = t_interp

        if period is not None:
            T_init = t_axis[-1] - t_axis[0]
            t_axis = t_axis[0] + (period / T_init) * (t_axis[-1] - t_axis[0])

        return signal, t_axis

    def gen_synthetic_signal(
        self,
        period=1,
        num=None,
        return_time=False,
        **kwargs,
    ):
        """Generates a synthetic aorta inflow signal

        Args:
            period (float, optional) : Duration of the period (s). Defaults to 1.
            num (int, optional) : Number of time steps.
            return_time (bool, optional) : If True, returns the time axis. Defaults to False
            **kwargs passed to self.gen_synthetic_fit()

        Returns:
            signal (ndarray) : 1D transient heart outlet flow signal.
        """

        # Generates a fit
        coefs = self.gen_synthetic_fit(hr=60 / period, **kwargs)

        # Gets a signal from a fit
        signal, t = self.get_synthetic_signal(coefs, period=period, num=num)

        if return_time:
            return signal, t
        return signal


def calc_cardiac_output(inflow, t, hr):
    """Calculates the cardiac output

    Args:
        inflow (ndarray) : Inflow in mL/s.
        t (ndarray) : Cumulative time in seconds.
        hr (float) : Heart rate in beats per minute.

    Returns:
        cardiac_ouptut (float) : Cardiac Output in L/min.
    """

    # Sets up the delta time axis
    sv_L = calc_stroke_volume(inflow, t) / 1000
    cardiac_output = sv_L * hr
    return cardiac_output


def calc_stroke_volume(inflow, t):
    """Calculates the stroke volume in mL

    Args:
        inflow (ndarray) : Inflow in mL/s.
        t (ndarray) : Cumulative time in seconds.

    Returns:
        stroke_volume (float) : Stroke Volume in mL

    """

    # Sets up the delta time axis
    dt = np.zeros(t.shape)
    dt[:-1] = np.diff(t)
    dt[-1] = dt[0]

    return np.sum(dt * inflow)
