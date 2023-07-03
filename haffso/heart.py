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

            # Sigma
            self.sigma = np.array(file.get("sigma")[:])

            # Notch sharpening
            self.notch_sharp = np.array(file.get("notch_sharp")[:])

        self.num_coefs = num_coefs
        self._get_fit_dist(num_coefs=num_coefs)

    def _get_fit_dist(self, num_coefs=20):
        # Defines the arrays
        delay_dur_ary = np.zeros((1, len(self.flow_data)))
        pulse_dur_ary = np.zeros((1, len(self.flow_data)))
        pulse_coef_ary = np.zeros((num_coefs, len(self.flow_data)))
        length_ary = np.zeros((1, len(self.flow_data)))

        # Gets the fits
        for i, data in enumerate(self.flow_data):
            t = np.linspace(0, 1, num=len(data))
            fit = heart_fit(data, t, num_pulse_coefs=num_coefs)

            delay_dur_ary[0, i] = fit["delay"]
            pulse_dur_ary[0, i] = fit["pulse"][0]
            pulse_coef_ary[:, i] = fit["pulse"][1]
            length_ary[0, i] = len(data)

        self.fit_dist = {
            "delay": delay_dur_ary,
            "pulse": [pulse_dur_ary, pulse_coef_ary],
            "length": length_ary,
        }

        return self.fit_dist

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
            fit (dict) : A dictionary consisting of:
                {
                    "delay" : delay_before_start_of_pulse,
                    "pulse" : [pulse_duration, pulse_fitted_fourier_coefficients],
                    "length" : length_of_time_vector, # Used for Fourier transform.
                }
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

        rng = np.random.default_rng(seed)

        num_orig_signals = len(self.flow_data)
        delay_idx = rng.integers(0, num_orig_signals)
        pulse_idx = rng.integers(0, num_orig_signals)
        pulse_coef_idx = rng.integers(0, num_orig_signals)

        def get_rand(ary, idx, scale=scale):
            num = rng.normal(ary[idx], np.abs(ary[idx] / scale))
            return num

        delay_dur = get_rand(self.fit_dist["delay"][0, :], delay_idx)
        pulse_dur = get_rand(self.fit_dist["pulse"][0][0, :], pulse_idx)

        pulse_coef = np.zeros(num_coefs)
        for i in range(num_coefs):
            pulse_coef[i] = get_rand(self.fit_dist["pulse"][1][i, :], pulse_coef_idx)

        fit = {
            "delay": delay_dur,
            "pulse": [pulse_dur, pulse_coef],
            "length": int(self.fit_dist["length"][0, pulse_coef_idx]),
        }

        if co is not None:
            inflow, t = self.get_synthetic_signal(fit)
            co_of_fit = calc_cardiac_output(inflow, t * (60 / hr), hr)

            new_inflow = inflow * (co / co_of_fit)
            fit = heart_fit(new_inflow, t, num_pulse_coefs=self.num_coefs)
            fit["length"] = len(t)

        return fit

    def get_synthetic_signal(
        self, fit, period=1, num=100, sigma=None, notch_sharp=None
    ):
        """Gets a synthetic aorta inflow signal from a fit

        Args:
            fit (dict) : A dictionary consisting of:
                {
                    "delay" : delay_before_start_of_pulse,
                    "pulse" : [pulse_duration, pulse_fitted_fourier_coefficients],
                    "length" : length_of_fourier_fit,
                }
            period (float, optional) : Duration of the period (s). Defaults to 1.
            num (int, optional) : Number of time steps.
            sigma (float, optional) : Standard deviation for Gaussian kernel applied to pulse
                after pulse peak. If None, will use the attribute self.sigma.
                Defaults to None.
            notch_sharp (float, optional) : Notch sharpening coefficient.
                If None, will use the attribute self.notch_sharp.
                Defaults to None.

        Returns:
            signal (ndarray) : 1D transient heart outlet flow signal.
        """
        # Checks values
        if sigma is None:
            sigma = self.sigma
        if notch_sharp is None:
            notch_sharp = self.notch_sharp

        t = np.linspace(
            0, 1, num=int(fit["length"])
        )  # Duration coefficients defined as a percentage
        signal = heart_signal_from_fit(fit, t, sigma=sigma, notch_sharp=notch_sharp)

        # Rescales to desired length
        f = PchipInterpolator(t, signal, extrapolate=True)
        t_output = np.linspace(0, 1, num=num)
        signal_output = f(t_output)

        return signal_output, t_output * period  # Returns the signal and the time axis

    def gen_synthetic_signal(
        self,
        period=1,
        num=100,
        sigma=None,
        notch_sharp=None,
        return_time=False,
        **kwargs,
    ):
        """Generates a synthetic aorta inflow signal

        Args:
            period (float, optional) : Duration of the period (s). Defaults to 1.
            num (int, optional) : Number of time steps.
            sigma (float, optional) : Standard deviation for Gaussian kernel applied to pulse
                after pulse peak. If None, will use the attribute self.sigma.
                Defaults to None.
            notch_sharp (float, optional) : Notch sharpening coefficient.
                If None, will use the attribute self.notch_sharp.
                Defaults to None.
            return_time (bool, optional) : If True, returns the time axis. Defaults to False
            **kwargs passed to self.gen_synthetic_fit()

        Returns:
            signal (ndarray) : 1D transient heart outlet flow signal.
        """

        # Generates a fit
        fit = self.gen_synthetic_fit(hr=60 / period, **kwargs)

        # Gets a signal from a fit
        signal, t = self.get_synthetic_signal(
            fit, period=period, num=num, sigma=sigma, notch_sharp=notch_sharp
        )
        if return_time:
            return signal, t
        return signal


def heart_fit(data, t, num_pulse_coefs=20, tol=1e-2):
    """Fits coefficients to a heart signal

    Args:
        data (ndarray) : 1D transient signal.
        t (ndarray) : Time axis.
        num_pulse_coefs (int, optional) : Number of Fourier series coefficients to fit to the
            signal pulse.
            Defaults to 10.
        tol (float, optional) : Signal values bellow this magnitude are assumed to be zero.

    Returns:
        fit (dict) : A dictionary consisting of:
            {
                "delay" : delay_before_start_of_pulse,
                "pulse" : [pulse_duration, pulse_fitted_fourier_coefficients],
            }

    """
    # Delay
    delay_end = np.argmax(np.abs(data) >= tol)
    delay_dur = t[delay_end]

    # Pulse
    pulse_end = data.size - np.argmax(np.flip(np.abs(data)) >= tol)
    pulse_dur = t[pulse_end] - t[delay_end]
    pulse_coefs = haffso.basis.get_fourier_fit(
        data[delay_end:pulse_end], max_coefs=num_pulse_coefs
    )

    fit = {
        "delay": delay_dur,
        "pulse": [pulse_dur, pulse_coefs],
    }
    return fit


def heart_signal_from_fit(fit_dict, t, sigma=0, notch_sharp=None, tol=1e-2):
    """Gets a heart signal from a fit

    Args:
        fit_dict (dict) : A dictionary containing:
            {
                "delay" : delay_before_start_of_pulse,
                "pulse" : [pulse_duration, pulse_fitted_fourier_coefficients],
            }
        t (ndarray) : Time axis.
        sigma (float, optional) : Standard deviation of Gaussian filter kernel applied to the
            post peak pulse. Defaults to 0.
        notch_sharp (float, optional) : Sharpens the notch by applying:
            notch_sharp * sin([0, ..., pi]) in the region of the notch.
            If None, does not sharpen notch.
            Defaults to None.
        tol (float, optional) : Flow values below this magnitude are taken to be zero.

    Returns:
        signal (ndarray) : A 1D transient heart flow signal.
    """

    # Unpacks fit coefficients and gets end points of each section
    delay_dur = fit_dict["delay"]
    [pulse_dur, pulse_coefs] = fit_dict["pulse"]

    delay_end = np.argmin(np.abs(t - delay_dur))
    pulse_end = np.argmin(np.abs(t - (delay_dur + pulse_dur)))

    # Intialises the signal
    signal = np.zeros(t.size)

    # Adds the pulse
    signal[delay_end:pulse_end] = haffso.basis.fourier(
        pulse_coefs, t[delay_end:pulse_end]
    )

    # Smooths the pulse decline
    pulse_peak = np.argmax(signal[delay_end:pulse_end])
    signal[pulse_peak:pulse_end] = scipy.ndimage.gaussian_filter(
        signal[pulse_peak:pulse_end],
        sigma=sigma,
    )

    # Removes a potential pre-pulse notch
    signal[delay_end] = signal[delay_end + 1] / 2
    signal[:delay_end] = 0

    # Sharpens the notch
    notch_start = delay_end + 2 + np.argmin(np.abs(signal[delay_end + 2 : pulse_end]))
    if notch_sharp is not None:
        sharpen_fn = notch_sharp * np.sin(
            np.linspace(0, np.pi, num=pulse_end - notch_start)
        )
        signal[notch_start:pulse_end] *= sharpen_fn

    # Smooths the transition between pulse and notch
    signal[notch_start - 1 : notch_start + 2] = scipy.ndimage.gaussian_filter(
        signal[notch_start - 1 : notch_start + 2], sigma=1
    )

    return signal


def gen_inflow(delay_dur, pulse_dur, pulse_coefs, length, period=1, num=100, **kwargs):
    """One shot function to generate heart inflow from fit coefficients

    For heavy use, it is recommend to create an AortaInflow object and
    call gen_synthetic_signal as this function creates an new object
    per call with involves reading in files each time.

    Args:
        delay dur (float) : Delay before start of pulse.
        pulse_dur (float) : Duration of pulse.
        pulse_coefs (ndarray) : Values for fitted pulse Fourier coefficients.
        length (int) : Length of Fourier Series vector.
        period (float, optional) : Duration of the period (s). Defaults to 1.
        num (int, optional) : Number of time steps. Defaults to 100.
        **sigma (float, optional) : Standard deviation for Gaussian kernel applied to pulse
            after pulse peak. If None, will use the attribute self.sigma.
            Defaults to None.
        **notch_sharp (float, optional) : Notch sharpening coefficient.
            If None, will use the attribute self.notch_sharp.
            Defaults to None.


    Returns:
        inflow (ndarray) : Inflow over one cardiac cycle.
        t (ndarray) : Time axis for the inflow parameter.
    """

    aorta_inflow = AortaInflow(num_coefs=len(pulse_coefs))
    fit = {
        "delay": delay_dur,
        "pulse": [pulse_dur, pulse_coefs],
        "length": length,
    }
    (
        inflow,
        t,
    ) = aorta_inflow.get_synthetic_signal(fit, period=period, num=num, **kwargs)
    return (inflow, t)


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
