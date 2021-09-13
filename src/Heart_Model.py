""" A module containing heart model functions """

#! /usr/bin/env py

# Module imports
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import skimage.filters
from loguru import logger

matplotlib.use("TKAgg")


def smooth_disconuities(
    array,
    disconuity_value=0.5,
    smoothing_range=20,
    derivative_order=3,
    sigma=2.5,
):
    """Smooths disconuinities in a 1D array

    Args:
        array (ndarray) : A 1D array with disconuities.
        disconuity_vale (float, opitonal) : A disconuity is defined as any Nth order gradient which is above the disconuity_value multiplied by the maximum Nth order gradient.
            Naturally, the disconuity_value should take a value between 0 and 1.
            N is define by derivative_order.
            Defaults to 0.5.
        smoothing_range (int, optional) : The range of points to be included in the smoothing centering on the disconuity.
            Defaults to 10.
        derivative_order (int, optional) : The order of the derivative used to find disconuities.
            Defaults to 3.
        sigma (float, optional) : The gaussian smoothing sigma.
            Defaults to 2.5.
    Returns:
        smoothed_array (ndarray) : The 1D array with disconuities smoothed.
    """

    # Gets the position of the disconuities
    # Calculating the 3rd order derivative seems to be enough to get disconuities
    # over just steep slopes.
    # This is very dependent on the function involved and has only been tested on
    # the pseudo sigmoid functions used to generate the left ventricular pressure.
    # The derivative_order order variable is left in for ease of changing this.
    gradient = np.copy(array)
    for i in range(derivative_order):
        gradient = np.abs(np.gradient(gradient, edge_order=1))
    disconuities = np.where(gradient > (disconuity_value * np.max(gradient)))[0]

    # Smooths the disconuities
    smoothed_array = np.copy(array)
    x = int(smoothing_range / 2)
    for i in range(disconuities.size):
        d = disconuities[i]
        smoothed_array[d - x : d + x] = skimage.filters.gaussian(
            array[d - x : d + x],
            sigma=sigma,
        )

    return smoothed_array


def generate_myocardium_pressure(
    time_steps_per_beat=1000,
    no_cycles=1,
    pres_peak=15e4,
    pres_end_diastole=1e4,
    time_const_contract=2e-2,
    time_const_relax=2e-2,
    bpm=60,
    ejection_time=2e-1,
    ejection_start_tol=1e-2,
):
    """Generates pressures using a forward myocardium model.

    Uses a forward-pressure source model of the heart
    ignoring reflects at the valve.

    Args:
        time_steps_per_beat (int, optional) : Number of time steps per beat.
            Defaults to 1000.
        no_cycles (int, optional) : Number of heart beats to simulate.
            Defaults to 1.
        pres_peak (float, optional) : Peak pressure in dynes cm^-2.
            Defaults to 15e4.
        pres_end_diastole (float, optional) : End diastolic pressure in dynes cm^-2.
            Defaults to 1e4.
        time_const_contract (float, optional) : Time constant for contraction slope (1/s).
            Defaults to 2e-2.
        time_const_relax (float, optional) : Time constant for relaxation slope (1/s).
            Defaults to 2e-2.
        bpm (float, optional) : Heart beats per minute.
            Defaults to 60.
        ejection_time (float, option) : Ejection time in seconds.
            Defaults to 2e-1.
        ejection_start_tol (float, optional) : The tolerance of the starting point of the ejection.
            Default is 1e-2.

    Returns:
        pres_ventrical (ndarry) :  A numpy array of the ventricular pressure.
    """

    # Sets up time array
    t = np.linspace(0, 60 / bpm, num=time_steps_per_beat, endpoint=False)

    # Sets internal constants
    a1 = pres_end_diastole - 9.11e-4 * pres_peak
    a2 = pres_peak
    a3 = 7 * time_const_contract
    a4 = time_const_contract

    # Contraction slope
    pres_contract = a1 + (a2 - a1) / (1 + np.exp((a3 - t) / a4))

    # Finds the end point of contraction sigmoid
    # This is half way through the ejection
    pres_diff_contract = np.abs(
        (pres_contract - np.max(pres_contract)) / np.max(pres_contract)
    )
    ejection_start = t[pres_diff_contract < ejection_start_tol][0]
    contract_end = np.argmin(np.abs(t - (ejection_time / 2 + ejection_start)))

    # Relaxation slope
    a3 = 7 * time_const_relax
    a4 = time_const_relax
    pres_relax = a1 + (a2 - a1) / (1 + np.exp((t - a3) / a4))

    # Finds the start point of the contraction sigmoid
    # This is half way through the ejection
    pres_diff_relax = np.abs((pres_relax - np.max(pres_relax)) / np.max(pres_relax))
    ejection_end = t[pres_diff_relax > ejection_start_tol][0]
    relax_start = np.argmin(np.abs(t - (ejection_end - ejection_time / 2)))
    relax_length = np.min([t.size - contract_end, t.size - relax_start])

    # Combines the two sigmoids for total ventricular pressure
    pres_ventrical = np.ones((t.size, no_cycles)) * pres_end_diastole
    pres_ventrical[:contract_end, :] = pres_contract[:contract_end][..., None]
    pres_ventrical[contract_end : contract_end + relax_length, :] = pres_relax[
        relax_start : relax_start + relax_length
    ][..., None]

    # Smooths joins of sigma functions
    pres_ventrical = smooth_disconuities(pres_ventrical.flatten("F"))

    return pres_ventrical
