""" A python script containing logging functions """

# Python imports
import time
import sys

# Module imports
from loguru import logger
import numpy as np
import matplotlib.pyplot as plt

# Sets up a logger
logger.remove()
handle_id = logger.add(
    sys.stderr,
    level="WARNING",
    colorize=True,
    backtrace=True,
    diagnose=True,
)

# A simple debugging decorator
# Code snippet taken from:
# https://realpython.com/inner-functions-what-are-they-good-for/
def debug(func, time_it=False):
    """A function to be used as a debugging decorator

    Args:
        func (function) : The function to be debugged.
        time_it (bool, optional) : Whether to time the function.
            Defaults to False.
    """

    def _debug(*args, **kwargs):

        # Times the function
        if time_it:
            start = time.time()

        # Runs the function and gets the result
        logger.debug(f"Calling {func.__name__}(args: {args}, kwargs: {kwargs}) ...")
        result = func(*args, **kwargs)

        # Gets the run time and logs output
        if time_it:
            end = time.time()
            logger.debug(f"{func.__name__} completed in {end - start}s")
        logger.debug(f"{func.__name__}(args: {args}, kwargs: {kwargs} -> {result}")
        return result

    return _debug


def running_plot(
    filename, save_loc="figures/running_plot.png", x_axis_max=1000, update_interval=10, stop=True,
):
    """Plots the running output of a file

    Args:
        filename (str) : Filename of the stored array data.
        save_loc (str, optional) : The save location of the running plot.
            Defaults to "figures/running_plot.png".
        x_axis_max (float, optional) : Maximum value of the x axis.
            Defaults to 1000.
        update_interval (float, optional): Time interval to update the graph (s).
            Defaults to 10.
        stop (bool, optional) : If True, will stop the function if the log file hasn't changed
            since the last interval.
            Defaults to True.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    logger.info(f"Tracking {filename} and saving to {save_loc}...")

    data_has_changed = True
    prev_data = None
    while data_has_changed:
        data = np.loadtxt(filename)
        plt.plot(data)
        plt.ylim(0, np.max(data))
        plt.xlim(0, x_axis_max)
        plt.savefig(save_loc)
        plt.clf()

        if stop:
            prev_data = np.copy(data)
            data_has_changed = np.all(prev_data == data)

        time.sleep(update_interval)

    return True


if __name__ == "__main__":
    running_plot("loss.log", update_interval=5)
