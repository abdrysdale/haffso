""" A python script containing logging functions """

# Python imports
import time
import sys
import inspect

# Module imports
import numpy as np
from loguru import logger

# Sets up a logger
logger.remove()
handle_id = logger.add(
    sys.stderr,
    level="DEBUG",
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


def inspect_variables(variable_dict):
    """Prints a log output for the list of variables

    Args:
        variable_list (list) : A dictionary of variables to inspect prints the log output of the variables.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    # Gets the name of the function that called the current function
    # Source:
    # https://stackoverflow.com/questions/2654113/how-to-get-the-callers-method-name-in-the-called-method
    current_fame = inspect.currentframe()
    function_name = inspect.getouterframes(current_fame, 2)[1][3]
    log_output = f"{function_name} called with arguments:"

    # Appends variable info to log output
    for variable in variable_dict:
        log_output += f"\n{variable} ({type(variable_dict[variable])})"
        if isinstance(variable_dict[variable], np.ndarray):
            log_output += f":\t {variable_dict[variable].shape}"

    # Prints logs output
    logger.debug(log_output)

    return True
