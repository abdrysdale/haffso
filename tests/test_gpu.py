"""Tests the availability of the gpu exposed to torch"""

#! /usr/bin/env python

# Python imports
import os

# Module imports
import torch
from loguru import logger


def main():
    """Prints some key stats about the GPU

    No assertions as GPU may not be available on all host devices

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    logger.info(
        "General stats:\n"
        f"Device query: {os.system('__nvcc_device_query')}\n"
        f"Pytorch version: {torch.__version__}\n"
        f"Torch built against cuda version {torch.version.cuda}\n"
        f"Cuda available? {torch.cuda.is_available()}\n"
        f"Cuda initialised? {torch.cuda.is_initialized()}\n"
    )
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        logger.info(
            "Specific stats:\n"
            f"Current device: {device} ({torch.cuda.get_device_name(device)})\n"
            f"Number of devices: {torch.cuda.device_count()}\n"
            f"Device properties: {torch.cuda.get_device_properties(device)}\n"
        )

    return True


if __name__ == "__main__":
    main()
