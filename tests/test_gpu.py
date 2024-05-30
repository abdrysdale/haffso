"""Tests the availability of the gpu exposed to torch"""

#! /usr/bin/env python

# Python imports
import logging

# Module imports
import torch

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


def main():
    """Prints some key stats about the GPU

    No assertions as GPU may not be available on all host devices

    Returns:
        return value (bool) : True if successful.
    """

    logger.info(
        "General stats:\n"
        f"Pytorch version: {torch.__version__}\n"
        f"Torch built against CUDA version {torch.version.cuda}\n"
        f"CUDA available? {torch.cuda.is_available()}\n"
    )
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        logger.info(
            "Specific stats:\n"
            f"CUDA initialised? {torch.cuda.is_initialized()}\n"
            f"Current device: {device} ({torch.cuda.get_device_name(device)})\n"
            f"Number of devices: {torch.cuda.device_count()}\n"
            f"Device properties: {torch.cuda.get_device_properties(device)}\n"
        )
    else:
        logger.info(
            "CUDA doesn't seem to be available on the container.\n"
            "If you think it should be, try running the following command on the host system:\n"
            "__nvcc_device_query\n"
        )

    return True


if __name__ == "__main__":
    main()
