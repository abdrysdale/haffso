"""Tests the availability of the gpu exposed to torch"""

#! /usr/bin/env python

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
        f"Pytorch version: {torch.__version__}\n"
        f"Torch built against cuda version {torch.version.cuda}\n"
        f"Cuda available? {torch.cuda.is_available()}\n"
    )
    if torch.cuda.is_available():
        logger.info(
            f"Number of devices: {torch.cuda.device_count()}\n"
            f"Properties: {torch.cuda.get_device_properties(torch.cuda.current_device())}\n"
        )


if __name__ == "__main__":
    main()
