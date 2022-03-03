"""Tests the availability of the gpu exposed to torch"""

#! /usr/bin/env python

# Module imports
import torch


def main():
    """Prints some key stats about the GPU

    No assertions as GPU may not be available on all host devices

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    print(f"Pytorch version: {torch.__version__}")
    print(f"Cuda available? {torch.cuda.is_available()}")
    print(f"Torch built against cuda version {torch.version.cuda}")

    return True


if __name__ == "__main__":
    main()
