"""Tests the availability of the gpu exposed to torch"""

#! /usr/bin/env python

# Module imports
import torch


def main():

    print(f"Cuda available? {torch.cuda.is_available()}")


if __name__ == "__main__":
    main()
