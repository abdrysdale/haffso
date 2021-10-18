#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from src import Main_closed_loop as Closed_Loop


def test_main():

    assert Closed_Loop.main() == True


if __name__ == "__main__":

    logger.info("Testing closed loop pregnancy model - this could take a while...")
    test_main()
    logger.info('"IT\'S WORKING!" - Anakin Skywalker')
