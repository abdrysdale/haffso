"""Testing for haffso.nn.train module"""
#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_PATH)
from haffso.nn import train


def test_combinations():

    # Gets the combinations
    params = {"a": [[0, 1], [2, 3]], "b": ["foo", "bar"]}
    state = train.CombinationState(params)
    combinations = state.get_combinations()

    # Hard coded combinations
    correct_combinations = [
        {"a": [0, 1], "b": "foo"},
        {"a": [2, 3], "b": "foo"},
        {"a": [0, 1], "b": "bar"},
        {"a": [2, 3], "b": "bar"},
    ]

    for i in range(len(correct_combinations)):
        assert combinations[i] == correct_combinations[i]


if __name__ == "__main__":

    logger.debug("Testing neural network training...")
    test_combinations()
    logger.info("Neural network training passed!")
