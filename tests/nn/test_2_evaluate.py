"""Test script for evaluation function"""
#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import pandas as pd
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_PATH)
from haffso.nn import evaluate


def test_TrainingStats():
    """Tests the TrainingStats class"""

    stats_file = "tests/test_data/stats.csv"
    stats = evaluate.TrainingStats(stats_file)
    top = stats.top("CV score", number=1)

    diff = pd.testing.assert_frame_equal(
        top,
        pd.read_csv(stats_file).sort_values("CV score").iloc[:1, :],
    )

    assert isinstance(diff, type(None))
    assert stats.get_top_models("CV score", model_field="model_path")


if __name__ == "__main__":
    logger.debug("Testing evaluate functions...")
    test_TrainingStats()
    logger.info("Success!")
