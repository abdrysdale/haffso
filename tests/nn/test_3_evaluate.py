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


def test_statsDB():
    """Tests the StatsDB class"""

    db_path = "tests/test_data/stats.sqlite3"
    table_name = "stats"
    table_dict = {
        "rowid": "INTEGER UNIQUE",
        "model_path": "TEXT",
        "dataset_path": "TEXT",
        "no_patients": "INTEGER",
        "train_score": "REAL",
        "cv_score": "REAL",
        "test_score": "REAL",
    }

    if os.path.exists(db_path):
        os.remove(db_path)

    stats_db = evaluate.StatsDB(db_path, table_name=table_name, table_dict=table_dict)
    stats_dict = {
        "model_path": "tests/test_data/model.pth",
        "dataset_path": "tests/test_data/dset.hdf5",
        "no_patients": 1000,
        "train_score": 1e-3,
        "cv_score": 2e-3,
        "test_score": 3e-3,
    }
    assert stats_db.add(stats_dict)

    another_stats_db = evaluate.StatsDB(
        db_path, table_name=table_name, table_dict=table_dict
    )
    assert another_stats_db.add(stats_dict)

    assert len(another_stats_db.get({"no_patients": 1000})) == 2

    # Checks the loading feature
    stats_db = evaluate.StatsDB(db_path, table_name=table_name)
    result = stats_db.load(1)

    for key in list(stats_dict.keys()):
        assert stats_dict[key] == result[key]


if __name__ == "__main__":
    logger.debug("Testing evaluate functions...")
    test_statsDB()
    test_TrainingStats()
    logger.info("Success!")
