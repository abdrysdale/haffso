"""Testing for haffso.nn.train module"""
#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import torch
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_PATH)
import haffso
from haffso.nn import train


class TestNetwork(torch.nn.Module):
    def __init__(self, input_size, output_size, **kwargs):
        super().__init__()
        self.network = torch.nn.Linear(input_size, output_size)

    def forward(self, inputs):
        return self.network(inputs)


class TestDataset(torch.utils.data.Dataset):
    def __init__(self, dset_size, input_size, output_size):
        self.dset_size = dset_size
        self.inputs = torch.rand((dset_size, input_size))
        self.outputs = torch.rand((dset_size, output_size))

    def __len__(self):
        return self.dset_size

    def __getitem__(self, idx):
        return self.inputs[idx, :], self.outputs[idx, :]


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


def test_model_loading():
    """Tests the model loading feature"""

    # Defines paths
    model_name = "test_model"
    model_dir_path = "tests/test_data/model_loading/"
    model_path = os.path.join(model_dir_path, "model.pth")
    db_path = os.path.join(model_dir_path, "database.sqlite3")
    running_loss_path = os.path.join(model_dir_path, "running_loss.csv")

    # Defines training parameters
    input_size = 20
    output_size = 1
    dset_size = 10
    epochs = 7
    learning_rate = 1e-2

    # Creates a model, training data, loss and optimiser
    dset = TestDataset(dset_size, input_size, output_size)
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=len(dset),
        shuffle=False,
        num_workers=1,
    )
    loss = torch.nn.MSELoss
    optim = torch.optim.AdamW

    # Creates a stats database table dictionary
    table_dict = {
        "rowid": "INTEGER UNIQUE",
        "model_path": "TEXT",
        "dset_size": "INTEGER",
        "input_size": "INTEGER",
        "output_size": "INTEGER",
        "epochs": "INTEGER",
        "loss": "TEXT",
        "optim": "TEXT",
        "learning_rate": "REAL",
        "running_loss": "TEXT",
    }
    if os.path.exists(db_path):
        os.remove(db_path)
    stats_db = haffso.nn.evaluate.StatsDB(
        db_path, table_name=model_name, table_dict=table_dict
    )
    stats = {
        "model_path": model_path,
        "dset_size": dset_size,
        "input_size": input_size,
        "output_size": output_size,
        "epochs": epochs,
        "loss": loss.__name__,
        "optim": optim.__name__,
        "learning_rate": learning_rate,
        "running_loss": running_loss_path,
    }
    query_fields = [
        "dset_size",
        "input_size",
        "output_size",
        "loss",
        "optim",
        "learning_rate",
    ]

    model, stats = haffso.nn.load.model_from_database(
        stats_db,
        stats,
        query_fields,
        sort_by="epochs",
        model_class=TestNetwork,
    )
    rowid = stats_db.add(stats)

    # Should be equal as this is a new model
    assert epochs - stats["epochs"] == 0

    # Trains the model
    model, return_epochs = haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=loss(),
        learning_rate=learning_rate,
        epochs=epochs,
        tol=0,
        optim=optim,
        loss_path=running_loss_path,
    )


if __name__ == "__main__":

    logger.debug("Testing neural network training...")
    test_combinations()
    test_model_loading()
    logger.info("Neural network training passed!")
