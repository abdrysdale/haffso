"""Testing for haffso.nn.train module"""

#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
import torch
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_PATH)
import haffso
from haffso.nn import train
from haffso.nn import loss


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
    combinations = haffso.nn.train.get_combinations(params)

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

    # Deletes paths if necessary
    if os.path.exists(db_path):
        os.remove(db_path)
    if os.path.exists(running_loss_path):
        os.remove(running_loss_path)

    # Defines training parameters
    input_size = 20
    output_size = 1
    dset_size = 10
    epochs = 7
    more_epochs = 3  # Trains for N more epochs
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
        "model_saved": "INTEGER",
    }
    stats_db = haffso.nn.evaluate.StatsDB(
        db_path, table_name=model_name, table_dict=table_dict
    )
    model_dict = {
        "input_size": input_size,
        "output_size": output_size,
    }

    query_dict = {
        "model_path": model_path,
        "dset_size": dset_size,
        "input_size": input_size,
        "output_size": output_size,
        "epochs": epochs,
        "loss": loss.__name__,
        "optim": optim.__name__,
        "learning_rate": learning_rate,
        "running_loss": running_loss_path,
        "model_saved": True,
    }

    model, stats, _ = haffso.nn.load.model_from_database(
        stats_db,
        model_dict,
        query_dict,
        sort_by="epochs",
        model_class=TestNetwork,
    )
    _ = stats_db.add(stats)

    # Should be equal as this is a new model
    assert epochs - stats["epochs"] == 0

    # Trains and saves the model
    model, return_epochs, _ = haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=loss(),
        learning_rate=learning_rate,
        epochs=epochs,
        tol=0,
        optim=optim,
        loss_path=running_loss_path,
    )
    torch.save(model.state_dict(), model_path)

    # Gets the old loss
    running_loss_old = np.loadtxt(running_loss_path, delimiter=",")

    # Retrains network
    stats_db = haffso.nn.evaluate.StatsDB(
        db_path, table_name=model_name, table_dict=table_dict
    )
    model, stats, _ = haffso.nn.load.model_from_database(
        stats_db,
        model_dict,
        query_dict,
        sort_by="epochs",
        model_class=TestNetwork,
    )
    stats["epochs"] = epochs + more_epochs
    stats.pop("rowid", None)
    rowid = stats_db.add(stats)
    model, return_epochs, _ = haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=loss(),
        learning_rate=learning_rate,
        epochs=more_epochs,
        tol=0,
        optim=optim,
        loss_path=running_loss_path,
    )

    # Gets the new loss
    running_loss_new = np.loadtxt(running_loss_path, delimiter=",")

    # Checks new loss is a continuation of the old
    assert np.all(running_loss_old == running_loss_new[:epochs])

    # Tests the AdamABEL optimiser
    _ = haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=loss(),
        learning_rate=learning_rate,
        epochs=more_epochs,
        tol=0,
        optim=haffso.nn.loss.AdamABEL,
        loss_path=running_loss_path,
    )


def test_AdamABEL():
    d_size, in_size, out_size = (100, 10, 1)
    model = TestNetwork(in_size, out_size)
    dset = TestDataset(d_size, in_size, out_size)
    dataloader = torch.utils.data.DataLoader(
        dset, batch_size=d_size, shuffle=False, num_workers=1
    )
    criterion = torch.nn.MSELoss
    optim = loss.AdamABEL

    model, _, optim = haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=criterion(),
        lr=1e-3,
        epochs=3,
        tol=0,
        optim=optim,
    )

    optim_sd = optim.state_dict()

    _ = haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=criterion(),
        lr=1e-3,
        epochs=3,
        tol=0,
        optim=loss.AdamABEL,
        optim_state_dict=optim_sd,
    )


if __name__ == "__main__":
    logger.debug("Testing neural network training...")
    test_AdamABEL()
    test_combinations()
    test_model_loading()
    logger.info("Neural network training passed!")
