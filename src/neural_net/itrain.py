#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python Imports
import os

# Module imports
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from torch import nn
import tqdm
import h5py
import toml
from loguru import logger


class Dataset(torch.utils.data.Dataset):
    """Loads in point wise pressure/flow values."""

    def __init__(
        self,
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        use_pressure=True,
        model_params_file="model_params.toml",
        mesh_file="mesh.csv",
        solutions_file="solution.hdf5",
        variable_cols=[
            ["Initial radius (cm)", "Initial radius STDEV (cm)"],
            ["Final radius (cm)", "Final radius STDEV (cm)"],
        ],
        var_mean=None,
        var_stdev=None,
        fields=None,
    ):
        """
        Args:
            patient_dir_list (list) : A list of the patient directories in the dataset.
            global_model_params_path (str) : Path to the global model parameters file - used
                for mean normalisation and feature scaling.
            global_mesh_path (str) : Path to the global mesh file - used for mean normalisation
                and feature scaling.
            use_pressure (bool) : If true, loads pressure values, else loads flow values.
                Defaults to True.
            model_params_file (str) : The filename of the patient model parameters toml file in
                the patient directory.
                Defaults to "model_params_file".
            mesh_file (str) : The filename of the patient mesh csv file in the patient
                directory.
                Defaults to "mesh.csv".
            solutions_file (str) : The filename of the patient solutions hdf5 file in the patient
                directory.
                Defaults to "solution.hdf5".
            variable_cols (list, optional) : A list of the variable columns.
                List is expect to be a list of lists. That is, each item in
                variable_cols is expected to have the format:
                    [mean_col_index, stdev_col_index].
                Index can either be int or string.
                Defaults to
                [
                    ["Initial radius (cm)", "Initial radius STDEV (cm)"],
                    ["Final radius (cm)", "Final radius STDEV (cm)"],
                ]
            var_mean (float, optional) : The mean for the variable output.
                If None, will calculate the mean from the first patient.
                Defaults to None.
            var_stdev (float, optional) : The standard deviation for the variable output.
                If None, will calculate the standard deviation from the first patient.
                Defaults to None.
            fields (list, optional) : List of model parameter fields to include 
                as an output.
                If None, then includes all fields.
                Defaults to None.
        """

        # Assigns class parameters
        self.patient_dir_list = patient_dir_list
        self.global_model_params_path = global_model_params_path
        self.global_mesh_path = global_mesh_path
        self.use_pressure = use_pressure
        self.toml_file = model_params_file
        self.mesh_file = mesh_file
        self.soln_file = solutions_file
        self.variable_cols = np.array(variable_cols)
        if not isinstance(fields, type(list)) and not isinstance(fields, type(None)):
            fields = [fields]
        self.fields = fields

        # Loads in model and mesh parameters
        # Gets mean and stdev
        self.mp_dist = self.get_distribution_from_toml(
            global_model_params_path, get_headers=True
        )
        self.mesh_dist = self.get_distribution_from_excel(
            global_mesh_path, variable_cols
        )

        # Sets whether to predict pressure or flow and the accompanying vessel
        # boundary positions
        self.var, v_bound = (
            ("P", "global_elems") if use_pressure else ("Q", "global_nodes")
        )

        # Loads in shapes for all patients
        self.no_samples_per_patient = np.zeros(len(patient_dir_list), dtype=int)
        patient_soln_file = os.path.join(patient_dir_list[0], solutions_file)
        with h5py.File(patient_soln_file, mode="r") as f:
            # Gets the mean and stdev for the first patient
            self.var_mean = var_mean if var_mean else np.mean(f[self.var])
            self.var_stdev = var_stdev if var_stdev else np.std(f[self.var])

        self.no_patients = len(patient_dir_list)

        # TODO:Saves the headers for later interpretation
        self.headers = self.get_headers()

    def __len__(self):
        return self.no_patients

    def __getitem__(self, idx):

        # Loads patient parameters from file
        soln_file = os.path.join(self.patient_dir_list[idx], self.soln_file)

        with h5py.File(soln_file, mode="r") as f:
            p_input = np.array(f[self.var])

        # Mean normalises and feature scales
        p_input -= self.var_mean
        p_input /= self.var_stdev

        # Reshape to have a channel
        p_input = p_input[None, : , :]

        # Gets the outputs
        toml_file = os.path.join(self.patient_dir_list[idx], self.toml_file)

        # Gets the relevant fields
        if isinstance(self.fields, type(None)):
            p_output = self.get_distribution_from_toml(toml_file)[:, 0]
            p_output -= self.mp_dist[:, 0]
            p_output /= self.mp_dist[:, 1]

        else:
            mp_output = toml.load(toml_file)
            p_output = np.array([mp_output[field] for field in self.fields])
            field_pos = np.array(
                    [i for i, val in enumerate(mp_output) if val in self.fields]
            )
            p_output -= self.mp_dist[field_pos, 0]
            p_output /= self.mp_dist[field_pos, 1]

        return p_input, p_output

    def get_distribution_from_toml(self, toml_file, get_headers=False):
        """Gets mean and standard deviation form the global model parameters toml file.

        Args:
            toml_file (str) : Path to the toml file.
            get_headers (bool) : Whether to get the distribution headers.

        Returns:
            dist_array (ndarray) : An array where each column is a [mean, stdev] pair and
                for a given key.
        """

        dist_dict = toml.load(toml_file)
        dist_list = []

        if get_headers:
            dist_headers = []

        for key in dist_dict:
            value = dist_dict[key]

            # Checks if the value is a variable
            if isinstance(value, list):
                if len(value) == 2:
                    dist_list.append(value)
                    if get_headers:
                        dist_headers.append(key)

                elif len(value) == 1:
                    # stdev could be any number as mean will be zero
                    dist_list.append([value, 1])
                    if get_headers:
                        dist_headers.append(key)

                # Assumes value is list of lists
                else:
                    for i, item in enumerate(value):
                        if isinstance(item, list):
                            if len(item) == 2:
                                dist_list.append(item)
                            elif len(item) == 1:
                                dist_list.append([item, 1])

                            else:
                                logger.critical(
                                    f"{key} has value {value}\n"
                                    f"Expected size of 1 or 2 but got {len(value)}\n"
                                )
                                raise NotImplementedError
                        else:
                            dist_list.append([item, 1])

                        if get_headers:
                            dist_headers.append(f"{key}_{i}")
            else:
                dist_list.append([value, 1])
                if get_headers:
                    dist_headers.append(key)

        if get_headers:
            self.mp_headers = np.array(dist_headers)
        return np.array(dist_list)

    def get_distribution_from_excel(self, mesh_file, variable_cols, sheet=0):
        """Gets a distribution of means and standard deviations from an excel file.

        Args:
            mesh_file (str) : Path to the global mesh file.
            variable_cols (list) : A list of the variable columns where each item is of the format
                [mean column name, associated standard deviation column name].
            sheet (int) : Index of the mesh data in the excel file.
                Defaults to 0.
        Returns:
            dist_array (ndarray) : An array where each column is a [mean, stdev] pair and
                for a given feature.
        """

        if mesh_file.split(".")[-1] == "csv":
            mesh = pd.read_csv(mesh_file)
        else:
            mesh = pd.read_excel(mesh_file, sheet_name=sheet)

        v_indexes = np.array(mesh.index)

        # Assumes list elements are all of the same size/length
        dist_array = np.zeros(
            (len(variable_cols), v_indexes.size, np.size(variable_cols[0]))
        )

        for i in range(len(variable_cols)):
            dist_array[i, :, :] = np.array(mesh[variable_cols[i]]).reshape(
                (dist_array.shape[1], dist_array.shape[2]),
                order="C",
            )
        dist_array = dist_array.reshape(
            (int(len(variable_cols) * v_indexes.size), np.size(variable_cols[0])),
            order="C",
        )

        self.vessel_indexes = v_indexes

        return dist_array

    def get_mesh_headers(self, column_headers, vessel_indexes):
        """Gets the mesh headers.

        Args:
            column_headers (ndarray) : Numpy array of the column headers.
            vessel_indexes (ndarray) : Numpy array of the vessel_indexes.

        Returns:
            mesh_headers (ndarray) : Headers for mesh file
        """

        mesh_headers = []
        for header in column_headers:
            for idx in vessel_indexes:
                mesh_headers.append(f"{header}_v{str(idx)}")

        return np.array(mesh_headers)

    def get_headers(self):
        """Gets the input headers"""

        mesh_headers = self.get_mesh_headers(
            self.variable_cols[:, 0], self.vessel_indexes
        )
        headers = np.concatenate(
            (
                self.mp_headers,
                mesh_headers,
                np.array(["x"]),
                np.array(["t"]),
            )
        )

        return headers

    def to_hdf5(self, filename, save_attrs=None):
        """Saves dataset attributes to a hdf5 file

        Saves the following features to a hdf5 file:
            - patient_dir_list
            - global_model_params_path
            - global_mesh_path
            - use_pressure
            - toml_file
            - mesh_file
            - soln_file
            - variable_cols
            - headers
            - var_mean
            - var_stdev
            - vessels
            - vessel_x_pos

        Args
            filename (str) : Path of the hdf5 file to save.
            save_attrs (list) : A list of attributes to save.
                If None, loads the default save attributes.
                Defaults to None.

        Returns:
            return value (bool) : True if successful, False otherwise.
        """

        if not np.any(save_attrs):  # Sets default save attributes
            save_attrs = [
                "patient_dir_list",
                "global_model_params_path",
                "global_mesh_path",
                "use_pressure",
                "toml_file",
                "mesh_file",
                "soln_file",
                "variable_cols",
                "headers",
                "var_mean",
                "var_stdev",
                "fields", 
            ]

        with h5py.File(filename, "w") as f:
            for key in save_attrs:
                data = self.__dict__[key]
                if isinstance(data, np.ndarray):
                    if np.any([isinstance(i, np.unicode) for i in data.flatten()]):
                        data = np.char.encode(data, "utf-8")
                elif isinstance(data, type(None)):
                    data = False

                f.create_dataset(key, data=data)

        return True

    def from_hdf5(self, filename, patient_dir_list=None):
        """Loads in dataset from a previous hdf5 file

        Args:
            filename (str) : Path to the hdf5 file.
            patient_dir_list (list) : A list of patient directories to load.
                If None, will load the directories used by saved dataset.
                Defaults to None.

        Returns:
            return value (bool) : True if successful, False otherwise.
        """

        with h5py.File(filename, mode="r") as f:
            if isinstance(patient_dir_list, type(None)):
                patient_dir_list = np.char.decode(f["patient_dir_list"][()])
            global_model_params_path = str(
                np.char.decode(f["global_model_params_path"][()])
            )
            global_mesh_path = str(np.char.decode(f["global_mesh_path"][()]))

            use_pressure = f["use_pressure"][()]
            toml_file = str(np.char.decode(f["toml_file"][()]))
            mesh_file = str(np.char.decode(f["mesh_file"][()]))
            soln_file = str(np.char.decode(f["soln_file"][()]))

            variable_cols = np.char.decode(f["variable_cols"][()])

            var_mean = f["var_mean"][()]
            var_stdev = f["var_stdev"][()]
            vessels = f["vessels"][()]
            vessels = None if np.all(vessels == False) else vessels
            vessel_x_pos = f["vessel_x_pos"][()]
            vessel_x_pos = None if np.all(vessel_x_pos == False) else vessel_x_pos

        self.__init__(
            patient_dir_list,
            global_model_params_path,
            global_mesh_path,
            use_pressure=use_pressure,
            model_params_file=toml_file,
            mesh_file=mesh_file,
            solutions_file=soln_file,
            variable_cols=variable_cols,
            var_mean=var_mean,
            var_stdev=var_stdev,
            vessels=vessels,
            vessel_x_pos=vessel_x_pos,
        )

        return True


class Block(nn.Module):
    """ Class for individual blocks that contain perform relu(conv2(relu(conv1(x))))
    """
    def __init__(self, in_ch, out_ch, kernel_size=3):
        """
        Args:
            in_ch (int) : Number of input channels.
            out_ch (int) : Output number of channels
            kernel_size (int, optional) : Size of the kernel.
                Defaults to 3. 
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=kernel_size)

    def forward(self, x):
        return self.relu(self.conv2(self.relu(self.conv1(x))))

class Encoder(nn.Module):
    def __init__(self, chs=(3, 64, 128, 256, 512, 1024), kernel_size=3):
        """ Encoder module

        Args:
            chs (tuple, optional) : List of channels sizes in encoder.
                Defaults to (3, 64, 128, 265, 512, 1024).
            kernel_size (int, optional) : Size of the kernel.
                Defaults to 3. 
        """
        super().__init__()
        self.enc_blocks = nn.ModuleList(
                [Block(chs[i], chs[i+1], kernel_size) for i in range(len(chs)-1)]
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        ftrs = []
        for block in self.enc_blocks:
            x = block(x)
            ftrs.append(x)
            x = self.pool(x)
        return ftrs

class NeuralNet(nn.Module):
    def __init__(self, 
            in_dims, no_outputs=1, chs=(3, 64, 128, 256, 512, 1024), kernel_size=3
        ):
        """ Neural Network that includes encoder plus a fully connected layer

        Args:
            in_dims (list) : The input dimensions of the data passed to the NeuralNet.
            no_outputs (int, optional) : The number of outputs.
                Defaults to 1.
            chs (tuple, optional) : List of channels sizes in encoder.
                Defaults to (3, 64, 128, 265, 512, 1024).
            kernel_size (int, optional) : Size of the kernel.
                Defaults to 3. 
        """
        super().__init__()
        self.encoder = Encoder(chs=chs, kernel_size=kernel_size)
        self.flatten = nn.Flatten()
        self.relu = nn.ReLU()

        # Gets the size of the final encoded input
        in_features = np.prod(
                self.encoder(torch.randn(1, 1, in_dims[0], in_dims[1]))[-1].shape
        )
        self.linear = nn.Linear(in_features, no_outputs)

    def forward(self, x):
        x = self.encoder(x)[-1]
        x = self.linear(self.flatten(self.relu(x)))
        return x


def train_model(
    patient_dir_list,
    global_model_params_path,
    global_mesh_path,
    **kwargs,
):
    """Trains the neural network model

    Args:
        patient_dir_list (list) : A list of the patient directories in the dataset.
        global_model_params_path (str) : Path to the global model parameters file - used
            for mean normalisation and feature scaling.
        global_mesh_path (str) : Path to the global mesh file - used for mean normalisation
            and feature scaling.
        criterion (torch loss object, optional) : The loss criterion.
            Defaults to torch.nn.CrossEntropyLoss()
        lr (float, optional) : The learning rate. Defaults to 0.01
        epochs (int, optional) : The number of epochs to train the model.
            Defaults to 100,000.
        hidden_size (int, optional) : Number of neurons in each hidden layer. Defaults to 36.
        hidden_layers (int, optional) : Number of hidden layers. Defaults to 3.
        p (float, optional) : The dropout probability for each hidden layer.
        tol (float, optional) : Tolerance for minimum loss function. Defaults to 1e-4.
        batch_size (int, optional) : Batch size passed into DataLoader.
            Defaults to 64.
        shuffle (bool, optional) : Whether to shuffle the dataset between epochs.
            Defaults to True.
        num_workers (int, optional) : Number of processes to generate batches in parallel.
            Defaults to 6.
        vessels (list, optional) : A list of vessels indexes to include in the dataset.
            If None, then uses all vessels.
            Defaults to None.
        vessel_x_pos (float) : Only gets x at a specific point along each vessel.
            If None, then gets the entirety of the vessel.
            Defaults to None.
        patients_in_RAM (int, optional) : Number of patients to store in RAM
            Defaults to 10.
    Returns:
        model (torch nn model) : the final trained model.
    """

    # Sets default kwargs
    fields = kwargs.get("fields", None)
    channels = kwargs.get("channels", (1, 2, 4, 8, 16))
    kernel_size = kwargs.get("kernel_size", (1, 6))
    criterion = kwargs.get("criterion",nn.MSELoss())
    lr = kwargs.get("lr",0.01)
    epochs = kwargs.get("epochs",100000)
    tol = kwargs.get("tol",1e-4)
    batch_size = kwargs.get("batch_size",64)
    shuffle = kwargs.get("shuffle",True)
    num_workers = kwargs.get("num_workers",6)

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Loads in data
    dset = Dataset(
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        fields=fields,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    # Transfers the model to the device
    # Initialises the neural network
    model = NeuralNet(
        dset[0][0].shape[1:],
        no_outputs=1,
        chs=channels,
        kernel_size=kernel_size,
    ).to(device)

    # Initialises optimiser
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr)

    # Sets up epoch output
    loss = 0
    running_loss = 0
    with open("loss.log", "w") as file:
        pass
    loss_log = open("loss.log", "a", buffering=1)

    print("Training model...")
    t = tqdm.trange(epochs, desc=f"Calculating loss...")
    for epoch in t:
        for i, (X, Y) in enumerate(dataloader):

            # Transfers to device (hopefully GPU)
            local_batch = X.float().to(device)
            local_labels = Y.float().to(device)

            # Model computations
            optimiser.zero_grad()
            output = model(local_batch)
            loss = criterion(output, local_labels)
            loss.backward()
            optimiser.step()

            running_loss += np.abs(loss.item() / local_labels.mean().cpu())

        # Displays loss
        loss = running_loss / len(dataloader)
        t.set_description(f"Loss: {100 * loss:.4}%")
        t.refresh()
        running_loss = 0
        loss_log.write(f"{loss.numpy()}\n")
        if loss < tol and epoch:  # Breaks if within tolerance
            break

    loss_log.close()
    print(f"Finished training with loss: {loss}")

    return model, dset, epoch + 1


# Function for testing the model
def test_model(
    model,
    dset_train,
    patient_dir_list,
    global_model_params_path,
    global_mesh_path,
    **kwargs,
):
    """Function for testing the model

    Args:
        model (torch nn model) : Trained torch nn model
        dset (torch custom dataset object) : A dataset object that was used to train the data.
        patient_dir_list (list) : A list of the patient directories in the dataset.
        global_model_params_path (str) : Path to the global model parameters file - used
            for mean normalisation and feature scaling.
        global_mesh_path (str) : Path to the global mesh file - used for mean normalisation
            and feature scaling.
        criterion (torch loss object, optional) : The loss criterion.
            Defaults to torch.nn.CrossEntropyLoss()
        vessels (list, optional) : A list of vessels indexes to include in the dataset.
            If None, then uses all vessels.
            Defaults to None.
        vessel_x_pos (float) : Only gets x at a specific point along each vessel.
            If None, then gets the entirety of the vessel.
            Defaults to None.

    Returns:
        test_score (float) : Test score for the test examples
    """
    logger.debug(f"Testing model...")

    # Gets the default arguments
    fields = kwargs.get("fields", None)
    criterion = kwargs.get("criterion",nn.MSELoss())
    batch_size = kwargs.get("batch_size",64)
    shuffle = kwargs.get("shuffle",True)
    num_workers = kwargs.get("num_workers",6)

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Loads in data
    dset = Dataset(
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        var_mean=dset_train.var_mean,
        var_stdev=dset_train.var_stdev,
        fields=fields, 
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    scores = []
    with torch.no_grad():
        for i, (X, Y) in enumerate(dataloader):

            # Transfers to device (hopefully GPU)
            local_batch = X.float().to(device)
            local_labels = Y.float().to(device)

            outputs = model(local_batch)
            loss = criterion(outputs, local_labels)
            score = np.abs(loss.item() / local_labels.mean().cpu())
            scores.append(score)

    final_score = np.mean(scores)

    logger.info(f"Model accuracy: {100 * final_score:.4f}%")
    return final_score
