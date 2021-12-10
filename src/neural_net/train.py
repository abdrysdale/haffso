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
        vessels=None,
        vessel_x_pos=None,
        patients_in_RAM=10,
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
            vessels (list, optional) : A list of vessels indexes to include in the dataset.
                If None, then uses all vessels.
                Defaults to None.
            vessel_x_pos (float, optional) : Only gets x at a specific point along each vessel.
                If None, then gets the entirety of the vessel.
                Defaults to None.
            patients_in_RAM (int, optional) : Number of patients to store in RAM
                Defaults to 10.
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
        self.vessels = vessels
        self.vessel_x_pos = vessel_x_pos
        self.patients_in_RAM = patients_in_RAM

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
        self.t = []
        self.x = []
        self.x_pos = []
        self.no_samples_per_patient = np.zeros(len(patient_dir_list), dtype=int)
        for i, p_dir in enumerate(patient_dir_list):
            patient_soln_file = os.path.join(p_dir, solutions_file)
            with h5py.File(patient_soln_file, mode="r") as f:

                # Gets t and normalise the time axis.
                t = np.array(f["t"][:])
                t -= np.mean(t)
                t /= np.max(t) - np.min(t)
                self.t.append(t)

                # Gets x as continuous vector and then normalise.
                v_pos = np.array(f[v_bound][:])
                v_pos[:, 0] -= 1
                # TODO: Check if mean normalisation negates reproducibility?
                # If vessel x position is specified then just get that point.
                if vessel_x_pos:
                    # Gets vessel_x_pos of each all vessels if vessels is None
                    if isinstance(vessels, type(None)):
                        x = np.arange(v_pos.shape[0]) + vessel_x_pos
                        x_pos = v_pos[:, 0] + (
                            vessel_x_pos * (v_pos[:, 1] - v_pos[:, 0])
                        ).astype(int)
                    else:  # Else just gets a single point of specified vessels
                        x = np.array(vessels) + vessel_x_pos
                        x_pos = v_pos[vessels, 0] + (
                            vessel_x_pos * (v_pos[vessels, 1] - v_pos[vessels, 0])
                        ).astype(int)

                else:  # Else get whole vessel
                    x = np.ones((v_pos[-1, 1])) * (-1)
                    x_pos = np.arange((v_pos[-1, 1]))
                    for j in range(v_pos.shape[0]):
                        # Either gets specific vessels or all vessels
                        if isinstance(vessels, type(None)) or j in vessels:
                            no_v_pos = v_pos[j, 1] - v_pos[j, 0]
                            x[v_pos[j, 0] : v_pos[j, 1]] = (
                                j + np.arange(no_v_pos) / no_v_pos
                            )

                    x_pos = np.delete(x_pos, x < 0)
                    x = np.delete(x, x < 0)

                self.x_pos.append(x_pos)
                x /= v_pos.shape[0]
                x -= 0.5
                self.x.append(x)

                # Gets the total number of pressure or flow points per patient.
                self.no_samples_per_patient[i] = x.size * t.size

                # Gets the mean and stdev for the first patient
                if i == 0:
                    self.var_mean = var_mean if var_mean else np.mean(f[self.var])
                    self.var_stdev = var_stdev if var_stdev else np.std(f[self.var])

        self.no_patients = len(patient_dir_list)

        # TODO:Saves the headers for later interpretation
        self.headers = self.get_headers()

        # Stores previous patient data to avoid high I/O
        self.prev_p_idx = []
        self.prev_inputs = []
        self.prev_p_var = []

    def __len__(self):
        return self.no_samples_per_patient.sum()

    def __getitem__(self, idx):
        # Gets patient, x and t indexes.
        if idx < 0:
            idx = self.__len__() + idx
        culm_spp = np.cumsum(
            self.no_samples_per_patient
        )  # Cumulative samples per patient
        p_idx = np.sum(idx - culm_spp >= 0)
        x_idx = int(
            (idx - culm_spp[p_idx] + self.no_samples_per_patient[p_idx])
            / self.t[p_idx].size
        )
        t_idx = int(
            idx
            - x_idx * self.t[p_idx].size
            - (culm_spp[p_idx] - self.no_samples_per_patient[p_idx])
        )

        # Uses previous patient if possible
        if p_idx in self.prev_p_idx:
            list_idx = self.prev_p_idx.index(p_idx)
            inputs = np.copy(self.prev_inputs[list_idx])
            inputs[-2] = self.x[p_idx][x_idx]
            inputs[-1] = self.t[p_idx][t_idx]
            output = self.prev_p_var[list_idx][x_idx, t_idx]

        # Loads patient parameters from file
        else:
            toml_file = os.path.join(self.patient_dir_list[p_idx], self.toml_file)
            mesh_file = os.path.join(self.patient_dir_list[p_idx], self.mesh_file)
            soln_file = os.path.join(self.patient_dir_list[p_idx], self.soln_file)

            mp_inputs = self.get_distribution_from_toml(toml_file)[:, 0]
            mp_inputs -= self.mp_dist[:, 0]
            mp_inputs /= self.mp_dist[:, 1]

            mesh_inputs = self.get_distribution_from_excel(
                mesh_file, self.variable_cols[:, 0]
            )[:, 0]
            mesh_inputs -= self.mesh_dist[:, 0]
            mesh_inputs /= self.mesh_dist[:, 1]

            inputs = np.concatenate(
                (
                    mp_inputs,
                    mesh_inputs,
                    self.x[p_idx][[x_idx]],
                    self.t[p_idx][[t_idx]],
                )
            )

            with h5py.File(soln_file, mode="r") as f:
                patient_var = np.array(f[self.var])[self.x_pos[p_idx], :]
            output = patient_var[x_idx, t_idx]

            # Pops the list
            if len(self.prev_p_idx) >= self.patients_in_RAM:
                self.prev_p_idx.pop(0)
                self.prev_inputs.pop(0)
                self.prev_p_var.pop(0)

            # Adds to list
            self.prev_p_idx.append(p_idx)
            self.prev_inputs.append(np.copy(inputs))
            self.prev_p_var.append(np.copy(patient_var))

        # Mean normalises and feature scales
        output -= self.var_mean
        output /= self.var_stdev

        return inputs, np.array(output, ndmin=1)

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
                "vessels",
                "vessel_x_pos",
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


class NeuralNetwork(nn.Module):
    """Defines the neural network class

    Attributes:
        in_features (int) : Number of input features.
        out_features (int, optional) : Number of output features.
        hidden_size (int, optional) : Number of nodes per hidden layer.
            If None, linearly decreases hidden layer size from in_features to out_features.
            Defaults to 512.
        hidden_layers (int, optional) : Number of hidden layers.
            Defaults to 5.
        p (float, optional) : Drop out probability applied to each hidden layer.
            Expected values are between 0 (no drop out) and 1 (drops every node).
            Defaults to 0.
    """

    def __init__(
        self, in_features, out_features=1, hidden_size=512, hidden_layers=5, p=0
    ):
        super(NeuralNetwork, self).__init__()
        self.flatten = nn.Flatten()

        if hidden_size:
            # Initial layer
            layers = [nn.Linear(in_features, hidden_size), nn.ReLU()]

            # Hidden layers
            for i in range(hidden_layers):
                layers.append(nn.Linear(hidden_size, hidden_size))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(p=p))

            # Output layer
            layers.append(nn.Linear(hidden_size, out_features))
        else:
            # Initial layer
            layers = [nn.Linear(in_features, in_features), nn.ReLU()]

            layer_diff = int((in_features - out_features) / hidden_layers)
            prev_layer_size = in_features
            for i in range(hidden_layers):
                layer_size = in_features - i * layer_diff
                layers.append(nn.Linear(prev_layer_size, layer_size))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(p=p))
                prev_layer_size = layer_size

            # Output layer
            layers.append(nn.Linear(layer_size, out_features))

        self.linear_relu_stack = nn.Sequential(*layers)

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


def get_patient_dir_list(path_to_dirs, no_patients):
    """Gets a list of patient directories.

    Args:
        path_to_dirs (str) : Path to the directory containing all the patient directories.
        no_patients (int) : Number of patient directories to get.

    Returns:
        dir_list (list) : A list of patient directories.
    """
    dirs = sorted(next(os.walk(path_to_dirs))[1])[:no_patients]
    dir_list = [os.path.join(path_to_dirs, _dir) for _dir in dirs]
    return dir_list


def split_data(total_length, split_frac=None, seed=0):
    """Splits the data (and headers) according to the split fraction

    Args:
        total_length (int) : The total number of indexes for the complete dataset.
        split_frac (ndarray, optional) : A numpy array of the split fractions in the order:
            [training, cross validation, test].
            If None, defaults to [0.8, 0.1, 0.1].
            Defaults to None.
        seed (int) : A seed for the torch random split.
            Defaults to 0.

    Returns
        train_idx (ndarray) : An ndarray of the train indexes.
        cv_idx (ndarray) : An ndarray of the cv indexes.
        test_idx (ndarray) : An ndarray of the test indexes.
    """

    if not np.any(split_frac):
        split_frac = np.array([0.8, 0.1, 0.1])
    else:
        split_frac = np.array(split_frac)

    # Initialises random seed
    torch.manual_seed(seed)

    # Gets the split sizes
    split_sizes = (split_frac * total_length).astype(np.int32)
    split_sizes[2] = total_length - split_sizes[0] - split_sizes[1]

    # Splits the indexes
    rand_perm = torch.randperm(total_length).numpy()
    train_idx = rand_perm[: split_sizes[0]]
    cv_idx = rand_perm[split_sizes[0] : split_sizes[0] + split_sizes[1]]
    test_idx = rand_perm[split_sizes[0] + split_sizes[1] :]

    logger.debug(
        f"Samples in training set {split_sizes[0]}\n"
        f"Samples in cv set {split_sizes[1]}\n"
        f"Samples in test set {split_sizes[2]}\n"
    )

    return np.sort(train_idx), np.sort(cv_idx), np.sort(test_idx)


def train_model(
    patient_dir_list,
    global_model_params_path,
    global_mesh_path,
    criterion=nn.MSELoss(),
    lr=0.01,
    epochs=100000,
    hidden_size=36,
    hidden_layers=3,
    p=0.2,
    tol=1e-4,
    batch_size=64,
    shuffle=True,
    num_workers=6,
    vessels=None,
    vessel_x_pos=None,
    patients_in_RAM=10,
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

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Loads in data
    dset = Dataset(
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        vessels=vessels,
        vessel_x_pos=vessel_x_pos,
        patients_in_RAM=patients_in_RAM,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    # Initialises model
    in_features = dset[0][0].size
    out_features = 1
    logger.debug(
        "Initialising a regression model with {} input features.",
        in_features,
    )
    model = NeuralNetwork(
        in_features=in_features,
        out_features=out_features,
        hidden_size=hidden_size,
        hidden_layers=hidden_layers,
        p=p,
    ).to(device)
    logger.info("Model initialised:\n{}", model)

    # Initialises optimiser
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr)

    # Sets up epoch output
    loss = 0
    running_loss = 0
    f = open("loss.log", "w")
    f.close()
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
    criterion=nn.MSELoss(),
    batch_size=64,
    shuffle=True,
    num_workers=6,
    vessels=None,
    vessel_x_pos=None,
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
        vessels=vessels,
        vessel_x_pos=vessel_x_pos,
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


def save_model_stats(filename, stats):
    """Saves model statistics to a file.

    Args:
        filename (str) : Filename of the csv file to save the stats to
        stats (dict) : A dictionary of the statistics to save.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    new_file = not os.path.exists(filename)

    df = pd.DataFrame(stats, index=[0])
    df.to_csv(filename, mode="a", header=new_file, index=False)

    return True
