#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python Imports
import os
import sys
import time
import datetime
import re
import random
import copy
import shutil
import logging
import multiprocessing as mp
import cProfile
import pstats
import tracemalloc

# Module imports
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from torch import nn
import tqdm
import h5py
import hydra
import omegaconf
from omegaconf import DictConfig, OmegaConf

# Local imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
import haffso
from haffso.nn.loss import Wrapper

logger = logging.getLogger(__name__)

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"


class Trainer:
    """A class to handle the neural network training"""

    def __init__(
        self,
        cfg: DictConfig,
        dset_dict=None,
        optim_dict=None,
        criterion_dict=None,
        nn_dict=None,
        activation_dict=None,
        memlog=False,
    ):
        """
        Args:
            cfg (DictConfig) : An omegaconf DictConfig object containing.
            memlog (bool) : Whether to log the memory usage of the trainer.
        """

        logger.debug(f"Starting with config: {OmegaConf.to_yaml(cfg, resolve=True)}")
        self.memlog = memlog

        # Allows manipulation of the cofig whilst preserving a copy of the original config
        self.orig_cfg = copy.deepcopy(cfg)
        OmegaConf.set_struct(cfg, False)

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using {self.device} device")
        if torch.cuda.is_available():
            torch.cuda.init()

        self.cfg = cfg

        # Sets separator
        self.sep = "__"

        # Placeholder attributes
        self.patient_dir_list = []

        # Defines the supported classes/objects
        if dset_dict is None:
            dset_dict = {
                "FourierPressureData": haffso.nn.dataset.FourierPressureData,
                "PointwisePresData": haffso.nn.dataset.PointwisePresData,
                "AutoEncoderDataset": haffso.nn.dataset.AutoEncoderDataset,
                "PointwiseMetaEncoderData": haffso.nn.dataset.PointwiseMetaEncoderData,
                "GraphData": haffso.nn.dataset.GraphData,
                "GraphPressureIndex": haffso.nn.dataset.GraphPressureIndex,
                "GraphPressurePulsatilityIndex": haffso.nn.dataset.GraphPressurePulsatilityIndex,
                "GraphResistivityIndex": haffso.nn.dataset.GraphResistivityIndex,
                "GraphPulsatilityIndex": haffso.nn.dataset.GraphPulsatilityIndex,
            }
        self.dset_dict = dset_dict
        if optim_dict is None:
            optim_dict = {
                "adam": torch.optim.Adam,
                "adamW": torch.optim.AdamW,
                "adamabel": haffso.nn.loss.AdamABEL,
            }
        self.optim_dict = optim_dict
        if criterion_dict is None:
            criterion_dict = {
                "bce": torch.nn.BCELoss,
                "mse": torch.nn.MSELoss,
                "wmse": haffso.nn.loss.WMSELoss,
                "wmse_exp": haffso.nn.loss.WMSELoss_exp,
                "wmse_a0bias": haffso.nn.loss.WMSELoss_a0bias,
                "gae_loss": Wrapper(haffso.nn.loss.gae_loss),
                "vgae_loss": Wrapper(haffso.nn.loss.vgae_loss),
                "vgae_mse_loss": Wrapper(haffso.nn.loss.vgae_mse_loss),
                "vgae_loss_w0.5": Wrapper(haffso.nn.loss.vgae_loss, weight=0.5),
                "vgae_mse_loss_w0.5": Wrapper(haffso.nn.loss.vgae_mse_loss, weight=0.5),
            }
        self.criterion_dict = criterion_dict
        if nn_dict is None:
            nn_dict = {
                "FourierNet": haffso.nn.network.FourierNet,
                "TimeNet": haffso.nn.network.TimeNet,
                "AutoEncoderFC": haffso.nn.network.AutoEncoderFC,
                "MetaNet": haffso.nn.network.MetaNet,
                "CNN1DAutoEncoder": haffso.nn.network.CNN1DAutoEncoderWrapper,
                "VGAE": haffso.nn.network.VGAEWrapper,
                "SparseVGAE": haffso.nn.network.SparseVGAEWrapper,
                "SparseGAE": haffso.nn.network.SparseGAEWrapper,
                "VGAEBinary": haffso.nn.network.VGAEWrapperBinary,
                "SparseVGAEBinary": haffso.nn.network.SparseVGAEWrapperBinary,
                "SparseGAEBinary": haffso.nn.network.SparseGAEWrapperBinary,
                "DGCN": haffso.nn.network.DGCNWrapper,
                "GRESNet": haffso.nn.network.GRESNetWrapper,
            }
        self.nn_dict = nn_dict
        if activation_dict is None:
            activation_dict = {
                "ReLU": torch.nn.ReLU,
                "LeakyReLU": torch.nn.LeakyReLU,
            }
        self.activation_dict = activation_dict

        # Initialises features
        self._init_file()
        if self.memlog:
            dump_mem_usage("pre_train_init_1_file")
        self._init_data()
        if self.memlog:
            dump_mem_usage("pre_train_init_2_data")
        self._init_model()
        if self.memlog:
            dump_mem_usage("pre_train_init_3_model")
        self._init_train()
        if self.memlog:
            dump_mem_usage("pre_train_init_4_train")
        self._init_database()
        if self.memlog:
            dump_mem_usage("pre_train_init_5_database")

    def _init_file(self):
        logger.debug("Initialising file")
        file = self.cfg.file

        # Makes the model_save_dir if needed
        os.makedirs(self.cfg.file.save_dir, exist_ok=True)

        # Gets the save key
        file.save_key = get_key(file.name)

        # Gets the path name for the loss file
        file.running_loss_path = os.path.join(
            file.save_dir, f"{file.save_key}_running_loss.csv"
        )

        # Gets the path name for the dataset and patient lists
        file.data_path = os.path.join(file.save_dir, f"{file.save_key}.hdf5")
        file.train_patients_path = os.path.join(
            file.save_dir, f"{file.save_key}_train_patients.npy"
        )
        file.cv_patients_path = os.path.join(
            file.save_dir, f"{file.save_key}_cv_patients.npy"
        )
        file.test_patients_path = os.path.join(
            file.save_dir, f"{file.save_key}_test_patients.npy"
        )

        file.model_path = os.path.join(file.save_dir, f"{file.save_key}.pth")
        file.model_saved = False

        file.optim_path = os.path.join(file.save_dir, f"{file.save_key}_optim.sd")

        # Whether to pickle the model or save as a state dict
        file.pickle_model = file.get("pickle_model", False)

    def _init_data(self):
        """Initialises the dataloader"""

        logger.debug("Initialising dataloader")
        data = self.cfg.data

        # Gets a list of patient directories
        patient_dir_list = np.array(
            haffso.nn.dataset.get_patient_dir_list(
                data.path,
                data.num_patients,
            )
        )
        self.patient_dir_list = patient_dir_list
        split_indexes = haffso.nn.dataset.split_data(
            len(patient_dir_list),
            split_frac=data.split_frac,
            seed=data.seed,
        )
        self.split_indexes = split_indexes
        if self.memlog:
            dump_mem_usage("pre_train_init_data_split_idxs")

        # Gets the data loader
        logger.debug("Loading dataset ...")
        Dataset = get_from_name(data.class_name, self.dset_dict)
        dset = Dataset(
            patient_dir_list[split_indexes[0]],
            device=self.device,
            **OmegaConf.to_container(data.dset_kwargs, resolve=True),
        )
        logger.debug("Loading dataloader ....")
        if self.memlog:
            dump_mem_usage("pre_train_init_data_dset")

        self.dloader_kwargs = OmegaConf.to_container(data.dloader_kwargs, resolve=True)
        if torch.cuda.is_available():
            self.dloader_kwargs.pop("multiprocessing_context")
            self.dloader_kwargs["num_workers"] = 0
            mp.set_start_method("spawn", force=True)
        logger.debug(f"Dataloader kwargs:\n{self.dloader_kwargs}")

        self.dataloader = torch.utils.data.DataLoader(
            dset,
            **self.dloader_kwargs,
        )
        if self.memlog:
            dump_mem_usage("pre_train_init_data_dloader")

        # Gets key values
        logger.debug("Normalising the inputs and outputs")
        data.num_features = dset.get_input_size()
        data.mid, data.range = [
            item.tolist()
            for item in dset.get_norm_input(num_patients=data.dloader_kwargs.batch_size)
        ]
        if self.memlog:
            dump_mem_usage("pre_train_init_data_norminput")
        data.output_mids = dset.target_mids.tolist()
        data.output_ranges = dset.target_ranges.tolist()
        data.num_outputs = len(dset.target_mids)
        if self.memlog:
            dump_mem_usage("pre_train_init_data_normoutput")

        # Gets data used
        data.train_size = len(split_indexes[0])
        data.cv_size = len(split_indexes[1])
        data.test_size = len(split_indexes[2])

        np.save(self.cfg.file.train_patients_path, patient_dir_list[split_indexes[0]])
        np.save(self.cfg.file.cv_patients_path, patient_dir_list[split_indexes[1]])
        np.save(self.cfg.file.test_patients_path, patient_dir_list[split_indexes[2]])

        # Saves the training data
        logger.debug("Saving the dataset")
        dset.to_hdf5(self.cfg.file.data_path)

        if self.memlog:
            dump_mem_usage("pre_train_init_data_save")

    def _init_model(self):
        logger.debug("Initialising model")
        model = self.cfg.model
        data = self.cfg.data

        # Formats the model layers
        model.layers = format_layers(
            OmegaConf.to_container(model.layers, resolve=True),
            in_features=data.num_features,
            out_features=data.num_outputs,
        )
        # Updates the original layer config (used for query the database).
        # This is done so that layers set up with a dictionary or list yield the same results
        tmp_config = copy.deepcopy(self.orig_cfg)
        OmegaConf.set_struct(tmp_config, False)
        tmp_config.model.layers = model.layers
        OmegaConf.set_struct(tmp_config, True)
        self.orig_cfg = tmp_config

        # Gets the model class
        self.model_class = get_from_name(model.class_name, self.nn_dict)
        logger.debug(f"{model.class_name} model initialised")

        # Gets the activation function
        self.activation = get_from_name(model.activation, self.activation_dict)

    def _init_train(self):
        logger.debug("Initialising optimiser")
        train = self.cfg.train

        # Gets the optimiser
        self.optim = get_from_name(train.optim, self.optim_dict)

        # Gets the criterion
        self.criterion = get_from_name(train.criterion, self.criterion_dict)()

        # Placeholders for training score and time
        train.train_score = 1e9
        train.cv_score = 1e9
        train.test_score = 1e9
        train.train_time = 1e9

    def _init_database(self):
        logger.debug("Initialising database")
        file = self.cfg.file

        # Creates the database
        table_dict = get_table_dict(flat_cfg(self.cfg, sep=self.sep))
        self.database = haffso.nn.evaluate.StatsDB(
            file.database,
            table_name=file.name,
            table_dict=table_dict,
        )

        # Adds current stats to database
        self.rowid = self.database.add(flat_cfg(self.cfg, sep=self.sep))

    def load_model(self, query_dict, not_query_fields=None, sort_by=None):
        logger.debug("Loading the model")
        # Gets the sort criteria
        if sort_by is None:
            sort_by = f"train{self.sep}epochs"

        # Removes the redundant fields
        if not_query_fields is not None:
            restore_removed_dict = {}
            for field in not_query_fields:
                restore_removed_dict[field] = query_dict.pop(field)

        # Loads the model from the database
        model_dict = flat_cfg(self.cfg.model, sep=self.sep)
        model_dict["activation"] = self.activation
        model_dict["mid"] = OmegaConf.to_container(self.cfg.data.mid, resolve=True)
        model_dict["range"] = OmegaConf.to_container(self.cfg.data.range, resolve=True)
        model_dict.pop("class_name")
        model, stats, optim_state_dict = haffso.nn.load.model_from_database(
            self.database,
            model_dict,
            query_dict,
            sort_by=sort_by,
            path_field=f"file{self.sep}model_path",
            saved_field=f"file{self.sep}model_saved",
            model_class=self.model_class,
            load_pickle=self.cfg.file.pickle_model,
            optim_field=f"file{self.sep}optim_path",
        )
        model = model.to(self.device)

        # Restores the removed values
        if not_query_fields is not None:
            for field in not_query_fields:
                if field not in list(stats.keys()):
                    stats[field] = restore_removed_dict[field]

        return model, stats, optim_state_dict

    def run(self):
        logger.debug(
            "Running the model with the following config:\n"
            f"{OmegaConf.to_yaml(self.cfg, resolve=True)}"
        )

        # Gets the model
        query_dict = flat_cfg(self.orig_cfg, sep=self.sep)
        not_query_fields = [f"train{self.sep}epochs", f"train{self.sep}checkpoint"]
        model, model_dict, optim_state_dict = self.load_model(
            query_dict, not_query_fields=not_query_fields
        )

        # Get remain epochs to train
        train_epochs = self.cfg.train.epochs - model_dict[f"train{self.sep}epochs"]
        if train_epochs < 1:
            train_epochs = self.cfg.train.epochs
            prev_train_time = 0
        else:
            logger.info(f"Loading model from checkpoint:\n{model_dict}")
            shutil.copy(
                model_dict[f"file{self.sep}running_loss_path"],
                self.cfg.file.running_loss_path,
            )
            prev_train_time = model_dict[f"train{self.sep}train_time"]

        # Starts training timer
        start_time = time.time()

        # Trains (with checkpoints)
        model, return_epochs, self.optim = train_model(
            model,
            self.dataloader,
            criterion=self.criterion,
            learning_rate=self.cfg.train.learning_rate,
            epochs=train_epochs,
            tol=self.cfg.train.tolerance,
            optim=self.optim,
            loss_path=self.cfg.file.running_loss_path,
            optim_kwargs=self.cfg.train.get("optim_kwargs", {}),
            optim_state_dict=optim_state_dict,
            memlog=self.memlog,
        )
        end_time = time.time()
        self.cfg.train.train_time = end_time - start_time + prev_train_time

        # Saves the model
        if self.cfg.file.pickle_model:
            torch.save(model, self.cfg.file.model_path)
        else:
            torch.save(model.state_dict(), self.cfg.file.model_path)
        self.cfg.file.model_saved = True

        # Saves the optimiser
        torch.save(self.optim.state_dict(), self.cfg.file.optim_path)

        # Get actual epochs trained for
        if self.cfg.train.epochs > train_epochs:
            return_epochs += model_dict[f"train{self.sep}epochs"]
        self.cfg.train.epochs = return_epochs

        # Evaluate the model
        scores = []
        for indexes in self.split_indexes:
            # Gets the dataset
            Dataset = get_from_name(self.cfg.data.class_name, self.dset_dict)
            dset_temp = Dataset(
                self.patient_dir_list[indexes],
                target_mids=self.cfg.data.output_mids,
                target_ranges=self.cfg.data.output_ranges,
                **copy.deepcopy(self.cfg.data.dset_kwargs),
            )
            dataloader_temp = torch.utils.data.DataLoader(
                dset_temp,
                **self.dloader_kwargs,
            )

            scores.append(
                float(
                    haffso.nn.evaluate.test_model(
                        model.predict,
                        dataloader_temp,
                    )
                )
            )
            del dataloader_temp

        # Updates the database with the model scores
        self.cfg.train.train_score = scores[0]
        self.cfg.train.cv_score = scores[1]
        self.cfg.train.test_score = scores[2]
        self.database.update(self.rowid, flat_cfg(self.cfg, sep=self.sep))

        print(f"Model saved to {self.cfg.file.database} with loss {scores[0]}")

        return True


def flat_cfg(cfg, sep="/"):
    """Flattens a OmegaConf object into a single dictionary"""
    cfg_flat_dict = pd.json_normalize(
        OmegaConf.to_container(cfg, resolve=True), sep=sep
    ).to_dict(orient="records")[0]
    return cfg_flat_dict


def get_table_dict(cfg_flat_dict):
    """Gets an SQL table dictionary from a flattened dictionary"""

    table_dict = {"rowid": "INTEGER UNIQUE"}

    for key in list(cfg_flat_dict.keys()):
        if isinstance(cfg_flat_dict[key], int):
            _type = "INTEGER"
        elif isinstance(cfg_flat_dict[key], float):
            _type = "REAL"
        elif isinstance(cfg_flat_dict[key], bool):
            _type = "BOOL"
        else:
            _type = "TEXT"

        table_dict[key] = _type

    return table_dict


def format_layers(layers, **kwargs):
    """Formats the neural network layers

    Args:
        layers (dict or list) : A list of layers or a dictionary of layer parameters
        **in_features (int) : Number of input features.
        **out_features (int) : Number of output features.

    Returns:
        rtn_layers (list) : A list of the formatted layers.
    """

    if isinstance(layers, dict):
        return _format_layer_dict(layers, **kwargs)
    elif isinstance(layers, list):
        return _format_layer_list(layers, **kwargs)
    logger.critical(
        f"Expected layers be to either a dict or list but got {type(layers)}."
    )
    raise TypeError("Expected layers to be either a dict or list")


def _format_layer_dict(layers, in_features, out_features):
    """Creates a layer list from a dict

    Args:
        layers (dict) : A dictionary containing the following fields:
            "depth" : The total depth of the network (including initial and final layers).
            "shape" : Either "const" or "linear" for hidden layers of constant or linearly
                decreasing size respectively.
        in_features (int) : Number of input features.
        out_features (int) : Number of output features.

    Returns:
        rtn_layers (list) : A list of formatted layers.
    """

    if "metanet" in {k.lower() for k in layers.keys()}:
        metanet_paths, in_features = _format_meta_layers(layers, in_features)
        rtn_layers = [metanet_paths]
    # Separate handling for CNN1DAutoEncoder
    elif "channels" in {k.lower() for k in layers.keys()}:
        layers["input_size"] = in_features
        return layers
    else:
        rtn_layers = []

    hidden_depth = layers["depth"] - 2
    rtn_layers.append(in_features)
    if hidden_depth > 0:
        for i in range(hidden_depth):
            if layers["shape"] == "const":
                rtn_layers.append(in_features)
            elif layers["shape"] == "linear":
                layer_size = in_features - (i + 1) * (in_features - out_features) // (
                    hidden_depth + 1
                )
                rtn_layers.append(layer_size)
            elif layers["shape"] == "encoder_linear":
                layer_size = in_features - (i + 1) * (
                    in_features - layers["encoded_size"]
                ) // (hidden_depth + 1)
                rtn_layers.append(layer_size)
            else:
                logger.warning(
                    f"Layer shape {layers['shape']} not recognised!\n"
                    "Creating layers with constant shape."
                )

                # Re calls _format_layer_dict with corrected shape
                layers["shape"] = "const"
                return _format_layer_dict(layers, in_features, out_features)

    if layers["shape"] == "encoder_linear":
        rtn_layers.append(layers["encoded_size"])
    else:
        rtn_layers.append(out_features)

    return rtn_layers


def _format_meta_layers(
    layers,
    in_features,
    meta_key="metanet",
    sep="__",
    sort_by="train__cv_score",
    layers_field="model__layers",
    path_field="file__model_path",
    saved_field="file__model_saved",
):
    # Extracts variables from layers dict
    db_path = layers[meta_key]["db_path"]
    db_table = layers[meta_key]["table"]
    net_type = layers[meta_key]["types"]

    # Sets up the database
    db = haffso.nn.evaluate.StatsDB(
        db_path, table_name=db_table, fail_on_nonexists=True
    )

    rtn_paths = []
    final_size = 0
    type_str = sep.join(["data", "dset_kwargs", "index"])
    for i, t in enumerate(net_type):
        query_dict = {type_str: t}
        results_dict = db.get(query_dict)

        saved_models = [
            r
            for r in results_dict
            if r[saved_field] == 1 and r[layers_field][0] == in_features[i]
        ]
        if len(saved_models) > 0:
            top_dict = saved_models[0]
            for result in saved_models:
                if result[sort_by] > top_dict[sort_by]:
                    top_dict = result
        else:
            logger.critical("No model found!")
            raise ValueError(f"Model not found in {db_path}")

        rtn_paths.append(top_dict[path_field])
        final_size += top_dict[layers_field][-1]

    if len(in_features) > len(net_type):
        for feat_size in in_features[len(net_type) :]:
            final_size += feat_size

    return rtn_paths, final_size


def _format_layer_list(layers, in_features=None, out_features=None):
    """Format the layer list

    Args:
        layers (list) : A list of layers.
        in_features (int, optional) : Number of input features.
            If None, does not insert an initial layer.
            Defaults to None.
        out_features (int, optional) : Number of output features.
            If None, does not append a final layer.
            Defaults to None.

    Returns:
        rtn_layers (list) : A list of formatted layers.
    """
    rtn_layers = copy.deepcopy(layers)
    if in_features is not None:
        if layers[0] != in_features:
            rtn_layers.insert(0, in_features)
    if out_features is not None:
        if layers[-1] != out_features:
            rtn_layers.append(out_features)
    return rtn_layers


def get_from_name(name, obj_dict):
    """Returns the object from obj_dict from a given name

    Args:
        name (str) : The name of the object in the config files.
        obj_dict (dict) : Dictionary of the format { "name_1" : object_1, ... }
            If name in obj_dict, will return the corresponding object.
            Else, raises a NotImplementedError.

    Returns:
        obj (object) : The selected object/class.
    """

    if name in list(obj_dict.keys()):
        return obj_dict[name]
    else:
        logger.error(f"The name {name} has not been assigned to a class/object yet.")
        raise NotImplementedError("Class not found")


def train_model(
    model,
    dataloader,
    **kwargs,
):
    """Trains the neural network model

    Args:
        criterion (torch loss object, optional) : The loss criterion.
            Defaults to torch.nn.CrossEntropyLoss()
        lr (float, optional) : The learning rate. Defaults to 0.01
        epochs (int, optional) : The number of epochs to train the model.
            Defaults to 100,000.
        tol (float, optional) : Tolerance for minimum loss function. Defaults to 1e-4.

    Returns:
        model (torch nn model) : the final trained model.
        epochs (int) : Number of elapsed epochs
        optimiser (torch.nn.optim) : Pytorch optimiser.
    """

    # Sets default kwargs
    memlog = kwargs.get("memlog", False)
    criterion = kwargs.get("criterion", nn.MSELoss())
    learning_rate = kwargs.get("learning_rate", 0.01)
    epochs = kwargs.get("epochs", 100000)
    tol = kwargs.get("tol", 1e-4)
    optim = kwargs.get("optim", torch.optim.AdamW)
    loss_path = kwargs.get("loss_path", "loss.csv")
    optim_kwargs = kwargs.get("optim_kwargs", {})
    optim_state_dict = kwargs.get("optim_state_dict", None)

    # Initialises optimiser
    optimiser = optim(model.parameters(), lr=learning_rate, **optim_kwargs)
    if optim_state_dict is not None:
        optimiser.load_state_dict(optim_state_dict)

    # Sets up running loss file
    loss_file = open(loss_path, "a", encoding="utf-8")

    # Sets up epoch output
    loss = 0
    running_loss = []
    try:
        process_no = mp.current_process()._identity[0] - 1  # Current CPU processor
    except:
        process_no = 0
    t = tqdm.trange(
        epochs,
        desc=f"Calculating loss... ({process_no})",
        position=process_no,
    )
    if memlog:
        dump_mem_usage("pre_training")

    logger.info(f"Training model on process {process_no}")
    if torch.cuda.is_available():
        logger.debug(
            f"CUDA Initialised: {torch.cuda.is_initialized()}\n"
            f"Current device: {torch.cuda.current_device()}"
        )
    for i, epoch in enumerate(t):
        for j, data in enumerate(dataloader):
            if i == j == 0:
                logger.debug("Loading batch ...")
            batch, true_outputs = data

            # Formats inputs
            if i == j == 0:
                logger.debug("Formatting data ...")
            if isinstance(true_outputs, (list, tuple)):
                local_outputs = [b.float() for b in true_outputs]
            else:
                local_outputs = true_outputs.float()

            if isinstance(batch, (tuple, list)):
                local_batch = [b.float() for b in batch]
            else:
                local_batch = batch.float()

            # Model computations
            if i == j == 0:
                device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                logger.debug(f"Passing data through the model via {device}")
            optimiser.zero_grad()
            if isinstance(batch, (tuple, list)):
                output = model(*local_batch)
            else:
                output = model(local_batch)

            if i == j == 0:
                logger.debug("Calculating loss ...")
            loss = criterion(output, local_outputs)
            if i == j == 0:
                logger.debug("Performing backprop ...")
            loss.backward()
            optimiser.step()

            if i == j == 0:
                logger.debug(f"Wrapping up epoch {i} batch {j} ...")

            running_loss.append(np.abs(loss.item() / local_outputs.mean().cpu()))

            if memlog:
                batch_number = len(running_loss) - i * len(dataloader)
                dump_mem_usage(f"e_{epoch}_b_{batch_number}")

        if i == 0:
            logger.debug(
                f"Dataset loaded with final size {sys.getsizeof(dataloader)} kb"
            )

        if memlog:
            dump_mem_usage(f"e_{epoch}")
        # Displays loss
        loss = np.mean(running_loss)
        t.set_description(f"Loss: {100 * loss:.4}% ({process_no})")
        t.refresh()
        loss_file.write(f"{loss}\n")
        if loss < tol and epoch:  # Breaks if within tolerance
            break

    logger.info(f"Finished training with loss: {loss}")
    loss_file.close()

    return model, epoch + 1, optimiser


def get_combinations(input_dict):
    """Gets the combination of model parameters

    Args:
        input_dict (dict) : A dictionary of the parameters and values to use in the batch training.
            Dictionary must be of the form { "key" : ["List", "of", "values"] } where "key".

    Returns:
        dict_list (int) : A list of all possible combinations.
    """

    formatted_inputs = np.array(list(input_dict.values()), dtype="object")
    meshgrid = np.meshgrid(*formatted_inputs)
    meshgrid = [grid.flatten() for grid in meshgrid]

    dict_list = []

    for i in range(len(meshgrid[0])):
        tmp_dict = {}
        for j, key in enumerate(list(input_dict.keys())):
            tmp_dict[key] = meshgrid[j][i]
        dict_list.append(tmp_dict)

    return dict_list


def batch_train(params, training_fn, node=0, max_nodes=1):
    """Performs batch training of neural network

    Args:

        params (dict) : A dictionary of the parameters and values to use in the batch training.
            Dictionary must be of the form { "key" : ["List", "of", "values"] } where "key" is a
            recognised keyword argument to the run_training() function and ["List", "of", "values"]
            are the values of the parameter "key".

        training_fn (function) : The training function to pass **params too.

        node (int, optional) : The current node to perform the training (used for parallelisation).
            Defaults to 0.
        max_nodes (int, optional) : The maximum number of nodes used in training (used for
            parallelisation).
            Defaults to 1.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    combinations = get_combinations(params)

    no_combinations = len(combinations)
    no_indexes = int(no_combinations / max_nodes - (node + 1) / max_nodes)
    indexes = np.arange(no_indexes + 1) * max_nodes + node

    for idx in indexes:
        training_fn(**combinations[idx])

    return True


def save_model_stats(filename, stats):
    """Saves model statistics to a file.

    Args:
        filename (str) : Filename of the csv file to save the stats to
        stats (dict) : A dictionary of the statistics to save.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    new_file = not os.path.exists(filename)

    dataframe = pd.DataFrame(stats, index=[0])
    dataframe.to_csv(filename, mode="a", header=new_file, index=False)

    return True


def get_key(name):
    """Gets a model key

    Args:
        name (str) : Model name.

    Returns:
        key (str) : Unique key for the model.
    """

    date = datetime.datetime.now()
    date = re.sub(" ", "_", f"{date}")
    date = re.sub(":", "-", f"{date}")

    key = f"{name}--{date}--{str(random.randint(0,9999)).zfill(4)}"
    return key


def dump_mem_usage(string, items=None):
    """Dumps the memory usage to a file.

    Args:
        string (str) : file will be f"tracemalloc_{string}.log"
        items (int, optional) : Number of memory items to write to the file.
            If None, will write all lines of the snapshot.
            Defaults to None.
    """
    snap = tracemalloc.take_snapshot().statistics("traceback")
    items = items if items is not None and items < len(snap) else len(snap)
    with open(f"tracemalloc_{string}.log", "a", encoding="utf-8") as f:
        for i in range(items):
            f.write(f"{snap[i]}\n")

    return True


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="adan56_mesh_gresnet",
)
def run(cfg: DictConfig):
    """Main call to the training module"""
    logging.basicConfig(level=logging.DEBUG)

    # Sets up the profiler, memory tracer and trainer
    profile = cProfile.Profile()
    tracemalloc.start()
    dump_mem_usage("pre_train_1")
    trainer = Trainer(cfg, memlog=True)
    dump_mem_usage("pre_train_2")

    # Trains and profiles
    profile.runcall(trainer.run)
    dump_mem_usage("post_train")

    # Prints stats
    ps = pstats.Stats(profile)
    ps.sort_stats("cumtime")
    ps.print_stats(0.1)


if __name__ == "__main__":
    run()
