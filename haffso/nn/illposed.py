#! /usr/bin/env python
"""Module for creating ill posed datasets"""

# Python imports
import os
import logging

# Module imports
import pandas as pd
from tqdm import tqdm
import toml

logger = logging.getLogger(__name__)


def rm_fields_from_toml(file, fields, save_loc=None):
    """Removed fields from a toml file

    Args:
        file (str) : Path to the toml file.
        fields (list) : Fields to remove from the toml file.
        save_loc (str, optional) : Path to save the toml file.
            If None, will overwrite the original file.
            Defaults to None.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    if isinstance(save_loc, type(None)):
        save_loc = file
    if not isinstance(fields, list):
        fields = [fields]

    toml_dict = toml.load(file)
    for field in fields:
        if not toml_dict.pop(field, False):
            logger.warning(
                f"{field} not found in file {file}\n" "Skipping field removal."
            )

    with open(save_loc, "w", encoding="utf-8") as file_object:
        toml.dump(toml_dict, file_object)

    return True


def rm_fields_from_csv(file, fields, save_loc=None):
    """Removed fields from a csv/excel file

    Args:
        file (str) : Path to the csv file.
        fields (list) : Fields to remove from the csv file.
        save_loc (str, optional) : Path to save the csv file.
            If None, will overwrite the original file.
            Defaults to None.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    if isinstance(save_loc, type(None)):
        save_loc = file
    if not isinstance(fields, list):
        fields = [fields]

    if file.split(".")[-1] == "csv":
        dataframe = pd.read_csv(file)
    else:
        dataframe = pd.read_excel(file)

    dataframe = dataframe.drop(fields, axis=1, inplace=True)

    if save_loc.split(".")[-1] == "csv":
        dataframe.to_csv(save_loc)
    else:
        dataframe.to_excel(save_loc)

    return True


def rm_fields(dir_list, toml_dict, csv_dict):
    """Removes the fields from files in a directory list

    Args:
        dir_list (list) : A list of directories containing the files.
        toml_dict (dict) : A dictionary containing the following fields:
            'file', 'save_loc', 'fields' which are directly passed to
            rm_fields_from_toml().
            If None, does not remove any fields.
        csv_dict (dict) : A dictionary containing the following fields:
            'file', 'save_loc', 'fields' which are directly passed to
            rm_fields_from_csv().
            If None, does not remove any fields.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    for directory in tqdm(dir_list):

        if not isinstance(toml_dict, type(None)):
            toml_path = os.path.join(directory, toml_dict["file"])
            if not isinstance(toml_dict["save_loc"], type(None)):
                toml_save_loc = os.path.join(directory, toml_dict["save_loc"])
            else:
                toml_save_loc = None
            rm_fields_from_toml(toml_path, toml_dict["fields"], save_loc=toml_save_loc)

        if not isinstance(csv_dict, type(None)):
            csv_path = os.path.join(directory, csv_dict["file"])
            if not isinstance(csv_dict["save_loc"], type(None)):
                csv_save_loc = os.path.join(directory, csv_dict["save_loc"])
            else:
                csv_save_loc = None
            rm_fields_from_csv(csv_path, csv_dict["fields"], save_loc=csv_save_loc)

    return True


def get_dir_list(dir_root):
    """Gets a directory list from a directory root

    Args:
        dir_root (str) : Path to the directory root.

    Returns:
        dir_list (list) : A list of sub directories for the root.
    """

    dir_list = []
    for root, dirs, _ in os.walk(dir_root):
        for directory in dirs:
            dir_list.append(os.path.join(root, directory))
    return dir_list
