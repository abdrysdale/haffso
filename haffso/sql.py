"""A set of functions that interact with the sqlite3 database."""
#! /usr/bin/env python

# Python imports
import sqlite3
import io

# Module imports
from loguru import logger
import numpy as np

# Local imports
from haffso import log


def connect_to_database(database):
    """Connects to the SQLite database.

    Args:
        database (str) : The path to the SQLite database.

    Returns:
        sqlite_connection (database connection) : SQLite database connection.
    """

    logger.debug(f"Trying to connect to {database}...\n")

    sqlite_connection = sqlite3.connect(database)
    cursor = sqlite_connection.cursor()
    version_query = "select sqlite_version()"
    cursor.execute(version_query)
    version_record = cursor.fetchall()
    logger.info(
        f"Connected to {database}!\n" f"SQLite Database Version is: {version_record}\n"
    )
    cursor.close()
    return sqlite_connection


def create_database(
    connection,
    table_name="model_stats",
    table_dict=None,
    index=True,
):
    """Adds an empty table for images to a database connection

    Args:
        connection (database connection) : SQLite database connection.
        image_table_name (str, optional) : The name for the images table.
            Defaults to 'images'.
        table_dict (dict, optional) : A dictionary containing the "table header" : "data type".
            If None, defaults to:
            table_dict = {
                "model_path" : "TEXT",
                "dataset_path" : "TEXT",
                "no_patients" : "INTEGER",
                "batch_size" : "INTEGER",
                "no_features" : "TEXT",
                "train_size" : "INTEGER",
                "cv_size" : "INTEGER",
                "test_size" : "INTEGER",
                "epochs" : "INTEGER",
                "criterion" : "TEXT",
                "learning_rate" : "REAL",
                "layers" : "TEXT",
                "dropout_prob" : "REAL",
                "tolerance" : "REAL",
                "train_score" : "REAL",
                "cv_score" : "REAL",
                "test_score" : "REAL",
                "running_loss" : "BLOB",
            }
            Defaults to None.
        index (bool, optional) : Whether to create a unique index for each entry.
            Defaults to True.

    Returns
        return value (bool) : True if successful, False otherwise.
    """

    if isinstance(table_dict, type(None)):
        table_dict = {
            "rowid": "INTEGER UNIQUE",
            "model_path": "TEXT",
            "dataset_path": "TEXT",
            "no_patients": "INTEGER",
            "batch_size": "INTEGER",
            "no_features": "TEXT",
            "train_size": "INTEGER",
            "cv_size": "INTEGER",
            "test_size": "INTEGER",
            "epochs": "INTEGER",
            "criterion": "TEXT",
            "learning_rate": "REAL",
            "layers": "TEXT",
            "dropout_prob": "REAL",
            "tolerance": "REAL",
            "train_score": "REAL",
            "cv_score": "REAL",
            "test_score": "REAL",
            "running_loss": "array",
        }

    # Statement to create the image table.
    create_statement = "CREATE TABLE\n" f"{str(table_name)}("
    for key in list(table_dict.keys()):
        create_statement += f"{key} {table_dict[key]},"
    if index:
        create_statement += "PRIMARY KEY('rowid' AUTOINCREMENT),"
    create_statement = create_statement[:-1] + ")"

    # Creates the image table
    connection.execute(create_statement)
    connection.commit()

    return True


def get_from_db(connection, table, data_dict):
    """Gets a value from a database

    Args:
        connection (database connection) : SQLite database connection.
        table (str) : Name of the table to be queried.
        data_dict (dict) : Dictionary of the form { "col_id" : "value" } to be retrieved.

    Returns:
        results (list) : A list of the matches.
    """

    col_id = tuple(data_dict.keys())
    params = tuple(data_dict.values())

    query = f"Select * from {table} where {col_id[0]} = ?"
    for i in range(1, len(col_id)):
        query += f" AND {col_id[i]} = ?"

    cursor = connection.cursor()
    cursor.execute(query, params)
    results = cursor.fetchall()

    return results


def get_all(connection, table="model_stats"):
    """Gets all the results from the database.

    Args:
        connection (database connection) : SQLite database connection.
        table (str) : Name of the table to be queried.

    Returns:
        results (list) : All the entries in the database table.
    """

    cursor = connection.cursor()
    cursor.execute(f"select * from {table}")
    results = cursor.fetchall()
    return results


def add_to_database(
    connection,
    data_dict,
    table_name="model_stats",
):
    """Adds image and extracted metadata to database

    Args:
        connection (database connection) : SQLite database connection.
        data_dict (dict) : A dictionary containing the data to add.
        table_name (str, optional) : The table name for the images.
            Defaults to 'model_stats'.
        headers (list, optional) : A list of strings that are the table headers.
            Defaults to ("patientid", "dateofexam", "usgestdays",
            "image_number", "image_type", "image").

    Returns:
        index (int) : Index of the row entry.
    """

    headers = tuple(data_dict.keys())

    # Converts the data entries into a single row entry.
    row_entry = list(data_dict.values())

    # Insert row query
    insert_query = f"INSERT INTO {table_name}\n" f"{headers} VALUES ("
    insert_query += (len(row_entry) - 1) * "?, "
    insert_query += "?)"

    # Commits row to database
    cursor = connection.cursor()
    logger.debug(row_entry)
    cursor.execute(insert_query, row_entry)
    connection.commit()
    rowid = cursor.lastrowid
    cursor.close()

    return rowid


def update_value(connection, index, data_dict, table_name="model_stats"):
    """Updates a set of values in the database at the index

    Args:
        connection (database connection) : SQLite database connection.
        index (int) : Index of row entry.
        data_dict (dict) : Values to be updated in the form {"field" : new_value}.
        table_name (str, optional) : The table name for the images.
            Defaults to 'model_stats'.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    cursor = connection.cursor()

    for key in list(data_dict.keys()):
        if isinstance(data_dict[key], str):
            value = f"'{data_dict[key]}'"
        else:
            value = data_dict[key]
        cursor.execute(
            f"UPDATE {table_name} SET {key} = {value} WHERE rowid = {index};"
        )
    connection.commit()
    return True


def get_headers(connection, table_name="model_stats"):
    """Gets the row headers from the sqlite3 connection

    Args:
        connection (database connection) : SQLite database connection.
        table_name (str, optional) : The table name for the images.
            Defaults to 'model_stats'.

    Returns:
        rows (tuple) : A list of row headers.
    """

    cursor = connection.cursor()
    cursor.execute(f"select * from {table_name}")
    rows = [description[0] for description in cursor.description]
    return rows


def get_tables(connection):
    """Gets the table names from the sqlite3 connection

    Args:
        connection (database connection) : SQLite database connection.

    Returns:
        table_names (list) : A list of table names.
    """
    results = connection.execute("SELECT name FROM sqlite_master WHERE type='table';")
    table_names = []
    for name in results.fetchall():
        table_names.append(name[0])
    return table_names


def get_column_types(connection, table_name="model_stats"):
    """Gets the column types from the sqlite3 connection.

    Args:
        connection (database connection) : SQLite database connection.
        table_name (str, optional) : The table name for the images.
            Defaults to 'model_stats'.

    Returns:
        col_types (list) : A list of the column types.
    """

    columns = get_headers(connection, table_name=table_name)

    cursor = connection.cursor()

    col_types = []
    for column in columns:
        cursor.execute(f"select typeof({column}) from {table_name}")
        col_types.append(cursor.fetchone()[0])

    return col_types
