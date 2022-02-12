"""A set of functions that interact with the sqlite3 database."""
#! /usr/bin/env python

# Python imports
import sqlite3

# Module imports
from loguru import logger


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


def get_from_db(connection, table, col_id, value):
    """Gets a value from a database

    For a given connection, returns an equivalent of the following:
        values = [v for v in col_id if v == value]

    If col_id and value are lists then will return the values where all constraints are
    met. That is, values where:
        values = col_id[0][:] == value[0] and ... and col_id[N][:] == value[N]
    where N is the length of the lists col_id and value.

    Args:
        sqlite_connection (database connection) : SQLite database connection.
        table (str) : Name of the table to be queried.
        col_id (str) : Column id to be queried.
            If `col_id` is a list, then expects `value` to be a list of the same length.
        value (str) : Value of query.
            If `value` is a list, then expects `col_id` to be a list of the same length.

    Returns:
        results (list) : A list of the matches.
    """
    # Checks list formatting
    if isinstance(col_id, type(value)):
        if isinstance(value, list):
            if len(value) != len(col_id):
                logger.error(
                    f"Expected value {value} to be the same length as col_id {col_id}"
                )
                return -1
        else:
            col_id = [col_id]
            value = [value]
    else:
        logger.error(
            "Expected both col_id and value to be of the same type!\n"
            f"Instead col_id is {type(col_id)} and value is {type(value)}"
        )
        return -2

    query = f"Select * from {table} where {col_id[0]} = ?"
    for i in range(1, len(col_id)):
        query += f" AND {col_id[i]} = ?"

    params = tuple(value)
    cursor = connection.cursor()
    cursor.execute(query, params)
    results = cursor.fetchall()

    return results


def create_database(
    connection,
    table_name="model_stats",
    table_dict=None,
):
    """Adds an empty table for images to a database connection

    Args:
        connection (database connection) : SQLite database connection.
        image_table_name (str, optional) : The name for the images table.
            Defaults to 'images'.
        table_dict (dict) : A dictionary containing the "table header" : "data type".
            If None, defaults to:
            table_dict = {
                "model" : "BLOB",
                "data" : "BLOB",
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

    Returns
        return value (bool) : True if successful, False otherwise.
    """

    if connection is None:
        logger.critical("No SQL connection passed.\n" "Failed to create images table.")
        return False

    if isinstance(table_dict, type(None)):
        table_dict = {
            "model": "BLOB",
            "data": "BLOB",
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
            "running_loss": "BLOB",
        }

    # Statement to create the image table.
    create_statement = "CREATE TABLE\n" f"{str(table_name)}("
    for key in list(table_dict.keys()):
        create_statement += f"{key} {table_dict[key]},"
    create_statement = create_statement[:-1] + ")"

    # Creates the image table
    connection.execute(create_statement)
    connection.commit()

    return True
