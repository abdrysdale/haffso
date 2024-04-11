"""Tests for the sql module"""

#! /usr/bin/env python

# Python imports
import os

# Module imports
from loguru import logger

# Local imports
from haffso import sql


def test_create_database():
    """Tests the creation of a database table"""

    db_file = "tests/test_data/test_db.sqlite3"
    table_name = "test"
    table_dict = {
        "rowid": "INTEGER UNIQUE",
        "foo": "TEXT",
        "bar": "INTEGER",
        "boo": "REAL",
        "far": "BLOB",
    }

    # Check creation
    if os.path.exists(db_file):
        os.remove(db_file)
    connection = sql.connect_to_database(db_file)
    assert sql.create_database(
        connection, table_name=table_name, table_dict=table_dict, index=True
    )

    # Checks adding
    table_dict.pop("rowid")
    data_dict = table_dict.copy()
    data_dict["foo"] = "foo"
    data_dict["bar"] = 0
    data_dict["boo"] = 3.14
    data_dict["far"] = "blobby"
    rowid = sql.add_to_database(connection, data_dict, table_name=table_name)
    assert rowid == 1

    # Checks fetching of results
    query_dict = {"foo": "foo"}
    results = sql.get_from_db(connection, table_name, query_dict)
    for i, key in enumerate(list(data_dict.keys())):
        assert data_dict[key] == results[0][i + 1]

    # Checks auto indexing
    rowid = sql.add_to_database(connection, data_dict, table_name=table_name)
    assert rowid == 2
    results = sql.get_from_db(connection, table_name, query_dict)
    for i, result in enumerate(results):
        assert result[0] == i + 1

    # Checks getting rows
    headers = sql.get_headers(connection, table_name=table_name)
    for i, key in enumerate(list(data_dict.keys())):
        assert key == headers[i + 1]

    # Checks updating rows
    sql.update_value(connection, 1, {"foo": 7}, table_name=table_name)
    query_dict = {"foo": 7}
    results = sql.get_from_db(connection, table_name, query_dict)
    assert results

    sql.update_value(connection, 1, {"foo": "new"}, table_name=table_name)
    query_dict = {"foo": "new"}
    results = sql.get_from_db(connection, table_name, query_dict)
    assert results


if __name__ == "__main__":
    logger.debug("Testing the sql module...")
    test_create_database()
    logger.info("sql module passed all testing!")
