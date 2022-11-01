"""Prunes values from the SQL database"""

# Python imports
import os
import sys
import logging
import shutil
import json

# Module imports
from tqdm import tqdm

# Local imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
from haffso import sql

logger = logging.getLogger(__name__)

def flatten(items):
    return_items = []
    for item in items:
        item = json.loads(item)
        if isinstance(item, (list, tuple)):
            for inner in item:
                return_items.append(inner)
        else:
            return_items.append(item)
    return return_items


def main():

    db_path = "/app/data/models/adan56_mesh_vgae.sqlite3"
    db_path_copy = db_path.split(".")[0] + "_copy." + db_path.split(".")[1]

    logger.info(f"Creating a temporary database at {db_path_copy} ...")
    shutil.copyfile(db_path, db_path_copy)
    logger.info("Done.")

    con = sql.connect_to_database(db_path_copy)
    table = sql.get_tables(con)[0]

    cols = [
        "rowid",
        "data__dset_kwargs__index_col",
        "data__dset_kwargs__daughter_cols",
        "data__dset_kwargs__weight_col",
        "data__dset_kwargs__mesh_cols"
    ]

    data_list = sql.get_from_db_all(con, table, cols)
    for data in tqdm(data_list):
        rowid = data[0]
        vals = flatten(data[1:-1])

        target = json.dumps([d for d in json.loads(data[-1]) if d not in vals])
        sql.update_value(con, rowid, {cols[-1] : target}, table_name=table) 

    logger.info("Updating database...")
    con.close()
    shutil.copyfile(db_path_copy, db_path)
    os.remove(db_path_copy)
    logger.info("Done.")


if __name__ == "__main__":
    main()
