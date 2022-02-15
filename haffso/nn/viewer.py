"""Script for viewing model training progress"""
#! /usr/bin/env python

# Module imports
import pandas as pd
import matplotlib.pyplot
import dash
import click

# Local imports
from haffso import sql


@click.command()
@click.option("-p", "--path", help="Path to the database.")
@click.option("-t", "--table", default="model_stats", help="Name of the database table.")
def main(path, table):
    """ Main app for viewing the training

    Args:
        path (str) : Path to the sqlite3 database.
        table (str, optional) : Name of the table in the database.
            Defaults to 'model_stats'.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    connection = sql.connect_to_database(path)

    columns = sql.get_headers(connection, table_name=table)
    data = sql.get_all(connection, table=table)
    df = pd.DataFrame(data=data, columns=columns)

    app = dash.Dash(__name__)
    app.layout = dash.html.Div([
        children=[
            dash.dash_table.DataTable(data=df.to_dict("records"))
        ]
    ])

    app.run_server(host="0.0.0.0", port="8888", debug=True)

if __name__ == "__main__":
    main() # pylint: disable=no-value-for-parameter
