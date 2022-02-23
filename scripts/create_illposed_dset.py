""" Script to create ill-posed datasets"""
#! /usr/bin/env python

# Python imports
import os
import sys

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso.nn import illposed

def main():
    """Main script for creating an ill-posed dataset"""
    dir_root = "/data/VPD_bifurcation_ill_posed_1/"
    global_toml = "/data/VPD_bifurcation_ill_posed_1/global_model_params.toml"
    dir_list = illposed.get_dir_list(dir_root)
    toml_dict = {
            "file" : "model_params.toml",
            "save_loc" : None,
            "fields" : [
                "bpm",
                "pres_ext",
                "pres_out",
                "p0_arterys",
                "p0_veins",
                "max_cycle",
                "ncycle",
                "tol",
                "eta",
                "xi",
                "dx",
                "dt",
            ],
    }
    csv_dict = None

    illposed.rm_fields(dir_list, toml_dict, csv_dict)
    illposed.rm_fields_from_toml(global_toml, toml_dict["fields"], save_loc=None)

if __name__ == "__main__":
    main()
