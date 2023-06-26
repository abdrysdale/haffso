"""A Python Script to convert existing nested directory databases into an sqlite database"""
#! /usr/bin/env python3

# Python imports
import sys
import os
import sqlite3 

# Module imports
import torch
import numpy as np
from tqdm import tqdm

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso

def main():
    """Main function to get convert from nested directory to sqlite"""

    nested_dir_path = "/data/VPD_ADAN56_physiological_pruned"
    tables = {
        "global" : "global_features",
        "pulse" : "pulse_coefficients",
        "vinfo" : "vessel_info",
        "local" : "vessel_features",
        "soln" : "continuous_solution",
        "pidx" : "pressure_index",
    }
    mesh_cols = [
        "Vessel",
        "Initial radius (cm)",
        "Final radius (cm)",
        "R",
        "C",
    ]
    info_cols = [
        "Vessel",
        "Vessel name",
        "Length (cm)",
        "Daughter 1",
        "Daughter 2",
        "Daughter 3",
    ]

    db_path = "/data/adan56_spd_physiological.sqlite3"
    db_create_script = "/app/scripts/create_sdb.sql"
    db_brachial_pres_view_script = "/app/scripts/brach_pressures.sql"

    def _read_and_execute_sql(con, path):
        cur = con.cursor()
        with open(path, 'r') as sql_file:
            sql_script = sql_file.read()
        cur.executescript(sql_script)
        con.commit()

    con = sqlite3.connect("/data/adan56_spd_physiological.sqlite3")
    cur = con.cursor()

    _read_and_execute_sql(con, db_create_script)

    for i, _dir in enumerate(tqdm(haffso.VPD._get_dir_list(nested_dir_path))):
        mesh, gparams, soln = haffso.VPD.get_patient_data(_dir)
        pid = i + 1 # Patient ID

        # Global features
        try:
            cur.execute(
                f"INSERT INTO {tables['global']}  VALUES ("
                f"{pid}, {gparams['youngs_mod']}, {gparams['bpm']}, "
                f"{gparams['vessel_length_scale']}, {gparams['pres_sys']}, "
                f"{gparams['delay_dur']}, {gparams['pulse_dur']}, {gparams['length']})"
            )
        except sqlite3.IntegrityError:
            pass

        # Pulse coefficients
        for j, val in enumerate(gparams['pulse_coef']):
            try:
                cur.execute(f"INSERT INTO {tables['pulse']} VALUES ({j + 1}, {pid}, {val})")
            except sqlite3.IntegrityError:
                pass

        # Mesh features
        for j in range(mesh.shape[0]):
            mesh_list = list(mesh.iloc[j][mesh_cols])
            mesh_list.insert(0, pid)
            try:
                cur.execute(f"INSERT INTO {tables['local']} VALUES {tuple(mesh_list)}")
            except sqlite3.IntegrityError:
                pass
        
        # Vessel info
        if i == 0:
            for j in range(mesh.shape[0]):
                info_list = list(mesh.iloc[j][info_cols])
                try:
                    cur.execute(f"INSERT INTO {tables['vinfo']} VALUES {tuple(info_list)}")
                except sqlite3.IntegrityError:
                    pass

        # Solution (Pressure Index)
        mp_idx = haffso.nn.dataset.get_vessel_midpoints(torch.tensor(soln["global_elems"]), offset=-1)
        p_mat = torch.tensor(soln["P"])[mp_idx, :]
        index = torch.max(p_mat, 1)[0] - torch.min(p_mat, 1)[0]
        div_nz = torch.max(p_mat, 1)[0] != 0
        index[div_nz] /= torch.max(p_mat, 1)[0][div_nz]
        for j, val in enumerate(index.float().numpy()):
            if np.isnan(val):
                val = -1
            try:
                cur.execute(f"INSERT INTO {tables['pidx']} VALUES ({pid}, {j+1}, {val})")
            except sqlite3.IntegrityError:
                pass

        # Solution (Continuous Pressure)
        vidx = 0 # vessel index
        vb = soln["global_elems"] - 1 # vessel boundaries
        for j in range(vb[-1, 1]+1):
            if j > vb[vidx, 1]:
                vidx += 1
            x_val = (j - vb[vidx,0]) / vb[vidx,1]
            for k in range(soln["P"].shape[1]):
                t_val = soln["t"][k]
                if np.isnan(soln['P'][j, k]):
                    p_val = -1
                else:
                    p_val = soln['P'][j, k]
                try:
                    cur.execute(
                        f"INSERT INTO {tables['soln']} VALUES "
                        f"({pid}, {vidx + 1}, {j}, {k}, {x_val}, {t_val}, {p_val})"
                    )
                except sqlite3.IntegrityError:
                    pass
                


        con.commit()

    # Adds the brachial pressure view
    _read_and_execute_sql(con, db_brachial_pres_view_script)
    con.close()


if __name__ == "__main__":
    main()
