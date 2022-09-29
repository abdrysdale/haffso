"""Remeshes a global mesh input data sheet"""

# Python imports
import os
import sys

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso.remesh import remesh

def main():
    """Remeshes the file"""

    file = "global_mesh.xls"
    orig_dir = "/data/VPD_ADAN56/"

    base = 2
    rounding = "ceil"
    dest_dir = f"/data/VPD_ADAN56_remesh_base_{base}/"
    os.makedirs(dest_dir, exist_ok=True)

    # Structure of the mesh file
    mesh_dict = {
        "daughters": ["Daughter 1", "Daughter 2", "Daughter 3"],
        "length": "Length (cm)",
        "v_idx": "Vessel",
        "v_name": "Vessel name",
        "linear_cols": { # Columns assumed to be linearly increasing
            "beta": ["Beta_start", "Beta_end"],
            "radius": ["Initial radius (cm)", "Final radius (cm)"],
            "g_rad": ["Initial radius STDEV (cm)", "Final radius STDEV (cm)"],
        },
        "windkessel": ["Z", "R", "C"],
        "terminal": "Terminal",
    }

    print(f"Remeshing {file} to base {base}")
    remesh(
        os.path.join(orig_dir, file),
        os.path.join(dest_dir, file),
        base=base,
        rounding=rounding,
        mesh_dict=mesh_dict,
    )
    print(f"Done! File saved as {os.path.join(dest_dir, file)}")

if __name__ == "__main__":
    main()
