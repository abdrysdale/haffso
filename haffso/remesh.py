"""Functions to split/join vessel mesh to a certain base"""

# Python imports
import math
import copy

# Module imports
import pandas as pd


def load_mesh_dict():
    """Loads a default mesh dictionary used for column formatting"""
    mesh_dict = {
        "daughters": ["Daughter 1", "Daughter 2", "Daughter 3"],
        "length": "Length (cm)",
        "v_idx": "Vessel",
        "v_name": "Vessel name",
        "linear_cols": {
            "beta": ["Beta_start", "Beta_end"],
            "radius": ["Initial radius (cm)", "Final radius (cm)"],
            "g_rad": ["Initial radius STDEV (cm)", "Final radius STDEV (cm)"],
        },
        "windkessel": ["Z", "R", "C"],
        "terminal": "Terminal",
    }
    return mesh_dict


def load_mesh(file, **kwargs):
    """Loads the mesh file

    All kwargs passed to the pandas read_csv or read_excel

    Args:
        file (str) : Path to the mesh file.

    Returns:
        mesh (pandas DataFrame) : Pandas DataFrame of the loaded mesh.
    """
    if file.split(".")[-1] == "csv":
        return pd.read_csv(file, **kwargs)
    return pd.read_excel(file, **kwargs)


def save_mesh(mesh, file, **kwargs):
    """Loads the mesh file

    All kwargs passed to the pandas read_csv or read_excel

    Args:
        file (str) : Path to the mesh file.

    Returns:
        mesh (pandas DataFrame) : Pandas DataFrame of the loaded mesh.
    """
    if file.split(".")[-1] == "csv":
        return mesh.to_csv(file, **kwargs)
    return mesh.to_excel(file, engine="openpyxl", **kwargs)


def get_target_size(num_vessels, base=2, rounding="nearest"):
    """Gets the target number of vessels.

    Args:
        num_vessels (int) : Number of vessels.
        base (int, optional) : Base of the target. Defaults to 2.
        rounding (str, optional) : Rounding type to obtain the target size.
            "nearest" will round to the nearest base-N value.
            "ceil" will round up to the nearest base-N value.
            "floor" will round down to the nearest base-N value.
            Defaults to "nearest".

    Returns:
        target_size (int) : Desired target size.
    """
    power = math.log(num_vessels, base)
    if rounding == "ceil":
        return base ** math.ceil(power)
    elif rounding == "floor":
        return base ** math.floor(power)
    elif rounding == "nearest":
        bases = [base ** math.floor(power), base ** math.ceil(power)]

        def _abs_diff(x):
            return abs(x - num_vessels)

        return min(bases, key=_abs_diff)
    else:
        raise NotImplementedError(f"{rounding} rounding not recognised.")


def split_vessels(input_mesh, target_size, mesh_dict=None):
    """Splits the vessels into smaller vessels

    input_mesh (pandas DataFrame) : Pandas DataFrame of the mesh.
    target_size (int) : Target number of vessel sections.
    mesh_dict (dict, optional) : A dictionary containing the mesh structure.
        If None, will load a default from load_mesh_dict().
        Defaults to None.
    """

    if mesh_dict is None:
        md = load_mesh_dict()
    else:
        md = mesh_dict

    mesh = copy.deepcopy(input_mesh)
    mesh.is_copy = False

    idx = mesh[md["length"]].argmax()
    new_row = mesh.iloc[[idx]].copy()
    new_row.is_copy = False

    # Length
    l = mesh[md["length"]].iloc[idx]
    mesh[md["length"]].iat[idx] = l / 2
    new_row[md["length"]] = l / 2

    # Linearly increasing values (radius, beta, etc.)
    for key in list(md["linear_cols"].keys()):
        mid = (
            mesh[md["linear_cols"][key][1]].iat[idx] / 2
            + mesh[md["linear_cols"][key][0]].iat[idx] / 2
        )
        mesh[md["linear_cols"][key][1]].iat[idx] = mid
        new_row[md["linear_cols"][key][0]] = mid

    # Windkessel
    for col in md["windkessel"]:
        mesh[col].iat[idx] = -1

    # Terminal vessel status
    mesh[md["terminal"]].iat[idx] = 0

    # Name and index
    mesh[md["v_name"]].iat[idx] += "_1"
    new_row[md["v_name"]] += "_2"
    new_row[md["v_idx"]] = mesh.shape[0] + 1

    # Daughters
    mesh[md["daughters"][0]].iat[idx] = new_row[md["v_idx"]]
    for col in md["daughters"][1:]:
        mesh[col].iat[idx] = 0

    mesh = pd.concat((mesh, new_row), axis=0, ignore_index=True)

    if mesh.shape[0] < target_size:
        mesh = split_vessels(mesh, target_size, mesh_dict=md)

    return mesh


def remesh(mesh_file, save_dest=None, base=2, rounding="ceil", **kwargs):
    """Remeshes a file to a given base.

    All keyword arguments are passed to split_vessels().

    Args:
        mesh_file (str) : Path to the mesh file.
        save_dest (str, optional) : Path to save the re-meshed file.
            If None, doesn't save the re-meshed DataFrame.
            Defaults to None.
        base (int, optional) : Base of the target. Defaults to 2.
        rounding (str, optional) : Rounding type to obtain the target size.
            "ceil" will round up to the nearest base-N value.
            "nearest" will round to the nearest base-N value.
            "floor" will round down to the nearest base-N value.
            Defaults to "ceil".

    Returns:
        rtn_mesh (pandas dataframe) : Re-mesh mesh file loaded as a pandas DataFrame.
    """
    mesh = load_mesh(mesh_file)
    target_size = get_target_size(mesh.shape[0], base=base, rounding=rounding)

    if mesh.shape[0] > target_size:
        raise NotImplementedError(
            "A function that joins vessels has not been implemented yet."
        )
    if mesh.shape[0] < target_size:
        rtn_mesh = split_vessels(mesh, target_size, **kwargs)
    else:
        rtn_mesh = mesh

    if save_dest is not None:
        save_mesh(rtn_mesh, save_dest)

    return rtn_mesh
