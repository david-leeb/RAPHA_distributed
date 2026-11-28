"""
Generate parameter dictionaries for measuemt operator, prox operator and optimiser
from input parameter dictionary.
"""

from typing import Any, Dict, Tuple
import os
import platform
import torch
import psutil


def set_imaging_params_ri(
    param_general: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Set parameters of measuemt operator, prox operator and optimiser for
    distributed wide-band RI imaging with uSARA.

    Args:
        param_general (dict): A dictionary containing general parameters
            (all sections of the configuration file merged).

    Returns:
        tuple: A tuple containing three dictionaries:
            - param_measop (dict): A dictionary containing parameters for the measurement operator.
            - param_proxop (dict): A dictionary containing parameters for the prox operator.
            - param_optimiser (dict): A dictionary containing parameters for the optimiser.
    """
    # initialisation
    param_measop = {}
    param_proxop = {}
    param_optimiser = {}

    # parameters shared by all algorithms
    param_optimiser["algorithm"] = param_general["algorithm"]
    assert param_optimiser["algorithm"] == "usara", "only uSARA is implemented."
    param_optimiser["data_file"] = param_general["data_file"]
    param_optimiser["src_name"] = param_general.get("src_name", None)
    # set default values
    param_optimiser["flag_imaging"] = param_general.get("flag_imaging", True)
    param_proxop["verbose"] = param_general.get("verbose", True)
    param_optimiser["verbose"] = param_general.get("verbose", True)

    # image size
    if (
        param_general.get("im_dim_x", None)
        and param_general["im_dim_x"] >= 1
        and param_general.get("im_dim_y", None)
        and param_general["im_dim_y"] >= 1
    ):
        param_measop["img_size"] = (
            int(param_general["im_dim_x"]),
            int(param_general["im_dim_y"]),
        )
    else:
        param_measop["img_size"] = (512, 512)

    # phase centre shift (in pixels) and constant visibility offset
    param_measop["dl_shift"] = int(param_general.get("dl_shift", None) or 0)
    param_measop["dm_shift"] = int(param_general.get("dm_shift", None) or 0)
    param_measop["vis_remove"] = param_general.get("vis_remove", None) or 0

    # channels and antennas
    param_measop["nfreqs"] = param_general.get("nfreqs", None)
    param_measop["freq_num"] = param_general.get("freq_num", None)
    param_measop["Q"] = param_general.get("Q", None)

    # image pixel size
    if param_general.get("im_pixel_size", None) and param_general["im_pixel_size"] > 0.0:
        param_measop["im_pixel_size"] = param_general["im_pixel_size"]
    else:
        param_measop["im_pixel_size"] = None
    # super-resolution factor
    if param_general.get("superresolution", None) and param_general["superresolution"] >= 1.0:
        param_measop["superresolution"] = float(param_general["superresolution"])
    else:
        param_measop["superresolution"] = 1.0

    # weighting
    param_measop["flag_data_weighting"] = param_general.get("flag_data_weighting", True)
    if param_general.get("weight_type", None) in ["briggs", "uniform", "natural"]:
        param_measop["weight_type"] = param_general["weight_type"]
    else:
        param_measop["weight_type"] = "briggs"
    if param_general.get("weight_robustness", None):
        param_measop["weight_robustness"] = float(param_general["weight_robustness"])
    else:
        param_measop["weight_robustness"] = 0.0

    # power-law sky spectrum: None, a fixed spectral index, or "auto" (fitted from pilot runs)
    spectral_index = param_general.get("spectral_index", None)
    if spectral_index in ("none", [], None):
        param_measop["spectral_index"] = None
    elif spectral_index == "auto":
        param_measop["spectral_index"] = "auto"
    else:
        param_measop["spectral_index"] = float(spectral_index)
    param_measop["spectral_pilot_itr"] = int(param_general.get("spectral_pilot_itr", 100))
    param_measop["spectral_pilot_rounds"] = int(param_general.get("spectral_pilot_rounds", 3))

    # NUFFT and w-stacking
    nufft_num_plans = param_general.get("nufft_num_plans")
    if nufft_num_plans in ("none", None):
        param_measop["nufft_num_plans"] = None
    else:
        param_measop["nufft_num_plans"] = int(nufft_num_plans)
    # "auto": distribute whole w-stacks over the GPUs if every GPU gets at least 2 stacks
    param_measop["wstack_partition"] = param_general.get("wstack_partition", "auto")
    param_measop["wstack_cost"] = param_general.get("wstack_cost", None)
    param_measop["wstack_cache"] = param_general.get("wstack_cache", True)

    # MROP
    param_measop["ROP_type"] = param_general.get("ROP_type", None)
    param_measop["use_ROP"] = False
    if param_measop["ROP_type"] in ["none", None]:
        param_measop["ROP_type"] = None
        param_measop["ROP_param"] = None
    elif param_measop["ROP_type"] == "MROP":
        param_measop["use_ROP"] = True
        # P, M_B, M_K are computed from the data dimensions (solve_epsilon_same_aa)
        param_measop["ROP_param"] = {
            "ROP_type": param_measop["ROP_type"],
            "N_ratio": param_general.get("ROP_N_ratio", 1.0),
            "epsilon_n": param_general.get("ROP_epsilon_n", 1.0),
            "Q": param_general.get("ROP_Q", None),
            "B": param_general.get("ROP_B", None),
            "rv_type": param_general.get("ROP_rv_type", "unitary"),
            "ROP_seed": param_general.get("ROP_seed", 1),
            "weight_type": param_measop["weight_type"],
        }
        assert param_measop["ROP_param"]["rv_type"] in [
            "unitary",
            "gaussian",
        ], "ROP_rv_type has to be 'unitary' or 'gaussian'."
    else:
        raise ValueError(
            f"argument ROP_type {param_measop['ROP_type']} not supported. " "Please use 'MROP' or 'none'."
        )

    # computing resources
    # number of threads
    if platform.system() != "Darwin":  # not on macOS
        avail_cpus = len(psutil.Process().cpu_affinity())
        if param_general.get("ncpus", None) and param_general["ncpus"] >= 1:
            request_cpus = min(avail_cpus, int(param_general["ncpus"]))
            torch.set_num_threads(request_cpus)
            if param_optimiser["verbose"]:
                print(f"INFO: avaiable cpus {avail_cpus}, request cpus {request_cpus}")
        else:
            torch.set_num_threads(avail_cpus)
            if param_optimiser["verbose"]:
                print(f"INFO: avaiable cpus {avail_cpus}")
    # device of the prox operator (the measurement operator always runs on the GPU of each rank)
    list_devices = []
    if torch.cuda.is_available():
        list_devices.append("cuda")
    list_devices.append("cpu")
    if param_general.get("prox_device", None) and param_general["prox_device"] in list_devices:
        param_proxop["device"] = torch.device(param_general["prox_device"])
    else:
        param_proxop["device"] = torch.device(list_devices[0])

    # max number of iterations
    if param_general.get("im_max_itr", None) and param_general["im_max_itr"] > 0:
        param_optimiser["im_max_itr"] = int(param_general["im_max_itr"])
    else:
        param_optimiser["im_max_itr"] = 2000
    # min number of iterations
    if param_general.get("im_min_itr", None) and param_general["im_min_itr"] > 0:
        param_optimiser["im_min_itr"] = int(param_general["im_min_itr"])
    else:
        param_optimiser["im_min_itr"] = 200
    # image variation tolerance
    if param_general.get("im_var_tol", None) and param_general["im_var_tol"] > 0:
        param_optimiser["im_var_tol"] = float(param_general["im_var_tol"])
    else:
        param_optimiser["im_var_tol"] = 1e-5

    # data type
    if param_general.get("meas_dtype", None) and param_general.get("meas_dtype") in [
        "float",
        "float32",
        "single",
    ]:
        param_measop["dtype"] = torch.float
    else:
        param_measop["dtype"] = torch.double
    if param_general.get("prox_dtype", None) and param_general.get("prox_dtype") in [
        "double",
        "float64",
    ]:
        param_proxop["dtype"] = torch.double
    else:
        param_proxop["dtype"] = torch.float

    if param_general.get("groundtruth", None) and os.path.isfile(param_general["groundtruth"]):
        param_optimiser["groundtruth"] = param_general["groundtruth"]
    else:
        param_optimiser["groundtruth"] = None

    # parameters of uSARA
    # heuristic regularisation parameter scale
    if param_general.get("heu_reg_param_scale", None) and param_general["heu_reg_param_scale"] > 0:
        param_optimiser["heu_reg_param_scale"] = float(param_general["heu_reg_param_scale"])
    else:
        param_optimiser["heu_reg_param_scale"] = 1.0

    param_optimiser["reweighting_save"] = param_general.get("reweighting_save", False)
    if param_general.get("im_max_outer_itr", None) and param_general["im_max_outer_itr"] >= 1:
        param_optimiser["im_max_outer_itr"] = int(param_general["im_max_outer_itr"])
    else:
        param_optimiser["im_max_outer_itr"] = 20
    if param_general.get("im_var_outer_tol", None) and param_general["im_var_outer_tol"] > 0:
        param_optimiser["im_var_outer_tol"] = float(param_general["im_var_outer_tol"])
    else:
        param_optimiser["im_var_outer_tol"] = 1e-3

    # set path for saving results
    if not param_general.get("src_name", None):
        param_general["src_name"] = os.path.splitext(os.path.basename(param_general["data_file"]))[0]
    if not param_general.get("result_path", None):
        param_general["result_path"] = os.path.join(".", "results")
    param_optimiser["result_path"] = os.path.join(param_general["result_path"], param_general["src_name"])
    os.makedirs(param_optimiser["result_path"], exist_ok=True)

    file_prefix = (
        "uSARA_heuRegScale_" + str(param_optimiser["heu_reg_param_scale"]) + "_"
        + "chs" + "_" + str(param_general["nfreqs"]) + "_"
    )
    if param_general.get("run_id", None):
        file_prefix += "runID_" + str(param_general["run_id"]) + "_"
    param_optimiser["file_prefix"] = file_prefix

    return (
        dict(sorted(param_measop.items())),
        dict(sorted(param_proxop.items())),
        dict(sorted(param_optimiser.items())),
    )
