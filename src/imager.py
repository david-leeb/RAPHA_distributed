"""
Prepare proper measurement operator, prior and algorithm for imaging task
"""

import gc
from typing import Dict
import torch
import torch.distributed as dist
import numpy as np
from astropy.io import fits

from .data.io import load_dataset, loaded_channel_freqs
from .data.weighting_correction import weighting_correction
from .operators.solve_epsilon import solve_epsilon_same_aa
from .operators.wstack_nufft import WStackNUFFT
from .operators.rapha import RAPHAOperator
from .operators.spectral import fit_spectral_index, set_spectral_index
from .parallel.gpu_utils import (
    broadcast_object,
    scatter_channel_data, assign_channels_striped, scatter_wstack_data
)
from .parallel.vis_exchange import build_vis_exchange
from .parallel.wstacking import compute_global_w_stacking, process_device_global, wstack_cache_path
from .prox.prox_op_sara import ProxOpSARAPos
from .solvers.fb_sara_dist import FBSARADist

#! Crucial to avoid underflow for single precision
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

torch.backends.cudnn.benchmark = True


def _set_rop_dimensions(data: Dict, param_measop: Dict, param_optimiser: Dict) -> None:
    """
    Compute the MROP dimensions (P, M_B, M_K) from the data size (rank 0).

    Fills in Q and B in param_measop["ROP_param"] if they are not given, adds P, M_B, M_K and M,
    and appends the MROP parameters to param_optimiser["file_prefix"].
    """
    if param_measop["ROP_param"]["Q"] is None:
        assert "Q" in data, "number of anntennas Q is not in data and not provided"
        param_measop["ROP_param"]["Q"] = int(data["Q"])

    N = int(np.prod(param_measop["img_size"]))
    K = int(data["nFreqs"])
    V = int(param_measop["ROP_param"]["Q"] * (param_measop["ROP_param"]["Q"] - 1) // 2)

    if param_measop["ROP_param"]["B"] is None:
        if "flag" in data and data["flag"] is not None and "B" not in data:
            data["B"] = data["flag"].shape[-1] / V
        assert "B" in data, "number of snapshots B is not in data and not provided"
        param_measop["ROP_param"]["B"] = int(data["B"])
        print("INFO: B set to ", int(data["B"]))

    B = int(data["B"] / data["nFreqs"])
    Q = int(param_measop["ROP_param"]["Q"])

    print(f"INFO: Original dimensions: N = {N}, Q = {Q}, K = {K}, B = {B}, N_ratio = {param_measop['ROP_param']['N_ratio']}.")
    epsilon, P_Q, M_B, M_K = solve_epsilon_same_aa(N, param_measop["ROP_param"]["Q"], B, K, N_ratio=param_measop["ROP_param"]["N_ratio"], n=param_measop["ROP_param"]["epsilon_n"], verbose=True)
    print(f"INFO: Calculated epsilon for MROP modulation dimensions: {epsilon:.4f} (epsilon = (N / Q^2VK)^(1/4)).")

    param_measop["ROP_param"]["M_K"] = M_K
    param_measop["ROP_param"]["M_B"] = M_B
    param_measop["ROP_param"]["P"] = P_Q
    param_measop["ROP_param"]["M"] = M_K * M_B
    print(f"INFO: MROP set with P = {param_measop['ROP_param']['P']}, M_K = {param_measop['ROP_param']['M_K']}, M_B = {param_measop['ROP_param']['M_B']}, M = {param_measop['ROP_param']['M']}.")
    print(f"INFO: P(P-1)/2 * M / N = {P_Q * (P_Q - 1) / 2 * param_measop['ROP_param']['M'] / N:.4f}", flush=True)

    # Add ROP specific parameters to file prefix
    param_optimiser["file_prefix"] = param_optimiser["file_prefix"] + (
        "N_ratio_" + str(param_measop["ROP_param"]["N_ratio"]) +
        "_epsilon_n_" + str(param_measop["ROP_param"]["epsilon_n"]) +
        "_P_" + str(P_Q) + "_MB_" + str(M_B) + "_MK_" + str(M_K) + "_"
    )


def _apply_spectral_index(data: Dict, param_measop: Dict, data_file: str) -> None:
    """
    Power-law sky spectrum (rank 0): the operator predicts x * (nu/nu0)^alpha per channel.

    A fixed spectral index scales the data weights nW; for "auto", log(nu/nu0) per visibility is
    stored in data["logf"] so that alpha can be fitted after the pilot reconstructions.
    """
    freqs = loaded_channel_freqs(data_file, param_measop["freq_num"], param_measop["nfreqs"])
    assert freqs.size == int(data["nFreqs"]), "channel frequencies do not match the loaded channels"
    nu0 = float(freqs.mean())
    counts = np.diff(np.asarray(data["chan_offsets"]))
    if param_measop["spectral_index"] == "auto":
        # log(nu/nu0) per visibility; alpha is fitted after short pilot reconstructions
        data["logf"] = torch.as_tensor(np.repeat(np.log(freqs / nu0), counts), dtype=data["nW"].dtype).view(1, 1, -1)
        print(f"INFO: power-law sky spectrum, alpha fitted from pilot runs, nu0={nu0 / 1e6:.3f} MHz", flush=True)
    else:
        alpha = float(param_measop["spectral_index"])
        scale = torch.as_tensor(np.repeat((freqs / nu0) ** alpha, counts), dtype=data["nW"].dtype).view(1, 1, -1)
        data["nW"] = data["nW"] * scale
        print(f"INFO: power-law sky spectrum alpha={alpha}, nu0={nu0 / 1e6:.3f} MHz "
              f"(scale {scale.min().item():.3f}..{scale.max().item():.3f})", flush=True)


def build_measurement_operator(param_optimiser: Dict, param_measop: Dict, rank: int, world_size: int, device: torch.device):
    """
    Load the data on rank 0, distribute it and build the distributed measurement operator.

    Rank 0 loads the data, computes the imaging weights, the MROP dimensions and the w-stacks.
    The visibilities are then distributed in the ch-layout (data) and the w-layout (NUFFT), every
    rank builds the NUFFT sub-operators of its w-stacks, and the operator is created:
    WStackNUFFT for classical imaging, RAPHAOperator (WStackNUFFT + MROP) if ROP is used.

    Args:
        param_optimiser (dict): Parameters of the optimiser ('data_file' and 'file_prefix' are used,
            'file_prefix' is extended with the reconstruction method).
        param_measop (dict): Parameters of the measurement operator.
        rank (int): Rank of this process.
        world_size (int): Number of processes (GPUs).
        device (torch.device): GPU of this process.

    Returns:
        dict: meas_op (the measurement operator), meas (measurements in the layout of meas_op),
            y_local (visibilities of this rank, ch-layout), weight_corr (ROP weight correction or None)
            spectral_auto (True if the spectral index still has to be fitted) and
            wstack_partition (True if the w-stacks are distributed over the GPUs).
    """
    is_root = rank == 0

    # Add reconstruction method to file prefix
    use_ROP = param_measop["use_ROP"]
    param_optimiser["file_prefix"] = (str(param_measop["ROP_param"]["ROP_type"]) if use_ROP else "classical") + "_" + param_optimiser["file_prefix"]

    data = None
    metadata = None
    weight_corr = None
    if is_root:
        # Load dataset on the CPU
        data = load_dataset(
            data_path=param_optimiser["data_file"],
            Q=param_measop["Q"],
            super_resolution=param_measop["superresolution"],
            image_pixel_size=param_measop["im_pixel_size"],
            img_size=param_measop["img_size"],
            nfreqs=param_measop["nfreqs"],
            freq_num=param_measop["freq_num"],
            data_weighting=param_measop["flag_data_weighting"],
            weight_type=param_measop["weight_type"],
            weight_robustness=param_measop["weight_robustness"],
            vis_remove=param_measop["vis_remove"],
            dl_shift=param_measop["dl_shift"],
            dm_shift=param_measop["dm_shift"],
            dtype=param_measop["dtype"],
            device=torch.device("cpu"),
        )

        # Default to no weight correction, only applied for ROP
        if use_ROP:
            _set_rop_dimensions(data, param_measop, param_optimiser)
            data, weight_corr = weighting_correction(data, param_measop["ROP_param"], rapha=True)
            torch.cuda.empty_cache()

        data["y"] = data["y"] * data["nW"] * data["nWimag"]

        # power-law sky spectrum: the operator predicts x * (nu/nu0)^alpha per channel; the data stay unchanged
        if param_measop["spectral_index"] is not None:
            _apply_spectral_index(data, param_measop, param_optimiser["data_file"])

        cache_path = None
        if param_measop["wstack_cache"]:
            cache_path = wstack_cache_path(param_optimiser["data_file"], param_measop, data["image_pixel_size"])
        data = compute_global_w_stacking(data, param_measop, cache_path=cache_path)

        # Needed on every device
        metadata = dict(
            nFreqs=int(data["nFreqs"]),
            Q=int(data["Q"]),
            B=int(data.get("B", 0)),
            B_per_ch=int(data.get("B_per_ch", 0)),
            image_pixel_size=float(data["image_pixel_size"]),
            fov_radians=data["fov_radians"],
            num_wstacks=int(data["num_wstacks"]),
            n_vis_total=int(data["u"].shape[-1]),
            chan_offsets=[int(x) for x in data["chan_offsets"]],
            w_center=data["w_center"].tolist(),
        )

    metadata = broadcast_object(metadata, src=0)
    if use_ROP:
        param_measop["ROP_param"] = broadcast_object(
            param_measop["ROP_param"] if is_root else None, src=0
        )
        weight_corr = broadcast_object(weight_corr if is_root else None, src=0)
        weight_corr = weight_corr.to(device=device, dtype=param_measop["dtype"])

    channel_lists = assign_channels_striped(metadata["nFreqs"], world_size)

    w_center = torch.tensor(metadata["w_center"], dtype=param_measop["dtype"], device=device)

    # Distribute w-stacks across ranks ("auto": only if every rank gets at least 2 stacks)
    wstack_partition = param_measop["wstack_partition"]
    if wstack_partition == "auto":
        wstack_partition = metadata["num_wstacks"] >= 2 * world_size
    data = data if is_root else {}
    vis_exchange = build_vis_exchange(
        data["stack_idx"] if is_root else None, metadata["chan_offsets"], channel_lists,
        metadata["num_wstacks"], device, wstack=wstack_partition,
        stack_cost=param_measop["wstack_cost"],
    )

    complex_dtype = torch.complex128 if param_measop["dtype"] == torch.float64 else torch.complex64
    dtypes = {
        "u": param_measop["dtype"], "v": param_measop["dtype"],
        "nW": param_measop["dtype"], "nWimag": param_measop["dtype"],
        "y": complex_dtype,
    }
    spectral_auto = param_measop["spectral_index"] == "auto"
    w_keys = ["u", "v", "nW", "nWimag"] + (["logf"] if spectral_auto else [])
    if spectral_auto:
        dtypes["logf"] = param_measop["dtype"]
    data = scatter_wstack_data(data, w_keys, vis_exchange, device, dtypes, src=0)
    data = scatter_channel_data(data, ["y"], channel_lists, metadata["chan_offsets"], device, dtypes, src=0)
    torch.cuda.empty_cache()

    if is_root:
        del data["u"], data["v"], data["w"], data["y"], data["stack_idx"]
        data.pop("logf", None)
        vis_exchange.w_ids = None
        gc.collect()

    w_stack_data = process_device_global(device, data, param_measop, metadata["fov_radians"], w_center, vis_exchange, rank=rank)
    gc.collect()
    torch.cuda.empty_cache()

    # Classical operator; RAPHA adds the MROP compression on top of it
    meas_op = WStackNUFFT(
        img_size=param_measop["img_size"],
        w_stack_data=w_stack_data,
        vis_exchange=vis_exchange,
        rank=rank,
        world_size=world_size,
        real_flag=True,
        device=device,
        dtype=param_measop["dtype"],
    )
    if use_ROP:
        meas_op = RAPHAOperator(
            meas_op,
            num_chs=metadata["nFreqs"],
            ROP_param=param_measop["ROP_param"],
            ant1=data["ant1"] if is_root else None,
            ant2=data["ant2"] if is_root else None,
            batches=data["batches"] if is_root else None,
            verbose=is_root,
        )
    torch.cuda.empty_cache()

    # Compressed data are the same on every rank
    y_local = data["y_dev"].to(device=device, dtype=meas_op.get_data_type_meas())
    meas = y_local.view(1, 1, -1)
    if use_ROP:
        meas, compression_ratio = meas_op.compress_data(y_local)
        if is_root:
            param_optimiser["file_prefix"] += f"cr_{compression_ratio:.2f}_"

    del data["u_dev"], data["v_dev"], data["nW_dev"], data["nWimag_dev"], data["y_dev"]
    data.pop("logf_dev", None)
    w_stack_data.pop("logf", None)
    gc.collect()
    torch.cuda.empty_cache()

    return dict(
        meas_op=meas_op,
        meas=meas,
        y_local=y_local.view(1, 1, -1),
        weight_corr=weight_corr,
        spectral_auto=spectral_auto,
        wstack_partition=bool(wstack_partition),
    )


def imager(param_optimiser: Dict, param_measop: Dict, param_proxop: Dict, rank: int, world_size: int, device: torch.device) -> None:
    """
    Distributed imager for wide-band RI imaging with uSARA.

    This function prepares the measurement operator (classical w-stacked NUFFT or RAPHA), the
    SARA prior and the uSARA algorithm, fits the spectral index from pilot runs if
    'spectral_index' is "auto", and runs the imaging if 'flag_imaging' is set in 'param_optimiser'.

    Args:
        param_optimiser (dict): A dictionary containing the parameters for the optimiser.
            It includes parameters like 'algorithm', 'im_min_itr', 'im_max_itr', 'im_var_tol',
            'heu_reg_param_scale', 'im_max_outer_itr', 'im_var_outer_tol', 'result_path',
            'file_prefix', 'verbose', and 'flag_imaging'.
        param_measop (dict): A dictionary containing the parameters for the measurement operator.
            It includes parameters like 'img_size', 'im_pixel_size', 'superresolution', 'nfreqs',
            'flag_data_weighting', 'weight_type', 'spectral_index', 'use_ROP', 'ROP_param', 'dtype'
            and the w-stacking settings.
        param_proxop (dict): A dictionary containing the parameters for the proximal operator.
            It includes parameters like 'device', 'dtype', and 'verbose'.
        rank (int): Rank of this process.
        world_size (int): Number of processes (GPUs).
        device (torch.device): GPU of this process.
    """

    is_root = rank == 0
    if param_measop["nfreqs"] < world_size:
        raise ValueError(f"number of channels ({param_measop['nfreqs']}) has to be at least the number of GPUs ({world_size})")

    setup = build_measurement_operator(param_optimiser, param_measop, rank, world_size, device)
    meas_op = setup["meas_op"]

    prox_op_sara = ProxOpSARAPos(
        param_measop["img_size"],
        device=param_proxop["device"],
        dtype=param_proxop["dtype"],
        verbose=param_proxop["verbose"] and is_root,
        rank=rank,
        world_size=world_size,
    )
    torch.cuda.empty_cache()

    fb_args = (setup["meas"], meas_op, prox_op_sara)
    fb_kwargs = dict(
        rank=rank,
        y_uncompressed=setup["y_local"] if meas_op.compressed else None,
        weight_correction=setup["weight_corr"],
        im_min_itr=param_optimiser["im_min_itr"],
        im_max_itr=param_optimiser["im_max_itr"],
        im_var_tol=param_optimiser["im_var_tol"],
        heu_reg_scale=param_optimiser["heu_reg_param_scale"],
        im_max_itr_outer=param_optimiser["im_max_outer_itr"],
        im_var_tol_outer=param_optimiser["im_var_outer_tol"],
        save_pth=param_optimiser["result_path"],
        file_prefix=param_optimiser["file_prefix"],
        reweight_save=param_optimiser["reweighting_save"],
        verbose=param_optimiser["verbose"] and is_root
    )

    # spectral index: repeated short pilot reconstruction (one major cycle) -> fit
    if setup["spectral_auto"]:
        n_pilot = param_measop["spectral_pilot_itr"]
        n_rounds = param_measop["spectral_pilot_rounds"]
        alpha = 0.0
        for rnd in range(n_rounds):
            pilot = FBSARADist(*fb_args, **{**fb_kwargs, "im_min_itr": n_pilot, "im_max_itr": n_pilot,
                                            "im_max_itr_outer": 1, "reweight_save": False, "verbose": False})
            pilot.initialisation()
            pilot.run()
            x = pilot._model if is_root else torch.empty(1, 1, *param_measop["img_size"], dtype=meas_op.get_data_type(), device=device)
            d_alpha = fit_spectral_index(meas_op, x.to(dtype=meas_op.get_data_type()), setup["meas"])   # relative to current alpha
            alpha += d_alpha
            set_spectral_index(meas_op, d_alpha, release=(rnd == n_rounds - 1))
            prox_op_sara.reset()                   # the prox warm-starts from its dual; start clean
            del pilot, x
            gc.collect(); torch.cuda.empty_cache()
            if is_root:
                print(f"INFO: pilot round {rnd + 1}/{n_rounds}: alpha = {alpha:.3f}", flush=True)

    optimiser = FBSARADist(*fb_args, **fb_kwargs)
    torch.cuda.empty_cache()

    # imaging
    if param_optimiser["flag_imaging"]:
        # initialisation
        optimiser.initialisation()

        # run imaging loop
        optimiser.run()

        # finalisation
        optimiser.finalisation()

        # calculate final metrics
        img_residual = None
        if param_optimiser["verbose"]:
            img_residual = optimiser.get_residual_image()

        if param_optimiser["verbose"] and is_root:
            img_model = optimiser.get_model_image()
            img_dirty = optimiser.get_dirty_image()
            psf = optimiser.get_psf()

            img_residual_std = np.std(img_residual).item()
            img_residual_std_noramalised = img_residual_std / psf.max().item()
            img_residual_ratio = np.linalg.norm(img_residual.flatten()) / np.linalg.norm(img_dirty.flatten())
            print(
                "INFO: The standard deviation of the final",
                f"residual dirty image is {img_residual_std}",
            )
            print(
                "INFO: The standard deviation of the normalised",
                f"final residual dirty image is {img_residual_std_noramalised}",
            )
            print(
                "INFO: The ratio between the norm of the residual",
                f"and the dirty image: ||residual|| / || dirty || = {img_residual_ratio}",
            )

            if param_optimiser["groundtruth"]:
                img_gdth = fits.getdata(param_optimiser["groundtruth"]).astype(np.double)
                rsnr = 20 * np.log10(
                    np.linalg.norm(img_gdth.flatten())
                    / np.linalg.norm(img_gdth.flatten() - img_model.flatten())
                )
                print(
                    "INFO: The signal-to-noise ratio of the final",
                    f"reconstructed image is {rsnr} dB",
                )

        # GPU memory per rank
        if param_optimiser["verbose"]:
            free, total = torch.cuda.mem_get_info(device)
            driver_used = (total - free) / 1024**3
            torch_reserved = torch.cuda.memory_reserved(device) / 1024**3
            dist.barrier()
            print(
                f"rank={rank} driver_used={driver_used:.2f} GB torch_reserved={torch_reserved:.2f} GB "
                f"non-torch={driver_used - torch_reserved:.2f} GB",
                flush=True,
            )
