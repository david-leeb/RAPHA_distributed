"""
Weight correction for (M)ROP data, applied before the compression
"""

import numpy as np
import torch


def weighting_correction(data, ROP_param, rapha=False):
    """
    Apply correction to natural and uniform weighting according to the ROP parameter to
    correct for ensure unit variance on the heuristic noise.

    :param data: The data dictionary containing the natural and uniform weights.
    :type data: dict
    :param ROP_param: The ROP parameters.
    :type ROP_param: dict
    :param rapha: If True, P is the number of RAPHA projections P*(P-1)/2, defaults to False
    :type rapha: bool, optional

    :return: The data dictionary containing corrected natural and uniform weights, and the
        total correction factor (needed to undo the correction for the classical residual).
    :rtype: Tuple[dict, torch.Tensor]
    """

    P = ROP_param["P"]
    if rapha:
        P = P * (P - 1) // 2
    M = ROP_param["M"]
    if ROP_param["weight_type"] == "natural":
        weight_corr_natural = np.sqrt(P * M / 2 / data["u"].numel())
        weight_corr_uniform = 1.0
    elif ROP_param["weight_type"] in ["uniform", "briggs"]:
        weight_corr_natural = np.sqrt(P * M / 2)
        weight_corr_uniform = 1 / torch.linalg.norm(data["nWimag"].squeeze().ravel())
    print(
        f"INFO: weighting correction applied: natural={weight_corr_natural}, uniform={weight_corr_uniform}",
        flush=True,
    )
    weight_corr_natural = torch.as_tensor(weight_corr_natural)
    weight_corr_uniform = torch.as_tensor(weight_corr_uniform)
    data["nW"] *= weight_corr_natural
    data["nWimag"] *= weight_corr_uniform
    return data, weight_corr_natural * weight_corr_uniform
