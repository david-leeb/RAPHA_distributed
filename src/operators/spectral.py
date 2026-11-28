"""
Power-law sky spectrum x * (nu/nu0)^alpha for measurement operators built on a WStackNUFFT
"""

import numpy as np
import torch
import torch.distributed as dist


@torch.no_grad()
def fit_spectral_index(meas_op, x, meas, lo=-3.0, hi=2.0, n_iter=24):
    """
    alpha minimising ||meas - Phi_alpha x||^2 for a fixed image x (golden-section search).
    The spectrum is normalised to a constant weighted gain during the fit, so alpha only
    changes its shape (x is a grey, band-averaged model). The operator is not modified.
    The fitted alpha is relative to the spectral index already applied to the operator.
    Needs log(nu/nu0) per visibility in the WStackNUFFT ("logf" in the w-stack data).

    :param meas_op: The measurement operator (WStackNUFFT or RAPHAOperator).
    :type meas_op: DistMeasOp
    :param x: The image (used on rank 0, broadcast inside).
    :type x: torch.Tensor
    :param meas: The measurements, in the layout of meas_op.
    :type meas: torch.Tensor
    :param lo: Lower end of the search interval, defaults to -3.0
    :type lo: float, optional
    :param hi: Upper end of the search interval, defaults to 2.0
    :type hi: float, optional
    :param n_iter: Number of golden-section iterations, defaults to 24
    :type n_iter: int, optional

    :return: The fitted spectral index (same on all ranks).
    :rtype: float
    """
    nufft = meas_op.visibility_operator()
    dist.broadcast(x, src=0)
    g = nufft._GA_local(x).view(-1)                      # model visibilities in w-layout, current alpha
    lf = nufft._logf.view(-1)
    w2 = nufft.data_weight_sq()
    w2_sum = w2.sum().view(1)
    dist.all_reduce(w2_sum)

    def gain(a):
        """weighted rms gain of the spectrum (nu/nu0)^a"""
        t = (w2 * torch.exp(2 * a * lf.double())).sum().view(1)
        dist.all_reduce(t)
        return float(torch.sqrt(t / w2_sum).item())

    def misfit(a):
        """data misfit of the normalised model with spectral index a"""
        v = (g * (torch.exp(a * lf) / gain(a))).view(1, 1, -1)
        return meas_op.data_misfit(meas, meas_op.from_visibilities(nufft._ex.w_to_ch(v)))

    phi = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = misfit(c), misfit(d)
    for _ in range(n_iter):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a); fc = misfit(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a); fd = misfit(d)
    return (a + b) / 2


@torch.no_grad()
def set_spectral_index(meas_op, alpha, release=True):
    """
    Scale the operator by (nu/nu0)^alpha, same as a fixed spectral_index in the config.
    Repeated calls multiply, i.e. the spectral indices add up.

    :param meas_op: The measurement operator (WStackNUFFT or RAPHAOperator).
    :type meas_op: DistMeasOp
    :param alpha: The spectral index to apply.
    :type alpha: float
    :param release: If True, free log(nu/nu0) afterwards (no further fit possible), defaults to True
    :type release: bool, optional
    """
    nufft = meas_op.visibility_operator()
    nufft.scale_data_weight(torch.exp(alpha * nufft._logf))
    meas_op.reset_op_norm()          # forces a new power iteration
    if release:
        nufft._logf = None           # applied for the last time; frees the memory
