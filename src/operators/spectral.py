import numpy as np
import torch
import torch.distributed as dist


@torch.no_grad()
def fit_spectral_index(self, x, meas, lo=-3.0, hi=2.0, n_iter=24):
    """
    alpha minimising ||meas - Phi_alpha x||^2 for a fixed image x (golden-section search).
    The spectrum is normalised to a constant weighted gain during the fit, so alpha only
    changes its shape (x is a grey, band-averaged model). The operator is not modified.
    """
    dist.broadcast(x, src=0)
    g = self._GA_local(x).view(-1)                      # model visibilities, alpha = 0
    lf = self._logf.view(-1)
    w2 = torch.cat([op._data_weight.abs().square().reshape(-1) for op in self._wstack_meas_ops]).double()
    w2_sum = w2.sum().view(1); dist.all_reduce(w2_sum)
    y_w = None if self.use_ROP else self._ex.ch_to_w(meas).view(-1)

    def gain(a):
        t = (w2 * torch.exp(2 * a * lf.double())).sum().view(1); dist.all_reduce(t)
        return float(torch.sqrt(t / w2_sum).item())

    def misfit(a):
        v = (g * (torch.exp(a * lf) / gain(a))).view(1, 1, -1)
        if self.use_ROP:
            zz = self.MROP_local(self.symmetrisation(self._ex.w_to_ch(v))).contiguous()
            dist.all_reduce(zz)
            return float((meas.reshape(-1) - zz.view(-1)).abs().double().square().sum().item())
        r = (y_w - v.view(-1)).abs().double().square().sum().view(1); dist.all_reduce(r)
        return float(r.item())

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
def set_spectral_index(self, alpha, release=True):
    """Scale the operator by (nu/nu0)^alpha, same as a fixed spectral_index in the config."""
    for k, op in enumerate(self._wstack_meas_ops):
        op._data_weight = op._data_weight * torch.exp(alpha * self._logf[self._ex.stack_slice(k)]).view(1, 1, -1)
    self._op_norm = None     # forces a new power iteration
    if release:
        self._logf = None        # applied once; frees the memory