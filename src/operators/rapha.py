"""
RAPHA measurement operator: w-stacked NUFFT followed by MROP compression
"""

import numpy as np
import torch
import torch.distributed as dist
import nvtx

from .base import DistMeasOp
from .wstack_nufft import WStackNUFFT
from ..parallel.gpu_utils import send_tensor, recv_tensor


class RAPHAOperator(DistMeasOp):
    r"""
    RAPHA measurement operator: Modulated Rank-One Projection (MROP) of the visibilities
    computed by a WStackNUFFT, distributed over the channels.

    MROP is a recently proposed data dimensionality reduction technique for radio interferometry.
    It consists of:
    - projecting the symmetrised visibility matrix at each time instant, or batch,
    i.e. the covariance matrix :math:`C \in \mathbb{C}^{Q \times Q}` of the visibility, to a rank-one matrix :math:`\alpha \beta^*`,
    where :math:`\alpha \in \mathbb{C}^{Q \times P}` and :math:`\beta` can be either complex Gaussian random variable
    or unitary random variable,
    - and modulating the resulting ROP vector at each batch with modulation vector :math:`\gamma \in \mathbb{C}^{M \times B}`,
    where :math:`\gamma` is a random variable taking values in :math:`\{-1, 1\}`.

    MROP reduces the data size from :math:`\mathcal{O}(Q^2 B)` to :math:`\mathcal{O}(PM)`. MROP has been validated on
    simulated VLA and MeerKAT data to show that when :math:`PM = N`,
    where :math:`N` is the number of pixels in the image of interest,
    imaging from MROPed data reach the same quality as imaging from the uncompressed data.

    The operator holds a WStackNUFFT for the visibilities and only adds the compression:
    forward_op(x) = compress(nufft.forward_op(x)), adjoint_op(z) = nufft.adjoint_op(compress_adjoint(z)).
    Every rank compresses the visibilities of its own channels and the partial results are summed
    on all ranks (all-reduce), so the compressed data are the same on every rank.
    """

    compressed = True

    def __init__(
        self,
        nufft: WStackNUFFT,
        num_chs: int,
        ROP_param: dict,
        ant1: torch.Tensor = None,
        ant2: torch.Tensor = None,
        batches: torch.Tensor = None,
        verbose: bool = True,
    ) -> None:
        """
        Initialize the RAPHA operator.

        :param nufft: The w-stacked NUFFT operator that computes the visibilities.
        :type nufft: WStackNUFFT
        :param num_chs: Number of frequency channels.
        :type num_chs: int
        :param ROP_param: The ROP parameters (ROP_type, B, Q, P, M_K, M_B, rv_type, ROP_seed).
        :type ROP_param: dict
        :param ant1: First antenna of every visibility (only needed on rank 0), defaults to None
        :type ant1: torch.Tensor, optional
        :param ant2: Second antenna of every visibility (only needed on rank 0), defaults to None
        :type ant2: torch.Tensor, optional
        :param batches: Global batch (snapshot) index of every visibility (only needed on rank 0), defaults to None
        :type batches: torch.Tensor, optional
        :param verbose: If True, print information about the ROP setup, defaults to True
        :type verbose: bool, optional
        """
        super().__init__(
            nufft._img_size,
            nufft.rank,
            nufft.world_size,
            real_flag=nufft._real_flag,
            device=nufft.device,
            dtype=nufft._dtype,
        )
        self.nufft = nufft
        self.num_chs = num_chs
        self.N_vis = nufft.N_vis
        self.verbose = verbose

        self._init_rop(ROP_param, ant1=ant1, ant2=ant2, batches=batches)

    def visibility_operator(self):
        """
        The visibilities are computed by the w-stacked NUFFT.
        """
        return self.nufft

    def from_visibilities(self, y_ch: torch.Tensor) -> torch.Tensor:
        """
        RAPHA measurements are the compressed visibilities.
        """
        return self.compress(y_ch)

    @nvtx.annotate()
    def adjoint_op(self, z: torch.Tensor) -> torch.Tensor:
        """
        Adjoint operator: compressed data (all ranks) -> image (rank 0).
        """
        return self.nufft.adjoint_op(self.compress_adjoint(z))

    def data_misfit(self, meas: torch.Tensor, pred: torch.Tensor) -> float:
        """
        ||meas - pred||^2 for compressed data (the same on every rank, no reduction needed).
        """
        return float((meas.reshape(-1) - pred.reshape(-1)).abs().double().square().sum().item())

    @nvtx.annotate()
    def compress(self, y_ch: torch.Tensor) -> torch.Tensor:
        """
        MROP of the visibilities: ch-layout visibilities -> compressed data (same on all ranks).
        """
        C = self.symmetrisation(y_ch)
        z = self.MROP_local(C).contiguous()
        dist.all_reduce(z, op=dist.ReduceOp.SUM)
        return z.view(self.M_K, self.M_B, self.P_vec)

    @nvtx.annotate()
    def compress_adjoint(self, z: torch.Tensor) -> torch.Tensor:
        """
        Adjoint of compress: compressed data (all ranks) -> ch-layout visibilities.
        """
        z_i = z.reshape(self.M_K, -1).contiguous()
        C_i = self.MROPt_local(z_i)
        return self.upper_triangularisation(C_i)

    @torch.no_grad()
    @nvtx.annotate()
    def compress_data(self, y_local):
        """
        Compress the measured visibilities and print the compression ratio.

        :param y_local: The visibilities of this rank in ch-layout.
        :type y_local: torch.Tensor

        :return: The compressed data (same on all ranks) and the compression ratio.
        :rtype: Tuple[torch.Tensor, float]
        """
        out = self.compress(y_local.view(-1).to(self._dtype_meas).view(1, 1, -1))

        local_size = torch.tensor([y_local.numel()], device=self.device, dtype=torch.long)
        dist.all_reduce(local_size, op=dist.ReduceOp.SUM)
        original_data_size = int(local_size.item())
        compression_ratio = original_data_size / out.numel()

        if self.rank == 0:
            print(f"INFO: data size before {self.ROP_type} is {original_data_size}", flush=True)
            print(f"INFO: data size after {self.ROP_type} is {out.numel()}", flush=True)
            print(f"INFO: compression ratio is {compression_ratio}", flush=True)

        return out, compression_ratio

    def _init_rop(self, ROP_param, ant1=None, ant2=None, batches=None):
        """
        Generate the ROP random variables of the channels of this rank (alpha_conj), the modulation
        vectors (gamma_B, gamma_K) and the index of every local visibility in the local covariance
        matrices (computed on rank 0 and sent to every rank).
        """

        self.ROP_type = ROP_param["ROP_type"]
        self.B = ROP_param["B"]
        self.Q = ROP_param["Q"]
        self.P = ROP_param["P"]
        self.M_K = ROP_param["M_K"]
        self.M_B = ROP_param["M_B"]
        self.rv_type = ROP_param["rv_type"]
        self.seed = ROP_param["ROP_seed"]

        self.B_per_ch = self.B // self.num_chs
        self.P_vec = self.P * (self.P - 1) // 2

        self.triu_r_P, self.triu_c_P = torch.triu_indices(self.P, self.P, offset=1, device=self.device)

        if self.verbose:
            print(f"INFO: Using random generator with base seed {self.seed}.")
            print("INFO: Using Modulated Rank-One Projection (MROP) for dimensionality reduction.")
            print(f"INFO: Generating P = {self.P} {self.rv_type} random variables for Rank-One Projection (ROP).")

        self.channel_lists = [
            list(range(i, self.num_chs, self.world_size)) for i in range(self.world_size)
        ]
        self.my_channels = self.channel_lists[self.rank]
        self.chs_this_rank = len(self.my_channels)
        self.B_this_rank = self.chs_this_rank * self.B_per_ch

        torch.manual_seed(self.seed)
        scale_alpha = self.P_vec ** 0.25

        gen = torch.Generator(device=self.device)
        shape = (self.B_per_ch, self.P, self.Q)
        kw = dict(generator=gen, device=self.device, dtype=self._dtype)
        self.alpha_conj = torch.empty((self.B_this_rank, self.P, self.Q), dtype=self._dtype_meas, device=self.device)
        for i, c in enumerate(self.my_channels):
            gen.manual_seed(self.seed * 1_000_003 + c)
            if self.rv_type == "gaussian":
                a = torch.complex(torch.randn(shape, **kw), torch.randn(shape, **kw)) / (np.sqrt(2.0) * scale_alpha)
            elif self.rv_type == "unitary":
                a = torch.exp(1j * 2 * torch.pi * torch.rand(shape, **kw)) / scale_alpha
            self.alpha_conj[i * self.B_per_ch:(i + 1) * self.B_per_ch] = a.conj()

        if self.verbose:
            print(f"INFO: Generating M_K = {self.M_K} frequency modulation vectors (gamma_K: {self.M_K} x {self.num_chs}).")
            print(f"INFO: Generating M_B = {self.M_B} batch modulation vectors (gamma_B: {self.M_B} x {self.B_per_ch}).")

        if self.M_K == 1:
            gamma_K = torch.ones((1, self.num_chs), dtype=self._dtype)
        else:
            gamma_K = (torch.randint(0, 2, (self.M_K, self.num_chs)) * 2 - 1)
        gamma_K_scaled = gamma_K / np.sqrt(self.M_K)

        gamma_B = (torch.randint(0, 2, (self.M_B, self.B_per_ch)) * 2 - 1)

        self.gamma_B = (gamma_B / np.sqrt(self.M_B)).to(self.device)
        self.gamma_K = gamma_K_scaled[:, self.my_channels].to(self.device)
        del gamma_K_scaled

        if self.rank == 0:
            b_idx, r_idx, c_idx = batches.to(self.device), ant1.to(self.device), ant2.to(self.device)

            global_to_local_all = []
            batch_owner = torch.full((self.B,), -1, dtype=torch.long, device=self.device)
            for r, cl in enumerate(self.channel_lists):
                idx_r = torch.cat(
                    [torch.arange(c * self.B_per_ch, (c + 1) * self.B_per_ch, device=self.device) for c in cl]
                ) if cl else torch.empty(0, dtype=torch.long, device=self.device)
                g2l = torch.full((self.B,), -1, dtype=torch.long, device=self.device)
                g2l[idx_r] = torch.arange(idx_r.numel(), device=self.device)
                global_to_local_all.append(g2l)
                if cl:
                    batch_owner[idx_r] = r

            owner_per_vis = batch_owner[b_idx]

            for r in range(self.world_size):
                mask_r = owner_per_vis == r
                b_local_r = global_to_local_all[r][b_idx[mask_r]]
                upper_r = (b_local_r * self.Q * self.Q + r_idx[mask_r] * self.Q + c_idx[mask_r])
                if r == 0:
                    self._flat_sym_upper = upper_r.contiguous()
                else:
                    send_tensor(upper_r.contiguous(), dst=r)

            del b_idx, r_idx, c_idx, owner_per_vis, global_to_local_all, batch_owner, mask_r, b_local_r, upper_r
            torch.cuda.empty_cache()
        else:
            self._flat_sym_upper = recv_tensor(self.N_vis, torch.long, self.device, src=0)

        self._n_vis_sym = self._flat_sym_upper.numel()


    @nvtx.annotate()
    def MROP_local(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rank-one projections and modulation of the local covariance matrices (partial sum of z).
        """
        Z = torch.matmul(self.alpha_conj, x)
        W = torch.matmul(Z, self.alpha_conj.adjoint())
        y_triu = W[:, self.triu_r_P, self.triu_c_P] + W[:, self.triu_c_P, self.triu_r_P].conj()
        y_triu = y_triu.view(self.chs_this_rank, self.B_per_ch, self.P_vec)

        yr = torch.view_as_real(y_triu).reshape(self.chs_this_rank, self.B_per_ch, 2 * self.P_vec)
        w = torch.matmul(self.gamma_B, yr)
        z = torch.matmul(self.gamma_K, w.reshape(self.chs_this_rank, -1))
        return torch.view_as_complex(z.view(self.M_K, self.M_B * self.P_vec, 2))

    @nvtx.annotate()
    def MROPt_local(self, z: torch.Tensor) -> torch.Tensor:
        """
        Adjoint of MROP_local: compressed data -> local covariance matrices.
        """
        zr = torch.view_as_real(z).reshape(self.M_K, -1)
        v = torch.matmul(self.gamma_K.T, zr).view(self.chs_this_rank, self.M_B, 2 * self.P_vec)
        w = torch.matmul(self.gamma_B.T, v)
        y_triu = torch.view_as_complex(w.view(self.B_this_rank, self.P_vec, 2))

        Y = torch.zeros((self.B_this_rank, self.P, self.P), device=z.device, dtype=z.dtype)
        Y[:, self.triu_r_P, self.triu_c_P] = y_triu

        Y[:, self.triu_c_P, self.triu_r_P] = y_triu.conj() # new

        Y_alpha_conj = torch.matmul(Y, self.alpha_conj)
        return torch.matmul(self.alpha_conj.adjoint(), Y_alpha_conj)

    @torch.no_grad()
    @nvtx.annotate()
    def upper_triangularisation(self, y):
        """
        Local covariance matrices -> local visibilities (ch-layout).
        """
        y_flat = y.view(-1)
        y_triu = y_flat[self._flat_sym_upper]
        return y_triu.view(1, 1, -1)

    @torch.no_grad()
    @nvtx.annotate()
    def symmetrisation(self, y_triu):
        """
        Local visibilities (ch-layout) -> local covariance matrices (upper triangle filled).
        """
        y_1d = y_triu.reshape(-1)
        C = torch.zeros(self.B_this_rank * self.Q * self.Q, dtype=self._dtype_meas, device=self.device)
        C[self._flat_sym_upper] = y_1d
        return C.view(self.B_this_rank, self.Q, self.Q)
