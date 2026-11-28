"""
Distributed w-stacked NUFFT measurement operator (classical imaging)
"""

import torch
import torch.distributed as dist
import nvtx

from .base import DistMeasOp


class WStackNUFFT(DistMeasOp):
    r"""
    Classical measurement operator distributed over several GPUs with w-stacking.

    The NUFFTs run in the w-layout: every rank owns whole w-stacks, with one
    MeasOpPytorchFinufft sub-operator per stack (built in process_device_global).
    The measurements are in the ch-layout: every rank owns the visibilities of its
    channels. VisExchange moves visibility vectors between the two layouts.
    The partial images of all ranks are summed on rank 0.
    """

    def __init__(
        self,
        img_size,
        w_stack_data: dict,
        vis_exchange,
        rank: int,
        world_size: int,
        real_flag: bool = True,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float,
    ) -> None:
        """
        Initialize the w-stacked NUFFT operator.

        :param img_size: The target image size.
        :type img_size: Tuple[int, int]
        :param w_stack_data: Output of process_device_global: per-stack sub-operators ("meas_op"),
            w-correction images ("corrections") and optionally log(nu/nu0) per visibility ("logf").
        :type w_stack_data: dict
        :param vis_exchange: Mapping between the ch-layout and the w-layout of this rank.
        :type vis_exchange: VisExchange
        :param rank: Rank of this process.
        :type rank: int
        :param world_size: Number of processes (GPUs).
        :type world_size: int
        :param real_flag: Flag to indicate the image is real of complex, defaults to True
        :type real_flag: bool, optional
        :param device: The device of this rank, defaults to torch.device("cpu")
        :type device: torch.device, optional
        :param dtype: Data precision, defaults to torch.float
        :type dtype: torch.dtype, optional
        """
        super().__init__(img_size, rank, world_size, real_flag=real_flag, device=device, dtype=dtype)

        self._precond_weight = None

        # Unpack w stacking data
        self._wstack_meas_ops = w_stack_data["meas_op"]
        self._wstack_correct = w_stack_data["corrections"]
        self._K = len(self._wstack_meas_ops)
        self._logf = w_stack_data.get("logf", None)   # log(nu/nu0) per w-layout visibility

        self._ex = vis_exchange
        self.N_vis_w = vis_exchange.N_vis_w
        self.N_vis = vis_exchange.N_vis_ch

    @nvtx.annotate()
    def _GA_local(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward NUFFT of all local w-stacks: image -> visibilities in w-layout.
        """
        y_w = torch.empty(1, 1, self.N_vis_w, dtype=self._dtype_meas, device=self.device)
        for k in range(self._K):
            y_k = self._wstack_meas_ops[k]._GA(x * self._wstack_correct[k])
            y_w[0, 0, self._ex.stack_slice(k)] = y_k.view(-1)
        return y_w

    @nvtx.annotate()
    def _AtGt_local(self, y_w: torch.Tensor) -> torch.Tensor:
        """
        Adjoint NUFFT of all local w-stacks: visibilities in w-layout -> partial (complex) image.
        """
        adjoint_out = torch.zeros(1, 1, *self._img_size, dtype=self._dtype_meas, device=self.device)
        for k in range(self._K):
            y_k = y_w[:, :, self._ex.stack_slice(k)]
            adjoint_out.addcmul_(self._wstack_meas_ops[k]._AtGt(y_k), self._wstack_correct[k].conj())
        return adjoint_out

    def _reduce_image(self, adjoint_local: torch.Tensor) -> torch.Tensor:
        """
        Sum the partial images on rank 0. Real part is taken first (half the traffic).
        """
        if self._real_flag:
            adjoint_local = torch.real(adjoint_local)
        adjoint_local = adjoint_local.contiguous()
        dist.reduce(adjoint_local, dst=0, op=dist.ReduceOp.SUM)
        return adjoint_local if self.rank == 0 else None

    def visibility_operator(self):
        """
        The classical operator computes the visibilities itself.
        """
        return self

    @nvtx.annotate()
    def forward_op(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward operator: image (rank 0) -> visibilities in ch-layout.
        """
        dist.broadcast(x, src=0)
        y_w = self._GA_local(x)
        return self._ex.w_to_ch(y_w)

    @nvtx.annotate()
    def adjoint_op(self, y_ch: torch.Tensor) -> torch.Tensor:
        """
        Adjoint operator: visibilities in ch-layout -> image (rank 0).
        """
        y_w = self._ex.ch_to_w(y_ch)
        return self._reduce_image(self._AtGt_local(y_w))

    @nvtx.annotate()
    def forward_adjoint_op(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward followed by adjoint operator. Stays in the w-layout (no all-to-all).
        """
        dist.broadcast(x, src=0)
        y_w = self._GA_local(x)
        if self._precond_weight is not None:
            y_w *= self._precond_weight * self._precond_weight
        return self._reduce_image(self._AtGt_local(y_w))

    def data_misfit(self, meas: torch.Tensor, pred: torch.Tensor) -> float:
        """
        ||meas - pred||^2 for visibilities distributed over the ranks.
        """
        r = (meas.reshape(-1) - pred.reshape(-1)).abs().double().square().sum().view(1)
        dist.all_reduce(r, op=dist.ReduceOp.SUM)
        return float(r.item())

    @torch.no_grad()
    def scale_data_weight(self, factor) -> None:
        """
        Multiply the data weights by a scalar or by one value per w-layout visibility
        (used for the spectral index and to undo the ROP weight correction).
        """
        per_vis = torch.is_tensor(factor) and factor.numel() > 1
        for k, op in enumerate(self._wstack_meas_ops):
            f = factor[self._ex.stack_slice(k)].view(1, 1, -1) if per_vis else factor
            op._data_weight = op._data_weight * f
        self.reset_op_norm()

    def data_weight_sq(self) -> torch.Tensor:
        """
        |data weight|^2 of every local w-layout visibility (float64).
        """
        return torch.cat(
            [op._data_weight.abs().square().reshape(-1) for op in self._wstack_meas_ops]
            or [torch.empty(0, dtype=torch.float64, device=self.device)]
        ).double()

    @torch.no_grad()
    @nvtx.annotate()
    def get_op_norm_prime(
        self, rel_tol: float = 1e-5, max_iter: int = 500, verbose: bool = False
    ) -> float:
        """
        Get the spectral norm of measurement operator with image weight applied twice.
        It will be used to calculated the correction factor of the heuristic noise level.

        :param rel_tol: The relative tolerance. Defaults to 1e-5.
        :type rel_tol: float, optional
        :param max_iter: The maximum number of iterations. Defaults to 500.
        :type max_iter: int, optional
        :param verbose: If True, print progress messages. Defaults to False.
        :type verbose: bool, optional

        :return: The spectral norm of the measurement operator with data weight applied twice.
        :rtype: float
        """

        dev_w = torch.cat(
            [op._image_weight.view(-1) for op in self._wstack_meas_ops]
            or [torch.empty(0, dtype=self._dtype, device=self.device)]
        )
        local_flag = torch.tensor(
            [0 if torch.allclose(dev_w, torch.ones_like(dev_w)) else 1], device=self.device
        )

        dist.all_reduce(local_flag, op=dist.ReduceOp.MAX)
        has_weights = bool(local_flag.item())

        if has_weights:
            op_norm = self._op_norm
            self._op_norm = None

            self._precond_weight = dev_w  # Apply image weights as preconditioner
            op_norm_prime = self.get_op_norm(rel_tol=rel_tol, max_iter=max_iter, verbose=verbose)

            self._precond_weight = None
            self._op_norm = op_norm
        else:
            op_norm_prime = self.get_op_norm()

        return op_norm_prime
