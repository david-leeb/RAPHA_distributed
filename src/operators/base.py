"""
Base class for distributed measurement operators
"""

from abc import abstractmethod

import torch
import torch.distributed as dist

from .meas_op import MeasOp


class DistMeasOp(MeasOp):
    """
    Base class for measurement operators distributed over several GPUs (one process per GPU).

    Every method is collective, i.e. it has to be called on all ranks. Conventions:
    - images: forward_op reads the image on rank 0 (it is broadcast inside); adjoint_op
      returns the image on rank 0 and None on the other ranks.
    - measurements: the layout is chosen by the operator, the solver never looks inside.
      WStackNUFFT: visibilities in ch-layout, each rank holds the channels it owns.
      RAPHAOperator: compressed data, the same full vector on every rank.

    A new operator implements visibility_operator, data_misfit and adjoint_op, and if its
    measurements are not visibilities also from_visibilities.
    """

    compressed = False  # True if the measurements are not visibilities

    def __init__(
        self,
        img_size,
        rank: int,
        world_size: int,
        real_flag: bool = True,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float,
    ) -> None:
        """
        Initialize the distributed measurement operator.

        :param img_size: The target image size.
        :type img_size: Tuple[int, int]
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
        super().__init__(img_size, real_flag=real_flag, device=device, dtype=dtype)
        self.rank = rank
        self.world_size = world_size
        self.device = device

    @abstractmethod
    def visibility_operator(self):
        """
        Return the WStackNUFFT that computes the visibilities of this operator
        (the operator itself for the classical one).
        """
        return NotImplemented

    @abstractmethod
    def data_misfit(self, meas: torch.Tensor, pred: torch.Tensor) -> float:
        """
        Return ||meas - pred||^2 over all ranks, the same value on every rank.
        """
        return NotImplemented

    def from_visibilities(self, y_ch: torch.Tensor) -> torch.Tensor:
        """
        Map visibilities in ch-layout to the measurements of this operator (identity by default).
        """
        return y_ch

    def forward_op(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward operator: image (rank 0) -> measurements.
        """
        return self.from_visibilities(self.visibility_operator().forward_op(x))

    def forward_adjoint_op(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward followed by adjoint operator: image (rank 0) -> image (rank 0).
        Operators can override this with a cheaper path.
        """
        return self.adjoint_op(self.forward_op(x))

    def reset_op_norm(self) -> None:
        """
        Forget the cached operator norm, e.g. after the data weights changed.
        """
        self._op_norm = None

    @torch.no_grad()
    def get_op_norm(self, compute_flag=False, rel_tol=1e-5, max_iter=500, verbose=False):
        """
        Get the spectral norm of the measurement operator (power iteration driven by rank 0,
        the result is known on all ranks).
        """
        if self._op_norm is None or compute_flag:
            gen = torch.Generator().manual_seed(1234)
            x = torch.randn(1, 1, *self._img_size, generator=gen, dtype=self._dtype).to(self.device)
            if self.rank == 0:
                x = x / torch.linalg.vector_norm(x).item()

            init_val = 1.0
            val = torch.zeros(1, device=self.device)

            for k in range(max_iter):
                x_new = self.forward_adjoint_op(x)

                stop = torch.zeros(1, device=self.device)
                if self.rank == 0:
                    val[0] = torch.linalg.vector_norm(x_new)
                    rel_var = abs(val.item() - init_val) / init_val
                    if verbose:
                        print(f"Iter = {k}, norm = {val.item()}", flush=True)
                    x = x_new / val[0]
                    stop[0] = 1.0 if rel_var < rel_tol else 0.0
                    init_val = val.item()

                dist.broadcast(val, src=0)
                dist.broadcast(stop, src=0)

                if stop.item() > 0.5:
                    break

            self._op_norm = val.item()

        return self._op_norm

    @torch.no_grad()
    def get_op_norm_prime(self, rel_tol: float = 1e-5, max_iter: int = 500, verbose: bool = False) -> float:
        """
        Get the spectral norm of the measurement operator with image weight applied twice,
        used for the correction factor of the heuristic noise level. Without image weights
        (default) this is the operator norm, i.e. no correction.
        """
        return self.get_op_norm()

    @torch.no_grad()
    def get_psf(self):
        """
        Get the point spread function of the measurement operator (on rank 0)
        """
        dirac = torch.zeros(1, 1, *self._img_size, dtype=self._dtype, device=self.device)
        dirac[0, 0, self._img_size[0] // 2, self._img_size[1] // 2] = 1.0
        psf = self.forward_adjoint_op(dirac)

        return psf
