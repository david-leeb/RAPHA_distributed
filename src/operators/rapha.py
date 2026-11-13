import numpy as np
import torch
import torch.distributed as dist
import nvtx

from src.utils.gpu_utils import send_tensor, recv_tensor

def create_meas_op_ROP(Operator):
    """
    Create a measurement operator object for Modulated Rank-One Projection (MROP) based on specified NUFFT Operator.
    :param Operator: The base class for the NUFFT measurement operator.
    :type Operator: class
    :return: MROP measurement operator class.
    :rtype: class
    """

    class MeasOpNUFFTRMOP(Operator):
        r"""
        Modulated Rank-One Projection (MROP) measurement operator class,
        takes one of the available NUFFT opearators (e.g. MeasOpPytorchFinufft) and add the MROP operators.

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

        Concatenated ROP (CROP) is a variant of MROP where the modulation is not applied.

        :param Operator: The base class for the NUFFT measurement operator.
        :type Operator: class
        """

        def __init__(
            self,
            img_size,
            w_stack_data,
            vis_exchange,
            num_chs,
            rank,
            world_size,
            use_ROP: bool = False,
            ROP_param: dict = None,
            ant1: torch.Tensor = None,
            ant2: torch.Tensor = None,
            batches: torch.Tensor = None,
            real_flag: bool = True,
            device: torch.device = torch.device("cpu"),
            dtype: torch.dtype = torch.float,
            verbose: bool = True,
            **kwargs,
        ) -> None:
            
            self._meas_op = False
            self.rank = rank
            self.world_size = world_size
            self.device = device
            self.use_ROP = use_ROP
            self.verbose = verbose

            u = v = torch.zeros((2, 1), device=device, dtype=dtype)
            super().__init__(
                u=u,
                v=v,
                img_size=img_size,
                real_flag=real_flag,
                device=device,
                dtype=dtype,
                build_plans=False,
                **kwargs
            )
            
            self._meas_op = True
            self.num_chs = num_chs
            self._precond_weight = None
            
            # Unpack w stacking data
            self._wstack_meas_ops = w_stack_data["meas_op"]
            self._wstack_correct = w_stack_data["corrections"]
            self._K = len(self._wstack_meas_ops)
            self._logf = w_stack_data.get("logf", None)   # log(nu/nu0) per w-layout visibility

            self._ex = vis_exchange
            self.N_vis_w = vis_exchange.N_vis_w
            self.N_vis = vis_exchange.N_vis_ch
            
            if use_ROP:
                self._init_rop(ROP_param, ant1=ant1, ant2=ant2, batches=batches)

        def _init_rop(self, ROP_param, ant1=None, ant2=None, batches=None):
            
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
                match self.ROP_type:
                    case "MROP":
                        print("INFO: Using Modulated Rank-One Projection (MROP) for dimensionality reduction.")
                    case "MROP_gaussian":
                        print("INFO: Using Modulated Rank-One Projection (MROP) with Gaussian random variables for dimensionality reduction.")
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

            if self.ROP_type in ("MROP", "MROP_gaussian", "MROP_unitary"):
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
        def _GA_local(self, x: torch.Tensor) -> torch.Tensor:
            y_w = torch.empty(1, 1, self.N_vis_w, dtype=self._dtype_meas, device=self.device)
            for k in range(self._K):
                y_k = self._wstack_meas_ops[k]._GA(x * self._wstack_correct[k])
                y_w[0, 0, self._ex.stack_slice(k)] = y_k.view(-1)
            return y_w
        
        @nvtx.annotate()
        def _AtGt_local(self, y_w: torch.Tensor) -> torch.Tensor:
            adjoint_out = torch.zeros(1, 1, *self._img_size, dtype=self._dtype_meas, device=self.device)
            for k in range(self._K):
                y_k = y_w[:, :, self._ex.stack_slice(k)]
                adjoint_out.addcmul_(self._wstack_meas_ops[k]._AtGt(y_k), self._wstack_correct[k].conj())
            return adjoint_out

        def _reduce_image(self, adjoint_local: torch.Tensor) -> torch.Tensor:
            """Sum the partial images on rank 0. Real part is taken first (half the traffic)."""
            if self._real_flag:
                adjoint_local = torch.real(adjoint_local)
            adjoint_local = adjoint_local.contiguous()
            dist.reduce(adjoint_local, dst=0, op=dist.ReduceOp.SUM)
            return adjoint_local if self.rank == 0 else None
        
        @nvtx.annotate()
        def forward_op(self, x: torch.Tensor) -> torch.Tensor:
            assert self._meas_op, "Measurement operator not initialized."
            dist.broadcast(x, src=0)
            y_w = self._GA_local(x)
            y_ch = self._ex.w_to_ch(y_w)
            C = self.symmetrisation(y_ch)
            z = self.MROP_local(C).contiguous()
            dist.all_reduce(z, op=dist.ReduceOp.SUM)
            return z.view(self.M_K, self.M_B, self.P_vec)

        @nvtx.annotate()
        def adjoint_op(self, y: torch.Tensor) -> torch.Tensor:
            assert self._meas_op, "Measurement operator not initialized."
            
            z_i = y.reshape(self.M_K, -1).contiguous()
            C_i = self.MROPt_local(z_i)
            y_local = self.upper_triangularisation(C_i)
            y_w = self._ex.ch_to_w(y_local)

            return self._reduce_image(self._AtGt_local(y_w))

        @nvtx.annotate()
        def forward_adjoint_op(self, x: torch.Tensor) -> torch.Tensor:
            assert self._meas_op, "Measurement operator not initialized."
            
            if self.use_ROP:
                return self.adjoint_op(self.forward_op(x))

            dist.broadcast(x, src=0)
            y_w = self._GA_local(x)
            if self._precond_weight is not None:
                y_w *= self._precond_weight * self._precond_weight
            return self._reduce_image(self._AtGt_local(y_w))
        
        @nvtx.annotate()
        def adjoint_classical(self, y_ch: torch.Tensor) -> torch.Tensor:
            assert self._meas_op
            y_w = self._ex.ch_to_w(y_ch)
            return self._reduce_image(self._AtGt_local(y_w))
    
        @nvtx.annotate()
        def MROP_local(self, x: torch.Tensor) -> torch.Tensor:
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
            y_flat = y.view(-1)
            y_triu = y_flat[self._flat_sym_upper]
            return y_triu.view(1, 1, -1)
        
        @torch.no_grad()
        @nvtx.annotate()
        def symmetrisation(self, y_triu):
            y_1d = y_triu.reshape(-1)
            C = torch.zeros(self.B_this_rank * self.Q * self.Q, dtype=self._dtype_meas, device=self.device)
            C[self._flat_sym_upper] = y_1d
            return C.view(self.B_this_rank, self.Q, self.Q)
        
        @nvtx.annotate()
        def compress_data(self, y_local):            
            y_i = y_local.view(-1).to(self._dtype_meas)
            C_i = self.symmetrisation(y_i.view(1, 1, -1))
            z = self.MROP_local(C_i).contiguous()
            dist.all_reduce(z, op=dist.ReduceOp.SUM)
            out = z.view(self.M_K, self.M_B, self.P_vec)
            
            local_size = torch.tensor([y_local.numel()], device=self.device, dtype=torch.long)
            dist.all_reduce(local_size, op=dist.ReduceOp.SUM)
            original_data_size = int(local_size.item())
            compression_ratio = original_data_size / out.numel()
            
            if self.rank == 0:
                print(f"INFO: data size before {self.ROP_type} is {original_data_size}", flush=True)
                print(f"INFO: data size after {self.ROP_type} is {out.numel()}", flush=True)
                print(f"INFO: compression ratio is {compression_ratio}", flush=True)

            return out, compression_ratio
        
        @torch.no_grad()
        def get_op_norm(self, compute_flag=False, rel_tol=1e-5, max_iter=500, verbose=False):
            """
            Get the spectral norm of the measurement operator
            """
            if self._op_norm is None or compute_flag:
                gen = torch.Generator().manual_seed(1234)
                x = torch.randn(1, 1, *self._img_size, generator=gen, dtype=self._dtype).to(self.device)
                # x = torch.randn(1, 1, *self._img_size, device=self.device, dtype=self._dtype)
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
        
        @torch.no_grad()
        def get_psf(self):
            """
            Get the point spread function of the measurement operator
            """
            dirac = torch.zeros(1, 1, *self._img_size, dtype=self._dtype, device=self._device)
            dirac[0, 0, self._img_size[0] // 2, self._img_size[1] // 2] = 1.0
            psf = self.forward_adjoint_op(dirac)

            return psf

    return MeasOpNUFFTRMOP