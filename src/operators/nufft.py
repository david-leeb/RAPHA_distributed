"""
Measurement operators built on NUFFT using cufinufft library
"""

from typing import Tuple

import torch
import cufinufft
import nvtx

from .meas_op_nufft import MeasOpNUFFT

class SharedNUFFTPlanPair:
    """One forward+adjoint cufinufft Plan pair per device, shared across all
    w-stack sub-operators on that device — avoids allocating a full oversampled
    FFT grid per w-stack, since every stack targets the same img_size grid."""
    def __init__(self, img_size, dtype, device, eps=1e-3, upsampfac=1.25, gpu_method=2, gpu_kerevalmeth=1):
        """Create the forward (type 2) and adjoint (type 1) cufinufft plans of this device."""
        
        dtype_meas = torch.complex64 if dtype in (torch.float32, torch.float) else torch.complex128
        
        cufinufft_dtype = "complex64" if dtype_meas == torch.complex64 else "complex128"
        
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        
        self.plan_fwd = cufinufft.Plan(
            nufft_type=2, n_modes=img_size, dtype=cufinufft_dtype,
            upsampfac=upsampfac, modeord=0, isign=-1, n_trans=1,
            eps=eps, gpu_method=gpu_method, gpu_kerevalmeth=gpu_kerevalmeth,
            gpu_device_id=device.index, gpu_stream=stream_ptr,
        )
        
        self.plan_adj = cufinufft.Plan(
            nufft_type=1, n_modes=img_size, dtype=cufinufft_dtype,
            upsampfac=upsampfac, modeord=0, isign=1, n_trans=1,
            eps=eps, gpu_method=gpu_method, gpu_kerevalmeth=gpu_kerevalmeth,
            gpu_device_id=device.index, gpu_stream=stream_ptr,
        )
        
class MeasOpPytorchFinufft(MeasOpNUFFT):
    """
    Measurement operators sampling in continuous spatial Fourier domain.
    Use cufinufft as the NUFFT package.
    """

    def __init__(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        img_size: Tuple[int, int],
        natural_weight: torch.Tensor = torch.ones(1, 1),
        image_weight: torch.Tensor = torch.ones(1, 1),
        precond_weight: torch.Tensor = torch.ones(1, 1),
        real_flag: bool = True,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float,
        cal_time: bool = False,
        build_plans: bool = True,
        shared_plan_pair: SharedNUFFTPlanPair | None = None,
        eps: float = 1e-3,
        upsampfac: float = 1.25,
        gpu_method: int = 2,
        gpu_kerevalmeth: int = 1,
        **kwargs
    ) -> None:
        """
        Initialize the measurement operator.

        :param u: The u coordinates of the sampling points in units of radians.
        :type u: torch.Tensor
        :param v: The v coordinates of the sampling points in units of radians.
        :type v: torch.Tensor
        :param img_size: The target image size.
        :type img_size: Tuple[int, int]
        :param natural_weight: The natural weight for the measurement operator, defaults to torch.ones(1, 1)
        :type natural_weight: torch.Tensor, optional
        :param image_weight: The image weight for the measurement operator, defaults to torch.ones(1, 1)
        :type image_weight: torch.Tensor, optional
        :param precond_weight:  The preconditioning weight for the measurement operator, defaults to torch.ones(1, 1)
        :type precond_weight: torch.Tensor, optional
        :param real_flag: Flag to indicate the image is real of complex, defaults to True
        :type real_flag: bool, optional
        :param device: The device where the measurement operator will run on, defaults to torch.device("cpu")
        :type device: torch.device, optional
        :param dtype: Data precision, defaults to torch.float
        :type dtype: torch.dtype, optional
        :param cal_time: Enable to compute each forward and adjoint operator timing, defaults to False
        :type cal_time: bool, optional
        :param build_plans: If False, only the weights are set up (no cufinufft plans), defaults to True
        :type build_plans: bool, optional
        :param shared_plan_pair: Plans shared with other w-stacks of this device; None creates own plans, defaults to None
        :type shared_plan_pair: SharedNUFFTPlanPair, optional
        :param eps: cufinufft tolerance, defaults to 1e-3
        :type eps: float, optional
        :param upsampfac: cufinufft upsampling factor, defaults to 1.25
        :type upsampfac: float, optional
        :param gpu_method: cufinufft spreading method, defaults to 2
        :type gpu_method: int, optional
        :param gpu_kerevalmeth: cufinufft kernel evaluation method, defaults to 1
        :type gpu_kerevalmeth: int, optional
        """
        super().__init__(
            u=u,
            v=v,
            img_size=img_size,
            natural_weight=natural_weight,
            image_weight=image_weight,
            precond_weight=precond_weight,
            real_flag=real_flag,
            device=device,
            dtype=dtype,
            cal_time=cal_time,
        )
        
        if not build_plans:
            return

        self.eps = eps
        self.upsampfac = upsampfac
        self.gpu_method = gpu_method
        self.gpu_kerevalmeth = gpu_kerevalmeth
                
        self._traj = self._traj.squeeze(0).to(self._dtype).contiguous()
        
        self._shared_plan_pair = shared_plan_pair
        
        if shared_plan_pair is None:
            cufinufft_dtype = "complex64" if self._dtype_meas == torch.complex64 else "complex128"
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            
            self._plan_fwd = cufinufft.Plan(
                nufft_type=2, 
                n_modes=self._img_size, 
                dtype=cufinufft_dtype, 
                upsampfac=self.upsampfac, 
                modeord=0, 
                isign=-1,
                n_trans=1,
                eps=self.eps,
                gpu_method=self.gpu_method,
                gpu_kerevalmeth=self.gpu_kerevalmeth,
                gpu_device_id=device.index,
                gpu_stream=stream_ptr
            )
            self._plan_adj = cufinufft.Plan(
                nufft_type=1, 
                n_modes=self._img_size, 
                dtype=cufinufft_dtype, 
                upsampfac=self.upsampfac, 
                modeord=0, 
                isign=1,
                n_trans=1,
                eps=self.eps,
                gpu_method=self.gpu_method,
                gpu_kerevalmeth=self.gpu_kerevalmeth,
                gpu_device_id=device.index,
                gpu_stream=stream_ptr
            )
            
            self._plan_fwd.setpts(self._traj[0], self._traj[1])
            self._plan_adj.setpts(self._traj[0], self._traj[1])

    @nvtx.annotate()
    def _GA(self, x: torch.Tensor) -> torch.Tensor:
        """Forward NUFFT with data weight: image -> visibilities."""
        if self._shared_plan_pair is not None:
            self._shared_plan_pair.plan_fwd.setpts(self._traj[0], self._traj[1])
            y = self._shared_plan_pair.plan_fwd.execute(x.to(self._dtype_meas))
        else:
            y = self._plan_fwd.execute(x.to(self._dtype_meas))
        return y * self._data_weight
    
    @nvtx.annotate()
    def _AtGt(self, y: torch.Tensor) -> torch.Tensor:
        """Adjoint NUFFT with data weight: visibilities -> (complex) image."""
        if self._shared_plan_pair is not None:
            self._shared_plan_pair.plan_adj.setpts(self._traj[0], self._traj[1])
            return self._shared_plan_pair.plan_adj.execute(y * self._data_weight)
        return self._plan_adj.execute(y * self._data_weight)