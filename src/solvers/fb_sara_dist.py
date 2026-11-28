"""
uSARA algorithm, built on the distributed forward-backward algorithm
"""

import os
from typing import Union
from timeit import default_timer as timer
import torch
import torch.distributed as dist
import numpy as np
from astropy.io import fits

from .forward_backward_dist import ForwardBackward
from ..prox.prox_op_sara import ProxOpSARAPos
from ..operators.base import DistMeasOp
from ..parallel.gpu_utils import broadcast_object


class FBSARADist(ForwardBackward):
    """
    FBSARA implements uSARA algorithm based on forward-backward algorithm.

    It handles data fidelity in the forward step and uses SARA prior and
    positivity constrained in the backward step for regularization.
    With a compressed measurement operator (RAPHA), the residual is also computed and
    saved with the classical operator at the end.
    """

    def __init__(
        self,
        meas: torch.Tensor,
        meas_op: DistMeasOp,
        prox_op: ProxOpSARAPos,
        rank: int,
        meas_op_approx: Union[DistMeasOp, None] = None,
        y_uncompressed: torch.Tensor = None,
        weight_correction: torch.Tensor = None,
        im_min_itr: int = 30,
        im_max_itr: int = 2000,
        im_var_tol: float = 1e-5,
        heu_reg_scale: float = 1.0,
        im_max_itr_outer: int = 20,
        im_var_tol_outer: float = 1e-4,
        save_pth: str = "results",
        file_prefix: str = "",
        reweight_save: bool = True,
        verbose: bool = True,
    ) -> None:
        """
        Initializes the uSARA optimiser, which is built on forward-backward algorithm.

        Args:
            meas (torch.Tensor): The measurements to be used in the algorithm, in the
                layout of the measurement operator.
            meas_op (DistMeasOp): The measurement operator (WStackNUFFT or RAPHAOperator).
            prox_op (ProxOpSARAPos): The proximal operator.
            rank (int): Rank of this process.
            meas_op_approx (Union[DistMeasOp, None], optional): Approximate operator used in the
                iterations instead of meas_op. Defaults to None.
            y_uncompressed (torch.Tensor, optional): The visibilities of this rank (ch-layout),
                only for a compressed operator, used for the classical residual. Defaults to None.
            weight_correction (torch.Tensor, optional): The ROP weight correction applied to the
                data, undone for the classical residual. Defaults to None.
            im_min_itr (int, optional): The minimum number of inner loop iterations.
                Defaults to 30.
            im_max_itr (int, optional): The maximum number of inner loop iterations.
                Defaults to 2000.
            im_var_tol (float, optional): The tolerance for inner loop image variation.
                Defaults to 1e-5.
            heu_reg_scale (float, optional): The heuristic regularization scale. Defaults to 1.0.
            im_max_itr_outer (int, optional): The maximum number of outer loop iterations.
                Defaults to 20.
            im_var_tol_outer (float, optional): The tolerance for outer loop image variation.
                Defaults to 1e-4.
            save_pth (str, optional): The path to save the results. Defaults to "results".
            file_prefix (str, optional): The prefix of the saving files. Defaults to "".
            reweight_save (bool, optional): Whether to save the reweighting results.
            Defaults to True.
            verbose (bool, optional): Whether to print verbose logs. Defaults to True.
        """
        super(FBSARADist, self).__init__(
            meas,
            meas_op if meas_op_approx is None else meas_op_approx,
            meas_op,
            prox_op,
            im_max_itr=im_max_itr * im_max_itr_outer,
            save_pth=save_pth,
            file_prefix=file_prefix,
            rank=rank
        )

        self._im_max_itr_inner = im_max_itr
        self._im_min_itr = im_min_itr
        self._im_var_tol = im_var_tol
        self._heu_reg_scale = heu_reg_scale
        self._im_max_itr_outer = im_max_itr_outer
        self._im_var_tol_outer = im_var_tol_outer
        self._reweight_save = reweight_save
        self._verbose = verbose

        self._heuristic = 1.0
        self._model_prev_re = self._model
        self._iter_inner = 0
        self._iter_outer = 0
        self._reweighting_flag = False
        self._t_iter_outer = 0.0
        self._im_rel_var = 1.0
        self._im_rel_var_outer = 1.0
        
        self._y_uncompressed = y_uncompressed
        self._weight_correction = weight_correction
        
    def initialisation(self) -> None:
        """
        Initialises specific parameters of uSARA.

        This method initialises the step size and the uSARA proximity operator,
        sets the heuristic regularization parameter and the noise floor level in
        the wavelet domain. Some information will be printed if `verbose` is True.
        """
        
        is_root = self.rank == 0
        
        # step size
        op_norm = self._meas_op_precise.get_op_norm()
        if is_root:
            self._gd_step_size = 1.98 / op_norm

        # heuristic noise level
        # equal to op_norm without image weights (and for compressed operators): no correction
        op_norm_prime = self._meas_op_precise.get_op_norm_prime()
        if is_root:
            self._heuristic = 1 / np.sqrt(2 * op_norm)

            if self._verbose:
                print(f"INFO: measurement operator norm {op_norm}", flush=True)
                print(f"INFO: heuristic noise level: {self._heuristic}", flush=True)

            if not np.isclose(np.sqrt(op_norm_prime / op_norm), 1.0):
                heu_corr_factor = np.sqrt(op_norm_prime / op_norm)
                self._heuristic *= heu_corr_factor
                if self._verbose:
                    print(
                        f"INFO: heuristic noise level after correction: {self._heuristic}, ",
                        f"corection factor {heu_corr_factor}",
                        flush=True,
                    )
        
        # if is_root:     
        # set noise floor level in wavelet domain
        self._heuristic = broadcast_object(self._heuristic if is_root else None, src=0)
        self._prox_op.set_noise_floor_level(self._heuristic / 3.0)  # 9 wavelet bases
        if is_root and self._verbose:
            print(
                f"INFO: estimated noise floor level in wavelet coefficients: {self._heuristic/3.0}"
            )
            
        if not np.isclose(self._heu_reg_scale, 1.0):
            self._heuristic *= self._heu_reg_scale
            if is_root and self._verbose:
                print(
                    f"INFO: heuristic noise level after scaling: {self._heuristic},",
                    f"scaling factor {self._heu_reg_scale}",
                    flush=True,
                )
                
        # set soft thresholding value
        self._prox_op.set_soft_thresholding_value(
            self._heuristic / 3.0
        )  # 9 wavelet bases

        # initialise weighting for the l1 norm
        self._prox_op.update(self._model, initialisation=True)

        if is_root:
            # other parameters
            self._model_prev_re = self._model
            self._iter_inner = 0
            self._iter_outer = 0
            self._reweighting_flag = False

            if self._verbose:
                print(f"INFO: forward-backward step size (gamma): {self._gd_step_size}")
                print(
                    f"INFO: regularization parameter (lambda): {self._heuristic/3.0/self._gd_step_size}"
                )
                print(f"INFO: heuristic soft thresholding level: {self._heuristic/3.0}")
                if self._meas_op is not self._meas_op_precise:
                    print(
                        "INFO: use approximate measurement operator for reconstruction",
                        flush=True,
                    )
                print("\n*************************************************", flush=True)
                print("********* STARTING ALGORITHM:   uSARA   *********", flush=True)
                print("*************************************************", flush=True)

    def _each_iter_begin(self) -> None:
        """
        Method to be executed at the beginning of each iteration.

        This method resets the timer at the start of each reweighting loop.
        """
        if self._iter_inner == 0:
            print(
                "\n********************* Reweighting,",
                f"start major cycle {self._iter_outer+1}",
                "*********************\n",
                flush=True,
            )
            self._t_iter_outer = timer()

    @torch.no_grad()
    def _stop_criteria(self) -> bool:
        """
        Checks the stop criteria for the algorithm.

        The imaging loop will be terminated if the stop criteria of both inner loop
        and reweighting loop are met. The stop criteria are: 1) meets the minimum number
        of iterations and 2) the relative variation is smaller than tolerance or the
        maximum number of iterations is reached. The `_reweighting_flag` will be set if
        the inner loop stop criteria is met.

        Returns:
            bool: Whether the stop criteria is met.
        """
        # img relative variation
        self._im_rel_var = (
            torch.linalg.vector_norm(self._model - self._model_prev)
            / (torch.linalg.vector_norm(self._model) + 1e-10)
        ).item()

        # log
        if self._verbose:
            print(
                f"Cumulative itr: {self._iter+1},  re-weighting itr: {self._iter_outer+1},",
                f"forward-backward itr: {self._iter_inner+1},",
                f"relative variation {self._im_rel_var}",
                f"\ntimings: gradient step {self._t_forward} sec,",
                f"denoising step {self._t_backward} sec,",
                f"iteration {self._t_iter} sec.\n",
                flush=True,
            )

        # stop criteria
        if (
            self._iter_inner + 1 >= self._im_min_itr
            and self._im_rel_var < self._im_var_tol
        ) or self._iter_inner + 1 >= self._im_max_itr_inner:
            self._t_iter_outer = timer() - self._t_iter_outer
            self._reweighting_flag = True
            # img relative variation reweighting loop
            self._im_rel_var_outer = (
                torch.linalg.vector_norm(self._model - self._model_prev_re)
                / (torch.linalg.vector_norm(self._model) + 1e-10)
            ).item()
            self._model_prev_re = self._model
            # log
            if self._verbose:
                print(
                    "************************** Major cycle",
                    f"{self._iter_outer+1} finished **************************",
                    flush=True,
                )
                print(
                    f"INFO: Re-weighting iteration {self._iter_outer+1}",
                    f"completed in {self._t_iter_outer} sec.",
                    flush=True,
                )
                print(
                    f"INFO: Image relative variation of the major cycle {self._im_rel_var_outer}",
                    flush=True,
                )

            if (
                self._im_rel_var_outer < self._im_var_tol_outer
                or self._iter_outer + 1 >= self._im_max_itr_outer
            ):
                return True

        return False

    @torch.no_grad()
    def _each_iter_end(self, residual=None) -> None:
        """
        Method to be executed at the end of each iteration.

        This method saves intermediate results, and updates the SARA wavelet coeeficients
        weights if the reweighting flag is set. The inner and outer iteration counters will
        also be updated accordingly.
        """
        if self._reweighting_flag:
            # update l1 weighting
            self._prox_op.update(self._model)

            if self._verbose:
                print(
                    "INFO: The std of the residual dirty image",
                    f"{np.std(residual/self._psf_peak).item()}",
                    flush=True,
                )

            # save intermediate results
            if self._reweight_save:
                fits.writeto(
                    os.path.join(
                        self._save_pth,
                        self._file_prefix
                        + "tmp_model_major_itr_"
                        + str(self._iter_outer + 1)
                        + ".fits",
                    ),
                    self.get_model_image(dtype=torch.float32),
                    overwrite=True,
                )
                fits.writeto(
                    os.path.join(
                        self._save_pth,
                        self._file_prefix
                        + "tmp_residual_major_itr_"
                        + str(self._iter_outer + 1)
                        + ".fits",
                    ),
                    residual.astype(np.float32) / self._psf_peak,
                    overwrite=True,
                )

            self._iter_inner = 0
            self._iter_outer += 1
            self._reweighting_flag = False
        else:
            self._iter_inner += 1

    @torch.no_grad()
    def finalisation(self) -> None:
        """
        Finalises the imaging process and saves the final images.

        This method calculates the residual image, prints information about
        the process if verbose mode is on, and saves the final model and
        residual images in FITS format. For a compressed operator, the residual
        computed with the classical operator is saved as well (*_ROP.fits).
        """
        
        is_root = self.rank == 0
        residual = self.get_residual_image()
        
        if is_root:
            if self._verbose:
                print("\n**************************************", flush=True)
                print("********** END OF ALGORITHM **********", flush=True)
                print("**************************************\n", flush=True)
                print(
                    f"Imaging finished in {self._t_total} sec,",
                    f"total number of iterations {self._iter + 1}",
                    flush=True,
                )
                print(
                    "INFO: The std of the normalised residual dirty image",
                    f"{np.std(residual/self._psf_peak).item()}",
                    flush=True,
                )

            # save final images
            fits.writeto(
                os.path.join(self._save_pth, self._file_prefix + "model_image.fits"),
                self.get_model_image(),
                overwrite=True,
            )
            fits.writeto(
                os.path.join(
                    self._save_pth, self._file_prefix + "residual_dirty_image.fits"
                ),
                residual,
                overwrite=True,
            )
            fits.writeto(
                os.path.join(
                    self._save_pth,
                    self._file_prefix + "normalised_residual_dirty_image.fits",
                ),
                residual / self._psf_peak,
                overwrite=True,
            )
        
        # If using ROP, save the residual using the classical measurement operator applied to the ROP output
        if self._meas_op_precise.compressed:
            meas_op_classical = self._meas_op_precise.visibility_operator()

            # Undo ROP specific weight corrections (restored below)
            meas_op_classical.scale_data_weight(1 / self._weight_correction)
            y_classical = self._y_uncompressed / self._weight_correction

            if is_root:
                x_out = torch.from_numpy(self.get_model_image()).to(device=meas_op_classical.get_device(), dtype=meas_op_classical.get_data_type())
            else:
                x_out = torch.zeros(1, 1, *meas_op_classical.get_img_size(), device=meas_op_classical.device, dtype=meas_op_classical.get_data_type())

            dirty = meas_op_classical.adjoint_op(y_classical)
            model_bp = meas_op_classical.forward_adjoint_op(x_out)
            psf_classical = meas_op_classical.get_psf()
            meas_op_classical.scale_data_weight(self._weight_correction)
            del y_classical

            if is_root:
                residual = (dirty - model_bp).squeeze().cpu().to(torch.double).numpy()
                
                fits.writeto(
                    os.path.join(
                        self._save_pth,
                        self._file_prefix + "residual_dirty_image_ROP.fits",
                    ),
                    residual,
                    overwrite=True,
                )
                
                # Save normalised residual
                psf_peak_classical = psf_classical.max().item()
                print(
                    "INFO: The std of the ROP normalised residual dirty image",
                    f"{np.std(residual/psf_peak_classical).item()}",
                    flush=True,
                )
                fits.writeto(
                    os.path.join(
                        self._save_pth,
                        self._file_prefix + "normalised_residual_dirty_image_ROP.fits",
                    ),
                    residual / psf_peak_classical,
                    overwrite=True,
                )
