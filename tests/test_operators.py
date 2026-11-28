"""
Consistency tests of the distributed measurement operators on a real dataset.

Builds the classical operator (WStackNUFFT) and the RAPHA operator from a config and checks:
  - VisExchange: w_to_ch(ch_to_w(y)) == y
  - adjoint tests <Phi x, y> = <x, Phi^T y> for both operators
  - WStackNUFFT.forward_adjoint_op (w-layout shortcut) == adjoint_op(forward_op(x))
  - a fixed spectral index in the config == "auto" operator after set_spectral_index
  - fit_spectral_index recovers a known spectral index (classical and RAPHA)

Run from the repository root (any number of GPUs <= number of channels):
    torchrun --standalone --nproc_per_node=4 tests/test_operators.py -c config/meerkat_debug.json
Exit code 0 if all tests pass.
"""

import os
import sys
import copy
import argparse

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.distributed as dist

from run_imager import parsing_parameters
from src.utils.imaging_param import set_imaging_params_ri
from src.imager import build_measurement_operator
from src.operators.spectral import fit_spectral_index, set_spectral_index
from src.parallel.gpu_utils import setup_distributed, cleanup_distributed

RESULTS = []


def report(name, value, tol):
    """Print and record one test result (value must be below tol)."""
    ok = bool(value < tol)
    RESULTS.append(ok)
    if dist.get_rank() == 0:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.3e} (tolerance {tol:.0e})", flush=True)


def build(param_general, **overrides):
    """Build the operator for the config with some general parameters replaced."""
    p = copy.deepcopy(param_general)
    p.update(overrides)
    p["verbose"] = False
    param_measop, _, param_optimiser = set_imaging_params_ri(p)
    return build_measurement_operator(param_optimiser, param_measop, rank, world_size, device)


def all_sum(v):
    """Sum of a Python float over all ranks."""
    t = torch.tensor([v], dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return t.item()


def random_image(seed):
    """Positive random image on rank 0 (point sources on a faint background), zeros elsewhere."""
    x = torch.zeros(1, 1, *img_size, dtype=dtype, device=device)
    if rank == 0:
        gen = torch.Generator(device=device).manual_seed(seed)
        x = 1e-3 * torch.rand(1, 1, *img_size, generator=gen, device=device, dtype=dtype)
        idx = torch.randint(0, img_size[0] * img_size[1], (200,), generator=gen, device=device)
        x.view(-1)[idx] += torch.rand(200, generator=gen, device=device, dtype=dtype)
    return x


def random_vis(n, seed, same_on_all_ranks=False):
    """Complex Gaussian vector (different on every rank unless same_on_all_ranks)."""
    gen = torch.Generator(device=device).manual_seed(seed + (0 if same_on_all_ranks else 1000 * rank))
    re = torch.randn(n, generator=gen, device=device, dtype=dtype)
    im = torch.randn(n, generator=gen, device=device, dtype=dtype)
    return torch.complex(re, im)


def inner_meas(meas_op, a, b):
    """Re<a, b> of two measurement vectors (summed over ranks for distributed visibilities)."""
    v = torch.vdot(a.reshape(-1), b.reshape(-1)).real.double().item()
    return v if meas_op.compressed else all_sum(v)


def adjoint_test(meas_op, name, seed):
    """Relative difference between <Phi x, y> and <x, Phi^T y>."""
    x = random_image(seed)
    y_shape = meas_op.forward_op(x.clone()).shape
    y = random_vis(int(np.prod(y_shape)), seed + 1, same_on_all_ranks=meas_op.compressed).view(y_shape)
    lhs = inner_meas(meas_op, meas_op.forward_op(x.clone()), y)
    aty = meas_op.adjoint_op(y)
    rhs = torch.sum(x * aty).double().item() if rank == 0 else 0.0
    rhs = all_sum(rhs)
    report(f"{name}: adjoint test |<Ax,y> - <x,A^T y>| / |<Ax,y>|", abs(lhs - rhs) / abs(lhs), 1e-4)


def image_rel_diff(a, b):
    """||a - b|| / ||b|| on rank 0, broadcast to all ranks."""
    v = (torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b)).item() if rank == 0 else 0.0
    return all_sum(v)


def spectral_recovery(meas_op, name, alpha_true, seed):
    """Fit alpha on measurements simulated with a known (normalised) power law."""
    nufft = meas_op.visibility_operator()
    x = random_image(seed)
    dist.broadcast(x, src=0)
    g = nufft._GA_local(x).view(-1)
    lf = nufft._logf.view(-1)
    w2 = nufft.data_weight_sq()
    t = torch.stack([(w2 * torch.exp(2 * alpha_true * lf.double())).sum(), w2.sum()])
    dist.all_reduce(t)
    gain = torch.sqrt(t[0] / t[1]).item()
    v = (g * torch.exp(alpha_true * lf) / gain).view(1, 1, -1)
    meas = meas_op.from_visibilities(nufft._ex.w_to_ch(v))
    alpha = fit_spectral_index(meas_op, x.clone(), meas)
    report(f"{name}: fit_spectral_index |alpha - {alpha_true}|", abs(alpha - alpha_true), 1e-3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="operator tests")
    parser.add_argument("-c", "--config", type=str, default="./config/meerkat_debug.json")
    parser.add_argument("--result_path", type=str, default="./results/tests")
    args = parser.parse_args()

    rank, world_size, device = setup_distributed()
    param_general = parsing_parameters(args.config)
    param_general["result_path"] = args.result_path
    if rank == 0:
        print(f"INFO: operator tests on {world_size} GPU(s), config {args.config}", flush=True)

    # classical and RAPHA operators with the spectral index fitted later ("auto")
    classical = build(param_general, ROP_type="none", spectral_index="auto")["meas_op"]
    img_size, dtype = classical.get_img_size(), classical.get_data_type()

    # VisExchange round trip
    ex = classical._ex
    y = random_vis(ex.N_vis_ch, 1)
    report("VisExchange: max |w_to_ch(ch_to_w(y)) - y|", all_sum((ex.w_to_ch(ex.ch_to_w(y.view(1, 1, -1))).view(-1) - y).abs().max().item()), 1e-30)

    adjoint_test(classical, "WStackNUFFT", 10)

    x = random_image(20)
    report("WStackNUFFT: forward_adjoint_op vs adjoint_op(forward_op)",
           image_rel_diff(classical.forward_adjoint_op(x.clone()), classical.adjoint_op(classical.forward_op(x.clone()))), 1e-5)

    spectral_recovery(classical, "WStackNUFFT", -0.8, 30)

    # fixed alpha from the config == auto operator after set_spectral_index
    fixed = build(param_general, ROP_type="none", spectral_index=-1.1)["meas_op"]
    set_spectral_index(classical, -1.1, release=False)
    x = random_image(40)
    report("spectral index: fixed -1.1 vs set_spectral_index(-1.1)",
           image_rel_diff(classical.forward_adjoint_op(x.clone()), fixed.forward_adjoint_op(x.clone())), 1e-5)
    del fixed, classical
    torch.cuda.empty_cache()

    rapha = build(param_general, ROP_type="MROP", spectral_index="auto")["meas_op"]
    adjoint_test(rapha, "RAPHAOperator", 50)
    spectral_recovery(rapha, "RAPHAOperator", -0.8, 60)

    # the classical operator inside RAPHA (with the ROP weight correction) is still adjoint-consistent
    adjoint_test(rapha.visibility_operator(), "RAPHAOperator.visibility_operator()", 70)

    n_fail = all_sum(float(sum(not r for r in RESULTS)))
    if rank == 0:
        print(f"\n{len(RESULTS) - int(n_fail)}/{len(RESULTS)} tests passed", flush=True)
    cleanup_distributed()
    sys.exit(1 if n_fail else 0)
