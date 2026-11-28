# Distributed RAPHA imaging
[![python](https://img.shields.io/badge/Python-3.12-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![license](https://img.shields.io/badge/license-GPL--3.0-brightgreen.svg)](LICENSE)

- [Distributed RAPHA imaging](#distributed-rapha-imaging)
  - [Description](#description)
  - [Dependencies](#dependencies)
  - [Installation](#installation)
  - [Input Files](#input-files)
    - [Measurement files](#measurement-files)
    - [Configuration file](#configuration-parameter-file)
  - [Usage and Examples](#usage-and-examples)
  - [Code structure](#code-structure)
    - [Adding operators and solvers](#adding-operators-and-solvers)
  - [Tests](#tests)

## Description

This repository provides a multi-GPU PyTorch implementation of wide-band radio-interferometric (RI) imaging with ``uSARA`` from data compressed with ``RAPHA``, i.e. the modulated rank-one projections (MROP) of the visibilities, as well as from the uncompressed visibilities (classical imaging).

``uSARA``[1,2] is the unconstrained counterpart of the ``SARA`` algorithm. It is underpinned by the forward-backward algorithmic structure for solving inverse imaging problem and uses a handcrafted sparsity-based image model.

``MROP`` (see the [`mrop_dl`](https://github.com/Taylor-Chu/mrop_dl) repository) is a data dimensionality reduction technique for radio interferometry. The covariance matrix of the visibilities of each time snapshot is projected onto rank-one matrices, and the resulting projections are modulated across snapshots and channels. When the compressed data size is close to the number of image pixels, imaging from the compressed data reaches the quality of imaging from the full visibilities, at a fraction of the data size.

The imaging problem is distributed over all GPUs of a node (one process per GPU, `torchrun`):
- the **NUFFT** with w-stacking is distributed over the **w-stacks**: every GPU owns whole w-stacks;
- the **data and the MROP** are distributed over the **channels**: every GPU owns a set of channels;
- the visibilities are moved between the two layouts with one all-to-all per operator application;
- the **SARA prior** is distributed over the **wavelet bases**.

A single grey image is reconstructed for the whole band. A power-law sky spectrum `x * (nu/nu0)^alpha` can be included in the measurement operator, with a fixed spectral index `alpha` or with `alpha` fitted automatically from short pilot reconstructions at the start of the run.

The details of these algorithms are discussed in the following papers.

>[1] Repetti, A., & Wiaux, Y., [A forward-backward algorithm for reweighted procedures: Application to radio-astronomical imaging](https://doi.org/10.1109/ICASSP40776.2020.9053284). *IEEE ICASSP 2020*, 1434-1438, 2020.
>
>[2] Terris, M., Dabbech, A., Tang, C., & Wiaux, Y., [Image reconstruction algorithms in radio interferometry: From handcrafted to learned regularization denoisers](https://doi.org/10.1093/mnras/stac2672). *MNRAS, 518*(1), 604-622, 2023.


We also point the readers to the [Small-scale RI imaging](https://github.com/basp-group/Small-scale-RI-imaging) repository (single-GPU ``uSARA`` and ``AIRI``) on which this code is based.

## Dependencies

The code builds on the following packages, parts of which are included in `src/` (with modifications):

1. [`RI Measurement Operator`](https://github.com/basp-group/RI-measurement-operator/tree/python) for the radio-interferometric measurement operator and the imaging weights (`src/operators/meas_op*.py`, `src/operators/nufft.py`, `src/data/imaging_weight.py`);
2. [`mrop_dl`](https://github.com/Taylor-Chu/mrop_dl) for the MROP operator (`src/operators/rapha.py`, `src/operators/solve_epsilon.py`, `src/data/weighting_correction.py`);
3. [`cuFINUFFT`](https://github.com/flatironinstitute/finufft) for the GPU NUFFT;
4. [`PyTorch Wavelet Toolbox`](https://github.com/v0lta/PyTorch-Wavelet-Toolbox) for the SARA wavelet dictionary.

>[3] Wolter, M., Blanke, F., Garcke, J., & Hoyt, C. T., [ptwt-The PyTorch Wavelet Toolbox](https://www.jmlr.org/papers/v25/23-0636.html). *JLMR*, 25(80), 1-7. 2024.

## Installation

Clone the repository; the full path to this repository is referred to as `$RAPHA` in the remainder of the documentation.

We recommend to start by creating virtual environment with Python version 3.12 or higher using management tools such as ``conda`` or ``venv``. Refer to [PyTorch official website](https://pytorch.org) for the proper command to install the adequate PyTorch version with CUDA. Finally, install other required packages using the following command:

```bash
pip install -r requirements.txt
```

The code needs at least one NVIDIA GPU. The tested environment is the Docker image `davidleeb24/mrop:v6` (Python 3.12, PyTorch 2.11, cuFINUFFT 2.5, 4 x H100 80 GB).

## Input Files
### Measurement files
The data of one observation is a folder (the `data_file` in the configuration) containing:

```python
  "msSpecs.mat"              # "freqs": frequency of every channel (Hz), "uvw": u, v, w coordinates (in m) of all rows
  "<name>_data_ch_<n>.mat"   # one file per channel n = 1, 2, ...:
      "data_I"               # vector; data (Stokes I) of the unflagged rows
      "weightsNat"           # vector; natural weights (inverse of the noise standard deviation)
      "flag"                 # vector; True for the rows of uvw that are kept
      "ant1_flagged", "ant2_flagged", "batches_flagged"   # optional: antennas and snapshot of every kept row
                                                          # (otherwise derived from "flag", assuming all baselines per snapshot)
```

Channel files with empty data are skipped. The loaded and concatenated data are cached in `$RAPHA/data_cache/` (one folder per dataset and channel range, refreshed automatically when the size of a `.mat` file changes, so copying or moving the data keeps it valid), and the w-stack centres in `$RAPHA/wstacks/`.

To extract the measurement files from Measurement Set Tables (MS), you can use the utility Python script `$RAPHA/ms2mat/ms2mat.py`. Instructions are provided in the [Readme File](ms2mat/README.md).

### Configuration (parameter) file
The configuration file is a ``.json`` format file comprising all parameters of a run. The configurations for the MeerKAT and 3C273 data sets are provided in `$RAPHA/config/`. A detailed description about the fields in the configuration file is provided [here](config/README.md).

## Usage and Examples
The imager is launched with `torchrun` on all GPUs of the node (the number of GPUs can not exceed the number of channels):

```bash
torchrun --standalone --nproc_per_node=4 run_imager.py -c config/meerkat_4096_220ch_mrop.json
```

It also accepts 10 optional name-argument pairs which will overwrite corresponding fields in the configuration file.

```bash
torchrun --standalone --nproc_per_node=4 run_imager.py \
    -c $PTH_CONFIG \                    # path of the configuration file
    --src_name $SRC_NAME \               # name of the target src used for output filenames
    --data_file $DATA_FILE \             # path of the measurement folder
    --result_path  $RESULT_PATH \        # path where the result folder will be created
    --algorithm  $ALGORITHM \            # algorithm that will be used for imaging (usara)
    --im_dim_x  $IM_DIM_X \              # horizontal number of pixels in the final reconstructed image
    --im_dim_y  $IM_DIM_Y \              # vertical number of pixels in the final reconstructed image
    --im_pixel_size  $IM_PIXEL_SIZE \    # pixel size of the reconstructed image in the unit of arcsec
    --superresolution  $SUPERRE \        # used if pixel size not provided
    --groundtruth  $GROUNDTRUTH \        # path of the groundtruth image when available
    --run_id  $RUN_ID                    # identification number of the imaging run used for output filenames
```

The results are saved in `<result_path>/<src_name>/`, with a file prefix giving the method (`MROP` or `classical`), the regularisation scale, the number of channels and, for MROP, the compression dimensions:

```python
  "*_dirty.fits"                                    # normalised dirty image
  "*_psf.fits"                                      # point spread function
  "*_model_image.fits"                              # reconstructed image
  "*_residual_dirty_image.fits"                     # residual dirty image (normalised: "*_normalised_residual_dirty_image.fits")
  "*_residual_dirty_image_ROP.fits"                 # MROP only: residual computed with the uncompressed visibilities
                                                    # (normalised: "*_normalised_residual_dirty_image_ROP.fits")
```

On the EIDF GPU service, the files in `jobs/` are used: `jobs/run_imager.yml` runs the imager as a Kubernetes job (`kubectl create -f jobs/run_imager.yml`), `jobs/launch_interactive.sh` starts an interactive pod (`jobs/run_interactive.yml`), and `jobs/profile_imager.yml` / `jobs/run_profiler.sh` profile a run with Nsight Systems.

## Code structure

```
run_imager.py                 entry point: command line, configuration file, distributed setup
config/                       configuration files and their description
jobs/                         Kubernetes jobs (EIDF GPU service) and the Nsight Systems profiling script
src/
  imager.py                   build_measurement_operator (data -> distributed operator) and imager (uSARA run)
  utils/imaging_param.py      configuration -> parameters of the operator, prox and solver
  data/                       loading and caching of the channel files, imaging weights, MROP weight correction
  parallel/                   distributed helpers (gpu_utils), ch-layout <-> w-layout exchange (vis_exchange),
                              w-stacking and the per-stack NUFFT sub-operators (wstacking)
  operators/
    meas_op.py, meas_op_nufft.py, nufft.py    single-GPU base classes and the cuFINUFFT operator
    base.py                   DistMeasOp: interface of the distributed operators (op norm, PSF)
    wstack_nufft.py           WStackNUFFT: classical distributed operator (w-stacked NUFFT)
    rapha.py                  RAPHAOperator: WStackNUFFT followed by MROP
    solve_epsilon.py          MROP dimensions from the data size
    spectral.py               power-law spectral index (fit and apply)
  prox/                       SARA proximity operator with positivity, distributed over the wavelet bases
  solvers/                    distributed forward-backward and uSARA (FBSARADist)
tests/                        operator tests, quick and full-size regression tests
```

### Adding operators and solvers

The solvers only use the interface of `DistMeasOp` (`src/operators/base.py`). A new measurement operator derives from `DistMeasOp` and implements:

- `adjoint_op(y)`: measurements -> image on rank 0;
- `visibility_operator()`: the `WStackNUFFT` that computes its visibilities (the operator itself for a new gridding operator);
- `from_visibilities(y_ch)`: visibilities in channel layout -> its measurements (e.g. another compression);
- `data_misfit(meas, pred)`: squared distance between measurements, the same value on every rank.

`forward_op`, `forward_adjoint_op`, `get_op_norm` and `get_psf` are then provided by the base class (and can be overridden with a faster path, as `WStackNUFFT.forward_adjoint_op` does). The spectral index fit works with every such operator. All methods are collective, i.e. they are called on every rank.

A new solver uses only these methods of the operator and lives in `src/solvers/` next to `FBSARADist`; the imager creates it in `imager()` after `build_measurement_operator`.

## Tests

`tests/` contains tests to run on a GPU node from the repository root:

```bash
bash tests/run_tests.sh 4      # ~10 min: operator tests and 1 vs 4 GPU imaging on meerkat_debug
bash tests/run_regression.sh config/meerkat_4096_220ch_mrop.json <reference result folder>   # full-size run vs a reference
```

- `tests/test_operators.py`: adjoint tests of both operators, the channel/w-stack exchange, the w-layout shortcut of `WStackNUFFT`, a fixed vs fitted spectral index, and the recovery of a known spectral index;
- `tests/compare_results.py`: SNR of the model images and residual statistics of two result folders.

The logs and results of the tests are written to `$RAPHA/results/tests/`.
