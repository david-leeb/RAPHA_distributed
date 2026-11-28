# Configuration file

A configuration file is a `.json` list of sections. All sections except `main` are merged into one parameter dictionary, keys containing `_comment_` are ignored. Sections or keys that are missing take the default value given below. The fields of `main` can also be overwritten from the command line (see the [main README](../README.md#usage-and-examples)).

Provided configurations:

| File | Data | Method |
|---|---|---|
| `meerkat_4096_220ch_mrop.json` | MeerKAT, 220 channels, 4096 x 4096 | RAPHA (MROP) |
| `meerkat_4096_220ch_classical.json` | MeerKAT, 220 channels, 4096 x 4096 | classical (uncompressed) |
| `meerkat_debug.json` | MeerKAT, 10 channels, 4096 x 4096 | RAPHA, 10 iterations (quick test) |
| `3c273_1024_64ch_natural_mrop.json` | 3C273, 64 channels, 1024 x 1024 | RAPHA (MROP) |
| `3c273_1024_64ch_natural.json` | 3C273, 64 channels, 1024 x 1024 | classical (uncompressed) |
| `3c273_debug.json` | 3C273, 64 channels, 1024 x 1024 | RAPHA, 10 iterations (quick test) |

## main

| Field | Description | Default |
|---|---|---|
| `src_name` | name of the target source, used for the result sub-folder | name of `data_file` |
| `data_file` | folder with `msSpecs.mat` and one `*_data_ch_<n>.mat` file per channel (see [Measurement files](../README.md#measurement-files)) | required |
| `result_path` | folder where the result folder `<result_path>/<src_name>` is created | `./results` |
| `algorithm` | imaging algorithm, only `usara` | required |
| `im_dim_x`, `im_dim_y` | image size in pixels | 512 |
| `dl_shift`, `dm_shift` | shift of the phase centre in pixels | 0 |
| `vis_remove` | constant subtracted from all visibilities | 0 |
| `im_pixel_size` | pixel size in arcsec; if empty it is set from `superresolution` | `[]` |
| `superresolution` | pixel size as a fraction of the nominal resolution (used if `im_pixel_size` is empty) | 1.0 |
| `nfreqs` | number of channels to load, has to be at least the number of GPUs | required |
| `freq_num` | first channel to load (0-based) | required |
| `Q` | number of antennas | required |
| `groundtruth` | path of the ground-truth image (`.fits`) to compute the SNR, if available | `[]` |
| `run_id` | number of the run, appended to the output file names | `[]` |

## ROP

| Field | Description | Default |
|---|---|---|
| `ROP_type` | `MROP` for RAPHA, `none` for classical imaging | `none` |
| `ROP_rv_type` | random variables of the projections, `unitary` or `gaussian` | `unitary` |
| `ROP_N_ratio` | target size of the compressed data relative to the number of pixels | 1.0 |
| `ROP_epsilon_n` | ratio between the antenna and the batch/channel compression | 1.0 |
| `ROP_seed` | seed of the random projections | 1 |
| `ROP_Q`, `ROP_B` | number of antennas and of batches; taken from the data if not given | from data |

The dimensions `P`, `M_B` and `M_K` are computed from the data with `solve_epsilon_same_aa`.

## flag

| Field | Description | Default |
|---|---|---|
| `flag_imaging` | run the imaging (otherwise only the dirty image and PSF are computed) | true |
| `flag_data_weighting` | compute imaging weights (`briggs` or `uniform`) | true |
| `verbose` | print information during the run | true |

## weighting

| Field | Description | Default |
|---|---|---|
| `weight_type` | `briggs`, `uniform` or `natural` | `briggs` |
| `weight_robustness` | Briggs robustness parameter | 0 |

## spectral

| Field | Description | Default |
|---|---|---|
| `spectral_index` | power-law sky spectrum `x * (nu/nu0)^alpha` with `nu0` the mean frequency: `null` (flat spectrum), a fixed `alpha`, or `"auto"` | `null` |
| `spectral_pilot_itr` | `"auto"` only: iterations of each pilot reconstruction | 100 |
| `spectral_pilot_rounds` | `"auto"` only: number of pilot reconstruction + fit rounds | 3 |

With `"auto"`, alpha is fitted at the start of the run: a short uSARA reconstruction (one major cycle of `spectral_pilot_itr` iterations), then alpha is fitted by minimising the data misfit of this image, and the operator is updated. This is repeated `spectral_pilot_rounds` times (the fitted values add up). One round is biased towards a flat spectrum, three rounds give results equivalent to the best fixed alpha.

## computing

| Field | Description | Default |
|---|---|---|
| `ncpus` | number of CPU threads | all available |
| `meas_dtype` | precision of the measurement operator: `single` or `double` | `double` |
| `prox_device` | device of the prox operator: `cuda` or `cpu` | `cuda` |
| `prox_dtype` | precision of the prox operator: `single` or `double` | `single` |

## nufft

| Field | Description | Default |
|---|---|---|
| `nufft_num_plans` | number of individual cuFINUFFT plans per GPU, the other w-stacks share one plan (saves memory); `none` gives every stack its own plan | `none` |
| `wstack_partition` | distribute whole w-stacks over the GPUs (`true`), keep the channel partition (`false`), or `auto` (w-stacks if every GPU gets at least 2) | `auto` |
| `wstack_cost` | fixed cost of a w-stack in visibilities, used to balance the w-stacks over the GPUs | mean stack size |
| `wstack_cache` | cache the w-stack centres in `./wstacks` | true |

## usara and usara_default

| Field | Description | Default |
|---|---|---|
| `heu_reg_param_scale` | scaling of the heuristic regularisation parameter | 1.0 |
| `im_min_itr` | minimum number of iterations of a major cycle | 200 |
| `im_max_itr` | maximum number of iterations of a major cycle | 2000 |
| `im_var_tol` | tolerance on the relative image variation of a major cycle | 1e-5 |
| `im_max_outer_itr` | maximum number of major cycles (reweighting) | 20 |
| `im_var_outer_tol` | tolerance on the relative image variation between major cycles | 1e-3 |
| `reweighting_save` | save the model and residual image after every major cycle | false |
