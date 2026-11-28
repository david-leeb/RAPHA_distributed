"""
Compare the FITS results of two imaging runs (e.g. new code vs a reference run).

For every model image in the test folder with a counterpart of the same name in the reference
folder, print the SNR of the model image w.r.t. the reference model image and the standard
deviation of both normalised residual images.

    python tests/compare_results.py <test result folder> <reference result folder> [--min_snr 40]

Exit code 1 if a model image has an SNR below --min_snr (or no pair was found).
"""

import os
import sys
import glob
import argparse

import numpy as np
from astropy.io import fits


def snr(x, x_ref):
    """20 log10(||x_ref|| / ||x - x_ref||) in dB."""
    return 20 * np.log10(np.linalg.norm(x_ref) / max(np.linalg.norm(x - x_ref), 1e-30))


def load(path):
    """FITS image as a float64 array (None if the file does not exist)."""
    return fits.getdata(path).astype(np.float64).squeeze() if os.path.exists(path) else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="compare two result folders")
    parser.add_argument("test", type=str)
    parser.add_argument("reference", type=str)
    parser.add_argument("--min_snr", type=float, default=40.0)
    args = parser.parse_args()

    n_pairs, ok = 0, True
    for f in sorted(glob.glob(os.path.join(args.test, "*model_image.fits"))):
        name = os.path.basename(f)
        x_ref = load(os.path.join(args.reference, name))
        if x_ref is None:
            continue
        n_pairs += 1
        x = load(f)
        s = snr(x, x_ref)
        ok = ok and s >= args.min_snr
        print(f"{name}\n  SNR vs reference: {s:.2f} dB, total flux {x.sum():.4f} (reference {x_ref.sum():.4f})")
        for suffix in ["normalised_residual_dirty_image.fits", "normalised_residual_dirty_image_ROP.fits"]:
            r_name = name.replace("model_image.fits", suffix)
            r, r_ref = load(os.path.join(args.test, r_name)), load(os.path.join(args.reference, r_name))
            if r is not None and r_ref is not None:
                print(f"  {suffix}: std {r.std():.4e} (reference {r_ref.std():.4e})")

    if n_pairs == 0:
        print("no matching model images found")
    print("PASS" if ok and n_pairs else "FAIL")
    sys.exit(0 if ok and n_pairs else 1)
