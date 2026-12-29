"""PIDA, reproduced from DICaugment 1.0.7 (NPSNoise / functional.add_noise_nps) with numpy only.

Source: DICaugment (J. McIntosh, M. M. Farhangi, FDA/DIDSR), https://github.com/DIDSR/dicaugment, MIT licence.
The functions below reproduce dicaugment/augmentations/dicom/functional.py (_nps_radial_to_cartesian,
_generate_NPS_noise, _noise_to_3d, add_noise_nps). Differences, all checked in e2p1_dicaugment_audit.py:
  * _nps_radial_to_cartesian is vectorised (same result: the index of the minimum |f_radial - f|, first on ties,
    searched in the first len-1 values, as in the original);
  * the random generator is explicit (np.random.RandomState(seed)) for reproducibility; with the same seed it gives
    EXACTLY what the package gives after np.random.seed(seed).
The kernels (.npy, normalised radial NPS) are in dicaugment_kernels/ (copied from the installed package).

What PIDA does, as read from the code:
  1. the kernel's radial NPS (fixed table, 100 points) -> 2-D Cartesian grid (H, W) of the image;
  2. ONE 2-D field: uniform random phase, IFFT, real + imag, normalised to SD 1;
  3. the SAME 2-D field is repeated on all slices (np.repeat along depth) -> z-correlation 1 at every lag;
     the noise is stationary (same magnitude in lung and in soft tissue);
  4. multiplied by magnitude (= SD in HU), converted with astype(int16) (truncation towards zero), then added.
  The image is (H, W, D): depth is the LAST axis (our volumes are (Z, H, W) and are transposed).
"""
import os

import numpy as np

KERNELE = ["b10f", "b20f", "b22f", "b26f", "b30f", "b31f", "b35f", "b36f", "b40f", "b41f", "b43f", "b45f", "b46f",
           "b50f", "b60f", "b70f", "b75f", "b80f", "bone", "boneplus", "chest", "detail", "edge", "lung", "soft",
           "standard"]


def load_kernel(kdir, name):
    return np.load(os.path.join(kdir, f"{name.lower()}.npy"))


def map_kernel(k):
    """DICOM kernel of the scan -> DICaugment name; returns (name, exact?). Unsupported kernels -> 'standard'."""
    s = str(k or "").strip().lower().replace("'", "").replace("[", "").replace("]", "").split(",")[0].strip()
    if s in KERNELE:
        return s, True
    for cand in KERNELE:            # e.g. "b30f/2" or "b45f smooth"
        if s.startswith(cand):
            return cand, True
    return "standard", False


def nps_radial_to_cartesian(rad_nps, shape, x_step, y_step):
    freq_row = np.fft.fftfreq(n=shape[1], d=x_step)
    freq_col = np.fft.fftfreq(n=shape[0], d=y_step)
    sf = np.asarray(rad_nps["Spatial_frequency"], float)[:-1]
    val = np.asarray(rad_nps["nNPS"], float)
    rr = np.sqrt(freq_row[None, :] ** 2 + freq_col[:, None] ** 2)
    idx = np.argmin(np.abs(sf[None, None, :] - rr[..., None]), axis=-1)
    out = val[idx].astype(float)
    out[out < 0] = 0
    return out


def generate_nps_noise(nps, rs):
    n = rs.random_sample(nps.shape).astype("float64")
    phase_shift = np.sqrt(nps) * (np.cos(2 * np.pi * n) + 1j * np.sin(2 * np.pi * n))
    ift = np.fft.ifftn(phase_shift, axes=tuple(range(nps.ndim)))
    noise = np.real(ift) + np.imag(ift)
    return noise / np.std(noise)


def unit_field_2d(kdir, kernel, shape_hw, x_step, y_step, seed):
    """2-D field with SD 1 (step 2). shape_hw = (H, W)."""
    nps = nps_radial_to_cartesian(load_kernel(kdir, kernel), shape_hw, x_step, y_step)
    return generate_nps_noise(nps, np.random.RandomState(int(seed) & 0xFFFFFFFF))


def add_pida_zhw(vol_zhw, field_2d, magnitude):
    """Steps 3-4 on a (Z, H, W) volume: same field on every slice, x magnitude, astype(int16), added.
    Returns float32 (integer values, as DICaugment on int16 images)."""
    n = (field_2d * magnitude).astype(np.int16).astype(np.float32)
    return vol_zhw.astype(np.float32) + n[None, :, :]
