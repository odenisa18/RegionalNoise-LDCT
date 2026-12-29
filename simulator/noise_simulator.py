"""Low-dose CT noise simulator (image-based, projection-domain, incremental variance) + comparators.

Main method ("virtual sinogram", report section 5), per CT volume, slice by slice, on the native grid:
  1. HU -> linear attenuation mu (1/mm); out-of-FOV / below-air pixels -> air.
  2. Fan-beam forward projection (equiangular detector) -> line integrals p.
  3. Noise texture (reconstruction kernel). LUNA16 mixes vendors and kernels and has no DICOM headers, so the
     texture is taken from the scan itself ("scan", the production setting): the noise is reconstructed with a
     plain ramp filter and then re-weighted radially in frequency so that its NPS has the shape of the scan's own
     noise NPS (the NPS-filtering step of Alsaihati et al., Med Phys 2025). The scan's noise NPS is measured in
     homogeneous soft tissue on the DIFFERENCE of adjacent slices, where anatomy cancels and noise does not.
     Alternatives: a fixed filter, or "auto" (best of a list of analytic filters, by f_mean/f_med).
  4. Per-slice I0 calibration in soft tissue (follows tube-current modulation along z):
        I0(z) = I0_ref * (sigma_ref / sigma_measured)^2
  5. Incremental noise for dose fraction f (only the MISSING noise is added; Yu et al. 2012 form):
        var = (1/f - 1) * exp(p) / N0  +  s_e^2 * (1/f^2 - 1) * exp(2p) / N0^2,   N0 = I0 * b(gamma) * w(beta)
     b(gamma) = bowtie, w(beta) = angular tube-current modulation (mA per view ~ attenuation^s, mean 1; Gies 1999),
     s_e^2 = electronic noise (counts^2). Mayo's 10 % chest images contain all three (Moen et al., Med Phys 2021:
     bowtie, per-view AEC and electronic noise; at 10 % chest the noise is ~16 % above the quantum-only prediction,
     attributed to electronic noise). s_e^2 is fitted on the Mayo calibration patients.
     noise_domain "log" (default) adds Gaussian noise to the line integrals (Yu 2012, the Mayo reference);
     "counts" adds it to the transmitted counts and takes the log (Zeng et al., IEEE TNS 2015), which also gives
     the small positive bias / streaks of photon-starved rays (counts clipped at counts_floor).
     The per-slice I0 calibration (step 4) treats the full-dose noise as quantum noise (bowtie + modulation).
  6. FBP of the NOISE sinogram only -> noise image (HU); optional correlation along z (variance renormalised);
     added to the original image. Anatomy is never re-reconstructed.
  7. Like a scanner, the result is not allowed below the storage floor of CT images (-1024 HU, or the lowest value
     of the original if that is lower). At low dose this clipping is what makes air and lung slightly brighter.

Comparators (report section 5, "independent comparator" and negative control):
  * image-domain noise (Divel & Pelc / PIDA family): white Gaussian noise filtered with sqrt(NPS) measured
    in the scan, scaled per slice to sigma_orig * sqrt(1/f - 1). Independent of the virtual sinogram.
  * white Gaussian noise with the same per-slice sigma (negative control: shows that texture matters).

NPS measurement follows AAPM TG-233 practice: square ROIs (default 64x64) fully inside a mask, mean (or plane)
removed, |FFT|^2 * dx*dy / (Nx*Ny), averaged; radial bins of 0.025 mm^-1; f_peak, f_med (median of the 2-D
power), f_mean reported.
"""
import math
import zlib

import numpy as np
import torch
import torch.nn.functional as F

SIMULATOR_VERSION = "2.0.0"

DEFAULT_CONFIG = {
    "geometry": {"n_views": 1152, "n_det": 736, "sid_mm": 595.0, "fov_mm": 500.0},
    # name: ramp | shepp | cosine | hamming | hann | scan | auto
    #   "scan": ramp + radial re-weighting so the noise NPS has the shape measured in the scan itself (production)
    #   "auto": picks from "candidates" per scan (f_mean/f_med match)
    # ramp_boost: sharp kernels, ramp * (1 + k f^2) with k given in the "cutoff" slot
    "filter": {"name": "hann", "cutoff": 1.0,
               "candidates": [["ramp_boost", 4.0], ["ramp_boost", 2.0], ["ramp_boost", 1.0], ["ramp_boost", 0.5],
                              ["ramp", 1.0], ["shepp", 1.0], ["hamming", 1.0], ["hann", 1.0], ["hann", 0.8],
                              ["cosine", 1.0], ["hann", 0.65], ["hann", 0.5]]},
    "bowtie_strength": 1.5,
    "electronic_noise_var": 0.0,  # counts^2 per ray, same units as I0 (fitted on Mayo)
    # angular tube-current modulation: w(beta) ~ exp(s * p_max(beta)), normalised to mean 1 over the rotation;
    # p_max = thickest line integral in the central half of the detector; s = 0.5 = "sqrt of attenuation" rule
    "tcm_strength": 0.0,
    "tcm_limits": [0.25, 4.0],
    "noise_domain": "log",  # log | counts
    "counts_floor": 1.0,
    "mu_water_per_mm": 0.0192,
    "I0_ref": 1.0e5,
    "calibration": {
        "mode": "per_slice",
        "hu_min": -150.0,
        "hu_max": 150.0,
        "erode_px": 4,
        "blur_sigma_px": 1.5,
        "min_pixels": 400,
        "smooth_slices": 9,
        "sigma_correction": 1.0,  # multiplies the measured noise (fitted on Mayo calibration patients)
        "mask_smooth_px": 2.0,  # tissue masks are defined on a smoothed copy, so the noise does not pick the pixels
    },
    # freq_correction: patient-image NPS estimates are biased low by residual anatomy; the true noise frequency is
    # estimate * freq_correction (fitted on Mayo calibration patients, where the pure noise is known)
    # use_slice_difference: measure the scan's noise NPS on adjacent-slice differences (anatomy cancels)
    # texture_f_lo_per_mm: below this frequency the "scan" re-weighting is held constant (little noise power there,
    #                      and what is left of the anatomy sits there); texture_smooth_bins: moving average on the gain
    "nps": {"roi_px": 64, "roi_px_patient": 32, "step_frac": 0.5, "bin_width_per_mm": 0.025,
            "filter_selection_slices": 12, "freq_correction": 1.0, "use_slice_difference": True,
            "texture_f_lo_per_mm": 0.1, "texture_smooth_bins": 3},
    "z_noise_sigma_slices": 0.0,
    "air_threshold_hu": -1500.0,
    "output_floor_hu": -1024.0,  # storage floor of CT images; None = no clipping
    "slice_batch": 8,
    "view_chunk_fwd": 48,
    "view_chunk_bp": 32,
}


def merge_config(user=None):
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CONFIG.items()}
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def stable_seed(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------------------------------------
class FanBeam:
    """Equiangular fan-beam geometry, full 2*pi rotation, forward projector + FBP (Kak & Slaney)."""

    def __init__(self, n_views=1152, n_det=736, sid_mm=595.0, fov_mm=500.0, filter_name="hann",
                 cutoff=1.0, bowtie_strength=0.0, device="cuda", chunk_fwd=48, chunk_bp=32):
        self.V, self.K, self.D = int(n_views), int(n_det), float(sid_mm)
        self.device = torch.device(device)
        self.chunk_fwd, self.chunk_bp = int(chunk_fwd), int(chunk_bp)
        half_fan = math.asin(min(0.999, fov_mm / 2.0 / self.D))
        self.alpha = 2.0 * half_fan / (self.K - 1)  # angular detector pitch (rad)
        self.gam = (torch.arange(self.K, device=self.device, dtype=torch.float32) - (self.K - 1) / 2.0) * self.alpha
        self.beta = torch.arange(self.V, device=self.device, dtype=torch.float32) * (2.0 * math.pi / self.V)
        self.dbeta = 2.0 * math.pi / self.V
        self.filter_name, self.cutoff = filter_name, float(cutoff)
        self.bowtie = torch.exp(-float(bowtie_strength) * (self.gam / self.gam.abs().max()) ** 2)  # (K,)
        self._G = self._filter_freq()
        self.scale = 1.0
        self.scale = self._calibrate_scale()

    def _filter_freq(self):
        K, a = self.K, self.alpha
        n = torch.arange(-(K - 1), K, device=self.device, dtype=torch.float64)
        g = torch.zeros_like(n)
        g[n == 0] = 1.0 / (8.0 * a * a)
        odd = (n.abs() % 2) == 1
        g[odd] = -1.0 / (2.0 * math.pi ** 2 * torch.sin(n[odd] * a) ** 2)
        self._nfft = 1 << int(math.ceil(math.log2(3 * K)))
        kern = torch.zeros(self._nfft, device=self.device, dtype=torch.float64)
        kern[: 2 * K - 1] = g
        G = torch.fft.rfft(kern)
        fn = torch.fft.rfftfreq(self._nfft, device=self.device, dtype=torch.float64) / 0.5  # 0..1 of Nyquist
        name = self.filter_name.lower()
        boost = name in ("ramp_boost", "boost")
        x = fn if boost else fn / max(self.cutoff, 1e-6)
        if boost:  # edge-enhancing (sharp) kernel: ramp * (1 + k f^2); here "cutoff" holds k
            w = 1.0 + self.cutoff * fn ** 2
        elif name == "ramp":
            w = torch.ones_like(fn)
        elif name in ("shepp", "shepp-logan", "shepp_logan"):
            w = torch.sinc(x / 2.0)
        elif name == "cosine":
            w = torch.cos(math.pi * x / 2.0)
        elif name == "hamming":
            w = 0.54 + 0.46 * torch.cos(math.pi * x)
        elif name == "hann":
            w = 0.5 + 0.5 * torch.cos(math.pi * x)
        else:
            raise ValueError(f"unknown filter {self.filter_name}")
        w = torch.where(x <= 1.0, w, torch.zeros_like(w))
        return (G * w).to(torch.complex64)

    def filter_sino(self, sino):
        """sino (B,V,K) -> filtered (B,V,K); includes the D*cos(gamma) pre-weight and the alpha step."""
        q = sino * (self.D * torch.cos(self.gam))
        Q = torch.fft.rfft(q, n=self._nfft, dim=-1) * self._G
        full = torch.fft.irfft(Q, n=self._nfft, dim=-1)
        return full[..., self.K - 1: 2 * self.K - 1] * self.alpha

    def forward(self, img, px, py, step=None):
        """img (B,H,W) attenuation (1/mm) -> line integrals (B,V,K). px/py = pixel size in x/y (mm)."""
        B, H, W = img.shape
        step = float(step or min(px, py))
        R = 0.5 * math.hypot(H * py, W * px)
        t = torch.arange(self.D - R, self.D + R, step, device=self.device, dtype=torch.float32)
        inp = img.unsqueeze(0)  # (1,B,H,W): slices as channels share the same sampling grid
        cg, sg = torch.cos(self.gam), torch.sin(self.gam)
        out = torch.empty(B, self.V, self.K, device=self.device, dtype=torch.float32)
        for v0 in range(0, self.V, self.chunk_fwd):
            b = self.beta[v0: v0 + self.chunk_fwd]
            C = b.shape[0]
            cb, sb = torch.cos(b)[:, None], torch.sin(b)[:, None]
            dx = -cb * cg[None] - sb * sg[None]  # (C,K) ray direction
            dy = -sb * cg[None] + cb * sg[None]
            X = (self.D * cb)[:, :, None] + t[None, None, :] * dx[:, :, None]  # (C,K,T)
            Y = (self.D * sb)[:, :, None] + t[None, None, :] * dy[:, :, None]
            grid = torch.stack((X / ((W - 1) / 2.0 * px), Y / ((H - 1) / 2.0 * py)), dim=-1)
            grid = grid.reshape(1, C * self.K, t.shape[0], 2)
            s = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            out[:, v0: v0 + C] = (s.sum(-1) * step).reshape(B, C, self.K)
        return out

    def fbp(self, sino, H, W, px, py, filtered=False):
        """sino (B,V,K) -> image (B,H,W) in the units of the projected quantity (1/mm)."""
        q = sino if filtered else self.filter_sino(sino)
        B = q.shape[0]
        ys = (torch.arange(H, device=self.device, dtype=torch.float32) - (H - 1) / 2.0) * py
        xs = (torch.arange(W, device=self.device, dtype=torch.float32) - (W - 1) / 2.0) * px
        Yg, Xg = torch.meshgrid(ys, xs, indexing="ij")
        img = torch.zeros(B, H, W, device=self.device, dtype=torch.float32)
        for v0 in range(0, self.V, self.chunk_bp):
            b = self.beta[v0: v0 + self.chunk_bp]
            C = b.shape[0]
            cb, sb = torch.cos(b)[:, None, None], torch.sin(b)[:, None, None]
            a_ = self.D - (Xg[None] * cb + Yg[None] * sb)  # along the central ray
            b_ = -Xg[None] * sb + Yg[None] * cb  # across
            gam = torch.atan2(b_, a_)
            inv_l2 = 1.0 / (a_ * a_ + b_ * b_)
            gx = (gam / self.alpha + (self.K - 1) / 2.0) / (self.K - 1) * 2.0 - 1.0
            grid = torch.stack((gx, torch.zeros_like(gx)), dim=-1)  # (C,H,W,2)
            inp = q[:, v0: v0 + C].permute(1, 0, 2).unsqueeze(2).contiguous()  # (C,B,1,K)
            s = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=True)  # (C,B,H,W)
            img += (s * inv_l2[:, None]).sum(0)
        return img * self.dbeta * self.scale

    def _calibrate_scale(self, n=256, px=0.8):
        """Reconstruct a noise-free uniform disk and return the factor that makes its centre exact."""
        mu = 0.02
        ys = (torch.arange(n, device=self.device) - (n - 1) / 2.0) * px
        Yg, Xg = torch.meshgrid(ys, ys, indexing="ij")
        disk = ((Xg ** 2 + Yg ** 2) <= (0.35 * n * px) ** 2).float() * mu
        rec = self.fbp(self.forward(disk[None], px, px), n, n, px, px)[0]
        centre = rec[(Xg ** 2 + Yg ** 2) <= (0.2 * n * px) ** 2].mean().item()
        return mu / centre if centre > 0 else 1.0


# ----------------------------------------------------------------------------------------------
def hu_to_mu(hu, mu_w, air_thr=-1500.0):
    hu = torch.where(hu < air_thr, torch.full_like(hu, -1000.0), hu)
    return torch.clamp(mu_w * (1.0 + hu / 1000.0), min=0.0)


def _gauss_kernel(sigma, device):
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def highpass(img, sigma):
    """img (B,H,W) -> img - gaussian_blur(img)."""
    k = _gauss_kernel(sigma, img.device)
    r = (k.numel() - 1) // 2
    x = img.unsqueeze(1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return img - x.squeeze(1)


def tissue_mask(hu, hu_min, hu_max, erode_px):
    m = ((hu >= hu_min) & (hu <= hu_max)).float().unsqueeze(1)
    if erode_px > 0:
        m = 1.0 - F.max_pool2d(1.0 - m, 2 * erode_px + 1, stride=1, padding=erode_px)
    return m.squeeze(1) > 0.5


def smooth_tissue_mask(hu, cal):
    """Soft-tissue mask computed on a Gaussian-smoothed copy of hu (B,H,W tensor). On the raw image, pixels with
    large noise fall outside the HU window and are removed, which biases noise level and texture low."""
    s = float(cal.get("mask_smooth_px", 0.0))
    base = hu - highpass(hu, s) if s > 0 else hu
    return tissue_mask(base, cal["hu_min"], cal["hu_max"], int(cal["erode_px"]))


def robust_sigma(hp, mask, min_pixels):
    """Per-slice 1.4826*MAD of high-passed values inside mask; NaN when too few pixels."""
    out = []
    for i in range(hp.shape[0]):
        v = hp[i][mask[i]]
        if v.numel() < min_pixels:
            out.append(float("nan"))
            continue
        med = v.median()
        out.append(1.4826 * (v - med).abs().median().item())
    return np.array(out, dtype=np.float64)


def smooth_log_i0(i0, win):
    x = np.log(np.asarray(i0, dtype=np.float64))
    ok = np.isfinite(x)
    if not ok.any():
        raise RuntimeError("no slice had enough soft tissue to calibrate I0")
    idx = np.arange(x.size)
    x = np.interp(idx, idx[ok], x[ok])
    if win > 1:
        h = win // 2
        x = np.array([np.median(x[max(0, i - h): i + h + 1]) for i in idx])
    return np.exp(x)


# ----------------------------------------------------------------------------------------------
def roi_corners(mask2d, roi, step):
    """Top-left corners of roi x roi squares lying fully inside mask2d (numpy bool)."""
    H, W = mask2d.shape
    if H < roi or W < roi:
        return []
    ii = np.pad(mask2d.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    out = []
    for y in range(0, H - roi + 1, step):
        for x in range(0, W - roi + 1, step):
            s = ii[y + roi, x + roi] - ii[y, x + roi] - ii[y + roi, x] + ii[y, x]
            if s == roi * roi:
                out.append((y, x))
    return out


def nps_rois(img, mask, px, py=None, roi=64, step=None, detrend=False, bin_width=0.025, corners=None,
             max_rois=4000):
    """TG-233-style NPS from square ROIs fully inside mask. img/mask: numpy (Z,H,W).
    Returns dict: f (bin centres), nps (1-D radial, HU^2 mm^2), nps2d, n_rois, f_peak, f_med, f_mean, variance."""
    py = py or px
    step = step or roi // 2
    if corners is None:
        corners = [(z, y, x) for z in range(img.shape[0]) for (y, x) in roi_corners(mask[z], roi, step)]
    if len(corners) > max_rois:
        sel = np.linspace(0, len(corners) - 1, max_rois).astype(int)
        corners = [corners[i] for i in sel]
    if not corners:
        return {"n_rois": 0, "corners": []}
    yy, xx = np.mgrid[:roi, :roi]
    A = np.stack([np.ones(roi * roi), yy.ravel(), xx.ravel()], 1)
    P = np.zeros((roi, roi))
    for z, y, x in corners:
        r = img[z, y: y + roi, x: x + roi].astype(np.float64)
        if detrend:
            coef, *_ = np.linalg.lstsq(A, r.ravel(), rcond=None)
            r = r - (A @ coef).reshape(roi, roi)
        else:
            r = r - r.mean()
        P += np.abs(np.fft.fft2(r)) ** 2
    nps2d = np.fft.fftshift(P / len(corners)) * (px * py) / (roi * roi)
    fy = np.fft.fftshift(np.fft.fftfreq(roi, d=py))
    fx = np.fft.fftshift(np.fft.fftfreq(roi, d=px))
    FX, FY = np.meshgrid(fx, fy)
    fr = np.hypot(FX, FY)
    fmax = min(abs(fx).max(), abs(fy).max())
    edges = np.arange(0.0, fmax + bin_width, bin_width)
    idx = np.digitize(fr.ravel(), edges) - 1
    flat = nps2d.ravel()
    nps1d = np.array([flat[idx == i].mean() if np.any(idx == i) else np.nan for i in range(len(edges) - 1)])
    fc = 0.5 * (edges[1:] + edges[:-1])
    inside = fr <= fmax
    w = nps2d[inside]
    order = np.argsort(fr[inside])
    cum = np.cumsum(w[order])
    f_med = float(fr[inside][order][np.searchsorted(cum, 0.5 * cum[-1])])
    ok = np.isfinite(nps1d)
    df = (fx[1] - fx[0]) * (fy[1] - fy[0])
    return {"f": fc, "nps": nps1d, "nps2d": nps2d, "n_rois": len(corners), "corners": corners,
            "f_peak": float(fc[ok][np.argmax(nps1d[ok])]), "f_med": f_med,
            "f_mean": float((fr[inside] * w).sum() / w.sum()), "variance": float(nps2d.sum() * df)}


def nps_anisotropy(nps2d, px, py=None, f_min=0.05):
    """Ratio of noise power at mostly-vertical frequencies (|fy| > |fx|) to mostly-horizontal ones (|fx| > |fy|),
    from a centred 2-D NPS (output of nps_rois). 1 = isotropic. Streaks along x (noisy lateral views, e.g. with
    weak angular tube-current modulation) put power at vertical frequencies (> 1)."""
    py = py or px
    n_y, n_x = nps2d.shape
    FX, FY = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(n_x, d=px)), np.fft.fftshift(np.fft.fftfreq(n_y, d=py)))
    fr = np.hypot(FX, FY)
    use = fr >= f_min
    v = nps2d[use & (np.abs(FY) > np.abs(FX))].sum()
    h = nps2d[use & (np.abs(FX) > np.abs(FY))].sum()
    return float(v / h) if h > 0 else float("nan")


def nps_radial(noise_slices, px, nbins=40):
    """Radial 2-D NPS of a central square of zero-mean noise images (N,H,W). Returns (f, nps). (quick check)"""
    n = noise_slices.shape[-1]
    sub = noise_slices - noise_slices.mean(axis=(-1, -2), keepdims=True)
    P = (np.abs(np.fft.fftshift(np.fft.fft2(sub), axes=(-2, -1))) ** 2).mean(0) * (px * px) / (n * n)
    f = np.fft.fftshift(np.fft.fftfreq(n, d=px))
    FX, FY = np.meshgrid(f, f)
    fr = np.hypot(FX, FY)
    edges = np.linspace(0, f.max(), nbins + 1)
    idx = np.digitize(fr.ravel(), edges) - 1
    vals = np.array([P.ravel()[idx == i].mean() if np.any(idx == i) else np.nan for i in range(nbins)])
    return 0.5 * (edges[1:] + edges[:-1]), vals


# ----------------------------------------------------------------------------------------------
class NoiseSimulator:
    def __init__(self, cfg=None, device="cuda"):
        self.cfg = merge_config(cfg)
        self.device = torch.device(device)
        fname = str(self.cfg["filter"]["name"]).lower()
        self.auto_filter = fname == "auto"
        self.scan_texture = fname == "scan"
        name, cut = ("ramp", 1.0) if (self.auto_filter or self.scan_texture) else \
            (self.cfg["filter"]["name"], self.cfg["filter"]["cutoff"])
        self.fb = self._make_fb(name, cut)
        self.hu_per_mu = 1000.0 / self.cfg["mu_water_per_mm"]
        self._fb_cache = {(str(name).lower(), float(cut)): self.fb}
        self.shape2d = None  # "scan" texture: radial gain on the 2-D FFT grid of the current volume (set per volume)

    def _make_fb(self, name, cutoff):
        g = self.cfg["geometry"]
        return FanBeam(g["n_views"], g["n_det"], g["sid_mm"], g["fov_mm"], name, cutoff, self.cfg["bowtie_strength"],
                       device=self.device, chunk_fwd=self.cfg["view_chunk_fwd"], chunk_bp=self.cfg["view_chunk_bp"])

    def tcm_weight(self, p):
        """Angular tube-current modulation w(beta), shape (B,V), mean 1 per slice; ones if tcm_strength = 0."""
        s = float(self.cfg.get("tcm_strength", 0.0))
        if s <= 0:
            return torch.ones(p.shape[:2], device=p.device, dtype=p.dtype)
        K = p.shape[-1]
        pc = p[..., K // 4: K - K // 4].amax(-1)  # (B,V) thickest central path of each view
        k = 9  # ~3 degrees: the tube current cannot follow single views
        pc = F.avg_pool1d(F.pad(pc[:, None], (k // 2, k // 2), mode="circular"), k, stride=1)[:, 0]
        w = torch.exp(s * (pc - pc.mean(-1, keepdim=True)))
        lo, hi = self.cfg.get("tcm_limits", [0.25, 4.0])
        w = torch.clamp(w / w.mean(-1, keepdim=True), float(lo), float(hi))
        return w / w.mean(-1, keepdim=True)

    def _noise_sino(self, p, i0, frac, gen, mode="incremental", fb=None, quantum_only=False):
        """p (B,V,K); i0 (B,) counts per unattenuated ray at full dose (mean over the rotation).
        Returns the noise to add to the line integrals (B,V,K).
        quantum_only=True: no electronic noise, Gaussian in the log domain (used for the I0 calibration and the
        texture fit, which describe the noise of the full-dose image)."""
        fb = fb or self.fb
        flux = i0[:, None, None] * fb.bowtie[None, None, :] * self.tcm_weight(p)[:, :, None]
        se2 = 0.0 if quantum_only else float(self.cfg["electronic_noise_var"])
        z = torch.randn(p.shape, generator=gen, device=self.device, dtype=torch.float32)
        domain = "log" if quantum_only else str(self.cfg.get("noise_domain", "log")).lower()
        floor = float(self.cfg.get("counts_floor", 1.0))
        if domain == "counts":
            if mode == "incremental":
                # transmission domain (Zeng 2015): from full-dose counts N (variance N + s_e^2) to low-dose counts
                # with mean f*N and variance f*N + s_e^2
                N = flux * torch.exp(-p)
                var_c = frac * (1.0 - frac) * N + (1.0 - frac * frac) * se2
                low = torch.clamp(frac * N + torch.sqrt(torch.clamp(var_c, min=0.0)) * z, min=floor)
                return -torch.log(low / (frac * N))
            if mode == "full":
                N = frac * flux * torch.exp(-p)
                meas = torch.clamp(N + torch.sqrt(N + se2) * z, min=floor)
                return -torch.log(meas / N)
            raise ValueError(mode)
        e = torch.exp(p)
        if mode == "incremental":
            var = (1.0 / frac - 1.0) * e / flux + se2 * (1.0 / frac ** 2 - 1.0) * e * e / (flux * flux)
        elif mode == "full":  # noise of a complete acquisition at dose fraction frac
            var = e / (frac * flux) + se2 * e * e / (frac * frac * flux * flux)
        else:
            raise ValueError(mode)
        return torch.sqrt(torch.clamp(var, min=0.0)) * z

    def noise_image_hu(self, p, i0, frac, gen, H, W, px, py, mode="incremental", fb=None, shaped=True,
                       quantum_only=False):
        fb = fb or self.fb
        img = fb.fbp(self._noise_sino(p, i0, frac, gen, mode, fb, quantum_only), H, W, px, py) * self.hu_per_mu
        if shaped and self.shape2d is not None and self.shape2d.shape == (H, W):
            img = torch.fft.ifft2(torch.fft.fft2(img) * self.shape2d[None]).real
        return img

    @torch.no_grad()
    def forward_volume(self, vol_hu, px, py, log=print):
        c = self.cfg
        Z = vol_hu.shape[0]
        bs = int(c["slice_batch"])
        sinos = np.empty((Z, self.fb.V, self.fb.K), dtype=np.float32)
        for z0 in range(0, Z, bs):
            hu = torch.from_numpy(np.ascontiguousarray(vol_hu[z0: z0 + bs], dtype=np.float32)).to(self.device)
            sinos[z0: z0 + hu.shape[0]] = self.fb.forward(
                hu_to_mu(hu, c["mu_water_per_mm"], c["air_threshold_hu"]), px, py).cpu().numpy()
            if (z0 // bs) % 20 == 0:
                log(f"    projected slices {z0 + hu.shape[0]}/{Z}")
        return sinos

    def _tissue_masks_np(self, vol_hu):
        cal = self.cfg["calibration"]
        t = torch.from_numpy(np.ascontiguousarray(vol_hu, dtype=np.float32))
        return np.concatenate([smooth_tissue_mask(t[i: i + 32], cal).numpy() for i in range(0, t.shape[0], 32)])

    def measure_scan_nps(self, vol_hu, px, py):
        """NPS estimate (shape) of the scan's own noise: detrended square ROIs in homogeneous soft tissue, on the
        slices with the most soft tissue. By default the ROIs are taken from the DIFFERENCE of two adjacent slices
        (soft tissue in both): the anatomy is nearly the same in both and cancels, the noise does not. On single
        slices what is left of the anatomy adds low-frequency power and the noise looks coarser than it is.
        Only the SHAPE is used (the difference has 2(1-rho) times the noise power, rho = slice-to-slice correlation).
        Returns dict with zsel, corners (indices into vol_hu[zsel]), roi, source and the nps_rois result (None if
        fewer than 20 ROIs)."""
        npc = self.cfg["nps"]
        masks = self._tissue_masks_np(vol_hu)
        diff = bool(npc.get("use_slice_difference", True)) and vol_hu.shape[0] >= 2
        m = (masks[1:] & masks[:-1]) if diff else masks
        n = min(int(npc["filter_selection_slices"]), m.shape[0])
        zsel = np.sort(np.argsort(-m.reshape(m.shape[0], -1).sum(1))[:n])
        roi = int(npc["roi_px_patient"])
        step = max(4, int(roi * npc["step_frac"]))
        corners = [(k, y, x) for k, z in enumerate(zsel) for (y, x) in roi_corners(m[z], roi, step)]
        out = {"zsel": zsel, "corners": corners, "roi": roi, "nps": None,
               "source": "adjacent-slice difference" if diff else "single slices"}
        if len(corners) < 20:
            return out
        src = (vol_hu[zsel + 1].astype(np.float32) - vol_hu[zsel].astype(np.float32)) if diff else vol_hu[zsel]
        out["nps"] = nps_rois(src, None, px, py, roi=roi, detrend=True, bin_width=npc["bin_width_per_mm"],
                              corners=corners)
        return out

    @torch.no_grad()
    def ref_nps(self, sinos, est, H, W, px, py, name, cut, shaped=False):
        """NPS of simulated full-dose noise reconstructed with filter (name, cut), measured on the same slices and
        ROIs as the scan estimate `est` (from measure_scan_nps). Used for the texture fit and for diagnostics.
        shaped=True also applies the current "scan" re-weighting (to check the result of fit_texture)."""
        key = (str(name).lower(), float(cut))
        if key not in self._fb_cache:
            self._fb_cache[key] = self._make_fb(name, cut)
        fb = self._fb_cache[key]
        zsel = est["zsel"]
        gen = torch.Generator(device=self.device)
        gen.manual_seed(stable_seed("filter-selection", name, cut))
        p = torch.from_numpy(sinos[zsel]).to(self.device)
        i0 = torch.full((len(zsel),), float(self.cfg["I0_ref"]), device=self.device)
        ref = torch.cat([self.noise_image_hu(p[i: i + 4], i0[i: i + 4], 1.0, gen, H, W, px, py, "full", fb, shaped,
                                             quantum_only=True)
                         for i in range(0, len(zsel), 4)]).cpu().numpy()
        return nps_rois(ref, None, px, py, roi=est["roi"], detrend=True, bin_width=self.cfg["nps"]["bin_width_per_mm"],
                        corners=est["corners"])

    @torch.no_grad()
    def fit_texture(self, vol_hu, sinos, px, py):
        """"scan" texture: make the simulated noise have the NPS SHAPE of the scan's own noise.
        The noise is reconstructed with a plain ramp filter; here we compute a radial gain
            gain(f) = sqrt( NPS_scan(f) / NPS_ramp(f) )      (both normalised to the same total power)
        on the same soft-tissue ROIs, and noise_image_hu applies it in the 2-D Fourier domain. A radial gain after
        FBP is what a reconstruction kernel does, so this replaces the unknown kernel of the scan. The noise LEVEL
        is not touched here: it is calibrated afterwards (I0 per slice) with the gain already applied."""
        npc = self.cfg["nps"]
        Z, H, W = vol_hu.shape
        self.shape2d = None
        est = self.measure_scan_nps(vol_hu, px, py)
        info = {"chosen": ["scan", 1.0], "n_rois": len(est["corners"]), "source": est["source"]}
        if est["nps"] is None:
            return dict(info, chosen=["ramp", 1.0], reason="too few soft-tissue ROIs: plain ramp, no re-weighting")
        base = self.ref_nps(sinos, est, H, W, px, py, "ramp", 1.0, shaped=False)
        f = np.asarray(est["nps"]["f"], dtype=np.float64)
        t = np.asarray(est["nps"]["nps"], dtype=np.float64)
        b = np.asarray(base["nps"], dtype=np.float64)
        ok = np.isfinite(t) & np.isfinite(b) & (t > 0) & (b > 0)
        if ok.sum() < 5:
            return dict(info, chosen=["ramp", 1.0], reason="NPS estimate unusable: plain ramp, no re-weighting")
        ratio = np.interp(f, f[ok], (t[ok] / t[ok].sum()) / (b[ok] / b[ok].sum()))
        k = int(npc.get("texture_smooth_bins", 3))
        if k > 1:
            ratio = np.convolve(np.pad(ratio, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
        i_lo = int(np.searchsorted(f, float(npc.get("texture_f_lo_per_mm", 0.1))))
        if 0 < i_lo < f.size:
            ratio[:i_lo] = ratio[i_lo]
        gain = np.sqrt(np.clip(ratio, 1.0 / 16.0, 16.0))
        fr = np.hypot(*np.meshgrid(np.fft.fftfreq(W, d=px), np.fft.fftfreq(H, d=py)))
        self.shape2d = torch.from_numpy(np.interp(fr, f, gain).astype(np.float32)).to(self.device)
        return dict(info, scan_f_mean=est["nps"]["f_mean"], scan_f_med=est["nps"]["f_med"],
                    ramp_f_mean=base["f_mean"], ramp_f_med=base["f_med"],
                    gain_freq_per_mm=[round(float(x), 4) for x in f], gain=[round(float(x), 4) for x in gain])

    @torch.no_grad()
    def select_filter(self, vol_hu, sinos, px, py):
        """Pick the reconstruction filter whose noise NPS (f_mean, f_med) best matches the noise of this scan,
        estimated in homogeneous soft-tissue ROIs and multiplied by nps.freq_correction (fitted on Mayo)."""
        c, npc = self.cfg, self.cfg["nps"]
        Z, H, W = vol_hu.shape
        est = self.measure_scan_nps(vol_hu, px, py)
        zsel, corners, roi = est["zsel"], est["corners"], est["roi"]
        if est["nps"] is None:
            return {"chosen": [self.fb.filter_name, self.fb.cutoff], "reason": f"too few ROIs ({len(corners)})"}
        orig = est["nps"]
        corr = float(npc.get("freq_correction", 1.0))
        tgt_mean, tgt_med = orig["f_mean"] * corr, orig["f_med"] * corr
        rows = []
        for name, cut in c["filter"]["candidates"]:
            r = self.ref_nps(sinos, est, H, W, px, py, name, cut)
            err = abs(r["f_mean"] / tgt_mean - 1) + abs(r["f_med"] / tgt_med - 1)
            rows.append({"filter": name, "cutoff": float(cut), "f_mean": r["f_mean"], "f_med": r["f_med"], "err": err})
        best = min(rows, key=lambda r: r["err"])
        self.fb = self._fb_cache[(best["filter"], best["cutoff"])]
        return {"chosen": [best["filter"], best["cutoff"]], "orig_f_mean": orig["f_mean"], "orig_f_med": orig["f_med"],
                "target_f_mean": tgt_mean, "target_f_med": tgt_med, "freq_correction": corr,
                "n_rois": orig["n_rois"], "candidates": rows}

    @torch.no_grad()
    def project_volume(self, vol_hu, px, py, log=print, sinos=None):
        """Forward-project (unless `sinos` is given), choose the filter if "auto", and calibrate I0 per slice.
        Returns (sinos, calib)."""
        c, cal = self.cfg, self.cfg["calibration"]
        Z, H, W = vol_hu.shape
        bs = int(c["slice_batch"])
        if sinos is None:
            sinos = self.forward_volume(vol_hu, px, py, log)
        if self.scan_texture:
            filt_info = self.fit_texture(vol_hu, sinos, px, py)
        elif self.auto_filter:
            filt_info = self.select_filter(vol_hu, sinos, px, py)
        else:
            filt_info = {"chosen": [self.fb.filter_name, self.fb.cutoff], "reason": "fixed in config"}
        s_meas = np.full(Z, np.nan)
        s_ref = np.full(Z, np.nan)
        npix = np.zeros(Z, dtype=np.int64)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(stable_seed("reference", Z, H, W))
        for z0 in range(0, Z, bs):
            hu = torch.from_numpy(np.ascontiguousarray(vol_hu[z0: z0 + bs], dtype=np.float32)).to(self.device)
            b = hu.shape[0]
            p = torch.from_numpy(sinos[z0: z0 + b]).to(self.device)
            mask = smooth_tissue_mask(hu, cal)
            npix[z0: z0 + b] = mask.flatten(1).sum(1).cpu().numpy()
            s_meas[z0: z0 + b] = robust_sigma(highpass(hu, cal["blur_sigma_px"]), mask, cal["min_pixels"])
            i0_ref = torch.full((b,), float(c["I0_ref"]), device=self.device)
            ref = self.noise_image_hu(p, i0_ref, 1.0, gen, H, W, px, py, mode="full", quantum_only=True)
            s_ref[z0: z0 + b] = robust_sigma(highpass(ref, cal["blur_sigma_px"]), mask, cal["min_pixels"])
        s_meas_corr = s_meas * float(cal.get("sigma_correction", 1.0))
        raw_i0 = c["I0_ref"] * (s_ref / s_meas_corr) ** 2
        if cal["mode"] == "global":
            ok = np.isfinite(raw_i0)
            i0 = np.full(Z, float(np.exp(np.median(np.log(raw_i0[ok])))))
        else:
            i0 = smooth_log_i0(raw_i0, int(cal["smooth_slices"]))
        i0 = np.clip(i0, 1e2, 1e9)
        return sinos, {"sigma_measured_hu": s_meas, "sigma_ref_hu": s_ref, "I0_raw": raw_i0, "I0": i0,
                       "mask_pixels": npix, "filter": filt_info, "version": SIMULATOR_VERSION}

    def _z_correlate(self, noise):
        zs = float(self.cfg["z_noise_sigma_slices"])
        if zs <= 0:
            return noise
        k = _gauss_kernel(zs, "cpu").numpy()
        r = (k.size - 1) // 2
        Z = noise.shape[0]
        pad = np.pad(noise, ((r, r), (0, 0), (0, 0)), mode="reflect")
        return (sum(k[i] * pad[i: i + Z] for i in range(k.size)) / math.sqrt(float((k ** 2).sum()))).astype(np.float32)

    def _finish(self, vol_hu, noise):
        out = vol_hu.astype(np.float32) + noise
        outside = vol_hu < self.cfg["air_threshold_hu"]
        floor = self.cfg.get("output_floor_hu", None)
        if floor is not None and not outside.all():
            # a scanner cannot store values below its floor; never clip above the lowest value of the original
            lowest = float(np.min(vol_hu, where=~outside, initial=np.inf))
            np.maximum(out, min(float(floor), lowest), out=out)
        out[outside] = vol_hu[outside]
        return out

    @torch.no_grad()
    def add_noise(self, vol_hu, sinos, i0, frac, px, py, seed, mode="incremental"):
        """Main method: vol_hu + virtual-sinogram noise for dose fraction frac (np float32, Z,H,W)."""
        if frac >= 1.0 and mode == "incremental":
            return vol_hu.astype(np.float32).copy()  # nothing is missing at full dose
        Z, H, W = vol_hu.shape
        bs = int(self.cfg["slice_batch"])
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))
        noise = np.empty((Z, H, W), dtype=np.float32)
        for z0 in range(0, Z, bs):
            p = torch.from_numpy(sinos[z0: z0 + bs]).to(self.device)
            ii = torch.from_numpy(np.asarray(i0[z0: z0 + bs], dtype=np.float32)).to(self.device)
            noise[z0: z0 + p.shape[0]] = self.noise_image_hu(p, ii, frac, gen, H, W, px, py, mode).cpu().numpy()
        return self._finish(vol_hu, self._z_correlate(noise))

    @torch.no_grad()
    def add_noise_image_domain(self, vol_hu, frac, px, py, seed, texture="nps"):
        """Comparator, independent of the virtual sinogram.
        texture="nps": white noise filtered with sqrt(NPS) measured in this scan's soft tissue (Divel & Pelc style);
        texture="white": white Gaussian noise (negative control).
        Per slice the noise is scaled so that the SAME robust estimator used on the scan gives
        sigma_orig * sqrt(1/f - 1) (estimator bias cancels, as in the main method)."""
        if frac >= 1.0:
            return vol_hu.astype(np.float32).copy()
        c, cal, npc = self.cfg, self.cfg["calibration"], self.cfg["nps"]
        Z, H, W = vol_hu.shape
        dev = self.device
        hu_t = torch.from_numpy(np.ascontiguousarray(vol_hu, dtype=np.float32))
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        shaping = None
        if texture == "nps":
            r = self.measure_scan_nps(vol_hu, px, py)["nps"]  # same anatomy-free estimate as the main method
            if r is not None:
                fy = np.fft.fftfreq(H, d=py)
                fx = np.fft.fftfreq(W, d=px)
                fr = np.hypot(*np.meshgrid(fx, fy))
                ok = np.isfinite(r["nps"])
                prof = np.interp(fr, r["f"][ok], np.clip(r["nps"][ok], 0, None), right=0.0)
                shaping = torch.from_numpy(np.sqrt(prof).astype(np.float32)).to(dev)
            else:
                texture = "white(fallback: too few ROIs)"
        noise = np.empty((Z, H, W), dtype=np.float32)
        bs = int(c["slice_batch"])
        for z0 in range(0, Z, bs):
            hu = hu_t[z0: z0 + bs].to(dev)
            b = hu.shape[0]
            mask = smooth_tissue_mask(hu, cal)
            s_meas = robust_sigma(highpass(hu, cal["blur_sigma_px"]), mask, cal["min_pixels"])
            w = torch.randn((b, H, W), generator=gen, device=dev)
            if shaping is not None:
                w = torch.fft.ifft2(torch.fft.fft2(w) * shaping[None]).real
            e_unit = robust_sigma(highpass(w, cal["blur_sigma_px"]), mask, cal["min_pixels"])
            target = s_meas * float(cal.get("sigma_correction", 1.0)) * math.sqrt(1.0 / frac - 1.0)
            scale = np.where(np.isfinite(target / e_unit), target / e_unit, np.nan)
            noise[z0: z0 + b] = (w * torch.from_numpy(scale.astype(np.float32)).to(dev)[:, None, None]).cpu().numpy()
        # slices without enough soft tissue: use the median scale of the volume
        bad = ~np.isfinite(noise.reshape(Z, -1)[:, 0])
        if bad.any():
            okz = np.where(~bad)[0]
            if okz.size == 0:
                raise RuntimeError("no slice had enough soft tissue")
            ref_std = np.median([noise[z].std() for z in okz])
            g2 = torch.Generator(device=dev)
            g2.manual_seed(int(seed) + 1)
            for z in np.where(bad)[0]:
                w = torch.randn((1, H, W), generator=g2, device=dev)
                if shaping is not None:
                    w = torch.fft.ifft2(torch.fft.fft2(w) * shaping[None]).real
                noise[z] = (w[0] / w.std() * ref_std).cpu().numpy()
        return self._finish(vol_hu, self._z_correlate(noise))
