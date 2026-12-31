# SPDX-License-Identifier: AGPL-3.0-only
"""Pure Algorithmic / Classical Computer Vision Backend for Photo-to-Model.

Runs 100% offline with zero external AI calls using only Python stdlib + PIL + NumPy.
Optional MediaPipe / OpenCV landmark hooks are used automatically if installed, with
deterministic pure-NumPy fallbacks when absent.

Capabilities:
  - Specular-rejecting, chroma-safe gray-world / neutral-patch color constancy
  - Multi-phototype (Fitzpatrick I-VI) YCbCr + CIELAB skin ROI detection
  - Del Bino & Bernerd (2013) ITA deg, Fitzpatrick I-VI, epidermal eumelanin & pheomelanin
  - Bilateral pupil localization, annular iris stromal sampling & IrisColorPreset mapping
  - Scalp hair root/tip sampling, root-to-tip L* gradient, hair melanin & graying fraction
  - High-pass CIELAB freckle contrast & density index on malar/nasal skin
  - Craniofacial aspect ratios (facial index, IPD ratio, jaw taper, nose & lip ratios)
  - Full-body silhouette anthropometry (shoulder/waist/hip, WHR, leg-to-height, body fat)
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from ..schema import (
    BackendObservation,
    CategoryEstimate,
    PIPELINE_VERSION,
    ScalarEstimate,
    clamp,
    ita_deg_to_eumelanin,
    ita_deg_to_fitzpatrick,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_image_rgb_and_alpha(path: Path, max_dim: int = 1024) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Loads an image as float64 RGB in [0, 255] plus optional float64 alpha in [0, 1]."""
    img = Image.open(path)
    has_alpha = img.mode in ("RGBA", "LA") or ("transparency" in img.info)
    if max(img.size) > max_dim:
        scale = max_dim / float(max(img.size))
        new_size = (max(32, int(round(img.size[0] * scale))), max(32, int(round(img.size[1] * scale))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    if has_alpha:
        rgba = np.asarray(img.convert("RGBA"), dtype=np.float64)
        alpha = rgba[..., 3] / 255.0
        bg = np.array([235.0, 235.0, 235.0], dtype=np.float64)
        rgb = rgba[..., :3] * alpha[..., None] + bg * (1.0 - alpha[..., None])
        return rgb, alpha
    return np.asarray(img.convert("RGB"), dtype=np.float64), None


def srgb_to_lab(rgb_255: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB [0..255] -> CIELAB D65 (matches tools/dense_face_benchmark.py)."""
    arr = np.clip(np.asarray(rgb_255, dtype=np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    x = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
    y = (lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750) / 1.00000
    z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kap * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1)


def rgb_to_ycbcr(rgb_255: np.ndarray) -> np.ndarray:
    """BT.601 RGB [0..255] -> YCbCr [0..255]."""
    r, g, b = rgb_255[..., 0], rgb_255[..., 1], rgb_255[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.500000 * b
    cr = 128.0 + 0.500000 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1)


def rgb_to_hsv(rgb_255: np.ndarray) -> np.ndarray:
    """Vectorized RGB [0..255] -> HSV with H in [0..360), S in [0..1], V in [0..1]."""
    arr = np.clip(np.asarray(rgb_255, dtype=np.float64) / 255.0, 0.0, 1.0)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-8
    rm = nz & (cmax == r)
    gm = nz & (cmax == g) & (~rm)
    bm = nz & (~rm) & (~gm)
    h[rm] = (60.0 * ((g[rm] - b[rm]) / delta[rm])) % 360.0
    h[gm] = 60.0 * ((b[gm] - r[gm]) / delta[gm] + 2.0)
    h[bm] = 60.0 * ((r[bm] - g[bm]) / delta[bm] + 4.0)
    s = np.where(cmax > 1e-8, delta / np.maximum(cmax, 1e-8), 0.0)
    return np.stack([h, s, cmax], axis=-1)


def separable_box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast pure-NumPy 2D separable box blur via padded cumulative sums."""
    r = max(1, int(radius))
    if img.ndim == 2:
        arr = img
    else:
        arr = img
    # Horizontal pass
    pad_h = np.pad(arr, ((0, 0), (r, r)) + ((0, 0),) * (arr.ndim - 2), mode="edge")
    cs_h = np.cumsum(pad_h, axis=1)
    cs_h = np.concatenate([np.zeros_like(cs_h[:, :1]), cs_h], axis=1)
    h_blur = (cs_h[:, 2 * r + 1 :] - cs_h[:, : -(2 * r + 1)]) / float(2 * r + 1)
    # Vertical pass
    pad_v = np.pad(h_blur, ((r, r), (0, 0)) + ((0, 0),) * (arr.ndim - 2), mode="edge")
    cs_v = np.cumsum(pad_v, axis=0)
    cs_v = np.concatenate([np.zeros_like(cs_v[:1, :]), cs_v], axis=0)
    return (cs_v[2 * r + 1 :, :] - cs_v[: -(2 * r + 1), :]) / float(2 * r + 1)


def apply_robust_color_constancy(
    rgb_255: np.ndarray,
    alpha: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Specular-rejecting hybrid neutral-surface + damped gray-world white balance.

    Prevents strong skin-dominant portraits from losing natural warm skin chroma while
    still correcting studio tungsten / cool-daylight illuminant casts.
    """
    hsv = rgb_to_hsv(rgb_255)
    luma = 0.299 * rgb_255[..., 0] + 0.587 * rgb_255[..., 1] + 0.114 * rgb_255[..., 2]
    cmax = np.max(rgb_255, axis=-1)

    valid = (cmax < 248.0) & (luma > 20.0) & (~((hsv[..., 1] < 0.06) & (hsv[..., 2] > 0.90)))
    if alpha is not None:
        valid = valid & (alpha > 0.5)

    # Prefer low-saturation neutral pixels (background, sclera, neutral garments) to avoid
    # bleaching warm skin tones when the face fills most of the frame.
    neutral = valid & (hsv[..., 1] < 0.24) & (luma > 45.0)
    h, w, _ = rgb_255.shape
    border = np.zeros((h, w), dtype=bool)
    bw = max(4, int(0.08 * min(h, w)))
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    neutral_border = neutral & border

    if np.sum(neutral_border) >= 120:
        sample = rgb_255[neutral_border]
        mode = "neutral_border_gray_world"
        damping = 0.85
    elif np.sum(neutral) >= 200:
        sample = rgb_255[neutral]
        mode = "neutral_region_gray_world"
        damping = 0.78
    elif np.sum(valid) >= 100:
        sample = rgb_255[valid]
        mode = "damped_global_gray_world"
        damping = 0.45
    else:
        return rgb_255.copy(), {"mode": "identity", "gains": [1.0, 1.0, 1.0]}

    # Trim extreme 10% tails per channel to reject colored catchlights / deep crevices
    lo = np.percentile(sample, 10, axis=0)
    hi = np.percentile(sample, 90, axis=0)
    inlier = np.all((sample >= lo) & (sample <= hi), axis=1)
    core = sample[inlier] if np.sum(inlier) >= 30 else sample
    ch_mean = np.maximum(np.mean(core, axis=0), 1.0)
    gray_ref = float(np.mean(ch_mean))
    raw_gains = gray_ref / ch_mean
    gains = np.clip(1.0 + damping * (raw_gains - 1.0), 0.78, 1.28)

    corrected = np.clip(rgb_255 * gains[None, None, :], 0.0, 255.0)
    return corrected, {
        "mode": mode,
        "gains": [round(float(g), 4) for g in gains],
        "sample_px": int(len(core)),
    }


def _estimate_border_background_mask(rgb_255: np.ndarray, alpha: Optional[np.ndarray]) -> np.ndarray:
    """Returns boolean mask of likely background pixels."""
    if alpha is not None and float(np.mean(alpha < 0.5)) > 0.05:
        return alpha < 0.5
    h, w, _ = rgb_255.shape
    bw = max(3, int(0.04 * min(h, w)))
    border_px = np.concatenate(
        [
            rgb_255[:bw, :, :].reshape(-1, 3),
            rgb_255[-bw:, :, :].reshape(-1, 3),
            rgb_255[:, :bw, :].reshape(-1, 3),
            rgb_255[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_px, axis=0)
    bg_mad = np.maximum(8.0, 1.4826 * np.median(np.abs(border_px - bg_med), axis=0))
    dist = np.sqrt(np.mean(((rgb_255 - bg_med) / bg_mad) ** 2, axis=-1))
    return dist < 2.2


def detect_skin_roi(
    rgb_wb: np.ndarray,
    bg_mask: np.ndarray,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray]:
    """Multi-phototype (Fitzpatrick I-VI) YCbCr + CIELAB skin ROI segmentation."""
    h, w, _ = rgb_wb.shape
    ycbcr = rgb_to_ycbcr(rgb_wb)
    lab = srgb_to_lab(rgb_wb)
    l_s, a_s, b_s = lab[..., 0], lab[..., 1], lab[..., 2]
    y_c, cb, cr = ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]

    # Classic YCbCr skin locus + extended low-L* locus for Fitzpatrick V-VI dark skin.
    # Require positive dermal hemoglobin redness (a* >= 5.0 and a*/b* >= 0.26) so golden/ash
    # blonde hair (high b*, low a*) is cleanly rejected from the skin mask across all phototypes.
    ycbcr_light_med = (cb >= 76.0) & (cb <= 134.0) & (cr >= 131.0) & (cr <= 178.0) & (y_c >= 45.0)
    ycbcr_dark = (cb >= 82.0) & (cb <= 136.0) & (cr >= 126.0) & (cr <= 168.0) & (y_c >= 16.0) & (y_c < 75.0)
    lab_skin = (
        (l_s >= 12.0) & (l_s <= 93.5)
        & (a_s >= 5.0) & (a_s <= 34.0)
        & (b_s >= 3.0) & (b_s <= 42.0)
        & (a_s >= 0.26 * np.maximum(b_s, 1.0))
        & (b_s >= a_s * 0.35 - 3.0)
    )
    raw_skin = (ycbcr_light_med | ycbcr_dark) & lab_skin & (~bg_mask)

    # Fallback if background heuristic was too aggressive on tight close-up face crops
    if float(np.mean(raw_skin)) < 0.025:
        raw_skin = (ycbcr_light_med | ycbcr_dark) & lab_skin

    if int(np.sum(raw_skin)) < 40:
        # Degenerate fallback: central oval box
        y0, y1 = int(0.18 * h), int(0.82 * h)
        x0, x1 = int(0.22 * w), int(0.78 * w)
        fallback = np.zeros((h, w), dtype=bool)
        fallback[y0:y1, x0:x1] = True
        return fallback, (x0, y0, x1, y1), lab

    # Isolate dominant central face cluster via smoothed density projection
    yy, xx = np.mgrid[0:h, 0:w]
    center_w = np.exp(-(((xx - 0.5 * w) / (0.42 * w)) ** 2 + ((yy - 0.48 * h) / (0.42 * h)) ** 2))
    weighted = raw_skin.astype(np.float64) * center_w
    row_prof = weighted.sum(axis=1)
    col_prof = weighted.sum(axis=0)
    r_thr = 0.14 * float(np.max(row_prof))
    c_thr = 0.14 * float(np.max(col_prof))
    ys = np.where(row_prof >= r_thr)[0]
    xs = np.where(col_prof >= c_thr)[0]
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1

    # Restrict skin mask to the detected face bounding box (excluding distant torso/hands)
    face_skin = np.zeros_like(raw_skin)
    face_skin[y0:y1, x0:x1] = raw_skin[y0:y1, x0:x1]
    return face_skin, (x0, y0, x1, y1), lab


def _try_detect_eyes_optional_libs(rgb_uint8: np.ndarray) -> Tuple[Optional[Tuple[Tuple[float, float], Tuple[float, float]]], str]:
    """Optional hooks for MediaPipe FaceMesh or OpenCV Haar cascades if installed."""
    try:
        import mediapipe as mp  # type: ignore

        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True
        ) as fm:
            res = fm.process(rgb_uint8)
            if res.multi_face_landmarks:
                lms = res.multi_face_landmarks[0].landmark
                h, w, _ = rgb_uint8.shape
                # MediaPipe iris centers: 468 (right in image / subject left), 473 (left in image)
                if len(lms) > 473:
                    p1 = (lms[468].x * w, lms[468].y * h)
                    p2 = (lms[473].x * w, lms[473].y * h)
                    eyes = (p1, p2) if p1[0] < p2[0] else (p2, p1)
                    return eyes, "mediapipe_facemesh"
    except Exception:
        pass

    try:
        import cv2  # type: ignore

        cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
        eye_cas = cv2.CascadeClassifier(cascade_path)
        gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
        det = eye_cas.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(14, 14))
        if len(det) >= 2:
            # Pick two highest-area detections in upper half with horizontal alignment
            pts = sorted([(x + 0.5 * bw, y + 0.5 * bh, bw * bh) for (x, y, bw, bh) in det], key=lambda t: -t[2])[:4]
            best_pair = None
            best_score = -1e9
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    p1, p2 = (pts[i], pts[j]) if pts[i][0] < pts[j][0] else (pts[j], pts[i])
                    dx = p2[0] - p1[0]
                    dy = abs(p2[1] - p1[1])
                    if dx > 0.12 * rgb_uint8.shape[1] and dy < 0.25 * dx:
                        sc = (p1[2] + p2[2]) - 4.0 * dy
                        if sc > best_score:
                            best_score = sc
                            best_pair = ((p1[0], p1[1]), (p2[0], p2[1]))
            if best_pair is not None:
                return best_pair, "opencv_haar"
    except Exception:
        pass

    return None, "numpy_fallback"


def detect_eyes_pure_numpy(
    rgb_wb: np.ndarray,
    face_box: Tuple[int, int, int, int],
) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float]], float]:
    """Pure-NumPy bilateral pupil/iris center detector inside the face eye band.

    Returns `(((lx, ly), (rx, ry)), confidence)` where `lx < rx` in image coordinates.
    """
    x0, y0, x1, y1 = face_box
    fw = max(16, x1 - x0)
    fh = max(16, y1 - y0)
    xc = 0.5 * (x0 + x1)

    luma = 0.299 * rgb_wb[..., 0] + 0.587 * rgb_wb[..., 1] + 0.114 * rgb_wb[..., 2]
    ey0 = max(0, int(round(y0 + 0.24 * fh)))
    ey1 = min(rgb_wb.shape[0], int(round(y0 + 0.54 * fh)))
    lx0 = max(0, int(round(xc - 0.38 * fw)))
    lx1 = max(lx0 + 4, int(round(xc - 0.08 * fw)))
    rx0 = min(rgb_wb.shape[1] - 4, int(round(xc + 0.08 * fw)))
    rx1 = min(rgb_wb.shape[1], int(round(xc + 0.38 * fw)))

    if ey1 <= ey0 + 4 or lx1 <= lx0 + 2 or rx1 <= rx0 + 2:
        ey = y0 + 0.39 * fh
        return ((xc - 0.21 * fw, ey), (xc + 0.21 * fw, ey)), 0.30

    # Score pixels that are locally darker than surrounding skin/sclera (compact iris/pupil disc)
    r_small = max(1, int(round(0.018 * fw)))
    r_wide = max(3, int(round(0.065 * fw)))
    band_y0 = max(0, ey0 - r_wide)
    band_y1 = min(rgb_wb.shape[0], ey1 + r_wide)
    band_x0 = max(0, lx0 - r_wide)
    band_x1 = min(rgb_wb.shape[1], rx1 + r_wide)
    patch = luma[band_y0:band_y1, band_x0:band_x1]
    small_b = separable_box_blur(patch, r_small)
    wide_b = separable_box_blur(patch, r_wide)
    # Dark center relative to surrounding bright sclera/skin + preference for low absolute luma
    darkness_score = (wide_b - small_b) + 0.35 * (np.percentile(patch, 75) - small_b)

    ly_s = ey0 - band_y0
    ly_e = ey1 - band_y0
    l_crop = darkness_score[ly_s:ly_e, (lx0 - band_x0) : (lx1 - band_x0)]
    r_crop = darkness_score[ly_s:ly_e, (rx0 - band_x0) : (rx1 - band_x0)]

    if l_crop.size == 0 or r_crop.size == 0:
        ey = y0 + 0.39 * fh
        return ((xc - 0.21 * fw, ey), (xc + 0.21 * fw, ey)), 0.30

    # Enforce horizontal level agreement via mirrored-row correlation + peak prominence
    w_min = min(l_crop.shape[1], r_crop.shape[1])
    l_sym = l_crop[:, -w_min:]
    r_sym = r_crop[:, :w_min][:, ::-1]
    joint = l_sym + r_sym
    flat_idx = int(np.argmax(joint))
    best_ry, best_rx = divmod(flat_idx, w_min)

    # Refine each eye independently within a small window around the symmetric optimum
    win = max(3, int(round(0.05 * fw)))
    def _refine_peak(crop: np.ndarray, cy: int, cx: int) -> Tuple[float, float, float]:
        r0, r1 = max(0, cy - win), min(crop.shape[0], cy + win + 1)
        c0, c1 = max(0, cx - win), min(crop.shape[1], cx + win + 1)
        sub = crop[r0:r1, c0:c1]
        if sub.size == 0:
            return float(cx), float(cy), 0.0
        idx = int(np.argmax(sub))
        py, px = divmod(idx, sub.shape[1])
        peak = float(sub[py, px])
        # Sub-pixel centroid over top 15% values in window
        thr = float(np.percentile(sub, 85))
        wt = np.maximum(0.0, sub - thr)
        sw = float(np.sum(wt))
        if sw > 1e-6:
            gy, gx = np.mgrid[0 : sub.shape[0], 0 : sub.shape[1]]
            cy_f = r0 + float(np.sum(gy * wt) / sw)
            cx_f = c0 + float(np.sum(gx * wt) / sw)
            return cx_f, cy_f, peak
        return float(c0 + px), float(r0 + py), peak

    lx_rel, ly_rel, l_pk = _refine_peak(l_crop, best_ry, (l_crop.shape[1] - w_min) + best_rx)
    rx_rel, ry_rel, r_pk = _refine_peak(r_crop, best_ry, (w_min - 1) - best_rx)

    lx_abs = float(lx0 + lx_rel)
    ly_abs = float(ey0 + ly_rel)
    rx_abs = float(rx0 + rx_rel)
    ry_abs = float(ey0 + ry_rel)

    ipd = math.hypot(rx_abs - lx_abs, ry_abs - ly_abs)
    ratio = ipd / float(fw)
    prom = 0.5 * (l_pk + r_pk)
    conf = clamp(0.45 + 0.35 * clamp(prom / 45.0, 0.0, 1.0), 0.35, 0.84)
    if not (0.24 <= ratio <= 0.68):
        ey = y0 + 0.39 * fh
        return ((xc - 0.21 * fw, ey), (xc + 0.21 * fw, ey)), 0.35
    return ((lx_abs, ly_abs), (rx_abs, ry_abs)), conf


def sample_iris_ring(
    rgb_wb: np.ndarray,
    eyes: Tuple[Tuple[float, float], Tuple[float, float]],
) -> Dict[str, Any]:
    """Samples bilateral annular iris stroma and maps to `IrisColorPreset` + melanin."""
    h, w, _ = rgb_wb.shape
    ipd = max(12.0, math.hypot(eyes[1][0] - eyes[0][0], eyes[1][1] - eyes[0][1]))
    r_inner = max(1.8, 0.036 * ipd)
    r_outer = max(r_inner + 2.5, 0.088 * ipd)

    samples = []
    for ex, ey in eyes:
        ix0 = max(0, int(math.floor(ex - r_outer - 1)))
        ix1 = min(w, int(math.ceil(ex + r_outer + 2)))
        iy0 = max(0, int(math.floor(ey - r_outer - 1)))
        iy1 = min(h, int(math.ceil(ey + r_outer + 2)))
        if ix1 <= ix0 + 2 or iy1 <= iy0 + 2:
            continue
        yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
        rr = np.hypot(xx - ex, yy - ey)
        ann = (rr >= r_inner) & (rr <= r_outer)
        if not np.any(ann):
            continue
        px = rgb_wb[iy0:iy1, ix0:ix1][ann]
        hsv = rgb_to_hsv(px)
        # Reject bright corneal specular catchlights, white sclera, and black pupil edges
        clean = (hsv[:, 2] >= 0.11) & (hsv[:, 2] <= 0.88) & (~((hsv[:, 1] < 0.09) & (hsv[:, 2] > 0.65)))
        if int(np.sum(clean)) >= 6:
            samples.append(px[clean])
        else:
            samples.append(px)

    if not samples:
        return {
            "iris_color": "Hazel",
            "iris_stromal_melanin_01": 0.40,
            "iris_rgb_srgb": [0.38, 0.34, 0.22],
            "confidence": 0.20,
            "sample_px": 0,
        }

    all_px = np.vstack(samples)
    med_rgb = np.median(all_px, axis=0)
    rgb_01 = np.clip(med_rgb / 255.0, 0.0, 1.0)
    hsv_med = rgb_to_hsv(med_rgb[None, :])[0]
    hue, sat, val = float(hsv_med[0]), float(hsv_med[1]), float(hsv_med[2])

    # Classify into Body Simulator `IrisColorPreset`
    if 175.0 <= hue <= 260.0 and val >= 0.22:
        if sat >= 0.24:
            preset = "Blue"
            mel = clamp(0.05 + 0.07 * (1.0 - sat), 0.03, 0.14)
        else:
            preset = "GreyBlue"
            mel = clamp(0.09 + 0.06 * (1.0 - sat), 0.06, 0.16)
    elif 78.0 <= hue < 175.0 and val >= 0.20:
        preset = "Green"
        mel = clamp(0.18 + 0.10 * (1.0 - sat), 0.14, 0.30)
    elif 34.0 <= hue < 78.0 and val >= 0.30:
        if sat >= 0.35 and val >= 0.44:
            preset = "Amber"
            mel = clamp(0.38 + 0.12 * (1.0 - val), 0.30, 0.50)
        else:
            preset = "Hazel"
            mel = clamp(0.34 + 0.14 * (1.0 - val), 0.28, 0.48)
    else:
        # Brown / dark neutral / very low brightness iris
        if val < 0.28:
            preset = "DarkBrown"
            mel = clamp(0.76 + 0.20 * (1.0 - val / 0.28), 0.68, 0.96)
        elif val < 0.46:
            preset = "LightBrown"
            mel = clamp(0.50 + 0.18 * (0.46 - val) / 0.18, 0.46, 0.68)
        elif sat < 0.18 and rgb_01[2] >= rgb_01[0] * 0.95:
            preset = "GreyBlue"
            mel = 0.12
        else:
            preset = "Hazel"
            mel = 0.40

    conf = clamp(0.45 + 0.40 * clamp(len(all_px) / 90.0, 0.0, 1.0), 0.35, 0.88)
    return {
        "iris_color": preset,
        "iris_stromal_melanin_01": float(mel),
        "iris_rgb_srgb": [round(float(c), 4) for c in rgb_01],
        "confidence": float(conf),
        "sample_px": int(len(all_px)),
        "iris_hsv": [round(hue, 1), round(sat, 3), round(val, 3)],
    }


def sample_scalp_hair(
    rgb_wb: np.ndarray,
    lab_wb: np.ndarray,
    face_skin: np.ndarray,
    bg_mask: np.ndarray,
    face_box: Tuple[int, int, int, int],
) -> Dict[str, Any]:
    """Samples scalp hair root and tip regions to estimate hair color, melanin, and gradient."""
    h, w, _ = rgb_wb.shape
    x0, y0, x1, y1 = face_box
    fw = max(16, x1 - x0)
    fh = max(16, y1 - y0)
    xc = 0.5 * (x0 + x1)

    hair_cand = (~face_skin) & (~bg_mask)

    # Root band: directly above upper forehead skin boundary
    ry0 = max(0, int(round(y0 - 0.32 * fh)))
    ry1 = min(h, int(round(y0 + 0.10 * fh)))
    rx0 = max(0, int(round(xc - 0.48 * fw)))
    rx1 = min(w, int(round(xc + 0.48 * fw)))
    root_mask = np.zeros((h, w), dtype=bool)
    root_mask[ry0:ry1, rx0:rx1] = hair_cand[ry0:ry1, rx0:rx1]

    # Tip / lower shaft band: flanking cheeks and neck laterally
    ty0 = max(0, int(round(y0 + 0.30 * fh)))
    ty1 = min(h, int(round(y1 + 0.25 * fh)))
    tip_mask = np.zeros((h, w), dtype=bool)
    lx_out = max(0, int(round(xc - 0.88 * fw)))
    lx_in = max(lx_out, int(round(xc - 0.44 * fw)))
    rx_in = min(w, int(round(xc + 0.44 * fw)))
    rx_out = min(w, int(round(xc + 0.88 * fw)))
    tip_mask[ty0:ty1, lx_out:lx_in] = hair_cand[ty0:ty1, lx_out:lx_in]
    tip_mask[ty0:ty1, rx_in:rx_out] = hair_cand[ty0:ty1, rx_in:rx_out]

    n_root = int(np.sum(root_mask))
    n_tip = int(np.sum(tip_mask))
    if n_root < 25 and n_tip < 25:
        return {
            "hair_root_rgb_srgb": [0.35, 0.27, 0.18],
            "hair_tip_rgb_srgb": [0.38, 0.30, 0.20],
            "hair_root_to_tip_lightness_delta": 0.0,
            "hair_eumelanin_01": 0.45,
            "hair_pheomelanin_01": 0.14,
            "hair_graying_01": 0.0,
            "confidence": 0.22,
            "root_px": n_root,
            "tip_px": n_tip,
        }

    root_rgb = np.median(rgb_wb[root_mask], axis=0) if n_root >= 25 else np.median(rgb_wb[tip_mask], axis=0)
    root_lab = np.median(lab_wb[root_mask], axis=0) if n_root >= 25 else np.median(lab_wb[tip_mask], axis=0)
    tip_rgb = np.median(rgb_wb[tip_mask], axis=0) if n_tip >= 25 else root_rgb
    tip_lab = np.median(lab_wb[tip_mask], axis=0) if n_tip >= 25 else root_lab

    all_hair_lab = lab_wb[root_mask | tip_mask]
    mean_lab = 0.5 * (root_lab + tip_lab)
    l_star, a_star, b_star = float(mean_lab[0]), float(mean_lab[1]), float(mean_lab[2])
    l_delta = clamp(float(tip_lab[0] - root_lab[0]), -35.0, 35.0)

    # Graying fraction: silver/white strands have high L* (>62) and very low chroma (<8)
    chroma = np.hypot(all_hair_lab[:, 1], all_hair_lab[:, 2])
    gray_frac = float(np.mean((all_hair_lab[:, 0] > 60.0) & (chroma < 8.5)))
    hair_graying = clamp((gray_frac - 0.08) / 0.72, 0.0, 1.0)

    # Estimate hair eumelanin (inversely related to non-gray lightness) and pheomelanin (red-orange a*/b*)
    non_gray_lab = all_hair_lab[~((all_hair_lab[:, 0] > 62.0) & (chroma < 8.0))]
    if len(non_gray_lab) >= 20:
        eff_l = float(np.median(non_gray_lab[:, 0]))
        eff_a = float(np.median(non_gray_lab[:, 1]))
        eff_b = float(np.median(non_gray_lab[:, 2]))
    else:
        eff_l, eff_a, eff_b = l_star, a_star, b_star

    hair_eum = clamp(0.95 - 0.0115 * eff_l, 0.05, 0.96)
    # Red/copper pheomelanin rises with high positive a* and warm positive b*
    warm_red = max(0.0, eff_a - 3.0) * 0.032 + max(0.0, eff_b - 10.0) * 0.008
    hair_phe = clamp(0.04 + warm_red, 0.02, 0.92)

    conf = clamp(0.45 + 0.40 * clamp((n_root + n_tip) / 1500.0, 0.0, 1.0), 0.35, 0.86)
    return {
        "hair_root_rgb_srgb": [round(float(c), 4) for c in np.clip(root_rgb / 255.0, 0.0, 1.0)],
        "hair_tip_rgb_srgb": [round(float(c), 4) for c in np.clip(tip_rgb / 255.0, 0.0, 1.0)],
        "hair_root_to_tip_lightness_delta": round(l_delta, 2),
        "hair_eumelanin_01": round(hair_eum, 4),
        "hair_pheomelanin_01": round(hair_phe, 4),
        "hair_graying_01": round(hair_graying, 4),
        "confidence": float(conf),
        "root_px": n_root,
        "tip_px": n_tip,
    }


def compute_freckle_contrast_index(
    lab_wb: np.ndarray,
    face_skin: np.ndarray,
    eyes: Tuple[Tuple[float, float], Tuple[float, float]],
) -> Tuple[float, float]:
    """Computes high-pass CIELAB freckle contrast index on malar cheeks + nose bridge."""
    h, w, _ = lab_wb.shape
    mx = 0.5 * (eyes[0][0] + eyes[1][0])
    my = 0.5 * (eyes[0][1] + eyes[1][1])
    ipd = max(12.0, math.hypot(eyes[1][0] - eyes[0][0], eyes[1][1] - eyes[0][1]))

    # Malar cheek + nasal bridge ROI: y in [my + 0.14*ipd, my + 0.72*ipd], |x - mx| <= 0.78*ipd
    y0 = max(0, int(round(my + 0.14 * ipd)))
    y1 = min(h, int(round(my + 0.72 * ipd)))
    x0 = max(0, int(round(mx - 0.78 * ipd)))
    x1 = min(w, int(round(mx + 0.78 * ipd)))
    if y1 <= y0 + 8 or x1 <= x0 + 8:
        return 0.10, 0.20

    roi_skin = face_skin[y0:y1, x0:x1]
    n_skin = int(np.sum(roi_skin))
    if n_skin < 80:
        return 0.10, 0.22

    sub_lab = lab_wb[y0:y1, x0:x1]
    blur_r = max(3, int(round(0.055 * ipd)))
    base_l = separable_box_blur(sub_lab[..., 0], blur_r)
    base_a = separable_box_blur(sub_lab[..., 1], blur_r)
    base_b = separable_box_blur(sub_lab[..., 2], blur_r)

    dl = sub_lab[..., 0] - base_l
    da = sub_lab[..., 1] - base_a
    db = sub_lab[..., 2] - base_b

    # Ephelides are localized darker, slightly warmer (higher b* or a*) punctate spots
    spots = roi_skin & (dl < -2.6) & (dl > -22.0) & ((db > 0.5) | (da > 0.4))
    spot_frac = float(np.sum(spots)) / float(n_skin)
    mean_depth = float(-np.mean(dl[spots])) if np.any(spots) else 0.0

    # Combine spatial density and spot contrast into normalized [0, 1] freckle_expression_01
    index = clamp(spot_frac * 5.2 + max(0.0, mean_depth - 2.6) * spot_frac * 0.95, 0.0, 1.0)
    conf = clamp(0.40 + 0.40 * clamp(n_skin / 2500.0, 0.0, 1.0), 0.30, 0.80)
    return float(index), float(conf)


def extract_craniofacial_ratios(
    lab_wb: np.ndarray,
    face_skin: np.ndarray,
    face_box: Tuple[int, int, int, int],
    eyes: Tuple[Tuple[float, float], Tuple[float, float]],
) -> Dict[str, Any]:
    """Extracts 2D craniofacial aspect ratios and projects them onto `FacialIdentitySpec`."""
    h, w, _ = lab_wb.shape
    x0, y0, x1, y1 = face_box
    mx = 0.5 * (eyes[0][0] + eyes[1][0])
    my = 0.5 * (eyes[0][1] + eyes[1][1])
    ipd = max(12.0, math.hypot(eyes[1][0] - eyes[0][0], eyes[1][1] - eyes[0][1]))

    def _row_skin_width(y_center: float, band_half: float) -> float:
        r0 = max(0, int(round(y_center - band_half)))
        r1 = min(h, int(round(y_center + band_half)))
        if r1 <= r0:
            return 0.0
        widths = []
        for r in range(r0, r1):
            xs = np.where(face_skin[r])[0]
            if len(xs) >= 6:
                widths.append(float(np.percentile(xs, 97) - np.percentile(xs, 3)))
        return float(np.median(widths)) if widths else 0.0

    # Bizygomatic width at cheek level (my + 0.30 * ipd) & bigonial jaw width (my + 1.05 * ipd)
    bizyg_w = _row_skin_width(my + 0.30 * ipd, 0.14 * ipd)
    if bizyg_w < 1.1 * ipd:
        bizyg_w = float(max(1.5 * ipd, x1 - x0))
    jaw_w = _row_skin_width(my + 1.05 * ipd, 0.14 * ipd)
    if jaw_w <= 0.0:
        jaw_w = 0.76 * bizyg_w

    # Chin bottom along central vertical strip
    cx0 = max(0, int(round(mx - 0.20 * ipd)))
    cx1 = min(w, int(round(mx + 0.20 * ipd)))
    mid_skin_ys = np.where(np.any(face_skin[:, cx0:cx1], axis=1))[0]
    chin_y = float(np.percentile(mid_skin_ys, 99)) if len(mid_skin_ys) >= 10 else float(y1)
    face_h = max(1.0, chin_y - my)  # Eye-to-menton lower+mid facial height (canonical ~ 1.62 * ipd)

    # Lip width & height via vermilion redness (a* excess) inside mouth search band
    ly0 = max(0, int(round(my + 0.72 * ipd)))
    ly1 = min(h, int(round(my + 1.28 * ipd)))
    lx0 = max(0, int(round(mx - 0.56 * ipd)))
    lx1 = min(w, int(round(mx + 0.56 * ipd)))
    lip_w_ratio = 0.78
    lip_full_ratio = 0.32
    if ly1 > ly0 + 4 and lx1 > lx0 + 6:
        mouth_lab = lab_wb[ly0:ly1, lx0:lx1]
        red_idx = mouth_lab[..., 1] - 0.28 * mouth_lab[..., 2]
        thr = float(np.percentile(red_idx, 76))
        lip_mask = red_idx >= max(thr, float(np.median(red_idx)) + 2.2)
        if int(np.sum(lip_mask)) >= 12:
            ly_idx, lx_idx = np.where(lip_mask)
            lip_w = float(np.percentile(lx_idx, 96) - np.percentile(lx_idx, 4))
            lip_h = float(np.percentile(ly_idx, 95) - np.percentile(ly_idx, 5))
            if lip_w > 0.25 * ipd:
                lip_w_ratio = clamp(lip_w / ipd, 0.45, 1.25)
                lip_full_ratio = clamp(lip_h / max(4.0, lip_w), 0.14, 0.62)

    # Dimensionless anthropometric ratios
    eye_to_chin_over_bizyg = face_h / max(1.0, bizyg_w)  # Canonical ~ 0.78
    ipd_over_bizyg = ipd / max(1.0, bizyg_w)             # Canonical ~ 0.46
    jaw_taper = jaw_w / max(1.0, bizyg_w)                # Canonical ~ 0.78

    # Map cleanly to Body Simulator [-1, +1] FacialIdentitySpec axes
    face_width_ax = clamp((0.46 - ipd_over_bizyg) / 0.09, -1.0, 1.0)
    face_length_ax = clamp((eye_to_chin_over_bizyg - 0.78) / 0.16, -1.0, 1.0)
    jaw_width_ax = clamp((jaw_taper - 0.78) / 0.14, -1.0, 1.0)
    mouth_width_ax = clamp((lip_w_ratio - 0.78) / 0.20, -1.0, 1.0)
    lip_full_ax = clamp((lip_full_ratio - 0.32) / 0.14, -1.0, 1.0)

    return {
        "ratios": {
            "bizygomatic_over_ipd": round(bizyg_w / ipd, 3),
            "eye_to_chin_over_bizyg": round(eye_to_chin_over_bizyg, 3),
            "ipd_over_bizyg": round(ipd_over_bizyg, 3),
            "jaw_taper_ratio": round(jaw_taper, 3),
            "lip_width_over_ipd": round(lip_w_ratio, 3),
            "lip_height_over_width": round(lip_full_ratio, 3),
        },
        "facial": {
            "face_width": face_width_ax,
            "face_length": face_length_ax,
            "jaw_width": jaw_width_ax,
            "cheekbone_width": clamp(face_width_ax * 0.75, -1.0, 1.0),
            "mouth_width": mouth_width_ax,
            "upper_lip_fullness": clamp(lip_full_ax * 0.85, -1.0, 1.0),
            "lower_lip_fullness": lip_full_ax,
        },
    }


def analyze_body_silhouette(path: Path) -> Tuple[Dict[str, ScalarEstimate], Dict[str, Any]]:
    """Extracts full-body silhouette anthropometric ratios from a standing front photo."""
    rgb, alpha = load_image_rgb_and_alpha(path, max_dim=1024)
    bg_mask = _estimate_border_background_mask(rgb, alpha)
    fg = ~bg_mask
    h, w = fg.shape

    # Fill interior horizontal gaps per row inside torso/legs only when gap is small (clothing highlights)
    row_has = np.where(np.sum(fg, axis=1) >= max(4, int(0.02 * w)))[0]
    if len(row_has) < 30:
        return {}, {"status": "silhouette_not_found"}

    y_top = int(row_has[0])
    y_bot = int(row_has[-1])
    body_h = max(30, y_bot - y_top)

    # Torso center X from upper-mid rows
    mid_r0 = y_top + int(0.18 * body_h)
    mid_r1 = y_top + int(0.55 * body_h)
    mid_xs = np.where(fg[mid_r0:mid_r1])[1]
    xc = float(np.median(mid_xs)) if len(mid_xs) > 20 else 0.5 * w

    def _row_runs(row_idx: int) -> list[Tuple[int, int]]:
        row = fg[row_idx]
        xs = np.where(row)[0]
        if len(xs) == 0:
            return []
        # Split wherever horizontal gap exceeds 2.5% of body height (separates torso from hanging arms/legs)
        gap_thr = max(3, int(round(0.014 * body_h)))
        breaks = np.where(np.diff(xs) > gap_thr)[0]
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [len(xs) - 1]])
        runs = []
        for s, e in zip(starts, ends):
            if xs[e] - xs[s] + 1 >= max(2, int(0.008 * body_h)):
                runs.append((int(xs[s]), int(xs[e])))
        return runs

    def _measure_band(yn_lo: float, yn_hi: float, central_run_only: bool) -> float:
        # y_norm: 1.0 = head crown (y_top), 0.0 = soles (y_bot)
        r0 = max(y_top, int(round(y_bot - yn_hi * body_h)))
        r1 = min(y_bot, int(round(y_bot - yn_lo * body_h)))
        vals = []
        for r in range(r0, max(r0 + 1, r1)):
            runs = _row_runs(r)
            if not runs:
                continue
            if central_run_only:
                # Choose run containing xc (or closest to xc) to exclude hanging arms
                best = min(runs, key=lambda ab: 0.0 if ab[0] <= xc <= ab[1] else min(abs(ab[0] - xc), abs(ab[1] - xc)))
                vals.append(float(best[1] - best[0] + 1))
            else:
                vals.append(float(runs[-1][1] - runs[0][0] + 1))
        return float(np.median(vals)) if vals else 0.0

    # Canonical standing stature fractions (y_norm = 0 at sole, 1 at vertex):
    # Shoulders ~0.80-0.83, Chest ~0.72-0.76, Waist ~0.60-0.65, Hip ~0.49-0.54, Thigh ~0.37-0.42
    shoulder_w = _measure_band(0.79, 0.835, central_run_only=False)
    chest_w = _measure_band(0.71, 0.755, central_run_only=True)
    waist_w = _measure_band(0.60, 0.655, central_run_only=True)
    hip_w = _measure_band(0.49, 0.545, central_run_only=True)

    # Detect crotch height (highest y_norm in [0.36..0.54] where 2 symmetric leg runs appear)
    crotch_yn = 0.465
    for yn_probe in np.linspace(0.53, 0.36, 45):
        r = int(round(y_bot - yn_probe * body_h))
        if not (y_top <= r <= y_bot):
            continue
        runs = _row_runs(r)
        left_runs = [ab for ab in runs if ab[1] < xc + 0.02 * body_h]
        right_runs = [ab for ab in runs if ab[0] > xc - 0.02 * body_h]
        if len(runs) >= 2 and left_runs and right_runs:
            # Verify symmetric leg pair near midline (not outer arms)
            l_leg = max(left_runs, key=lambda ab: ab[1])
            r_leg = min(right_runs, key=lambda ab: ab[0])
            if (xc - l_leg[1]) < 0.06 * body_h and (r_leg[0] - xc) < 0.06 * body_h:
                crotch_yn = float(yn_probe)
                break

    # Mid-thigh single-leg width
    thigh_widths = []
    tr0 = max(y_top, int(round(y_bot - (crotch_yn - 0.05) * body_h)))
    tr1 = min(y_bot, int(round(y_bot - (crotch_yn - 0.12) * body_h)))
    for r in range(tr0, max(tr0 + 1, tr1)):
        runs = _row_runs(r)
        leg_runs = [ab for ab in runs if abs(0.5 * (ab[0] + ab[1]) - xc) < 0.14 * body_h]
        if leg_runs:
            thigh_widths.append(float(np.mean([ab[1] - ab[0] + 1 for ab in leg_runs])))
    thigh_w = float(np.median(thigh_widths)) if thigh_widths else 0.38 * hip_w

    sh_h = shoulder_w / float(body_h)
    waist_h = waist_w / float(body_h)
    hip_h = hip_w / float(body_h)
    whr_2d = waist_w / max(1.0, hip_w)
    sh_hip = shoulder_w / max(1.0, hip_w)
    thigh_over_hip = thigh_w / max(1.0, hip_w)

    # Project 2D silhouette ratios into Body Simulator parametric space
    # Neutral adult averages: sh/H ~ 0.235, waist/hip ~ 0.78, sh/hip ~ 1.18, thigh/hip ~ 0.44
    frame_scale = clamp(1.0 + (sh_h - 0.235) * 2.8, 0.80, 1.25)
    waist_taper = clamp((0.80 - whr_2d) / 0.14, -1.0, 1.0)
    gynoid_android = clamp((sh_hip - 1.18) / 0.28 + (whr_2d - 0.78) * 1.2, -1.0, 1.0)
    thigh_scale = clamp(1.0 + (thigh_over_hip - 0.44) * 1.6, 0.75, 1.35)

    # Body-fat estimate from waist-to-height ratio & torso silhouette fill area
    torso_fill = float(np.sum(fg[y_top + int(0.18 * body_h) : y_top + int(0.55 * body_h)])) / float(
        max(1.0, body_h * body_h * 0.37 * 0.22)
    )
    est_bf = clamp(0.10 + 0.95 * max(0.0, waist_h - 0.115) + 0.055 * (torso_fill - 1.0), 0.08, 0.48)

    scalars = {
        "skeletal_frame_scale": ScalarEstimate(frame_scale, 0.62, "algorithmic_cv", sigma=0.06),
        "body_fat_fraction": ScalarEstimate(est_bf, 0.50, "algorithmic_cv", sigma=0.065),
        "body.waist_taper_bias": ScalarEstimate(waist_taper, 0.66, "algorithmic_cv", sigma=0.28),
        "body.gynoid_android_bias": ScalarEstimate(gynoid_android, 0.64, "algorithmic_cv", sigma=0.30),
        "body.thigh_fullness_scale": ScalarEstimate(thigh_scale, 0.58, "algorithmic_cv", sigma=0.14),
    }
    diag = {
        "status": "ok",
        "body_height_px": int(body_h),
        "shoulder_over_height": round(sh_h, 4),
        "chest_over_height": round(chest_w / float(body_h), 4),
        "waist_over_height": round(waist_h, 4),
        "hip_over_height": round(hip_h, 4),
        "waist_to_hip_2d": round(whr_2d, 4),
        "shoulder_to_hip_2d": round(sh_hip, 4),
        "leg_to_height_ratio": round(crotch_yn, 4),
        "thigh_over_hip_2d": round(thigh_over_hip, 4),
    }
    return scalars, diag


def analyze_photos_cv(
    *,
    face_image: Optional[Path] = None,
    body_image: Optional[Path] = None,
    face_eyes_px: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
) -> BackendObservation:
    """Runs the complete pure-algorithmic CV backend on optional face and/or body photos."""
    obs = BackendObservation(
        backend_name="algorithmic_cv",
        backend_version=PIPELINE_VERSION,
        provider_tag="pil_numpy_cv",
    )

    if face_image is not None:
        face_path = Path(face_image)
        obs.source_hashes["face_image_sha256"] = _sha256_file(face_path)
        rgb_raw, alpha = load_image_rgb_and_alpha(face_path, max_dim=1024)
        rgb_wb, cc_diag = apply_robust_color_constancy(rgb_raw, alpha)
        bg_mask = _estimate_border_background_mask(rgb_wb, alpha)
        face_skin, face_box, lab_wb = detect_skin_roi(rgb_wb, bg_mask)

        # Skin Del Bino ITA deg + Fitzpatrick I-VI + epidermal chromophores
        skin_lab = lab_wb[face_skin]
        # Reject extreme specular highlights and deep cast shadows (15th..85th percentile L*)
        l_lo, l_hi = np.percentile(skin_lab[:, 0], 15), np.percentile(skin_lab[:, 0], 85)
        core_skin = skin_lab[(skin_lab[:, 0] >= l_lo) & (skin_lab[:, 0] <= l_hi)]
        if len(core_skin) < 20:
            core_skin = skin_lab
        med_l, med_a, med_b = [float(x) for x in np.median(core_skin, axis=0)]
        ita_deg = clamp(math.degrees(math.atan2(med_l - 50.0, max(1.0, med_b))), -55.0, 68.0)
        fitz = ita_deg_to_fitzpatrick(ita_deg)
        skin_eum = ita_deg_to_eumelanin(ita_deg)
        # Warm red-yellow pheomelanin proxy from a* redness & fair-skin warmth
        skin_phe = clamp(0.024 + max(0.0, med_a - 8.0) * 0.0045 + max(0.0, med_b - 14.0) * 0.0015, 0.015, 0.175)
        skin_conf = clamp(0.55 + 0.35 * clamp(len(core_skin) / 4000.0, 0.0, 1.0), 0.45, 0.92)

        obs.scalars["skin_ita_deg"] = ScalarEstimate(ita_deg, skin_conf, "algorithmic_cv", sigma=5.5)
        obs.scalars["skin_eumelanin_01"] = ScalarEstimate(skin_eum, skin_conf, "algorithmic_cv", sigma=0.030)
        obs.scalars["skin_pheomelanin_01"] = ScalarEstimate(skin_phe, skin_conf * 0.85, "algorithmic_cv", sigma=0.025)

        # Eye localization (explicit override -> MediaPipe/OpenCV optional -> pure NumPy)
        if face_eyes_px is not None:
            # Scale manual pixel coordinates if image was resized
            orig_w, orig_h = Image.open(face_path).size
            sx = rgb_wb.shape[1] / float(orig_w)
            sy = rgb_wb.shape[0] / float(orig_h)
            eyes = (
                (face_eyes_px[0][0] * sx, face_eyes_px[0][1] * sy),
                (face_eyes_px[1][0] * sx, face_eyes_px[1][1] * sy),
            )
            eye_method = "manual_override"
            eye_conf = 0.95
        else:
            opt_eyes, eye_method = _try_detect_eyes_optional_libs(rgb_wb.astype(np.uint8))
            if opt_eyes is not None:
                eyes = opt_eyes
                eye_conf = 0.92
            else:
                eyes, eye_conf = detect_eyes_pure_numpy(rgb_wb, face_box)

        obs.provider_tag = f"pil_numpy_cv:{eye_method}"

        # Iris ring sampling
        iris_info = sample_iris_ring(rgb_wb, eyes)
        iris_conf = float(iris_info["confidence"]) * clamp(0.6 + 0.4 * eye_conf, 0.5, 1.0)
        obs.categories["iris_color"] = CategoryEstimate(
            value=str(iris_info["iris_color"]),
            confidence=iris_conf,
            source="algorithmic_cv",
        )
        obs.scalars["iris_stromal_melanin_01"] = ScalarEstimate(
            float(iris_info["iris_stromal_melanin_01"]), iris_conf, "algorithmic_cv", sigma=0.10
        )
        obs.vectors["iris_rgb_srgb"] = (list(iris_info["iris_rgb_srgb"]), iris_conf)

        # Scalp hair sampling
        hair_info = sample_scalp_hair(rgb_wb, lab_wb, face_skin, bg_mask, face_box)
        h_conf = float(hair_info["confidence"])
        obs.scalars["hair_eumelanin_01"] = ScalarEstimate(
            float(hair_info["hair_eumelanin_01"]), h_conf, "algorithmic_cv", sigma=0.12
        )
        obs.scalars["hair_pheomelanin_01"] = ScalarEstimate(
            float(hair_info["hair_pheomelanin_01"]), h_conf * 0.85, "algorithmic_cv", sigma=0.14
        )
        obs.scalars["hair_graying_01"] = ScalarEstimate(
            float(hair_info["hair_graying_01"]), h_conf * 0.78, "algorithmic_cv", sigma=0.16
        )
        obs.scalars["hair_root_to_tip_lightness_delta"] = ScalarEstimate(
            float(hair_info["hair_root_to_tip_lightness_delta"]), h_conf * 0.80, "algorithmic_cv", sigma=5.0
        )
        obs.vectors["hair_root_rgb_srgb"] = (list(hair_info["hair_root_rgb_srgb"]), h_conf)
        obs.vectors["hair_tip_rgb_srgb"] = (list(hair_info["hair_tip_rgb_srgb"]), h_conf * 0.90)

        # Freckle high-pass contrast index
        freck_idx, freck_conf = compute_freckle_contrast_index(lab_wb, face_skin, eyes)
        obs.scalars["freckle_expression_01"] = ScalarEstimate(
            freck_idx, freck_conf, "algorithmic_cv", sigma=0.18
        )

        # Craniofacial 2D aspect ratios
        cf_info = extract_craniofacial_ratios(lab_wb, face_skin, face_box, eyes)
        for axis, val in cf_info["facial"].items():
            obs.scalars[f"facial.{axis}"] = ScalarEstimate(
                float(val), 0.54 * eye_conf, "algorithmic_cv", sigma=0.35
            )

        obs.diagnostics["face"] = {
            "image_shape": [int(rgb_wb.shape[1]), int(rgb_wb.shape[0])],
            "color_constancy": cc_diag,
            "skin_median_lab": [round(med_l, 2), round(med_a, 2), round(med_b, 2)],
            "skin_ita_deg": round(ita_deg, 2),
            "fitzpatrick_type": fitz,
            "skin_px": int(len(core_skin)),
            "face_box_px": list(face_box),
            "eye_detector": eye_method,
            "eyes_px": [[round(eyes[0][0], 1), round(eyes[0][1], 1)], [round(eyes[1][0], 1), round(eyes[1][1], 1)]],
            "iris": iris_info,
            "hair": hair_info,
            "freckle_index": round(freck_idx, 4),
            "craniofacial_ratios": cf_info["ratios"],
        }

    if body_image is not None:
        body_path = Path(body_image)
        obs.source_hashes["body_image_sha256"] = _sha256_file(body_path)
        body_scalars, body_diag = analyze_body_silhouette(body_path)
        obs.scalars.update(body_scalars)
        obs.diagnostics["body"] = body_diag

    return obs
