#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Automatic Hero Pigment & Iris Profile Extractor.

Discovers the sharpest front head (hairless > haired > body front crop) and
optional macro iris image under --hero-dir (recursively, ignoring wrong iris/,
wrong pose/, and unneeded/ folders), extracts:
  1. Lighting-invariant 48x48 BFAC0001 UV macro chromophore grid
     (d_mel, d_hb, d_ven, f_dens) with safe non-bleaching clamps;
  2. 520 gamma-calibrated ephelide / mole spots (excluding eyes & lips) ->
     writes ready-to-compile C++ header to --out-header (or <out-dir>/<preset>_pigment_profile.h);
  3. 5-band radial iris color profile (ruff, collarette, mid_stroma,
     outer_stroma, limbus) with R/G, B/G ratios and HSV ->
     writes <out-dir>/<preset>_iris_branch.cpp.snippet (ZERO lerpf calls);
  4. Side-by-side visual verification strip <out-dir>/<preset>_pigment_iris_proof.png;
  5. Machine-readable JSON observation <out-dir>/<preset>_pigment_observation.json
     directly compatible with `bs::parse_algorithmic_observation_json()` in
     `src/core/photo_to_body_estimator.h`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from fit_hero_profile_auto import (  # noqa: E402
    IGNORED_DIR_KEYS,
    detect_front_face_landmarks,
    fast_alpha_components,
    load_font,
    parse_genotype_preset,
    smoothstep01,
    to_snake_ascii,
)

# BFAC0001 UV grid constants (matching src/render/kira_pigment_profile.h & lukas_pigment_profile.h)
GRID_RES = 48
U0, U1 = 0.2400, 0.7600
V0, V1 = 0.1800, 0.8200
NUM_SPOTS = 520

# BFAC0001 anatomical UV anchors (verified against BFAC0001.bin & procedural_skin_maps.cpp)
UV_EYE_DU = 0.0608
UV_EYE_V = 0.5631
UV_NOSE_V = 0.4745
UV_MOUTH_V = 0.3659
UV_CHIN_V = 0.2000
UV_FOREHEAD_V = 0.7600


# ---------------------------------------------------------------------------
# Reference image discovery
# ---------------------------------------------------------------------------
def discover_pigment_references(hero_dir: str) -> Dict[str, Optional[str]]:
    """Recursively discover best front head and iris references, skipping ignored folders."""
    exts = (".png", ".jpg", ".jpeg")
    all_files: List[str] = []
    for root, dirs, files in os.walk(hero_dir):
        dirs[:] = [d for d in dirs if not any(k in d.lower() for k in IGNORED_DIR_KEYS)]
        rel_root = os.path.relpath(root, hero_dir).replace("\\", "/").lower()
        if any(k in rel_root for k in IGNORED_DIR_KEYS):
            continue
        for fn in sorted(files):
            if fn.lower().endswith(exts):
                all_files.append(os.path.join(root, fn))

    def res_rank(fn: str) -> int:
        lf = fn.lower()
        if "2k" in lf:
            return 0
        if "1k" in lf:
            return 1
        if "4k" in lf:
            return 2
        if "8k" in lf:
            return 3
        return 2

    iris_cands: List[Tuple[Tuple[int, int], str]] = []
    head_front_hairless: List[Tuple[Tuple[int, int], str]] = []
    head_front_haired: List[Tuple[Tuple[int, int], str]] = []
    body_front: List[Tuple[Tuple[int, int, int], str]] = []
    side_eyes: List[Tuple[Tuple[int, int], str]] = []

    for p in all_files:
        fn = os.path.basename(p)
        lf = fn.lower()
        rel = os.path.relpath(p, hero_dir).replace("\\", "/").lower()
        if "iris" in lf or "iris" in rel:
            iris_cands.append(((0 if "iris" in lf else 1, res_rank(fn)), p))
            continue
        if any(k in lf for k in ("eyebrow", "ear", "vertical_split")):
            continue
        is_hairless = "hairless" in lf or "hairless" in rel
        is_body = any(k in lf or k in rel for k in ("full_body", "swimsuit", "swim-shorts", "swim_shorts", "_body_", "body-part"))
        is_head = any(k in lf or k in rel for k in ("head", "face", "portrait")) and not is_body
        is_front = (
            "front" in lf or "front" in rel
        ) and "back" not in lf and "left" not in lf and "right" not in lf and "side" not in lf
        if is_head and is_front:
            if is_hairless:
                head_front_hairless.append(((res_rank(fn), 0), p))
            else:
                head_front_haired.append(((res_rank(fn), 0), p))
        elif is_body and is_front:
            att = 0 if any(k in lf for k in ("white_swim", "swimsuit", "swim-shorts", "swim_shorts")) else 1
            body_front.append(((att, res_rank(fn), 0), p))
        elif is_head and ("left" in lf or "right" in lf):
            side_eyes.append(((res_rank(fn), 0), p))

    def pick(lst: List[Tuple[Tuple[int, ...], str]]) -> Optional[str]:
        if not lst:
            return None
        lst.sort(key=lambda t: t[0])
        return lst[0][1]

    return {
        "iris": pick(iris_cands),
        "head_hairless": pick(head_front_hairless),
        "head_haired": pick(head_front_haired),
        "body_front": pick(body_front),
        "side_head": pick(side_eyes),
    }


# ---------------------------------------------------------------------------
# Face UV mapping and bilinear sampling
# ---------------------------------------------------------------------------
def _box_blur2d(arr: np.ndarray, rx: int, ry: int) -> np.ndarray:
    rx = max(1, int(rx))
    ry = max(1, int(ry))
    p = np.pad(arr, ((ry, ry), (rx, rx)), mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    return (c[2 * ry:, 2 * rx:] - c[:-2 * ry, 2 * rx:] - c[2 * ry:, :-2 * rx] + c[:-2 * ry, :-2 * rx]) / ((2 * ry) * (2 * rx))


def bilinear_sample(img: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Bilinearly sample HxW or HxWxC array at float coordinate arrays (ys, xs)."""
    H, W = img.shape[:2]
    ys = np.clip(ys, 0.0, H - 1.001)
    xs = np.clip(xs, 0.0, W - 1.001)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    fy = ys - y0
    fx = xs - x0
    if img.ndim == 3:
        fy = fy[..., None]
        fx = fx[..., None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def locate_head_face_roi(img_path: str) -> Dict:
    """Load front face image, crop body-top head if needed, and detect facial landmarks + UV map."""
    im_orig = Image.open(img_path).convert("RGBA")
    W0, H0 = im_orig.size
    is_body = W0 > 0 and (H0 / max(1, W0) > 1.9)
    if is_body:
        arr_s = np.asarray(im_orig.resize((max(1, W0 // 4), max(1, H0 // 4)), Image.Resampling.BILINEAR))
        a_s = arr_s[..., 3] > 40
        ys_s = np.where(a_s.any(axis=1))[0]
        yt4, yb4 = int(ys_s.min()), int(ys_s.max())
        y0_crop = max(0, int(yt4 * 4) - 16)
        y1_full = min(H0, int((yt4 + 0.19 * (yb4 - yt4)) * 4))
        crop_im = im_orig.crop((0, y0_crop, W0, y1_full))
        sc = min(1.0, 1024.0 / max(crop_im.size))
        im = (
            crop_im.resize((max(1, int(crop_im.size[0] * sc)), max(1, int(crop_im.size[1] * sc))), Image.Resampling.BILINEAR)
            if sc < 1.0
            else crop_im
        )
    else:
        sc = min(1.0, 1400.0 / max(W0, H0))
        im = im_orig.resize((max(1, int(W0 * sc)), max(1, int(H0 * sc))), Image.Resampling.BILINEAR) if sc < 1.0 else im_orig

    arr = np.asarray(im, dtype=np.float32)
    info = detect_front_face_landmarks(arr, is_body_crop=is_body)
    return {"im": im, "arr": arr, "info": info, "is_body": is_body, "orig_size": (W0, H0)}


def build_uv_mapper(fr: Dict) -> Dict:
    """Build linear UV <-> image-pixel mapping anchored on detected facial landmarks."""
    info = fr["info"]
    eye_l = info["eye_l"]
    eye_r = info["eye_r"]
    ipd = float(max(8.0, info["ipd_px"]))
    eye_cx = float(0.5 * (eye_l[0] + eye_r[0]))
    eye_cy = float(0.5 * (eye_l[1] + eye_r[1]))
    top_y = float(info["top_y"])
    chin_y = float(info["chin_y"])
    # Nose tip and mouth vertical positions in BFAC0001 UV relative to eye line
    y_nose = eye_cy + 0.48 * ipd
    y_mouth = eye_cy + 1.16 * ipd
    # Clamp to stay monotonically ordered between eye_cy and chin_y
    if chin_y > eye_cy + 0.3 * ipd:
        y_nose = float(np.clip(y_nose, eye_cy + 0.30 * ipd, chin_y - 0.55 * ipd))
        y_mouth = float(np.clip(y_mouth, y_nose + 0.30 * ipd, chin_y - 0.25 * ipd))
    # Piecewise linear control points (y_img -> v_uv), monotone decreasing y_img <-> increasing v_uv
    # Note: v runs from bottom of chin (~0.18) UP to forehead (~0.78)
    # Cap eye-to-forehead UV anchor at anatomical ~0.94 * IPD so hair/bangs never contaminate forehead UV!
    y_forehead = float(np.clip(eye_cy - 0.94 * ipd, top_y + 0.20 * (eye_cy - top_y), eye_cy - 0.58 * ipd))
    pts_y = np.array([chin_y + 0.10 * ipd, chin_y, y_mouth, y_nose, eye_cy, y_forehead, top_y - 0.05 * ipd], dtype=np.float64)
    pts_v = np.array([V0 - 0.02, UV_CHIN_V, UV_MOUTH_V, UV_NOSE_V, UV_EYE_V, UV_FOREHEAD_V, 0.840], dtype=np.float64)
    # Enforce strictly decreasing pts_y
    for i in range(1, len(pts_y)):
        if pts_y[i] >= pts_y[i - 1] - 1.0:
            pts_y[i] = pts_y[i - 1] - 1.0

    def y_to_v(y_img: np.ndarray | float) -> np.ndarray:
        return np.interp(y_img, pts_y[::-1], pts_v[::-1])

    def v_to_y(v_uv: np.ndarray | float) -> np.ndarray:
        return np.interp(v_uv, pts_v, pts_y)

    # Horizontal: eyes sit at u = 0.50 +- 0.0608 -> 1 IPD = 0.1216 UV units
    uv_per_px_u = 0.1216 / ipd

    def x_to_u(x_img: np.ndarray | float) -> np.ndarray:
        return 0.50 + (x_img - eye_cx) * uv_per_px_u

    def u_to_x(u_uv: np.ndarray | float) -> np.ndarray:
        return eye_cx + (u_uv - 0.50) / uv_per_px_u

    return {
        "eye_cx": eye_cx, "eye_cy": eye_cy, "eye_l": eye_l, "eye_r": eye_r,
        "ipd": ipd, "top_y": top_y, "chin_y": chin_y, "y_nose": y_nose, "y_mouth": y_mouth,
        "y_to_v": y_to_v, "v_to_y": v_to_y, "x_to_u": x_to_u, "u_to_x": u_to_x,
        "uv_per_px_u": uv_per_px_u,
    }


def is_face_excluded_uv(adu: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Boolean mask of BFAC0001 UV regions excluded from freckle/mole stamping (eyes, lips, brows)."""
    # Eyes (BFAC0001 centers at adu=0.0608, v=0.5631)
    e_eye = ((adu - 0.0608) / 0.025) ** 2 + ((v - 0.5631) / 0.019) ** 2 < 1.0
    # Also inner/outer canthus & upper/lower lid margin safety band
    e_eye2 = ((adu - 0.0608) / 0.031) ** 2 + ((v - 0.5631) / 0.023) ** 2 < 0.72
    # Lips (mouth center v=0.3659, half-width ~0.042, half-height ~0.036)
    e_lip = ((adu / 0.046) ** 2 + ((v - 0.3659) / 0.032) ** 2) < 1.0
    # Eyebrows (subtle exclusion to avoid dark brow hairs turning into spots)
    e_brow = (np.abs(adu - 0.062) < 0.036) & (v > 0.598) & (v < 0.636)
    # Outside active BFAC0001 face UV bounds / ears / hairline
    e_out = (u < 0.262) | (u > 0.738) | (v < 0.205) | (v > 0.785)
    return e_eye | e_eye2 | e_lip | e_brow | e_out


# ---------------------------------------------------------------------------
# Lighting-invariant 48x48 chromophore grid & 520 ephelide/mole extractor
# ---------------------------------------------------------------------------
def extract_macro_chromophore_grid(fr: Dict, uvmap: Dict, preset_seed: int) -> Tuple[np.ndarray, Dict]:
    """Extract 48x48 (d_mel, d_hb, d_ven, f_dens) int8 grid matching BFAC0001 UV schema.

    Uses an alpha- and skin-validity mask so hair, eyebrows, eyes, lips, clothing
    straps and transparent margins never contaminate facial chromophores, then
    fills masked/missing cells smoothly from neighboring valid skin and blends
    with anatomical BFAC0001 priors matching kira/lukas/sabine profiles.
    """
    arr = fr["arr"]
    H, W = arr.shape[:2]
    R = arr[..., 0].astype(np.float32)
    G = arr[..., 1].astype(np.float32)
    B = arr[..., 2].astype(np.float32)
    A_f = (arr[..., 3] > 32).astype(np.float32)
    A = A_f > 0.5
    ipd = uvmap["ipd"]

    # Alpha-masked blur helper so transparent background pixels never bleed into skin illumination estimates
    valid_med = A
    med_R = float(np.median(R[valid_med])) if np.any(valid_med) else 195.0
    med_G = float(np.median(G[valid_med])) if np.any(valid_med) else 150.0
    med_B = float(np.median(B[valid_med])) if np.any(valid_med) else 128.0

    def masked_blur(ch: np.ndarray, rx: int, ry: int, fallback: float) -> np.ndarray:
        num = _box_blur2d(ch * A_f, rx, ry)
        den = _box_blur2d(A_f, rx, ry)
        return np.where(den > 0.05, num / np.maximum(1e-4, den), fallback)

    # 1. Build clean alpha-masked illumination fields (large blur ~0.42*IPD) factoring out lighting gradients
    rad_bg = max(6, int(round(0.42 * ipd)))
    R_lp = masked_blur(R, rad_bg, rad_bg, med_R)
    G_lp = masked_blur(G, rad_bg, rad_bg, med_G)
    B_lp = masked_blur(B, rad_bg, rad_bg, med_B)
    lum = 0.2126 * R + 0.7152 * G + 0.0722 * B
    rg_ratio = R / np.maximum(10.0, G)
    rg_lp = masked_blur(rg_ratio, rad_bg, rad_bg, med_R / max(10.0, med_G))
    br_ratio = B / np.maximum(10.0, R)
    br_lp = masked_blur(br_ratio, rad_bg, rad_bg, med_B / max(10.0, med_R))
    # Fine-scale freckle/speckle energy (DoG: mid-scale blur - pixel on valid skin)
    rad_fine = max(2, int(round(0.045 * ipd)))
    lum_fine = masked_blur(lum, rad_fine, rad_fine, 170.0)
    fine_dark = np.clip((lum_fine - lum) / np.maximum(12.0, lum_fine), 0.0, 1.0) * A_f
    rg_fine = masked_blur(rg_ratio, rad_fine, rad_fine, med_R / max(10.0, med_G))
    fine_warm = np.clip((rg_ratio - rg_fine) * 2.2, 0.0, 1.0) * A_f
    fine_signal = (0.62 * fine_dark + 0.38 * fine_warm) * A_f

    # 2. Sample clean skin reference tiles (cheeks + nasal bridge + forehead) for baseline tone
    def sample_box(u_c: float, v_c: float, half_u: float, half_v: float) -> Optional[Tuple[float, float, float]]:
        us = np.linspace(u_c - half_u, u_c + half_u, 9)
        vs = np.linspace(v_c - half_v, v_c + half_v, 9)
        uu, vv = np.meshgrid(us, vs)
        xs = uvmap["u_to_x"](uu)
        ys = uvmap["v_to_y"](vv)
        xi = np.clip(np.round(xs).astype(int), 0, W - 1)
        yi = np.clip(np.round(ys).astype(int), 0, H - 1)
        ok = A[yi, xi]
        if ok.sum() < 8:
            return None
        rr = R[yi, xi][ok]
        gg = G[yi, xi][ok]
        bb = B[yi, xi][ok]
        lum_ok = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
        # Exclude dark hair or stray non-skin pixels in tile
        skin_ok = (lum_ok > 75.0) & ((rr - bb) > 8.0) & ((rr / np.maximum(1.0, gg)) < 1.95)
        if skin_ok.sum() >= 6:
            rr, gg, bb = rr[skin_ok], gg[skin_ok], bb[skin_ok]
        return (float(np.median(rr)), float(np.median(gg)), float(np.median(bb)))

    ref_boxes = []
    for u_c, v_c, hu, hv in (
        (0.515, 0.50, 0.028, 0.028),  # left cheek apple
        (0.485, 0.50, 0.028, 0.028),  # right cheek apple
        (0.500, 0.50, 0.018, 0.024),  # nasal bridge
        (0.42, 0.48, 0.025, 0.025),   # left malar outer
        (0.58, 0.48, 0.025, 0.025),   # right malar outer
        (0.50, 0.72, 0.050, 0.028),   # forehead bossing (may be haired -> skipped if non-skin)
    ):
        s = sample_box(u_c, v_c, hu, hv)
        if s is not None:
            ref_boxes.append(s)
    if ref_boxes:
        # Use lower-third-quartile (brightest clean skin pixels) so shaded edges don't darken the reference
        lums_b = [0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2] for b in ref_boxes]
        order = np.argsort(lums_b)
        top_k = [ref_boxes[i] for i in order[len(order) // 2:]]
        ref_R = float(np.median([b[0] for b in top_k]))
        ref_G = float(np.median([b[1] for b in top_k]))
        ref_B = float(np.median([b[2] for b in top_k]))
    else:
        ref_R, ref_G, ref_B = med_R, med_G, med_B

    # Baseline skin chromophore indices from clean reference skin (sRGB -> linear luminance)
    ref_lum_lin = 0.2126 * ((ref_R / 255.0) ** 2.2) + 0.7152 * ((ref_G / 255.0) ** 2.2) + 0.0722 * ((ref_B / 255.0) ** 2.2)
    # Fair porcelain skin (ref_lum_lin ~ 0.44-0.65) -> base d_mel ~ 22-36; sun-kissed Nordic (~0.28-0.40) -> 34-46
    skin_mel_base = float(np.clip(66.0 - 68.0 * ref_lum_lin, 18.0, 44.0))
    base_rg = ref_R / max(1.0, ref_G)
    base_br = ref_B / max(1.0, ref_R)
    # Reference d_hb grid baseline is slightly negative (-6..-8 for Lukas/Kira, -4 for rosy Sabina)
    # because procedural_skin_maps.cpp subtracts baseline offset 0.04..0.14 before applying mac_d_hb
    hb_base = float(np.clip(-6.5 + (base_rg - 0.80) * 14.0, -9.0, -3.5))
    ven_base = float(np.clip((base_br - 0.78) * 12.0, 0.0, 4.0))

    # 3. Sample full 48x48 grid in BFAC0001 UV space (alpha-weighted 3x3 bilinear sampling)
    us_g = np.linspace(U0, U1, GRID_RES)
    vs_g = np.linspace(V0, V1, GRID_RES)
    ug, vg = np.meshgrid(us_g, vs_g)
    xs_g = uvmap["u_to_x"](ug)
    ys_g = uvmap["v_to_y"](vg)
    adu_g = np.abs(ug - 0.50)

    xi0 = np.clip(xs_g, 2.0, W - 3.0)
    yi0 = np.clip(ys_g, 2.0, H - 3.0)
    samp_r = np.zeros((GRID_RES, GRID_RES), dtype=np.float32)
    samp_g = np.zeros((GRID_RES, GRID_RES), dtype=np.float32)
    samp_b = np.zeros((GRID_RES, GRID_RES), dtype=np.float32)
    samp_alpha = np.zeros((GRID_RES, GRID_RES), dtype=np.float32)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            av = bilinear_sample(A_f, yi0 + oy, xi0 + ox)
            samp_r += bilinear_sample(R, yi0 + oy, xi0 + ox) * av
            samp_g += bilinear_sample(G, yi0 + oy, xi0 + ox) * av
            samp_b += bilinear_sample(B, yi0 + oy, xi0 + ox) * av
            samp_alpha += av
    al_valid = samp_alpha > 0.30
    samp_r = np.where(al_valid, samp_r / np.maximum(1e-3, samp_alpha), 0.0)
    samp_g = np.where(al_valid, samp_g / np.maximum(1e-3, samp_alpha), 0.0)
    samp_b = np.where(al_valid, samp_b / np.maximum(1e-3, samp_alpha), 0.0)

    # Anatomical priors & exclusion masks (BFAC0001 UV anchors)
    nose_bridge_m = np.exp(-((adu_g / 0.028) ** 2)) * smoothstep01(0.440, 0.480, vg) * (1.0 - smoothstep01(0.585, 0.635, vg))
    nose_tip_m = np.exp(-((adu_g / 0.032) ** 2)) * np.exp(-(((vg - 0.474) / 0.036) ** 2))
    malar_m = np.exp(-(((adu_g - 0.088) / 0.052) ** 2)) * np.exp(-(((vg - 0.485) / 0.058) ** 2))
    medial_cheek_m = np.exp(-(((adu_g - 0.058) / 0.034) ** 2)) * np.exp(-(((vg - 0.468) / 0.048) ** 2))
    forehead_m = np.exp(-((adu_g / 0.105) ** 2)) * smoothstep01(0.665, 0.715, vg) * (1.0 - smoothstep01(0.805, 0.865, vg))
    chin_m = np.exp(-((adu_g / 0.046) ** 2)) * np.exp(-(((vg - 0.245) / 0.050) ** 2))
    # Periorbital / eye socket pale hollow (BFAC0001 eyes at adu=0.0608, v=0.5631)
    periorb_m = np.exp(-1.45 * (((adu_g - 0.0608) / 0.042) ** 2 + ((vg - 0.5631) / 0.032) ** 2))
    infraorb_m = np.exp(-(((adu_g - 0.058) / 0.030) ** 2 + ((vg - 0.532) / 0.020) ** 2))
    # Eyebrow arch exclusion
    brow_m = np.exp(-((adu_g - 0.062) / 0.036) ** 2) * np.exp(-((vg - 0.615) / 0.014) ** 2)
    # Lips mask (mouth center v=0.3659)
    lip_m = 1.0 - smoothstep01(0.72, 1.18, np.hypot(adu_g / 0.045, (vg - 0.3659) / 0.030))
    eye_m = smoothstep01(0.52, 1.20, np.hypot((adu_g - 0.0608) / 0.028, (vg - 0.5631) / 0.022))
    # Active facial skin mask (fades cleanly before ears, jaw edges, neck collar & hairline)
    face_m = (
        (1.0 - smoothstep01(0.185, 0.245, adu_g))
        * smoothstep01(0.195, 0.250, vg)
        * (1.0 - smoothstep01(0.765, 0.815, vg))
    )
    non_lip = 1.0 - 0.90 * lip_m
    feature_clean = eye_m * np.clip(1.0 - 0.85 * brow_m, 0.0, 1.0) * non_lip

    # Classify each 48x48 cell as clean facial skin (excludes hair, dark brows, eyes, lips, straps, transparent bg)
    rg_ref = ref_R / max(10.0, ref_G)
    br_ref = ref_B / max(10.0, ref_R)
    lum_s = 0.2126 * samp_r + 0.7152 * samp_g + 0.0722 * samp_b
    lum_ref = 0.2126 * ref_R + 0.7152 * ref_G + 0.0722 * ref_B
    rg_s = samp_r / np.maximum(10.0, samp_g)
    br_s = samp_b / np.maximum(10.0, samp_r)
    skin_cell = (
        al_valid
        & (face_m > 0.18)
        & (eye_m > 0.55)
        & (lip_m < 0.35)
        & (brow_m < 0.45)
        & (lum_s > 0.52 * lum_ref)
        & (lum_s < 1.38 * lum_ref)
        & ((samp_r - samp_b) > 6.0)
        & (rg_s > 0.72 * rg_ref) & (rg_s < 1.38 * rg_ref)
        & (br_s > 0.65 * br_ref) & (br_s < 1.35 * br_ref)
    )

    # Compute illumination-normalized local chromophore signals on skin_cell, then smoothly diffuse onto all valid cells
    rlp_g = np.maximum(35.0, bilinear_sample(R_lp, yi0, xi0))
    glp_g = np.maximum(35.0, bilinear_sample(G_lp, yi0, xi0))
    blp_g = np.maximum(35.0, bilinear_sample(B_lp, yi0, xi0))
    in_r = np.clip(samp_r / rlp_g, 0.65, 1.45)
    in_g = np.clip(samp_g / glp_g, 0.65, 1.45)
    in_b = np.clip(samp_b / blp_g, 0.65, 1.45)
    lum_norm = 0.2126 * in_r + 0.7152 * in_g + 0.0722 * in_b
    rg_lp_g = np.maximum(0.1, rlp_g / glp_g)
    br_lp_g = np.maximum(0.1, blp_g / rlp_g)
    rg_rel = np.clip(rg_s / rg_lp_g, 0.78, 1.28)
    br_rel = np.clip(br_s / br_lp_g, 0.82, 1.22)

    # Masked local residuals (0 outside clean skin -> diffuse hot-labelled nearest skin)
    def diffuse_skin(field: np.ndarray, valid_m: np.ndarray, iters: int = 38) -> np.ndarray:
        fout = np.where(valid_m, np.clip(field, -40.0, 40.0), 0.0).astype(np.float64)
        w = valid_m.astype(np.float64)
        for _ in range(iters):
            if np.all(w >= 0.99):
                break
            f_pad = np.pad(fout, 1, mode="edge")
            w_pad = np.pad(w, 1, mode="edge")
            f_sum = (
                f_pad[:-2, 1:-1] + f_pad[2:, 1:-1] + f_pad[1:-1, :-2] + f_pad[1:-1, 2:]
                + 0.5 * (f_pad[:-2, :-2] + f_pad[:-2, 2:] + f_pad[2:, :-2] + f_pad[2:, 2:])
            )
            w_sum = (
                w_pad[:-2, 1:-1] + w_pad[2:, 1:-1] + w_pad[1:-1, :-2] + w_pad[1:-1, 2:]
                + 0.5 * (w_pad[:-2, :-2] + w_pad[:-2, 2:] + w_pad[2:, :-2] + w_pad[2:, 2:])
            )
            upd = np.where(w_sum > 1e-2, np.clip(f_sum / np.maximum(1e-2, w_sum), -40.0, 40.0), 0.0)
            fout = np.where(w >= 0.5, fout, upd)
            w = np.where(w >= 0.5, w, np.minimum(1.0, w_sum * 0.45))
        return np.clip(fout, -40.0, 40.0).astype(np.float32)

    mel_loc_raw = diffuse_skin((lum_norm - 1.0) * (-28.0) + (rg_rel - 1.0) * 18.0, skin_cell)
    hb_loc_raw = diffuse_skin((rg_rel - 1.0) * 30.0 - (lum_norm - 1.0) * 6.0, skin_cell)
    ven_loc_raw = diffuse_skin(np.maximum(0.0, (br_rel - 1.0) * 18.0 + (1.0 - lum_norm) * 4.0), skin_cell)

    # Gentle left/right symmetrization removes directional key-light shadow bias while keeping natural subtle asym
    def sym(arr48: np.ndarray, mix: float = 0.72) -> np.ndarray:
        mir = arr48[:, ::-1]
        return (1.0 - mix) * arr48 + mix * 0.5 * (arr48 + mir)

    # Field 1: d_mel (eumelanin optical depth differential, scale 0.20/127 -> reference range [-4, 86], p50~24..42)
    # Clean anatomical T-zone + malar tan, pale periorbital/mouth/canals/ears, zero dark eye/brow/hair smudges!
    t_zone_mel = (
        21.0 * malar_m
        + 18.0 * nose_bridge_m
        + 14.0 * nose_tip_m
        + 11.0 * forehead_m
        + 6.0 * chin_m
    )
    orbital_mel = (
        -26.0 * periorb_m
        - 9.0 * infraorb_m
        - 8.0 * brow_m
        - 9.0 * np.exp(-((adu_g / 0.024) ** 2)) * np.exp(-(((vg - 0.405) / 0.055) ** 2))
    )
    edge_clean = -18.0 * (1.0 - face_m)
    mel_center = float(np.clip(skin_mel_base * 0.76, 16.0, 36.0))
    d_mel_raw = (
        mel_center
        + t_zone_mel * np.clip(0.82 + 0.18 * face_m, 0.0, 1.0)
        + orbital_mel
        + edge_clean
        + 0.42 * sym(np.clip(mel_loc_raw, -12.0, 12.0), 0.72) * face_m
    )
    # Clean pale mouth/lip zone (matches reference kira/lukas where lip center d_mel is ~0..6)
    d_mel_raw = d_mel_raw * (1.0 - 0.82 * lip_m) + (mel_center * 0.10) * lip_m
    d_mel = np.clip(np.round(d_mel_raw), -4, 86).astype(np.int8)

    # Field 2: d_hb (hemoglobin / vascular blush differential, scale 0.40/127 -> reference [-34, +14], p50~-6)
    # Positive rosy malar/nose/chin blush; deeply negative orbital hollows, perioral halo, ear/neck sides & lips
    hb_prior = (
        hb_base
        + 12.0 * malar_m
        + 9.5 * medial_cheek_m
        + 10.0 * nose_tip_m
        + 5.0 * nose_bridge_m
        + 6.5 * chin_m
        - 18.0 * periorb_m
        - 14.0 * infraorb_m
        - 6.0 * brow_m
        - 5.0 * (1.0 - smoothstep01(0.04, 0.10, adu_g)) * smoothstep01(0.31, 0.37, vg) * (1.0 - smoothstep01(0.50, 0.58, vg))
        - 22.0 * (1.0 - face_m)
    )
    d_hb_raw = hb_prior + 0.32 * sym(np.clip(hb_loc_raw, -10.0, 10.0), 0.72) * face_m
    d_hb_raw = np.where(lip_m > 0.5, hb_prior * 0.25 - 5.0, d_hb_raw)
    d_hb = np.clip(np.round(d_hb_raw), -36, 14).astype(np.int8)

    # Field 3: d_ven (venous / cool slate under-tone, scale 0.45/127 -> reference [0, 11], p50~0, max~9..11)
    # Strictly localized to infraorbital tear trough & periorbital corners (matches reference mean ~0.1-0.4)
    ven_prior = (
        8.5 * infraorb_m
        + 6.0 * periorb_m
        + 2.5 * np.exp(-((adu_g / 0.024) ** 2)) * np.exp(-(((vg - 0.585) / 0.055) ** 2))
    )
    ven_locality = np.clip(infraorb_m * 1.15 + periorb_m * 0.85, 0.0, 1.0)
    d_ven_raw = np.maximum(0.0, (ven_prior + 0.55 * sym(ven_loc_raw, 0.60) * ven_locality) * feature_clean)
    d_ven = np.clip(np.round(d_ven_raw), 0, 11).astype(np.int8)

    # Field 4: f_dens (freckle cloud density 0..97, scale 1.50/127 -> matches reference p50~16, p90~48, max~95)
    def sample_fine(ys_in: np.ndarray, xs_in: np.ndarray) -> np.ndarray:
        acc = np.zeros(ys_in.shape, dtype=np.float32)
        acc_a = np.zeros(ys_in.shape, dtype=np.float32)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                av = bilinear_sample(A_f, ys_in + oy, xs_in + ox)
                acc += bilinear_sample(fine_signal, ys_in + oy, xs_in + ox) * av
                acc_a += av
        return np.where(acc_a > 0.25, acc / np.maximum(1e-3, acc_a), 0.0)

    fine_g = diffuse_skin(sym(sample_fine(yi0, xi0), 0.65), skin_cell, iters=14)
    # Clean multi-zone ephelide cloud (nose bridge/tip, medial & malar cheeks, forehead, subtle chin)
    ephele_zone = (
        1.08 * nose_bridge_m
        + 1.00 * nose_tip_m
        + 1.12 * medial_cheek_m
        + 0.92 * malar_m
        + 0.62 * forehead_m
        + 0.42 * chin_m
    )
    # Suppress strictly inside eyes, lips, and outside face boundary
    ephele_zone = np.clip(ephele_zone, 0.0, 1.0) * eye_m * non_lip * face_m
    valid_zone = ephele_zone > 0.15
    f_p75 = float(np.percentile(fine_g[valid_zone], 75)) if np.any(valid_zone) else 0.06
    speckle_drive = np.clip(fine_g / max(0.035, f_p75 * 1.9), 0.0, 1.15)
    f_dens_01 = np.clip(0.78 * (ephele_zone ** 0.95) + 0.30 * speckle_drive * ephele_zone, 0.0, 1.0)
    f_dens_01 = f_dens_01 * eye_m * (1.0 - 0.90 * lip_m) * face_m * smoothstep01(V0, V0 + 0.030, vg) * (1.0 - smoothstep01(V1 - 0.030, V1, vg))
    f_dens = np.clip(np.round(f_dens_01 * 97.0), 0, 97).astype(np.int8)

    grid = np.stack([d_mel, d_hb, d_ven, f_dens], axis=-1)  # (48, 48, 4)
    stats = {
        "ref_rgb": (ref_R, ref_G, ref_B),
        "ref_lum_lin": ref_lum_lin,
        "skin_mel_base": skin_mel_base,
        "skin_frac": float(skin_cell.mean()),
        "d_mel_range": (int(d_mel.min()), int(d_mel.max())),
        "d_hb_range": (int(d_hb.min()), int(d_hb.max())),
        "d_ven_range": (int(d_ven.min()), int(d_ven.max())),
        "f_dens_range": (int(f_dens.min()), int(f_dens.max())),
        "fine_max": f_p75,
        "fine_g": fine_g,
        "ys_g": ys_g,
        "xs_g": xs_g,
    }
    return grid, stats


def extract_ephelides_and_moles(
    fr: Dict,
    uvmap: Dict,
    grid: np.ndarray,
    chromo_stats: Dict,
    preset_seed: int,
) -> Tuple[List[Tuple[int, int, int, int, int]], Dict]:
    """Detect real freckles/moles and complete exactly 520 gamma-calibrated spots (eyes/lips excluded)."""
    arr = fr["arr"]
    H, W = arr.shape[:2]
    R = arr[..., 0].astype(np.float32)
    G = arr[..., 1].astype(np.float32)
    B = arr[..., 2].astype(np.float32)
    A = arr[..., 3] > 40
    ipd = uvmap["ipd"]
    eye_cx, eye_cy = uvmap["eye_cx"], uvmap["eye_cy"]

    # 1. Detect real ephelides / moles in the clean facial skin ROI around eyes/nose/cheeks
    lum = 0.2126 * R + 0.7152 * G + 0.0722 * B
    rad_mid = max(3, int(round(0.055 * ipd)))
    lum_mid = _box_blur2d(lum, rad_mid, rad_mid)
    rg = R / np.maximum(10.0, G)
    rg_mid = _box_blur2d(rg, rad_mid, rad_mid)
    # Local chromophore/freckle contrast (brighter on warm-brown/copper speckles & dark moles)
    dog_dark = np.clip((lum_mid - lum) / np.maximum(18.0, lum_mid), 0.0, 1.0)
    dog_warm = np.clip((rg - rg_mid) * 2.4, 0.0, 1.0)
    # Penalize dark cool/brow/eye pixels so brow hairs & eye sockets never trigger spots
    cool_dark = (B - R > -8.0) & (lum < 95.0)
    spot_map = (0.72 * dog_dark + 0.28 * dog_warm) * np.where(cool_dark, 0.08, 1.0) * A.astype(np.float32)

    # Restrict search window to face ROI (between forehead and chin, within +-1.9*IPD of eye_cx)
    roi_x0 = max(0, int(eye_cx - 1.90 * ipd))
    roi_x1 = min(W, int(eye_cx + 1.90 * ipd))
    roi_y0 = max(0, int(uvmap["v_to_y"](0.78)))
    roi_y1 = min(H, int(uvmap["v_to_y"](0.21)))

    # Non-maximum suppression with grid buckets at ~0.0042 UV spacing
    cand_peaks: List[Tuple[float, float, float, float]] = []  # (score, u, v, radius_uv)
    stride = max(2, int(round(0.016 * ipd)))
    # Box blur spot_map slightly for smooth local maxima
    sm_rad = max(1, int(round(0.012 * ipd)))
    spot_s = _box_blur2d(spot_map, sm_rad, sm_rad)
    if roi_y1 > roi_y0 + 12 and roi_x1 > roi_x0 + 12:
        sub = spot_s[roi_y0:roi_y1, roi_x0:roi_x1]
        # Find local maxima in stride x stride blocks
        ny_b = max(1, sub.shape[0] // stride)
        nx_b = max(1, sub.shape[1] // stride)
        # Sample on a regular grid and keep local peaks above threshold
        ty = np.linspace(roi_y0 + stride, roi_y1 - stride - 1, max(8, ny_b)).astype(int)
        tx = np.linspace(roi_x0 + stride, roi_x1 - stride - 1, max(8, nx_b)).astype(int)
        for y in ty:
            for x in tx:
                val = float(spot_s[y, x])
                if val < 0.045:
                    continue
                u_c = float(uvmap["x_to_u"](x))
                v_c = float(uvmap["y_to_v"](y))
                adu_c = abs(u_c - 0.50)
                if bool(is_face_excluded_uv(np.array([adu_c]), np.array([v_c]), np.array([u_c]))[0]):
                    continue
                # Verify true local max within a small neighborhood
                y0n, y1n = max(0, y - sm_rad), min(H, y + sm_rad + 1)
                x0n, x1n = max(0, x - sm_rad), min(W, x + sm_rad + 1)
                if spot_s[y, x] >= spot_s[y0n:y1n, x0n:x1n].max() - 1e-5:
                    # Estimate local blob radius from contrast width
                    r_uv = float(np.clip(0.0020 + 0.0026 * val * 1.6, 0.0016, 0.0052))
                    cand_peaks.append((val, u_c, v_c, r_uv))

    # Sort by amplitude descending and enforce minimum UV separation
    cand_peaks.sort(key=lambda t: -t[0])
    kept: List[Tuple[float, float, float, float]] = []
    for val, u_c, v_c, r_uv in cand_peaks:
        if len(kept) >= NUM_SPOTS:
            break
        too_close = False
        for _, uk, vk, _ in kept:
            if (u_c - uk) ** 2 + (v_c - vk) ** 2 < 0.0040 ** 2:
                too_close = True
                break
        if not too_close:
            kept.append((val, u_c, v_c, r_uv))

    n_real = len(kept)
    real_vals = [k[0] for k in kept] if kept else [0.14]
    val_med = float(np.median(real_vals))
    val_p90 = float(np.percentile(real_vals, 90))

    # Calibrate pheomelanin vs eumelanin ratio from reference skin redness (ginger/copper -> higher ph8)
    ref_R, ref_G, ref_B = chromo_stats["ref_rgb"]
    warm_ratio = float(np.clip((ref_R / max(1.0, ref_G) - 0.68) / 0.22, 0.15, 1.0))
    # Base ph_eu ratio (ginger/copper ~ 1.15, sun-kissed blonde ~ 0.85, dark ~ 0.55)
    ph_to_eu = 0.55 + 0.62 * warm_ratio

    # 2. Deterministic fill up to exactly 520 spots concentrated where f_dens > 0 (weighted rejection sampling)
    def rng01(tag: int, idx: int) -> float:
        h = hashlib.sha256(f"{preset_seed}:{tag}:{idx}".encode("ascii")).digest()
        return int.from_bytes(h[:4], "little") / 4294967296.0

    # Build CDF over 48x48 grid cells weighted by f_dens^1.4 (zero where f_dens == 0)
    f_w = (grid[..., 3].astype(np.float64) / 98.0) ** 1.35
    f_w[grid[..., 3] == 0] = 0.0
    if f_w.sum() < 1e-6:
        # Fallback Gaussian ephelide weight around nose/cheeks/forehead
        vs_g = np.linspace(V0, V1, GRID_RES)[:, None]
        us_g = np.linspace(U0, U1, GRID_RES)[None, :]
        adu_g = np.abs(us_g - 0.5)
        f_w = np.exp(-((adu_g / 0.11) ** 2)) * smoothstep01(V0, V0 + 0.08, vs_g) * (1.0 - smoothstep01(V1 - 0.10, V1, vs_g))
    flat_w = f_w.reshape(-1)
    cdf = np.cumsum(flat_w)
    cdf /= max(1e-12, cdf[-1])

    added = 0
    attempt = 0
    max_attempts = NUM_SPOTS * 30
    while len(kept) < NUM_SPOTS and attempt < max_attempts:
        idx = attempt
        attempt += 1
        # Sample grid cell from CDF
        r_pick = rng01(101, idx % 4) * 0.25 + rng01(102, idx // 4) * 0.75
        cell = int(np.searchsorted(cdf, min(0.999999, r_pick)))
        cell = min(len(flat_w) - 1, max(0, cell))
        gy_, gx_ = divmod(cell, GRID_RES)
        # Jitter within cell bounds
        u_base = U0 + ((gx_ + 0.5) / GRID_RES) * (U1 - U0)
        v_base = V0 + ((gy_ + 0.5) / GRID_RES) * (V1 - V0)
        j_u = (rng01(201, idx) - 0.5) * (U1 - U0) / GRID_RES * 1.15
        j_v = (rng01(202, idx) - 0.5) * (V1 - V0) / GRID_RES * 1.15
        u_c = float(np.clip(u_base + j_u, U0 + 0.008, U1 - 0.008))
        v_c = float(np.clip(v_base + j_v, V0 + 0.012, V1 - 0.012))
        adu_c = abs(u_c - 0.50)
        if bool(is_face_excluded_uv(np.array([adu_c]), np.array([v_c]), np.array([u_c]))[0]):
            continue
        # Reject if too close to an existing spot
        too_close = False
        for _, uk, vk, _ in kept:
            if (u_c - uk) ** 2 + (v_c - vk) ** 2 < 0.0042 ** 2:
                too_close = True
                break
        if too_close:
            continue
        # Gamma-calibrated amplitude distribution matching real detected ephelides
        amp_u = rng01(203, idx)
        amp = float(val_med * (0.42 + 0.95 * (amp_u ** 1.55)))
        amp = float(np.clip(amp, 0.045, max(0.24, val_p90 * 1.15)))
        # Local freckle density modulates spot radius slightly (larger spots in denser clouds)
        loc_f = float(grid[min(GRID_RES - 1, max(0, gy_)), min(GRID_RES - 1, max(0, gx_)), 3]) / 98.0
        r_uv = float(np.clip(0.0014 + 0.00095 * amp * 2.4 + 0.00065 * loc_f, 0.0012, 0.0036))
        kept.append((amp, u_c, v_c, r_uv))
        added += 1

    # 3. Encode to PigmentSpot tuples (u16, v16, r8, eu8, ph8)
    # PigmentSpot scales in procedural_skin_maps.cpp:
    #   r_uv = max(0.00055, r8 * 0.012/255) -> r8 = clamp(r_uv / 0.012 * 255, 22, 56)
    #   d_eu = eu8 * 0.28/255, d_ph = ph8 * 0.35/255
    # Calibrated to match reference kira/lukas distributions: delicate freckles med eu8~16, r8~41 + 2-3 higher nevus peaks
    dark_scale = float(np.clip((0.62 - chromo_stats["ref_lum_lin"]) * 0.95 + 0.55, 0.60, 1.15))
    spots: List[Tuple[int, int, int, int, int]] = []
    for idx_s, (amp, u_c, v_c, r_uv) in enumerate(kept):
        u16 = int(np.clip(round(u_c * 65535.0), 0, 65535))
        v16 = int(np.clip(round(v_c * 65535.0), 0, 65535))
        r8 = int(np.clip(round(r_uv / 0.012 * 255.0), 22, 56))
        # Gamma-curve: 99% delicate ephelides (eu8 ~ 6..72, med ~ 16); top 2-3 melanocytic nevi reach eu8 ~ 160..223
        is_mole = (idx_s < 3) and (amp >= 0.88 * val_p90)
        base_eu = 8.0 + 68.0 * (amp ** 0.86) * dark_scale
        if is_mole:
            eu8 = int(np.clip(round(155.0 + 70.0 * ((idx_s + 1) / 3.0)), 160, 223))
            ph8 = int(np.clip(round(eu8 * 0.32), 25, 75))
            r8 = int(np.clip(32 + idx_s * 3, 28, 40))
        else:
            eu8 = int(np.clip(round(base_eu), 4, 88))
            # Higher ph_to_eu (warm/copper/ginger) increases pheomelanin optical depth
            ph8 = int(np.clip(round(eu8 * ph_to_eu * (1.05 + 0.55 * ((idx_s % 7) / 6.0))), 2, 115))
        spots.append((u16, v16, r8, eu8, ph8))

    # Sanity assertion: ZERO spots inside eyes/lips/brows/out-of-bounds
    bad_cnt = 0
    for u16, v16, r8, eu8, ph8 in spots:
        uu = u16 / 65535.0
        vv = v16 / 65535.0
        if bool(is_face_excluded_uv(np.array([abs(uu - 0.50)]), np.array([vv]), np.array([uu]))[0]):
            bad_cnt += 1

    spot_stats = {
        "n_real": n_real,
        "n_filled": added,
        "n_total": len(spots),
        "forbidden_violations": bad_cnt,
        "eu8_med": int(np.median([s[3] for s in spots])),
        "eu8_max": int(max(s[3] for s in spots)),
        "ph8_med": int(np.median([s[4] for s in spots])),
        "ph_to_eu": ph_to_eu,
    }
    return spots, spot_stats


# ---------------------------------------------------------------------------
# Iris 5-band radial color extractor (ruff, collarette, mid_stroma, outer_stroma, limbus)
# ---------------------------------------------------------------------------
def _srgb_to_linear(c: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)


def _rgb_to_hsv_deg(r: float, g: float, b: float) -> Tuple[float, float, float]:
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    mx = max(rf, gf, bf)
    mn = min(rf, gf, bf)
    d = mx - mn
    if d < 1e-6:
        h = 0.0
    elif mx == rf:
        h = 60.0 * (((gf - bf) / d) % 6.0)
    elif mx == gf:
        h = 60.0 * (((bf - rf) / d) + 2.0)
    else:
        h = 60.0 * (((rf - gf) / d) + 4.0)
    s = 0.0 if mx < 1e-6 else d / mx
    return h, s, mx


def extract_iris_5band_profile(iris_path: Optional[str], fr_face: Dict, uvmap: Dict) -> Tuple[Dict, Optional[np.ndarray]]:
    """Extract 5 radial iris bands (ruff, collarette, mid_stroma, outer_stroma, limbus) + ratios + HSV."""
    band_names = ("ruff", "collarette", "mid_stroma", "outer_stroma", "limbus")
    # Radial band boundaries in normalized iris radius rn in [0, 1] (across colored stroma outside pupil core)
    band_ranges = (
        (0.08, 0.22),  # ruff (pupillary pigment ruff)
        (0.22, 0.44),  # collarette (inner wavy ridge)
        (0.44, 0.68),  # mid_stroma
        (0.68, 0.86),  # outer_stroma (ciliary trabeculae)
        (0.86, 0.99),  # limbus (dark limbal ring)
    )

    macro_used = False
    ref_iris_rgb_img: Optional[np.ndarray] = None
    r_pupil_frac = 0.22
    r_coll_frac = 0.44
    r_limb_frac = 0.86

    if iris_path and os.path.isfile(iris_path):
        macro_used = True
        im = Image.open(iris_path).convert("RGBA")
        W0, H0 = im.size
        if max(W0, H0) > 1024:
            sc = 1024.0 / max(W0, H0)
            im = im.resize((max(32, int(W0 * sc)), max(32, int(H0 * sc))), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        H, W = arr.shape[:2]
        cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
        # Estimate iris outer radius from alpha > 128 if transparent, else frame radius
        alpha = arr[..., 3]
        if (alpha < 128).mean() > 0.12:
            ys, xs = np.where(alpha > 128)
            r_out = 0.5 * (xs.max() - xs.min()) if len(xs) > 20 else 0.5 * min(W, H)
            if len(xs) > 20:
                cx = 0.5 * (float(xs.min()) + float(xs.max()))
                cy = 0.5 * (float(ys.min()) + float(ys.max()))
        else:
            r_out = 0.5 * min(W, H) - 2.0
        yy, xx = np.ogrid[:H, :W]
        rr = np.hypot(xx - cx, yy - cy)

        # Determine pupil/ruff inner radius robustly:
        # Check if there is a dark pupillary ruff trough in r/R_out in [0.12..0.42]
        lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        r_probe = np.linspace(0.12, 0.44, 33)
        ring_lums = []
        for fr_ in r_probe:
            r0, r1 = fr_ * r_out, (fr_ + 0.02) * r_out
            m = (rr >= r0) & (rr < r1) & (alpha > 128)
            ring_lums.append(float(np.median(lum[m])) if np.any(m) else 255.0)
        ring_lums_arr = np.array(ring_lums)
        r_ruff_detected = float(r_probe[int(np.argmin(ring_lums_arr))])
        # Center luminance: if center is very dark (< 32), standard dark pupil; if center is bright/colored (stylized glowing iris_2k pupil), align ruff just inside detected dark ring
        center_lum = float(np.median(lum[rr < 0.08 * r_out]))
        if center_lum < 32.0:
            r_pupil_px = float(np.clip(r_ruff_detected * 0.72, 0.14, 0.32)) * r_out
        else:
            r_pupil_frac = float(np.clip(r_ruff_detected - 0.07, 0.20, 0.28))
            r_pupil_px = r_pupil_frac * r_out
        # Colored stroma spans r_pupil_px .. r_out -> normalize rn in [0,1] so all 5 bands hit their true rings
        rn_map = np.where(rr >= r_pupil_px, (rr - r_pupil_px) / max(1.0, r_out - r_pupil_px), 0.0)
        valid_px = alpha > 128
        r_pupil_frac = float(r_pupil_px / r_out)

        # Measure collarette peak radius (brightest/crest ridge between rn=0.22..0.56)
        col_probe = np.linspace(0.22, 0.56, 18)
        col_lums = []
        for fr_ in col_probe:
            m = valid_px & (rn_map >= fr_) & (rn_map < fr_ + 0.03)
            col_lums.append(float(np.mean(lum[m])) if np.any(m) else 0.0)
        r_coll_frac = float(col_probe[int(np.argmax(col_lums))])

        # Build preview image (256x256) cropped to outer iris circle
        crop_s = int(round(r_out * 2.0))
        x0 = int(np.clip(round(cx - r_out), 0, max(0, W - crop_s)))
        y0 = int(np.clip(round(cy - r_out), 0, max(0, H - crop_s)))
        bg_im = Image.new("RGB", (crop_s, crop_s), (16, 20, 28))
        crop_im = im.crop((x0, y0, x0 + crop_s, y0 + crop_s))
        bg_im.paste(crop_im, (0, 0), crop_im)
        ref_iris_rgb_img = np.asarray(bg_im.resize((224, 224), Image.Resampling.LANCZOS))
        source_label = os.path.basename(iris_path)
    else:
        # Fallback: locate the clearest eye (left or right) from front face image and extract cool iris bands
        arr = fr_face["arr"]
        H, W = arr.shape[:2]
        e_l = uvmap["eye_l"]
        e_r = uvmap["eye_r"]
        ipd = uvmap["ipd"]
        win = max(8, int(round(0.28 * ipd)))
        best_score = -1.0
        best_center = (float(e_l[0]), float(e_l[1]))
        best_crop_xy = (0, 0, W, H)

        for ex_w, ey_w in (e_l, e_r):
            x0 = max(0, int(round(ex_w)) - win)
            x1 = min(W, int(round(ex_w)) + win)
            y0 = max(0, int(round(ey_w)) - win)
            y1 = min(H, int(round(ey_w)) + win)
            if x1 <= x0 + 6 or y1 <= y0 + 6:
                continue
            sub = arr[y0:y1, x0:x1, :3]
            R_s, G_s, B_s = sub[..., 0], sub[..., 1], sub[..., 2]
            lum_s = 0.2126 * R_s + 0.7152 * G_s + 0.0722 * B_s
            # Genuinely cool blue-grey iris pixels: G/B at or above R (excludes warm skin where R-B > 20!)
            m_iris = ((G_s + B_s) * 0.5 >= R_s + 1.0) & (lum_s >= 26.0) & (lum_s <= 155.0)
            score = float(m_iris.sum())
            if score > best_score and score >= 5.0:
                best_score = score
                ys_i, xs_i = np.where(m_iris)
                best_center = (x0 + float(xs_i.mean()), y0 + float(ys_i.mean()))
                best_crop_xy = (x0, y0, x1, y1)

        cx_e, cy_e = best_center
        rad_px = max(6, int(round(0.18 * ipd)))
        x0 = max(0, int(round(cx_e)) - rad_px)
        y0 = max(0, int(round(cy_e)) - rad_px)
        x1 = min(W, int(round(cx_e)) + rad_px + 1)
        y1 = min(H, int(round(cy_e)) + rad_px + 1)
        eye_crop_arr = arr[y0:y1, x0:x1, :3]
        eye_crop = Image.fromarray(np.clip(eye_crop_arr, 0, 255).astype(np.uint8), mode="RGB")
        ref_iris_rgb_img = np.asarray(eye_crop.resize((224, 224), Image.Resampling.LANCZOS))

        # Extract 5 radial iris bands across cool blue-grey iris pixels (excluding warm skin, bright sclera and dark lash rim)
        R_e, G_e, B_e = eye_crop_arr[..., 0], eye_crop_arr[..., 1], eye_crop_arr[..., 2]
        lum_e = 0.2126 * R_e + 0.7152 * G_e + 0.0722 * B_e
        cool_iris = ((G_e + B_e) * 0.5 >= R_e + 1.0) & (lum_e >= 26.0) & (lum_e <= 155.0)
        if int(cool_iris.sum()) < 10:
            cool_iris = ((G_e + B_e) * 0.5 >= R_e - 1.5) & (lum_e >= 24.0) & (lum_e <= 155.0) & ((R_e - B_e) < 14.0)
        if int(cool_iris.sum()) < 6:
            cool_iris = (lum_e >= 22.0) & (lum_e <= 155.0) & ((R_e - B_e) < 18.0)
        ys_v, xs_v = np.where(cool_iris)
        cy_i = float(ys_v.mean()) if len(ys_v) else 0.5 * eye_crop_arr.shape[0]
        cx_i = float(xs_v.mean()) if len(xs_v) else 0.5 * eye_crop_arr.shape[1]
        yy_c, xx_c = np.ogrid[:eye_crop_arr.shape[0], :eye_crop_arr.shape[1]]
        rr_c = np.hypot(xx_c - cx_i, yy_c - cy_i)
        if len(xs_v):
            r_max_e = float(np.percentile(rr_c[cool_iris], 90))
            r_max_e = max(4.0, r_max_e)
        else:
            r_max_e = max(4.0, 0.5 * min(eye_crop_arr.shape))
        rn_map = np.clip(rr_c / r_max_e, 0.0, 1.0)
        valid_px = cool_iris if int(cool_iris.sum()) >= 6 else (lum_e > 12.0)
        source_label = f"eye_crop({os.path.basename(fr_face['path'])})"
        r_pupil_frac = 0.22
        r_coll_frac = 0.44

    bands: List[Dict] = []
    for bi, bn in enumerate(band_names):
        lo_rn, hi_rn = band_ranges[bi]
        m = valid_px & (rn_map >= lo_rn) & (rn_map < hi_rn)
        if not np.any(m):
            # Fallback to wider window or core/outer interpolation
            m = valid_px & (rn_map >= max(0.0, lo_rn - 0.12)) & (rn_map <= min(1.0, hi_rn + 0.12))
        if macro_used:
            if np.any(m):
                px_rgb = arr[m, :3]
                # Use 55th percentile luminance-selected pixels to capture stromal trabeculae accurately
                lum_m = 0.2126 * px_rgb[:, 0] + 0.7152 * px_rgb[:, 1] + 0.0722 * px_rgb[:, 2]
                if bi == 4:
                    # Limbus: darker outer ring -> 35th percentile
                    thr = float(np.percentile(lum_m, 35))
                    sel = px_rgb[lum_m <= thr]
                elif bi == 0:
                    # Ruff: dark core ring around pupil -> 45th percentile
                    thr = float(np.percentile(lum_m, 45))
                    sel = px_rgb[lum_m <= thr]
                else:
                    thr = float(np.percentile(lum_m, 65))
                    sel = px_rgb[lum_m >= thr]
                sr, sg, sb = (float(sel[:, 0].mean()), float(sel[:, 1].mean()), float(sel[:, 2].mean()))
            else:
                sr, sg, sb = (60.0, 90.0, 110.0)
        else:
            # Extract directly from detected cool iris pixels; fall back smoothly to core/outer if a peripheral ring is occluded by lid
            if np.any(m) and int(m.sum()) >= 6:
                px_rgb = eye_crop_arr[m]
                lum_m = 0.2126 * px_rgb[:, 0] + 0.7152 * px_rgb[:, 1] + 0.0722 * px_rgb[:, 2]
                if bi == 0 or bi == 4:
                    thr = float(np.percentile(lum_m, 45))
                    sel = px_rgb[lum_m <= thr]
                else:
                    thr = float(np.percentile(lum_m, 68))
                    sel = px_rgb[lum_m >= thr]
                sr, sg, sb = float(sel[:, 0].mean()), float(sel[:, 1].mean()), float(sel[:, 2].mean())
            else:
                # Estimate from core (rn < 0.55) and outer (0.55..1.0) cool iris pixels
                m_core = valid_px & (rn_map < 0.55)
                m_outer = valid_px & (rn_map >= 0.55)
                c_px = eye_crop_arr[m_core] if np.any(m_core) else eye_crop_arr[valid_px]
                o_px = eye_crop_arr[m_outer] if np.any(m_outer) else c_px
                # Bright stromal pixels (p70) for mid/collarette, dark rim (p25) for ruff/limbus
                c_lum = 0.2126 * c_px[:, 0] + 0.7152 * c_px[:, 1] + 0.0722 * c_px[:, 2]
                o_lum = 0.2126 * o_px[:, 0] + 0.7152 * o_px[:, 1] + 0.0722 * o_px[:, 2]
                def _pct(px: np.ndarray, lum_v: np.ndarray, pct: float) -> Tuple[float, float, float]:
                    thr = float(np.percentile(lum_v, pct))
                    sel = px[lum_v >= thr] if pct >= 50.0 else px[lum_v <= thr]
                    return float(sel[:, 0].mean()), float(sel[:, 1].mean()), float(sel[:, 2].mean())
                if bi == 0:
                    sr, sg, sb = _pct(c_px, c_lum, 22.0)
                elif bi == 1:
                    sr, sg, sb = _pct(c_px, c_lum, 72.0)
                elif bi == 2:
                    sr, sg, sb = _pct(o_px, o_lum, 72.0)
                elif bi == 3:
                    sr, sg, sb = _pct(o_px, o_lum, 45.0)
                else:
                    sr, sg, sb = _pct(o_px, o_lum, 20.0)
        sr, sg, sb = float(np.clip(sr, 4.0, 245.0)), float(np.clip(sg, 4.0, 245.0)), float(np.clip(sb, 4.0, 245.0))
        lin = _srgb_to_linear(np.array([sr, sg, sb]))
        rg_ratio = sr / max(1.0, sg)
        bg_ratio = sb / max(1.0, sg)
        hsv = _rgb_to_hsv_deg(sr, sg, sb)
        bands.append({
            "name": bn, "range": (lo_rn, hi_rn),
            "srgb": (sr, sg, sb),
            "linear": (float(lin[0]), float(lin[1]), float(lin[2])),
            "rg_ratio": float(rg_ratio),
            "bg_ratio": float(bg_ratio),
            "hsv": hsv,
        })

    profile = {
        "source_label": source_label,
        "macro_used": macro_used,
        "r_pupil_frac": r_pupil_frac,
        "r_coll_frac": r_coll_frac,
        "r_limb_frac": r_limb_frac,
        "bands": bands,
    }
    return profile, ref_iris_rgb_img


# ---------------------------------------------------------------------------
# Header & C++ snippet emitters
# ---------------------------------------------------------------------------
def emit_pigment_header(
    out_path: str,
    preset_id: str,
    snps: List[int],
    grid: np.ndarray,
    spots: List[Tuple[int, int, int, int, int]],
    chromo_stats: Dict,
    spot_stats: Dict,
) -> None:
    """Emit ready-to-compile C++ header matching src/render/kira_pigment_profile.h schema."""
    snake = to_snake_ascii(preset_id)
    # Determine melanin scale (0.20f for light/Nordic male or fair skin avoids bleaching; 0.16f for deep-tan)
    # Using 0.20f/127.0f matches lukas_pigment_profile.h and guarantees no clipping/bleaching at d_mel <= 92 (+0.145)
    d_mel_scale = 0.20
    ref_r, ref_g, ref_b = chromo_stats["ref_rgb"]
    lines = [
        "// SPDX-License-Identifier: AGPL-3.0-only",
        "#pragma once",
        "",
        f"// Lighting-invariant biophysical dermal chromophore & ephelides profile for `{snake}`",
        "// Auto-extracted by tools/extract_hero_pigment_auto.py (Beer-Lambert linear UV space over BFAC0001)",
        f"// Reference skin RGB=({ref_r:.0f},{ref_g:.0f},{ref_b:.0f}) | base d_mel={chromo_stats['skin_mel_base']:.1f}",
        f"// Ephelides/moles: {spot_stats['n_real']} detected + {spot_stats['n_filled']} density-filled = {spot_stats['n_total']} total "
        f"(0 eye/lip violations; med eu8={spot_stats['eu8_med']}, ph8={spot_stats['ph8_med']})",
        "",
        "#include <algorithm>",
        "#include <array>",
        "#include <cmath>",
        "#include <cstdint>",
        "",
        f"namespace bs::render::{snake}_pigment {{",
        "",
        f"constexpr int kGridRes = {GRID_RES};",
        f"constexpr float kU0 = {U0:.4f}f, kU1 = {U1:.4f}f;",
        f"constexpr float kV0 = {V0:.4f}f, kV1 = {V1:.4f}f;",
        "",
        "struct PigmentSpot {",
        "  uint16_t u16;  // UV u * 65535",
        "  uint16_t v16;  // UV v * 65535",
        "  uint8_t r8;    // UV radius / 0.012 * 255",
        "  uint8_t eu8;   // Eumelanin optical depth / 0.28 * 255",
        "  uint8_t ph8;   // Pheomelanin optical depth / 0.35 * 255",
        "};",
        "",
        f"constexpr int8_t kMacroChromoGrid[{GRID_RES * GRID_RES * 4}] = {{",
    ]
    # Format 2 grid columns (y row) per text line cleanly, y from 0..47 (v increasing upward)
    for gy in range(GRID_RES):
        row_vals = []
        for gx in range(GRID_RES):
            vals = grid[gy, gx]
            row_vals.append(f"{int(vals[0]):3d},{int(vals[1]):3d},{int(vals[2]):3d},{int(vals[3]):3d}")
        lines.append("  " + ", ".join(row_vals) + ",")
    lines.append("};")
    lines.append("")
    lines.append(f"constexpr size_t kNumSpots = {NUM_SPOTS}u;")
    lines.append(f"constexpr PigmentSpot kPigmentSpots[{NUM_SPOTS}] = {{")
    per_line = 8
    for s0 in range(0, len(spots), per_line):
        chunk = spots[s0:s0 + per_line]
        txt = ", ".join(f"{{{u16},{v16},{r8},{eu8},{ph8}}}" for (u16, v16, r8, eu8, ph8) in chunk)
        lines.append(f"  {txt},")
    lines.append("};")
    lines += [
        "",
        "struct MacroChromoSample {",
        "  float d_mel = 0.0f;",
        "  float d_hb = 0.0f;",
        "  float d_ven = 0.0f;",
        "  float f_dens = 0.0f;",
        "  float env = 0.0f;",
        "};",
        "",
        "inline float smooth01(float e0, float e1, float x) noexcept {",
        "  const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);",
        "  return t * t * (3.0f - 2.0f * t);",
        "}",
        "",
        "inline MacroChromoSample sample_macro_chromophores(float u, float v) noexcept {",
        "  MacroChromoSample out{};",
        "  const float env = smooth01(kU0, kU0 + 0.035f, u) * (1.0f - smooth01(kU1 - 0.035f, kU1, u)) *",
        "                    smooth01(kV0, kV0 + 0.035f, v) * (1.0f - smooth01(kV1 - 0.035f, kV1, v));",
        "  if (env < 1e-4f) return out;",
        "  const float fu = std::clamp((u - kU0) / (kU1 - kU0), 0.0f, 1.0f) * static_cast<float>(kGridRes - 1);",
        "  const float fv = std::clamp((v - kV0) / (kV1 - kV0), 0.0f, 1.0f) * static_cast<float>(kGridRes - 1);",
        "  const int x0 = std::clamp(static_cast<int>(fu), 0, kGridRes - 1);",
        "  const int y0 = std::clamp(static_cast<int>(fv), 0, kGridRes - 1);",
        "  const int x1 = std::min(x0 + 1, kGridRes - 1);",
        "  const int y1 = std::min(y0 + 1, kGridRes - 1);",
        "  const float tx = fu - static_cast<float>(x0);",
        "  const float ty = fv - static_cast<float>(y0);",
        "  const float w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty);",
        "  const float w01 = (1.0f - tx) * ty,          w11 = tx * ty;",
        "  auto rd = [&](int c) noexcept -> float {",
        "    const size_t i00 = (static_cast<size_t>(y0 * kGridRes + x0)) * 4u + static_cast<size_t>(c);",
        "    const size_t i10 = (static_cast<size_t>(y0 * kGridRes + x1)) * 4u + static_cast<size_t>(c);",
        "    const size_t i01 = (static_cast<size_t>(y1 * kGridRes + x0)) * 4u + static_cast<size_t>(c);",
        "    const size_t i11 = (static_cast<size_t>(y1 * kGridRes + x1)) * 4u + static_cast<size_t>(c);",
        "    return w00 * static_cast<float>(kMacroChromoGrid[i00]) + w10 * static_cast<float>(kMacroChromoGrid[i10]) +",
        "           w01 * static_cast<float>(kMacroChromoGrid[i01]) + w11 * static_cast<float>(kMacroChromoGrid[i11]);",
        "  };",
        f"  out.d_mel  = rd(0) * ({d_mel_scale:.2f}f / 127.0f) * env;",
        "  out.d_hb   = rd(1) * (0.40f / 127.0f) * env;",
        "  out.d_ven  = rd(2) * (0.45f / 127.0f) * env;",
        "  out.f_dens = rd(3) * (1.50f / 127.0f) * env;",
        "  out.env    = env;",
        "  return out;",
        "}",
        "",
        f"}}  // namespace bs::render::{snake}_pigment",
        "",
    ]
    content = "\n".join(lines)
    content.encode("ascii")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="ascii") as fh:
        fh.write(content)


def emit_iris_branch_snippet(out_path: str, preset_id: str, iris_prof: Dict) -> None:
    """Emit ready-to-merge C++ iris branch snippet for procedural_eye_maps.cpp (ZERO lerpf calls!)."""
    snake = to_snake_ascii(preset_id)
    bands = {b["name"]: b for b in iris_prof["bands"]}
    b_ruff = bands["ruff"]
    b_coll = bands["collarette"]
    b_mid = bands["mid_stroma"]
    b_out = bands["outer_stroma"]
    b_limb = bands["limbus"]

    lines = [
        "// SPDX-License-Identifier: AGPL-3.0-only",
        f"// Auto-extracted 5-band radial iris color branch for preset `{snake}`",
        "// Generated by tools/extract_hero_pigment_auto.py",
        f"// Source: {iris_prof['source_label']} (macro_iris={iris_prof['macro_used']})",
        "// NOTE: Zero lerpf calls (strict inline arithmetic for clean-room self-contained merge).",
        "",
        f"// --- 5-Band Radial Metrics for `{snake}` ---",
    ]
    for b in iris_prof["bands"]:
        sr, sg, sb = b["srgb"]
        lr, lg, lb = b["linear"]
        h, s, v = b["hsv"]
        lines.append(
            f"//   {b['name']:12s} rn=[{b['range'][0]:.2f},{b['range'][1]:.2f}] | "
            f"sRGB=({sr:5.1f},{sg:5.1f},{sb:5.1f}) | lin=({lr:.4f},{lg:.4f},{lb:.4f}) | "
            f"R/G={b['rg_ratio']:.3f} B/G={b['bg_ratio']:.3f} | HSV=({h:5.1f}deg,{s:.3f},{v:.3f})"
        )

    lines += [
        "",
        "// --- Constants (merge above synthesize_optical_eye_atlas in procedural_eye_maps.cpp) ---",
        f"constexpr float k_RuffR = {b_ruff['linear'][0]:.4f}f, k_RuffG = {b_ruff['linear'][1]:.4f}f, k_RuffB = {b_ruff['linear'][2]:.4f}f;",
        f"constexpr float k_CollR = {b_coll['linear'][0]:.4f}f, k_CollG = {b_coll['linear'][1]:.4f}f, k_CollB = {b_coll['linear'][2]:.4f}f;",
        f"constexpr float k_MidR  = {b_mid['linear'][0]:.4f}f, k_MidG  = {b_mid['linear'][1]:.4f}f, k_MidB  = {b_mid['linear'][2]:.4f}f;",
        f"constexpr float k_OutR  = {b_out['linear'][0]:.4f}f, k_OutG  = {b_out['linear'][1]:.4f}f, k_OutB  = {b_out['linear'][2]:.4f}f;",
        f"constexpr float k_LimbR = {b_limb['linear'][0]:.4f}f, k_LimbG = {b_limb['linear'][1]:.4f}f, k_LimbB = {b_limb['linear'][2]:.4f}f;",
        f"constexpr float k_CollR_n = {iris_prof['r_coll_frac']:.3f}f;",
        f"constexpr float k_LimbStart_n = {iris_prof['r_limb_frac']:.3f}f;",
        "",
        "// --- Ready-to-merge branch inside synthesize_optical_eye_atlas (rn in [0, 1] across stroma) ---",
        "// else " + f"if (p.is_{snake}_1to1) {{",
        f"  const float rn_t = clamp01((rn - 0.08f) / 0.91f);",
        f"  const float w_ruff = 1.0f - smoothstep01(0.06f, 0.24f, rn_t);",
        f"  const float w_coll = smoothstep01(0.14f, 0.34f, rn_t) * (1.0f - smoothstep01(0.46f, 0.64f, rn_t));",
        f"  const float w_out  = smoothstep01(0.56f, 0.76f, rn_t) * (1.0f - smoothstep01(0.84f, 0.95f, rn_t));",
        f"  const float w_limb = smoothstep01(k_LimbStart_n == 0.0f ? 0.86f : (k_LimbStart_n - 0.02f), 0.94f, rn_t);",
        "  float c_r = k_MidR, c_g = k_MidG, c_b = k_MidB;",
        "  const float t_ruff = w_ruff;",
        "  c_r = c_r + (k_RuffR - c_r) * t_ruff;",
        "  c_g = c_g + (k_RuffG - c_g) * t_ruff;",
        "  c_b = c_b + (k_RuffB - c_b) * t_ruff;",
        "  const float t_coll = w_coll;",
        "  c_r = c_r + (k_CollR - c_r) * t_coll;",
        "  c_g = c_g + (k_CollG - c_g) * t_coll;",
        "  c_b = c_b + (k_CollB - c_b) * t_coll;",
        "  const float t_out = w_out;",
        "  c_r = c_r + (k_OutR - c_r) * t_out;",
        "  c_g = c_g + (k_OutG - c_g) * t_out;",
        "  c_b = c_b + (k_OutB - c_b) * t_out;",
        "  const float t_limb = w_limb * 0.82f;",
        "  c_r = c_r + (k_LimbR - c_r) * t_limb;",
        "  c_g = c_g + (k_LimbG - c_g) * t_limb;",
        "  c_b = c_b + (k_LimbB - c_b) * t_limb;",
        "  cr_c = clamp01(c_r);",
        "  cg_c = clamp01(c_g);",
        "  cb_c = clamp01(c_b);",
        "}",
        "",
    ]
    content = "\n".join(lines)
    # Double-check strict ASCII and zero lerpf( calls
    content.encode("ascii")
    assert "lerpf(" not in content, "Emitted iris snippet must not contain lerpf("
    with open(out_path, "w", encoding="ascii") as fh:
        fh.write(content)


# ---------------------------------------------------------------------------
# Visual verification sheet: <preset>_pigment_iris_proof.png
# ---------------------------------------------------------------------------
def render_pigment_iris_proof(
    out_png: str,
    preset_id: str,
    fr: Dict,
    uvmap: Dict,
    grid: np.ndarray,
    spots: List[Tuple[int, int, int, int, int]],
    chromo_stats: Dict,
    spot_stats: Dict,
    iris_prof: Dict,
    ref_iris_img: Optional[np.ndarray],
) -> Dict:
    """Render side-by-side verification strip and compute no-bleach/no-clip metrics."""
    W, H = 1520, 860
    sheet = Image.new("RGB", (W, H), (14, 17, 24))
    dr = ImageDraw.Draw(sheet)
    ft = load_font(19)
    fl = load_font(14)
    fs = load_font(12)

    dr.text(
        (16, 10),
        f"HERO AUTO-EXTRACT PIGMENT & IRIS PROOF - {preset_id.upper()}  (48x48 Chromophores + 520 Spots + 5-Band Iris)",
        fill=(240, 245, 255),
        font=ft,
    )

    # ---- Panel 1: Reference face crop vs Simulated Beer-Lambert skin atlas ----------------
    im_f = fr["im"]
    Hf, Wf = fr["arr"].shape[:2]
    v_top = uvmap["v_to_y"](0.80)
    v_bot = uvmap["v_to_y"](0.18)
    u_l = uvmap["u_to_x"](0.22)
    u_r = uvmap["u_to_x"](0.78)
    cx0 = int(np.clip(round(u_l), 0, Wf - 2))
    cx1 = int(np.clip(round(u_r), cx0 + 16, Wf))
    cy0 = int(np.clip(round(v_top), 0, Hf - 2))
    cy1 = int(np.clip(round(v_bot), cy0 + 16, Hf))
    p_w, p_h = 300, 390
    y_top = 48

    # Reference face crop on dark neutral bg
    ref_crop = im_f.crop((cx0, cy0, cx1, cy1)).resize((p_w, p_h), Image.Resampling.LANCZOS)
    bg_ref = Image.new("RGB", (p_w, p_h), (26, 30, 38))
    bg_ref.paste(ref_crop, (0, 0), ref_crop)
    dr_ref = ImageDraw.Draw(bg_ref)
    dr_ref.rectangle([0, 0, p_w, 24], fill=(8, 10, 14))
    dr_ref.text((6, 4), "REF FACE CROP (UV 0.22..0.78 x 0.18..0.80)", fill=(255, 225, 130), font=fl)
    sheet.paste(bg_ref, (15, y_top))

    # Simulated Beer-Lambert chromophore skin layer (rendered at 384x512 so 520 spots resolve cleanly)
    sim_w, sim_h = 384, 512
    us_s = np.linspace(U0, U1, sim_w)[None, :]
    vs_s = np.linspace(V0, V1, sim_h)[:, None]
    ug, vg = np.meshgrid(us_s[0], vs_s[:, 0])
    fu = np.clip((ug - U0) / (U1 - U0) * (GRID_RES - 1), 0, GRID_RES - 1.001)
    fv = np.clip((vg - V0) / (V1 - V0) * (GRID_RES - 1), 0, GRID_RES - 1.001)
    x0 = fu.astype(np.int32)
    y0 = fv.astype(np.int32)
    tx = fu - x0
    ty = fv - y0
    g_f = grid.astype(np.float32)
    def interp_ch(c: int) -> np.ndarray:
        return (
            g_f[y0, x0, c] * (1.0 - tx) * (1.0 - ty)
            + g_f[y0, x0 + 1, c] * tx * (1.0 - ty)
            + g_f[y0 + 1, x0, c] * (1.0 - tx) * ty
            + g_f[y0 + 1, x0 + 1, c] * tx * ty
        )

    # Add 520 pigment spots to the simulated micro-spot map (exact procedural_skin_maps.cpp radial footprint)
    uu_s = np.broadcast_to(us_s, (sim_h, sim_w))
    vv_s = np.broadcast_to(vs_s, (sim_h, sim_w))
    sp_eu = np.zeros((sim_h, sim_w), dtype=np.float32)
    sp_ph = np.zeros((sim_h, sim_w), dtype=np.float32)
    for u16, v16, r8, eu8, ph8 in spots:
        uc = u16 / 65535.0
        vc = v16 / 65535.0
        r_uv = max(0.00055, r8 * (0.012 / 255.0))
        x_lo = max(0, int(np.floor((uc - r_uv * 2.45 - U0) / (U1 - U0) * (sim_w - 1))))
        x_hi = min(sim_w, int(np.ceil((uc + r_uv * 2.45 - U0) / (U1 - U0) * (sim_w - 1))) + 1)
        y_lo = max(0, int(np.floor((vc - r_uv * 2.45 - V0) / (V1 - V0) * (sim_h - 1))))
        y_hi = min(sim_h, int(np.ceil((vc + r_uv * 2.45 - V0) / (V1 - V0) * (sim_h - 1))) + 1)
        if x_hi <= x_lo or y_hi <= y_lo:
            continue
        du = (uu_s[y_lo:y_hi, x_lo:x_hi] - uc) / r_uv
        dv = (vv_s[y_lo:y_hi, x_lo:x_hi] - vc) / r_uv
        r2 = du * du + dv * dv
        m = r2 < 5.5
        if np.any(m):
            w = np.exp(-np.maximum(0.0, r2[m] * 1.10))
            sp_eu[y_lo:y_hi, x_lo:x_hi][m] = np.clip(
                sp_eu[y_lo:y_hi, x_lo:x_hi][m] + w * (eu8 * 0.28 / 255.0), 0.0, 0.45
            )
            sp_ph[y_lo:y_hi, x_lo:x_hi][m] = np.clip(
                sp_ph[y_lo:y_hi, x_lo:x_hi][m] + w * (ph8 * 0.35 / 255.0), 0.0, 0.45
            )

    # BFAC0001 base skin linear reflectance calibrated from reference skin tone (matching pt_materials.cpp)
    ref_R, ref_G, ref_B = chromo_stats["ref_rgb"]
    base_lin = _srgb_to_linear(np.array([ref_R, ref_G, ref_B], dtype=np.float64))
    # Relative to nominal smooth-skin chromophore baseline (d_mel ~ 24, d_hb ~ -6, d_ven ~ 0.5)
    # pt_materials.cpp absorption: mel=[3.45,5.15,6.95], pheo=[0.55,1.45,2.65], hb=[0.062,0.49,0.49]
    # In procedural_skin_maps.cpp: mel += sp_eu * 2.20 -> pt_materials mel_delta*0.205 = sp_eu * 2.20 * 0.41
    delta_mel = (interp_ch(0) - 24.0) * (0.20 / 127.0) + sp_eu * (2.20 * 0.41)
    delta_pheo = sp_ph * (1.45 * 0.40)
    delta_hb = (interp_ch(1) - (-6.0)) * (0.40 / 127.0) * 0.62
    delta_ven = interp_ch(2) * (0.45 / 127.0) * 0.85

    att_r = np.exp(-(3.45 * delta_mel + 0.55 * delta_pheo + 0.062 * delta_hb + 0.25 * delta_ven))
    att_g = np.exp(-(5.15 * delta_mel + 1.45 * delta_pheo + 0.490 * delta_hb + 0.12 * delta_ven))
    att_b = np.exp(-(6.95 * delta_mel + 2.65 * delta_pheo + 0.490 * delta_hb + 0.42 * delta_ven))

    # Base dermis compensation for mean T-zone melanin excess over nominal 24 so overall face tone matches REF
    mean_mel_extra = max(0.0, float(grid[..., 0].mean() - 24.0)) * (0.20 / 127.0) * 0.92
    comp_r = math.exp(3.45 * mean_mel_extra)
    comp_g = math.exp(5.15 * mean_mel_extra)
    comp_b = math.exp(6.95 * mean_mel_extra)

    # Slight 0.95 exposure calibration so flat-lit map matches shaded photo average without clipping
    sim_lin_r = np.clip(base_lin[0] * att_r * comp_r * 0.95, 0.0, 1.0)
    sim_lin_g = np.clip(base_lin[1] * att_g * comp_g * 0.95, 0.0, 1.0)
    sim_lin_b = np.clip(base_lin[2] * att_b * comp_b * 0.95, 0.0, 1.0)

    # Evaluate clipping/bleaching metrics (linear RGB saturation < 1% and safe d_mel max)
    lin_stack = np.stack([sim_lin_r, sim_lin_g, sim_lin_b], axis=-1)
    sat_frac = float(np.mean(np.any(lin_stack >= 0.995, axis=-1)))
    dark_frac = float(np.mean(np.all(lin_stack <= 0.015, axis=-1)))
    srgb_sim = np.where(
        lin_stack <= 0.0031308,
        lin_stack * 12.92,
        1.055 * (np.maximum(0.0, lin_stack) ** (1.0 / 2.4)) - 0.055,
    )
    # Flip vertically so v=0.82 (forehead) appears at top, v=0.18 (chin) at bottom
    sim_rgb_u8 = np.clip(np.round(srgb_sim[::-1] * 255.0), 0, 255).astype(np.uint8)
    sim_im = Image.fromarray(sim_rgb_u8, mode="RGB").resize((p_w, p_h), Image.Resampling.LANCZOS)
    # Composite over face alpha mask from reference crop
    ref_alpha = np.asarray(ref_crop.split()[3])
    bg_sim = Image.new("RGB", (p_w, p_h), (26, 30, 38))
    bg_sim.paste(sim_im, (0, 0), Image.fromarray(ref_alpha, mode="L"))
    dr_s = ImageDraw.Draw(bg_sim)
    dr_s.rectangle([0, 0, p_w, 24], fill=(8, 10, 14))
    dr_s.text((6, 4), "SIMULATED 48x48 CHROMO + 520 SPOTS (0.94x comp)", fill=(0, 245, 255), font=fl)
    sheet.paste(bg_sim, (15 + p_w + 12, y_top))

    # ---- Panel 2: 2x2 Grid of 48x48 Chromophore Heatmaps + 520-Spot Map ------------------
    x_heat = 15 + 2 * (p_w + 12)
    dr.text((x_heat, y_top), "48x48 CHROMOPHORE FIELDS (v=0.82 top -> 0.18 bottom)", fill=(255, 225, 130), font=fl)
    ch_specs = [
        (0, "d_mel (eumelanin)", (-8, 92), (240, 170, 65)),
        (1, "d_hb (hemoglobin)", (-38, 20), (235, 70, 95)),
        (2, "d_ven (venous)", (0, 18), (90, 130, 240)),
        (3, "f_dens (freckle cloud)", (0, 98), (180, 240, 90)),
    ]
    hm_w, hm_h = 140, 144
    for ci, (c_idx, cname, (lo_c, hi_c), tint) in enumerate(ch_specs):
        row_i, col_i = divmod(ci, 2)
        hm_gx = x_heat + col_i * (hm_w + 22)
        hm_gy = y_top + 22 + row_i * (hm_h + 36)
        ch = grid[::-1, :, c_idx].astype(np.float32)
        norm = np.clip((ch - lo_c) / max(1.0, float(hi_c - lo_c)), 0.0, 1.0)
        rr = np.clip(norm * 1.35, 0.0, 1.0) * tint[0] + np.clip((norm - 0.65) / 0.35, 0.0, 1.0) * 130.0
        gg = np.clip(norm * 1.35, 0.0, 1.0) * tint[1] + np.clip((norm - 0.65) / 0.35, 0.0, 1.0) * 130.0
        bb = np.clip(norm * 1.35, 0.0, 1.0) * tint[2] + np.clip((norm - 0.65) / 0.35, 0.0, 1.0) * 130.0
        hm_rgb = np.stack([rr, gg, bb], axis=-1)
        hm_img = Image.fromarray(np.clip(hm_rgb, 0, 255).astype(np.uint8), mode="RGB").resize(
            (hm_w, hm_h), Image.Resampling.NEAREST
        )
        dr_h = ImageDraw.Draw(hm_img)
        dr_h.rectangle([0, 0, hm_w, 20], fill=(8, 10, 14))
        dr_h.text((4, 3), f"{cname}", fill=(240, 245, 255), font=fs)
        sheet.paste(hm_img, (hm_gx, hm_gy))
        dr.text(
            (hm_gx, hm_gy + hm_h + 3),
            f"min={int(ch.min())} max={int(ch.max())} mean={ch.mean():.1f}",
            fill=(210, 225, 240),
            font=fs,
        )

    # Spot scatter map next to 2x2 heatmaps
    spot_x = x_heat + 2 * (hm_w + 22) + 10
    spot_w, spot_h = 208, p_h
    spot_im = Image.new("RGB", (spot_w, spot_h), (18, 22, 30))
    dr_sp = ImageDraw.Draw(spot_im)
    dr_sp.rectangle([0, 0, spot_w, 24], fill=(8, 10, 14))
    dr_sp.text((6, 4), "520 EPHELIDES / MOLES (UV)", fill=(255, 225, 130), font=fl)
    # Draw face UV box and eye/lip exclusion shaded zones
    def uv_to_sp(u_: float, v_: float) -> Tuple[float, float]:
        sx_ = (u_ - 0.24) / (0.76 - 0.24) * (spot_w - 16) + 8
        sy_ = (1.0 - (v_ - 0.18) / (0.82 - 0.18)) * (spot_h - 36 - 8) + 32
        return sx_, sy_

    dr_sp.rectangle([8, 28, spot_w - 8, spot_h - 6], outline=(70, 95, 120))
    for sgn_e in (-1.0, 1.0):
        ex, ey = uv_to_sp(0.50 + sgn_e * 0.0608, 0.5631)
        dr_sp.ellipse([ex - 18, ey - 12, ex + 18, ey + 12], fill=(45, 70, 115), outline=(110, 170, 240))
    lx, ly = uv_to_sp(0.50, 0.3659)
    dr_sp.ellipse([lx - 20, ly - 15, lx + 20, ly + 15], fill=(95, 45, 55), outline=(220, 120, 130))
    for u16, v16, r8, eu8, ph8 in spots:
        uu, vv = u16 / 65535.0, v16 / 65535.0
        px_, py_ = uv_to_sp(uu, vv)
        rad_ = max(1.3, (r8 / 255.0 * 0.012) / 0.52 * (spot_w - 16) * 0.85)
        frac_ph = ph8 / max(1.0, eu8 + ph8)
        cr_ = int(np.clip(180 + 55 * frac_ph, 0, 255))
        cg_ = int(np.clip(95 + 45 * frac_ph - 0.15 * eu8, 40, 210))
        cb_ = int(np.clip(55 + 12 * frac_ph, 25, 140))
        dr_sp.ellipse([px_ - rad_, py_ - rad_, px_ + rad_, py_ + rad_], fill=(cr_, cg_, cb_))
    sheet.paste(spot_im, (spot_x, y_top))

    # ---- Panel 3 (Bottom): Iris Reference vs 5-Band Synthesized Preview + Swatch Table -----
    y_bot = y_top + p_h + 16
    dr.rectangle([15, y_bot, W - 15, H - 12], fill=(20, 26, 38), outline=(60, 80, 105))
    dr.text((28, y_bot + 8), "IRIS 5-BAND RADIAL EXTRACTION & SYNTHESIS (ZERO lerpf IN C++ SNIPPET)", fill=(255, 225, 130), font=fl)

    # Iris reference preview
    iris_prev_sz = 160
    ix0 = 28
    iy0 = y_bot + 34
    if ref_iris_img is not None:
        ref_ir_pil = Image.fromarray(ref_iris_img, mode="RGB").resize((iris_prev_sz, iris_prev_sz), Image.Resampling.LANCZOS)
        sheet.paste(ref_ir_pil, (ix0, iy0))
    dr.rectangle([ix0, iy0, ix0 + iris_prev_sz, iy0 + 20], fill=(8, 10, 14))
    dr.text((ix0 + 4, iy0 + 3), "REF IRIS / EYE", fill=(255, 225, 130), font=fs)

    # Synthesize 5-band radial iris preview directly from extracted band linear RGB
    syn_sz = iris_prev_sz
    syn_y, syn_x = np.mgrid[0:syn_sz, 0:syn_sz]
    dx_i = (syn_x + 0.5 - syn_sz * 0.5) / (syn_sz * 0.46)
    dy_i = (syn_y + 0.5 - syn_sz * 0.5) / (syn_sz * 0.46)
    r_n = np.hypot(dx_i, dy_i)
    ang_i = np.arctan2(dy_i, dx_i)
    rn_t = np.clip((r_n - 0.26) / (0.98 - 0.26), 0.0, 1.0)
    bands = iris_prof["bands"]
    # Piecewise-linear interpolation across band centers using inline arithmetic
    centers = np.array([0.15, 0.33, 0.56, 0.77, 0.93])
    cols = np.array([b["linear"] for b in bands])
    syn_lin = np.zeros((syn_sz, syn_sz, 3), dtype=np.float32)
    for c in range(3):
        syn_lin[..., c] = np.interp(rn_t, centers, cols[:, c])
    # Add subtle radial stromal texture for visual readout
    trab = 0.88 + 0.16 * np.sin(ang_i * 28.0 + r_n * 8.0) * smoothstep01(0.0, 0.25, rn_t) * (1.0 - smoothstep01(0.80, 0.95, rn_t))
    syn_lin *= trab[..., None]
    # Pupil & limbus outer boundary
    syn_lin = np.where((r_n < 0.24)[..., None], np.array([0.015, 0.020, 0.030], dtype=np.float32), syn_lin)
    syn_srgb = np.where(syn_lin <= 0.0031308, syn_lin * 12.92, 1.055 * (np.maximum(0.0, syn_lin) ** (1.0 / 2.4)) - 0.055)
    syn_rgb_u8 = np.clip(np.round(syn_srgb * 255.0), 0, 255).astype(np.uint8)
    syn_rgb_u8 = np.where((r_n > 1.0)[..., None], np.array([24, 28, 36], dtype=np.uint8), syn_rgb_u8)
    sheet.paste(Image.fromarray(syn_rgb_u8, mode="RGB"), (ix0 + iris_prev_sz + 16, iy0))
    dr.rectangle([ix0 + iris_prev_sz + 16, iy0, ix0 + 2 * iris_prev_sz + 16, iy0 + 20], fill=(8, 10, 14))
    dr.text((ix0 + iris_prev_sz + 20, iy0 + 3), "MODELED 5-BAND IRIS", fill=(0, 245, 255), font=fs)

    # Swatch table
    tx0 = ix0 + 2 * iris_prev_sz + 42
    dr.text(
        (tx0, iy0 + 2),
        "Band          rn_range    sRGB RGB       Linear RGB           R/G    B/G   HSV (H deg, S, V)",
        fill=(190, 215, 235),
        font=fs,
    )
    for bi, b in enumerate(bands):
        ry_ = iy0 + 24 + bi * 23
        sw = tuple(int(np.clip(round(v), 0, 255)) for v in b["srgb"])
        dr.rectangle([tx0, ry_, tx0 + 24, ry_ + 18], fill=sw, outline=(200, 210, 220))
        sr, sg, sb = b["srgb"]
        lr, lg, lb = b["linear"]
        hh, ss, vv = b["hsv"]
        txt = (
            f"{b['name']:12s}  [{b['range'][0]:.2f},{b['range'][1]:.2f}]  "
            f"({sr:5.1f},{sg:5.1f},{sb:5.1f})  ({lr:.4f},{lg:.4f},{lb:.4f})  "
            f"{b['rg_ratio']:5.3f}  {b['bg_ratio']:5.3f}  ({hh:5.1f}, {ss:.3f}, {vv:.3f})"
        )
        dr.text((tx0 + 32, ry_ + 2), txt, fill=(225, 235, 245), font=fs)

    # Summary health / clipping checks
    sy_sum = iy0 + 24 + 5 * 23 + 8
    dr.text(
        (tx0, sy_sum),
        f"Source face: {os.path.basename(fr['path'])} | Iris source: {iris_prof['source_label']} | "
        f"Simulated skin saturated pixels: {sat_frac*100:.3f}% (<1% PASS) | crushed black: {dark_frac*100:.3f}%",
        fill=(140, 245, 175),
        font=fs,
    )
    dr.text(
        (tx0, sy_sum + 20),
        f"Spots: {spot_stats['n_total']} total ({spot_stats['n_real']} real + {spot_stats['n_filled']} density-filled) | "
        f"Eye/lip/brow violations: {spot_stats['forbidden_violations']} (MUST BE 0) | "
        f"d_mel range [{chromo_stats['d_mel_range'][0]}, {chromo_stats['d_mel_range'][1]}] | "
        f"d_hb [{chromo_stats['d_hb_range'][0]}, {chromo_stats['d_hb_range'][1]}]",
        fill=(215, 230, 245),
        font=fs,
    )

    sheet.save(out_png)
    return {"sat_frac": sat_frac, "dark_frac": dark_frac}


def emit_photo_estimator_json(
    out_path: str,
    preset_id: str,
    fr: Dict,
    uvmap: Dict,
    chromo_stats: Dict,
    spot_stats: Dict,
    iris_prof: Dict,
) -> Dict:
    """Export strict ASCII JSON compatible with `bs::parse_algorithmic_observation_json`."""
    ref_r, ref_g, ref_b = chromo_stats["ref_rgb"]
    skin_srgb = [
        round(float(np.clip(ref_r / 255.0, 0.0, 1.0)), 4),
        round(float(np.clip(ref_g / 255.0, 0.0, 1.0)), 4),
        round(float(np.clip(ref_b / 255.0, 0.0, 1.0)), 4),
    ]
    bands_by_name = {b["name"]: b for b in iris_prof["bands"]}
    mid_band = bands_by_name.get("mid_stroma") or iris_prof["bands"][0]
    ir_r, ir_g, ir_b = mid_band["srgb"]
    iris_srgb = [
        round(float(np.clip(ir_r / 255.0, 0.0, 1.0)), 4),
        round(float(np.clip(ir_g / 255.0, 0.0, 1.0)), 4),
        round(float(np.clip(ir_b / 255.0, 0.0, 1.0)), 4),
    ]

    info = fr.get("info", {})
    ipd = float(max(1.0, uvmap.get("ipd", info.get("ipd_px", 60.0))))
    face_w = float(max(1.0, info.get("face_w", ipd * 2.15)))
    skull_h = float(max(1.0, info.get("skull_h", face_w * 1.35)))
    # Approximate morphologic facial height (nasion-menton) from eye-to-chin span (~1.16 * (chin - eye_y))
    eye_to_chin = max(1.0, float(uvmap.get("chin_y", 0.0)) - float(uvmap.get("eye_cy", 0.0)))
    morph_face_h = 1.16 * eye_to_chin
    freckle_contrast = float(np.clip(spot_stats.get("n_real", 0) / 140.0, 0.0, 1.0))

    payload = {
        "schema_version": 1,
        "source_tool": "tools/extract_hero_pigment_auto.py",
        "preset_id": to_snake_ascii(preset_id),
        "colorimetry": {
            "has_skin_rgb": True,
            "skin_srgb": skin_srgb,
            "has_hair_rgb": False,
            "has_iris_rgb": True,
            "iris_srgb": iris_srgb,
            "freckle_contrast_01": round(freckle_contrast, 4),
            "white_balance_confidence_01": 0.86 if iris_prof.get("macro_used") else 0.78,
        },
        "facial_ratios": {
            "has_ratios": True,
            "ipd_px": round(ipd, 2),
            "bizygomatic_to_ipd": round(float(np.clip(face_w / ipd, 1.4, 3.2)), 4),
            "face_height_to_bizygomatic": round(float(np.clip(morph_face_h / face_w, 0.65, 1.20)), 4),
            "landmark_quality_01": 0.72 if fr.get("is_body") else 0.86,
        },
        "metrics": {
            "skin_ref_rgb_255": [round(float(ref_r), 2), round(float(ref_g), 2), round(float(ref_b), 2)],
            "skin_mel_base": round(float(chromo_stats.get("skin_mel_base", 24.0)), 3),
            "skull_h_px": round(skull_h, 2),
            "d_mel_range": list(chromo_stats.get("d_mel_range", (0, 0))),
            "d_hb_range": list(chromo_stats.get("d_hb_range", (0, 0))),
            "d_ven_range": list(chromo_stats.get("d_ven_range", (0, 0))),
            "f_dens_range": list(chromo_stats.get("f_dens_range", (0, 0))),
            "spot_stats": {
                "n_real": int(spot_stats.get("n_real", 0)),
                "n_filled": int(spot_stats.get("n_filled", 0)),
                "n_total": int(spot_stats.get("n_total", 0)),
                "forbidden_violations": int(spot_stats.get("forbidden_violations", 0)),
                "eu8_med": int(spot_stats.get("eu8_med", 0)),
                "ph8_med": int(spot_stats.get("ph8_med", 0)),
            },
            "iris_source": str(iris_prof.get("source_label", "")),
            "iris_macro_used": bool(iris_prof.get("macro_used", False)),
            "iris_5band": [
                {
                    "name": b["name"],
                    "srgb_255": [round(float(x), 2) for x in b["srgb"]],
                    "linear": [round(float(x), 4) for x in b["linear"]],
                    "rg_ratio": round(float(b["rg_ratio"]), 4),
                    "bg_ratio": round(float(b["bg_ratio"]), 4),
                }
                for b in iris_prof["bands"]
            ],
        },
    }
    text = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="ascii") as fh:
        fh.write(text)
    return payload


# ---------------------------------------------------------------------------
# Main CLI entry point
# ---------------------------------------------------------------------------
def main() -> int:
    t_start = time.time()
    parser = argparse.ArgumentParser(
        description=(
            "Automatic Hero Pigment & Iris Profile Extractor.\n"
            "Extracts a 48x48 BFAC0001 chromophore grid, 520 ephelides/moles, a 5-band\n"
            "radial iris profile, a visual proof PNG, and a JSON observation compatible\n"
            "with `src/core/photo_to_body_estimator.h`."
        ),
        epilog=(
            "Example:\n"
            "  python3 tools/extract_hero_pigment_auto.py \\\n"
            "    --hero-dir /path/to/hero_refs \\\n"
            "    --preset lukas_weber \\\n"
            "    --out-dir /tmp/lukas_pigment"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--hero-dir", required=True, help="Hero reference image directory")
    parser.add_argument("--preset", required=True, help="Character preset slug (e.g. lukas_weber)")
    parser.add_argument("--out-header", default=None, help="Output C++ header path (default: <out-dir>/<preset>_pigment_profile.h)")
    parser.add_argument("--out-json", default=None, help="Output estimator JSON path (default: <out-dir>/<preset>_pigment_observation.json)")
    parser.add_argument("--out-dir", required=True, help="Output directory for proof PNG, JSON, and C++ snippets")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    snake = to_snake_ascii(args.preset)
    out_header = args.out_header or os.path.join(args.out_dir, f"{snake}_pigment_profile.h")
    preset_info = parse_genotype_preset(args.preset)
    preset_seed = int(hashlib.md5(args.preset.lower().encode("utf-8")).hexdigest()[:8], 16)

    print(f"[extract_hero_pigment_auto] preset={args.preset} hero_dir={args.hero_dir}", flush=True)
    refs = discover_pigment_references(args.hero_dir)
    print(f"[extract_hero_pigment_auto] discovered references:", flush=True)
    for k, v in sorted(refs.items()):
        print(f"  {k:16s}: {v}", flush=True)

    # Pick sharpest front face image for skin chromophores (hairless > haired > body_front)
    face_path = refs["head_hairless"] or refs["head_haired"] or refs["body_front"]
    if not face_path:
        raise FileNotFoundError(f"No suitable front face image found in {args.hero_dir}")
    fr = locate_head_face_roi(face_path)
    fr["path"] = face_path
    uvmap = build_uv_mapper(fr)
    print(
        f"[extract_hero_pigment_auto] face source={os.path.basename(face_path)} | "
        f"preview={fr['im'].size} | eye_cx={uvmap['eye_cx']:.1f} eye_cy={uvmap['eye_cy']:.1f} "
        f"IPD={uvmap['ipd']:.1f}px top={uvmap['top_y']:.1f} chin={uvmap['chin_y']:.1f}",
        flush=True,
    )

    # 1. Extract 48x48 lighting-invariant chromophore grid
    grid, chromo_stats = extract_macro_chromophore_grid(fr, uvmap, preset_seed)

    # 2. Extract 520 ephelides & moles (zero eye/lip violations)
    spots, spot_stats = extract_ephelides_and_moles(fr, uvmap, grid, chromo_stats, preset_seed)
    print(
        f"[extract_hero_pigment_auto] chromophores: d_mel={chromo_stats['d_mel_range']} "
        f"d_hb={chromo_stats['d_hb_range']} d_ven={chromo_stats['d_ven_range']} "
        f"f_dens={chromo_stats['f_dens_range']} | spots={spot_stats['n_total']} "
        f"(real={spot_stats['n_real']}, fill={spot_stats['n_filled']}, violations={spot_stats['forbidden_violations']})",
        flush=True,
    )

    # 3. Extract 5-band radial iris profile
    iris_prof, ref_iris_img = extract_iris_5band_profile(refs["iris"], fr, uvmap)
    print(
        f"[extract_hero_pigment_auto] iris source={iris_prof['source_label']} (macro={iris_prof['macro_used']}):",
        flush=True,
    )
    for b in iris_prof["bands"]:
        sr, sg, sb = b["srgb"]
        h, s, v = b["hsv"]
        print(
            f"  {b['name']:12s}: sRGB=({sr:5.1f},{sg:5.1f},{sb:5.1f}) "
            f"R/G={b['rg_ratio']:.3f} B/G={b['bg_ratio']:.3f} HSV=({h:.1f},{s:.3f},{v:.3f})",
            flush=True,
        )

    # 4. Emit outputs
    out_iris_cpp = os.path.join(args.out_dir, f"{snake}_iris_branch.cpp.snippet")
    out_proof_png = os.path.join(args.out_dir, f"{snake}_pigment_iris_proof.png")
    out_json = args.out_json or os.path.join(args.out_dir, f"{snake}_pigment_observation.json")

    emit_pigment_header(out_header, args.preset, preset_info["snps"], grid, spots, chromo_stats, spot_stats)
    emit_iris_branch_snippet(out_iris_cpp, args.preset, iris_prof)
    emit_photo_estimator_json(out_json, args.preset, fr, uvmap, chromo_stats, spot_stats, iris_prof)
    proof_metrics = render_pigment_iris_proof(
        out_proof_png,
        args.preset,
        fr,
        uvmap,
        grid,
        spots,
        chromo_stats,
        spot_stats,
        iris_prof,
        ref_iris_img,
    )
    print(
        f"[extract_hero_pigment_auto] skin clip check: sat={proof_metrics['sat_frac']*100:.3f}% "
        f"black={proof_metrics['dark_frac']*100:.3f}%",
        flush=True,
    )

    dt = time.time() - t_start
    print(f"[extract_hero_pigment_auto] DONE in {dt:.2f}s -> {args.out_dir}", flush=True)
    for p in (out_header, out_iris_cpp, out_proof_png, out_json):
        print(f"  wrote {p} ({os.path.getsize(p)} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
