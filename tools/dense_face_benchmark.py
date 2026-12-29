#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Dense Full-Face Segment Color & Relief/Shading Benchmark (12x16 = 192 spatial cells).

Evaluates 140 active facial segments (106 pure-skin + eyebrows + lips + neck) in
IPD-normalized canonical coordinates:
  x in [-1.02, +1.02] IPD  (12 columns, ~10 mm each)
  y in [-0.82, +1.90] IPD  (16 rows, ~10 mm each)

For every active segment:
  - Computes perceptual CIELAB deltas (dL*, da*, db*) and CIEDE2000 (dE00)
  - Computes exposure-normalized local color error (dE_rel)
  - Computes Shape-from-Shading local relief/shadow discrepancy (dRelief = high-pass L* diff)
  - Exports a closed-loop 16x12 RGB gain calibration JSON and 6-panel visual dashboard PNG.

Usage:
  python3 tools/dense_face_benchmark.py \
    --name Hannah_v230 \
    --ref /path/to/ref.png --ref-eyes 526,1147,1110,1139 \
    --ren /path/to/render.png --ren-eyes 552,1012,980,1012 \
    --out-dir /tmp/bench
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

NX = 12
NY = 16
X_MIN, X_MAX = -1.02, 1.02
Y_MIN, Y_MAX = -0.82, 1.90


def load_rgb_white_bg(path: str) -> np.ndarray:
    img = Image.open(path)
    if img.mode in ("RGBA", "LA") or ("transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (235, 235, 235, 255))
        return np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.uint8)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    x = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
    y = (lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750) / 1.00000
    z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kap * t + 16.0) / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    l_s = 116.0 * fy - 16.0
    a_s = 500.0 * (fx - fy)
    b_s = 200.0 * (fy - fz)
    return np.stack([l_s, a_s, b_s], axis=-1)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> float:
    l1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    l2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])
    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar ** 7
    g = 0.5 * (1.0 - math.sqrt(c_bar7 / (c_bar7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360.0 if (c1p > 1e-9) else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360.0 if (c2p > 1e-9) else 0.0

    dl_p = l2 - l1
    dc_p = c2p - c1p
    if c1p * c2p < 1e-12:
        dh_p = 0.0
    else:
        diff = h2p - h1p
        if abs(diff) <= 180.0:
            dh_p = diff
        elif diff > 180.0:
            dh_p = diff - 360.0
        else:
            dh_p = diff + 360.0
    d_h_p = 2.0 * math.sqrt(max(0.0, c1p * c2p)) * math.sin(math.radians(dh_p * 0.5))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1p + c2p)
    if c1p * c2p < 1e-12:
        h_bar_p = h1p + h2p
    else:
        if abs(h1p - h2p) <= 180.0:
            h_bar_p = 0.5 * (h1p + h2p)
        elif (h1p + h2p) < 360.0:
            h_bar_p = 0.5 * (h1p + h2p + 360.0)
        else:
            h_bar_p = 0.5 * (h1p + h2p - 360.0)

    t = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar_p - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar_p))
        + 0.32 * math.cos(math.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * math.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    r_c = 2.0 * math.sqrt((c_bar_p ** 7) / (c_bar_p ** 7 + 25.0 ** 7))
    s_l = 1.0 + (0.015 * ((l_bar_p - 50.0) ** 2)) / math.sqrt(20.0 + ((l_bar_p - 50.0) ** 2))
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -math.sin(math.radians(2.0 * d_theta)) * r_c
    return math.sqrt(
        (dl_p / s_l) ** 2
        + (dc_p / s_c) ** 2
        + (d_h_p / s_h) ** 2
        + r_t * (dc_p / s_c) * (d_h_p / s_h)
    )


def face_oval_mask_cell(cx: float, cy: float) -> str:
    ax = abs(cx)
    if 0.24 <= ax <= 0.74 and -0.10 <= cy <= 0.11:
        return "EyeSocket"
    if 0.18 <= ax <= 0.78 and -0.29 <= cy < -0.10:
        return "Eyebrow"
    if ax <= 0.42 and 0.84 <= cy <= 1.20:
        return "Lips"
    if cy > 1.54:
        return "Neck" if ax <= 0.56 else "bg"
    if cy < -0.10:
        max_x = 0.88 - 0.18 * max(0.0, (-cy - 0.30) / 0.55) ** 2
    elif cy <= 0.72:
        max_x = 0.90
    else:
        t = (cy - 0.72) / (1.54 - 0.72)
        max_x = 0.90 * (1.0 - 0.62 * (t ** 1.45))
    if ax > max_x:
        return "bg"
    if cy < -0.29:
        return "Forehead"
    if ax <= 0.20 and 0.0 <= cy <= 0.68:
        return "Nose"
    if ax <= 0.24 and 0.68 < cy < 0.84:
        return "Philtrum"
    if cy > 1.20:
        return "ChinJaw" if ax <= 0.34 else "LowerCheekJaw"
    if 0.11 < cy <= 0.32 and ax > 0.20:
        return "UnderEye"
    if 0.32 < cy <= 0.74 and ax > 0.20:
        return "MidCheekMalar"
    return "LowerCheekNasolabial"


def extract_canonical_grid(rgb: np.ndarray, eyes: Tuple[Tuple[float, float], Tuple[float, float]]):
    h, w, _ = rgb.shape
    mx = 0.5 * (eyes[0][0] + eyes[1][0])
    my = 0.5 * (eyes[0][1] + eyes[1][1])
    dx_e = eyes[1][0] - eyes[0][0]
    dy_e = eyes[1][1] - eyes[0][1]
    ipd = math.hypot(dx_e, dy_e)
    ang = math.atan2(dy_e, dx_e)
    ca, sa = math.cos(ang), math.sin(ang)

    mean_rgb = np.zeros((NY, NX, 3), dtype=np.float64)
    mean_lab = np.zeros((NY, NX, 3), dtype=np.float64)
    valid = np.zeros((NY, NX), dtype=bool)
    labels = [["" for _ in range(NX)] for _ in range(NY)]
    boxes_px: List[List[Tuple[int, int, int, int] | None]] = [[None for _ in range(NX)] for _ in range(NY)]

    dx = (X_MAX - X_MIN) / NX
    dy = (Y_MAX - Y_MIN) / NY

    for r in range(NY):
        cy = Y_MIN + (r + 0.5) * dy
        for c in range(NX):
            cx = X_MIN + (c + 0.5) * dx
            lbl = face_oval_mask_cell(cx, cy)
            labels[r][c] = lbl
            if lbl == "bg":
                continue
            px_c = mx + (cx * ca - cy * sa) * ipd
            py_c = my + (cx * sa + cy * ca) * ipd
            hw = max(2, int(round(0.48 * dx * ipd)))
            hh = max(2, int(round(0.48 * dy * ipd)))
            ix0, ix1 = max(0, int(round(px_c)) - hw), min(w, int(round(px_c)) + hw)
            iy0, iy1 = max(0, int(round(py_c)) - hh), min(h, int(round(py_c)) + hh)
            if ix1 <= ix0 + 2 or iy1 <= iy0 + 2:
                continue
            boxes_px[r][c] = (ix0, iy0, ix1, iy1)
            patch = rgb[iy0:iy1, ix0:ix1].reshape(-1, 3).astype(np.float64)
            luma = 0.299 * patch[:, 0] + 0.587 * patch[:, 1] + 0.114 * patch[:, 2]
            if lbl == "Eyebrow":
                thr = np.percentile(luma, 38)
                sel = patch[luma <= thr]
            elif lbl == "Lips":
                redness = patch[:, 0] - 0.5 * (patch[:, 1] + patch[:, 2])
                thr = np.percentile(redness, 40)
                sel = patch[redness >= thr]
            else:
                lo, hi = np.percentile(luma, 10), np.percentile(luma, 92)
                sel = patch[(luma >= lo) & (luma <= hi)]
            if len(sel) < 4:
                sel = patch
            m_rgb = np.median(sel, axis=0)
            mean_rgb[r, c] = m_rgb
            mean_lab[r, c] = srgb_to_lab(m_rgb)
            valid[r, c] = True

    return mean_rgb, mean_lab, valid, labels, boxes_px, (mx, my, ipd)


def value_to_heat_rgb(val: float, vmax: float, signed: bool = False) -> Tuple[int, int, int]:
    if not signed:
        t = max(0.0, min(1.0, val / vmax))
        if t < 0.35:
            u = t / 0.35
            return (int(35 + 150 * u), int(185 + 45 * u), int(75 - 35 * u))
        if t < 0.70:
            u = (t - 0.35) / 0.35
            return (int(185 + 70 * u), int(230 - 115 * u), int(40 - 20 * u))
        u = (t - 0.70) / 0.30
        return (255, int(115 - 85 * u), int(20 + 95 * u))
    t = max(-1.0, min(1.0, val / vmax))
    if t < 0:
        u = -t
        return (int(55 - 35 * u), int(75 + 85 * u), int(95 + 155 * u))
    u = t
    return (int(55 + 200 * u), int(75 + 45 * u * (1.0 - 0.6 * u)), int(55 - 35 * u))


def run_dense_benchmark(
    name: str,
    ref_path: str,
    ren_path: str,
    ref_eyes: Tuple[Tuple[float, float], Tuple[float, float]],
    ren_eyes: Tuple[Tuple[float, float], Tuple[float, float]],
    out_dir: str,
) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    ref_img = load_rgb_white_bg(ref_path)
    ren_img = load_rgb_white_bg(ren_path)

    ref_rgb, ref_lab, ref_v, labels, ref_boxes, ref_meta = extract_canonical_grid(ref_img, ref_eyes)
    ren_rgb, ren_lab, ren_v, _, ren_boxes, ren_meta = extract_canonical_grid(ren_img, ren_eyes)

    both = ref_v & ren_v
    skin_mask = np.zeros_like(both)
    for r in range(NY):
        for c in range(NX):
            if both[r, c] and labels[r][c] not in ("EyeSocket", "Eyebrow", "Lips", "Neck"):
                skin_mask[r, c] = True

    ref_wf_lab = ref_lab[skin_mask].mean(axis=0)
    ren_wf_lab = ren_lab[skin_mask].mean(axis=0)
    wf_dlab = ren_wf_lab - ref_wf_lab
    wf_de00 = ciede2000(ref_wf_lab, ren_wf_lab)

    de_map = np.zeros((NY, NX), dtype=np.float64)
    de_rel_map = np.zeros((NY, NX), dtype=np.float64)
    dlab_map = np.zeros((NY, NX, 3), dtype=np.float64)
    drelief = np.zeros((NY, NX), dtype=np.float64)

    for r in range(NY):
        for c in range(NX):
            if not both[r, c]:
                continue
            dlab = ren_lab[r, c] - ref_lab[r, c]
            dlab_map[r, c] = dlab
            de_map[r, c] = ciede2000(ref_lab[r, c], ren_lab[r, c])
            de_rel_map[r, c] = ciede2000(ref_lab[r, c], ren_lab[r, c] - np.array([wf_dlab[0], 0.0, 0.0]))

    for r in range(NY):
        for c in range(NX):
            if not skin_mask[r, c]:
                continue
            n_ref, n_ren = [], []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < NY and 0 <= cc < NX and skin_mask[rr, cc]:
                        n_ref.append(ref_lab[rr, cc, 0])
                        n_ren.append(ren_lab[rr, cc, 0])
            if n_ref:
                ref_hp = ref_lab[r, c, 0] - float(np.mean(n_ref))
                ren_hp = ren_lab[r, c, 0] - float(np.mean(n_ren))
                drelief[r, c] = ren_hp - ref_hp

    region_stats: Dict[str, List[Tuple[float, float, np.ndarray, float]]] = {}
    for r in range(NY):
        for c in range(NX):
            if not both[r, c] or labels[r][c] == "EyeSocket":
                continue
            lbl = labels[r][c]
            region_stats.setdefault(lbl, []).append((de_map[r, c], de_rel_map[r, c], dlab_map[r, c], drelief[r, c]))

    skin_de = de_map[skin_mask]
    skin_der = de_rel_map[skin_mask]
    pct_lt3 = 100.0 * float(np.mean(skin_de < 3.0))
    pct_lt5 = 100.0 * float(np.mean(skin_de < 5.0))
    relief_mae = float(np.mean(np.abs(drelief[skin_mask])))

    print(f"\n================ DENSE 12x16 FULL-FACE BENCHMARK: {name} ================")
    print(f"Active segments: {int(both.sum())} total ({int(skin_mask.sum())} pure-skin cells) | Whole-Face dE00={wf_de00:.2f} (dL={wf_dlab[0]:+.1f}, da={wf_dlab[1]:+.1f}, db={wf_dlab[2]:+.1f})")
    print(f"Full-Face Skin Grid: mean dE00={skin_de.mean():.2f} | median={np.median(skin_de):.2f} | P90={np.percentile(skin_de,90):.2f} | <3.0: {pct_lt3:.0f}% | <5.0: {pct_lt5:.0f}% | mean dE_rel={skin_der.mean():.2f} | Relief-Shading MAE={relief_mae:.2f} L*")
    print(f"{'Region':<22} {'Cells':>5} {'dL*':>6} {'da*':>6} {'db*':>6} {'dE00':>6} {'dE_rel':>7} {'dRelief':>8}")
    for lbl in ["Forehead", "Eyebrow", "UnderEye", "Nose", "MidCheekMalar", "LowerCheekNasolabial",
                "LowerCheekJaw", "Philtrum", "Lips", "ChinJaw", "Neck"]:
        if lbl not in region_stats:
            continue
        arr = region_stats[lbl]
        md = float(np.mean([x[0] for x in arr]))
        mdr = float(np.mean([x[1] for x in arr]))
        mlab = np.mean([x[2] for x in arr], axis=0)
        mrel = float(np.mean([x[3] for x in arr]))
        print(f"{lbl:<22} {len(arr):5d} {mlab[0]:+6.1f} {mlab[1]:+6.1f} {mlab[2]:+6.1f} {md:6.2f} {mdr:7.2f} {mrel:+8.2f}")

    # Render 6-panel visual dashboard
    def crop_face(img_arr: np.ndarray, meta, boxes) -> Image.Image:
        mx, my, ipd = meta
        h, w, _ = img_arr.shape
        x0 = max(0, int(round(mx - 1.35 * ipd)))
        x1 = min(w, int(round(mx + 1.35 * ipd)))
        y0 = max(0, int(round(my - 1.15 * ipd)))
        y1 = min(h, int(round(my + 2.15 * ipd)))
        im = Image.fromarray(img_arr[y0:y1, x0:x1]).resize((320, 400), Image.Resampling.LANCZOS)
        dr = ImageDraw.Draw(im)
        sx = 320.0 / max(1, x1 - x0)
        sy = 400.0 / max(1, y1 - y0)
        for r in range(NY):
            for c in range(NX):
                if boxes[r][c] is None or not both[r, c] or labels[r][c] == "EyeSocket":
                    continue
                bx0, by0, bx1, by1 = boxes[r][c]
                col = value_to_heat_rgb(de_map[r, c], 12.0, signed=False)
                dr.rectangle([(bx0 - x0) * sx, (by0 - y0) * sy, (bx1 - x0) * sx, (by1 - y0) * sy], outline=col, width=1)
        return im

    canvas = Image.new("RGB", (1740, 940), (18, 20, 25))
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 14), f"DENSE 12x16 ({int(both.sum())} SEGMENTS) FULL-FACE COLOR & RELIEF BENCHMARK: {name}", fill=(240, 245, 255))
    draw.text(
        (22, 38),
        f"Whole-Face dE00={wf_de00:.2f} | All-Skin Mean dE00={skin_de.mean():.2f} (Median={np.median(skin_de):.2f}, P90={np.percentile(skin_de,90):.2f}, <3:{pct_lt3:.0f}% <5:{pct_lt5:.0f}%) | dE_rel={skin_der.mean():.2f} | Relief-Shading MAE={relief_mae:.2f} L*",
        fill=(185, 225, 255),
    )

    ref_crop = crop_face(ref_img, ref_meta, ref_boxes)
    ren_crop = crop_face(ren_img, ren_meta, ren_boxes)
    canvas.paste(ref_crop, (20, 74))
    canvas.paste(ren_crop, (352, 74))
    draw.text((20, 480), "REFERENCE (12x16 canonical cells)", fill=(200, 210, 220))
    draw.text((352, 480), "LIVE RENDER (cell outline = dE00 heat)", fill=(200, 210, 220))

    def draw_heatmap(x0: int, y0: int, title: str, mat: np.ndarray, vmax: float, signed: bool = False, fmt: str = "{:.0f}", mask=both):
        cw, ch = 26, 22
        draw.text((x0, y0 - 20), title, fill=(225, 232, 242))
        for r in range(NY):
            for c in range(NX):
                rx0, ry0 = x0 + c * cw, y0 + r * ch
                if not mask[r, c] or labels[r][c] == "EyeSocket":
                    draw.rectangle([rx0, ry0, rx0 + cw - 2, ry0 + ch - 2], fill=(32, 34, 40))
                    continue
                v = float(mat[r, c])
                col = value_to_heat_rgb(v, vmax, signed=signed)
                draw.rectangle([rx0, ry0, rx0 + cw - 2, ry0 + ch - 2], fill=col)
                lum_bg = 0.3 * col[0] + 0.6 * col[1] + 0.1 * col[2]
                tcol = (15, 15, 18) if lum_bg > 135 else (240, 244, 248)
                draw.text((rx0 + 2, ry0 + 5), fmt.format(v), fill=tcol)

    draw_heatmap(690, 96, "1. PERCEPTUAL dE00 MAP (0=Green .. 12+=Red)", de_map, 12.0, signed=False, fmt="{:.0f}")
    draw_heatmap(1030, 96, "2. EXPOSURE-NORM dE_rel (Local Zone Error)", de_rel_map, 10.0, signed=False, fmt="{:.0f}")
    draw_heatmap(1370, 96, "3. LIGHTNESS dL* (-Blue=Dark / +Red=Bright)", dlab_map[..., 0], 16.0, signed=True, fmt="{:+.0f}")
    draw_heatmap(690, 520, "4. RED-GREEN da* (-Cyan=Pale / +Red=Flushed)", dlab_map[..., 1], 10.0, signed=True, fmt="{:+.0f}")
    draw_heatmap(1030, 520, "5. YELLOW-BLUE db* (-Blue=Cool / +Org=Warm)", dlab_map[..., 2], 12.0, signed=True, fmt="{:+.0f}")
    draw_heatmap(1370, 520, "6. LOCAL RELIEF/SHADING dRelief (-Hollow/+Ridge)", drelief, 8.0, signed=True, fmt="{:+.0f}", mask=skin_mask)

    tx, ty = 22, 510
    draw.text((tx, ty), "ANATOMICAL SUPER-REGIONS (12x16 FULL-AREA SUMMARY)", fill=(235, 240, 248))
    ty += 22
    draw.text((tx, ty), "Region                 N    dL*    da*    db*   dE00  dE_rel  dRelief", fill=(180, 190, 205))
    ty += 20
    for lbl in ["Forehead", "Eyebrow", "UnderEye", "Nose", "MidCheekMalar", "LowerCheekNasolabial",
                "LowerCheekJaw", "Philtrum", "Lips", "ChinJaw", "Neck"]:
        if lbl not in region_stats:
            continue
        arr = region_stats[lbl]
        md = float(np.mean([x[0] for x in arr]))
        mdr = float(np.mean([x[1] for x in arr]))
        mlab = np.mean([x[2] for x in arr], axis=0)
        mrel = float(np.mean([x[3] for x in arr]))
        col = (95, 240, 130) if md < 4.0 else ((255, 215, 80) if md < 8.0 else (255, 105, 105))
        draw.text((tx, ty), f"{lbl:<21} {len(arr):2d}  {mlab[0]:+5.1f}  {mlab[1]:+5.1f}  {mlab[2]:+5.1f}  {md:5.2f}   {mdr:5.2f}   {mrel:+5.1f}", fill=col)
        ty += 24

    out_png = os.path.join(out_dir, f"{name}_dense_192_benchmark.png")
    canvas.save(out_png)
    print(f"Saved dense dashboard: {out_png}")

    gain_tbl = np.ones((NY, NX, 3), dtype=np.float64)
    for r in range(NY):
        for c in range(NX):
            if skin_mask[r, c] or (both[r, c] and labels[r][c] in ("Neck", "Lips")):
                ref_lin = np.clip(ref_rgb[r, c] / 255.0, 0.02, 0.99) ** 2.2
                ren_lin = np.clip(ren_rgb[r, c] / 255.0, 0.02, 0.99) ** 2.2
                gain_tbl[r, c] = np.clip((ref_lin / ren_lin) ** 0.72, 0.62, 1.55)
    out_json = os.path.join(out_dir, f"{name}_dense_192_calibration.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "name": name,
            "nx": NX,
            "ny": NY,
            "x_range_ipd": [X_MIN, X_MAX],
            "y_range_ipd": [Y_MIN, Y_MAX],
            "whole_face_dE00": round(wf_de00, 3),
            "mean_skin_dE00": round(float(skin_de.mean()), 3),
            "mean_skin_dE_rel": round(float(skin_der.mean()), 3),
            "relief_mae_L": round(relief_mae, 3),
            "pct_cells_lt3": round(pct_lt3, 1),
            "pct_cells_lt5": round(pct_lt5, 1),
            "linear_rgb_gain_16x12": np.round(gain_tbl, 4).tolist(),
            "dlab_16x12": np.round(dlab_map, 2).tolist(),
            "drelief_16x12": np.round(drelief, 2).tolist(),
        }, f, indent=2)
    return out_png, out_json


def parse_eyes(spec: str) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Expected x1,y1,x2,y2 pixel coordinates")
    return ((parts[0], parts[1]), (parts[2], parts[3]))


def main() -> int:
    ap = argparse.ArgumentParser(description="Dense 12x16 (140-segment) face color & relief benchmark.")
    ap.add_argument("--name", required=True, help="Run label for outputs")
    ap.add_argument("--ref", required=True, help="Path to reference portrait image")
    ap.add_argument("--ren", required=True, help="Path to rendered portrait image")
    ap.add_argument("--ref-eyes", required=True, type=parse_eyes, help="Reference pupils x1,y1,x2,y2")
    ap.add_argument("--ren-eyes", required=True, type=parse_eyes, help="Render pupils x1,y1,x2,y2")
    ap.add_argument("--out-dir", default=".", help="Directory for PNG dashboard & calibration JSON")
    args = ap.parse_args()
    run_dense_benchmark(args.name, args.ref, args.ren, args.ref_eyes, args.ren_eyes, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
