#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Exact Vector SVG & Reference Plate Thorax Contour Digitizer (`scan_thorax_reference.py`).

Extracts high-precision canonical anatomical contours directly from:
  1. Wikipedia anatomical skeleton vector diagram (`Human_skeleton_front_ru.svg`, exact cubic
     Bezier `<path>` primitives for Manubrium, Corpus Sterni, Xiphoid Process, C1..C5
     cartilages, and the monolithic C6..C10 costal-arch wing with its interchondral windows).
  2. Gray's Anatomy Fig. 112 (anterior thoracic cage — dark-shaded costal cartilage segmentation)
     and Fig. 115 (anterior sternum — exact jugular/clavicular/costal-notch width profile).

All extracted shapes are normalized into a scale-invariant canonical sternal frame:
  - X = 0.0 : sagittal midline of sternum (bilaterally symmetrized L/R consensus)
  - Y = 1.0 : suprasternal (jugular) notch apex on top of Manubrium
  - Y = 0.0 : xiphisternal junction (inferior end of Corpus sterni / root of XiphoidProcess)
  - Units   : fractions of sternal length L_st = Y(jugular) - Y(xiphisternal)

Outputs:
  - Machine-readable blueprint JSON (`research/thorax_reference_blueprint.json`)
  - High-resolution diagnostic verification plate showing exact extracted vector curves,
    landmarks, sternum width profile, C6-C10 wing polygon, and Gray's Fig. 112/115 alignment.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# 1. Exact SVG Path Parser (M/m, L/l, H/h, V/v, C/c, S/s, Q/q, Z/z) + Transforms
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_TRANS_RE = re.compile(r"(translate|scale|matrix)\s*\(([^)]+)\)")


def parse_transform(attr: str) -> np.ndarray:
    """Returns a 3x3 homogeneous 2D transform matrix for an SVG transform attribute."""
    mat = np.eye(3, dtype=np.float64)
    if not attr:
        return mat
    for kind, args_s in _TRANS_RE.findall(attr):
        vals = [float(x) for x in re.split(r"[\s,]+", args_s.strip()) if x]
        m = np.eye(3, dtype=np.float64)
        if kind == "translate":
            tx = vals[0]
            ty = vals[1] if len(vals) > 1 else 0.0
            m[0, 2], m[1, 2] = tx, ty
        elif kind == "scale":
            sx = vals[0]
            sy = vals[1] if len(vals) > 1 else sx
            m[0, 0], m[1, 1] = sx, sy
        elif kind == "matrix" and len(vals) == 6:
            a, b, c, d, e, f = vals
            m = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=np.float64)
        mat = mat @ m
    return mat


def sample_cubic(p0, p1, p2, p3, n: int = 16) -> List[Tuple[float, float]]:
    ts = np.linspace(0.0, 1.0, n + 1)[1:]
    om = 1.0 - ts
    x = om**3 * p0[0] + 3 * om**2 * ts * p1[0] + 3 * om * ts**2 * p2[0] + ts**3 * p3[0]
    y = om**3 * p0[1] + 3 * om**2 * ts * p1[1] + 3 * om * ts**2 * p2[1] + ts**3 * p3[1]
    return list(zip(x.tolist(), y.tolist()))


def sample_quad(p0, p1, p2, n: int = 12) -> List[Tuple[float, float]]:
    ts = np.linspace(0.0, 1.0, n + 1)[1:]
    om = 1.0 - ts
    x = om**2 * p0[0] + 2 * om * ts * p1[0] + ts**2 * p2[0]
    y = om**2 * p0[1] + 2 * om * ts * p1[1] + ts**2 * p2[1]
    return list(zip(x.tolist(), y.tolist()))


def parse_svg_path_subpaths(d: str, xform: np.ndarray, bezier_steps: int = 18) -> List[np.ndarray]:
    """Parses an SVG path `d` string into a list of (N, 2) float64 subpaths in root SVG coords."""
    tokens = _TOKEN_RE.findall(d)
    subpaths: List[List[Tuple[float, float]]] = []
    cur_sub: List[Tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_ctrl = None
    last_cmd = ""
    i = 0
    cmd = ""

    def next_f() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    while i < len(tokens):
        t = tokens[i]
        if t.isalpha():
            cmd = t
            i += 1
        else:
            # Implicit repeated command (after M/m, subsequent coords are L/l)
            if cmd == "M":
                cmd = "L"
            elif cmd == "m":
                cmd = "l"

        if cmd in ("M", "m"):
            if cur_sub:
                subpaths.append(cur_sub)
                cur_sub = []
            nx, ny = next_f(), next_f()
            if cmd == "m":
                cx += nx
                cy += ny
            else:
                cx, cy = nx, ny
            sx, sy = cx, cy
            cur_sub.append((cx, cy))
            last_ctrl = None
        elif cmd in ("L", "l"):
            nx, ny = next_f(), next_f()
            if cmd == "l":
                cx += nx
                cy += ny
            else:
                cx, cy = nx, ny
            cur_sub.append((cx, cy))
            last_ctrl = None
        elif cmd in ("H", "h"):
            nx = next_f()
            cx = (cx + nx) if cmd == "h" else nx
            cur_sub.append((cx, cy))
            last_ctrl = None
        elif cmd in ("V", "v"):
            ny = next_f()
            cy = (cy + ny) if cmd == "v" else ny
            cur_sub.append((cx, cy))
            last_ctrl = None
        elif cmd in ("C", "c"):
            x1, y1 = next_f(), next_f()
            x2, y2 = next_f(), next_f()
            x3, y3 = next_f(), next_f()
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x3 += cx; y3 += cy
            cur_sub.extend(sample_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3), bezier_steps))
            last_ctrl = (x2, y2)
            cx, cy = x3, y3
        elif cmd in ("S", "s"):
            x2, y2 = next_f(), next_f()
            x3, y3 = next_f(), next_f()
            if cmd == "s":
                x2 += cx; y2 += cy; x3 += cx; y3 += cy
            if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            cur_sub.extend(sample_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3), bezier_steps))
            last_ctrl = (x2, y2)
            cx, cy = x3, y3
        elif cmd in ("Q", "q"):
            x1, y1 = next_f(), next_f()
            x2, y2 = next_f(), next_f()
            if cmd == "q":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy
            cur_sub.extend(sample_quad((cx, cy), (x1, y1), (x2, y2), bezier_steps))
            last_ctrl = (x1, y1)
            cx, cy = x2, y2
        elif cmd in ("Z", "z"):
            if cur_sub and (abs(cx - sx) > 1e-6 or abs(cy - sy) > 1e-6):
                cur_sub.append((sx, sy))
            cx, cy = sx, sy
            if cur_sub:
                subpaths.append(cur_sub)
                cur_sub = []
            last_ctrl = None
        else:
            break
        last_cmd = cmd

    if cur_sub:
        subpaths.append(cur_sub)

    out: List[np.ndarray] = []
    for sp in subpaths:
        if len(sp) < 3:
            continue
        pts = np.asarray(sp, dtype=np.float64)
        hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
        tr = (hom @ xform.T)[:, :2]
        out.append(tr)
    return out


def collect_svg_paths_by_id(svg_path: Path) -> Dict[str, List[np.ndarray]]:
    """Walks SVG preserving cumulative transforms and parses all paths indexed by id."""
    root = ET.parse(svg_path).getroot()
    out: Dict[str, List[np.ndarray]] = {}

    def walk(el: ET.Element, parent_xf: np.ndarray) -> None:
        xf = parent_xf @ parse_transform(el.attrib.get("transform", ""))
        tag = el.tag.split("}")[-1]
        if tag == "path":
            pid = el.attrib.get("id", "")
            d = el.attrib.get("d", "")
            if pid and d:
                subs = parse_svg_path_subpaths(d, xf)
                if subs:
                    out[pid] = subs
        for ch in el:
            walk(ch, xf)

    walk(root, np.eye(3, dtype=np.float64))
    return out


# ---------------------------------------------------------------------------
# 2. Geometric Sampling, Rasterization & Distance-Field Utilities
# ---------------------------------------------------------------------------
def poly_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def resample_closed_polygon(pts: np.ndarray, n: int) -> np.ndarray:
    """Uniformly resamples a closed 2D polygon by arc length into `n` points."""
    if np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
        pts = np.vstack([pts, pts[0:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-9:
        return np.repeat(pts[0:1], n, axis=0)
    targets = np.linspace(0.0, total, n, endpoint=False)
    rx = np.interp(targets, cum, pts[:, 0])
    ry = np.interp(targets, cum, pts[:, 1])
    return np.column_stack([rx, ry])


def horizontal_span_at_y(polys: List[np.ndarray], y_val: float) -> Tuple[float, float] | None:
    """Computes exact min_x and max_x intersections of a horizontal scanline y=y_val with polygons."""
    xs: List[float] = []
    for pts in polys:
        p = pts if np.linalg.norm(pts[0] - pts[-1]) < 1e-9 else np.vstack([pts, pts[0:1]])
        y0 = p[:-1, 1]
        y1 = p[1:, 1]
        x0 = p[:-1, 0]
        x1 = p[1:, 0]
        cross = ((y0 <= y_val) & (y1 > y_val)) | ((y1 <= y_val) & (y0 > y_val))
        idx = np.nonzero(cross)[0]
        for k in idx:
            t = (y_val - y0[k]) / (y1[k] - y0[k])
            xs.append(float(x0[k] + t * (x1[k] - x0[k])))
    if len(xs) < 2:
        return None
    return (min(xs), max(xs))


def rasterize_subpaths_evenodd(
    subpaths: List[np.ndarray],
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    size: int = 512,
) -> np.ndarray:
    """Exact even-odd scanline rasterizer (correctly handles holes/interchondral windows!)."""
    x0, x1 = x_range
    y0, y1 = y_range  # y0=bottom (min_y), y1=top (max_y)
    # Build pixel center coordinates
    mask = np.zeros((size, size), dtype=bool)
    # Transform polygons into pixel coordinates: px in [0, size), py=0 at top (y1), py=size-1 at bottom (y0)
    sx = size / (x1 - x0)
    sy = size / (y1 - y0)
    edges_y0, edges_y1, edges_x0, edges_x1 = [], [], [], []
    for sp in subpaths:
        p = sp if np.linalg.norm(sp[0] - sp[-1]) < 1e-9 else np.vstack([sp, sp[0:1]])
        px = (p[:, 0] - x0) * sx
        py = (y1 - p[:, 1]) * sy
        edges_x0.append(px[:-1])
        edges_x1.append(px[1:])
        edges_y0.append(py[:-1])
        edges_y1.append(py[1:])
    if not edges_x0:
        return mask
    ex0 = np.concatenate(edges_x0)
    ex1 = np.concatenate(edges_x1)
    ey0 = np.concatenate(edges_y0)
    ey1 = np.concatenate(edges_y1)
    dy = ey1 - ey0
    valid = np.abs(dy) > 1e-12
    ex0, ex1, ey0, ey1, dy = ex0[valid], ex1[valid], ey0[valid], ey1[valid], dy[valid]
    ymin_e = np.minimum(ey0, ey1)
    ymax_e = np.maximum(ey0, ey1)

    for row in range(size):
        yc = row + 0.5
        hit = (ymin_e <= yc) & (ymax_e > yc)
        if not np.any(hit):
            continue
        xs = ex0[hit] + (yc - ey0[hit]) * (ex1[hit] - ex0[hit]) / dy[hit]
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            c0 = max(0, int(math.ceil(xs[k] - 0.5)))
            c1 = min(size, int(math.floor(xs[k + 1] - 0.5)) + 1)
            if c1 > c0:
                mask[row, c0:c1] ^= True
    return mask


def extract_bar_centerline_and_width(
    poly: np.ndarray, n_samples: int = 17
) -> Tuple[List[List[float]], List[float]]:
    """Extracts centerline (x(u), y(u)) and vertical half-width h(u) from a C1..C5 cartilage polygon."""
    x_min, x_max = float(poly[:, 0].min()), float(poly[:, 0].max())
    # Sample from lateral end (max |x|) to medial sternal end (min |x|)
    is_left = (0.5 * (x_min + x_max)) > 0.0
    xs_q = np.linspace(x_max, x_min, n_samples) if is_left else np.linspace(x_min, x_max, n_samples)
    # Inset slightly from exact endpoints so vertical scanlines intersect cleanly
    eps = 0.025 * (x_max - x_min)
    xs_q[0] += (-eps if is_left else eps)
    xs_q[-1] += (eps if is_left else -eps)

    p = poly if np.linalg.norm(poly[0] - poly[-1]) < 1e-9 else np.vstack([poly, poly[0:1]])
    x0, x1 = p[:-1, 0], p[1:, 0]
    y0, y1 = p[:-1, 1], p[1:, 1]

    pts_out: List[List[float]] = []
    half_h: List[float] = []
    for xq in xs_q:
        cross = ((x0 <= xq) & (x1 > xq)) | ((x1 <= xq) & (x0 > xq))
        idx = np.nonzero(cross)[0]
        ys = [float(y0[k] + (xq - x0[k]) / (x1[k] - x0[k]) * (y1[k] - y0[k])) for k in idx]
        if len(ys) >= 2:
            ym = 0.5 * (min(ys) + max(ys))
            hh = 0.5 * (max(ys) - min(ys))
            pts_out.append([abs(float(xq)), ym])
            half_h.append(hh)
        elif pts_out:
            pts_out.append([abs(float(xq)), pts_out[-1][1]])
            half_h.append(half_h[-1])
        else:
            pts_out.append([abs(float(xq)), float(np.mean(poly[:, 1]))])
            half_h.append(0.03)
    return pts_out, half_h


def analyze_gray112_reference(gray112_path: Path) -> Dict:
    """Segments the densely cross-hatched costal cartilages from Gray's Anatomy Fig. 112."""
    im = np.asarray(Image.open(gray112_path).convert("L"), dtype=np.float32)
    h, w = im.shape
    # In Gray's Fig. 112, hyaline costal cartilages are densely dark-hatched (< 128 luma across a thick band),
    # whereas bony ribs have only thin shadow lines. Box-density + morphological opening cleanly isolates ONLY cartilages!
    dark = im < 128.0
    pad = 4
    win = 2 * pad + 1
    p0 = np.pad(dark.astype(np.float32), ((pad + 1, pad), (pad + 1, pad)), mode="constant")
    cs = p0.cumsum(axis=0).cumsum(axis=1)
    dens = (cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]) / float(win * win)
    cart_mask = dens > 0.44
    # Morphological 1-step erode + dilate (5x5) to strip remaining thin rib shading strokes
    def morph_filter(m: np.ndarray, r: int, dilate: bool) -> np.ndarray:
        ww = 2 * r + 1
        pm = np.pad(m.astype(np.int32), ((r + 1, r), (r + 1, r)), mode="constant")
        cm = pm.cumsum(axis=0).cumsum(axis=1)
        s = cm[ww:, ww:] - cm[:-ww, ww:] - cm[ww:, :-ww] + cm[:-ww, :-ww]
        return (s > 0) if dilate else (s >= int(ww * ww * 0.78))
    cart_mask = morph_filter(cart_mask, 2, dilate=False)
    cart_mask = morph_filter(cart_mask, 2, dilate=True)
    # Restrict strictly to anterior sternocostal / costal-arch envelope (excludes lateral bony rib shadows & text)
    cart_mask[: int(0.11 * h), :] = False
    cart_mask[int(0.87 * h) :, :] = False
    cart_mask[:, : int(0.08 * w)] = False
    cart_mask[:, int(0.92 * w) :] = False
    cart_mask[int(0.70 * h) : int(0.82 * h), int(0.56 * w) : int(0.75 * w)] = False
    # Exclude central sternum & spine strip (keep bilateral cartilage fields left & right of sternum)
    cx = w * 0.502
    y_jug = 0.138 * h
    y_xiph_jct = 0.534 * h
    l_st = y_xiph_jct - y_jug
    # Mask out bony ribs strictly lateral to the anatomical CCJ envelope in Gray's Fig. 112:
    # C1..C4 CCJ sits at |x_norm| <= 0.62, C5..C6 <= 0.78, C7..C10 <= 0.96
    yy, xx = np.mgrid[0:h, 0:w]
    yn_grid = (y_xiph_jct - yy) / l_st
    xn_grid = np.abs(xx - cx) / l_st
    max_ccj_x = np.where(yn_grid > 0.25, 0.64, np.where(yn_grid > -0.10, 0.80, 0.96))
    cart_mask &= (xn_grid <= max_ccj_x) & (xn_grid >= 0.08)

    row_has_cart = np.any(cart_mask, axis=1)
    ys = np.nonzero(row_has_cart)[0]
    y_cart_top = int(ys.min()) if len(ys) else int(0.13 * h)
    y_cart_bot = int(ys.max()) if len(ys) else int(0.86 * h)

    # Sample medial border of left & right costal arch from y_norm = -0.08 down to -0.78
    arch_medial_x: List[Tuple[float, float]] = []
    for y_n in np.linspace(-0.08, -0.76, 18):
        py = int(round(y_xiph_jct - y_n * l_st))
        if py < 0 or py >= h:
            continue
        row = cart_mask[py]
        # Right of midline (patient Left) and Left of midline (patient Right)
        r_idx = np.nonzero(row[int(cx + 8) :])[0]
        l_idx = np.nonzero(row[: int(cx - 8)])[0]
        xs_m = []
        if len(r_idx):
            xs_m.append((r_idx[0] + 8.0) / l_st)
        if len(l_idx):
            xs_m.append(((cx - 8.0) - l_idx[-1]) / l_st)
        if xs_m:
            arch_medial_x.append((float(y_n), float(np.mean(xs_m))))

    # Fit infrasternal half-angle from medial arch slope
    if len(arch_medial_x) >= 4:
        arr = np.asarray(arch_medial_x)
        slope = float(np.polyfit(-arr[:, 0], arr[:, 1], 1)[0])
        infrasternal_deg = 2.0 * math.degrees(math.atan(max(0.1, slope)))
    else:
        infrasternal_deg = 82.0

    return {
        "image_size": [int(w), int(h)],
        "y_jugular_px": round(y_jug, 2),
        "y_xiphisternal_px": round(y_xiph_jct, 2),
        "sternal_length_px": round(l_st, 2),
        "cartilage_y_span_norm": [
            round((y_xiph_jct - y_cart_bot) / l_st, 4),
            round((y_xiph_jct - y_cart_top) / l_st, 4),
        ],
        "infrasternal_angle_deg": round(infrasternal_deg, 1),
        "arch_medial_edge_norm": [[round(yn, 4), round(xn, 4)] for yn, xn in arch_medial_x],
        "cart_mask_shape": [int(h), int(w)],
    }, cart_mask, (cx, y_jug, y_xiph_jct, l_st)


def main() -> int:
    ap = argparse.ArgumentParser(description="Digitize canonical thorax contours from Wikipedia SVG and Gray's Anatomy.")
    ap.add_argument(
        "--svg",
        type=Path,
        default=Path("/home/user/.gemini/antigravity/brain/78e8d063-fe78-4979-97cc-2bf74e2c0603/scratch/thorax_wf/refs/wiki_skeleton_nolabels.svg"),
    )
    ap.add_argument(
        "--gray112",
        type=Path,
        default=Path("/home/user/.gemini/antigravity/brain/78e8d063-fe78-4979-97cc-2bf74e2c0603/scratch/thorax_wf/refs/ref_gray112_thorax_anterior.png"),
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("research/thorax_reference_blueprint.json"),
    )
    ap.add_argument(
        "--out-plot",
        type=Path,
        default=Path("/home/user/.gemini/antigravity/brain/78e8d063-fe78-4979-97cc-2bf74e2c0603/renders/native_studio/thorax_step1_svg_scan.png"),
    )
    args = ap.parse_args()

    paths = collect_svg_paths_by_id(args.svg)

    # Exact vector paths in Wikipedia Human_skeleton_front_ru.svg:
    #   Manubrium outline: path1635
    #   Corpus sterni + Xiphoid: Sternum
    #   Costal cartilages C1..C5 (L/R) & monolithic C6..C10 wings (L/R):
    #     C1: path1615, path1631 | C2: path1611, path1613
    #     C3: path1099, path1101 | C4: path1107, path1109 | C5: path1111, path1113
    #     C6-C10 wings: path1103, path1105
    manub_subs = paths["path1635"]
    stern_subs = paths["Sternum"]

    # Determine sagittal midline X and canonical Y landmarks in SVG root coords (note: SVG Y points DOWN!)
    manub_pts = np.vstack(manub_subs)
    stern_pts = np.vstack(stern_subs)
    cx_svg = 0.5 * (float(stern_pts[:, 0].min()) + float(stern_pts[:, 0].max()))

    # Suprasternal (jugular) notch: top center of Manubrium (within |x - cx| < 4)
    mid_manub = manub_pts[np.abs(manub_pts[:, 0] - cx_svg) < 4.5]
    y_jug_svg = float(mid_manub[:, 1].min())  # Minimum SVG-Y near midline = jugular notch dip!
    y_manub_bot_svg = float(manub_pts[:, 1].max())

    # Xiphoid tip = bottommost point of `Sternum` path; xiphisternal junction = sharp pinch where
    # sternum width drops from corpus (> 8 px) to narrow xiphoid tongue (< 5.5 px)!
    y_st_top_svg = float(stern_pts[:, 1].min())
    y_xiph_tip_svg = float(stern_pts[:, 1].max())
    # Scan width of `Sternum` from bottom upward to detect exact xiphisternal junction
    y_xiph_jct_svg = y_st_top_svg + 0.78 * (y_xiph_tip_svg - y_st_top_svg)
    ys_scan = np.linspace(y_st_top_svg + 2.0, y_xiph_tip_svg - 1.0, 200)
    widths_scan = []
    for yv in ys_scan:
        sp = horizontal_span_at_y(stern_subs, float(yv))
        widths_scan.append((sp[1] - sp[0]) if sp else 0.0)
    widths_arr = np.asarray(widths_scan)
    # Find narrowest pinch in lower 35% of corpus before xiphoid tip
    lo_idx = int(0.60 * len(ys_scan))
    hi_idx = int(0.90 * len(ys_scan))
    # Xiphisternal junction = steepest drop into xiphoid (or where width first crosses < 55% of max corpus width)
    max_corp_w = float(np.max(widths_arr[:hi_idx]))
    below = np.nonzero(widths_arr[lo_idx:hi_idx] < 0.48 * max_corp_w)[0]
    if len(below) > 0:
        y_xiph_jct_svg = float(ys_scan[lo_idx + below[0]])

    l_st_svg = y_xiph_jct_svg - y_jug_svg
    print(f"[scan] SVG Sternum: cx={cx_svg:.2f}, y_jug={y_jug_svg:.2f}, y_louis={y_manub_bot_svg:.2f}, "
          f"y_xiph_jct={y_xiph_jct_svg:.2f}, y_xiph_tip={y_xiph_tip_svg:.2f}, L_st={l_st_svg:.2f}")

    def to_canon(pts: np.ndarray) -> np.ndarray:
        """Maps SVG coords (Y down) -> Canonical sternal coords (X right=+L, Y up, 0=xiphisternal, 1=jugular)."""
        cx = (pts[:, 0] - cx_svg) / l_st_svg
        cy = (y_xiph_jct_svg - pts[:, 1]) / l_st_svg
        return np.column_stack([cx, cy])

    manub_c = [to_canon(s) for s in manub_subs]
    stern_c = [to_canon(s) for s in stern_subs]
    all_stern_c = manub_c + stern_c

    # Extract 49-station canonical Sternum half-width profile uy in [0.0 .. 1.0] (xiphisternal -> jugular notch)
    sternum_uy = np.linspace(0.0, 1.0, 49)
    sternum_hw: List[float] = []
    for uy in sternum_uy:
        sp = horizontal_span_at_y(all_stern_c, float(uy))
        sternum_hw.append(0.5 * (sp[1] - sp[0]) if sp else 0.0)
    # Extract 17-station canonical Xiphoid half-width profile from y_xiph_tip up to y=0.0
    xiph_len_norm = (y_xiph_tip_svg - y_xiph_jct_svg) / l_st_svg
    xiph_u = np.linspace(0.0, 1.0, 17)  # 0 = tip, 1 = xiphisternal root
    xiph_hw: List[float] = []
    for ux in xiph_u:
        yq = -xiph_len_norm * (1.0 - float(ux))
        sp = horizontal_span_at_y(stern_c, yq)
        xiph_hw.append(0.5 * (sp[1] - sp[0]) if sp else 0.0)

    # Extract exact C1..C4 discrete bars + monolithic C5..C10 costal-arch wings!
    # (path1615/path1631 are sternoclavicular articular discs above Manubrium, NOT costal cartilages!)
    cart_groups = {
        "C1": ["path1611", "path1613"],
        "C2": ["path1099", "path1101"],
        "C3": ["path1107", "path1109"],
        "C4": ["path1111", "path1113"],
    }
    wing_ids = ["path1103", "path1105"]  # Monolithic C5..C10 costal-arch wings (L/R)!

    cart_bars_canon: Dict[str, Dict] = {}
    all_cart_subpaths_c: List[np.ndarray] = []

    for cname, pids in cart_groups.items():
        side_cl = []
        side_hh = []
        raw_polys = []
        for pid in pids:
            subs = [to_canon(s) for s in paths[pid]]
            all_cart_subpaths_c.extend(subs)
            # Largest subpath is the outer contour
            outer = max(subs, key=lambda a: abs(poly_area(a)))
            raw_polys.append(outer)
            cl, hh = extract_bar_centerline_and_width(outer, 15)
            side_cl.append(np.asarray(cl))
            side_hh.append(np.asarray(hh))
        # Symmetrized bilateral consensus (L + mirrored R) / 2!
        avg_cl = 0.5 * (side_cl[0] + side_cl[1])
        avg_hh = 0.5 * (side_hh[0] + side_hh[1])
        cart_bars_canon[cname] = {
            "centerline_xy_norm": [[round(float(x), 4), round(float(y), 4)] for x, y in avg_cl],
            "half_height_norm": [round(float(h), 4) for h in avg_hh],
            "sternal_attach_y_norm": round(float(avg_cl[-1, 1]), 4),
            "sternal_attach_x_norm": round(float(avg_cl[-1, 0]), 4),
            "ccj_x_norm": round(float(avg_cl[0, 0]), 4),
            "ccj_y_norm": round(float(avg_cl[0, 1]), 4),
        }

    # Parse the two monolithic C6..C10 costal-arch wings (including any interior holes/windows!)
    wing_outer_polys: List[np.ndarray] = []
    wing_hole_polys: List[np.ndarray] = []
    for pid in wing_ids:
        subs = [to_canon(s) for s in paths[pid]]
        all_cart_subpaths_c.extend(subs)
        areas = [abs(poly_area(s)) for s in subs]
        imax = int(np.argmax(areas))
        for k, s in enumerate(subs):
            # Mirror right-side wing (x < 0) onto +X positive half-space for canonical comparison!
            sm = s.copy()
            if np.mean(sm[:, 0]) < 0.0:
                sm[:, 0] = -sm[:, 0]
            if k == imax:
                wing_outer_polys.append(sm)
            elif areas[k] > 1e-4:
                wing_hole_polys.append(sm)

    # Extract exact medial border (infrasternal arch line) & lateral notched border of the C6..C10 wing!
    wing_y_min = min(float(p[:, 1].min()) for p in wing_outer_polys)
    wing_y_max = max(float(p[:, 1].max()) for p in wing_outer_polys)
    wing_ys = np.linspace(wing_y_min + 0.02, wing_y_max - 0.02, 41)
    wing_medial_edge: List[List[float]] = []
    wing_lateral_edge: List[List[float]] = []
    for yq in wing_ys:
        spans = [horizontal_span_at_y([wp], float(yq)) for wp in wing_outer_polys]
        spans = [s for s in spans if s is not None]
        if spans:
            xm = float(np.mean([s[0] for s in spans]))
            xl = float(np.mean([s[1] for s in spans]))
            wing_medial_edge.append([round(xm, 4), round(float(yq), 4)])
            wing_lateral_edge.append([round(xl, 4), round(float(yq), 4)])

    # Compute infrasternal angle directly from the exact SVG medial arch edge!
    arr_m = np.asarray([pt for pt in wing_medial_edge if pt[1] < 0.02 and pt[1] > -0.78])
    wiki_infra_deg = 2.0 * math.degrees(math.atan(float(np.polyfit(-arr_m[:, 1], arr_m[:, 0], 1)[0])))

    # Rasterize canonical 512x512 reference masks in exact bounding box X in [-1.15, +1.15], Y in [-1.10, +1.20]
    X_BOX = (-1.15, 1.15)
    Y_BOX = (-1.10, 1.20)
    mask_sternum = rasterize_subpaths_evenodd(all_stern_c, X_BOX, Y_BOX, 512)
    mask_cart = rasterize_subpaths_evenodd(all_cart_subpaths_c, X_BOX, Y_BOX, 512)
    # Also create exact bilateral-symmetrized target masks!
    mask_sternum_sym = mask_sternum | mask_sternum[:, ::-1]
    mask_cart_sym = mask_cart | mask_cart[:, ::-1]

    # Analyze Gray's Anatomy Fig. 112 in the exact same canonical sternal frame!
    gray112_stats, gray112_mask, (g_cx, g_yjug, g_yxiph, g_lst) = analyze_gray112_reference(args.gray112)

    # Resample Gray 112 dark cartilage mask into the EXACT same 512x512 canonical sternal grid!
    gh, gw = gray112_mask.shape
    grid_x = np.linspace(X_BOX[0], X_BOX[1], 512)
    grid_y = np.linspace(Y_BOX[1], Y_BOX[0], 512)  # row 0 = top (+1.20), row 511 = bottom (-1.10)
    gx_px = np.clip(np.round(g_cx + grid_x * g_lst).astype(int), 0, gw - 1)
    gy_px = np.clip(np.round(g_yxiph - grid_y * g_lst).astype(int), 0, gh - 1)
    gray112_canon_mask = gray112_mask[np.ix_(gy_px, gx_px)]
    gray112_canon_sym = gray112_canon_mask | gray112_canon_mask[:, ::-1]

    # Measure natural inter-atlas agreement (Wiki SVG vs Gray's Fig. 112) as realistic SOTA ceiling!
    inter_wg = np.logical_and(mask_cart_sym, gray112_canon_sym).sum()
    union_wg = np.logical_or(mask_cart_sym, gray112_canon_sym).sum()
    wiki_vs_gray_iou = float(inter_wg) / max(1.0, float(union_wg))

    # Build canonical resampled wing outer contour (64 points) + hole contours for C++26 blueprint!
    wing_outer_resampled = [resample_closed_polygon(wp, 96) for wp in wing_outer_polys]
    wing_holes_resampled = [resample_closed_polygon(hp, 24) for hp in wing_hole_polys]

    blueprint = {
        "schema_version": 1,
        "canonical_frame": {
            "origin": "xiphisternal_junction (0.0, 0.0)",
            "jugular_notch": [0.0, 1.0],
            "grid_x_range": list(X_BOX),
            "grid_y_range": list(Y_BOX),
            "grid_resolution": 512,
        },
        "sources": {
            "wikipedia_svg": str(args.svg),
            "grays_fig112": str(args.gray112),
            "wiki_vs_gray112_cartilage_iou": round(wiki_vs_gray_iou, 4),
        },
        "sternum_profile": {
            "angle_of_louis_y_norm": round((y_xiph_jct_svg - y_manub_bot_svg) / l_st_svg, 4),
            "xiphoid_length_norm": round(xiph_len_norm, 4),
            "uy_samples": [round(float(u), 4) for u in sternum_uy],
            "half_width_norm": [round(float(w), 4) for w in sternum_hw],
            "xiphoid_u_samples": [round(float(u), 4) for u in xiph_u],
            "xiphoid_half_width_norm": [round(float(w), 4) for w in xiph_hw],
        },
        "costal_cartilages_c1_c5": cart_bars_canon,
        "costal_arch_wing_c6_c10": {
            "infrasternal_angle_deg_wiki": round(wiki_infra_deg, 1),
            "infrasternal_angle_deg_gray112": gray112_stats["infrasternal_angle_deg"],
            "y_span_norm": [round(wing_y_min, 4), round(wing_y_max, 4)],
            "medial_arch_edge_xy_norm": wing_medial_edge,
            "lateral_notched_edge_xy_norm": wing_lateral_edge,
            "left_wing_outer_96": [[round(float(x), 4), round(float(y), 4)] for x, y in wing_outer_resampled[0]],
            "right_wing_mirrored_96": [[round(float(x), 4), round(float(y), 4)] for x, y in wing_outer_resampled[1]],
            "interchondral_holes_24": [
                [[round(float(x), 4), round(float(y), 4)] for x, y in hp] for hp in wing_holes_resampled
            ],
        },
        "grays_fig112": gray112_stats,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(blueprint, indent=2) + "\n", encoding="utf-8")

    # Save exact 512x512 binary reference masks alongside blueprint in scratch for fast optimizer loading!
    mask_npz = args.out_plot.parent / "thorax_reference_masks_512.npz"
    np.savez_compressed(
        mask_npz,
        wiki_sternum=mask_sternum_sym,
        wiki_cart=mask_cart_sym,
        gray112_cart=gray112_canon_sym,
        x_range=np.array(X_BOX),
        y_range=np.array(Y_BOX),
    )

    # Render 3-panel visual verification plate:
    #   Left  : Exact parsed Wikipedia SVG vector polygons & landmarks (Sternum=gold, C1-C5=cyan, C6-C10 wing=lime, holes=red)
    #   Center: Gray's Anatomy Fig. 112 warped into identical canonical sternal frame (dark cartilages highlighted)
    #   Right : Direct Canonical Superposition (Wiki SVG vs Gray's Fig. 112 + extracted medial arch line & sternum profile)
    S = 512
    canvas = Image.new("RGB", (S * 3 + 40, S + 70), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)

    def c2p(pt, ox, oy):
        px = ox + (pt[0] - X_BOX[0]) / (X_BOX[1] - X_BOX[0]) * S
        py = oy + (Y_BOX[1] - pt[1]) / (Y_BOX[1] - Y_BOX[0]) * S
        return (px, py)

    # Panel 1: Rasterized Wiki SVG exact masks + vector contour strokes
    p1 = np.full((S, S, 3), (24, 28, 36), dtype=np.uint8)
    p1[mask_sternum] = (232, 198, 128)
    p1[mask_cart] = (175, 212, 232)
    canvas.paste(Image.fromarray(p1), (10, 50))
    for wp in wing_outer_polys:
        pts_l = [c2p(pt, 10, 50) for pt in wp]
        pts_r = [c2p((-pt[0], pt[1]), 10, 50) for pt in wp]
        draw.line(pts_l + [pts_l[0]], fill=(80, 255, 130), width=2)
    for hp in wing_hole_polys:
        pts_h = [c2p(pt, 10, 50) for pt in hp]
        draw.line(pts_h + [pts_h[0]], fill=(255, 90, 90), width=2)
    for cname, info in cart_bars_canon.items():
        cl = [c2p(pt, 10, 50) for pt in info["centerline_xy_norm"]]
        draw.line(cl, fill=(255, 220, 60), width=2)
    # Mark jugular (0,1), Louis, xiphisternal (0,0)
    for pt, col in [((0.0, 1.0), (255, 80, 80)), ((0.0, blueprint["sternum_profile"]["angle_of_louis_y_norm"]), (255, 180, 40)), ((0.0, 0.0), (80, 255, 120))]:
        px, py = c2p(pt, 10, 50)
        draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)

    # Panel 2: Gray's Fig. 112 warped to canonical frame + segmented cartilages
    im_g112 = np.asarray(Image.open(args.gray112).convert("L"), dtype=np.uint8)
    warped_g112 = im_g112[np.ix_(gy_px, gx_px)]
    p2 = np.stack([warped_g112, warped_g112, warped_g112], axis=-1)
    p2[gray112_canon_mask] = (p2[gray112_canon_mask].astype(np.float32) * 0.45 + np.array([40, 170, 230]) * 0.55).astype(np.uint8)
    canvas.paste(Image.fromarray(p2), (S + 20, 50))
    for yn, xn in gray112_stats["arch_medial_edge_norm"]:
        px, py = c2p((xn, yn), S + 20, 50)
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(255, 220, 40))

    # Panel 3: Direct Canonical Overlap (Green=Both Wiki & Gray112, Cyan=Wiki only, Magenta=Gray112 only)
    p3 = np.full((S, S, 3), (20, 24, 30), dtype=np.uint8)
    p3[mask_sternum_sym] = (210, 180, 115)
    both = mask_cart_sym & gray112_canon_sym
    w_only = mask_cart_sym & (~gray112_canon_sym)
    g_only = gray112_canon_sym & (~mask_cart_sym)
    p3[w_only] = (60, 185, 235)
    p3[g_only] = (215, 75, 165)
    p3[both] = (85, 235, 130)
    canvas.paste(Image.fromarray(p3), (2 * S + 30, 50))

    draw.text((14, 14), f"1. Wikipedia SVG Exact Vector Scan (Infra={wiki_infra_deg:.1f} deg, {len(wing_hole_polys)} holes)", fill=(235, 242, 250))
    draw.text((S + 24, 14), f"2. Gray's Fig. 112 Canonical Warp (Infra={gray112_stats['infrasternal_angle_deg']:.1f} deg)", fill=(235, 242, 250))
    draw.text((2 * S + 34, 14), f"3. Wiki vs Gray112 Consensus (Green=Both, IoU={wiki_vs_gray_iou:.3f})", fill=(235, 242, 250))

    args.out_plot.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out_plot)
    print(f"[scan] Wrote blueprint -> {args.out_json}")
    print(f"[scan] Wrote masks     -> {mask_npz}")
    print(f"[scan] Wrote scan plot -> {args.out_plot}")
    print(f"[scan] Wiki infrasternal={wiki_infra_deg:.1f} deg | Gray112 infrasternal={gray112_stats['infrasternal_angle_deg']:.1f} deg | Wiki<->Gray112 Cartilage IoU={wiki_vs_gray_iou:.3f}")
    print(f"[scan] Wing holes detected: {len(wing_hole_polys)} | Xiphoid length={xiph_len_norm:.3f}*L_st | Angle of Louis Y={blueprint['sternum_profile']['angle_of_louis_y_norm']:.3f}")
    for k, v in cart_bars_canon.items():
        print(f"  {k}: CCJ=({v['ccj_x_norm']:.3f}, {v['ccj_y_norm']:.3f}) -> Sternum=({v['sternal_attach_x_norm']:.3f}, {v['sternal_attach_y_norm']:.3f}) | mean_half_h={np.mean(v['half_height_norm']):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
