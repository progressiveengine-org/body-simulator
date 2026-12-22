#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Objective Silhouette IoU, Bidirectional Chamfer & Hausdorff-95 Evaluator (`eval_thorax_blueprint.py`).

Projects the live 3D `ThoracicCage` mesh (`Sternum`, `XiphoidProcess`, `HyalineCostalCartilages20`)
orthographically into the exact same canonical sternal frame (X=0 midline, Y=0 xiphisternal junction,
Y=1 jugular notch) as `scan_thorax_reference.py`, and computes strict quantitative shape-match
metrics against BOTH:
  1. Wikipedia SVG exact vector blueprint (`wiki_sternum`, `wiki_cart`)
  2. Gray's Anatomy Fig. 112 canonical cartilage segmentation (`gray112_cart`)
  3. Combined multi-atlas consensus union & lower costal arch zone (y <= 0.18, C5-C10 + Xiphoid)

Also outputs a side-by-side pixel-error map (Green=Match, Red=Model Excess, Blue=Missing Reference)
so every optimization step is quantitatively and visually auditable.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw


def load_thoracic_cage_parts(
    index_path: Path, bin_path: Path, view_key: str = "ThoracicCage", sex_t: float = 0.0
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Loads (verts_Nx3, tris_Mx3) per named part from the exported osteology binary bundle."""
    idx_data = json.loads(index_path.read_text(encoding="utf-8"))
    rec = None
    for entry in idx_data["meshes"]:
        if entry["key"] == view_key:
            rec = entry
            break
    if rec is None:
        raise ValueError(f"View {view_key!r} not found in {index_path}")

    nv = int(rec["num_verts"])
    ni = int(rec["num_indices"])
    morphable = bool(rec.get("morphable", False))
    off = int(rec["byte_offset"])
    raw_bin = bin_path.read_bytes()

    def deq(q_arr: np.ndarray, bmin: List[float], bmax: List[float]) -> np.ndarray:
        lo = np.asarray(bmin, dtype=np.float64)
        hi = np.asarray(bmax, dtype=np.float64)
        span = np.maximum(1e-5, hi - lo)
        return (lo + (q_arr.astype(np.float64) / 65535.0) * span)  # meters

    pf_q = np.frombuffer(raw_bin, dtype=np.uint16, count=3 * nv, offset=off).reshape(nv, 3)
    off += 6 * nv + 3 * nv  # pos_f + norm_f
    if morphable:
        pm_q = np.frombuffer(raw_bin, dtype=np.uint16, count=3 * nv, offset=off).reshape(nv, 3)
        off += 6 * nv + 3 * nv + 6 * nv  # pos_m + norm_m + pos_age
        pf = deq(pf_q, rec["bmin_f"], rec["bmax_f"])
        pm = deq(pm_q, rec["bmin_m"], rec["bmax_m"])
        pos = pf * (1.0 - sex_t) + pm * sex_t
    else:
        pos = deq(pf_q, rec["bmin_f"], rec["bmax_f"])
    off += 3 * nv  # mat, ao, jid
    if off & 3:
        off += 4 - (off & 3)
    indices = np.frombuffer(raw_bin, dtype=np.uint32, count=ni, offset=off).reshape(-1, 3)

    parts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for p in rec["parts"]:
        name = p[0]
        i0 = int(p[3]) // 3
        ic = int(p[4]) // 3
        parts[name] = (pos, indices[i0 : i0 + ic])
    return parts


def rasterize_triangles_ortho(
    verts_xy: np.ndarray,
    tris: np.ndarray,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    size: int = 512,
) -> np.ndarray:
    """Fast exact 2D orthographic triangle silhouette rasterizer using Pillow polygon fill."""
    x0, x1 = x_range
    y0, y1 = y_range
    sx = size / (x1 - x0)
    sy = size / (y1 - y0)
    px = (verts_xy[:, 0] - x0) * sx
    py = (y1 - verts_xy[:, 1]) * sy

    img = Image.new("1", (size, size), 0)
    draw = ImageDraw.Draw(img)
    # Project all triangles cleanly
    p0 = np.column_stack([px[tris[:, 0]], py[tris[:, 0]]])
    p1 = np.column_stack([px[tris[:, 1]], py[tris[:, 1]]])
    p2 = np.column_stack([px[tris[:, 2]], py[tris[:, 2]]])
    # Skip degenerate zero-area 2D triangles
    area2 = np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    keep = area2 > 0.02
    for a, b, c in zip(p0[keep], p1[keep], p2[keep]):
        draw.polygon([(float(a[0]), float(a[1])), (float(b[0]), float(b[1])), (float(c[0]), float(c[1]))], fill=1)
    return np.array(img, dtype=bool)


def mask_boundary_points(mask: np.ndarray) -> np.ndarray:
    """Returns (K, 2) array of (row, col) pixels on the 4-connected boundary of a boolean mask."""
    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.float32)
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = mask & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    edge = mask & (~interior)
    return np.argwhere(edge).astype(np.float32)


def chamfer_and_hd95_mm(
    m_pred: np.ndarray, m_ref: np.ndarray, px_to_mm: float
) -> Tuple[float, float, float]:
    """Computes IoU, bidirectional Chamfer distance (mm), and 95th-percentile Hausdorff distance (mm)."""
    inter = int(np.logical_and(m_pred, m_ref).sum())
    union = int(np.logical_or(m_pred, m_ref).sum())
    iou = float(inter) / max(1.0, float(union))

    bp = mask_boundary_points(m_pred)
    br = mask_boundary_points(m_ref)
    if len(bp) == 0 or len(br) == 0:
        return iou, 99.0, 99.0

    # Subsample boundaries gently if huge so brute-force squared distance matrix is instant (< 20 ms)
    if len(bp) > 1600:
        bp = bp[np.linspace(0, len(bp) - 1, 1600).astype(int)]
    if len(br) > 1600:
        br = br[np.linspace(0, len(br) - 1, 1600).astype(int)]

    d2 = ((bp[:, None, :] - br[None, :, :]) ** 2).sum(axis=2)
    d_p2r = np.sqrt(d2.min(axis=1)) * px_to_mm
    d_r2p = np.sqrt(d2.min(axis=0)) * px_to_mm
    chamfer = 0.5 * (float(d_p2r.mean()) + float(d_r2p.mean()))
    hd95 = float(np.percentile(np.concatenate([d_p2r, d_r2p]), 95.0))
    return iou, chamfer, hd95


def evaluate_model_against_blueprint(
    parts: Dict[str, Tuple[np.ndarray, np.ndarray]],
    masks_npz: Path,
    sex_label: str = "F28",
    out_plot: Path | None = None,
) -> Dict:
    ref = np.load(masks_npz)
    wiki_st = ref["wiki_sternum"].astype(bool)
    wiki_cc = ref["wiki_cart"].astype(bool)
    gray_cc = ref["gray112_cart"].astype(bool)
    x_range = (float(ref["x_range"][0]), float(ref["x_range"][1]))
    y_range = (float(ref["y_range"][0]), float(ref["y_range"][1]))
    S = wiki_st.shape[0]

    # Measure exact canonical sternal frame on our 3D model:
    #   cx = Sternum centroid X
    #   y_jug = Sternum suprasternal notch Y (within |x - cx| < 10 mm, max Y)
    #   y_xiph_jct = Sternum min Y (exact xiphisternal junction where XiphoidProcess attaches!)
    pos_st, tris_st = parts["Sternum"]
    used_st = np.unique(tris_st)
    v_st = pos_st[used_st]
    cx_m = float(0.5 * (v_st[:, 0].min() + v_st[:, 0].max()))
    mid_st = v_st[np.abs(v_st[:, 0] - cx_m) < 0.012]
    y_jug_m = float(mid_st[:, 1].max()) if len(mid_st) else float(v_st[:, 1].max())
    y_xiph_jct_m = float(v_st[:, 1].min())
    l_st_m = max(0.08, y_jug_m - y_xiph_jct_m)
    px_to_mm = ((x_range[1] - x_range[0]) * l_st_m * 1000.0) / float(S)

    def proj_xy(verts: np.ndarray) -> np.ndarray:
        return np.column_stack([(verts[:, 0] - cx_m) / l_st_m, (verts[:, 1] - y_xiph_jct_m) / l_st_m])

    # Rasterize our 3D Sternum + XiphoidProcess & HyalineCostalCartilages20 into the EXACT 512x512 canonical frame!
    mod_st = rasterize_triangles_ortho(proj_xy(pos_st), tris_st, x_range, y_range, S)
    if "XiphoidProcess" in parts:
        pos_xp, tris_xp = parts["XiphoidProcess"]
        mod_st |= rasterize_triangles_ortho(proj_xy(pos_xp), tris_xp, x_range, y_range, S)

    pos_cc, tris_cc = parts["HyalineCostalCartilages20"]
    mod_cc = rasterize_triangles_ortho(proj_xy(pos_cc), tris_cc, x_range, y_range, S)

    # Define Lower Costal Arch ROI (y_norm <= 0.18 -> C5..C10 wing & xiphisternal convergence!)
    row_cut = int(round((y_range[1] - 0.18) / (y_range[1] - y_range[0]) * S))
    roi_lower = np.zeros((S, S), dtype=bool)
    roi_lower[row_cut:, :] = True

    st_iou, st_ch, st_hd = chamfer_and_hd95_mm(mod_st, wiki_st, px_to_mm)
    w_iou, w_ch, w_hd = chamfer_and_hd95_mm(mod_cc, wiki_cc, px_to_mm)
    g_iou, g_ch, g_hd = chamfer_and_hd95_mm(mod_cc, gray_cc, px_to_mm)
    wl_iou, wl_ch, wl_hd = chamfer_and_hd95_mm(mod_cc & roi_lower, wiki_cc & roi_lower, px_to_mm)
    gl_iou, gl_ch, gl_hd = chamfer_and_hd95_mm(mod_cc & roi_lower, gray_cc & roi_lower, px_to_mm)
    # Multi-atlas union consensus (true anatomical overlap band between Wiki SVG & Gray's Fig. 112)
    cons_cc = wiki_cc | gray_cc
    c_iou, c_ch, c_hd = chamfer_and_hd95_mm(mod_cc, cons_cc, px_to_mm)

    metrics = {
        "sex": sex_label,
        "sternal_length_mm": round(l_st_m * 1000.0, 2),
        "sternum_xiphoid_vs_wiki": {"iou": round(st_iou, 4), "chamfer_mm": round(st_ch, 2), "hd95_mm": round(st_hd, 2)},
        "cartilages_vs_wiki": {"iou": round(w_iou, 4), "chamfer_mm": round(w_ch, 2), "hd95_mm": round(w_hd, 2)},
        "cartilages_vs_gray112": {"iou": round(g_iou, 4), "chamfer_mm": round(g_ch, 2), "hd95_mm": round(g_hd, 2)},
        "lower_arch_vs_wiki": {"iou": round(wl_iou, 4), "chamfer_mm": round(wl_ch, 2), "hd95_mm": round(wl_hd, 2)},
        "lower_arch_vs_gray112": {"iou": round(gl_iou, 4), "chamfer_mm": round(gl_ch, 2), "hd95_mm": round(gl_hd, 2)},
        "cartilages_vs_dual_atlas_envelope": {"iou": round(c_iou, 4), "chamfer_mm": round(c_ch, 2), "hd95_mm": round(c_hd, 2)},
    }

    if out_plot is not None:
        canvas = Image.new("RGB", (S * 3 + 40, S + 76), (16, 20, 26))
        draw = ImageDraw.Draw(canvas)

        def paint_diff(pred_m: np.ndarray, ref_m: np.ndarray, bg_st: np.ndarray | None = None) -> Image.Image:
            rgb = np.full((S, S, 3), (20, 24, 30), dtype=np.uint8)
            if bg_st is not None:
                rgb[bg_st] = (140, 120, 82)
            both = pred_m & ref_m
            excess = pred_m & (~ref_m)
            missing = ref_m & (~pred_m)
            rgb[missing] = (65, 145, 245)  # Blue = Missing reference anatomy
            rgb[excess] = (235, 75, 75)    # Red  = Model excess outside reference
            rgb[both] = (70, 230, 125)     # Green = Exact match!
            return Image.fromarray(rgb)

        canvas.paste(paint_diff(mod_st, wiki_st), (10, 52))
        canvas.paste(paint_diff(mod_cc, wiki_cc, mod_st), (S + 20, 52))
        canvas.paste(paint_diff(mod_cc, gray_cc, mod_st), (2 * S + 30, 52))

        draw.text((14, 12), f"[{sex_label}] Sternum+Xiphoid vs Wiki SVG", fill=(238, 244, 252))
        draw.text((14, 30), f"IoU={st_iou:.3f} | Chamfer={st_ch:.2f} mm | HD95={st_hd:.2f} mm", fill=(140, 235, 170))
        draw.text((S + 24, 12), f"[{sex_label}] Costal Cartilages vs Wiki SVG (G=Match R=Excess B=Miss)", fill=(238, 244, 252))
        draw.text((S + 24, 30), f"All IoU={w_iou:.3f} ({w_ch:.2f}mm) | Arch IoU={wl_iou:.3f} ({wl_ch:.2f}mm)", fill=(140, 235, 170))
        draw.text((2 * S + 34, 12), f"[{sex_label}] Costal Cartilages vs Gray's Fig. 112", fill=(238, 244, 252))
        draw.text((2 * S + 34, 30), f"All IoU={g_iou:.3f} ({g_ch:.2f}mm) | Arch IoU={gl_iou:.3f} ({gl_ch:.2f}mm)", fill=(140, 235, 170))

        out_plot.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_plot)

    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate 3D ThoracicCage silhouette IoU & Chamfer against digitized diagrams.")
    ap.add_argument("--index", type=Path, default=Path("tools/osteology_viewer/data/osteology_meshes_index.json"))
    ap.add_argument("--bin", type=Path, default=Path("tools/osteology_viewer/data/osteology_meshes.bin"))
    ap.add_argument(
        "--masks",
        type=Path,
        default=Path("/home/user/.gemini/antigravity/brain/78e8d063-fe78-4979-97cc-2bf74e2c0603/renders/native_studio/thorax_reference_masks_512.npz"),
    )
    ap.add_argument("--sex", choices=["F28", "M28"], default="F28")
    ap.add_argument(
        "--out-plot",
        type=Path,
        default=Path("/home/user/.gemini/antigravity/brain/78e8d063-fe78-4979-97cc-2bf74e2c0603/renders/native_studio/thorax_v28_baseline_vs_blueprint.png"),
    )
    args = ap.parse_args()

    sex_t = 0.0 if args.sex == "F28" else 1.0
    parts = load_thoracic_cage_parts(args.index, args.bin, "ThoracicCage", sex_t)
    m = evaluate_model_against_blueprint(parts, args.masks, args.sex, args.out_plot)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
