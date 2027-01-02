#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Automatic Hero Profile Fitter (BFAC0001 3D Head Sculpt + BENV0002 4-View Body Genotype).

Discovers available reference images under --hero-dir (recursively, ignoring
wrong iris/, wrong pose/, and unneeded/ folders), extracts clean alpha silhouette
contours, aligns eye-line/IPD/chin/sole scales automatically, solves regularized
C2-smooth analytical Gaussian/RBF sculpt parameters preserving eyelids and the
0.0000 mm neck collar with zero flipped triangles, and optimizes BENV0002 body
genotype scalars across all 4 views.

Outputs inside --out-dir:
  1. <preset>_head_profile_lock.png   (multi-panel RED=baseline vs CYAN=fitted + 10 mm grid + RMS table)
  2. <preset>_body_4view_lock.png     (4-panel RED vs CYAN + error table)
  3. <preset>_face_sculpt.cpp.snippet (ready-to-merge English ASCII C++ sculpt function)
  4. <preset>_body_genotype.txt       (ready-to-merge human_genotype.cpp block)
  5. <preset>_fit_observation.json    (strict ASCII JSON directly compatible with
     `bs::parse_algorithmic_observation_json()` in `src/core/photo_to_body_estimator.h`)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IGNORED_DIR_KEYS = ("wrong iris", "wrong pose", "unneeded")
FACE_LANDMARKS = ("eye_l", "eye_r", "nose_tip", "mouth_ctr", "chin_pt")


# ---------------------------------------------------------------------------
# Basic math and image helpers
# ---------------------------------------------------------------------------
def clamp01(x: np.ndarray | float) -> np.ndarray | float:
    return np.clip(x, 0.0, 1.0)


def smoothstep01(e0: float, e1: float, x: np.ndarray | float) -> np.ndarray | float:
    denom = max(1e-7, e1 - e0)
    t = np.clip((x - e0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_font(size: int):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def to_pascal_case(preset_id: str) -> str:
    parts = re.split(r"[^A-Za-z0-9]+", preset_id.strip())
    return "".join(p[:1].upper() + p[1:].lower() for p in parts if p)


def to_snake_ascii(preset_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", preset_id.strip()).strip("_").lower()
    return s or "hero"


# ---------------------------------------------------------------------------
# C++ source metadata parsing (preset genotype and identity)
# ---------------------------------------------------------------------------
def parse_genotype_preset(preset_id: str) -> Dict:
    """Parse HumanGenotype fields for preset_id from src/core/human_genotype.cpp."""
    path = os.path.join(REPO_ROOT, "src", "core", "human_genotype.cpp")
    info = {
        "preset_id": preset_id,
        "height_m": 1.70,
        "age_years": 23.0,
        "sex": "female",
        "snps": [1, 2, 2, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0],
        "markings": [0.10, 0.14, 0.0, 0.0, 0.0],
        "polygenic_muscle_z": 0.0,
        "polygenic_adiposity_z": 0.0,
        "polygenic_frame_z": 0.0,
        "found": False,
    }
    if not os.path.isfile(path):
        return info
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    # Match case block containing g.preset_id = "<preset_id>";
    blocks = re.split(r"(?=case\s+CharacterGenotypePreset::)", txt)
    target = None
    for blk in blocks:
        m_pid = re.search(r'g\.preset_id\s*=\s*"([^"]+)"', blk)
        if m_pid and m_pid.group(1).lower() == preset_id.lower():
            target = blk
            break
    if target is None:
        # Fallback match by alias in parse_character_genotype_preset
        m_alias = re.search(
            r'if\s*\([^)]*"(' + re.escape(preset_id.lower()) + r')"[^)]*\)\s*\{\s*out_preset\s*=\s*CharacterGenotypePreset::([A-Za-z0-9_]+)',
            txt,
            flags=re.IGNORECASE,
        )
        if m_alias:
            enum_name = m_alias.group(2)
            for blk in blocks:
                if f"CharacterGenotypePreset::{enum_name}:" in blk:
                    target = blk
                    break
    if target is None:
        return info
    info["found"] = True
    m_h = re.search(r"g\.height_m\s*=\s*([0-9.]+)", target)
    if m_h:
        info["height_m"] = float(m_h.group(1))
    m_age = re.search(r"g\.age_years\s*=\s*([0-9.]+)", target)
    if m_age:
        info["age_years"] = float(m_age.group(1))
    m_sex = re.search(r"g\.sex\s*=\s*BiologicalSex::(Male|Female)", target)
    if m_sex:
        info["sex"] = m_sex.group(1).lower()
    m_snps = re.search(r"g\.snps\s*=\s*\{([^}]+)\}", target)
    if m_snps:
        vals = [int(x.strip()) for x in m_snps.group(1).split(",") if x.strip().isdigit()]
        if len(vals) >= 17:
            info["snps"] = vals
    m_mk = re.search(r"g\.markings\s*=\s*\{([^}]+)\}", target)
    if m_mk:
        vals = [float(x.strip().rstrip("fF")) for x in m_mk.group(1).split(",") if x.strip()]
        if len(vals) >= 2:
            info["markings"] = vals
    for key in ("polygenic_muscle_z", "polygenic_adiposity_z", "polygenic_frame_z"):
        m_v = re.search(rf"g\.{key}\s*=\s*([-+0-9.eEfF]+)", target)
        if m_v:
            info[key] = float(m_v.group(1).rstrip("fF"))
    return info


def parse_facial_identity(preset_id: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Parse FacialIdentityParams and resting FACS for preset_id from face_morph_and_aging.cpp."""
    id_p = {
        "face_width": 0.0, "face_length": 0.0, "jaw_width": 0.0, "jaw_angle": 0.0,
        "chin_projection": 0.0, "cheekbone_height": 0.0, "cheekbone_width": 0.0,
        "brow_ridge": 0.0, "eye_depth": 0.0, "eye_size": 0.0, "eye_tilt": 0.0,
        "nose_bridge_height": 0.0, "nose_width": 0.0, "nose_length": 0.0,
        "nose_tip_tilt": 0.0, "mouth_width": 0.0, "upper_lip_fullness": 0.0,
        "lower_lip_fullness": 0.0, "ear_projection": 0.0,
    }
    facs = {
        "au1": 0.0, "au2": 0.0, "au4": 0.0, "au6": 0.0, "au7": 0.0,
        "au12_l": 0.0, "au12_r": 0.0, "au14": 0.0, "au15": 0.0,
        "au25": 0.0, "au26": 0.0,
    }
    path = os.path.join(REPO_ROOT, "src", "anatomy", "face", "face_morph_and_aging.cpp")
    if not os.path.isfile(path):
        return id_p, facs
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    pascal = to_pascal_case(preset_id)
    # Try matching enum name via parse_character_genotype_preset or direct pascal
    enum_name = pascal
    gen_txt_path = os.path.join(REPO_ROOT, "src", "core", "human_genotype.cpp")
    if os.path.isfile(gen_txt_path):
        gtxt = open(gen_txt_path, "r", encoding="utf-8", errors="replace").read()
        m_alias = re.search(
            r'if\s*\([^)]*"(' + re.escape(preset_id.lower()) + r')"[^)]*\)\s*\{\s*out_preset\s*=\s*CharacterGenotypePreset::([A-Za-z0-9_]+)',
            gtxt,
            flags=re.IGNORECASE,
        )
        if m_alias:
            enum_name = m_alias.group(2)
    m_case = re.search(
        r"case\s+CharacterGenotypePreset::" + re.escape(enum_name) + r"\s*:(.*?)break;",
        txt,
        flags=re.DOTALL,
    )
    if not m_case:
        return id_p, facs
    blk = m_case.group(1)
    field_map = {
        "face_width": "face_width", "face_length": "face_length", "jaw_width": "jaw_width",
        "jaw_angle": "jaw_angle", "chin_projection": "chin_projection",
        "cheekbone_height": "cheekbone_height", "cheekbone_width": "cheekbone_width",
        "brow_ridge": "brow_ridge", "eye_depth": "eye_depth", "eye_size": "eye_size",
        "eye_tilt": "eye_tilt", "nose_bridge_height": "nose_bridge_height",
        "nose_width": "nose_width", "nose_length": "nose_length",
        "nose_tip_tilt": "nose_tip_tilt", "mouth_width": "mouth_width",
        "upper_lip_fullness": "upper_lip_fullness", "lower_lip_fullness": "lower_lip_fullness",
        "ear_projection": "ear_projection",
    }
    for key, fld in field_map.items():
        m = re.search(rf"id\.{fld}\s*=\s*([-+0-9.eEfF]+)", blk)
        if m:
            id_p[key] = float(m.group(1).rstrip("fF"))
    facs_map = {
        "au1": "au1_inner_brow_raise", "au2": "au2_outer_brow_raise",
        "au4": "au4_brow_lowerer", "au6": "au6_cheek_raiser",
        "au7": "au7_lid_tightener", "au12_l": "au12_smile_l", "au12_r": "au12_smile_r",
        "au14": "au14_dimpler", "au15": "au15_frown",
        "au25": "au25_lips_part", "au26": "au26_jaw_drop",
    }
    for key, fld in facs_map.items():
        m = re.search(rf"facs\.{fld}\s*=\s*([-+0-9.eEfF]+)", blk)
        if m:
            facs[key] = float(m.group(1).rstrip("fF"))
    return id_p, facs


# ---------------------------------------------------------------------------
# Atlas binary loaders (BFAC0001 face + BENV0002 body)
# ---------------------------------------------------------------------------
def find_atlas_bin(magic: bytes, preferred_names: List[str]) -> str:
    search_dir = os.path.join(REPO_ROOT, "vault_staging", "bodyparts3d")
    for nm in preferred_names:
        cand = os.path.join(search_dir, nm)
        if os.path.isfile(cand):
            return cand
    if os.path.isdir(search_dir):
        for fn in sorted(os.listdir(search_dir)):
            if not fn.endswith(".bin"):
                continue
            cand = os.path.join(search_dir, fn)
            try:
                with open(cand, "rb") as fh:
                    if fh.read(8) == magic:
                        return cand
            except OSError:
                continue
    raise FileNotFoundError(f"Could not locate atlas binary with magic {magic!r} under {search_dir}")


def load_face_atlas(path: Optional[str] = None) -> Dict:
    if path is None:
        path = find_atlas_bin(b"BFAC0001", ["BFAC0001.bin", "bs_face_atlas.bin"])
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"BFAC0001":
            raise ValueError(f"Unexpected face atlas magic: {magic!r}")
        ver, rf_h, rm_h, age_y, age_o = struct.unpack("<Iffff", f.read(20))
        alen, = struct.unpack("<H", f.read(2))
        f.read(alen)
        nv, nt, sc_m, sc_a = struct.unpack("<IIff", f.read(16))

        def read_lm():
            vals = struct.unpack("<15f", f.read(60))
            return {k: np.array(vals[i * 3:(i + 1) * 3], dtype=np.float64)
                    for i, k in enumerate(FACE_LANDMARKS)}

        lm_f, lm_m, lm_a = read_lm(), read_lm(), read_lm()
        pos_f = np.frombuffer(f.read(nv * 3 * 4), dtype=np.float32).reshape(nv, 3).astype(np.float64)
        d_male = np.frombuffer(f.read(nv * 3 * 2), dtype=np.int16).reshape(nv, 3).astype(np.float64)
        d_age = np.frombuffer(f.read(nv * 3 * 2), dtype=np.int16).reshape(nv, 3).astype(np.float64)
        uv = np.frombuffer(f.read(nv * 2 * 4), dtype=np.float32).reshape(nv, 2).astype(np.float64)
        f.read(nv * 4)
        facs_w = np.frombuffer(f.read(nv * 8), dtype=np.uint8).reshape(nv, 8).astype(np.float64) / 255.0
        foll = np.frombuffer(f.read(nv * 4), dtype=np.uint8).reshape(nv, 4)
        tris = np.frombuffer(f.read(nt * 3 * 4), dtype=np.uint32).reshape(nt, 3).copy()
    return {
        "path": path, "ver": ver, "rf_h": rf_h, "rm_h": rm_h, "age_y": age_y, "age_o": age_o,
        "nv": nv, "nt": nt, "sc_m": sc_m, "sc_a": sc_a,
        "lm_f": lm_f, "lm_m": lm_m, "lm_a": lm_a,
        "pos_f": pos_f, "d_male": d_male, "d_age": d_age,
        "uv": uv, "facs_w": facs_w, "foll": foll, "tris": tris,
    }


def load_body_atlas(path: Optional[str] = None) -> Dict:
    if path is None:
        path = find_atlas_bin(b"BENV0002", ["BENV0002.bin", "bs_envelope_atlas.bin"])
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"BENV0002":
            raise ValueError(f"Unexpected body atlas magic: {magic!r}")
        ver, rf_h, rm_h, age_y, age_o = struct.unpack("<Iffff", f.read(20))
        alen, = struct.unpack("<H", f.read(2))
        f.read(alen)
        nv, nt = struct.unpack("<II", f.read(8))
        sc_m, sc_a, sc_lf, sc_hf, sc_lm, sc_hm = struct.unpack("<ffffff", f.read(24))
        pos_f = np.frombuffer(f.read(nv * 3 * 4), dtype=np.float32).reshape(nv, 3).astype(np.float64)
        d_male = np.frombuffer(f.read(nv * 3 * 2), dtype=np.int16).reshape(nv, 3).astype(np.float64)
        d_age = np.frombuffer(f.read(nv * 3 * 2), dtype=np.int16).reshape(nv, 3).astype(np.float64)
        d_lf = np.frombuffer(f.read(nv * 3 * 2), dtype=np.int16).reshape(nv, 3).astype(np.float64)
        d_hf = np.frombuffer(f.read(nv * 3 * 2), dtype=np.int16).reshape(nv, 3).astype(np.float64)
        d_lm = np.frombuffer(f.read(nv * 3 * 2), dtype=np.int16).reshape(nv, 3).astype(np.float64)
        d_hm = np.frombuffer(f.read(nv * 3 * 2), dtype=np.int16).reshape(nv, 3).astype(np.float64)
        jid_a = np.frombuffer(f.read(nv), dtype=np.uint8)
        jid_b = np.frombuffer(f.read(nv), dtype=np.uint8)
        jw_a = np.frombuffer(f.read(nv), dtype=np.uint8)
        part_region = np.frombuffer(f.read(nv), dtype=np.uint8)
        sat_region = np.frombuffer(f.read(nv), dtype=np.uint8)
        f.read(nv * 2)  # landmark_thin, crease_tether
        f.read(nv * 2)  # fiber
        tris = np.frombuffer(f.read(nt * 3 * 4), dtype=np.uint32).reshape(nt, 3).copy()
    # Precompute outward vertex normals from pos_f
    v0, v1, v2 = pos_f[tris[:, 0]], pos_f[tris[:, 1]], pos_f[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros((nv, 3), dtype=np.float64)
    for c in range(3):
        np.add.at(vn[:, c], tris[:, 0], fn[:, c])
        np.add.at(vn[:, c], tris[:, 1], fn[:, c])
        np.add.at(vn[:, c], tris[:, 2], fn[:, c])
    vn /= np.maximum(1e-9, np.linalg.norm(vn, axis=1, keepdims=True))
    # Ensure outward orientation on torso
    torso = (part_region == 0)
    outward_dot = np.median(vn[torso, 0] * pos_f[torso, 0] + vn[torso, 2] * pos_f[torso, 2])
    if outward_dot < 0.0:
        vn = -vn
    return {
        "path": path, "ver": ver, "rf_h": rf_h, "rm_h": rm_h, "age_y": age_y, "age_o": age_o,
        "nv": nv, "nt": nt, "sc_m": sc_m, "sc_a": sc_a,
        "sc_lf": sc_lf, "sc_hf": sc_hf, "sc_lm": sc_lm, "sc_hm": sc_hm,
        "pos_f": pos_f, "d_male": d_male, "d_age": d_age,
        "d_lf": d_lf, "d_hf": d_hf, "d_lm": d_lm, "d_hm": d_hm,
        "pr": part_region, "sat": sat_region, "tris": tris, "vn": vn,
    }


# ---------------------------------------------------------------------------
# Reference image discovery
# ---------------------------------------------------------------------------
def discover_hero_references(hero_dir: str) -> Dict[str, str]:
    """Recursively discover reference images, skipping ignored folders."""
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

    def score_2k_over_8k(fn: str) -> int:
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

    def score_attire(fn: str) -> int:
        lf = fn.lower()
        if any(k in lf for k in ("white_swim", "swimsuit", "swim-shorts", "swim_shorts")):
            return 0
        if "daily" in lf or "clothes" in lf:
            return 2
        return 1

    buckets: Dict[str, List[Tuple[Tuple[int, int], str]]] = {
        "head_front_hairless": [],
        "head_front_haired": [],
        "head_left_hairless": [],
        "head_right_hairless": [],
        "head_left_haired": [],
        "head_right_haired": [],
        "body_front": [],
        "body_back": [],
        "body_left": [],
        "body_right": [],
    }
    for p in all_files:
        fn = os.path.basename(p)
        lf = fn.lower()
        rel = os.path.relpath(p, hero_dir).replace("\\", "/").lower()
        if "iris" in lf or "eyebrow" in lf or "ear" in lf:
            continue
        is_hairless = "hairless" in lf or "hairless" in rel
        is_body = any(k in lf or k in rel for k in ("full_body", "swimsuit", "swim-shorts", "swim_shorts", "_body_", "body-part"))
        is_head = any(k in lf or k in rel for k in ("head", "face", "portrait")) and not is_body
        is_front = ("front" in lf or "front" in rel) and "back" not in lf and "left" not in lf and "right" not in lf and "side" not in lf
        is_back = "back" in lf or "back" in rel
        is_left = "left" in lf or "left" in rel
        is_right = "right" in lf or "right" in rel

        rank_2k = score_2k_over_8k(fn)
        rank_at = score_attire(fn)
        if is_head and is_front:
            key = "head_front_hairless" if is_hairless else "head_front_haired"
            buckets[key].append(((rank_2k, 0), p))
        elif is_head and is_hairless and is_left:
            buckets["head_left_hairless"].append(((rank_2k, 0), p))
        elif is_head and is_hairless and is_right:
            buckets["head_right_hairless"].append(((rank_2k, 0), p))
        elif is_head and is_left:
            buckets["head_left_haired"].append(((rank_2k, 0), p))
        elif is_head and is_right:
            buckets["head_right_haired"].append(((rank_2k, 0), p))
        elif is_body and is_front:
            buckets["body_front"].append(((rank_at, rank_2k), p))
        elif is_body and is_back:
            buckets["body_back"].append(((rank_at, rank_2k), p))
        elif is_body and is_left:
            buckets["body_left"].append(((rank_at, rank_2k), p))
        elif is_body and is_right:
            buckets["body_right"].append(((rank_at, rank_2k), p))

    found: Dict[str, str] = {}
    for k, items in buckets.items():
        if items:
            items.sort(key=lambda t: t[0])
            found[k] = items[0][1]
    return found


# ---------------------------------------------------------------------------
# Face landmark & silhouette extraction
# ---------------------------------------------------------------------------
def fast_alpha_components(mask: np.ndarray, ds: int = 8) -> np.ndarray:
    """Keep largest central connected component at 1/ds scale and upsample (fast)."""
    H, W = mask.shape
    h, w = H // ds, W // ds
    if h < 8 or w < 8:
        return mask
    m_s = mask[:h * ds, :w * ds].reshape(h, ds, w, ds).mean(axis=(1, 3)) > 0.30
    vis = np.zeros((h, w), dtype=bool)
    best: List[Tuple[int, int]] = []
    for sy in range(0, h, 2):
        for sx in range(int(w * 0.20), int(w * 0.80), 2):
            if not m_s[sy, sx] or vis[sy, sx]:
                continue
            q = [(sy, sx)]
            vis[sy, sx] = True
            pts_cc: List[Tuple[int, int]] = []
            head = 0
            while head < len(q):
                y, x = q[head]
                head += 1
                pts_cc.append((y, x))
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and m_s[ny, nx] and not vis[ny, nx]:
                        vis[ny, nx] = True
                        q.append((ny, nx))
            if len(pts_cc) > len(best):
                best = pts_cc
    if not best:
        return mask
    cc = np.zeros((h, w), dtype=bool)
    ys_c, xs_c = zip(*best)
    cc[ys_c, xs_c] = True
    for y in range(h):
        rx = np.where(cc[y])[0]
        if len(rx) >= 2:
            for i in range(len(rx) - 1):
                if 0 < rx[i + 1] - rx[i] <= 2:
                    cc[y, rx[i]:rx[i + 1] + 1] = True
    out = np.zeros_like(mask)
    out[:h * ds, :w * ds] = np.repeat(np.repeat(cc, ds, axis=0), ds, axis=1)
    return mask & out


def row_spans_vectorized(amask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-row alpha xmin, xmax, span width, and midpoint."""
    H, W = amask.shape
    row_any = amask.any(axis=1)
    xmin = np.argmax(amask, axis=1).astype(np.float32)
    xmax = (W - 1 - np.argmax(amask[:, ::-1], axis=1)).astype(np.float32)
    ws = np.where(row_any, xmax - xmin + 1.0, 0.0).astype(np.float32)
    mids = np.where(row_any, 0.5 * (xmin + xmax), np.nan).astype(np.float32)
    return xmin, xmax, ws, mids


def detect_front_face_landmarks(arr: np.ndarray, is_body_crop: bool = False) -> Dict:
    """Detect skull top, chin, face center, and symmetric eye pair on RGBA image."""
    H, W = arr.shape[:2]
    a = arr[..., 3] > 40 if arr.shape[2] == 4 else np.ones((H, W), dtype=bool)
    if np.any(a):
        a = fast_alpha_components(a, ds=8)
    ys = np.where(a.any(axis=1))[0]
    yt, yb = int(ys.min()), int(ys.max())
    Htot = max(1, yb - yt)

    # For a pre-cropped body head strip (~19% of body height), head+neck fill the strip.
    head_zone_h = int(0.90 * Htot) if is_body_crop else H
    y0 = yt
    y1 = min(H, yt + head_zone_h)
    asub = a[y0:y1]
    sub = arr[y0:y1]
    sh, sw = asub.shape[:2]

    xmins_s, xmaxs_s, ws, mids = row_spans_vectorized(asub)
    valid_rows = ws > 2.0

    # Crown top and forehead/temple face width (above ears)
    upper_n = max(5, int(0.35 * sh))
    w_upper_max = float(ws[:upper_n].max()) if np.any(valid_rows[:upper_n]) else float(ws.max())
    top_cand = np.where(ws >= 0.14 * w_upper_max)[0]
    top_y = int(top_cand[0]) if len(top_cand) else 0
    ya = min(sh - 1, top_y + int(0.16 * sh))
    yb_ = min(sh, max(ya + 2, top_y + int(0.34 * sh)))
    good_face = np.where((ws[ya:yb_] > 0.55 * w_upper_max) & (np.arange(ya, yb_) >= top_y + 4))[0] + ya
    if len(good_face) < 3:
        good_face = np.where(ws[top_y:yb_] > 0.45 * w_upper_max)[0] + top_y
    cx_face = float(np.nanmedian(mids[good_face])) if len(good_face) else 0.5 * sw
    face_w = float(np.median(ws[good_face])) if len(good_face) else 0.45 * sw
    # Skull height relative to temple face width (larger ratio on full-body crop with hair)
    skull_h_est = float(face_w * (1.56 if is_body_crop else 1.38))

    # Fast cropped pupil-pair detector (works for light Nordic & dark brown irises)
    ye0 = max(1, top_y + int(0.30 * skull_h_est))
    ye1 = min(sh - 2, top_y + int(0.68 * skull_h_est))
    xl0 = max(0, int(cx_face - 0.36 * face_w))
    xl1 = max(xl0 + 4, int(cx_face - 0.04 * face_w))
    xr0 = min(sw - 4, int(cx_face + 0.04 * face_w))
    xr1 = min(sw, int(cx_face + 0.36 * face_w))
    bw = max(8, xr1 - xl0)
    bh = max(8, ye1 - ye0)
    cbox = sub[ye0:ye1, xl0:xr1]
    abox = asub[ye0:ye1, xl0:xr1]
    Rb = cbox[..., 0].astype(np.float32)
    Gb = cbox[..., 1].astype(np.float32)
    Bb = cbox[..., 2].astype(np.float32)
    lum_b = 0.2126 * Rb + 0.7152 * Gb + 0.0722 * Bb
    br_b = Bb - Rb
    rg_b = Rb - Gb
    cx_loc = cx_face - xl0

    # Local pale-skin reference in left/right halves of eye box
    l_ref = 160.0
    r_ref = 160.0
    ml_all = abox[:, :max(2, int(cx_loc))]
    mr_all = abox[:, max(0, int(cx_loc)):]
    if np.any(ml_all):
        l_ref = float(np.percentile(lum_b[:, :max(2, int(cx_loc))][ml_all], 85))
    if np.any(mr_all):
        r_ref = float(np.percentile(lum_b[:, max(0, int(cx_loc)):][mr_all], 85))
    ref_l = max(80.0, l_ref)
    ref_r = max(80.0, r_ref)
    xx_b = np.arange(bw, dtype=np.float32)[None, :]
    ref_grid = np.where(xx_b < cx_loc, ref_l, ref_r)
    dark_rel = np.clip((ref_grid - lum_b) / ref_grid, 0.0, 1.0)
    abs_dark = np.clip((85.0 - lum_b) / 65.0, 0.0, 1.0)
    neutral = (
        np.clip(1.0 - np.abs(br_b + 4.0) / 34.0, 0.0, 1.0)
        * np.clip(1.0 - np.maximum(0.0, rg_b - 14.0) / 22.0, 0.0, 1.0)
    )
    eye_sc = np.where(abox, (dark_rel ** 1.5) * abs_dark * neutral, 0.0).astype(np.float32)

    def box_blur(img: np.ndarray, kx: int, ky: int) -> np.ndarray:
        p = np.pad(img, ((ky, ky), (kx, kx)), mode="edge")
        c = np.cumsum(np.cumsum(p, axis=0), axis=1)
        return (c[2 * ky:, 2 * kx:] - c[:-2 * ky, 2 * kx:] - c[2 * ky:, :-2 * kx] + c[:-2 * ky, :-2 * kx]) / ((2 * ky) * (2 * kx))

    rx = max(1, int(round(0.009 * face_w)))
    ry = max(1, int(round(0.006 * face_w)))
    eb = box_blur(eye_sc.astype(np.float64), rx, ry).astype(np.float32)

    # Symmetric pair search over small horizontal center shift and IPD range [0.36..0.50]*face_w
    cx_i = int(round(cx_loc))
    step_sh = max(1, int(0.006 * face_w))
    cx_shifts = np.arange(-int(0.03 * face_w), int(0.03 * face_w) + 1, step_sh, dtype=int)
    d_min = max(3, int(0.36 * face_w))
    d_max = max(d_min + 2, int(0.52 * face_w))
    d_vals = np.arange(d_min, d_max + 1, dtype=int)
    # Restrict y_rows to inside eye strip
    y_rows = np.arange(0, bh, dtype=int)
    tilt_rad = max(1, int(0.006 * face_w))
    dy_offs = np.arange(-tilt_rad, tilt_rad + 1, dtype=int)
    yL_base = np.clip(y_rows[:, None, None] + dy_offs[None, None, :], 0, bh - 1)
    yR_base = np.clip(y_rows[:, None, None] - dy_offs[None, None, :], 0, bh - 1)
    best = (-1.0, None)
    if len(cx_shifts) > 0 and len(d_vals) > 0:
        for cs in cx_shifts:
            cxi = cx_i + int(cs)
            xl_vals = cxi - d_vals // 2
            xr_vals = cxi + d_vals - d_vals // 2
            valid_x = (xl_vals >= 2) & (xr_vals < bw - 2)
            xl_c = np.clip(xl_vals, 2, bw - 3)
            xr_c = np.clip(xr_vals, 2, bw - 3)
            sL = eb[yL_base, xl_c[None, :, None]]
            sR = eb[yR_base, xr_c[None, :, None]]
            pair = np.minimum(sL, sR) * 1.85 + 0.15 * (sL + sR)
            bi = np.argmax(pair, axis=2)
            mx = np.take_along_axis(pair, bi[:, :, None], axis=2)[:, :, 0]
            mx[:, ~valid_x] = -1.0
            fi = int(np.argmax(mx))
            iy_b, id_b = divmod(fi, len(d_vals))
            if mx[iy_b, id_b] > best[0]:
                idy_b = int(bi[iy_b, id_b])
                yb_ = int(y_rows[iy_b])
                dyb_ = int(dy_offs[idy_b])
                best = (
                    float(mx[iy_b, id_b]),
                    (int(xl_c[id_b]), int(np.clip(yb_ + dyb_, 0, bh - 1)),
                     int(xr_c[id_b]), int(np.clip(yb_ - dyb_, 0, bh - 1))),
                )

    if best[1] is not None:
        xl_b, yl_b, xr_b, yr_b = best[1]
        rad_x = max(2, int(0.010 * face_w))
        rad_y = max(2, int(0.008 * face_w))

        def refine(ptx: int, pty: int) -> Tuple[float, float]:
            x0_, x1_ = max(0, ptx - rad_x), min(bw, ptx + rad_x + 1)
            y0_, y1_ = max(0, pty - rad_y), min(bh, pty + rad_y + 1)
            w = eye_sc[y0_:y1_, x0_:x1_]
            gy, gx = np.mgrid[y0_:y1_, x0_:x1_]
            s = max(1e-6, float(w.sum()))
            if s < 1e-3:
                return float(ptx), float(pty)
            return float(xl0 + (w * gx).sum() / s), float(ye0 + (w * gy).sum() / s)

        lx, ly = refine(xl_b, yl_b)
        rx_, ry_ = refine(xr_b, yr_b)
    else:
        lx = cx_face - 0.21 * face_w
        rx_ = cx_face + 0.21 * face_w
        ly = ry_ = top_y + 0.45 * skull_h_est

    ipd_px = float(math.hypot(rx_ - lx, ry_ - ly))
    eye_cy_s = 0.5 * (ly + ry_)
    eye_cx_s = 0.5 * (lx + rx_)

    # Anatomical chin line: eye_cy + 1.84 * IPD (close-up) / 1.72 (body crop), refined onto submental shadow.
    chin_mult = 1.72 if is_body_crop else 1.84
    chin_y_est = eye_cy_s + chin_mult * max(10.0, ipd_px)
    ch0 = int(max(eye_cy_s + 1.55 * ipd_px, top_y + 2.95 * ipd_px))
    ch1 = int(min(sh - 1, eye_cy_s + 2.05 * ipd_px))
    xc0 = max(0, int(eye_cx_s - 0.11 * face_w))
    xc1 = min(sw, int(eye_cx_s + 0.11 * face_w))
    if ch1 > ch0 + 6 and xc1 > xc0 + 4:
        strip_l = (0.2126 * sub[ch0:ch1, xc0:xc1, 0].astype(np.float32)
                   + 0.7152 * sub[ch0:ch1, xc0:xc1, 1].astype(np.float32)
                   + 0.0722 * sub[ch0:ch1, xc0:xc1, 2].astype(np.float32)).mean(axis=1)
        l_med = float(np.median(strip_l))
        l_min = float(strip_l.min())
        if l_med - l_min > 14.0:
            dark_rows = np.where(strip_l < l_min + 0.45 * (l_med - l_min))[0]
            if len(dark_rows) > 0:
                cand_chin = float(ch0 + int(dark_rows[0]))
                chin_y_s = cand_chin if abs(cand_chin - chin_y_est) <= 0.12 * ipd_px else float(chin_y_est)
            else:
                chin_y_s = float(chin_y_est)
        else:
            chin_y_s = float(chin_y_est)
    else:
        chin_y_s = float(chin_y_est)
    skull_h = max(30.0, float(chin_y_s - top_y))

    return {
        "y0": y0, "cx_face": cx_face, "face_w": face_w,
        "top_y": float(top_y + y0), "chin_y": float(chin_y_s + y0), "skull_h": skull_h,
        "eye_l": (lx, ly + y0), "eye_r": (rx_, ry_ + y0),
        "eye_cy": eye_cy_s + y0,
        "eye_cx": eye_cx_s,
        "ipd_px": ipd_px,
        "xmins": xmins_s, "xmaxs": xmaxs_s, "ws": ws, "mids": mids,
    }


def extract_front_head_contour(img_path: str, crop_body_head: bool = False) -> Dict:
    """Extract normalized front head silhouette half-widths and scale (returned in source image px)."""
    im_orig = Image.open(img_path).convert("RGBA")
    W0, H0 = im_orig.size
    if crop_body_head:
        arr_full = np.asarray(im_orig.resize((max(1, W0 // 4), max(1, H0 // 4)), Image.Resampling.BILINEAR))
        a_s = arr_full[..., 3] > 40
        ys_s = np.where(a_s.any(axis=1))[0]
        yt4, yb4 = int(ys_s.min()), int(ys_s.max())
        y0_crop = max(0, int(yt4 * 4) - 16)
        y1_full = min(H0, int((yt4 + 0.19 * (yb4 - yt4)) * 4))
        crop_im = im_orig.crop((0, y0_crop, W0, y1_full))
        sc = min(1.0, 1024.0 / max(crop_im.size))
        im = crop_im.resize((max(1, int(crop_im.size[0] * sc)), max(1, int(crop_im.size[1] * sc))), Image.Resampling.BILINEAR) if sc < 1.0 else crop_im
        sx = (crop_im.size[0] / im.size[0])
        sy = (crop_im.size[1] / im.size[1])
        y_off_orig = y0_crop
    else:
        sc = min(1.0, 1400.0 / max(W0, H0))
        im = im_orig.resize((max(1, int(W0 * sc)), max(1, int(H0 * sc))), Image.Resampling.BILINEAR) if sc < 1.0 else im_orig
        sx = W0 / im.size[0]
        sy = H0 / im.size[1]
        y_off_orig = 0
    arr = np.asarray(im, dtype=np.float32)
    H, W = arr.shape[:2]
    info = detect_front_face_landmarks(arr, is_body_crop=crop_body_head)

    a = arr[..., 3] > 40
    a = fast_alpha_components(a, ds=8)
    y_top = int(round(info["top_y"]))
    y_chin = int(round(info["chin_y"]))
    y_neck_end = min(H - 1, y_chin + int(0.14 * max(20.0, y_chin - y_top)))
    cx = info["eye_cx"]

    asub = a[y_top:y_neck_end + 1]
    xmins, xmaxs, ws, _ = row_spans_vectorized(asub)
    good = ws > 3.0
    rows_y = (np.where(good)[0] + y_top).astype(np.float64)
    hw_l = np.maximum(0.0, cx - xmins[good].astype(np.float64))
    hw_r = np.maximum(0.0, xmaxs[good].astype(np.float64) - cx)
    rows_hw = 0.5 * (hw_l + hw_r)

    info["preview_rgba"] = im
    info["scale_xy"] = (sx, sy)
    info["y_off_orig"] = y_off_orig
    info["crop_x0_orig"] = 0.0
    info["crop_y0_orig"] = float(y_off_orig)
    info["eye_cx"] = cx * sx
    info["eye_cy"] = (info["eye_cy"] + y_off_orig / sy) * sy
    info["eye_l"] = (info["eye_l"][0] * sx, (info["eye_l"][1] + y_off_orig / sy) * sy)
    info["eye_r"] = (info["eye_r"][0] * sx, (info["eye_r"][1] + y_off_orig / sy) * sy)
    info["top_y"] = y_off_orig + info["top_y"] * sy
    info["chin_y"] = y_off_orig + info["chin_y"] * sy
    info["skull_h"] = info["skull_h"] * sy
    info["face_w"] = info["face_w"] * sx
    info["ipd_px"] = float(math.hypot(
        (info["eye_r"][0] - info["eye_l"][0]),
        (info["eye_r"][1] - info["eye_l"][1]),
    ))
    info["contour_y"] = y_off_orig + rows_y * sy
    info["contour_hw"] = rows_hw * sx
    info["orig_size"] = (W0, H0)
    return info


def extract_side_head_contour(img_path: str, crop_body_head: bool = False) -> Dict:
    """Extract anterior and posterior sagittal profile curves from a side head view (source image px)."""
    im_orig = Image.open(img_path).convert("RGBA")
    W0, H0 = im_orig.size
    if crop_body_head:
        arr_s = np.asarray(im_orig.resize((max(1, W0 // 4), max(1, H0 // 4)), Image.Resampling.BILINEAR))
        a_s = arr_s[..., 3] > 40
        ys_s = np.where(a_s.any(axis=1))[0]
        yt4, yb4 = int(ys_s.min()), int(ys_s.max())
        y0_crop = max(0, int(yt4 * 4) - 16)
        y1_full = min(H0, int((yt4 + 0.19 * (yb4 - yt4)) * 4))
        crop_im = im_orig.crop((0, y0_crop, W0, y1_full))
        sc = min(1.0, 1024.0 / max(crop_im.size))
        im = crop_im.resize((max(1, int(crop_im.size[0] * sc)), max(1, int(crop_im.size[1] * sc))), Image.Resampling.BILINEAR) if sc < 1.0 else crop_im
        sx = crop_im.size[0] / im.size[0]
        sy = crop_im.size[1] / im.size[1]
        y_off_orig = y0_crop
    else:
        sc = min(1.0, 1400.0 / max(W0, H0))
        im = im_orig.resize((max(1, int(W0 * sc)), max(1, int(H0 * sc))), Image.Resampling.BILINEAR) if sc < 1.0 else im_orig
        sx = W0 / im.size[0]
        sy = H0 / im.size[1]
        y_off_orig = 0
    arr = np.asarray(im, dtype=np.float32)
    H, W = arr.shape[:2]
    a = arr[..., 3] > 40
    a = fast_alpha_components(a, ds=8)
    ys = np.where(a.any(axis=1))[0]
    yt, yb = int(ys.min()), int(ys.max())
    head_zone_h = int(0.90 * (yb - yt)) if crop_body_head else (yb - yt)
    y1 = min(H - 1, yt + head_zone_h)
    asub = a[yt:y1 + 1]
    sh, sw = asub.shape[:2]
    xmins_f, xmaxs_f, ws, _ = row_spans_vectorized(asub)
    xmins = np.where(ws > 2.0, xmins_f, np.nan).astype(np.float64)
    xmaxs = np.where(ws > 2.0, xmaxs_f, np.nan).astype(np.float64)
    ws_f = ws.astype(np.float64)
    w_max = float(np.max(ws_f[:max(5, int(0.70 * sh))])) if np.any(ws_f[:int(0.70 * sh)] > 0) else float(ws_f.max())
    top_cand = np.where(ws_f >= 0.15 * w_max)[0]
    top_y = int(top_cand[0]) if len(top_cand) else 0
    w_sm = np.convolve(ws_f, np.ones(7) / 7.0, mode="same")
    # Neck is always in the lower 55..92% of the head/crop span (for both full head and body top-19% crop)
    n0, n1 = (int(0.52 * sh), min(sh - 1, int(0.92 * sh)))
    cand = np.where(w_sm[n0:n1] > 0.12 * w_max)[0] + n0
    if len(cand) > 3:
        neck_y = int(cand[np.argmin(w_sm[cand])])
        neck_w = float(w_sm[neck_y])
        chin_y = neck_y
        for yy in range(neck_y, max(top_y + 10, neck_y - int(0.24 * sh)), -1):
            if ws_f[yy] > 1.18 * neck_w and ws_f[yy] > 0.50 * w_max:
                chin_y = yy
                break
    else:
        chin_y = int(0.72 * sh)
    skull_h = max(30.0, float(chin_y - top_y))

    # Facing direction: use filename cue (left/right) when unambiguous, else silhouette protrusion
    lf_base = os.path.basename(img_path).lower()
    if "left" in lf_base and "right" not in lf_base:
        facing_right = False
    elif "right" in lf_base and "left" not in lf_base:
        facing_right = True
    else:
        ym0 = top_y + int(0.32 * skull_h)
        ym1 = min(sh - 1, top_y + int(0.62 * skull_h))
        yf0 = top_y + int(0.12 * skull_h)
        yf1 = max(yf0 + 1, top_y + int(0.26 * skull_h))
        fh_x = float(np.nanmedian(0.5 * (xmins[yf0:yf1] + xmaxs[yf0:yf1])))
        mid_right = float(np.nanpercentile(xmaxs[ym0:ym1], 92) - fh_x)
        mid_left = float(fh_x - np.nanpercentile(xmins[ym0:ym1], 8))
        facing_right = mid_right >= mid_left

    # Locate side-view eye dark core inside anterior 42% of head width around 41..54% of skull_h
    eye_y = top_y + 0.480 * skull_h
    ey0 = max(0, top_y + int(0.40 * skull_h))
    ey1 = max(ey0 + 2, min(sh, top_y + int(0.55 * skull_h)))
    xm_row = np.nanmedian(xmins[ey0:ey1]) if np.any(~np.isnan(xmins[ey0:ey1])) else 0.0
    xM_row = np.nanmedian(xmaxs[ey0:ey1]) if np.any(~np.isnan(xmaxs[ey0:ey1])) else float(sw)
    w_band = max(10.0, xM_row - xm_row)
    if facing_right:
        eye_x = float(xM_row - 0.14 * w_band)
        ex0 = max(0, int(xM_row - 0.44 * w_band))
        ex1 = min(sw, int(xM_row - 0.02 * w_band))
    else:
        eye_x = float(xm_row + 0.14 * w_band)
        ex0 = max(0, int(xm_row + 0.02 * w_band))
        ex1 = min(sw, int(xm_row + 0.44 * w_band))
    if ex1 > ex0 + 2 and ey1 > ey0 + 2:
        sub_e = arr[ey0:ey1, ex0:ex1]
        al_e = sub_e[..., 3] > 40
        lum_e = 0.2126 * sub_e[..., 0] + 0.7152 * sub_e[..., 1] + 0.0722 * sub_e[..., 2]
        br_e = sub_e[..., 2] - sub_e[..., 0]
        rg_e = sub_e[..., 0] - sub_e[..., 1]
        sc_e = np.where(
            al_e,
            (np.clip((95.0 - lum_e) / 80.0, 0.0, 1.0) ** 1.6)
            * np.clip(1.0 - np.abs(br_e + 4.0) / 34.0, 0.0, 1.0)
            * np.clip(1.0 - np.maximum(0.0, rg_e - 14.0) / 20.0, 0.0, 1.0),
            0.0,
        )
        if sc_e.max() > 0.08:
            iy_e, ix_e = np.unravel_index(int(np.argmax(sc_e)), sc_e.shape)
            eye_x = float(ex0 + ix_e)
            eye_y = float(ey0 + iy_e)
    y_rows_orig = y_off_orig + (yt + np.arange(sh)) * sy
    return {
        "facing_right": facing_right,
        "top_y": float(y_off_orig + (yt + top_y) * sy),
        "chin_y": float(y_off_orig + (yt + chin_y) * sy),
        "skull_h": skull_h * sy,
        "eye_x": eye_x * sx,
        "eye_y": float(y_off_orig + (yt + eye_y) * sy),
        "xmins": xmins * sx,
        "xmaxs": xmaxs * sx,
        "y_rows_orig": y_rows_orig,
        "y_offset": float(y_off_orig + yt * sy),
        "scale_y_step": float(sy),
        "preview_rgba": im,
        "scale_xy": (sx, sy),
        "crop_x0_orig": 0.0,
        "crop_y0_orig": float(y_off_orig),
        "orig_size": (W0, H0),
    }


# ---------------------------------------------------------------------------
# BFAC0001 baseline face builder (mirrors face_assembly + face_morph_and_aging)
# ---------------------------------------------------------------------------
def build_face_baseline(fa: Dict, preset_info: Dict, is_male: bool) -> Dict:
    """Build exact BFAC0001 baseline mesh + collar + protection masks."""
    height_m = float(preset_info["height_m"])
    age_f = float(preset_info["age_years"])
    sex_t = 1.0 if is_male else 0.0
    age_t = float(clamp01((age_f - fa["age_y"]) / max(1.0, fa["age_o"] - fa["age_y"])))
    ref_h = fa["rm_h"] if is_male else fa["rf_h"]
    h_scale = float(np.clip(height_m / max(0.5, ref_h), 0.78, 1.30))

    def interp_lm(key: str) -> np.ndarray:
        return (fa["lm_f"][key] + (fa["lm_m"][key] - fa["lm_f"][key]) * sex_t
                + (fa["lm_a"][key] - fa["lm_f"][key]) * age_t) * h_scale

    eye_l = interp_lm("eye_l")
    eye_r = interp_lm("eye_r")
    nose_tip = interp_lm("nose_tip")
    mouth_ctr = interp_lm("mouth_ctr")
    chin_pt = interp_lm("chin_pt")

    id_p, facs = parse_facial_identity(preset_info["preset_id"])
    eye_dz = (-0.0032 * np.clip(id_p["eye_depth"], -1.0, 1.0)) * h_scale
    eye_dx = 0.0020 * np.clip(id_p["face_width"], -1.0, 1.0) * h_scale
    eye_l = eye_l + np.array([eye_dx, 0.0, eye_dz])
    eye_r = eye_r - np.array([eye_dx, 0.0, eye_dz])

    head_c = np.array([0.0, 0.5 * (eye_l[1] + eye_r[1]) - 0.012 * h_scale, 0.5 * (eye_l[2] + eye_r[2]) - 0.068 * h_scale])
    pts = (fa["pos_f"] + fa["d_male"] * fa["sc_m"] * sex_t + fa["d_age"] * fa["sc_a"] * age_t) * h_scale
    neck_y_min = float(pts[:, 1].min())

    # kHeadPropScale = 1.095 above neck collar
    k_head_prop = 1.095
    head_anchor = np.array([0.0, neck_y_min, head_c[2]])
    w_sc = smoothstep01(0.014 * h_scale, 0.068 * h_scale, pts[:, 1] - neck_y_min)
    pts = head_anchor + (pts - head_anchor) * (1.0 + (k_head_prop - 1.0) * w_sc[:, None])

    def sc_lm(v: np.ndarray) -> np.ndarray:
        w = float(smoothstep01(0.014 * h_scale, 0.068 * h_scale, v[1] - neck_y_min))
        return head_anchor + (v - head_anchor) * (1.0 + (k_head_prop - 1.0) * w)

    eye_l = sc_lm(eye_l)
    eye_r = sc_lm(eye_r)
    nose_tip = sc_lm(nose_tip)
    mouth_ctr = sc_lm(mouth_ctr)
    chin_pt = sc_lm(chin_pt)
    head_c = np.array([0.0, 0.5 * (eye_l[1] + eye_r[1]) - 0.012 * h_scale, 0.5 * (eye_l[2] + eye_r[2]) - 0.068 * h_scale])

    eye_y = float(0.5 * (eye_l[1] + eye_r[1]))
    eye_x = float(0.5 * (abs(eye_l[0]) + abs(eye_r[0])))

    # Neck collar boundary vertices (edges appearing exactly once in mesh)
    tris = fa["tris"]
    e_all = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e_all = np.sort(e_all, axis=1)
    e_keys = e_all[:, 0].astype(np.int64) * fa["nv"] + e_all[:, 1].astype(np.int64)
    uniq, counts = np.unique(e_keys, return_counts=True)
    b_edges = uniq[counts == 1]
    is_collar = np.zeros(fa["nv"], dtype=bool)
    if len(b_edges) > 0:
        ca = (b_edges // fa["nv"]).astype(np.int64)
        cb = (b_edges % fa["nv"]).astype(np.int64)
        is_collar[ca] = True
        is_collar[cb] = True
    collar_pts = pts[is_collar]

    # w_head_zone fade to 0 at collar
    collar_fade_max = 0.036 * h_scale
    w_head_zone = np.ones(fa["nv"], dtype=np.float64)
    w_head_zone[is_collar] = 0.0
    low_mask = (~is_collar) & (pts[:, 1] < eye_y - 0.020 * h_scale)
    low_idx = np.where(low_mask)[0]
    if len(low_idx) > 0 and len(collar_pts) > 0:
        for s0 in range(0, len(low_idx), 2048):
            sl = low_idx[s0:s0 + 2048]
            d2 = np.min(np.sum((pts[sl, None, :] - collar_pts[None, :, :]) ** 2, axis=2), axis=1)
            nm = d2 < (collar_fade_max ** 2)
            w_head_zone[sl[nm]] = smoothstep01(0.008 * h_scale, collar_fade_max, np.sqrt(d2[nm]))

    # Apply 20 identity axes + FACS (vectorized baseline)
    fy = fa["facs_w"]
    w_jaw, w_lid_up, w_lid_lo, w_brow, w_cheek, w_corner, w_lips, w_ear = [fy[:, k] for k in range(8)]
    x = pts[:, 0].copy()
    y = pts[:, 1].copy()
    z = pts[:, 2].copy()
    sx = np.where(x >= 0.0, 1.0, -1.0)
    ax = np.abs(x)
    head_c_z = head_c[2]
    ant_mask = smoothstep01(head_c_z - 0.015 * h_scale, head_c_z + 0.045 * h_scale, z)
    w_h = w_head_zone * ant_mask

    # 1. face_width & face_length
    x *= 1.0 + 0.055 * id_p["face_width"] * w_head_zone
    fl_c = id_p["face_length"]
    y += 0.010 * fl_c * w_head_zone * ((y - eye_y) / (0.11 * h_scale))
    if fl_c < -0.02:
        lo_third = 1.0 - smoothstep01(chin_pt[1] - 0.015 * h_scale, nose_tip[1] + 0.008 * h_scale, y)
        y += (-fl_c) * 0.0255 * lo_third * w_head_zone * h_scale

    # 2. jaw_width, jaw_angle, chin_projection
    jaw_lat = smoothstep01(0.022 * h_scale, 0.055 * h_scale, ax)
    chin_w = np.exp(-(ax / (0.024 * h_scale)) ** 2) * (1.0 - smoothstep01(chin_pt[1], mouth_ctr[1] - 0.005 * h_scale, y))
    x += sx * 0.0085 * id_p["jaw_width"] * w_jaw * jaw_lat * h_scale
    y -= 0.0045 * id_p["jaw_angle"] * w_jaw * jaw_lat * h_scale
    z += 0.0070 * id_p["chin_projection"] * w_jaw * chin_w * h_scale

    # 3. cheekbone
    zyg_w = np.exp(-((ax - 0.052 * h_scale) / (0.024 * h_scale)) ** 2) * np.exp(-((y - (eye_y - 0.022 * h_scale)) / (0.022 * h_scale)) ** 2) * ant_mask
    y += 0.0050 * id_p["cheekbone_height"] * zyg_w * h_scale
    x += sx * 0.0065 * id_p["cheekbone_width"] * zyg_w * h_scale
    z += 0.0050 * (0.6 * id_p["cheekbone_width"] + 0.4 * id_p["cheekbone_height"]) * zyg_w * h_scale

    # 4. brow_ridge
    z += 0.0045 * id_p["brow_ridge"] * w_brow * w_head_zone * h_scale

    # 5. orbital & eye axes
    orb_w = np.exp(-((ax - eye_x) / (0.024 * h_scale)) ** 2) * np.exp(-((y - eye_y) / (0.018 * h_scale)) ** 2) * ant_mask
    lat_eye = smoothstep01(eye_x - 0.004 * h_scale, eye_x + 0.016 * h_scale, ax)
    eye_ctr_w = np.exp(-((ax - eye_x) / (0.0115 * h_scale)) ** 2)
    z += eye_dz * orb_w * w_head_zone
    y += 0.0026 * id_p["eye_tilt"] * lat_eye * (w_lid_up + w_lid_lo) * h_scale
    y += (0.0044 + 0.0012 * eye_ctr_w) * id_p["eye_size"] * (w_lid_up - w_lid_lo) * h_scale
    x += sx * 0.00045 * id_p["eye_size"] * lat_eye * (w_lid_up + w_lid_lo) * h_scale

    # 6. nose
    nose_br = np.exp(-(ax / (0.015 * h_scale)) ** 2) * smoothstep01(nose_tip[1] - 0.008 * h_scale, eye_y + 0.004 * h_scale, y) * (1.0 - smoothstep01(eye_y + 0.004 * h_scale, eye_y + 0.020 * h_scale, y)) * ant_mask
    nose_al = np.exp(-((y - nose_tip[1]) / (0.016 * h_scale)) ** 2) * np.exp(-(ax / (0.024 * h_scale)) ** 2) * ant_mask
    z += 0.0052 * id_p["nose_bridge_height"] * nose_br * h_scale
    x += sx * 0.0028 * id_p["nose_width"] * nose_br * smoothstep01(0.002 * h_scale, 0.012 * h_scale, ax) * h_scale
    x += sx * 0.0052 * id_p["nose_width"] * nose_al * smoothstep01(0.003 * h_scale, 0.014 * h_scale, ax) * h_scale
    y -= 0.0062 * id_p["nose_length"] * nose_al * h_scale
    y += 0.0038 * id_p["nose_tip_tilt"] * nose_al * (1.0 - smoothstep01(0.006 * h_scale, 0.016 * h_scale, ax)) * h_scale

    # 7. lips & mouth
    is_up = smoothstep01(mouth_ctr[1] - 0.002 * h_scale, mouth_ctr[1] + 0.004 * h_scale, y)
    is_lo = 1.0 - is_up
    lat_lip_taper = smoothstep01(0.015 * h_scale, 0.028 * h_scale, ax)
    z += (0.0034 * id_p["upper_lip_fullness"] + 0.00092 * np.exp(-((ax - 0.0062 * h_scale) / (0.0042 * h_scale)) ** 2)
          - 0.00065 * lat_lip_taper) * w_lips * is_up * h_scale
    y += (0.0018 * id_p["upper_lip_fullness"] + 0.00098 * np.exp(-((ax - 0.0062 * h_scale) / (0.0042 * h_scale)) ** 2)
          - 0.00032 * np.exp(-(ax / (0.0036 * h_scale)) ** 2)) * w_lips * is_up * h_scale
    z += (0.0036 * id_p["lower_lip_fullness"] + 0.00080 * np.exp(-(ax / (0.014 * h_scale)) ** 2)
          - 0.00060 * lat_lip_taper) * w_lips * is_lo * h_scale
    y -= 0.0020 * id_p["lower_lip_fullness"] * (1.0 - 0.30 * lat_lip_taper) * w_lips * is_lo * h_scale
    x += sx * 0.0128 * id_p["mouth_width"] * w_lips * smoothstep01(0.004 * h_scale, 0.024 * h_scale, ax) * h_scale
    if facs["au25"] < 0.02 and facs["au26"] < 0.02:
        near_stom = np.exp(-((y - mouth_ctr[1]) / (0.0064 * h_scale)) ** 2) * (1.0 - smoothstep01(0.025 * h_scale, 0.040 * h_scale, ax))
        y += (mouth_ctr[1] - y) * 0.56 * near_stom * w_lips

    # 8. ear_projection
    x += sx * (0.0055 * id_p["ear_projection"] - 0.0018) * w_ear * h_scale
    y += 0.0015 * w_ear * h_scale

    # 9. FACS AU6 cheek raiser & AU12 smile pull
    if facs["au6"] > 0.01 or facs["au12_l"] > 0.01 or facs["au12_r"] > 0.01:
        y += (0.0046 * facs["au6"] * w_cheek + 0.0026 * facs["au6"] * w_lid_lo) * w_head_zone * h_scale
        z += 0.0030 * facs["au6"] * w_cheek * w_head_zone * h_scale
        sm_s = np.where(sx >= 0.0, facs["au12_l"], facs["au12_r"])
        lat_m = smoothstep01(0.010 * h_scale, 0.028 * h_scale, ax)
        w_pull = np.clip(w_corner * 0.85 + w_lips * 0.45 * lat_m, 0.0, 1.0) * w_head_zone
        y += 0.0068 * sm_s * w_pull * h_scale
        x += sx * 0.0058 * sm_s * w_pull * h_scale
        z -= 0.0038 * sm_s * w_pull * h_scale

    # Compute accurate geometric ear mask (matching face_hero_sculpts.cpp post_w)
    w_ear_geo = np.zeros(fa["nv"], dtype=np.float64)
    for sgn in (-1.0, 1.0):
        m_side = (w_ear > 0.25) & (np.sign(x) == sgn)
        if m_side.sum() < 15:
            continue
        ev_x, ev_y, ev_z = x[m_side], y[m_side], z[m_side]
        x_hinge_abs = float(np.abs(ev_x).min())
        y_min_e, y_max_e = float(ev_y.min()), float(ev_y.max())
        z_post_e, z_ant_e = float(ev_z.min()), float(ev_z.max())
        post_w = (
            smoothstep01(x_hinge_abs - 0.002 * h_scale, x_hinge_abs + 0.004 * h_scale, np.abs(x))
            * smoothstep01(y_min_e - 0.004 * h_scale, y_min_e + 0.012 * h_scale, y)
            * (1.0 - smoothstep01(y_max_e - 0.002 * h_scale, y_max_e + 0.014 * h_scale, y))
            * smoothstep01(z_post_e - 0.016 * h_scale, z_post_e - 0.003 * h_scale, z)
            * (1.0 - smoothstep01(z_ant_e - 0.002 * h_scale, z_ant_e + 0.006 * h_scale, z))
        )
        w_ear_geo = np.maximum(w_ear_geo, np.maximum(w_ear, post_w) * (np.sign(x) == sgn))

    pts_base = np.column_stack([x, y, z])
    # Recompute baseline smooth normals
    v0, v1, v2 = pts_base[tris[:, 0]], pts_base[tris[:, 1]], pts_base[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    nrm = np.zeros_like(pts_base)
    for c in range(3):
        np.add.at(nrm[:, c], tris[:, 0], fn[:, c])
        np.add.at(nrm[:, c], tris[:, 1], fn[:, c])
        np.add.at(nrm[:, c], tris[:, 2], fn[:, c])
    nrm /= np.maximum(1e-9, np.linalg.norm(nrm, axis=1, keepdims=True))

    # Smooth C2 eyelid protection (wide window avoids cliff flips while keeping eyelids locked)
    lid_sum = w_lid_up + w_lid_lo
    eye_keep = 1.0 - smoothstep01(0.05, 0.85, lid_sum)

    return {
        "pts": pts_base, "eye_l": eye_l, "eye_r": eye_r, "nose_tip": nose_tip,
        "mouth_ctr": mouth_ctr, "chin_pt": chin_pt, "head_c": head_c,
        "h_scale": h_scale, "eye_y": eye_y, "eye_x": eye_x,
        "is_collar": is_collar, "w_head_zone": w_head_zone, "eye_keep": eye_keep,
        "fy": fy, "raw_nrm": nrm, "ant_mask": ant_mask, "w_ear": w_ear_geo,
        "w_lid_up": w_lid_up, "w_lid_lo": w_lid_lo, "w_lips": w_lips, "w_corner": w_corner,
        "tris": tris,
    }


# ---------------------------------------------------------------------------
# Analytical C2-smooth macro + Gaussian sculpt basis & regularized solver
# ---------------------------------------------------------------------------
def build_sculpt_basis_defs(st: Dict, pts_ref: Optional[np.ndarray] = None) -> List[Dict]:
    """Define 5 macro C2 cranium/face features + 14 anatomically anchored Gaussians."""
    hs = st["h_scale"]
    ey = st["eye_y"]
    pts = st["pts"] if pts_ref is None else pts_ref
    hc_z = st["head_c"][2]
    ax = np.abs(pts[:, 0]) / hs
    dy = (ey - pts[:, 1]) / hs
    dz = (pts[:, 2] - hc_z) / hs
    nose_dy = (ey - st["nose_tip"][1]) / hs
    mouth_dy = (ey - st["mouth_ctr"][1]) / hs
    chin_dy = (ey - st["chin_pt"][1]) / hs
    face = (~st["is_collar"]) & (st["fy"][:, 7] < 0.30)

    def sdz(cond: np.ndarray, fallback: float) -> float:
        m = cond & face
        return float(np.percentile(dz[m], 88)) if m.sum() >= 3 else fallback

    dz_fh = sdz((ax < 0.03) & (np.abs(dy + 0.050) < 0.018) & (dz > 0.01), 0.088)
    dz_brow = sdz((ax < 0.03) & (np.abs(dy + 0.022) < 0.012) & (dz > 0.01), 0.095)
    dz_nbr = sdz((ax < 0.014) & (np.abs(dy - 0.022) < 0.010) & (dz > 0.02), 0.095)
    dz_ntip = sdz((ax < 0.014) & (np.abs(dy - nose_dy) < 0.012) & (dz > 0.04), 0.115)
    dz_sn = sdz((ax < 0.014) & (np.abs(dy - (mouth_dy - 0.014)) < 0.008) & (dz > 0.03), 0.095)
    dz_mouth = sdz((ax < 0.024) & (np.abs(dy - mouth_dy) < 0.012) & (dz > 0.03), 0.092)
    dz_zyg = sdz((np.abs(ax - 0.052) < 0.018) & (np.abs(dy - 0.035) < 0.016) & (dz > 0.00), 0.065)
    dz_buc = sdz((np.abs(ax - 0.054) < 0.018) & (np.abs(dy - 0.058) < 0.016) & (dz > -0.01), 0.048)
    dz_gon = sdz((np.abs(ax - 0.058) < 0.018) & (np.abs(dy - 0.084) < 0.016), 0.015)
    dz_chin = sdz((ax < 0.022) & (np.abs(dy - (chin_dy - 0.010)) < 0.012) & (dz > 0.00), 0.065)
    dz_ment = sdz((ax < 0.022) & (np.abs(dy - (chin_dy + 0.002)) < 0.010) & (dz > 0.00), 0.045)
    dz_temp = sdz((np.abs(ax - 0.068) < 0.018) & (np.abs(dy + 0.030) < 0.020), 0.035)

    defs = [
        {"name": "macro_upper_lat_x", "macro_idx": 0, "allow_dx": True, "allow_dy": False, "allow_dz": False},
        {"name": "macro_crown_y",     "macro_idx": 1, "allow_dx": False, "allow_dy": True, "allow_dz": False},
        {"name": "macro_occiput_z",   "macro_idx": 2, "allow_dx": False, "allow_dy": False, "allow_dz": True},
        {"name": "macro_forehead_z",  "macro_idx": 3, "allow_dx": False, "allow_dy": False, "allow_dz": True},
        {"name": "macro_lower_y",     "macro_idx": 4, "allow_dx": False, "allow_dy": True, "allow_dz": False},
    ]
    gdefs = [
        ("forehead",    0.000, -0.044, dz_fh,    0.040, 0.018, 0.050, False, False, True),
        ("brow",        0.024, -0.024, dz_brow,  0.028, 0.011, 0.036, False, False, True),
        ("nose_bridge", 0.000,  0.022, dz_nbr,   0.016, 0.014, 0.030, False, False, True),
        ("nose_tip",    0.000,  nose_dy, dz_ntip, 0.016, 0.013, 0.026, False, False, True),
        ("subnasale",   0.000,  mouth_dy - 0.014, dz_sn, 0.018, 0.011, 0.026, False, False, True),
        ("mouth",       0.000,  mouth_dy, dz_mouth, 0.026, 0.014, 0.028, False, False, True),
        ("cheek_zyg",   0.056,  0.036, dz_zyg,   0.024, 0.018, 0.034, True,  False, True),
        ("cheek_buc",   0.056,  0.058, dz_buc,   0.024, 0.018, 0.034, True,  False, False),
        ("gonion",      0.058,  0.084, dz_gon,   0.022, 0.018, 0.032, True,  False, False),
        ("chin",        0.000,  min(chin_dy + 0.004, 0.140), dz_chin, 0.024, 0.016, 0.030, False, False, True),
        ("menton",      0.000,  min(chin_dy + 0.008, 0.148), dz_ment, 0.020, 0.012, 0.024, False, True,  True),
        ("temple",      0.068, -0.030, dz_temp,  0.020, 0.022, 0.036, True,  False, False),
        ("occiput",     0.020, -0.045, -0.115,   0.050, 0.030, 0.032, False, False, True),
        ("parietal",    0.030, -0.060, dz_fh,    0.040, 0.024, 0.046, True,  False, False),
    ]
    for nm, m_ax, m_dy, m_dz, s_ax, s_dy, s_dz, adx, ady, adz in gdefs:
        defs.append({
            "name": nm, "macro_idx": -1,
            "mu_ax": m_ax, "mu_dy": m_dy, "mu_dz": m_dz,
            "sig_ax": s_ax, "sig_dy": s_dy, "sig_dz": s_dz,
            "allow_dx": adx, "allow_dy": ady, "allow_dz": adz,
        })
    return defs


def eval_sculpt_basis(pts: np.ndarray, st: Dict, defs: List[Dict],
                      macro_meta: Optional[Dict] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Bx, By, Bz) basis matrices with collar & C2 smoothness baked in."""
    hs = st["h_scale"]
    ey = st["eye_y"]
    hc_z = st["head_c"][2]
    w_hz = st["w_head_zone"]
    lat_sm = 1.0 - np.exp(-(np.abs(pts[:, 0]) / (0.015 * hs)) ** 2)
    sx = np.where(pts[:, 0] >= 0.0, 1.0, -1.0)
    z0 = pts[:, 2]
    dy_pos = ey - pts[:, 1]
    ax = np.abs(pts[:, 0]) / hs
    dy = dy_pos / hs
    dz = (z0 - hc_z) / hs

    f_lat = (
        smoothstep01(0.042 * hs, 0.082 * hs, np.abs(pts[:, 0]))
        * smoothstep01(-0.115 * hs, -0.040 * hs, dy_pos)
        * (1.0 - smoothstep01(-0.015 * hs, 0.010 * hs, dy_pos))
        * w_hz
    )
    f_crown = smoothstep01(0.040 * hs, 0.115 * hs, -dy_pos) * w_hz
    z_piv = hc_z + 0.036 * hs
    d_post = np.maximum(0.0, z_piv - z0)
    f_occ = (
        d_post
        * smoothstep01(0.0, 0.080 * hs, d_post)
        * (1.0 - smoothstep01(0.030 * hs, 0.165 * hs, np.maximum(0.0, dy_pos)))
        * w_hz
    )
    f_fh = (
        smoothstep01(-0.095 * hs, -0.025 * hs, dy_pos)
        * (1.0 - smoothstep01(0.0, 0.025 * hs, dy_pos))
        * (1.0 - smoothstep01(0.035 * hs, 0.072 * hs, ax))
        * w_hz
    )
    f_low = (
        smoothstep01(0.020 * hs, 0.060 * hs, dy_pos)
        * (1.0 - smoothstep01(0.105 * hs, 0.155 * hs, dy_pos))
        * w_hz
    )
    zv = np.zeros_like(f_lat)
    macro_cols_x = [-sx * f_lat, zv, zv, zv, zv]
    macro_cols_y = [zv, -f_crown, zv, zv, f_low]
    macro_cols_z = [zv, zv, f_occ, f_fh, zv]

    for d in defs:
        if d.get("macro_idx", -1) >= 0:
            continue
        g = np.exp(
            -((ax - d["mu_ax"]) / d["sig_ax"]) ** 2
            -((dy - d["mu_dy"]) / d["sig_dy"]) ** 2
            -((dz - d["mu_dz"]) / d["sig_dz"]) ** 2
        ) * w_hz
        macro_cols_x.append((sx * g * lat_sm) if d.get("allow_dx", True) else zv)
        macro_cols_y.append(g if d.get("allow_dy", True) else zv)
        macro_cols_z.append(g if d.get("allow_dz", True) else zv)
    return np.column_stack(macro_cols_x), np.column_stack(macro_cols_y), np.column_stack(macro_cols_z)


def apply_sculpt_coeffs(pts: np.ndarray, st: Dict, defs: List[Dict], c: np.ndarray) -> np.ndarray:
    """Apply 19 sculpt coefficients (c) to baseline pts."""
    Bx, By, Bz = eval_sculpt_basis(pts, st, defs)
    out = pts.copy()
    out[:, 0] += Bx @ c
    out[:, 1] += By @ c
    out[:, 2] += Bz @ c
    return out


def count_flipped_tris(pts_base: np.ndarray, pts_new: np.ndarray, tris: np.ndarray) -> int:
    v0, v1, v2 = pts_base[tris[:, 0]], pts_base[tris[:, 1]], pts_base[tris[:, 2]]
    n0 = np.cross(v1 - v0, v2 - v0)
    u0, u1, u2 = pts_new[tris[:, 0]], pts_new[tris[:, 1]], pts_new[tris[:, 2]]
    n1 = np.cross(u1 - u0, u2 - u0)
    area0 = np.linalg.norm(n0, axis=1)
    area1 = np.linalg.norm(n1, axis=1)
    dots = np.sum(n0 * n1, axis=1)
    return int(np.sum((dots <= 0.0) | (area1 < 0.05 * area0)))


def extract_face_target_equations(pts_cur: np.ndarray, st: Dict, front_ref: Optional[Dict],
                                  side_ref: Optional[Dict], px_per_m_front: float,
                                  px_per_m_side: float, haired_side: bool = False) -> List[Dict]:
    """Sliding contour equations mapping current 3D silhouette points to front/side image silhouettes."""
    hs = st["h_scale"]
    ey = st["eye_y"]
    hc_z = st["head_c"][2]
    targets: List[Dict] = []

    if front_ref is not None:
        ys_c = front_ref["contour_y"]
        hw_c = front_ref["contour_hw"]
        cy_img = front_ref["eye_cy"]
        if len(ys_c) > 5:
            for dy_mm in np.linspace(-110.0, 115.0, 20):
                yw = ey - (dy_mm / 1000.0)
                m = (np.abs(pts_cur[:, 1] - yw) < 0.0055 * hs) & (st["w_ear"] < 0.30) & (~st["is_collar"])
                if m.sum() < 4:
                    continue
                idxs = np.where(m)[0]
                for sgn_key, sgn in (("x_pos", 1.0), ("x_neg", -1.0)):
                    sub_m = idxs[np.sign(pts_cur[idxs, 0]) == sgn]
                    if len(sub_m) < 2:
                        continue
                    xv = sgn * pts_cur[sub_m, 0]
                    sel = sub_m[xv >= np.percentile(xv, 85)]
                    if len(sel) == 0:
                        continue
                    w = np.exp(-((sgn * pts_cur[sel, 0] - xv.max()) / (0.008 * hs)) ** 2)
                    w /= max(1e-9, w.sum())
                    cur_x = float((w * sgn * pts_cur[sel, 0]).sum())
                    cur_dy = float((w * (ey - pts_cur[sel, 1])).sum())
                    y_img = cy_img + cur_dy * px_per_m_front
                    if y_img < ys_c[0] or y_img > ys_c[-1]:
                        continue
                    tgt_x = float(np.interp(y_img, ys_c, hw_c)) / px_per_m_front
                    if tgt_x < 0.015:
                        continue
                    targets.append({
                        "kind": sgn_key, "sel": sel, "w": w,
                        "cur": cur_x, "tgt": tgt_x,
                        "weight": 1.0 if sgn_key == "x_pos" else 0.65,
                    })
            crown_dy_ref = float((ys_c[0] - cy_img) / px_per_m_front)
            top_idx = np.where((~st["is_collar"]) & (np.abs(pts_cur[:, 0]) < 0.045 * hs))[0]
            if len(top_idx) > 0:
                i_min = top_idx[np.argmin(ey - pts_cur[top_idx, 1])]
                targets.append({
                    "kind": "y_min", "sel": np.array([i_min]), "w": np.array([1.0]),
                    "cur": float(ey - pts_cur[i_min, 1]), "tgt": crown_dy_ref, "weight": 1.4,
                })

    if side_ref is not None:
        facing_r = side_ref["facing_right"]
        xmins = side_ref["xmins"]
        xmaxs = side_ref["xmaxs"]
        yrows = side_ref["y_rows_orig"]
        sey = side_ref["eye_y"]
        mid_ant = (~st["is_collar"]) & (np.abs(pts_cur[:, 0]) < 0.022 * hs) & (pts_cur[:, 2] > hc_z + 0.020 * hs)
        if mid_ant.sum() > 4:
            z3_max = float(pts_cur[mid_ant, 2].max())
            y_lo = sey + 0.020 * px_per_m_side
            y_hi = sey + 0.075 * px_per_m_side
            mz = (yrows >= y_lo) & (yrows <= y_hi)
            if np.any(mz):
                ref_nose_x = float(np.nanmax(xmaxs[mz]) if facing_r else np.nanmin(xmins[mz]))
            else:
                ref_nose_x = float(side_ref["eye_x"])
            if facing_r:
                def z2w(px: float, rn: float = ref_nose_x, zm: float = z3_max) -> float:
                    return zm + (px - rn) / px_per_m_side
            else:
                def z2w(px: float, rn: float = ref_nose_x, zm: float = z3_max) -> float:
                    return zm - (px - rn) / px_per_m_side

            for dy_mm in np.linspace(-90.0, 110.0, 18):
                yw = ey - (dy_mm / 1000.0)
                m_ant = (
                    (np.abs(pts_cur[:, 1] - yw) < 0.006 * hs)
                    & (np.abs(pts_cur[:, 0]) < 0.028 * hs)
                    & (pts_cur[:, 2] > hc_z + 0.010 * hs)
                    & (~st["is_collar"])
                )
                if m_ant.sum() >= 3:
                    idxs = np.where(m_ant)[0]
                    zv = pts_cur[idxs, 2]
                    sel = idxs[zv >= np.percentile(zv, 85)]
                    w = np.exp(-((pts_cur[sel, 2] - zv.max()) / (0.007 * hs)) ** 2)
                    w /= max(1e-9, w.sum())
                    cur_z = float((w * pts_cur[sel, 2]).sum())
                    cur_dy = float((w * (ey - pts_cur[sel, 1])).sum())
                    y_img = sey + cur_dy * px_per_m_side
                    yi = int(np.clip(np.searchsorted(yrows, y_img), 0, len(xmins) - 1))
                    val_a = xmaxs[yi] if facing_r else xmins[yi]
                    if not np.isnan(val_a):
                        targets.append({
                            "kind": "z_pos", "sel": sel, "w": w,
                            "cur": cur_z, "tgt": float(z2w(val_a)), "weight": 1.2,
                        })
                if dy_mm < 0.0 and (not haired_side):
                    m_post = (
                        (np.abs(pts_cur[:, 1] - yw) < 0.008 * hs)
                        & (np.abs(pts_cur[:, 0]) < 0.040 * hs)
                        & (pts_cur[:, 2] < hc_z - 0.035 * hs)
                        & (~st["is_collar"])
                    )
                    if m_post.sum() >= 3:
                        idxs = np.where(m_post)[0]
                        zv = pts_cur[idxs, 2]
                        sel = idxs[zv <= np.percentile(zv, 15)]
                        w = np.exp(-((pts_cur[sel, 2] - zv.min()) / (0.007 * hs)) ** 2)
                        w /= max(1e-9, w.sum())
                        cur_z = float((w * pts_cur[sel, 2]).sum())
                        cur_dy = float((w * (ey - pts_cur[sel, 1])).sum())
                        y_img = sey + cur_dy * px_per_m_side
                        yi = int(np.clip(np.searchsorted(yrows, y_img), 0, len(xmins) - 1))
                        val_p = xmins[yi] if facing_r else xmaxs[yi]
                        if not np.isnan(val_p):
                            tgt_z = float(z2w(val_p))
                            if tgt_z > z3_max - 0.235 and tgt_z < hc_z - 0.055 * hs:
                                targets.append({
                                    "kind": "z_neg", "sel": sel, "w": w,
                                    "cur": cur_z, "tgt": tgt_z, "weight": 0.8,
                                })
    return targets


def solve_head_sculpt(fa: Dict, st: Dict, front_ref: Optional[Dict], side_ref: Optional[Dict],
                      px_per_m_front: float, px_per_m_side: float,
                      haired_side: bool = False) -> Tuple[Dict, Dict]:
    """Solve regularized C2-smooth macro+Gaussian sculpt coefficients with 0-flip backtracking."""
    defs = build_sculpt_basis_defs(st)
    n_reg = len(defs)
    pts_base = st["pts"]
    tris = st["tris"]

    tg_init = extract_face_target_equations(pts_base, st, front_ref, side_ref,
                                            px_per_m_front, px_per_m_side, haired_side=haired_side)
    init_by_kind: Dict[str, List[float]] = {}
    for tg in tg_init:
        init_by_kind.setdefault(tg["kind"], []).append((tg["tgt"] - tg["cur"]) * 1000.0)

    c = np.zeros(n_reg, dtype=np.float64)
    reg_w = np.array([0.08, 0.08, 0.03, 0.08, 0.08] + [1.5] * 14, dtype=np.float64)
    lam = 0.002
    for it in range(6):
        pts_cur = apply_sculpt_coeffs(pts_base, st, defs, c)
        targets = extract_face_target_equations(pts_cur, st, front_ref, side_ref,
                                                px_per_m_front, px_per_m_side, haired_side=haired_side)
        Bx, By, Bz = eval_sculpt_basis(pts_cur, st, defs)
        rows_A = []
        rows_b = []
        for tg in targets:
            sel = tg["sel"]
            w = tg["w"]
            kind = tg["kind"]
            resid = tg["tgt"] - tg["cur"]
            wt = math.sqrt(tg["weight"])
            if kind in ("x_pos", "x_neg"):
                J = (w * np.where(pts_cur[sel, 0] >= 0.0, 1.0, -1.0)) @ Bx[sel]
            elif kind in ("y_min", "y_max"):
                J = -(w @ By[sel])
            elif kind in ("z_pos", "z_neg"):
                J = w @ Bz[sel]
            else:
                continue
            rows_A.append(wt * J)
            rows_b.append(wt * resid)
        if not rows_A:
            break
        A_t = np.array(rows_A)
        b_t = np.array(rows_b)
        A_full = np.vstack([A_t, math.sqrt(lam) * np.diag(reg_w)])
        b_full = np.concatenate([b_t, -math.sqrt(lam) * (reg_w * c)])
        delta, _, _, _ = np.linalg.lstsq(A_full, b_full, rcond=None)
        delta[5:] = np.clip(delta[5:], -0.009, 0.009)
        step = 0.85 if it < 3 else 0.65
        for _ in range(8):
            c_try = c + step * delta
            c_try[:5] = np.clip(c_try[:5], -0.6, 0.6)
            c_try[5:] = np.clip(c_try[5:], -0.016, 0.016)
            pts_try = apply_sculpt_coeffs(pts_base, st, defs, c_try)
            if count_flipped_tris(pts_base, pts_try, tris) == 0:
                c = c_try
                break
            step *= 0.5

    pts_fit = apply_sculpt_coeffs(pts_base, st, defs, c)
    flip_scale = 1.0
    while count_flipped_tris(pts_base, pts_fit, tris) > 0 and flip_scale > 0.05:
        flip_scale *= 0.85
        c *= flip_scale
        pts_fit = apply_sculpt_coeffs(pts_base, st, defs, c)

    tg_end = extract_face_target_equations(pts_fit, st, front_ref, side_ref,
                                           px_per_m_front, px_per_m_side, haired_side=haired_side)
    end_by_kind: Dict[str, List[float]] = {}
    for tg in tg_end:
        end_by_kind.setdefault(tg["kind"], []).append((tg["tgt"] - tg["cur"]) * 1000.0)

    def rms_kinds(tbl: Dict[str, List[float]], kinds: Tuple[str, ...]) -> float:
        vals: List[float] = []
        for k in kinds:
            vals.extend(tbl.get(k, []))
        return float(np.sqrt(np.mean(np.square(vals)))) if vals else 0.0

    collar_disp_mm = (
        float(np.linalg.norm(pts_fit[st["is_collar"]] - pts_base[st["is_collar"]], axis=1).max() * 1000.0)
        if st["is_collar"].any() else 0.0
    )
    cx = np.where(np.array([d.get("macro_idx", -1) == 0 or d.get("allow_dx", False) for d in defs]), c, 0.0)
    cy = np.where(np.array([d.get("macro_idx", -1) == 1 or d.get("allow_dy", False) for d in defs]), c, 0.0)
    cz = np.where(np.array([d.get("macro_idx", -1) in (2, 3) or d.get("allow_dz", False) for d in defs]), c, 0.0)
    # Note: macro_occiput_z (idx 2) and macro_forehead_z (idx 3) both act on Z, so store full vector c in stats
    stats = {
        "defs": defs,
        "c": c,
        "cx": cx,
        "cy": cy,
        "cz": cz,
        "pts_fit": pts_fit,
        "flipped_tris": count_flipped_tris(pts_base, pts_fit, tris),
        "collar_disp_mm": collar_disp_mm,
        "rms_front_before": rms_kinds(init_by_kind, ("x_pos", "x_neg")),
        "rms_front_after": rms_kinds(end_by_kind, ("x_pos", "x_neg")),
        "rms_side_before": rms_kinds(init_by_kind, ("z_pos", "z_neg")),
        "rms_side_after": rms_kinds(end_by_kind, ("z_pos", "z_neg")),
        "rms_side_ant_before": rms_kinds(init_by_kind, ("z_pos",)),
        "rms_side_ant_after": rms_kinds(end_by_kind, ("z_pos",)),
        "rms_side_post_before": rms_kinds(init_by_kind, ("z_neg",)),
        "rms_side_post_after": rms_kinds(end_by_kind, ("z_neg",)),
        "rms_vert_before": rms_kinds(init_by_kind, ("y_min", "y_max")),
        "rms_vert_after": rms_kinds(end_by_kind, ("y_min", "y_max")),
        "targets": tg_end,
    }
    return stats, st


# ---------------------------------------------------------------------------
# BENV0002 body model & 4-view genotype optimizer
# ---------------------------------------------------------------------------
def extract_body_view_profile(img_path: str, view: str) -> Optional[Dict]:
    """Extract pose-invariant body silhouette widths/depths across height (vectorized, fast)."""
    im = Image.open(img_path).convert("RGBA")
    W0, H0 = im.size
    if W0 % 4 == 0 and H0 % 4 == 0 and max(W0, H0) > 1024:
        im_s = im.reduce(4)
    else:
        sc = min(1.0, 1024.0 / max(W0, H0))
        im_s = (
            im.resize((max(1, int(W0 * sc)), max(1, int(H0 * sc))), Image.Resampling.BILINEAR)
            if sc < 1.0
            else im
        )
    arr = np.asarray(im_s)
    return extract_body_view_profile_from_array(arr, img_path, view, im_s)


def extract_body_view_profile_from_array(
    arr: np.ndarray, img_path: str, view: str, preview_rgba: Optional[Image.Image] = None
) -> Optional[Dict]:
    """Extract pose-invariant body silhouette profile from an already-reduced RGBA numpy array."""
    a = arr[..., 3] > 30
    ys, xs = np.where(a)
    if len(ys) < 100:
        return None
    yt, yb = int(ys.min()), int(ys.max())
    H_px = max(1, yb - yt)
    H_img, W_img = a.shape
    # At 256x1024 scale (1px ~ 2.1mm), a gap >= 2px cleanly separates hanging arms from torso & legs
    gap = max(2, int(round(0.008 * W_img)))

    def row_segs(row_mask: np.ndarray) -> List[Tuple[int, int]]:
        xx = np.where(row_mask)[0]
        if len(xx) == 0:
            return []
        if len(xx) == 1:
            return [(int(xx[0]), int(xx[0]))]
        breaks = np.where(np.diff(xx) > gap)[0]
        out = []
        s0 = 0
        for bi in breaks:
            out.append((int(xx[s0]), int(xx[bi])))
            s0 = bi + 1
        out.append((int(xx[s0]), int(xx[-1])))
        return out

    # Body center x from mid-torso rows (h_frac 0.54..0.70)
    mids = []
    for hf in np.linspace(0.54, 0.70, 8):
        yy = int(round(yb - hf * H_px))
        if yy < 0 or yy >= H_img:
            continue
        segs = row_segs(a[yy])
        if not segs:
            continue
        b = min(segs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - 0.5 * W_img))
        mids.append(0.5 * (b[0] + b[1]))
    cx_body = float(np.median(mids)) if mids else float(np.mean(xs))

    # Facing direction for side views: compare head x center (h=0.86..0.90) vs torso/hip center (h=0.62..0.72)
    facing_right = True
    if view in ("left", "right"):
        def row_mid(hf_val: float) -> float:
            yy = int(np.clip(round(yb - hf_val * H_px), 0, H_img - 1))
            xx = np.where(a[yy])[0]
            return float(0.5 * (xx.min() + xx.max())) if len(xx) > 3 else cx_body
        head_m = float(np.median([row_mid(v) for v in (0.86, 0.88, 0.90)]))
        tor_m = float(np.median([row_mid(v) for v in (0.64, 0.68, 0.72)]))
        facing_right = (head_m - tor_m) > 0.0

    # Measure silhouette profile at 20 normalized heights in [0.10 .. 0.86]
    h_grid = np.linspace(0.10, 0.86, 20)
    prof_w = np.zeros(len(h_grid), dtype=np.float64)
    prof_leg_w = np.zeros(len(h_grid), dtype=np.float64)
    prof_l = np.zeros(len(h_grid), dtype=np.float64)
    prof_r = np.zeros(len(h_grid), dtype=np.float64)
    prof_mode = []  # 'leg', 'torso', 'full', 'depth'
    for i, hf in enumerate(h_grid):
        yy = int(np.clip(round(yb - hf * H_px), 0, H_img - 1))
        full_l, full_r, leg_l, leg_r = [], [], [], []
        for dy in range(-2, 3):
            y2 = int(np.clip(yy + dy, 0, H_img - 1))
            segs = row_segs(a[y2])
            if not segs:
                continue
            if view in ("front", "back"):
                if len(segs) >= 3:
                    tseg = min(segs[1:-1], key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - cx_body))
                    full_l.append(float(tseg[0]))
                    full_r.append(float(tseg[1]))
                elif len(segs) == 2 and hf < 0.52:
                    full_l.append(float(segs[0][0]))
                    full_r.append(float(segs[1][1]))
                    leg_l.append(float(segs[0][1] - segs[0][0]))
                    leg_r.append(float(segs[1][1] - segs[1][0]))
                else:
                    full_l.append(float(segs[0][0]))
                    full_r.append(float(segs[-1][1]))
            else:
                full_l.append(float(segs[0][0]))
                full_r.append(float(segs[-1][1]))
        if full_l:
            xl = float(np.median(full_l))
            xr = float(np.median(full_r))
            prof_w[i] = xr - xl
            prof_l[i] = cx_body - xl
            prof_r[i] = xr - cx_body
            if leg_l and leg_r:
                prof_leg_w[i] = 0.5 * (float(np.median(leg_l)) + float(np.median(leg_r)))
            elif leg_l:
                prof_leg_w[i] = float(np.median(leg_l))
            else:
                prof_leg_w[i] = prof_w[i]
        else:
            prof_leg_w[i] = prof_w[i]
        if view in ("left", "right"):
            prof_mode.append("depth")
        elif hf < 0.46:
            prof_mode.append("leg")
        elif hf <= 0.64:
            prof_mode.append("torso")
        else:
            prof_mode.append("full")
    return {
        "path": img_path, "view": view, "W": W_img, "H": H_img,
        "yt": yt, "yb": yb, "H_px": H_px, "cx_body": cx_body,
        "facing_right": facing_right,
        "h_grid": h_grid, "prof_w": prof_w, "prof_leg_w": prof_leg_w,
        "prof_l": prof_l, "prof_r": prof_r, "prof_mode": prof_mode,
        "preview_rgba": preview_rgba,
    }


def eval_benv_body(ba: Dict, preset_info: Dict, is_male: bool, params: Dict) -> Tuple[np.ndarray, Dict]:
    """Evaluate BENV0002 parametric morphs matching adipose_body_envelope + adipose_torso_sat."""
    height_m = float(params["height_m"])
    bf_lean, bf_mid, bf_heavy = (0.10, 0.16, 0.28) if is_male else (0.14, 0.22, 0.34)
    ref_h = 1.78 if is_male else 1.74
    st_scale = float(np.clip(height_m / ref_h, 0.78, 1.28))
    snps = preset_info["snps"]
    actn3_c = float(snps[13]) if len(snps) > 13 else 1.0
    fto_a = float(snps[14]) if len(snps) > 14 else 0.0
    age_y = float(preset_info["age_years"])
    smmi = float(np.clip((9.1 if is_male else 7.6) + (actn3_c - 1.0) * 0.28
                         + 0.85 * params["muscle_z"] - max(0.0, (age_y - 40.0) * (0.022 if is_male else 0.017)), 5.2, 13.2))
    bf = float(np.clip((0.165 if is_male else 0.225) + fto_a * 0.018
                       + 0.042 * params["adiposity_z"] + max(0.0, (age_y - 25.0) * 0.0012), 0.08, 0.46))
    frame_scale = float(np.clip(1.0 + 0.055 * params["frame_z"], 0.86, 1.18))
    w_lean = float(np.clip((bf_mid - bf) / max(0.01, bf_mid - bf_lean), 0.0, 1.35)) if bf < bf_mid else 0.0
    w_heavy = float(np.clip((bf - bf_mid) / max(0.01, bf_heavy - bf_mid), 0.0, 1.45)) if bf > bf_mid else 0.0
    sex_t = 1.0 if is_male else 0.0
    sm = sex_t * ba["sc_m"]
    dl = ba["d_lm"] if is_male else ba["d_lf"]
    dh = ba["d_hm"] if is_male else ba["d_hf"]
    sl = ba["sc_lm"] if is_male else ba["sc_lf"]
    sh = ba["sc_hm"] if is_male else ba["sc_hf"]

    p = (ba["pos_f"] + ba["d_male"] * sm + dl * sl * w_lean + dh * sh * w_heavy) * st_scale
    n = ba["vn"]
    pr = ba["pr"]
    arm_m = (pr == 1) | (pr == 2)
    tor_m = (pr == 0)
    leg_m = (pr == 3) | (pr == 4)
    body_m = tor_m | leg_m

    # Mass-conservation SMMI shift + muscle/adiposity radial modulation
    smmi_ref = 9.2 if is_male else 7.6
    smmi_shift = (pow(max(0.2, smmi / smmi_ref), 0.30) - 1.0) * (0.018 + 0.045 * bf) * st_scale
    shift = np.full(ba["nv"], smmi_shift, dtype=np.float64)

    # Muscle/lean mass hypertrophy radial scaling (matches live fascia wrap)
    d_mus = math.sqrt(max(0.2, smmi) / smmi_ref) - 1.0
    if abs(d_mus) > 0.005:
        # Regional anatomical radius targets (m): torso, arms, legs
        r_reg = np.where(tor_m, 0.055, np.where(arm_m, 0.032, 0.052))
        r_reg = np.where(tor_m & (p[:, 1] > 1.22 * st_scale) & (np.abs(p[:, 0]) > 0.12 * st_scale), 0.060, r_reg)
        shift += d_mus * 0.55 * r_reg

    # Waist taper
    waist_tap = float(np.clip(params["waist_taper"], -1.0, 1.0))
    if abs(waist_tap) > 0.01:
        wy = np.exp(-((p[:, 1] - 1.085 * st_scale) / (0.072 * st_scale)) ** 2)
        lat_w = 0.45 + 0.55 * smoothstep01(0.035 * st_scale, 0.105 * st_scale, np.abs(p[:, 0]))
        shift += np.where(tor_m, (-0.018 * waist_tap) * wy * lat_w * st_scale, 0.0)

    # Gynoid/android bias
    gyn_and = float(np.clip(params["gynoid_android"], -1.0, 1.0))
    if abs(gyn_and) > 0.01:
        hip_b = np.exp(-((p[:, 1] - 0.875 * st_scale) / (0.110 * st_scale)) ** 2)
        abd_b = np.exp(-((p[:, 1] - 1.080 * st_scale) / (0.105 * st_scale)) ** 2) * smoothstep01(-0.02 * st_scale, 0.05 * st_scale, p[:, 2])
        shift += np.where(body_m, (-0.014 * gyn_and * hip_b + 0.013 * gyn_and * abd_b) * st_scale, 0.0)

    # Gluteal projection
    glute_sc = float(np.clip(params["glute_proj"], 0.65, 1.55)) - 1.0
    if abs(glute_sc) > 0.01:
        gl_y = smoothstep01(0.75 * st_scale, 0.83 * st_scale, p[:, 1]) * (1.0 - smoothstep01(0.95 * st_scale, 1.04 * st_scale, p[:, 1]))
        gl_z = smoothstep01(-0.025 * st_scale, -0.075 * st_scale, p[:, 2])
        gl_x = smoothstep01(0.010 * st_scale, 0.048 * st_scale, np.abs(p[:, 0]))
        shift += np.where(body_m, (0.032 * glute_sc) * gl_y * gl_z * gl_x * st_scale, 0.0)

    # Thigh fullness + coupled calf fullness
    thigh_sc = float(np.clip(params["thigh_full"], 0.75, 1.35)) - 1.0
    if abs(thigh_sc) > 0.01:
        th_y = smoothstep01(0.50 * st_scale, 0.64 * st_scale, p[:, 1]) * (1.0 - smoothstep01(0.82 * st_scale, 0.90 * st_scale, p[:, 1]))
        shift += np.where(leg_m, (0.018 * thigh_sc) * th_y * st_scale, 0.0)
        if thigh_sc > 0.02:
            yn_c = p[:, 1] / max(0.5, st_scale)
            calf_w = np.exp(-((yn_c - 0.345) / 0.072) ** 2) * smoothstep01(0.15, 0.72, -n[:, 2])
            shift += np.where(leg_m, (0.036 * thigh_sc) * calf_w * st_scale, 0.0)

    # Breast morphs (female only)
    if not is_male:
        bw_y = smoothstep01(1.04 * st_scale, 1.16 * st_scale, p[:, 1]) * (1.0 - smoothstep01(1.30 * st_scale, 1.40 * st_scale, p[:, 1]))
        bw_x = smoothstep01(0.005 * st_scale, 0.042 * st_scale, np.abs(p[:, 0])) * (1.0 - smoothstep01(0.145 * st_scale, 0.205 * st_scale, np.abs(p[:, 0])))
        bw_z = smoothstep01(0.002 * st_scale, 0.055 * st_scale, p[:, 2])
        breast_w = np.where(tor_m, bw_y * bw_x * bw_z, 0.0)
        cup_delta = float(np.clip(params["breast_vol"], 0.45, 2.00)) - 1.0
        b_up_b = float(np.clip(params["breast_upper"], -1.0, 1.0))
        if abs(cup_delta) > 0.02:
            shift += cup_delta * 0.026 * st_scale * breast_w
        if abs(b_up_b) > 0.02:
            up_w = smoothstep01(1.22 * st_scale, 1.31 * st_scale, p[:, 1])
            shift += (0.010 * up_w - 0.004 * (1.0 - up_w)) * b_up_b * breast_w * st_scale
        full_b = float(np.clip((b_up_b - 0.05) / 0.55, 0.0, 1.0))
        if full_b > 0.01:
            yn_m = p[:, 1] / max(0.5, st_scale)
            axn_m = np.abs(p[:, 0]) / max(0.5, st_scale)
            broad_d = np.exp(-((axn_m - 0.084) / 0.056) ** 2) * np.exp(-((yn_m - 1.258) / 0.058) ** 2)
            med_u = np.exp(-((axn_m - 0.058) / 0.042) ** 2) * np.exp(-((yn_m - 1.285) / 0.048) ** 2)
            cone_s = np.exp(-((axn_m - 0.094) / 0.019) ** 2) * np.exp(-((yn_m - 1.228) / 0.019) ** 2)
            shift += (0.0125 * broad_d + 0.0095 * med_u - 0.0032 * cone_s) * full_b * bw_z * st_scale

    p = p + n * shift[:, None]
    # Frame scale broadens shoulders/ribcage/deltoids laterally
    frame_delta = frame_scale - 1.0
    if abs(frame_delta) > 1e-4:
        sh_w = smoothstep01(1.18 * st_scale, 1.32 * st_scale, p[:, 1]) * (1.0 - smoothstep01(1.48 * st_scale, 1.56 * st_scale, p[:, 1]))
        tor_sh = tor_m | (arm_m & (p[:, 1] > 1.36 * st_scale))
        p[:, 0] *= 1.0 + 0.65 * frame_delta * sh_w * tor_sh
    meta = {
        "height_m": height_m, "bf": bf, "smmi": smmi, "frame_scale": frame_scale,
        "st_scale": st_scale, "waist_tap": waist_tap, "gyn_and": gyn_and,
        "glute_sc": params["glute_proj"], "thigh_sc": params["thigh_full"],
        "breast_vol": params["breast_vol"] if not is_male else 0.0,
        "breast_upper": params["breast_upper"] if not is_male else 0.0,
    }
    return p, meta


def adduct_arms_body(p: np.ndarray, pr: np.ndarray, st_scale: float) -> np.ndarray:
    """Bring BENV0002 slight A-pose arms down to natural hanging standing pose for shoulder/chest silhouette."""
    q = p.copy()
    m_arm = (pr == 1) | (pr == 2)
    if not np.any(m_arm):
        return q
    dy_sh = np.clip(1.435 * st_scale - q[m_arm, 1], 0.0, 0.60 * st_scale)
    sgn = np.where(q[m_arm, 0] >= 0.0, 1.0, -1.0)
    q[m_arm, 0] -= sgn * 0.095 * dy_sh
    return q


def eval_body_profile_match(ba: Dict, preset_info: Dict, is_male: bool, params: Dict,
                            views: Dict[str, Dict], h_grid_cache: Optional[np.ndarray] = None) -> Tuple[float, Dict]:
    """Compute weighted pose-invariant silhouette error (mm^2) across discovered 4-view refs (fast sorted-band)."""
    p, meta = eval_benv_body(ba, preset_info, is_male, params)
    p_viz = adduct_arms_body(p, ba["pr"], meta["st_scale"])
    height_m = params["height_m"]
    pr = ba["pr"]
    tor_m = (pr == 0)
    leg_m = (pr == 3) | (pr == 4)
    leg3_m = (pr == 3)
    body_m = tor_m | leg_m
    # Sort vertices once by height y for O(log N) slice scans (matches boolean scan to 0.00 mm)
    ord_y = np.argsort(p_viz[:, 1])
    ys_s = p_viz[ord_y, 1]
    xs_s = p_viz[ord_y, 0]
    zs_s = p_viz[ord_y, 2]
    tor_s = tor_m[ord_y]
    leg_s = leg_m[ord_y]
    leg3_s = leg3_m[ord_y]
    body_s = body_m[ord_y]

    total_loss = 0.0
    total_w = 0.0
    per_view_rms: Dict[str, float] = {}
    band_h = 0.022 * height_m

    for vname, vref in views.items():
        if vref is None:
            continue
        h_grid = vref["h_grid"]
        n_h = len(h_grid)
        ref_w_mm = vref["prof_w"] / vref["H_px"] * height_m * 1000.0
        ref_leg_mm = vref["prof_leg_w"] / vref["H_px"] * height_m * 1000.0
        sim_w_mm = np.zeros(n_h, dtype=np.float64)
        valid = np.zeros(n_h, dtype=bool)
        modes = vref["prof_mode"]

        for i in range(n_h):
            hf = h_grid[i]
            yw = hf * height_m
            mode = modes[i]
            lo = int(np.searchsorted(ys_s, yw - band_h))
            hi = int(np.searchsorted(ys_s, yw + band_h))
            if hi - lo < 3:
                continue
            if mode == "depth":
                m = tor_s[lo:hi] if hf > 0.46 else body_s[lo:hi]
                if m.sum() < 6:
                    continue
                zv = zs_s[lo:hi][m]
                sim_w_mm[i] = float(zv.max() - zv.min()) * 1000.0
            elif mode == "leg":
                m = leg3_s[lo:hi]
                if m.sum() < 4:
                    m = leg_s[lo:hi]
                if m.sum() < 4:
                    continue
                xv = xs_s[lo:hi][m]
                sim_w_mm[i] = float(xv.max() - xv.min()) * 1000.0
                ref_w_mm[i] = ref_leg_mm[i]
            elif mode == "torso":
                m = tor_s[lo:hi]
                if m.sum() < 6:
                    m = body_s[lo:hi]
                if m.sum() < 6:
                    continue
                xv = xs_s[lo:hi][m]
                sim_w_mm[i] = float(xv.max() - xv.min()) * 1000.0
            else:  # full (shoulders/deltoids)
                m = body_s[lo:hi]
                if m.sum() < 6:
                    continue
                xv = xs_s[lo:hi][m]
                sim_w_mm[i] = float(xv.max() - xv.min()) * 1000.0
            valid[i] = True

        if not np.any(valid):
            continue
        diff = sim_w_mm[valid] - ref_w_mm[valid]
        rms_v = float(np.sqrt(np.mean(diff ** 2)))
        per_view_rms[vname] = rms_v
        h_v = h_grid[valid]
        weights = np.where((h_v >= 0.46) & (h_v <= 0.82), 1.45,
                           np.where((h_v >= 0.12) & (h_v < 0.46), 1.0, 0.45))
        loss_v = float(np.sum(weights * diff ** 2) / max(1e-6, np.sum(weights)))
        vw = 1.0 if vname in ("front", "back") else 0.9
        total_loss += vw * loss_v
        total_w += vw
    loss = total_loss / max(1e-6, total_w)
    return float(loss), per_view_rms


def optimize_body_genotype(ba: Dict, preset_info: Dict, is_male: bool, views: Dict[str, Dict]) -> Tuple[Dict, Dict, Dict]:
    """Optimize BENV0002 genotype scalars via fast deterministic coordinate search."""
    h0 = float(preset_info["height_m"])
    # Initial baseline from human_genotype.cpp preset
    base_params = {
        "height_m": h0,
        "muscle_z": float(np.clip(preset_info["polygenic_muscle_z"], -2.5, 2.5)),
        "adiposity_z": float(np.clip(preset_info["polygenic_adiposity_z"], -2.5, 2.5)),
        "frame_z": float(np.clip(preset_info["polygenic_frame_z"], -2.5, 2.5)),
        "waist_taper": 0.0,
        "gynoid_android": 0.0,
        "glute_proj": 1.0,
        "thigh_full": 1.0,
        "breast_vol": 0.0 if is_male else 1.0,
        "breast_upper": 0.0 if is_male else 0.0,
    }
    bounds = {
        "height_m": (max(1.45, h0 - 0.025), min(2.05, h0 + 0.025)),
        "muscle_z": (-2.2, 2.2),
        "adiposity_z": (-2.4, 2.4),
        "frame_z": (-2.2, 2.2),
        "waist_taper": (-0.6, 1.0),
        "gynoid_android": (-0.8, 0.5),
        "glute_proj": (0.75, 1.45),
        "thigh_full": (0.80, 1.30),
        "breast_vol": (0.0, 0.0) if is_male else (0.60, 1.65),
        "breast_upper": (0.0, 0.0) if is_male else (-0.3, 0.85),
    }
    base_loss, base_rms = eval_body_profile_match(ba, preset_info, is_male, base_params, views)
    best_params = dict(base_params)
    best_loss = base_loss

    # Coordinate search with shrinking steps (3 sweeps)
    keys_order = ["height_m", "adiposity_z", "muscle_z", "frame_z", "waist_taper",
                  "gynoid_android", "glute_proj", "thigh_full", "breast_vol", "breast_upper"]
    if is_male:
        keys_order = [k for k in keys_order if k not in ("breast_vol", "breast_upper")]
    steps = {
        "height_m": 0.03, "adiposity_z": 0.55, "muscle_z": 0.55, "frame_z": 0.55,
        "waist_taper": 0.25, "gynoid_android": 0.22, "glute_proj": 0.12,
        "thigh_full": 0.10, "breast_vol": 0.16, "breast_upper": 0.20,
    }
    for sweep in range(2):
        damp = 0.6 ** sweep
        for k in keys_order:
            lo, hi = bounds[k]
            step = steps[k] * damp
            cur = best_params[k]
            for sgn in (-1.0, 1.0):
                cand_val = float(np.clip(cur + sgn * step, lo, hi))
                if abs(cand_val - cur) < 1e-6:
                    continue
                cand = dict(best_params)
                cand[k] = cand_val
                loss, _ = eval_body_profile_match(ba, preset_info, is_male, cand, views)
                if loss < best_loss:
                    best_loss = loss
                    best_params = cand
                    cur = cand_val

    # Final baseline and fitted evaluation
    p_base, meta_base = eval_benv_body(ba, preset_info, is_male, base_params)
    p_fit, meta_fit = eval_benv_body(ba, preset_info, is_male, best_params)
    _, fit_rms = eval_body_profile_match(ba, preset_info, is_male, best_params, views)
    return (
        {"base_params": base_params, "fit_params": best_params, "base_meta": meta_base, "fit_meta": meta_fit,
         "p_base": p_base, "p_fit": p_fit, "base_loss": base_loss, "fit_loss": best_loss,
         "base_rms": base_rms, "fit_rms": fit_rms},
        views,
        {},
    )


# ---------------------------------------------------------------------------
# Visualization & C++ snippet emitters
# ---------------------------------------------------------------------------
def render_head_lock_sheet(out_png: str, preset: str, st: Dict, stats: Dict,
                           front_img_path: Optional[str], front_ref: Optional[Dict],
                           side_img_path: Optional[str], side_ref: Optional[Dict],
                           px_per_m_front: float, px_per_m_side: float) -> None:
    """Render multi-panel RED=baseline vs CYAN=fitted + 10 mm grid + RMS table."""
    pts_b = st["pts"]
    pts_f = stats["pts_fit"]
    ey = st["eye_y"]
    ez = 0.5 * (st["eye_l"][2] + st["eye_r"][2])
    hc = st["head_c"]
    hs = st["h_scale"]
    fy = st["fy"]
    is_ear = fy[:, 7] > 0.30

    W, H = 1440, 760
    sheet = Image.new("RGB", (W, H), (14, 17, 24))
    dr = ImageDraw.Draw(sheet)
    ft = load_font(20)
    fl = load_font(14)
    fs = load_font(13)

    dr.text((16, 10), f"HERO AUTO-FIT HEAD PROFILE LOCK - {preset.upper()}  (RED=Baseline  vs  CYAN=Fitted C2 Sculpt)",
            fill=(240, 245, 255), font=ft)

    panel_w, panel_h = 450, 560
    top_y = 50
    span_mm = 250.0

    def make_head_bg(ref_info: Optional[Dict], px_per_m: float, is_side: bool) -> Tuple[Image.Image, float, float]:
        bg = Image.new("RGB", (panel_w, panel_h), (18, 22, 30))
        cx_p = panel_w * 0.5
        cy_p = panel_h * 0.50
        if ref_info is not None and ref_info.get("preview_rgba") is not None:
            im_p = ref_info["preview_rgba"]
            sx, sy = ref_info["scale_xy"]
            x0_orig = ref_info.get("crop_x0_orig", 0.0)
            y0_orig = ref_info.get("crop_y0_orig", 0.0)
            src_px = max(32.0, span_mm / 1000.0 * px_per_m)
            if is_side:
                cxi = ref_info["eye_x"]
                cyi = ref_info["eye_y"]
            else:
                cxi = ref_info["eye_cx"]
                cyi = ref_info["eye_cy"]
            # Convert source image px crop box into preview_rgba px
            x0_p = (cxi - src_px * 0.5 - x0_orig) / sx
            y0_p = (cyi - src_px * (cy_p / panel_h) - y0_orig) / sy
            x1_p = ((cxi + src_px * 0.5) - x0_orig) / sx
            y1_p = ((cyi + src_px * (1.0 - cy_p / panel_h)) - y0_orig) / sy
            pw, ph = im_p.size
            im_pad = Image.new("RGBA", (pw + 2048, ph + 2048), (0, 0, 0, 0))
            im_pad.paste(im_p, (1024, 1024))
            crop = im_pad.resize(
                (panel_w, panel_h),
                Image.Resampling.LANCZOS,
                box=(x0_p + 1024, y0_p + 1024, x1_p + 1024, y1_p + 1024),
            )
            bg.paste(crop, (0, 0), crop)
        return bg, cx_p, cy_p

    def draw_grid_and_title(img: Image.Image, title: str) -> None:
        d = ImageDraw.Draw(img)
        scale_mm = panel_w / span_mm
        cx_p, cy_p = panel_w * 0.5, panel_h * 0.50
        for mm in range(-110, 111, 10):
            xx = int(round(cx_p + mm * scale_mm))
            col = (95, 130, 155) if mm == 0 else (52, 68, 84)
            d.line([(xx, 26), (xx, panel_h)], fill=col, width=1)
            if mm % 20 == 0:
                d.text((xx + 2, panel_h - 16), f"{mm:+d}", fill=(175, 205, 220), font=fs)
        for mm in range(-120, 121, 10):
            yy = int(round(cy_p + mm * scale_mm))
            col = (95, 130, 155) if mm == 0 else (52, 68, 84)
            d.line([(0, yy), (panel_w, yy)], fill=col, width=1)
            if mm % 20 == 0:
                d.text((4, yy + 1), f"{mm:+d}", fill=(175, 205, 220), font=fs)
        d.rectangle([0, 0, panel_w, 26], fill=(8, 10, 14))
        d.text((8, 5), title, fill=(255, 225, 130), font=fl)

    # Panel 1: Front
    bg1, cx1, cy1 = make_head_bg(front_ref, px_per_m_front, False)
    draw_grid_and_title(bg1, "FRONT VIEW (10 mm grid) - RED=Base vs CYAN=Fit")
    dr1 = ImageDraw.Draw(bg1)
    ppm_f = (panel_w / span_mm) * 1000.0
    for arr_p, col in ((pts_b, (255, 50, 50)), (pts_f, (0, 245, 255))):
        vis = (arr_p[:, 2] > hc[2] - 0.085) & (~st["is_collar"])
        px = cx1 + arr_p[vis, 0] * ppm_f
        py = cy1 - (arr_p[vis, 1] - ey) * ppm_f
        ok = (px >= 0) & (px < panel_w - 1) & (py >= 27) & (py < panel_h - 1)
        px, py = px[ok], py[ok]
        for x0, y0 in zip(px[::2], py[::2]):
            dr1.point((int(x0), int(y0)), fill=col)
        vis_c = vis & (st["fy"][:, 7] < 0.30)
        pxc = cx1 + arr_p[vis_c, 0] * ppm_f
        pyc = cy1 - (arr_p[vis_c, 1] - ey) * ppm_f
        for y_bin in range(28, panel_h - 2, 4):
            mb = (pyc >= y_bin) & (pyc < y_bin + 4)
            if np.any(mb):
                for x_ext in (float(np.min(pxc[mb])), float(np.max(pxc[mb]))):
                    dr1.ellipse([x_ext - 1.5, y_bin - 0.5, x_ext + 1.5, y_bin + 3.5], fill=col)
    sheet.paste(bg1, (15, top_y))

    # Panel 2: Side sagittal profile
    bg2, cx2, cy2 = make_head_bg(side_ref, px_per_m_side, True)
    draw_grid_and_title(bg2, "SIDE PROFILE (10 mm grid) - RED=Base vs CYAN=Fit")
    dr2 = ImageDraw.Draw(bg2)
    vis_px_m = panel_w / (span_mm / 1000.0)
    mid_ant = (~st["is_collar"]) & (np.abs(pts_b[:, 0]) < 0.022 * hs) & (pts_b[:, 2] > hc[2] + 0.02 * hs)
    z3_nose = float(np.percentile(pts_b[mid_ant, 2], 98)) if mid_ant.sum() > 4 else st["nose_tip"][2]
    if side_ref is not None:
        facing_r = side_ref["facing_right"]
        sign_x = 1.0 if facing_r else -1.0
        sey = side_ref["eye_y"]
        yrows = side_ref["y_rows_orig"]
        y_lo = sey + 0.020 * px_per_m_side
        y_hi = sey + 0.075 * px_per_m_side
        mz = (yrows >= y_lo) & (yrows <= y_hi)
        if np.any(mz):
            ref_nose_x = float(
                np.nanmax(side_ref["xmaxs"][mz]) if facing_r else np.nanmin(side_ref["xmins"][mz])
            )
        else:
            ref_nose_x = float(side_ref["eye_x"])
        nose_panel_x = cx2 + sign_x * (ref_nose_x - side_ref["eye_x"]) * (vis_px_m / px_per_m_side)
        for arr_p, col in ((pts_b, (255, 50, 50)), (pts_f, (0, 245, 255))):
            vis = (np.abs(arr_p[:, 0]) < 0.042 * hs) & (~st["is_collar"]) & (~is_ear)
            px = nose_panel_x + sign_x * (arr_p[vis, 2] - z3_nose) * vis_px_m
            py = cy2 - (arr_p[vis, 1] - ey) * vis_px_m
            ok = (px >= 0) & (px < panel_w - 1) & (py >= 27) & (py < panel_h - 1)
            px, py = px[ok], py[ok]
            for x0, y0 in zip(px[::2], py[::2]):
                dr2.point((int(x0), int(y0)), fill=col)
            for y_bin in range(28, panel_h - 2, 4):
                mb = (py >= y_bin) & (py < y_bin + 4)
                if np.any(mb):
                    for x_ext in (float(np.min(px[mb])), float(np.max(px[mb]))):
                        dr2.ellipse([x_ext - 1.5, y_bin - 0.5, x_ext + 1.5, y_bin + 3.5], fill=col)
    else:
        for arr_p, col in ((pts_b, (255, 50, 50)), (pts_f, (0, 245, 255))):
            vis = (np.abs(arr_p[:, 0]) < 0.038 * hs) & (~st["is_collar"]) & (~is_ear)
            px = cx2 + (arr_p[vis, 2] - ez) * vis_px_m
            py = cy2 - (arr_p[vis, 1] - ey) * vis_px_m
            ok = (px >= 0) & (px < panel_w - 1) & (py >= 27) & (py < panel_h - 1)
            px, py = px[ok], py[ok]
            for y_bin in range(28, panel_h - 2, 4):
                mb = (py >= y_bin) & (py < y_bin + 4)
                if np.any(mb):
                    for x_ext in (float(np.min(px[mb])), float(np.max(px[mb]))):
                        dr2.ellipse([x_ext - 1.5, y_bin - 0.5, x_ext + 1.5, y_bin + 3.5], fill=col)
    sheet.paste(bg2, (15 + panel_w + 15, top_y))

    # Panel 3: 3D 3/4 perspective point cloud (Front-Left) with 10 mm grid
    bg3 = Image.new("RGB", (panel_w, panel_h), (18, 22, 30))
    dr3 = ImageDraw.Draw(bg3)
    draw_grid_and_title(bg3, "3/4 PERSPECTIVE - RED=Base vs CYAN=Fit")
    ang = math.radians(-28.0)
    ca, sa = math.cos(ang), math.sin(ang)
    for arr_p, col in ((pts_b, (255, 55, 55)), (pts_f, (0, 245, 255))):
        rx = arr_p[:, 0] * ca - arr_p[:, 2] * sa
        rz = arr_p[:, 0] * sa + arr_p[:, 2] * ca
        vis = (~st["is_collar"]) & (rz > hc[2] - 0.085)
        px = cx2 + rx[vis] * vis_px_m
        py = cy2 - (arr_p[vis, 1] - ey) * vis_px_m
        ok = (px >= 0) & (px < panel_w - 1) & (py >= 27) & (py < panel_h - 1)
        px, py = px[ok], py[ok]
        for x0, y0 in zip(px[::2], py[::2]):
            dr3.point((int(x0), int(y0)), fill=col)
        for y_bin in range(28, panel_h - 2, 4):
            mb = (py >= y_bin) & (py < y_bin + 4)
            if np.any(mb):
                for x_ext in (float(np.min(px[mb])), float(np.max(px[mb]))):
                    dr3.ellipse([x_ext - 1.5, y_bin - 0.5, x_ext + 1.5, y_bin + 3.5], fill=col)
    sheet.paste(bg3, (15 + 2 * (panel_w + 15), top_y))

    # Bottom RMS table
    ty = top_y + panel_h + 14
    dr.rectangle([15, ty, W - 15, H - 12], fill=(20, 26, 38), outline=(60, 80, 105))
    dr.text((28, ty + 8), "FIT METRICS & HARD INVARIANTS (C2 MACRO + ANALYTICAL GAUSSIAN SCULPT)", fill=(255, 225, 130), font=fl)
    lines = [
        f"Front Silhouette RMS  : {stats['rms_front_before']:5.2f} mm  ->  {stats['rms_front_after']:5.2f} mm   "
        f"| Side Sagittal RMS : {stats['rms_side_before']:5.2f} mm  ->  {stats['rms_side_after']:5.2f} mm "
        f"(ant {stats['rms_side_ant_before']:.1f}->{stats['rms_side_ant_after']:.1f} / post {stats['rms_side_post_before']:.1f}->{stats['rms_side_post_after']:.1f})",
        f"Vertical Crown/Chin RMS : {stats['rms_vert_before']:5.2f} mm -> {stats['rms_vert_after']:5.2f} mm   |   "
        f"Neck Collar Displacement : {stats['collar_disp_mm']:.4f} mm (MUST BE 0.0000 mm)   |   "
        f"Flipped Triangles : {stats['flipped_tris']} (MUST BE 0)   |   Mesh : {st['pts'].shape[0]} verts / {st['tris'].shape[0]} tris",
        f"Front Ref : {os.path.basename(front_img_path) if front_img_path else 'synthetic'}   |   "
        f"Side Ref : {os.path.basename(side_img_path) if side_img_path else 'synthetic'}   |   "
        f"h_scale : {hs:.4f}   |   IPD : {2.0 * st['eye_x'] * 1000.0:.2f} mm",
    ]
    for idx, ln in enumerate(lines):
        dr.text((28, ty + 32 + idx * 24), ln, fill=(215, 230, 245), font=fs)

    sheet.save(out_png)


def render_body_4view_lock(out_png: str, preset: str, ba: Dict, opt: Dict, views: Dict[str, Dict]) -> None:
    """Render 4-panel FRONT/BACK/LEFT/RIGHT RED=baseline vs CYAN=fitted + error table."""
    p_base = opt["p_base"]
    p_fit = opt["p_fit"]
    pr = ba["pr"]
    st_sc = opt["fit_meta"]["st_scale"]
    p_base_viz = adduct_arms_body(p_base, pr, st_sc)
    p_fit_viz = adduct_arms_body(p_fit, pr, st_sc)
    h_fit = opt["fit_params"]["height_m"]

    W, H = 1520, 820
    sheet = Image.new("RGB", (W, H), (14, 17, 24))
    dr = ImageDraw.Draw(sheet)
    ft = load_font(20)
    fl = load_font(14)
    fs = load_font(13)
    dr.text((16, 10), f"HERO AUTO-FIT 4-VIEW BODY LOCK - {preset.upper()}  (RED=Baseline  vs  CYAN=Fitted BENV0002 Genotype)",
            fill=(240, 245, 255), font=ft)

    panel_w, panel_h = 365, 620
    top_y = 48
    view_order = [v for v in ("front", "back", "left", "right") if v in views and views[v] is not None]
    if not view_order:
        view_order = ["front"]

    for ci, vname in enumerate(view_order[:4]):
        vref = views[vname]
        bg = Image.new("RGB", (panel_w, panel_h), (16, 20, 28))
        im = vref.get("preview_rgba")
        if im is None:
            im_o = Image.open(vref["path"]).convert("RGBA")
            W0, H0 = im_o.size
            sc = min(1.0, 1024.0 / max(W0, H0))
            im = (
                im_o.resize((max(1, int(W0 * sc)), max(1, int(H0 * sc))), Image.Resampling.BILINEAR)
                if sc < 1.0
                else im_o
            )
        W0, H0 = im.size
        yt_v, yb_v = vref["yt"], vref["yb"]
        xs_v = np.where(np.asarray(im)[..., 3] > 30)[1]
        xm0, xM0 = (int(xs_v.min()), int(xs_v.max())) if len(xs_v) else (0, W0 - 1)
        pad_y = int(0.03 * (yb_v - yt_v))
        pad_x = int(0.09 * max(1, xM0 - xm0))
        cx0 = max(0, xm0 - pad_x)
        cy0 = max(0, yt_v - pad_y)
        cx1_b = min(W0, xM0 + pad_x)
        cy1_b = min(H0, yb_v + pad_y)
        cw = max(1, cx1_b - cx0)
        ch = max(1, cy1_b - cy0)
        crop = im.crop((cx0, cy0, cx1_b, cy1_b))
        # Preserve aspect ratio inside panel
        sc_fit = min(panel_w / cw, panel_h / ch)
        rw = max(1, int(round(cw * sc_fit)))
        rh = max(1, int(round(ch * sc_fit)))
        crop_r = crop.resize((rw, rh), Image.Resampling.LANCZOS)
        ox = (panel_w - rw) // 2
        oy = (panel_h - rh) // 2
        bg.paste(crop_r, (ox, oy), crop_r)

        ppm = (vref["H_px"] / h_fit) * sc_fit if vref["H_px"] > 0 else panel_h / 2000.0
        yb_panel = oy + (yb_v - cy0) * sc_fit
        cx_panel = ox + (vref["cx_body"] - cx0) * sc_fit

        d = ImageDraw.Draw(bg)
        for cm in range(0, 190, 10):
            yy = int(round(yb_panel - (cm / 100.0) * ppm))
            if 28 < yy < panel_h - 4:
                d.line([(0, yy), (panel_w, yy)], fill=(42, 56, 70), width=1)
                d.text((4, yy - 13), f"{cm:3d}cm", fill=(150, 180, 190), font=fs)
        d.rectangle([0, 0, panel_w, 26], fill=(8, 10, 14))
        d.text((8, 5), f"{vname.upper()}  RED=Base / CYAN=Fit  (RMS {opt['base_rms'].get(vname, 0):.1f} -> {opt['fit_rms'].get(vname, 0):.1f} mm)",
               fill=(255, 225, 130), font=fl)

        z_mid_base = 0.5 * (p_base_viz[pr == 0, 2].min() + p_base_viz[pr == 0, 2].max())
        for parr, col in ((p_base_viz, (255, 55, 55)), (p_fit_viz, (0, 245, 255))):
            if vname in ("front", "back"):
                sgn = 1.0 if vname == "front" else -1.0
                px = cx_panel + sgn * parr[:, 0] * ppm
                py = yb_panel - parr[:, 1] * ppm
                vis = np.ones(len(parr), dtype=bool)
            else:
                sgn = 1.0 if vref["facing_right"] else -1.0
                px = cx_panel + sgn * (parr[:, 2] - z_mid_base) * ppm
                py = yb_panel - parr[:, 1] * ppm
                vis = (pr == 0) | (pr == 3) | (pr == 4)
            ok = vis & (px >= 2) & (px < panel_w - 2) & (py >= 28) & (py < panel_h - 2)
            pxs, pys = px[ok], py[ok]
            for y_bin in range(28, panel_h - 2, 6):
                mb = (pys >= y_bin) & (pys < y_bin + 6)
                if np.any(mb):
                    for x_ext in (float(np.min(pxs[mb])), float(np.max(pxs[mb]))):
                        d.ellipse([x_ext - 1.6, y_bin + 1.4, x_ext + 1.6, y_bin + 4.6], fill=col)
        sheet.paste(bg, (15 + ci * (panel_w + 15), top_y))

    ty = top_y + panel_h + 14
    dr.rectangle([15, ty, W - 15, H - 12], fill=(20, 26, 38), outline=(60, 80, 105))
    dr.text((28, ty + 8), "BENV0002 4-VIEW SILHOUETTE RMS (mm) - BEFORE vs AFTER", fill=(255, 225, 130), font=fl)
    cols_txt = []
    for vname in ("front", "back", "left", "right"):
        if vname in opt["base_rms"]:
            cols_txt.append(f"{vname.upper()}: {opt['base_rms'][vname]:5.1f} -> {opt['fit_rms'][vname]:5.1f} mm")
    dr.text((28, ty + 34), "   |   ".join(cols_txt) if cols_txt else "No 4-view references found", fill=(215, 230, 245), font=fs)

    fp = opt["fit_params"]
    mp = opt["fit_meta"]
    dr.text((28, ty + 60),
            f"height_m={fp['height_m']:.3f} | muscle_z={fp['muscle_z']:+.2f} (SMMI={mp['smmi']:.2f}) | "
            f"adiposity_z={fp['adiposity_z']:+.2f} (BF={mp['bf']*100:.1f}%) | frame_z={fp['frame_z']:+.2f} (scale={mp['frame_scale']:.3f})",
            fill=(215, 230, 245), font=fs)
    dr.text((28, ty + 84),
            f"waist_taper={fp['waist_taper']:+.2f} | gynoid_android={fp['gynoid_android']:+.2f} | "
            f"glute_proj={fp['glute_proj']:.2f} | thigh_full={fp['thigh_full']:.2f} | "
            f"breast_vol={fp['breast_vol']:.2f} | breast_upper={fp['breast_upper']:+.2f}",
            fill=(215, 230, 245), font=fs)
    sheet.save(out_png)


def emit_face_sculpt_snippet(out_path: str, preset_id: str, st: Dict, stats: Dict) -> None:
    """Write ready-to-merge English ASCII C++ function for face_hero_sculpts.cpp."""
    snake = to_snake_ascii(preset_id)
    defs = stats["defs"]
    c = stats["c"]
    lines = [
        "// SPDX-License-Identifier: AGPL-3.0-only",
        f"// Auto-fitted C2-smooth 1:1 craniofacial sculpt for preset `{snake}`",
        "// Generated by tools/fit_hero_profile_auto.py",
        f"// Fit metrics: front RMS {stats['rms_front_before']:.2f} -> {stats['rms_front_after']:.2f} mm | "
        f"side RMS {stats['rms_side_before']:.2f} -> {stats['rms_side_after']:.2f} mm | "
        f"collar disp {stats['collar_disp_mm']:.4f} mm | flipped tris {stats['flipped_tris']}",
        "//",
        "// Merge into src/anatomy/face/face_hero_sculpts.cpp and dispatch when preset matches:",
        f"//   if (parsed_preset && cur_preset == CharacterGenotypePreset::{to_pascal_case(preset_id)})",
        f"//     apply_{snake}_1to1_vertex_sculpt(*this, p, sx, ax, ant_mask, w_head_zone, w_lid_up, w_lid_lo, w_lips, w_ear);",
        "",
        f"void apply_{snake}_1to1_vertex_sculpt(",
        "    const FaceHeadState& st,",
        "    V3& p,",
        "    float sx,",
        "    float ax,",
        "    float ant_mask,",
        "    float w_head_zone,",
        "    float w_lid_up,",
        "    float w_lid_lo,",
        "    float w_lips,",
        "    float w_ear) noexcept {",
        "  (void)ant_mask;",
        "  (void)w_lid_up;",
        "  (void)w_lid_lo;",
        "  (void)w_lips;",
        "  (void)w_ear;",
        "  // w_head_zone is strictly 0.0 on the neck collar (guarantees 0.0000 mm collar seam)",
        "  if (w_head_zone < 1e-4f) return;",
        "  const float h_scale = st.h_scale;",
        "  const float eye_y = st.eye_y;",
        "  const float head_c_z = st.head_c.z;",
        "  const float z0 = p.z;",
        "  const float dy_pos = eye_y - p.y;",
        "  const float ax_n = ax / h_scale;",
        "  const float dy_n = dy_pos / h_scale;",
        "  const float dz_n = (z0 - head_c_z) / h_scale;",
        "  const float lat_sm = 1.0f - std::exp(-std::pow(ax / (0.015f * h_scale), 2.0f));",
        "  float dx_acc = 0.0f;",
        "  float dy_acc = 0.0f;",
        "  float dz_acc = 0.0f;",
        "  // Macro C2 cranium/face features (exact mirror of fit_hero_profile_auto.py):",
        f"  {{ // Macro 0: upper cranium lateral taper (c = {float(c[0]):+.6f}f)",
        "    const float f_lat = smoothstep01(0.042f * h_scale, 0.082f * h_scale, ax) *",
        "                        smoothstep01(-0.115f * h_scale, -0.040f * h_scale, dy_pos) *",
        "                        (1.0f - smoothstep01(-0.015f * h_scale, 0.010f * h_scale, dy_pos)) * w_head_zone;",
        f"    dx_acc += ({float(c[0]):+.6f}f) * (-sx) * f_lat;",
        "  }",
        f"  {{ // Macro 1: cranial crown vertical lock (c = {float(c[1]):+.6f}f)",
        "    const float f_crown = smoothstep01(0.040f * h_scale, 0.115f * h_scale, -dy_pos) * w_head_zone;",
        f"    dy_acc += ({float(c[1]):+.6f}f) * (-f_crown);",
        "  }",
        f"  {{ // Macro 2: posterior cranium AP compression (c = {float(c[2]):+.6f}f)",
        "    const float z_piv = head_c_z + 0.036f * h_scale;",
        "    const float d_post = std::max(0.0f, z_piv - z0);",
        "    const float f_occ = d_post * smoothstep01(0.0f, 0.080f * h_scale, d_post) *",
        "                        (1.0f - smoothstep01(0.030f * h_scale, 0.165f * h_scale, std::max(0.0f, dy_pos))) * w_head_zone;",
        f"    dz_acc += ({float(c[2]):+.6f}f) * f_occ;",
        "  }",
        f"  {{ // Macro 3: anterior forehead sagittal slope (c = {float(c[3]):+.6f}f)",
        "    const float f_fh = smoothstep01(-0.095f * h_scale, -0.025f * h_scale, dy_pos) *",
        "                       (1.0f - smoothstep01(0.0f, 0.025f * h_scale, dy_pos)) *",
        "                       (1.0f - smoothstep01(0.035f * h_scale, 0.072f * h_scale, ax)) * w_head_zone;",
        f"    dz_acc += ({float(c[3]):+.6f}f) * f_fh;",
        "  }",
        f"  {{ // Macro 4: lower-face vertical balance (c = {float(c[4]):+.6f}f)",
        "    const float f_low = smoothstep01(0.020f * h_scale, 0.060f * h_scale, dy_pos) *",
        "                        (1.0f - smoothstep01(0.105f * h_scale, 0.155f * h_scale, dy_pos)) * w_head_zone;",
        f"    dy_acc += ({float(c[4]):+.6f}f) * f_low;",
        "  }",
    ]
    for k, d in enumerate(defs):
        if d.get("macro_idx", -1) >= 0:
            continue
        ck = float(c[k])
        if abs(ck) < 1e-5:
            continue
        lines.append("  {")
        lines.append(f"    // Gaussian {k + 1}: {d['name']} (c = {ck:+.6f}f)")
        lines.append(f"    const float g = std::exp(-std::pow((ax_n - ({d['mu_ax']:.5f}f)) / {d['sig_ax']:.5f}f, 2.0f) -")
        lines.append(f"                           std::pow((dy_n - ({d['mu_dy']:.5f}f)) / {d['sig_dy']:.5f}f, 2.0f) -")
        lines.append(f"                           std::pow((dz_n - ({d['mu_dz']:.5f}f)) / {d['sig_dz']:.5f}f, 2.0f)) * w_head_zone;")
        if d.get("allow_dx", False):
            lines.append(f"    dx_acc += ({ck:+.6f}f) * sx * g * lat_sm;")
        if d.get("allow_dy", False):
            lines.append(f"    dy_acc += ({ck:+.6f}f) * g;")
        if d.get("allow_dz", False):
            lines.append(f"    dz_acc += ({ck:+.6f}f) * g;")
        lines.append("  }")
    lines += [
        "  p.x += dx_acc;",
        "  p.y += dy_acc;",
        "  p.z += dz_acc;",
        "}",
        "",
    ]
    content = "\n".join(lines)
    content.encode("ascii")
    with open(out_path, "w", encoding="ascii") as f:
        f.write(content)


def emit_body_genotype_txt(out_path: str, preset_id: str, preset_info: Dict, opt: Dict) -> None:
    """Write ready-to-merge human_genotype.cpp block."""
    snake = to_snake_ascii(preset_id)
    pascal = to_pascal_case(preset_id)
    fp = opt["fit_params"]
    mp = opt["fit_meta"]
    rms_summary = " | ".join(f"{k}: {opt['base_rms'][k]:.1f}->{opt['fit_rms'][k]:.1f} mm" for k in opt["fit_rms"])
    lines = [
        f"// Auto-fitted BENV0002 4-view body genotype block for preset `{snake}`",
        "// Generated by tools/fit_hero_profile_auto.py",
        f"// Derived morphology: height={fp['height_m']:.3f} m | SMMI={mp['smmi']:.3f} | "
        f"BF={mp['bf']*100.0:.2f}% | frame_scale={mp['frame_scale']:.4f}",
        f"// 4-view silhouette RMS: {rms_summary}",
        "",
        "// --- 1. In make_character_genotype_preset case CharacterGenotypePreset::" + pascal + " ---",
        f"  g.height_m = {fp['height_m']:.3f};",
        f"  g.polygenic_muscle_z = {fp['muscle_z']:+.3f}f;",
        f"  g.polygenic_adiposity_z = {fp['adiposity_z']:+.3f}f;",
        f"  g.polygenic_frame_z = {fp['frame_z']:+.3f}f;",
        "",
        "// --- 2. In apply_genotype_to_body_genome (after hannah_moeller branch) ---",
        f"  if (gt.preset_id == \"{snake}\") {{",
        f"    genome.phenotype.waist_taper_bias = {fp['waist_taper']:+.3f};",
        f"    genome.phenotype.gynoid_android_bias = {fp['gynoid_android']:+.3f};",
        f"    genome.phenotype.gluteal_projection_scale = {fp['glute_proj']:.3f};",
        f"    genome.phenotype.thigh_fullness_scale = {fp['thigh_full']:.3f};",
        f"    genome.phenotype.breast_volume_scale = {fp['breast_vol']:.3f};",
        f"    genome.phenotype.breast_upper_pole_bias = {fp['breast_upper']:+.3f};",
        "  }",
        "",
    ]
    content = "\n".join(lines)
    content.encode("ascii")
    with open(out_path, "w", encoding="ascii") as f:
        f.write(content)


def emit_photo_estimator_json(
    out_path: str,
    preset_id: str,
    is_male: bool,
    st: Dict,
    stats: Dict,
    front_ref: Optional[Dict],
    opt: Dict,
    body_views: Dict[str, Dict],
) -> Dict:
    """Export strict ASCII JSON compatible with `bs::parse_algorithmic_observation_json`."""
    snake = to_snake_ascii(preset_id)
    fp = opt["fit_params"]
    mp = opt["fit_meta"]

    # Facial anthropometric ratios from front reference (or fitted 3D baseline)
    facial_ratios: Dict[str, object] = {"has_ratios": False}
    if front_ref is not None and float(front_ref.get("ipd_px", 0.0)) > 5.0:
        ipd = float(front_ref["ipd_px"])
        face_w = float(max(1.0, front_ref.get("face_w", ipd * 2.15)))
        eye_to_chin = max(1.0, float(front_ref.get("chin_y", 0.0)) - float(front_ref.get("eye_cy", 0.0)))
        morph_face_h = 1.16 * eye_to_chin
        facial_ratios = {
            "has_ratios": True,
            "ipd_px": round(ipd, 2),
            "bizygomatic_to_ipd": round(float(np.clip(face_w / ipd, 1.4, 3.2)), 4),
            "face_height_to_bizygomatic": round(float(np.clip(morph_face_h / face_w, 0.65, 1.20)), 4),
            "landmark_quality_01": 0.85,
        }

    # Body silhouette ratios from front view + fitted genotype scale
    body_sil: Dict[str, object] = {
        "has_silhouette": True,
        "height_hint_m": round(float(fp["height_m"]), 4),
        "silhouette_quality_01": 0.85 if body_views else 0.50,
    }
    fv = body_views.get("front")
    if fv is not None and float(fv.get("H_px", 0.0)) > 20.0:
        h_grid = np.asarray(fv["h_grid"], dtype=np.float64)
        pw = np.asarray(fv["prof_w"], dtype=np.float64)
        H_px = float(fv["H_px"])
        sh_w = float(np.interp(0.815, h_grid, pw))
        waist_w = float(np.min(pw[(h_grid >= 0.56) & (h_grid <= 0.66)])) if np.any((h_grid >= 0.56) & (h_grid <= 0.66)) else float(np.interp(0.61, h_grid, pw))
        hip_w = float(np.max(pw[(h_grid >= 0.47) & (h_grid <= 0.55)])) if np.any((h_grid >= 0.47) & (h_grid <= 0.55)) else float(np.interp(0.51, h_grid, pw))
        if hip_w > 4.0:
            body_sil["shoulder_to_hip_ratio"] = round(float(np.clip(sh_w / hip_w, 0.78, 1.60)), 4)
            body_sil["waist_to_hip_ratio"] = round(float(np.clip(waist_w / hip_w, 0.58, 1.12)), 4)
        body_sil["shoulder_to_height_ratio"] = round(float(np.clip(sh_w / H_px, 0.15, 0.33)), 4)
        # Approximate circumferential WHtR from coronal waist width using ~2.78 ellipse perimeter/width factor
        body_sil["waist_to_height_ratio"] = round(float(np.clip((waist_w * 2.78) / H_px, 0.33, 0.74)), 4)

    payload = {
        "schema_version": 1,
        "source_tool": "tools/fit_hero_profile_auto.py",
        "preset_id": snake,
        "sex": "male" if is_male else "female",
        "facial_ratios": facial_ratios,
        "body_silhouette": body_sil,
        "fitted_body_params": {k: round(float(v), 4) for k, v in fp.items()},
        "fitted_body_meta": {k: round(float(v), 4) for k, v in mp.items()},
        "head_fit_metrics": {
            "ipd_mm": round(float(2.0 * st["eye_x"] * 1000.0), 2),
            "h_scale": round(float(st["h_scale"]), 4),
            "rms_front_before_mm": round(float(stats["rms_front_before"]), 3),
            "rms_front_after_mm": round(float(stats["rms_front_after"]), 3),
            "rms_side_before_mm": round(float(stats["rms_side_before"]), 3),
            "rms_side_after_mm": round(float(stats["rms_side_after"]), 3),
            "rms_vert_before_mm": round(float(stats["rms_vert_before"]), 3),
            "rms_vert_after_mm": round(float(stats["rms_vert_after"]), 3),
            "collar_disp_mm": round(float(stats["collar_disp_mm"]), 5),
            "flipped_tris": int(stats["flipped_tris"]),
        },
        "body_fit_metrics": {
            "base_rms_mm": {k: round(float(v), 3) for k, v in opt["base_rms"].items()},
            "fit_rms_mm": {k: round(float(v), 3) for k, v in opt["fit_rms"].items()},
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
            "Automatic Hero Profile Fitter (BFAC0001 3D Head Sculpt + BENV0002 4-View Body Genotype).\n"
            "Solves C2-smooth craniofacial sculpt coefficients (0.0000 mm neck collar, 0 flipped tris),\n"
            "optimizes BENV0002 body parameters across 4 views, and exports proof sheets, C++ snippets,\n"
            "and a JSON observation compatible with `src/core/photo_to_body_estimator.h`."
        ),
        epilog=(
            "Example:\n"
            "  python3 tools/fit_hero_profile_auto.py \\\n"
            "    --hero-dir /path/to/hero_refs \\\n"
            "    --preset lukas_weber \\\n"
            "    --sex male \\\n"
            "    --out-dir /tmp/lukas_fit"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--hero-dir", required=True, help="Hero reference image directory")
    parser.add_argument("--preset", required=True, help="Character preset slug (e.g. lukas_weber, sabine_sova2)")
    parser.add_argument("--sex", required=True, choices=["female", "male"], help="Hero biological sex")
    parser.add_argument("--out-dir", required=True, help="Output directory for proof PNGs, JSON, and C++ snippets")
    parser.add_argument("--out-json", default=None, help="Output estimator JSON path (default: <out-dir>/<preset>_fit_observation.json)")
    parser.add_argument("--face-atlas", default=None, help="Optional explicit BFAC0001 binary path")
    parser.add_argument("--body-atlas", default=None, help="Optional explicit BENV0002 binary path")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    is_male = (args.sex.lower() == "male")
    preset_info = parse_genotype_preset(args.preset)
    preset_info["sex"] = args.sex.lower()
    snake = to_snake_ascii(args.preset)

    print(f"[fit_hero_profile_auto] preset={args.preset} sex={args.sex} hero_dir={args.hero_dir}", flush=True)
    refs = discover_hero_references(args.hero_dir)
    print(f"[fit_hero_profile_auto] discovered references ({len(refs)}):", flush=True)
    for k, v in sorted(refs.items()):
        print(f"  {k:22s}: {v}", flush=True)

    # 1. Load BFAC0001 and build baseline head
    fa = load_face_atlas(args.face_atlas)
    st = build_face_baseline(fa, preset_info, is_male)
    hs = st["h_scale"]

    # 2. Extract front head contour (hairless > haired > body front crop)
    front_img_path = None
    front_ref = None
    crop_body_front = False
    if "head_front_hairless" in refs:
        front_img_path = refs["head_front_hairless"]
        front_ref = extract_front_head_contour(front_img_path, crop_body_head=False)
    elif "head_front_haired" in refs:
        front_img_path = refs["head_front_haired"]
        front_ref = extract_front_head_contour(front_img_path, crop_body_head=False)
    elif "body_front" in refs:
        front_img_path = refs["body_front"]
        front_ref = extract_front_head_contour(front_img_path, crop_body_head=True)
        crop_body_front = True

    # IPD scale from front reference
    ipd_m = max(0.045, 2.0 * st["eye_x"])
    if front_ref is not None and front_ref["ipd_px"] > 5.0:
        px_per_m_front = front_ref["ipd_px"] / ipd_m
        ipd_px_log = f"{front_ref['ipd_px']:.1f}px"
    else:
        px_per_m_front = 7000.0
        ipd_px_log = "n/a"
    print(f"[fit_hero_profile_auto] front head ref: {os.path.basename(front_img_path) if front_img_path else 'none'} | "
          f"IPD={ipd_px_log} ({ipd_m*1000:.1f}mm) -> {px_per_m_front:.1f} px/m", flush=True)

    # 3. Extract side profile contour (hairless side > haired side > body left/right crop)
    side_img_path = None
    side_ref = None
    if "head_right_hairless" in refs:
        side_img_path = refs["head_right_hairless"]
        side_ref = extract_side_head_contour(side_img_path, crop_body_head=False)
    elif "head_left_hairless" in refs:
        side_img_path = refs["head_left_hairless"]
        side_ref = extract_side_head_contour(side_img_path, crop_body_head=False)
    elif "head_right_haired" in refs:
        side_img_path = refs["head_right_haired"]
        side_ref = extract_side_head_contour(side_img_path, crop_body_head=False)
    elif "head_left_haired" in refs:
        side_img_path = refs["head_left_haired"]
        side_ref = extract_side_head_contour(side_img_path, crop_body_head=False)
    elif "body_right" in refs:
        side_img_path = refs["body_right"]
        side_ref = extract_side_head_contour(side_img_path, crop_body_head=True)
    elif "body_left" in refs:
        side_img_path = refs["body_left"]
        side_ref = extract_side_head_contour(side_img_path, crop_body_head=True)

    # Scale for side profile: matched-resolution head/body views share identical zoom;
    # otherwise scale by front vs side skull height ratio.
    if side_ref is not None and front_ref is not None:
        f_w, f_h = front_ref["orig_size"]
        s_w, s_h = side_ref["orig_size"]
        same_zoom = (abs(f_w - s_w) <= 0.10 * max(f_w, s_w)) and (abs(f_h - s_h) <= 0.10 * max(f_h, s_h))
        if same_zoom:
            px_per_m_side = px_per_m_front
        else:
            ratio = float(np.clip(front_ref["skull_h"] / max(20.0, side_ref["skull_h"]), 0.5, 2.5))
            px_per_m_side = px_per_m_front * ratio
    else:
        px_per_m_side = px_per_m_front
    if side_ref is not None:
        print(f"[fit_hero_profile_auto] side head ref: {os.path.basename(side_img_path)} | "
              f"facing_right={side_ref['facing_right']} | skull_h={side_ref['skull_h']:.1f}px | {px_per_m_side:.1f} px/m",
              flush=True)

    # 4. Solve regularized C2-smooth head sculpt
    haired_side = (
        crop_body_front
        or (side_img_path is not None and "hairless" not in os.path.basename(side_img_path).lower())
    )
    stats, _ = solve_head_sculpt(fa, st, front_ref, side_ref, px_per_m_front, px_per_m_side,
                                 haired_side=haired_side)
    print(f"[fit_hero_profile_auto] head sculpt solved: "
          f"front {stats['rms_front_before']:.2f}->{stats['rms_front_after']:.2f} mm, "
          f"side {stats['rms_side_before']:.2f}->{stats['rms_side_after']:.2f} mm "
          f"(ant {stats['rms_side_ant_before']:.2f}->{stats['rms_side_ant_after']:.2f}, "
          f"post {stats['rms_side_post_before']:.2f}->{stats['rms_side_post_after']:.2f}), "
          f"vert {stats['rms_vert_before']:.2f}->{stats['rms_vert_after']:.2f} mm, "
          f"collar={stats['collar_disp_mm']:.4f} mm, flipped={stats['flipped_tris']}", flush=True)

    # 5. Load BENV0002 and fit 4-view body genotype (parallel image decode + reduce(4))
    ba = load_body_atlas(args.body_atlas)
    body_views: Dict[str, Dict] = {}
    body_tasks: List[Tuple[str, str]] = [
        (vname, refs[f"body_{vname}"])
        for vname in ("front", "back", "left", "right")
        if f"body_{vname}" in refs
    ]

    def _load_body_view(item: Tuple[str, str]) -> Tuple[str, Optional[Dict]]:
        vname, p = item
        im = Image.open(p).convert("RGBA")
        W0, H0 = im.size
        if W0 % 4 == 0 and H0 % 4 == 0 and max(W0, H0) > 1024:
            im_s = im.reduce(4)
        else:
            sc = min(1.0, 1024.0 / max(W0, H0))
            im_s = (
                im.resize((max(1, int(W0 * sc)), max(1, int(H0 * sc))), Image.Resampling.BILINEAR)
                if sc < 1.0
                else im
            )
        arr = np.asarray(im_s)
        return vname, extract_body_view_profile_from_array(arr, p, vname, im_s)

    if body_tasks:
        with ThreadPoolExecutor(max_workers=min(4, len(body_tasks))) as ex:
            for vname, vp in ex.map(_load_body_view, body_tasks):
                if vp is not None:
                    body_views[vname] = vp
    opt, _, _ = optimize_body_genotype(ba, preset_info, is_male, body_views)
    print(f"[fit_hero_profile_auto] body genotype optimized: "
          f"height={opt['fit_params']['height_m']:.3f}m, "
          f"BF={opt['fit_meta']['bf']*100:.1f}%, SMMI={opt['fit_meta']['smmi']:.2f}, "
          f"frame={opt['fit_meta']['frame_scale']:.3f}, "
          f"RMS={', '.join(f'{k}:{opt['base_rms'][k]:.1f}->{opt['fit_rms'][k]:.1f}mm' for k in opt['fit_rms'])}",
          flush=True)

    # 6. Emit outputs
    out_head_png = os.path.join(args.out_dir, f"{snake}_head_profile_lock.png")
    out_body_png = os.path.join(args.out_dir, f"{snake}_body_4view_lock.png")
    out_sculpt_cpp = os.path.join(args.out_dir, f"{snake}_face_sculpt.cpp.snippet")
    out_body_txt = os.path.join(args.out_dir, f"{snake}_body_genotype.txt")
    out_json = args.out_json or os.path.join(args.out_dir, f"{snake}_fit_observation.json")

    render_head_lock_sheet(out_head_png, args.preset, st, stats, front_img_path, front_ref,
                           side_img_path, side_ref, px_per_m_front, px_per_m_side)
    render_body_4view_lock(out_body_png, args.preset, ba, opt, body_views)
    emit_face_sculpt_snippet(out_sculpt_cpp, args.preset, st, stats)
    emit_body_genotype_txt(out_body_txt, args.preset, preset_info, opt)
    emit_photo_estimator_json(out_json, args.preset, is_male, st, stats, front_ref, opt, body_views)

    dt = time.time() - t_start
    print(f"[fit_hero_profile_auto] DONE in {dt:.2f}s -> {args.out_dir}", flush=True)
    for p in (out_head_png, out_body_png, out_sculpt_cpp, out_body_txt, out_json):
        print(f"  wrote {p} ({os.path.getsize(p)} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
