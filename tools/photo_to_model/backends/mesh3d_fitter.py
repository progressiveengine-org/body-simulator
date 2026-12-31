# SPDX-License-Identifier: AGPL-3.0-only
"""3D-Model / Monocular-Mesh Reconstruction Fitter Backend for Photo-to-Model.

Loads `.obj`, `.ply` (ASCII or binary little-endian), or `.glb` 3D head/body meshes from
external generators (Hunyuan3D, Tripo, Trellis, DECA, SMPL-X, or photogrammetry), aligns
them canonically to Body Simulator's `BFAC0001` cranial frame and `BENV0002` standing body
frame via exact Umeyama similarity alignment, extracts 3D axial-slice anthropometry, and
solves a compact C2 Wendland RBF surface residual field compatible with
`CleanSlateRbfAnchor4D` and `adapt_internal_anatomy_to_skin_shell()` (0.000 mm skin drift).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import numpy as np

from ..schema import (
    BackendObservation,
    PIPELINE_VERSION,
    RbfControlPointDelta,
    ScalarEstimate,
    SurfaceResidualField,
    clamp,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pluggable External 3D Generator Hooks (Hunyuan3D / Tripo / Trellis / DECA)
# ---------------------------------------------------------------------------
@dataclass
class MeshGenerationResult:
    mesh_path: Path
    generator_tag: str
    region: str  # "head" or "body"
    metadata: Dict[str, Any]


class External3DGeneratorHook(ABC):
    """Pluggable interface connecting image-to-3D mesh generators into the fitter."""

    generator_name: str = "abstract_3d"

    @abstractmethod
    def generate_mesh(self, image_path: Path, region: str, out_mesh_path: Path) -> MeshGenerationResult:
        """Produces a 3D mesh file at `out_mesh_path` from an input photograph."""


class PrecomputedMeshHook(External3DGeneratorHook):
    """Pass-through hook for pre-generated `.obj`/`.ply`/`.glb` meshes."""

    def __init__(self, mesh_path: Path, generator_name: str = "precomputed_mesh") -> None:
        self.mesh_path = Path(mesh_path)
        self.generator_name = generator_name

    def generate_mesh(self, image_path: Path, region: str, out_mesh_path: Path) -> MeshGenerationResult:
        if not self.mesh_path.is_file():
            raise FileNotFoundError(f"Precomputed 3D mesh not found: {self.mesh_path}")
        return MeshGenerationResult(
            mesh_path=self.mesh_path,
            generator_tag=self.generator_name,
            region=region,
            metadata={"source_image": str(image_path)},
        )


class Subprocess3DGeneratorHook(External3DGeneratorHook):
    """CLI wrapper hook for local Hunyuan3D / Trellis / DECA / SMPL-X runners."""

    def __init__(
        self,
        command_template: List[str],
        generator_name: str = "subprocess_3d",
        timeout_s: float = 300.0,
    ) -> None:
        self.command_template = list(command_template)
        self.generator_name = generator_name
        self.timeout_s = float(timeout_s)

    def generate_mesh(self, image_path: Path, region: str, out_mesh_path: Path) -> MeshGenerationResult:
        out_mesh_path = Path(out_mesh_path)
        out_mesh_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            tok.format(image=str(image_path), out=str(out_mesh_path), region=region)
            for tok in self.command_template
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=self.timeout_s)
        if not out_mesh_path.is_file():
            raise RuntimeError(f"{self.generator_name} succeeded but did not create {out_mesh_path}")
        return MeshGenerationResult(
            mesh_path=out_mesh_path,
            generator_tag=self.generator_name,
            region=region,
            metadata={"stdout_tail": proc.stdout[-400:]},
        )


class Http3DGeneratorHook(External3DGeneratorHook):
    """Pluggable HTTP hook for remote 3D mesh endpoints (e.g. Tripo / Hunyuan3D API)."""

    def __init__(
        self,
        endpoint_url: str,
        api_key_env: str = "MESH3D_API_KEY",
        generator_name: str = "http_3d",
        timeout_s: float = 120.0,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.api_key_env = api_key_env
        self.generator_name = generator_name
        self.timeout_s = float(timeout_s)

    def generate_mesh(self, image_path: Path, region: str, out_mesh_path: Path) -> MeshGenerationResult:
        token = os.environ.get(self.api_key_env, "").strip()
        if not token:
            raise RuntimeError(f"Http3DGeneratorHook requires environment variable {self.api_key_env}")
        payload = json.dumps({"region": region, "filename": Path(image_path).name}).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint_url,
            data=payload,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out_mesh_path = Path(out_mesh_path)
            out_mesh_path.parent.mkdir(parents=True, exist_ok=True)
            out_mesh_path.write_bytes(resp.read())
        return MeshGenerationResult(
            mesh_path=out_mesh_path,
            generator_tag=self.generator_name,
            region=region,
            metadata={"endpoint": self.endpoint_url},
        )


# ---------------------------------------------------------------------------
# Fast Streaming / NumPy Mesh Loaders (.obj, .ply, .glb)
# ---------------------------------------------------------------------------
def load_obj_vertices(path: Path, load_faces: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Fast streaming Wavefront `.obj` loader."""
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif load_faces and line.startswith("f "):
                parts = line.split()[1:]
                idxs = []
                for p in parts:
                    vs = p.split("/")[0]
                    if vs:
                        vi = int(vs)
                        idxs.append(vi - 1 if vi > 0 else len(verts) + vi)
                for k in range(1, len(idxs) - 1):
                    faces.append((idxs[0], idxs[k], idxs[k + 1]))
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int32) if faces else np.zeros((0, 3), dtype=np.int32)
    if v_arr.ndim != 2 or v_arr.shape[0] < 10:
        raise ValueError(f"OBJ mesh {path} has too few vertices ({len(verts)})")
    return v_arr, f_arr


def load_ply_vertices(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Dependency-free ASCII and binary little-endian `.ply` vertex loader."""
    fmt = "ascii"
    n_verts = 0
    props: List[Tuple[str, str]] = []
    in_vertex = False
    with path.open("rb") as fh:
        while True:
            raw_line = fh.readline()
            if not raw_line:
                raise ValueError(f"Malformed PLY header in {path}")
            line = raw_line.decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                sp = line.split()
                in_vertex = sp[1] == "vertex"
                if in_vertex:
                    n_verts = int(sp[2])
            elif line.startswith("property ") and in_vertex:
                sp = line.split()
                if len(sp) >= 3 and sp[1] != "list":
                    props.append((sp[1], sp[2]))
            elif line == "end_header":
                break

        if n_verts < 10:
            raise ValueError(f"PLY mesh {path} has too few vertices ({n_verts})")

        names = [p[1] for p in props]
        ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
        if fmt == "ascii":
            verts = np.empty((n_verts, 3), dtype=np.float64)
            for i in range(n_verts):
                sp = fh.readline().decode("ascii", errors="ignore").split()
                verts[i] = (float(sp[ix]), float(sp[iy]), float(sp[iz]))
            return verts, np.zeros((0, 3), dtype=np.int32)

        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format: {fmt}")

        type_map = {
            "char": "b", "int8": "b", "uchar": "B", "uint8": "B",
            "short": "h", "int16": "h", "ushort": "H", "uint16": "H",
            "int": "i", "int32": "i", "uint": "I", "uint32": "I",
            "float": "f", "float32": "f", "double": "d", "float64": "d",
        }
        rec_fmt = "<" + "".join(type_map[t] for t, _ in props)
        rec_sz = struct.calcsize(rec_fmt)
        blob = fh.read(n_verts * rec_sz)
        verts = np.empty((n_verts, 3), dtype=np.float64)
        for i in range(n_verts):
            vals = struct.unpack_from(rec_fmt, blob, i * rec_sz)
            verts[i] = (float(vals[ix]), float(vals[iy]), float(vals[iz]))
        return verts, np.zeros((0, 3), dtype=np.int32)


def load_glb_vertices(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Dependency-free binary glTF 2.0 (`.glb`) vertex loader."""
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"Not a valid GLB file: {path}")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("Missing JSON chunk in GLB")
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", data, bin_off)
    if bin_type != 0x004E4942:
        raise ValueError("Missing BIN chunk in GLB")
    blob = data[bin_off + 8 : bin_off + 8 + bin_len]

    comp_map = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
    type_cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def _read_acc(acc_idx: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride", 0)
        fmt_c = comp_map[acc["componentType"]]
        nc = type_cnt[acc["type"]]
        sz = struct.calcsize("<" + fmt_c * nc)
        step = stride if stride > 0 else sz
        cnt = acc["count"]
        arr = np.empty((cnt, nc), dtype=np.float64)
        for i in range(cnt):
            arr[i] = struct.unpack_from("<" + fmt_c * nc, blob, offset + i * step)
        return arr

    all_v = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is not None:
                all_v.append(_read_acc(pos_idx))
    if not all_v:
        raise ValueError(f"No POSITION primitives found in GLB {path}")
    return np.vstack(all_v), np.zeros((0, 3), dtype=np.int32)


def load_mesh_file(path: Path, load_faces: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Dispatches `.obj`, `.ply`, or `.glb` mesh loading."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".obj":
        return load_obj_vertices(p, load_faces=load_faces)
    if ext == ".ply":
        return load_ply_vertices(p)
    if ext == ".glb":
        return load_glb_vertices(p)
    raise ValueError(f"Unsupported mesh extension '{ext}' (supported: .obj, .ply, .glb)")


# ---------------------------------------------------------------------------
# Umeyama Similarity Alignment & Wendland-C2 RBF Residual Solver
# ---------------------------------------------------------------------------
def umeyama_similarity_alignment(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    with_scale: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Closed-form Umeyama (1991) similarity transform minimizing ||s*R*x + t - y||^2.

    Returns `(scale, R_3x3, t_3, rmse)` with guaranteed proper rotation `det(R) == +1`.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or src.shape[0] < 3:
        raise ValueError("Umeyama alignment requires matching Nx3 point sets with N >= 3")

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float(np.mean(np.sum(xs * xs, axis=1)))
    if var_s < 1e-12:
        return 1.0, np.eye(3, dtype=np.float64), mu_d - mu_s, float(np.sqrt(np.mean(np.sum(xd * xd, axis=1))))

    cov = (xd.T @ xs) / float(src.shape[0])
    u, d, vt = np.linalg.svd(cov)
    s_diag = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        s_diag[2] = -1.0
    rot = u @ np.diag(s_diag) @ vt
    scale = float(np.sum(d * s_diag) / var_s) if with_scale else 1.0
    trans = mu_d - scale * (rot @ mu_s)
    aligned = scale * (src @ rot.T) + trans
    rmse = float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1))))
    return scale, rot, trans, rmse


def _wendland_c2_matrix(q_a: np.ndarray, q_b: np.ndarray, radius_m: float) -> np.ndarray:
    """Computes dense Wendland C2 kernel matrix phi(||q_a - q_b|| / R)."""
    diff = q_a[:, None, :] - q_b[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    u = dist / max(1e-5, float(radius_m))
    k = np.zeros_like(u)
    m = u < 1.0
    um = 1.0 - u[m]
    k[m] = (um * um) ** 2 * (4.0 * u[m] + 1.0)
    return k


def solve_wendland_c2_rbf(
    sample_pts_4d: np.ndarray,
    target_deltas_3d: np.ndarray,
    *,
    num_anchors: int = 48,
    support_radius_m: float = 0.065,
    ridge_lambda: float = 0.04,
    bilateral_symmetric: bool = True,
    max_displacement_mm: float = 25.0,
    region: str = "head_face",
) -> Tuple[SurfaceResidualField, Dict[str, float]]:
    """Solves a compact Tikhonov-regularized bilateral Wendland-C2 RBF residual field.

    Selects well-spaced control points via deterministic farthest-point sampling in 4D
    `(x, y, z, air_gap_a)` and solves `(K^T K + lambda I) W = K^T Delta` so the exported
    anchor table stays compact, C2 smooth, and directly evaluable by C++
    `bs::SurfaceResidualField::evaluate_c2_delta()`.
    """
    pts = np.asarray(sample_pts_4d, dtype=np.float64)
    deltas = np.asarray(target_deltas_3d, dtype=np.float64)
    if len(pts) < 4:
        return SurfaceResidualField(enabled=False), {"rms_before_mm": 0.0, "rms_after_mm": 0.0}

    # Fold left/right sides into positive X when bilateral symmetry is enforced
    if bilateral_symmetric:
        pts_fold = pts.copy()
        del_fold = deltas.copy()
        neg = pts_fold[:, 0] < 0.0
        pts_fold[neg, 0] = -pts_fold[neg, 0]
        del_fold[neg, 0] = -del_fold[neg, 0]
    else:
        pts_fold = pts
        del_fold = deltas

    # Deterministic farthest-point sampling of control centers
    n_s = len(pts_fold)
    n_anc = min(max(4, int(num_anchors)), n_s)
    chosen = [0]
    min_d2 = np.sum((pts_fold - pts_fold[0]) ** 2, axis=1)
    for _ in range(1, n_anc):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((pts_fold - pts_fold[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    centers = pts_fold[chosen]

    # Build basis matrix Phi (N_samples x N_anchors), matching C++ bilateral mirror term!
    phi_pos = _wendland_c2_matrix(pts_fold, centers, support_radius_m)
    if bilateral_symmetric:
        c_mir = centers.copy()
        c_mir[:, 0] = -c_mir[:, 0]
        mir_active = centers[:, 0] > 1e-4
        phi_mir = _wendland_c2_matrix(pts_fold, c_mir, support_radius_m) * mir_active[None, :]
        phi_x = phi_pos - phi_mir
        phi_yz = phi_pos + phi_mir
    else:
        phi_x = phi_pos
        phi_yz = phi_pos

    reg = max(1e-5, float(ridge_lambda)) * np.eye(n_anc, dtype=np.float64)
    wx = np.linalg.solve(phi_x.T @ phi_x + reg, phi_x.T @ del_fold[:, 0])
    wy = np.linalg.solve(phi_yz.T @ phi_yz + reg, phi_yz.T @ del_fold[:, 1])
    wz = np.linalg.solve(phi_yz.T @ phi_yz + reg, phi_yz.T @ del_fold[:, 2])

    anchors: List[RbfControlPointDelta] = []
    for i in range(n_anc):
        anchors.append(
            RbfControlPointDelta(
                cx=round(float(centers[i, 0]), 5),
                cy=round(float(centers[i, 1]), 5),
                cz=round(float(centers[i, 2]), 5),
                ca=round(float(centers[i, 3]), 5),
                wx=round(float(wx[i]), 6),
                wy=round(float(wy[i]), 6),
                wz=round(float(wz[i]), 6),
                support_radius_m=round(float(support_radius_m), 5),
                region=region,
            )
        )

    field = SurfaceResidualField(
        enabled=True,
        bilateral_symmetric=bilateral_symmetric,
        default_support_radius_m=round(float(support_radius_m), 5),
        max_displacement_mm=float(max_displacement_mm),
        anchors=anchors,
    )
    pred = field.evaluate_wendland_c2(pts[:, :3], air_gap_a=pts[:, 3], depth_attenuation=1.0)
    rms_before_mm = float(np.sqrt(np.mean(np.sum(deltas ** 2, axis=1))) * 1000.0)
    rms_after_mm = float(np.sqrt(np.mean(np.sum((deltas - pred) ** 2, axis=1))) * 1000.0)
    max_disp_mm = float(np.max(np.linalg.norm(pred, axis=1)) * 1000.0)
    field.rms_fit_error_mm = round(rms_after_mm, 3)

    return field, {
        "rms_before_mm": round(rms_before_mm, 3),
        "rms_after_mm": round(rms_after_mm, 3),
        "max_disp_mm": round(max_disp_mm, 3),
        "anchor_count": n_anc,
    }


# ---------------------------------------------------------------------------
# Head 3D Canonical Alignment, Anthropometry & Residual Fit (`BFAC0001` frame)
# ---------------------------------------------------------------------------
def _canonical_head_surface_radius_m(dy_m: np.ndarray, abs_theta_rad: np.ndarray) -> np.ndarray:
    """Smooth parametric adult `BFAC0001` cranial/facial baseline envelope radius (meters).

    `dy_m = -y` (+down from eye line); `abs_theta_rad = atan2(|x|, z)` in `[0..pi]`.
    """
    cos_t = np.cos(abs_theta_rad)
    sin_t = np.sin(abs_theta_rad)
    # Baseline cranial ellipsoid: a_x = 0.072 m (bizyg ~144 mm), a_z_front = 0.102 m, a_z_back = 0.100 m
    a_x = 0.072 * np.clip(1.0 - 0.18 * np.maximum(0.0, (dy_m - 0.030) / 0.085) ** 1.3, 0.52, 1.05)
    a_x *= np.clip(1.0 - 0.35 * np.maximum(0.0, (-dy_m - 0.045) / 0.065) ** 1.8, 0.30, 1.0)
    a_z = np.where(cos_t >= 0.0, 0.098, 0.096)
    a_z *= np.clip(1.0 - 0.32 * np.maximum(0.0, (-dy_m - 0.045) / 0.065) ** 1.8, 0.30, 1.0)
    a_z *= np.clip(1.0 - 0.14 * np.maximum(0.0, (dy_m - 0.085) / 0.040), 0.72, 1.0)
    base_r = (a_x * a_z) / np.sqrt(np.maximum(1e-8, (a_z * sin_t) ** 2 + (a_x * cos_t) ** 2))
    # Add canonical nose ridge & chin projection
    nose_bump = 0.020 * np.exp(-((dy_m - 0.036) / 0.017) ** 2) * np.exp(-((abs_theta_rad) / 0.16) ** 2)
    chin_bump = 0.008 * np.exp(-((dy_m - 0.098) / 0.016) ** 2) * np.exp(-((abs_theta_rad) / 0.24) ** 2)
    return base_r + nose_bump + chin_bump


def fit_head_mesh_3d(
    mesh_path: Path,
    *,
    target_head_height_m: float = 0.222,
    solve_rbf: bool = True,
) -> Tuple[Dict[str, ScalarEstimate], Optional[SurfaceResidualField], Dict[str, Any]]:
    """Aligns a 3D head mesh to canonical `BFAC0001` space, extracts anthropometry & C2 RBF."""
    verts, _ = load_mesh_file(mesh_path, load_faces=False)
    v = verts.copy()

    # Subsample deterministically if huge (e.g. 308K-vertex Hunyuan3D head) for fast alignment
    if len(v) > 60000:
        stride = max(1, len(v) // 60000)
        v_work = v[::stride].copy()
    else:
        v_work = v.copy()

    bmin, bmax = np.percentile(v_work, 0.5, axis=0), np.percentile(v_work, 99.5, axis=0)
    v_work -= 0.5 * (bmin + bmax)
    span = bmax - bmin

    # Auto-detect nose forward (+Z vs -Z) via narrow anterior midline prominence
    y_lo, y_hi = float(np.percentile(v_work[:, 1], 2)), float(np.percentile(v_work[:, 1], 98))
    h_raw = max(1e-6, y_hi - y_lo)
    mid_band = (v_work[:, 1] > y_lo + 0.28 * h_raw) & (v_work[:, 1] < y_lo + 0.68 * h_raw)
    mb = v_work[mid_band] if int(np.sum(mid_band)) > 80 else v_work
    narrow_x = np.abs(mb[:, 0]) < 0.08 * h_raw
    cheek_x = (np.abs(mb[:, 0]) > 0.14 * h_raw) & (np.abs(mb[:, 0]) < 0.28 * h_raw)
    flipped_z = False
    if int(np.sum(narrow_x)) > 10 and int(np.sum(cheek_x)) > 10:
        prom_pos = float(np.percentile(mb[narrow_x, 2], 98) - np.percentile(mb[cheek_x, 2], 94))
        prom_neg = float((-np.percentile(mb[narrow_x, 2], 2)) - (-np.percentile(mb[cheek_x, 2], 6)))
        if prom_neg > prom_pos * 1.15:
            v_work[:, 0] = -v_work[:, 0]
            v_work[:, 2] = -v_work[:, 2]
            flipped_z = True

    # Center X cleanly using anterior face hemisphere (immune to asymmetric hairstyles/ponytails)
    ant_z_thr = float(np.percentile(v_work[:, 2], 55))
    ant_band = (v_work[:, 2] > ant_z_thr) & (v_work[:, 1] > y_lo + 0.25 * h_raw) & (v_work[:, 1] < y_lo + 0.78 * h_raw)
    if int(np.sum(ant_band)) > 50:
        x_mid = 0.5 * float(np.percentile(v_work[ant_band, 0], 5) + np.percentile(v_work[ant_band, 0], 95))
        v_work[:, 0] -= x_mid

    # Locate sagittal anterior landmarks on the face hemisphere
    mid_ant = (np.abs(v_work[:, 0]) < 0.06 * h_raw) & (v_work[:, 2] > ant_z_thr)
    ma = v_work[mid_ant]
    if len(ma) < 30:
        ma = v_work[np.abs(v_work[:, 0]) < 0.12 * h_raw]

    # Nose tip: maximum +Z protrusion in central vertical band (avoids chest/bust below)
    nose_band = ma[(ma[:, 1] > y_lo + 0.22 * h_raw) & (ma[:, 1] < y_lo + 0.72 * h_raw)]
    if len(nose_band) < 10:
        nose_band = ma
    ni = int(np.argmax(nose_band[:, 2]))
    nose_y, nose_z = float(nose_band[ni, 1]), float(nose_band[ni, 2])

    # Forehead / cranial top directly above anterior face (rejects tall posterior ponytails!)
    ant_cranium = v_work[(v_work[:, 2] > nose_z - 0.55 * h_raw) & (np.abs(v_work[:, 0]) < 0.22 * h_raw)]
    if len(ant_cranium) > 40:
        y_top = float(np.percentile(ant_cranium[:, 1], 99.4))
        top_band = ant_cranium[ant_cranium[:, 1] >= y_top - 0.04 * h_raw]
        top_z = float(np.median(top_band[:, 2])) if len(top_band) >= 3 else (nose_z - 0.30 * h_raw)
    else:
        y_top = y_hi
        top_z = nose_z - 0.30 * h_raw

    # Nasion dip: local minimum Z along anterior midline between nose_y and nose_y + 0.24*(y_top - nose_y)
    crown_to_nose = max(1e-4, y_top - nose_y)
    nas_band = ma[(ma[:, 1] > nose_y + 0.09 * crown_to_nose) & (ma[:, 1] < nose_y + 0.34 * crown_to_nose)]
    if len(nas_band) >= 8:
        ys_probe = np.linspace(float(nas_band[:, 1].min()), float(nas_band[:, 1].max()), 16)
        best_nas_y, best_nas_z = nose_y + 0.22 * crown_to_nose, nose_z
        for yp in ys_probe:
            sl = nas_band[np.abs(nas_band[:, 1] - yp) < 0.025 * crown_to_nose]
            if len(sl) >= 2:
                zp = float(np.percentile(sl[:, 2], 92))
                if zp < best_nas_z:
                    best_nas_z = zp
                    best_nas_y = float(yp)
        nasion_y, nasion_z = best_nas_y, best_nas_z
    else:
        nasion_y = nose_y + 0.24 * crown_to_nose
        nasion_z = nose_z - 0.10 * crown_to_nose

    # Chin / menton estimate below nose tip along anterior midline
    chin_search = ma[(ma[:, 1] < nose_y - 0.18 * crown_to_nose) & (ma[:, 1] > nose_y - 0.65 * crown_to_nose)]
    if len(chin_search) >= 10:
        # Chin protrusion peak just below mouth
        ci = int(np.argmax(chin_search[:, 2]))
        chin_y, chin_z = float(chin_search[ci, 1]), float(chin_search[ci, 2])
    else:
        chin_y = nose_y - 0.44 * crown_to_nose
        chin_z = nose_z - 0.14 * crown_to_nose

    # Cheek / zygion bilateral anchors at mid-nose height
    zyg_band = v_work[
        (np.abs(v_work[:, 1] - (0.5 * (nasion_y + nose_y))) < 0.08 * crown_to_nose)
        & (v_work[:, 2] > nose_z - 0.48 * crown_to_nose)
    ]
    if len(zyg_band) >= 20:
        zyg_xl = float(np.percentile(zyg_band[:, 0], 96))
        zyg_xr = float(np.percentile(zyg_band[:, 0], 4))
        zyg_z = float(np.percentile(zyg_band[:, 2], 65))
    else:
        zyg_xl, zyg_xr, zyg_z = 0.48 * crown_to_nose, -0.48 * crown_to_nose, nose_z - 0.22 * crown_to_nose

    # 6-landmark Umeyama similarity alignment to canonical `BFAC0001` cranial frame (meters)
    # Canonical eye_y = 0.0, head_cz = 0.0:
    #   forehead_top: (0, +0.106, +0.020), nasion: (0, +0.004, +0.095), nose_tip: (0, -0.036, +0.118),
    #   left_zygion: (+0.068, -0.016, +0.045), right_zygion: (-0.068, -0.016, +0.045), chin: (0, -0.098, +0.086)
    h_sc = target_head_height_m / 0.222
    src_lm = np.array(
        [
            [0.0, y_top, top_z],
            [0.0, nasion_y, nasion_z],
            [0.0, nose_y, nose_z],
            [zyg_xl, 0.5 * (nasion_y + nose_y), zyg_z],
            [zyg_xr, 0.5 * (nasion_y + nose_y), zyg_z],
            [0.0, chin_y, chin_z],
        ],
        dtype=np.float64,
    )
    dst_lm = (
        np.array(
            [
                [0.0, +0.106, +0.020],
                [0.0, +0.004, +0.095],
                [0.0, -0.036, +0.118],
                [+0.068, -0.016, +0.045],
                [-0.068, -0.016, +0.045],
                [0.0, -0.098, +0.086],
            ],
            dtype=np.float64,
        )
        * h_sc
    )
    um_scale, um_rot, um_t, um_rmse_m = umeyama_similarity_alignment(src_lm, dst_lm, with_scale=True)
    v_can = um_scale * (v_work @ um_rot.T) + um_t

    # Extract 3D axial-slice head anthropometry (anterior hemisphere z > -0.035 avoids ponytail hair!)
    def _slice_width_mm(dy_center_mm: float, half_band_mm: float, z_min_m: float = -0.015) -> float:
        y_c = -dy_center_mm * 0.001
        hb = half_band_mm * 0.001
        m = (np.abs(v_can[:, 1] - y_c) <= hb) & (v_can[:, 2] >= z_min_m)
        if int(np.sum(m)) < 12:
            return 0.0
        return float((np.percentile(v_can[m, 0], 96) - np.percentile(v_can[m, 0], 4)) * 1000.0)

    def _midline_z_mm(dy_center_mm: float, half_band_mm: float = 4.0) -> float:
        y_c = -dy_center_mm * 0.001
        hb = half_band_mm * 0.001
        m = (np.abs(v_can[:, 0]) < 0.006) & (np.abs(v_can[:, 1] - y_c) <= hb) & (v_can[:, 2] > 0.035)
        if int(np.sum(m)) < 3:
            return 0.0
        return float(np.percentile(v_can[m, 2], 95) * 1000.0)

    bizyg_mm = _slice_width_mm(24.0, 10.0, z_min_m=-0.010)
    forehead_mm = _slice_width_mm(-45.0, 10.0, z_min_m=0.032)
    jaw_mm = _slice_width_mm(78.0, 10.0, z_min_m=-0.005)
    # Cranial AP depth near eye/glabella level (clamped to reject long ponytail)
    eye_ap_m = (np.abs(v_can[:, 1]) < 0.015) & (np.abs(v_can[:, 0]) < 0.025)
    if int(np.sum(eye_ap_m)) >= 10:
        front_z = float(np.percentile(v_can[eye_ap_m, 2], 98))
        # Restrict posterior occiput check to plausible skull range [-0.14, 0.0]
        occ_m = eye_ap_m & (v_can[:, 2] > -0.145) & (v_can[:, 2] < 0.0)
        back_z = float(np.percentile(v_can[occ_m, 2], 5)) if int(np.sum(occ_m)) >= 5 else -0.095
        cranial_ap_mm = (front_z - back_z) * 1000.0
    else:
        cranial_ap_mm = 190.0

    nasion_z_mm = _midline_z_mm(0.0, 5.0) or 95.0
    nose_tip_z_mm = _midline_z_mm(36.0, 6.0) or 116.0
    chin_z_mm = _midline_z_mm(98.0, 8.0) or 86.0
    nose_proj_mm = max(8.0, nose_tip_z_mm - nasion_z_mm)
    chin_rel_mm = chin_z_mm - nasion_z_mm

    # Map real 3D millimeter anthropometry into Body Simulator `FacialIdentitySpec` [-1..+1]
    bizyg_mm = bizyg_mm if bizyg_mm > 90.0 else 138.0
    jaw_mm = jaw_mm if jaw_mm > 65.0 else 106.0
    jaw_taper = jaw_mm / max(1.0, bizyg_mm)

    face_width_ax = clamp((bizyg_mm - 138.0) / 18.0, -1.0, 1.0)
    jaw_width_ax = clamp((jaw_taper - 0.77) / 0.14, -1.0, 1.0)
    cheekbone_ax = clamp((bizyg_mm - (forehead_mm or bizyg_mm * 0.92)) / 24.0, -1.0, 1.0)
    nose_bridge_ax = clamp((nose_proj_mm - 21.0) / 9.0, -1.0, 1.0)
    chin_proj_ax = clamp((chin_rel_mm - (-9.0)) / 14.0, -1.0, 1.0)

    # Fit quality confidence scales inversely with landmark RMSE
    fit_conf = clamp(0.92 - um_rmse_m * 12.0, 0.50, 0.94)
    scalars = {
        "facial.face_width": ScalarEstimate(face_width_ax, fit_conf, "mesh3d", sigma=0.16),
        "facial.jaw_width": ScalarEstimate(jaw_width_ax, fit_conf, "mesh3d", sigma=0.16),
        "facial.cheekbone_width": ScalarEstimate(cheekbone_ax, fit_conf * 0.92, "mesh3d", sigma=0.18),
        "facial.nose_bridge_height": ScalarEstimate(nose_bridge_ax, fit_conf * 0.90, "mesh3d", sigma=0.18),
        "facial.chin_projection": ScalarEstimate(chin_proj_ax, fit_conf * 0.90, "mesh3d", sigma=0.18),
    }

    # Solve compact C2 Wendland RBF surface residual on anterior facial hemisphere
    head_rbf: Optional[SurfaceResidualField] = None
    rbf_stats: Dict[str, Any] = {}
    if solve_rbf:
        # Sample clean polar facial grid (dy in [-75..+110 mm], |theta| in [0..105 deg])
        dy_v = -v_can[:, 1]
        r_v = np.hypot(v_can[:, 0], v_can[:, 2])
        th_v = np.arctan2(np.abs(v_can[:, 0]), v_can[:, 2])
        dy_bins = np.linspace(-0.075, 0.110, 16)
        th_bins = np.linspace(0.0, math.radians(102.0), 12)
        s_pts = []
        s_del = []
        for iy in range(len(dy_bins) - 1):
            my = (dy_v >= dy_bins[iy]) & (dy_v < dy_bins[iy + 1])
            if not np.any(my):
                continue
            r_y, t_y = r_v[my], th_v[my]
            dy_c = 0.5 * (dy_bins[iy] + dy_bins[iy + 1])
            for it in range(len(th_bins) - 1):
                mt = (t_y >= th_bins[it]) & (t_y < th_bins[it + 1])
                if int(np.sum(mt)) < 3:
                    continue
                r_tgt = float(np.percentile(r_y[mt], 90))
                th_c = 0.5 * (th_bins[it] + th_bins[it + 1])
                r_base = float(_canonical_head_surface_radius_m(np.array([dy_c]), np.array([th_c]))[0])
                dr = clamp(r_tgt - r_base, -0.022, 0.022)
                bx = r_base * math.sin(th_c)
                by = -dy_c
                bz = r_base * math.cos(th_c)
                s_pts.append([bx, by, bz, 0.0])
                s_del.append([dr * math.sin(th_c), 0.0, dr * math.cos(th_c)])

        if len(s_pts) >= 16:
            head_rbf, rbf_stats = solve_wendland_c2_rbf(
                np.asarray(s_pts, dtype=np.float64),
                np.asarray(s_del, dtype=np.float64),
                num_anchors=min(56, max(12, len(s_pts) // 2)),
                support_radius_m=0.045,
                ridge_lambda=0.06,
                bilateral_symmetric=True,
                max_displacement_mm=22.0,
                region="head_face",
            )

    diag = {
        "vertex_count": int(len(verts)),
        "flipped_z": flipped_z,
        "umeyama_scale": round(um_scale, 5),
        "umeyama_rmse_mm": round(um_rmse_m * 1000.0, 2),
        "cranial_ap_mm": round(cranial_ap_mm, 1),
        "bizygomatic_mm": round(bizyg_mm, 1),
        "forehead_width_mm": round(forehead_mm, 1),
        "jaw_width_mm": round(jaw_mm, 1),
        "jaw_taper_ratio": round(jaw_taper, 3),
        "nose_projection_mm": round(nose_proj_mm, 1),
        "chin_rel_nasion_z_mm": round(chin_rel_mm, 1),
        "rbf": rbf_stats,
    }
    return scalars, head_rbf, diag


# ---------------------------------------------------------------------------
# Full-Body 3D Canonical Alignment, Axial Slices & 4D C2 RBF (`BENV0002` frame)
# ---------------------------------------------------------------------------
def _convex_hull_perimeter_2d(pts: np.ndarray) -> float:
    """Andrew's monotone chain 2D convex hull perimeter (exact physical tape-measure model)."""
    if len(pts) < 3:
        return 0.0
    # Deduplicate & sort lexicographically by (x, y)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[np.ndarray] = []
    for p in sorted_pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: List[np.ndarray] = []
    for p in reversed(sorted_pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    if len(hull) < 3:
        return 0.0
    nxt = np.roll(hull, -1, axis=0)
    return float(np.sum(np.hypot(nxt[:, 0] - hull[:, 0], nxt[:, 1] - hull[:, 1])))


def _compute_slice_circumference_m(xz_pts: np.ndarray, n_bins: int = 36) -> float:
    """Computes tailor's-tape convex perimeter of an axial cross-section `(x, z)` in meters."""
    if len(xz_pts) < 12:
        return 0.0
    # Trim extreme 1.5% radial outliers so stray mesh artifacts cannot snag the hull
    ctr = np.median(xz_pts, axis=0)
    dx = xz_pts[:, 0] - ctr[0]
    dz = xz_pts[:, 1] - ctr[1]
    ang = np.arctan2(dz, dx)
    rad = np.hypot(dx, dz)
    edges = np.linspace(-math.pi, math.pi, n_bins + 1)
    ring_pts = []
    for k in range(n_bins):
        m = (ang >= edges[k]) & (ang < edges[k + 1])
        if int(np.sum(m)) >= 1:
            r_k = float(np.percentile(rad[m], 90))
            th = 0.5 * (edges[k] + edges[k + 1])
            ring_pts.append((ctr[0] + r_k * math.cos(th), ctr[1] + r_k * math.sin(th)))
    if len(ring_pts) < 8:
        a = 0.5 * float(np.percentile(xz_pts[:, 0], 98) - np.percentile(xz_pts[:, 0], 2))
        b = 0.5 * float(np.percentile(xz_pts[:, 1], 98) - np.percentile(xz_pts[:, 1], 2))
        return math.pi * (3.0 * (a + b) - math.sqrt(max(0.0, (3.0 * a + b) * (a + 3.0 * b))))
    return _convex_hull_perimeter_2d(np.asarray(ring_pts, dtype=np.float64))


def _separate_arms_mask(p_m: np.ndarray, st_scale: float) -> np.ndarray:
    """Separates hanging arms from torso via horizontal air-gap detection (matches `clean_slate_3d_body_frame.h`)."""
    yn = p_m[:, 1] / max(0.5, st_scale)
    is_arm = np.zeros(len(p_m), dtype=bool)
    for y_lo in np.arange(0.66, 1.36, 0.025):
        m = (yn >= y_lo) & (yn < y_lo + 0.030)
        for sgn in (-1.0, 1.0):
            ms = m & (p_m[:, 0] * sgn > 0.0)
            if int(np.sum(ms)) < 12:
                continue
            axs = np.sort(np.abs(p_m[ms, 0]) / max(0.5, st_scale))
            cand = np.where((axs[:-1] > 0.095) & (axs[:-1] < 0.220))[0]
            if len(cand) > 0:
                gaps = axs[cand + 1] - axs[cand]
                bi = int(cand[int(np.argmax(gaps))])
                if gaps[int(np.argmax(gaps))] > 0.005:
                    x_cut = 0.5 * (axs[bi] + axs[bi + 1]) * st_scale
                    is_arm[ms & (np.abs(p_m[:, 0]) > x_cut)] = True
                elif y_lo < 1.29:
                    # Fallback lateral torso envelope when upper arm touches axillary fold
                    x_env = (0.162 if y_lo > 1.18 else 0.175) * st_scale
                    is_arm[ms & (np.abs(p_m[:, 0]) > x_env)] = True
    return is_arm


def _canonical_trunk_half_axes_m(yn: float) -> Tuple[float, float, float]:
    """Canonical 1.74 m adult baseline trunk cross-section `(rx_m, z_front_m, z_back_m)`."""
    # Piecewise linear interpolation across canonical rings (pelvis -> waist -> chest -> shoulders)
    ys = np.array([0.82, 0.90, 0.98, 1.08, 1.18, 1.27, 1.36, 1.44])
    rxs = np.array([0.158, 0.172, 0.156, 0.128, 0.140, 0.152, 0.168, 0.190])
    zfs = np.array([0.092, 0.098, 0.096, 0.092, 0.106, 0.126, 0.105, 0.088])
    zbs = np.array([-0.108, -0.124, -0.108, -0.098, -0.108, -0.112, -0.108, -0.092])
    rx = float(np.interp(yn, ys, rxs))
    zf = float(np.interp(yn, ys, zfs))
    zb = float(np.interp(yn, ys, zbs))
    return rx, zf, zb


def fit_body_mesh_3d(
    mesh_path: Path,
    *,
    target_height_m: Optional[float] = None,
    sex_hint: str = "female",
    solve_rbf: bool = True,
) -> Tuple[Dict[str, ScalarEstimate], Optional[SurfaceResidualField], Dict[str, Any]]:
    """Aligns a full-body 3D mesh to `BENV0002` standing frame, extracts anthropometry & 4D C2 RBF."""
    verts, _ = load_mesh_file(mesh_path, load_faces=False)
    v = verts.copy()

    # Auto-detect up axis (full standing human always has largest span along vertical axis)
    spans = np.percentile(v, 99.7, axis=0) - np.percentile(v, 0.3, axis=0)
    up_axis = int(np.argmax(spans))
    if up_axis == 2:
        # Z-up -> Y-up
        v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)
    elif up_axis == 0:
        v = np.stack([-v[:, 1], v[:, 0], v[:, 2]], axis=1)

    y_min = float(np.percentile(v[:, 1], 0.15))
    y_max = float(np.percentile(v[:, 1], 99.85))
    raw_h = max(1e-4, y_max - y_min)

    # Detect whether raw mesh is metric (1.40..2.20 m with soles near 0) or unit-normalized (e.g. [-0.95..+0.95])
    looks_unit_centered = (abs(y_min + y_max) < 0.08 * raw_h) and (1.75 <= raw_h <= 2.10)
    if target_height_m is not None:
        height_m = clamp(float(target_height_m), 1.35, 2.30)
        height_conf = 0.90
    elif (not looks_unit_centered) and (1.42 <= raw_h <= 2.15):
        height_m = raw_h
        height_conf = 0.84
    else:
        height_m = 1.70
        height_conf = 0.25  # Low confidence so VLM or user height dominates

    scale = height_m / raw_h
    p = v * scale
    p[:, 1] = (v[:, 1] - y_min) * scale
    st_scale = height_m / 1.74

    # Center X on torso midline
    torso_mid = (p[:, 1] > 0.50 * height_m) & (p[:, 1] < 0.80 * height_m)
    p[:, 0] -= float(np.median(p[torso_mid, 0])) if np.any(torso_mid) else 0.0

    # Auto-detect anterior (+Z) via foot toe projection (feet always protrude anteriorly > heel)
    foot_m = p[:, 1] < 0.06 * height_m
    flipped_z = False
    if int(np.sum(foot_m)) > 30:
        z_med_torso = float(np.median(p[torso_mid, 2])) if np.any(torso_mid) else 0.0
        f_pos = float(np.percentile(p[foot_m, 2], 98) - z_med_torso)
        f_neg = float(z_med_torso - np.percentile(p[foot_m, 2], 2))
        if f_neg > f_pos * 1.15:
            p[:, 0] = -p[:, 0]
            p[:, 2] = -p[:, 2]
            flipped_z = True

    # Center Z on standing trunk plumb line
    is_arm = _separate_arms_mask(p, st_scale)
    trunk_plumb = (~is_arm) & (p[:, 1] > 0.48 * height_m) & (p[:, 1] < 0.78 * height_m)
    if np.any(trunk_plumb):
        z_ctr = 0.5 * float(np.percentile(p[trunk_plumb, 2], 4) + np.percentile(p[trunk_plumb, 2], 96))
        p[:, 2] -= z_ctr

    # Measure canonical axial slices (yn = y / st_scale in 1.74 m canonical frame)
    yn = p[:, 1] / st_scale

    def _slice_metrics(
        yn_c: float,
        half_band: float,
        exclude_arms: bool = True,
        z_min_m: Optional[float] = None,
    ) -> Dict[str, float]:
        m = (np.abs(yn - yn_c) <= half_band) & ((~is_arm) if exclude_arms else np.ones(len(p), dtype=bool))
        if z_min_m is not None:
            m = m & (p[:, 2] >= z_min_m)
        if int(np.sum(m)) < 16:
            return {"width_cm": 0.0, "depth_cm": 0.0, "circ_cm": 0.0, "z_front_cm": 0.0, "z_back_cm": 0.0}
        pts = p[m]
        w_m = float(np.percentile(pts[:, 0], 98) - np.percentile(pts[:, 0], 2))
        zf = float(np.percentile(pts[:, 2], 98))
        zb = float(np.percentile(pts[:, 2], 2))
        circ = _compute_slice_circumference_m(pts[:, [0, 2]])
        return {
            "width_cm": round(w_m * 100.0, 2),
            "depth_cm": round((zf - zb) * 100.0, 2),
            "circ_cm": round(circ * 100.0, 2),
            "z_front_cm": round(zf * 100.0, 2),
            "z_back_cm": round(zb * 100.0, 2),
        }

    # Scan waist band to locate true natural waist minimum circumference
    best_waist = None
    best_waist_yn = 1.07
    for yn_w in np.linspace(1.01, 1.13, 13):
        sm = _slice_metrics(float(yn_w), 0.015, exclude_arms=True)
        if sm["circ_cm"] > 35.0 and (best_waist is None or sm["circ_cm"] < best_waist["circ_cm"]):
            best_waist = sm
            best_waist_yn = float(yn_w)
    waist = best_waist or _slice_metrics(1.07, 0.02, exclude_arms=True)

    # Scan trochanteric / gluteal hip band (yn 0.88..0.96, strictly above crotch bifurcation)
    best_hip = None
    best_hip_yn = 0.91
    for yn_h in np.linspace(0.88, 0.96, 9):
        sm = _slice_metrics(float(yn_h), 0.015, exclude_arms=True)
        if sm["circ_cm"] > 45.0 and (best_hip is None or sm["circ_cm"] > best_hip["circ_cm"]):
            best_hip = sm
            best_hip_yn = float(yn_h)
    hip = best_hip or _slice_metrics(0.91, 0.02, exclude_arms=True)

    # Shoulders, bust/chest, underbust, neck (posterior hair clipped at z >= -0.075*st_scale)
    shoulder = _slice_metrics(1.41, 0.022, exclude_arms=False)
    chest = _slice_metrics(1.25, 0.022, exclude_arms=True)
    underbust = _slice_metrics(1.18, 0.018, exclude_arms=True)
    neck = _slice_metrics(1.48, 0.016, exclude_arms=True, z_min_m=-0.075 * st_scale)

    # Mid-thigh single-leg circumference (left leg x > 0 at yn ~ 0.66)
    leg_m = (np.abs(yn - 0.66) <= 0.022) & (p[:, 0] > 0.005) & (~is_arm)
    thigh_circ_cm = round(_compute_slice_circumference_m(p[leg_m][:, [0, 2]]) * 100.0, 2) if int(np.sum(leg_m)) >= 12 else 54.0

    # Derive Body Simulator parameters from true 3D anthropometry
    whr = waist["circ_cm"] / max(1.0, hip["circ_cm"])
    sh_width_ratio = (shoulder["width_cm"] * 0.01) / max(1.0, height_m)
    sh_hip_width = shoulder["width_cm"] / max(1.0, hip["width_cm"])

    # US Navy circumference body-fat estimate (Hodgdon & Beckett 1984)
    h_cm = height_m * 100.0
    neck_cm = max(27.0, min(48.0, neck["circ_cm"] if neck["circ_cm"] > 24.0 else (33.5 if sex_hint == "female" else 38.5)))
    if sex_hint == "male":
        arg = max(5.0, waist["circ_cm"] - neck_cm)
        bf_pct = 495.0 / (1.0324 - 0.19077 * math.log10(arg) + 0.15456 * math.log10(h_cm)) - 450.0
    else:
        arg = max(10.0, waist["circ_cm"] + hip["circ_cm"] - neck_cm)
        bf_pct = 495.0 / (1.29579 - 0.35004 * math.log10(arg) + 0.22100 * math.log10(h_cm)) - 450.0
    body_fat_frac = clamp(bf_pct / 100.0, 0.07, 0.52)

    # Frame scale, SMMI, and somatotype phenotype biases
    frame_scale = clamp(1.0 + (sh_width_ratio - 0.238) * 3.0, 0.80, 1.25)
    # Muscularity proxy from shoulder/thigh volume adjusted for body fat
    base_smmi = 9.0 if sex_hint == "male" else 7.2
    smmi_est = clamp(
        base_smmi + (frame_scale - 1.0) * 3.2 + (thigh_circ_cm / h_cm - 0.315) * 14.0 - (body_fat_frac - 0.22) * 3.5,
        5.2,
        12.5,
    )
    waist_taper = clamp((0.79 - whr) / 0.13, -1.0, 1.0)
    gynoid_android = clamp((sh_hip_width - 1.15) / 0.26 + (whr - 0.77) * 1.6, -1.0, 1.0)
    glute_proj = clamp(abs(hip["z_back_cm"]) / (12.0 * st_scale), 0.70, 1.50)
    thigh_scale = clamp((thigh_circ_cm / max(1.0, h_cm)) / 0.318, 0.78, 1.32)
    bust_diff_cm = max(0.0, chest["circ_cm"] - underbust["circ_cm"])
    breast_vol = clamp(0.82 + (bust_diff_cm - 9.0) * 0.045, 0.55, 1.85)

    scalars = {
        "height_m": ScalarEstimate(height_m, height_conf, "mesh3d", sigma=0.03 if height_conf > 0.7 else 0.12),
        "skeletal_frame_scale": ScalarEstimate(frame_scale, 0.90, "mesh3d", sigma=0.035),
        "body_fat_fraction": ScalarEstimate(body_fat_frac, 0.82, "mesh3d", sigma=0.038),
        "skeletal_muscle_mass_index": ScalarEstimate(smmi_est, 0.74, "mesh3d", sigma=0.65),
        "body.waist_taper_bias": ScalarEstimate(waist_taper, 0.92, "mesh3d", sigma=0.14),
        "body.gynoid_android_bias": ScalarEstimate(gynoid_android, 0.90, "mesh3d", sigma=0.16),
        "body.gluteal_projection_scale": ScalarEstimate(glute_proj, 0.88, "mesh3d", sigma=0.10),
        "body.thigh_fullness_scale": ScalarEstimate(thigh_scale, 0.88, "mesh3d", sigma=0.08),
        "body.breast_volume_scale": ScalarEstimate(breast_vol, 0.80, "mesh3d", sigma=0.16),
    }

    # Compact 4D Wendland-C2 RBF residual field on standing torso + upper/lower limbs
    body_rbf: Optional[SurfaceResidualField] = None
    rbf_stats: Dict[str, Any] = {}
    if solve_rbf:
        s_pts = []
        s_del = []
        # Trunk rings: yn in [0.83..1.43] (matches `envelope_3d_field.h` & `CleanSlateRbfAnchor4D`)
        for yn_r in np.linspace(0.83, 1.43, 13):
            m = (~is_arm) & (np.abs(yn - yn_r) < 0.024)
            if int(np.sum(m)) < 20:
                continue
            pts_r = p[m]
            rx_b, zf_b, zb_b = _canonical_trunk_half_axes_m(float(yn_r))
            rx_b *= st_scale
            zf_b *= st_scale
            zb_b *= st_scale
            ang = np.arctan2(pts_r[:, 2], np.abs(pts_r[:, 0]))
            for th in np.linspace(-0.48 * math.pi, 0.48 * math.pi, 9):
                mt = np.abs(ang - th) < 0.16
                if int(np.sum(mt)) < 2:
                    continue
                ct, st = math.cos(th), math.sin(th)
                z_axis = zf_b if st >= 0.0 else abs(zb_b)
                bx = rx_b * ct
                bz = z_axis * st
                by = float(yn_r) * st_scale
                tx = float(np.median(np.abs(pts_r[mt, 0])))
                tz = float(np.median(pts_r[mt, 2]))
                dx = clamp(tx - bx, -0.045, 0.045)
                dz = clamp(tz - bz, -0.045, 0.045)
                s_pts.append([bx, by, bz, 0.0])
                s_del.append([dx, 0.0, dz])

        # Arm control points use 4th air-gap coordinate `ca = 0.160 m` (zero axilla cross-talk!)
        for yn_a in np.linspace(0.86, 1.30, 5):
            m = is_arm & (np.abs(yn - yn_a) < 0.025) & (p[:, 0] > 0.0)
            if int(np.sum(m)) < 10:
                continue
            pts_a = p[m]
            ax_med = float(np.median(pts_a[:, 0]))
            az_med = float(np.median(pts_a[:, 2]))
            by = float(yn_a) * st_scale
            bx_base = (0.205 + 0.065 * max(0.0, 1.25 - float(yn_a))) * st_scale
            dx = clamp(ax_med - bx_base, -0.045, 0.045)
            dz = clamp(az_med - (-0.025 * st_scale), -0.045, 0.045)
            s_pts.append([bx_base, by, -0.025 * st_scale, 0.160])
            s_del.append([dx, 0.0, dz])

        if len(s_pts) >= 16:
            body_rbf, rbf_stats = solve_wendland_c2_rbf(
                np.asarray(s_pts, dtype=np.float64),
                np.asarray(s_del, dtype=np.float64),
                num_anchors=min(64, max(16, len(s_pts) // 2)),
                support_radius_m=0.145,
                ridge_lambda=0.05,
                bilateral_symmetric=True,
                max_displacement_mm=45.0,
                region="trunk",
            )

    diag = {
        "vertex_count": int(len(verts)),
        "up_axis_detected": ["X", "Y", "Z"][up_axis],
        "flipped_z": flipped_z,
        "raw_span_y": round(raw_h, 4),
        "normalized_height_m": round(height_m, 4),
        "arm_vertex_fraction": round(float(np.mean(is_arm)), 3),
        "slices_cm": {
            "neck": neck,
            "shoulder": shoulder,
            "chest": chest,
            "underbust": underbust,
            "waist": {**waist, "yn": round(best_waist_yn, 3)},
            "hip": {**hip, "yn": round(best_hip_yn, 3)},
            "mid_thigh_circ_cm": thigh_circ_cm,
        },
        "waist_to_hip_ratio_3d": round(whr, 4),
        "shoulder_to_hip_width_3d": round(sh_hip_width, 4),
        "estimated_body_fat_pct": round(body_fat_frac * 100.0, 2),
        "rbf": rbf_stats,
    }
    return scalars, body_rbf, diag


def analyze_meshes_3d(
    *,
    head_mesh: Optional[Path] = None,
    body_mesh: Optional[Path] = None,
    target_height_m: Optional[float] = None,
    sex_hint: str = "female",
    generator_tag: str = "mesh3d_obj_fitter",
    solve_rbf: bool = True,
) -> BackendObservation:
    """Runs the 3D mesh canonical fitter on optional head and/or full-body meshes."""
    obs = BackendObservation(
        backend_name="mesh3d",
        backend_version=PIPELINE_VERSION,
        provider_tag=generator_tag,
    )

    if head_mesh is not None:
        hp = Path(head_mesh)
        obs.source_hashes["head_mesh_sha256"] = _sha256_file(hp)
        h_scalars, h_rbf, h_diag = fit_head_mesh_3d(hp, solve_rbf=solve_rbf)
        obs.scalars.update(h_scalars)
        obs.head_surface_rbf = h_rbf
        obs.diagnostics["head"] = h_diag

    if body_mesh is not None:
        bp = Path(body_mesh)
        obs.source_hashes["body_mesh_sha256"] = _sha256_file(bp)
        b_scalars, b_rbf, b_diag = fit_body_mesh_3d(
            bp,
            target_height_m=target_height_m,
            sex_hint=sex_hint,
            solve_rbf=solve_rbf,
        )
        obs.scalars.update(b_scalars)
        obs.body_surface_rbf = b_rbf
        obs.diagnostics["body"] = b_diag

    return obs
