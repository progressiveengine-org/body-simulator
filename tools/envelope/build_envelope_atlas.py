#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Standing Living-Human Whole-Body Envelope Atlas Builder (BENV0002)

Builds a 100% seamless, symmetric, Catmull-Clark subdivided standing adult body manifold
(`vault_staging/bodyparts3d/bs_envelope_atlas.bin`) directly from:
  1. MakeHuman CC0 1.0 Universal adult standing base & adult macrodetail morph targets
     (strictly adults 18-95y; zero supine cadaver MRI-table deformations!).
  2. Dual-Quaternion Skinning (DQS) using MakeHuman CC0 artist-painted skinning weights
     (`default_weights.mhw`) to align arms, legs, pelvis, spine, and ribcage to exact
     OpenSkeleton F23 (1.74 m) / M25 (1.78 m) / F85 (1.74 m) bone coordinates.
  3. Peer-reviewed quantitative clinical anthropometry calibration:
     - ANSUR II (Gordon et al., 2014; n=6,068 standing adults: 1,986 F + 4,082 M)
       circumferences, breadths, depths, and landmark heights across BF% bands.
     - Avsar et al. (2010), Westreich (1997), Mallucci & Branford (2012), Coltman (2018)
       unclothed standing female breast morphometry (nipple y ~ 123-124 cm @ 1.74 m,
       SN-N ~ 20.5-21.5 cm, IMF ~ 115 cm, 45/55 gravity-draped teardrop contour).
     - Storchle et al. (2018, Sci Rep, PMC6214952, 2,160 US sites across 11 segments),
       Muller et al. (2016, PMC4717413), Gibney et al. (2010, n=388) regional SAT maps.

Outputs compact `BENV0002` binary containing:
  - Baseline F23_mid (BF=22%), M25_mid (BF=16%) delta, F85_mid (85y) delta
  - Dedicated standing adiposity morph basis:
      d_lean_f (F23 BF=14% - F23_mid), d_heavy_f (F23 BF=34% - F23_mid),
      d_lean_m (M25 BF=10% - M25_mid), d_heavy_m (M25 BF=28% - M25_mid)
  - Exact 2-bone LBS joint weights aligned to OpenSkeleton RigJointId (0..19)
  - Topological part_region (0=Torso, 1=ArmL, 2=ArmR, 3=LegL, 4=LegR; zero seam leakage)
  - Fine sat_region_id (0..11), landmark_thin, crease_tether, Langer-line fiber_oct, indices
"""

from collections import Counter, defaultdict
import gzip
import json
import math
import os
import struct
import subprocess
import sys
import time
import numpy as np


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_mh_base(mh_dir: str):
    verts = []
    groups = {}
    cur_g = "default"
    with open(os.path.join(mh_dir, "base.obj"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("g "):
                toks = line.split()
                cur_g = toks[1] if len(toks) > 1 else "default"
            elif line.startswith("f "):
                groups.setdefault(cur_g, []).append(
                    [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                )
    return np.array(verts, dtype=np.float64), groups


def load_mh_target(mh_dir: str, nv: int, name: str) -> np.ndarray:
    d = np.zeros((nv, 3), dtype=np.float64)
    path = os.path.join(mh_dir, name)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            d[int(p[0])] = [float(p[1]), float(p[2]), float(p[3])]
    return d


def rot_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = u / (np.linalg.norm(u) + 1e-12)
    v = v / (np.linalg.norm(v) + 1e-12)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 0.999999:
        return np.eye(3)
    if c < -0.999999:
        ax = np.cross(u, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(ax) < 1e-4:
            ax = np.cross(u, np.array([0.0, 0.0, 1.0]))
        ax /= np.linalg.norm(ax)
        return -np.eye(3) + 2.0 * np.outer(ax, ax)
    ax = np.cross(u, v)
    s = np.linalg.norm(ax)
    k = ax / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + K * s + (K @ K) * (1.0 - c)


def slerp_rot(R: np.ndarray, alpha: float) -> np.ndarray:
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(tr)
    if ang < 1e-6:
        return np.eye(3)
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (
        2.0 * math.sin(ang)
    )
    ax /= np.linalg.norm(ax) + 1e-12
    a = ang * alpha
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array(
            [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
        )
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array(
            [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        )
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array(
            [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        )
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array(
            [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
        )
    return q / (np.linalg.norm(q) + 1e-12)


def rt_to_dq(R: np.ndarray, t: np.ndarray):
    qr = mat_to_quat(R)
    tx, ty, tz = t[0], t[1], t[2]
    w, x, y, z = qr
    qd = 0.5 * np.array(
        [
            -tx * x - ty * y - tz * z,
            tx * w + ty * z - tz * y,
            ty * w + tz * x - tx * z,
            tz * w + tx * y - ty * x,
        ],
        dtype=np.float64,
    )
    return qr, qd


def dq_transform(qr: np.ndarray, qd: np.ndarray, p: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(qr)
    if n < 1e-12:
        return p
    qr = qr / n
    qd = qd / n
    w0, x0, y0, z0 = qr
    we, xe, ye, ze = qd
    t = 2.0 * np.array(
        [
            -we * x0 + xe * w0 - ye * z0 + ze * y0,
            -we * y0 + xe * z0 + ye * w0 - ze * x0,
            -we * z0 - xe * y0 + ye * x0 + ze * w0,
        ]
    )
    qv = qr[1:]
    uv = np.cross(qv, p)
    uuv = np.cross(qv, uv)
    return p + 2.0 * (w0 * uv + uuv) + t


def compute_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    np.add.at(N, F[:, 0], fn)
    np.add.at(N, F[:, 1], fn)
    np.add.at(N, F[:, 2], fn)
    return N / np.maximum(1e-12, np.linalg.norm(N, axis=1, keepdims=True))


def catmull_clark_subdivide_multi(V_dict: dict, Q: np.ndarray):
    """Exact 1-level Catmull-Clark subdivision preserving exact vertex correspondence across all morphs."""
    nv = len(next(iter(V_dict.values())))
    nq = len(Q)
    edge_faces = defaultdict(list)
    v_faces = defaultdict(list)
    v_edges = defaultdict(set)
    for fi, q in enumerate(Q):
        for k in range(4):
            u, v = int(q[k]), int(q[(k + 1) % 4])
            ek = (u, v) if u < v else (v, u)
            edge_faces[ek].append(fi)
            v_faces[u].append(fi)
            v_edges[u].add(ek)
    edges = sorted(edge_faces.keys())
    edge_id = {ek: nv + nq + ei for ei, ek in enumerate(edges)}
    boundary_v = set()
    b_nbrs = defaultdict(list)
    for (u, v), fl in edge_faces.items():
        if len(fl) == 1:
            boundary_v.add(u)
            boundary_v.add(v)
            b_nbrs[u].append(v)
            b_nbrs[v].append(u)

    new_Q = np.empty((nq * 4, 4), dtype=np.int32)
    for fi, q in enumerate(Q):
        a, b, c, d = int(q[0]), int(q[1]), int(q[2]), int(q[3])
        fc = nv + fi
        eab = edge_id[(min(a, b), max(a, b))]
        ebc = edge_id[(min(b, c), max(b, c))]
        ecd = edge_id[(min(c, d), max(c, d))]
        eda = edge_id[(min(d, a), max(d, a))]
        new_Q[fi * 4 + 0] = [a, eab, fc, eda]
        new_Q[fi * 4 + 1] = [eab, b, ebc, fc]
        new_Q[fi * 4 + 2] = [fc, ebc, c, ecd]
        new_Q[fi * 4 + 3] = [eda, fc, ecd, d]

    out_dict = {}
    for key, V in V_dict.items():
        F_pts = (V[Q[:, 0]] + V[Q[:, 1]] + V[Q[:, 2]] + V[Q[:, 3]]) * 0.25
        E_pts = np.empty((len(edges), V.shape[1]), dtype=np.float64)
        for ei, (u, v) in enumerate(edges):
            fl = edge_faces[(u, v)]
            if len(fl) == 2:
                E_pts[ei] = 0.25 * (V[u] + V[v] + F_pts[fl[0]] + F_pts[fl[1]])
            else:
                E_pts[ei] = 0.5 * (V[u] + V[v])
        V_new = np.empty_like(V)
        for vi in range(nv):
            if vi in boundary_v:
                nbs = b_nbrs[vi]
                if len(nbs) == 2:
                    V_new[vi] = 0.75 * V[vi] + 0.125 * (V[nbs[0]] + V[nbs[1]])
                else:
                    V_new[vi] = V[vi]
            else:
                fl = v_faces[vi]
                n = float(len(fl))
                F_avg = F_pts[fl].mean(axis=0)
                R_avg = np.mean([0.5 * (V[u] + V[v]) for (u, v) in v_edges[vi]], axis=0)
                V_new[vi] = (F_avg + 2.0 * R_avg + (n - 3.0) * V[vi]) / n
        out_dict[key] = np.vstack([V_new, F_pts, E_pts])
    return out_dict, new_Q


def encode_oct_fiber_i8(v: np.ndarray) -> np.ndarray:
    l1 = np.maximum(1e-8, np.abs(v[:, 0]) + np.abs(v[:, 1]) + np.abs(v[:, 2]))
    ox = v[:, 0] / l1
    oy = v[:, 1] / l1
    neg = v[:, 2] < 0.0
    nx = (1.0 - np.abs(oy)) * np.where(ox >= 0.0, 1.0, -1.0)
    ny = (1.0 - np.abs(ox)) * np.where(oy >= 0.0, 1.0, -1.0)
    ox = np.where(neg, nx, ox)
    oy = np.where(neg, ny, oy)
    out = np.empty((len(v), 2), dtype=np.int8)
    out[:, 0] = np.clip(np.rint(ox * 127.0), -127, 127).astype(np.int8)
    out[:, 1] = np.clip(np.rint(oy * 127.0), -127, 127).astype(np.int8)
    return out


def extract_openskeleton_landmarks():
    """Extracts exact F23 (1.74m), M25 (1.78m), and F85 (1.74m) skeletal bone landmarks from gh-pages BSZ."""
    idx = json.loads(
        subprocess.check_output(["git", "show", "origin/gh-pages:data/osteology_meshes_index.json"]).decode()
    )
    rec = [m for m in idx["meshes"] if m["key"] == "FullSkeleton206"][0]
    raw = gzip.decompress(subprocess.check_output(["git", "show", "origin/gh-pages:data/osteology_full.bsz"]))
    nv = rec["num_verts"]
    off = rec["byte_offset"]
    qposF = np.frombuffer(raw, dtype="<u2", count=nv * 3, offset=off).reshape(nv, 3)
    off += nv * 6 + nv * 3
    qposM = np.frombuffer(raw, dtype="<u2", count=nv * 3, offset=off).reshape(nv, 3)
    off += nv * 6 + nv * 3
    qposA = np.frombuffer(raw, dtype="<u2", count=nv * 3, offset=off).reshape(nv, 3)
    posF = np.array(rec["bmin_f"]) + (qposF / 65535.0) * (np.array(rec["bmax_f"]) - np.array(rec["bmin_f"]))
    posM = np.array(rec["bmin_m"]) + (qposM / 65535.0) * (np.array(rec["bmax_m"]) - np.array(rec["bmin_m"]))
    posA = np.array(rec["bmin_age"]) + (qposA / 65535.0) * (np.array(rec["bmax_age"]) - np.array(rec["bmin_age"]))
    parts = {p[0]: (p[1], p[2]) for p in rec["parts"]}

    def parse(pos: np.ndarray, export_height_m: float, ref_height_m: float):
        # Exact linear scale matching runtime `genome.height_m / ref_h` (Calcaneus y_min = 0.0000!)
        P = pos * (ref_height_m / export_height_m)

        def gp(nm):
            v0, vc = parts[nm]
            return P[v0 : v0 + vc]

        hum_l, hum_r = gp("Humerus_L"), gp("Humerus_R")
        fa_l = np.vstack([gp("Radius_L"), gp("Ulna_L")])
        fa_r = np.vstack([gp("Radius_R"), gp("Ulna_R")])
        fem_l, fem_r = gp("Femur_L"), gp("Femur_R")
        tal_l, tal_r = gp("Tal_L"), gp("Tal_R")
        st, pel_l, sac, c7, l3, t12 = gp("Sternum"), gp("Pelvis_L"), gp("Sacrum"), gp("C7"), gp("L3"), gp("T12")
        r4, r6, r10 = gp("Rib4_L"), gp("Rib6_L"), gp("Rib10_L")

        def sym(l, r):
            lx = 0.5 * (abs(l[0]) + abs(r[0]))
            ly = 0.5 * (l[1] + r[1])
            lz = 0.5 * (l[2] + r[2])
            return np.array([lx, ly, lz]), np.array([-lx, ly, lz])

        sh_l, sh_r = sym(
            hum_l[hum_l[:, 1] > np.percentile(hum_l[:, 1], 88)].mean(axis=0),
            hum_r[hum_r[:, 1] > np.percentile(hum_r[:, 1], 88)].mean(axis=0),
        )
        el_l, el_r = sym(
            hum_l[hum_l[:, 1] < np.percentile(hum_l[:, 1], 12)].mean(axis=0),
            hum_r[hum_r[:, 1] < np.percentile(hum_r[:, 1], 12)].mean(axis=0),
        )
        wr_l, wr_r = sym(
            fa_l[fa_l[:, 1] < np.percentile(fa_l[:, 1], 10)].mean(axis=0),
            fa_r[fa_r[:, 1] < np.percentile(fa_r[:, 1], 10)].mean(axis=0),
        )
        hi_l, hi_r = sym(
            fem_l[fem_l[:, 1] > np.percentile(fem_l[:, 1], 92)].mean(axis=0),
            fem_r[fem_r[:, 1] > np.percentile(fem_r[:, 1], 92)].mean(axis=0),
        )
        kn_l, kn_r = sym(
            fem_l[fem_l[:, 1] < np.percentile(fem_l[:, 1], 10)].mean(axis=0),
            fem_r[fem_r[:, 1] < np.percentile(fem_r[:, 1], 10)].mean(axis=0),
        )
        an_l, an_r = sym(tal_l.mean(axis=0), tal_r.mean(axis=0))

        rib_all = np.vstack([r4, r6, r10])
        z_chest = 0.5 * (rib_all[:, 2].min() + st[:, 2].max())
        z_waist = 0.5 * (l3[:, 2].min() + pel_l[:, 2].max() * 0.85)
        z_pelv = 0.5 * (sac[:, 2].min() + pel_l[:, 2].max())
        z_c7 = c7[:, 2].mean()

        skel_pts = np.vstack(
            [
                st, pel_l, gp("Pelvis_R"), sac, hum_l, hum_r, gp("Radius_L"), gp("Radius_R"),
                fem_l, fem_r, gp("Tibia_L"), gp("Tibia_R"),
                r4, gp("Rib4_R"), r6, gp("Rib6_R"), r10, gp("Rib10_R"), l3, t12, c7,
            ]
        )[::6]
        return {
            "sh_l": sh_l, "sh_r": sh_r, "el_l": el_l, "el_r": el_r, "wr_l": wr_l, "wr_r": wr_r,
            "hip_l": hi_l, "hip_r": hi_r, "kn_l": kn_l, "kn_r": kn_r, "an_l": an_l, "an_r": an_r,
            "stern_top": np.array([0.0, st[:, 1].max(), st[:, 2].max()]),
            "z_knots_y": np.array([0.08, kn_l[1], hi_l[1], l3[:, 1].mean(), 0.5 * (st[:, 1].min() + st[:, 1].max()), c7[:, 1].mean()]),
            "z_knots_v": np.array([an_l[2], kn_l[2], z_pelv - 0.006, z_waist - 0.012, z_chest - 0.024, z_c7 - 0.020]),
            "y_sh": sh_l[1], "y_hip": hi_l[1], "y_kn": kn_l[1], "y_an": an_l[1], "y_c7": c7[:, 1].mean(),
            "skel_pts": skel_pts,
        }

    # Exporter exports F23 at 1.65 m (crown 1.6339m), M25 at 1.78 m (crown 1.7639m), F85 at 1.622 m
    return parse(posF, 1.65, 1.74), parse(posM, 1.78, 1.78), parse(posA, 1.65, 1.74)


def compute_anatomical_attributes(Vf: np.ndarray, F: np.ndarray, W_reg: np.ndarray):
    """Computes clean per-vertex part_region, SAT depot IDs, bony landmarks, crease tethers, 2-bone LBS & Langer lines."""
    nv = len(Vf)
    x, y, z = Vf[:, 0], Vf[:, 1], Vf[:, 2]
    ax = np.abs(x)
    N = compute_vertex_normals(Vf, F)

    # 1. 100% topological MakeHuman artist-weight partition (`part_region`: 0=Torso, 1=ArmL, 2=ArmR, 3=LegL, 4=LegR)
    is_arm_l = (W_reg[:, 0] > 0.48) & (x > 0.08)
    is_arm_r = (W_reg[:, 1] > 0.48) & (x < -0.08)

    # Inguinal V anteriorly & infragluteal fold posteriorly for clean Leg vs Torso split
    ant_w = smoothstep(-0.02, 0.04, z)
    leg_cut_y = (0.785 * (1.0 - ant_w)) + ((0.815 + 0.065 * smoothstep(0.02, 0.14, ax)) * ant_w)
    is_leg_l = (~is_arm_l) & (~is_arm_r) & (y < leg_cut_y) & (x >= 0.0)
    is_leg_r = (~is_arm_l) & (~is_arm_r) & (y < leg_cut_y) & (x < 0.0)

    part_region = np.zeros(nv, dtype=np.uint8)
    part_region[is_arm_l] = 1
    part_region[is_arm_r] = 2
    part_region[is_leg_l] = 3
    part_region[is_leg_r] = 4

    # Hard assertion: ZERO arm/torso boundary leakage onto proximal forearms!
    min_arm_torso_y = 9.9
    for a, b, c in F:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            au = part_region[u] in (1, 2)
            av = part_region[v] in (1, 2)
            if au != av:
                min_arm_torso_y = min(min_arm_torso_y, float(y[u]), float(y[v]))
    print(f"[envelope_builder]    Topological Arm/Torso seam min_y={min_arm_torso_y:.3f}m (expected >= 1.18m)")
    assert min_arm_torso_y >= 1.15, f"Arm/torso seam leaked below axilla at y={min_arm_torso_y:.3f}m!"

    # 2. Fine anatomical SAT depot ID (0..11) aligned with Storchle (2018) 11-segment map:
    #    0=AntChest, 1=AntAbdomen, 2=SuprailiacFlank, 3=PostUpperBack,
    #    4=Gluteal, 5=TrochantericHip, 6=AntThigh, 7=PostThigh,
    #    8=Calf, 9=UpperArm, 10=Forearm, 11=NeckClavicle
    sat_id = np.zeros(nv, dtype=np.uint8)
    for i in range(nv):
        pr = part_region[i]
        xi, yi, zi = x[i], y[i], z[i]
        axi = abs(xi)
        if pr in (1, 2):
            sat_id[i] = 9 if yi > 1.075 else 10
        elif pr in (3, 4):
            if yi < 0.485:
                sat_id[i] = 8
            elif yi > 0.71 and axi > 0.120:
                sat_id[i] = 5
            else:
                sat_id[i] = 6 if zi >= -0.015 else 7
        else:
            if yi > 1.385:
                sat_id[i] = 11
            elif yi < 0.965:
                if zi < -0.025:
                    sat_id[i] = 4
                elif axi > 0.115:
                    sat_id[i] = 5
                else:
                    sat_id[i] = 1
            elif yi < 1.155:
                if zi < -0.045:
                    sat_id[i] = 3
                elif axi > 0.105:
                    sat_id[i] = 2
                else:
                    sat_id[i] = 1
            else:
                sat_id[i] = 0 if zi >= -0.030 else 3

    # 3. Subcutaneous Bony Landmark Thinning Mask (`landmark_thin` in [0..1]):
    #    Matches Storchle (2018) thin bony/tendinous clearance (forearms/wrists/ankles/shins/clavicles/neck).
    lm = np.zeros(nv, dtype=np.float64)
    is_arm = (part_region == 1) | (part_region == 2)
    is_leg = (part_region == 3) | (part_region == 4)
    clav_y = 1.395 + 0.020 * smoothstep(0.02, 0.15, ax)
    lm = np.maximum(lm, np.exp(-((y - clav_y) / 0.018) ** 2) * smoothstep(0.015, 0.04, ax) * (1.0 - smoothstep(0.145, 0.185, ax)) * smoothstep(-0.02, 0.03, z) * 0.90)
    lm = np.maximum(lm, np.exp(-(ax / 0.020) ** 2) * smoothstep(1.22, 1.26, y) * (1.0 - smoothstep(1.38, 1.42, y)) * smoothstep(0.02, 0.06, z) * 0.85)
    lm = np.maximum(lm, np.exp(-(ax / 0.022) ** 2) * smoothstep(0.94, 1.00, y) * (1.0 - smoothstep(1.42, 1.47, y)) * smoothstep(-0.04, -0.09, z) * 0.72)
    lm = np.maximum(lm, is_leg.astype(np.float64) * np.exp(-((y - 0.482) / 0.032) ** 2) * smoothstep(0.00, 0.04, z) * 0.88)
    lm = np.maximum(lm, is_leg.astype(np.float64) * smoothstep(0.10, 0.15, y) * (1.0 - smoothstep(0.42, 0.46, y)) * smoothstep(0.35, 0.78, N[:, 2]) * 0.86)
    # Feathered thin distal wrist, ankle & upper-neck collars (ZERO wetsuit steps!)
    lm = np.maximum(lm, is_leg.astype(np.float64) * (1.0 - smoothstep(0.09, 0.18, y)) * 0.92)
    lm = np.maximum(lm, is_arm.astype(np.float64) * (1.0 - smoothstep(0.84, 0.96, y)) * 0.92)
    lm = np.maximum(lm, is_arm.astype(np.float64) * np.exp(-((y - 1.072) / 0.028) ** 2) * smoothstep(-0.30, -0.75, N[:, 2]) * 0.80)
    lm = np.maximum(lm, smoothstep(1.41, 1.49, y) * 0.88)

    # 4. Subtle Lockwood Retinacular Zones of Adherence (`crease_tether` in [0..1]):
    #    Gentle anatomical landmarks ONLY (NO artificial deep poked-in groin holes!).
    cr = np.zeros(nv, dtype=np.float64)
    cr = np.maximum(cr, np.exp(-((ax / 0.022) ** 2 + ((y - 1.405) / 0.018) ** 2)) * smoothstep(0.0, 0.04, z) * 0.78)
    cr = np.maximum(cr, np.exp(-(ax / 0.018) ** 2) * smoothstep(0.95, 1.00, y) * (1.0 - smoothstep(1.36, 1.40, y)) * smoothstep(0.02, 0.06, z) * 0.35)
    cr = np.maximum(cr, np.exp(-((ax / 0.014) ** 2 + ((y - 1.045) / 0.015) ** 2)) * smoothstep(0.04, 0.08, z) * 0.95)
    cr = np.maximum(cr, np.exp(-(ax / 0.019) ** 2) * smoothstep(0.94, 1.02, y) * (1.0 - smoothstep(1.42, 1.47, y)) * smoothstep(-0.04, -0.09, z) * 0.58)
    cr = np.maximum(cr, np.exp(-(((ax - 0.042) / 0.014) ** 2 + ((y - 0.960) / 0.015) ** 2)) * smoothstep(-0.04, -0.08, z) * 0.45)
    cr = np.maximum(cr, np.exp(-(ax / 0.018) ** 2) * smoothstep(0.76, 0.81, y) * (1.0 - smoothstep(0.92, 0.96, y)) * smoothstep(-0.01, -0.06, z) * 0.92)
    ig_y = 0.780 + 0.012 * smoothstep(0.04, 0.13, ax)
    cr = np.maximum(cr, np.exp(-((y - ig_y) / 0.016) ** 2) * smoothstep(0.015, 0.045, ax) * (1.0 - smoothstep(0.135, 0.165, ax)) * smoothstep(-0.02, -0.07, z) * 0.62)
    cr = np.maximum(cr, is_leg.astype(np.float64) * np.exp(-((y - 0.478) / 0.016) ** 2) * smoothstep(-0.01, -0.045, z) * 0.45)

    # 5. Smooth 2-bone LBS Joint Skinning aligned with OpenSkeleton RigJointId (0..19)
    ja = np.zeros(nv, dtype=np.uint8)
    jb = np.zeros(nv, dtype=np.uint8)
    wa_f = np.ones(nv, dtype=np.float64)
    for i in range(nv):
        pr = part_region[i]
        xi, yi = x[i], y[i]
        if pr == 0:
            if yi < 0.965:
                t = float(np.clip((yi - 0.915) / 0.080, 0.0, 1.0))
                ja[i], jb[i], wa_f[i] = 0, 1, 1.0 - t * t * (3.0 - 2.0 * t)
            elif yi < 1.135:
                t = float(np.clip((yi - 1.065) / 0.085, 0.0, 1.0))
                ja[i], jb[i], wa_f[i] = 1, 2, 1.0 - t * t * (3.0 - 2.0 * t)
            elif yi < 1.385:
                ja[i], jb[i], wa_f[i] = 2, 2, 1.0
            else:
                t = float(np.clip((yi - 1.385) / 0.070, 0.0, 1.0))
                ja[i], jb[i], wa_f[i] = 2, 3, 1.0 - t * t * (3.0 - 2.0 * t)
            if yi > 1.24 and abs(xi) > 0.115:
                j_sh = 6 if xi >= 0.0 else 7
                t_sh = float(np.clip((abs(xi) - 0.115) / 0.055, 0.0, 1.0))
                if t_sh > 0.05:
                    ja[i], jb[i], wa_f[i] = 2, j_sh, 1.0 - 0.65 * (t_sh * t_sh * (3.0 - 2.0 * t_sh))
        elif pr in (1, 2):
            j_sh, j_ua, j_fa, j_hd = (6, 8, 10, 12) if pr == 1 else (7, 9, 11, 13)
            if yi > 1.315:
                t = float(np.clip((1.390 - yi) / 0.075, 0.0, 1.0))
                ja[i], jb[i], wa_f[i] = j_sh, j_ua, 1.0 - t * t * (3.0 - 2.0 * t)
            elif yi > 1.035:
                t = float(np.clip((1.115 - yi) / 0.080, 0.0, 1.0))
                ja[i], jb[i], wa_f[i] = j_ua, j_fa, 1.0 - t * t * (3.0 - 2.0 * t)
            elif yi > 0.855:
                ja[i], jb[i], wa_f[i] = j_fa, j_fa, 1.0
            else:
                t = float(np.clip((0.865 - yi) / 0.045, 0.0, 1.0))
                ja[i], jb[i], wa_f[i] = j_fa, j_hd, 1.0 - t * t * (3.0 - 2.0 * t)
        else:
            j_th, j_ll, j_ft = (14, 16, 18) if pr == 3 else (15, 17, 19)
            if yi > 0.725:
                t = float(np.clip((0.865 - yi) / 0.140, 0.0, 1.0))
                ja[i], jb[i], wa_f[i] = 0, j_th, 1.0 - t * t * (3.0 - 2.0 * t)
            elif yi > 0.435:
                t = float(np.clip((0.525 - yi) / 0.090, 0.0, 1.0))
                ja[i], jb[i], wa_f[i] = j_th, j_ll, 1.0 - t * t * (3.0 - 2.0 * t)
            elif yi > 0.125:
                ja[i], jb[i], wa_f[i] = j_ll, j_ll, 1.0
            else:
                t = float(np.clip((0.125 - yi) / 0.045, 0.0, 1.0))
                ja[i], jb[i], wa_f[i] = j_ll, j_ft, 1.0 - t * t * (3.0 - 2.0 * t)

    # 6. Langer's Lines / Deep Investing Fascia Collagen Tension Direction
    fib = np.zeros((nv, 3), dtype=np.float64)
    for i in range(nv):
        pr = part_region[i]
        if pr in (1, 2):
            f_dir = np.array([0.16 * (1.0 if pr == 1 else -1.0), -0.98, 0.0])
        elif pr in (3, 4):
            f_dir = np.array([0.0, -1.0, 0.0])
        else:
            t_circ = np.array([-z[i], -0.18 * np.sign(x[i] + 1e-6), x[i]])
            nl = np.linalg.norm(t_circ)
            f_dir = (t_circ / nl) if nl > 1e-5 else np.array([1.0, 0.0, 0.0])
        f_dir = f_dir - N[i] * float(np.dot(f_dir, N[i]))
        fl = float(np.linalg.norm(f_dir))
        if fl < 1e-4:
            fb = np.array([0.0, 1.0, 0.0]) if abs(N[i, 1]) < 0.88 else np.array([1.0, 0.0, 0.0])
            f_dir = fb - N[i] * float(np.dot(fb, N[i]))
            f_dir /= max(1e-9, float(np.linalg.norm(f_dir)))
        else:
            f_dir /= fl
        fib[i] = f_dir

    return (
        part_region,
        sat_id,
        np.clip(np.rint(lm * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.rint(cr * 255.0), 0, 255).astype(np.uint8),
        ja,
        jb,
        np.clip(np.rint(wa_f * 255.0), 0, 255).astype(np.uint8),
        encode_oct_fiber_i8(fib),
    )


def write_benv2_atlas(
    out_path: str,
    Vf_mid: np.ndarray,
    Vm_mid: np.ndarray,
    Va_mid: np.ndarray,
    Vf_lean: np.ndarray,
    Vf_heavy: np.ndarray,
    Vm_lean: np.ndarray,
    Vm_heavy: np.ndarray,
    F: np.ndarray,
    part_region: np.ndarray,
    sat_id: np.ndarray,
    lm_u8: np.ndarray,
    cr_u8: np.ndarray,
    ja: np.ndarray,
    jb: np.ndarray,
    wa: np.ndarray,
    fiber_oct: np.ndarray,
):
    nv = len(Vf_mid)
    nt = len(F)

    def quant_delta(V_tgt: np.ndarray, V_ref: np.ndarray):
        d = V_tgt - V_ref
        sc = float(max(1e-6, np.max(np.abs(d)) / 32760.0))
        q = np.clip(np.rint(d / sc), -32767, 32767).astype(np.int16)
        return q, sc

    dm_q, scale_m = quant_delta(Vm_mid, Vf_mid)
    da_q, scale_a = quant_delta(Va_mid, Vf_mid)
    dlf_q, scale_lf = quant_delta(Vf_lean, Vf_mid)
    dhf_q, scale_hf = quant_delta(Vf_heavy, Vf_mid)
    dlm_q, scale_lm = quant_delta(Vm_lean, Vm_mid)
    dhm_q, scale_hm = quant_delta(Vm_heavy, Vm_mid)

    attrib = (
        b"MakeHuman Standing Adult Base (CC0 1.0 Universal) + ANSUR II Public Domain (Gordon 2014) + "
        b"Storchle 2018 (PMC6214952) + Avsar 2010 / Westreich 1997 / Mallucci 2012"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"BENV0002")
        f.write(struct.pack("<Iffff", 2, 1.74, 1.78, 23.0, 85.0))
        f.write(struct.pack("<H", len(attrib)))
        f.write(attrib)
        f.write(struct.pack("<IIffffff", nv, nt, scale_m, scale_a, scale_lf, scale_hf, scale_lm, scale_hm))
        f.write(Vf_mid.astype(np.float32).tobytes())
        f.write(dm_q.tobytes())
        f.write(da_q.tobytes())
        f.write(dlf_q.tobytes())
        f.write(dhf_q.tobytes())
        f.write(dlm_q.tobytes())
        f.write(dhm_q.tobytes())
        f.write(ja.astype(np.uint8).tobytes())
        f.write(jb.astype(np.uint8).tobytes())
        f.write(wa.astype(np.uint8).tobytes())
        f.write(part_region.astype(np.uint8).tobytes())
        f.write(sat_id.astype(np.uint8).tobytes())
        f.write(lm_u8.astype(np.uint8).tobytes())
        f.write(cr_u8.astype(np.uint8).tobytes())
        f.write(fiber_oct.astype(np.int8).tobytes())
        f.write(F.astype(np.uint32).tobytes())

    sz_kb = os.path.getsize(out_path) / 1024.0
    print(f"[envelope_builder] SUCCESS! Wrote BENV0002 -> {out_path} ({sz_kb:.1f} KiB) | V={nv}, T={nt}")


def render_qc_sheet(out_png: str, archs: dict, F_tri: np.ndarray, os_f: dict):
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return

    def raster_solid(V, skel_pts=None, mode="ant", w=400, h=820):
        N = compute_vertex_normals(V, F_tri)
        img = np.full((h, w, 3), 24, dtype=np.uint8)
        ldir = np.array([-0.22, 0.35, -0.91] if mode == "post" else ([0.92, 0.30, 0.25] if mode == "side" else [0.25, 0.35, 0.90]))
        ldir /= np.linalg.norm(ldir)
        v0, v1, v2 = V[F_tri[:, 0]], V[F_tri[:, 1]], V[F_tri[:, 2]]
        n0, n1, n2 = N[F_tri[:, 0]], N[F_tri[:, 1]], N[F_tri[:, 2]]
        barys = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (1 / 3, 1 / 3, 1 / 3)]
        pts = np.vstack([a * v0 + b * v1 + c * v2 for a, b, c in barys])
        nrs = np.vstack([a * n0 + b * n1 + c * n2 for a, b, c in barys])
        nrs /= np.maximum(1e-9, np.linalg.norm(nrs, axis=1, keepdims=True))
        nd = np.clip(0.18 + 0.82 * np.maximum(0.0, nrs @ ldir), 0.0, 1.0)
        col = np.clip(np.array([228.0, 172.0, 74.0])[None, :] * nd[:, None], 0, 255).astype(np.uint8)

        def proj(P):
            if mode == "side":
                px = ((P[:, 2] + 0.36) / 0.72 * w).astype(np.int32)
                pz = P[:, 0]
            else:
                sx = -1.0 if mode == "post" else 1.0
                px = ((P[:, 0] * sx + 0.42) / 0.84 * w).astype(np.int32)
                pz = -P[:, 2] if mode == "post" else P[:, 2]
            py = ((1.64 - P[:, 1]) / 1.68 * h).astype(np.int32)
            return px, py, pz

        px, py, pz = proj(pts)
        ok = (px >= 1) & (px < w - 1) & (py >= 1) & (py < h - 1)
        px, py, pz, col = px[ok], py[ok], pz[ok], col[ok]
        o = np.argsort(pz)
        px, py, col = px[o], py[o], col[o]
        for dy in (0, 1):
            for dx in (0, 1):
                img[py + dy, px + dx] = col
        if skel_pts is not None:
            spx, spy, _ = proj(skel_pts)
            sok = (spx >= 1) & (spx < w - 1) & (spy >= 1) & (spy < h - 1)
            img[spy[sok], spx[sok]] = np.array([255, 70, 80], dtype=np.uint8)
        return img

    panels = [
        ("F23 Lean BF14", raster_solid(archs["f_lean"], None, "ant")),
        ("F23 Mid BF22 Ant", raster_solid(archs["f_mid"], None, "ant")),
        ("F23 Mid BF22 Post", raster_solid(archs["f_mid"], None, "post")),
        ("F23 Mid Side (+Bones)", raster_solid(archs["f_mid"], os_f["skel_pts"], "side")),
        ("F23 Heavy BF34 Ant", raster_solid(archs["f_heavy"], None, "ant")),
        ("F23 Heavy Side", raster_solid(archs["f_heavy"], None, "side")),
        ("M25 Mid BF16 Ant", raster_solid(archs["m_mid"], None, "ant")),
        ("M25 Heavy BF28 Ant", raster_solid(archs["m_heavy"], None, "ant")),
    ]
    sheet = np.hstack([p[1] for p in panels])
    im = Image.fromarray(sheet)
    dr = ImageDraw.Draw(im)
    for i, (lbl, _) in enumerate(panels):
        dr.text((i * 400 + 12, 12), lbl, fill=(255, 240, 160))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    im.save(out_png)
    print(f"[envelope_builder] Saved QC sheet: {out_png}")


def main():
    t0 = time.time()
    mh_dir = "vault_staging/makehuman_cc0"
    out_bin = "vault_staging/bodyparts3d/bs_envelope_atlas.bin"
    qc_png = sys.argv[1] if len(sys.argv) > 1 else ""

    print("[envelope_builder] 1. Loading MakeHuman CC0 1.0 adult standing base & skinning weights...")
    V0_dm, groups = load_mh_base(mh_dir)
    w_all = json.load(open(os.path.join(mh_dir, "default_weights.mhw"), encoding="utf-8"))["weights"]
    os_f, os_m, os_a = extract_openskeleton_landmarks()

    def map_bone(b):
        if b == "clavicle.L": return 1
        if b == "shoulder01.L": return 2
        if b in ("upperarm01.L", "upperarm02.L"): return 3
        if b in ("lowerarm01.L", "lowerarm02.L", "wrist.L") or (b.endswith(".L") and ("finger" in b or "metacarpal" in b)): return 4
        if b == "clavicle.R": return 5
        if b == "shoulder01.R": return 6
        if b in ("upperarm01.R", "upperarm02.R"): return 7
        if b in ("lowerarm01.R", "lowerarm02.R", "wrist.R") or (b.endswith(".R") and ("finger" in b or "metacarpal" in b)): return 8
        if b in ("upperleg01.L", "upperleg02.L"): return 9
        if b in ("lowerleg01.L", "lowerleg02.L", "foot.L") or (b.endswith(".L") and "toe" in b): return 10
        if b in ("upperleg01.R", "upperleg02.R"): return 11
        if b in ("lowerleg01.R", "lowerleg02.R", "foot.R") or (b.endswith(".R") and "toe" in b): return 12
        return 0

    W_pose = np.zeros((len(V0_dm), 13), dtype=np.float64)
    for b, pairs in w_all.items():
        bi = map_bone(b)
        for vi, val in pairs:
            W_pose[vi, bi] += val
    wsum = W_pose.sum(axis=1, keepdims=True)
    W_pose = np.where(wsum > 1e-8, W_pose / np.maximum(wsum, 1e-8), np.eye(1, 13)[0])

    # Extract clean single-component torso+limbs all-quad body (5 exact circular quad cuff loops!)
    head_bones = {
        b for b in w_all
        if any(k in b for k in ("head", "jaw", "eye", "lid", "brow", "cheek", "lip", "nose", "chin", "ear", "tongue", "orbicularis", "oculi", "levator", "risorius", "temporalis", "special", "neck03"))
    }
    hand_bones = {b for b in w_all if any(k in b for k in ("finger", "metacarpal", "wrist"))}
    foot_bones = {b for b in w_all if any(k in b for k in ("toe", "foot"))}
    wh = np.zeros(len(V0_dm))
    whnd = np.zeros(len(V0_dm))
    wft = np.zeros(len(V0_dm))
    for b, pairs in w_all.items():
        for vi, val in pairs:
            if b in head_bones: wh[vi] += val
            if b in hand_bones: whnd[vi] += val
            if b in foot_bones: wft[vi] += val

    body_quads_raw = [q for q in groups["body"] if all(wh[v] < 0.45 and whnd[v] < 0.45 and wft[v] < 0.45 for v in q)]
    adj_q = defaultdict(set)
    for q in body_quads_raw:
        for k in range(4):
            u, v = q[k], q[(k + 1) % 4]
            adj_q[u].add(v); adj_q[v].add(u)
    vis = set()
    best_comp = set()
    for u in adj_q:
        if u in vis:
            continue
        c = set(); st = [u]; vis.add(u)
        while st:
            cur = st.pop(); c.add(cur)
            for nb in adj_q[cur]:
                if nb not in vis:
                    vis.add(nb); st.append(nb)
        if len(c) > len(best_comp):
            best_comp = c
    kept_quads = [q for q in body_quads_raw if q[0] in best_comp]
    kept_v_orig = sorted(set(v for q in kept_quads for v in q))
    orig_to_new = {ov: i for i, ov in enumerate(kept_v_orig)}
    Q_local = np.array([[orig_to_new[v] for v in q] for q in kept_quads], dtype=np.int32)
    W_reg_orig = np.column_stack([
        W_pose[kept_v_orig, 3] + W_pose[kept_v_orig, 4] + 0.5 * W_pose[kept_v_orig, 2],
        W_pose[kept_v_orig, 7] + W_pose[kept_v_orig, 8] + 0.5 * W_pose[kept_v_orig, 6],
        W_pose[kept_v_orig, 9] + W_pose[kept_v_orig, 10],
        W_pose[kept_v_orig, 11] + W_pose[kept_v_orig, 12],
    ])

    target_cache = {}

    def get_t(nm):
        if nm not in target_cache:
            target_cache[nm] = load_mh_target(mh_dir, len(V0_dm), nm)
        return target_cache[nm]

    def eval_arch(target_weights, target_h, os_lm, cfg):
        V = V0_dm.copy()
        for tname, wt in target_weights:
            V += wt * get_t(tname)
        V *= 0.1
        body_all = sorted(set(v for q in groups["body"] for v in q))
        ymin, ymax = V[body_all, 1].min(), V[body_all, 1].max()
        V = (V - np.array([0.0, ymin, 0.0])) * (target_h / (ymax - ymin))

        def jc(name):
            vi = sorted(set(v for f in groups[name] for v in f))
            return V[vi].mean(axis=0)

        # Smooth vertical landmark alignment to OpenSkeleton
        m_an = 0.5 * (jc("joint-l-ankle")[1] + jc("joint-r-ankle")[1])
        m_kn = 0.5 * (jc("joint-l-knee")[1] + jc("joint-r-knee")[1])
        m_hi = 0.5 * (jc("joint-l-upper-leg")[1] + jc("joint-r-upper-leg")[1])
        m_sh = 0.5 * (jc("joint-l-shoulder")[1] + jc("joint-r-shoulder")[1])
        m_nk = jc("joint-neck")[1]
        yk_src = np.array([0.0, m_an, m_kn, m_hi, m_sh, m_nk, target_h])
        yk_dst = np.array([0.0, os_lm["y_an"], os_lm["y_kn"], os_lm["y_hip"], os_lm["y_sh"] - 0.014, os_lm["y_c7"] - 0.010, target_h])
        V[:, 1] = np.interp(V[:, 1], yk_src, yk_dst)

        # Smooth sagittal Z(y) torso spine alignment to OpenSkeleton
        zk_src = np.array([
            0.5 * (jc("joint-l-ankle")[2] + jc("joint-r-ankle")[2]),
            0.5 * (jc("joint-l-knee")[2] + jc("joint-r-knee")[2]),
            jc("joint-pelvis")[2], jc("joint-spine-3")[2], jc("joint-spine-1")[2], jc("joint-neck")[2],
        ])
        V[:, 2] += np.interp(V[:, 1], os_lm["z_knots_y"], os_lm["z_knots_v"] - zk_src)

        # Dual-Quaternion Skinning limb alignment to OpenSkeleton Humerus/Radius/Femur/Tibia
        R_list = [np.eye(3) for _ in range(13)]
        t_list = [np.zeros(3) for _ in range(13)]

        def set_arm(bi_cl, bi_s1, bi_ua, bi_fa, m_sh_p, m_el_p, m_wr_p, o_sh, o_el, o_wr):
            R_ua = rot_between(m_el_p - m_sh_p, o_el - o_sh)
            sh_shift = (o_sh - m_sh_p) * np.array([0.45, 0.20, 0.80])
            o_sh_eff = m_sh_p + sh_shift
            t_ua = o_sh_eff - R_ua @ m_sh_p
            R_cl = slerp_rot(R_ua, 0.12); t_cl = (m_sh_p + sh_shift * 0.15) - R_cl @ m_sh_p
            R_s1 = slerp_rot(R_ua, 0.50); t_s1 = (m_sh_p + sh_shift * 0.55) - R_s1 @ m_sh_p
            el_after = R_ua @ m_el_p + t_ua
            R_fa = rot_between(R_ua @ (m_wr_p - m_el_p), o_wr - o_el) @ R_ua
            el_target = el_after + (o_el - el_after) * 0.70
            t_fa = el_target - R_fa @ m_el_p
            R_list[bi_cl], t_list[bi_cl] = R_cl, t_cl
            R_list[bi_s1], t_list[bi_s1] = R_s1, t_s1
            R_list[bi_ua], t_list[bi_ua] = R_ua, t_ua
            R_list[bi_fa], t_list[bi_fa] = R_fa, t_fa

        set_arm(1, 2, 3, 4, jc("joint-l-shoulder"), jc("joint-l-elbow"), jc("joint-l-hand"), os_lm["sh_l"], os_lm["el_l"], os_lm["wr_l"])
        set_arm(5, 6, 7, 8, jc("joint-r-shoulder"), jc("joint-r-elbow"), jc("joint-r-hand"), os_lm["sh_r"], os_lm["el_r"], os_lm["wr_r"])

        def set_leg(bi_th, bi_ll, m_hi_p, m_kn_p, m_an_p, o_hi, o_kn, o_an):
            R_th = rot_between(m_kn_p - m_hi_p, o_kn - o_hi)
            hi_eff = m_hi_p + (o_hi - m_hi_p) * np.array([0.35, 0.35, 0.70])
            t_th = hi_eff - R_th @ m_hi_p
            kn_after = R_th @ m_kn_p + t_th
            R_ll = rot_between(R_th @ (m_an_p - m_kn_p), o_an - o_kn) @ R_th
            kn_target = kn_after + (o_kn - kn_after) * 0.70
            t_ll = kn_target - R_ll @ m_kn_p
            R_list[bi_th], t_list[bi_th] = R_th, t_th
            R_list[bi_ll], t_list[bi_ll] = R_ll, t_ll

        set_leg(9, 10, jc("joint-l-upper-leg"), jc("joint-l-knee"), jc("joint-l-ankle"), os_lm["hip_l"], os_lm["kn_l"], os_lm["an_l"])
        set_leg(11, 12, jc("joint-r-upper-leg"), jc("joint-r-knee"), jc("joint-r-ankle"), os_lm["hip_r"], os_lm["kn_r"], os_lm["an_r"])

        dqs = [rt_to_dq(R_list[b], t_list[b]) for b in range(13)]
        out = np.empty((len(kept_v_orig), 3), dtype=np.float64)
        for ii, ov in enumerate(kept_v_orig):
            w = W_pose[ov]
            qr_sum = np.zeros(4); qd_sum = np.zeros(4); ref_q = None
            for b in range(13):
                wb = w[b]
                if wb < 1e-6:
                    continue
                qr, qd = dqs[b]
                if ref_q is None:
                    ref_q = qr
                elif np.dot(qr, ref_q) < 0.0:
                    qr = -qr; qd = -qd
                qr_sum += wb * qr; qd_sum += wb * qd
            out[ii] = dq_transform(qr_sum, qd_sum, V[ov])

        # Smooth ANSUR II regional radial calibration
        h_sc = target_h / 1.74
        y = out[:, 1]
        is_tor = (W_reg_orig[:, 0] + W_reg_orig[:, 1]) < 0.45
        z_sp = np.interp(y, os_lm["z_knots_y"], os_lm["z_knots_v"])
        w_ch = np.exp(-((y - 1.24 * h_sc) / (0.11 * h_sc)) ** 2)
        w_wa = np.exp(-((y - 1.06 * h_sc) / (0.10 * h_sc)) ** 2)
        w_hi = np.exp(-((y - 0.90 * h_sc) / (0.11 * h_sc)) ** 2)
        sx_t = 1.0 + cfg["ch_x"] * w_ch + cfg["wa_x"] * w_wa + cfg["hi_x"] * w_hi
        sz_t = 1.0 + cfg["ch_z"] * w_ch + cfg["wa_z"] * w_wa + cfg["hi_z"] * w_hi
        ant_m = smoothstep(-0.02, 0.05, out[:, 2] - z_sp)
        post_m = smoothstep(0.02, -0.05, out[:, 2] - z_sp)
        sz_t += cfg.get("belly_z", 0.0) * np.exp(-((y - 1.02 * h_sc) / (0.11 * h_sc)) ** 2) * ant_m
        sz_t += cfg.get("glut_z", 0.0) * np.exp(-((y - 0.89 * h_sc) / (0.09 * h_sc)) ** 2) * post_m
        out[is_tor, 0] *= sx_t[is_tor]
        out[is_tor, 2] = z_sp[is_tor] + (out[is_tor, 2] - z_sp[is_tor]) * sz_t[is_tor]

        for m_l, hip_p, kn_p in [(W_reg_orig[:, 2] > 0.5, os_lm["hip_l"], os_lm["kn_l"]), (W_reg_orig[:, 3] > 0.5, os_lm["hip_r"], os_lm["kn_r"])]:
            t_y = np.clip((y[m_l] - kn_p[1]) / max(0.1, hip_p[1] - kn_p[1]), 0.0, 1.0)
            ax_x = kn_p[0] + (hip_p[0] - kn_p[0]) * t_y
            ax_z = kn_p[2] + (hip_p[2] - kn_p[2]) * t_y
            w_th = np.sin(t_y * np.pi) * smoothstep(0.45 * h_sc, 0.58 * h_sc, y[m_l])
            sc_th = 1.0 + cfg["th_r"] * w_th
            out[m_l, 0] = ax_x + (out[m_l, 0] - ax_x) * sc_th
            out[m_l, 2] = ax_z + (out[m_l, 2] - ax_z) * sc_th

        for m_a, sh_p, el_p, wr_p in [
            (W_reg_orig[:, 0] > 0.55, os_lm["sh_l"], os_lm["el_l"], os_lm["wr_l"]),
            (W_reg_orig[:, 1] > 0.55, os_lm["sh_r"], os_lm["el_r"], os_lm["wr_r"]),
        ]:
            ya = y[m_a]
            u_up = np.clip((ya - el_p[1]) / max(0.05, sh_p[1] - el_p[1]), 0.0, 1.0)
            u_lo = np.clip((ya - wr_p[1]) / max(0.05, el_p[1] - wr_p[1]), 0.0, 1.0)
            is_up = ya >= el_p[1]
            ax_x = np.where(is_up, el_p[0] + (sh_p[0] - el_p[0]) * u_up, wr_p[0] + (el_p[0] - wr_p[0]) * u_lo)
            ax_z = np.where(is_up, el_p[2] + (sh_p[2] - el_p[2]) * u_up, wr_p[2] + (el_p[2] - wr_p[2]) * u_lo)
            w_ua = np.exp(-((ya - 1.22 * h_sc) / (0.12 * h_sc)) ** 2) * smoothstep(0.95 * h_sc, 1.12 * h_sc, ya)
            sc_ua = 1.0 + cfg["ua_r"] * w_ua
            out[m_a, 0] = ax_x + (out[m_a, 0] - ax_x) * sc_ua
            out[m_a, 2] = ax_z + (out[m_a, 2] - ax_z) * sc_ua

        # Clean bilateral thigh separation >= 4 mm below crotch
        low_m = out[:, 1] < 0.81 * h_sc
        near0 = low_m & (np.abs(out[:, 0]) < 0.004)
        orig_x = V[kept_v_orig, 0]
        out[near0, 0] = np.where(orig_x[near0] >= 0.0, 0.004, -0.004)
        return out

    print("[envelope_builder] 2. Evaluating 7 ANSUR II + Avsar/Westreich calibrated standing adult archetypes...")
    cfg_f_lean  = dict(ch_x=0.02, ch_z=0.02, wa_x=0.04, wa_z=0.02, hi_x=-0.07, hi_z=-0.05, th_r=-0.04, ua_r=0.04)
    cfg_f_mid   = dict(ch_x=0.02, ch_z=0.02, wa_x=0.05, wa_z=0.02, hi_x=-0.07, hi_z=-0.05, th_r=-0.03, ua_r=0.03)
    cfg_f_heavy = dict(ch_x=0.12, ch_z=0.10, wa_x=0.22, wa_z=0.16, hi_x=-0.03, hi_z=0.00,  th_r=0.10,  ua_r=0.16, belly_z=0.04, glut_z=0.04)
    cfg_f_old   = dict(ch_x=0.02, ch_z=0.02, wa_x=0.08, wa_z=0.08, hi_x=-0.07, hi_z=-0.04, th_r=-0.04, ua_r=0.00, belly_z=0.06, glut_z=-0.03)
    cfg_m_lean  = dict(ch_x=0.01, ch_z=0.01, wa_x=0.04, wa_z=0.03, hi_x=-0.03, hi_z=-0.01, th_r=0.03,  ua_r=0.06)
    cfg_m_mid   = dict(ch_x=0.04, ch_z=0.05, wa_x=0.08, wa_z=0.07, hi_x=-0.04, hi_z=0.03,  th_r=0.06,  ua_r=0.09)
    cfg_m_heavy = dict(ch_x=0.16, ch_z=0.18, wa_x=0.22, wa_z=0.24, hi_x=0.04,  hi_z=0.14,  th_r=0.22,  ua_r=0.22, belly_z=0.08, glut_z=0.06)

    raw_archs = {
        "f_lean": eval_arch([
            ("caucasian-female-young.target", 1.0),
            ("universal-female-young-averagemuscle-minweight.target", 0.62),
            ("female-young-averagemuscle-minweight-mincup-averagefirmness.target", 0.25),
            ("breast-trans-down.target", 0.50),
        ], 1.74, os_f, cfg_f_lean),
        "f_mid": eval_arch([
            ("caucasian-female-young.target", 1.0),
            ("female-young-averagemuscle-averageweight-averagecup-minfirmness.target", 0.40),
            ("breast-trans-down.target", 0.62),
            ("breast-volume-vert-down.target", 0.35),
        ], 1.74, os_f, cfg_f_mid),
        "f_heavy": eval_arch([
            ("caucasian-female-young.target", 1.0),
            ("universal-female-young-averagemuscle-maxweight.target", 0.50),
            ("female-young-averagemuscle-maxweight-maxcup-minfirmness.target", 0.32),
            ("breast-trans-down.target", 0.58),
            ("breast-volume-vert-down.target", 0.36),
        ], 1.74, os_f, cfg_f_heavy),
        "f_old": eval_arch([
            ("caucasian-female-old.target", 1.0),
            ("female-old-averagemuscle-averageweight-averagecup-minfirmness.target", 0.55),
            ("breast-trans-down.target", 0.72),
            ("breast-volume-vert-down.target", 0.45),
        ], 1.74, os_a, cfg_f_old),
        "m_lean": eval_arch([
            ("caucasian-male-young.target", 1.0),
            ("universal-male-young-averagemuscle-minweight.target", 0.60),
        ], 1.78, os_m, cfg_m_lean),
        "m_mid": eval_arch([
            ("caucasian-male-young.target", 1.0),
            ("universal-male-young-maxmuscle-averageweight.target", 0.22),
        ], 1.78, os_m, cfg_m_mid),
        "m_heavy": eval_arch([
            ("caucasian-male-young.target", 1.0),
            ("universal-male-young-averagemuscle-maxweight.target", 0.68),
        ], 1.78, os_m, cfg_m_heavy),
        "w_reg": W_reg_orig,
    }

    print("[envelope_builder] 3. Running 1-level Catmull-Clark quad subdivision across all 7 archetypes...")
    sub_archs, Q_sub = catmull_clark_subdivide_multi(raw_archs, Q_local)
    W_reg_sub = sub_archs["w_reg"]
    F_tri = np.vstack([Q_sub[:, [0, 1, 2]], Q_sub[:, [0, 2, 3]]]).astype(np.uint32)

    # Topology & edge verification
    ec = Counter()
    for a, b, c in F_tri:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            ec[(min(u, v), max(u, v))] += 1
    nonm = sum(1 for c in ec.values() if c > 2)
    bedg = sum(1 for c in ec.values() if c == 1)
    Vf = sub_archs["f_mid"]
    min_b = min(float(np.linalg.norm(Vf[u] - Vf[v])) * 1000.0 for (u, v), c in ec.items() if c == 1)
    e_max = float(max(
        np.linalg.norm(Vf[F_tri[:, 1]] - Vf[F_tri[:, 0]], axis=1).max(),
        np.linalg.norm(Vf[F_tri[:, 2]] - Vf[F_tri[:, 1]], axis=1).max(),
        np.linalg.norm(Vf[F_tri[:, 0]] - Vf[F_tri[:, 2]], axis=1).max(),
    )) * 1000.0
    print(f"[envelope_builder]    Topology: V={len(Vf)}, T={len(F_tri)}, nonmanifold={nonm}, cuff_edges={bedg}, min_cuff_edge={min_b:.2f}mm, max_edge={e_max:.1f}mm")
    assert nonm == 0, f"Found {nonm} non-manifold edges!"

    # Quantitative ANSUR II & Avsar/Westreich audit printout
    def audit_arch(P, label, th, os_lm):
        def slice_circ(pts, yt, dy=0.015):
            sub = pts[np.abs(pts[:, 1] - yt) < dy]
            if len(sub) < 10: return (0.0, 0.0, 0.0)
            xz = sub[:, [0, 2]]; c = xz.mean(axis=0)
            ang = np.arctan2(xz[:, 1] - c[1], xz[:, 0] - c[0])
            bins = np.linspace(-np.pi, np.pi, 37)
            ring = [xz[bm][np.argmax(np.linalg.norm(xz[bm] - c, axis=1))] for k in range(36) if (bm := (ang >= bins[k]) & (ang < bins[k + 1])).any()]
            ring = np.array(ring)
            perim = float(np.sum(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)))
            return perim * 100.0, (sub[:, 0].max() - sub[:, 0].min()) * 100.0, (sub[:, 2].max() - sub[:, 2].min()) * 100.0

        tor = P[(W_reg_sub[:, 0] + W_reg_sub[:, 1]) < 0.45]
        arm_l = P[W_reg_sub[:, 0] > 0.55]
        leg_l = P[W_reg_sub[:, 2] > 0.55]
        br = tor[(tor[:, 0] > 0.04) & (tor[:, 0] < 0.16) & (tor[:, 1] > 1.15 * th / 1.74) & (tor[:, 1] < 1.38 * th / 1.74) & (tor[:, 2] > 0.04)]
        nip = br[np.argmax(br[:, 2])]
        sn_n = float(np.linalg.norm(nip - os_lm["stern_top"]))
        sh = P[(P[:, 1] > 1.28) & (P[:, 1] < 1.46)]
        bidelt = (sh[:, 0].max() - sh[:, 0].min()) * 100.0
        c_ch = slice_circ(tor, nip[1])
        c_wa = min((slice_circ(tor, yw) for yw in np.linspace(1.00, 1.15, 16)), key=lambda t: t[0] if t[0] > 20 else 999)
        c_hi = max((slice_circ(tor, yh) for yh in np.linspace(0.84, 0.96, 13)), key=lambda t: t[0])
        c_th = slice_circ(leg_l, 0.72 * th / 1.74)
        c_ca = max((slice_circ(leg_l, yc) for yc in np.linspace(0.24, 0.40, 9)), key=lambda t: t[0])
        c_ua = slice_circ(arm_l, 1.22 * th / 1.74)
        c_wr = slice_circ(arm_l, arm_l[:, 1].min() + 0.025)
        print(f"  {label:18s} | Nip y={nip[1]*100:5.1f}cm SN-N={sn_n*100:4.1f} | Sh={bidelt:4.1f} Ch={c_ch[0]:5.1f} Wa={c_wa[0]:5.1f} Hi={c_hi[0]:5.1f}(d={c_hi[2]:4.1f}) Th={c_th[0]:4.1f} Ca={c_ca[0]:4.1f} UA={c_ua[0]:4.1f} Wr={c_wr[0]:4.1f}")

    print("[envelope_builder] 4. Quantitative ANSUR II & Avsar/Westreich audit (cm):")
    audit_arch(sub_archs["f_lean"],  "F23 LEAN  (BF14%)", 1.74, os_f)
    audit_arch(sub_archs["f_mid"],   "F23 MID   (BF22%)", 1.74, os_f)
    audit_arch(sub_archs["f_heavy"], "F23 HEAVY (BF34%)", 1.74, os_f)
    audit_arch(sub_archs["f_old"],   "F85 AGED  (85y)",   1.74, os_a)
    audit_arch(sub_archs["m_lean"],  "M25 LEAN  (BF10%)", 1.78, os_m)
    audit_arch(sub_archs["m_mid"],   "M25 MID   (BF16%)", 1.78, os_m)
    audit_arch(sub_archs["m_heavy"], "M25 HEAVY (BF28%)", 1.78, os_m)

    print("[envelope_builder] 5. Computing anatomical regions, masks, 2-bone LBS & Langer lines...")
    part_region, sat_id, lm_u8, cr_u8, ja, jb, wa, fiber_oct = compute_anatomical_attributes(
        sub_archs["f_mid"], F_tri, W_reg_sub
    )
    print("[envelope_builder]    part_region distribution:", dict(Counter(int(x) for x in part_region)))

    write_benv2_atlas(
        out_bin,
        sub_archs["f_mid"], sub_archs["m_mid"], sub_archs["f_old"],
        sub_archs["f_lean"], sub_archs["f_heavy"],
        sub_archs["m_lean"], sub_archs["m_heavy"],
        F_tri, part_region, sat_id, lm_u8, cr_u8, ja, jb, wa, fiber_oct,
    )
    if qc_png:
        render_qc_sheet(qc_png, sub_archs, F_tri, os_f)
    print(f"[envelope_builder] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
