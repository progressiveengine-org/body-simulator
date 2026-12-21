#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Deep Quantitative Clinical & Forensic Osteology Audit for `bs_osteology_ssm.bin`.

Measures 20+ real orthopedic, obstetric, biomechanical, and forensic benchmarks directly on
evaluated Female 28y and Male 28y CT SSM meshes and compares every metric against peer-reviewed
clinical reference ranges, flagging exact PASS / WARN / FAIL gaps toward true SOTA osteology.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def load_bssm(path: Path):
    raw = path.read_bytes()
    assert raw[:8] == b"BSSM0001", "Invalid BSSM0001 magic"
    hdr_len = struct.unpack_from("<I", raw, 8)[0]
    hdr = json.loads(raw[12 : 12 + hdr_len].decode("utf-8"))
    pad = (4 - (hdr_len & 3)) & 3
    base = 12 + hdr_len + pad
    bones = {b["name"]: b for b in hdr["bones"]}
    return raw, base, hdr, bones


def eval_bone_np(raw: bytes, base: int, hdr: dict, rec: dict, w_sex: float = 0.0, w_age_decades: float = 0.0):
    nv = rec["num_verts"]
    n_chan = 4 + hdr["num_pca_modes"]
    off = base + rec["byte_offset"]
    mean_f = np.frombuffer(raw, dtype="<f4", count=nv * 3, offset=off).reshape(nv, 3).astype(np.float64)
    off += nv * 3 * 4
    scales = np.frombuffer(raw, dtype="<f4", count=n_chan, offset=off).astype(np.float64)
    off += n_chan * 4
    chan_stride = nv * 3 * 2
    pts = mean_f.copy()
    if abs(w_sex) > 1e-6:
        d_sex = np.frombuffer(raw, dtype="<i2", count=nv * 3, offset=off).reshape(nv, 3).astype(np.float64)
        pts += d_sex * (w_sex * scales[0])
    if abs(w_age_decades) > 1e-6:
        d_age = np.frombuffer(raw, dtype="<i2", count=nv * 3, offset=off + 2 * chan_stride).reshape(nv, 3).astype(np.float64)
        pts += d_age * (w_age_decades * scales[2])
    return pts


def fit_sphere(pts: np.ndarray):
    """Algebraic least-squares 3D sphere fit: returns (center[3], radius)."""
    A = np.column_stack([2.0 * pts, np.ones(len(pts))])
    b = np.sum(pts * pts, axis=1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]
    r = float(np.sqrt(max(x[3] + np.dot(c, c), 1e-10)))
    return c, r


def pca_axis(pts: np.ndarray) -> np.ndarray:
    c = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return vt[0]


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    un = u / max(np.linalg.norm(u), 1e-12)
    vn = v / max(np.linalg.norm(v), 1e-12)
    return float(np.degrees(np.arccos(np.clip(np.dot(un, vn), -1.0, 1.0))))


def audit_sex(raw, base, hdr, bones, label: str, w_sex: float):
    w_age = (28.0 - hdr["mean_age"]) / 10.0

    def g(name: str) -> np.ndarray:
        return eval_bone_np(raw, base, hdr, bones[name], w_sex=w_sex, w_age_decades=w_age)

    pl, pr, sac = g("Pelvis_L"), g("Pelvis_R"), g("Sacrum")
    fem_r, pat_r, tib_r, fib_r = g("Femur_R"), g("Patella_R"), g("Tibia_R"), g("Fibula_R")
    cal_r, tal_r, m1_r, m5_r = g("Cal_R"), g("Tal_R"), g("FootMeta1_R"), g("FootMeta5_R")
    hum_r, rad_r, uln_r, scap_r, clav_r = g("Humerus_R"), g("Radius_R"), g("Ulna_R"), g("Scapula_R"), g("Clavicula_R")
    hd, jaw = g("Head"), g("Jaw")
    c7, l1, l5, st = g("C7"), g("L1"), g("L5"), g("Sternum")

    res = {}

    # 1. Femur Neck-Shaft Angle (NSA) & Anatomical Bicondylar Valgus Angle
    fy_min, fy_max = fem_r[:, 1].min(), fem_r[:, 1].max()
    f_len = fy_max - fy_min
    # Mid-diaphysis (30%..65% height) -> true anatomical shaft axis
    shaft = fem_r[(fem_r[:, 1] > fy_min + 0.30 * f_len) & (fem_r[:, 1] < fy_min + 0.65 * f_len)]
    shaft_ax = pca_axis(shaft)
    if shaft_ax[1] < 0:
        shaft_ax = -shaft_ax  # pointing superiorly

    # Femoral head: top 16% most medial vertices (on Right femur, medial = +X, highest X!)
    prox_f = fem_r[fem_r[:, 1] > fy_max - 0.16 * f_len]
    head_pts = prox_f[prox_f[:, 0] > np.percentile(prox_f[:, 0], 68)]
    fhead_c, fhead_r = fit_sphere(head_pts)
    # True orthopedic femoral neck isthmus center (middle band 44..62nd percentile ML between head and greater trochanter)
    neck_pts = prox_f[(prox_f[:, 0] > np.percentile(prox_f[:, 0], 44)) & (prox_f[:, 0] < np.percentile(prox_f[:, 0], 62))]
    neck_c = neck_pts.mean(axis=0)
    neck_ax = fhead_c - neck_c  # true femoral neck axis pointing medially-superiorly into head center!
    res["femur_nsa_deg"] = angle_deg(neck_ax, -shaft_ax)

    # Bicondylar obliquity: angle between anatomical shaft axis and vertical Y in coronal (XY) plane!
    res["femur_bicondylar_valgus_deg"] = float(np.degrees(np.arctan2(abs(shaft_ax[0]), abs(shaft_ax[1]))))

    # 2. Hip Acetabulum vs Femoral Head Concentricity
    # Closest 400 vertices of Pelvis_R to fhead_c define the acetabular cup
    d_pel = np.linalg.norm(pr - fhead_c, axis=1)
    acet_pts = pr[np.argsort(d_pel)[:450]]
    acet_c, acet_r = fit_sphere(acet_pts)
    res["hip_concentricity_err_mm"] = float(np.linalg.norm(fhead_c - acet_c) * 1000.0)
    res["femoral_head_diam_mm"] = float(2.0 * fhead_r * 1000.0)

    # 3. Clinical Q-Angle (ASIS -> Patella center -> Tibial tuberosity in coronal XY plane!)
    # ASIS on Right pelvis = most anterior (+Z) vertices in superior half of Pelvis_R
    pr_sup = pr[pr[:, 1] > np.percentile(pr[:, 1], 55)]
    asis_r = pr_sup[np.argsort(pr_sup[:, 2])[-40:]].mean(axis=0)
    pat_c = pat_r.mean(axis=0)
    # Tibial tuberosity = most anterior (+Z) region in top 22% of Tibia_R
    ty_min, ty_max = tib_r[:, 1].min(), tib_r[:, 1].max()
    tib_prox = tib_r[tib_r[:, 1] > ty_max - 0.24 * (ty_max - ty_min)]
    tt_r = tib_prox[np.argsort(tib_prox[:, 2])[-40:]].mean(axis=0)
    v_quad = np.array([asis_r[0] - pat_c[0], asis_r[1] - pat_c[1]])
    v_pat_tend = np.array([pat_c[0] - tt_r[0], pat_c[1] - tt_r[1]])
    res["q_angle_deg"] = angle_deg(v_quad, v_pat_tend)

    # 4. Mikulicz Mechanical Axis Deviation (Hip -> Knee -> Ankle collinearity in coronal X!)
    knee_c = fem_r[fem_r[:, 1] < fy_min + 0.08 * f_len].mean(axis=0)
    ankle_c = tal_r.mean(axis=0)
    # Line from fhead_c to ankle_c evaluated at knee_c[1]
    t_k = (knee_c[1] - fhead_c[1]) / (ankle_c[1] - fhead_c[1])
    x_line = fhead_c[0] + t_k * (ankle_c[0] - fhead_c[0])
    res["mikulicz_mad_mm"] = float(abs(knee_c[0] - x_line) * 1000.0)

    # 5. Anterior Pelvic Plane (Lewinnek Tilt): angle from vertical of ASIS -> Pubic Symphysis in sagittal YZ!
    pl_sup = pl[pl[:, 1] > np.percentile(pl[:, 1], 55)]
    asis_l = pl_sup[np.argsort(pl_sup[:, 2])[-40:]].mean(axis=0)
    asis_mid = 0.5 * (asis_l + asis_r)
    # Pubic symphysis: most anterior-medial vertices of Pelvis_L/R (exclude posterior ischial tuberosity!)
    pr_med = pr[(np.abs(pr[:, 0]) < 0.025) & (pr[:, 2] > pr[:, 2].max() - 0.040)]
    pl_med = pl[(np.abs(pl[:, 0]) < 0.025) & (pl[:, 2] > pl[:, 2].max() - 0.040)]
    symph_r = pr_med[np.argsort(pr_med[:, 2])[-30:]].mean(axis=0)
    app_vec = asis_mid - symph_r  # vertical when Lewinnek tilt == 0!
    res["pelvic_lewinnek_tilt_deg"] = float(np.degrees(np.arctan2(app_vec[2], app_vec[1])))

    # 6. True Subpubic Angle (between inferior pubic rami below symphysis!)
    # Take inferior ramus points 28..52 mm lateral to midline on both sides, lowest Y below symphysis
    def inf_ramus_pt(p, side_sgn):
        band = p[(side_sgn * p[:, 0] > 0.028) & (side_sgn * p[:, 0] < 0.052) & (p[:, 2] > symph_r[2] - 0.045)]
        return band[np.argsort(band[:, 1])[:25]].mean(axis=0)

    ir_l = inf_ramus_pt(pl, 1.0)
    ir_r = inf_ramus_pt(pr, -1.0)
    symph_inf = np.array([0.0, min(pr_med[:, 1].min(), pl_med[:, 1].min()) + 0.005, symph_r[2]])
    res["subpubic_angle_deg"] = angle_deg(ir_l - symph_inf, ir_r - symph_inf)

    # 7. Pelvic Inlet Obstetric Conjugate (Sacral promontory -> POSTERIOR inner aspect of pubic symphysis!)
    #    & True Transverse Inlet (arcuate line / linea terminalis maximum inner transverse diameter)
    sac_top = sac[sac[:, 1] > np.percentile(sac[:, 1], 88)]
    sac_prom = sac_top[np.argsort(sac_top[:, 2])[-20:]].mean(axis=0)
    symph_post = pr_med[np.argsort(pr_med[:, 2])[:25]].mean(axis=0)
    res["pelvic_obstetric_conjugate_mm"] = float(np.linalg.norm(symph_post - sac_prom) * 1000.0)
    # Linea terminalis sits between sacral promontory and superior pubic ramus
    brim_y = 0.45 * sac_prom[1] + 0.55 * symph_post[1]
    brim_l = pl[(np.abs(pl[:, 1] - brim_y) < 0.022) & (pl[:, 2] > sac_prom[2] - 0.015) & (pl[:, 2] < symph_post[2] - 0.010)]
    brim_r = pr[(np.abs(pr[:, 1] - brim_y) < 0.022) & (pr[:, 2] > sac_prom[2] - 0.015) & (pr[:, 2] < symph_post[2] - 0.010)]
    res["pelvic_transverse_inlet_mm"] = float((brim_l[:, 0].min() - brim_r[:, 0].max()) * 1000.0) if (len(brim_l) and len(brim_r)) else 0.0

    # 8. Standing Sagittal Balance (Schwab/Glassman C7 plumb line to S1 posterior-superior corner SVA in mm)
    s1_post_sup_z = float(sac_top[:, 2].min())
    res["sagittal_c7_sva_mm"] = float((c7.mean(0)[2] - s1_post_sup_z) * 1000.0)
    cl_ax = pca_axis(clav_r)
    if cl_ax[0] > 0:
        cl_ax = -cl_ax  # lateral (-X) on Right clavicle
    res["clavicle_elevation_deg"] = float(np.degrees(np.arctan2(cl_ax[1], abs(cl_ax[0]))))

    # 9. Elbow Carrying Angle & Forearm Supination Check!
    h_ax = pca_axis(hum_r)
    if h_ax[1] > 0:
        h_ax = -h_ax  # pointing down arm
    u_ax = pca_axis(uln_r)
    if u_ax[1] > 0:
        u_ax = -u_ax  # pointing down forearm
    # Lateral valgus deviation of forearm relative to humerus in XY plane
    h_ang = np.degrees(np.arctan2(-h_ax[0], -h_ax[1]))
    u_ang = np.degrees(np.arctan2(-u_ax[0], -u_ax[1]))
    res["elbow_carrying_angle_deg"] = float(u_ang - h_ang)
    # Check distal Radius is strictly lateral (-X on Right) of distal Ulna!
    rad_dist = rad_r[rad_r[:, 1] < np.percentile(rad_r[:, 1], 10)].mean(0)
    uln_dist = uln_r[uln_r[:, 1] < np.percentile(uln_r[:, 1], 10)].mean(0)
    res["right_distal_rad_lateral_to_ulna_mm"] = float((uln_dist[0] - rad_dist[0]) * 1000.0)

    # 10. Foot Plantar Tripod Flatness & Medial Arch Height
    res["foot_tripod_spread_mm"] = float(
        (max(cal_r[:, 1].min(), m1_r[:, 1].min(), m5_r[:, 1].min()) -
         min(cal_r[:, 1].min(), m1_r[:, 1].min(), m5_r[:, 1].min())) * 1000.0
    )

    # 11. Cranial Index & Mandibular Gonial Breadth
    cr_w = (hd[:, 0].max() - hd[:, 0].min()) * 1000.0
    cr_l = (hd[:, 2].max() - hd[:, 2].min()) * 1000.0
    res["cranial_index_pct"] = float(100.0 * cr_w / cr_l)
    res["jaw_width_mm"] = float((jaw[:, 0].max() - jaw[:, 0].min()) * 1000.0)
    res["sternum_len_mm"] = float((st[:, 1].max() - st[:, 1].min()) * 1000.0)

    return res


def main():
    raw, base, hdr, bones = load_bssm(Path("vault_staging/openskeleton/bs_osteology_ssm.bin"))
    rf = audit_sex(raw, base, hdr, bones, "Female 28y", 0.0)
    rm = audit_sex(raw, base, hdr, bones, "Male 28y", 1.0)

    checks = [
        ("Femur Neck-Shaft Angle (NSA)", "femur_nsa_deg", "deg", (120, 136), (122, 138)),
        ("Femur Bicondylar Valgus", "femur_bicondylar_valgus_deg", "deg", (7.0, 12.5), (5.0, 10.0)),
        ("Clinical Q-Angle", "q_angle_deg", "deg", (13.0, 20.0), (9.0, 16.0)),
        ("Mikulicz Mechanical Axis Dev.", "mikulicz_mad_mm", "mm", (0.0, 12.0), (0.0, 12.0)),
        ("Hip Acetabulum Concentricity", "hip_concentricity_err_mm", "mm", (0.0, 3.0), (0.0, 3.0)),
        ("Femoral Head Diameter", "femoral_head_diam_mm", "mm", (38.0, 46.0), (43.0, 52.0)),
        ("Lewinnek Pelvic Tilt (Standing)", "pelvic_lewinnek_tilt_deg", "deg", (-5.0, 5.0), (-5.0, 5.0)),
        ("Subpubic Angle", "subpubic_angle_deg", "deg", (82.0, 110.0), (52.0, 80.0)),
        ("Pelvic Obstetric Conjugate", "pelvic_obstetric_conjugate_mm", "mm", (105.0, 132.0), (92.0, 122.0)),
        ("Pelvic Transverse Inlet", "pelvic_transverse_inlet_mm", "mm", (120.0, 146.0), (108.0, 136.0)),
        ("Sagittal Balance (C7 SVA)", "sagittal_c7_sva_mm", "mm", (-35.0, 45.0), (-35.0, 45.0)),
        ("Clavicle Standing Elevation", "clavicle_elevation_deg", "deg", (2.0, 16.0), (2.0, 16.0)),
        ("Elbow Carrying Angle", "elbow_carrying_angle_deg", "deg", (10.0, 18.0), (6.0, 14.0)),
        ("Distal Radius Lateral to Ulna", "right_distal_rad_lateral_to_ulna_mm", "mm", (10.0, 35.0), (10.0, 38.0)),
        ("Foot 3-Point Tripod Spread", "foot_tripod_spread_mm", "mm", (0.0, 4.0), (0.0, 4.0)),
        ("Cranial Index (W/L %)", "cranial_index_pct", "%", (70.0, 85.0), (70.0, 85.0)),
        ("Mandible Breadth", "jaw_width_mm", "mm", (95.0, 120.0), (105.0, 135.0)),
        ("Sternum Length (Hyrtl)", "sternum_len_mm", "mm", (120.0, 150.0), (145.0, 180.0)),
    ]

    print("=" * 98)
    print(f"{'CLINICAL OSTEOLOGY METRIC':34s} | {'FEMALE 28y':12s} | {'MALE 28y':12s} | {'REF RANGE (F / M)':20s} | STATUS")
    print("=" * 98)
    n_pass, n_fail = 0, 0
    for title, key, unit, rng_f, rng_m in checks:
        vf, vm = rf[key], rm[key]
        ok_f = rng_f[0] <= vf <= rng_f[1]
        ok_m = rng_m[0] <= vm <= rng_m[1]
        st = "PASS" if (ok_f and ok_m) else ("WARN" if (ok_f or ok_m) else "FAIL")
        if st == "PASS":
            n_pass += 1
        else:
            n_fail += 1
        print(f"{title:34s} | {vf:8.1f} {unit:3s} | {vm:8.1f} {unit:3s} | [{rng_f[0]:.0f}..{rng_f[1]:.0f}] / [{rng_m[0]:.0f}..{rng_m[1]:.0f}] | {st}")
    print("=" * 98)
    print(f"QUANTITATIVE AUDIT SUMMARY: {n_pass}/{len(checks)} PASS, {n_fail} WARN/FAIL")
    print("\nSTRUCTURAL INVENTORY GAPS TO TRUE SOTA:")
    gaps = [
        "MISSING: 32 individual multi-cusp permanent teeth + tooth roots seated in CT maxillary/mandibular alveoli",
        "MISSING: 20 hyaline costal cartilages (Rib1..10 -> Sternum costal arch) — sternum currently floats anteriorly",
        "MISSING: 23 intervertebral fibrocartilage discs (C2/C3..L5/S1) + pubic symphysis fibrocartilage pad",
        "MISSING: Hyoid bone (in CT frame), Coccyx (Co1..Co4 articulated segments), 6 middle-ear ossicles",
        "MISSING: 22 semantically separable cranial bones (OpenSkeleton fuses neurocranium+viscerocranium into 1 mesh)",
        "MISSING: Endosteal inner cortical walls, medullary canals, cranial diploe, and paranasal sinuses",
        "MISSING: High-frequency osteology micro-geometry (true serrated sutures, sharp mental/infraorbital/nutrient foramina)",
    ]
    for g_txt in gaps:
        print("  - " + g_txt)


if __name__ == "__main__":
    main()
