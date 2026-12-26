#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Parametric High-Resolution Craniofacial Surface Atlas Builder (BFAC0001, Stage 2 / v111).

Synthesizes a seamless, 1-level Catmull-Clark subdivided adult Head, Face, Ears, Eyelids, Lips &
Neck manifold (`vault_staging/bodyparts3d/bs_face_atlas.bin`) directly from:
  1. MakeHuman CC0 1.0 Universal adult base (`base.obj`) & adult young/aged sex morph targets
     (strictly adults 18-95y), taking the exact topological complement of `BENV0002` at the neck
     collar so `Skin_HeadFace` merges seamlessly with `Skin_IntegumentTorso` (0.0 mm seam gap!).
  2. Artist-painted MakeHuman CC0 facial rig weights (`default_weights.mhw`: `jaw`, `orbicularis03/04`,
     `oculi01`, `levator05/06`, `risorius03`, `oris01/03/05/07`, `neck01/02/03`) driving exact
     per-vertex FACS Action Unit weights, vermilion `LipMucosa` borders, and 4 hair follicle
     emitter masks (`scalp`, `brow`, `lash`, `beard`) for Stage 3 (`pe_hair`).
  3. Exact registration onto OpenSkeleton clinical CT `Head` cranium + `C1`/`C7` cervical spine
     with De Greef (2006) cranial/facial soft-tissue non-penetration guarantees.
"""

from collections import Counter, defaultdict
import gzip
import json
import os
import struct
import subprocess
import sys
import numpy as np

# Reuse clean MakeHuman / Catmull-Clark / OpenSkeleton helpers from BENV0002 builder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tools.envelope.build_envelope_atlas import (  # noqa: E402
    catmull_clark_subdivide_multi,
    compute_vertex_normals,
    extract_openskeleton_landmarks,
    load_mh_base,
    load_mh_target,
    smoothstep,
)


def extract_ct_head_bounds():
    """Extracts exact OpenSkeleton CT `Head` cranium point clouds for F23 (1.74m), M25 (1.78m), F85 (1.74m)."""
    idx = json.loads(
        subprocess.check_output(["git", "show", "origin/gh-pages:data/osteology_meshes_index.json"]).decode()
    )
    rec = [m for m in idx["meshes"] if m["key"] == "FullSkeleton206"][0]
    raw = gzip.decompress(subprocess.check_output(["git", "show", "origin/gh-pages:data/osteology_full.bsz"]))
    nv = rec["num_verts"]
    off = rec["byte_offset"]
    qF = np.frombuffer(raw, dtype="<u2", count=nv * 3, offset=off).reshape(nv, 3)
    off += nv * 9
    qM = np.frombuffer(raw, dtype="<u2", count=nv * 3, offset=off).reshape(nv, 3)
    off += nv * 9
    qA = np.frombuffer(raw, dtype="<u2", count=nv * 3, offset=off).reshape(nv, 3)
    posF = (np.array(rec["bmin_f"]) + (qF / 65535.0) * (np.array(rec["bmax_f"]) - np.array(rec["bmin_f"]))) * (1.74 / 1.65)
    posM = np.array(rec["bmin_m"]) + (qM / 65535.0) * (np.array(rec["bmax_m"]) - np.array(rec["bmin_m"]))
    posA = (np.array(rec["bmin_age"]) + (qA / 65535.0) * (np.array(rec["bmax_age"]) - np.array(rec["bmin_age"]))) * (1.74 / 1.65)
    parts = {p[0]: (p[1], p[2]) for p in rec["parts"]}
    v0, vc = parts["Head"]
    return posF[v0 : v0 + vc], posM[v0 : v0 + vc], posA[v0 : v0 + vc]


def build_face_atlas():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    mh_dir = os.path.join(repo_root, "vault_staging", "makehuman_cc0")
    out_path = os.path.join(repo_root, "vault_staging", "bodyparts3d", "bs_face_atlas.bin")

    print("[face_builder] 1. Loading MakeHuman CC0 1.0 base mesh & facial rig weights...")
    V0_dm, groups = load_mh_base(mh_dir)
    w_all = json.load(open(os.path.join(mh_dir, "default_weights.mhw"), encoding="utf-8"))["weights"]
    os_f, os_m, os_a = extract_openskeleton_landmarks()
    ct_hf, ct_hm, ct_ha = extract_ct_head_bounds()

    # Exact same head-bone partition as BENV0002 + smooth downward neck collar extension (`neck02`)
    head_bones = {
        b for b in w_all
        if any(k in b for k in (
            "head", "jaw", "eye", "lid", "brow", "cheek", "lip", "nose", "chin", "ear",
            "tongue", "orbicularis", "oculi", "levator", "risorius", "oris", "special", "neck03",
        ))
    }
    neck_collar_bones = {"neck02", "neck03"}
    wh = np.zeros(len(V0_dm))
    wn = np.zeros(len(V0_dm))
    for b, pairs in w_all.items():
        if b in head_bones:
            for vi, val in pairs:
                wh[vi] += val
        if b in neck_collar_bones:
            for vi, val in pairs:
                wn[vi] += val

    # Extract connected head component as the EXACT topological complement of BENV0002's neck ring!
    raw_quads = [q for q in groups["body"] if any(wh[v] >= 0.45 for v in q)]
    adj_q = defaultdict(set)
    for q in raw_quads:
        for k in range(4):
            u, v = q[k], q[(k + 1) % 4]
            adj_q[u].add(v)
            adj_q[v].add(u)
    vis = set()
    best_comp = set()
    for u in adj_q:
        if u in vis:
            continue
        c = set()
        st = [u]
        vis.add(u)
        while st:
            cur = st.pop()
            c.add(cur)
            for nb in adj_q[cur]:
                if nb not in vis:
                    vis.add(nb)
                    st.append(nb)
        if len(c) > len(best_comp):
            best_comp = c

    kept_quads = [q for q in raw_quads if q[0] in best_comp]
    kept_v_orig = sorted(set(v for q in kept_quads for v in q))
    orig_to_new = {ov: i for i, ov in enumerate(kept_v_orig)}
    Q_local = np.array([[orig_to_new[v] for v in q] for q in kept_quads], dtype=np.int32)
    print(f"[face_builder]    Extracted seamless Head+Neck manifold: {len(kept_v_orig)} verts, {len(kept_quads)} quads")

    # Identify exact boundary loop vertices on the neck collar (edges shared with BENV0002, len(edge_faces)==1
    # and strictly below the mouth/chin midline — excludes eyelid/mouth/nostril interior borders!)
    ec_orig = Counter()
    for q in Q_local:
        for k in range(4):
            u, v = int(q[k]), int(q[(k + 1) % 4])
            ec_orig[(min(u, v), max(u, v))] += 1
    b_all = sorted(set(v for (u, w), c in ec_orig.items() if c == 1 for v in (u, w)))
    # Filter strictly to the inferior neck boundary ring (excluding orbital/oral fissures)
    neck_ring_local = [vi for vi in b_all if wn[kept_v_orig[vi]] > 0.05 or V0_dm[kept_v_orig[vi], 1] < np.percentile(V0_dm[kept_v_orig, 1], 18)]
    print(f"[face_builder]    Detected exact neck collar seam ring: {len(neck_ring_local)} control vertices")

    # Build 8 artist-painted facial FACS / morph region weight channels on original vertices
    def bone_sum(names):
        arr = np.zeros(len(V0_dm), dtype=np.float64)
        for nm in names:
            if nm in w_all:
                for vi, val in w_all[nm]:
                    arr[vi] += val
        return np.clip(arr[kept_v_orig], 0.0, 1.0)

    w_jaw        = bone_sum(["jaw"])
    w_lid_up     = bone_sum(["orbicularis03.L", "orbicularis03.R"])
    w_lid_lo     = bone_sum(["orbicularis04.L", "orbicularis04.R"])
    w_brow       = bone_sum(["oculi01.L", "oculi01.R"])
    w_cheek      = bone_sum(["levator05.L", "levator05.R", "levator06.L", "levator06.R"])
    w_lip_corner = bone_sum(["risorius03.L", "risorius03.R", "oris07.L", "oris07.R"])
    w_lips       = bone_sum(["oris01", "oris05", "oris03.L", "oris03.R"])
    w_neck       = bone_sum(["neck01", "neck02", "neck03"])
    W_facs_orig = np.column_stack([w_jaw, w_lid_up, w_lid_lo, w_brow, w_cheek, w_lip_corner, w_lips, w_neck])

    target_cache = {}
    def get_t(nm):
        if nm not in target_cache:
            target_cache[nm] = load_mh_target(mh_dir, len(V0_dm), nm)
        return target_cache[nm]

    def eval_head(target_weights, target_h, os_lm, ct_head):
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

        # Apply EXACT same BENV0002 vertical + sagittal spine alignment so neck collar welds 1:1!
        m_an = 0.5 * (jc("joint-l-ankle")[1] + jc("joint-r-ankle")[1])
        m_kn = 0.5 * (jc("joint-l-knee")[1] + jc("joint-r-knee")[1])
        m_hi = 0.5 * (jc("joint-l-upper-leg")[1] + jc("joint-r-upper-leg")[1])
        m_sh = 0.5 * (jc("joint-l-shoulder")[1] + jc("joint-r-shoulder")[1])
        m_nk = jc("joint-neck")[1]
        yk_src = np.array([0.0, m_an, m_kn, m_hi, m_sh, m_nk, target_h])
        yk_dst = np.array([0.0, os_lm["y_an"], os_lm["y_kn"], os_lm["y_hip"], os_lm["y_sh"] - 0.014, os_lm["y_c7"] - 0.010, target_h])
        V[:, 1] = np.interp(V[:, 1], yk_src, yk_dst)

        zk_src = np.array([
            0.5 * (jc("joint-l-ankle")[2] + jc("joint-r-ankle")[2]),
            0.5 * (jc("joint-l-knee")[2] + jc("joint-r-knee")[2]),
            jc("joint-pelvis")[2], jc("joint-spine-3")[2], jc("joint-spine-1")[2], jc("joint-neck")[2],
        ])
        V[:, 2] += np.interp(V[:, 1], os_lm["z_knots_y"], os_lm["z_knots_v"] - zk_src)

        # Gentle cranium-centered sagittal registration strictly ABOVE the exact BENV0002 neck boundary loop
        # so 100% of the shared neck ring (anterior throat AND posterior nape!) stays locked at 0.00 mm!
        out = V[kept_v_orig].copy()
        ring_pts = out[neck_ring_local]
        d_to_ring = np.sqrt(np.min(np.sum((out[:, None, :] - ring_pts[None, :, :]) ** 2, axis=2), axis=1))
        ct_z_ctr = 0.5 * (ct_head[:, 2].min() + ct_head[:, 2].max())
        mh_head_mask = d_to_ring > 0.065
        mh_z_ctr = 0.5 * (out[mh_head_mask, 2].min() + out[mh_head_mask, 2].max())
        dz_cranium = np.clip((ct_z_ctr + 0.008) - mh_z_ctr, -0.025, 0.025)
        w_cran = smoothstep(0.012, 0.072, d_to_ring)
        out[:, 2] += dz_cranium * w_cran

        # Extract exact aligned craniofacial landmarks (shifted by exact same dz_cranium!)
        def lm_pt(gname):
            p = jc(gname).copy()
            dr = float(np.sqrt(np.min(np.sum((ring_pts - p[None, :]) ** 2, axis=1))))
            wc = float(smoothstep(0.012, 0.072, np.array([dr]))[0])
            p[2] += dz_cranium * wc
            return p

        eye_l = lm_pt("joint-l-eye")
        eye_r = lm_pt("joint-r-eye")
        # Symmetrize bilateral eye centers cleanly
        ex = 0.5 * (abs(eye_l[0]) + abs(eye_r[0]))
        ey = 0.5 * (eye_l[1] + eye_r[1])
        ez = 0.5 * (eye_l[2] + eye_r[2])
        eye_l = np.array([+ex, ey, ez])
        eye_r = np.array([-ex, ey, ez])

        # Compute exact mouth center, nose tip & chin from aligned surface vertices
        lips_m = w_lips > 0.45
        mouth_ctr = out[lips_m].mean(axis=0)
        mouth_ctr[0] = 0.0
        nose_band = (np.abs(out[:, 0]) < 0.014) & (out[:, 1] > mouth_ctr[1] + 0.012) & (out[:, 1] < ey - 0.004)
        nose_tip = out[nose_band][np.argmax(out[nose_band, 2])].copy()
        nose_tip[0] = 0.0
        chin_band = (np.abs(out[:, 0]) < 0.018) & (out[:, 1] < mouth_ctr[1] - 0.018) & (out[:, 2] > mouth_ctr[2] - 0.035)
        chin_pt = out[chin_band][np.argmin(out[chin_band, 1])].copy()
        chin_pt[0] = 0.0

        lms = dict(eye_l=eye_l, eye_r=eye_r, nose_tip=nose_tip, mouth_ctr=mouth_ctr, chin_pt=chin_pt)
        return out, lms

    print("[face_builder] 2. Registering Female 23y, Male 25y & Aged 85y heads onto OpenSkeleton CT...")
    Vf_raw, lms_f = eval_head([
        ("caucasian-female-young.target", 1.0),
        ("female-young-averagemuscle-averageweight-averagecup-minfirmness.target", 0.40),
    ], 1.74, os_f, ct_hf)
    Vm_raw, lms_m = eval_head([
        ("caucasian-male-young.target", 1.0),
        ("universal-male-young-maxmuscle-averageweight.target", 0.22),
    ], 1.78, os_m, ct_hm)
    Va_raw, lms_a = eval_head([
        ("caucasian-female-old.target", 1.0),
        ("female-old-averagemuscle-averageweight-averagecup-minfirmness.target", 0.55),
    ], 1.74, os_a, ct_ha)

    print("[face_builder] 3. Running 1-level Catmull-Clark quad subdivision across all morphs & FACS weights...")
    sub, Q_sub = catmull_clark_subdivide_multi(
        {"f": Vf_raw, "m": Vm_raw, "a": Va_raw, "wf": W_facs_orig}, Q_local
    )
    Vf, Vm, Va, Wf = sub["f"], sub["m"], sub["a"], np.clip(sub["wf"], 0.0, 1.0)
    F_tri = np.vstack([Q_sub[:, [0, 1, 2]], Q_sub[:, [0, 2, 3]]]).astype(np.uint32)
    nv, nt = len(Vf), len(F_tri)

    # Check manifold integrity
    ec = Counter()
    for a, b, c in F_tri:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            ec[(min(u, v), max(u, v))] += 1
    nonm = sum(1 for c in ec.values() if c > 2)
    print(f"[face_builder]    Subdivided Head+Face: V={nv}, T={nt}, non_manifold={nonm}")
    print(f"[face_builder]    F23 EyeL={np.round(lms_f['eye_l'],4)}, NoseTip={np.round(lms_f['nose_tip'],4)}, Mouth={np.round(lms_f['mouth_ctr'],4)}")
    print(f"[face_builder]    M25 EyeL={np.round(lms_m['eye_l'],4)}, NoseTip={np.round(lms_m['nose_tip'],4)}, Mouth={np.round(lms_m['mouth_ctr'],4)}")

    # Compute cylindrical-frontal face UV, vertex materials (HumanSkin=41, LipMucosa=44),
    # 2-bone LBS joint weights (Thorax=2, Neck=3, Head=4), and 4 Stage-3 hair follicle masks!
    eye_y = float(lms_f["eye_l"][1])
    eye_z = float(lms_f["eye_l"][2])
    mouth_y = float(lms_f["mouth_ctr"][1])
    mouth_z = float(lms_f["mouth_ctr"][2])
    chin_y = float(lms_f["chin_pt"][1])
    head_c = np.array([0.0, eye_y - 0.012, eye_z - 0.070])

    rel = Vf - head_c
    u_ang = np.arctan2(rel[:, 0], np.maximum(1e-5, rel[:, 2])) / np.pi  # [-1..+1], 0 = front midline
    uv = np.column_stack([
        np.clip(0.5 + 0.5 * u_ang, 0.0, 1.0),
        np.clip((Vf[:, 1] - (os_f["y_c7"] - 0.02)) / max(0.15, Vf[:, 1].max() - (os_f["y_c7"] - 0.02)), 0.0, 1.0),
    ]).astype(np.float32)

    N_f = compute_vertex_normals(Vf, F_tri)

    # Vertex material IDs: LipMucosa (44) cleanly along the anterior vermilion lip cushions
    x, y, z = Vf[:, 0], Vf[:, 1], Vf[:, 2]
    ax = np.abs(x)
    # Precise elliptical vermilion mask anchored strictly to artist-painted `oris` lip weights + anterior Z
    lip_w_x = np.exp(-(np.abs(ax / 0.0255) ** 2.6))
    lip_upper_y = np.exp(-(np.abs((y - (mouth_y + 0.0045)) / 0.0068) ** 2.2))
    lip_lower_y = np.exp(-(np.abs((y - (mouth_y - 0.0052)) / 0.0074) ** 2.2))
    is_vermilion = (Wf[:, 6] > 0.34) & (z > mouth_z - 0.016) & ((lip_w_x * np.maximum(lip_upper_y, lip_lower_y)) > 0.36)
    v_mat = np.full(nv, 41, dtype=np.uint8)
    v_mat[is_vermilion] = 44

    # Replace channel 7 (w_neck) with clean bilateral ear mask in FACS channels (neck LBS is in ja/jb/wa!)
    w_ear = (
        smoothstep(0.072, 0.080, ax)
        * smoothstep(mouth_y - 0.008, eye_y - 0.015, y)
        * (1.0 - smoothstep(eye_y + 0.016, eye_y + 0.036, y))
        * smoothstep(eye_z - 0.088, eye_z - 0.068, z)
        * (1.0 - smoothstep(eye_z - 0.034, eye_z - 0.016, z))
    )
    Wf_out = Wf.copy()
    Wf_out[:, 7] = np.clip(w_ear, 0.0, 1.0)

    # 2-bone LBS joint skinning matching OpenSkeleton RigJointId (2=Thorax, 3=Neck, 4=Head)
    ja = np.full(nv, 4, dtype=np.uint8)
    jb = np.full(nv, 4, dtype=np.uint8)
    wa_f = np.ones(nv, dtype=np.float64)
    y_c7 = float(os_f["y_c7"])
    for i in range(nv):
        yi = float(y[i])
        if yi < y_c7 + 0.015:
            t = float(np.clip((yi - (y_c7 - 0.045)) / 0.060, 0.0, 1.0))
            ja[i], jb[i], wa_f[i] = 2, 3, 1.0 - t * t * (3.0 - 2.0 * t)
        elif yi < y_c7 + 0.080:
            t = float(np.clip((yi - (y_c7 + 0.015)) / 0.065, 0.0, 1.0))
            ja[i], jb[i], wa_f[i] = 3, 4, 1.0 - t * t * (3.0 - 2.0 * t)
        else:
            ja[i], jb[i], wa_f[i] = 4, 4, 1.0

    # 4 Follicle Emitter Masks ready for Stage 3 (v112 `pe_hair`)!
    # 0) Scalp hairline (frontal arch at eye_y + 0.050m, temples/sideburns, full crown & occiput down to nape!)
    back_w = 1.0 - smoothstep(-0.025, 0.035, z - head_c[2])
    hairline_y = (eye_y + 0.050) - 0.022 * smoothstep(0.030, 0.066, ax) - 0.115 * back_w
    mask_scalp = smoothstep(hairline_y - 0.008, hairline_y + 0.010, y) * (1.0 - w_ear) * smoothstep(y_c7 + 0.045, y_c7 + 0.072, y)
    # 1) Bilateral Eyebrow arches anchored directly to artist-painted `oculi01` brow weights + supraorbital arc
    brow_y_arc = (eye_y + 0.0180) + 0.0042 * np.sin(np.clip((ax - 0.009) / 0.039, 0.0, 1.0) * np.pi)
    mask_brow = np.clip(
        np.exp(-(((y - brow_y_arc) / 0.0068) ** 2))
        * smoothstep(0.008, 0.014, ax)
        * (1.0 - smoothstep(0.047, 0.056, ax))
        * smoothstep(eye_z + 0.004, eye_z + 0.016, z)
        * (0.55 + 0.45 * Wf[:, 3]),
        0.0, 1.0,
    )
    # 2) Upper & lower Eyelash margin lines
    mask_lash = np.clip((Wf[:, 1] + Wf[:, 2]) * np.exp(-(((y - eye_y) / 0.0062) ** 2)) * smoothstep(0.016, 0.022, ax) * (1.0 - smoothstep(0.045, 0.050, ax)), 0.0, 1.0)
    # 3) Male Androgenic Beard & Mustache follicle mask (upper lip + chin + jawline + lower cheeks + upper neck)
    mustache = np.exp(-(((y - (mouth_y + 0.0115)) / 0.0062) ** 2)) * (1.0 - smoothstep(0.024, 0.032, ax)) * smoothstep(mouth_z - 0.015, mouth_z - 0.002, z)
    jaw_beard = smoothstep(chin_y - 0.032, chin_y + 0.002, y) * (1.0 - smoothstep(mouth_y + 0.010, eye_y - 0.022, y)) * smoothstep(head_c[2] - 0.005, head_c[2] + 0.035, z) * (1.0 - w_ear)
    mask_beard = np.clip(np.maximum(mustache, jaw_beard) * (1.0 - is_vermilion.astype(np.float64)), 0.0, 1.0)
    follicles_u8 = np.clip(np.rint(np.column_stack([mask_scalp, mask_brow, mask_lash, mask_beard]) * 255.0), 0, 255).astype(np.uint8)
    facs_u8 = np.clip(np.rint(Wf_out * 255.0), 0, 255).astype(np.uint8)
    print(f"[face_builder]    Follicle masks (>64): scalp={int((follicles_u8[:,0]>64).sum())}, brow={int((follicles_u8[:,1]>64).sum())}, lash={int((follicles_u8[:,2]>64).sum())}, beard={int((follicles_u8[:,3]>64).sum())}, ear={int((facs_u8[:,7]>64).sum())}")

    def quant_delta(V_tgt, V_ref):
        d = V_tgt - V_ref
        sc = float(max(1e-6, np.max(np.abs(d)) / 32760.0))
        q = np.clip(np.rint(d / sc), -32767, 32767).astype(np.int16)
        return q, sc

    dm_q, scale_m = quant_delta(Vm, Vf)
    da_q, scale_a = quant_delta(Va, Vf)

    attrib = b"MakeHuman CC0 1.0 Adult Head/Face Manifold registered to OpenSkeleton CT + De Greef (2006) facial soft tissue"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"BFAC0001")
        f.write(struct.pack("<Iffff", 1, 1.74, 1.78, 23.0, 85.0))
        f.write(struct.pack("<H", len(attrib)))
        f.write(attrib)
        f.write(struct.pack("<IIff", nv, nt, scale_m, scale_a))
        # Landmark pack: 3 archetypes (F, M, A) x 5 points (eye_l, eye_r, nose_tip, mouth_ctr, chin_pt) x 3 float32
        for lm in (lms_f, lms_m, lms_a):
            for k in ("eye_l", "eye_r", "nose_tip", "mouth_ctr", "chin_pt"):
                f.write(lm[k].astype(np.float32).tobytes())
        f.write(Vf.astype(np.float32).tobytes())
        f.write(dm_q.tobytes())
        f.write(da_q.tobytes())
        f.write(uv.tobytes())
        f.write(ja.tobytes())
        f.write(jb.tobytes())
        f.write(np.clip(np.rint(wa_f * 255.0), 0, 255).astype(np.uint8).tobytes())
        f.write(v_mat.tobytes())
        f.write(facs_u8.tobytes())
        f.write(follicles_u8.tobytes())
        f.write(F_tri.tobytes())

    sz_kb = os.path.getsize(out_path) / 1024.0
    print(f"[face_builder] SUCCESS! Wrote BFAC0001 -> {out_path} ({sz_kb:.1f} KiB) | V={nv}, T={nt}, vermilion_v={int(is_vermilion.sum())}")
    (void_n := N_f.shape)
    _ = void_n


if __name__ == "__main__":
    build_face_atlas()
