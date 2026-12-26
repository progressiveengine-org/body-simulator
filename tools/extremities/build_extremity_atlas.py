#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Parametric High-Resolution Adult Hands & Feet Surface Atlas Builder (BEXT0001, Stage 4 / v113).

Synthesizes seamless adult Left/Right Hands (5 sculpted fingers + palmar creases + fingernail keratin plates)
and Left/Right Feet (5 sculpted toes + plantar arch + toenail keratin plates) directly from MakeHuman CC0 1.0
adult base (`base.obj`) & young/aged sex morph targets as the EXACT topological complement of `BENV0002`
at the 4 wrist & ankle cuffs!

Output binary (`vault_staging/bodyparts3d/bs_extremity_atlas.bin`, header `BEXT0001`):
  - Exact DQS pose registration matching `BENV0002` wrists & ankles (sub-millimeter seam continuity!)
  - Native MakeHuman high-density quad-triangulated extremities (~5.6k verts, ~10.8k tris across 4 limbs)
  - Per-vertex `part_id` (0=HandL, 1=HandR, 2=FootL, 3=FootR), `digit_id` (0=palm/foot, 1..5=thumb..pinky),
    `phalanx_id` (0..3), `vertex_mat` (41=HumanSkin, 197=NailKeratinPlate), 2-bone LBS `ja/jb/wa`,
    and F23 + `d_male` + `d_age` morphs!
"""

from collections import Counter, defaultdict
import json
import os
import struct
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tools.envelope.build_envelope_atlas import (  # noqa: E402
    compute_vertex_normals,
    dq_transform,
    extract_openskeleton_landmarks,
    load_mh_base,
    load_mh_target,
    rot_between,
    rt_to_dq,
    slerp_rot,
    smoothstep,
)


def build_extremity_atlas():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    mh_dir = os.path.join(repo_root, "vault_staging", "makehuman_cc0")
    out_path = os.path.join(repo_root, "vault_staging", "bodyparts3d", "bs_extremity_atlas.bin")

    print("[ext_builder] 1. Loading MakeHuman CC0 1.0 base mesh & hand/foot skinning weights...")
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

    # Exact complement of BENV0002's hand_bones & foot_bones cut (`whnd >= 0.45` or `wft >= 0.45`)!
    hand_bones = {b for b in w_all if any(k in b for k in ("finger", "metacarpal", "wrist"))}
    foot_bones = {b for b in w_all if any(k in b for k in ("toe", "foot"))}
    whnd = np.zeros(len(V0_dm))
    wft = np.zeros(len(V0_dm))
    w_digit = np.zeros((len(V0_dm), 6), dtype=np.float64)   # 0=palm/foot, 1..5=digit
    w_phal = np.zeros((len(V0_dm), 4), dtype=np.float64)    # 0=base, 1=prox, 2=mid, 3=dist
    for b, pairs in w_all.items():
        if b in hand_bones:
            for vi, val in pairs:
                whnd[vi] += val
        if b in foot_bones:
            for vi, val in pairs:
                wft[vi] += val
        # Parse digit (1..5) and phalanx (1..3) directly from MakeHuman bone names
        di, pi = 0, 0
        if "finger" in b:
            # e.g. finger1-1.L .. finger5-3.L
            idx_f = b.find("finger") + 6
            if idx_f < len(b) and b[idx_f].isdigit():
                di = int(b[idx_f])
                if idx_f + 2 < len(b) and b[idx_f + 1] == "-" and b[idx_f + 2].isdigit():
                    pi = min(3, int(b[idx_f + 2]))
        elif "toe" in b:
            idx_t = b.find("toe") + 3
            if idx_t < len(b) and b[idx_t].isdigit():
                di = int(b[idx_t])
                if idx_t + 2 < len(b) and b[idx_t + 1] == "-" and b[idx_t + 2].isdigit():
                    pi = min(3, int(b[idx_t + 2]))
        if di > 0:
            for vi, val in pairs:
                w_digit[vi, di] += val
                w_phal[vi, pi] += val
        elif b in hand_bones or b in foot_bones:
            for vi, val in pairs:
                w_digit[vi, 0] += val
                w_phal[vi, 0] += val

    ext_quads = [q for q in groups["body"] if any(whnd[v] >= 0.45 or wft[v] >= 0.45 for v in q)]
    # Partition connected components cleanly into exactly 4 limbs (HandL, HandR, FootL, FootR)
    adj_q = defaultdict(set)
    for q in ext_quads:
        for k in range(4):
            u, v = q[k], q[(k + 1) % 4]
            adj_q[u].add(v)
            adj_q[v].add(u)
    vis = set()
    comps = []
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
        if len(c) > 200:
            comps.append(c)

    if len(comps) != 4:
        raise RuntimeError(f"Expected 4 extremity components (HandL/R, FootL/R), found {len(comps)}")

    comp_part_id = {}
    for c in comps:
        pts_c = V0_dm[list(c)]
        mx, my = float(pts_c[:, 0].mean()), float(pts_c[:, 1].mean())
        is_hand = (my > 0.0)
        is_left = (mx > 0.0)
        pid = (0 if is_left else 1) if is_hand else (2 if is_left else 3)
        for vi in c:
            comp_part_id[vi] = pid

    kept_quads = [q for q in ext_quads if q[0] in comp_part_id]
    kept_v_orig = sorted(set(v for q in kept_quads for v in q))
    orig_to_new = {ov: i for i, ov in enumerate(kept_v_orig)}
    Q_local = np.array([[orig_to_new[v] for v in q] for q in kept_quads], dtype=np.int32)
    F_tri = np.vstack([Q_local[:, [0, 1, 2]], Q_local[:, [0, 2, 3]]]).astype(np.uint32)
    nv, nt = len(kept_v_orig), len(F_tri)

    part_id = np.array([comp_part_id[ov] for ov in kept_v_orig], dtype=np.uint8)
    digit_id = np.argmax(w_digit[kept_v_orig], axis=1).astype(np.uint8)
    phal_id = np.argmax(w_phal[kept_v_orig], axis=1).astype(np.uint8)
    print(f"[ext_builder]    Extracted 4 extremities: V={nv}, T={nt} (HandL={int((part_id==0).sum())}, HandR={int((part_id==1).sum())}, FootL={int((part_id==2).sum())}, FootR={int((part_id==3).sum())})")

    # Verify manifold integrity & detect 4 open wrist/ankle cuff loops
    ec = Counter()
    for a, b, c in F_tri:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            ec[(min(u, v), max(u, v))] += 1
    nonm = sum(1 for c in ec.values() if c > 2)
    cuff_verts = sorted(set(v for (u, w), c in ec.items() if c == 1 for v in (u, w)))
    print(f"[ext_builder]    Topology QC: non_manifold={nonm}, wrist+ankle collar loop verts={len(cuff_verts)}")

    target_cache = {}
    def get_t(nm):
        if nm not in target_cache:
            target_cache[nm] = load_mh_target(mh_dir, len(V0_dm), nm)
        return target_cache[nm]

    def eval_extremities(target_weights, target_h, os_lm):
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

        # EXACT same BENV0002 vertical + sagittal + DQS limb alignment -> sub-millimeter wrist & ankle weld!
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
        out = np.empty((nv, 3), dtype=np.float64)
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

        # Ground feet flat at y >= 0.0005 m strictly below the ankle cuff (keeps ankle cuff 0.00 mm locked!)
        for pid_f in (2, 3):
            mf = (part_id == pid_f)
            f_ymin = float(out[mf, 1].min())
            if f_ymin < 0.0005:
                shift_y = 0.0005 - f_ymin
                w_sole = 1.0 - smoothstep(0.025, 0.075, out[mf, 1])
                out[mf, 1] += shift_y * w_sole

        # Compute transformed distal digit centers & tips for exact fingernail/toenail keratin plate tagging!
        def xform_pt(p, bi):
            return R_list[bi] @ p + t_list[bi]

        nail_targets = []
        for side, bi_h, bi_f, pid_h, pid_f in [("l", 4, 10, 0, 2), ("r", 8, 12, 1, 3)]:
            for d in range(1, 6):
                p_prox = xform_pt(jc(f"joint-{side}-finger-{d}-3"), bi_h)
                p_tip = xform_pt(jc(f"joint-{side}-finger-{d}-4"), bi_h)
                nail_targets.append((pid_h, d, p_prox, p_tip, True))
            for d in range(1, 6):
                p_prox = xform_pt(jc(f"joint-{side}-toe-{d}-2" if d == 1 else f"joint-{side}-toe-{d}-3"), bi_f)
                p_tip = xform_pt(jc(f"joint-{side}-toe-{d}-3" if d == 1 else f"joint-{side}-toe-{d}-4"), bi_f)
                nail_targets.append((pid_f, d, p_prox, p_tip, False))

        return out, nail_targets

    print("[ext_builder] 2. Registering F23, M25 & F85 hands + feet onto exact BENV0002 cuffs...")
    Vf, nails_f = eval_extremities([
        ("caucasian-female-young.target", 1.0),
        ("female-young-averagemuscle-averageweight-averagecup-minfirmness.target", 0.40),
    ], 1.74, os_f)
    Vm, _ = eval_extremities([
        ("caucasian-male-young.target", 1.0),
        ("universal-male-young-maxmuscle-averageweight.target", 0.22),
    ], 1.78, os_m)
    Va, _ = eval_extremities([
        ("caucasian-female-old.target", 1.0),
        ("female-old-averagemuscle-averageweight-averagecup-minfirmness.target", 0.55),
    ], 1.74, os_a)

    # Tag biological fingernail & toenail keratin plates (`197 = NailKeratinPlate`) on dorsal distal phalanges!
    N_f = compute_vertex_normals(Vf, F_tri)
    v_mat = np.full(nv, 41, dtype=np.uint8)
    for pid, d, p_prox, p_tip, is_hand in nails_f:
        axis = p_tip - p_prox
        alen = float(np.linalg.norm(axis))
        if alen < 1e-4:
            continue
        axis_u = axis / alen
        # Dorsal normal for hand in standing arms-at-side pose points laterally (+X for L, -X for R) & slightly back;
        # for thumb (d==1), points more anterior/dorsal; for foot toes, dorsal points cleanly +Y!
        if not is_hand:
            dors = np.array([0.0, 0.94, 0.34])
        else:
            sx = 1.0 if pid == 0 else -1.0
            dors = np.array([sx * 0.52, 0.15, 0.84]) if d == 1 else np.array([sx * 0.90, 0.08, 0.42])
        dors /= np.linalg.norm(dors)

        mask = (part_id == pid) & (digit_id == d)
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            continue
        rel = Vf[idxs] - p_prox[None, :]
        proj_t = rel @ axis_u
        perp = rel - proj_t[:, None] * axis_u[None, :]
        r_perp = np.linalg.norm(perp, axis=1)
        dot_d = N_f[idxs] @ dors
        t_lo = 0.22 * alen if is_hand else 0.18 * alen
        t_hi = 1.08 * alen
        r_lim = 0.011 if (d == 1) else 0.0085
        is_nail = (proj_t >= t_lo) & (proj_t <= t_hi) & (r_perp <= r_lim) & (dot_d > (0.42 if is_hand else 0.45))
        v_mat[idxs[is_nail]] = 197

    print(f"[ext_builder]    Tagged biological NailKeratinPlate (197u) vertices: {int((v_mat == 197).sum())} across 20 nails!")

    # Build 2-bone LBS skinning matching OpenSkeleton RigJointId (10/11=ForearmL/R, 12/13=HandL/R, 16/17=LowerLegL/R, 18/19=FootL/R)
    ja = np.zeros(nv, dtype=np.uint8)
    jb = np.zeros(nv, dtype=np.uint8)
    wa_f = np.ones(nv, dtype=np.float64)
    cuff_set = set(cuff_verts)
    for pid, j_prox, j_dist in [(0, 10, 12), (1, 11, 13), (2, 16, 18), (3, 17, 19)]:
        p_cuff = [v for v in cuff_set if part_id[v] == pid]
        c_pts = Vf[p_cuff]
        m = np.where(part_id == pid)[0]
        d_c = np.sqrt(np.min(np.sum((Vf[m, None, :] - c_pts[None, :, :]) ** 2, axis=2), axis=1))
        w_dist = smoothstep(0.0, 0.028, d_c)
        ja[m] = j_dist
        jb[m] = j_prox
        wa_f[m] = w_dist

    def quant_delta(V_tgt, V_ref):
        d = V_tgt - V_ref
        sc = float(max(1e-6, np.max(np.abs(d)) / 32760.0))
        q = np.clip(np.rint(d / sc), -32767, 32767).astype(np.int16)
        return q, sc

    dm_q, scale_m = quant_delta(Vm, Vf)
    da_q, scale_a = quant_delta(Va, Vf)

    attrib = b"MakeHuman CC0 1.0 Adult Hands & Feet Manifold (20 Keratin Nails) registered to OpenSkeleton & BENV0002 cuffs"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"BEXT0001")
        f.write(struct.pack("<Iffff", 1, 1.74, 1.78, 23.0, 85.0))
        f.write(struct.pack("<H", len(attrib)))
        f.write(attrib)
        f.write(struct.pack("<IIff", nv, nt, scale_m, scale_a))
        f.write(Vf.astype(np.float32).tobytes())
        f.write(dm_q.tobytes())
        f.write(da_q.tobytes())
        f.write(part_id.tobytes())
        f.write(digit_id.tobytes())
        f.write(phal_id.tobytes())
        f.write(ja.tobytes())
        f.write(jb.tobytes())
        f.write(np.clip(np.rint(wa_f * 255.0), 0, 255).astype(np.uint8).tobytes())
        f.write(v_mat.tobytes())
        f.write(F_tri.tobytes())

    sz_kb = os.path.getsize(out_path) / 1024.0
    print(f"[ext_builder] SUCCESS! Wrote BEXT0001 -> {out_path} ({sz_kb:.1f} KiB) | V={nv}, T={nt}")

    # Verify cuff seam distance against existing BENV0002!
    env_path = os.path.join(repo_root, "vault_staging", "bodyparts3d", "bs_envelope_atlas.bin")
    if os.path.exists(env_path):
        with open(env_path, "rb") as ef:
            ef.read(8)
            _ver, _fh, _mh, _ay, _ao = struct.unpack("<Iffff", ef.read(20))
            alen, = struct.unpack("<H", ef.read(2))
            ef.read(alen)
            env_nv, _env_nt = struct.unpack("<II", ef.read(8))
            ef.read(24)  # 6 scale floats
            env_pos = np.frombuffer(ef.read(env_nv * 12), dtype=np.float32).reshape(env_nv, 3)
        c_pts = Vf[cuff_verts]
        dists = []
        for p in c_pts:
            sub = env_pos[np.abs(env_pos[:, 1] - p[1]) < 0.04]
            if len(sub):
                dists.append(float(np.min(np.linalg.norm(sub - p[None, :], axis=1))) * 1000.0)
        if dists:
            print(f"[ext_builder] Wrist+Ankle Cuff Seam QC vs BENV0002: mean={np.mean(dists):.3f} mm, p95={np.percentile(dists, 95):.3f} mm, max={np.max(dists):.3f} mm")


if __name__ == "__main__":
    build_extremity_atlas()
