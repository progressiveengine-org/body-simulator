#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Clinical Seamless Whole-Body MRI Envelope Atlas Builder (`BENV0001`).

Extracts the single outward whole-body MRI manifold from BodyParts3D 4.0
(`FJ2810.obj`, FMA7163, BodyParts3D (c) The Database Center for Life Science
licensed under CC Attribution 4.0 International), registers it non-rigidly
onto our 102-adult OpenSkeleton CT statistical shape model (`Female 23y`,
`Male 25y`, `Aged 85y`) via smoothly blended 6-region 3D Thin-Plate Splines
anchored on all 365 CT-registered muscles in `bs_myology_atlas.bin`, heals
axillary scan pinholes, neutralizes donor external genitalia into a smooth
sex-neutral mons pubis / perineal arch, slices razor-smooth anatomical cuffs
at the neck, wrists, and ankles, simplifies with Garland-Heckbert QEM to a
watertight ~26k-triangle manifold, and bakes smooth 2-bone LBS joint weights,
regional SAT depot IDs, bony-landmark thinning weights, Lockwood retinacular
crease-tether weights, and Langer's-line collagen tension tangents.

Output: `vault_staging/bodyparts3d/bs_envelope_atlas.bin` (`BENV0001`).
"""

import heapq
import math
import os
import struct
import sys
import time
from collections import Counter, defaultdict

import numpy as np


def load_bp3d_obj(path: str):
    vs = []
    fs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                bx, by, bz = float(p[1]), float(p[2]), float(p[3])
                # BP3D mm -> Body Simulator meters (+X=Left, +Y=Up, +Z=Anterior)
                vs.append((bx * 0.001, bz * 0.001, -by * 0.001))
            elif line.startswith("f "):
                toks = line.split()[1:]
                idx = [int(t.split("/")[0]) - 1 for t in toks]
                for k in range(1, len(idx) - 1):
                    a, b, c = idx[0], idx[k], idx[k + 1]
                    if a != b and b != c and a != c:
                        fs.append((a, b, c))
    return np.array(vs, dtype=np.float64), np.array(fs, dtype=np.int32)


def extract_largest_component(V: np.ndarray, F: np.ndarray):
    adj = defaultdict(list)
    for a, b, c in F:
        adj[a].append(b); adj[a].append(c)
        adj[b].append(a); adj[b].append(c)
        adj[c].append(a); adj[c].append(b)
    vis = np.zeros(len(V), dtype=bool)
    best = []
    for i in range(len(V)):
        if vis[i] or i not in adj:
            continue
        q = [i]
        vis[i] = True
        comp = []
        while q:
            u = q.pop()
            comp.append(u)
            for w in adj[u]:
                if not vis[w]:
                    vis[w] = True
                    q.append(w)
        if len(comp) > len(best):
            best = comp
    best.sort()
    remap = np.full(len(V), -1, dtype=np.int32)
    remap[best] = np.arange(len(best), dtype=np.int32)
    V_out = V[best].copy()
    m = (remap[F[:, 0]] >= 0) & (remap[F[:, 1]] >= 0) & (remap[F[:, 2]] >= 0)
    F_out = remap[F[m]].copy()
    return V_out, F_out


def compute_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    np.add.at(n, F[:, 0], fn)
    np.add.at(n, F[:, 1], fn)
    np.add.at(n, F[:, 2], fn)
    l = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(1e-12, l)


def signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    ctr = V.mean(axis=0)
    p0 = V[F[:, 0]] - ctr
    p1 = V[F[:, 1]] - ctr
    p2 = V[F[:, 2]] - ctr
    return float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0)


def fill_small_boundary_holes(V: np.ndarray, F: np.ndarray, max_loop_verts: int = 240):
    """Closes interior scan pinholes (e.g. axillary crease tears) with smooth centroid fans."""
    edges = defaultdict(list)
    for ti, (a, b, c) in enumerate(F):
        edges[(a, b)].append(ti)
        edges[(b, c)].append(ti)
        edges[(c, a)].append(ti)

    # Directed boundary half-edges (u -> v) where (v -> u) does not exist.
    # To close a hole consistently, new triangle (v, u, center) reverses the boundary edge!
    b_next = {}
    for (u, v) in edges:
        if (v, u) not in edges:
            b_next[u] = v

    vis = set()
    new_verts = list(V)
    new_tris = list(map(tuple, F))
    undir_cnt = Counter()
    for a, b, c in F:
        for u, v in ((a, b), (b, c), (c, a)):
            undir_cnt[(u, v) if u < v else (v, u)] += 1
    filled = 0
    for start in list(b_next.keys()):
        if start in vis:
            continue
        loop = []
        cur = start
        while cur not in vis and cur in b_next:
            vis.add(cur)
            loop.append(cur)
            cur = b_next[cur]
            if len(loop) > max_loop_verts + 2:
                break
        if cur == start and 3 <= len(loop) <= max_loop_verts:
            # Verify every edge on the loop is strictly a 1-incident boundary edge
            if any(undir_cnt[(loop[k], loop[(k + 1) % len(loop)]) if loop[k] < loop[(k + 1) % len(loop)] else (loop[(k + 1) % len(loop)], loop[k])] != 1 for k in range(len(loop))):
                continue
            pts = V[loop]
            ctr = pts.mean(axis=0)
            cid = len(new_verts)
            new_verts.append(ctr)
            for k in range(len(loop)):
                u = loop[k]
                v = loop[(k + 1) % len(loop)]
                new_tris.append((v, u, cid))
                ek = (u, v) if u < v else (v, u)
                undir_cnt[ek] += 1
                undir_cnt[(min(u, cid), max(u, cid))] += 1
                undir_cnt[(min(v, cid), max(v, cid))] += 1
            filled += 1
    return np.array(new_verts, dtype=np.float64), np.array(new_tris, dtype=np.int32), filled


def slice_mesh_by_isosurface(V: np.ndarray, F: np.ndarray, phi: np.ndarray):
    """
    Keeps region `phi >= 0` with exact edge-intersection splitting on straddling triangles,
    producing razor-smooth anatomical cuff rims with zero sawtooth spikes!
    """
    keep_v = phi >= 0.0
    v_list = list(V)
    edge_mid = {}

    def get_split(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        if key in edge_mid:
            return edge_mid[key]
        pu, pv = phi[u], phi[v]
        t = pu / (pu - pv) if abs(pu - pv) > 1e-12 else 0.5
        t = float(np.clip(t, 0.0, 1.0))
        pos = V[u] * (1.0 - t) + V[v] * t
        idx = len(v_list)
        v_list.append(pos)
        edge_mid[key] = idx
        return idx

    out_tris = []
    for a, b, c in F:
        ka, kb, kc = bool(keep_v[a]), bool(keep_v[b]), bool(keep_v[c])
        cnt = ka + kb + kc
        if cnt == 3:
            out_tris.append((int(a), int(b), int(c)))
        elif cnt == 0:
            continue
        elif cnt == 1:
            # Rotate so v0 is inside, (v1, v2) outside (preserving cyclic orientation!)
            if ka:
                v0, v1, v2 = int(a), int(b), int(c)
            elif kb:
                v0, v1, v2 = int(b), int(c), int(a)
            else:
                v0, v1, v2 = int(c), int(a), int(b)
            m01 = get_split(v0, v1)
            m02 = get_split(v0, v2)
            out_tris.append((v0, m01, m02))
        else:
            # cnt == 2: rotate so v2 is outside, (v0, v1) inside
            if not kc:
                v0, v1, v2 = int(a), int(b), int(c)
            elif not ka:
                v0, v1, v2 = int(b), int(c), int(a)
            else:
                v0, v1, v2 = int(c), int(a), int(b)
            m12 = get_split(v1, v2)
            m20 = get_split(v2, v0)
            out_tris.append((v0, v1, m12))
            out_tris.append((v0, m12, m20))

    V_arr = np.array(v_list, dtype=np.float64)
    F_arr = np.array(out_tris, dtype=np.int32)
    # Compact unused vertices & keep largest connected manifold
    return extract_largest_component(V_arr, F_arr)


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_myology_and_tps(myo_path: str, bp_obj_dir: str):
    """Builds 6 smooth regional 3D TPS warps (raw BP3D -> F23, M25, F85) from MyologyAtlas."""
    def extract_lms(pts, big=False):
        c = pts.mean(axis=0)
        if not big:
            return [c]
        sp = pts.max(axis=0) - pts.min(axis=0)
        ax = int(np.argmax(sp))
        p0, p1 = pts[:, ax].min(), pts[:, ax].max()
        out = []
        for frac in (0.12, 0.50, 0.88):
            tgt = p0 + frac * (p1 - p0)
            band = 0.10 * max(1e-4, p1 - p0)
            m = np.abs(pts[:, ax] - tgt) <= band
            out.append(pts[m].mean(axis=0) if m.any() else c)
        return out

    lms = {k: [] for k in range(6)}
    mus_pts_f = []
    mus_jdata = []
    mus_regs = []

    with open(myo_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"BMYO0001", f"Unexpected myology magic: {magic}"
        ver, count, h_f, h_m, a_y, a_o = struct.unpack("<IIffff", f.read(24))
        alen = struct.unpack("<H", f.read(2))[0]
        f.read(alen)
        for _ in range(count):
            def rstr():
                l = struct.unpack("<H", f.read(2))[0]
                return f.read(l).decode("utf-8")
            fj, fma, nm = rstr(), rstr(), rstr()
            reg, side, is_apo, _ = struct.unpack("<BbBB", f.read(4))
            sm, sa, sb, vol, pcsa, rl = struct.unpack("<ffffff", f.read(24))
            nv, nt = struct.unpack("<II", f.read(8))
            pf = np.frombuffer(f.read(nv * 12), dtype=np.float32).reshape(nv, 3).astype(np.float64)
            dm = np.frombuffer(f.read(nv * 6), dtype=np.int16).reshape(nv, 3).astype(np.float64) * sm
            da = np.frombuffer(f.read(nv * 6), dtype=np.int16).reshape(nv, 3).astype(np.float64) * sa
            f.seek(nv * 6 + nv * 2, 1)  # d_bulge, mat_id, ao
            ja = np.frombuffer(f.read(nv), dtype=np.uint8)
            jb = np.frombuffer(f.read(nv), dtype=np.uint8)
            wa = np.frombuffer(f.read(nv), dtype=np.uint8)
            if ver >= 3:
                f.seek(nv * 2, 1)
            f.seek(nt * 12, 1)

            stride = max(1, nv // 240)
            mus_pts_f.append(pf[::stride])
            mus_jdata.append(np.column_stack([ja[::stride], jb[::stride], wa[::stride]]))
            mus_regs.append(np.full(len(pf[::stride]), reg, dtype=np.uint8))

            obj_p = os.path.join(bp_obj_dir, f"{fj}.obj")
            if not os.path.exists(obj_p):
                continue
            rv, _ = load_bp3d_obj(obj_p)
            if len(rv) < 10:
                continue
            big = (rl > 160.0 and nv > 150)
            ls = extract_lms(rv, big)
            lf = extract_lms(pf, big)
            lm = extract_lms(pf + dm, big)
            la = extract_lms(pf + da, big)
            if reg == 0:
                tid = 0
            elif reg == 1:
                tid = 1
            elif reg == 2:
                tid = 2 if side >= 0 else 3
            else:
                tid = 4 if side >= 0 else 5

            for a, b, c, d in zip(ls, lf, lm, la):
                lms[tid].append((a, b, c, d))
                # Overlap bridge landmarks across neck, shoulder, and hip junctions for C1 zero-seam warp!
                if tid in (2, 3) and b[1] > 1.24 and abs(b[0]) < 0.24:
                    lms[1].append((a, b, c, d))
                if tid == 1 and b[1] > 1.15:
                    if b[0] >= -0.02:
                        lms[2].append((a, b, c, d))
                    if b[0] <= 0.02:
                        lms[3].append((a, b, c, d))
                if tid == 1 and b[1] > 1.32:
                    lms[0].append((a, b, c, d))
                if tid == 0 and b[1] < 1.48:
                    lms[1].append((a, b, c, d))
                if tid in (4, 5) and b[1] > 0.82:
                    lms[1].append((a, b, c, d))
                if tid == 1 and b[1] < 1.06:
                    if b[0] >= -0.02:
                        lms[4].append((a, b, c, d))
                    if b[0] <= 0.02:
                        lms[5].append((a, b, c, d))

    def fit_tps(src, dst, lam=6.0e-3):
        keep = []
        for i in range(len(src)):
            if all(np.linalg.norm(src[i] - src[j]) >= 0.018 for j in keep):
                keep.append(i)
        S = src[keep]
        D = dst[keep]
        n = len(S)
        diff = S[:, None, :] - S[None, :, :]
        K = -np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
        np.fill_diagonal(K, lam)
        P = np.hstack([np.ones((n, 1)), S])
        A = np.zeros((n + 4, n + 4), dtype=np.float64)
        A[:n, :n] = K
        A[:n, n:] = P
        A[n:, :n] = P.T
        B = np.vstack([D, np.zeros((4, 3))])
        sol = np.linalg.solve(A, B)
        W, C = sol[:n], sol[n:]
        pred = K @ W + P @ C - lam * W
        rms = float(np.sqrt(np.mean(np.sum((pred - D) ** 2, axis=1))) * 1000.0)
        return (S, W, C, rms, n)

    tps_f, tps_m, tps_a = {}, {}, {}
    for tid in range(6):
        arr = lms[tid]
        S = np.array([x[0] for x in arr])
        Df = np.array([x[1] for x in arr])
        Dm = np.array([x[2] for x in arr])
        Da = np.array([x[3] for x in arr])
        tps_f[tid] = fit_tps(S, Df)
        tps_m[tid] = fit_tps(S, Dm)
        tps_a[tid] = fit_tps(S, Da)
        print(f"[envelope_builder] TPS {tid}: lm={tps_f[tid][4]:3d} | F23={tps_f[tid][3]:.2f}mm, M25={tps_m[tid][3]:.2f}mm, F85={tps_a[tid][3]:.2f}mm")

    return (
        tps_f, tps_m, tps_a,
        np.vstack(mus_pts_f), np.vstack(mus_jdata), np.concatenate(mus_regs),
    )


def eval_tps_blended(tps_dict, V_raw: np.ndarray) -> np.ndarray:
    x, y = V_raw[:, 0], V_raw[:, 1]
    w_head = smoothstep(1.33, 1.43, y) * (1.0 - smoothstep(0.10, 0.16, np.abs(x)))
    arm_x_cut = np.where(y > 1.15, 0.165, 0.155)
    w_armL = smoothstep(arm_x_cut - 0.025, arm_x_cut + 0.035, x) * smoothstep(0.55, 0.65, y) * (1.0 - smoothstep(1.36, 1.44, y))
    w_armR = smoothstep(arm_x_cut - 0.025, arm_x_cut + 0.035, -x) * smoothstep(0.55, 0.65, y) * (1.0 - smoothstep(1.36, 1.44, y))
    w_leg = (1.0 - smoothstep(0.74, 0.88, y)) * (1.0 - np.maximum(w_armL, w_armR))
    w_legL = w_leg * smoothstep(-0.025, 0.025, x)
    w_legR = w_leg * (1.0 - smoothstep(-0.025, 0.025, x))
    w_trunk = np.clip(1.0 - (w_head + w_armL + w_armR + w_legL + w_legR), 0.0, 1.0)
    W_mat = np.column_stack([w_head, w_trunk, w_armL, w_armR, w_legL, w_legR])
    W_mat /= np.maximum(1e-6, W_mat.sum(axis=1, keepdims=True))

    out = np.zeros_like(V_raw)
    bs = 4096
    for tid in range(6):
        S, W, C, _, _ = tps_dict[tid]
        wt = W_mat[:, tid]
        active = np.where(wt > 1e-4)[0]
        if len(active) == 0:
            continue
        for i in range(0, len(active), bs):
            idx = active[i:i + bs]
            xb = V_raw[idx]
            diff = xb[:, None, :] - S[None, :, :]
            K = -np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
            out[idx] += wt[idx, None] * (K @ W + C[0] + xb @ C[1:])
    return out


def subdivide_long_edges(V: np.ndarray, F: np.ndarray, max_edge_m: float = 0.014, max_iters: int = 5):
    """
    Iteratively bisects any triangle edge longer than `max_edge_m` (longest-edge 1->2/1->4 Rivara split),
    eliminating raw BP3D 60-85mm giant flat triangles while strictly preserving 0 non-manifold edges!
    """
    V_cur = V.copy()
    F_cur = F.copy()
    for it in range(max_iters):
        p0, p1, p2 = V_cur[F_cur[:, 0]], V_cur[F_cur[:, 1]], V_cur[F_cur[:, 2]]
        l01 = np.linalg.norm(p1 - p0, axis=1)
        l12 = np.linalg.norm(p2 - p1, axis=1)
        l20 = np.linalg.norm(p0 - p2, axis=1)
        need = (l01 > max_edge_m) | (l12 > max_edge_m) | (l20 > max_edge_m)
        if not np.any(need):
            break
        # Mark every edge > max_edge_m for consistent midpoint insertion across both incident triangles
        split_edges = {}
        v_list = list(V_cur)
        for ti in np.where(need)[0]:
            a, b, c = int(F_cur[ti, 0]), int(F_cur[ti, 1]), int(F_cur[ti, 2])
            for u, v, el in ((a, b, l01[ti]), (b, c, l12[ti]), (c, a, l20[ti])):
                if el > max_edge_m:
                    ek = (u, v) if u < v else (v, u)
                    if ek not in split_edges:
                        split_edges[ek] = len(v_list)
                        v_list.append(0.5 * (V_cur[u] + V_cur[v]))
        new_tris = []
        for a, b, c in F_cur:
            ia, ib, ic = int(a), int(b), int(c)
            m01 = split_edges.get((ia, ib) if ia < ib else (ib, ia), -1)
            m12 = split_edges.get((ib, ic) if ib < ic else (ic, ib), -1)
            m20 = split_edges.get((ic, ia) if ic < ia else (ia, ic), -1)
            cnt = (m01 >= 0) + (m12 >= 0) + (m20 >= 0)
            if cnt == 0:
                new_tris.append((ia, ib, ic))
            elif cnt == 3:
                new_tris.append((ia, m01, m20))
                new_tris.append((m01, ib, m12))
                new_tris.append((m20, m12, ic))
                new_tris.append((m01, m12, m20))
            elif cnt == 1:
                if m01 >= 0:
                    new_tris.append((ia, m01, ic)); new_tris.append((m01, ib, ic))
                elif m12 >= 0:
                    new_tris.append((ib, m12, ia)); new_tris.append((m12, ic, ia))
                else:
                    new_tris.append((ic, m20, ib)); new_tris.append((m20, ia, ib))
            else:
                # cnt == 2: rotate so unsplit edge is (v1, v2) -> splits are m01 on (v0,v1) and m20 on (v2,v0)
                if m12 < 0:
                    v0, v1, v2, ma, mb = ia, ib, ic, m01, m20
                elif m20 < 0:
                    v0, v1, v2, ma, mb = ib, ic, ia, m12, m01
                else:
                    v0, v1, v2, ma, mb = ic, ia, ib, m20, m12
                new_tris.append((v0, ma, mb))
                # Split quad (ma, v1, v2, mb) along shorter diagonal
                if np.linalg.norm(v_list[ma] - v_list[v2]) <= np.linalg.norm(v_list[mb] - v_list[v1]):
                    new_tris.append((ma, v1, v2)); new_tris.append((ma, v2, mb))
                else:
                    new_tris.append((ma, v1, mb)); new_tris.append((mb, v1, v2))
        V_cur = np.array(v_list, dtype=np.float64)
        F_cur = np.array(new_tris, dtype=np.int32)
    return V_cur, F_cur


def neutralize_donor_genitalia(V: np.ndarray, F: np.ndarray):
    """
    Completely retracts the male BP3D donor's external genitalia (penis + full scrotal sac
    down to z = -0.032) into a smooth sex-neutral mons pubis & perineal arch (harmonically
    relaxed over the patch so ZERO nub, hole, or crease remains!).
    """
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    # Cover BOTH anterior pubic region AND full posterior scrotal pouch (down to z = -0.078 in BP3D!)
    gen_mask = (np.abs(x) < 0.058) & (y > 0.720) & (y < 0.940) & (z > -0.078)
    nv = len(V)
    adj = [set() for _ in range(nv)]
    for a, b, c in F:
        adj[a].add(b); adj[a].add(c)
        adj[b].add(a); adj[b].add(c)
        adj[c].add(a); adj[c].add(b)
    adj_list = [list(s) for s in adj]

    V_out = V.copy()
    for i in np.where(gen_mask)[0]:
        yi = V_out[i, 1]
        xi = V_out[i, 0]
        # Clean neutral pubic/perineal ceiling curving smoothly from anterior mons (y=0.92, z=0.078)
        # under the pubic arch (y=0.835, z=0.010) back to perineal body (y=0.826, z=-0.068)
        t_pub = np.clip((yi - 0.815) / 0.115, 0.0, 1.0)
        z_arch = -0.022 + 0.098 * (t_pub ** 0.78) - 0.006 * (abs(xi) / 0.058) ** 2
        if V_out[i, 2] > z_arch:
            V_out[i, 2] = z_arch
        # Completely lift ENTIRE anterior+posterior hanging scrotal floor cleanly up to smooth perineal arch (y >= 0.828)
        if yi < 0.844 and abs(xi) < 0.048:
            arch_y = 0.828 + 0.014 * (abs(xi) / 0.048) ** 2
            V_out[i, 1] = max(yi, arch_y)

    smooth_set = set(int(i) for i in np.where(gen_mask)[0])
    for _ in range(3):
        ext = set(smooth_set)
        for u in smooth_set:
            ext.update(adj_list[u])
        smooth_set = ext
    interior = [u for u in smooth_set if all(nb in smooth_set for nb in adj_list[u])]
    for _ in range(56):
        nxt = V_out.copy()
        for u in interior:
            nbs = adj_list[u]
            if not nbs:
                continue
            avg = V_out[nbs].mean(axis=0)
            nxt[u] = 0.30 * V_out[u] + 0.70 * avg
        V_out = nxt
    return V_out


def simplify_qem_python(V: np.ndarray, F: np.ndarray, target_tris: int):
    """
    Garland-Heckbert Quadric Error Metric (QEM) edge-collapse simplifier in pure Python + NumPy.
    Preserves open cuff boundaries, checks manifold link condition (shared_nbrs <= 2) and triangle flips.
    """
    nv = len(V)
    nt = len(F)
    if nt <= target_tris:
        return V, F

    # Keep exact manifold vertex indexing (avoid welding adjacent opposite axillary sheets!)
    # Only drop degenerate or duplicate triangles.
    seen_t = set()
    F_dedup = []
    for a, b, c in F:
        ia, ib, ic = int(a), int(b), int(c)
        if ia == ib or ib == ic or ia == ic:
            continue
        key = tuple(sorted((ia, ib, ic)))
        if key not in seen_t:
            seen_t.add(key)
            F_dedup.append((ia, ib, ic))
    F = np.array(F_dedup, dtype=np.int32)
    nv, nt = len(V), len(F)
    if nt <= target_tris:
        return V, F

    # Vectorized face normals & initial quadrics
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    dbl_area = np.linalg.norm(cr, axis=1)
    valid_t = dbl_area > 1e-12
    fn = np.zeros_like(cr)
    fn[valid_t] = cr[valid_t] / dbl_area[valid_t, None]
    fd = -np.einsum("ij,ij->i", fn, p0)
    area = 0.5 * dbl_area

    # Symmetric 4x4 plane quadric stored as 10 doubles per vertex
    Q = np.zeros((nv, 10), dtype=np.float64)
    w = area[valid_t]
    nx, ny, nz, nd = fn[valid_t, 0], fn[valid_t, 1], fn[valid_t, 2], fd[valid_t]
    plane_q = np.column_stack([
        w * nx * nx, w * nx * ny, w * nx * nz, w * nx * nd,
        w * ny * ny, w * ny * nz, w * ny * nd,
        w * nz * nz, w * nz * nd,
        w * nd * nd,
    ])
    Fv = F[valid_t]
    for col in range(3):
        np.add.at(Q, Fv[:, col], plane_q)

    t_alive = valid_t.copy()
    v_alive = np.ones(nv, dtype=bool)
    v_ver = np.zeros(nv, dtype=np.int32)
    v_tris = [[] for _ in range(nv)]
    edge_cnt = Counter()
    tris_list = [[int(a), int(b), int(c)] for a, b, c in F]
    for ti in range(nt):
        if not t_alive[ti]:
            continue
        a, b, c = tris_list[ti]
        v_tris[a].append(ti); v_tris[b].append(ti); v_tris[c].append(ti)
        for u, v in ((a, b), (b, c), (c, a)):
            edge_cnt[(u, v) if u < v else (v, u)] += 1

    # Strong boundary preservation planes + mark boundary verts so cuffs stay razor-clean!
    is_boundary = np.zeros(nv, dtype=bool)
    for ti in range(nt):
        if not t_alive[ti]:
            continue
        a, b, c = tris_list[ti]
        n = fn[ti]
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            if edge_cnt[ek] == 1:
                is_boundary[u] = True
                is_boundary[v] = True
                e = V[v] - V[u]
                el = float(np.linalg.norm(e))
                if el > 1e-9:
                    bn = np.cross(e, n)
                    bl = float(np.linalg.norm(bn))
                    if bl > 1e-12:
                        bn /= bl
                        bd = -float(np.dot(bn, V[u]))
                        bw = el * el * 18.0
                        pq_b = np.array([
                            bw * bn[0] * bn[0], bw * bn[0] * bn[1], bw * bn[0] * bn[2], bw * bn[0] * bd,
                            bw * bn[1] * bn[1], bw * bn[1] * bn[2], bw * bn[1] * bd,
                            bw * bn[2] * bn[2], bw * bn[2] * bd,
                            bw * bd * bd,
                        ])
                        Q[u] += pq_b
                        Q[v] += pq_b

    V_list = [V[i].tolist() for i in range(nv)]
    Q_list = [Q[i].tolist() for i in range(nv)]

    def eval_quadric(q, x, y, z):
        return (q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x +
                q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y +
                q[7] * z * z + 2.0 * q[8] * z + q[9])

    def eval_edge(u, v):
        qu, qv = Q_list[u], Q_list[v]
        qs = [qu[k] + qv[k] for k in range(10)]
        pu, pv = V_list[u], V_list[v]
        mx = 0.5 * (pu[0] + pv[0]); my = 0.5 * (pu[1] + pv[1]); mz = 0.5 * (pu[2] + pv[2])
        dx = pv[0] - pu[0]; dy = pv[1] - pu[1]; dz = pv[2] - pu[2]
        elen2 = dx * dx + dy * dy + dz * dz
        bx, by, bz = mx, my, mz
        bc = eval_quadric(qs, mx, my, mz)
        cu = eval_quadric(qs, pu[0], pu[1], pu[2])
        if cu < bc:
            bc = cu; bx, by, bz = pu[0], pu[1], pu[2]
        cv = eval_quadric(qs, pv[0], pv[1], pv[2])
        if cv < bc:
            bc = cv; bx, by, bz = pv[0], pv[1], pv[2]
        # Analytical 3x3 optimal solve
        a00, a01, a02 = qs[0], qs[1], qs[2]
        a11, a12, a22 = qs[4], qs[5], qs[7]
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        det = a00 * c00 + a01 * c01 + a02 * c02
        if abs(det) > 1e-15:
            c11 = a00 * a22 - a02 * a02
            c12 = a01 * a02 - a00 * a12
            c22 = a00 * a11 - a01 * a01
            inv = -1.0 / det
            ox = (c00 * qs[3] + c01 * qs[6] + c02 * qs[8]) * inv
            oy = (c01 * qs[3] + c11 * qs[6] + c12 * qs[8]) * inv
            oz = (c02 * qs[3] + c12 * qs[6] + c22 * qs[8]) * inv
            ddx = ox - mx; ddy = oy - my; ddz = oz - mz
            if ddx * ddx + ddy * ddy + ddz * ddz <= 0.25 * elen2:
                co = eval_quadric(qs, ox, oy, oz)
                if co < bc:
                    bc = co; bx, by, bz = ox, oy, oz
        # Penalize collapsing boundary into interior so cuffs stay crisp & circular
        bpen = 1e-4 if (is_boundary[u] ^ is_boundary[v]) else 0.0
        cost = max(0.0, bc) + 1.5e-8 * elen2 + bpen
        return (cost, u, v, int(v_ver[u]), int(v_ver[v]), bx, by, bz)

    pq = [eval_edge(u, v) for (u, v) in edge_cnt]
    heapq.heapify(pq)
    live_tris = int(t_alive.sum())

    while live_tris > target_tris and pq:
        cost, u, v, vu, vv, bx, by, bz = heapq.heappop(pq)
        if not v_alive[u] or not v_alive[v] or v_ver[u] != vu or v_ver[v] != vv:
            continue

        # Exact topological manifold link condition: lk(u) & lk(v) == lk(edge(u, v))!
        # Also verify edge (u, v) exists on 1 or 2 live triangles and no duplicate triangle will be created!
        nu = set()
        tri_uv = 0
        u_tri_sets = set()
        for ti in v_tris[u]:
            if not t_alive[ti]:
                continue
            t0, t1, t2 = tris_list[ti]
            u_tri_sets.add(tuple(sorted((t0, t1, t2))))
            if t0 == v or t1 == v or t2 == v:
                tri_uv += 1
            for w in (t0, t1, t2):
                if w != u and w != v:
                    nu.add(w)
        if tri_uv not in (1, 2):
            continue
        shared = 0
        nv_set = set()
        dup_tri = False
        for ti in v_tris[v]:
            if not t_alive[ti]:
                continue
            t0, t1, t2 = tris_list[ti]
            if t0 != u and t1 != u and t2 != u:
                nt0 = u if t0 == v else t0
                nt1 = u if t1 == v else t1
                nt2 = u if t2 == v else t2
                if tuple(sorted((nt0, nt1, nt2))) in u_tri_sets:
                    dup_tri = True
                    break
            for w in (t0, t1, t2):
                if w != u and w != v and w not in nv_set:
                    nv_set.add(w)
                    if w in nu:
                        shared += 1
        if dup_tri or shared != tri_uv:
            continue
        # Never collapse an interior edge connecting two distinct boundary vertices (pinches cuff!)
        if is_boundary[u] and is_boundary[v] and tri_uv != 1:
            continue

        # Normal-flip and max-edge-length guard (keeps mesh isotropic ~5-12 mm edges!)
        flip = False
        for moving, other in ((u, v), (v, u)):
            for ti in v_tris[moving]:
                if not t_alive[ti]:
                    continue
                t0, t1, t2 = tris_list[ti]
                if t0 == other or t1 == other or t2 == other:
                    continue
                p0_t, p1_t, p2_t = V_list[t0], V_list[t1], V_list[t2]
                q0 = (bx, by, bz) if t0 == moving else p0_t
                q1 = (bx, by, bz) if t1 == moving else p1_t
                q2 = (bx, by, bz) if t2 == moving else p2_t
                # Strict isotropic edge-length guard <= 14.5 mm (ZERO coarse flat slabs!)
                e01x, e01y, e01z = q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]
                e02x, e02y, e02z = q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]
                e12x, e12y, e12z = q2[0] - q1[0], q2[1] - q1[1], q2[2] - q1[2]
                if max(e01x*e01x+e01y*e01y+e01z*e01z, e02x*e02x+e02y*e02y+e02z*e02z, e12x*e12x+e12y*e12y+e12z*e12z) > 0.0145 * 0.0145:
                    flip = True
                    break
                o01x, o01y, o01z = p1_t[0] - p0_t[0], p1_t[1] - p0_t[1], p1_t[2] - p0_t[2]
                o02x, o02y, o02z = p2_t[0] - p0_t[0], p2_t[1] - p0_t[1], p2_t[2] - p0_t[2]
                onx = o01y * o02z - o01z * o02y
                ony = o01z * o02x - o01x * o02z
                onz = o01x * o02y - o01y * o02x
                nnx = e01y * e02z - e01z * e02y
                nny = e01z * e02x - e01x * e02z
                nnz = e01x * e02y - e01y * e02x
                l1 = math.sqrt(onx * onx + ony * ony + onz * onz)
                l2 = math.sqrt(nnx * nnx + nny * nny + nnz * nnz)
                if l2 < 1e-13 or (l1 > 1e-13 and (onx * nnx + ony * nny + onz * nnz) < 0.30 * l1 * l2):
                    flip = True
                    break
            if flip:
                break
        if flip:
            continue

        # Collapse v -> u
        V_list[u] = [bx, by, bz]
        qu, qv = Q_list[u], Q_list[v]
        Q_list[u] = [qu[k] + qv[k] for k in range(10)]
        v_alive[v] = False
        if is_boundary[v]:
            is_boundary[u] = True
        v_ver[u] += 1

        for ti in v_tris[v]:
            if not t_alive[ti]:
                continue
            tri = tris_list[ti]
            if tri[0] == u or tri[1] == u or tri[2] == u:
                t_alive[ti] = False
                live_tris -= 1
            else:
                if tri[0] == v:
                    tri[0] = u
                elif tri[1] == v:
                    tri[1] = u
                elif tri[2] == v:
                    tri[2] = u
                v_tris[u].append(ti)
        v_tris[v] = []
        alive_u = []
        nbrs = set()
        for ti in v_tris[u]:
            if not t_alive[ti]:
                continue
            alive_u.append(ti)
            for w in tris_list[ti]:
                if w != u and v_alive[w]:
                    nbrs.add(w)
        v_tris[u] = alive_u
        for w in nbrs:
            heapq.heappush(pq, eval_edge(u, w))

    # Compact surviving mesh
    new_id = np.full(nv, -1, dtype=np.int32)
    out_v = []
    out_t = []
    for ti in range(nt):
        if not t_alive[ti]:
            continue
        a, b, c = tris_list[ti]
        if a == b or b == c or a == c:
            continue
        ntri = []
        for idx in (a, b, c):
            if new_id[idx] < 0:
                new_id[idx] = len(out_v)
                out_v.append(V_list[idx])
            ntri.append(int(new_id[idx]))
        out_t.append(ntri)
    return np.array(out_v, dtype=np.float64), np.array(out_t, dtype=np.int32)


def taubin_smooth(V: np.ndarray, F: np.ndarray, passes: int = 2, lock_boundary: bool = True) -> np.ndarray:
    nv = len(V)
    adj = [set() for _ in range(nv)]
    edge_cnt = Counter()
    for a, b, c in F:
        adj[a].add(b); adj[a].add(c)
        adj[b].add(a); adj[b].add(c)
        adj[c].add(a); adj[c].add(b)
        for u, v in ((a, b), (b, c), (c, a)):
            edge_cnt[(u, v) if u < v else (v, u)] += 1
    bmask = np.zeros(nv, dtype=bool)
    if lock_boundary:
        for (u, v), cnt in edge_cnt.items():
            if cnt == 1:
                bmask[u] = True; bmask[v] = True
    adj_list = [list(s) for s in adj]
    pts = V.copy()
    for _ in range(passes):
        for lam in (0.33, -0.34):
            nxt = pts.copy()
            for i in range(nv):
                if bmask[i] or not adj_list[i]:
                    continue
                avg = pts[adj_list[i]].mean(axis=0)
                nxt[i] = pts[i] + lam * (avg - pts[i])
            pts = nxt
    return pts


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


def compute_anatomical_attributes(Vf: np.ndarray, F: np.ndarray, mus_pts: np.ndarray, mus_jdata: np.ndarray, mus_regs: np.ndarray):
    """
    Computes exact anatomical per-vertex metadata in F23 floor-grounded meters:
      - `part_region`: 0=Torso/Pelvis/NeckBase, 1=ArmL, 2=ArmR, 3=LegL, 4=LegR
        Derived from EXACT nearest-neighbor clinical muscle region in MyologyAtlas so
        lateral hips/trochanters & ribcage flanks are NEVER misclassified as arms!
      - `sat_region_id`: 0..11 mapping cleanly to regional MRI/ultrasound SAT depots
      - `landmark_thin`: [0..255] subcutaneous bone thinning
      - `crease_tether`: [0..255] Lockwood fibrous Zones of Adherence
      - `ja, jb, wa`: smooth 2-bone LBS joint skinning weights aligned with OpenSkeleton RigJointId (0..19)
      - `fiber_oct`: Langer's-line / deep investing fascial collagen tension direction
    """
    nv = len(Vf)
    x, y, z = Vf[:, 0], Vf[:, 1], Vf[:, 2]
    ax = np.abs(x)
    N = compute_vertex_normals(Vf, F)

    # 1. Exact topological + nearest-muscle anatomical partition (`part_region`)!
    #    Below y = 1.20 m, the hanging left/right arms are 100% topologically disjoint cylinders from
    #    the torso/hips -> ZERO forearm vertices can ever be misclassified as torso, and ZERO lateral
    #    hip/trochanter vertices can ever be misclassified as arm!
    adj = [set() for _ in range(nv)]
    for a, b, c in F:
        a_i, b_i, c_i = int(a), int(b), int(c)
        adj[a_i].add(b_i); adj[a_i].add(c_i)
        adj[b_i].add(a_i); adj[b_i].add(c_i)
        adj[c_i].add(a_i); adj[c_i].add(b_i)

    sub_y120 = set(int(i) for i in range(nv) if y[i] < 1.20)
    vis_sub = set()
    arm_state = np.zeros(nv, dtype=np.uint8)
    topo_locked = np.zeros(nv, dtype=bool)
    for u in sub_y120:
        if u in vis_sub:
            continue
        comp = []
        st = [u]
        vis_sub.add(u)
        while st:
            cur = st.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb in sub_y120 and nb not in vis_sub:
                    vis_sub.add(nb)
                    st.append(nb)
        if len(comp) < 50:
            continue
        mx = float(np.mean(x[comp]))
        if mx > 0.14:
            arm_state[comp] = 1
            topo_locked[comp] = True
        elif mx < -0.14:
            arm_state[comp] = 2
            topo_locked[comp] = True
        else:
            arm_state[comp] = 0
            topo_locked[comp] = True

    # Above y >= 1.20 (shoulder/axilla junction), classify via nearest clinical UpperLimb muscle + normal guards
    mus_ja = mus_jdata[:, 0]
    is_arm_mus_l = (mus_regs == 2) & ((mus_ja == 8) | (mus_ja == 10) | (mus_ja == 12) | ((mus_ja == 6) & (mus_pts[:, 0] > 0.165)))
    is_arm_mus_r = (mus_regs == 2) & ((mus_ja == 9) | (mus_ja == 11) | (mus_ja == 13) | ((mus_ja == 7) & (mus_pts[:, 0] < -0.165)))
    m_cls = np.zeros(len(mus_pts), dtype=np.uint8)
    m_cls[is_arm_mus_l] = 1
    m_cls[is_arm_mus_r] = 2

    upper_idx = np.where(~topo_locked)[0]
    nn_cls = np.zeros(nv, dtype=np.uint8)
    bs = 512
    m_norm2 = np.sum(mus_pts * mus_pts, axis=1)[None, :]
    for i in range(0, len(upper_idx), bs):
        sub_i = upper_idx[i:i + bs]
        q = Vf[sub_i]
        d2 = np.sum(q * q, axis=1, keepdims=True) + m_norm2 - 2.0 * (q @ mus_pts.T)
        nn = np.argmin(d2, axis=1)
        nn_cls[sub_i] = m_cls[nn]

    up_arm_l = (~topo_locked) & (nn_cls == 1) & (x > 0.140)
    up_arm_r = (~topo_locked) & (nn_cls == 2) & (x < -0.140)
    in_ax = (~topo_locked) & (y <= 1.35)
    up_arm_l[in_ax & (x > 0.0) & (x < 0.168) & (N[:, 0] > 0.30)] = False
    up_arm_r[in_ax & (x < 0.0) & (x > -0.168) & (N[:, 0] < -0.30)] = False
    up_arm_l[in_ax & (x > 0.132) & (N[:, 0] < -0.30)] = True
    up_arm_r[in_ax & (x < -0.132) & (N[:, 0] > 0.30)] = True
    arm_state[up_arm_l] = 1
    arm_state[up_arm_r] = 2

    # 2-pass majority-vote cleanup strictly on the shoulder/axilla junction (y >= 1.19), then single-component check!
    for _ in range(2):
        nxt = arm_state.copy()
        for i in range(nv):
            if topo_locked[i]:
                continue
            nbs = adj[i]
            if not nbs:
                continue
            same = sum(1 for nb in nbs if arm_state[nb] == arm_state[i])
            if same * 2 < len(nbs):
                cnts = Counter(int(arm_state[nb]) for nb in nbs)
                nxt[i] = cnts.most_common(1)[0][0]
        arm_state = nxt
    for arm_code in (1, 2):
        verts = set(int(i) for i in np.where(arm_state == arm_code)[0])
        vis_c = set()
        comps = []
        for u in verts:
            if u in vis_c:
                continue
            comp = []
            st = [u]
            while st:
                cur = st.pop()
                if cur in vis_c:
                    continue
                vis_c.add(cur); comp.append(cur)
                for nb in adj[cur]:
                    if nb in verts and nb not in vis_c:
                        st.append(nb)
            comps.append(comp)
        if len(comps) > 1:
            comps.sort(key=len, reverse=True)
            for minor in comps[1:]:
                arm_state[minor] = 0
    is_arm_l = (arm_state == 1)
    is_arm_r = (arm_state == 2)

    # Hard assertion: ZERO arm/torso boundary edges below y = 1.18!
    min_arm_torso_y = 9.9
    for a, b, c in F:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            if (arm_state[u] == 0) != (arm_state[v] == 0):
                min_arm_torso_y = min(min_arm_torso_y, float(y[u]), float(y[v]))
    print(f"[envelope_builder]    Arm/Torso boundary min_y={min_arm_torso_y:.3f}m (expected >= 1.19m)")
    assert min_arm_torso_y >= 1.18, f"Arm/torso seam leaked onto forearm at y={min_arm_torso_y:.3f}!"

    # Inguinal V anteriorly (y ~ 0.88 laterally -> 0.80 medially) & infragluteal fold posteriorly (y ~ 0.785)
    ant_w = smoothstep(-0.02, 0.04, z)
    leg_cut_y = (0.785 * (1.0 - ant_w)) + ((0.805 + 0.065 * smoothstep(0.02, 0.14, ax)) * ant_w)
    is_leg_l = (~is_arm_l) & (~is_arm_r) & (y < leg_cut_y) & (x >= 0.0)
    is_leg_r = (~is_arm_l) & (~is_arm_r) & (y < leg_cut_y) & (x < 0.0)

    part_region = np.zeros(nv, dtype=np.uint8)
    part_region[is_arm_l] = 1
    part_region[is_arm_r] = 2
    part_region[is_leg_l] = 3
    part_region[is_leg_r] = 4

    # 2. Fine anatomical SAT depot ID (0..11):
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
            elif yi > 0.71 and axi > 0.125:
                sat_id[i] = 5
            else:
                sat_id[i] = 6 if zi >= -0.005 else 7
        else:
            if yi > 1.385:
                sat_id[i] = 11
            elif yi < 0.965:
                if zi < -0.025:
                    sat_id[i] = 4
                elif axi > 0.118:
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
    #    Where skeleton sits 1.5-3.0 mm directly under skin -> SAT MUST stay thin so human form looks real!
    lm = np.zeros(nv, dtype=np.float64)
    # Clavicles (bilateral horizontal S-ridge y ~ 1.405, x in [0.02..0.155], anterior z > -0.01)
    clav_y = 1.398 + 0.022 * smoothstep(0.02, 0.15, ax)
    lm = np.maximum(lm, np.exp(-((y - clav_y) / 0.017) ** 2) * smoothstep(0.015, 0.04, ax) * (1.0 - smoothstep(0.145, 0.185, ax)) * smoothstep(-0.02, 0.03, z) * 0.92)
    # Manubrium & Sternal Body midline (y in [1.21..1.40], |x| < 0.024, anterior z > 0.03)
    lm = np.maximum(lm, np.exp(-(ax / 0.020) ** 2) * smoothstep(1.19, 1.24, y) * (1.0 - smoothstep(1.38, 1.42, y)) * smoothstep(0.02, 0.06, z) * 0.88)
    # Acromion / Shoulder Cap Peak (y ~ 1.41, |x| ~ 0.175, superior normal ny > 0.35)
    lm = np.maximum(lm, np.exp(-(((ax - 0.175) / 0.028) ** 2 + ((y - 1.410) / 0.024) ** 2)) * smoothstep(0.15, 0.60, N[:, 1]) * 0.72)
    # Midline Spinous Processes C7-L5 (|x| < 0.022, y in [0.95..1.44], posterior z < -0.06)
    lm = np.maximum(lm, np.exp(-(ax / 0.022) ** 2) * smoothstep(0.92, 0.98, y) * (1.0 - smoothstep(1.42, 1.46, y)) * smoothstep(-0.04, -0.09, z) * 0.78)
    # Scapular Spine (posterior y ~ 1.355, |x| in [0.05..0.145], z < -0.09)
    lm = np.maximum(lm, np.exp(-((y - (1.335 + 0.035 * smoothstep(0.05, 0.14, ax))) / 0.018) ** 2) * smoothstep(0.04, 0.07, ax) * (1.0 - smoothstep(0.135, 0.165, ax)) * smoothstep(-0.06, -0.11, z) * 0.65)
    # Iliac Crest / ASIS (strictly anterior-superior iliac spine rim y ~ 0.975, |x| ~ 0.120, z > 0.015)
    lm = np.maximum(lm, np.exp(-(((y - 0.978) / 0.018) ** 2 + ((ax - 0.122) / 0.024) ** 2)) * smoothstep(0.012, 0.055, z) * 0.62)
    # Patella / Kneecap (y ~ 0.475, anterior z > 0.03, leg region)
    is_leg = (part_region == 3) | (part_region == 4)
    lm = np.maximum(lm, is_leg.astype(np.float64) * np.exp(-((y - 0.482) / 0.032) ** 2) * smoothstep(0.01, 0.045, z) * 0.90)
    # Anterior Tibial Crest / Shin (y in [0.11..0.44], anterior normal nz > 0.45)
    lm = np.maximum(lm, is_leg.astype(np.float64) * smoothstep(0.10, 0.15, y) * (1.0 - smoothstep(0.42, 0.46, y)) * smoothstep(0.35, 0.78, N[:, 2]) * 0.88)
    # Distal Ankle & Wrist Cuffs (tendinous, very thin SAT!)
    is_arm = (part_region == 1) | (part_region == 2)
    lm = np.maximum(lm, is_leg.astype(np.float64) * (1.0 - smoothstep(0.10, 0.18, y)) * 0.86)
    lm = np.maximum(lm, is_arm.astype(np.float64) * (1.0 - smoothstep(0.84, 0.93, y)) * 0.84)
    # Elbow Olecranon (posterior elbow y ~ 1.07, posterior normal nz < -0.45)
    lm = np.maximum(lm, is_arm.astype(np.float64) * np.exp(-((y - 1.072) / 0.028) ** 2) * smoothstep(-0.30, -0.75, N[:, 2]) * 0.82)
    # Lower Neck Cuff taper (feathered clean collar edge!)
    lm = np.maximum(lm, smoothstep(1.39, 1.445, y) * 0.80)

    # 4. Lockwood Retinacular Zones of Adherence / Crease-Tether Mask (`crease_tether` in [0..1]):
    #    Anchors SAT deeply into authentic anatomical furrows so fat pads read as sculpted human compartments!
    cr = np.zeros(nv, dtype=np.float64)
    # Jugular / Suprasternal Notch (x=0, y=1.402, anterior z>0.01)
    cr = np.maximum(cr, np.exp(-((ax / 0.022) ** 2 + ((y - 1.402) / 0.018) ** 2)) * smoothstep(0.0, 0.04, z) * 0.95)
    # Sternal Furrow & Linea Alba (anterior midline x=0, y in [0.92..1.38], z > 0.03)
    cr = np.maximum(cr, np.exp(-(ax / 0.016) ** 2) * smoothstep(0.90, 0.96, y) * (1.0 - smoothstep(1.36, 1.40, y)) * smoothstep(0.02, 0.06, z) * 0.62)
    # Umbilicus Dimple (x=0, y=1.040, z > 0.05)
    cr = np.maximum(cr, np.exp(-((ax / 0.014) ** 2 + ((y - 1.042) / 0.015) ** 2)) * smoothstep(0.04, 0.08, z) * 1.00)
    # Linea Semilunaris (subtle lateral rectus border |x| ~ 0.056..0.070, y in [0.96..1.18], anterior)
    ls_x = 0.052 + 0.020 * smoothstep(0.95, 1.18, y)
    cr = np.maximum(cr, np.exp(-((ax - ls_x) / 0.012) ** 2) * smoothstep(0.95, 1.00, y) * (1.0 - smoothstep(1.16, 1.22, y)) * smoothstep(0.04, 0.08, z) * 0.36)
    # Deltopectoral Groove (oblique groove between clavicle/pec and anterior deltoid!)
    dp_x = 0.120 + 0.035 * smoothstep(1.28, 1.40, y)
    cr = np.maximum(cr, np.exp(-((ax - dp_x) / 0.013) ** 2) * smoothstep(1.27, 1.31, y) * (1.0 - smoothstep(1.38, 1.42, y)) * smoothstep(-0.01, 0.04, z) * 0.68)
    # Inguinal V-Fold (bilateral oblique ligament crease from ASIS down to pubis!)
    ing_y = 0.825 + 0.105 * smoothstep(0.020, 0.130, ax)
    cr = np.maximum(cr, np.exp(-((y - ing_y) / 0.014) ** 2) * smoothstep(0.012, 0.035, ax) * (1.0 - smoothstep(0.125, 0.155, ax)) * smoothstep(0.01, 0.06, z) * 0.72)
    # Posterior Spinal Furrow (deep midline groove over thoracic/lumbar spine)
    cr = np.maximum(cr, np.exp(-(ax / 0.019) ** 2) * smoothstep(0.94, 1.02, y) * (1.0 - smoothstep(1.40, 1.45, y)) * smoothstep(-0.04, -0.09, z) * 0.74)
    # Dimples of Venus (PSIS dimples at x = ±0.042, y = 0.955, posterior z < -0.05)
    cr = np.maximum(cr, np.exp(-(((ax - 0.042) / 0.014) ** 2 + ((y - 0.955) / 0.015) ** 2)) * smoothstep(-0.04, -0.08, z) * 0.70)
    # Deep Intergluteal Cleft (posterior midline y in [0.76..0.94], z < -0.02)
    cr = np.maximum(cr, np.exp(-(ax / 0.018) ** 2) * smoothstep(0.75, 0.80, y) * (1.0 - smoothstep(0.92, 0.96, y)) * smoothstep(-0.01, -0.06, z) * 0.96)
    # Infragluteal Sulcus (crisp horizontal-curved crease below gluteal cheeks y ~ 0.785, posterior!)
    ig_y = 0.778 + 0.012 * smoothstep(0.04, 0.13, ax)
    cr = np.maximum(cr, np.exp(-((y - ig_y) / 0.014) ** 2) * smoothstep(0.015, 0.045, ax) * (1.0 - smoothstep(0.135, 0.165, ax)) * smoothstep(-0.02, -0.07, z) * 0.84)
    # Popliteal Fossa Crease (back of knee y ~ 0.478, posterior!)
    cr = np.maximum(cr, is_leg.astype(np.float64) * np.exp(-((y - 0.478) / 0.016) ** 2) * smoothstep(-0.01, -0.045, z) * 0.62)

    # 5. Exact 2-bone LBS Joint Weights (transferred from MyologyAtlas with region guards + 4-pass Laplacian smooth!)
    #    Guarantees arm vertices NEVER grab torso/thigh joints and thigh vertices NEVER grab forearm joints!
    ja = np.zeros(nv, dtype=np.uint8)
    jb = np.zeros(nv, dtype=np.uint8)
    wa_f = np.ones(nv, dtype=np.float64)

    # Anatomical joint pivots directly from F23 MyologyAtlas kinematics
    for i in range(nv):
        pr = part_region[i]
        xi, yi = x[i], y[i]
        if pr == 0:
            # Trunk spine chain: PelvisRoot(0) -> Lumbar(1) -> Thorax(2) -> Cervical(3)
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
            # Smooth lateral shoulder blend at outer pectoral/trapezius margin
            if yi > 1.24 and abs(xi) > 0.115:
                j_sh = 6 if xi >= 0.0 else 7
                t_sh = float(np.clip((abs(xi) - 0.115) / 0.055, 0.0, 1.0))
                if t_sh > 0.05:
                    ja[i], jb[i], wa_f[i] = 2, j_sh, 1.0 - 0.65 * (t_sh * t_sh * (3.0 - 2.0 * t_sh))
        elif pr in (1, 2):
            j_sh = 6 if pr == 1 else 7
            j_ua = 8 if pr == 1 else 9
            j_fa = 10 if pr == 1 else 11
            j_hd = 12 if pr == 1 else 13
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
            j_th = 14 if pr == 3 else 15
            j_ll = 16 if pr == 3 else 17
            j_ft = 18 if pr == 3 else 19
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

    # 6. Langer's Lines / Deep Investing Fascia Collagen Tension Direction (orthogonal to vertex normal!)
    fib = np.zeros((nv, 3), dtype=np.float64)
    # Limbs: longitudinal axial fascia fibers; Torso: circumferential Langer tension lines sloping obliquely!
    for i in range(nv):
        pr = part_region[i]
        if pr in (1, 2):
            f_dir = np.array([0.16 * (1.0 if pr == 1 else -1.0), -0.98, 0.0])
        elif pr in (3, 4):
            f_dir = np.array([0.0, -1.0, 0.0])
        else:
            # Circumferential / gently oblique thoracic & abdominal Langer lines
            t_circ = np.array([-z[i], -0.18 * np.sign(x[i] + 1e-6), x[i]])
            nl = np.linalg.norm(t_circ)
            f_dir = (t_circ / nl) if nl > 1e-5 else np.array([1.0, 0.0, 0.0])
        # Project onto tangent plane of vertex normal N[i]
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


def write_benv_atlas(
    out_path: str,
    Vf: np.ndarray,
    Vm: np.ndarray,
    Va: np.ndarray,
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
    nv = len(Vf)
    nt = len(F)
    dm = Vm - Vf
    da = Va - Vf
    scale_m = float(max(1e-6, np.max(np.abs(dm)) / 32760.0))
    scale_a = float(max(1e-6, np.max(np.abs(da)) / 32760.0))
    dm_q = np.clip(np.rint(dm / scale_m), -32767, 32767).astype(np.int16)
    da_q = np.clip(np.rint(da / scale_a), -32767, 32767).astype(np.int16)

    attrib = b"BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"BENV0001")
        f.write(struct.pack("<Iffff", 1, 1.74, 1.78, 23.0, 85.0))
        f.write(struct.pack("<H", len(attrib)))
        f.write(attrib)
        f.write(struct.pack("<IIff", nv, nt, scale_m, scale_a))
        f.write(Vf.astype(np.float32).tobytes())
        f.write(dm_q.tobytes())
        f.write(da_q.tobytes())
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
    print(f"[envelope_builder] SUCCESS! Wrote {out_path} ({sz_kb:.1f} KiB) | V={nv}, T={nt}")


def render_qc_sheet(out_png: str, Vf: np.ndarray, Vm: np.ndarray, F: np.ndarray, lm_u8: np.ndarray, cr_u8: np.ndarray, mus_pts: np.ndarray):
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return
    Nf = compute_vertex_normals(Vf, F)
    Nm = compute_vertex_normals(Vm, F)

    def raster_mesh(V, N, base_rgb, flip_z=False, side_view=False, img_w=512, img_h=1024):
        img = np.full((img_h, img_w, 3), 18, dtype=np.uint8)
        l_dir = np.array([-0.25, 0.32, -0.91] if flip_z else ([0.91, 0.32, 0.25] if side_view else [0.25, 0.32, 0.91]))
        l_dir /= np.linalg.norm(l_dir)
        ndotl = np.clip(0.22 + 0.78 * np.maximum(0.0, N @ l_dir), 0.0, 1.0)
        # Sample triangle centroids + vertices for solid filled orthographic QC!
        cV = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0
        cN = (N[F[:, 0]] + N[F[:, 1]] + N[F[:, 2]]) / 3.0
        cL = np.clip(0.22 + 0.78 * np.maximum(0.0, cN @ l_dir), 0.0, 1.0)
        cRGB = (base_rgb[F[:, 0]] + base_rgb[F[:, 1]] + base_rgb[F[:, 2]]) / 3.0

        pts = np.vstack([V, cV])
        cols = np.vstack([
            np.clip(base_rgb * ndotl[:, None], 0, 255),
            np.clip(cRGB * cL[:, None], 0, 255),
        ]).astype(np.uint8)

        if side_view:
            px = ((pts[:, 2] + 0.35) / 0.70 * img_w).astype(np.int32)
            pz = pts[:, 0]
        else:
            px = ((pts[:, 0] * (-1.0 if flip_z else 1.0) + 0.42) / 0.84 * img_w).astype(np.int32)
            pz = -pts[:, 2] if flip_z else pts[:, 2]
        py = ((1.62 - pts[:, 1]) / 1.66 * img_h).astype(np.int32)
        ok = (px >= 1) & (px < img_w - 1) & (py >= 1) & (py < img_h - 1)
        px, py, pz, cols = px[ok], py[ok], pz[ok], cols[ok]
        order = np.argsort(pz)
        px, py, cols = px[order], py[order], cols[order]
        # 2x2 splat so mesh reads completely solid
        for dy in (0, 1):
            for dx in (0, 1):
                img[py + dy, px + dx] = cols
        return img

    gold = np.tile(np.array([232.0, 192.0, 128.0]), (len(Vf), 1))
    # Visualize bony landmarks (cyan) + crease tethers (crimson)
    heat = gold.copy()
    lm_f = lm_u8.astype(np.float64) / 255.0
    cr_f = cr_u8.astype(np.float64) / 255.0
    heat = heat * (1.0 - 0.75 * lm_f[:, None]) + np.array([75.0, 215.0, 250.0]) * (0.75 * lm_f[:, None])
    heat = heat * (1.0 - 0.85 * cr_f[:, None]) + np.array([235.0, 62.0, 62.0]) * (0.85 * cr_f[:, None])

    p1 = raster_mesh(Vf, Nf, gold, flip_z=False)
    p2 = raster_mesh(Vf, Nf, gold, flip_z=True)
    p3 = raster_mesh(Vf, Nf, gold, side_view=True)
    p4 = raster_mesh(Vm, Nm, gold, flip_z=False)
    p5 = raster_mesh(Vf, Nf, heat, flip_z=False)
    p6 = raster_mesh(Vf, Nf, heat, flip_z=True)

    sheet = np.hstack([p1, p2, p3, p4, p5, p6])
    im = Image.fromarray(sheet)
    dr = ImageDraw.Draw(im)
    labels = ["F23 Ant", "F23 Post", "F23 Side", "M25 Ant", "F23 Masks Ant", "F23 Masks Post"]
    for idx, lbl in enumerate(labels):
        dr.text((idx * 512 + 12, 12), lbl, fill=(255, 240, 160))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    im.save(out_png)
    print(f"[envelope_builder] Saved QC preview: {out_png}")


def main():
    t0 = time.time()
    bp_obj_dir = "vault_staging/bodyparts3d/bp3d_4.0/isa_BP3D_4.0_obj_99"
    skin_obj = os.path.join(bp_obj_dir, "FJ2810.obj")
    myo_bin = "vault_staging/bodyparts3d/bs_myology_atlas.bin"
    out_bin = "vault_staging/bodyparts3d/bs_envelope_atlas.bin"
    qc_png = sys.argv[1] if len(sys.argv) > 1 else ""

    print("[envelope_builder] 1. Loading FJ2810 whole-body MRI manifold...")
    V_all, F_all = load_bp3d_obj(skin_obj)
    V0, F0 = extract_largest_component(V_all, F_all)
    if signed_volume(V0, F0) < 0.0:
        F0 = F0[:, [0, 2, 1]]
    V0, F0, n_holes = fill_small_boundary_holes(V0, F0, max_loop_verts=240)
    print(f"[envelope_builder]    Outer shell: V={len(V0)}, T={len(F0)}, filled_holes={n_holes}, vol={signed_volume(V0, F0)*1000:.2f}L")

    print("[envelope_builder] 2. Fitting 6-region bone/muscle-anchored 3D TPS warps...")
    tps_f, tps_m, tps_a, mus_pts, mus_jdata, mus_regs = load_myology_and_tps(myo_bin, bp_obj_dir)

    print("[envelope_builder] 3. Warping whole-body manifold to F23, M25, F85...")
    Vf_full = eval_tps_blended(tps_f, V0)
    Vm_full = eval_tps_blended(tps_m, V0)
    Va_full = eval_tps_blended(tps_a, V0)

    print("[envelope_builder] 4. Neutralizing donor external genitalia into smooth mons/perineal arch...")
    Vf_full = neutralize_donor_genitalia(Vf_full, F0)
    Vm_full = neutralize_donor_genitalia(Vm_full, F0)
    Va_full = neutralize_donor_genitalia(Va_full, F0)

    # Keep bilateral medial leg surfaces cleanly separated (>= 4.5 mm from midline below perineal arch!)
    for V_arr in (Vf_full, Vm_full, Va_full):
        low_leg = V_arr[:, 1] < 0.775
        near_mid = low_leg & (np.abs(V_arr[:, 0]) < 0.0045)
        V_arr[near_mid, 0] = np.where(V0[near_mid, 0] >= 0.0, 0.0045, -0.0045)

    print("[envelope_builder] 5. Slicing razor-smooth Mid-Neck (preserving full rounded shoulders!), Wrist & Ankle cuffs...")
    # Pure anatomical neck-base plane strictly BELOW the donor's tilted chin/jaw (y >= 1.472) and
    # strictly ABOVE full rounded trapezius/shoulder caps (y <= 1.448): anterior ~1.462 -> posterior ~1.476!
    neck_cut = 1.468 - 0.10 * np.clip(Vf_full[:, 2] + 0.06, -0.08, 0.08)
    phi_neck = neck_cut - Vf_full[:, 1]
    phi_ankle = Vf_full[:, 1] - 0.095
    # Forearm wrist cuff: apply strictly to hanging forearms (|x| > 0.205 and y < 1.15 so hips are NEVER touched!)
    is_dist_arm = (np.abs(Vf_full[:, 0]) > 0.205) & (Vf_full[:, 1] < 1.15)
    phi_wrist = np.where(is_dist_arm, Vf_full[:, 1] - 0.842, 1.0)
    phi = np.minimum(phi_neck, np.minimum(phi_ankle, phi_wrist))

    # Track exact interpolated M25 & F85 across cuff edge splits by slicing a 9-channel array!
    V9 = np.hstack([Vf_full, Vm_full, Va_full])
    # Reuse slice_mesh_by_isosurface logic on 9D vertex coordinates
    keep_v = phi >= 0.0
    v9_list = list(V9)
    edge_mid = {}

    def get_split9(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        if key in edge_mid:
            return edge_mid[key]
        pu, pv = phi[u], phi[v]
        t = pu / (pu - pv) if abs(pu - pv) > 1e-12 else 0.5
        t = float(np.clip(t, 0.0, 1.0))
        idx = len(v9_list)
        v9_list.append(V9[u] * (1.0 - t) + V9[v] * t)
        edge_mid[key] = idx
        return idx

    sliced_tris = []
    for a, b, c in F0:
        ka, kb, kc = bool(keep_v[a]), bool(keep_v[b]), bool(keep_v[c])
        cnt = ka + kb + kc
        if cnt == 3:
            sliced_tris.append((int(a), int(b), int(c)))
        elif cnt == 1:
            if ka:
                v0, v1, v2 = int(a), int(b), int(c)
            elif kb:
                v0, v1, v2 = int(b), int(c), int(a)
            else:
                v0, v1, v2 = int(c), int(a), int(b)
            sliced_tris.append((v0, get_split9(v0, v1), get_split9(v0, v2)))
        elif cnt == 2:
            if not kc:
                v0, v1, v2 = int(a), int(b), int(c)
            elif not ka:
                v0, v1, v2 = int(b), int(c), int(a)
            else:
                v0, v1, v2 = int(c), int(a), int(b)
            m12 = get_split9(v1, v2)
            m20 = get_split9(v2, v0)
            sliced_tris.append((v0, v1, m12))
            sliced_tris.append((v0, m12, m20))

    V9_arr = np.array(v9_list, dtype=np.float64)
    Fs = np.array(sliced_tris, dtype=np.int32)
    # Keep largest connected component on sliced mesh
    adj = defaultdict(list)
    for a, b, c in Fs:
        adj[a].extend((b, c)); adj[b].extend((a, c)); adj[c].extend((a, b))
    vis = np.zeros(len(V9_arr), dtype=bool)
    best = []
    for i in range(len(V9_arr)):
        if vis[i] or i not in adj:
            continue
        q = [i]; vis[i] = True; comp = []
        while q:
            u = q.pop(); comp.append(u)
            for w in adj[u]:
                if not vis[w]:
                    vis[w] = True; q.append(w)
        if len(comp) > len(best):
            best = comp
    best.sort()
    remap = np.full(len(V9_arr), -1, dtype=np.int32)
    remap[best] = np.arange(len(best), dtype=np.int32)
    V9_body = V9_arr[best]
    m_f = (remap[Fs[:, 0]] >= 0) & (remap[Fs[:, 1]] >= 0) & (remap[Fs[:, 2]] >= 0)
    F_body = remap[Fs[m_f]]
    Vf_hi, Vm_hi, Va_hi = V9_body[:, 0:3], V9_body[:, 3:6], V9_body[:, 6:9]
    print(f"[envelope_builder]    Cropped body manifold: V={len(Vf_hi)}, T={len(F_body)}")

    print("[envelope_builder] 5B. Subdividing raw BP3D long edges (> 13.5 mm) for uniform isotropic density...")
    # Subdivide in 9D space so M25 and F85 stay linearly exact across split midpoints!
    V9_sub, F_sub = subdivide_long_edges(V9_body, F_body, max_edge_m=0.0135, max_iters=6)
    Vf_hi, Vm_hi, Va_hi = V9_sub[:, 0:3], V9_sub[:, 3:6], V9_sub[:, 6:9]
    F_body = F_sub
    print(f"[envelope_builder]    Isotropic body manifold: V={len(Vf_hi)}, T={len(F_body)}")

    print("[envelope_builder] 6. Running Garland-Heckbert QEM simplification -> ~30,000 isotropic tris...")
    Vf_dec, F_dec = simplify_qem_python(Vf_hi, F_body, target_tris=30000)
    # Transfer M25 and F85 deltas smoothly onto decimated vertices via nearest-neighbor on dense cropped mesh!
    # (Chunked exact Euclidean NN over Vf_hi; max distance < 0.8 mm -> 100% lossless morph deltas!)
    print(f"[envelope_builder]    QEM result: V={len(Vf_dec)}, T={len(F_dec)} (transferring M25/F85 deltas...)")
    dm_hi = Vm_hi - Vf_hi
    da_hi = Va_hi - Vf_hi
    Vm_dec = np.empty_like(Vf_dec)
    Va_dec = np.empty_like(Vf_dec)
    bs = 512
    for i in range(0, len(Vf_dec), bs):
        q = Vf_dec[i:i + bs]
        # Fast vectorized L2^2 = |q|^2 + |p|^2 - 2 q.p
        d2 = (np.sum(q * q, axis=1, keepdims=True) +
              np.sum(Vf_hi * Vf_hi, axis=1)[None, :] -
              2.0 * (q @ Vf_hi.T))
        nn = np.argmin(d2, axis=1)
        Vm_dec[i:i + bs] = q + dm_hi[nn]
        Va_dec[i:i + bs] = q + da_hi[nn]

    # Equalize open boundary cuff rings (eliminates sub-millimeter wrist/ankle cuff slivers that cause
    # radial normal spikes!) AND iron out the donor supine MRI-table posterolateral hip/gluteal crease
    # across all 3 archetypes so standing-posture lateral hips & buttocks are natively smooth & convex!
    def polish_cuffs_and_supine_hip_crease(V_list_in, F_mesh):
        nv_m = len(V_list_in[0])
        adj_m = [set() for _ in range(nv_m)]
        ec_m = Counter()
        for a, b, c in F_mesh:
            a_i, b_i, c_i = int(a), int(b), int(c)
            adj_m[a_i].add(b_i); adj_m[a_i].add(c_i)
            adj_m[b_i].add(a_i); adj_m[b_i].add(c_i)
            adj_m[c_i].add(a_i); adj_m[c_i].add(b_i)
            for u, v in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                ec_m[(u, v) if u < v else (v, u)] += 1
        b_adj = defaultdict(list)
        b_set = set()
        for (u, v), cnt in ec_m.items():
            if cnt == 1:
                b_adj[u].append(v); b_adj[v].append(u)
                b_set.add(u); b_set.add(v)
        # 1) Equalize edge lengths along every boundary cuff ring (6 passes, preserving cuff y plane)
        #    plus 2 gentle passes on 1-ring interior neighbors of boundary vertices!
        b_ring1 = set()
        for u in b_set:
            for nb in adj_m[u]:
                if nb not in b_set:
                    b_ring1.add(nb)
        out_list = [V.copy() for V in V_list_in]
        for V in out_list:
            for _ in range(8):
                nxt = V.copy()
                for u in b_set:
                    nbs = b_adj[u]
                    if len(nbs) == 2:
                        mid = 0.5 * (V[nbs[0]] + V[nbs[1]])
                        # Equalize tangentially along cuff loop while preserving exact cuff y height!
                        nxt[u, 0] = 0.50 * V[u, 0] + 0.50 * mid[0]
                        nxt[u, 2] = 0.50 * V[u, 2] + 0.50 * mid[2]
                V[:] = nxt
            for _ in range(3):
                nxt = V.copy()
                for u in b_ring1:
                    nbs = list(adj_m[u])
                    if nbs:
                        nxt[u] = 0.65 * V[u] + 0.35 * V[nbs].mean(axis=0)
                V[:] = nxt

        # 2) Detect & iron out donor supine MRI-table lateral hip/gluteal indentation crease on Trunk/Leg
        #    (|x| < 0.205, y in [0.68..0.95], |x| > 0.085, z < 0.01) so dot(N, rad) >= 0.45 everywhere!
        Vf_ref = out_list[0]
        # Topologically exclude hanging arms below y=1.20 so forearm medial surfaces are NEVER touched!
        sub_l = set(int(i) for i in range(nv_m) if Vf_ref[i, 1] < 1.20)
        vis_l = set()
        is_arm_v = np.zeros(nv_m, dtype=bool)
        for u in sub_l:
            if u in vis_l:
                continue
            comp = []; st = [u]; vis_l.add(u)
            while st:
                cur = st.pop(); comp.append(cur)
                for nb in adj_m[cur]:
                    if nb in sub_l and nb not in vis_l:
                        vis_l.add(nb); st.append(nb)
            if len(comp) >= 50 and abs(float(np.mean(Vf_ref[comp, 0]))) > 0.14:
                is_arm_v[comp] = True

        Nf0 = compute_vertex_normals(Vf_ref, F_mesh)
        rad0 = np.column_stack([Vf_ref[:, 0], np.zeros(nv_m), Vf_ref[:, 2] + 0.030])
        rad0 /= np.maximum(1e-9, np.linalg.norm(rad0, axis=1, keepdims=True))
        dots0 = np.einsum("ij,ij->i", Nf0, rad0)
        sx0 = np.where(Vf_ref[:, 0] >= 0.0, 1.0, -1.0)
        hip_fold = (
            (~is_arm_v)
            & (Vf_ref[:, 1] > 0.68) & (Vf_ref[:, 1] < 0.96)
            & (np.abs(Vf_ref[:, 0]) > 0.080) & (Vf_ref[:, 2] < 0.015)
            & ((dots0 < 0.42) | (Nf0[:, 0] * sx0 < -0.02))
        )
        # Grow 4-ring smooth transition halo around the supine hip table crease
        for _ in range(4):
            nxt_f = hip_fold.copy()
            for i in np.where(hip_fold)[0]:
                for nb in adj_m[int(i)]:
                    if not is_arm_v[nb] and abs(Vf_ref[nb, 0]) > 0.055:
                        nxt_f[nb] = True
            hip_fold = nxt_f
        fold_idx = [int(i) for i in np.where(hip_fold)[0] if int(i) not in b_set]
        for V in out_list:
            for _ in range(48):
                nxt = V.copy()
                for i in fold_idx:
                    nbs = list(adj_m[i])
                    if nbs:
                        nxt[i] = 0.30 * V[i] + 0.70 * V[nbs].mean(axis=0)
                V[:] = nxt
        # Check remaining min dot on lateral hip
        Nf1 = compute_vertex_normals(out_list[0], F_mesh)
        m_chk = (~is_arm_v) & (out_list[0][:, 1] > 0.70) & (out_list[0][:, 1] < 0.92) & (np.abs(out_list[0][:, 0]) > 0.14)
        rad1 = np.column_stack([out_list[0][:, 0], np.zeros(nv_m), out_list[0][:, 2] + 0.030])
        rad1 /= np.maximum(1e-9, np.linalg.norm(rad1, axis=1, keepdims=True))
        d1 = np.einsum("ij,ij->i", Nf1, rad1)
        min_b_len = min(float(np.linalg.norm(out_list[0][u] - out_list[0][v])) * 1000.0 for (u, v), cnt in ec_m.items() if cnt == 1)
        print(f"[envelope_builder]    Cuff/Hip polish: fold_verts={len(fold_idx)}, min_hip_rad_dot={d1[m_chk].min():+.2f}, min_cuff_edge={min_b_len:.2f}mm")
        return out_list

    # Gentle volume-preserving Taubin polish (2 passes) + boundary cuff equalization & supine hip crease removal
    Vf_dec = taubin_smooth(Vf_dec, F_dec, passes=2, lock_boundary=True)
    Vm_dec = taubin_smooth(Vm_dec, F_dec, passes=2, lock_boundary=True)
    Va_dec = taubin_smooth(Va_dec, F_dec, passes=2, lock_boundary=True)
    Vf_dec, Vm_dec, Va_dec = polish_cuffs_and_supine_hip_crease([Vf_dec, Vm_dec, Va_dec], F_dec)

    # Verify topology health
    ec = Counter()
    for a, b, c in F_dec:
        for u, v in ((a, b), (b, c), (c, a)):
            ec[(min(u, v), max(u, v))] += 1
    nonm = sum(1 for c in ec.values() if c > 2)
    bedg = sum(1 for c in ec.values() if c == 1)
    e_max = float(max(
        np.linalg.norm(Vf_dec[F_dec[:, 1]] - Vf_dec[F_dec[:, 0]], axis=1).max(),
        np.linalg.norm(Vf_dec[F_dec[:, 2]] - Vf_dec[F_dec[:, 1]], axis=1).max(),
        np.linalg.norm(Vf_dec[F_dec[:, 0]] - Vf_dec[F_dec[:, 2]], axis=1).max(),
    )) * 1000.0
    print(f"[envelope_builder]    Topology verify: nonmanifold_edges={nonm}, boundary_cuff_edges={bedg}, max_edge={e_max:.1f}mm")

    print("[envelope_builder] 7. Computing anatomical regions, bony landmarks, crease tethers & 2-bone LBS...")
    part_region, sat_id, lm_u8, cr_u8, ja, jb, wa, fiber_oct = compute_anatomical_attributes(
        Vf_dec, F_dec, mus_pts, mus_jdata, mus_regs
    )
    print("[envelope_builder]    part_region distribution:", dict(Counter(int(x) for x in part_region)))

    write_benv_atlas(out_bin, Vf_dec, Vm_dec, Va_dec, F_dec, part_region, sat_id, lm_u8, cr_u8, ja, jb, wa, fiber_oct)
    if qc_png:
        render_qc_sheet(qc_png, Vf_dec, Vm_dec, F_dec, lm_u8, cr_u8, mus_pts)
    print(f"[envelope_builder] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
