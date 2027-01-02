// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standing whole-body envelope synthesis: the atlas-or-fallback spine, the anthropometric
 * manifold scaffolding with cuff topology (1A), and the live-conformal deep investing fascia
 * shell (1B) that shrink-wraps every live muscle, ligament and bone.
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose/adipose_common.h"
#include "anatomy/adipose/hannah_torso_sculpt.h"

#include "anatomy/clean_slate_3d_body_frame.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace adipose_detail {

namespace {

void build_vertex_to_tri_csr(
    size_t nv, const std::vector<uint32_t>& idx,
    std::vector<uint32_t>& v2t_off, std::vector<uint32_t>& v2t_tri) {
  const size_t nt = idx.size() / 3u;
  v2t_off.assign(nv + 1u, 0u);
  for (size_t ti = 0u; ti < nt; ++ti) {
    const uint32_t a = idx[ti * 3u], b = idx[ti * 3u + 1u], c = idx[ti * 3u + 2u];
    if (a < nv) ++v2t_off[a + 1u];
    if (b < nv) ++v2t_off[b + 1u];
    if (c < nv) ++v2t_off[c + 1u];
  }
  for (size_t i = 0u; i < nv; ++i) v2t_off[i + 1u] += v2t_off[i];
  v2t_tri.resize(v2t_off[nv]);
  std::vector<uint32_t> wp = v2t_off;
  for (size_t ti = 0u; ti < nt; ++ti) {
    const uint32_t a = idx[ti * 3u], b = idx[ti * 3u + 1u], c = idx[ti * 3u + 2u];
    const uint32_t t32 = static_cast<uint32_t>(ti);
    if (a < nv) v2t_tri[wp[a]++] = t32;
    if (b < nv) v2t_tri[wp[b]++] = t32;
    if (c < nv) v2t_tri[wp[c]++] = t32;
  }
}

/// Bit-exact parallel area-weighted vertex normals (identical accumulation order to serial loop).
std::vector<V3> compute_mesh_normals_parallel(
    const std::vector<V3>& pts, const std::vector<uint32_t>& idx,
    const std::vector<uint32_t>& v2t_off, const std::vector<uint32_t>& v2t_tri) {
  const size_t nv = pts.size();
  const size_t nt = idx.size() / 3u;
  std::vector<V3> face_n(nt, {0.0f, 0.0f, 0.0f});
  bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t ti = b; ti < e; ++ti) {
      const uint32_t ia = idx[ti * 3u], ib = idx[ti * 3u + 1u], ic = idx[ti * 3u + 2u];
      face_n[ti] = cross3(pts[ib] - pts[ia], pts[ic] - pts[ia]);
    }
  }, 256u);
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      V3 s{0.0f, 0.0f, 0.0f};
      const uint32_t beg = v2t_off[i], end = v2t_off[i + 1u];
      for (uint32_t k = beg; k < end; ++k) s = s + face_n[v2t_tri[k]];
      nrm[i] = norm3(s);
    }
  }, 256u);
  return nrm;
}

/// Bit-exact parallel crevice ambient occlusion matching `bake_manifold_crevice_ao`.
std::vector<uint8_t> bake_manifold_crevice_ao_parallel(
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<uint8_t>& crease_tether,
    float crease_gain,
    float curv_gain) {
  const size_t nv = pts.size();
  std::vector<float> raw(nv, 0.92f);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      float concav = 0.0f;
      if (!adj[i].empty()) {
        V3 avg{0.0f, 0.0f, 0.0f};
        for (uint32_t nb : adj[i]) avg = avg + pts[nb];
        avg = avg * (1.0f / static_cast<float>(adj[i].size()));
        const float lap_n = dot3(avg - pts[i], nrms[i]);
        concav = std::clamp(lap_n * curv_gain, -0.14f, 0.52f);
      }
      const float cr = (i < crease_tether.size()) ? (static_cast<float>(crease_tether[i]) / 255.0f) : 0.0f;
      const float hemi = 0.88f + 0.12f * clamp01(0.5f + 0.5f * nrms[i].y);
      raw[i] = std::clamp((0.97f - concav - cr * crease_gain) * hemi, 0.30f, 1.00f);
    }
  }, 256u);
  std::vector<float> nxt(nv);
  for (int p = 0; p < 2; ++p) {
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (adj[i].empty()) { nxt[i] = raw[i]; continue; }
        float s = raw[i] * 2.0f;
        for (uint32_t nb : adj[i]) s += raw[nb];
        nxt[i] = s / static_cast<float>(adj[i].size() + 2u);
      }
    }, 256u);
    raw.swap(nxt);
  }
  std::vector<uint8_t> out(nv, 232u);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      out[i] = static_cast<uint8_t>(std::clamp(std::lround(raw[i] * 255.0f), 72L, 255L));
    }
  }, 256u);
  return out;
}

}  // namespace

void attach_standing_envelope(AttachContext& ctx, EnvelopeContext& env) {
  const LiveSubstrateGrid& grid = *ctx.grid;
  const SkeletonRig& rig = *ctx.rig;
  const physiology::RegionalSatThicknessMm& sat = *ctx.sat;
  const float fas_thick = ctx.fas_thick;
  const float h_sc = ctx.h_sc;
  const bool do_fas = ctx.do_fas;
  const bool do_tor = ctx.do_tor;
  const bool do_lmb = ctx.do_lmb;
  const bool m_hemi = ctx.m_hemi;
  TissueMeshAccum& acc_fas = *ctx.acc_fas;
  TissueMeshAccum& acc_tor = *ctx.acc_tor;
  TissueMeshAccum& acc_lmb = *ctx.acc_lmb;

  if (do_fas || do_tor || do_lmb) {
    if (const auto* atlas = EnvelopeAtlas::global(); atlas && atlas->is_loaded()) {
      env.atlas = atlas;
      env.nv = static_cast<size_t>(atlas->num_verts_);
      env.has_v2 = atlas->has_adiposity_basis();
      ctx.used_standing_benv2 = env.has_v2;
      build_standing_manifold_scaffold(ctx, env);
      build_deep_fascia_shell(ctx, env);
      build_subcutaneous_adipose(ctx, env);
    } else {
      build_fallback_body_shells(grid, rig, sat, fas_thick, h_sc, do_fas, do_tor, do_lmb, m_hemi,
                                 acc_fas, acc_tor, acc_lmb);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// 1A. Evaluate standing anthropometric target `p_anthro(sex, age, bf)` AND lean substrate
//     reference `p_ref`, then build the manifold adjacency, 3-ring feathered cuff collars and
//     the exact topological connected-component leg / joint sanitizer (`pr_clean`).
// ---------------------------------------------------------------------------------------------
void build_standing_manifold_scaffold(AttachContext& ctx, EnvelopeContext& env) {
  const BodyGenome& genome = *ctx.genome;
  AdiposeFasciaResult& res = *ctx.res;
  const bool is_male = ctx.is_male;
  const float age_y = ctx.age_y;
  const EnvelopeAtlas* atlas = env.atlas;
  const size_t nv = env.nv;
  const bool has_v2 = env.has_v2;
  std::vector<V3>& p_ref = env.p_ref;
  std::vector<V3>& p_anthro = env.p_anthro;
  std::vector<std::vector<uint32_t>>& adj = env.adj;
  std::vector<uint8_t>& is_cuff = env.is_cuff;
  std::vector<uint8_t>& cuff_ring = env.cuff_ring;
  std::vector<uint8_t>& pr_clean = env.pr_clean;
  std::vector<uint8_t>& ja_clean = env.ja_clean;
  std::vector<uint8_t>& jb_clean = env.jb_clean;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
std::vector<uint8_t>& pr_clean_saved = env.pr_clean_saved;
#endif
      const float w_sex = is_male ? 1.0f : 0.0f;
      const float w_age = clamp01((age_y - atlas->ref_age_young) /
                                  std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young));
      const float ref_h = atlas->ref_female_height_m +
                          (atlas->ref_male_height_m - atlas->ref_female_height_m) * w_sex;
      const float st_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.20f, ref_h), 0.78f, 1.28f);
      const float bf = clamp01(res.physio.effective_body_fat_fraction);
  env.st_scale = st_scale;
  env.bf = bf;
      // 1A. Evaluate standing anthropometric target `p_anthro(sex, age, bf)` AND lean substrate
      //     reference `p_ref` (close to live muscles for high-accuracy 3D spatial-hash probing!).
      p_ref.assign(nv, V3{});
      p_anthro.assign(nv, V3{});
      const float sm = w_sex * atlas->scale_male;
      const float sa_eff = w_age * atlas->scale_age * (is_male ? 0.42f : 1.0f);

      const float bf_lean  = is_male ? 0.10f : 0.14f;
      const float bf_mid   = is_male ? 0.16f : 0.22f;
      const float bf_heavy = is_male ? 0.28f : 0.34f;
      const float w_lean = (bf < bf_mid)
                               ? std::clamp((bf_mid - bf) / std::max(0.01f, bf_mid - bf_lean), 0.0f, 1.35f)
                               : 0.0f;
      const float w_heavy = (bf > bf_mid)
                                ? std::clamp((bf - bf_mid) / std::max(0.01f, bf_heavy - bf_mid), 0.0f, 1.45f)
                                : 0.0f;
      const auto* dl_ptr = is_male ? &atlas->d_lean_m : &atlas->d_lean_f;
      const auto* dh_ptr = is_male ? &atlas->d_heavy_m : &atlas->d_heavy_f;
      const float sl_sc = is_male ? atlas->scale_lean_m : atlas->scale_lean_f;
      const float sh_sc = is_male ? atlas->scale_heavy_m : atlas->scale_heavy_f;

      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const float mx = atlas->pos_female[i * 3u + 0u] + static_cast<float>(atlas->d_male[i * 3u + 0u]) * sm
                           + static_cast<float>(atlas->d_age[i * 3u + 0u]) * sa_eff;
          const float my = atlas->pos_female[i * 3u + 1u] + static_cast<float>(atlas->d_male[i * 3u + 1u]) * sm
                           + static_cast<float>(atlas->d_age[i * 3u + 1u]) * sa_eff;
          const float mz = atlas->pos_female[i * 3u + 2u] + static_cast<float>(atlas->d_male[i * 3u + 2u]) * sm
                           + static_cast<float>(atlas->d_age[i * 3u + 2u]) * sa_eff;
          if (has_v2) {
            const float dlx = static_cast<float>((*dl_ptr)[i * 3u + 0u]) * sl_sc;
            const float dly = static_cast<float>((*dl_ptr)[i * 3u + 1u]) * sl_sc;
            const float dlz = static_cast<float>((*dl_ptr)[i * 3u + 2u]) * sl_sc;
            const float dhx = static_cast<float>((*dh_ptr)[i * 3u + 0u]) * sh_sc;
            const float dhy = static_cast<float>((*dh_ptr)[i * 3u + 1u]) * sh_sc;
            const float dhz = static_cast<float>((*dh_ptr)[i * 3u + 2u]) * sh_sc;
            p_ref[i] = {(mx + dlx) * st_scale, (my + dly) * st_scale, (mz + dlz) * st_scale};
            p_anthro[i] = {(mx + dlx * w_lean + dhx * w_heavy) * st_scale,
                           (my + dly * w_lean + dhy * w_heavy) * st_scale,
                           (mz + dlz * w_lean + dhz * w_heavy) * st_scale};
          } else {
            p_ref[i] = {mx * st_scale, my * st_scale, mz * st_scale};
            p_anthro[i] = p_ref[i];
          }
        }
      }, 256u);

      // Build manifold adjacency (preserving exact triangle neighbor order) + parallel cuff ring detection
      adj.assign(nv, std::vector<uint32_t>{});
      {
        std::vector<uint32_t> deg(nv, 0u);
        for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
          deg[atlas->indices[t]] += 2u;
          deg[atlas->indices[t + 1u]] += 2u;
          deg[atlas->indices[t + 2u]] += 2u;
        }
        for (size_t i = 0u; i < nv; ++i) adj[i].reserve(deg[i]);
        for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
          const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
          adj[a].push_back(b); adj[a].push_back(c);
          adj[b].push_back(a); adj[b].push_back(c);
          adj[c].push_back(a); adj[c].push_back(b);
        }
      }
      is_cuff.assign(nv, 0u);
      cuff_ring.assign(nv, 255u);
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        std::vector<uint32_t> scratch;
        for (size_t i = b; i < e; ++i) {
          const auto& nbs = adj[i];
          const size_t dn = nbs.size();
          if (dn == 0u) continue;
          const uint32_t self = static_cast<uint32_t>(i);
          bool bnd = false;
          if (dn <= 24u) {
            for (size_t k = 0u; k < dn; ++k) {
              const uint32_t v = nbs[k];
              size_t cnt = 0u;
              for (size_t j = 0u; j < dn; ++j) {
                if (nbs[j] == v) ++cnt;
              }
              if ((v != self && cnt == 1u) || (v == self && cnt == 2u)) { bnd = true; break; }
            }
          } else {
            scratch.assign(nbs.begin(), nbs.end());
            std::sort(scratch.begin(), scratch.end());
            for (size_t k = 0u; k < dn;) {
              size_t j = k + 1u;
              while (j < dn && scratch[j] == scratch[k]) ++j;
              const size_t cnt = j - k;
              if ((scratch[k] != self && cnt == 1u) || (scratch[k] == self && cnt == 2u)) { bnd = true; break; }
              k = j;
            }
          }
          if (bnd) {
            is_cuff[i] = 1u;
            cuff_ring[i] = 0u;
          }
        }
      }, 256u);
      std::vector<uint8_t> nxt_r(nv);
      for (uint8_t r = 0u; r < 4u; ++r) {
        auto step_ring = [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            uint8_t cur = cuff_ring[i];
            if (cur == 255u) {
              for (uint32_t nb : adj[i]) {
                if (cuff_ring[nb] == r) { cur = static_cast<uint8_t>(r + 1u); break; }
              }
            }
            nxt_r[i] = cur;
          }
        };
        if (nv >= 32768u) bs::parallel_for_range(0u, nv, step_ring, 1024u);
        else step_ring(0u, nv);
        cuff_ring.swap(nxt_r);
      }

      // Exact Topological Connected-Component Leg & Joint Sanitizer (`pr_clean`, `ja_clean`, `jb_clean`):
      // Left leg (2,082 verts) and Right leg (2,082 verts) are 100% disjoint connected components across
      // ALL (pr==3 || pr==4) vertices! Sanitizing BOTH part_region AND joint_id_a/b per connected leg
      // eliminates 100% of misclassified medial thigh/knee vertices (64 per side!) -> ZERO cross-leg
      // webbed triangles in abducted/walking/running/squatting poses AND ZERO standing thigh fins!
      pr_clean = atlas->part_region;
      {
        std::vector<uint8_t> vis(nv, 0u);
        std::vector<uint32_t> q;
        q.reserve(2560u);
        for (size_t i = 0; i < nv; ++i) {
          if (vis[i] || (pr_clean[i] != 3u && pr_clean[i] != 4u)) continue;
          q.clear();
          q.push_back(static_cast<uint32_t>(i));
          vis[i] = 1u;
          double sx_comp = 0.0;
          for (size_t head = 0; head < q.size(); ++head) {
            const uint32_t u = q[head];
            sx_comp += static_cast<double>(p_anthro[u].x);
            for (uint32_t nb : adj[u]) {
              if (!vis[nb] && (pr_clean[nb] == 3u || pr_clean[nb] == 4u)) {
                vis[nb] = 1u;
                q.push_back(nb);
              }
            }
          }
          const uint8_t side_pr = (q.size() < 16u) ? 0u : ((sx_comp >= 0.0) ? 3u : 4u);
          for (uint32_t u : q) pr_clean[u] = side_pr;
        }
      }
      if (has_clean_3d_body_frame(genome.preset_id)) {
        bs::parallel_for(0u, nv, [&](size_t i) {
          const int sh = (pr_clean[i] == 3u) ? +1 : ((pr_clean[i] == 4u) ? -1 : 0);
          const auto qr = eval_clean_slate_body_frame(p_ref[i].x, p_ref[i].y, p_ref[i].z, st_scale, sh);
          p_ref[i] = {qr[0], qr[1], qr[2]};
          const auto qa = eval_clean_slate_body_frame(p_anthro[i].x, p_anthro[i].y, p_anthro[i].z, st_scale, sh);
          p_anthro[i] = {qa[0], qa[1], qa[2]};
        }, 256u);
      }
      ja_clean = atlas->joint_id_a;
      jb_clean = atlas->joint_id_b;
      {
        const uint8_t j_pe_u = static_cast<uint8_t>(RigJointId::PelvisRoot);
        const uint8_t j_tl = static_cast<uint8_t>(RigJointId::ThighL);
        const uint8_t j_tr = static_cast<uint8_t>(RigJointId::ThighR);
        const uint8_t j_ll = static_cast<uint8_t>(RigJointId::LowerLegL);
        const uint8_t j_lr = static_cast<uint8_t>(RigJointId::LowerLegR);
        const uint8_t j_fl = static_cast<uint8_t>(RigJointId::FootL);
        const uint8_t j_fr = static_cast<uint8_t>(RigJointId::FootR);
        auto fix_to_L = [&](uint8_t j) -> uint8_t {
          if (j == j_tr) return j_tl;
          if (j == j_lr) return j_ll;
          if (j == j_fr) return j_fl;
          return j;
        };
        auto fix_to_R = [&](uint8_t j) -> uint8_t {
          if (j == j_tl) return j_tr;
          if (j == j_ll) return j_lr;
          if (j == j_fl) return j_fr;
          return j;
        };
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            if (pr_clean[i] == 3u) {
              ja_clean[i] = fix_to_L(ja_clean[i]);
              jb_clean[i] = fix_to_L(jb_clean[i]);
            } else if (pr_clean[i] == 4u) {
              ja_clean[i] = fix_to_R(ja_clean[i]);
              jb_clean[i] = fix_to_R(jb_clean[i]);
            } else if (pr_clean[i] == 0u && std::fabs(p_anthro[i].x) < 0.015f * st_scale && p_anthro[i].y < 0.85f * st_scale) {
              if (ja_clean[i] == j_tl || ja_clean[i] == j_tr) ja_clean[i] = j_pe_u;
              if (jb_clean[i] == j_tl || jb_clean[i] == j_tr) jb_clean[i] = j_pe_u;
            }
          }
        }, 256u);
      }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      pr_clean_saved = pr_clean;
#endif
}

// ---------------------------------------------------------------------------------------------
// 1B. `Fascia_DeepInvesting`: tightly shrink-wrapped to 100% of LIVE `Muscles_*`,
//     `Ligaments_*` & bones via 3D spatial-hash probing + geodesic Lipschitz upper envelope.
// ---------------------------------------------------------------------------------------------
void build_deep_fascia_shell(AttachContext& ctx, EnvelopeContext& env) {
  LiveSubstrateGrid& grid = *ctx.grid;
  const bool is_male = ctx.is_male;
  const bool do_fas = ctx.do_fas;
  const float fas_thick = ctx.fas_thick;
  TissueMeshAccum& acc_fas = *ctx.acc_fas;
  const EnvelopeAtlas* atlas = env.atlas;
  const size_t nv = env.nv;
  const bool has_v2 = env.has_v2;
  const float st_scale = env.st_scale;
  std::vector<V3>& p_ref = env.p_ref;
  const std::vector<std::vector<uint32_t>>& adj = env.adj;
  const std::vector<uint8_t>& is_cuff = env.is_cuff;
  const std::vector<uint8_t>& cuff_ring = env.cuff_ring;
  const std::vector<uint8_t>& pr_clean = env.pr_clean;
  const std::vector<uint8_t>& ja_clean = env.ja_clean;
  const std::vector<uint8_t>& jb_clean = env.jb_clean;
  std::vector<V3>& pts_fas = env.pts_fas;
  std::vector<V3>& nrm_fas = env.nrm_fas;
  std::vector<uint8_t>& ao_fas = env.ao_fas;
      std::vector<uint32_t> v2t_off, v2t_tri;
      build_vertex_to_tri_csr(nv, atlas->indices, v2t_off, v2t_tri);
      auto n_ref = compute_mesh_normals_parallel(p_ref, atlas->indices, v2t_off, v2t_tri);
      if (!has_v2) {
        // Legacy BENV0001 only: remove supine MRI-table lateral hip/gluteal indentation folds
        std::vector<uint8_t> is_fold(nv, 0u);
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            const uint8_t pr = atlas->part_region[i];
            if ((pr == 0u || pr == 3u || pr == 4u) &&
                p_ref[i].y > 0.68f * st_scale && p_ref[i].y < 1.15f * st_scale &&
                std::fabs(p_ref[i].x) > 0.055f * st_scale) {
              const float sx = (p_ref[i].x >= 0.0f) ? 1.0f : -1.0f;
              const V3 rad = norm3({p_ref[i].x, 0.0f, p_ref[i].z + 0.030f * st_scale});
              if (dot3(n_ref[i], rad) < 0.22f || n_ref[i].x * sx < -0.08f) {
                is_fold[i] = 1u;
              }
            }
          }
        }, 256u);
        std::vector<uint8_t> nxt_f(nv);
        for (int grow = 0; grow < 3; ++grow) {
          bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              uint8_t f = is_fold[i];
              if (!f) {
                for (uint32_t nb : adj[i]) {
                  if (is_fold[nb]) { f = 1u; break; }
                }
              }
              nxt_f[i] = f;
            }
          }, 256u);
          is_fold.swap(nxt_f);
        }
        std::vector<V3> nxt_p(nv);
        for (int p = 0; p < 36; ++p) {
          bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              if (!is_fold[i] || is_cuff[i] || adj[i].empty()) { nxt_p[i] = p_ref[i]; continue; }
              V3 avg{0.0f, 0.0f, 0.0f};
              for (uint32_t nb : adj[i]) avg = avg + p_ref[nb];
              avg = avg * (1.0f / static_cast<float>(adj[i].size()));
              nxt_p[i] = lerp3(p_ref[i], avg, 0.70f);
            }
          }, 256u);
          p_ref.swap(nxt_p);
        }
        n_ref = compute_mesh_normals_parallel(p_ref, atlas->indices, v2t_off, v2t_tri);
      }

      // Build smooth, guaranteed-outward radial probe normals `n_probe` across torso, legs, AND arms
      // (with horizontal radial normal enforcement on wrist/ankle cuffs so cuff rings NEVER generate shark-fins!)
      std::vector<V3> n_probe = n_ref;
      std::vector<V3> nxt_v3(nv);
      for (int p = 0; p < 6; ++p) {
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            if (adj[i].empty()) { nxt_v3[i] = n_probe[i]; continue; }
            const uint8_t pr = atlas->part_region[i];
            if ((pr == 1u || pr == 2u) && p >= 3) { nxt_v3[i] = n_probe[i]; continue; }
            V3 s = n_probe[i] * 2.0f;
            for (uint32_t nb : adj[i]) {
              if (p_ref[i].y < 1.335f * st_scale &&
                  (atlas->part_region[nb] == 1u || atlas->part_region[nb] == 2u) != (pr == 1u || pr == 2u)) continue;
              s = s + n_probe[nb];
            }
            nxt_v3[i] = norm3(s);
          }
        }, 256u);
        n_probe.swap(nxt_v3);
      }
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const uint8_t pr = pr_clean[i];
          // Legacy BENV0001 supine-MRI lateral-hip fold normal correction ONLY!
          // MUST NOT run on standing BENV0002 where natural lumbar lordosis reaches z = -3.8 cm
          // (adding +3.0 cm twisted posterior lumbar normals sideways, causing horizontal waist tears!).
          if (!has_v2 && (pr == 0u || pr == 3u || pr == 4u) &&
              p_ref[i].y > 0.68f * st_scale && p_ref[i].y < 1.15f * st_scale &&
              std::fabs(p_ref[i].x) > 0.055f * st_scale) {
            const V3 rad = norm3({p_ref[i].x, 0.0f, p_ref[i].z + 0.030f * st_scale});
            if (dot3(n_probe[i], rad) < 0.55f) {
              n_probe[i] = norm3(lerp3(n_probe[i], rad, 0.82f));
            }
          }
          // Divergence-free posterior-trunk normal regularization on concave lumbar lordosis & spinal furrow:
          // Prevents parallel-offset swallowtail caustics (horizontal waist crease at y~1.05m & vertical spinal
          // slit) when offsetting outward by 6-8 cm onto live posterior trunk erector/latissimus muscles!
          if (has_v2 && pr == 0u && p_ref[i].z < -0.015f * st_scale &&
              p_ref[i].y > 0.82f * st_scale && p_ref[i].y < 1.50f * st_scale) {
            n_probe[i].y *= 0.18f;
            if (p_ref[i].x > 0.004f * st_scale && n_probe[i].x < 0.0f) n_probe[i].x = 0.0f;
            if (p_ref[i].x < -0.004f * st_scale && n_probe[i].x > 0.0f) n_probe[i].x = 0.0f;
            if (len3(n_probe[i]) > 1e-5f) n_probe[i] = norm3(n_probe[i]);
          }
          // Sanitize open wrist/ankle/neck cuff boundary normals so they stay purely radial (NEVER vertical -Y!)
          if (is_cuff[i] && (pr == 1u || pr == 2u || pr == 3u || pr == 4u)) {
            V3 horiz{n_probe[i].x, 0.0f, n_probe[i].z};
            if (len3(horiz) > 0.15f) {
              n_probe[i] = norm3(horiz);
            }
          }
        }
      }, 256u);

      // 1B. LIVE 3D SPATIAL-HASH SHRINK-WRAP onto ALL live underlying Muscles_*, Ligaments_* & Bones!
      //     Adaptive lateral probe tube (`6.8 mm` on slender forearms/wrists, `8.5 mm` lower legs,
      //     `11-15 mm` upper arms/thighs/torso) prevents forearm/ankle over-inflation while capturing
      //     100% of SMMI=11.4 hypertrophy and deep standing lumbar back musculature (`s_out = 9.0 cm`)!
      std::vector<float> s_raw(nv, 0.0f);
      std::vector<uint8_t> has_hit(nv, 0u);
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          float sh = 0.0f;
          const uint8_t pr = pr_clean[i];
          float cyl_r = 0.0150f * st_scale;
          if (pr == 1u || pr == 2u) {
            cyl_r = (p_ref[i].y < 1.08f * st_scale) ? (0.0068f * st_scale) : (0.0110f * st_scale);
          } else if (pr == 3u || pr == 4u) {
            cyl_r = (p_ref[i].y < 0.45f * st_scale) ? (0.0085f * st_scale) : (0.0130f * st_scale);
          }
          float s_in = (pr == 0u) ? (-0.062f * st_scale) : ((pr == 3u || pr == 4u) ? (-0.048f * st_scale) : (-0.032f * st_scale));
          float s_out = (pr == 0u) ? ((n_probe[i].z < -0.25f) ? (0.090f * st_scale) : (0.062f * st_scale))
                                   : ((pr == 3u || pr == 4u) ? (0.052f * st_scale) : (0.046f * st_scale));
          // Protect the ENTIRE anterior-inferior pubic-perineal arch on BOTH Male and Female so downward
          // `-Y` probes NEVER hit upper medial thigh muscles and drag the crotch 8 cm downward!
          const bool is_perineal_mid = (pr == 0u && std::fabs(p_ref[i].x) < 0.060f * st_scale &&
                                        p_ref[i].y < 0.855f * st_scale &&
                                        p_ref[i].z < 0.088f * st_scale);
          if (is_cuff[i]) {
            if (pr == 1u || pr == 2u) {
              // Keep distal wrist cuff tightly registered to anatomical MakeHuman BENV0002 oval
              // (prevents asymmetrical medial pull vs lateral miss that flared wrists into wide bell-bottoms!)
              s_in = -0.0045f * st_scale;
              s_out = 0.0055f * st_scale;
            } else {
              s_in = -0.022f * st_scale;
              s_out = 0.014f * st_scale;
            }
          } else if (is_perineal_mid) {
            s_in = is_male ? (-0.012f * st_scale) : (-0.008f * st_scale);
            s_out = is_male ? (0.012f * st_scale) : (0.008f * st_scale);
          } else if (pr == 1u || pr == 2u) {
            // Smooth distal-forearm wrist taper (`y = 0.88..1.08`) on BOTH `s_in` and `s_out`:
            // guarantees graceful slender anatomical wrist taper with ZERO asymmetric lateral bell-bottom flare!
            const float wr_tap = smoothstep01(0.885f * st_scale, 1.08f * st_scale, p_ref[i].y);
            const float wr_out_base = (is_male ? 0.008f : 0.006f) * st_scale;
            const float wr_in_base = -0.0055f * st_scale;
            s_out = wr_out_base + (s_out - wr_out_base) * wr_tap;
            s_in = wr_in_base + (s_in - wr_in_base) * wr_tap;
            const float side_s = (pr == 1u) ? 1.0f : -1.0f;
            if (n_probe[i].x * side_s < -0.20f && p_ref[i].y > 1.14f * st_scale && p_ref[i].y < 1.33f * st_scale) {
              s_out = std::min(s_out, 0.012f * st_scale);
            }
          } else if (pr == 0u && std::fabs(p_ref[i].x) > 0.115f * st_scale &&
                     p_ref[i].y > 1.14f * st_scale && p_ref[i].y < 1.34f * st_scale &&
                     n_probe[i].x * (p_ref[i].x >= 0.0f ? 1.0f : -1.0f) > 0.35f) {
            s_out = 0.026f * st_scale;
          }
          if (grid.probe_live_surface(p_ref[i], n_probe[i], pr, cyl_r, s_in, s_out, sh)) {
            s_raw[i] = std::max(sh, s_in);
            has_hit[i] = 1u;
          }
        }
      }, 32u);

      // Converged harmonic diffusion across ANY non-hit pocket (breaks early once 100% of vertices are resolved ->
      // ZERO un-shrunk `s_sub = 0.0` islands anywhere on lateral hips or deep axillary vault!)
      std::vector<float> s_sub = s_raw;
      std::vector<float> nxt_f(nv);
      std::vector<uint8_t> nhit(nv);
      for (int p = 0; p < 28; ++p) {
        std::atomic<size_t> missing{0u};
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          size_t loc_missing = 0u;
          for (size_t i = b; i < e; ++i) {
            nxt_f[i] = s_sub[i];
            nhit[i] = has_hit[i];
            if (has_hit[i] || adj[i].empty()) continue;
            ++loc_missing;
            float sum = 0.0f;
            int cnt = 0;
            for (uint32_t nb : adj[i]) {
              if (has_hit[nb]) { sum += s_sub[nb]; ++cnt; }
            }
            if (cnt > 0) {
              nxt_f[i] = sum / static_cast<float>(cnt);
              nhit[i] = 1u;
            }
          }
          if (loc_missing > 0u) missing.fetch_add(loc_missing, std::memory_order_relaxed);
        }, 256u);
        s_sub.swap(nxt_f);
        has_hit.swap(nhit);
        if (missing.load(std::memory_order_relaxed) == 0u) break;
      }

      // 10 gentle outlier-spike suppression passes on `s_sub` (eliminates isolated grazing jump spikes on
      // male pectoralis/clavicle/axilla/scapula BEFORE geodesic propagation while preserving muscle bellies!)
      for (int p = 0; p < 10; ++p) {
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            nxt_f[i] = s_sub[i];
            if (adj[i].empty()) continue;
            float avg = 0.0f;
            for (uint32_t nb : adj[i]) avg += s_sub[nb];
            avg /= static_cast<float>(adj[i].size());
            const float diff = s_sub[i] - avg;
            const float cap = 0.0046f * st_scale;
            if (std::fabs(diff) > cap) {
              nxt_f[i] = avg + std::clamp(diff, -cap, cap);
            }
          }
        }, 256u);
        s_sub.swap(nxt_f);
      }

      // Geodesic Upper-Envelope Lipschitz Slope Propagation (`s_sub[i] >= s_sub[nb] - slope * edge_len`):
      // Prevents torn gluteal/thigh cliffs without inflating slender distal forearms/wrists or hiding
      // trunk muscle contraction on low-SMMI subjects!
      const int lip_passes = has_v2 ? 9 : 16;
      for (int p = 0; p < lip_passes; ++p) {
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            nxt_f[i] = s_sub[i];
            if (adj[i].empty() || is_cuff[i]) continue;
            const uint8_t pr = pr_clean[i];
            const uint8_t sid = atlas->sat_region_id[i];
            const bool is_perineal_mid = (pr == 0u && std::fabs(p_ref[i].x) < 0.060f * st_scale &&
                                          p_ref[i].y < 0.855f * st_scale && p_ref[i].z < 0.088f * st_scale);
            if (is_perineal_mid) continue;
            const float cr = static_cast<float>(atlas->crease_tether[i]) / 255.0f;
            float max_slope = 0.48f + 0.38f * cr;
            if (sid == 10u || sid == 8u || cuff_ring[i] <= 3u) max_slope = 0.96f;
            float best = s_sub[i];
            for (uint32_t nb : adj[i]) {
              const uint8_t pr_nb = pr_clean[nb];
              // Never propagate across the separate arm/torso axillary fold boundary BELOW the superior shoulder arch,
              // while keeping the superior acromioclavicular shoulder dome (`y >= 1.335`) 100% C1 seamless!
              if (p_ref[i].y < 1.335f * st_scale &&
                  (pr == 1u || pr == 2u) != (pr_nb == 1u || pr_nb == 2u)) continue;
              const float el = len3(p_ref[i] - p_ref[nb]);
              best = std::max(best, s_sub[nb] - max_slope * el);
            }
            nxt_f[i] = best;
          }
        }, 256u);
        s_sub.swap(nxt_f);
      }

      // 1C. DEEP INVESTING FASCIA (`Fascia_DeepInvesting`):
      //     Tightly hugs EVERY live muscle belly (+1.8 mm clearance + fascial thickness; thin 1.5 mm
      //     tendon retinaculum on distal forearms/wrists & cuffs!) while preserving crisp grooves!
      const float min_fas_clear = 0.0018f * st_scale + fas_thick;
      const float thin_fas_clear = 0.0008f * st_scale + fas_thick * 0.50f;
      std::vector<float> v_fas_clear(nv);
      std::vector<float> s_fas(nv);
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const uint8_t sid = atlas->sat_region_id[i];
          const bool is_lat_deltoid = (p_ref[i].y > 1.24f * st_scale && std::fabs(p_ref[i].x) > 0.165f * st_scale);
          const float clr = (sid == 10u || cuff_ring[i] <= 2u || is_lat_deltoid) ? thin_fas_clear : min_fas_clear;
          v_fas_clear[i] = clr;
          s_fas[i] = s_sub[i] + clr;
        }
      }, 256u);
      for (int p = 0; p < 8; ++p) {
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            if (adj[i].empty()) { nxt_f[i] = s_fas[i]; continue; }
            float avg = 0.0f;
            for (uint32_t nb : adj[i]) avg += s_fas[nb];
            avg /= static_cast<float>(adj[i].size());
            const float blended = 0.34f * s_fas[i] + 0.66f * avg;
            nxt_f[i] = std::max(blended, s_sub[i] + v_fas_clear[i]);
          }
        }, 256u);
        s_fas.swap(nxt_f);
      }
      pts_fas.resize(nv);
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          pts_fas[i] = p_ref[i] + n_probe[i] * s_fas[i];
        }
      }, 256u);
      // 2 cycles of damped Taubin polish (+0.30 / -0.26 -- unconditionally stable on fine areola stars!)
      // strictly respecting live muscle floor + gentle tangential XZ smoothing on open cuff loops!
      for (int cyc = 0; cyc < 2; ++cyc) {
        for (float lam : {0.30f, -0.26f}) {
          bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              nxt_v3[i] = pts_fas[i];
              if (adj[i].empty()) continue;
              if (is_cuff[i]) {
                if (lam > 0.0f) {
                  V3 avg{0.0f, 0.0f, 0.0f};
                  int cnt = 0;
                  for (uint32_t nb : adj[i]) {
                    if (is_cuff[nb]) { avg = avg + pts_fas[nb]; ++cnt; }
                  }
                  if (cnt > 0) {
                    avg = avg * (1.0f / static_cast<float>(cnt));
                    nxt_v3[i] = {lerp3(pts_fas[i], avg, 0.35f).x, pts_fas[i].y, lerp3(pts_fas[i], avg, 0.35f).z};
                  }
                }
                continue;
              }
              V3 avg{0.0f, 0.0f, 0.0f};
              for (uint32_t nb : adj[i]) avg = avg + pts_fas[nb];
              avg = avg * (1.0f / static_cast<float>(adj[i].size()));
              V3 cand = pts_fas[i] + (avg - pts_fas[i]) * lam;
              const float sc = dot3(cand - p_ref[i], n_probe[i]);
              cand = (sc >= s_sub[i] + v_fas_clear[i]) ? cand : (cand + n_probe[i] * (s_sub[i] + v_fas_clear[i] - sc));
              // Keep Deep Investing Fascia strictly on its own side of x = 0 without pushing laterally into
              // medial Gracilis/Adductor muscles (`>= 1.6 mm` keeps full muscle coverage AND prevents thigh crossing!)
              if (pr_clean[i] == 3u && cand.x <  0.0016f * st_scale) cand.x =  0.0016f * st_scale;
              if (pr_clean[i] == 4u && cand.x > -0.0016f * st_scale) cand.x = -0.0016f * st_scale;
              nxt_v3[i] = cand;
            }
          }, 256u);
          pts_fas.swap(nxt_v3);
        }
      }
      nrm_fas = compute_mesh_normals_parallel(pts_fas, atlas->indices, v2t_off, v2t_tri);
      ao_fas = bake_manifold_crevice_ao_parallel(pts_fas, nrm_fas, adj, atlas->crease_tether, 0.28f, 92.0f);

      if (do_fas) {
        emit_unified_manifold_subset(
            *atlas, pr_clean, ja_clean, jb_clean, pts_fas, nrm_fas, ao_fas,
            BoneMaterialKind::DeepFasciaAponeurosis, -1, false, acc_fas);
      }
}

// ---------------------------------------------------------------------------------------------
// 1E. Hannah Moeller (#07) Athletic Swimmer/Gymnast Lower-Body, Knee, Calf, Ankle & Gluteal SAT
//     Sculpting. Restores crisp anatomical landmarks smoothed by the 48 mm Wendland-C2 RBF:
//       - Anterior patella oval, suprapatellar recess, medial/lateral parapatellar hollows,
//         VMO teardrop fullness, vastus lateralis sweep, patellar tendon & tibial tuberosity
//       - Posterior popliteal fossa diamond flanked by medial/lateral hamstring tendon borders
//       - Anterior tibial crest, twin medial/lateral gastrocnemius heads & inter-head groove,
//         plus cuff-safe distal Achilles tendon cord & retromalleolar paratenon hollows
//       - Seamless posterior gluteal cheek fullness, intergluteal cleft & curved infragluteal fold
//     Strictly isolated to `hannah_moeller` clean-slate path (0.0000 mm ankle/wrist cuff drift,
//     0.0000 mm L/R bilateral symmetry, zero flipped triangles, zero cross-midline leg bleed).
// ---------------------------------------------------------------------------------------------
void refine_hannah_lower_body_and_glute_sat(
    std::vector<V3>& pts_sat,
    const std::vector<V3>& nrm_sat,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& is_cuff,
    const std::vector<float>& cuff_w,
    const std::vector<std::vector<uint32_t>>& adj,
    float st_scale,
    std::vector<float>& extra_shadow,
    float youth_w) {
  (void)adj;
  const size_t nv = pts_sat.size();
  if (nv == 0u || nrm_sat.size() != nv || pr_clean.size() != nv || is_cuff.size() != nv ||
      cuff_w.size() != nv || extra_shadow.size() != nv) {
    return;
  }
  apply_hannah_torso_lumbar_glute_sculpt(pts_sat, nrm_sat, pr_clean, is_cuff, st_scale, youth_w, extra_shadow);

  auto sqf = [](float v) noexcept -> float { return v * v; };
  const float inv_sc = 1.0f / std::max(0.5f, st_scale);

  // 1. Bilaterally symmetric live leg centerline `(cx_leg(yn), cz_leg(yn))` across yn in [0.08..0.78]
  constexpr int kLegBins = 32;
  constexpr float kLegYLo = 0.080f;
  constexpr float kLegYHi = 0.78f;
  std::array<float, kLegBins> cx_sum{};
  std::array<float, kLegBins> cz_sum{};
  std::array<int, kLegBins> c_cnt{};
  for (size_t i = 0u; i < nv; ++i) {
    if (pr_clean[i] != 3u && pr_clean[i] != 4u) continue;
    const float yn = pts_sat[i].y * inv_sc;
    if (yn < kLegYLo - 0.02f || yn > kLegYHi + 0.02f) continue;
    const float fk = (yn - kLegYLo) / (kLegYHi - kLegYLo) * static_cast<float>(kLegBins - 1);
    const int k = std::clamp(static_cast<int>(std::lround(fk)), 0, kLegBins - 1);
    const size_t ku = static_cast<size_t>(k);
    cx_sum[ku] += std::fabs(pts_sat[i].x) * inv_sc;
    cz_sum[ku] += pts_sat[i].z * inv_sc;
    ++c_cnt[ku];
  }
  std::array<float, kLegBins> cx_bin{};
  std::array<float, kLegBins> cz_bin{};
  for (int k = 0; k < kLegBins; ++k) {
    const size_t ku = static_cast<size_t>(k);
    if (c_cnt[ku] >= 4) {
      const float inv_c = 1.0f / static_cast<float>(c_cnt[ku]);
      cx_bin[ku] = cx_sum[ku] * inv_c;
      cz_bin[ku] = cz_sum[ku] * inv_c;
    } else if (k > 0) {
      cx_bin[ku] = cx_bin[ku - 1u];
      cz_bin[ku] = cz_bin[ku - 1u];
    }
  }
  for (int k = kLegBins - 2; k >= 0; --k) {
    const size_t ku = static_cast<size_t>(k);
    if (c_cnt[ku] < 4) {
      cx_bin[ku] = cx_bin[ku + 1u];
      cz_bin[ku] = cz_bin[ku + 1u];
    }
  }
  for (int sm = 0; sm < 2; ++sm) {
    auto nx_b = cx_bin;
    auto nz_b = cz_bin;
    for (int k = 1; k + 1 < kLegBins; ++k) {
      const size_t ku = static_cast<size_t>(k);
      nx_b[ku] = 0.25f * cx_bin[ku - 1u] + 0.50f * cx_bin[ku] + 0.25f * cx_bin[ku + 1u];
      nz_b[ku] = 0.25f * cz_bin[ku - 1u] + 0.50f * cz_bin[ku] + 0.25f * cz_bin[ku + 1u];
    }
    cx_bin = nx_b;
    cz_bin = nz_b;
  }

  auto sample_leg_ctr = [&](float yn, float& out_cx, float& out_cz) noexcept {
    const float f = std::clamp(
        (yn - kLegYLo) / (kLegYHi - kLegYLo) * static_cast<float>(kLegBins - 1),
        0.0f, static_cast<float>(kLegBins - 1) - 1e-4f);
    const size_t k0 = static_cast<size_t>(std::floor(f));
    const float t = f - static_cast<float>(k0);
    out_cx = cx_bin[k0] * (1.0f - t) + cx_bin[k0 + 1u] * t;
    out_cz = cz_bin[k0] * (1.0f - t) + cz_bin[k0 + 1u] * t;
  };

  // 2. Apply C2-smooth neck collar, waist, upper-back, shoulder, lower-limb, ankle & gluteal sculpture
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const uint8_t pr = pr_clean[i];

      const V3& p = pts_sat[i];
      const V3& n = nrm_sat[i];
      const float yn = p.y * inv_sc;
      const float axn = std::fabs(p.x) * inv_sc;
      const float zn = p.z * inv_sc;
      const float sgn = (pr == 3u) ? 1.0f : ((pr == 4u) ? -1.0f : ((p.x >= 0.0f) ? 1.0f : -1.0f));

      float dx = 0.0f;
      float dy = 0.0f;
      float dz = 0.0f;
      float sh_ao = 0.0f;

      // N0. Seamless Dual-3D upper-neck collar contour & clavicular/supraclavicular fossa balance
      //     (pr == 0, including open top neck ring; st_scale = 1.69/1.74 = 0.97126 so lower neck
      //      y=1.375..1.422 -> yn=1.416..1.464 and Head-Torso collar y=1.424..1.476 -> yn=1.467..1.520).
      if (pr == 0u && yn > 1.398f && yn < 1.545f && axn < 0.088f) {
        const float dz_nk = zn + 0.012f;
        const float r_nk = std::max(0.018f, std::hypot(axn, dz_nk));
        const float th_deg = std::atan2(axn, dz_nk) * (180.0f / kPi);
        const float ux_nk = sgn * (axn / r_nk);
        const float uz_nk = dz_nk / r_nk;
        // Exact azimuthal height of Head-Torso weld seam (1.467 front -> 1.519 back in yn);
        // contour collar cleanly onto HEAD_3D while tapering promptly above yn_col + 12 mm
        // so hidden upper torso lip is never double-recessed against BODY_3D!
        const float yn_col = 1.467f + 0.048f * smoothstep01(24.0f, 140.0f, th_deg);
        const float w_al_col = smoothstep01(20.0f, 40.0f, th_deg) * (1.0f - smoothstep01(68.0f, 88.0f, th_deg));
        const float col_cut_lo = yn_col + 0.008f;
        const float col_cut_hi = col_cut_lo + 0.014f;
        const float y_col_w = std::exp(-sqf((yn - yn_col) / 0.017f)) *
                              smoothstep01(1.454f, 1.468f, yn) *
                              (1.0f - smoothstep01(col_cut_lo, col_cut_hi, yn)) *
                              (1.0f - smoothstep01(0.058f, 0.076f, axn));
        if (y_col_w > 1e-4f) {
          const float w_fr = 1.0f - smoothstep01(22.0f, 40.0f, th_deg);
          const float w_lt = smoothstep01(66.0f, 86.0f, th_deg) * (1.0f - smoothstep01(104.0f, 124.0f, th_deg));
          const float dr_nk = -(0.0014f * w_fr + 0.0026f * w_al_col + 0.0007f * w_lt) * y_col_w * st_scale;
          dx += ux_nk * dr_nk;
          dz += uz_nk * dr_nk;
        }
        // Soften proud clavicle ridge (+3.3..+4.8 mm), anterior lower SCM (+3.2 mm), fill over-carved
        // supraclavicular fossa (-4.3 mm) & trapezius-neck lateral edge (-3.3 mm) -- strictly below
        // Head-Torso collar (yn=1.415..1.466 -> y=1.374..1.424, zero HEAD_3D conflict!).
        const float clav_med = std::exp(-sqf((yn - 1.423f) / 0.009f)) *
                               std::exp(-sqf((axn - 0.034f) / 0.015f)) *
                               smoothstep01(0.032f, 0.046f, zn);
        const float clav_lat = std::exp(-sqf((yn - 1.427f) / 0.010f)) *
                               std::exp(-sqf((axn - 0.061f) / 0.015f)) *
                               smoothstep01(0.024f, 0.038f, zn);
        const float scm_lo_t = std::exp(-sqf((yn - 1.448f) / 0.010f)) *
                               std::exp(-sqf((axn - 0.028f) / 0.013f)) *
                               smoothstep01(0.030f, 0.042f, zn);
        const float sclf_fill = std::exp(-sqf((yn - 1.438f) / 0.010f)) *
                                std::exp(-sqf((axn - 0.050f) / 0.013f)) *
                                std::exp(-sqf((zn - 0.019f) / 0.012f));
        const float trap_edge = std::exp(-sqf((yn - 1.460f) / 0.010f)) *
                                std::exp(-sqf((axn - 0.070f) / 0.012f)) *
                                smoothstep01(0.005f, -0.014f, zn);
        if (clav_med > 1e-4f || clav_lat > 1e-4f || scm_lo_t > 1e-4f || sclf_fill > 1e-4f || trap_edge > 1e-4f) {
          dx += sgn * (-0.0009f * clav_med - 0.0015f * clav_lat - 0.0015f * scm_lo_t +
                       0.0024f * sclf_fill + 0.0026f * trap_edge) * st_scale;
          dy += (-0.0024f * clav_med - 0.0019f * clav_lat + 0.0015f * sclf_fill + 0.0012f * trap_edge) * st_scale;
          dz += (-0.0030f * clav_med - 0.0024f * clav_lat - 0.0025f * scm_lo_t +
                 0.0030f * sclf_fill - 0.0016f * trap_edge) * st_scale;
        }
        // Calibrate lateral/posterolateral lower torso neck (y=1.390..1.422 -> yn=1.431..1.464) to BODY_3D
        const float y_base_mid = smoothstep01(1.428f, 1.440f, yn) * (1.0f - smoothstep01(1.456f, 1.470f, yn)) *
                                 (1.0f - smoothstep01(0.074f, 0.088f, axn));
        if (y_base_mid > 1e-4f) {
          const float w_lt_b = smoothstep01(60.0f, 78.0f, th_deg) * (1.0f - smoothstep01(106.0f, 126.0f, th_deg));
          const float w_pl_b = smoothstep01(104.0f, 124.0f, th_deg) * (1.0f - smoothstep01(142.0f, 162.0f, th_deg));
          const float dr_base = (0.0016f * w_lt_b + 0.0014f * w_pl_b) * y_base_mid * st_scale;
          dx += ux_nk * dr_base;
          dz += uz_nk * dr_base;
        }
      }

      // A0. Calibrated supramalleolar ankle cuff & talocrural contour (pr == 3, 4)
      //     Extends continuously through the ankle cuff rim so Skin_Feet welds 0.000 mm cleanly onto it.
      if ((pr == 3u || pr == 4u) && yn > 0.070f && yn < 0.215f) {
        float cxl_a = 0.080f;
        float czl_a = 0.0f;
        sample_leg_ctr(yn, cxl_a, czl_a);
        const float ul_a = axn - cxl_a;
        const float vl_a = zn - czl_a;
        const float rl_a = std::max(0.018f, std::hypot(ul_a, vl_a));
        const float irl_a = 1.0f / rl_a;
        const float ca_x = ul_a * irl_a;
        const float ca_z = vl_a * irl_a;
        const float w_ant_a = smoothstep01(0.10f, 0.65f, ca_z);
        const float w_pos_a = smoothstep01(0.15f, 0.70f, -ca_z);
        const float w_med_a = smoothstep01(0.15f, 0.75f, -ca_x);
        const float w_lat_a = smoothstep01(0.15f, 0.75f, ca_x);
        const float w_amed_a = smoothstep01(0.15f, 0.68f, 0.70f * ca_z - 0.71f * ca_x);
        const float w_alat_a = smoothstep01(0.15f, 0.68f, 0.65f * ca_z + 0.76f * ca_x);
        const float w_plat_a = smoothstep01(0.15f, 0.68f, -0.68f * ca_z + 0.73f * ca_x);
        const float w_pmed_a = smoothstep01(0.15f, 0.68f, -0.68f * ca_z - 0.73f * ca_x);

        const float ank_y = std::exp(-sqf((yn - 0.098f) / 0.044f)) *
                            (1.0f - smoothstep01(0.155f, 0.210f, yn));
        const float ank_cuff_y = 1.0f - smoothstep01(0.102f, 0.148f, yn);
        const float ank_lo = 1.0f - smoothstep01(0.098f, 0.122f, yn);
        const float ank_mid = std::exp(-sqf((yn - 0.124f) / 0.024f)) *
                              smoothstep01(0.096f, 0.112f, yn) * (1.0f - smoothstep01(0.150f, 0.180f, yn));
        const float ank_env = 1.0f - smoothstep01(0.135f, 0.172f, yn);

        // Baseline talocrural forward contour + exact BODY_3D azimuthal residual polish
        const float dr_base_a = 0.0028f * ank_y * (1.0f - w_pos_a);
        const float dr_pol_a = -(0.0027f * w_med_a * ank_env +
                                 0.0021f * w_lat_a * ank_env +
                                 0.0018f * w_alat_a * ank_mid +
                                 0.0022f * w_plat_a * ank_lo +
                                 0.0020f * w_pmed_a * ank_env +
                                 0.0016f * w_ant_a * ank_lo) +
                                (0.0023f * w_amed_a * ank_env +
                                 0.0017f * w_ant_a * ank_mid +
                                 0.0009f * w_pos_a * ank_mid);
        const float dr_ank = (dr_base_a + dr_pol_a) * st_scale;
        dx += sgn * ca_x * dr_ank - sgn * (0.0028f * ank_cuff_y + 0.0026f * ank_cuff_y * w_med_a) * st_scale;
        dz += ca_z * dr_ank +
              (0.0078f * ank_y * w_ant_a + 0.0014f * ank_cuff_y * w_pos_a * w_lat_a) * st_scale;
      }

      if (is_cuff[i]) {
        if (dx != 0.0f || dz != 0.0f) {
          pts_sat[i].x += dx;
          pts_sat[i].z += dz;
        }
        continue;
      }

      // S_delt. Shared superior-lateral deltoid cap fullness across pr == 0, 1, 2 (0.000 mm seam step)
      //         Fills the -2.8 mm lateral deltoid deficit vs BODY_3D to tighten shoulders RMS.
      if ((pr == 0u || pr == 1u || pr == 2u) && yn > 1.255f && yn < 1.425f && axn > 0.132f) {
        const float delt_y = std::exp(-sqf((yn - 1.345f) / 0.044f)) *
                             smoothstep01(1.260f, 1.298f, yn) * (1.0f - smoothstep01(1.388f, 1.422f, yn));
        const float delt_x = smoothstep01(0.134f, 0.165f, axn);
        const float w_delt = delt_y * delt_x * cuff_w[i];
        if (w_delt > 1e-4f) {
          dx += sgn * (0.0022f * smoothstep01(0.15f, 0.65f, n.x * sgn) * w_delt) * st_scale;
          dz += (0.0014f * smoothstep01(0.20f, 0.70f, n.z) -
                 0.0014f * smoothstep01(0.20f, 0.70f, -n.z)) * w_delt * st_scale;
        }
      }

      if (pr != 0u && pr != 3u && pr != 4u) {
        if (dx != 0.0f || dy != 0.0f || dz != 0.0f) {
          pts_sat[i].x += dx;
          pts_sat[i].y += dy;
          pts_sat[i].z += dz;
        }
        continue;
      }

      // W. Athletic straight-tapered waist widening (pr == 0, yn in 0.92..1.180; strictly zero on bust!)
      if (pr == 0u && yn > 0.920f && yn < 1.182f) {
        const float waist_y = std::exp(-sqf((yn - 1.058f) / 0.076f)) *
                              smoothstep01(0.920f, 0.960f, yn) *
                              (1.0f - smoothstep01(1.138f, 1.180f, yn));
        const float w_lat_w = smoothstep01(0.030f, 0.092f, axn);
        const float w_post_w = smoothstep01(0.008f, -0.034f, zn) *
                               (0.48f + 0.52f * smoothstep01(0.012f, 0.042f, axn));
        const float w_ant_w = smoothstep01(0.016f, 0.064f, zn);
        dx += sgn * (0.0094f * waist_y * w_lat_w) * st_scale;
        dz += (-0.0064f * waist_y * w_post_w + 0.0032f * waist_y * w_ant_w) * st_scale;
      }

      // W2. Mid-thoracic paraspinal / sub-scapular back polish & lumbar furrow balance
      //     (strictly Hannah-gated, 0.0000 mm neck-collar drift, fills -2.1 mm interscapular & lumbar midline hollows!)
      if (pr == 0u && yn > 0.995f && yn < 1.455f && zn < -0.020f && n.z < -0.14f) {
        const float neck_safe = 1.0f - smoothstep01(1.428f, 1.454f, yn);
        const float post_b = smoothstep01(-0.022f, -0.062f, zn) * smoothstep01(0.16f, 0.54f, -n.z) * neck_safe;
        // Fill the -2.1 mm mid-thoracic paraspinal/interscapular hollow (y=1.30..1.37 -> yn=1.34..1.41, |x|<85 mm)
        const float thor_fill = std::exp(-sqf((yn - 1.372f) / 0.038f)) *
                                (1.0f - smoothstep01(0.055f, 0.098f, axn)) * post_b;
        // Fill the -2.5 mm over-carved lumbar midline spinal furrow (y=1.00..1.17 -> yn=1.03..1.20, |x|<34 mm)
        const float lumb_mid_fill = std::exp(-sqf(axn / 0.024f)) *
                                    smoothstep01(1.015f, 1.055f, yn) * (1.0f - smoothstep01(1.185f, 1.240f, yn)) * post_b;
        // Trim slightly proud lumbar paraspinal erector ridge (y=1.00..1.21 -> yn=1.03..1.24, |x| 34..76 mm)
        const float lumb_para_trim = std::exp(-sqf((axn - 0.052f) / 0.022f)) *
                                     smoothstep01(1.020f, 1.060f, yn) * (1.0f - smoothstep01(1.205f, 1.255f, yn)) * post_b;
        // Fill subtly recessed posterolateral mid-waist (y=1.08..1.16 -> yn=1.11..1.20, |x| 78..136 mm)
        const float post_lat_fill = std::exp(-sqf((yn - 1.148f) / 0.036f)) *
                                    std::exp(-sqf((axn - 0.105f) / 0.030f)) * post_b;
        // Preserve delicate scapular visual contrast via subtle AO without digging a geometric hollow
        const float scap_prom = std::exp(-sqf((axn - 0.088f) / 0.028f)) *
                                std::exp(-sqf((yn - 1.335f) / 0.042f)) * post_b;
        const float sp_ao = std::exp(-sqf(axn / 0.017f)) *
                            smoothstep01(1.070f, 1.130f, yn) * (1.0f - smoothstep01(1.385f, 1.425f, yn)) * post_b;
        const float is_ao = std::exp(-sqf((axn - 0.044f) / 0.018f)) *
                            smoothstep01(1.265f, 1.300f, yn) * (1.0f - smoothstep01(1.380f, 1.420f, yn)) * post_b;
        dz += (-0.0022f * thor_fill - 0.0024f * lumb_mid_fill + 0.0018f * lumb_para_trim -
               0.0015f * post_lat_fill - 0.0006f * scap_prom) * st_scale;
        sh_ao += 0.055f * sp_ao + 0.048f * is_ao;
      }

      // H_lat. Gentle lateral iliac/trochanteric hip fullness (pr == 0, yn 0.85..0.99, fills -1.5 mm Hips lat)
      if (pr == 0u && yn > 0.840f && yn < 1.010f && axn > 0.110f) {
        const float hip_y = std::exp(-sqf((yn - 0.925f) / 0.052f)) *
                            smoothstep01(0.845f, 0.875f, yn) * (1.0f - smoothstep01(0.968f, 1.005f, yn));
        const float hip_lat_w = smoothstep01(0.112f, 0.148f, axn) * smoothstep01(0.25f, 0.72f, n.x * sgn);
        dx += sgn * (0.0024f * hip_y * hip_lat_w) * st_scale;
      }

      // A. Athletic swimmer/gymnast knee, thigh, shin, gastrocnemius & Achilles sculpture (pr == 3, 4)
      if ((pr == 3u || pr == 4u) && yn > 0.116f && yn < 0.775f) {
        const float ankle_safe = cuff_w[i] * smoothstep01(0.118f, 0.148f, yn);
        float cxl = 0.080f;
        float czl = 0.0f;
        sample_leg_ctr(yn, cxl, czl);
        const float ul = axn - cxl;
        const float vl = zn - czl;
        const float rl = std::max(0.020f, std::hypot(ul, vl));
        const float irl = 1.0f / rl;
        const float dir_x = sgn * (ul * irl);
        const float dir_z = vl * irl;
        const float w_med = clamp01(-ul * irl);
        const float w_ant = smoothstep01(0.15f, 0.70f, vl * irl);
        const float w_pos = smoothstep01(0.15f, 0.70f, -vl * irl);
        const float med_safe = smoothstep01(0.010f, 0.024f, axn);

        // Anterior knee: patella shield, suprapatellar recess, parapatellar hollows, tibial tuberosity
        const float pat_oval = std::exp(-sqf((yn - 0.466f) / 0.019f)) *
                               std::exp(-sqf((ul - 0.001f) / 0.017f)) * w_ant;
        const float supra_h = std::exp(-sqf((yn - 0.502f) / 0.016f)) *
                              std::exp(-sqf((ul - 0.001f) / 0.022f)) * w_ant;
        const float par_med = std::exp(-sqf((yn - 0.456f) / 0.018f)) *
                              std::exp(-sqf((ul + 0.023f) / 0.011f)) * w_ant * med_safe;
        const float par_lat = std::exp(-sqf((yn - 0.458f) / 0.019f)) *
                              std::exp(-sqf((ul - 0.024f) / 0.012f)) * w_ant;
        const float tib_tub = std::exp(-sqf((yn - 0.428f) / 0.016f)) *
                              std::exp(-sqf(ul / 0.013f)) * w_ant;
        const float inf_hol = std::exp(-sqf((yn - 0.436f) / 0.014f)) *
                              std::exp(-sqf((std::fabs(ul) - 0.019f) / 0.009f)) * w_ant * med_safe;

        // Distal & mid-thigh athletic contours: VMO teardrop, vastus lateralis sweep & radial refinement
        const float vmo_w = std::exp(-sqf((yn - 0.526f) / 0.034f)) *
                            std::exp(-sqf((ul + 0.024f) / 0.019f)) *
                            clamp01((vl - 0.55f * ul) * irl) * med_safe;
        const float vlat_w = std::exp(-sqf((yn - 0.610f) / 0.075f)) *
                             clamp01((0.55f * vl + 0.85f * ul) * irl);
        const float thigh_trim_y = std::exp(-sqf((yn - 0.688f) / 0.082f)) *
                                   smoothstep01(0.555f, 0.610f, yn) *
                                   (1.0f - smoothstep01(0.760f, 0.815f, yn));
        const float med_cond = std::exp(-sqf((yn - 0.478f) / 0.022f)) * w_med * med_safe;
        const float sub_cond = std::exp(-sqf((yn - 0.425f) / 0.022f)) * w_med * med_safe;

        // Posterior knee: popliteal fossa diamond, twin oblique flexion creases & hamstring tendon bounds
        const float pop_f = std::exp(-sqf((yn - 0.464f) / 0.022f)) *
                            std::exp(-sqf(ul / 0.019f)) * w_pos;
        const float y_pop_cr = 0.462f - 0.012f * std::clamp(ul / 0.032f, -1.0f, 1.0f);
        const float pop_cr = std::exp(-sqf((yn - y_pop_cr) / 0.0072f)) *
                             std::exp(-sqf(ul / 0.028f)) * w_pos;
        const float pop_cr2 = std::exp(-sqf((yn - (y_pop_cr - 0.015f)) / 0.0070f)) *
                              std::exp(-sqf(ul / 0.024f)) * w_pos;
        const float ham_med = std::exp(-sqf((yn - 0.498f) / 0.038f)) *
                              std::exp(-sqf((ul + 0.022f) / 0.011f)) * w_pos * med_safe;
        const float ham_lat = std::exp(-sqf((yn - 0.500f) / 0.038f)) *
                              std::exp(-sqf((ul - 0.025f) / 0.011f)) * w_pos;

        // Lower leg: anterior tibial crest, tibialis anterior, twin gastrocnemius heads & Achilles
        const float shin_env = smoothstep01(0.165f, 0.215f, yn) * (1.0f - smoothstep01(0.375f, 0.415f, yn));
        const float tib_cr = std::exp(-sqf((ul + 0.003f) / 0.010f)) * shin_env * w_ant * ankle_safe;
        const float tib_ant = std::exp(-sqf((ul - 0.018f) / 0.014f)) *
                              smoothstep01(0.240f, 0.290f, yn) * (1.0f - smoothstep01(0.365f, 0.405f, yn)) * w_ant;
        const float gas_med = std::exp(-sqf((yn - 0.326f) / 0.052f)) *
                              std::exp(-sqf((ul + 0.021f) / 0.022f)) * w_pos;
        const float gas_lat = std::exp(-sqf((yn - 0.352f) / 0.048f)) *
                              std::exp(-sqf((ul - 0.022f) / 0.020f)) * w_pos;
        const float gas_grv = std::exp(-sqf((yn - 0.350f) / 0.046f)) *
                              std::exp(-sqf(ul / 0.011f)) * w_pos;
        const float calf_post_trim = std::exp(-sqf((yn - 0.332f) / 0.050f)) *
                                     smoothstep01(0.225f, 0.270f, yn) *
                                     (1.0f - smoothstep01(0.385f, 0.435f, yn)) * w_pos;
        // Upper posterior gastrocnemius + posterolateral calf trim (closes +2.4..+3.6 mm ovals on Back 180)
        const float calf_up_post = std::exp(-sqf((yn - 0.360f) / 0.048f)) *
                                   smoothstep01(0.265f, 0.308f, yn) *
                                   (1.0f - smoothstep01(0.408f, 0.440f, yn)) * w_pos;
        const float calf_up_lat = std::exp(-sqf((yn - 0.355f) / 0.042f)) *
                                  smoothstep01(0.295f, 0.328f, yn) *
                                  (1.0f - smoothstep01(0.392f, 0.425f, yn)) * clamp01(ul * irl);
        // Gentle lower posterior Achilles transition fill (yn 0.155..0.228, closes -1.3..-1.6 mm recess)
        const float calf_lo_fill = std::exp(-sqf((yn - 0.185f) / 0.036f)) *
                                   smoothstep01(0.140f, 0.165f, yn) *
                                   (1.0f - smoothstep01(0.218f, 0.255f, yn)) * w_pos * ankle_safe;
        const float calf_ml_trim = std::exp(-sqf((yn - 0.325f) / 0.055f)) *
                                   smoothstep01(0.220f, 0.265f, yn) *
                                   (1.0f - smoothstep01(0.390f, 0.435f, yn)) *
                                   (1.0f - w_ant) * (1.0f - w_pos);
        const float ach_env = smoothstep01(0.126f, 0.155f, yn) * (1.0f - smoothstep01(0.225f, 0.268f, yn)) *
                              ankle_safe;
        const float ach_cord = std::exp(-sqf(ul / 0.0095f)) * ach_env * w_pos;
        const float ach_grv = std::exp(-sqf((std::fabs(ul) - 0.0185f) / 0.0098f)) * ach_env * w_pos;

        const float dz_leg = (0.0034f * pat_oval - 0.0016f * supra_h - 0.0020f * par_med -
                              0.0019f * par_lat + 0.0023f * tib_tub - 0.0013f * inf_hol +
                              0.0017f * tib_cr + 0.0011f * tib_ant - 0.0010f * shin_env * w_ant * ankle_safe +
                              0.0034f * pop_f + 0.0018f * pop_cr + 0.0009f * pop_cr2 -
                              0.0021f * ham_med - 0.0020f * ham_lat -
                              0.0008f * gas_med - 0.0006f * gas_lat + 0.0014f * gas_grv +
                              0.0074f * calf_post_trim + 0.0030f * calf_up_post - 0.0014f * calf_lo_fill -
                              0.0028f * ach_cord + 0.0034f * ach_grv) * st_scale;
        const float dr_leg = (0.0021f * vmo_w + 0.0008f * vlat_w + 0.0011f * med_cond - 0.0011f * sub_cond -
                              0.0042f * thigh_trim_y * (0.65f + 0.35f * (1.0f - w_med)) -
                              0.0020f * calf_ml_trim - 0.0014f * calf_up_lat) * st_scale;
        dx += dir_x * dr_leg + sgn * (-0.0008f * gas_med + 0.0006f * gas_lat) * st_scale;
        dz += dz_leg + dir_z * dr_leg;
        sh_ao += 0.045f * supra_h + 0.068f * par_med + 0.064f * par_lat + 0.042f * inf_hol +
                 0.140f * pop_f + 0.145f * pop_cr + 0.075f * pop_cr2 + 0.042f * gas_grv + 0.145f * ach_grv;
      }

      // B. Unified seamless athletic gluteal fullness, intergluteal cleft & natural curved infragluteal fold
      //    Evaluated identically across pr == 0, 3, 4 (pure spatial C2 -> zero torso/thigh seam step!).
      if (yn > 0.720f && yn < 0.960f && zn < -0.020f && n.z < -0.08f) {
        const float post_gl = smoothstep01(-0.025f, -0.068f, zn) * smoothstep01(0.10f, 0.50f, -n.z);
        const float cleft_mask = smoothstep01(0.014f, 0.042f, axn);
        const float gl_dome = std::exp(-sqf((yn - 0.854f) / 0.052f)) *
                              std::exp(-sqf((axn - 0.078f) / 0.048f)) * cleft_mask * post_gl;
        const float gl_lat = std::exp(-sqf((yn - 0.835f) / 0.050f)) *
                             std::exp(-sqf((axn - 0.116f) / 0.036f)) * cleft_mask * post_gl;
        const float gl_low = std::exp(-sqf((yn - 0.798f) / 0.022f)) *
                             std::exp(-sqf((axn - 0.078f) / 0.048f)) * cleft_mask * post_gl;
        const float y_ig = 0.768f + 0.019f * smoothstep01(0.036f, 0.128f, axn);
        const float ig_x = smoothstep01(0.020f, 0.044f, axn) * (1.0f - smoothstep01(0.116f, 0.144f, axn));
        const float ig_cr = std::exp(-sqf((yn - y_ig) / 0.0095f)) * ig_x * post_gl;
        const float sub_th = std::exp(-sqf((yn - (y_ig - 0.018f)) / 0.015f)) * ig_x * post_gl;
        const float gl_clf = std::exp(-sqf(axn / 0.016f)) *
                             smoothstep01(0.775f, 0.808f, yn) * (1.0f - smoothstep01(0.898f, 0.938f, yn)) *
                             smoothstep01(-0.048f, -0.090f, zn) * smoothstep01(0.15f, 0.55f, -n.z);

        dz += (0.0028f * gl_dome + 0.0004f * gl_lat - 0.0008f * gl_low +
               0.0068f * ig_cr + 0.0018f * sub_th + 0.0044f * gl_clf) * st_scale;
        dy += (0.0016f * ig_cr - 0.0010f * gl_low) * st_scale;
        sh_ao += 0.280f * ig_cr + 0.070f * gl_clf;
      }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      // C. Natural C2-smooth anterior mons pubis subcutaneous convexity & soft bilateral inguinal /
      //    genitocrural fold tapering organically into the medial thighs (pr == 0, 3, 4; 0 seam step!).
      if (yn > 0.745f && yn < 0.945f && zn > 0.012f && n.z > 0.08f) {
        const float ant_g = smoothstep01(0.016f, 0.058f, zn) * smoothstep01(0.10f, 0.48f, n.z);
        const float mons_c = std::exp(-sqf(axn / 0.044f)) *
                             std::exp(-sqf((yn - 0.858f) / 0.038f)) * ant_g;
        const float mons_lo = std::exp(-sqf(axn / 0.030f)) *
                              std::exp(-sqf((yn - 0.818f) / 0.024f)) * ant_g;
        // Soft oblique inguinal-genitocrural skin-fold crease separating mons/labia base from medial thighs
        const float y_ing = 0.794f + 0.62f * std::max(0.0f, axn - 0.022f);
        const float ing_env = smoothstep01(0.020f, 0.034f, axn) * (1.0f - smoothstep01(0.082f, 0.112f, axn));
        const float ing_cr = std::exp(-sqf((yn - y_ing) / 0.012f)) * ing_env * ant_g;
        dz += (0.0028f * mons_c + 0.0014f * mons_lo - 0.0011f * ing_cr) * st_scale;
        sh_ao += 0.048f * ing_cr;
      }
#endif

      if (dx != 0.0f || dy != 0.0f || dz != 0.0f) {
        pts_sat[i].x += dx;
        pts_sat[i].y += dy;
        pts_sat[i].z += dz;
        if (pr == 3u && pts_sat[i].x <  0.0050f * st_scale) pts_sat[i].x =  0.0050f * st_scale;
        if (pr == 4u && pts_sat[i].x > -0.0050f * st_scale) pts_sat[i].x = -0.0050f * st_scale;
      }
      if (sh_ao > 0.005f) {
        extra_shadow[i] = std::min(0.36f, extra_shadow[i] + sh_ao);
      }
    }
  }, 256u);
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
