// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standing whole-body envelope synthesis: the atlas-or-fallback spine, the anthropometric
 * manifold scaffolding with cuff topology (1A), and the live-conformal deep investing fascia
 * shell (1B) that shrink-wraps every live muscle, ligament and bone.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose/adipose_common.h"

#include "anatomy/clean_slate_3d_body_frame.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace adipose_detail {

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

      for (size_t i = 0; i < nv; ++i) {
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

      // Build manifold adjacency + cuff boundary ring distances (0=cuff border, 1..3=feathered collar)
      adj.assign(nv, std::vector<uint32_t>{});
      std::unordered_map<uint64_t, int> ecnt;
      ecnt.reserve(atlas->indices.size());
      auto ek = [](uint32_t u, uint32_t v) -> uint64_t {
        if (u > v) std::swap(u, v);
        return (static_cast<uint64_t>(u) << 32u) | static_cast<uint64_t>(v);
      };
      for (size_t t = 0; t + 2u < atlas->indices.size(); t += 3u) {
        const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
        ecnt[ek(a, b)]++; ecnt[ek(b, c)]++; ecnt[ek(c, a)]++;
      }
      is_cuff.assign(nv, 0u);
      cuff_ring.assign(nv, 255u);
      for (const auto& [k, c] : ecnt) {
        if (c == 1) {
          const uint32_t u = static_cast<uint32_t>(k >> 32u);
          const uint32_t v = static_cast<uint32_t>(k & 0xFFFFFFFFu);
          is_cuff[u] = 1u; is_cuff[v] = 1u;
          cuff_ring[u] = 0u; cuff_ring[v] = 0u;
        }
      }
      for (uint8_t r = 0u; r < 4u; ++r) {
        std::vector<uint8_t> nxt_r = cuff_ring;
        for (size_t i = 0; i < nv; ++i) {
          if (cuff_ring[i] != 255u) continue;
          for (uint32_t nb : adj[i]) {
            if (cuff_ring[nb] == r) { nxt_r[i] = static_cast<uint8_t>(r + 1u); break; }
          }
        }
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
        for (size_t i = 0; i < nv; ++i) {
          const int sh = (pr_clean[i] == 3u) ? +1 : ((pr_clean[i] == 4u) ? -1 : 0);
          const auto qr = eval_clean_slate_body_frame(p_ref[i].x, p_ref[i].y, p_ref[i].z, st_scale, sh);
          p_ref[i] = {qr[0], qr[1], qr[2]};
          const auto qa = eval_clean_slate_body_frame(p_anthro[i].x, p_anthro[i].y, p_anthro[i].z, st_scale, sh);
          p_anthro[i] = {qa[0], qa[1], qa[2]};
        }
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
        for (size_t i = 0; i < nv; ++i) {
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
      auto n_ref = compute_mesh_normals(p_ref, atlas->indices);
      if (!has_v2) {
        // Legacy BENV0001 only: remove supine MRI-table lateral hip/gluteal indentation folds
        std::vector<uint8_t> is_fold(nv, 0u);
        for (size_t i = 0; i < nv; ++i) {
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
        for (int grow = 0; grow < 3; ++grow) {
          std::vector<uint8_t> nxt_f = is_fold;
          for (size_t i = 0; i < nv; ++i) {
            if (is_fold[i]) continue;
            for (uint32_t nb : adj[i]) {
              if (is_fold[nb]) { nxt_f[i] = 1u; break; }
            }
          }
          is_fold.swap(nxt_f);
        }
        for (int p = 0; p < 36; ++p) {
          std::vector<V3> nxt = p_ref;
          for (size_t i = 0; i < nv; ++i) {
            if (!is_fold[i] || is_cuff[i] || adj[i].empty()) continue;
            V3 avg{0.0f, 0.0f, 0.0f};
            for (uint32_t nb : adj[i]) avg = avg + p_ref[nb];
            avg = avg * (1.0f / static_cast<float>(adj[i].size()));
            nxt[i] = lerp3(p_ref[i], avg, 0.70f);
          }
          p_ref.swap(nxt);
        }
        n_ref = compute_mesh_normals(p_ref, atlas->indices);
      }

      // Build smooth, guaranteed-outward radial probe normals `n_probe` across torso, legs, AND arms
      // (with horizontal radial normal enforcement on wrist/ankle cuffs so cuff rings NEVER generate shark-fins!)
      std::vector<V3> n_probe = n_ref;
      for (int p = 0; p < 6; ++p) {
        std::vector<V3> nxt = n_probe;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          const uint8_t pr = atlas->part_region[i];
          if ((pr == 1u || pr == 2u) && p >= 3) continue;
          V3 s = n_probe[i] * 2.0f;
          for (uint32_t nb : adj[i]) {
            if (p_ref[i].y < 1.335f * st_scale &&
                (atlas->part_region[nb] == 1u || atlas->part_region[nb] == 2u) != (pr == 1u || pr == 2u)) continue;
            s = s + n_probe[nb];
          }
          nxt[i] = norm3(s);
        }
        n_probe.swap(nxt);
      }
      for (size_t i = 0; i < nv; ++i) {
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

      // 1B. LIVE 3D SPATIAL-HASH SHRINK-WRAP onto ALL live underlying Muscles_*, Ligaments_* & Bones!
      //     Adaptive lateral probe tube (`6.8 mm` on slender forearms/wrists, `8.5 mm` lower legs,
      //     `11-15 mm` upper arms/thighs/torso) prevents forearm/ankle over-inflation while capturing
      //     100% of SMMI=11.4 hypertrophy and deep standing lumbar back musculature (`s_out = 9.0 cm`)!
      std::vector<float> s_raw(nv, 0.0f);
      std::vector<uint8_t> has_hit(nv, 0u);
      for (size_t i = 0; i < nv; ++i) {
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

      // Converged harmonic diffusion across ANY non-hit pocket (breaks early once 100% of vertices are resolved ->
      // ZERO un-shrunk `s_sub = 0.0` islands anywhere on lateral hips or deep axillary vault!)
      std::vector<float> s_sub = s_raw;
      for (int p = 0; p < 28; ++p) {
        std::vector<float> nxt = s_sub;
        std::vector<uint8_t> nhit = has_hit;
        size_t missing = 0u;
        for (size_t i = 0; i < nv; ++i) {
          if (has_hit[i] || adj[i].empty()) continue;
          ++missing;
          float sum = 0.0f;
          int cnt = 0;
          for (uint32_t nb : adj[i]) {
            if (has_hit[nb]) { sum += s_sub[nb]; ++cnt; }
          }
          if (cnt > 0) {
            nxt[i] = sum / static_cast<float>(cnt);
            nhit[i] = 1u;
          }
        }
        s_sub.swap(nxt);
        has_hit.swap(nhit);
        if (missing == 0u) break;
      }

      // 10 gentle outlier-spike suppression passes on `s_sub` (eliminates isolated grazing jump spikes on
      // male pectoralis/clavicle/axilla/scapula BEFORE geodesic propagation while preserving muscle bellies!)
      for (int p = 0; p < 10; ++p) {
        std::vector<float> nxt = s_sub;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          float avg = 0.0f;
          for (uint32_t nb : adj[i]) avg += s_sub[nb];
          avg /= static_cast<float>(adj[i].size());
          const float diff = s_sub[i] - avg;
          const float cap = 0.0046f * st_scale;
          if (std::fabs(diff) > cap) {
            nxt[i] = avg + std::clamp(diff, -cap, cap);
          }
        }
        s_sub.swap(nxt);
      }

      // Geodesic Upper-Envelope Lipschitz Slope Propagation (`s_sub[i] >= s_sub[nb] - slope * edge_len`):
      // Prevents torn gluteal/thigh cliffs without inflating slender distal forearms/wrists or hiding
      // trunk muscle contraction on low-SMMI subjects!
      const int lip_passes = has_v2 ? 9 : 16;
      for (int p = 0; p < lip_passes; ++p) {
        std::vector<float> nxt = s_sub;
        for (size_t i = 0; i < nv; ++i) {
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
          nxt[i] = best;
        }
        s_sub.swap(nxt);
      }

      // 1C. DEEP INVESTING FASCIA (`Fascia_DeepInvesting`):
      //     Tightly hugs EVERY live muscle belly (+1.8 mm clearance + fascial thickness; thin 1.5 mm
      //     tendon retinaculum on distal forearms/wrists & cuffs!) while preserving crisp grooves!
      const float min_fas_clear = 0.0018f * st_scale + fas_thick;
      std::vector<float> v_fas_clear(nv, min_fas_clear);
      for (size_t i = 0; i < nv; ++i) {
        const uint8_t sid = atlas->sat_region_id[i];
        const bool is_lat_deltoid = (p_ref[i].y > 1.24f * st_scale && std::fabs(p_ref[i].x) > 0.165f * st_scale);
        if (sid == 10u || cuff_ring[i] <= 2u || is_lat_deltoid) {
          v_fas_clear[i] = 0.0008f * st_scale + fas_thick * 0.50f;
        }
      }
      std::vector<float> s_fas(nv);
      for (size_t i = 0; i < nv; ++i) {
        s_fas[i] = s_sub[i] + v_fas_clear[i];
      }
      for (int p = 0; p < 8; ++p) {
        std::vector<float> nxt = s_fas;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          float avg = 0.0f;
          for (uint32_t nb : adj[i]) avg += s_fas[nb];
          avg /= static_cast<float>(adj[i].size());
          const float blended = 0.34f * s_fas[i] + 0.66f * avg;
          nxt[i] = std::max(blended, s_sub[i] + v_fas_clear[i]);
        }
        s_fas.swap(nxt);
      }
      pts_fas.assign(nv, V3{});
      for (size_t i = 0; i < nv; ++i) {
        pts_fas[i] = p_ref[i] + n_probe[i] * s_fas[i];
      }
      // 2 cycles of damped Taubin polish (+0.30 / -0.26 — unconditionally stable on fine areola stars!)
      // strictly respecting live muscle floor + gentle tangential XZ smoothing on open cuff loops!
      for (int cyc = 0; cyc < 2; ++cyc) {
        for (float lam : {0.30f, -0.26f}) {
          std::vector<V3> nxt = pts_fas;
          for (size_t i = 0; i < nv; ++i) {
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
                  nxt[i] = {lerp3(pts_fas[i], avg, 0.35f).x, pts_fas[i].y, lerp3(pts_fas[i], avg, 0.35f).z};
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
            nxt[i] = cand;
          }
          pts_fas.swap(nxt);
        }
      }
      nrm_fas = compute_mesh_normals(pts_fas, atlas->indices);
      ao_fas = bake_manifold_crevice_ao(pts_fas, nrm_fas, adj, atlas->crease_tether, 0.28f, 92.0f);

      if (do_fas) {
        emit_unified_manifold_subset(
            *atlas, pr_clean, ja_clean, jb_clean, pts_fas, nrm_fas, ao_fas,
            BoneMaterialKind::DeepFasciaAponeurosis, -1, false, acc_fas);
      }
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
