// SPDX-License-Identifier: AGPL-3.0-only
/**
 * FULL-edition layer builders, compiled only when `BS_EDITION_FULL == 1`:
 *   - `append_verified_grid_surface`: `n_u x n_v` parametric surface grid with explicitly
 *     checked outward CCW winding, smooth area-weighted normals and organic baked AO.
 *   - `build_adult_perineal_genital_layer`: high-resolution external perineal & genital
 *     anatomy (`Adipose_PerinealGenital`, `FMA20462`) dynamically anchored to the LIVE
 *     sculpted `pts_sat_intact` perineal arch, strictly adults 18-95y.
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

#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace adipose_detail {

// ---------------------------------------------------------------------------------------------
// FULL edition only (`BS_EDITION_FULL == 1`): verified parametric grid surfaces and the
// high-resolution clinical adult external perineal & genital adipose-mucosal anatomy.
// ---------------------------------------------------------------------------------------------
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
/// Emits a smooth `n_u x n_v` parametric surface grid with mathematically verified outward CCW winding
/// (against explicit per-vertex outward reference vectors `out_refs`), smooth area-weighted normals,
/// organic baked AO, and fixed topology (`morph=1, rig=1` invariance across sex/age/BF/phenotypes!).
void append_verified_grid_surface(
    TissueMeshAccum& acc,
    const std::vector<V3>& pts,
    const std::vector<V3>& out_refs,
    const std::vector<uint8_t>& aos,
    int n_u,
    int n_v,
    bool wrap_v,
    BoneMaterialKind mat,
    uint8_t j_a,
    uint8_t j_b,
    float w_a,
    const V3& fiber_dir,
    bool is_collapsed) {
  const size_t nv = static_cast<size_t>(n_u * n_v);
  if (pts.size() != nv || out_refs.size() != nv || aos.size() != nv) return;
  const int v_quads = wrap_v ? n_v : (n_v - 1);
  if (n_u < 2 || v_quads < 1) return;

  // Auto-detect winding consistency against `out_refs` when active (guaranteed outward CCW under GL_CULL_FACE!)
  double winding_dot = 0.0;
  if (!is_collapsed) {
    for (int iu = 0; iu + 1 < n_u; ++iu) {
      for (int iv = 0; iv < v_quads; ++iv) {
        const int ivn = (iv + 1) % n_v;
        const size_t a = static_cast<size_t>(iu * n_v + iv);
        const size_t b = static_cast<size_t>(iu * n_v + ivn);
        const size_t c = static_cast<size_t>((iu + 1) * n_v + iv);
        const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
        const V3 ravg = out_refs[a] + out_refs[b] + out_refs[c];
        winding_dot += static_cast<double>(dot3(fn, ravg));
      }
    }
  }
  const bool flip_w = (!is_collapsed && winding_dot < 0.0);

  std::vector<V3> nrms(nv, {0.0f, 0.0f, 0.0f});
  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((n_u - 1) * v_quads * 6));
  const uint32_t v_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);

  for (int iu = 0; iu + 1 < n_u; ++iu) {
    for (int iv = 0; iv < v_quads; ++iv) {
      const int ivn = (iv + 1) % n_v;
      const uint32_t a = static_cast<uint32_t>(iu * n_v + iv);
      const uint32_t b = static_cast<uint32_t>(iu * n_v + ivn);
      const uint32_t c = static_cast<uint32_t>((iu + 1) * n_v + iv);
      const uint32_t d = static_cast<uint32_t>((iu + 1) * n_v + ivn);
      const uint32_t q_fwd[6] = {a, b, d, a, d, c};
      const uint32_t q_rev[6] = {a, d, b, a, c, d};
      const uint32_t* qt = flip_w ? q_rev : q_fwd;
      for (int t = 0; t < 2; ++t) {
        const uint32_t t0 = qt[t * 3 + 0], t1 = qt[t * 3 + 1], t2 = qt[t * 3 + 2];
        const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
        nrms[t0] = nrms[t0] + fn;
        nrms[t1] = nrms[t1] + fn;
        nrms[t2] = nrms[t2] + fn;
        tris.push_back(v_base + t0);
        tris.push_back(v_base + t1);
        tris.push_back(v_base + t2);
      }
    }
  }

  const uint8_t mat_u8 = static_cast<uint8_t>(mat);
  const auto f_oct = encode_oct_fiber_i8(fiber_dir.x, fiber_dir.y, fiber_dir.z);
  for (size_t i = 0; i < nv; ++i) {
    const V3 vn = (len3(nrms[i]) > 1e-9f) ? norm3(nrms[i]) : norm3(out_refs[i]);
    acc.mesh.positions.push_back(pts[i].x); acc.mesh.positions.push_back(pts[i].y); acc.mesh.positions.push_back(pts[i].z);
    acc.mesh.normals.push_back(vn.x);       acc.mesh.normals.push_back(vn.y);       acc.mesh.normals.push_back(vn.z);
    acc.mesh.vertex_ao.push_back(aos[i]);
    acc.mesh.vertex_material.push_back(mat_u8);
    acc.mesh.vertex_joint_id.push_back(j_a);
    acc.mesh.vertex_joint_id_b.push_back(j_b);
    acc.mesh.vertex_joint_w_a.push_back(w_a);
    acc.mesh.vertex_fiber_oct.push_back(f_oct[0]);
    acc.mesh.vertex_fiber_oct.push_back(f_oct[1]);
  }
  acc.mesh.indices.insert(acc.mesh.indices.end(), tris.begin(), tris.end());
}

/// Synthesizes high-resolution (`~1.2-1.8 mm`) FULL-edition adult external perineal & genital anatomy
/// (`Adipose_PerinealGenital`, `FMA20462`), dynamically anchored to the LIVE sculpted `pts_sat_intact`
/// perineal arch & anterior pubic surface with exact `morph=1, rig=1` invariance across sex/age/BF/phenotypes!
/// Clinical references (strictly adults 18-95y):
///   - Female: Lloyd 2005 (BJOG, n=50), Kreklau 2018 (BJOG, n=657), PMC12941697 (2026 labia minora meta-analysis)
///   - Male:   Veale et al. 2015 (BJU Int, n=15,521)
size_t build_adult_perineal_genital_layer(
    TissueMeshAccum& acc,
    const std::vector<V3>& pts_sat_intact,
    const std::vector<uint8_t>& pr_clean,
    const V3& sym_c,
    const V3& pelv_c,
    bool is_male,
    float age_y,
    float st_scale,
    const BodyPhenotypeParams& ph,
    uint8_t j_pe) {
  size_t structs_built = 0u;
  const V3 collapse_ctr = pelv_c;
  const size_t n_sat = pts_sat_intact.size();
  const bool has_pr = (pr_clean.size() == n_sat);

  // Query live standing perineal arch & anterior pubic contour STRICTLY from torso/pelvis (`pr_clean == 0`)
  // so medial thigh vertices (`pr_clean == 3/4`) NEVER pull the vulva or scrotum downward between the thighs!
  auto sample_arch_y = [&](float z_q, float fallback_y) -> float {
    float min_y = 1e9f;
    bool hit = false;
    for (size_t i = 0; i < n_sat; ++i) {
      if (has_pr && pr_clean[i] != 0u) continue;
      const auto& p = pts_sat_intact[i];
      if (std::fabs(p.x) > 0.022f * st_scale) continue;
      if (p.y > sym_c.y + 0.005f * st_scale || p.y < sym_c.y - 0.085f * st_scale) continue;
      if (std::fabs(p.z - z_q) > 0.016f * st_scale) continue;
      if (p.y < min_y) { min_y = p.y; hit = true; }
    }
    return hit ? std::max(min_y, sym_c.y - 0.072f * st_scale) : fallback_y;
  };
  auto sample_pubic_z = [&](float y_q, float fallback_z) -> float {
    float max_z = -1e9f;
    bool hit = false;
    for (size_t i = 0; i < n_sat; ++i) {
      if (has_pr && pr_clean[i] != 0u) continue;
      const auto& p = pts_sat_intact[i];
      if (std::fabs(p.x) > 0.024f * st_scale) continue;
      if (std::fabs(p.y - y_q) > 0.014f * st_scale) continue;
      if (p.z < 0.010f * st_scale) continue;
      if (p.z > max_z) { max_z = p.z; hit = true; }
    }
    return hit ? max_z : fallback_z;
  };
  auto sample_medial_thigh_z = [&](float y_lo, float y_hi, float fallback_z) -> float {
    float max_z = -1e9f;
    bool hit = false;
    for (size_t i = 0; i < n_sat; ++i) {
      if (has_pr && pr_clean[i] != 3u && pr_clean[i] != 4u) continue;
      const auto& p = pts_sat_intact[i];
      if (std::fabs(p.x) > 0.022f * st_scale) continue;
      if (p.y < y_lo || p.y > y_hi) continue;
      if (p.z > max_z) { max_z = p.z; hit = true; }
    }
    return hit ? max_z : fallback_z;
  };

  // ----------------------------------------------------------------------------------------------
  // PART A: FEMALE EXTERNAL VULVAR COMPLEX (Active when !is_male; collapsed inside pelv_c on male)
  //   1. Paired sculpted Labia Majora inner adipose cushions framing the midline rima pudendi
  //   2. Moist Vulvar Vestibule & Vaginal Introitus Rim bridging toward Organ_ReproductiveFemale
  //   3. Paired undulating asymmetric Labia Minora (PMC12941697 mean 53.2 mm + Kreklau age involution)
  //   4. Clitoral Prepuce / Hood + Glans Clitoridis (~5.5 mm, Lloyd 2005) + Bilateral Frenulum
  //   5. Posterior Fourchette & Perineal Body Bridge (~31 mm, Lloyd 2005)
  // ----------------------------------------------------------------------------------------------
  {
    const bool f_col = is_male;
    const float mons_f = std::clamp(static_cast<float>(ph.mons_pubis_fullness), 0.45f, 1.85f);
    const float maj_f  = std::clamp(static_cast<float>(ph.labia_majora_fullness), 0.45f, 1.85f);
    const float ap_sc  = std::clamp(static_cast<float>(ph.labia_majora_length_mm) / 93.0f, 0.75f, 1.30f);
    const float clf_d  = std::clamp(static_cast<float>(ph.pudendal_cleft_depth), 0.40f, 1.85f);
    const float min_pm = std::clamp(static_cast<float>(ph.labia_minora_protrusion_mm), -4.0f, 24.0f) * 0.001f * st_scale;
    const float min_as = std::clamp(static_cast<float>(ph.labia_minora_asymmetry), -1.0f, 1.0f);
    const float clit_s = std::clamp(static_cast<float>(ph.clitoral_hood_length_mm) / 18.0f, 0.45f, 1.75f);
    // Postmenopausal/geriatric (65-95y) hormonal involution: flattened mons, elongated lax corrugated labia majora,
    // and resorbed/thinned labia minora calibrated to clinical geriatric pelvic morphology!
    const float ger_p = smoothstep01(64.0f, 92.0f, age_y);
    const float age_inv = (1.0f - 0.24f * clamp01((age_y - 25.0f) / 60.0f)) * (1.0f - 0.34f * ger_p);

    // Live anterior-to-inferior-to-posterior sagittal curve P_arch(u) anchored cleanly along the TRUE
    // anatomical female vulvar arch: anterior labial commissure at lower base of mons (`y_nadir + 3.8 cm`),
    // sweeping smoothly under the inferior pubic arch (`y_nadir ~ 0.785 m`) to posterior fourchette (`z = -3.4 cm`)!
    const float y_nadir_live = sample_arch_y(0.0f, sym_c.y - 0.056f * st_scale);
    const float y_comm_live  = y_nadir_live + 0.038f * st_scale;
    const float z_comm_live  = sample_pubic_z(y_comm_live, sym_c.z + 0.018f * st_scale);
    const float z_ant = std::clamp(z_comm_live - 0.001f * st_scale + 0.003f * (mons_f - 1.0f) * st_scale,
                                   0.048f * st_scale, 0.145f * st_scale);
    const float z_mid = 0.008f * st_scale;
    const float z_pos = -0.034f * ap_sc * st_scale;

    constexpr int kArchN = 32;
    std::array<V3, kArchN> arch_p{};
    std::array<V3, kArchN> arch_n{};
    std::array<V3, kArchN> arch_t{};
    for (int k = 0; k < kArchN; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kArchN - 1);
      // Elliptical polar sweep strictly along the lower anterior-to-inferior vulvar curve (NEVER high up on mons!)
      const float phi = u * (0.86f * kPi);
      const float cph = std::cos(phi);
      const float sph = std::sin(phi);
      const float rx_z = (cph >= 0.0f) ? std::max(0.022f * st_scale, z_ant - z_mid)
                                       : std::max(0.022f * st_scale, z_mid - z_pos);
      const float ry_a = (cph >= 0.0f) ? (0.038f * st_scale) : (0.018f * st_scale);
      float z_k = z_mid + cph * rx_z;
      float y_k = (y_nadir_live + ry_a) - sph * ry_a;
      if (u < 0.40f) {
        const float z_surf = sample_pubic_z(y_k, z_k);
        const float snap_w = 1.0f - smoothstep01(0.26f, 0.40f, u);
        z_k = z_k + (z_surf - z_k) * (0.85f * snap_w);
      } else {
        const float y_surf = sample_arch_y(z_k, y_nadir_live);
        const float post_lift = 0.009f * st_scale * smoothstep01(0.76f, 1.0f, u);
        y_k = std::min(y_k, y_surf) + post_lift;
      }
      arch_p[static_cast<size_t>(k)] = {0.0f, y_k, z_k};
    }
    // 4 light smoothing passes on sampled arch curve so tangent & outward normal stay silky C2 continuous!
    for (int sp = 0; sp < 4; ++sp) {
      auto nxt = arch_p;
      for (int k = 1; k + 1 < kArchN; ++k) {
        nxt[static_cast<size_t>(k)] = arch_p[static_cast<size_t>(k - 1)] * 0.25f +
                                      arch_p[static_cast<size_t>(k)] * 0.50f +
                                      arch_p[static_cast<size_t>(k + 1)] * 0.25f;
      }
      arch_p = nxt;
    }
    for (int k = 0; k < kArchN; ++k) {
      const V3 t_raw = (k == 0) ? (arch_p[1] - arch_p[0])
                                : ((k == kArchN - 1) ? (arch_p[kArchN - 1] - arch_p[kArchN - 2])
                                                     : (arch_p[static_cast<size_t>(k + 1)] - arch_p[static_cast<size_t>(k - 1)]));
      arch_t[static_cast<size_t>(k)] = norm3(t_raw);
      // Tangent sweeps down lower pubic curve -> inferior arch -> fourchette: `cross(T, (1,0,0))` points OUTWARD!
      V3 n_out = norm3(cross3(arch_t[static_cast<size_t>(k)], V3{1.0f, 0.0f, 0.0f}));
      if (n_out.y > 0.15f) n_out = norm3(V3{0.0f, -0.60f, std::max(0.25f, n_out.z)});
      arch_n[static_cast<size_t>(k)] = n_out;
    }

    auto eval_arch = [&](float u, V3& p_out, V3& n_out, V3& t_out) {
      const float uf = clamp01(u) * static_cast<float>(kArchN - 1);
      const int i0 = std::clamp(static_cast<int>(std::floor(uf)), 0, kArchN - 2);
      const float f = uf - static_cast<float>(i0);
      p_out = lerp3(arch_p[static_cast<size_t>(i0)], arch_p[static_cast<size_t>(i0 + 1)], f);
      n_out = norm3(lerp3(arch_n[static_cast<size_t>(i0)], arch_n[static_cast<size_t>(i0 + 1)], f));
      t_out = norm3(lerp3(arch_t[static_cast<size_t>(i0)], arch_t[static_cast<size_t>(i0 + 1)], f));
    };

    // A1. Sleek Flush Inner Labia Majora Lip Margins (`2 x [26 x 18]`, SubcutaneousAdipose)
    //     Tucked seamlessly flush into the continuous `pts_sat` vulvar groove (ZERO glued-on outer walnut rim!)
    //     while delivering high-resolution (`1.2 mm`) medial lip geometry framing the central rima pudendi cleft!
    const float cleft_half_gap = std::clamp((0.0018f - 0.0004f * (maj_f - 1.0f)) * st_scale,
                                            0.0010f * st_scale, 0.0028f * st_scale);
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      constexpr int kU = 26, kV = 18;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 228u);
      for (int iu = 0; iu < kU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kU - 1);
        V3 pa{}, na{}, ta{};
        eval_arch(u, pa, na, ta);
        const float s_u = std::max(0.0f, std::sin(kPi * clamp01(u)));
        const float env = std::pow(s_u, 0.62f);
        // Smooth taper into anterior commissure (`u -> 0`) and posterior perineum (`u -> 1`) with ZERO step!
        const float ant_tuck = -0.0032f * (1.0f - smoothstep01(0.0f, 0.22f, u)) * st_scale;
        const float post_tuck = -0.0028f * smoothstep01(0.80f, 1.0f, u) * st_scale;
        const float rx = (0.0080f + 0.0030f * maj_f) * (1.0f - 0.24f * ger_p) * (0.12f + 0.88f * env) * st_scale;
        const float rn = (0.0032f + 0.0026f * maj_f) * (1.0f - 0.28f * ger_p) * (0.10f + 0.90f * env) * st_scale;
        const float x_ctr = s * (cleft_half_gap + rx * 0.90f);
        const float n_lift = (-0.0046f + 0.0016f * maj_f) * env * st_scale + ant_tuck + post_tuck;
        const V3 c_ring = pa + V3{x_ctr, -0.0055f * ger_p * env * st_scale, 0.0f} + na * n_lift;
        for (int iv = 0; iv < kV; ++iv) {
          const float ph_a = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_a);  // +1 = lateral (+s), -1 = medial (toward rima pudendi)
          const float sph = std::sin(ph_a);  // +1 = outward (+na), -1 = tucked deep into body SAT
          // Deeply feather lateral margin back INSIDE `pts_sat` so ZERO raised walnut step or shadow ring forms!
          const float lat_tuck = (cph > 0.0f) ? (1.0f - 0.56f * cph * cph) : 1.0f;
          const float deep_flat = (sph < 0.0f) ? 0.55f : 1.0f;
          const float lx = s * cph * rx * (cph > 0.0f ? 1.28f : 0.94f);
          const float ln = sph * rn * lat_tuck * deep_flat - ((cph > 0.12f) ? (0.0058f * (cph - 0.12f) * st_scale) : 0.0f);
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (f_col) {
            pts[idx] = collapse_ctr + V3{lx, ln, 0.0f} * 0.015f;
            refs[idx] = V3{s * cph, sph, 0.0f};
            aos[idx] = 200u;
          } else {
            V3 wp = c_ring + V3{lx, 0.0f, 0.0f} + na * ln;
            if (s > 0.0f && wp.x < 0.0007f * st_scale) wp.x = 0.0007f * st_scale;
            if (s < 0.0f && wp.x > -0.0007f * st_scale) wp.x = -0.0007f * st_scale;
            pts[idx] = wp;
            refs[idx] = norm3(wp - c_ring);
            const float med_ao = clamp01(-cph) * (0.42f + 0.14f * clamp01(clf_d * 0.7f));
            const float crown_l = 0.96f - med_ao - 0.10f * clamp01(-sph);
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(crown_l * 255.0f), 92L, 246L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::SubcutaneousAdipose, j_pe, j_pe, 1.0f, {0.0f, 0.0f, -1.0f}, f_col);
      if (!f_col) ++structs_built;
    }

    // A2. Moist Vulvar Vestibule & Vaginal Introitus Trough (`20 x 16`, ReproductiveMucosa)
    {
      constexpr int kU = 20, kV = 16;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 175u);
      for (int iu = 0; iu < kU; ++iu) {
        const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);
        const float u = 0.24f + 0.64f * uf;
        V3 pa{}, na{}, ta{};
        eval_arch(u, pa, na, ta);
        const float w_env = std::pow(std::max(0.0f, std::sin(kPi * uf)), 0.75f);
        const float half_w = (0.0092f + 0.0018f * maj_f) * w_env * st_scale;
        const float intro_recess = 0.0052f * st_scale * std::exp(-std::pow((uf - 0.64f) / 0.20f, 2.0f));
        const float ureth_dimple = 0.0018f * st_scale * std::exp(-std::pow((uf - 0.30f) / 0.06f, 2.0f));
        for (int iv = 0; iv < kV; ++iv) {
          const float vf = (static_cast<float>(iv) / static_cast<float>(kV - 1)) * 2.0f - 1.0f;
          const float x_loc = vf * half_w;
          const float mid_bowl = (1.0f - vf * vf);
          const float n_off = (-0.0022f - 0.0018f * clf_d) * st_scale - (intro_recess + ureth_dimple) * mid_bowl +
                              0.0022f * (vf * vf) * st_scale;
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (f_col) {
            pts[idx] = collapse_ctr + V3{vf * 0.0003f, uf * 0.0003f, 0.0f};
            refs[idx] = {0.0f, -1.0f, 0.0f};
            aos[idx] = 160u;
          } else {
            pts[idx] = pa + V3{x_loc, 0.0f, 0.0f} + na * n_off;
            refs[idx] = na;
            const float depth_ao = 0.78f - 0.34f * mid_bowl * std::exp(-std::pow((uf - 0.64f) / 0.24f, 2.0f))
                                   - 0.14f * mid_bowl * std::exp(-std::pow((uf - 0.30f) / 0.07f, 2.0f));
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(depth_ao * 255.0f), 84L, 220L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, false,
                                   BoneMaterialKind::ReproductiveMucosa, j_pe, j_pe, 1.0f, {0.0f, 0.0f, -1.0f}, f_col);
      if (!f_col) ++structs_built;
    }

    // A3. Paired Undulating Asymmetric Labia Minora (`2 x [30 x 16]`, LipMucosa)
    //     Grounded in PMC12941697 (2026: mean length 53.2 mm, width 18.3 mm) & Kreklau (2018, n=657)!
    //     Gracefully tucked inside the rima pudendi when protrusion <= 0 (`a17`/`a18`), and clearly
    //     protruding as scalloped asymmetric petals below the inferior arch when protrusion > 0 (`a19`)!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      const float side_asym = std::clamp(1.0f + s * 0.34f * min_as, 0.60f, 1.45f);
      constexpr int kU = 30, kV = 16;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 215u);
      const float maj_crown_ref = (0.0014f + 0.0014f * maj_f) * st_scale;
      for (int iu = 0; iu < kU; ++iu) {
        const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);
        const float u = 0.30f + 0.56f * uf;  // Sweeps inferiorly from clitoral frenulum -> posterior fourchette!
        V3 pa{}, na{}, ta{};
        eval_arch(u, pa, na, ta);
        const float base_env = (0.04f + 0.96f * std::pow(std::max(0.0f, std::sin(kPi * uf)), 0.72f)) * (1.12f - 0.32f * uf);
        const float scallop = 1.0f + 0.09f * std::sin(uf * 5.0f * kPi + s * 0.7f) +
                              0.045f * std::cos(uf * 9.0f * kPi - s * 1.1f);
        // When min_pm <= 0: tucked cleanly inside closed rima pudendi (ZERO dangling protrusion in anterior view);
        // when min_pm > 0 (e.g. +12..+20 mm): emerges visibly beyond majora as sculpted scalloped petals!
        const float eff_out = (min_pm > 0.0f)
                                  ? (maj_crown_ref + min_pm)
                                  : std::max(0.0005f * st_scale, maj_crown_ref * 0.45f + min_pm * 0.35f);
        const float target_out = std::max(0.0005f * st_scale, eff_out * side_asym * age_inv) * base_env * scallop;
        const float root_d = -0.0038f * st_scale;
        const float half_h = 0.5f * (target_out - root_d);
        const float mid_n = 0.5f * (target_out + root_d);
        const float x_base = s * (0.0032f + 0.0022f * std::sin(kPi * uf)) * st_scale;
        const float lat_wave = (0.0008f + 0.0015f * clamp01(min_pm / (0.016f * st_scale))) *
                               std::sin(uf * 4.5f * kPi + s * 1.15f) * std::sin(kPi * uf) * st_scale;
        const float half_thick = (0.00150f + 0.00050f * clamp01(min_pm / (0.015f * st_scale))) *
                                 (0.55f + 0.45f * std::sin(kPi * uf)) * st_scale;
        const V3 c_mid = pa + V3{x_base, 0.0f, 0.0f} + na * mid_n;

        for (int iv = 0; iv < kV; ++iv) {
          const float ph_a = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_a);
          const float sph = std::sin(ph_a);
          const float free_01 = clamp01(0.5f * (sph + 1.0f));
          const float th_taper = 1.0f - 0.34f * free_01 * free_01;
          const float lx = cph * half_thick * th_taper + lat_wave * free_01 * free_01;
          const float ln = sph * half_h;
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (f_col) {
            pts[idx] = collapse_ctr + V3{s * 0.0002f, ln * 0.01f, 0.0f};
            refs[idx] = V3{cph, sph, 0.0f};
            aos[idx] = 200u;
          } else {
            V3 wp = c_mid + V3{lx, 0.0f, 0.0f} + na * ln;
            if (s > 0.0f && wp.x < 0.0003f * st_scale) wp.x = 0.0003f * st_scale;
            if (s < 0.0f && wp.x > -0.0003f * st_scale) wp.x = -0.0003f * st_scale;
            pts[idx] = wp;
            refs[idx] = norm3(wp - c_mid);
            const float ao_f = 0.64f + 0.32f * free_01 - 0.08f * clamp01(-cph * s);
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), 112L, 246L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::LipMucosa, j_pe, j_pe, 1.0f, {0.0f, 0.0f, -1.0f}, f_col);
      if (!f_col) ++structs_built;
    }

    // A4. Clitoral Prepuce / Hood (`16 x 14`, LipMucosa) + Glans Clitoridis (`10 x 12`, ~5.5 mm, ReproductiveMucosa)
    {
      V3 p_cl{}, n_cl{}, t_cl{};
      eval_arch(0.28f, p_cl, n_cl, t_cl);
      const float hood_out = (0.0018f + 0.0020f * maj_f) * st_scale;

      // Glans Clitoridis (~5.5 mm width per Lloyd 2005!)
      {
        const V3 gl_c = p_cl + n_cl * (hood_out - 0.0010f * st_scale);
        const float gl_sc = f_col ? 0.03f : (0.92f + 0.14f * clit_s);
        acc.append_sculpted_pad(
            f_col ? collapse_ctr : gl_c,
            {1.0f, 0.0f, 0.0f}, t_cl,
            0.0028f * gl_sc * st_scale, 0.0035f * gl_sc * st_scale, 0.0028f * gl_sc * st_scale,
            8, 12, j_pe, j_pe, 1.0f, BoneMaterialKind::ReproductiveMucosa, 0.16f, 0.0f, 0.04f, -1e9f, 1e9f, 232u);
        if (!f_col) ++structs_built;
      }

      // Clitoral Hood (Preputium Clitoridis — arched mucocutaneous cowl over dorsal/anterior glans!)
      {
        constexpr int kU = 16, kV = 14;
        std::vector<V3> pts(static_cast<size_t>(kU * kV));
        std::vector<V3> refs(static_cast<size_t>(kU * kV));
        std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 218u);
        const float u0 = std::max(0.16f, 0.29f - 0.085f * clit_s);
        const float u1 = 0.32f;
        for (int iu = 0; iu < kU; ++iu) {
          const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);
          const float u = u0 + (u1 - u0) * uf;
          V3 pa{}, na{}, ta{};
          eval_arch(u, pa, na, ta);
          // Inverted U-arch widening gracefully as it sweeps posteriorly toward bilateral labia minora roots!
          const float r_arch = (0.0032f + 0.0030f * uf) * (0.85f + 0.15f * clit_s) * st_scale;
          const float thick = (0.0018f * (1.0f - 0.28f * uf)) * st_scale;
          const V3 c_arch = pa + na * (hood_out - 0.0014f * st_scale);
          for (int iv = 0; iv < kV; ++iv) {
            const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1);  // [0..1] across U-cowl
            const float ang = -0.78f * kPi + vf * 1.56f * kPi;  // sweeps from right base -> dorsal crest -> left base!
            const float lx = std::sin(ang) * r_arch;
            const float ln = std::cos(ang) * (r_arch * 0.65f + thick);
            const size_t idx = static_cast<size_t>(iu * kV + iv);
            if (f_col) {
              pts[idx] = collapse_ctr + V3{lx, ln, 0.0f} * 0.02f;
              refs[idx] = na;
              aos[idx] = 200u;
            } else {
              pts[idx] = c_arch + V3{lx, 0.0f, 0.0f} + na * ln;
              refs[idx] = norm3(V3{std::sin(ang), 0.0f, 0.0f} + na * std::max(0.25f, std::cos(ang)));
              const float edge_sh = 0.88f - 0.18f * std::pow(std::fabs(vf * 2.0f - 1.0f), 1.6f);
              aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(edge_sh * 255.0f), 128L, 240L));
            }
          }
        }
        append_verified_grid_surface(acc, pts, refs, aos, kU, kV, false,
                                     BoneMaterialKind::LipMucosa, j_pe, j_pe, 1.0f, {0.0f, 0.0f, -1.0f}, f_col);
        if (!f_col) ++structs_built;
      }

      // A5. Posterior Fourchette Crescent Bridge (`12 x 10`, LipMucosa) linking left/right labia minora posteriorly!
      {
        constexpr int kU = 12, kV = 10;
        std::vector<V3> pts(static_cast<size_t>(kU * kV));
        std::vector<V3> refs(static_cast<size_t>(kU * kV));
        std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 196u);
        const float pbody_sc = std::clamp(static_cast<float>(ph.perineal_body_length_mm) / 31.0f, 0.50f, 1.60f);
        const float u_fourch = std::clamp(0.86f - 0.06f * (pbody_sc - 1.0f), 0.78f, 0.92f);
        V3 pf{}, nf{}, tf{};
        eval_arch(u_fourch, pf, nf, tf);
        for (int iu = 0; iu < kU; ++iu) {
          const float uf = (static_cast<float>(iu) / static_cast<float>(kU - 1)) * 2.0f - 1.0f;  // [-1..+1] L-R
          const float lx = uf * 0.0068f * st_scale;
          const float bow = (1.0f - uf * uf) * 0.0022f * st_scale;
          const V3 pc = pf + V3{lx, 0.0f, 0.0f} + tf * bow + nf * (0.0018f * st_scale);
          for (int iv = 0; iv < kV; ++iv) {
            const float ph_a = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
            const float r_tube = (0.0015f + 0.0005f * (1.0f - uf * uf)) * st_scale;
            const V3 off = tf * (std::cos(ph_a) * r_tube) + nf * (std::sin(ph_a) * r_tube);
            const size_t idx = static_cast<size_t>(iu * kV + iv);
            if (f_col) {
              pts[idx] = collapse_ctr + off * 0.02f;
              refs[idx] = norm3(off);
              aos[idx] = 180u;
            } else {
              pts[idx] = pc + off;
              refs[idx] = norm3(off);
              aos[idx] = static_cast<uint8_t>(std::clamp(std::lround((0.76f + 0.14f * std::sin(ph_a)) * 255.0f), 120L, 230L));
            }
          }
        }
        append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                     BoneMaterialKind::LipMucosa, j_pe, j_pe, 1.0f, {1.0f, 0.0f, 0.0f}, f_col);
        if (!f_col) ++structs_built;
      }
    }
  }

  // ----------------------------------------------------------------------------------------------
  // PART B: MALE EXTERNAL GENITAL COMPLEX (Active when is_male; collapsed inside pelv_c on female)
  //   Grounded in Veale et al. (2015, BJU Int, n=15,521): flaccid length 9.16 cm, girth 9.31 cm
  //   (diameter 2.96 cm), plus anatomically asymmetric bi-lobed scrotum (Left 6.5 mm lower) w/
  //   midline raphe scroti — dynamically anchored to live male pubic SAT & clear of medial thighs!
  // ----------------------------------------------------------------------------------------------
  {
    const bool m_col = !is_male;
    const float len_sc = std::clamp(static_cast<float>(ph.male_flaccid_length_scale), 0.65f, 1.45f);
    const float gir_sc = std::clamp(static_cast<float>(ph.male_flaccid_girth_scale), 0.75f, 1.35f);
    const float scr_sc = std::clamp(static_cast<float>(ph.scrotal_fullness_scale), 0.65f, 1.45f);

    const float y_root = sym_c.y - 0.028f * st_scale;
    const float z_pub  = sample_pubic_z(y_root, sym_c.z + 0.032f * st_scale);
    const float z_thg  = sample_medial_thigh_z(y_root - 0.105f * st_scale, y_root - 0.025f * st_scale, z_pub - 0.022f * st_scale);

    // Scrotal sac geometry: suspended strictly INFERIOR and POSTERIOR to the penile shaft root
    // (beginning cleanly at the penoscrotal junction `y_root - 2.0 cm` and hanging naturally down
    // across the perineal crotch to `y_root - 9.2 cm` -> ZERO collar lump around the upper shaft
    // and complete seamless coverage of the perineal bridge!)
    const float scr_h = 0.072f * scr_sc * st_scale;
    const float scr_w = 0.0285f * scr_sc * st_scale;
    const float scr_d = 0.0235f * scr_sc * st_scale;
    const float scr_y_top = y_root - 0.020f * st_scale;
    const float scr_y_ctr = scr_y_top - 0.50f * scr_h;
    const float z_scr_bed = sample_pubic_z(scr_y_ctr, z_pub - 0.022f * st_scale);
    const float scr_z_ctr = std::max(z_scr_bed + 0.004f * st_scale, z_thg + scr_d * 0.56f);
    const float scr_z_ant = scr_z_ctr + scr_d;

    // B1. Bi-Lobed Asymmetric Scrotal Sac w/ Midline Raphe Scroti (`24 x 28`, SubcutaneousAdipose)
    {
      constexpr int kU = 24, kV = 28;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 218u);
      const V3 sc_ctr{0.0f, scr_y_ctr, scr_z_ctr};
      for (int iu = 0; iu < kU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0 = penoscrotal neck -> 1 = inferior pole
        const float th = kPi * (0.04f + 0.92f * u);
        const float st = std::sin(th);
        const float ct = std::cos(th);
        // Authentic pear-shaped pendulous suspension: slender penoscrotal neck (0.62x) -> full bi-lobed fundus (1.06x)!
        const float pear = 0.62f + 0.44f * smoothstep01(0.18f, 0.72f, u);
        for (int iv = 0; iv < kV; ++iv) {
          const float ph_v = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_v);  // X axis (+1 Left, -1 Right)
          const float sph = std::sin(ph_v);  // Z axis (+1 Anterior, -1 Posterior)
          // Authentic scrotal asymmetry: Left testis/hemiscrotum sits ~6.0 mm lower than Right!
          const float left_w = smoothstep01(-0.15f, 0.55f, cph);
          const float left_drop = -0.0060f * scr_sc * st_scale * left_w * smoothstep01(0.25f, 0.90f, u);
          // Midline raphe scroti vertical groove separating Left & Right hemiscrota!
          const float raphe_w = std::exp(-std::pow(cph / 0.22f, 2.0f)) * smoothstep01(0.20f, 0.85f, u);
          const float rugae = 1.0f + 0.022f * std::sin(u * 14.0f * kPi + 0.6f * cph) * st;
          const float lx = st * cph * scr_w * pear * rugae;
          const float ly = ct * (0.50f * scr_h) + left_drop + 0.0032f * raphe_w * st_scale;
          const float lz = st * sph * scr_d * pear * (1.0f - 0.14f * raphe_w) * rugae;
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (m_col) {
            pts[idx] = collapse_ctr + V3{lx, ly, lz} * 0.015f;
            refs[idx] = norm3({cph * st, ct, sph * st});
            aos[idx] = 200u;
          } else {
            V3 wp = sc_ctr + V3{lx, ly, lz};
            // Keep superior-posterior neck seated cleanly against pubic/perineal SAT
            if (u < 0.26f && sph < 0.15f) wp.z -= 0.008f * (1.0f - u / 0.26f) * st_scale;
            pts[idx] = wp;
            refs[idx] = norm3(wp - sc_ctr);
            const float ao_f = 0.90f - 0.28f * raphe_w - 0.16f * clamp01(-sph) - 0.14f * smoothstep01(0.0f, 0.28f, 1.0f - u);
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), 108L, 240L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::SubcutaneousAdipose, j_pe, j_pe, 1.0f, {0.0f, -1.0f, 0.0f}, m_col);
      if (!m_col) ++structs_built;
    }

    // B2 & B3. Flaccid Corpus Penis Shaft (`24 x 24`, SubcutaneousAdipose) + Rounded Acorn Glans Penis (`18 x 24`, LipMucosa)
    //          Veale 2015 clinical flaccid mean: L = 9.16 cm * len_sc, R = 1.48 cm * gir_sc!
    //          Relaxed standing gravity drape curving softly downward (~74 deg) clearly IN FRONT of the scrotum!
    const float pen_len = 0.0916f * len_sc * st_scale;
    const float pen_r   = 0.0148f * gir_sc * st_scale;
    const float shaft_front_z = std::max(z_pub + 0.018f * st_scale, scr_z_ant + pen_r * 0.62f);
    const V3 p0{0.0f, y_root + 0.002f * st_scale, z_pub - 0.015f * st_scale};  // Embedded inside suprapubic root
    const V3 p1{0.0f, y_root - 0.012f * st_scale, z_pub + 0.018f * st_scale};  // Natural suspensory ligament exit
    const V3 p2{0.0f, y_root - 0.54f * pen_len,   shaft_front_z};              // Relaxed gravity drape in front of scrotum
    const V3 p3{0.0f, y_root - 0.96f * pen_len,   shaft_front_z - pen_r * 0.20f};  // Dependent apex hanging cleanly downward!

    auto eval_penis_bezier = [&](float t, V3& pt, V3& tang) {
      const float om = 1.0f - t;
      pt = p0 * (om * om * om) + p1 * (3.0f * om * om * t) + p2 * (3.0f * om * t * t) + p3 * (t * t * t);
      const V3 d = (p1 - p0) * (3.0f * om * om) + (p2 - p1) * (6.0f * om * t) + (p3 - p2) * (3.0f * t * t);
      tang = norm3(d);
    };

    // B2. Corpus Penis Shaft (`t in [0.00 .. 0.76]`)
    {
      constexpr int kU = 24, kV = 24;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 228u);
      for (int iu = 0; iu < kU; ++iu) {
        const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);
        const float t = uf * 0.76f;
        V3 pc{}, ta{};
        eval_penis_bezier(t, pc, ta);
        const V3 ex{1.0f, 0.0f, 0.0f};
        const V3 ed = norm3(cross3(ta, ex));  // Dorsal/anterior (+Z) outward unit normal!
        // Smooth cylindrical shaft with slight root flare & soft pre-coronal neck taper
        const float r_prof = pen_r * (1.05f - 0.08f * smoothstep01(0.0f, 0.28f, uf) - 0.07f * smoothstep01(0.84f, 1.0f, uf));
        for (int iv = 0; iv < kV; ++iv) {
          const float ph_v = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_v);  // lateral (+X/-X)
          const float sph = std::sin(ph_v);  // +1 = dorsal/anterior, -1 = ventral/urethral
          const float rx = r_prof * 0.97f;
          const float rd = r_prof * (sph < 0.0f ? 1.04f : 0.96f);
          const V3 off = ex * (cph * rx) + ed * (sph * rd);
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (m_col) {
            pts[idx] = collapse_ctr + off * 0.015f;
            refs[idx] = norm3(off);
            aos[idx] = 200u;
          } else {
            pts[idx] = pc + off;
            refs[idx] = norm3(off);
            const float root_ao = 0.22f * (1.0f - smoothstep01(0.0f, 0.22f, uf));
            const float neck_ao = 0.16f * smoothstep01(0.88f, 1.0f, uf);
            const float vent_ao = 0.14f * clamp01(-sph);
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround((0.95f - root_ao - neck_ao - vent_ao) * 255.0f), 112L, 246L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::SubcutaneousAdipose, j_pe, j_pe, 1.0f, {0.0f, -1.0f, 0.0f}, m_col);
      if (!m_col) ++structs_built;
    }

    // B3. Glans Penis & Soft Oblique Corona Glandis (`t in [0.75 .. 1.00]`, rounded anatomical acorn dome!)
    {
      constexpr int kU = 18, kV = 24;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 220u);
      for (int iu = 0; iu < kU; ++iu) {
        const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0 = coronal sulcus -> 1 = rounded apex
        for (int iv = 0; iv < kV; ++iv) {
          const float ph_v = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_v);
          const float sph = std::sin(ph_v);  // +1 dorsal, -1 ventral frenulum
          // Smooth oblique anatomical corona (dorsal rim slightly proximal to ventral frenular rim)
          const float t_start = 0.745f - 0.022f * sph;
          const float t = t_start + (1.0f - t_start) * uf;
          V3 pc{}, ta{};
          eval_penis_bezier(t, pc, ta);
          const V3 ex{1.0f, 0.0f, 0.0f};
          const V3 ed = norm3(cross3(ta, ex));
          // Soft organic coronal ridge (+8% gentle swell) + rounded blunt anatomical acorn dome (pow 0.44, ZERO cone tip!)
          const float corona_swell = 1.0f + (0.075f + 0.030f * clamp01(sph)) * std::exp(-std::pow((uf - 0.22f) / 0.20f, 2.0f));
          const float neck_join = 0.91f + 0.11f * smoothstep01(0.0f, 0.22f, uf);
          const float dome = (uf < 0.22f)
                                 ? neck_join
                                 : std::pow(std::max(0.012f, std::cos((uf - 0.22f) / 0.78f * 0.5f * kPi)), 0.44f);
          const float rx = pen_r * 0.96f * corona_swell * dome;
          const float rd = pen_r * 1.02f * corona_swell * dome;
          const V3 off = ex * (cph * rx) + ed * (sph * rd);
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (m_col) {
            pts[idx] = collapse_ctr + off * 0.015f;
            refs[idx] = norm3(off + ta * (0.3f * uf));
            aos[idx] = 200u;
          } else {
            pts[idx] = pc + off;
            refs[idx] = norm3(off + ta * (0.55f * uf * uf * pen_r));
            const float sulc_ao = 0.24f * (1.0f - smoothstep01(0.0f, 0.18f, uf));
            const float meat_ao = 0.30f * smoothstep01(0.92f, 1.0f, uf) * std::exp(-std::pow(cph / 0.26f, 2.0f));
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround((0.92f - sulc_ao - meat_ao) * 255.0f), 100L, 240L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::LipMucosa, j_pe, j_pe, 1.0f, {0.0f, -1.0f, 0.0f}, m_col);
      if (!m_col) ++structs_built;
    }
  }

  return structs_built;
}
#endif

}  // namespace adipose_detail
}  // namespace bs::anatomy
