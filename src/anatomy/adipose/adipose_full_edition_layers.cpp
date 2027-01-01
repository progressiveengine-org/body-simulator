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
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#endif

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

  // Query live anterior pubic contour & medial thigh surfaces STRICTLY by part region
  // so medial thigh vertices (`pr_clean == 3/4`) never pull external structures downward!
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
  // PART A: FEMALE EXTERNAL PELVIC & PERINEAL SOFT-TISSUE COMPLEX
  //   Active when !is_male; collapsed inside pelv_c on male for exact morph=1, rig=1 invariance.
  //   Delegates to high-resolution 13-subregion watertight module
  //   (`anatomy/reproductive/female_external_perineal_anatomy.h`) anchored 1:1 to live pts_sat_intact:
  //     MonsPubis, LabiaMajoraL/R (with medial Hart's-line transition), LabiaMinoraL/R,
  //     ClitoralHood, ClitoralGlans, ClitoralFrenulum, Vestibule, UrethralMeatus,
  //     VaginalIntroitus, Fourchette, and PerinealBody.
  // ----------------------------------------------------------------------------------------------
  {
    std::vector<float> sat_flat;
    sat_flat.reserve(n_sat * 3u);
    for (const V3& p : pts_sat_intact) {
      sat_flat.push_back(p.x);
      sat_flat.push_back(p.y);
      sat_flat.push_back(p.z);
    }

    PerinealPelvicAnchors anchors{};
    anchors.symphysis_center = {sym_c.x, sym_c.y, sym_c.z};
    anchors.pelvis_center = {pelv_c.x, pelv_c.y, pelv_c.z};
    anchors.collapse_center = {collapse_ctr.x, collapse_ctr.y, collapse_ctr.z};
    anchors.sat_positions_xyz = sat_flat.empty() ? nullptr : sat_flat.data();
    anchors.sat_vertex_count = n_sat;
    anchors.sat_part_regions = has_pr ? pr_clean.data() : nullptr;

    FemalePerinealOptions fopt{};
    fopt.age_years = age_y;
    fopt.stature_scale = st_scale;
    fopt.phenotype = ph;
    fopt.pelvis_joint_id = j_pe;
    fopt.collapse_to_homologue = is_male;

    const FemalePerinealBuildResult fb = build_female_external_perineal_anatomy(fopt, anchors);
    const size_t nv_f = fb.mesh.positions.size() / 3u;
    if (nv_f > 0u && !fb.mesh.indices.empty()) {
      const uint32_t v_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      acc.mesh.positions.insert(acc.mesh.positions.end(), fb.mesh.positions.begin(), fb.mesh.positions.end());
      acc.mesh.normals.insert(acc.mesh.normals.end(), fb.mesh.normals.begin(), fb.mesh.normals.end());
      acc.mesh.vertex_ao.insert(acc.mesh.vertex_ao.end(), fb.mesh.vertex_ao.begin(), fb.mesh.vertex_ao.end());
      acc.mesh.vertex_material.insert(acc.mesh.vertex_material.end(), fb.mesh.vertex_material.begin(), fb.mesh.vertex_material.end());
      acc.mesh.vertex_joint_id.insert(acc.mesh.vertex_joint_id.end(), fb.mesh.vertex_joint_id.begin(), fb.mesh.vertex_joint_id.end());
      acc.mesh.vertex_joint_id_b.insert(acc.mesh.vertex_joint_id_b.end(), fb.mesh.vertex_joint_id_b.begin(), fb.mesh.vertex_joint_id_b.end());
      acc.mesh.vertex_joint_w_a.insert(acc.mesh.vertex_joint_w_a.end(), fb.mesh.vertex_joint_w_a.begin(), fb.mesh.vertex_joint_w_a.end());
      acc.mesh.vertex_fiber_oct.insert(acc.mesh.vertex_fiber_oct.end(), fb.mesh.vertex_fiber_oct.begin(), fb.mesh.vertex_fiber_oct.end());
      if (fb.mesh.vertex_uv.size() == nv_f * 2u) {
        if (acc.mesh.vertex_uv.size() < static_cast<size_t>(v_base) * 2u) {
          const size_t pad_v = static_cast<size_t>(v_base) - acc.mesh.vertex_uv.size() / 2u;
          acc.mesh.vertex_uv.reserve(acc.mesh.vertex_uv.size() + (pad_v + nv_f) * 2u);
          for (size_t pv = 0u; pv < pad_v; ++pv) { acc.mesh.vertex_uv.push_back(0.110f); acc.mesh.vertex_uv.push_back(0.684f); }
        }
        acc.mesh.vertex_uv.insert(acc.mesh.vertex_uv.end(), fb.mesh.vertex_uv.begin(), fb.mesh.vertex_uv.end());
      }
      acc.mesh.indices.reserve(acc.mesh.indices.size() + fb.mesh.indices.size());
      for (uint32_t idx : fb.mesh.indices) {
        acc.mesh.indices.push_back(v_base + idx);
      }
      structs_built += fb.structures_built;
    }
  }

  // ----------------------------------------------------------------------------------------------
  // PART B: MALE EXTERNAL GENITAL COMPLEX (Active when is_male; collapsed inside pelv_c on female)
  //   Grounded in Veale et al. (2015, BJU Int, n=15,521): flaccid length 9.16 cm, girth 9.31 cm
  //   (diameter 2.96 cm), plus anatomically asymmetric bi-lobed scrotum (Left 6.5 mm lower) w/
  //   midline raphe scroti -- dynamically anchored to live male pubic SAT & clear of medial thighs!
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

  // Keep perineal vertex_uv synchronized 1:1 with vertex count so Skin_IntegumentPerineal samples live torso skin pores!
  if (!acc.mesh.vertex_uv.empty()) {
    const size_t nv_tot = acc.mesh.positions.size() / 3u;
    const size_t nv_cur = acc.mesh.vertex_uv.size() / 2u;
    if (nv_cur < nv_tot) {
      acc.mesh.vertex_uv.reserve(nv_tot * 2u);
      for (size_t i = nv_cur; i < nv_tot; ++i) {
        acc.mesh.vertex_uv.push_back(0.110f);
        acc.mesh.vertex_uv.push_back(0.684f);
      }
    }
  }

  return structs_built;
}
#endif

}  // namespace adipose_detail
}  // namespace bs::anatomy
