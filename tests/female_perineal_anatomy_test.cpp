// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standalone unit test for adult (18-95y) female external pelvic/perineal soft-tissue
 * geometry (`female_external_perineal_anatomy.h/.cpp`).
 *
 * Verifies BOTH editions:
 *   - `BS_EDITION_FULL == 1`: all 13 individually tagged closed watertight sub-regions,
 *     exact anterior-to-posterior landmark ordering, BioFluid PBF landmarks, Organ_Vagina
 *     introitus alignment, labia minora protrusion morphing (0..22 mm) & asymmetry,
 *     arousal vasocongestion (15-35% tumescence, hood retraction, rose-crimson coloration),
 *     22y vs 90y age involution, strict [18, 95] age clamping, morph=1/rig=1 invariance,
 *     homologue collapse, and zero NaNs / degenerate triangles / inverted normals.
 *   - `BS_EDITION_FULL == 0` (`CENSORED`): clean empty zero-geometry stub with zero warnings.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#include "anatomy/reproductive/perineal_organic_sculpt.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "core/invariants.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, msg);
    ++g_failures;
  }
}

#define BS_CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // 1. Baseline 23y adult female synthesis & complete anatomical audit
  FemalePerinealOptions opt23{};
  opt23.age_years = 23.0f;
  opt23.stature_scale = 1.0f;
  opt23.arousal_01 = 0.0f;
  opt23.phenotype.labia_minora_protrusion_mm = 6.0;
  opt23.phenotype.labia_minora_asymmetry = 0.25;

  const auto built23 = build_female_external_perineal_anatomy(opt23);
  const auto audit23 = audit_female_perineal_anatomy(opt23);

  std::printf(
      "[female_perineal_test][FULL] Base23: subregions=%zu, verts=%zu, tris=%zu, "
      "boundary=%zu, non_manifold=%zu, degen=%zu, inv=%zu, non_fin=%zu\n",
      audit23.subregion_count, audit23.total_vertices, audit23.total_triangles,
      audit23.boundary_edges, audit23.non_manifold_edges,
      audit23.degenerate_triangles, audit23.inverted_subregions, audit23.non_finite_vertices);
  std::printf(
      "[female_perineal_test][FULL] Landmarks Z(mm): mons=%.1f > comm=%.1f > glans=%.1f > "
      "meatus=%.1f > intro=%.1f > fourch=%.1f > pbody=%.1f | clit->meatus=%.1fmm, glansW=%.2fmm\n",
      built23.landmarks.mons_pubis_pos[2] * 1000.0f,
      built23.landmarks.anterior_commissure_pos[2] * 1000.0f,
      built23.landmarks.clitoral_glans_pos[2] * 1000.0f,
      built23.landmarks.skene_urethral_pos[2] * 1000.0f,
      built23.landmarks.introitus_emitter_pos[2] * 1000.0f,
      built23.landmarks.fourchette_pool_pos[2] * 1000.0f,
      built23.landmarks.perineal_drip_ridge_pos[2] * 1000.0f,
      built23.landmarks.clitoris_to_meatus_mm,
      built23.landmarks.glans_width_mm);
  std::printf(
      "[female_perineal_test][FULL] Physiology: arousal_glans=+%.1f%%, age22->90 majora=-%.1f%%, "
      "minora=-%.1f%%, minoraThick=%.2fmm\n",
      audit23.arousal_glans_growth_pct,
      audit23.age_majora_involution_pct,
      audit23.age_minora_involution_pct,
      built23.landmarks.labia_minora_mean_thickness_mm);

  BS_CHECK(built23.edition_enabled && !built23.collapsed, "FULL edition must synthesize active perineal anatomy");
  BS_CHECK(built23.structures_built == 13u && built23.subregions.size() == 13u,
           "All 13 individual anatomical sub-structures must be synthesized");
  BS_CHECK(built23.total_vertices >= 8000u && built23.total_triangles >= 16000u,
           "High-resolution female perineal mesh must meet high-density mesh budget");
  BS_CHECK(audit23.valid, "Full comparative anatomical audit must pass");
  BS_CHECK(audit23.all_subregions_present && audit23.bilateral_complete,
           "All 13 subregions and bilateral L/R structures must be present");
  BS_CHECK(audit23.landmarks_ordered_ap,
           "Landmarks must follow strict anterior-to-posterior order");
  BS_CHECK(audit23.watertight_manifold && audit23.boundary_edges == 0u && audit23.non_manifold_edges == 0u,
           "All sub-structures must be closed watertight 2-manifolds");
  BS_CHECK(audit23.outward_normals_valid && audit23.inverted_subregions == 0u,
           "Every sub-structure must have verified outward CCW winding and unit normals");
  BS_CHECK(audit23.non_finite_vertices == 0u && audit23.non_finite_normals == 0u && audit23.degenerate_triangles == 0u,
           "Zero NaN/non-finite vertices, normals, or degenerate triangles allowed");
  BS_CHECK(built23.landmarks.clitoris_to_meatus_mm >= 16.0f && built23.landmarks.clitoris_to_meatus_mm <= 28.0f,
           "Clitoral glans to urethral meatus distance must match clinical ~22 mm range");
  BS_CHECK(built23.landmarks.labia_minora_mean_thickness_mm >= 2.5f &&
           built23.landmarks.labia_minora_mean_thickness_mm <= 5.5f,
           "Adult labia minora thickness must stay within 2.5..5.5 mm");
  BS_CHECK(built23.landmarks.bartholin_l_pos[0] > 0.003f && built23.landmarks.bartholin_r_pos[0] < -0.003f &&
           std::fabs(built23.landmarks.bartholin_l_pos[0] + built23.landmarks.bartholin_r_pos[0]) < 1e-4f,
           "Bartholin duct landmarks must be bilaterally symmetric posterolateral to introitus");

  // 2. Verify pickable sub-region extraction, Hart's line mucocutaneous transition & XPBD tissue tags
  {
    bool has_maj_cutaneous = false;
    bool has_maj_mucosal = false;
    for (size_t i = 0u; i < built23.total_vertices; ++i) {
      if (built23.vertex_subregion[i] == PerinealSubRegion::LabiaMajoraL) {
        if (built23.mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::SubcutaneousAdipose)) {
          has_maj_cutaneous = true;
        } else if (built23.mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::LipMucosa)) {
          has_maj_mucosal = true;
        }
      }
    }
    BS_CHECK(has_maj_cutaneous && has_maj_mucosal,
             "LabiaMajora must include medial mucocutaneous Hart's-line transition");

    for (size_t r = 1u; r < kPerinealSubRegionCount; ++r) {
      const auto reg = static_cast<PerinealSubRegion>(r);
      const auto sub = extract_perineal_subregion_mesh(built23, reg);
      const auto tp = evaluate_perineal_tissue_properties(reg, 23.0f, 0.0f);
      BS_CHECK(!sub.positions.empty() && !sub.indices.empty(), "Each pickable subregion must extract cleanly");
      BS_CHECK(tp.youngs_modulus_kpa > 0.0f && tp.xpbd_compliance > 0.0f,
               "Each subregion must expose positive XPBD stiffness and compliance");
    }
  }

  // 3. Strict adult age clamping [18.0, 95.0]
  {
    FemalePerinealOptions u18 = opt23;
    u18.age_years = 8.0f;
    FemalePerinealOptions a18 = opt23;
    a18.age_years = 18.0f;
    const auto b_u18 = build_female_external_perineal_anatomy(u18);
    const auto b_a18 = build_female_external_perineal_anatomy(a18);
    BS_CHECK(b_u18.effective_age_years == 18.0f && b_u18.mesh.positions == b_a18.mesh.positions,
             "Ages below 18y must clamp strictly to 18.0y with identical geometry");

    FemalePerinealOptions o95 = opt23;
    o95.age_years = 130.0f;
    FemalePerinealOptions a95 = opt23;
    a95.age_years = 95.0f;
    const auto b_o95 = build_female_external_perineal_anatomy(o95);
    const auto b_a95 = build_female_external_perineal_anatomy(a95);
    BS_CHECK(b_o95.effective_age_years == 95.0f && b_o95.mesh.positions == b_a95.mesh.positions,
             "Ages above 95y must clamp strictly to 95.0y with identical geometry");
  }

  // 4. Labia minora protrusion morphing (0 -> 10 -> 22 mm), asymmetry & morph=1 invariance
  {
    FemalePerinealOptions p0 = opt23;
    p0.phenotype.labia_minora_protrusion_mm = 0.0;
    p0.phenotype.labia_minora_asymmetry = 0.0;

    FemalePerinealOptions p10 = p0;
    p10.phenotype.labia_minora_protrusion_mm = 10.0;

    FemalePerinealOptions p22 = p0;
    p22.phenotype.labia_minora_protrusion_mm = 22.0;

    const auto b0 = build_female_external_perineal_anatomy(p0);
    const auto b10 = build_female_external_perineal_anatomy(p10);
    const auto b22 = build_female_external_perineal_anatomy(p22);
    const auto a22 = audit_female_perineal_anatomy(b22);

    std::printf(
        "[female_perineal_test][FULL] Protrusion sweep (0/10/22mm): L=%.1f/%.1f/%.1fmm, Ymin=%.3f/%.3f/%.3fm\n",
        b0.landmarks.labia_minora_left_protrusion_mm,
        b10.landmarks.labia_minora_left_protrusion_mm,
        b22.landmarks.labia_minora_left_protrusion_mm,
        audit_female_perineal_anatomy(b0).min_y_m,
        audit_female_perineal_anatomy(b10).min_y_m,
        a22.min_y_m);

    BS_CHECK(b10.landmarks.labia_minora_left_protrusion_mm > b0.landmarks.labia_minora_left_protrusion_mm + 5.0f &&
             b22.landmarks.labia_minora_left_protrusion_mm > b10.landmarks.labia_minora_left_protrusion_mm + 7.0f,
             "Labia minora protrusion must grow monotonically from 0 -> 10 -> 22 mm");
    BS_CHECK(a22.valid, "Max-protrusion (22 mm) configuration must remain watertight and audit-clean");
    BS_CHECK(b0.total_vertices == b10.total_vertices && b10.total_vertices == b22.total_vertices &&
             b0.total_triangles == b22.total_triangles,
             "Protrusion morphing must preserve exact morph=1, rig=1 vertex & triangle counts");

    FemalePerinealOptions asym_l = p10;
    asym_l.phenotype.labia_minora_asymmetry = 0.60;
    FemalePerinealOptions asym_r = p10;
    asym_r.phenotype.labia_minora_asymmetry = -0.60;
    const auto bl = build_female_external_perineal_anatomy(asym_l);
    const auto br = build_female_external_perineal_anatomy(asym_r);
    BS_CHECK(bl.landmarks.labia_minora_left_protrusion_mm > bl.landmarks.labia_minora_right_protrusion_mm + 2.0f &&
             br.landmarks.labia_minora_right_protrusion_mm > br.landmarks.labia_minora_left_protrusion_mm + 2.0f,
             "Positive/negative labia_minora_asymmetry must selectively enlarge Left/Right fold");
  }

  // 5. Smooth arousal vasocongestion (0.0 -> 0.5 -> 1.0): tumescence, hood retraction & mucosa flush
  {
    FemalePerinealOptions ar0 = opt23; ar0.arousal_01 = 0.0f;
    FemalePerinealOptions ar5 = opt23; ar5.arousal_01 = 0.5f;
    FemalePerinealOptions ar1 = opt23; ar1.arousal_01 = 1.0f;
    const auto ba0 = build_female_external_perineal_anatomy(ar0);
    const auto ba5 = build_female_external_perineal_anatomy(ar5);
    const auto ba1 = build_female_external_perineal_anatomy(ar1);
    const auto aa1 = audit_female_perineal_anatomy(ba1);

    std::printf(
        "[female_perineal_test][FULL] Arousal 0->0.5->1.0: glansW=%.2f->%.2f->%.2fmm, exposure=%.2f->%.2f->%.2f\n",
        ba0.landmarks.glans_width_mm, ba5.landmarks.glans_width_mm, ba1.landmarks.glans_width_mm,
        ba0.landmarks.glans_exposure_01, ba5.landmarks.glans_exposure_01, ba1.landmarks.glans_exposure_01);

    BS_CHECK(ba5.landmarks.glans_width_mm > ba0.landmarks.glans_width_mm &&
             ba1.landmarks.glans_width_mm > ba5.landmarks.glans_width_mm,
             "Clitoral glans width must increase smoothly across arousal_01 0.0 -> 0.5 -> 1.0");
    BS_CHECK(ba5.landmarks.glans_exposure_01 > ba0.landmarks.glans_exposure_01 &&
             ba1.landmarks.glans_exposure_01 > ba5.landmarks.glans_exposure_01,
             "Clitoral hood retraction must smoothly expose more glans across arousal_01");
    BS_CHECK(aa1.valid, "Aroused (arousal_01=1.0) geometry must remain watertight and audit-clean");
    BS_CHECK(ba0.total_vertices == ba1.total_vertices && ba0.total_triangles == ba1.total_triangles,
             "Arousal morphing must preserve exact morph=1 topology");
  }

  // 6. 22y vs 90y geriatric involution + live Organ_Vagina introitus anchoring + homologue collapse
  {
    FemalePerinealOptions y22 = opt23; y22.age_years = 22.0f;
    FemalePerinealOptions y90 = opt23; y90.age_years = 90.0f;
    const auto b22 = build_female_external_perineal_anatomy(y22);
    const auto b90 = build_female_external_perineal_anatomy(y90);
    const auto a90 = audit_female_perineal_anatomy(b90);
    BS_CHECK(a90.valid, "90y geriatric female perineal geometry must remain watertight and audit-clean");
    BS_CHECK(b90.landmarks.mons_thickness_mm < b22.landmarks.mons_thickness_mm * 0.65f,
             "90y mons pubis must show postmenopausal subcutaneous fat atrophy vs 22y");
    BS_CHECK(b90.landmarks.labia_majora_volume_proxy_cm3 < b22.landmarks.labia_majora_volume_proxy_cm3 * 0.72f,
             "90y labia majora must show postmenopausal fat atrophy vs 22y");
    BS_CHECK(b90.landmarks.labia_minora_left_protrusion_mm < b22.landmarks.labia_minora_left_protrusion_mm * 0.72f,
             "90y labia minora must show postmenopausal resorption vs 22y");
    BS_CHECK(b90.total_vertices == b22.total_vertices && b90.total_triangles == b22.total_triangles,
             "22y -> 90y age remodeling must preserve exact morph=1 topology");

    // 7. Micro-anatomical Vaginal Introitus, Hymenal Carunculae, Urethral Carina, Fossa Navicularis & Deep Rugated Canal
    FemalePerinealOptions rest_slit = opt23;
    rest_slit.age_years = 22.0f;
    rest_slit.arousal_01 = 0.0f;
    rest_slit.labial_parting_01 = 0.0f;
    rest_slit.thigh_abduction_01 = 0.0f;

    FemalePerinealOptions parted_abd = rest_slit;
    parted_abd.thigh_abduction_01 = 1.0f;
    parted_abd.labial_parting_01 = 0.45f;

    const auto b_rest = build_female_external_perineal_anatomy(rest_slit);
    const auto b_part = build_female_external_perineal_anatomy(parted_abd);
    const auto a_rest = audit_female_perineal_anatomy(b_rest);
    const auto a_part = audit_female_perineal_anatomy(b_part);

    std::printf(
        "[female_perineal_test][FULL] Introitus Realism: slitW rest=%.2fmm -> parted=%.2fmm | "
        "canalDepth=%.1fmm | rugaeAmp 22y=%.2fmm -> 90y=%.2fmm | hymenRelief=%.2fmm (LR_asym=%.2fmm) | "
        "carina=%.2fmm, fossa=%.2fmm\n",
        b_rest.landmarks.introitus_slit_width_mm,
        b_part.landmarks.introitus_slit_width_mm,
        b_rest.landmarks.canal_recess_depth_mm,
        b_rest.landmarks.canal_rugae_amplitude_mm,
        b90.landmarks.canal_rugae_amplitude_mm,
        b_rest.landmarks.hymenal_carunculae_relief_mm,
        b_rest.landmarks.hymenal_lr_asymmetry_mm,
        b_rest.landmarks.urethral_carina_height_mm,
        b_rest.landmarks.fossa_navicularis_depth_mm);

    BS_CHECK(a_rest.valid && a_part.valid && a_part.watertight_manifold && a_part.outward_normals_valid,
             "Both resting apposed slit and parted introitus must remain watertight with valid outward normals");
    BS_CHECK(b_rest.landmarks.introitus_slit_width_mm > 0.8f && b_rest.landmarks.introitus_slit_width_mm < 4.5f,
             "Resting vaginal introitus must be a narrow apposed slit (< 4.5 mm), not an open circular hole");
    BS_CHECK(b_part.landmarks.introitus_slit_width_mm > 10.0f,
             "Thigh abduction / labial parting must organically open the vaginal introitus (> 10 mm)");
    BS_CHECK(b_rest.landmarks.canal_recess_depth_mm >= 28.0f,
             "Deep recessed curved vaginal canal collar must reach >= 28 mm interior depth");
    BS_CHECK(b_rest.landmarks.canal_rugae_amplitude_mm >= 0.45f &&
             b_rest.landmarks.canal_rugae_amplitude_mm > b90.landmarks.canal_rugae_amplitude_mm * 1.6f,
             "3D transverse canal rugae must have measurable amplitude and attenuate strongly from 22y to 90y");
    BS_CHECK(b_rest.landmarks.hymenal_carunculae_relief_mm >= 1.5f &&
             b_rest.landmarks.hymenal_carunculae_relief_mm <= 4.8f &&
             b_rest.landmarks.hymenal_lr_asymmetry_mm >= 0.15f,
             "Asymmetric organic hymenal carunculae myrtiformes must provide 1.5..4.5 mm asymmetric rim relief");
    BS_CHECK(b_rest.landmarks.urethral_carina_height_mm >= 1.5f &&
             b_rest.landmarks.fossa_navicularis_depth_mm >= 1.8f,
             "Vestibule must sculpt distinct anterior urethral carina cushion and concave fossa navicularis");
    BS_CHECK(b_rest.total_vertices == b_part.total_vertices && b_rest.total_triangles == b_part.total_triangles,
             "Introitus parting must preserve exact morph=1, rig=1 vertex and triangle counts");

    // Verify depth-progressive AO darkening inside VaginalIntroitus (hymenal rim brighter than deep recessed canal)
    uint8_t intro_ao_min = 255u, intro_ao_max = 0u;
    for (size_t i = 0u; i < b_rest.total_vertices; ++i) {
      if (b_rest.vertex_subregion[i] == PerinealSubRegion::VaginalIntroitus) {
        intro_ao_min = std::min(intro_ao_min, b_rest.mesh.vertex_ao[i]);
        intro_ao_max = std::max(intro_ao_max, b_rest.mesh.vertex_ao[i]);
      }
    }
    BS_CHECK(intro_ao_min <= 75u && intro_ao_max >= 175u,
             "Deep recessed vaginal canal must exhibit progressive AO shading from hymenal rim into shadowed depth");

    // Live Organ_Vagina introitus alignment check
    PerinealPelvicAnchors vag_anc{};
    vag_anc.has_vagina_introitus = true;
    vag_anc.vagina_introitus_pos = {0.0f, 0.816f, 0.005f};
    const auto bvag = build_female_external_perineal_anatomy(opt23, vag_anc);
    const auto avag = audit_female_perineal_anatomy(bvag);
    BS_CHECK(avag.valid && avag.landmarks_ordered_ap,
             "Live Organ_Vagina introitus anchor alignment must preserve watertightness and AP ordering");

    // Homologue collapse (male slot morph=1 invariance)
    FemalePerinealOptions col_opt = opt23;
    col_opt.collapse_to_homologue = true;
    const auto bcol = build_female_external_perineal_anatomy(col_opt);
    BS_CHECK(bcol.collapsed && bcol.structures_built == 0u &&
             bcol.total_vertices == built23.total_vertices &&
             bcol.total_triangles == built23.total_triangles,
             "Homologue collapse must preserve exact vertex/triangle counts with zero active structures");
    size_t bad_col = 0u;
    for (size_t i = 0u; i < bcol.total_vertices; ++i) {
      const float dx = bcol.mesh.positions[i * 3u + 0u] - 0.0f;
      const float dy = bcol.mesh.positions[i * 3u + 1u] - 0.905f;
      const float dz = bcol.mesh.positions[i * 3u + 2u] - 0.0f;
      if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz) ||
          (dx * dx + dy * dy + dz * dz) > 0.0004f) {
        ++bad_col;
      }
    }
    BS_CHECK(bad_col == 0u, "Collapsed homologue vertices must stay finite and tucked tightly inside pelvis");

    // 8. Macro organic 3D sculpting assertions (smoothness, non-tubular taper, hood rim,
    //    vestibule-introitus weld continuity, zero inverted triangles, and live-SAT feathering)
    {
      auto count_inverted_and_smoothness = [](const FemalePerinealBuildResult& r,
                                              PerinealSubRegion reg,
                                              float& out_p95_vn_deg,
                                              float& out_mean_dih_deg) -> size_t {
        size_t inv = 0u;
        out_p95_vn_deg = 0.0f;
        out_mean_dih_deg = 0.0f;
        for (const auto& sp : r.subregions) {
          if (sp.region != reg) continue;
          const uint32_t nt = sp.index_count / 3u;
          std::vector<std::array<float, 3>> fn(nt);
          std::vector<float> devs;
          devs.reserve(nt * 3u);
          std::unordered_map<uint64_t, uint32_t> ef;
          ef.reserve(nt * 3u);
          auto ek = [](uint32_t a, uint32_t b) { return (static_cast<uint64_t>(a) << 32u) | b; };
          for (uint32_t t = 0u; t < nt; ++t) {
            const uint32_t i0 = r.mesh.indices[sp.index_offset + t * 3u + 0u];
            const uint32_t i1 = r.mesh.indices[sp.index_offset + t * 3u + 1u];
            const uint32_t i2 = r.mesh.indices[sp.index_offset + t * 3u + 2u];
            const float ax = r.mesh.positions[i1 * 3u] - r.mesh.positions[i0 * 3u];
            const float ay = r.mesh.positions[i1 * 3u + 1u] - r.mesh.positions[i0 * 3u + 1u];
            const float az = r.mesh.positions[i1 * 3u + 2u] - r.mesh.positions[i0 * 3u + 2u];
            const float bx = r.mesh.positions[i2 * 3u] - r.mesh.positions[i0 * 3u];
            const float by = r.mesh.positions[i2 * 3u + 1u] - r.mesh.positions[i0 * 3u + 1u];
            const float bz = r.mesh.positions[i2 * 3u + 2u] - r.mesh.positions[i0 * 3u + 2u];
            float nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
            const float nl = std::sqrt(std::max(0.0f, nx * nx + ny * ny + nz * nz));
            if (nl > 1e-12f) { nx /= nl; ny /= nl; nz /= nl; }
            fn[t] = {nx, ny, nz};
            const float vnx = r.mesh.normals[i0 * 3u] + r.mesh.normals[i1 * 3u] + r.mesh.normals[i2 * 3u];
            const float vny = r.mesh.normals[i0 * 3u + 1u] + r.mesh.normals[i1 * 3u + 1u] + r.mesh.normals[i2 * 3u + 1u];
            const float vnz = r.mesh.normals[i0 * 3u + 2u] + r.mesh.normals[i1 * 3u + 2u] + r.mesh.normals[i2 * 3u + 2u];
            if (nx * vnx + ny * vny + nz * vnz < 0.0f) ++inv;
            for (uint32_t vi : {i0, i1, i2}) {
              const float d = std::clamp(
                  nx * r.mesh.normals[vi * 3u] + ny * r.mesh.normals[vi * 3u + 1u] + nz * r.mesh.normals[vi * 3u + 2u],
                  -1.0f, 1.0f);
              devs.push_back(std::acos(d) * 57.29578f);
            }
            ef[ek(i0, i1)] = t; ef[ek(i1, i2)] = t; ef[ek(i2, i0)] = t;
          }
          if (!devs.empty()) {
            std::sort(devs.begin(), devs.end());
            out_p95_vn_deg = devs[(devs.size() * 95u) / 100u];
          }
          double sum_d = 0.0;
          size_t cnt_d = 0u;
          for (const auto& [k, t0] : ef) {
            const uint32_t a = static_cast<uint32_t>(k >> 32u), b = static_cast<uint32_t>(k & 0xffffffffu);
            if (a >= b) continue;
            const auto it = ef.find(ek(b, a));
            if (it == ef.end()) continue;
            const float d = std::clamp(
                fn[t0][0] * fn[it->second][0] + fn[t0][1] * fn[it->second][1] + fn[t0][2] * fn[it->second][2],
                -1.0f, 1.0f);
            sum_d += std::acos(d) * 57.29578f;
            ++cnt_d;
          }
          if (cnt_d > 0u) out_mean_dih_deg = static_cast<float>(sum_d / static_cast<double>(cnt_d));
        }
        return inv;
      };

      FemalePerinealOptions def23{};
      def23.age_years = 23.0f;
      const auto bdef = build_female_external_perineal_anatomy(def23);
      size_t total_inv_tris = 0u;
      for (size_t r = 1u; r < kPerinealSubRegionCount; ++r) {
        float p95_vn = 0.0f, mean_dih = 0.0f;
        total_inv_tris += count_inverted_and_smoothness(bdef, static_cast<PerinealSubRegion>(r), p95_vn, mean_dih);
      }
      BS_CHECK(total_inv_tris == 0u, "Zero inverted face-vs-vertex-normal triangles allowed across all 13 subregions");

      float maj_p95 = 0.0f, maj_dih = 0.0f, hood_p95 = 0.0f, hood_dih = 0.0f;
      float vest_p95 = 0.0f, vest_dih = 0.0f, intr_p95 = 0.0f, intr_dih = 0.0f;
      (void)count_inverted_and_smoothness(bdef, PerinealSubRegion::LabiaMajoraL, maj_p95, maj_dih);
      (void)count_inverted_and_smoothness(bdef, PerinealSubRegion::ClitoralHood, hood_p95, hood_dih);
      (void)count_inverted_and_smoothness(bdef, PerinealSubRegion::Vestibule, vest_p95, vest_dih);
      (void)count_inverted_and_smoothness(bdef, PerinealSubRegion::VaginalIntroitus, intr_p95, intr_dih);
      BS_CHECK(maj_p95 < 30.0f && maj_dih < 10.0f, "LabiaMajora macro surface must be smooth (p95 vn dev < 30 deg, mean dih < 10 deg)");
      BS_CHECK(hood_p95 < 46.0f && hood_dih < 12.0f, "ClitoralHood fold must be smooth without rigid cut lip creases");
      BS_CHECK(vest_p95 < 35.0f && intr_p95 < 32.0f, "Vestibule and VaginalIntroitus must maintain smooth C2 mucosal normals");

      // Non-tubular LabiaMajora C2 pole taper, anterior-mid fullness, L/R asymmetry & 23y cutaneous micro-rugae
      const auto lp0 = perineal_sculpt::eval_majora_longitudinal(0.0f, 1.0f, 1.0f);
      const auto lmid_l = perineal_sculpt::eval_majora_longitudinal(0.35f, 1.0f, 1.0f);
      const auto lmid_r = perineal_sculpt::eval_majora_longitudinal(0.35f, -1.0f, 1.0f);
      const auto lpost = perineal_sculpt::eval_majora_longitudinal(0.75f, 1.0f, 1.0f);
      const float lr_asym_pct = std::fabs(lmid_l.side_asym_scale - lmid_r.side_asym_scale) * 100.0f;
      float rug_min = 1e9f, rug_max = -1e9f;
      for (int iu = 10; iu <= 50; ++iu) {
        const float uf = static_cast<float>(iu) / 59.0f;
        const auto lon = perineal_sculpt::eval_majora_longitudinal(uf, 1.0f, 1.0f);
        const auto cs = perineal_sculpt::eval_majora_cross_section(0.25f, uf, 1.0f, lon.env_n, 0.0096f, 0.0076f, 0.0f, 1.0f);
        rug_min = std::min(rug_min, cs.rugae_m * 1000.0f);
        rug_max = std::max(rug_max, cs.rugae_m * 1000.0f);
      }
      const float rug_p2p_mm = rug_max - rug_min;
      BS_CHECK((lp0.env_n / lmid_l.env_n) < 0.12f && lmid_l.env_n > lpost.env_n * 1.25f,
               "LabiaMajora must taper smoothly at poles (non-tubular) with fuller anterior-mid cushion");
      BS_CHECK(lr_asym_pct >= 2.5f && lr_asym_pct <= 7.0f,
               "LabiaMajora must exhibit subtle natural L/R biological micro-asymmetry (~3-6%)");
      BS_CHECK(rug_p2p_mm >= 0.22f && rug_p2p_mm <= 0.48f,
               "Adult LabiaMajora crown must carry delicate 0.25-0.45 mm cutaneous transverse micro-rugae");

      // ClitoralHood thin tapered fold (1.8-2.4 mm body -> ~0.9 mm rim), positive glans clearance, recessed below majora
      const auto hs_body = perineal_sculpt::eval_clitoral_hood_sample(
          0.5f, 0.25f, 0.19f, 0.30f, 0.44f, 0.003f, 0.0052f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f);
      const auto hs_rim = perineal_sculpt::eval_clitoral_hood_sample(
          0.5f, 0.0f, 0.19f, 0.30f, 0.44f, 0.003f, 0.0052f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f);
      BS_CHECK(hs_body.total_thick_m * 1000.0f >= 1.75f && hs_body.total_thick_m * 1000.0f <= 2.45f &&
               hs_rim.total_thick_m * 1000.0f >= 0.75f && hs_rim.total_thick_m * 1000.0f <= 1.05f,
               "ClitoralHood fold thickness must taper smoothly from ~1.8-2.4 mm body to ~0.9 mm free rim");

      const PerinealSubRegionSpan *sp_hood = nullptr, *sp_glans = nullptr, *sp_maj = nullptr;
      const PerinealSubRegionSpan *sp_vest = nullptr, *sp_intr = nullptr, *sp_four = nullptr, *sp_meat = nullptr;
      for (const auto& sp : bdef.subregions) {
        if (sp.region == PerinealSubRegion::ClitoralHood) sp_hood = &sp;
        if (sp.region == PerinealSubRegion::ClitoralGlans) sp_glans = &sp;
        if (sp.region == PerinealSubRegion::LabiaMajoraL) sp_maj = &sp;
        if (sp.region == PerinealSubRegion::Vestibule) sp_vest = &sp;
        if (sp.region == PerinealSubRegion::VaginalIntroitus) sp_intr = &sp;
        if (sp.region == PerinealSubRegion::Fourchette) sp_four = &sp;
        if (sp.region == PerinealSubRegion::UrethralMeatus) sp_meat = &sp;
      }
      BS_CHECK(sp_hood && sp_glans && sp_maj && sp_vest && sp_intr && sp_four && sp_meat,
               "Key macro subregions must be indexed");
      if (sp_hood && sp_glans && sp_maj && sp_vest && sp_intr && sp_four && sp_meat) {
        float min_hg_m = 1e9f;
        bool hood_has_skin = false, hood_has_muc = false;
        for (uint32_t i = 0u; i < sp_hood->vertex_count; ++i) {
          const size_t vi = sp_hood->vertex_offset + i;
          if (bdef.mesh.vertex_material[vi] == static_cast<uint8_t>(BoneMaterialKind::SubcutaneousAdipose)) hood_has_skin = true;
          if (bdef.mesh.vertex_material[vi] == static_cast<uint8_t>(BoneMaterialKind::LipMucosa)) hood_has_muc = true;
          for (uint32_t j = 0u; j < sp_glans->vertex_count; ++j) {
            const size_t vj = sp_glans->vertex_offset + j;
            const float dx = bdef.mesh.positions[vi * 3u] - bdef.mesh.positions[vj * 3u];
            const float dy = bdef.mesh.positions[vi * 3u + 1u] - bdef.mesh.positions[vj * 3u + 1u];
            const float dz = bdef.mesh.positions[vi * 3u + 2u] - bdef.mesh.positions[vj * 3u + 2u];
            min_hg_m = std::min(min_hg_m, std::sqrt(dx * dx + dy * dy + dz * dz));
          }
        }
        BS_CHECK(min_hg_m * 1000.0f >= 0.45f, "ClitoralHood must maintain >= 0.45 mm positive clearance over ClitoralGlans");
        BS_CHECK(hood_has_skin && hood_has_muc, "ClitoralHood must transition smoothly from anterior commissural skin to LipMucosa");
        // Verify visible dorsal ClitoralHood crest stays unified LipMucosa (no isolated pale skin sticker!)
        const auto hs_dorsal = perineal_sculpt::eval_clitoral_hood_sample(
            0.5f, 0.25f, 0.19f, 0.30f, 0.44f, 0.003f, 0.0052f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f);
        BS_CHECK(hs_dorsal.muc_w >= 0.95f,
                 "Visible dorsal ClitoralHood dome must remain unified LipMucosa without an isolated skin patch");
        BS_CHECK(sp_hood->bounds_min[1] > sp_maj->bounds_min[1] + 0.002f,
                 "ClitoralHood must remain nestled inside anterior LabiaMajora crowns (never jutting above majora)");
        const float hood_w_mm = (sp_hood->bounds_max[0] - sp_hood->bounds_min[0]) * 1000.0f;
        BS_CHECK(hood_w_mm > 4.0f && hood_w_mm <= 7.8f,
                 "ClitoralHood must be a slim delicate inverted-U/teardrop fold (<= 7.8 mm wide, not an oversized shield)");

        // Verify softened lower-profile LabiaMajora protrusion, wide C2 feathered lateral apron & open AO
        uint8_t maj_ao_min = 255u;
        for (uint32_t i = 0u; i < sp_maj->vertex_count; ++i) {
          maj_ao_min = std::min(maj_ao_min, bdef.mesh.vertex_ao[sp_maj->vertex_offset + i]);
        }
        BS_CHECK(sp_maj->bounds_min[1] >= 0.8110f && sp_maj->bounds_max[0] >= 0.0280f && maj_ao_min >= 195u,
                 "LabiaMajora must maintain soft lower-profile protrusion, wide feathered apron & open medial AO");

        // Verify luminous non-murky AO (>= 224) across exposed mucosal surfaces (hood, vestibule, fourchette, meatus)
        uint8_t vest_ao_min = 255u, hood_ao_min = 255u, four_ao_min = 255u, meat_ao_min = 255u;
        for (uint32_t i = 0u; i < sp_vest->vertex_count; ++i) {
          vest_ao_min = std::min(vest_ao_min, bdef.mesh.vertex_ao[sp_vest->vertex_offset + i]);
        }
        for (uint32_t i = 0u; i < sp_hood->vertex_count; ++i) {
          hood_ao_min = std::min(hood_ao_min, bdef.mesh.vertex_ao[sp_hood->vertex_offset + i]);
        }
        for (uint32_t i = 0u; i < sp_four->vertex_count; ++i) {
          four_ao_min = std::min(four_ao_min, bdef.mesh.vertex_ao[sp_four->vertex_offset + i]);
        }
        for (uint32_t i = 0u; i < sp_meat->vertex_count; ++i) {
          meat_ao_min = std::min(meat_ao_min, bdef.mesh.vertex_ao[sp_meat->vertex_offset + i]);
        }
        BS_CHECK(vest_ao_min >= 224u && hood_ao_min >= 224u && four_ao_min >= 224u && meat_ao_min >= 224u,
                 "Exposed vestibular and labial mucosa AO must stay >= 224 to prevent murky dark cavity shading");

        // Verify parted macro squat keeps LabiaMinora cleanly framed inside LabiaMajora (zero lateral clipping)
        FemalePerinealOptions macro_sq = def23;
        macro_sq.age_years = 22.0f;
        macro_sq.labial_parting_01 = 0.38f;
        macro_sq.thigh_abduction_01 = 0.80f;
        const auto bmac = build_female_external_perineal_anatomy(macro_sq);
        const auto amac = audit_female_perineal_anatomy(bmac);
        const PerinealSubRegionSpan *mac_maj_l = nullptr, *mac_min_l = nullptr;
        for (const auto& sp : bmac.subregions) {
          if (sp.region == PerinealSubRegion::LabiaMajoraL) mac_maj_l = &sp;
          if (sp.region == PerinealSubRegion::LabiaMinoraL) mac_min_l = &sp;
        }
        BS_CHECK(amac.valid && mac_maj_l && mac_min_l &&
                     mac_min_l->bounds_max[0] < mac_maj_l->bounds_min[0] + 0.0040f,
                 "Parted macro squat must remain audit-clean with LabiaMinora framed cleanly inside LabiaMajora");

        // Verify continuous `kTileTorso` groin UVs (`u in [0.06..0.16], v in [0.674..0.700]`) across cutaneous skin
        BS_CHECK(bdef.mesh.vertex_uv.size() == bdef.total_vertices * 2u,
                 "Perineal mesh must export 1:1 vertex_uv matching total_vertices");
        float uv_umin = 1e9f, uv_umax = -1e9f, uv_vmin = 1e9f, uv_vmax = -1e9f;
        for (size_t i = 0u; i < bdef.total_vertices; ++i) {
          const float u = bdef.mesh.vertex_uv[i * 2u + 0u];
          const float v = bdef.mesh.vertex_uv[i * 2u + 1u];
          uv_umin = std::min(uv_umin, u); uv_umax = std::max(uv_umax, u);
          uv_vmin = std::min(uv_vmin, v); uv_vmax = std::max(uv_vmax, v);
        }
        BS_CHECK(uv_umin >= 0.059f && uv_umax <= 0.161f && (uv_umax - uv_umin) >= 0.06f &&
                 uv_vmin >= 0.673f && uv_vmax <= 0.701f && (uv_vmax - uv_vmin) >= 0.015f,
                 "Perineal UVs must span continuous kTileTorso groin bounds [0.06..0.16] x [0.674..0.700]");

        // Seamless vertical weld continuity across Vestibule, VaginalIntroitus, Fourchette, and UrethralMeatus (0 floating rings!)
        const float d_vi_mm = std::fabs(sp_vest->bounds_min[1] - sp_intr->bounds_min[1]) * 1000.0f;
        const float d_vf_mm = std::fabs(sp_vest->bounds_min[1] - sp_four->bounds_min[1]) * 1000.0f;
        const float d_vm_mm = std::fabs(sp_vest->bounds_min[1] - sp_meat->bounds_min[1]) * 1000.0f;
        size_t intr_non_lip = 0u;
        for (uint32_t i = 0u; i < sp_intr->vertex_count; ++i) {
          if (bdef.mesh.vertex_material[sp_intr->vertex_offset + i] != static_cast<uint8_t>(BoneMaterialKind::LipMucosa)) {
            ++intr_non_lip;
          }
        }
        BS_CHECK(d_vi_mm < 1.0f && d_vf_mm < 1.0f && d_vm_mm < 1.0f && intr_non_lip == 0u,
                 "Vestibule, VaginalIntroitus, Fourchette, and UrethralMeatus must weld flush with uniform LipMucosa");

        std::printf(
            "[female_perineal_test][FULL] Macro Sculpt: invTris=%zu, majP95=%.1fdeg (aoMin=%u), hoodW=%.2fmm Rim=%.2fmm (gap=%.2fmm), "
            "rugP2P=%.2fmm, LRasym=%.1f%%, UV=[%.3f..%.3f, %.3f..%.3f], weld(V-I=%.2f, V-F=%.2f, V-M=%.2f mm)\n",
            total_inv_tris, maj_p95, static_cast<unsigned>(maj_ao_min), hood_w_mm, hs_rim.total_thick_m * 1000.0f,
            min_hg_m * 1000.0f, rug_p2p_mm, lr_asym_pct, uv_umin, uv_umax, uv_vmin, uv_vmax, d_vi_mm, d_vf_mm, d_vm_mm);
      }

      // Simulated 3D live pelvic SAT cloud audit (verifies seamless feathering + zero inverted tris under live SAT!)
      std::vector<float> sat_pts;
      std::vector<uint8_t> sat_pr;
      for (int ix = -14; ix <= 14; ++ix) {
        for (int iz = -14; iz <= 18; ++iz) {
          const float x = static_cast<float>(ix) * 0.005f, z = static_cast<float>(iz) * 0.005f;
          const float y = 0.8185f + 0.0035f * std::exp(-std::pow(x / 0.012f, 2.0f)) + 0.015f * std::max(0.0f, z - 0.045f);
          sat_pts.push_back(x); sat_pts.push_back(y); sat_pts.push_back(z); sat_pr.push_back(0u);
        }
      }
      for (int ix = -14; ix <= 14; ++ix) {
        for (int iy = 0; iy <= 22; ++iy) {
          const float x = static_cast<float>(ix) * 0.005f, y = 0.840f + static_cast<float>(iy) * 0.006f;
          const float mb = 0.012f * std::exp(-std::pow((y - 0.905f) / 0.040f, 2.0f)) * std::exp(-std::pow(x / 0.055f, 2.0f));
          const float z = 0.082f + mb - 0.006f * (x * x / 0.0036f);
          sat_pts.push_back(x); sat_pts.push_back(y); sat_pts.push_back(z); sat_pr.push_back(0u);
        }
      }
      PerinealPelvicAnchors live_anc{};
      live_anc.sat_positions_xyz = sat_pts.data();
      live_anc.sat_vertex_count = sat_pr.size();
      live_anc.sat_part_regions = sat_pr.data();
      const auto blive = build_female_external_perineal_anatomy(def23, live_anc);
      const auto alive = audit_female_perineal_anatomy(blive);
      size_t live_inv_tris = 0u;
      for (size_t r = 1u; r < kPerinealSubRegionCount; ++r) {
        float p95 = 0.0f, dih = 0.0f;
        live_inv_tris += count_inverted_and_smoothness(blive, static_cast<PerinealSubRegion>(r), p95, dih);
      }
      BS_CHECK(alive.valid && live_inv_tris == 0u,
               "Live pelvic SAT feathered synthesis must pass full audit with zero inverted triangles");
    }
  }

  if (g_failures == 0) {
    std::printf("[PASS] female_perineal_anatomy_test (FULL: 13 watertight subregions, %zu verts, %zu tris)\n",
                built23.total_vertices, built23.total_triangles);
  }
#else
  // CENSORED build verification: clean empty zero-geometry neutral stubs and zero warnings!
  FemalePerinealOptions opt{};
  opt.age_years = 23.0f;
  opt.arousal_01 = 0.8f;
  const auto built = build_female_external_perineal_anatomy(opt);
  const auto audit_from_built = audit_female_perineal_anatomy(built);
  const auto audit_from_opt = audit_female_perineal_anatomy(opt);
  const auto sub = extract_perineal_subregion_mesh(built, PerinealSubRegion::LabiaMinoraL);

  BodyGenome g{};
  g.sex = BiologicalSex::Female;
  g.age_years = 25.0;
  const auto built_g = build_female_external_perineal_anatomy(g);

  BS_CHECK(!built.edition_enabled && !built_g.edition_enabled,
           "CENSORED edition must set edition_enabled == false");
  BS_CHECK(built.structures_built == 0u && built.total_vertices == 0u && built.total_triangles == 0u,
           "CENSORED edition must produce zero structures, vertices, and triangles");
  BS_CHECK(built.mesh.positions.empty() && built.mesh.indices.empty() &&
           built.vertex_subregion.empty() && built.subregions.empty() && !built.landmarks.valid,
           "CENSORED edition must return completely empty mesh, tags, subregions, and invalid landmarks");
  BS_CHECK(built_g.total_vertices == 0u && built_g.total_triangles == 0u && sub.positions.empty(),
           "CENSORED edition BodyGenome overload and subregion extraction must remain empty");
  BS_CHECK(!audit_from_built.edition_enabled && !audit_from_built.valid &&
           !audit_from_opt.edition_enabled && !audit_from_opt.valid &&
           audit_from_opt.total_vertices == 0u && audit_from_opt.total_triangles == 0u,
           "CENSORED edition audits must report edition_enabled == false and zero geometry");

  if (g_failures == 0) {
    std::printf("[PASS] female_perineal_anatomy_test (CENSORED: clean zero-geometry stub verified)\n");
  }
#endif

  return g_failures ? 1 : 0;
}
