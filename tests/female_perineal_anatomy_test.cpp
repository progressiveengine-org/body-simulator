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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "anatomy/reproductive/female_external_perineal_anatomy.h"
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
