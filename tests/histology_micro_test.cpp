// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "anatomy/histology_micro_system.h"
#include "core/body_params.h"
#include "physiology/systemic_disease_engine.h"

#define BS_HCHECK(cond, msg)                                                                     \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "[histology_micro_test] FAILED line %d: %s\n", __LINE__, (msg));      \
      return 1;                                                                                  \
    }                                                                                            \
  } while (false)

int main() {
  using namespace bs::anatomy;
  using namespace bs::physiology;

  bs::BodyGenome f24{};
  f24.sex = bs::BiologicalSex::Female;
  f24.age_years = 24.0;
  f24.height_m = 1.72;

  // 1. Validate all 5 standalone 3D histological micro-specimens
  const HistologySpecimenKind kinds[5] = {
      HistologySpecimenKind::RenalNephron,
      HistologySpecimenKind::HepaticLobule,
      HistologySpecimenKind::IntestinalVillus,
      HistologySpecimenKind::PancreaticIslet,
      HistologySpecimenKind::SarcomereNmj,
  };
  for (auto k : kinds) {
    HistologyBuildOptions opt{};
    opt.kind = k;
    const auto r = build_histology_specimen(f24, opt);
    BS_HCHECK(r.layers_built >= 3u, "every histology specimen must expose >= 3 pickable layers");
    BS_HCHECK(r.total_vertices > 600u && r.total_triangles > 800u, "non-trivial 3D micro-specimen geometry");
    BS_HCHECK(r.non_finite_verts == 0u, "zero NaN/Inf vertices");
    BS_HCHECK(r.biological_span_um > 1.0f, "valid micrometer scale metadata");
    std::printf("[histology_test] %-18s: %zu layers, %5zu verts, %5zu tris (span=%.1f um)\n",
                histology_specimen_name(k), r.layers_built, r.total_vertices, r.total_triangles, r.biological_span_um);
  }

  // 2. Validate mechanistic disease remodeling (Celiac villous atrophy, T1DM beta-cell depletion, Sarcomere contraction)
  {
    HistologyBuildOptions h_norm{};
    h_norm.kind = HistologySpecimenKind::IntestinalVillus;
    const auto v_norm = build_histology_specimen(f24, h_norm);

    SystemicDiseaseStack st_cel{};
    (void)add_systemic_disease(st_cel, SystemicDiseaseKind::CeliacDisease, 0.95f, 4.0f);
    HistologyBuildOptions h_cel = h_norm;
    h_cel.disease_stack = &st_cel;
    const auto v_cel = build_histology_specimen(f24, h_cel);
    BS_HCHECK(v_cel.effective_villus_height_um < v_norm.effective_villus_height_um * 0.45f,
              "Celiac Marsh 3 blunts duodenal villus height by >55%");
  }
  {
    HistologyBuildOptions i_norm{};
    i_norm.kind = HistologySpecimenKind::PancreaticIslet;
    const auto p_norm = build_histology_specimen(f24, i_norm);

    SystemicDiseaseStack st_t1{};
    (void)add_systemic_disease(st_t1, SystemicDiseaseKind::Type1Diabetes, 0.95f, 8.0f);
    HistologyBuildOptions i_t1 = i_norm;
    i_t1.disease_stack = &st_t1;
    const auto p_t1 = build_histology_specimen(f24, i_t1);
    BS_HCHECK(p_t1.surviving_beta_fraction < 0.30f && p_t1.total_triangles < p_norm.total_triangles,
              "Type 1 Diabetes depletes pancreatic islet beta-cell core");
  }
  {
    HistologyBuildOptions s_rel{}, s_con{};
    s_rel.kind = HistologySpecimenKind::SarcomereNmj; s_rel.contraction_01 = 0.0f;
    s_con.kind = HistologySpecimenKind::SarcomereNmj; s_con.contraction_01 = 1.0f;
    const auto sr = build_histology_specimen(f24, s_rel);
    const auto sc = build_histology_specimen(f24, s_con);
    BS_HCHECK(sc.effective_sarcomere_um < sr.effective_sarcomere_um - 0.55f,
              "Sliding-filament contraction shortens sarcomere Z-to-Z length");
  }

  // 3. Validate CLI token parser
  HistologySpecimenKind pk{};
  BS_HCHECK(parse_histology_specimen_kind("nephron", pk) && pk == HistologySpecimenKind::RenalNephron, "parse nephron");
  BS_HCHECK(parse_histology_specimen_kind("lobule", pk) && pk == HistologySpecimenKind::HepaticLobule, "parse lobule");
  BS_HCHECK(parse_histology_specimen_kind("villus", pk) && pk == HistologySpecimenKind::IntestinalVillus, "parse villus");
  BS_HCHECK(parse_histology_specimen_kind("islet", pk) && pk == HistologySpecimenKind::PancreaticIslet, "parse islet");
  BS_HCHECK(parse_histology_specimen_kind("sarcomere", pk) && pk == HistologySpecimenKind::SarcomereNmj, "parse sarcomere");

  std::printf("[PASS] bs_histology_micro_test (5 sub-mm 3D functional micro-units + Celiac/T1DM/Sarcomere dynamics)\n");
  return 0;
}
