// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skin_macro_follicle_sebum.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/hair/hair_follicle_bulb_macro.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

namespace {

using follicle_macro::LatheRing;
using follicle_macro::MacroMeshChunk;
using follicle_macro::V3;
using follicle_macro::VertMeta;
using follicle_macro::add3;
using follicle_macro::build_basis;
using follicle_macro::clamp01;
using follicle_macro::clamp_adult_age;
using follicle_macro::clampf;
using follicle_macro::cross3;
using follicle_macro::dot3;
using follicle_macro::eval_age_sebum_factor;
using follicle_macro::eval_temp_sebum_factor;
using follicle_macro::hash_u32;
using follicle_macro::is_body_vellus;
using follicle_macro::is_facial_vellus;
using follicle_macro::is_glabrous;
using follicle_macro::is_tzone;
using follicle_macro::kDegToRad;
using follicle_macro::kPi;
using follicle_macro::len3;
using follicle_macro::lerpf;
using follicle_macro::load_v3;
using follicle_macro::make_v3;
using follicle_macro::merge_chunks;
using follicle_macro::mul3;
using follicle_macro::norm3;
using follicle_macro::rand01;
using follicle_macro::rand_signed;
using follicle_macro::smoothstep01;
using follicle_macro::store_v3;
using follicle_macro::sub3;
using follicle_macro::to_arr3;

inline V3 eval_regional_flow(SkinAnatomyRegion reg, const V3& pos, const V3& nrm, uint32_t seed) noexcept {
  const float sx = (pos.x >= 0.0f) ? 1.0f : -1.0f;
  V3 raw{rand_signed(seed + 1u) * 0.16f, -0.94f, rand_signed(seed + 2u) * 0.14f};
  if (reg == SkinAnatomyRegion::Scalp) raw = {sx * 0.22f + rand_signed(seed + 1u) * 0.18f, -0.78f, -0.45f};
  else if (reg == SkinAnatomyRegion::Eyebrow) raw = {sx * 0.92f, 0.12f, -0.18f};
  else if (reg == SkinAnatomyRegion::Cheek || reg == SkinAnatomyRegion::Chin) raw = {sx * 0.26f, -0.88f, -0.25f};
  else if (reg == SkinAnatomyRegion::EarHelix) raw = {0.0f, -0.84f, -0.48f};
  else if (reg == SkinAnatomyRegion::UpperChest) raw = {-sx * 0.26f, -0.88f, -0.06f};
  else if (reg == SkinAnatomyRegion::UpperBack || reg == SkinAnatomyRegion::LowerBack) raw = {-sx * 0.20f, -0.92f, 0.06f};
  else if (reg == SkinAnatomyRegion::Forearm || reg == SkinAnatomyRegion::DorsalHand) raw = {-sx * 0.18f, -0.90f, -0.20f};
  V3 proj = sub3(raw, mul3(nrm, dot3(raw, nrm)));
  if (len3(proj) < 1e-4f) {
    V3 u_ax{}, v_ax{}, w_ax{};
    build_basis(nrm, u_ax, v_ax, w_ax);
    proj = u_ax;
  }
  return norm3(proj);
}

void append_strand_geometry(
    MacroMeshChunk& ch, const std::vector<V3>& spine, float base_rad_m,
    float root_ao, float tip_ao, VertMeta m, bool emit_prism) {
  if (spine.size() < 2u) return;
  const size_t np = spine.size();
  const float inv_n = 1.0f / static_cast<float>(np - 1u);
  for (size_t k = 0u; k + 1u < np; ++k) {
    const float u0 = static_cast<float>(k) * inv_n, u1 = static_cast<float>(k + 1u) * inv_n;
    HairCurveSeg seg{};
    seg.p0 = to_arr3(spine[k]);
    seg.p1 = to_arr3(spine[k + 1u]);
    seg.r0 = std::max(3.0e-6f, base_rad_m * (1.0f - 0.55f * u0));
    seg.r1 = std::max(2.5e-6f, base_rad_m * (1.0f - 0.55f * u1));
    seg.ao0 = lerpf(root_ao, tip_ao, u0);
    seg.ao1 = lerpf(root_ao, tip_ao, u1);
    seg.mat_id = m.mat;
    seg.joint_a = m.ja;
    seg.joint_b = m.jb;
    seg.joint_wa = m.wa;
    ch.curves.push_back(seg);
  }
  if (!emit_prism) return;

  V3 u_ax{}, v_ax{}, w_ax{};
  build_basis(sub3(spine[1], spine[0]), u_ax, v_ax, w_ax);
  const uint32_t base = ch.nv();
  for (size_t k = 0u; k < np; ++k) {
    const float u = static_cast<float>(k) * inv_n;
    const V3 tang = (k == 0u) ? norm3(sub3(spine[1], spine[0]))
                              : ((k + 1u == np) ? norm3(sub3(spine[k], spine[k - 1u]))
                                                : norm3(sub3(spine[k + 1u], spine[k - 1u])));
    V3 up = sub3(u_ax, mul3(tang, dot3(u_ax, tang)));
    if (len3(up) < 1e-5f) build_basis(tang, u_ax, v_ax, w_ax);
    else { u_ax = norm3(up); v_ax = norm3(cross3(tang, u_ax)); }
    const float rk = std::max(4.0e-6f, base_rad_m * (1.0f - 0.55f * u));
    m.ao = static_cast<uint8_t>(std::clamp(std::lround(lerpf(root_ao, tip_ao, u) * 255.0f), 10L, 255L));
    const auto oct = encode_oct_fiber_i8(tang.x, tang.y, tang.z);
    for (int s = 0; s < 3; ++s) {
      const float ang = (2.0f * kPi * static_cast<float>(s)) / 3.0f;
      const V3 rad = add3(mul3(u_ax, std::cos(ang)), mul3(v_ax, std::sin(ang)));
      ch.push_v(add3(spine[k], mul3(rad, rk)), rad, m, &oct);
    }
  }
  const V3 tip_d = norm3(sub3(spine.back(), spine[np - 2u]));
  const auto tip_oct = encode_oct_fiber_i8(tip_d.x, tip_d.y, tip_d.z);
  m.ao = static_cast<uint8_t>(std::clamp(std::lround(tip_ao * 255.0f), 10L, 255L));
  const uint32_t tip_id = ch.push_v(add3(spine.back(), mul3(tip_d, std::max(4.0e-6f, base_rad_m * 0.45f))), tip_d, m, &tip_oct);

  for (size_t k = 0u; k + 1u < np; ++k) {
    const uint32_t rA = base + static_cast<uint32_t>(k) * 3u;
    const uint32_t rB = base + static_cast<uint32_t>(k + 1u) * 3u;
    for (uint32_t s = 0u; s < 3u; ++s) {
      const uint32_t sn = (s + 1u) % 3u;
      ch.push_tri(rA + s, rA + sn, rB + sn);
      ch.push_tri(rA + s, rB + sn, rB + s);
    }
  }
  const uint32_t rLast = base + static_cast<uint32_t>(np - 1u) * 3u;
  for (uint32_t s = 0u; s < 3u; ++s) ch.push_tri(rLast + s, rLast + (s + 1u) % 3u, tip_id);
}

struct CellKey {
  int32_t x = 0, y = 0, z = 0;
  bool operator==(const CellKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};
struct CellKeyHash {
  size_t operator()(const CellKey& k) const noexcept {
    return static_cast<size_t>(
        (static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ULL) ^
        (static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ULL) ^
        (static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ULL));
  }
};

}  // namespace

// ============================================================================
// Mesh Integrity Audit
// ============================================================================

SkinMacroMeshAudit audit_skin_macro_mesh(const ProceduralBoneMesh& mesh) noexcept {
  SkinMacroMeshAudit rep{};
  const size_t nv = mesh.positions.size() / 3u, nn = mesh.normals.size() / 3u, nt = mesh.indices.size() / 3u;
  rep.vertex_count = nv;
  rep.triangle_count = nt;
  rep.hair_curve_count = mesh.hair_curves.size();
  rep.min_normal_len = (nv > 0u) ? 1e9f : 1.0f;

  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = load_v3(mesh.positions, i);
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) ++rep.non_finite_positions;
    if (i < nn) {
      const V3 n = load_v3(mesh.normals, i);
      if (!std::isfinite(n.x) || !std::isfinite(n.y) || !std::isfinite(n.z)) {
        ++rep.non_unit_normals;
      } else {
        const float nl = len3(n);
        rep.min_normal_len = std::min(rep.min_normal_len, nl);
        rep.max_normal_len = std::max(rep.max_normal_len, nl);
        if (std::fabs(nl - 1.0f) > 0.02f) ++rep.non_unit_normals;
      }
    } else {
      ++rep.non_unit_normals;
    }
  }
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) { ++rep.out_of_range_indices; continue; }
    if (a == b || b == c || c == a) { ++rep.degenerate_triangles; continue; }
    const float a2 = len3(cross3(sub3(load_v3(mesh.positions, b), load_v3(mesh.positions, a)),
                                 sub3(load_v3(mesh.positions, c), load_v3(mesh.positions, a))));
    if (!std::isfinite(a2) || a2 < 1e-16f) ++rep.degenerate_triangles;
  }
  for (const auto& s : mesh.hair_curves) {
    for (size_t d = 0u; d < 3u; ++d) {
      if (!std::isfinite(s.p0[d]) || !std::isfinite(s.p1[d])) ++rep.non_finite_positions;
    }
  }
  rep.valid = (rep.non_finite_positions == 0u) && (rep.non_unit_normals == 0u) &&
              (rep.out_of_range_indices == 0u) && (rep.degenerate_triangles == 0u) &&
              (mesh.positions.size() % 3u == 0u) && (mesh.normals.size() == mesh.positions.size()) &&
              (mesh.indices.size() % 3u == 0u);
  return rep;
}

// ============================================================================
// SkinMacroFollicleSebumSystem Core Implementation
// ============================================================================

template <typename RangeFn>
void SkinMacroFollicleSebumSystem::run_parallel_range(
    size_t begin, size_t end, RangeFn&& fn, size_t min_chunk) const {
  if (end <= begin) return;
  if (thread_count_ == 1u || (end - begin) <= min_chunk) { fn(begin, end); return; }
  bs::parallel_for_range(begin, end, std::forward<RangeFn>(fn), min_chunk);
}

void SkinMacroFollicleSebumSystem::refresh_sebum_vertex_optics(size_t idx) noexcept {
  auto& v = sebum_field_.vertices[idx];
  v.sebum_mass_ug_cm2 = clampf(v.sebum_mass_ug_cm2, 0.0f, 420.0f);
  v.film_thickness_um = v.sebum_mass_ug_cm2 / std::max(10.0f, sebum_field_.rho_sebum_kg_m3 * 0.1f);
  v.water_contact_angle_deg = evaluate_sebum_water_contact_angle_deg(v.sebum_mass_ug_cm2);
  v.specular_roughness = evaluate_sebum_specular_roughness(v.film_thickness_um);
  v.ior = sebum_field_.sebum_ior;
  const float f0_r = (v.ior - 1.0f) / (v.ior + 1.0f);
  v.fresnel_f0 = f0_r * f0_r;

  const auto& cat = sebum_catalog_props_.base_tint_rgb;
  const float ox = clamp01(v.oxidation_01);
  v.lipid_tint_rgb = {
      lerpf(0.980f, lerpf(cat[0], 0.90f, 0.45f), ox),
      lerpf(0.965f, lerpf(cat[1], 0.78f, 0.55f), ox),
      lerpf(0.890f, lerpf(cat[2], 0.44f, 0.65f), ox),
  };
}

void SkinMacroFollicleSebumSystem::update_follicle_piloerection_entry(HairFollicleUnit& f, float s) noexcept {
  const float eff = f.has_arrector_pili ? clamp01(s) : 0.0f;
  f.active_elevation_deg = lerpf(f.rest_elevation_deg, f.max_erect_elevation_deg, eff);
  f.active_papule_height_mm = f.papule_max_height_mm * eff;
  f.active_ostium_pos = to_arr3(add3(make_v3(f.ostium_pos),
                                     mul3(norm3(make_v3(f.surface_normal)), f.active_papule_height_mm * 0.001f)));
}

void SkinMacroFollicleSebumSystem::initialize_on_skin_mesh(
    const ProceduralBoneMesh& skin_mesh, const SkinMacroBuildConfig& cfg) {
  initialize_on_skin_mesh(skin_mesh, {}, cfg);
}

void SkinMacroFollicleSebumSystem::initialize_on_skin_mesh(
    const ProceduralBoneMesh& skin_mesh,
    const std::vector<SkinAnatomyRegion>& vertex_regions,
    const SkinMacroBuildConfig& cfg) {
  age_years_ = clamp_adult_age(cfg.age_years);
  height_scale_ = clampf(cfg.height_scale, 0.55f, 1.45f);
  random_seed_ = cfg.random_seed;
  piloerection_01_ = 0.0f;

  sebum_catalog_props_ = bs::evaluate_biofluid_material(bs::BioFluidKind::Sebum);
  sebum_field_ = PhysicalSebumField{};
  sebum_field_.rho_sebum_kg_m3 = sebum_catalog_props_.density_kg_m3;
  sebum_field_.sebum_ior = 1.47f;
  sebum_field_.last_age_years = age_years_;
  sebum_field_.last_skin_temp_c = cfg.initial_skin_temp_c;
  sebum_field_.last_hormonal_scale = clampf(cfg.hormonal_sebum_scale, 0.1f, 2.5f);

  const size_t nv = skin_mesh.positions.size() / 3u;
  const size_t nt = skin_mesh.indices.size() / 3u;
  host_positions_ = skin_mesh.positions;
  host_indices_ = skin_mesh.indices;
  host_normals_.assign(nv * 3u, 0.0f);
  host_joint_a_.assign(nv, 0u);
  host_joint_b_.assign(nv, 0u);
  host_joint_wa_.assign(nv, 1.0f);

  for (size_t i = 0u; i < nv; ++i) {
    const V3 n = (i * 3u + 2u < skin_mesh.normals.size()) ? norm3(load_v3(skin_mesh.normals, i)) : V3{0.0f, 1.0f, 0.0f};
    store_v3(host_normals_, i, n);
    if (i < skin_mesh.vertex_joint_id.size()) host_joint_a_[i] = skin_mesh.vertex_joint_id[i];
    host_joint_b_[i] = (i < skin_mesh.vertex_joint_id_b.size()) ? skin_mesh.vertex_joint_id_b[i] : host_joint_a_[i];
    if (i < skin_mesh.vertex_joint_w_a.size()) host_joint_wa_[i] = clamp01(skin_mesh.vertex_joint_w_a[i]);
  }

  float floor_y = cfg.standing_floor_y_m, crown_y = cfg.cranial_vertex_y_m;
  if ((floor_y <= -1e8f || crown_y <= -1e8f) && nv > 0u) {
    float ymin = std::numeric_limits<float>::max(), ymax = std::numeric_limits<float>::lowest();
    for (size_t i = 0u; i < nv; ++i) {
      const float py = host_positions_[i * 3u + 1u];
      if (std::isfinite(py)) { ymin = std::min(ymin, py); ymax = std::max(ymax, py); }
    }
    if (floor_y <= -1e8f) floor_y = ymin;
    if (crown_y <= -1e8f) crown_y = std::max(ymin + 0.50f, ymax);
  }

  std::vector<double> area_cm2_acc(nv, 0.0);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = host_indices_[t * 3u], b = host_indices_[t * 3u + 1u], c = host_indices_[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const double tri_cm2 = 0.5 * static_cast<double>(len3(cross3(
        sub3(load_v3(host_positions_, b), load_v3(host_positions_, a)),
        sub3(load_v3(host_positions_, c), load_v3(host_positions_, a))))) * 10000.0;
    if (std::isfinite(tri_cm2) && tri_cm2 > 0.0) {
      const double sh = tri_cm2 / 3.0;
      area_cm2_acc[a] += sh; area_cm2_acc[b] += sh; area_cm2_acc[c] += sh;
    }
  }

  sebum_field_.vertices.resize(nv);
  run_parallel_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      SebumVertexState st{};
      st.region = (i < vertex_regions.size())
                      ? vertex_regions[i]
                      : classify_skin_anatomy_region(
                            to_arr3(load_v3(host_positions_, i)), to_arr3(load_v3(host_normals_, i)),
                            host_joint_a_[i], floor_y, crown_y);
      st.vertex_area_cm2 = static_cast<float>(std::max(1e-6, area_cm2_acc[i]));
      st.sebaceous_density_cm2 = evaluate_regional_sebaceous_density_cm2(
          st.region, rand01(random_seed_ ^ (static_cast<uint32_t>(i) * 2654435761u)));
      sebum_field_.vertices[i] = st;
      refresh_sebum_vertex_optics(i);
    }
  }, 64u);

  follicles_.clear();
  std::vector<uint32_t> cand;
  cand.reserve(nv);
  for (size_t i = 0u; i < nv; ++i) {
    if (!is_glabrous(sebum_field_.vertices[i].region)) cand.push_back(static_cast<uint32_t>(i));
  }
  const size_t target_f = std::min<size_t>(
      cand.size(),
      std::min<size_t>(static_cast<size_t>(cfg.max_follicles),
                       static_cast<size_t>(std::max(1.0f, std::round(
                           static_cast<float>(cand.size()) * clampf(cfg.follicle_density_scale, 0.1f, 3.0f))))));
  follicles_.reserve(target_f);

  const bool is_male = (cfg.sex == BiologicalSex::Male);
  const float age_gray = (age_years_ >= 55.0f) ? (0.95f * smoothstep01(55.0f, 84.0f, age_years_)) : 0.0f;
  const float sen_min = (age_years_ >= 65.0f) ? smoothstep01(65.0f, 90.0f, age_years_) : 0.0f;

  for (size_t k = 0u; k < target_f; ++k) {
    const uint32_t vi = cand[(k * cand.size()) / std::max<size_t>(1u, target_f)];
    const auto reg = sebum_field_.vertices[vi].region;
    const uint32_t fs = random_seed_ + static_cast<uint32_t>(k) * 2246822519u + vi * 374761393u;

    HairFollicleKind kind = HairFollicleKind::Vellus;
    if (reg == SkinAnatomyRegion::Scalp || reg == SkinAnatomyRegion::Eyebrow || reg == SkinAnatomyRegion::Axilla) {
      kind = HairFollicleKind::Terminal;
    } else if (reg == SkinAnatomyRegion::Forearm || reg == SkinAnatomyRegion::LowerLeg ||
               reg == SkinAnatomyRegion::UpperChest || reg == SkinAnatomyRegion::UpperBack) {
      const float tp = is_male ? 0.58f : 0.34f;
      kind = (rand01(fs + 3u) < tp && cfg.include_terminal_follicles)
                 ? HairFollicleKind::Terminal
                 : (cfg.include_vellus_follicles ? HairFollicleKind::Vellus : HairFollicleKind::Terminal);
    } else {
      kind = cfg.include_vellus_follicles ? HairFollicleKind::Vellus : HairFollicleKind::Terminal;
    }
    if ((kind == HairFollicleKind::Terminal && !cfg.include_terminal_follicles) ||
        (kind == HairFollicleKind::Vellus && !cfg.include_vellus_follicles)) {
      continue;
    }

    HairFollicleUnit f{};
    f.follicle_id = static_cast<uint32_t>(follicles_.size() + 1u);
    f.region = reg;
    f.kind = kind;
    f.host_vertex = vi;
    f.joint_a = host_joint_a_[vi];
    f.joint_b = host_joint_b_[vi];
    f.joint_wa = host_joint_wa_[vi];

    const V3 p0 = load_v3(host_positions_, vi);
    const V3 rn = norm3(load_v3(host_normals_, vi));
    const V3 tf = eval_regional_flow(reg, p0, rn, fs);
    f.ostium_pos = to_arr3(p0);
    f.active_ostium_pos = f.ostium_pos;
    f.surface_normal = to_arr3(rn);
    f.rest_flow_tangent = to_arr3(tf);

    if (kind == HairFollicleKind::Terminal) {
      f.bulb_depth_mm = (reg == SkinAnatomyRegion::Scalp) ? lerpf(3.15f, 4.35f, rand01(fs + 5u))
                                                          : lerpf(2.15f, 3.65f, rand01(fs + 5u));
      f.bulb_radius_mm = lerpf(0.17f, 0.27f, rand01(fs + 6u)) * (1.0f - 0.14f * sen_min);
      f.dermal_papilla_radius_mm = f.bulb_radius_mm * lerpf(0.32f, 0.42f, rand01(fs + 7u));
      f.root_sheath_thickness_mm = lerpf(0.045f, 0.070f, rand01(fs + 8u));
      f.ostium_diameter_mm = lerpf(0.13f, 0.24f, rand01(fs + 9u));
      f.ostium_depth_mm = lerpf(0.07f, 0.11f, rand01(fs + 10u));
      f.shaft_diameter_um = ((reg == SkinAnatomyRegion::Scalp || reg == SkinAnatomyRegion::Eyebrow)
                                 ? lerpf(62.0f, 98.0f, rand01(fs + 11u))
                                 : lerpf(52.0f, 82.0f, rand01(fs + 11u))) * (1.0f - 0.22f * sen_min);
      f.shaft_length_mm = (reg == SkinAnatomyRegion::Scalp) ? lerpf(26.0f, 48.0f, rand01(fs + 12u))
                                                            : lerpf(9.0f, 19.0f, rand01(fs + 12u));
      f.curl_01 = lerpf(0.18f, 0.48f, rand01(fs + 13u));
      f.hair_material_id = static_cast<uint8_t>((rand01(fs + 14u) < age_gray) ? BoneMaterialKind::HairStrandGray
                                                                              : BoneMaterialKind::HairStrand);
    } else {
      f.bulb_depth_mm = lerpf(0.42f, 0.78f, rand01(fs + 5u));
      f.bulb_radius_mm = lerpf(0.048f, 0.082f, rand01(fs + 6u));
      f.dermal_papilla_radius_mm = f.bulb_radius_mm * 0.36f;
      f.root_sheath_thickness_mm = lerpf(0.015f, 0.028f, rand01(fs + 8u));
      f.ostium_diameter_mm = is_tzone(reg) ? lerpf(0.14f, 0.27f, rand01(fs + 9u))
                                           : lerpf(0.08f, 0.16f, rand01(fs + 9u));
      f.ostium_depth_mm = lerpf(0.06f, 0.10f, rand01(fs + 10u));
      f.shaft_diameter_um = lerpf(18.5f, 36.5f, rand01(fs + 11u));
      f.shaft_length_mm = lerpf(1.35f, 4.35f, rand01(fs + 12u));
      f.curl_01 = lerpf(0.08f, 0.22f, rand01(fs + 13u));
      f.hair_material_id = static_cast<uint8_t>(BoneMaterialKind::HairVellusPeachFuzz);
    }

    const float dn = clamp01(sebum_field_.vertices[vi].sebaceous_density_cm2 / 800.0f);
    f.sebaceous_gland_radius_mm = lerpf(0.13f, 0.36f, dn) * (0.85f + 0.30f * rand01(fs + 15u));
    f.sebaceous_lobule_count = static_cast<uint8_t>(2u + (hash_u32(fs + 16u) % 3u));
    if (cfg.enable_tzone_sebaceous_filaments && is_tzone(reg)) {
      f.sebaceous_filament_plug_01 = (reg == SkinAnatomyRegion::Nose) ? lerpf(0.45f, 0.92f, rand01(fs + 17u))
                                                                      : lerpf(0.18f, 0.55f, rand01(fs + 17u));
    }

    f.has_arrector_pili = true;
    f.rest_elevation_deg = lerpf(26.0f, 34.0f, rand01(fs + 18u));
    f.max_erect_elevation_deg = lerpf(66.5f, 77.0f, rand01(fs + 19u));
    f.papule_max_height_mm = (reg == SkinAnatomyRegion::Forearm || reg == SkinAnatomyRegion::LowerLeg ||
                              reg == SkinAnatomyRegion::Shoulder || reg == SkinAnatomyRegion::UpperChest ||
                              reg == SkinAnatomyRegion::UpperBack || reg == SkinAnatomyRegion::LowerBack ||
                              reg == SkinAnatomyRegion::Neck)
                                 ? lerpf(0.42f, 0.74f, rand01(fs + 20u))
                                 : lerpf(0.34f, 0.56f, rand01(fs + 20u));
    f.papule_radius_mm = lerpf(1.05f, 1.38f, rand01(fs + 21u));

    const float depth_m = f.bulb_depth_mm * 0.001f;
    const V3 bulb_c = sub3(sub3(p0, mul3(rn, depth_m)), mul3(tf, depth_m * 0.36f));
    const V3 canal_up = norm3(sub3(p0, bulb_c));
    f.bulb_center = to_arr3(bulb_c);
    f.dermal_papilla_pos = to_arr3(sub3(bulb_c, mul3(canal_up, f.bulb_radius_mm * 0.001f * 0.72f)));
    const V3 infund = add3(bulb_c, mul3(sub3(p0, bulb_c), 0.62f));
    f.sebaceous_gland_pos = to_arr3(add3(infund, mul3(tf, (f.bulb_radius_mm + f.sebaceous_gland_radius_mm * 0.85f) * 0.001f)));
    f.arrector_pili_insertion = to_arr3(add3(bulb_c, mul3(sub3(p0, bulb_c), 0.36f)));
    f.arrector_pili_origin = to_arr3(sub3(add3(p0, mul3(tf, std::max(0.0006f, depth_m * 0.65f))), mul3(rn, 0.00025f)));
    follicles_.push_back(f);
  }

  set_piloerection(cfg.initial_piloerection_01);
  if (cfg.initial_hours_since_wash > 0.0f) {
    fast_forward_sebum_hours(cfg.initial_hours_since_wash, cfg.initial_skin_temp_c, age_years_, cfg.hormonal_sebum_scale);
  }
  dandruff_flakes_.clear();
  if (cfg.initial_dandruff != DandruffType::None && cfg.dandruff_severity_01 > 0.0f) {
    seed_dandruff_flakes(cfg.initial_dandruff, cfg.dandruff_severity_01, random_seed_ ^ 0xD4D2026u);
  }
}

void SkinMacroFollicleSebumSystem::add_follicle_unit(const HairFollicleUnit& unit) {
  HairFollicleUnit f = unit;
  if (f.follicle_id == 0u) f.follicle_id = static_cast<uint32_t>(follicles_.size() + 1u);
  update_follicle_piloerection_entry(f, 0.85f * piloerection_01_ + 0.15f * smoothstep01(0.0f, 1.0f, piloerection_01_));
  follicles_.push_back(f);
}

void SkinMacroFollicleSebumSystem::set_piloerection(float piloerection_01) noexcept {
  piloerection_01_ = clamp01(piloerection_01);
  const float s = 0.85f * piloerection_01_ + 0.15f * smoothstep01(0.0f, 1.0f, piloerection_01_);
  run_parallel_range(0u, follicles_.size(), [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) update_follicle_piloerection_entry(follicles_[i], s);
  }, 64u);
}

void SkinMacroFollicleSebumSystem::apply_piloerection_and_ostia_relief(ProceduralBoneMesh& skin_mesh) const {
  const size_t nv = skin_mesh.positions.size() / 3u;
  if (nv == 0u) return;
  const bool use_rest = (host_positions_.size() == skin_mesh.positions.size() &&
                         host_normals_.size() == skin_mesh.positions.size());
  const std::vector<float>& rpos = use_rest ? host_positions_ : skin_mesh.positions;
  const std::vector<float>& rnrm = use_rest ? host_normals_ : skin_mesh.normals;

  constexpr float kCell = 0.0045f;
  const float inv_c = 1.0f / kCell;
  std::unordered_map<CellKey, std::vector<uint32_t>, CellKeyHash> grid;
  grid.reserve(follicles_.size() * 2u + 16u);
  for (uint32_t fi = 0u; fi < static_cast<uint32_t>(follicles_.size()); ++fi) {
    const auto& p = follicles_[fi].ostium_pos;
    grid[{static_cast<int32_t>(std::floor(p[0] * inv_c)),
          static_cast<int32_t>(std::floor(p[1] * inv_c)),
          static_cast<int32_t>(std::floor(p[2] * inv_c))}].push_back(fi);
  }

  const float pilo_s = 0.85f * piloerection_01_ + 0.15f * smoothstep01(0.0f, 1.0f, piloerection_01_);
  run_parallel_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 p0 = load_v3(rpos, i);
      const V3 n0 = (i * 3u + 2u < rnrm.size()) ? norm3(load_v3(rnrm, i)) : V3{0.0f, 1.0f, 0.0f};
      const int32_t cx = static_cast<int32_t>(std::floor(p0.x * inv_c));
      const int32_t cy = static_cast<int32_t>(std::floor(p0.y * inv_c));
      const int32_t cz = static_cast<int32_t>(std::floor(p0.z * inv_c));
      float max_pap = 0.0f, max_dip = 0.0f;
      for (int32_t dz = -1; dz <= 1; ++dz) {
        for (int32_t dy = -1; dy <= 1; ++dy) {
          for (int32_t dx = -1; dx <= 1; ++dx) {
            const auto it = grid.find({cx + dx, cy + dy, cz + dz});
            if (it == grid.end()) continue;
            for (uint32_t fi : it->second) {
              float pap_m = 0.0f;
              float dip_m = 0.0f;
              follicle_macro::eval_follicle_goosebump_displacement(follicles_[fi], p0, pilo_s, pap_m, dip_m);
              max_pap = std::max(max_pap, pap_m);
              max_dip = std::max(max_dip, dip_m);
            }
          }
        }
      }
      store_v3(skin_mesh.positions, i, add3(p0, mul3(n0, max_pap - max_dip)));
    }
  }, 64u);

  const size_t nt = skin_mesh.indices.size() / 3u;
  if (nt == 0u) return;
  std::vector<V3> tri_n(nt, V3{0.0f, 0.0f, 0.0f});
  run_parallel_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      const uint32_t a = skin_mesh.indices[t * 3u], bb = skin_mesh.indices[t * 3u + 1u], c = skin_mesh.indices[t * 3u + 2u];
      if (a >= nv || bb >= nv || c >= nv) continue;
      tri_n[t] = cross3(sub3(load_v3(skin_mesh.positions, bb), load_v3(skin_mesh.positions, a)),
                        sub3(load_v3(skin_mesh.positions, c), load_v3(skin_mesh.positions, a)));
    }
  }, 128u);
  std::vector<V3> acc(nv, V3{0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = skin_mesh.indices[t * 3u], bb = skin_mesh.indices[t * 3u + 1u], c = skin_mesh.indices[t * 3u + 2u];
    if (a >= nv || bb >= nv || c >= nv) continue;
    acc[a] = add3(acc[a], tri_n[t]);
    acc[bb] = add3(acc[bb], tri_n[t]);
    acc[c] = add3(acc[c], tri_n[t]);
  }
  skin_mesh.normals.resize(nv * 3u);
  run_parallel_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 fb = (i * 3u + 2u < rnrm.size()) ? norm3(load_v3(rnrm, i)) : V3{0.0f, 1.0f, 0.0f};
      store_v3(skin_mesh.normals, i, norm3(acc[i], fb));
    }
  }, 64u);
}

void SkinMacroFollicleSebumSystem::fast_forward_sebum_hours(
    float hours_since_wash, float skin_temp_c, float age_years, float hormonal_sebum_scale) {
  const float dt_h = std::max(0.0f, std::isfinite(hours_since_wash) ? hours_since_wash : 0.0f);
  age_years_ = clamp_adult_age(age_years);
  const float horm = clampf(hormonal_sebum_scale, 0.10f, 2.50f);
  sebum_field_.last_age_years = age_years_;
  sebum_field_.last_skin_temp_c = skin_temp_c;
  sebum_field_.last_hormonal_scale = horm;
  if (dt_h <= 0.0f) return;

  sebum_field_.hours_since_wash += dt_h;
  const float phys_scale = eval_age_sebum_factor(age_years_) * eval_temp_sebum_factor(skin_temp_c) * horm;
  const bool has_pos = (host_positions_.size() >= sebum_field_.vertices.size() * 3u);

  run_parallel_range(0u, sebum_field_.vertices.size(), [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      auto& v = sebum_field_.vertices[i];
      if (v.sebaceous_density_cm2 <= 0.0f || is_glabrous(v.region)) {
        v.sebum_mass_ug_cm2 = 0.0f;
        v.oxidation_01 = 0.0f;
      } else {
        const V3 vp = has_pos ? load_v3(host_positions_, i) : V3{0.0f, 0.0f, 0.0f};
        const auto rk = follicle_macro::eval_regional_sebum_kinetics(v.region, vp, height_scale_);
        const float rep_frac = 1.0f - (rk.fast_weight * std::exp(-dt_h / rk.tau_fast_h) +
                                       (1.0f - rk.fast_weight) * std::exp(-dt_h / rk.tau_slow_h));
        const float ox_step = 1.0f - std::exp(-dt_h / rk.ox_tau_h);
        const float m_eq = clampf(rk.eq_coeff * v.sebaceous_density_cm2 * phys_scale, 0.0f, 385.0f);
        if (v.sebum_mass_ug_cm2 < m_eq) v.sebum_mass_ug_cm2 += (m_eq - v.sebum_mass_ug_cm2) * rep_frac;
        v.oxidation_01 = clamp01(v.oxidation_01 + (1.0f - v.oxidation_01) * ox_step);
      }
      refresh_sebum_vertex_optics(i);
    }
  }, 64u);

  const auto grease = compute_hair_root_greasiness(sebum_field_.hours_since_wash, 0.25f);
  run_parallel_range(0u, follicles_.size(), [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      auto& f = follicles_[i];
      f.root_greasiness_01 = (f.region == SkinAnatomyRegion::Scalp)
                                 ? grease.greasiness_01
                                 : ((f.host_vertex < sebum_field_.vertices.size())
                                        ? clamp01(sebum_field_.vertices[f.host_vertex].sebum_mass_ug_cm2 / 240.0f)
                                        : 0.0f);
    }
  }, 64u);
}

SebumWashReport SkinMacroFollicleSebumSystem::wash_skin_surface(float surfactant_efficiency_01) {
  const float eff = clampf(surfactant_efficiency_01, 0.0f, 0.98f);
  const float keep = 1.0f - eff;
  SebumWashReport rep{};
  double area = 0.0, r0 = 0.0, t0 = 0.0, r1 = 0.0, t1 = 0.0;
  for (const auto& v : sebum_field_.vertices) {
    const double a = static_cast<double>(std::max(0.0f, v.vertex_area_cm2));
    area += a;
    rep.mass_before_ug += static_cast<double>(v.sebum_mass_ug_cm2) * a;
    r0 += static_cast<double>(v.specular_roughness) * a;
    t0 += static_cast<double>(v.water_contact_angle_deg) * a;
  }
  run_parallel_range(0u, sebum_field_.vertices.size(), [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const float rkeep = follicle_macro::eval_surfactant_wash_keep(sebum_field_.vertices[i].region, eff);
      sebum_field_.vertices[i].sebum_mass_ug_cm2 *= rkeep;
      sebum_field_.vertices[i].oxidation_01 *= rkeep;
      refresh_sebum_vertex_optics(i);
    }
  }, 64u);
  sebum_field_.hours_since_wash = 0.0f;
  for (auto& f : follicles_) f.root_greasiness_01 *= keep;
  for (auto& fl : dandruff_flakes_) {
    fl.lipid_binding_01 *= keep;
  }
  for (const auto& v : sebum_field_.vertices) {
    const double a = static_cast<double>(std::max(0.0f, v.vertex_area_cm2));
    rep.mass_after_ug += static_cast<double>(v.sebum_mass_ug_cm2) * a;
    r1 += static_cast<double>(v.specular_roughness) * a;
    t1 += static_cast<double>(v.water_contact_angle_deg) * a;
  }
  if (area > 1e-12) {
    rep.mean_roughness_before = static_cast<float>(r0 / area);
    rep.mean_roughness_after = static_cast<float>(r1 / area);
    rep.mean_contact_angle_before_deg = static_cast<float>(t0 / area);
    rep.mean_contact_angle_after_deg = static_cast<float>(t1 / area);
  }
  if (rep.mass_before_ug > 1e-12) {
    rep.removed_fraction_01 = clamp01(static_cast<float>((rep.mass_before_ug - rep.mass_after_ug) / rep.mass_before_ug));
  }
  return rep;
}

SebumBlottingReport SkinMacroFollicleSebumSystem::apply_sebum_contact_probe(SebumTransferProbe& probe) {
  SebumBlottingReport rep{};
  const size_t nv = sebum_field_.vertices.size();
  if (nv == 0u || host_positions_.size() < nv * 3u) return rep;
  const V3 p_ctr = make_v3(probe.position);
  const float rad = std::max(1e-4f, probe.contact_radius_m), rad2 = rad * rad;
  const float aff = clamp01(probe.lipophilic_affinity_01), press = clamp01(probe.contact_pressure_01);

  std::vector<double> cand(nv, 0.0);
  std::vector<uint8_t> hit(nv, 0u);
  run_parallel_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 diff = sub3(load_v3(host_positions_, i), p_ctr);
      const float d2 = dot3(diff, diff);
      if (d2 > rad2) continue;
      hit[i] = 1u;
      const auto& st = sebum_field_.vertices[i];
      if (st.sebum_mass_ug_cm2 <= 0.0f || st.vertex_area_cm2 <= 0.0f) continue;
      const float tf = clamp01(aff * press * (0.35f + 0.65f * std::max(0.0f, 1.0f - d2 / rad2)));
      cand[i] = static_cast<double>(st.sebum_mass_ug_cm2) * static_cast<double>(st.vertex_area_cm2) * tf;
    }
  }, 64u);

  double total_cand = 0.0, area_hit = 0.0;
  uint32_t cnt_hit = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    if (!hit[i]) continue;
    ++cnt_hit;
    area_hit += static_cast<double>(sebum_field_.vertices[i].vertex_area_cm2);
    total_cand += cand[i];
  }
  probe.touched_vertices = cnt_hit;
  probe.contact_area_cm2 = static_cast<float>(area_hit);
  rep.touched_vertices = cnt_hit;

  const double rem_cap = std::max(0.0, static_cast<double>(probe.max_capacity_ug) - probe.oil_smudge_ug);
  const double sc = (total_cand > rem_cap && total_cand > 1e-15) ? (rem_cap / total_cand) : 1.0;

  double removed = 0.0;
  for (size_t i = 0u; i < nv; ++i) {
    if (!hit[i] || cand[i] <= 0.0) continue;
    auto& st = sebum_field_.vertices[i];
    const double area = static_cast<double>(st.vertex_area_cm2);
    const double old_m = static_cast<double>(st.sebum_mass_ug_cm2) * area;
    const float new_d = static_cast<float>(std::max(0.0, (old_m - std::min(old_m, cand[i] * sc)) / area));
    const double dm = std::max(0.0, old_m - static_cast<double>(new_d) * area);
    st.sebum_mass_ug_cm2 = new_d;
    refresh_sebum_vertex_optics(i);
    removed += dm;
  }
  probe.oil_smudge_ug += removed;
  probe.blotting_translucency_01 = clamp01(1.0f - std::exp(
      -static_cast<float>(probe.oil_smudge_ug) / std::max(35.0f, probe.contact_area_cm2 * 135.0f)));
  rep.removed_from_skin_ug = removed;
  rep.deposited_on_probe_ug = removed;
  rep.conservation_error_ug = std::fabs(rep.removed_from_skin_ug - rep.deposited_on_probe_ug);
  rep.blotting_translucency_01 = probe.blotting_translucency_01;
  return rep;
}

HairRootGreasinessReport SkinMacroFollicleSebumSystem::compute_hair_root_greasiness(
    float hours_unwashed, float hair_curl_01) const noexcept {
  HairRootGreasinessReport rep{};
  const float hrs = std::max(0.0f, std::isfinite(hours_unwashed) ? hours_unwashed : 0.0f);
  const float curl = clamp01(hair_curl_01);
  rep.hours_unwashed = hrs;

  const auto scalp_sum = summarize_sebum_region(SkinAnatomyRegion::Scalp);
  float scalp_seb = scalp_sum.mean_mass_ug_cm2;
  if (scalp_sum.vertex_count == 0u) {
    const float m_eq = 0.34f * 560.0f * eval_age_sebum_factor(age_years_) * sebum_field_.last_hormonal_scale;
    scalp_seb = m_eq * (1.0f - (0.58f * std::exp(-hrs / 2.6f) + 0.42f * std::exp(-hrs / 16.5f)));
  }
  rep.scalp_sebum_ug_cm2 = scalp_seb;
  const float curl_att = lerpf(1.0f, 0.52f, curl);
  const float lipid = clamp01(scalp_seb / 185.0f);
  rep.wicking_length_mm = clampf(58.0f * std::sqrt(hrs / 72.0f) * (0.25f + 0.75f * lipid) * curl_att, 0.0f, 60.0f);
  rep.greasiness_01 = clamp01((0.15f + 0.85f * (1.0f - std::exp(-hrs / 34.0f))) *
                              (0.18f + 0.82f * lipid) * (0.72f + 0.28f * curl_att));
  if (hrs <= 1e-4f && scalp_seb < 15.0f) {
    rep.greasiness_01 = clamp01(scalp_seb / 180.0f);
    rep.wicking_length_mm = clampf(scalp_seb * 0.12f, 0.0f, 2.0f);
  }
  rep.clump_stickiness_01 = clamp01(std::pow(rep.greasiness_01, 1.15f) * 0.92f);
  rep.specular_sheen_boost_01 = clamp01(rep.greasiness_01 * 0.95f);
  rep.effective_hair_roughness = lerpf(0.30f, 0.13f, rep.greasiness_01);
  return rep;
}

void SkinMacroFollicleSebumSystem::couple_hydrophobicity_to_biofluid_surface(
    bs::physics::BioFluidSurfaceMesh& surface, bs::physics::SurfaceWetnessField* wetness_out) const {
  if (sebum_field_.vertices.empty()) return;
  double area = 0.0, wet = 0.0;
  for (const auto& v : sebum_field_.vertices) {
    const double a = static_cast<double>(std::max(1e-6f, v.vertex_area_cm2));
    area += a;
    wet += static_cast<double>(evaluate_sebum_coupled_wettability_01(v.water_contact_angle_deg)) * a;
  }
  if (area > 1e-12) surface.wettability_01 = clamp01(static_cast<float>(wet / area));
  if (wetness_out != nullptr && wetness_out->wetness_01.size() == sebum_field_.vertices.size()) {
    run_parallel_range(0u, sebum_field_.vertices.size(), [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const float w = evaluate_sebum_coupled_wettability_01(sebum_field_.vertices[i].water_contact_angle_deg);
        wetness_out->wetness_01[i] = clamp01(wetness_out->wetness_01[i] * (0.65f + 0.35f * w));
      }
    }, 64u);
  }
}

void SkinMacroFollicleSebumSystem::seed_dandruff_flakes(DandruffType type, float severity_01, uint32_t seed) {
  dandruff_flakes_.clear();
  const float sev = clamp01(severity_01);
  if (type == DandruffType::None || sev <= 1e-4f) return;

  std::vector<uint32_t> pool;
  pool.reserve(follicles_.size());
  for (uint32_t i = 0u; i < static_cast<uint32_t>(follicles_.size()); ++i) {
    if (follicles_[i].region == SkinAnatomyRegion::Scalp) pool.push_back(i);
  }
  if (pool.empty()) {
    for (uint32_t i = 0u; i < static_cast<uint32_t>(follicles_.size()); ++i) pool.push_back(i);
  }
  const size_t hnv = host_positions_.size() / 3u;
  if (pool.empty() && hnv == 0u) return;

  const size_t n_base = !pool.empty() ? pool.size() : hnv;
  const size_t count = static_cast<size_t>(std::clamp(
      std::lround(static_cast<double>(sev) * std::max<double>(48.0, static_cast<double>(n_base) * 0.90)), 18L, 480L));
  dandruff_flakes_.reserve(count);

  for (size_t k = 0u; k < count; ++k) {
    const uint32_t fs = seed + static_cast<uint32_t>(k) * 2654435761u + 17u;
    DandruffFlake fl{};
    fl.flake_id = static_cast<uint32_t>(k + 1u);
    fl.type = type;
    fl.shape_seed = hash_u32(fs + 99u);
    fl.polygon_sides = static_cast<uint8_t>(5u + (hash_u32(fs + 3u) % 4u));
    fl.aspect_ratio = lerpf(1.05f, 1.65f, rand01(fs + 4u));
    fl.flutter_phase_rad = rand01(fs + 5u) * 2.0f * kPi;

    V3 pos{}, nrm{0.0f, 1.0f, 0.0f}, tang{1.0f, 0.0f, 0.0f};
    float local_seb = 95.0f;
    if (!pool.empty()) {
      const uint32_t fi = pool[(k * 131u + (hash_u32(fs + 1u) % 7u)) % pool.size()];
      const auto& f = follicles_[fi];
      pos = make_v3(f.active_ostium_pos);
      nrm = norm3(make_v3(f.surface_normal));
      tang = norm3(make_v3(f.rest_flow_tangent));
      fl.anchor_follicle_id = f.follicle_id;
      if (f.host_vertex < sebum_field_.vertices.size()) local_seb = sebum_field_.vertices[f.host_vertex].sebum_mass_ug_cm2;

      if (rand01(fs + 6u) < 0.30f) {
        fl.state = FlakeAttachmentState::HairShaftClung;
        fl.bound_hair_strand_idx = static_cast<int32_t>(fi);
        fl.bound_hair_arc_mm = lerpf(2.5f, 22.0f, rand01(fs + 7u));
        const float el = f.active_elevation_deg * kDegToRad;
        pos = add3(pos, mul3(norm3(add3(mul3(tang, std::cos(el)), mul3(nrm, std::sin(el)))), fl.bound_hair_arc_mm * 0.001f));
      } else {
        fl.state = FlakeAttachmentState::ScalpAdhered;
        const V3 side = norm3(cross3(nrm, tang));
        pos = add3(add3(pos, mul3(tang, rand_signed(fs + 8u) * 0.0014f)),
                   add3(mul3(side, rand_signed(fs + 9u) * 0.0014f), mul3(nrm, 0.00009f)));
      }
    } else {
      const size_t vi = (k * 131u) % hnv;
      pos = load_v3(host_positions_, vi);
      nrm = norm3(load_v3(host_normals_, vi));
      V3 tv{}, tw{};
      build_basis(nrm, tang, tv, tw);
      pos = add3(pos, mul3(nrm, 0.00009f));
      if (vi < sebum_field_.vertices.size()) local_seb = sebum_field_.vertices[vi].sebum_mass_ug_cm2;
    }
    fl.position = to_arr3(pos);
    fl.normal = to_arr3(nrm);
    fl.tangent = to_arr3(tang);

    if (type == DandruffType::DryPityriasis) {
      fl.major_span_mm = follicle_macro::eval_dandruff_flake_span_mm(type, sev, local_seb, fs);
      fl.radius_mm = 0.5f * fl.major_span_mm;
      fl.thickness_um = lerpf(15.0f, 34.0f, rand01(fs + 11u));
      fl.lipid_binding_01 = lerpf(0.05f, 0.18f, rand01(fs + 12u));
      const float adh = lerpf(3.5f, 10.0f, rand01(fs + 13u));
      fl.adhesion_strength_mps2 = (fl.state == FlakeAttachmentState::HairShaftClung) ? (adh * 0.85f) : adh;
      const float tj = rand01(fs + 14u);
      fl.albedo_rgb = {lerpf(0.94f, 0.98f, tj), lerpf(0.93f, 0.96f, tj), lerpf(0.88f, 0.93f, tj)};
      fl.terminal_speed_mps = lerpf(0.15f, 0.31f, (fl.thickness_um - 15.0f) / 19.0f);
    } else {
      const float seb01 = clamp01(std::max(local_seb, 60.0f) / 210.0f);
      fl.major_span_mm = follicle_macro::eval_dandruff_flake_span_mm(type, sev, local_seb, fs);
      fl.radius_mm = 0.5f * fl.major_span_mm;
      fl.thickness_um = lerpf(32.0f, 60.0f, rand01(fs + 11u));
      fl.lipid_binding_01 = clamp01(lerpf(0.68f, 0.95f, 0.5f * (seb01 + rand01(fs + 12u))));
      fl.adhesion_strength_mps2 = lerpf(16.0f, 32.0f, rand01(fs + 13u)) * (0.90f + 0.35f * seb01);
      const float tj = rand01(fs + 14u);
      fl.albedo_rgb = {lerpf(0.88f, 0.94f, tj), lerpf(0.77f, 0.84f, tj), lerpf(0.42f, 0.56f, 1.0f - 0.5f * seb01)};
      fl.terminal_speed_mps = lerpf(0.28f, 0.45f, (fl.thickness_um - 32.0f) / 28.0f);
    }
    dandruff_flakes_.push_back(fl);
  }
}

DandruffSheddingReport SkinMacroFollicleSebumSystem::step_dandruff_shedding(
    float dt_s, const DandruffSheddingInput& input, const DandruffShoulderSurface& shoulder) {
  DandruffSheddingReport rep{};
  const size_t nf = dandruff_flakes_.size();
  if (nf == 0u) return rep;

  const float total_dt = std::max(0.0f, std::isfinite(dt_s) ? dt_s : 0.0f);
  const int n_sub = (total_dt > 0.0f) ? std::clamp(static_cast<int>(std::ceil(total_dt / 0.015f)), 1, 240) : 1;
  const float sub_dt = total_dt / static_cast<float>(n_sub);

  const V3 h_acc = make_v3(input.head_accel_mps2), grav = make_v3(input.gravity_mps2), air = make_v3(input.ambient_air_vel_mps);
  const float shake_mag = len3(h_acc) + std::max(0.0f, input.scratch_or_brush_impulse_mps2);
  const float g_mag = std::max(0.1f, len3(grav));
  const float seb_boost = clamp01(input.scalp_sebum_ug_cm2 / 220.0f);
  std::vector<uint8_t> det_f(nf, 0u), land_f(nf, 0u);

  for (int sub = 0; sub < n_sub; ++sub) {
    run_parallel_range(0u, nf, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        auto& fl = dandruff_flakes_[i];
        if (fl.state == FlakeAttachmentState::ShoulderResting) continue;

        if (fl.state == FlakeAttachmentState::ScalpAdhered || fl.state == FlakeAttachmentState::HairShaftClung) {
          const float thresh = fl.adhesion_strength_mps2 * (1.0f + 0.35f * seb_boost * fl.lipid_binding_01);
          if (shake_mag > thresh) {
            if (fl.state == FlakeAttachmentState::ScalpAdhered && fl.lipid_binding_01 > 0.55f && shake_mag < thresh * 1.15f) {
              fl.state = FlakeAttachmentState::HairShaftClung;
              fl.bound_hair_arc_mm = 6.0f;
              continue;
            }
            fl.state = FlakeAttachmentState::AirborneFalling;
            fl.bound_hair_strand_idx = -1;
            det_f[i] = 1u;
            const V3 pos = make_v3(fl.position), nrm = norm3(make_v3(fl.normal));
            V3 lat{pos.x - shoulder.center_m[0], 0.0f, pos.z - shoulder.center_m[2]};
            if (len3(lat) < 0.015f) {
              const float a = rand01(fl.shape_seed + 31u) * 2.0f * kPi;
              lat = {std::cos(a), 0.0f, std::sin(a) * 0.45f};
            }
            lat = norm3(lat);
            const V3 sv = mul3(norm3(h_acc, lat), std::min(0.14f, 0.006f * shake_mag));
            fl.velocity = to_arr3(add3(add3(mul3(lat, lerpf(0.08f, 0.19f, rand01(fl.shape_seed + 37u))),
                                            mul3(nrm, 0.04f)), sv));
          }
          continue;
        }

        if (fl.state == FlakeAttachmentState::AirborneFalling && sub_dt > 0.0f) {
          V3 pos = make_v3(fl.position), vel = make_v3(fl.velocity);
          const float vt = clampf(fl.terminal_speed_mps, 0.15f, 0.45f);
          const V3 rv = sub3(vel, air);
          const float rs = len3(rv);
          const V3 a_drag = mul3(rv, -(0.45f * (g_mag / vt) + 0.55f * (g_mag / (vt * vt)) * rs));
          fl.flutter_phase_rad += sub_dt * lerpf(5.5f, 9.5f, rand01(fl.shape_seed + 41u));
          const float fa = 0.35f * (1.0f - 0.5f * fl.lipid_binding_01);
          const V3 a_fl{std::sin(fl.flutter_phase_rad) * fa, 0.0f, std::cos(fl.flutter_phase_rad * 0.78f) * fa * 0.65f};
          vel = add3(vel, mul3(add3(add3(grav, a_drag), a_fl), sub_dt));
          const float max_s = vt * 1.35f + len3(air), sp = len3(vel);
          if (sp > max_s && sp > 1e-6f) vel = mul3(vel, max_s / sp);
          pos = add3(pos, mul3(vel, sub_dt));
          fl.normal = to_arr3(norm3({std::sin(fl.flutter_phase_rad * 0.85f) * 0.38f, 1.0f,
                                     std::cos(fl.flutter_phase_rad * 0.62f) * 0.32f}));

          const float dx = pos.x - shoulder.center_m[0], dz = pos.z - shoulder.center_m[2];
          const float adx = std::fabs(dx), adz = std::fabs(dz), rn = std::sqrt(dx * dx + dz * dz);
          if (adx <= shoulder.half_width_x_m && adz <= shoulder.half_depth_z_m &&
              rn >= shoulder.neck_exclusion_radius_m * 0.55f) {
            const float lu = clamp01((adx - shoulder.neck_exclusion_radius_m) /
                                     std::max(0.02f, shoulder.half_width_x_m - shoulder.neck_exclusion_radius_m));
            const float au = clamp01(adz / std::max(0.02f, shoulder.half_depth_z_m));
            const float yd = shoulder.center_m[1] - shoulder.shoulder_slope_drop_m * lu * lu - 0.018f * au * au;
            if (pos.y <= yd) {
              pos.y = yd + 0.00008f;
              vel = {0.0f, 0.0f, 0.0f};
              fl.normal = to_arr3(norm3({(dx >= 0.0f ? 1.0f : -1.0f) * 0.22f * lu, 1.0f,
                                         (dz >= 0.0f ? 1.0f : -1.0f) * 0.14f * au}));
              fl.state = FlakeAttachmentState::ShoulderResting;
              land_f[i] = 1u;
            }
          } else if (pos.y <= shoulder.floor_y_m) {
            pos.y = shoulder.floor_y_m + 0.00008f;
            vel = {0.0f, 0.0f, 0.0f};
            fl.normal = {0.0f, 1.0f, 0.0f};
            fl.state = FlakeAttachmentState::ShoulderResting;
            land_f[i] = 1u;
          }
          fl.position = to_arr3(pos);
          fl.velocity = to_arr3(vel);
        }
      }
    }, 32u);
  }

  double sp_sum = 0.0;
  for (size_t i = 0u; i < nf; ++i) {
    if (det_f[i]) ++rep.detached_this_step;
    if (land_f[i]) ++rep.landed_this_step;
    const auto& fl = dandruff_flakes_[i];
    if (fl.state == FlakeAttachmentState::ScalpAdhered) ++rep.scalp_adhered_count;
    else if (fl.state == FlakeAttachmentState::HairShaftClung) ++rep.hair_clung_count;
    else if (fl.state == FlakeAttachmentState::ShoulderResting) ++rep.shoulder_resting_count;
    else {
      ++rep.airborne_count;
      const float sp = len3(make_v3(fl.velocity));
      sp_sum += static_cast<double>(sp);
      rep.max_airborne_speed_mps = std::max(rep.max_airborne_speed_mps, sp);
    }
  }
  if (rep.airborne_count > 0u) rep.mean_airborne_speed_mps = static_cast<float>(sp_sum / static_cast<double>(rep.airborne_count));
  return rep;
}

ProceduralBoneMesh SkinMacroFollicleSebumSystem::build_follicle_bulbs_mesh(bool include_vellus_bulbs) const {
  ProceduralBoneMesh out{};
  out.fma_id = "FMA:70752";
  out.name = "Skin_HairFollicleBulbs";
  out.material = BoneMaterialKind::JointCapsule;
  out.hounsfield_units = 44.0f;

  std::vector<uint32_t> ids;
  ids.reserve(follicles_.size());
  for (uint32_t i = 0u; i < static_cast<uint32_t>(follicles_.size()); ++i) {
    if (include_vellus_bulbs || follicles_[i].kind != HairFollicleKind::Vellus) ids.push_back(i);
  }
  if (ids.empty()) return out;

  constexpr size_t kPer = 24u;
  std::vector<MacroMeshChunk> chunks((ids.size() + kPer - 1u) / kPer);
  run_parallel_range(0u, chunks.size(), [&](size_t cb, size_t ce) {
    for (size_t c = cb; c < ce; ++c) {
      const size_t i0 = c * kPer, i1 = std::min(ids.size(), i0 + kPer);
      auto& ch = chunks[c];
      for (size_t k = i0; k < i1; ++k) {
        const auto& f = follicles_[ids[k]];
        const float local_seb = (f.host_vertex < sebum_field_.vertices.size())
                                    ? sebum_field_.vertices[f.host_vertex].sebum_mass_ug_cm2
                                    : 0.0f;
        follicle_macro::append_pilosebaceous_histology_unit(ch, f, piloerection_01_, local_seb);
      }
    }
  }, 1u);
  merge_chunks(chunks, out, false);
  return out;
}

ProceduralBoneMesh SkinMacroFollicleSebumSystem::build_ostia_and_goosebump_relief_mesh() const {
  ProceduralBoneMesh out{};
  out.fma_id = "FMA:70752";
  out.name = "Skin_FollicularOstiaRelief";
  out.material = BoneMaterialKind::HumanSkin;
  out.hounsfield_units = 42.0f;
  if (follicles_.empty()) return out;

  constexpr size_t kPer = 32u;
  std::vector<MacroMeshChunk> chunks((follicles_.size() + kPer - 1u) / kPer);
  run_parallel_range(0u, chunks.size(), [&](size_t cb, size_t ce) {
    for (size_t c = cb; c < ce; ++c) {
      const size_t i0 = c * kPer, i1 = std::min(follicles_.size(), i0 + kPer);
      auto& ch = chunks[c];
      for (size_t k = i0; k < i1; ++k) {
        follicle_macro::append_ostium_goosebump_collar(ch, follicles_[k], piloerection_01_);
      }
    }
  }, 1u);
  merge_chunks(chunks, out, false);
  return out;
}

ProceduralBoneMesh SkinMacroFollicleSebumSystem::build_sebum_film_overlay_mesh() const {
  ProceduralBoneMesh out{};
  out.fma_id = "FMA:SkinSebumFilm";
  out.name = "Skin_SebumFilmOverlay";
  out.material = BoneMaterialKind::TearDropletRefractive;
  out.hounsfield_units = -85.0f;
  const size_t nv = sebum_field_.vertices.size();
  if (nv == 0u || host_positions_.size() < nv * 3u || host_indices_.empty()) return out;

  out.positions.resize(nv * 3u);
  out.normals.resize(nv * 3u);
  out.vertex_ao.resize(nv);
  out.vertex_material.assign(nv, static_cast<uint8_t>(BoneMaterialKind::TearDropletRefractive));
  out.vertex_joint_id = host_joint_a_;
  out.vertex_joint_id_b = host_joint_b_;
  out.vertex_joint_w_a = host_joint_wa_;
  out.indices = host_indices_;

  std::vector<uint8_t> pore_host(nv, 0u);
  for (const auto& f : follicles_) {
    if (f.host_vertex < nv) pore_host[f.host_vertex] = 1u;
  }

  run_parallel_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const auto& st = sebum_field_.vertices[i];
      const V3 p0 = load_v3(host_positions_, i), n0 = norm3(load_v3(host_normals_, i));
      const float pore_boost = (pore_host[i] != 0u && st.film_thickness_um > 0.25f) ? 1.14f : 1.0f;
      const float hm = st.film_thickness_um * 1e-6f * pore_boost;
      store_v3(out.positions, i, add3(p0, mul3(n0, (hm > 1e-8f) ? std::max(1.2e-5f, hm) : 5.0e-6f)));
      store_v3(out.normals, i, n0);
      const float sheen_01 = clamp01((st.film_thickness_um * pore_boost) / 3.5f);
      out.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(sheen_01 * 255.0f), 0L, 255L));
    }
  }, 64u);
  return out;
}

ProceduralBoneMesh SkinMacroFollicleSebumSystem::build_dandruff_flakes_mesh() const {
  ProceduralBoneMesh out{};
  out.fma_id = "FMA:SkinDandruff";
  out.name = "Skin_DandruffFlakes";
  out.material = BoneMaterialKind::KeratinNail;
  out.hounsfield_units = 48.0f;
  if (dandruff_flakes_.empty()) return out;

  constexpr size_t kPer = 24u;
  std::vector<MacroMeshChunk> chunks((dandruff_flakes_.size() + kPer - 1u) / kPer);
  run_parallel_range(0u, chunks.size(), [&](size_t cb, size_t ce) {
    for (size_t c = cb; c < ce; ++c) {
      const size_t i0 = c * kPer, i1 = std::min(dandruff_flakes_.size(), i0 + kPer);
      for (size_t k = i0; k < i1; ++k) follicle_macro::append_curled_keratin_flake(chunks[c], dandruff_flakes_[k]);
    }
  }, 1u);
  merge_chunks(chunks, out, false);
  return out;
}

ProceduralBoneMesh SkinMacroFollicleSebumSystem::build_macro_vellus_and_follicle_strands(
    const BodyVellusGeometryParams& vellus_params, bool include_terminal_strands, bool emit_ribbon_triangles) const {
  ProceduralBoneMesh out{};
  out.fma_id = "FMA:70752";
  out.name = "Hair_MacroVellusAndFollicles";
  out.material = BoneMaterialKind::HairVellusPeachFuzz;
  out.hounsfield_units = 35.0f;
  if (follicles_.empty()) return out;

  const float face_dens = clampf(vellus_params.facial_density_scale, 0.0f, 2.0f);
  const float face_lmul = clampf(vellus_params.facial_length_scale, 0.30f, 2.0f);
  const float body_dens = (vellus_params.body_vellus_density_01 > 0.0f) ? clamp01(vellus_params.body_vellus_density_01) : 1.0f;

  constexpr size_t kPer = 32u;
  std::vector<MacroMeshChunk> chunks((follicles_.size() + kPer - 1u) / kPer);
  run_parallel_range(0u, chunks.size(), [&](size_t cb, size_t ce) {
    std::vector<V3> spine;
    spine.reserve(6u);
    for (size_t c = cb; c < ce; ++c) {
      const size_t i0 = c * kPer, i1 = std::min(follicles_.size(), i0 + kPer);
      for (size_t k = i0; k < i1; ++k) {
        const auto& f = follicles_[k];
        const bool is_vel = (f.kind == HairFollicleKind::Vellus);
        if (!is_vel && !include_terminal_strands) continue;
        const uint32_t ss = random_seed_ ^ (f.follicle_id * 2246822519u);
        if (is_vel) {
          if (is_facial_vellus(f.region) && (face_dens <= 0.005f || (face_dens < 1.0f && rand01(ss + 1u) > face_dens))) continue;
          if (is_body_vellus(f.region) && body_dens < 1.0f && rand01(ss + 1u) > body_dens) continue;
        }

        const V3 r0 = make_v3(f.active_ostium_pos), rn = norm3(make_v3(f.surface_normal));
        V3 tf = sub3(make_v3(f.rest_flow_tangent), mul3(rn, dot3(make_v3(f.rest_flow_tangent), rn)));
        if (len3(tf) < 1e-5f) { V3 tv{}, tw{}; build_basis(rn, tf, tv, tw); } else tf = norm3(tf);
        const V3 ts = norm3(cross3(rn, tf));
        const float el = clampf(f.active_elevation_deg, 10.0f, 85.0f) * kDegToRad;
        const float sel = std::sin(el), cel = std::cos(el);
        const V3 em_dir = norm3(add3(mul3(tf, cel), mul3(rn, sel)));

        float lmm = f.shaft_length_mm;
        if (is_vel) lmm = clampf(is_facial_vellus(f.region) ? (lmm * face_lmul) : lmm, 1.2f, 4.5f);
        const float lm = lmm * 0.001f * height_scale_;
        const int nseg = is_vel ? 3 : 4;
        const float camp = lm * (0.04f + 0.08f * f.curl_01), ph = rand01(ss + 2u) * 2.0f * kPi;

        spine.clear();
        spine.push_back(r0);
        spine.push_back(add3(r0, mul3(em_dir, lm / static_cast<float>(nseg))));
        for (int s = 2; s <= nseg; ++s) {
          const float u = static_cast<float>(s) / static_cast<float>(nseg);
          const float droop = (is_vel ? 0.22f : 0.34f) * (1.0f - 0.55f * piloerection_01_) * (u - 1.0f / static_cast<float>(nseg));
          V3 q = add3(r0, add3(mul3(tf, lm * (cel * u + droop * 0.65f)),
                               add3(mul3(rn, std::max(0.00004f, lm * sel * u * (1.0f - droop * 0.45f))),
                                    mul3(ts, std::sin(u * 2.2f * kPi + ph) * camp * (u - 0.25f)))));
          const float oh = dot3(sub3(q, r0), rn), minh = std::max(0.00004f, 0.20f * sel * lm * u);
          if (oh < minh) q = add3(q, mul3(rn, minh - oh));
          spine.push_back(q);
        }

        const float diam = is_vel ? clampf(f.shaft_diameter_um, 18.0f, 38.0f) : clampf(f.shaft_diameter_um, 40.0f, 125.0f);
        const float r_ao = is_vel ? 0.76f : clampf(0.32f - 0.14f * clamp01(f.root_greasiness_01), 0.185f, 0.65f);
        const float t_ao = is_vel ? 0.94f : 0.62f;
        const VertMeta vm{200u, static_cast<uint8_t>(is_vel ? static_cast<uint8_t>(BoneMaterialKind::HairVellusPeachFuzz)
                                                            : f.hair_material_id),
                          f.joint_a, f.joint_b, f.joint_wa};
        append_strand_geometry(chunks[c], spine, 0.5f * diam * 1e-6f, r_ao, t_ao, vm, emit_ribbon_triangles);
      }
    }
  }, 1u);
  merge_chunks(chunks, out, emit_ribbon_triangles);
  return out;
}

SebumRegionSummary SkinMacroFollicleSebumSystem::summarize_sebum_region(SkinAnatomyRegion region) const noexcept {
  SebumRegionSummary s{};
  s.region = region;
  double da = 0.0, ta = 0.0, tha = 0.0, ra = 0.0, oa = 0.0;
  for (const auto& v : sebum_field_.vertices) {
    if (v.region != region) continue;
    ++s.vertex_count;
    const double a = static_cast<double>(std::max(1e-6f, v.vertex_area_cm2));
    s.total_area_cm2 += a;
    s.total_mass_ug += static_cast<double>(v.sebum_mass_ug_cm2) * a;
    da += static_cast<double>(v.sebaceous_density_cm2) * a;
    ta += static_cast<double>(v.film_thickness_um) * a;
    tha += static_cast<double>(v.water_contact_angle_deg) * a;
    ra += static_cast<double>(v.specular_roughness) * a;
    oa += static_cast<double>(v.oxidation_01) * a;
  }
  if (s.total_area_cm2 > 1e-12) {
    s.mean_sebaceous_density_cm2 = static_cast<float>(da / s.total_area_cm2);
    s.mean_mass_ug_cm2 = static_cast<float>(s.total_mass_ug / s.total_area_cm2);
    s.mean_thickness_um = static_cast<float>(ta / s.total_area_cm2);
    s.mean_contact_angle_deg = static_cast<float>(tha / s.total_area_cm2);
    s.mean_roughness = static_cast<float>(ra / s.total_area_cm2);
    s.mean_oxidation_01 = static_cast<float>(oa / s.total_area_cm2);
  }
  return s;
}

}  // namespace bs::anatomy
