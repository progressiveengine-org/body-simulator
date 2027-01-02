// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Macro/Histology Pilosebaceous Follicle Bulbs, Arrector Pili Goosebumps Relief,
 * Regional Cutaneous Sebum Kinetics & Scalp Micro-Desquamation Flake Engine
 * (`bs_anatomy`, C++20/C++26, strictly adults 18-95y).
 *
 * Shared modular header integrated cleanly by both `skin_macro_follicle_sebum.cpp`
 * and `hair_facial_and_body.cpp`, keeping every translation unit compact (< 1490 lines)
 * and maintaining 100% dual-edition parity (`BS_EDITION_FULL=1` and `BS_EDITION_FULL=0`).
 *
 * Capabilities:
 *   1. Histology-grade 3D pilosebaceous follicle unit (`append_pilosebaceous_histology_unit`):
 *      - Basal papilla invagination cup + pear-shaped hair bulb + suprabulbar neck +
 *        follicular bulge (arrector pili insertion) + isthmus + sebaceous vestibule +
 *        flared infundibular pore exit funnel.
 *      - Teardrop vascular dermal papilla + basal peribulbar capillary pedicle loop.
 *      - Embedded sub-dermal hair root shaft core rising continuously through the canal.
 *      - Multi-lobular holocrine sebaceous acini + connecting sebaceous excretory duct.
 *      - Volume-conserving arrector pili smooth muscle belly coupled to `piloerection_01`.
 *      - Optional T-zone sebaceous filament micro-plug + high-sebum pore exit lipid meniscus.
 *   2. Asymmetric 3D cutis anserina (goosebumps) elevation & ostium pore funnel relief
 *      (`eval_follicle_goosebump_displacement`, `append_ostium_goosebump_collar`).
 *   3. Regional physical sebum film distribution & wash-off kinetics
 *      (`eval_regional_sebum_kinetics`, `eval_surfactant_wash_keep`):
 *      - T-zone (nose > forehead > chin), scalp vertex root oiliness, sternum/upper-back
 *        midline seborrheic triangle, cheeks, matte limbs, and glabrous palms/soles (0).
 *      - Adult 18-95y postmenopausal/geriatric attenuation & UV squalene oxidation.
 *   4. Curled lamellar keratin micro-desquamation flakes (`<= 0.40 mm`) & tunable scalp
 *      hygiene controls (`ScalpMacroHygieneParams`, `build_scalp_micro_flakes_mesh`):
 *      - Default clean/subtle on freshly washed 22y Hannah; realistic xerosis bump at 90y;
 *        tunable root-shaft adherence and collar/shoulder settling via dryness & wash state.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/face_atlas.h"
#include "anatomy/hair/hair_common.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skin_macro_follicle_sebum.h"

namespace bs::anatomy {

/// Tunable scalp dryness, wash-off hygiene, micro-desquamation, and piloerection controls.
/// Defaults yield a clean, freshly washed scalp on 22y Hannah (ultra-subtle deep root scales,
/// zero shoulder/collar clutter) while allowing macro/histology and dryness sweeps.
struct ScalpMacroHygieneParams {
  float scalp_dryness_01 = 0.06f;          // [0..1] 0=hydrated clean, 0.15=mild xerosis, 1.0=flaky dry scalp
  float hours_since_wash = 0.0f;           // [0..120] h elapsed since shampoo wash (0=freshly washed)
  float dandruff_flake_max_mm = 0.40f;     // [0.12..0.40] mm hard ceiling for physiological micro-desquamation
  float shoulder_shed_fraction_01 = 0.0f;  // [0..1] fraction of shed micro-scales resting on collar/shoulders
  float piloerection_01 = 0.0f;            // [0..1] cutis anserina (goosebumps) body/vellus elevation reflex
  bool emit_micro_flakes_layer = true;     // Emits `Hair_ScalpMicroFlakes` (always skipped in morph=1 mode)
  bool emit_follicle_bulb_preview = false; // Optional macro/histology sub-dermal bulb attachment
};

namespace follicle_macro {

inline thread_local const ScalpMacroHygieneParams* g_active_scalp_hygiene_override = nullptr;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;

// Strictly binary vector helper (no unary operator-).
struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 make_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_arr3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 add3(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 sub3(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 mul3(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 neg3(const V3& a) noexcept { return {-a.x, -a.y, -a.z}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a, const V3& fb = V3{0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (std::isfinite(l) && l > 1e-8f) ? mul3(a, 1.0f / l) : fb;
}
inline V3 load_v3(const std::vector<float>& buf, size_t i) noexcept {
  return {buf[i * 3u], buf[i * 3u + 1u], buf[i * 3u + 2u]};
}
inline void store_v3(std::vector<float>& b, size_t i, const V3& v) noexcept {
  b[i * 3u] = v.x;
  b[i * 3u + 1u] = v.y;
  b[i * 3u + 2u] = v.z;
}
inline void push_v3(std::vector<float>& b, const V3& v) {
  b.push_back(v.x);
  b.push_back(v.y);
  b.push_back(v.z);
}
inline float clampf(float v, float lo, float hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * clamp01(t); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-7f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline float clamp_adult_age(float age_years) noexcept { return clampf(age_years, 18.0f, 95.0f); }
inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  return x ^ (x >> 16u);
}
inline float rand01(uint32_t s) noexcept { return static_cast<float>(hash_u32(s) & 0x00FFFFFFu) / 16777216.0f; }
inline float rand_signed(uint32_t s) noexcept { return rand01(s) * 2.0f - 1.0f; }

inline void build_basis(const V3& w_in, V3& u_out, V3& v_out, V3& w_out) noexcept {
  w_out = norm3(w_in);
  const V3 ref = (std::fabs(w_out.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  u_out = norm3(cross3(ref, w_out));
  v_out = norm3(cross3(w_out, u_out));
}

inline bool is_glabrous(SkinAnatomyRegion r) noexcept {
  return r == SkinAnatomyRegion::Palm || r == SkinAnatomyRegion::Sole;
}
inline bool is_tzone(SkinAnatomyRegion r) noexcept {
  return r == SkinAnatomyRegion::Forehead || r == SkinAnatomyRegion::Nose || r == SkinAnatomyRegion::Chin;
}
inline bool is_facial_vellus(SkinAnatomyRegion r) noexcept {
  return r == SkinAnatomyRegion::Cheek || r == SkinAnatomyRegion::EarHelix || is_tzone(r);
}
inline bool is_body_vellus(SkinAnatomyRegion r) noexcept {
  return !is_glabrous(r) && !is_facial_vellus(r) && r != SkinAnatomyRegion::Scalp &&
         r != SkinAnatomyRegion::Eyebrow && r != SkinAnatomyRegion::Axilla;
}

struct VertMeta {
  uint8_t ao = 210u;
  uint8_t mat = static_cast<uint8_t>(BoneMaterialKind::JointCapsule);
  uint8_t ja = 0u;
  uint8_t jb = 0u;
  float wa = 1.0f;
};

struct MacroMeshChunk {
  std::vector<float> pos, nrm, wa;
  std::vector<uint8_t> ao, ja, jb, mat;
  std::vector<int8_t> fiber_oct;
  std::vector<uint32_t> idx;
  std::vector<HairCurveSeg> curves;

  [[nodiscard]] uint32_t nv() const noexcept { return static_cast<uint32_t>(pos.size() / 3u); }
  uint32_t push_v(const V3& p, const V3& n, const VertMeta& m, const std::array<int8_t, 2>* oct = nullptr) {
    const uint32_t id = nv();
    push_v3(pos, p);
    push_v3(nrm, norm3(n));
    ao.push_back(m.ao);
    mat.push_back(m.mat);
    ja.push_back(m.ja);
    jb.push_back(m.jb);
    wa.push_back(m.wa);
    if (oct != nullptr) {
      fiber_oct.push_back((*oct)[0]);
      fiber_oct.push_back((*oct)[1]);
    }
    return id;
  }
  void push_tri(uint32_t a, uint32_t b, uint32_t c) {
    idx.push_back(a);
    idx.push_back(b);
    idx.push_back(c);
  }
};

inline void merge_chunks(const std::vector<MacroMeshChunk>& chunks, ProceduralBoneMesh& dst, bool with_fiber) {
  size_t tv = 0u, ti = 0u, tc = 0u;
  for (const auto& c : chunks) {
    tv += c.nv();
    ti += c.idx.size();
    tc += c.curves.size();
  }
  dst.positions.reserve(dst.positions.size() + tv * 3u);
  dst.normals.reserve(dst.normals.size() + tv * 3u);
  dst.vertex_ao.reserve(dst.vertex_ao.size() + tv);
  dst.vertex_material.reserve(dst.vertex_material.size() + tv);
  dst.vertex_joint_id.reserve(dst.vertex_joint_id.size() + tv);
  dst.vertex_joint_id_b.reserve(dst.vertex_joint_id_b.size() + tv);
  dst.vertex_joint_w_a.reserve(dst.vertex_joint_w_a.size() + tv);
  dst.indices.reserve(dst.indices.size() + ti);
  dst.hair_curves.reserve(dst.hair_curves.size() + tc);
  if (with_fiber) dst.vertex_fiber_oct.reserve(dst.vertex_fiber_oct.size() + tv * 2u);
  uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (const auto& c : chunks) {
    dst.positions.insert(dst.positions.end(), c.pos.begin(), c.pos.end());
    dst.normals.insert(dst.normals.end(), c.nrm.begin(), c.nrm.end());
    dst.vertex_ao.insert(dst.vertex_ao.end(), c.ao.begin(), c.ao.end());
    dst.vertex_material.insert(dst.vertex_material.end(), c.mat.begin(), c.mat.end());
    dst.vertex_joint_id.insert(dst.vertex_joint_id.end(), c.ja.begin(), c.ja.end());
    dst.vertex_joint_id_b.insert(dst.vertex_joint_id_b.end(), c.jb.begin(), c.jb.end());
    dst.vertex_joint_w_a.insert(dst.vertex_joint_w_a.end(), c.wa.begin(), c.wa.end());
    if (with_fiber) dst.vertex_fiber_oct.insert(dst.vertex_fiber_oct.end(), c.fiber_oct.begin(), c.fiber_oct.end());
    for (uint32_t id : c.idx) dst.indices.push_back(base + id);
    dst.hair_curves.insert(dst.hair_curves.end(), c.curves.begin(), c.curves.end());
    base += c.nv();
  }
}

inline void recompute_chunk_normals(MacroMeshChunk& ch, uint32_t v0, uint32_t v1, size_t i0, size_t i1) noexcept {
  if (v1 <= v0) return;
  std::vector<V3> acc(v1 - v0, V3{0.0f, 0.0f, 0.0f});
  for (size_t t = i0; t + 2u < i1; t += 3u) {
    const uint32_t a = ch.idx[t];
    const uint32_t b = ch.idx[t + 1u];
    const uint32_t c = ch.idx[t + 2u];
    if (a < v0 || a >= v1 || b < v0 || b >= v1 || c < v0 || c >= v1) continue;
    const V3 fn = cross3(sub3(load_v3(ch.pos, b), load_v3(ch.pos, a)),
                         sub3(load_v3(ch.pos, c), load_v3(ch.pos, a)));
    acc[a - v0] = add3(acc[a - v0], fn);
    acc[b - v0] = add3(acc[b - v0], fn);
    acc[c - v0] = add3(acc[c - v0], fn);
  }
  for (uint32_t k = 0u; k < v1 - v0; ++k) {
    const uint32_t vi = v0 + k;
    store_v3(ch.nrm, vi, norm3(acc[k], norm3(load_v3(ch.nrm, vi))));
  }
}

struct LatheRing {
  float z = 0.0f;
  float r = 0.0001f;
  uint8_t ao = 210u;
  float u_shift = 0.0f;  // Optional asymmetric lateral shift along local +u (goosebumps / traction)
};

inline void append_closed_lathe(
    MacroMeshChunk& ch,
    const V3& org,
    const V3& u,
    const V3& v,
    const V3& w,
    float z_bot,
    float z_top,
    const std::vector<LatheRing>& rings,
    int n_seg,
    VertMeta m,
    float rx_sc = 1.0f,
    float ry_sc = 1.0f) {
  if (rings.size() < 2u || n_seg < 5) return;
  const uint32_t v_begin = ch.nv();
  const size_t i_begin = ch.idx.size();
  m.ao = rings.front().ao;
  const uint32_t bot = ch.push_v(add3(add3(org, mul3(w, z_bot)), mul3(u, rings.front().u_shift)), neg3(w), m);
  const uint32_t base = ch.nv();
  for (const auto& rg : rings) {
    m.ao = rg.ao;
    const float rr = std::max(1.5e-6f, rg.r);
    const V3 ctr_rg = add3(add3(org, mul3(w, rg.z)), mul3(u, rg.u_shift));
    for (int j = 0; j < n_seg; ++j) {
      const float phi = (2.0f * kPi * static_cast<float>(j)) / static_cast<float>(n_seg);
      const V3 rad = add3(mul3(u, std::cos(phi) * rx_sc), mul3(v, std::sin(phi) * ry_sc));
      ch.push_v(add3(ctr_rg, mul3(rad, rr)), norm3(rad), m);
    }
  }
  m.ao = rings.back().ao;
  const uint32_t top = ch.push_v(add3(add3(org, mul3(w, z_top)), mul3(u, rings.back().u_shift)), w, m);
  const uint32_t ns = static_cast<uint32_t>(n_seg);
  for (uint32_t j = 0u; j < ns; ++j) ch.push_tri(bot, base + (j + 1u) % ns, base + j);
  for (size_t r = 0u; r + 1u < rings.size(); ++r) {
    const uint32_t rA = base + static_cast<uint32_t>(r) * ns;
    const uint32_t rB = base + static_cast<uint32_t>(r + 1u) * ns;
    for (uint32_t j = 0u; j < ns; ++j) {
      const uint32_t jn = (j + 1u) % ns;
      ch.push_tri(rA + j, rA + jn, rB + jn);
      ch.push_tri(rA + j, rB + jn, rB + j);
    }
  }
  const uint32_t rLast = base + static_cast<uint32_t>(rings.size() - 1u) * ns;
  for (uint32_t j = 0u; j < ns; ++j) ch.push_tri(rLast + j, rLast + (j + 1u) % ns, top);
  recompute_chunk_normals(ch, v_begin, ch.nv(), i_begin, ch.idx.size());
}

inline void append_ellipsoid(
    MacroMeshChunk& ch,
    const V3& ctr,
    const V3& u,
    const V3& v,
    const V3& w,
    float rx,
    float ry,
    float rz,
    int n_lat,
    int n_lon,
    const VertMeta& m) {
  const float erx = std::max(2e-6f, rx);
  const float ery = std::max(2e-6f, ry);
  const float erz = std::max(2e-6f, rz);
  std::vector<LatheRing> rings;
  rings.reserve(static_cast<size_t>(std::max(2, n_lat - 1)));
  for (int i = 1; i < n_lat; ++i) {
    const float th = kPi - (kPi * static_cast<float>(i)) / static_cast<float>(n_lat);
    rings.push_back({erz * std::cos(th), erx * std::sin(th), m.ao, 0.0f});
  }
  append_closed_lathe(ch, ctr, u, v, w, -erz, erz, rings, n_lon, m, 1.0f, ery / erx);
}

// ============================================================================
// 1. Histology-Grade Pilosebaceous Unit & Goosebumps Micro-Bump Relief
// ============================================================================

/// Appends one complete watertight 3D histological pilosebaceous follicle unit:
///   - Basal invaginated hair bulb + keratogenous neck + follicular bulge + isthmus +
///     sebaceous vestibule + flared infundibular pore exit funnel (`JointCapsule`),
///   - Vascular teardrop dermal papilla + peribulbar capillary pedicle (`SystemicArtery`),
///   - Embedded sub-dermal hair root shaft ascending cleanly to the ostium (`hair_material_id`),
///   - Multi-lobular holocrine sebaceous gland acini + connecting excretory duct (`SubcutaneousAdipose`),
///   - Volume-conserving arrector pili smooth muscle belly (`SkeletalMuscleBelly`),
///   - Optional T-zone sebaceous filament micro-plug (`DentalPlaque`) & high-sebum pore exit meniscus.
inline void append_pilosebaceous_histology_unit(
    MacroMeshChunk& ch,
    const HairFollicleUnit& f,
    float piloerection_01,
    float local_sebum_ug_cm2) {
  const V3 ost = make_v3(f.active_ostium_pos);
  const V3 bulb = make_v3(f.bulb_center);
  const V3 cvec = sub3(ost, bulb);
  const float clen = std::max(0.00025f, len3(cvec));
  V3 u{}, v{}, w{};
  build_basis(cvec, u, v, w);

  const bool is_term = (f.kind != HairFollicleKind::Vellus);
  const int n_seg = is_term ? 10 : 8;
  const float pilo = clamp01(piloerection_01);
  const float rb = std::max(0.000035f, f.bulb_radius_mm * 0.001f);
  const float rsh = std::max(0.000020f, rb * 0.46f + f.root_sheath_thickness_mm * 0.00032f);
  const float r_bulge = std::max(rsh * 1.18f, rb * 0.74f);
  const float r_isth = std::max(0.000018f, rsh * 0.88f);
  const float rost = std::max(0.000025f, 0.48f * f.ostium_diameter_mm * 0.001f * (1.0f + 0.14f * f.sebaceous_filament_plug_01));
  const VertMeta m_sh{215u, static_cast<uint8_t>(BoneMaterialKind::JointCapsule), f.joint_a, f.joint_b, f.joint_wa};

  const float z_neck = std::min(clen * 0.22f, 0.85f * rb);
  const float z_bulge = std::max(z_neck + 0.08f * clen, clen * 0.36f);
  const float z_isth = std::max(z_bulge + 0.08f * clen, clen * 0.56f);
  const float z_vest = std::max(z_isth + 0.06f * clen, clen * 0.68f);
  const float z_inf = std::max(z_vest + 0.08f * clen, clen * 0.88f);

  // 1. Invaginated pear-shaped hair bulb + follicular bulge + isthmus + infundibular pore exit funnel.
  append_closed_lathe(ch, bulb, u, v, w, -0.32f * rb, clen, {
      {-0.82f * rb, 0.48f * rb, 168u, 0.0f},  // Basal papilla cup rim
      {-0.58f * rb, 0.94f * rb, 198u, 0.0f},  // Lower bulb matrix flare
      {-0.08f * rb, 1.00f * rb, 224u, 0.0f},  // Peak hair bulb equator
      {0.44f * rb,  0.74f * rb, 218u, 0.0f},  // Suprabulbar keratogenous taper
      {z_neck,      rsh * 0.98f, 212u, 0.0f}, // Lower shaft sheath
      {z_bulge,     r_bulge,    222u, 0.0f},  // Follicular bulge (arrector pili insertion & stem niche)
      {z_isth,      r_isth,     208u, 0.0f},  // Isthmus constriction
      {z_vest,      rsh * 1.12f, 212u, 0.0f}, // Sebaceous duct vestibule
      {z_inf,       lerpf(rsh, rost, 0.58f), 196u, 0.0f},  // Infundibular flare
      {clen * 0.97f, rost, 178u, 0.0f},       // Epidermal pore exit lip
  }, n_seg, m_sh);

  // 2. Vascular Dermal Papilla inside the basal cup + delicate capillary nutrient pedicle.
  const float rp = std::max(0.000018f, f.dermal_papilla_radius_mm * 0.001f);
  const V3 pap_c = make_v3(f.dermal_papilla_pos);
  const VertMeta m_pap{214u, static_cast<uint8_t>(BoneMaterialKind::SystemicArtery), f.joint_a, f.joint_b, f.joint_wa};
  append_ellipsoid(ch, pap_c, u, v, w, rp, rp * 0.96f, rp * 1.32f, 5, 8, m_pap);
  // Basal dermal capillary pedicle stalk anchoring papilla to reticular vascular plexus.
  append_closed_lathe(ch, sub3(pap_c, mul3(w, rp * 1.75f)), u, v, w, 0.0f, rp * 1.10f, {
      {0.08f * rp, rp * 0.42f, 182u, 0.0f},
      {0.52f * rp, rp * 0.34f, 196u, 0.0f},
      {0.96f * rp, rp * 0.50f, 208u, 0.0f},
  }, 6, m_pap);

  // 3. Embedded sub-dermal keratin hair root shaft core anchored in bulb matrix up through pore funnel.
  const float r_shaft = std::max(8.5e-6f, 0.50f * clampf(f.shaft_diameter_um, 16.0f, 130.0f) * 1e-6f);
  const VertMeta m_root{190u, f.hair_material_id, f.joint_a, f.joint_b, f.joint_wa};
  append_closed_lathe(ch, bulb, u, v, w, 0.05f * rb, clen + 0.00004f, {
      {0.12f * rb, r_shaft * 1.35f, 155u, 0.0f},  // Soft unkeratinized root club
      {0.55f * rb, r_shaft * 1.08f, 175u, 0.0f},  // Keratogenous zone
      {clen * 0.52f, r_shaft,       195u, 0.0f},  // Intrafollicular shaft
      {clen * 0.98f, r_shaft * 0.96f, 210u, 0.0f},// Pore exit shaft collar
  }, 6, m_root);

  // 4. Holocrine Sebaceous Gland multi-lobular acini + connecting excretory duct into canal wall.
  const V3 gc = make_v3(f.sebaceous_gland_pos);
  const float rg = std::max(0.00004f, f.sebaceous_gland_radius_mm * 0.001f);
  const int nlob = std::clamp<int>(static_cast<int>(f.sebaceous_lobule_count), 2, 5);
  const VertMeta m_seb{232u, static_cast<uint8_t>(BoneMaterialKind::SubcutaneousAdipose), f.joint_a, f.joint_b, f.joint_wa};
  const V3 vest_pt = add3(bulb, mul3(w, z_vest));
  const V3 duct_vec = sub3(gc, vest_pt);
  const float duct_len = len3(duct_vec);
  if (duct_len > 1e-5f) {
    V3 du{}, dv{}, dw{};
    build_basis(duct_vec, du, dv, dw);
    const float r_duct = std::max(0.000018f, std::min(rg * 0.42f, rsh * 0.72f));
    append_closed_lathe(ch, vest_pt, du, dv, dw, 0.0f, duct_len, {
        {0.08f * duct_len, r_duct * 0.92f, 212u, 0.0f},
        {0.50f * duct_len, r_duct * 0.78f, 224u, 0.0f},
        {0.92f * duct_len, r_duct * 1.12f, 232u, 0.0f},
    }, 6, m_seb);
  }
  for (int l = 0; l < nlob; ++l) {
    const float a = (2.0f * kPi * static_cast<float>(l)) / static_cast<float>(nlob);
    const float z_off = ((l % 2) == 0 ? 0.24f : -0.22f) * rg;
    const V3 lo = add3(mul3(u, std::cos(a) * rg * 0.46f),
                       add3(mul3(v, std::sin(a) * rg * 0.46f), mul3(w, z_off)));
    const float lob_var = 0.92f + 0.16f * rand01(f.follicle_id * 31u + static_cast<uint32_t>(l) * 17u);
    append_ellipsoid(ch, add3(gc, lo), u, v, w, rg * 0.72f * lob_var, rg * 0.66f * lob_var, rg * 0.86f * lob_var,
                     5, 7, m_seb);
  }

  // 5. Arrector Pili smooth muscle belly (volume-conserving contractile thickening with piloerection).
  if (f.has_arrector_pili) {
    const V3 a = make_v3(f.arrector_pili_insertion);
    const V3 b = make_v3(f.arrector_pili_origin);
    const V3 mvec = sub3(b, a);
    const float ml = len3(mvec);
    if (ml > 1e-5f) {
      V3 mu{}, mv{}, mw{};
      build_basis(mvec, mu, mv, mw);
      const float contract_thick = 1.0f / std::sqrt(std::max(0.68f, 1.0f - 0.26f * pilo));
      const float mr = std::max(0.000024f, rb * 0.28f * contract_thick);
      append_closed_lathe(ch, a, mu, mv, mw, 0.0f, ml, {
          {0.05f * ml, mr * 0.78f, 188u, 0.0f},  // Elastic tendon bulge insertion
          {0.32f * ml, mr * 1.08f, 204u, 0.0f},  // Contractile smooth muscle spindle belly
          {0.66f * ml, mr * 1.02f, 202u, 0.0f},
          {0.95f * ml, mr * 0.72f, 186u, 0.0f},  // Papillary dermis tether fan
      }, 6, {198u, static_cast<uint8_t>(BoneMaterialKind::SkeletalMuscleBelly), f.joint_a, f.joint_b, f.joint_wa});
    }
  }

  // 6. Optional T-zone sebaceous filament micro-plug & high-sebum pore exit lipid meniscus.
  if (f.sebaceous_filament_plug_01 > 0.15f) {
    const float pl = std::min(clen * 0.34f, 0.00046f) * f.sebaceous_filament_plug_01;
    const float rpl = rost * 0.80f;
    append_closed_lathe(ch, sub3(ost, mul3(w, pl)), u, v, w, 0.0f, pl, {
        {0.12f * pl, rpl * 0.58f, 178u, 0.0f},
        {0.58f * pl, rpl * 0.90f, 202u, 0.0f},
        {0.92f * pl, rpl * 1.02f, 218u, 0.0f},
    }, 6, {210u, static_cast<uint8_t>(BoneMaterialKind::DentalPlaque), f.joint_a, f.joint_b, f.joint_wa});
  }
  if (local_sebum_ug_cm2 > 85.0f) {
    const float oil_w = clamp01((local_sebum_ug_cm2 - 85.0f) / 160.0f);
    const float mh = (0.000018f + 0.000028f * oil_w);
    const float rm = rost * (1.10f + 0.25f * oil_w);
    append_closed_lathe(ch, sub3(ost, mul3(w, mh * 0.35f)), u, v, w, 0.0f, mh, {
        {0.15f * mh, rm * 1.05f, 205u, 0.0f},
        {0.75f * mh, rm * 0.82f, 238u, 0.0f},
    }, 6, {220u, static_cast<uint8_t>(BoneMaterialKind::TearDropletRefractive), f.joint_a, f.joint_b, f.joint_wa});
  }
}

/// Evaluates asymmetric 3D perifollicular goosebump micro-bump and recessed infundibular
/// pore exit funnel displacement on a host skin vertex `p0` relative to follicle `f`.
/// Strictly preserves physiological host lift in [0.30..0.85] mm at r=0 when piloerection=1.
inline void eval_follicle_goosebump_displacement(
    const HairFollicleUnit& f,
    const V3& p0,
    float pilo_s,
    float& out_papule_m,
    float& out_ostium_dip_m) noexcept {
  out_papule_m = 0.0f;
  out_ostium_dip_m = 0.0f;
  const V3 fn = norm3(make_v3(f.surface_normal));
  const V3 rel = sub3(p0, make_v3(f.ostium_pos));
  const float dn = dot3(rel, fn);
  if (std::fabs(dn) > 0.0045f) return;

  const V3 tang_rel = sub3(rel, mul3(fn, dn));
  const float r = len3(tang_rel);
  const float rad_m = f.papule_radius_mm * 0.001f;
  if (r > rad_m * 2.6f) return;

  // Tangent-aligned arrector pili traction asymmetry: steeper elevation behind emergence,
  // ultra-subtle tether depression on the muscle anchorage flank (`r ~ 1.25 * rad_m`).
  const V3 tf = norm3(sub3(make_v3(f.rest_flow_tangent), mul3(fn, dot3(make_v3(f.rest_flow_tangent), fn))));
  const float along_t = dot3(tang_rel, tf);
  const float asym_shift = 0.14f * rad_m * pilo_s;
  const float rx_eff = std::max(0.0f, r - asym_shift * clampf(along_t / std::max(1e-5f, r), -1.0f, 1.0f) * 0.35f);
  const float sig = std::max(0.00025f, 0.56f * rad_m);
  const float h_pap_m = f.active_papule_height_mm * 0.001f;
  float pap = h_pap_m * std::exp(-0.5f * (rx_eff * rx_eff) / (sig * sig));

  // Subtle arrector-pili dermal tether dimple at r ~ 1.1..1.7 * rad_m along +tf (zero at r=0).
  if (pilo_s > 0.05f && along_t > 0.35f * rad_m) {
    const float u_dimp = (r - 1.28f * rad_m) / std::max(0.00025f, 0.42f * rad_m);
    const float dimp = 0.065f * h_pap_m * std::exp(-0.5f * u_dimp * u_dimp);
    pap = std::max(0.0f, pap - dimp);
  }
  out_papule_m = pap;

  // Recessed epidermal infundibular pore exit funnel (everts partially as piloerection rises).
  const float dil = 1.0f + 0.16f * clamp01(f.sebaceous_filament_plug_01);
  const float r_ost = std::max(0.00004f, 0.5f * f.ostium_diameter_mm * 0.001f * dil);
  if (r < r_ost * 3.0f) {
    out_ostium_dip_m = (f.ostium_depth_mm * 0.001f) * lerpf(0.85f, 0.20f, pilo_s) *
                       std::exp(-0.5f * (r * r) / (r_ost * r_ost));
  }
}

/// Appends one watertight 3D perifollicular goosebump collar & infundibular pore exit funnel.
inline void append_ostium_goosebump_collar(
    MacroMeshChunk& ch,
    const HairFollicleUnit& f,
    float piloerection_01) {
  const V3 fn = norm3(make_v3(f.surface_normal));
  V3 tf = sub3(make_v3(f.rest_flow_tangent), mul3(fn, dot3(make_v3(f.rest_flow_tangent), fn)));
  V3 u{}, v{}, w{};
  if (len3(tf) > 1e-5f) {
    w = fn;
    u = norm3(tf);
    v = norm3(cross3(w, u));
  } else {
    build_basis(fn, u, v, w);
  }
  const float pilo = clamp01(piloerection_01);
  const float hp = std::max(0.00004f, f.active_papule_height_mm * 0.001f);
  const float rp = std::max(0.00035f, f.papule_radius_mm * 0.001f);
  const float ro = std::max(0.00004f, 0.5f * f.ostium_diameter_mm * 0.001f * (1.0f + 0.14f * f.sebaceous_filament_plug_01));
  const float zd = hp - std::min(hp * 0.35f, f.ostium_depth_mm * 0.00045f * lerpf(1.0f, 0.55f, pilo));
  const float skew = 0.08f * rp * pilo;
  append_closed_lathe(ch, make_v3(f.ostium_pos), u, v, w, -0.00008f, zd - 0.00002f, {
      {-0.00005f, rp * 0.96f, 194u, 0.0f},
      {0.22f * hp, rp * 0.74f, 214u, skew * 0.35f},
      {0.68f * hp, rp * 0.42f, 232u, skew * 0.75f},
      {0.96f * hp, std::max(ro * 1.55f, rp * 0.20f), 236u, skew},
      {hp,         std::max(ro * 1.32f, rp * 0.15f), 226u, skew * 0.85f},
      {zd,         ro,         162u, skew * 0.55f},
  }, 10, {215u, static_cast<uint8_t>(BoneMaterialKind::HumanSkin), f.joint_a, f.joint_b, f.joint_wa});
}

// ============================================================================
// 2. Regional Physical Sebum Film Distribution & Wash-Off Kinetics
// ============================================================================

struct RegionalSebumKinetics {
  float eq_coeff = 0.34f;     // Equilibrium ug/cm^2 per gland/cm^2 before age/temp/hormone scaling
  float fast_weight = 0.58f;  // Fast follicular reservoir rebound fraction
  float tau_fast_h = 2.6f;    // Fast rebound time constant (hours)
  float tau_slow_h = 16.5f;   // Slow holocrine synthesis replenishment constant (hours)
  float ox_tau_h = 36.0f;     // Squalene peroxidation yellowing time constant (hours)
};

inline float eval_age_sebum_factor(float age_years) noexcept {
  const float a = clamp_adult_age(age_years);
  return clampf(1.0f - 0.20f * smoothstep01(32.0f, 60.0f, a) - 0.44f * smoothstep01(58.0f, 92.0f, a), 0.32f, 1.05f);
}

inline float eval_temp_sebum_factor(float skin_temp_c) noexcept {
  return clampf(1.0f + 0.09f * (clampf(skin_temp_c, 22.0f, 41.0f) - 33.5f), 0.45f, 1.65f);
}

/// Evaluates regionally distinct sebum replenishment kinetics across T-zone, scalp root,
/// sternum/upper-back seborrheic triangle, cheeks, matte limbs, and glabrous palms/soles.
[[nodiscard]] inline RegionalSebumKinetics eval_regional_sebum_kinetics(
    SkinAnatomyRegion region,
    const V3& pos,
    float height_scale) noexcept {
  RegionalSebumKinetics k{};
  const float hs = std::max(0.55f, height_scale);
  const float ax = std::fabs(pos.x) / hs;
  switch (region) {
    case SkinAnatomyRegion::Nose:
      k = {0.362f, 0.62f, 2.15f, 14.5f, 28.0f};
      break;
    case SkinAnatomyRegion::Forehead:
      k = {0.340f, 0.60f, 2.35f, 15.5f, 30.0f};
      break;
    case SkinAnatomyRegion::Chin:
      k = {0.338f, 0.58f, 2.50f, 16.0f, 31.0f};
      break;
    case SkinAnatomyRegion::Scalp:
      k = {0.352f, 0.60f, 2.40f, 15.0f, 42.0f};
      break;
    case SkinAnatomyRegion::Eyebrow:
      k = {0.345f, 0.58f, 2.55f, 16.0f, 34.0f};
      break;
    case SkinAnatomyRegion::UpperChest: {
      // Mid-sternal seborrheic V-triangle: rich lipid sheen near sternum, tapering laterally.
      const float stern_mid = std::exp(-std::pow(ax / 0.078f, 2.0f));
      k = {lerpf(0.285f, 0.375f, stern_mid), 0.56f, 2.75f, 17.0f, 44.0f};
      break;
    }
    case SkinAnatomyRegion::UpperBack: {
      // Interscapular upper-back seborrheic triangle peaking along thoracic midline.
      const float back_mid = std::exp(-std::pow(ax / 0.092f, 2.0f));
      k = {lerpf(0.295f, 0.382f, back_mid), 0.56f, 2.75f, 17.0f, 46.0f};
      break;
    }
    case SkinAnatomyRegion::Cheek: {
      const float paranasal = std::exp(-std::pow(std::max(0.0f, ax - 0.025f) / 0.045f, 2.0f));
      k = {lerpf(0.305f, 0.348f, paranasal), 0.55f, 2.85f, 17.5f, 32.0f};
      break;
    }
    case SkinAnatomyRegion::Forearm:
    case SkinAnatomyRegion::LowerLeg:
    case SkinAnatomyRegion::DorsalHand:
      k = {0.295f, 0.52f, 3.25f, 19.0f, 40.0f};
      break;
    case SkinAnatomyRegion::Palm:
    case SkinAnatomyRegion::Sole:
      k = {0.0f, 0.0f, 1.0f, 1.0f, 100.0f};
      break;
    default:
      k = {0.325f, 0.56f, 2.80f, 17.0f, 38.0f};
      break;
  }
  return k;
}

/// Evaluates regional residual sebum retention factor after surfactant wash (preserves exact 85-95%
/// global removal while capturing tiny pore-reservoir retention on nose vs clean matte limbs).
[[nodiscard]] inline float eval_surfactant_wash_keep(
    SkinAnatomyRegion region,
    float surfactant_efficiency_01) noexcept {
  const float base_keep = 1.0f - clampf(surfactant_efficiency_01, 0.0f, 0.98f);
  if (region == SkinAnatomyRegion::Nose) return clampf(base_keep * 1.04f, 0.0f, 1.0f);
  if (region == SkinAnatomyRegion::Forearm || region == SkinAnatomyRegion::LowerLeg ||
      region == SkinAnatomyRegion::DorsalHand) {
    return clampf(base_keep * 0.94f, 0.0f, 1.0f);
  }
  return base_keep;
}

// ============================================================================
// 3. Curled Lamellar Keratin Micro-Flakes & Scalp/Shoulder Desquamation
// ============================================================================

/// Appends one watertight, curled irregular 5-8 sided keratin corneocyte micro-flake.
/// Models natural edge dehydration curl, beveled translucent rim, and shaft wrap for HairShaftClung.
inline void append_curled_keratin_flake(MacroMeshChunk& ch, const DandruffFlake& fl) {
  const uint32_t n = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(fl.polygon_sides), 5, 8));
  const V3 ctr = make_v3(fl.position);
  const V3 wn = norm3(make_v3(fl.normal));
  V3 t1 = sub3(make_v3(fl.tangent), mul3(wn, dot3(make_v3(fl.tangent), wn)));
  if (len3(t1) < 1e-5f) {
    V3 tmp_v{}, tmp_w{};
    build_basis(wn, t1, tmp_v, tmp_w);
  } else {
    t1 = norm3(t1);
  }
  const V3 t2 = norm3(cross3(wn, t1));
  const float rad_m = std::max(0.000055f, fl.radius_mm * 0.001f);
  const float aspect = clampf(fl.aspect_ratio, 0.85f, 1.85f);
  const float ht_ctr = std::max(6.5e-6f, 0.5f * fl.thickness_um * 1e-6f);
  const float ht_rim = ht_ctr * ((fl.type == DandruffType::OilySeborrheic) ? 0.72f : 0.48f);
  const float lum = clamp01(0.30f * fl.albedo_rgb[0] + 0.59f * fl.albedo_rgb[1] + 0.11f * fl.albedo_rgb[2]);
  const uint8_t j_id = (fl.state == FlakeAttachmentState::ShoulderResting)
                           ? static_cast<uint8_t>(RigJointId::Thorax)
                           : static_cast<uint8_t>(RigJointId::Cranium);
  const VertMeta m_core{
      static_cast<uint8_t>(std::clamp(std::lround(lum * 255.0f), 90L, 255L)),
      static_cast<uint8_t>(fl.type == DandruffType::OilySeborrheic ? BoneMaterialKind::DentalPlaque
                                                                   : BoneMaterialKind::KeratinNail),
      j_id, j_id, 1.0f};
  VertMeta m_edge = m_core;
  m_edge.ao = static_cast<uint8_t>(std::min<int>(255, static_cast<int>(m_core.ao) + 12));

  const float curl_axis = rand01(fl.shape_seed + 71u) * 2.0f * kPi;
  const float curl_k = (fl.type == DandruffType::OilySeborrheic)
                           ? 0.06f
                           : ((fl.state == FlakeAttachmentState::HairShaftClung) ? 0.16f : 0.12f);

  std::array<V3, 8u> tr{}, br{}, rn{};
  for (uint32_t j = 0u; j < n; ++j) {
    const float phi = (2.0f * kPi * static_cast<float>(j)) / static_cast<float>(n) +
                      rand_signed(fl.shape_seed + j * 13u + 1u) * (0.24f * kPi / static_cast<float>(n));
    const float rm = 0.72f + 0.42f * rand01(fl.shape_seed + j * 17u + 3u);
    const float cx = std::cos(phi) * rad_m * rm * std::sqrt(aspect);
    const float cy = std::sin(phi) * rad_m * rm / std::sqrt(aspect);
    const V3 rv = add3(mul3(t1, cx), mul3(t2, cy));
    // Anisotropic dehydration curl (stronger along one principal keratin axis like real shed scales).
    const float aniso_c = 0.55f + 0.45f * std::pow(std::cos(phi - curl_axis), 2.0f);
    const float curl = curl_k * rad_m * rm * rm * aniso_c;
    tr[j] = add3(add3(ctr, rv), mul3(wn, curl + ht_rim));
    br[j] = add3(add3(ctr, rv), mul3(wn, curl - ht_rim));
    rn[j] = norm3(rv, t1);
  }

  const uint32_t tc = ch.push_v(add3(ctr, mul3(wn, ht_ctr)), wn, m_core);
  const uint32_t tb = ch.nv();
  for (uint32_t j = 0u; j < n; ++j) ch.push_v(tr[j], wn, m_edge);
  const uint32_t bc = ch.push_v(add3(ctr, mul3(wn, -ht_ctr)), neg3(wn), m_core);
  const uint32_t bb = ch.nv();
  for (uint32_t j = 0u; j < n; ++j) ch.push_v(br[j], neg3(wn), m_edge);
  const uint32_t st = ch.nv();
  for (uint32_t j = 0u; j < n; ++j) ch.push_v(tr[j], rn[j], m_edge);
  const uint32_t sb = ch.nv();
  for (uint32_t j = 0u; j < n; ++j) ch.push_v(br[j], rn[j], m_edge);

  for (uint32_t j = 0u; j < n; ++j) {
    const uint32_t jn = (j + 1u) % n;
    ch.push_tri(tc, tb + j, tb + jn);
    ch.push_tri(bc, bb + jn, bb + j);
    ch.push_tri(sb + j, sb + jn, st + jn);
    ch.push_tri(sb + j, st + jn, st + j);
  }
}

/// Evaluates physically realistic physiological dry vs oily flake major span (mm).
/// For mild dryness (`sev <= 0.30`), strictly stays inside the realistic micro-desquamation band
/// `[0.25..0.40] mm`; for heavier clinical pityriasis, spans a bimodal `[0.25..0.40]` + `[0.40..1.38] mm` mix.
[[nodiscard]] inline float eval_dandruff_flake_span_mm(
    DandruffType type,
    float severity_01,
    float local_sebum_ug_cm2,
    uint32_t seed) noexcept {
  const float u = rand01(seed + 10u);
  if (type == DandruffType::DryPityriasis) {
    if (severity_01 <= 0.30f) {
      return lerpf(0.25f, 0.40f, u);
    }
    // Bimodal distribution: ~45% fine <=0.40 mm micro-desquamation scales + ~55% clinical scales.
    if (rand01(seed + 53u) < 0.45f) {
      return lerpf(0.25f, 0.40f, u);
    }
    return lerpf(0.40f, 1.36f, std::pow(u, 1.25f));
  }
  const float seb01 = clamp01(std::max(local_sebum_ug_cm2, 60.0f) / 210.0f);
  return lerpf(0.80f, 2.20f + 0.40f * seb01, u);
}

/// Builds a physical micro-desquamation flake layer (`Hair_ScalpMicroFlakes`) anchored on the live
/// scalp parting/root hair shafts and optionally shed onto the live trapezius/shoulder deck.
/// Every emitted keratin scale is strictly <= 0.40 mm (clean & unobtrusive on freshly washed Hannah).
[[nodiscard]] inline ProceduralBoneMesh build_scalp_micro_flakes_mesh(
    const std::vector<hair_detail::V3>& f_pos,
    const std::vector<hair_detail::V3>& f_nrm,
    const FaceAtlas& atlas,
    const hair_detail::HeadSurfaceCollider& collider,
    const ProceduralBoneMesh* torso_skin,
    const hair_detail::V3& head_c,
    float h_scale,
    const ScalpMacroHygieneParams& hygiene,
    bool is_bald,
    uint32_t base_seed) {
  ProceduralBoneMesh out{};
  out.fma_id = "FMA:SkinDandruff";
  out.name = "Hair_ScalpMicroFlakes";
  out.material = BoneMaterialKind::KeratinNail;
  out.hounsfield_units = 48.0f;

  const float dry = clamp01(hygiene.scalp_dryness_01);
  const float hrs = std::max(0.0f, hygiene.hours_since_wash);
  const float oil_w = clamp01(hrs / 72.0f);
  if (!hygiene.emit_micro_flakes_layer || (dry <= 0.02f && oil_w <= 0.08f)) return out;

  const float hs = std::max(0.55f, h_scale);
  const float max_mm = clampf(hygiene.dandruff_flake_max_mm, 0.12f, 0.40f);
  const size_t nv = f_pos.size();
  std::vector<uint32_t> scalp_pool;
  scalp_pool.reserve(512u);
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.follicles[i * 4u] < 135u) continue;
    if (f_pos[i].y < head_c.y + 0.015f * hs) continue;
    scalp_pool.push_back(static_cast<uint32_t>(i));
  }
  if (scalp_pool.empty()) return out;

  // Freshly washed clean Hannah (dry~0.06, hrs=0): ~16 ultra-tiny subtle root micro-scales.
  // High dryness (dry=0.8..1.0): up to ~160 realistic <= 0.40 mm scales across roots & shoulders.
  const float eff_sev = clamp01(dry + 0.35f * oil_w);
  const size_t n_total = static_cast<size_t>(std::clamp(std::lround(10.0f + 150.0f * eff_sev), 0L, 180L));
  if (n_total == 0u) return out;

  // Collect optional shoulder/collar receiving vertices from live `Skin_IntegumentTorso`.
  std::vector<uint32_t> shoulder_pool;
  const float shed_frac = (dry > 0.14f || hygiene.shoulder_shed_fraction_01 > 0.01f)
                              ? clamp01(hygiene.shoulder_shed_fraction_01)
                              : 0.0f;
  if (torso_skin != nullptr && shed_frac > 0.01f) {
    const size_t tnv = torso_skin->positions.size() / 3u;
    shoulder_pool.reserve(256u);
    for (size_t i = 0u; i < tnv; ++i) {
      const float px = torso_skin->positions[i * 3u];
      const float py = torso_skin->positions[i * 3u + 1u];
      const float pz = torso_skin->positions[i * 3u + 2u];
      const float ny = (i * 3u + 2u < torso_skin->normals.size()) ? torso_skin->normals[i * 3u + 1u] : 0.0f;
      const float ax = std::fabs(px) / hs;
      // Superior trapezius / clavicle collar shelf directly below cranium.
      if (ny > 0.48f && ax > 0.062f && ax < 0.215f &&
          py < head_c.y - 0.155f * hs && py > head_c.y - 0.320f * hs &&
          std::fabs(pz - head_c.z) < 0.095f * hs) {
        shoulder_pool.push_back(static_cast<uint32_t>(i));
      }
    }
  }

  MacroMeshChunk ch{};
  const bool oily_mode = (oil_w > 0.55f && dry < 0.45f);
  for (size_t k = 0u; k < n_total; ++k) {
    const uint32_t fs = base_seed ^ (static_cast<uint32_t>(k) * 2654435761u + 0x51A7u);
    DandruffFlake fl{};
    fl.flake_id = static_cast<uint32_t>(k + 1u);
    fl.type = oily_mode ? DandruffType::OilySeborrheic : DandruffType::DryPityriasis;
    fl.shape_seed = hash_u32(fs + 19u);
    fl.polygon_sides = static_cast<uint8_t>(5u + (hash_u32(fs + 3u) % 4u));
    fl.aspect_ratio = lerpf(1.05f, 1.55f, rand01(fs + 5u));

    const float span_lo = std::min(0.14f, max_mm * 0.50f);
    const float span_hi = lerpf(std::min(0.28f, max_mm), max_mm, smoothstep01(0.08f, 0.75f, eff_sev));
    fl.major_span_mm = clampf(lerpf(span_lo, span_hi, rand01(fs + 7u)), 0.12f, max_mm);
    fl.radius_mm = 0.5f * fl.major_span_mm;
    fl.thickness_um = lerpf(14.0f, oily_mode ? 36.0f : 24.0f, rand01(fs + 9u));
    fl.albedo_rgb = oily_mode ? std::array<float, 3>{0.91f, 0.82f, 0.56f}
                              : std::array<float, 3>{0.96f, 0.95f, 0.91f};

    const bool on_shoulder = (!shoulder_pool.empty() && rand01(fs + 11u) < shed_frac);
    if (on_shoulder) {
      const uint32_t ti = shoulder_pool[(k * 131u + (hash_u32(fs + 13u) % 11u)) % shoulder_pool.size()];
      const V3 sp = load_v3(torso_skin->positions, ti);
      const V3 sn = norm3(load_v3(torso_skin->normals, ti));
      V3 tu{}, tv{}, tw{};
      build_basis(sn, tu, tv, tw);
      fl.state = FlakeAttachmentState::ShoulderResting;
      fl.position = to_arr3(add3(sp, mul3(sn, 0.00018f * hs)));
      fl.normal = to_arr3(sn);
      fl.tangent = to_arr3(tu);
    } else {
      const uint32_t vi = scalp_pool[(k * 157u + (hash_u32(fs + 15u) % 13u)) % scalp_pool.size()];
      const hair_detail::V3 p_raw = f_pos[vi];
      const hair_detail::V3 n_raw = f_nrm[vi];
      const bool shaft_clung = (!is_bald && rand01(fs + 17u) < (0.58f - 0.15f * oil_w));
      const float root_lift = shaft_clung ? ((0.0014f + 0.0048f * rand01(fs + 23u)) * hs) : (0.00038f * hs);
      const hair_detail::V3 p_safe = collider.push_outside(
          p_raw + n_raw * root_lift, (shaft_clung ? 0.0012f : 0.00045f) * hs);
      const V3 sn = norm3({n_raw.x, n_raw.y, n_raw.z});
      V3 tu{}, tv{}, tw{};
      build_basis(sn, tu, tv, tw);
      fl.state = shaft_clung ? FlakeAttachmentState::HairShaftClung : FlakeAttachmentState::ScalpAdhered;
      fl.position = {p_safe.x, p_safe.y, p_safe.z};
      fl.normal = to_arr3(sn);
      fl.tangent = to_arr3(tu);
    }
    append_curled_keratin_flake(ch, fl);
  }
  merge_chunks({ch}, out, false);
  return out;
}

/// Optional macro/histology follicle bulb preview mesh anchored beneath live scalp/forearm ostia.
[[nodiscard]] inline ProceduralBoneMesh build_macro_follicle_bulbs_preview_mesh(
    const std::vector<hair_detail::V3>& f_pos,
    const std::vector<hair_detail::V3>& f_nrm,
    const FaceAtlas& atlas,
    const hair_detail::V3& head_c,
    float h_scale,
    float age_years,
    float piloerection_01,
    float hours_since_wash) {
  ProceduralBoneMesh out{};
  out.fma_id = "FMA:70752";
  out.name = "Skin_FollicleBulbsMacro";
  out.material = BoneMaterialKind::JointCapsule;
  out.hounsfield_units = 44.0f;

  std::vector<uint32_t> scalp_ids;
  scalp_ids.reserve(256u);
  const float hs = std::max(0.55f, h_scale);
  for (size_t i = 0u; i < f_pos.size(); ++i) {
    if (atlas.follicles[i * 4u] >= 165u && f_pos[i].y > head_c.y + 0.035f * hs) {
      scalp_ids.push_back(static_cast<uint32_t>(i));
    }
  }
  if (scalp_ids.empty()) return out;

  const float age_gray = (age_years >= 65.0f) ? smoothstep01(65.0f, 88.0f, age_years) : 0.0f;
  const float local_seb = 175.0f * clamp01(hours_since_wash / 36.0f) * eval_age_sebum_factor(age_years);
  const size_t n_bulbs = std::min<size_t>(48u, scalp_ids.size());
  MacroMeshChunk ch{};
  for (size_t k = 0u; k < n_bulbs; ++k) {
    const uint32_t vi = scalp_ids[(k * scalp_ids.size()) / n_bulbs];
    const uint32_t fs = 0xFB01u + static_cast<uint32_t>(k) * 2246822519u;
    const V3 p0{f_pos[vi].x, f_pos[vi].y, f_pos[vi].z};
    const V3 rn = norm3({f_nrm[vi].x, f_nrm[vi].y, f_nrm[vi].z});
    V3 tu{}, tv{}, tw{};
    build_basis(rn, tu, tv, tw);
    const V3 tf = norm3(sub3({(p0.x >= 0.0f ? 0.22f : -0.22f), -0.78f, -0.45f},
                             mul3(rn, dot3({(p0.x >= 0.0f ? 0.22f : -0.22f), -0.78f, -0.45f}, rn))), tu);

    HairFollicleUnit f{};
    f.follicle_id = static_cast<uint32_t>(k + 1u);
    f.region = SkinAnatomyRegion::Scalp;
    f.kind = HairFollicleKind::Terminal;
    f.joint_a = static_cast<uint8_t>(RigJointId::Cranium);
    f.joint_b = f.joint_a;
    f.joint_wa = 1.0f;
    f.ostium_pos = to_arr3(p0);
    f.active_ostium_pos = to_arr3(add3(p0, mul3(rn, 0.00042f * clamp01(piloerection_01))));
    f.surface_normal = to_arr3(rn);
    f.rest_flow_tangent = to_arr3(tf);
    f.bulb_depth_mm = lerpf(3.2f, 4.1f, rand01(fs + 1u));
    f.bulb_radius_mm = lerpf(0.18f, 0.25f, rand01(fs + 2u)) * (1.0f - 0.16f * age_gray);
    f.dermal_papilla_radius_mm = f.bulb_radius_mm * 0.36f;
    f.root_sheath_thickness_mm = 0.055f;
    f.ostium_diameter_mm = lerpf(0.14f, 0.22f, rand01(fs + 3u));
    f.ostium_depth_mm = 0.09f;
    f.shaft_diameter_um = lerpf(64.0f, 88.0f, rand01(fs + 4u)) * (1.0f - 0.24f * age_gray);
    f.sebaceous_gland_radius_mm = lerpf(0.22f, 0.32f, rand01(fs + 5u));
    f.sebaceous_lobule_count = 3u;
    f.has_arrector_pili = true;
    f.hair_material_id = static_cast<uint8_t>(
        (rand01(fs + 6u) < age_gray) ? BoneMaterialKind::HairStrandGray : BoneMaterialKind::HairStrand);

    const float dm = f.bulb_depth_mm * 0.001f;
    const V3 bc = sub3(sub3(p0, mul3(rn, dm)), mul3(tf, dm * 0.34f));
    const V3 cup = norm3(sub3(p0, bc));
    f.bulb_center = to_arr3(bc);
    f.dermal_papilla_pos = to_arr3(sub3(bc, mul3(cup, f.bulb_radius_mm * 0.001f * 0.72f)));
    const V3 inf = add3(bc, mul3(sub3(p0, bc), 0.66f));
    f.sebaceous_gland_pos = to_arr3(add3(inf, mul3(tf, (f.bulb_radius_mm + f.sebaceous_gland_radius_mm * 0.90f) * 0.001f)));
    f.arrector_pili_insertion = to_arr3(add3(bc, mul3(sub3(p0, bc), 0.36f)));
    f.arrector_pili_origin = to_arr3(sub3(add3(p0, mul3(tf, std::max(0.0007f, dm * 0.62f))), mul3(rn, 0.00024f)));

    append_pilosebaceous_histology_unit(ch, f, piloerection_01, local_seb);
  }
  merge_chunks({ch}, out, false);
  return out;
}

}  // namespace follicle_macro

/// RAII thread-local override for scalp hygiene, dryness, sebum wash state, and piloerection.
class ScopedScalpMacroHygieneOverride {
 public:
  explicit ScopedScalpMacroHygieneOverride(const ScalpMacroHygieneParams* params) noexcept
      : prev_(follicle_macro::g_active_scalp_hygiene_override) {
    follicle_macro::g_active_scalp_hygiene_override = params;
  }
  ~ScopedScalpMacroHygieneOverride() noexcept {
    follicle_macro::g_active_scalp_hygiene_override = prev_;
  }
  ScopedScalpMacroHygieneOverride(const ScopedScalpMacroHygieneOverride&) = delete;
  ScopedScalpMacroHygieneOverride& operator=(const ScopedScalpMacroHygieneOverride&) = delete;

 private:
  const ScalpMacroHygieneParams* prev_ = nullptr;
};

/// Resolves active scalp hygiene & micro-desquamation parameters (default freshly washed clean
/// on young adult Hannah; gentle physiological xerosis rise at 65-95y; overrideable in tools/tests).
[[nodiscard]] inline ScalpMacroHygieneParams resolve_scalp_hygiene_params(
    const BodyGenome& genome,
    const HumanGenotype& gt,
    const GenotypePhenotype& gp) noexcept {
  (void)gt;
  (void)gp;
  if (follicle_macro::g_active_scalp_hygiene_override != nullptr) {
    ScalpMacroHygieneParams p = *follicle_macro::g_active_scalp_hygiene_override;
    p.scalp_dryness_01 = follicle_macro::clamp01(p.scalp_dryness_01);
    p.hours_since_wash = std::max(0.0f, p.hours_since_wash);
    p.dandruff_flake_max_mm = follicle_macro::clampf(p.dandruff_flake_max_mm, 0.12f, 0.40f);
    p.shoulder_shed_fraction_01 = follicle_macro::clamp01(p.shoulder_shed_fraction_01);
    p.piloerection_01 = follicle_macro::clamp01(p.piloerection_01);
    return p;
  }
  ScalpMacroHygieneParams out{};
  const float age_f = follicle_macro::clamp_adult_age(static_cast<float>(genome.age_years));
  const float xerosis = follicle_macro::smoothstep01(62.0f, 90.0f, age_f);
  // Freshly washed clean default on 22y Hannah (0.055 dryness, 0h wash, 0 shoulder shed);
  // gently drier senescent scalp on 90y Hannah (0.16 dryness, still dignified and subtle).
  out.scalp_dryness_01 = follicle_macro::lerpf(0.055f, 0.160f, xerosis);
  out.hours_since_wash = 0.0f;
  out.dandruff_flake_max_mm = 0.40f;
  out.shoulder_shed_fraction_01 = 0.0f;
  out.piloerection_01 = 0.0f;
  out.emit_micro_flakes_layer = true;
  out.emit_follicle_bulb_preview = false;
  return out;
}

}  // namespace bs::anatomy
