// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Bidirectional Volumetric Cavity Warp & Skeletal Cage Adaptation Implementation (`bs_core`, C++26).
 */
#include "anatomy/volumetric_cavity_warp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr size_t kSectors = 16u;
constexpr size_t kTorsoSlices = 48u;
constexpr size_t kCranialSlices = 20u;

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
using Ring16 = std::array<float, kSectors>;

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept { const float l = len3(a); return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f}; }
inline bool is_finite3(const V3& v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a + (b - a) * t; }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline V3 clamp_mag3(const V3& v, float max_m) noexcept {
  if (max_m <= 0.0f) return {};
  const float l = len3(v);
  return (l > max_m && l > 1e-8f) ? (v * (max_m / l)) : v;
}
inline float sector_angle(size_t s) noexcept { return kTwoPi * (static_cast<float>(s) + 0.5f) / static_cast<float>(kSectors); }
inline size_t sector_of(float rx, float rz) noexcept {
  float a = std::atan2(rz, rx);
  if (a < 0.0f) a += kTwoPi;
  return static_cast<size_t>(std::floor((a / kTwoPi) * static_cast<float>(kSectors))) % kSectors;
}
inline bool starts_with(std::string_view s, std::string_view p) noexcept { return s.size() >= p.size() && s.substr(0u, p.size()) == p; }
inline bool ends_with(std::string_view s, std::string_view q) noexcept { return s.size() >= q.size() && s.substr(s.size() - q.size()) == q; }
inline bool any_prefix(std::string_view s, std::initializer_list<std::string_view> ls) noexcept {
  for (std::string_view p : ls) { if (starts_with(s, p)) return true; }
  return false;
}
inline bool any_eq(std::string_view s, std::initializer_list<std::string_view> ls) noexcept {
  for (std::string_view q : ls) { if (s == q) return true; }
  return false;
}
inline int detect_side(std::string_view n) noexcept { return ends_with(n, "_L") ? 0 : (ends_with(n, "_R") ? 1 : -1); }

enum class WarpRole : uint8_t {
  ReadOnlyExternal = 0u, ThoracicCage, PectoralScapula, PectoralClavicle,
  PelvicSacrum, PelvicWing, CranialVault, SpineVertebra,
  UpperLimbBone, LowerLimbBone, SoftOrgan, SoftAdipose, SoftDeep, Ignore,
};

inline V3 v3_at(const ProceduralBoneMesh& m, size_t i) noexcept {
  return {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
}
inline bool is_external_readonly(std::string_view n, BoneMaterialKind mat) noexcept {
  if (any_prefix(n, {"Skin_", "Hair_", "Clothing_", "Cloth_", "Gear_", "Prop_", "Props_",
                     "Eyes_", "Modesty_", "Tears_", "Lacrimal_Tear", "Nail", "DriveSim_"})) return true;
  const uint32_t m = static_cast<uint32_t>(mat);
  return (m >= static_cast<uint32_t>(BoneMaterialKind::HumanSkin) && m <= static_cast<uint32_t>(BoneMaterialKind::IrisBlue)) ||
         m == static_cast<uint32_t>(BoneMaterialKind::KeratinNail) ||
         m == static_cast<uint32_t>(BoneMaterialKind::ModestyGarment) ||
         m == static_cast<uint32_t>(BoneMaterialKind::TearDropletRefractive) ||
         m == static_cast<uint32_t>(BoneMaterialKind::HairVellusPeachFuzz) ||
         (m >= static_cast<uint32_t>(BoneMaterialKind::HairStrand) && m <= static_cast<uint32_t>(BoneMaterialKind::CorneaRefractiveDome));
}

WarpRole classify_warp_role(const ProceduralBoneMesh& pt) noexcept {
  const std::string_view n = pt.name;
  if (is_external_readonly(n, pt.material)) return WarpRole::ReadOnlyExternal;
  if (starts_with(n, "Organ_")) return WarpRole::SoftOrgan;
  if (starts_with(n, "Adipose_")) {
    return (n == "Adipose_StructuralVisceralPads" || pt.material == BoneMaterialKind::VisceralAdipose)
               ? WarpRole::SoftDeep : WarpRole::SoftAdipose;
  }
  if (any_prefix(n, {"Muscles_", "Fascia_", "Ligaments_", "Vascular_", "Nerves_", "Lymph_",
                     "Oral_", "Pharynx_", "Larynx_", "Lacrimal_Gland", "Auricle_", "Body_"})) return WarpRole::SoftDeep;
  if (any_prefix(n, {"Rib", "CostalCartilage", "CervicalRib"}) ||
      any_eq(n, {"Sternum", "XiphoidProcess", "HyalineCostalCartilages20",
                 "thoracic_ribcage_sternum", "costal_cartilages"}) ||
      pt.material == BoneMaterialKind::CostalCartilage) return WarpRole::ThoracicCage;
  if (any_prefix(n, {"Scapula", "LabrumGlenoidale"}) || n == "scapulae") return WarpRole::PectoralScapula;
  if (any_prefix(n, {"Clavicula", "Clavicle"}) || n == "clavicles") return WarpRole::PectoralClavicle;
  if (n == "Sacrum" || starts_with(n, "Coccyx")) return WarpRole::PelvicSacrum;
  if (any_prefix(n, {"Pelvis", "Ilium", "Ischium", "Pubis", "PubicSymphysis", "LabrumAcetabulare",
                     "OsteolyticPelvis", "ChondrosarcomaPelvis", "OsteophyteAcetabulum"}) ||
      any_eq(n, {"pelvis_sacrum", "pubic_symphysis_fibrocartilage"})) return WarpRole::PelvicWing;
  const bool is_vert = (n.size() >= 2u && n.size() <= 3u && (n[0] == 'C' || n[0] == 'T' || n[0] == 'L') &&
                        n[1] >= '0' && n[1] <= '9' && (n.size() == 2u || (n[2] >= '0' && n[2] <= '9'))) ||
                       any_prefix(n, {"IntervertebralDisc", "Syndesmophyte", "L5Sacralization"}) ||
                       any_eq(n, {"vertebral_column_c1_l5", "intervertebral_discs"});
  if (is_vert || pt.material == BoneMaterialKind::IntervertebralDisc) return WarpRole::SpineVertebra;
  if (any_eq(n, {"Head", "Cranium", "cranium_mandible", "Jaw", "Mandible", "Hyoid", "HyoidBone",
                 "hyoid_bone", "permanent_teeth_32"}) ||
      any_prefix(n, {"Frontal", "Parietal", "Temporal", "Occipital", "Sphenoid", "Ethmoid", "Maxilla",
                     "Zygomatic", "Nasal", "Lacrimal", "Palatine", "Vomer", "InferiorNasalConcha",
                     "StyloidProcess", "Malleus_", "Incus_", "Stapes_", "UpperDentition", "LowerDentition",
                     "UpperTooth", "LowerTooth", "UpperAlveolar", "LowerAlveolar", "PermanentDentition",
                     "Dental", "Tooth", "Teeth", "OsteolyticCranium", "CranialOsteoma"}) ||
      pt.material == BoneMaterialKind::DentalEnamel || pt.material == BoneMaterialKind::DentalDentin) {
    return WarpRole::CranialVault;
  }
  if (any_prefix(n, {"Humerus", "Radius", "Ulna", "Hand", "PolydactylyHand"}) ||
      any_eq(n, {"humeri", "forearms_radius_ulna", "hands_27x2"})) return WarpRole::UpperLimbBone;
  if (any_prefix(n, {"Femur", "Patella", "Tibia", "Fibula", "KneeMenisci", "Foot", "Cal_", "Tal_", "Nav_",
                     "Cub_", "Osteosarcoma", "OsteolyticFemur", "OsteolyticTibia", "OsteophyteFemur",
                     "OsteophyteTibia", "EwingSarcoma", "Osteochondroma", "Hallux"}) ||
      any_eq(n, {"femora", "patellae", "tibiae_fibulae", "feet_26x2"}) ||
      n.find("Cun_") != std::string_view::npos) return WarpRole::LowerLimbBone;
  return WarpRole::Ignore;
}

bool is_cranial_soft_part(std::string_view n) noexcept {
  return any_eq(n, {"Adipose_FacialPads", "Nerves_CranialCN1To12"}) ||
         any_prefix(n, {"Oral_", "Auricle_", "Lacrimal_", "Pharynx_", "Larynx_",
                        "Organ_Cerebr", "Organ_DeepBrain", "Organ_Meninges"});
}

struct PartBox { bool valid = false; V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f}, centroid{}; };

struct PartYBounds { bool valid = false; float y0 = 1e9f, y1 = -1e9f; };

PartYBounds compute_part_y_bounds(const ProceduralBoneMesh& pt) noexcept {
  PartYBounds out{};
  const size_t nv = pt.positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = v3_at(pt, i);
    if (!is_finite3(p)) continue;
    out.y0 = std::min(out.y0, p.y);
    out.y1 = std::max(out.y1, p.y);
    out.valid = true;
  }
  return out;
}

PartBox compute_part_box(const ProceduralBoneMesh& pt, bool allow_parallel = false) {
  PartBox b{};
  const size_t nv = pt.positions.size() / 3u;
  constexpr size_t kBoxBlock = 4096u;
  if (!allow_parallel || nv <= kBoxBlock * 2u) {
    double sx = 0.0, sy = 0.0, sz = 0.0; size_t cnt = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p = v3_at(pt, i);
      if (!is_finite3(p)) continue;
      b.bmin = {std::min(b.bmin.x, p.x), std::min(b.bmin.y, p.y), std::min(b.bmin.z, p.z)};
      b.bmax = {std::max(b.bmax.x, p.x), std::max(b.bmax.y, p.y), std::max(b.bmax.z, p.z)};
      sx += static_cast<double>(p.x); sy += static_cast<double>(p.y); sz += static_cast<double>(p.z); ++cnt;
    }
    if (cnt > 0u) {
      const double inv = 1.0 / static_cast<double>(cnt);
      b.centroid = {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
      b.valid = true;
    }
    return b;
  }
  struct BlockAcc {
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
    double sx = 0.0, sy = 0.0, sz = 0.0;
    size_t cnt = 0u;
  };
  const size_t nb = (nv + kBoxBlock - 1u) / kBoxBlock;
  std::vector<BlockAcc> acc(nb);
  bs::parallel_for(
      0u, nb,
      [&](size_t bi) {
        const size_t i0 = bi * kBoxBlock;
        const size_t i1 = std::min(nv, i0 + kBoxBlock);
        BlockAcc a{};
        for (size_t i = i0; i < i1; ++i) {
          const V3 p = v3_at(pt, i);
          if (!is_finite3(p)) continue;
          a.bmin = {std::min(a.bmin.x, p.x), std::min(a.bmin.y, p.y), std::min(a.bmin.z, p.z)};
          a.bmax = {std::max(a.bmax.x, p.x), std::max(a.bmax.y, p.y), std::max(a.bmax.z, p.z)};
          a.sx += static_cast<double>(p.x);
          a.sy += static_cast<double>(p.y);
          a.sz += static_cast<double>(p.z);
          ++a.cnt;
        }
        acc[bi] = a;
      },
      1u);
  double sx = 0.0, sy = 0.0, sz = 0.0; size_t cnt = 0u;
  for (const auto& a : acc) {
    if (a.cnt == 0u) continue;
    b.bmin = {std::min(b.bmin.x, a.bmin.x), std::min(b.bmin.y, a.bmin.y), std::min(b.bmin.z, a.bmin.z)};
    b.bmax = {std::max(b.bmax.x, a.bmax.x), std::max(b.bmax.y, a.bmax.y), std::max(b.bmax.z, a.bmax.z)};
    sx += a.sx; sy += a.sy; sz += a.sz; cnt += a.cnt;
  }
  if (cnt > 0u) {
    const double inv = 1.0 / static_cast<double>(cnt);
    b.centroid = {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
    b.valid = true;
  }
  return b;
}

V3 compute_proximal_head(const ProceduralBoneMesh& pt, float medial_bias, int side_filter) {
  const size_t nv = pt.positions.size() / 3u;
  float y0 = 1e9f, y1 = -1e9f, x0 = 1e9f, x1 = -1e9f;
  auto side_ok = [&](const V3& p) noexcept { return is_finite3(p) && !(side_filter == 0 && p.x < 0.0f) && !(side_filter == 1 && p.x > 0.0f); };
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = v3_at(pt, i);
    if (side_ok(p)) { y0 = std::min(y0, p.y); y1 = std::max(y1, p.y); }
  }
  if (y1 < y0) return {};
  const float y_cut = y1 - 0.14f * std::max(y1 - y0, 1e-4f);
  std::vector<V3> cap;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = v3_at(pt, i);
    if (side_ok(p) && p.y >= y_cut) { x0 = std::min(x0, p.x); x1 = std::max(x1, p.x); cap.push_back(p); }
  }
  const float x_cut = (medial_bias > 0.0f) ? (x0 + 0.42f * std::max(x1 - x0, 1e-4f)) : (x1 - 0.42f * std::max(x1 - x0, 1e-4f));
  double sx = 0.0, sy = 0.0, sz = 0.0; size_t cnt = 0u;
  for (const auto& p : cap) {
    if ((medial_bias > 0.5f && p.x > x_cut) || (medial_bias < -0.5f && p.x < x_cut)) continue;
    sx += static_cast<double>(p.x); sy += static_cast<double>(p.y); sz += static_cast<double>(p.z); ++cnt;
  }
  if (cnt == 0u) return {0.5f * (x0 + x1), y1, 0.0f};
  const double inv = 1.0 / static_cast<double>(cnt);
  return {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
}

void recompute_smooth_normals(ProceduralBoneMesh& part, bool allow_parallel = true) {
  const size_t nv = part.positions.size() / 3u;
  const size_t nt = part.indices.size() / 3u;
  if (nv < 3u || nt == 0u) return;

  constexpr size_t kParallelTriThreshold = 8192u;
  if (!allow_parallel || nt < kParallelTriThreshold || bs::default_num_threads() <= 1u) {
    part.normals.assign(nv * 3u, 0.0f);
    for (size_t t = 0u; t < nt; ++t) {
      const size_t ti = t * 3u;
      const uint32_t ia = part.indices[ti], ib = part.indices[ti + 1u], ic = part.indices[ti + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const V3 a = v3_at(part, ia), b = v3_at(part, ib), c = v3_at(part, ic);
      if (!is_finite3(a) || !is_finite3(b) || !is_finite3(c)) continue;
      const V3 fn = cross3(b - a, c - a);
      for (uint32_t vi : {ia, ib, ic}) {
        part.normals[vi * 3u] += fn.x;
        part.normals[vi * 3u + 1u] += fn.y;
        part.normals[vi * 3u + 2u] += fn.z;
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      const V3 u = norm3({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
      part.normals[i * 3u] = u.x;
      part.normals[i * 3u + 1u] = u.y;
      part.normals[i * 3u + 2u] = u.z;
    }
    return;
  }

  // Deterministic bit-exact parallel normal rebuild:
  // Every vertex accumulates incident face normals in exact ascending triangle order t = 0..nt-1.
  constexpr size_t kStripes = 16u;
  const size_t tri_chunk = std::max<size_t>(4096u, (nt + 15u) / 16u);
  const size_t stripe_sz = std::max<size_t>(16u, (((nv + kStripes - 1u) / kStripes) + 15u) & ~size_t(15u));
  const size_t n_stripes = (nv + stripe_sz - 1u) / stripe_sz;
  const size_t n_chunks = (nt + tri_chunk - 1u) / tri_chunk;

  std::vector<V3> face_normals(nt);
  std::vector<std::vector<uint32_t>> chunk_stripe_tris(n_chunks * n_stripes);

  bs::parallel_for(
      0u, n_chunks,
      [&](size_t c) {
        const size_t t0 = c * tri_chunk;
        const size_t t1 = std::min(nt, t0 + tri_chunk);
        const size_t base = c * n_stripes;
        for (size_t t = t0; t < t1; ++t) {
          const size_t ti = t * 3u;
          const uint32_t ia = part.indices[ti], ib = part.indices[ti + 1u], ic = part.indices[ti + 2u];
          if (ia >= nv || ib >= nv || ic >= nv) continue;
          const V3 a = v3_at(part, ia), b = v3_at(part, ib), cv = v3_at(part, ic);
          if (!is_finite3(a) || !is_finite3(b) || !is_finite3(cv)) continue;
          face_normals[t] = cross3(b - a, cv - a);
          const size_t sa = static_cast<size_t>(ia) / stripe_sz;
          const size_t sb = static_cast<size_t>(ib) / stripe_sz;
          const size_t sc = static_cast<size_t>(ic) / stripe_sz;
          const uint32_t tu = static_cast<uint32_t>(t);
          chunk_stripe_tris[base + sa].push_back(tu);
          if (sb != sa) chunk_stripe_tris[base + sb].push_back(tu);
          if (sc != sa && sc != sb) chunk_stripe_tris[base + sc].push_back(tu);
        }
      },
      1u);

  part.normals.resize(nv * 3u);
  bs::parallel_for(
      0u, n_stripes,
      [&](size_t s) {
        const size_t v0 = s * stripe_sz;
        const size_t v1 = std::min(nv, v0 + stripe_sz);
        if (v0 >= v1) return;
        std::fill(part.normals.begin() + static_cast<std::ptrdiff_t>(v0 * 3u),
                  part.normals.begin() + static_cast<std::ptrdiff_t>(v1 * 3u), 0.0f);
        const uint32_t v0u = static_cast<uint32_t>(v0);
        const uint32_t v1u = static_cast<uint32_t>(v1);
        for (size_t c = 0u; c < n_chunks; ++c) {
          const auto& tris = chunk_stripe_tris[c * n_stripes + s];
          for (uint32_t t : tris) {
            const V3 fn = face_normals[t];
            const size_t ti = static_cast<size_t>(t) * 3u;
            const uint32_t ia = part.indices[ti], ib = part.indices[ti + 1u], ic = part.indices[ti + 2u];
            if (ia >= v0u && ia < v1u) {
              const size_t k = static_cast<size_t>(ia) * 3u;
              part.normals[k] += fn.x; part.normals[k + 1u] += fn.y; part.normals[k + 2u] += fn.z;
            }
            if (ib >= v0u && ib < v1u) {
              const size_t k = static_cast<size_t>(ib) * 3u;
              part.normals[k] += fn.x; part.normals[k + 1u] += fn.y; part.normals[k + 2u] += fn.z;
            }
            if (ic >= v0u && ic < v1u) {
              const size_t k = static_cast<size_t>(ic) * 3u;
              part.normals[k] += fn.x; part.normals[k + 1u] += fn.y; part.normals[k + 2u] += fn.z;
            }
          }
        }
        for (size_t i = v0; i < v1; ++i) {
          const size_t k = i * 3u;
          const V3 u = norm3({part.normals[k], part.normals[k + 1u], part.normals[k + 2u]});
          part.normals[k] = u.x; part.normals[k + 1u] = u.y; part.normals[k + 2u] = u.z;
        }
      },
      1u);
}

float quantile_val(std::vector<float>& vals, float q01) noexcept {
  if (vals.empty()) return 0.0f;
  const int hi = static_cast<int>(vals.size() - 1u);
  const size_t k = static_cast<size_t>(std::clamp(static_cast<int>(std::lround(q01 * static_cast<float>(hi))), 0, hi));
  std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(k), vals.end());
  return vals[k];
}

void fourier_smooth_ring(Ring16& r, int max_harm, float lo_v, float hi_v) noexcept {
  Ring16 out{};
  float a0 = 0.0f;
  for (float v : r) a0 += v;
  out.fill(a0 / static_cast<float>(kSectors));
  const float inv_n2 = 2.0f / static_cast<float>(kSectors);
  for (int k = 1; k <= max_harm; ++k) {
    float ak = 0.0f, bk = 0.0f;
    for (size_t s = 0u; s < kSectors; ++s) {
      const float ka = static_cast<float>(k) * sector_angle(s);
      ak += r[s] * std::cos(ka); bk += r[s] * std::sin(ka);
    }
    ak *= inv_n2; bk *= inv_n2;
    for (size_t s = 0u; s < kSectors; ++s) {
      const float ka = static_cast<float>(k) * sector_angle(s);
      out[s] += ak * std::cos(ka) + bk * std::sin(ka);
    }
  }
  for (size_t s = 0u; s < kSectors; ++s) r[s] = std::clamp(out[s], lo_v, hi_v);
}

void smooth_1d_c2(std::vector<float>& v, int passes) {
  const size_t n = v.size();
  if (n < 3u || passes <= 0) return;
  std::vector<float> tmp(n);
  auto at = [&](int i) -> float { return v[static_cast<size_t>(std::clamp(i, 0, static_cast<int>(n) - 1))]; };
  for (int p = 0; p < passes; ++p) {
    for (size_t i = 0u; i < n; ++i) {
      const int k = static_cast<int>(i);
      tmp[i] = (at(k - 2) + 4.0f * at(k - 1) + 6.0f * at(k) + 4.0f * at(k + 1) + at(k + 2)) * 0.0625f;
    }
    v.swap(tmp);
  }
}

void fill_missing_sectors(Ring16& r, const std::array<uint8_t, kSectors>& ok) noexcept {
  size_t cnt = 0u; float mv = 0.0f;
  for (size_t s = 0u; s < kSectors; ++s) { if (ok[s]) { mv += r[s]; ++cnt; } }
  if (cnt == 0u || cnt == kSectors) return;
  mv /= static_cast<float>(cnt);
  for (size_t s = 0u; s < kSectors; ++s) {
    if (ok[s]) continue;
    int dp = 0, dm = 0; float vp = mv, vm = mv;
    for (int st = 1; st < static_cast<int>(kSectors) && (dp == 0 || dm == 0); ++st) {
      const size_t ip = (s + static_cast<size_t>(st)) % kSectors, im = (s + kSectors - static_cast<size_t>(st)) % kSectors;
      if (dp == 0 && ok[ip]) { dp = st; vp = r[ip]; }
      if (dm == 0 && ok[im]) { dm = st; vm = r[im]; }
    }
    r[s] = (dp > 0 && dm > 0) ? lerpf(vm, vp, static_cast<float>(dm) / static_cast<float>(dp + dm)) : mv;
  }
}

void bin_points_to_ring_span(const V3* pts, size_t n_pts, float cx, float cz, float q, float min_r,
                             Ring16& out_r, std::array<uint8_t, kSectors>& out_ok) {
  std::array<std::vector<float>, kSectors> bins{};
  for (size_t i = 0u; i < n_pts; ++i) {
    const auto& p = pts[i];
    bins[sector_of(p.x - cx, p.z - cz)].push_back(std::hypot(p.x - cx, p.z - cz));
  }
  out_ok.fill(0u);
  for (size_t s = 0u; s < kSectors; ++s) {
    if (!bins[s].empty()) {
      const float rv = quantile_val(bins[s], q);
      if (rv > min_r) { out_r[s] = rv; out_ok[s] = 1u; }
    }
  }
}

void bin_points_to_ring(const std::vector<V3>& pts, float cx, float cz, float q, float min_r,
                        Ring16& out_r, std::array<uint8_t, kSectors>& out_ok) {
  bin_points_to_ring_span(pts.data(), pts.size(), cx, cz, q, min_r, out_r, out_ok);
}

void find_bracket(const std::vector<uint8_t>& has, size_t b, int& lo, int& hi) noexcept {
  lo = -1; hi = -1;
  for (int k = static_cast<int>(b) - 1; k >= 0; --k) { if (has[static_cast<size_t>(k)]) { lo = k; break; } }
  for (int k = static_cast<int>(b) + 1; k < static_cast<int>(has.size()); ++k) { if (has[static_cast<size_t>(k)]) { hi = k; break; } }
}

void interp_1d_gaps(std::vector<float>& vals, const std::vector<uint8_t>& has, const std::vector<float>* fb) {
  const size_t n = vals.size();
  if (std::none_of(has.begin(), has.end(), [](uint8_t h) { return h != 0u; })) {
    if (fb && fb->size() == n) vals = *fb;
    return;
  }
  for (size_t b = 0u; b < n; ++b) {
    if (has[b]) continue;
    int lo = -1, hi = -1;
    find_bracket(has, b, lo, hi);
    vals[b] = (lo >= 0 && hi > lo)
                  ? lerpf(vals[static_cast<size_t>(lo)], vals[static_cast<size_t>(hi)],
                          static_cast<float>(static_cast<int>(b) - lo) / static_cast<float>(hi - lo))
                  : ((fb && fb->size() == n) ? (*fb)[b] : vals[static_cast<size_t>((lo >= 0) ? lo : hi)]);
  }
}

struct WallParams {
  float h_scale = 1.0f, fat_excess = 0.06f, breast_scale = 1.0f, glute_scale = 1.0f;
  float rib_margin_m = 0.0075f, pelvis_margin_m = 0.0100f, skull_margin_m = 0.0045f;
  float y_pel_mid = 0.86f, y_pel_top = 0.99f, y_rib_bot = 1.06f, y_rib_top = 1.38f;
  float y_head_min = 1.48f, y_head_max = 1.74f;
  bool is_male = false;
};

float eval_wall_thickness_m(float y, float theta, bool cranial, const WallParams& wp, float& out_floor_m) noexcept {
  const float hs = wp.h_scale, ct = std::cos(theta), st = std::sin(theta), act = std::fabs(ct);
  const float w_ant = smoothstep01(-0.15f, 0.65f, st), w_post = smoothstep01(0.15f, -0.65f, st);
  const float w_lat = smoothstep01(0.20f, 0.85f, act), w_mid = 1.0f - smoothstep01(0.05f, 0.35f, act);
  if (cranial) {
    out_floor_m = wp.skull_margin_m;
    const float u_h = clamp01((y - wp.y_head_min) / std::max(0.08f * hs, wp.y_head_max - wp.y_head_min));
    const float w_nose = std::exp(-std::pow((u_h - 0.45f) / 0.12f, 2.0f)) * w_ant * w_mid;
    const float t_v = wp.skull_margin_m * 1.22f + 0.012f * wp.fat_excess * hs;
    const float t_f = wp.skull_margin_m * (1.35f + 0.35f * w_ant) + (0.003f + 0.028f * wp.fat_excess) * w_ant * hs;
    return std::max(wp.skull_margin_m, lerpf(t_v, t_f, 1.0f - smoothstep01(0.42f, 0.62f, u_h)) + 0.009f * hs * w_nose);
  }
  const float wsum = std::max(1e-4f, w_lat + w_ant + w_post);
  const float w_gl = 1.0f - smoothstep01(wp.y_pel_mid, wp.y_pel_top + 0.020f * hs, y);
  const float t_pel = std::max(wp.pelvis_margin_m, (
      (wp.pelvis_margin_m + (0.006f + 0.055f * wp.fat_excess) * hs) * w_lat +
      (wp.pelvis_margin_m + (0.010f + 0.075f * wp.fat_excess) * hs) * w_ant +
      (wp.pelvis_margin_m + ((0.026f * wp.glute_scale + 0.070f * wp.fat_excess) *
       (0.55f + 0.45f * (1.0f - w_mid)) * (0.45f + 0.55f * w_gl)) * hs) * w_post) / wsum);
  const float u_r = clamp01((y - wp.y_rib_bot) / std::max(0.08f * hs, wp.y_rib_top - wp.y_rib_bot));
  const float w_bust = std::exp(-std::pow((u_r - 0.52f) / 0.24f, 2.0f)) * smoothstep01(0.15f, 0.78f, st) *
                       smoothstep01(0.08f, 0.42f, act) * (1.0f - smoothstep01(0.72f, 0.94f, act));
  const float bust_add = wp.is_male ? (0.010f * w_bust * hs)
                                    : ((0.024f * wp.breast_scale + 0.045f * wp.fat_excess) * w_bust * hs);
  const float t_rib = std::max(wp.rib_margin_m, (
      (wp.rib_margin_m * 1.25f + (0.004f + 0.045f * wp.fat_excess) * hs) * w_lat +
      (wp.rib_margin_m * (1.10f + 0.30f * (1.0f - w_mid)) + (0.015f + 0.035f * (1.0f - w_mid)) * wp.fat_excess * hs + bust_add) * w_ant +
      (wp.rib_margin_m * (1.20f + 0.65f * (1.0f - w_mid)) + (0.004f * (1.0f - w_mid) + 0.038f * wp.fat_excess) * hs) * w_post) / wsum);
  const float w_thx = smoothstep01(wp.y_pel_top - 0.020f * hs, wp.y_rib_bot + 0.030f * hs, y);
  out_floor_m = lerpf(wp.pelvis_margin_m, wp.rib_margin_m, w_thx);
  return lerpf(t_pel, t_rib, w_thx);
}

struct PolarSlice {
  float y = 0.0f, cx_skin = 0.0f, cz_skin = 0.0f, cx_ref = 0.0f, cz_ref = 0.0f;
  float cx_spine = 0.0f, cz_spine = 0.0f, cx_sat = 0.0f, cz_sat = 0.0f;
  float dx_center = 0.0f, dz_center = 0.0f, dx_sat = 0.0f, dz_sat = 0.0f;
  Ring16 r_skin{}, r_ref{}, s_bone{}, s_deep{}, s_sat{};
};

struct AxialPolarField {
  bool valid = false;
  size_t slices_sampled = 0u;
  float y_min = 0.0f, y_max = 1.0f, dy = 0.01f;
  std::vector<PolarSlice> slices;

  void build(const ProceduralSkeleton& skel, const std::vector<WarpRole>& roles,
             bool cranial_mode, const WallParams& wp, const VolumetricCavityWarpOptions& opt) {
    const size_t n_sl = cranial_mode ? kCranialSlices : kTorsoSlices;
    slices.assign(n_sl, PolarSlice{});
    valid = false; slices_sampled = 0u;

    // 1. Collect read-only outer skin shell (+ upper pelvic Skin_IntegumentLimbs excluding arms).
    std::vector<V3> skin_pts;
    float py0 = 1e9f, py1 = -1e9f, cx_sum = 0.0f; size_t cx_cnt = 0u;
    for (const auto& pt : skel.parts) {
      if (!(cranial_mode ? (pt.name == "Skin_HeadFace") : any_eq(pt.name, {"Skin_IntegumentTorso", "Skin_Torso"})) || pt.positions.empty()) continue;
      const size_t nv = pt.positions.size() / 3u;
      skin_pts.reserve(skin_pts.size() + nv);
      for (size_t i = 0u; i < nv; ++i) {
        const V3 p = v3_at(pt, i);
        if (is_finite3(p)) { skin_pts.push_back(p); py0 = std::min(py0, p.y); py1 = std::max(py1, p.y); cx_sum += p.x; ++cx_cnt; }
      }
    }
    if (skin_pts.size() < 16u || py1 <= py0 + 0.02f) return;
    if (!cranial_mode) {
      const float cx_est = cx_sum / static_cast<float>(std::max<size_t>(1u, cx_cnt)), pel_hi = py0 + 0.34f * (py1 - py0);
      float tor_ax = 0.0f;
      for (const auto& p : skin_pts) { if (p.y <= pel_hi) tor_ax = std::max(tor_ax, std::fabs(p.x - cx_est)); }
      const float x_gate = std::max(tor_ax + 0.032f * wp.h_scale, 0.19f * wp.h_scale);
      for (const auto& pt : skel.parts) {
        if (!any_eq(pt.name, {"Skin_IntegumentLimbs", "Skin_Limbs"})) continue;
        const size_t nv = pt.positions.size() / 3u; const bool has_jid = (pt.vertex_joint_id.size() == nv);
        for (size_t i = 0u; i < nv; ++i) {
          if (has_jid && ((pt.vertex_joint_id[i] >= 6u && pt.vertex_joint_id[i] <= 13u) ||
                          (pt.vertex_joint_id[i] >= 16u && pt.vertex_joint_id[i] <= 19u))) continue;
          const V3 p = v3_at(pt, i);
          if (is_finite3(p) && p.y >= py0 && p.y <= pel_hi && std::fabs(p.x - cx_est) <= x_gate) skin_pts.push_back(p);
        }
      }
    }

    y_min = py0; y_max = py1; dy = (y_max - y_min) / static_cast<float>(n_sl);
    const float q_skin = cranial_mode ? 0.82f : 0.88f; const int max_harm = cranial_mode ? 3 : 4;
    for (size_t b = 0u; b < n_sl; ++b) slices[b].y = y_min + (static_cast<float>(b) + 0.5f) * dy;
    auto push_band = [&](std::vector<std::vector<V3>>& bkts, const V3& p, float band, bool gate_skin) {
      const float fy = (p.y - y_min) / dy;
      const int b0 = std::clamp(static_cast<int>(std::floor(fy - band / dy)), 0, static_cast<int>(n_sl) - 1);
      const int b1 = std::clamp(static_cast<int>(std::floor(fy + band / dy)), 0, static_cast<int>(n_sl) - 1);
      for (int b = b0; b <= b1; ++b) {
        const auto& sl = slices[static_cast<size_t>(b)];
        if (std::fabs(p.y - sl.y) > band) continue;
        if (gate_skin && std::hypot(p.x - sl.cx_skin, p.z - sl.cz_skin) >
            sl.r_skin[sector_of(p.x - sl.cx_skin, p.z - sl.cz_skin)] * 1.32f + 0.025f * wp.h_scale) continue;
        bkts[static_cast<size_t>(b)].push_back(p);
      }
    };

    // 2. Smooth C2 16-sector Fourier outer-skin cross-sections with density-invariant centers.
    std::vector<std::vector<V3>> skin_bkts(n_sl);
    for (const auto& p : skin_pts) push_band(skin_bkts, p, 0.78f * dy, false);
    std::vector<uint8_t> has_skin(n_sl, 0u);
    std::vector<float> sx_v(n_sl, 0.0f), sz_v(n_sl, 0.0f), col(n_sl, 0.0f);
    bs::parallel_for(
        0u, n_sl,
        [&](size_t b) {
          const auto& pts = skin_bkts[b];
          if (pts.size() < 4u) return;
          has_skin[b] = 1u;
          float x0 = 1e9f, x1 = -1e9f, z0 = 1e9f, z1 = -1e9f;
          for (const auto& p : pts) { x0 = std::min(x0, p.x); x1 = std::max(x1, p.x); z0 = std::min(z0, p.z); z1 = std::max(z1, p.z); }
          float cx = 0.5f * (x0 + x1), cz = 0.5f * (z0 + z1);
          for (int pass = 0; pass < 2; ++pass) {
            std::array<uint8_t, kSectors> ok{};
            bin_points_to_ring(pts, cx, cz, q_skin, 0.005f, slices[b].r_skin, ok);
            fill_missing_sectors(slices[b].r_skin, ok);
            if (pass == 0) {
              float mx = 0.0f, mz = 0.0f;
              for (size_t s = 0u; s < kSectors; ++s) { mx += slices[b].r_skin[s] * std::cos(sector_angle(s)); mz += slices[b].r_skin[s] * std::sin(sector_angle(s)); }
              cx += (mx / static_cast<float>(kSectors)) * 0.85f; cz += (mz / static_cast<float>(kSectors)) * 0.85f;
            }
          }
          sx_v[b] = cx; sz_v[b] = cz;
        },
        1u);
    for (uint8_t h : has_skin) { if (h) ++slices_sampled; }
    if (slices_sampled == 0u) return;

    auto finalize_ring = [&](Ring16 PolarSlice::* mem, const std::vector<uint8_t>& has_f, int harm, int ax_p, float lo_v, float hi_v) {
      if (std::any_of(has_f.begin(), has_f.end(), [](uint8_t h) { return h != 0u; })) {
        for (size_t b = 0u; b < n_sl; ++b) {
          if (has_f[b]) continue;
          int lo = -1, hi = -1; find_bracket(has_f, b, lo, hi);
          const size_t a = static_cast<size_t>((lo >= 0) ? lo : hi), c = static_cast<size_t>((hi >= 0) ? hi : lo);
          const float t = (lo >= 0 && hi > lo) ? (static_cast<float>(static_cast<int>(b) - lo) / static_cast<float>(hi - lo)) : 0.0f;
          for (size_t s = 0u; s < kSectors; ++s) (slices[b].*mem)[s] = lerpf((slices[a].*mem)[s], (slices[c].*mem)[s], t);
        }
      }
      for (size_t b = 0u; b < n_sl; ++b) fourier_smooth_ring(slices[b].*mem, harm, lo_v, hi_v);
      for (size_t s = 0u; s < kSectors; ++s) {
        for (size_t b = 0u; b < n_sl; ++b) col[b] = (slices[b].*mem)[s];
        smooth_1d_c2(col, ax_p);
        for (size_t b = 0u; b < n_sl; ++b) (slices[b].*mem)[s] = std::clamp(col[b], lo_v, hi_v);
      }
    };
    interp_1d_gaps(sx_v, has_skin, nullptr); interp_1d_gaps(sz_v, has_skin, nullptr);
    smooth_1d_c2(sx_v, 3); smooth_1d_c2(sz_v, 3);
    for (size_t b = 0u; b < n_sl; ++b) { slices[b].cx_skin = sx_v[b]; slices[b].cz_skin = sz_v[b]; }
    finalize_ring(&PolarSlice::r_skin, has_skin, max_harm, 2, 0.015f, 2.0f);

    // 3. Sample skeletal cage, vertebral spine, deep soft tissue, and SAT envelopes across all 4 modes in parallel.
    struct LayerEnv { std::vector<uint8_t> has; std::vector<float> cx, cz; std::vector<Ring16> r; std::vector<std::array<uint8_t, kSectors>> ok; };
    std::array<LayerEnv, 4> layer_envs;
    for (size_t m = 0u; m < 4u; ++m) {
      layer_envs[m] = {std::vector<uint8_t>(n_sl, 0u), std::vector<float>(n_sl, 0.0f), std::vector<float>(n_sl, 0.0f),
                       std::vector<Ring16>(n_sl), std::vector<std::array<uint8_t, kSectors>>(n_sl)};
    }
    struct SampleChunk { int mode = 0; size_t pi = 0u, v0 = 0u, v1 = 0u, st = 1u; };
    struct TaggedPt { uint8_t b = 0u; V3 p{}; };
    struct ChunkBuf { std::array<uint32_t, kTorsoSlices> cnt{}; std::vector<TaggedPt> pts; };
    std::vector<SampleChunk> sample_chunks;
    std::array<size_t, 5> mode_chunk_off{};
    for (int mode = 0; mode < 4; ++mode) {
      mode_chunk_off[static_cast<size_t>(mode)] = sample_chunks.size();
      for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
        const auto& pt = skel.parts[pi]; const WarpRole rl = roles[pi];
        const bool ok_r =
            (mode == 0 && (cranial_mode ? (rl == WarpRole::CranialVault) : (rl == WarpRole::ThoracicCage || rl == WarpRole::PelvicWing || rl == WarpRole::PelvicSacrum))) ||
            (mode == 1 && !cranial_mode && (rl == WarpRole::SpineVertebra || rl == WarpRole::PelvicSacrum)) ||
            (mode == 2 && (rl == WarpRole::SoftDeep || rl == WarpRole::SoftOrgan)) || (mode == 3 && rl == WarpRole::SoftAdipose);
        if (!ok_r || pt.positions.empty()) continue;
        const size_t nv = pt.positions.size() / 3u, st = (nv > 4000u) ? 2u : 1u;
        const size_t step_chunk = 4096u * st;
        for (size_t v0 = 0u; v0 < nv; v0 += step_chunk) {
          sample_chunks.push_back({mode, pi, v0, std::min(nv, v0 + step_chunk), st});
        }
      }
    }
    mode_chunk_off[4] = sample_chunks.size();

    if (bs::default_num_threads() <= 1u) {
      // Single-thread zero-copy fast path (exact same per-slice point sequence as parallel path).
      for (int mode = 0; mode < 4; ++mode) {
        const float band = (mode == 0) ? (1.30f * dy) : (0.90f * dy);
        std::vector<std::vector<V3>> bkts(n_sl);
        for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
          const auto& pt = skel.parts[pi]; const WarpRole rl = roles[pi];
          const bool ok_r =
              (mode == 0 && (cranial_mode ? (rl == WarpRole::CranialVault) : (rl == WarpRole::ThoracicCage || rl == WarpRole::PelvicWing || rl == WarpRole::PelvicSacrum))) ||
              (mode == 1 && !cranial_mode && (rl == WarpRole::SpineVertebra || rl == WarpRole::PelvicSacrum)) ||
              (mode == 2 && (rl == WarpRole::SoftDeep || rl == WarpRole::SoftOrgan)) || (mode == 3 && rl == WarpRole::SoftAdipose);
          if (!ok_r || pt.positions.empty()) continue;
          const size_t nv = pt.positions.size() / 3u, st = (nv > 4000u) ? 2u : 1u;
          const bool has_jid = (pt.vertex_joint_id.size() == nv);
          for (size_t i = 0u; i < nv; i += st) {
            if (!cranial_mode && mode >= 2 && has_jid &&
                ((pt.vertex_joint_id[i] >= 8u && pt.vertex_joint_id[i] <= 13u) ||
                 (pt.vertex_joint_id[i] >= 16u && pt.vertex_joint_id[i] <= 19u))) continue;
            const V3 p = v3_at(pt, i);
            if (is_finite3(p) && p.y >= y_min - band && p.y <= y_max + band) push_band(bkts, p, band, mode >= 2);
          }
        }
        auto& out = layer_envs[static_cast<size_t>(mode)];
        for (size_t b = 0u; b < n_sl; ++b) {
          const auto& pts = bkts[b];
          if (pts.size() < 4u) continue;
          float x0 = 1e9f, x1 = -1e9f, z0 = 1e9f, z1 = -1e9f; double sx = 0.0, sz = 0.0;
          for (const auto& p : pts) {
            x0 = std::min(x0, p.x); x1 = std::max(x1, p.x); z0 = std::min(z0, p.z); z1 = std::max(z1, p.z);
            if (mode == 1) { sx += static_cast<double>(p.x); sz += static_cast<double>(p.z); }
          }
          if (mode == 0 && (x1 - x0) < 0.055f * wp.h_scale) continue;
          out.has[b] = 1u;
          out.cx[b] = (mode == 1) ? static_cast<float>(sx / static_cast<double>(pts.size())) : (0.5f * (x0 + x1));
          out.cz[b] = (mode == 1) ? static_cast<float>(sz / static_cast<double>(pts.size())) : (0.5f * (z0 + z1));
          if (mode != 1) {
            bin_points_to_ring(pts, out.cx[b], out.cz[b], mode == 0 ? 0.94f : 0.90f,
                               (mode == 0 ? 0.028f : 0.020f) * wp.h_scale, out.r[b], out.ok[b]);
          }
        }
      }
    } else if (!sample_chunks.empty()) {
      std::vector<ChunkBuf> chunk_bufs(sample_chunks.size());
      auto run_chunk = [&](size_t ci) {
        const auto& sc = sample_chunks[ci];
        const auto& pt = skel.parts[sc.pi];
        const size_t nv = pt.positions.size() / 3u;
        const bool has_jid = (pt.vertex_joint_id.size() == nv);
        const float band = (sc.mode == 0) ? (1.30f * dy) : (0.90f * dy);
        const bool gate_skin = (sc.mode >= 2);
        const float band_dy = band / dy;
        auto& cb = chunk_bufs[ci];
        for (size_t i = sc.v0; i < sc.v1; i += sc.st) {
          if (!cranial_mode && gate_skin && has_jid &&
              ((pt.vertex_joint_id[i] >= 8u && pt.vertex_joint_id[i] <= 13u) ||
               (pt.vertex_joint_id[i] >= 16u && pt.vertex_joint_id[i] <= 19u))) continue;
          const V3 p = v3_at(pt, i);
          if (!is_finite3(p) || p.y < y_min - band || p.y > y_max + band) continue;
          const float fy = (p.y - y_min) / dy;
          const int b0 = std::clamp(static_cast<int>(std::floor(fy - band_dy)), 0, static_cast<int>(n_sl) - 1);
          const int b1 = std::clamp(static_cast<int>(std::floor(fy + band_dy)), 0, static_cast<int>(n_sl) - 1);
          for (int b = b0; b <= b1; ++b) {
            const auto& sl = slices[static_cast<size_t>(b)];
            if (std::fabs(p.y - sl.y) > band) continue;
            if (gate_skin && std::hypot(p.x - sl.cx_skin, p.z - sl.cz_skin) >
                sl.r_skin[sector_of(p.x - sl.cx_skin, p.z - sl.cz_skin)] * 1.32f + 0.025f * wp.h_scale) continue;
            cb.pts.push_back({static_cast<uint8_t>(b), p});
            ++cb.cnt[static_cast<size_t>(b)];
          }
        }
      };
      if (sample_chunks.size() > 1u) {
        bs::parallel_for(0u, sample_chunks.size(), run_chunk, 1u);
      } else {
        run_chunk(0u);
      }

      // Prefix sum per-mode slice offsets preserving exact original vertex order across chunks.
      std::array<std::vector<size_t>, 4> slice_off;
      std::vector<std::array<size_t, kTorsoSlices>> chunk_dst_off(sample_chunks.size());
      std::array<std::vector<V3>, 4> flat_pts;
      size_t total_sampled_pts = 0u;
      for (size_t m = 0u; m < 4u; ++m) {
        slice_off[m].assign(n_sl + 1u, 0u);
        const size_t c0 = mode_chunk_off[m], c1 = mode_chunk_off[m + 1u];
        for (size_t b = 0u; b < n_sl; ++b) {
          size_t sum = 0u;
          for (size_t ci = c0; ci < c1; ++ci) sum += chunk_bufs[ci].cnt[b];
          slice_off[m][b + 1u] = slice_off[m][b] + sum;
        }
        for (size_t b = 0u; b < n_sl; ++b) {
          size_t cur = slice_off[m][b];
          for (size_t ci = c0; ci < c1; ++ci) {
            chunk_dst_off[ci][b] = cur;
            cur += chunk_bufs[ci].cnt[b];
          }
        }
        flat_pts[m].resize(slice_off[m][n_sl]);
        total_sampled_pts += slice_off[m][n_sl];
      }
      if (total_sampled_pts > 0u) {
        auto scatter_chunk = [&](size_t ci) {
          if (chunk_bufs[ci].pts.empty()) return;
          const size_t m = static_cast<size_t>(sample_chunks[ci].mode);
          auto& dst = flat_pts[m];
          auto cur = chunk_dst_off[ci];
          for (const auto& tp : chunk_bufs[ci].pts) {
            dst[cur[tp.b]++] = tp.p;
          }
        };
        if (total_sampled_pts >= 8192u && sample_chunks.size() > 1u) {
          bs::parallel_for(0u, sample_chunks.size(), scatter_chunk, 1u);
        } else {
          for (size_t ci = 0u; ci < sample_chunks.size(); ++ci) scatter_chunk(ci);
        }

        // Load-balanced parallel ring binning across all active mode-slices sorted heaviest-first.
        struct SliceTask { size_t m = 0u, b = 0u, n = 0u; };
        std::vector<SliceTask> slice_tasks;
        slice_tasks.reserve(4u * n_sl);
        for (size_t m = 0u; m < 4u; ++m) {
          for (size_t b = 0u; b < n_sl; ++b) {
            const size_t n = slice_off[m][b + 1u] - slice_off[m][b];
            if (n >= 4u) slice_tasks.push_back({m, b, n});
          }
        }
        std::sort(slice_tasks.begin(), slice_tasks.end(), [](const SliceTask& a, const SliceTask& b) {
          if (a.n != b.n) return a.n > b.n;
          if (a.m != b.m) return a.m < b.m;
          return a.b < b.b;
        });
        auto run_slice = [&](size_t idx) {
          const auto& st = slice_tasks[idx];
          const V3* pts = flat_pts[st.m].data() + slice_off[st.m][st.b];
          const size_t n_pts = st.n;
          float x0 = 1e9f, x1 = -1e9f, z0 = 1e9f, z1 = -1e9f; double sx = 0.0, sz = 0.0;
          for (size_t i = 0u; i < n_pts; ++i) {
            const auto& p = pts[i];
            x0 = std::min(x0, p.x); x1 = std::max(x1, p.x); z0 = std::min(z0, p.z); z1 = std::max(z1, p.z);
            if (st.m == 1u) { sx += static_cast<double>(p.x); sz += static_cast<double>(p.z); }
          }
          if (st.m == 0u && (x1 - x0) < 0.055f * wp.h_scale) return;
          auto& out = layer_envs[st.m];
          out.has[st.b] = 1u;
          out.cx[st.b] = (st.m == 1u) ? static_cast<float>(sx / static_cast<double>(n_pts)) : (0.5f * (x0 + x1));
          out.cz[st.b] = (st.m == 1u) ? static_cast<float>(sz / static_cast<double>(n_pts)) : (0.5f * (z0 + z1));
          if (st.m != 1u) {
            bin_points_to_ring_span(pts, n_pts, out.cx[st.b], out.cz[st.b], st.m == 0u ? 0.94f : 0.90f,
                                    (st.m == 0u ? 0.028f : 0.020f) * wp.h_scale, out.r[st.b], out.ok[st.b]);
          }
        };
        if (slice_tasks.size() >= 4u && total_sampled_pts >= 4096u) {
          std::atomic<size_t> next_slice_task{0u};
          bs::parallel_for(
              0u, slice_tasks.size(),
              [&](size_t) {
                const size_t idx = next_slice_task.fetch_add(1u, std::memory_order_relaxed);
                if (idx < slice_tasks.size()) run_slice(idx);
              },
              1u);
        } else {
          for (size_t idx = 0u; idx < slice_tasks.size(); ++idx) run_slice(idx);
        }
      }
    }
    LayerEnv& skel_e = layer_envs[0];
    LayerEnv& spine_e = layer_envs[1];
    LayerEnv& deep_e = layer_envs[2];
    LayerEnv& sat_e = layer_envs[3];
    std::vector<uint8_t> has_ref(n_sl, 0u);
    std::vector<float> rx_v(n_sl, 0.0f), rz_v(n_sl, 0.0f);
    for (size_t b = 0u; b < n_sl; ++b) {
      if (skel_e.has[b]) { has_ref[b] = 1u; rx_v[b] = skel_e.cx[b]; rz_v[b] = skel_e.cz[b]; }
      else if (deep_e.has[b]) { has_ref[b] = 1u; rx_v[b] = deep_e.cx[b]; rz_v[b] = deep_e.cz[b]; }
    }
    interp_1d_gaps(rx_v, has_ref, &sx_v); interp_1d_gaps(rz_v, has_ref, &sz_v);
    interp_1d_gaps(spine_e.cx, spine_e.has, &rx_v); interp_1d_gaps(spine_e.cz, spine_e.has, &rz_v);
    interp_1d_gaps(sat_e.cx, sat_e.has, &sx_v); interp_1d_gaps(sat_e.cz, sat_e.has, &sz_v);
    for (size_t b = 0u; b < n_sl; ++b) {
      slices[b].cx_ref = rx_v[b]; slices[b].cz_ref = rz_v[b];
      slices[b].cx_spine = spine_e.cx[b]; slices[b].cz_spine = spine_e.cz[b];
      slices[b].cx_sat = sat_e.cx[b]; slices[b].cz_sat = sat_e.cz[b];
    }

    // 4. Compute unbiased target center & bidirectional radial ratios s(y, theta).
    const float b_cap = cranial_mode ? std::clamp(std::min(opt.max_bone_scale_delta, 0.08f), 0.0f, 0.12f) : std::clamp(opt.max_bone_scale_delta, 0.0f, 0.25f);
    const float s_cap = cranial_mode ? std::clamp(std::max(b_cap * 1.4f, 0.10f), 0.0f, 0.18f) : std::clamp(std::max(opt.max_bone_scale_delta * 1.8f, 0.22f), 0.0f, 0.30f);
    const float max_c_m = opt.max_bone_shift_mm * 0.001f * wp.h_scale * 0.65f, max_sc_m = opt.max_soft_shift_mm * 0.001f * wp.h_scale * 0.70f, dz_m = 0.0022f * wp.h_scale;
    std::vector<uint8_t> has_cobs(n_sl, 0u), has_sd_sl(n_sl, 0u);
    std::vector<float> dxc(n_sl, 0.0f), dzc(n_sl, 0.0f), dxs(n_sl, 0.0f), dzs(n_sl, 0.0f);
    auto dz_err = [&](float rc, float rt, float rh) noexcept -> float {
      const float e = rt - rc;
      return (rc > rh) ? std::min(e, rh - rc) : ((e < -dz_m) ? (e + dz_m) : ((e > dz_m) ? (e - dz_m) : 0.0f));
    };
    for (size_t b = 0u; b < n_sl; ++b) {
      auto& sl = slices[b]; sl.s_bone.fill(1.0f); sl.s_deep.fill(1.0f); sl.s_sat.fill(1.0f);
      Ring16 r_unb{}, wt{}, wf{}; float tx = 0.0f, tz = 0.0f;
      for (size_t s = 0u; s < kSectors; ++s) {
        const float ang = sector_angle(s); wt[s] = eval_wall_thickness_m(sl.y, ang, cranial_mode, wp, wf[s]);
        r_unb[s] = std::max(0.022f * wp.h_scale, sl.r_skin[s] - wt[s]);
        tx += sl.cx_skin + r_unb[s] * std::cos(ang); tz += sl.cz_skin + r_unb[s] * std::sin(ang);
      }
      const float cx_t = tx / static_cast<float>(kSectors), cz_t = tz / static_cast<float>(kSectors);
      if (skel_e.has[b] || deep_e.has[b]) {
        has_cobs[b] = 1u;
        const float rdx = (skel_e.has[b] ? cx_t : sl.cx_skin) - sl.cx_ref, rdz = (skel_e.has[b] ? cz_t : sl.cz_skin) - sl.cz_ref, cm = std::hypot(rdx, rdz);
        if (cm > dz_m) { const float eff = std::min(cm - dz_m, skel_e.has[b] ? max_c_m : max_sc_m); dxc[b] = rdx * (eff / cm); dzc[b] = rdz * (eff / cm); }
      }
      if (sat_e.has[b]) { dxs[b] = std::clamp(sl.cx_skin - sl.cx_sat, -max_sc_m, max_sc_m); dzs[b] = std::clamp(sl.cz_skin - sl.cz_sat, -max_sc_m, max_sc_m); }
      std::array<uint8_t, kSectors> ok_sb{}, ok_sd{}, ok_ss{};
      for (size_t s = 0u; s < kSectors; ++s) {
        const float ang = sector_angle(s);
        const float r_ct = std::max(0.022f * wp.h_scale, std::hypot(sl.cx_skin + r_unb[s] * std::cos(ang) - cx_t, sl.cz_skin + r_unb[s] * std::sin(ang) - cz_t));
        sl.r_ref[s] = std::max({sl.r_skin[s], deep_e.r[b][s], sat_e.r[b][s], 0.025f * wp.h_scale});
        float sb_raw = 1.0f, sd_obs = 1.0f; bool has_sd = false;
        if (skel_e.has[b] && skel_e.ok[b][s]) {
          const float rk = std::max(0.025f * wp.h_scale, skel_e.r[b][s]);
          sb_raw = (rk + dz_err(rk, r_ct, std::max(0.022f * wp.h_scale, sl.r_skin[s] - wf[s]))) / rk;
          sl.s_bone[s] = std::clamp(sb_raw, 1.0f - b_cap, 1.0f + b_cap); ok_sb[s] = 1u;
        }
        if (deep_e.has[b] && deep_e.ok[b][s]) {
          const float rd = std::max(0.022f * wp.h_scale, deep_e.r[b][s]), tm = std::max(0.0040f * wp.h_scale, wf[s] * 0.55f + 0.45f * std::max(0.0f, wt[s] - wf[s]));
          sd_obs = std::clamp((rd + dz_err(rd, std::max(0.020f * wp.h_scale, sl.r_skin[s] - tm), std::max(0.020f * wp.h_scale, sl.r_skin[s] - 0.0030f * wp.h_scale))) / rd, 1.0f - s_cap, 1.0f + s_cap);
          has_sd = true;
        }
        if (ok_sb[s] || has_sd) {
          const float sbc = std::clamp(sb_raw, 1.0f - s_cap, 1.0f + s_cap);
          sl.s_deep[s] = (ok_sb[s] && has_sd) ? (0.55f * sbc + 0.45f * sd_obs) : (ok_sb[s] ? sbc : sd_obs); ok_sd[s] = 1u;
        }
        if (sat_e.has[b] && sat_e.ok[b][s]) {
          const float rs = std::max(0.022f * wp.h_scale, sat_e.r[b][s]), rst = std::max(0.020f * wp.h_scale, sl.r_skin[s] - dz_m);
          const float es = rst - rs, eff = (rs > rst) ? es : ((es > 0.0018f * wp.h_scale) ? (es - 0.0018f * wp.h_scale) : 0.0f);
          sl.s_sat[s] = std::clamp((rs + eff) / rs, 1.0f - s_cap, 1.0f + s_cap); ok_ss[s] = 1u;
        }
      }
      fill_missing_sectors(sl.s_bone, ok_sb); fill_missing_sectors(sl.s_deep, ok_sd); fill_missing_sectors(sl.s_sat, ok_ss);
      has_sd_sl[b] = (skel_e.has[b] || deep_e.has[b]) ? 1u : 0u;
    }
    const int r_harm = cranial_mode ? 2 : max_harm;
    finalize_ring(&PolarSlice::s_bone, skel_e.has, r_harm, 3, 1.0f - b_cap, 1.0f + b_cap);
    finalize_ring(&PolarSlice::s_deep, has_sd_sl, r_harm, 3, 1.0f - s_cap, 1.0f + s_cap);
    finalize_ring(&PolarSlice::s_sat, sat_e.has, r_harm, 3, 1.0f - s_cap, 1.0f + s_cap);
    interp_1d_gaps(dxc, has_cobs, nullptr); interp_1d_gaps(dzc, has_cobs, nullptr);
    smooth_1d_c2(dxc, 3); smooth_1d_c2(dzc, 3); smooth_1d_c2(dxs, 3); smooth_1d_c2(dzs, 3);
    for (size_t b = 0u; b < n_sl; ++b) { slices[b].dx_center = dxc[b]; slices[b].dz_center = dzc[b]; slices[b].dx_sat = dxs[b]; slices[b].dz_sat = dzs[b]; }
    valid = true;
  }

  void locate_y(float y, size_t& b0, size_t& b1, float& ty) const noexcept {
    const float u = (y - (y_min + 0.5f * dy)) / std::max(1e-6f, dy);
    const int n = static_cast<int>(slices.size());
    if (u <= 0.0f) { b0 = b1 = 0u; ty = 0.0f; return; }
    if (u >= static_cast<float>(n - 1)) { b0 = b1 = static_cast<size_t>(n - 1); ty = 0.0f; return; }
    const int i = static_cast<int>(std::floor(u));
    b0 = static_cast<size_t>(i); b1 = static_cast<size_t>(std::min(i + 1, n - 1)); ty = clamp01(u - static_cast<float>(i));
  }
  struct ThetaLoc { size_t i0 = 0u, i1 = 0u; float t = 0.0f; };
  static ThetaLoc locate_theta(float theta) noexcept {
    float a = std::fmod(theta, kTwoPi); if (a < 0.0f) a += kTwoPi;
    const float fs = (a / kTwoPi) * static_cast<float>(kSectors) - 0.5f;
    int i0 = static_cast<int>(std::floor(fs)); const float t = fs - static_cast<float>(i0);
    i0 = ((i0 % static_cast<int>(kSectors)) + static_cast<int>(kSectors)) % static_cast<int>(kSectors);
    return {static_cast<size_t>(i0), static_cast<size_t>((i0 + 1) % static_cast<int>(kSectors)), t};
  }
  static float sample_ring_loc(const Ring16& ring, const ThetaLoc& tl) noexcept {
    return lerpf(ring[tl.i0], ring[tl.i1], tl.t);
  }
  static float sample_ring(const Ring16& ring, float theta) noexcept {
    return sample_ring_loc(ring, locate_theta(theta));
  }
  V3 eval_xz_loc(size_t b0, size_t b1, float ty, float PolarSlice::* mx, float PolarSlice::* mz, float y_out) const noexcept {
    return {lerpf(slices[b0].*mx, slices[b1].*mx, ty), y_out, lerpf(slices[b0].*mz, slices[b1].*mz, ty)};
  }
  float eval_ring_loc(size_t b0, size_t b1, float ty, const ThetaLoc& tl, Ring16 PolarSlice::* mem) const noexcept {
    return lerpf(sample_ring_loc(slices[b0].*mem, tl), sample_ring_loc(slices[b1].*mem, tl), ty);
  }
  V3 eval_xz(float y, float PolarSlice::* mx, float PolarSlice::* mz, float y_out) const noexcept {
    if (!valid) return {0.0f, y_out, 0.0f};
    size_t b0 = 0u, b1 = 0u; float ty = 0.0f; locate_y(y, b0, b1, ty);
    return eval_xz_loc(b0, b1, ty, mx, mz, y_out);
  }
  float eval_ring(float y, float theta, Ring16 PolarSlice::* mem, float def_val) const noexcept {
    if (!valid) return def_val;
    size_t b0 = 0u, b1 = 0u; float ty = 0.0f; locate_y(y, b0, b1, ty);
    return eval_ring_loc(b0, b1, ty, locate_theta(theta), mem);
  }
};

struct BodyJointAnchors {
  std::array<bool, 2> has_hip{}, has_sh{}, has_sc{};
  std::array<V3, 2> hip_pos{}, sh_pos{}, sc_pos{};
  bool has_c1 = false, has_skin_hands = false, has_skin_feet = false;
  V3 c1_top{0.0f, 1.50f, 0.0f};
};

BodyJointAnchors extract_joint_anchors(const ProceduralSkeleton& skel) {
  BodyJointAnchors anc{};
  struct AnchorJob { size_t part_idx = 0u; float bias = 0.0f; int side_filter = -1; bool active = false; };
  std::array<AnchorJob, 6u> jobs{};
  for (size_t i = 0u; i < skel.parts.size(); ++i) {
    const auto& pt = skel.parts[i];
    if (pt.positions.empty()) continue;
    const std::string_view n = pt.name;
    if (n == "Femur_L") { jobs[0] = {i, 1.0f, -1, true}; }
    else if (n == "Femur_R") { jobs[1] = {i, -1.0f, -1, true}; }
    else if (n == "femora") { jobs[0] = {i, 1.0f, 0, true}; jobs[1] = {i, -1.0f, 1, true}; }
    else if (n == "Humerus_L") { jobs[2] = {i, 0.0f, -1, true}; }
    else if (n == "Humerus_R") { jobs[3] = {i, 0.0f, -1, true}; }
    else if (n == "humeri") { jobs[2] = {i, 0.0f, 0, true}; jobs[3] = {i, 0.0f, 1, true}; }
    else if (n == "Sternum") { jobs[4] = {i, 0.0f, -1, true}; }
    else if (n == "C1") { jobs[5] = {i, 0.0f, -1, true}; }
    else if (n == "Skin_Hands") { anc.has_skin_hands = true; }
    else if (n == "Skin_Feet") { anc.has_skin_feet = true; }
  }
  std::vector<size_t> active_jobs;
  active_jobs.reserve(jobs.size());
  for (size_t ji = 0u; ji < jobs.size(); ++ji) {
    if (jobs[ji].active) active_jobs.push_back(ji);
  }
  auto run_anchor = [&](size_t idx) {
    const size_t ji = active_jobs[idx];
    const auto& j = jobs[ji];
    const auto& pt = skel.parts[j.part_idx];
    if (ji < 2u) {
      anc.hip_pos[ji] = compute_proximal_head(pt, j.bias, j.side_filter);
      anc.has_hip[ji] = true;
    } else if (ji < 4u) {
      anc.sh_pos[ji - 2u] = compute_proximal_head(pt, j.bias, j.side_filter);
      anc.has_sh[ji - 2u] = true;
    } else if (ji == 4u) {
      if (const auto bs = compute_part_box(pt); bs.valid) {
        anc.sc_pos[0] = {bs.centroid.x + 0.018f, bs.bmax.y - 0.008f, bs.centroid.z};
        anc.sc_pos[1] = {bs.centroid.x - 0.018f, bs.bmax.y - 0.008f, bs.centroid.z};
        anc.has_sc[0] = anc.has_sc[1] = true;
      }
    } else {
      if (const auto bc = compute_part_box(pt); bc.valid) {
        anc.c1_top = {bc.centroid.x, bc.bmax.y, bc.centroid.z};
        anc.has_c1 = true;
      }
    }
  };
  if (active_jobs.size() > 1u) {
    bs::parallel_for(0u, active_jobs.size(), run_anchor, 1u);
  } else if (active_jobs.size() == 1u) {
    run_anchor(0u);
  }
  return anc;
}

struct JointPairSnapshot { size_t pa = 0u, va = 0u, pb = 0u, vb = 0u; V3 orig_diff{}; };

std::vector<JointPairSnapshot> capture_joint_snapshots(const ProceduralSkeleton& skel) {
  std::unordered_map<std::string_view, size_t> by_name;
  by_name.reserve(skel.parts.size());
  for (size_t i = 0u; i < skel.parts.size(); ++i) { if (!skel.parts[i].positions.empty()) by_name.emplace(skel.parts[i].name, i); }
  static constexpr std::array<std::pair<const char*, const char*>, 18u> kPairs = {{
      {"Pelvis_L", "Femur_L"}, {"Pelvis_R", "Femur_R"}, {"Scapula_L", "Humerus_L"}, {"Scapula_R", "Humerus_R"},
      {"Sternum", "Clavicula_L"}, {"Sternum", "Clavicula_R"}, {"Clavicula_L", "Scapula_L"}, {"Clavicula_R", "Scapula_R"},
      {"Femur_L", "Tibia_L"}, {"Femur_R", "Tibia_R"}, {"Humerus_L", "Ulna_L"}, {"Humerus_R", "Ulna_R"},
      {"L5", "Sacrum"}, {"T12", "L1"}, {"C1", "Head"}, {"Head", "Jaw"}, {"Rib4_L", "T4"}, {"Rib4_R", "T4"},
  }};
  struct ActivePair { size_t ki = 0u, pa = 0u, pb = 0u; };
  std::vector<ActivePair> active_pairs;
  active_pairs.reserve(kPairs.size());
  for (size_t ki = 0u; ki < kPairs.size(); ++ki) {
    const auto ita = by_name.find(kPairs[ki].first), itb = by_name.find(kPairs[ki].second);
    if (ita != by_name.end() && itb != by_name.end()) active_pairs.push_back({ki, ita->second, itb->second});
  }
  if (active_pairs.empty()) return {};
  std::array<JointPairSnapshot, kPairs.size()> raw_snaps{};
  std::array<uint8_t, kPairs.size()> raw_valid{};
  auto run_pair = [&](size_t idx) {
    const auto& ap = active_pairs[idx];
    const auto& ma = skel.parts[ap.pa]; const auto& mb = skel.parts[ap.pb];
    const size_t nva = ma.positions.size() / 3u, nvb = mb.positions.size() / 3u;
    const size_t sta = std::max<size_t>(1u, nva / 240u), stb = std::max<size_t>(1u, nvb / 240u);
    float best_d2 = 1e30f; size_t bva = 0u, bvb = 0u; V3 best_diff{}; bool found = false;
    for (size_t i = 0u; i < nva; i += sta) {
      const V3 pa = v3_at(ma, i);
      if (!is_finite3(pa)) continue;
      for (size_t j = 0u; j < nvb; j += stb) {
        const V3 pb = v3_at(mb, j);
        if (!is_finite3(pb)) continue;
        const V3 diff = pa - pb; const float d2 = len2_3(diff);
        if (d2 < best_d2) { best_d2 = d2; bva = i; bvb = j; best_diff = diff; found = true; }
      }
    }
    if (found && best_d2 < 0.01f) {
      raw_snaps[ap.ki] = {ap.pa, bva, ap.pb, bvb, best_diff};
      raw_valid[ap.ki] = 1u;
    }
  };
  if (active_pairs.size() > 1u) {
    bs::parallel_for(0u, active_pairs.size(), run_pair, 1u);
  } else {
    run_pair(0u);
  }
  std::vector<JointPairSnapshot> snaps;
  snaps.reserve(kPairs.size());
  for (size_t ki = 0u; ki < kPairs.size(); ++ki) {
    if (raw_valid[ki]) snaps.push_back(raw_snaps[ki]);
  }
  return snaps;
}

float measure_joint_drift_mm(const ProceduralSkeleton& skel, const std::vector<JointPairSnapshot>& snaps) noexcept {
  float max_mm = 0.0f;
  for (const auto& s : snaps) {
    const V3 pa = v3_at(skel.parts[s.pa], s.va), pb = v3_at(skel.parts[s.pb], s.vb);
    if (is_finite3(pa) && is_finite3(pb)) max_mm = std::max(max_mm, len3((pa - pb) - s.orig_diff) * 1000.0f);
  }
  return max_mm;
}

}  // namespace

VolumetricCavityWarpReport apply_volumetric_cavity_warp(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const VolumetricCavityWarpOptions& opt) {
  VolumetricCavityWarpReport rep{};
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);

  std::vector<WarpRole> roles(skel.parts.size(), WarpRole::Ignore);
  struct YBoundJob { size_t part_idx = 0u; uint8_t kind = 0u; };
  std::vector<YBoundJob> yb_jobs;
  yb_jobs.reserve(skel.parts.size());
  for (size_t i = 0u; i < skel.parts.size(); ++i) {
    const auto& pt = skel.parts[i];
    roles[i] = classify_warp_role(pt);
    if (pt.positions.empty()) continue;
    if (any_eq(pt.name, {"Skin_IntegumentTorso", "Skin_Torso"})) yb_jobs.push_back({i, 0u});
    else if (pt.name == "Skin_HeadFace") yb_jobs.push_back({i, 1u});
    else if (roles[i] == WarpRole::PelvicWing || roles[i] == WarpRole::PelvicSacrum) yb_jobs.push_back({i, 2u});
    else if (roles[i] == WarpRole::ThoracicCage) yb_jobs.push_back({i, 3u});
  }
  std::vector<PartYBounds> yb_res(yb_jobs.size());
  size_t total_yb_verts = 0u;
  for (const auto& j : yb_jobs) total_yb_verts += skel.parts[j.part_idx].positions.size() / 3u;
  if (yb_jobs.size() >= 2u && total_yb_verts >= 16384u) {
    bs::parallel_for(
        0u, yb_jobs.size(),
        [&](size_t k) { yb_res[k] = compute_part_y_bounds(skel.parts[yb_jobs[k].part_idx]); },
        1u);
  } else {
    for (size_t k = 0u; k < yb_jobs.size(); ++k) yb_res[k] = compute_part_y_bounds(skel.parts[yb_jobs[k].part_idx]);
  }
  float pel_y0 = 1e9f, pel_y1 = -1e9f, rib_y0 = 1e9f, rib_y1 = -1e9f;
  float tor_y0 = 1e9f, tor_y1 = -1e9f, head_y0 = 1e9f, head_y1 = -1e9f;
  for (size_t k = 0u; k < yb_jobs.size(); ++k) {
    const auto& bb = yb_res[k];
    if (!bb.valid) continue;
    switch (yb_jobs[k].kind) {
      case 0u: tor_y0 = std::min(tor_y0, bb.y0); tor_y1 = std::max(tor_y1, bb.y1); break;
      case 1u: head_y0 = std::min(head_y0, bb.y0); head_y1 = std::max(head_y1, bb.y1); break;
      case 2u: pel_y0 = std::min(pel_y0, bb.y0); pel_y1 = std::max(pel_y1, bb.y1); break;
      case 3u: rib_y0 = std::min(rib_y0, bb.y0); rib_y1 = std::max(rib_y1, bb.y1); break;
      default: break;
    }
  }

  const float tor_h = (tor_y1 > tor_y0) ? (tor_y1 - tor_y0) : (0.72f * h_scale), tor_b = (tor_y1 > tor_y0) ? tor_y0 : (0.76f * h_scale);
  const float head_min = (head_y1 > head_y0) ? head_y0 : (tor_b + tor_h);
  const WallParams wp{
      h_scale, std::max(0.0f, std::clamp(static_cast<float>(genome.metabolic.body_fat_fraction), 0.05f, 0.55f) - 0.14f),
      (genome.sex == BiologicalSex::Male) ? 0.0f : std::clamp(static_cast<float>(genome.phenotype.breast_volume_scale), 0.45f, 2.0f),
      std::clamp(static_cast<float>(genome.phenotype.gluteal_projection_scale), 0.65f, 1.55f),
      std::max(1.0f, opt.target_rib_skin_margin_mm) * 0.001f * h_scale,
      std::max(1.0f, opt.target_pelvis_skin_margin_mm) * 0.001f * h_scale,
      std::max(1.0f, opt.target_skull_skin_margin_mm) * 0.001f * h_scale,
      (pel_y1 > pel_y0) ? (0.5f * (pel_y0 + pel_y1)) : (tor_b + 0.18f * tor_h),
      (pel_y1 > pel_y0) ? pel_y1 : (tor_b + 0.34f * tor_h),
      (rib_y1 > rib_y0) ? rib_y0 : (tor_b + 0.44f * tor_h),
      (rib_y1 > rib_y0) ? rib_y1 : (tor_b + 0.88f * tor_h),
      head_min, (head_y1 > head_y0) ? head_y1 : (head_min + 0.25f * h_scale),
      (genome.sex == BiologicalSex::Male)};

  AxialPolarField torso_f{}, head_f{};
  torso_f.build(skel, roles, false, wp, opt); head_f.build(skel, roles, true, wp, opt);
  rep.torso_slices_sampled = torso_f.slices_sampled; rep.cranial_slices_sampled = head_f.slices_sampled;
  rep.has_skin_shell = torso_f.valid || head_f.valid;
  if (!rep.has_skin_shell) { rep.valid = true; rep.outer_skin_drift_mm = 0.0f; return rep; }

  const BodyJointAnchors anc = extract_joint_anchors(skel);
  const auto joint_snaps = capture_joint_snapshots(skel);
  const float max_bone_m = std::max(0.0f, opt.max_bone_shift_mm) * 0.001f * h_scale;
  const float max_soft_m = std::max(0.0f, opt.max_soft_shift_mm) * 0.001f * h_scale;
  constexpr float kMaxOrganStrain = 0.14f;

  std::array<V3, 2> d_lower{}, d_arm{};
  const float leg_cap = anc.has_skin_feet ? std::min(max_bone_m, 0.0025f * h_scale) : max_bone_m;
  const float arm_cap = anc.has_skin_hands ? std::min(max_bone_m, 0.0025f * h_scale) : max_bone_m;
  for (int s = 0; s < 2; ++s) {
    d_lower[s] = clamp_mag3(torso_f.eval_xz(anc.has_hip[s] ? anc.hip_pos[s].y : wp.y_pel_mid, &PolarSlice::dx_center, &PolarSlice::dz_center, 0.0f), leg_cap);
    d_arm[s] = clamp_mag3(torso_f.eval_xz(anc.has_sh[s] ? anc.sh_pos[s].y : wp.y_rib_top, &PolarSlice::dx_center, &PolarSlice::dz_center, 0.0f), arm_cap);
  }

  auto eval_spine_shift = [&](float y) -> V3 {
    const V3 dt = torso_f.eval_xz(y, &PolarSlice::dx_center, &PolarSlice::dz_center, 0.0f);
    const V3 dh = head_f.eval_xz(y, &PolarSlice::dx_center, &PolarSlice::dz_center, 0.0f);
    if (torso_f.valid && head_f.valid) {
      const float wh = smoothstep01(torso_f.y_max - 0.040f * h_scale, std::max(torso_f.y_max, head_f.y_min + 0.025f * h_scale), y);
      return clamp_mag3(lerp3(dt, dh, wh), max_bone_m);
    }
    return clamp_mag3(torso_f.valid ? dt : dh, max_bone_m);
  };
  auto eval_bone_rad = [&](const AxialPolarField& fld, const V3& p, float w_rad) -> V3 {
    if (!fld.valid) return {};
    size_t b0 = 0u, b1 = 0u; float ty = 0.0f; fld.locate_y(p.y, b0, b1, ty);
    const V3 c_rf = fld.eval_xz_loc(b0, b1, ty, &PolarSlice::cx_ref, &PolarSlice::cz_ref, p.y);
    const float rx = p.x - c_rf.x, rz = p.z - c_rf.z;
    const float ds = (fld.eval_ring_loc(b0, b1, ty, AxialPolarField::locate_theta(std::atan2(rz, rx)), &PolarSlice::s_bone) - 1.0f) * w_rad;
    return {rx * ds, 0.0f, rz * ds};
  };
  auto eval_thoracic_disp = [&](const V3& p) -> V3 {
    if (!torso_f.valid) return {};
    size_t b0 = 0u, b1 = 0u; float ty = 0.0f; torso_f.locate_y(p.y, b0, b1, ty);
    const V3 c_sp = torso_f.eval_xz_loc(b0, b1, ty, &PolarSlice::cx_spine, &PolarSlice::cz_spine, p.y);
    const float w_pin = smoothstep01(0.026f * h_scale, 0.068f * h_scale, std::hypot(p.x - c_sp.x, p.z - c_sp.z));
    const V3 c_rf = torso_f.eval_xz_loc(b0, b1, ty, &PolarSlice::cx_ref, &PolarSlice::cz_ref, p.y);
    const float rx = p.x - c_rf.x, rz = p.z - c_rf.z;
    const float ds = (torso_f.eval_ring_loc(b0, b1, ty, AxialPolarField::locate_theta(std::atan2(rz, rx)), &PolarSlice::s_bone) - 1.0f) * w_pin;
    return clamp_mag3(eval_spine_shift(p.y) + V3{rx * ds, 0.0f, rz * ds}, max_bone_m);
  };
  auto eval_pelvic_disp = [&](const V3& p, int sh) -> V3 {
    if (!torso_f.valid) return {};
    size_t b0 = 0u, b1 = 0u; float ty = 0.0f; torso_f.locate_y(p.y, b0, b1, ty);
    const V3 c_rf = torso_f.eval_xz_loc(b0, b1, ty, &PolarSlice::cx_ref, &PolarSlice::cz_ref, p.y);
    const V3 c_sp = torso_f.eval_xz_loc(b0, b1, ty, &PolarSlice::cx_spine, &PolarSlice::cz_spine, p.y);
    const int si = (sh >= 0) ? sh : ((p.x >= c_rf.x) ? 0 : 1);
    const float w_ac = anc.has_hip[si] ? (1.0f - smoothstep01(0.036f * h_scale, 0.082f * h_scale, len3(p - anc.hip_pos[si]))) : 0.0f;
    const float w_si = (p.z < c_rf.z) ? (1.0f - smoothstep01(0.032f * h_scale, 0.068f * h_scale, std::hypot(p.x - c_sp.x, p.z - c_sp.z))) : 0.0f;
    const V3 c_sh = torso_f.eval_xz_loc(b0, b1, ty, &PolarSlice::dx_center, &PolarSlice::dz_center, 0.0f);
    const float rx = p.x - c_rf.x, rz = p.z - c_rf.z;
    const float ds = (torso_f.eval_ring_loc(b0, b1, ty, AxialPolarField::locate_theta(std::atan2(rz, rx)), &PolarSlice::s_bone) - 1.0f) *
                     ((1.0f - w_ac) * (1.0f - w_si));
    return clamp_mag3(lerp3(c_sh + V3{rx * ds, 0.0f, rz * ds}, d_lower[si], w_ac), max_bone_m);
  };
  auto eval_cranial_disp = [&](const V3& p) -> V3 {
    if (!head_f.valid) return {};
    const float w_c1 = anc.has_c1 ? smoothstep01(0.022f * h_scale, 0.055f * h_scale, len3(p - anc.c1_top)) : 1.0f;
    return clamp_mag3(eval_spine_shift(p.y) + eval_bone_rad(head_f, p, w_c1), max_bone_m);
  };

  auto eval_soft_one = [&](const AxialPolarField& fld, const V3& p, bool is_sat) -> std::pair<V3, float> {
    if (!fld.valid) return {{}, 0.0f};
    const float span = std::max(0.04f, fld.y_max - fld.y_min);
    const float pad = std::min(0.022f * h_scale, 0.08f * span), fade = std::min(0.030f * h_scale, 0.12f * span);
    if (p.y < fld.y_min - pad || p.y > fld.y_max + pad) return {{}, 0.0f};
    const float wy = smoothstep01(fld.y_min - pad, fld.y_min + fade, p.y) * (1.0f - smoothstep01(fld.y_max - fade, fld.y_max + pad, p.y));
    if (wy <= 1e-5f) return {{}, 0.0f};
    size_t b0 = 0u, b1 = 0u; float ty = 0.0f; fld.locate_y(p.y, b0, b1, ty);
    const V3 c_rf = is_sat ? fld.eval_xz_loc(b0, b1, ty, &PolarSlice::cx_sat, &PolarSlice::cz_sat, p.y)
                           : fld.eval_xz_loc(b0, b1, ty, &PolarSlice::cx_ref, &PolarSlice::cz_ref, p.y);
    const float rx = p.x - c_rf.x, rz = p.z - c_rf.z, th = std::atan2(rz, rx);
    const auto tl = AxialPolarField::locate_theta(th);
    const float r_raw = std::hypot(rx, rz) / std::max(0.024f * h_scale, fld.eval_ring_loc(b0, b1, ty, tl, &PolarSlice::r_ref));
    const float w = wy * (1.0f - smoothstep01(1.18f, 1.46f, r_raw));
    if (w <= 1e-5f) return {{}, 0.0f};
    const float rw = 0.25f + 0.75f * smoothstep01(0.0f, 0.85f, clamp01(r_raw));
    const float s = is_sat ? fld.eval_ring_loc(b0, b1, ty, tl, &PolarSlice::s_sat)
                           : fld.eval_ring_loc(b0, b1, ty, tl, &PolarSlice::s_deep);
    const V3 c_sh = is_sat ? fld.eval_xz_loc(b0, b1, ty, &PolarSlice::dx_sat, &PolarSlice::dz_sat, 0.0f)
                           : fld.eval_xz_loc(b0, b1, ty, &PolarSlice::dx_center, &PolarSlice::dz_center, 0.0f);
    return {(c_sh + V3{rx * (s - 1.0f) * rw, 0.0f, rz * (s - 1.0f) * rw}) * w, w};
  };

  auto eval_soft_disp = [&](const V3& p, bool is_sat, bool cranial_hint, int jid) -> V3 {
    if ((jid >= 10 && jid <= 13) || (jid >= 16 && jid <= 19)) return {};
    if (cranial_hint && head_f.valid) return clamp_mag3(eval_soft_one(head_f, p, is_sat).first, max_soft_m);
    const auto [dt, wt] = eval_soft_one(torso_f, p, is_sat);
    const auto [dh, wh] = eval_soft_one(head_f, p, is_sat);
    const float ws = wt + wh;
    return (ws <= 1e-5f) ? V3{} : clamp_mag3((ws > 1.0f) ? ((dt + dh) * (1.0f / ws)) : (dt + dh), max_soft_m);
  };

  struct PartWarpStats {
    bool is_bone = false;
    size_t non_finite_verts = 0u;
    size_t moved = 0u;
    float max_mm = 0.0f;
  };

  auto apply_warp = [&](ProceduralBoneMesh& part, auto&& disp_fn, bool is_bone, bool allow_inner_par) -> PartWarpStats {
    PartWarpStats st{};
    st.is_bone = is_bone;
    const size_t nv = part.positions.size() / 3u;
    constexpr size_t kWarpBlock = 1024u;
    if (!allow_inner_par || nv < kWarpBlock * 2u || bs::default_num_threads() <= 1u) {
      for (size_t i = 0u; i < nv; ++i) {
        const V3 p = v3_at(part, i);
        if (!is_finite3(p)) { ++st.non_finite_verts; continue; }
        const V3 d = disp_fn(i, p), np = p + d;
        if (!is_finite3(np)) { ++st.non_finite_verts; continue; }
        const float d_mm = len3(d) * 1000.0f;
        if (d_mm > 0.02f) {
          part.positions[i * 3u] = np.x; part.positions[i * 3u + 1u] = np.y; part.positions[i * 3u + 2u] = np.z;
          ++st.moved; if (d_mm > st.max_mm) st.max_mm = d_mm;
        }
      }
    } else {
      struct BlockStat { size_t nf = 0u, moved = 0u; float max_mm = 0.0f; };
      const size_t nb = (nv + kWarpBlock - 1u) / kWarpBlock;
      std::vector<BlockStat> bstats(nb);
      bs::parallel_for(
          0u, nb,
          [&](size_t bi) {
            const size_t b = bi * kWarpBlock;
            const size_t e = std::min(nv, b + kWarpBlock);
            BlockStat bs_loc{};
            for (size_t i = b; i < e; ++i) {
              const V3 p = v3_at(part, i);
              if (!is_finite3(p)) { ++bs_loc.nf; continue; }
              const V3 d = disp_fn(i, p), np = p + d;
              if (!is_finite3(np)) { ++bs_loc.nf; continue; }
              const float d_mm = len3(d) * 1000.0f;
              if (d_mm > 0.02f) {
                part.positions[i * 3u] = np.x; part.positions[i * 3u + 1u] = np.y; part.positions[i * 3u + 2u] = np.z;
                ++bs_loc.moved; if (d_mm > bs_loc.max_mm) bs_loc.max_mm = d_mm;
              }
            }
            bstats[bi] = bs_loc;
          },
          1u);
      for (const auto& bs_loc : bstats) {
        st.non_finite_verts += bs_loc.nf;
        st.moved += bs_loc.moved;
        if (bs_loc.max_mm > st.max_mm) st.max_mm = bs_loc.max_mm;
      }
    }
    if (st.moved > 0u && opt.recompute_normals && part.indices.size() >= 3u) {
      recompute_smooth_normals(part, allow_inner_par);
    }
    return st;
  };

  // Collect disjoint Pass 1 (skeletal cage) & Pass 2 (soft layers) tasks in original part order.
  struct WarpTask {
    size_t part_idx = 0u;
    size_t nv = 0u;
    bool is_bone = false;
  };
  std::vector<WarpTask> tasks;
  tasks.reserve(skel.parts.size());
  if (opt.adapt_skeletal_cage) {
    for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
      const WarpRole role = roles[pi];
      if (role == WarpRole::ReadOnlyExternal || role == WarpRole::Ignore ||
          role == WarpRole::SoftOrgan || role == WarpRole::SoftAdipose || role == WarpRole::SoftDeep) continue;
      const auto& part = skel.parts[pi];
      if (part.positions.empty() || (role == WarpRole::CranialVault && !head_f.valid) ||
          (role != WarpRole::CranialVault && role != WarpRole::SpineVertebra && !torso_f.valid)) continue;
      tasks.push_back({pi, part.positions.size() / 3u, true});
    }
  }
  if (opt.adapt_soft_layers) {
    for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
      const WarpRole role = roles[pi];
      if (role != WarpRole::SoftOrgan && role != WarpRole::SoftAdipose && role != WarpRole::SoftDeep) continue;
      const size_t nv = skel.parts[pi].positions.size() / 3u;
      if (nv == 0u) continue;
      tasks.push_back({pi, nv, false});
    }
  }

  auto run_warp_task = [&](const WarpTask& task, bool allow_inner_par) -> PartWarpStats {
    const size_t pi = task.part_idx;
    const WarpRole role = roles[pi];
    auto& part = skel.parts[pi];
    if (task.is_bone) {
      const PartBox pb = compute_part_box(part, allow_inner_par);
      if (!pb.valid) return {};
      const int sh = detect_side(part.name);
      const bool merged_sp = any_eq(part.name, {"IntervertebralDiscs23", "vertebral_column_c1_l5", "intervertebral_discs"});
      const V3 rigid_sp = eval_spine_shift(pb.centroid.y);
      const V3 rigid_sac = clamp_mag3(torso_f.eval_xz(pb.centroid.y, &PolarSlice::dx_center, &PolarSlice::dz_center, 0.0f), max_bone_m);
      std::array<V3, 2> cl_sc{}, cl_ac{};
      if (role == WarpRole::PectoralClavicle) {
        for (int s = 0; s < 2; ++s) {
          cl_sc[s] = anc.has_sc[s] ? anc.sc_pos[s] : V3{(s == 0 ? 1.0f : -1.0f) * 0.018f * h_scale, pb.centroid.y, pb.centroid.z};
          cl_ac[s] = anc.has_sh[s] ? anc.sh_pos[s] : V3{(s == 0) ? pb.bmax.x : pb.bmin.x, pb.centroid.y, pb.centroid.z};
        }
      }
      return apply_warp(part, [&](size_t, const V3& p) -> V3 {
        const int si = (sh >= 0) ? sh : ((p.x >= 0.0f) ? 0 : 1);
        switch (role) {
          case WarpRole::ThoracicCage: return eval_thoracic_disp(p);
          case WarpRole::PectoralScapula: {
            const V3 p_gh = anc.has_sh[si] ? anc.sh_pos[si] : V3{(si == 0) ? pb.bmax.x : pb.bmin.x, pb.bmax.y, pb.centroid.z};
            const float w_gh = 1.0f - smoothstep01(0.032f * h_scale, 0.095f * h_scale, len3(p - p_gh));
            return clamp_mag3(lerp3(eval_thoracic_disp(p), d_arm[si], w_gh), max_bone_m);
          }
          case WarpRole::PectoralClavicle: {
            const V3 ax = cl_ac[si] - cl_sc[si];
            const float w_ac = smoothstep01(0.0f, 1.0f, clamp01(dot3(p - cl_sc[si], ax) / std::max(1e-5f, len2_3(ax))));
            return clamp_mag3(lerp3(eval_thoracic_disp(cl_sc[si]), d_arm[si], w_ac), max_bone_m);
          }
          case WarpRole::PelvicSacrum: return rigid_sac;
          case WarpRole::PelvicWing: return eval_pelvic_disp(p, sh);
          case WarpRole::CranialVault: return eval_cranial_disp(p);
          case WarpRole::SpineVertebra: return merged_sp ? eval_spine_shift(p.y) : rigid_sp;
          case WarpRole::UpperLimbBone: return d_arm[si];
          case WarpRole::LowerLimbBone: return d_lower[si];
          default: return {};
        }
      }, true, allow_inner_par);
    }

    const size_t nv = part.positions.size() / 3u;
    const bool is_sat = (role == WarpRole::SoftAdipose), cranial_hint = is_cranial_soft_part(part.name);
    const bool has_jid = (part.vertex_joint_id.size() == nv);
    if (role == WarpRole::SoftOrgan) {
      const PartBox pb = compute_part_box(part, allow_inner_par);
      if (!pb.valid) return {};
      if (part.name == "Organ_SpinalCord") {
        return apply_warp(part, [&](size_t, const V3& p) { return eval_spine_shift(p.y); }, false, allow_inner_par);
      }
      const float span_y = pb.bmax.y - pb.bmin.y;
      const float max_r = 0.5f * std::max({pb.bmax.x - pb.bmin.x, span_y, pb.bmax.z - pb.bmin.z, 0.02f * h_scale});
      const float h_fd = std::clamp(0.45f * max_r, 0.015f * h_scale, 0.055f * h_scale);
      const float inv_2h = 0.5f / h_fd, sh_cap = 0.5f * kMaxOrganStrain;
      const V3 c = pb.centroid, d0 = eval_soft_disp(c, false, cranial_hint, -1);
      auto diff_col = [&](const V3& step, int diag) -> V3 {
        const V3 g = (eval_soft_disp(c + step, false, cranial_hint, -1) - eval_soft_disp(c - step, false, cranial_hint, -1)) * inv_2h;
        return {std::clamp(g.x, diag == 0 ? -kMaxOrganStrain : -sh_cap, diag == 0 ? kMaxOrganStrain : sh_cap),
                std::clamp(g.y, diag == 1 ? -kMaxOrganStrain : -sh_cap, diag == 1 ? kMaxOrganStrain : sh_cap),
                std::clamp(g.z, diag == 2 ? -kMaxOrganStrain : -sh_cap, diag == 2 ? kMaxOrganStrain : sh_cap)};
      };
      const V3 jx = diff_col({h_fd, 0.0f, 0.0f}, 0), jy = diff_col({0.0f, h_fd, 0.0f}, 1), jz = diff_col({0.0f, 0.0f, h_fd}, 2);
      const float loc_w = (span_y > 0.22f * h_scale) ? 0.25f : 0.0f;
      return apply_warp(part, [&](size_t, const V3& p) -> V3 {
        const V3 dp = p - c, d_aff = d0 + jx * dp.x + jy * dp.y + jz * dp.z;
        return clamp_mag3((loc_w > 0.0f) ? lerp3(d_aff, eval_soft_disp(p, false, cranial_hint, -1), loc_w) : d_aff, max_soft_m);
      }, false, allow_inner_par);
    }
    return apply_warp(part, [&](size_t i, const V3& p) -> V3 {
      return eval_soft_disp(p, is_sat, cranial_hint, has_jid ? static_cast<int>(part.vertex_joint_id[i]) : -1);
    }, false, allow_inner_par);
  };

  size_t total_warp_verts = 0u;
  for (const auto& t : tasks) total_warp_verts += t.nv;
  const size_t large_thresh = std::min<size_t>(32768u, std::max<size_t>(2048u, total_warp_verts / 8u));
  std::vector<size_t> small_order, large_order;
  small_order.reserve(tasks.size());
  for (size_t ti = 0u; ti < tasks.size(); ++ti) {
    if (tasks[ti].nv >= large_thresh) large_order.push_back(ti);
    else small_order.push_back(ti);
  }
  std::sort(small_order.begin(), small_order.end(), [&](size_t a, size_t b) {
    if (tasks[a].nv != tasks[b].nv) return tasks[a].nv > tasks[b].nv;
    return a < b;
  });

  std::vector<PartWarpStats> part_stats(tasks.size());
  if (!small_order.empty()) {
    std::atomic<size_t> next_small{0u};
    bs::parallel_for(
        0u, small_order.size(),
        [&](size_t) {
          const size_t idx = next_small.fetch_add(1u, std::memory_order_relaxed);
          if (idx >= small_order.size()) return;
          const size_t ti = small_order[idx];
          part_stats[ti] = run_warp_task(tasks[ti], false);
        },
        1u);
  }
  for (size_t ti : large_order) {
    part_stats[ti] = run_warp_task(tasks[ti], true);
  }

  // Deterministic reduction of per-part warp stats in original part order.
  for (const auto& st : part_stats) {
    rep.non_finite_verts += st.non_finite_verts;
    if (st.moved == 0u) continue;
    rep.total_verts_warped += st.moved;
    if (st.is_bone) { ++rep.bone_parts_warped; rep.max_bone_shift_mm = std::max(rep.max_bone_shift_mm, st.max_mm); }
    else { ++rep.soft_parts_warped; rep.max_soft_shift_mm = std::max(rep.max_soft_shift_mm, st.max_mm); }
  }

  rep.max_joint_drift_mm = measure_joint_drift_mm(skel, joint_snaps);
  rep.outer_skin_drift_mm = 0.0f;
  rep.valid = (rep.non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
