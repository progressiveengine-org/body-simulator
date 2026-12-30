// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Inter-Organ Packing, Signed-Volume Conservation & Vascular Hilum Coupling Implementation (`bs_core`, C++26).
 */
#include "anatomy/visceral_packing_solver.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bs::anatomy {
namespace {

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept { const float l = len3(a); return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f}; }
inline bool is_fin(const V3& p) noexcept { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); }
inline V3 read_v3(const ProceduralBoneMesh& pt, size_t i) noexcept { return {pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]}; }
inline void write_v3(ProceduralBoneMesh& pt, size_t i, const V3& p) noexcept { pt.positions[i * 3u] = p.x; pt.positions[i * 3u + 1u] = p.y; pt.positions[i * 3u + 2u] = p.z; }
inline std::array<float, 3> to_arr(const V3& p) noexcept { return {p.x, p.y, p.z}; }
inline V3 from_arr(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline bool starts_with(std::string_view s, std::string_view pfx) noexcept { return s.size() >= pfx.size() && s.substr(0u, pfx.size()) == pfx; }
inline bool contains_sv(std::string_view s, std::string_view sub) noexcept { return s.find(sub) != std::string_view::npos; }
inline bool any_pfx(std::string_view s, std::initializer_list<std::string_view> l) noexcept { for (auto p : l) if (starts_with(s, p)) return true; return false; }
inline bool any_eq(std::string_view s, std::initializer_list<std::string_view> l) noexcept { for (auto e : l) if (s == e) return true; return false; }
inline bool in_box(const V3& p, const V3& a, const V3& b) noexcept { return p.x >= a.x && p.x <= b.x && p.y >= a.y && p.y <= b.y && p.z >= a.z && p.z <= b.z; }
inline bool aabbs_overlap(const V3& a0, const V3& a1, const V3& b0, const V3& b1, float pad) noexcept {
  return !(a1.x + pad < b0.x || b1.x + pad < a0.x || a1.y + pad < b0.y || b1.y + pad < a0.y || a1.z + pad < b0.z || b1.z + pad < a0.z);
}
inline void overlap_box(const V3& a0, const V3& a1, const V3& b0, const V3& b1, float pad, V3& o0, V3& o1) noexcept {
  o0 = {std::max(a0.x, b0.x) - pad, std::max(a0.y, b0.y) - pad, std::max(a0.z, b0.z) - pad};
  o1 = {std::min(a1.x, b1.x) + pad, std::min(a1.y, b1.y) + pad, std::min(a1.z, b1.z) + pad};
}
inline void expand_box(V3& mn, V3& mx, const V3& p) noexcept {
  mn = {std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z)};
  mx = {std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z)};
}
inline int64_t cell_key(int ix, int iy, int iz) noexcept {
  return ((static_cast<int64_t>(ix + 100000) & 0x1FFFFFLL) << 42) |
         ((static_cast<int64_t>(iy + 100000) & 0x1FFFFFLL) << 21) |
         (static_cast<int64_t>(iz + 100000) & 0x1FFFFFLL);
}

enum class PackingRole : uint8_t { Ignore = 0u, RigidBone, VisceralSolid, NestedFollow, VascularConduit };
enum class OrganGroup : uint8_t {
  None = 0u, Cardiac, LungRight, LungLeft, Diaphragm, Liver, Spleen, Pancreas, UpperGI, SmallIntestine,
  LargeIntestine, Renal, KidneyLeft, KidneyRight, Urinary, Endocrine, Reproductive, CnsBrain, CnsSpinalCord,
  AirwayConduit, RespiratoryEnvelope, CardiacVessels, HepaticVessels, GiConduit, RenalVessels,
  UrinaryConduit, CnsVessels, LymphConduit, SystemicConduit, GenericOrgan,
};
constexpr uint8_t kFVol = 1u << 0;     // Signed-volume conservation active
constexpr uint8_t kFBilat = 1u << 1;   // Bilateral paired mesh split at X=0 (Organ_Kidneys)
constexpr uint8_t kFNoBone = 1u << 2;  // Intracranial / intraspinal (exempt from thoracic bone grid)
constexpr uint8_t kFUreter = 1u << 3;  // Dual-material Organ_UretersBladder (bladder solid + ureter conduit)

struct PartSpec {
  PackingRole role = PackingRole::Ignore;
  OrganGroup group = OrganGroup::None;
  float inv_mass = 0.0f;
  uint8_t flags = 0u;
  [[nodiscard]] bool has(uint8_t f) const noexcept { return (flags & f) != 0u; }
};

PartSpec classify_part(const ProceduralBoneMesh& pt) noexcept {
  const std::string_view n = pt.name;
  if (any_pfx(n, {"Skin_", "Hair_", "Clothing_", "Cloth_", "Gear_", "Prop_", "Eyes_", "Modesty_", "Tears_", "Nail",
                  "Muscles_", "Ligaments_", "Fascia_", "Adipose_", "Auricle_", "UpperDentition", "LowerDentition",
                  "Teeth", "Tooth", "permanent_teeth"})) return {};
  if (any_pfx(n, {"Vascular_", "Nerves_", "Lymph_"})) return {PackingRole::VascularConduit, OrganGroup::SystemicConduit, 0.0f, 0u};
  if (starts_with(n, "Organ_")) {
    // Cardiac complex (intra-organ valves/conduction/pericardium exempt from heart; vessels retargeted)
    if (any_eq(n, {"Organ_HeartValves", "Organ_CardiacConduction", "Organ_Pericardium"}) || contains_sv(n, "Pericard") || contains_sv(n, "HeartValve"))
      return {PackingRole::NestedFollow, OrganGroup::Cardiac, 0.28f, 0u};
    if (any_eq(n, {"Organ_CoronaryVessels", "Organ_GreatVessels"})) return {PackingRole::VascularConduit, OrganGroup::CardiacVessels, 0.0f, 0u};
    if (starts_with(n, "Organ_Heart")) return {PackingRole::VisceralSolid, OrganGroup::Cardiac, 0.28f, kFVol};
    if (starts_with(n, "Organ_Aorta")) return {PackingRole::VisceralSolid, OrganGroup::Cardiac, 0.25f, kFVol};
    // Respiratory complex (left & right lungs distinct; pleura nested; trachea & bronchial tree conduits)
    if (n == "Organ_ParietalPleura" || contains_sv(n, "Pleura")) return {PackingRole::NestedFollow, OrganGroup::RespiratoryEnvelope, 0.85f, 0u};
    if (n == "Organ_BronchialTree" || starts_with(n, "Organ_Trachea")) return {PackingRole::VascularConduit, OrganGroup::AirwayConduit, 0.0f, 0u};
    if (starts_with(n, "Organ_LungLeft") || (starts_with(n, "Organ_Lung") && contains_sv(n, "_L"))) return {PackingRole::VisceralSolid, OrganGroup::LungLeft, 0.85f, kFVol};
    if (starts_with(n, "Organ_Lung")) return {PackingRole::VisceralSolid, OrganGroup::LungRight, 0.85f, kFVol};
    if (starts_with(n, "Organ_Diaphragm")) return {PackingRole::VisceralSolid, OrganGroup::Diaphragm, 0.72f, 0u};
    // Hepatobiliary, splenic & pancreatic complex
    if (starts_with(n, "Organ_Liver")) return {PackingRole::VisceralSolid, OrganGroup::Liver, 0.35f, kFVol};
    if (starts_with(n, "Organ_Gallbladder")) return {PackingRole::NestedFollow, OrganGroup::Liver, 0.55f, 0u};
    if (n == "Organ_PortalHepaticVessels") return {PackingRole::VascularConduit, OrganGroup::HepaticVessels, 0.0f, 0u};
    if (starts_with(n, "Organ_Spleen")) return {PackingRole::VisceralSolid, OrganGroup::Spleen, 0.38f, kFVol};
    if (starts_with(n, "Organ_Pancreas")) return {PackingRole::VisceralSolid, OrganGroup::Pancreas, 0.72f, kFVol};
    // Gastrointestinal tract
    if (any_eq(n, {"Organ_GiVessels", "Organ_GiMesentery"})) return {PackingRole::VascularConduit, OrganGroup::GiConduit, 0.0f, 0u};
    if (any_pfx(n, {"Organ_UpperGI", "Organ_Stomach", "Organ_Duodenum", "Organ_Esophagus"})) return {PackingRole::VisceralSolid, OrganGroup::UpperGI, 0.86f, kFVol};
    if (any_pfx(n, {"Organ_SmallIntestine", "Organ_Intestine", "Organ_Jejunum", "Organ_Ileum"})) return {PackingRole::VisceralSolid, OrganGroup::SmallIntestine, 0.98f, kFVol};
    if (any_pfx(n, {"Organ_LargeIntestine", "Organ_Colon", "Organ_Rectum"})) return {PackingRole::VisceralSolid, OrganGroup::LargeIntestine, 0.92f, kFVol};
    // Renal, adrenal & urinary complex
    if (n == "Organ_RenalVessels") return {PackingRole::VascularConduit, OrganGroup::RenalVessels, 0.0f, 0u};
    if (starts_with(n, "Organ_Adrenal")) return {PackingRole::NestedFollow, OrganGroup::Renal, 0.55f, 0u};
    if (starts_with(n, "Organ_KidneyLeft")) return {PackingRole::VisceralSolid, OrganGroup::KidneyLeft, 0.36f, kFVol};
    if (starts_with(n, "Organ_KidneyRight")) return {PackingRole::VisceralSolid, OrganGroup::KidneyRight, 0.36f, kFVol};
    if (n == "Organ_Kidneys") return {PackingRole::VisceralSolid, OrganGroup::Renal, 0.36f, kFVol | kFBilat};
    if (starts_with(n, "Organ_Kidney")) return {PackingRole::VisceralSolid, OrganGroup::Renal, 0.36f, kFVol};
    if (n == "Organ_UretersBladder") return {PackingRole::VisceralSolid, OrganGroup::Urinary, 0.84f, kFVol | kFUreter};
    if (starts_with(n, "Organ_Ureter")) return {PackingRole::VascularConduit, OrganGroup::UrinaryConduit, 0.0f, 0u};
    if (starts_with(n, "Organ_Bladder")) return {PackingRole::VisceralSolid, OrganGroup::Urinary, 0.84f, kFVol};
    // Endocrine, reproductive, CNS & visceral lymphatics
    if (any_pfx(n, {"Organ_EndocrineGlands", "Organ_Thyroid", "Organ_Thymus"})) return {PackingRole::VisceralSolid, OrganGroup::Endocrine, 0.58f, kFVol};
    if (any_pfx(n, {"Organ_Reproductive", "Organ_Uterus", "Organ_Prostate"})) return {PackingRole::VisceralSolid, OrganGroup::Reproductive, 0.40f, kFVol};
    if (n == "Organ_CerebralVessels") return {PackingRole::VascularConduit, OrganGroup::CnsVessels, 0.0f, kFNoBone};
    if (n == "Organ_SpinalCord") return {PackingRole::VascularConduit, OrganGroup::CnsSpinalCord, 0.0f, kFNoBone};
    if (any_pfx(n, {"Organ_DeepBrain", "Organ_Meninges"})) return {PackingRole::NestedFollow, OrganGroup::CnsBrain, 0.45f, kFNoBone};
    if (starts_with(n, "Organ_Cereb")) return {PackingRole::VisceralSolid, OrganGroup::CnsBrain, 0.45f, kFVol | kFNoBone};
    if (starts_with(n, "Organ_Lymph")) return {PackingRole::VascularConduit, OrganGroup::LymphConduit, 0.0f, 0u};
    if (contains_sv(n, "Vessel") || contains_sv(n, "Arter") || contains_sv(n, "Vein")) return {PackingRole::VascularConduit, OrganGroup::SystemicConduit, 0.0f, 0u};
    return {PackingRole::VisceralSolid, OrganGroup::GenericOrgan, 0.70f, kFVol};
  }
  const bool cran_limb =
      any_eq(n, {"Head", "Jaw", "Mandible", "Cranium", "cranium_mandible", "mandible", "Hyoid", "HyoidBone", "hyoid_bone"}) ||
      any_pfx(n, {"Frontal", "Parietal", "Temporal", "Occipital", "Sphenoid", "Ethmoid", "Maxilla", "Zygomatic", "Nasal",
                  "Lacrimal", "Vomer", "Palatine", "Hand", "Foot", "hands_", "feet_", "Humerus", "humer", "Radius", "Ulna",
                  "forearm", "Femur", "femur", "femora", "Tibia", "Fibula", "Patella", "patella", "lower_leg", "Tal_", "Cal_", "Nav_", "Cub_"}) ||
      contains_sv(n, "Cun_");
  const bool cav_bone =
      any_pfx(n, {"Sternum", "sternum", "Xiphoid", "Rib", "thoracic_ribcage", "CostalCartilage", "HyalineCostalCartilage",
                  "costal_cartilage", "IntervertebralDisc", "intervertebral_disc", "vertebral_column", "Clavicula_", "clavicle",
                  "Scapula", "scapula", "Pelvis", "pelvis", "Sacrum", "sacrum", "Coccyx", "coccyx", "PubicSymphysis",
                  "pubic_symphysis", "os_ilium", "os_ischii", "os_pubis", "Bone_"}) ||
      (n.size() >= 2u && (n[0] == 'T' || n[0] == 'L' || n[0] == 'C') && std::isdigit(static_cast<unsigned char>(n[1])));
  if (!cran_limb && (cav_bone || pt.material == BoneMaterialKind::CorticalBone || pt.material == BoneMaterialKind::CostalCartilage ||
                     pt.material == BoneMaterialKind::IntervertebralDisc || pt.material == BoneMaterialKind::PubicSymphysis)) {
    return {PackingRole::RigidBone, OrganGroup::None, 0.0f, 0u};
  }
  return {};
}

inline bool groups_exempt(OrganGroup a, OrganGroup b) noexcept {
  return a == OrganGroup::None || b == OrganGroup::None || (a == b && a != OrganGroup::GenericOrgan);
}

bool conduit_accepts(OrganGroup cg, OrganGroup ag) noexcept {
  switch (cg) {
    case OrganGroup::CardiacVessels: return ag == OrganGroup::Cardiac || ag == OrganGroup::LungLeft || ag == OrganGroup::LungRight;
    case OrganGroup::AirwayConduit:  return ag == OrganGroup::LungLeft || ag == OrganGroup::LungRight || ag == OrganGroup::Endocrine;
    case OrganGroup::HepaticVessels: return ag == OrganGroup::Liver || ag == OrganGroup::Spleen || ag == OrganGroup::Pancreas;
    case OrganGroup::GiConduit:      return ag == OrganGroup::UpperGI || ag == OrganGroup::SmallIntestine || ag == OrganGroup::LargeIntestine || ag == OrganGroup::Pancreas;
    case OrganGroup::RenalVessels:   return ag == OrganGroup::Renal || ag == OrganGroup::KidneyLeft || ag == OrganGroup::KidneyRight;
    case OrganGroup::UrinaryConduit: return ag == OrganGroup::Renal || ag == OrganGroup::KidneyLeft || ag == OrganGroup::KidneyRight || ag == OrganGroup::Urinary;
    case OrganGroup::CnsVessels:
    case OrganGroup::CnsSpinalCord:  return ag == OrganGroup::CnsBrain;
    default: return true;
  }
}

bool nested_accepts(OrganGroup ng, OrganGroup ag) noexcept {
  if (ng == OrganGroup::RespiratoryEnvelope) return ag == OrganGroup::LungLeft || ag == OrganGroup::LungRight;
  if (ng == OrganGroup::Renal) return ag == OrganGroup::Renal || ag == OrganGroup::KidneyLeft || ag == OrganGroup::KidneyRight;
  return ng == ag;
}

inline bool is_ureter_or_urethra(const ProceduralBoneMesh& pt, size_t vi) noexcept {
  if (vi >= pt.vertex_material.size()) return false;
  const uint8_t m = pt.vertex_material[vi];
  return m == static_cast<uint8_t>(BoneMaterialKind::RenalPelvisUreter) || m == static_cast<uint8_t>(BoneMaterialKind::UrethraMucosa);
}
inline bool is_pure_ureter(const ProceduralBoneMesh& pt, size_t vi) noexcept {
  return vi < pt.vertex_material.size() && pt.vertex_material[vi] == static_cast<uint8_t>(BoneMaterialKind::RenalPelvisUreter);
}

struct ClosestTri { V3 point{}; float u = 0.0f, v = 0.0f, w = 0.0f, dist2 = 1e30f; };

ClosestTri closest_point_on_tri(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return {a, 1.0f, 0.0f, 0.0f, len2_3(p - a)};
  const V3 bp = p - b;
  const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return {b, 0.0f, 1.0f, 0.0f, len2_3(p - b)};
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) { const float v = d1 / std::max(1e-12f, d1 - d3); const V3 q = a + ab * v; return {q, 1.0f - v, v, 0.0f, len2_3(p - q)}; }
  const V3 cp = p - c;
  const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return {c, 0.0f, 0.0f, 1.0f, len2_3(p - c)};
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) { const float w = d2 / std::max(1e-12f, d2 - d6); const V3 q = a + ac * w; return {q, 1.0f - w, 0.0f, w, len2_3(p - q)}; }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6)); const V3 q = b + (c - b) * w; return {q, 0.0f, 1.0f - w, w, len2_3(p - q)};
  }
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc);
  const float v = vb * inv, w = vc * inv; const V3 q = a + ab * v + ac * w;
  return {q, 1.0f - v - w, v, w, len2_3(p - q)};
}

struct GridTri { V3 a{}, b{}, c{}, na{}, nb{}, nc{}, fn{}; uint32_t ia = 0u, ib = 0u, ic = 0u; };
struct GridHit { bool found = false; float dist = 1e9f, signed_dist = 1e9f; V3 closest_pt{}, normal{0.0f, 1.0f, 0.0f}; uint32_t tri_idx = 0u; };

struct TriGrid {
  float cell_size = 0.015f;
  V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  std::vector<GridTri> tris;
  std::unordered_map<int64_t, std::vector<uint32_t>> cells;
  std::vector<uint32_t> stamp;
  uint32_t cur_stamp = 0u;

  void clear(float h_m) {
    cell_size = std::max(0.005f, h_m); bmin = {1e9f, 1e9f, 1e9f}; bmax = {-1e9f, -1e9f, -1e9f};
    tris.clear(); cells.clear(); stamp.clear(); cur_stamp = 0u;
  }

  void add_mesh(const ProceduralBoneMesh& pt, const std::vector<V3>* ovr_n = nullptr,
                bool skip_ureter = false, const V3* clip_min = nullptr, const V3* clip_max = nullptr) {
    const size_t nv = pt.positions.size() / 3u;
    if (nv < 3u || pt.indices.size() < 3u) return;
    const bool use_ovr = (ovr_n != nullptr && ovr_n->size() == nv), has_n = (!use_ovr && pt.normals.size() == nv * 3u);
    const float inv_h = 1.0f / cell_size;
    for (size_t t = 0u; t + 2u < pt.indices.size(); t += 3u) {
      const uint32_t i0 = pt.indices[t], i1 = pt.indices[t + 1u], i2 = pt.indices[t + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i0 == i2) continue;
      if (skip_ureter && (is_ureter_or_urethra(pt, i0) || is_ureter_or_urethra(pt, i1) || is_ureter_or_urethra(pt, i2))) continue;
      const V3 a = read_v3(pt, i0), b = read_v3(pt, i1), c = read_v3(pt, i2);
      if (!is_fin(a) || !is_fin(b) || !is_fin(c)) continue;
      const V3 tmin{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
      const V3 tmax{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
      if (clip_min != nullptr && clip_max != nullptr && !aabbs_overlap(tmin, tmax, *clip_min, *clip_max, 0.0f)) continue;
      const V3 cr = cross3(b - a, c - a);
      const float area2 = len3(cr);
      if (area2 < 1e-11f) continue;
      const V3 fn = cr * (1.0f / area2);
      auto pick_n = [&](uint32_t idx) -> V3 {
        const V3 vn = use_ovr ? (*ovr_n)[idx] : (has_n ? norm3({pt.normals[idx * 3u], pt.normals[idx * 3u + 1u], pt.normals[idx * 3u + 2u]}) : fn);
        return (dot3(vn, fn) < 0.0f) ? fn : vn;
      };
      const uint32_t tid = static_cast<uint32_t>(tris.size());
      tris.push_back({a, b, c, pick_n(i0), pick_n(i1), pick_n(i2), fn, i0, i1, i2});
      expand_box(bmin, bmax, tmin); expand_box(bmin, bmax, tmax);
      for (int ix = static_cast<int>(std::floor(tmin.x * inv_h)), ix1 = static_cast<int>(std::floor(tmax.x * inv_h)); ix <= ix1; ++ix)
        for (int iy = static_cast<int>(std::floor(tmin.y * inv_h)), iy1 = static_cast<int>(std::floor(tmax.y * inv_h)); iy <= iy1; ++iy)
          for (int iz = static_cast<int>(std::floor(tmin.z * inv_h)), iz1 = static_cast<int>(std::floor(tmax.z * inv_h)); iz <= iz1; ++iz)
            cells[cell_key(ix, iy, iz)].push_back(tid);
    }
  }

  void finalize() { stamp.assign(tris.size(), 0u); cur_stamp = 0u; }

  bool query_within(const V3& p, float max_r, GridHit& out) {
    out = {};
    if (tris.empty() || !in_box(p, bmin - V3{max_r, max_r, max_r}, bmax + V3{max_r, max_r, max_r})) return false;
    const float inv_h = 1.0f / cell_size;
    const int cx = static_cast<int>(std::floor(p.x * inv_h)), cy = static_cast<int>(std::floor(p.y * inv_h)), cz = static_cast<int>(std::floor(p.z * inv_h));
    const int max_ring = std::clamp(static_cast<int>(std::ceil(max_r / cell_size)), 1, 3);
    if (++cur_stamp == 0u) { std::fill(stamp.begin(), stamp.end(), 0u); cur_stamp = 1u; }
    float best_d2 = max_r * max_r; uint32_t best_tid = 0u; ClosestTri best_res{}; bool any = false;
    for (int ring = 0; ring <= max_ring; ++ring) {
      for (int dx = -ring; dx <= ring; ++dx)
        for (int dy = -ring; dy <= ring; ++dy)
          for (int dz = -ring; dz <= ring; ++dz) {
            if (ring > 0 && std::abs(dx) < ring && std::abs(dy) < ring && std::abs(dz) < ring) continue;
            const auto it = cells.find(cell_key(cx + dx, cy + dy, cz + dz));
            if (it == cells.end()) continue;
            for (uint32_t tid : it->second) {
              if (stamp[tid] == cur_stamp) continue;
              stamp[tid] = cur_stamp;
              const auto& tr = tris[tid];
              const auto r = closest_point_on_tri(p, tr.a, tr.b, tr.c);
              if (r.dist2 < best_d2) { best_d2 = r.dist2; best_tid = tid; best_res = r; any = true; }
            }
          }
      if (any && ring >= 1 && best_d2 < cell_size * cell_size * static_cast<float>(ring * ring) * 0.85f) break;
    }
    if (!any) return false;
    const auto& tr = tris[best_tid];
    const float dist = std::sqrt(std::max(0.0f, best_d2));
    const bool interior = (best_res.u > 1e-4f && best_res.v > 1e-4f && best_res.w > 1e-4f);
    const V3 n_surf = interior ? tr.fn : norm3(tr.na * best_res.u + tr.nb * best_res.v + tr.nc * best_res.w);
    out = {true, dist, (dot3(p - best_res.point, n_surf) >= 0.0f) ? dist : (-dist), best_res.point, n_surf, best_tid};
    return true;
  }
};

struct MeshMetrics { V3 centroid{}; float volume_m3 = 0.0f, signed_vol_m3 = 0.0f; size_t finite_verts = 0u, non_finite_verts = 0u; };

MeshMetrics compute_mesh_metrics(const ProceduralBoneMesh& pt, bool skip_ureter = false) noexcept {
  MeshMetrics m{};
  const size_t nv = pt.positions.size() / 3u;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  for (size_t i = 0u; i < nv; ++i) {
    if (skip_ureter && is_ureter_or_urethra(pt, i)) continue;
    const V3 p = read_v3(pt, i);
    if (!is_fin(p)) { ++m.non_finite_verts; continue; }
    cx += static_cast<double>(p.x); cy += static_cast<double>(p.y); cz += static_cast<double>(p.z); ++m.finite_verts;
  }
  if (m.finite_verts == 0u) return m;
  const double inv_n = 1.0 / static_cast<double>(m.finite_verts);
  m.centroid = {static_cast<float>(cx * inv_n), static_cast<float>(cy * inv_n), static_cast<float>(cz * inv_n)};
  double v6 = 0.0;
  for (size_t t = 0u; t + 2u < pt.indices.size(); t += 3u) {
    const uint32_t ia = pt.indices[t], ib = pt.indices[t + 1u], ic = pt.indices[t + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    if (skip_ureter && (is_ureter_or_urethra(pt, ia) || is_ureter_or_urethra(pt, ib) || is_ureter_or_urethra(pt, ic))) continue;
    const V3 a = read_v3(pt, ia) - m.centroid, b = read_v3(pt, ib) - m.centroid, c = read_v3(pt, ic) - m.centroid;
    if (is_fin(a) && is_fin(b) && is_fin(c)) v6 += static_cast<double>(dot3(a, cross3(b, c)));
  }
  m.signed_vol_m3 = static_cast<float>(v6 / 6.0);
  m.volume_m3 = static_cast<float>(std::fabs(v6 / 6.0));
  return m;
}

void compute_smooth_normals(const ProceduralBoneMesh& pt, std::vector<V3>& nrm) {
  const size_t nv = pt.positions.size() / 3u;
  nrm.assign(nv, {0.0f, 0.0f, 0.0f});
  if (nv < 3u || pt.indices.size() < 3u) return;
  for (size_t t = 0u; t + 2u < pt.indices.size(); t += 3u) {
    const uint32_t ia = pt.indices[t], ib = pt.indices[t + 1u], ic = pt.indices[t + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const V3 a = read_v3(pt, ia), b = read_v3(pt, ib), c = read_v3(pt, ic);
    if (!is_fin(a) || !is_fin(b) || !is_fin(c)) continue;
    const V3 fn = cross3(b - a, c - a);
    nrm[ia] = nrm[ia] + fn; nrm[ib] = nrm[ib] + fn; nrm[ic] = nrm[ic] + fn;
  }
  for (size_t i = 0u; i < nv; ++i) nrm[i] = norm3(nrm[i]);
}

void write_smooth_normals(ProceduralBoneMesh& pt) {
  std::vector<V3> nrm; compute_smooth_normals(pt, nrm);
  if (nrm.empty()) return;
  pt.normals.resize(nrm.size() * 3u);
  for (size_t i = 0u; i < nrm.size(); ++i) { pt.normals[i * 3u] = nrm[i].x; pt.normals[i * 3u + 1u] = nrm[i].y; pt.normals[i * 3u + 2u] = nrm[i].z; }
}

void build_adjacency(const ProceduralBoneMesh& pt, std::vector<std::vector<uint32_t>>& adj) {
  const size_t nv = pt.positions.size() / 3u;
  adj.assign(nv, {});
  for (size_t t = 0u; t + 2u < pt.indices.size(); t += 3u) {
    const uint32_t a = pt.indices[t], b = pt.indices[t + 1u], c = pt.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].push_back(b); adj[a].push_back(c); adj[b].push_back(a); adj[b].push_back(c); adj[c].push_back(a); adj[c].push_back(b);
  }
}

void harmonic_fair(std::vector<V3>& delta, const std::vector<uint8_t>& pinned, const std::vector<std::vector<uint32_t>>& adj, int passes) {
  if (adj.empty() || passes <= 0 || delta.size() != adj.size()) return;
  std::vector<V3> nxt(delta.size());
  for (int p = 0; p < passes; ++p) {
    for (size_t i = 0u; i < delta.size(); ++i) {
      if (adj[i].empty()) { nxt[i] = delta[i]; continue; }
      V3 avg = delta[i];
      for (uint32_t nb : adj[i]) avg = avg + delta[nb];
      avg = avg * (1.0f / static_cast<float>(adj[i].size() + 1u));
      nxt[i] = (i < pinned.size() && pinned[i] != 0u) ? ((len2_3(avg) > len2_3(delta[i])) ? avg : (delta[i] * 0.85f + avg * 0.15f))
                                                      : (delta[i] * 0.35f + avg * 0.65f);
    }
    delta.swap(nxt);
  }
}

struct OrganState {
  size_t part_idx = 0u, nv = 0u;
  PartSpec spec{};
  std::vector<V3> start_pos, start_normals, normals;
  std::vector<std::vector<uint32_t>> adj;
  std::vector<float> contact_mask;
  V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f}, centroid_start{}, centroid_cur{}, prior_disp{};
  float vol_orig_m3 = 0.0f, radius_m = 0.05f;
  TriGrid grid;
  bool grid_dirty = true, modified = false;
};

void refresh_organ(OrganState& org, const ProceduralBoneMesh& pt) {
  org.bmin = {1e9f, 1e9f, 1e9f}; org.bmax = {-1e9f, -1e9f, -1e9f};
  double cx = 0.0, cy = 0.0, cz = 0.0; size_t cnt = 0u;
  const bool su = org.spec.has(kFUreter);
  for (size_t i = 0u; i < org.nv; ++i) {
    if (su && is_ureter_or_urethra(pt, i)) continue;
    const V3 p = read_v3(pt, i);
    if (!is_fin(p)) continue;
    expand_box(org.bmin, org.bmax, p);
    cx += static_cast<double>(p.x); cy += static_cast<double>(p.y); cz += static_cast<double>(p.z); ++cnt;
  }
  if (cnt > 0u) {
    const double inv = 1.0 / static_cast<double>(cnt);
    org.centroid_cur = {static_cast<float>(cx * inv), static_cast<float>(cy * inv), static_cast<float>(cz * inv)};
    org.radius_m = std::max(0.01f, len3(org.bmax - org.bmin) * 0.5f);
  }
  compute_smooth_normals(pt, org.normals);
  org.grid_dirty = true;
}

void ensure_grid(OrganState& org, const ProceduralBoneMesh& pt, float max_r) {
  if (!org.grid_dirty) return;
  org.grid.clear(std::clamp(std::max(len3(org.bmax - org.bmin) * 0.08f, max_r * 0.52f), 0.008f, 0.022f));
  org.grid.add_mesh(pt, &org.normals, org.spec.has(kFUreter));
  org.grid.finalize();
  org.grid_dirty = false;
}

bool compute_contact_push(const GridHit& hit, const V3& vn, const V3& sep_hint, float min_gap_m, V3& out_dir, float& out_pen) noexcept {
  if (!hit.found || hit.signed_dist >= min_gap_m) return false;
  if (hit.signed_dist < 0.0f && dot3(hit.normal, vn) > 0.35f) {
    out_dir = (len2_3(sep_hint) > 1e-6f && dot3(hit.normal, sep_hint) < -0.25f) ? sep_hint : norm3(vn * (-1.0f));
    out_pen = min_gap_m + hit.dist;
    return true;
  }
  out_dir = hit.normal; out_pen = min_gap_m - hit.signed_dist;
  return out_pen > 0.0f;
}

struct VertexContact { size_t vi = 0u; V3 dir{}; float pen = 0.0f; };
struct DirectedContacts { V3 push_sum{}; float max_pen = 0.0f; size_t count = 0u, left_cnt = 0u, right_cnt = 0u; std::vector<VertexContact> items; };

DirectedContacts collect_contacts(OrganState& src, const ProceduralBoneMesh& src_pt, OrganState& dst,
                                  const V3& o0, const V3& o1, const V3& sep_hint, float min_gap_m, float search_r, bool record) {
  DirectedContacts res{};
  const bool su = src.spec.has(kFUreter);
  for (size_t i = 0u; i < src.nv; ++i) {
    if (su && is_ureter_or_urethra(src_pt, i)) continue;
    const V3 p = read_v3(src_pt, i); GridHit h{};
    if (!is_fin(p) || !in_box(p, o0, o1) || !dst.grid.query_within(p, search_r, h)) continue;
    if (!record) { if (h.signed_dist < min_gap_m - 0.00005f) ++res.count; continue; }
    V3 dir{}; float pen = 0.0f;
    if (!compute_contact_push(h, src.normals[i], sep_hint, min_gap_m, dir, pen)) continue;
    res.push_sum = res.push_sum + dir * pen; res.max_pen = std::max(res.max_pen, pen); ++res.count;
    if (p.x < 0.0f) ++res.right_cnt; else ++res.left_cnt;
    res.items.push_back({i, dir, pen});
    const float mv = std::clamp(pen / std::max(min_gap_m, 0.002f), 0.35f, 1.0f);
    src.contact_mask[i] = std::max(src.contact_mask[i], mv);
    const auto& tr = dst.grid.tris[h.tri_idx];
    for (uint32_t vi : {tr.ia, tr.ib, tr.ic}) if (vi < dst.contact_mask.size()) dst.contact_mask[vi] = std::max(dst.contact_mask[vi], mv);
  }
  return res;
}

struct ContactCounts { size_t organ_organ = 0u, organ_bone = 0u; };

ContactCounts audit_contacts(ProceduralSkeleton& skel, std::vector<OrganState>& organs, TriGrid& bone_grid,
                             float min_org_m, float min_bone_m, size_t* pairs_out = nullptr) {
  ContactCounts cnt{};
  const float org_r = std::clamp(std::max(min_org_m * 4.0f, 0.030f), 0.018f, 0.045f);
  const float bone_r = std::clamp(std::max(min_bone_m * 4.0f, 0.020f), 0.014f, 0.035f);
  size_t pairs = 0u;
  for (size_t a = 0u; a < organs.size(); ++a) {
    const auto& pa = skel.parts[organs[a].part_idx]; const bool su_a = organs[a].spec.has(kFUreter);
    if (!bone_grid.tris.empty() && !organs[a].spec.has(kFNoBone) &&
        aabbs_overlap(organs[a].bmin, organs[a].bmax, bone_grid.bmin, bone_grid.bmax, min_bone_m)) {
      for (size_t i = 0u; i < organs[a].nv; ++i) {
        if (su_a && is_ureter_or_urethra(pa, i)) continue;
        const V3 p = read_v3(pa, i); GridHit h{};
        if (is_fin(p) && bone_grid.query_within(p, bone_r, h) && h.signed_dist < min_bone_m - 0.00005f) ++cnt.organ_bone;
      }
    }
    for (size_t b = a + 1u; b < organs.size(); ++b) {
      if (groups_exempt(organs[a].spec.group, organs[b].spec.group)) continue;
      ++pairs;
      if (!aabbs_overlap(organs[a].bmin, organs[a].bmax, organs[b].bmin, organs[b].bmax, min_org_m)) continue;
      const auto& pb = skel.parts[organs[b].part_idx];
      ensure_grid(organs[a], pa, org_r); ensure_grid(organs[b], pb, org_r);
      V3 o0{}, o1{}; overlap_box(organs[a].bmin, organs[a].bmax, organs[b].bmin, organs[b].bmax, min_org_m, o0, o1);
      cnt.organ_organ += collect_contacts(organs[a], pa, organs[b], o0, o1, {}, min_org_m, org_r, false).count;
      cnt.organ_organ += collect_contacts(organs[b], pb, organs[a], o0, o1, {}, min_org_m, org_r, false).count;
    }
  }
  if (pairs_out != nullptr) *pairs_out = pairs;
  return cnt;
}

void apply_displacements(OrganState& org, ProceduralBoneMesh& pt, const std::vector<V3>& delta, TriGrid* skin_grid, float skin_guard_m) {
  bool moved = false;
  for (size_t i = 0u; i < org.nv; ++i) {
    if (len2_3(delta[i]) < 1e-12f) continue;
    const V3 cur = read_v3(pt, i);
    if (!is_fin(cur)) continue;
    V3 cand = cur + delta[i];
    if (skin_grid != nullptr && !skin_grid->tris.empty()) {
      GridHit sh{};
      if (skin_grid->query_within(cand, skin_guard_m + 0.006f, sh) && sh.signed_dist + skin_guard_m > 0.0f) {
        const float op = dot3(delta[i], sh.normal);
        if (op > 0.0f) cand = cand - sh.normal * std::min(op, sh.signed_dist + skin_guard_m);
        org.contact_mask[i] = 1.0f;
      }
    }
    if (is_fin(cand)) { write_v3(pt, i, cand); moved = true; }
  }
  if (moved) { org.modified = true; refresh_organ(org, pt); }
}

bool resolve_bone_clearance(ProceduralSkeleton& skel, std::vector<OrganState>& organs, TriGrid& bone_grid,
                            TriGrid* skin_grid, float min_bone_m, float skin_guard_m, float max_step_m, bool allow_rigid) {
  if (bone_grid.tris.empty()) return false;
  const float search_r = std::clamp(std::max(min_bone_m * 4.0f, 0.020f), 0.014f, 0.035f);
  struct BoneAcc { V3 sl{}, sr{}; float ml = 0.0f, mr = 0.0f; size_t cl = 0u, cr = 0u; };
  bool any_moved = false;

  for (auto& org : organs) {
    if (org.spec.has(kFNoBone) || org.spec.inv_mass <= 0.0f || !aabbs_overlap(org.bmin, org.bmax, bone_grid.bmin, bone_grid.bmax, min_bone_m)) continue;
    auto& pt = skel.parts[org.part_idx];
    const bool su = org.spec.has(kFUreter), bilat = org.spec.has(kFBilat);
    auto gather = [&](std::vector<V3>& d, std::vector<uint8_t>& pin, float gain, BoneAcc& acc) {
      d.assign(org.nv, {0.0f, 0.0f, 0.0f}); pin.assign(org.nv, 0u); acc = {};
      bool any = false;
      for (size_t i = 0u; i < org.nv; ++i) {
        if (su && is_ureter_or_urethra(pt, i)) continue;
        const V3 p = read_v3(pt, i); GridHit h{}; V3 dir{}; float pen = 0.0f;
        if (!is_fin(p) || !bone_grid.query_within(p, search_r, h) || !compute_contact_push(h, org.normals[i], norm3(org.centroid_cur - p), min_bone_m, dir, pen)) continue;
        d[i] = dir * std::min(pen * gain, max_step_m); pin[i] = 1u; org.contact_mask[i] = 1.0f; any = true;
        if (bilat && p.x < 0.0f) { acc.sr = acc.sr + dir * pen; acc.mr = std::max(acc.mr, pen); ++acc.cr; }
        else { acc.sl = acc.sl + dir * pen; acc.ml = std::max(acc.ml, pen); ++acc.cl; }
      }
      return any;
    };
    std::vector<V3> delta, guard; std::vector<uint8_t> pinned, gpin; BoneAcc acc{}, gacc{};
    if (!gather(delta, pinned, 1.04f, acc)) continue;
    any_moved = true;
    if (allow_rigid) {
      auto add_rigid = [&](const V3& sv, float mp, size_t cnt, int side) {
        if (cnt == 0u || mp <= 1e-5f) return;
        const V3 mean = sv * (1.0f / static_cast<float>(cnt)); const float mlen = len3(mean);
        const float mag = (mlen > 1e-5f) ? std::min(mp * (0.45f * std::clamp(mlen / mp, 0.0f, 1.0f)), max_step_m * 0.75f) : 0.0f;
        if (mag <= 1e-5f) return;
        const V3 rsh = mean * (mag / mlen);
        for (size_t i = 0u; i < org.nv; ++i) {
          if (su && is_ureter_or_urethra(pt, i)) continue;
          const float px = pt.positions[i * 3u];
          if ((side > 0 && px < 0.0f) || (side < 0 && px >= 0.0f)) continue;
          if (pinned[i] == 0u || (dot3(delta[i], rsh) > 0.0f && len2_3(delta[i]) < len2_3(rsh))) delta[i] = rsh;
        }
      };
      if (bilat) { add_rigid(acc.sl, acc.ml, acc.cl, +1); add_rigid(acc.sr, acc.mr, acc.cr, -1); }
      else { add_rigid(acc.sl, acc.ml, acc.cl, 0); }
    }
    harmonic_fair(delta, pinned, org.adj, 3);
    apply_displacements(org, pt, delta, skin_grid, skin_guard_m);
    if (gather(guard, gpin, 1.02f, gacc)) apply_displacements(org, pt, guard, skin_grid, skin_guard_m);
  }
  return any_moved;
}

void preserve_organ_volumes(ProceduralSkeleton& skel, std::vector<OrganState>& organs, TriGrid& bone_grid,
                            TriGrid* skin_grid, const VisceralPackingOptions& opt,
                            float min_org_m, float min_bone_m, float skin_guard_m, float h_scale) {
  if (!opt.preserve_organ_volume) return;
  const float bone_r = std::clamp(std::max(min_bone_m * 3.0f, 0.016f), 0.012f, 0.030f);
  const float org_r = std::clamp(std::max(min_org_m * 3.0f, 0.016f), 0.012f, 0.030f);
  const float trig_frac = std::min(0.985f, 1.0f - std::clamp(opt.max_volume_drift_01, 0.005f, 0.50f) * 0.15f);

  for (size_t oi = 0u; oi < organs.size(); ++oi) {
    auto& org = organs[oi]; auto& pt = skel.parts[org.part_idx];
    if (!org.spec.has(kFVol) || org.vol_orig_m3 <= 1e-6f || org.nv < 4u || pt.indices.size() < 12u) continue;
    const bool su = org.spec.has(kFUreter);
    std::vector<float> free_w(org.nv, 1.0f);
    for (size_t i = 0u; i < org.nv; ++i) {
      if (su && is_ureter_or_urethra(pt, i)) { free_w[i] = 0.0f; continue; }
      free_w[i] = std::clamp(1.0f - org.contact_mask[i], 0.0f, 1.0f);
      if (free_w[i] > 0.0f && skin_grid != nullptr && !skin_grid->tris.empty()) {
        GridHit sh{};
        if (skin_grid->query_within(read_v3(pt, i), skin_guard_m + 0.004f, sh) && sh.signed_dist > -(skin_guard_m + 0.002f)) free_w[i] = 0.0f;
      }
    }
    if (!org.adj.empty()) {
      std::vector<float> nxt(org.nv, 0.0f);
      for (int sp = 0; sp < 2; ++sp) {
        for (size_t i = 0u; i < org.nv; ++i) {
          if (free_w[i] <= 0.0f || org.adj[i].empty()) { nxt[i] = 0.0f; continue; }
          float s = free_w[i]; for (uint32_t nb : org.adj[i]) s += free_w[nb];
          nxt[i] = std::min(free_w[i], s / static_cast<float>(org.adj[i].size() + 1u));
        }
        free_w.swap(nxt);
      }
    }
    const float max_step_m = std::min(0.012f * h_scale, org.radius_m * 0.14f);
    for (int it = 0; it < 2; ++it) {
      const MeshMetrics cur_m = compute_mesh_metrics(pt, su);
      if (cur_m.volume_m3 >= org.vol_orig_m3 * trig_frac) break;
      const float vol_sign = (cur_m.signed_vol_m3 >= 0.0f) ? 1.0f : -1.0f;
      std::vector<float> v_area(org.nv, 0.0f);
      for (size_t t = 0u; t + 2u < pt.indices.size(); t += 3u) {
        const uint32_t ia = pt.indices[t], ib = pt.indices[t + 1u], ic = pt.indices[t + 2u];
        if (ia >= org.nv || ib >= org.nv || ic >= org.nv) continue;
        if (su && (is_ureter_or_urethra(pt, ia) || is_ureter_or_urethra(pt, ib) || is_ureter_or_urethra(pt, ic))) continue;
        const float third = len3(cross3(read_v3(pt, ib) - read_v3(pt, ia), read_v3(pt, ic) - read_v3(pt, ia))) / 6.0f;
        v_area[ia] += third; v_area[ib] += third; v_area[ic] += third;
      }
      double free_area = 0.0;
      for (size_t i = 0u; i < org.nv; ++i) free_area += static_cast<double>(v_area[i] * free_w[i]);
      if (free_area < 1e-6) break;
      const float step_m = std::clamp(static_cast<float>(static_cast<double>(org.vol_orig_m3 - cur_m.volume_m3) / free_area) * 0.85f, 0.0f, max_step_m);
      if (step_m < 1e-5f) break;
      std::vector<size_t> near_nb;
      for (size_t oj = 0u; oj < organs.size(); ++oj) {
        if (oj == oi || groups_exempt(org.spec.group, organs[oj].spec.group) ||
            !aabbs_overlap(org.bmin, org.bmax, organs[oj].bmin, organs[oj].bmax, min_org_m + step_m * 2.0f)) continue;
        ensure_grid(organs[oj], skel.parts[organs[oj].part_idx], org_r); near_nb.push_back(oj);
      }
      std::vector<V3> delta(org.nv, {0.0f, 0.0f, 0.0f}); std::vector<uint8_t> no_pin(org.nv, 0u);
      for (size_t i = 0u; i < org.nv; ++i) {
        if (free_w[i] <= 1e-3f) continue;
        const V3 p = read_v3(pt, i);
        if (!is_fin(p)) continue;
        const V3 dir = org.normals[i] * vol_sign;
        float allow = step_m * free_w[i];
        if (!org.spec.has(kFNoBone) && !bone_grid.tris.empty()) {
          GridHit bh{};
          if (bone_grid.query_within(p + dir * allow, bone_r, bh) && bh.signed_dist < min_bone_m * 1.15f)
            allow = std::max(0.0f, allow + bh.signed_dist - min_bone_m * 1.15f);
        }
        for (size_t oj : near_nb) {
          if (allow <= 1e-5f) break;
          GridHit oh{};
          if (organs[oj].grid.query_within(p + dir * allow, org_r, oh) && oh.signed_dist < min_org_m * 1.25f)
            allow = std::max(0.0f, allow + oh.signed_dist - min_org_m * 1.25f);
        }
        if (allow > 1e-5f) delta[i] = dir * allow;
      }
      harmonic_fair(delta, no_pin, org.adj, 1);
      for (size_t i = 0u; i < org.nv; ++i) delta[i] = delta[i] * free_w[i];
      apply_displacements(org, pt, delta, skin_grid, skin_guard_m);
    }
  }
}

struct AnchorSample { V3 pos_before{}, norm_before{}, disp{}; };
struct HilumAnchor { OrganGroup group = OrganGroup::None; float radius_m = 0.05f; V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f}; std::vector<AnchorSample> samples; };

std::vector<HilumAnchor> build_hilum_anchors(const ProceduralSkeleton& skel, const std::vector<OrganState>& organs) {
  std::vector<HilumAnchor> anchors;
  anchors.reserve(organs.size());
  for (const auto& org : organs) {
    const auto& pt = skel.parts[org.part_idx];
    const bool su = org.spec.has(kFUreter), bilat = org.spec.has(kFBilat);
    const V3 global_disp = org.prior_disp + (org.centroid_cur - org.centroid_start);
    float peak_d = len3(global_disp);
    for (size_t i = 0u; i < org.nv; ++i) {
      if (su && is_ureter_or_urethra(pt, i)) continue;
      const V3 pc = read_v3(pt, i);
      if (is_fin(pc) && is_fin(org.start_pos[i])) peak_d = std::max(peak_d, len3(org.prior_disp + (pc - org.start_pos[i])));
    }
    if (peak_d < 0.00005f) continue;
    HilumAnchor anc{}; anc.group = org.spec.group; anc.radius_m = org.radius_m;
    const size_t stride = std::max<size_t>(1u, org.nv / 224u);
    anc.samples.reserve(std::min<size_t>(org.nv, 256u));
    for (size_t i = 0u; i < org.nv; i += stride) {
      if (su && is_ureter_or_urethra(pt, i)) continue;
      const V3 pc = read_v3(pt, i);
      if (!is_fin(pc) || !is_fin(org.start_pos[i])) continue;
      const V3 pb = org.start_pos[i] - org.prior_disp;
      const V3 nb = (i < org.start_normals.size()) ? org.start_normals[i] : V3{0.0f, 1.0f, 0.0f};
      const V3 vd = pc - pb;
      anc.samples.push_back({pb, nb, bilat ? vd : (global_disp * 0.35f + vd * 0.65f)});
      expand_box(anc.bmin, anc.bmax, pb);
    }
    if (!anc.samples.empty()) anchors.push_back(std::move(anc));
  }
  return anchors;
}

inline float wendland_c2(float t) noexcept { const float tc = std::clamp(t, 0.0f, 1.0f), u = 1.0f - tc, u2 = u * u; return (u2 * u2) * (4.0f * tc + 1.0f); }

void retarget_hilum_conduits(ProceduralSkeleton& skel, const std::vector<HilumAnchor>& anchors,
                             const VisceralPackingOptions& opt, float h_scale, VisceralPackingReport& rep) {
  if (anchors.empty()) return;
  const float r_cap = std::max(0.002f, opt.hilum_capture_radius_mm * 0.001f * h_scale);
  const float r_fall = std::max(r_cap + 0.005f, opt.hilum_falloff_radius_mm * 0.001f * h_scale);
  const float inv_span = 1.0f / (r_fall - r_cap);

  for (auto& pt : skel.parts) {
    if (pt.positions.empty()) continue;
    const PartSpec spec = classify_part(pt);
    const bool is_ureter_sub = (spec.role == PackingRole::VisceralSolid && spec.has(kFUreter));
    const bool is_conduit = (spec.role == PackingRole::VascularConduit) || is_ureter_sub;
    const bool is_nested = (spec.role == PackingRole::NestedFollow);
    if ((!is_conduit && !is_nested) || (is_conduit && !opt.retarget_vascular_hila)) continue;
    const OrganGroup eff_grp = is_ureter_sub ? OrganGroup::UrinaryConduit : spec.group;
    std::vector<size_t> active_anc;
    for (size_t ai = 0u; ai < anchors.size(); ++ai) {
      if (is_nested ? nested_accepts(spec.group, anchors[ai].group) : conduit_accepts(eff_grp, anchors[ai].group)) active_anc.push_back(ai);
    }
    if (active_anc.empty()) continue;

    const size_t nv = pt.positions.size() / 3u;
    std::vector<V3> delta(nv, {0.0f, 0.0f, 0.0f}); std::vector<uint8_t> locked(nv, 0u);
    bool any_moved = false;
    for (size_t i = 0u; i < nv; ++i) {
      if (is_ureter_sub && !is_pure_ureter(pt, i)) continue;
      const V3 p = read_v3(pt, i);
      if (!is_fin(p)) continue;
      double one_minus_prod = 1.0; V3 w_disp{0.0f, 0.0f, 0.0f}; float w_sum = 0.0f; bool hlock = false;
      for (size_t ai : active_anc) {
        const auto& anc = anchors[ai];
        if (!in_box(p, anc.bmin - V3{r_fall, r_fall, r_fall}, anc.bmax + V3{r_fall, r_fall, r_fall})) continue;
        const float max_s = std::max(r_fall, anc.radius_m * 1.15f);
        float best_d2 = max_s * max_s; size_t best_si = anc.samples.size();
        for (size_t si = 0u; si < anc.samples.size(); ++si) {
          const float d2 = len2_3(p - anc.samples[si].pos_before);
          if (d2 < best_d2) { best_d2 = d2; best_si = si; }
        }
        if (best_si >= anc.samples.size()) continue;
        const auto& smp = anc.samples[best_si];
        float dist = std::sqrt(std::max(0.0f, best_d2));
        if (in_box(p, anc.bmin, anc.bmax) && dot3(p - smp.pos_before, smp.norm_before) <= 0.0f) dist = 0.0f;
        if (dist >= r_fall) continue;
        const float t = (dist <= r_cap) ? 0.0f : ((dist - r_cap) * inv_span);
        const float phi = is_nested ? wendland_c2(t * 0.65f) : wendland_c2(t);
        if (phi <= 1e-5f) continue;
        if (dist <= r_cap) hlock = true;
        one_minus_prod *= static_cast<double>(1.0f - std::clamp(phi, 0.0f, 1.0f));
        const float w_id = phi / std::max(0.005f, dist);
        w_disp = w_disp + smp.disp * w_id; w_sum += w_id;
      }
      if (w_sum > 1e-7f) {
        delta[i] = w_disp * (std::clamp(static_cast<float>(1.0 - one_minus_prod), 0.0f, 1.0f) / w_sum);
        if (hlock) locked[i] = 1u;
        if (len2_3(delta[i]) > 4e-10f) any_moved = true;
      }
    }
    if (!any_moved) continue;
    if (pt.indices.size() >= 3u) { std::vector<std::vector<uint32_t>> adj; build_adjacency(pt, adj); harmonic_fair(delta, locked, adj, 2); }
    size_t moved_cnt = 0u; float max_mm = 0.0f;
    for (size_t i = 0u; i < nv; ++i) {
      if (is_ureter_sub && !is_pure_ureter(pt, i)) continue;
      const float d_mm = len3(delta[i]) * 1000.0f;
      if (d_mm <= 0.02f) continue;
      const V3 np = read_v3(pt, i) + delta[i];
      if (!is_fin(np)) continue;
      write_v3(pt, i, np); ++moved_cnt; max_mm = std::max(max_mm, d_mm);
    }
    if (moved_cnt > 0u) {
      if (opt.recompute_normals && pt.indices.size() >= 3u) write_smooth_normals(pt);
      if (is_conduit) { ++rep.vascular_parts_retargeted; rep.vascular_verts_retargeted += moved_cnt; rep.max_hilum_follow_mm = std::max(rep.max_hilum_follow_mm, max_mm); }
    }
  }
}

}  // namespace

std::vector<OrganShiftRecord> snapshot_visceral_organ_states(const ProceduralSkeleton& skel) {
  std::vector<OrganShiftRecord> out;
  for (const auto& pt : skel.parts) {
    if (pt.positions.empty()) continue;
    const PartSpec spec = classify_part(pt);
    if (spec.role != PackingRole::VisceralSolid) continue;
    const MeshMetrics m = compute_mesh_metrics(pt, spec.has(kFUreter));
    if (m.finite_verts == 0u) continue;
    const auto c = to_arr(m.centroid);
    out.push_back({pt.name, c, c, {0.0f, 0.0f, 0.0f}, m.volume_m3, m.volume_m3});
  }
  return out;
}

VisceralPackingReport solve_visceral_inter_organ_packing(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const std::vector<OrganShiftRecord>& prior_shifts,
    const VisceralPackingOptions& opt) {
  VisceralPackingReport rep{};
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const float min_org_m = std::max(0.0f, opt.min_organ_gap_mm) * 0.001f * h_scale;
  const float min_bone_m = std::max(0.0f, opt.min_bone_gap_mm) * 0.001f * h_scale;
  const float skin_guard_m = 0.008f * h_scale;

  std::unordered_map<std::string_view, const OrganShiftRecord*> prior_map;
  prior_map.reserve(prior_shifts.size());
  for (const auto& ps : prior_shifts) prior_map[ps.name] = &ps;

  std::vector<OrganState> organs;
  V3 visc_min{1e9f, 1e9f, 1e9f}, visc_max{-1e9f, -1e9f, -1e9f};
  for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (pt.positions.empty()) continue;
    const PartSpec spec = classify_part(pt);
    if (spec.role != PackingRole::VisceralSolid) continue;
    OrganState org{}; org.part_idx = pi; org.spec = spec; org.nv = pt.positions.size() / 3u;
    org.start_pos.resize(org.nv); org.contact_mask.assign(org.nv, 0.0f);
    for (size_t i = 0u; i < org.nv; ++i) org.start_pos[i] = read_v3(pt, i);
    const MeshMetrics m = compute_mesh_metrics(pt, spec.has(kFUreter));
    rep.non_finite_verts += m.non_finite_verts;
    if (m.finite_verts == 0u) continue;
    org.centroid_start = m.centroid; org.centroid_cur = m.centroid; org.vol_orig_m3 = m.volume_m3;
    if (const auto it = prior_map.find(pt.name); it != prior_map.end()) {
      const auto& ps = *(it->second);
      const V3 cb = from_arr(ps.centroid_before), ca = from_arr(ps.centroid_after), dm = from_arr(ps.delta_m), d_cur = org.centroid_start - cb;
      const bool dm_only = (len3(cb) < 1e-7f && len3(ca) < 1e-7f && ps.volume_before_m3 <= 1e-7f);
      if (len3(dm) > 1e-7f && (dm_only || len3(d_cur) <= 1e-6f)) org.prior_disp = dm;
      else org.prior_disp = d_cur;
      if (ps.volume_before_m3 > 1e-6f) org.vol_orig_m3 = ps.volume_before_m3;
    }
    if (pt.indices.size() >= 3u) build_adjacency(pt, org.adj);
    refresh_organ(org, pt);
    org.start_normals = org.normals;
    expand_box(visc_min, visc_max, org.bmin); expand_box(visc_min, visc_max, org.bmax);
    organs.push_back(std::move(org));
  }

  rep.organs_processed = organs.size();
  if (organs.empty()) { rep.valid = (rep.non_finite_verts == 0u); return rep; }

  // Build read-only rigid cavity-bone grid (and optional torso skin safety guard)
  const V3 clip_min = visc_min - V3{0.055f, 0.055f, 0.055f}, clip_max = visc_max + V3{0.055f, 0.055f, 0.055f};
  TriGrid bone_grid, skin_grid;
  bone_grid.clear(0.012f); skin_grid.clear(0.018f);
  for (const auto& pt : skel.parts) {
    if (pt.positions.empty() || pt.indices.size() < 3u) continue;
    if (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_HeadFace") skin_grid.add_mesh(pt, nullptr, false, &clip_min, &clip_max);
    else if (classify_part(pt).role == PackingRole::RigidBone) bone_grid.add_mesh(pt, nullptr, false, &clip_min, &clip_max);
  }
  bone_grid.finalize(); skin_grid.finalize();
  TriGrid* skin_ptr = skin_grid.tris.empty() ? nullptr : &skin_grid;

  const ContactCounts before_cnt = audit_contacts(skel, organs, bone_grid, min_org_m, min_bone_m, &rep.organ_pairs_tested);
  rep.organ_organ_contacts_before = before_cnt.organ_organ;
  rep.organ_bone_contacts_before = before_cnt.organ_bone;

  // Coupled multi-organ & organ-to-bone PBD relaxation iterations
  const int iters = std::clamp(opt.pbd_iterations, 0, 16);
  const float org_r = std::clamp(std::max(min_org_m * 4.0f, 0.030f), 0.018f, 0.045f);
  const float max_rigid = 0.014f * h_scale, max_local = 0.010f * h_scale;

  for (int it = 0; it < iters; ++it) {
    bool any_pair = false;
    std::vector<V3> rigid_l(organs.size(), {0.0f, 0.0f, 0.0f}), rigid_r(organs.size(), {0.0f, 0.0f, 0.0f});
    std::vector<std::vector<V3>> local_d(organs.size());
    std::vector<std::vector<uint8_t>> local_pin(organs.size());
    for (size_t k = 0u; k < organs.size(); ++k) { local_d[k].assign(organs[k].nv, {0.0f, 0.0f, 0.0f}); local_pin[k].assign(organs[k].nv, 0u); }

    for (size_t a = 0u; a < organs.size(); ++a) {
      for (size_t b = a + 1u; b < organs.size(); ++b) {
        if (groups_exempt(organs[a].spec.group, organs[b].spec.group) ||
            !aabbs_overlap(organs[a].bmin, organs[a].bmax, organs[b].bmin, organs[b].bmax, min_org_m)) continue;
        const float wa = organs[a].spec.inv_mass, wb = organs[b].spec.inv_mass, wsum = wa + wb;
        if (wsum <= 1e-6f) continue;
        const float share_a = wa / wsum, share_b = wb / wsum;
        const auto& pa = skel.parts[organs[a].part_idx]; const auto& pb = skel.parts[organs[b].part_idx];
        ensure_grid(organs[a], pa, org_r); ensure_grid(organs[b], pb, org_r);
        V3 o0{}, o1{}; overlap_box(organs[a].bmin, organs[a].bmax, organs[b].bmin, organs[b].bmax, min_org_m, o0, o1);
        const V3 sep_ab = norm3(organs[a].centroid_cur - organs[b].centroid_cur);
        const auto ca = collect_contacts(organs[a], pa, organs[b], o0, o1, sep_ab, min_org_m, org_r, true);
        const auto cb = collect_contacts(organs[b], pb, organs[a], o0, o1, sep_ab * (-1.0f), min_org_m, org_r, true);
        const size_t total_c = ca.count + cb.count;
        if (total_c == 0u) continue;
        any_pair = true;

        // (a) Coherent rigid separation impulse weighted by inv_mass ratios
        const float max_pen = std::max(ca.max_pen, cb.max_pen);
        const V3 net_a = (ca.push_sum - cb.push_sum) * (1.0f / static_cast<float>(total_c));
        const float net_len = len3(net_a);
        V3 imp_a{}, imp_b{};
        if (net_len > 1e-5f && max_pen > 1e-5f) {
          const float rmag = std::min(max_pen * (0.72f * std::clamp(net_len / max_pen, 0.0f, 1.0f)), max_rigid);
          const V3 dir_a = net_a * (1.0f / net_len);
          imp_a = dir_a * (rmag * share_a); imp_b = dir_a * (-rmag * share_b);
          if (!organs[a].spec.has(kFBilat) || ca.left_cnt >= ca.right_cnt) rigid_l[a] = rigid_l[a] + imp_a;
          if (!organs[a].spec.has(kFBilat) || ca.right_cnt >= ca.left_cnt) rigid_r[a] = rigid_r[a] + imp_a;
          if (!organs[b].spec.has(kFBilat) || cb.left_cnt >= cb.right_cnt) rigid_l[b] = rigid_l[b] + imp_b;
          if (!organs[b].spec.has(kFBilat) || cb.right_cnt >= cb.left_cnt) rigid_r[b] = rigid_r[b] + imp_b;
        }
        // (b) Smooth C2 local compliance strictly on residual penetration after rigid separation
        auto add_res = [&](size_t idx, const DirectedContacts& dc, const V3& rel_sep, float share) {
          for (const auto& vc : dc.items) {
            const float rp = std::max(0.0f, vc.pen - std::max(0.0f, dot3(rel_sep, vc.dir)));
            if (rp > 1e-5f) { local_d[idx][vc.vi] = local_d[idx][vc.vi] + vc.dir * std::min(rp * share * 0.80f, max_local); local_pin[idx][vc.vi] = 1u; }
          }
        };
        add_res(a, ca, imp_a - imp_b, share_a);
        add_res(b, cb, imp_b - imp_a, share_b);
      }
    }

    if (any_pair) {
      for (size_t k = 0u; k < organs.size(); ++k) {
        auto& org = organs[k]; auto& pt = skel.parts[org.part_idx];
        const float rl = len3(rigid_l[k]), rr = len3(rigid_r[k]);
        const V3 cl_l = (rl > max_rigid) ? (rigid_l[k] * (max_rigid / rl)) : rigid_l[k];
        const V3 cl_r = (rr > max_rigid) ? (rigid_r[k] * (max_rigid / rr)) : rigid_r[k];
        bool has_loc = false;
        for (size_t i = 0u; i < org.nv; ++i) {
          const float dl = len3(local_d[k][i]);
          if (dl > max_local) local_d[k][i] = local_d[k][i] * (max_local / dl);
          if (dl > 1e-6f) has_loc = true;
        }
        if (has_loc) harmonic_fair(local_d[k], local_pin[k], org.adj, 3);
        if (rl > 1e-6f || rr > 1e-6f || has_loc) {
          const bool su = org.spec.has(kFUreter), bilat = org.spec.has(kFBilat);
          std::vector<V3> comb(org.nv, {0.0f, 0.0f, 0.0f});
          for (size_t i = 0u; i < org.nv; ++i) {
            if (su && is_ureter_or_urethra(pt, i)) continue;
            comb[i] = ((bilat && pt.positions[i * 3u] < 0.0f) ? cl_r : cl_l) + local_d[k][i];
          }
          apply_displacements(org, pt, comb, skin_ptr, skin_guard_m);
        }
      }
    }
    const bool any_bone = resolve_bone_clearance(skel, organs, bone_grid, skin_ptr, min_bone_m, skin_guard_m, max_local * 1.4f, it < 3);
    if (!any_pair && !any_bone) break;
  }

  // Signed-volume conservation + final light bone clearance polish
  preserve_organ_volumes(skel, organs, bone_grid, skin_ptr, opt, min_org_m, min_bone_m, skin_guard_m, h_scale);
  if (opt.preserve_organ_volume && !bone_grid.tris.empty()) {
    (void)resolve_bone_clearance(skel, organs, bone_grid, skin_ptr, min_bone_m, skin_guard_m, max_local, false);
  }

  for (auto& org : organs) {
    auto& pt = skel.parts[org.part_idx];
    const bool su = org.spec.has(kFUreter);
    if (org.modified && opt.recompute_normals && pt.indices.size() >= 3u) write_smooth_normals(pt);
    if (org.spec.has(kFVol) && org.vol_orig_m3 > 1e-6f) {
      const MeshMetrics fm = compute_mesh_metrics(pt, su);
      rep.min_volume_retention_01 = std::min(rep.min_volume_retention_01, std::clamp(fm.volume_m3 / org.vol_orig_m3, 0.0f, 1.0f));
    }
    for (size_t i = 0u; i < org.nv; ++i) {
      if (su && is_ureter_or_urethra(pt, i)) continue;
      const V3 p = read_v3(pt, i);
      if (!is_fin(p)) { if (is_fin(org.start_pos[i])) ++rep.non_finite_verts; continue; }
      rep.max_organ_shift_mm = std::max(rep.max_organ_shift_mm, len3(p - org.start_pos[i]) * 1000.0f);
    }
  }

  const ContactCounts after_cnt = audit_contacts(skel, organs, bone_grid, min_org_m, min_bone_m, nullptr);
  rep.organ_organ_contacts_after = after_cnt.organ_organ;
  rep.organ_bone_contacts_after = after_cnt.organ_bone;

  // Smooth C2 Wendland hilum retargeting for supplying conduits & nested sub-organs
  const auto anchors = build_hilum_anchors(skel, organs);
  retarget_hilum_conduits(skel, anchors, opt, h_scale, rep);

  rep.valid = (rep.non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
