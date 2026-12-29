// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Internal math, spatial contact grid, belt/strap compression field, boot-collar stacking,
 * and self-collision helpers shared by `cloth_xpbd_contact.cpp` and `cloth_xpbd_solver.cpp`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "anatomy/clothing/cloth_xpbd_solver.h"

namespace bs::anatomy::cloth_xpbd_detail {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
  const uint32_t lo = std::min(a, b);
  const uint32_t hi = std::max(a, b);
  return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

inline int64_t grid_cell_key(int ix, int iy, int iz) noexcept {
  const int64_t kx = static_cast<int64_t>(ix + 100000);
  const int64_t ky = static_cast<int64_t>(iy + 100000);
  const int64_t kz = static_cast<int64_t>(iz + 100000);
  return ((kx & 0x1FFFFFLL) << 42) | ((ky & 0x1FFFFFLL) << 21) | (kz & 0x1FFFFFLL);
}

inline bool is_cloth_material(uint8_t m) noexcept {
  return m >= static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Cotton) &&
         m <= static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
}

/// Anatomical body-region tag preventing cross-limb contact ejection (e.g., vest armhole vertices
/// ejected +60 mm sideways through the adjacent bicep/sleeve, or left thigh ejected through right thigh!).
/// 0 = Torso/Head, 1 = LeftArm, 2 = RightArm, 3 = LeftLeg, 4 = RightLeg.
inline uint8_t body_region_from_joint(uint8_t jid) noexcept {
  if (jid == 8u || jid == 10u || jid == 12u) return 1u;
  if (jid == 9u || jid == 11u || jid == 13u) return 2u;
  if (jid == 14u || jid == 16u || jid == 18u) return 3u;
  if (jid == 15u || jid == 17u || jid == 19u) return 4u;
  return 0u;
}

inline bool regions_compatible(uint8_t cloth_reg, uint8_t col_reg, float y_norm) noexcept {
  if (cloth_reg == col_reg) return true;
  // Never eject LeftLeg across RightLeg or LeftArm across RightArm
  if ((cloth_reg == 3u && col_reg == 4u) || (cloth_reg == 4u && col_reg == 3u)) return false;
  if ((cloth_reg == 1u && col_reg == 2u) || (cloth_reg == 2u && col_reg == 1u)) return false;
  // Torso shells (sleeveless vests, shirt flanks) must NEVER be ejected outward through arm/sleeve triangles!
  if (cloth_reg == 0u && (col_reg == 1u || col_reg == 2u)) return false;
  // Hanging sleeves below shoulder seam (`y_norm < 1.32`) must NOT be ejected sideways through chest/flank walls
  if ((cloth_reg == 1u || cloth_reg == 2u) && col_reg == 0u && y_norm < 1.32f) return false;
  return true;
}

struct ColliderTri {
  V3 a{};
  V3 b{};
  V3 c{};
  V3 ctr{};         // Triangle centroid for fast sphere lower-bound pruning
  V3 n{};           // Unit outward triangle normal
  uint8_t layer = 0u;   // 0 = Skin, 1 = BaseLayer, 2 = LowerLayer, 3 = OuterLayer
  uint8_t region = 0u;  // 0 = Torso, 1 = L-Arm, 2 = R-Arm, 3 = L-Leg, 4 = R-Leg
  float aabb_r2 = 0.0f;  // Max squared distance from centroid to vertex
};

/// Fast O(1) CSR 3D dense spatial grid for closest-point-on-triangle unilateral barrier + Coulomb friction.
/// Each triangle is inserted into all cells covering its AABB inflated by `query_margin_m`, so every
/// per-vertex query only needs to inspect ONE single cell!
struct ClothContactGrid {
  V3 bmin{};
  V3 bmax{};
  float cell_size = 0.032f;
  float inv_cell = 1.0f / 0.032f;
  float query_margin = 0.020f;
  int nx = 0;
  int ny = 0;
  int nz = 0;
  std::vector<ColliderTri> tris;
  std::vector<uint32_t> cell_offsets;
  std::vector<uint32_t> cell_tris;

  void clear() noexcept;
  void append_mesh(const ProceduralBoneMesh& mesh, uint8_t layer_tag);
  void finalize_grid(float cell_size_m = 0.032f, float query_margin_m = 0.020f);

  /// Evaluates closest-point-on-triangle unilateral normal barrier + smooth Coulomb static/dynamic friction.
  /// Returns true if a penetration was resolved and writes penetration depth (meters) into `out_pen_m`.
  bool resolve_vertex_contact(
      V3& p,
      const V3& p_prev,
      const V3& cloth_n_hint,
      float min_clearance_m,
      float friction_mu,
      float& out_pen_m,
      float static_ratio = 1.35f,
      uint8_t cloth_region = 0u,
      float h_scale = 1.0f) const noexcept;

  /// Solves vertex `p` sequentially against ALL active substrate layers in strict inner-to-outer order
  /// (`Skin -> BaseLayer -> LowerLayer`) with true per-layer thickness-offset air-loft clearance,
  /// smooth Coulomb static/dynamic friction, and anti-tunneling guarantees.
  /// `layer_lofts[0..3]` holds additive air-loft (meters) for Skin(0), Base(1), Lower(2), Footwear(3).
  bool resolve_multilayer_contact(
      V3& p,
      const V3& p_prev,
      const V3& cloth_n_hint,
      float min_clearance_m,
      float cloth_half_thickness_m,
      const std::array<float, 4>& layer_lofts,
      float friction_mu,
      float static_ratio,
      float& out_max_pen_m,
      uint8_t* out_hit_layers = nullptr,
      uint8_t cloth_region = 0u,
      float h_scale = 1.0f) const noexcept;

  /// Measures signed penetration depth (meters, >0 means penetrating inside min_clearance_m) without modifying `p`.
  [[nodiscard]] float measure_penetration_m(
      const V3& p,
      const V3& cloth_n_hint,
      float min_clearance_m,
      uint8_t cloth_region = 0u,
      float h_scale = 1.0f) const noexcept;

  /// Same as `measure_penetration_m`, accounting for per-layer thickness-offset air-lofts.
  [[nodiscard]] float measure_multilayer_penetration_m(
      const V3& p,
      const V3& cloth_n_hint,
      float min_clearance_m,
      float cloth_half_thickness_m,
      const std::array<float, 4>& layer_lofts,
      uint8_t cloth_region = 0u,
      float h_scale = 1.0f) const noexcept;
};

/// Extracted waist-belt ring & chest-strap compression field from live `Clothing_Props`.
struct BeltStrapField {
  static constexpr int kBins = 36;
  bool has_waist_belt = false;
  V3 belt_center{};
  float belt_half_h = 0.024f;
  std::array<float, kBins> belt_radius{};
  std::array<uint8_t, kBins> belt_bin_valid{};

  // Sparse sampled torso/shoulder strap points (crossbody slings, harness straps, stethoscope tubing)
  std::vector<V3> strap_pts;
  std::vector<V3> strap_nrms;

  void extract_from_skeleton(const ProceduralSkeleton& skel, float h_scale);

  /// Applies gentle physical inward compression directly beneath belts/straps (preserving skin clearance!).
  bool apply_to_vertex(
      V3& p,
      const V3& n_hint,
      float h_scale,
      bool is_lower_garment,
      float& out_cinch_pin) const noexcept;
};

/// Extracted live Left/Right boot top collar descriptors from `Clothing_Footwear` for trouser stacking.
struct BootCollarSpec {
  struct SingleBoot {
    bool valid = false;
    V3 collar_ctr{};
    float top_y = 0.0f;
    float bottom_y = 0.0f;
    float radius_xz = 0.055f;
  };
  SingleBoot left{};
  SingleBoot right{};

  void extract_from_skeleton(const ProceduralSkeleton& skel, float h_scale);

  /// Applies boot-top stacking & over-collar flare on lower trouser leg vertices.
  bool apply_trouser_stacking(V3& p, uint8_t jid_a, float h_scale) const noexcept;
};

/// Resolves 3D spatial-hash self-collision repulsion between non-adjacent cloth vertices.
size_t resolve_cloth_self_collision(
    std::vector<V3>& p,
    const std::vector<V3>& p_rest,
    const std::vector<float>& inv_m,
    const std::vector<uint8_t>& active_mask,
    const std::unordered_map<uint64_t, uint32_t>& edge_lookup,
    float min_sep_m,
    float cell_h_m);

struct ComponentInfo {
  uint32_t root = 0u;
  size_t vert_count = 0u;
  size_t cloth_mat_verts = 0u;
  size_t tri_count = 0u;
  size_t boundary_edges = 0u;
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  bool is_cloth_shell = false;
  bool is_rigid_trim = false;
};

struct MeshComponentPartition {
  std::vector<uint32_t> vert_comp_idx;  // Per-vertex index into `comps`
  std::vector<uint8_t> vert_is_shell;
  std::vector<ComponentInfo> comps;
};

/// Partitions a garment mesh into open deformable cloth shell components vs solid trim/hardware attachments.
MeshComponentPartition classify_cloth_components(const ProceduralBoneMesh& mesh, float h_scale);

}  // namespace bs::anatomy::cloth_xpbd_detail
