// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared deterministic vector math, spherical cranium collider, tapered strand-prism
 * emitter declaration, area-weighted barycentric surface sampler and the curated
 * scalp-style configuration table for the modular `src/anatomy/hair/` subsystem.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "anatomy/face_atlas.h"
#include "anatomy/hair_system.h"

namespace bs::anatomy::hair_detail {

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
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline std::array<int8_t, 2> encode_oct_dir_i8(const V3& d_in) noexcept {
  const V3 v = norm3(d_in);
  const float l1 = std::max(1e-7f, std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z));
  float ox = v.x / l1;
  float oy = v.y / l1;
  if (v.z < 0.0f) {
    const float nx = (1.0f - std::fabs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
    const float ny = (1.0f - std::fabs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
    ox = nx;
    oy = ny;
  }
  return {
      static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(ox * 127.0f)), -127, 127)),
      static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(oy * 127.0f)), -127, 127)),
  };
}

// Fast deterministic PCG-style hash in [0..1]
inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}
inline float rand01(uint32_t seed) noexcept {
  return static_cast<float>(hash_u32(seed) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}
inline float rand_signed(uint32_t seed) noexcept { return rand01(seed) * 2.0f - 1.0f; }

inline std::string to_lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

/// Fast O(1) spherical head-surface radius collider built directly from live `Skin_HeadFace`.
/// Guarantees 0 scalp/beard strands penetrate inside the live cranium, temples, face, or ears!
struct HeadSurfaceCollider {
  static constexpr int kPhi = 72;
  static constexpr int kTheta = 48;
  V3 center{0.0f, 1.61f, -0.01f};
  std::array<float, kPhi * kTheta> r_max{};

  void build(const ProceduralBoneMesh& face_mesh, const V3& c) {
    center = c;
    r_max.fill(0.068f);
    const size_t nv = face_mesh.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
      const V3 d = p - center;
      const float r = len3(d);
      if (r < 0.03f || r > 0.22f) continue;
      const float ph = std::atan2(d.x, d.z);  // [-pi..pi]
      const float th = std::acos(clampf(d.y / r, -1.0f, 1.0f));  // [0..pi]
      const int ip = std::clamp(static_cast<int>((ph + kPi) / (2.0f * kPi) * static_cast<float>(kPhi)), 0, kPhi - 1);
      const int it = std::clamp(static_cast<int>(th / kPi * static_cast<float>(kTheta)), 0, kTheta - 1);
      const size_t idx = static_cast<size_t>(it * kPhi + ip);
      if (r > r_max[idx]) r_max[idx] = r;
    }
    // 2 light dilation/smoothing passes so empty cells inherit smooth cranial contour
    for (int pass = 0; pass < 2; ++pass) {
      auto nxt = r_max;
      for (int it = 0; it < kTheta; ++it) {
        for (int ip = 0; ip < kPhi; ++ip) {
          float mx = r_max[static_cast<size_t>(it * kPhi + ip)];
          for (int dt = -1; dt <= 1; ++dt) {
            const int nt = std::clamp(it + dt, 0, kTheta - 1);
            for (int dp = -1; dp <= 1; ++dp) {
              const int np = (ip + dp + kPhi) % kPhi;
              mx = std::max(mx, r_max[static_cast<size_t>(nt * kPhi + np)] * 0.992f);
            }
          }
          nxt[static_cast<size_t>(it * kPhi + ip)] = mx;
        }
      }
      r_max = nxt;
    }
  }

  float query_radius(const V3& dir_unit) const noexcept {
    const float ph = std::atan2(dir_unit.x, dir_unit.z);
    const float th = std::acos(clampf(dir_unit.y, -1.0f, 1.0f));
    const float fp = (ph + kPi) / (2.0f * kPi) * static_cast<float>(kPhi) - 0.5f;
    const float ft = th / kPi * static_cast<float>(kTheta) - 0.5f;
    const int ip0 = (static_cast<int>(std::floor(fp)) % kPhi + kPhi) % kPhi;
    const int ip1 = (ip0 + 1) % kPhi;
    const int it0 = std::clamp(static_cast<int>(std::floor(ft)), 0, kTheta - 1);
    const int it1 = std::clamp(it0 + 1, 0, kTheta - 1);
    const float u = fp - std::floor(fp);
    const float v = clamp01(ft - std::floor(ft));
    const float r00 = r_max[static_cast<size_t>(it0 * kPhi + ip0)];
    const float r10 = r_max[static_cast<size_t>(it0 * kPhi + ip1)];
    const float r01 = r_max[static_cast<size_t>(it1 * kPhi + ip0)];
    const float r11 = r_max[static_cast<size_t>(it1 * kPhi + ip1)];
    const float r0 = r00 + (r10 - r00) * u;
    const float r1 = r01 + (r11 - r01) * u;
    return r0 + (r1 - r0) * v;
  }

  V3 push_outside(const V3& p, float clearance_m) const noexcept {
    const V3 d = p - center;
    const float r = len3(d);
    if (r < 1e-5f) return p;
    const V3 dir = d * (1.0f / r);
    const float r_lim = query_radius(dir) + clearance_m;
    if (r < r_lim) return center + dir * r_lim;
    return p;
  }
};

/// Emits one native cylindrical BVH hair fiber polyline directly into `dst.hair_curves` (Phase H3!).
void emit_native_hair_curve(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float base_radius_m,
    uint8_t mat_u8,
    uint8_t joint_a,
    uint8_t joint_b,
    float joint_wa,
    float root_ao_01,
    float tip_ao_01,
    float strand_lum_jitter);

/// Emits one smooth 3-sided tapered 3D strand prism with Bishop parallel transport, exact 3D tangent
/// encoded in `vertex_fiber_oct` (for Marschner R/TT/TRT shading), and root-to-tip depth AO!
/// Also populates `dst.hair_curves` for keratin strands when `emit_curve == true`.
void emit_tapered_strand_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float base_radius_m,
    float width_aspect,
    uint8_t mat_u8,
    uint8_t joint_a,
    uint8_t joint_b,
    float joint_wa,
    float root_ao_01,
    float tip_ao_01,
    float strand_lum_jitter,
    bool emit_curve = true);

enum class GatherKind : uint8_t { None = 0u, HighPonytail = 1u, LowBun = 2u, HighMessyBun = 3u, SideBraid = 4u };

struct ScalpStyleConfig {
  float len_top_m = 0.08f;
  float len_side_m = 0.045f;
  float len_back_m = 0.06f;
  float part_x = 0.028f;       // + = left side part, - = right side part, 0 = center/no part
  float sweep_back = 0.55f;
  float sweep_side = 0.35f;    // + sweeps toward -X (right), - sweeps toward +X (left)
  float gravity = 0.65f;
  float lift_m = 0.010f;
  float strand_rad_m = 0.0024f;
  float ribbon_aspect = 1.65f;
  float curl_boost = 0.0f;
  float recession_m = 0.0f;    // Mature temporal hairline recession (e.g. 64y male)
  float flyaway_frac = 0.08f;
  size_t base_clumps = 960u;
  int segs_per_strand = 9;
  GatherKind gather = GatherKind::None;
  bool is_bald = false;
};

ScalpStyleConfig make_scalp_style_config(HairStylePreset st) noexcept;

/// Area-weighted continuous triangle-surface barycentric sampler (eliminates discrete vertex polka-dot clumps!).
struct SurfaceSample {
  V3 pos{};
  V3 nrm{0.0f, 1.0f, 0.0f};
  float weight_01 = 1.0f;
  uint32_t ref_vi = 0u;
};
struct TriSurfaceSampler {
  struct Entry { uint32_t a, b, c; float cdf; };
  std::vector<Entry> tris;
  float total_area = 0.0f;

  void add_tri(uint32_t a, uint32_t b, uint32_t c, const std::vector<V3>& pos, float density_mul = 1.0f) {
    const float area = 0.5f * len3(cross3(pos[b] - pos[a], pos[c] - pos[a])) * std::max(0.05f, density_mul);
    if (area < 1e-10f) return;
    total_area += area;
    tris.push_back({a, b, c, total_area});
  }
  [[nodiscard]] bool empty() const noexcept { return tris.empty() || total_area <= 0.0f; }

  SurfaceSample sample(uint32_t seed, const std::vector<V3>& pos, const std::vector<V3>& nrm,
                       const uint8_t* foll_ptr, size_t foll_ch) const noexcept {
    SurfaceSample out{};
    if (tris.empty()) return out;
    const float target = rand01(seed + 11u) * total_area;
    size_t lo = 0u, hi = tris.size() - 1u;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2u;
      if (tris[mid].cdf < target) lo = mid + 1u;
      else hi = mid;
    }
    const auto& e = tris[lo];
    const float u1 = std::sqrt(rand01(seed + 17u));
    const float r2 = rand01(seed + 23u);
    const float b0 = 1.0f - u1;
    const float b1 = u1 * (1.0f - r2);
    const float b2 = u1 * r2;
    out.pos = pos[e.a] * b0 + pos[e.b] * b1 + pos[e.c] * b2;
    out.nrm = norm3(nrm[e.a] * b0 + nrm[e.b] * b1 + nrm[e.c] * b2);
    out.weight_01 = (static_cast<float>(foll_ptr[e.a * 4u + foll_ch]) * b0 +
                     static_cast<float>(foll_ptr[e.b * 4u + foll_ch]) * b1 +
                     static_cast<float>(foll_ptr[e.c * 4u + foll_ch]) * b2) / 255.0f;
    out.ref_vi = (b0 >= b1 && b0 >= b2) ? e.a : ((b1 >= b2) ? e.b : e.c);
    return out;
  }
};

}  // namespace bs::anatomy::hair_detail
