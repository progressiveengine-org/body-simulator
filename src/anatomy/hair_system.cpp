// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/hair_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/face_atlas.h"

namespace bs::anatomy {
namespace {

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
  const float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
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

/// Emits one smooth 3-sided tapered 3D strand prism with Bishop parallel transport, exact 3D tangent
/// encoded in `vertex_fiber_oct` (for Marschner R/TT/TRT shading), and root-to-tip depth AO!
void emit_tapered_strand_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float base_radius_m,
    float width_aspect,  // 1.0 = circular tube, >1.0 = flat sculpted ribbon clump
    uint8_t mat_u8,
    uint8_t joint_a,
    uint8_t joint_b,
    float joint_wa,
    float root_ao_01,
    float tip_ao_01,
    float strand_lum_jitter) {
  const size_t n = spine.size();
  if (n < 2u || base_radius_m <= 1e-6f) return;

  constexpr int kSides = 3;
  std::vector<V3> tangs(n);
  for (size_t i = 0; i < n; ++i) {
    const V3 d = (i == 0u) ? (spine[1] - spine[0])
                           : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u]));
    tangs[i] = norm3(d);
  }

  // Initial orthogonal frame (Bishop parallel transport avoids twist kinks!)
  V3 ref_up = (std::fabs(tangs[0].y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tangs[0], ref_up));
  V3 e2 = norm3(cross3(tangs[0], e1));

  const uint32_t v_base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t ring_cnt = n - 1u;  // Final point `spine[n-1]` collapses cleanly to a crisp single tip vertex!

  auto push_v = [&](const V3& p, const V3& nrm, const V3& tang, float ao_01) {
    dst.positions.push_back(p.x);
    dst.positions.push_back(p.y);
    dst.positions.push_back(p.z);
    const V3 nn = norm3(nrm);
    dst.normals.push_back(nn.x);
    dst.normals.push_back(nn.y);
    dst.normals.push_back(nn.z);
    dst.vertex_material.push_back(mat_u8);
    dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_01 * 255.0f), 64L, 252L)));
    dst.vertex_joint_id.push_back(joint_a);
    dst.vertex_joint_id_b.push_back(joint_b);
    dst.vertex_joint_w_a.push_back(joint_wa);
    const auto fo = encode_oct_dir_i8(tang);
    dst.vertex_fiber_oct.push_back(fo[0]);
    dst.vertex_fiber_oct.push_back(fo[1]);
  };

  for (size_t i = 0; i < ring_cnt; ++i) {
    if (i > 0u) {
      // Parallel-transport e1 onto plane perpendicular to tangs[i]
      V3 e1_p = e1 - tangs[i] * dot3(e1, tangs[i]);
      if (len3(e1_p) > 1e-5f) {
        e1 = norm3(e1_p);
        e2 = norm3(cross3(tangs[i], e1));
      }
    }
    const float t = static_cast<float>(i) / static_cast<float>(n - 1u);
    // Smooth organic thickness profile: pinpoint follicular root emergence (zero blunt wood-chips!) -> full shaft -> crisp tip!
    const float root_t = smoothstep01(0.0f, 0.22f, t);
    const float taper = (t < 0.55f) ? ((0.18f + 0.82f * root_t) * (0.90f + 0.10f * std::sin(t / 0.55f * kPi)))
                                    : std::pow(std::max(0.04f, (1.0f - t) / 0.45f), 0.74f);
    const float rx = base_radius_m * taper * width_aspect;
    const float ry = base_radius_m * taper;
    const float ao = clampf(root_ao_01 + (tip_ao_01 - root_ao_01) * std::pow(t, 0.75f) + strand_lum_jitter, 0.25f, 0.99f);

    for (int s = 0; s < kSides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kSides);
      const float ca = std::cos(ang);
      const float sa = std::sin(ang);
      const V3 off = e1 * (ca * rx) + e2 * (sa * ry);
      const V3 nrm = norm3(e1 * (ca / std::max(0.25f, width_aspect)) + e2 * sa);
      push_v(spine[i] + off, nrm, tangs[i], ao);
    }
  }

  // Sharp crisp tip vertex
  const uint32_t tip_idx = static_cast<uint32_t>(dst.positions.size() / 3u);
  push_v(spine[n - 1u], tangs[n - 1u], tangs[n - 1u], clampf(tip_ao_01 + strand_lum_jitter, 0.30f, 0.99f));

  // Stitch rings
  for (size_t i = 0; i + 1u < ring_cnt; ++i) {
    const uint32_t r0 = v_base + static_cast<uint32_t>(i * kSides);
    const uint32_t r1 = v_base + static_cast<uint32_t>((i + 1u) * kSides);
    for (int s = 0; s < kSides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kSides);
      const uint32_t a0 = r0 + static_cast<uint32_t>(s);
      const uint32_t a1 = r0 + sn;
      const uint32_t b0 = r1 + static_cast<uint32_t>(s);
      const uint32_t b1 = r1 + sn;
      dst.indices.push_back(a0);
      dst.indices.push_back(b0);
      dst.indices.push_back(b1);
      dst.indices.push_back(a0);
      dst.indices.push_back(b1);
      dst.indices.push_back(a1);
    }
  }
  // Stitch final ring to tip
  const uint32_t r_last = v_base + static_cast<uint32_t>((ring_cnt - 1u) * kSides);
  for (int s = 0; s < kSides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % kSides);
    dst.indices.push_back(r_last + static_cast<uint32_t>(s));
    dst.indices.push_back(tip_idx);
    dst.indices.push_back(r_last + sn);
  }
}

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

ScalpStyleConfig make_scalp_style_config(HairStylePreset st) noexcept {
  ScalpStyleConfig c{};
  switch (st) {
    case HairStylePreset::CanonicalShoulderWaves:
    case HairStylePreset::AutoFromCharacter:
      c.len_top_m = 0.24f; c.len_side_m = 0.22f; c.len_back_m = 0.26f;
      c.part_x = 0.015f; c.sweep_back = 0.25f; c.sweep_side = 0.10f;
      c.gravity = 0.92f; c.lift_m = 0.012f; c.strand_rad_m = 0.0028f;
      c.curl_boost = 0.25f; c.base_clumps = 980u; c.segs_per_strand = 11;
      break;
    case HairStylePreset::LukasSideSweep:
      c.len_top_m = 0.095f; c.len_side_m = 0.042f; c.len_back_m = 0.055f;
      c.part_x = 0.032f; c.sweep_back = 0.42f; c.sweep_side = 0.62f;
      c.gravity = 0.52f; c.lift_m = 0.013f; c.strand_rad_m = 0.0023f;
      c.base_clumps = 960u; c.segs_per_strand = 9;
      break;
    case HairStylePreset::ArtjomShortCrop:
      c.len_top_m = 0.038f; c.len_side_m = 0.018f; c.len_back_m = 0.024f;
      c.part_x = 0.0f; c.sweep_back = 0.30f; c.sweep_side = 0.12f;
      c.gravity = 0.22f; c.lift_m = 0.008f; c.strand_rad_m = 0.0020f;
      c.base_clumps = 980u; c.segs_per_strand = 6;
      break;
    case HairStylePreset::KemalShortWavy:
      c.len_top_m = 0.056f; c.len_side_m = 0.022f; c.len_back_m = 0.030f;
      c.part_x = 0.0f; c.sweep_back = 0.38f; c.sweep_side = 0.15f;
      c.gravity = 0.28f; c.lift_m = 0.014f; c.strand_rad_m = 0.0023f;
      c.curl_boost = 0.65f; c.base_clumps = 1020u; c.segs_per_strand = 8;
      break;
    case HairStylePreset::MarekMessyCurly:
      c.len_top_m = 0.095f; c.len_side_m = 0.060f; c.len_back_m = 0.070f;
      c.part_x = 0.0f; c.sweep_back = 0.15f; c.sweep_side = 0.18f;
      c.gravity = 0.50f; c.lift_m = 0.018f; c.strand_rad_m = 0.0026f;
      c.curl_boost = 0.92f; c.flyaway_frac = 0.14f; c.base_clumps = 1040u; c.segs_per_strand = 9;
      break;
    case HairStylePreset::AnnaLowBun:
      c.len_top_m = 0.16f; c.len_side_m = 0.14f; c.len_back_m = 0.12f;
      c.part_x = -0.018f; c.sweep_back = 0.85f; c.sweep_side = 0.0f;
      c.gravity = 0.35f; c.lift_m = 0.009f; c.strand_rad_m = 0.0026f;
      c.curl_boost = 0.20f; c.base_clumps = 880u; c.segs_per_strand = 9;
      c.gather = GatherKind::LowBun;
      break;
    case HairStylePreset::TimurBuzzedSides:
      c.len_top_m = 0.046f; c.len_side_m = 0.010f; c.len_back_m = 0.016f;
      c.part_x = 0.0f; c.sweep_back = 0.25f; c.sweep_side = 0.22f;
      c.gravity = 0.18f; c.lift_m = 0.011f; c.strand_rad_m = 0.0021f;
      c.base_clumps = 940u; c.segs_per_strand = 6;
      break;
    case HairStylePreset::HannahHighPonytail:
      c.len_top_m = 0.15f; c.len_side_m = 0.14f; c.len_back_m = 0.11f;
      c.part_x = 0.0f; c.sweep_back = 0.92f; c.sweep_side = 0.0f;
      c.gravity = 0.28f; c.lift_m = 0.008f; c.strand_rad_m = 0.0025f;
      c.flyaway_frac = 0.09f; c.base_clumps = 880u; c.segs_per_strand = 9;
      c.gather = GatherKind::HighPonytail;
      break;
    case HairStylePreset::DocTrimmedSilver:
      c.len_top_m = 0.058f; c.len_side_m = 0.026f; c.len_back_m = 0.034f;
      c.part_x = 0.036f; c.sweep_back = 0.78f; c.sweep_side = 0.26f;
      c.gravity = 0.36f; c.lift_m = 0.010f; c.strand_rad_m = 0.0022f;
      c.recession_m = 0.016f; c.base_clumps = 900u; c.segs_per_strand = 8;
      break;
    case HairStylePreset::JonasFloppyTousled:
      c.len_top_m = 0.115f; c.len_side_m = 0.068f; c.len_back_m = 0.075f;
      c.part_x = -0.022f; c.sweep_back = 0.14f; c.sweep_side = -0.35f;
      c.gravity = 0.72f; c.lift_m = 0.014f; c.strand_rad_m = 0.0024f;
      c.curl_boost = 0.30f; c.flyaway_frac = 0.12f; c.base_clumps = 980u; c.segs_per_strand = 9;
      break;
    case HairStylePreset::MaximCloseCropped:
      c.len_top_m = 0.022f; c.len_side_m = 0.011f; c.len_back_m = 0.014f;
      c.part_x = 0.0f; c.sweep_back = 0.20f; c.sweep_side = 0.08f;
      c.gravity = 0.14f; c.lift_m = 0.006f; c.strand_rad_m = 0.0019f;
      c.base_clumps = 980u; c.segs_per_strand = 5;
      break;
    case HairStylePreset::NicoWindSwept:
      c.len_top_m = 0.115f; c.len_side_m = 0.056f; c.len_back_m = 0.072f;
      c.part_x = 0.024f; c.sweep_back = 0.35f; c.sweep_side = 0.58f;
      c.gravity = 0.44f; c.lift_m = 0.020f; c.strand_rad_m = 0.0025f;
      c.curl_boost = 0.45f; c.flyaway_frac = 0.16f; c.base_clumps = 1020u; c.segs_per_strand = 9;
      break;
    case HairStylePreset::LeonBrushedBack:
      c.len_top_m = 0.072f; c.len_side_m = 0.024f; c.len_back_m = 0.036f;
      c.part_x = 0.0f; c.sweep_back = 0.88f; c.sweep_side = 0.08f;
      c.gravity = 0.34f; c.lift_m = 0.012f; c.strand_rad_m = 0.0022f;
      c.base_clumps = 940u; c.segs_per_strand = 8;
      break;
    case HairStylePreset::KatjaHighMessyBun:
      c.len_top_m = 0.16f; c.len_side_m = 0.15f; c.len_back_m = 0.13f;
      c.part_x = 0.0f; c.sweep_back = 0.88f; c.sweep_side = 0.0f;
      c.gravity = 0.25f; c.lift_m = 0.010f; c.strand_rad_m = 0.0025f;
      c.flyaway_frac = 0.14f; c.base_clumps = 900u; c.segs_per_strand = 9;
      c.gather = GatherKind::HighMessyBun;
      break;
    case HairStylePreset::OlafBaldShaved:
      c.len_top_m = 0.0f; c.len_side_m = 0.0f; c.len_back_m = 0.0f;
      c.is_bald = true;
      break;
    case HairStylePreset::SabineSideBraid:
      c.len_top_m = 0.19f; c.len_side_m = 0.17f; c.len_back_m = 0.18f;
      c.part_x = 0.0f; c.sweep_back = 0.62f; c.sweep_side = 0.22f;
      c.gravity = 0.72f; c.lift_m = 0.010f; c.strand_rad_m = 0.0025f;
      c.curl_boost = 0.18f; c.flyaway_frac = 0.10f; c.base_clumps = 920u; c.segs_per_strand = 9;
      c.gather = GatherKind::SideBraid;
      break;
    case HairStylePreset::HannesShortReceding:
      c.len_top_m = 0.026f; c.len_side_m = 0.012f; c.len_back_m = 0.016f;
      c.part_x = 0.0f; c.sweep_back = 0.28f; c.sweep_side = 0.10f;
      c.gravity = 0.16f; c.lift_m = 0.007f; c.strand_rad_m = 0.0020f;
      c.recession_m = 0.015f; c.base_clumps = 940u; c.segs_per_strand = 6;
      break;
    case HairStylePreset::MalikFadeCrop:
      c.len_top_m = 0.044f; c.len_side_m = 0.009f; c.len_back_m = 0.014f;
      c.part_x = 0.0f; c.sweep_back = 0.34f; c.sweep_side = 0.18f;
      c.gravity = 0.18f; c.lift_m = 0.012f; c.strand_rad_m = 0.0022f;
      c.curl_boost = 0.32f; c.base_clumps = 980u; c.segs_per_strand = 6;
      break;
    case HairStylePreset::JensPartedSwept:
      c.len_top_m = 0.088f; c.len_side_m = 0.036f; c.len_back_m = 0.048f;
      c.part_x = -0.026f; c.sweep_back = 0.44f; c.sweep_side = -0.52f;
      c.gravity = 0.48f; c.lift_m = 0.013f; c.strand_rad_m = 0.0023f;
      c.curl_boost = 0.22f; c.base_clumps = 960u; c.segs_per_strand = 9;
      break;
    case HairStylePreset::IngaBlondeBob:
      // Sleek chin-length side-parted Nordic ash-blonde bob swept cleanly off eyes & framing jawline!
      c.len_top_m = 0.195f; c.len_side_m = 0.175f; c.len_back_m = 0.155f;
      c.part_x = 0.032f; c.sweep_back = 0.52f; c.sweep_side = 0.34f;
      c.gravity = 0.88f; c.lift_m = 0.011f; c.strand_rad_m = 0.0024f;
      c.curl_boost = 0.08f; c.flyaway_frac = 0.05f; c.base_clumps = 1280u; c.segs_per_strand = 11;
      break;
    case HairStylePreset::ViktorRuggedTousled:
      c.len_top_m = 0.072f; c.len_side_m = 0.034f; c.len_back_m = 0.044f;
      c.part_x = 0.012f; c.sweep_back = 0.42f; c.sweep_side = 0.22f;
      c.gravity = 0.36f; c.lift_m = 0.015f; c.strand_rad_m = 0.0023f;
      c.curl_boost = 0.28f; c.recession_m = 0.014f; c.flyaway_frac = 0.14f; c.base_clumps = 920u; c.segs_per_strand = 8;
      break;
    case HairStylePreset::MartaHeadscarfBun:
      c.len_top_m = 0.125f; c.len_side_m = 0.095f; c.len_back_m = 0.115f;
      c.part_x = 0.0f; c.sweep_back = 0.92f; c.sweep_side = 0.04f;
      c.gravity = 0.45f; c.lift_m = 0.006f; c.strand_rad_m = 0.0022f;
      c.base_clumps = 900u; c.segs_per_strand = 9;
      c.gather = GatherKind::LowBun;
      break;
    case HairStylePreset::DamirSweptShoulder:
      // Shoulder-length swept-back dark Balkan/Mediterranean locks (clean sweep back, zero central bald split!)
      c.len_top_m = 0.210f; c.len_side_m = 0.185f; c.len_back_m = 0.220f;
      c.part_x = 0.022f; c.sweep_back = 0.92f; c.sweep_side = 0.12f;
      c.gravity = 0.80f; c.lift_m = 0.014f; c.strand_rad_m = 0.0026f;
      c.curl_boost = 0.26f; c.flyaway_frac = 0.11f; c.base_clumps = 1260u; c.segs_per_strand = 11;
      break;
    case HairStylePreset::MeiLinSurgeonPonytail:
      // Sleek straight thick black EDAR shoulder-framing bob / surgeon tie-back
      c.len_top_m = 0.185f; c.len_side_m = 0.165f; c.len_back_m = 0.175f;
      c.part_x = 0.018f; c.sweep_back = 0.72f; c.sweep_side = 0.16f;
      c.gravity = 0.82f; c.lift_m = 0.010f; c.strand_rad_m = 0.0025f;
      c.curl_boost = 0.02f; c.flyaway_frac = 0.04f; c.base_clumps = 1180u; c.segs_per_strand = 10;
      break;
    case HairStylePreset::KarlHeinzRecedingFringe:
      // Weathered 67y Norwood V-VI deep temporal/frontal recession with sparse silver-gray side/back fringe
      c.len_top_m = 0.036f; c.len_side_m = 0.026f; c.len_back_m = 0.034f;
      c.part_x = 0.0f; c.sweep_back = 0.65f; c.sweep_side = 0.18f;
      c.gravity = 0.55f; c.lift_m = 0.005f; c.strand_rad_m = 0.0019f;
      c.recession_m = 0.038f; c.flyaway_frac = 0.14f; c.base_clumps = 680u; c.segs_per_strand = 7;
      break;
    case HairStylePreset::KlaraEdwardianUpdo:
      // Classic 1910 Edwardian Gibson-girl soft voluminous crown updo bun
      c.len_top_m = 0.140f; c.len_side_m = 0.112f; c.len_back_m = 0.125f;
      c.part_x = 0.0f; c.sweep_back = 0.88f; c.sweep_side = 0.10f;
      c.gravity = 0.32f; c.lift_m = 0.016f; c.strand_rad_m = 0.0023f;
      c.curl_boost = 0.30f; c.flyaway_frac = 0.10f; c.base_clumps = 1120u; c.segs_per_strand = 10;
      c.gather = GatherKind::HighMessyBun;
      break;
    case HairStylePreset::FriedrichRegencyWaves:
      // 1810 Regency collar-length sculpted dark-brown waves swept back off the temples
      c.len_top_m = 0.145f; c.len_side_m = 0.135f; c.len_back_m = 0.165f;
      c.part_x = 0.018f; c.sweep_back = 0.72f; c.sweep_side = 0.24f;
      c.gravity = 0.68f; c.lift_m = 0.017f; c.strand_rad_m = 0.0025f;
      c.curl_boost = 0.42f; c.recession_m = 0.012f; c.flyaway_frac = 0.12f; c.base_clumps = 1180u; c.segs_per_strand = 10;
      break;
  }
  return c;
}

}  // namespace

HairStylePreset default_hairstyle_for_character(CharacterGenotypePreset preset) noexcept {
  switch (preset) {
    case CharacterGenotypePreset::LukasWeber:         return HairStylePreset::LukasSideSweep;
    case CharacterGenotypePreset::ArtjomReichert:     return HairStylePreset::ArtjomShortCrop;
    case CharacterGenotypePreset::KemalKeller:        return HairStylePreset::KemalShortWavy;
    case CharacterGenotypePreset::MarekSchaefer:      return HairStylePreset::MarekMessyCurly;
    case CharacterGenotypePreset::AnnaHartmann:       return HairStylePreset::AnnaLowBun;
    case CharacterGenotypePreset::TimurEckhardt:      return HairStylePreset::TimurBuzzedSides;
    case CharacterGenotypePreset::HannahMoeller:      return HairStylePreset::HannahHighPonytail;
    case CharacterGenotypePreset::HeinrichEngelhardt: return HairStylePreset::DocTrimmedSilver;
    case CharacterGenotypePreset::JonasSchilling:     return HairStylePreset::JonasFloppyTousled;
    case CharacterGenotypePreset::MaximWalter:        return HairStylePreset::MaximCloseCropped;
    case CharacterGenotypePreset::NicoBecker:         return HairStylePreset::NicoWindSwept;
    case CharacterGenotypePreset::LeonDietrich:       return HairStylePreset::LeonBrushedBack;
    case CharacterGenotypePreset::KatjaLindemann:     return HairStylePreset::KatjaHighMessyBun;
    case CharacterGenotypePreset::HannesVogt:         return HairStylePreset::HannesShortReceding;
    case CharacterGenotypePreset::MalikOeztuerk:      return HairStylePreset::MalikFadeCrop;
    case CharacterGenotypePreset::OlafKramer:         return HairStylePreset::OlafBaldShaved;
    case CharacterGenotypePreset::SabineSova2:        return HairStylePreset::SabineSideBraid;
    case CharacterGenotypePreset::JensSova1:          return HairStylePreset::JensPartedSwept;
    case CharacterGenotypePreset::IngaRichter:        return HairStylePreset::IngaBlondeBob;
    case CharacterGenotypePreset::ViktorKowalski:     return HairStylePreset::ViktorRuggedTousled;
    case CharacterGenotypePreset::MartaVogel:         return HairStylePreset::MartaHeadscarfBun;
    case CharacterGenotypePreset::DamirKovac:         return HairStylePreset::DamirSweptShoulder;
    case CharacterGenotypePreset::MeiLinChen:         return HairStylePreset::MeiLinSurgeonPonytail;
    case CharacterGenotypePreset::KarlHeinzBrenner:   return HairStylePreset::KarlHeinzRecedingFringe;
    case CharacterGenotypePreset::KlaraBergmann:      return HairStylePreset::KlaraEdwardianUpdo;
    case CharacterGenotypePreset::FriedrichVonLichtenberg: return HairStylePreset::FriedrichRegencyWaves;
    case CharacterGenotypePreset::FitzpatrickTypeIV:
    case CharacterGenotypePreset::FitzpatrickTypeVI:  return HairStylePreset::KemalShortWavy;
    default:                                          return HairStylePreset::CanonicalShoulderWaves;
  }
}

bool parse_hairstyle_preset(std::string_view slug, HairStylePreset& out_style) noexcept {
  const std::string s = to_lower_slug(slug);
  if (s == "auto") { out_style = HairStylePreset::AutoFromCharacter; return true; }
  if (s == "waves" || s == "shoulder_waves" || s == "canonical") { out_style = HairStylePreset::CanonicalShoulderWaves; return true; }
  if (s == "lukas" || s == "side_sweep") { out_style = HairStylePreset::LukasSideSweep; return true; }
  if (s == "artjom" || s == "short_crop") { out_style = HairStylePreset::ArtjomShortCrop; return true; }
  if (s == "kemal" || s == "short_wavy") { out_style = HairStylePreset::KemalShortWavy; return true; }
  if (s == "marek" || s == "messy_curly") { out_style = HairStylePreset::MarekMessyCurly; return true; }
  if (s == "anna" || s == "low_bun" || s == "bun") { out_style = HairStylePreset::AnnaLowBun; return true; }
  if (s == "timur" || s == "buzzed_sides" || s == "fade") { out_style = HairStylePreset::TimurBuzzedSides; return true; }
  if (s == "hannah" || s == "ponytail" || s == "high_ponytail") { out_style = HairStylePreset::HannahHighPonytail; return true; }
  if (s == "doc" || s == "silver" || s == "trimmed_silver") { out_style = HairStylePreset::DocTrimmedSilver; return true; }
  if (s == "jonas" || s == "floppy" || s == "tousled") { out_style = HairStylePreset::JonasFloppyTousled; return true; }
  if (s == "maxim" || s == "close_crop" || s == "buzz") { out_style = HairStylePreset::MaximCloseCropped; return true; }
  if (s == "nico" || s == "windswept" || s == "wind_swept") { out_style = HairStylePreset::NicoWindSwept; return true; }
  if (s == "leon" || s == "brushed_back") { out_style = HairStylePreset::LeonBrushedBack; return true; }
  if (s == "katja" || s == "high_bun" || s == "messy_bun") { out_style = HairStylePreset::KatjaHighMessyBun; return true; }
  if (s == "olaf" || s == "bald" || s == "shaved") { out_style = HairStylePreset::OlafBaldShaved; return true; }
  if (s == "sabine" || s == "braid" || s == "side_braid") { out_style = HairStylePreset::SabineSideBraid; return true; }
  if (s == "hannes" || s == "short_receding") { out_style = HairStylePreset::HannesShortReceding; return true; }
  if (s == "malik" || s == "fade_crop") { out_style = HairStylePreset::MalikFadeCrop; return true; }
  if (s == "jens" || s == "parted_swept") { out_style = HairStylePreset::JensPartedSwept; return true; }
  if (s == "inga" || s == "blonde_bob" || s == "bob") { out_style = HairStylePreset::IngaBlondeBob; return true; }
  if (s == "viktor" || s == "rugged_tousled") { out_style = HairStylePreset::ViktorRuggedTousled; return true; }
  if (s == "marta" || s == "headscarf_bun") { out_style = HairStylePreset::MartaHeadscarfBun; return true; }
  if (s == "damir" || s == "swept_shoulder") { out_style = HairStylePreset::DamirSweptShoulder; return true; }
  if (s == "meilin" || s == "surgeon_ponytail") { out_style = HairStylePreset::MeiLinSurgeonPonytail; return true; }
  if (s == "karlheinz" || s == "receding_fringe") { out_style = HairStylePreset::KarlHeinzRecedingFringe; return true; }
  if (s == "klara" || s == "edwardian_updo") { out_style = HairStylePreset::KlaraEdwardianUpdo; return true; }
  if (s == "friedrich" || s == "regency_waves") { out_style = HairStylePreset::FriedrichRegencyWaves; return true; }
  return false;
}

HairShaderUniforms evaluate_hair_shader_uniforms(const HumanGenotype& genotype) noexcept {
  const auto gp = evaluate_human_genotype(genotype);
  HairShaderUniforms u{};

  // Chiang (2016) / Marschner (2003) physically calibrated Beer-Lambert keratin reflectance:
  // Preserves luminous platinum blonde (`eum ~ 0.05`), fiery copper-ginger (`phe ~ 0.75`), warm chestnut, & jet black!
  const float eum = clampf(gp.hair_eumelanin_01, 0.02f, 0.98f);
  const float phe = clampf(gp.hair_pheomelanin_01, 0.00f, 0.95f);
  const float gray = clamp01(gp.hair_graying_fraction_01);

  // Broadband-neutral eumelanin absorption prevents non-MC1R brunettes & Nordic blondes from shifting reddish,
  // while steep pheomelanin G/B extinction preserves fiery copper-ginger exclusively on MC1R redheads.
  const float r_lin = std::clamp(0.78f * std::exp(-3.45f * eum - 0.10f * phe), 0.016f, 0.84f);
  const float g_lin = std::clamp(0.73f * std::exp(-3.82f * eum - 1.55f * phe), 0.013f, 0.79f);
  const float b_lin = std::clamp(0.65f * std::exp(-4.28f * eum - 3.45f * phe), 0.010f, 0.72f);

  // Coarser EDAR shafts exhibit slightly crisper longitudinal specular; curlier TCHH shafts scatter broader
  const float curl_rough = (gp.hair_curl == HairCurlClass::Type1A) ? 0.22f
                         : (gp.hair_curl == HairCurlClass::Type1B) ? 0.26f
                         : (gp.hair_curl == HairCurlClass::Type2A || gp.hair_curl == HairCurlClass::Type2B) ? 0.30f
                                                                                                             : 0.36f;
  u.hair_color = {r_lin, g_lin, b_lin, eum};
  u.hair_params = {phe, gray, curl_rough, 3.6f};
  return u;
}

HairBuildResult attach_hair_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const HairBuildOptions& opt) {
  HairBuildResult res{};
  res.shader = evaluate_hair_shader_uniforms(genotype);
  const auto gp = evaluate_human_genotype(genotype);

  // Remove any previously attached Stage 3 Hair_* layers cleanly
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Hair_", 0) == 0;
  });

  // Locate live `Skin_HeadFace` + `BFAC0001` atlas (follicles anchor 1:1 to live morphed & FACS face!)
  const ProceduralBoneMesh* face = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace" && !p.positions.empty()) {
      face = &p;
      break;
    }

  }
  const FaceAtlas* atlas = FaceAtlas::global();
  if (!face || !atlas || !atlas->is_loaded()) return res;

  const size_t nv = face->positions.size() / 3u;
  if (nv != static_cast<size_t>(atlas->num_verts_)) return res;

  // Resolve hairstyle preset
  HairStylePreset style = opt.style;
  if (style == HairStylePreset::AutoFromCharacter) {
    CharacterGenotypePreset cp{};
    if (parse_character_genotype_preset(genotype.preset_id, cp)) {
      style = default_hairstyle_for_character(cp);
    } else {
      style = (genome.sex == BiologicalSex::Male) ? HairStylePreset::LukasSideSweep : HairStylePreset::CanonicalShoulderWaves;
    }
  }
  if (opt.preserve_morph_topology) {
    style = HairStylePreset::LukasSideSweep;  // Uniform fixed-topology classic cut for 1:1 WebGL2 morphing
  }
  res.resolved_style = style;

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float ger_thin = smoothstep01(70.0f, 92.0f, age_f);
  const float gray_frac = clamp01(std::max(gp.hair_graying_fraction_01, 0.98f * ger_thin));
  const float shaft_scale = clampf(gp.hair_shaft_diameter_um / 72.0f, 0.80f, 1.32f) * (1.0f - 0.30f * ger_thin);
  const float dens_sc = (opt.preserve_morph_topology ? 0.55f : clampf(opt.density_scale, 0.35f, 1.50f)) *
                        (opt.preserve_morph_topology ? 1.0f : (1.0f - 0.52f * ger_thin));

  // Extract live face positions, normals, head center & live sculpted bilateral auricle bounds (Stage 4.21 ear-tuck collider!)
  std::vector<V3> f_pos(nv), f_nrm(nv);
  V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  float ear_min_y = 1e9f, ear_max_y = -1e9f, ear_z_post = 1e9f, ear_z_ant = -1e9f, ear_x_root = 1e9f;
  size_t ear_v_cnt = 0u;
  for (size_t i = 0; i < nv; ++i) {
    f_pos[i] = {face->positions[i * 3u], face->positions[i * 3u + 1u], face->positions[i * 3u + 2u]};
    f_nrm[i] = norm3({face->normals[i * 3u], face->normals[i * 3u + 1u], face->normals[i * 3u + 2u]});
    bmin.x = std::min(bmin.x, f_pos[i].x); bmax.x = std::max(bmax.x, f_pos[i].x);
    bmin.y = std::min(bmin.y, f_pos[i].y); bmax.y = std::max(bmax.y, f_pos[i].y);
    bmin.z = std::min(bmin.z, f_pos[i].z); bmax.z = std::max(bmax.z, f_pos[i].z);
    if (atlas->facs_weights[i * 8u + 7u] >= 90u) {
      ear_min_y = std::min(ear_min_y, f_pos[i].y);
      ear_max_y = std::max(ear_max_y, f_pos[i].y);
      ear_z_post = std::min(ear_z_post, f_pos[i].z);
      ear_z_ant = std::max(ear_z_ant, f_pos[i].z);
      ear_x_root = std::min(ear_x_root, std::fabs(f_pos[i].x));
      ++ear_v_cnt;
    }
  }
  const V3 head_c{0.0f, bmax.y - 0.118f * h_scale, 0.5f * (bmin.z + bmax.z) - 0.010f * h_scale};
  if (ear_v_cnt < 12u) {
    ear_min_y = head_c.y - 0.036f * h_scale;
    ear_max_y = head_c.y + 0.022f * h_scale;
    ear_z_post = head_c.z - 0.036f * h_scale;
    ear_z_ant = head_c.z + 0.018f * h_scale;
    ear_x_root = 0.068f * h_scale;
  }

  // Smooth bilateral auricle ear-tuck deflection zone so scalp strands sweep cleanly over/around pinna
  // without EVER teleporting a ribbon segment straight through the ear concha or external acoustic meatus!
  auto deflect_around_auricles = [&](V3 q) -> V3 {
    const float ax = std::fabs(q.x);
    if (ax <= ear_x_root - 0.016f * h_scale) return q;
    const float y_lo = ear_min_y - 0.008f * h_scale;
    const float y_hi = ear_max_y + 0.011f * h_scale;
    const float z_lo = ear_z_post - 0.010f * h_scale;
    const float z_hi = ear_z_ant + 0.009f * h_scale;
    if (q.y <= y_lo || q.y >= y_hi || q.z <= z_lo || q.z >= z_hi) return q;
    const float wx = smoothstep01(ear_x_root - 0.016f * h_scale, ear_x_root + 0.002f * h_scale, ax);
    const float wy = smoothstep01(y_lo, y_lo + 0.009f * h_scale, q.y) *
                     (1.0f - smoothstep01(y_hi - 0.009f * h_scale, y_hi, q.y));
    const float wz = smoothstep01(z_lo, z_lo + 0.009f * h_scale, q.z) *
                     (1.0f - smoothstep01(z_hi - 0.008f * h_scale, z_hi, q.z));
    const float w = clamp01(wx * wy * wz);
    if (w < 1e-4f) return q;
    const float ear_z_mid = 0.5f * (ear_z_post + ear_z_ant) + 0.004f * h_scale;
    if (q.y > ear_max_y - 0.010f * h_scale) {
      // Arch cleanly superior over the helical rim without dropping into the concha!
      q.y = std::max(q.y, ear_max_y + 0.009f * h_scale * std::max(0.75f, w));
    } else if (q.z >= ear_z_mid) {
      // Keep preauricular sideburn strands cleanly ANTERIOR to the tragus (NEVER jump across the ear canal!)
      const float z_ant_clear = ear_z_ant + 0.0095f * h_scale;
      q.z = q.z + (z_ant_clear - q.z) * std::max(0.85f, w);
    } else {
      // Tuck retroauricular strands smoothly POSTERIOR behind the pinna into the mastoid sulcus!
      const float z_tuck = ear_z_post - 0.0095f * h_scale;
      q.z = q.z + (z_tuck - q.z) * std::max(0.85f, w);
    }
    return q;
  };

  HeadSurfaceCollider collider{};
  collider.build(*face, head_c);

  // Stage 4.12: Build live multi-body anatomical collision rig (72x48 head shell + neck + shoulders + upper thorax)
  // and couple wet-hair optical darkening & sleeker longitudinal specular roughness into Chiang hair shader!
  const float hair_wet = clamp01(opt.physics.wetness_01);
  if (hair_wet > 0.01f) {
    const float dark_w = 1.0f - 0.34f * hair_wet;
    res.shader.hair_color[0] *= dark_w;
    res.shader.hair_color[1] *= dark_w;
    res.shader.hair_color[2] *= dark_w;
    res.shader.hair_params[2] = std::max(0.14f, res.shader.hair_params[2] * (1.0f - 0.36f * hair_wet));
  }
  physics::HairCollisionRig phys_rig = physics::build_hair_collision_rig_from_skeleton(
      skel, genome, {head_c.x, head_c.y, head_c.z});
  phys_rig.head.n_phi = HeadSurfaceCollider::kPhi;
  phys_rig.head.n_theta = HeadSurfaceCollider::kTheta;
  phys_rig.head.r_grid = collider.r_max.data();

  const float wind_mag = std::sqrt(opt.physics.wind_mps[0] * opt.physics.wind_mps[0] +
                                   opt.physics.wind_mps[1] * opt.physics.wind_mps[1] +
                                   opt.physics.wind_mps[2] * opt.physics.wind_mps[2]);
  const bool run_xpbd_physics = !opt.preserve_morph_topology && opt.physics.enable_physics &&
                                (wind_mag > 0.05f || hair_wet > 0.05f ||
                                 std::fabs(opt.physics.gravity_mps2[0]) > 0.25f ||
                                 std::fabs(opt.physics.gravity_mps2[2]) > 0.25f);
  auto apply_xpbd_to_spine = [&](std::vector<V3>& sp, uint32_t seed, float stiff_m) {
    if (!run_xpbd_physics || sp.size() < 3u) return;
    std::vector<std::array<float, 3>> arr(sp.size());
    for (size_t i = 0; i < sp.size(); ++i) arr[i] = {sp[i].x, sp[i].y, sp[i].z};
    const auto pr = physics::solve_single_hair_strand_xpbd(arr, phys_rig, opt.physics, seed, stiff_m);
    res.physics_report.strands_solved += pr.strands_solved;
    res.physics_report.total_nodes += pr.total_nodes;
    res.physics_report.collision_pushes += pr.collision_pushes;
    res.physics_report.non_finite_nodes += pr.non_finite_nodes;
    res.physics_report.max_length_strain_pct = std::max(res.physics_report.max_length_strain_pct, pr.max_length_strain_pct);
    res.physics_report.max_tip_displacement_mm = std::max(res.physics_report.max_tip_displacement_mm, pr.max_tip_displacement_mm);
    for (size_t i = 0; i < sp.size(); ++i) sp[i] = {arr[i][0], arr[i][1], arr[i][2]};
  };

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

  // Helper to decide pigmented vs silver-white strand (`HairStrand` 186 vs `HairStrandGray` 187)
  // Temple-first IRF4 graying pattern for realistic 45y-95y salt-and-pepper & silver hair!
  auto pick_strand_mat = [&](uint32_t seed, const V3& root_p, bool is_beard) -> uint8_t {
    if (gray_frac < 0.02f) return static_cast<uint8_t>(BoneMaterialKind::HairStrand);
    const float temple_w = smoothstep01(0.052f * h_scale, 0.078f * h_scale, std::fabs(root_p.x)) *
                           smoothstep01(head_c.z - 0.03f * h_scale, head_c.z + 0.04f * h_scale, root_p.z);
    // Above 85% graying (ages 78-95y), smoothly unify to full pearlescent silver-white with zero zebra stripes!
    const float senile_unify = smoothstep01(0.84f, 0.96f, gray_frac);
    const float base_mul = 0.88f + 0.16f * senile_unify;
    const float prob = clamp01(gray_frac * (is_beard ? 1.15f : (base_mul + 0.45f * temple_w * (1.0f - senile_unify))));
    if (rand01(seed ^ 0x9E3779B9u) < prob) {
      ++res.gray_strands;
      return static_cast<uint8_t>(BoneMaterialKind::HairStrandGray);
    }
    return static_cast<uint8_t>(BoneMaterialKind::HairStrand);
  };

  // ============================================================================================
  // 1. `Hair_Scalp` — Follicular Under-Base + Layered 3D Curved Clumps, Ponytail/Bun & Flyaways
  // ============================================================================================
  if (opt.include_scalp && !make_scalp_style_config(style).is_bald) {
    ProceduralBoneMesh scalp_mesh{};
    scalp_mesh.fma_id = "FMA53667";
    scalp_mesh.name = "Hair_Scalp";
    scalp_mesh.material = BoneMaterialKind::HairStrand;
    scalp_mesh.hounsfield_units = 65.0f;

    const ScalpStyleConfig cfg = make_scalp_style_config(style);
    const float gen_curl = (gp.hair_curl == HairCurlClass::Type1A) ? 0.04f
                         : (gp.hair_curl == HairCurlClass::Type1B) ? 0.14f
                         : (gp.hair_curl == HairCurlClass::Type2A) ? 0.30f
                         : (gp.hair_curl == HairCurlClass::Type2B) ? 0.48f
                         : (gp.hair_curl == HairCurlClass::Type2C) ? 0.68f
                                                                   : 0.88f;
    const float eff_curl = clampf(std::max(gen_curl, cfg.curl_boost), 0.02f, 1.0f);

    // Stage 4.33 Exact Pinna/Concha Exclusion Helper:
    // Excludes BOTH tagged ear vertices (`facs_ear > 16`) AND the 550 leaked posterior-helix/ear-canal vertices
    // inside the live sculpted pinna box (eliminating hair-cap patches on ear rims & hair bars across ear canals!)
    // while keeping preauricular sideburns (`z > ear_z_ant + 4 mm`) intact!
    auto is_in_auricle_exclusion = [&](uint32_t vi) -> bool {
      if (atlas->facs_weights[vi * 8u + 7u] > 16u) return true;
      if (opt.preserve_morph_topology) {
        // Morph-invariant canonical BFAC0001 rest-pose ear box (guarantees exact 1:1 WebGL2 morph topology!)
        const float rx = std::fabs(atlas->pos_female[vi * 3u]);
        const float ry = atlas->pos_female[vi * 3u + 1u];
        const float rz = atlas->pos_female[vi * 3u + 2u];
        return (rx > 0.070f && ry >= 1.570f && ry <= 1.656f && rz >= -0.042f && rz <= 0.002f);
      }
      const V3& p = f_pos[vi];
      return (std::fabs(p.x) > ear_x_root - 0.0055f * h_scale &&
              p.y >= ear_min_y - 0.005f * h_scale && p.y <= ear_max_y + 0.006f * h_scale &&
              p.z >= ear_z_post - 0.0065f * h_scale && p.z <= ear_z_ant + 0.0040f * h_scale);
    };

    // 1A. Continuous full-coverage scalp follicular base shell (backs crown/occiput/parting cleanly while
    //     staying safely tucked beneath skin along the frontal hairline & temples -> ZERO jagged polygon edge!)
    {
      std::vector<int32_t> remap(nv, -1);
      const uint8_t base_mat = (gray_frac > 0.72f)
                                   ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                                   : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
      const bool is_short_cut = (cfg.len_top_m < 0.065f);
      const float min_fw = (!opt.preserve_morph_topology && ger_thin > 0.35f) ? 0.72f : 0.62f;
      const size_t nt = face->indices.size() / 3u;
      for (size_t t = 0; t < nt; ++t) {
        const uint32_t a = face->indices[t * 3u], b = face->indices[t * 3u + 1u], c = face->indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        if (is_in_auricle_exclusion(a) || is_in_auricle_exclusion(b) || is_in_auricle_exclusion(c)) {
          continue;
        }
        const float wa = static_cast<float>(atlas->follicles[a * 4u]) / 255.0f;
        const float wb = static_cast<float>(atlas->follicles[b * 4u]) / 255.0f;
        const float wc = static_cast<float>(atlas->follicles[c * 4u]) / 255.0f;
        if (wa < min_fw || wb < min_fw || wc < min_fw) continue;
        // Respect mature temporal recession (e.g. Doc 64M)
        if (!opt.preserve_morph_topology && cfg.recession_m > 0.001f) {
          const V3 ctr = (f_pos[a] + f_pos[b] + f_pos[c]) * (1.0f / 3.0f);
          const float temp_w = smoothstep01(0.022f * h_scale, 0.056f * h_scale, std::fabs(ctr.x)) *
                               smoothstep01(head_c.z + 0.032f * h_scale, head_c.z + 0.068f * h_scale, ctr.z);
          if (ctr.y < head_c.y + (0.048f + cfg.recession_m * temp_w) * h_scale && ctr.z > head_c.z + 0.025f * h_scale) {
            continue;
          }
        }
        auto get_v = [&](uint32_t vi) -> uint32_t {
          if (remap[vi] >= 0) return static_cast<uint32_t>(remap[vi]);
          const float fw = static_cast<float>(atlas->follicles[vi * 4u]) / 255.0f;
          const float edge_t = smoothstep01(min_fw, min_fw + 0.24f, fw);
          // Tuck BOTH anterior forehead border AND preauricular temple border beneath skin (-1.8 mm)
          // so ZERO jagged triangular polygon cap ever peeks out on forehead or above ears!
          const float front_recess = smoothstep01(head_c.z + 0.022f * h_scale, head_c.z + 0.062f * h_scale, f_pos[vi].z);
          const float temp_recess = smoothstep01(ear_z_ant - 0.008f * h_scale, ear_z_ant + 0.022f * h_scale, f_pos[vi].z) *
                                    (1.0f - smoothstep01(head_c.y + 0.042f * h_scale, head_c.y + 0.082f * h_scale, f_pos[vi].y));
          const float edge_recess = clamp01(std::max(front_recess, temp_recess) * (1.0f - edge_t * 0.55f));
          const float crown_w = smoothstep01(0.22f, 0.80f, f_nrm[vi].y);
          const float loft = (is_short_cut ? (0.00050f + 0.00080f * crown_w) : 0.00034f) * (1.0f - 0.85f * edge_recess);
          const float lift = (-0.0018f + (0.0018f + loft) * edge_t * (1.0f - 0.82f * edge_recess)) * h_scale;
          const V3 vp = f_pos[vi] + f_nrm[vi] * lift;
          const V3 flow = norm3(V3{0.0f, -0.35f, -0.92f} - f_nrm[vi] * dot3(V3{0.0f, -0.35f, -0.92f}, f_nrm[vi]));
          const uint32_t ni = static_cast<uint32_t>(scalp_mesh.positions.size() / 3u);
          remap[vi] = static_cast<int32_t>(ni);
          scalp_mesh.positions.push_back(vp.x);
          scalp_mesh.positions.push_back(vp.y);
          scalp_mesh.positions.push_back(vp.z);
          scalp_mesh.normals.push_back(f_nrm[vi].x);
          scalp_mesh.normals.push_back(f_nrm[vi].y);
          scalp_mesh.normals.push_back(f_nrm[vi].z);
          scalp_mesh.vertex_material.push_back(base_mat);
          scalp_mesh.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(static_cast<int>(86 + fw * 42.0f), 76, 148)));
          scalp_mesh.vertex_joint_id.push_back(4u);
          scalp_mesh.vertex_joint_id_b.push_back(4u);
          scalp_mesh.vertex_joint_w_a.push_back(1.0f);
          const auto fo = encode_oct_dir_i8(flow);
          scalp_mesh.vertex_fiber_oct.push_back(fo[0]);
          scalp_mesh.vertex_fiber_oct.push_back(fo[1]);
          return ni;
        };
        scalp_mesh.indices.push_back(get_v(a));
        scalp_mesh.indices.push_back(get_v(b));
        scalp_mesh.indices.push_back(get_v(c));
      }
    }

    // Collect valid scalp emitter vertices (deterministic order for morph=1!) AND area-weighted continuous
    // barycentric triangle sampler (eliminates ALL discrete vertex-grid polka dots & bald crown strips!).
    std::vector<uint32_t> scalp_verts;
    scalp_verts.reserve(4200u);
    for (size_t i = 0; i < nv; ++i) {
      if (atlas->follicles[i * 4u] < 110u || is_in_auricle_exclusion(static_cast<uint32_t>(i))) continue;
      if (cfg.recession_m > 0.001f) {
        const float temp_w = smoothstep01(0.022f * h_scale, 0.056f * h_scale, std::fabs(f_pos[i].x)) *
                             smoothstep01(head_c.z + 0.032f * h_scale, head_c.z + 0.068f * h_scale, f_pos[i].z);
        if (f_pos[i].y < head_c.y + (0.048f + cfg.recession_m * temp_w) * h_scale &&
            f_pos[i].z > head_c.z + 0.025f * h_scale) {
          continue;
        }
      }
      scalp_verts.push_back(static_cast<uint32_t>(i));
    }
    TriSurfaceSampler scalp_samp{};
    TriSurfaceSampler hairline_samp{};
    TriSurfaceSampler parting_samp{};
    if (!opt.preserve_morph_topology) {
      const size_t nt = face->indices.size() / 3u;
      for (size_t t = 0; t < nt; ++t) {
        const uint32_t a = face->indices[t * 3u], b = face->indices[t * 3u + 1u], c = face->indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        if (is_in_auricle_exclusion(a) || is_in_auricle_exclusion(b) || is_in_auricle_exclusion(c)) {
          continue;
        }
        const float wa = static_cast<float>(atlas->follicles[a * 4u]) / 255.0f;
        const float wb = static_cast<float>(atlas->follicles[b * 4u]) / 255.0f;
        const float wc = static_cast<float>(atlas->follicles[c * 4u]) / 255.0f;
        const float w_avg = (wa + wb + wc) / 3.0f;
        if (w_avg < 0.44f) continue;
        const V3 ctr = (f_pos[a] + f_pos[b] + f_pos[c]) * (1.0f / 3.0f);
        if (cfg.recession_m > 0.001f) {
          const float temp_w = smoothstep01(0.022f * h_scale, 0.056f * h_scale, std::fabs(ctr.x)) *
                               smoothstep01(head_c.z + 0.032f * h_scale, head_c.z + 0.068f * h_scale, ctr.z);
          if (ctr.y < head_c.y + (0.048f + cfg.recession_m * temp_w) * h_scale && ctr.z > head_c.z + 0.025f * h_scale) {
            continue;
          }
        }
        // Boost sampling density 2.2x along the crown parting band & frontal hairline -> lush natural density!
        const float part_band = std::exp(-std::pow((ctr.x - cfg.part_x * h_scale) / (0.026f * h_scale), 2.0f)) *
                                smoothstep01(head_c.y + 0.040f * h_scale, head_c.y + 0.085f * h_scale, ctr.y);
        const float front_band = smoothstep01(head_c.z + 0.020f * h_scale, head_c.z + 0.065f * h_scale, ctr.z);
        scalp_samp.add_tri(a, b, c, f_pos, 1.0f + 1.25f * part_band + 0.55f * front_band);
        if (w_avg >= 0.48f && w_avg <= 0.86f && ctr.z > head_c.z + 0.018f * h_scale) {
          hairline_samp.add_tri(a, b, c, f_pos, 1.0f);
        }
        if (std::fabs(ctr.x - cfg.part_x * h_scale) < 0.024f * h_scale && ctr.y > head_c.y + 0.036f * h_scale) {
          parting_samp.add_tri(a, b, c, f_pos, 1.0f + 0.85f * front_band);
        }
      }
    }

    // Gather anchor point for ponytail (Hannah), high messy bun (Katja), low bun (Anna), or right-shoulder braid (Sabine)
    const V3 tie_pt = (cfg.gather == GatherKind::HighPonytail)
                          ? (head_c + V3{0.0f, 0.058f * h_scale, -0.112f * h_scale})
                          : ((cfg.gather == GatherKind::HighMessyBun)
                                 ? (head_c + V3{0.0f, 0.106f * h_scale, -0.044f * h_scale})
                                 : ((cfg.gather == GatherKind::SideBraid)
                                        ? (head_c + V3{-0.064f * h_scale, -0.068f * h_scale, -0.048f * h_scale})
                                        : (head_c + V3{0.0f, -0.042f * h_scale, -0.106f * h_scale})));

    const size_t n_strands = static_cast<size_t>(std::max(320.0f, static_cast<float>(cfg.base_clumps) * 1.28f * dens_sc));
    if (!scalp_verts.empty()) {
      // Reusable geodesic cranial-surface tangent combing builder (ZERO porcupine spikes!)
      auto build_scalp_spine = [&](uint32_t vi, const V3& root_p, uint32_t seed, bool is_flyaway,
                                   float clr_scale, std::vector<V3>& out_spine) {
        const V3 root_n = f_nrm[vi];
        const float top_w = smoothstep01(0.28f, 0.82f, root_n.y);
        const float back_w = smoothstep01(0.15f, 0.72f, -root_n.z);
        const float side_w = clamp01(1.0f - top_w) * (1.0f - back_w);
        float len_m = (cfg.len_top_m * top_w + cfg.len_side_m * side_w + cfg.len_back_m * back_w) /
                      std::max(0.01f, top_w + side_w + back_w);
        len_m *= (0.84f + 0.32f * rand01(seed + 3u)) * h_scale;

        const int n_seg = std::max(5, cfg.segs_per_strand);
        out_spine.clear();
        out_spine.reserve(static_cast<size_t>(n_seg + 1));
        out_spine.push_back(root_p);

        const float curl_ph = rand01(seed + 5u) * 2.0f * kPi;
        const float curl_fr = (7.0f + 11.0f * eff_curl) * (0.85f + 0.30f * rand01(seed + 6u));
        const float curl_am = (0.0006f + 0.0038f * eff_curl * eff_curl) * h_scale * (is_flyaway ? 1.35f : 1.0f);

        if (cfg.gather != GatherKind::None) {
          const V3 to_tie = tie_pt - root_p;
          const float lift = (cfg.lift_m * 0.65f + (is_flyaway ? 0.0030f : 0.0f)) * clr_scale * h_scale;
          // For `SideBraid` (Sabine), route ALL crown & left-side strands OVER the occipital back of the head first
          // via a posterior quadratic Bezier waypoint so ZERO hair ever cuts diagonally across the face or eyes!
          const V3 mid_occ = head_c + V3{
              (root_p.x > 0.0f ? 0.018f : -0.052f) * h_scale,
              std::max(0.024f * h_scale, root_p.y - head_c.y - 0.022f * h_scale),
              -0.126f * h_scale,
          };
          for (int k = 1; k <= n_seg; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(n_seg);
            V3 q{};
            if (cfg.gather == GatherKind::SideBraid) {
              const float om = 1.0f - t;
              q = root_p * (om * om) + mid_occ * (2.0f * om * t) + tie_pt * (t * t) +
                  root_n * (lift * std::sin(t * kPi) * (1.0f - 0.50f * t));
            } else {
              q = root_p + to_tie * t + root_n * (lift * std::sin(t * kPi) * (1.0f - 0.55f * t));
            }
            const V3 side_v = norm3(cross3(to_tie, V3{0.0f, 1.0f, 0.0f}));
            q = q + side_v * (std::sin(t * 2.5f * kPi + curl_ph) * 0.0020f * h_scale * std::sin(t * kPi));
            const float clr = (0.0015f + 0.0034f * std::sin(t * kPi) + (is_flyaway ? 0.0026f : 0.0f)) * clr_scale * h_scale;
            if (t < 0.88f) {
              q = deflect_around_auricles(q);
              q = collider.push_outside(q, clr);
            }
            out_spine.push_back(q);
          }
        } else {
          const float rel_part = root_p.x - cfg.part_x * h_scale;
          // Natural narrow 2-3 mm follicular parting seam: roots right beside `part_x` emerge gently upward/backward
          // before curving Left or Right (eliminates the 25 mm wide bald V-canyon on center-parted & wet hair!).
          const float part_dir = (rel_part >= 0.0f) ? 1.0f : -1.0f;
          const float abs_rp = std::fabs(rel_part);
          const float side_sign = part_dir * (0.28f + 0.72f * std::tanh(abs_rp / (0.014f * h_scale)));
          const float near_part = 1.0f - smoothstep01(0.002f * h_scale, 0.022f * h_scale, abs_rp);
          const bool short_crop_style = (cfg.len_top_m < 0.065f);
          const float front_root = smoothstep01(head_c.z + 0.025f * h_scale, head_c.z + 0.068f * h_scale, root_p.z);
          if (short_crop_style) {
            len_m *= (1.0f - 0.24f * front_root);
          }
          const float step_len = len_m / static_cast<float>(n_seg);
          V3 cur = root_p;
          const float ang_jitter = short_crop_style ? (0.065f * (1.0f - 0.50f * front_root)) : 0.12f;
          const float rand_x = rand_signed(seed + 13u) * ang_jitter;
          const float rand_z = rand_signed(seed + 17u) * ang_jitter;
          for (int k = 1; k <= n_seg; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(n_seg);
            const V3 surf_n = norm3(cur - head_c);
            const float cur_top = smoothstep01(0.25f, 0.82f, surf_n.y);
            const float is_front = smoothstep01(0.18f, 0.65f, surf_n.z);
            const float root_arch = (k <= 2) ? (near_part * (1.0f - 0.45f * static_cast<float>(k - 1))) : 0.0f;

            V3 flow{
                side_sign * (0.34f + 0.42f * (1.0f - cur_top) + 0.60f * is_front) * (1.0f - 0.55f * root_arch) -
                    cfg.sweep_side * cur_top * 0.85f + rand_x,
                -0.88f * (0.35f + 0.65f * cfg.gravity) - 0.72f * (1.0f - cur_top) * (0.4f + 0.6f * t) + 0.32f * root_arch,
                -(0.48f + 0.85f * cfg.sweep_back) * (0.55f + 0.45f * cur_top) - 0.98f * is_front - 0.45f * root_arch + rand_z,
            };
            const float along_n = dot3(flow, surf_n);
            V3 tang_dir = norm3(flow - surf_n * along_n);
            if (cur.y < head_c.y - 0.015f * h_scale && t > 0.32f) {
              tang_dir = norm3(tang_dir * 0.45f + V3{side_sign * 0.08f, -0.96f, -0.14f} * 0.55f);
            }
            V3 nxt = cur + tang_dir * step_len;

            const V3 lat_c = norm3(cross3(tang_dir, surf_n));
            const float c_env = smoothstep01(0.15f, 0.65f, t);
            nxt = nxt + lat_c * (std::sin(t * curl_fr + curl_ph) * curl_am * c_env);
            nxt = deflect_around_auricles(nxt);

            const float lay_clr = (0.0018f + cfg.lift_m * 0.68f * std::sin(std::min(1.0f, t * 1.15f) * kPi * 0.85f) +
                                   (is_flyaway ? 0.0025f : 0.0f)) * clr_scale * h_scale;
            if (nxt.y > head_c.y - 0.115f * h_scale) {
              const V3 d_nxt = nxt - head_c;
              const float r_nxt = len3(d_nxt);
              if (r_nxt > 1e-4f) {
                const V3 dn = d_nxt * (1.0f / r_nxt);
                const float r_surf = collider.query_radius(dn);
                const float r_min = r_surf + lay_clr;
                const float r_max = r_surf + lay_clr + (0.0045f + 0.012f * cfg.gravity * t * t) * h_scale;
                const float r_clamped = std::clamp(r_nxt, r_min, r_max);
                nxt = head_c + dn * r_clamped;
              }
            }
            cur = nxt;
            out_spine.push_back(cur);
          }
        }
        // 2-pass interior 1D spine fairing so ear-tuck & skull collisions produce silky C2 arcs (ZERO angular kinks!)
        if (out_spine.size() >= 4u) {
          for (int sp = 0; sp < 2; ++sp) {
            std::vector<V3> sm = out_spine;
            for (size_t k = 1u; k + 1u < out_spine.size(); ++k) {
              sm[k] = out_spine[k] * 0.56f + (out_spine[k - 1u] + out_spine[k + 1u]) * 0.22f;
            }
            out_spine.swap(sm);
          }
        }
      };

      std::vector<V3> spine;
      if (opt.preserve_morph_topology) {
        // Fast uniform fixed-topology path for 1:1 WebGL2 morph=1 export!
        for (size_t si = 0; si < n_strands; ++si) {
          const size_t pick_idx = (si * 2654435761u) % scalp_verts.size();
          const uint32_t vi = scalp_verts[pick_idx];
          const uint32_t seed = static_cast<uint32_t>(si * 747796405u + 2891336453u);
          const V3 root_n = f_nrm[vi];
          const V3 jitter_t = norm3(cross3(root_n, (std::fabs(root_n.y) < 0.85f) ? V3{0, 1, 0} : V3{1, 0, 0}));
          const V3 jitter_b = norm3(cross3(root_n, jitter_t));
          const V3 root_p = f_pos[vi] + jitter_t * (rand_signed(seed + 1u) * 0.0042f * h_scale) +
                            jitter_b * (rand_signed(seed + 2u) * 0.0042f * h_scale) -
                            root_n * (0.0012f * h_scale);
          build_scalp_spine(vi, root_p, seed, false, 1.0f, spine);
          const uint8_t s_mat = pick_strand_mat(seed, root_p, false);
          const float r_tube = cfg.strand_rad_m * 1.18f * shaft_scale * h_scale * (0.88f + 0.28f * rand01(seed + 9u));
          emit_tapered_strand_tube(
              scalp_mesh, spine, r_tube, cfg.ribbon_aspect * 1.22f, s_mat, 4u, 4u, 1.0f,
              0.34f, 0.78f, rand_signed(seed + 11u) * 0.08f);
          ++res.scalp_strands;
        }
      } else if (cfg.len_top_m < 0.065f) {
        // Stage 4.26 Ultra-Dense Groomed Short-Crop & Short-Wavy Hair (Maxim, Artjom, Timur, Kemal, Doc):
        // ~7200 overlapping lush tapered ribbons over continuous follicular base (ZERO sparse wire-worm gaps!)
        const size_t n_short = static_cast<size_t>(std::max(2400.0f, 7200.0f * dens_sc));
        for (size_t si = 0; si < n_short; ++si) {
          const uint32_t seed = 0x5407u + static_cast<uint32_t>(si * 747796405u);
          const auto smp = !scalp_samp.empty()
                               ? scalp_samp.sample(seed, f_pos, f_nrm, atlas->follicles.data(), 0u)
                               : SurfaceSample{f_pos[scalp_verts[si % scalp_verts.size()]], f_nrm[scalp_verts[si % scalp_verts.size()]], 1.0f, scalp_verts[si % scalp_verts.size()]};
          const V3 rp = smp.pos - smp.nrm * (0.00025f * h_scale);
          const bool is_fly = (rand01(seed + 4u) < cfg.flyaway_frac * 0.65f);
          build_scalp_spine(smp.ref_vi, rp, seed, is_fly, 0.44f + 0.22f * rand01(seed + 7u), spine);
          const uint8_t s_mat = pick_strand_mat(seed, rp, false);
          const float r_s = cfg.strand_rad_m * (0.48f + 0.24f * rand01(seed + 9u)) * shaft_scale * h_scale;
          emit_tapered_strand_tube(
              scalp_mesh, spine, r_s, 1.48f, s_mat, 4u, 4u, 1.0f,
              0.24f, 0.78f, rand_signed(seed + 11u) * 0.09f);
          ++res.scalp_strands;
        }
        // Feathered continuous barycentric micro-hairline wisps along frontal/temporal perimeter
        if (!hairline_samp.empty()) {
          const size_t n_shl = static_cast<size_t>(std::max(72.0f, 220.0f * dens_sc));
          for (size_t bi = 0; bi < n_shl; ++bi) {
            const uint32_t bseed = 0x5411u + static_cast<uint32_t>(bi * 3266489917u);
            const auto smp = hairline_samp.sample(bseed, f_pos, f_nrm, atlas->follicles.data(), 0u);
            const V3 r0 = smp.pos - smp.nrm * (0.00018f * h_scale);
            const V3 flow_raw{rand_signed(bseed + 3u) * 0.25f - cfg.sweep_side * 0.35f,
                              0.22f, -0.88f - 0.22f * cfg.sweep_back};
            const V3 tang = norm3(flow_raw - smp.nrm * dot3(flow_raw, smp.nrm));
            const float blen = (0.0036f + 0.0042f * rand01(bseed + 4u)) * h_scale;
            spine.clear();
            for (int k = 0; k <= 3; ++k) {
              const float u = static_cast<float>(k) / 3.0f;
              V3 q = r0 + tang * (blen * u) + smp.nrm * (0.00036f * std::sin(u * kPi) * h_scale);
              q = collider.push_outside(q, 0.00028f * h_scale);
              spine.push_back(q);
            }
            const uint8_t b_mat = pick_strand_mat(bseed, r0, false);
            emit_tapered_strand_tube(
                scalp_mesh, spine, 0.00012f * shaft_scale * h_scale, 1.05f, b_mat, 4u, 4u, 1.0f,
                0.22f, 0.56f, rand_signed(bseed + 5u) * 0.07f);
            ++res.scalp_strands;
          }
        }
      } else {
        // Stage 4.15 (v123) Continuous Barycentric Multi-Scale Salon Groom (> NVIDIA HairWorks!):
        // Dense Crown Under-Volume + 460x9 Ultra-Fine Sub-Clumped Strands w/ Tip Feathering + 340 Wispy Hairline Baby Hairs!
        const size_t n_under = static_cast<size_t>(std::max(340.0f, 680.0f * dens_sc));
        for (size_t ui = 0; ui < n_under; ++ui) {
          const uint32_t seed = 0x104Du + static_cast<uint32_t>(ui * 747796405u);
          const auto smp = !scalp_samp.empty()
                               ? scalp_samp.sample(seed, f_pos, f_nrm, atlas->follicles.data(), 0u)
                               : SurfaceSample{f_pos[scalp_verts[ui % scalp_verts.size()]], f_nrm[scalp_verts[ui % scalp_verts.size()]], 1.0f, scalp_verts[ui % scalp_verts.size()]};
          const V3 rp = (cfg.gather != GatherKind::None)
                            ? (smp.pos + smp.nrm * (0.00018f * h_scale))
                            : (smp.pos - smp.nrm * (0.00055f * h_scale));
          build_scalp_spine(smp.ref_vi, rp, seed, false, 0.58f, spine);
          const uint8_t s_mat = pick_strand_mat(seed, rp, false);
          emit_tapered_strand_tube(
              scalp_mesh, spine, cfg.strand_rad_m * (cfg.gather != GatherKind::None ? 1.18f : 0.96f) * shaft_scale * h_scale,
              cfg.ribbon_aspect * (cfg.gather != GatherKind::None ? 1.52f : 1.24f),
              s_mat, 4u, 4u, 1.0f, 0.22f, 0.56f, rand_signed(seed + 11u) * 0.07f);
          ++res.scalp_strands;
        }

        // Layer B: ~460 Coherent Barycentric Guide Locks each spawning 9 ultra-fine child strands with secondary tip breakup!
        // Stage 4.32 Hairline 3.0: organic frontal root setback, deeper dermal embed & tapered frontal lock radius
        // eliminate ALL comb-tooth alignment along the anterior forehead hairline!
        const size_t n_guides = static_cast<size_t>(std::max(200.0f, 460.0f * dens_sc));
        constexpr int kChildrenPerGuide = 9;
        std::vector<V3> guide_spine, child_spine;
        for (size_t gi = 0; gi < n_guides; ++gi) {
          const uint32_t gseed = 0xC10Du + static_cast<uint32_t>(gi * 2246822519u);
          const auto smp = !scalp_samp.empty()
                               ? scalp_samp.sample(gseed, f_pos, f_nrm, atlas->follicles.data(), 0u)
                               : SurfaceSample{f_pos[scalp_verts[(gi + n_under) % scalp_verts.size()]], f_nrm[scalp_verts[(gi + n_under) % scalp_verts.size()]], 1.0f, scalp_verts[(gi + n_under) % scalp_verts.size()]};
          const float front_edge = (1.0f - smoothstep01(0.46f, 0.82f, smp.weight_01)) *
                                   smoothstep01(head_c.z + 0.014f * h_scale, head_c.z + 0.056f * h_scale, smp.pos.z);
          const V3 back_dir = norm3(V3{0.0f, 0.22f, -0.97f} - smp.nrm * dot3(V3{0.0f, 0.22f, -0.97f}, smp.nrm));
          const float setback_m = front_edge * (0.0018f + 0.0042f * rand01(gseed + 29u)) * h_scale;
          const float sink_m = (0.0009f + 0.00055f * front_edge) * h_scale;
          V3 g_root = smp.pos + back_dir * setback_m - smp.nrm * sink_m;
          build_scalp_spine(smp.ref_vi, g_root, gseed, false, 1.0f, guide_spine);
          if (guide_spine.size() < 3u) continue;
          if (cfg.gather == GatherKind::None) {
            apply_xpbd_to_spine(guide_spine, gseed, 0.85f + 0.35f * eff_curl);
          }

          const size_t gn = guide_spine.size();
          const float clump_rad = (0.0038f + 0.0022f * rand01(gseed + 19u)) * (1.0f - 0.38f * hair_wet) *
                                  (1.0f - 0.36f * front_edge) * h_scale;
          const float lock_twist = rand_signed(gseed + 23u) * (0.65f + 1.45f * eff_curl);
          for (int ci = 0; ci < kChildrenPerGuide; ++ci) {
            const uint32_t cseed = gseed ^ static_cast<uint32_t>((ci + 1) * 374761393u);
            const bool is_fly = (ci >= kChildrenPerGuide - 2 && rand01(cseed + 4u) < cfg.flyaway_frac * 2.1f);
            const float ca0 = (static_cast<float>(ci) + rand01(cseed + 1u) * 0.85f) /
                              static_cast<float>(kChildrenPerGuide) * 2.0f * kPi;
            const float cr0 = clump_rad * (0.32f + 0.68f * std::sqrt(rand01(cseed + 2u)));
            const float len_frac = is_fly ? 1.0f : (0.84f + 0.16f * rand01(cseed + 3u));
            const float child_lum = rand_signed(cseed + 7u) * 0.13f;
            // Subtle secondary sub-clump split near tips (feathers locks into fine salon wisps instead of blunt ends!)
            const float tip_splay = rand_signed(cseed + 13u) * 0.0016f * h_scale;

            child_spine.clear();
            child_spine.reserve(gn);
            for (size_t k = 0; k < gn; ++k) {
              const float t = static_cast<float>(k) / static_cast<float>(gn - 1u);
              const V3 tang = norm3((k == 0u) ? (guide_spine[1] - guide_spine[0])
                                              : ((k + 1u == gn) ? (guide_spine[gn - 1u] - guide_spine[gn - 2u])
                                                                : (guide_spine[k + 1u] - guide_spine[k - 1u])));
              const V3 rad_n = norm3(guide_spine[k] - head_c);
              const V3 b_lat = norm3(cross3(tang, rad_n));
              const V3 b_nrm = norm3(cross3(b_lat, tang));

              const float clump_env = is_fly ? (0.85f + 0.72f * t) : (1.0f - 0.72f * std::pow(t, 0.84f));
              const float ang = ca0 + lock_twist * t;
              const float r_lat = cr0 * clump_env * 1.15f;
              const float r_rad = cr0 * clump_env * 0.60f;
              const float splay_t = smoothstep01(0.60f, 1.0f, t);
              V3 q = guide_spine[k] + b_lat * (std::cos(ang) * r_lat + tip_splay * splay_t) +
                     b_nrm * ((std::sin(ang) * r_rad) + (is_fly ? 0.0028f * std::sin(t * kPi) * h_scale : 0.0f));
              if (k > 0u && len_frac < 0.99f) {
                q = guide_spine[k - 1u] + (q - guide_spine[k - 1u]) * len_frac;
              }
              if (q.y > head_c.y - 0.130f * h_scale) {
                q = deflect_around_auricles(q);
                q = collider.push_outside(q, (k == 0u ? 0.0002f : 0.0014f) * h_scale);
              }
              child_spine.push_back(q);
            }
            const uint8_t c_mat = pick_strand_mat(cseed, child_spine[0], false);
            const float r_child = cfg.strand_rad_m * (is_fly ? 0.22f : (0.34f + 0.12f * rand01(cseed + 9u))) *
                                  (1.0f - 0.26f * front_edge) * shaft_scale * h_scale;
            emit_tapered_strand_tube(
                scalp_mesh, child_spine, r_child, is_fly ? 1.0f : 1.32f, c_mat, 4u, 4u, 1.0f,
                0.22f, is_fly ? 0.94f : 0.86f, child_lum);
            ++res.scalp_strands;
          }
        }

        // Layer B2 (Stage 4.21 + 4.37 Narrow Natural Parting Seam): 540 crossing parting-zone root ribbons
        // Guarantees a realistic 2-3 mm crown parting with ZERO bald pink stripe even on wet hair (`sheet7C`/`sheet17`)!
        if (!parting_samp.empty()) {
          const size_t n_part = static_cast<size_t>(std::max(180.0f, 540.0f * dens_sc));
          for (size_t pi = 0; pi < n_part; ++pi) {
            const uint32_t pseed = 0x9A87u + static_cast<uint32_t>(pi * 2654435761u);
            const auto smp = parting_samp.sample(pseed, f_pos, f_nrm, atlas->follicles.data(), 0u);
            // Pull roots smoothly toward the parting centerline so dense overlapping roots close the bald gap!
            const float pull_x = cfg.part_x * h_scale + (smp.pos.x - cfg.part_x * h_scale) * 0.42f +
                                 rand_signed(pseed + 9u) * 0.0022f * h_scale;
            V3 rp{pull_x, smp.pos.y, smp.pos.z};
            rp = collider.push_outside(rp, -0.00045f * h_scale);
            build_scalp_spine(smp.ref_vi, rp, pseed, false, 0.38f + 0.22f * rand01(pseed + 3u), spine);
            const uint8_t p_mat = pick_strand_mat(pseed, rp, false);
            emit_tapered_strand_tube(
                scalp_mesh, spine, cfg.strand_rad_m * (0.56f + 0.18f * rand01(pseed + 5u)) * shaft_scale * h_scale,
                1.68f, p_mat, 4u, 4u, 1.0f, 0.22f, 0.72f, rand_signed(pseed + 7u) * 0.08f);
            ++res.scalp_strands;
          }
        }

        // Layer B3 (Stage 4.33 Dense Silky Frontal Hairline Feather Band):
        // 1,100 overlapping fine root-feathered ribbons across the anterior hairline eliminate ALL "barcode teeth"
        // gaps on pulled-back ponytails (Hannah), buns (Anna) & wet hair without any polygon wig-cap seam!
        if (!hairline_samp.empty()) {
          const size_t n_front = static_cast<size_t>(std::max(260.0f, 1100.0f * dens_sc));
          for (size_t fi = 0; fi < n_front; ++fi) {
            const uint32_t fseed = 0xF10Du + static_cast<uint32_t>(fi * 2246822519u);
            const auto smp = hairline_samp.sample(fseed, f_pos, f_nrm, atlas->follicles.data(), 0u);
            const V3 back_t = norm3(V3{0.0f, 0.18f, -0.98f} - smp.nrm * dot3(V3{0.0f, 0.18f, -0.98f}, smp.nrm));
            const float jitter_b = rand01(fseed + 13u) * 0.0045f * h_scale;
            const V3 rp = smp.pos + back_t * jitter_b - smp.nrm * (0.00085f * h_scale);
            build_scalp_spine(smp.ref_vi, rp, fseed, false, 0.48f + 0.24f * rand01(fseed + 3u), spine);
            const uint8_t f_mat = pick_strand_mat(fseed, rp, false);
            const float f_rad = cfg.strand_rad_m * (0.28f + 0.16f * rand01(fseed + 5u)) * shaft_scale * h_scale;
            emit_tapered_strand_tube(
                scalp_mesh, spine, f_rad, 1.65f, f_mat, 4u, 4u, 1.0f,
                0.20f, 0.68f, rand_signed(fseed + 7u) * 0.09f);
            ++res.scalp_strands;
          }
        }

        // Layer C (Stage 4.38 Hairline 3.5): 780 ultra-fine 5-point wispy curved frontal/temporal baby hairs
        // with natural lateral S-sweep breaking up the straight hairline border seamlessly!
        if (!hairline_samp.empty()) {
          const size_t n_baby = static_cast<size_t>(std::max(180.0f, 780.0f * dens_sc));
          for (size_t bi = 0; bi < n_baby; ++bi) {
            const uint32_t bseed = 0xBABEu + static_cast<uint32_t>(bi * 3266489917u);
            const auto smp = hairline_samp.sample(bseed, f_pos, f_nrm, atlas->follicles.data(), 0u);
            const float wave_jit = std::sin(smp.pos.x * 115.0f) * 0.0022f * h_scale;
            const V3 r0 = smp.pos + V3{0.0f, wave_jit, 0.0f} - smp.nrm * (0.00028f * h_scale);
            const float sx = std::tanh((r0.x - cfg.part_x * h_scale) / (0.014f * h_scale));
            const V3 flow_raw = (cfg.gather != GatherKind::None)
                                    ? norm3(norm3(tie_pt - r0) * 0.72f + V3{sx * 0.52f, -0.18f, -0.35f} * 0.28f)
                                    : V3{sx * 0.48f - cfg.sweep_side * 0.35f + rand_signed(bseed + 3u) * 0.24f,
                                         0.16f - 0.18f * cfg.gravity + rand_signed(bseed + 8u) * 0.14f,
                                         -0.84f - 0.25f * cfg.sweep_back};
            const V3 tang = norm3(flow_raw - smp.nrm * dot3(flow_raw, smp.nrm));
            const V3 lat_b = norm3(cross3(tang, smp.nrm));
            const float blen = (0.0045f + 0.0115f * rand01(bseed + 4u)) * h_scale;
            const float scurve = rand_signed(bseed + 6u) * 0.0024f * h_scale;
            spine.clear();
            for (int k = 0; k <= 4; ++k) {
              const float u = static_cast<float>(k) / 4.0f;
              V3 q = r0 + tang * (blen * u) + lat_b * (scurve * std::sin(u * 1.45f * kPi)) +
                     smp.nrm * (0.00040f * std::sin(u * kPi) * h_scale);
              q = collider.push_outside(q, 0.00024f * h_scale);
              spine.push_back(q);
            }
            const uint8_t b_mat = pick_strand_mat(bseed, r0, false);
            const float b_rad = (0.000078f + 0.000042f * rand01(bseed + 10u)) * shaft_scale * h_scale;
            emit_tapered_strand_tube(
                scalp_mesh, spine, b_rad, 1.05f, b_mat, 4u, 4u, 1.0f,
                0.24f, 0.64f, rand_signed(bseed + 5u) * 0.08f);
            ++res.scalp_strands;
          }
        }

        // Layer C2 (Stage 4.35 Pre-Auricular Sideburn & Temple Taper Wisps):
        // 180 fine downward-sweeping pre-auricular strands dissolve the vertical temple-to-ear gap on pulled-back
        // ponytails, buns & short cuts while staying strictly clear of the pinna/tragus!
        {
          std::vector<uint32_t> temp_verts;
          temp_verts.reserve(256u);
          for (size_t i = 0; i < nv; ++i) {
            if (is_in_auricle_exclusion(static_cast<uint32_t>(i))) continue;
            const V3& p = f_pos[i];
            if (std::fabs(p.x) > 0.054f * h_scale &&
                p.y >= ear_min_y + 0.014f * h_scale && p.y <= ear_max_y + 0.026f * h_scale &&
                p.z >= ear_z_ant + 0.004f * h_scale && p.z <= ear_z_ant + 0.030f * h_scale &&
                atlas->follicles[i * 4u] >= 48u) {
              temp_verts.push_back(static_cast<uint32_t>(i));
            }
          }
          if (!temp_verts.empty()) {
            const size_t n_temp = static_cast<size_t>(std::max(60.0f, 180.0f * dens_sc));
            for (size_t ti = 0; ti < n_temp; ++ti) {
              const uint32_t tseed = 0x51DEu + static_cast<uint32_t>(ti * 2654435761u);
              const uint32_t vi = temp_verts[(ti * 374761393u) % temp_verts.size()];
              const V3 rn = f_nrm[vi];
              const V3 ju = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
              const V3 jv = norm3(cross3(rn, ju));
              const V3 r0 = f_pos[vi] + ju * (rand_signed(tseed + 1u) * 0.0022f * h_scale) +
                            jv * (rand_signed(tseed + 2u) * 0.0026f * h_scale) - rn * (0.00020f * h_scale);
              const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
              // Sweep strictly DOWNWARD in front of the tragus (NEVER backward over the upper ear helix on `sheet8A`!)
              const V3 raw_dir = norm3(V3{sx * 0.05f, -0.95f, -0.18f});
              const V3 tang = norm3(raw_dir - rn * dot3(raw_dir, rn));
              const V3 lat = norm3(cross3(tang, rn));
              const float tlen = (0.008f + 0.012f * rand01(tseed + 3u)) * h_scale;
              const float sway = rand_signed(tseed + 4u) * 0.0014f * h_scale;
              spine.clear();
              for (int k = 0; k <= 4; ++k) {
                const float u = static_cast<float>(k) / 4.0f;
                V3 q = r0 + tang * (tlen * u) + lat * (sway * std::sin(u * kPi)) +
                       rn * (0.00045f * std::sin(u * kPi) * h_scale);
                if (q.z < ear_z_ant + 0.0035f * h_scale) q.z = ear_z_ant + 0.0035f * h_scale;
                q = collider.push_outside(q, 0.00032f * h_scale);
                q = deflect_around_auricles(q);
                spine.push_back(q);
              }
              const uint8_t t_mat = pick_strand_mat(tseed, r0, false);
              const float t_rad = (0.000090f + 0.000048f * rand01(tseed + 5u)) * shaft_scale * h_scale;
              emit_tapered_strand_tube(
                  scalp_mesh, spine, t_rad, 1.15f, t_mat, 4u, 4u, 1.0f,
                  0.20f, 0.64f, rand_signed(tseed + 6u) * 0.08f);
              ++res.scalp_strands;
            }
          }
        }
      }
    }

    // 1B. Sculpted Cascading High Ponytail (`#07 Hannah Moeller`) OR Coiled Low Chignon Bun (`#05 Anna Hartmann`)!
    if (cfg.gather == GatherKind::HighPonytail) {
      // Sculpted dark matte elastic fabric hair-tie band cinched cleanly around the ponytail root!
      {
        std::vector<V3> band_sp;
        constexpr int kBR = 20;
        const float r_maj = 0.0175f * h_scale;
        for (int bi = 0; bi <= kBR; ++bi) {
          const float a = 2.0f * kPi * static_cast<float>(bi) / static_cast<float>(kBR);
          band_sp.push_back(tie_pt + V3{std::cos(a) * r_maj, std::sin(a) * r_maj * 0.94f, -0.004f * h_scale});
        }
        emit_tapered_strand_tube(
            scalp_mesh, band_sp, 0.0042f * h_scale, 1.35f,
            static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), 4u, 4u, 1.0f, 0.18f, 0.22f, 0.0f);
      }
      const size_t n_tail = static_cast<size_t>(std::max(100.0f, 260.0f * dens_sc));
      std::vector<V3> spine;
      for (size_t ti = 0; ti < n_tail; ++ti) {
        const uint32_t seed = 0x51A7u + static_cast<uint32_t>(ti * 374761393u);
        const float ang = rand01(seed + 1u) * 2.0f * kPi;
        const float rr = std::sqrt(rand01(seed + 2u)) * 0.015f * h_scale;
        const V3 r0 = tie_pt + V3{std::cos(ang) * rr, std::sin(ang) * rr, 0.0f};
        const float t_len = (0.20f + 0.09f * rand01(seed + 3u)) * h_scale;
        const float flare = (0.016f + 0.025f * rand01(seed + 4u)) * h_scale;
        const float w_ph = rand01(seed + 5u) * 2.0f * kPi;
        constexpr int kTS = 11;
        spine.clear();
        spine.reserve(kTS + 1);
        for (int k = 0; k <= kTS; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kTS);
          // Graceful ballistic arc out of elastic band -> cascading freely behind occiput & upper neck!
          const float y_drop = -t_len * std::pow(u, 1.38f) + 0.018f * h_scale * std::sin(u * kPi) * (1.0f - u);
          const float z_out = -(0.042f * std::pow(u, 0.55f) + 0.015f * u) * h_scale;
          const float spread = flare * std::sin(std::min(1.0f, u * 1.25f) * 0.5f * kPi);
          const float wave_x = std::sin(u * 3.0f * kPi + w_ph) * 0.0055f * h_scale * u;
          V3 q = r0 + V3{std::cos(ang) * spread + wave_x, y_drop, z_out + std::sin(ang) * spread * 0.45f};
          if (q.y > head_c.y - 0.13f * h_scale) q = collider.push_outside(q, 0.004f * h_scale);
          spine.push_back(q);
        }
        // Cascading ponytail physically sways in wind, tilts along real world gravity & drapes over neck/shoulders!
        apply_xpbd_to_spine(spine, seed, 0.42f);
        const uint8_t s_mat = pick_strand_mat(seed, tie_pt, false);
        const bool tail_fly = (ti % 9u == 0u);
        emit_tapered_strand_tube(
            scalp_mesh, spine, (tail_fly ? 0.0010f : 0.0018f) * shaft_scale * h_scale,
            tail_fly ? 1.0f : 1.45f, s_mat, 4u, 3u, 0.70f,
            0.44f, 0.94f, rand_signed(seed + 7u) * 0.10f);
        ++res.scalp_strands;
      }
    } else if (cfg.gather == GatherKind::LowBun) {
      // Soft coiled chignon bun at low nape with authentic silver-grey streaks (`#05 Anna Hartmann`)
      const size_t n_bun = static_cast<size_t>(std::max(85.0f, 220.0f * dens_sc));
      const V3 bun_c = tie_pt + V3{0.0f, -0.006f * h_scale, -0.024f * h_scale};
      std::vector<V3> spine;
      for (size_t bi = 0; bi < n_bun; ++bi) {
        const uint32_t seed = 0xB041u + static_cast<uint32_t>(bi * 668265263u);
        const float th0 = rand01(seed + 1u) * 2.0f * kPi;
        const float r_major = (0.014f + 0.024f * rand01(seed + 2u)) * h_scale;
        const float z_layer = rand_signed(seed + 3u) * 0.014f * h_scale;
        const float arc_span = (1.1f + 1.4f * rand01(seed + 4u)) * kPi;
        constexpr int kBS = 10;
        spine.clear();
        spine.reserve(kBS + 1);
        for (int k = 0; k <= kBS; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kBS);
          const float a = th0 + u * arc_span;
          const float rm = r_major * (0.85f + 0.25f * std::sin(u * kPi));
          const V3 q = bun_c + V3{std::cos(a) * rm * 1.15f, std::sin(a) * rm * 0.92f,
                                  z_layer - 0.012f * h_scale * std::sin(u * kPi)};
          spine.push_back(q);
        }
        const uint8_t s_mat = pick_strand_mat(seed, bun_c, false);
        emit_tapered_strand_tube(
            scalp_mesh, spine, 0.0020f * shaft_scale * h_scale, 1.55f, s_mat, 4u, 3u, 0.85f,
            0.42f, 0.86f, rand_signed(seed + 6u) * 0.11f);
        ++res.scalp_strands;
      }
    } else if (cfg.gather == GatherKind::HighMessyBun) {
      // Sculpted high messy top-knot bun + playful flyaway crown loops (`S2 #01 Katja Lindemann`)
      const size_t n_bun = static_cast<size_t>(std::max(100.0f, 260.0f * dens_sc));
      const V3 bun_c = tie_pt + V3{0.0f, 0.022f * h_scale, -0.006f * h_scale};
      std::vector<V3> spine;
      for (size_t bi = 0; bi < n_bun; ++bi) {
        const uint32_t seed = 0xB071u + static_cast<uint32_t>(bi * 668265263u);
        const bool is_loop = (bi % 6u == 0u);
        const float th0 = rand01(seed + 1u) * 2.0f * kPi;
        const float r_major = (is_loop ? (0.028f + 0.022f * rand01(seed + 2u))
                                       : (0.012f + 0.024f * rand01(seed + 2u))) * h_scale;
        const float y_layer = rand_signed(seed + 3u) * 0.020f * h_scale;
        const float arc_span = (1.15f + 1.35f * rand01(seed + 4u)) * kPi;
        constexpr int kBS = 10;
        spine.clear();
        spine.reserve(kBS + 1);
        for (int k = 0; k <= kBS; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kBS);
          const float a = th0 + u * arc_span;
          const float rm = r_major * (0.82f + 0.30f * std::sin(u * kPi));
          const V3 q = bun_c + V3{std::cos(a) * rm * 1.12f,
                                  y_layer + (is_loop ? 0.014f : 0.007f) * h_scale * std::sin(u * kPi),
                                  std::sin(a) * rm * 1.05f};
          spine.push_back(q);
        }
        const uint8_t s_mat = pick_strand_mat(seed, bun_c, false);
        emit_tapered_strand_tube(
            scalp_mesh, spine, (is_loop ? 0.0012f : 0.0020f) * shaft_scale * h_scale,
            is_loop ? 1.15f : 1.55f, s_mat, 4u, 4u, 1.0f,
            0.38f, 0.88f, rand_signed(seed + 6u) * 0.12f);
        ++res.scalp_strands;
      }
    } else if (cfg.gather == GatherKind::SideBraid) {
      // Sculpted 3-strand interlocking copper plait draped forward over RIGHT shoulder onto chest (`S2 #05 Sabine`)!
      constexpr int kBraidSteps = 32;
      constexpr int kSubPerStrand = 26;
      const V3 br_start = head_c + V3{-0.068f * h_scale, -0.064f * h_scale, -0.036f * h_scale};
      const float br_len = 0.34f * h_scale;
      auto braid_center = [&](float u) -> V3 {
        // Sweeps gracefully from behind right ear -> forward over right clavicle -> hanging vertically on right chest!
        const float x = br_start.x - (0.042f * std::sin(std::min(1.0f, u * 1.6f) * 0.5f * kPi) - 0.016f * u) * h_scale;
        const float y = br_start.y - br_len * u;
        const float z = br_start.z + (0.148f * smoothstep01(0.0f, 0.42f, u) + 0.018f * std::sin(u * kPi)) * h_scale;
        return {x, y, z};
      };
      std::vector<V3> spine;
      for (int plait = 0; plait < 3; ++plait) {
        const float ph0 = static_cast<float>(plait) * (2.0f * kPi / 3.0f);
        for (int si = 0; si < kSubPerStrand; ++si) {
          const uint32_t seed = 0xB8A1u + static_cast<uint32_t>((plait * 64 + si) * 374761393u);
          const float sub_a = rand01(seed + 1u) * 2.0f * kPi;
          const float sub_r = std::sqrt(rand01(seed + 2u)) * 0.0052f * h_scale;
          const bool is_wisp = (si % 8 == 0);
          spine.clear();
          spine.reserve(kBraidSteps + 1);
          for (int k = 0; k <= kBraidSteps; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kBraidSteps);
            const V3 c = braid_center(u);
            const float taper = 1.0f - 0.52f * u;
            const float amp_x = 0.0125f * taper * h_scale;
            const float amp_z = 0.0072f * taper * h_scale;
            const float cycles = 8.5f * 2.0f * kPi * u + ph0;
            // Classic figure-8 3-strand weave cross-section (`sin(cycles)` x `sin(2*cycles)`)
            const float ox = std::sin(cycles) * amp_x + std::cos(sub_a) * sub_r * taper;
            const float oz = std::sin(2.0f * cycles) * amp_z + std::sin(sub_a) * sub_r * taper;
            const float tassel = smoothstep01(0.84f, 1.0f, u) * 0.011f * h_scale;
            V3 q = c + V3{ox + std::cos(sub_a) * tassel, 0.0f, oz + std::sin(sub_a) * tassel};
            if (is_wisp) {
              q.x += std::sin(u * 14.0f + sub_a) * 0.0032f * h_scale;
            }
            spine.push_back(q);
          }
          const uint8_t s_mat = pick_strand_mat(seed, br_start, false);
          emit_tapered_strand_tube(
              scalp_mesh, spine, (is_wisp ? 0.0009f : 0.0022f) * shaft_scale * h_scale,
              is_wisp ? 1.05f : 1.55f, s_mat, 2u, 3u, 0.65f,
              0.38f, 0.90f, rand_signed(seed + 5u) * 0.11f);
          ++res.scalp_strands;
        }
      }
      // Subtle dark elastic tie cinched right above the braid tassel (`u = 0.85`)
      {
        const V3 bc = braid_center(0.85f);
        std::vector<V3> band;
        for (int bi = 0; bi <= 14; ++bi) {
          const float a = 2.0f * kPi * static_cast<float>(bi) / 14.0f;
          band.push_back(bc + V3{std::cos(a) * 0.0085f * h_scale, 0.0f, std::sin(a) * 0.0075f * h_scale});
        }
        emit_tapered_strand_tube(
            scalp_mesh, band, 0.0028f * h_scale, 1.25f,
            static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), 2u, 2u, 1.0f, 0.20f, 0.25f, 0.0f);
      }
    }

    // 1C (Stage 4.21 Hair 2.0): Soft delicate face-framing temple wisps for gathered styles (Hannah ponytail & Anna bun!)
    if (!opt.preserve_morph_topology && cfg.gather != GatherKind::None) {
      std::vector<V3> wisp_sp;
      for (int side = 0; side < 2; ++side) {
        const float s = (side == 0) ? 1.0f : -1.0f;
        for (int wi = 0; wi < 7; ++wi) {
          const uint32_t wseed = 0xFA5Eu + static_cast<uint32_t>((side * 16 + wi) * 668265263u);
          const float fw = static_cast<float>(wi) / 6.0f;
          const V3 root_w{
              s * (ear_x_root - 0.006f * h_scale + rand_signed(wseed + 1u) * 0.003f * h_scale),
              ear_max_y + (0.008f + 0.014f * fw) * h_scale,
              ear_z_ant + (0.008f + 0.010f * rand01(wseed + 2u)) * h_scale,
          };
          const float wlen = (0.042f + 0.032f * rand01(wseed + 3u)) * h_scale;
          const float wph = rand01(wseed + 4u) * 2.0f * kPi;
          wisp_sp.clear();
          constexpr int kWS = 8;
          for (int k = 0; k <= kWS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kWS);
            V3 q = root_w + V3{
                s * (0.0022f * std::sin(u * kPi) + 0.0014f * std::sin(u * 2.4f * kPi + wph)) * h_scale,
                -wlen * u,
                (0.0065f * std::sin(u * kPi * 0.85f) - 0.0040f * u * u) * h_scale,
            };
            q = collider.push_outside(q, (0.0012f + 0.0022f * u) * h_scale);
            wisp_sp.push_back(q);
          }
          const uint8_t w_mat = pick_strand_mat(wseed, root_w, false);
          emit_tapered_strand_tube(
              scalp_mesh, wisp_sp, 0.00024f * shaft_scale * h_scale, 1.12f, w_mat, 4u, 4u, 1.0f,
              0.24f, 0.88f, rand_signed(wseed + 5u) * 0.09f);
          ++res.scalp_strands;
        }
      }
    }

    // Architectural guarantee: ensure ZERO scalp hair/cap vertices ever dip inside the endocranial core of `Head`
    // (covers every hairline taper, ponytail child root, and age/sex skull variation with a 2% safety buffer!).
    for (const auto& sp : skel.parts) {
      if (sp.name != "Head" || sp.positions.empty()) continue;
      V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
      for (size_t i = 0; i + 2u < sp.positions.size(); i += 3u) {
        hmn.x = std::min(hmn.x, sp.positions[i]);      hmx.x = std::max(hmx.x, sp.positions[i]);
        hmn.y = std::min(hmn.y, sp.positions[i + 1u]); hmx.y = std::max(hmx.y, sp.positions[i + 1u]);
        hmn.z = std::min(hmn.z, sp.positions[i + 2u]); hmx.z = std::max(hmx.z, sp.positions[i + 2u]);
      }
      const V3 hc = (hmn + hmx) * 0.5f;
      const float rx = std::max(0.042f, 0.39f * (hmx.x - hmn.x));
      const float ry = std::max(0.042f, 0.39f * (hmx.y - hmn.y));
      const float rz = std::max(0.042f, 0.39f * (hmx.z - hmn.z));
      for (size_t i = 0; i + 2u < scalp_mesh.positions.size(); i += 3u) {
        const float dx = (scalp_mesh.positions[i] - hc.x) / rx;
        const float dy = (scalp_mesh.positions[i + 1u] - hc.y) / ry;
        const float dz = (scalp_mesh.positions[i + 2u] - hc.z) / rz;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < 1.0f) {
          const float inv = 1.02f / std::max(std::sqrt(d2), 1e-4f);
          scalp_mesh.positions[i]      = hc.x + dx * inv * rx;
          scalp_mesh.positions[i + 1u] = hc.y + dy * inv * ry;
          scalp_mesh.positions[i + 2u] = hc.z + dz * inv * rz;
        }
      }
      break;
    }

    // Stage 4.35 Physical 3D Hair Canopy Volume Self-Shadowing Pass (O(N), 100% topology-invariant):
    // Measures outermost canopy shell radius per spherical solid-angle bin around `collider.center` so deep inner
    // locks, skull-hugging roots, parting seams & posterior nape crevices carry rich deep optical-depth occlusion
    // while sunlit outer canopy crowns remain bright and luminous!
    {
      constexpr int kCPhi = HeadSurfaceCollider::kPhi;
      constexpr int kCTh = HeadSurfaceCollider::kTheta;
      std::array<float, kCPhi * kCTh> r_canopy{};
      r_canopy.fill(0.0f);
      const size_t snv = scalp_mesh.positions.size() / 3u;
      for (size_t i = 0; i < snv; ++i) {
        const V3 p{scalp_mesh.positions[i * 3u], scalp_mesh.positions[i * 3u + 1u], scalp_mesh.positions[i * 3u + 2u]};
        const V3 d = p - collider.center;
        const float r = len3(d);
        if (r < 1e-4f) continue;
        const float ph = std::atan2(d.x, d.z);
        const float th = std::acos(clampf(d.y / r, -1.0f, 1.0f));
        const int ip = std::clamp(static_cast<int>((ph + kPi) / (2.0f * kPi) * static_cast<float>(kCPhi)), 0, kCPhi - 1);
        const int it = std::clamp(static_cast<int>(th / kPi * static_cast<float>(kCTh)), 0, kCTh - 1);
        float& cell = r_canopy[static_cast<size_t>(it * kCPhi + ip)];
        if (r > cell) cell = r;
      }
      for (size_t i = 0; i < snv && i < scalp_mesh.vertex_ao.size(); ++i) {
        const V3 p{scalp_mesh.positions[i * 3u], scalp_mesh.positions[i * 3u + 1u], scalp_mesh.positions[i * 3u + 2u]};
        const V3 d = p - collider.center;
        const float r = len3(d);
        if (r < 1e-4f) continue;
        const V3 dir = d * (1.0f / r);
        const float ph = std::atan2(dir.x, dir.z);
        const float th = std::acos(clampf(dir.y, -1.0f, 1.0f));
        const int ip = std::clamp(static_cast<int>((ph + kPi) / (2.0f * kPi) * static_cast<float>(kCPhi)), 0, kCPhi - 1);
        const int it = std::clamp(static_cast<int>(th / kPi * static_cast<float>(kCTh)), 0, kCTh - 1);
        const float r_out = r_canopy[static_cast<size_t>(it * kCPhi + ip)];
        const float r_surf = collider.query_radius(dir);
        const float depth_in = std::max(0.0f, r_out - r);
        const float h_skull = std::max(0.0f, r - r_surf);
        const float canopy_vis = std::exp(-depth_in / std::max(0.004f, 0.0115f * h_scale));
        const float skull_vis = 0.60f + 0.40f * smoothstep01(0.0005f * h_scale, 0.0085f * h_scale, h_skull);
        const float nape_vis = 1.0f - 0.30f * smoothstep01(0.15f, -0.58f, dir.y);
        const float ao_old = static_cast<float>(scalp_mesh.vertex_ao[i]) / 255.0f;
        const float ao_new = clampf(ao_old * (0.36f + 0.64f * canopy_vis) * skull_vis * nape_vis, 0.14f, 0.98f);
        scalp_mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao_new * 255.0f), 36L, 250L));
      }
    }

    res.total_vertices_added += scalp_mesh.positions.size() / 3u;
    res.total_triangles_added += scalp_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(scalp_mesh));
  }

  // ============================================================================================
  // 2. `Hair_Eyebrows` — Bilateral Directional Superciliary Arches (Respects Maxim Eyebrow Scar!)
  // ============================================================================================
  if (opt.include_eyebrows) {
    ProceduralBoneMesh brow_mesh{};
    brow_mesh.fma_id = "FMA54237";
    brow_mesh.name = "Hair_Eyebrows";
    brow_mesh.material = BoneMaterialKind::HairStrand;
    brow_mesh.hounsfield_units = 62.0f;

    // Stage 4.15 (v123) Continuous Barycentric 3-Zone Anatomical Eyebrows (ZERO vertex-clumping polka dots!)
    std::vector<uint32_t> brow_verts;
    brow_verts.reserve(512u);
    const float eye_y_ref = 0.5f * (atlas->lm_female.eye_l[1] + atlas->lm_female.eye_r[1]) * h_scale;
    TriSurfaceSampler brow_samp{};
    if (opt.preserve_morph_topology) {
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->follicles[i * 4u + 1u] < 118u) continue;
        const float ax = std::fabs(f_pos[i].x);
        const float t_b = clamp01((ax - 0.011f * h_scale) / (0.036f * h_scale));
        const float arch_y = eye_y_ref + (0.0165f + 0.0045f * std::sin(t_b * kPi * 0.82f) - 0.0022f * t_b * t_b) * h_scale;
        const float half_h = (is_male ? 0.0044f : 0.0033f) * (1.0f - 0.58f * t_b * t_b) * h_scale;
        if (std::fabs(f_pos[i].y - arch_y) <= half_h + 0.0020f * h_scale) {
          brow_verts.push_back(static_cast<uint32_t>(i));
        }
      }
      if (brow_verts.size() < 40u) {
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->follicles[i * 4u + 1u] >= 96u) brow_verts.push_back(static_cast<uint32_t>(i));
        }
      }
    } else {
      const size_t nt = face->indices.size() / 3u;
      for (size_t t = 0; t < nt; ++t) {
        const uint32_t a = face->indices[t * 3u], b = face->indices[t * 3u + 1u], c = face->indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        const float w_avg = (static_cast<float>(atlas->follicles[a * 4u + 1u]) +
                             static_cast<float>(atlas->follicles[b * 4u + 1u]) +
                             static_cast<float>(atlas->follicles[c * 4u + 1u])) / (3.0f * 255.0f);
        if (w_avg < 0.28f) continue;
        const V3 ctr = (f_pos[a] + f_pos[b] + f_pos[c]) * (1.0f / 3.0f);
        const float ax = std::fabs(ctr.x);
        if (ax < 0.010f * h_scale || ax > 0.052f * h_scale) continue;
        const float t_b = clamp01((ax - 0.011f * h_scale) / (0.037f * h_scale));
        const float arch_y = eye_y_ref + (0.0165f + 0.0045f * std::sin(t_b * kPi * 0.82f) - 0.0022f * t_b * t_b) * h_scale;
        const float half_h = (is_male ? 0.0058f : 0.0046f) * (1.0f - 0.50f * t_b * t_b) * h_scale;
        if (std::fabs(ctr.y - arch_y) <= half_h + 0.0028f * h_scale) {
          brow_samp.add_tri(a, b, c, f_pos, 0.5f + w_avg);
        }
      }
    }
    const float scar_lv = opt.preserve_morph_topology ? 0.0f : clamp01(genotype.markings.eyebrow_scar_01);
    const size_t n_brows = static_cast<size_t>(std::max(
        280.0f, (opt.preserve_morph_topology ? 480.0f : (is_male ? 3200.0f : 2850.0f)) * dens_sc));
    if (!brow_verts.empty() || !brow_samp.empty()) {
      std::vector<V3> spine;
      for (size_t bi = 0; bi < n_brows; ++bi) {
        const uint32_t seed = 0xE7B0u + static_cast<uint32_t>(bi * 2246822519u);
        V3 r0{}, rn{};
        if (!brow_samp.empty()) {
          const auto smp = brow_samp.sample(seed, f_pos, f_nrm, atlas->follicles.data(), 1u);
          rn = smp.nrm;
          r0 = smp.pos + rn * (0.00010f * h_scale);
        } else {
          const uint32_t vi = brow_verts[(bi * 2654435761u) % brow_verts.size()];
          rn = f_nrm[vi];
          const V3 jit_u = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
          const V3 jit_v = norm3(cross3(rn, jit_u));
          r0 = f_pos[vi] + jit_u * (rand_signed(seed + 1u) * 0.0014f * h_scale) +
               jit_v * (rand_signed(seed + 2u) * 0.0011f * h_scale) + rn * (0.00014f * h_scale);
        }

        const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
        const float ax_01 = clamp01((std::fabs(r0.x) - 0.011f * h_scale) / (0.038f * h_scale));
        const float arch_y = eye_y_ref + (0.0165f + 0.0045f * std::sin(ax_01 * kPi * 0.82f) - 0.0022f * ax_01 * ax_01) * h_scale;
        const float half_h = (is_male ? 0.0054f : 0.0042f) * (1.0f - 0.52f * ax_01 * ax_01) * h_scale;
        const float dy_b = std::fabs(r0.y - arch_y);
        // Smooth organic rejection feathering along brow arch perimeter, medial glabella head,
        // AND clinical Hertoghe sign (geriatric lateral-third eyebrow attenuation in ages 70-95y!)
        if (!opt.preserve_morph_topology) {
          const float v_edge = clamp01(1.0f - (dy_b / std::max(0.0012f * h_scale, half_h * 1.18f)));
          const float med_fade = 0.42f + 0.58f * smoothstep01(0.0f, 0.22f, ax_01);
          const float tail_fade = (1.0f - 0.45f * smoothstep01(0.78f, 1.0f, ax_01)) *
                                  (1.0f - 0.78f * ger_thin * smoothstep01(0.44f, 0.90f, ax_01)) *
                                  (1.0f - 0.32f * ger_thin);
          if (rand01(seed + 13u) > v_edge * med_fade * tail_fade * 1.35f) continue;
        }

        // Natural follicle gap across Maxim Walter's healed diagonal left eyebrow scar (`x ~ +0.030`)!
        if (scar_lv > 0.15f && r0.x > 0.024f * h_scale && r0.x < 0.035f * h_scale) {
          const float scar_d = std::fabs((r0.x - 0.0295f * h_scale) * 0.78f + (r0.y - (head_c.y + 0.022f * h_scale)) * 0.62f);
          if (scar_d < 0.0024f * scar_lv * h_scale) continue;
        }

        // True 3-zone anatomical eyebrow convergence:
        //   Medial head -> steep upward-lateral; Central body -> upper/lower margins converge onto central spine;
        //   Lateral tail -> fine outward-downward taper!
        const float v_rel = clampf((r0.y - arch_y) / std::max(0.0012f * h_scale, half_h), -1.0f, 1.0f);
        float x_ang = sx * 0.94f;
        float y_ang = 0.0f;
        if (ax_01 < 0.20f) {
          const float u_m = ax_01 / 0.20f;
          x_ang = sx * (0.38f + 0.56f * u_m);
          y_ang = 0.94f - 0.64f * u_m - 0.16f * v_rel;
        } else if (ax_01 < 0.74f) {
          const float u_b = (ax_01 - 0.20f) / 0.54f;
          y_ang = (0.20f - 0.34f * u_b) - 0.44f * v_rel;
        } else {
          const float u_t = (ax_01 - 0.74f) / 0.26f;
          y_ang = -0.18f - 0.28f * u_t - 0.14f * v_rel;
        }
        const V3 raw_dir{x_ang, y_ang + rand_signed(seed + 3u) * 0.10f, -0.22f * ax_01};
        const V3 tang_dir = norm3(raw_dir - rn * dot3(raw_dir, rn) + rn * 0.035f);

        const float b_len = (is_male ? 0.0088f : 0.0074f) * (0.76f + 0.44f * rand01(seed + 4u)) *
                            (1.0f - 0.30f * ax_01) * (1.0f - 0.24f * ger_thin) * h_scale;
        spine.clear();
        for (int k = 0; k <= 3; ++k) {
          const float u = static_cast<float>(k) / 3.0f;
          const V3 q = r0 + tang_dir * (b_len * u) + rn * (0.00024f * std::sin(u * kPi) * h_scale);
          spine.push_back(q);
        }
        const uint8_t b_mat = pick_strand_mat(seed, r0, false);
        const float r_brow = (is_male ? 0.000126f : 0.000106f) * shaft_scale * h_scale;
        emit_tapered_strand_tube(
            brow_mesh, spine, r_brow, 1.05f, b_mat, 4u, 4u, 1.0f,
            0.18f, 0.44f, rand_signed(seed + 5u) * 0.07f);
        ++res.eyebrow_strands;
      }
    }

    res.total_vertices_added += brow_mesh.positions.size() / 3u;
    res.total_triangles_added += brow_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(brow_mesh));
  }

  // ============================================================================================
  // 3. `Hair_Eyelashes` — Curved Upper & Lower Palpebral Margin Lashes (Zero Cornea Clip!)
  // ============================================================================================
  if (opt.include_eyelashes) {
    ProceduralBoneMesh lash_mesh{};
    lash_mesh.fma_id = "FMA70752";
    lash_mesh.name = "Hair_Eyelashes";
    lash_mesh.material = BoneMaterialKind::HairStrand;
    lash_mesh.hounsfield_units = 60.0f;

    // Collect exact anterior palpebral eyelid margin vertices by choosing the lid-fissure closest vertex
    // per horizontal slice (eliminates stray lashes spawning below the lower lid rim!)
    std::vector<uint32_t> up_l, up_r, lo_l, lo_r;
    constexpr int kLashBins = 24;
    auto collect_margin = [&](bool is_upper, bool is_left, std::vector<uint32_t>& out_pool) {
      const float sx = is_left ? 1.0f : -1.0f;
      const float x0 = 0.017f * h_scale, x1 = 0.044f * h_scale;
      const float ey_ref = (is_left ? atlas->lm_female.eye_l[1] : atlas->lm_female.eye_r[1]) * h_scale;
      for (int b = 0; b < kLashBins; ++b) {
        const float bx0 = x0 + (x1 - x0) * static_cast<float>(b) / static_cast<float>(kLashBins);
        const float bx1 = x0 + (x1 - x0) * static_cast<float>(b + 1) / static_cast<float>(kLashBins);
        int32_t best_vi = -1;
        float best_score = 1e9f;
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->follicles[i * 4u + 2u] < 58u) continue;
          const float fx = atlas->pos_female[i * 3u] * h_scale * sx;
          if (fx < bx0 || fx > bx1) continue;
          const uint8_t w_up = atlas->facs_weights[i * 8u + 1u];
          const uint8_t w_lo = atlas->facs_weights[i * 8u + 2u];
          if (is_upper ? (w_up < w_lo) : (w_lo <= w_up)) continue;
          // Closest to the palpebral fissure (`ey_ref`) AND most anterior (`+z`) -> exact lid margin!
          const float dy_fiss = is_upper ? std::fabs(f_pos[i].y - (ey_ref + 0.0040f * h_scale))
                                         : std::fabs(f_pos[i].y - (ey_ref - 0.0040f * h_scale));
          const float sc = dy_fiss - (f_pos[i].z - atlas->lm_female.eye_l[2] * h_scale) * 0.25f;
          if (sc < best_score) {
            best_score = sc;
            best_vi = static_cast<int32_t>(i);
          }
        }
        if (best_vi >= 0) out_pool.push_back(static_cast<uint32_t>(best_vi));
      }
    };
    collect_margin(true, true, up_l);
    collect_margin(true, false, up_r);
    collect_margin(false, true, lo_l);
    collect_margin(false, false, lo_r);

    auto emit_lid_row = [&](const std::vector<uint32_t>& pool, bool is_upper, bool is_left) {
      if (pool.size() < 2u) return;
      const float sx = is_left ? 1.0f : -1.0f;
      // Stage 4.34 Organic Feathered Clumped Eyelashes 2.0:
      // 3 staggered upper lash rows (112/eye) grouped into soft 4-lash wispy feather clusters curving gracefully
      // FORWARD & laterally (ZERO stiff vertical comb!), plus delicate fine lower lashes (36/eye, ZERO black ticks!)
      const size_t n_l = static_cast<size_t>(std::max(
          20.0f, (opt.preserve_morph_topology ? (is_upper ? 64.0f : 28.0f) : (is_upper ? 112.0f : 36.0f)) * dens_sc));
      std::vector<V3> spine;
      for (size_t li = 0; li < n_l; ++li) {
        const uint32_t seed = 0xA1A5u + static_cast<uint32_t>((li + (is_upper ? 0u : 200u) + (is_left ? 0u : 400u)) * 3266489917u);
        const float u_jit = opt.preserve_morph_topology ? 0.0f : (rand_signed(seed + 11u) * 0.40f / static_cast<float>(n_l));
        const float u_pos = clamp01((static_cast<float>(li) + 0.5f) / static_cast<float>(n_l) + u_jit);
        const float f_idx = u_pos * static_cast<float>(pool.size() - 1u);
        const size_t i0 = std::min(pool.size() - 1u, static_cast<size_t>(f_idx));
        const size_t i1 = std::min(pool.size() - 1u, i0 + 1u);
        const float frac = f_idx - static_cast<float>(i0);
        const V3 r_base = f_pos[pool[i0]] * (1.0f - frac) + f_pos[pool[i1]] * frac;
        const float row_y = is_upper ? (static_cast<float>(li % 3u) * 0.00020f) * h_scale : 0.0f;
        const V3 r0 = r_base + V3{0.0f, row_y, 0.00035f * h_scale};
        // Outer lateral third lashes naturally peak longer & sweep gracefully outward (`lat_01 ~ 0.65..0.85`)
        const float lat_01 = u_pos;
        const float len_env = 0.52f + 0.52f * std::sin(std::pow(lat_01, 0.78f) * kPi * 0.92f);
        // Alternating primary long lashes + shorter wispy filler lashes dissolve picket-fence uniformity!
        const bool is_wispy_fill = ((li % 4u) == 1u || (li % 4u) == 3u);
        const float wisp_mul = is_wispy_fill ? 0.76f : 1.04f;
        const float l_len = (is_upper ? (is_male ? 0.0062f : 0.0078f) : 0.0030f) *
                            len_env * wisp_mul * (0.82f + 0.30f * rand01(seed + 1u)) * (1.0f - 0.36f * ger_thin) * h_scale;
        const float curl_y = is_upper ? 1.0f : -0.62f;
        // Organic 4-lash micro-feather convergence toward cluster apex + natural forward-sweeping J-curve!
        const int cl_slot = static_cast<int>(li % 4u);
        const float clump_pull = ((cl_slot == 0) ? 0.125f : (cl_slot == 1) ? 0.045f : (cl_slot == 2) ? -0.045f : -0.125f) * sx;
        const float splay = sx * (-0.12f + 0.56f * lat_01 + rand_signed(seed + 2u) * 0.11f) + clump_pull;
        spine.clear();
        for (int k = 0; k <= 4; ++k) {
          const float u = static_cast<float>(k) / 4.0f;
          const V3 step{
              splay * l_len * u,
              is_upper ? (curl_y * (-0.16f * u + 0.48f * u * u) * l_len)
                       : (curl_y * (0.24f * u + 0.28f * u * u) * l_len),
              (1.04f * u - 0.18f * u * u) * l_len,
          };
          spine.push_back(r0 + step);
        }
        const uint8_t lash_mat = (ger_thin > 0.20f && rand01(seed + 9u) < 0.72f * ger_thin)
                                     ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                                     : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
        const float r_lash = (is_upper ? (is_wispy_fill ? 0.000056f : 0.000072f) : 0.000038f) *
                             (1.0f - 0.22f * ger_thin) * h_scale;
        emit_tapered_strand_tube(
            lash_mesh, spine, r_lash, 1.0f,
            lash_mat, 4u, 4u, 1.0f, 0.14f, 0.34f, 0.0f);
        ++res.eyelash_strands;
      }
    };
    emit_lid_row(up_l, true, true);
    emit_lid_row(up_r, true, false);
    emit_lid_row(lo_l, false, true);
    emit_lid_row(lo_r, false, false);

    res.total_vertices_added += lash_mesh.positions.size() / 3u;
    res.total_triangles_added += lash_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(lash_mesh));
  }

  // ============================================================================================
  // 4. `Hair_FacialBeard` — Adult Male Androgenic Stubble, Mustache & Trimmed Beard
  // ============================================================================================
  const float groom = (opt.beard_override_01 >= 0.0f) ? clamp01(opt.beard_override_01) : clamp01(genotype.beard_grooming_01);
  if (opt.include_beard && !opt.preserve_morph_topology && is_male && groom > 0.08f) {
    ProceduralBoneMesh beard_mesh{};
    beard_mesh.fma_id = "FMA54240";
    beard_mesh.name = "Hair_FacialBeard";
    beard_mesh.material = BoneMaterialKind::HairStrand;
    beard_mesh.hounsfield_units = 62.0f;

    // Stage 4.15 (v123) Continuous Barycentric Beard & Stubble (ZERO vertex-grid sewing-pin rows!)
    TriSurfaceSampler beard_samp{};
    const float mouth_y_ref = atlas->lm_male.mouth_ctr[1] * h_scale;
    const float mouth_z_ref = atlas->lm_male.mouth_ctr[2] * h_scale;
    {
      const size_t nt = face->indices.size() / 3u;
      for (size_t t = 0; t < nt; ++t) {
        const uint32_t a = face->indices[t * 3u], b = face->indices[t * 3u + 1u], c = face->indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        const float w_avg = (static_cast<float>(atlas->follicles[a * 4u + 3u]) +
                             static_cast<float>(atlas->follicles[b * 4u + 3u]) +
                             static_cast<float>(atlas->follicles[c * 4u + 3u])) / (3.0f * 255.0f);
        if (w_avg < 0.26f) continue;
        const V3 ctr = (f_pos[a] + f_pos[b] + f_pos[c]) * (1.0f / 3.0f);
        const float lx = ctr.x / (0.036f * h_scale);
        const float ly = (ctr.y - mouth_y_ref) / (0.0135f * h_scale);
        if (ctr.z > mouth_z_ref - 0.028f * h_scale && (lx * lx + ly * ly) < 1.0f) continue;
        beard_samp.add_tri(a, b, c, f_pos, 0.35f + w_avg);
      }
    }

    // Dual-layer beard: (A) tight short jaw-hugging under-stubble + (B) longer gently curled & swept outer beard!
    const float beard_curl = (gp.hair_curl == HairCurlClass::Type1A) ? 0.08f
                           : (gp.hair_curl == HairCurlClass::Type1B) ? 0.18f
                           : (gp.hair_curl == HairCurlClass::Type2A) ? 0.34f
                           : (gp.hair_curl == HairCurlClass::Type2B) ? 0.52f
                           : (gp.hair_curl == HairCurlClass::Type2C) ? 0.72f : 0.90f;
    const bool is_trimmed_beard = (groom >= 0.45f);
    const float full_beard_01 = smoothstep01(0.55f, 0.92f, groom);
    // Stage 4.39 Natural Fine Designer Stubble (6400 fine directional hairs vs sparse thick ticks on Nico/Timur!)
    const size_t n_stubble = static_cast<size_t>(std::max(1200.0f, (is_trimmed_beard ? 3600.0f : 6400.0f) * (0.68f + 0.32f * groom) * dens_sc));
    const size_t n_outer   = is_trimmed_beard
                                 ? static_cast<size_t>(std::max(1000.0f, (4200.0f + 2600.0f * full_beard_01) * (0.65f + 0.35f * groom) * dens_sc))
                                 : 0u;
    const size_t n_total   = n_stubble + n_outer;
    if (!beard_samp.empty()) {
      std::vector<V3> spine;
      for (size_t bi = 0; bi < n_total; ++bi) {
        const bool is_outer = (bi >= n_stubble);
        const uint32_t seed = 0xBEA7u + static_cast<uint32_t>(bi * 374761393u);
        const auto smp = beard_samp.sample(seed, f_pos, f_nrm, atlas->follicles.data(), 3u);
        const V3 r0 = smp.pos;
        const V3 rn = smp.nrm;
        // Strict vermilion lip & oral commissure exclusion on exact barycentric sample point!
        const float lx = r0.x / (0.036f * h_scale);
        const float ly = (r0.y - mouth_y_ref) / (0.0138f * h_scale);
        if (r0.z > mouth_z_ref - 0.028f * h_scale && (lx * lx + ly * ly) < 1.0f) continue;

        const float f_mask = smp.weight_01;
        // Smooth organic feathering along upper cheek border & lower neck line (ZERO stamped hard mask!)
        if (rand01(seed + 19u) > smoothstep01(0.24f, 0.72f, f_mask) * 1.15f) continue;

        // Volumetric chin & mandibular fullness for heavy full beards (`groom >= 0.70`, e.g. Viktor, Hannes, Kemal!)
        const float chin_zone = smoothstep01(mouth_y_ref - 0.004f * h_scale, mouth_y_ref - 0.052f * h_scale, r0.y);
        const float full_len_boost = full_beard_01 * (0.0085f + 0.0175f * chin_zone);
        const float b_len = (is_outer ? (0.0052f + 0.0076f * groom + full_len_boost)
                                      : (is_trimmed_beard ? (0.0018f + 0.0028f * groom + 0.0022f * full_beard_01)
                                                          : (0.0012f + 0.0022f * groom))) *
                            (0.62f + 0.50f * f_mask) * (0.72f + 0.48f * rand01(seed + 3u)) * h_scale;

        const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
        const bool is_mustache = (r0.y > mouth_y_ref + 0.003f * h_scale && std::fabs(r0.x) < 0.042f * h_scale);
        const V3 raw_flow = is_mustache
                                ? V3{sx * (0.58f + 0.22f * rand01(seed + 4u)), -0.78f, 0.08f}
                                : V3{sx * 0.14f + rand_signed(seed + 4u) * 0.14f, -0.97f, -0.04f + 0.14f * full_beard_01 * chin_zone};
        // Hug mandibular tangent tightly on stubble; loft naturally outward on dense full beards!
        const float loft_n = is_outer ? (0.09f + 0.14f * full_beard_01 * (0.4f + 0.6f * chin_zone)) : 0.06f;
        const V3 grain = norm3(raw_flow - rn * (dot3(raw_flow, rn) * (0.94f - 0.14f * full_beard_01)) + rn * loft_n);
        const V3 curl_lat = norm3(cross3(grain, rn));
        const float c_ph = rand01(seed + 5u) * 2.0f * kPi;
        const float c_amp = (is_outer ? (0.00055f + 0.00085f * beard_curl + 0.0011f * full_beard_01) : 0.00010f) * h_scale;
        const int n_seg = is_outer ? 5 : 2;
        spine.clear();
        for (int k = 0; k <= n_seg; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(n_seg);
          V3 q = r0 + grain * (b_len * u) +
                 curl_lat * (std::sin(u * 2.4f * kPi + c_ph) * c_amp * u) +
                 V3{0.0f, -(0.0012f + 0.0032f * full_beard_01) * u * u * h_scale, 0.0f};
          spine.push_back(q);
        }

        const uint8_t b_mat = pick_strand_mat(seed, r0, true);
        // Volumetric clumped beard ribbons for full beards so skin NEVER shows as patchy dots at portrait distance!
        const float r_b = (is_outer ? (0.000185f + 0.00046f * full_beard_01 * (0.75f + 0.35f * chin_zone))
                                    : ((is_trimmed_beard ? 0.000120f : 0.000078f) + 0.00018f * full_beard_01)) * shaft_scale * h_scale;
        emit_tapered_strand_tube(
            beard_mesh, spine, r_b, 1.15f + 0.25f * full_beard_01, b_mat, 4u, 4u, 1.0f,
            0.22f, is_outer ? 0.64f : 0.44f, rand_signed(seed + 6u) * 0.09f);
        ++res.beard_strands;
      }
    }

    res.total_vertices_added += beard_mesh.positions.size() / 3u;
    res.total_triangles_added += beard_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(beard_mesh));
  }

  // ============================================================================================
  // 5. `Hair_FacialVellus` — Stage 4.12 Translucent 20-35 um Facial Peach-Fuzz Downy Rim Halo!
  //    Anchored strictly to cheeks, mandibular border, lateral nose bridge, preauricular temples
  //    & auricular helix rim; rendered in Pass 2T with Chiang grazing-rim TT forward scattering!
  // ============================================================================================
  if (opt.include_vellus_peach_fuzz && !opt.preserve_morph_topology) {
    ProceduralBoneMesh vellus{};
    vellus.fma_id = "FMA70752";
    vellus.name = "Hair_FacialVellus";
    vellus.material = BoneMaterialKind::HairVellusPeachFuzz;
    vellus.hounsfield_units = 25.0f;

    const auto& ref_lm = is_male ? atlas->lm_male : atlas->lm_female;
    const V3 eye_l_r{ref_lm.eye_l[0] * h_scale, ref_lm.eye_l[1] * h_scale, ref_lm.eye_l[2] * h_scale};
    const V3 eye_r_r{ref_lm.eye_r[0] * h_scale, ref_lm.eye_r[1] * h_scale, ref_lm.eye_r[2] * h_scale};
    const V3 mouth_r{ref_lm.mouth_ctr[0] * h_scale, ref_lm.mouth_ctr[1] * h_scale, ref_lm.mouth_ctr[2] * h_scale};
    const V3 nose_r{ref_lm.nose_tip[0] * h_scale, ref_lm.nose_tip[1] * h_scale, ref_lm.nose_tip[2] * h_scale};

    // Precompute inner endocranial core of `Head` so ZERO vellus hairs ever spawn on mouth-bag, nostril-interior, or ear-canal vertices!
    bool has_skull_core = false;
    V3 sk_hc{};
    float sk_rx = 0.05f, sk_ry = 0.05f, sk_rz = 0.05f;
    for (const auto& sp : skel.parts) {
      if (sp.name != "Head" || sp.positions.empty()) continue;
      V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
      for (size_t i = 0; i + 2u < sp.positions.size(); i += 3u) {
        hmn.x = std::min(hmn.x, sp.positions[i]);      hmx.x = std::max(hmx.x, sp.positions[i]);
        hmn.y = std::min(hmn.y, sp.positions[i + 1u]); hmx.y = std::max(hmx.y, sp.positions[i + 1u]);
        hmn.z = std::min(hmn.z, sp.positions[i + 2u]); hmx.z = std::max(hmx.z, sp.positions[i + 2u]);
      }
      sk_hc = (hmn + hmx) * 0.5f;
      sk_rx = std::max(0.045f, 0.40f * (hmx.x - hmn.x));
      sk_ry = std::max(0.045f, 0.40f * (hmx.y - hmn.y));
      sk_rz = std::max(0.045f, 0.40f * (hmx.z - hmn.z));
      has_skull_core = true;
      break;
    }


    std::vector<uint32_t> vellus_verts;
    vellus_verts.reserve(3200u);
    for (size_t i = 0; i < nv; ++i) {
      const V3& p = f_pos[i];
      // Strictly exterior outward-facing skin ONLY (excludes inner mouth bag, nostril lumen & ear canal!)
      if (dot3(f_nrm[i], norm3(p - head_c)) < 0.28f) continue;
      if (has_skull_core) {
        const float ex = (p.x - sk_hc.x) / sk_rx;
        const float ey = (p.y - sk_hc.y) / sk_ry;
        const float ez = (p.z - sk_hc.z) / sk_rz;
        if (ex * ex + ey * ey + ez * ez < 1.05f) continue;
      }
      // Exclude scalp, brows, lashes & heavy male beard zone
      if (atlas->follicles[i * 4u] > 115u || atlas->follicles[i * 4u + 1u] > 85u || atlas->follicles[i * 4u + 2u] > 60u) {
        continue;
      }
      if (is_male && groom > 0.30f && atlas->follicles[i * 4u + 3u] > 105u) continue;
      // Restrict facial vellus to lateral cheeks, mandibular border, preauricular temples & ear helix rim
      // (exclude central forehead, glabella & nasal bridge so zero stray scratches clutter front-on portraits!)
      if (p.y > eye_l_r.y + 0.018f * h_scale || p.y < mouth_r.y - 0.062f * h_scale) continue;
      if (p.z < head_c.z - 0.025f * h_scale) continue;
      if (std::fabs(p.x) < 0.026f * h_scale && p.y > nose_r.y - 0.008f * h_scale) continue;
      // Strict orbital/eyelid exclusion (zero vellus poking near cornea or lids!)
      if (len3(p - eye_l_r) < 0.026f * h_scale || len3(p - eye_r_r) < 0.026f * h_scale) continue;
      // Strict vermilion lip & nostril exclusion
      const float mlx = p.x / (0.036f * h_scale);
      const float mly = (p.y - mouth_r.y) / (0.015f * h_scale);
      if (p.z > mouth_r.z - 0.022f * h_scale && (mlx * mlx + mly * mly) < 1.0f) continue;
      if (std::fabs(p.x) < 0.018f * h_scale && p.y < nose_r.y + 0.002f * h_scale && p.y > mouth_r.y + 0.008f * h_scale &&
          p.z > nose_r.z - 0.022f * h_scale) {
        continue;
      }
      vellus_verts.push_back(static_cast<uint32_t>(i));
    }

    if (!vellus_verts.empty()) {
      const size_t n_vel = static_cast<size_t>(std::max(420.0f, 1280.0f * dens_sc));
      std::vector<V3> vspine;
      const uint8_t m_vel = static_cast<uint8_t>(BoneMaterialKind::HairVellusPeachFuzz);
      for (size_t vi_i = 0; vi_i < n_vel; ++vi_i) {
        const uint32_t vi = vellus_verts[(vi_i * 2654435761u) % vellus_verts.size()];
        const uint32_t seed = 0x7E11u + static_cast<uint32_t>(vi_i * 2246822519u);
        const V3 rn = f_nrm[vi];
        const V3 jit_u = norm3(cross3(rn, (std::fabs(rn.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f}));
        const V3 jit_v = norm3(cross3(rn, jit_u));
        const V3 r0 = f_pos[vi] + jit_u * (rand_signed(seed + 1u) * 0.0020f * h_scale) +
                      jit_v * (rand_signed(seed + 2u) * 0.0020f * h_scale) + rn * (0.00008f * h_scale);

        // Downy facial grain sweeps softly infero-posteriorly along cheeks/jaw & gently outward along ear rim!
        const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
        const bool is_ear = (std::fabs(r0.x) > 0.068f * h_scale && r0.z < head_c.z + 0.030f * h_scale);
        const V3 flow_raw = is_ear
                                ? V3{sx * 0.45f, -0.55f, -0.40f}
                                : V3{sx * (0.28f + 0.16f * rand_signed(seed + 3u)), -0.82f, -0.35f};
        const V3 tang = norm3(flow_raw - rn * (dot3(flow_raw, rn) * 0.72f) + rn * (is_ear ? 0.36f : 0.24f));
        const float vlen = (0.0011f + 0.0012f * rand01(seed + 4u)) * (is_ear ? 1.15f : 1.0f) * h_scale;

        vspine.clear();
        vspine.push_back(r0);
        vspine.push_back(r0 + tang * (vlen * 0.52f) + rn * (0.00018f * h_scale));
        vspine.push_back(r0 + tang * vlen + V3{0.0f, -0.00020f * h_scale, 0.0f});

        // Ultra-fine 42 um shaft AND overwrite vertex normals with parent skin outward normal `rn` so Pass 2T
        // `pow(1 - |N.V|, 3.6)` is strictly ZERO front-on and blooms ONLY on backlit 3/4 grazing silhouette rims!
        const size_t nv_before = vellus.normals.size();
        emit_tapered_strand_tube(
            vellus, vspine, 0.000042f * h_scale, 1.05f, m_vel, 4u, 4u, 1.0f,
            0.30f, 0.96f, rand_signed(seed + 5u) * 0.06f);
        for (size_t ni = nv_before; ni + 2u < vellus.normals.size(); ni += 3u) {
          vellus.normals[ni] = rn.x;
          vellus.normals[ni + 1u] = rn.y;
          vellus.normals[ni + 2u] = rn.z;
        }
        ++res.vellus_strands;
      }

      res.total_vertices_added += vellus.positions.size() / 3u;
      res.total_triangles_added += vellus.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(vellus));
    }
  }

  // ============================================================================================
  // 6. Stage 4.25 `Hair_PubicAxillary` — Adult Pubic & Axillary Hair + Postmenopausal Involution
  //    Anchored directly onto live `Skin_IntegumentTorso` (omitted in `preserve_morph_topology`
  //    and whenever full-body torso skin is absent). Models classic adult inverted-triangle mons
  //    pubis + upper labial margin curls & subtle axillary tufts, undergoing clinical 70-85%
  //    estrogen-deficit silver-white sparse involution across ages 65 -> 95y!
  // ============================================================================================
  if (opt.include_body_pubic_hair && !opt.preserve_morph_topology) {
    const ProceduralBoneMesh* torso_skin = nullptr;
    for (const auto& sp : skel.parts) {
      if (sp.name == "Skin_IntegumentTorso" && !sp.positions.empty() && sp.normals.size() == sp.positions.size()) {
        torso_skin = &sp;
        break;
      }
    }
    if (torso_skin != nullptr) {
      const size_t tnv = torso_skin->positions.size() / 3u;
      std::vector<uint32_t> pubic_verts;
      std::vector<uint32_t> axilla_verts;
      pubic_verts.reserve(512u);
      axilla_verts.reserve(256u);
      for (size_t ti = 0; ti < tnv; ++ti) {
        const V3 tp{torso_skin->positions[ti * 3u], torso_skin->positions[ti * 3u + 1u], torso_skin->positions[ti * 3u + 2u]};
        const V3 tn{torso_skin->normals[ti * 3u], torso_skin->normals[ti * 3u + 1u], torso_skin->normals[ti * 3u + 2u]};
        const float yn = tp.y / std::max(0.5f, h_scale);
        const float axn = std::fabs(tp.x) / std::max(0.5f, h_scale);
        const float zn = tp.z / std::max(0.5f, h_scale);
        if (yn > 0.775f && yn < 0.905f && zn > 0.020f && tn.z > 0.25f) {
          const float u_tri = clamp01((yn - 0.775f) / 0.130f);
          const float max_x = (0.016f + 0.044f * std::pow(u_tri, 0.78f)) * (is_male ? 1.12f : 1.0f);
          if (axn < max_x) pubic_verts.push_back(static_cast<uint32_t>(ti));
        }
        if (yn > 1.235f && yn < 1.320f && axn > 0.115f && axn < 0.175f && std::fabs(zn) < 0.045f) {
          axilla_verts.push_back(static_cast<uint32_t>(ti));
        }
      }
      if (!pubic_verts.empty()) {
        ProceduralBoneMesh body_hair{};
        body_hair.fma_id = "FMA70758";
        body_hair.name = "Hair_PubicAxillary";
        body_hair.material = BoneMaterialKind::HairStrand;
        body_hair.hounsfield_units = 58.0f;

        const float ger_pub = smoothstep01(60.0f, 90.0f, age_f);
        const float pub_inv = 1.0f - (is_male ? 0.45f : 0.76f) * ger_pub;
        const size_t n_pub = static_cast<size_t>(std::max(45.0f, (is_male ? 520.0f : 380.0f) * pub_inv * clampf(opt.density_scale, 0.4f, 1.3f)));
        std::vector<V3> spine;
        for (size_t pi = 0; pi < n_pub; ++pi) {
          const uint32_t vi = pubic_verts[(pi * 2654435761u) % pubic_verts.size()];
          const uint32_t seed = 0x5B01u + static_cast<uint32_t>(pi * 2246822519u);
          const V3 p0{torso_skin->positions[vi * 3u], torso_skin->positions[vi * 3u + 1u], torso_skin->positions[vi * 3u + 2u]};
          const V3 rn = norm3({torso_skin->normals[vi * 3u], torso_skin->normals[vi * 3u + 1u], torso_skin->normals[vi * 3u + 2u]});
          const V3 tu = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
          const V3 tv = norm3(cross3(rn, tu));
          const V3 r0 = p0 + tu * (rand_signed(seed + 1u) * 0.0045f * h_scale) +
                        tv * (rand_signed(seed + 2u) * 0.0045f * h_scale) + rn * (0.00025f * h_scale);
          const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
          const float curl_ph = rand01(seed + 3u) * 2.0f * kPi;
          const float plen = (0.015f + 0.014f * rand01(seed + 4u)) * (1.0f - 0.22f * ger_pub) * h_scale;
          const V3 down_t = norm3(V3{-sx * 0.28f + rand_signed(seed + 5u) * 0.35f, -0.88f, 0.15f} - rn * 0.25f);
          spine.clear();
          for (int k = 0; k <= 4; ++k) {
            const float u = static_cast<float>(k) / 4.0f;
            const float ca = curl_ph + u * (3.8f + 2.2f * rand01(seed + 6u));
            const float c_amp = (0.0022f + 0.0014f * u) * h_scale;
            const V3 q = r0 + down_t * (plen * u) + rn * ((0.0014f * std::sin(u * kPi) + 0.0005f * u) * h_scale) +
                         tu * (std::cos(ca) * c_amp) + tv * (std::sin(ca) * c_amp * 0.65f);
            spine.push_back(q);
          }
          const float pub_gray = clamp01(std::max(gray_frac * 0.85f, 0.94f * ger_pub));
          const uint8_t pmat = (rand01(seed + 7u) < pub_gray)
                                   ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                                   : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
          const size_t nv_b = body_hair.positions.size() / 3u;
          emit_tapered_strand_tube(
              body_hair, spine, 0.000145f * (1.0f - 0.20f * ger_pub) * h_scale, 1.15f,
              pmat, 4u, 3u, 1.0f, 0.22f, 0.50f, rand_signed(seed + 8u) * 0.08f);
          const uint8_t j_pel = (!torso_skin->vertex_joint_id.empty()) ? torso_skin->vertex_joint_id[vi] : 0u;
          for (size_t qi = nv_b; qi < body_hair.vertex_joint_id.size(); ++qi) {
            body_hair.vertex_joint_id[qi] = j_pel;
            body_hair.vertex_joint_id_b[qi] = j_pel;
            body_hair.vertex_joint_w_a[qi] = 1.0f;
          }
        }
        const size_t n_ax = static_cast<size_t>((is_male ? 160.0f : 70.0f) * (1.0f - 0.88f * ger_pub));
        if (!axilla_verts.empty() && n_ax >= 8u) {
          for (size_t ai = 0; ai < n_ax; ++ai) {
            const uint32_t vi = axilla_verts[(ai * 2654435761u) % axilla_verts.size()];
            const uint32_t seed = 0x5A11u + static_cast<uint32_t>(ai * 3266489917u);
            const V3 p0{torso_skin->positions[vi * 3u], torso_skin->positions[vi * 3u + 1u], torso_skin->positions[vi * 3u + 2u]};
            const V3 rn = norm3({torso_skin->normals[vi * 3u], torso_skin->normals[vi * 3u + 1u], torso_skin->normals[vi * 3u + 2u]});
            const V3 r0 = p0 + rn * (0.0003f * h_scale);
            const float alen = (0.012f + 0.010f * rand01(seed + 1u)) * h_scale;
            spine.clear();
            for (int k = 0; k <= 3; ++k) {
              const float u = static_cast<float>(k) / 3.0f;
              spine.push_back(r0 + V3{rand_signed(seed + 2u) * 0.003f * u, -alen * u, rand_signed(seed + 3u) * 0.003f * u} + rn * (0.0012f * u));
            }
            const uint8_t amat = (rand01(seed + 4u) < clamp01(std::max(gray_frac * 0.85f, 0.94f * ger_pub)))
                                     ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                                     : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
            const size_t nv_b = body_hair.positions.size() / 3u;
            emit_tapered_strand_tube(body_hair, spine, 0.000125f * h_scale, 1.1f, amat, 4u, 3u, 1.0f, 0.25f, 0.55f, 0.0f);
            const uint8_t j_ax = (!torso_skin->vertex_joint_id.empty()) ? torso_skin->vertex_joint_id[vi] : 2u;
            for (size_t qi = nv_b; qi < body_hair.vertex_joint_id.size(); ++qi) {
              body_hair.vertex_joint_id[qi] = j_ax;
              body_hair.vertex_joint_id_b[qi] = j_ax;
              body_hair.vertex_joint_w_a[qi] = 1.0f;
            }
          }
        }
        res.total_vertices_added += body_hair.positions.size() / 3u;
        res.total_triangles_added += body_hair.indices.size() / 3u;
        ++res.layers_built;
        skel.parts.push_back(std::move(body_hair));
      }
    }
  }

  return res;
}

HairAuditReport audit_hair_anatomy(const ProceduralSkeleton& skel) {
  HairAuditReport rep{};
  const ProceduralBoneMesh* skull = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Head") skull = &p;
    if (p.name.rfind("Hair_", 0) != 0 || p.positions.empty()) continue;
    ++rep.hair_layer_count;
    rep.total_vertices += p.positions.size() / 3u;
    rep.total_triangles += p.indices.size() / 3u;
    for (float c : p.positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (float c : p.normals) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
  }
  // Verify hair vertices lie cleanly outside the inner endocranial core of `Head`
  if (skull && !skull->positions.empty()) {
    V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
    for (size_t i = 0; i + 2u < skull->positions.size(); i += 3u) {
      hmn.x = std::min(hmn.x, skull->positions[i]);     hmx.x = std::max(hmx.x, skull->positions[i]);
      hmn.y = std::min(hmn.y, skull->positions[i + 1u]); hmx.y = std::max(hmx.y, skull->positions[i + 1u]);
      hmn.z = std::min(hmn.z, skull->positions[i + 2u]); hmx.z = std::max(hmx.z, skull->positions[i + 2u]);
    }
    const V3 hc = (hmn + hmx) * 0.5f;
    const float rx = std::max(0.04f, 0.36f * (hmx.x - hmn.x));
    const float ry = std::max(0.04f, 0.36f * (hmx.y - hmn.y));
    const float rz = std::max(0.04f, 0.36f * (hmx.z - hmn.z));
    for (const auto& p : skel.parts) {
      if (p.name.rfind("Hair_", 0) != 0) continue;
      for (size_t i = 0; i + 2u < p.positions.size(); i += 3u) {
        const float dx = (p.positions[i] - hc.x) / rx;
        const float dy = (p.positions[i + 1u] - hc.y) / ry;
        const float dz = (p.positions[i + 2u] - hc.z) / rz;
        if (dx * dx + dy * dy + dz * dz < 1.0f) ++rep.skull_penetrating_verts;
      }
    }
  }

  rep.valid = (rep.hair_layer_count >= 1u && rep.total_vertices > 1000u &&
               rep.total_triangles > 1000u && rep.non_finite_verts == 0u &&
               rep.skull_penetrating_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
