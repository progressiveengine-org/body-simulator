// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/surgery/soft_tissue_incision.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 neg3(const V3& v) noexcept { return {-v.x, -v.y, -v.z}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : fb;
}
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a + (b - a) * t; }
inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_arr3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-7f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline float deterministic_hash01(uint32_t x) noexcept {
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u;
  return static_cast<float>(x & 0x00FFFFFFu) / 16777216.0f;
}
inline uint64_t make_edge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}
inline V3 read_mesh_pos(const ProceduralBoneMesh& m, uint32_t idx) noexcept {
  const size_t o = static_cast<size_t>(idx) * 3u;
  return {m.positions[o], m.positions[o + 1u], m.positions[o + 2u]};
}
inline V3 read_mesh_norm(const ProceduralBoneMesh& m, uint32_t idx) noexcept {
  const size_t o = static_cast<size_t>(idx) * 3u;
  return (o + 2u < m.normals.size()) ? norm3({m.normals[o], m.normals[o + 1u], m.normals[o + 2u]}) : V3{0.0f, 1.0f, 0.0f};
}

// ============================================================================
// Data-Driven Regional Anatomy & Tissue Stratum Lookup Tables
// ============================================================================

struct RegionBiomechRow {
  const char* name;
  // Langer cleavage blend: axial_w * axial + circum_w * side_sgn * circum
  float axial_w;
  float circum_w;
  float base_tension_n_m;
  float kappa;
  // Stratigraphy baselines (mm, Lee & Hwang 2002 + clinical ultrasound SAT)
  float epi_mm;
  float derm_mm;
  float sat_mm;
  float sup_fascia_mm;
  float deep_fascia_mm;
  float muscle_mm;
};

// Indexed by `AnatomicalCutRegion` (0..12)
// Calibrated anisotropic Langer kappa gives ~2.25-2.60x perpendicular-vs-parallel gape ratio.
constexpr std::array<RegionBiomechRow, 13> kRegionTable = {{
    {"GenericAuto",    0.978f,  0.208f, 32.0f, 1.48f, 0.095f, 1.50f, 3.80f, 0.45f, 0.75f, 18.0f},
    {"Forearm",        0.978f,  0.208f, 32.0f, 1.48f, 0.095f, 1.50f, 3.80f, 0.45f, 0.75f, 18.0f},
    {"UpperArm",       0.961f,  0.276f, 34.5f, 1.44f, 0.100f, 1.80f, 4.60f, 0.50f, 0.85f, 26.0f},
    {"AnteriorThigh",  0.966f, -0.259f, 33.5f, 1.52f, 0.105f, 2.00f, 5.80f, 0.55f, 1.15f, 38.0f},
    {"PosteriorThigh", 0.970f,  0.242f, 29.5f, 1.42f, 0.110f, 2.25f, 6.40f, 0.55f, 1.05f, 36.0f},
    {"LowerLeg",       0.985f,  0.174f, 35.5f, 1.56f, 0.105f, 1.70f, 3.40f, 0.45f, 0.90f, 22.0f},
    {"Abdomen",       -0.155f,  0.988f, 21.0f, 1.50f, 0.100f, 2.15f, 7.00f, 0.65f, 0.95f, 14.0f},
    {"Chest",         -0.208f,  0.978f, 39.0f, 1.58f, 0.100f, 2.05f, 5.00f, 0.50f, 0.85f, 17.0f},
    {"Back",          -0.242f,  0.970f, 42.0f, 1.46f, 0.120f, 3.70f, 5.20f, 0.55f, 1.15f, 26.0f},
    {"Face",           0.000f,  1.000f, 15.0f, 1.30f, 0.080f, 1.65f, 2.80f, 0.45f, 0.55f,  7.5f},
    {"Neck",           0.000f,  1.000f, 18.5f, 1.52f, 0.085f, 1.35f, 2.40f, 0.40f, 0.60f, 12.0f},
    {"Hand",           0.259f,  0.966f, 26.0f, 1.28f, 0.130f, 1.35f, 1.80f, 0.35f, 0.60f,  8.5f},
    {"Foot",           0.309f,  0.951f, 28.0f, 1.32f, 0.140f, 1.55f, 2.10f, 0.40f, 0.75f,  9.5f},
}};

struct StratumVisualRow {
  const char* name;
  BoneMaterialKind material;
  std::array<float, 3> rgb;
  float wetness;
  float vascularity;
  float roughness;
};

constexpr std::array<StratumVisualRow, kTissueStratumCount> kStratumTable = {{
    {"Epidermis",           BoneMaterialKind::HumanSkin,             {0.77f, 0.57f, 0.46f}, 0.18f, 0.00f, 0.46f},
    {"PapillaryDermis",     BoneMaterialKind::LipMucosa,             {0.89f, 0.53f, 0.51f}, 0.78f, 0.86f, 0.20f},
    {"ReticularDermis",     BoneMaterialKind::JointCapsule,          {0.92f, 0.74f, 0.69f}, 0.64f, 0.56f, 0.25f},
    {"SubcutaneousAdipose", BoneMaterialKind::SubcutaneousAdipose,   {0.95f, 0.77f, 0.22f}, 0.76f, 0.34f, 0.15f},
    {"SuperficialFascia",   BoneMaterialKind::FibrousLigament,       {0.88f, 0.85f, 0.82f}, 0.68f, 0.20f, 0.20f},
    {"DeepFascia",          BoneMaterialKind::DeepFasciaAponeurosis, {0.92f, 0.92f, 0.95f}, 0.74f, 0.16f, 0.14f},
    {"SkeletalMuscle",      BoneMaterialKind::SkeletalMuscleBelly,   {0.50f, 0.09f, 0.11f}, 0.88f, 0.95f, 0.18f},
    {"PeriosteumBone",      BoneMaterialKind::CorticalBone,          {0.88f, 0.84f, 0.74f}, 0.58f, 0.28f, 0.28f},
}};

inline size_t region_index(AnatomicalCutRegion r) noexcept {
  const size_t idx = static_cast<size_t>(r);
  return (idx < kRegionTable.size()) ? idx : 1u;
}

inline size_t stratum_index(TissueStratumKind s) noexcept {
  const size_t idx = static_cast<size_t>(s);
  return (idx < kStratumTable.size()) ? idx : 0u;
}

/// Exact closest point on triangle (a, b, c) with barycentric coordinates (Ericson RTCD).
inline V3 closest_point_on_triangle(
    const V3& p, const V3& a, const V3& b, const V3& c, std::array<float, 3>& bary) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { bary = {1.0f, 0.0f, 0.0f}; return a; }

  const V3 bp = p - b;
  const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { bary = {0.0f, 1.0f, 0.0f}; return b; }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3);
    bary = {1.0f - v, v, 0.0f};
    return a + ab * v;
  }

  const V3 cp = p - c;
  const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { bary = {0.0f, 0.0f, 1.0f}; return c; }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6);
    bary = {1.0f - w, 0.0f, w};
    return a + ac * w;
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    bary = {0.0f, 1.0f - w, w};
    return b + (c - b) * w;
  }

  const float inv = 1.0f / std::max(1e-12f, va + vb + vc);
  const float v = vb * inv, w = vc * inv;
  bary = {1.0f - v - w, v, w};
  return a + ab * v + ac * w;
}

/// Evaluates deterministic 3D subcutaneous fat-globule pillowing dome in [0, 1] with septa crevices.
inline float eval_fat_lobule_bump01(const V3& p_m, uint32_t seed) noexcept {
  const float inv_c = 1.0f / 0.0031f;
  const float gx = p_m.x * inv_c, gy = p_m.y * inv_c, gz = p_m.z * inv_c;
  const int ix = static_cast<int>(std::floor(gx)), iy = static_cast<int>(std::floor(gy)), iz = static_cast<int>(std::floor(gz));
  float d1 = 9.0f, d2 = 9.0f;
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        const uint32_t h = static_cast<uint32_t>(ix + dx) * 73856093u ^ static_cast<uint32_t>(iy + dy) * 19349663u ^
                           static_cast<uint32_t>(iz + dz) * 83492791u ^ seed;
        const float rx = gx - (static_cast<float>(ix + dx) + 0.18f + 0.64f * deterministic_hash01(h + 1u));
        const float ry = gy - (static_cast<float>(iy + dy) + 0.18f + 0.64f * deterministic_hash01(h + 2u));
        const float rz = gz - (static_cast<float>(iz + dz) + 0.18f + 0.64f * deterministic_hash01(h + 3u));
        const float d2c = rx * rx + ry * ry + rz * rz;
        if (d2c < d1) { d2 = d1; d1 = d2c; } else if (d2c < d2) { d2 = d2c; }
      }
    }
  }
  const float septum = smoothstep01(0.03f, 0.34f, std::sqrt(d2) - std::sqrt(d1));
  return clamp01(std::sqrt(clamp01(1.0f - d1 * 1.15f)) * (0.35f + 0.65f * septum));
}

/// Evaluates deterministic multi-harmonic laceration edge displacement (mm).
inline float eval_laceration_wave_mm(
    float s, float irregularity, float max_amp_mm, uint32_t seed, uint32_t channel) noexcept {
  if (irregularity <= 1e-4f || max_amp_mm <= 1e-5f) return 0.0f;
  const float p1 = deterministic_hash01(seed + channel * 101u + 1u) * 2.0f * kPi;
  const float p2 = deterministic_hash01(seed + channel * 101u + 2u) * 2.0f * kPi;
  const float p3 = deterministic_hash01(seed + channel * 101u + 3u) * 2.0f * kPi;
  const float w = 0.50f * std::sin(2.0f * kPi * 4.0f * s + p1) +
                  0.38f * std::sin(2.0f * kPi * 9.0f * s + p2) +
                  0.12f * std::sin(2.0f * kPi * 15.0f * s + p3);
  return irregularity * max_amp_mm * w;
}

/// Computes area-weighted unit vertex normals in parallel via `bs::parallel_for_range`.
void recompute_mesh_normals(ProceduralBoneMesh& mesh) {
  const size_t nv = mesh.positions.size() / 3u;
  const size_t nt = mesh.indices.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  if (nv == 0u) return;

  std::vector<V3> acc(nv, V3{0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 p0 = read_mesh_pos(mesh, i0);
    const V3 fn = cross3(read_mesh_pos(mesh, i1) - p0, read_mesh_pos(mesh, i2) - p0);
    acc[i0] = acc[i0] + fn;
    acc[i1] = acc[i1] + fn;
    acc[i2] = acc[i2] + fn;
  }

  bs::parallel_for_range(
      0u, nv,
      [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const V3 n = norm3(acc[i], V3{0.0f, 1.0f, 0.0f});
          mesh.normals[i * 3u] = n.x;
          mesh.normals[i * 3u + 1u] = n.y;
          mesh.normals[i * 3u + 2u] = n.z;
        }
      },
      256u);
}

/// Appends a barycentrically interpolated vertex preserving all optional `ProceduralBoneMesh` attributes.
uint32_t append_bary_vertex(
    ProceduralBoneMesh& m, uint32_t a, uint32_t b, uint32_t c, float wa, float wb, float wc) {
  const uint32_t id = static_cast<uint32_t>(m.positions.size() / 3u);
  const V3 p = read_mesh_pos(m, a) * wa + read_mesh_pos(m, b) * wb + read_mesh_pos(m, c) * wc;
  m.positions.insert(m.positions.end(), {p.x, p.y, p.z});

  if (m.normals.size() == static_cast<size_t>(id) * 3u) {
    const V3 n = norm3(read_mesh_norm(m, a) * wa + read_mesh_norm(m, b) * wb + read_mesh_norm(m, c) * wc);
    m.normals.insert(m.normals.end(), {n.x, n.y, n.z});
  }
  const uint32_t dom = (wa >= wb && wa >= wc) ? a : ((wb >= wc) ? b : c);
  if (m.vertex_ao.size() == id) {
    const float ao = static_cast<float>(m.vertex_ao[a]) * wa + static_cast<float>(m.vertex_ao[b]) * wb +
                     static_cast<float>(m.vertex_ao[c]) * wc;
    m.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao), 0L, 255L)));
  }
  if (m.vertex_joint_id.size() == id) m.vertex_joint_id.push_back(m.vertex_joint_id[dom]);
  if (m.vertex_joint_id_b.size() == id) m.vertex_joint_id_b.push_back(m.vertex_joint_id_b[dom]);
  if (m.vertex_joint_w_a.size() == id) {
    m.vertex_joint_w_a.push_back(m.vertex_joint_w_a[a] * wa + m.vertex_joint_w_a[b] * wb +
                                 m.vertex_joint_w_a[c] * wc);
  }
  if (m.vertex_material.size() == id) m.vertex_material.push_back(m.vertex_material[dom]);
  if (m.vertex_fiber_oct.size() == static_cast<size_t>(id) * 2u) {
    const auto fa = decode_oct_fiber_i8(m.vertex_fiber_oct[a * 2u], m.vertex_fiber_oct[a * 2u + 1u]);
    const auto fb = decode_oct_fiber_i8(m.vertex_fiber_oct[b * 2u], m.vertex_fiber_oct[b * 2u + 1u]);
    const auto fc = decode_oct_fiber_i8(m.vertex_fiber_oct[c * 2u], m.vertex_fiber_oct[c * 2u + 1u]);
    const V3 fn = norm3(to_v3(fa) * wa + to_v3(fb) * wb + to_v3(fc) * wc);
    const auto enc = encode_oct_fiber_i8(fn.x, fn.y, fn.z);
    m.vertex_fiber_oct.insert(m.vertex_fiber_oct.end(), {enc[0], enc[1]});
  }
  if (m.vertex_uv.size() == static_cast<size_t>(id) * 2u) {
    m.vertex_uv.push_back(m.vertex_uv[a * 2u] * wa + m.vertex_uv[b * 2u] * wb + m.vertex_uv[c * 2u] * wc);
    m.vertex_uv.push_back(m.vertex_uv[a * 2u + 1u] * wa + m.vertex_uv[b * 2u + 1u] * wb +
                          m.vertex_uv[c * 2u + 1u] * wc);
  }
  return id;
}

inline uint32_t append_interp_vertex(ProceduralBoneMesh& m, uint32_t a, uint32_t b, float t) {
  return append_bary_vertex(m, a, b, a, 1.0f - t, t, 0.0f);
}

/// Resamples a control polyline into `n_out` uniform-arc-length points using Catmull-Rom smoothing.
std::vector<V3> resample_polyline_smooth(const std::vector<std::array<float, 3>>& ctrl, size_t n_out) {
  std::vector<V3> pts;
  pts.reserve(ctrl.size());
  for (const auto& c : ctrl) {
    const V3 v = to_v3(c);
    if (pts.empty() || len3(v - pts.back()) > 1e-6f) pts.push_back(v);
  }
  if (pts.size() < 2u) return pts;

  const size_t n_ctrl = pts.size();
  const size_t sub = (n_ctrl >= 3u) ? 16u : 8u;
  std::vector<V3> dense;
  dense.reserve((n_ctrl - 1u) * sub + 1u);
  for (size_t seg = 0u; seg + 1u < n_ctrl; ++seg) {
    const V3 p1 = pts[seg], p2 = pts[seg + 1u];
    const V3 p0 = (seg > 0u) ? pts[seg - 1u] : (p1 + (p1 - p2));
    const V3 p3 = (seg + 2u < n_ctrl) ? pts[seg + 2u] : (p2 + (p2 - p1));
    for (size_t k = 0u; k < sub; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(sub);
      const float t2 = t * t, t3 = t2 * t;
      dense.push_back((p1 * 2.0f + (p2 - p0) * t +
                       (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
                       (neg3(p0) + p1 * 3.0f - p2 * 3.0f + p3) * t3) *
                      0.5f);
    }
  }
  dense.push_back(pts.back());

  std::vector<float> cum_len(dense.size(), 0.0f);
  for (size_t i = 1u; i < dense.size(); ++i) cum_len[i] = cum_len[i - 1u] + len3(dense[i] - dense[i - 1u]);
  const float total = cum_len.back();
  if (total < 1e-6f) return {pts.front(), pts.back()};

  std::vector<V3> out(n_out);
  size_t cur = 0u;
  for (size_t i = 0u; i < n_out; ++i) {
    const float tgt = total * (static_cast<float>(i) / static_cast<float>(n_out - 1u));
    while (cur + 2u < dense.size() && cum_len[cur + 1u] < tgt) ++cur;
    const float alpha = clamp01((tgt - cum_len[cur]) / std::max(1e-8f, cum_len[cur + 1u] - cum_len[cur]));
    out[i] = lerp3(dense[cur], dense[cur + 1u], alpha);
  }
  return out;
}

struct StationInternal {
  IncisionStationSample pub{};
  V3 pos{}, normal{}, tangent{}, binormal{};
  float jag_center_m = 0.0f, jag_left_m = 0.0f, jag_right_m = 0.0f;
};

struct RibbonQuery {
  float s = 0.0f, u_eff_m = 0.0f, d_normal_m = 0.0f, d_long_outside_m = 0.0f;
  V3 normal{0.0f, 1.0f, 0.0f};
};

inline RibbonQuery query_cut_ribbon(const V3& p, const std::vector<StationInternal>& sts) noexcept {
  RibbonQuery rq{};
  const size_t n = sts.size();
  if (n < 2u) return rq;

  float best_d2 = std::numeric_limits<float>::max();
  size_t best_seg = 0u;
  float best_a = 0.0f;
  for (size_t i = 0u; i + 1u < n; ++i) {
    const V3 a = sts[i].pos, ab = sts[i + 1u].pos - a;
    const float ab2 = dot3(ab, ab);
    const float alpha = (ab2 > 1e-12f) ? clamp01(dot3(p - a, ab) / ab2) : 0.0f;
    const V3 d = p - (a + ab * alpha);
    const float d2 = dot3(d, d);
    if (d2 < best_d2) { best_d2 = d2; best_seg = i; best_a = alpha; }
  }

  const auto& s0 = sts[best_seg];
  const auto& s1 = sts[best_seg + 1u];
  const V3 c = lerp3(s0.pos, s1.pos, best_a);
  const V3 nrm = norm3(lerp3(s0.normal, s1.normal, best_a), s0.normal);
  const V3 bin = norm3(lerp3(s0.binormal, s1.binormal, best_a), s0.binormal);
  const V3 vec = p - c;
  rq.s = s0.pub.station_t + (s1.pub.station_t - s0.pub.station_t) * best_a;
  rq.u_eff_m = dot3(vec, bin) - (s0.jag_center_m + (s1.jag_center_m - s0.jag_center_m) * best_a);
  rq.d_normal_m = dot3(vec, nrm);
  rq.normal = nrm;
  if (best_seg == 0u && best_a <= 1e-5f) {
    rq.d_long_outside_m = std::max(0.0f, dot3(p - sts.front().pos, neg3(sts.front().tangent)));
  } else if (best_seg + 2u == n && best_a >= 1.0f - 1e-5f) {
    rq.d_long_outside_m = std::max(0.0f, dot3(p - sts.back().pos, sts.back().tangent));
  }
  return rq;
}

inline StationInternal sample_station_at_s(const std::vector<StationInternal>& sts, float s) noexcept {
  if (sts.empty()) return {};
  if (s <= 0.0f) return sts.front();
  if (s >= 1.0f) return sts.back();
  const float fidx = s * static_cast<float>(sts.size() - 1u);
  const size_t i0 = std::min(static_cast<size_t>(fidx), sts.size() - 2u);
  const float a = clamp01(fidx - static_cast<float>(i0));
  const float om = 1.0f - a;
  const auto& u = sts[i0];
  const auto& v = sts[i0 + 1u];

  StationInternal o{};
  o.pos = lerp3(u.pos, v.pos, a);
  o.normal = norm3(lerp3(u.normal, v.normal, a), u.normal);
  o.tangent = norm3(lerp3(u.tangent, v.tangent, a), u.tangent);
  o.binormal = norm3(lerp3(u.binormal, v.binormal, a), u.binormal);
  o.jag_center_m = u.jag_center_m * om + v.jag_center_m * a;
  o.jag_left_m = u.jag_left_m * om + v.jag_left_m * a;
  o.jag_right_m = u.jag_right_m * om + v.jag_right_m * a;

  const float hl = u.pub.half_gape_left_mm * om + v.pub.half_gape_left_mm * a;
  const float hr = u.pub.half_gape_right_mm * om + v.pub.half_gape_right_mm * a;
  o.pub = {
      s, to_arr3(o.pos), to_arr3(o.normal), to_arr3(o.tangent), to_arr3(o.binormal),
      to_arr3(norm3(lerp3(to_v3(u.pub.langer_tangent), to_v3(v.pub.langer_tangent), a))),
      u.pub.langer_angle_rad * om + v.pub.langer_angle_rad * a,
      u.pub.resting_tension_n_m * om + v.pub.resting_tension_n_m * a,
      u.pub.depth_mm * om + v.pub.depth_mm * a, hl, hr, hl + hr,
      u.pub.eversion_mm * om + v.pub.eversion_mm * a,
      u.pub.undermine_left_mm * om + v.pub.undermine_left_mm * a,
      u.pub.undermine_right_mm * om + v.pub.undermine_right_mm * a,
  };
  return o;
}

inline IncisionStratumTag build_stratum_tag(
    TissueStratumKind stratum, float depth_mm, float max_depth_mm,
    float station_t, int8_t wall_side, float color_jitter_01, float meniscus_01 = 0.0f) noexcept {
  const auto& row = kStratumTable[stratum_index(stratum)];
  const float shade = 0.92f + 0.16f * clamp01(color_jitter_01), m = clamp01(meniscus_01);
  // Fresh capillary blood-meniscus rim coating shifts dermal margin toward glossy arterial crimson
  const float r = clamp01(row.rgb[0] * shade * (1.0f - 0.52f * m) + 0.2912f * m);
  const float g = clamp01(row.rgb[1] * shade * (1.0f - 0.84f * m) + 0.0378f * m);
  const float b = clamp01(row.rgb[2] * shade * (1.0f - 0.82f * m) + 0.0451f * m);
  return {stratum, row.material, std::max(0.0f, depth_mm),
          (max_depth_mm > 1e-5f) ? clamp01(depth_mm / max_depth_mm) : 0.0f,
          clamp01(station_t), wall_side, {r, g, b},
          clamp01(row.wetness + (0.96f - row.wetness) * m),
          clamp01(row.vascularity + (0.95f - row.vascularity) * 0.65f * m),
          std::clamp(row.roughness * (1.0f - 0.62f * m), 0.09f, 0.95f)};
}

/// Computes normalized cross-section depth samples `tau in [0, 1]` hitting every exposed stratum.
std::vector<float> build_depth_profile_taus(const TissueStratigraphy& strat, float max_depth_mm) {
  const float dmax = std::max(0.05f, max_depth_mm);
  const std::array<std::pair<float, float>, 8> spans = {{
      {0.0f, strat.epidermis_end_mm},
      {strat.epidermis_end_mm, strat.papillary_dermis_end_mm},
      {strat.papillary_dermis_end_mm, strat.reticular_dermis_end_mm},
      {strat.reticular_dermis_end_mm, strat.subcutaneous_adipose_end_mm},
      {strat.subcutaneous_adipose_end_mm, strat.superficial_fascia_end_mm},
      {strat.superficial_fascia_end_mm, strat.deep_fascia_end_mm},
      {strat.deep_fascia_end_mm, strat.skeletal_muscle_end_mm},
      {strat.skeletal_muscle_end_mm, strat.skeletal_muscle_end_mm + 40.0f},
  }};
  std::vector<float> raw{0.0f};
  for (size_t k = 0u; k < spans.size(); ++k) {
    const float z0 = spans[k].first, z1 = spans[k].second;
    if (dmax <= z0 + 1e-4f) break;
    const float span = std::min(dmax, z1) - z0;
    if (span <= 1e-4f) continue;
    const int sub = (k == 3u) ? 4 : ((k == 2u || k == 6u) ? 3 : 2);
    for (int j = 1; j <= sub; ++j) {
      const float frac = static_cast<float>(j) / static_cast<float>(sub);
      const float z_s = (j < sub) ? (z0 + span * (frac - 0.06f)) : (z0 + span * 0.94f);
      raw.push_back(clamp01(z_s / dmax));
    }
  }
  raw.push_back(1.0f);
  std::sort(raw.begin(), raw.end());
  std::vector<float> out;
  for (float t : raw) {
    if (out.empty() || t - out.back() > 0.008f) out.push_back(t);
  }
  if (out.back() < 0.999f) out.push_back(1.0f);
  else out.back() = 1.0f;
  if (out.size() < 4u) out = {0.0f, 0.30f, 0.65f, 1.0f};
  return out;
}

/// Computes arc-length-weighted high-frequency lateral roughness RMS (mm) along a retracted rim chain.
float compute_rim_roughness_rms_mm(
    const ProceduralBoneMesh& skin_mesh, const std::vector<uint32_t>& rim_vids,
    const std::vector<float>& rim_s, const std::vector<StationInternal>& sts) noexcept {
  if (rim_vids.size() < 5u) return 0.0f;
  const size_t k = rim_vids.size();
  std::vector<float> lat_mm(k, 0.0f);
  for (size_t i = 0u; i < k; ++i) {
    const auto st = sample_station_at_s(sts, rim_s[i]);
    lat_mm[i] = dot3(read_mesh_pos(skin_mesh, rim_vids[i]) - st.pos, st.binormal) * 1000.0f;
  }
  double sq_sum = 0.0;
  size_t cnt = 0u;
  for (size_t i = 1u; i + 1u < k; ++i) {
    const float ds = rim_s[i + 1u] - rim_s[i - 1u];
    const float alpha = (ds > 1e-5f) ? clamp01((rim_s[i] - rim_s[i - 1u]) / ds) : 0.5f;
    const double diff = static_cast<double>(lat_mm[i] - (lat_mm[i - 1u] * (1.0f - alpha) + lat_mm[i + 1u] * alpha));
    sq_sum += diff * diff;
    ++cnt;
  }
  return (cnt > 0u) ? static_cast<float>(std::sqrt(sq_sum / static_cast<double>(cnt))) : 0.0f;
}

}  // namespace

// ============================================================================
// Public Anatomical Region, Langer's Lines & Tissue Stratigraphy Evaluators
// ============================================================================

AnatomicalCutRegion infer_anatomical_cut_region(
    const std::array<float, 3>& world_pos, const std::array<float, 3>& surface_normal) noexcept {
  const float y_stand = (world_pos[1] < -0.05f) ? (world_pos[1] + 0.91f) : world_pos[1];
  const float ax = std::fabs(world_pos[0]);
  const V3 n = norm3(to_v3(surface_normal), V3{0.0f, 0.0f, 1.0f});

  if (y_stand < 0.11f) return AnatomicalCutRegion::Foot;
  if (y_stand < 0.48f) return AnatomicalCutRegion::LowerLeg;
  if (ax > 0.195f && y_stand >= 0.62f && y_stand < 1.42f) {
    if (y_stand < 0.84f) return AnatomicalCutRegion::Hand;
    return (y_stand < 1.08f) ? AnatomicalCutRegion::Forearm : AnatomicalCutRegion::UpperArm;
  }
  if (y_stand < 0.86f) {
    return (n.z >= -0.15f) ? AnatomicalCutRegion::AnteriorThigh : AnatomicalCutRegion::PosteriorThigh;
  }
  if (y_stand < 1.15f) return (n.z < -0.20f) ? AnatomicalCutRegion::Back : AnatomicalCutRegion::Abdomen;
  if (y_stand < 1.42f) return (n.z < -0.20f) ? AnatomicalCutRegion::Back : AnatomicalCutRegion::Chest;
  return (y_stand < 1.52f) ? AnatomicalCutRegion::Neck : AnatomicalCutRegion::Face;
}

LangerTensionSample evaluate_langer_tension(
    const std::array<float, 3>& world_pos, const std::array<float, 3>& surface_normal,
    AnatomicalCutRegion region, float age_years) noexcept {
  const AnatomicalCutRegion reg = (region == AnatomicalCutRegion::GenericAuto)
                                      ? infer_anatomical_cut_region(world_pos, surface_normal)
                                      : region;
  const auto& row = kRegionTable[region_index(reg)];
  const V3 n = norm3(to_v3(surface_normal), V3{0.0f, 0.0f, 1.0f});
  const V3 up{0.0f, 1.0f, 0.0f};
  const float side_sgn = (world_pos[0] >= 0.0f) ? 1.0f : -1.0f;

  V3 axial = up - n * dot3(up, n);
  if (len3(axial) < 1e-4f) axial = V3{0.0f, 0.0f, 1.0f} - n * n.z;
  axial = norm3(axial, V3{0.0f, 1.0f, 0.0f});
  const V3 circum = norm3(cross3(up, n), V3{1.0f, 0.0f, 0.0f});

  V3 ref_tan = circum;
  if (reg == AnatomicalCutRegion::Face) {
    const float y_stand = (world_pos[1] < -0.05f) ? (world_pos[1] + 0.91f) : world_pos[1];
    const float cheek_w = 1.0f - smoothstep01(1.62f, 1.67f, y_stand);
    ref_tan = norm3(circum + axial * (-0.42f * cheek_w * side_sgn), circum);
  } else {
    const bool axial_dom = (std::fabs(row.axial_w) >= std::fabs(row.circum_w));
    ref_tan = axial_dom ? norm3(axial * row.axial_w + circum * (row.circum_w * side_sgn), axial)
                        : norm3(circum * row.circum_w + axial * (row.axial_w * side_sgn), circum);
  }

  V3 proj = ref_tan - n * dot3(ref_tan, n);
  if (len3(proj) < 1e-5f) {
    proj = (std::fabs(n.y) < 0.85f) ? cross3(up, n) : cross3(V3{1.0f, 0.0f, 0.0f}, n);
  }

  // Chronological dermal elastin fragmentation & senescent delayed recoil across adult age 18..95y
  const float age_c = std::clamp(age_years, 18.0f, 95.0f);
  const float age_t = (age_c - 18.0f) / 77.0f;
  const float senesc = smoothstep01(55.0f, 92.0f, age_c);
  const float elastin = std::clamp(1.0f - 0.44f * std::pow(age_t, 1.20f) - 0.16f * senesc, 0.36f, 1.0f);
  return {
      to_arr3(norm3(proj, V3{1.0f, 0.0f, 0.0f})),
      row.base_tension_n_m * elastin,
      row.kappa * (0.85f + 0.15f * elastin),
      elastin,
      reg,
  };
}

TissueStratigraphy evaluate_tissue_stratigraphy(
    AnatomicalCutRegion region, float age_years, float adiposity_factor) noexcept {
  const AnatomicalCutRegion reg =
      (region == AnatomicalCutRegion::GenericAuto) ? AnatomicalCutRegion::Forearm : region;
  const auto& row = kRegionTable[region_index(reg)];
  const float age_c = std::clamp(age_years, 18.0f, 95.0f);
  const float age_t = (age_c - 18.0f) / 77.0f;
  const float senesc = smoothstep01(55.0f, 92.0f, age_c);
  const float adip = std::clamp(adiposity_factor, 0.40f, 2.50f);

  TissueStratigraphy s{};
  s.region = reg;
  s.epidermis_thickness_mm = std::max(0.055f, row.epi_mm * (1.0f - 0.15f * age_t - 0.09f * senesc));
  const float derm = std::max(0.48f, row.derm_mm * (1.0f - 0.32f * age_t - 0.14f * senesc));
  const float pap_frac = 0.22f - 0.04f * senesc;
  s.papillary_dermis_thickness_mm = derm * pap_frac;
  s.reticular_dermis_thickness_mm = derm * (1.0f - pap_frac);
  s.subcutaneous_adipose_thickness_mm = std::max(0.75f, row.sat_mm * adip * (1.0f - 0.10f * senesc));
  s.superficial_fascia_thickness_mm = row.sup_fascia_mm;
  s.deep_fascia_thickness_mm = row.deep_fascia_mm;
  s.skeletal_muscle_thickness_mm = std::max(4.0f, row.muscle_mm * (1.0f - 0.26f * std::pow(age_t, 1.35f)));

  s.epidermis_end_mm = s.epidermis_thickness_mm;
  s.papillary_dermis_end_mm = s.epidermis_end_mm + s.papillary_dermis_thickness_mm;
  s.reticular_dermis_end_mm = s.papillary_dermis_end_mm + s.reticular_dermis_thickness_mm;
  s.subcutaneous_adipose_end_mm = s.reticular_dermis_end_mm + s.subcutaneous_adipose_thickness_mm;
  s.superficial_fascia_end_mm = s.subcutaneous_adipose_end_mm + s.superficial_fascia_thickness_mm;
  s.deep_fascia_end_mm = s.superficial_fascia_end_mm + s.deep_fascia_thickness_mm;
  s.skeletal_muscle_end_mm = s.deep_fascia_end_mm + s.skeletal_muscle_thickness_mm;
  return s;
}

TissueStratumKind classify_stratum_at_depth(const TissueStratigraphy& strat, float depth_mm) noexcept {
  if (depth_mm <= strat.epidermis_end_mm) return TissueStratumKind::Epidermis;
  if (depth_mm <= strat.papillary_dermis_end_mm) return TissueStratumKind::PapillaryDermis;
  if (depth_mm <= strat.reticular_dermis_end_mm) return TissueStratumKind::ReticularDermis;
  if (depth_mm <= strat.subcutaneous_adipose_end_mm) return TissueStratumKind::SubcutaneousAdipose;
  if (depth_mm <= strat.superficial_fascia_end_mm) return TissueStratumKind::SuperficialFascia;
  if (depth_mm <= strat.deep_fascia_end_mm) return TissueStratumKind::DeepFascia;
  if (depth_mm <= strat.skeletal_muscle_end_mm) return TissueStratumKind::SkeletalMuscle;
  return TissueStratumKind::PeriosteumBone;
}

BoneMaterialKind stratum_to_material_kind(TissueStratumKind stratum) noexcept {
  return kStratumTable[stratum_index(stratum)].material;
}

std::array<float, 3> stratum_base_color_rgb(TissueStratumKind stratum) noexcept {
  return kStratumTable[stratum_index(stratum)].rgb;
}

const char* tissue_stratum_name(TissueStratumKind stratum) noexcept {
  return kStratumTable[stratum_index(stratum)].name;
}

const char* anatomical_cut_region_name(AnatomicalCutRegion region) noexcept {
  return kRegionTable[region_index(region)].name;
}

// ============================================================================
// Topological Skin Mesh Splitting, Retraction & Multi-Strata Wound Synthesis
// ============================================================================

SoftTissueIncisionResult apply_soft_tissue_incision(
    const ProceduralBoneMesh& input_skin_mesh, const SoftTissueIncisionSpec& spec) {
  SoftTissueIncisionResult res{};
  res.split_skin_mesh = input_skin_mesh;
  const size_t nv_in = input_skin_mesh.positions.size() / 3u;
  const size_t nt_in = input_skin_mesh.indices.size() / 3u;
  if (nv_in < 3u || nt_in == 0u || spec.polyline_world.size() < 2u || spec.max_depth_mm <= 0.0f) {
    res.periwound_erythema.assign(nv_in, 0.0f);
    res.wetness_seed.assign(nv_in, 0.0f);
    return res;
  }

  ProceduralBoneMesh base_mesh = input_skin_mesh;
  if (base_mesh.normals.size() != base_mesh.positions.size()) recompute_mesh_normals(base_mesh);

  // 1. Resample cut polyline smoothly and project stations onto skin mesh surface
  const size_t n_stations = static_cast<size_t>(std::clamp(spec.station_count, 24u, 96u));
  const std::vector<V3> raw_pts = resample_polyline_smooth(spec.polyline_world, n_stations);
  if (raw_pts.size() < 2u) {
    res.periwound_erythema.assign(nv_in, 0.0f);
    res.wetness_seed.assign(nv_in, 0.0f);
    return res;
  }

  V3 poly_mn{1e9f, 1e9f, 1e9f}, poly_mx{-1e9f, -1e9f, -1e9f};
  for (const V3& p : raw_pts) {
    poly_mn = {std::min(poly_mn.x, p.x), std::min(poly_mn.y, p.y), std::min(poly_mn.z, p.z)};
    poly_mx = {std::max(poly_mx.x, p.x), std::max(poly_mx.y, p.y), std::max(poly_mx.z, p.z)};
  }
  const float pad_m = 0.08f;
  std::vector<uint32_t> cand_tris;
  cand_tris.reserve(std::min<size_t>(nt_in, 4096u));
  for (size_t t = 0u; t < nt_in; ++t) {
    const uint32_t i0 = base_mesh.indices[t * 3u], i1 = base_mesh.indices[t * 3u + 1u], i2 = base_mesh.indices[t * 3u + 2u];
    if (i0 >= nv_in || i1 >= nv_in || i2 >= nv_in) continue;
    const V3 p0 = read_mesh_pos(base_mesh, i0), p1 = read_mesh_pos(base_mesh, i1), p2 = read_mesh_pos(base_mesh, i2);
    if (std::max({p0.x, p1.x, p2.x}) < poly_mn.x - pad_m || std::min({p0.x, p1.x, p2.x}) > poly_mx.x + pad_m ||
        std::max({p0.y, p1.y, p2.y}) < poly_mn.y - pad_m || std::min({p0.y, p1.y, p2.y}) > poly_mx.y + pad_m ||
        std::max({p0.z, p1.z, p2.z}) < poly_mn.z - pad_m || std::min({p0.z, p1.z, p2.z}) > poly_mx.z + pad_m) {
      continue;
    }
    cand_tris.push_back(static_cast<uint32_t>(t));
  }
  if (cand_tris.empty()) {
    cand_tris.resize(nt_in);
    for (size_t t = 0u; t < nt_in; ++t) cand_tris[t] = static_cast<uint32_t>(t);
  }

  std::vector<StationInternal> sts(raw_pts.size());
  bs::parallel_for_range(
      0u, raw_pts.size(),
      [&](size_t b, size_t e) {
        for (size_t si = b; si < e; ++si) {
          const V3 q = raw_pts[si];
          float best_d2 = std::numeric_limits<float>::max();
          V3 best_p = q, best_n{0.0f, 0.0f, 1.0f};
          for (uint32_t ti : cand_tris) {
            const uint32_t i0 = base_mesh.indices[static_cast<size_t>(ti) * 3u];
            const uint32_t i1 = base_mesh.indices[static_cast<size_t>(ti) * 3u + 1u];
            const uint32_t i2 = base_mesh.indices[static_cast<size_t>(ti) * 3u + 2u];
            const V3 a = read_mesh_pos(base_mesh, i0), bb = read_mesh_pos(base_mesh, i1), c = read_mesh_pos(base_mesh, i2);
            std::array<float, 3> bary{};
            const V3 cp = closest_point_on_triangle(q, a, bb, c, bary);
            const V3 diff = q - cp;
            const float d2 = dot3(diff, diff);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_p = cp;
              const V3 fn = norm3(cross3(bb - a, c - a), V3{0.0f, 0.0f, 1.0f});
              best_n = norm3(read_mesh_norm(base_mesh, i0) * bary[0] + read_mesh_norm(base_mesh, i1) * bary[1] +
                                 read_mesh_norm(base_mesh, i2) * bary[2],
                             fn);
            }
          }
          sts[si].pos = best_p;
          sts[si].normal = best_n;
        }
      },
      4u);

  std::vector<float> arc_m(sts.size(), 0.0f);
  for (size_t i = 1u; i < sts.size(); ++i) arc_m[i] = arc_m[i - 1u] + len3(sts[i].pos - sts[i - 1u].pos);
  const float cut_length_m = arc_m.back();
  if (cut_length_m < 0.0005f) {
    res.periwound_erythema.assign(nv_in, 0.0f);
    res.wetness_seed.assign(nv_in, 0.0f);
    return res;
  }
  res.incision_length_mm = cut_length_m * 1000.0f;
  res.max_depth_mm = spec.max_depth_mm;

  const size_t mid_idx = sts.size() / 2u;
  const AnatomicalCutRegion resolved_reg =
      (spec.region == AnatomicalCutRegion::GenericAuto)
          ? infer_anatomical_cut_region(to_arr3(sts[mid_idx].pos), to_arr3(sts[mid_idx].normal))
          : spec.region;
  res.resolved_region = resolved_reg;
  res.stratigraphy = evaluate_tissue_stratigraphy(resolved_reg, spec.age_years, spec.adiposity_factor);

  // Compute continuous (T, N, B) surface frames and Langer anisotropic gaping biomechanics
  const float taper_frac = std::clamp(spec.taper_fraction, 0.05f, 0.48f);
  const float bevel_rad = std::clamp(spec.bevel_angle_deg, -55.0f, 55.0f) * kDegToRad;
  const float tan_bevel = std::tan(bevel_rad), sin_bevel = std::sin(bevel_rad);
  const float irreg = clamp01(spec.edge_irregularity);
  const float closure = clamp01(spec.closure_factor);
  const float open_factor = std::pow(clamp01(1.0f - closure), 1.35f);
  const float pose_scale = std::max(0.15f, 1.0f + 2.8f * spec.pose_stretch_strain);
  const float f_len = std::clamp(std::pow(res.incision_length_mm / 50.0f, 0.65f), 0.25f, 1.85f);
  const float age_senesc = smoothstep01(55.0f, 92.0f, std::clamp(spec.age_years, 18.0f, 95.0f));

  float max_half_gape_mm = 0.0f;
  double sum_gape_mm = 0.0, sum_langer_deg = 0.0;
  for (size_t i = 0u; i < sts.size(); ++i) {
    const float s = arc_m[i] / cut_length_m;
    const V3 prev_p = (i > 0u) ? sts[i - 1u].pos : sts[i].pos;
    const V3 next_p = (i + 1u < sts.size()) ? sts[i + 1u].pos : sts[i].pos;
    V3 tang = next_p - prev_p;
    tang = norm3(tang - sts[i].normal * dot3(tang, sts[i].normal), V3{0.0f, 1.0f, 0.0f});
    V3 bin = norm3(cross3(sts[i].normal, tang), V3{1.0f, 0.0f, 0.0f});
    if (i > 0u && dot3(bin, sts[i - 1u].binormal) < 0.0f) bin = neg3(bin);
    sts[i].tangent = tang;
    sts[i].binormal = bin;

    const auto lt = evaluate_langer_tension(to_arr3(sts[i].pos), to_arr3(sts[i].normal), resolved_reg, spec.age_years);
    const float cos_th = std::clamp(std::fabs(dot3(tang, norm3(to_v3(lt.langer_tangent), tang))), 0.0f, 1.0f);
    const float sin2_th = std::max(0.0f, 1.0f - cos_th * cos_th);
    const float langer_ang = std::acos(cos_th);

    const float depth_env = std::pow(clamp01(smoothstep01(0.0f, taper_frac, s) * smoothstep01(0.0f, taper_frac, 1.0f - s)), 0.85f);
    const float depth_jag = std::clamp(1.0f + eval_laceration_wave_mm(s, irreg, 0.12f, spec.seed, 1u), 0.78f, 1.22f);
    const float depth_mm = std::max(0.0f, spec.max_depth_mm * depth_env * depth_jag);

    const float epi_t = clamp01(depth_mm / std::max(0.05f, res.stratigraphy.epidermis_end_mm));
    const float derm_t = clamp01((depth_mm - res.stratigraphy.epidermis_end_mm) /
                                 std::max(0.30f, res.stratigraphy.reticular_dermis_end_mm - res.stratigraphy.epidermis_end_mm));
    const float subq_t = clamp01((depth_mm - res.stratigraphy.reticular_dermis_end_mm) /
                                 std::max(1.00f, res.stratigraphy.deep_fascia_end_mm - res.stratigraphy.reticular_dermis_end_mm));
    const float fasc_t = clamp01((depth_mm - res.stratigraphy.deep_fascia_end_mm) / 4.5f);
    const float f_depth = 0.025f * epi_t + 0.62f * std::pow(smoothstep01(0.0f, 1.0f, derm_t), 1.20f) +
                          0.34f * smoothstep01(0.0f, 1.0f, subq_t) + 0.18f * smoothstep01(0.0f, 1.0f, fasc_t);

    // Viscoelastic delayed recoil dampens immediate elastic snap-back in senescent 75..95y skin
    const float recoil_damping = 0.78f + 0.22f * lt.elastin_recoil_01;
    const float tip_env = std::pow(std::max(0.0f, std::sin(kPi * s)), 0.85f);
    const float base_half = 1.48f * f_len * f_depth * (lt.resting_tension_n_m / 30.0f) * recoil_damping *
                            (1.0f + lt.anisotropy_kappa * sin2_th) * pose_scale * open_factor * tip_env;
    // Keep a microscopic 35-um hairline surgical coaptation slit at full suture closure to prevent Z-fighting
    const float closed_slit = (closure > 0.0f && depth_mm > 0.05f) ? (0.035f * closure * tip_env) : 0.0f;
    const float asym = 0.24f * sin_bevel;
    const float half_l = std::max(closed_slit, base_half * (1.0f + asym));
    const float half_r = std::max(closed_slit, base_half * (1.0f - asym));
    const float total_gape = half_l + half_r;
    const float und_l = (bevel_rad > 0.0f) ? (depth_mm * tan_bevel) : 0.0f;
    const float und_r = (bevel_rad < 0.0f) ? (depth_mm * (-tan_bevel)) : 0.0f;
    // Gently rolled dermal edge on perpendicular cuts + surgical coaptation eversion ridge when sutured
    const float langer_roll = 0.70f + 0.58f * sin2_th;
    const float open_ever = std::min(1.55f, (0.095f * total_gape + 0.24f * clamp01(depth_mm / 3.5f)) *
                                                langer_roll * (0.55f + 0.45f * lt.elastin_recoil_01)) *
                            open_factor;
    const float suture_bite = 0.86f + 0.14f * std::cos(2.0f * kPi * (res.incision_length_mm / 6.5f) * s);
    const float close_ever = 0.36f * smoothstep01(0.18f, 0.96f, closure) * clamp01(depth_mm / 2.5f) * suture_bite;
    const float eversion_mm = (open_ever + close_ever) * tip_env;

    const float max_cjag = std::min(2.2f, 0.045f * res.incision_length_mm);
    const float max_ljag = std::min(2.4f, 0.28f * total_gape + 1.05f * open_factor);
    sts[i].jag_center_m = eval_laceration_wave_mm(s, irreg, max_cjag, spec.seed, 2u) * tip_env * 0.001f;
    sts[i].jag_left_m = eval_laceration_wave_mm(s, irreg, max_ljag, spec.seed, 3u) * tip_env * 0.001f;
    sts[i].jag_right_m = eval_laceration_wave_mm(s, irreg, max_ljag, spec.seed, 4u) * tip_env * 0.001f;

    sts[i].pub = {
        s, to_arr3(sts[i].pos), to_arr3(sts[i].normal), to_arr3(tang), to_arr3(bin), lt.langer_tangent,
        langer_ang, lt.resting_tension_n_m, depth_mm, half_l, half_r, total_gape, eversion_mm, und_l, und_r,
    };
    max_half_gape_mm = std::max(max_half_gape_mm, std::max(half_l, half_r));
    res.max_gape_width_mm = std::max(res.max_gape_width_mm, total_gape);
    res.max_undermine_left_mm = std::max(res.max_undermine_left_mm, und_l);
    res.max_undermine_right_mm = std::max(res.max_undermine_right_mm, und_r);
    sum_gape_mm += static_cast<double>(total_gape);
    sum_langer_deg += static_cast<double>(langer_ang * kRadToDeg);
  }
  res.mean_gape_width_mm = static_cast<float>(sum_gape_mm / static_cast<double>(sts.size()));
  res.mean_langer_angle_deg = static_cast<float>(sum_langer_deg / static_cast<double>(sts.size()));
  res.stations.reserve(sts.size());
  for (const auto& st : sts) res.stations.push_back(st.pub);

  // 2. Parallel vertex ribbon classification & contiguous dual-path OpenSplit extraction
  const float max_half_gape_m = max_half_gape_mm * 0.001f;
  // Slightly wider elastic decay in aged skin reflects delayed viscoelastic recoil dissipation
  const float decay_m = std::max(0.014f, (3.4f + 0.45f * age_senesc) * max_half_gape_m);
  const float cutoff_m = 3.2f * decay_m;
  const float surface_tol_m = std::clamp(0.35f * cut_length_m, 0.020f, 0.055f);

  std::vector<float> v_s(nv_in, 0.0f), v_u_eff(nv_in, 0.0f), v_d_long(nv_in, 1e6f);
  std::vector<int8_t> v_side(nv_in, 1);
  std::vector<uint8_t> v_front_ok(nv_in, 0u);
  const float inf_pad = cutoff_m + surface_tol_m + 0.015f;
  bs::parallel_for_range(
      0u, nv_in,
      [&](size_t b, size_t e) {
        for (size_t vi = b; vi < e; ++vi) {
          const V3 p = read_mesh_pos(base_mesh, static_cast<uint32_t>(vi));
          if (p.x < poly_mn.x - inf_pad || p.x > poly_mx.x + inf_pad ||
              p.y < poly_mn.y - inf_pad || p.y > poly_mx.y + inf_pad ||
              p.z < poly_mn.z - inf_pad || p.z > poly_mx.z + inf_pad) {
            continue;
          }
          const RibbonQuery rq = query_cut_ribbon(p, sts);
          const V3 vn = read_mesh_norm(base_mesh, static_cast<uint32_t>(vi));
          // Simulation-of-Simplicity micro-perturbation prevents cut iso-contour hitting exact mesh vertices
          const float u_so = (std::fabs(rq.u_eff_m) < 0.00018f)
                                 ? ((rq.u_eff_m >= 0.0f) ? 0.00018f : -0.00018f)
                                 : rq.u_eff_m;
          v_s[vi] = rq.s;
          v_u_eff[vi] = u_so;
          v_d_long[vi] = rq.d_long_outside_m;
          v_side[vi] = (u_so >= 0.0f) ? int8_t{1} : int8_t{-1};
          v_front_ok[vi] = (dot3(vn, rq.normal) > 0.12f && std::fabs(rq.d_normal_m) < surface_tol_m) ? 1u : 0u;
        }
      },
      256u);

  struct CandEdge {
    uint32_t a = 0u, b = 0u, tri0 = UINT32_MAX, tri1 = UINT32_MAX, left_vid = UINT32_MAX, right_vid = UINT32_MAX;
    float t_ab = 0.5f, s_hit = 0.5f;
    bool active = false;
  };
  std::vector<CandEdge> cand_edges;
  std::unordered_map<uint64_t, uint32_t> edge_to_idx;
  edge_to_idx.reserve(256u);

  for (size_t t = 0u; t < nt_in; ++t) {
    const uint32_t tri[3] = {base_mesh.indices[t * 3u], base_mesh.indices[t * 3u + 1u], base_mesh.indices[t * 3u + 2u]};
    if (tri[0] >= nv_in || tri[1] >= nv_in || tri[2] >= nv_in) continue;
    if (!v_front_ok[tri[0]] && !v_front_ok[tri[1]] && !v_front_ok[tri[2]]) continue;

    const V3 p0 = read_mesh_pos(base_mesh, tri[0]), p1 = read_mesh_pos(base_mesh, tri[1]), p2 = read_mesh_pos(base_mesh, tri[2]);
    const RibbonQuery rqc = query_cut_ribbon((p0 + p1 + p2) * (1.0f / 3.0f), sts);
    if (dot3(norm3(cross3(p1 - p0, p2 - p0), V3{0.0f, 0.0f, 1.0f}), rqc.normal) <= 0.12f ||
        std::fabs(rqc.d_normal_m) >= surface_tol_m) {
      continue;
    }

    for (int e = 0; e < 3; ++e) {
      const uint32_t va = tri[e], vb = tri[(e + 1) % 3];
      if (v_side[va] == v_side[vb]) continue;
      const uint32_t lo = std::min(va, vb), hi = std::max(va, vb);
      const uint64_t key = make_edge_key(lo, hi);
      const auto it = edge_to_idx.find(key);
      if (it == edge_to_idx.end()) {
        const float denom = v_u_eff[lo] - v_u_eff[hi];
        const float t_lo = (std::fabs(denom) > 1e-8f) ? std::clamp(v_u_eff[lo] / denom, 0.005f, 0.995f) : 0.5f;
        const RibbonQuery rqh = query_cut_ribbon(lerp3(read_mesh_pos(base_mesh, lo), read_mesh_pos(base_mesh, hi), t_lo), sts);
        if (rqh.s > 0.004f && rqh.s < 0.996f && rqh.d_long_outside_m <= 1e-4f && std::fabs(rqh.d_normal_m) < surface_tol_m) {
          const uint32_t eidx = static_cast<uint32_t>(cand_edges.size());
          cand_edges.push_back({lo, hi, static_cast<uint32_t>(t), UINT32_MAX, UINT32_MAX, UINT32_MAX, t_lo, rqh.s, false});
          edge_to_idx.emplace(key, eidx);
        }
      } else if (cand_edges[it->second].tri1 == UINT32_MAX && cand_edges[it->second].tri0 != static_cast<uint32_t>(t)) {
        cand_edges[it->second].tri1 = static_cast<uint32_t>(t);
      }
    }
  }

  std::unordered_map<uint32_t, std::vector<uint32_t>> tri_to_edges;
  for (uint32_t ei = 0u; ei < static_cast<uint32_t>(cand_edges.size()); ++ei) {
    if (cand_edges[ei].tri0 != UINT32_MAX) tri_to_edges[cand_edges[ei].tri0].push_back(ei);
    if (cand_edges[ei].tri1 != UINT32_MAX) tri_to_edges[cand_edges[ei].tri1].push_back(ei);
  }

  std::vector<uint8_t> edge_vis(cand_edges.size(), 0u);
  std::vector<uint32_t> best_edge_chain, best_tri_chain;
  for (uint32_t start_e = 0u; start_e < static_cast<uint32_t>(cand_edges.size()); ++start_e) {
    if (edge_vis[start_e]) continue;
    std::vector<uint32_t> comp_edges, stack{start_e};
    edge_vis[start_e] = 1u;
    while (!stack.empty()) {
      const uint32_t ce = stack.back();
      stack.pop_back();
      comp_edges.push_back(ce);
      for (uint32_t ti : {cand_edges[ce].tri0, cand_edges[ce].tri1}) {
        if (ti == UINT32_MAX) continue;
        for (uint32_t ne : tri_to_edges[ti]) {
          if (!edge_vis[ne]) { edge_vis[ne] = 1u; stack.push_back(ne); }
        }
      }
    }
    if (comp_edges.size() <= best_edge_chain.size()) continue;

    uint32_t start_tri = UINT32_MAX, first_edge = comp_edges.front();
    for (uint32_t ei : comp_edges) {
      const uint32_t t0 = cand_edges[ei].tri0, t1 = cand_edges[ei].tri1;
      if (t0 != UINT32_MAX && tri_to_edges[t0].size() == 1u) { start_tri = t0; first_edge = ei; break; }
      if (t1 != UINT32_MAX && tri_to_edges[t1].size() == 1u) { start_tri = t1; first_edge = ei; break; }
      if (t1 == UINT32_MAX && t0 != UINT32_MAX) { start_tri = t0; first_edge = ei; }
    }
    if (start_tri == UINT32_MAX) start_tri = cand_edges[first_edge].tri0;

    std::vector<uint32_t> ord_e, ord_t{start_tri};
    std::unordered_map<uint32_t, uint8_t> used_e;
    uint32_t cur_t = start_tri, cur_e = first_edge;
    while (cur_e != UINT32_MAX && !used_e[cur_e]) {
      used_e[cur_e] = 1u;
      ord_e.push_back(cur_e);
      const uint32_t nxt_t = (cand_edges[cur_e].tri0 == cur_t) ? cand_edges[cur_e].tri1 : cand_edges[cur_e].tri0;
      if (nxt_t == UINT32_MAX) break;
      ord_t.push_back(nxt_t);
      uint32_t nxt_e = UINT32_MAX;
      for (uint32_t ne : tri_to_edges[nxt_t]) {
        if (!used_e[ne]) { nxt_e = ne; break; }
      }
      cur_t = nxt_t;
      cur_e = nxt_e;
    }
    if (ord_e.size() > best_edge_chain.size()) {
      best_edge_chain = std::move(ord_e);
      best_tri_chain = std::move(ord_t);
    }
  }

  if (best_edge_chain.empty()) {
    res.split_skin_mesh = std::move(base_mesh);
    res.periwound_erythema.assign(nv_in, 0.0f);
    res.wetness_seed.assign(nv_in, 0.0f);
    return res;
  }

  if (best_edge_chain.size() >= 2u) {
    if (cand_edges[best_edge_chain.front()].s_hit > cand_edges[best_edge_chain.back()].s_hit) {
      std::reverse(best_edge_chain.begin(), best_edge_chain.end());
      std::reverse(best_tri_chain.begin(), best_tri_chain.end());
    }
  } else if (best_tri_chain.size() == 2u) {
    auto tctr = [&](uint32_t ti) -> V3 {
      const size_t o = static_cast<size_t>(ti) * 3u;
      return (read_mesh_pos(base_mesh, base_mesh.indices[o]) + read_mesh_pos(base_mesh, base_mesh.indices[o + 1u]) +
              read_mesh_pos(base_mesh, base_mesh.indices[o + 2u])) * (1.0f / 3.0f);
    };
    if (len3(tctr(best_tri_chain.front()) - sts.front().pos) > len3(tctr(best_tri_chain.back()) - sts.front().pos)) {
      std::reverse(best_tri_chain.begin(), best_tri_chain.end());
    }
  }
  for (uint32_t ei : best_edge_chain) cand_edges[ei].active = true;

  // 3. Allocate seam & welded tip vertices and reconstruct manifold split skin triangles
  ProceduralBoneMesh split_mesh = base_mesh;
  split_mesh.indices.clear();
  split_mesh.indices.reserve(base_mesh.indices.size() + best_tri_chain.size() * 9u);

  struct VertDeformInfo {
    float s = 0.0f, u_abs_m = 0.0f, d_long_m = 1e6f;
    int8_t side = 0;
    uint8_t front_ok = 0u;
  };
  std::vector<VertDeformInfo> vinfo(nv_in);
  for (size_t vi = 0u; vi < nv_in; ++vi) {
    vinfo[vi] = {v_s[vi], std::fabs(v_u_eff[vi]), v_d_long[vi], v_side[vi], v_front_ok[vi]};
  }

  for (uint32_t ei : best_edge_chain) {
    auto& ce = cand_edges[ei];
    ce.left_vid = append_interp_vertex(split_mesh, ce.a, ce.b, ce.t_ab);
    ce.right_vid = append_interp_vertex(split_mesh, ce.a, ce.b, ce.t_ab);
    vinfo.push_back({ce.s_hit, 0.0f, 0.0f, int8_t{1}, 1u});
    vinfo.push_back({ce.s_hit, 0.0f, 0.0f, int8_t{-1}, 1u});
  }

  auto make_tip_vert = [&](uint32_t ti, const V3& target, float tip_s) -> uint32_t {
    const size_t o = static_cast<size_t>(ti) * 3u;
    const uint32_t i0 = base_mesh.indices[o], i1 = base_mesh.indices[o + 1u], i2 = base_mesh.indices[o + 2u];
    std::array<float, 3> bary{};
    closest_point_on_triangle(target, read_mesh_pos(base_mesh, i0), read_mesh_pos(base_mesh, i1),
                              read_mesh_pos(base_mesh, i2), bary);
    bary = {std::max(0.08f, bary[0]), std::max(0.08f, bary[1]), std::max(0.08f, bary[2])};
    const float inv = 1.0f / (bary[0] + bary[1] + bary[2]);
    const uint32_t vid = append_bary_vertex(split_mesh, i0, i1, i2, bary[0] * inv, bary[1] * inv, bary[2] * inv);
    vinfo.push_back({tip_s, 0.0f, 0.0f, int8_t{0}, 1u});
    return vid;
  };

  auto count_active_in_tri = [&](uint32_t ti) -> int {
    int c = 0;
    const size_t o = static_cast<size_t>(ti) * 3u;
    const uint32_t tri[3] = {base_mesh.indices[o], base_mesh.indices[o + 1u], base_mesh.indices[o + 2u]};
    for (int e = 0; e < 3; ++e) {
      const auto it = edge_to_idx.find(make_edge_key(tri[e], tri[(e + 1) % 3]));
      if (it != edge_to_idx.end() && cand_edges[it->second].active) ++c;
    }
    return c;
  };

  std::unordered_map<uint32_t, uint32_t> tri_tip_vid;
  uint32_t tip0_vid = UINT32_MAX, tip1_vid = UINT32_MAX;
  if (!best_tri_chain.empty()) {
    const uint32_t t_first = best_tri_chain.front(), t_last = best_tri_chain.back();
    if (count_active_in_tri(t_first) == 1) {
      tip0_vid = make_tip_vert(t_first, sts.front().pos, 0.0f);
      tri_tip_vid[t_first] = tip0_vid;
    }
    if (t_last != t_first && count_active_in_tri(t_last) == 1) {
      tip1_vid = make_tip_vert(t_last, sts.back().pos, 1.0f);
      tri_tip_vid[t_last] = tip1_vid;
    }
  }

  uint32_t split_tri_count = 0u;
  for (size_t t = 0u; t < nt_in; ++t) {
    const uint32_t tri[3] = {base_mesh.indices[t * 3u], base_mesh.indices[t * 3u + 1u], base_mesh.indices[t * 3u + 2u]};
    if (tri[0] >= nv_in || tri[1] >= nv_in || tri[2] >= nv_in) continue;

    int act[3] = {-1, -1, -1}, n_act = 0;
    for (int e = 0; e < 3; ++e) {
      const auto it = edge_to_idx.find(make_edge_key(tri[e], tri[(e + 1) % 3]));
      if (it != edge_to_idx.end() && cand_edges[it->second].active) {
        act[e] = static_cast<int>(it->second);
        ++n_act;
      }
    }
    if (n_act == 0) {
      split_mesh.indices.insert(split_mesh.indices.end(), {tri[0], tri[1], tri[2]});
    } else if (n_act == 2) {
      ++split_tri_count;
      const int u_e = (act[0] < 0) ? 0 : ((act[1] < 0) ? 1 : 2);
      const int ia = (u_e + 2) % 3, ib = u_e, ic = (u_e + 1) % 3;
      const uint32_t a = tri[ia], b = tri[ib], c = tri[ic];
      const auto& ce_ab = cand_edges[static_cast<size_t>(act[ia])];
      const auto& ce_ca = cand_edges[static_cast<size_t>(act[ic])];
      const bool a_left = (v_side[a] > 0);
      const uint32_t mab_a = a_left ? ce_ab.left_vid : ce_ab.right_vid;
      const uint32_t mab_bc = a_left ? ce_ab.right_vid : ce_ab.left_vid;
      const uint32_t mac_a = a_left ? ce_ca.left_vid : ce_ca.right_vid;
      const uint32_t mac_bc = a_left ? ce_ca.right_vid : ce_ca.left_vid;
      split_mesh.indices.insert(split_mesh.indices.end(), {a, mab_a, mac_a, mab_bc, b, c, mab_bc, c, mac_bc});
    } else if (n_act == 1) {
      ++split_tri_count;
      const int s_e = (act[0] >= 0) ? 0 : ((act[1] >= 0) ? 1 : 2);
      const uint32_t a = tri[s_e], b = tri[(s_e + 1) % 3], c = tri[(s_e + 2) % 3];
      const auto& ce_ab = cand_edges[static_cast<size_t>(act[s_e])];
      const auto tit = tri_tip_vid.find(static_cast<uint32_t>(t));
      uint32_t vt = UINT32_MAX;
      if (tit != tri_tip_vid.end()) {
        vt = tit->second;
      } else {
        const V3 mid_e = lerp3(read_mesh_pos(base_mesh, a), read_mesh_pos(base_mesh, b), 0.5f);
        const V3 tgt = (len3(mid_e - sts.front().pos) < len3(mid_e - sts.back().pos)) ? sts.front().pos : sts.back().pos;
        vt = make_tip_vert(static_cast<uint32_t>(t), tgt, ce_ab.s_hit);
      }
      const bool a_left = (v_side[a] > 0);
      const uint32_t mab_a = a_left ? ce_ab.left_vid : ce_ab.right_vid;
      const uint32_t mab_b = a_left ? ce_ab.right_vid : ce_ab.left_vid;
      split_mesh.indices.insert(split_mesh.indices.end(), {a, mab_a, vt, mab_b, b, vt, b, c, vt, c, a, vt});
    }
  }
  res.split_triangle_count = split_tri_count;

  std::vector<uint32_t> left_rim_vids, right_rim_vids;
  std::vector<float> rim_s;
  const bool has_tip0 = (tip0_vid != UINT32_MAX), has_tip1 = (tip1_vid != UINT32_MAX);
  const size_t rim_count = best_edge_chain.size() + (has_tip0 ? 1u : 0u) + (has_tip1 ? 1u : 0u);
  left_rim_vids.reserve(rim_count);
  right_rim_vids.reserve(rim_count);
  rim_s.reserve(rim_count);
  if (has_tip0) { left_rim_vids.push_back(tip0_vid); right_rim_vids.push_back(tip0_vid); rim_s.push_back(0.0f); }
  for (uint32_t ei : best_edge_chain) {
    left_rim_vids.push_back(cand_edges[ei].left_vid);
    right_rim_vids.push_back(cand_edges[ei].right_vid);
    rim_s.push_back(cand_edges[ei].s_hit);
  }
  if (has_tip1) { left_rim_vids.push_back(tip1_vid); right_rim_vids.push_back(tip1_vid); rim_s.push_back(1.0f); }

  std::vector<V3> left_rim_rest(rim_count), right_rim_rest(rim_count);
  for (size_t i = 0u; i < rim_count; ++i) {
    left_rim_rest[i] = read_mesh_pos(split_mesh, left_rim_vids[i]);
    right_rim_rest[i] = read_mesh_pos(split_mesh, right_rim_vids[i]);
  }

  // 4. Parallel smooth Langer elastic retraction, rolled dermal eversion & blood-meniscus rim masks
  const size_t nv_split = split_mesh.positions.size() / 3u;
  res.periwound_erythema.assign(nv_split, 0.0f);
  res.wetness_seed.assign(nv_split, 0.0f);
  const float ev_decay_m = std::max(0.0055f, 1.15f * max_half_gape_m);
  const float jag_decay_m = std::max(0.0110f, 2.15f * max_half_gape_m);
  const float long_decay_m = std::max(0.024f, 1.85f * decay_m);
  const float ery_rad_m = 0.006f + 0.008f * clamp01(spec.max_depth_mm / 10.0f) + 0.004f * irreg;
  const float wet_rad_m = (0.0028f + 0.0058f * clamp01(spec.max_depth_mm / 8.0f)) * (0.45f + 0.55f * open_factor);
  const float meniscus_rad_m = 0.0018f;
  const bool vascular_bleed = (spec.max_depth_mm >= 0.15f);
  const float ery_amp = 0.25f + 0.55f * clamp01(spec.max_depth_mm / 6.0f) + 0.20f * irreg;
  const float wet_amp = vascular_bleed ? (0.48f + 0.52f * clamp01((spec.max_depth_mm - 0.15f) / 6.0f)) : 0.0f;

  bs::parallel_for_range(
      0u, nv_split,
      [&](size_t b, size_t e) {
        for (size_t vi = b; vi < e; ++vi) {
          const auto& inf = vinfo[vi];
          if (!inf.front_ok) continue;
          const float r_dist = std::sqrt(inf.u_abs_m * inf.u_abs_m + inf.d_long_m * inf.d_long_m);
          const auto st = sample_station_at_s(sts, inf.s);

          if (inf.side != 0 && inf.d_long_m < long_decay_m && inf.u_abs_m < cutoff_m) {
            const float lf = 1.0f - smoothstep01(0.0f, long_decay_m, inf.d_long_m);
            const float lat_f = std::exp(-std::pow(inf.u_abs_m / decay_m, 1.6f)) * smoothstep01(cutoff_m, 0.0f, inf.u_abs_m);
            const float u_ev = inf.u_abs_m / ev_decay_m;
            const float ev_f = (0.86f + 0.22f * std::min(1.0f, u_ev * 1.8f)) *
                               std::exp(-std::pow(u_ev, 1.55f)) * smoothstep01(cutoff_m * 0.55f, 0.0f, inf.u_abs_m);
            const float base_w = ((inf.side > 0) ? st.pub.half_gape_left_mm : st.pub.half_gape_right_mm) * 0.001f;
            const float lip_jag = (inf.side > 0) ? st.jag_left_m : st.jag_right_m;
            const float eff_w = std::max(0.0f, base_w + lip_jag * std::exp(-inf.u_abs_m / jag_decay_m));
            const V3 disp = st.binormal * (static_cast<float>(inf.side) * eff_w * lat_f * lf) +
                            st.normal * ((st.pub.eversion_mm * 0.001f) * ev_f * lf);
            split_mesh.positions[vi * 3u] += disp.x;
            split_mesh.positions[vi * 3u + 1u] += disp.y;
            split_mesh.positions[vi * 3u + 2u] += disp.z;
          }
          if (r_dist < ery_rad_m * 2.5f) {
            const float rn = r_dist / ery_rad_m;
            const float jit = 0.88f + 0.24f * deterministic_hash01(static_cast<uint32_t>(vi) ^ spec.seed);
            res.periwound_erythema[vi] = clamp01(ery_amp * std::exp(-rn * rn) * jit);
          }
          if (vascular_bleed && r_dist < std::max(wet_rad_m, meniscus_rad_m) * 2.5f) {
            const float rn = r_dist / std::max(0.001f, wet_rad_m);
            const float rm = r_dist / meniscus_rad_m;
            const float gbias = (read_mesh_pos(split_mesh, static_cast<uint32_t>(vi)).y < st.pos.y) ? 1.22f : 0.90f;
            const float halo = wet_amp * std::exp(-rn * rn * 1.35f) * gbias;
            const float rim_meniscus = (0.58f + 0.38f * clamp01(spec.max_depth_mm / 4.0f)) *
                                       std::exp(-rm * rm * 1.8f) * gbias;
            res.wetness_seed[vi] = clamp01(std::max(halo, rim_meniscus));
          }
          if (split_mesh.vertex_ao.size() == nv_split && r_dist < 0.006f) {
            const float drop = (26.0f * open_factor + 12.0f * closure) * (1.0f - smoothstep01(0.0f, 0.006f, r_dist));
            split_mesh.vertex_ao[vi] =
                static_cast<uint8_t>(std::clamp(std::lround(static_cast<float>(split_mesh.vertex_ao[vi]) - drop), 90L, 255L));
          }
        }
      },
      256u);

  recompute_mesh_normals(split_mesh);
  res.rim_roughness_rms_mm = 0.5f * (compute_rim_roughness_rms_mm(split_mesh, left_rim_vids, rim_s, sts) +
                                     compute_rim_roughness_rms_mm(split_mesh, right_rim_vids, rim_s, sts));

  // 5. Synthesize watertight multi-strata interior wound cavity mesh stitched 1:1 to retracted rims
  ProceduralBoneMesh interior{};
  interior.fma_id = "FMA:WoundInterior";
  interior.name = spec.incision_name + "_Interior";
  interior.material = BoneMaterialKind::SkeletalMuscleBelly;
  interior.hounsfield_units = 45.0f;

  const bool has_j = (split_mesh.vertex_joint_id.size() == nv_split);
  const bool has_jb = (split_mesh.vertex_joint_id_b.size() == nv_split && split_mesh.vertex_joint_w_a.size() == nv_split);
  const std::vector<float> taus = build_depth_profile_taus(res.stratigraphy, spec.max_depth_mm);
  const size_t n_wall = taus.size();
  constexpr size_t n_floor_mid = 3u;
  const size_t q_count = 2u * n_wall + n_floor_mid;

  auto push_int_v = [&](const V3& p, const IncisionStratumTag& tag, uint8_t ao, float u, float v,
                        const V3& fib, uint32_t href) -> uint32_t {
    const uint32_t vid = static_cast<uint32_t>(interior.positions.size() / 3u);
    interior.positions.insert(interior.positions.end(), {p.x, p.y, p.z});
    interior.normals.insert(interior.normals.end(), {0.0f, 1.0f, 0.0f});
    interior.vertex_ao.push_back(ao);
    interior.vertex_material.push_back(static_cast<uint8_t>(tag.material_kind));
    const auto enc = encode_oct_fiber_i8(fib.x, fib.y, fib.z);
    interior.vertex_fiber_oct.insert(interior.vertex_fiber_oct.end(), {enc[0], enc[1]});
    interior.vertex_uv.insert(interior.vertex_uv.end(), {u, v});
    if (has_j) interior.vertex_joint_id.push_back(split_mesh.vertex_joint_id[href]);
    if (has_jb) {
      interior.vertex_joint_id_b.push_back(split_mesh.vertex_joint_id_b[href]);
      interior.vertex_joint_w_a.push_back(split_mesh.vertex_joint_w_a[href]);
    }
    res.interior_vertex_tags.push_back(tag);
    res.stratum_vertex_counts[stratum_index(tag.stratum)] += 1u;
    return vid;
  };

  std::vector<uint32_t> ring_start(rim_count, UINT32_MAX);
  std::vector<uint8_t> ring_is_tip(rim_count, 0u);
  res.left_rim_vertices.reserve(rim_count);
  res.right_rim_vertices.reserve(rim_count);

  for (size_t i = 0u; i < rim_count; ++i) {
    const float s = rim_s[i];
    const uint32_t l_svid = left_rim_vids[i], r_svid = right_rim_vids[i];
    const auto st = sample_station_at_s(sts, s);
    const bool is_tip = (l_svid == r_svid);
    ring_is_tip[i] = is_tip ? 1u : 0u;

    if (is_tip) {
      const V3 pt = read_mesh_pos(split_mesh, l_svid);
      const uint32_t tv = push_int_v(
          pt, build_stratum_tag(TissueStratumKind::Epidermis, 0.0f, spec.max_depth_mm, s, 0, 0.5f),
          230u, s, 0.5f, st.tangent, l_svid);
      ring_start[i] = tv;
      const IncisionRimVertex rv{l_svid, tv, to_arr3(pt), to_arr3(left_rim_rest[i]),
                                 to_arr3(read_mesh_norm(split_mesh, l_svid)), 0.0f, 0.0f, s, 0};
      res.left_rim_vertices.push_back(rv);
      res.right_rim_vertices.push_back(rv);
      continue;
    }

    const V3 p_l = read_mesh_pos(split_mesh, l_svid), p_r = read_mesh_pos(split_mesh, r_svid);
    const V3 p_mid = (p_l + p_r) * 0.5f, span_v = p_l - p_r;
    const float half_span_m = 0.5f * len3(span_v);
    const V3 b_raw = (half_span_m > 1e-5f) ? (span_v * (0.5f / half_span_m)) : st.binormal;
    const V3 b_loc = (dot3(b_raw, st.binormal) > 0.5f) ? b_raw : st.binormal;
    const V3 n_loc = st.normal;
    const float local_d_mm = std::max(0.05f, st.pub.depth_mm), local_d_m = local_d_mm * 0.001f;
    // Manual approximation / suturing narrows deep dead-space cavity proportionally
    const float close_cavity_scale = 0.42f + 0.58f * open_factor;
    const float floor_ratio = std::clamp((0.24f + 0.16f * clamp01(local_d_mm / 12.0f)) * close_cavity_scale, 0.14f, 0.40f);
    const float floor_half = half_span_m * floor_ratio;
    const float sin2_loc = std::sin(st.pub.langer_angle_rad) * std::sin(st.pub.langer_angle_rad);
    // Smooth convex dermal shoulder exponent (>1 gently rolls perpendicular Langer edges; <1 keeps parallel narrow)
    const float wall_exp = 0.85f + 0.45f * sin2_loc * (1.0f - 0.45f * age_senesc) * open_factor;
    const float prev_s = (i > 0u) ? rim_s[i - 1u] : s;
    const float next_s = (i + 1u < rim_count) ? rim_s[i + 1u] : s;
    const float local_step_m = std::max(0.0001f, 0.5f * (std::fabs(s - prev_s) + std::fabs(next_s - s)) * cut_length_m);
    const float relief_damp = smoothstep01(0.00025f, 0.0022f, local_step_m);
    const V3 fib_langer = norm3(to_v3(st.pub.langer_tangent), st.tangent);
    const float rete_wave = std::sin(s * res.incision_length_mm * 1.45f + deterministic_hash01(spec.seed ^ 0x29Au) * 6.2831853f);
    ring_start[i] = static_cast<uint32_t>(interior.positions.size() / 3u);

    auto emit_wall_v = [&](size_t r_idx, int8_t sgn, float v_uv) -> uint32_t {
      const float tau = taus[r_idx];
      float z_mm = local_d_mm * tau;
      // Subtle dermal-epidermal rete-ridge micro-undulation (flattens in senescent 90y skin)
      if (r_idx > 0u && r_idx + 1u < n_wall && std::fabs(z_mm - res.stratigraphy.epidermis_end_mm) < 0.25f) {
        const float max_dz = 0.18f * local_d_mm * std::min(tau - taus[r_idx - 1u], taus[r_idx + 1u] - tau);
        z_mm += std::min(max_dz, 0.042f * (1.0f - 0.65f * age_senesc)) * rete_wave * relief_damp;
      }
      const float z_m = z_mm * 0.001f;
      const TissueStratumKind sk = (r_idx == 0u) ? TissueStratumKind::Epidermis : classify_stratum_at_depth(res.stratigraphy, z_mm);
      V3 pos{}, v_fib = fib_langer;
      float jit = 0.5f, ao_bias = 0.0f, meniscus = 0.0f;
      if (r_idx == 0u) {
        pos = (sgn > 0) ? p_l : p_r;
        if (vascular_bleed) meniscus = 0.36f * (0.45f + 0.55f * open_factor);
      } else {
        float lat_m = half_span_m * (1.0f - (1.0f - floor_ratio) * std::pow(tau, wall_exp));
        const float bshift = z_m * tan_bevel;
        const float min_safe_lat = floor_half * 0.62f;
        const float ring_dz_m = local_d_m * (tau - taus[r_idx - 1u]);
        const float max_relief = 0.16f * std::min({ring_dz_m, half_span_m, local_step_m}) * relief_damp;
        if (sk == TissueStratumKind::Epidermis) {
          jit = 0.52f;
        } else if (sk == TissueStratumKind::PapillaryDermis || sk == TissueStratumKind::ReticularDermis) {
          const float derm_u = clamp01((z_mm - res.stratigraphy.epidermis_end_mm) /
                                       std::max(0.35f, res.stratigraphy.reticular_dermis_end_mm - res.stratigraphy.epidermis_end_mm));
          jit = 0.50f + 0.25f * rete_wave * (1.0f - derm_u);
          if (vascular_bleed) {
            const float g_lip = (dot3(b_loc * static_cast<float>(sgn), V3{0.0f, -1.0f, 0.0f}) > 0.1f) ? 1.15f : 0.92f;
            meniscus = clamp01(std::exp(-derm_u * derm_u * 3.8f) * (0.68f + 0.28f * open_factor) * g_lip);
          }
        } else if (sk == TissueStratumKind::SubcutaneousAdipose) {
          const V3 approx = p_mid + b_loc * (static_cast<float>(sgn) * lat_m + bshift) + n_loc * (-z_m);
          jit = eval_fat_lobule_bump01(approx, spec.seed);
          const float max_bulge = std::min({0.00042f, 0.24f * std::max(0.0f, lat_m - min_safe_lat), max_relief});
          lat_m = std::max(min_safe_lat, lat_m - max_bulge * jit * (0.35f + 0.65f * open_factor));
          ao_bias = -16.0f * (1.0f - jit);
        } else if (sk == TissueStratumKind::DeepFascia || sk == TissueStratumKind::SuperficialFascia) {
          lat_m = std::min(half_span_m, lat_m + std::min({0.00014f, 0.06f * half_span_m, max_relief}) * (0.40f + 0.60f * open_factor));
          jit = (sk == TissueStratumKind::DeepFascia) ? 0.82f : 0.68f;
          v_fib = norm3(st.tangent * 0.70f + b_loc * 0.70f, fib_langer);
        } else if (sk == TissueStratumKind::SkeletalMuscle) {
          const V3 approx = p_mid + b_loc * (static_cast<float>(sgn) * lat_m + bshift) + n_loc * (-z_m);
          jit = 0.5f + 0.5f * std::sin(dot3(approx, st.tangent) * 2100.0f + tau * 10.5f);
          const float max_m = std::min({0.00012f, 0.10f * std::max(0.0f, lat_m - min_safe_lat), 0.5f * max_relief});
          lat_m = std::max(min_safe_lat, lat_m - max_m * (jit - 0.5f));
          ao_bias = -10.0f * (1.0f - jit);
          v_fib = st.tangent;
        }
        pos = p_mid + b_loc * (static_cast<float>(sgn) * lat_m + bshift) + n_loc * (-z_m);
      }
      const uint8_t ao = static_cast<uint8_t>(std::clamp(std::lround(234.0f - 88.0f * tau + ao_bias), 110L, 244L));
      return push_int_v(pos, build_stratum_tag(sk, z_mm, spec.max_depth_mm, s, sgn, jit, meniscus), ao, s, v_uv,
                        v_fib, (sgn > 0) ? l_svid : r_svid);
    };

    uint32_t l_ivid = UINT32_MAX, r_ivid = UINT32_MAX;
    for (size_t r = 0u; r < n_wall; ++r) {
      const uint32_t v = emit_wall_v(r, int8_t{1}, 0.40f * static_cast<float>(r) / static_cast<float>(n_wall - 1u));
      if (r == 0u) l_ivid = v;
    }
    const float floor_bshift = local_d_m * tan_bevel;
    for (size_t f = 0u; f < n_floor_mid; ++f) {
      const float uf = static_cast<float>(f + 1u) / static_cast<float>(n_floor_mid + 1u);
      const float lsgn = 1.0f - 2.0f * uf, bowl = std::sin(kPi * uf);
      float z_m = local_d_m * (1.0f + 0.036f * bowl);
      V3 pos = p_mid + b_loc * (lsgn * floor_half + floor_bshift) + n_loc * (-z_m);
      const TissueStratumKind fs = classify_stratum_at_depth(res.stratigraphy, z_m * 1000.0f);
      float jit = 0.45f;
      V3 f_fib = fib_langer;
      const float floor_relief = 0.14f * std::min(local_d_m, local_step_m) * relief_damp;
      if (fs == TissueStratumKind::SubcutaneousAdipose) {
        jit = eval_fat_lobule_bump01(pos, spec.seed);
        z_m -= std::min({0.00018f, 0.045f * local_d_m, floor_relief}) * jit * open_factor;
        pos = p_mid + b_loc * (lsgn * floor_half + floor_bshift) + n_loc * (-z_m);
      } else if (fs == TissueStratumKind::SkeletalMuscle) {
        jit = 0.5f + 0.5f * std::sin(dot3(pos, st.tangent) * 2100.0f + lsgn * 8.0f);
        z_m -= std::min({0.00007f, 0.016f * local_d_m, 0.5f * floor_relief}) * (jit - 0.5f);
        pos = p_mid + b_loc * (lsgn * floor_half + floor_bshift) + n_loc * (-z_m);
        f_fib = st.tangent;
      }
      const float floor_meniscus = (vascular_bleed && fs != TissueStratumKind::Epidermis) ? (0.18f * bowl) : 0.0f;
      const uint8_t ao = static_cast<uint8_t>(std::clamp(std::lround(142.0f - 14.0f * bowl + 8.0f * (jit - 0.5f)), 112L, 162L));
      push_int_v(pos, build_stratum_tag(fs, z_m * 1000.0f, spec.max_depth_mm, s, 0, jit, floor_meniscus), ao, s,
                 0.40f + 0.20f * uf, f_fib, (lsgn >= 0.0f) ? l_svid : r_svid);
    }
    for (size_t k = 0u; k < n_wall; ++k) {
      const size_t r = (n_wall - 1u) - k;
      const uint32_t v = emit_wall_v(r, int8_t{-1}, 0.60f + 0.40f * static_cast<float>(k) / static_cast<float>(n_wall - 1u));
      if (r == 0u) r_ivid = v;
    }

    res.left_rim_vertices.push_back({l_svid, l_ivid, to_arr3(p_l), to_arr3(left_rim_rest[i]),
                                     to_arr3(read_mesh_norm(split_mesh, l_svid)),
                                     len3(p_l - left_rim_rest[i]) * 1000.0f, st.pub.eversion_mm, s, 1});
    res.right_rim_vertices.push_back({r_svid, r_ivid, to_arr3(p_r), to_arr3(right_rim_rest[i]),
                                      to_arr3(read_mesh_norm(split_mesh, r_svid)),
                                      len3(p_r - right_rim_rest[i]) * 1000.0f, st.pub.eversion_mm, s, -1});
  }

  interior.indices.reserve(rim_count * q_count * 6u);
  for (size_t i = 0u; i + 1u < rim_count; ++i) {
    const bool t0 = (ring_is_tip[i] != 0u), t1 = (ring_is_tip[i + 1u] != 0u);
    if (t0 && t1) continue;
    if (t0 && !t1) {
      for (size_t q = 0u; q + 1u < q_count; ++q) {
        interior.indices.insert(interior.indices.end(),
                                {ring_start[i], ring_start[i + 1u] + static_cast<uint32_t>(q + 1u),
                                 ring_start[i + 1u] + static_cast<uint32_t>(q)});
      }
    } else if (!t0 && t1) {
      for (size_t q = 0u; q + 1u < q_count; ++q) {
        interior.indices.insert(interior.indices.end(),
                                {ring_start[i] + static_cast<uint32_t>(q),
                                 ring_start[i] + static_cast<uint32_t>(q + 1u), ring_start[i + 1u]});
      }
    } else {
      for (size_t q = 0u; q + 1u < q_count; ++q) {
        const uint32_t a = ring_start[i] + static_cast<uint32_t>(q), b = a + 1u;
        const uint32_t d = ring_start[i + 1u] + static_cast<uint32_t>(q), c = d + 1u;
        interior.indices.insert(interior.indices.end(), {a, b, c, a, c, d});
      }
    }
  }
  recompute_mesh_normals(interior);
  // Align pinched acute-tip apex normals cleanly to surface normal so opposing left/right wall fans never bias them
  for (size_t i = 0u; i < rim_count; ++i) {
    if (ring_is_tip[i] != 0u && ring_start[i] != UINT32_MAX) {
      const V3 tn = sample_station_at_s(sts, rim_s[i]).normal;
      const size_t o = static_cast<size_t>(ring_start[i]) * 3u;
      interior.normals[o] = tn.x;
      interior.normals[o + 1u] = tn.y;
      interior.normals[o + 2u] = tn.z;
    }
  }

  const size_t n_int_v = interior.positions.size() / 3u, n_int_t = interior.indices.size() / 3u;
  V3 ctr{0.0f, 0.0f, 0.0f};
  for (size_t vi = 0u; vi < n_int_v; ++vi) ctr = ctr + read_mesh_pos(interior, static_cast<uint32_t>(vi));
  if (n_int_v > 0u) ctr = ctr * (1.0f / static_cast<float>(n_int_v));

  double area_m2 = 0.0, vol6 = 0.0;
  for (size_t t = 0u; t < n_int_t; ++t) {
    const V3 p0 = read_mesh_pos(interior, interior.indices[t * 3u]) - ctr;
    const V3 p1 = read_mesh_pos(interior, interior.indices[t * 3u + 1u]) - ctr;
    const V3 p2 = read_mesh_pos(interior, interior.indices[t * 3u + 2u]) - ctr;
    area_m2 += 0.5 * static_cast<double>(len3(cross3(p1 - p0, p2 - p0)));
    vol6 += static_cast<double>(dot3(p0, cross3(p1, p2)));
  }
  for (size_t i = 0u; i + 1u < rim_count; ++i) {
    const V3 l0 = read_mesh_pos(split_mesh, left_rim_vids[i]) - ctr;
    const V3 l1 = read_mesh_pos(split_mesh, left_rim_vids[i + 1u]) - ctr;
    const V3 r0 = read_mesh_pos(split_mesh, right_rim_vids[i]) - ctr;
    const V3 r1 = read_mesh_pos(split_mesh, right_rim_vids[i + 1u]) - ctr;
    vol6 += static_cast<double>(dot3(r0, cross3(l0, l1)) + dot3(r0, cross3(l1, r1)));
  }
  res.wound_surface_area_mm2 = static_cast<float>(area_m2 * 1.0e6);
  res.wound_volume_mm3 = static_cast<float>(std::fabs(vol6) / 6.0 * 1.0e9);

  // 6. Depth-stratified transected micro-vascular emitter placement (0 sites for <0.15 mm scratch)
  if (spec.max_depth_mm >= 0.15f) {
    auto spawn_tier = [&](IncisionVesselKind kind, float min_d_mm, float spacing_mm, uint32_t salt) {
      float s_lo = 1.0f, s_hi = 0.0f;
      bool any = false;
      for (size_t i = 1u; i + 1u < sts.size(); ++i) {
        if (sts[i].pub.depth_mm >= min_d_mm) {
          s_lo = std::min(s_lo, sts[i].pub.station_t);
          s_hi = std::max(s_hi, sts[i].pub.station_t);
          any = true;
        }
      }
      if (!any) return;
      const uint32_t n_sites = std::max<uint32_t>(
          1u, static_cast<uint32_t>(std::floor(std::max(0.5f, (s_hi - s_lo) * res.incision_length_mm) / spacing_mm)) + 1u);
      for (uint32_t k = 0u; k < n_sites; ++k) {
        const float s_pos = s_lo + (s_hi - s_lo) * ((static_cast<float>(k) + 0.5f) / static_cast<float>(n_sites));
        const auto st = sample_station_at_s(sts, s_pos);
        if (st.pub.depth_mm < min_d_mm) continue;
        const float ld = st.pub.depth_mm;
        const float fr = std::clamp((0.23f + 0.16f * clamp01(ld / 12.0f)) * (0.42f + 0.58f * open_factor), 0.12f, 0.40f);
        const int n_sides = (kind == IncisionVesselKind::Arteriole) ? 1 : 2;
        for (int si = 0; si < n_sides; ++si) {
          int8_t side = (si == 0) ? int8_t{1} : int8_t{-1};
          if (kind == IncisionVesselKind::Arteriole) side = (k % 3u == 0u) ? int8_t{1} : ((k % 3u == 1u) ? int8_t{-1} : int8_t{0});
          const float rnd = deterministic_hash01(spec.seed ^ (salt * 997u + k * 37u + static_cast<uint32_t>(si)));
          float vd = 0.0f, lum = 0.015f, prs = 25.0f, spo2 = 0.84f;
          if (kind == IncisionVesselKind::Capillary) {
            const float zlo = std::max(0.15f, res.stratigraphy.epidermis_end_mm + 0.04f);
            const float zhi = std::min(ld * 0.85f, res.stratigraphy.reticular_dermis_end_mm);
            vd = zlo + std::max(0.0f, zhi - zlo) * (0.20f + 0.65f * rnd);
            lum = 0.009f + 0.016f * rnd;
            prs = 22.0f + 10.0f * rnd;
            spo2 = 0.82f;
          } else if (kind == IncisionVesselKind::Venule) {
            const float zlo = std::max(2.20f, res.stratigraphy.reticular_dermis_end_mm + 0.25f);
            const float zhi = std::min(ld * 0.88f, res.stratigraphy.subcutaneous_adipose_end_mm);
            vd = zlo + std::max(0.0f, zhi - zlo) * (0.20f + 0.65f * rnd);
            lum = 0.09f + 0.18f * rnd;
            prs = 13.0f + 6.0f * rnd;
            spo2 = 0.70f;
          } else {
            const float zlo = std::max(6.00f, res.stratigraphy.deep_fascia_end_mm + 0.30f);
            const float zhi = std::max(zlo, ld * 0.94f);
            vd = (side == 0) ? ld : (zlo + (zhi - zlo) * (0.30f + 0.55f * rnd));
            lum = 0.18f + 0.34f * rnd;
            prs = 68.0f + 24.0f * rnd;
            spo2 = 0.97f;
          }
          const float tau = clamp01(vd / std::max(0.05f, ld));
          const float half_w = ((side >= 0) ? st.pub.half_gape_left_mm : st.pub.half_gape_right_mm) * 0.001f;
          const float lat_m = (side == 0) ? 0.0f : (static_cast<float>(side) * half_w * (1.0f - (1.0f - fr) * std::pow(tau, 0.85f)));
          const float z_m = vd * 0.001f;
          const V3 pos = st.pos + st.binormal * (lat_m + z_m * tan_bevel) + st.normal * (-z_m);
          const V3 exit_n = (side > 0) ? norm3(neg3(st.binormal) * 0.92f + st.normal * 0.39f, st.normal)
                                       : ((side < 0) ? norm3(st.binormal * 0.92f + st.normal * 0.39f, st.normal) : st.normal);
          res.vessel_sites.push_back({to_arr3(pos), to_arr3(exit_n), kind, lum, vd, s_pos, side,
                                      classify_stratum_at_depth(res.stratigraphy, vd), prs, spo2});
          if (kind == IncisionVesselKind::Capillary) res.capillary_count += 1u;
          else if (kind == IncisionVesselKind::Venule) res.venule_count += 1u;
          else res.arteriole_count += 1u;
        }
      }
    };
    spawn_tier(IncisionVesselKind::Capillary, 0.15f, 6.5f, 11u);
    spawn_tier(IncisionVesselKind::Venule, std::max(2.20f, res.stratigraphy.reticular_dermis_end_mm + 0.35f), 12.0f, 23u);
    spawn_tier(IncisionVesselKind::Arteriole, std::max(6.00f, res.stratigraphy.deep_fascia_end_mm + 0.40f), 17.5f, 37u);
  }

  res.split_skin_mesh = std::move(split_mesh);
  res.wound_interior_mesh = std::move(interior);
  res.valid = true;
  return res;
}

}  // namespace bs::anatomy
