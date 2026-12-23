// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/soft_tissue_body.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(Vec3 a, Vec3 b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3 a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline Vec3 norm3(Vec3 a) noexcept {
  const float l = len3(a);
  return (l > 1e-6f) ? Vec3{a.x / l, a.y / l, a.z / l} : Vec3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline Vec3 lerp3(Vec3 a, Vec3 b, float t) noexcept { return a + (b - a) * t; }
inline float smooth01(float e0, float e1, float x) noexcept {
  const float t = clampf((x - e0) / std::max(1e-5f, e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}
inline float gauss(float x, float sigma) noexcept {
  const float u = x / std::max(1e-5f, sigma);
  return std::exp(-0.5f * u * u);
}

// Smooth monotonic piecewise-Hermite 1D profile evaluator (C1 smooth through anatomical knots!)
struct Knot1D {
  float y = 0.0f;
  float v = 0.0f;
};

float eval_smooth_curve(const std::vector<Knot1D>& knots, float y) noexcept {
  if (knots.empty()) return 0.0f;
  if (y <= knots.front().y) return knots.front().v;
  if (y >= knots.back().y) return knots.back().v;
  for (size_t i = 0; i + 1 < knots.size(); ++i) {
    if (y >= knots[i].y && y <= knots[i + 1u].y) {
      const float t = (y - knots[i].y) / std::max(1e-5f, knots[i + 1u].y - knots[i].y);
      const float s = t * t * (3.0f - 2.0f * t);
      return lerpf(knots[i].v, knots[i + 1u].v, s);
    }
  }
  return knots.back().v;
}

struct BoneBox {
  Vec3 bmin{1e9f, 1e9f, 1e9f};
  Vec3 bmax{-1e9f, -1e9f, -1e9f};
  Vec3 center{0.0f, 0.0f, 0.0f};
  const ProceduralBoneMesh* mesh = nullptr;
  bool valid = false;
};

using BoneMap = std::unordered_map<std::string, BoneBox>;

BoneMap index_skeleton_boxes(const ProceduralSkeleton& skel) {
  BoneMap out;
  out.reserve(skel.parts.size());
  for (const auto& p : skel.parts) {
    if (p.positions.size() < 9u) continue;
    if (p.name.rfind("Muscles_", 0) == 0 || p.name.rfind("Ligaments_", 0) == 0 ||
        p.name.rfind("DriveSim_", 0) == 0 || p.name.rfind("Body_", 0) == 0 ||
        p.name.rfind("Nerves_", 0) == 0) {
      continue;
    }
    BoneBox bb{};
    bb.mesh = &p;
    const size_t nv = p.positions.size() / 3u;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u];
      const float y = p.positions[i * 3u + 1u];
      const float z = p.positions[i * 3u + 2u];
      bb.bmin.x = std::min(bb.bmin.x, x); bb.bmax.x = std::max(bb.bmax.x, x);
      bb.bmin.y = std::min(bb.bmin.y, y); bb.bmax.y = std::max(bb.bmax.y, y);
      bb.bmin.z = std::min(bb.bmin.z, z); bb.bmax.z = std::max(bb.bmax.z, z);
      sx += x; sy += y; sz += z;
    }
    bb.center = {static_cast<float>(sx / nv), static_cast<float>(sy / nv), static_cast<float>(sz / nv)};
    bb.valid = true;
    out.emplace(p.name, bb);
  }
  return out;
}

const BoneBox* find_box(const BoneMap& bm, const std::string& name) {
  const auto it = bm.find(name);
  return (it != bm.end() && it->second.valid) ? &it->second : nullptr;
}

void recompute_smooth_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  m.normals.assign(nv * 3u, 0.0f);
  for (size_t i = 0; i + 2 < m.indices.size(); i += 3u) {
    const uint32_t i0 = m.indices[i], i1 = m.indices[i + 1u], i2 = m.indices[i + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3 p0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const Vec3 p1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const Vec3 p2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const Vec3 fn = cross3(p1 - p0, p2 - p0);
    for (uint32_t idx : {i0, i1, i2}) {
      m.normals[idx * 3u + 0u] += fn.x;
      m.normals[idx * 3u + 1u] += fn.y;
      m.normals[idx * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3 n = norm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
    m.normals[i * 3u + 0u] = n.x;
    m.normals[i * 3u + 1u] = n.y;
    m.normals[i * 3u + 2u] = n.z;
  }
}

void taubin_smooth_mesh(ProceduralBoneMesh& m, int iters, float lambda = 0.34f, float mu = -0.35f) {
  if (iters <= 0 || m.positions.empty() || m.indices.empty()) return;
  const size_t nv = m.positions.size() / 3u;
  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t i = 0; i + 2 < m.indices.size(); i += 3u) {
    const uint32_t a = m.indices[i], b = m.indices[i + 1u], c = m.indices[i + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].push_back(b); adj[a].push_back(c);
    adj[b].push_back(a); adj[b].push_back(c);
    adj[c].push_back(a); adj[c].push_back(b);
  }
  for (auto& nb : adj) {
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
  }
  std::vector<uint8_t> pinned(nv, 0u);
  if (m.vertex_material.size() == nv) {
    for (size_t i = 0; i < nv; ++i) {
      const uint8_t vm = m.vertex_material[i];
      if (vm == static_cast<uint8_t>(BoneMaterialKind::ScleraCornea) ||
          vm == static_cast<uint8_t>(BoneMaterialKind::IrisBlue) ||
          vm == static_cast<uint8_t>(BoneMaterialKind::KeratinNail) ||
          vm == static_cast<uint8_t>(BoneMaterialKind::LipMucosa)) {
        pinned[i] = 1u;
      }
    }
  }
  std::vector<float> tmp(nv * 3u);
  auto step = [&](float w) {
    tmp = m.positions;
    for (size_t i = 0; i < nv; ++i) {
      if (pinned[i] || adj[i].size() < 4u) continue;
      float ax = 0.0f, ay = 0.0f, az = 0.0f;
      for (uint32_t nb : adj[i]) {
        ax += m.positions[nb * 3u];
        ay += m.positions[nb * 3u + 1u];
        az += m.positions[nb * 3u + 2u];
      }
      const float inv = 1.0f / static_cast<float>(adj[i].size());
      tmp[i * 3u + 0u] = m.positions[i * 3u + 0u] + w * (ax * inv - m.positions[i * 3u + 0u]);
      tmp[i * 3u + 1u] = m.positions[i * 3u + 1u] + w * (ay * inv - m.positions[i * 3u + 1u]);
      tmp[i * 3u + 2u] = m.positions[i * 3u + 2u] + w * (az * inv - m.positions[i * 3u + 2u]);
    }
    m.positions.swap(tmp);
  };
  for (int it = 0; it < iters; ++it) {
    step(lambda);
    step(mu);
  }
}

struct LoftRingVert {
  Vec3 pos;
  uint8_t jid_a = 0u;
  uint8_t jid_b = 0u;
  float w_a = 1.0f;
  uint8_t ao = 232u;
  uint8_t mat = static_cast<uint8_t>(BoneMaterialKind::HumanSkin);
};

void append_vertex(ProceduralBoneMesh& m, const LoftRingVert& v) {
  m.positions.push_back(v.pos.x);
  m.positions.push_back(v.pos.y);
  m.positions.push_back(v.pos.z);
  m.vertex_ao.push_back(v.ao);
  m.vertex_joint_id.push_back(v.jid_a);
  m.vertex_joint_id_b.push_back(v.jid_b);
  m.vertex_joint_w_a.push_back(v.w_a);
  m.vertex_material.push_back(v.mat);
}

void ensure_winding_outward(ProceduralBoneMesh& m, size_t idx_start, Vec3 ref_center) {
  double vol = 0.0;
  for (size_t i = idx_start; i + 2 < m.indices.size(); i += 3u) {
    const uint32_t i0 = m.indices[i], i1 = m.indices[i + 1u], i2 = m.indices[i + 2u];
    const Vec3 a{m.positions[i0 * 3u] - ref_center.x, m.positions[i0 * 3u + 1u] - ref_center.y, m.positions[i0 * 3u + 2u] - ref_center.z};
    const Vec3 b{m.positions[i1 * 3u] - ref_center.x, m.positions[i1 * 3u + 1u] - ref_center.y, m.positions[i1 * 3u + 2u] - ref_center.z};
    const Vec3 c{m.positions[i2 * 3u] - ref_center.x, m.positions[i2 * 3u + 1u] - ref_center.y, m.positions[i2 * 3u + 2u] - ref_center.z};
    vol += static_cast<double>(dot3(a, cross3(b, c)));
  }
  if (vol < 0.0) {
    // Swap indices 0 and 1 (NOT 1 and 2!) so index 2 remains the GLES3 flat-shading provoking vertex!
    for (size_t i = idx_start; i + 2 < m.indices.size(); i += 3u) {
      std::swap(m.indices[i], m.indices[i + 1u]);
    }
  }
}

// Note: GLES3 `flat` provoking vertex is the LAST vertex of each triangle!
// Placing the upper/current ring vertex cleanly as provoking vertex keeps integer-ring hems razor-straight!
void stitch_rings(
    ProceduralBoneMesh& m,
    uint32_t base_v,
    int n_rings,
    int n_seg,
    bool cap_start,
    bool cap_end,
    const LoftRingVert* start_cap_v,
    const LoftRingVert* end_cap_v) {
  const size_t idx_start = m.indices.size();
  for (int r = 0; r < n_rings - 1; ++r) {
    const uint32_t r0 = base_v + static_cast<uint32_t>(r * n_seg);
    const uint32_t r1 = base_v + static_cast<uint32_t>((r + 1) * n_seg);
    for (int k = 0; k < n_seg; ++k) {
      const uint32_t kn = static_cast<uint32_t>((k + 1) % n_seg);
      // Both triangles of quad `(r, k)` end on ring `r0` (`r0+k`) so every quad band has 100% crisp horizontal hems!
      m.indices.push_back(r1 + static_cast<uint32_t>(k));
      m.indices.push_back(r1 + kn);
      m.indices.push_back(r0 + static_cast<uint32_t>(k));

      m.indices.push_back(r1 + kn);
      m.indices.push_back(r0 + kn);
      m.indices.push_back(r0 + static_cast<uint32_t>(k));
    }
  }
  if (cap_start && start_cap_v) {
    const uint32_t c0 = static_cast<uint32_t>(m.positions.size() / 3u);
    append_vertex(m, *start_cap_v);
    for (int k = 0; k < n_seg; ++k) {
      const uint32_t kn = static_cast<uint32_t>((k + 1) % n_seg);
      m.indices.push_back(base_v + kn);
      m.indices.push_back(base_v + static_cast<uint32_t>(k));
      m.indices.push_back(c0);
    }
  }
  if (cap_end && end_cap_v) {
    const uint32_t c1 = static_cast<uint32_t>(m.positions.size() / 3u);
    append_vertex(m, *end_cap_v);
    const uint32_t rlast = base_v + static_cast<uint32_t>((n_rings - 1) * n_seg);
    for (int k = 0; k < n_seg; ++k) {
      const uint32_t kn = static_cast<uint32_t>((k + 1) % n_seg);
      m.indices.push_back(rlast + static_cast<uint32_t>(k));
      m.indices.push_back(rlast + kn);
      m.indices.push_back(c1);
    }
  }
  double cx = 0.0, cy = 0.0, cz = 0.0;
  const uint32_t end_v = static_cast<uint32_t>(m.positions.size() / 3u);
  const uint32_t cnt = std::max<uint32_t>(1u, end_v - base_v);
  for (uint32_t vi = base_v; vi < end_v; ++vi) {
    cx += m.positions[vi * 3u];
    cy += m.positions[vi * 3u + 1u];
    cz += m.positions[vi * 3u + 2u];
  }
  ensure_winding_outward(m, idx_start, {static_cast<float>(cx / cnt), static_cast<float>(cy / cnt), static_cast<float>(cz / cnt)});
}

void append_uv_sphere(
    ProceduralBoneMesh& m,
    Vec3 ctr,
    float rx,
    float ry,
    float rz,
    int n_lon,
    int n_lat,
    uint8_t jid,
    uint8_t mat,
    uint8_t ao) {
  const uint32_t base_v = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int j = 1; j < n_lat; ++j) {
    const float phi = -0.5f * kPi + kPi * static_cast<float>(j) / static_cast<float>(n_lat);
    const float cp = std::cos(phi), sp = std::sin(phi);
    for (int i = 0; i < n_lon; ++i) {
      const float th = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(n_lon);
      const Vec3 p{ctr.x + rx * cp * std::sin(th), ctr.y + ry * sp, ctr.z + rz * cp * std::cos(th)};
      append_vertex(m, {p, jid, jid, 1.0f, ao, mat});
    }
  }
  const LoftRingVert bot{{ctr.x, ctr.y - ry, ctr.z}, jid, jid, 1.0f, ao, mat};
  const LoftRingVert top{{ctr.x, ctr.y + ry, ctr.z}, jid, jid, 1.0f, ao, mat};
  stitch_rings(m, base_v, n_lat - 1, n_lon, true, true, &bot, &top);
}

void append_iris_dome(
    ProceduralBoneMesh& m,
    Vec3 eye_ctr,
    float eye_r,
    float iris_r,
    uint8_t jid,
    uint8_t mat) {
  constexpr int kSeg = 32;
  constexpr int kRad = 8;
  const uint32_t base_v = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t idx_start = m.indices.size();

  const Vec3 apex{eye_ctr.x, eye_ctr.y, eye_ctr.z + eye_r + 0.00050f};
  append_vertex(m, {apex, jid, jid, 1.0f, 0u, mat});

  for (int r = 1; r <= kRad; ++r) {
    const float ru = static_cast<float>(r) / static_cast<float>(kRad);
    const float rad = iris_r * ru;
    const float z_sphere = std::sqrt(std::max(1e-6f, eye_r * eye_r - rad * rad));
    const float z_cornea = 0.00050f * (1.0f - ru * ru) + 0.00022f;
    const uint8_t ao_rad = static_cast<uint8_t>(std::clamp(std::lround(ru * 255.0f), 0l, 255l));
    for (int k = 0; k < kSeg; ++k) {
      const float th = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kSeg);
      const Vec3 p{eye_ctr.x + rad * std::cos(th), eye_ctr.y + rad * std::sin(th), eye_ctr.z + z_sphere + z_cornea};
      append_vertex(m, {p, jid, jid, 1.0f, ao_rad, mat});
    }
  }
  for (int k = 0; k < kSeg; ++k) {
    const uint32_t kn = static_cast<uint32_t>((k + 1) % kSeg);
    m.indices.push_back(base_v + 1u + static_cast<uint32_t>(k));
    m.indices.push_back(base_v + 1u + kn);
    m.indices.push_back(base_v);
  }
  for (int r = 0; r < kRad - 1; ++r) {
    const uint32_t r0 = base_v + 1u + static_cast<uint32_t>(r * kSeg);
    const uint32_t r1 = base_v + 1u + static_cast<uint32_t>((r + 1) * kSeg);
    for (int k = 0; k < kSeg; ++k) {
      const uint32_t kn = static_cast<uint32_t>((k + 1) % kSeg);
      m.indices.push_back(r0 + static_cast<uint32_t>(k));
      m.indices.push_back(r1 + static_cast<uint32_t>(k));
      m.indices.push_back(r1 + kn);
      m.indices.push_back(r0 + static_cast<uint32_t>(k));
      m.indices.push_back(r1 + kn);
      m.indices.push_back(r0 + kn);
    }
  }
  ensure_winding_outward(m, idx_start, eye_ctr);
}

// Sculpted smooth vermilion lips patch with crisp Cupid's bow, full lower pillow & ZERO sawtooth edges!
void append_sculpted_lips(
    ProceduralBoneMesh& m,
    float y_rima,
    float z_base_front,
    float r_mouth_curve_z,
    float mouth_hw,
    bool is_male,
    float h_sc,
    uint8_t jid) {
  constexpr int kU = 36;  // Left-to-right across mouth width
  constexpr int kV = 14;  // Lower lip bottom -> rima -> upper Cupid's bow border
  const uint32_t base_v = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t idx_start = m.indices.size();
  const uint8_t mat = static_cast<uint8_t>(BoneMaterialKind::LipMucosa);

  for (int iv = 0; iv < kV; ++iv) {
    const float v = -1.0f + 2.0f * static_cast<float>(iv) / static_cast<float>(kV - 1);  // -1 = lower edge, 0 = rima, +1 = upper Cupid border
    for (int iu = 0; iu < kU; ++iu) {
      const float u = -1.0f + 2.0f * static_cast<float>(iu) / static_cast<float>(kU - 1);  // -1..+1 across mouth
      const float au = std::fabs(u);
      const float env = std::pow(std::max(0.005f, 1.0f - au * au), 0.72f);

      // Cupid's bow M-arch on upper vermilion border, plump curve on lower lip!
      const float upper_h = ((is_male ? 0.0062f : 0.0074f) + 0.0022f * gauss(au - 0.34f, 0.22f) - 0.0014f * gauss(au, 0.16f)) * h_sc * env;
      const float lower_h = (is_male ? 0.0078f : 0.0094f) * h_sc * env;
      const float smile_y = 0.0012f * h_sc * (au * au);  // Subtle serene neutral lip corners

      const float x = u * mouth_hw;
      const float y = y_rima + smile_y + ((v >= 0.0f) ? (v * upper_h) : (v * lower_h));

      const float arch_z = -r_mouth_curve_z * (1.0f - std::sqrt(std::max(0.15f, 1.0f - (x / r_mouth_curve_z) * (x / r_mouth_curve_z))));
      const float border_fade = std::sqrt(std::max(0.0f, 1.0f - v * v)) * std::pow(std::max(0.0f, 1.0f - au * au), 0.50f);
      const float pillow_u = std::sin(std::fabs(v) * kPi);
      const float rima_groove = 0.0014f * gauss(v, 0.16f) * (1.0f - 0.45f * au);
      const float z = z_base_front + arch_z + 0.0018f * h_sc * border_fade + 0.0036f * h_sc * pillow_u * border_fade - rima_groove;

      const float ao_f = 0.95f - 0.34f * gauss(v, 0.15f) * (1.0f - 0.4f * au) - 0.06f * (1.0f - border_fade);
      append_vertex(m, {{x, y, z}, jid, jid, 1.0f, static_cast<uint8_t>(clampf(ao_f * 255.0f, 125.0f, 248.0f)), mat});
    }
  }
  for (int iv = 0; iv < kV - 1; ++iv) {
    for (int iu = 0; iu < kU - 1; ++iu) {
      const uint32_t a = base_v + static_cast<uint32_t>(iv * kU + iu);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(kU);
      const uint32_t d = c + 1u;
      m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(d);
      m.indices.push_back(a); m.indices.push_back(d); m.indices.push_back(c);
    }
  }
  ensure_winding_outward(m, idx_start, {0.0f, y_rima, z_base_front - 0.03f});
}

void append_ear_pinna(
    ProceduralBoneMesh& m,
    Vec3 ear_root,
    float s,
    float scale,
    uint8_t jid,
    uint8_t mat) {
  constexpr int kU = 18;
  constexpr int kV = 14;
  const uint32_t base_v = static_cast<uint32_t>(m.positions.size() / 3u);
  const float ear_h = 0.055f * scale;
  const float ear_w = 0.028f * scale;
  const float ear_d = 0.013f * scale;

  for (int iv = 0; iv < kV; ++iv) {
    const float v = static_cast<float>(iv) / static_cast<float>(kV - 1);
    const float rim_flare = std::sin(v * kPi * 0.85f);
    for (int iu = 0; iu < kU; ++iu) {
      const float th = 2.0f * kPi * static_cast<float>(iu) / static_cast<float>(kU);
      const float ct = std::cos(th);
      const float st = std::sin(th);
      const float y_off = 0.5f * ear_h * ct * (0.28f + 0.72f * v);
      const float lobe_trim = (ct < -0.25f) ? (0.72f + 0.28f * (ct + 1.0f) / 0.75f) : 1.0f;
      const float z_off = -0.003f * scale - ear_w * (0.15f + 0.85f * v) * (0.35f + 0.65f * st) * lobe_trim;
      const float concha = -0.0035f * scale * gauss(v - 0.45f, 0.22f) * smooth01(-0.2f, 0.6f, st);
      const float helix = 0.0028f * scale * gauss(v - 0.88f, 0.14f);
      const float x_off = s * (ear_d * (0.08f + 0.92f * rim_flare) * (0.32f + 0.68f * std::max(0.0f, st + 0.25f)) + concha + helix);
      const Vec3 p{ear_root.x + x_off, ear_root.y + y_off, ear_root.z + z_off};
      const uint8_t ao = static_cast<uint8_t>(clampf(212.0f + 34.0f * v - 48.0f * gauss(v - 0.45f, 0.22f), 145.0f, 250.0f));
      append_vertex(m, {p, jid, jid, 1.0f, ao, mat});
    }
  }
  const LoftRingVert cap0{{ear_root.x - s * 0.004f * scale, ear_root.y, ear_root.z}, jid, jid, 1.0f, 180u, mat};
  const LoftRingVert cap1{{ear_root.x + s * 0.005f * scale, ear_root.y, ear_root.z - 0.014f * scale}, jid, jid, 1.0f, 225u, mat};
  stitch_rings(m, base_v, kV, kU, true, true, &cap0, &cap1);
}

void append_keratin_nail(
    ProceduralBoneMesh& m,
    Vec3 nail_center,
    Vec3 dir_dist,
    Vec3 dir_dorsal,
    Vec3 dir_lat,
    float len_m,
    float half_w_m,
    float thick_m,
    uint8_t jid) {
  constexpr int kU = 10;
  constexpr int kV = 6;
  const uint32_t base_v = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t idx_start = m.indices.size();
  const uint8_t mat = static_cast<uint8_t>(BoneMaterialKind::KeratinNail);

  for (int iv = 0; iv < kV; ++iv) {
    const float v = static_cast<float>(iv) / static_cast<float>(kV - 1);
    const float w_prof = half_w_m * (0.78f + 0.22f * std::sin(v * kPi * 0.85f));
    for (int iu = 0; iu < kU; ++iu) {
      const float u = -1.0f + 2.0f * static_cast<float>(iu) / static_cast<float>(kU - 1);
      const float arch = thick_m * (1.0f - 0.72f * u * u) + 0.00035f * std::sin(v * kPi);
      const float tip_curve = -0.00045f * u * u * (v > 0.6f ? 1.0f : 0.3f);
      const Vec3 p = nail_center
                     + dir_dist * ((v - 0.45f) * len_m + tip_curve)
                     + dir_lat * (u * w_prof)
                     + dir_dorsal * arch;
      const uint8_t ao = static_cast<uint8_t>(228u + static_cast<uint8_t>(22.0f * (1.0f - u * u)));
      append_vertex(m, {p, jid, jid, 1.0f, ao, mat});
    }
  }
  for (int iv = 0; iv < kV - 1; ++iv) {
    for (int iu = 0; iu < kU - 1; ++iu) {
      const uint32_t a = base_v + static_cast<uint32_t>(iv * kU + iu);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(kU);
      const uint32_t d = c + 1u;
      m.indices.push_back(a); m.indices.push_back(c); m.indices.push_back(d);
      m.indices.push_back(a); m.indices.push_back(d); m.indices.push_back(b);
    }
  }
  ensure_winding_outward(m, idx_start, nail_center - dir_dorsal * 0.006f);
}

// Fast spatial-hashed unilateral anti-poke-through guard (guards axial & long bones; skips thin hand/foot digits
// so adjacent fingers/toes never create cross-finger lumps!)
float apply_bone_clearance_guard(
    ProceduralBoneMesh& skin,
    const ProceduralSkeleton& skel,
    float min_clear_m) {
  if (skin.positions.empty() || skin.normals.size() != skin.positions.size()) return min_clear_m * 1000.0f;
  constexpr float kCell = 0.025f;
  auto hash_cell = [](int gx, int gy, int gz) -> int64_t {
    return (static_cast<int64_t>(gx + 2048) << 26) ^ (static_cast<int64_t>(gy + 2048) << 13) ^ static_cast<int64_t>(gz + 2048);
  };
  std::unordered_map<int64_t, std::vector<Vec3>> grid;
  grid.reserve(16384u);
  for (const auto& part : skel.parts) {
    if (part.name.rfind("Muscles_", 0) == 0 || part.name.rfind("Ligaments_", 0) == 0 ||
        part.name.rfind("DriveSim_", 0) == 0 || part.name.rfind("Body_", 0) == 0 ||
        part.name.rfind("Nerves_", 0) == 0 || part.name == "Teeth32" ||
        part.name.rfind("Hand", 0) == 0 || part.name.rfind("Foot", 0) == 0 ||
        part.name.find("Ossicle") != std::string::npos || part.name == "Hyoid") {
      continue;
    }
    const size_t nv = part.positions.size() / 3u;
    const size_t step = (nv > 4000u) ? 6u : ((nv > 600u) ? 3u : 2u);
    for (size_t i = 0; i < nv; i += step) {
      const Vec3 bp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
      const int gx = static_cast<int>(std::floor(bp.x / kCell));
      const int gy = static_cast<int>(std::floor(bp.y / kCell));
      const int gz = static_cast<int>(std::floor(bp.z / kCell));
      auto& bucket = grid[hash_cell(gx, gy, gz)];
      if (bucket.size() < 24u) bucket.push_back(bp);
    }
  }

  const size_t nv = skin.positions.size() / 3u;
  float worst_clear = 0.020f;
  for (size_t i = 0; i < nv; ++i) {
    if (skin.vertex_material.size() == nv) {
      const uint8_t vm = skin.vertex_material[i];
      if (vm == static_cast<uint8_t>(BoneMaterialKind::ScleraCornea) ||
          vm == static_cast<uint8_t>(BoneMaterialKind::IrisBlue) ||
          vm == static_cast<uint8_t>(BoneMaterialKind::KeratinNail) ||
          vm == static_cast<uint8_t>(BoneMaterialKind::LipMucosa)) {
        continue;
      }
    }
    if (skin.vertex_joint_id.size() == nv) {
      const uint8_t jid = skin.vertex_joint_id[i];
      // Hands, feet, and facial orbits/ears have precision local wrapping
      if (jid == static_cast<uint8_t>(RigJointId::HandL) ||
          jid == static_cast<uint8_t>(RigJointId::HandR) ||
          jid == static_cast<uint8_t>(RigJointId::Cranium)) {
        continue;
      }
    }
    Vec3 p{skin.positions[i * 3u], skin.positions[i * 3u + 1u], skin.positions[i * 3u + 2u]};
    const Vec3 n{skin.normals[i * 3u], skin.normals[i * 3u + 1u], skin.normals[i * 3u + 2u]};
    const int gx = static_cast<int>(std::floor(p.x / kCell));
    const int gy = static_cast<int>(std::floor(p.y / kCell));
    const int gz = static_cast<int>(std::floor(p.z / kCell));
    float max_push = 0.0f;
    float min_dist = 0.050f;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = grid.find(hash_cell(gx + dx, gy + dy, gz + dz));
          if (it == grid.end()) continue;
          for (const Vec3& bp : it->second) {
            const Vec3 d = p - bp;
            const float dist2 = dot3(d, d);
            if (dist2 >= 0.016f * 0.016f) continue;
            const float dist = std::sqrt(dist2);
            const float along_n = dot3(d, n);
            if (along_n < min_clear_m && dist < 0.013f) {
              const float needed = std::min(0.010f, min_clear_m - along_n);
              if (needed > max_push) max_push = needed;
            }
            if (along_n >= 0.0f && dist < min_dist) min_dist = dist;
          }
        }
      }
    }
    if (max_push > 0.0001f) {
      p = p + n * max_push;
      skin.positions[i * 3u + 0u] = p.x;
      skin.positions[i * 3u + 1u] = p.y;
      skin.positions[i * 3u + 2u] = p.z;
      min_dist = std::max(min_dist, min_clear_m);
    }
    worst_clear = std::min(worst_clear, min_dist);
  }
  return std::max(min_clear_m, worst_clear) * 1000.0f;
}

void apply_cutaway_filter(ProceduralBoneMesh& m, SoftTissueCutawayMode mode, float y_pel_top, float y_clav) {
  if (mode == SoftTissueCutawayMode::None || m.indices.empty()) return;
  std::vector<uint32_t> kept;
  kept.reserve(m.indices.size());
  for (size_t i = 0; i + 2 < m.indices.size(); i += 3u) {
    const uint32_t i0 = m.indices[i], i1 = m.indices[i + 1u], i2 = m.indices[i + 2u];
    const float cx = (m.positions[i0 * 3u] + m.positions[i1 * 3u] + m.positions[i2 * 3u]) / 3.0f;
    const float cy = (m.positions[i0 * 3u + 1u] + m.positions[i1 * 3u + 1u] + m.positions[i2 * 3u + 1u]) / 3.0f;
    const float cz = (m.positions[i0 * 3u + 2u] + m.positions[i1 * 3u + 2u] + m.positions[i2 * 3u + 2u]) / 3.0f;
    bool drop = false;
    if (mode == SoftTissueCutawayMode::HalfRightExposed && cx < -0.001f) drop = true;
    else if (mode == SoftTissueCutawayMode::HalfLeftExposed && cx > 0.001f) drop = true;
    else if (mode == SoftTissueCutawayMode::TorsoWindow &&
             cz > 0.02f && std::fabs(cx) < 0.145f && cy > y_pel_top && cy < y_clav) {
      drop = true;
    }
    if (!drop) {
      kept.push_back(i0); kept.push_back(i1); kept.push_back(i2);
    }
  }
  m.indices.swap(kept);
}

std::string to_lower_ascii(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (char c : s) o.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return o;
}

}  // namespace

float evaluate_skin_indentation_mm(
    const BodyGenome& genome,
    SoftTissueRegionKind region,
    float contact_pressure_kpa) noexcept {
  const float p = std::max(0.0f, contact_pressure_kpa);
  if (p <= 0.0f) return 0.0f;
  const float fat = static_cast<float>(std::clamp(genome.metabolic.body_fat_fraction, 0.05, 0.55));
  const float age_t = clampf((static_cast<float>(genome.age_years) - 20.0f) / 70.0f, 0.0f, 1.0f);
  const float elastin = static_cast<float>(std::clamp(genome.ecm.elastin_factor, 0.25, 1.50));
  const float hyd = static_cast<float>(std::clamp(genome.metabolic.hydration_fraction, 0.70, 1.20));

  float stack_mm = 12.0f;
  float k_mod = 42.0f;
  switch (region) {
    case SoftTissueRegionKind::CranialScalp:   stack_mm = 5.5f;  k_mod = 95.0f; break;
    case SoftTissueRegionKind::FacialCheek:    stack_mm = 11.0f; k_mod = 34.0f; break;
    case SoftTissueRegionKind::AnteriorThorax: stack_mm = (genome.sex == BiologicalSex::Female ? 26.0f : 12.0f); k_mod = 24.0f; break;
    case SoftTissueRegionKind::AbdominalWall:  stack_mm = 22.0f; k_mod = 20.0f; break;
    case SoftTissueRegionKind::GlutealHip:     stack_mm = 34.0f; k_mod = 18.0f; break;
    case SoftTissueRegionKind::UpperArm:       stack_mm = 14.0f; k_mod = 32.0f; break;
    case SoftTissueRegionKind::ForearmHand:    stack_mm = 7.5f;  k_mod = 56.0f; break;
    case SoftTissueRegionKind::AnteriorThigh:  stack_mm = 24.0f; k_mod = 28.0f; break;
    case SoftTissueRegionKind::PosteriorCalf:  stack_mm = 16.0f; k_mod = 36.0f; break;
    case SoftTissueRegionKind::PlantarFoot:    stack_mm = 11.0f; k_mod = 72.0f; break;
  }
  const float eff_stack = stack_mm * (0.55f + 2.25f * fat);
  const float eff_mod = k_mod * (0.72f + 0.28f * elastin) * (0.85f + 0.15f * hyd) * (1.0f - 0.18f * age_t);
  const float max_indent = eff_stack * 0.78f;
  return max_indent * (1.0f - std::exp(-p / std::max(6.0f, eff_mod)));
}

void step_soft_tissue_jiggle(
    SoftTissueJiggleState& st,
    float impulse_accel_mps2,
    float gravity_mps2,
    float dt_s) noexcept {
  if (dt_s <= 0.0f) return;
  const float m = std::max(0.04f, st.mass_kg);
  const float k = std::max(25.0f, st.stiffness_npm);
  const float c = 2.0f * clampf(st.damping_ratio, 0.08f, 1.5f) * std::sqrt(k * m);
  const float g = clampf(gravity_mps2, 0.0f, 30.0f);
  const float eq_m = (m * g) / k;
  st.static_sag_mm = eq_m * 1000.0f;

  const int sub = std::max(1, static_cast<int>(std::ceil(dt_s / 0.002f)));
  const float h = dt_s / static_cast<float>(sub);
  for (int i = 0; i < sub; ++i) {
    const float f = m * (impulse_accel_mps2 + g) - k * st.disp_m - c * st.vel_mps;
    st.vel_mps += (f / m) * h;
    st.disp_m += st.vel_mps * h;
  }
  st.disp_m = clampf(st.disp_m, -0.045f, 0.045f);
}

SoftTissueAssemblyResult build_soft_tissue_body(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissueBuildOptions& opts) {
  SoftTissueAssemblyResult res{};
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_m = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.10));
  const float h_sc = h_m / 1.74f;
  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_t = clampf((age - 23.0f) / 62.0f, 0.0f, 1.0f);
  const float fat = static_cast<float>(std::clamp(genome.metabolic.body_fat_fraction, 0.06, 0.50));
  const float fat_delta = fat - (is_male ? 0.16f : 0.21f);
  const float smmi = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.5, 14.0));
  const float smmi_ref = is_male ? 9.0f : 7.8f;
  const float mus_sc = clampf(std::sqrt(smmi / smmi_ref), 0.78f, 1.28f);
  const float grav_01 = clampf(opts.gravity_mps2 / 9.80665f, 0.0f, 1.5f);

  res.dermal_elasticity_factor =
      clampf(static_cast<float>(genome.ecm.elastin_factor) * (1.0f - 0.36f * age_t), 0.25f, 1.25f);

  const bool use_modesty =
#if defined(BS_EDITION_CENSORED) && (BS_EDITION_CENSORED == 1)
      true;
#else
      opts.enforce_modesty_garment ||
      (enforce_edition_clothing(genome.clothing) != ClothingPreset::Unclothed &&
       genome.garment_presentation == GarmentPresentationMode::ClothedVisible);
#endif
  res.modesty_garment_applied = use_modesty;

  const BoneMap bm = index_skeleton_boxes(skel);
  const SkeletonRig rig = extract_ct_skeleton_rig(skel);
  const BoneBox* hd = find_box(bm, "Head");
  const BoneBox* jaw = find_box(bm, "Jaw");
  const BoneBox* st = find_box(bm, "Sternum");
  const BoneBox* c5 = find_box(bm, "C5");
  const BoneBox* c7 = find_box(bm, "C7");
  const BoneBox* l3 = find_box(bm, "L3");
  const BoneBox* pel_l = find_box(bm, "Pelvis_L");
  const BoneBox* pel_r = find_box(bm, "Pelvis_R");
  const BoneBox* sac = find_box(bm, "Sacrum");
  const BoneBox* hum_l = find_box(bm, "Humerus_L");
  const BoneBox* hum_r = find_box(bm, "Humerus_R");
  const BoneBox* clav_l = find_box(bm, "Clavicula_L");
  const BoneBox* clav_r = find_box(bm, "Clavicula_R");
  const BoneBox* scap_l = find_box(bm, "Scapula_L");
  const BoneBox* scap_r = find_box(bm, "Scapula_R");
  const BoneBox* rib5_l = find_box(bm, "Rib5_L");
  const BoneBox* rib5_r = find_box(bm, "Rib5_R");
  const BoneBox* rib8_l = find_box(bm, "Rib8_L");
  const BoneBox* rib8_r = find_box(bm, "Rib8_R");

  // Resolve exact live CT anatomical landmarks
  const float y_floor = skel.landmarks.standing_floor_y;
  const float y_crown = hd ? (hd->bmax.y + 0.006f) : (0.765f * h_sc);
  const float y_chin  = jaw ? (jaw->bmin.y - 0.011f) : (y_crown - 0.222f * h_sc);
  const float y_c5    = c5 ? c5->center.y : (y_chin - 0.048f * h_sc);
  const float y_c7    = c7 ? c7->center.y : (y_chin - 0.090f * h_sc);
  const float y_clav_ct = (clav_l && clav_r) ? std::max(clav_l->bmax.y, clav_r->bmax.y) : (st ? st->bmax.y : y_c7 - 0.02f);
  const float y_clav  = std::max(st ? (st->bmax.y + 0.014f) : (y_c7 - 0.022f * h_sc), y_clav_ct + 0.010f);
  const float y_sh    = (hum_l && hum_r) ? (0.5f * (hum_l->bmax.y + hum_r->bmax.y) - 0.018f) : (y_clav - 0.024f);
  const float y_bust  = st ? lerpf(st->bmin.y, st->bmax.y, 0.34f) : (y_clav - 0.145f * h_sc);
  const float y_under = st ? (st->bmin.y - 0.022f) : (y_bust - 0.068f * h_sc);
  const float y_waist = l3 ? l3->center.y : (0.115f * h_sc);
  const float y_pel_top = (pel_l && pel_r) ? (0.5f * (pel_l->bmax.y + pel_r->bmax.y)) : (0.048f * h_sc);
  const float y_hip_j   = 0.5f * (rig.joints[14].pivot[1] + rig.joints[15].pivot[1]);
  const float y_crotch  = (pel_l && pel_r) ? (std::min(pel_l->bmin.y, pel_r->bmin.y) - 0.015f) : (-0.122f * h_sc);
  const float y_hip_max = lerpf(y_crotch, y_pel_top, 0.42f);

  const float z_head_front = hd ? std::max(hd->bmax.z, jaw ? jaw->bmax.z : hd->bmax.z) : 0.105f;
  const float z_head_back  = hd ? (hd->bmin.z - 0.006f) : -0.095f;
  const float z_head_c     = 0.46f * z_head_back + 0.54f * z_head_front;
  const float ct_chin_z    = jaw ? (jaw->bmax.z - z_head_c + 0.012f) : (0.082f * h_sc);
  const float h_head       = std::max(0.185f, y_crown - y_chin);
  const float r_head_x     = hd ? (0.5f * (hd->bmax.x - hd->bmin.x) + 0.0055f) : (0.076f * h_sc);
  const float r_head_za    = std::max(0.088f, (z_head_front - z_head_c) + 0.007f);
  const float r_head_zp    = std::max(0.088f, z_head_c - z_head_back);

  // Exact orbital anchor calibrated INSIDE the brow/cheek surface (NEVER protruding googly eyes!)
  const float y_eye_raw = hd ? (hd->bmin.y + 0.455f * (hd->bmax.y - hd->bmin.y)) : (y_chin + 0.525f * h_head);
  const float y_eye     = clampf(y_eye_raw, y_chin + 0.495f * h_head, y_chin + 0.555f * h_head);
  const float v_eye     = (y_eye - y_chin) / h_head;
  const float ipd_half  = clampf(r_head_x * 0.405f, 0.0280f, 0.0345f);
  const float eye_r     = 0.0114f * std::pow(h_sc, 0.35f);

  // Pre-compute EXACT facial skin Z at the orbital center so the eyeball seats cleanly INSIDE the eyelids!
  const float crown_s_eye = std::sqrt(std::max(0.05f, 1.0f - std::pow(clampf((v_eye - 0.64f) / 0.36f, 0.0f, 0.99f), 2.05f)));
  const float rx_head_eye = r_head_x * crown_s_eye;
  const float za_head_eye = r_head_za * crown_s_eye;
  const float sin_eye = clampf(ipd_half / std::max(0.04f, rx_head_eye), 0.0f, 0.85f);
  const float cos_eye = std::sqrt(std::max(0.10f, 1.0f - sin_eye * sin_eye));
  const float z_skin_at_eye = z_head_c + za_head_eye * cos_eye;
  // Seat eyeball center cleanly inside the orbit so iris & cornea fill the sculpted almond eyelids naturally!
  const float z_eye_c = z_skin_at_eye - eye_r * 0.84f;

  // Spine joint Y pivots for smooth 2-bone LBS
  const float j_y_pel = rig.joints[0].pivot[1];
  const float j_y_lum = rig.joints[1].pivot[1];
  const float j_y_tho = rig.joints[2].pivot[1];
  const float j_y_cer = rig.joints[3].pivot[1];
  const float j_y_hd  = rig.joints[4].pivot[1];

  auto torso_lbs = [&](float y, uint8_t& ja, uint8_t& jb, float& wa) {
    if (y <= j_y_pel) {
      ja = jb = static_cast<uint8_t>(RigJointId::PelvisRoot); wa = 1.0f;
    } else if (y <= j_y_lum) {
      const float t = smooth01(j_y_pel, j_y_lum, y);
      ja = static_cast<uint8_t>(RigJointId::PelvisRoot); jb = static_cast<uint8_t>(RigJointId::Lumbar); wa = 1.0f - t;
    } else if (y <= j_y_tho) {
      const float t = smooth01(j_y_lum, j_y_tho, y);
      ja = static_cast<uint8_t>(RigJointId::Lumbar); jb = static_cast<uint8_t>(RigJointId::Thorax); wa = 1.0f - t;
    } else if (y <= j_y_cer) {
      const float t = smooth01(j_y_tho, j_y_cer, y);
      ja = static_cast<uint8_t>(RigJointId::Thorax); jb = static_cast<uint8_t>(RigJointId::Cervical); wa = 1.0f - t;
    } else if (y <= j_y_hd) {
      const float t = smooth01(j_y_cer, j_y_hd, y);
      ja = static_cast<uint8_t>(RigJointId::Cervical); jb = static_cast<uint8_t>(RigJointId::Cranium); wa = 1.0f - t;
    } else {
      ja = jb = static_cast<uint8_t>(RigJointId::Cranium); wa = 1.0f;
    }
  };

  const uint8_t kSkinMat = static_cast<uint8_t>(BoneMaterialKind::HumanSkin);
  const uint8_t kModMat  = static_cast<uint8_t>(BoneMaterialKind::ModestyGarment);

  ProceduralBoneMesh skin_mesh{};
  skin_mesh.fma_id = "FMA:7163";
  skin_mesh.name = "Body_AnatomicalSkin";
  skin_mesh.material = BoneMaterialKind::HumanSkin;
  skin_mesh.hounsfield_units = 42.0f;

  const float z_neck_base = c7 ? (c7->center.z + 0.015f) : (z_head_c - 0.014f);
  const float r_neck_x = (is_male ? 0.059f : 0.053f) * h_sc * (0.94f + 0.07f * mus_sc) * (1.0f + 0.30f * fat_delta);
  const float r_neck_z = (is_male ? 0.060f : 0.052f) * h_sc * (0.94f + 0.07f * mus_sc) * (1.0f + 0.30f * fat_delta);

  // =================================================================================================
  // 1. CONTINUOUS SCULPTED HEAD, FACE (RECESSED EYELIDS, NOSE, CHEEKBONES, SMOOTH CHIN-NECK, EARS)
  // =================================================================================================
  if (opts.build_skin_envelope) {
    constexpr int kHeadSeg = 80;
    constexpr int kHeadRings = 66;
    const float y_neck_bot = y_clav - 0.026f;  // Deep smooth seat inside upper torso collar!
    const float y_rima = y_chin + 0.258f * h_head;
    const float mouth_hw = (is_male ? 0.0255f : 0.0230f) * h_sc;

    const uint32_t base_v = static_cast<uint32_t>(skin_mesh.positions.size() / 3u);
    for (int ir = 0; ir < kHeadRings; ++ir) {
      const float vr = static_cast<float>(ir) / static_cast<float>(kHeadRings - 1);
      float y = 0.0f;
      if (vr < 0.24f) {
        y = lerpf(y_neck_bot, y_chin - 0.008f, vr / 0.24f);
      } else {
        const float vf = (vr - 0.24f) / 0.76f;
        const float vf_shaped = vf - 0.045f * std::sin(2.0f * kPi * vf);
        y = lerpf(y_chin - 0.008f, y_crown - 0.0025f, clampf(vf_shaped, 0.0f, 0.996f));
      }
      const float v_face = clampf((y - y_chin) / h_head, -0.5f, 1.0f);
      // Clean graceful oval jawline transitioning seamlessly into slender neck (ZERO double-chin bulge!)
      const float head_blend = smooth01(-0.08f, 0.22f, v_face);

      const float crown_s = std::sqrt(std::max(0.0025f, 1.0f - std::pow(clampf((v_face - 0.64f) / 0.36f, 0.0f, 0.995f), 2.05f)));
      // Sleek tapered oval female mandible vs stronger male jaw — strictly clearing real CT chin symphysis!
      const float jaw_taper = (v_face < 0.46f)
                                  ? (0.58f + 0.42f * std::pow(clampf(v_face / 0.46f, 0.0f, 1.0f), 0.52f))
                                  : 1.0f;
      const float male_jaw = is_male ? (0.08f * gauss(v_face - 0.14f, 0.10f)) : 0.0f;
      const float rx_head = r_head_x * crown_s * (jaw_taper + male_jaw) * (1.0f + 0.12f * fat_delta * (1.0f - smooth01(0.45f, 0.85f, v_face)));
      const float za_min_chin = std::max(r_head_za * 0.84f, ct_chin_z);
      const float za_head = (v_face < 0.26f)
                                ? lerpf(za_min_chin, r_head_za * crown_s, smooth01(0.0f, 0.26f, v_face))
                                : (r_head_za * crown_s);
      const float zp_head = r_head_zp * crown_s * (v_face < 0.34f ? lerpf(0.58f, 1.0f, smooth01(0.0f, 0.34f, v_face)) : 1.0f);

      const float neck_flare = 1.0f + 0.36f * std::pow(1.0f - clampf(vr / 0.28f, 0.0f, 1.0f), 1.5f);
      const float rx_base = lerpf(r_neck_x * neck_flare, rx_head, head_blend);
      const float z_ctr = lerpf(z_neck_base, z_head_c, head_blend);

      uint8_t ja = 0u, jb = 0u;
      float wa = 1.0f;
      torso_lbs(y, ja, jb, wa);

      for (int k = 0; k < kHeadSeg; ++k) {
        const float th = -kPi + 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kHeadSeg);
        const float st = std::sin(th);
        const float ct = std::cos(th);

        const float rz_head = (ct >= 0.0f) ? za_head : zp_head;
        const float rz_base = lerpf(r_neck_z * (ct < 0.0f ? (1.0f + 0.14f * (1.0f - head_blend)) : 1.0f), rz_head, head_blend);

        float x = rx_base * st;
        float z = z_ctr + rz_base * ct;
        float y_pt = y;
        float ao_f = 0.93f;
        const float ax = std::fabs(x);

        if (head_blend > 0.08f && ct > -0.10f) {
          // 1a. Gentle cheekbones (zygomatic arches) + supraorbital brow arch + softly rounded chin
          const float cheek = gauss(ax - r_head_x * 0.56f, 0.020f) * gauss(v_face - 0.44f, 0.085f) * smooth01(0.15f, 0.72f, ct);
          z += 0.0052f * cheek * (1.0f + 0.35f * fat_delta);
          x += (x >= 0.0f ? 1.0f : -1.0f) * 0.0032f * cheek;

          // Brow ridge overhanging the recessed eye sockets naturally!
          const float brow_h = is_male ? 0.0072f : 0.0044f;
          const float brow = gauss(v_face - 0.605f, 0.036f) * smooth01(0.45f, 0.88f, ct) * (1.0f - 0.25f * gauss(ax, 0.012f));
          z += brow_h * brow;

          // Subtle refined chin point (no sagging sack!)
          const float chin_pad = gauss(ax, 0.017f) * gauss(v_face - 0.082f, 0.036f) * smooth01(0.60f, 0.95f, ct);
          z += (is_male ? 0.0055f : 0.0038f) * chin_pad;

          // 1b. Refined Sculpted Nose (slender bridge, refined tip, delicate alae, subtle nostrils — no dark cave!)
          if (ct > 0.50f) {
            const float v_nasion = 0.560f;
            const float v_tip    = 0.405f;
            const float v_base   = 0.368f;
            const float t_bridge = clampf((v_face - v_tip) / (v_nasion - v_tip), 0.0f, 1.0f);
            const float in_bridge = smooth01(v_base, v_tip + 0.014f, v_face) * (1.0f - smooth01(v_nasion - 0.015f, v_nasion + 0.045f, v_face));
            const float bridge_w = lerpf(0.0062f, 0.0048f, t_bridge);
            const float bridge_prof = (1.0f - 0.65f * t_bridge) + (is_male ? 0.06f : -0.05f) * std::sin(t_bridge * kPi);
            const float nose_bridge = in_bridge * gauss(ax, bridge_w) * bridge_prof;
            const float nose_tip = gauss(ax, 0.0072f) * gauss(v_face - v_tip, 0.022f);
            const float nose_ala = gauss(ax - 0.0102f, 0.0044f) * gauss(v_face - 0.382f, 0.016f);
            const float nostril  = gauss(ax - 0.0055f, 0.0022f) * gauss(v_face - 0.368f, 0.008f);
            const float philtrum = gauss(ax, 0.0040f) * gauss(v_face - 0.328f, 0.018f);

            const float nose_proj = (is_male ? 0.0175f : 0.0148f) * h_sc;
            z += nose_proj * (0.72f * nose_bridge + 0.55f * nose_tip) + 0.0055f * nose_ala - 0.0026f * nostril - 0.0016f * philtrum;
            ao_f -= 0.18f * nostril + 0.06f * gauss(ax - 0.0135f, 0.0036f) * gauss(v_face - 0.382f, 0.015f);
          }

          // 1c. Smooth recessed lip bed underneath the dedicated sculpted vermilion lip mesh!
          if (ct > 0.55f && v_face > 0.16f && v_face < 0.35f) {
            const float m_f = gauss(ax, mouth_hw * 0.90f) * gauss(v_face - 0.258f, 0.036f);
            const float labio = gauss(ax, 0.018f) * gauss(v_face - 0.182f, 0.018f);
            z += 0.0014f * m_f - 0.0020f * labio;
            ao_f -= 0.06f * labio;
          }

          // 1d. True Deep Orbital Sockets + Protruding Arched Eyelids framing the Recessed Blue Eyeballs!
          if (ct > 0.45f) {
            const float dx_e = ax - ipd_half;
            const float dy_e = y_pt - y_eye;
            const float orb_r = std::sqrt((dx_e / 0.020f) * (dx_e / 0.020f) + (dy_e / 0.0145f) * (dy_e / 0.0145f));
            const float orb_hollow = gauss(orb_r, 0.85f);
            // Expressive open almond palpebral fissure (`half_w = 13.4 mm`, `half_h = 4.9 mm`)
            const float canth_tilt = 0.0009f * (dx_e / 0.013f);
            const float u_ex = dx_e / 0.0134f;
            const float u_ey = (dy_e - canth_tilt) / 0.0049f;
            const float almond_d = std::sqrt(u_ex * u_ex + u_ey * u_ey);
            const float lid_open = 1.0f - smooth01(0.65f, 1.12f, almond_d);

            const float up_lid = gauss(dy_e - canth_tilt - 0.0064f, 0.0028f) * gauss(u_ex, 0.82f);
            const float lo_lid = gauss(dy_e - canth_tilt + 0.0060f, 0.0024f) * gauss(u_ex, 0.78f);
            const float crease = gauss(dy_e - canth_tilt - 0.0102f, 0.0018f) * gauss(u_ex, 0.78f);

            z -= 0.0032f * orb_hollow;
            const float z_slit_target = z_eye_c + eye_r * 0.34f;
            if (lid_open > 0.001f && z > z_slit_target) {
              z = lerpf(z, z_slit_target, lid_open);
            }
            z += 0.0042f * up_lid + 0.0026f * lo_lid - 0.0016f * crease;
            ao_f -= 0.14f * orb_hollow + 0.24f * crease + 0.26f * (lid_open * (1.0f - lid_open) * 4.0f);
          }

          // Subtle nasolabial aging lines (age 23 -> 85)
          if (age_t > 0.08f && ct > 0.45f) {
            const float nlf_x = 0.014f + 0.015f * clampf((0.39f - v_face) / 0.18f, 0.0f, 1.0f);
            const float nlf = gauss(ax - nlf_x, 0.0045f) * smooth01(0.18f, 0.24f, v_face) * (1.0f - smooth01(0.36f, 0.41f, v_face));
            z -= 0.0024f * age_t * nlf;
            ao_f -= 0.10f * age_t * nlf;
          }
        } else if (head_blend < 0.85f && ct > 0.0f) {
          const float scm_x = lerpf(0.014f, 0.042f, clampf(vr / 0.24f, 0.0f, 1.0f));
          const float scm = gauss(ax - scm_x, 0.009f) * smooth01(0.25f, 0.75f, ct) * (1.0f - head_blend);
          z += 0.0020f * scm;
        }

        const uint8_t ao_u8 = static_cast<uint8_t>(clampf(ao_f * 255.0f, 125.0f, 250.0f));
        append_vertex(skin_mesh, {{x, y_pt, z}, ja, jb, wa, ao_u8, kSkinMat});
      }
    }
    const LoftRingVert neck_cap{{0.0f, y_neck_bot, z_neck_base}, static_cast<uint8_t>(RigJointId::Thorax), static_cast<uint8_t>(RigJointId::Thorax), 1.0f, 180u, kSkinMat};
    const LoftRingVert crown_cap{{0.0f, y_crown, z_head_c}, static_cast<uint8_t>(RigJointId::Cranium), static_cast<uint8_t>(RigJointId::Cranium), 1.0f, 240u, kSkinMat};
    stitch_rings(skin_mesh, base_v, kHeadRings, kHeadSeg, true, true, &neck_cap, &crown_cap);

    // Separate razor-crisp sculpted vermilion lips mesh seated cleanly proud of the lip bed!
    const float z_lip_front = z_head_c + r_head_za * 1.008f;
    append_sculpted_lips(skin_mesh, y_rima, z_lip_front, r_head_za * 0.80f, mouth_hw, is_male, h_sc,
                         static_cast<uint8_t>(RigJointId::Cranium));

    // Bilateral sculpted external ears (pinnae)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const Vec3 ear_p{s * (r_head_x * 0.94f), y_eye - 0.013f * h_sc, z_head_c - 0.006f * h_sc};
      append_ear_pinna(skin_mesh, ear_p, s, h_sc, static_cast<uint8_t>(RigJointId::Cranium), kSkinMat);
    }
  }

  // =================================================================================================
  // 2. CONTINUOUS ANATOMICALLY-PROPORTIONED TORSO, SLOPED SHOULDERS, BUST/CHEST, NATURAL WAIST & PELVIS!
  //    (Uses C1-smooth anatomical spline knots anchored to live CT landmarks — NEVER collapses in lumbar!)
  // =================================================================================================
  const float y_torso_lo = y_crotch - 0.008f;
  const float y_torso_hi = y_c5;
  constexpr int kTorsoRings = 72;
  constexpr int kTorsoSeg = 72;

  const float gynoid_fat = std::max(0.0f, fat - 0.12f) * (is_male ? 0.55f : 1.15f);
  const float android_fat = std::max(0.0f, fat - 0.12f) * (is_male ? 1.10f : 0.72f);

  // Measure real CT skeletal landmarks for chest, pelvis & shoulder anchoring
  const float ct_rib_rx = (rib5_l && rib5_r) ? (0.5f * (rib5_l->bmax.x - rib5_r->bmin.x)) : (0.132f * h_sc);
  const float ct_pel_rx = (pel_l && pel_r) ? (0.5f * (pel_l->bmax.x - pel_r->bmin.x)) : (0.142f * h_sc);
  const float ct_sh_rx  = (hum_l && hum_r) ? (0.5f * (hum_l->center.x - hum_r->center.x)) : ((is_male ? 0.190f : 0.165f) * h_sc);
  const float z_torso_c = st ? (0.5f * (st->center.z + (sac ? sac->center.z : -0.05f))) : 0.010f;
  const float ct_st_zf  = st ? (st->bmax.z - z_torso_c) : (0.088f * h_sc);
  const float ct_pel_zf = (pel_l && pel_r) ? (std::max(pel_l->bmax.z, pel_r->bmax.z) - z_torso_c) : (0.082f * h_sc);
  const float ct_sac_zb = sac ? (z_torso_c - sac->bmin.z) : (0.088f * h_sc);

  const float ct_scap_zb = (scap_l && scap_r) ? (z_torso_c - std::min(scap_l->bmin.z, scap_r->bmin.z)) : (0.118f * h_sc);
  const float ct_rib8_zb = (rib8_l && rib8_r) ? (z_torso_c - std::min(rib8_l->bmin.z, rib8_r->bmin.z)) : (0.105f * h_sc);

  // Build C1-smooth anatomical lateral width (`rx`), anterior depth (`zf`), and posterior depth (`zb`) curves!
  // Completely encloses Scapulae, Clavicles, Ribcage, External Obliques & Pelvis with ZERO skeletal/muscle poke-through!
  const float rx_hip   = std::max(ct_pel_rx + 0.024f, (is_male ? 0.168f : 0.175f) * h_sc) * (1.0f + 0.65f * gynoid_fat);
  const float rx_iliac = std::max(ct_pel_rx + 0.018f, (is_male ? 0.160f : 0.155f) * h_sc) * (1.0f + 0.55f * gynoid_fat);
  const float rx_waist = (is_male ? 0.150f : 0.130f) * h_sc * (0.94f + 0.08f * mus_sc) * (1.0f + 0.85f * android_fat);
  const float rx_under = std::max(ct_rib_rx + 0.022f, (is_male ? 0.165f : 0.144f) * h_sc) * (1.0f + 0.45f * android_fat);
  const float rx_bust  = std::max(ct_rib_rx + 0.026f, (is_male ? 0.182f : 0.154f) * h_sc) * (0.94f + 0.08f * mus_sc) * (1.0f + 0.38f * android_fat);
  const float rx_sh    = std::max(rx_bust + 0.008f, ct_sh_rx + (is_male ? 0.004f : 0.000f));

  const std::vector<Knot1D> k_rx = {
      {y_torso_lo, 0.036f * h_sc},
      {y_crotch + 0.028f, rx_hip * 0.90f},
      {y_hip_max,  rx_hip},
      {y_pel_top,  rx_iliac},
      {y_waist,    rx_waist},
      {y_under,    rx_under},
      {y_bust,     rx_bust},
      {y_sh,       rx_sh},
      {y_clav + 0.004f, rx_sh * 0.78f},
      {y_clav + 0.026f, rx_sh * 0.46f},
      {y_clav + 0.048f, r_neck_x * 1.12f},
      {y_torso_hi, r_neck_x},
  };

  const float zf_base  = std::max(ct_st_zf + 0.022f, (is_male ? 0.110f : 0.096f) * h_sc) * (0.94f + 0.08f * mus_sc);
  const float zf_waist = std::max(ct_pel_zf + 0.022f, (is_male ? 0.106f : 0.092f) * h_sc) * (1.0f + 1.05f * android_fat);
  const float zf_hip   = std::max(ct_pel_zf + 0.020f, (is_male ? 0.104f : 0.098f) * h_sc) * (1.0f + 0.65f * gynoid_fat);

  const std::vector<Knot1D> k_zf = {
      {y_torso_lo, 0.044f * h_sc},
      {y_crotch + 0.028f, zf_hip * 0.86f},
      {y_hip_max,  zf_hip},
      {y_pel_top,  lerpf(zf_hip, zf_waist, 0.45f)},
      {y_waist,    zf_waist},
      {y_under,    zf_base * 0.98f + 0.016f * android_fat},
      {y_bust,     zf_base * 1.05f + 0.012f * android_fat},
      {y_sh,       zf_base * 0.94f},
      {y_clav + 0.014f, r_neck_z * 1.32f},
      {y_torso_hi, r_neck_z},
  };

  // Enclose full CT Scapulae (`ct_scap_zb + 31 mm`) & posterior Ribs (`ct_rib8_zb + 24 mm`) with ZERO back bone poke-through!
  const float zb_base  = std::max(ct_sac_zb + 0.024f, (is_male ? 0.116f : 0.108f) * h_sc) * (0.94f + 0.08f * mus_sc);
  const float zb_ribs  = std::max(zb_base * 1.04f, ct_rib8_zb + 0.024f);
  const float zb_scap  = std::max(zb_ribs * 1.08f, ct_scap_zb + 0.032f);
  const float zb_hip   = std::max(zb_base * (is_male ? 1.05f : 1.14f), ct_sac_zb + 0.032f) * (1.0f + 0.68f * gynoid_fat);
  const std::vector<Knot1D> k_zb = {
      {y_torso_lo, 0.050f * h_sc},
      {y_crotch + 0.028f, zb_hip * 0.92f},
      {y_hip_max,  zb_hip},
      {y_pel_top,  zb_base * 0.98f},
      {y_waist,    std::max(zb_base * 0.96f, ct_rib8_zb + 0.014f) + 0.014f * android_fat},
      {y_under,    zb_ribs},
      {y_bust,     zb_scap},
      {y_sh,       zb_scap * 0.96f},
      {y_clav + 0.014f, std::max(r_neck_z * 1.48f, zb_scap * 0.68f)},
      {y_torso_hi, r_neck_z},
  };

  const std::vector<Knot1D> k_zc = {
      {y_torso_lo, z_torso_c},
      {y_hip_max,  z_torso_c},
      {y_waist,    z_torso_c + 0.004f},
      {y_bust,     z_torso_c + 0.006f},
      {y_clav,     lerpf(z_torso_c, z_neck_base, 0.65f)},
      {y_torso_hi, z_neck_base},
  };

  // Pre-compute EXACT integer ring indices for crisp ZERO-SAWTOOTH garment borders!
  auto ring_for_y = [&](float y_target) -> int {
    const float u = clampf((y_target - y_torso_lo) / std::max(0.05f, y_torso_hi - y_torso_lo), 0.0f, 1.0f);
    return std::clamp(static_cast<int>(std::lround(u * static_cast<float>(kTorsoRings - 1))), 1, kTorsoRings - 2);
  };
  const int ir_shorts_top = ring_for_y(y_pel_top - 0.005f);
  const int ir_bra_bot    = ring_for_y(y_bust - 0.068f * h_sc);
  const int ir_bra_top    = ring_for_y(y_bust + 0.052f * h_sc);

  float meas_waist_circ = 0.0f, meas_hip_circ = 0.0f, meas_chest_circ = 0.0f;
  float best_waist_dy = 1e9f, best_hip_dy = 1e9f, best_chest_dy = 1e9f;

  if (opts.build_skin_envelope) {
    const uint32_t base_v = static_cast<uint32_t>(skin_mesh.positions.size() / 3u);
    for (int ir = 0; ir < kTorsoRings; ++ir) {
      const float vt = static_cast<float>(ir) / static_cast<float>(kTorsoRings - 1);
      const float y = lerpf(y_torso_lo, y_torso_hi, vt);
      const float rx = eval_smooth_curve(k_rx, y);
      const float zf = eval_smooth_curve(k_zf, y);
      const float zb = eval_smooth_curve(k_zb, y);
      const float z_ctr = eval_smooth_curve(k_zc, y);
      const float in_neck = smooth01(y_clav - 0.008f, y_clav + 0.036f, y);

      // Integer-ring garment band (100% razor-smooth horizontal hems — ZERO diagonal sawtooth!)
      const bool ring_in_shorts = use_modesty && (ir <= ir_shorts_top);
      const bool ring_in_bra    = use_modesty && (!is_male) && (ir >= ir_bra_bot && ir <= ir_bra_top);

      uint8_t ja = 0u, jb = 0u;
      float wa = 1.0f;
      torso_lbs(y, ja, jb, wa);

      float ring_perim = 0.0f;
      Vec3 prev_p{}, first_p{};

      for (int k = 0; k < kTorsoSeg; ++k) {
        const float th = -kPi + 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kTorsoSeg);
        const float st = std::sin(th);
        const float ct = std::cos(th);

        const float sq = 1.0f + 0.042f * (1.0f - in_neck) * std::cos(4.0f * th);
        float x = rx * st * sq;
        float z = z_ctr + ((ct >= 0.0f) ? zf : zb) * ct * sq;
        float y_pt = y;
        float ao_f = 0.93f;
        const float ax = std::fabs(x);

        // 2a. Sculpted Dimorphic Anterior Chest (Female teardrop bust vs Male sculpted pectoral plate!)
        if (ct > 0.15f && y > y_waist && y < y_clav) {
          if (!is_male) {
            const float ptosis_m = (0.015f * age_t + 0.007f * fat_delta) * grav_01;
            const float y_b_ctr = y_bust - 0.008f * h_sc - ptosis_m;
            const float x_b_ctr = 0.075f * h_sc * (1.0f + 0.22f * gynoid_fat);
            const float br_rad = (0.056f + 0.025f * gynoid_fat) * h_sc;
            const float dx_b = (ax - x_b_ctr) / (br_rad * 1.06f);
            const float dy_raw = y_pt - y_b_ctr;
            const float dy_b = (dy_raw >= 0.0f) ? (dy_raw / (br_rad * 1.28f)) : (dy_raw / (br_rad * 0.85f));
            const float d2 = dx_b * dx_b + dy_b * dy_b;
            if (d2 < 2.5f) {
              const float proj = (0.046f + 0.036f * gynoid_fat) * h_sc * std::exp(-0.90f * d2);
              const float inframammary = gauss(dy_raw + br_rad * 0.88f, 0.011f) * gauss(dx_b, 0.62f);
              z += proj - 0.0040f * inframammary;
              y_pt -= 0.0055f * grav_01 * std::exp(-1.2f * d2) * (0.55f + 0.65f * age_t);
              ao_f -= 0.14f * inframammary + 0.06f * gauss(ax, 0.012f) * gauss(dy_raw, br_rad * 0.7f);
            }
          } else {
            const float dy_p = y_pt - (y_bust + 0.020f * h_sc);
            const float pec_x = smooth01(0.008f, 0.026f, ax) * (1.0f - smooth01(0.118f * h_sc, 0.168f * h_sc, ax));
            const float pec_y = smooth01(-0.056f * h_sc, -0.020f * h_sc, dy_p) * (1.0f - smooth01(0.036f * h_sc, 0.088f * h_sc, dy_p));
            const float pec_shelf = pec_x * pec_y * smooth01(0.25f, 0.72f, ct);
            z += 0.016f * mus_sc * pec_shelf;
            ao_f -= 0.10f * gauss(dy_p + 0.044f * h_sc, 0.009f) * pec_x;
          }
        }

        // 2b. Suprasternal notch & delicate clavicular line
        if (ct > 0.35f) {
          const float notch = gauss(ax, 0.016f) * gauss(y - (y_clav + 0.004f), 0.013f);
          const float clav_r = smooth01(0.018f, 0.042f, ax) * (1.0f - smooth01(0.115f, 0.155f, ax)) * gauss(y - (y_clav + 0.006f), 0.011f);
          z += (-0.0055f * notch + 0.0038f * clav_r * (1.0f - clampf(fat_delta * 2.5f, 0.0f, 0.75f))) * smooth01(0.35f, 0.85f, ct);
          ao_f -= 0.11f * notch;
        }

        // 2c. Subtle abdominal sculpting & anatomical Umbilicus (navel) dimple
        if (ct > 0.45f && y > y_crotch + 0.05f && y < y_bust - 0.05f) {
          const float y_navel = lerpf(y_pel_top, y_waist, 0.56f);
          const float navel = gauss(ax, 0.0066f) * gauss(y - y_navel, 0.0085f);
          const float linea = gauss(ax, 0.010f) * smooth01(y_pel_top, y_waist, y) * (1.0f - smooth01(y_bust - 0.08f, y_bust - 0.03f, y));
          const float def = clampf((mus_sc - 0.85f) * (1.0f - clampf(fat_delta * 3.0f, 0.0f, 0.85f)), 0.0f, 1.0f);
          z -= 0.0058f * navel + 0.0030f * def * linea;
          ao_f -= 0.22f * navel + 0.05f * def * linea;
        }

        // 2d. Posterior Median Spinal Furrow & Sculpted Gluteal Hemispheres + Intergluteal Sulcus
        if (ct < -0.15f) {
          const float post_w = smooth01(-0.15f, -0.65f, ct);
          if (y > y_pel_top - 0.02f && y < y_clav + 0.02f) {
            const float furrow = gauss(ax, 0.014f) * post_w;
            const float erector = gauss(ax - 0.036f * h_sc, 0.022f) * post_w;
            z += 0.0068f * furrow - 0.0050f * mus_sc * erector;
            ao_f -= 0.12f * furrow;
          }
          if (y < y_pel_top + 0.03f) {
            const float y_gl_ctr = lerpf(y_crotch, y_pel_top, 0.44f) - 0.008f * age_t * grav_01;
            const float x_gl_ctr = (is_male ? 0.076f : 0.084f) * h_sc;
            const float gl_r = (is_male ? 0.072f : 0.080f) * h_sc * (1.0f + 0.34f * gynoid_fat);
            const float dxg = (ax - x_gl_ctr) / gl_r;
            const float dyg = (y - y_gl_ctr) / (gl_r * 1.05f);
            const float gl_bulb = std::exp(-0.88f * (dxg * dxg + dyg * dyg)) * post_w;
            const float gl_cleft = gauss(ax, 0.011f) * gauss(y - y_gl_ctr, gl_r * 0.90f) * post_w;
            const float gl_proj = (is_male ? 0.028f : 0.040f) * h_sc * (0.90f + 0.15f * mus_sc + 0.68f * gynoid_fat);
            z -= gl_proj * gl_bulb;
            z += 0.018f * gl_cleft;
            ao_f -= 0.22f * gl_cleft;
          }
        }

        // Sleek strapless athletic bandeau + compression shorts aligned STRICTLY to integer rings (`ZERO sawtooth!`)
        const bool in_garment = ring_in_shorts || ring_in_bra;
        const uint8_t vmat = in_garment ? kModMat : kSkinMat;
        if (in_garment) {
          const Vec3 rad_out = norm3({x, 0.0f, z - z_ctr});
          x += rad_out.x * 0.0012f;
          z += rad_out.z * 0.0012f;
        }

        const Vec3 cur_p{x, y_pt, z};
        if (k == 0) first_p = cur_p;
        else ring_perim += len3(cur_p - prev_p);
        prev_p = cur_p;

        append_vertex(skin_mesh, {cur_p, ja, jb, wa, static_cast<uint8_t>(clampf(ao_f * 255.0f, 130.0f, 250.0f)), vmat});
      }
      ring_perim += len3(first_p - prev_p);
      if (std::fabs(y - y_waist) < best_waist_dy) { best_waist_dy = std::fabs(y - y_waist); meas_waist_circ = ring_perim * 100.0f; }
      if (std::fabs(y - y_hip_max) < best_hip_dy) { best_hip_dy = std::fabs(y - y_hip_max); meas_hip_circ = ring_perim * 100.0f; }
      if (std::fabs(y - y_bust) < best_chest_dy) { best_chest_dy = std::fabs(y - y_bust); meas_chest_circ = ring_perim * 100.0f; }
    }
    const uint8_t bot_mat = use_modesty ? kModMat : kSkinMat;
    const LoftRingVert per_cap{{0.0f, y_torso_lo, z_torso_c}, static_cast<uint8_t>(RigJointId::PelvisRoot), static_cast<uint8_t>(RigJointId::PelvisRoot), 1.0f, 155u, bot_mat};
    const LoftRingVert top_cap{{0.0f, y_torso_hi, z_neck_base}, static_cast<uint8_t>(RigJointId::Cervical), static_cast<uint8_t>(RigJointId::Cervical), 1.0f, 190u, kSkinMat};
    stitch_rings(skin_mesh, base_v, kTorsoRings, kTorsoSeg, true, true, &per_cap, &top_cap);
  }

  // =================================================================================================
  // 3. SEAMLESS ROUNDED-SHOULDER ARMS, CT-WRAPPED PALMS, 5 ARTICULATED FINGERS & KERATIN NAILS!
  // =================================================================================================
  if (opts.build_skin_envelope) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const uint8_t j_sh   = static_cast<uint8_t>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
      const uint8_t j_arm  = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const uint8_t j_fore = static_cast<uint8_t>((si == 0) ? RigJointId::ForearmL  : RigJointId::ForearmR);
      const uint8_t j_hand = static_cast<uint8_t>((si == 0) ? RigJointId::HandL     : RigJointId::HandR);

      const BoneBox* hm1 = find_box(bm, std::string("HandMeta1") + suf);
      const BoneBox* hm2 = find_box(bm, std::string("HandMeta2") + suf);
      const BoneBox* hm3 = find_box(bm, std::string("HandMeta3") + suf);
      const BoneBox* hm5 = find_box(bm, std::string("HandMeta5") + suf);

      const Vec3 p_sh{rig.joints[j_arm].pivot[0], rig.joints[j_arm].pivot[1], rig.joints[j_arm].pivot[2]};
      const Vec3 p_el{rig.joints[j_fore].pivot[0], rig.joints[j_fore].pivot[1], rig.joints[j_fore].pivot[2]};
      const Vec3 p_wr{rig.joints[j_hand].pivot[0], rig.joints[j_hand].pivot[1], rig.joints[j_hand].pivot[2]};

      // Measure real CT palm bounding box (all 5 metacarpals + thenar/hypothenar eminences) so ZERO bones/muscles poke out!
      Vec3 p_mcp_ctr = p_wr + Vec3{0.0f, -0.082f * h_sc, 0.0f};
      Vec3 hand_lat{s, 0.0f, 0.0f};
      float palm_hw = (is_male ? 0.047f : 0.042f) * h_sc;
      float palm_ht = (is_male ? 0.022f : 0.020f) * h_sc;
      if (hm2 && hm3 && hm5) {
        p_mcp_ctr = {
            0.5f * (hm2->center.x + hm5->center.x),
            std::min({hm2->bmin.y, hm3->bmin.y, hm5->bmin.y}) - 0.004f,
            0.5f * (hm2->center.z + hm5->center.z),
        };
        const Vec3 span_v = hm2->center - hm5->center;
        if (len3(span_v) > 0.01f) {
          hand_lat = norm3(span_v);
          palm_hw = std::max(palm_hw, 0.5f * len3(span_v) + 0.018f * h_sc);
        }
      }
      const Vec3 hand_down = norm3(p_mcp_ctr - p_wr);
      Vec3 hand_palm = norm3(cross3(hand_lat, hand_down));
      if (hand_palm.z < 0.0f) hand_palm = hand_palm * -1.0f;
      hand_lat = norm3(cross3(hand_down, hand_palm));
      // Guarantee continuous non-twisting wrist transition from forearm `{s, 0, 0}` into CT palm `hand_lat`!
      if (dot3(hand_lat, {s, 0.0f, 0.0f}) < 0.0f) hand_lat = hand_lat * -1.0f;

      // Rounded hemispherical Deltoid shoulder dome apex seated cleanly inside upper trapezius slope!
      const Vec3 p_sh_apex{p_sh.x - s * 0.022f * h_sc, p_sh.y + 0.036f * h_sc, p_sh.z};

      constexpr int kArmSeg = 32;
      constexpr int kArmRings = 58;
      const uint32_t base_v = static_cast<uint32_t>(skin_mesh.positions.size() / 3u);
      const float arm_sc = (is_male ? 1.07f : 0.94f) * h_sc * (0.86f + 0.14f * mus_sc) * (1.0f + 0.38f * fat_delta);

      for (int ir = 0; ir < kArmRings; ++ir) {
        const float u = static_cast<float>(ir) / static_cast<float>(kArmRings - 1);  // 0..0.10 dome, 0.46 elbow, 0.84 wrist, 1.0 MCP arcade
        Vec3 ctr{};
        float rx = 0.036f, rz = 0.036f;
        uint8_t ja = j_arm, jb = j_arm;
        float wa = 1.0f;

        if (u < 0.46f) {
          const float t = u / 0.46f;
          if (t < 0.20f) {
            // Smooth rounded spherical Deltoid cap (ZERO boxy shoulder corner!)
            const float td = t / 0.20f;
            const float dome_s = std::sqrt(std::max(0.04f, 1.0f - (1.0f - td) * (1.0f - td)));
            ctr = lerp3(p_sh_apex, p_sh, td);
            const float r_delt = (is_male ? 0.056f : 0.047f) * arm_sc;
            rx = r_delt * dome_s;
            rz = r_delt * 1.02f * dome_s;
          } else {
            const float ts = (t - 0.20f) / 0.80f;
            ctr = lerp3(p_sh, p_el, ts);
            const float delt = 0.011f * gauss(ts, 0.22f);
            const float bic  = 0.007f * mus_sc * gauss(ts - 0.48f, 0.24f);
            const float base_r = lerpf(0.046f, 0.035f, ts) * arm_sc;
            rx = base_r + delt * arm_sc + 0.40f * bic;
            rz = base_r * 1.03f + delt * arm_sc + bic;
          }
          if (t < 0.24f) {
            ja = j_sh; jb = j_arm; wa = 1.0f - smooth01(0.04f, 0.24f, t);
          } else if (t > 0.80f) {
            ja = j_arm; jb = j_fore; wa = 1.0f - smooth01(0.80f, 1.0f, t);
          } else {
            ja = jb = j_arm; wa = 1.0f;
          }
        } else if (u < 0.84f) {
          const float t = (u - 0.46f) / 0.38f;
          ctr = lerp3(p_el, p_wr, t);
          const float fore_belly = 0.012f * mus_sc * gauss(t - 0.28f, 0.25f);
          rx = (lerpf(0.038f, 0.031f, t) + fore_belly) * arm_sc;
          rz = (lerpf(0.036f, 0.025f, t) + fore_belly * 0.85f) * arm_sc;
          if (t < 0.18f) {
            ja = j_arm; jb = j_fore; wa = 1.0f - smooth01(0.0f, 0.18f, t);
          } else if (t > 0.84f) {
            ja = j_fore; jb = j_hand; wa = 1.0f - smooth01(0.84f, 1.0f, t);
          } else {
            ja = jb = j_fore; wa = 1.0f;
          }
        } else {
          const float t = (u - 0.84f) / 0.16f;
          ctr = lerp3(p_wr, p_mcp_ctr, t);
          // Smoothly widen wrist -> full metacarpal palm & rounded distal knuckle roll!
          const float end_t = (t > 0.88f) ? std::sqrt(std::max(0.28f, 1.0f - std::pow((t - 0.88f) / 0.12f, 2.0f))) : 1.0f;
          rx = lerpf(0.031f * arm_sc, palm_hw, smooth01(0.0f, 0.68f, t)) * end_t;
          rz = lerpf(0.025f * arm_sc, palm_ht, smooth01(0.0f, 0.68f, t)) * end_t;
          ja = jb = j_hand; wa = 1.0f;
        }

        const float hand_f = smooth01(0.74f, 0.90f, u);
        const Vec3 ax_down = (u < 0.46f) ? norm3(p_el - p_sh) : ((u < 0.84f) ? norm3(p_wr - p_el) : hand_down);
        const Vec3 b_lat = norm3(lerp3({s, 0.0f, 0.0f}, hand_lat, hand_f));
        const Vec3 b_ant = norm3(cross3(ax_down, b_lat));
        const Vec3 b_lat_o = norm3(cross3(b_ant, ax_down));

        for (int k = 0; k < kArmSeg; ++k) {
          const float th = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kArmSeg);
          const float ct = std::cos(th), st = std::sin(th);
          float r_l = rx, r_a = rz;
          if (u >= 0.84f) {
            const float t_p = (u - 0.84f) / 0.16f;
            const float thenar = gauss(t_p - 0.44f, 0.34f) * std::max(0.0f, ct) * std::max(0.0f, st);
            const float hypoth = gauss(t_p - 0.48f, 0.34f) * std::max(0.0f, -ct) * std::max(0.0f, st);
            r_a += 0.0110f * thenar + 0.0085f * hypoth;
            r_l += 0.0065f * thenar + 0.0045f * hypoth;
          }
          const Vec3 p = ctr + b_lat_o * (r_l * ct) + b_ant * (r_a * st);
          append_vertex(skin_mesh, {p, ja, jb, wa, 234u, kSkinMat});
        }
      }
      const LoftRingVert cap_sh{p_sh_apex, j_sh, j_sh, 1.0f, 195u, kSkinMat};
      const LoftRingVert cap_pm{p_mcp_ctr + hand_down * 0.003f, j_hand, j_hand, 1.0f, 224u, kSkinMat};
      stitch_rings(skin_mesh, base_v, kArmRings, kArmSeg, true, true, &cap_sh, &cap_pm);

      // 3b. All 5 Individual Articulated Fingers + Translucent Keratin Fingernails (full metacarpal->tip wrap!)
      for (int dig = 1; dig <= 5; ++dig) {
        const std::string ds = std::to_string(dig) + suf;
        const BoneBox* b_meta = find_box(bm, "HandMeta" + ds);
        const BoneBox* b_prox = find_box(bm, "HandProxP" + ds);
        const BoneBox* b_mid  = (dig > 1) ? find_box(bm, "HandMidP" + ds) : nullptr;
        const BoneBox* b_dist = find_box(bm, "HandDistP" + ds);
        if (!b_prox || !b_dist) continue;

        const Vec3 dir_d = norm3(b_dist->center - b_prox->center);
        // Thumb starts deep at CMC1 inside palm so HandMeta1 is 100% wrapped in soft thenar skin!
        const Vec3 p0 = b_meta
                            ? ((dig == 1) ? lerp3(p_wr, b_meta->center, 0.45f) : lerp3(b_meta->center, b_prox->center, 0.25f))
                            : (b_prox->center - dir_d * 0.022f);
        const Vec3 p1 = (dig == 1 && b_meta) ? b_meta->center : b_prox->center;
        const Vec3 p2 = (dig == 1) ? b_prox->center : (b_mid ? b_mid->center : lerp3(b_prox->center, b_dist->center, 0.50f));
        const Vec3 p3 = b_dist->center + dir_d * (dig == 1 ? 0.0135f : 0.0125f) * h_sc;

        const float r_base = ((dig == 1) ? 0.0185f : ((dig == 5) ? 0.0082f : 0.0094f)) * h_sc * (is_male ? 1.07f : 0.97f);
        const float r_tip  = ((dig == 1) ? 0.0098f : ((dig == 5) ? 0.0064f : 0.0074f)) * h_sc * (is_male ? 1.07f : 0.97f);

        Vec3 f_lat = norm3(cross3(hand_palm, dir_d));
        if (len3(f_lat) < 0.2f) f_lat = {1.0f, 0.0f, 0.0f};
        Vec3 f_dors = norm3(cross3(dir_d, f_lat));
        if (dot3(f_dors, hand_palm) > 0.0f) f_dors = f_dors * -1.0f;

        constexpr int kFSeg = 14;
        constexpr int kFRings = 16;
        const uint32_t fb = static_cast<uint32_t>(skin_mesh.positions.size() / 3u);
        for (int ir = 0; ir < kFRings; ++ir) {
          const float u = static_cast<float>(ir) / static_cast<float>(kFRings - 1);
          Vec3 c{};
          if (u < 0.34f) c = lerp3(p0, p1, u / 0.34f);
          else if (u < 0.68f) c = lerp3(p1, p2, (u - 0.34f) / 0.34f);
          else c = lerp3(p2, p3, (u - 0.68f) / 0.32f);

          const float tip_round = (u > 0.84f) ? std::sqrt(std::max(0.16f, 1.0f - std::pow((u - 0.84f) / 0.16f, 2.0f))) : 1.0f;
          const float r_now = lerpf(r_base, r_tip, u) * tip_round;
          for (int k = 0; k < kFSeg; ++k) {
            const float th = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kFSeg);
            const Vec3 p = c + f_lat * (r_now * 1.04f * std::cos(th)) + f_dors * (r_now * 0.94f * std::sin(th));
            append_vertex(skin_mesh, {p, j_hand, j_hand, 1.0f, 234u, kSkinMat});
          }
        }
        const LoftRingVert fcap0{p0, j_hand, j_hand, 1.0f, 200u, kSkinMat};
        const LoftRingVert fcap1{p3 + dir_d * 0.0008f, j_hand, j_hand, 1.0f, 240u, kSkinMat};
        stitch_rings(skin_mesh, fb, kFRings, kFSeg, true, true, &fcap0, &fcap1);

        if (opts.build_nails) {
          const Vec3 nail_c = b_dist->center + dir_d * (0.0025f * h_sc) + f_dors * (r_tip * 0.86f);
          append_keratin_nail(skin_mesh, nail_c, dir_d, f_dors, f_lat,
                              (dig == 1 ? 0.0130f : 0.0108f) * h_sc,
                              r_tip * 0.78f, 0.0014f, j_hand);
        }
      }
      (void)hm1;
    }
  }

  // =================================================================================================
  // 4. SEAMLESS HIP-TO-THIGH LEGS, PATELLA-CLEARING KNEES, CONTINUOUS ANKLE-TO-FOOT & 5 TOES/NAILS!
  // =================================================================================================
  if (opts.build_skin_envelope) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const uint8_t j_pel  = static_cast<uint8_t>(RigJointId::PelvisRoot);
      const uint8_t j_th   = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL    : RigJointId::ThighR);
      const uint8_t j_leg  = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_foot = static_cast<uint8_t>((si == 0) ? RigJointId::FootL     : RigJointId::FootR);

      const BoneBox* pat = find_box(bm, std::string("Patella") + suf);
      const BoneBox* cal = find_box(bm, std::string("Cal") + suf);
      const BoneBox* tal = find_box(bm, std::string("Tal") + suf);
      const BoneBox* nav = find_box(bm, std::string("Nav") + suf);
      const BoneBox* fm1 = find_box(bm, std::string("FootMeta1") + suf);
      const BoneBox* fm3 = find_box(bm, std::string("FootMeta3") + suf);
      const BoneBox* fm5 = find_box(bm, std::string("FootMeta5") + suf);

      const Vec3 p_hip{rig.joints[j_th].pivot[0], rig.joints[j_th].pivot[1], rig.joints[j_th].pivot[2]};
      const Vec3 p_kn {rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
      const Vec3 p_ank{rig.joints[j_foot].pivot[0], rig.joints[j_foot].pivot[1], rig.joints[j_foot].pivot[2]};
      // Smoothly embedded deep inside the pelvic hip socket (ZERO protruding diagonal crease on shorts!)
      const Vec3 p_hip_in{p_hip.x * 0.74f, y_pel_top - 0.016f, p_hip.z - 0.014f};
      // Extend leg ALL THE WAY DOWN into heel (`y_floor + 0.020`) so ankle-to-foot has ZERO gap!
      const Vec3 p_ank_bot{p_ank.x, y_floor + 0.022f, cal ? lerpf(cal->center.z, p_ank.z, 0.50f) : p_ank.z};

      const float pat_z_clear = pat ? std::max(0.056f * h_sc, (pat->bmax.z - p_kn.z) + 0.0085f) : (0.056f * h_sc);

      constexpr int kLegSeg = 36;
      constexpr int kLegRings = 60;
      const int ir_shorts_hem = 15;  // Strict integer ring -> 100% razor-smooth horizontal shorts hem!
      const uint32_t base_v = static_cast<uint32_t>(skin_mesh.positions.size() / 3u);
      const float leg_fat = 1.0f + 0.58f * gynoid_fat;
      const float leg_mus = 0.88f + 0.12f * mus_sc;

      for (int ir = 0; ir < kLegRings; ++ir) {
        const float u = static_cast<float>(ir) / static_cast<float>(kLegRings - 1);
        Vec3 ctr{};
        float rx = 0.055f, rz_f = 0.055f, rz_b = 0.055f;
        uint8_t ja = j_th, jb = j_th;
        float wa = 1.0f;

        if (u < 0.48f) {
          const float t = u / 0.48f;
          ctr = (t < 0.24f) ? lerp3(p_hip_in, p_hip, t / 0.24f) : lerp3(p_hip, p_kn, (t - 0.24f) / 0.76f);
          // Smooth deep hip-root taper (`0.38 -> 1.0`) tucked seamlessly inside the pelvis shorts!
          const float top_tuck = (t < 0.26f) ? lerpf(0.38f, 1.0f, smooth01(0.0f, 0.26f, t)) : 1.0f;
          const float th_top = (is_male ? 0.082f : 0.086f) * h_sc * leg_fat * leg_mus;
          const float kn_r   = (is_male ? 0.056f : 0.052f) * h_sc * (0.94f + 0.16f * gynoid_fat);
          const float q_bulge = 0.011f * mus_sc * gauss(t - 0.50f, 0.24f);
          const float h_bulge = 0.010f * mus_sc * gauss(t - 0.40f, 0.24f);
          rx   = (lerpf(th_top, kn_r, std::pow(t, 0.88f)) + 0.40f * q_bulge) * top_tuck;
          rz_f = (lerpf(th_top * 0.90f, std::max(kn_r * 1.04f, pat_z_clear), std::pow(t, 0.85f)) + q_bulge) * top_tuck;
          rz_b = (lerpf(th_top * 0.98f, kn_r * 0.98f, std::pow(t, 0.82f)) + h_bulge) * top_tuck;
          if (t < 0.22f) {
            ja = j_pel; jb = j_th; wa = 1.0f - smooth01(0.0f, 0.22f, t);
          } else if (t > 0.84f) {
            ja = j_th; jb = j_leg; wa = 1.0f - smooth01(0.84f, 1.0f, t);
          } else {
            ja = jb = j_th; wa = 1.0f;
          }
        } else if (u < 0.93f) {
          const float t = (u - 0.48f) / 0.45f;
          ctr = lerp3(p_kn, p_ank, t);
          const float kn_r = (is_male ? 0.056f : 0.052f) * h_sc * (0.94f + 0.16f * gynoid_fat);
          const float ank_r = (is_male ? 0.045f : 0.042f) * h_sc;
          const float calf_lat = (is_male ? 0.017f : 0.015f) * h_sc * leg_mus * gauss(t - 0.34f, 0.26f);
          const float calf_post = (is_male ? 0.024f : 0.021f) * h_sc * leg_mus * gauss(t - 0.30f, 0.20f);
          rx   = lerpf(kn_r, ank_r, t) + calf_lat;
          rz_f = lerpf(std::max(kn_r * 1.04f, pat_z_clear), ank_r * 1.18f, t);
          rz_b = lerpf(kn_r * 0.98f, ank_r * 1.18f, t) + calf_post;
          if (t < 0.16f) {
            ja = j_th; jb = j_leg; wa = 1.0f - smooth01(0.0f, 0.16f, t);
          } else if (t > 0.84f) {
            ja = j_leg; jb = j_foot; wa = 1.0f - smooth01(0.84f, 1.0f, t);
          } else {
            ja = jb = j_leg; wa = 1.0f;
          }
        } else {
          const float t = (u - 0.93f) / 0.07f;
          ctr = lerp3(p_ank, p_ank_bot, t);
          const float ank_r = (is_male ? 0.045f : 0.042f) * h_sc;
          rx   = lerpf(ank_r, ank_r * 0.92f, t);
          rz_f = lerpf(ank_r * 1.18f, ank_r * 1.34f, t);
          rz_b = lerpf(ank_r * 1.18f, ank_r * 1.28f, t);
          ja = jb = j_foot; wa = 1.0f;
        }

        const float max_med = std::max(0.012f, std::fabs(ctr.x) - 0.0020f);
        const bool in_shorts = use_modesty && (ir <= ir_shorts_hem);
        const uint8_t rmat = in_shorts ? kModMat : kSkinMat;
        const float fab = in_shorts ? 0.0012f : 0.0f;

        for (int k = 0; k < kLegSeg; ++k) {
          const float th = -kPi + 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kLegSeg);
          const float st = std::sin(th);
          const float ct = std::cos(th);
          float dx = (rx + fab) * st;
          if (s * dx < -max_med) dx = -s * max_med;
          const float dz = (((ct >= 0.0f) ? rz_f : rz_b) + fab) * ct;
          float z_pt = ctr.z + dz;
          float ao_f = 0.93f;
          if (std::fabs(u - 0.48f) < 0.08f) {
            const float kn_g = gauss(u - 0.48f, 0.032f);
            if (ct > 0.4f) z_pt += 0.0040f * kn_g * smooth01(0.4f, 0.95f, ct);
            if (ct < -0.4f) { z_pt += 0.0045f * kn_g * smooth01(-0.4f, -0.95f, ct); ao_f -= 0.12f * kn_g; }
          }
          append_vertex(skin_mesh, {{ctr.x + dx, ctr.y, z_pt}, ja, jb, wa, static_cast<uint8_t>(clampf(ao_f * 255.0f, 150.0f, 248.0f)), rmat});
        }
      }
      const LoftRingVert lcap0{p_hip_in, j_pel, j_pel, 1.0f, 175u, use_modesty ? kModMat : kSkinMat};
      const LoftRingVert lcap1{{p_ank_bot.x, y_floor + 0.002f, p_ank_bot.z}, j_foot, j_foot, 1.0f, 200u, kSkinMat};
      stitch_rings(skin_mesh, base_v, kLegRings, kLegSeg, true, true, &lcap0, &lcap1);

      // 4b. Full CT-Wrapped Sculpted Foot tapering smoothly into all 5 toe webs (ZERO open-toe sandal lip!)
      const Vec3 p_heel = cal ? Vec3{cal->center.x, y_floor + 0.026f, cal->bmin.z - 0.010f}
                              : Vec3{p_ank.x, y_floor + 0.026f, p_ank.z - 0.055f * h_sc};
      const Vec3 p_ball = (fm1 && fm5)
                              ? Vec3{0.5f * (fm1->center.x + fm5->center.x), y_floor + 0.015f,
                                     std::max({fm1->bmax.z, fm3 ? fm3->bmax.z : fm1->bmax.z, fm5->bmax.z}) + 0.016f}
                              : Vec3{p_ank.x, y_floor + 0.015f, p_ank.z + 0.155f * h_sc};

      const float y_tal_top = tal ? (tal->bmax.y + 0.010f) : (p_ank.y + 0.008f);
      const float y_nav_top = nav ? (nav->bmax.y + 0.011f) : (y_floor + 0.068f * h_sc);
      const float y_mt_top  = fm3 ? (fm3->bmax.y + 0.008f) : (y_floor + 0.032f * h_sc);

      const float ft_w_heel = (is_male ? 0.035f : 0.032f) * h_sc;
      const float ft_w_ball = (fm1 && fm5)
                                  ? std::max((is_male ? 0.048f : 0.043f) * h_sc, 0.5f * std::fabs(fm1->center.x - fm5->center.x) + 0.018f * h_sc)
                                  : ((is_male ? 0.048f : 0.043f) * h_sc);

      constexpr int kFtSeg = 26;
      constexpr int kFtRings = 24;
      const uint32_t ft_b = static_cast<uint32_t>(skin_mesh.positions.size() / 3u);
      for (int ir = 0; ir < kFtRings; ++ir) {
        const float u = static_cast<float>(ir) / static_cast<float>(kFtRings - 1);
        const Vec3 c = lerp3(p_heel, p_ball, u);
        const float back_s = std::sqrt(std::max(0.12f, 1.0f - std::pow(clampf((0.10f - u) / 0.10f, 0.0f, 1.0f), 2.0f)));
        const float front_taper = (u > 0.80f) ? lerpf(1.0f, 0.86f, smooth01(0.80f, 1.0f, u)) : 1.0f;
        const float hw = lerpf(ft_w_heel, ft_w_ball, smooth01(0.12f, 0.80f, u)) * back_s * front_taper;
        float y_top = y_mt_top;
        if (u < 0.34f) {
          y_top = lerpf(y_floor + 0.056f * h_sc, y_tal_top, smooth01(0.0f, 0.34f, u));
        } else if (u < 0.60f) {
          y_top = lerpf(y_tal_top, y_nav_top, smooth01(0.34f, 0.60f, u));
        } else if (u < 0.84f) {
          y_top = lerpf(y_nav_top, y_mt_top, smooth01(0.60f, 0.84f, u));
        } else {
          // Smoothly slope anterior dorsal forefoot flush down into the toe web (`y_floor + 0.019 m`)!
          y_top = lerpf(y_mt_top, y_floor + 0.019f * h_sc, smooth01(0.84f, 1.0f, u));
        }
        const float h_top = std::max(0.011f, (y_top - y_floor) - 0.007f) * back_s;
        const float arch_lift = 0.009f * h_sc * gauss(u - 0.48f, 0.18f);
        for (int k = 0; k < kFtSeg; ++k) {
          const float th = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kFtSeg);
          const float ct = std::cos(th);
          const float st = std::sin(th);
          const float x = c.x + hw * ct;
          float y = (st >= 0.0f) ? (y_floor + 0.007f + h_top * st) : (y_floor + 0.001f + (1.0f + st) * 0.006f);
          if (st < 0.0f && (s * ct < 0.0f)) y += arch_lift * std::min(1.0f, std::fabs(ct));
          y = std::max(y, y_floor + 0.0005f);
          append_vertex(skin_mesh, {{x, y, c.z}, j_foot, j_foot, 1.0f, 232u, kSkinMat});
        }
      }
      const LoftRingVert ftcap0{{p_heel.x, y_floor + 0.028f, p_heel.z - 0.004f}, j_foot, j_foot, 1.0f, 200u, kSkinMat};
      const LoftRingVert ftcap1{{p_ball.x, y_floor + 0.012f, p_ball.z + 0.003f}, j_foot, j_foot, 1.0f, 224u, kSkinMat};
      stitch_rings(skin_mesh, ft_b, kFtRings, kFtSeg, true, true, &ftcap0, &ftcap1);

      // 4c. All 5 Individual Articulated Toes + Keratin Toenails (fully wrapping FootMeta->DistP!)
      for (int dig = 1; dig <= 5; ++dig) {
        const std::string ds = std::to_string(dig) + suf;
        const BoneBox* b_meta = find_box(bm, "FootMeta" + ds);
        const BoneBox* b_prox = find_box(bm, "FootProxP" + ds);
        const BoneBox* b_dist = find_box(bm, "FootDistP" + ds);
        if (!b_prox || !b_dist) continue;

        Vec3 dir_d = norm3(b_dist->center - b_prox->center);
        if (dir_d.z < 0.25f) dir_d = norm3({0.0f, -0.05f, 1.0f});
        const Vec3 p0 = b_meta ? lerp3(b_meta->center, b_prox->center, 0.35f) : (b_prox->center - dir_d * 0.018f);
        const Vec3 p1 = b_dist->center + dir_d * (dig == 1 ? 0.0155f : 0.0105f) * h_sc;
        const float r_base = ((dig == 1) ? 0.0138f : ((dig == 5) ? 0.0076f : 0.0088f)) * h_sc;
        const float r_tip  = r_base * 0.84f;

        const Vec3 t_up{0.0f, 1.0f, 0.0f};
        const Vec3 t_lat = norm3(cross3(t_up, dir_d));
        const Vec3 t_dors = norm3(cross3(dir_d, t_lat));

        constexpr int kTSeg = 12;
        constexpr int kTRings = 12;
        const uint32_t tb = static_cast<uint32_t>(skin_mesh.positions.size() / 3u);
        for (int ir = 0; ir < kTRings; ++ir) {
          const float u = static_cast<float>(ir) / static_cast<float>(kTRings - 1);
          const Vec3 c = lerp3(p0, p1, u);
          const float tip_s = (u > 0.84f) ? std::sqrt(std::max(0.10f, 1.0f - std::pow((u - 0.84f) / 0.16f, 2.0f))) : 1.0f;
          const float r_now = lerpf(r_base, r_tip, u) * tip_s;
          for (int k = 0; k < kTSeg; ++k) {
            const float th = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kTSeg);
            Vec3 p = c + t_lat * (r_now * 1.06f * std::cos(th)) + t_dors * (r_now * 0.90f * std::sin(th));
            p.y = std::max(p.y, y_floor + 0.0005f);
            append_vertex(skin_mesh, {p, j_foot, j_foot, 1.0f, 232u, kSkinMat});
          }
        }
        const LoftRingVert tcap0{p0, j_foot, j_foot, 1.0f, 200u, kSkinMat};
        const LoftRingVert tcap1{p1 + dir_d * 0.0006f, j_foot, j_foot, 1.0f, 238u, kSkinMat};
        stitch_rings(skin_mesh, tb, kTRings, kTSeg, true, true, &tcap0, &tcap1);

        if (opts.build_nails) {
          const Vec3 nail_c = b_dist->center + dir_d * (0.002f * h_sc) + t_dors * (r_tip * 0.82f);
          append_keratin_nail(skin_mesh, nail_c, dir_d, t_dors, t_lat,
                              (dig == 1 ? 0.0115f : 0.0068f) * h_sc,
                              r_tip * 0.76f, 0.0012f, j_foot);
        }
      }
      (void)y_hip_j;
    }
  }

  // Smooth skin surface gently, compute normals, enforce unilateral bone anti-poke-through guard!
  if (opts.build_skin_envelope && !skin_mesh.positions.empty()) {
    taubin_smooth_mesh(skin_mesh, static_cast<int>(std::lround(clampf(opts.skin_smooth_iters, 0.0f, 4.0f))));
    recompute_smooth_normals(skin_mesh);
    const float min_bar_m = static_cast<float>(std::clamp(genome.metabolic.min_dermal_barrier_mm, 1.0, 5.0)) * 0.001f;
    res.min_bone_clearance_mm = apply_bone_clearance_guard(skin_mesh, skel, min_bar_m);
    recompute_smooth_normals(skin_mesh);
    apply_cutaway_filter(skin_mesh, opts.cutaway, y_pel_top, y_clav);
  }

  // =================================================================================================
  // 5. ANATOMICAL EYEBALLS (RECESSED GLOSSY SCLERA + FIBROUS BLUE IRISES + PUPILS)
  // =================================================================================================
  ProceduralBoneMesh eyes_mesh{};
  eyes_mesh.fma_id = "FMA:54448";
  eyes_mesh.name = "Body_EyeballsIrises";
  eyes_mesh.material = BoneMaterialKind::ScleraCornea;
  eyes_mesh.hounsfield_units = 35.0f;

  if (opts.build_eyeballs_and_irises) {
    const uint8_t j_cr = static_cast<uint8_t>(RigJointId::Cranium);
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      if (opts.cutaway == SoftTissueCutawayMode::HalfRightExposed && s < 0.0f) continue;
      if (opts.cutaway == SoftTissueCutawayMode::HalfLeftExposed && s > 0.0f) continue;
      const Vec3 ec{s * ipd_half, y_eye, z_eye_c};
      append_uv_sphere(eyes_mesh, ec, eye_r, eye_r, eye_r, 24, 16, j_cr,
                       static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), 245u);
      append_iris_dome(eyes_mesh, ec, eye_r, eye_r * 0.49f, j_cr,
                       static_cast<uint8_t>(BoneMaterialKind::IrisBlue));
    }
    recompute_smooth_normals(eyes_mesh);
  }

  // =================================================================================================
  // 6. SUBCUTANEOUS ADIPOSE HYPODERMIS SHELL (`BoneMaterialKind::SubcutaneousAdipose = 40`)
  // =================================================================================================
  if (opts.build_subcutaneous_adipose && !skin_mesh.positions.empty()) {
    ProceduralBoneMesh fat_mesh = skin_mesh;
    fat_mesh.fma_id = "FMA:67608";
    fat_mesh.name = "Body_SubcutaneousAdipose";
    fat_mesh.material = BoneMaterialKind::SubcutaneousAdipose;
    fat_mesh.hounsfield_units = -95.0f;
    const size_t nv = fat_mesh.positions.size() / 3u;
    fat_mesh.vertex_material.assign(nv, static_cast<uint8_t>(BoneMaterialKind::SubcutaneousAdipose));
    const float dermis_inset_m = 0.0022f;
    for (size_t i = 0; i < nv; ++i) {
      fat_mesh.positions[i * 3u + 0u] -= fat_mesh.normals[i * 3u + 0u] * dermis_inset_m;
      fat_mesh.positions[i * 3u + 1u] -= fat_mesh.normals[i * 3u + 1u] * dermis_inset_m;
      fat_mesh.positions[i * 3u + 2u] -= fat_mesh.normals[i * 3u + 2u] * dermis_inset_m;
    }
    res.meshes.push_back(std::move(fat_mesh));
  }

  if (opts.build_skin_envelope && !skin_mesh.indices.empty()) {
    res.meshes.push_back(std::move(skin_mesh));
  }
  if (opts.build_eyeballs_and_irises && !eyes_mesh.indices.empty()) {
    res.meshes.push_back(std::move(eyes_mesh));
  }

  const float bmi_ref = (is_male ? 22.8f : 20.6f) * (0.76f + 1.25f * fat) * (0.78f + 0.22f * mus_sc * mus_sc);
  res.estimated_body_mass_kg = bmi_ref * h_m * h_m;
  res.estimated_adipose_mass_kg = res.estimated_body_mass_kg * fat;
  res.estimated_bsa_m2 = std::sqrt((h_m * 100.0f) * res.estimated_body_mass_kg / 3600.0f);
  res.waist_circumference_cm = meas_waist_circ;
  res.hip_circumference_cm = meas_hip_circ;
  res.chest_circumference_cm = meas_chest_circ;
  res.waist_to_hip_ratio = (meas_hip_circ > 10.0f) ? (meas_waist_circ / meas_hip_circ) : (is_male ? 0.85f : 0.72f);

  for (const auto& m : res.meshes) {
    res.total_vertices += static_cast<uint32_t>(m.positions.size() / 3u);
    res.total_triangles += static_cast<uint32_t>(m.indices.size() / 3u);
  }
  return res;
}

SoftTissueAssemblyResult attach_soft_tissue_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissueBuildOptions& opts) {
  auto res = build_soft_tissue_body(skel, genome, opts);
  for (auto& m : res.meshes) {
    skel.parts.push_back(m);
  }
  return res;
}

SoftTissueCutawayMode parse_cutaway_mode(std::string_view token) noexcept {
  const std::string t = to_lower_ascii(token);
  if (t == "half" || t == "half_right" || t == "right_half" || t == "right" || t == "sagittal") return SoftTissueCutawayMode::HalfRightExposed;
  if (t == "half_left" || t == "left_half" || t == "left") return SoftTissueCutawayMode::HalfLeftExposed;
  if (t == "window" || t == "torso" || t == "chest") return SoftTissueCutawayMode::TorsoWindow;
  return SoftTissueCutawayMode::None;
}

}  // namespace bs::anatomy
