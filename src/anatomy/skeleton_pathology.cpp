// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_pathology.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

Vec3f cross3(const Vec3f& a, const Vec3f& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float len3(const Vec3f& a) noexcept { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
Vec3f norm3(const Vec3f& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? Vec3f{a.x / l, a.y / l, a.z / l} : Vec3f{0.0f, 1.0f, 0.0f};
}

float det_hash(uint32_t s) noexcept {
  s ^= s >> 16;
  s *= 0x7feb352du;
  s ^= s >> 15;
  s *= 0x846ca68bu;
  s ^= s >> 16;
  return static_cast<float>(s & 0x00ffffffu) / static_cast<float>(0x01000000u);
}

void recompute_mesh_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  m.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t], i1 = m.indices[t + 1u], i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3f a{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const Vec3f b{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const Vec3f c{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const Vec3f fn = cross3(b - a, c - a);
    for (uint32_t k : {i0, i1, i2}) {
      m.normals[k * 3u + 0u] += fn.x;
      m.normals[k * 3u + 1u] += fn.y;
      m.normals[k * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f n = norm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
    m.normals[i * 3u + 0u] = n.x;
    m.normals[i * 3u + 1u] = n.y;
    m.normals[i * 3u + 2u] = n.z;
  }
}

struct BoneBBox {
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f ctr{0.0f, 0.0f, 0.0f};
  bool valid = false;
};

BoneBBox compute_bone_bbox(const ProceduralBoneMesh& m) {
  BoneBBox b{};
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u) return b;
  double sx = 0.0, sy = 0.0, sz = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = m.positions[i * 3u], y = m.positions[i * 3u + 1u], z = m.positions[i * 3u + 2u];
    b.mn.x = std::min(b.mn.x, x); b.mx.x = std::max(b.mx.x, x);
    b.mn.y = std::min(b.mn.y, y); b.mx.y = std::max(b.mx.y, y);
    b.mn.z = std::min(b.mn.z, z); b.mx.z = std::max(b.mx.z, z);
    sx += x; sy += y; sz += z;
  }
  b.ctr = {static_cast<float>(sx / nv), static_cast<float>(sy / nv), static_cast<float>(sz / nv)};
  b.valid = true;
  return b;
}

/// Computes local shaft centerline and mean transverse radius within a Y band [y0, y1].
std::pair<Vec3f, float> compute_slice_center_radius(const ProceduralBoneMesh& m, float y0, float y1) {
  const size_t nv = m.positions.size() / 3u;
  double sx = 0.0, sy = 0.0, sz = 0.0;
  size_t cnt = 0u;
  for (size_t i = 0; i < nv; ++i) {
    const float y = m.positions[i * 3u + 1u];
    if (y >= y0 && y <= y1) {
      sx += m.positions[i * 3u];
      sy += y;
      sz += m.positions[i * 3u + 2u];
      ++cnt;
    }
  }
  if (cnt == 0u) {
    const auto b = compute_bone_bbox(m);
    return {{b.ctr.x, 0.5f * (y0 + y1), b.ctr.z}, 0.018f};
  }
  const Vec3f c{static_cast<float>(sx / cnt), static_cast<float>(sy / cnt), static_cast<float>(sz / cnt)};
  double sr = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const float y = m.positions[i * 3u + 1u];
    if (y >= y0 && y <= y1) {
      sr += std::hypot(m.positions[i * 3u] - c.x, m.positions[i * 3u + 2u] - c.z);
    }
  }
  return {c, std::max(0.010f, static_cast<float>(sr / cnt))};
}

/// Appends an organic lobulated UV-sphere (used for extra-osseous osteoid tumor core & lytic cavities).
void append_lobulated_mass(
    ProceduralBoneMesh& dst, const Vec3f& center, const Vec3f& radii, int lat_segs, int lon_segs,
    float lobe_amp, uint8_t ao_val, uint8_t jid, uint32_t seed) {
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int iy = 0; iy <= lat_segs; ++iy) {
    const float v = static_cast<float>(iy) / static_cast<float>(lat_segs);
    const float phi = v * kPi;
    const float sp = std::sin(phi), cp = std::cos(phi);
    for (int ix = 0; ix <= lon_segs; ++ix) {
      const float u = static_cast<float>(ix) / static_cast<float>(lon_segs);
      const float th = u * 2.0f * kPi;
      const Vec3f dir{sp * std::cos(th), cp, sp * std::sin(th)};
      // Multi-frequency deterministic osteoid lobulation
      const float n1 = std::sin(dir.x * 5.2f + 1.1f) * std::cos(dir.y * 4.7f - 0.8f) * std::sin(dir.z * 5.5f);
      const float n2 = std::cos(dir.x * 11.0f - dir.z * 9.5f + static_cast<float>(seed & 31u)) * 0.45f;
      const float r_mod = 1.0f + lobe_amp * (0.65f * n1 + 0.35f * n2);
      const Vec3f p{
          center.x + dir.x * radii.x * r_mod,
          center.y + dir.y * radii.y * r_mod,
          center.z + dir.z * radii.z * r_mod,
      };
      dst.positions.push_back(p.x);
      dst.positions.push_back(p.y);
      dst.positions.push_back(p.z);
      dst.vertex_ao.push_back(ao_val);
      dst.vertex_joint_id.push_back(jid);
    }
  }
  const int stride = lon_segs + 1;
  for (int iy = 0; iy < lat_segs; ++iy) {
    for (int ix = 0; ix < lon_segs; ++ix) {
      const uint32_t a = base + static_cast<uint32_t>(iy * stride + ix);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(stride);
      const uint32_t d = c + 1u;
      // Right-handed outward winding on dir=(sin(phi)cos(th), cos(phi), sin(phi)sin(th)):
      // cross(T_th (+Z at th=0), T_phi (-Y)) = (+1, 0, 0) strictly outward!
      dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
      dst.indices.push_back(b); dst.indices.push_back(d); dst.indices.push_back(c);
    }
  }
}

/// Appends one sharp radial calcified "sunburst" periosteal spicule cone projecting from `origin` along `dir`.
void append_sunburst_spicule(
    ProceduralBoneMesh& dst, const Vec3f& origin, const Vec3f& dir_in, float length_m,
    float base_radius_m, int sides, uint8_t jid) {
  const Vec3f d = norm3(dir_in);
  const Vec3f ref = (std::fabs(d.y) < 0.85f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
  const Vec3f t1 = norm3(cross3(d, ref));
  const Vec3f t2 = cross3(d, t1);

  const uint32_t base_v = static_cast<uint32_t>(dst.positions.size() / 3u);
  const Vec3f tip = origin + d * length_m;
  // Base center (0), ring vertices (1..sides), tip vertex (sides+1)
  auto push_v = [&](const Vec3f& p, uint8_t ao) {
    dst.positions.push_back(p.x);
    dst.positions.push_back(p.y);
    dst.positions.push_back(p.z);
    dst.vertex_ao.push_back(ao);
    dst.vertex_joint_id.push_back(jid);
  };
  push_v(origin, 145u);
  for (int i = 0; i < sides; ++i) {
    const float ang = (static_cast<float>(i) / static_cast<float>(sides)) * 2.0f * kPi;
    const Vec3f p = origin + (t1 * std::cos(ang) + t2 * std::sin(ang)) * base_radius_m;
    push_v(p, 165u);
  }
  push_v(tip, 245u);

  const uint32_t tip_idx = base_v + static_cast<uint32_t>(sides + 1);
  for (int i = 0; i < sides; ++i) {
    const uint32_t cur = base_v + 1u + static_cast<uint32_t>(i);
    const uint32_t nxt = base_v + 1u + static_cast<uint32_t>((i + 1) % sides);
    dst.indices.push_back(cur); dst.indices.push_back(nxt); dst.indices.push_back(tip_idx);
    dst.indices.push_back(base_v); dst.indices.push_back(nxt); dst.indices.push_back(cur);
  }
}

/// Appends a reactive Codman's triangle periosteal sleeve tapering smoothly onto the intact bone shaft.
void append_codman_periosteal_cuff(
    ProceduralBoneMesh& dst, const Vec3f& center, float r_narrow, float r_flared,
    float y_narrow, float y_flared, int segs, uint8_t jid) {
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const int rings = 4;
  for (int r = 0; r <= rings; ++r) {
    const float t = static_cast<float>(r) / static_cast<float>(rings);
    const float y = y_narrow + (y_flared - y_narrow) * t;
    // Concave periosteal tenting profile characteristic of Codman's triangle!
    const float rad = r_narrow + (r_flared - r_narrow) * (t * t);
    const uint8_t ao = static_cast<uint8_t>(180 + static_cast<int>(55.0f * t));
    for (int i = 0; i <= segs; ++i) {
      const float ang = (static_cast<float>(i) / static_cast<float>(segs)) * 2.0f * kPi;
      // Slightly asymmetric elevation peaking on anteromedial/posterolateral aspect
      const float asym = 1.0f + 0.16f * t * std::cos(ang - 0.7f);
      const float x = center.x + std::cos(ang) * rad * asym;
      const float z = center.z + std::sin(ang) * rad * asym;
      dst.positions.push_back(x);
      dst.positions.push_back(y);
      dst.positions.push_back(z);
      dst.vertex_ao.push_back(ao);
      dst.vertex_joint_id.push_back(jid);
    }
  }
  const int stride = segs + 1;
  const bool flip = (y_flared < y_narrow);
  for (int r = 0; r < rings; ++r) {
    for (int i = 0; i < segs; ++i) {
      const uint32_t a = base + static_cast<uint32_t>(r * stride + i);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(stride);
      const uint32_t d = c + 1u;
      if (!flip) {
        dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
        dst.indices.push_back(b); dst.indices.push_back(d); dst.indices.push_back(c);
      } else {
        dst.indices.push_back(a); dst.indices.push_back(c); dst.indices.push_back(b);
        dst.indices.push_back(b); dst.indices.push_back(c); dst.indices.push_back(d);
      }
    }
  }
}

/// Appends a tapered cylindrical syndesmophyte ossification collar bridging two adjacent vertebral rims.
void append_syndesmophyte_ring(
    ProceduralBoneMesh& dst, const Vec3f& c_bot, const Vec3f& c_top,
    float rx, float rz, float bulge_m, int segs, uint8_t jid) {
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const int rings = 4;
  for (int r = 0; r <= rings; ++r) {
    const float t = static_cast<float>(r) / static_cast<float>(rings);
    const Vec3f c = c_bot * (1.0f - t) + c_top * t;
    // Classic undulating "bamboo spine" outer convex calcified bridge
    const float b = 1.0f + bulge_m * std::sin(t * kPi);
    const uint8_t ao = static_cast<uint8_t>(190 + static_cast<int>(45.0f * std::sin(t * kPi)));
    for (int i = 0; i <= segs; ++i) {
      const float ang = (static_cast<float>(i) / static_cast<float>(segs)) * 2.0f * kPi;
      // Leave posterior canal wall free (syndesmophytes bridge anterior & lateral margins!)
      const float post_taper = (std::sin(ang) < -0.35f) ? 0.88f : 1.0f;
      dst.positions.push_back(c.x + std::cos(ang) * rx * b * post_taper);
      dst.positions.push_back(c.y);
      dst.positions.push_back(c.z + std::sin(ang) * rz * b * post_taper);
      dst.vertex_ao.push_back(ao);
      dst.vertex_joint_id.push_back(jid);
    }
  }
  const int stride = segs + 1;
  for (int r = 0; r < rings; ++r) {
    for (int i = 0; i < segs; ++i) {
      const uint32_t a = base + static_cast<uint32_t>(r * stride + i);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(stride);
      const uint32_t d = c + 1u;
      dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
      dst.indices.push_back(b); dst.indices.push_back(d); dst.indices.push_back(c);
    }
  }
}

void synthesize_long_bone_osteosarcoma(
    ProceduralSkeleton& skel, const std::string& host_bone_name, const std::string& tumor_name,
    const std::string& lytic_name, float y_frac_from_bottom, float severity, uint8_t jid) {
  ProceduralBoneMesh* host = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == host_bone_name) {
      host = &p;
      break;
    }
  }
  if (!host || host->positions.empty()) return;

  const auto bb = compute_bone_bbox(*host);
  const float span_y = std::max(0.08f, bb.mx.y - bb.mn.y);
  const float y_ctr = bb.mn.y + y_frac_from_bottom * span_y;
  const float half_h = (0.048f + 0.036f * severity) * (span_y / 0.43f);
  const auto [shaft_ctr, shaft_r] = compute_slice_center_radius(*host, y_ctr - 0.03f, y_ctr + 0.03f);

  // 1. Deform/erode host metaphyseal cortex (permeative moth-eaten cortical destruction + periosteal flare)
  const size_t nv = host->positions.size() / 3u;
  const float breach_r_y = half_h * 1.15f;
  for (size_t i = 0; i < nv; ++i) {
    const float px = host->positions[i * 3u];
    const float py = host->positions[i * 3u + 1u];
    const float pz = host->positions[i * 3u + 2u];
    const float dy = (py - y_ctr) / std::max(breach_r_y, 1e-4f);
    if (std::fabs(dy) >= 1.25f) continue;
    const float env = std::exp(-dy * dy * 2.4f);
    const float dx = px - shaft_ctr.x;
    const float dz = pz - shaft_ctr.z;
    const float ang = std::atan2(dz, dx);
    // Asymmetric medial-anterior cortical breach expansion + irregular osteolytic scalloping
    const float dir_bias = 0.55f + 0.45f * std::cos(ang - 0.85f);
    const float moth_noise = std::sin(ang * 7.0f + py * 120.0f) * 0.5f + std::cos(ang * 13.0f - py * 180.0f) * 0.5f;
    const float disp = severity * env * (0.0085f * dir_bias + 0.0032f * moth_noise);
    const float rad = std::max(1e-4f, std::hypot(dx, dz));
    host->positions[i * 3u + 0u] = px + (dx / rad) * disp;
    host->positions[i * 3u + 2u] = pz + (dz / rad) * disp;
  }
  recompute_mesh_normals(*host);

  // 2. Synthesize 3D Extra-Osseous Malignant Osteoid Mass + Sunburst Spicules + Codman's Triangle
  ProceduralBoneMesh tumor;
  tumor.fma_id = "ICD11:2B51";
  tumor.name = tumor_name;
  tumor.material = BoneMaterialKind::NeoplasticOsteoid;
  tumor.hounsfield_units = 820.0f + 340.0f * severity;  // Cloud-like mineralized tumor osteoid
  tumor.represented_bone_count = 0u;

  // Offset tumor slightly anteromedially to mimic classic asymmetric cortical breakthrough
  const Vec3f tumor_ctr{
      shaft_ctr.x + 0.007f * severity,
      y_ctr,
      shaft_ctr.z + 0.008f * severity,
  };
  const float mass_rx = shaft_r * (1.28f + 0.85f * severity);
  const float mass_ry = half_h * (0.82f + 0.30f * severity);
  const float mass_rz = shaft_r * (1.32f + 0.88f * severity);
  append_lobulated_mass(tumor, tumor_ctr, {mass_rx, mass_ry, mass_rz}, 20, 28, 0.24f, 195u, jid, 1337u);

  // Secondary satellite calcified osteoid lobules breaching cortex
  for (int lb = 0; lb < 5; ++lb) {
    const float a = static_cast<float>(lb) * 1.25f + 0.35f;
    const float y_off = (det_hash(200u + static_cast<uint32_t>(lb)) - 0.5f) * half_h * 1.05f;
    const Vec3f lc{
        tumor_ctr.x + std::cos(a) * mass_rx * 0.55f,
        tumor_ctr.y + y_off,
        tumor_ctr.z + std::sin(a) * mass_rz * 0.55f,
    };
    const float lr = shaft_r * (0.42f + 0.35f * severity * det_hash(300u + static_cast<uint32_t>(lb)));
    append_lobulated_mass(tumor, lc, {lr, lr * 1.25f, lr}, 10, 14, 0.22f, 205u, jid, 400u + static_cast<uint32_t>(lb));
  }

  // 68 Radiating 3D "Sunburst" Calcified Periosteal Spicules (classic pathognomonic radiographic sign!)
  const int num_spicules = 44 + static_cast<int>(28.0f * severity);
  for (int s = 0; s < num_spicules; ++s) {
    const float u = (static_cast<float>(s) + 0.5f) / static_cast<float>(num_spicules);
    const float y_norm = (u * 2.0f - 1.0f) * 0.88f;
    // Golden-angle azimuthal spiral around metaphysis for dense radial sunburst halo
    const float theta = static_cast<float>(s) * 2.39996323f;
    const float r_xy = std::sqrt(std::max(0.08f, 1.0f - y_norm * y_norm * 0.82f));
    const Vec3f dir = norm3({
        r_xy * std::cos(theta),
        y_norm * 0.42f + (det_hash(700u + static_cast<uint32_t>(s)) - 0.5f) * 0.16f,
        r_xy * std::sin(theta),
    });
    const Vec3f origin{
        tumor_ctr.x + dir.x * (shaft_r * 0.85f),
        tumor_ctr.y + y_norm * half_h * 0.78f,
        tumor_ctr.z + dir.z * (shaft_r * 0.85f),
    };
    const float len_jit = 0.65f + 0.60f * det_hash(900u + static_cast<uint32_t>(s));
    const float spicule_len = (0.015f + 0.025f * severity) * len_jit;
    const float spicule_rad = (0.0014f + 0.0011f * det_hash(1100u + static_cast<uint32_t>(s))) * (0.85f + 0.35f * severity);
    append_sunburst_spicule(tumor, origin, dir, spicule_len, spicule_rad, 5, jid);
  }

  // Proximal & Distal Codman's Triangle Reactive Periosteal Elevation Cuffs!
  const float cuff_h = 0.028f + 0.018f * severity;
  append_codman_periosteal_cuff(
      tumor, shaft_ctr, shaft_r * 1.02f, mass_rx * 0.92f,
      y_ctr + half_h + cuff_h, y_ctr + half_h * 0.62f, 24, jid);
  append_codman_periosteal_cuff(
      tumor, shaft_ctr, shaft_r * 1.02f, mass_rx * 0.88f,
      y_ctr - half_h - cuff_h, y_ctr - half_h * 0.62f, 24, jid);

  recompute_mesh_normals(tumor);

  // 3. Internal Necrotic/Lytic Medullary Core (revealed immediately when inspecting via X/Y/Z Slice!)
  ProceduralBoneMesh lytic_core;
  lytic_core.fma_id = "ICD11:2B51_LYTIC";
  lytic_core.name = lytic_name;
  lytic_core.material = BoneMaterialKind::OsteolyticLesion;
  lytic_core.hounsfield_units = 48.0f;  // Soft necrotic/hemorrhagic tumor marrow
  lytic_core.represented_bone_count = 0u;
  append_lobulated_mass(
      lytic_core, shaft_ctr,
      {shaft_r * (0.68f + 0.22f * severity), half_h * 0.76f, shaft_r * (0.68f + 0.22f * severity)},
      14, 18, 0.16f, 95u, jid, 8080u);
  recompute_mesh_normals(lytic_core);

  skel.parts.push_back(std::move(tumor));
  skel.parts.push_back(std::move(lytic_core));
}

/// Appends a smooth watertight swept oval/circular bony tube with rounded dome endcaps (strictly outward-wound!).
void append_organic_bony_tube(
    ProceduralBoneMesh& dst, const std::vector<Vec3f>& pts, const std::vector<float>& rx,
    const std::vector<float>& ry, int segs, uint8_t ao_val, uint8_t jid) {
  if (pts.size() < 2u || pts.size() != rx.size() || pts.size() != ry.size()) return;
  segs = std::max(segs, 12);
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t n = pts.size();
  Vec3f prev_u{1.0f, 0.0f, 0.0f};
  Vec3f t0{}, u0{}, v0{}, t1{}, u1{}, v1{};
  for (size_t i = 0; i < n; ++i) {
    const Vec3f t = norm3((i == 0) ? (pts[1] - pts[0])
                                   : ((i + 1 == n) ? (pts[n - 1] - pts[n - 2]) : (pts[i + 1] - pts[i - 1])));
    Vec3f u;
    if (i == 0) {
      const Vec3f ref = (std::fabs(t.y) < 0.85f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
      u = norm3(cross3(t, ref));
    } else {
      const float dt = prev_u.x * t.x + prev_u.y * t.y + prev_u.z * t.z;
      u = prev_u - t * dt;
      u = (len3(u) > 1e-5f) ? norm3(u) : norm3(cross3(t, Vec3f{0.0f, 1.0f, 0.0f}));
    }
    prev_u = u;
    const Vec3f v = cross3(t, u);
    if (i == 0) { t0 = t; u0 = u; v0 = v; }
    if (i + 1 == n) { t1 = t; u1 = u; v1 = v; }
    for (int s = 0; s < segs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      const Vec3f q = pts[i] + u * (std::cos(th) * rx[i]) + v * (std::sin(th) * ry[i]);
      dst.positions.push_back(q.x); dst.positions.push_back(q.y); dst.positions.push_back(q.z);
      dst.vertex_ao.push_back(ao_val);
      dst.vertex_joint_id.push_back(jid);
    }
  }
  for (size_t i = 0; i + 1 < n; ++i) {
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t i0 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(s));
      const uint32_t i1 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(sn));
      const uint32_t i2 = base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(s));
      const uint32_t i3 = base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(sn));
      dst.indices.push_back(i0); dst.indices.push_back(i1); dst.indices.push_back(i2);
      dst.indices.push_back(i1); dst.indices.push_back(i3); dst.indices.push_back(i2);
    }
  }
  // Smooth hemispherical dome endcaps
  const uint32_t c0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  const Vec3f p0 = pts.front() - t0 * (0.5f * (rx.front() + ry.front()) * 0.72f);
  dst.positions.push_back(p0.x); dst.positions.push_back(p0.y); dst.positions.push_back(p0.z);
  dst.vertex_ao.push_back(ao_val); dst.vertex_joint_id.push_back(jid);
  const uint32_t c1 = c0 + 1u;
  const Vec3f p1 = pts.back() + t1 * (0.5f * (rx.back() + ry.back()) * 0.72f);
  dst.positions.push_back(p1.x); dst.positions.push_back(p1.y); dst.positions.push_back(p1.z);
  dst.vertex_ao.push_back(ao_val); dst.vertex_joint_id.push_back(jid);
  const uint32_t last_ring = base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(segs));
  for (int s = 0; s < segs; ++s) {
    const int sn = (s + 1) % segs;
    dst.indices.push_back(c0); dst.indices.push_back(base + static_cast<uint32_t>(sn)); dst.indices.push_back(base + static_cast<uint32_t>(s));
    dst.indices.push_back(c1); dst.indices.push_back(last_ring + static_cast<uint32_t>(s)); dst.indices.push_back(last_ring + static_cast<uint32_t>(sn));
  }
}

/// Finds a mutable bone mesh by exact name.
ProceduralBoneMesh* find_bone_mut(ProceduralSkeleton& skel, const char* name) {
  for (auto& p : skel.parts) {
    if (p.name == name) return &p;
  }
  return nullptr;
}

/// Resolves an FDI tooth number (11..48) onto the closest real crown vertex cluster on a dental enamel mesh.
Vec3f resolve_fdi_tooth_crown_point(const ProceduralBoneMesh& enamel, uint8_t fdi, bool is_lower) {
  const auto bb = compute_bone_bbox(enamel);
  const float span_x = std::max(0.025f, bb.mx.x - bb.mn.x);
  const float span_z = std::max(0.020f, bb.mx.z - bb.mn.z);
  const float span_y = std::max(0.008f, bb.mx.y - bb.mn.y);
  const uint8_t quad = static_cast<uint8_t>(fdi / 10u);
  const uint8_t pos = static_cast<uint8_t>(std::clamp<int>(fdi % 10u, 1, 8));
  // Left (+X) = quadrants 2 (upper-left) & 3 (lower-left); Right (-X) = quadrants 1 & 4
  const float side_sgn = (quad == 2u || quad == 3u) ? 1.0f : -1.0f;
  // Parabolic dental arch progression from central incisor (pos=1) -> 3rd molar (pos=8)
  const float t = static_cast<float>(pos - 1u) / 7.0f;
  const float arch_ang = 0.08f + t * 1.38f;
  const float tx = bb.ctr.x + side_sgn * std::sin(arch_ang) * (0.48f * span_x);
  const float tz = bb.mx.z - (1.0f - std::cos(arch_ang)) * (0.84f * span_z);
  const float ty = is_lower ? (bb.mx.y - 0.18f * span_y) : (bb.mn.y + 0.18f * span_y);

  // Snap strictly onto the nearest real crown vertex on the occlusal/incisal bearing surface (0 mm float!)
  const size_t nv = enamel.positions.size() / 3u;
  const bool has_n = (enamel.normals.size() == nv * 3u);
  float best_score = 1e9f;
  Vec3f best_p{tx, ty, tz};
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{enamel.positions[i * 3u], enamel.positions[i * 3u + 1u], enamel.positions[i * 3u + 2u]};
    const float dx = vp.x - tx, dy = vp.y - ty, dz = vp.z - tz;
    float sc = dx * dx + dy * dy * 0.5f + dz * dz;
    // Prefer true occlusal/incisal pit faces (ny > +0.35 lower, ny < -0.35 upper) so caries seats in occlusal fissures!
    if (has_n) {
      const float ny = enamel.normals[i * 3u + 1u];
      const float occ_align = is_lower ? ny : -ny;
      if (occ_align < 0.25f) sc += 0.00008f;
    }
    if (sc < best_score) { best_score = sc; best_p = vp; }
  }
  return best_p;
}

struct ToothCluster {
  std::vector<uint8_t> mask;
  Vec3f ctr{0.0f, 0.0f, 0.0f};
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f occ_pt{0.0f, 0.0f, 0.0f};
  Vec3f out_dir{0.0f, 0.0f, 1.0f};
  size_t count = 0u;
};

/// Extracts the exact topological vertex cluster of a single adult FDI tooth (11..48) from an enamel arch mesh.
ToothCluster extract_single_tooth_cluster(const ProceduralBoneMesh& enamel, uint8_t fdi, bool is_lower) {
  ToothCluster tc{};
  const size_t nv = enamel.positions.size() / 3u;
  tc.mask.assign(nv, 0u);
  if (nv == 0u) return tc;

  const auto arch_bb = compute_bone_bbox(enamel);
  const float span_z = std::max(0.020f, arch_bb.mx.z - arch_bb.mn.z);
  const Vec3f arch_ctr{arch_bb.ctr.x, arch_bb.ctr.y, arch_bb.mn.z + 0.14f * span_z};
  tc.occ_pt = resolve_fdi_tooth_crown_point(enamel, fdi, is_lower);

  size_t seed = 0u;
  float best_d2 = 1e9f;
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{enamel.positions[i * 3u], enamel.positions[i * 3u + 1u], enamel.positions[i * 3u + 2u]};
    const float dx = vp.x - tc.occ_pt.x, dy = vp.y - tc.occ_pt.y, dz = vp.z - tc.occ_pt.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best_d2) { best_d2 = d2; seed = i; }
  }

  std::vector<uint8_t> near_v(nv, 0u);
  for (size_t i = 0; i < nv; ++i) {
    const float dx = enamel.positions[i * 3u] - tc.occ_pt.x;
    const float dy = enamel.positions[i * 3u + 1u] - tc.occ_pt.y;
    const float dz = enamel.positions[i * 3u + 2u] - tc.occ_pt.z;
    if (dx * dx + dz * dz < 0.0085f * 0.0085f && std::fabs(dy) < 0.015f) near_v[i] = 1u;
  }
  near_v[seed] = 1u;

  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0; t + 2 < enamel.indices.size(); t += 3u) {
    const uint32_t a = enamel.indices[t], b = enamel.indices[t + 1u], c = enamel.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!near_v[a] && !near_v[b] && !near_v[c]) continue;
    if (near_v[a] && near_v[b]) { adj[a].push_back(b); adj[b].push_back(a); }
    if (near_v[b] && near_v[c]) { adj[b].push_back(c); adj[c].push_back(b); }
    if (near_v[c] && near_v[a]) { adj[c].push_back(a); adj[a].push_back(c); }
  }

  std::vector<uint32_t> q;
  q.reserve(1024u);
  tc.mask[seed] = 1u;
  q.push_back(static_cast<uint32_t>(seed));
  for (size_t qi = 0; qi < q.size(); ++qi) {
    const uint32_t u = q[qi];
    for (uint32_t nb : adj[u]) {
      if (!tc.mask[nb]) {
        tc.mask[nb] = 1u;
        q.push_back(nb);
      }
    }
  }

  Vec3f sum{0.0f, 0.0f, 0.0f};
  for (size_t i = 0; i < nv; ++i) {
    if (!tc.mask[i]) continue;
    const Vec3f vp{enamel.positions[i * 3u], enamel.positions[i * 3u + 1u], enamel.positions[i * 3u + 2u]};
    sum = sum + vp;
    tc.mn.x = std::min(tc.mn.x, vp.x); tc.mn.y = std::min(tc.mn.y, vp.y); tc.mn.z = std::min(tc.mn.z, vp.z);
    tc.mx.x = std::max(tc.mx.x, vp.x); tc.mx.y = std::max(tc.mx.y, vp.y); tc.mx.z = std::max(tc.mx.z, vp.z);
    ++tc.count;
  }
  if (tc.count > 0u) {
    tc.ctr = sum * (1.0f / static_cast<float>(tc.count));
  } else {
    tc.ctr = tc.occ_pt;
    tc.mn = tc.occ_pt - Vec3f{0.003f, 0.004f, 0.003f};
    tc.mx = tc.occ_pt + Vec3f{0.003f, 0.004f, 0.003f};
  }
  tc.out_dir = norm3({tc.ctr.x - arch_ctr.x, 0.0f, tc.ctr.z - arch_ctr.z});
  return tc;
}

void remove_masked_triangles(ProceduralBoneMesh& mesh, const std::vector<uint8_t>& mask) {
  std::vector<uint32_t> kept;
  kept.reserve(mesh.indices.size());
  for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3u) {
    const uint32_t a = mesh.indices[t], b = mesh.indices[t + 1u], c = mesh.indices[t + 2u];
    const int hits = (a < mask.size() ? mask[a] : 0) + (b < mask.size() ? mask[b] : 0) + (c < mask.size() ? mask[c] : 0);
    if (hits >= 2) continue;
    kept.push_back(a); kept.push_back(b); kept.push_back(c);
  }
  mesh.indices.swap(kept);
}

void remove_natural_root_at(ProceduralSkeleton& skel, bool is_lower, const Vec3f& crown_ctr) {
  auto* roots = find_bone_mut(skel, is_lower ? "LowerToothRoots16" : "UpperToothRoots16");
  if (!roots || roots->positions.empty()) return;
  const size_t nv = roots->positions.size() / 3u;
  std::vector<uint8_t> rmask(nv, 0u);
  for (size_t i = 0; i < nv; ++i) {
    const float dx = roots->positions[i * 3u] - crown_ctr.x;
    const float dz = roots->positions[i * 3u + 2u] - crown_ctr.z;
    if (dx * dx + dz * dz < 0.0046f * 0.0046f) rmask[i] = 1u;
  }
  remove_masked_triangles(*roots, rmask);
}

/// Appends a real 3D helically threaded Grade-5 Titanium endosseous dental implant + transmucosal abutment!
void append_threaded_titanium_implant(
    ProceduralBoneMesh& dst, const Vec3f& crest_pt, float root_dir_y, float len_m, float rad_m,
    int n_threads, uint8_t jid) {
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  constexpr int kRings = 56;
  constexpr int kSegs = 28;
  const float abut_h = 0.0028f;
  for (int r = 0; r <= kRings; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRings);
    const float s = -abut_h + u * (len_m + abut_h);
    const float y = crest_pt.y + root_dir_y * s;
    float base_r = rad_m;
    float thread_amp = 0.0f;
    if (s < 0.0f) {
      const float ta = -s / abut_h;
      base_r = rad_m * (0.86f - 0.16f * ta);
    } else {
      const float tb = std::clamp(s / std::max(1e-4f, len_m), 0.0f, 1.0f);
      base_r = rad_m * (1.0f - 0.24f * tb * tb);
      if (tb > 0.88f) {
        const float cap = (tb - 0.88f) / 0.12f;
        base_r *= std::sqrt(std::max(0.02f, 1.0f - cap * cap));
      }
      const float th_env = std::clamp((tb - 0.08f) / 0.08f, 0.0f, 1.0f) * std::clamp((0.88f - tb) / 0.08f, 0.0f, 1.0f);
      thread_amp = 0.00044f * th_env;
    }
    for (int i = 0; i <= kSegs; ++i) {
      const float ang = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
      const float helix = std::sin(ang + (s / std::max(1e-4f, len_m)) * static_cast<float>(n_threads) * 2.0f * kPi);
      const float ridge = std::pow(0.5f + 0.5f * helix, 1.75f);
      const float rad = base_r + thread_amp * ridge;
      dst.positions.push_back(crest_pt.x + std::cos(ang) * rad);
      dst.positions.push_back(y);
      dst.positions.push_back(crest_pt.z + std::sin(ang) * rad);
      dst.vertex_ao.push_back(static_cast<uint8_t>(188u + static_cast<uint8_t>(48.0f * ridge)));
      dst.vertex_joint_id.push_back(jid);
    }
  }
  const int stride = kSegs + 1;
  const bool flip = (root_dir_y > 0.0f);
  for (int r = 0; r < kRings; ++r) {
    for (int i = 0; i < kSegs; ++i) {
      const uint32_t a = base + static_cast<uint32_t>(r * stride + i);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(stride);
      const uint32_t d = c + 1u;
      if (!flip) {
        dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
        dst.indices.push_back(b); dst.indices.push_back(d); dst.indices.push_back(c);
      } else {
        dst.indices.push_back(a); dst.indices.push_back(c); dst.indices.push_back(b);
        dst.indices.push_back(b); dst.indices.push_back(c); dst.indices.push_back(d);
      }
    }
  }
}

/// Appends radiopaque tapered Gutta-Percha root canal obturation cones down into the tooth roots!
void append_endo_gutta_percha(
    ProceduralBoneMesh& dst, const Vec3f& crown_ctr, float root_dir_y, bool is_molar, uint8_t jid) {
  const int n_canals = is_molar ? 2 : 1;
  for (int c = 0; c < n_canals; ++c) {
    const float dz = is_molar ? ((c == 0) ? -0.0022f : 0.0022f) : 0.0f;
    const Vec3f p0{crown_ctr.x, crown_ctr.y, crown_ctr.z + dz};
    const Vec3f p1{crown_ctr.x, crown_ctr.y + root_dir_y * 0.0055f, crown_ctr.z + dz * 1.15f};
    const Vec3f p2{crown_ctr.x, crown_ctr.y + root_dir_y * 0.0115f, crown_ctr.z + dz * 1.25f};
    append_organic_bony_tube(dst, {p0, p1, p2}, {0.00095f, 0.00062f, 0.00030f}, {0.00095f, 0.00062f, 0.00030f}, 10, 220u, jid);
  }
}

/// Emits a conformal prosthetic full-coverage crown cloned directly from one single tooth's crown mesh.
void append_conformal_tooth_crown_shell(
    ProceduralBoneMesh& dst, const ProceduralBoneMesh& enamel, const ToothCluster& tc,
    float inflate_m, uint8_t ao_val, uint8_t jid) {
  const size_t nv = enamel.positions.size() / 3u;
  const bool has_n = (enamel.normals.size() == nv * 3u);
  std::vector<int32_t> vmap(nv, -1);
  for (size_t t = 0; t + 2 < enamel.indices.size(); t += 3u) {
    const uint32_t a = enamel.indices[t], b = enamel.indices[t + 1u], c = enamel.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!tc.mask[a] && !tc.mask[b] && !tc.mask[c]) continue;
    for (uint32_t k : {a, b, c}) {
      if (vmap[k] < 0) {
        vmap[k] = static_cast<int32_t>(dst.positions.size() / 3u);
        const Vec3f vn = has_n ? norm3({enamel.normals[k * 3u], enamel.normals[k * 3u + 1u], enamel.normals[k * 3u + 2u]})
                               : norm3(Vec3f{enamel.positions[k * 3u], enamel.positions[k * 3u + 1u], enamel.positions[k * 3u + 2u]} - tc.ctr);
        dst.positions.push_back(enamel.positions[k * 3u + 0u] + vn.x * inflate_m);
        dst.positions.push_back(enamel.positions[k * 3u + 1u] + vn.y * inflate_m);
        dst.positions.push_back(enamel.positions[k * 3u + 2u] + vn.z * inflate_m);
        dst.vertex_ao.push_back(ao_val);
        dst.vertex_joint_id.push_back(jid);
      }
      dst.indices.push_back(static_cast<uint32_t>(vmap[k]));
    }
  }
}

/// Evaluates clinical & biomechanical impact for a single SkeletalPathologySpec layer.
PathologyBiomechImpact eval_single_pathology_layer(
    const BodyGenome& g, const SkeletalPathologySpec& sp) noexcept {
  PathologyBiomechImpact r{};
  r.kind = sp.kind;
  const double sev = std::clamp(sp.severity_01, 0.0, 1.0);
  const bool is_female = (g.sex == BiologicalSex::Female);
  const double age = g.age_years;

  const double age_t_drop = std::clamp((age - 30.0) / 55.0, 0.0, 1.2) * (is_female ? 2.1 : 1.35);
  r.bmd_t_score = 0.35 - age_t_drop;
  r.mean_cortical_hu = 1380.0 - 240.0 * std::clamp((age - 32.0) / 58.0, 0.0, 1.0);

  if (r.kind == SkeletalPathologyKind::Healthy || sev <= 1e-4) {
    r.effective_severity_01 = 0.0;
    return r;
  }
  r.effective_severity_01 = sev;
  r.active_layer_count = 1u;

  switch (r.kind) {
    case SkeletalPathologyKind::OsteosarcomaDistalFemur: {
      const double young_peak = std::exp(-std::pow((age - 20.0) / 8.5, 2.0)) * 3.1;
      const double elder_peak = std::exp(-std::pow((age - 68.0) / 14.0, 2.0)) * 2.4;
      const double sex_mult = is_female ? 0.86 : 1.16;
      r.annual_incidence_per_million = (1.1 + young_peak + elder_peak) * sex_mult;
      r.adult_prevalence_pct = r.annual_incidence_per_million * 0.00045;
      r.femur_strength_factor = std::clamp(1.0 - 0.72 * sev, 0.24, 1.0);
      r.tibia_strength_factor = 1.0 - 0.08 * sev;
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.42 * sev, 0.48, 1.0);
      r.mirels_score = static_cast<int>(std::lround(7.0 + 4.0 * sev));
      r.affects_right_femur = true;
      r.clinical_name = "Osteosarcoma (Distal Femur)";
      r.icd11_code = "2B51.0";
      r.radiographic_hallmark =
          "Metaphyseal cortical destruction, radial sunburst periosteal spicules, Codman's triangle & cloudy osteoid matrix";
      r.pmid_references = "PMID:36481668, PMID:17244349, PMID:20213383";
      break;
    }
    case SkeletalPathologyKind::OsteosarcomaProximalTibia: {
      const double young_peak = std::exp(-std::pow((age - 20.0) / 8.5, 2.0)) * 1.4;
      const double elder_peak = std::exp(-std::pow((age - 68.0) / 14.0, 2.0)) * 1.0;
      const double sex_mult = is_female ? 0.86 : 1.16;
      r.annual_incidence_per_million = (0.55 + young_peak + elder_peak) * sex_mult;
      r.adult_prevalence_pct = r.annual_incidence_per_million * 0.00045;
      r.tibia_strength_factor = std::clamp(1.0 - 0.70 * sev, 0.26, 1.0);
      r.femur_strength_factor = 1.0 - 0.08 * sev;
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.38 * sev, 0.52, 1.0);
      r.mirels_score = static_cast<int>(std::lround(7.0 + 4.0 * sev));
      r.affects_right_tibia = true;
      r.clinical_name = "Osteosarcoma (Proximal Tibia)";
      r.icd11_code = "2B51.0";
      r.radiographic_hallmark =
          "Proximal tibial metaphyseal breach, aggressive sunburst periosteal reaction & Codman's triangle";
      r.pmid_references = "PMID:36481668, PMID:17244349";
      break;
    }
    case SkeletalPathologyKind::MultipleMyelomaLytic: {
      const double age_factor = (age < 40.0) ? 0.06 : std::clamp((age - 38.0) / 34.0, 0.08, 1.85);
      r.annual_incidence_per_million = 66.0 * age_factor * (is_female ? 0.85 : 1.15);
      r.adult_prevalence_pct = r.annual_incidence_per_million * 0.00055;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.62 * sev, 0.34, 1.0);
      r.femur_strength_factor = std::clamp(1.0 - 0.50 * sev, 0.44, 1.0);
      r.tibia_strength_factor = std::clamp(1.0 - 0.34 * sev, 0.60, 1.0);
      r.cortical_thickness_factor = std::clamp(1.0 - 0.32 * sev, 0.55, 1.0);
      r.bmd_t_score -= 1.6 * sev;
      r.mean_cortical_hu -= 290.0 * sev;
      r.mirels_score = static_cast<int>(std::lround(7.0 + 4.0 * sev));
      r.affects_cranium = true;
      r.affects_spine = true;
      r.affects_right_femur = true;
      r.clinical_name = "Multiple Myeloma (Osteolytic)";
      r.icd11_code = "2A83.1";
      r.radiographic_hallmark =
          "Multiple sharp punched-out osteolytic lesions ('raindrop skull'), vertebral collapse, absent reactive sclerosis";
      r.pmid_references = "PMID:38468661, PMID:29429912, PMID:40956405";
      break;
    }
    case SkeletalPathologyKind::OsteoporosisSevere: {
      const double age_prev = (age < 45.0) ? 0.4 : (is_female ? (2.5 + 0.68 * (age - 45.0)) : (1.2 + 0.30 * (age - 45.0)));
      r.adult_prevalence_pct = std::clamp(age_prev, 0.2, 46.0);
      r.annual_incidence_per_million = r.adult_prevalence_pct * 850.0;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.60 * sev, 0.36, 1.0);
      r.femur_strength_factor = std::clamp(1.0 - 0.54 * sev, 0.42, 1.0);
      r.tibia_strength_factor = std::clamp(1.0 - 0.40 * sev, 0.55, 1.0);
      r.spinal_rom_factor = std::clamp(1.0 - 0.28 * sev, 0.68, 1.0);
      r.cortical_thickness_factor = std::clamp(1.0 - 0.48 * sev, 0.45, 1.0);
      r.bmd_t_score = std::min(r.bmd_t_score, -2.5) - 1.3 * sev;
      r.mean_cortical_hu -= 440.0 * sev;
      r.affects_spine = true;
      r.affects_right_femur = true;
      r.clinical_name = "Severe Osteoporosis (WHO T <= -2.5)";
      r.icd11_code = "FB83.1";
      r.radiographic_hallmark =
          "Marked cortical thinning, trabecular rarefaction ('picture-frame' vertebrae) & thoracic wedge compression fractures";
      r.pmid_references = "PMID:38107796, PMID:33454384, PMID:27446290";
      break;
    }
    case SkeletalPathologyKind::AdultScoliosis: {
      const double cobb = std::clamp((sp.cobb_angle_deg > 1.0) ? sp.cobb_angle_deg : (12.0 + 48.0 * sev), 0.0, 65.0);
      const double c_norm = cobb / 60.0;
      r.adult_prevalence_pct = (age > 55.0) ? 14.5 : 4.2;
      r.annual_incidence_per_million = 1600.0;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.24 * c_norm, 0.72, 1.0);
      r.spinal_rom_factor = std::clamp(1.0 - 0.35 * c_norm, 0.58, 1.0);
      r.affects_spine = true;
      r.clinical_name = "Adult Scoliosis (3D Coronal + Axial Curve)";
      r.icd11_code = "FA70.0";
      r.radiographic_hallmark =
          "3D coronal S-curve (Cobb >= 10 deg), coupled vertebral axial rotation, rib hump & asymmetric disc shear";
      r.pmid_references = "PMID:27630444, PMID:31828343";
      break;
    }
    case SkeletalPathologyKind::AnkylosingSpondylitis: {
      const bool n_eu = (g.ancestry == AncestryCluster::NorthernNortheasternEuropean);
      r.adult_prevalence_pct = (n_eu ? 0.92 : 0.38) * (is_female ? 0.65 : 1.35);
      r.annual_incidence_per_million = n_eu ? 72.0 : 32.0;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.44 * sev, 0.52, 1.0);
      r.spinal_rom_factor = std::clamp(1.0 - 0.82 * sev, 0.14, 1.0);
      r.bmd_t_score -= 0.95 * sev;
      r.affects_spine = true;
      r.clinical_name = "Ankylosing Spondylitis ('Bamboo Spine')";
      r.icd11_code = "FA92.0";
      r.radiographic_hallmark =
          "Marginal syndesmophyte ossification bridging intervertebral discs ('bamboo spine'), SI fusion & rigid kyphosis";
      r.pmid_references = "PMID:19299108, PMID:10875317, PMID:33826929";
      break;
    }
    case SkeletalPathologyKind::OsteoarthritisHipKnee: {
      r.adult_prevalence_pct = std::clamp((age < 40.0) ? 1.2 : (3.0 + 0.52 * (age - 40.0)), 1.0, 34.0);
      r.annual_incidence_per_million = 4800.0;
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.52 * sev, 0.42, 1.0);
      r.mean_cortical_hu += 165.0 * sev;
      r.affects_right_femur = true;
      r.affects_right_tibia = true;
      r.clinical_name = "Hip & Knee Osteoarthritis (Coxarthrosis)";
      r.icd11_code = "FA00.0";
      r.radiographic_hallmark =
          "Periarticular marginal osteophytes, asymmetric joint space narrowing & dense subchondral sclerosis";
      r.pmid_references = "PMID:35672094, PMID:8978176, PMID:24971870";
      break;
    }
    case SkeletalPathologyKind::PagetsDiseaseTibia: {
      r.adult_prevalence_pct = (age < 45.0) ? 0.08 : std::clamp(0.4 + 0.09 * (age - 45.0), 0.1, 4.5);
      r.annual_incidence_per_million = (age < 45.0) ? 15.0 : 180.0;
      r.tibia_strength_factor = std::clamp(1.0 - 0.36 * sev, 0.58, 1.0);
      r.femur_strength_factor = std::clamp(1.0 - 0.18 * sev, 0.78, 1.0);
      r.mean_cortical_hu += 120.0 * sev;
      r.affects_right_tibia = true;
      r.clinical_name = "Paget's Disease of Bone ('Saber Shin')";
      r.icd11_code = "FB85.0";
      r.radiographic_hallmark =
          "Anterior-lateral 'saber shin' tibial bowing, cortical hypertrophy, coarse trabeculae & mosaic woven bone";
      r.pmid_references = "PMID:27252741";
      break;
    }
    case SkeletalPathologyKind::DentalCaries: {
      const int stage = (sp.caries_icdas_stage > 0u)
                            ? static_cast<int>(std::min<uint8_t>(6u, sp.caries_icdas_stage))
                            : static_cast<int>(std::clamp(std::lround(1.0 + 5.0 * sev), 1l, 6l));
      r.icdas_stage = stage;
      r.adult_prevalence_pct = std::clamp(33.5 + 0.16 * std::max(0.0, age - 18.0), 33.0, 45.0);
      r.annual_incidence_per_million = 68000.0;
      const double s_norm = static_cast<double>(stage - 1) / 5.0;
      r.bite_force_factor = std::clamp(1.0 - 0.56 * s_norm * s_norm - 0.06 * s_norm, 0.38, 1.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Dental Caries (Adult Permanent Dentition)";
      r.icd11_code = "DA08.0";
      r.radiographic_hallmark =
          "Radiolucent enamel-dentin demineralization cone flaring laterally at DEJ (ICDAS 1-6), occlusal/proximal cavitation & periapical osteolysis";
      r.pmid_references = "PMID:38450159, PMID:29800639, PMID:31774207, PMID:29422476, PMID:11680189";
      break;
    }
    case SkeletalPathologyKind::EwingSarcomaDiaphysis: {
      const double young_bias = std::exp(-std::pow((age - 20.0) / 10.0, 2.0)) * 1.4;
      r.annual_incidence_per_million = (0.35 + young_bias) * (is_female ? 0.80 : 1.25);
      r.adult_prevalence_pct = r.annual_incidence_per_million * 0.00035;
      r.femur_strength_factor = std::clamp(1.0 - 0.68 * sev, 0.28, 1.0);
      r.mirels_score = static_cast<int>(std::lround(7.0 + 4.0 * sev));
      r.affects_right_femur = true;
      r.clinical_name = "Ewing Sarcoma (Femoral Diaphysis)";
      r.icd11_code = "2B52";
      r.radiographic_hallmark =
          "Permeative diaphyseal moth-eaten lysis with classic concentric 'onion-skin' lamellar periosteal reaction";
      r.pmid_references = "PMID:34555622";
      break;
    }
    case SkeletalPathologyKind::OsteochondromaExostosis: {
      r.adult_prevalence_pct = 1.8;
      r.annual_incidence_per_million = 260.0;
      r.femur_strength_factor = std::clamp(1.0 - 0.06 * sev, 0.90, 1.0);
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.14 * sev, 0.82, 1.0);
      r.mirels_score = 4;  // Benign exostosis — low fracture score
      r.affects_right_femur = true;
      r.clinical_name = "Osteochondroma (Benign Exostosis)";
      r.icd11_code = "2E83.0";
      r.radiographic_hallmark =
          "Pedunculated bony stalk continuous with cortex & medulla pointing away from knee joint, capped by hyaline cartilage";
      r.pmid_references = "PMID:33608568";
      break;
    }
    case SkeletalPathologyKind::CranialOsteoma: {
      r.adult_prevalence_pct = 0.85;
      r.annual_incidence_per_million = 110.0;
      r.mean_cortical_hu += 60.0 * sev;
      r.affects_cranium = true;
      r.clinical_name = "Cranial Ivory Osteoma (Frontal Vault)";
      r.icd11_code = "2E83.1";
      r.radiographic_hallmark =
          "Well-circumscribed dense ivory sessile cortical bone dome (~1750 HU) on outer frontal table";
      r.pmid_references = "PMID:32879901";
      break;
    }
    case SkeletalPathologyKind::ChondrosarcomaPelvis: {
      const double age_f = (age < 35.0) ? 0.25 : std::clamp((age - 30.0) / 35.0, 0.3, 1.8);
      r.annual_incidence_per_million = 2.4 * age_f * (is_female ? 0.88 : 1.14);
      r.adult_prevalence_pct = r.annual_incidence_per_million * 0.0005;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.34 * sev, 0.58, 1.0);
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.38 * sev, 0.54, 1.0);
      r.mirels_score = static_cast<int>(std::lround(7.0 + 3.0 * sev));
      r.clinical_name = "Chondrosarcoma (Pelvic Iliac Wing)";
      r.icd11_code = "2B50";
      r.radiographic_hallmark =
          "Expansile lobulated pelvic chondroid mass with classic 'rings-and-arcs' popcorn calcifications & endosteal scalloping";
      r.pmid_references = "PMID:35110742";
      break;
    }
    case SkeletalPathologyKind::DentalPlaqueAndCalculus: {
      const double plq = (sp.plaque_index_01 > 1e-3) ? sp.plaque_index_01 : std::clamp(0.35 + 0.65 * sev, 0.0, 1.0);
      const int cgrade = (sp.calculus_grade_0to3 > 0u)
                             ? static_cast<int>(sp.calculus_grade_0to3)
                             : static_cast<int>(std::clamp(std::lround(1.0 + 2.0 * sev), 1l, 3l));
      const double perio = (sp.periodontal_bone_loss_01 > 1e-3)
                               ? sp.periodontal_bone_loss_01
                               : std::clamp((sev - 0.35) / 0.65, 0.0, 1.0);
      r.dental_plaque_index_01 = plq;
      r.dental_calculus_grade = cgrade;
      r.periodontal_bone_loss_mm = 4.8 * perio;
      r.bite_force_factor = std::clamp(1.0 - 0.24 * perio, 0.72, 1.0);
      r.adult_prevalence_pct = std::clamp(58.0 + 0.42 * std::max(0.0, age - 18.0), 55.0, 88.0);
      r.annual_incidence_per_million = 190000.0;
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Dental Plaque Biofilm & Mineralized Calculus (Tartar)";
      r.icd11_code = "DA08.1";
      r.radiographic_hallmark =
          "Radiopaque supragingival/subgingival tartar spurs (960 HU) heaviest on lingual lower incisors (Wharton duct) & buccal upper molars (Stensen duct) + horizontal alveolar crest resorption";
      r.pmid_references = "PMID:34688082, PMID:30973612";
      break;
    }
    case SkeletalPathologyKind::EnamelHypoplasiaFluorosis: {
      r.adult_prevalence_pct = 12.5;
      r.annual_incidence_per_million = 2400.0;
      r.bite_force_factor = std::clamp(1.0 - 0.12 * sev, 0.85, 1.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Enamel Hypoplasia & Dental Fluorosis";
      r.icd11_code = "DA07.0";
      r.radiographic_hallmark =
          "Horizontal developmental enamel pitting bands, thin hypoplastic labial enamel & mottled hypomineralized striations";
      r.pmid_references = "PMID:31522460";
      break;
    }
    case SkeletalPathologyKind::CervicalRibC7: {
      r.adult_prevalence_pct = is_female ? 1.1 : 0.65;
      r.annual_incidence_per_million = 0.0;  // Congenital variant
      r.has_congenital_anomaly = true;
      r.affects_spine = true;
      r.clinical_name = "Congenital C7 Cervical Rib (Supernumerary)";
      r.icd11_code = "LB73.2";
      r.radiographic_hallmark =
          "Supernumerary bony rib articulating with C7 transverse process projecting anterolaterally toward 1st rib (thoracic outlet site)";
      r.pmid_references = "PMID:30143254";
      break;
    }
    case SkeletalPathologyKind::PectusExcavatum: {
      r.adult_prevalence_pct = is_female ? 0.14 : 0.42;
      r.haller_index = 2.6 + 2.9 * sev;  // Normal ~2.5; severe funnel chest up to 5.5!
      r.has_congenital_anomaly = true;
      r.clinical_name = "Pectus Excavatum (Congenital Funnel Chest)";
      r.icd11_code = "LB73.0";
      r.radiographic_hallmark =
          "Posterior depression of inferior sternum & costal cartilages 4-7 with elevated Haller Index (>3.25)";
      r.pmid_references = "PMID:32127149";
      break;
    }
    case SkeletalPathologyKind::PectusCarinatum: {
      r.adult_prevalence_pct = is_female ? 0.05 : 0.16;
      r.haller_index = std::max(1.65, 2.5 - 0.72 * sev);
      r.has_congenital_anomaly = true;
      r.clinical_name = "Pectus Carinatum (Congenital Pigeon Chest)";
      r.icd11_code = "LB73.1";
      r.radiographic_hallmark =
          "Anterior keel-like protrusion of sternal gladiolus & adjacent costal cartilages 4-7";
      r.pmid_references = "PMID:32127149";
      break;
    }
    case SkeletalPathologyKind::LumbosacralTransitionalL5: {
      r.adult_prevalence_pct = 9.8;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.12 * sev, 0.85, 1.0);
      r.spinal_rom_factor = std::clamp(1.0 - 0.16 * sev, 0.80, 1.0);
      r.has_congenital_anomaly = true;
      r.affects_spine = true;
      r.clinical_name = "L5 Sacralization / Bertolotti's Syndrome (LSTV)";
      r.icd11_code = "LB74.2";
      r.radiographic_hallmark =
          "Hypertrophied spatulate L5 transverse process forming Castellvi Type II/III neo-arthrosis with sacral ala";
      r.pmid_references = "PMID:33319956";
      break;
    }
    case SkeletalPathologyKind::PolydactylyHand: {
      r.adult_prevalence_pct = 0.12;
      r.has_congenital_anomaly = true;
      r.clinical_name = "Congenital Hand Polydactyly (Postaxial 6th Ray)";
      r.icd11_code = "LB78";
      r.radiographic_hallmark =
          "Articulated supernumerary 6th postaxial finger ray (proximal, middle & distal phalanx) on ulnar 5th metacarpal border";
      r.pmid_references = "PMID:31987442";
      break;
    }
    case SkeletalPathologyKind::RadialLongitudinalHypoplasia: {
      r.adult_prevalence_pct = 0.008;
      r.has_congenital_anomaly = true;
      r.clinical_name = "Congenital Radial Longitudinal Hypoplasia";
      r.icd11_code = "LB99";
      r.radiographic_hallmark =
          "Hypoplastic shortened radius (-35% length/caliber) with compensatory ulnar hypertrophy/bowing & radial wrist deviation";
      r.pmid_references = "PMID:29880241";
      break;
    }
    case SkeletalPathologyKind::DevelopmentalHipDysplasia: {
      r.adult_prevalence_pct = is_female ? 1.4 : 0.45;
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.28 * sev, 0.68, 1.0);
      r.femur_strength_factor = std::clamp(1.0 - 0.14 * sev, 0.82, 1.0);
      r.has_congenital_anomaly = true;
      r.affects_right_femur = true;
      r.clinical_name = "Developmental Dysplasia of the Hip (Adult DDH)";
      r.icd11_code = "LB74.4";
      r.radiographic_hallmark =
          "Shallow steep dysplastic acetabular roof (reduced lateral center-edge angle <20 deg) & coxa valga femoral neck";
      r.pmid_references = "PMID:33507944";
      break;
    }
    case SkeletalPathologyKind::HalluxValgusDeformity: {
      r.adult_prevalence_pct = std::clamp((is_female ? 24.0 : 9.5) + 0.25 * std::max(0.0, age - 25.0), 8.0, 42.0);
      r.hallux_valgus_deg = 14.0 + 28.0 * sev;
      r.has_congenital_anomaly = true;
      r.clinical_name = "Hallux Valgus Deformity (Bunion + MT1 Varus)";
      r.icd11_code = "FA31.0";
      r.radiographic_hallmark =
          "Metatarsus primus varus (IMA > 15 deg), medial 1st metatarsal head bunion exostosis & lateral hallux valgus deviation (HVA 20-42 deg)";
      r.pmid_references = "PMID:34156822";
      break;
    }
    case SkeletalPathologyKind::DentalDeepCavityAndPus: {
      r.icdas_stage = 6;
      r.has_purulent_abscess = true;
      r.bite_force_factor = std::clamp(1.0 - 0.62 * sev, 0.32, 1.0);
      r.adult_prevalence_pct = 8.4;
      r.annual_incidence_per_million = 14500.0;
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Deep Carious Cavity & Purulent Periapical Abscess";
      r.icd11_code = "DA09.6";
      r.radiographic_hallmark =
          "Deep coronal cavitation breaching pulp chamber with intradental pus accumulation, radiolucent periapical abscess halo (~22 HU) & cortical sinus tract";
      r.pmid_references = "PMID:34157305, PMID:29422476";
      break;
    }
    case SkeletalPathologyKind::DentalRestorativeFilling: {
      r.dental_restoration_count = sp.bilateral ? 2u : 1u;
      r.bite_force_factor = 0.96;
      r.adult_prevalence_pct = std::clamp(48.0 + 0.55 * std::max(0.0, age - 18.0), 45.0, 92.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = (sp.restoration_material == DentalRestorationMaterial::CompositeResin)
                            ? "Dental Composite Resin Filling (Nanoceramic)"
                            : "Dental Silver Amalgam Filling (Class I/II)";
      r.icd11_code = "QA01.2";
      r.radiographic_hallmark = (sp.restoration_material == DentalRestorationMaterial::CompositeResin)
                                    ? "Conformal tooth-colored moderately radiopaque composite restoration (~1450 HU) flush in prepared crown fossa"
                                    : "Sharply demarcated ultra-radiopaque metallic silver-mercury amalgam filling (~8500 HU) within prepared occlusal cavity";
      r.pmid_references = "PMID:33851506";
      break;
    }
    case SkeletalPathologyKind::DentalCrownAndBridge: {
      r.dental_restoration_count = sp.include_fixed_bridge ? 3u : 1u;
      r.bite_force_factor = sp.include_fixed_bridge ? 0.92 : 0.97;
      r.adult_prevalence_pct = std::clamp(12.0 + 0.68 * std::max(0.0, age - 25.0), 8.0, 58.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = sp.include_fixed_bridge
                            ? "3-Unit Fixed Dental Bridge & Prosthetic Crowns"
                            : ((sp.restoration_material == DentalRestorationMaterial::GoldAlloy)
                                   ? "Full-Coverage 18k Gold Dental Crown"
                                   : "Monolithic Zirconia Ceramic Dental Crown");
      r.icd11_code = "QA01.3";
      r.radiographic_hallmark =
          "High-attenuation full-coverage prosthetic crown shell (3200-14000 HU), rigid interproximal bridge connectors & optional radiopaque gutta-percha root canal cones";
      r.pmid_references = "PMID:34218886";
      break;
    }
    case SkeletalPathologyKind::DentalImplantFixture: {
      r.dental_restoration_count = sp.bilateral ? 2u : 1u;
      r.bite_force_factor = 0.95;
      r.adult_prevalence_pct = std::clamp(2.5 + 0.28 * std::max(0.0, age - 30.0), 1.5, 19.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Endosseous Titanium Dental Implant & Ceramic Crown";
      r.icd11_code = "QA01.4";
      r.radiographic_hallmark =
          "Ultra-crisp radiopaque helically threaded Grade-5 Titanium screw (~4800 HU) osseointegrated in alveolar bone supporting a zirconia crown";
      r.pmid_references = "PMID:32629164";
      break;
    }
    case SkeletalPathologyKind::DentalAttritionBruxism: {
      r.dental_wear_mm = 0.8 + 2.4 * sev;
      r.bite_force_factor = std::clamp(1.0 + 0.14 * sev, 1.0, 1.18);
      r.adult_prevalence_pct = std::clamp(16.0 + 0.35 * std::max(0.0, age - 20.0), 14.0, 48.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Occlusal Attrition & Bruxism Tooth Wear";
      r.icd11_code = "DA08.2";
      r.radiographic_hallmark =
          "Flattened incisal/occlusal wear facets shortening crown height by 0.8-3.2 mm with bull's-eye exposed amber secondary dentin plateaus";
      r.pmid_references = "PMID:31541664";
      break;
    }
    case SkeletalPathologyKind::DentalExtrinsicStaining: {
      r.dental_stain_index_01 = sev;
      r.adult_prevalence_pct = 26.5;
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Smoker's Tar & Chromogenic Extrinsic Tooth Staining";
      r.icd11_code = "DA07.0";
      r.radiographic_hallmark =
          "Smooth dark brown-black nicotine/tar and coffee chromogen staining concentrated along lingual necks, interproximal crevices & molar fissures (radiolucent)";
      r.pmid_references = "PMID:29577234";
      break;
    }
    case SkeletalPathologyKind::DentalToothLossEdentulism: {
      r.bite_force_factor = std::clamp(1.0 - 0.18 * sev, 0.72, 1.0);
      r.adult_prevalence_pct = std::clamp(6.0 + 0.85 * std::max(0.0, age - 25.0), 4.0, 62.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Adult Tooth Loss / Partial Edentulism";
      r.icd11_code = "DA0A.0";
      r.radiographic_hallmark =
          "Absent permanent tooth crown & root with concave post-extraction alveolar ridge resorption";
      r.pmid_references = "PMID:32167891";
      break;
    }
    default:
      break;
  }
  return r;
}

/// Applies ONE SkeletalPathologySpec layer onto `skel` (called iteratively for multi-layer composition!).
void apply_single_pathology_layer(
    ProceduralSkeleton& skel, const BodyGenome& genome, const SkeletalPathologySpec& sp) {
  const auto imp = eval_single_pathology_layer(genome, sp);
  if (imp.kind == SkeletalPathologyKind::Healthy || imp.effective_severity_01 <= 1e-4) return;
  const float sev = static_cast<float>(imp.effective_severity_01);

  switch (imp.kind) {
    case SkeletalPathologyKind::OsteosarcomaDistalFemur: {
      synthesize_long_bone_osteosarcoma(
          skel, "Femur_R", "OsteosarcomaFemur_R_Sunburst", "OsteolyticFemur_R_Core",
          0.25f, sev, static_cast<uint8_t>(RigJointId::ThighR));
      if (sp.bilateral) {
        synthesize_long_bone_osteosarcoma(
            skel, "Femur_L", "OsteosarcomaFemur_L_Sunburst", "OsteolyticFemur_L_Core",
            0.25f, sev, static_cast<uint8_t>(RigJointId::ThighL));
      }
      break;
    }
    case SkeletalPathologyKind::OsteosarcomaProximalTibia: {
      synthesize_long_bone_osteosarcoma(
          skel, "Tibia_R", "OsteosarcomaTibia_R_Sunburst", "OsteolyticTibia_R_Core",
          0.77f, sev, static_cast<uint8_t>(RigJointId::LowerLegR));
      break;
    }
    case SkeletalPathologyKind::MultipleMyelomaLytic: {
      std::vector<ProceduralBoneMesh> lesions;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::CorticalBone) continue;
        p.hounsfield_units = std::max(720.0f, p.hounsfield_units - 280.0f * sev);
        const bool is_skull = (p.name == "Head" || p.name == "FrontalBone" || p.name.rfind("Parietal_", 0) == 0);
        const bool is_pelvis = (p.name == "Pelvis_L" || p.name == "Pelvis_R");
        const bool is_femur = (p.name == "Femur_R" || (sp.bilateral && p.name == "Femur_L"));
        if (!is_skull && !is_pelvis && !is_femur) continue;

        const auto bb = compute_bone_bbox(p);
        const int n_foci = is_skull ? 14 : (is_pelvis ? 6 : 5);
        std::vector<std::pair<Vec3f, float>> foci;
        foci.reserve(static_cast<size_t>(n_foci));
        const size_t nv = p.positions.size() / 3u;
        if (nv < 64u) continue;
        for (int k = 0; k < n_foci; ++k) {
          const uint32_t seed = static_cast<uint32_t>(k * 97 + (is_skull ? 11 : (is_pelvis ? 33 : 55)));
          const size_t vi = static_cast<size_t>(det_hash(seed) * static_cast<float>(nv - 1u));
          const Vec3f fc{p.positions[vi * 3u], p.positions[vi * 3u + 1u], p.positions[vi * 3u + 2u]};
          if (is_skull && fc.y < bb.ctr.y - 0.015f) continue;
          const float rad = (0.0045f + 0.0065f * det_hash(seed + 7u)) * (0.65f + 0.55f * sev);
          foci.push_back({fc, rad});
        }
        for (size_t i = 0; i < nv; ++i) {
          const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          const Vec3f vn{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]};
          for (const auto& [fc, rad] : foci) {
            const float d = len3(vp - fc);
            if (d < rad) {
              const float t = 1.0f - (d / rad);
              const float depth = (0.0038f * sev) * (t * t);
              p.positions[i * 3u + 0u] -= vn.x * depth;
              p.positions[i * 3u + 1u] -= vn.y * depth;
              p.positions[i * 3u + 2u] -= vn.z * depth;
              if (p.vertex_ao.size() == nv) p.vertex_ao[i] = static_cast<uint8_t>(std::min<int>(p.vertex_ao[i], 70));
            }
          }
        }
        recompute_mesh_normals(p);

        ProceduralBoneMesh lm;
        lm.fma_id = "ICD11:2A83_LYTIC";
        lm.name = is_skull ? "OsteolyticCranium_Raindrop"
                           : (is_pelvis ? "OsteolyticPelvis_Lesions" : "OsteolyticFemur_R_Lesions");
        lm.material = BoneMaterialKind::OsteolyticLesion;
        lm.hounsfield_units = 42.0f;
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(p.name));
        for (size_t k = 0; k < foci.size(); ++k) {
          const float r = foci[k].second * 0.72f;
          append_lobulated_mass(lm, foci[k].first, {r, r, r}, 10, 14, 0.10f, 80u, jid, static_cast<uint32_t>(500u + k));
        }
        recompute_mesh_normals(lm);
        if (!lm.indices.empty()) lesions.push_back(std::move(lm));
      }
      for (auto& lm : lesions) skel.parts.push_back(std::move(lm));
      break;
    }
    case SkeletalPathologyKind::OsteoporosisSevere: {
      for (auto& p : skel.parts) {
        if (p.material == BoneMaterialKind::CorticalBone) {
          p.hounsfield_units = std::max(640.0f, p.hounsfield_units - 440.0f * sev);
        }
        const bool is_mid_thoracic =
            (p.name == "T6" || p.name == "T7" || p.name == "T8" || p.name == "T9" || p.name == "T10" || p.name == "T11");
        if (!is_mid_thoracic) continue;
        const auto bb = compute_bone_bbox(p);
        const float z_span = std::max(0.015f, bb.mx.z - bb.mn.z);
        const size_t nv = p.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float z_ant = std::clamp((p.positions[i * 3u + 2u] - bb.ctr.z) / (0.5f * z_span), 0.0f, 1.0f);
          const float y_rel = p.positions[i * 3u + 1u] - bb.ctr.y;
          p.positions[i * 3u + 1u] = bb.ctr.y + y_rel * (1.0f - 0.34f * sev * z_ant);
        }
        recompute_mesh_normals(p);
      }
      break;
    }
    case SkeletalPathologyKind::AdultScoliosis: {
      const float cobb = static_cast<float>(std::clamp(
          (sp.cobb_angle_deg > 1.0) ? sp.cobb_angle_deg : (14.0 + 44.0 * sev), 0.0, 65.0));
      const float cobb_rad = cobb * (kPi / 180.0f);
      float y_lo = 1e9f, y_hi = -1e9f;
      for (const auto& p : skel.parts) {
        if (p.name == "L5" || p.name == "T1") {
          const auto bb = compute_bone_bbox(p);
          y_lo = std::min(y_lo, bb.ctr.y);
          y_hi = std::max(y_hi, bb.ctr.y);
        }
      }
      if (y_hi <= y_lo + 0.10f) { y_lo = 0.02f; y_hi = 0.48f; }
      const float sp_h = y_hi - y_lo;
      for (auto& p : skel.parts) {
        const bool is_spine_or_rib =
            (p.name.size() >= 2 && (p.name[0] == 'T' || p.name[0] == 'L') && p.name[1] >= '1' && p.name[1] <= '9') ||
            p.name == "IntervertebralDiscs23" || p.name.rfind("Rib", 0) == 0 || p.name == "Sternum";
        if (!is_spine_or_rib) continue;
        const size_t nv = p.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float y = p.positions[i * 3u + 1u];
          const float u = std::clamp((y - y_lo) / sp_h, 0.0f, 1.0f);
          const float s_wave = -std::sin(u * 2.0f * kPi) * 0.55f + std::sin(u * kPi) * 0.45f;
          const float dx = s_wave * (0.072f * cobb_rad);
          const float rot_y = s_wave * (0.42f * cobb_rad);
          const float cr = std::cos(rot_y), sr = std::sin(rot_y);
          const float x = p.positions[i * 3u];
          const float z = p.positions[i * 3u + 2u];
          p.positions[i * 3u + 0u] = x * cr - z * sr + dx;
          p.positions[i * 3u + 2u] = x * sr + z * cr;
        }
        recompute_mesh_normals(p);
      }
      break;
    }
    case SkeletalPathologyKind::AnkylosingSpondylitis: {
      static constexpr const char* kChain[] = {
          "L5", "L4", "L3", "L2", "L1", "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
      };
      std::vector<std::pair<std::string, BoneBBox>> verts;
      for (const char* vn : kChain) {
        for (const auto& p : skel.parts) {
          if (p.name == vn) { verts.push_back({vn, compute_bone_bbox(p)}); break; }
        }
      }
      for (auto& p : skel.parts) {
        if (p.material == BoneMaterialKind::IntervertebralDisc) {
          p.material = BoneMaterialKind::SyndesmophyteOssification;
          p.hounsfield_units = 980.0f + 420.0f * sev;
        }
      }
      ProceduralBoneMesh bridges_l, bridges_t;
      bridges_l.fma_id = "ICD11:FA92_BAMBOO_L"; bridges_l.name = "SyndesmophyteLumbar_Bamboo";
      bridges_l.material = BoneMaterialKind::SyndesmophyteOssification; bridges_l.hounsfield_units = 1320.0f;
      bridges_t.fma_id = "ICD11:FA92_BAMBOO_T"; bridges_t.name = "SyndesmophyteThoracic_Bamboo";
      bridges_t.material = BoneMaterialKind::SyndesmophyteOssification; bridges_t.hounsfield_units = 1320.0f;
      for (size_t k = 0; k + 1 < verts.size(); ++k) {
        const auto& b0 = verts[k].second;
        const auto& b1 = verts[k + 1u].second;
        const bool is_lumbar = (verts[k].first[0] == 'L');
        const float rx = (is_lumbar ? 0.023f : 0.017f) * (1.0f + 0.14f * sev);
        const float rz = (is_lumbar ? 0.018f : 0.015f) * (1.0f + 0.14f * sev);
        const Vec3f c0{b0.ctr.x, b0.ctr.y, b0.ctr.z + 0.010f};
        const Vec3f c1{b1.ctr.x, b1.ctr.y, b1.ctr.z + 0.010f};
        append_syndesmophyte_ring(
            is_lumbar ? bridges_l : bridges_t, c0, c1, rx, rz, 0.16f * sev, 18,
            static_cast<uint8_t>(is_lumbar ? RigJointId::Lumbar : RigJointId::Thorax));
      }
      recompute_mesh_normals(bridges_l);
      recompute_mesh_normals(bridges_t);
      if (!bridges_l.indices.empty()) skel.parts.push_back(std::move(bridges_l));
      if (!bridges_t.indices.empty()) skel.parts.push_back(std::move(bridges_t));
      break;
    }
    case SkeletalPathologyKind::OsteoarthritisHipKnee: {
      std::vector<ProceduralBoneMesh> spurs;
      for (auto& p : skel.parts) {
        const bool is_fem = (p.name == "Femur_R" || (sp.bilateral && p.name == "Femur_L"));
        const bool is_tib = (p.name == "Tibia_R" || (sp.bilateral && p.name == "Tibia_L"));
        if (!is_fem && !is_tib) continue;
        p.hounsfield_units += 165.0f * sev;
        const auto bb = compute_bone_bbox(p);
        const float span = bb.mx.y - bb.mn.y;
        const float y_joint = is_fem ? (bb.mn.y + 0.055f * span) : (bb.mx.y - 0.045f * span);
        const auto [jc, jr] = compute_slice_center_radius(p, y_joint - 0.016f, y_joint + 0.016f);
        ProceduralBoneMesh spm;
        spm.fma_id = "ICD11:FA00_OSTEOPHYTE";
        spm.name = is_fem ? "OsteophyteFemur_R_Knee" : "OsteophyteTibia_R_Plateau";
        spm.material = BoneMaterialKind::SyndesmophyteOssification;
        spm.hounsfield_units = 1520.0f;
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(p.name));
        for (int k = 0; k < 14; ++k) {
          const float a = (static_cast<float>(k) / 14.0f) * 2.0f * kPi;
          const Vec3f d{std::cos(a), is_fem ? -0.25f : 0.25f, std::sin(a)};
          const Vec3f o{jc.x + std::cos(a) * jr * 0.88f, y_joint, jc.z + std::sin(a) * jr * 0.88f};
          append_sunburst_spicule(spm, o, d, 0.007f + 0.008f * sev, 0.0038f, 6, jid);
        }
        recompute_mesh_normals(spm);
        spurs.push_back(std::move(spm));
      }
      for (auto& spm : spurs) skel.parts.push_back(std::move(spm));
      break;
    }
    case SkeletalPathologyKind::PagetsDiseaseTibia: {
      for (auto& p : skel.parts) {
        const bool is_tib = (p.name == "Tibia_R" || (sp.bilateral && p.name == "Tibia_L"));
        if (!is_tib) continue;
        p.hounsfield_units += 130.0f * sev;
        const auto bb = compute_bone_bbox(p);
        const float span = std::max(0.10f, bb.mx.y - bb.mn.y);
        const float lat_sgn = (p.name == "Tibia_R") ? -1.0f : 1.0f;
        const size_t nv = p.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float x = p.positions[i * 3u];
          const float y = p.positions[i * 3u + 1u];
          const float z = p.positions[i * 3u + 2u];
          const float u = std::clamp((y - bb.mn.y) / span, 0.0f, 1.0f);
          const float bow = std::sin(u * kPi);
          const float dx = x - bb.ctr.x;
          const float dz = z - bb.ctr.z;
          const float thick = 1.0f + 0.34f * sev * bow;
          p.positions[i * 3u + 0u] = bb.ctr.x + dx * thick + lat_sgn * (0.016f * sev * bow);
          p.positions[i * 3u + 2u] = bb.ctr.z + dz * thick + (0.026f * sev * bow);
        }
        recompute_mesh_normals(p);
      }
      break;
    }
    case SkeletalPathologyKind::DentalCaries: {
      // Upgraded multi-FDI permanent-tooth caries (supports any adult FDI 11-48!)
      const int stage = std::max(1, imp.icdas_stage);
      const float s_fac = static_cast<float>(stage) / 6.0f;
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      std::vector<ProceduralBoneMesh> caries_meshes;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower && !sp.bilateral) continue;

        std::vector<Vec3f> loci;
        if (p.name == "PermanentDentition32" || is_lower == target_lower) {
          loci.push_back(resolve_fdi_tooth_crown_point(p, target_fdi, is_lower));
          if (stage >= 4 || sp.bilateral) {
            const uint8_t quad = static_cast<uint8_t>(target_fdi / 10u);
            const uint8_t pos = static_cast<uint8_t>(target_fdi % 10u);
            const uint8_t opp_q = (quad == 1u) ? 2u : ((quad == 2u) ? 1u : ((quad == 3u) ? 4u : 3u));
            loci.push_back(resolve_fdi_tooth_crown_point(p, static_cast<uint8_t>(opp_q * 10u + pos), is_lower));
          }
        } else if (sp.bilateral) {
          const uint8_t alt_fdi = is_lower ? 46u : 16u;
          loci.push_back(resolve_fdi_tooth_crown_point(p, alt_fdi, is_lower));
        }
        if (loci.empty()) continue;

        // Compute coherent inward crater normal per locus (prevents thin-incisor pass-through & mesh folding!)
        const auto bb = compute_bone_bbox(p);
        const float rad = 0.0017f + 0.0015f * s_fac;
        const size_t nv = p.positions.size() / 3u;
        std::vector<Vec3f> loci_n(loci.size(), Vec3f{0.0f, is_lower ? 1.0f : -1.0f, 0.0f});
        for (size_t li = 0; li < loci.size(); ++li) {
          Vec3f nsum{0.0f, 0.0f, 0.0f};
          for (size_t i = 0; i < nv; ++i) {
            const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
            if (len3(vp - loci[li]) < rad * 1.25f && p.normals.size() == nv * 3u) {
              nsum = nsum + Vec3f{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]};
            }
          }
          if (len3(nsum) > 1e-4f) loci_n[li] = norm3(nsum);
        }

        // Smooth signed crater field (positive inside organic carious pit, negative outside)
        std::vector<float> caries_s(nv, -1.0f);
        for (size_t i = 0; i < nv; ++i) {
          const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          for (size_t li = 0; li < loci.size(); ++li) {
            const Vec3f dv = vp - loci[li];
            const float d = len3(dv);
            if (d >= rad * 1.85f) continue;
            // Only affect the front/occlusal side facing loci_n (never pierce back wall of thin incisors!)
            if (p.normals.size() == nv * 3u) {
              const Vec3f vn{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]};
              if (vn.x * loci_n[li].x + vn.y * loci_n[li].y + vn.z * loci_n[li].z < 0.05f) continue;
            }
            const float irreg = 1.0f + 0.14f * std::sin(dv.x * 1600.0f + dv.y * 1200.0f) +
                                0.08f * std::cos(dv.z * 1900.0f - dv.y * 1500.0f);
            const float r_eff = rad * irreg;
            const float s_val = 1.0f - (d / std::max(1e-4f, r_eff));
            caries_s[i] = std::max(caries_s[i], s_val);
            if (d < r_eff * 1.40f) {
              const float env = std::exp(-(d * d) / (r_eff * r_eff * 0.48f));
              // Anterior teeth are ~3 mm thick; clamp inward carving to 0.85 mm (1.35 mm on broad molars)
              const bool is_ant = (std::fabs(loci[li].x - bb.ctr.x) < 0.016f);
              const float max_depth = (is_ant ? 0.00050f : 0.00080f) + (is_ant ? 0.00045f : 0.00065f) * s_fac;
              const float depth = max_depth * env;
              p.positions[i * 3u + 0u] -= loci_n[li].x * depth;
              p.positions[i * 3u + 1u] -= loci_n[li].y * depth;
              p.positions[i * 3u + 2u] -= loci_n[li].z * depth;
              if (p.vertex_ao.size() == nv) {
                p.vertex_ao[i] = static_cast<uint8_t>(std::min<int>(p.vertex_ao[i], static_cast<int>(155.0f - 105.0f * env)));
              }
            }
          }
        }
        recompute_mesh_normals(p);

        // Emit feathered conformal CariesLesion liner: emerges smoothly by +0.08..+0.20 mm inside the carved
        // concave pit and tucks -0.26 mm underneath intact enamel outside the border -> razor-smooth organic outline!
        ProceduralBoneMesh cm;
        cm.fma_id = "ICD11:DA08.0";
        cm.name = is_lower ? "DentalCaries_LowerMolars" : "DentalCaries_UpperMolars";
        cm.material = BoneMaterialKind::CariesLesion;
        cm.hounsfield_units = 65.0f;
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        std::vector<int32_t> cmap(nv, -1);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t i0 = p.indices[t], i1 = p.indices[t + 1u], i2 = p.indices[t + 2u];
          if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
          if (caries_s[i0] <= 0.0f && caries_s[i1] <= 0.0f && caries_s[i2] <= 0.0f) continue;
          for (uint32_t k : {i0, i1, i2}) {
            if (cmap[k] < 0) {
              cmap[k] = static_cast<int32_t>(cm.positions.size() / 3u);
              const Vec3f vn = (p.normals.size() == nv * 3u)
                                   ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]})
                                   : Vec3f{0.0f, 1.0f, 0.0f};
              const float sv = caries_s[k];
              const float off = (sv > 0.0f)
                                    ? (0.00004f + 0.00018f * std::sqrt(std::min(1.0f, sv)))
                                    : std::max(-0.00038f, sv * 0.00055f - 0.00005f);
              cm.positions.push_back(p.positions[k * 3u + 0u] + vn.x * off);
              cm.positions.push_back(p.positions[k * 3u + 1u] + vn.y * off);
              cm.positions.push_back(p.positions[k * 3u + 2u] + vn.z * off);
              cm.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(115.0f - 55.0f * std::max(0.0f, sv), 45.0f, 130.0f)));
              cm.vertex_joint_id.push_back(jid);
            }
            cm.indices.push_back(static_cast<uint32_t>(cmap[k]));
          }
        }
        if (cm.indices.empty()) {
          // Synthetic fallback for ultra-coarse proxy test meshes
          for (size_t k = 0; k < loci.size(); ++k) {
            append_lobulated_mass(cm, loci[k], {rad * 0.55f, rad * 0.45f, rad * 0.55f}, 8, 12, 0.14f, 80u, jid, 910u + static_cast<uint32_t>(k));
          }
        }
        recompute_mesh_normals(cm);
        if (!cm.indices.empty()) caries_meshes.push_back(std::move(cm));

        if (is_lower && (stage >= 5 || sp.periapical_osteolysis)) {
          ProceduralBoneMesh peri;
          peri.fma_id = "ICD11:DA09.6";
          peri.name = "DentalCaries_PeriapicalOsteolysis_FDI46";
          peri.material = BoneMaterialKind::OsteolyticLesion;
          peri.hounsfield_units = 40.0f;
          const Vec3f apex{loci[0].x, loci[0].y - 0.0135f, loci[0].z};
          append_lobulated_mass(peri, apex, {0.0024f, 0.0022f, 0.0022f}, 10, 14, 0.14f, 85u,
                                static_cast<uint8_t>(RigJointId::Mandible), 955u);
          recompute_mesh_normals(peri);
          caries_meshes.push_back(std::move(peri));
        }
      }
      for (auto& cm : caries_meshes) skel.parts.push_back(std::move(cm));
      break;
    }
    case SkeletalPathologyKind::EwingSarcomaDiaphysis: {
      // Mid-femoral diaphysis permeative lysis + 4 concentric "onion-skin" periosteal shells!
      for (const char* fname : { "Femur_R", sp.bilateral ? "Femur_L" : "" }) {
        if (fname[0] == '\0') continue;
        auto* fem = find_bone_mut(skel, fname);
        if (!fem || fem->positions.empty()) continue;
        const auto bb = compute_bone_bbox(*fem);
        const float span_y = std::max(0.10f, bb.mx.y - bb.mn.y);
        const float y_ctr = bb.mn.y + 0.52f * span_y;
        const float half_h = (0.068f + 0.036f * sev) * (span_y / 0.43f);
        const auto [sctr, sr] = compute_slice_center_radius(*fem, y_ctr - 0.03f, y_ctr + 0.03f);
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(fname));
        const bool is_l = (std::string(fname) == "Femur_L");

        // Moth-eaten cortical micro-erosion
        const size_t nv = fem->positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float dy = (fem->positions[i * 3u + 1u] - y_ctr) / half_h;
          if (std::fabs(dy) >= 1.15f) continue;
          const float env = std::exp(-dy * dy * 2.2f);
          const float dx = fem->positions[i * 3u] - sctr.x, dz = fem->positions[i * 3u + 2u] - sctr.z;
          const float ang = std::atan2(dz, dx);
          const float pit = std::sin(ang * 11.0f + fem->positions[i * 3u + 1u] * 170.0f) * 0.0018f * sev * env;
          const float rad = std::max(1e-4f, std::hypot(dx, dz));
          fem->positions[i * 3u] += (dx / rad) * pit;
          fem->positions[i * 3u + 2u] += (dz / rad) * pit;
        }
        recompute_mesh_normals(*fem);

        // 4 concentric fusiform laminated "onion-skin" periosteal shells aligned strictly along the
        // tilted anatomical femoral diaphysis centerline (ZERO vertical drift, ZERO stepped ends!)
        const auto [c_bot, sr_bot] = compute_slice_center_radius(*fem, y_ctr - half_h, y_ctr - half_h + 0.025f);
        const auto [c_top, sr_top] = compute_slice_center_radius(*fem, y_ctr + half_h - 0.025f, y_ctr + half_h);
        ProceduralBoneMesh onion;
        onion.fma_id = "ICD11:2B52";
        onion.name = is_l ? "EwingSarcomaFemur_L_OnionSkin" : "EwingSarcomaFemur_R_OnionSkin";
        onion.material = BoneMaterialKind::NeoplasticOsteoid;
        onion.hounsfield_units = 920.0f + 220.0f * sev;
        const int n_layers = 2 + static_cast<int>(std::lround(2.0f * sev));
        for (int lay = 0; lay < n_layers; ++lay) {
          const float lf = static_cast<float>(lay + 1);
          const float lh_fac = 1.02f - 0.12f * static_cast<float>(lay);
          const uint32_t base = static_cast<uint32_t>(onion.positions.size() / 3u);
          constexpr int kR = 20, kS = 28;
          for (int r = 0; r <= kR; ++r) {
            const float u = static_cast<float>(r) / static_cast<float>(kR);
            // Interpolate exact tilted diaphyseal axis across this shell's span!
            const float u_ax = 0.5f + (u - 0.5f) * lh_fac;
            const Vec3f c_loc = c_bot * (1.0f - u_ax) + c_top * u_ax;
            const float sr_loc = sr_bot * (1.0f - u_ax) + sr_top * u_ax;
            const float swell = std::sin(u * kPi);
            const float bulge = sr_loc * (0.11f * lf * (0.65f + 0.48f * sev)) * std::pow(swell, 1.15f);
            // Taper end rings flush INSIDE the periosteal cortex (0.94 * sr) -> seamless biological Codman blend!
            const float rad = sr_loc * (0.94f + 0.08f * swell) + bulge;
            for (int s = 0; s <= kS; ++s) {
              const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kS);
              const float j = 1.0f + 0.05f * swell * std::sin(a * 5.0f + u * 9.0f + lf);
              onion.positions.push_back(c_loc.x + std::cos(a) * rad * j);
              onion.positions.push_back(c_loc.y);
              onion.positions.push_back(c_loc.z + std::sin(a) * rad * j);
              onion.vertex_ao.push_back(static_cast<uint8_t>(185 + lay * 14));
              onion.vertex_joint_id.push_back(jid);
            }
          }
          const int st = kS + 1;
          for (int r = 0; r < kR; ++r) {
            for (int s = 0; s < kS; ++s) {
              const uint32_t a = base + static_cast<uint32_t>(r * st + s);
              const uint32_t b = a + 1u, c = a + static_cast<uint32_t>(st), d = c + 1u;
              onion.indices.push_back(a); onion.indices.push_back(c); onion.indices.push_back(b);
              onion.indices.push_back(b); onion.indices.push_back(c); onion.indices.push_back(d);
            }
          }
        }
        recompute_mesh_normals(onion);
        skel.parts.push_back(std::move(onion));

        ProceduralBoneMesh core;
        core.fma_id = "ICD11:2B52_LYTIC";
        core.name = is_l ? "EwingSarcomaFemur_L_Core" : "EwingSarcomaFemur_R_Core";
        core.material = BoneMaterialKind::OsteolyticLesion;
        core.hounsfield_units = 44.0f;
        append_lobulated_mass(core, sctr, {sr * 0.68f, half_h * 0.72f, sr * 0.68f}, 12, 16, 0.14f, 90u, jid, 2052u);
        recompute_mesh_normals(core);
        skel.parts.push_back(std::move(core));
      }
      break;
    }
    case SkeletalPathologyKind::OsteochondromaExostosis: {
      // Benign pedunculated cartilage-capped bony stalk pointing proximomedially AWAY from the knee joint!
      for (const char* fname : { "Femur_R", sp.bilateral ? "Femur_L" : "" }) {
        if (fname[0] == '\0') continue;
        auto* fem = find_bone_mut(skel, fname);
        if (!fem || fem->positions.empty()) continue;
        const bool is_l = (std::string(fname) == "Femur_L");
        const float med_sgn = is_l ? -1.0f : 1.0f;  // Medial toward X=0
        const auto bb = compute_bone_bbox(*fem);
        const float span_y = std::max(0.10f, bb.mx.y - bb.mn.y);
        const float y_base = bb.mn.y + 0.22f * span_y;
        const auto [sctr, sr] = compute_slice_center_radius(*fem, y_base - 0.02f, y_base + 0.02f);
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(fname));
        const float len_stalk = 0.018f + 0.026f * sev;
        const Vec3f dir = norm3({med_sgn * 0.72f, 0.64f, 0.24f});  // Points UP & medial (away from knee!)
        const Vec3f p0{sctr.x + med_sgn * (sr * 0.72f), y_base, sctr.z + 0.004f};
        const Vec3f p1 = p0 + dir * (len_stalk * 0.55f);
        const Vec3f p2 = p0 + dir * len_stalk;

        ProceduralBoneMesh stalk;
        stalk.fma_id = "ICD11:2E83.0";
        stalk.name = is_l ? "OsteochondromaFemur_L_Stalk" : "OsteochondromaFemur_R_Stalk";
        stalk.material = BoneMaterialKind::CorticalBone;
        stalk.hounsfield_units = 1320.0f;
        const float r_base = 0.0085f + 0.0035f * sev;
        append_organic_bony_tube(
            stalk, {p0, p1, p2}, {r_base, r_base * 0.72f, r_base * 0.96f},
            {r_base * 0.90f, r_base * 0.68f, r_base * 0.92f}, 18, 224u, jid);
        recompute_mesh_normals(stalk);
        skel.parts.push_back(std::move(stalk));

        ProceduralBoneMesh cap;
        cap.fma_id = "ICD11:2E83.0_CAP";
        cap.name = is_l ? "OsteochondromaFemur_L_CartilageCap" : "OsteochondromaFemur_R_CartilageCap";
        cap.material = BoneMaterialKind::ArticularCartilage;
        cap.hounsfield_units = 96.0f;
        const float rc = r_base * (1.18f + 0.16f * sev);
        append_lobulated_mass(cap, p2 + dir * (rc * 0.25f), {rc, rc * 0.82f, rc}, 14, 18, 0.18f, 238u, jid, 3083u);
        recompute_mesh_normals(cap);
        skel.parts.push_back(std::move(cap));
      }
      break;
    }
    case SkeletalPathologyKind::CranialOsteoma: {
      // Smooth dense ivory button dome (~1780 HU) fused onto right superolateral frontal outer table!
      auto* head = find_bone_mut(skel, "Head");
      if (!head) head = find_bone_mut(skel, "FrontalBone");
      if (head && !head->positions.empty()) {
        const auto bb = compute_bone_bbox(*head);
        const Vec3f target{bb.ctr.x - 0.028f, bb.ctr.y + 0.044f, bb.mx.z - 0.018f};
        const size_t nv = head->positions.size() / 3u;
        float best_d2 = 1e9f;
        Vec3f seat = target;
        Vec3f seat_n{0.0f, 0.45f, 0.89f};
        for (size_t i = 0; i < nv; ++i) {
          const Vec3f vp{head->positions[i * 3u], head->positions[i * 3u + 1u], head->positions[i * 3u + 2u]};
          const float d2 = len3(vp - target);
          if (d2 < best_d2) {
            best_d2 = d2;
            seat = vp;
            if (head->normals.size() == nv * 3u) {
              seat_n = norm3({head->normals[i * 3u], head->normals[i * 3u + 1u], head->normals[i * 3u + 2u]});
            }
          }
        }
        ProceduralBoneMesh ost;
        ost.fma_id = "ICD11:2E83.1";
        ost.name = "CranialOsteoma_FrontalIvory";
        ost.material = BoneMaterialKind::CorticalBone;
        ost.hounsfield_units = 1780.0f;
        const float r_lat = 0.0085f + 0.0085f * sev;
        const float r_h   = 0.0050f + 0.0055f * sev;
        append_lobulated_mass(ost, seat + seat_n * (r_h * 0.28f), {r_lat, r_lat * 0.92f, r_h},
                              16, 22, 0.05f, 238u, static_cast<uint8_t>(RigJointId::Cranium), 4083u);
        recompute_mesh_normals(ost);
        skel.parts.push_back(std::move(ost));
      }
      break;
    }
    case SkeletalPathologyKind::ChondrosarcomaPelvis: {
      // Expansile lobulated iliac wing chondroid mass with "rings-and-arcs" calcified nodules!
      auto* pel = find_bone_mut(skel, "Pelvis_R");
      if (pel && !pel->positions.empty()) {
        const auto bb = compute_bone_bbox(*pel);
        const Vec3f ctr{bb.mn.x + 0.34f * (bb.mx.x - bb.mn.x), bb.mn.y + 0.68f * (bb.mx.y - bb.mn.y), bb.ctr.z - 0.008f};
        const uint8_t jid = static_cast<uint8_t>(RigJointId::PelvisRoot);

        ProceduralBoneMesh mass;
        mass.fma_id = "ICD11:2B50";
        mass.name = "ChondrosarcomaPelvis_R_Mass";
        mass.material = BoneMaterialKind::NeoplasticOsteoid;
        mass.hounsfield_units = 680.0f;
        const float rx = 0.022f + 0.020f * sev;
        const float ry = 0.028f + 0.024f * sev;
        const float rz = 0.020f + 0.018f * sev;
        append_lobulated_mass(mass, ctr, {rx, ry, rz}, 18, 24, 0.28f, 198u, jid, 5050u);
        recompute_mesh_normals(mass);
        skel.parts.push_back(std::move(mass));

        // 18 dense calcified "rings-and-arcs" chondroid popcorn nodules
        ProceduralBoneMesh arcs;
        arcs.fma_id = "ICD11:2B50_CALC";
        arcs.name = "ChondrosarcomaPelvis_R_RingsArcs";
        arcs.material = BoneMaterialKind::SyndesmophyteOssification;
        arcs.hounsfield_units = 1480.0f;
        for (int k = 0; k < 18; ++k) {
          const float th = static_cast<float>(k) * 2.39996323f;
          const float u = (det_hash(5100u + static_cast<uint32_t>(k)) - 0.5f) * 1.4f;
          const float rf = 0.45f + 0.55f * det_hash(5200u + static_cast<uint32_t>(k));
          const Vec3f nc{ctr.x + std::cos(th) * rx * rf * 0.82f, ctr.y + u * ry * 0.72f, ctr.z + std::sin(th) * rz * rf * 0.82f};
          const float nr = 0.0032f + 0.0034f * sev * det_hash(5300u + static_cast<uint32_t>(k));
          append_lobulated_mass(arcs, nc, {nr, nr * 0.9f, nr}, 8, 10, 0.22f, 224u, jid, 5400u + static_cast<uint32_t>(k));
        }
        recompute_mesh_normals(arcs);
        skel.parts.push_back(std::move(arcs));
      }
      break;
    }
    case SkeletalPathologyKind::DentalPlaqueAndCalculus: {
      // Supragingival/subgingival plaque biofilm + mineralized salivary-duct tartar ledges (Wharton & Stensen ducts!)
      // + horizontal alveolar crest resorption in advanced periodontitis!
      const float plq_amt = static_cast<float>(imp.dental_plaque_index_01);
      const float calc_amt = static_cast<float>(imp.dental_calculus_grade) / 3.0f;
      const float perio_m = static_cast<float>(imp.periodontal_bone_loss_mm * 0.001);
      std::vector<ProceduralBoneMesh> deposits;

      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        const auto bb = compute_bone_bbox(p);
        const float span_z = std::max(0.020f, bb.mx.z - bb.mn.z);
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);

        ProceduralBoneMesh plaque, calculus;
        plaque.fma_id = "ICD11:DA08_PLAQUE";
        plaque.name = is_lower ? "DentalPlaque_LowerArch" : "DentalPlaque_UpperArch";
        plaque.material = BoneMaterialKind::DentalPlaque;
        plaque.hounsfield_units = 18.0f;

        calculus.fma_id = "ICD11:DA08.1";
        calculus.name = is_lower ? "DentalCalculus_LowerArch" : "DentalCalculus_UpperArch";
        calculus.material = BoneMaterialKind::DentalCalculus;
        calculus.hounsfield_units = 960.0f;

        // Build 100% CONFORMAL feathered cervical plaque biofilm & salivary-duct tartar crusts directly from
        // the Loop-refined enamel crown triangles! Continuous signed offset dives -0.30 mm underneath enamel
        // outside the deposit border -> razor-smooth organic wavy gingival iso-contour with ZERO sawtooth jaggies!
        const size_t env_nv = p.positions.size() / 3u;
        const bool has_n = (p.normals.size() == env_nv * 3u);
        const bool has_ao = (p.vertex_ao.size() == env_nv);
        const Vec3f arch_ctr{bb.ctr.x, bb.ctr.y, bb.mn.z + 0.14f * span_z};

        // Measure per-tooth local gingival CEJ elevation in 32 angular bins around the parabolic arch
        std::array<float, 32> bin_cej_y{};
        bin_cej_y.fill(is_lower ? 1e9f : -1e9f);
        auto arch_bin = [&](float x, float z) -> size_t {
          const float ang = std::atan2(x - arch_ctr.x, std::max(0.002f, z - arch_ctr.z));
          const float u = std::clamp((ang + 1.55f) / 3.10f, 0.0f, 0.999f);
          return static_cast<size_t>(u * 32.0f);
        };
        for (size_t vi = 0; vi < env_nv; ++vi) {
          const float vx = p.positions[vi * 3u], vy = p.positions[vi * 3u + 1u], vz = p.positions[vi * 3u + 2u];
          const size_t b = arch_bin(vx, vz);
          if (is_lower) bin_cej_y[b] = std::min(bin_cej_y[b], vy);
          else bin_cej_y[b] = std::max(bin_cej_y[b], vy);
        }

        // Compute continuous signed thickness field (+ emerges above enamel, - tucks smoothly inside enamel)
        std::vector<float> plq_off(env_nv, -0.00045f);
        std::vector<float> calc_off(env_nv, -0.00055f);
        for (size_t vi = 0; vi < env_nv; ++vi) {
          const Vec3f vp{p.positions[vi * 3u], p.positions[vi * 3u + 1u], p.positions[vi * 3u + 2u]};
          const Vec3f vn = has_n ? norm3({p.normals[vi * 3u], p.normals[vi * 3u + 1u], p.normals[vi * 3u + 2u]})
                                 : norm3({vp.x - arch_ctr.x, 0.0f, vp.z - arch_ctr.z});
          const size_t b = arch_bin(vp.x, vp.z);
          const float ref_cej = (std::fabs(bin_cej_y[b]) < 1e8f) ? bin_cej_y[b] : (is_lower ? bb.mn.y : bb.mx.y);
          const float h_from_cej = is_lower ? std::max(0.0f, vp.y - ref_cej) : std::max(0.0f, ref_cej - vp.y);
          const float wave = 0.00055f * std::sin(vp.x * 420.0f + vp.z * 310.0f) +
                             0.00032f * std::cos(vp.x * 860.0f - vp.z * 620.0f);
          const float grain = 0.5f + 0.5f * std::sin(vp.x * 1350.0f + vp.y * 1100.0f) * std::cos(vp.z * 1240.0f);

          const Vec3f out_dir = norm3({vp.x - arch_ctr.x, 0.0f, vp.z - arch_ctr.z});
          const float out_dot = vn.x * out_dir.x + vn.z * out_dir.z;  // +1 labial/buccal, -1 lingual/palatal
          const float ax = std::fabs(vp.x - bb.ctr.x);
          const float z_norm = (vp.z - bb.mn.z) / span_z;  // 1 = anterior incisors, 0 = posterior molars
          const float ao_crev = has_ao ? std::clamp((195.0f - static_cast<float>(p.vertex_ao[vi])) / 90.0f, 0.0f, 1.0f) : 0.0f;
          const float side_w = std::clamp((0.80f - std::fabs(vn.y)) / 0.25f, 0.0f, 1.0f);

          // 1. Soft matte bacterial plaque biofilm band hugging cervical 0..2.8 mm + interproximal embrasures
          if (plq_amt > 0.08f && side_w > 0.01f) {
            const float plq_band = (0.0014f + 0.0020f * plq_amt) + wave + 0.0010f * ao_crev;
            const float s_plq = (plq_band - h_from_cej) / std::max(0.0005f, plq_band);
            if (s_plq > 0.0f) {
              const float max_t = (0.00008f + 0.00018f * plq_amt * (0.60f + 0.40f * grain)) * side_w;
              plq_off[vi] = max_t * std::pow(std::min(1.0f, s_plq), 0.70f);
            } else {
              plq_off[vi] = std::clamp(s_plq * 0.0009f - 0.00004f, -0.00045f, -0.00004f);
            }
          }

          // 2. Hard mineralized tartar / dental calculus (salivary duct anatomical predilection!):
          //    - Wharton's submandibular duct: lingual lower incisors/canines (smooth continuous weighting!)
          //    - Stensen's parotid duct: buccal upper molars
          //    - Generalized heavy grade-3 cervical collar along anterior/posterior gumlines!
          if (calc_amt > 0.12f && side_w > 0.01f) {
            const float w_wh = is_lower
                ? (std::clamp((z_norm - 0.44f) / 0.18f, 0.0f, 1.0f) *
                   std::clamp((0.022f - ax) / 0.006f, 0.0f, 1.0f) *
                   std::clamp((-out_dot - 0.02f) / 0.28f, 0.0f, 1.0f))
                : 0.0f;
            const float w_st = (!is_lower)
                ? (std::clamp((0.64f - z_norm) / 0.18f, 0.0f, 1.0f) *
                   std::clamp((ax - 0.013f) / 0.006f, 0.0f, 1.0f) *
                   std::clamp((out_dot - 0.08f) / 0.28f, 0.0f, 1.0f))
                : 0.0f;
            const float w_gen = std::clamp((calc_amt - 0.35f) / 0.45f, 0.0f, 1.0f) * 0.48f;
            const float zone_w = std::max(std::max(w_wh, w_st), w_gen) * side_w;
            if (zone_w > 0.01f) {
              const float c_band = ((0.0010f + 0.0018f * calc_amt) * (0.45f + 0.70f * zone_w)) + wave * 0.85f + 0.0006f * ao_crev;
              const float s_calc = (c_band - h_from_cej) / std::max(0.0005f, c_band);
              if (s_calc > 0.0f) {
                const float c_max_t = (0.00024f + 0.00088f * calc_amt * zone_w) * (0.62f + 0.38f * grain);
                calc_off[vi] = c_max_t * std::pow(std::min(1.0f, s_calc), 0.72f);
              } else {
                calc_off[vi] = std::clamp(s_calc * 0.0011f - 0.00005f, -0.00055f, -0.00005f);
              }
            }
          }
        }

        // Emit feathered conformal plaque & calculus shells directly from the tooth crown triangles!
        auto emit_conformal_shell = [&](ProceduralBoneMesh& dst, const std::vector<float>& off_s, uint8_t ao_v) {
          std::vector<int32_t> vmap(env_nv, -1);
          for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
            const uint32_t i0 = p.indices[t], i1 = p.indices[t + 1u], i2 = p.indices[t + 2u];
            if (i0 >= env_nv || i1 >= env_nv || i2 >= env_nv) continue;
            if (off_s[i0] <= 0.0f && off_s[i1] <= 0.0f && off_s[i2] <= 0.0f) continue;
            for (uint32_t k : {i0, i1, i2}) {
              if (vmap[k] < 0) {
                vmap[k] = static_cast<int32_t>(dst.positions.size() / 3u);
                const Vec3f vn = has_n ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]})
                                       : Vec3f{0.0f, 0.0f, 1.0f};
                const float off = off_s[k];
                dst.positions.push_back(p.positions[k * 3u + 0u] + vn.x * off);
                dst.positions.push_back(p.positions[k * 3u + 1u] + vn.y * off);
                dst.positions.push_back(p.positions[k * 3u + 2u] + vn.z * off);
                dst.vertex_ao.push_back(ao_v);
                dst.vertex_joint_id.push_back(jid);
              }
              dst.indices.push_back(static_cast<uint32_t>(vmap[k]));
            }
          }
        };
        emit_conformal_shell(plaque, plq_off, 224u);
        emit_conformal_shell(calculus, calc_off, 206u);

        // Fallback for ultra-tiny synthetic test arches (< 100 tris)
        if (plaque.indices.empty() && plq_amt > 0.10f) {
          append_lobulated_mass(plaque, {bb.ctr.x, bb.ctr.y, bb.mx.z}, {0.002f, 0.001f, 0.001f}, 6, 8, 0.1f, 224u, jid, 6001u);
        }
        if (calculus.indices.empty() && calc_amt > 0.15f) {
          append_lobulated_mass(calculus, {bb.ctr.x, bb.ctr.y, bb.mx.z - 0.002f}, {0.002f, 0.0012f, 0.001f}, 6, 8, 0.1f, 206u, jid, 6201u);
        }
        recompute_mesh_normals(plaque);
        recompute_mesh_normals(calculus);
        if (!plaque.indices.empty()) deposits.push_back(std::move(plaque));
        if (!calculus.indices.empty()) deposits.push_back(std::move(calculus));
      }
      // Horizontal periodontal alveolar bone loss (recedes alveolar crest vertically exposing roots!)
      if (perio_m > 0.0005f) {
        for (const char* alv_name : {"UpperAlveolarProcess16", "LowerAlveolarProcess16"}) {
          auto* alv = find_bone_mut(skel, alv_name);
          if (!alv || alv->positions.empty()) continue;
          const bool is_up = (alv_name[0] == 'U');
          const auto bb = compute_bone_bbox(*alv);
          const float sy = std::max(0.008f, bb.mx.y - bb.mn.y);
          const size_t nv = alv->positions.size() / 3u;
          for (size_t i = 0; i < nv; ++i) {
            const float y = alv->positions[i * 3u + 1u];
            const float crest_w = is_up ? std::clamp((bb.mn.y + 0.55f * sy - y) / (0.55f * sy), 0.0f, 1.0f)
                                        : std::clamp((y - (bb.mx.y - 0.55f * sy)) / (0.55f * sy), 0.0f, 1.0f);
            if (crest_w > 0.01f) {
              alv->positions[i * 3u + 1u] += (is_up ? 1.0f : -1.0f) * perio_m * crest_w * crest_w;
            }
          }
          recompute_mesh_normals(*alv);
        }
      }
      for (auto& d : deposits) skel.parts.push_back(std::move(d));
      break;
    }
    case SkeletalPathologyKind::EnamelHypoplasiaFluorosis: {
      // Developmental horizontal linear enamel hypoplasia grooves & fluorosis mottling bands on anterior/premolar crowns!
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const size_t nv = p.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
          const float band = std::sin(y * 1650.0f) * std::sin(x * 780.0f + z * 540.0f);
          if (band > 0.25f) {
            const float pit = (band - 0.25f) * 0.00055f * sev;
            if (p.normals.size() == nv * 3u) {
              p.positions[i * 3u + 0u] -= p.normals[i * 3u + 0u] * pit;
              p.positions[i * 3u + 1u] -= p.normals[i * 3u + 1u] * pit;
              p.positions[i * 3u + 2u] -= p.normals[i * 3u + 2u] * pit;
            }
            if (p.vertex_ao.size() == nv) {
              p.vertex_ao[i] = static_cast<uint8_t>(std::max(85, static_cast<int>(p.vertex_ao[i]) - static_cast<int>(75.0f * sev * band)));
            }
          }
        }
        recompute_mesh_normals(p);
      }
      break;
    }
    case SkeletalPathologyKind::CervicalRibC7: {
      // Supernumerary bony rib articulating with C7 transverse process and curving anterolaterally toward 1st rib!
      auto* c7 = find_bone_mut(skel, "C7");
      if (c7 && !c7->positions.empty()) {
        const auto bb = compute_bone_bbox(*c7);
        const uint8_t jid = static_cast<uint8_t>(RigJointId::Cervical);
        const int n_sides = sp.bilateral ? 2 : 1;
        for (int s = 0; s < n_sides; ++s) {
          const float sgn = (s == 0) ? -1.0f : 1.0f;  // Right first (-X), Left if bilateral (+X)
          const float len_f = 0.55f + 0.55f * sev;
          const Vec3f p0{bb.ctr.x + sgn * 0.022f, bb.ctr.y - 0.001f, bb.ctr.z - 0.004f};
          const Vec3f p1{bb.ctr.x + sgn * (0.044f * len_f), bb.ctr.y - 0.008f * len_f, bb.ctr.z + 0.006f * len_f};
          const Vec3f p2{bb.ctr.x + sgn * (0.056f * len_f), bb.ctr.y - 0.022f * len_f, bb.ctr.z + 0.028f * len_f};
          const Vec3f p3{bb.ctr.x + sgn * (0.050f * len_f), bb.ctr.y - 0.034f * len_f, bb.ctr.z + 0.050f * len_f};
          ProceduralBoneMesh crib;
          crib.fma_id = "ICD11:LB73.2";
          crib.name = (s == 0) ? "CervicalRibC7_R" : "CervicalRibC7_L";
          crib.material = BoneMaterialKind::CorticalBone;
          crib.hounsfield_units = 1320.0f;
          append_organic_bony_tube(
              crib, {p0, p1, p2, p3},
              {0.0046f, 0.0042f, 0.0038f, 0.0028f},
              {0.0028f, 0.0025f, 0.0023f, 0.0019f}, 16, 228u, jid);
          recompute_mesh_normals(crib);
          skel.parts.push_back(std::move(crib));
        }
      }
      break;
    }
    case SkeletalPathologyKind::PectusExcavatum:
    case SkeletalPathologyKind::PectusCarinatum: {
      // Smooth anterior/posterior sternal & costal-arch chest-wall funnel/keel remodeling!
      auto* st = find_bone_mut(skel, "Sternum");
      if (st && !st->positions.empty()) {
        const auto sbb = compute_bone_bbox(*st);
        const float dir_z = (imp.kind == SkeletalPathologyKind::PectusExcavatum) ? -1.0f : 1.0f;
        const float max_dz = (imp.kind == SkeletalPathologyKind::PectusExcavatum ? 0.036f : 0.030f) * sev;
        const float y_apex = sbb.mn.y + 0.24f * (sbb.mx.y - sbb.mn.y);
        const float y_span = std::max(0.06f, sbb.mx.y - sbb.mn.y);
        for (auto& p : skel.parts) {
          const bool is_chest_front =
              (p.name == "Sternum" || p.name == "XiphoidProcess" || p.name == "HyalineCostalCartilages20" ||
               p.name.rfind("Rib3_", 0) == 0 || p.name.rfind("Rib4_", 0) == 0 || p.name.rfind("Rib5_", 0) == 0 ||
               p.name.rfind("Rib6_", 0) == 0 || p.name.rfind("Rib7_", 0) == 0 || p.name.rfind("Rib8_", 0) == 0);
          if (!is_chest_front) continue;
          const size_t nv = p.positions.size() / 3u;
          for (size_t i = 0; i < nv; ++i) {
            const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
            // Only deform anterior chest wall (strictly leaving posterior spine & posterior rib arcs intact!)
            const float z_ant = std::clamp((z - (sbb.ctr.z - 0.065f)) / 0.055f, 0.0f, 1.0f);
            if (z_ant <= 1e-3f) continue;
            const float dx = (x - sbb.ctr.x) / 0.095f;
            const float dy = (y - y_apex) / (y_span * 0.72f);
            const float env = std::exp(-(dx * dx + dy * dy)) * z_ant;
            p.positions[i * 3u + 2u] += dir_z * max_dz * env;
          }
          recompute_mesh_normals(p);
        }
      }
      break;
    }
    case SkeletalPathologyKind::LumbosacralTransitionalL5: {
      // Bertolotti's syndrome: broad spatulate L5 transverse wing bridging down onto the sacral ala!
      auto* l5 = find_bone_mut(skel, "L5");
      auto* sac = find_bone_mut(skel, "Sacrum");
      if (l5 && !l5->positions.empty()) {
        const auto lbb = compute_bone_bbox(*l5);
        const float y_ala = (sac && !sac->positions.empty()) ? (compute_bone_bbox(*sac).mx.y - 0.012f) : (lbb.mn.y - 0.014f);
        const uint8_t jid = static_cast<uint8_t>(RigJointId::Lumbar);
        const int n_sides = sp.bilateral ? 2 : 1;
        for (int s = 0; s < n_sides; ++s) {
          const float sgn = (s == 0) ? -1.0f : 1.0f;
          const Vec3f p0{lbb.ctr.x + sgn * 0.020f, lbb.ctr.y, lbb.ctr.z - 0.008f};
          const Vec3f p1{lbb.ctr.x + sgn * 0.036f, 0.5f * (lbb.ctr.y + y_ala), lbb.ctr.z - 0.010f};
          const Vec3f p2{lbb.ctr.x + sgn * 0.044f, y_ala, lbb.ctr.z - 0.012f};
          ProceduralBoneMesh wing;
          wing.fma_id = "ICD11:LB74.2";
          wing.name = (s == 0) ? "L5SacralizationWing_R" : "L5SacralizationWing_L";
          wing.material = BoneMaterialKind::CorticalBone;
          wing.hounsfield_units = 1360.0f;
          const float h_w = 0.0085f + 0.0065f * sev;
          append_organic_bony_tube(wing, {p0, p1, p2}, {h_w * 0.72f, h_w, h_w * 1.15f},
                                   {0.0065f, 0.0072f, 0.0080f}, 16, 224u, jid);
          recompute_mesh_normals(wing);
          skel.parts.push_back(std::move(wing));
        }
      }
      break;
    }
    case SkeletalPathologyKind::PolydactylyHand: {
      // Complete articulated postaxial 6th finger ray branching ulnarly off 5th metacarpal head!
      for (int s = 0; s < (sp.bilateral ? 2 : 1); ++s) {
        const bool is_l = (s == 1);
        auto* mc5 = find_bone_mut(skel, is_l ? "HandMeta5_L" : "HandMeta5_R");
        auto* pp5 = find_bone_mut(skel, is_l ? "HandProxP5_L" : "HandProxP5_R");
        if (!mc5 || mc5->positions.empty()) continue;
        const auto mbb = compute_bone_bbox(*mc5);
        const Vec3f axis_f = (pp5 && !pp5->positions.empty())
                                 ? norm3(compute_bone_bbox(*pp5).ctr - mbb.ctr)
                                 : Vec3f{0.0f, -1.0f, 0.0f};
        // Ulnar border points medially in anatomical supinated standing pose (toward X=0 on palm-forward hand)
        const float ulnar_x = is_l ? -1.0f : 1.0f;
        const Vec3f ulnar_dir = norm3({ulnar_x * 0.20f + axis_f.x, axis_f.y, axis_f.z - 0.03f});
        const Vec3f base_pt{mbb.ctr.x + ulnar_x * 0.0072f, mbb.mn.y + 0.0015f, mbb.ctr.z};
        const float scale_ray = 0.82f + 0.20f * sev;
        const uint8_t jid = static_cast<uint8_t>(is_l ? RigJointId::HandL : RigJointId::HandR);

        ProceduralBoneMesh ray6;
        ray6.fma_id = "ICD11:LB78";
        ray6.name = is_l ? "PolydactylyHand_6thRay_L" : "PolydactylyHand_6thRay_R";
        ray6.material = BoneMaterialKind::CorticalBone;
        ray6.hounsfield_units = 1320.0f;

        // 3 anatomically profiled phalanges (5-station bicondylar flared bases, constricted waists, rounded heads & horseshoe tuft!)
        const float l1 = 0.026f * scale_ray, l2 = 0.0155f * scale_ray, l3 = 0.0125f * scale_ray;
        const Vec3f a0 = base_pt, a1 = a0 + ulnar_dir * l1;
        append_organic_bony_tube(
            ray6, {a0, a0 + ulnar_dir * (l1 * 0.18f), a0 + ulnar_dir * (l1 * 0.52f), a0 + ulnar_dir * (l1 * 0.84f), a1},
            {0.0054f, 0.0044f, 0.0036f, 0.0042f, 0.0046f},
            {0.0048f, 0.0038f, 0.0032f, 0.0037f, 0.0040f}, 20, 228u, jid);
        const Vec3f b0 = a1 + ulnar_dir * 0.0015f, b1 = b0 + ulnar_dir * l2;
        append_organic_bony_tube(
            ray6, {b0, b0 + ulnar_dir * (l2 * 0.20f), b0 + ulnar_dir * (l2 * 0.54f), b0 + ulnar_dir * (l2 * 0.84f), b1},
            {0.0044f, 0.0036f, 0.0031f, 0.0035f, 0.0038f},
            {0.0039f, 0.0031f, 0.0027f, 0.0031f, 0.0033f}, 20, 228u, jid);
        const Vec3f c0 = b1 + ulnar_dir * 0.0013f, c1 = c0 + ulnar_dir * l3;
        append_organic_bony_tube(
            ray6, {c0, c0 + ulnar_dir * (l3 * 0.22f), c0 + ulnar_dir * (l3 * 0.56f), c0 + ulnar_dir * (l3 * 0.82f), c1},
            {0.0039f, 0.0028f, 0.0023f, 0.0035f, 0.0026f},
            {0.0033f, 0.0023f, 0.0018f, 0.0020f, 0.0014f}, 20, 232u, jid);
        recompute_mesh_normals(ray6);
        skel.parts.push_back(std::move(ray6));
      }
      break;
    }
    case SkeletalPathologyKind::RadialLongitudinalHypoplasia: {
      // Shortens & slims Radius_R (-36% * sev) while compensatorily thickening & gently bowing Ulna_R!
      auto* rad = find_bone_mut(skel, "Radius_R");
      auto* uln = find_bone_mut(skel, "Ulna_R");
      if (rad && !rad->positions.empty()) {
        const auto rbb = compute_bone_bbox(*rad);
        const float y_top = rbb.mx.y;
        const float len_fac = 1.0f - 0.36f * sev;
        const float cal_fac = 1.0f - 0.34f * sev;
        const size_t nv = rad->positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          rad->positions[i * 3u + 0u] = rbb.ctr.x + (rad->positions[i * 3u + 0u] - rbb.ctr.x) * cal_fac;
          rad->positions[i * 3u + 1u] = y_top - (y_top - rad->positions[i * 3u + 1u]) * len_fac;
          rad->positions[i * 3u + 2u] = rbb.ctr.z + (rad->positions[i * 3u + 2u] - rbb.ctr.z) * cal_fac;
        }
        recompute_mesh_normals(*rad);
      }
      if (uln && !uln->positions.empty()) {
        const auto ubb = compute_bone_bbox(*uln);
        const float span = std::max(0.08f, ubb.mx.y - ubb.mn.y);
        const size_t nv = uln->positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float u = std::clamp((uln->positions[i * 3u + 1u] - ubb.mn.y) / span, 0.0f, 1.0f);
          const float bow = std::sin(u * kPi);
          const float thick = 1.0f + 0.18f * sev * bow;
          uln->positions[i * 3u + 0u] = ubb.ctr.x + (uln->positions[i * 3u + 0u] - ubb.ctr.x) * thick - 0.010f * sev * bow;
          uln->positions[i * 3u + 2u] = ubb.ctr.z + (uln->positions[i * 3u + 2u] - ubb.ctr.z) * thick;
        }
        recompute_mesh_normals(*uln);
      }
      break;
    }
    case SkeletalPathologyKind::DevelopmentalHipDysplasia: {
      // Shallow steep dysplastic acetabular roof on Pelvis_R + coxa valga inclination on proximal Femur_R!
      auto* pel = find_bone_mut(skel, "Pelvis_R");
      auto* fem = find_bone_mut(skel, "Femur_R");
      if (pel && !pel->positions.empty()) {
        const auto pbb = compute_bone_bbox(*pel);
        const float sy = std::max(0.08f, pbb.mx.y - pbb.mn.y);
        const size_t nv = pel->positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float uy = (pel->positions[i * 3u + 1u] - pbb.mn.y) / sy;
          const float ux = (pel->positions[i * 3u + 0u] - pbb.mn.x) / std::max(0.04f, pbb.mx.x - pbb.mn.x);
          // Superolateral acetabular lip (ux < 0.35 on Right pelvis, uy ~ 0.36..0.52) recedes upward/medially -> steep Tonnis angle!
          if (ux < 0.38f && uy > 0.34f && uy < 0.56f) {
            const float w = std::sin(std::clamp((uy - 0.34f) / 0.22f, 0.0f, 1.0f) * kPi) * (1.0f - ux / 0.38f);
            pel->positions[i * 3u + 0u] += 0.0085f * sev * w;
            pel->positions[i * 3u + 1u] += 0.0110f * sev * w;
          }
        }
        recompute_mesh_normals(*pel);
      }
      if (fem && !fem->positions.empty()) {
        const auto fbb = compute_bone_bbox(*fem);
        const float sy = std::max(0.10f, fbb.mx.y - fbb.mn.y);
        const Vec3f piv{fbb.ctr.x, fbb.mn.y + 0.84f * sy, fbb.ctr.z};
        const float ang = 0.22f * sev;  // +12.6 deg coxa valga femoral neck inclination!
        const float ca = std::cos(ang), sa = std::sin(ang);
        const size_t nv = fem->positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float y = fem->positions[i * 3u + 1u];
          const float w = std::clamp((y - (fbb.mn.y + 0.80f * sy)) / (0.12f * sy), 0.0f, 1.0f);
          if (w <= 1e-4f) continue;
          const float dx = fem->positions[i * 3u + 0u] - piv.x;
          const float dy = y - piv.y;
          const float rx = dx * ca - dy * sa;
          const float ry = dx * sa + dy * ca;
          fem->positions[i * 3u + 0u] = piv.x + dx * (1.0f - w) + rx * w;
          fem->positions[i * 3u + 1u] = piv.y + dy * (1.0f - w) + ry * w;
        }
        recompute_mesh_normals(*fem);
      }
      break;
    }
    case SkeletalPathologyKind::HalluxValgusDeformity: {
      // Metatarsus primus varus (MT1 medial tilt) + prominent medial bunion exostosis + lateral hallux valgus!
      for (int s = 0; s < (sp.bilateral ? 2 : 1); ++s) {
        const bool is_l = (s == 1);
        const float med_sgn = is_l ? -1.0f : 1.0f;  // Medial toward X=0
        auto* mt1 = find_bone_mut(skel, is_l ? "FootMeta1_L" : "FootMeta1_R");
        auto* pp1 = find_bone_mut(skel, is_l ? "FootProxP1_L" : "FootProxP1_R");
        auto* dp1 = find_bone_mut(skel, is_l ? "FootDistP1_L" : "FootDistP1_R");
        if (!mt1 || mt1->positions.empty()) continue;
        const auto mbb = compute_bone_bbox(*mt1);
        const Vec3f base_piv{mbb.ctr.x, mbb.ctr.y, mbb.mn.z + 0.008f};
        const float ima_rad = med_sgn * (0.14f * sev);  // +8 deg medial deviation of MT1
        auto rot_y = [](ProceduralBoneMesh& m, const Vec3f& piv, float rad) {
          const float c = std::cos(rad), sn = std::sin(rad);
          const size_t nv = m.positions.size() / 3u;
          for (size_t i = 0; i < nv; ++i) {
            const float dx = m.positions[i * 3u] - piv.x;
            const float dz = m.positions[i * 3u + 2u] - piv.z;
            m.positions[i * 3u + 0u] = piv.x + dx * c + dz * sn;
            m.positions[i * 3u + 2u] = piv.z - dx * sn + dz * c;
          }
          recompute_mesh_normals(m);
        };
        rot_y(*mt1, base_piv, ima_rad);
        const auto mbb2 = compute_bone_bbox(*mt1);
        const Vec3f mtp_piv{mbb2.ctr.x, mbb2.ctr.y, mbb2.mx.z - 0.006f};
        const float hva_rad = -med_sgn * (0.46f * sev);  // ~26 deg lateral valgus deviation of hallux!
        if (pp1) { rot_y(*pp1, base_piv, ima_rad); rot_y(*pp1, mtp_piv, hva_rad); }
        if (dp1) { rot_y(*dp1, base_piv, ima_rad); rot_y(*dp1, mtp_piv, hva_rad); }

        // Sleek organic medial bunion exostosis fused smoothly into the medial 1st metatarsal head
        ProceduralBoneMesh bun;
        bun.fma_id = "ICD11:FA31.0_BUNION";
        bun.name = is_l ? "HalluxBunionExostosis_L" : "HalluxBunionExostosis_R";
        bun.material = BoneMaterialKind::CorticalBone;
        bun.hounsfield_units = 1380.0f;
        const Vec3f bctr{mtp_piv.x + med_sgn * 0.0068f, mtp_piv.y - 0.001f, mtp_piv.z + 0.0005f};
        const float br = 0.0042f + 0.0028f * sev;
        append_lobulated_mass(bun, bctr, {br * 0.80f, br * 0.88f, br * 1.18f}, 14, 18, 0.07f, 228u,
                              static_cast<uint8_t>(is_l ? RigJointId::FootL : RigJointId::FootR), 7031u);
        recompute_mesh_normals(bun);
        skel.parts.push_back(std::move(bun));
      }
      break;
    }
    case SkeletalPathologyKind::DentalDeepCavityAndPus: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      std::vector<ProceduralBoneMesh> extra;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        const auto tc = extract_single_tooth_cluster(p, target_fdi, is_lower);
        if (tc.count < 8u) continue;
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const float root_dir_y = is_lower ? -1.0f : 1.0f;
        const bool is_ant = ((target_fdi % 10u) <= 3u);
        const Vec3f cav_ctr = is_ant
            ? Vec3f{tc.ctr.x, tc.ctr.y, tc.mx.z - 0.0005f}
            : Vec3f{tc.ctr.x, is_lower ? tc.mx.y : tc.mn.y, tc.ctr.z};
        const Vec3f cav_n = is_ant ? tc.out_dir : Vec3f{0.0f, is_lower ? 1.0f : -1.0f, 0.0f};
        const float rad = (is_ant ? 0.0019f : 0.0026f) * (0.72f + 0.35f * sev);
        const float depth_max = (is_ant ? 0.0013f : 0.0026f) * (0.70f + 0.35f * sev);

        const size_t nv = p.positions.size() / 3u;
        std::vector<float> cav_s(nv, -1.0f);
        for (size_t i = 0; i < nv; ++i) {
          if (!tc.mask[i]) continue;
          const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          const Vec3f dv = vp - cav_ctr;
          const float d = len3(dv);
          if (d >= rad * 1.75f) continue;
          if (p.normals.size() == nv * 3u) {
            const Vec3f vn{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]};
            if (vn.x * cav_n.x + vn.y * cav_n.y + vn.z * cav_n.z < 0.0f) continue;
          }
          const float r_eff = rad * (1.0f + 0.14f * std::sin(dv.x * 1500.0f + dv.z * 1700.0f));
          cav_s[i] = 1.0f - d / std::max(1e-4f, r_eff);
          if (d < r_eff * 1.30f) {
            const float u = std::clamp(1.0f - d / (r_eff * 1.15f), 0.0f, 1.0f);
            const float env = u * u * (3.0f - 2.0f * u);
            const float dep = depth_max * env;
            p.positions[i * 3u + 0u] -= cav_n.x * dep;
            p.positions[i * 3u + 1u] -= cav_n.y * dep;
            p.positions[i * 3u + 2u] -= cav_n.z * dep;
            if (p.vertex_ao.size() == nv) {
              p.vertex_ao[i] = static_cast<uint8_t>(std::min<int>(p.vertex_ao[i], static_cast<int>(125.0f - 95.0f * env)));
            }
          }
        }
        recompute_mesh_normals(p);

        ProceduralBoneMesh wall;
        wall.fma_id = "ICD11:DA09.6_CAVITY";
        wall.name = is_lower ? "DentalCaries_LowerDeepHole" : "DentalCaries_UpperDeepHole";
        wall.material = BoneMaterialKind::CariesLesion;
        wall.hounsfield_units = 45.0f;
        std::vector<int32_t> wmap(nv, -1);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          if (cav_s[a] <= 0.0f && cav_s[b] <= 0.0f && cav_s[c] <= 0.0f) continue;
          for (uint32_t k : {a, b, c}) {
            if (wmap[k] < 0) {
              wmap[k] = static_cast<int32_t>(wall.positions.size() / 3u);
              const Vec3f vn = (p.normals.size() == nv * 3u)
                                   ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]})
                                   : cav_n;
              const float sv = cav_s[k];
              const float off = (sv > 0.0f) ? (0.00005f + 0.00014f * std::sqrt(std::min(1.0f, sv)))
                                            : std::max(-0.00038f, sv * 0.00055f - 0.00005f);
              wall.positions.push_back(p.positions[k * 3u + 0u] + vn.x * off);
              wall.positions.push_back(p.positions[k * 3u + 1u] + vn.y * off);
              wall.positions.push_back(p.positions[k * 3u + 2u] + vn.z * off);
              wall.vertex_ao.push_back(65u);
              wall.vertex_joint_id.push_back(jid);
            }
            wall.indices.push_back(static_cast<uint32_t>(wmap[k]));
          }
        }
        recompute_mesh_normals(wall);
        if (!wall.indices.empty()) extra.push_back(std::move(wall));

        ProceduralBoneMesh pus;
        pus.fma_id = "ICD11:DA09.6_PUS";
        pus.name = is_lower ? "DentalPus_LowerAbscess" : "DentalPus_UpperAbscess";
        pus.material = BoneMaterialKind::PurulentAbscessPus;
        pus.hounsfield_units = 22.0f;
        const Vec3f coro_pus = cav_ctr - cav_n * (depth_max * 0.62f);
        append_lobulated_mass(pus, coro_pus, {rad * 0.52f, rad * 0.36f, rad * 0.52f}, 12, 16, 0.14f, 224u, jid, 8101u);
        const Vec3f apex{tc.ctr.x, tc.ctr.y + root_dir_y * 0.0128f, tc.ctr.z};
        const float r_abs = 0.0028f + 0.0022f * sev;
        append_lobulated_mass(pus, apex, {r_abs, r_abs * 0.92f, r_abs}, 14, 18, 0.16f, 210u, jid, 8102u);
        const Vec3f fist_out = apex + tc.out_dir * (0.0052f + 0.0018f * sev);
        append_organic_bony_tube(pus, {apex, apex + tc.out_dir * 0.0030f, fist_out},
                                 {0.0012f, 0.0009f, 0.0014f}, {0.0012f, 0.0009f, 0.0014f}, 12, 232u, jid);
        recompute_mesh_normals(pus);
        extra.push_back(std::move(pus));

        ProceduralBoneMesh halo;
        halo.fma_id = "ICD11:DA09.6_LYSIS";
        halo.name = is_lower ? "DentalPus_LowerPeriapicalLysis" : "DentalPus_UpperPeriapicalLysis";
        halo.material = BoneMaterialKind::OsteolyticLesion;
        halo.hounsfield_units = 32.0f;
        append_lobulated_mass(halo, apex, {r_abs * 1.24f, r_abs * 1.15f, r_abs * 1.24f}, 12, 16, 0.14f, 80u, jid, 8103u);
        recompute_mesh_normals(halo);
        extra.push_back(std::move(halo));
      }
      for (auto& e : extra) skel.parts.push_back(std::move(e));
      break;
    }
    case SkeletalPathologyKind::DentalRestorativeFilling: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      const uint8_t pos = static_cast<uint8_t>(target_fdi % 10u);
      const bool use_composite =
          (sp.restoration_material == DentalRestorationMaterial::CompositeResin) ||
          (sp.restoration_material == DentalRestorationMaterial::AutoDefault && pos <= 3u);
      const BoneMaterialKind fmat = use_composite ? BoneMaterialKind::DentalCompositeResin : BoneMaterialKind::DentalAmalgam;
      const float fhu = use_composite ? 1450.0f : 8500.0f;
      std::vector<ProceduralBoneMesh> fillings;

      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        std::vector<uint8_t> fdis{target_fdi};
        if (sp.bilateral) {
          const uint8_t q = static_cast<uint8_t>(target_fdi / 10u);
          const uint8_t oq = (q == 1u) ? 2u : ((q == 2u) ? 1u : ((q == 3u) ? 4u : 3u));
          fdis.push_back(static_cast<uint8_t>(oq * 10u + pos));
        }

        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        ProceduralBoneMesh fm;
        fm.fma_id = use_composite ? "ICD11:QA01_COMPOSITE" : "ICD11:QA01_AMALGAM";
        fm.name = is_lower ? "DentalFilling_Lower" : "DentalFilling_Upper";
        fm.material = fmat;
        fm.hounsfield_units = fhu;

        const size_t nv = p.positions.size() / 3u;
        const bool has_n = (p.normals.size() == nv * 3u);
        for (uint8_t fdi : fdis) {
          const auto tc = extract_single_tooth_cluster(p, fdi, is_lower);
          if (tc.count < 8u) continue;
          const bool is_ant = ((fdi % 10u) <= 3u);
          const Vec3f fill_ctr = is_ant
              ? Vec3f{tc.ctr.x, tc.ctr.y + (is_lower ? 0.0004f : -0.0004f), tc.mx.z - 0.0004f}
              : Vec3f{tc.ctr.x, is_lower ? tc.mx.y : tc.mn.y, tc.ctr.z};
          const Vec3f fill_n = is_ant ? tc.out_dir : Vec3f{0.0f, is_lower ? 1.0f : -1.0f, 0.0f};
          const float rx = (is_ant ? 0.0019f : 0.0024f) * (0.72f + 0.34f * sev);
          const float rz = (is_ant ? 0.0018f : 0.0033f) * (0.72f + 0.34f * sev);

          std::vector<float> f_s(nv, -1.0f);
          for (size_t i = 0; i < nv; ++i) {
            if (!tc.mask[i]) continue;
            const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
            if (has_n) {
              const Vec3f vn{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]};
              if (vn.x * fill_n.x + vn.y * fill_n.y + vn.z * fill_n.z < 0.12f) continue;
            }
            const Vec3f dv = vp - fill_ctr;
            const float u = dv.x / std::max(1e-4f, rx);
            const float v = (is_ant ? dv.y : dv.z) / std::max(1e-4f, rz);
            const float waist = is_ant ? 1.0f : (0.86f + 0.22f * std::cos(v * 3.14159f));
            const float rn = std::hypot(u / waist, v);
            f_s[i] = 1.0f - rn;
          }
          std::vector<int32_t> fmap(nv, -1);
          for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
            const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
            if (a >= nv || b >= nv || c >= nv) continue;
            if (f_s[a] <= 0.0f && f_s[b] <= 0.0f && f_s[c] <= 0.0f) continue;
            for (uint32_t k : {a, b, c}) {
              if (fmap[k] < 0) {
                fmap[k] = static_cast<int32_t>(fm.positions.size() / 3u);
                const Vec3f vn = has_n ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]}) : fill_n;
                const float sv = f_s[k];
                const float off = (sv > 0.0f) ? (0.00014f + 0.00024f * std::pow(std::min(1.0f, sv), 0.55f))
                                              : std::max(-0.00042f, sv * 0.00070f - 0.00005f);
                fm.positions.push_back(p.positions[k * 3u + 0u] + vn.x * off);
                fm.positions.push_back(p.positions[k * 3u + 1u] + vn.y * off);
                fm.positions.push_back(p.positions[k * 3u + 2u] + vn.z * off);
                fm.vertex_ao.push_back(232u);
                fm.vertex_joint_id.push_back(jid);
              }
              fm.indices.push_back(static_cast<uint32_t>(fmap[k]));
            }
          }
          const Vec3f plug_ctr = fill_ctr - fill_n * 0.0014f;
          append_lobulated_mass(fm, plug_ctr, {rx * 0.66f, 0.0013f, rz * 0.66f}, 10, 14, 0.06f, 220u, jid, 8201u + fdi);
        }
        recompute_mesh_normals(fm);
        if (!fm.indices.empty()) fillings.push_back(std::move(fm));
      }
      for (auto& fm : fillings) skel.parts.push_back(std::move(fm));
      break;
    }
    case SkeletalPathologyKind::DentalCrownAndBridge: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      const bool use_gold = (sp.restoration_material == DentalRestorationMaterial::GoldAlloy);
      const BoneMaterialKind cmat = use_gold ? BoneMaterialKind::DentalGoldAlloy : BoneMaterialKind::DentalCeramicCrown;
      const float chu = use_gold ? 14000.0f : 3200.0f;
      std::vector<ProceduralBoneMesh> pros;

      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const float root_dir_y = is_lower ? -1.0f : 1.0f;
        const uint8_t quad = static_cast<uint8_t>(target_fdi / 10u);
        const uint8_t pos = static_cast<uint8_t>(std::clamp<int>(target_fdi % 10u, 1, 8));

        ProceduralBoneMesh cr;
        cr.fma_id = sp.include_fixed_bridge ? "ICD11:QA01_BRIDGE3" : (use_gold ? "ICD11:QA01_GOLD" : "ICD11:QA01_ZIRCONIA");
        cr.name = sp.include_fixed_bridge
                      ? (is_lower ? "DentalBridge_Lower3Unit" : "DentalBridge_Upper3Unit")
                      : (is_lower ? "DentalCrown_Lower" : "DentalCrown_Upper");
        cr.material = cmat;
        cr.hounsfield_units = chu;

        ProceduralBoneMesh endo;
        endo.fma_id = "ICD11:QA01_ENDO";
        endo.name = is_lower ? "DentalEndo_LowerGuttaPercha" : "DentalEndo_UpperGuttaPercha";
        endo.material = BoneMaterialKind::GuttaPerchaEndo;
        endo.hounsfield_units = 2600.0f;

        auto crown_one = [&](uint8_t fdi, bool is_pontic) -> Vec3f {
          const auto tc = extract_single_tooth_cluster(p, fdi, is_lower);
          if (tc.count < 8u) return tc.ctr;
          append_conformal_tooth_crown_shell(cr, p, tc, 0.00018f, 240u, jid);
          remove_masked_triangles(p, tc.mask);
          if (is_pontic) {
            remove_natural_root_at(skel, is_lower, tc.ctr);
          } else if (sp.include_root_canal_endo || sev >= 0.75f) {
            append_endo_gutta_percha(endo, tc.ctr, root_dir_y, (fdi % 10u) >= 6u, jid);
          }
          return tc.ctr;
        };

        if (sp.include_fixed_bridge) {
          const uint8_t mid_p = static_cast<uint8_t>(std::clamp<int>(pos, 2, 7));
          const Vec3f c_a = crown_one(static_cast<uint8_t>(quad * 10u + (mid_p - 1u)), false);
          const Vec3f c_m = crown_one(static_cast<uint8_t>(quad * 10u + mid_p), true);
          const Vec3f c_b = crown_one(static_cast<uint8_t>(quad * 10u + (mid_p + 1u)), false);
          append_organic_bony_tube(cr, {c_a, (c_a + c_m) * 0.5f, c_m}, {0.0020f, 0.0018f, 0.0020f}, {0.0020f, 0.0018f, 0.0020f}, 14, 232u, jid);
          append_organic_bony_tube(cr, {c_m, (c_m + c_b) * 0.5f, c_b}, {0.0020f, 0.0018f, 0.0020f}, {0.0020f, 0.0018f, 0.0020f}, 14, 232u, jid);
        } else {
          (void)crown_one(target_fdi, false);
        }

        recompute_mesh_normals(cr);
        if (!cr.indices.empty()) pros.push_back(std::move(cr));
        if (!endo.indices.empty()) {
          recompute_mesh_normals(endo);
          pros.push_back(std::move(endo));
        }
      }
      for (auto& pr : pros) skel.parts.push_back(std::move(pr));
      break;
    }
    case SkeletalPathologyKind::DentalImplantFixture: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      const bool use_gold = (sp.restoration_material == DentalRestorationMaterial::GoldAlloy);
      std::vector<ProceduralBoneMesh> imp_parts;

      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const float root_dir_y = is_lower ? -1.0f : 1.0f;
        std::vector<uint8_t> fdis{target_fdi};
        if (sp.bilateral) {
          const uint8_t q = static_cast<uint8_t>(target_fdi / 10u);
          const uint8_t pos = static_cast<uint8_t>(target_fdi % 10u);
          const uint8_t oq = (q == 1u) ? 2u : ((q == 2u) ? 1u : ((q == 3u) ? 4u : 3u));
          fdis.push_back(static_cast<uint8_t>(oq * 10u + pos));
        }

        ProceduralBoneMesh ti_screw;
        ti_screw.fma_id = "ICD11:QA01_IMPLANT_TI";
        ti_screw.name = is_lower ? "DentalImplant_LowerTitaniumScrew" : "DentalImplant_UpperTitaniumScrew";
        ti_screw.material = BoneMaterialKind::TitaniumImplant;
        ti_screw.hounsfield_units = 4800.0f;

        ProceduralBoneMesh cr;
        cr.fma_id = "ICD11:QA01_IMPLANT_CROWN";
        cr.name = is_lower ? "DentalImplant_LowerCrown" : "DentalImplant_UpperCrown";
        cr.material = use_gold ? BoneMaterialKind::DentalGoldAlloy : BoneMaterialKind::DentalCeramicCrown;
        cr.hounsfield_units = use_gold ? 14000.0f : 3200.0f;

        for (uint8_t fdi : fdis) {
          const auto tc = extract_single_tooth_cluster(p, fdi, is_lower);
          if (tc.count < 8u) continue;
          const Vec3f crest_pt{tc.ctr.x, is_lower ? tc.mn.y : tc.mx.y, tc.ctr.z};
          const bool is_molar = ((fdi % 10u) >= 6u);
          const float rad = is_molar ? 0.00225f : 0.00180f;
          const float len = 0.0102f + 0.0016f * sev;
          append_conformal_tooth_crown_shell(cr, p, tc, 0.00016f, 242u, jid);
          remove_masked_triangles(p, tc.mask);
          remove_natural_root_at(skel, is_lower, tc.ctr);
          append_threaded_titanium_implant(ti_screw, crest_pt, root_dir_y, len, rad, 9, jid);
        }
        recompute_mesh_normals(ti_screw);
        recompute_mesh_normals(cr);
        if (!ti_screw.indices.empty()) imp_parts.push_back(std::move(ti_screw));
        if (!cr.indices.empty()) imp_parts.push_back(std::move(cr));
      }
      for (auto& ip : imp_parts) skel.parts.push_back(std::move(ip));
      break;
    }
    case SkeletalPathologyKind::DentalAttritionBruxism: {
      const float wear_m = 0.0008f + 0.0022f * sev;
      std::vector<ProceduralBoneMesh> dentin_islands;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        const auto bb = compute_bone_bbox(p);
        const float span_z = std::max(0.020f, bb.mx.z - bb.mn.z);
        const Vec3f arch_ctr{bb.ctr.x, bb.ctr.y, bb.mn.z + 0.14f * span_z};
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const size_t nv = p.positions.size() / 3u;
        const float dir_y = is_lower ? 1.0f : -1.0f;

        // Connected-component tooth clustering so EVERY individual tooth wears on ONE continuous
        // C-infinity Curve-of-Wilson plane — completely eliminating discrete angular-bin staircase steps!
        std::vector<std::vector<uint32_t>> adj(nv);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          adj[a].push_back(b); adj[a].push_back(c);
          adj[b].push_back(a); adj[b].push_back(c);
          adj[c].push_back(a); adj[c].push_back(b);
        }
        std::vector<int32_t> comp(nv, -1);
        struct ToothPlane {
          float cut_y = 0.0f;
          float cx = 0.0f, cz = 0.0f;
          float bx = 0.0f, bz = 1.0f;
          float tilt = 0.0f;
        };
        std::vector<ToothPlane> planes;
        std::vector<uint32_t> q;
        q.reserve(1024u);
        for (size_t seed = 0; seed < nv; ++seed) {
          if (comp[seed] >= 0) continue;
          const int32_t cid = static_cast<int32_t>(planes.size());
          q.clear();
          q.push_back(static_cast<uint32_t>(seed));
          comp[seed] = cid;
          std::vector<float> ys;
          ys.reserve(512u);
          double sx = 0.0, sz = 0.0;
          for (size_t qi = 0; qi < q.size(); ++qi) {
            const uint32_t u = q[qi];
            sx += p.positions[u * 3u + 0u];
            ys.push_back(p.positions[u * 3u + 1u]);
            sz += p.positions[u * 3u + 2u];
            for (uint32_t nb : adj[u]) {
              if (comp[nb] < 0) {
                comp[nb] = cid;
                q.push_back(nb);
              }
            }
          }
          std::sort(ys.begin(), ys.end());
          const size_t n_cl = ys.size();
          // 97th (lower) / 3rd (upper) percentile cusp height gives stable smooth attrition ceiling per tooth
          const float tip_y = is_lower
              ? ys[std::min(n_cl - 1u, static_cast<size_t>(0.97f * static_cast<float>(n_cl - 1u)))]
              : ys[static_cast<size_t>(0.03f * static_cast<float>(n_cl - 1u))];
          const float cx = static_cast<float>(sx / std::max<size_t>(1u, n_cl));
          const float cz = static_cast<float>(sz / std::max<size_t>(1u, n_cl));
          const float rdx = cx - arch_ctr.x;
          const float rdz = cz - arch_ctr.z;
          const float rlen = std::sqrt(rdx * rdx + rdz * rdz) + 1e-6f;
          // Physiological Curve of Wilson transverse inclination (~5 deg: mandibular buccal / maxillary palatal)
          ToothPlane tp;
          tp.cut_y = tip_y - dir_y * wear_m;
          tp.cx = cx; tp.cz = cz;
          tp.bx = rdx / rlen; tp.bz = rdz / rlen;
          tp.tilt = is_lower ? -0.075f : 0.075f;
          planes.push_back(tp);
        }

        auto sstep = [](float e0, float e1, float x) noexcept {
          const float t = std::clamp((x - e0) / std::max(1e-7f, e1 - e0), 0.0f, 1.0f);
          return t * t * (3.0f - 2.0f * t);
        };

        std::vector<float> dent_s(nv, -1.0f);
        std::vector<float> facet_w(nv, 0.0f);
        const float fillet_r = 0.0020f;  // 2.0 mm strictly-subtractive burnished physiological enamel rounding radius
        for (size_t i = 0; i < nv; ++i) {
          const float vx = p.positions[i * 3u], vy = p.positions[i * 3u + 1u], vz = p.positions[i * 3u + 2u];
          const auto& tp = planes[static_cast<size_t>(comp[i])];
          const float radial = (vx - tp.cx) * tp.bx + (vz - tp.cz) * tp.bz;
          const float plane_y = tp.cut_y + tp.tilt * radial;
          const float d = dir_y * (vy - plane_y);
          // Strictly-monotone, strictly-subtractive quadratic smooth-min (`smin`) fillet:
          //   - For d <= -R: exact intact axial wall (ZERO upward pulling or pinching!)
          //   - Around d = 0: smooth 45-deg rounded enamel rim curving gracefully onto occlusal table
          //   - For d >= +R: flat ground occlusal plane + subtle concave secondary dentin cupping
          const float h = std::max(fillet_r - std::fabs(d), 0.0f) / fillet_r;
          const float smin_d = std::min(d, 0.0f) - (0.25f * fillet_r) * h * h;
          const float cup_w = sstep(0.32f * wear_m, 0.98f * wear_m, d);
          const float cup_depth = (0.00014f + 0.00018f * sev) * cup_w;
          const float new_d = smin_d - cup_depth;
          p.positions[i * 3u + 1u] = plane_y + dir_y * new_d;
          facet_w[i] = sstep(-fillet_r, 0.45f * fillet_r, d);
          if (d > -0.20f * fillet_r) {
            // Preserve authentic ~1.0-1.3 mm rounded white enamel collar around cupped secondary dentin
            dent_s[i] = std::clamp((d / std::max(0.00050f, wear_m)) - 0.46f, -0.55f, 1.0f);
          }
        }
        // Two gentle Y-fairing passes strictly on the rounded bevel & occlusal facet
        for (int pass = 0; pass < 2; ++pass) {
          std::vector<float> y_next(nv);
          for (size_t i = 0; i < nv; ++i) {
            const float y0 = p.positions[i * 3u + 1u];
            const float fw = facet_w[i];
            if (fw < 0.15f || adj[i].empty()) {
              y_next[i] = y0;
              continue;
            }
            float sy = 0.0f;
            for (uint32_t nb : adj[i]) sy += p.positions[nb * 3u + 1u];
            const float avg_y = sy / static_cast<float>(adj[i].size());
            y_next[i] = y0 + (avg_y - y0) * (0.40f * fw);
          }
          for (size_t i = 0; i < nv; ++i) p.positions[i * 3u + 1u] = y_next[i];
        }
        recompute_mesh_normals(p);

        ProceduralBoneMesh dent;
        dent.fma_id = "ICD11:DA08.2_DENTIN";
        dent.name = is_lower ? "DentalWearDentin_Lower" : "DentalWearDentin_Upper";
        dent.material = BoneMaterialKind::DentalDentin;
        dent.hounsfield_units = 1750.0f;
        std::vector<int32_t> dmap(nv, -1);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          if (dent_s[a] <= 0.0f && dent_s[b] <= 0.0f && dent_s[c] <= 0.0f) continue;
          for (uint32_t k : {a, b, c}) {
            if (dmap[k] < 0) {
              dmap[k] = static_cast<int32_t>(dent.positions.size() / 3u);
              const float sv = dent_s[k];
              // Flush conformal cupped dentin core; feathered smoothly beneath enamel rim at boundary
              const float off = (sv > 0.0f)
                  ? (0.000035f + 0.000030f * std::sqrt(sv))
                  : std::max(-0.00028f, sv * 0.00050f - 0.00003f);
              dent.positions.push_back(p.positions[k * 3u + 0u]);
              dent.positions.push_back(p.positions[k * 3u + 1u] + dir_y * off);
              dent.positions.push_back(p.positions[k * 3u + 2u]);
              dent.vertex_ao.push_back(202u);
              dent.vertex_joint_id.push_back(jid);
            }
            dent.indices.push_back(static_cast<uint32_t>(dmap[k]));
          }
        }
        recompute_mesh_normals(dent);
        if (!dent.indices.empty()) dentin_islands.push_back(std::move(dent));
      }
      for (auto& di : dentin_islands) skel.parts.push_back(std::move(di));
      break;
    }
    case SkeletalPathologyKind::DentalExtrinsicStaining: {
      std::vector<ProceduralBoneMesh> stains;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        const auto bb = compute_bone_bbox(p);
        const float span_z = std::max(0.020f, bb.mx.z - bb.mn.z);
        const Vec3f arch_ctr{bb.ctr.x, bb.ctr.y, bb.mn.z + 0.14f * span_z};
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const size_t nv = p.positions.size() / 3u;
        const bool has_n = (p.normals.size() == nv * 3u);
        const bool has_ao = (p.vertex_ao.size() == nv);

        std::array<float, 32> bin_cej_y{};
        bin_cej_y.fill(is_lower ? 1e9f : -1e9f);
        auto arch_param = [&](float x, float z) -> float {
          const float ang = std::atan2(x - arch_ctr.x, std::max(0.002f, z - arch_ctr.z));
          return std::clamp((ang + 1.55f) / 3.10f, 0.0f, 1.0f) * 31.0f;
        };
        for (size_t i = 0; i < nv; ++i) {
          const size_t b = static_cast<size_t>(std::round(arch_param(p.positions[i * 3u], p.positions[i * 3u + 2u])));
          const float vy = p.positions[i * 3u + 1u];
          if (is_lower) bin_cej_y[b] = std::min(bin_cej_y[b], vy);
          else bin_cej_y[b] = std::max(bin_cej_y[b], vy);
        }
        // Fill sparse bins & linearly interpolate so staining has zero angular-bin steps
        const float fallback_cej = is_lower ? bb.mn.y : bb.mx.y;
        for (size_t b = 0; b < 32u; ++b) {
          if (std::fabs(bin_cej_y[b]) > 1e8f) bin_cej_y[b] = fallback_cej;
        }
        auto eval_cej = [&](float x, float z) -> float {
          const float fp = arch_param(x, z);
          const size_t b0 = static_cast<size_t>(std::floor(fp));
          const size_t b1 = std::min<size_t>(31u, b0 + 1u);
          const float ft = fp - static_cast<float>(b0);
          return bin_cej_y[b0] * (1.0f - ft) + bin_cej_y[b1] * ft;
        };

        std::vector<float> st_off(nv, -0.00035f);
        for (size_t i = 0; i < nv; ++i) {
          const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          const Vec3f vn = has_n ? norm3({p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]})
                                 : norm3({vp.x - arch_ctr.x, 0.0f, vp.z - arch_ctr.z});
          const float ref_cej = eval_cej(vp.x, vp.z);
          const float h_cej = is_lower ? std::max(0.0f, vp.y - ref_cej) : std::max(0.0f, ref_cej - vp.y);
          const float ao_crev = has_ao ? std::clamp((205.0f - static_cast<float>(p.vertex_ao[i])) / 85.0f, 0.0f, 1.0f) : 0.0f;
          const Vec3f out_d = norm3({vp.x - arch_ctr.x, 0.0f, vp.z - arch_ctr.z});
          const float lingual_w = std::clamp((-(vn.x * out_d.x + vn.z * out_d.z) + 0.25f) / 0.85f, 0.0f, 1.0f);
          const float wave = 0.00075f * std::sin(vp.x * 520.0f + vp.z * 410.0f) + 0.00040f * std::cos(vp.y * 980.0f);
          const float band = (0.0016f + 0.0022f * sev) * (0.72f + 0.55f * lingual_w) + 0.0018f * ao_crev + wave;
          const float s_st = (band - h_cej) / std::max(0.0005f, band);
          if (has_ao) {
            const float tint_drop = (22.0f + 58.0f * std::clamp(s_st + 0.35f, 0.0f, 1.0f)) * sev;
            p.vertex_ao[i] = static_cast<uint8_t>(std::max(55, static_cast<int>(p.vertex_ao[i]) - static_cast<int>(tint_drop)));
          }
          if (s_st > 0.0f) {
            st_off[i] = (0.00004f + 0.00006f * sev) * std::sqrt(std::min(1.0f, s_st));
          } else {
            st_off[i] = std::clamp(s_st * 0.00065f - 0.00004f, -0.00035f, -0.00004f);
          }
        }

        ProceduralBoneMesh st;
        st.fma_id = "ICD11:DA07.0_TAR";
        st.name = is_lower ? "DentalStain_LowerTobaccoTar" : "DentalStain_UpperTobaccoTar";
        st.material = BoneMaterialKind::CariesLesion;
        st.hounsfield_units = 20.0f;
        std::vector<int32_t> smap(nv, -1);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          if (st_off[a] <= 0.0f && st_off[b] <= 0.0f && st_off[c] <= 0.0f) continue;
          for (uint32_t k : {a, b, c}) {
            if (smap[k] < 0) {
              smap[k] = static_cast<int32_t>(st.positions.size() / 3u);
              const Vec3f vn = has_n ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]})
                                     : Vec3f{0.0f, 0.0f, 1.0f};
              st.positions.push_back(p.positions[k * 3u + 0u] + vn.x * st_off[k]);
              st.positions.push_back(p.positions[k * 3u + 1u] + vn.y * st_off[k]);
              st.positions.push_back(p.positions[k * 3u + 2u] + vn.z * st_off[k]);
              st.vertex_ao.push_back(135u);
              st.vertex_joint_id.push_back(jid);
            }
            st.indices.push_back(static_cast<uint32_t>(smap[k]));
          }
        }
        recompute_mesh_normals(st);
        if (!st.indices.empty()) stains.push_back(std::move(st));
      }
      for (auto& st : stains) skel.parts.push_back(std::move(st));
      break;
    }
    case SkeletalPathologyKind::DentalToothLossEdentulism: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        std::vector<uint8_t> fdis{target_fdi};
        if (sp.bilateral) {
          const uint8_t q = static_cast<uint8_t>(target_fdi / 10u);
          const uint8_t pos = static_cast<uint8_t>(target_fdi % 10u);
          const uint8_t oq = (q == 1u) ? 2u : ((q == 2u) ? 1u : ((q == 3u) ? 4u : 3u));
          fdis.push_back(static_cast<uint8_t>(oq * 10u + pos));
        }
        for (uint8_t fdi : fdis) {
          const auto tc = extract_single_tooth_cluster(p, fdi, is_lower);
          if (tc.count < 8u) continue;
          remove_masked_triangles(p, tc.mask);
          remove_natural_root_at(skel, is_lower, tc.ctr);
          auto* alv = find_bone_mut(skel, is_lower ? "LowerAlveolarProcess16" : "UpperAlveolarProcess16");
          if (alv && !alv->positions.empty()) {
            const size_t anv = alv->positions.size() / 3u;
            for (size_t i = 0; i < anv; ++i) {
              const float dx = alv->positions[i * 3u] - tc.ctr.x;
              const float dz = alv->positions[i * 3u + 2u] - tc.ctr.z;
              const float d2 = dx * dx + dz * dz;
              if (d2 < 0.006f * 0.006f) {
                const float w = std::exp(-d2 / (0.0036f * 0.0036f));
                alv->positions[i * 3u + 1u] += (is_lower ? -1.0f : 1.0f) * (0.0022f * sev * w);
              }
            }
            recompute_mesh_normals(*alv);
          }
        }
      }
      break;
    }
    default:
      break;
  }
}

}  // namespace

SitePlausibilityReport evaluate_pathology_site_plausibility(
    SkeletalPathologyKind kind, AnatomicalSiteId site) noexcept {
  using K = SkeletalPathologyKind;
  using S = AnatomicalSiteId;
  using T = PathologyPlausibilityTier;
  SitePlausibilityReport r{kind, site, T::AnatomicallyImpossible, 0.0,
                           "Not anatomically plausible at this target region.", "See clinical site profile."};

  if (kind == K::Healthy) {
    return {kind, site, T::ClassicPrimary, 100.0, "Healthy baseline applies across all adult skeletal regions.", "All regions"};
  }

  switch (kind) {
    case K::OsteosarcomaDistalFemur:
    case K::OsteosarcomaProximalTibia:
      r.preferred_sites = "Distal Femur Metaphysis (40%), Proximal Tibia (18%), Proximal Humerus (10%)";
      if (site == S::FemurMetaphysis) return {kind, site, T::ClassicPrimary, 40.0, "Most common primary osteosarcoma site (~40% of adult cases, rapid growth-plate turnover).", r.preferred_sites};
      if (site == S::TibiaMetaphysis) return {kind, site, T::ClassicPrimary, 18.0, "Second most frequent primary osteosarcoma site (~18%).", r.preferred_sites};
      if (site == S::PelvisAcetabulum || site == S::JawAlveolarArch || site == S::FemurDiaphysis)
        return {kind, site, T::KnownSecondary, 7.0, "Recognized secondary adult/older-adult osteosarcoma location (pelvis, jaw, or diaphysis).", r.preferred_sites};
      if (site == S::CraniumVault || site == S::ThoracicLumbarSpine || site == S::RadiusUlnaForearm)
        return {kind, site, T::RarePossible, 2.0, "Rare primary site (<2%); occasionally secondary to Paget's disease or radiation.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: dental enamel is acellular mineralized tissue without osteoblastic progenitors.", r.preferred_sites};
      return {kind, site, T::RarePossible, 0.8, "Extremely rare (<1%) in small tubular bones of hands/feet.", r.preferred_sites};

    case K::EwingSarcomaDiaphysis:
      r.preferred_sites = "Femoral/Humeral Diaphysis (38%), Pelvis (25%), Ribs/Spine (14%)";
      if (site == S::FemurDiaphysis || site == S::PelvisAcetabulum)
        return {kind, site, T::ClassicPrimary, 35.0, "Classic Ewing sarcoma predilection: long-bone diaphysis (onion-skin periosteum) & pelvis.", r.preferred_sites};
      if (site == S::FemurMetaphysis || site == S::TibiaMetaphysis || site == S::ThoracicLumbarSpine || site == S::SternumCostalArch)
        return {kind, site, T::KnownSecondary, 12.0, "Recognized secondary Ewing location in ribs, spine, or metadiaphysis.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible in acellular dental enamel or gingival biofilm.", r.preferred_sites};
      return {kind, site, T::RarePossible, 1.5, "Uncommon site (<2%) for Ewing sarcoma.", r.preferred_sites};

    case K::OsteochondromaExostosis:
      r.preferred_sites = "Distal Femur (35%), Proximal Tibia (20%), Proximal Humerus (15%)";
      if (site == S::FemurMetaphysis || site == S::TibiaMetaphysis)
        return {kind, site, T::ClassicPrimary, 35.0, "Hallmark endochondral metaphyseal site (~55% around the knee joint).", r.preferred_sites};
      if (site == S::PelvisAcetabulum || site == S::RadiusUlnaForearm || site == S::HandDigits || site == S::FootHalluxRay)
        return {kind, site, T::KnownSecondary, 8.0, "Known secondary endochondral osteochondroma site.", r.preferred_sites};
      if (site == S::CraniumVault || site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: cranial vault forms via intramembranous ossification (no growth plate), and enamel has no cartilage.", r.preferred_sites};
      return {kind, site, T::RarePossible, 2.0, "Uncommon axial osteochondroma site.", r.preferred_sites};

    case K::CranialOsteoma:
      r.preferred_sites = "Frontal/Parietal Cranial Vault & Paranasal Sinuses (85%), Mandible (12%)";
      if (site == S::CraniumVault)
        return {kind, site, T::ClassicPrimary, 85.0, "Classic intramembranous ivory osteoma site on frontal/parietal outer table or frontal sinus.", r.preferred_sites};
      if (site == S::JawAlveolarArch)
        return {kind, site, T::KnownSecondary, 12.0, "Known secondary mandibular/maxillary osteoma site (Gardner syndrome association).", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Ivory osteomas arise almost exclusively in craniofacial intramembranous bone, not appendicular skeleton.", r.preferred_sites};

    case K::ChondrosarcomaPelvis:
      r.preferred_sites = "Pelvis/Ilium (31%), Proximal Femur (21%), Ribs/Sternum (15%)";
      if (site == S::PelvisAcetabulum || site == S::FemurMetaphysis)
        return {kind, site, T::ClassicPrimary, 31.0, "Primary adult chondrosarcoma predilection site (~50% pelvis and proximal femur).", r.preferred_sites};
      if (site == S::SternumCostalArch || site == S::TibiaMetaphysis || site == S::ThoracicLumbarSpine)
        return {kind, site, T::KnownSecondary, 14.0, "Recognized secondary costal, sternal, or metaphyseal chondrosarcoma location.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible in dental enamel/gingiva.", r.preferred_sites};
      return {kind, site, T::RarePossible, 2.0, "Rare distal chondrosarcoma site (<2%).", r.preferred_sites};

    case K::MultipleMyelomaLytic:
      r.preferred_sites = "Axial Spine (65%), Cranial Vault (55%), Pelvis (50%), Proximal Femora (35%)";
      if (site == S::CraniumVault || site == S::ThoracicLumbarSpine || site == S::PelvisAcetabulum || site == S::FemurMetaphysis)
        return {kind, site, T::ClassicPrimary, 60.0, "High red-marrow hematopoietic site — hallmark location for punched-out myeloma lesions.", r.preferred_sites};
      if (site == S::SternumCostalArch || site == S::JawAlveolarArch || site == S::FemurDiaphysis)
        return {kind, site, T::KnownSecondary, 20.0, "Common secondary marrow-bearing site in active multiple myeloma.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: myeloma arises from bone-marrow plasma cells, not tooth enamel.", r.preferred_sites};
      return {kind, site, T::RarePossible, 1.5, "Rare distal yellow-marrow site (<2%).", r.preferred_sites};

    case K::DentalCaries:
      r.preferred_sites = "Permanent Dental Enamel Crowns (Occlusal fissures, proximal contacts & CEJ — 100%)";
      if (site == S::DentalEnamelCrowns)
        return {kind, site, T::ClassicPrimary, 100.0, "Primary site: acidogenic biofilm demineralizes enamel hydroxyapatite & underlying dentin.", r.preferred_sites};
      if (site == S::DentalGingivalCervical)
        return {kind, site, T::KnownSecondary, 28.0, "Root/cervical caries occurs along exposed CEJ cementum in older adults or periodontitis.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: dental caries exclusively affects mineralized tooth tissues (enamel/dentin/cementum).", r.preferred_sites};

    case K::DentalPlaqueAndCalculus:
      r.preferred_sites = "Dental Gingival/Cervical Margin (Wharton lingual lower incisors 88%, Stensen buccal upper molars 76%)";
      if (site == S::DentalGingivalCervical)
        return {kind, site, T::ClassicPrimary, 92.0, "Classic primary site: calcium-phosphate salivary mineral precipitates along gingival CEJ near Wharton & Stensen ducts.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::JawAlveolarArch)
        return {kind, site, T::KnownSecondary, 45.0, "Biofilm extends onto crown fissures and triggers horizontal periodontal alveolar crest resorption.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible outside the oral dentogingival environment.", r.preferred_sites};

    case K::EnamelHypoplasiaFluorosis:
      r.preferred_sites = "Permanent Dental Enamel Crowns (Labial incisors, canines & premolars — 100%)";
      if (site == S::DentalEnamelCrowns)
        return {kind, site, T::ClassicPrimary, 100.0, "Ameloblast secretory disturbance during crown mineralization causes permanent horizontal enamel defects.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible outside ameloblast-formed dental enamel.", r.preferred_sites};

    case K::DentalDeepCavityAndPus:
      r.preferred_sites = "Permanent Dental Crowns & Periapical Jaw Alveolar Bone (100%)";
      if (site == S::DentalEnamelCrowns || site == S::JawAlveolarArch)
        return {kind, site, T::ClassicPrimary, 100.0, "Deep carious pulpal necrosis accumulates purulent pus inside the pulp chamber and drains through periapical jawbone.", r.preferred_sites};
      if (site == S::DentalGingivalCervical)
        return {kind, site, T::KnownSecondary, 45.0, "Periapical abscesses frequently drain via a buccal gingival sinus tract ('gumboil').", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: odontogenic pulpal cavitation and periapical abscesses arise strictly in teeth and alveolar bone.", r.preferred_sites};

    case K::DentalRestorativeFilling:
    case K::DentalCrownAndBridge:
    case K::DentalAttritionBruxism:
    case K::DentalExtrinsicStaining:
      r.preferred_sites = "Erupted Permanent Dental Enamel Crowns (100%)";
      if (site == S::DentalEnamelCrowns)
        return {kind, site, T::ClassicPrimary, 100.0, "Directly restores, wears, or stains erupted permanent dental crowns.", r.preferred_sites};
      if (site == S::DentalGingivalCervical && (kind == K::DentalExtrinsicStaining || kind == K::DentalCrownAndBridge))
        return {kind, site, T::KnownSecondary, 60.0, "Cervical margins accumulate tobacco/coffee stains and seat full-coverage crown finish lines.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: dental fillings, crowns, bruxism attrition, and smoker's stains apply strictly to erupted teeth.", r.preferred_sites};

    case K::DentalImplantFixture:
    case K::DentalToothLossEdentulism:
      r.preferred_sites = "Maxillary & Mandibular Alveolar Ridges / Edentulous Tooth Sockets (100%)";
      if (site == S::JawAlveolarArch || site == S::DentalEnamelCrowns)
        return {kind, site, T::ClassicPrimary, 100.0, "Endosseous titanium dental implants osseointegrate directly into maxillary/mandibular alveolar bone at missing tooth sockets.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: dental implants and tooth loss belong exclusively to maxillary/mandibular tooth sockets.", r.preferred_sites};

    case K::CervicalRibC7:
      r.preferred_sites = "Cervical Vertebra C7 Transverse Process (100%)";
      if (site == S::CervicalSpineC7)
        return {kind, site, T::ClassicPrimary, 100.0, "Embryologically arises strictly from persistent costal element of C7 vertebra (Hox gene boundary).", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: cervical ribs only form at the C7 cervicothoracic boundary.", r.preferred_sites};

    case K::PectusExcavatum:
    case K::PectusCarinatum:
      r.preferred_sites = "Lower Sternum & Costal Cartilages 4-7 (100%)";
      if (site == S::SternumCostalArch)
        return {kind, site, T::ClassicPrimary, 100.0, "Congenital costal cartilage overgrowth deforms the anterior sternochondral wall.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible outside the anterior sternochondral thoracic cage.", r.preferred_sites};

    case K::LumbosacralTransitionalL5:
    case K::AdultScoliosis:
    case K::AnkylosingSpondylitis:
      r.preferred_sites = "Thoracolumbar & Lumbosacral Spine (100%)";
      if (site == S::ThoracicLumbarSpine)
        return {kind, site, T::ClassicPrimary, 95.0, "Primary axial vertebral column pathology/transition site.", r.preferred_sites};
      if (site == S::PelvisAcetabulum && kind == K::AnkylosingSpondylitis)
        return {kind, site, T::ClassicPrimary, 90.0, "Bilateral sacroiliitis & SI ankylosis is the earliest hallmark of Ankylosing Spondylitis.", r.preferred_sites};
      if (site == S::CervicalSpineC7 && kind != K::LumbosacralTransitionalL5)
        return {kind, site, T::KnownSecondary, 35.0, "Secondary cervical involvement in advanced spine deformity or bamboo spine.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Structurally restricted to the axial vertebral/sacroiliac column.", r.preferred_sites};

    case K::PolydactylyHand:
      r.preferred_sites = "Hand Digits / Ulnar 5th or Radial 1st Ray (100%)";
      if (site == S::HandDigits || site == S::FootHalluxRay)
        return {kind, site, T::ClassicPrimary, 90.0, "Classic autopod Shh/ZPA digital ray duplication site (hands & feet).", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible outside autopod digital rays (hands/feet).", r.preferred_sites};

    case K::RadialLongitudinalHypoplasia:
      r.preferred_sites = "Radius & Ulna Forearm Ray (100%)";
      if (site == S::RadiusUlnaForearm)
        return {kind, site, T::ClassicPrimary, 100.0, "Preaxial upper-limb radial ray developmental hypoplasia/aplasia.", r.preferred_sites};
      if (site == S::HandDigits)
        return {kind, site, T::KnownSecondary, 60.0, "Frequently accompanied by thumb hypoplasia/aplasia.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Embryologically specific to the preaxial forearm/thumb ray.", r.preferred_sites};

    case K::DevelopmentalHipDysplasia:
      r.preferred_sites = "Acetabulum & Proximal Femur Hip Joint (100%)";
      if (site == S::PelvisAcetabulum || site == S::FemurMetaphysis)
        return {kind, site, T::ClassicPrimary, 100.0, "Congenital shallow acetabular roof & proximal femoral coxa valga/anteversion.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Specific to the coxofemoral (hip) joint.", r.preferred_sites};

    case K::HalluxValgusDeformity:
      r.preferred_sites = "Foot 1st Metatarsophalangeal / Hallux Ray (100%)";
      if (site == S::FootHalluxRay)
        return {kind, site, T::ClassicPrimary, 100.0, "Primary medial MT1 varus & lateral hallux deviation at the 1st MTP joint.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Anatomically unique to the pedal 1st ray (hallux).", r.preferred_sites};

    case K::OsteoporosisSevere:
      r.preferred_sites = "Trabecular-rich Axial Spine (T6-L4), Proximal Femur, Distal Radius (Systemic)";
      if (site == S::ThoracicLumbarSpine || site == S::FemurMetaphysis || site == S::RadiusUlnaForearm || site == S::PelvisAcetabulum)
        return {kind, site, T::ClassicPrimary, 80.0, "Systemic trabecular bone loss peaks at fragility fracture sites (spine, hip, wrist).", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Enamel does not remodel via osteoclasts and is unaffected by systemic osteoporosis.", r.preferred_sites};
      return {kind, site, T::KnownSecondary, 35.0, "Systemic cortical thinning involves all living bone, though fractures cluster centrally.", r.preferred_sites};

    case K::OsteoarthritisHipKnee:
      r.preferred_sites = "Weight-Bearing Knee & Hip Synovial Joints, Hand DIP/CMC1, Spine";
      if (site == S::FemurMetaphysis || site == S::TibiaMetaphysis || site == S::PelvisAcetabulum)
        return {kind, site, T::ClassicPrimary, 85.0, "Major weight-bearing synovial joints with high cartilage wear & osteophyte remodeling.", r.preferred_sites};
      if (site == S::HandDigits || site == S::ThoracicLumbarSpine || site == S::FootHalluxRay)
        return {kind, site, T::KnownSecondary, 40.0, "Common secondary synovial osteoarthritis site (Heberden nodes, facet OA, hallux rigidus).", r.preferred_sites};
      if (site == S::CraniumVault || site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical || site == S::FemurDiaphysis)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: osteoarthritis strictly requires an articulating synovial joint.", r.preferred_sites};
      return {kind, site, T::RarePossible, 5.0, "Low-load synovial joint occasionally affected post-traumatically.", r.preferred_sites};

    case K::PagetsDiseaseTibia:
      r.preferred_sites = "Pelvis (70%), Femur (55%), Lumbar Spine (53%), Skull (42%), Tibia (32%)";
      if (site == S::TibiaMetaphysis || site == S::PelvisAcetabulum || site == S::CraniumVault || site == S::FemurDiaphysis)
        return {kind, site, T::ClassicPrimary, 45.0, "Classic Pagetic mosaic bone-remodeling site (saber shin tibia, cotton-wool skull, pelvic thickening).", r.preferred_sites};
      if (site == S::ThoracicLumbarSpine || site == S::FemurMetaphysis || site == S::JawAlveolarArch)
        return {kind, site, T::KnownSecondary, 30.0, "Common secondary Paget's site (picture-frame vertebrae, maxillary leontiasis).", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: Paget's is an osteoclast/osteoblast bone disorder, not an enamel disease.", r.preferred_sites};
      return {kind, site, T::RarePossible, 3.0, "Rarely involves small distal bones.", r.preferred_sites};

    default:
      return r;
  }
}

PathologyBiomechImpact compute_pathology_biomech_impact(const BodyGenome& g) noexcept {
  // Start from primary `skeletal_pathology`, then compose all active `pathology_layers` multiplicatively!
  PathologyBiomechImpact acc = eval_single_pathology_layer(g, g.skeletal_pathology);
  const double base_hu = 1380.0 - 240.0 * std::clamp((g.age_years - 32.0) / 58.0, 0.0, 1.0);
  const double base_t = acc.bmd_t_score;
  const uint8_t n_extra = std::min<uint8_t>(g.pathology_layer_count, static_cast<uint8_t>(kMaxPathologyLayers));

  for (uint8_t i = 0u; i < n_extra; ++i) {
    const auto sub = eval_single_pathology_layer(g, g.pathology_layers[i]);
    if (sub.active_layer_count == 0u) continue;
    if (acc.active_layer_count == 0u) {
      acc = sub;
      continue;
    }
    acc.active_layer_count += 1u;
    acc.effective_severity_01 = std::max(acc.effective_severity_01, sub.effective_severity_01);
    acc.l5_s1_strength_factor = std::clamp(acc.l5_s1_strength_factor * sub.l5_s1_strength_factor, 0.22, 1.0);
    acc.femur_strength_factor = std::clamp(acc.femur_strength_factor * sub.femur_strength_factor, 0.20, 1.0);
    acc.tibia_strength_factor = std::clamp(acc.tibia_strength_factor * sub.tibia_strength_factor, 0.20, 1.0);
    acc.spinal_rom_factor = std::clamp(acc.spinal_rom_factor * sub.spinal_rom_factor, 0.12, 1.0);
    acc.hip_knee_rom_factor = std::clamp(acc.hip_knee_rom_factor * sub.hip_knee_rom_factor, 0.30, 1.0);
    acc.cortical_thickness_factor = std::clamp(acc.cortical_thickness_factor * sub.cortical_thickness_factor, 0.40, 1.0);
    acc.bite_force_factor = std::clamp(acc.bite_force_factor * sub.bite_force_factor, 0.30, 1.0);
    acc.mean_cortical_hu = std::clamp(acc.mean_cortical_hu + (sub.mean_cortical_hu - base_hu), 580.0, 1800.0);
    acc.bmd_t_score = std::min(acc.bmd_t_score, base_t) + std::min(0.0, sub.bmd_t_score - base_t);
    acc.mirels_score = std::max(acc.mirels_score, sub.mirels_score);
    acc.icdas_stage = std::max(acc.icdas_stage, sub.icdas_stage);
    acc.dental_plaque_index_01 = std::max(acc.dental_plaque_index_01, sub.dental_plaque_index_01);
    acc.dental_calculus_grade = std::max(acc.dental_calculus_grade, sub.dental_calculus_grade);
    acc.periodontal_bone_loss_mm = std::max(acc.periodontal_bone_loss_mm, sub.periodontal_bone_loss_mm);
    acc.dental_wear_mm = std::max(acc.dental_wear_mm, sub.dental_wear_mm);
    acc.dental_stain_index_01 = std::max(acc.dental_stain_index_01, sub.dental_stain_index_01);
    acc.dental_restoration_count += sub.dental_restoration_count;
    acc.has_purulent_abscess = acc.has_purulent_abscess || sub.has_purulent_abscess;
    if (std::fabs(sub.haller_index - 2.5) > std::fabs(acc.haller_index - 2.5)) acc.haller_index = sub.haller_index;
    acc.hallux_valgus_deg = std::max(acc.hallux_valgus_deg, sub.hallux_valgus_deg);
    acc.affects_right_femur = acc.affects_right_femur || sub.affects_right_femur;
    acc.affects_right_tibia = acc.affects_right_tibia || sub.affects_right_tibia;
    acc.affects_spine = acc.affects_spine || sub.affects_spine;
    acc.affects_cranium = acc.affects_cranium || sub.affects_cranium;
    acc.affects_dentition = acc.affects_dentition || sub.affects_dentition;
    acc.has_congenital_anomaly = acc.has_congenital_anomaly || sub.has_congenital_anomaly;
  }
  return acc;
}

void apply_skeletal_pathology_to_skeleton(ProceduralSkeleton& skel, const BodyGenome& genome) {
  apply_single_pathology_layer(skel, genome, genome.skeletal_pathology);
  const uint8_t n_extra = std::min<uint8_t>(genome.pathology_layer_count, static_cast<uint8_t>(kMaxPathologyLayers));
  for (uint8_t i = 0u; i < n_extra; ++i) {
    apply_single_pathology_layer(skel, genome, genome.pathology_layers[i]);
  }
}

}  // namespace bs::anatomy
