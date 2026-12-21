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
      dst.indices.push_back(a); dst.indices.push_back(c); dst.indices.push_back(b);
      dst.indices.push_back(b); dst.indices.push_back(c); dst.indices.push_back(d);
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

}  // namespace

PathologyBiomechImpact compute_pathology_biomech_impact(const BodyGenome& g) noexcept {
  PathologyBiomechImpact r{};
  r.kind = g.skeletal_pathology.kind;
  const double sev = std::clamp(g.skeletal_pathology.severity_01, 0.0, 1.0);
  const bool is_female = (g.sex == BiologicalSex::Female);
  const double age = g.age_years;

  // Healthy baseline age-adjusted WHO BMD T-score
  const double age_t_drop = std::clamp((age - 30.0) / 55.0, 0.0, 1.2) * (is_female ? 2.1 : 1.35);
  r.bmd_t_score = 0.35 - age_t_drop;
  r.mean_cortical_hu = 1380.0 - 240.0 * std::clamp((age - 32.0) / 58.0, 0.0, 1.0);

  if (r.kind == SkeletalPathologyKind::Healthy || sev <= 1e-4) {
    r.effective_severity_01 = 0.0;
    return r;
  }
  r.effective_severity_01 = sev;

  switch (r.kind) {
    case SkeletalPathologyKind::OsteosarcomaDistalFemur: {
      // PMID:36481668, PMID:17244349, PMID:20213383, PMID:1069603
      // Bimodal adult incidence: ~3.2-4.4/million/yr around 18-25y & secondary peak >=60y
      const double young_peak = std::exp(-std::pow((age - 20.0) / 8.5, 2.0)) * 3.1;
      const double elder_peak = std::exp(-std::pow((age - 68.0) / 14.0, 2.0)) * 2.4;
      const double sex_mult = is_female ? 0.86 : 1.16;
      r.annual_incidence_per_million = (1.1 + young_peak + elder_peak) * sex_mult;
      r.adult_prevalence_pct = r.annual_incidence_per_million * 0.00045;
      r.femur_strength_factor = std::clamp(1.0 - 0.72 * sev, 0.24, 1.0);
      r.tibia_strength_factor = 1.0 - 0.08 * sev;
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.42 * sev, 0.48, 1.0);
      // Mirels score: Lower limb (2) + mixed/lytic (2-3) + pain (2-3) + cortical breadth >=2/3 (2-3) => 8..11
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
      // PMID:38468661, PMID:29429912, PMID:40956405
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
      // PMID:38107796, PMID:33454384, PMID:27446290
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
      // PMID:27630444, PMID:31828343
      const double cobb = std::clamp(
          (g.skeletal_pathology.cobb_angle_deg > 1.0) ? g.skeletal_pathology.cobb_angle_deg : (12.0 + 48.0 * sev),
          0.0, 65.0);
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
      // PMID:19299108, PMID:10875317, PMID:33826929 (elevated HLA-B27 carriage in Northern Europe!)
      const bool n_eu = (g.ancestry == AncestryCluster::NorthernNortheasternEuropean);
      r.adult_prevalence_pct = (n_eu ? 0.92 : 0.38) * (is_female ? 0.65 : 1.35);
      r.annual_incidence_per_million = n_eu ? 72.0 : 32.0;
      // Paradoxical brittle "chalk-stick" fracture susceptibility in rigid fused bamboo spine!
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
      // PMID:35672094, PMID:8978176, PMID:24971870
      r.adult_prevalence_pct = std::clamp((age < 40.0) ? 1.2 : (3.0 + 0.52 * (age - 40.0)), 1.0, 34.0);
      r.annual_incidence_per_million = 4800.0;
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.52 * sev, 0.42, 1.0);
      r.mean_cortical_hu += 165.0 * sev;  // Subchondral sclerosis!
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
      // PMID:27252741
      r.adult_prevalence_pct = (age < 45.0) ? 0.08 : std::clamp(0.4 + 0.09 * (age - 45.0), 0.1, 4.5);
      r.annual_incidence_per_million = (age < 45.0) ? 15.0 : 180.0;
      r.tibia_strength_factor = std::clamp(1.0 - 0.36 * sev, 0.58, 1.0);
      r.femur_strength_factor = std::clamp(1.0 - 0.18 * sev, 0.78, 1.0);
      r.mean_cortical_hu += 120.0 * sev;  // Mosaic sclerotic thickening, yet structurally weaker woven bone
      r.affects_right_tibia = true;
      r.clinical_name = "Paget's Disease of Bone ('Saber Shin')";
      r.icd11_code = "FB85.0";
      r.radiographic_hallmark =
          "Anterior-lateral 'saber shin' tibial bowing, cortical hypertrophy, coarse trabeculae & mosaic woven bone";
      r.pmid_references = "PMID:27252741";
      break;
    }
    case SkeletalPathologyKind::DentalCaries: {
      // PMID:38450159, PMID:29800639, PMID:31774207, PMID:29422476, PMID:31485423, PMID:11680189
      // Untreated permanent-tooth caries affects ~34-44% of living adults globally (~2.0-2.5B adults!)
      const int stage = (g.skeletal_pathology.caries_icdas_stage > 0u)
                            ? static_cast<int>(std::min<uint8_t>(6u, g.skeletal_pathology.caries_icdas_stage))
                            : static_cast<int>(std::clamp(std::lround(1.0 + 5.0 * sev), 1l, 6l));
      r.icdas_stage = stage;
      r.adult_prevalence_pct = std::clamp(33.5 + 0.16 * std::max(0.0, age - 18.0), 33.0, 45.0);
      r.annual_incidence_per_million = 68000.0;
      // Odontogenic pain (hydrodynamic dentinal fluid / irreversible pulpitis, PMID:11680189) & coronal loss
      // sharply reduce maximal functional molar bite force on the affected arch!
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
    default:
      break;
  }

  return r;
}

void apply_skeletal_pathology_to_skeleton(ProceduralSkeleton& skel, const BodyGenome& genome) {
  const auto imp = compute_pathology_biomech_impact(genome);
  if (imp.kind == SkeletalPathologyKind::Healthy || imp.effective_severity_01 <= 1e-4) return;
  const float sev = static_cast<float>(imp.effective_severity_01);

  switch (imp.kind) {
    case SkeletalPathologyKind::OsteosarcomaDistalFemur: {
      synthesize_long_bone_osteosarcoma(
          skel, "Femur_R", "OsteosarcomaFemur_R_Sunburst", "OsteolyticFemur_R_Core",
          0.25f, sev, static_cast<uint8_t>(RigJointId::ThighR));
      break;
    }
    case SkeletalPathologyKind::OsteosarcomaProximalTibia: {
      synthesize_long_bone_osteosarcoma(
          skel, "Tibia_R", "OsteosarcomaTibia_R_Sunburst", "OsteolyticTibia_R_Core",
          0.77f, sev, static_cast<uint8_t>(RigJointId::LowerLegR));
      break;
    }
    case SkeletalPathologyKind::MultipleMyelomaLytic: {
      // Punched-out osteolytic "raindrop skull" + axial/pelvic lytic defects
      std::vector<ProceduralBoneMesh> lesions;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::CorticalBone) continue;
        p.hounsfield_units = std::max(720.0f, p.hounsfield_units - 280.0f * sev);
        const bool is_skull = (p.name == "Head" || p.name == "FrontalBone" || p.name.rfind("Parietal_", 0) == 0);
        const bool is_pelvis = (p.name == "Pelvis_L" || p.name == "Pelvis_R");
        const bool is_femur = (p.name == "Femur_R" || (genome.skeletal_pathology.bilateral && p.name == "Femur_L"));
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
          // Keep skull lesions preferentially on upper cranial vault (classic raindrop calvarium!)
          if (is_skull && fc.y < bb.ctr.y - 0.015f) continue;
          const float rad = (0.0045f + 0.0065f * det_hash(seed + 7u)) * (0.65f + 0.55f * sev);
          foci.push_back({fc, rad});
        }
        // Indent cortex cleanly into sharp punched-out osteolytic pits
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
          append_lobulated_mass(lm, foci[k].first, {r, r, r}, 8, 10, 0.10f, 80u, jid, static_cast<uint32_t>(500u + k));
        }
        recompute_mesh_normals(lm);
        if (!lm.indices.empty()) lesions.push_back(std::move(lm));
      }
      for (auto& lm : lesions) skel.parts.push_back(std::move(lm));
      break;
    }
    case SkeletalPathologyKind::OsteoporosisSevere: {
      // Genant anterior wedge compression of T6-T11 + progressive hyperkyphosis + radiolucency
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
          // Compress anterior half (+Z) vertically toward vertebral mid-plane -> Genant anterior wedge!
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
          (genome.skeletal_pathology.cobb_angle_deg > 1.0) ? genome.skeletal_pathology.cobb_angle_deg : (14.0 + 44.0 * sev),
          0.0, 65.0));
      const float cobb_rad = cobb * (kPi / 180.0f);
      // Find spine vertical span [L5 .. T1]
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
          // Classic S-curve: left lumbar convexity (u ~ 0.22), right thoracic convexity (u ~ 0.68)
          const float s_wave = -std::sin(u * 2.0f * kPi) * 0.55f + std::sin(u * kPi) * 0.45f;
          const float dx = s_wave * (0.072f * cobb_rad);
          // Coupled axial rotation (Nash-Moe) rotating spinous processes toward concavity & creating right rib hump!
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
      // Marginal syndesmophyte ossification ("Bamboo Spine") bridging T1-L5 & disc calcification!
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
      bridges_l.fma_id = "ICD11:FA92_BAMBOO_L";
      bridges_l.name = "SyndesmophyteLumbar_Bamboo";
      bridges_l.material = BoneMaterialKind::SyndesmophyteOssification;
      bridges_l.hounsfield_units = 1320.0f;
      bridges_t.fma_id = "ICD11:FA92_BAMBOO_T";
      bridges_t.name = "SyndesmophyteThoracic_Bamboo";
      bridges_t.material = BoneMaterialKind::SyndesmophyteOssification;
      bridges_t.hounsfield_units = 1320.0f;

      for (size_t k = 0; k + 1 < verts.size(); ++k) {
        const auto& b0 = verts[k].second;
        const auto& b1 = verts[k + 1u].second;
        const bool is_lumbar = (verts[k].first[0] == 'L');
        const float rx = (is_lumbar ? 0.023f : 0.017f) * (1.0f + 0.14f * sev);
        const float rz = (is_lumbar ? 0.018f : 0.015f) * (1.0f + 0.14f * sev);
        // Bridge anterior vertebral body margins across disc space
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
      // Marginal osteophyte collars at right knee/hip (and left if bilateral) + subchondral sclerosis
      std::vector<ProceduralBoneMesh> spurs;
      for (auto& p : skel.parts) {
        const bool is_fem = (p.name == "Femur_R" || (genome.skeletal_pathology.bilateral && p.name == "Femur_L"));
        const bool is_tib = (p.name == "Tibia_R" || (genome.skeletal_pathology.bilateral && p.name == "Tibia_L"));
        if (!is_fem && !is_tib) continue;
        p.hounsfield_units += 165.0f * sev;
        const auto bb = compute_bone_bbox(p);
        const float span = bb.mx.y - bb.mn.y;
        const float y_joint = is_fem ? (bb.mn.y + 0.055f * span) : (bb.mx.y - 0.045f * span);
        const auto [jc, jr] = compute_slice_center_radius(p, y_joint - 0.016f, y_joint + 0.016f);
        ProceduralBoneMesh sp;
        sp.fma_id = "ICD11:FA00_OSTEOPHYTE";
        sp.name = is_fem ? "OsteophyteFemur_R_Knee" : "OsteophyteTibia_R_Plateau";
        sp.material = BoneMaterialKind::SyndesmophyteOssification;
        sp.hounsfield_units = 1520.0f;
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(p.name));
        for (int k = 0; k < 14; ++k) {
          const float a = (static_cast<float>(k) / 14.0f) * 2.0f * kPi;
          const Vec3f d{std::cos(a), is_fem ? -0.25f : 0.25f, std::sin(a)};
          const Vec3f o{jc.x + std::cos(a) * jr * 0.88f, y_joint, jc.z + std::sin(a) * jr * 0.88f};
          append_sunburst_spicule(sp, o, d, 0.007f + 0.008f * sev, 0.0038f, 6, jid);
        }
        recompute_mesh_normals(sp);
        spurs.push_back(std::move(sp));
      }
      for (auto& sp : spurs) skel.parts.push_back(std::move(sp));
      break;
    }
    case SkeletalPathologyKind::PagetsDiseaseTibia: {
      // Anterior-lateral "saber shin" bowing + diaphyseal cortical hypertrophy + mosaic roughness
      for (auto& p : skel.parts) {
        const bool is_tib = (p.name == "Tibia_R" || (genome.skeletal_pathology.bilateral && p.name == "Tibia_L"));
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
          // Classic anterior (+Z) + lateral bowing + 32% shaft hypertrophy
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
      // Sculpt occlusal/proximal carious cavitations directly onto posterior molars of LowerDentition16 / UpperDentition16
      // and append explicit `CariesLesion` (65 HU) + periapical `OsteolyticLesion` meshes for Bone/X-Ray/Slice!
      const int stage = std::max(1, imp.icdas_stage);
      const float s_fac = static_cast<float>(stage) / 6.0f;
      std::vector<ProceduralBoneMesh> caries_meshes;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        const auto bb = compute_bone_bbox(p);
        const float span_x = std::max(0.025f, bb.mx.x - bb.mn.x);
        const float span_z = std::max(0.020f, bb.mx.z - bb.mn.z);
        const float span_y = std::max(0.008f, bb.mx.y - bb.mn.y);
        // Primary mandibular right 1st molar (FDI 46: -X right side, posterior 35% of arch) + optional contralateral molar
        std::vector<Vec3f> loci;
        loci.push_back({bb.ctr.x - 0.36f * span_x, is_lower ? (bb.mx.y - 0.20f * span_y) : (bb.mn.y + 0.20f * span_y),
                        bb.mn.z + 0.34f * span_z});
        if (stage >= 4 || genome.skeletal_pathology.bilateral) {
          loci.push_back({bb.ctr.x + 0.36f * span_x, is_lower ? (bb.mx.y - 0.22f * span_y) : (bb.mn.y + 0.22f * span_y),
                          bb.mn.z + 0.28f * span_z});
        }
        const float rad = 0.0018f + 0.0024f * s_fac;
        const size_t nv = p.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          for (const auto& lc : loci) {
            const float d = len3(vp - lc);
            if (d < rad * 1.4f) {
              const float env = std::exp(-(d * d) / (rad * rad * 0.65f));
              p.positions[i * 3u + 1u] += (is_lower ? -1.0f : 1.0f) * (0.0022f * s_fac * env);
              if (p.vertex_ao.size() == nv) p.vertex_ao[i] = static_cast<uint8_t>(std::min<int>(p.vertex_ao[i], 65));
            }
          }
        }
        recompute_mesh_normals(p);

        ProceduralBoneMesh cm;
        cm.fma_id = "ICD11:DA08.0";
        cm.name = is_lower ? "DentalCaries_LowerMolars" : "DentalCaries_UpperMolars";
        cm.material = BoneMaterialKind::CariesLesion;
        cm.hounsfield_units = 65.0f;
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        for (size_t k = 0; k < loci.size(); ++k) {
          append_lobulated_mass(cm, loci[k], {rad * 0.92f, rad * 0.80f, rad * 0.92f}, 8, 10, 0.16f, 80u, jid, 910u + static_cast<uint32_t>(k));
        }
        recompute_mesh_normals(cm);
        if (!cm.indices.empty()) caries_meshes.push_back(std::move(cm));

        // Advanced ICDAS 5-6 periapical alveolar osteolysis beneath affected mandibular 1st molar!
        if (is_lower && (stage >= 5 || genome.skeletal_pathology.periapical_osteolysis)) {
          ProceduralBoneMesh peri;
          peri.fma_id = "ICD11:DA09.6";
          peri.name = "DentalCaries_PeriapicalOsteolysis_FDI46";
          peri.material = BoneMaterialKind::OsteolyticLesion;
          peri.hounsfield_units = 40.0f;
          const Vec3f apex{loci[0].x, loci[0].y - 0.0135f, loci[0].z};
          append_lobulated_mass(peri, apex, {0.0024f, 0.0022f, 0.0022f}, 8, 10, 0.14f, 85u,
                                static_cast<uint8_t>(RigJointId::Mandible), 955u);
          recompute_mesh_normals(peri);
          caries_meshes.push_back(std::move(peri));
        }
      }
      for (auto& cm : caries_meshes) skel.parts.push_back(std::move(cm));
      break;
    }
    default:
      break;
  }
}

}  // namespace bs::anatomy
