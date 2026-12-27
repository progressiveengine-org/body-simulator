// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Neoplastic bone pathology evaluation and 3D synthesis (osteosarcoma, multiple myeloma,
 * Ewing sarcoma, osteochondroma, cranial osteoma, pelvic chondrosarcoma) plus shared
 * mesh geometry builders used across pathology categories.
 */
#include "anatomy/skeleton_pathology.h"
#include "anatomy/pathology/pathology_common.h"

namespace bs::anatomy::pathology_detail {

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

void eval_neoplastic_cases(
    SkeletalPathologyKind kind, PathologyBiomechImpact& r, double sev, bool is_female,
    double age) noexcept {
  switch (kind) {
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
    default:
      break;
  }
}

void apply_neoplastic_layer(
    ProceduralSkeleton& skel, SkeletalPathologyKind kind, const SkeletalPathologySpec& sp,
    float sev) {
  switch (kind) {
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
    default:
      break;
  }
}

}  // namespace bs::anatomy::pathology_detail
