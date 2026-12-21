// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_micro_bones.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_complementary.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float length(const Vec3& a) noexcept { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
Vec3 normalize(const Vec3& a) noexcept {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}

void compute_normals(ProceduralBoneMesh& mesh, uint8_t default_ao = 232u) {
  const size_t nv = mesh.positions.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  if (mesh.vertex_ao.size() != nv) mesh.vertex_ao.assign(nv, default_ao);
  for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3u) {
    const uint32_t i0 = mesh.indices[t], i1 = mesh.indices[t + 1u], i2 = mesh.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3 a{mesh.positions[i0 * 3u], mesh.positions[i0 * 3u + 1u], mesh.positions[i0 * 3u + 2u]};
    const Vec3 b{mesh.positions[i1 * 3u], mesh.positions[i1 * 3u + 1u], mesh.positions[i1 * 3u + 2u]};
    const Vec3 c{mesh.positions[i2 * 3u], mesh.positions[i2 * 3u + 1u], mesh.positions[i2 * 3u + 2u]};
    const Vec3 fn = cross(b - a, c - a);
    for (uint32_t k : {i0, i1, i2}) {
      mesh.normals[k * 3u + 0u] += fn.x;
      mesh.normals[k * 3u + 1u] += fn.y;
      mesh.normals[k * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3 n = normalize({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]});
    mesh.normals[i * 3u + 0u] = n.x;
    mesh.normals[i * 3u + 1u] = n.y;
    mesh.normals[i * 3u + 2u] = n.z;
  }
}

void append_tube(
    ProceduralBoneMesh& dst, const std::vector<Vec3>& pts, const std::vector<float>& radii,
    int segs = 10, uint8_t ao = 230u, bool cap_ends = true) {
  if (pts.size() < 2u || pts.size() != radii.size()) return;
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t n = pts.size();
  Vec3 prev_u{1.0f, 0.0f, 0.0f};
  for (size_t i = 0; i < n; ++i) {
    const Vec3 t = normalize((i == 0) ? (pts[1] - pts[0])
                                      : ((i + 1 == n) ? (pts[n - 1] - pts[n - 2]) : (pts[i + 1] - pts[i - 1])));
    Vec3 u;
    if (i == 0) {
      const Vec3 ref = (std::fabs(t.y) < 0.85f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
      u = normalize(cross(t, ref));
    } else {
      u = prev_u - t * (prev_u.x * t.x + prev_u.y * t.y + prev_u.z * t.z);
      u = (length(u) > 1e-5f) ? normalize(u) : normalize(cross(t, Vec3{0.0f, 1.0f, 0.0f}));
    }
    prev_u = u;
    const Vec3 v = cross(t, u);
    const float r = radii[i];
    for (int s = 0; s < segs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      const Vec3 q = pts[i] + u * (std::cos(th) * r) + v * (std::sin(th) * r);
      dst.positions.push_back(q.x);
      dst.positions.push_back(q.y);
      dst.positions.push_back(q.z);
      dst.vertex_ao.push_back(ao);
    }
  }
  for (size_t i = 0; i + 1 < n; ++i) {
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t i0 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(s));
      const uint32_t i1 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(sn));
      const uint32_t i2 = base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(s));
      const uint32_t i3 = base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(sn));
      dst.indices.push_back(i0); dst.indices.push_back(i2); dst.indices.push_back(i1);
      dst.indices.push_back(i1); dst.indices.push_back(i2); dst.indices.push_back(i3);
    }
  }
  if (cap_ends) {
    const uint32_t c0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    dst.positions.push_back(pts.front().x); dst.positions.push_back(pts.front().y); dst.positions.push_back(pts.front().z);
    dst.vertex_ao.push_back(ao);
    const uint32_t c1 = c0 + 1u;
    dst.positions.push_back(pts.back().x); dst.positions.push_back(pts.back().y); dst.positions.push_back(pts.back().z);
    dst.vertex_ao.push_back(ao);
    const uint32_t last_ring = base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(segs));
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      dst.indices.push_back(c0); dst.indices.push_back(base + static_cast<uint32_t>(s)); dst.indices.push_back(base + static_cast<uint32_t>(sn));
      dst.indices.push_back(c1); dst.indices.push_back(last_ring + static_cast<uint32_t>(sn)); dst.indices.push_back(last_ring + static_cast<uint32_t>(s));
    }
  }
}

void append_ellipsoid(
    ProceduralBoneMesh& dst, const Vec3& ctr, const Vec3& rad, int lat = 10, int lon = 14, uint8_t ao = 225u) {
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int iy = 0; iy <= lat; ++iy) {
    const float phi = (static_cast<float>(iy) / static_cast<float>(lat)) * kPi;
    const float sp = std::sin(phi), cp = std::cos(phi);
    for (int ix = 0; ix <= lon; ++ix) {
      const float th = (static_cast<float>(ix) / static_cast<float>(lon)) * 2.0f * kPi;
      dst.positions.push_back(ctr.x + sp * std::cos(th) * rad.x);
      dst.positions.push_back(ctr.y + cp * rad.y);
      dst.positions.push_back(ctr.z + sp * std::sin(th) * rad.z);
      dst.vertex_ao.push_back(ao);
    }
  }
  const int st = lon + 1;
  for (int iy = 0; iy < lat; ++iy) {
    for (int ix = 0; ix < lon; ++ix) {
      const uint32_t a = base + static_cast<uint32_t>(iy * st + ix);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(st);
      const uint32_t d = c + 1u;
      dst.indices.push_back(a); dst.indices.push_back(c); dst.indices.push_back(b);
      dst.indices.push_back(b); dst.indices.push_back(c); dst.indices.push_back(d);
    }
  }
}

Vec3 quad_bezier(const Vec3& p0, const Vec3& p1, const Vec3& p2, float t) noexcept {
  const float u = 1.0f - t;
  return p0 * (u * u) + p1 * (2.0f * u * t) + p2 * (t * t);
}

struct BBox {
  Vec3 mn{1e9f, 1e9f, 1e9f};
  Vec3 mx{-1e9f, -1e9f, -1e9f};
  Vec3 ctr{0.0f, 0.0f, 0.0f};
  bool valid = false;
};

BBox mesh_bbox(const ProceduralBoneMesh& m) {
  BBox b{};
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

uint32_t resolve_specimen_icdas_stage(const BodyGenome& g) noexcept {
  if (g.skeletal_pathology.caries_icdas_stage > 0u) {
    return std::min<uint32_t>(6u, g.skeletal_pathology.caries_icdas_stage);
  }
  if (g.skeletal_pathology.kind == SkeletalPathologyKind::DentalCaries &&
      g.skeletal_pathology.severity_01 > 0.01) {
    return static_cast<uint32_t>(std::clamp(std::lround(1.0 + 5.0 * g.skeletal_pathology.severity_01), 1l, 6l));
  }
  // Default clinical educational specimen shows classic ICDAS Stage 5 deep dentinal caries approaching pulp!
  return 5u;
}

/// Evaluates anatomical 5-cusp mandibular first molar (`FDI 46`) occlusal height relief (in meters).
float molar_5cusp_relief(float nx, float nz, float wear_01) noexcept {
  // 5 physiological cusps of mandibular 1st molar (PMID:29422476):
  //   Mesiobuccal (+0.52,+0.55), Distobuccal (-0.08,+0.58), Distal (-0.64,+0.38),
  //   Mesiolingual (+0.48,-0.55), Distolingual (-0.42,-0.55)
  static constexpr std::array<std::array<float, 3>, 5> kCusps = {{
      { 0.52f,  0.55f, 0.00145f},
      {-0.08f,  0.58f, 0.00135f},
      {-0.64f,  0.38f, 0.00110f},
      { 0.48f, -0.55f, 0.00160f},
      {-0.42f, -0.55f, 0.00150f},
  }};
  float h = -0.00055f;  // Central developmental fossa floor
  for (const auto& c : kCusps) {
    const float dx = nx - c[0];
    const float dz = nz - c[1];
    h += c[2] * std::exp(-(dx * dx + dz * dz) / 0.16f);
  }
  return h * (1.0f - 0.52f * wear_01);
}

/// Builds a watertight crown shell (used for both Enamel outer shell and Dentin coronal core).
void build_molar_crown_mesh(
    ProceduralBoneMesh& out, float rx, float rz, float y_bot, float y_top,
    float wear_01, float caries_depth_m, float caries_rad_m, bool indent_caries, uint8_t ao_base) {
  constexpr int kSideRings = 12;
  constexpr int kTopRings = 10;
  constexpr int kCols = 32;
  const int total_rings = kSideRings + kTopRings;
  const uint32_t base_v = static_cast<uint32_t>(out.positions.size() / 3u);

  const float cx_les = 0.24f * rx;  // Mesio-occlusal central fossa caries locus
  const float cz_les = 0.08f * rz;

  for (int r = 0; r <= total_rings; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      // Rounded trapezoidal-rectangular molar cross-section (superellipse n=0.72)
      const float sx = std::copysign(std::pow(std::fabs(ct), 0.72f), ct);
      const float sz = std::copysign(std::pow(std::fabs(st), 0.72f), st);

      float x = 0.0f, y = 0.0f, z = 0.0f;
      uint8_t ao = ao_base;
      if (r <= kSideRings) {
        const float u = static_cast<float>(r) / static_cast<float>(kSideRings);  // 0=CEJ .. 1=occlusal rim
        // Cervical constriction -> mid-crown buccal bulge -> slight occlusal taper
        const float bulge = 0.80f + 0.24f * std::sin(u * kPi * 0.82f) + 0.05f * u;
        x = sx * rx * bulge;
        z = sz * rz * bulge;
        const float cusp = (u > 0.72f) ? molar_5cusp_relief(sx, sz, wear_01) * ((u - 0.72f) / 0.28f) : 0.0f;
        y = y_bot + (y_top - y_bot) * u + cusp;
        ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_base) - static_cast<int>((1.0f - u) * 24.0f), 170, 250));
      } else {
        // Occlusal table sweeping radially inward from rim (rho=1) to center (rho=0.05)
        const float v = static_cast<float>(r - kSideRings) / static_cast<float>(kTopRings);
        const float rho = 1.0f - 0.94f * v;
        const float rim_bulge = 0.80f + 0.24f * std::sin(kPi * 0.82f) + 0.05f;
        const float nx = sx * rho;
        const float nz = sz * rho;
        x = nx * rx * rim_bulge;
        z = nz * rz * rim_bulge;
        y = y_top + molar_5cusp_relief(nx, nz, wear_01);
        ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_base) - static_cast<int>(v * 18.0f), 175, 250));
      }

      // Carve authentic steep-walled occlusal carious cavitation pit directly into enamel/dentin!
      if (indent_caries && caries_depth_m > 1e-5f && r >= kSideRings - 1) {
        const float d = std::hypot(x - cx_les, z - cz_les);
        if (d < caries_rad_m * 1.35f) {
          const float env = std::exp(-(d * d) / std::max(1e-8f, caries_rad_m * caries_rad_m * 0.55f));
          y -= caries_depth_m * env;
          ao = static_cast<uint8_t>(std::max(60, static_cast<int>(ao) - static_cast<int>(125.0f * env)));
        }
      }

      out.positions.push_back(x);
      out.positions.push_back(y);
      out.positions.push_back(z);
      out.vertex_ao.push_back(ao);
    }
  }

  for (int r = 0; r < total_rings; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const int cn = (c + 1) % kCols;
      const uint32_t i0 = base_v + static_cast<uint32_t>(r * kCols + c);
      const uint32_t i1 = base_v + static_cast<uint32_t>(r * kCols + cn);
      const uint32_t i2 = base_v + static_cast<uint32_t>((r + 1) * kCols + c);
      const uint32_t i3 = base_v + static_cast<uint32_t>((r + 1) * kCols + cn);
      out.indices.push_back(i0); out.indices.push_back(i1); out.indices.push_back(i2);
      out.indices.push_back(i1); out.indices.push_back(i3); out.indices.push_back(i2);
    }
  }
  // Bottom CEJ center cap + top occlusal center cap
  const uint32_t c_bot = static_cast<uint32_t>(out.positions.size() / 3u);
  out.positions.push_back(0.0f); out.positions.push_back(y_bot); out.positions.push_back(0.0f);
  out.vertex_ao.push_back(185u);
  const uint32_t c_top = c_bot + 1u;
  float y_ctr = y_top + molar_5cusp_relief(0.0f, 0.0f, wear_01);
  if (indent_caries && caries_depth_m > 1e-5f) {
    const float d0 = std::hypot(-cx_les, -cz_les);
    y_ctr -= caries_depth_m * std::exp(-(d0 * d0) / std::max(1e-8f, caries_rad_m * caries_rad_m * 0.55f));
  }
  out.positions.push_back(0.0f); out.positions.push_back(y_ctr); out.positions.push_back(0.0f);
  out.vertex_ao.push_back(indent_caries ? 120u : ao_base);

  const uint32_t last_ring = base_v + static_cast<uint32_t>(total_rings * kCols);
  for (int c = 0; c < kCols; ++c) {
    const int cn = (c + 1) % kCols;
    out.indices.push_back(c_bot); out.indices.push_back(base_v + static_cast<uint32_t>(cn)); out.indices.push_back(base_v + static_cast<uint32_t>(c));
    out.indices.push_back(c_top); out.indices.push_back(last_ring + static_cast<uint32_t>(c)); out.indices.push_back(last_ring + static_cast<uint32_t>(cn));
  }
}

/// Builds a smooth U-shaped mandibular alveolar bone segment housing FDI 46 roots & mandibular canal.
ProceduralBoneMesh build_alveolar_mandible_segment(float scale, float crest_recession_m) {
  ProceduralBoneMesh bone;
  bone.fma_id = "FMA:52748";
  bone.name = "MolarFDI46_AlveolarMandible";
  bone.material = BoneMaterialKind::CorticalBone;
  bone.hounsfield_units = 1360.0f;
  bone.represented_bone_count = 1u;

  constexpr int kXSteps = 14;
  constexpr int kProfilePts = 22;
  const float x_half = 0.0108f * scale;
  const float y_crest = (-0.0018f - crest_recession_m) * scale;
  const float y_base = -0.0218f * scale;
  const float z_half = 0.0072f * scale;

  const uint32_t base_v = 0u;
  for (int ix = 0; ix <= kXSteps; ++ix) {
    const float u = static_cast<float>(ix) / static_cast<float>(kXSteps);
    const float x = -x_half + 2.0f * x_half * u;
    // Slight interdental alveolar crest dip around FDI 46 socket (|x| < 5.5 mm)
    const float socket_dip = (std::fabs(x) < 0.0056f * scale)
                                 ? (-0.0008f * scale * std::cos((x / (0.0056f * scale)) * 0.5f * kPi))
                                 : 0.0f;
    for (int ip = 0; ip < kProfilePts; ++ip) {
      const float th = (2.0f * kPi * static_cast<float>(ip)) / static_cast<float>(kProfilePts);
      const float ct = std::cos(th), st = std::sin(th);
      // Rounded mandibular body cross-section: narrower superior alveolar ridge, broader rounded inferior base!
      const float y_mid = 0.5f * (y_crest + y_base);
      const float y_rad = 0.5f * (y_crest - y_base);
      float y = y_mid + st * y_rad + ((st > 0.2f) ? socket_dip * st : 0.0f);
      const float width_taper = (st > 0.0f) ? (1.0f - 0.22f * st) : (1.0f + 0.08f * (-st));
      float z = ct * z_half * width_taper;
      // Subtle oblique mylohyoid line ridge on lingual (-Z) inner wall (PMID:32893917)
      if (ct < -0.5f && st > -0.2f && st < 0.45f) {
        z -= 0.0007f * scale * std::exp(-std::pow((st - 0.12f) / 0.22f, 2.0f));
      }
      bone.positions.push_back(x);
      bone.positions.push_back(y);
      bone.positions.push_back(z);
      bone.vertex_ao.push_back(static_cast<uint8_t>(215 + static_cast<int>(18.0f * st)));
    }
  }

  for (int ix = 0; ix < kXSteps; ++ix) {
    for (int ip = 0; ip < kProfilePts; ++ip) {
      const int ipn = (ip + 1) % kProfilePts;
      const uint32_t i0 = base_v + static_cast<uint32_t>(ix * kProfilePts + ip);
      const uint32_t i1 = base_v + static_cast<uint32_t>(ix * kProfilePts + ipn);
      const uint32_t i2 = base_v + static_cast<uint32_t>((ix + 1) * kProfilePts + ip);
      const uint32_t i3 = base_v + static_cast<uint32_t>((ix + 1) * kProfilePts + ipn);
      bone.indices.push_back(i0); bone.indices.push_back(i2); bone.indices.push_back(i1);
      bone.indices.push_back(i1); bone.indices.push_back(i2); bone.indices.push_back(i3);
    }
  }
  // Cap mesial & distal ends of mandibular block cleanly
  const uint32_t c_l = static_cast<uint32_t>(bone.positions.size() / 3u);
  bone.positions.push_back(-x_half); bone.positions.push_back(0.5f * (y_crest + y_base)); bone.positions.push_back(0.0f);
  bone.vertex_ao.push_back(195u);
  const uint32_t c_r = c_l + 1u;
  bone.positions.push_back(x_half); bone.positions.push_back(0.5f * (y_crest + y_base)); bone.positions.push_back(0.0f);
  bone.vertex_ao.push_back(195u);
  const uint32_t last_ring = static_cast<uint32_t>(kXSteps * kProfilePts);
  for (int ip = 0; ip < kProfilePts; ++ip) {
    const int ipn = (ip + 1) % kProfilePts;
    bone.indices.push_back(c_l); bone.indices.push_back(static_cast<uint32_t>(ip)); bone.indices.push_back(static_cast<uint32_t>(ipn));
    bone.indices.push_back(c_r); bone.indices.push_back(last_ring + static_cast<uint32_t>(ipn)); bone.indices.push_back(last_ring + static_cast<uint32_t>(ip));
  }
  compute_normals(bone, 224u);
  return bone;
}

}  // namespace

ProceduralSkeleton build_molar_caries_specimen(const BodyGenome& genome) {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float scale = is_male ? 1.045f : 1.000f;
  const float wear_01 = static_cast<float>(std::clamp((genome.age_years - 20.0) / 68.0, 0.0, 1.0));
  const uint32_t icdas = resolve_specimen_icdas_stage(genome);
  // Caries penetration depth in meters (ICDAS 1 = 0.5 mm white spot -> ICDAS 6 = 4.6 mm pulpal breach!)
  const float caries_depth_m = (0.0004f + 0.00070f * static_cast<float>(icdas)) * scale;
  const float caries_rad_m = (0.0009f + 0.00032f * static_cast<float>(icdas)) * scale;
  const float crest_recession_m = 0.0016f * wear_01;

  // 1. Mandibular First Molar (`FDI 46`) 5-Cusp Enamel Crown (`DentalEnamel`, 2650 HU)
  {
    ProceduralBoneMesh enamel;
    enamel.fma_id = "FMA:55698";
    enamel.name = "MolarFDI46_EnamelCrown";
    enamel.material = BoneMaterialKind::DentalEnamel;
    enamel.hounsfield_units = 2650.0f;
    enamel.represented_bone_count = 0u;
    build_molar_crown_mesh(
        enamel, 0.0056f * scale, 0.0052f * scale, 0.0f, 0.0076f * scale * (1.0f - 0.11f * wear_01),
        wear_01, (icdas >= 3u) ? (caries_depth_m * 0.58f) : 0.0f, caries_rad_m, true, 245u);
    compute_normals(enamel, 244u);
    skel.parts.push_back(std::move(enamel));
  }

  // 2. Tubular Dentin Core + Root Trunk + Bifurcated Mesial & Distal Roots (`DentalDentin`, 1750 HU; PMID:29422476)
  {
    ProceduralBoneMesh dentin;
    dentin.fma_id = "FMA:55629";
    dentin.name = "MolarFDI46_DentinCore";
    dentin.material = BoneMaterialKind::DentalDentin;
    dentin.hounsfield_units = 1750.0f;
    dentin.represented_bone_count = 0u;
    build_molar_crown_mesh(
        dentin, 0.0044f * scale, 0.0040f * scale, -0.0028f * scale, 0.0056f * scale * (1.0f - 0.08f * wear_01),
        wear_01, (icdas >= 4u) ? (caries_depth_m * 0.45f) : 0.0f, caries_rad_m * 1.15f, true, 232u);
    // Bifurcated Mesial Root (curved slightly distally per PMID:29422476, 14.0 mm length)
    append_tube(dentin, {
        { 0.0024f * scale, -0.0018f * scale, 0.0f},
        { 0.0028f * scale, -0.0052f * scale, 0.0f},
        { 0.0026f * scale, -0.0092f * scale, 0.0f},
        { 0.0019f * scale, -0.0124f * scale, 0.0f},
        { 0.0014f * scale, -0.0142f * scale, 0.0f},
    }, {0.0029f * scale, 0.0025f * scale, 0.0021f * scale, 0.0015f * scale, 0.00085f * scale}, 14, 224u, true);
    // Distal Root (slightly straighter & broader buccolingually, 13.6 mm length)
    append_tube(dentin, {
        {-0.0025f * scale, -0.0018f * scale, 0.0f},
        {-0.0028f * scale, -0.0054f * scale, 0.0f},
        {-0.0030f * scale, -0.0092f * scale, 0.0f},
        {-0.0033f * scale, -0.0122f * scale, 0.0f},
        {-0.0035f * scale, -0.0138f * scale, 0.0f},
    }, {0.0028f * scale, 0.0024f * scale, 0.0020f * scale, 0.0014f * scale, 0.00085f * scale}, 14, 224u, true);
    compute_normals(dentin, 228u);
    skel.parts.push_back(std::move(dentin));
  }

  // 3. Coronal Dental Pulp Chamber + Pulp Horns + 3 Root Canals (MB, ML, Distal; `DentalPulp`, 35 HU)
  {
    ProceduralBoneMesh pulp;
    pulp.fma_id = "FMA:55632";
    pulp.name = "MolarFDI46_PulpRootCanals";
    pulp.material = BoneMaterialKind::DentalPulp;
    pulp.hounsfield_units = 35.0f;
    pulp.represented_bone_count = 0u;
    // Secondary dentin narrows the coronal pulp chamber by ~24% between age 20 and 85 (PMID:29800639)
    const float pulp_age = 1.0f - 0.24f * wear_01;
    // Central coronal pulp chamber
    append_ellipsoid(pulp, {0.0f, 0.0008f * scale, 0.0f},
                     {0.0028f * scale * pulp_age, 0.0018f * scale * pulp_age, 0.0022f * scale * pulp_age}, 10, 14, 236u);
    // Mesial & Distal Pulp Horns projecting up under cusps
    append_tube(pulp, {{ 0.0019f * scale, 0.0012f * scale,  0.0011f * scale}, { 0.0021f * scale, 0.0032f * scale * pulp_age,  0.0014f * scale}},
                {0.00085f * scale * pulp_age, 0.00038f * scale * pulp_age}, 8, 238u, true);
    append_tube(pulp, {{ 0.0018f * scale, 0.0012f * scale, -0.0011f * scale}, { 0.0020f * scale, 0.0031f * scale * pulp_age, -0.0013f * scale}},
                {0.00082f * scale * pulp_age, 0.00036f * scale * pulp_age}, 8, 238u, true);
    append_tube(pulp, {{-0.0019f * scale, 0.0012f * scale,  0.0002f * scale}, {-0.0021f * scale, 0.0029f * scale * pulp_age,  0.0002f * scale}},
                {0.00085f * scale * pulp_age, 0.00038f * scale * pulp_age}, 8, 238u, true);
    // Mesiobuccal (MB) & Mesiolingual (ML) twin canals inside Mesial Root + Single Distal Root Canal!
    for (float zs : {0.00095f, -0.00095f}) {
      append_tube(pulp, {
          { 0.0021f * scale,  0.0002f * scale, zs * scale},
          { 0.0027f * scale, -0.0052f * scale, zs * 0.90f * scale},
          { 0.0025f * scale, -0.0092f * scale, zs * 0.72f * scale},
          { 0.0019f * scale, -0.0124f * scale, zs * 0.45f * scale},
          { 0.0014f * scale, -0.0140f * scale, zs * 0.25f * scale},
      }, {0.00062f * scale * pulp_age, 0.00050f * scale * pulp_age, 0.00042f * scale * pulp_age,
          0.00034f * scale * pulp_age, 0.00026f * scale * pulp_age}, 8, 234u, true);
    }
    append_tube(pulp, {
        {-0.0022f * scale,  0.0002f * scale, 0.0f},
        {-0.0028f * scale, -0.0054f * scale, 0.0f},
        {-0.0030f * scale, -0.0092f * scale, 0.0f},
        {-0.0033f * scale, -0.0122f * scale, 0.0f},
        {-0.0035f * scale, -0.0136f * scale, 0.0f},
    }, {0.00078f * scale * pulp_age, 0.00062f * scale * pulp_age, 0.00050f * scale * pulp_age,
        0.00040f * scale * pulp_age, 0.00030f * scale * pulp_age}, 9, 234u, true);
    compute_normals(pulp, 236u);
    skel.parts.push_back(std::move(pulp));
  }

  // 4. Progressive ICDAS 1-6 Carious Demineralization Lesion (`CariesLesion`, 65 HU; PMID:38450159, PMID:31774207)
  //    Classic clinical two-cone profile: enamel pit -> wide lateral mushroom spread along the DEJ ->
  //    deep dentinal cone descending straight toward the mesial pulp horn!
  {
    ProceduralBoneMesh caries;
    caries.fma_id = "ICD11:DA08.0";
    caries.name = "MolarFDI46_CariesLesion";
    caries.material = BoneMaterialKind::CariesLesion;
    caries.hounsfield_units = 65.0f;
    caries.represented_bone_count = 0u;

    const float y_crown_top = 0.0074f * scale * (1.0f - 0.11f * wear_01);
    const float y_dej = 0.0053f * scale * (1.0f - 0.08f * wear_01);
    const float y_tip = std::max(0.0014f * scale, y_crown_top - caries_depth_m);
    const float cx = 0.00135f * scale;
    const float cz = 0.00042f * scale;
    const float f_stage = static_cast<float>(icdas) / 6.0f;

    // Occlusal cavitation & DEJ-flaring demineralization cone (fixed vertex count across ICDAS 1..6!)
    append_tube(caries, {
        {cx, y_crown_top + 0.0001f * scale, cz},
        {cx, 0.5f * (y_crown_top + y_dej), cz},
        {cx + 0.0002f * scale, y_dej, cz + 0.0001f * scale},
        {cx + 0.0004f * scale, 0.5f * (y_dej + y_tip), cz + 0.0002f * scale},
        {cx + 0.0005f * scale, y_tip, cz + 0.0002f * scale},
    }, {
        caries_rad_m * 0.85f,
        caries_rad_m * 0.72f,
        caries_rad_m * (1.12f + 0.30f * f_stage),  // Lateral undermining spread at Dentino-Enamel Junction!
        caries_rad_m * (0.86f * f_stage + 0.25f),
        caries_rad_m * (0.42f * f_stage + 0.14f),
    }, 14, 115u, true);

    // Secondary Black Class II proximal mesial contact-point lesion (textbook bitewing radiograph triangle!)
    const float p_rad = (0.00065f + 0.00115f * f_stage) * scale;
    append_ellipsoid(caries, {0.0047f * scale, 0.0040f * scale, 0.0003f * scale},
                     {p_rad * 1.15f, p_rad * 0.95f, p_rad * 1.05f}, 9, 12, 110u);
    compute_normals(caries, 115u);
    skel.parts.push_back(std::move(caries));
  }

  // 5. Periapical Alveolar Bone Osteolysis Halo at Mesial Root Apex (ICDAS 5-6 pulpitis/abscess; PMID:31485423)
  {
    ProceduralBoneMesh peri;
    peri.fma_id = "ICD11:DA09.6";
    peri.name = "MolarFDI46_PeriapicalOsteolysis";
    peri.material = BoneMaterialKind::OsteolyticLesion;
    peri.hounsfield_units = 40.0f;
    peri.represented_bone_count = 0u;
    const bool active_peri = (icdas >= 5u) || genome.skeletal_pathology.periapical_osteolysis;
    const float pr = (active_peri ? (0.0021f + 0.0005f * static_cast<float>(icdas >= 6u ? 1 : 0)) : 0.00045f) * scale;
    append_ellipsoid(peri, {0.0014f * scale, -0.0148f * scale, 0.0f}, {pr * 1.12f, pr, pr * 0.96f}, 10, 14, 95u);
    compute_normals(peri, 95u);
    skel.parts.push_back(std::move(peri));
  }

  // 6. Cross-Sectioned Mandibular Alveolar Socket Bone + Inferior Alveolar Neurovascular Canal
  skel.parts.push_back(build_alveolar_mandible_segment(scale, crest_recession_m));
  {
    ProceduralBoneMesh ian;
    ian.fma_id = "FMA:53163";
    ian.name = "MolarFDI46_CanalisMandibulae_IAN";
    ian.material = BoneMaterialKind::NeuralCanal;
    ian.hounsfield_units = 55.0f;
    ian.represented_bone_count = 0u;
    append_tube(ian, {
        {-0.0114f * scale, -0.0172f * scale, -0.0006f * scale},
        { 0.0000f * scale, -0.0176f * scale, -0.0005f * scale},
        { 0.0114f * scale, -0.0173f * scale, -0.0002f * scale},
    }, {0.00155f * scale, 0.00150f * scale, 0.00145f * scale}, 12, 235u, true);
    compute_normals(ian, 235u);
    skel.parts.push_back(std::move(ian));
  }

  skel.canonical_bones_synthesized = 1u;
  skel.teeth_synthesized = 1u;
  return skel;
}

DentalMicroAuditReport audit_molar_caries_specimen(
    const ProceduralSkeleton& skel, const BodyGenome& genome) noexcept {
  DentalMicroAuditReport r{};
  r.icdas_stage = resolve_specimen_icdas_stage(genome);
  r.caries_depth_mm = 0.4f + 0.70f * static_cast<float>(r.icdas_stage);
  for (const auto& p : skel.parts) {
    if (p.indices.empty()) continue;
    if (p.material == BoneMaterialKind::DentalEnamel) r.has_enamel_crown = true;
    if (p.material == BoneMaterialKind::DentalDentin) r.has_dentin_core = true;
    if (p.material == BoneMaterialKind::DentalPulp) r.has_pulp_and_root_canals = true;
    if (p.material == BoneMaterialKind::CariesLesion) r.has_caries_lesion = true;
    if (p.material == BoneMaterialKind::OsteolyticLesion) r.has_periapical_osteolysis = true;
    if (p.material == BoneMaterialKind::CorticalBone) r.has_alveolar_socket = true;
    if (p.material == BoneMaterialKind::NeuralCanal) r.has_inferior_alveolar_canal = true;
  }
  return r;
}

ProceduralSkeleton build_femur_proximal_trabecular(
    const ProceduralBoneMesh* ct_femur_r, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_femur) {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);

  // Measure proximal femur landmarks directly from clinical CT Femur_R (or calibrated anatomical fallback)
  Vec3 head_ctr{-0.068f, -0.072f, 0.002f};
  Vec3 gt_peak{-0.118f, -0.088f, -0.004f};
  Vec3 calcar{-0.091f, -0.140f, -0.002f};
  Vec3 lat_cort{-0.120f, -0.152f, -0.002f};
  Vec3 shaft_mid{-0.098f, -0.230f, 0.002f};
  float head_r = 0.0225f;

  if (ct_femur_r && !ct_femur_r->positions.empty()) {
    const auto bb = mesh_bbox(*ct_femur_r);
    const float span_y = std::max(0.20f, bb.mx.y - bb.mn.y);
    const ProceduralBoneMesh& ref =
        (mask_ref_femur && mask_ref_femur->positions.size() == ct_femur_r->positions.size())
            ? *mask_ref_femur
            : *ct_femur_r;
    const auto ref_bb = mesh_bbox(ref);
    const float ref_span_y = std::max(0.20f, ref_bb.mx.y - ref_bb.mn.y);
    const float ref_y_cut = ref_bb.mx.y - 0.54f * ref_span_y;

    // Extract upper 54% of CT Femur_R using consistent mask reference so Female/Male/Age keep identical topology (morph=1)!
    const size_t nv = ct_femur_r->positions.size() / 3u;
    std::vector<int32_t> vmap(nv, -1);
    ProceduralBoneMesh prox;
    prox.fma_id = "FMA:9611";
    prox.name = "Femur_R_ProximalCortex";
    prox.material = BoneMaterialKind::CorticalBone;
    prox.hounsfield_units = ct_femur_r->hounsfield_units;
    prox.represented_bone_count = 1u;
    const bool has_ao = (ct_femur_r->vertex_ao.size() == nv);

    for (size_t t = 0; t + 2 < ct_femur_r->indices.size(); t += 3u) {
      const uint32_t i0 = ct_femur_r->indices[t], i1 = ct_femur_r->indices[t + 1u], i2 = ct_femur_r->indices[t + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const float cy = (ref.positions[i0 * 3u + 1u] + ref.positions[i1 * 3u + 1u] +
                        ref.positions[i2 * 3u + 1u]) / 3.0f;
      if (cy < ref_y_cut) continue;
      for (uint32_t k : {i0, i1, i2}) {
        if (vmap[k] < 0) {
          vmap[k] = static_cast<int32_t>(prox.positions.size() / 3u);
          prox.positions.push_back(ct_femur_r->positions[k * 3u + 0u]);
          prox.positions.push_back(ct_femur_r->positions[k * 3u + 1u]);
          prox.positions.push_back(ct_femur_r->positions[k * 3u + 2u]);
          prox.vertex_ao.push_back(has_ao ? ct_femur_r->vertex_ao[k] : 228u);
        }
        prox.indices.push_back(static_cast<uint32_t>(vmap[k]));
      }
    }
    compute_normals(prox, 228u);

    // Measure exact right-femur (+X medial toward midline, -X lateral) landmarks on CT surface!
    // Right femur in OpenSkeleton has x < 0, so max_x is MEDIAL (femoral head) and min_x is LATERAL (greater trochanter)!
    float head_max_x = -1e9f, gt_min_x = 1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_femur_r->positions[i * 3u], y = ct_femur_r->positions[i * 3u + 1u];
      if (y > bb.mx.y - 0.14f * span_y) head_max_x = std::max(head_max_x, x);
      if (y > bb.mx.y - 0.22f * span_y && y < bb.mx.y - 0.04f * span_y) gt_min_x = std::min(gt_min_x, x);
    }
    // Femoral head center sits ~21 mm lateral & ~20 mm inferior from medial-superior articular surface
    Vec3 h_sum{}, gt_sum{}, cal_sum{}, lat_sum{}, sh_sum{};
    int h_n = 0, gt_n = 0, cal_n = 0, lat_n = 0, sh_n = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_femur_r->positions[i * 3u], y = ct_femur_r->positions[i * 3u + 1u], z = ct_femur_r->positions[i * 3u + 2u];
      if (y > bb.mx.y - 0.13f * span_y && x > head_max_x - 0.036f) {
        h_sum = h_sum + Vec3{x, y, z}; ++h_n;
      }
      if (y > bb.mx.y - 0.19f * span_y && y < bb.mx.y - 0.04f * span_y && x < gt_min_x + 0.018f) {
        gt_sum = gt_sum + Vec3{x, y, z}; ++gt_n;
      }
      if (y > bb.mx.y - 0.23f * span_y && y < bb.mx.y - 0.14f * span_y) {
        if (x > 0.5f * (head_max_x + gt_min_x) - 0.012f) { cal_sum = cal_sum + Vec3{x, y, z}; ++cal_n; }
        if (x < gt_min_x + 0.022f) { lat_sum = lat_sum + Vec3{x, y, z}; ++lat_n; }
      }
      if (y > bb.mx.y - 0.44f * span_y && y < bb.mx.y - 0.34f * span_y) {
        sh_sum = sh_sum + Vec3{x, y, z}; ++sh_n;
      }
    }
    if (h_n > 0) head_ctr = h_sum * (1.0f / static_cast<float>(h_n));
    if (gt_n > 0) gt_peak = gt_sum * (1.0f / static_cast<float>(gt_n));
    if (cal_n > 0) calcar = cal_sum * (1.0f / static_cast<float>(cal_n));
    if (lat_n > 0) lat_cort = lat_sum * (1.0f / static_cast<float>(lat_n));
    if (sh_n > 0) shaft_mid = sh_sum * (1.0f / static_cast<float>(sh_n));
    head_r = std::clamp(0.0215f * static_cast<float>(genome.height_m / 1.70), 0.018f, 0.027f);

    if (!prox.indices.empty()) skel.parts.push_back(std::move(prox));

    // Fixed-topology upper diaphyseal medullary canal (matches cortical thinning with age & guarantees morph=1!)
    {
      ProceduralBoneMesh prox_med;
      prox_med.fma_id = "FMA:9915";
      prox_med.name = "Femur_R_ProximalMedullaryCanal";
      prox_med.material = BoneMaterialKind::EndostealMarrow;
      prox_med.hounsfield_units = -45.0f;
      const float age_m = static_cast<float>(std::clamp((genome.age_years - 25.0) / 60.0, 0.0, 1.0));
      const float r_m = (0.0072f + 0.0022f * age_m) * static_cast<float>(genome.height_m / 1.70);
      const Vec3 med_top = calcar * 0.52f + lat_cort * 0.48f + Vec3{0.0f, -0.014f, 0.0f};
      const Vec3 med_bot = {shaft_mid.x, bb.mx.y - 0.52f * span_y, shaft_mid.z};
      append_tube(prox_med, {med_top, (med_top + shaft_mid) * 0.5f, shaft_mid, med_bot},
                  {r_m * 0.85f, r_m * 1.04f, r_m * 0.96f, r_m * 0.88f}, 14, 170u, true);
      compute_normals(prox_med, 170u);
      skel.parts.push_back(std::move(prox_med));
    }
  } else {
    // Procedural fallback proximal femur shell & medullary canal when CT SSM is absent (unit tests!)
    ProceduralBoneMesh prox;
    prox.fma_id = "FMA:9611";
    prox.name = "Femur_R_ProximalCortex";
    prox.material = BoneMaterialKind::CorticalBone;
    prox.hounsfield_units = 1420.0f;
    prox.represented_bone_count = 1u;
    append_ellipsoid(prox, head_ctr, {head_r, head_r, head_r}, 12, 16, 232u);
    append_tube(prox, {head_ctr, (head_ctr + calcar) * 0.5f, calcar, shaft_mid},
                {0.016f, 0.0145f, 0.017f, 0.0145f}, 14, 228u, true);
    append_ellipsoid(prox, gt_peak, {0.018f, 0.022f, 0.016f}, 10, 12, 224u);
    compute_normals(prox, 228u);
    skel.parts.push_back(std::move(prox));

    ProceduralBoneMesh med;
    med.fma_id = "FMA:9915";
    med.name = "Femur_R_ProximalMedullaryCanal";
    med.material = BoneMaterialKind::EndostealMarrow;
    med.hounsfield_units = -45.0f;
    append_tube(med, {calcar + Vec3{-0.008f, -0.010f, 0.0f}, shaft_mid}, {0.0085f, 0.0075f}, 12, 170u, true);
    compute_normals(med, 170u);
    skel.parts.push_back(std::move(med));
  }

  // Singh Index age & osteoporosis trabecular remodeling (PMID:9807585, PMID:9854685, PMID:8250992):
  //   Young adult (28y): Singh Grade 6 -> dense primary compressive, primary tensile & secondary bundles
  //   Elderly / Osteoporotic (82y): Singh Grade 3-4 -> thinned tensile/secondary arches, expanded Ward's Triangle!
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.1));
  const float osteo_pen =
      (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
          ? static_cast<float>(0.42 * genome.skeletal_pathology.severity_01)
          : 0.0f;
  const float comp_scale = std::clamp(1.0f - 0.28f * age_01 - 0.30f * osteo_pen, 0.42f, 1.05f);
  const float tens_scale = std::clamp(1.0f - 0.52f * age_01 - 0.35f * osteo_pen, 0.26f, 1.05f);

  // Pull landmarks strictly INSIDE the cortical shaft/neck/head centerlines so 100% of trabecular
  // strands stay enclosed inside the femoral cortex with zero outer protrusion!
  const Vec3 head_in   = head_ctr + Vec3{-0.0045f, -0.0025f, 0.0f};  // Centered deep inside spherical head
  const Vec3 neck_mid  = head_in * 0.50f + (calcar + gt_peak) * 0.25f;
  const Vec3 shaft_top = {0.50f * (calcar.x + lat_cort.x), 0.50f * (calcar.y + lat_cort.y), shaft_mid.z};
  const Vec3 calcar_in = shaft_top * 0.45f + calcar * 0.40f + neck_mid * 0.15f;
  const Vec3 lat_in    = shaft_top * 0.45f + lat_cort * 0.40f + gt_peak * 0.15f;
  const Vec3 gt_in     = gt_peak * 0.52f + neck_mid * 0.32f + shaft_top * 0.16f;

  // 1. Primary Compressive Trabecular Group (Calcar Femorale -> Superior Weight-Bearing Femoral Head Dome)
  {
    ProceduralBoneMesh comp;
    comp.fma_id = "FMA:24018";
    comp.name = "Femur_R_PrimaryCompressiveTrabeculae";
    comp.material = BoneMaterialKind::TrabecularArch;
    comp.hounsfield_units = 610.0f * comp_scale;
    // 12 delicate curved stress-trajectory columns fanned strictly inside medial calcar -> superior femoral head
    for (int i = 0; i < 12; ++i) {
      const float u = (static_cast<float>(i % 4) - 1.5f) / 1.5f;  // -1..+1 mediolateral fan
      const float w = (static_cast<float>(i / 4) - 1.0f);         // -1, 0, +1 AP layers
      const Vec3 p0 = calcar_in + Vec3{u * 0.0028f - 0.0025f, -0.005f + u * 0.0025f, w * 0.0032f};
      const Vec3 p2 = head_in + Vec3{u * 0.0058f, head_r * (0.52f - 0.10f * std::fabs(u)), w * 0.0044f};
      // Curves smoothly medially along the inferior-medial border of Ward's Triangle
      const Vec3 p1 = p0 * 0.46f + p2 * 0.54f + Vec3{0.0022f + 0.0014f * age_01, -0.0015f, w * 0.0028f};
      std::vector<Vec3> pts;
      std::vector<float> rads;
      for (int s = 0; s <= 9; ++s) {
        const float t = static_cast<float>(s) / 9.0f;
        pts.push_back(quad_bezier(p0, p1, p2, t));
        const float taper = 0.72f + 0.28f * std::sin(t * kPi);
        rads.push_back((0.00082f - 0.00014f * std::fabs(w)) * comp_scale * taper);
      }
      append_tube(comp, pts, rads, 6, 232u, true);
    }
    compute_normals(comp, 232u);
    skel.parts.push_back(std::move(comp));
  }

  // 2. Primary Tensile Trabecular Arch (Lateral Subtrochanteric Cortex -> Superior Neck -> Inferior-Medial Head)
  //    Forms the graceful superior arch over Ward's Triangle (thins sharply with age/osteoporosis per Singh Index!)
  {
    ProceduralBoneMesh tens;
    tens.fma_id = "FMA:24018_TENSILE";
    tens.name = "Femur_R_PrimaryTensileTrabeculae";
    tens.material = BoneMaterialKind::TrabecularArch;
    tens.hounsfield_units = 490.0f * tens_scale;
    for (int i = 0; i < 10; ++i) {
      const float u = (static_cast<float>(i % 5) - 2.0f) / 2.0f;
      const float w = (i < 5) ? -0.55f : 0.55f;
      const Vec3 p0 = lat_in + Vec3{0.0028f, u * 0.0075f - 0.004f, w * 0.0030f};
      const Vec3 p2 = head_in + Vec3{head_r * 0.30f, -head_r * (0.20f - 0.14f * u), w * 0.0038f};
      // Arches gracefully across superior femoral neck, framing the dark central Ward's Triangle below!
      const Vec3 p1 = neck_mid + Vec3{-0.0025f, 0.0095f + 0.0022f * age_01 + 0.0018f * u, w * 0.0030f};
      std::vector<Vec3> pts;
      std::vector<float> rads;
      for (int s = 0; s <= 10; ++s) {
        const float t = static_cast<float>(s) / 10.0f;
        pts.push_back(quad_bezier(p0, p1, p2, t));
        const float taper = 0.72f + 0.28f * std::sin(t * kPi);
        rads.push_back(0.00068f * tens_scale * taper);
      }
      append_tube(tens, pts, rads, 6, 224u, true);
    }
    // Secondary Compressive + Greater Trochanteric struts bounding lateral side of Ward's Triangle
    for (int i = 0; i < 6; ++i) {
      const float w = (static_cast<float>(i) - 2.5f) * 0.0016f;
      const Vec3 p0 = calcar_in + Vec3{-0.0035f, -0.008f, w};
      const Vec3 p2 = gt_in + Vec3{0.0025f, 0.004f, w * 0.9f};
      const Vec3 p1 = (p0 + p2) * 0.5f + Vec3{-0.0032f - 0.0018f * age_01, -0.0025f, w};
      std::vector<Vec3> pts;
      std::vector<float> rads;
      for (int s = 0; s <= 7; ++s) {
        const float t = static_cast<float>(s) / 7.0f;
        pts.push_back(quad_bezier(p0, p1, p2, t));
        rads.push_back(0.00062f * tens_scale);
      }
      append_tube(tens, pts, rads, 5, 220u, true);
    }
    compute_normals(tens, 224u);
    skel.parts.push_back(std::move(tens));
  }

  // 3. Ward's Triangle (Trigonum Wardi) Reference Void Marker (subtle low-density marrow zone at neck intersection!)
  {
    ProceduralBoneMesh ward;
    ward.fma_id = "FMA:24018_WARD";
    ward.name = "Femur_R_WardsTriangleVoid";
    ward.material = BoneMaterialKind::AirCellCavity;
    ward.hounsfield_units = 45.0f;  // Low-BMD yellow marrow void (PMID:9807585)
    const Vec3 ward_ctr = neck_mid + Vec3{-0.0025f, -0.0025f, 0.0f};
    const float w_expand = 1.0f + 0.42f * age_01 + 0.35f * osteo_pen;
    append_ellipsoid(ward, ward_ctr, {0.0052f * w_expand, 0.0058f * w_expand, 0.0042f * w_expand}, 8, 12, 180u);
    compute_normals(ward, 180u);
    skel.parts.push_back(std::move(ward));
  }

  // 4. Diaphyseal Nutrient Artery & Foramen (`Foramen nutricium` along posterior `Linea aspera`)
  //    Enters posterior cortex & ascends obliquely PROXIMALLY into the femoral medullary canal!
  {
    ProceduralBoneMesh nut;
    nut.fma_id = "FMA:43898";
    nut.name = "Femur_R_NutrientForamen_LineaAspera";
    nut.material = BoneMaterialKind::ArterialCanal;
    nut.hounsfield_units = 60.0f;
    append_tube(nut, {
        shaft_mid + Vec3{ 0.003f, -0.022f, -0.026f},
        shaft_mid + Vec3{ 0.001f, -0.012f, -0.016f},  // Posterior cortical entry on Linea aspera
        shaft_mid + Vec3{ 0.000f,  0.004f, -0.004f},  // Oblique proximal intracortical canal
        shaft_mid + Vec3{-0.001f,  0.028f,  0.000f},  // Ascending medullary branch
    }, {0.0014f, 0.00125f, 0.0011f, 0.0009f}, 10, 232u, true);
    // Ascending/descending intramedullary bifurcation toward metaphysis
    append_tube(nut, {
        shaft_mid + Vec3{ 0.000f,  0.004f, -0.004f},
        shaft_mid + Vec3{-0.001f, -0.024f,  0.000f},
    }, {0.00095f, 0.00075f}, 8, 228u, true);
    compute_normals(nut, 232u);
    skel.parts.push_back(std::move(nut));
  }

  skel.canonical_bones_synthesized = 1u;
  return skel;
}

FemurMicroAuditReport audit_femur_trabecular_specimen(
    const ProceduralSkeleton& skel, const BodyGenome& genome) noexcept {
  FemurMicroAuditReport r{};
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.0));
  const int osteo_drop =
      (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
          ? static_cast<int>(std::lround(2.0 * genome.skeletal_pathology.severity_01))
          : 0;
  r.singh_index_grade = std::clamp(6 - static_cast<int>(std::lround(2.4f * age_01)) - osteo_drop, 2, 6);
  for (const auto& p : skel.parts) {
    if (p.indices.empty()) continue;
    if (p.name.find("ProximalCortex") != std::string::npos) r.has_proximal_cortex = true;
    if (p.name.find("MedullaryCanal") != std::string::npos) r.has_medullary_canal = true;
    if (p.name.find("PrimaryCompressive") != std::string::npos) r.has_primary_compressive_trabs = true;
    if (p.name.find("PrimaryTensile") != std::string::npos) r.has_primary_tensile_trabs = true;
    if (p.name.find("WardsTriangle") != std::string::npos) r.has_wards_triangle_void = true;
    if (p.name.find("NutrientForamen") != std::string::npos) r.has_nutrient_foramen_artery = true;
  }
  return r;
}

void append_cervical_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome) {
  (void)genome;
  // Collect C1..C7 bboxes from the isolated cervical spine
  std::array<BBox, 7> cb{};
  for (int i = 0; i < 7; ++i) {
    const std::string nm = "C" + std::to_string(i + 1);
    for (const auto& p : skel.parts) {
      if (p.name == nm) { cb[static_cast<size_t>(i)] = mesh_bbox(p); break; }
    }
  }
  if (!cb[0].valid || !cb[5].valid) return;

  // 1. Bilateral Vertebral Arteries (`A. vertebralis`) ascending cleanly through C6->C1 `Foramina transversaria`
  //    and looping posteromedially over the posterior arch of C1 (`Sulcus arteriae vertebralis`)!
  ProceduralBoneMesh va;
  va.fma_id = "FMA:3956";
  va.name = "Cervical_VertebralArteries_ForaminaTransversaria";
  va.material = BoneMaterialKind::ArterialCanal;
  va.hounsfield_units = 62.0f;

  ProceduralBoneMesh nerves;
  nerves.fma_id = "FMA:5861";
  nerves.name = "Cervical_SpinalCord_NerveRoots_C1C7";
  nerves.material = BoneMaterialKind::NeuralCanal;
  nerves.hounsfield_units = 52.0f;

  std::vector<Vec3> cord_pts;
  std::vector<float> cord_r;
  for (int i = 6; i >= 0; --i) {
    if (!cb[static_cast<size_t>(i)].valid) continue;
    const auto& b = cb[static_cast<size_t>(i)];
    // Spinal cord center inside vertebral foramen (just posterior to vertebral body center)
    cord_pts.push_back({b.ctr.x, b.ctr.y, b.ctr.z - 0.002f});
    cord_r.push_back(0.0056f);
  }
  if (cord_pts.size() >= 2u) append_tube(nerves, cord_pts, cord_r, 12, 232u, true);

  for (float sgn : {-1.0f, 1.0f}) {
    std::vector<Vec3> pts;
    std::vector<float> rads;
    // Start slightly below C6 (where vertebral artery enters the C6 transverse foramen!)
    const auto& c6 = cb[5];
    const float w6 = 0.5f * (c6.mx.x - c6.mn.x);
    pts.push_back({c6.ctr.x + sgn * w6 * 0.64f, c6.mn.y - 0.014f, c6.ctr.z + 0.005f});
    rads.push_back(0.0021f);
    for (int i = 5; i >= 0; --i) {
      if (!cb[static_cast<size_t>(i)].valid) continue;
      const auto& b = cb[static_cast<size_t>(i)];
      const float hw = 0.5f * (b.mx.x - b.mn.x);
      const float lat = (i == 0) ? 0.66f : 0.62f;
      const float z_off = (i == 0) ? 0.000f : 0.002f;
      pts.push_back({b.ctr.x + sgn * hw * lat, b.ctr.y, b.ctr.z + z_off});
      rads.push_back(0.0020f);
    }
    // Classic V3 suboccipital loop over posterior arch of C1 toward Foramen Magnum!
    const auto& c1 = cb[0];
    const float w1 = 0.5f * (c1.mx.x - c1.mn.x);
    pts.push_back({c1.ctr.x + sgn * w1 * 0.54f, c1.mx.y + 0.003f, c1.ctr.z - 0.009f});
    rads.push_back(0.0019f);
    pts.push_back({c1.ctr.x + sgn * w1 * 0.22f, c1.mx.y + 0.007f, c1.ctr.z - 0.006f});
    rads.push_back(0.0018f);
    append_tube(va, pts, rads, 10, 234u, true);

    // Exiting cervical spinal nerve roots through bilateral `Foramina intervertebralia`!
    for (int i = 1; i < 7; ++i) {
      if (!cb[static_cast<size_t>(i)].valid) continue;
      const auto& b = cb[static_cast<size_t>(i)];
      const float hw = 0.5f * (b.mx.x - b.mn.x);
      append_tube(nerves, {
          {b.ctr.x + sgn * 0.004f, b.ctr.y + 0.002f, b.ctr.z - 0.002f},
          {b.ctr.x + sgn * hw * 0.72f, b.ctr.y - 0.003f, b.ctr.z - 0.001f},
          {b.ctr.x + sgn * (hw * 1.15f), b.ctr.y - 0.008f, b.ctr.z + 0.002f},
      }, {0.0015f, 0.0014f, 0.0012f}, 8, 236u, true);
    }
  }
  compute_normals(va, 234u);
  compute_normals(nerves, 234u);
  skel.parts.push_back(std::move(va));
  skel.parts.push_back(std::move(nerves));
}

void append_lumbar_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome) {
  (void)genome;
  const ProceduralBoneMesh* l4 = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "L4") { l4 = &p; break; }
  }
  if (!l4 || l4->positions.empty()) return;
  const auto b = mesh_bbox(*l4);
  const float sx = b.mx.x - b.mn.x;
  const float sy = b.mx.y - b.mn.y;
  const float sz = b.mx.z - b.mn.z;

  // 1. Cauda Equina & Bilateral L4 Spinal Nerve Roots exiting intervertebral foramina
  ProceduralBoneMesh nerves;
  nerves.fma_id = "FMA:5862";
  nerves.name = "L4_CaudaEquina_SpinalNerveRoots";
  nerves.material = BoneMaterialKind::NeuralCanal;
  nerves.hounsfield_units = 52.0f;
  const float z_canal = b.mn.z + 0.44f * sz;
  append_tube(nerves, {
      {b.ctr.x, b.mx.y + 0.008f, z_canal},
      {b.ctr.x, b.ctr.y,         z_canal},
      {b.ctr.x, b.mn.y - 0.008f, z_canal},
  }, {0.0068f, 0.0066f, 0.0064f}, 12, 234u, true);
  for (float sgn : {-1.0f, 1.0f}) {
    append_tube(nerves, {
        {b.ctr.x + sgn * 0.005f, b.ctr.y + 0.002f, z_canal},
        {b.ctr.x + sgn * 0.28f * sx, b.mn.y + 0.14f * sy, z_canal + 0.003f},
        {b.ctr.x + sgn * 0.44f * sx, b.mn.y - 0.006f, z_canal + 0.008f},
    }, {0.0022f, 0.0021f, 0.0018f}, 8, 236u, true);
  }
  compute_normals(nerves, 235u);
  skel.parts.push_back(std::move(nerves));

  // 2. Basivertebral Venous Foramen & Internal Vertebral Venous Plexus (posterior vertebral body wall!)
  ProceduralBoneMesh bv;
  bv.fma_id = "FMA:12788";
  bv.name = "L4_BasivertebralVenousForamen";
  bv.material = BoneMaterialKind::VenousSinusGroove;
  bv.hounsfield_units = 62.0f;
  const float z_post_body = b.mn.z + 0.56f * sz;
  append_tube(bv, {
      {b.ctr.x, b.ctr.y, z_post_body - 0.003f},
      {b.ctr.x, b.ctr.y, z_post_body + 0.008f},
      {b.ctr.x - 0.008f, b.ctr.y, z_post_body + 0.015f},
  }, {0.0024f, 0.0020f, 0.0013f}, 8, 226u, true);
  append_tube(bv, {
      {b.ctr.x, b.ctr.y, z_post_body + 0.008f},
      {b.ctr.x + 0.008f, b.ctr.y, z_post_body + 0.015f},
  }, {0.0019f, 0.0013f}, 8, 226u, true);
  compute_normals(bv, 226u);
  skel.parts.push_back(std::move(bv));
}

void append_sacral_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome) {
  (void)genome;
  const ProceduralBoneMesh* sac = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Sacrum") { sac = &p; break; }
  }
  if (!sac || sac->positions.empty()) return;
  const auto b = mesh_bbox(*sac);
  const float sx = b.mx.x - b.mn.x;
  const float sy = b.mx.y - b.mn.y;
  const float sz = b.mx.z - b.mn.z;

  // Internal `Canalis sacralis` cauda equina bundle + 4 pairs of S1-S4 nerve roots + `Hiatus sacralis`!
  ProceduralBoneMesh sn;
  sn.fma_id = "FMA:5863";
  sn.name = "Sacrum_CanalisSacralis_S1S4Nerves";
  sn.material = BoneMaterialKind::NeuralCanal;
  sn.hounsfield_units = 52.0f;

  // Curved sacral canal following the kyphotic sacral curvature from S1 promontory down to Hiatus sacralis!
  const std::vector<Vec3> canal_pts = {
      {b.ctr.x, b.mx.y + 0.006f,         b.mn.z + 0.50f * sz},
      {b.ctr.x, b.mx.y - 0.22f * sy,     b.mn.z + 0.36f * sz},
      {b.ctr.x, b.mx.y - 0.48f * sy,     b.mn.z + 0.24f * sz},
      {b.ctr.x, b.mx.y - 0.72f * sy,     b.mn.z + 0.22f * sz},
      {b.ctr.x, b.mn.y + 0.08f * sy,     b.mn.z + 0.28f * sz},  // Hiatus sacralis!
  };
  append_tube(sn, canal_pts, {0.0065f, 0.0056f, 0.0044f, 0.0032f, 0.0022f}, 11, 232u, true);

  // 4 pairs of S1-S4 pelvic/anterior sacral nerve roots emerging cleanly through Foramina sacralia!
  static constexpr float kLevelFrac[4] = {0.22f, 0.40f, 0.57f, 0.72f};
  static constexpr float kLatFrac[4]   = {0.24f, 0.21f, 0.18f, 0.14f};
  for (int lv = 0; lv < 4; ++lv) {
    const float y_lv = b.mx.y - kLevelFrac[lv] * sy;
    const float z_lv = b.mn.z + (0.38f - 0.045f * static_cast<float>(lv)) * sz;
    const float r_n = 0.0021f - 0.0003f * static_cast<float>(lv);
    for (float sgn : {-1.0f, 1.0f}) {
      append_tube(sn, {
          {b.ctr.x + sgn * 0.003f,              y_lv + 0.004f, z_lv},
          {b.ctr.x + sgn * kLatFrac[lv] * sx,   y_lv,          z_lv + 0.011f},
          {b.ctr.x + sgn * (kLatFrac[lv] + 0.11f) * sx, y_lv - 0.007f, z_lv + 0.021f},
      }, {r_n, r_n * 0.92f, r_n * 0.80f}, 8, 236u, true);
    }
  }
  compute_normals(sn, 234u);
  skel.parts.push_back(std::move(sn));
}

void append_mandible_inferior_alveolar_canals(ProceduralSkeleton& skel, const BodyGenome& genome) {
  (void)genome;
  const ProceduralBoneMesh* jaw = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Jaw") { jaw = &p; break; }
  }
  if (!jaw || jaw->positions.empty()) return;
  const auto b = mesh_bbox(*jaw);
  const float sx = b.mx.x - b.mn.x;
  const float sy = b.mx.y - b.mn.y;
  const float sz = b.mx.z - b.mn.z;

  // Bilateral Inferior Alveolar Nerve (`N. alveolaris inferior`) entering `Foramen mandibulae` (lingula),
  // coursing inside `Canalis mandibulae` beneath molars, and exiting `Foramen mentale` (PMID:32893917)!
  ProceduralBoneMesh ian;
  ian.fma_id = "FMA:53163";
  ian.name = "Mandible_CanalisMandibulae_IAN";
  ian.material = BoneMaterialKind::NeuralCanal;
  ian.hounsfield_units = 55.0f;

  for (float sgn : {-1.0f, 1.0f}) {
    append_tube(ian, {
        {b.ctr.x + sgn * 0.37f * sx, b.mn.y + 0.62f * sy, b.mn.z + 0.28f * sz},  // Descending into Foramen mandibulae
        {b.ctr.x + sgn * 0.40f * sx, b.mn.y + 0.44f * sy, b.mn.z + 0.34f * sz},  // Lingula entry
        {b.ctr.x + sgn * 0.38f * sx, b.mn.y + 0.24f * sy, b.mn.z + 0.50f * sz},  // Under 3rd/2nd molar roots
        {b.ctr.x + sgn * 0.32f * sx, b.mn.y + 0.19f * sy, b.mn.z + 0.68f * sz},  // Under 1st molar (FDI 46/36)
        {b.ctr.x + sgn * 0.23f * sx, b.mn.y + 0.20f * sy, b.mn.z + 0.82f * sz},  // Mental loop under premolars
        {b.ctr.x + sgn * 0.26f * sx, b.mn.y + 0.22f * sy, b.mn.z + 0.88f * sz},  // Emerging from Foramen mentale!
    }, {0.0017f, 0.0016f, 0.0016f, 0.0015f, 0.0014f, 0.0013f}, 9, 236u, true);
  }
  compute_normals(ian, 236u);
  skel.parts.push_back(std::move(ian));
}

}  // namespace bs::anatomy
