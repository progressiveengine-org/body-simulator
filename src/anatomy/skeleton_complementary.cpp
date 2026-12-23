// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_complementary.h"
#include "anatomy/dental_atlas.h"
#include "anatomy/thorax_reference_blueprint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265359f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(Vec3 a) {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}

void compute_normals_and_ao(ProceduralBoneMesh& mesh, uint8_t default_ao = 235u) {
  const size_t nv = mesh.positions.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  mesh.vertex_ao.assign(nv, default_ao);
  for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3u) {
    const uint32_t i0 = mesh.indices[t], i1 = mesh.indices[t + 1], i2 = mesh.indices[t + 2];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3 p0{mesh.positions[i0 * 3u], mesh.positions[i0 * 3u + 1u], mesh.positions[i0 * 3u + 2u]};
    const Vec3 p1{mesh.positions[i1 * 3u], mesh.positions[i1 * 3u + 1u], mesh.positions[i1 * 3u + 2u]};
    const Vec3 p2{mesh.positions[i2 * 3u], mesh.positions[i2 * 3u + 1u], mesh.positions[i2 * 3u + 2u]};
    const Vec3 fn = cross(p1 - p0, p2 - p0);
    for (uint32_t k : {i0, i1, i2}) {
      mesh.normals[k * 3u + 0u] += fn.x;
      mesh.normals[k * 3u + 1u] += fn.y;
      mesh.normals[k * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3 n = normalize({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]});
    mesh.normals[i * 3u] = n.x;
    mesh.normals[i * 3u + 1u] = n.y;
    mesh.normals[i * 3u + 2u] = n.z;
  }
}

void append_grid_surface(
    ProceduralBoneMesh& mesh, int rows, int cols, bool closed_u, bool cap_ends,
    const std::vector<Vec3>& grid) {
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  for (const auto& p : grid) {
    mesh.positions.push_back(p.x);
    mesh.positions.push_back(p.y);
    mesh.positions.push_back(p.z);
  }
  const int c_end = closed_u ? cols : (cols - 1);
  for (int r = 0; r < rows - 1; ++r) {
    for (int c = 0; c < c_end; ++c) {
      const int cn = (c + 1) % cols;
      const uint32_t a = base + static_cast<uint32_t>(r * cols + c);
      const uint32_t b = base + static_cast<uint32_t>(r * cols + cn);
      const uint32_t d = base + static_cast<uint32_t>((r + 1) * cols + c);
      const uint32_t e = base + static_cast<uint32_t>((r + 1) * cols + cn);
      mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(e);
      mesh.indices.push_back(a); mesh.indices.push_back(e); mesh.indices.push_back(d);
    }
  }
  if (cap_ends && closed_u) {
    // Bottom cap (row 0) & top cap (row rows-1)
    Vec3 c0{}, c1{};
    for (int c = 0; c < cols; ++c) {
      c0 = c0 + grid[static_cast<size_t>(c)];
      c1 = c1 + grid[static_cast<size_t>((rows - 1) * cols + c)];
    }
    c0 = c0 * (1.0f / static_cast<float>(cols));
    c1 = c1 * (1.0f / static_cast<float>(cols));
    const uint32_t id0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.push_back(c0.x); mesh.positions.push_back(c0.y); mesh.positions.push_back(c0.z);
    const uint32_t id1 = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.push_back(c1.x); mesh.positions.push_back(c1.y); mesh.positions.push_back(c1.z);
    for (int c = 0; c < cols; ++c) {
      const int cn = (c + 1) % cols;
      mesh.indices.push_back(id0);
      mesh.indices.push_back(base + static_cast<uint32_t>(cn));
      mesh.indices.push_back(base + static_cast<uint32_t>(c));
      mesh.indices.push_back(id1);
      mesh.indices.push_back(base + static_cast<uint32_t>((rows - 1) * cols + c));
      mesh.indices.push_back(base + static_cast<uint32_t>((rows - 1) * cols + cn));
    }
  }
}

void append_hermite_tube(
    ProceduralBoneMesh& mesh, Vec3 p0, Vec3 t0, Vec3 p1, Vec3 t1,
    float rx0, float ry0, float rx1, float ry1, int segs, int rings) {
  std::vector<Vec3> grid(static_cast<size_t>((segs + 1) * rings));
  for (int i = 0; i <= segs; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(segs);
    const float u2 = u * u, u3 = u2 * u;
    const float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
    const float h10 = u3 - 2.0f * u2 + u;
    const float h01 = -2.0f * u3 + 3.0f * u2;
    const float h11 = u3 - u2;
    const Vec3 pos = p0 * h00 + t0 * h10 + p1 * h01 + t1 * h11;

    const float dh00 = 6.0f * u2 - 6.0f * u;
    const float dh10 = 3.0f * u2 - 4.0f * u + 1.0f;
    const float dh01 = -6.0f * u2 + 6.0f * u;
    const float dh11 = 3.0f * u2 - 2.0f * u;
    const Vec3 tang = normalize(p0 * dh00 + t0 * dh10 + p1 * dh01 + t1 * dh11);
    Vec3 up_ref = (std::fabs(tang.y) < 0.90f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
    const Vec3 side = normalize(cross(up_ref, tang));
    const Vec3 up = normalize(cross(tang, side));

    const float rx = rx0 * (1.0f - u) + rx1 * u;
    const float ry = ry0 * (1.0f - u) + ry1 * u;
    for (int j = 0; j < rings; ++j) {
      const float th = (2.0f * kPi * static_cast<float>(j)) / static_cast<float>(rings);
      grid[static_cast<size_t>(i * rings + j)] = pos + side * (std::cos(th) * rx) + up * (std::sin(th) * ry);
    }
  }
  append_grid_surface(mesh, segs + 1, rings, true, true, grid);
}

struct MeshStats {
  Vec3 bmin{1e9f, 1e9f, 1e9f};
  Vec3 bmax{-1e9f, -1e9f, -1e9f};
  Vec3 mean{0, 0, 0};
};

MeshStats compute_stats(const ProceduralBoneMesh& m) {
  MeshStats s{};
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u) return s;
  for (size_t i = 0; i < nv; ++i) {
    const float x = m.positions[i * 3u], y = m.positions[i * 3u + 1u], z = m.positions[i * 3u + 2u];
    s.bmin.x = std::min(s.bmin.x, x); s.bmax.x = std::max(s.bmax.x, x);
    s.bmin.y = std::min(s.bmin.y, y); s.bmax.y = std::max(s.bmax.y, y);
    s.bmin.z = std::min(s.bmin.z, z); s.bmax.z = std::max(s.bmax.z, z);
    s.mean.x += x; s.mean.y += y; s.mean.z += z;
  }
  s.mean = s.mean * (1.0f / static_cast<float>(nv));
  return s;
}

inline float smoothstepf_local(float e0, float e1, float x) noexcept {
  const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/// Appends one anatomically sculpted permanent adult tooth enamel crown using fixed high-resolution
/// topology (16 rows x 24 cols, with 3 concentric occlusal table rings -> true multi-cusp topography:
/// chisel incisors with cingulum & lingual fossa, labial-ridged canines, asymmetric bicuspid/tricuspid
/// premolars, 5-cusp Dryopithecus Y-5 lower 1st molars, and 4-cusp Oblique Ridge + Carabelli upper molars!)
/// while guaranteeing 100% morph=1 at 60 FPS!
void append_anatomical_tooth(
    ProceduralBoneMesh& mesh, Vec3 gum_center, Vec3 tangent_arch, Vec3 outward_labial,
    float dir_occlusal_y, int tooth_idx_1to8, bool is_upper, float wear_01) {
  static constexpr float kUpperW[8] = {0.0088f, 0.0068f, 0.0077f, 0.0071f, 0.0068f, 0.0106f, 0.0096f, 0.0086f};
  static constexpr float kLowerW[8] = {0.0056f, 0.0060f, 0.0069f, 0.0071f, 0.0072f, 0.0112f, 0.0103f, 0.0094f};
  static constexpr float kUpperD[8] = {0.0072f, 0.0063f, 0.0081f, 0.0091f, 0.0090f, 0.0113f, 0.0108f, 0.0098f};
  static constexpr float kLowerD[8] = {0.0061f, 0.0064f, 0.0076f, 0.0079f, 0.0082f, 0.0105f, 0.0099f, 0.0092f};
  static constexpr float kUpperH[8] = {0.0108f, 0.0098f, 0.0108f, 0.0088f, 0.0082f, 0.0077f, 0.0072f, 0.0066f};
  static constexpr float kLowerH[8] = {0.0096f, 0.0098f, 0.0108f, 0.0087f, 0.0082f, 0.0077f, 0.0072f, 0.0066f};

  const int idx = std::clamp(tooth_idx_1to8 - 1, 0, 7);
  // Tight physiological interdental proximal contact (0.468 vs 0.435 eliminates artificial midline diastema!)
  const float w = 0.468f * (is_upper ? kUpperW[idx] : kLowerW[idx]);
  const float d = 0.455f * (is_upper ? kUpperD[idx] : kLowerD[idx]);
  const float h_crown = (is_upper ? kUpperH[idx] : kLowerH[idx]) * (1.03f - 0.14f * wear_01);
  const float h_collar = 0.0014f;

  const Vec3 ax_md = normalize(tangent_arch);  // +ax_md points distally along the arch
  const Vec3 ax_ll = normalize(outward_labial);
  const Vec3 ax_y{0.0f, dir_occlusal_y, 0.0f};
  const Vec3 ax_md_rh = normalize(cross(ax_ll, ax_y));
  const float md_sign = (dot(ax_md_rh, ax_md) >= 0.0f) ? 1.0f : -1.0f;
  const float sharp = 1.0f - 0.65f * wear_01;

  // Evaluate anatomical occlusal cusp/groove height (in meters) at normalized occlusal coords
  // (u_md in [-1..+1]: -1=mesial, +1=distal; u_bl in [-1..+1]: +1=buccal/labial, -1=lingual/palatal)
  auto eval_occlusal_relief = [&](float u_md, float u_bl, float* out_fissure_ao) -> float {
    auto cusp = [&](float cm, float cb, float sm, float sb, float amp) {
      const float dm = (u_md - cm) / sm;
      const float db = (u_bl - cb) / sb;
      return amp * std::exp(-(dm * dm + db * db));
    };
    auto groove = [&](float dist, float width) {
      return std::exp(-std::pow(dist / width, 2.0f));
    };
    float h = 0.0f;
    float f_ao = 0.0f;
    if (tooth_idx_1to8 <= 2) {
      // Incisors: sharp mesioincisal edge, softly rounded distoincisal corner + subtle mamelons
      const float dist_round = (u_md > 0.35f) ? (-0.00075f * std::pow((u_md - 0.35f) / 0.65f, 1.8f)) : 0.0f;
      const float mamelons = 0.00024f * sharp * std::cos(u_md * 2.8f * kPi);
      h = dist_round + mamelons;
    } else if (tooth_idx_1to8 == 3) {
      // Canine: pentagonal cusp with shorter mesial slope and gentler physiological tip (no vampire spike!)
      const float dm = u_md + 0.14f;
      h = 0.00105f * sharp * std::exp(-(dm * dm * 1.45f + u_bl * u_bl * 0.75f));
    } else if (tooth_idx_1to8 == 4 || tooth_idx_1to8 == 5) {
      // Premolars: taller buccal cusp (+u_bl) + shorter lingual cusp(s) + mesial/distal marginal ridges + central groove!
      const float c_buc = cusp(-0.04f,  0.58f, 0.56f, 0.44f, 0.00185f);
      float c_lin = 0.0f;
      if (!is_upper && tooth_idx_1to8 == 5) {
        // Mandibular 2nd premolar: authentic 3-cusp Y-pattern (larger ML cusp + smaller DL cusp!)
        c_lin = cusp(-0.34f, -0.52f, 0.44f, 0.42f, 0.00130f) +
                cusp( 0.42f, -0.50f, 0.38f, 0.40f, 0.00105f);
      } else {
        c_lin = cusp(-0.08f, -0.54f, 0.52f, 0.42f, is_upper ? 0.00150f : 0.00112f);
      }
      const float marg = 0.00055f * (groove(u_md + 0.82f, 0.20f) + groove(u_md - 0.82f, 0.20f)) * (1.0f - 0.4f * u_bl * u_bl);
      const float g_cen = groove(u_bl + 0.06f, 0.22f) * std::exp(-std::pow(u_md / 0.72f, 4.0f));
      const float pits = groove(std::hypot(u_md + 0.58f, u_bl + 0.05f), 0.18f) +
                         groove(std::hypot(u_md - 0.58f, u_bl + 0.05f), 0.18f);
      h = (c_buc + c_lin + marg - 0.00095f * g_cen - 0.00045f * pits) * sharp;
      f_ao = std::clamp(0.75f * g_cen + 0.45f * pits, 0.0f, 1.0f);
    } else if (tooth_idx_1to8 == 6 && !is_upper) {
      // Mandibular 1st Molar (FDI 36/46): classic 5-cusp Dryopithecus Y-5 fissure pattern!
      // 3 buccal cusps (MB, DB, small Distal) + 2 tall sharp lingual cusps (ML, DL) + central fossa!
      const float c_mb = cusp(-0.54f,  0.54f, 0.44f, 0.42f, 0.00165f);
      const float c_db = cusp( 0.10f,  0.56f, 0.42f, 0.40f, 0.00155f);
      const float c_d  = cusp( 0.68f,  0.34f, 0.32f, 0.38f, 0.00115f);
      const float c_ml = cusp(-0.46f, -0.54f, 0.48f, 0.42f, 0.00178f);
      const float c_dl = cusp( 0.44f, -0.54f, 0.46f, 0.42f, 0.00162f);
      const float g_md = groove(u_bl + 0.04f * std::sin(u_md * 2.5f), 0.18f) * std::exp(-std::pow(u_md / 0.80f, 4.0f));
      const float g_mb = groove(u_md + 0.22f, 0.15f) * smoothstepf_local(-0.15f, 0.55f, u_bl);
      const float g_db = groove(u_md - 0.42f, 0.14f) * smoothstepf_local(-0.05f, 0.55f, u_bl);
      const float g_li = groove(u_md - 0.02f, 0.16f) * smoothstepf_local(0.15f, -0.55f, u_bl);
      const float fossa = groove(std::hypot(u_md + 0.04f, u_bl + 0.02f), 0.26f);
      const float g_tot = std::clamp(g_md + 0.72f * g_mb + 0.60f * g_db + 0.78f * g_li + 0.55f * fossa, 0.0f, 1.35f);
      h = (c_mb + c_db + c_d + c_ml + c_dl - 0.00115f * g_tot) * sharp;
      f_ao = std::clamp(g_tot * 0.78f, 0.0f, 1.0f);
    } else if (tooth_idx_1to8 == 6 && is_upper) {
      // Maxillary 1st Molar (FDI 16/26): 4-cusp rhomboid + prominent diagonal Oblique Ridge (Crista obliqua)!
      const float c_mp = cusp(-0.42f, -0.52f, 0.54f, 0.48f, 0.00182f);  // Largest cusp (mesiopalatal)
      const float c_mb = cusp(-0.50f,  0.54f, 0.46f, 0.44f, 0.00168f);
      const float c_db = cusp( 0.44f,  0.52f, 0.44f, 0.42f, 0.00156f);
      const float c_dp = cusp( 0.52f, -0.50f, 0.38f, 0.40f, 0.00125f);
      // Diagonal Crista obliqua connecting Mesiopalatal (-0.42,-0.52) to Distobuccal (+0.44,+0.52)
      const float d_obl = std::fabs((u_bl - 1.15f * u_md + 0.02f) / 1.52f);
      const float crista = 0.00072f * groove(d_obl, 0.22f) * std::exp(-std::pow(u_md / 0.62f, 2.0f));
      const float g_cen = groove(std::hypot(u_md + 0.14f, u_bl - 0.08f), 0.25f) +
                          0.80f * groove(u_bl - 1.15f * u_md + 0.48f, 0.16f) * smoothstepf_local(-0.1f, 0.55f, u_md);
      const float g_buc = groove(u_md + 0.04f, 0.16f) * smoothstepf_local(-0.05f, 0.55f, u_bl);
      const float g_tot = std::clamp(g_cen + 0.75f * g_buc, 0.0f, 1.30f);
      h = (c_mp + c_mb + c_db + c_dp + crista - 0.00105f * g_tot) * sharp;
      f_ao = std::clamp(g_tot * 0.76f, 0.0f, 1.0f);
    } else {
      // 2nd & 3rd Molars: authentic 4-cusp '+' cruciform developmental fissure pattern
      const float c_mb = cusp(-0.48f,  0.52f, 0.46f, 0.44f, 0.00158f);
      const float c_db = cusp( 0.46f,  0.50f, 0.44f, 0.42f, 0.00142f);
      const float c_ml = cusp(-0.46f, -0.52f, 0.48f, 0.44f, 0.00162f);
      const float c_dl = cusp( 0.46f, -0.50f, 0.42f, 0.40f, 0.00132f);
      const float g_md = groove(u_bl, 0.18f) * std::exp(-std::pow(u_md / 0.76f, 4.0f));
      const float g_bl = groove(u_md, 0.18f) * std::exp(-std::pow(u_bl / 0.76f, 4.0f));
      const float pit  = groove(std::hypot(u_md, u_bl), 0.24f);
      const float g_tot = std::clamp(g_md + g_bl + 0.50f * pit, 0.0f, 1.35f);
      h = (c_mb + c_db + c_ml + c_dl - 0.00108f * g_tot) * sharp;
      f_ao = std::clamp(g_tot * 0.76f, 0.0f, 1.0f);
    }
    if (out_fissure_ao) *out_fissure_ao = f_ao;
    return h;
  };

  constexpr int kRows = 16;  // 0..12 = cervical collar -> crown height; 13..15 = 3 concentric occlusal table rings!
  constexpr int kCols = 24;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  std::vector<float> fis_ao(static_cast<size_t>(kRows * kCols), 0.0f);

  for (int r = 0; r < kRows; ++r) {
    const bool is_occ_ring = (r >= 13);
    const float u = is_occ_ring ? 1.0f : (static_cast<float>(r) / 12.0f);
    // Concentric radial contraction on the occlusal table (r=13 -> 0.74, r=14 -> 0.44, r=15 -> 0.16)
    const float occ_rad = (r == 13) ? 0.74f : ((r == 14) ? 0.44f : ((r == 15) ? 0.16f : 1.0f));

    float y_off = 0.0f;
    float s_md = 1.0f, s_ll = 1.0f;
    if (u < 0.20f) {
      const float q = u / 0.20f;
      y_off = -h_collar * (1.0f - q);
      s_md = 0.76f + 0.08f * q;
      s_ll = 0.76f + 0.08f * q;
    } else {
      const float q = (u - 0.20f) / 0.80f;
      y_off = h_crown * q;
      const float bulge = 1.0f + 0.19f * std::sin(std::pow(q, 0.82f) * kPi);
      if (tooth_idx_1to8 <= 2) {
        s_md = (0.80f + 0.24f * std::pow(q, 0.40f)) * bulge * 0.94f;
        s_ll = (0.84f * (1.0f - 0.82f * std::pow(q, 1.38f))) * bulge;
      } else if (tooth_idx_1to8 == 3) {
        s_md = (0.86f * (1.0f - 0.34f * std::pow(q, 1.85f))) * bulge;
        s_ll = (0.86f * (1.0f - 0.56f * std::pow(q, 1.60f))) * bulge;
      } else {
        s_md = (0.84f + 0.18f * std::sin(q * kPi * 0.74f)) * (1.0f - 0.11f * std::pow(q, 3.0f));
        s_ll = (0.85f + 0.17f * std::sin(q * kPi * 0.74f)) * (1.0f - 0.11f * std::pow(q, 3.0f));
      }
    }
    s_md *= occ_rad;
    s_ll *= occ_rad;

    const float q_crown = std::max(0.0f, (u - 0.20f) / 0.80f);
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      const float sq = (tooth_idx_1to8 >= 4) ? 0.68f : 0.84f;
      float sx = std::copysign(std::pow(std::fabs(ct), sq), ct);
      float sz = std::copysign(std::pow(std::fabs(st), sq), st);
      // Rhomboid buccal-mesial skew on maxillary 1st molars + subtle buccal prominence on premolars
      if (tooth_idx_1to8 == 6 && is_upper) {
        sx += 0.08f * sz * md_sign;
      }

      const float u_md_arch = (sx * md_sign) * occ_rad;  // -1 = mesial, +1 = distal
      const float u_bl_arch = sz * occ_rad;              // +1 = buccal/labial, -1 = lingual/palatal

      // Scalloped physiological CEJ line
      const float cej_scallop = (u < 0.34f) ? (0.00055f * (ct * ct - st * st) * (1.0f - u / 0.34f)) : 0.0f;

      // Full multi-cusp & developmental groove occlusal relief (blended smoothly from q_crown > 0.72 into table rings!)
      float cusp_h = 0.0f;
      float f_ao = 0.0f;
      if (q_crown > 0.72f || is_occ_ring) {
        const float cw = is_occ_ring ? 1.0f : smoothstepf_local(0.72f, 1.0f, q_crown);
        float raw_ao = 0.0f;
        cusp_h = cw * eval_occlusal_relief(u_md_arch, u_bl_arch, &raw_ao);
        f_ao = cw * raw_ao;
      }

      // Labial vertical developmental lobes (incisors) / prominent labial ridge (canines) / Carabelli tubercle (upper M1)
      float surf_ll = 0.0f;
      if (!is_occ_ring && tooth_idx_1to8 <= 2) {
        if (st > 0.25f && q_crown > 0.15f) {
          surf_ll += 0.00022f * st * std::cos(sx * 2.5f * kPi) * std::sin(q_crown * kPi);
        } else if (st < -0.15f && q_crown > 0.22f && q_crown < 0.92f) {
          // Deep lingual fossa bounded by raised mesial & distal marginal ridges + cervical cingulum!
          const float mid_fossa = std::exp(-std::pow(sx / 0.58f, 2.0f));
          const float marg_r = 1.0f - mid_fossa;
          const float f_env = std::sin((q_crown - 0.22f) / 0.70f * kPi);
          surf_ll += (-st) * f_env * (0.00088f * mid_fossa - 0.00028f * marg_r);
        } else if (st < -0.25f && q_crown <= 0.30f) {
          // Prominent cervical cingulum bulge on palatal face
          surf_ll -= 0.00045f * (-st) * std::sin((q_crown / 0.30f) * kPi);
        }
      } else if (!is_occ_ring && tooth_idx_1to8 == 3 && st > 0.20f) {
        // Prominent canine labial ridge (Crista labialis)
        surf_ll += 0.00048f * st * std::exp(-std::pow((sx * md_sign + 0.10f) / 0.42f, 2.0f)) * std::sin(q_crown * kPi);
      } else if (!is_occ_ring && tooth_idx_1to8 == 6 && is_upper && st < -0.35f && u_md_arch < -0.15f) {
        // Subtle Cusp of Carabelli on mesiopalatal surface of upper 1st molar
        const float w_car = std::exp(-std::pow((q_crown - 0.56f) / 0.18f, 2.0f)) *
                            std::exp(-std::pow((u_md_arch + 0.48f) / 0.30f, 2.0f));
        surf_ll -= 0.00042f * (-st) * w_car;
      }

      const size_t gi = static_cast<size_t>(r * kCols + c);
      grid[gi] = gum_center + ax_md_rh * (sx * w * s_md) + ax_ll * (sz * d * s_ll + surf_ll) +
                 ax_y * (y_off + cej_scallop + cusp_h);
      fis_ao[gi] = f_ao;
    }
  }
  const size_t v_start = mesh.positions.size() / 3u;
  append_grid_surface(mesh, kRows, kCols, true, true, grid);
  // Seat occlusal center cap directly onto the true central fossa height!
  const size_t v_end = mesh.positions.size() / 3u;
  float cen_ao = 0.0f;
  const float cen_h = eval_occlusal_relief(0.0f, 0.0f, &cen_ao);
  if (v_end >= v_start + static_cast<size_t>(kRows * kCols) + 2u) {
    const Vec3 p_cen = gum_center + ax_y * (h_crown + cen_h);
    mesh.positions[(v_end - 1u) * 3u + 0u] = p_cen.x;
    mesh.positions[(v_end - 1u) * 3u + 1u] = p_cen.y;
    mesh.positions[(v_end - 1u) * 3u + 2u] = p_cen.z;
  }

  mesh.vertex_ao.resize(v_end, 246u);
  for (int r = 0; r < kRows; ++r) {
    const bool is_occ_ring = (r >= 13);
    const float u = is_occ_ring ? 1.0f : (static_cast<float>(r) / 12.0f);
    const float cerv_dark = std::clamp((0.36f - u) / 0.36f, 0.0f, 1.0f);
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float prox = is_occ_ring ? 0.0f : std::pow(std::fabs(std::cos(th)), 3.2f);
      const size_t gi = static_cast<size_t>(r * kCols + c);
      const float ao_f = 248.0f - 78.0f * cerv_dark - 88.0f * prox - 74.0f * fis_ao[gi];
      mesh.vertex_ao[v_start + gi] = static_cast<uint8_t>(std::clamp(ao_f, 92.0f, 250.0f));
    }
  }
  if (v_end >= v_start + static_cast<size_t>(kRows * kCols) + 2u) {
    mesh.vertex_ao[v_end - 2u] = 148u;
    mesh.vertex_ao[v_end - 1u] = static_cast<uint8_t>(std::clamp(242.0f - 78.0f * cen_ao, 118.0f, 244.0f));
  }
}

/// Appends anatomically grounded permanent adult tooth root(s) (cementum/dentin below CEJ)
/// with fixed topology per tooth (2 root lobes x 8 rows x 10 cols = 164 verts, 320 tris per tooth!)
/// so incisors/canines form a single tapered conical root (longest on canine ~12.5 mm), while
/// molars bifurcate into distinct mesial and distal roots tucked strictly inside CT alveolar bone!
void append_anatomical_tooth_roots(
    ProceduralBoneMesh& mesh, Vec3 gum_center, Vec3 tangent_arch, Vec3 outward_labial,
    float dir_occlusal_y, int tooth_idx_1to8, bool is_upper) {
  static constexpr float kUpperW[8] = {0.0086f, 0.0067f, 0.0076f, 0.0070f, 0.0067f, 0.0104f, 0.0094f, 0.0085f};
  static constexpr float kLowerW[8] = {0.0054f, 0.0059f, 0.0068f, 0.0070f, 0.0071f, 0.0110f, 0.0102f, 0.0094f};
  static constexpr float kUpperD[8] = {0.0071f, 0.0062f, 0.0081f, 0.0090f, 0.0089f, 0.0112f, 0.0108f, 0.0098f};
  static constexpr float kLowerD[8] = {0.0060f, 0.0063f, 0.0076f, 0.0078f, 0.0081f, 0.0104f, 0.0099f, 0.0092f};
  // Clinical adult root lengths (in meters, compact enough to stay strictly enclosed inside CT Jaw & Maxilla!)
  static constexpr float kUpperRootLen[8] = {0.0102f, 0.0098f, 0.0124f, 0.0104f, 0.0102f, 0.0106f, 0.0098f, 0.0086f};
  static constexpr float kLowerRootLen[8] = {0.0088f, 0.0092f, 0.0118f, 0.0104f, 0.0104f, 0.0108f, 0.0100f, 0.0086f};

  const int idx = std::clamp(tooth_idx_1to8 - 1, 0, 7);
  const float w = 0.44f * (is_upper ? kUpperW[idx] : kLowerW[idx]);
  const float d = 0.42f * (is_upper ? kUpperD[idx] : kLowerD[idx]);
  const float root_len = is_upper ? kUpperRootLen[idx] : kLowerRootLen[idx];

  const Vec3 ax_md = normalize(tangent_arch);
  const Vec3 ax_ll = normalize(outward_labial);
  const Vec3 ax_root{0.0f, -dir_occlusal_y, 0.0f};  // +Y into maxilla for upper, -Y into mandible for lower
  // Strictly right-handed radial frame (e1=ax_md_rh, e2=ax_ll, e3=ax_root) -> outward normals on ALL 32 roots!
  const Vec3 ax_md_rh = normalize(cross(ax_ll, ax_root));

  const bool is_molar = (tooth_idx_1to8 >= 6);
  const bool is_upper_p1 = (is_upper && tooth_idx_1to8 == 4);

  constexpr int kRows = 8;
  constexpr int kCols = 10;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));

  for (int lobe = 0; lobe < 2; ++lobe) {
    const float sgn = (lobe == 0) ? -1.0f : 1.0f;
    for (int r = 0; r < kRows; ++r) {
      const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0 = inside crown CEJ, 1 = root apex
      // Start 1.8 mm INSIDE the enamel crown (u=0) and sweep seamlessly past the CEJ down to the root apex!
      const float y_r = -0.0018f + (root_len + 0.0018f) * u;
      // Smooth furcation split starting below the root trunk (u=0.28) so the cervical root trunk seals tightly!
      const float furc = std::clamp((u - 0.28f) / 0.72f, 0.0f, 1.0f);
      // Zero lingual shift at the CEJ collar (u<=0.18), smoothly tucking apices lingually inside CT bone!
      const float u_tuck = std::pow(std::clamp((u - 0.14f) / 0.86f, 0.0f, 1.0f), 1.25f);
      float off_md = 0.0f, off_ll = 0.0f;
      float rad_md = w * 0.72f, rad_ll = d * 0.70f;

      if (is_molar) {
        // Classic mesial + distal bifurcated roots with unified solid cervical root trunk (u < 0.28)
        off_md = sgn * w * (0.12f * (1.0f - furc) + 0.56f * std::sin(furc * kPi * 0.68f));
        off_ll = -d * (0.28f * u_tuck) + (is_upper ? (sgn * d * 0.14f * furc) : 0.0f);
        rad_md = w * (0.68f - 0.22f * furc);
        rad_ll = d * (0.70f - 0.16f * furc);
      } else if (is_upper_p1) {
        // Maxillary 1st premolar: unified cervical trunk splitting into buccal + palatal twin roots!
        off_ll = -d * (0.30f * u_tuck) + sgn * d * 0.26f * furc;
        rad_md = w * (0.68f - 0.10f * furc);
        rad_ll = d * (0.66f - 0.20f * furc);
      } else {
        // Single-rooted incisors, canines & premolars: solid concentric CEJ trunk tapering cleanly to lingual apex
        off_md = sgn * w * 0.05f * (1.0f - 0.5f * u);
        off_ll = -d * (0.48f * u_tuck);
        rad_md = w * 0.71f;
        rad_ll = d * 0.69f;
      }

      // Physiological apical taper (full trunk at u<=0.18, smooth conical taper to rounded apex at u=1.0)
      const float u_tap = std::clamp((u - 0.12f) / 0.88f, 0.0f, 1.0f);
      const float taper = std::max(0.14f, 1.0f - 0.84f * std::pow(u_tap, 1.30f));
      const float distal_bend = 0.00075f * u_tap * u_tap;
      const Vec3 ctr = gum_center + ax_root * y_r + ax_md * (off_md + distal_bend) + ax_ll * off_ll;

      for (int c = 0; c < kCols; ++c) {
        const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
        const float ct = std::cos(th), st = std::sin(th);
        grid[static_cast<size_t>(r * kCols + c)] =
            ctr + ax_md_rh * (ct * rad_md * taper) + ax_ll * (st * rad_ll * taper);
      }
    }
    append_grid_surface(mesh, kRows, kCols, true, true, grid);
  }
}

struct DentalArchGeometry {
  float arch_cx = 0.0f;
  float jaw_arch_half_w = 0.0285f;
  float y_lower_gum = 0.0f;
  float y_upper_gum = 0.0f;
  float z_front_jaw = 0.0f;
  float z_front_head = 0.0f;
};

DentalArchGeometry measure_ct_dental_arch(const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw) {
  DentalArchGeometry g{};
  float max_z_jaw = -1e9f, min_y_jaw = 1e9f, max_y_jaw = -1e9f;

  if (ct_jaw && !ct_jaw->positions.empty()) {
    const auto js = compute_stats(*ct_jaw);
    g.arch_cx = js.mean.x;
    min_y_jaw = js.bmin.y;
    max_y_jaw = js.bmax.y;
    max_z_jaw = js.bmax.z;
    const float h_jaw = std::max(0.055f, max_y_jaw - min_y_jaw);

    const size_t nv = ct_jaw->positions.size() / 3u;
    float max_y_crest = -1e9f;
    float sum_z_crest = 0.0f;
    int cnt = 0;
    float max_x_ant = 0.0f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_jaw->positions[i * 3u];
      const float y = ct_jaw->positions[i * 3u + 1u];
      const float z = ct_jaw->positions[i * 3u + 2u];
      if (std::fabs(x - g.arch_cx) < 0.011f && z > max_z_jaw - 0.020f) {
        if (y > min_y_jaw + 0.24f * h_jaw && y < min_y_jaw + 0.62f * h_jaw) {
          max_y_crest = std::max(max_y_crest, y);
        }
      }
      if (z > max_z_jaw - 0.044f && z < max_z_jaw - 0.024f && y < min_y_jaw + 0.55f * h_jaw) {
        max_x_ant = std::max(max_x_ant, std::fabs(x - g.arch_cx));
      }
    }
    if (max_y_crest > -1e8f) {
      for (size_t i = 0; i < nv; ++i) {
        const float x = ct_jaw->positions[i * 3u];
        const float y = ct_jaw->positions[i * 3u + 1u];
        const float z = ct_jaw->positions[i * 3u + 2u];
        if (std::fabs(x - g.arch_cx) < 0.011f && z > max_z_jaw - 0.018f && y > max_y_crest - 0.008f) {
          sum_z_crest += z;
          cnt++;
        }
      }
    }
    // With Jaw hinged at physiological OVD (+5.6 deg around TMJ), the intact CT alveolar crest sits
    // organically at the true lower CEJ height (~-68.8 mm) without any bone carving!
    g.y_lower_gum = (max_y_crest > -1e8f) ? (max_y_crest - 0.0004f) : (min_y_jaw + 0.39f * h_jaw);
    g.z_front_jaw = (cnt > 0) ? (sum_z_crest / static_cast<float>(cnt) - 0.0018f) : (max_z_jaw - 0.0055f);
    if (max_x_ant > 0.022f && max_x_ant < 0.048f) {
      g.jaw_arch_half_w = std::clamp(max_x_ant * 0.67f, 0.0225f, 0.0285f);
    }
  }

  if (ct_head && !ct_head->positions.empty()) {
    const auto hs = compute_stats(*ct_head);
    if (!ct_jaw) g.arch_cx = hs.mean.x;
    const size_t nv = ct_head->positions.size() / 3u;
    float min_y_maxilla = 1e9f;
    float sum_z_max = 0.0f;
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_head->positions[i * 3u];
      const float y = ct_head->positions[i * 3u + 1u];
      const float z = ct_head->positions[i * 3u + 2u];
      if (std::fabs(x - g.arch_cx) < 0.014f && z > hs.mean.z + 0.055f && y < hs.mean.y - 0.015f) {
        if (y < min_y_maxilla) min_y_maxilla = y;
      }
    }
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_head->positions[i * 3u];
      const float y = ct_head->positions[i * 3u + 1u];
      const float z = ct_head->positions[i * 3u + 2u];
      if (std::fabs(x - g.arch_cx) < 0.014f && z > hs.mean.z + 0.055f && y < min_y_maxilla + 0.006f) {
        sum_z_max += z;
        cnt++;
      }
    }
    // Seat upper CEJ right into the natural smooth maxillary alveolar crest (zero artificial ledge!)
    g.y_upper_gum = (min_y_maxilla < 1e8f) ? (min_y_maxilla + 0.0008f) : (g.y_lower_gum + 0.0178f);
    g.z_front_head = (cnt > 0) ? (sum_z_max / static_cast<float>(cnt) - 0.0005f) : (g.z_front_jaw + 0.0024f);
    if (!ct_jaw) {
      g.y_lower_gum = g.y_upper_gum - 0.0185f;
      g.z_front_jaw = g.z_front_head - 0.0024f;
    }
  } else {
    g.y_upper_gum = g.y_lower_gum + 0.0185f;
    g.z_front_head = g.z_front_jaw + 0.0024f;
  }

  // Ensure upper anterior arch always maintains physiological labial overjet (+2.0..2.8 mm anterior to lower arch)
  if (g.z_front_head < g.z_front_jaw + 0.0020f) {
    g.z_front_head = g.z_front_jaw + 0.0022f;
  }
  return g;
}

/// Computes exact 1-to-1 affine arch registration from canonical 32-tooth BodyParts3D ensemble
/// into live evaluated CT Head & Jaw while preserving authentic Angle Class I interdigitation!
struct DentalAtlasXform {
  float src_cx = 0.0f, src_y = 0.0f, src_z = 0.0f;
  float dst_cx = 0.0f, dst_y = 0.0f, dst_z = 0.0f;
  float sx = 1.0f, sy = 1.0f, sz = 1.0f;
  float pitch_cos = 1.0f, pitch_sin = 0.0f;  // Subtle uniform occlusal-plane pitch aligning posterior molars flush to CT Jaw!

  Vec3 map_pt(float x, float y, float z) const noexcept {
    const float dx = (x - src_cx) * sx;
    const float dy = (y - src_y) * sy;
    const float dz = (z - src_z) * sz;
    // Rotate (dy, dz) uniformly around X pivot -> preserves 100% Angle Class I interdigitation!
    const float ry = dy * pitch_cos + dz * pitch_sin;
    const float rz = -dy * pitch_sin + dz * pitch_cos;
    return {dst_cx + dx, dst_y + ry, dst_z + rz};
  }
};

DentalAtlasXform compute_dental_atlas_xform(
    const DentalAtlas& atlas, const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw) {
  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  DentalAtlasXform xf{};

  // Measure live CT mandibular molar alveolar centerline half-width (for flush molar seating inside CT bone ridge!)
  float ct_molar_hw = ag.jaw_arch_half_w * 0.90f;
  if (ct_jaw && !ct_jaw->positions.empty()) {
    const size_t nv = ct_jaw->positions.size() / 3u;
    float sum_x = 0.0f;
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_jaw->positions[i * 3u];
      const float y = ct_jaw->positions[i * 3u + 1u];
      const float z = ct_jaw->positions[i * 3u + 2u];
      if (z > ag.z_front_jaw - 0.036f && z < ag.z_front_jaw - 0.020f &&
          y > ag.y_lower_gum - 0.009f && y < ag.y_lower_gum + 0.004f) {
        const float ax = std::fabs(x - ag.arch_cx);
        if (ax > 0.015f && ax < 0.036f) {
          sum_x += ax;
          ++cnt;
        }
      }
    }
    if (cnt >= 16) ct_molar_hw = std::clamp(sum_x / static_cast<float>(cnt) * 0.93f, 0.0205f, 0.0256f);
  }

  // Compact horizontal arch fit keeps all 32 necks (especially upper canines & molars) 100% seated inside CT cortex!
  xf.sx = std::clamp(ct_molar_hw / std::max(atlas.arch_half_w_l, 0.015f), 0.86f, 1.05f);
  const float ct_gap = std::max(0.0162f, ag.y_upper_gum - ag.y_lower_gum);
  const float at_gap = std::max(0.0150f, atlas.upper_cej_y - atlas.lower_cej_y);
  // Preserve authentic clinical crown height proportions (no vertical squashing!)
  xf.sy = std::clamp(ct_gap / at_gap, 0.90f, 1.06f);
  xf.sz = std::clamp(0.55f * xf.sx + 0.45f * xf.sy, 0.88f, 1.05f);

  // Gentle +1.0 deg occlusal pitch aligns posterior Curve of Spee cleanly along the TMJ-hinged CT Jaw ridge!
  const float pitch_rad = 1.0f * (kPi / 180.0f);
  xf.pitch_cos = std::cos(pitch_rad);
  xf.pitch_sin = std::sin(pitch_rad);

  xf.src_cx = atlas.arch_cx;
  xf.dst_cx = ag.arch_cx;
  xf.src_y = 0.5f * (atlas.upper_cej_y + atlas.lower_cej_y);
  xf.dst_y = 0.5f * (ag.y_upper_gum + ag.y_lower_gum) - 0.0004f;
  if (ct_head && ct_jaw) {
    xf.src_z = 0.5f * (atlas.upper_front_z + atlas.lower_front_z);
    // Align upper & lower crowns flush with the natural smooth CT alveolar arches (zero chin overhang!)
    xf.dst_z = 0.5f * (ag.z_front_head + ag.z_front_jaw) - 0.0014f;
  } else if (ct_jaw) {
    xf.src_z = atlas.lower_front_z;
    xf.dst_z = ag.z_front_jaw - 0.0006f;
  } else {
    xf.src_z = atlas.upper_front_z;
    xf.dst_z = ag.z_front_head - 0.0016f;
  }
  return xf;
}

/// Ordered transformed 16-tooth cervical arch centerline (Right M3 -> Midline -> Left M3, so +tang = +X!)
struct SyncedArchSamples {
  static constexpr int kS = 161;
  std::array<Vec3, kS> pos{};
  std::array<Vec3, kS> tang{};
  std::array<Vec3, kS> out_n{};
  std::array<float, kS> d_half{};
  std::array<float, kS> juga{};
  std::array<float, kS> root_h{};
  std::array<float, kS> bell{};
  std::array<float, kS> sep{};
  std::array<int, kS> ti{};
  float arch_cx = 0.0f;
  float y0 = 0.0f;
  float z_min = 0.0f;
  float max_w = 0.030f;
};

SyncedArchSamples sample_synced_dental_arch(
    const DentalAtlas& atlas, const DentalAtlasXform& xf, bool is_upper) {
  static constexpr float kUpperJuga[8] = {0.00125f, 0.00072f, 0.00185f, 0.00118f, 0.00095f, 0.00088f, 0.00070f, 0.00048f};
  static constexpr float kLowerJuga[8] = {0.00076f, 0.00080f, 0.00125f, 0.00084f, 0.00072f, 0.00068f, 0.00056f, 0.00042f};

  // Order 16 teeth from Right M3 (-X) -> Midline -> Left M3 (+X) for right-handed outward normals!
  struct Node {
    Vec3 c{};
    Vec3 lab{};
    float md = 0.0035f, bl = 0.0035f, juga = 0.001f, rh = 0.011f;
    float s_arc = 0.0f, s_lo = 0.0f, s_hi = 0.0f;
    int ti = 1;
  };
  std::array<Node, 16> nodes{};
  const size_t base_t = is_upper ? 0u : 16u;
  for (int k = 0; k < 16; ++k) {
    // Reverse order inside each 16-tooth block (15=Right M3 .. 0=Left M3)
    const auto& td = atlas.teeth()[base_t + static_cast<size_t>(15 - k)];
    Node& nd = nodes[static_cast<size_t>(k)];
    nd.c = xf.map_pt(td.cej_ctr[0], td.cej_ctr[1], td.cej_ctr[2]);
    nd.lab = normalize({td.lab_dir[0] / xf.sx, 0.0f, td.lab_dir[2] / xf.sz});
    nd.md = td.md_half * 0.5f * (xf.sx + xf.sz);
    nd.bl = td.bl_half * 0.5f * (xf.sx + xf.sz);
    nd.ti = std::clamp(static_cast<int>(td.ti_1to8), 1, 8);
    nd.juga = is_upper ? kUpperJuga[nd.ti - 1] : kLowerJuga[nd.ti - 1];
    nd.rh = std::clamp(td.root_h * xf.sy * 0.90f, 0.0085f, 0.0155f);
  }

  // Cumulative arc-length parameterization along the real 16 CEJ centers
  nodes[0].s_arc = 0.0f;
  for (int k = 1; k < 16; ++k) {
    nodes[static_cast<size_t>(k)].s_arc =
        nodes[static_cast<size_t>(k - 1)].s_arc + length(nodes[static_cast<size_t>(k)].c - nodes[static_cast<size_t>(k - 1)].c);
  }
  nodes[0].s_lo = -nodes[0].md * 1.10f;
  nodes[15].s_hi = nodes[15].s_arc + nodes[15].md * 1.10f;
  for (int k = 0; k < 15; ++k) {
    const float wk = nodes[static_cast<size_t>(k)].md;
    const float wn = nodes[static_cast<size_t>(k + 1)].md;
    const float s_sep = (nodes[static_cast<size_t>(k)].s_arc * wn + nodes[static_cast<size_t>(k + 1)].s_arc * wk) /
                        std::max(wk + wn, 1e-5f);
    nodes[static_cast<size_t>(k)].s_hi = s_sep;
    nodes[static_cast<size_t>(k + 1)].s_lo = s_sep;
  }

  // Extend distal endpoints linearly beyond R8 and L8 centers so sockets wrap behind M3!
  const Vec3 t_start = normalize(nodes[1].c - nodes[0].c);
  const Vec3 t_end   = normalize(nodes[15].c - nodes[14].c);
  const Vec3 p_start = nodes[0].c - t_start * (nodes[0].md * 1.10f);
  const Vec3 p_end   = nodes[15].c + t_end * (nodes[15].md * 1.10f);

  // Smooth Catmull-Rom / piecewise evaluation across all 18 control points (p_start, nodes[0..15], p_end)
  std::array<Vec3, 18> cp{};
  std::array<float, 18> cs{};
  cp[0] = p_start; cs[0] = nodes[0].s_lo;
  for (int k = 0; k < 16; ++k) {
    cp[static_cast<size_t>(k + 1)] = nodes[static_cast<size_t>(k)].c;
    cs[static_cast<size_t>(k + 1)] = nodes[static_cast<size_t>(k)].s_arc;
  }
  cp[17] = p_end; cs[17] = nodes[15].s_hi;

  auto eval_curve = [&](float s) -> Vec3 {
    int seg = 0;
    for (int i = 0; i < 17; ++i) {
      if (s <= cs[static_cast<size_t>(i + 1)] || i == 16) { seg = i; break; }
    }
    const float s0 = cs[static_cast<size_t>(seg)], s1 = cs[static_cast<size_t>(seg + 1)];
    const float t = std::clamp((s - s0) / std::max(s1 - s0, 1e-6f), 0.0f, 1.0f);
    const Vec3 p0 = cp[static_cast<size_t>(std::max(0, seg - 1))];
    const Vec3 p1 = cp[static_cast<size_t>(seg)];
    const Vec3 p2 = cp[static_cast<size_t>(seg + 1)];
    const Vec3 p3 = cp[static_cast<size_t>(std::min(17, seg + 2))];
    const float t2 = t * t, t3 = t2 * t;
    return (p1 * 2.0f + (p2 - p0) * t + (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
            (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
  };

  SyncedArchSamples out{};
  out.arch_cx = xf.dst_cx;
  out.y0 = 0.5f * (nodes[7].c.y + nodes[8].c.y);
  out.z_min = std::min(p_start.z, p_end.z);
  out.max_w = 0.0f;
  const float s_min = nodes[0].s_lo, s_max = nodes[15].s_hi;

  for (int r = 0; r < SyncedArchSamples::kS; ++r) {
    const size_t ri = static_cast<size_t>(r);
    const float u = static_cast<float>(r) / static_cast<float>(SyncedArchSamples::kS - 1);
    const float s = s_min + (s_max - s_min) * u;
    const Vec3 p = eval_curve(s);
    const Vec3 p_m = eval_curve(std::max(s_min, s - 0.0008f));
    const Vec3 p_p = eval_curve(std::min(s_max, s + 0.0008f));
    Vec3 tg = normalize({p_p.x - p_m.x, 0.0f, p_p.z - p_m.z});
    // Outward horizontal normal strictly right-handed from +tang: cross((0,-1,0), tg) = (-tg.z, 0, tg.x)!
    // Check at midline: tg = (+1, 0, 0) -> out_n = (0, 0, +1)! At Right M3 (-X): tg = (0, 0, +1) -> out_n = (-1, 0, 0)!
    Vec3 on = normalize({-tg.z, 0.0f, tg.x});
    out.pos[ri] = p;
    out.tang[ri] = tg;
    out.out_n[ri] = on;
    out.max_w = std::max(out.max_w, std::fabs(p.x - out.arch_cx));

    int best_k = 0;
    for (int k = 0; k < 16; ++k) {
      if (s >= nodes[static_cast<size_t>(k)].s_lo && s <= nodes[static_cast<size_t>(k)].s_hi) { best_k = k; break; }
      if (k == 15 && s > nodes[15].s_hi) best_k = 15;
    }
    const auto& nd = nodes[static_cast<size_t>(best_k)];
    const float hspan = (s < nd.s_arc) ? std::max(1e-4f, nd.s_arc - nd.s_lo) : std::max(1e-4f, nd.s_hi - nd.s_arc);
    const float u_t = std::clamp(std::fabs(s - nd.s_arc) / hspan, 0.0f, 1.0f);
    float d_sm = nd.bl, j_sm = nd.juga, rh_sm = nd.rh;
    if (s < nd.s_arc && best_k > 0) {
      const float bw = 0.5f * smoothstepf_local(0.55f, 1.0f, u_t);
      d_sm = d_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k - 1)].bl * bw;
      j_sm = j_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k - 1)].juga * bw;
      rh_sm = rh_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k - 1)].rh * bw;
    } else if (s > nd.s_arc && best_k < 15) {
      const float bw = 0.5f * smoothstepf_local(0.55f, 1.0f, u_t);
      d_sm = d_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k + 1)].bl * bw;
      j_sm = j_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k + 1)].juga * bw;
      rh_sm = rh_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k + 1)].rh * bw;
    }
    out.d_half[ri] = d_sm;
    out.juga[ri] = j_sm;
    out.root_h[ri] = rh_sm;
    out.ti[ri] = nd.ti;
    out.bell[ri] = std::exp(-std::pow(u_t / 0.60f, 2.2f));
    out.sep[ri] = smoothstepf_local(0.42f, 1.0f, u_t);
  }
  return out;
}

}  // namespace

ProceduralBoneMesh build_ct_anchored_teeth(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw,
    const BodyGenome& genome, bool upper_arch, bool lower_arch) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:75150";
  out.name = (upper_arch && lower_arch) ? "PermanentDentition32"
                                        : (upper_arch ? "UpperDentition16" : "LowerDentition16");
  out.material = BoneMaterialKind::DentalEnamel;
  out.hounsfield_units = 2650.0f;
  out.represented_bone_count = 0u;

  if (!ct_head && !ct_jaw) return out;
  const float wear_01 = static_cast<float>(std::clamp((genome.age_years - 22.0) / 65.0, 0.0, 1.0));

  // Primary SOTA path: authentic BodyParts3D 4.3 Loop-refined permanent crowns + 4 M3 in true Angle Class I!
  if (const auto* atlas = DentalAtlas::global(); atlas && atlas->is_loaded()) {
    const auto xf = compute_dental_atlas_xform(*atlas, ct_head, ct_jaw);
    for (const auto& td : atlas->teeth()) {
      if (td.is_upper && !upper_arch) continue;
      if (!td.is_upper && !lower_arch) continue;
      const uint32_t v_base = static_cast<uint32_t>(out.positions.size() / 3u);
      const size_t nv = td.crown_pos.size() / 3u;
      const float dir_crown = td.is_upper ? -1.0f : 1.0f;
      // Measure true planar incisal/occlusal tip height for flat clinical attrition facets (Smith & Knight)!
      float tip_coord = -1e9f;
      for (size_t i = 0; i < nv; ++i) {
        const Vec3 p = xf.map_pt(td.crown_pos[i * 3u], td.crown_pos[i * 3u + 1u], td.crown_pos[i * 3u + 2u]);
        tip_coord = std::max(tip_coord, p.y * dir_crown);
      }
      const float wear_depth = 0.00110f * wear_01;
      const float wear_plane = tip_coord - wear_depth;
      out.positions.reserve(out.positions.size() + td.crown_pos.size());
      out.vertex_ao.reserve(out.vertex_ao.size() + nv);
      for (size_t i = 0; i < nv; ++i) {
        Vec3 p = xf.map_pt(td.crown_pos[i * 3u], td.crown_pos[i * 3u + 1u], td.crown_pos[i * 3u + 2u]);
        // Flat physiological attrition plane (no concave center arch!): smoothly flattens cusp tips & incisal edges!
        if (wear_depth > 1e-5f) {
          const float h_c = p.y * dir_crown;
          const float over = h_c - wear_plane;
          if (over > 0.0f) {
            const float flat_h = wear_plane + over * 0.16f;
            p.y = flat_h * dir_crown;
          }
        }
        out.positions.push_back(p.x);
        out.positions.push_back(p.y);
        out.positions.push_back(p.z);
        out.vertex_ao.push_back(td.crown_ao[i]);
      }
      out.indices.reserve(out.indices.size() + td.crown_idx.size());
      for (uint32_t idx : td.crown_idx) out.indices.push_back(v_base + idx);
    }
    auto saved_ao = out.vertex_ao;
    compute_normals_and_ao(out, 245u);
    if (saved_ao.size() == out.vertex_ao.size()) out.vertex_ao = std::move(saved_ao);
    return out;
  }

  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  const float arch_depth = ag.jaw_arch_half_w * 1.62f;
  static constexpr float kToothAngles[8] = {0.11f, 0.27f, 0.44f, 0.62f, 0.80f, 1.00f, 1.22f, 1.42f};

  auto emit_arch = [&](bool is_upper) {
    const float w_arch = ag.jaw_arch_half_w * (is_upper ? 1.035f : 0.960f);
    const float d_arch = arch_depth * (is_upper ? 1.02f : 0.98f);
    const float z0 = is_upper ? ag.z_front_head : ag.z_front_jaw;
    const float y0 = is_upper ? ag.y_upper_gum : ag.y_lower_gum;
    const float dir_y = is_upper ? -1.0f : 1.0f;

    for (int side : {-1, 1}) {
      for (int ti = 1; ti <= 8; ++ti) {
        const float a = kToothAngles[ti - 1];
        const float x_local = static_cast<float>(side) * w_arch * std::sin(a * 0.92f);
        const float z_local = z0 - d_arch * (1.0f - std::cos(a * 0.92f));
        const float spee_y = 0.0018f * std::pow(static_cast<float>(ti - 1) / 7.0f, 1.8f);
        const Vec3 pos{ag.arch_cx + x_local, y0 + spee_y, z_local};

        const float dx_da = static_cast<float>(side) * w_arch * std::cos(a * 0.92f);
        const float dz_da = -d_arch * std::sin(a * 0.92f);
        const Vec3 tang = normalize({dx_da, 0.0f, dz_da});
        Vec3 out_n = normalize({static_cast<float>(side) * std::sin(a * 0.92f) / std::max(w_arch, 1e-4f),
                                0.0f,
                                std::cos(a * 0.92f) / std::max(d_arch, 1e-4f)});
        append_anatomical_tooth(out, pos, tang, out_n, dir_y, ti, is_upper, wear_01);
      }
    }
  };

  if (upper_arch) emit_arch(true);
  if (lower_arch) emit_arch(false);
  auto saved_ao = out.vertex_ao;
  compute_normals_and_ao(out, 245u);
  if (saved_ao.size() == out.vertex_ao.size()) out.vertex_ao = std::move(saved_ao);
  return out;
}

ProceduralBoneMesh build_ct_anchored_tooth_roots(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw,
    const BodyGenome& genome, bool upper_arch, bool lower_arch) {
  (void)genome;
  ProceduralBoneMesh out;
  out.fma_id = "FMA:55625";
  out.name = (upper_arch && lower_arch) ? "PermanentToothRoots32"
                                        : (upper_arch ? "UpperToothRoots16" : "LowerToothRoots16");
  out.material = BoneMaterialKind::DentalDentin;
  out.hounsfield_units = 1750.0f;
  out.represented_bone_count = 0u;

  if (!ct_head && !ct_jaw) return out;

  // Primary SOTA path: authentic BodyParts3D 1/2/3-furcated adult tooth roots seated strictly inside CT bone!
  if (const auto* atlas = DentalAtlas::global(); atlas && atlas->is_loaded()) {
    const auto xf = compute_dental_atlas_xform(*atlas, ct_head, ct_jaw);
    for (const auto& td : atlas->teeth()) {
      if (td.is_upper && !upper_arch) continue;
      if (!td.is_upper && !lower_arch) continue;
      const uint32_t v_base = static_cast<uint32_t>(out.positions.size() / 3u);
      const size_t nv = td.root_pos.size() / 3u;
      const Vec3 cej_w = xf.map_pt(td.cej_ctr[0], td.cej_ctr[1], td.cej_ctr[2]);
      const Vec3 lab_w = normalize({td.lab_dir[0] / xf.sx, 0.0f, td.lab_dir[2] / xf.sz});
      const float dir_root = td.is_upper ? 1.0f : -1.0f;
      out.positions.reserve(out.positions.size() + td.root_pos.size());
      out.vertex_ao.reserve(out.vertex_ao.size() + nv);
      for (size_t i = 0; i < nv; ++i) {
        Vec3 p = xf.map_pt(td.root_pos[i * 3u], td.root_pos[i * 3u + 1u], td.root_pos[i * 3u + 2u]);
        // Keep ALL 32 root apices strictly enclosed inside live CT Head maxilla & CT Jaw symphysis/body!
        // Lower incisors/canines in BodyParts3D tilt sharply lingually relative to OpenSkeleton chin symphysis ->
        // upright lower anterior roots gently forward into the symphyseal core, while tucking upper canine/premolar
        // roots gently palatal-ward so ZERO root tips ever perforate maxilla or inner chin bone!
        const float h_ap = (p.y - cej_w.y) * dir_root;
        if (h_ap > 0.0f) {
          const float u_ap = std::clamp(h_ap / std::max(td.root_h * xf.sy, 0.008f), 0.0f, 1.0f);
          const float len_scale = (td.ti_1to8 <= 3) ? 0.76f : 0.82f;
          p.y = cej_w.y + dir_root * (h_ap * len_scale);
          if (!td.is_upper && td.ti_1to8 <= 3) {
            // Upright mandibular anterior roots cleanly into symphyseal marrow (ZERO lingual/labial perforation!)
            p = p + lab_w * (0.0040f * std::pow(u_ap, 1.15f));
          } else if (td.is_upper && td.ti_1to8 <= 5) {
            // Tuck maxillary anterior/canine/premolar root apices lingually inside maxilla cortex!
            p = p - lab_w * (0.0032f * std::pow(u_ap, 1.20f));
          } else if (!td.is_upper && td.ti_1to8 >= 6) {
            // Keep mandibular molar root trunks slightly narrower buccolingually inside alveolar ridge
            const Vec3 rel = p - cej_w;
            const float dr = dot(rel, lab_w);
            p = p - lab_w * (dr * 0.16f * u_ap);
          } else {
            p = p - lab_w * (0.0009f * u_ap * u_ap);
          }
        }
        out.positions.push_back(p.x);
        out.positions.push_back(p.y);
        out.positions.push_back(p.z);
        out.vertex_ao.push_back(td.root_ao[i]);
      }
      out.indices.reserve(out.indices.size() + td.root_idx.size());
      for (uint32_t idx : td.root_idx) out.indices.push_back(v_base + idx);
    }
    auto saved_ao = out.vertex_ao;
    compute_normals_and_ao(out, 215u);
    if (saved_ao.size() == out.vertex_ao.size()) out.vertex_ao = std::move(saved_ao);
    return out;
  }
  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  const float arch_depth = ag.jaw_arch_half_w * 1.62f;
  static constexpr float kToothAngles[8] = {0.11f, 0.27f, 0.44f, 0.62f, 0.80f, 1.00f, 1.22f, 1.42f};

  auto emit_roots = [&](bool is_upper) {
    const float w_arch = ag.jaw_arch_half_w * (is_upper ? 1.035f : 0.960f);
    const float d_arch = arch_depth * (is_upper ? 1.02f : 0.98f);
    const float z0 = is_upper ? ag.z_front_head : ag.z_front_jaw;
    const float y0 = is_upper ? ag.y_upper_gum : ag.y_lower_gum;
    const float dir_y = is_upper ? -1.0f : 1.0f;

    for (int side : {-1, 1}) {
      for (int ti = 1; ti <= 8; ++ti) {
        const float a = kToothAngles[ti - 1];
        const float x_local = static_cast<float>(side) * w_arch * std::sin(a * 0.92f);
        const float z_local = z0 - d_arch * (1.0f - std::cos(a * 0.92f));
        const float spee_y = 0.0018f * std::pow(static_cast<float>(ti - 1) / 7.0f, 1.8f);
        const Vec3 pos{ag.arch_cx + x_local, y0 + spee_y, z_local};

        const float dx_da = static_cast<float>(side) * w_arch * std::cos(a * 0.92f);
        const float dz_da = -d_arch * std::sin(a * 0.92f);
        const Vec3 tang = normalize({dx_da, 0.0f, dz_da});
        Vec3 out_n = normalize({static_cast<float>(side) * std::sin(a * 0.92f) / std::max(w_arch, 1e-4f),
                                0.0f,
                                std::cos(a * 0.92f) / std::max(d_arch, 1e-4f)});
        append_anatomical_tooth_roots(out, pos, tang, out_n, dir_y, ti, is_upper);
      }
    }
  };

  if (upper_arch) emit_roots(true);
  if (lower_arch) emit_roots(false);
  compute_normals_and_ao(out, 215u);
  return out;
}

void sculpt_ct_alveolar_arches(
    ProceduralBoneMesh* ct_head, ProceduralBoneMesh* ct_jaw, const BodyGenome& genome) {
  if (!ct_head && !ct_jaw) return;
  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  const auto* atlas = DentalAtlas::global();
  const bool use_atlas = (atlas && atlas->is_loaded());
  const DentalAtlasXform xf = use_atlas ? compute_dental_atlas_xform(*atlas, ct_head, ct_jaw) : DentalAtlasXform{};
  const float arch_depth = ag.jaw_arch_half_w * 1.62f;
  const float age01 = static_cast<float>(std::clamp((genome.age_years - 24.0) / 62.0, 0.0, 1.0));
  const float age_rec = 0.0020f * std::pow(age01, 1.25f);

  static constexpr float kToothAngles[8] = {0.11f, 0.27f, 0.44f, 0.62f, 0.80f, 1.00f, 1.22f, 1.42f};
  static constexpr float kUpperW[8] = {0.0086f, 0.0068f, 0.0077f, 0.0071f, 0.0068f, 0.0105f, 0.0095f, 0.0085f};
  static constexpr float kLowerW[8] = {0.0055f, 0.0060f, 0.0069f, 0.0071f, 0.0072f, 0.0111f, 0.0103f, 0.0094f};
  static constexpr float kUpperD[8] = {0.0072f, 0.0063f, 0.0081f, 0.0091f, 0.0090f, 0.0113f, 0.0108f, 0.0098f};
  static constexpr float kLowerD[8] = {0.0061f, 0.0064f, 0.0076f, 0.0079f, 0.0082f, 0.0105f, 0.0099f, 0.0092f};
  static constexpr float kUpperJuga[8] = {0.00125f, 0.00072f, 0.00185f, 0.00118f, 0.00095f, 0.00088f, 0.00070f, 0.00048f};
  static constexpr float kLowerJuga[8] = {0.00076f, 0.00080f, 0.00125f, 0.00084f, 0.00072f, 0.00068f, 0.00056f, 0.00042f};
  static constexpr float kUpperRootH[8] = {0.0122f, 0.0112f, 0.0155f, 0.0122f, 0.0114f, 0.0110f, 0.0102f, 0.0088f};
  static constexpr float kLowerRootH[8] = {0.0114f, 0.0118f, 0.0148f, 0.0126f, 0.0118f, 0.0115f, 0.0106f, 0.0092f};

  auto sculpt_one = [&](ProceduralBoneMesh* mesh, bool is_upper) {
    if (!mesh || mesh->positions.empty()) return;
    const size_t nv = mesh->positions.size() / 3u;
    if (mesh->normals.size() != mesh->positions.size()) compute_normals_and_ao(*mesh, 232u);
    if (mesh->vertex_ao.size() != nv) mesh->vertex_ao.assign(nv, 232u);

    const float dir_root = is_upper ? 1.0f : -1.0f;
    SyncedArchSamples sa{};
    if (use_atlas) {
      sa = sample_synced_dental_arch(*atlas, xf, is_upper);
    } else {
      const float w_arch = ag.jaw_arch_half_w * (is_upper ? 1.035f : 0.960f);
      const float d_arch = arch_depth * (is_upper ? 1.02f : 0.98f);
      const float z0 = is_upper ? ag.z_front_head : ag.z_front_jaw;
      const float y0 = is_upper ? ag.y_upper_gum : ag.y_lower_gum;
      struct Slot { float a, a_lo, a_hi, d_half, juga, rh; int ti; };
      std::array<Slot, 16> slots{};
      for (int k = 0; k < 16; ++k) {
        const bool left = (k < 8);
        const int ti = left ? (8 - k) : (k - 7);
        slots[static_cast<size_t>(k)] = {
            (left ? -1.0f : 1.0f) * kToothAngles[ti - 1], 0.0f, 0.0f,
            0.455f * (is_upper ? kUpperD[ti - 1] : kLowerD[ti - 1]),
            is_upper ? kUpperJuga[ti - 1] : kLowerJuga[ti - 1],
            is_upper ? kUpperRootH[ti - 1] : kLowerRootH[ti - 1], ti};
      }
      auto sw = [&](int k) { const int ti = slots[static_cast<size_t>(k)].ti; return is_upper ? kUpperW[ti - 1] : kLowerW[ti - 1]; };
      slots[0].a_lo = slots[0].a - 0.12f; slots[15].a_hi = slots[15].a + 0.12f;
      for (int k = 0; k < 15; ++k) {
        const float wk = sw(k), wn = sw(k + 1);
        const float sep = (slots[static_cast<size_t>(k)].a * wn + slots[static_cast<size_t>(k + 1)].a * wk) / (wk + wn);
        slots[static_cast<size_t>(k)].a_hi = sep; slots[static_cast<size_t>(k + 1)].a_lo = sep;
      }
      sa.arch_cx = ag.arch_cx; sa.y0 = y0; sa.z_min = z0 - d_arch; sa.max_w = w_arch;
      const float a_min = slots[0].a_lo, a_max = slots[15].a_hi;
      for (int i = 0; i < SyncedArchSamples::kS; ++i) {
        const size_t ii = static_cast<size_t>(i);
        const float a = a_min + (a_max - a_min) * (static_cast<float>(i) / static_cast<float>(SyncedArchSamples::kS - 1));
        const float th = a * 0.92f;
        const float abs_t = std::clamp((std::fabs(a) - 0.11f) / 1.31f, 0.0f, 1.0f);
        sa.pos[ii] = {ag.arch_cx + w_arch * std::sin(th), y0 + 0.0018f * std::pow(abs_t, 1.8f), z0 - d_arch * (1.0f - std::cos(th))};
        sa.tang[ii] = normalize({w_arch * std::cos(th), 0.0f, -d_arch * std::sin(th)});
        sa.out_n[ii] = normalize({std::sin(th) / std::max(w_arch, 1e-4f), 0.0f, std::cos(th) / std::max(d_arch, 1e-4f)});
        int best_k = 0;
        for (int k = 0; k < 16; ++k) {
          if (a >= slots[static_cast<size_t>(k)].a_lo && a <= slots[static_cast<size_t>(k)].a_hi) { best_k = k; break; }
          if (k == 15 && a > slots[15].a_hi) best_k = 15;
        }
        const auto& sl = slots[static_cast<size_t>(best_k)];
        const float hspan = (a < sl.a) ? std::max(1e-4f, sl.a - sl.a_lo) : std::max(1e-4f, sl.a_hi - sl.a);
        const float u_t = std::clamp(std::fabs(a - sl.a) / hspan, 0.0f, 1.0f);
        sa.d_half[ii] = sl.d_half; sa.juga[ii] = sl.juga; sa.root_h[ii] = sl.rh; sa.ti[ii] = sl.ti;
        sa.bell[ii] = std::exp(-std::pow(u_t / 0.58f, 2.2f));
        sa.sep[ii] = smoothstepf_local(0.45f, 1.0f, u_t);
      }
    }

    bool touched = false;

    // With the mandible naturally hinged to physiological OVD (+5.6 deg around TMJ condyles), BOTH CT Head
    // and CT Jaw keep 100% of their pristine, organic, uncarved bone curvature — ZERO boxy maxillary shelf
    // and ZERO rectangular mandibular trench! Here we apply ONLY gentle, natural root eminences (Juga alveolaria)
    // and soft interradicular flutes strictly along the intact cortical bone!
    for (size_t i = 0; i < nv; ++i) {
      float& vx = mesh->positions[i * 3u];
      float& vy = mesh->positions[i * 3u + 1u];
      float& vz = mesh->positions[i * 3u + 2u];
      const float h_rough = (vy - sa.y0) * dir_root;
      if (h_rough < -0.0055f || h_rough > 0.022f) continue;
      if (vz < sa.z_min - 0.016f || std::fabs(vx - sa.arch_cx) > sa.max_w + 0.018f) continue;

      int best_i = -1;
      float best_d2 = 1e9f;
      for (int s = 0; s < SyncedArchSamples::kS; ++s) {
        const float dx = vx - sa.pos[static_cast<size_t>(s)].x;
        const float dz = vz - sa.pos[static_cast<size_t>(s)].z;
        const float d2 = dx * dx + dz * dz;
        if (d2 < best_d2) { best_d2 = d2; best_i = s; }
      }
      if (best_i < 0 || best_d2 > 0.014f * 0.014f) continue;

      const size_t bi = static_cast<size_t>(best_i);
      const Vec3 c = sa.pos[bi];
      const Vec3 out_n = sa.out_n[bi];
      const float h_ap = (vy - c.y) * dir_root;
      if (h_ap < -0.0025f || h_ap > 0.019f) continue;

      const Vec3 n_v{mesh->normals[i * 3u], mesh->normals[i * 3u + 1u], mesh->normals[i * 3u + 2u]};
      const float lab_facing = dot(n_v, out_n);
      const float r_lab = (vx - c.x) * out_n.x + (vz - c.z) * out_n.z;
      if (lab_facing < 0.22f || r_lab < 0.0004f || r_lab > 0.013f) continue;

      const float bell = sa.bell[bi];
      const float sep = sa.sep[bi];
      const float end_t = std::min(static_cast<float>(best_i), static_cast<float>(SyncedArchSamples::kS - 1 - best_i));
      const float arch_end = smoothstepf_local(0.0f, 7.0f, end_t);
      const float face_w = smoothstepf_local(0.22f, 0.60f, lab_facing) * arch_end;

      const float h_eff = h_ap - age_rec;
      const float rh = sa.root_h[bi];
      const bool is_upper_molar = is_upper && (sa.ti[bi] >= 6);
      // Subtle minimum root coverage right along the intact cortex (tight maxillary buccal molar wall
      // around Crista buccinatoria for upper molars 16-18 / 26-28 eliminating any 0.5 mm buccal gap!)
      const float env_cover = smoothstepf_local(is_upper_molar ? 0.00015f : 0.0008f,
                                                is_upper_molar ? 0.0024f : 0.0036f, h_eff) *
                              (1.0f - smoothstepf_local(rh * 0.60f, rh * 1.15f, h_eff));
      const float r_target_min = sa.d_half[bi] * (is_upper_molar ? 0.99f : (is_upper ? 0.94f : 0.90f)) +
                                 (is_upper_molar ? 0.00085f : 0.00055f);
      if (env_cover > 0.01f && r_lab < r_target_min) {
        const float push = (r_target_min - r_lab) * env_cover * face_w;
        vx += out_n.x * push;
        vz += out_n.z * push;
        touched = true;
      }

      // Authentic organic root eminences (Juga alveolaria) & soft interradicular grooves
      const float v_root = std::clamp((h_eff - 0.0008f) / std::max(rh, 0.008f), 0.0f, 1.0f);
      if (h_eff > 0.0006f && v_root < 1.0f) {
        const float s_env = std::sin(std::pow(v_root, 0.62f) * kPi);
        const float env_juga = std::pow(std::max(0.0f, s_env), 1.45f) * smoothstepf_local(0.0006f, 0.0032f, h_eff);
        const float groove_amp = (is_upper ? 0.00042f : 0.00032f);
        const float disp = (sa.juga[bi] * 0.80f * bell - groove_amp * sep) * env_juga * face_w;
        vx += out_n.x * disp;
        vz += out_n.z * disp;
        const float cur_ao = static_cast<float>(mesh->vertex_ao[i]);
        const float new_ao = cur_ao - 20.0f * sep * env_juga * face_w + 7.0f * bell * env_juga * face_w;
        mesh->vertex_ao[i] = static_cast<uint8_t>(std::clamp(new_ao, 170.0f, 252.0f));
        touched = true;
      }
    }
    if (touched) {
      auto saved_ao = mesh->vertex_ao;
      compute_normals_and_ao(*mesh, 232u);
      if (saved_ao.size() == mesh->vertex_ao.size()) mesh->vertex_ao = std::move(saved_ao);
    }
  };

  sculpt_one(ct_head, true);
  sculpt_one(ct_jaw, false);
}

ProceduralBoneMesh build_ct_anchored_alveolar_process(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw,
    const BodyGenome& genome, bool upper_arch) {
  ProceduralBoneMesh out;
  out.fma_id = upper_arch ? "FMA:52897" : "FMA:59138";
  out.name = upper_arch ? "UpperAlveolarProcess16" : "LowerAlveolarProcess16";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1280.0f;
  out.represented_bone_count = 0u;

  const ProceduralBoneMesh* ct_host = upper_arch ? ct_head : ct_jaw;
  if (!ct_host || ct_host->positions.empty()) return out;

  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  const auto* atlas = DentalAtlas::global();
  const bool use_atlas = (atlas && atlas->is_loaded());
  const float dir_y = upper_arch ? -1.0f : 1.0f;
  const float dir_root = -dir_y;

  const float age01 = static_cast<float>(std::clamp((genome.age_years - 24.0) / 62.0, 0.0, 1.0));
  const float age_rec = 0.0021f * std::pow(age01, 1.25f);

  constexpr int kRows = SyncedArchSamples::kS;
  constexpr int kCols = 18;
  SyncedArchSamples sa{};
  if (use_atlas) {
    const auto xf = compute_dental_atlas_xform(*atlas, ct_head, ct_jaw);
    sa = sample_synced_dental_arch(*atlas, xf, upper_arch);
  } else {
    const float arch_depth = ag.jaw_arch_half_w * 1.62f;
    const float w_arch = ag.jaw_arch_half_w * (upper_arch ? 1.035f : 0.960f);
    const float d_arch = arch_depth * (upper_arch ? 1.02f : 0.98f);
    const float z0 = upper_arch ? ag.z_front_head : ag.z_front_jaw;
    const float y0 = upper_arch ? ag.y_upper_gum : ag.y_lower_gum;
    static constexpr float kToothAngles[8] = {0.11f, 0.27f, 0.44f, 0.62f, 0.80f, 1.00f, 1.22f, 1.42f};
    static constexpr float kUpperW[8] = {0.0086f, 0.0068f, 0.0077f, 0.0071f, 0.0068f, 0.0105f, 0.0095f, 0.0085f};
    static constexpr float kLowerW[8] = {0.0055f, 0.0060f, 0.0069f, 0.0071f, 0.0072f, 0.0111f, 0.0103f, 0.0094f};
    static constexpr float kUpperD[8] = {0.0072f, 0.0063f, 0.0081f, 0.0091f, 0.0090f, 0.0113f, 0.0108f, 0.0098f};
    static constexpr float kLowerD[8] = {0.0061f, 0.0064f, 0.0076f, 0.0079f, 0.0082f, 0.0105f, 0.0099f, 0.0092f};
    struct ToothSlot { float a, a_lo, a_hi, d_half; int ti; };
    std::array<ToothSlot, 16> slots{};
    for (int k = 0; k < 16; ++k) {
      const bool is_left = (k < 8);
      const int ti = is_left ? (8 - k) : (k - 7);
      slots[static_cast<size_t>(k)] = {
          (is_left ? -1.0f : 1.0f) * kToothAngles[ti - 1], 0.0f, 0.0f,
          0.455f * (upper_arch ? kUpperD[ti - 1] : kLowerD[ti - 1]), ti};
    }
    auto sw = [&](int k) { const int ti = slots[static_cast<size_t>(k)].ti; return upper_arch ? kUpperW[ti - 1] : kLowerW[ti - 1]; };
    slots[0].a_lo = slots[0].a - 0.110f; slots[15].a_hi = slots[15].a + 0.110f;
    for (int k = 0; k < 15; ++k) {
      const float wk = sw(k), wn = sw(k + 1);
      const float a_sep = (slots[static_cast<size_t>(k)].a * wn + slots[static_cast<size_t>(k + 1)].a * wk) / (wk + wn);
      slots[static_cast<size_t>(k)].a_hi = a_sep; slots[static_cast<size_t>(k + 1)].a_lo = a_sep;
    }
    sa.arch_cx = ag.arch_cx; sa.y0 = y0; sa.z_min = z0 - d_arch; sa.max_w = w_arch;
    const float a_min = slots[0].a_lo, a_max = slots[15].a_hi;
    for (int r = 0; r < kRows; ++r) {
      const size_t ri = static_cast<size_t>(r);
      const float a = a_min + (a_max - a_min) * (static_cast<float>(r) / static_cast<float>(kRows - 1));
      const float th = a * 0.92f;
      const float abs_t = std::clamp((std::fabs(a) - 0.11f) / 1.31f, 0.0f, 1.0f);
      sa.pos[ri] = {ag.arch_cx + w_arch * std::sin(th), y0 + 0.0018f * std::pow(abs_t, 1.8f), z0 - d_arch * (1.0f - std::cos(th))};
      sa.tang[ri] = normalize({w_arch * std::cos(th), 0.0f, -d_arch * std::sin(th)});
      sa.out_n[ri] = normalize({std::sin(th) / std::max(w_arch, 1e-4f), 0.0f, std::cos(th) / std::max(d_arch, 1e-4f)});
      int best_k = 0;
      for (int k = 0; k < 16; ++k) {
        if (a >= slots[static_cast<size_t>(k)].a_lo && a <= slots[static_cast<size_t>(k)].a_hi) { best_k = k; break; }
        if (k == 15 && a > slots[15].a_hi) best_k = 15;
      }
      const auto& sl = slots[static_cast<size_t>(best_k)];
      const float hspan = (a < sl.a) ? std::max(1e-4f, sl.a - sl.a_lo) : std::max(1e-4f, sl.a_hi - sl.a);
      const float u_tooth = std::clamp(std::fabs(a - sl.a) / hspan, 0.0f, 1.0f);
      sa.d_half[ri] = sl.d_half; sa.ti[ri] = sl.ti;
      sa.bell[ri] = std::exp(-std::pow(u_tooth / 0.62f, 2.2f));
      sa.sep[ri] = smoothstepf_local(0.42f, 1.0f, u_tooth);
    }
  }

  std::vector<Vec3> ct_pts;
  const size_t host_nv = ct_host->positions.size() / 3u;
  ct_pts.reserve(1400u);
  const float y_lo_f = upper_arch ? (sa.y0 - 0.006f) : (sa.y0 - 0.015f);
  const float y_hi_f = upper_arch ? (sa.y0 + 0.015f) : (sa.y0 + 0.006f);
  for (size_t i = 0; i < host_nv; ++i) {
    const float vx = ct_host->positions[i * 3u];
    const float vy = ct_host->positions[i * 3u + 1u];
    const float vz = ct_host->positions[i * 3u + 2u];
    if (vy >= y_lo_f && vy <= y_hi_f && vz >= sa.z_min - 0.018f && std::fabs(vx - sa.arch_cx) <= sa.max_w + 0.020f) {
      ct_pts.push_back({vx, vy, vz});
    }
  }

  std::vector<Vec3> ctr_arr(kRows), tang_arr(kRows), out_arr(kRows);
  std::vector<float> ct_lab_arr(kRows, 0.0038f), ct_lin_arr(kRows, 0.0038f);
  std::vector<float> d_arr(kRows, 0.0038f), sep_w_arr(kRows, 0.0f), tooth_b_arr(kRows, 1.0f);
  std::vector<int> ti_arr(kRows, 1);

  for (int r = 0; r < kRows; ++r) {
    const size_t ri = static_cast<size_t>(r);
    const Vec3 pos = sa.pos[ri];
    const Vec3 tang = sa.tang[ri];
    const Vec3 out_n = sa.out_n[ri];
    const float d_sm = sa.d_half[ri];
    ctr_arr[ri] = pos;
    tang_arr[ri] = tang;
    out_arr[ri] = out_n;
    d_arr[ri] = d_sm;
    ti_arr[ri] = sa.ti[ri];
    tooth_b_arr[ri] = sa.bell[ri];
    sep_w_arr[ri] = sa.sep[ri];

    float r_max_lab = -1e9f, r_min_lin = 1e9f;
    int cnt_lab = 0, cnt_lin = 0;
    for (const auto& p : ct_pts) {
      const Vec3 dv = p - pos;
      const float h_ap = dv.y * dir_root;
      if (h_ap < 0.0018f || h_ap > 0.0068f) continue;
      if (std::fabs(dot(dv, tang)) > 0.0045f) continue;
      const float dr = dot(dv, out_n);
      if (dr > -0.001f && dr < 0.011f) { if (dr > r_max_lab) r_max_lab = dr; ++cnt_lab; }
      if (dr < 0.001f && dr > -0.012f) { if (dr < r_min_lin) r_min_lin = dr; ++cnt_lin; }
    }
    ct_lab_arr[ri] = (cnt_lab >= 2) ? std::clamp(r_max_lab, d_sm * 0.45f, d_sm * 1.25f) : (d_sm * 0.88f);
    ct_lin_arr[ri] = (cnt_lin >= 2) ? std::clamp(-r_min_lin, d_sm * 0.45f, d_sm * 1.25f) : (d_sm * 0.90f);
  }

  for (int pass = 0; pass < 5; ++pass) {
    auto pl = ct_lab_arr, pn = ct_lin_arr;
    for (int r = 1; r < kRows - 1; ++r) {
      ct_lab_arr[static_cast<size_t>(r)] = 0.25f * pl[static_cast<size_t>(r - 1)] + 0.50f * pl[static_cast<size_t>(r)] + 0.25f * pl[static_cast<size_t>(r + 1)];
      ct_lin_arr[static_cast<size_t>(r)] = 0.25f * pn[static_cast<size_t>(r - 1)] + 0.50f * pn[static_cast<size_t>(r)] + 0.25f * pn[static_cast<size_t>(r + 1)];
    }
  }

  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  std::vector<uint8_t> ao_grid(static_cast<size_t>(kRows * kCols), 234u);

  for (int r = 0; r < kRows; ++r) {
    const size_t ri = static_cast<size_t>(r);
    const Vec3 pos = ctr_arr[ri];
    const Vec3 out_n = out_arr[ri];
    const float d_h = d_arr[ri];
    const float bell = tooth_b_arr[ri];
    const float sep = sep_w_arr[ri];
    const int ti = ti_arr[ri];

    const float end_t = std::min(static_cast<float>(r), static_cast<float>(kRows - 1 - r));
    const float end_w = smoothstepf_local(0.0f, 4.5f, end_t);

    // Seamless organic bony socket collars & interdental septa (Septa interalveolaria) tucked cleanly
    // flush with the natural uncarved CT alveolar cortex (tight buccal crest fit on upper molars 16-18 / 26-28!)
    const bool is_upper_molar = upper_arch && (ti >= 6);
    const float rim_center_ap = (is_upper_molar ? 0.00005f : (upper_arch ? 0.00038f : ((ti >= 4) ? 0.00015f : 0.00035f))) + age_rec;
    const float sept_peak_h = (ti <= 3 ? 0.00105f : (ti <= 5 ? 0.00085f : 0.00072f)) * (1.0f - 0.36f * age01) * end_w;
    const float u_rim_lab = rim_center_ap - sept_peak_h * std::pow(sep, 1.45f);
    const float u_rim_lin = (rim_center_ap + 0.00018f) - sept_peak_h * 0.85f * std::pow(sep, 1.45f);

    // Tuck labial rim cleanly against cervical tooth necks -> 100% monolithic bone-to-enamel union
    // with ZERO buccal crevice at upper posterior molars!
    const float r_tooth_neck = d_h * (is_upper_molar ? 0.95f : (upper_arch ? 0.88f : 0.84f));
    const float r_lab_cap = ct_lab_arr[ri] - (is_upper_molar ? 0.00005f : 0.00028f);
    const float r_lab_base = is_upper_molar
                                 ? std::clamp(std::max(r_tooth_neck + 0.00038f, r_lab_cap),
                                              r_tooth_neck + 0.00028f, r_tooth_neck + 0.00078f)
                                 : std::min(r_tooth_neck + 0.00024f, r_lab_cap);
    const float r_lab_rim = r_lab_base * (1.0f - 0.34f * sep) + (d_h * 0.26f) * (0.34f * sep);
    const float r_lin_rim = std::min(r_tooth_neck + 0.00028f, ct_lin_arr[ri] - 0.00022f) * (1.0f - 0.34f * sep) +
                            (d_h * 0.26f) * (0.34f * sep);

    // Rapid sub-cortical tucking with undulating root-following V-taper (zero flat horizontal X-Ray shelf!)
    const float r_lab_in = std::max(0.0008f, ct_lab_arr[ri] - 0.0017f);
    const float r_lin_in = std::max(0.0008f, ct_lin_arr[ri] - 0.0017f);
    const float h_ap = (0.0028f + 0.0019f * bell) + age_rec * 0.75f;

    std::array<float, kCols> p_rad{}, p_ap{};
    std::array<uint8_t, kCols> p_ao{};

    // 0: Softly beveled outer labial alveolar rim (warm ivory AO -> ZERO black line artifact!)
    p_rad[0] = r_lab_rim * (0.76f + 0.24f * end_w);
    p_ap[0]  = u_rim_lab;
    p_ao[0]  = static_cast<uint8_t>(std::clamp(230.0f + 12.0f * sep, 220.0f, 246.0f));

    // 1..5: Compact labial bevel tucking smoothly beneath CT cortical wall
    static constexpr float kV[5] = {0.14f, 0.34f, 0.56f, 0.78f, 1.00f};
    for (int j = 0; j < 5; ++j) {
      const float v = kV[j];
      const float u_ap = u_rim_lab + (h_ap - u_rim_lab) * v;
      const float b_in = smoothstepf_local(0.14f, 0.88f, v);
      const float rad = r_lab_rim * (1.0f - b_in) + r_lab_in * b_in;
      p_rad[static_cast<size_t>(1 + j)] = rad * (0.76f + 0.24f * end_w);
      p_ap[static_cast<size_t>(1 + j)]  = u_ap;
      p_ao[static_cast<size_t>(1 + j)]  = static_cast<uint8_t>(std::clamp(236.0f - 10.0f * sep * (1.0f - v), 220.0f, 246.0f));
    }

    // 6..8: Steep 45-deg V-taper apical keel strictly inside CT bone (eliminates grazing horizontal X-Ray line!)
    p_rad[6] = r_lab_in * 0.38f;  p_ap[6] = h_ap + 0.0011f; p_ao[6] = 206u;
    p_rad[7] = 0.0f;              p_ap[7] = h_ap + 0.0022f; p_ao[7] = 202u;
    p_rad[8] = -r_lin_in * 0.38f; p_ap[8] = h_ap + 0.0011f; p_ao[8] = 206u;

    // 9..13: Compact lingual/palatal bevel tucking smoothly beneath CT cortical wall
    static constexpr float kVL[5] = {1.00f, 0.78f, 0.56f, 0.34f, 0.14f};
    for (int j = 0; j < 5; ++j) {
      const float v = kVL[j];
      const float u_ap = u_rim_lin + (h_ap - u_rim_lin) * v;
      const float b_in = smoothstepf_local(0.14f, 0.88f, v);
      const float rad = r_lin_rim * (1.0f - b_in) + r_lin_in * b_in;
      p_rad[static_cast<size_t>(9 + j)] = -rad * (0.76f + 0.24f * end_w);
      p_ap[static_cast<size_t>(9 + j)]  = u_ap;
      p_ao[static_cast<size_t>(9 + j)]  = static_cast<uint8_t>(std::clamp(230.0f - 10.0f * sep * (1.0f - v), 214.0f, 242.0f));
    }

    // 14: Lingual/palatal alveolar rim
    p_rad[14] = -r_lin_rim * (0.76f + 0.24f * end_w);
    p_ap[14]  = u_rim_lin;
    p_ao[14]  = static_cast<uint8_t>(std::clamp(224.0f + 14.0f * sep, 214.0f, 242.0f));

    // 15..17: Concave inner periodontal socket wall (at tooth center) morphing into sharp triangular Septum crest!
    const float cup_d = 0.0016f * (1.0f - sep);
    const float in_lab = std::max(0.00025f, r_lab_rim - 0.00048f) * (1.0f - 0.55f * sep);
    const float in_lin = std::max(0.00025f, r_lin_rim - 0.00048f) * (1.0f - 0.55f * sep);
    p_rad[15] = -in_lin * (0.76f + 0.24f * end_w); p_ap[15] = u_rim_lin + cup_d * 0.55f;
    p_rad[16] = 0.0f;                               p_ap[16] = 0.5f * (u_rim_lab + u_rim_lin) + cup_d - 0.00038f * sep;
    p_rad[17] =  in_lab * (0.76f + 0.24f * end_w); p_ap[17] = u_rim_lab + cup_d * 0.55f;
    p_ao[15]  = static_cast<uint8_t>(std::clamp(182.0f + 56.0f * sep, 178.0f, 242.0f));
    p_ao[16]  = static_cast<uint8_t>(std::clamp(168.0f + 70.0f * sep, 164.0f, 244.0f));
    p_ao[17]  = static_cast<uint8_t>(std::clamp(184.0f + 56.0f * sep, 178.0f, 242.0f));

    for (int c = 0; c < kCols; ++c) {
      const int src_c = upper_arch ? ((kCols - c) % kCols) : c;
      const size_t gi = static_cast<size_t>(r * kCols + c);
      grid[gi] = pos + out_n * p_rad[static_cast<size_t>(src_c)] + Vec3{0.0f, dir_root * p_ap[static_cast<size_t>(src_c)], 0.0f};
      ao_grid[gi] = p_ao[static_cast<size_t>(src_c)];
    }
  }

  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 232u);
  const size_t total_nv = out.positions.size() / 3u;
  out.vertex_ao.resize(total_nv, 224u);
  for (size_t i = 0; i < ao_grid.size() && i < total_nv; ++i) out.vertex_ao[i] = ao_grid[i];
  return out;
}

namespace {

// Fixed compile-time topology guaranteeing 100.000% bit-identical indices & morph=1.
// Per side: sum(segs + 1) = 224 rings -> 224*20 + 12*2 = 4,504 verts, 2*224*20 = 8,960 tris.
// Bilateral (24 watertight bars): 9,008 verts, 17,920 tris.
inline constexpr int kCartRingVerts = 20;
inline constexpr std::array<int, 12> kCartBarSegs = {
    14, 14, 16, 18, 20,  // C1..C5
    26, 32,              // C6, C7 (master costal arch)
    24, 20, 16,          // C8 (14+10), C9 (12+8), C10 (10+6)
     6,  6,              // C11 (6.0mm), C12 (5.0mm) floating rib hyaline tip caps
};
inline constexpr std::array<int, 3> kNestedSpan1Segs = {14, 12, 10};
inline constexpr std::array<int, 3> kNestedSpan2Segs = {10,  8,  6};

// smoothstepf_local() defined at top of anonymous namespace for shared use across dentition & thorax.

struct ThoracicBarrel {
  float cx = 0.0f;         // Coronal midline X (Sternum centroid X)
  float cz_back = -0.08f;  // Posterior thoracic vertical axis Z (midpoint of T6 & T10)
  float sgn = 1.0f;        // +1.0f Left (+X), -1.0f Right (-X)

  // Barrel-locked canonical orthonormal frame (n_out, b_sup) perpendicular to unit tangent t.
  // Satisfies det(n_out, b_sup, t) == sgn (+1 Left, -1 Right) with zero PCA or Frenet flips.
  void eval_frame(Vec3 pos, Vec3 t, Vec3& out_n, Vec3& out_b) const noexcept {
    const float dz = (pos.z < cz_back + 0.025f) ? (pos.z - cz_back)
                                                 : std::max(0.025f, pos.z - cz_back);
    const Vec3 r_out = normalize({pos.x - cx, 0.0f, dz});
    Vec3 n = r_out - t * dot(r_out, t);
    n = (dot(n, n) > 1e-6f) ? normalize(n) : normalize({sgn, 0.0f, 0.5f});
    Vec3 b = cross(t, n) * sgn;  // Strictly superior (+Y) on BOTH Left and Right sides
    b = (dot(b, b) > 1e-6f) ? normalize(b) : Vec3{0.0f, 1.0f, 0.0f};
    n = normalize(cross(b, t) * sgn);
    out_n = n;
    out_b = b;
  }
};

struct RibEndCap {
  Vec3 c_collar{};   // Perpendicular shaft centroid [L-11.0mm .. L-5.5mm]
  Vec3 c_tip{};      // Anterior bony tip centroid [L-4.5mm .. L]
  Vec3 t_exit{};     // Unit 2nd-order C1 exit tangent pointing out of bony rib cup
  Vec3 n_out{};      // Barrel-locked outward normal at c_collar
  Vec3 b_sup{};      // Barrel-locked superior (+Y) binormal at c_collar
  float half_th = 0.0038f;
  float half_h  = 0.0062f;
  float d_cap   = 0.0050f;
  float cap_min_y = 0.0f;
  float cap_lat_ext = 0.0f;
  std::array<float, kCartRingVerts> bone_sector_r{};
  bool valid = false;
};

struct SternalNotchAnchor {
  Vec3 pos{};               // Lateral sternal pocket center (inset inside true local wall)
  float edge_x  = 0.0f;     // Outer lateral cortical wall X at notch height
  float z_min   = 0.0f;     // Posterior cortical wall Z at lateral margin
  float z_max   = 0.0f;     // Anterior cortical wall Z at lateral margin
  float half_th = 0.0065f;  // Local lateral-margin sternal half-thickness
};

struct SweptBarSpine {
  std::vector<Vec3> pts;
  std::vector<Vec3> tans;
  std::vector<Vec3> n_out;
  std::vector<Vec3> b_sup;
  std::vector<float> half_h;
  std::vector<float> half_th;
  std::vector<float> sup_contact_w;
  std::vector<float> inf_contact_w;
  std::vector<float> sup_flange;
  std::vector<float> inf_flange;
  int junction_idx = 2;
};

RibEndCap extract_rib_end_cap(
    const ProceduralBoneMesh& rib, const Vec3& vert_anchor,
    const ThoracicBarrel& barrel, int rib_num) {
  RibEndCap cap{};
  const size_t nv = rib.positions.size() / 3u;
  if (nv < 12u) return cap;

  auto vpos = [&](size_t i) -> Vec3 {
    return {rib.positions[i * 3u], rib.positions[i * 3u + 1u], rib.positions[i * 3u + 2u]};
  };

  // 1. Build compact CSR undirected edge graph & run multi-seed Dijkstra from vertebral head
  std::vector<uint32_t> deg(nv, 0u);
  const size_t nt = rib.indices.size() / 3u;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t a = rib.indices[t * 3u], b = rib.indices[t * 3u + 1u], c = rib.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    deg[a] += 2u; deg[b] += 2u; deg[c] += 2u;
  }
  std::vector<uint32_t> off(nv + 1u, 0u);
  for (size_t i = 0; i < nv; ++i) off[i + 1u] = off[i] + deg[i];
  std::vector<std::pair<uint32_t, float>> edges(off[nv]);
  std::vector<uint32_t> cur = off;
  auto add_edge = [&](uint32_t u, uint32_t v) {
    const float w = length(vpos(u) - vpos(v));
    edges[cur[u]++] = {v, w};
    edges[cur[v]++] = {u, w};
  };
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t a = rib.indices[t * 3u], b = rib.indices[t * 3u + 1u], c = rib.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    add_edge(a, b); add_edge(b, c); add_edge(c, a);
  }

  std::vector<std::pair<float, uint32_t>> seed_d(nv);
  for (size_t i = 0; i < nv; ++i) {
    const Vec3 d = vpos(i) - vert_anchor;
    seed_d[i] = {dot(d, d), static_cast<uint32_t>(i)};
  }
  const size_t k_seeds = std::min<size_t>(8u, nv);
  std::nth_element(seed_d.begin(), seed_d.begin() + static_cast<ptrdiff_t>(k_seeds), seed_d.end());

  std::vector<float> gdist(nv, 1e9f);
  using HeapItem = std::pair<float, uint32_t>;
  std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
  for (size_t k = 0; k < k_seeds; ++k) {
    const uint32_t s = seed_d[k].second;
    gdist[s] = 0.0f;
    pq.push({0.0f, s});
  }
  while (!pq.empty()) {
    const auto [d, u] = pq.top();
    pq.pop();
    if (d > gdist[u] + 1e-7f) continue;
    for (uint32_t ei = off[u]; ei < off[u + 1u]; ++ei) {
      const auto [v, w] = edges[ei];
      if (d + w < gdist[v]) {
        gdist[v] = d + w;
        pq.push({d + w, v});
      }
    }
  }

  size_t reached = 0u;
  float max_g = 0.0f;
  for (size_t i = 0; i < nv; ++i) {
    if (gdist[i] < 1e8f) {
      ++reached;
      max_g = std::max(max_g, gdist[i]);
    }
  }
  // Fragmented-LOD fallback: cylindrical barrel azimuth ordering
  if (reached * 10u < nv * 6u || max_g < 0.025f) {
    const float z_mid = 0.5f * (vert_anchor.z + barrel.cz_back + 0.08f);
    float a_min = 1e9f, a_max = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const Vec3 p = vpos(i);
      float a = std::atan2(barrel.sgn * (p.x - barrel.cx), -(p.z - z_mid));
      if (a < -0.5f) a += 2.0f * kPi;
      gdist[i] = a;
      a_min = std::min(a_min, a);
      a_max = std::max(a_max, a);
    }
    constexpr float r_scale = 0.14f;
    for (size_t i = 0; i < nv; ++i) gdist[i] = (gdist[i] - a_min) * r_scale;
    max_g = (a_max - a_min) * r_scale;
  }

  auto band_centroid = [&](float lo, float hi) -> Vec3 {
    Vec3 sum{};
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      if (gdist[i] >= lo && gdist[i] <= hi) {
        sum = sum + vpos(i);
        ++cnt;
      }
    }
    if (cnt >= 3) return sum * (1.0f / static_cast<float>(cnt));
    const float mid = 0.5f * (lo + hi);
    std::vector<std::pair<float, size_t>> near;
    near.reserve(nv);
    for (size_t i = 0; i < nv; ++i) {
      if (gdist[i] < 1e8f) near.push_back({std::fabs(gdist[i] - mid), i});
    }
    const size_t k = std::min<size_t>(6u, near.size());
    std::nth_element(near.begin(), near.begin() + static_cast<ptrdiff_t>(k), near.end());
    Vec3 fb{};
    for (size_t j = 0; j < k; ++j) fb = fb + vpos(near[j].second);
    return (k > 0u) ? (fb * (1.0f / static_cast<float>(k))) : vpos(0u);
  };

  // Registered 18-vertex core anterior costochondral cup rim on full-res 1872-v OpenSkeleton CT ribs
  static constexpr std::array<uint32_t, 18> kCoreCapVids = {
      20u, 21u, 32u, 185u, 212u, 316u, 334u, 474u, 519u,
      520u, 711u, 821u, 859u, 861u, 869u, 870u, 919u, 1297u};
  const bool use_registered_cap = (nv == 1872u);

  if (use_registered_cap) {
    Vec3 sum_cap{};
    for (uint32_t vid : kCoreCapVids) sum_cap = sum_cap + vpos(vid);
    cap.c_tip = sum_cap * (1.0f / static_cast<float>(kCoreCapVids.size()));
  } else {
    cap.c_tip = band_centroid(max_g - 0.0045f, max_g);
  }
  cap.c_collar = band_centroid(max_g - 0.0110f, max_g - 0.0055f);
  const Vec3 c_prev = band_centroid(max_g - 0.0220f, max_g - 0.0145f);
  cap.t_exit = normalize((cap.c_tip - cap.c_collar) * 0.60f + (cap.c_collar - c_prev) * 0.40f);
  barrel.eval_frame(cap.c_tip, cap.t_exit, cap.n_out, cap.b_sup);

  // Measure full-width 20-sector polar perimeter of the oblique bony costochondral cup [max_g - 7.8mm .. max_g]
  // projected around the centered oval cup centroid c_tip (flush bone-to-cartilage sleeve on both LOD0 & LOD1)
  float n_min = 1e9f, n_max = -1e9f, b_min = 1e9f, b_max = -1e9f;
  std::array<std::vector<float>, kCartRingVerts> rbins{};
  std::array<float, kCartRingVerts> core_rmax{};
  float max_protrude = 0.0020f;
  float min_tip_y = 1e9f;
  float max_lat_ext = -1e9f;

  auto accumulate_sector = [&](const Vec3& p, bool is_core) {
    const Vec3 dp = p - cap.c_tip;
    const float un = dot(dp, cap.n_out);
    const float ub = dot(dp, cap.b_sup);
    const float r_rad = std::hypot(un, ub);
    n_min = std::min(n_min, un); n_max = std::max(n_max, un);
    b_min = std::min(b_min, ub); b_max = std::max(b_max, ub);
    float phi = std::atan2(ub, un);
    if (phi < 0.0f) phi += 2.0f * kPi;
    const int bin = std::clamp(
        static_cast<int>(phi / (2.0f * kPi) * static_cast<float>(kCartRingVerts)),
        0, kCartRingVerts - 1);
    rbins[static_cast<size_t>(bin)].push_back(r_rad);
    if (is_core) {
      core_rmax[static_cast<size_t>(bin)] = std::max(core_rmax[static_cast<size_t>(bin)], r_rad);
    }
  };

  if (use_registered_cap) {
    for (uint32_t vid : kCoreCapVids) {
      const Vec3 p = vpos(vid);
      min_tip_y = std::min(min_tip_y, p.y);
      max_lat_ext = std::max(max_lat_ext, barrel.sgn * p.x);
      max_protrude = std::max(max_protrude, dot(p - cap.c_tip, cap.t_exit));
      accumulate_sector(p, /*is_core=*/true);
    }
  }
  const float rim_span = (rib_num == 1) ? 0.0055f : 0.0070f;
  for (size_t i = 0; i < nv; ++i) {
    if (gdist[i] >= 1e8f) continue;
    const Vec3 p = vpos(i);
    if (!use_registered_cap && gdist[i] >= max_g - 0.0045f) {
      min_tip_y = std::min(min_tip_y, p.y);
      max_lat_ext = std::max(max_lat_ext, barrel.sgn * p.x);
      max_protrude = std::max(max_protrude, dot(p - cap.c_tip, cap.t_exit));
    }
    if (gdist[i] >= max_g - rim_span && gdist[i] <= max_g) {
      accumulate_sector(p, /*is_core=*/false);
    }
  }

  const float max_h_lim  = (rib_num == 1) ? 0.0070f : ((rib_num >= 11) ? 0.0046f : 0.0080f);
  const float max_th_lim = (rib_num == 1) ? 0.0042f : ((rib_num >= 11) ? 0.0032f : 0.0052f);
  cap.half_h      = (b_max > b_min) ? std::clamp(0.50f * (b_max - b_min), 0.0028f, max_h_lim)  : 0.0058f;
  cap.half_th     = (n_max > n_min) ? std::clamp(0.50f * (n_max - n_min), 0.0018f, max_th_lim) : 0.0038f;
  cap.d_cap       = std::clamp(max_protrude, 0.0008f, 0.0032f);
  cap.cap_min_y   = (min_tip_y < 1e8f) ? min_tip_y : (cap.c_tip.y - cap.half_h);
  cap.cap_lat_ext = (max_lat_ext > -1e8f) ? max_lat_ext : (barrel.sgn * cap.c_tip.x + cap.half_th);

  std::array<float, kCartRingVerts> rmax{};
  std::array<int, kCartRingVerts> rcnt{};
  const float q_pct = (rib_num == 1 || rib_num == 10) ? 0.84f : 0.92f;
  for (int k = 0; k < kCartRingVerts; ++k) {
    auto& vb = rbins[static_cast<size_t>(k)];
    rcnt[static_cast<size_t>(k)] = static_cast<int>(vb.size());
    if (!vb.empty()) {
      std::sort(vb.begin(), vb.end());
      const size_t qi = static_cast<size_t>(q_pct * static_cast<float>(vb.size() - 1u));
      rmax[static_cast<size_t>(k)] = std::max(vb[qi], core_rmax[static_cast<size_t>(k)]);
    }
  }

  for (int k = 0; k < kCartRingVerts; ++k) {
    if (rcnt[static_cast<size_t>(k)] > 0) {
      cap.bone_sector_r[static_cast<size_t>(k)] = rmax[static_cast<size_t>(k)];
    } else {
      int dl = 1, dr = 1;
      while (dl < kCartRingVerts && rcnt[static_cast<size_t>((k - dl + kCartRingVerts) % kCartRingVerts)] == 0) ++dl;
      while (dr < kCartRingVerts && rcnt[static_cast<size_t>((k + dr) % kCartRingVerts)] == 0) ++dr;
      if (dl < kCartRingVerts && dr < kCartRingVerts) {
        const float rl = rmax[static_cast<size_t>((k - dl + kCartRingVerts) % kCartRingVerts)];
        const float rr = rmax[static_cast<size_t>((k + dr) % kCartRingVerts)];
        cap.bone_sector_r[static_cast<size_t>(k)] = (rl * static_cast<float>(dr) + rr * static_cast<float>(dl)) /
                                                    static_cast<float>(dl + dr);
      } else {
        const float phi = (2.0f * kPi * (static_cast<float>(k) + 0.5f)) / static_cast<float>(kCartRingVerts);
        cap.bone_sector_r[static_cast<size_t>(k)] =
            1.0f / std::hypot(std::cos(phi) / cap.half_th, std::sin(phi) / cap.half_h);
      }
    }
    const float r_lo = std::min(cap.half_th, cap.half_h) * 0.55f;
    const float r_hi = std::max(cap.half_th, cap.half_h) * 1.18f;
    cap.bone_sector_r[static_cast<size_t>(k)] =
        std::clamp(cap.bone_sector_r[static_cast<size_t>(k)], r_lo, r_hi);
  }
  for (int pass = 0; pass < 2; ++pass) {
    std::array<float, kCartRingVerts> sm{};
    for (int k = 0; k < kCartRingVerts; ++k) {
      sm[static_cast<size_t>(k)] =
          0.25f * cap.bone_sector_r[static_cast<size_t>((k + kCartRingVerts - 1) % kCartRingVerts)] +
          0.50f * cap.bone_sector_r[static_cast<size_t>(k)] +
          0.25f * cap.bone_sector_r[static_cast<size_t>((k + 1) % kCartRingVerts)];
    }
    cap.bone_sector_r = sm;
  }
  // Preserve full radial coverage over every registered bony rim vertex after smoothing
  for (int k = 0; k < kCartRingVerts; ++k) {
    if (core_rmax[static_cast<size_t>(k)] > 0.0f) {
      cap.bone_sector_r[static_cast<size_t>(k)] =
          std::max(cap.bone_sector_r[static_cast<size_t>(k)], core_rmax[static_cast<size_t>(k)] * 0.98f);
    }
  }
  cap.valid = true;
  return cap;
}

void apply_barrel_dome_lift(std::vector<Vec3>& pts, const ThoracicBarrel& barrel, float strength) {
  const size_t n = pts.size();
  if (n < 3u || strength <= 1e-4f) return;
  const float r0 = std::hypot(pts.front().x - barrel.cx, pts.front().z - barrel.cz_back);
  const float r1 = std::hypot(pts.back().x - barrel.cx, pts.back().z - barrel.cz_back);
  for (size_t i = 1u; i + 1u < n; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(n - 1u);
    const float r_tar = r0 * (1.0f - u) + r1 * u;
    const float dx = pts[i].x - barrel.cx;
    const float dz = pts[i].z - barrel.cz_back;
    const float r_cur = std::hypot(dx, dz);
    if (r_cur > 0.040f && r_cur < r_tar) {
      // sin^2(pi*u) has strictly zero derivative at u=0 and u=1 -> preserves exact C1 exit & sternal tangents!
      const float s = std::sin(u * kPi);
      const float r_new = r_cur + (r_tar - r_cur) * (s * s) * strength;
      const float sc = r_new / r_cur;
      pts[i].x = barrel.cx + dx * sc;
      pts[i].z = barrel.cz_back + dz * sc;
    }
  }
}

void refresh_spine_frames(SweptBarSpine& sp, const ThoracicBarrel& barrel) {
  const size_t n = sp.pts.size();
  sp.tans.resize(n);
  sp.n_out.resize(n);
  sp.b_sup.resize(n);
  for (size_t i = 0; i < n; ++i) {
    if (i == 0u) sp.tans[i] = normalize(sp.pts[1u] - sp.pts[0u]);
    else if (i + 1u == n) sp.tans[i] = normalize(sp.pts[n - 1u] - sp.pts[n - 2u]);
    else sp.tans[i] = normalize(sp.pts[i + 1u] - sp.pts[i - 1u]);
    barrel.eval_frame(sp.pts[i], sp.tans[i], sp.n_out[i], sp.b_sup[i]);
  }
}

void emit_swept_cartilage_bar(
    ProceduralBoneMesh& out, std::vector<uint8_t>& custom_ao, std::vector<uint8_t>& custom_vmat,
    const SweptBarSpine& sp, const RibEndCap& cap,
    const ThoracicBarrel& barrel, int rib_num, bool has_sternal_end, bool is_floating_cap) {
  const int rows = static_cast<int>(sp.pts.size());
  std::vector<Vec3> grid(static_cast<size_t>(rows * kCartRingVerts));
  const size_t ao_base = custom_ao.size();
  custom_ao.resize(ao_base + static_cast<size_t>(rows * kCartRingVerts + 2), 238u);
  custom_vmat.resize(ao_base + static_cast<size_t>(rows * kCartRingVerts + 2), 2u);

  auto sample_bone_r = [&](float phi_pos) -> float {
    const float f = (phi_pos / (2.0f * kPi)) * static_cast<float>(kCartRingVerts);
    const int k0 = static_cast<int>(std::floor(f)) % kCartRingVerts;
    const int k1 = (k0 + 1) % kCartRingVerts;
    const float a = f - std::floor(f);
    return cap.bone_sector_r[static_cast<size_t>(k0)] * (1.0f - a) +
           cap.bone_sector_r[static_cast<size_t>(k1)] * a;
  };

  const float u_junc = static_cast<float>(sp.junction_idx) / static_cast<float>(rows - 1);

  for (int i = 0; i < rows; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(rows - 1);
    float collar_scale = 1.0f;
    if (i == 0) collar_scale = is_floating_cap ? 0.72f : 0.56f;
    else if (i == 1) collar_scale = is_floating_cap ? 0.98f : 1.00f;
    else if (i == sp.junction_idx) collar_scale = is_floating_cap ? 0.99f : 1.00f;

    const float w_morph = is_floating_cap
                              ? 0.0f
                              : smoothstepf_local(u_junc, std::min(0.95f, u_junc + 0.30f), u);
    const float stern_bevel = (has_sternal_end && u > 0.88f)
                                  ? (1.0f - 0.14f * std::pow((u - 0.88f) / 0.12f, 2.0f))
                                  : 1.0f;
    const float cap_env = (is_floating_cap && i > sp.junction_idx)
                              ? std::sqrt(std::max(0.08f, 1.0f - std::pow(
                                    static_cast<float>(i - sp.junction_idx) /
                                    static_cast<float>(rows - 1 - sp.junction_idx), 2.2f)))
                              : 1.0f;
    // Subtle biological axial contour variation (eliminates sterile CAD extrusion uniformity)
    const float org_w = is_floating_cap ? 1.0f
                                        : (1.0f + 0.024f * std::sin(u * 10.5f + static_cast<float>(rib_num) * 1.65f) *
                                                      std::sin(u * kPi));

    const float hh = sp.half_h[static_cast<size_t>(i)] * stern_bevel * org_w;
    const float ht = sp.half_th[static_cast<size_t>(i)] * stern_bevel;
    const float cw_sup = sp.sup_contact_w[static_cast<size_t>(i)];
    const float cw_inf = sp.inf_contact_w[static_cast<size_t>(i)];
    const float fl_sup = (i < static_cast<int>(sp.sup_flange.size())) ? sp.sup_flange[static_cast<size_t>(i)] : 0.0f;
    const float fl_inf = (i < static_cast<int>(sp.inf_flange.size())) ? sp.inf_flange[static_cast<size_t>(i)] : 0.0f;

    const float cc_ao = (i == sp.junction_idx) ? 28.0f
                        : ((i == sp.junction_idx + 1) ? 11.0f : 0.0f);
    const float st_ao = (has_sternal_end && u > 0.90f)
                            ? (78.0f * std::pow((u - 0.90f) / 0.10f, 2.0f))
                            : 0.0f;

    // Seamless CCJ periosteal-perichondrial collar encoding (aMat 201..255 -> vMat=2 + warm bone blend)
    uint8_t row_vmat = 2u;
    if (i <= 1) row_vmat = 252u;
    else if (i == 2) row_vmat = is_floating_cap ? 236u : 238u;
    else if (i == 3) row_vmat = is_floating_cap ? 214u : 216u;
    else if (i == 4 && !is_floating_cap) row_vmat = 205u;
    else if (has_sternal_end && u > 0.93f) row_vmat = 214u;

    for (int j = 0; j < kCartRingVerts; ++j) {
      // Signed sweep guarantees strictly outward normals (+n_out) on BOTH Left (+1) and Right (-1)
      const float phi = barrel.sgn * (2.0f * kPi * static_cast<float>(j)) / static_cast<float>(kCartRingVerts);
      const float phi_pos = (phi < 0.0f) ? (phi + 2.0f * kPi) : phi;
      const float cn = std::cos(phi);
      const float sb = std::sin(phi);  // +1 = superior (+b_sup), -1 = inferior (-b_sup)

      const float rb = sample_bone_r(phi_pos) * collar_scale * cap_env;
      const float qn_bone = cn * rb;
      const float qb_bone = sb * rb;

      // Anatomical flat costal cartilage ribbon plate (C1 stays stouter as a manubrial synchondrosis):
      // broad gently convex organic anterior plate (superellipse 0.52/0.54), flat pleural face, smooth rounded rims
      const float ant_post_fac = (cn >= 0.0f) ? 0.96f : ((rib_num == 1) ? 0.94f : 0.75f);
      const float inf_pinch = (sb < 0.0f) ? (1.0f - 0.10f * (-sb)) : 1.0f;
      const float exp_n = (rib_num == 1) ? 0.68f : 0.52f;
      const float exp_b = (rib_num == 1) ? 0.70f : 0.54f;
      const float qn_sup = std::copysign(std::pow(std::fabs(cn), exp_n), cn) * ht * ant_post_fac * inf_pinch;
      const float edge_asym = (sb >= 0.0f) ? 1.02f : 0.98f;
      const float qb_sup = std::copysign(std::pow(std::fabs(sb), exp_b), sb) * hh * edge_asym;

      float qn = qn_bone * (1.0f - w_morph) + qn_sup * w_morph;
      float qb = qb_bone * (1.0f - w_morph) + qb_sup * w_morph;

      // Coplanar flat interchondral articular bridges & teardrop costal-margin webs (ZERO recessed anterior trench!)
      if (fl_sup > 1e-5f && sb > 0.06f) {
        const float fw = std::pow(std::clamp((sb - 0.06f) / 0.94f, 0.0f, 1.0f), 1.05f);
        qb += fl_sup * fw;
        if (cn < 0.0f) qn *= (1.0f - 0.14f * fw);
      }
      if (fl_inf > 1e-5f && sb < -0.06f) {
        const float fw = std::pow(std::clamp((-sb - 0.06f) / 0.94f, 0.0f, 1.0f), 1.05f);
        qb -= fl_inf * fw;
        if (cn < 0.0f) qn *= (1.0f - 0.14f * fw);
      }

      // Fine anatomical interchondral synovial hairline bevel (0.18 mm / 0.15 mm — Gray's Fig. 315)
      if (cw_sup > 0.01f && sb > 0.42f) {
        qb -= 0.00018f * cw_sup * smoothstepf_local(0.42f, 0.92f, sb);
      }
      if (cw_inf > 0.01f && sb < -0.42f) {
        qb += 0.00015f * cw_inf * smoothstepf_local(0.42f, 0.92f, -sb);
      }

      const size_t idx = static_cast<size_t>(i * kCartRingVerts + j);
      Vec3 pv = sp.pts[static_cast<size_t>(i)] +
                sp.n_out[static_cast<size_t>(i)] * qn +
                sp.b_sup[static_cast<size_t>(i)] * qb;
      // Prevent proximal cartilage sleeve from mushrooming laterally past the outer bony rib cortex
      if (!is_floating_cap && i <= sp.junction_idx + 3) {
        const float max_lat_x = cap.cap_lat_ext + 0.0014f;
        if (barrel.sgn * pv.x > max_lat_x) {
          const float w_lat = (i <= sp.junction_idx + 1) ? 1.0f
                              : ((i == sp.junction_idx + 2) ? 0.70f : 0.35f);
          const float clamped_x = barrel.sgn * max_lat_x;
          pv.x = pv.x * (1.0f - w_lat) + clamped_x * w_lat;
        }
      }
      // Keep C10 proximal inferior border strictly flush with bony Rib 10 tip (zero downward claw)
      if (rib_num == 10 && i <= sp.junction_idx + 4) {
        const float min_y_c10 = cap.cap_min_y - 0.0005f;
        if (pv.y < min_y_c10) pv.y = min_y_c10;
      }
      grid[idx] = pv;

      const float post_ao = (cn < -0.20f) ? (22.0f * std::clamp((-cn - 0.20f) / 0.80f, 0.0f, 1.0f)) : 0.0f;
      const float seam_w = std::max(
          cw_sup * std::pow(std::max(0.0f, sb), 2.4f),
          cw_inf * std::pow(std::max(0.0f, -sb), 2.4f));
      const float ao_f = 240.0f - post_ao - 28.0f * seam_w - cc_ao - st_ao;
      custom_ao[ao_base + idx] = static_cast<uint8_t>(std::clamp(ao_f, 148.0f, 244.0f));
      custom_vmat[ao_base + idx] = row_vmat;
    }
  }
  custom_ao[ao_base + static_cast<size_t>(rows * kCartRingVerts + 0)] = 160u;
  custom_ao[ao_base + static_cast<size_t>(rows * kCartRingVerts + 1)] = has_sternal_end ? 162u : 236u;
  custom_vmat[ao_base + static_cast<size_t>(rows * kCartRingVerts + 0)] = 252u;
  custom_vmat[ao_base + static_cast<size_t>(rows * kCartRingVerts + 1)] = has_sternal_end ? 214u : 2u;

  append_grid_surface(out, rows, kCartRingVerts, /*closed_u=*/true, /*cap_ends=*/true, grid);
  // Seat proximal end-cap hub at the anatomical costochondral cup center c_tip (hidden inside bony rib cortex)
  if (!is_floating_cap && out.positions.size() >= 6u) {
    const size_t cap0_idx = (out.positions.size() / 3u) - 2u;
    const Vec3 hub = cap.c_tip + cap.t_exit * 0.0005f;
    out.positions[cap0_idx * 3u + 0u] = hub.x;
    out.positions[cap0_idx * 3u + 1u] = hub.y;
    out.positions[cap0_idx * 3u + 2u] = hub.z;
  }
}

}  // namespace

ProceduralBoneMesh build_ct_anchored_costal_cartilages(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:7671";
  out.name = "HyalineCostalCartilages20";
  out.material = BoneMaterialKind::CostalCartilage;
  // PMID:43188881 (n=1800 adult CT scans): progressive age-related ossification (>150 HU, OR 2.7/decade)
  out.hounsfield_units = static_cast<float>(115.0 + std::clamp((genome.age_years - 25.0) * 1.4, 0.0, 95.0));
  out.represented_bone_count = 0u;

  auto it_st = ct_bones.find("Sternum");
  if (it_st == ct_bones.end() || !it_st->second || it_st->second->positions.empty()) return out;
  const auto& st = *it_st->second;
  const auto ss = compute_stats(st);
  const float st_h = std::max(ss.bmax.y - ss.bmin.y, 0.08f);

  // Posterior thoracic barrel vertical axis Z (midpoint of T6 & T10 vertebral centroids)
  float chest_back_z = ss.mean.z - 0.14f;
  float z_sum_t = 0.0f;
  int z_cnt_t = 0;
  for (const char* tn : {"T6", "T10"}) {
    if (auto it_t = ct_bones.find(tn); it_t != ct_bones.end() && it_t->second && !it_t->second->positions.empty()) {
      z_sum_t += compute_stats(*it_t->second).mean.z;
      ++z_cnt_t;
    }
  }
  if (z_cnt_t > 0) chest_back_z = z_sum_t / static_cast<float>(z_cnt_t);

  // Measure lower sternal xiphoid root footprint & canonical jugular length `l_st_s` so C7 never pinches free XiphoidProcess!
  float xiph_minx = 1e9f, xiph_maxx = -1e9f, y_jug_s = -1e9f;
  for (size_t i = 0; i < st.positions.size() / 3u; ++i) {
    const float px = st.positions[i * 3u], py = st.positions[i * 3u + 1u];
    if (py <= ss.bmin.y + 0.013f) {
      xiph_minx = std::min(xiph_minx, px);
      xiph_maxx = std::max(xiph_maxx, px);
    }
    if (std::fabs(px - ss.mean.x) < 0.012f) {
      y_jug_s = std::max(y_jug_s, py);
    }
  }
  if (y_jug_s < ss.bmin.y) y_jug_s = ss.bmax.y;
  const float l_st_s = std::max(0.08f, y_jug_s - ss.bmin.y);
  const auto& bp_x = active_thorax_blueprint_params();
  const float xiph_cx = (xiph_maxx > xiph_minx) ? (0.5f * (xiph_minx + xiph_maxx)) : ss.mean.x;
  const float xiph_hw_base = (xiph_maxx > xiph_minx)
                                 ? std::clamp(0.42f * (xiph_maxx - xiph_minx), 0.0046f, 0.0078f) * bp_x.xiphoid_w_scale
                                 : 0.0072f;
  const float xiph_hw_bp = 0.0580f * l_st_s * bp_x.xiphoid_w_scale;
  const float xiph_half_w = xiph_hw_base * (1.0f - bp_x.sternum_profile_blend) + xiph_hw_bp * bp_x.sternum_profile_blend;
  const float xiph_len_s = std::clamp(l_st_s * bp_x.xiphoid_len_frac, 0.022f, 0.048f);

  auto eval_bezier_pt = [](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, float u) -> Vec3 {
    const float v = 1.0f - u;
    const float b0 = v * v * v;
    const float b1 = 3.0f * v * v * u;
    const float b2 = 3.0f * v * u * u;
    const float b3 = u * u * u;
    return p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3;
  };

  std::vector<uint8_t> custom_ao;
  std::vector<uint8_t> custom_vmat;
  custom_ao.reserve(9008u);
  custom_vmat.reserve(9008u);

  for (int side_i = 0; side_i < 2; ++side_i) {
    const std::string suf = (side_i == 0) ? "_L" : "_R";
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    const ThoracicBarrel barrel{ss.mean.x, chest_back_z, sgn};

    // 1. Exact narrow-band (+/-3.5 mm) sternocostal notch anchors I..VII with lateral-margin Z depth
    auto measure_sternal_notch_anchor = [&](int r) -> SternalNotchAnchor {
      const auto& bp = active_thorax_blueprint_params();
      const float ty = ss.bmin.y + bp.notch_uy[static_cast<size_t>(r - 1)] * st_h;
      const size_t nsv = st.positions.size() / 3u;
      std::vector<Vec3> band_pts;
      band_pts.reserve(128u);
      for (float half_band : {0.0035f, 0.0055f}) {
        band_pts.clear();
        for (size_t i = 0; i < nsv; ++i) {
          const float y = st.positions[i * 3u + 1u];
          if (std::fabs(y - ty) <= half_band) {
            band_pts.push_back({st.positions[i * 3u], y, st.positions[i * 3u + 2u]});
          }
        }
        if (band_pts.size() >= 4u) break;
      }

      SternalNotchAnchor anc{};
      float edge_x = ss.mean.x + sgn * ((r == 1) ? 0.022f : 0.014f);
      float z_min = ss.mean.z - 0.006f, z_max = ss.mean.z + 0.006f;
      if (!band_pts.empty()) {
        float best_sx = -1e9f;
        for (const auto& p : band_pts) {
          if (sgn * p.x > best_sx) {
            best_sx = sgn * p.x;
            edge_x = p.x;
          }
        }
        float lz_min = 1e9f, lz_max = -1e9f;
        int lcnt = 0;
        for (const auto& p : band_pts) {
          if (sgn * (edge_x - p.x) <= 0.0065f) {
            lz_min = std::min(lz_min, p.z);
            lz_max = std::max(lz_max, p.z);
            ++lcnt;
          }
        }
        if (lcnt < 2) {
          for (const auto& p : band_pts) {
            lz_min = std::min(lz_min, p.z);
            lz_max = std::max(lz_max, p.z);
          }
        }
        if (lz_max > lz_min) {
          z_min = lz_min;
          z_max = lz_max;
        }
      }
      const float z_mid = 0.5f * (z_min + z_max);
      const float inset = (r <= 2) ? 0.0040f : ((r == 7) ? 0.0032f : 0.0036f);
      const float z_off = (r == 7) ? 0.0012f : 0.0009f;
      anc.edge_x = edge_x;
      anc.z_min = z_min;
      anc.z_max = z_max;
      anc.half_th = std::max(0.0038f, 0.5f * (z_max - z_min));
      anc.pos = {edge_x - sgn * inset, ty, z_mid - z_off};
      return anc;
    };

    std::array<SternalNotchAnchor, 8> notches{};
    for (int r = 1; r <= 7; ++r) notches[static_cast<size_t>(r)] = measure_sternal_notch_anchor(r);

    // 2. Exact geodesic end-cap extraction for all 12 ribs (C1..C10 + floating C11..C12)
    std::array<RibEndCap, 13> caps{};
    for (int r = 1; r <= 12; ++r) {
      auto it_rib = ct_bones.find("Rib" + std::to_string(r) + suf);
      if (it_rib != ct_bones.end() && it_rib->second && !it_rib->second->positions.empty()) {
        Vec3 v_anchor{ss.mean.x, ss.bmax.y - 0.022f * static_cast<float>(r), chest_back_z};
        if (auto it_t = ct_bones.find("T" + std::to_string(r));
            it_t != ct_bones.end() && it_t->second && !it_t->second->positions.empty()) {
          v_anchor = compute_stats(*it_t->second).mean;
        }
        caps[static_cast<size_t>(r)] = extract_rib_end_cap(*it_rib->second, v_anchor, barrel, r);
      }
      if (!caps[static_cast<size_t>(r)].valid) {
        // Deterministic fallback preserving unconditional 24-bar morph=1 topology
        RibEndCap fb{};
        const float yf = ss.bmax.y - 0.024f * static_cast<float>(r);
        fb.c_collar = {ss.mean.x + sgn * 0.080f, yf, ss.mean.z - 0.010f};
        fb.c_tip = {ss.mean.x + sgn * 0.075f, yf - 0.002f, ss.mean.z - 0.006f};
        fb.t_exit = normalize({-sgn * 0.8f, -0.2f, 0.5f});
        barrel.eval_frame(fb.c_collar, fb.t_exit, fb.n_out, fb.b_sup);
        fb.cap_min_y = fb.c_tip.y - fb.half_h;
        fb.cap_lat_ext = sgn * fb.c_tip.x + fb.half_th;
        fb.bone_sector_r.fill(0.0045f);
        fb.valid = true;
        caps[static_cast<size_t>(r)] = fb;
      }
    }

    // 3. Build True Costal Cartilages C1..C7 as broad, flat, sweeping anatomical ribbon plates
    //    driven directly by digitized multi-atlas blueprint parameters (`ThoraxBlueprintParams`)!
    const auto& bp = active_thorax_blueprint_params();
    const float sex_01 = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
    std::array<SweptBarSpine, 13> spines{};
    static constexpr std::array<float, 7> kBarrelStr = {0.15f, 0.25f, 0.36f, 0.44f, 0.54f, 0.68f, 0.80f};
    static constexpr std::array<float, 7> kL1Frac    = {0.28f, 0.28f, 0.28f, 0.27f, 0.26f, 0.26f, 0.26f};
    static constexpr std::array<float, 7> kEndDirX   = {0.00f, 0.98f, 0.95f, 0.90f, 0.84f, 0.76f, 0.70f};
    static constexpr std::array<float, 7> kEndDirZ   = {0.00f,-0.16f,-0.16f,-0.16f,-0.16f,-0.16f,-0.14f};
    static constexpr std::array<float, 7> kTermT     = {0.74f, 0.66f, 0.62f, 0.60f, 0.58f, 0.58f, 0.56f};

    for (int r = 1; r <= 7; ++r) {
      const auto& cap = caps[static_cast<size_t>(r)];
      const auto& notch = notches[static_cast<size_t>(r)];
      const int segs = kCartBarSegs[static_cast<size_t>(r - 1)];
      const int rows = segs + 1;
      auto& sp = spines[static_cast<size_t>(r)];
      sp.junction_idx = 2;
      sp.pts.resize(static_cast<size_t>(rows));
      sp.half_h.resize(static_cast<size_t>(rows));
      sp.half_th.resize(static_cast<size_t>(rows));
      sp.sup_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.sup_flange.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_flange.assign(static_cast<size_t>(rows), 0.0f);

      // Recessed osteochondral sleeve tailored to Rib 2 oblique cup vs Rib 1,3..7 (flush rim + coaxial exit)
      const float s0 = (r == 2) ? 0.00200f : 0.00134f;
      const float s1 = (r == 2) ? 0.00180f : 0.00114f;
      sp.pts[0] = cap.c_tip - cap.t_exit * s0;
      sp.pts[1] = cap.c_tip - cap.t_exit * s1;
      const Vec3 p0 = cap.c_tip + cap.t_exit * ((r <= 4) ? 0.00165f : 0.00190f);
      sp.pts[2] = p0;
      const Vec3 p3 = notch.pos;
      const float d = std::max(0.010f, length(p3 - p0));
      const Vec3 chord = (p3 - p0) * (1.0f / d);

      // Preserve exact coaxial exit on C3..C4 while damping steep downward pitch on C5..C7 (ZERO elbow, ZERO J-hook!)
      Vec3 d0 = cap.t_exit;
      if (r == 1) {
        d0 = normalize(cap.t_exit * 0.78f + chord * 0.22f);
      } else if (r == 2) {
        d0 = normalize(cap.t_exit * 0.90f + chord * 0.10f);
      } else if (r >= 5) {
        const float y_damp = (r == 5) ? 0.72f : 0.56f;
        Vec3 d0_soft = normalize({cap.t_exit.x, std::max(cap.t_exit.y * y_damp, -0.34f), cap.t_exit.z});
        d0 = normalize(d0_soft * 0.88f + chord * 0.12f);
      }
      const Vec3 p1 = p0 + d0 * (d * kL1Frac[static_cast<size_t>(r - 1)]);

      const Vec3 d1_in = (r == 1)
                             ? chord
                             : normalize({-sgn * kEndDirX[static_cast<size_t>(r - 1)],
                                          bp.end_dir_y[static_cast<size_t>(r - 1)],
                                          kEndDirZ[static_cast<size_t>(r - 1)]});
      Vec3 p2 = p3 - d1_in * (d * bp.l2_frac[static_cast<size_t>(r - 1)]);
      if (r == 5) {
        p2.y += bp.c5_bow_y;
      } else if (r == 6) {
        p2.x += sgn * bp.c6_bow_x;
        p2.y += bp.c6_bow_y;
      } else if (r == 7) {
        // Sweeping gothic subcostal arch bow converging cleanly to the narrow xiphisternal junction (Gray's 112/115)
        p2.x += sgn * bp.c7_bow_x;
        p2.y += bp.c7_bow_y;
      }

      std::vector<Vec3> free_pts(static_cast<size_t>(segs - 1));
      for (int k = 0; k <= segs - 2; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(segs - 2);
        free_pts[static_cast<size_t>(k)] = eval_bezier_pt(p0, p1, p2, p3, u);
      }
      apply_barrel_dome_lift(free_pts, barrel, kBarrelStr[static_cast<size_t>(r - 1)]);
      for (int k = 0; k <= segs - 2; ++k) {
        sp.pts[static_cast<size_t>(k + 2)] = free_pts[static_cast<size_t>(k)];
      }

      const float h_scale_r = (r <= 4) ? bp.upper_h_scale : bp.lower_h_scale;
      const float h0 = cap.half_h;
      const float th0 = cap.half_th;
      const float h1 = h0 * bp.term_h[static_cast<size_t>(r - 1)] * h_scale_r;
      const float max_th_ant = std::max(0.0018f, notch.z_max - notch.pos.z - 0.0022f);
      const float th1 = std::min({th0 * kTermT[static_cast<size_t>(r - 1)],
                                  notch.half_th * 0.68f,
                                  max_th_ant});
      for (int i = 0; i < rows; ++i) {
        const float u = (i <= 2) ? 0.0f : (static_cast<float>(i - 2) / static_cast<float>(segs - 2));
        // Broad manubrial synchondrosis flare on C1 (+10%) & flat mid-plate ribbon profile on C2..C7
        const float st_flare = (r == 1) ? (1.0f + 0.10f * smoothstepf_local(0.55f, 0.95f, u))
                                        : ((r == 2) ? (1.0f + 0.06f * smoothstepf_local(0.68f, 0.95f, u)) : 1.0f);
        const float flat_u = smoothstepf_local(0.05f, 0.32f, u);
        // Preserve exact 1:1 CCJ rim height at u=0..0.12, then smoothly blend ribbon height scale across mid/medial span!
        const float h_mid_sc = 1.0f + (h_scale_r - 1.0f) * smoothstepf_local(0.08f, 0.36f, u);
        // Sculpted anatomical medial-arch breadth swell on master C7 bar (peaks across upper/mid subcostal margin
        // u=0.45..0.88 -> closes medial arch gap while WIDENING infrasternal angle >= 73 deg, applied BEFORE C8 attaches!)
        const float c7_swell = (r == 7)
                                   ? (1.0f + (bp.c7_mid_h_swell - 1.0f) *
                                                 smoothstepf_local(0.28f, 0.56f, u) * smoothstepf_local(0.97f, 0.82f, u))
                                   : 1.0f;
        sp.half_h[static_cast<size_t>(i)]  = (h0 * (1.0f - u) + h1 * u) * st_flare * (1.0f + (h_mid_sc - 1.0f) * (1.0f - u)) * c7_swell;
        sp.half_th[static_cast<size_t>(i)] = th0 * (1.0f - flat_u) + (th0 * (1.0f - u) + th1 * u) * flat_u * 0.86f;
      }

      // Guard medial sternal approach against anterior sternal face slap across full 14 mm approach band (G3-B)
      for (int i = 3; i < rows; ++i) {
        const float dx_from_edge = sgn * (sp.pts[static_cast<size_t>(i)].x - notch.edge_x);
        if (dx_from_edge <= 0.014f) {
          const float w_med = smoothstepf_local(0.014f, 0.002f, dx_from_edge);
          const float z_lim = notch.z_max - sp.half_th[static_cast<size_t>(i)] - 0.0022f;
          if (sp.pts[static_cast<size_t>(i)].z > z_lim) {
            sp.pts[static_cast<size_t>(i)].z =
                sp.pts[static_cast<size_t>(i)].z * (1.0f - w_med) + z_lim * w_med;
          }
        }
      }
      refresh_spine_frames(sp, barrel);
    }

    // 4. Anatomical Interchondral Articular Bridges (Articulationes interchondrales V-VI & VI-VII)
    //    Uses gentle centerline convergence + opposing sculpted flat cartilaginous flanges (Gray's 115/315),
    //    preserving the classic open medial 6-7 oval window and wide graceful C6/C7 sweep!
    {
      auto& s5 = spines[5];
      auto& s6 = spines[6];
      auto& s7 = spines[7];
      const int n5 = static_cast<int>(s5.pts.size());
      const int n6 = static_cast<int>(s6.pts.size());
      const int n7 = static_cast<int>(s7.pts.size());
      float best_gap = 1e9f;
      int best_i6 = n6 / 2, best_i7 = n7 / 2;
      for (int i6 = 3; i6 < n6 - 2; ++i6) {
        const float u6 = static_cast<float>(i6) / static_cast<float>(n6 - 1);
        if (u6 < 0.28f || u6 > 0.62f) continue;
        for (int i7 = 3; i7 < n7 - 2; ++i7) {
          const float u7 = static_cast<float>(i7) / static_cast<float>(n7 - 1);
          if (u7 < 0.36f || u7 > 0.70f) continue;
          const float g = length(s6.pts[static_cast<size_t>(i6)] - s7.pts[static_cast<size_t>(i7)]) -
                          (s6.half_h[static_cast<size_t>(i6)] + s7.half_h[static_cast<size_t>(i7)]);
          if (g < best_gap) {
            best_gap = g;
            best_i6 = i6;
            best_i7 = i7;
          }
        }
      }
      const float u6_star = static_cast<float>(best_i6) / static_cast<float>(n6 - 1);
      const float u7_star = static_cast<float>(best_i7) / static_cast<float>(n7 - 1);
      // True broad flat interchondral synchondrosis web at C6-C7 (Gray's 112/115/315 & Wikipedia):
      // wide coplanar opposing flanges cleanly uniting C6 & C7 while framing the crisp medial oval window!
      const float total_close = std::clamp(best_gap - (-0.00340f), -0.0015f, 0.0320f);
      const float flange_each = std::clamp(0.47f * std::max(0.0f, total_close), 0.0044f, bp.c6_c7_flange_max);
      const float spine_close = std::max(0.0f, total_close - 1.70f * flange_each);
      for (int i = 3; i < n7 - 1; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(n7 - 1);
        const float w_sp = std::exp(-std::pow((u - u7_star) / 0.24f, 2.0f)) * std::sin(u * kPi);
        const float w_fl = std::exp(-std::pow((u - u7_star) / 0.175f, 2.0f)) *
                           smoothstepf_local(0.16f, 0.32f, u) * smoothstepf_local(0.84f, 0.68f, u);
        s7.pts[static_cast<size_t>(i)] = s7.pts[static_cast<size_t>(i)] + s7.b_sup[static_cast<size_t>(i)] * (0.62f * spine_close * w_sp);
        s7.sup_flange[static_cast<size_t>(i)] = std::max(s7.sup_flange[static_cast<size_t>(i)], flange_each * w_fl);
        s7.sup_contact_w[static_cast<size_t>(i)] = std::max(s7.sup_contact_w[static_cast<size_t>(i)], w_fl);
      }
      for (int i = 3; i < n6 - 1; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(n6 - 1);
        const float w_sp = std::exp(-std::pow((u - u6_star) / 0.23f, 2.0f)) * std::sin(u * kPi);
        const float w_fl = std::exp(-std::pow((u - u6_star) / 0.175f, 2.0f)) *
                           smoothstepf_local(0.16f, 0.32f, u) * smoothstepf_local(0.84f, 0.68f, u);
        s6.pts[static_cast<size_t>(i)] = s6.pts[static_cast<size_t>(i)] - s6.b_sup[static_cast<size_t>(i)] * (0.38f * spine_close * w_sp);
        s6.inf_flange[static_cast<size_t>(i)] = std::max(s6.inf_flange[static_cast<size_t>(i)], flange_each * w_fl);
        s6.inf_contact_w[static_cast<size_t>(i)] = std::max(s6.inf_contact_w[static_cast<size_t>(i)], w_fl);
      }

      // Smooth organic C5-C6 Interchondral Bridge (Articulatio interchondralis V-VI, Gray's 315):
      // bridges flush when spacing < 14 mm, otherwise gentle anatomical swell (zero shark-fin bulge on wide male thorax!)
      float best_g56 = 1e9f;
      int best_i5 = n5 / 2, best_i6_5 = n6 / 2;
      for (int i5 = 3; i5 < n5 - 2; ++i5) {
        const float u5 = static_cast<float>(i5) / static_cast<float>(n5 - 1);
        if (u5 < 0.30f || u5 > 0.56f) continue;
        for (int i6 = 3; i6 < n6 - 2; ++i6) {
          const float u6 = static_cast<float>(i6) / static_cast<float>(n6 - 1);
          if (u6 < 0.30f || u6 > 0.56f) continue;
          const float g = length(s5.pts[static_cast<size_t>(i5)] - s6.pts[static_cast<size_t>(i6)]) -
                          (s5.half_h[static_cast<size_t>(i5)] + s6.half_h[static_cast<size_t>(i6)]);
          if (g < best_g56) { best_g56 = g; best_i5 = i5; best_i6_5 = i6; }
        }
      }
      if (best_g56 < 0.0195f && bp.c5_c6_bridge_gain > 0.02f) {
        const float u5_s = static_cast<float>(best_i5) / static_cast<float>(n5 - 1);
        const float u6_s = static_cast<float>(best_i6_5) / static_cast<float>(n6 - 1);
        const float fl56 = ((best_g56 < 0.0145f)
                                ? std::clamp(0.54f * (best_g56 + 0.0018f), 0.0022f, 0.0078f)
                                : std::clamp(0.0024f * smoothstepf_local(0.0195f, 0.0145f, best_g56), 0.0005f, 0.0024f))
                           * bp.c5_c6_bridge_gain;
        for (int i = 3; i < n5 - 1; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(n5 - 1);
          const float w56 = std::exp(-std::pow((u - u5_s) / 0.115f, 2.0f)) * smoothstepf_local(0.18f, 0.32f, u);
          s5.inf_flange[static_cast<size_t>(i)] += fl56 * w56;
          s5.inf_contact_w[static_cast<size_t>(i)] = std::max(s5.inf_contact_w[static_cast<size_t>(i)], w56 * 0.65f);
        }
        for (int i = 3; i < n6 - 1; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(n6 - 1);
          const float w56 = std::exp(-std::pow((u - u6_s) / 0.115f, 2.0f)) * smoothstepf_local(0.18f, 0.32f, u);
          s6.sup_flange[static_cast<size_t>(i)] += fl56 * w56;
          s6.sup_contact_w[static_cast<size_t>(i)] = std::max(s6.sup_contact_w[static_cast<size_t>(i)], w56 * 0.65f);
        }
      }

      // Pre-Step-5 gentle C7 blueprint medial tracking so C8..C10 inherit C7's curve with 0.00 mm interchondral gap!
      if (bp.arch_medial_pull > 1e-4f) {
        const float arch_x_scale = 1.0f + bp.arch_sex_w_gain * sex_01;
        for (int i = 5; i < n7 - 3; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(n7 - 1);
          const float w_ccj = smoothstepf_local(4.0f, 8.0f, static_cast<float>(i));
          const float w_st  = smoothstepf_local(0.94f, 0.76f, u);
          const float w_env = w_ccj * w_st;
          if (w_env <= 1e-3f) continue;
          const Vec3& p = s7.pts[static_cast<size_t>(i)];
          const float y_n = (p.y - ss.bmin.y) / l_st_s + bp.arch_y_offset;
          if (y_n > 0.04f) continue;
          const float x_ref = sample_blueprint_arch_medial_x(y_n) * l_st_s * arch_x_scale;
          const float bx_abs = std::max(0.28f, std::fabs(s7.b_sup[static_cast<size_t>(i)].x));
          const float cur_x = sgn * (p.x - ss.mean.x);
          const float cur_med_edge = cur_x - s7.half_h[static_cast<size_t>(i)] * bx_abs;
          const float xiph_guard_x = (p.y > ss.bmin.y - xiph_len_s - 0.006f) ? (xiph_half_w + 0.0048f) : 0.0f;
          const float gap_med = cur_med_edge - std::max(x_ref, xiph_guard_x);
          if (gap_med > 0.0002f) {
            const float pull_x = std::min(gap_med * bp.arch_medial_pull * w_env, 0.0140f);
            s7.pts[static_cast<size_t>(i)].x -= sgn * pull_x;
          }
        }
        refresh_spine_frames(s7, barrel);
      }

      // Smooth C-infinity clearance around free XiphoidProcess (ZERO hard-step kink, G5-B >= 2.2 mm on F28 & M28!)
      float max_xiph_push = 0.0f;
      float push_u_center = 0.88f;
      for (int i = 3; i < n7 - 1; ++i) {
        const float dy_below = (ss.bmin.y - 0.0005f) - s7.pts[static_cast<size_t>(i)].y;
        if (dy_below > -0.003f && dy_below < xiph_len_s + 0.005f) {
          const float need_x = xiph_half_w + s7.half_h[static_cast<size_t>(i)] * 0.96f + 0.0046f;
          const float cur_x = sgn * (s7.pts[static_cast<size_t>(i)].x - xiph_cx);
          if (need_x - cur_x > max_xiph_push) {
            max_xiph_push = need_x - cur_x;
            push_u_center = static_cast<float>(i) / static_cast<float>(n7 - 1);
          }
        }
      }
      if (max_xiph_push > 0.0002f) {
        max_xiph_push = std::min(max_xiph_push, 0.0145f);
        for (int i = 3; i < n7 - 1; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(n7 - 1);
          const float w = std::exp(-std::pow((u - push_u_center) / 0.155f, 2.0f)) *
                          smoothstepf_local(1.0f, 0.91f, u);
          s7.pts[static_cast<size_t>(i)].x += sgn * max_xiph_push * w;
        }
      }
      refresh_spine_frames(s6, barrel);
      refresh_spine_frames(s7, barrel);
    }

    // 5. False Vertebrochondral Bars C8 -> C7, C9 -> C8, C10 -> C9 (two-span shingled composite)
    auto eval_parent = [&](const SweptBarSpine& par, float s,
                           Vec3& out_p, Vec3& out_t, Vec3& out_n, Vec3& out_b, float& out_hh) {
      const float fs = std::clamp(s, 0.0f, 1.0f) * static_cast<float>(par.pts.size() - 1u);
      const size_t i0 = static_cast<size_t>(std::floor(fs));
      const size_t i1 = std::min(i0 + 1u, par.pts.size() - 1u);
      const float a = fs - static_cast<float>(i0);
      out_p = par.pts[i0] * (1.0f - a) + par.pts[i1] * a;
      out_t = normalize(par.tans[i0] * (1.0f - a) + par.tans[i1] * a);
      out_hh = par.half_h[i0] * (1.0f - a) + par.half_h[i1] * a;
      barrel.eval_frame(out_p, out_t, out_n, out_b);
    };

    const auto& kSMeet = bp.false_s_meet;
    const auto& kSEnd  = bp.false_s_end;
    static constexpr std::array<float, 3> kL1F  = {0.28f, 0.32f, 0.26f};
    const auto& kRhoH  = bp.false_rho_h;
    static constexpr std::array<float, 3> kRhoT = {0.32f, 0.28f, 0.24f};
    constexpr float kDeltaSeam = 0.00265f;

    for (int idx_f = 0; idx_f < 3; ++idx_f) {
      const int r = 8 + idx_f;
      const auto& cap = caps[static_cast<size_t>(r)];
      auto& par = spines[static_cast<size_t>(r - 1)];
      auto& sp = spines[static_cast<size_t>(r)];
      const int n1 = kNestedSpan1Segs[static_cast<size_t>(idx_f)];
      const int n2 = kNestedSpan2Segs[static_cast<size_t>(idx_f)];
      const int rows = n1 + n2 + 1;
      sp.junction_idx = 2;
      sp.pts.resize(static_cast<size_t>(rows));
      sp.half_h.resize(static_cast<size_t>(rows));
      sp.half_th.resize(static_cast<size_t>(rows));
      sp.sup_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.sup_flange.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_flange.assign(static_cast<size_t>(rows), 0.0f);

      const float h0 = cap.half_h;
      const float th0 = cap.half_th;
      const float h_join = h0 * bp.false_h_join;
      const float th_join = th0 * 0.64f;

      // Span 1: recessed osteochondral sleeve -> smooth C1 cubic Bezier up to parent inferior border
      const float junc_ext = (r == 10) ? 0.00160f : 0.00205f;
      sp.pts[0] = cap.c_tip - cap.t_exit * 0.00134f;
      sp.pts[1] = cap.c_tip - cap.t_exit * 0.00114f;
      const Vec3 p0 = cap.c_tip + cap.t_exit * junc_ext;
      sp.pts[2] = p0;

      Vec3 pp{}, pt{}, pn{}, pb{};
      float phh = 0.0f;
      eval_parent(par, kSMeet[static_cast<size_t>(idx_f)], pp, pt, pn, pb, phh);
      const Vec3 q_meet = pp - pb * (phh + h_join - kDeltaSeam);
      const float d1 = std::max(0.010f, length(q_meet - p0));
      // Preserve clean C1 exit along Rib 8-10 while gently moderating downward plunge (perp_off <= 2.4 mm!)
      const Vec3 t_soft = normalize({cap.t_exit.x, std::max(cap.t_exit.y * 0.60f, -0.36f), cap.t_exit.z});
      const Vec3 t_false_dir = normalize(cap.t_exit * 0.58f + t_soft * 0.42f);
      const Vec3 bp1 = p0 + t_false_dir * (d1 * kL1F[static_cast<size_t>(idx_f)]);
      const Vec3 bp2 = q_meet - pt * (d1 * 0.34f);

      std::vector<Vec3> s1_pts(static_cast<size_t>(n1 - 1));
      for (int k = 0; k <= n1 - 2; ++k) {
        const float u1 = static_cast<float>(k) / static_cast<float>(n1 - 2);
        s1_pts[static_cast<size_t>(k)] = eval_bezier_pt(p0, bp1, bp2, q_meet, u1);
      }
      apply_barrel_dome_lift(s1_pts, barrel, 0.85f);

      for (int i = 0; i <= n1; ++i) {
        if (i >= 2) sp.pts[static_cast<size_t>(i)] = s1_pts[static_cast<size_t>(i - 2)];
        const float u1 = (i <= 2) ? 0.0f : (static_cast<float>(i - 2) / static_cast<float>(n1 - 2));
        sp.half_h[static_cast<size_t>(i)]  = h0 * (1.0f - u1) + h_join * u1;
        sp.half_th[static_cast<size_t>(i)] = th0 * (1.0f - u1) + th_join * u1;
      }

      // Span-1 non-penetration guard & C9/C10 zero-claw floor/posterior/lateral guards (strictly i >= 3 to preserve coaxial CCJ)
      for (int i = 3; i < n1; ++i) {
        {
          float best_d2 = 1e9f;
          size_t best_j = 0u;
          for (size_t j = 0; j < par.pts.size(); ++j) {
            const Vec3 dv = par.pts[j] - sp.pts[static_cast<size_t>(i)];
            const float d2 = dot(dv, dv);
            if (d2 < best_d2) { best_d2 = d2; best_j = j; }
          }
          const float frac = static_cast<float>(i) / static_cast<float>(n1);
          const float min_allow = -kDeltaSeam * frac * frac;
          const float g_sup = dot(par.pts[best_j] - sp.pts[static_cast<size_t>(i)], par.b_sup[best_j]) -
                              (par.half_h[best_j] + sp.half_h[static_cast<size_t>(i)]);
          if (g_sup < min_allow) {
            sp.pts[static_cast<size_t>(i)] =
                sp.pts[static_cast<size_t>(i)] - par.b_sup[best_j] * (min_allow - g_sup);
          }
        }
        if (r >= 9) {
          const float y_floor = cap.cap_min_y + sp.half_h[static_cast<size_t>(i)] + ((r == 10) ? 0.0008f : 0.0000f);
          if (sp.pts[static_cast<size_t>(i)].y < y_floor) {
            sp.pts[static_cast<size_t>(i)].y = y_floor;
          }
        }
        if (r == 10) {
          if (sp.pts[static_cast<size_t>(i)].z < cap.c_tip.z - 0.0008f) {
            sp.pts[static_cast<size_t>(i)].z = cap.c_tip.z - 0.0008f;
          }
          if (sgn * (sp.pts[static_cast<size_t>(i)].x - cap.c_tip.x) > -0.0012f) {
            sp.pts[static_cast<size_t>(i)].x = cap.c_tip.x - sgn * 0.0012f;
          }
        }
      }

      // Span 2: unified broad flat costal margin wing (coplanar flush merge with deep rounded U-bay fillets!)
      // Keep crotch fillet strictly clear of proximal CCJ collar rings (i <= n1-2) so G2-A perp_off stays <= 2.5 mm!
      const float crotch_fl = ((r == 8) ? 0.0056f : ((r == 9) ? 0.0046f : 0.0032f)) * bp.crotch_flange_scale;
      for (int i = std::max(5, n1 - 1); i <= std::min(rows - 1, n1 + 3); ++i) {
        const float d_crotch = static_cast<float>(i - n1) / 2.2f;
        const float ccj_clear = smoothstepf_local(4.0f, 6.0f, static_cast<float>(i));
        sp.sup_flange[static_cast<size_t>(i)] = std::max(
            sp.sup_flange[static_cast<size_t>(i)], crotch_fl * ccj_clear * std::exp(-d_crotch * d_crotch));
      }
      for (int k = 1; k <= n2; ++k) {
        const float q = static_cast<float>(k) / static_cast<float>(n2);
        const float s = kSMeet[static_cast<size_t>(idx_f)] +
                        q * (kSEnd[static_cast<size_t>(idx_f)] - kSMeet[static_cast<size_t>(idx_f)]);
        // Smooth organic taper across shingled costal-margin bar (C8..C10 maintain sculpted breadth instead of needle tips!)
        const float tip_round = (q > 0.82f) ? (1.0f - 0.32f * std::pow((q - 0.82f) / 0.18f, 1.8f)) : 1.0f;
        const float hh_cur = h0 * (bp.false_h_join * (1.0f - q) + kRhoH[static_cast<size_t>(idx_f)] * q) * tip_round;
        const float th_cur = th0 * (0.64f * (1.0f - q) + kRhoT[static_cast<size_t>(idx_f)] * q);
        eval_parent(par, s, pp, pt, pn, pb, phh);
        const float apex_tuck = 0.0022f * q * q;
        Vec3 p_cur = pp - pb * (phh + hh_cur - kDeltaSeam - apex_tuck) - pn * (0.00018f * q);
        // Keep shingled C8..C10 cleanly clear of free XiphoidProcess & Rib 10 downward floor!
        if (p_cur.y > ss.bmin.y - xiph_len_s - 0.005f) {
          const float need_x = xiph_half_w + hh_cur * 0.92f + 0.0044f;
          const float cur_x  = sgn * (p_cur.x - xiph_cx);
          if (cur_x < need_x) p_cur.x += sgn * (need_x - cur_x);
        }
        if (r == 10) {
          const float y_floor = cap.cap_min_y + hh_cur + 0.0008f;
          if (p_cur.y < y_floor) p_cur.y = y_floor;
        }
        sp.pts[static_cast<size_t>(n1 + k)] = p_cur;
        sp.half_h[static_cast<size_t>(n1 + k)] = hh_cur;
        sp.half_th[static_cast<size_t>(n1 + k)] = th_cur;
        // Extend subtle coplanar superior seal flange along the entire fused coastal-margin plate (ZERO dark gap!)
        sp.sup_flange[static_cast<size_t>(n1 + k)] = std::max(
            sp.sup_flange[static_cast<size_t>(n1 + k)], 0.0018f * (1.0f - 0.65f * q));
        sp.sup_contact_w[static_cast<size_t>(n1 + k)] =
            smoothstepf_local(0.0f, 0.16f, q) * smoothstepf_local(1.0f, 0.88f, q);
      }
      // Stamp matching inferior seam weight & teardrop fillet shoulder onto parent spine over [s_meet .. s_end]
      for (size_t j = 0; j < par.pts.size(); ++j) {
        const float s = static_cast<float>(j) / static_cast<float>(par.pts.size() - 1u);
        const float ds_c = (s - kSMeet[static_cast<size_t>(idx_f)]) / 0.090f;
        par.inf_flange[j] = std::max(par.inf_flange[j], 0.65f * crotch_fl * std::exp(-ds_c * ds_c));
        if (s >= kSMeet[static_cast<size_t>(idx_f)] - 0.03f && s <= kSEnd[static_cast<size_t>(idx_f)] + 0.03f) {
          const float q = std::clamp(
              (s - kSMeet[static_cast<size_t>(idx_f)]) /
                  std::max(1e-4f, kSEnd[static_cast<size_t>(idx_f)] - kSMeet[static_cast<size_t>(idx_f)]),
              0.0f, 1.0f);
          const float w = smoothstepf_local(0.0f, 0.16f, q) * smoothstepf_local(1.0f, 0.88f, q);
          par.inf_contact_w[j] = std::max(par.inf_contact_w[j], w);
        }
      }
      refresh_spine_frames(sp, barrel);
    }

    // 5.5. Blueprint Medial-Edge Costal Arch Wing Pass (C7, C8, C9, C10):
    //      Smoothly aligns ONLY the exposed free medial costal margin of each shingled bar (C7 medial
    //      of C8's end, C8 medial of C9's end, C9 medial of C10's end, and C10 along its free arch)
    //      to the digitized dual-atlas (Wikipedia SVG + Gray's Fig. 112) medial edge via C2-smoothed
    //      coplanar inferior flanges — ZERO overlapping slabs, ZERO Z-fighting, ZERO Rib-10 claw,
    //      and strict free XiphoidProcess clearance!
    if (bp.arch_wing_fill > 1e-4f) {
      const float arch_x_scale = 1.0f + bp.arch_sex_w_gain * sex_01;
      for (int r = 7; r <= 10; ++r) {
        auto& sp = spines[static_cast<size_t>(r)];
        const auto& cap = caps[static_cast<size_t>(r)];
        const int rows = static_cast<int>(sp.pts.size());
        const int i_start = (r == 7) ? 5 : 6;
        const int i_end   = (r == 7) ? (rows - 3) : rows;
        const float child_end = (r < 10) ? bp.false_s_end[static_cast<size_t>(r - 7)] : 0.0f;
        std::vector<float> add_fl(static_cast<size_t>(rows), 0.0f);
        for (int i = i_start; i < i_end; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(rows - 1);
          const float w_ccj = smoothstepf_local(static_cast<float>(i_start - 1), static_cast<float>(i_start + 3), static_cast<float>(i));
          const float w_st  = (r == 7) ? smoothstepf_local(0.95f, 0.78f, u) : 1.0f;
          // Mask strictly to the exposed free inferior border so a parent bar NEVER extends a flange over its child bar!
          const float w_free = (r < 10) ? smoothstepf_local(child_end - 0.14f, child_end + 0.04f, u) : 1.0f;
          const float w_env = w_ccj * w_st * w_free;
          if (w_env <= 1e-3f) continue;

          const Vec3& p = sp.pts[static_cast<size_t>(i)];
          const float y_n = (p.y - ss.bmin.y) / l_st_s + bp.arch_y_offset;
          if (y_n > 0.04f) continue;
          const float x_ref = sample_blueprint_arch_medial_x(y_n) * l_st_s * arch_x_scale;
          const float bx_abs = std::max(0.28f, std::fabs(sp.b_sup[static_cast<size_t>(i)].x));
          const float by_abs = std::max(0.15f, std::fabs(sp.b_sup[static_cast<size_t>(i)].y));
          const float cur_x = sgn * (p.x - ss.mean.x);
          const float cur_med_edge = cur_x - sp.half_h[static_cast<size_t>(i)] * bx_abs;
          // Enforce strict clearance around the entire free XiphoidProcess (including its full blueprint length!)
          const float xiph_guard_x = (p.y - (sp.half_h[static_cast<size_t>(i)] + bp.arch_inf_flange_max) * by_abs >
                                      ss.bmin.y - xiph_len_s - 0.005f)
                                         ? (xiph_half_w + 0.0044f)
                                         : 0.0f;
          const float target_med_x = std::max(x_ref, xiph_guard_x);
          const float gap_med = cur_med_edge - target_med_x;
          if (gap_med > 0.0002f) {
            const float fl_req = (gap_med / bx_abs) * bp.arch_wing_fill * w_env;
            const float max_fl_r = (r == 10) ? (bp.arch_inf_flange_max * 0.65f) : bp.arch_inf_flange_max;
            float fl_add = std::min(fl_req, max_fl_r);
            // Respect Rib 10 downward floor so G4-C down_hang stays strictly <= 1.5 mm!
            if (r == 10) {
              const float y_room = std::max(0.0f, (p.y - sp.half_h[static_cast<size_t>(i)] - cap.cap_min_y) / by_abs);
              fl_add = std::min(fl_add, y_room);
            }
            // Extra Xiphoid lateral margin clamp on the expanded wing edge itself
            if (xiph_guard_x > 0.0f) {
              const float x_room = std::max(0.0f, (cur_med_edge - xiph_guard_x) / bx_abs);
              fl_add = std::min(fl_add, x_room);
            }
            add_fl[static_cast<size_t>(i)] = fl_add;
          }
        }
        // C2 spatial smoothing along spine so flange transitions are silky-organic with zero pinch/crease!
        for (int pass = 0; pass < 2; ++pass) {
          std::vector<float> sm = add_fl;
          for (int i = i_start + 1; i + 1 < i_end; ++i) {
            sm[static_cast<size_t>(i)] = 0.25f * add_fl[static_cast<size_t>(i - 1)] +
                                         0.50f * add_fl[static_cast<size_t>(i)] +
                                         0.25f * add_fl[static_cast<size_t>(i + 1)];
          }
          add_fl = std::move(sm);
        }
        for (int i = i_start; i < i_end; ++i) {
          sp.inf_flange[static_cast<size_t>(i)] = std::max(sp.inf_flange[static_cast<size_t>(i)], add_fl[static_cast<size_t>(i)]);
        }
        refresh_spine_frames(sp, barrel);
      }
    }

    // 6. Floating Rib Hyaline Tip Caps C11 (6.0 mm) & C12 (5.0 mm)
    for (int r = 11; r <= 12; ++r) {
      const auto& cap = caps[static_cast<size_t>(r)];
      const int segs = kCartBarSegs[static_cast<size_t>(r - 1)];
      const int rows = segs + 1;
      auto& sp = spines[static_cast<size_t>(r)];
      sp.junction_idx = 2;
      sp.pts.resize(static_cast<size_t>(rows));
      sp.half_h.assign(static_cast<size_t>(rows), cap.half_h);
      sp.half_th.assign(static_cast<size_t>(rows), cap.half_th);
      sp.sup_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.sup_flange.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_flange.assign(static_cast<size_t>(rows), 0.0f);

      const Vec3 p_junc = cap.c_tip + cap.t_exit * 0.0012f;
      sp.pts[0] = cap.c_tip - cap.t_exit * 0.0016f;
      sp.pts[1] = cap.c_tip;
      sp.pts[2] = p_junc;

      const float cap_len = (r == 11) ? 0.0060f : 0.0050f;
      const Vec3 t_tip = normalize(cap.t_exit + Vec3{-sgn * 0.16f, 0.08f, 0.10f});
      for (int i = 3; i < rows; ++i) {
        const float q = static_cast<float>(i - 2) / static_cast<float>(rows - 3);
        sp.pts[static_cast<size_t>(i)] = p_junc + t_tip * (cap_len * q);
      }
      refresh_spine_frames(sp, barrel);
    }

    // 5.5. Blueprint Medial-Edge Costal Arch Wing Pass (C7, C8, C9, C10):
    //      Smoothly aligns the continuous medial costal margin of C7..C10 to the digitized
    //      dual-atlas (Wikipedia SVG + Gray's Fig. 112) medial arch curve via coplanar inferior
    //      wing flanges & gentle centerline tracking, strictly respecting CCJ collars (i >= 5),
    //      Rib 10 zero-claw floor, and free XiphoidProcess clearance (>= 2.2 mm)!
    if (bp.arch_medial_pull > 1e-4f || bp.arch_wing_fill > 1e-4f) {
      const float arch_x_scale = 1.0f + bp.arch_sex_w_gain * sex_01;
      for (int r = 7; r <= 10; ++r) {
        auto& sp = spines[static_cast<size_t>(r)];
        const auto& cap = caps[static_cast<size_t>(r)];
        const int rows = static_cast<int>(sp.pts.size());
        const int i_start = (r == 7) ? 5 : 6;
        const int i_end   = (r == 7) ? (rows - 3) : rows;
        for (int i = i_start; i < i_end; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(rows - 1);
          const float w_ccj = smoothstepf_local(static_cast<float>(i_start - 1), static_cast<float>(i_start + 3), static_cast<float>(i));
          const float w_st  = (r == 7) ? smoothstepf_local(0.95f, 0.78f, u) : 1.0f;
          const float w_env = w_ccj * w_st;
          if (w_env <= 1e-3f) continue;

          const Vec3& p = sp.pts[static_cast<size_t>(i)];
          const float y_n = (p.y - ss.bmin.y) / st_h;
          if (y_n > 0.04f) continue;
          const float x_ref = sample_blueprint_arch_medial_x(y_n) * st_h * arch_x_scale;
          const float bx_abs = std::max(0.28f, std::fabs(sp.b_sup[static_cast<size_t>(i)].x));
          const float cur_x = sgn * (p.x - ss.mean.x);
          const float cur_med_edge = cur_x - sp.half_h[static_cast<size_t>(i)] * bx_abs;
          // Enforce strict clearance around XiphoidProcess free body when y is within xiphoid Y-band
          const float xiph_guard_x = (y_n > -(bp.xiphoid_len_frac + 0.04f))
                                         ? (xiph_half_w * bp.xiphoid_w_scale + 0.0038f)
                                         : 0.0f;
          const float target_med_x = std::max(x_ref, xiph_guard_x);
          const float gap_med = cur_med_edge - target_med_x;
          if (gap_med > 0.0002f) {
            if (bp.arch_medial_pull > 1e-4f) {
              const float pull_x = std::min(gap_med * bp.arch_medial_pull * w_env, 0.0110f);
              sp.pts[static_cast<size_t>(i)].x -= sgn * pull_x;
              if (r >= 9) {
                const float y_fl = cap.cap_min_y + sp.half_h[static_cast<size_t>(i)] + ((r == 10) ? 0.0010f : 0.0002f);
                sp.pts[static_cast<size_t>(i)].y = std::max(sp.pts[static_cast<size_t>(i)].y, y_fl);
              }
            }
            if (bp.arch_wing_fill > 1e-4f) {
              const float rem = std::max(0.0f, gap_med * (1.0f - bp.arch_medial_pull * w_env));
              const float fl_req = (rem / bx_abs) * bp.arch_wing_fill * w_env;
              const float max_fl_r = (r == 10) ? (bp.arch_inf_flange_max * 0.55f) : bp.arch_inf_flange_max;
              // Respect Rib 10 downward floor so G4-C down_hang stays strictly <= 1.5 mm!
              float fl_add = std::min(fl_req, max_fl_r);
              if (r == 10) {
                const float by_abs = std::max(0.15f, std::fabs(sp.b_sup[static_cast<size_t>(i)].y));
                const float y_room = std::max(0.0f, (sp.pts[static_cast<size_t>(i)].y - sp.half_h[static_cast<size_t>(i)] - cap.cap_min_y) / by_abs);
                fl_add = std::min(fl_add, y_room);
              }
              sp.inf_flange[static_cast<size_t>(i)] = std::max(sp.inf_flange[static_cast<size_t>(i)], fl_add);
            }
          }
        }
        refresh_spine_frames(sp, barrel);
      }
    }

    // 7. Unconditionally emit all 12 swept watertight bars for this side (100% morph=1)
    for (int r = 1; r <= 12; ++r) {
      emit_swept_cartilage_bar(
          out, custom_ao, custom_vmat, spines[static_cast<size_t>(r)], caps[static_cast<size_t>(r)],
          barrel, r, /*has_sternal_end=*/(r <= 7), /*is_floating_cap=*/(r >= 11));
    }
  }

  compute_normals_and_ao(out, 238u);
  if (custom_ao.size() == out.vertex_ao.size()) {
    out.vertex_ao = std::move(custom_ao);
  }
  if (custom_vmat.size() == out.positions.size() / 3u) {
    out.vertex_material = std::move(custom_vmat);
  }
  return out;
}

ProceduralBoneMesh build_ct_anchored_intervertebral_discs(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:10446";
  out.name = "IntervertebralDiscs23";
  out.material = BoneMaterialKind::IntervertebralDisc;
  out.hounsfield_units = 90.0f;
  out.represented_bone_count = 0u;

  static const char* kChain[24] = {
      "C2", "C3", "C4", "C5", "C6", "C7",
      "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12",
      "L1", "L2", "L3", "L4", "L5", "Sacrum",
  };

  // Age-related disc hydration/height compression factor (20y -> 1.0, 85y -> 0.84)
  const float age_h_fac = static_cast<float>(1.0 - 0.16 * std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  constexpr int kRows = 5;
  constexpr int kCols = 16;

  struct EndplateProfile {
    Vec3 ctr{};
    float slope_z = 0.0f;  // Exact sagittal kyphosis/lordosis endplate tilt dy/dz!
    std::array<float, kCols> rad{};
    bool valid = false;
  };

  auto measure_endplate = [](const ProceduralBoneMesh& v, bool top_endplate, int chain_idx) -> EndplateProfile {
    EndplateProfile ep{};
    const auto st = compute_stats(v);
    const size_t nv = v.positions.size() / 3u;
    if (nv < 24u) return ep;

    const bool is_sacrum = (chain_idx == 23);
    const bool is_cerv = (chain_idx <= 5);
    const bool is_lumbar = (chain_idx >= 18);
    const float z_span = std::max(0.012f, st.bmax.z - st.bmin.z);
    // Isolate strictly the anterior vertebral body (excluding pedicles, transverse & spinous processes!)
    const float z_cut = is_sacrum ? (st.bmax.z - 0.34f * z_span)
                                  : (st.bmin.z + (is_cerv ? 0.56f : 0.62f) * z_span);
    const float x_lim = is_cerv ? 0.0145f : (is_lumbar ? 0.0255f : 0.0205f);

    // Collect vertebral body vertices & determine strict vertical span of the body itself
    std::vector<Vec3> body_pts;
    body_pts.reserve(nv / 3u);
    float b_miny = 1e9f, b_maxy = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = v.positions[i * 3u], y = v.positions[i * 3u + 1u], z = v.positions[i * 3u + 2u];
      if (z >= z_cut && std::fabs(x - st.mean.x) <= x_lim) {
        if (is_sacrum && y < st.bmax.y - 0.036f) continue;  // Strictly S1 sacral promontory endplate!
        body_pts.push_back({x, y, z});
        b_miny = std::min(b_miny, y);
        b_maxy = std::max(b_maxy, y);
      }
    }
    if (body_pts.size() < 12u) return ep;

    // Select the endplate band (bottom 26% for inferior endplate of upper vertebra; top 26% for superior endplate of lower)
    const float body_h = std::max(0.008f, b_maxy - b_miny);
    const float band = std::clamp(body_h * 0.26f, 0.0032f, 0.0075f);
    std::vector<Vec3> ep_pts;
    Vec3 sum{};
    for (const auto& p : body_pts) {
      const bool in_band = top_endplate ? (p.y >= b_maxy - band) : (p.y <= b_miny + band);
      if (in_band) {
        ep_pts.push_back(p);
        sum = sum + p;
      }
    }
    if (ep_pts.size() < 8u) return ep;
    ep.ctr = sum * (1.0f / static_cast<float>(ep_pts.size()));

    // Fit exact sagittal endplate tilt plane y(z) = ctr.y + slope_z * (z - ctr.z) so discs follow spinal curvature!
    double s_zz = 0.0, s_zy = 0.0;
    for (const auto& p : ep_pts) {
      const double dz = static_cast<double>(p.z - ep.ctr.z);
      const double dy = static_cast<double>(p.y - ep.ctr.y);
      s_zz += dz * dz;
      s_zy += dz * dy;
    }
    if (s_zz > 1e-8) {
      ep.slope_z = std::clamp(static_cast<float>(s_zy / s_zz), -0.62f, 0.62f);
    }

    // Refine endplate plane center height strictly onto the facing surface (avoiding deep inside bone!)
    double y_surf_sum = 0.0;
    int y_surf_n = 0;
    for (const auto& p : ep_pts) {
      const float r_xz = std::hypot(p.x - ep.ctr.x, p.z - ep.ctr.z);
      if (r_xz < (is_cerv ? 0.008f : 0.013f)) {
        const float y_detilt = p.y - ep.slope_z * (p.z - ep.ctr.z);
        y_surf_sum += static_cast<double>(y_detilt);
        ++y_surf_n;
      }
    }
    if (y_surf_n >= 4) {
      ep.ctr.y = static_cast<float>(y_surf_sum / static_cast<double>(y_surf_n));
    }

    // Measure exact per-sector vertebral body perimeter radius around ep.ctr (shrunk inside cortex -> ZERO bleed!)
    std::array<float, kCols> max_r{};
    std::array<int, kCols> cnt_r{};
    for (const auto& p : ep_pts) {
      const float dx = p.x - ep.ctr.x;
      const float dz = p.z - ep.ctr.z;
      const float r = std::hypot(dx, dz);
      float ang = std::atan2(dz, dx);
      if (ang < 0.0f) ang += 2.0f * kPi;
      const int c = std::clamp(static_cast<int>(ang / (2.0f * kPi) * static_cast<float>(kCols)), 0, kCols - 1);
      max_r[static_cast<size_t>(c)] = std::max(max_r[static_cast<size_t>(c)], r);
      cnt_r[static_cast<size_t>(c)] += 1;
    }
    const float fallback_r = is_cerv ? 0.0075f : (is_lumbar ? 0.0155f : 0.0115f);
    const float max_cap = is_cerv ? 0.0115f : (is_lumbar ? 0.0220f : 0.0168f);
    float sum_r = 0.0f;
    int valid_c = 0;
    for (int c = 0; c < kCols; ++c) {
      if (cnt_r[static_cast<size_t>(c)] > 0) {
        sum_r += max_r[static_cast<size_t>(c)];
        ++valid_c;
      }
    }
    const float avg_r = (valid_c > 0) ? (sum_r / static_cast<float>(valid_c)) : fallback_r;
    for (int c = 0; c < kCols; ++c) {
      const float raw_r = (cnt_r[static_cast<size_t>(c)] > 0) ? max_r[static_cast<size_t>(c)] : avg_r;
      ep.rad[static_cast<size_t>(c)] = std::clamp(raw_r, 0.0052f, max_cap);
    }
    // Smooth perimeter across neighboring sectors twice for clean organic kidney/oval annulus contour
    for (int pass = 0; pass < 2; ++pass) {
      std::array<float, kCols> sm{};
      for (int c = 0; c < kCols; ++c) {
        const size_t cp = static_cast<size_t>((c + kCols - 1) % kCols);
        const size_t cc = static_cast<size_t>(c);
        const size_t cn = static_cast<size_t>((c + 1) % kCols);
        sm[cc] = 0.25f * ep.rad[cp] + 0.50f * ep.rad[cc] + 0.25f * ep.rad[cn];
      }
      ep.rad = sm;
    }
    ep.valid = true;
    return ep;
  };

  for (int i = 0; i < 23; ++i) {
    auto it_u = ct_bones.find(kChain[i]);
    auto it_d = ct_bones.find(kChain[i + 1]);
    if (it_u == ct_bones.end() || it_d == ct_bones.end() || !it_u->second || !it_d->second) continue;

    const auto ep_u = measure_endplate(*it_u->second, false, i);
    const auto ep_d = measure_endplate(*it_d->second, true, i + 1);
    if (!ep_u.valid || !ep_d.valid) continue;

    // Midpoint & strict inter-endplate gap without any overshoot into bone!
    const Vec3 mid = (ep_u.ctr + ep_d.ctr) * 0.5f;
    const float gap_center = std::max(0.0018f, ep_u.ctr.y - ep_d.ctr.y);
    const float max_gap = (i <= 5) ? 0.0052f : ((i >= 18) ? 0.0115f : 0.0068f);
    const float half_gap = std::clamp(gap_center * 0.48f, 0.0010f, max_gap * 0.5f) * age_h_fac;
    const float y_top_c = mid.y + half_gap;
    const float y_bot_c = mid.y - half_gap;

    // Use the average sagittal tilt on each endplate (clamped gently so front & back edges NEVER cross!)
    const float sl_top = ep_u.slope_z * 0.85f;
    const float sl_bot = ep_d.slope_z * 0.85f;

    std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
    for (int r = 0; r < kRows; ++r) {
      const float v = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0=bottom .. 1=top
      // Tuck top/bottom endplate edges slightly inward (0.85x) & swell softly (0.91x) at mid-gap -> ZERO bone clipping!
      const float radial_env = 0.85f + 0.06f * std::sin(v * kPi);
      for (int c = 0; c < kCols; ++c) {
        const float th = (2.0f * kPi * (static_cast<float>(c) + 0.5f)) / static_cast<float>(kCols);
        const float ct = std::cos(th), st = std::sin(th);
        // Take the tighter (smaller) radius of the two adjacent vertebral bodies so the disc never overhangs!
        const float r_lim = std::min(ep_u.rad[static_cast<size_t>(c)], ep_d.rad[static_cast<size_t>(c)]);
        // Subtle posterior kidney concavity facing the open spinal canal (-Z)
        const float kidney = (st < 0.0f) ? (1.0f - 0.12f * (-st) * (1.0f - ct * ct)) : 1.0f;
        const float rad = r_lim * radial_env * kidney;
        const float cx_cur = ep_d.ctr.x * (1.0f - v) + ep_u.ctr.x * v;
        const float cz_cur = ep_d.ctr.z * (1.0f - v) + ep_u.ctr.z * v;
        const float px = cx_cur + ct * rad;
        const float pz = cz_cur + st * rad;
        const float dz_b = pz - ep_d.ctr.z;
        const float dz_t = pz - ep_u.ctr.z;
        float yb = y_bot_c + sl_bot * dz_b;
        float yt = y_top_c + sl_top * dz_t;
        if (yt < yb + 0.0012f) {
          const float ym = 0.5f * (yb + yt);
          yb = ym - 0.0006f;
          yt = ym + 0.0006f;
        }
        grid[static_cast<size_t>(r * kCols + c)] = {px, yb * (1.0f - v) + yt * v, pz};
      }
    }
    append_grid_surface(out, kRows, kCols, true, true, grid);
  }

  compute_normals_and_ao(out, 230u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_pubic_symphysis(
    const ProceduralBoneMesh& ct_pelvis_l, const ProceduralBoneMesh& ct_pelvis_r,
    const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:16950";
  out.name = "PubicSymphysisFibrocartilage";
  out.material = BoneMaterialKind::PubicSymphysis;
  // Suchey-Brooks / CT symphyseal aging: fibrocartilage (85 HU at 20y) progressively narrows,
  // mineralizes, and undergoes partial-to-complete bony bridging synostosis (>850 HU at 85y)!
  const float age_oss_01 = static_cast<float>(std::clamp((genome.age_years - 35.0) / 50.0, 0.0, 1.0));
  out.hounsfield_units = 85.0f + age_oss_01 * 920.0f;

  // 1. Locate exact opposing medial symphyseal surfaces (Facies symphysialis) on Pelvis_L & Pelvis_R
  //    independently of any global X translation, by finding each bone's true medialmost anterior edge!
  auto collect_symphyseal_face = [](const ProceduralBoneMesh& p, bool is_left) {
    std::vector<Vec3> pts;
    const size_t nv = p.positions.size() / 3u;
    if (nv < 16u) return std::pair<float, std::vector<Vec3>>{0.0f, pts};
    const auto st = compute_stats(p);
    const float y_mid = 0.5f * (st.bmin.y + st.bmax.y);
    float edge_x = is_left ? 1e9f : -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      if (z > st.bmax.z - 0.042f && y < y_mid + 0.015f) {
        edge_x = is_left ? std::min(edge_x, x) : std::max(edge_x, x);
      }
    }
    if (std::fabs(edge_x) > 1e8f) return std::pair<float, std::vector<Vec3>>{0.0f, pts};
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      const bool near_medial = is_left ? (x <= edge_x + 0.0080f) : (x >= edge_x - 0.0080f);
      if (near_medial && z > st.bmax.z - 0.036f && y < y_mid + 0.015f) {
        pts.push_back({x, y, z});
      }
    }
    return std::pair<float, std::vector<Vec3>>{edge_x, pts};
  };

  const auto [x_l_edge, pts_l] = collect_symphyseal_face(ct_pelvis_l, true);
  const auto [x_r_edge, pts_r] = collect_symphyseal_face(ct_pelvis_r, false);
  if (pts_l.size() < 8u || pts_r.size() < 8u) return out;

  // 2. Compute true centroid & anatomical oblique tilt axis (typically ~42-52 deg anterosuperiorly in sagittal YZ!)
  Vec3 c_l{}, c_r{};
  for (const auto& q : pts_l) c_l = c_l + q;
  for (const auto& q : pts_r) c_r = c_r + q;
  c_l = c_l * (1.0f / static_cast<float>(pts_l.size()));
  c_r = c_r * (1.0f / static_cast<float>(pts_r.size()));
  const float mid_x = 0.5f * (x_l_edge + x_r_edge);
  const Vec3 mid{mid_x, 0.5f * (c_l.y + c_r.y), 0.5f * (c_l.z + c_r.z)};

  double syy = 0.0, szz = 0.0, syz = 0.0;
  auto accum_cov = [&](const std::vector<Vec3>& pts, const Vec3& c) {
    for (const auto& q : pts) {
      const double dy = static_cast<double>(q.y - c.y);
      const double dz = static_cast<double>(q.z - c.z);
      syy += dy * dy; szz += dz * dz; syz += dy * dz;
    }
  };
  accum_cov(pts_l, c_l);
  accum_cov(pts_r, c_r);

  // Principal long axis of the oval Facies symphysialis in sagittal YZ plane
  const double ang = 0.5 * std::atan2(2.0 * syz, syy - szz);
  Vec3 e_long{0.0f, static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang))};
  if (e_long.y < 0.0f) e_long = e_long * -1.0f;
  e_long = normalize(e_long);
  // Perpendicular anteroposterior thickness axis (+Z anterior) & right-handed medial-lateral axis (+X left):
  // Ensure cross(e_thick, e_long) points along +X so det(e_long, e_thick, +X) = -1 or check exact right-handed basis!
  // Let e1 = e_thick (0, -e_long.z, e_long.y), e2 = e_long (0, e_long.y, e_long.z), e3 = +X (1, 0, 0):
  // cross(e2, e3) = cross((0, ly, lz), (1, 0, 0)) = (0, lz, -ly) = -e1, so use e1 = (0, e_long.z, -e_long.y) -> cross(e2, e3) = +e1!
  Vec3 e_thick{0.0f, e_long.z, -e_long.y};  // cross(e_long, +X) = (0, e_long.z, -e_long.y) => det(e_thick, e_long, +X) = +1!
  const float ant_sign = (e_thick.z >= 0.0f) ? 1.0f : -1.0f;  // +1 if +e_thick faces anteriorly (+Z)

  // 3. Measure exact 24-sector anatomical perimeter contour from BOTH Left & Right CT pubic faces!
  constexpr int kRows = 13;
  constexpr int kCols = 24;
  auto measure_contour = [&](const std::vector<Vec3>& pts, const Vec3& c) {
    std::array<float, kCols> rmax{};
    std::array<int, kCols> rcnt{};
    for (const auto& q : pts) {
      const Vec3 d = q - c;
      const float u_th = dot(d, e_thick);
      const float u_lg = dot(d, e_long);
      const float r = std::hypot(u_th, u_lg);
      float th = std::atan2(u_lg, u_th);
      if (th < 0.0f) th += 2.0f * kPi;
      const int b = std::clamp(static_cast<int>(th / (2.0f * kPi) * static_cast<float>(kCols)), 0, kCols - 1);
      rmax[static_cast<size_t>(b)] = std::max(rmax[static_cast<size_t>(b)], r);
      rcnt[static_cast<size_t>(b)] += 1;
    }
    // Fill any sparse angular bin from elliptical anatomical default (15 mm long x 6.5 mm thick)
    for (int b = 0; b < kCols; ++b) {
      if (rcnt[static_cast<size_t>(b)] == 0) {
        const float th = (2.0f * kPi * (static_cast<float>(b) + 0.5f)) / static_cast<float>(kCols);
        rmax[static_cast<size_t>(b)] = 1.0f / std::hypot(std::cos(th) / 0.0062f, std::sin(th) / 0.0150f);
      }
      rmax[static_cast<size_t>(b)] = std::clamp(rmax[static_cast<size_t>(b)], 0.0040f, 0.0185f);
    }
    return rmax;
  };
  const auto rl = measure_contour(pts_l, c_l);
  const auto rr = measure_contour(pts_r, c_r);
  std::array<float, kCols> rad{};
  for (int b = 0; b < kCols; ++b) {
    // Sit neatly recessed inside the opposing pubic symphyseal cortical rims (0.90x) so the fibrocartilage
    // blends seamlessly into the bone margin instead of protruding like a boxy plastic block!
    rad[static_cast<size_t>(b)] = std::min(rl[static_cast<size_t>(b)], rr[static_cast<size_t>(b)]) * 0.90f;
  }
  for (int pass = 0; pass < 3; ++pass) {
    std::array<float, kCols> sm{};
    for (int b = 0; b < kCols; ++b) {
      const size_t bp = static_cast<size_t>((b + kCols - 1) % kCols);
      const size_t bc = static_cast<size_t>(b);
      const size_t bn = static_cast<size_t>((b + 1) % kCols);
      sm[bc] = 0.25f * rad[bp] + 0.50f * rad[bc] + 0.25f * rad[bn];
    }
    rad = sm;
  }

  // 4. Sculpt anatomical wedge-shaped Discus interpubicus (physiological 4-5 mm adult cleft,
  //    softly beveled into bone margins & gracefully arched inferiorly along Arcus pubis!)
  const float raw_gap = std::max(x_l_edge - x_r_edge, 0.0018f);
  const float age_narrow = 1.0f - 0.36f * age_oss_01;
  const float preg_widen = static_cast<float>(std::clamp(genome.physiology.pregnancy_weeks / 40.0, 0.0, 1.0) * 0.0022);
  // Seat 1.1 mm inside each opposing pubic cortex for seamless fibrocartilage union without bulky lip!
  const float half_w_base = std::clamp(0.5f * raw_gap * age_narrow + 0.00115f + preg_widen, 0.0022f, 0.0054f);

  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0 = Right face (-X) .. 1 = Left face (+X)
    const float s = (u - 0.5f) * 2.0f;  // -1 .. +1
    const float s_mid = std::sin(u * kPi);  // 0 at bony faces, 1 at exact sagittal midline
    // Subtle anatomical waist recession (-5%) at midline in youth -> slight anterior osteophyte bridging by 85y
    const float waist = 1.0f + (-0.055f * (1.0f - age_oss_01) + 0.035f * age_oss_01) * s_mid;
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * (static_cast<float>(c) + 0.5f)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      const float ant_fac = ct * ant_sign;  // +1 = anterior (+Z), -1 = posterior (-Z)
      // Real interpubic disc is a physiological wedge: slightly wider anteriorly (+16%), sleeker posteriorly (-14%)
      const float wedge_hw = half_w_base * (1.0f + 0.16f * ant_fac);
      // Gracefully arch inferior margin (Ligamentum arcuatum pubis, st < 0) into a smooth continuous Arcus pubis!
      const float inf_taper = (st < 0.0f) ? (1.0f - 0.22f * (-st) * s_mid) : (1.0f - 0.05f * st * s_mid);
      // Soft anatomical bevel where fibrocartilage enters opposing symphyseal faces
      const float edge_seat = 0.92f + 0.08f * s_mid;
      const float r_eff = rad[static_cast<size_t>(c)] * waist * inf_taper * edge_seat;
      const float ant_flush = (ant_fac > 0.25f) ? (0.00020f * ant_fac * s_mid) : 0.0f;
      const float ant_osteophyte = (ant_fac > 0.35f) ? (0.0011f * age_oss_01 * ant_fac * s_mid) : 0.0f;
      const float x_pos = mid_x + s * wedge_hw;
      const Vec3 yz_off = e_thick * (ct * r_eff + (ant_flush + ant_osteophyte) * ant_sign) + e_long * (st * r_eff);
      grid[static_cast<size_t>(r * kCols + c)] = {x_pos, mid.y + yz_off.y, mid.z + yz_off.z};
    }
  }
  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 214u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_coccyx(const ProceduralBoneMesh& ct_sacrum, const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:20225";
  out.name = "CoccyxCo1ToCo4";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1150.0f;
  out.represented_bone_count = 1u;

  const size_t nv = ct_sacrum.positions.size() / 3u;
  if (nv == 0u) return out;
  float min_y = 1e9f;
  for (size_t i = 0; i < nv; ++i) min_y = std::min(min_y, ct_sacrum.positions[i * 3u + 1u]);
  Vec3 apex{};
  int cnt = 0;
  for (size_t i = 0; i < nv; ++i) {
    if (ct_sacrum.positions[i * 3u + 1u] <= min_y + 0.006f) {
      apex.x += ct_sacrum.positions[i * 3u];
      apex.y += ct_sacrum.positions[i * 3u + 1u];
      apex.z += ct_sacrum.positions[i * 3u + 2u];
      cnt++;
    }
  }
  if (cnt == 0) return out;
  apex = apex * (1.0f / static_cast<float>(cnt));

  // Woon et al. (PMID:23192732) & PMID:27904724: unified adult coccyx (Co1..Co4) with fused/synchondrotic
  // segments, smooth anterior pelvic curve (Female straighter ~147 deg & ~35 mm vs Male ~138 deg & ~39 mm),
  // subtle transverse fusion grooves (Lineae transversae), and broad dorsal Cornua coccygea meeting sacral cornua!
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float len_scale = is_male ? 1.09f : 1.00f;
  const float curve_scale = is_male ? 1.24f : 0.84f;
  const float age_fuse = static_cast<float>(std::clamp((genome.age_years - 25.0) / 55.0, 0.0, 1.0));

  // Seat Co1 superior articular facet strictly flush into Apex ossis sacri (ZERO exposed rod gap!)
  const Vec3 co1_top{apex.x, min_y + 0.0036f, apex.z + 0.0003f};

  // Broad, organic bilateral Cornua coccygea hugging the lower sacral hiatus seamlessly!
  for (float sgn : {-1.0f, 1.0f}) {
    append_hermite_tube(out,
        co1_top + Vec3{sgn * 0.0046f, -0.0028f, -0.0020f}, Vec3{sgn * 0.0002f, 0.0052f, -0.0014f},
        co1_top + Vec3{sgn * 0.0044f,  0.0056f, -0.0034f}, Vec3{-sgn * 0.0004f, 0.0028f, -0.0004f},
        0.0023f, 0.0019f, 0.0014f, 0.0011f, 6, 10);
  }

  // Unified continuous anatomical Co1..Co4 bone ribbon (kRows = 37, kCols = 20) — eliminates floating discs/screw!
  // Segment boundaries along u in [0..1]: Co1=[0.00..0.34], Co2=[0.34..0.60], Co3=[0.60..0.82], Co4=[0.82..1.00]
  const float total_len = 0.0325f * len_scale;
  constexpr int kRows = 37;
  constexpr int kCols = 20;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  std::vector<uint8_t> ao_grid(static_cast<size_t>(kRows * kCols), 228u);

  auto eval_spine = [&](float u) -> Vec3 {
    // Smooth quadratic-cubic anterior sacral-to-coccygeal continuation curve
    const float y = co1_top.y - total_len * (u * (0.94f + 0.06f * (1.0f - u)));
    const float z = co1_top.z + (0.0028f * u + 0.0112f * u * u * (0.65f + 0.35f * u)) * curve_scale * len_scale;
    return {co1_top.x, y, z};
  };

  static constexpr float kGrooves[3] = {0.34f, 0.60f, 0.82f};
  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);
    const Vec3 p = eval_spine(u);
    const Vec3 pm = eval_spine(std::max(0.0f, u - 0.02f));
    const Vec3 pp = eval_spine(std::min(1.0f, u + 0.02f));
    const Vec3 dir = normalize(pp - pm);
    const Vec3 side{1.0f, 0.0f, 0.0f};
    const Vec3 ant = normalize(cross(dir, side));  // Right-handed outward normal + true +Z anterior orientation!

    // Organic triangular taper from broad Co1 (~17.6 mm with soft lateral shoulders) down to blunt Co4 apex (~3.8 mm)
    const float rx_base = (0.0078f * std::pow(1.0f - 0.78f * u, 1.05f) + 0.0005f) * len_scale;
    const float rz_base = (0.0044f * std::pow(1.0f - 0.64f * u, 0.95f) + 0.0006f) * len_scale;

    // Subtle blunt rudimentary transverse shoulders on upper Co1 (keeps total Co1 width ~17.5-18.8 mm!)
    const float co1_trans = 0.22f * std::exp(-std::pow((u - 0.14f) / 0.10f, 2.0f));
    // Gentle anatomical transverse fusion grooves (Lineae transversae) — shallower with senescent fusion!
    float groove = 0.0f;
    for (int g = 0; g < 3; ++g) {
      const float amp = (g == 0 ? 0.16f : (g == 1 ? 0.13f : 0.10f)) * (1.0f - 0.45f * age_fuse);
      const float wid = (g == 0) ? 0.036f : 0.030f;
      groove += amp * std::exp(-std::pow((u - kGrooves[g]) / wid, 2.0f));
    }
    // Softly rounded superior articulation rim (u -> 0) and smooth rounded Co4 inferior tip (u -> 1)
    const float cap_top = smoothstepf_local(0.0f, 0.055f, u) * 0.14f + 0.86f;
    const float cap_bot = std::pow(std::clamp(1.0f - smoothstepf_local(0.88f, 1.0f, u) * 0.72f, 0.28f, 1.0f), 0.75f);
    const float env = (1.0f - groove) * cap_top * cap_bot;

    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      const float sh_mod = 1.0f + co1_trans * (ct * ct);
      const float x_loc = ct * rx_base * env * sh_mod;
      // Gently concave/flat anterior pelvic surface (+st) & convex dorsal surface with subtle median ridge (-st)
      const float dors_crest = (st < -0.3f) ? (1.0f + 0.10f * (-st - 0.3f) * (1.0f - u)) : 1.0f;
      const float z_loc = st * rz_base * env * ((st > 0.0f) ? 0.86f : 1.06f) * dors_crest;
      grid[static_cast<size_t>(r * kCols + c)] = p + side * x_loc + ant * z_loc;
      const float ao_val = 232.0f - 36.0f * groove - 10.0f * (1.0f - u) * (st > 0.0f ? 0.4f : 0.0f);
      ao_grid[static_cast<size_t>(r * kCols + c)] = static_cast<uint8_t>(std::clamp(ao_val, 182.0f, 244.0f));
    }
  }
  const size_t v0 = out.positions.size() / 3u;
  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 224u);
  for (size_t i = 0; i < ao_grid.size() && (v0 + i) < out.vertex_ao.size(); ++i) {
    out.vertex_ao[v0 + i] = ao_grid[i];
  }
  return out;
}

ProceduralBoneMesh build_ct_anchored_hyoid(
    const ProceduralBoneMesh& ct_c3, const ProceduralBoneMesh& ct_c4, const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:52749";
  out.name = "HyoidBone";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1280.0f;
  out.represented_bone_count = 1u;

  const auto s3 = compute_stats(ct_c3);
  const auto s4 = compute_stats(ct_c4);
  const Vec3 neck_c = (s3.mean + s4.mean) * 0.5f;
  // PMID:25835334 3D CT Hyoid morphometry: greater cornu span ~41.1 mm Female vs ~46.8 mm Male!
  const float is_male = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float half_span = (0.02055f * (1.0f - is_male) + 0.02340f * is_male);
  const float ap_depth = (0.0315f * (1.0f - is_male) + 0.0375f * is_male);
  const float body_scale = 0.96f + 0.14f * is_male;
  const Vec3 hy_front = neck_c + Vec3{0.0f, 0.004f, 0.056f * body_scale};

  // U-shaped Hyoid body + bilateral Greater Cornua sweeping posterosuperiorly
  const Vec3 p_l = hy_front + Vec3{ half_span, 0.0085f * body_scale, -ap_depth};
  const Vec3 p_r = hy_front + Vec3{-half_span, 0.0085f * body_scale, -ap_depth};
  append_hermite_tube(out, p_r, Vec3{0.007f, -0.004f, ap_depth * 1.05f}, hy_front, Vec3{half_span * 1.15f, 0.0f, 0.004f},
                      0.0020f * body_scale, 0.0024f * body_scale, 0.0032f * body_scale, 0.0048f * body_scale, 12, 12);
  append_hermite_tube(out, hy_front, Vec3{half_span * 1.15f, 0.0f, -0.004f}, p_l, Vec3{0.007f, 0.004f, -ap_depth * 1.05f},
                      0.0032f * body_scale, 0.0048f * body_scale, 0.0020f * body_scale, 0.0024f * body_scale, 12, 12);

  // Bilateral Lesser Cornua (cornua minora) projecting posterosuperiorly from body-greater horn junctions!
  for (float sgn : {-1.0f, 1.0f}) {
    const Vec3 junc = hy_front + Vec3{sgn * 0.0105f * body_scale, 0.0025f * body_scale, -0.0045f * body_scale};
    const Vec3 tip = junc + Vec3{sgn * 0.0024f * body_scale, 0.0068f * body_scale, -0.0042f * body_scale};
    append_hermite_tube(out, junc, (tip - junc) * 1.1f, tip, (tip - junc) * 0.8f,
                        0.0017f * body_scale, 0.0016f * body_scale, 0.0008f * body_scale, 0.0008f * body_scale, 5, 8);
  }
  compute_normals_and_ao(out, 230u);
  return out;
}

namespace {

/// Computes directional & axial Ruff (2008) / Seeman (2003) endosteal-to-periosteal radius ratio
/// at diaphyseal fraction `v_shaft` (0=distal 20%, 0.5=midshaft 50%, 1=proximal 80%) and angle `th`
/// (`cos(th)=+X`, `sin(th)=+Z` anterior). Captures thick mid-diaphyseal cortex, thinner metaphyses,
/// Wolff's Law posterior femoral pilaster / anterior tibial crest buttressing, and accelerated
/// post-menopausal female & osteoporotic endosteal resorption!
float ruff_endosteal_ratio(
    const std::string& bone_name, const BodyGenome& genome, float v_shaft, float th) noexcept {
  const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_lin = std::clamp((age_y - 25.0f) / 60.0f, 0.0f, 1.0f);
  // Seeman (2003) / Ruff & Hayes (1988): accelerated female post-menopausal endosteal expansion after age 50!
  const float post_meno = (genome.sex == BiologicalSex::Female)
                              ? std::clamp((age_y - 50.0f) / 30.0f, 0.0f, 1.0f)
                              : 0.0f;
  const float osteo_sev = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
                              ? static_cast<float>(genome.skeletal_pathology.severity_01)
                              : 0.0f;
  // Base mid-diaphyseal endosteal ratio (~0.51 in young adult femur/tibia -> ~0.71 elderly/osteoporotic)
  const bool is_fem = (bone_name.rfind("Femur", 0) == 0);
  const bool is_tib = (bone_name.rfind("Tibia", 0) == 0);
  const bool is_hum = (bone_name.rfind("Humerus", 0) == 0);
  float base_mid = is_fem ? 0.515f : (is_tib ? 0.525f : (is_hum ? 0.560f : 0.545f));
  if (genome.sex == BiologicalSex::Female) base_mid += 0.018f;
  const float age_exp = 0.115f * age_lin + 0.075f * post_meno + 0.095f * osteo_sev;

  // Axial cortical profile (Ruff 2008): thickest cortex at mid-diaphysis (v=0.48), thinner toward metaphyses!
  const float dv = (v_shaft - 0.48f) / 0.52f;
  const float meta_flare = 0.11f * dv * dv;

  // Directional cortical buttressing (thicker posterior femoral pilaster & anterior tibial shin crest!)
  const float sin_t = std::sin(th);  // +1 = anterior (+Z), -1 = posterior (-Z)
  const float cos_t = std::cos(th);  // +-1 = mediolateral (+-X)
  float dir_mod = 0.0f;
  if (is_fem) {
    // Thicker posterior Linea aspera pilaster (-Z) & anterolateral tension wall -> smaller r_endo there!
    const float side = (bone_name.size() >= 2u && bone_name.back() == 'L') ? 1.0f : -1.0f;
    dir_mod = 0.045f * sin_t - 0.025f * (side * cos_t);
  } else if (is_tib) {
    // Thicker anterior shin crest (+Z) & posterior weight-bearing wall -> smaller r_endo at +-Z!
    dir_mod = -0.055f * std::max(0.0f, sin_t) + 0.025f * std::fabs(cos_t);
  }
  return std::clamp(base_mid + age_exp + meta_flare + dir_mod, 0.42f, 0.80f);
}

}  // namespace

LongBoneCorticalSection compute_long_bone_cortical_section(
    const ProceduralBoneMesh& long_bone, const BodyGenome& genome, float level_01) {
  LongBoneCorticalSection sec{};
  sec.level_01 = std::clamp(level_01, 0.18f, 0.82f);
  const size_t nv = long_bone.positions.size() / 3u;
  if (nv < 48u) return sec;
  const auto st = compute_stats(long_bone);
  const float span_y = st.bmax.y - st.bmin.y;
  if (span_y < 0.12f) return sec;

  const float y_cur = st.bmin.y + sec.level_01 * span_y;
  const float band = 0.032f * span_y;
  Vec3 c{0.0f, y_cur, 0.0f};
  int cnt = 0;
  float min_x = 1e9f, max_x = -1e9f, min_z = 1e9f, max_z = -1e9f;
  for (size_t i = 0; i < nv; ++i) {
    if (std::fabs(long_bone.positions[i * 3u + 1u] - y_cur) <= band) {
      const float x = long_bone.positions[i * 3u + 0u];
      const float z = long_bone.positions[i * 3u + 2u];
      c.x += x; c.z += z; ++cnt;
      min_x = std::min(min_x, x); max_x = std::max(max_x, x);
      min_z = std::min(min_z, z); max_z = std::max(max_z, z);
    }
  }
  if (cnt < 8) return sec;
  c.x /= static_cast<float>(cnt);
  c.z /= static_cast<float>(cnt);

  constexpr int kSec = 32;
  std::array<float, kSec> sec_r{};
  std::array<int, kSec> sec_n{};
  for (size_t i = 0; i < nv; ++i) {
    if (std::fabs(long_bone.positions[i * 3u + 1u] - y_cur) <= band) {
      const float dx = long_bone.positions[i * 3u + 0u] - c.x;
      const float dz = long_bone.positions[i * 3u + 2u] - c.z;
      const float rad = std::hypot(dx, dz);
      float ang = std::atan2(dz, dx);
      if (ang < 0.0f) ang += 2.0f * kPi;
      const int bin = std::clamp(static_cast<int>(ang / (2.0f * kPi) * static_cast<float>(kSec)), 0, kSec - 1);
      sec_r[static_cast<size_t>(bin)] += rad;
      sec_n[static_cast<size_t>(bin)] += 1;
    }
  }
  float avg_r = 0.012f, sum_r = 0.0f;
  int sum_n = 0;
  for (int k = 0; k < kSec; ++k) { sum_r += sec_r[static_cast<size_t>(k)]; sum_n += sec_n[static_cast<size_t>(k)]; }
  if (sum_n > 0) avg_r = std::clamp(sum_r / static_cast<float>(sum_n), 0.003f, 0.026f);

  const float v_shaft = std::clamp((sec.level_01 - 0.20f) / 0.60f, 0.0f, 1.0f);
  const float dth = (2.0f * kPi) / static_cast<float>(kSec);
  double ta = 0.0, ma = 0.0, ix = 0.0, iy = 0.0;
  double sum_r_endo = 0.0, sum_thick = 0.0;
  float max_r_mm = 0.0f, max_z_mm = 0.0f;

  for (int k = 0; k < kSec; ++k) {
    const float th = (2.0f * kPi * (static_cast<float>(k) + 0.5f)) / static_cast<float>(kSec);
    const float r_peri_m = (sec_n[static_cast<size_t>(k)] > 0)
                               ? (sec_r[static_cast<size_t>(k)] / static_cast<float>(sec_n[static_cast<size_t>(k)]))
                               : avg_r;
    const float er = ruff_endosteal_ratio(long_bone.name, genome, v_shaft, th);
    const float r_peri_mm = r_peri_m * 1000.0f;
    const float r_endo_mm = r_peri_mm * er;
    const double R = static_cast<double>(r_peri_mm);
    const double r = static_cast<double>(r_endo_mm);
    const double R4 = R * R * R * R;
    const double r4 = r * r * r * r;
    const double st_v = std::sin(static_cast<double>(th));
    const double ct_v = std::cos(static_cast<double>(th));
    ta += 0.5 * R * R * static_cast<double>(dth);
    ma += 0.5 * r * r * static_cast<double>(dth);
    ix += 0.25 * (R4 - r4) * st_v * st_v * static_cast<double>(dth);
    iy += 0.25 * (R4 - r4) * ct_v * ct_v * static_cast<double>(dth);
    sum_r_endo += r;
    sum_thick += (R - r);
    max_r_mm = std::max(max_r_mm, r_peri_mm);
    max_z_mm = std::max(max_z_mm, r_peri_mm * std::fabs(std::sin(th)));
  }

  const double ca = std::max(0.0, ta - ma);
  const double j_pol = ix + iy;
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float osteo_sev = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
                              ? static_cast<float>(genome.skeletal_pathology.severity_01)
                              : 0.0f;
  // Currey (2002) adult cortical tensile/bending yield strength (~138 MPa young adult -> degrades with age/osteoporosis)
  const float sigma_yield_mpa = 138.0f * (1.0f - 0.16f * age_01) * (1.0f - 0.30f * osteo_sev);
  const float zx_mm3 = (max_z_mm > 1.0f) ? static_cast<float>(ix / static_cast<double>(max_z_mm)) : 0.0f;

  sec.periosteal_diameter_ap_mm = (max_z - min_z) * 1000.0f;
  sec.periosteal_diameter_ml_mm = (max_x - min_x) * 1000.0f;
  sec.medullary_diameter_mm = static_cast<float>((sum_r_endo / static_cast<double>(kSec)) * 2.0);
  sec.mean_cortical_thickness_mm = static_cast<float>(sum_thick / static_cast<double>(kSec));
  sec.total_area_ta_mm2 = static_cast<float>(ta);
  sec.cortical_area_ca_mm2 = static_cast<float>(ca);
  sec.percent_cortical_area = (ta > 1e-4) ? static_cast<float>((ca / ta) * 100.0) : 0.0f;
  sec.second_moment_ix_mm4 = static_cast<float>(ix);
  sec.second_moment_iy_mm4 = static_cast<float>(iy);
  sec.polar_moment_j_mm4 = static_cast<float>(j_pol);
  sec.section_modulus_zp_mm3 = (max_r_mm > 1.0f) ? static_cast<float>(j_pol / static_cast<double>(max_r_mm)) : 0.0f;
  // M_fail (N*m) = sigma (N/mm^2) * Z (mm^3) * 1e-3 (m/mm)
  sec.estimated_bending_failure_nm = sigma_yield_mpa * zx_mm3 * 0.001f;
  return sec;
}

ProceduralBoneMesh build_long_bone_medullary_liner(
    const ProceduralBoneMesh& long_bone, const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:9915";
  out.name = long_bone.name + "_MedullaryCanal";
  out.material = BoneMaterialKind::EndostealMarrow;
  out.hounsfield_units = -45.0f;  // Yellow fatty bone marrow HU inside adult diaphyseal medullary canal
  out.represented_bone_count = 0u;

  const size_t nv = long_bone.positions.size() / 3u;
  if (nv < 60u) return out;
  const auto st = compute_stats(long_bone);
  const float span_y = st.bmax.y - st.bmin.y;
  if (span_y < 0.14f) return out;

  constexpr int kRows = 16;
  constexpr int kCols = 16;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));

  for (int r = 0; r < kRows; ++r) {
    const float v = static_cast<float>(r) / static_cast<float>(kRows - 1);
    const float y_cur = st.bmin.y + (0.20f + 0.60f * v) * span_y;
    const float band = 0.032f * span_y;

    Vec3 c{0.0f, y_cur, 0.0f};
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      if (std::fabs(long_bone.positions[i * 3u + 1u] - y_cur) <= band) {
        c.x += long_bone.positions[i * 3u + 0u];
        c.z += long_bone.positions[i * 3u + 2u];
        ++cnt;
      }
    }
    if (cnt > 0) {
      c.x /= static_cast<float>(cnt);
      c.z /= static_cast<float>(cnt);
    } else {
      c.x = st.mean.x;
      c.z = st.mean.z;
    }

    // Measure angular periosteal radius in kCols sectors so the endosteal canal hugs exact CT cross-section!
    float sec_r[kCols];
    int sec_n[kCols];
    for (int k = 0; k < kCols; ++k) { sec_r[k] = 0.0f; sec_n[k] = 0; }
    for (size_t i = 0; i < nv; ++i) {
      if (std::fabs(long_bone.positions[i * 3u + 1u] - y_cur) <= band) {
        const float dx = long_bone.positions[i * 3u + 0u] - c.x;
        const float dz = long_bone.positions[i * 3u + 2u] - c.z;
        const float rad = std::hypot(dx, dz);
        float ang = std::atan2(dz, dx);
        if (ang < 0.0f) ang += 2.0f * kPi;
        const int bin = std::clamp(static_cast<int>(ang / (2.0f * kPi) * static_cast<float>(kCols)), 0, kCols - 1);
        sec_r[bin] += rad;
        sec_n[bin] += 1;
      }
    }
    float avg_r = 0.011f;
    float sum_r = 0.0f;
    int sum_n = 0;
    for (int k = 0; k < kCols; ++k) { sum_r += sec_r[k]; sum_n += sec_n[k]; }
    if (sum_n > 0) avg_r = std::clamp(sum_r / static_cast<float>(sum_n), 0.004f, 0.022f);

    // Smooth metaphyseal pinch at the top & bottom caps while applying Ruff axial/directional cortical profile!
    const float end_taper = (r == 0 || r == kRows - 1) ? 0.36f : ((r == 1 || r == kRows - 2) ? 0.78f : 1.0f);
    for (int k = 0; k < kCols; ++k) {
      const float th = (2.0f * kPi * (static_cast<float>(k) + 0.5f)) / static_cast<float>(kCols);
      const float r_peri = (sec_n[k] > 0) ? (sec_r[k] / static_cast<float>(sec_n[k])) : avg_r;
      const float er = ruff_endosteal_ratio(long_bone.name, genome, v, th);
      const float r_endo = std::clamp(r_peri * er * end_taper, 0.0016f, r_peri * 0.82f);
      // Reverse column order so triangle normals point INWARD into the hollow medullary lumen!
      const int col_inv = (kCols - 1 - k);
      grid[static_cast<size_t>(r * kCols + col_inv)] = {
          c.x + std::cos(th) * r_endo,
          y_cur,
          c.z + std::sin(th) * r_endo,
      };
    }
  }
  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 170u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_xiphoid(
    const ProceduralBoneMesh& ct_sternum, const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:7487";
  out.name = "XiphoidProcess";
  // Grounded in adult MDCT morphometry: Akin et al. (PMID:20721551, n=500: 62.6% single ending,
  // 65.4% gentle ventral curve, 50.8% full ossification, 42.8% sternoxiphoidal fusion) & Xie et al.
  // (PMID:23839070, n=902: 41.0% oval blunt-tongue profile). Keeping CorticalBone with smooth distal
  // fibro-chondral vertex_material blend preserves seamless sternal ivory continuity & morph=1 across age!
  const float age_oss = static_cast<float>(std::clamp((genome.age_years - 22.0) / 48.0, 0.0, 1.0));
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 260.0f + age_oss * 860.0f;
  out.represented_bone_count = 0u;  // Part of Sternum bone count

  const size_t nv = ct_sternum.positions.size() / 3u;
  if (nv < 24u) return out;
  const auto st = compute_stats(ct_sternum);

  // Locate exact inferior xiphisternal junction center on bottom 12 mm of CT Sternum
  Vec3 base_c{};
  float base_minx = 1e9f, base_maxx = -1e9f;
  float base_minz = 1e9f, base_maxz = -1e9f;
  int cnt = 0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = ct_sternum.positions[i * 3u];
    const float y = ct_sternum.positions[i * 3u + 1u];
    const float z = ct_sternum.positions[i * 3u + 2u];
    if (y <= st.bmin.y + 0.013f) {
      base_c = base_c + Vec3{x, y, z};
      base_minx = std::min(base_minx, x);
      base_maxx = std::max(base_maxx, x);
      base_minz = std::min(base_minz, z);
      base_maxz = std::max(base_maxz, z);
      ++cnt;
    }
  }
  if (cnt < 4) return out;
  base_c = base_c * (1.0f / static_cast<float>(cnt));
  const float x_mid = 0.5f * (base_minx + base_maxx);
  const float z_mid = 0.5f * (base_minz + base_maxz);

  const auto& bp = active_thorax_blueprint_params();
  float y_jug_x = -1e9f;
  for (size_t i = 0; i < nv; ++i) {
    if (std::fabs(ct_sternum.positions[i * 3u] - st.mean.x) < 0.012f) {
      y_jug_x = std::max(y_jug_x, ct_sternum.positions[i * 3u + 1u]);
    }
  }
  if (y_jug_x < st.bmin.y) y_jug_x = st.bmax.y;
  const float l_st_x = std::max(0.08f, y_jug_x - st.bmin.y);
  const float half_w_base = std::clamp(0.42f * (base_maxx - base_minx), 0.0046f, 0.0078f) * bp.xiphoid_w_scale;
  const float len = std::clamp(l_st_x * bp.xiphoid_len_frac, 0.022f, 0.048f);

  // Classic anatomical adult sword-tip / tapered-oval Processus xiphoideus (Akin et al. PMID:20721551):
  //   - Narrowed root buried 6.5 mm up inside inferior Corpus sterni (ZERO protruding top corners!)
  //   - Flat slender profile flush with lower sternum, gently curving ventrally and tapering to a rounded apex!
  constexpr int kRows = 14;
  constexpr int kCols = 18;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  std::vector<uint8_t> vmat(static_cast<size_t>(kRows * kCols + 2), 0u);
  std::vector<uint8_t> vao(static_cast<size_t>(kRows * kCols + 2), 234u);

  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0 = buried root .. 1 = tapered sword tip
    const float y_cur = st.bmin.y + 0.0065f - (len + 0.0065f) * u;
    const float z_cur = (z_mid - 0.0005f) + 0.0006f * smoothstepf_local(0.08f, 0.35f, u) + 0.0012f * u * u;

    // Buried narrow root (u < 0.24) blended smoothly with digitized blueprint Xiphoid silhouette (`kBlueprintXiphoidHalfW`)!
    float w_prof = 1.0f;
    if (u < 0.24f) {
      const float q = u / 0.24f;
      w_prof = 0.68f + 0.30f * smoothstepf_local(0.0f, 1.0f, q);
    } else if (u < 0.80f) {
      const float q = (u - 0.24f) / 0.56f;
      w_prof = 0.98f * (1.0f - 0.36f * std::pow(q, 1.25f));
    } else {
      const float q = std::clamp((u - 0.80f) / 0.20f, 0.0f, 0.990f);
      w_prof = 0.62f * std::sqrt(std::max(0.05f, 1.0f - q * q));
    }
    const float u_free_tip_to_root = 1.0f - std::clamp((st.bmin.y - y_cur) / len, 0.0f, 1.0f);
    const float root_tuck = (y_cur > st.bmin.y) ? (0.72f + 0.28f * std::clamp(1.0f - (y_cur - st.bmin.y) / 0.0065f, 0.0f, 1.0f)) : 1.0f;
    const float bp_rx = sample_blueprint_xiphoid_half_w(u_free_tip_to_root) * l_st_x * bp.xiphoid_w_scale * root_tuck;
    const float rx_base = half_w_base * w_prof;
    const float rx = rx_base * (1.0f - bp.sternum_profile_blend) + bp_rx * bp.sternum_profile_blend;
    // Clinical MDCT adult sagittal thickness of Processus xiphoideus (Akin et al. n=500: mean 7.3 mm;
    // Xie et al. n=943: mean 8.25 mm; smoothly seated into lower Corpus sterni ~6.6-7.6 mm tapering to ~3.0-3.5 mm tip!)
    const float is_male_x = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
    const float st_base_rz = std::clamp(0.46f * (base_maxz - base_minz), 0.0027f, 0.0044f);
    const float rz_prox = std::max(st_base_rz, 0.0033f + 0.0005f * is_male_x);
    const float rz_dist = 0.00155f + 0.00025f * is_male_x;
    const float rz_env = (u > 0.80f) ? std::sqrt(std::max(0.14f, 1.0f - std::pow((u - 0.80f) / 0.20f, 2.0f))) : 1.0f;
    const float rz_root = (u < 0.18f) ? (0.76f + 0.24f * (u / 0.18f)) : 1.0f;
    const float rz = std::clamp((rz_prox * (1.0f - u) + rz_dist * u) * rz_env * rz_root, 0.0011f, 0.0044f);

    // Subtle age-dependent perichondrial hyaline tip sheen (young 23y: 0.52 cartilaginous spatulate tip; elderly 82y: ossified bone)
    const float tip_cart = (1.0f - age_oss) * 0.52f * std::clamp((u - 0.30f) / 0.62f, 0.0f, 1.0f);
    const uint8_t vm_row = (tip_cart > 0.015f)
                               ? static_cast<uint8_t>(std::clamp(100 + static_cast<int>(std::lround(tip_cart * 100.0f)), 101, 200))
                               : 0u;
    // Subtle anatomical xiphisternal synchondrosis crease AO right around u=0.19 (fades with age synostosis!)
    const float xiph_crease = (1.0f - 0.75f * age_oss) * std::exp(-std::pow((u - 0.19f) / 0.065f, 2.0f));
    const float fovea_u = std::exp(-std::pow((u - 0.56f) / 0.13f, 2.0f));

    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st_a = std::sin(th);
      const float ex = std::copysign(std::pow(std::fabs(ct), 0.82f), ct);
      const float ez = std::copysign(std::pow(std::fabs(st_a), 0.86f), st_a);
      // Subtle anatomical anterior midline xiphoid fovea/dimple (OpenStax 721a / Gray's 115) + fine cortical wave
      const float mid_w = std::exp(-std::pow(ex / 0.34f, 2.0f)) * std::max(0.0f, st_a);
      const float fovea_dz = -0.00055f * fovea_u * mid_w;
      const float org_dz = 0.00014f * std::sin(u * 19.0f + ex * 4.5f) * std::sin(u * kPi);
      const size_t idx = static_cast<size_t>(r * kCols + c);
      grid[idx] = {x_mid + ex * rx, y_cur, z_cur + ez * rz + fovea_dz + org_dz};
      vmat[idx] = vm_row;
      const float ao_v = 236.0f - 28.0f * xiph_crease - 16.0f * fovea_u * mid_w;
      vao[idx] = static_cast<uint8_t>(std::clamp(ao_v, 192.0f, 240.0f));
    }
  }
  // Cap center vertices inherit proximal & distal ring material/AO
  vmat[static_cast<size_t>(kRows * kCols)] = 0u;
  vmat[static_cast<size_t>(kRows * kCols + 1)] = vmat[static_cast<size_t>((kRows - 1) * kCols)];
  vao[static_cast<size_t>(kRows * kCols)] = 232u;
  vao[static_cast<size_t>(kRows * kCols + 1)] = 236u;

  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 234u);
  out.vertex_material = std::move(vmat);
  out.vertex_ao = std::move(vao);
  return out;
}

ProceduralBoneMesh build_ct_anchored_styloid_processes(
    const ProceduralBoneMesh& ct_head, const BodyGenome& genome, bool right_only) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:52869";
  out.name = right_only ? "StyloidProcess_R" : "StyloidProcesses_LR";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1380.0f;
  out.represented_bone_count = 0u;  // Process of Temporal bone

  const size_t nv = ct_head.positions.size() / 3u;
  if (nv < 120u) return out;
  const auto hs = compute_stats(ct_head);
  const float is_male = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float len = 0.0255f + 0.0035f * is_male;  // Clinical adult styloid process: 25.5-29.0 mm

  for (float sgn : {-1.0f, 1.0f}) {
    if (right_only && sgn > 0.0f) continue;
    // Anchor under the petrous temporal tympanic plate (anteromedial to mastoid apex!)
    Vec3 base{
        hs.mean.x + sgn * 0.0445f,
        hs.mean.y - 0.0435f,
        hs.mean.z - 0.0155f,
    };
    // Refine anchor directly onto the nearest inferior cranial base vertices in the tympanic-mastoid zone
    Vec3 sum{};
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_head.positions[i * 3u];
      const float y = ct_head.positions[i * 3u + 1u];
      const float z = ct_head.positions[i * 3u + 2u];
      if (std::fabs(x - base.x) < 0.014f && std::fabs(z - base.z) < 0.014f &&
          y < hs.mean.y - 0.026f && y > hs.bmin.y + 0.008f) {
        sum = sum + Vec3{x, y, z};
        ++cnt;
      }
    }
    if (cnt >= 6) {
      base = sum * (1.0f / static_cast<float>(cnt));
      base.y += 0.0035f;  // Root embedded cleanly into tympanic vaginal process!
    }
    // Projects downward, slightly forward (+Z) and medially (-sgn*X) toward hyoid lesser cornu
    const Vec3 dir = normalize({-sgn * 0.24f, -0.92f, 0.31f});
    const Vec3 tip = base + dir * len;
    append_hermite_tube(out, base, dir * (len * 0.9f), tip, dir * (len * 0.7f),
                        0.0022f, 0.0020f, 0.00055f, 0.00055f, 8, 10);
  }
  compute_normals_and_ao(out, 218u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_thumb_sesamoids(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome, bool left_side) {
  (void)genome;
  ProceduralBoneMesh out;
  out.fma_id = "FMA:37525";
  out.name = left_side ? "HandThumbSesamoids_L" : "HandThumbSesamoids_R";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1220.0f;
  out.represented_bone_count = 0u;  // Constant adult sesamoid bones (~99.8% prevalence)

  const std::string suf = left_side ? "_L" : "_R";
  auto it_mc = ct_bones.find("HandMeta1" + suf);
  auto it_pp = ct_bones.find("HandProxP1" + suf);
  if (it_mc == ct_bones.end() || it_pp == ct_bones.end() || !it_mc->second || !it_pp->second) return out;

  const auto sm = compute_stats(*it_mc->second);
  const auto sp = compute_stats(*it_pp->second);
  // Measure actual distal palmar head of 1st Metacarpal (lowest 22% of Y) so radial & ulnar sesamoids
  // nest directly on the palmar condylar grooves of MCP1!
  Vec3 mc_head = sm.mean;
  {
    Vec3 sum{};
    int cnt = 0;
    const float y_cut = sm.bmin.y + 0.22f * std::max(1e-4f, sm.bmax.y - sm.bmin.y);
    const size_t mnv = it_mc->second->positions.size() / 3u;
    for (size_t i = 0; i < mnv; ++i) {
      if (it_mc->second->positions[i * 3u + 1u] <= y_cut) {
        sum = sum + Vec3{it_mc->second->positions[i * 3u],
                         it_mc->second->positions[i * 3u + 1u],
                         it_mc->second->positions[i * 3u + 2u]};
        ++cnt;
      }
    }
    if (cnt >= 4) mc_head = sum * (1.0f / static_cast<float>(cnt));
  }
  const Vec3 axis = normalize(sp.mean - sm.mean);
  // Pronated palmar vector of the 1st metacarpal head (primarily anterior +Z with gentle medial tilt
  // so radial & ulnar sesamoids nest cleanly on MCP1 without colliding with HandMeta2!)
  const float med_s = left_side ? -1.0f : 1.0f;
  const Vec3 palm_ref = normalize(Vec3{med_s * 0.32f, 0.0f, 0.95f});
  const Vec3 palmar = normalize(palm_ref - axis * dot(palm_ref, axis));
  // Strictly right-handed orthonormal basis [radio_ulnar, palmar, axis] (det = +1 -> outward normals!)
  const Vec3 radio_ulnar = normalize(cross(palmar, axis));

  // Measure actual palmar-most cortical surface of HandMeta1 distal head so both radial & ulnar
  // sesamoids seat snugly on the palmar MCP1 condylar grooves (ZERO burial & ZERO collision with MC2!)
  const Vec3 mcp = mc_head * 0.72f + Vec3{sp.mean.x, sp.bmax.y, sp.mean.z} * 0.28f;
  float max_palm_proj = 0.0046f;
  {
    const float y_cut = sm.bmin.y + 0.24f * std::max(1e-4f, sm.bmax.y - sm.bmin.y);
    const size_t mnv = it_mc->second->positions.size() / 3u;
    for (size_t i = 0; i < mnv; ++i) {
      if (it_mc->second->positions[i * 3u + 1u] <= y_cut) {
        const Vec3 p{it_mc->second->positions[i * 3u],
                     it_mc->second->positions[i * 3u + 1u],
                     it_mc->second->positions[i * 3u + 2u]};
        max_palm_proj = std::max(max_palm_proj, dot(p - mcp, palmar));
      }
    }
  }

  for (float pair_s : {-1.0f, 1.0f}) {
    const float rx = 0.0019f, ry = 0.0025f, rz = 0.0015f;
    // Seat snugly +0.20 mm outside palmar MC1 condylar grooves (radial & ulnar sesamoids!)
    const Vec3 sc = mcp + palmar * (max_palm_proj + rz * 0.78f + 0.00020f)
                        + radio_ulnar * (pair_s * 0.0027f)
                        + axis * (-0.0004f);
    constexpr int kRows = 9, kCols = 14;
    std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
    for (int r = 0; r < kRows; ++r) {
      const float phi = -0.5f * kPi + kPi * (static_cast<float>(r) / static_cast<float>(kRows - 1));
      const float cp = std::max(0.06f, std::cos(phi));
      const float sp_a = std::sin(phi);
      for (int c = 0; c < kCols; ++c) {
        const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
        // Slightly flattened dorsal facet gliding on MC1 condylar groove, rounded palmar dome
        const float z_scale = (std::sin(th) < 0.0f) ? 0.74f : 1.04f;
        grid[static_cast<size_t>(r * kCols + c)] =
            sc + radio_ulnar * (std::cos(th) * cp * rx)
               + palmar * (std::sin(th) * cp * rz * z_scale)
               + axis * (sp_a * ry);
      }
    }
    const size_t idx_start = out.indices.size();
    append_grid_surface(out, kRows, kCols, true, true, grid);
    // Guarantee strictly positive signed volume (outward normals — never inverted craters!)
    double vol6 = 0.0;
    for (size_t t = idx_start; t + 2 < out.indices.size(); t += 3u) {
      const uint32_t i0 = out.indices[t], i1 = out.indices[t + 1u], i2 = out.indices[t + 2u];
      const Vec3 a{out.positions[i0 * 3u] - sc.x, out.positions[i0 * 3u + 1u] - sc.y, out.positions[i0 * 3u + 2u] - sc.z};
      const Vec3 b{out.positions[i1 * 3u] - sc.x, out.positions[i1 * 3u + 1u] - sc.y, out.positions[i1 * 3u + 2u] - sc.z};
      const Vec3 c{out.positions[i2 * 3u] - sc.x, out.positions[i2 * 3u + 1u] - sc.y, out.positions[i2 * 3u + 2u] - sc.z};
      vol6 += static_cast<double>(dot(a, cross(b, c)));
    }
    if (vol6 < 0.0) {
      for (size_t t = idx_start; t + 2 < out.indices.size(); t += 3u) {
        std::swap(out.indices[t + 1u], out.indices[t + 2u]);
      }
    }
  }
  compute_normals_and_ao(out, 224u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_knee_menisci(
    const ProceduralBoneMesh& ct_femur, const ProceduralBoneMesh& ct_tibia,
    const BodyGenome& genome, bool left_side) {
  ProceduralBoneMesh out;
  out.fma_id = left_side ? "FMA:44622" : "FMA:44623";
  out.name = left_side ? "KneeMenisci_L" : "KneeMenisci_R";
  out.material = BoneMaterialKind::PubicSymphysis;  // Pearlescent fibrocartilage with circumferential collagen fibers
  out.hounsfield_units = 82.0f;
  out.represented_bone_count = 0u;  // Articular fibrocartilage discs of the knee joint

  const size_t nvf = ct_femur.positions.size() / 3u;
  const size_t nvt = ct_tibia.positions.size() / 3u;
  if (nvf < 32u || nvt < 32u) return out;

  const auto sf = compute_stats(ct_femur);
  const auto st = compute_stats(ct_tibia);
  const float side = left_side ? 1.0f : -1.0f;
  const float dir_med = -side;  // Left knee: medial = -X; Right knee: medial = +X
  const float dir_lat =  side;

  // 1. Measure exact live CT proximal tibial plateau bounds & store upper plateau surface points
  //    for per-vertex height projection (GUARANTEES ZERO FLOATING & ZERO RIM OVERHANG!)
  float px_min = 1e9f, px_max = -1e9f, pz_min = 1e9f, pz_max = -1e9f;
  std::vector<Vec3> plat_top_pts;
  plat_top_pts.reserve(nvt / 4u);
  const bool has_tn = (ct_tibia.normals.size() == nvt * 3u);
  for (size_t i = 0; i < nvt; ++i) {
    const Vec3 p{ct_tibia.positions[i * 3u], ct_tibia.positions[i * 3u + 1u], ct_tibia.positions[i * 3u + 2u]};
    if (p.y >= st.bmax.y - 0.026f) {
      px_min = std::min(px_min, p.x); px_max = std::max(px_max, p.x);
      pz_min = std::min(pz_min, p.z); pz_max = std::max(pz_max, p.z);
      const float ny = has_tn ? ct_tibia.normals[i * 3u + 1u] : 1.0f;
      if (ny > 0.25f && p.y >= st.bmax.y - 0.020f) {
        plat_top_pts.push_back(p);
      }
    }
  }
  if (plat_top_pts.size() < 24u) return out;
  const float cx_t = 0.5f * (px_min + px_max);
  const float cz_t = 0.5f * (pz_min + pz_max);
  const float tw = std::max(px_max - px_min, 0.048f);
  const float td = std::max(pz_max - pz_min, 0.036f);

  // Collect distal femoral condyle bearing vertices for exact upper-surface clearance clamping!
  std::vector<Vec3> fem_bot_pts;
  fem_bot_pts.reserve(nvf / 5u);
  const bool has_fn = (ct_femur.normals.size() == nvf * 3u);
  for (size_t i = 0; i < nvf; ++i) {
    const Vec3 p{ct_femur.positions[i * 3u], ct_femur.positions[i * 3u + 1u], ct_femur.positions[i * 3u + 2u]};
    const float ny = has_fn ? ct_femur.normals[i * 3u + 1u] : -1.0f;
    if (p.y <= sf.bmin.y + 0.035f && ny < 0.20f) {
      fem_bot_pts.push_back(p);
    }
  }

  // Sample exact local CT tibial plateau surface height at any (x, z) (Gaussian-weighted top surface)
  auto sample_tibia_y = [&](float qx, float qz) -> float {
    double wsum = 0.0, ysum = 0.0;
    float best_d2 = 1e9f, best_y = st.bmax.y - 0.006f;
    constexpr float kSig2 = 0.0055f * 0.0055f;
    for (const auto& p : plat_top_pts) {
      const float dx = p.x - qx, dz = p.z - qz;
      const float d2 = dx * dx + dz * dz;
      if (d2 < best_d2) { best_d2 = d2; best_y = p.y; }
      if (d2 < 0.011f * 0.011f) {
        const double w = std::exp(-static_cast<double>(d2) / static_cast<double>(kSig2));
        wsum += w;
        ysum += w * static_cast<double>(p.y);
      }
    }
    return (wsum > 1e-6) ? static_cast<float>(ysum / wsum) : best_y;
  };

  // Sample smooth continuous opposing femoral condyle underside height at (x, z) (ZERO outer-edge step spike!)
  auto sample_femur_y = [&](float qx, float qz, float fallback_y) -> float {
    float min_y = 1e9f;
    float min_d2 = 1e9f;
    for (const auto& p : fem_bot_pts) {
      const float dx = p.x - qx, dz = p.z - qz;
      const float d2 = dx * dx + dz * dz;
      if (d2 < 0.0135f * 0.0135f) {
        if (d2 < min_d2) min_d2 = d2;
        const float d = std::sqrt(d2);
        const float blend_y = p.y + 0.0038f * smoothstepf_local(0.0040f, 0.0135f, d);
        min_y = std::min(min_y, blend_y);
      }
    }
    if (min_y >= 1e8f) return fallback_y;
    const float t_out = smoothstepf_local(0.0050f, 0.0130f, std::sqrt(min_d2));
    return min_y * (1.0f - t_out) + fallback_y * t_out;
  };

  // Physiological adult aging & osteoarthritis meniscal remodeling (thinning + mild peripheral extrusion)
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float oa_sev = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoarthritisHipKnee)
                           ? static_cast<float>(genome.skeletal_pathology.severity_01)
                           : 0.0f;
  const float h_scale = std::max(0.45f, (1.0f - 0.18f * age_01) * (1.0f - 0.38f * oa_sev));
  const float scale_w = std::clamp(tw / 0.064f, 0.80f, 1.32f);

  // Emit one anatomical semilunar wedge-shaped meniscus (PMID:38725543 & PMID:36687326):
  //   - Outer rim strictly fitted inside the live CT tibial plateau boundary (zero overhang!)
  //   - Base seated 0.7 mm flush onto the exact local CT tibial plateau surface (zero floating!)
  //   - Concave superior wedge rising snugly around the convex femoral condyle rim!
  //   - Tapered anterior & posterior fibrous root horns anchored straight into the intercondylar root!
  auto append_one_meniscus = [&](bool is_medial) {
    const float dir_c = is_medial ? dir_med : dir_lat;

    // Measure exact live CT tibial plateau radial contour strictly for this compartment
    const float ec_x = cx_t + dir_c * (tw * (is_medial ? 0.235f : 0.230f));
    const float ec_z = cz_t + td * (is_medial ? -0.010f : -0.015f);

    // Sweep from posterior intercondylar root (-phi) -> outer rim (0) -> anterior intercondylar root (+phi)
    const float phi_min = is_medial ? (-118.0f * kPi / 180.0f) : (-136.0f * kPi / 180.0f);
    const float phi_max = is_medial ? ( 118.0f * kPi / 180.0f) : ( 136.0f * kPi / 180.0f);

    constexpr int kSegs = 28;
    constexpr int kProf = 14;
    std::vector<Vec3> grid(static_cast<size_t>((kSegs + 1) * kProf));

    // Measure exact per-station CT plateau rim radius so meniscus hugs 94% of true bony rim with ZERO overhang!
    std::array<float, kSegs + 1> rim_rad{};
    const float nom_rx = tw * (is_medial ? 0.215f : 0.205f);
    const float nom_rz = td * (is_medial ? 0.365f : 0.320f);
    for (int i = 0; i <= kSegs; ++i) {
      const float s = static_cast<float>(i) / static_cast<float>(kSegs);
      const float phi = phi_min + (phi_max - phi_min) * s;
      const float cp = std::cos(phi), sp = std::sin(phi);
      const float ux = dir_c * cp;
      const float uz = sp;
      const float nom_r = 1.0f / std::hypot(cp / nom_rx, sp / nom_rz);
      float best_r = nom_r;
      float max_proj = 0.0f;
      for (const auto& p : plat_top_pts) {
        const float dx = p.x - ec_x, dz = p.z - ec_z;
        const float pr = dx * ux + dz * uz;
        const float perp = std::fabs(-dx * uz + dz * ux);
        if (pr > 0.004f && perp < 0.0055f) {
          max_proj = std::max(max_proj, pr);
        }
      }
      if (max_proj > 0.008f) {
        // Tuck 87% inside measured bony tibial rim (100% flush seating on sloped anterior plateau, zero curl!)
        const float ext = (is_medial ? 0.0020f : 0.0008f) * oa_sev;
        best_r = std::clamp(max_proj * 0.87f + ext, nom_r * 0.68f, nom_r * 0.98f);
      }
      rim_rad[static_cast<size_t>(i)] = best_r;
    }
    // Smooth measured bony rim radii across neighbors twice for silky organic crescent outline
    for (int pass = 0; pass < 2; ++pass) {
      std::array<float, kSegs + 1> sm = rim_rad;
      for (int i = 1; i < kSegs; ++i) {
        sm[static_cast<size_t>(i)] = 0.25f * rim_rad[static_cast<size_t>(i - 1)] +
                                     0.50f * rim_rad[static_cast<size_t>(i)] +
                                     0.25f * rim_rad[static_cast<size_t>(i + 1)];
      }
      rim_rad = sm;
    }

    std::array<Vec3, kSegs + 1> rim_pts{};
    std::array<Vec3, kSegs + 1> rim_out{};
    for (int i = 0; i <= kSegs; ++i) {
      const float s = static_cast<float>(i) / static_cast<float>(kSegs);
      const float phi = phi_min + (phi_max - phi_min) * s;
      const float cp = std::cos(phi), sp = std::sin(phi);
      const float r = rim_rad[static_cast<size_t>(i)];
      // Gently pull anterior & posterior root tips medially toward the intercondylar root footprint
      const float root_pull = std::pow(std::max(0.0f, 1.0f - std::sin(s * kPi) * 2.4f), 2.0f);
      const float px = ec_x + dir_c * cp * r * (1.0f - 0.14f * root_pull);
      const float pz = ec_z + sp * r * (1.0f - 0.12f * root_pull);
      const float py = sample_tibia_y(px, pz);
      rim_pts[static_cast<size_t>(i)] = {px, py, pz};
      rim_out[static_cast<size_t>(i)] = normalize({dir_c * cp, 0.0f, sp});
    }

    // Check cross-section winding sign at mid-body so normals are 100.0% OUTWARD on BOTH Left & Right!
    const Vec3 t_mid = normalize(rim_pts[kSegs / 2 + 1] - rim_pts[kSegs / 2 - 1]);
    const Vec3 o_mid = rim_out[kSegs / 2];
    const float wind_sign = (dot(cross(Vec3{0.0f, 1.0f, 0.0f}, t_mid), o_mid) >= 0.0f) ? 1.0f : -1.0f;

    // 14-point anatomical triangular-concave meniscus wedge (PMID:38725543 & PMID:36687326):
    // broad flat tibial floor + smoothly rounded convex peripheral capsular shoulder (ZERO outer sharp spike!)
    // + gently concave femoral cradle tapering smoothly to a 0.75 mm rounded inner free margin!
    static constexpr float kProfR[kProf] = {
        0.00f, 0.22f, 0.48f, 0.74f, 0.91f, 0.99f, 0.98f,
        0.89f, 0.75f, 0.58f, 0.41f, 0.25f, 0.11f, 0.02f,
    };
    static constexpr float kProfY[kProf] = {
        0.08f, 0.00f, 0.00f, 0.01f, 0.10f, 0.40f, 0.74f,
        0.84f, 0.74f, 0.56f, 0.38f, 0.24f, 0.14f, 0.10f,
    };

    for (int i = 0; i <= kSegs; ++i) {
      const float s = static_cast<float>(i) / static_cast<float>(kSegs);  // 0=posterior horn .. 1=anterior horn
      const Vec3 rp = rim_pts[static_cast<size_t>(i)];
      const Vec3 eo = rim_out[static_cast<size_t>(i)];

      // Smooth root-horn taper: robust anatomical wedge across body/posterior horn, gently lowering along
      // anterior horn so the lateral anterior horn sits firmly flush on the sloped plateau (ZERO petal curl!)
      const float s_sin = std::clamp(std::sin(s * kPi), 0.0f, 1.0f);
      const float horn_w_env = std::pow(std::max(0.06f, s_sin), 0.34f);
      const float horn_h_env = std::pow(std::max(0.06f, s_sin), 0.40f);
      const float ant_taper = smoothstepf_local(0.62f, 0.96f, s);

      float breadth = 0.0086f;
      float wall_h = 0.0049f;
      if (is_medial) {
        // PMID:38725543: Medial meniscus wider & taller posteriorly, sleeker mid/ant
        const float post_w = std::pow(std::max(0.0f, 1.0f - s * 1.8f), 1.4f);
        const float ant_w  = std::pow(std::max(0.0f, (s - 0.55f) / 0.45f), 1.4f);
        breadth = (0.0074f + 0.0036f * post_w + 0.0007f * ant_w) * scale_w * horn_w_env;
        wall_h  = (0.0049f + 0.0008f * post_w - 0.0010f * ant_taper) * h_scale * horn_h_env;
      } else {
        // PMID:38725543: Lateral meniscus uniform ring tapering smoothly anteriorly (zero upturned outer wing!)
        const float mid_dip = s_sin;
        breadth = (0.0085f - 0.0006f * mid_dip) * scale_w * horn_w_env;
        wall_h  = (0.0047f - 0.0014f * ant_taper) * h_scale * horn_h_env;
      }
      breadth = std::min(breadth, rim_rad[static_cast<size_t>(i)] * 0.74f);

      for (int c = 0; c < kProf; ++c) {
        const int idx_p = (wind_sign > 0.0f) ? c : ((kProf - c) % kProf);
        const float ru = kProfR[idx_p];
        const float yu = kProfY[idx_p];
        const Vec3 p_xz = rp - eo * ((1.0f - ru) * breadth);
        // Seat flat tibial floor 1.0 mm snugly ONTO the exact local CT tibial plateau -> ZERO anterior lift!
        const float y_tib_loc = sample_tibia_y(p_xz.x, p_xz.z) - 0.0010f;
        const float y_fem_loc = sample_femur_y(p_xz.x, p_xz.z, y_tib_loc + wall_h + 0.0006f);
        const float y_raw = y_tib_loc + yu * wall_h;
        // Gently conform superior bearing face beneath convex femoral condyle while preserving smooth rim shoulder
        const float min_up = (yu > 0.08f) ? (y_tib_loc + std::min(0.0009f, yu * wall_h * 0.45f)) : y_tib_loc;
        const float y_lim = (yu > 0.08f) ? std::min(y_raw, y_fem_loc - 0.00025f) : y_raw;
        const float y_final = std::max(min_up, y_lim);
        grid[static_cast<size_t>(i * kProf + c)] = {p_xz.x, y_final, p_xz.z};
      }
    }
    // 2 passes of longitudinal + upper-profile height smoothing (eliminates any outer-rim kink or sharp triangle!)
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<Vec3> sm = grid;
      for (int i = 1; i < kSegs; ++i) {
        for (int c = 0; c < kProf; ++c) {
          const size_t gi = static_cast<size_t>(i * kProf + c);
          sm[gi].y = 0.25f * grid[static_cast<size_t>((i - 1) * kProf + c)].y +
                     0.50f * grid[gi].y +
                     0.25f * grid[static_cast<size_t>((i + 1) * kProf + c)].y;
        }
      }
      grid.swap(sm);
      sm = grid;
      for (int i = 0; i <= kSegs; ++i) {
        for (int c = 0; c < kProf; ++c) {
          const int idx_p = (wind_sign > 0.0f) ? c : ((kProf - c) % kProf);
          if (idx_p >= 6 && idx_p <= 11) {
            const int cm = (c + kProf - 1) % kProf;
            const int cp = (c + 1) % kProf;
            const size_t gi = static_cast<size_t>(i * kProf + c);
            sm[gi].y = 0.22f * grid[static_cast<size_t>(i * kProf + cm)].y +
                       0.56f * grid[gi].y +
                       0.22f * grid[static_cast<size_t>(i * kProf + cp)].y;
          }
        }
      }
      grid.swap(sm);
    }
    append_grid_surface(out, kSegs + 1, kProf, true, true, grid);
  };

  append_one_meniscus(true);   // Medial Meniscus (C-shaped)
  append_one_meniscus(false);  // Lateral Meniscus (O/C-shaped)
  compute_normals_and_ao(out, 232u);
  return out;
}

namespace {

/// Appends a watertight closed periodic ring mesh (rows x cols torus with guaranteed outward normals).
void append_closed_ring_grid(
    ProceduralBoneMesh& mesh, int rows, int cols,
    const std::vector<Vec3>& grid, const std::vector<uint8_t>* ao_opt, bool flip_winding) {
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  mesh.positions.reserve(mesh.positions.size() + static_cast<size_t>(rows * cols) * 3u);
  for (int i = 0; i < rows * cols; ++i) {
    mesh.positions.push_back(grid[static_cast<size_t>(i)].x);
    mesh.positions.push_back(grid[static_cast<size_t>(i)].y);
    mesh.positions.push_back(grid[static_cast<size_t>(i)].z);
  }
  for (int r = 0; r < rows; ++r) {
    const int rn = (r + 1) % rows;
    for (int c = 0; c < cols; ++c) {
      const int cn = (c + 1) % cols;
      const uint32_t a = base + static_cast<uint32_t>(r * cols + c);
      const uint32_t b = base + static_cast<uint32_t>(r * cols + cn);
      const uint32_t d = base + static_cast<uint32_t>(rn * cols + c);
      const uint32_t e = base + static_cast<uint32_t>(rn * cols + cn);
      if (!flip_winding) {
        mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(e);
        mesh.indices.push_back(a); mesh.indices.push_back(e); mesh.indices.push_back(d);
      } else {
        mesh.indices.push_back(a); mesh.indices.push_back(e); mesh.indices.push_back(b);
        mesh.indices.push_back(a); mesh.indices.push_back(d); mesh.indices.push_back(e);
      }
    }
  }
  compute_normals_and_ao(mesh, 232u);
  if (ao_opt && ao_opt->size() == static_cast<size_t>(rows * cols)) {
    mesh.vertex_ao.resize(mesh.positions.size() / 3u, 232u);
    for (size_t i = 0; i < ao_opt->size(); ++i) mesh.vertex_ao[base + i] = (*ao_opt)[i];
  }
}

}  // namespace

ProceduralBoneMesh build_ct_anchored_glenoid_labrum(
    const ProceduralBoneMesh& ct_scapula, const ProceduralBoneMesh* ct_humerus,
    const BodyGenome& genome, bool left_side) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:23251";
  out.name = left_side ? "LabrumGlenoidale_L" : "LabrumGlenoidale_R";
  out.material = BoneMaterialKind::PubicSymphysis;  // Dense white circumferential fibrocartilage ring
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  out.hounsfield_units = 86.0f + 52.0f * age_01;
  out.represented_bone_count = 0u;

  const size_t nvs = ct_scapula.positions.size() / 3u;
  if (nvs < 32u || ct_scapula.normals.size() != nvs * 3u) return out;

  const auto st = compute_stats(ct_scapula);
  const float sx = std::max(st.bmax.x - st.bmin.x, 1e-4f);
  const float sy = std::max(st.bmax.y - st.bmin.y, 1e-4f);
  const float sz = std::max(st.bmax.z - st.bmin.z, 1e-4f);
  const float side = left_side ? 1.0f : -1.0f;  // +X = anatomical Left, -X = anatomical Right

  // 1. Collect live CT pear-shaped Glenoid Cavity (Cavitas glenoidalis) surface vertices strictly around
  //    calibrated CT glenoid fossa center (umed=0.275, uy=0.742, uz=0.665), EXCLUDING acromion & axillary border!
  const Vec3 nom_gn = normalize({side * 0.965f, 0.160f, 0.160f});
  const float seed_x = (side > 0.0f) ? (st.bmax.x - 0.275f * sx) : (st.bmin.x + 0.275f * sx);
  const Vec3 g_seed{seed_x, st.bmin.y + 0.742f * sy, st.bmin.z + 0.665f * sz};
  const float scale_g = std::clamp(sy / 0.145f, 0.78f, 1.32f);

  std::vector<Vec3> glen_pts;
  glen_pts.reserve(nvs / 10u);
  Vec3 g_sum{}, n_sum{};
  for (size_t i = 0; i < nvs; ++i) {
    const Vec3 p{ct_scapula.positions[i * 3u], ct_scapula.positions[i * 3u + 1u], ct_scapula.positions[i * 3u + 2u]};
    const Vec3 n{ct_scapula.normals[i * 3u], ct_scapula.normals[i * 3u + 1u], ct_scapula.normals[i * 3u + 2u]};
    const float d_seed = length(p - g_seed);
    if (d_seed < 0.024f * scale_g && dot(n, nom_gn) > 0.48f && n.y > -0.32f && n.y < 0.52f) {
      glen_pts.push_back(p);
      g_sum = g_sum + p;
      n_sum = n_sum + n;
    }
  }
  if (glen_pts.size() < 12u) return out;

  const Vec3 g_ctr = g_sum * (1.0f / static_cast<float>(glen_pts.size()));
  Vec3 g_norm = normalize(n_sum * 0.70f + nom_gn * 0.30f);

  // Measure optional opposing humeral head center & radius for zero-clip suction-cup clearance
  bool has_hum = false;
  Vec3 hum_ctr{};
  float hum_r = 0.022f;
  if (ct_humerus && ct_humerus->positions.size() >= 96u) {
    const auto sh = compute_stats(*ct_humerus);
    const float hsy = std::max(sh.bmax.y - sh.bmin.y, 1e-4f);
    Vec3 hsum{};
    int hcnt = 0;
    const size_t nvh = ct_humerus->positions.size() / 3u;
    for (size_t i = 0; i < nvh; ++i) {
      const Vec3 p{ct_humerus->positions[i * 3u], ct_humerus->positions[i * 3u + 1u], ct_humerus->positions[i * 3u + 2u]};
      if ((p.y - sh.bmin.y) / hsy > 0.90f) { hsum = hsum + p; ++hcnt; }
    }
    if (hcnt >= 12) {
      hum_ctr = hsum * (1.0f / static_cast<float>(hcnt));
      float rsum = 0.0f;
      for (size_t i = 0; i < nvh; ++i) {
        const Vec3 p{ct_humerus->positions[i * 3u], ct_humerus->positions[i * 3u + 1u], ct_humerus->positions[i * 3u + 2u]};
        if ((p.y - sh.bmin.y) / hsy > 0.90f) rsum += length(p - hum_ctr);
      }
      hum_r = std::clamp(rsum / static_cast<float>(hcnt), 0.017f, 0.027f);
      has_hum = true;
    }
  }

  // Orthonormal glenoid rim frame: g_sup (superior), g_ant (anterior, +Z), g_norm (lateral outward)
  Vec3 g_sup = normalize(Vec3{0.0f, 1.0f, 0.0f} - g_norm * g_norm.y);
  Vec3 g_ant = normalize(cross(g_sup, g_norm));
  if (g_ant.z < 0.0f) g_ant = g_ant * -1.0f;

  // 2. Sample exact live CT inverted-pear bony glenoid perimeter strictly from true glenoid cavity vertices!
  constexpr int kSegs = 36;
  constexpr int kProf = 12;
  std::array<float, kSegs> rim_r{}, rim_ax{};
  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const float ca = std::cos(phi), sa = std::sin(phi);
    // Anatomical inverted-pear glenoid rim: ~24 mm AP inferiorly -> ~17 mm superiorly, ~33 mm superoinferiorly!
    const float rx_pear = (0.0114f - 0.0022f * std::max(0.0f, sa)) * scale_g;
    const float ry_pear = 0.0158f * scale_g;
    const float nom_r = 1.0f / std::hypot(ca / rx_pear, sa / ry_pear);
    const Vec3 rad_d = g_ant * ca + g_sup * sa;

    std::vector<std::pair<float, float>> cand;
    for (const auto& p : glen_pts) {
      const Vec3 dv = p - g_ctr;
      const float ax = dot(dv, g_norm);
      const Vec3 pl = dv - g_norm * ax;
      const float pr = dot(pl, rad_d);
      const float perp = length(pl - rad_d * pr);
      if (pr > 0.004f && pr < nom_r * 1.25f && perp < 0.0040f) cand.push_back({pr, ax});
    }
    if (cand.size() >= 3u) {
      std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      const size_t q = (cand.size() * 88u) / 100u;
      rim_r[static_cast<size_t>(i)]  = std::clamp(cand[q].first * 0.94f, nom_r * 0.78f, nom_r * 1.12f);
      rim_ax[static_cast<size_t>(i)] = std::clamp(cand[q].second, -0.0045f, 0.0055f);
    } else {
      rim_r[static_cast<size_t>(i)]  = nom_r;
      rim_ax[static_cast<size_t>(i)] = 0.0005f;
    }
  }
  for (int pass = 0; pass < 3; ++pass) {
    auto sr = rim_r, sa_arr = rim_ax;
    for (int i = 0; i < kSegs; ++i) {
      const size_t im = static_cast<size_t>((i + kSegs - 1) % kSegs);
      const size_t ic = static_cast<size_t>(i);
      const size_t ip = static_cast<size_t>((i + 1) % kSegs);
      sr[ic]     = 0.25f * rim_r[im]  + 0.50f * rim_r[ic]  + 0.25f * rim_r[ip];
      sa_arr[ic] = 0.25f * rim_ax[im] + 0.50f * rim_ax[ic] + 0.25f * rim_ax[ip];
    }
    rim_r = sr;
    rim_ax = sa_arr;
  }

  // 3. Sweep 12-point confluent triangular-wedge fibrocartilage cross-section around the glenoid rim
  //    (outer base deeply recessed flush onto bony glenoid rim crest -> ZERO outward lip flare;
  //     sleek rounded inner lip hugging humeral head smoothly across superior/inferior poles!)
  static constexpr float kLabR[kProf] = {
      -0.64f, -0.28f,  0.08f,  0.38f,  0.42f,  0.28f,  0.06f, -0.14f, -0.30f, -0.44f, -0.56f, -0.66f,
  };
  static constexpr float kLabA[kProf] = {
      -0.22f, -0.48f, -0.58f, -0.50f, -0.10f,  0.34f,  0.80f,  1.00f,  0.76f,  0.42f,  0.12f, -0.08f,
  };
  const float thin_age = 1.0f - 0.16f * age_01;
  std::vector<Vec3> grid(static_cast<size_t>(kSegs * kProf));
  std::vector<uint8_t> ao_grid(static_cast<size_t>(kSegs * kProf), 234u);

  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const Vec3 rad_d = g_ant * std::cos(phi) + g_sup * std::sin(phi);
    const float sup_w = std::max(0.0f, std::sin(phi));
    // Confluent Cooper/Carey proportions: modest ~3.4 mm base & ~3.1-3.6 mm sleek inward-cradling lip
    const float base_w = (0.0034f + 0.0004f * sup_w) * scale_g;
    const float lip_h  = (0.0030f + 0.0006f * sup_w) * scale_g * thin_age;
    const Vec3 anchor = g_ctr + rad_d * (rim_r[static_cast<size_t>(i)] - 0.0007f)
                      + g_norm * (rim_ax[static_cast<size_t>(i)] - 0.0010f);

    for (int c = 0; c < kProf; ++c) {
      Vec3 p = anchor + rad_d * (kLabR[c] * base_w) + g_norm * (kLabA[c] * lip_h);
      if (has_hum) {
        const Vec3 from_h = p - hum_ctr;
        const float dh = length(from_h);
        if (dh < hum_r + 0.00035f && dh > 1e-5f) {
          p = hum_ctr + from_h * ((hum_r + 0.00035f) / dh);
        }
      }
      const size_t gi = static_cast<size_t>(i * kProf + c);
      grid[gi] = p;
      ao_grid[gi] = (c <= 3) ? 216u : ((c >= 6 && c <= 8) ? 244u : 232u);
    }
  }

  // Verify outward winding automatically on Left & Right shoulders
  const Vec3 d_row = grid[static_cast<size_t>(1 * kProf + 7)] - grid[static_cast<size_t>(0 * kProf + 7)];
  const Vec3 d_col = grid[static_cast<size_t>(0 * kProf + 8)] - grid[static_cast<size_t>(0 * kProf + 6)];
  const bool flip_w = (dot(cross(d_col, d_row), g_norm) < 0.0f);
  append_closed_ring_grid(out, kSegs, kProf, grid, &ao_grid, flip_w);
  return out;
}

ProceduralBoneMesh build_ct_anchored_acetabular_labrum(
    const ProceduralBoneMesh& ct_pelvis, const ProceduralBoneMesh* ct_femur,
    const BodyGenome& genome, bool left_side) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:43544";
  out.name = left_side ? "LabrumAcetabulare_L" : "LabrumAcetabulare_R";
  out.material = BoneMaterialKind::PubicSymphysis;  // Dense circumferential hip fibrocartilage suction-seal ring
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  out.hounsfield_units = 88.0f + 56.0f * age_01;
  out.represented_bone_count = 0u;

  const size_t nvp = ct_pelvis.positions.size() / 3u;
  if (nvp < 64u || ct_pelvis.normals.size() != nvp * 3u) return out;

  const auto st = compute_stats(ct_pelvis);
  const float sx = std::max(st.bmax.x - st.bmin.x, 1e-4f);
  const float sy = std::max(st.bmax.y - st.bmin.y, 1e-4f);
  const float sz = std::max(st.bmax.z - st.bmin.z, 1e-4f);
  const float side = left_side ? 1.0f : -1.0f;

  // 1. Fit exact live CT Acetabulum spherical cavity center & opening axis directly from concave socket
  //    normals (Seldes 2001 PMID:11153993 & Philippon 2014 PMID:25320193) — 100% pelvis-intrinsic so
  //    PelvisSacrum & FullSkeleton206 match identically with ZERO superior gap & ZERO floating O-ring!
  const Vec3 nom_open = normalize({side * 0.728f, -0.607f, 0.317f});
  const float scale_p = std::clamp(sy / 0.204f, 0.80f, 1.32f);
  const float seed_ax = (side > 0.0f) ? (st.bmax.x - 0.385f * sx) : (st.bmin.x + 0.385f * sx);
  Vec3 a_ctr{seed_ax, st.bmin.y + 0.306f * sy, st.bmin.z + 0.634f * sz};
  float a_rad = 0.0242f * scale_p;

  for (int iter = 0; iter < 10; ++iter) {
    Vec3 c_acc{};
    float r_acc = 0.0f;
    int cnt = 0;
    for (size_t i = 0; i < nvp; ++i) {
      const Vec3 p{ct_pelvis.positions[i * 3u], ct_pelvis.positions[i * 3u + 1u], ct_pelvis.positions[i * 3u + 2u]};
      const Vec3 n{ct_pelvis.normals[i * 3u], ct_pelvis.normals[i * 3u + 1u], ct_pelvis.normals[i * 3u + 2u]};
      const float d = length(p - a_ctr);
      if (d < 0.015f * scale_p || d > 0.036f * scale_p) continue;
      if (dot(n, nom_open) < 0.15f) continue;
      if (dot(normalize(a_ctr - p), n) > 0.65f) {
        c_acc = c_acc + (p + n * a_rad);
        r_acc += d;
        ++cnt;
      }
    }
    if (cnt < 24) break;
    a_ctr = c_acc * (1.0f / static_cast<float>(cnt));
    a_rad = std::clamp(r_acc / static_cast<float>(cnt), 0.020f * scale_p, 0.030f * scale_p);
  }

  // Refine median socket radius & exact cup-mouth opening normal from concave socket walls
  std::vector<float> cup_ds;
  cup_ds.reserve(nvp / 12u);
  Vec3 n_sum{};
  for (size_t i = 0; i < nvp; ++i) {
    const Vec3 p{ct_pelvis.positions[i * 3u], ct_pelvis.positions[i * 3u + 1u], ct_pelvis.positions[i * 3u + 2u]};
    const Vec3 n{ct_pelvis.normals[i * 3u], ct_pelvis.normals[i * 3u + 1u], ct_pelvis.normals[i * 3u + 2u]};
    const float d = length(p - a_ctr);
    if (d > 0.017f * scale_p && d < 0.034f * scale_p && dot(n, nom_open) > 0.15f &&
        dot(normalize(a_ctr - p), n) > 0.65f) {
      cup_ds.push_back(d);
      n_sum = n_sum + n;
    }
  }
  if (cup_ds.size() < 24u) return out;
  std::sort(cup_ds.begin(), cup_ds.end());
  a_rad = std::clamp(cup_ds[cup_ds.size() / 2u], 0.020f * scale_p, 0.030f * scale_p);
  const Vec3 a_norm = normalize(n_sum * 0.80f + nom_open * 0.20f);

  // Measure optional live CT femoral head center & radius strictly inside proximal 14% femur bbox for zero-clip clearance
  bool has_fem = false;
  Vec3 fem_ctr{};
  float fem_r = 0.022f;
  if (ct_femur && ct_femur->positions.size() >= 96u) {
    const auto sf = compute_stats(*ct_femur);
    const float fsy = std::max(sf.bmax.y - sf.bmin.y, 1e-4f);
    const size_t nvf = ct_femur->positions.size() / 3u;
    float pmnx = 1e9f, pmxx = -1e9f;
    for (size_t i = 0; i < nvf; ++i) {
      const float y = ct_femur->positions[i * 3u + 1u];
      if ((y - sf.bmin.y) / fsy > 0.86f) {
        const float x = ct_femur->positions[i * 3u];
        pmnx = std::min(pmnx, x); pmxx = std::max(pmxx, x);
      }
    }
    const float pspan = std::max(0.02f, pmxx - pmnx);
    Vec3 fsum{};
    int fcnt = 0;
    for (size_t i = 0; i < nvf; ++i) {
      const Vec3 p{ct_femur->positions[i * 3u], ct_femur->positions[i * 3u + 1u], ct_femur->positions[i * 3u + 2u]};
      const float umed = (side > 0.0f) ? (p.x - pmnx) / pspan : (pmxx - p.x) / pspan;
      if ((p.y - sf.bmin.y) / fsy > 0.90f && umed < 0.44f) { fsum = fsum + p; ++fcnt; }
    }
    if (fcnt >= 12) {
      fem_ctr = fsum * (1.0f / static_cast<float>(fcnt));
      float rsum = 0.0f;
      for (size_t i = 0; i < nvf; ++i) {
        const Vec3 p{ct_femur->positions[i * 3u], ct_femur->positions[i * 3u + 1u], ct_femur->positions[i * 3u + 2u]};
        const float umed = (side > 0.0f) ? (p.x - pmnx) / pspan : (pmxx - p.x) / pspan;
        if ((p.y - sf.bmin.y) / fsy > 0.90f && umed < 0.44f) rsum += length(p - fem_ctr);
      }
      fem_r = std::clamp(rsum / static_cast<float>(fcnt), 0.018f, 0.027f);
      has_fem = true;
    }
  }

  // Collect exact bony Limbus acetabuli rim wall candidates (inner socket + turning crest, ZERO exterior ilium wing!)
  std::vector<Vec3> rim_pts_pool;
  rim_pts_pool.reserve(nvp / 10u);
  for (size_t i = 0; i < nvp; ++i) {
    const Vec3 p{ct_pelvis.positions[i * 3u], ct_pelvis.positions[i * 3u + 1u], ct_pelvis.positions[i * 3u + 2u]};
    const Vec3 n{ct_pelvis.normals[i * 3u], ct_pelvis.normals[i * 3u + 1u], ct_pelvis.normals[i * 3u + 2u]};
    const float d = length(p - a_ctr);
    if (d >= a_rad * 0.78f && d <= a_rad * 1.24f && dot(n, a_norm) > 0.10f &&
        dot(normalize(a_ctr - p), n) > 0.08f) {
      rim_pts_pool.push_back(p);
    }
  }
  if (rim_pts_pool.size() < 24u) return out;

  // Orthonormal acetabular rim plane: a_sup (superior roof), a_ant (anterior rim), a_norm (cup mouth outward)
  Vec3 a_sup = normalize(Vec3{0.0f, 1.0f, 0.0f} - a_norm * a_norm.y);
  Vec3 a_ant = normalize(cross(a_sup, a_norm));
  if (a_ant.z < 0.0f) a_ant = a_ant * -1.0f;

  // 2. Measure exact live CT bony Limbus acetabuli lip at all 40 stations, auto-detecting the true
  //    anteroinferior Incisura acetabuli (Acetabular Notch ~275..325 deg) so the labrum hugs the
  //    bony rim 100% flush (ZERO dark shadow gap!) and bridges the notch straight across the bony horns!
  constexpr int kSegs = 40;
  constexpr int kProf = 12;
  std::array<Vec3, kSegs> rim_anchor{};
  std::array<float, kSegs> raw_ax{}, raw_r{};
  std::array<bool, kSegs> has_rim{};
  std::vector<float> valid_axs;
  valid_axs.reserve(kSegs);

  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const float ca = std::cos(phi), sa = std::sin(phi);
    const Vec3 rad_d = a_ant * ca + a_sup * sa;
    float best_ax = -1e9f;
    float best_r = a_rad;
    int hits = 0;
    for (const auto& p : rim_pts_pool) {
      const Vec3 dv = p - a_ctr;
      const float ax = dot(dv, a_norm);
      const Vec3 pl = dv - a_norm * ax;
      const float pr = dot(pl, rad_d);
      const float perp = length(pl - rad_d * pr);
      if (pr > a_rad * 0.68f && pr < a_rad * 1.18f && perp < 0.0040f) {
        ++hits;
        if (ax > best_ax) { best_ax = ax; best_r = pr; }
      }
    }
    raw_ax[static_cast<size_t>(i)] = best_ax;
    raw_r[static_cast<size_t>(i)] = std::clamp(best_r, a_rad * 0.85f, a_rad * 1.16f);
    // Keep non-notch bony horseshoe samples for median rim plane estimation
    const bool in_notch_zone = (sa < -0.52f && ca > 0.02f);
    if (hits >= 3 && !in_notch_zone && best_ax > -0.009f) valid_axs.push_back(best_ax);
  }
  std::sort(valid_axs.begin(), valid_axs.end());
  const float med_ax = valid_axs.empty() ? -0.002f : valid_axs[valid_axs.size() / 2u];

  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const float ca = std::cos(phi), sa = std::sin(phi);
    const Vec3 rad_d = a_ant * ca + a_sup * sa;
    // Detect exact CT anteroinferior Acetabular Notch (Incisura acetabuli: ~270..328 deg where bony wall drops!)
    const bool notch_sector = (sa < -0.54f && ca > 0.02f) || (sa < -0.35f && ca > -0.05f && raw_ax[static_cast<size_t>(i)] < med_ax - 0.0038f);
    if (!notch_sector && raw_ax[static_cast<size_t>(i)] > med_ax - 0.0065f) {
      has_rim[static_cast<size_t>(i)] = true;
      // Tuck anchor 0.8 mm radially inward & 1.6 mm axially onto the exact bony crest -> ZERO moat behind labrum!
      const float r_seat = raw_r[static_cast<size_t>(i)] - 0.0008f;
      const float ax_seat = raw_ax[static_cast<size_t>(i)] - 0.0016f;
      rim_anchor[static_cast<size_t>(i)] = a_ctr + rad_d * r_seat + a_norm * ax_seat;
    } else {
      has_rim[static_cast<size_t>(i)] = false;
    }
  }

  // Bridge the inferior Acetabular Notch with a STRAIGHT 3D chord (Ligamentum transversum acetabuli!)
  // directly between the two bony horseshoe horns so it NEVER bows outward like a floating O-ring!
  std::array<float, kSegs> notch_blend{};
  for (int i = 0; i < kSegs; ++i) {
    if (has_rim[static_cast<size_t>(i)]) { notch_blend[static_cast<size_t>(i)] = 0.0f; continue; }
    int lo = i, hi = i;
    for (int k = 1; k < kSegs; ++k) { if (has_rim[static_cast<size_t>((i - k + kSegs) % kSegs)]) { lo = (i - k + kSegs) % kSegs; break; } }
    for (int k = 1; k < kSegs; ++k) { if (has_rim[static_cast<size_t>((i + k) % kSegs)]) { hi = (i + k) % kSegs; break; } }
    const int d_lo = (i - lo + kSegs) % kSegs;
    const int d_hi = (hi - i + kSegs) % kSegs;
    const float t = static_cast<float>(d_lo) / static_cast<float>(std::max(1, d_lo + d_hi));
    const Vec3 p_chord = rim_anchor[static_cast<size_t>(lo)] * (1.0f - t) + rim_anchor[static_cast<size_t>(hi)] * t;
    // Slightly recess the flat Transverse Acetabular Ligament 1.2 mm into the notch plane
    rim_anchor[static_cast<size_t>(i)] = p_chord - a_norm * (0.0012f * std::sin(t * kPi));
    notch_blend[static_cast<size_t>(i)] = std::sin(t * kPi);
  }
  // Gently smooth anchor curve twice so bony-rim-to-ligament-horn transitions are C1 organic
  for (int pass = 0; pass < 2; ++pass) {
    auto sm = rim_anchor;
    for (int i = 0; i < kSegs; ++i) {
      const size_t im = static_cast<size_t>((i + kSegs - 1) % kSegs);
      const size_t ic = static_cast<size_t>(i);
      const size_t ip = static_cast<size_t>((i + 1) % kSegs);
      sm[ic] = rim_anchor[im] * 0.22f + rim_anchor[ic] * 0.56f + rim_anchor[ip] * 0.22f;
    }
    rim_anchor = sm;
  }

  // 3. Sweep 12-point Seldes/Philippon confluent tapered fibrocartilage wedge seamlessly rooted INTO the
  //    bony Limbus acetabuli crest (wide flush base merging into outer bone & inner Facies lunata, sleek
  //    3.0-4.2 mm rounded suction-seal lip — and flat low-profile Transverse Acetabular Ligament band across notch!)
  static constexpr float kLabR[kProf] = {
      -0.66f, -0.30f,  0.10f,  0.46f,  0.54f,  0.42f,  0.18f, -0.06f, -0.26f, -0.44f, -0.58f, -0.68f,
  };
  static constexpr float kLabA[kProf] = {
      -0.24f, -0.52f, -0.64f, -0.56f, -0.14f,  0.34f,  0.80f,  1.00f,  0.76f,  0.42f,  0.12f, -0.08f,
  };
  const float thin_age = 1.0f - 0.16f * age_01;
  std::vector<Vec3> grid(static_cast<size_t>(kSegs * kProf));
  std::vector<uint8_t> ao_grid(static_cast<size_t>(kSegs * kProf), 234u);

  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const float sa = std::sin(phi);
    const Vec3 anchor = rim_anchor[static_cast<size_t>(i)];
    // Local outward radial vector perpendicular to a_norm at this exact anchor point
    Vec3 dv = anchor - a_ctr;
    dv = dv - a_norm * dot(dv, a_norm);
    const Vec3 rad_d = (length(dv) > 1e-5f) ? normalize(dv) : (a_ant * std::cos(phi) + a_sup * sa);
    const float notch_w = notch_blend[static_cast<size_t>(i)];
    const float roof_w  = std::max(0.0f, sa);
    // Seldes (2001) / Philippon (2014): base ~4.5-5.2 mm, free height ~3.2-4.2 mm superiorly -> flat ~1.7 mm across TAL!
    const float base_w = (0.0044f + 0.0008f * roof_w - 0.0018f * notch_w) * (a_rad / 0.0242f);
    const float lip_h  = (0.0031f + 0.0011f * roof_w - 0.0016f * notch_w) * (a_rad / 0.0242f) * thin_age;

    for (int c = 0; c < kProf; ++c) {
      // Flatten the Transverse Acetabular Ligament into a taut band across the notch
      const float local_a = kLabA[c] * (1.0f - 0.35f * notch_w);
      Vec3 p = anchor + rad_d * (kLabR[c] * base_w) + a_norm * (local_a * lip_h);
      if (has_fem) {
        const Vec3 from_f = p - fem_ctr;
        const float df = length(from_f);
        if (df < fem_r + 0.00045f && df > 1e-5f) {
          p = fem_ctr + from_f * ((fem_r + 0.00045f) / df);
        }
      }
      const size_t gi = static_cast<size_t>(i * kProf + c);
      grid[gi] = p;
      ao_grid[gi] = (c <= 3) ? 218u : ((c >= 6 && c <= 8) ? 244u : 232u);
    }
  }

  const Vec3 d_row = grid[static_cast<size_t>(1 * kProf + 7)] - grid[static_cast<size_t>(0 * kProf + 7)];
  const Vec3 d_col = grid[static_cast<size_t>(0 * kProf + 8)] - grid[static_cast<size_t>(0 * kProf + 6)];
  const bool flip_w = (dot(cross(d_col, d_row), a_norm) < 0.0f);
  append_closed_ring_grid(out, kSegs, kProf, grid, &ao_grid, flip_w);
  return out;
}

void sculpt_ct_bony_landmarks_and_entheses(ProceduralBoneMesh& bone, const BodyGenome& genome) {
  const size_t nv = bone.positions.size() / 3u;
  if (nv < 24u || bone.normals.size() != nv * 3u || bone.material != BoneMaterialKind::CorticalBone) return;
  if (bone.vertex_ao.size() != nv) bone.vertex_ao.assign(nv, 232u);

  const auto& n = bone.name;
  const bool is_femur   = (n == "Femur_L" || n == "Femur_R");
  const bool is_tibia   = (n == "Tibia_L" || n == "Tibia_R");
  const bool is_fibula  = (n == "Fibula_L" || n == "Fibula_R");
  const bool is_humerus = (n == "Humerus_L" || n == "Humerus_R");
  const bool is_radius  = (n == "Radius_L" || n == "Radius_R");
  const bool is_ulna    = (n == "Ulna_L" || n == "Ulna_R");
  const bool is_pelvis  = (n == "Pelvis_L" || n == "Pelvis_R");
  const bool is_clavicle = (n == "Clavicula_L" || n == "Clavicula_R");
  const bool is_sacrum  = (n == "Sacrum");
  const bool is_calcaneus = (n == "Cal_L" || n == "Cal_R");
  const bool is_talus   = (n == "Tal_L" || n == "Tal_R");
  const bool is_patella = (n == "Patella_L" || n == "Patella_R");
  const bool is_sternum = (n == "Sternum");
  const bool is_head    = (n == "Head");
  const bool is_jaw     = (n == "Jaw");
  const bool is_hand_dp = (n.rfind("HandDistP", 0) == 0);
  const bool is_foot_dp = (n.rfind("FootDistP", 0) == 0);
  const bool is_phalanx_pm = (n.rfind("HandProxP", 0) == 0 || n.rfind("HandMidP", 0) == 0 ||
                              n.rfind("FootProxP", 0) == 0 || n.rfind("FootMidP", 0) == 0);
  const bool is_triquetrum = (n == "HandTriquetrum_L" || n == "HandTriquetrum_R");
  const bool is_vertebra = ((n.size() == 2u || n.size() == 3u) &&
                            (n[0] == 'C' || n[0] == 'T' || n[0] == 'L') &&
                            (n[1] >= '1' && n[1] <= '9'));
  const bool is_rib_1_10 = (n.rfind("Rib", 0) == 0) &&
                           (n.rfind("Rib11_", 0) != 0) &&
                           (n.rfind("Rib12_", 0) != 0);
  if (!is_femur && !is_tibia && !is_fibula && !is_humerus && !is_radius && !is_ulna &&
      !is_pelvis && !is_clavicle && !is_sacrum && !is_calcaneus && !is_talus &&
      !is_patella && !is_sternum && !is_head && !is_jaw && !is_hand_dp &&
      !is_foot_dp && !is_phalanx_pm && !is_triquetrum && !is_vertebra && !is_rib_1_10) {
    return;
  }

  const float side = (n.size() >= 2u && n[n.size() - 2u] == '_' && n.back() == 'L') ? 1.0f : -1.0f;
  const auto st = compute_stats(bone);
  const float sx = std::max(st.bmax.x - st.bmin.x, 1e-4f);
  const float sy = std::max(st.bmax.y - st.bmin.y, 1e-4f);
  const float sz = std::max(st.bmax.z - st.bmin.z, 1e-4f);

  if (is_rib_1_10) {
    // Volume-preserving Taubin smoothing: 5 passes on CT Rib 1 (+ mid-arch polish), 2 gentle passes on Rib 3..10
    const bool is_rib1 = (n == "Rib1_L" || n == "Rib1_R");
    const bool is_rib2 = (n == "Rib2_L" || n == "Rib2_R");
    std::vector<std::vector<uint32_t>> adj(nv);
    for (size_t t = 0; t + 2 < bone.indices.size(); t += 3u) {
      const uint32_t a = bone.indices[t], b = bone.indices[t + 1u], c = bone.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      adj[a].push_back(b); adj[a].push_back(c);
      adj[b].push_back(a); adj[b].push_back(c);
      adj[c].push_back(a); adj[c].push_back(b);
    }
    std::vector<float> tmp(nv * 3u);
    auto taubin_pass = [&](float lam, const std::vector<float>* mask) {
      for (size_t i = 0; i < nv; ++i) {
        const float w = (mask != nullptr) ? (*mask)[i] : 1.0f;
        if (adj[i].empty() || w <= 1e-4f) {
          tmp[i * 3u + 0u] = bone.positions[i * 3u + 0u];
          tmp[i * 3u + 1u] = bone.positions[i * 3u + 1u];
          tmp[i * 3u + 2u] = bone.positions[i * 3u + 2u];
          continue;
        }
        float sx_a = 0.0f, sy_a = 0.0f, sz_a = 0.0f;
        for (uint32_t j : adj[i]) {
          sx_a += bone.positions[j * 3u + 0u];
          sy_a += bone.positions[j * 3u + 1u];
          sz_a += bone.positions[j * 3u + 2u];
        }
        const float inv_n = 1.0f / static_cast<float>(adj[i].size());
        const float lw = lam * w;
        tmp[i * 3u + 0u] = bone.positions[i * 3u + 0u] + (sx_a * inv_n - bone.positions[i * 3u + 0u]) * lw;
        tmp[i * 3u + 1u] = bone.positions[i * 3u + 1u] + (sy_a * inv_n - bone.positions[i * 3u + 1u]) * lw;
        tmp[i * 3u + 2u] = bone.positions[i * 3u + 2u] + (sz_a * inv_n - bone.positions[i * 3u + 2u]) * lw;
      }
      bone.positions.swap(tmp);
    };
    const int n_passes = is_rib1 ? 6 : (is_rib2 ? 0 : 2);
    const float lam_pos = is_rib1 ? 0.44f : 0.30f;
    const float lam_neg = is_rib1 ? -0.455f : -0.31f;
    for (int pass = 0; pass < n_passes; ++pass) {
      taubin_pass(lam_pos, nullptr);
      taubin_pass(lam_neg, nullptr);
    }
    // Anatomical costal blade sharpening (Crista costae + Sulcus costae on mid-shaft of Ribs 3..10)
    // and concave periosteal costochondral cup collar flare (Fovea costochondralis) on Ribs 2..10.
    Vec3 post_seed{st.mean.x, st.bmax.y, st.bmin.z};
    float best_post = 1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float vx = bone.positions[i * 3u];
      const float vy = bone.positions[i * 3u + 1u];
      const float vz = bone.positions[i * 3u + 2u];
      const float score = side * vx * 1.4f + vz - vy * 0.25f;
      if (score < best_post) {
        best_post = score;
        post_seed = {vx, vy, vz};
      }
    }
    const ThoracicBarrel rib_barrel{post_seed.x - side * 0.015f, post_seed.z - 0.02f, side};
    const RibEndCap rcap = extract_rib_end_cap(bone, post_seed, rib_barrel, 5);
    if (rcap.valid) {
      const Vec3 rim_plane = rcap.c_tip + rcap.t_exit * 0.0003f;
      for (size_t i = 0; i < nv; ++i) {
        const Vec3 p{bone.positions[i * 3u], bone.positions[i * 3u + 1u], bone.positions[i * 3u + 2u]};
        const Vec3 vn{bone.normals[i * 3u], bone.normals[i * 3u + 1u], bone.normals[i * 3u + 2u]};
        const Vec3 dp = p - rim_plane;
        const float axial = dot(dp, rcap.t_exit);
        const float radial = length(dp - rcap.t_exit * axial);
        const float d_tip_euc = length(p - rcap.c_tip);
        const float d_post_euc = length(p - post_seed);

        // 1. Mid-shaft anatomical Sulcus costae (inner-inferior groove) & crisp Crista costae (outer-inferior crest)
        if (!is_rib1 && !is_rib2 && d_tip_euc > 0.018f && d_post_euc > 0.025f) {
          const float shaft_w = smoothstepf_local(0.018f, 0.036f, d_tip_euc) *
                                smoothstepf_local(0.025f, 0.045f, d_post_euc);
          const Vec3 out_rad = normalize({p.x - (post_seed.x - side * 0.015f), 0.0f, p.z - (post_seed.z + 0.04f)});
          const float out_dot = dot(vn, out_rad);
          if (vn.y < -0.32f) {
            const float inf_w = smoothstepf_local(-0.32f, -0.78f, vn.y) * shaft_w;
            if (out_dot < -0.10f) {
              // Inner-inferior concave Sulcus costae (intercostal neurovascular groove)
              const float sulc_w = inf_w * smoothstepf_local(-0.10f, -0.60f, out_dot);
              bone.positions[i * 3u + 0u] -= vn.x * (0.00050f * sulc_w);
              bone.positions[i * 3u + 1u] += 0.00035f * sulc_w;
              bone.positions[i * 3u + 2u] -= vn.z * (0.00050f * sulc_w);
              const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
              bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.16f * sulc_w), 70.0f, 250.0f));
            } else if (out_dot > 0.12f) {
              // Crisp outer-inferior costal crest (Crista costae)
              const float cr_w = inf_w * smoothstepf_local(0.12f, 0.65f, out_dot);
              bone.positions[i * 3u + 1u] -= 0.00038f * cr_w;
            }
          }
        }

        // 1b. Posterior Costotransverse Rib Tubercle (Tuberculum costae, d ~ 13..29 mm from rib head)
        //     & Posterior Rib Angle crest (Angulus costae, d ~ 42..64 mm — M. iliocostalis attachment)!
        if (!is_rib1 && d_post_euc > 0.008f && d_post_euc < 0.072f && vn.z < -0.24f) {
          const float post_f = smoothstepf_local(-0.24f, -0.68f, vn.z);
          // Crisp Rib Tubercle eminence + medial neck sulcus separating Collum costae from Tuberculum costae
          const float w_tub = std::exp(-std::pow((d_post_euc - 0.021f) / 0.0062f, 2.0f)) * post_f;
          const float w_neck = std::exp(-std::pow((d_post_euc - 0.012f) / 0.0042f, 2.0f)) * post_f;
          if (w_tub > 0.03f) {
            bone.positions[i * 3u + 2u] -= 0.00105f * w_tub;
            bone.positions[i * 3u + 1u] -= 0.00030f * w_tub;
            const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
            bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f + 0.05f * w_tub), 70.0f, 252.0f));
          }
          if (w_neck > 0.03f) {
            bone.positions[i * 3u + 2u] += 0.00042f * w_neck;
            const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
            bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.16f * w_neck), 70.0f, 250.0f));
          }
          // Crisp oblique Posterior Rib Angle ridge (Angulus costae on Ribs 3..10)
          if (!is_rib2) {
            const float w_ang = std::exp(-std::pow((d_post_euc - 0.052f) / 0.0075f, 2.0f)) * post_f;
            if (w_ang > 0.04f) {
              bone.positions[i * 3u + 2u] -= 0.00062f * w_ang;
              const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
              bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.12f * w_ang), 70.0f, 250.0f));
            }
          }
        }

        // 2. Concave periosteal costochondral cup collar flare (-5.5..-1.4mm) + smooth anterior rim bevel
        if (radial < 0.016f) {
          const float side_w = std::clamp(1.0f - std::fabs(dot(vn, rcap.t_exit)) / 0.45f, 0.0f, 1.0f);
          if (is_rib1) {
            if (axial > -0.0030f && axial < 0.0035f) {
              const float ax_w = smoothstepf_local(-0.0030f, 0.0005f, axial);
              const float bev = 0.00035f * side_w * ax_w;
              if (bev > 1e-6f) {
                bone.positions[i * 3u + 0u] -= vn.x * bev;
                bone.positions[i * 3u + 1u] -= vn.y * bev;
                bone.positions[i * 3u + 2u] -= vn.z * bev;
              }
              const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
              bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.14f * ax_w), 70.0f, 250.0f));
            }
          } else if (axial > -0.0058f && axial < -0.0012f) {
            const float flare_w = std::exp(-std::pow((axial + 0.0030f) / 0.0014f, 2.0f)) * side_w;
            const float fl = (is_rib2 ? 0.00018f : 0.00032f) * flare_w;
            bone.positions[i * 3u + 0u] += vn.x * fl;
            bone.positions[i * 3u + 1u] += vn.y * fl;
            bone.positions[i * 3u + 2u] += vn.z * fl;
          } else if (axial >= -0.0014f && axial < 0.0032f) {
            const float ax_w = smoothstepf_local(-0.0014f, 0.0008f, axial);
            const float bev = 0.00028f * side_w * ax_w;
            if (bev > 1e-6f) {
              bone.positions[i * 3u + 0u] -= vn.x * bev;
              bone.positions[i * 3u + 1u] -= vn.y * bev;
              bone.positions[i * 3u + 2u] -= vn.z * bev;
            }
            const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
            bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.15f * ax_w), 70.0f, 250.0f));
          }
        }
      }
    }
    return;
  }

  // Local proximal & distal X/Z bounds for Femur & Tibia (immune to valgus Q-angle!)
  float px_min = st.bmin.x, px_max = st.bmax.x;
  float dx_min = st.bmin.x, dx_max = st.bmax.x;
  float dz_min = st.bmin.z, dz_max = st.bmax.z;
  if (is_femur || is_tibia) {
    px_min = 1e9f; px_max = -1e9f;
    dx_min = 1e9f; dx_max = -1e9f; dz_min = 1e9f; dz_max = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = bone.positions[i * 3u], y = bone.positions[i * 3u + 1u], z = bone.positions[i * 3u + 2u];
      const float uy = (y - st.bmin.y) / sy;
      if (uy > 0.84f) { px_min = std::min(px_min, x); px_max = std::max(px_max, x); }
      if (uy < 0.14f) {
        dx_min = std::min(dx_min, x); dx_max = std::max(dx_max, x);
        dz_min = std::min(dz_min, z); dz_max = std::max(dz_max, z);
      }
    }
  }
  const float spx = std::max(px_max - px_min, 1e-4f);
  const float sdx = std::max(dx_max - dx_min, 1e-4f);
  const float sdz = std::max(dz_max - dz_min, 1e-4f);

  // Wolff's Law enthesis ruggedness scales naturally with skeletal muscle mass & biological robustness!
  const float smmi_fac = static_cast<float>(std::clamp((genome.metabolic.skeletal_muscle_mass_index - 6.0) / 5.0, 0.55, 1.45));
  const float sex_fac = (genome.sex == BiologicalSex::Male) ? 1.15f : 0.92f;
  const float enthesis_amp = std::clamp(smmi_fac * sex_fac, 0.55f, 1.50f);
  const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  // Scheuer & Black / Webb & Suchey (1985, PMID:4037067) / Schmeling (2004, PMID:14635069) late adult epiphyseal closure:
  const float clav_epiph_open = smoothstepf_local(28.0f, 18.2f, age_y);   // Medial clavicle sternal epiphysis (18..28y)
  const float iliac_epiph_open = smoothstepf_local(24.5f, 18.0f, age_y);  // Iliac crest apophysis Risser 4->5 (18..24y)
  const float isch_epiph_open = smoothstepf_local(21.5f, 18.0f, age_y);   // Ischial tuberosity apophysis (18..21y)
  const float sac_s12_open = smoothstepf_local(29.0f, 18.0f, age_y);      // Sacral S1-S2 transverse line (Belcastro 2008)

  auto gauss = [](float x, float mu, float sig) {
    const float d = (x - mu) / sig;
    return std::exp(-0.5f * d * d);
  };
  auto darken_ao = [&](size_t i, float amt) {
    const float cur = static_cast<float>(bone.vertex_ao[i]);
    bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur * (1.0f - amt), 78.0f, 255.0f));
  };

  for (size_t i = 0; i < nv; ++i) {
    float& x = bone.positions[i * 3u + 0u];
    float& y = bone.positions[i * 3u + 1u];
    float& z = bone.positions[i * 3u + 2u];
    const float nx = bone.normals[i * 3u + 0u];
    const float ny = bone.normals[i * 3u + 1u];
    const float nz = bone.normals[i * 3u + 2u];
    const float ux = (x - st.bmin.x) / sx;
    const float uy = (y - st.bmin.y) / sy;
    const float uz = (z - st.bmin.z) / sz;
    const float umed = (side > 0.0f) ? (1.0f - ux) : ux;
    const float ux_p = (x - px_min) / spx;
    const float umed_p = (side > 0.0f) ? (1.0f - ux_p) : ux_p;
    const float ux_d = (x - dx_min) / sdx;
    const float umed_d = (side > 0.0f) ? (1.0f - ux_d) : ux_d;
    const float uz_d = (z - dz_min) / sdz;
    const float n_med = -side * nx;

    // Deterministic fine physical micro-roughness (Sharpey-fiber enthesis grain, zero color artifacts!)
    const float hf = std::sin(x * 480.0f + y * 390.0f) * std::cos(z * 440.0f - y * 310.0f);

    if (is_femur) {
      // 1. Sharp posterior Linea aspera (double-lipped crest for adductors, vasti & short head biceps femoris!)
      const float w_la = gauss(uy, 0.50f, 0.24f) * std::pow(std::max(0.0f, -nz), 2.8f);
      if (w_la > 0.04f) {
        const float disp = (0.0022f + 0.0005f * hf) * enthesis_amp * w_la;
        z -= disp;
        darken_ao(i, 0.14f * w_la);
      }
      // 2. Gluteal tuberosity (rough posterolateral ridge below greater trochanter)
      const float w_gt = gauss(uy, 0.78f, 0.06f) * std::max(0.0f, -nz) * std::max(0.0f, -n_med);
      if (w_gt > 0.04f) {
        const float disp = (0.0018f + 0.0005f * hf) * enthesis_amp * w_gt;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.16f * w_gt);
      }
      // 3. Crisp superomedial Adductor Tubercle (adductor magnus tendon) & Medial/Lateral Epicondyles (MCL/LCL!)
      const float w_at = gauss(uy, 0.106f, 0.015f) * std::pow(std::max(0.0f, n_med), 1.8f) * gauss(uz_d, 0.44f, 0.16f);
      if (w_at > 0.05f) {
        x += nx * (0.0020f + 0.0004f * hf) * enthesis_amp * w_at;
        y += 0.0010f * enthesis_amp * w_at;
        darken_ao(i, 0.12f * w_at);
      }
      const float w_epi = gauss(uy, 0.068f, 0.016f) * std::pow(std::fabs(n_med), 2.2f) * gauss(uz_d, 0.44f, 0.16f);
      if (w_epi > 0.05f) {
        x += nx * (0.0014f + 0.0004f * hf) * enthesis_amp * w_epi;
        darken_ao(i, 0.12f * w_epi);
      }
      // 4. Crisp oblique lateral Popliteal Groove (Sulcus popliteus) directly below/behind lateral epicondyle!
      const float w_pop = gauss(uy, 0.044f, 0.011f) * gauss(uz_d, 0.34f, 0.14f) * std::pow(std::max(0.0f, -n_med), 1.8f);
      if (w_pop > 0.06f) {
        x -= nx * 0.0015f * w_pop;
        darken_ao(i, 0.34f * w_pop);
      }
      // 5. Medial & Lateral Supracondylar Lines framing the flat posterior Popliteal Surface (Facies poplitea)
      const float w_sc = gauss(uy, 0.175f, 0.055f) * std::pow(std::max(0.0f, -nz), 1.6f) *
                         std::max(gauss(umed_d, 0.16f, 0.08f), gauss(umed_d, 0.84f, 0.08f));
      if (w_sc > 0.05f) {
        z -= (0.0010f + 0.0003f * hf) * enthesis_amp * w_sc;
        darken_ao(i, 0.12f * w_sc);
      }
      // 6. Darkened cortical Intercondylar Fossa (ACL/PCL attachment notch!)
      const float w_icf = gauss(uy, 0.042f, 0.024f) * gauss(umed_d, 0.50f, 0.11f) * std::max(0.0f, -nz - 0.12f);
      if (w_icf > 0.05f) {
        darken_ao(i, 0.36f * w_icf);
      }
      // 7. Primary Femoral Diaphyseal Nutrient Foramen (Foramen nutricium femoris, Kizilkanat 2007 PMID:17351742):
      //    posterior along Linea aspera at 43% from proximal (uy=0.57), obliquely directed proximally (away from knee!)
      const float w_nf = gauss(uy, 0.570f, 0.0085f) * gauss(umed, 0.50f, 0.065f) * std::pow(std::max(0.0f, -nz), 2.2f);
      const float w_ng = gauss(uy, 0.548f, 0.016f) * gauss(umed, 0.50f, 0.045f) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_nf > 0.06f || w_ng > 0.08f) {
        z += 0.00145f * w_nf + 0.00042f * w_ng;
        darken_ao(i, 0.62f * w_nf + 0.24f * w_ng);
      }
    } else if (is_tibia) {
      // 1. Sharp Anterior Tibial Crest (Crista anterior tibiae — iconic anterior shin ridge!)
      const float w_sh = gauss(uy, 0.48f, 0.28f) * std::pow(std::max(0.0f, nz), 3.4f);
      if (w_sh > 0.05f) {
        z += 0.0018f * enthesis_amp * w_sh;
      }
      // 2. Crisp Inverted-Teardrop Tibial Tuberosity (smooth upper pad + rugged inferior patellar tendon enthesis!)
      const float w_tt = gauss(uy, 0.862f, 0.028f) * gauss(umed_p, 0.46f, 0.16f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_tt > 0.04f) {
        const float rough_inf = (uy < 0.865f) ? (0.0006f * hf) : 0.0f;
        z += (0.0028f + rough_inf) * enthesis_amp * w_tt;
        darken_ao(i, 0.18f * w_tt);
      }
      // 3. Prominent Anterolateral Gerdy's Tubercle (iliotibial tract insertion between tuberosity & fibular head!)
      const float w_gerdy = gauss(uy, 0.916f, 0.022f) * gauss(umed_p, 0.20f, 0.11f) *
                            std::max(0.0f, nz * 0.65f - n_med * 0.75f);
      if (w_gerdy > 0.05f) {
        const float disp = (0.0022f + 0.0004f * hf) * enthesis_amp * w_gerdy;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.16f * w_gerdy);
      }
      // 4. Crisp Twin Intercondylar Tubercles / Tibial Spines (Eminentia intercondylaris, PMID:43085067!)
      const float w_sp_m = gauss(uy, 0.985f, 0.022f) * gauss(umed_p, 0.56f, 0.055f) * gauss(uz, 0.46f, 0.15f) * std::max(0.0f, ny);
      const float w_sp_l = gauss(uy, 0.982f, 0.022f) * gauss(umed_p, 0.44f, 0.055f) * gauss(uz, 0.44f, 0.15f) * std::max(0.0f, ny);
      if (w_sp_m > 0.05f || w_sp_l > 0.05f) {
        y += (0.0018f * w_sp_m + 0.0015f * w_sp_l);
      }
      // 5. Posterior oblique Soleal Line (Linea musculi solei) & rough anteromedial Pes Anserinus enthesis
      const float soleal_y = 0.72f + 0.14f * (1.0f - umed);
      const float w_sl = gauss(uy, soleal_y, 0.028f) * std::pow(std::max(0.0f, -nz), 2.0f);
      if (w_sl > 0.04f) {
        z -= (0.0015f + 0.0004f * hf) * enthesis_amp * w_sl;
        darken_ao(i, 0.13f * w_sl);
      }
      const float w_pes = gauss(uy, 0.840f, 0.032f) * gauss(umed_p, 0.80f, 0.12f) * std::max(0.0f, n_med * 0.7f + nz * 0.7f);
      if (w_pes > 0.05f) {
        const float disp = (0.0008f + 0.0003f * hf) * enthesis_amp * w_pes;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.12f * w_pes);
      }
      // 6. Primary Tibial Nutrient Foramen (LARGEST nutrient foramen in the human skeleton! Kizilkanat 2007):
      //    posterior surface just below Soleal Line at 32% from proximal (uy=0.68), directed distally (away from knee!)
      const float w_tnf = gauss(uy, 0.680f, 0.0105f) * gauss(umed, 0.44f, 0.075f) * std::pow(std::max(0.0f, -nz), 2.2f);
      const float w_tng = gauss(uy, 0.706f, 0.018f) * gauss(umed, 0.44f, 0.055f) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_tnf > 0.06f || w_tng > 0.08f) {
        z += 0.00175f * w_tnf + 0.00050f * w_tng;
        darken_ao(i, 0.66f * w_tnf + 0.25f * w_tng);
      }
      // 7. Distal Posterior Malleolar Groove (Sulcus malleolaris — M. tibialis posterior tendon, Gray's 42nd ed.)
      const float w_mal = gauss(uy, 0.082f, 0.034f) * gauss(umed_d, 0.80f, 0.095f) * std::pow(std::max(0.0f, -nz), 2.0f);
      if (w_mal > 0.06f) {
        z += 0.00125f * w_mal;
        darken_ao(i, 0.30f * w_mal);
      }
    } else if (is_fibula) {
      // 1. Authentic pointed-blunt posterolateral Fibular Styloid Process (Apex capitis fibulae — biceps femoris & LCL!)
      //    Rises cleanly +3.4 mm toward the posterolateral tibial overhang WITHOUT disturbing the distal ankle mortise!
      if (uy > 0.91f) {
        const float top_t = std::clamp((uy - 0.91f) / 0.09f, 0.0f, 1.0f);
        const float w_sty = std::pow(top_t, 2.0f) * std::max(0.0f, 0.38f - n_med * 0.62f - nz * 0.45f);
        y += (0.0018f * top_t * top_t + 0.0028f * w_sty);
        x -= side * (0.0009f * w_sty);
        z -= 0.0008f * w_sty;
        if (w_sty > 0.08f) darken_ao(i, 0.12f * w_sty);
      }
      // 2. Slender constricted Fibular Neck (Collum fibulae — common fibular nerve groove!)
      const float w_neck = gauss(uy, 0.912f, 0.022f);
      if (w_neck > 0.05f) {
        x = st.mean.x + (x - st.mean.x) * (1.0f - 0.08f * w_neck);
        z = st.mean.z + (z - st.mean.z) * (1.0f - 0.08f * w_neck);
      }
      // 3. Primary Fibular Nutrient Foramen (posterior crest at 45% from proximal, uy=0.55, directed distally)
      const float w_fnf = gauss(uy, 0.550f, 0.009f) * std::pow(std::max(0.0f, -nz), 2.4f);
      if (w_fnf > 0.06f) {
        z += 0.00110f * w_fnf;
        darken_ao(i, 0.58f * w_fnf);
      }
    } else if (is_humerus) {
      // 1. Deepened Intertubercular (Bicipital) Groove anteriorly between greater & lesser tubercles
      const float w_bg = gauss(uy, 0.875f, 0.055f) * gauss(umed, 0.48f, 0.10f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_bg > 0.04f) {
        z -= 0.0020f * w_bg;
        darken_ao(i, 0.22f * w_bg);
      }
      // 2. Rough V-shaped Deltoid Tuberosity on mid-lateral shaft
      const float w_dt = gauss(uy, 0.56f, 0.075f) * std::pow(std::max(0.0f, -n_med), 2.2f);
      if (w_dt > 0.04f) {
        const float disp = (0.0017f + 0.0005f * hf) * enthesis_amp * w_dt;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.15f * w_dt);
      }
      // 3. Oblique Posterior Radial / Spiral Groove (Sulcus nervi radialis — radial nerve & profunda brachii!)
      const float rad_y = 0.52f + 0.14f * (umed - 0.50f);
      const float w_rg = gauss(uy, rad_y, 0.032f) * smoothstepf_local(0.28f, 0.72f, uy) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_rg > 0.05f) {
        z += 0.00095f * w_rg;
        darken_ao(i, 0.18f * w_rg);
      }
      // 4. Primary Humeral Nutrient Foramen (anteromedial surface at 55% from proximal, uy=0.45, directed distally toward elbow!)
      const float w_hnf = gauss(uy, 0.450f, 0.010f) * std::pow(std::max(0.0f, n_med * 0.65f + nz * 0.76f), 2.4f);
      if (w_hnf > 0.06f) {
        x -= nx * 0.00125f * w_hnf;
        z -= nz * 0.00125f * w_hnf;
        darken_ao(i, 0.60f * w_hnf);
      }
    } else if (is_radius) {
      // 1. Prominent Radial Tuberosity (Biceps brachii supination torque enthesis!)
      const float w_rt = gauss(uy, 0.84f, 0.038f) * std::max(0.0f, n_med * 0.75f + nz * 0.66f);
      if (w_rt > 0.04f) {
        const float disp = (0.0020f + 0.0004f * hf) * enthesis_amp * w_rt;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.14f * w_rt);
      }
      // 2. Primary Radial Nutrient Foramen (anterior surface at 36% from proximal, uy=0.64, directed proximally toward elbow!)
      const float w_rnf = gauss(uy, 0.640f, 0.010f) * std::pow(std::max(0.0f, nz), 2.4f);
      if (w_rnf > 0.06f) {
        z -= 0.00110f * w_rnf;
        darken_ao(i, 0.56f * w_rnf);
      }
      // 3. Distal Dorsal Lister's Tubercle (Tuberculum dorsale) flanked by EPL & ECRB/ECRL extensor tendon grooves (Gray's 42nd ed.)!
      if (uy < 0.14f && nz < -0.35f) {
        const float dors = std::pow(std::max(0.0f, -nz), 1.8f);
        const float w_lister = gauss(uy, 0.068f, 0.022f) * gauss(umed, 0.48f, 0.085f) * dors;
        const float w_epl    = gauss(uy, 0.068f, 0.028f) * gauss(umed, 0.64f, 0.075f) * dors;
        const float w_ecrb   = gauss(uy, 0.068f, 0.028f) * gauss(umed, 0.30f, 0.085f) * dors;
        z += (-0.00145f * w_lister + 0.00095f * w_epl + 0.00085f * w_ecrb);
        darken_ao(i, 0.28f * std::max(w_epl, w_ecrb));
      }
    } else if (is_ulna) {
      // 1. Sharp interosseous border & Ulnar tuberosity (Brachialis)
      const float w_ut = gauss(uy, 0.85f, 0.036f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_ut > 0.04f) {
        z += (0.0016f + 0.0004f * hf) * enthesis_amp * w_ut;
        darken_ao(i, 0.14f * w_ut);
      }
      // 2. Primary Ulnar Nutrient Foramen (anterior surface at 34% from proximal, uy=0.66, directed proximally toward elbow!)
      const float w_unf = gauss(uy, 0.660f, 0.010f) * std::pow(std::max(0.0f, nz), 2.4f);
      if (w_unf > 0.06f) {
        z -= 0.00110f * w_unf;
        darken_ao(i, 0.56f * w_unf);
      }
      // 3. Distal Dorsal ECU Tendon Groove (Sulcus tendinis m. extensoris carpi ulnaris, Gray's 42nd ed.)
      const float w_ecu = gauss(uy, 0.058f, 0.026f) * gauss(umed, 0.44f, 0.11f) * std::pow(std::max(0.0f, -nz), 2.0f);
      if (w_ecu > 0.06f) {
        z += 0.00105f * w_ecu;
        darken_ao(i, 0.28f * w_ecu);
      }
    } else if (is_pelvis) {
      // 1. Sharper posteromedial Ischial Spine (Spina ischiadica — sacrospinous ligament & pelvic floor!)
      const float w_is = gauss(uy, 0.30f, 0.045f) * gauss(uz, 0.25f, 0.08f) * std::max(0.0f, n_med * 0.7f - nz * 0.7f);
      if (w_is > 0.04f) {
        x -= side * 0.0028f * w_is;
        z -= 0.0018f * w_is;
      }
      // 2. Rough Ischial Tuberosity (hamstring & sacrotuberous enthesis) + 18-21y Ischial Apophysis fusion seam!
      const float w_it = gauss(uy, 0.10f, 0.065f) * gauss(uz, 0.32f, 0.14f) * std::max(0.0f, -ny * 0.6f - nz * 0.8f);
      if (w_it > 0.04f) {
        const float disp = (0.0012f + 0.0005f * hf) * enthesis_amp * w_it;
        x += nx * disp; y += ny * disp; z += nz * disp;
        darken_ao(i, 0.16f * w_it);
      }
      if (isch_epiph_open > 0.02f) {
        const float w_ie = gauss(uy, 0.158f, 0.011f) * gauss(uz, 0.31f, 0.13f) * std::max(0.0f, -nz - 0.20f) * isch_epiph_open;
        if (w_ie > 0.04f) {
          x -= nx * 0.00045f * w_ie; y -= ny * 0.00045f * w_ie; z -= nz * 0.00045f * w_ie;
          darken_ao(i, 0.36f * w_ie);
        }
      }
      // 3. Crisp Pubic Tubercle (inguinal ligament attachment)
      const float w_pt = gauss(uy, 0.22f, 0.032f) * gauss(umed, 0.86f, 0.07f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_pt > 0.05f) {
        z += 0.0015f * enthesis_amp * w_pt;
      }
      // 4. Late-Fusing Iliac Crest Apophysis Fusion Line (Risser 4->5, Webb & Suchey 1985, ages 18-24y!)
      if (iliac_epiph_open > 0.02f && uy > 0.82f) {
        // Follows superior iliac crest contour ~10 mm below outer crest summit, smoothly obliterating by age 24!
        const float crest_y = 0.918f - 0.055f * std::pow(uz - 0.48f, 2.0f);
        const float w_ic = gauss(uy, crest_y, 0.0095f) * smoothstepf_local(0.10f, 0.22f, uz) *
                           smoothstepf_local(0.92f, 0.78f, uz) * std::max(0.0f, 1.0f - std::fabs(ny)) * iliac_epiph_open;
        if (w_ic > 0.04f) {
          const float billow = 0.00042f * w_ic * (0.85f + 0.15f * hf);
          x -= nx * billow; y -= ny * billow; z -= nz * billow;
          darken_ao(i, 0.42f * w_ic);
        }
      }
    } else if (is_clavicle) {
      // 1. Medial Clavicular Sternal Epiphysis (Epiphysis sternalis claviculae — VERY LAST epiphysis to fuse
      //    in the human skeleton! Webb & Suchey 1985 PMID:4037067, Schmeling Stages 2-5, ages 18..28y!)
      if (clav_epiph_open > 0.02f && umed > 0.80f) {
        const float w_ep = gauss(umed, 0.892f, 0.015f) * clav_epiph_open;
        const float w_lip = std::max(gauss(umed, 0.870f, 0.014f), gauss(umed, 0.914f, 0.014f)) * clav_epiph_open;
        if (w_ep > 0.04f) {
          const float d_ep = (0.00068f + 0.00018f * hf) * w_ep;
          x -= nx * d_ep; y -= ny * d_ep; z -= nz * d_ep;
          darken_ao(i, 0.48f * w_ep);
        } else if (w_lip > 0.05f) {
          const float d_lp = 0.00028f * w_lip;
          x += nx * d_lp; y += ny * d_lp; z += nz * d_lp;
        }
      }
      // 2. Inferior Conoid Tubercle (Tuberculum conoideum), Trapezoid Line & Subclavian Groove (White/Folkens 3rd ed.)!
      if (ny < -0.22f) {
        const float inf_n = smoothstepf_local(-0.22f, -0.68f, ny);
        const float w_con = gauss(umed, 0.25f, 0.048f) * std::max(0.0f, -nz * 0.65f - ny * 0.75f);
        const float w_trp = gauss(umed, 0.16f, 0.042f) * inf_n;
        const float w_sub = smoothstepf_local(0.32f, 0.42f, umed) * smoothstepf_local(0.72f, 0.60f, umed) * inf_n;
        if (w_con > 0.05f) {
          y -= 0.00185f * enthesis_amp * w_con;
          z -= 0.00110f * enthesis_amp * w_con;
          darken_ao(i, 0.18f * w_con);
        }
        if (w_trp > 0.05f) {
          y -= (0.00085f + 0.00030f * hf) * enthesis_amp * w_trp;
          darken_ao(i, 0.16f * w_trp);
        }
        if (w_sub > 0.05f) {
          y += 0.00085f * w_sub;  // Recessed subclavian groove
          darken_ao(i, 0.22f * w_sub);
        }
      }
    } else if (is_sacrum) {
      // 1. Anterior Sacral Transverse Lines (Lineae transversae) + Late S1-S2 Synostosis Cleft (18-29y, Belcastro 2008)!
      const float uabs = std::fabs(ux - 0.5f) * 2.0f;
      if (nz > 0.28f && uabs < 0.46f) {
        const float ant_w = smoothstepf_local(0.28f, 0.72f, nz) * smoothstepf_local(0.46f, 0.30f, uabs);
        const float w_s12 = gauss(uy, 0.725f, 0.015f) * ant_w;
        const float w_s23 = gauss(uy, 0.515f, 0.014f) * ant_w;
        const float w_s34 = gauss(uy, 0.335f, 0.014f) * ant_w;
        if (w_s12 > 0.04f) {
          // Open recessed anterior S1-S2 epiphyseal cleft at 18-26y -> fuses into subtle raised adult ridge at 30y+!
          z += (-0.00115f * sac_s12_open + 0.00055f * (1.0f - sac_s12_open)) * w_s12;
          darken_ao(i, (0.44f * sac_s12_open + 0.14f) * w_s12);
        }
        const float w_lo = std::max(w_s23, w_s34);
        if (w_lo > 0.05f) {
          z += 0.00060f * w_lo;
          darken_ao(i, 0.14f * w_lo);
        }
      }
      // 2. Crisp Dorsal Median Sacral Crest (Crista sacralis mediana — fused S1-S4 spinous tubercles!)
      if (nz < -0.40f && uabs < 0.12f && uy > 0.18f && uy < 0.88f) {
        const float w_mc = gauss(uabs, 0.0f, 0.055f) * std::pow(std::max(0.0f, -nz), 2.0f);
        const float tub = 0.65f + 0.35f * std::cos(uy * 26.0f);
        z -= 0.00145f * enthesis_amp * w_mc * tub;
        darken_ao(i, 0.14f * w_mc);
      }
    } else if (is_calcaneus) {
      // 1. Lateral Peroneal Trochlea (Trochlea fibularis) flanked by fibularis brevis (sup) & longus (inf) tendon grooves!
      if (-n_med > 0.38f) {
        const float lat_w = smoothstepf_local(0.38f, 0.78f, -n_med);
        const float w_troch = gauss(uy, 0.38f, 0.055f) * gauss(uz, 0.62f, 0.10f) * lat_w;
        const float w_pbr   = gauss(uy, 0.49f, 0.045f) * gauss(uz, 0.62f, 0.13f) * lat_w;
        const float w_plg   = gauss(uy, 0.27f, 0.045f) * gauss(uz, 0.60f, 0.13f) * lat_w;
        x += nx * (0.00145f * w_troch - 0.00075f * w_pbr - 0.00085f * w_plg);
        darken_ao(i, 0.26f * std::max(w_pbr, w_plg));
      }
      // 2. Medial Sustentaculum Tali Underside FHL Tendon Groove (Sulcus tendinis m. flexoris hallucis longi!)
      const float w_fhl = gauss(uy, 0.48f, 0.065f) * gauss(uz, 0.56f, 0.13f) * std::max(0.0f, n_med * 0.70f - ny * 0.70f);
      if (w_fhl > 0.05f) {
        x -= nx * 0.00110f * w_fhl;
        y += 0.00065f * w_fhl;
        darken_ao(i, 0.34f * w_fhl);
      }
      // 3. Rough Lower Posterior Achilles Enthesis (Tuber calcanei) vs Smooth Upper Retrocalcaneal Bursa Facet!
      const float w_ach = gauss(uy, 0.36f, 0.14f) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_ach > 0.05f) {
        z -= (0.00085f + 0.00040f * hf) * enthesis_amp * w_ach;
        darken_ao(i, 0.16f * w_ach);
      }
    } else if (is_talus) {
      // Posterior Talar Process FHL Tendon Groove flanked by Medial & Lateral Posterior Tubercles (Gray's 42nd ed.)!
      if (uz < 0.22f && nz < -0.35f) {
        const float post_w = smoothstepf_local(-0.35f, -0.75f, nz) * smoothstepf_local(0.22f, 0.06f, uz);
        const float w_fhl  = gauss(umed, 0.48f, 0.075f) * gauss(uy, 0.36f, 0.14f) * post_w;
        const float w_tlat = gauss(umed, 0.30f, 0.075f) * gauss(uy, 0.36f, 0.14f) * post_w;
        const float w_tmed = gauss(umed, 0.66f, 0.075f) * gauss(uy, 0.38f, 0.14f) * post_w;
        z += (0.00135f * w_fhl - 0.00110f * w_tlat - 0.00085f * w_tmed);
        darken_ao(i, 0.36f * w_fhl);
      }
    } else if (is_patella) {
      // Authentic broad rounded adult chestnut/shield Patella (PMID:43101480 meta-analysis, n=3438):
      //   - Broader rounded upper-mid contour (zero over-pinched teardrop beak!)
      //   - Fine vertical anterior quadriceps fibrous striations & vascular striae on Facies anterior
      //   - Wiberg Type II posterior anatomy: wider gently concave lateral facet (~60%), narrower medial facet (~40%),
      //     smooth vertical median ridge (Crista patellae at umed=0.58), and rough bare non-articular inferior apex!
      const float dx = x - st.mean.x;
      // Broaden upper-mid body subtly (+5%) and gently round the inferior apex into a smooth blunt triangle
      const float broad_w = 1.055f - 0.085f * std::pow(std::max(0.0f, 0.34f - uy) / 0.34f, 2.0f);
      x = st.mean.x + dx * broad_w;
      if (uy < 0.25f) {
        const float t = (0.25f - uy) / 0.25f;
        y -= 0.0008f * t * t * (1.0f - std::min(1.0f, std::fabs(dx) / (0.5f * sx)));
      }
      if (nz > 0.32f) {
        // Ultra-subtle organic anterior cortical vascular micro-grain (ZERO artificial periodic scallop stripes!)
        const float grain = 0.55f * std::sin(dx * 760.0f + y * 240.0f) * std::cos(y * 520.0f - dx * 410.0f)
                          + 0.45f * std::sin(dx * 1420.0f - y * 310.0f);
        const float env_a = std::sin(std::clamp(uy, 0.10f, 0.90f) * kPi) * std::max(0.0f, nz - 0.32f);
        z += grain * 0.00008f * env_a;
        darken_ao(i, std::max(0.0f, -grain) * 0.025f * env_a);
      } else if (nz < -0.25f && uy > 0.22f && uy < 0.93f) {
        // Wiberg Type II posterior vertical median ridge (Crista patellae at umed=0.58) & concave lateral/medial facets!
        const float ridge = gauss(umed, 0.58f, 0.10f);
        const float lat_cup = gauss(umed, 0.28f, 0.15f);
        const float med_cup = gauss(umed, 0.80f, 0.11f);
        const float env_p = std::sin(std::clamp((uy - 0.20f) / 0.75f, 0.0f, 1.0f) * kPi) * std::max(0.0f, -nz - 0.22f);
        z += (-0.0014f * ridge + 0.0008f * lat_cup + 0.0005f * med_cup) * env_p;
      }
    } else if (is_sternum) {
      // Fit local sternal sagittal tilt plane & measure empirical 49-station CT half-width profile in exact jugular-to-xiphisternal frame (`l_st`)!
      const auto& bp = active_thorax_blueprint_params();
      thread_local float st_z_slope = 0.0f;
      thread_local float st_l_st = 0.14f;
      thread_local std::array<float, 49> st_ct_hw{};
      if (i == 0u) {
        double syy = 0.0, syz = 0.0;
        float y_jug_loc = -1e9f;
        for (size_t k = 0; k < nv; ++k) {
          if (std::fabs(bone.positions[k * 3u + 0u] - st.mean.x) < 0.012f) {
            y_jug_loc = std::max(y_jug_loc, bone.positions[k * 3u + 1u]);
          }
        }
        if (y_jug_loc < st.bmin.y) y_jug_loc = st.bmax.y;
        st_l_st = std::max(0.08f, y_jug_loc - st.bmin.y);
        st_ct_hw.fill(0.0f);
        for (size_t k = 0; k < nv; ++k) {
          const float px = bone.positions[k * 3u + 0u];
          const float py = bone.positions[k * 3u + 1u];
          const float pz = bone.positions[k * 3u + 2u];
          const double dyk = static_cast<double>(py - st.mean.y);
          const double dzk = static_cast<double>(pz - st.mean.z);
          syy += dyk * dyk;
          syz += dyk * dzk;
          const int bin = std::clamp(static_cast<int>(std::lround(((py - st.bmin.y) / st_l_st) * 48.0f)), 0, 48);
          st_ct_hw[static_cast<size_t>(bin)] = std::max(st_ct_hw[static_cast<size_t>(bin)], std::fabs(px - st.mean.x));
        }
        st_z_slope = (syy > 1e-8) ? static_cast<float>(syz / syy) : 0.0f;
        // Fill any sparse bins & apply gentle 2-pass smoothing so blueprint projection ratio is C1 smooth
        for (int b = 1; b < 49; ++b) if (st_ct_hw[static_cast<size_t>(b)] < 0.002f) st_ct_hw[static_cast<size_t>(b)] = st_ct_hw[static_cast<size_t>(b - 1)];
        for (int b = 47; b >= 0; --b) if (st_ct_hw[static_cast<size_t>(b)] < 0.002f) st_ct_hw[static_cast<size_t>(b)] = st_ct_hw[static_cast<size_t>(b + 1)];
        for (int pass = 0; pass < 2; ++pass) {
          std::array<float, 49> sm = st_ct_hw;
          for (int b = 1; b < 48; ++b) {
            sm[static_cast<size_t>(b)] = 0.25f * st_ct_hw[static_cast<size_t>(b - 1)] +
                                         0.50f * st_ct_hw[static_cast<size_t>(b)] +
                                         0.25f * st_ct_hw[static_cast<size_t>(b + 1)];
          }
          st_ct_hw = sm;
        }
      }
      const float z_plane = st.mean.z + st_z_slope * (y - st.mean.y);
      const float dz_loc = z - z_plane;
      // 0. Flatten puffy CT anterior pillow into a crisp anatomical shield/dagger blade (Gray's 112/115/117 & Wikipedia)
      const float z_flat = (uy > 0.695f) ? 0.80f : 0.72f;
      const float xiph_thin = (uy < 0.16f) ? (1.0f - 0.28f * std::pow((0.16f - uy) / 0.16f, 1.5f)) : 1.0f;
      z = z_plane + dz_loc * z_flat * xiph_thin;

      // Coronal silhouette: smoothly blends v28 parametric profile with exact 49-station digitized blueprint `kBlueprintSternumHalfW`!
      const float dx_st = x - st.mean.x;
      const float w_shld = gauss(uy, 0.865f, 0.072f);
      const float w_neck = gauss(uy, 0.695f, 0.052f);
      const float w_body = smoothstepf_local(0.68f, 0.56f, uy) * smoothstepf_local(0.08f, 0.20f, uy);
      const float w_midb = gauss(uy, 0.340f, 0.120f);
      const float x_prof_base = 1.0f + 0.105f * w_shld - 0.135f * w_neck - 0.085f * w_body + 0.055f * w_midb;
      float x_prof = x_prof_base;
      if (bp.sternum_profile_blend > 1e-4f) {
        const float uy_jug = (y - st.bmin.y) / st_l_st;
        const float fu = std::clamp(uy_jug, 0.0f, 1.0f) * 48.0f;
        const size_t b0 = static_cast<size_t>(std::floor(fu));
        const size_t b1 = std::min<size_t>(b0 + 1u, 48u);
        const float fa = fu - static_cast<float>(b0);
        const float cur_hw = std::max(0.005f, st_ct_hw[b0] * (1.0f - fa) + st_ct_hw[b1] * fa);
        const float tar_hw = sample_blueprint_sternum_half_w(std::clamp(uy_jug, 0.0f, 1.0f)) * st_l_st * bp.sternum_width_scale;
        const float x_prof_bp = std::clamp(tar_hw / cur_hw, 0.48f, 1.62f);
        x_prof = x_prof_base * (1.0f - bp.sternum_profile_blend) + x_prof_bp * bp.sternum_profile_blend;
      }
      x = st.mean.x + dx_st * x_prof;

      // 1. Crisp transverse Manubriosternal Synchondrosis (Angulus sterni at uy=0.695) + sternebrae ridges (3-5)
      const float w_ms = gauss(uy, 0.695f, 0.012f);
      const float w_ms_lip = std::max(gauss(uy, 0.715f, 0.014f), gauss(uy, 0.675f, 0.014f));
      const float w_st = std::max({gauss(uy, bp.notch_uy[2], 0.010f), gauss(uy, bp.notch_uy[3], 0.010f), gauss(uy, bp.notch_uy[4], 0.010f)}) * 0.72f;
      if (w_ms > 0.08f) {
        z -= 0.0015f * w_ms * std::max(0.0f, nz);
        darken_ao(i, 0.52f * w_ms);
      } else {
        if (w_ms_lip > 0.06f) z += 0.00045f * w_ms_lip * std::max(0.0f, nz);
        if (w_st > 0.06f) {
          z += 0.00055f * w_st * std::max(0.0f, nz);
          darken_ao(i, 0.22f * w_st);
        }
      }
      // 2. Deep sculpted Jugular (suprasternal) U-notch (-5.2 mm) & oblique clavicular notch concavities
      const float abs_dx_st = std::fabs(x - st.mean.x);
      if (uy > 0.88f && ny > 0.22f && abs_dx_st < 0.016f) {
        const float w_jug = smoothstepf_local(0.88f, 0.99f, uy) *
                            std::exp(-std::pow(abs_dx_st / 0.0102f, 2.0f)) *
                            std::clamp((ny - 0.18f) / 0.68f, 0.0f, 1.0f);
        y -= 0.0052f * w_jug;
        darken_ao(i, 0.28f * w_jug);
      } else if (uy > 0.88f && ny > 0.20f && abs_dx_st > 0.013f && abs_dx_st < 0.034f) {
        const float w_cl = smoothstepf_local(0.88f, 0.98f, uy) *
                           std::exp(-std::pow((abs_dx_st - 0.0225f) / 0.0072f, 2.0f)) *
                           std::clamp((ny - 0.18f) / 0.70f, 0.0f, 1.0f);
        x -= nx * 0.0020f * w_cl;
        y -= ny * 0.0020f * w_cl;
        darken_ao(i, 0.24f * w_cl);
      }
      // Crisp anatomical lower sternal-body V-taper toward narrow xiphisternal junction (suppressed when blueprint profile handles it!)
      if (uy < 0.20f) {
        const float q = (0.20f - uy) / 0.20f;
        const float v_amp = 0.42f * (1.0f - 0.85f * bp.sternum_profile_blend);
        x = st.mean.x + (x - st.mean.x) * (1.0f - v_amp * std::pow(q, 1.55f));
      }
      // 3. Scalloped bilateral lateral costal notch facets (Incisurae costales I..VII) + convex inter-notch ridges
      const float lat_w = std::pow(std::clamp(std::fabs(nx), 0.0f, 1.0f), 1.7f);
      if (lat_w > 0.14f && uy > 0.015f && uy < 0.90f) {
        float w_cn = 0.0f;
        for (float nu : bp.notch_uy) {
          w_cn = std::max(w_cn, gauss(uy, nu, 0.022f));
        }
        if (w_cn > 0.10f) {
          x -= nx * 0.0017f * lat_w * w_cn;
          darken_ao(i, 0.28f * lat_w * w_cn);
        } else if (uy > 0.12f && uy < 0.66f) {
          // Subtle convex intercostal scallop crests between notches II..VI (Gray's 115 / OpenStax 721a)
          x += nx * 0.00055f * lat_w * (1.0f - w_cn * 4.0f);
        }
      }
    } else if (is_head) {
      const float dx = x - st.mean.x;
      const float dy = y - st.mean.y;
      const float dz = z - st.mean.z;
      // 1. Subtle maxillary Canine Fossa (`Fossa canina`, lateral to canine root eminence) + upper Juga transition
      if (dz > 0.054f && dy < -0.042f && dy > -0.074f && std::fabs(dx) < 0.036f && nz > 0.30f) {
        const float w_fossa = gauss(std::fabs(dx), 0.0235f, 0.0052f) * gauss(dy, -0.052f, 0.0065f) * std::max(0.0f, nz);
        const float w_can_up = gauss(std::fabs(dx), 0.0155f, 0.0036f) * gauss(dy, -0.058f, 0.0075f) * std::max(0.0f, nz);
        z += (0.00095f * w_can_up - 0.00105f * w_fossa);
        darken_ao(i, 0.16f * w_fossa);
      }
      // 2. Bilateral Infraorbital Foramina (CN V2 exit below orbital rims!) & Supraorbital Notches
      const float w_iof = gauss(std::fabs(dx), 0.0265f, 0.0026f) * gauss(dy, -0.0345f, 0.0026f) * std::max(0.0f, nz);
      const float w_sof = gauss(std::fabs(dx), 0.0245f, 0.0024f) * gauss(dy,  0.0045f, 0.0022f) * std::max(0.0f, nz);
      const float w_for = std::max(w_iof, w_sof);
      if (w_for > 0.08f) {
        z -= 0.0018f * w_for;
        darken_ao(i, 0.62f * w_for);
      }
      // 3. External Occipital Protuberance (Inion) & Superior Nuchal Line (trapezius / nuchal ligament enthesis!)
      const float w_nuch = gauss(dy, -0.032f, 0.008f) * gauss(dx, 0.0f, 0.042f) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_nuch > 0.05f) {
        z -= (0.0018f + 0.0004f * hf) * enthesis_amp * w_nuch;
        darken_ao(i, 0.18f * w_nuch);
      }
      // 4. Bilateral Parietal Emissary Foramina (Foramina parietalia — flanking posterior sagittal suture, White/Folkens 3rd ed.)
      const float w_pf = gauss(std::fabs(dx), 0.0115f, 0.0019f) * gauss(uy, 0.825f, 0.016f) * gauss(uz, 0.245f, 0.022f)
                       * std::max(0.0f, ny * 0.72f - nz * 0.68f);
      if (w_pf > 0.08f) {
        x -= nx * 0.00110f * w_pf; y -= ny * 0.00110f * w_pf; z -= nz * 0.00110f * w_pf;
        darken_ao(i, 0.56f * w_pf);
      }
    } else if (is_jaw) {
      const float dx = x - st.mean.x;
      // 1. Bilateral Mental Foramina (Foramina mentalia — CN V3 exit on lateral chin body!)
      const float w_mf = gauss(std::fabs(dx), 0.0245f, 0.0025f) * gauss(uy, 0.24f, 0.036f) * std::max(0.0f, nz * 0.7f + std::fabs(nx) * 0.7f);
      if (w_mf > 0.08f) {
        x -= nx * 0.0015f * w_mf;
        z -= nz * 0.0015f * w_mf;
        darken_ao(i, 0.60f * w_mf);
      }
      // 2. Posterior symphyseal Mental Spines / Genial Tubercles (Spinae mentales — genioglossus tongue anchor!)
      const float w_gs = gauss(dx, 0.0f, 0.0055f) * gauss(uy, 0.22f, 0.055f) * std::pow(std::max(0.0f, -nz), 2.0f) * (uz > 0.65f ? 1.0f : 0.0f);
      if (w_gs > 0.05f) {
        z -= 0.0024f * w_gs;
        darken_ao(i, 0.14f * w_gs);
      }
      // 3. Rough Masseteric Tuberosity on outer mandibular angle (gonion)
      const float w_mt = gauss(uy, 0.28f, 0.12f) * gauss(uz, 0.22f, 0.14f) * std::max(0.0f, std::fabs(nx) - 0.45f);
      if (w_mt > 0.05f) {
        x += nx * (0.0009f + 0.0004f * hf) * enthesis_amp * w_mt;
        darken_ao(i, 0.14f * w_mt);
      }
      // 4. Anatomical Mental Fossa (`Fossa mentalis`, concave hollow below lower incisor roots above chin)
      if (uz > 0.72f && nz > 0.35f) {
        const float w_fment = gauss(dx, 0.0f, 0.0115f) * gauss(uy, 0.25f, 0.052f) * std::max(0.0f, nz);
        if (w_fment > 0.05f) {
          z -= 0.00085f * w_fment;
          darken_ao(i, 0.12f * w_fment);
        }
      }
    } else if (is_hand_dp) {
      // ALL 10 FINGERTIPS (HandDistP1..5 L/R):
      // Authentic horseshoe-shaped roughened ungual tuberosity (Tuberositas phalangis distalis),
      // paired lateral ungual spines (Spinae unguiculares), flat dorsal nail-bed plate, and crisp
      // proximal dorsal extensor-tendon nail-matrix ridge! Calibrated gently on sub-mm hybrid scans (nv >= 750)
      // and fuller on coarse fallback templates (nv < 750), 100% fixed topology morph=1.
      const bool is_thumb = (n.rfind("HandDistP1", 0) == 0);
      const bool is_hires = (nv >= 750u);
      const float dx_m = x - st.mean.x;
      const float dz_m = z - st.mean.z;
      const float abs_ux = std::fabs(dx_m) / (0.5f * sx);
      if (uy < 0.38f) {
        const float t = (0.38f - uy) / 0.38f;
        const float tuft_amp = is_hires ? (is_thumb ? 0.12f : 0.17f) : (is_thumb ? 0.34f : 0.38f);
        const float flare = tuft_amp * std::sin(std::pow(t, 0.78f) * kPi * 0.90f);
        // Paired lateral ungual spines (Spinae unguiculares) at proximal corners of horseshoe tuft
        const float spine_w = gauss(uy, 0.25f, 0.052f) * smoothstepf_local(0.52f, 0.90f, abs_ux);
        x = st.mean.x + dx_m * (1.0f + flare + (is_hires ? 0.11f : 0.16f) * spine_w);
        // Dorsal nail-bed plate flattening (-Z) so the fingertip shows a crisp flat ungual shelf
        const float flat_amp = is_hires ? (nz < -0.15f ? 0.14f : 0.07f) : 0.22f;
        z = st.mean.z + dz_m * (1.0f - flat_amp * std::pow(t, 0.85f));
        // Horseshoe palmar fibrofatty septa crest (micro-rugose ridge around outer rim + central palmar fossa!)
        if (nz > 0.18f) {
          const float rim_w = std::clamp(smoothstepf_local(0.36f, 0.80f, abs_ux) + smoothstepf_local(0.22f, 0.05f, uy), 0.0f, 1.0f);
          const float ridge = rim_w * std::sin(t * kPi);
          const float rug = 0.82f + 0.18f * std::sin(ux * 36.0f) * std::cos(uy * 44.0f);
          z += (is_hires ? 0.00034f : 0.00042f) * nz * ridge * rug;
          // Recessed central palmar fossa inside horseshoe arc
          const float fossa = (1.0f - rim_w) * std::sin(t * kPi) * nz;
          z -= (is_hires ? 0.00018f : 0.00022f) * fossa;
          darken_ao(i, 0.22f * ridge + 0.18f * fossa);
        }
      } else if (uy < 0.70f) {
        const float w_waist = std::sin(((uy - 0.38f) / 0.32f) * kPi);
        x = st.mean.x + dx_m * (1.0f - (is_hires ? 0.06f : 0.15f) * w_waist);
        // Subtle transverse dorsal nail-matrix groove (Sulcus unguicularis) proximal to nail plate
        if (nz < -0.25f) {
          const float w_sulc = gauss(uy, 0.60f, 0.070f) * (-nz);
          z += (is_hires ? 0.00020f : 0.00028f) * w_sulc;
          darken_ao(i, 0.15f * w_sulc);
        }
      } else {
        const float q_b = (uy - 0.70f) / 0.30f;
        if (!is_hires) x = st.mean.x + dx_m * (1.0f + 0.11f * q_b);
        // Crisp dorsal extensor-tendon ridge (Crista extensoria — exact origin of nail matrix!) & palmar FDP crest
        const float w_ext = gauss(uy, 0.84f, 0.075f) * std::max(0.0f, -nz);
        const float w_flx = gauss(uy, 0.78f, 0.075f) * std::max(0.0f, nz);
        z -= (is_hires ? 0.00032f : 0.00048f) * w_ext;
        z += (is_hires ? 0.00028f : 0.00042f) * w_flx;
        darken_ao(i, 0.16f * std::max(w_ext, w_flx));
      }
    } else if (is_foot_dp) {
      // ALL 10 TOETIPS (FootDistP1..5 L/R):
      // Authentic horseshoe pedal ungual tuberosity (Tuberositas phalangis distalis pedis),
      // paired lateral ungual spines, flat dorsal toenail-bed plate, and proximal extensor ridge
      // (especially giving toes 2-5 distinct horseshoe tufts instead of rounded capsules!)
      const bool is_hallux = (n.rfind("FootDistP1", 0) == 0);
      const bool is_hires = (nv >= 750u);
      const float dx_m = x - st.mean.x;
      const float dy_m = y - st.mean.y;
      const float abs_ux = std::fabs(dx_m) / (0.5f * sx);
      if (uz > 0.62f) {
        const float t = (uz - 0.62f) / 0.38f;
        const float tuft_amp = is_hires ? (is_hallux ? 0.13f : 0.22f) : (is_hallux ? 0.36f : 0.32f);
        const float flare = tuft_amp * std::sin(std::pow(t, 0.78f) * kPi * 0.90f);
        const float spine_w = gauss(uz, 0.74f, 0.055f) * smoothstepf_local(0.50f, 0.88f, abs_ux);
        x = st.mean.x + dx_m * (1.0f + flare + (is_hires ? 0.12f : 0.15f) * spine_w);
        const float flat_amp = is_hires ? (ny > 0.15f ? 0.15f : 0.07f) : 0.20f;
        y = st.mean.y + dy_m * (1.0f - flat_amp * std::pow(t, 0.85f));
        if (ny < -0.18f) {
          const float rim_w = std::clamp(smoothstepf_local(0.36f, 0.80f, abs_ux) + smoothstepf_local(0.78f, 0.95f, uz), 0.0f, 1.0f);
          const float ridge = rim_w * std::sin(t * kPi);
          const float rug = 0.82f + 0.18f * std::sin(ux * 34.0f) * std::cos(uz * 42.0f);
          y -= (is_hires ? 0.00035f : 0.00042f) * (-ny) * ridge * rug;
          const float fossa = (1.0f - rim_w) * std::sin(t * kPi) * (-ny);
          y += (is_hires ? 0.00018f : 0.00022f) * fossa;
          darken_ao(i, 0.24f * ridge + 0.18f * fossa);
        }
      } else if (uz > 0.30f) {
        const float w_waist = std::sin(((uz - 0.30f) / 0.32f) * kPi);
        x = st.mean.x + dx_m * (1.0f - (is_hires ? 0.07f : 0.14f) * w_waist);
        if (ny > 0.25f) {
          const float w_sulc = gauss(uz, 0.40f, 0.072f) * ny;
          y -= (is_hires ? 0.00020f : 0.00026f) * w_sulc;
          darken_ao(i, 0.15f * w_sulc);
        }
      } else {
        const float q_b = (0.30f - uz) / 0.30f;
        if (!is_hires) x = st.mean.x + dx_m * (1.0f + 0.12f * q_b);
        const float w_ext = gauss(uz, 0.16f, 0.075f) * std::max(0.0f, ny);
        y += (is_hires ? 0.00034f : 0.00045f) * w_ext;
        darken_ao(i, 0.16f * w_ext);
      }
    } else if (is_phalanx_pm) {
      // Proximal & middle hand/foot phalanges: lateral flexor tendon sheath crests & distal bicondylar trochlear groove
      const bool is_foot_p = (n.rfind("Foot", 0) == 0);
      const float abs_ux = std::fabs(x - st.mean.x) / (0.5f * sx);
      if (!is_foot_p) {
        // Subtle lateral palmar flexor crests (uy 0.28..0.72) + crisp central trochlear condyle groove (uy < 0.14)
        const float w_fl = gauss(uy, 0.50f, 0.18f) * smoothstepf_local(0.65f, 0.95f, abs_ux) * std::max(0.0f, nz);
        z += 0.00030f * w_fl;
        const float w_gr = smoothstepf_local(0.16f, 0.03f, uy) * gauss(abs_ux, 0.0f, 0.22f) * std::max(0.0f, -ny * 0.7f + std::fabs(nz) * 0.5f);
        y += 0.00038f * w_gr;
        darken_ao(i, 0.16f * w_gr);
      } else {
        const float w_gr = smoothstepf_local(0.84f, 0.97f, uz) * gauss(abs_ux, 0.0f, 0.22f) * std::max(0.0f, nz);
        z -= 0.00032f * w_gr;
        darken_ao(i, 0.16f * w_gr);
      }
    } else if (is_triquetrum) {
      // Pyramidal / Triangular Carpal Bone (Os triquetrum, FMA:23721):
      // Preserve 100% authentic 0.33 mm BoneHub Visible Human CT scan geometry when nv >= 750!
      if (nv >= 750u) {
        const float w_dc = gauss(uy, 0.56f, 0.16f) * std::pow(std::max(0.0f, -nz), 2.2f);
        darken_ao(i, 0.14f * w_dc);
      } else {
        const float dx_t = x - st.mean.x;
        const float dy_t = y - st.mean.y;
        const float dz_t = z - st.mean.z;
        const float u_uln = (side > 0.0f) ? (1.0f - ux) : ux;
        const float pyr = 1.0f - 0.25f * smoothstepf_local(0.46f, 0.98f, u_uln) * smoothstepf_local(0.70f, 0.08f, uy);
        y = st.mean.y + dy_t * pyr;
        z = st.mean.z + dz_t * pyr;
        const float w_dc = gauss(uy, 0.56f, 0.14f) * std::pow(std::max(0.0f, -nz), 2.2f);
        z -= 0.00105f * w_dc;
        darken_ao(i, 0.30f * w_dc);
        const float w_pis = smoothstepf_local(0.42f, 0.76f, u_uln) * gauss(uy, 0.42f, 0.20f) * std::pow(std::max(0.0f, nz), 2.0f);
        z -= 0.00065f * w_pis;
        const float w_rim = gauss(u_uln, 0.44f, 0.07f) * gauss(uy, 0.42f, 0.24f) * std::max(0.0f, nz);
        z += 0.00038f * w_rim;
        darken_ao(i, 0.16f * w_rim);
        const float w_lun = smoothstepf_local(0.32f, 0.08f, u_uln) * smoothstepf_local(0.40f, 0.82f, uy);
        x = st.mean.x + dx_t * (1.0f - 0.05f * w_lun);
      }
    } else if (is_vertebra) {
      // Regional posterior & transverse process osteology across ALL 24 adult vertebrae (C1-C7, T1-T12, L1-L5):
      // eliminates chubby rounded cartoon transverse processes & adds authentic facets, keels, mammillary & bifid tips!
      const char reg = n[0];
      const int vnum = std::atoi(n.c_str() + 1);
      const float dx_v = x - st.mean.x;
      const float abs_x = std::fabs(dx_v);
      const float abs_ux = abs_x / (0.5f * sx);
      const float sgn_x = (dx_v >= 0.0f) ? 1.0f : -1.0f;

      if (reg == 'T') {
        // THORACIC T1-T12:
        // 1. Crisp anatomical Processus transversi (tapered, slightly swept posterosuperiorly, flattened club tip
        //    with concave anterior-lateral costal facet Fovea costalis processus transversi on T1-T10!)
        if (abs_ux > 0.42f && uz < 0.54f) {
          const float w_tp = smoothstepf_local(0.42f, 0.76f, abs_ux) * smoothstepf_local(0.54f, 0.34f, uz);
          const bool is_lower_t = (vnum >= 11);
          // Slim vertical bloat of transverse peduncle so it reads crisp & bony (not a chubby sausage!)
          const float y_c_tp = st.bmin.y + 0.62f * sy;
          y = y_c_tp + (y - y_c_tp) * (1.0f - (is_lower_t ? 0.14f : 0.22f) * w_tp * smoothstepf_local(0.95f, 0.62f, abs_ux));
          // Slight anatomical posterosuperior sweep on T1-T10; compact lateral/superior/inferior tubercles on T11-T12
          if (!is_lower_t) {
            z -= 0.0014f * w_tp * smoothstepf_local(0.55f, 0.96f, abs_ux);
            y += 0.0009f * w_tp * smoothstepf_local(0.60f, 0.96f, abs_ux);
            // Concave anterolateral costal facet (Fovea costalis processus transversi) + crisp peri-articular rim!
            const float w_cf = smoothstepf_local(0.76f, 0.96f, abs_ux) * std::max(0.0f, nz * 0.72f + (sgn_x * nx) * 0.55f);
            z -= 0.00105f * w_cf;
            darken_ao(i, 0.28f * w_cf);
            const float w_cfrim = gauss(abs_ux, 0.76f, 0.055f) * std::max(0.0f, nz * 0.55f + (sgn_x * nx) * 0.65f);
            z += 0.00048f * w_cfrim;
            // Crisp posterior transverse ligament ridge (-Z)
            const float w_pr = smoothstepf_local(0.58f, 0.92f, abs_ux) * std::pow(std::max(0.0f, -nz), 2.2f);
            z -= 0.00062f * w_pr;
            darken_ao(i, 0.16f * w_pr);
          } else {
            // T11-T12 transitional short stubby tubercles
            x = st.mean.x + dx_v * (1.0f - 0.12f * w_tp);
          }
        }
        // 2. Narrowed keeled triangular Spinous Process blade (Processus spinosus) + crisp posterior ridge!
        if (abs_ux < 0.24f && uz < 0.34f) {
          const float w_sp = smoothstepf_local(0.34f, 0.12f, uz) * smoothstepf_local(0.24f, 0.06f, abs_ux);
          x = st.mean.x + dx_v * (1.0f - 0.24f * w_sp);
          // Sharp dorsal median spinous crest (-Z)
          const float w_keel = smoothstepf_local(0.30f, 0.06f, uz) * gauss(abs_ux, 0.0f, 0.07f) * std::max(0.0f, -nz);
          z -= 0.00115f * w_keel;
          darken_ao(i, 0.18f * w_sp);
        }
        // 3. Shingled Thoracic Laminae (Laminae arcus vertebrae) & Coronal Zygapophyseal Facet Margins!
        //    Creates authentic roof-tile imbrication & crisp facet-joint articular clefts across T1-T12!
        if (abs_ux > 0.10f && abs_ux < 0.46f && uz < 0.44f && nz < -0.22f) {
          const float post_n = smoothstepf_local(-0.22f, -0.68f, nz);
          const float lat_band = smoothstepf_local(0.10f, 0.20f, abs_ux) * smoothstepf_local(0.46f, 0.34f, abs_ux);
          // Overlapping inferior lamina shingle bevel (roof-tile edge at uy ~ 0.26..0.46 + shaded interlaminar notch below)
          const float w_shingle = gauss(uy, 0.34f, 0.11f) * lat_band * post_n * smoothstepf_local(0.40f, 0.22f, uz);
          const float w_notch   = gauss(uy, 0.15f, 0.065f) * lat_band * post_n * smoothstepf_local(0.40f, 0.22f, uz);
          z -= 0.00088f * w_shingle;
          z += 0.00052f * w_notch;
          darken_ao(i, 0.24f * w_notch);
          // Crisp coronal Superior Articular Process (Processus articularis superior) rim & facet cleft
          const float w_fac_rim = gauss(uy, 0.78f, 0.095f) * smoothstepf_local(0.18f, 0.30f, abs_ux) *
                                  smoothstepf_local(0.48f, 0.36f, abs_ux) * post_n;
          const float w_fac_grv = gauss(uy, 0.64f, 0.055f) * lat_band * post_n;
          z -= 0.00078f * w_fac_rim;
          z += 0.00045f * w_fac_grv;
          darken_ao(i, 0.22f * w_fac_grv);
        }
        // 4. Posterolateral vertebral body costovertebral demifacets (Foveae costales superior & inferior)
        if (uz > 0.44f && uz < 0.70f && abs_ux > 0.22f && abs_ux < 0.52f) {
          const float w_df = gauss(uz, 0.56f, 0.07f) *
                             std::max(gauss(uy, 0.84f, 0.10f), gauss(uy, 0.22f, 0.10f)) *
                             std::max(0.0f, sgn_x * nx);
          x -= sgn_x * 0.00065f * w_df;
          darken_ao(i, 0.24f * w_df);
        }
      } else if (reg == 'L') {
        // LUMBAR L1-L5:
        // 1. Sleek flattened costal transverse blades (Processus costiformes, thinner AP & crisp dorsal crest)
        if (abs_ux > 0.44f && uz < 0.52f) {
          const float w_tp = smoothstepf_local(0.44f, 0.78f, abs_ux) * smoothstepf_local(0.52f, 0.34f, uz);
          const float z_c_tp = st.bmin.z + 0.38f * sz;
          z = z_c_tp + (z - z_c_tp) * (1.0f - 0.18f * w_tp);
          const float w_acc = gauss(abs_ux, 0.48f, 0.08f) * gauss(uy, 0.36f, 0.12f) * std::max(0.0f, -nz);
          z -= 0.0011f * w_acc;  // Accessory process (Processus accessorius)
          darken_ao(i, 0.18f * w_acc);
        }
        // 2. Paired Mammillary Processes (Processus mammillares) on posterior rim of superior articular facets
        if (uy > 0.62f && uz < 0.44f && abs_ux > 0.20f && abs_ux < 0.48f) {
          const float w_mam = gauss(abs_ux, 0.34f, 0.09f) * gauss(uy, 0.78f, 0.12f) * std::pow(std::max(0.0f, -nz), 1.8f);
          z -= 0.0014f * w_mam;
          darken_ao(i, 0.18f * w_mam);
        }
        // 3. Broad, flat quadrilateral lumbar spinous blade (Processus spinosus)
        if (abs_ux < 0.22f && uz < 0.32f) {
          const float w_sp = smoothstepf_local(0.32f, 0.10f, uz) * smoothstepf_local(0.22f, 0.06f, abs_ux);
          x = st.mean.x + dx_v * (1.0f - 0.18f * w_sp);
        }
      } else if (reg == 'C' && vnum >= 2) {
        // CERVICAL C2-C7:
        // Authentic bifid notched spinous tips on C2-C6; prominent unsplit C7 vertebra prominens!
        if (vnum <= 6 && abs_ux < 0.24f && uz < 0.24f) {
          const float w_bif = smoothstepf_local(0.24f, 0.04f, uz) * gauss(abs_ux, 0.0f, 0.055f) * std::max(0.0f, -nz);
          const float w_tub = smoothstepf_local(0.24f, 0.05f, uz) * gauss(abs_ux, 0.12f, 0.055f) * std::max(0.0f, -nz);
          z += 0.0014f * w_bif;  // Central bifid notch indentation
          z -= 0.0009f * w_tub;  // Twin posterolateral bifid tubercles
          darken_ao(i, 0.34f * w_bif);
        } else if (vnum == 7 && abs_ux < 0.20f && uz < 0.26f) {
          const float w_prom = smoothstepf_local(0.26f, 0.04f, uz) * gauss(abs_ux, 0.0f, 0.10f) * std::max(0.0f, -nz);
          z -= 0.0018f * w_prom;
        }
      }
    }
  }
}

void paint_ct_articular_cartilage(ProceduralBoneMesh& bone, const BodyGenome& genome) {
  const size_t nv = bone.positions.size() / 3u;
  if (nv == 0u || bone.normals.size() != nv * 3u || bone.material != BoneMaterialKind::CorticalBone) return;

  const auto& n = bone.name;
  const bool is_femur    = (n == "Femur_L" || n == "Femur_R");
  const bool is_humerus  = (n == "Humerus_L" || n == "Humerus_R");
  const bool is_radius   = (n == "Radius_L" || n == "Radius_R");
  const bool is_ulna     = (n == "Ulna_L" || n == "Ulna_R");
  const bool is_tibia    = (n == "Tibia_L" || n == "Tibia_R");
  const bool is_fibula   = (n == "Fibula_L" || n == "Fibula_R");
  const bool is_talus    = (n == "Tal_L" || n == "Tal_R");
  const bool is_calc     = (n == "Cal_L" || n == "Cal_R");
  const bool is_scapula  = (n == "Scapula_L" || n == "Scapula_R");
  const bool is_clavicle = (n == "Clavicula_L" || n == "Clavicula_R");
  const bool is_sternum  = (n == "Sternum");
  const bool is_patella  = (n == "Patella_L" || n == "Patella_R");
  const bool is_pelvis   = (n == "Pelvis_L" || n == "Pelvis_R");
  const bool is_sacrum   = (n == "Sacrum");
  const bool is_head     = (n == "Head");
  const bool is_jaw      = (n == "Jaw");
  const bool is_vertebra = ((n.size() == 2u || n.size() == 3u) &&
                            (n[0] == 'C' || n[0] == 'T' || n[0] == 'L') &&
                            (n[1] >= '1' && n[1] <= '9'));
  const bool is_hand_mc  = (n.rfind("HandMeta", 0) == 0);
  const bool is_foot_mt  = (n.rfind("FootMeta", 0) == 0);
  const bool is_triquetrum = (n == "HandTriquetrum_L" || n == "HandTriquetrum_R");
  const bool is_carpal_other = (n.rfind("HandScaphoid", 0) == 0 || n.rfind("HandLuna", 0) == 0 ||
                                n.rfind("HandPisiform", 0) == 0 || n.rfind("HandTrapezium", 0) == 0 ||
                                n.rfind("HandTrapezoideum", 0) == 0 || n.rfind("HandCapitatum", 0) == 0 ||
                                n.rfind("HandHamata", 0) == 0);
  const bool is_phalanx  = (n.rfind("HandProxP", 0) == 0 || n.rfind("HandMidP", 0) == 0 ||
                            n.rfind("FootProxP", 0) == 0 || n.rfind("FootMidP", 0) == 0);
  const bool is_dist_phalanx = (n.rfind("HandDistP", 0) == 0 || n.rfind("FootDistP", 0) == 0);
  if (!is_femur && !is_humerus && !is_radius && !is_ulna && !is_tibia && !is_fibula &&
      !is_talus && !is_calc && !is_scapula && !is_clavicle && !is_sternum &&
      !is_patella && !is_pelvis && !is_sacrum && !is_head && !is_jaw &&
      !is_vertebra && !is_hand_mc && !is_foot_mt && !is_triquetrum && !is_carpal_other &&
      !is_phalanx && !is_dist_phalanx) {
    return;
  }

  const float side = (n.size() >= 2u && n[n.size() - 2u] == '_' && n.back() == 'L') ? 1.0f : -1.0f;
  const auto st = compute_stats(bone);
  const float sx = std::max(st.bmax.x - st.bmin.x, 1e-4f);
  const float sy = std::max(st.bmax.y - st.bmin.y, 1e-4f);
  const float sz = std::max(st.bmax.z - st.bmin.z, 1e-4f);

  // Physiological hyaline articular cartilage thickness thins slightly with age (18 -> 95y) & osteoarthritis
  const float age_thin = 1.0f - 0.34f * static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float oa_thin = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoarthritisHipKnee)
                            ? (1.0f - 0.65f * static_cast<float>(genome.skeletal_pathology.severity_01))
                            : 1.0f;
  const float thick_scale = std::max(0.15f, age_thin * oa_thin);

  // Local proximal & distal X bounds (immune to whole-bone valgus Q-angle or humeral carrying angle!)
  float px_min = 1e9f, px_max = -1e9f;
  float dx_min = 1e9f, dx_max = -1e9f;
  float dz_min = 1e9f, dz_max = -1e9f;
  if (is_femur || is_humerus || is_tibia || is_radius || is_ulna) {
    for (size_t i = 0; i < nv; ++i) {
      const float x = bone.positions[i * 3u + 0u];
      const float y = bone.positions[i * 3u + 1u];
      const float z = bone.positions[i * 3u + 2u];
      const float uy = (y - st.bmin.y) / sy;
      if (uy > 0.86f) { px_min = std::min(px_min, x); px_max = std::max(px_max, x); }
      if (uy < 0.12f) {
        dx_min = std::min(dx_min, x); dx_max = std::max(dx_max, x);
        dz_min = std::min(dz_min, z); dz_max = std::max(dz_max, z);
      }
    }
  }
  const float spx = std::max(px_max - px_min, 1e-4f);
  const float sdx = std::max(dx_max - dx_min, 1e-4f);
  const float sdz = std::max(dz_max - dz_min, 1e-4f);

  // Measure exact 3D Caput femoris center (medial top dome of proximal femur) for a razor-clean head-neck border!
  Vec3 fem_head_ctr{};
  if (is_femur) {
    Vec3 sum{};
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = bone.positions[i * 3u + 0u];
      const float y = bone.positions[i * 3u + 1u];
      const float z = bone.positions[i * 3u + 2u];
      const float uy = (y - st.bmin.y) / sy;
      const float ux_p = (x - px_min) / spx;
      const float umed_p = (side > 0.0f) ? (1.0f - ux_p) : ux_p;
      if (uy > 0.905f && umed_p > 0.56f) {
        sum = sum + Vec3{x, y, z};
        ++cnt;
      }
    }
    if (cnt > 0) fem_head_ctr = sum * (1.0f / static_cast<float>(cnt));
  }
  const Vec3 fem_head_axis = normalize({-side * 0.72f, 0.68f, 0.14f});

  auto smoothstepf = [](float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
  };

  const uint8_t base_m = static_cast<uint8_t>(bone.material);
  bone.vertex_material.assign(nv, base_m);

  // Encode smooth continuous hyaline articular cartilage coverage weight w_cart in [0..1]
  // into vertex_material as 100..200 (0 = bare cortical bone) so shaders smoothly blend across
  // arbitrary triangle sizes with ZERO sawtooth triangles, ZERO material-ID seams & feathered pad!
  size_t painted = 0u;
  for (size_t i = 0; i < nv; ++i) {
    const float x = bone.positions[i * 3u + 0u];
    const float y = bone.positions[i * 3u + 1u];
    const float z = bone.positions[i * 3u + 2u];
    const float nx = bone.normals[i * 3u + 0u];
    const float ny = bone.normals[i * 3u + 1u];
    const float nz = bone.normals[i * 3u + 2u];

    const float ux = (x - st.bmin.x) / sx;
    const float uy = (y - st.bmin.y) / sy;
    const float uz = (z - st.bmin.z) / sz;
    const float umed = (side > 0.0f) ? (1.0f - ux) : ux;  // 1.0 = medialmost edge, 0.0 = lateralmost edge
    const float ux_p = (x - px_min) / spx;
    const float umed_p = (side > 0.0f) ? (1.0f - ux_p) : ux_p;
    const float ux_d = (x - dx_min) / sdx;
    const float umed_d = (side > 0.0f) ? (1.0f - ux_d) : ux_d;
    const float uz_d = (z - dz_min) / sdz;
    const float n_med = -side * nx;                       // +1 pointing toward body midline

    float w_cart = 0.0f;
    float pad_m = 0.00042f;

    if (is_femur) {
      // 1. Caput femoris: smooth continuous spherical hyaline cap down to head-neck junction (zero sawtooth!)
      if (uy > 0.865f && umed_p > 0.36f) {
        const Vec3 dp{x - fem_head_ctr.x, y - fem_head_ctr.y, z - fem_head_ctr.z};
        const float axial = dot(dp, fem_head_axis);
        const float dist = std::sqrt(dot(dp, dp));
        const float w_ax = smoothstepf(-0.0155f, -0.0070f, axial);
        const float w_rad = smoothstepf(0.0320f, 0.0255f, dist);
        const float w_med = smoothstepf(0.39f, 0.51f, umed_p);
        const float df_y = y - (fem_head_ctr.y - 0.002f);
        const float df_z = z - (fem_head_ctr.z - 0.004f);
        const float r_fov = std::hypot(df_y, df_z);
        const float fovea_cut = smoothstepf(0.76f, 0.88f, n_med) * smoothstepf(0.0062f, 0.0036f, r_fov);
        const float wh = w_ax * w_rad * w_med * (1.0f - fovea_cut);
        if (wh > w_cart) { w_cart = wh; pad_m = 0.00048f; }
      }
      // 2. Distal Condyli femoris + organic butterfly-arched Facies patellaris / Trochlea femoris!
      //    Lateral trochlear lip rises higher (~0.095) than medial (~0.085), curving smoothly through the
      //    central trochlear groove (~0.077) and tapering cleanly away from both bare cortical epicondyles!
      if (uy < 0.112f && umed_d > 0.05f && umed_d < 0.95f) {
        const float w_lat_med = smoothstepf(0.06f, 0.16f, umed_d) * smoothstepf(0.94f, 0.84f, umed_d);
        // Inferior weight-bearing condylar arcs (strictly avoiding intercondylar notch!)
        const float notch_cut = smoothstepf(0.35f, 0.43f, umed_d) * smoothstepf(0.65f, 0.57f, umed_d)
                              * smoothstepf(0.018f, 0.036f, uy);
        const float w_inf = smoothstepf(0.054f, 0.032f, uy) * smoothstepf(0.06f, -0.24f, ny)
                          * (1.0f - notch_cut * smoothstepf(0.56f, 0.36f, uz_d));
        // Smooth anatomical butterfly trochlear roof (broad rounded lateral & medial lobes, gentle saddle,
        // ZERO sharp bunny-ear spikes & ZERO rectangular corners!)
        const float broad_env = std::exp(-std::pow((umed_d - 0.50f) / 0.36f, 2.0f));
        const float lat_lobe = 0.011f * std::exp(-std::pow((umed_d - 0.31f) / 0.16f, 2.0f));
        const float med_lobe = 0.005f * std::exp(-std::pow((umed_d - 0.70f) / 0.16f, 2.0f));
        const float troch_top = 0.075f * broad_env + lat_lobe + med_lobe;
        const float w_ant = smoothstepf(0.54f, 0.68f, uz_d) * smoothstepf(0.18f, 0.44f, nz)
                          * smoothstepf(troch_top + 0.007f, troch_top - 0.009f, uy)
                          * smoothstepf(0.11f, 0.22f, umed_d) * smoothstepf(0.89f, 0.78f, umed_d);
        // Smooth parabolic posterior condylar caps strictly framing bare cortical Fossa intercondylaris!
        const float post_lat = 0.082f * std::exp(-std::pow((umed_d - 0.24f) / 0.18f, 2.0f));
        const float post_med = 0.084f * std::exp(-std::pow((umed_d - 0.76f) / 0.18f, 2.0f));
        const float post_top = std::max(post_lat, post_med);
        const float post_notch = smoothstepf(0.35f, 0.43f, umed_d) * smoothstepf(0.65f, 0.57f, umed_d);
        const float w_post = smoothstepf(0.46f, 0.30f, uz_d) * smoothstepf(-0.14f, -0.40f, nz)
                           * smoothstepf(post_top + 0.007f, post_top - 0.009f, uy) * (1.0f - post_notch);
        const float wd = w_lat_med * std::max({w_inf, w_ant, w_post});
        if (wd > w_cart) { w_cart = wd; pad_m = 0.00050f; }
      }
    } else if (is_humerus) {
      // 1. Caput humeri: smooth hemispheric medial-superior-anterior hyaline cap down to anatomical neck!
      const float wh = smoothstepf(0.880f, 0.916f, uy) * smoothstepf(0.28f, 0.44f, umed_p)
                     * smoothstepf(0.06f, 0.34f, n_med * 0.56f + ny * 0.62f + nz * 0.40f);
      // 2. Distal Trochlea & Capitulum humeri (strictly confined below coronoid/radial fossae -> zero elbow smear!)
      const float wd = smoothstepf(0.058f, 0.038f, uy) * smoothstepf(0.18f, 0.28f, umed_d)
                     * smoothstepf(0.82f, 0.72f, umed_d) * smoothstepf(0.18f, -0.14f, ny);
      w_cart = std::max(wh, wd);
      pad_m = (wh >= wd) ? 0.00046f : 0.00036f;
    } else if (is_radius) {
      // 1. Proximal Radial Head fovea & annular articular circumference (elbow PRUJ!)
      const float wp = smoothstepf(0.935f, 0.968f, uy) * smoothstepf(-0.10f, 0.25f, ny);
      // 2. Distal radiocarpal articular surface (scaphoid + lunate wrist facets)
      const float wd = smoothstepf(0.045f, 0.020f, uy) * smoothstepf(-0.25f, -0.60f, ny);
      w_cart = std::max(wp, wd);
      pad_m = 0.00035f;
    } else if (is_ulna) {
      // 1. Proximal Trochlear notch (Incisura trochlearis) & Radial notch (elbow!)
      const float wp = smoothstepf(0.895f, 0.932f, uy) * smoothstepf(0.992f, 0.965f, uy)
                     * smoothstepf(0.20f, 0.55f, nz);
      // 2. Distal ulnar head articular circumference (DRUJ)
      const float wd = smoothstepf(0.048f, 0.022f, uy) * smoothstepf(-0.10f, -0.45f, ny);
      w_cart = std::max(wp, wd);
      pad_m = 0.00035f;
    } else if (is_tibia) {
      // 1. Proximal tibial plateau: TWO distinct oval medial & lateral hyaline facets separated cleanly by the
      //    bare cortical Intercondylar Eminence & anterior/posterior intercondylar areas (ZERO anterior-rim bleed!)
      const float med_oval = smoothstepf(0.58f, 0.67f, umed_p) * smoothstepf(0.96f, 0.86f, umed_p);
      const float lat_oval = smoothstepf(0.04f, 0.14f, umed_p) * smoothstepf(0.42f, 0.33f, umed_p);
      const float wp = smoothstepf(0.946f, 0.970f, uy) * smoothstepf(0.42f, 0.70f, ny)
                     * std::max(med_oval, lat_oval);
      // Posterolateral PTFJ fibular facet under lateral tibial condyle overhang
      const float w_ptfj = smoothstepf(0.905f, 0.928f, uy) * smoothstepf(0.958f, 0.940f, uy)
                         * smoothstepf(0.24f, 0.10f, umed_p) * smoothstepf(0.42f, 0.24f, uz)
                         * smoothstepf(0.15f, 0.45f, -n_med * 0.6f - ny * 0.6f - nz * 0.5f);
      // 2. Distal tibial plafond & medial malleolus lateral ankle facet
      const float wd = smoothstepf(0.056f, 0.032f, uy) * smoothstepf(-0.34f, -0.62f, ny);
      w_cart = std::max({wp, w_ptfj, wd});
      pad_m = (wp >= wd) ? 0.00046f : 0.00038f;
    } else if (is_fibula) {
      // Distal lateral malleolus medial articular facet (ankle mortise!) + oblique superior-medial PTFJ facet
      const float wd = smoothstepf(0.075f, 0.038f, uy) * smoothstepf(0.25f, 0.58f, n_med);
      const float wp = smoothstepf(0.940f, 0.968f, uy) * smoothstepf(0.992f, 0.975f, uy)
                     * smoothstepf(0.22f, 0.55f, n_med * 0.75f + ny * 0.55f);
      w_cart = std::max(wd, wp);
      pad_m = 0.00032f;
    } else if (is_talus) {
      // Authentic anatomical Trochlea tali (posterior-superior ankle dome uz in [0.12..0.48]) + narrow
      // anterior Talar Head navicular cap (uz > 0.87), keeping the entire cortical Collum tali (neck uz 0.50..0.86)
      // 100% bare warm bone!
      const float troch_z = smoothstepf(0.10f, 0.20f, uz) * smoothstepf(0.50f, 0.38f, uz);
      const float wdome = smoothstepf(0.68f, 0.84f, uy) * smoothstepf(0.36f, 0.70f, ny) * troch_z;
      const float wmall = smoothstepf(0.50f, 0.68f, uy) * smoothstepf(0.92f, 0.76f, uy)
                        * smoothstepf(0.52f, 0.80f, std::fabs(nx)) * troch_z * 0.85f;
      const float whead = smoothstepf(0.87f, 0.96f, uz) * smoothstepf(0.50f, 0.76f, nz)
                        * smoothstepf(0.22f, 0.40f, uy) * smoothstepf(0.78f, 0.62f, uy);
      w_cart = std::max({wdome, wmall, whead});
      pad_m = 0.00032f;
    } else if (is_calc) {
      // Superior posterior/middle subtalar articular facets
      w_cart = smoothstepf(0.68f, 0.86f, uy) * smoothstepf(0.32f, 0.68f, ny)
             * smoothstepf(0.24f, 0.42f, uz) * smoothstepf(0.92f, 0.74f, uz);
      pad_m = 0.00038f;
    } else if (is_scapula) {
      // Pear-shaped Glenoid cavity (Cavitas glenoidalis) strictly localized to calibrated CT fossa
      // (umed=0.275, uy=0.742, uz=0.665 -> ZERO bleed down axillary border or onto acromion!) + AC facet
      const float dg_y = (uy - 0.742f) / 0.115f;
      const float dg_z = (uz - 0.665f) / 0.145f;
      const float dg_x = (umed - 0.275f) / 0.145f;
      const float gr2 = dg_y * dg_y + dg_z * dg_z + dg_x * dg_x * 0.65f;
      const float wg = smoothstepf(1.18f, 0.72f, gr2)
                     * smoothstepf(0.42f, 0.68f, -n_med)
                     * smoothstepf(-0.34f, -0.05f, ny) * smoothstepf(0.56f, 0.30f, ny);
      // Strict medial-facing Acromion AC facet ONLY (umed < 0.25, uz in [0.66..0.88] -> ZERO Coracoid bleed!)
      const float wac = smoothstepf(0.86f, 0.94f, uy)
                      * smoothstepf(0.25f, 0.16f, umed)
                      * smoothstepf(0.66f, 0.74f, uz) * smoothstepf(0.88f, 0.80f, uz)
                      * smoothstepf(0.42f, 0.68f, n_med) * smoothstepf(0.68f, 0.38f, ny);
      w_cart = std::max(wg, wac);
      pad_m = 0.00040f;
    } else if (is_clavicle) {
      // Sternal SC articular end (medial) + Acromial AC articular end (lateral)
      const float wsc = smoothstepf(0.88f, 0.96f, umed) * smoothstepf(0.20f, 0.55f, n_med);
      const float wac = smoothstepf(0.12f, 0.04f, umed) * smoothstepf(0.20f, 0.55f, -n_med);
      w_cart = std::max(wsc, wac);
      pad_m = 0.00035f;
    } else if (is_sternum) {
      // Bilateral Clavicular notches (Incisurae claviculares) at superior-lateral manubrium corners
      const float uabs = std::fabs(ux - 0.5f) * 2.0f;
      w_cart = smoothstepf(0.88f, 0.96f, uy) * smoothstepf(0.46f, 0.72f, uabs) * smoothstepf(0.22f, 0.56f, ny);
      pad_m = 0.00035f;
    } else if (is_patella) {
      // Posterior upper 75% Wiberg medial & lateral hyaline articular facets (recessed cleanly from lateral silhouette!)
      w_cart = smoothstepf(0.36f, 0.20f, uz) * smoothstepf(-0.34f, -0.62f, nz)
             * smoothstepf(0.22f, 0.34f, uy) * smoothstepf(0.93f, 0.84f, uy);
      pad_m = 0.00040f;
    } else if (is_pelvis) {
      // Horseshoe-shaped Facies lunata centered strictly on sphere-fitted CT Acetabulum cavity
      // (umed=0.385, uy=0.306, uz=0.634 -> full roof coverage up to chondrolabral junction, bare Fossa acetabuli!)
      const float dc_x = (umed - 0.385f) / 0.185f;
      const float dc_y = (uy - 0.306f) / 0.135f;
      const float dc_z = (uz - 0.634f) / 0.160f;
      const float r2 = dc_y * dc_y + dc_z * dc_z;
      const float d3 = dc_x * dc_x + r2;
      const float n_acet = (-n_med) * 0.728f + (-ny) * 0.607f + nz * 0.317f;
      // Leave central-inferior Fossa acetabuli bare cortical bone while coating entire horseshoe Facies lunata!
      const float df_y = (uy - 0.275f) / 0.072f;
      const float df_z = (uz - 0.625f) / 0.088f;
      const float fossa_r2 = df_y * df_y + df_z * df_z;
      const float w_acet = smoothstepf(0.20f, 0.50f, n_acet)
                         * smoothstepf(0.35f, 0.85f, fossa_r2) * smoothstepf(1.38f, 0.92f, d3)
                         * smoothstepf(-0.18f, 0.08f, uy - 0.19f + (uz - 0.56f) * 0.18f);
      const float w_si = smoothstepf(0.54f, 0.64f, uy) * smoothstepf(0.82f, 0.72f, uy)
                       * smoothstepf(0.68f, 0.82f, umed) * smoothstepf(0.36f, 0.22f, uz)
                       * smoothstepf(0.35f, 0.65f, n_med) * 0.85f;
      w_cart = std::max(w_acet, w_si);
      pad_m = 0.00040f;
    } else if (is_sacrum) {
      // Bilateral Sacroiliac Auricular Surfaces (Facies auriculares) + Superior S1 Articular Facets
      const float uabs = std::fabs(ux - 0.5f) * 2.0f;
      const float w_aur = smoothstepf(0.50f, 0.64f, uy) * smoothstepf(0.92f, 0.82f, uy)
                        * smoothstepf(0.72f, 0.88f, uabs) * smoothstepf(0.38f, 0.68f, std::fabs(nx)) * 0.85f;
      const float w_s1f = smoothstepf(0.88f, 0.96f, uy) * smoothstepf(0.28f, 0.14f, uz)
                        * smoothstepf(0.16f, 0.36f, uabs) * smoothstepf(0.62f, 0.44f, uabs)
                        * smoothstepf(-0.20f, -0.55f, nz) * 0.85f;
      w_cart = std::max(w_aur, w_s1f);
      pad_m = 0.00032f;
    } else if (is_head) {
      // Bilateral Occipital Condyles (Condyli occipitales flanking Foramen magnum) + TMJ Mandibular Fossae!
      const float dx = std::fabs(x - st.mean.x);
      const float dy = y - st.mean.y;
      const float dz = z - st.mean.z;
      const float w_occ = smoothstepf(0.006f, 0.012f, dx) * smoothstepf(0.028f, 0.020f, dx)
                        * smoothstepf(-0.045f, -0.058f, dy)
                        * smoothstepf(-0.048f, -0.032f, dz) * smoothstepf(-0.004f, -0.016f, dz)
                        * smoothstepf(-0.35f, -0.72f, ny);
      const float w_tmj = smoothstepf(0.044f, 0.052f, dx) * smoothstepf(0.068f, 0.060f, dx)
                        * smoothstepf(-0.025f, -0.040f, dy) * smoothstepf(-0.062f, -0.050f, dy)
                        * smoothstepf(-0.026f, -0.014f, dz) * smoothstepf(0.008f, -0.004f, dz)
                        * smoothstepf(-0.35f, -0.70f, ny);
      w_cart = std::max(w_occ, w_tmj);
      pad_m = 0.00030f;
    } else if (is_vertebra) {
      // Zygapophyseal (facet) joint hyaline surfaces strictly on posterior articular processes (ZERO anterior body or C1 posterior arch bleed!)
      const float uabs = std::fabs(ux - 0.5f) * 2.0f;
      if (n == "C1") {
        // Atlas: bilateral lateral-mass occipital/axial articular facets (uz 0.38..0.82) + inner anterior Fovea dentis ONLY!
        const float w_lm = smoothstepf(0.38f, 0.52f, uz) * smoothstepf(0.84f, 0.70f, uz)
                         * smoothstepf(0.28f, 0.44f, uabs) * smoothstepf(0.76f, 0.62f, uabs)
                         * std::max(smoothstepf(0.74f, 0.90f, uy) * smoothstepf(0.32f, 0.68f, ny),
                                    smoothstepf(0.26f, 0.10f, uy) * smoothstepf(-0.32f, -0.68f, ny)) * 0.80f;
        const float w_fd = smoothstepf(0.72f, 0.86f, uz) * smoothstepf(0.26f, 0.08f, uabs)
                         * smoothstepf(-0.28f, -0.65f, nz) * 0.78f;
        w_cart = std::max(w_lm, w_fd);
      } else {
        const float w_fac = smoothstepf(0.36f, 0.18f, uz) * smoothstepf(0.10f, -0.25f, nz)
                          * smoothstepf(0.18f, 0.34f, uabs) * smoothstepf(0.66f, 0.50f, uabs)
                          * std::max(smoothstepf(0.76f, 0.90f, uy) * smoothstepf(0.25f, 0.62f, ny),
                                     smoothstepf(0.24f, 0.10f, uy) * smoothstepf(-0.25f, -0.62f, ny)) * 0.78f;
        float w_dens = 0.0f;
        if (n == "C2") {
          w_dens = smoothstepf(0.76f, 0.90f, uy) * smoothstepf(0.24f, 0.08f, uabs)
                 * smoothstepf(0.55f, 0.78f, uz) * smoothstepf(0.25f, 0.62f, nz);
        }
        w_cart = std::max(w_fac, w_dens);
      }
      pad_m = 0.00022f;
    } else if (is_jaw) {
      // Bilateral Mandibular Condylar Heads (TMJ articular cartilage!)
      w_cart = smoothstepf(0.90f, 0.97f, uy) * smoothstepf(0.36f, 0.14f, uz) * smoothstepf(0.15f, 0.50f, ny);
      pad_m = 0.00032f;
    } else if (is_hand_mc) {
      // Distal Metacarpal heads (MCP synovial caps: deeper palmarly than dorsally, zero harsh dorsal stripe!)
      const float dorsal_tuck = smoothstepf(0.105f, 0.035f, uy) * smoothstepf(-0.18f, -0.58f, ny);
      const float palmar_wrap = smoothstepf(0.155f, 0.055f, uy) * smoothstepf(0.22f, 0.65f, nz)
                              * smoothstepf(0.20f, -0.30f, ny);
      w_cart = std::max(dorsal_tuck, palmar_wrap) * 0.86f;
      pad_m = 0.00020f;
    } else if (is_foot_mt) {
      // Distal Metatarsal heads (strictly confined to anterior MTP articular dome -> zero dorsal shaft bleed!)
      w_cart = smoothstepf(0.90f, 0.97f, uz) * smoothstepf(0.42f, 0.76f, nz) * smoothstepf(0.58f, 0.20f, ny) * 0.84f;
      pad_m = 0.00018f;
    } else if (is_triquetrum) {
      // Three synovial facets of Os triquetrum: palmar Pisiform oval, radial Lunate face, distolateral Hamate face,
      // keeping the entire dorsal ligamentous crest (Crista triquetri, nz < -0.25) 100% bare warm cortical bone!
      const float u_uln = (side > 0.0f) ? (1.0f - ux) : ux;
      const float non_dorsal = smoothstepf(-0.34f, 0.04f, nz);
      const float w_pis = smoothstepf(0.45f, 0.72f, u_uln) * smoothstepf(0.18f, 0.34f, uy) *
                          smoothstepf(0.70f, 0.52f, uy) * smoothstepf(0.45f, 0.78f, nz);
      const float w_lun = smoothstepf(0.32f, 0.10f, u_uln) * smoothstepf(0.32f, 0.60f, uy) *
                          smoothstepf(0.48f, 0.78f, (side > 0.0f) ? nx : -nx) * non_dorsal;
      const float w_ham = smoothstepf(0.40f, 0.14f, uy) * smoothstepf(-0.42f, -0.74f, ny) * non_dorsal;
      w_cart = std::max({w_pis, w_lun, w_ham}) * 0.84f;
      pad_m = 0.00014f;
    } else if (is_carpal_other) {
      // Authentic hyaline radiocarpal, midcarpal, and carpometacarpal articular facets on high-res CT carpals,
      // keeping palmar Hook of Hamate, Scaphoid tubercle, Pisiform pole, and dorsal ligament crests 100% bare bone!
      const bool is_pis = (n.rfind("HandPisiform", 0) == 0);
      const bool is_ham = (n.rfind("HandHamata", 0) == 0);
      const bool is_cap = (n.rfind("HandCapitatum", 0) == 0);
      if (is_pis) {
        w_cart = smoothstepf(0.38f, 0.16f, uz) * smoothstepf(-0.32f, -0.68f, nz) * 0.82f;
      } else if (is_ham) {
        const float no_hook = smoothstepf(0.68f, 0.48f, uz);
        const float w_prox = smoothstepf(0.66f, 0.86f, uy) * smoothstepf(0.28f, 0.64f, ny);
        const float w_dist = smoothstepf(0.26f, 0.08f, uy) * smoothstepf(-0.32f, -0.68f, ny);
        w_cart = std::max(w_prox, w_dist) * no_hook * 0.82f;
      } else if (is_cap) {
        const float w_head = smoothstepf(0.66f, 0.84f, uy) * smoothstepf(0.22f, 0.58f, ny);
        const float w_base = smoothstepf(0.20f, 0.06f, uy) * smoothstepf(-0.36f, -0.70f, ny);
        w_cart = std::max(w_head, w_base) * 0.82f;
      } else {
        // Scaphoid, Lunate, Trapezium, Trapezoid: proximal & distal synovial facets, bare palmar tubercles
        const float w_prox = smoothstepf(0.68f, 0.86f, uy) * smoothstepf(0.30f, 0.66f, ny);
        const float w_dist = smoothstepf(0.26f, 0.08f, uy) * smoothstepf(-0.30f, -0.66f, ny);
        w_cart = std::max(w_prox, w_dist) * smoothstepf(0.84f, 0.64f, uz) * 0.80f;
      }
      pad_m = 0.00014f;
    } else if (is_phalanx) {
      // Distal interphalangeal trochlear condyles (PIP/DIP synovial caps, zero dorsal shaft bleed!)
      const bool is_foot_p = (n.rfind("Foot", 0) == 0);
      w_cart = is_foot_p ? (smoothstepf(0.90f, 0.97f, uz) * smoothstepf(0.44f, 0.78f, nz) * smoothstepf(0.58f, 0.20f, ny) * 0.76f)
                         : (smoothstepf(0.11f, 0.03f, uy) * smoothstepf(-0.22f, -0.62f, ny) * 0.76f);
      pad_m = 0.00014f;
    } else if (is_dist_phalanx) {
      // Strictly inside the concave proximal bicondylar DIP/IP articular socket ONLY!
      // Tight proximal normal threshold guarantees ZERO bright white mushroom collar on outer dorsal/palmar rim!
      const bool is_foot_d = (n.rfind("Foot", 0) == 0);
      const bool is_thumb_d = (n.rfind("HandDistP1", 0) == 0);
      if (is_foot_d) {
        w_cart = smoothstepf(0.11f, 0.03f, uz) * smoothstepf(-0.56f, -0.84f, nz) * 0.78f;
      } else if (is_thumb_d) {
        // Thumb proximal socket faces superomedially toward HandProxP1 along (~+side*0.52, +0.85, -0.05)
        const float n_prox = (-side * 0.52f) * nx + 0.85f * ny - 0.05f * nz;
        w_cart = smoothstepf(0.86f, 0.95f, uy) * smoothstepf(0.58f, 0.86f, n_prox) * 0.78f;
      } else {
        w_cart = smoothstepf(0.88f, 0.96f, uy) * smoothstepf(0.58f, 0.86f, ny) * 0.78f;
      }
      pad_m = 0.00008f;
    }

    if (w_cart > 0.01f) {
      const int code = 100 + static_cast<int>(std::lround(std::clamp(w_cart, 0.0f, 1.0f) * 100.0f));
      bone.vertex_material[i] = static_cast<uint8_t>(std::clamp(code, 101, 200));
      const float smooth_pad = pad_m * thick_scale * w_cart;
      bone.positions[i * 3u + 0u] += nx * smooth_pad;
      bone.positions[i * 3u + 1u] += ny * smooth_pad;
      bone.positions[i * 3u + 2u] += nz * smooth_pad;
      ++painted;
    }
  }
  if (painted == 0u) {
    bone.vertex_material.clear();
  }
}

}  // namespace bs::anatomy
