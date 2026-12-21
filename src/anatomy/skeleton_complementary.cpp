// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_complementary.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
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

/// Appends one anatomically sculpted permanent adult tooth (crown + cervical neck + embedded root)
/// with fixed topology (10 rings x 12 radial vertices = 120 verts, 240 tris) for 60 FPS morphing!
void append_anatomical_tooth(
    ProceduralBoneMesh& mesh, Vec3 gum_center, Vec3 tangent_arch, Vec3 outward_labial,
    float dir_occlusal_y, int tooth_idx_1to8, bool is_upper, float wear_01) {
  // Anatomical mesiodistal width (w_md), labiolingual depth (d_ll), crown height (h_c), root depth (h_r) in meters
  static constexpr float kUpperW[8] = {0.0086f, 0.0067f, 0.0076f, 0.0070f, 0.0067f, 0.0104f, 0.0094f, 0.0085f};
  static constexpr float kLowerW[8] = {0.0054f, 0.0059f, 0.0068f, 0.0070f, 0.0071f, 0.0110f, 0.0102f, 0.0094f};
  static constexpr float kUpperD[8] = {0.0071f, 0.0062f, 0.0081f, 0.0090f, 0.0089f, 0.0112f, 0.0108f, 0.0098f};
  static constexpr float kLowerD[8] = {0.0060f, 0.0063f, 0.0076f, 0.0078f, 0.0081f, 0.0104f, 0.0099f, 0.0092f};
  static constexpr float kUpperH[8] = {0.0098f, 0.0088f, 0.0098f, 0.0082f, 0.0076f, 0.0072f, 0.0069f, 0.0064f};
  static constexpr float kLowerH[8] = {0.0086f, 0.0088f, 0.0098f, 0.0081f, 0.0077f, 0.0072f, 0.0068f, 0.0063f};

  const int idx = std::clamp(tooth_idx_1to8 - 1, 0, 7);
  const float w = 0.43f * (is_upper ? kUpperW[idx] : kLowerW[idx]);
  const float d = 0.41f * (is_upper ? kUpperD[idx] : kLowerD[idx]);
  const float h_crown = (is_upper ? kUpperH[idx] : kLowerH[idx]) * (0.92f - 0.14f * wear_01);
  const float h_root = 0.0018f;  // Compact gingival collar tucked cleanly inside thin CT alveolar cortical plate!

  const Vec3 ax_md = normalize(tangent_arch);
  const Vec3 ax_ll = normalize(outward_labial);
  const Vec3 ax_y{0.0f, dir_occlusal_y, 0.0f};  // -1 for upper (grows down), +1 for lower (grows up)

  constexpr int kRows = 10;
  constexpr int kCols = 14;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));

  // Profile stations t in [0..1]: 0.0 = root apex inside bone, 0.30 = gingival neck, 0.65 = crown bulge, 1.0 = occlusal cusp!
  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);
    float y_off = 0.0f;
    float s_md = 1.0f, s_ll = 1.0f;
    if (u < 0.30f) {
      const float q = u / 0.30f;
      y_off = -h_root * (1.0f - q);
      s_md = 0.42f + 0.36f * q;
      s_ll = 0.44f + 0.38f * q;
    } else {
      const float q = (u - 0.30f) / 0.70f;
      y_off = h_crown * q;
      // Cervical enamel bulge around q=0.35, then anatomical taper toward incisal edge / occlusal cusps!
      const float bulge = 1.0f + 0.18f * std::sin(q * kPi);
      if (tooth_idx_1to8 <= 2) {
        // Incisors: wide mesiodistal shovel edge, thin sharp labiolingual chisel!
        s_md = (0.78f + 0.24f * std::pow(q, 0.45f)) * bulge * 0.94f;
        s_ll = (0.82f * (1.0f - 0.78f * std::pow(q, 1.4f))) * bulge;
      } else if (tooth_idx_1to8 == 3) {
        // Canines: tapered pointed fang cusp
        s_md = (0.80f * (1.0f - 0.58f * std::pow(q, 1.7f))) * bulge;
        s_ll = (0.84f * (1.0f - 0.66f * std::pow(q, 1.6f))) * bulge;
      } else {
        // Premolars & Molars: squarish broad occlusal table with gentle cusp dome
        s_md = (0.82f + 0.18f * std::sin(q * kPi * 0.75f)) * (1.0f - 0.12f * std::pow(q, 3.0f));
        s_ll = (0.84f + 0.16f * std::sin(q * kPi * 0.75f)) * (1.0f - 0.12f * std::pow(q, 3.0f));
      }
    }

    const float q_crown = std::max(0.0f, (u - 0.30f) / 0.70f);
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      // Superellipse squaring for realistic molar/premolar & incisor corners!
      const float sq = (tooth_idx_1to8 >= 4) ? 0.76f : 0.88f;
      const float sx = std::copysign(std::pow(std::fabs(ct), sq), ct);
      const float sz = std::copysign(std::pow(std::fabs(st), sq), st);

      // Occlusal cusp relief near top ring (q_crown > 0.75)
      float cusp_h = 0.0f;
      if (q_crown > 0.70f) {
        const float cw = (q_crown - 0.70f) / 0.30f;
        const float sharp = 1.0f - 0.65f * wear_01;
        if (tooth_idx_1to8 == 3) {
          // Pointed canine cusp peak at center
          cusp_h = 0.0014f * cw * sharp * (1.0f - 0.5f * std::fabs(ct));
        } else if (tooth_idx_1to8 == 4 || tooth_idx_1to8 == 5) {
          // Bicuspid premolar: buccal (+st) and lingual (-st) cusps with central groove
          cusp_h = 0.0011f * cw * sharp * (std::fabs(st) - 0.35f);
        } else if (tooth_idx_1to8 >= 6) {
          // 4-cusp molar occlusal crown (peaks at diagonal corners |ct*st|, depressed central fossa!)
          cusp_h = 0.0010f * cw * sharp * (std::fabs(ct * st) * 2.2f - 0.35f);
        }
      }

      // Ensure outward winding for both upper (dir=-1) and lower (dir=+1)
      const float eff_x = (dir_occlusal_y < 0.0f) ? -sx : sx;
      grid[static_cast<size_t>(r * kCols + c)] =
          gum_center + ax_md * (eff_x * w * s_md) + ax_ll * (sz * d * s_ll) + ax_y * (y_off + cusp_h);
    }
  }
  append_grid_surface(mesh, kRows, kCols, true, true, grid);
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

  // Measure live CT maxillary & mandibular alveolar arch coordinates directly from Head & Jaw vertices!
  float arch_cx = 0.0f;
  float max_z_jaw = -1e9f, min_y_jaw = 1e9f, max_y_jaw = -1e9f;
  float jaw_arch_half_w = 0.0285f;
  float y_lower_gum = 0.0f;
  float y_upper_gum = 0.0f;
  float z_front_jaw = 0.0f;
  float z_front_head = 0.0f;

  if (ct_jaw && !ct_jaw->positions.empty()) {
    const auto js = compute_stats(*ct_jaw);
    arch_cx = js.mean.x;
    min_y_jaw = js.bmin.y;
    max_y_jaw = js.bmax.y;
    max_z_jaw = js.bmax.z;
    // Anterior symphysis menti -> lower incisor alveolar crest sits ~40% up from chin bottom to condyle top!
    const float nv = static_cast<float>(ct_jaw->positions.size() / 3u);
    float sum_y_crest = 0.0f, sum_z_crest = 0.0f;
    int cnt = 0;
    float max_x_ant = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(nv); ++i) {
      const float x = ct_jaw->positions[i * 3u];
      const float y = ct_jaw->positions[i * 3u + 1u];
      const float z = ct_jaw->positions[i * 3u + 2u];
      // Anterior midline band (within 10 mm of center, forwardmost 18 mm of mandible)
      if (std::fabs(x - arch_cx) < 0.011f && z > max_z_jaw - 0.020f) {
        if (y > min_y_jaw + 0.25f * (max_y_jaw - min_y_jaw) && y < min_y_jaw + 0.62f * (max_y_jaw - min_y_jaw)) {
          sum_y_crest = std::max(sum_y_crest, y);
          sum_z_crest += z;
          cnt++;
        }
      }
      // Molar width band (~30 mm posterior to chin front)
      if (z > max_z_jaw - 0.044f && z < max_z_jaw - 0.024f && y < min_y_jaw + 0.55f * (max_y_jaw - min_y_jaw)) {
        max_x_ant = std::max(max_x_ant, std::fabs(x - arch_cx));
      }
    }
    y_lower_gum = (cnt > 0) ? (sum_y_crest - 0.0032f) : (min_y_jaw + 0.40f * (max_y_jaw - min_y_jaw));
    z_front_jaw = (cnt > 0) ? (sum_z_crest / static_cast<float>(cnt) - 0.0045f) : (max_z_jaw - 0.008f);
    if (max_x_ant > 0.022f && max_x_ant < 0.048f) {
      jaw_arch_half_w = std::clamp(max_x_ant * 0.64f, 0.0215f, 0.0275f);
    }
  }

  if (ct_head && !ct_head->positions.empty()) {
    const auto hs = compute_stats(*ct_head);
    if (!ct_jaw) arch_cx = hs.mean.x;
    // Locate inferior anterior maxillary alveolar crest directly on CT Head!
    const float nv = static_cast<float>(ct_head->positions.size() / 3u);
    float min_y_maxilla = 1e9f;
    float sum_z_max = 0.0f;
    int cnt = 0;
    for (size_t i = 0; i < static_cast<size_t>(nv); ++i) {
      const float x = ct_head->positions[i * 3u];
      const float y = ct_head->positions[i * 3u + 1u];
      const float z = ct_head->positions[i * 3u + 2u];
      if (std::fabs(x - arch_cx) < 0.014f && z > hs.mean.z + 0.055f && y < hs.mean.y - 0.015f) {
        if (y < min_y_maxilla) min_y_maxilla = y;
      }
    }
    for (size_t i = 0; i < static_cast<size_t>(nv); ++i) {
      const float x = ct_head->positions[i * 3u];
      const float y = ct_head->positions[i * 3u + 1u];
      const float z = ct_head->positions[i * 3u + 2u];
      if (std::fabs(x - arch_cx) < 0.014f && z > hs.mean.z + 0.055f && y < min_y_maxilla + 0.006f) {
        sum_z_max += z;
        cnt++;
      }
    }
    y_upper_gum = (min_y_maxilla < 1e8f) ? (min_y_maxilla + 0.0012f) : (y_lower_gum + 0.0152f);
    z_front_head = (cnt > 0) ? (sum_z_max / static_cast<float>(cnt) - 0.0018f) : (z_front_jaw + 0.0022f);
    if (!ct_jaw) {
      y_lower_gum = y_upper_gum - 0.0152f;
      z_front_jaw = z_front_head - 0.0022f;
    }
  } else {
    y_upper_gum = y_lower_gum + 0.0152f;
    z_front_head = z_front_jaw + 0.0022f;
  }

  // Ensure crisp Class I physiological occlusion inside the CT inter-alveolar gap
  const float gap = y_upper_gum - y_lower_gum;
  if (gap < 0.0138f) {
    const float mid = 0.5f * (y_upper_gum + y_lower_gum);
    y_upper_gum = mid + 0.0074f;
    y_lower_gum = mid - 0.0074f;
  } else if (gap > 0.0178f) {
    const float mid = 0.5f * (y_upper_gum + y_lower_gum);
    y_upper_gum = mid + 0.0080f;
    y_lower_gum = mid - 0.0080f;
  }

  const float wear_01 = static_cast<float>(std::clamp((genome.age_years - 20.0) / 70.0, 0.0, 1.0));
  const float arch_depth = jaw_arch_half_w * 1.62f;

  // Cumulative angular stations along U-shaped dental catenary (teeth 1..8 from midline to 3rd molar!)
  static constexpr float kToothAngles[8] = {0.11f, 0.27f, 0.44f, 0.62f, 0.80f, 1.00f, 1.22f, 1.42f};

  auto emit_arch = [&](bool is_upper) {
    const float w_arch = jaw_arch_half_w * (is_upper ? 1.035f : 0.960f);  // Physiological Class I overjet!
    const float d_arch = arch_depth * (is_upper ? 1.02f : 0.98f);
    const float z0 = is_upper ? z_front_head : z_front_jaw;
    const float y0 = is_upper ? y_upper_gum : y_lower_gum;
    const float dir_y = is_upper ? -1.0f : 1.0f;

    for (int side : {-1, 1}) {
      for (int ti = 1; ti <= 8; ++ti) {
        const float a = kToothAngles[ti - 1];
        const float x_local = static_cast<float>(side) * w_arch * std::sin(a * 0.92f);
        const float z_local = z0 - d_arch * (1.0f - std::cos(a * 0.92f));
        const float spee_y = 0.0018f * std::pow(static_cast<float>(ti - 1) / 7.0f, 1.8f);
        const Vec3 pos{arch_cx + x_local, y0 + spee_y, z_local};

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
  compute_normals_and_ao(out, 245u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_costal_cartilages(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:7671";
  out.name = "HyalineCostalCartilages20";
  out.material = BoneMaterialKind::CostalCartilage;
  out.hounsfield_units = static_cast<float>(115.0 + std::clamp((genome.age_years - 25.0) * 1.4, 0.0, 95.0));
  out.represented_bone_count = 0u;

  auto it_st = ct_bones.find("Sternum");
  if (it_st == ct_bones.end() || !it_st->second || it_st->second->positions.empty()) return out;
  const auto& st = *it_st->second;
  const auto ss = compute_stats(st);
  const float st_h = std::max(ss.bmax.y - ss.bmin.y, 0.08f);

  // Fractional Y heights of sternocostal notches 1..7 down the sternum (1=top manubrium .. 7=xiphisternal junction)
  static constexpr float kNotchFrac[7] = {0.88f, 0.72f, 0.56f, 0.42f, 0.30f, 0.20f, 0.13f};

  for (int side_i = 0; side_i < 2; ++side_i) {
    const std::string suf = (side_i == 0) ? "_L" : "_R";
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;

    // Track 7th costal cartilage anchor points so false ribs 8-10 fuse smoothly into the costal arch!
    Vec3 rib7_start{}, rib7_end{};
    bool has_rib7 = false;

    for (int r = 1; r <= 10; ++r) {
      auto it_rib = ct_bones.find("Rib" + std::to_string(r) + suf);
      if (it_rib == ct_bones.end() || !it_rib->second || it_rib->second->positions.empty()) continue;
      const auto& rib = *it_rib->second;
      const size_t nv = rib.positions.size() / 3u;

      // Locate anterior bony end of Rib r (highest Z vertices on the anterior half of the rib!)
      float max_z = -1e9f;
      for (size_t i = 0; i < nv; ++i) max_z = std::max(max_z, rib.positions[i * 3u + 2u]);
      Vec3 tip{};
      int cnt = 0;
      for (size_t i = 0; i < nv; ++i) {
        if (rib.positions[i * 3u + 2u] >= max_z - 0.008f) {
          tip.x += rib.positions[i * 3u];
          tip.y += rib.positions[i * 3u + 1u];
          tip.z += rib.positions[i * 3u + 2u];
          cnt++;
        }
      }
      if (cnt == 0) continue;
      tip = tip * (1.0f / static_cast<float>(cnt));

      // Compute local rib anterior sweep tangent from slightly behind the tip
      Vec3 back{};
      int bcnt = 0;
      for (size_t i = 0; i < nv; ++i) {
        const float z = rib.positions[i * 3u + 2u];
        if (z >= max_z - 0.032f && z < max_z - 0.012f) {
          back.x += rib.positions[i * 3u];
          back.y += rib.positions[i * 3u + 1u];
          back.z += rib.positions[i * 3u + 2u];
          bcnt++;
        }
      }
      Vec3 t_start = (bcnt > 0) ? normalize(tip - back * (1.0f / static_cast<float>(bcnt)))
                                : normalize({-sgn * 0.8f, 0.1f, 0.5f});

      Vec3 target{};
      if (r <= 7) {
        const float ty = ss.bmin.y + kNotchFrac[r - 1] * st_h;
        // Find exact sternal lateral border at height ty!
        float lat_x = ss.mean.x + sgn * 0.016f;
        float best_z = ss.mean.z;
        float extreme_x = -1e9f;
        for (size_t i = 0; i < st.positions.size() / 3u; ++i) {
          const float y = st.positions[i * 3u + 1u];
          if (std::fabs(y - ty) < 0.012f) {
            const float x = st.positions[i * 3u];
            if (sgn * x > extreme_x) {
              extreme_x = sgn * x;
              lat_x = x;
              best_z = st.positions[i * 3u + 2u];
            }
          }
        }
        target = {lat_x - sgn * 0.002f, ty, best_z};
        if (r == 7) {
          rib7_start = tip;
          rib7_end = target;
          has_rib7 = true;
        }
      } else {
        // False ribs 8, 9, 10 fuse progressively along the 7th costal cartilage forming the costal arch!
        const float frac = (r == 8) ? 0.62f : ((r == 9) ? 0.38f : 0.18f);
        target = has_rib7 ? (rib7_start * (1.0f - frac) + rib7_end * frac + Vec3{0.0f, -0.006f * (r - 7), 0.002f})
                          : Vec3{ss.mean.x + sgn * (0.030f + 0.016f * (r - 7)), ss.bmin.y - 0.010f * (r - 7), ss.mean.z};
      }

      const float dist = length(target - tip);
      const Vec3 t0 = t_start * (dist * 0.72f);
      const Vec3 t1 = normalize(target - tip + Vec3{-sgn * 0.02f, (r >= 6 ? 0.03f : 0.0f), -0.01f}) * (dist * 0.78f);
      const float rx = (r == 1) ? 0.0068f : 0.0054f;
      const float ry = (r == 1) ? 0.0058f : 0.0044f;
      append_hermite_tube(out, tip, t0, target, t1, rx, ry, rx * 0.85f, ry * 0.85f, 10, 10);
    }
  }

  compute_normals_and_ao(out, 238u);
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

  auto medial_pubic_face = [](const ProceduralBoneMesh& p, float sgn) {
    const size_t nv = p.positions.size() / 3u;
    float max_z = -1e9f;
    for (size_t i = 0; i < nv; ++i) max_z = std::max(max_z, p.positions[i * 3u + 2u]);
    Vec3 c{};
    float min_y = 1e9f, max_y = -1e9f, min_z = 1e9f, max_z_f = -1e9f;
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      if (sgn * x < 0.015f && z > max_z - 0.032f) {
        c.x += x; c.y += y; c.z += z;
        min_y = std::min(min_y, y); max_y = std::max(max_y, y);
        min_z = std::min(min_z, z); max_z_f = std::max(max_z_f, z);
        cnt++;
      }
    }
    if (cnt > 0) c = c * (1.0f / static_cast<float>(cnt));
    return std::tuple<Vec3, float, float>{c, std::clamp(0.45f * (max_y - min_y), 0.012f, 0.022f),
                                          std::clamp(0.42f * (max_z_f - min_z), 0.006f, 0.012f)};
  };

  const auto [cl, hyl, hzl] = medial_pubic_face(ct_pelvis_l, 1.0f);
  const auto [cr, hyr, hzr] = medial_pubic_face(ct_pelvis_r, -1.0f);
  const Vec3 mid = (cl + cr) * 0.5f;
  // Symphysis width narrows with adult age (5.2 mm young -> 1.6 mm elderly synostosis bridge)
  // while ventral bony osteophyte bridging swells slightly anteriorly in elderly adults!
  const float base_hw = std::max(0.5f * std::fabs(cl.x - cr.x) * 0.82f, 0.0024f);
  const float age_narrow = 1.0f - 0.52f * age_oss_01;
  const float preg_widen = static_cast<float>(std::clamp(genome.physiology.pregnancy_weeks / 40.0, 0.0, 1.0) * 0.0024);
  const float half_w = std::max(0.0014f, base_hw * age_narrow) + preg_widen;
  const float hy = 0.5f * (hyl + hyr) * (1.0f + 0.08f * age_oss_01);
  const float hz = 0.5f * (hzl + hzr) * (1.0f + 0.16f * age_oss_01);

  constexpr int kRows = 7, kCols = 16;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);
    const float x_cur = mid.x + (u - 0.5f) * 2.0f * half_w;
    // Slight central pinch in young fibrocartilage; fused bridged rim in elderly synostosis!
    const float mid_bulge = 1.0f + (age_oss_01 * 0.14f - 0.05f) * std::sin(u * kPi);
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float osteophyte_z = (std::sin(th) > 0.3f) ? (0.0018f * age_oss_01 * std::sin(th)) : 0.0f;
      grid[static_cast<size_t>(r * kCols + c)] = {
          x_cur,
          mid.y + std::cos(th) * hy * mid_bulge,
          mid.z + std::sin(th) * hz * mid_bulge + osteophyte_z,
      };
    }
  }
  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 226u);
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
    if (ct_sacrum.positions[i * 3u + 1u] <= min_y + 0.008f) {
      apex.x += ct_sacrum.positions[i * 3u];
      apex.y += ct_sacrum.positions[i * 3u + 1u];
      apex.z += ct_sacrum.positions[i * 3u + 2u];
      cnt++;
    }
  }
  if (cnt == 0) return out;
  apex = apex * (1.0f / static_cast<float>(cnt));

  // Woon et al. (PMID:23192732) & PMID:27904724: 4 segments (76% of adults),
  // Female coccyx shorter (~40 mm) & straighter (147 deg) for obstetric clearance vs Male (~44 mm, 138 deg).
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float len_scale = is_male ? 1.10f : 1.00f;
  const float curve_scale = is_male ? 1.22f : 0.85f;
  const float age_fuse = static_cast<float>(std::clamp((genome.age_years - 30.0) / 55.0, 0.0, 1.0));

  // Delicate bilateral coccygeal cornua articulating posterosuperiorly with sacral cornua.
  // Note: Co1's rudimentary transverse processes (`processus transversus coccygis`) are short,
  // blunt, rounded lateral shoulders blended seamlessly into Co1's body (~18-20 mm total width,
  // PMID:23192732) — never sharp protruding rods!
  const Vec3 co1_top = apex + Vec3{0.0f, -0.0014f + 0.0006f * age_fuse, 0.0008f};
  for (float sgn : {-1.0f, 1.0f}) {
    append_hermite_tube(out,
        co1_top + Vec3{sgn * 0.0040f, -0.0012f, -0.0026f}, Vec3{0.0f, 0.0038f, -0.0008f},
        co1_top + Vec3{sgn * 0.0044f,  0.0036f, -0.0034f}, Vec3{0.0f, 0.0025f, 0.0f},
        0.0013f, 0.0012f, 0.00085f, 0.00085f, 4, 8);
  }

  // 4 organic, softly rounded coccygeal nodules (Co1..Co4) curving smoothly anteriorly;
  // Co1 carries subtle blended lateral rudimentary transverse shoulders; intercoccygeal joints fuse with age!
  Vec3 cur = co1_top;
  for (int seg = 0; seg < 4; ++seg) {
    const float f = static_cast<float>(seg);
    const float h = (0.0084f - 0.0013f * f) * len_scale;
    const float rx = (0.0086f - 0.0018f * f) * len_scale;
    const float rz = (0.0044f - 0.00085f * f) * len_scale;
    const Vec3 nxt = cur + Vec3{0.0f, -h, (0.0023f + 0.0012f * f) * curve_scale};
    const Vec3 mid = (cur + nxt) * 0.5f;
    const Vec3 dir = normalize(nxt - cur);
    const Vec3 side{1.0f, 0.0f, 0.0f};
    const Vec3 ant = normalize(cross(side, dir));

    constexpr int kRows = 7;
    constexpr int kCols = 14;
    std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
    for (int r = 0; r < kRows; ++r) {
      const float v = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0=top .. 1=bottom
      // Rounded pill/nodule longitudinal envelope (softly curved rims instead of sharp flat frustums!)
      const float s_round = std::pow(std::sin(std::clamp(v, 0.04f, 0.96f) * kPi), 0.36f);
      const float taper_y = 1.0f - 0.16f * v;
      // Subtle blunt rudimentary transverse shoulders integrated smoothly into upper Co1 only (+1.4 mm lateral swell)
      const float co1_shoulder = (seg == 0) ? (0.16f * std::exp(-std::pow((v - 0.38f) / 0.24f, 2.0f))) : 0.0f;
      const Vec3 c_ring = cur * (1.0f - v) + nxt * v;
      for (int c = 0; c < kCols; ++c) {
        const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
        const float ct = std::cos(th), st = std::sin(th);
        const float sh_mod = 1.0f + co1_shoulder * (ct * ct);
        const float x_loc = ct * rx * s_round * taper_y * sh_mod;
        // Gently flattened anterior pelvic aspect (+st) & slightly convex dorsal aspect (-st)
        const float z_loc = st * rz * s_round * taper_y * ((st > 0.0f) ? 0.92f : 1.04f);
        grid[static_cast<size_t>(r * kCols + c)] = c_ring + side * x_loc + ant * z_loc;
      }
    }
    (void)mid;
    append_grid_surface(out, kRows, kCols, true, true, grid);
    cur = nxt + Vec3{0.0f, -0.0009f * (1.0f - 0.65f * age_fuse), 0.0004f};
  }
  compute_normals_and_ao(out, 224u);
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

  // PMID:36177864 & senile osteoporosis: cortical thickness ratio thins from ~0.44 at 28y to ~0.31 at 82y
  // (endosteal medullary cavity expands significantly with adult age!)
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 60.0, 0.0, 1.0));
  const float sex_thin = (genome.sex == BiologicalSex::Female) ? 0.04f : 0.0f;
  const float endo_ratio = std::clamp(0.56f + 0.14f * age_01 + sex_thin * age_01, 0.52f, 0.74f);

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

    // Taper smoothly at proximal & distal metaphyseal transition
    const float end_taper = (r == 0 || r == kRows - 1) ? 0.35f : ((r == 1 || r == kRows - 2) ? 0.78f : 1.0f);
    for (int k = 0; k < kCols; ++k) {
      const float th = (2.0f * kPi * (static_cast<float>(k) + 0.5f)) / static_cast<float>(kCols);
      const float r_peri = (sec_n[k] > 0) ? (sec_r[k] / static_cast<float>(sec_n[k])) : avg_r;
      const float r_endo = std::clamp(r_peri * endo_ratio * end_taper, 0.0018f, r_peri * 0.80f);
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

}  // namespace bs::anatomy
