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

/// Appends one anatomically sculpted permanent adult tooth enamel crown (with cervical CEJ bulge,
/// chisel incisor edge, pointed canine cusp, bicuspid premolar, or 4/5-cusp molar occlusal table)
/// using fixed topology (12 rows x 16 cols) for 60 FPS GPU morphing!
void append_anatomical_tooth(
    ProceduralBoneMesh& mesh, Vec3 gum_center, Vec3 tangent_arch, Vec3 outward_labial,
    float dir_occlusal_y, int tooth_idx_1to8, bool is_upper, float wear_01) {
  static constexpr float kUpperW[8] = {0.0086f, 0.0067f, 0.0076f, 0.0070f, 0.0067f, 0.0104f, 0.0094f, 0.0085f};
  static constexpr float kLowerW[8] = {0.0054f, 0.0059f, 0.0068f, 0.0070f, 0.0071f, 0.0110f, 0.0102f, 0.0094f};
  static constexpr float kUpperD[8] = {0.0071f, 0.0062f, 0.0081f, 0.0090f, 0.0089f, 0.0112f, 0.0108f, 0.0098f};
  static constexpr float kLowerD[8] = {0.0060f, 0.0063f, 0.0076f, 0.0078f, 0.0081f, 0.0104f, 0.0099f, 0.0092f};
  static constexpr float kUpperH[8] = {0.0098f, 0.0088f, 0.0098f, 0.0082f, 0.0076f, 0.0072f, 0.0069f, 0.0064f};
  static constexpr float kLowerH[8] = {0.0086f, 0.0088f, 0.0098f, 0.0081f, 0.0077f, 0.0072f, 0.0068f, 0.0063f};

  const int idx = std::clamp(tooth_idx_1to8 - 1, 0, 7);
  const float w = 0.46f * (is_upper ? kUpperW[idx] : kLowerW[idx]);
  const float d = 0.44f * (is_upper ? kUpperD[idx] : kLowerD[idx]);
  // Full clinical adult enamel crown exposure (~9.5 mm upper central incisor, natural attrition with age!)
  const float h_crown = (is_upper ? kUpperH[idx] : kLowerH[idx]) * (1.02f - 0.14f * wear_01);
  const float h_collar = 0.0014f;  // Compact enamel CEJ collar overlapping seamlessly onto cementum root neck!

  const Vec3 ax_md = normalize(tangent_arch);
  const Vec3 ax_ll = normalize(outward_labial);
  const Vec3 ax_y{0.0f, dir_occlusal_y, 0.0f};  // -1 for upper (grows down), +1 for lower (grows up)
  // Strictly right-handed radial frame (e1=ax_md_rh, e2=ax_ll, e3=ax_y) so det=+1 -> outward normals on ALL 32 teeth!
  const Vec3 ax_md_rh = normalize(cross(ax_ll, ax_y));
  const float md_sign = (dot(ax_md_rh, ax_md) >= 0.0f) ? 1.0f : -1.0f;

  constexpr int kRows = 12;
  constexpr int kCols = 16;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));

  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);
    float y_off = 0.0f;
    float s_md = 1.0f, s_ll = 1.0f;
    if (u < 0.22f) {
      const float q = u / 0.22f;
      y_off = -h_collar * (1.0f - q);
      // Smoothly tapered CEJ neck hugging the cementum root collar without an overhanging dark step
      s_md = 0.74f + 0.08f * q;
      s_ll = 0.74f + 0.08f * q;
    } else {
      const float q = (u - 0.22f) / 0.78f;
      y_off = h_crown * q;
      // Distinct cervical enamel bulge (cingulum / labial convexity) around q=0.32
      const float bulge = 1.0f + 0.20f * std::sin(std::pow(q, 0.85f) * kPi);
      if (tooth_idx_1to8 <= 2) {
        // Incisors: wide mesiodistal shovel crown with sharp labiolingual chisel edge
        s_md = (0.76f + 0.26f * std::pow(q, 0.42f)) * bulge * 0.94f;
        s_ll = (0.84f * (1.0f - 0.80f * std::pow(q, 1.35f))) * bulge;
      } else if (tooth_idx_1to8 == 3) {
        // Canines: prominent labial ridge & tapered pointed cusp
        s_md = (0.82f * (1.0f - 0.56f * std::pow(q, 1.65f))) * bulge;
        s_ll = (0.86f * (1.0f - 0.65f * std::pow(q, 1.55f))) * bulge;
      } else {
        // Premolars & Molars: squarish broad occlusal table with distinct buccal/lingual contours
        s_md = (0.82f + 0.19f * std::sin(q * kPi * 0.76f)) * (1.0f - 0.10f * std::pow(q, 3.0f));
        s_ll = (0.84f + 0.17f * std::sin(q * kPi * 0.76f)) * (1.0f - 0.10f * std::pow(q, 3.0f));
      }
    }

    const float q_crown = std::max(0.0f, (u - 0.22f) / 0.78f);
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      const float sq = (tooth_idx_1to8 >= 4) ? 0.74f : 0.86f;
      const float sx = std::copysign(std::pow(std::fabs(ct), sq), ct);
      const float sz = std::copysign(std::pow(std::fabs(st), sq), st);

      // Subtle physiological scalloped CEJ cervical contour (curves slightly occlusally on mesial/distal faces)
      const float cej_scallop = (u < 0.35f) ? (0.00055f * (ct * ct - st * st) * (1.0f - u / 0.35f)) : 0.0f;

      // Detailed occlusal cusp relief + central developmental fossa near top ring
      float cusp_h = 0.0f;
      if (q_crown > 0.66f) {
        const float cw = (q_crown - 0.66f) / 0.34f;
        const float sharp = 1.0f - 0.65f * wear_01;
        if (tooth_idx_1to8 <= 2) {
          // Subtle youthful incisal mamelons (worn flat with adult age!)
          cusp_h = 0.00028f * cw * sharp * std::cos(ct * 3.0f * kPi);
        } else if (tooth_idx_1to8 == 3) {
          cusp_h = 0.0017f * cw * sharp * (1.0f - 0.55f * std::fabs(ct));
        } else if (tooth_idx_1to8 == 4 || tooth_idx_1to8 == 5) {
          // Bicuspid premolar: buccal (+st) & palatal/lingual (-st) cusps separated by central developmental groove
          cusp_h = 0.0014f * cw * sharp * (std::fabs(st) - 0.36f);
        } else if (tooth_idx_1to8 >= 6) {
          // 4-cusp (and 5th distobuccal hint on 1st molar) occlusal table + depressed central pit
          const float four_cusp = std::fabs(ct * st) * 2.4f - 0.38f;
          const float fifth = (tooth_idx_1to8 == 6 && !is_upper && st > 0.3f && (ct * md_sign) < -0.2f) ? 0.22f : 0.0f;
          cusp_h = 0.00125f * cw * sharp * (four_cusp + fifth);
        }
      }

      // Slight lingual concavity (fossa lingualis) on upper/lower incisors
      float ling_scoop = 0.0f;
      if (tooth_idx_1to8 <= 2 && st < -0.15f && q_crown > 0.25f && q_crown < 0.90f) {
        ling_scoop = 0.00065f * (-st) * std::sin((q_crown - 0.25f) / 0.65f * kPi);
      }

      grid[static_cast<size_t>(r * kCols + c)] =
          gum_center + ax_md_rh * (sx * w * s_md) + ax_ll * (sz * d * s_ll + ling_scoop) +
          ax_y * (y_off + cej_scallop + cusp_h);
    }
  }
  append_grid_surface(mesh, kRows, kCols, true, true, grid);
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
    const size_t nv = ct_jaw->positions.size() / 3u;
    float sum_y_crest = 0.0f, sum_z_crest = 0.0f;
    int cnt = 0;
    float max_x_ant = 0.0f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_jaw->positions[i * 3u];
      const float y = ct_jaw->positions[i * 3u + 1u];
      const float z = ct_jaw->positions[i * 3u + 2u];
      if (std::fabs(x - g.arch_cx) < 0.011f && z > max_z_jaw - 0.020f) {
        if (y > min_y_jaw + 0.25f * (max_y_jaw - min_y_jaw) && y < min_y_jaw + 0.62f * (max_y_jaw - min_y_jaw)) {
          sum_y_crest = std::max(sum_y_crest, y);
          sum_z_crest += z;
          cnt++;
        }
      }
      if (z > max_z_jaw - 0.044f && z < max_z_jaw - 0.024f && y < min_y_jaw + 0.55f * (max_y_jaw - min_y_jaw)) {
        max_x_ant = std::max(max_x_ant, std::fabs(x - g.arch_cx));
      }
    }
    // Seat lower alveolar gingival crest cleanly so full ~8.5 mm lower crowns emerge above the CT mandible rim!
    g.y_lower_gum = (cnt > 0) ? (sum_y_crest - 0.0014f) : (min_y_jaw + 0.42f * (max_y_jaw - min_y_jaw));
    g.z_front_jaw = (cnt > 0) ? (sum_z_crest / static_cast<float>(cnt) - 0.0022f) : (max_z_jaw - 0.0055f);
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
    // Expose full ~9.5 mm maxillary crowns below the anterior alveolar margin with natural ~2.2 mm anterior overjet!
    g.y_upper_gum = (min_y_maxilla < 1e8f) ? (min_y_maxilla - 0.0004f) : (g.y_lower_gum + 0.0168f);
    g.z_front_head = (cnt > 0) ? (sum_z_max / static_cast<float>(cnt) + 0.0008f) : (g.z_front_jaw + 0.0024f);
    if (!ct_jaw) {
      g.y_lower_gum = g.y_upper_gum - 0.0168f;
      g.z_front_jaw = g.z_front_head - 0.0024f;
    }
  } else {
    g.y_upper_gum = g.y_lower_gum + 0.0168f;
    g.z_front_head = g.z_front_jaw + 0.0024f;
  }

  // Enforce physiological adult inter-gingival occlusal distance (15.8 - 18.2 mm so upper & lower crowns
  // display full anatomical clinical height with ~2.0 mm physiologic anterior overbite!)
  const float gap = g.y_upper_gum - g.y_lower_gum;
  if (gap < 0.0158f) {
    const float mid = 0.5f * (g.y_upper_gum + g.y_lower_gum);
    g.y_upper_gum = mid + 0.0082f;
    g.y_lower_gum = mid - 0.0082f;
  } else if (gap > 0.0184f) {
    const float mid = 0.5f * (g.y_upper_gum + g.y_lower_gum);
    g.y_upper_gum = mid + 0.0088f;
    g.y_lower_gum = mid - 0.0088f;
  }
  // Ensure upper anterior arch always maintains physiological labial overjet (+2.0..2.8 mm anterior to lower arch)
  if (g.z_front_head < g.z_front_jaw + 0.0020f) {
    g.z_front_head = g.z_front_jaw + 0.0022f;
  }
  return g;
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
  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  const float wear_01 = static_cast<float>(std::clamp((genome.age_years - 20.0) / 70.0, 0.0, 1.0));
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
  compute_normals_and_ao(out, 245u);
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

  // Estimate anterior thoracic cage midline Z behind sternum so flat cartilage plates hug the chest wall!
  float chest_back_z = ss.mean.z - 0.12f;
  if (auto it_t6 = ct_bones.find("T6"); it_t6 != ct_bones.end() && it_t6->second && !it_t6->second->positions.empty()) {
    chest_back_z = compute_stats(*it_t6->second).mean.z;
  }

  // True adult anatomical sternocostal notch heights along Sternum (Incisurae costales I..VII):
  //   1: Lateral manubrium below clavicular notch; 2: Exact Sternal Angle (Angulus sterni of Louis);
  //   3-5: Lateral margins of sternal body (aligned with transverse sternebrae lines);
  //   6: Lower lateral corner of sternal body; 7: Exact xiphisternal junction flanking Xiphoid base!
  static constexpr float kNotchFrac[7] = {0.855f, 0.695f, 0.520f, 0.370f, 0.235f, 0.125f, 0.048f};

  // Helper: evaluate 3D cubic Hermite curve & tangent at parameter u in [0..1]
  auto eval_hermite = [](Vec3 p0, Vec3 t0, Vec3 p1, Vec3 t1, float u) -> std::pair<Vec3, Vec3> {
    const float u2 = u * u, u3 = u2 * u;
    const Vec3 pos = p0 * (2.0f * u3 - 3.0f * u2 + 1.0f) + t0 * (u3 - 2.0f * u2 + u) +
                     p1 * (-2.0f * u3 + 3.0f * u2) + t1 * (u3 - u2);
    const Vec3 tan = normalize(p0 * (6.0f * u2 - 6.0f * u) + t0 * (3.0f * u2 - 4.0f * u + 1.0f) +
                               p1 * (-6.0f * u2 + 6.0f * u) + t1 * (3.0f * u2 - 2.0f * u));
    return {pos, tan};
  };

  // Helper: flat, slim anatomical costal cartilage strap aligned flush to the chest wall
  // with strictly right-handed outward normals on BOTH Left & Right sides!
  auto append_cartilage_ribbon = [&](Vec3 p0, Vec3 t0, Vec3 p1, Vec3 t1,
                                     float h0, float th0, float h1, float th1, int segs) {
    constexpr int kRings = 14;
    std::vector<Vec3> grid(static_cast<size_t>((segs + 1) * kRings));
    for (int i = 0; i <= segs; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(segs);
      const auto [pos, tang] = eval_hermite(p0, t0, p1, t1, u);
      Vec3 out_wall = normalize({pos.x - ss.mean.x, 0.08f, std::max(0.035f, pos.z - chest_back_z)});
      out_wall = normalize(out_wall - tang * dot(out_wall, tang));
      const Vec3 ribbon_h = normalize(cross(tang, out_wall));

      // Gentle mid-bar anatomical profile (no bulbous inflation; smoothly blends into bone at both ends!)
      const float mid_swell = 1.0f + 0.04f * std::sin(u * kPi);
      const float half_h = (h0 * (1.0f - u) + h1 * u) * mid_swell;
      const float half_th = (th0 * (1.0f - u) + th1 * u) * mid_swell;
      for (int j = 0; j < kRings; ++j) {
        const float a = (2.0f * kPi * static_cast<float>(j)) / static_cast<float>(kRings);
        const float ca = std::cos(a), sa = std::sin(a);
        // Flat anatomical strap cross-section (beveled superellipse exp=0.78)
        const float ex = std::copysign(std::pow(std::fabs(ca), 0.78f), ca);
        const float ey = std::copysign(std::pow(std::fabs(sa), 0.78f), sa);
        grid[static_cast<size_t>(i * kRings + j)] =
            pos + out_wall * (ex * half_th) + ribbon_h * (ey * half_h);
      }
    }
    append_grid_surface(out, segs + 1, kRings, true, true, grid);
  };

  // Helper: confluent interchondral cartilage web panel lofted smoothly between two adjacent costal curves
  // with strictly right-handed outward normals (det(tang, out_wall, up_axis) == +1 on BOTH Left & Right!)
  auto append_interchondral_web = [&](Vec3 a0, Vec3 ta0, Vec3 a1, Vec3 ta1, float ua_s, float ua_e,
                                      Vec3 b0, Vec3 tb0, Vec3 b1, Vec3 tb1, float ub_s, float ub_e,
                                      float half_th, int segs) {
    constexpr int kRings = 12;
    std::vector<Vec3> grid(static_cast<size_t>((segs + 1) * kRings));
    for (int i = 0; i <= segs; ++i) {
      const float s = static_cast<float>(i) / static_cast<float>(segs);
      const float ua = ua_s + (ua_e - ua_s) * s;
      const float ub = ub_s + (ub_e - ub_s) * s;
      const auto [pa, ta] = eval_hermite(a0, ta0, a1, ta1, ua);
      const auto [pb, tb] = eval_hermite(b0, tb0, b1, tb1, ub);
      const Vec3 mid = (pa + pb) * 0.5f;
      const Vec3 tang = normalize((ta + tb) * 0.5f);
      Vec3 out_wall = normalize({mid.x - ss.mean.x, 0.08f, std::max(0.035f, mid.z - chest_back_z)});
      out_wall = normalize(out_wall - tang * dot(out_wall, tang));
      const Vec3 up_axis = normalize(cross(tang, out_wall));
      const float span_h = std::max(0.0020f, 0.5f * std::fabs(dot(pa - pb, up_axis)));
      const float env = 0.78f + 0.22f * std::sin(s * kPi);
      const float eff_h = span_h * 1.12f;
      const float eff_th = half_th * env;
      for (int j = 0; j < kRings; ++j) {
        const float a = (2.0f * kPi * static_cast<float>(j)) / static_cast<float>(kRings);
        const float ca = std::cos(a), sa = std::sin(a);
        const float ex = std::copysign(std::pow(std::fabs(ca), 0.80f), ca);
        const float ey = std::copysign(std::pow(std::fabs(sa), 0.72f), sa);
        grid[static_cast<size_t>(i * kRings + j)] =
            mid + out_wall * (ex * eff_th) + up_axis * (ey * eff_h);
      }
    }
    append_grid_surface(out, segs + 1, kRings, true, true, grid);
  };

  struct CartCurve {
    Vec3 p0{}, t0{}, p1{}, t1{};
    float h0 = 0.0055f, th0 = 0.0024f, h1 = 0.0046f, th1 = 0.0022f;
    bool valid = false;
  };
  struct RibTipInfo {
    Vec3 tip{};
    Vec3 t_rib{};
    float half_h = 0.0055f;
    float half_th = 0.0024f;
    bool valid = false;
  };

  for (int side_i = 0; side_i < 2; ++side_i) {
    const std::string suf = (side_i == 0) ? "_L" : "_R";
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;

    // 1. Measure exact 3D anterior osteochondral face, height, thickness & C1 exit tangent for Ribs 1..10!
    std::array<RibTipInfo, 11> tips{};
    for (int r = 1; r <= 10; ++r) {
      auto it_rib = ct_bones.find("Rib" + std::to_string(r) + suf);
      if (it_rib == ct_bones.end() || !it_rib->second || it_rib->second->positions.empty()) continue;
      const auto& rib = *it_rib->second;
      const size_t nv = rib.positions.size() / 3u;

      // Project along each rib's natural anterior-medial axis to locate its exact osteochondral cup face!
      const Vec3 d_tip = normalize({-sgn * ((r <= 6) ? 0.60f : 0.25f), -0.18f, (r <= 6) ? 0.78f : 0.95f});
      float max_proj = -1e9f;
      for (size_t i = 0; i < nv; ++i) {
        const float pr = rib.positions[i * 3u] * d_tip.x + rib.positions[i * 3u + 1u] * d_tip.y +
                         rib.positions[i * 3u + 2u] * d_tip.z;
        if (pr > max_proj) max_proj = pr;
      }

      Vec3 tip{}, back{};
      int cnt = 0, bcnt = 0;
      std::vector<Vec3> face_pts;
      face_pts.reserve(64u);
      for (size_t i = 0; i < nv; ++i) {
        const Vec3 p{rib.positions[i * 3u], rib.positions[i * 3u + 1u], rib.positions[i * 3u + 2u]};
        const float pr = dot(p, d_tip);
        if (pr >= max_proj - 0.0075f) {
          tip = tip + p;
          face_pts.push_back(p);
          ++cnt;
        } else if (pr >= max_proj - 0.030f && pr < max_proj - 0.011f) {
          back = back + p;
          ++bcnt;
        }
      }
      if (cnt < 3) continue;
      tip = tip * (1.0f / static_cast<float>(cnt));
      Vec3 t_rib = (bcnt >= 3) ? normalize(tip - back * (1.0f / static_cast<float>(bcnt)))
                               : normalize({-sgn * 0.65f, -0.45f, 0.60f});

      // Measure TRUE cross-sectional half-height & chest-wall thickness of this exact CT rib end
      // so the cartilage emerges 100% flush with ZERO bulbous sleeve & ZERO protruding bone corner!
      Vec3 out_w = normalize({tip.x - ss.mean.x, 0.08f, std::max(0.035f, tip.z - chest_back_z)});
      out_w = normalize(out_w - t_rib * dot(out_w, t_rib));
      const Vec3 h_dir = normalize(cross(t_rib, out_w));
      float hmin = 1e9f, hmax = -1e9f, thmin = 1e9f, thmax = -1e9f;
      for (const auto& fp : face_pts) {
        const Vec3 dp = fp - tip;
        const float vh = dot(dp, h_dir);
        const float vt = dot(dp, out_w);
        hmin = std::min(hmin, vh); hmax = std::max(hmax, vh);
        thmin = std::min(thmin, vt); thmax = std::max(thmax, vt);
      }
      const float m_hh = std::clamp(0.47f * (hmax - hmin), 0.0038f, (r == 1) ? 0.0082f : 0.0066f);
      const float m_th = std::clamp(0.46f * (thmax - thmin), 0.0020f, (r == 1) ? 0.0038f : 0.0030f);
      tips[r] = {tip, t_rib, m_hh, m_th, true};
    }

    // Helper: measure exact LATERAL notch edge (x, z_mid) on Sternum at fraction frac in [0..1]
    // (inserts strictly into the lateral margin at z_mid so cartilage NEVER slaps onto the front face of Sternum!)
    auto sternal_notch_anchor = [&](float frac, int r) -> Vec3 {
      const float ty = ss.bmin.y + frac * st_h;
      float extreme_x = -1e9f;
      float edge_x = ss.mean.x + sgn * ((r == 1) ? 0.022f : 0.014f);
      float z_sum = 0.0f;
      int z_cnt = 0;
      for (size_t i = 0; i < st.positions.size() / 3u; ++i) {
        const float y = st.positions[i * 3u + 1u];
        if (std::fabs(y - ty) < 0.0095f) {
          const float x = st.positions[i * 3u];
          const float z = st.positions[i * 3u + 2u];
          if (sgn * x > extreme_x) {
            extreme_x = sgn * x;
            edge_x = x;
          }
          z_sum += z;
          ++z_cnt;
        }
      }
      const float z_mid = (z_cnt > 0) ? (z_sum / static_cast<float>(z_cnt)) : ss.mean.z;
      // Tuck 2.8 mm inside the lateral sternal notch wall at the exact mid-thickness Z plane (zero front protrusion!)
      return {edge_x - sgn * 0.0028f, ty, z_mid - 0.0005f};
    };

    std::array<CartCurve, 11> curves{};

    // 2. Build True Ribs 1..7: strictly C1-tangent continuous out of each CT bony rib tip -> graceful J-dip ->
    //    crisp lateral insertion into the exact sternocostal notch!
    for (int r = 1; r <= 7; ++r) {
      if (!tips[r].valid) continue;
      const auto& rt = tips[r];
      // Start 2.4 mm inside the bony costochondral cup for an invisible seamless union!
      const Vec3 p_start = rt.tip - rt.t_rib * 0.0024f;
      const Vec3 p_end = sternal_notch_anchor(kNotchFrac[r - 1], r);
      const float dist = length(p_end - p_start);

      Vec3 t0{}, t1{};
      float h0 = (r == 1) ? std::max(rt.half_h, 0.0072f) : rt.half_h;
      float th0 = (r == 1) ? std::max(rt.half_th, 0.0032f) : std::min(rt.half_th, h0 * 0.48f);
      float h1 = h0 * ((r == 1) ? 0.94f : ((r <= 4) ? 0.80f : 0.74f));
      float th1 = th0 * 0.88f;

      if (r == 1) {
        // Rib 1: short, broad, flat synchondrosis directly into Manubrium superolateral notch
        const Vec3 chord = normalize(p_end - p_start);
        t0 = normalize(rt.t_rib * 0.55f + chord * 0.45f) * (dist * 0.88f);
        t1 = chord * (dist * 0.85f);
      } else if (r == 2) {
        // Rib 2: exits C1-tangent to Rib 2 and levels smoothly into Sternal Angle (Angulus sterni)
        t0 = normalize(rt.t_rib * 0.72f + Vec3{-sgn * 0.28f, 0.04f, 0.04f}) * (dist * 0.80f);
        t1 = normalize(Vec3{-sgn * 0.96f, 0.14f, -0.18f}) * (dist * 0.78f);
      } else if (r <= 4) {
        // Ribs 3-4: smooth gentle downward exit from bony rib -> rounded curve into sternal body notch!
        const Vec3 chord = normalize(p_end - p_start);
        t0 = normalize(rt.t_rib * 0.80f + chord * 0.20f) * (dist * 0.68f);
        t1 = normalize(Vec3{-sgn * 0.90f, 0.30f, -0.16f}) * (dist * 0.76f);
      } else {
        // Ribs 5-7: smooth organic rounded J-arch (zero sharp V-elbow!) sweeping gracefully up into sternum!
        const Vec3 chord = normalize(p_end - p_start);
        const float up_arr = (r == 5) ? 0.48f : ((r == 6) ? 0.68f : 0.82f);
        const float rib_w  = (r == 5) ? 0.76f : ((r == 6) ? 0.68f : 0.60f);
        t0 = normalize(rt.t_rib * rib_w + chord * (1.0f - rib_w)) * (dist * 0.66f);
        t1 = normalize(Vec3{-sgn * 0.68f, up_arr, -0.14f}) * (dist * 0.84f);
      }

      curves[r] = {p_start, t0, p_end, t1, h0, th0, h1, th1, true};
      append_cartilage_ribbon(p_start, t0, p_end, t1, h0, th0, h1, th1, 16);
    }

    // 3. Build Unified Confluent False Costal Arch (Ribs 8, 9, 10 -> ONE sleek flowing inferior costal margin
    //    merging tangentially into Rib 7, NOT 4 parallel detached sticks!)
    for (int r = 8; r <= 10; ++r) {
      if (!tips[r].valid) continue;
      const auto& rt = tips[r];
      const Vec3 p_start = rt.tip - rt.t_rib * 0.0022f;
      const int parent_r = r - 1;
      // Short, graceful upward-curving margin slips fusing early & tangentially into the parent cartilage above!
      const float fuse_u = (r == 8) ? 0.44f : ((r == 9) ? 0.48f : 0.54f);
      Vec3 p_end{}, t0{}, t1{};
      if (curves[parent_r].valid) {
        const auto& pc = curves[parent_r];
        const auto [p_att, t_att] = eval_hermite(pc.p0, pc.t0, pc.p1, pc.t1, fuse_u);
        // Merge directly onto the parent's centerline-inferior margin so the Y-junction is 100% seamless!
        p_end = p_att + Vec3{0.0f, -pc.h0 * 0.14f, 0.0f};
        const float dist = length(p_end - p_start);
        // Sweep cleanly upward & medially along the chest wall out of the rib tip and blend tangentially into parent!
        const Vec3 chord = normalize(p_end - p_start);
        t0 = normalize(rt.t_rib * 0.30f + chord * 0.70f) * (dist * 0.70f);
        t1 = normalize(t_att * 0.84f + chord * 0.28f) * (dist * 0.85f);
      } else {
        p_end = {ss.mean.x + sgn * (0.032f + 0.016f * (r - 7)), ss.bmin.y - 0.012f * (r - 7), ss.mean.z};
        const float dist = length(p_end - p_start);
        t0 = rt.t_rib * (dist * 0.75f);
        t1 = normalize(p_end - p_start) * (dist * 0.75f);
      }
      const float h0 = std::clamp(rt.half_h * (0.94f - 0.08f * (r - 8)), 0.0032f, 0.0056f);
      const float h1 = h0 * 0.82f;
      const float th0 = std::min(rt.half_th * 0.92f, h0 * 0.46f);
      const float th1 = th0 * 0.86f;

      curves[r] = {p_start, t0, p_end, t1, h0, th0, h1, th1, true};
      append_cartilage_ribbon(p_start, t0, p_end, t1, h0, th0, h1, th1, 14);
    }

    // 4. Loft smooth, flush confluent interchondral cartilage web panels between 6-7 and 7-8
    //    (fixed topology -> 100% GPU morph=1; creates the authentic solid anatomical costal-arch shield!)
    if (curves[6].valid && curves[7].valid) {
      append_interchondral_web(
          curves[6].p0, curves[6].t0, curves[6].p1, curves[6].t1, 0.42f, 0.86f,
          curves[7].p0, curves[7].t0, curves[7].p1, curves[7].t1, 0.44f, 0.88f,
          0.0024f, 10);
    }
    if (curves[7].valid && curves[8].valid) {
      append_interchondral_web(
          curves[7].p0, curves[7].t0, curves[7].p1, curves[7].t1, 0.14f, 0.46f,
          curves[8].p0, curves[8].t0, curves[8].p1, curves[8].t1, 0.30f, 0.92f,
          0.0022f, 8);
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
    // Take conservative minimum of Left & Right bony faces, tucked cleanly inside subchondral rim -> ZERO cork overhang!
    rad[static_cast<size_t>(b)] = std::min(rl[static_cast<size_t>(b)], rr[static_cast<size_t>(b)]) * 0.87f;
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

  // 4. Sculpt anatomical wedge-shaped Discus interpubicus (wider anteriorly with decussating ligament fibers,
  //    narrower posteriorly, softly concave waist blending smoothly into the inferior subpubic arch!)
  const float raw_gap = std::max(x_l_edge - x_r_edge, 0.0018f);
  const float age_narrow = 1.0f - 0.36f * age_oss_01;
  const float preg_widen = static_cast<float>(std::clamp(genome.physiology.pregnancy_weeks / 40.0, 0.0, 1.0) * 0.0022);
  // Seat 2.0 mm INSIDE each opposing pubic cortex so bone-to-fibrocartilage union is 100% seamless!
  const float half_w_base = std::clamp(0.5f * raw_gap * age_narrow + 0.0020f + preg_widen, 0.0028f, 0.0068f);

  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0 = Right face (-X) .. 1 = Left face (+X)
    const float s = (u - 0.5f) * 2.0f;  // -1 .. +1
    const float s_mid = std::sin(u * kPi);  // 0 at bony faces, 1 at exact sagittal midline
    // Subtle hourglass waist in young adults (-7% recessed at midline so it blends smoothly into pubic crest & subpubic arch!)
    // transitioning into a subtle bridged anterior bony rim in elderly synostosis (65-95y)
    const float waist = 1.0f + (-0.075f * (1.0f - age_oss_01) + 0.045f * age_oss_01) * s_mid;
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * (static_cast<float>(c) + 0.5f)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      const float ant_fac = ct * ant_sign;  // +1 = anterior (+Z), -1 = posterior (-Z)
      // Real interpubic disc is a physiological wedge: wider anteriorly (+28%), sleeker posteriorly (-18%)
      const float wedge_hw = half_w_base * (1.0f + 0.24f * ant_fac);
      // Taper gently toward inferior subpubic arch (st < 0) so the subpubic arch forms a smooth continuous curve!
      const float inf_taper = (st < 0.0f) ? (1.0f - 0.14f * (-st) * s_mid) : 1.0f;
      // Subtle rounded bevel where fibrocartilage enters bone cortex at u=0 and u=1
      const float edge_seat = 0.96f + 0.04f * s_mid;
      const float r_eff = rad[static_cast<size_t>(c)] * waist * inf_taper * edge_seat;
      const float ant_osteophyte = (ant_fac > 0.35f) ? (0.0012f * age_oss_01 * ant_fac * s_mid) : 0.0f;
      const float x_pos = mid_x + s * wedge_hw;
      const Vec3 yz_off = e_thick * (ct * r_eff + ant_osteophyte * ant_sign) + e_long * (st * r_eff);
      grid[static_cast<size_t>(r * kCols + c)] = {x_pos, mid.y + yz_off.y, mid.z + yz_off.z};
    }
  }
  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 224u);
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

ProceduralBoneMesh build_ct_anchored_xiphoid(
    const ProceduralBoneMesh& ct_sternum, const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:7487";
  out.name = "XiphoidProcess";
  // Hyaline cartilage in young adults (18-38y), progressively ossifying to cortical bone after age ~40-65y!
  const float age_oss = static_cast<float>(std::clamp((genome.age_years - 36.0) / 34.0, 0.0, 1.0));
  out.material = (age_oss >= 0.45f) ? BoneMaterialKind::CorticalBone : BoneMaterialKind::CostalCartilage;
  out.hounsfield_units = 115.0f + age_oss * 980.0f;
  out.represented_bone_count = 0u;  // Part of Sternum bone count

  const size_t nv = ct_sternum.positions.size() / 3u;
  if (nv < 24u) return out;
  const auto st = compute_stats(ct_sternum);
  const float sy = std::max(st.bmax.y - st.bmin.y, 0.08f);

  // Locate exact inferior xiphisternal junction center on bottom 10% of CT Sternum
  Vec3 base_c{};
  float base_minx = 1e9f, base_maxx = -1e9f;
  int cnt = 0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = ct_sternum.positions[i * 3u];
    const float y = ct_sternum.positions[i * 3u + 1u];
    const float z = ct_sternum.positions[i * 3u + 2u];
    if (y <= st.bmin.y + 0.014f) {
      base_c = base_c + Vec3{x, y, z};
      base_minx = std::min(base_minx, x);
      base_maxx = std::max(base_maxx, x);
      ++cnt;
    }
  }
  if (cnt < 4) return out;
  base_c = base_c * (1.0f / static_cast<float>(cnt));

  const float half_w_base = std::clamp(0.32f * (base_maxx - base_minx), 0.0054f, 0.0084f);
  const float len = std::clamp(sy * 0.19f, 0.022f, 0.030f);

  // Flattened lanceolate spearhead Processus xiphoideus recessed slightly behind the xiphisternal junction
  // and cleanly framed between the bilateral 7th sternocostal cartilages!
  constexpr int kRows = 10;
  constexpr int kCols = 16;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0 = inside sternum, 1 = inferior apex
    const float y_cur = base_c.y + 0.0040f - (len + 0.0040f) * u;
    const float z_cur = (base_c.z - 0.0014f) - 0.0018f * std::sin(u * kPi * 0.85f) + 0.0008f * u * u;
    // Smooth organic lanceolate xiphoid profile: slightly waisted neck, rounded paddle body, soft blunt apex
    const float w_prof = (u < 0.35f) ? (0.84f + 0.16f * std::sin((u / 0.35f) * (0.5f * kPi)))
                                     : std::max(0.24f, 1.00f * std::pow(1.0f - (u - 0.35f) / 0.65f, 0.55f));
    const float rx = half_w_base * w_prof;
    const float rz = std::clamp(0.0035f * (1.0f - 0.42f * u), 0.0018f, 0.0036f);
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st_a = std::sin(th);
      const float ex = std::copysign(std::pow(std::fabs(ct), 0.78f), ct);
      const float ez = std::copysign(std::pow(std::fabs(st_a), 0.82f), st_a);
      // Row r grows along -Y; col c grows at th=0 from +X toward +Z -> cross(+Z, -Y) = +X (STRICTLY OUTWARD!)
      grid[static_cast<size_t>(r * kCols + c)] = {base_c.x + ex * rx, y_cur, z_cur + ez * rz};
    }
  }
  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 232u);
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
  const float sgn = left_side ? 1.0f : -1.0f;
  auto it_mc = ct_bones.find("HandMeta1" + suf);
  auto it_pp = ct_bones.find("HandProxP1" + suf);
  if (it_mc == ct_bones.end() || it_pp == ct_bones.end() || !it_mc->second || !it_pp->second) return out;

  const auto sm = compute_stats(*it_mc->second);
  const auto sp = compute_stats(*it_pp->second);
  const Vec3 axis = normalize(sp.mean - sm.mean);
  const Vec3 mcp = {
      0.5f * (sm.mean.x + sp.mean.x),
      0.5f * (sm.bmin.y + sp.bmax.y),
      0.5f * (sm.mean.z + sp.mean.z),
  };
  Vec3 palmar = normalize({-sgn * 0.45f, 0.0f, 0.89f});
  palmar = normalize(palmar - axis * dot(palmar, axis));
  const Vec3 radio_ulnar = normalize(cross(axis, palmar));

  for (float pair_s : {-1.0f, 1.0f}) {
    const Vec3 sc = mcp + palmar * 0.0056f + radio_ulnar * (pair_s * 0.0034f) + axis * (-0.0012f);
    constexpr int kRows = 7, kCols = 12;
    std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
    const float rx = 0.0018f, ry = 0.0025f, rz = 0.0016f;
    for (int r = 0; r < kRows; ++r) {
      const float phi = -0.5f * kPi + kPi * (static_cast<float>(r) / static_cast<float>(kRows - 1));
      const float cp = std::max(0.08f, std::cos(phi));
      const float sp_a = std::sin(phi);
      for (int c = 0; c < kCols; ++c) {
        const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
        grid[static_cast<size_t>(r * kCols + c)] =
            sc + radio_ulnar * (std::cos(th) * cp * rx)
               + palmar * (std::sin(th) * cp * rz)
               + axis * (sp_a * ry);
      }
    }
    append_grid_surface(out, kRows, kCols, true, true, grid);
  }
  compute_normals_and_ao(out, 224u);
  return out;
}

void sculpt_ct_bony_landmarks_and_entheses(ProceduralBoneMesh& bone, const BodyGenome& genome) {
  const size_t nv = bone.positions.size() / 3u;
  if (nv < 24u || bone.normals.size() != nv * 3u || bone.material != BoneMaterialKind::CorticalBone) return;
  if (bone.vertex_ao.size() != nv) bone.vertex_ao.assign(nv, 232u);

  const auto& n = bone.name;
  const bool is_femur   = (n == "Femur_L" || n == "Femur_R");
  const bool is_tibia   = (n == "Tibia_L" || n == "Tibia_R");
  const bool is_humerus = (n == "Humerus_L" || n == "Humerus_R");
  const bool is_radius  = (n == "Radius_L" || n == "Radius_R");
  const bool is_ulna    = (n == "Ulna_L" || n == "Ulna_R");
  const bool is_pelvis  = (n == "Pelvis_L" || n == "Pelvis_R");
  const bool is_patella = (n == "Patella_L" || n == "Patella_R");
  const bool is_sternum = (n == "Sternum");
  const bool is_head    = (n == "Head");
  const bool is_jaw     = (n == "Jaw");
  const bool is_hand_dp = (n.rfind("HandDistP", 0) == 0);
  if (!is_femur && !is_tibia && !is_humerus && !is_radius && !is_ulna &&
      !is_pelvis && !is_patella && !is_sternum && !is_head && !is_jaw && !is_hand_dp) {
    return;
  }

  const float side = (n.size() >= 2u && n[n.size() - 2u] == '_' && n.back() == 'L') ? 1.0f : -1.0f;
  const auto st = compute_stats(bone);
  const float sx = std::max(st.bmax.x - st.bmin.x, 1e-4f);
  const float sy = std::max(st.bmax.y - st.bmin.y, 1e-4f);
  const float sz = std::max(st.bmax.z - st.bmin.z, 1e-4f);

  // Wolff's Law enthesis ruggedness scales naturally with skeletal muscle mass & biological robustness!
  const float smmi_fac = static_cast<float>(std::clamp((genome.metabolic.skeletal_muscle_mass_index - 6.0) / 5.0, 0.55, 1.45));
  const float sex_fac = (genome.sex == BiologicalSex::Male) ? 1.15f : 0.92f;
  const float enthesis_amp = std::clamp(smmi_fac * sex_fac, 0.55f, 1.50f);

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
      // 3. Adductor tubercle on superomedial femoral condyle
      const float w_at = gauss(uy, 0.115f, 0.018f) * std::max(0.0f, n_med) * gauss(uz, 0.42f, 0.18f);
      if (w_at > 0.05f) {
        x += nx * (0.0016f * enthesis_amp * w_at);
        y += 0.0008f * enthesis_amp * w_at;
      }
    } else if (is_tibia) {
      // 1. Sharp Anterior Tibial Crest (Crista anterior tibiae — iconic anterior shin ridge!)
      const float w_sh = gauss(uy, 0.48f, 0.28f) * std::pow(std::max(0.0f, nz), 3.4f);
      if (w_sh > 0.05f) {
        z += 0.0017f * enthesis_amp * w_sh;
      }
      // 2. Prominent Tibial Tuberosity (patellar ligament enthesis!)
      const float w_tt = gauss(uy, 0.855f, 0.032f) * std::pow(std::max(0.0f, nz), 2.2f);
      if (w_tt > 0.04f) {
        z += (0.0024f + 0.0005f * hf) * enthesis_amp * w_tt;
        darken_ao(i, 0.14f * w_tt);
      }
      // 3. Posterior oblique Soleal Line (Linea musculi solei)
      const float soleal_y = 0.72f + 0.14f * (1.0f - umed);
      const float w_sl = gauss(uy, soleal_y, 0.028f) * std::pow(std::max(0.0f, -nz), 2.0f);
      if (w_sl > 0.04f) {
        z -= (0.0015f + 0.0004f * hf) * enthesis_amp * w_sl;
        darken_ao(i, 0.13f * w_sl);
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
    } else if (is_radius) {
      // Prominent Radial Tuberosity (Biceps brachii supination torque enthesis!)
      const float w_rt = gauss(uy, 0.84f, 0.038f) * std::max(0.0f, n_med * 0.75f + nz * 0.66f);
      if (w_rt > 0.04f) {
        const float disp = (0.0020f + 0.0004f * hf) * enthesis_amp * w_rt;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.14f * w_rt);
      }
    } else if (is_ulna) {
      // Sharp interosseous border & Ulnar tuberosity (Brachialis)
      const float w_ut = gauss(uy, 0.85f, 0.036f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_ut > 0.04f) {
        z += (0.0016f + 0.0004f * hf) * enthesis_amp * w_ut;
        darken_ao(i, 0.14f * w_ut);
      }
    } else if (is_pelvis) {
      // 1. Sharper posteromedial Ischial Spine (Spina ischiadica — sacrospinous ligament & pelvic floor!)
      const float w_is = gauss(uy, 0.30f, 0.045f) * gauss(uz, 0.25f, 0.08f) * std::max(0.0f, n_med * 0.7f - nz * 0.7f);
      if (w_is > 0.04f) {
        x -= side * 0.0028f * w_is;
        z -= 0.0018f * w_is;
      }
      // 2. Rough Ischial Tuberosity (hamstring & sacrotuberous enthesis)
      const float w_it = gauss(uy, 0.10f, 0.065f) * gauss(uz, 0.32f, 0.14f) * std::max(0.0f, -ny * 0.6f - nz * 0.8f);
      if (w_it > 0.04f) {
        const float disp = (0.0012f + 0.0005f * hf) * enthesis_amp * w_it;
        x += nx * disp; y += ny * disp; z += nz * disp;
        darken_ao(i, 0.16f * w_it);
      }
      // 3. Crisp Pubic Tubercle (inguinal ligament attachment)
      const float w_pt = gauss(uy, 0.22f, 0.032f) * gauss(umed, 0.86f, 0.07f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_pt > 0.05f) {
        z += 0.0015f * enthesis_amp * w_pt;
      }
    } else if (is_patella) {
      // Refine inferior Apex patellae into authentic inverted rounded triangle matching anatomical reference!
      if (uy < 0.38f) {
        const float t = (0.38f - uy) / 0.38f;
        const float dx = x - st.mean.x;
        x = st.mean.x + dx * (1.0f - 0.20f * t * t);
        y -= 0.0024f * t * t * (1.0f - std::min(1.0f, std::fabs(dx) / (0.5f * sx)));
      }
    } else if (is_sternum) {
      // Crisp transverse Manubriosternal Synchondrosis (Angulus sterni at uy=0.695) + subtle sternebrae lines (3-5)!
      const float w_ms = gauss(uy, 0.695f, 0.013f);
      const float w_st = std::max({gauss(uy, 0.52f, 0.009f), gauss(uy, 0.37f, 0.009f), gauss(uy, 0.235f, 0.009f)}) * 0.45f;
      if (w_ms > 0.08f) {
        z -= 0.0010f * w_ms * std::max(0.0f, nz);
        darken_ao(i, 0.34f * w_ms);
      } else if (w_st > 0.06f) {
        z += 0.00035f * w_st * std::max(0.0f, nz);
        darken_ao(i, 0.12f * w_st);
      }
    } else if (is_head) {
      const float dx = x - st.mean.x;
      const float dy = y - st.mean.y;
      const float dz = z - st.mean.z;
      // 1. Subtle vertical Alveolar Juga (Juga alveolaria) flutes over maxillary tooth roots!
      if (dz > 0.056f && dy < -0.048f && dy > -0.078f && std::fabs(dx) < 0.032f && nz > 0.35f) {
        const float juga = std::cos(dx * 840.0f) * 0.5f + 0.5f;
        const float env = gauss(dy, -0.062f, 0.009f) * gauss(dx, 0.0f, 0.022f);
        z += (juga - 0.35f) * 0.00085f * env;
        darken_ao(i, (1.0f - juga) * 0.14f * env);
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
    } else if (is_hand_dp) {
      // Authentic spade/tuft flared Ungual Tuberosity (Tuberositas phalangis distalis) on all 10 fingertips!
      if (uy < 0.36f) {
        const float t = (0.36f - uy) / 0.36f;
        const float flare = 0.24f * std::sin(t * kPi * 0.85f);
        x = st.mean.x + (x - st.mean.x) * (1.0f + flare);
        z = st.mean.z + (z - st.mean.z) * (1.0f - 0.10f * t);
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
  const bool is_jaw      = (n == "Jaw");
  const bool is_hand_mc  = (n.rfind("HandMeta", 0) == 0);
  if (!is_femur && !is_humerus && !is_radius && !is_ulna && !is_tibia && !is_fibula &&
      !is_talus && !is_calc && !is_scapula && !is_clavicle && !is_sternum &&
      !is_patella && !is_pelvis && !is_jaw && !is_hand_mc) {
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
      // 2. Distal Condyli femoris + anterior patellar trochlea (Facies patellaris)
      if (uy < 0.110f && umed_d > 0.06f && umed_d < 0.94f) {
        const float w_lat_med = smoothstepf(0.08f, 0.18f, umed_d) * smoothstepf(0.92f, 0.82f, umed_d);
        const float w_inf = smoothstepf(0.056f, 0.036f, uy) * smoothstepf(0.08f, -0.22f, ny);
        const float troch_top = 0.094f - 0.016f * umed_d;
        const float w_ant = smoothstepf(0.48f, 0.62f, uz_d) * smoothstepf(0.14f, 0.38f, nz)
                          * smoothstepf(troch_top + 0.008f, troch_top - 0.008f, uy)
                          * smoothstepf(0.12f, 0.22f, umed_d) * smoothstepf(0.88f, 0.78f, umed_d);
        const float notch_cut = smoothstepf(0.34f, 0.42f, umed_d) * smoothstepf(0.66f, 0.58f, umed_d)
                              * smoothstepf(0.024f, 0.040f, uy);
        const float w_post = smoothstepf(0.52f, 0.38f, uz_d) * smoothstepf(-0.12f, -0.36f, nz)
                           * smoothstepf(0.082f, 0.062f, uy) * (1.0f - notch_cut);
        const float wd = w_lat_med * std::max({w_inf, w_ant, w_post});
        if (wd > w_cart) { w_cart = wd; pad_m = 0.00052f; }
      }
    } else if (is_humerus) {
      // 1. Caput humeri: full medial-superior-anterior dome clearly visible at shoulder joint just like Wikipedia!
      const float wh = smoothstepf(0.885f, 0.920f, uy) * smoothstepf(0.34f, 0.50f, umed_p)
                     * smoothstepf(0.10f, 0.36f, n_med * 0.62f + ny * 0.68f + nz * 0.26f);
      // 2. Distal Trochlea & Capitulum humeri
      const float wd = smoothstepf(0.072f, 0.048f, uy) * smoothstepf(0.16f, 0.26f, umed_d)
                     * smoothstepf(0.84f, 0.74f, umed_d) * smoothstepf(0.32f, 0.02f, ny);
      w_cart = std::max(wh, wd);
      pad_m = (wh >= wd) ? 0.00045f : 0.00038f;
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
      // 1. Proximal tibial plateau (visible superior hyaline rim at knee joint line!)
      const float wp = smoothstepf(0.934f, 0.962f, uy) * smoothstepf(0.24f, 0.56f, ny)
                     * smoothstepf(0.04f, 0.14f, umed_p) * smoothstepf(0.96f, 0.86f, umed_p);
      // 2. Distal tibial plafond & medial malleolus lateral ankle facet
      const float wd = smoothstepf(0.056f, 0.032f, uy) * smoothstepf(-0.34f, -0.62f, ny);
      w_cart = std::max(wp, wd);
      pad_m = (wp >= wd) ? 0.00048f : 0.00038f;
    } else if (is_fibula) {
      // Distal lateral malleolus medial articular facet (ankle mortise!) + proximal tibiofibular facet
      const float wd = smoothstepf(0.075f, 0.038f, uy) * smoothstepf(0.25f, 0.58f, n_med);
      const float wp = smoothstepf(0.945f, 0.975f, uy) * smoothstepf(0.25f, 0.58f, n_med);
      w_cart = std::max(wd, wp);
      pad_m = 0.00032f;
    } else if (is_talus) {
      // Trochlea tali (superior ankle dome & medial/lateral malleolar facets — closes dark ankle gap!) + Talar head
      const float wdome = smoothstepf(0.56f, 0.78f, uy) * smoothstepf(0.18f, 0.55f, ny);
      const float whead = smoothstepf(0.76f, 0.92f, uz) * smoothstepf(0.25f, 0.60f, nz);
      w_cart = std::max(wdome, whead);
      pad_m = 0.00042f;
    } else if (is_calc) {
      // Superior posterior/middle subtalar articular facets
      w_cart = smoothstepf(0.68f, 0.86f, uy) * smoothstepf(0.32f, 0.68f, ny)
             * smoothstepf(0.24f, 0.42f, uz) * smoothstepf(0.92f, 0.74f, uz);
      pad_m = 0.00038f;
    } else if (is_scapula) {
      // Glenoid cavity + Acromial AC articular facet
      const float wg = smoothstepf(0.05f, 0.14f, umed) * smoothstepf(0.50f, 0.40f, umed)
                     * smoothstepf(0.41f, 0.49f, uy) * smoothstepf(0.83f, 0.74f, uy)
                     * smoothstepf(0.40f, 0.52f, uz) * smoothstepf(0.28f, 0.50f, -n_med)
                     * smoothstepf(-0.05f, 0.18f, nz);
      const float wac = smoothstepf(0.84f, 0.94f, uy) * smoothstepf(0.68f, 0.84f, uz)
                      * smoothstepf(0.18f, 0.45f, n_med);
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
      w_cart = smoothstepf(0.50f, 0.36f, uz) * smoothstepf(-0.22f, -0.48f, nz)
             * smoothstepf(0.14f, 0.26f, uy) * smoothstepf(0.95f, 0.86f, uy);
      pad_m = 0.00060f;
    } else if (is_pelvis) {
      // Horseshoe-shaped Facies lunata inside Acetabulum with silky feathered labral margin
      const float dc_y = (uy - 0.37f) / 0.10f;
      const float dc_z = (uz - 0.45f) / 0.12f;
      const float r2 = dc_y * dc_y + dc_z * dc_z;
      w_cart = smoothstepf(0.25f, 0.31f, uy) * smoothstepf(0.54f, 0.47f, uy)
             * smoothstepf(0.46f, 0.36f, umed) * smoothstepf(0.25f, 0.33f, uz) * smoothstepf(0.66f, 0.57f, uz)
             * smoothstepf(0.26f, 0.48f, -n_med) * smoothstepf(0.32f, 0.10f, ny)
             * smoothstepf(0.12f, 0.28f, r2) * smoothstepf(1.24f, 0.96f, r2);
      pad_m = 0.00042f;
    } else if (is_jaw) {
      // Bilateral Mandibular Condylar Heads (TMJ articular cartilage!)
      w_cart = smoothstepf(0.90f, 0.97f, uy) * smoothstepf(0.36f, 0.14f, uz) * smoothstepf(0.15f, 0.50f, ny);
      pad_m = 0.00032f;
    } else if (is_hand_mc) {
      // Distal Metacarpal heads (MCP synovial joint caps)
      w_cart = smoothstepf(0.16f, 0.05f, uy) * smoothstepf(0.10f, -0.35f, ny);
      pad_m = 0.00025f;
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
