// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_ossicles.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float length(const Vec3& a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
Vec3 normalize(const Vec3& a) {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}

void compute_normals_and_ao(ProceduralBoneMesh& mesh, uint8_t base_ao = 234u) {
  const size_t nv = mesh.positions.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  mesh.vertex_ao.assign(nv, base_ao);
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

/// Fast, zero-dependency binary little-endian PLY loader for OpenEar 125 um ossicle meshes.
bool load_binary_ply_mm(const std::filesystem::path& path, ProceduralBoneMesh& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;

  std::string line;
  uint32_t nv = 0u, nf = 0u;
  bool is_binary_le = false;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind("format binary_little_endian", 0) == 0) is_binary_le = true;
    else if (line.rfind("element vertex ", 0) == 0) nv = static_cast<uint32_t>(std::stoul(line.substr(15)));
    else if (line.rfind("element face ", 0) == 0) nf = static_cast<uint32_t>(std::stoul(line.substr(13)));
    else if (line == "end_header") break;
  }
  if (!is_binary_le || nv == 0u || nf == 0u) return false;

  out.positions.resize(static_cast<size_t>(nv) * 3u);
  if (!f.read(reinterpret_cast<char*>(out.positions.data()),
              static_cast<std::streamsize>(out.positions.size() * sizeof(float)))) {
    return false;
  }

  out.indices.reserve(static_cast<size_t>(nf) * 3u);
  for (uint32_t i = 0; i < nf; ++i) {
    uint8_t cnt = 0u;
    if (!f.read(reinterpret_cast<char*>(&cnt), 1)) return false;
    std::vector<int32_t> face(cnt);
    if (!f.read(reinterpret_cast<char*>(face.data()), static_cast<std::streamsize>(cnt * sizeof(int32_t)))) {
      return false;
    }
    for (uint8_t k = 1u; k + 1u < cnt; ++k) {
      out.indices.push_back(static_cast<uint32_t>(face[0]));
      out.indices.push_back(static_cast<uint32_t>(face[k]));
      out.indices.push_back(static_cast<uint32_t>(face[k + 1u]));
    }
  }
  return !out.indices.empty();
}

void append_capsule_mm(ProceduralBoneMesh& m, const Vec3& a, const Vec3& b, float ra, float rb, int segs = 10) {
  const Vec3 d = b - a;
  const Vec3 t = normalize(d);
  const Vec3 up = (std::fabs(t.y) < 0.85f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
  const Vec3 u = normalize(cross(up, t));
  const Vec3 v = cross(t, u);

  constexpr int kRings = 5;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int r = 0; r < kRings; ++r) {
    const float q = static_cast<float>(r) / static_cast<float>(kRings - 1);
    const float rad = (ra * (1.0f - q) + rb * q) * ((r == 0 || r == kRings - 1) ? 0.55f : 1.0f);
    const Vec3 c = a + d * q;
    for (int s = 0; s < segs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      const Vec3 p = c + u * (std::cos(th) * rad) + v * (std::sin(th) * rad);
      m.positions.push_back(p.x);
      m.positions.push_back(p.y);
      m.positions.push_back(p.z);
    }
  }
  for (int r = 0; r + 1 < kRings; ++r) {
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t i0 = base + static_cast<uint32_t>(r * segs + s);
      const uint32_t i1 = base + static_cast<uint32_t>(r * segs + sn);
      const uint32_t i2 = base + static_cast<uint32_t>((r + 1) * segs + s);
      const uint32_t i3 = base + static_cast<uint32_t>((r + 1) * segs + sn);
      m.indices.push_back(i0); m.indices.push_back(i2); m.indices.push_back(i1);
      m.indices.push_back(i1); m.indices.push_back(i2); m.indices.push_back(i3);
    }
  }
}

ProceduralBoneMesh make_procedural_ossicle_mm(int kind) {
  // Anatomical fallback in OpenEar ZETA millimeter frame (+Z medial, +Y inferior, +X anterior)
  ProceduralBoneMesh m;
  if (kind == 0) {
    // Malleus (~8.2 mm): rounded head, neck, anterior/lateral processes, manubrium
    append_capsule_mm(m, {26.5f, 16.5f, 31.0f}, {26.4f, 19.2f, 31.3f}, 1.25f, 0.80f, 12);
    append_capsule_mm(m, {26.4f, 19.2f, 31.3f}, {26.2f, 24.4f, 32.0f}, 0.68f, 0.35f, 10);
    append_capsule_mm(m, {26.4f, 19.3f, 31.3f}, {27.9f, 19.6f, 30.2f}, 0.50f, 0.25f, 8);
  } else if (kind == 1) {
    // Incus (~6.2 mm): body, short crus, descending long crus, lenticular process
    append_capsule_mm(m, {25.4f, 16.8f, 30.2f}, {24.2f, 18.5f, 29.8f}, 1.35f, 0.95f, 12);
    append_capsule_mm(m, {24.2f, 18.5f, 29.8f}, {22.6f, 18.8f, 27.6f}, 0.72f, 0.32f, 10);
    append_capsule_mm(m, {24.6f, 18.6f, 30.4f}, {23.2f, 22.8f, 32.3f}, 0.60f, 0.34f, 10);
  } else {
    // Stapes (~3.4 mm): head/neck, twin crura (stirrup arch), oval footplate (3.0 x 1.4 mm)
    append_capsule_mm(m, {23.0f, 22.6f, 32.4f}, {22.4f, 22.1f, 33.1f}, 0.42f, 0.34f, 10);
    append_capsule_mm(m, {22.4f, 22.1f, 33.1f}, {20.4f, 21.6f, 34.4f}, 0.26f, 0.24f, 8);
    append_capsule_mm(m, {22.4f, 22.1f, 33.1f}, {21.2f, 20.4f, 34.6f}, 0.26f, 0.24f, 8);
    append_capsule_mm(m, {20.2f, 21.7f, 34.6f}, {21.4f, 20.2f, 34.8f}, 0.58f, 0.58f, 12);
  }
  return m;
}

}  // namespace

std::vector<ProceduralBoneMesh> build_auditory_ossicles_6(
    const ProceduralBoneMesh* ct_head, const BodyGenome& genome,
    bool right_only, const std::string& openear_dir) {
  struct OssicleSpec {
    const char* ply_name;
    const char* name_r;
    const char* name_l;
    const char* fma_r;
    const char* fma_l;
    float hu;
    int kind;
  };
  static constexpr OssicleSpec kSpecs[3] = {
      {"03_Malleus.ply", "Malleus_R", "Malleus_L", "FMA:52753", "FMA:52753", 1580.0f, 0},
      {"04_Incus.ply",   "Incus_R",   "Incus_L",   "FMA:52752", "FMA:52752", 1490.0f, 1},
      {"05_Stapes.ply",  "Stapes_R",  "Stapes_L",  "FMA:52751", "FMA:52751", 1420.0f, 2},
  };

  // Determine exact CT temporal bone tympanic cavity origin from live CT Head bounding box!
  // On CT Head: +X = Left, -X = Right, +Y = Superior, +Z = Anterior.
  // Right tympanic cavity sits ~16 mm medial to the External Acoustic Meatus (~54% of half-width from midline).
  Vec3 head_ctr{0.0f, 0.666f, -0.015f};
  Vec3 head_half{0.070f, 0.076f, 0.096f};
  if (ct_head && !ct_head->positions.empty()) {
    Vec3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
    const size_t nv = ct_head->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      mn.x = std::min(mn.x, ct_head->positions[i * 3u]);
      mx.x = std::max(mx.x, ct_head->positions[i * 3u]);
      mn.y = std::min(mn.y, ct_head->positions[i * 3u + 1u]);
      mx.y = std::max(mx.y, ct_head->positions[i * 3u + 1u]);
      mn.z = std::min(mn.z, ct_head->positions[i * 3u + 2u]);
      mx.z = std::max(mx.z, ct_head->positions[i * 3u + 2u]);
    }
    head_ctr = (mn + mx) * 0.5f;
    head_half = (mx - mn) * 0.5f;
  }

  // Right tympanic cavity center in meters
  const Vec3 tymp_r{
      head_ctr.x - head_half.x * 0.56f,
      head_ctr.y - head_half.y * 0.44f,
      head_ctr.z - head_half.z * 0.16f,
  };

  // Subtle biological size scaling (human ossicles reach adult size in utero, minimal stature correlation ~2-3%)
  const float oss_scale = 0.001f * static_cast<float>(0.97 + 0.06 * std::clamp((genome.height_m - 1.50) / 0.45, 0.0, 1.0));

  // OpenEar ZETA right-ear chain centroid in mm:
  //   Malleus=(26.45, 20.34, 31.50), Incus=(24.79, 19.10, 30.11), Stapes=(21.47, 21.42, 33.72)
  // Axis mapping from OpenEar ZETA right ear -> Body Simulator (+X Left, +Y Up, +Z Anterior):
  //   OpenEar +Z points MEDIALLY (EAC z=23.9 -> TM z=31.7 -> Stapes z=33.7 -> Cochlea z=35.0) => +X (towards midline!)
  //   OpenEar +Y points INFERIORLY (Malleus head -> manubrium tip)                             => -Y (downward!)
  //   OpenEar +X points ANTERIORLY (Incus short crus posterior -> Malleus anterior)            => +Z (forward!)
  const Vec3 openear_ctr_mm{24.4f, 20.2f, 31.8f};

  std::vector<ProceduralBoneMesh> out;
  out.reserve(right_only ? 3u : 6u);
  const std::filesystem::path base_dir(openear_dir);

  for (const auto& sp : kSpecs) {
    ProceduralBoneMesh raw;
    const auto ply_path = base_dir / sp.ply_name;
    if (!std::filesystem::exists(ply_path) || !load_binary_ply_mm(ply_path, raw)) {
      raw = make_procedural_ossicle_mm(sp.kind);
    }

    // Transform Right ossicle into Body Simulator meters inside the Right tympanic cavity
    ProceduralBoneMesh right_m;
    right_m.fma_id = sp.fma_r;
    right_m.name = sp.name_r;
    right_m.material = BoneMaterialKind::CorticalBone;
    right_m.hounsfield_units = sp.hu;
    right_m.represented_bone_count = 1u;
    right_m.indices = raw.indices;
    const size_t nv = raw.positions.size() / 3u;
    right_m.positions.resize(nv * 3u);
    for (size_t i = 0; i < nv; ++i) {
      const float ox = raw.positions[i * 3u + 0u] - openear_ctr_mm.x;
      const float oy = raw.positions[i * 3u + 1u] - openear_ctr_mm.y;
      const float oz = raw.positions[i * 3u + 2u] - openear_ctr_mm.z;
      // Right ear mapping: (+Z_oe -> +X medial, +Y_oe -> -Y inferior, +X_oe -> +Z anterior)
      // Determinant of [[0,0,1],[0,-1,0],[1,0,0]] = +1 (orientation-preserving SO(3) rotation!)
      right_m.positions[i * 3u + 0u] = tymp_r.x + oz * oss_scale;
      right_m.positions[i * 3u + 1u] = tymp_r.y - oy * oss_scale;
      right_m.positions[i * 3u + 2u] = tymp_r.z + ox * oss_scale;
    }
    compute_normals_and_ao(right_m, 238u);

    if (!right_only) {
      // Mirror cleanly across cranial midline X = head_ctr.x to form Left ear ossicle (flip triangle winding!)
      ProceduralBoneMesh left_m = right_m;
      left_m.fma_id = sp.fma_l;
      left_m.name = sp.name_l;
      for (size_t i = 0; i < nv; ++i) {
        left_m.positions[i * 3u + 0u] = 2.0f * head_ctr.x - right_m.positions[i * 3u + 0u];
      }
      for (size_t t = 0; t + 2 < left_m.indices.size(); t += 3u) {
        std::swap(left_m.indices[t + 1u], left_m.indices[t + 2u]);
      }
      compute_normals_and_ao(left_m, 238u);
      out.push_back(std::move(left_m));
    }
    out.push_back(std::move(right_m));
  }

  return out;
}

}  // namespace bs::anatomy
