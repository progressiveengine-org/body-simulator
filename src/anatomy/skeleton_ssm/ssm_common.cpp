// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared SSM internals: BSSM0001 payload readers, header JSON parsing, normal/anchoring
 * helpers, anatomical part-name predicates, rigid transforms, and CT part bounds.
 */
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_ssm/ssm_common.h"

namespace bs::anatomy {

namespace ssm_detail {

// ---------------------------------------------------------------------------------------------
// Binary little-endian scalar readers.
// ---------------------------------------------------------------------------------------------
float read_f32(const uint8_t* p) {
  float v = 0.0f;
  std::memcpy(&v, p, sizeof(float));
  return v;
}
uint32_t read_u32(const uint8_t* p) {
  uint32_t v = 0u;
  std::memcpy(&v, p, sizeof(uint32_t));
  return v;
}
int16_t read_i16(const uint8_t* p) {
  int16_t v = 0;
  std::memcpy(&v, p, sizeof(int16_t));
  return v;
}

int8_t normal_bucket_6(float nx, float ny, float nz) noexcept {
  const float ax = std::fabs(nx), ay = std::fabs(ny), az = std::fabs(nz);
  if (ax >= ay && ax >= az) return (nx >= 0.0f) ? 0 : 1;
  if (ay >= ax && ay >= az) return (ny >= 0.0f) ? 2 : 3;
  return (nz >= 0.0f) ? 4 : 5;
}

// ---------------------------------------------------------------------------------------------
// BSSM0001 header JSON field extraction.
// ---------------------------------------------------------------------------------------------
double extract_json_number(const std::string& json, const std::string& key, double fallback) {
  const std::string pat = "\"" + key + "\":";
  const size_t pos = json.find(pat);
  if (pos == std::string::npos) return fallback;
  const char* start = json.c_str() + pos + pat.size();
  char* end = nullptr;
  const double v = std::strtod(start, &end);
  return (end != start) ? v : fallback;
}

std::string extract_json_string(const std::string& obj, const std::string& key) {
  const std::string pat = "\"" + key + "\":\"";
  const size_t pos = obj.find(pat);
  if (pos == std::string::npos) return {};
  const size_t s = pos + pat.size();
  const size_t e = obj.find('"', s);
  return (e == std::string::npos) ? std::string{} : obj.substr(s, e - s);
}

std::array<float, 3> extract_json_vec3(const std::string& obj, const std::string& key) {
  std::array<float, 3> out{0.0f, 0.0f, 0.0f};
  const std::string pat = "\"" + key + "\":[";
  const size_t pos = obj.find(pat);
  if (pos == std::string::npos) return out;
  const char* cur = obj.c_str() + pos + pat.size();
  for (int i = 0; i < 3; ++i) {
    char* end = nullptr;
    out[i] = static_cast<float>(std::strtod(cur, &end));
    if (end == cur) break;
    cur = (*end == ',') ? (end + 1) : end;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Vertex-grid helpers shared by the LOD decimator and the per-bone morph passes.
// ---------------------------------------------------------------------------------------------
void recompute_smooth_normals(ProceduralBoneMesh& mesh) {
  const size_t nv = mesh.positions.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  const size_t nt = mesh.indices.size() / 3u;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u + 0u];
    const uint32_t i1 = mesh.indices[t * 3u + 1u];
    const uint32_t i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const float ax = mesh.positions[i0 * 3u], ay = mesh.positions[i0 * 3u + 1u], az = mesh.positions[i0 * 3u + 2u];
    const float e1x = mesh.positions[i1 * 3u] - ax, e1y = mesh.positions[i1 * 3u + 1u] - ay, e1z = mesh.positions[i1 * 3u + 2u] - az;
    const float e2x = mesh.positions[i2 * 3u] - ax, e2y = mesh.positions[i2 * 3u + 1u] - ay, e2z = mesh.positions[i2 * 3u + 2u] - az;
    const float nx = e1y * e2z - e1z * e2y;
    const float ny = e1z * e2x - e1x * e2z;
    const float nz = e1x * e2y - e1y * e2x;
    for (uint32_t idx : {i0, i1, i2}) {
      mesh.normals[idx * 3u + 0u] += nx;
      mesh.normals[idx * 3u + 1u] += ny;
      mesh.normals[idx * 3u + 2u] += nz;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const float nx = mesh.normals[i * 3u + 0u];
    const float ny = mesh.normals[i * 3u + 1u];
    const float nz = mesh.normals[i * 3u + 2u];
    const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1e-10f) {
      const float inv = 1.0f / l;
      mesh.normals[i * 3u + 0u] = nx * inv;
      mesh.normals[i * 3u + 1u] = ny * inv;
      mesh.normals[i * 3u + 2u] = nz * inv;
    } else {
      mesh.normals[i * 3u + 1u] = 1.0f;
    }
  }
}

void center_skeleton_at_origin(ProceduralSkeleton& skel) {
  float min_x = 1e9f, min_y = 1e9f, min_z = 1e9f;
  float max_x = -1e9f, max_y = -1e9f, max_z = -1e9f;
  bool any = false;
  for (const auto& p : skel.parts) {
    for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
      min_x = std::min(min_x, p.positions[i]);     max_x = std::max(max_x, p.positions[i]);
      min_y = std::min(min_y, p.positions[i + 1]); max_y = std::max(max_y, p.positions[i + 1]);
      min_z = std::min(min_z, p.positions[i + 2]); max_z = std::max(max_z, p.positions[i + 2]);
      any = true;
    }
  }
  if (!any) return;
  const float cx = 0.5f * (min_x + max_x);
  const float cy = 0.5f * (min_y + max_y);
  const float cz = 0.5f * (min_z + max_z);
  for (auto& p : skel.parts) {
    for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
      p.positions[i] -= cx;
      p.positions[i + 1] -= cy;
      p.positions[i + 2] -= cz;
    }
  }
}

/// Anchors FullSkeleton206 strictly to the physical standing floor (min_y == 0.000 m) and
/// bilateral pelvis midline (X = 0, Z = 0) so sex & age morphing NEVER levitate the feet!
void floor_ground_skeleton(ProceduralSkeleton& skel) {
  float min_y = 1e9f;
  double pelv_sx = 0.0, pelv_sz = 0.0;
  size_t pelv_n = 0u;
  float min_x = 1e9f, max_x = -1e9f, min_z = 1e9f, max_z = -1e9f;
  bool any = false;
  for (const auto& p : skel.parts) {
    const bool is_pelv = (p.name == "Pelvis_L" || p.name == "Pelvis_R");
    for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
      const float x = p.positions[i], y = p.positions[i + 1], z = p.positions[i + 2];
      min_x = std::min(min_x, x); max_x = std::max(max_x, x);
      min_y = std::min(min_y, y);
      min_z = std::min(min_z, z); max_z = std::max(max_z, z);
      if (is_pelv) { pelv_sx += x; pelv_sz += z; ++pelv_n; }
      any = true;
    }
  }
  if (!any) return;
  const float cx = (pelv_n > 0u) ? static_cast<float>(pelv_sx / static_cast<double>(pelv_n)) : 0.5f * (min_x + max_x);
  const float cz = (pelv_n > 0u) ? static_cast<float>(pelv_sz / static_cast<double>(pelv_n)) : 0.5f * (min_z + max_z);
  for (auto& p : skel.parts) {
    for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
      p.positions[i] -= cx;
      p.positions[i + 1] -= min_y;
      p.positions[i + 2] -= cz;
    }
  }
  skel.landmarks.standing_floor_y = 0.0f;
}

// ---------------------------------------------------------------------------------------------
// Anatomical part-name predicates.
// ---------------------------------------------------------------------------------------------
bool starts_with(const std::string& s, const char* prefix) {
  return s.rfind(prefix, 0) == 0;
}

bool ends_with_cstr(const std::string& n, const char* suf) {
  const size_t sl = std::char_traits<char>::length(suf);
  return n.size() >= sl && n.compare(n.size() - sl, sl, suf) == 0;
}

bool is_foot_part_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Cal_") || starts_with(n, "Tal_") || starts_with(n, "Nav_") ||
         starts_with(n, "Cub_") || starts_with(n, "MedCun_") || starts_with(n, "InterCun_") ||
         starts_with(n, "LatCun_") || starts_with(n, "Foot");
}

bool is_below_knee_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Tibia_") || starts_with(n, "Fibula_") || is_foot_part_side(n, suf);
}

bool is_leg_part_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Femur_") || starts_with(n, "Patella_") || is_below_knee_side(n, suf);
}

bool is_hand_part_side(const std::string& n, const char* suf) {
  return ends_with_cstr(n, suf) && starts_with(n, "Hand");
}

bool is_forearm_and_hand_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Radius_") || starts_with(n, "Ulna_") || starts_with(n, "Hand");
}

bool is_arm_part_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Humerus_") || is_forearm_and_hand_side(n, suf);
}

bool is_shoulder_and_arm_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Clavicula_") || starts_with(n, "Scapula_") || is_arm_part_side(n, suf);
}

bool is_lower_body_part(const std::string& n) {
  return n == "Pelvis_L" || n == "Pelvis_R" || n == "Sacrum" ||
         is_leg_part_side(n, "_L") || is_leg_part_side(n, "_R");
}

// ---------------------------------------------------------------------------------------------
// Rigid transform composition and rigid mesh application.
// ---------------------------------------------------------------------------------------------
RigidXform compose_rigid(const RigidXform& a, const RigidXform& b) noexcept {
  RigidXform o{};
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      o.r[row * 3 + col] = a.r[row * 3 + 0] * b.r[0 * 3 + col] +
                           a.r[row * 3 + 1] * b.r[1 * 3 + col] +
                           a.r[row * 3 + 2] * b.r[2 * 3 + col];
    }
    o.t[row] = a.r[row * 3 + 0] * b.t[0] +
               a.r[row * 3 + 1] * b.t[1] +
               a.r[row * 3 + 2] * b.t[2] + a.t[row];
  }
  return o;
}

RigidXform make_rot_x_pivot(float rad, float py, float pz) noexcept {
  const float c = std::cos(rad), s = std::sin(rad);
  // Forward flexion (+rad tilts +Y toward +Z, matching existing sagittal convention: y' = y*c - z*s, z' = y*s + z*c)
  RigidXform xf{};
  xf.r[4] = c;  xf.r[5] = -s;
  xf.r[7] = s;  xf.r[8] =  c;
  xf.t[1] = py - (py * c - pz * s);
  xf.t[2] = pz - (py * s + pz * c);
  return xf;
}

void apply_rigid_to_mesh(ProceduralBoneMesh& p, const RigidXform& xf) {
  for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
    const auto q = xf.apply_pt(p.positions[i], p.positions[i + 1u], p.positions[i + 2u]);
    p.positions[i] = q[0]; p.positions[i + 1u] = q[1]; p.positions[i + 2u] = q[2];
  }
  for (size_t i = 0; i + 2 < p.normals.size(); i += 3u) {
    const auto n = xf.apply_dir(p.normals[i], p.normals[i + 1u], p.normals[i + 2u]);
    p.normals[i] = n[0]; p.normals[i + 1u] = n[1]; p.normals[i + 2u] = n[2];
  }
}

void translate_mesh(ProceduralBoneMesh& p, float dx, float dy, float dz) {
  for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
    p.positions[i]      += dx;
    p.positions[i + 1u] += dy;
    p.positions[i + 2u] += dz;
  }
}

void rotate_mesh_z(ProceduralBoneMesh& p, float cx, float cy, float c_ang, float s_ang) {
  for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
    const float dx = p.positions[i] - cx;
    const float dy = p.positions[i + 1u] - cy;
    p.positions[i]      = cx + dx * c_ang - dy * s_ang;
    p.positions[i + 1u] = cy + dx * s_ang + dy * c_ang;
  }
  for (size_t i = 0; i + 2 < p.normals.size(); i += 3u) {
    const float nx = p.normals[i], ny = p.normals[i + 1u];
    p.normals[i]      = nx * c_ang - ny * s_ang;
    p.normals[i + 1u] = nx * s_ang + ny * c_ang;
  }
}

void rotate_mesh_y(ProceduralBoneMesh& p, float cx, float cz, float c_ang, float s_ang) {
  for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
    const float dx = p.positions[i] - cx;
    const float dz = p.positions[i + 2u] - cz;
    p.positions[i]      = cx + dx * c_ang + dz * s_ang;
    p.positions[i + 2u] = cz - dx * s_ang + dz * c_ang;
  }
  for (size_t i = 0; i + 2 < p.normals.size(); i += 3u) {
    const float nx = p.normals[i], nz = p.normals[i + 2u];
    p.normals[i]      = nx * c_ang + nz * s_ang;
    p.normals[i + 2u] = -nx * s_ang + nz * c_ang;
  }
}

// ---------------------------------------------------------------------------------------------
// Part bounds + robust quantile estimation.
// ---------------------------------------------------------------------------------------------
PartBounds compute_part_bounds(const ProceduralBoneMesh& p) {
  PartBounds out{};
  const size_t nv = p.positions.size() / 3u;
  if (nv == 0u) return out;
  double sx = 0.0, sy = 0.0, sz = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
    out.b[0] = std::min(out.b[0], x); out.b[3] = std::max(out.b[3], x);
    out.b[1] = std::min(out.b[1], y); out.b[4] = std::max(out.b[4], y);
    out.b[2] = std::min(out.b[2], z); out.b[5] = std::max(out.b[5], z);
    sx += x; sy += y; sz += z;
  }
  const double inv = 1.0 / static_cast<double>(nv);
  out.cx = static_cast<float>(sx * inv);
  out.cy = static_cast<float>(sy * inv);
  out.cz = static_cast<float>(sz * inv);
  out.valid = true;
  return out;
}

float quantile_of(std::vector<float>& vals, float q01) {
  if (vals.empty()) return 0.0f;
  std::sort(vals.begin(), vals.end());
  const size_t idx = static_cast<size_t>(std::clamp(q01, 0.0f, 1.0f) * static_cast<float>(vals.size() - 1u));
  return vals[idx];
}

}  // namespace ssm_detail

}  // namespace bs::anatomy
