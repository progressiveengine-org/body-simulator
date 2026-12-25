// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/nervous_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(dot3(a, a)); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a * (1.0f - t) + b * t; }

inline V3 catmull_rom(const V3& p0, const V3& p1, const V3& p2, const V3& p3, float t) noexcept {
  const float t2 = t * t;
  const float t3 = t2 * t;
  return (p1 * 2.0f + (p2 - p0) * t +
          (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
          (p0 * -1.0f + p1 * 3.0f - p2 * 3.0f + p3) * t3) * 0.5f;
}

struct PartBBox {
  size_t part_idx = 0u;
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  V3 ctr{};
  bool ok = false;
};

bool is_rigid_cortical_bone(const ProceduralBoneMesh& pt) {
  if (pt.name.rfind("Organ_", 0) == 0 || pt.name.rfind("Vascular_", 0) == 0 ||
      pt.name.rfind("Muscles_", 0) == 0 || pt.name.rfind("Body_", 0) == 0 ||
      pt.name.rfind("Ligaments_", 0) == 0 || pt.name.rfind("Nerves_", 0) == 0 ||
      pt.name.rfind("Lymph_", 0) == 0 || pt.name.rfind("Fascia_", 0) == 0 ||
      pt.name.rfind("Adipose_", 0) == 0 ||
      pt.name.rfind("DriveSim_", 0) == 0 || pt.name.rfind("Surgery_", 0) == 0) {
    return false;
  }
  return pt.material == BoneMaterialKind::CorticalBone ||
         pt.material == BoneMaterialKind::CostalCartilage ||
         pt.material == BoneMaterialKind::ArticularCartilage;
}

bool is_cranial_foramen_bone(const std::string& nm) {
  return nm == "Head" || nm == "SphenoidBone" || nm == "EthmoidBone" || nm == "VomerBone" ||
         nm == "Palatine_L" || nm == "Palatine_R" || nm == "Lacrimal_L" || nm == "Lacrimal_R" ||
         nm == "InferiorNasalConcha_L" || nm == "InferiorNasalConcha_R" ||
         nm.rfind("Malleus_", 0) == 0 || nm.rfind("Incus_", 0) == 0 || nm.rfind("Stapes_", 0) == 0;
}

struct BoneSpatialHash {
  static constexpr float kCell = 0.022f;
  struct Sample {
    V3 p;
    V3 n;
    bool cranial_vault = false;
  };
  std::vector<Sample> pts;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;

  static int64_t key_of(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix + 4096) << 30) |
           (static_cast<int64_t>(iy + 4096) << 15) |
           static_cast<int64_t>(iz + 4096);
  }

  void build(const ProceduralSkeleton& skel) {
    pts.clear();
    grid.clear();
    for (const auto& pt : skel.parts) {
      if (!is_rigid_cortical_bone(pt)) continue;
      const size_t nv = pt.positions.size() / 3u;
      if (nv == 0u) continue;
      const bool has_n = (pt.normals.size() == nv * 3u);
      const bool is_cv = is_cranial_foramen_bone(pt.name);
      const size_t stride = std::max<size_t>(1u, nv / 900u);
      for (size_t i = 0; i < nv; i += stride) {
        Sample s{};
        s.p = {pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        s.n = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                    : V3{0.0f, 1.0f, 0.0f};
        s.cranial_vault = is_cv;
        const uint32_t idx = static_cast<uint32_t>(pts.size());
        pts.push_back(s);
        const int ix = static_cast<int>(std::floor(s.p.x / kCell));
        const int iy = static_cast<int>(std::floor(s.p.y / kCell));
        const int iz = static_cast<int>(std::floor(s.p.z / kCell));
        grid[key_of(ix, iy, iz)].push_back(idx);
      }
    }
  }

  bool push_outside_bones(V3& p, float min_clear_m) const {
    const int cx = static_cast<int>(std::floor(p.x / kCell));
    const int cy = static_cast<int>(std::floor(p.y / kCell));
    const int cz = static_cast<int>(std::floor(p.z / kCell));
    const float r2 = (min_clear_m + 0.008f) * (min_clear_m + 0.008f);
    float best_d2 = r2;
    const Sample* best = nullptr;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = grid.find(key_of(cx + dx, cy + dy, cz + dz));
          if (it == grid.end()) continue;
          for (uint32_t idx : it->second) {
            const Sample& s = pts[idx];
            if (s.cranial_vault) continue;
            const V3 d = p - s.p;
            const float d2 = dot3(d, d);
            if (d2 < best_d2) {
              best_d2 = d2;
              best = &s;
            }
          }
        }
      }
    }
    if (!best) return false;
    const V3 rel = p - best->p;
    const float signed_d = dot3(rel, best->n);
    const float dist = std::sqrt(best_d2);
    if (signed_d < min_clear_m && dist < min_clear_m + 0.005f) {
      const float push = std::clamp(min_clear_m - signed_d, 0.0f, 0.011f);
      if (push > 1e-4f) {
        p = p + best->n * push;
        return true;
      }
    }
    return false;
  }
};

struct NerveMeshAccum {
  ProceduralBoneMesh mesh;

  void init(const char* fma, const char* nm, BoneMaterialKind mat, float hu) {
    mesh = ProceduralBoneMesh{};
    mesh.fma_id = fma;
    mesh.name = nm;
    mesh.material = mat;
    mesh.hounsfield_units = hu;
  }

  void append_submesh(
      const std::vector<V3>& pts,
      const std::vector<uint32_t>& tris,
      const std::vector<uint8_t>& ao_v,
      const std::vector<uint8_t>& ja_v,
      const std::vector<uint8_t>& jb_v,
      const std::vector<float>& wa_v) {
    const size_t nv = pts.size();
    if (nv < 3u || tris.size() < 3u) return;
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
    for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
      const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      nrm[a] = nrm[a] + cr;
      nrm[b] = nrm[b] + cr;
      nrm[c] = nrm[c] + cr;
    }
    mesh.positions.reserve(mesh.positions.size() + nv * 3u);
    mesh.normals.reserve(mesh.normals.size() + nv * 3u);
    mesh.vertex_ao.reserve(mesh.vertex_ao.size() + nv);
    mesh.vertex_material.reserve(mesh.vertex_material.size() + nv);
    mesh.vertex_joint_id.reserve(mesh.vertex_joint_id.size() + nv);
    mesh.vertex_joint_id_b.reserve(mesh.vertex_joint_id_b.size() + nv);
    mesh.vertex_joint_w_a.reserve(mesh.vertex_joint_w_a.size() + nv);
    const uint8_t mat_u8 = static_cast<uint8_t>(mesh.material);
    for (size_t i = 0; i < nv; ++i) {
      const V3 n = norm3(nrm[i]);
      mesh.positions.push_back(pts[i].x);
      mesh.positions.push_back(pts[i].y);
      mesh.positions.push_back(pts[i].z);
      mesh.normals.push_back(n.x);
      mesh.normals.push_back(n.y);
      mesh.normals.push_back(n.z);
      mesh.vertex_ao.push_back(i < ao_v.size() ? ao_v[i] : 230u);
      mesh.vertex_material.push_back(mat_u8);
      mesh.vertex_joint_id.push_back(i < ja_v.size() ? ja_v[i] : 0u);
      mesh.vertex_joint_id_b.push_back(i < jb_v.size() ? jb_v[i] : 0u);
      mesh.vertex_joint_w_a.push_back(i < wa_v.size() ? wa_v[i] : 1.0f);
    }
    mesh.indices.reserve(mesh.indices.size() + tris.size());
    for (uint32_t id : tris) mesh.indices.push_back(base + id);
  }
};

struct NerveCtrl {
  V3 p{};
  float r = 0.0014f;
  uint8_t j_a = 0u;
  uint8_t j_b = 0u;
  float w_a = 1.0f;
};

void append_nerve_tube(
    NerveMeshAccum& acc,
    const std::vector<NerveCtrl>& ctrl,
    int rings,
    int segs,
    bool enforce_bone_clear,
    const BoneSpatialHash* bh,
    size_t& push_counter,
    bool pin_start = true,
    bool pin_end = false,
    float oval_ratio = 1.0f) {
  if (ctrl.size() < 2u || rings < 2 || segs < 5) return;

  std::vector<V3> spine(static_cast<size_t>(rings));
  std::vector<float> rad(static_cast<size_t>(rings));
  std::vector<uint8_t> ja_r(static_cast<size_t>(rings));
  std::vector<uint8_t> jb_r(static_cast<size_t>(rings));
  std::vector<float> wa_r(static_cast<size_t>(rings));

  const int nc = static_cast<int>(ctrl.size());
  for (int ri = 0; ri < rings; ++ri) {
    const float u = static_cast<float>(ri) / static_cast<float>(rings - 1);
    const float s = u * static_cast<float>(nc - 1);
    const int i1 = std::clamp(static_cast<int>(std::floor(s)), 0, nc - 2);
    const float lt = std::clamp(s - static_cast<float>(i1), 0.0f, 1.0f);
    const int i0 = std::max(0, i1 - 1);
    const int i2 = std::min(nc - 1, i1 + 1);
    const int i3 = std::min(nc - 1, i1 + 2);
    V3 pt = catmull_rom(ctrl[static_cast<size_t>(i0)].p, ctrl[static_cast<size_t>(i1)].p,
                        ctrl[static_cast<size_t>(i2)].p, ctrl[static_cast<size_t>(i3)].p, lt);
    const float r = ctrl[static_cast<size_t>(i1)].r * (1.0f - lt) + ctrl[static_cast<size_t>(i2)].r * lt;
    if (enforce_bone_clear && bh) {
      const bool locked = (pin_start && ri == 0) || (pin_end && ri == rings - 1);
      if (!locked && bh->push_outside_bones(pt, r + 0.0018f)) {
        ++push_counter;
      }
    }
    spine[static_cast<size_t>(ri)] = pt;
    rad[static_cast<size_t>(ri)] = std::max(0.00028f, r);
    const auto& src = (lt < 0.5f) ? ctrl[static_cast<size_t>(i1)] : ctrl[static_cast<size_t>(i2)];
    ja_r[static_cast<size_t>(ri)] = src.j_a;
    jb_r[static_cast<size_t>(ri)] = src.j_b;
    wa_r[static_cast<size_t>(ri)] = src.w_a;
  }

  // Smooth C2 spine pass while pinning both junctions
  if (enforce_bone_clear && rings >= 5) {
    std::vector<V3> sm = spine;
    for (int ri = 1; ri + 1 < rings; ++ri) {
      sm[static_cast<size_t>(ri)] =
          spine[static_cast<size_t>(ri - 1)] * 0.20f +
          spine[static_cast<size_t>(ri)] * 0.60f +
          spine[static_cast<size_t>(ri + 1)] * 0.20f;
    }
    spine.swap(sm);
  }

  // Parallel-transport (Bishop) twist-free frame along nerve trunk
  std::vector<V3> pts;
  std::vector<uint8_t> ao_v, ja_v, jb_v;
  std::vector<float> wa_v;
  pts.reserve(static_cast<size_t>(rings * segs + 2));
  ao_v.reserve(static_cast<size_t>(rings * segs + 2));
  ja_v.reserve(static_cast<size_t>(rings * segs + 2));
  jb_v.reserve(static_cast<size_t>(rings * segs + 2));
  wa_v.reserve(static_cast<size_t>(rings * segs + 2));

  V3 t0 = norm3(spine[1] - spine[0]);
  V3 ref = (std::fabs(t0.y) < 0.9f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 b_n = norm3(cross3(t0, ref));
  V3 b_b = norm3(cross3(t0, b_n));

  for (int ri = 0; ri < rings; ++ri) {
    const V3 tang = (ri == 0)
                        ? norm3(spine[1] - spine[0])
                        : ((ri == rings - 1) ? norm3(spine[static_cast<size_t>(ri)] - spine[static_cast<size_t>(ri - 1)])
                                             : norm3(spine[static_cast<size_t>(ri + 1)] - spine[static_cast<size_t>(ri - 1)]));
    if (ri > 0) {
      V3 n_proj = b_n - tang * dot3(b_n, tang);
      if (len3(n_proj) < 1e-4f) {
        V3 alt = (std::fabs(tang.x) < 0.85f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f};
        n_proj = cross3(tang, alt);
      }
      b_n = norm3(n_proj);
      b_b = norm3(cross3(tang, b_n));
    }
    const float r = rad[static_cast<size_t>(ri)];
    const float r_major = r * oval_ratio;
    const float r_minor = r / std::sqrt(std::max(0.5f, oval_ratio));
    const float end_ao = (ri == 0 || ri == rings - 1) ? 0.88f : 1.0f;
    for (int si = 0; si < segs; ++si) {
      const float ang = (2.0f * kPi * static_cast<float>(si)) / static_cast<float>(segs);
      const float c = std::cos(ang), sn = std::sin(ang);
      // Subtle fascicular epineurial fluting (3-bundle cord relief!)
      const float flute = 1.0f + 0.035f * std::cos(3.0f * ang);
      pts.push_back(spine[static_cast<size_t>(ri)] +
                    (b_n * (c * r_major * flute) + b_b * (sn * r_minor * flute)));
      ao_v.push_back(static_cast<uint8_t>(std::clamp(236.0f * end_ao, 175.0f, 246.0f)));
      ja_v.push_back(ja_r[static_cast<size_t>(ri)]);
      jb_v.push_back(jb_r[static_cast<size_t>(ri)]);
      wa_v.push_back(wa_r[static_cast<size_t>(ri)]);
    }
  }

  const uint32_t cap0 = static_cast<uint32_t>(pts.size());
  pts.push_back(spine.front());
  ao_v.push_back(216u); ja_v.push_back(ja_r.front()); jb_v.push_back(jb_r.front()); wa_v.push_back(wa_r.front());
  const uint32_t cap1 = static_cast<uint32_t>(pts.size());
  pts.push_back(spine.back());
  ao_v.push_back(216u); ja_v.push_back(ja_r.back()); jb_v.push_back(jb_r.back()); wa_v.push_back(wa_r.back());

  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((rings - 1) * segs * 6 + segs * 6));
  for (int ri = 0; ri + 1 < rings; ++ri) {
    const uint32_t r0 = static_cast<uint32_t>(ri * segs);
    const uint32_t r1 = static_cast<uint32_t>((ri + 1) * segs);
    for (int si = 0; si < segs; ++si) {
      const uint32_t s0 = static_cast<uint32_t>(si);
      const uint32_t s1 = static_cast<uint32_t>((si + 1) % segs);
      tris.push_back(r0 + s0); tris.push_back(r1 + s0); tris.push_back(r1 + s1);
      tris.push_back(r0 + s0); tris.push_back(r1 + s1); tris.push_back(r0 + s1);
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((rings - 1) * segs);
  for (int si = 0; si < segs; ++si) {
    const uint32_t s0 = static_cast<uint32_t>(si);
    const uint32_t s1 = static_cast<uint32_t>((si + 1) % segs);
    tris.push_back(cap0); tris.push_back(s1); tris.push_back(s0);
    tris.push_back(cap1); tris.push_back(last_r + s0); tris.push_back(last_r + s1);
  }
  acc.append_submesh(pts, tris, ao_v, ja_v, jb_v, wa_v);
}

void append_ganglion_node(
    NerveMeshAccum& acc,
    const V3& center,
    const V3& axis_dir,
    float rx,
    float ry_axis,
    float rz,
    uint8_t j_a,
    uint8_t j_b,
    float w_a,
    int lat_segs = 7,
    int lon_segs = 10) {
  const V3 u = norm3(axis_dir);
  const V3 ref = (std::fabs(u.y) < 0.9f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 vx = norm3(cross3(u, ref));
  const V3 vz = norm3(cross3(u, vx));

  std::vector<V3> pts;
  std::vector<uint8_t> ao_v, ja_v, jb_v;
  std::vector<float> wa_v;
  pts.reserve(static_cast<size_t>((lat_segs + 1) * lon_segs));
  for (int il = 0; il <= lat_segs; ++il) {
    const float v = static_cast<float>(il) / static_cast<float>(lat_segs);
    const float phi = (v - 0.5f) * kPi;
    const float cp = std::cos(phi);
    const float sp = std::sin(phi);
    // Slightly fusiform spindle tapering at ganglion poles
    const float spindle = 1.0f - 0.10f * sp * sp;
    for (int io = 0; io < lon_segs; ++io) {
      const float th = (2.0f * kPi * static_cast<float>(io)) / static_cast<float>(lon_segs);
      const float lx = cp * std::cos(th) * rx * spindle;
      const float ly = sp * ry_axis;
      const float lz = cp * std::sin(th) * rz * spindle;
      pts.push_back(center + vx * lx + u * ly + vz * lz);
      ao_v.push_back(static_cast<uint8_t>(214 + static_cast<int>(24.0f * cp)));
      ja_v.push_back(j_a);
      jb_v.push_back(j_b);
      wa_v.push_back(w_a);
    }
  }

  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>(lat_segs * lon_segs * 6));
  for (int il = 0; il < lat_segs; ++il) {
    const uint32_t r0 = static_cast<uint32_t>(il * lon_segs);
    const uint32_t r1 = static_cast<uint32_t>((il + 1) * lon_segs);
    for (int io = 0; io < lon_segs; ++io) {
      const uint32_t s0 = static_cast<uint32_t>(io);
      const uint32_t s1 = static_cast<uint32_t>((io + 1) % lon_segs);
      tris.push_back(r0 + s0); tris.push_back(r1 + s0); tris.push_back(r1 + s1);
      tris.push_back(r0 + s0); tris.push_back(r1 + s1); tris.push_back(r0 + s1);
    }
  }
  acc.append_submesh(pts, tris, ao_v, ja_v, jb_v, wa_v);
}

std::unordered_map<std::string, PartBBox> index_all_parts(const ProceduralSkeleton& skel) {
  std::unordered_map<std::string, PartBBox> mp;
  mp.reserve(skel.parts.size() * 2u + 16u);
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    const size_t nv = pt.positions.size() / 3u;
    if (nv == 0u) continue;
    PartBBox bb{};
    bb.part_idx = pi;
    for (size_t i = 0; i < nv; ++i) {
      const float x = pt.positions[i * 3u], y = pt.positions[i * 3u + 1u], z = pt.positions[i * 3u + 2u];
      bb.bmin.x = std::min(bb.bmin.x, x); bb.bmax.x = std::max(bb.bmax.x, x);
      bb.bmin.y = std::min(bb.bmin.y, y); bb.bmax.y = std::max(bb.bmax.y, y);
      bb.bmin.z = std::min(bb.bmin.z, z); bb.bmax.z = std::max(bb.bmax.z, z);
    }
    bb.ctr = (bb.bmin + bb.bmax) * 0.5f;
    bb.ok = true;
    mp[pt.name] = bb;
  }
  return mp;
}

bool snap_to_part_vertex(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& part_name,
    const V3& query,
    float max_snap_m,
    V3& out_pt) {
  const auto it = pm.find(part_name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  float best_d2 = max_snap_m * max_snap_m;
  bool hit = false;
  for (size_t i = 0; i < nv; ++i) {
    const V3 v{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
    const V3 d = v - query;
    const float d2 = dot3(d, d);
    if (d2 < best_d2) {
      best_d2 = d2;
      out_pt = v;
      hit = true;
    }
  }
  return hit;
}

bool part_min_z_near_x(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& part_name,
    float x_ref,
    float half_dx,
    float& out_min_z) {
  const auto it = pm.find(part_name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  float min_z = 1e9f;
  bool hit = false;
  for (size_t i = 0; i < nv; ++i) {
    const float vx = pt.positions[i * 3u];
    const float vz = pt.positions[i * 3u + 2u];
    if (std::fabs(vx - x_ref) <= half_dx) {
      if (vz < min_z) min_z = vz;
      hit = true;
    }
  }
  if (hit) out_min_z = min_z;
  return hit;
}

float min_dist_between_parts_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b) {
  const size_t na = a.positions.size() / 3u;
  const size_t nb = b.positions.size() / 3u;
  if (na == 0u || nb == 0u) return 999.0f;
  const size_t sa = std::max<size_t>(1u, na / 2200u);
  const size_t sb = std::max<size_t>(1u, nb / 2200u);
  float best2 = 1e9f;
  for (size_t i = 0; i < na; i += sa) {
    const float ax = a.positions[i * 3u], ay = a.positions[i * 3u + 1u], az = a.positions[i * 3u + 2u];
    for (size_t j = 0; j < nb; j += sb) {
      const float dx = ax - b.positions[j * 3u];
      const float dy = ay - b.positions[j * 3u + 1u];
      const float dz = az - b.positions[j * 3u + 2u];
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
  }
  return std::sqrt(best2) * 1000.0f;
}

}  // namespace

NervousBuildResult attach_nervous_system_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const NervousBuildOptions& opt) {
  NervousBuildResult res{};
  res.physio = physiology::evaluate_pns_electrophysiology(genome, opt.pns);

  const bool mode_full = (opt.view_mode == NervousViewMode::FullBody);
  const bool do_cn     = opt.include_cranial_nerves &&
                         (mode_full || opt.view_mode == NervousViewMode::CranialHeadNeck ||
                          opt.view_mode == NervousViewMode::AutonomicThorax);
  const bool do_brach  = opt.include_cervical_brachial &&
                         (mode_full || opt.view_mode == NervousViewMode::BrachialUpperLimb ||
                          opt.view_mode == NervousViewMode::CranialHeadNeck ||
                          opt.view_mode == NervousViewMode::AutonomicThorax);
  const bool do_upper_arm = opt.include_cervical_brachial &&
                            (mode_full || opt.view_mode == NervousViewMode::BrachialUpperLimb);
  const bool do_thor   = opt.include_thoracic_intercostals &&
                         (mode_full || opt.view_mode == NervousViewMode::AutonomicThorax);
  const bool do_auto   = opt.include_autonomic_sympathetic &&
                         (mode_full || opt.view_mode == NervousViewMode::AutonomicThorax ||
                          opt.view_mode == NervousViewMode::CranialHeadNeck);
  const bool do_ls     = opt.include_lumbosacral_pelvic &&
                         (mode_full || opt.view_mode == NervousViewMode::LumbosacralLimb);
  const bool do_gang   = opt.include_ganglia;

  const auto pm = index_all_parts(skel);
  const auto rig = extract_ct_skeleton_rig(skel);
  const float h_sc = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15)) / 1.74f;
  const float sex_r = (genome.sex == BiologicalSex::Male) ? 1.05f : 1.00f;
  const float r_sc = std::sqrt(h_sc) * sex_r;

  BoneSpatialHash bh;
  if (opt.enforce_bone_clearance) {
    bh.build(skel);
  }
  const BoneSpatialHash* bh_ptr = opt.enforce_bone_clearance ? &bh : nullptr;

  auto get_bb = [&](const std::string& nm) -> const PartBBox* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  };
  auto vert_canal = [&](const std::string& nm, V3 fb) -> V3 {
    const PartBBox* b = get_bb(nm);
    return b ? V3{b->ctr.x, b->ctr.y, b->ctr.z - 0.004f * h_sc} : fb;
  };
  auto vert_ant = [&](const std::string& nm, V3 fb) -> V3 {
    const PartBBox* b = get_bb(nm);
    return b ? V3{b->ctr.x, b->ctr.y, b->bmax.z + 0.004f * h_sc} : fb;
  };
  auto hug_surface = [&](const std::string& part_nm, const V3& ref_c, const V3& q, float extra_m) -> V3 {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, part_nm, q, 0.045f * h_sc, sn)) {
      const V3 out_d = norm3(sn - ref_c);
      return sn + out_d * (extra_m * h_sc);
    }
    return q;
  };

  // Rigid joint IDs for smooth 2-bone LBS skinning
  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
  const uint8_t j_cv = static_cast<uint8_t>(RigJointId::Cervical);
  const uint8_t j_cr = static_cast<uint8_t>(RigJointId::Cranium);

  // Live axial vertebral canal & anterior body landmarks (C1..S5 + Coccyx)
  const std::array<const char*, 12> t_names{"T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12"};
  const std::array<const char*, 5> l_names{"L1", "L2", "L3", "L4", "L5"};

  const V3 c1 = vert_canal("C1", {0.0f, 0.560f * h_sc, -0.024f * h_sc});
  const V3 c3 = vert_canal("C3", {0.0f, 0.525f * h_sc, -0.022f * h_sc});
  const V3 c5 = vert_canal("C5", {0.0f, 0.492f * h_sc, -0.024f * h_sc});
  const V3 c6 = vert_canal("C6", {0.0f, 0.474f * h_sc, -0.026f * h_sc});
  const V3 c7 = vert_canal("C7", {0.0f, 0.456f * h_sc, -0.028f * h_sc});
  const V3 t1 = vert_canal("T1", {0.0f, 0.435f * h_sc, -0.028f * h_sc});
  const V3 t4 = vert_canal("T4", {0.0f, 0.365f * h_sc, -0.042f * h_sc});
  const V3 t8 = vert_canal("T8", {0.0f, 0.265f * h_sc, -0.046f * h_sc});
  const V3 t12 = vert_canal("T12", {0.0f, 0.162f * h_sc, -0.032f * h_sc});
  const V3 l1 = vert_canal("L1", {0.0f, 0.132f * h_sc, -0.024f * h_sc});
  const V3 l2 = vert_canal("L2", {0.0f, 0.100f * h_sc, -0.018f * h_sc});
  const V3 l4 = vert_canal("L4", {0.0f, 0.042f * h_sc, -0.016f * h_sc});
  const V3 l5 = vert_canal("L5", {0.0f, 0.012f * h_sc, -0.022f * h_sc});

  const V3 t1_ant = vert_ant("T1", t1 + V3{0.0f, 0.0f, 0.016f * h_sc});
  const V3 t4_ant = vert_ant("T4", t4 + V3{0.0f, 0.0f, 0.020f * h_sc});
  const V3 t8_ant = vert_ant("T8", t8 + V3{0.0f, 0.0f, 0.022f * h_sc});
  const V3 t12_ant = vert_ant("T12", t12 + V3{0.0f, 0.0f, 0.022f * h_sc});
  const V3 l2_ant = vert_ant("L2", l2 + V3{0.0f, 0.0f, 0.024f * h_sc});
  const V3 l4_ant = vert_ant("L4", l4 + V3{0.0f, 0.0f, 0.024f * h_sc});

  const PartBBox* bb_stern = get_bb("Sternum");
  const PartBBox* bb_sac   = get_bb("Sacrum");
  const PartBBox* bb_coc   = get_bb("CoccyxCo1ToCo4");
  const PartBBox* bb_sym   = get_bb("PubicSymphysisFibrocartilage");
  const PartBBox* bb_head  = get_bb("Head");
  const PartBBox* bb_jaw   = get_bb("Jaw");

  const V3 stern_top = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmax.y, bb_stern->bmin.z}
                                : V3{0.0f, 0.410f * h_sc, 0.068f * h_sc};
  const V3 stern_bot = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmin.y, bb_stern->bmin.z}
                                : V3{0.0f, 0.255f * h_sc, 0.088f * h_sc};
  const float max_retrostern_z = stern_top.z - 0.011f * h_sc;
  const V3 head_c = bb_head ? bb_head->ctr : V3{0.0f, 0.655f * h_sc, 0.010f * h_sc};
  const V3 jaw_c  = bb_jaw  ? bb_jaw->ctr  : (head_c + V3{0.0f, -0.072f * h_sc, 0.044f * h_sc});
  const V3 sac_c  = bb_sac  ? bb_sac->ctr  : V3{0.0f, -0.038f * h_sc, -0.052f * h_sc};
  const V3 coc_c  = bb_coc  ? bb_coc->ctr  : (sac_c + V3{0.0f, -0.065f * h_sc, -0.008f * h_sc});
  const V3 sym_c  = bb_sym  ? bb_sym->ctr  : V3{0.0f, -0.058f * h_sc, 0.064f * h_sc};

  // Live brainstem & aortic-arch anchors when Phase 4 organs are attached!
  V3 bs_midbrain = head_c + V3{0.0f, -0.012f * h_sc, -0.004f * h_sc};
  V3 bs_pons     = head_c + V3{0.0f, -0.030f * h_sc, -0.010f * h_sc};
  V3 bs_medulla  = head_c + V3{0.0f, -0.054f * h_sc, -0.018f * h_sc};
  {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, "Organ_CerebellumBrainstem", bs_pons, 0.045f * h_sc, sn)) {
      bs_pons = lerp3(bs_pons, sn, 0.78f);
      res.bridged_live_brainstem = true;
    }
    if (snap_to_part_vertex(skel, pm, "Organ_CerebellumBrainstem", bs_medulla, 0.045f * h_sc, sn)) {
      bs_medulla = sn;
      res.bridged_live_brainstem = true;
    }
    if (snap_to_part_vertex(skel, pm, "Organ_SpinalCord", t4, 0.040f * h_sc, sn)) {
      res.bridged_live_spinal_cord = true;
    }
  }

  V3 ao_arch_under = lerp3(t4_ant, stern_top, 0.34f) + V3{+0.018f * h_sc, -0.022f * h_sc, -0.012f * h_sc};
  {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", ao_arch_under, 0.045f * h_sc, sn)) {
      ao_arch_under = sn + V3{0.0f, -0.008f * h_sc, -0.004f * h_sc};
    }
  }

  // 5 individually pickable Phase 5B nervous-system layer meshes (all prefixed `Nerves_` for WebGL2 toggle!)
  NerveMeshAccum acc_cn, acc_brach, acc_thor, acc_ls, acc_gang;
  acc_cn.init("FMA50860",    "Nerves_CranialCN1To12",         BoneMaterialKind::PeripheralNerve,   32.0f);
  acc_brach.init("FMA5906",  "Nerves_CervicalBrachialPlexus", BoneMaterialKind::PeripheralNerve,   32.0f);
  acc_thor.init("FMA6258",   "Nerves_ThoracicAutonomic",      BoneMaterialKind::PeripheralNerve,   32.0f);
  acc_ls.init("FMA5908",     "Nerves_LumbosacralPelvic",      BoneMaterialKind::PeripheralNerve,   32.0f);
  acc_gang.init("FMA5884",   "Nerves_AutonomicGanglia",       BoneMaterialKind::AutonomicGanglion, 35.0f);

  auto emit_cn = [&](const std::vector<NerveCtrl>& c, int rings, int segs, bool bone_clr = true, bool p0 = true, bool p1 = false) {
    append_nerve_tube(acc_cn, c, rings, segs, bone_clr, bh_ptr, res.bone_clearance_pushes, p0, p1);
    ++res.cranial_nerve_trunks;
  };
  auto emit_brach = [&](const std::vector<NerveCtrl>& c, int rings, int segs, bool bone_clr = true, bool p0 = true, bool p1 = false) {
    append_nerve_tube(acc_brach, c, rings, segs, bone_clr, bh_ptr, res.bone_clearance_pushes, p0, p1);
    ++res.spinal_plexus_trunks;
  };
  auto emit_thor = [&](const std::vector<NerveCtrl>& c, int rings, int segs, bool bone_clr = true, bool p0 = true, bool p1 = false) {
    append_nerve_tube(acc_thor, c, rings, segs, bone_clr, bh_ptr, res.bone_clearance_pushes, p0, p1);
    ++res.autonomic_trunks;
  };
  auto emit_ls = [&](const std::vector<NerveCtrl>& c, int rings, int segs, bool bone_clr = true, bool p0 = true, bool p1 = false, float oval = 1.0f) {
    append_nerve_tube(acc_ls, c, rings, segs, bone_clr, bh_ptr, res.bone_clearance_pushes, p0, p1, oval);
    ++res.spinal_plexus_trunks;
  };
  auto emit_gang = [&](const V3& ctr, const V3& axis, float rx, float ry, float rz, uint8_t ja, uint8_t jb, float wa) {
    if (!do_gang) return;
    append_ganglion_node(acc_gang, ctr, axis, rx, ry, rz, ja, jb, wa);
    ++res.ganglia_nodes_built;
  };

  // Precompute bilateral Rib 1 / retroclavicular thoracic outlet hubs shared by Phrenic, Vagus RLN & Brachial Plexus!
  std::array<V3, 2> rib1_nerve_hub{};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const PartBBox* bb_r1 = get_bb(std::string("Rib1") + suf);
    V3 h1 = bb_r1
        ? V3{s * (std::max(std::fabs(bb_r1->bmin.x), std::fabs(bb_r1->bmax.x)) * 0.74f),
             bb_r1->bmax.y + 0.015f * h_sc,
             bb_r1->ctr.z - 0.005f * h_sc}
        : (t1 + V3{s * 0.070f * h_sc, 0.014f * h_sc, 0.004f * h_sc});
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, std::string("Clavicula") + suf, h1.x, 0.022f * h_sc, cz)) {
      h1.z = std::min(h1.z, cz - 0.014f * h_sc);  // Strictly posterior to clavicle & Subclavian A/V!
    }
    rib1_nerve_hub[static_cast<size_t>(si)] = h1;
  }

  // Precompute paired Celiac Ganglia & Superior Mesenteric / Hypogastric hubs shared by Vagus CN X & Sympathetic Splanchnics!
  const V3 celiac_l = t12_ant + V3{+0.016f * h_sc, -0.010f * h_sc, 0.016f * h_sc};
  const V3 celiac_r = t12_ant + V3{-0.016f * h_sc, -0.010f * h_sc, 0.016f * h_sc};
  const V3 smg_hub  = l1 + V3{0.002f * h_sc, -0.006f * h_sc, 0.038f * h_sc};
  const V3 img_hub  = lerp3(l2_ant, l4_ant, 0.56f) + V3{0.004f * h_sc, 0.0f, 0.014f * h_sc};
  const V3 shyp_hub = l5 + V3{0.0f, 0.002f * h_sc, 0.028f * h_sc};

  // ============================================================================================
  // 1. ALL 12 BILATERAL CRANIAL NERVE PAIRS (CN I - CN XII), TRIGEMINAL V1/V2/V3,
  //    FACIAL CN VII 5-BRANCH PES ANSERINUS & COMPLETE VAGUS CN X (+ ASYMMETRIC RLN!)
  // ============================================================================================
  if (do_cn) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right

      // CN I: Olfactory Tract & Bulb resting cleanly over ethmoid cribriform plate!
      const V3 olf_tr = head_c + V3{s * 0.006f * h_sc, -0.008f * h_sc, 0.024f * h_sc};
      const V3 olf_bl = head_c + V3{s * 0.005f * h_sc, -0.009f * h_sc, 0.056f * h_sc};
      emit_cn({{olf_tr, 0.0010f * r_sc, j_cr, j_cr, 1.0f},
               {olf_bl, 0.0016f * r_sc, j_cr, j_cr, 1.0f}}, 8, 6, false);

      // CN II: Optic Chiasm -> Optic Nerve through Optic Canal to posterior ocular globe!
      const V3 opt_ch = head_c + V3{s * 0.005f * h_sc, -0.018f * h_sc, 0.018f * h_sc};
      const V3 opt_gl = head_c + V3{s * 0.030f * h_sc, -0.016f * h_sc, 0.058f * h_sc};
      emit_cn({{opt_ch, 0.0018f * r_sc, j_cr, j_cr, 1.0f},
               {lerp3(opt_ch, opt_gl, 0.5f), 0.0018f * r_sc, j_cr, j_cr, 1.0f},
               {opt_gl, 0.0019f * r_sc, j_cr, j_cr, 1.0f}}, 9, 7, false);

      // CN III (Oculomotor), CN IV (Trochlear), CN VI (Abducens) -> Superior Orbital Fissure!
      const V3 sof_p = head_c + V3{s * 0.024f * h_sc, -0.018f * h_sc, 0.044f * h_sc};
      emit_cn({{bs_midbrain + V3{s * 0.005f * h_sc, -0.004f * h_sc, 0.008f * h_sc}, 0.0011f * r_sc, j_cr, j_cr, 1.0f},
               {head_c + V3{s * 0.014f * h_sc, -0.018f * h_sc, 0.022f * h_sc}, 0.0010f * r_sc, j_cr, j_cr, 1.0f},
               {sof_p + V3{0.0f, 0.004f * h_sc, 0.008f * h_sc}, 0.0009f * r_sc, j_cr, j_cr, 1.0f}}, 9, 6, false);
      emit_cn({{bs_midbrain + V3{s * 0.008f * h_sc, -0.002f * h_sc, -0.008f * h_sc}, 0.00055f * r_sc, j_cr, j_cr, 1.0f},
               {head_c + V3{s * 0.018f * h_sc, -0.014f * h_sc, 0.016f * h_sc}, 0.00050f * r_sc, j_cr, j_cr, 1.0f},
               {sof_p + V3{0.0f, 0.007f * h_sc, 0.006f * h_sc}, 0.00048f * r_sc, j_cr, j_cr, 1.0f}}, 9, 5, false);
      emit_cn({{bs_pons + V3{s * 0.005f * h_sc, -0.010f * h_sc, 0.010f * h_sc}, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
               {head_c + V3{s * 0.015f * h_sc, -0.024f * h_sc, 0.016f * h_sc}, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
               {sof_p + V3{s * 0.004f * h_sc, -0.002f * h_sc, 0.008f * h_sc}, 0.00062f * r_sc, j_cr, j_cr, 1.0f}}, 9, 5, false);

      // CN V: Trigeminal Nerve Root -> Semilunar (Gasserian) Ganglion in Meckel's Cave -> V1, V2, V3!
      const V3 cn5_root = bs_pons + V3{s * 0.014f * h_sc, 0.002f * h_sc, 0.006f * h_sc};
      const V3 cn5_gang = head_c + V3{s * 0.022f * h_sc, -0.028f * h_sc, 0.008f * h_sc};
      emit_cn({{cn5_root, 0.0021f * r_sc, j_cr, j_cr, 1.0f},
               {cn5_gang, 0.0024f * r_sc, j_cr, j_cr, 1.0f}}, 7, 7, false);
      emit_gang(cn5_gang, V3{0.0f, 0.2f, 1.0f}, 0.0046f * r_sc, 0.0062f * r_sc, 0.0032f * r_sc, j_cr, j_cr, 1.0f);

      // V1 Ophthalmic -> Superior Orbital Fissure -> Supraorbital Nerve hugging forehead!
      const V3 v1_so = hug_surface("Head", head_c, head_c + V3{s * 0.025f * h_sc, 0.006f * h_sc, 0.082f * h_sc}, 0.0026f);
      const V3 v1_md = hug_surface("Head", head_c, head_c + V3{s * 0.026f * h_sc, 0.032f * h_sc, 0.078f * h_sc}, 0.0025f);
      const V3 v1_fr = hug_surface("Head", head_c, head_c + V3{s * 0.026f * h_sc, 0.056f * h_sc, 0.068f * h_sc}, 0.0024f);
      emit_cn({{cn5_gang, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
               {head_c + V3{s * 0.022f * h_sc, -0.012f * h_sc, 0.044f * h_sc}, 0.0011f * r_sc, j_cr, j_cr, 1.0f},
               {v1_so, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
               {v1_md, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
               {v1_fr, 0.00064f * r_sc, j_cr, j_cr, 1.0f}}, 16, 6, false, true, true);

      // V2 Maxillary -> Foramen Rotundum -> Infraorbital Nerve hugging maxilla onto cheek & upper lip!
      const V3 v2_io = hug_surface("Head", head_c, head_c + V3{s * 0.030f * h_sc, -0.034f * h_sc, 0.076f * h_sc}, 0.0030f);
      const V3 v2_md = hug_surface("Head", head_c, head_c + V3{s * 0.026f * h_sc, -0.046f * h_sc, 0.079f * h_sc}, 0.0028f);
      const V3 v2_lp = hug_surface("Head", head_c, head_c + V3{s * 0.019f * h_sc, -0.056f * h_sc, 0.081f * h_sc}, 0.0025f);
      emit_cn({{cn5_gang, 0.0015f * r_sc, j_cr, j_cr, 1.0f},
               {head_c + V3{s * 0.025f * h_sc, -0.032f * h_sc, 0.036f * h_sc}, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
               {v2_io, 0.00105f * r_sc, j_cr, j_cr, 1.0f},
               {v2_md, 0.00088f * r_sc, j_cr, j_cr, 1.0f},
               {v2_lp, 0.00068f * r_sc, j_cr, j_cr, 1.0f}}, 14, 6, false, true, true);

      // V3 Mandibular -> Foramen Ovale -> Inferior Alveolar / Mental Nerve & Lingual Nerve!
      const V3 v3_ov  = head_c + V3{s * 0.028f * h_sc, -0.044f * h_sc, 0.006f * h_sc};
      const V3 v3_ram = jaw_c + V3{s * 0.040f * h_sc, 0.002f * h_sc, -0.006f * h_sc};
      const V3 v3_mnt = hug_surface("Jaw", jaw_c, jaw_c + V3{s * 0.022f * h_sc, -0.022f * h_sc, 0.042f * h_sc}, 0.0026f);
      emit_cn({{cn5_gang, 0.0018f * r_sc, j_cr, j_cr, 1.0f},
               {v3_ov, 0.0016f * r_sc, j_cr, j_cr, 1.0f},
               {v3_ram, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
               {v3_mnt, 0.00085f * r_sc, j_cr, j_cr, 1.0f}}, 14, 6, false, true, true);
      // Lingual branch (V3) curving medially to anterior 2/3 of tongue
      emit_cn({{v3_ov, 0.0011f * r_sc, j_cr, j_cr, 1.0f},
               {jaw_c + V3{s * 0.022f * h_sc, -0.004f * h_sc, 0.004f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
               {jaw_c + V3{s * 0.008f * h_sc, 0.002f * h_sc, 0.024f * h_sc}, 0.00072f * r_sc, j_cr, j_cr, 1.0f}}, 10, 5, false);

      // CN VII (Facial) & CN VIII (Vestibulocochlear): Cerebellopontine Angle -> Internal Acoustic Meatus ->
      // Stylomastoid Foramen -> Parotid Pes Anserinus 5 Bone-Hugging Facial Motor Branches!
      const V3 cpa_p  = bs_pons + V3{s * 0.016f * h_sc, -0.010f * h_sc, -0.004f * h_sc};
      const V3 iam_p  = head_c + V3{s * 0.036f * h_sc, -0.040f * h_sc, -0.012f * h_sc};
      const V3 smf_p  = head_c + V3{s * 0.048f * h_sc, -0.056f * h_sc, -0.012f * h_sc};
      const V3 pes_p  = hug_surface("Jaw", jaw_c, head_c + V3{s * 0.058f * h_sc, -0.058f * h_sc, 0.006f * h_sc}, 0.0040f);
      // CN VIII terminates in petrous cochlea/vestibule
      emit_cn({{cpa_p + V3{0.0f, -0.002f * h_sc, -0.003f * h_sc}, 0.00125f * r_sc, j_cr, j_cr, 1.0f},
               {iam_p + V3{s * 0.005f * h_sc, -0.002f * h_sc, -0.002f * h_sc}, 0.00110f * r_sc, j_cr, j_cr, 1.0f}}, 8, 6, false);
      // CN VII trunk to Parotid Pes Anserinus
      emit_cn({{cpa_p, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
               {iam_p, 0.00110f * r_sc, j_cr, j_cr, 1.0f},
               {smf_p, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
               {pes_p, 0.00120f * r_sc, j_cr, j_cr, 1.0f}}, 12, 6, false, true, true);
      // 5 Bone-Hugging Facial Motor Branches (Temporal, Zygomatic, Buccal, Marginal Mandibular, Cervical — ZERO bone slicing!)
      const V3 f7_tmp = hug_surface("Head", head_c, head_c + V3{s * 0.054f * h_sc, 0.024f * h_sc, 0.048f * h_sc}, 0.0028f);
      const V3 f7_zm1 = hug_surface("Head", head_c, head_c + V3{s * 0.064f * h_sc, -0.034f * h_sc, 0.032f * h_sc}, 0.0032f);
      const V3 f7_zyg = hug_surface("Head", head_c, head_c + V3{s * 0.050f * h_sc, -0.022f * h_sc, 0.060f * h_sc}, 0.0032f);
      const V3 f7_bm1 = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.050f * h_sc, 0.004f * h_sc, 0.022f * h_sc}, 0.0042f);
      const V3 f7_buc = hug_surface("Head", head_c, head_c + V3{s * 0.042f * h_sc, -0.054f * h_sc, 0.068f * h_sc}, 0.0036f);
      const V3 f7_mm1 = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.046f * h_sc, -0.024f * h_sc, 0.008f * h_sc}, 0.0036f);
      const V3 f7_mmd = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.032f * h_sc, -0.026f * h_sc, 0.034f * h_sc}, 0.0034f);
      const V3 f7_cer = c3 + V3{s * 0.036f * h_sc, -0.008f * h_sc, 0.024f * h_sc};
      emit_cn({{pes_p, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
               {hug_surface("Head", head_c, head_c + V3{s * 0.066f * h_sc, -0.016f * h_sc, 0.024f * h_sc}, 0.0030f), 0.00062f * r_sc, j_cr, j_cr, 1.0f},
               {f7_tmp, 0.00048f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
      emit_cn({{pes_p, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
               {f7_zm1, 0.00062f * r_sc, j_cr, j_cr, 1.0f},
               {f7_zyg, 0.00050f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
      emit_cn({{pes_p, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
               {f7_bm1, 0.00062f * r_sc, j_cr, j_cr, 1.0f},
               {f7_buc, 0.00050f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
      emit_cn({{pes_p, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
               {f7_mm1, 0.00060f * r_sc, j_cr, j_cr, 1.0f},
               {f7_mmd, 0.00048f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
      emit_cn({{pes_p, 0.00068f * r_sc, j_cr, j_cv, 0.6f}, {f7_cer, 0.00046f * r_sc, j_cv, j_cv, 1.0f}}, 8, 5, true, true, true);

      // CN IX (Glossopharyngeal), CN XI (Spinal Accessory), CN XII (Hypoglossal)!
      const V3 jug_f = c1 + V3{s * 0.032f * h_sc, 0.020f * h_sc, 0.000f * h_sc};
      emit_cn({{bs_medulla + V3{s * 0.010f * h_sc, 0.008f * h_sc, 0.002f * h_sc}, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
               {jug_f, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
               {jaw_c + V3{s * 0.024f * h_sc, -0.014f * h_sc, -0.008f * h_sc}, 0.00060f * r_sc, j_cr, j_cv, 0.7f}}, 10, 5, false);
      // CN XI: spinal root C1-C4 -> Jugular Foramen -> smooth posterior-triangle arc along SCM to upper Trapezius!
      emit_cn({{c3 + V3{s * 0.010f * h_sc, 0.0f, -0.004f * h_sc}, 0.00080f * r_sc, j_cv, j_cv, 1.0f},
               {bs_medulla + V3{s * 0.011f * h_sc, -0.004f * h_sc, -0.002f * h_sc}, 0.00085f * r_sc, j_cr, j_cr, 1.0f},
               {jug_f + V3{s * 0.003f * h_sc, -0.002f * h_sc, -0.003f * h_sc}, 0.00090f * r_sc, j_cr, j_cv, 0.5f},
               {c5 + V3{s * 0.038f * h_sc, -0.002f * h_sc, -0.018f * h_sc}, 0.00082f * r_sc, j_cv, j_th, 0.6f},
               {t1 + V3{s * 0.048f * h_sc, 0.008f * h_sc, -0.036f * h_sc}, 0.00068f * r_sc, j_th, j_cv, 0.7f}}, 16, 6, true, true, true);
      // CN XII: preolivary medulla -> Hypoglossal Canal -> loops smoothly into sublingual tongue floor!
      emit_cn({{bs_medulla + V3{s * 0.006f * h_sc, 0.002f * h_sc, 0.006f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
               {c1 + V3{s * 0.022f * h_sc, 0.012f * h_sc, 0.008f * h_sc}, 0.00092f * r_sc, j_cr, j_cv, 0.6f},
               {c3 + V3{s * 0.026f * h_sc, 0.010f * h_sc, 0.024f * h_sc}, 0.00088f * r_sc, j_cv, j_cr, 0.5f},
               {jaw_c + V3{s * 0.012f * h_sc, -0.010f * h_sc, 0.018f * h_sc}, 0.00074f * r_sc, j_cr, j_cr, 1.0f}}, 12, 6, false);

      // CN X: COMPLETE VAGUS NERVE — Jugular Foramen -> Nodose Ganglion -> Carotid Sheath (strictly posterior between CCA & IJV!)
      //       -> Retrosternal Superior Mediastinum -> Asymmetric Recurrent Laryngeal Nerves -> Cardiac/Pulmonary/Esophageal -> Celiac!
      const V3 vag_nod = c1 + V3{s * 0.030f * h_sc, 0.004f * h_sc, 0.004f * h_sc};
      const V3 vag_c3  = c3 + V3{s * 0.029f * h_sc, 0.004f * h_sc, 0.018f * h_sc};  // Posterior between CCA & IJV!
      const V3 vag_c6  = c6 + V3{s * 0.027f * h_sc, 0.0f, 0.017f * h_sc};
      V3 vag_t1        = t1_ant + V3{s * 0.025f * h_sc, 0.002f * h_sc, 0.014f * h_sc};
      vag_t1.z = std::min(vag_t1.z, max_retrostern_z - 0.006f * h_sc);
      const V3 vag_t4  = t4_ant + V3{s * 0.018f * h_sc, 0.0f, 0.008f * h_sc};
      const V3 vag_t8  = t8_ant + V3{s * 0.006f * h_sc, 0.0f, (si == 0 ? 0.016f : 0.006f) * h_sc};  // Left anterior, Right posterior esophageal!
      const V3 vag_cel = (si == 0) ? celiac_l : celiac_r;

      emit_gang(vag_nod, V3{0.0f, 1.0f, 0.0f}, 0.0024f * r_sc, 0.0056f * r_sc, 0.0022f * r_sc, j_cr, j_cv, 0.6f);
      if (mode_full || opt.view_mode == NervousViewMode::AutonomicThorax) {
        emit_cn({{bs_medulla + V3{s * 0.011f * h_sc, 0.002f * h_sc, 0.000f}, 0.00135f * r_sc, j_cr, j_cr, 1.0f},
                 {jug_f, 0.00140f * r_sc, j_cr, j_cv, 0.6f},
                 {vag_nod, 0.00150f * r_sc, j_cv, j_cr, 0.7f},
                 {vag_c3, 0.00145f * r_sc, j_cv, j_cv, 1.0f},
                 {vag_c6, 0.00142f * r_sc, j_cv, j_cv, 1.0f},
                 {vag_t1, 0.00140f * r_sc, j_th, j_cv, 0.6f},
                 {vag_t4, 0.00135f * r_sc, j_th, j_th, 1.0f},
                 {vag_t8, 0.00125f * r_sc, j_th, j_th, 1.0f},
                 {vag_cel, 0.00110f * r_sc, j_lu, j_th, 0.6f}}, 36, 7, true, true, true);

        // Asymmetric Recurrent Laryngeal Nerve: Left loops UNDER Aortic Arch, Right loops UNDER Right Subclavian Artery!
        const V3 lar_t = c6 + V3{s * 0.011f * h_sc, 0.012f * h_sc, 0.030f * h_sc};
        if (si == 0) {
          emit_cn({{vag_t4, 0.00085f * r_sc, j_th, j_th, 1.0f},
                   {ao_arch_under, 0.00082f * r_sc, j_th, j_th, 1.0f},
                   {t1_ant + V3{+0.011f * h_sc, 0.004f * h_sc, 0.016f * h_sc}, 0.00078f * r_sc, j_th, j_cv, 0.5f},
                   {lar_t, 0.00070f * r_sc, j_cv, j_cv, 1.0f}}, 16, 6, true, true, true);
        } else {
          const V3 r_subc_under = lerp3(vag_t1, rib1_nerve_hub[1], 0.35f) + V3{0.0f, -0.008f * h_sc, -0.004f * h_sc};
          emit_cn({{vag_t1, 0.00085f * r_sc, j_th, j_cv, 0.6f},
                   {r_subc_under, 0.00080f * r_sc, j_th, j_cv, 0.6f},
                   {t1_ant + V3{-0.011f * h_sc, 0.008f * h_sc, 0.016f * h_sc}, 0.00075f * r_sc, j_cv, j_th, 0.6f},
                   {lar_t, 0.00070f * r_sc, j_cv, j_cv, 1.0f}}, 14, 6, true, true, true);
        }

        // Vagal Cardiac Plexus Bridge snapping directly onto live Heart base!
        V3 card_t = lerp3(t4_ant, stern_bot, 0.45f) + V3{s * 0.010f * h_sc, 0.048f * h_sc, 0.010f * h_sc};
        {
          V3 sn{};
          if (snap_to_part_vertex(skel, pm, "Organ_HeartMyocardium", card_t, 0.055f * h_sc, sn)) {
            card_t = sn;
            res.bridged_live_heart_vagus = true;
          }
        }
        emit_cn({{vag_t4, 0.00082f * r_sc, j_th, j_th, 1.0f},
                 {lerp3(vag_t4, card_t, 0.52f), 0.00076f * r_sc, j_th, j_th, 1.0f},
                 {card_t, 0.00068f * r_sc, j_th, j_th, 1.0f}}, 10, 5, true, true, true);
      } else {
        // HeadNeckFocus mode: terminate cleanly at superior thoracic inlet (`vag_t1`)
        emit_cn({{bs_medulla + V3{s * 0.011f * h_sc, 0.002f * h_sc, 0.000f}, 0.00135f * r_sc, j_cr, j_cr, 1.0f},
                 {jug_f, 0.00140f * r_sc, j_cr, j_cv, 0.6f},
                 {vag_nod, 0.00150f * r_sc, j_cv, j_cr, 0.7f},
                 {vag_c3, 0.00145f * r_sc, j_cv, j_cv, 1.0f},
                 {vag_c6, 0.00142f * r_sc, j_cv, j_cv, 1.0f},
                 {vag_t1, 0.00140f * r_sc, j_th, j_cv, 0.6f}}, 18, 7, true, true, true);
      }
    }
  }

  // ============================================================================================
  // 2. CERVICAL PLEXUS (C1-C4), PHRENIC NERVE (C3-C5 -> LIVE DIAPHRAGM DOMES!) &
  //    COMPLETE 5-STAGE BRACHIAL PLEXUS (C5-T1 -> CORDS -> 5 TERMINAL UPPER LIMB NERVES -> DIGITS!)
  // ============================================================================================
  if (do_brach) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const uint8_t j_sh   = static_cast<uint8_t>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
      const uint8_t j_arm  = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const uint8_t j_fore = static_cast<uint8_t>((si == 0) ? RigJointId::ForearmL  : RigJointId::ForearmR);
      const uint8_t j_hand = static_cast<uint8_t>((si == 0) ? RigJointId::HandL     : RigJointId::HandR);

      // Cervical Plexus Roots C2-C4 + Greater Occipital (C2) + Phrenic Nerve (C3-C5 -> Diaphragm Dome!)
      const V3 r_c2 = vert_canal("C2", lerp3(c1, c3, 0.5f)) + V3{s * 0.017f * h_sc, 0.0f, 0.002f * h_sc};
      const V3 r_c3 = c3 + V3{s * 0.018f * h_sc, 0.0f, 0.003f * h_sc};
      const V3 r_c4 = vert_canal("C4", lerp3(c3, c5, 0.5f)) + V3{s * 0.019f * h_sc, 0.0f, 0.004f * h_sc};
      const V3 r_c5 = c5 + V3{s * 0.020f * h_sc, 0.0f, 0.004f * h_sc};
      const V3 r_c6 = c6 + V3{s * 0.021f * h_sc, 0.0f, 0.003f * h_sc};
      const V3 r_c7 = c7 + V3{s * 0.022f * h_sc, 0.0f, 0.002f * h_sc};
      const V3 r_c8 = lerp3(c7, t1, 0.52f) + V3{s * 0.023f * h_sc, 0.0f, 0.001f * h_sc};
      const V3 r_t1 = t1 + V3{s * 0.023f * h_sc, -0.004f * h_sc, 0.001f * h_sc};

      // Cervical Dorsal Root Ganglia seated cleanly inside intervertebral foramina (C5-C8 emitted when Brachial roots active -> ZERO unattached disks!)
      const std::array<V3, 3> upper_cerv_drg{r_c2, r_c3, r_c4};
      for (const V3& dp : upper_cerv_drg) {
        emit_gang(dp, V3{s, 0.0f, 0.1f}, 0.0022f * r_sc, 0.0034f * r_sc, 0.0022f * r_sc, j_cv, j_cv, 1.0f);
      }
      if (do_upper_arm) {
        const std::array<V3, 4> lower_cerv_drg{r_c5, r_c6, r_c7, r_c8};
        for (const V3& dp : lower_cerv_drg) {
          emit_gang(dp, V3{s, 0.0f, 0.1f}, 0.0023f * r_sc, 0.0035f * r_sc, 0.0023f * r_sc, j_cv, j_cv, 1.0f);
        }
      }

      // Greater Occipital Nerve (C2 posterior scalp sensory!)
      const V3 goc_m = hug_surface("Head", head_c, head_c + V3{s * 0.024f * h_sc, -0.024f * h_sc, -0.082f * h_sc}, 0.0025f);
      const V3 goc_t = hug_surface("Head", head_c, head_c + V3{s * 0.022f * h_sc, 0.036f * h_sc, -0.072f * h_sc}, 0.0024f);
      emit_brach({{r_c2, 0.00095f * r_sc, j_cv, j_cr, 0.6f},
                  {c1 + V3{s * 0.024f * h_sc, 0.002f * h_sc, -0.036f * h_sc}, 0.00090f * r_sc, j_cr, j_cv, 0.6f},
                  {goc_m, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
                  {goc_t, 0.00058f * r_sc, j_cr, j_cr, 1.0f}}, 14, 5, false, true, true);

      // Ansa Cervicalis loop (C2-C3 anterior cervical strap muscles)
      emit_brach({{r_c2, 0.00080f * r_sc, j_cv, j_cv, 1.0f},
                  {c3 + V3{s * 0.034f * h_sc, -0.006f * h_sc, 0.024f * h_sc}, 0.00078f * r_sc, j_cv, j_cv, 1.0f},
                  {c5 + V3{s * 0.026f * h_sc, 0.0f, 0.030f * h_sc}, 0.00075f * r_sc, j_cv, j_cv, 1.0f},
                  {r_c3, 0.00080f * r_sc, j_cv, j_cv, 1.0f}}, 12, 5, true, true, true);

      // Phrenic Nerve (C3-C5): anterior scalene -> retroclavicular inlet -> lateral pericardial surface -> live Diaphragm dome!
      const V3 phr_hub = c5 + V3{s * 0.036f * h_sc, 0.004f * h_sc, 0.012f * h_sc};
      emit_brach({{r_c3, 0.00075f * r_sc, j_cv, j_cv, 1.0f}, {phr_hub, 0.00095f * r_sc, j_cv, j_cv, 1.0f}}, 6, 5, true, true, true);
      emit_brach({{r_c4, 0.00095f * r_sc, j_cv, j_cv, 1.0f}, {phr_hub, 0.00105f * r_sc, j_cv, j_cv, 1.0f}}, 6, 5, true, true, true);
      emit_brach({{r_c5, 0.00075f * r_sc, j_cv, j_cv, 1.0f}, {phr_hub, 0.00095f * r_sc, j_cv, j_cv, 1.0f}}, 6, 5, true, true, true);
      if (mode_full || opt.view_mode == NervousViewMode::AutonomicThorax) {
        V3 phr_in = t1_ant + V3{s * 0.038f * h_sc, 0.0f, 0.012f * h_sc};
        phr_in.z = std::min(phr_in.z, max_retrostern_z - 0.004f * h_sc);
        const V3 phr_pc = lerp3(t8_ant, stern_bot, 0.50f) + V3{s * (si == 0 ? 0.056f : 0.044f) * h_sc, 0.036f * h_sc, 0.012f * h_sc};
        V3 phr_di = lerp3(t12_ant, stern_bot, 0.56f) + V3{s * 0.064f * h_sc, 0.022f * h_sc, 0.014f * h_sc};
        {
          V3 sn{};
          if (snap_to_part_vertex(skel, pm, "Organ_Diaphragm", phr_di, 0.065f * h_sc, sn)) {
            phr_di = sn;
            res.bridged_live_diaphragm = true;
          }
        }
        emit_brach({{phr_hub, 0.00112f * r_sc, j_cv, j_cv, 1.0f},
                    {phr_in, 0.00110f * r_sc, j_th, j_cv, 0.6f},
                    {phr_pc, 0.00108f * r_sc, j_th, j_th, 1.0f},
                    {phr_di, 0.00100f * r_sc, j_th, j_th, 1.0f}}, 24, 6, true, true, true);
      }

      // 2B. Complete 5-Stage Brachial Plexus (C5-T1 -> Upper/Middle/Lower Trunks -> Lateral/Posterior/Medial Cords -> Upper Limb!)
      if (do_upper_arm) {
        const V3 p_sh{rig.joints[j_arm].pivot[0], rig.joints[j_arm].pivot[1], rig.joints[j_arm].pivot[2]};
        const V3 p_el{rig.joints[j_fore].pivot[0], rig.joints[j_fore].pivot[1], rig.joints[j_fore].pivot[2]};
        const V3 p_wr{rig.joints[j_hand].pivot[0], rig.joints[j_hand].pivot[1], rig.joints[j_hand].pivot[2]};

        const PartBBox* bb_clav = get_bb(std::string("Clavicula") + suf);
        const PartBBox* bb_rad  = get_bb(std::string("Radius") + suf);
        const PartBBox* bb_uln  = get_bb(std::string("Ulna") + suf);
        const PartBBox* bb_hm1  = get_bb(std::string("HandMeta1") + suf);
        const PartBBox* bb_hm3  = get_bb(std::string("HandMeta3") + suf);
        const PartBBox* bb_hm5  = get_bb(std::string("HandMeta5") + suf);

        const V3 arm_down  = norm3(p_el - p_sh);
        const V3 fore_down = norm3(p_wr - p_el);
        V3 fore_rad = (bb_rad && bb_uln) ? norm3(bb_rad->ctr - bb_uln->ctr) : V3{s * 0.4f, 0.0f, 0.9f};
        fore_rad = norm3(fore_rad - fore_down * dot3(fore_rad, fore_down));
        V3 fore_ant = norm3(cross3(fore_rad, fore_down) * s);
        if (fore_ant.z < 0.0f && std::fabs(fore_ant.z) > 0.25f) fore_ant = fore_ant * -1.0f;
        V3 arm_med = norm3(V3{-s, 0.0f, 0.0f} - arm_down * dot3(V3{-s, 0.0f, 0.0f}, arm_down));
        V3 arm_ant = norm3(V3{0.0f, 0.0f, 1.0f} - arm_down * dot3(V3{0.0f, 0.0f, 1.0f}, arm_down));

        const V3 hm3_c = bb_hm3 ? bb_hm3->ctr : (p_wr + fore_down * (0.068f * h_sc));
        const V3 h_dist = norm3(hm3_c - p_wr);
        V3 h_rad = (bb_hm1 && bb_hm5) ? norm3(bb_hm1->ctr - bb_hm5->ctr) : fore_rad;
        h_rad = norm3(h_rad - h_dist * dot3(h_rad, h_dist));
        V3 h_palm = norm3(cross3(h_rad, h_dist) * s);
        if (dot3(h_palm, V3{-s * 0.65f, 0.0f, 0.76f}) < 0.0f) h_palm = h_palm * -1.0f;

        // Trunks (interscalene triangle) -> Cords strictly behind clavicle around Axillary Artery!
        const V3 bp_hub = rib1_nerve_hub[static_cast<size_t>(si)];
        const V3 tr_sup = lerp3(r_c5, bp_hub, 0.56f) + V3{0.0f, 0.012f * h_sc, -0.002f * h_sc};
        const V3 tr_mid = lerp3(r_c7, bp_hub, 0.58f) + V3{0.0f, 0.002f * h_sc, -0.003f * h_sc};
        const V3 tr_inf = lerp3(r_t1, bp_hub, 0.60f) + V3{0.0f, -0.008f * h_sc, -0.002f * h_sc};

        const V3 ax_ctr = bb_clav
            ? V3{lerp3(bp_hub, p_sh, 0.58f).x, bb_clav->bmin.y - 0.025f * h_sc, p_sh.z + 0.012f * h_sc}
            : (p_sh + V3{-s * 0.044f * h_sc, -0.025f * h_sc, 0.012f * h_sc});
        const V3 cord_lat  = ax_ctr + V3{s * 0.007f * h_sc, 0.006f * h_sc, 0.006f * h_sc};
        const V3 cord_post = ax_ctr + V3{0.0f, 0.002f * h_sc, -0.009f * h_sc};
        const V3 cord_med  = ax_ctr + V3{-s * 0.008f * h_sc, -0.006f * h_sc, 0.004f * h_sc};

        // 5 Roots -> 3 Trunks
        emit_brach({{r_c5, 0.0018f * r_sc, j_cv, j_sh, 0.7f}, {tr_sup, 0.0023f * r_sc, j_sh, j_cv, 0.6f}}, 8, 6, true, true, true);
        emit_brach({{r_c6, 0.0019f * r_sc, j_cv, j_sh, 0.7f}, {tr_sup, 0.0023f * r_sc, j_sh, j_cv, 0.6f}}, 8, 6, true, true, true);
        emit_brach({{r_c7, 0.0021f * r_sc, j_cv, j_sh, 0.7f}, {tr_mid, 0.0022f * r_sc, j_sh, j_cv, 0.6f}}, 8, 6, true, true, true);
        emit_brach({{r_c8, 0.0019f * r_sc, j_cv, j_sh, 0.6f}, {tr_inf, 0.0023f * r_sc, j_sh, j_th, 0.6f}}, 8, 6, true, true, true);
        emit_brach({{r_t1, 0.0018f * r_sc, j_th, j_sh, 0.6f}, {tr_inf, 0.0023f * r_sc, j_sh, j_th, 0.6f}}, 8, 6, true, true, true);

        // Divisions -> 3 Cords (Anterior Sup+Mid -> Lateral; All 3 Posterior -> Posterior; Anterior Inf -> Medial!)
        emit_brach({{tr_sup, 0.0020f * r_sc, j_sh, j_sh, 1.0f}, {cord_lat, 0.0022f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
        emit_brach({{tr_mid, 0.0018f * r_sc, j_sh, j_sh, 1.0f}, {cord_lat, 0.0020f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
        emit_brach({{tr_sup, 0.0017f * r_sc, j_sh, j_sh, 1.0f}, {cord_post, 0.0024f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
        emit_brach({{tr_mid, 0.0018f * r_sc, j_sh, j_sh, 1.0f}, {cord_post, 0.0024f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
        emit_brach({{tr_inf, 0.0017f * r_sc, j_sh, j_sh, 1.0f}, {cord_post, 0.0024f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
        emit_brach({{tr_inf, 0.0020f * r_sc, j_sh, j_sh, 1.0f}, {cord_med, 0.0022f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);

        // Long Thoracic Nerve (C5-C7 descending along lateral ribcage to Serratus Anterior) & Suprascapular Nerve
        emit_brach({{tr_sup, 0.0011f * r_sc, j_sh, j_sh, 1.0f},
                    {p_sh + V3{-s * 0.036f * h_sc, 0.016f * h_sc, -0.048f * h_sc}, 0.00095f * r_sc, j_sh, j_sh, 1.0f}}, 10, 5);
        emit_brach({{tr_mid, 0.0010f * r_sc, j_sh, j_th, 0.5f},
                    {ax_ctr + V3{-s * 0.012f * h_sc, -0.068f * h_sc, -0.018f * h_sc}, 0.00090f * r_sc, j_th, j_th, 1.0f},
                    {ax_ctr + V3{-s * 0.016f * h_sc, -0.150f * h_sc, -0.006f * h_sc}, 0.00075f * r_sc, j_th, j_th, 1.0f}}, 14, 5);

        // 1) Axillary Nerve (Posterior Cord -> tightly hugs posterior humeral surgical neck, ZERO protruding pin!)
        const std::string hum_nm = std::string("Humerus") + suf;
        const V3 hum_neck_c = p_sh + arm_down * (0.036f * h_sc);
        const V3 ax_post = hug_surface(hum_nm, hum_neck_c, hum_neck_c - arm_ant * (0.022f * h_sc), 0.0032f);
        const V3 ax_lat  = hug_surface(hum_nm, hum_neck_c, hum_neck_c - arm_med * (0.018f * h_sc) - arm_ant * (0.006f * h_sc), 0.0032f);
        emit_brach({{cord_post, 0.0015f * r_sc, j_sh, j_arm, 0.6f},
                    {ax_post, 0.0013f * r_sc, j_arm, j_sh, 0.7f},
                    {ax_lat, 0.00095f * r_sc, j_arm, j_arm, 1.0f}},
                   14, 6, true, true, true);

        // 2) Musculocutaneous Nerve (Lateral Cord -> anterior coracobrachialis/biceps -> Lateral Antebrachial Cutaneous!)
        emit_brach({{cord_lat, 0.00155f * r_sc, j_sh, j_arm, 0.6f},
                    {lerp3(p_sh, p_el, 0.36f) + arm_ant * (0.022f * h_sc) + arm_med * (0.004f * h_sc), 0.00135f * r_sc, j_arm, j_arm, 1.0f},
                    {p_el + fore_rad * (0.020f * h_sc) + fore_ant * (0.018f * h_sc), 0.00105f * r_sc, j_fore, j_arm, 0.6f},
                    {lerp3(p_el, p_wr, 0.66f) + fore_rad * (0.018f * h_sc) + fore_ant * (0.014f * h_sc), 0.00075f * r_sc, j_fore, j_fore, 1.0f}},
                   18, 6, true, true, true);

        // 3) Median Nerve: classic Brachial "M" (Lateral + Medial Cord roots uniting anterior to Axillary A) ->
        //    anterior medial arm -> cubital fossa -> midline forearm -> Carpal Tunnel -> Palmar Digitals 1-3!
        const V3 med_m   = lerp3(p_sh, p_el, 0.16f) + arm_med * (0.023f * h_sc) + arm_ant * (0.014f * h_sc);
        const V3 med_el  = p_el + fore_down * (0.014f * h_sc) - fore_rad * (0.008f * h_sc) + fore_ant * (0.021f * h_sc);
        const V3 med_mid = lerp3(p_el, p_wr, 0.50f) + fore_ant * (0.015f * h_sc);
        const V3 med_ct  = p_wr + fore_ant * (0.013f * h_sc);  // Carpal Tunnel!
        const V3 med_pm  = hm3_c - h_dist * (0.014f * h_sc) + h_palm * (0.013f * h_sc);
        emit_brach({{cord_lat, 0.0017f * r_sc, j_sh, j_arm, 0.6f}, {med_m, 0.0021f * r_sc, j_arm, j_sh, 0.8f}}, 8, 6, true, true, true);
        emit_brach({{cord_med, 0.0017f * r_sc, j_sh, j_arm, 0.6f}, {med_m, 0.0021f * r_sc, j_arm, j_sh, 0.8f}}, 8, 6, true, true, true);
        emit_brach({{med_m, 0.00215f * r_sc, j_arm, j_arm, 1.0f},
                    {lerp3(p_sh, p_el, 0.54f) + arm_med * (0.020f * h_sc) + arm_ant * (0.013f * h_sc), 0.0020f * r_sc, j_arm, j_arm, 1.0f},
                    {med_el, 0.0019f * r_sc, j_fore, j_arm, 0.5f},
                    {med_mid, 0.00175f * r_sc, j_fore, j_fore, 1.0f},
                    {med_ct, 0.00170f * r_sc, j_fore, j_hand, 0.5f},
                    {med_pm, 0.00150f * r_sc, j_hand, j_hand, 1.0f}}, 30, 7, true, true, true);
        // Median Palmar Digital Nerves (Thumb w/ metacarpal contour waypoint, Index, Middle!)
        for (int d = 1; d <= 3; ++d) {
          const PartBBox* bm = get_bb("HandMeta" + std::to_string(d) + suf);
          const PartBBox* bp = get_bb("HandProxP" + std::to_string(d) + suf);
          const PartBBox* bd = get_bb("HandDistP" + std::to_string(d) + suf);
          const V3 p1 = bp ? (bp->ctr + h_palm * (0.0042f * h_sc)) : (med_pm + h_dist * (0.040f * h_sc));
          const V3 p2 = bd ? (bd->ctr + h_palm * (0.0032f * h_sc)) : (p1 + h_dist * (0.036f * h_sc));
          const V3 pm_mid = bm ? (bm->ctr + h_palm * (0.0052f * h_sc)) : lerp3(med_pm, p1, 0.5f);
          emit_brach({{med_pm, 0.00086f * r_sc, j_hand, j_hand, 1.0f},
                      {pm_mid, 0.00076f * r_sc, j_hand, j_hand, 1.0f},
                      {p1, 0.00064f * r_sc, j_hand, j_hand, 1.0f},
                      {p2, 0.00044f * r_sc, j_hand, j_hand, 1.0f}}, 11, 5, true, true, true);
        }

        // 4) Ulnar Nerve (Medial Cord -> medial arm -> POSTERIOR to Medial Epicondyle in Cubital Tunnel ->
        //    ulnar forearm -> Guyon's Canal -> Palmar Digitals 4 & 5!)
        const V3 uln_cub = p_el - fore_rad * (0.024f * h_sc) - fore_ant * (0.015f * h_sc);  // Cubital Tunnel!
        const V3 uln_mid = lerp3(p_el, p_wr, 0.50f) - fore_rad * (0.018f * h_sc) + fore_ant * (0.010f * h_sc);
        const V3 uln_guy = p_wr - fore_rad * (0.016f * h_sc) + fore_ant * (0.011f * h_sc);  // Guyon's Canal!
        const V3 uln_pm  = uln_guy + h_dist * (0.030f * h_sc) + h_palm * (0.008f * h_sc);
        emit_brach({{cord_med, 0.0019f * r_sc, j_sh, j_arm, 0.6f},
                    {lerp3(p_sh, p_el, 0.45f) + arm_med * (0.021f * h_sc) - arm_ant * (0.005f * h_sc), 0.0018f * r_sc, j_arm, j_arm, 1.0f},
                    {uln_cub, 0.00175f * r_sc, j_fore, j_arm, 0.5f},
                    {uln_mid, 0.00160f * r_sc, j_fore, j_fore, 1.0f},
                    {uln_guy, 0.00145f * r_sc, j_fore, j_hand, 0.5f},
                    {uln_pm, 0.00115f * r_sc, j_hand, j_hand, 1.0f}}, 30, 7, true, true, true);
        for (int d = 4; d <= 5; ++d) {
          const PartBBox* bp = get_bb("HandProxP" + std::to_string(d) + suf);
          const PartBBox* bd = get_bb("HandDistP" + std::to_string(d) + suf);
          const V3 p1 = bp ? (bp->ctr + h_palm * (0.0046f * h_sc)) : (uln_pm + h_dist * (0.036f * h_sc));
          const V3 p2 = bd ? (bd->ctr + h_palm * (0.0034f * h_sc)) : (p1 + h_dist * (0.034f * h_sc));
          emit_brach({{uln_pm, 0.00080f * r_sc, j_hand, j_hand, 1.0f},
                      {p1, 0.00062f * r_sc, j_hand, j_hand, 1.0f},
                      {p2, 0.00044f * r_sc, j_hand, j_hand, 1.0f}}, 9, 5, true, true, true);
        }

        // 5) Radial Nerve (Posterior Cord -> tightly hugs Humeral Radial Spiral Groove -> Lateral Epicondyle ->
        //    Superficial Radial (dorsal hand) + Posterior Interosseous Nerve!)
        const V3 arm_c1  = lerp3(p_sh, p_el, 0.36f);
        const V3 arm_c2  = lerp3(p_sh, p_el, 0.64f);
        const V3 rad_sp1 = hug_surface(hum_nm, arm_c1, arm_c1 + arm_med * (0.006f * h_sc) - arm_ant * (0.020f * h_sc), 0.0034f);
        const V3 rad_sp2 = hug_surface(hum_nm, arm_c2, arm_c2 - arm_med * (0.018f * h_sc) - arm_ant * (0.012f * h_sc), 0.0034f);
        const V3 rad_el  = p_el + fore_rad * (0.022f * h_sc) + fore_ant * (0.006f * h_sc);
        const V3 rad_srw = p_wr + fore_rad * (0.018f * h_sc) - fore_ant * (0.006f * h_sc);
        emit_brach({{cord_post, 0.0022f * r_sc, j_sh, j_arm, 0.6f},
                    {rad_sp1, 0.0021f * r_sc, j_arm, j_arm, 1.0f},
                    {rad_sp2, 0.00195f * r_sc, j_arm, j_arm, 1.0f},
                    {rad_el, 0.00180f * r_sc, j_fore, j_arm, 0.5f},
                    {lerp3(p_el, p_wr, 0.52f) + fore_rad * (0.019f * h_sc) + fore_ant * (0.008f * h_sc), 0.00115f * r_sc, j_fore, j_fore, 1.0f},
                    {rad_srw, 0.00095f * r_sc, j_fore, j_hand, 0.5f},
                    {hm3_c + h_rad * (0.014f * h_sc) - h_palm * (0.010f * h_sc), 0.00072f * r_sc, j_hand, j_hand, 1.0f}},
                   32, 7, true, true, true);
        // Posterior Interosseous Nerve (deep posterior forearm extensors)
        emit_brach({{rad_el, 0.0013f * r_sc, j_fore, j_fore, 1.0f},
                    {lerp3(p_el, p_wr, 0.45f) + fore_rad * (0.006f * h_sc) - fore_ant * (0.014f * h_sc), 0.00105f * r_sc, j_fore, j_fore, 1.0f},
                    {p_wr - fore_ant * (0.010f * h_sc), 0.00075f * r_sc, j_fore, j_hand, 0.6f}}, 14, 5, true, true, true);
      }
    }
  }

  // ============================================================================================
  // 3. THORACIC INTERCOSTAL NERVES (VAN TRIAD IN COSTAL GROOVES!), BILATERAL PARAVERTEBRAL
  //    SYMPATHETIC CHAINS (C1-Co1 + GANGLION IMPAR), SPLANCHNIC NERVES & PREVERTEBRAL GANGLIA!
  // ============================================================================================
  if (do_thor) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";

      // 12 Thoracic Dorsal Root Ganglia + 10 pairs Posterior Intercostal / Subcostal Nerves (Ribs 3-12)
      // Strictly positioned -2.4 mm INFERIOR to Intercostal Artery -> textbook V-A-N Triad!
      for (int rn = 1; rn <= 12; ++rn) {
        const V3 tv = vert_canal(t_names[static_cast<size_t>(rn - 1)], lerp3(t1, t12, static_cast<float>(rn - 1) / 11.0f));
        const V3 drg = tv + V3{s * 0.022f * h_sc, -0.004f * h_sc, 0.001f * h_sc};
        emit_gang(drg, V3{s, 0.0f, 0.0f}, 0.0020f * r_sc, 0.0031f * r_sc, 0.0020f * r_sc, j_th, j_th, 1.0f);
        if (rn < 3) continue;
        const PartBBox* rb = get_bb("Rib" + std::to_string(rn) + suf);
        const float fr = static_cast<float>(rn - 3) / 9.0f;
        V3 p_back, p_lat, p_ant;
        if (rb) {
          const float lat_x = (s > 0.0f) ? (rb->bmax.x - 0.005f * h_sc) : (rb->bmin.x + 0.005f * h_sc);
          p_back = {s * 0.036f * h_sc, rb->bmax.y - 0.0144f * h_sc, rb->bmin.z + 0.008f * h_sc};
          p_lat  = {lat_x, rb->ctr.y - 0.0104f * h_sc, rb->ctr.z};
          p_ant  = (rn <= 10)
                       ? V3{s * (0.032f + 0.010f * std::max(0, rn - 6)) * h_sc, rb->bmin.y - 0.0054f * h_sc, rb->bmax.z - 0.006f * h_sc}
                       : V3{lat_x * 0.72f, rb->bmin.y - 0.0054f * h_sc, rb->bmax.z - 0.012f * h_sc};
        } else {
          const float y_fb = lerp3(t4, t12, fr).y;
          p_back = {s * 0.036f * h_sc, y_fb - 0.0024f * h_sc, -0.065f * h_sc};
          p_lat  = {s * 0.125f * h_sc, y_fb - 0.0184f * h_sc, 0.0f};
          p_ant  = {s * 0.042f * h_sc, y_fb - 0.0344f * h_sc, 0.072f * h_sc};
        }
        emit_thor({{drg, 0.00105f * r_sc, j_th, j_th, 1.0f},
                   {p_back, 0.00095f * r_sc, j_th, j_th, 1.0f},
                   {p_lat, 0.00088f * r_sc, j_th, j_th, 1.0f},
                   {p_ant, 0.00072f * r_sc, j_th, j_th, 1.0f}}, 14, 5, true, true, true);
      }
    }
  }

  if (do_auto) {
    const V3 gang_impar = coc_c + V3{0.0f, 0.004f * h_sc, 0.011f * h_sc};
    if (mode_full || opt.view_mode == NervousViewMode::AutonomicThorax) {
      emit_gang(gang_impar, V3{0.0f, 1.0f, 0.0f}, 0.0026f * r_sc, 0.0036f * r_sc, 0.0022f * r_sc, j_pe, j_pe, 1.0f);
      // Prevertebral Autonomic Ganglia (Paired Celiac, Superior Mesenteric, Bilateral Aorticorenal, Inferior Mesenteric & Superior Hypogastric!)
      emit_gang(celiac_l, V3{0.2f, 0.9f, 0.1f}, 0.0052f * r_sc, 0.0068f * r_sc, 0.0034f * r_sc, j_lu, j_th, 0.7f);
      emit_gang(celiac_r, V3{-0.2f, 0.9f, 0.1f}, 0.0052f * r_sc, 0.0068f * r_sc, 0.0034f * r_sc, j_lu, j_th, 0.7f);
      emit_gang(smg_hub,  V3{0.0f, 1.0f, 0.0f}, 0.0046f * r_sc, 0.0054f * r_sc, 0.0032f * r_sc, j_lu, j_lu, 1.0f);
      emit_gang(img_hub,  V3{0.0f, 1.0f, 0.0f}, 0.0038f * r_sc, 0.0046f * r_sc, 0.0028f * r_sc, j_lu, j_pe, 0.6f);
      emit_gang(shyp_hub, V3{0.0f, 1.0f, 0.0f}, 0.0042f * r_sc, 0.0050f * r_sc, 0.0026f * r_sc, j_pe, j_lu, 0.7f);

      // Intermesenteric & Preaortic Autonomic Plexus linking Celiac <-> SMA <-> IMA <-> Superior Hypogastric!
      emit_thor({{celiac_l, 0.00105f * r_sc, j_lu, j_lu, 1.0f}, {celiac_r, 0.00105f * r_sc, j_lu, j_lu, 1.0f}}, 6, 5, false, true, true);
      emit_thor({{celiac_l, 0.00100f * r_sc, j_lu, j_lu, 1.0f}, {smg_hub, 0.00110f * r_sc, j_lu, j_lu, 1.0f},
                 {img_hub, 0.00100f * r_sc, j_lu, j_pe, 0.6f}, {shyp_hub, 0.00105f * r_sc, j_pe, j_lu, 0.7f}}, 16, 6, true, true, true);
      emit_thor({{celiac_r, 0.00100f * r_sc, j_lu, j_lu, 1.0f}, {smg_hub, 0.00105f * r_sc, j_lu, j_lu, 1.0f},
                 {img_hub + V3{-0.006f * h_sc, 0.0f, 0.002f * h_sc}, 0.00095f * r_sc, j_lu, j_pe, 0.6f},
                 {shyp_hub, 0.00105f * r_sc, j_pe, j_lu, 0.7f}}, 16, 6, true, true, true);
    }

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;

      // Cervical Sympathetic Chain: Superior Cervical (C2), Middle Cervical (C6), Stellate / Cervicothoracic (C7-T1)!
      const V3 scg = vert_ant("C2", lerp3(c1, c3, 0.5f)) + V3{s * 0.018f * h_sc, 0.002f * h_sc, 0.002f * h_sc};
      const V3 mcg = vert_ant("C6", c6) + V3{s * 0.019f * h_sc, 0.0f, 0.002f * h_sc};
      const V3 stg = vert_ant("T1", t1) + V3{s * 0.022f * h_sc, 0.008f * h_sc, 0.002f * h_sc};
      emit_gang(scg, V3{0.0f, 1.0f, 0.0f}, 0.0026f * r_sc, 0.0078f * r_sc, 0.0024f * r_sc, j_cv, j_cr, 0.7f);
      emit_gang(mcg, V3{0.0f, 1.0f, 0.0f}, 0.0024f * r_sc, 0.0040f * r_sc, 0.0022f * r_sc, j_cv, j_cv, 1.0f);
      emit_gang(stg, V3{0.1f * s, 1.0f, 0.0f}, 0.0034f * r_sc, 0.0064f * r_sc, 0.0028f * r_sc, j_th, j_cv, 0.6f);

      if (opt.view_mode == NervousViewMode::CranialHeadNeck) {
        emit_thor({{scg, 0.00110f * r_sc, j_cv, j_cr, 0.7f},
                   {mcg, 0.00110f * r_sc, j_cv, j_cv, 1.0f},
                   {stg, 0.00120f * r_sc, j_th, j_cv, 0.6f}}, 14, 6, true, true, true);
        continue;
      }

      // Full Paravertebral Sympathetic Chain Trunk (SCG -> MCG -> Stellate -> T2..T12 -> L1..L4 -> S1..S4 -> Ganglion Impar!)
      std::vector<NerveCtrl> chain;
      chain.reserve(24u);
      chain.push_back({scg, 0.00110f * r_sc, j_cv, j_cr, 0.7f});
      chain.push_back({mcg, 0.00110f * r_sc, j_cv, j_cv, 1.0f});
      chain.push_back({stg, 0.00125f * r_sc, j_th, j_cv, 0.6f});

      V3 sym_t5{}, sym_t9{}, sym_t11{}, sym_t12{};
      for (int tn = 2; tn <= 12; ++tn) {
        const V3 tv = vert_ant(t_names[static_cast<size_t>(tn - 1)], lerp3(t1_ant, t12_ant, static_cast<float>(tn - 1) / 11.0f));
        const V3 gp = tv + V3{s * 0.024f * h_sc, 0.0f, -0.006f * h_sc};
        chain.push_back({gp, 0.00115f * r_sc, j_th, j_th, 1.0f});
        emit_gang(gp, V3{0.0f, 1.0f, 0.0f}, 0.0025f * r_sc, 0.0039f * r_sc, 0.0023f * r_sc, j_th, j_th, 1.0f);
        // White & Gray Rami Communicantes bridging sympathetic chain ganglion to adjacent thoracic spinal root!
        const V3 drg_t = vert_canal(t_names[static_cast<size_t>(tn - 1)], lerp3(t1, t12, static_cast<float>(tn - 1) / 11.0f))
                         + V3{s * 0.022f * h_sc, -0.004f * h_sc, 0.001f * h_sc};
        emit_thor({{gp, 0.00062f * r_sc, j_th, j_th, 1.0f}, {drg_t, 0.00062f * r_sc, j_th, j_th, 1.0f}}, 5, 5, false, true, true);
        if (tn == 5) sym_t5 = gp;
        if (tn == 9) sym_t9 = gp;
        if (tn == 11) sym_t11 = gp;
        if (tn == 12) sym_t12 = gp;
      }
      for (int ln = 1; ln <= 4; ++ln) {
        const V3 lv = vert_ant(l_names[static_cast<size_t>(ln - 1)], lerp3(l1, l4, static_cast<float>(ln - 1) / 3.0f));
        const V3 gp = lv + V3{s * 0.022f * h_sc, 0.0f, 0.002f * h_sc};
        chain.push_back({gp, 0.00115f * r_sc, j_lu, j_lu, 1.0f});
        emit_gang(gp, V3{0.0f, 1.0f, 0.0f}, 0.0027f * r_sc, 0.0043f * r_sc, 0.0024f * r_sc, j_lu, j_lu, 1.0f);
        const V3 drg_l = vert_canal(l_names[static_cast<size_t>(ln - 1)], lerp3(l1, l4, static_cast<float>(ln - 1) / 3.0f))
                         + V3{s * (0.024f + 0.001f * static_cast<float>(ln - 1)) * h_sc, 0.0f, 0.002f * h_sc};
        emit_thor({{gp, 0.00065f * r_sc, j_lu, j_lu, 1.0f}, {drg_l, 0.00065f * r_sc, j_lu, j_lu, 1.0f}}, 5, 5, false, true, true);
      }
      for (int sn = 0; sn < 4; ++sn) {
        const float fs = static_cast<float>(sn) / 3.0f;
        const V3 gp = lerp3(sac_c + V3{s * 0.022f * h_sc, 0.032f * h_sc, 0.018f * h_sc},
                            gang_impar + V3{s * 0.008f * h_sc, 0.010f * h_sc, 0.002f * h_sc}, fs);
        chain.push_back({gp, 0.00105f * r_sc, j_pe, j_pe, 1.0f});
        emit_gang(gp, V3{0.0f, 1.0f, 0.0f}, 0.0021f * r_sc, 0.0032f * r_sc, 0.0019f * r_sc, j_pe, j_pe, 1.0f);
      }
      chain.push_back({gang_impar, 0.00095f * r_sc, j_pe, j_pe, 1.0f});
      emit_thor(chain, 64, 6, true, true, true);

      // Greater (T5-T9), Lesser (T10-T11) & Least (T12) Thoracic Splanchnic Nerves -> Celiac / Aorticorenal Ganglia!
      const V3 cel_s = (si == 0) ? celiac_l : celiac_r;
      const V3 aoren = l2_ant + V3{s * 0.018f * h_sc, 0.004f * h_sc, 0.012f * h_sc};
      emit_gang(aoren, V3{0.0f, 1.0f, 0.0f}, 0.0030f * r_sc, 0.0038f * r_sc, 0.0024f * r_sc, j_lu, j_lu, 1.0f);
      emit_thor({{sym_t5, 0.00085f * r_sc, j_th, j_th, 1.0f},
                 {lerp3(sym_t5, cel_s, 0.52f) + V3{-s * 0.004f * h_sc, 0.0f, 0.008f * h_sc}, 0.00095f * r_sc, j_th, j_lu, 0.6f},
                 {cel_s, 0.00100f * r_sc, j_lu, j_lu, 1.0f}}, 16, 5, true, true, true);
      emit_thor({{sym_t9, 0.00080f * r_sc, j_th, j_th, 1.0f}, {cel_s, 0.00090f * r_sc, j_lu, j_lu, 1.0f}}, 10, 5, true, true, true);
      emit_thor({{sym_t11, 0.00078f * r_sc, j_th, j_lu, 0.5f}, {aoren, 0.00085f * r_sc, j_lu, j_lu, 1.0f}}, 10, 5, true, true, true);
      emit_thor({{sym_t12, 0.00072f * r_sc, j_th, j_lu, 0.5f}, {aoren, 0.00080f * r_sc, j_lu, j_lu, 1.0f}}, 8, 5, true, true, true);

      // Bilateral Hypogastric Nerves -> Inferior Hypogastric (Pelvic) Plexus bridging directly onto live Bladder & Reproductive Viscera!
      V3 pelv_visc = sym_c + V3{s * 0.022f * h_sc, 0.022f * h_sc, -0.044f * h_sc};
      {
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, "Organ_UretersBladder", pelv_visc, 0.055f * h_sc, sn)) {
          pelv_visc = sn;
          res.bridged_live_pelvic_viscera = true;
        }
      }
      emit_thor({{shyp_hub, 0.00100f * r_sc, j_pe, j_pe, 1.0f},
                 {sac_c + V3{s * 0.026f * h_sc, 0.008f * h_sc, 0.032f * h_sc}, 0.00092f * r_sc, j_pe, j_pe, 1.0f},
                 {pelv_visc, 0.00082f * r_sc, j_pe, j_pe, 1.0f}}, 14, 5, true, true, true);
    }
  }

  // ============================================================================================
  // 4. COMPLETE LUMBOSACRAL PLEXUS (L1-S4): FEMORAL (STRICTLY LATERAL IN NAVEL!), SAPHENOUS,
  //    OBTURATOR, ILIOINGUINAL, LATERAL FEMORAL CUTANEOUS, SCIATIC -> TIBIAL / COMMON FIBULAR
  //    (DEEP & SUPERFICIAL) / SURAL, AND PUDENDAL NERVE (ALCOCK'S CANAL)!
  // ============================================================================================
  if (do_ls) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const uint8_t j_thg = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL    : RigJointId::ThighR);
      const uint8_t j_leg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_ft  = static_cast<uint8_t>((si == 0) ? RigJointId::FootL     : RigJointId::FootR);

      const V3 p_hp{rig.joints[j_thg].pivot[0], rig.joints[j_thg].pivot[1], rig.joints[j_thg].pivot[2]};
      const V3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
      const V3 p_ak{rig.joints[j_ft].pivot[0],  rig.joints[j_ft].pivot[1],  rig.joints[j_ft].pivot[2]};

      const PartBBox* bb_fib = get_bb(std::string("Fibula") + suf);
      const PartBBox* bb_fm1 = get_bb(std::string("FootMeta1") + suf);
      const PartBBox* bb_fm3 = get_bb(std::string("FootMeta3") + suf);
      const PartBBox* bb_fm5 = get_bb(std::string("FootMeta5") + suf);
      const PartBBox* bb_pel = get_bb(std::string("Pelvis") + suf);

      // Lumbar L1-L5 Dorsal Root Ganglia & Sacral S1-S3 Roots!
      const V3 rl1 = vert_canal("L1", l1) + V3{s * 0.024f * h_sc, 0.0f, 0.002f * h_sc};
      const V3 rl2 = vert_canal("L2", l2) + V3{s * 0.025f * h_sc, 0.0f, 0.002f * h_sc};
      const V3 rl3 = vert_canal("L3", lerp3(l2, l4, 0.5f)) + V3{s * 0.026f * h_sc, 0.0f, 0.002f * h_sc};
      const V3 rl4 = vert_canal("L4", l4) + V3{s * 0.027f * h_sc, 0.0f, 0.002f * h_sc};
      const V3 rl5 = vert_canal("L5", l5) + V3{s * 0.027f * h_sc, 0.0f, 0.000f};
      const V3 rs1 = sac_c + V3{s * 0.028f * h_sc, 0.026f * h_sc, 0.012f * h_sc};
      const V3 rs2 = sac_c + V3{s * 0.026f * h_sc, 0.006f * h_sc, 0.006f * h_sc};
      const V3 rs3 = sac_c + V3{s * 0.024f * h_sc, -0.014f * h_sc, 0.002f * h_sc};

      const std::array<V3, 5> lum_drg{rl1, rl2, rl3, rl4, rl5};
      for (const V3& dp : lum_drg) {
        emit_gang(dp, V3{s, -0.2f, 0.0f}, 0.0028f * r_sc, 0.0044f * r_sc, 0.0026f * r_sc, j_lu, j_lu, 1.0f);
      }

      // 4A. Lumbar Plexus Branches: Iliohypogastric/Ilioinguinal (L1) & Lateral Femoral Cutaneous (L2-L3 -> medial to ASIS!)
      const V3 asis_p = bb_pel
          ? V3{(s > 0.0f ? bb_pel->bmax.x : bb_pel->bmin.x) - s * 0.012f * h_sc,
               bb_pel->bmax.y - 0.042f * h_sc, bb_pel->bmax.z - 0.012f * h_sc}
          : (p_hp + V3{s * 0.026f * h_sc, 0.072f * h_sc, 0.054f * h_sc});
      emit_ls({{rl1, 0.00125f * r_sc, j_lu, j_pe, 0.6f},
               {asis_p + V3{-s * 0.008f * h_sc, 0.018f * h_sc, -0.012f * h_sc}, 0.00110f * r_sc, j_pe, j_pe, 1.0f},
               {sym_c + V3{s * 0.028f * h_sc, 0.024f * h_sc, 0.014f * h_sc}, 0.00085f * r_sc, j_pe, j_pe, 1.0f}}, 14, 5, true, true, true);
      emit_ls({{rl2, 0.00120f * r_sc, j_lu, j_pe, 0.6f},
               {asis_p + V3{-s * 0.010f * h_sc, -0.008f * h_sc, 0.004f * h_sc}, 0.00105f * r_sc, j_pe, j_thg, 0.5f},
               {lerp3(p_hp, p_kn, 0.42f) + V3{s * 0.020f * h_sc, 0.0f, 0.024f * h_sc}, 0.00075f * r_sc, j_thg, j_thg, 1.0f}}, 16, 5, true, true, true);

      // 4B. Femoral Nerve (L2-L4): strictly LATERAL to Femoral Artery (`NAVEL`) -> Quadriceps branches + Saphenous Nerve to medial ankle!
      const V3 fem_n_hub = lerp3(rl3, p_hp, 0.45f) + V3{s * 0.018f * h_sc, 0.018f * h_sc, 0.020f * h_sc};
      const V3 ing_n     = p_hp + V3{-s * 0.004f * h_sc, 0.020f * h_sc, 0.044f * h_sc};  // Strictly +12 mm LATERAL to Femoral Artery (`-s*0.016`)!
      emit_ls({{rl2, 0.0018f * r_sc, j_lu, j_pe, 0.6f}, {fem_n_hub, 0.0024f * r_sc, j_pe, j_lu, 0.6f}}, 8, 6, true, true, true);
      emit_ls({{rl3, 0.0020f * r_sc, j_lu, j_pe, 0.6f}, {fem_n_hub, 0.0026f * r_sc, j_pe, j_lu, 0.6f}}, 8, 6, true, true, true);
      emit_ls({{rl4, 0.0018f * r_sc, j_lu, j_pe, 0.6f}, {fem_n_hub, 0.0024f * r_sc, j_pe, j_lu, 0.6f}}, 8, 6, true, true, true);

      // Femoral Nerve -> Muscular Quadriceps fan + Saphenous Nerve descending through Hunter's Canal -> medial knee -> medial malleolus!
      const V3 saph_hi = lerp3(p_hp, p_kn, 0.22f) + V3{-s * 0.008f * h_sc, 0.0f, 0.036f * h_sc};
      const V3 saph_md = lerp3(p_hp, p_kn, 0.56f) + V3{-s * 0.018f * h_sc, 0.0f, 0.018f * h_sc};
      const V3 saph_kn = p_kn + V3{-s * 0.030f * h_sc, -0.004f * h_sc, -0.010f * h_sc};
      const V3 saph_ak = p_ak + V3{-s * 0.024f * h_sc, 0.006f * h_sc, 0.014f * h_sc};
      emit_ls({{fem_n_hub, 0.0031f * r_sc, j_pe, j_pe, 1.0f},
               {ing_n, 0.0030f * r_sc, j_pe, j_thg, 0.5f},
               {saph_hi, 0.0019f * r_sc, j_thg, j_thg, 1.0f},
               {saph_md, 0.0014f * r_sc, j_thg, j_thg, 1.0f},
               {saph_kn, 0.00115f * r_sc, j_thg, j_leg, 0.5f},
               {lerp3(p_kn, p_ak, 0.52f) + V3{-s * 0.024f * h_sc, 0.0f, 0.006f * h_sc}, 0.00095f * r_sc, j_leg, j_leg, 1.0f},
               {saph_ak, 0.00075f * r_sc, j_leg, j_ft, 0.5f}}, 38, 6, true, true, true);
      // Anterior Femoral Quadriceps Motor Branches (Rectus Femoris & Vastus Lateralis/Medialis!)
      emit_ls({{ing_n, 0.0019f * r_sc, j_thg, j_pe, 0.7f},
               {lerp3(p_hp, p_kn, 0.36f) + V3{s * 0.006f * h_sc, 0.0f, 0.036f * h_sc}, 0.0014f * r_sc, j_thg, j_thg, 1.0f},
               {lerp3(p_hp, p_kn, 0.66f) + V3{s * 0.008f * h_sc, 0.0f, 0.032f * h_sc}, 0.00090f * r_sc, j_thg, j_thg, 1.0f}}, 14, 6, true, true, true);

      // 4C. Obturator Nerve (L2-L4): descends medial to psoas -> Obturator Foramen -> medial adductor thigh!
      const V3 obt_for = sym_c + V3{s * 0.044f * h_sc, -0.018f * h_sc, -0.020f * h_sc};
      emit_ls({{rl3, 0.0014f * r_sc, j_lu, j_pe, 0.5f},
               {sac_c + V3{s * 0.046f * h_sc, 0.012f * h_sc, 0.026f * h_sc}, 0.0015f * r_sc, j_pe, j_pe, 1.0f},
               {obt_for, 0.00145f * r_sc, j_pe, j_thg, 0.6f},
               {lerp3(p_hp, p_kn, 0.38f) + V3{-s * 0.034f * h_sc, 0.0f, 0.004f * h_sc}, 0.00105f * r_sc, j_thg, j_thg, 1.0f}},
              18, 6, false, true, true);

      // 4D. Sacral Plexus (L4-S3) -> MASSIVE SCIATIC NERVE (flattened oval 11.5 mm band exiting Greater Sciatic Notch!)
      const V3 sci_ntch = sac_c + V3{s * 0.052f * h_sc, -0.026f * h_sc, -0.024f * h_sc};
      const V3 sci_glu  = p_hp + V3{-s * 0.020f * h_sc, -0.036f * h_sc, -0.038f * h_sc};
      const V3 sci_mid  = lerp3(p_hp, p_kn, 0.45f) + V3{-s * 0.006f * h_sc, 0.0f, -0.032f * h_sc};
      const V3 sci_bif  = lerp3(p_hp, p_kn, 0.78f) + V3{0.0f, 0.0f, -0.030f * h_sc};  // Popliteal apex bifurcation!

      // Lumbosacral Trunk (L4-L5) + S1/S2/S3 converging into Greater Sciatic Notch!
      emit_ls({{rl4, 0.0022f * r_sc, j_lu, j_pe, 0.5f}, {rl5, 0.0028f * r_sc, j_pe, j_lu, 0.7f}, {sci_ntch, 0.0034f * r_sc, j_pe, j_pe, 1.0f}}, 12, 6, true, true, true);
      emit_ls({{rs1, 0.0028f * r_sc, j_pe, j_pe, 1.0f}, {sci_ntch, 0.0034f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6, true, true, true);
      emit_ls({{rs2, 0.0024f * r_sc, j_pe, j_pe, 1.0f}, {sci_ntch, 0.0028f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6, true, true, true);
      emit_ls({{rs3, 0.0019f * r_sc, j_pe, j_pe, 1.0f}, {sci_ntch, 0.0022f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6, true, true, true);

      // Superior Gluteal Nerve curving posteriorly to Gluteus Medius/Minimus!
      emit_ls({{sci_ntch, 0.0016f * r_sc, j_pe, j_pe, 1.0f},
               {sac_c + V3{s * 0.068f * h_sc, 0.012f * h_sc, -0.052f * h_sc}, 0.00115f * r_sc, j_pe, j_pe, 1.0f}}, 10, 5, true, true, true);

      // Main Sciatic Nerve Trunk tapering smoothly into Popliteal apex bifurcation (ZERO blunt step!)
      emit_ls({{sci_ntch, 0.0043f * r_sc, j_pe, j_thg, 0.6f},
               {sci_glu, 0.0044f * r_sc, j_thg, j_pe, 0.8f},
               {sci_mid, 0.0040f * r_sc, j_thg, j_thg, 1.0f},
               {lerp3(sci_mid, sci_bif, 0.68f), 0.0036f * r_sc, j_thg, j_thg, 1.0f},
               {sci_bif, 0.0030f * r_sc, j_thg, j_leg, 0.8f}}, 28, 9, true, true, true, 1.22f);

      const V3 fm3_c = bb_fm3 ? bb_fm3->ctr : (p_ak + V3{0.0f, -0.048f * h_sc, 0.115f * h_sc});
      const V3 fm1_c = bb_fm1 ? bb_fm1->ctr : (fm3_c + V3{-s * 0.026f * h_sc, 0.0f, 0.010f * h_sc});
      const V3 fm5_c = bb_fm5 ? bb_fm5->ctr : (fm3_c + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});

      // 4E. Tibial Nerve (vertical through Popliteal Fossa -> deep posterior calf -> Tarsal Tunnel behind medial malleolus ->
      //     Medial & Lateral Plantar Nerves!)
      const V3 tib_kn  = p_kn + V3{0.0f, 0.0f, -0.036f * h_sc};
      const V3 tib_mid = lerp3(p_kn, p_ak, 0.48f) + V3{-s * 0.006f * h_sc, 0.0f, -0.028f * h_sc};
      const V3 tib_tt  = p_ak + V3{-s * 0.020f * h_sc, -0.010f * h_sc, -0.018f * h_sc};  // Tarsal Tunnel!
      const V3 pl_mid  = fm3_c + V3{-s * 0.008f * h_sc, -0.018f * h_sc, -0.016f * h_sc};
      emit_ls({{sci_bif, 0.00285f * r_sc, j_thg, j_leg, 0.6f},
               {tib_kn, 0.00260f * r_sc, j_thg, j_leg, 0.5f},
               {tib_mid, 0.00230f * r_sc, j_leg, j_leg, 1.0f},
               {tib_tt, 0.00195f * r_sc, j_leg, j_ft, 0.5f},
               {pl_mid, 0.00140f * r_sc, j_ft, j_ft, 1.0f},
               {fm1_c + V3{0.0f, -0.014f * h_sc, 0.028f * h_sc}, 0.00090f * r_sc, j_ft, j_ft, 1.0f}}, 32, 7, true, true, true);
      // Lateral Plantar Nerve!
      emit_ls({{tib_tt, 0.0014f * r_sc, j_ft, j_leg, 0.7f},
               {fm5_c + V3{-s * 0.006f * h_sc, -0.016f * h_sc, -0.024f * h_sc}, 0.0011f * r_sc, j_ft, j_ft, 1.0f},
               {fm5_c + V3{0.0f, -0.012f * h_sc, 0.022f * h_sc}, 0.00080f * r_sc, j_ft, j_ft, 1.0f}}, 12, 5, true, true, true);

      // 4F. Common Fibular (Peroneal) Nerve tightly hugging ACTUAL Fibular Neck surface (ZERO lateral spike!) -> Deep & Superficial Fibular!
      const std::string fib_nm = std::string("Fibula") + suf;
      const V3 fib_top_c = bb_fib
          ? V3{bb_fib->ctr.x, bb_fib->bmax.y - 0.032f * h_sc, bb_fib->ctr.z}
          : (lerp3(p_kn, p_ak, 0.14f) + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});
      const V3 fib_post = hug_surface(fib_nm, fib_top_c, fib_top_c + V3{s * 0.008f * h_sc, 0.010f * h_sc, -0.012f * h_sc}, 0.0032f);
      const V3 fib_lat  = hug_surface(fib_nm, fib_top_c, fib_top_c + V3{s * 0.014f * h_sc, -0.004f * h_sc, 0.000f}, 0.0032f);
      const V3 fib_ant  = hug_surface(fib_nm, fib_top_c, fib_top_c + V3{s * 0.006f * h_sc, -0.018f * h_sc, 0.012f * h_sc}, 0.0032f);
      // Deep Fibular Nerve (anterior compartment with Anterior Tibial A/V -> 1st dorsal toe webspace!)
      emit_ls({{sci_bif, 0.00235f * r_sc, j_thg, j_leg, 0.6f},
               {p_kn + V3{s * 0.022f * h_sc, -0.006f * h_sc, -0.024f * h_sc}, 0.00210f * r_sc, j_thg, j_leg, 0.5f},
               {fib_post, 0.00195f * r_sc, j_leg, j_leg, 1.0f},
               {fib_lat, 0.00180f * r_sc, j_leg, j_leg, 1.0f},
               {fib_ant, 0.00155f * r_sc, j_leg, j_leg, 1.0f},
               {lerp3(p_kn, p_ak, 0.56f) + V3{s * 0.014f * h_sc, 0.0f, 0.022f * h_sc}, 0.00125f * r_sc, j_leg, j_leg, 1.0f},
               {p_ak + V3{s * 0.004f * h_sc, 0.006f * h_sc, 0.030f * h_sc}, 0.00105f * r_sc, j_leg, j_ft, 0.5f},
               {fm1_c + V3{s * 0.010f * h_sc, 0.011f * h_sc, 0.022f * h_sc}, 0.00078f * r_sc, j_ft, j_ft, 1.0f}},
              34, 6, true, true, true);
      // Superficial Fibular Nerve (lateral peroneal compartment -> dorsal lateral foot!)
      emit_ls({{fib_ant, 0.00145f * r_sc, j_leg, j_leg, 1.0f},
               {lerp3(p_kn, p_ak, 0.58f) + V3{s * 0.025f * h_sc, 0.0f, 0.008f * h_sc}, 0.00120f * r_sc, j_leg, j_leg, 1.0f},
               {p_ak + V3{s * 0.018f * h_sc, 0.008f * h_sc, 0.022f * h_sc}, 0.00100f * r_sc, j_leg, j_ft, 0.5f},
               {fm3_c + V3{s * 0.010f * h_sc, 0.012f * h_sc, 0.024f * h_sc}, 0.00072f * r_sc, j_ft, j_ft, 1.0f}},
              20, 6, true, true, true);

      // 4G. Sural Sensory Nerve (posterior midline calf alongside Small Saphenous Vein -> behind lateral malleolus -> lateral foot!)
      emit_ls({{tib_kn + V3{0.0f, -0.016f * h_sc, -0.004f * h_sc}, 0.00115f * r_sc, j_leg, j_leg, 1.0f},
               {lerp3(p_kn, p_ak, 0.48f) + V3{s * 0.008f * h_sc, 0.0f, -0.040f * h_sc}, 0.00105f * r_sc, j_leg, j_leg, 1.0f},
               {p_ak + V3{s * 0.028f * h_sc, -0.004f * h_sc, -0.016f * h_sc}, 0.00095f * r_sc, j_leg, j_ft, 0.5f},
               {fm5_c + V3{s * 0.008f * h_sc, 0.004f * h_sc, 0.012f * h_sc}, 0.00072f * r_sc, j_ft, j_ft, 1.0f}},
              20, 5, true, true, true);

      // 4H. Pudendal Nerve (S2-S4): exits Greater Sciatic Notch -> loops around Ischial Spine -> Alcock's Canal -> Perineum!
      const V3 isch_sp = sac_c + V3{s * 0.048f * h_sc, -0.048f * h_sc, -0.014f * h_sc};
      const V3 alcock  = sym_c + V3{s * 0.036f * h_sc, -0.036f * h_sc, -0.034f * h_sc};
      const V3 perin   = sym_c + V3{s * 0.010f * h_sc, -0.026f * h_sc, -0.016f * h_sc};
      emit_ls({{rs2, 0.00125f * r_sc, j_pe, j_pe, 1.0f},
               {rs3, 0.00135f * r_sc, j_pe, j_pe, 1.0f},
               {isch_sp, 0.00130f * r_sc, j_pe, j_pe, 1.0f},
               {alcock, 0.00115f * r_sc, j_pe, j_pe, 1.0f},
               {perin, 0.00090f * r_sc, j_pe, j_pe, 1.0f}}, 16, 6, false, true, true);
    }
  }

  // Append non-empty nervous system layer meshes cleanly to `skel` (deterministic order for morph=1!)
  auto push_layer = [&](NerveMeshAccum& acc) {
    if (!acc.mesh.indices.empty()) {
      res.total_vertices_added += acc.mesh.positions.size() / 3u;
      res.total_triangles_added += acc.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc.mesh));
    }
  };
  push_layer(acc_cn);
  push_layer(acc_brach);
  push_layer(acc_thor);
  push_layer(acc_ls);
  push_layer(acc_gang);

  return res;
}

NervousContinuityReport audit_nervous_continuity(const ProceduralSkeleton& skel) {
  NervousContinuityReport rep{};
  auto find_part = [&](const std::string& nm) -> const ProceduralBoneMesh* {
    for (const auto& p : skel.parts) {
      if (p.name == nm) return &p;
    }
    return nullptr;
  };
  const auto* cn    = find_part("Nerves_CranialCN1To12");
  const auto* brach = find_part("Nerves_CervicalBrachialPlexus");
  const auto* thor  = find_part("Nerves_ThoracicAutonomic");
  const auto* ls    = find_part("Nerves_LumbosacralPelvic");

  if (cn) {
    if (const auto* bs = find_part("Organ_CerebellumBrainstem")) {
      rep.brainstem_cn_gap_mm = min_dist_between_parts_mm(*cn, *bs);
    }
    if (const auto* ht = find_part("Organ_HeartMyocardium")) {
      rep.vagus_heart_gap_mm = min_dist_between_parts_mm(*cn, *ht);
    }
  }
  if (brach) {
    if (const auto* di = find_part("Organ_Diaphragm")) {
      rep.phrenic_diaphragm_gap_mm = min_dist_between_parts_mm(*brach, *di);
    }
    if (const auto* hd = find_part("HandDistP3_L")) {
      rep.median_hand_reach_gap_mm = min_dist_between_parts_mm(*brach, *hd);
    }
  }
  if (thor) {
    if (const auto* bl = find_part("Organ_UretersBladder")) {
      rep.pelvic_bladder_gap_mm = min_dist_between_parts_mm(*thor, *bl);
    }
  }
  if (ls) {
    if (const auto* fm = find_part("FootMeta1_L")) {
      rep.tibial_foot_reach_gap_mm = min_dist_between_parts_mm(*ls, *fm);
    }
    // Measure full vertical span of lumbosacral/sciatic/tibial axis from lumbar roots to plantar foot
    const size_t nv = ls->positions.size() / 3u;
    float y_min = 1e9f, y_max = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float y = ls->positions[i * 3u + 1u];
      y_min = std::min(y_min, y);
      y_max = std::max(y_max, y);
    }
    if (y_max > y_min) rep.sciatic_span_mm = (y_max - y_min) * 1000.0f;
  }
  return rep;
}

}  // namespace bs::anatomy
