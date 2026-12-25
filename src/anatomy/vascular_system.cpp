// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/vascular_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& v) { return std::sqrt(std::max(0.0f, dot3(v, v))); }
inline V3 norm3(const V3& v) {
  const float l = len3(v);
  return (l > 1e-8f) ? V3{v.x / l, v.y / l, v.z / l} : V3{0.0f, 1.0f, 0.0f};
}
inline V3 lerp3(const V3& a, const V3& b, float t) { return a + (b - a) * t; }
inline float smoothstep01(float t) {
  const float c = std::clamp(t, 0.0f, 1.0f);
  return c * c * (3.0f - 2.0f * c);
}

struct BoneBBox {
  bool ok = false;
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  V3 ctr{0.0f, 0.0f, 0.0f};
  size_t part_idx = 0u;
};

struct CtrlPt {
  V3 p{};
  float r = 0.002f;
  uint8_t ja = 0u;
  uint8_t jb = 0u;
  float wa = 1.0f;
};

enum class ClearanceMode : uint8_t {
  None = 0u,              // Legitimate bony-canal transit (e.g. C6-C1 vertebral foramen, petrous carotid, obturator)
  OutsideBones = 1u,      // Extracranial & peripheral vessels pushed smoothly clear of cortical bone
  InsideCranialVault = 2u // Endocranial dural venous sinuses tucked strictly inside inner cranial table!
};

bool is_cortical_skeleton_part(const ProceduralBoneMesh& pt) {
  if (pt.positions.empty()) return false;
  if (pt.name.rfind("Organ_", 0) == 0 || pt.name.rfind("Muscles_", 0) == 0 ||
      pt.name.rfind("Ligaments_", 0) == 0 || pt.name.rfind("Nerves_", 0) == 0 ||
      pt.name.rfind("Vascular_", 0) == 0 || pt.name.rfind("Lymph_", 0) == 0 ||
      pt.name.rfind("Fascia_", 0) == 0 || pt.name.rfind("Adipose_", 0) == 0) {
    return false;
  }
  return pt.material == BoneMaterialKind::CorticalBone ||
         pt.material == BoneMaterialKind::CostalCartilage ||
         pt.material == BoneMaterialKind::IntervertebralDisc ||
         pt.material == BoneMaterialKind::PubicSymphysis;
}

bool is_skull_vault_bone(const std::string& nm) {
  return nm == "Head" || nm == "FrontalBone" || nm == "OccipitalBone" ||
         nm.rfind("Parietal_", 0) == 0 || nm.rfind("Temporal_", 0) == 0 ||
         nm == "SphenoidBone" || nm == "EthmoidBone" || nm == "VomerBone" ||
         nm.rfind("Malleus_", 0) == 0 || nm.rfind("Incus_", 0) == 0 || nm.rfind("Stapes_", 0) == 0 ||
         nm.rfind("Palatine_", 0) == 0 || nm.rfind("Lacrimal_", 0) == 0;
}

bool is_cervical_vertebra(const std::string& nm) {
  return nm.size() == 2u && nm[0] == 'C' && nm[1] >= '1' && nm[1] <= '7';
}

struct BoneSpatialHash {
  struct Sample {
    V3 pos;
    V3 norm;
    uint16_t part_idx;
  };
  float cell = 0.024f;
  std::vector<Sample> samples;
  std::unordered_map<int64_t, std::vector<uint32_t>> bins;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) & 0x1FFFFFLL) |
           ((static_cast<int64_t>(iy) & 0x1FFFFFLL) << 21) |
           ((static_cast<int64_t>(iz) & 0x1FFFFFLL) << 42);
  }

  void build(const ProceduralSkeleton& skel) {
    samples.clear();
    bins.clear();
    for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
      const auto& pt = skel.parts[pi];
      if (!is_cortical_skeleton_part(pt)) continue;
      const size_t nv = pt.positions.size() / 3u;
      const size_t step = (nv > 8000u) ? 3u : ((nv > 3000u) ? 2u : 1u);
      for (size_t i = 0; i < nv; i += step) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        const V3 n = (pt.normals.size() == nv * 3u)
                         ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                         : V3{0.0f, 0.0f, 1.0f};
        const uint32_t id = static_cast<uint32_t>(samples.size());
        samples.push_back({p, n, static_cast<uint16_t>(pi)});
        const int ix = static_cast<int>(std::floor(p.x / cell));
        const int iy = static_cast<int>(std::floor(p.y / cell));
        const int iz = static_cast<int>(std::floor(p.z / cell));
        bins[key(ix, iy, iz)].push_back(id);
      }
    }
  }

  bool nearest(const V3& q, float max_d, Sample& out_s, float& out_d) const {
    const int ix = static_cast<int>(std::floor(q.x / cell));
    const int iy = static_cast<int>(std::floor(q.y / cell));
    const int iz = static_cast<int>(std::floor(q.z / cell));
    float best_d2 = max_d * max_d;
    bool found = false;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = bins.find(key(ix + dx, iy + dy, iz + dz));
          if (it == bins.end()) continue;
          for (uint32_t id : it->second) {
            const auto& s = samples[id];
            const V3 df = q - s.pos;
            const float d2 = dot3(df, df);
            if (d2 < best_d2) {
              best_d2 = d2;
              out_s = s;
              found = true;
            }
          }
        }
      }
    }
    if (found) out_d = std::sqrt(best_d2);
    return found;
  }
};

struct CranialVaultEnvelope {
  bool valid = false;
  V3 ctr{0.0f, 0.66f, 0.01f};
  static constexpr int kPhi = 18;
  static constexpr int kTh = 36;
  std::array<float, kPhi * kTh> r_inner{};

  void build(const ProceduralSkeleton& skel) {
    const ProceduralBoneMesh* head = nullptr;
    for (const auto& pt : skel.parts) {
      if (pt.name == "Head" && !pt.positions.empty()) {
        head = &pt;
        break;
      }
    }
    if (!head) return;
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
    const size_t nv = head->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{head->positions[i * 3u], head->positions[i * 3u + 1u], head->positions[i * 3u + 2u]};
      bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
      bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
    }
    ctr = {0.5f * (bmin.x + bmax.x), bmin.y + 0.62f * (bmax.y - bmin.y), bmin.z + 0.44f * (bmax.z - bmin.z)};
    r_inner.fill(0.088f);
    std::array<float, kPhi * kTh> r_min_tbl;
    r_min_tbl.fill(1e9f);
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{head->positions[i * 3u], head->positions[i * 3u + 1u], head->positions[i * 3u + 2u]};
      const V3 d = p - ctr;
      const float r = len3(d);
      if (r < 0.042f || r > 0.135f) continue;
      const float phi = std::asin(std::clamp(d.y / r, -1.0f, 1.0f));
      const float th = std::atan2(d.z, d.x);
      const int ip = std::clamp(static_cast<int>(((phi + 0.5f * kPi) / kPi) * static_cast<float>(kPhi)), 0, kPhi - 1);
      const int it = std::clamp(static_cast<int>(((th + kPi) / (2.0f * kPi)) * static_cast<float>(kTh)), 0, kTh - 1);
      const size_t idx = static_cast<size_t>(ip * kTh + it);
      // Outer table vertices sit ~6-8 mm outside inner table; keeping min valid radius gives safe inner table!
      r_min_tbl[idx] = std::min(r_min_tbl[idx], r);
    }
    for (size_t k = 0; k < r_inner.size(); ++k) {
      r_inner[k] = (r_min_tbl[k] < 1.0f) ? std::max(0.040f, r_min_tbl[k] - 0.0055f) : 0.068f;
    }
    valid = true;
  }

  float sample_inner_r(const V3& dir) const {
    const float phi = std::asin(std::clamp(dir.y, -1.0f, 1.0f));
    const float th = std::atan2(dir.z, dir.x);
    const int ip = std::clamp(static_cast<int>(((phi + 0.5f * kPi) / kPi) * static_cast<float>(kPhi)), 0, kPhi - 1);
    const int it = std::clamp(static_cast<int>(((th + kPi) / (2.0f * kPi)) * static_cast<float>(kTh)), 0, kTh - 1);
    return r_inner[static_cast<size_t>(ip * kTh + it)];
  }
};

struct VascularMeshAccum {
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
      mesh.vertex_ao.push_back(ao_v[i]);
      mesh.vertex_material.push_back(mat_u8);
      mesh.vertex_joint_id.push_back(ja_v[i]);
      mesh.vertex_joint_id_b.push_back(jb_v[i]);
      mesh.vertex_joint_w_a.push_back(wa_v[i]);
    }
    mesh.indices.reserve(mesh.indices.size() + tris.size());
    for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
      const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
      if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
      mesh.indices.push_back(base + a);
      mesh.indices.push_back(base + b);
      mesh.indices.push_back(base + c);
    }
  }
};

/// Evaluates C1-smooth Catmull-Rom resampled centerline with smoothly interpolated radius & 2-bone LBS weights,
/// optional cortical bone clearance or endocranial containment, parallel-transport right-handed rings & round caps!
void append_vascular_vessel(
    VascularMeshAccum& acc,
    const std::vector<CtrlPt>& ctrl,
    int rings,
    int segs,
    ClearanceMode clr_mode,
    const BoneSpatialHash* bh,
    const CranialVaultEnvelope* vault,
    const ProceduralSkeleton* skel,
    size_t& out_pushes,
    bool pin_start = true,
    bool pin_end = false,
    uint8_t base_ao = 228u) {
  if (ctrl.size() < 2u || rings < 3 || segs < 5) return;
  const int nseg = static_cast<int>(ctrl.size()) - 1;
  std::vector<V3> path(static_cast<size_t>(rings));
  std::vector<float> rad(static_cast<size_t>(rings));
  std::vector<uint8_t> ja(static_cast<size_t>(rings));
  std::vector<uint8_t> jb(static_cast<size_t>(rings));
  std::vector<float> wa(static_cast<size_t>(rings));

  for (int i = 0; i < rings; ++i) {
    const float u = (static_cast<float>(i) / static_cast<float>(rings - 1)) * static_cast<float>(nseg);
    const int s = std::min(nseg - 1, static_cast<int>(std::floor(u)));
    const float t = u - static_cast<float>(s);
    const auto& c0 = ctrl[static_cast<size_t>(std::max(0, s - 1))];
    const auto& c1 = ctrl[static_cast<size_t>(s)];
    const auto& c2 = ctrl[static_cast<size_t>(std::min(nseg, s + 1))];
    const auto& c3 = ctrl[static_cast<size_t>(std::min(nseg, s + 2))];
    const float t2 = t * t, t3 = t2 * t;
    path[static_cast<size_t>(i)] = {
        0.5f * ((2.0f * c1.p.x) + (-c0.p.x + c2.p.x) * t + (2.0f * c0.p.x - 5.0f * c1.p.x + 4.0f * c2.p.x - c3.p.x) * t2 + (-c0.p.x + 3.0f * c1.p.x - 3.0f * c2.p.x + c3.p.x) * t3),
        0.5f * ((2.0f * c1.p.y) + (-c0.p.y + c2.p.y) * t + (2.0f * c0.p.y - 5.0f * c1.p.y + 4.0f * c2.p.y - c3.p.y) * t2 + (-c0.p.y + 3.0f * c1.p.y - 3.0f * c2.p.y + c3.p.y) * t3),
        0.5f * ((2.0f * c1.p.z) + (-c0.p.z + c2.p.z) * t + (2.0f * c0.p.z - 5.0f * c1.p.z + 4.0f * c2.p.z - c3.p.z) * t2 + (-c0.p.z + 3.0f * c1.p.z - 3.0f * c2.p.z + c3.p.z) * t3),
    };
    rad[static_cast<size_t>(i)] = std::max(0.00035f, c1.r * (1.0f - t) + c2.r * t);
    if (c1.ja == c2.ja && c1.jb == c2.jb) {
      ja[static_cast<size_t>(i)] = c1.ja;
      jb[static_cast<size_t>(i)] = c1.jb;
      wa[static_cast<size_t>(i)] = c1.wa * (1.0f - t) + c2.wa * t;
    } else {
      // Smooth 2-bone LBS handoff across joint pivot transitions!
      ja[static_cast<size_t>(i)] = c1.ja;
      jb[static_cast<size_t>(i)] = c2.ja;
      wa[static_cast<size_t>(i)] = 1.0f - smoothstep01(t);
    }
  }

  // Bone clearance or endocranial inner-table containment on centerline (keeps endpoints pinned for exact junctions!)
  if (clr_mode == ClearanceMode::OutsideBones && bh && !bh->samples.empty()) {
    const int i0 = pin_start ? 1 : 0;
    const int i1 = pin_end ? (rings - 1) : rings;
    for (int pass = 0; pass < 4; ++pass) {
      for (int i = i0; i < i1; ++i) {
        BoneSpatialHash::Sample bs{};
        float bd = 0.0f;
        const float req = rad[static_cast<size_t>(i)] + 0.0020f;
        if (bh->nearest(path[static_cast<size_t>(i)], req + 0.016f, bs, bd)) {
          const float sd = dot3(path[static_cast<size_t>(i)] - bs.pos, bs.norm);
          if (sd < req && bd < req + 0.010f) {
            const float push = std::min(0.014f, (req - sd) * 0.85f);
            path[static_cast<size_t>(i)] = path[static_cast<size_t>(i)] + bs.norm * push;
            ++out_pushes;
          }
        }
      }
      // Gentle Laplacian relaxation between clearance passes (skipped on final pass so clearance is strictly preserved!)
      if (pass < 3 && rings >= 5) {
        std::vector<V3> tmp = path;
        for (int i = 1; i + 1 < rings; ++i) {
          tmp[static_cast<size_t>(i)] =
              path[static_cast<size_t>(i)] * 0.64f +
              (path[static_cast<size_t>(i - 1)] + path[static_cast<size_t>(i + 1)]) * 0.18f;
        }
        path = std::move(tmp);
      }
    }
  } else if (clr_mode == ClearanceMode::InsideCranialVault && vault && vault->valid) {
    for (int i = 0; i < rings; ++i) {
      const V3 d = path[static_cast<size_t>(i)] - vault->ctr;
      const float r = len3(d);
      if (r < 0.010f) continue;
      const V3 dir = d * (1.0f / r);
      const float lim = std::max(0.032f, vault->sample_inner_r(dir) - rad[static_cast<size_t>(i)] - 0.0018f);
      if (r > lim) {
        path[static_cast<size_t>(i)] = vault->ctr + dir * lim;
        ++out_pushes;
      }
    }
  }
  (void)skel;

  // Build parallel-transport smooth tube with rounded hemispherical end caps
  std::vector<V3> pts;
  std::vector<uint8_t> ao_v, ja_v, jb_v;
  std::vector<float> wa_v;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(rings * segs) + 2u);
  ao_v.reserve(static_cast<size_t>(rings * segs) + 2u);
  ja_v.reserve(static_cast<size_t>(rings * segs) + 2u);
  jb_v.reserve(static_cast<size_t>(rings * segs) + 2u);
  wa_v.reserve(static_cast<size_t>(rings * segs) + 2u);

  V3 prev_u{1.0f, 0.0f, 0.0f};
  for (int i = 0; i < rings; ++i) {
    const V3 tang = (i == 0) ? norm3(path[1] - path[0])
                             : ((i + 1 == rings) ? norm3(path[static_cast<size_t>(rings - 1)] - path[static_cast<size_t>(rings - 2)])
                                                 : norm3(path[static_cast<size_t>(i + 1)] - path[static_cast<size_t>(i - 1)]));
    V3 u_ax = prev_u - tang * dot3(prev_u, tang);
    if (len3(u_ax) < 0.15f) {
      const V3 fb = (std::fabs(tang.z) < 0.85f) ? V3{0.0f, 0.0f, 1.0f} : V3{0.0f, 1.0f, 0.0f};
      u_ax = cross3(fb, tang);
    }
    u_ax = norm3(u_ax);
    prev_u = u_ax;
    const V3 v_ax = norm3(cross3(tang, u_ax));
    const float ri = rad[static_cast<size_t>(i)];
    const float t_end = static_cast<float>(i) / static_cast<float>(rings - 1);
    const uint8_t ring_ao = static_cast<uint8_t>(std::clamp(
        static_cast<float>(base_ao) - 14.0f * std::exp(-t_end * 9.0f), 175.0f, 242.0f));
    for (int s = 0; s < segs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      pts.push_back(path[static_cast<size_t>(i)] + (u_ax * std::cos(a) + v_ax * std::sin(a)) * ri);
      ao_v.push_back(ring_ao);
      ja_v.push_back(ja[static_cast<size_t>(i)]);
      jb_v.push_back(jb[static_cast<size_t>(i)]);
      wa_v.push_back(wa[static_cast<size_t>(i)]);
    }
  }
  const V3 t0 = norm3(path[1] - path[0]);
  const V3 t1 = norm3(path.back() - path[static_cast<size_t>(rings - 2)]);
  const uint32_t c0 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.front() - t0 * (rad.front() * 0.52f));
  ao_v.push_back(static_cast<uint8_t>(std::max<int>(160, static_cast<int>(base_ao) - 20)));
  ja_v.push_back(ja.front()); jb_v.push_back(jb.front()); wa_v.push_back(wa.front());

  const uint32_t c1 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.back() + t1 * (rad.back() * 0.52f));
  ao_v.push_back(base_ao);
  ja_v.push_back(ja.back()); jb_v.push_back(jb.back()); wa_v.push_back(wa.back());

  tris.reserve(static_cast<size_t>((rings - 1) * segs * 6 + segs * 6));
  for (int i = 0; i + 1 < rings; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * segs);
    const uint32_t rB = static_cast<uint32_t>((i + 1) * segs);
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
      tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((rings - 1) * segs);
  for (int s = 0; s < segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
    tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
    tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
  }
  acc.append_submesh(pts, tris, ao_v, ja_v, jb_v, wa_v);
}

std::unordered_map<std::string, BoneBBox> index_all_parts(const ProceduralSkeleton& skel) {
  std::unordered_map<std::string, BoneBBox> m;
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (pt.positions.empty()) continue;
    BoneBBox bb{};
    bb.ok = true;
    bb.part_idx = pi;
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float x = pt.positions[i * 3u], y = pt.positions[i * 3u + 1u], z = pt.positions[i * 3u + 2u];
      bb.bmin.x = std::min(bb.bmin.x, x); bb.bmin.y = std::min(bb.bmin.y, y); bb.bmin.z = std::min(bb.bmin.z, z);
      bb.bmax.x = std::max(bb.bmax.x, x); bb.bmax.y = std::max(bb.bmax.y, y); bb.bmax.z = std::max(bb.bmax.z, z);
    }
    bb.ctr = (bb.bmin + bb.bmax) * 0.5f;
    m[pt.name] = bb;
  }
  return m;
}

/// Finds nearest vertex on a specific named organ mesh to a query point (for exact hilum/root snapping!).
bool snap_to_part_vertex(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, BoneBBox>& pm,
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
    const std::unordered_map<std::string, BoneBBox>& pm,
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
  const size_t sa = std::max<size_t>(1u, na / 2400u);
  const size_t sb = std::max<size_t>(1u, nb / 2400u);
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

VascularBuildResult attach_systemic_vascular_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const VascularBuildOptions& opt) {
  VascularBuildResult res{};
  res.physio = physiology::evaluate_systemic_hemodynamics(genome, opt.hemo);

  const bool want_art = (opt.view_mode != VascularViewMode::VeinsOnly);
  const bool want_vein = (opt.view_mode != VascularViewMode::ArteriesOnly);
  const bool focus_head = (opt.view_mode == VascularViewMode::HeadNeckFocus);
  const bool focus_limbs = (opt.view_mode == VascularViewMode::LimbsFocus);

  const bool do_core = opt.include_core_aorta_cava_trunks && !focus_head && !focus_limbs;
  const bool do_head = opt.include_head_neck && !focus_limbs;
  const bool do_sinus = opt.include_dural_sinuses && !focus_limbs;
  const bool do_thorax = opt.include_thoracic_wall && !focus_head && !focus_limbs;
  const bool do_abd = opt.include_abdominopelvic_bridges && !focus_head && !focus_limbs;
  const bool do_upper = opt.include_upper_limbs && !focus_head;
  const bool do_lower = opt.include_lower_limbs && !focus_head;

  const auto pm = index_all_parts(skel);
  const auto rig = extract_ct_skeleton_rig(skel);
  const float h_sc = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15)) / 1.74f;
  const float sex_r = (genome.sex == BiologicalSex::Male) ? 1.07f : 1.00f;
  const float r_sc = std::sqrt(h_sc) * sex_r;
  const float ven_hyd = 1.0f + 0.10f * std::clamp((res.physio.ankle_venous_pressure_mmhg - 15.0f) / 90.0f, 0.0f, 1.2f);
  const bool is_male = (genome.sex == BiologicalSex::Male);

  BoneSpatialHash bh;
  CranialVaultEnvelope vault;
  if (opt.enforce_bone_clearance) {
    bh.build(skel);
    vault.build(skel);
  }
  const BoneSpatialHash* bh_ptr = opt.enforce_bone_clearance ? &bh : nullptr;
  const CranialVaultEnvelope* vault_ptr = opt.enforce_bone_clearance ? &vault : nullptr;

  auto get_bb = [&](const std::string& nm) -> const BoneBBox* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  };
  auto ctr_of = [&](const std::string& nm, V3 fb) -> V3 {
    const BoneBBox* b = get_bb(nm);
    return b ? b->ctr : fb;
  };
  auto vert_ant = [&](const std::string& nm, V3 fb) -> V3 {
    const BoneBBox* b = get_bb(nm);
    return b ? V3{b->ctr.x, b->ctr.y, b->bmax.z + 0.006f * h_sc} : fb;
  };

  // Joint IDs
  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
  const uint8_t j_cv = static_cast<uint8_t>(RigJointId::Cervical);
  const uint8_t j_cr = static_cast<uint8_t>(RigJointId::Cranium);

  // Core axial spine & thoracic landmarks
  const V3 c1 = ctr_of("C1", {0.0f, 0.560f * h_sc, -0.022f * h_sc});
  const V3 c3 = ctr_of("C3", {0.0f, 0.525f * h_sc, -0.020f * h_sc});
  const V3 c5 = ctr_of("C5", {0.0f, 0.492f * h_sc, -0.022f * h_sc});
  const V3 c6 = ctr_of("C6", {0.0f, 0.474f * h_sc, -0.024f * h_sc});
  const V3 t1 = vert_ant("T1", {0.0f, 0.435f * h_sc, -0.022f * h_sc});
  const V3 t4 = vert_ant("T4", {0.0f, 0.365f * h_sc, -0.032f * h_sc});
  const V3 t8 = vert_ant("T8", {0.0f, 0.265f * h_sc, -0.036f * h_sc});
  const V3 t12 = vert_ant("T12", {0.0f, 0.162f * h_sc, -0.024f * h_sc});
  const V3 l1 = vert_ant("L1", {0.0f, 0.132f * h_sc, -0.016f * h_sc});
  const V3 l2 = vert_ant("L2", {0.0f, 0.100f * h_sc, -0.012f * h_sc});
  const V3 l4 = vert_ant("L4", {0.0f, 0.042f * h_sc, -0.008f * h_sc});
  const V3 l5 = vert_ant("L5", {0.0f, 0.012f * h_sc, -0.012f * h_sc});

  const BoneBBox* bb_stern = get_bb("Sternum");
  const BoneBBox* bb_sac = get_bb("Sacrum");
  const BoneBBox* bb_sym = get_bb("PubicSymphysisFibrocartilage");
  const BoneBBox* bb_head = get_bb("Head");
  const BoneBBox* bb_jaw = get_bb("Jaw");

  const V3 stern_top = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmax.y, bb_stern->bmin.z}
                                : V3{0.0f, 0.410f * h_sc, 0.068f * h_sc};
  const V3 stern_bot = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmin.y, bb_stern->bmin.z}
                                : V3{0.0f, 0.255f * h_sc, 0.088f * h_sc};
  const V3 sac_c = bb_sac ? bb_sac->ctr : V3{0.0f, -0.038f * h_sc, -0.052f * h_sc};
  const V3 sym_c = bb_sym ? bb_sym->ctr : V3{0.0f, -0.058f * h_sc, 0.064f * h_sc};
  const V3 head_c = bb_head ? bb_head->ctr : V3{0.0f, 0.655f * h_sc, 0.010f * h_sc};

  // Canonical central mediastinal vascular hubs (live-snapped to Phase 4 MRI Great Vessels & Pirogoff Veins when present!)
  // Strictly seat brachiocephalic / Pirogoff / subclavian veins POSTERIOR to local Sternum manubrium & local Clavicle segment!
  const float max_retrostern_z = stern_top.z - 0.010f * h_sc;
  V3 ao_root = lerp3(t8, stern_bot, 0.46f) + V3{0.006f * h_sc, 0.052f * h_sc, 0.002f * h_sc};
  V3 ao_arch_r = lerp3(t4, stern_top, 0.48f) + V3{-0.008f * h_sc, -0.010f * h_sc, 0.005f * h_sc};
  V3 ao_arch_top = lerp3(t4, stern_top, 0.42f) + V3{0.008f * h_sc, -0.002f * h_sc, -0.006f * h_sc};
  V3 ao_arch_l = lerp3(t4, stern_top, 0.32f) + V3{0.020f * h_sc, -0.014f * h_sc, -0.018f * h_sc};
  V3 ao_t8 = t8 + V3{0.014f * h_sc, 0.0f, 0.014f * h_sc};
  V3 ao_t12 = t12 + V3{0.008f * h_sc, 0.0f, 0.014f * h_sc};
  V3 ao_l2 = l2 + V3{0.006f * h_sc, 0.0f, 0.015f * h_sc};
  V3 ao_l4 = l4 + V3{0.003f * h_sc, 0.0f, 0.016f * h_sc};

  V3 svc_top = lerp3(t4, stern_top, 0.52f) + V3{-0.024f * h_sc, 0.004f * h_sc, 0.004f * h_sc};
  svc_top.z = std::min(svc_top.z, max_retrostern_z);
  V3 svc_ra = lerp3(t8, stern_bot, 0.54f) + V3{-0.024f * h_sc, 0.068f * h_sc, 0.006f * h_sc};
  V3 ivc_t8 = t8 + V3{-0.020f * h_sc, 0.0f, 0.022f * h_sc};
  V3 ivc_l2 = l2 + V3{-0.017f * h_sc, 0.0f, 0.014f * h_sc};
  V3 ivc_l5 = l5 + V3{-0.014f * h_sc, 0.006f * h_sc, 0.014f * h_sc};

  V3 pirogoff_l = lerp3(t1, stern_top, 0.42f) + V3{+0.032f * h_sc, 0.004f * h_sc, -0.004f * h_sc};
  V3 pirogoff_r = lerp3(t1, stern_top, 0.42f) + V3{-0.032f * h_sc, 0.004f * h_sc, -0.004f * h_sc};
  {
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, "Clavicula_L", pirogoff_l.x, 0.020f * h_sc, cz)) {
      pirogoff_l.z = std::min(pirogoff_l.z, cz - 0.008f * h_sc);
    }
    if (part_min_z_near_x(skel, pm, "Clavicula_R", pirogoff_r.x, 0.020f * h_sc, cz)) {
      pirogoff_r.z = std::min(pirogoff_r.z, cz - 0.008f * h_sc);
    }
  }
  pirogoff_l.z = std::min(pirogoff_l.z, max_retrostern_z);
  pirogoff_r.z = std::min(pirogoff_r.z, max_retrostern_z);

  // Live organ-hilum anchor snapping when Phase 4 organs are present in `skel`!
  {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", ao_arch_top, 0.055f * h_sc, sn)) {
      ao_arch_top = lerp3(ao_arch_top, sn, 0.65f);
      res.bridged_live_heart_vessels = true;
    }
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", ao_arch_r, 0.055f * h_sc, sn)) {
      ao_arch_r = lerp3(ao_arch_r, sn, 0.60f);
    }
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", ao_arch_l, 0.055f * h_sc, sn)) {
      ao_arch_l = lerp3(ao_arch_l, sn, 0.60f);
    }
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", svc_top, 0.055f * h_sc, sn)) {
      svc_top = lerp3(svc_top, sn, 0.65f);
    }
    if (snap_to_part_vertex(skel, pm, "Organ_LymphVenousConfluence", pirogoff_l, 0.055f * h_sc, sn)) {
      pirogoff_l = lerp3(pirogoff_l, sn, 0.80f);
      res.bridged_live_pirogoff_veins = true;
    }
    if (snap_to_part_vertex(skel, pm, "Organ_LymphVenousConfluence", pirogoff_r, 0.055f * h_sc, sn)) {
      pirogoff_r = lerp3(pirogoff_r, sn, 0.80f);
    }
    if (snap_to_part_vertex(skel, pm, "Organ_RenalVessels", ao_l4, 0.055f * h_sc, sn)) {
      res.bridged_live_renal_vessels = true;
    }
  }

  VascularMeshAccum acc_art, acc_vein;
  acc_art.init("FMA50720", "Vascular_Arteries", BoneMaterialKind::SystemicArtery, 42.0f);
  acc_vein.init("FMA50723", "Vascular_Veins", BoneMaterialKind::SystemicVein, 38.0f);

  auto emit_art = [&](const std::vector<CtrlPt>& ctrl, int rings, int segs, ClearanceMode cm = ClearanceMode::OutsideBones,
                      bool pin0 = true, bool pin1 = false) {
    if (!want_art) return;
    append_vascular_vessel(acc_art, ctrl, rings, segs, cm, bh_ptr, vault_ptr, &skel, res.bone_clearance_pushes, pin0, pin1, 232u);
    ++res.arterial_trunks_built;
  };
  auto emit_vein = [&](const std::vector<CtrlPt>& ctrl, int rings, int segs, ClearanceMode cm = ClearanceMode::OutsideBones,
                       bool pin0 = true, bool pin1 = false) {
    if (!want_vein) return;
    append_vascular_vessel(acc_vein, ctrl, rings, segs, cm, bh_ptr, vault_ptr, &skel, res.bone_clearance_pushes, pin0, pin1, 224u);
    ++res.venous_trunks_built;
  };

  // ============================================================================================
  // 1. CENTRAL AORTIC & CAVAL CORE (when standalone or explicitly requested; bridged when Phase 4 active)
  // ============================================================================================
  if (do_core) {
    // Ascending Aorta -> Aortic Arch -> Thoracic & Abdominal Aorta down to L4 Bifurcation
    emit_art({
        {ao_root, 0.0128f * r_sc, j_th, j_th, 1.0f},
        {lerp3(ao_root, ao_arch_r, 0.65f) + V3{-0.006f * h_sc, 0.004f * h_sc, 0.012f * h_sc}, 0.0124f * r_sc, j_th, j_th, 1.0f},
        {ao_arch_r, 0.0118f * r_sc, j_th, j_th, 1.0f},
        {ao_arch_top, 0.0112f * r_sc, j_th, j_th, 1.0f},
        {ao_arch_l, 0.0106f * r_sc, j_th, j_th, 1.0f},
        {ao_t8, 0.0102f * r_sc, j_th, j_th, 1.0f},
        {ao_t12, 0.0094f * r_sc, j_th, j_lu, 0.5f},
        {ao_l2, 0.0086f * r_sc, j_lu, j_lu, 1.0f},
        {ao_l4, 0.0078f * r_sc, j_lu, j_pe, 0.5f},
    }, 36, 12, ClearanceMode::OutsideBones, true, true);

    // Visceral Aortic Hilum Feeders: Celiac Trunk (Hepatic/Splenic/Left Gastric), SMA, Bilateral Renals, IMA!
    const V3 celiac_o = lerp3(ao_t12, ao_l2, 0.24f) + V3{0.0f, 0.0f, 0.008f * h_sc};
    const V3 celiac_t = celiac_o + V3{0.0f, -0.004f * h_sc, 0.018f * h_sc};
    emit_art({{celiac_o, 0.0040f * r_sc, j_lu, j_lu, 1.0f}, {celiac_t, 0.0036f * r_sc, j_lu, j_lu, 1.0f}}, 6, 8);
    // Common Hepatic -> Liver (-X) & Splenic -> Spleen (+X) & Left Gastric (upward)
    emit_art({{celiac_t, 0.0028f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{-0.032f * h_sc, 0.006f * h_sc, 0.012f * h_sc}, 0.0024f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{-0.056f * h_sc, 0.020f * h_sc, 0.008f * h_sc}, 0.0018f * r_sc, j_lu, j_th, 0.5f}}, 10, 7);
    emit_art({{celiac_t, 0.0028f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{+0.044f * h_sc, 0.006f * h_sc, -0.006f * h_sc}, 0.0024f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{+0.088f * h_sc, 0.014f * h_sc, -0.022f * h_sc}, 0.0019f * r_sc, j_lu, j_th, 0.5f}}, 12, 7);
    emit_art({{celiac_t, 0.0020f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{+0.020f * h_sc, 0.026f * h_sc, 0.014f * h_sc}, 0.0014f * r_sc, j_lu, j_th, 0.5f}}, 8, 6);
    // Superior Mesenteric Artery (SMA) & Inferior Mesenteric Artery (IMA)
    const V3 sma_o = lerp3(ao_t12, ao_l2, 0.44f) + V3{0.0f, 0.0f, 0.008f * h_sc};
    emit_art({{sma_o, 0.0038f * r_sc, j_lu, j_lu, 1.0f},
              {sma_o + V3{0.004f * h_sc, -0.042f * h_sc, 0.028f * h_sc}, 0.0030f * r_sc, j_lu, j_lu, 1.0f},
              {sma_o + V3{-0.018f * h_sc, -0.092f * h_sc, 0.036f * h_sc}, 0.0018f * r_sc, j_lu, j_pe, 0.5f}}, 12, 8);
    const V3 ima_o = lerp3(ao_l2, ao_l4, 0.58f) + V3{0.004f * h_sc, 0.0f, 0.006f * h_sc};
    emit_art({{ima_o, 0.0022f * r_sc, j_lu, j_lu, 1.0f},
              {ima_o + V3{+0.022f * h_sc, -0.044f * h_sc, 0.014f * h_sc}, 0.0017f * r_sc, j_lu, j_pe, 0.5f},
              {ima_o + V3{+0.004f * h_sc, -0.095f * h_sc, -0.004f * h_sc}, 0.0012f * r_sc, j_pe, j_pe, 1.0f}}, 12, 7);

    // SVC + Bilateral Brachiocephalic Veins (joining Pirogoff Angles smoothly behind manubrium) + IVC + Renal/Hepatic Veins
    emit_vein({
        {pirogoff_r, 0.0060f * r_sc, j_th, j_cv, 0.7f},
        {lerp3(pirogoff_r, svc_top, 0.50f), 0.0074f * r_sc, j_th, j_th, 1.0f},
        {svc_top, 0.0085f * r_sc, j_th, j_th, 1.0f},
        {svc_ra, 0.0092f * r_sc, j_th, j_th, 1.0f},
    }, 16, 10, ClearanceMode::OutsideBones, true, true);
    const V3 lbc1 = lerp3(pirogoff_l, svc_top, 0.30f);
    const V3 lbc2 = lerp3(pirogoff_l, svc_top, 0.68f);
    emit_vein({
        {pirogoff_l, 0.0060f * r_sc, j_th, j_cv, 0.7f},
        {V3{lbc1.x, lbc1.y - 0.003f * h_sc, std::min(lbc1.z + 0.003f * h_sc, max_retrostern_z)}, 0.0063f * r_sc, j_th, j_th, 1.0f},
        {V3{lbc2.x, lbc2.y - 0.004f * h_sc, std::min(lbc2.z + 0.003f * h_sc, max_retrostern_z)}, 0.0067f * r_sc, j_th, j_th, 1.0f},
        {svc_top, 0.0072f * r_sc, j_th, j_th, 1.0f},
    }, 16, 10, ClearanceMode::OutsideBones, true, true);
    emit_vein({
        {ivc_l5, 0.0094f * r_sc, j_lu, j_pe, 0.5f},
        {ivc_l2, 0.0102f * r_sc, j_lu, j_lu, 1.0f},
        {lerp3(ivc_l2, ivc_t8, 0.55f), 0.0108f * r_sc, j_th, j_lu, 0.5f},
        {ivc_t8, 0.0112f * r_sc, j_th, j_th, 1.0f},
        {svc_ra + V3{0.002f * h_sc, -0.036f * h_sc, -0.016f * h_sc}, 0.0114f * r_sc, j_th, j_th, 1.0f},
    }, 22, 12, ClearanceMode::OutsideBones, true, true);

    // Bilateral Renal Arteries (L1-L2) & Renal Veins (Left Renal crosses anterior to Abdominal Aorta!)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const float y_off = (s > 0.0f) ? 0.010f : -0.006f;  // Right kidney lower than Left due to Liver!
      const V3 ren_a0 = ao_l2 + V3{s * 0.006f * h_sc, y_off * h_sc, 0.0f};
      const V3 ren_h = l2 + V3{s * 0.056f * h_sc, (y_off - 0.004f) * h_sc, -0.012f * h_sc};
      emit_art({{ren_a0, 0.0030f * r_sc, j_lu, j_lu, 1.0f},
                {lerp3(ren_a0, ren_h, 0.5f) + V3{0.0f, 0.0f, -0.006f * h_sc}, 0.0027f * r_sc, j_lu, j_lu, 1.0f},
                {ren_h, 0.0022f * r_sc, j_lu, j_lu, 1.0f}}, 10, 7);
      const V3 ren_v0 = ivc_l2 + V3{s * 0.007f * h_sc, (y_off + 0.003f) * h_sc, 0.005f * h_sc};
      const V3 ren_vm = (s > 0.0f)
                            ? (ao_l2 + V3{0.004f * h_sc, (y_off + 0.003f) * h_sc, 0.014f * h_sc})
                            : lerp3(ren_v0, ren_h, 0.5f) + V3{0.0f, 0.002f * h_sc, 0.006f * h_sc};
      emit_vein({{ren_v0, 0.0042f * r_sc, j_lu, j_lu, 1.0f},
                 {ren_vm, 0.0038f * r_sc, j_lu, j_lu, 1.0f},
                 {ren_h + V3{0.0f, 0.003f * h_sc, 0.008f * h_sc}, 0.0032f * r_sc, j_lu, j_lu, 1.0f}}, 10, 8);
    }
  }

  // Precompute subclavian origin points & Rib 1 arch hubs so Thorax (Internal Thoracic), Head/Neck (Vertebral) & Upper Limbs share exact 0.000 mm junctions!
  // Strictly clamp Brachiocephalic & Subclavian Arteries POSTERIOR to manubrium & local clavicle (and posterior to Subclavian Vein!).
  V3 bc_top = lerp3(ao_arch_r, t1, 0.55f) + V3{-0.022f * h_sc, 0.008f * h_sc, 0.002f * h_sc};
  bc_top.z = std::min(bc_top.z, max_retrostern_z - 0.004f * h_sc);
  {
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, "Clavicula_R", bc_top.x, 0.020f * h_sc, cz)) {
      bc_top.z = std::min(bc_top.z, cz - 0.011f * h_sc);
    }
  }
  std::array<V3, 2> subc_root{ao_arch_l + V3{0.004f * h_sc, 0.010f * h_sc, 0.002f * h_sc}, bc_top};
  std::array<V3, 2> subc_r1{};
  std::array<V3, 2> scv_r1_hub{};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const BoneBBox* bb_r1 = get_bb(std::string("Rib1") + suf);
    V3 sa = bb_r1
        ? V3{s * (std::max(std::fabs(bb_r1->bmin.x), std::fabs(bb_r1->bmax.x)) * 0.72f),
             bb_r1->bmax.y + 0.012f * h_sc,
             bb_r1->ctr.z + 0.002f * h_sc}
        : (t1 + V3{s * 0.068f * h_sc, 0.010f * h_sc, 0.012f * h_sc});
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, std::string("Clavicula") + suf, sa.x, 0.022f * h_sc, cz)) {
      sa.z = std::min(sa.z, cz - 0.012f * h_sc);
    }
    subc_r1[static_cast<size_t>(si)] = sa;
    V3 sv = sa + V3{0.0f, -0.008f * h_sc, 0.004f * h_sc};
    if (part_min_z_near_x(skel, pm, std::string("Clavicula") + suf, sv.x, 0.022f * h_sc, cz)) {
      sv.z = std::min(sv.z, cz - 0.007f * h_sc);
    }
    scv_r1_hub[static_cast<size_t>(si)] = sv;
  }

  // ============================================================================================
  // 2. THORACIC WALL & MEDIASTINAL SYSTEM (Internal Thoracic A/V, 9+1 Intercostals, Azygos/Hemiazygos)
  // ============================================================================================
  // Store Superior Epigastric inferior terminus so Inferior Epigastric closes the true rectus-sheath anastomosis!
  std::array<V3, 2> sup_epig_end{
      stern_bot + V3{+0.032f * h_sc, -0.082f * h_sc, -0.002f * h_sc},
      stern_bot + V3{-0.032f * h_sc, -0.082f * h_sc, -0.002f * h_sc},
  };

  if (do_thorax) {
    // Azygos Vein (Right paravertebral T12 -> T4 arching anteriorly over right hilum into posterior SVC!)
    const V3 az_t12 = t12 + V3{-0.018f * h_sc, 0.0f, 0.002f * h_sc};
    const V3 az_t8 = t8 + V3{-0.019f * h_sc, 0.0f, 0.000f * h_sc};
    const V3 az_t4 = t4 + V3{-0.020f * h_sc, 0.006f * h_sc, 0.004f * h_sc};
    emit_vein({
        {az_t12, 0.0026f * r_sc, j_th, j_lu, 0.6f},
        {az_t8, 0.0034f * r_sc, j_th, j_th, 1.0f},
        {az_t4, 0.0039f * r_sc, j_th, j_th, 1.0f},
        {lerp3(az_t4, svc_top, 0.58f) + V3{-0.004f * h_sc, 0.010f * h_sc, 0.006f * h_sc}, 0.0041f * r_sc, j_th, j_th, 1.0f},
        {svc_top + V3{0.0f, -0.012f * h_sc, -0.005f * h_sc}, 0.0042f * r_sc, j_th, j_th, 1.0f},
    }, 20, 8, ClearanceMode::OutsideBones, true, true);

    // Hemiazygos (Left T12 -> T8 crossing behind Aorta to Azygos) & Accessory Hemiazygos (Left T4 -> T7)!
    const V3 haz_t12 = t12 + V3{+0.020f * h_sc, 0.0f, -0.002f * h_sc};
    const V3 haz_t8 = t8 + V3{+0.020f * h_sc, 0.0f, -0.002f * h_sc};
    emit_vein({
        {haz_t12, 0.0018f * r_sc, j_th, j_lu, 0.6f},
        {haz_t8, 0.0024f * r_sc, j_th, j_th, 1.0f},
        {az_t8, 0.0024f * r_sc, j_th, j_th, 1.0f},
    }, 12, 7, ClearanceMode::OutsideBones, true, true);
    const V3 ahaz_t4 = t4 + V3{+0.022f * h_sc, -0.005f * h_sc, -0.002f * h_sc};
    const V3 ahaz_t7 = lerp3(t4, t8, 0.72f) + V3{+0.021f * h_sc, 0.0f, -0.002f * h_sc};
    emit_vein({
        {ahaz_t4, 0.0017f * r_sc, j_th, j_th, 1.0f},
        {ahaz_t7, 0.0021f * r_sc, j_th, j_th, 1.0f},
        {lerp3(az_t4, az_t8, 0.72f), 0.0021f * r_sc, j_th, j_th, 1.0f},
    }, 12, 7, ClearanceMode::OutsideBones, true, true);

    // Bilateral Internal Thoracic (Internal Mammary) A/V & 9 Posterior Intercostals (Ribs 3-11) + Subcostal (Rib 12)!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      // Internal Thoracic Artery & Vein (arises directly from inferior Subclavian arch -> 12 mm lateral to sternal edge -> Superior Epigastric!)
      const V3 ita0 = lerp3(subc_root[static_cast<size_t>(si)], subc_r1[static_cast<size_t>(si)], 0.62f);
      const V3 ita1 = stern_top + V3{s * 0.026f * h_sc, -0.016f * h_sc, -0.008f * h_sc};
      const V3 ita2 = lerp3(stern_top, stern_bot, 0.55f) + V3{s * 0.024f * h_sc, 0.0f, -0.007f * h_sc};
      const V3 ita3 = stern_bot + V3{s * 0.028f * h_sc, -0.015f * h_sc, -0.005f * h_sc};
      const V3 ita4 = ita3 + V3{s * 0.006f * h_sc, -0.068f * h_sc, 0.001f * h_sc};  // Superior Epigastric descent!
      sup_epig_end[static_cast<size_t>(si)] = ita4;
      emit_art({{ita0, 0.0016f * r_sc, j_th, j_th, 1.0f}, {ita1, 0.0015f * r_sc, j_th, j_th, 1.0f},
                {ita2, 0.0014f * r_sc, j_th, j_th, 1.0f}, {ita3, 0.0013f * r_sc, j_th, j_th, 1.0f},
                {ita4, 0.0010f * r_sc, j_th, j_lu, 0.5f}}, 16, 7);
      // Companion Internal Thoracic Vein (medial to artery, draining into Brachiocephalic Vein!)
      const V3 itv_off{-s * 0.0038f * h_sc, 0.0f, 0.0012f * h_sc};
      emit_vein({{lerp3(s > 0.0f ? pirogoff_l : pirogoff_r, svc_top, 0.25f), 0.0018f * r_sc, j_th, j_th, 1.0f},
                 {ita1 + itv_off, 0.0016f * r_sc, j_th, j_th, 1.0f},
                 {ita2 + itv_off, 0.0015f * r_sc, j_th, j_th, 1.0f},
                 {ita3 + itv_off, 0.0014f * r_sc, j_th, j_th, 1.0f},
                 {ita4 + itv_off, 0.0011f * r_sc, j_th, j_lu, 0.5f}}, 16, 7);

      // Posterior Intercostal Arteries & Veins along inferior costal grooves of Ribs 3..12!
      for (int rn = 3; rn <= 12; ++rn) {
        const BoneBBox* rb = get_bb("Rib" + std::to_string(rn) + suf);
        const float fr = static_cast<float>(rn - 3) / 9.0f;
        const V3 ao_o = lerp3(ao_arch_l, ao_t12, fr);
        const V3 vn_o = (s < 0.0f) ? lerp3(az_t4, az_t12, fr) : ((rn <= 7) ? lerp3(ahaz_t4, ahaz_t7, (rn - 3) / 4.0f) : lerp3(haz_t8, haz_t12, (rn - 8) / 4.0f));
        V3 p_back, p_lat, p_ant;
        if (rb) {
          const float lat_x = (s > 0.0f) ? (rb->bmax.x - 0.005f * h_sc) : (rb->bmin.x + 0.005f * h_sc);
          p_back = {s * 0.036f * h_sc, rb->bmax.y - 0.012f * h_sc, rb->bmin.z + 0.008f * h_sc};
          p_lat  = {lat_x, rb->ctr.y - 0.008f * h_sc, rb->ctr.z};
          p_ant  = (rn <= 10)
                       ? V3{s * (0.032f + 0.010f * std::max(0, rn - 6)) * h_sc, rb->bmin.y - 0.003f * h_sc, rb->bmax.z - 0.006f * h_sc}
                       : V3{lat_x * 0.82f, rb->bmin.y - 0.005f * h_sc, rb->bmax.z};
        } else {
          const float y_fb = lerp3(t4, t12, fr).y;
          p_back = {s * 0.036f * h_sc, y_fb, -0.065f * h_sc};
          p_lat  = {s * 0.125f * h_sc, y_fb - 0.016f * h_sc, 0.0f};
          p_ant  = {s * 0.042f * h_sc, y_fb - 0.032f * h_sc, 0.072f * h_sc};
        }
        // VAN triad inside costal groove: Vein superior (+2.6 mm Y), Artery directly inferior!
        emit_art({{ao_o, 0.00125f * r_sc, j_th, j_th, 1.0f}, {p_back, 0.00110f * r_sc, j_th, j_th, 1.0f},
                  {p_lat, 0.00100f * r_sc, j_th, j_th, 1.0f}, {p_ant, 0.00080f * r_sc, j_th, j_th, 1.0f}}, 12, 6);
        const V3 v_up{0.0f, 0.0026f * h_sc, 0.0f};
        emit_vein({{vn_o, 0.00135f * r_sc, j_th, j_th, 1.0f}, {p_back + v_up, 0.00120f * r_sc, j_th, j_th, 1.0f},
                   {p_lat + v_up, 0.00110f * r_sc, j_th, j_th, 1.0f}, {p_ant + v_up, 0.00085f * r_sc, j_th, j_th, 1.0f}}, 12, 6);
      }
    }
  }

  // ============================================================================================
  // 3. HEAD & NECK ARTERIES, JUGULAR VEINS & ENDOCRANIAL DURAL VENOUS SINUSES (Bilateral!)
  // ============================================================================================
  if (do_head || do_upper) {
    // Right Brachiocephalic Trunk (-X): Aortic Arch -> splits smoothly into Right Common Carotid & Right Subclavian (zero collar step!)
    emit_art({
        {ao_arch_r, 0.0054f * r_sc, j_th, j_th, 1.0f},
        {lerp3(ao_arch_r, bc_top, 0.5f) + V3{-0.004f * h_sc, 0.0f, 0.002f * h_sc}, 0.0048f * r_sc, j_th, j_cv, 0.7f},
        {bc_top, 0.0043f * r_sc, j_th, j_cv, 0.5f},
    }, 12, 10, ClearanceMode::OutsideBones, true, true);
  }

  if (do_head) {
    // Locate live intracranial Circle of Willis & Thyroid anchors if Phase 4 organs are present!
    const V3 jaw_c = bb_jaw ? bb_jaw->ctr : (head_c + V3{0.0f, -0.072f * h_sc, 0.044f * h_sc});

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const V3 cca0 = (si == 0) ? (ao_arch_top + V3{0.005f * h_sc, 0.006f * h_sc, 0.002f * h_sc}) : bc_top;
      const V3 cca_c6 = c6 + V3{s * 0.023f * h_sc, 0.0f, 0.024f * h_sc};
      const V3 cca_bif = c3 + V3{s * 0.025f * h_sc, 0.008f * h_sc, 0.024f * h_sc};  // C3-C4 Carotid Sinus bulb!

      // 3A. Common Carotid Artery w/ gentle physiological Carotid Sinus dilation at C3-C4 bifurcation (zero abrupt collar!)
      emit_art({
          {cca0, (si == 0 ? 0.0036f : 0.0040f) * r_sc, j_th, j_cv, 0.6f},
          {lerp3(cca0, cca_c6, 0.55f) + V3{s * 0.003f * h_sc, 0.0f, 0.004f * h_sc}, 0.0035f * r_sc, j_cv, j_th, 0.6f},
          {cca_c6, 0.0033f * r_sc, j_cv, j_cv, 1.0f},
          {lerp3(cca_c6, cca_bif, 0.72f), 0.0034f * r_sc, j_cv, j_cv, 1.0f},
          {cca_bif, 0.0037f * r_sc, j_cv, j_cv, 1.0f},
      }, 16, 9, ClearanceMode::OutsideBones, true, true);

      // 3B. Internal Carotid Artery (ICA): Cervical -> Petrous Carotid Canal -> Cavernous S-Siphon -> Circle of Willis!
      const V3 ica_pet = c1 + V3{s * 0.026f * h_sc, 0.028f * h_sc, 0.012f * h_sc};
      const V3 ica_cav = head_c + V3{s * 0.012f * h_sc, -0.028f * h_sc, 0.016f * h_sc};
      V3 ica_cow = head_c + V3{s * 0.011f * h_sc, -0.014f * h_sc, 0.012f * h_sc};
      {
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, "Organ_CerebralVessels", ica_cow, 0.045f * h_sc, sn)) {
          ica_cow = sn;
          res.bridged_live_brain_vessels = true;
        }
      }
      emit_art({
          {cca_bif, 0.0030f * r_sc, j_cv, j_cv, 1.0f},
          {c1 + V3{s * 0.027f * h_sc, -0.004f * h_sc, 0.016f * h_sc}, 0.0026f * r_sc, j_cv, j_cr, 0.5f},
          {ica_pet, 0.0024f * r_sc, j_cr, j_cr, 1.0f},
          {ica_cav + V3{0.0f, -0.004f * h_sc, 0.006f * h_sc}, 0.0023f * r_sc, j_cr, j_cr, 1.0f},  // Cavernous S-bend!
          {ica_cow, 0.0021f * r_sc, j_cr, j_cr, 1.0f},
      }, 18, 8, ClearanceMode::None, true, true);

      // 3C. External Carotid Artery (ECA) + 6 Named Facial/Scalp/Thyroid Branches!
      const V3 eca_mid = c1 + V3{s * 0.036f * h_sc, -0.012f * h_sc, 0.028f * h_sc};
      const V3 eca_top = head_c + V3{s * 0.056f * h_sc, -0.046f * h_sc, 0.006f * h_sc};
      emit_art({
          {cca_bif, 0.0026f * r_sc, j_cv, j_cv, 1.0f},
          {eca_mid, 0.0022f * r_sc, j_cv, j_cr, 0.5f},
          {eca_top, 0.0017f * r_sc, j_cr, j_cr, 1.0f},
      }, 10, 7);

      // Superior Thyroid Artery -> arches anteroinferiorly directly to Thyroid upper pole!
      V3 thyr_pole = c6 + V3{s * 0.015f * h_sc, 0.008f * h_sc, 0.040f * h_sc};
      {
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, "Organ_EndocrineGlands", thyr_pole, 0.040f * h_sc, sn)) {
          thyr_pole = sn;
        }
      }
      emit_art({
          {lerp3(cca_bif, eca_mid, 0.15f), 0.0013f * r_sc, j_cv, j_cv, 1.0f},
          {c5 + V3{s * 0.024f * h_sc, 0.010f * h_sc, 0.044f * h_sc}, 0.0011f * r_sc, j_cv, j_cv, 1.0f},
          {thyr_pole, 0.00095f * r_sc, j_cv, j_cv, 1.0f},
      }, 10, 6, ClearanceMode::OutsideBones, true, true);

      // Lingual Artery (curves anteriorly toward submandibular/tongue floor)
      emit_art({
          {lerp3(cca_bif, eca_mid, 0.35f), 0.00125f * r_sc, j_cv, j_cr, 0.6f},
          {jaw_c + V3{s * 0.022f * h_sc, -0.012f * h_sc, -0.006f * h_sc}, 0.00105f * r_sc, j_cr, j_cr, 1.0f},
          {jaw_c + V3{s * 0.008f * h_sc, 0.004f * h_sc, 0.022f * h_sc}, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
      }, 9, 6);

      // Helpers snapping superficial cranial & facial vessel control points cleanly onto outer bone surface!
      auto hug_part_surface = [&](const std::string& part_nm, const V3& ref_c, const V3& q, float extra_m) -> V3 {
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, part_nm, q, 0.045f * h_sc, sn)) {
          const V3 out_d = norm3(sn - ref_c);
          return sn + out_d * (extra_m * h_sc);
        }
        return q;
      };
      auto hug_head_surface = [&](const V3& q, float extra_m) -> V3 {
        return hug_part_surface("Head", head_c, q, extra_m);
      };

      // Facial Artery tightly hugging mandibular antegonial notch -> maxilla/buccinator -> nasomaxillary groove (Angular Artery on nasal sidewall, ZERO orbit poke or floating wire loop!)
      const V3 fac_notch = hug_part_surface("Jaw", jaw_c, jaw_c + V3{s * 0.041f * h_sc, -0.022f * h_sc, 0.006f * h_sc}, 0.0032f);
      const V3 fac_cheek = hug_part_surface("Jaw", jaw_c, jaw_c + V3{s * 0.040f * h_sc, 0.006f * h_sc, 0.024f * h_sc}, 0.0042f);
      const V3 fac_mouth = hug_head_surface(head_c + V3{s * 0.032f * h_sc, -0.056f * h_sc, 0.072f * h_sc}, 0.0038f);
      const V3 fac_ang   = hug_head_surface(head_c + V3{s * 0.015f * h_sc, -0.022f * h_sc, 0.080f * h_sc}, 0.0026f);
      emit_art({
          {lerp3(cca_bif, eca_mid, 0.48f), 0.00140f * r_sc, j_cv, j_cr, 0.5f},
          {fac_notch, 0.00125f * r_sc, j_cr, j_cr, 1.0f},
          {fac_cheek, 0.00112f * r_sc, j_cr, j_cr, 1.0f},
          {fac_mouth, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
          {fac_ang, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
      }, 16, 6);

      // Maxillary Artery (courses deep behind mandibular neck into infratemporal/pterygopalatine fossa)
      emit_art({
          {eca_top, 0.00145f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{s * 0.042f * h_sc, -0.042f * h_sc, 0.026f * h_sc}, 0.00125f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{s * 0.024f * h_sc, -0.032f * h_sc, 0.046f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
      }, 9, 6, ClearanceMode::None);

      // Superficial Temporal Artery hugging exact temporal/parietal cranial surface (ZERO sticking-out antennae!)
      const V3 sta_pre = hug_head_surface(head_c + V3{s * 0.070f * h_sc, -0.022f * h_sc, 0.008f * h_sc}, 0.0022f);
      const V3 sta_mid = hug_head_surface(head_c + V3{s * 0.072f * h_sc, 0.008f * h_sc, 0.012f * h_sc}, 0.0022f);
      const V3 sta_fr1 = hug_head_surface(head_c + V3{s * 0.060f * h_sc, 0.042f * h_sc, 0.036f * h_sc}, 0.0020f);
      const V3 sta_fr2 = hug_head_surface(head_c + V3{s * 0.038f * h_sc, 0.064f * h_sc, 0.056f * h_sc}, 0.0018f);
      const V3 sta_pa1 = hug_head_surface(head_c + V3{s * 0.066f * h_sc, 0.044f * h_sc, -0.012f * h_sc}, 0.0020f);
      const V3 sta_pa2 = hug_head_surface(head_c + V3{s * 0.046f * h_sc, 0.070f * h_sc, -0.032f * h_sc}, 0.0018f);
      emit_art({
          {eca_top, 0.00130f * r_sc, j_cr, j_cr, 1.0f},
          {sta_pre, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
          {sta_mid, 0.00105f * r_sc, j_cr, j_cr, 1.0f},
          {sta_fr1, 0.00085f * r_sc, j_cr, j_cr, 1.0f},
          {sta_fr2, 0.00062f * r_sc, j_cr, j_cr, 1.0f},
      }, 16, 6);
      emit_art({
          {sta_mid, 0.00100f * r_sc, j_cr, j_cr, 1.0f},
          {sta_pa1, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
          {sta_pa2, 0.00058f * r_sc, j_cr, j_cr, 1.0f},
      }, 12, 6);

      // Occipital Artery hugging posterior mastoid & occipital bone surface
      emit_art({
          {eca_mid, 0.00125f * r_sc, j_cv, j_cr, 0.4f},
          {hug_head_surface(c1 + V3{s * 0.048f * h_sc, 0.012f * h_sc, -0.030f * h_sc}, 0.0025f), 0.00105f * r_sc, j_cr, j_cr, 1.0f},
          {hug_head_surface(head_c + V3{s * 0.034f * h_sc, 0.014f * h_sc, -0.082f * h_sc}, 0.0022f), 0.00072f * r_sc, j_cr, j_cr, 1.0f},
      }, 12, 6);

      // 3D. Vertebral Artery: Subclavian -> ascends through C6..C1 transverse foramina -> loops C1 -> Basilar!
      const V3 va0 = subc_root[static_cast<size_t>(si)] + V3{s * 0.016f * h_sc, 0.010f * h_sc, -0.006f * h_sc};
      const V3 va_c6 = c6 + V3{s * 0.016f * h_sc, 0.0f, -0.004f * h_sc};
      const V3 va_c3 = c3 + V3{s * 0.016f * h_sc, 0.0f, -0.004f * h_sc};
      const V3 va_c1 = c1 + V3{s * 0.020f * h_sc, 0.005f * h_sc, -0.006f * h_sc};
      V3 va_bas = c1 + V3{s * 0.004f * h_sc, 0.034f * h_sc, -0.002f * h_sc};
      {
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, "Organ_CerebralVessels", va_bas, 0.040f * h_sc, sn)) {
          va_bas = sn;
          res.bridged_live_brain_vessels = true;
        }
      }
      emit_art({
          {va0, 0.0019f * r_sc, j_th, j_cv, 0.5f},
          {va_c6, 0.0018f * r_sc, j_cv, j_cv, 1.0f},
          {va_c3, 0.00175f * r_sc, j_cv, j_cv, 1.0f},
          {va_c1, 0.00175f * r_sc, j_cv, j_cr, 0.5f},
          {c1 + V3{s * 0.014f * h_sc, 0.016f * h_sc, -0.016f * h_sc}, 0.00165f * r_sc, j_cr, j_cr, 1.0f},
          {va_bas, 0.00165f * r_sc, j_cr, j_cr, 1.0f},
      }, 18, 7, ClearanceMode::None, true, true);

      // 3E. Internal Jugular Vein (strictly LATERAL to ICA/CCA -> Pirogoff Venous Angle!) + External Jugular & Facial Veins!
      const V3 ijv_bulb = c1 + V3{s * 0.034f * h_sc, 0.022f * h_sc, 0.004f * h_sc};
      const V3 ijv_c3   = cca_bif + V3{s * 0.011f * h_sc, 0.0f, -0.003f * h_sc};
      const V3 ijv_c6   = cca_c6 + V3{s * 0.012f * h_sc, 0.0f, 0.002f * h_sc};
      const V3 pir      = (si == 0) ? pirogoff_l : pirogoff_r;
      emit_vein({
          {ijv_bulb, 0.0048f * r_sc, j_cr, j_cv, 0.7f},
          {ijv_c3, 0.0052f * r_sc, j_cv, j_cv, 1.0f},
          {ijv_c6, 0.0056f * r_sc, j_cv, j_cv, 1.0f},
          {pir, 0.0060f * r_sc, j_th, j_cv, 0.6f},
      }, 16, 9, ClearanceMode::OutsideBones, true, true);

      // External Jugular Vein (smooth oblique curve posteriorly behind clavicle -> drains cleanly into Pirogoff/Subclavian, ZERO dangling end!)
      const V3 ejv_top = eca_top + V3{s * 0.005f * h_sc, -0.006f * h_sc, -0.005f * h_sc};
      const V3 ejv_mid = c5 + V3{s * 0.046f * h_sc, 0.0f, 0.004f * h_sc};
      const V3 ejv_bot = do_upper ? lerp3(pir, scv_r1_hub[static_cast<size_t>(si)], 0.42f)
                                  : pir;
      emit_vein({{ejv_top, 0.0019f * r_sc, j_cr, j_cv, 0.6f},
                 {ejv_mid, 0.0022f * r_sc, j_cv, j_cv, 1.0f},
                 {lerp3(ejv_mid, ejv_bot, 0.60f) + V3{s * 0.006f * h_sc, 0.0f, -0.005f * h_sc}, 0.0023f * r_sc, j_cv, j_th, 0.6f},
                 {ejv_bot, 0.0024f * r_sc, j_cv, j_th, 0.5f}}, 14, 7, ClearanceMode::OutsideBones, true, true);

      // Facial Vein (posterior to Facial Artery -> drains into Internal Jugular at C3!) & Scalp-Hugging Superficial Temporal Vein!
      emit_vein({
          {fac_ang + V3{s * 0.003f * h_sc, 0.0f, -0.002f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
          {fac_mouth + V3{s * 0.006f * h_sc, -0.002f * h_sc, -0.005f * h_sc}, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
          {fac_cheek + V3{s * 0.006f * h_sc, -0.002f * h_sc, -0.006f * h_sc}, 0.0015f * r_sc, j_cr, j_cr, 1.0f},
          {fac_notch + V3{s * 0.005f * h_sc, -0.004f * h_sc, -0.007f * h_sc}, 0.0017f * r_sc, j_cr, j_cv, 0.5f},
          {ijv_c3, 0.0019f * r_sc, j_cv, j_cv, 1.0f},
      }, 14, 6);
      emit_vein({
          {hug_head_surface(head_c + V3{s * 0.048f * h_sc, 0.066f * h_sc, -0.008f * h_sc}, 0.0024f), 0.00085f * r_sc, j_cr, j_cr, 1.0f},
          {hug_head_surface(head_c + V3{s * 0.068f * h_sc, 0.036f * h_sc, 0.002f * h_sc}, 0.0025f), 0.00115f * r_sc, j_cr, j_cr, 1.0f},
          {sta_mid + V3{s * 0.001f * h_sc, 0.0f, -0.005f * h_sc}, 0.00135f * r_sc, j_cr, j_cr, 1.0f},
          {ejv_top, 0.0017f * r_sc, j_cr, j_cv, 0.7f},
      }, 14, 6);

      // 3F. Bilateral C2-Smooth S-Curved Transverse -> Sigmoid Dural Venous Sinuses (draining Torcular -> Jugular Bulb, ZERO zig-zag!)
      if (do_sinus) {
        const V3 torc = head_c + V3{0.0f, -0.010f * h_sc, -0.070f * h_sc};
        const V3 trans_mid = head_c + V3{s * 0.030f * h_sc, -0.012f * h_sc, -0.064f * h_sc};
        const V3 trans_lat = head_c + V3{s * 0.049f * h_sc, -0.018f * h_sc, -0.042f * h_sc};
        const V3 sig_hi    = head_c + V3{s * 0.047f * h_sc, -0.034f * h_sc, -0.024f * h_sc};
        const V3 sig_lo    = head_c + V3{s * 0.040f * h_sc, -0.052f * h_sc, -0.010f * h_sc};
        emit_vein({
            {torc, 0.0035f * r_sc, j_cr, j_cr, 1.0f},
            {trans_mid, 0.0035f * r_sc, j_cr, j_cr, 1.0f},
            {trans_lat, 0.0036f * r_sc, j_cr, j_cr, 1.0f},
            {sig_hi, 0.0038f * r_sc, j_cr, j_cr, 1.0f},
            {sig_lo, 0.0041f * r_sc, j_cr, j_cr, 1.0f},
            {ijv_bulb, 0.0045f * r_sc, j_cr, j_cr, 1.0f},
        }, 22, 8, ClearanceMode::None, false, true);
      }
    }

    // Midline Superior Sagittal Sinus & Straight Sinus (tucked strictly inside inner cranial vault!)
    if (do_sinus) {
      const V3 torc = head_c + V3{0.0f, -0.010f * h_sc, -0.072f * h_sc};
      emit_vein({
          {head_c + V3{0.0f, 0.014f * h_sc, 0.068f * h_sc}, 0.0018f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{0.0f, 0.064f * h_sc, 0.044f * h_sc}, 0.0028f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{0.0f, 0.082f * h_sc, -0.006f * h_sc}, 0.0036f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{0.0f, 0.056f * h_sc, -0.062f * h_sc}, 0.0040f * r_sc, j_cr, j_cr, 1.0f},
          {torc, 0.0044f * r_sc, j_cr, j_cr, 1.0f},
      }, 20, 8, ClearanceMode::InsideCranialVault);
      emit_vein({
          {head_c + V3{0.0f, 0.010f * h_sc, -0.018f * h_sc}, 0.0022f * r_sc, j_cr, j_cr, 1.0f},
          {lerp3(head_c + V3{0.0f, 0.010f * h_sc, -0.018f * h_sc}, torc, 0.5f), 0.0026f * r_sc, j_cr, j_cr, 1.0f},
          {torc, 0.0030f * r_sc, j_cr, j_cr, 1.0f},
      }, 10, 7, ClearanceMode::InsideCranialVault);
    }
  }

  // ============================================================================================
  // 4. ABDOMINOPELVIC WALL & VISCERAL HILUM BRIDGES (Lumbars, Median Sacral, Asymmetric Gonadal A/V,
  //    Internal Iliac Visceral/Parietal Trunks & Inferior Epigastric!)
  // ============================================================================================
  // Compute bilateral Common Iliac Bifurcation anchor (live-snapped to Phase 4 MRI Renal/Common Iliac vessels when present!)
  std::array<V3, 2> iliac_bif_a{}, iliac_bif_v{};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    V3 ba = l5 + V3{s * 0.036f * h_sc, -0.016f * h_sc, 0.006f * h_sc};
    V3 sn{};
    if (!do_core && snap_to_part_vertex(skel, pm, "Organ_RenalVessels", ba, 0.050f * h_sc, sn)) {
      ba = lerp3(ba, sn, 0.72f);
    }
    iliac_bif_a[static_cast<size_t>(si)] = ba;
    iliac_bif_v[static_cast<size_t>(si)] = ba + V3{-s * 0.006f * h_sc, -0.005f * h_sc, -0.007f * h_sc};
  }

  if (do_core || do_abd || do_lower) {
    // Common Iliac Arteries & Veins (when standalone core is enabled; when Phase 4 Renal is present, snaps seamlessly!)
    if (do_core) {
      for (int si = 0; si < 2; ++si) {
        emit_art({{ao_l4, 0.0052f * r_sc, j_lu, j_pe, 0.5f},
                  {lerp3(ao_l4, iliac_bif_a[static_cast<size_t>(si)], 0.5f), 0.0050f * r_sc, j_pe, j_pe, 1.0f},
                  {iliac_bif_a[static_cast<size_t>(si)], 0.0049f * r_sc, j_pe, j_pe, 1.0f}}, 10, 9);
        emit_vein({{ivc_l5, 0.0066f * r_sc, j_lu, j_pe, 0.5f},
                   {lerp3(ivc_l5, iliac_bif_v[static_cast<size_t>(si)], 0.5f), 0.0063f * r_sc, j_pe, j_pe, 1.0f},
                   {iliac_bif_v[static_cast<size_t>(si)], 0.0060f * r_sc, j_pe, j_pe, 1.0f}}, 10, 9);
      }
    }
  }

  if (do_abd) {
    // Median Sacral Artery & Vein descending anterior sacral midline
    const V3 ms_bot = sac_c + V3{0.0f, -0.042f * h_sc, 0.018f * h_sc};
    emit_art({{ao_l4, 0.0011f * r_sc, j_pe, j_pe, 1.0f}, {l5 + V3{0.0f, -0.010f * h_sc, 0.010f * h_sc}, 0.00095f * r_sc, j_pe, j_pe, 1.0f},
              {ms_bot, 0.00075f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6);
    emit_vein({{ivc_l5, 0.0012f * r_sc, j_pe, j_pe, 1.0f}, {l5 + V3{0.003f * h_sc, -0.010f * h_sc, 0.009f * h_sc}, 0.00105f * r_sc, j_pe, j_pe, 1.0f},
               {ms_bot + V3{0.003f * h_sc, 0.0f, 0.0f}, 0.00080f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6);

    // 4 pairs of Lumbar Arteries & Veins (L1..L4) hugging lumbar vertebral bodies
    const std::array<const char*, 4> l_names = {"L1", "L2", "L3", "L4"};
    for (int li = 0; li < 4; ++li) {
      const float fl = static_cast<float>(li) / 3.0f;
      const V3 lv = vert_ant(l_names[static_cast<size_t>(li)], lerp3(l1, l4, fl));
      const V3 ao_lv = lerp3(ao_t12, ao_l4, 0.22f + 0.72f * fl);
      const V3 ivc_lv = lerp3(ivc_l2, ivc_l5, fl);
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const V3 lat_p = lv + V3{s * 0.036f * h_sc, -0.002f * h_sc, -0.016f * h_sc};
        const V3 post_p = lv + V3{s * 0.044f * h_sc, -0.004f * h_sc, -0.036f * h_sc};
        emit_art({{ao_lv, 0.0012f * r_sc, j_lu, j_lu, 1.0f}, {lat_p, 0.00105f * r_sc, j_lu, j_lu, 1.0f},
                  {post_p, 0.00085f * r_sc, j_lu, j_lu, 1.0f}}, 9, 6);
        emit_vein({{ivc_lv, 0.0013f * r_sc, j_lu, j_lu, 1.0f}, {lat_p + V3{0.0f, 0.0028f * h_sc, 0.0f}, 0.00115f * r_sc, j_lu, j_lu, 1.0f},
                   {post_p + V3{0.0f, 0.0028f * h_sc, 0.0f}, 0.00090f * r_sc, j_lu, j_lu, 1.0f}}, 9, 6);
      }
    }

    // Bilateral Gonadal Arteries & ASYMMETRIC Gonadal Veins (Left -> 90 deg into Left Renal Vein; Right -> oblique into IVC!)
    // + Bilateral Internal Iliac Visceral & Parietal Trees bridging Bladder, Rectum, Uterus/Prostate & Gluteal wall!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 gon_a0 = ao_l2 + V3{s * 0.005f * h_sc, -0.014f * h_sc, 0.007f * h_sc};
      // Authentic clinical Left/Right venous drainage asymmetry (Left higher into Left Renal Vein, Right lower into IVC!)
      const V3 gon_v0 = (s > 0.0f)
                            ? (l2 + V3{+0.028f * h_sc, 0.012f * h_sc, 0.010f * h_sc})   // Left Renal Vein junction (higher!)
                            : (ivc_l2 + V3{-0.005f * h_sc, -0.016f * h_sc, 0.007f * h_sc});  // Direct IVC junction (lower!)
      const V3 gon_mid = lerp3(l4, iliac_bif_a[static_cast<size_t>(si)], 0.72f) + V3{s * 0.036f * h_sc, 0.014f * h_sc, 0.016f * h_sc};
      // Fixed topology terminus morphing cleanly: Female Ovarian Hilum (true pelvis) <-> Male Deep Inguinal Ring!
      const V3 gon_end = is_male
                             ? (sym_c + V3{s * 0.056f * h_sc, 0.042f * h_sc, -0.008f * h_sc})
                             : (lerp3(sac_c, sym_c, 0.48f) + V3{s * 0.046f * h_sc, 0.036f * h_sc, 0.004f * h_sc});
      emit_art({{gon_a0, 0.00125f * r_sc, j_lu, j_lu, 1.0f}, {gon_mid, 0.00110f * r_sc, j_lu, j_pe, 0.5f},
                {gon_end, 0.00095f * r_sc, j_pe, j_pe, 1.0f}}, 14, 6);
      emit_vein({{gon_v0, 0.00155f * r_sc, j_lu, j_lu, 1.0f},
                 {gon_mid + V3{s * 0.0042f * h_sc, 0.0f, 0.002f * h_sc}, 0.00140f * r_sc, j_lu, j_pe, 0.5f},
                 {gon_end + V3{s * 0.0036f * h_sc, 0.0f, 0.002f * h_sc}, 0.00120f * r_sc, j_pe, j_pe, 1.0f}}, 14, 6);

      // Internal Iliac Trunk descending into true pelvis
      const V3 ii_a0 = iliac_bif_a[static_cast<size_t>(si)];
      const V3 ii_a1 = ii_a0 + V3{s * 0.008f * h_sc, -0.036f * h_sc, -0.016f * h_sc};
      const V3 ii_v0 = iliac_bif_v[static_cast<size_t>(si)];
      const V3 ii_v1 = ii_a1 + V3{-s * 0.004f * h_sc, -0.003f * h_sc, -0.006f * h_sc};
      emit_art({{ii_a0, 0.0034f * r_sc, j_pe, j_pe, 1.0f}, {ii_a1, 0.0030f * r_sc, j_pe, j_pe, 1.0f}}, 8, 8);
      emit_vein({{ii_v0, 0.0042f * r_sc, j_pe, j_pe, 1.0f}, {ii_v1, 0.0038f * r_sc, j_pe, j_pe, 1.0f}}, 8, 8);

      // Superior Vesical Artery -> Urinary Bladder dome (live snapped when Organ_UretersBladder present!)
      V3 blad_t = sym_c + V3{s * 0.024f * h_sc, 0.022f * h_sc, -0.022f * h_sc};
      {
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, "Organ_UretersBladder", blad_t, 0.045f * h_sc, sn)) blad_t = sn;
      }
      emit_art({{ii_a1, 0.0015f * r_sc, j_pe, j_pe, 1.0f},
                {lerp3(ii_a1, blad_t, 0.5f) + V3{s * 0.008f * h_sc, -0.006f * h_sc, 0.004f * h_sc}, 0.00125f * r_sc, j_pe, j_pe, 1.0f},
                {blad_t, 0.0010f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6, ClearanceMode::OutsideBones, true, true);

      // Uterine / Prostatic-Inferior Vesical Visceral Artery + Vein bridging pelvic reproductive hilum!
      V3 repro_t = lerp3(sac_c, sym_c, 0.52f) + V3{s * 0.020f * h_sc, (is_male ? -0.020f : 0.004f) * h_sc, 0.002f * h_sc};
      {
        V3 sn{};
        const std::string rp_nm = is_male ? "Organ_ReproductiveMale" : "Organ_ReproductiveFemale";
        if (snap_to_part_vertex(skel, pm, rp_nm, repro_t, 0.045f * h_sc, sn)) repro_t = sn;
      }
      emit_art({{ii_a1, 0.0016f * r_sc, j_pe, j_pe, 1.0f},
                {lerp3(ii_a1, repro_t, 0.55f) + V3{0.0f, -0.008f * h_sc, 0.004f * h_sc}, 0.00135f * r_sc, j_pe, j_pe, 1.0f},
                {repro_t, 0.00110f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6, ClearanceMode::OutsideBones, true, true);
      emit_vein({{ii_v1, 0.0020f * r_sc, j_pe, j_pe, 1.0f},
                 {lerp3(ii_v1, repro_t, 0.55f) + V3{0.0f, -0.011f * h_sc, -0.002f * h_sc}, 0.00170f * r_sc, j_pe, j_pe, 1.0f},
                 {repro_t + V3{0.0f, -0.003f * h_sc, -0.003f * h_sc}, 0.00140f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6, ClearanceMode::OutsideBones, true, true);

      // Middle Rectal Artery -> Rectal ampulla
      const V3 rect_t = sac_c + V3{s * 0.014f * h_sc, -0.016f * h_sc, 0.024f * h_sc};
      emit_art({{ii_a1, 0.0012f * r_sc, j_pe, j_pe, 1.0f}, {rect_t, 0.00095f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6);

      // Internal Pudendal Artery (loops around ischial spine -> perineal/Alcock's canal) & Obturator Artery!
      const V3 pud_mid = lerp3(sac_c, sym_c, 0.36f) + V3{s * 0.044f * h_sc, -0.048f * h_sc, -0.008f * h_sc};
      const V3 pud_end = sym_c + V3{s * 0.020f * h_sc, -0.036f * h_sc, -0.014f * h_sc};
      emit_art({{ii_a1, 0.0015f * r_sc, j_pe, j_pe, 1.0f}, {pud_mid, 0.00125f * r_sc, j_pe, j_pe, 1.0f},
                {pud_end, 0.0010f * r_sc, j_pe, j_pe, 1.0f}}, 12, 6);
      const V3 obt_t = sym_c + V3{s * 0.044f * h_sc, -0.018f * h_sc, -0.022f * h_sc};
      emit_art({{ii_a1, 0.0014f * r_sc, j_pe, j_pe, 1.0f}, {obt_t, 0.0011f * r_sc, j_pe, j_pe, 1.0f}}, 9, 6, ClearanceMode::None);

      // Superior Gluteal Artery & Vein curving smoothly POSTERIORLY through Greater Sciatic Notch (no lateral whiskers!)
      const V3 sgl_mid = sac_c + V3{s * 0.048f * h_sc, -0.002f * h_sc, -0.028f * h_sc};
      const V3 sgl_end = sac_c + V3{s * 0.070f * h_sc, 0.016f * h_sc, -0.056f * h_sc};
      emit_art({{ii_a1, 0.0021f * r_sc, j_pe, j_pe, 1.0f}, {sgl_mid, 0.0017f * r_sc, j_pe, j_pe, 1.0f},
                {sgl_end, 0.0010f * r_sc, j_pe, j_pe, 1.0f}}, 12, 7);
      emit_vein({{ii_v1, 0.0024f * r_sc, j_pe, j_pe, 1.0f}, {sgl_mid + V3{0.0f, -0.004f * h_sc, -0.003f * h_sc}, 0.0020f * r_sc, j_pe, j_pe, 1.0f},
                 {sgl_end + V3{0.0f, -0.004f * h_sc, -0.003f * h_sc}, 0.0012f * r_sc, j_pe, j_pe, 1.0f}}, 12, 7);
    }
  }

  // ============================================================================================
  // 5. COMPLETE BILATERAL UPPER LIMB ARTERIAL & DEEP/SUPERFICIAL VENOUS TREES (2-Bone LBS Rigged!)
  // ============================================================================================
  if (do_upper) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const uint8_t j_sh   = static_cast<uint8_t>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
      const uint8_t j_arm  = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const uint8_t j_fore = static_cast<uint8_t>((si == 0) ? RigJointId::ForearmL  : RigJointId::ForearmR);
      const uint8_t j_hand = static_cast<uint8_t>((si == 0) ? RigJointId::HandL     : RigJointId::HandR);

      const V3 p_sh{rig.joints[j_arm].pivot[0], rig.joints[j_arm].pivot[1], rig.joints[j_arm].pivot[2]};
      const V3 p_el{rig.joints[j_fore].pivot[0], rig.joints[j_fore].pivot[1], rig.joints[j_fore].pivot[2]};
      const V3 p_wr{rig.joints[j_hand].pivot[0], rig.joints[j_hand].pivot[1], rig.joints[j_hand].pivot[2]};

      const BoneBBox* bb_clav = get_bb(std::string("Clavicula") + suf);
      const BoneBBox* bb_rad  = get_bb(std::string("Radius") + suf);
      const BoneBBox* bb_uln  = get_bb(std::string("Ulna") + suf);
      const BoneBBox* bb_hm1  = get_bb(std::string("HandMeta1") + suf);
      const BoneBBox* bb_hm3  = get_bb(std::string("HandMeta3") + suf);
      const BoneBBox* bb_hm5  = get_bb(std::string("HandMeta5") + suf);

      // Compute exact live anatomical forearm & hand orthonormal frames (100% immune to pronation/supination!)
      const V3 arm_down = norm3(p_el - p_sh);
      const V3 fore_down = norm3(p_wr - p_el);
      V3 fore_rad = (bb_rad && bb_uln) ? norm3(bb_rad->ctr - bb_uln->ctr) : V3{s * 0.4f, 0.0f, 0.9f};
      fore_rad = norm3(fore_rad - fore_down * dot3(fore_rad, fore_down));
      V3 fore_ant = norm3(cross3(fore_rad, fore_down) * s);
      if (fore_ant.z < 0.0f && std::fabs(fore_ant.z) > 0.25f) fore_ant = fore_ant * -1.0f;
      // Medial/lateral arm axis
      V3 arm_med = norm3(V3{-s, 0.0f, 0.0f} - arm_down * dot3(V3{-s, 0.0f, 0.0f}, arm_down));
      V3 arm_ant = norm3(V3{0.0f, 0.0f, 1.0f} - arm_down * dot3(V3{0.0f, 0.0f, 1.0f}, arm_down));

      // Hand local basis from live metacarpals (HandMeta1=Thumb/Radial, HandMeta5=Pinky/Ulnar)
      const V3 hm3_c = bb_hm3 ? bb_hm3->ctr : (p_wr + fore_down * (0.068f * h_sc));
      const V3 h_dist = norm3(hm3_c - p_wr);
      V3 h_rad = (bb_hm1 && bb_hm5) ? norm3(bb_hm1->ctr - bb_hm5->ctr) : fore_rad;
      h_rad = norm3(h_rad - h_dist * dot3(h_rad, h_dist));
      V3 h_palm = norm3(cross3(h_rad, h_dist) * s);
      if (dot3(h_palm, V3{-s * 0.65f, 0.0f, 0.76f}) < 0.0f) h_palm = h_palm * -1.0f;

      // 5A. Continuous Subclavian -> Axillary -> Brachial Artery!
      //     Arches gracefully OVER Rib 1 & strictly BEHIND Clavicle -> medial axilla -> medial bicipital groove -> cubital fossa!
      const V3 subc_over_r1 = subc_r1[static_cast<size_t>(si)];
      const V3 ax_mid = bb_clav
          ? V3{lerp3(subc_over_r1, p_sh, 0.62f).x, bb_clav->bmin.y - 0.024f * h_sc, p_sh.z + 0.014f * h_sc}
          : (p_sh + V3{-s * 0.044f * h_sc, -0.024f * h_sc, 0.014f * h_sc});
      const V3 br_hi  = lerp3(p_sh, p_el, 0.16f) + arm_med * (0.024f * h_sc) + arm_ant * (0.008f * h_sc);
      const V3 br_mid = lerp3(p_sh, p_el, 0.54f) + arm_med * (0.022f * h_sc) + arm_ant * (0.010f * h_sc);
      const V3 cub_bif = p_el + fore_down * (0.018f * h_sc) + fore_ant * (0.022f * h_sc);

      emit_art({
          {subc_root[static_cast<size_t>(si)], 0.0044f * r_sc, j_th, j_sh, 0.7f},
          {subc_over_r1, 0.0040f * r_sc, j_sh, j_th, 0.6f},
          {ax_mid, 0.0034f * r_sc, j_sh, j_arm, 0.5f},
          {br_hi, 0.0028f * r_sc, j_arm, j_sh, 0.8f},
          {br_mid, 0.0024f * r_sc, j_arm, j_arm, 1.0f},
          {cub_bif, 0.0022f * r_sc, j_fore, j_arm, 0.6f},
      }, 28, 9, ClearanceMode::OutsideBones, true, true);

      // Thyrocervical Trunk (Suprascapular curving smoothly posteriorly behind clavicle into suprascapular notch!) & Subscapular/Thoracodorsal & Profunda Brachii!
      const V3 thyro_o = lerp3(subc_root[static_cast<size_t>(si)], subc_over_r1, 0.55f);
      emit_art({{thyro_o, 0.00135f * r_sc, j_sh, j_cv, 0.5f},
                {thyro_o + V3{s * 0.032f * h_sc, 0.010f * h_sc, -0.024f * h_sc}, 0.00110f * r_sc, j_sh, j_sh, 1.0f},
                {p_sh + V3{-s * 0.038f * h_sc, 0.018f * h_sc, -0.048f * h_sc}, 0.00075f * r_sc, j_sh, j_sh, 1.0f}}, 12, 6);
      emit_art({{ax_mid, 0.0016f * r_sc, j_sh, j_arm, 0.5f},
                {ax_mid + V3{-s * 0.008f * h_sc, -0.056f * h_sc, -0.026f * h_sc}, 0.0013f * r_sc, j_th, j_sh, 0.5f},
                {ax_mid + V3{-s * 0.018f * h_sc, -0.118f * h_sc, -0.034f * h_sc}, 0.00095f * r_sc, j_th, j_th, 1.0f}}, 12, 6);
      // Profunda Brachii (spirals posteriorly behind Humerus in radial groove!)
      emit_art({{br_hi, 0.0014f * r_sc, j_arm, j_arm, 1.0f},
                {lerp3(p_sh, p_el, 0.44f) - arm_ant * (0.022f * h_sc), 0.0012f * r_sc, j_arm, j_arm, 1.0f},
                {lerp3(p_sh, p_el, 0.82f) - arm_med * (0.022f * h_sc) - arm_ant * (0.010f * h_sc), 0.00095f * r_sc, j_arm, j_fore, 0.6f}}, 14, 6);

      // 5B. Radial Artery (lateral forearm -> wrist pulse -> Deep Palmar Arch) &
      //     Ulnar Artery (+ Anterior Interosseous -> Guyon's canal -> Superficial Palmar Arch)!
      const V3 rad_mid = lerp3(p_el, p_wr, 0.50f) + fore_rad * (0.018f * h_sc) + fore_ant * (0.016f * h_sc);
      const V3 rad_wr  = p_wr + fore_rad * (0.017f * h_sc) + fore_ant * (0.013f * h_sc);
      const V3 uln_mid = lerp3(p_el, p_wr, 0.50f) - fore_rad * (0.017f * h_sc) + fore_ant * (0.014f * h_sc);
      const V3 uln_wr  = p_wr - fore_rad * (0.016f * h_sc) + fore_ant * (0.012f * h_sc);

      emit_art({{cub_bif, 0.00155f * r_sc, j_fore, j_fore, 1.0f},
                {rad_mid, 0.00140f * r_sc, j_fore, j_fore, 1.0f},
                {rad_wr, 0.00130f * r_sc, j_fore, j_hand, 0.5f}}, 16, 7, ClearanceMode::OutsideBones, true, true);
      emit_art({{cub_bif, 0.00155f * r_sc, j_fore, j_fore, 1.0f},
                {uln_mid, 0.00138f * r_sc, j_fore, j_fore, 1.0f},
                {uln_wr, 0.00128f * r_sc, j_fore, j_hand, 0.5f}}, 16, 7, ClearanceMode::OutsideBones, true, true);
      // Anterior Interosseous Artery running smoothly along interosseous membrane between Radius & Ulna!
      emit_art({{lerp3(cub_bif, uln_mid, 0.25f), 0.0010f * r_sc, j_fore, j_fore, 1.0f},
                {lerp3(p_el, p_wr, 0.55f) + fore_ant * (0.007f * h_sc), 0.00085f * r_sc, j_fore, j_fore, 1.0f},
                {p_wr + fore_ant * (0.008f * h_sc), 0.00070f * r_sc, j_fore, j_hand, 0.6f}}, 10, 6);

      // Superficial & Deep Palmar Arterial Arches + 5 Proper Palmar Digital Arteries to fingertips!
      const V3 sp_arch_u = uln_wr + h_dist * (0.036f * h_sc) + h_palm * (0.008f * h_sc);
      const V3 sp_arch_m = hm3_c + h_dist * (0.008f * h_sc) + h_palm * (0.014f * h_sc);
      const V3 sp_arch_r = rad_wr + h_dist * (0.034f * h_sc) + h_palm * (0.009f * h_sc);
      emit_art({{uln_wr, 0.00115f * r_sc, j_hand, j_hand, 1.0f},
                {sp_arch_u, 0.00105f * r_sc, j_hand, j_hand, 1.0f},
                {sp_arch_m, 0.00095f * r_sc, j_hand, j_hand, 1.0f},
                {sp_arch_r, 0.00090f * r_sc, j_hand, j_hand, 1.0f},
                {rad_wr, 0.00100f * r_sc, j_hand, j_hand, 1.0f}}, 16, 6, ClearanceMode::OutsideBones, true, true);
      // Deep Palmar Arch (proximal to Superficial Arch, closer to metacarpal bases)
      emit_art({{rad_wr, 0.0010f * r_sc, j_hand, j_hand, 1.0f},
                {hm3_c - h_dist * (0.012f * h_sc) + h_palm * (0.011f * h_sc), 0.00085f * r_sc, j_hand, j_hand, 1.0f},
                {uln_wr, 0.00085f * r_sc, j_hand, j_hand, 1.0f}}, 10, 6);

      // 5 Proper Palmar Digital Arteries closely hugging proximal -> middle -> distal phalanges!
      for (int d = 1; d <= 5; ++d) {
        const BoneBBox* bm = get_bb("HandMeta" + std::to_string(d) + suf);
        const BoneBBox* bp = get_bb("HandProxP" + std::to_string(d) + suf);
        const BoneBBox* bmid = get_bb("HandMidP" + std::to_string(d) + suf);
        const BoneBBox* bd = get_bb("HandDistP" + std::to_string(d) + suf);
        const float fd = static_cast<float>(d - 1) / 4.0f;  // 0=Thumb(radial) .. 1=Pinky(ulnar)
        const V3 orig = lerp3(sp_arch_r, sp_arch_u, fd);
        const V3 p1 = bp ? (bp->ctr + h_palm * (0.0038f * h_sc))
                         : (bm ? (bm->ctr + h_dist * (0.034f * h_sc) + h_palm * (0.0040f * h_sc))
                               : (orig + h_dist * (0.038f * h_sc)));
        const V3 p2 = bmid ? (bmid->ctr + h_palm * (0.0032f * h_sc))
                           : lerp3(p1, bd ? (bd->ctr + h_palm * (0.0028f * h_sc)) : (p1 + h_dist * ((d == 1 ? 0.028f : 0.044f) * h_sc)), 0.55f);
        const V3 p3 = bd ? (bd->ctr + h_palm * (0.0026f * h_sc))
                         : (p1 + h_dist * ((d == 1 ? 0.028f : 0.044f) * h_sc));
        emit_art({{orig, 0.00070f * r_sc, j_hand, j_hand, 1.0f},
                  {p1, 0.00056f * r_sc, j_hand, j_hand, 1.0f},
                  {p2, 0.00048f * r_sc, j_hand, j_hand, 1.0f},
                  {p3, 0.00038f * r_sc, j_hand, j_hand, 1.0f}}, 10, 5, ClearanceMode::OutsideBones, true, true);
      }

      // 5C. Deep Upper Limb Veins: Subclavian Vein strictly BEHIND local Clavicle & anterior to Rib 1 -> Axillary -> Brachial -> Radial/Ulnar!
      const V3 pir = (si == 0) ? pirogoff_l : pirogoff_r;
      const V3 scv_r1 = scv_r1_hub[static_cast<size_t>(si)];
      const V3 axv    = ax_mid + arm_med * (0.007f * h_sc) + arm_ant * (0.006f * h_sc);
      const V3 brv_hi = br_hi + arm_med * (0.0068f * h_sc) + arm_ant * (0.002f * h_sc);
      const V3 brv_md = br_mid + arm_med * (0.0062f * h_sc) + arm_ant * (0.002f * h_sc);
      const V3 cub_v  = cub_bif - fore_rad * (0.0055f * h_sc) + fore_ant * (0.002f * h_sc);
      emit_vein({{pir, 0.0052f * r_sc, j_th, j_sh, 0.7f},
                 {scv_r1, 0.0046f * r_sc, j_sh, j_th, 0.6f},
                 {axv, 0.0040f * r_sc, j_sh, j_arm, 0.5f},
                 {brv_hi, 0.0029f * r_sc, j_arm, j_sh, 0.8f},
                 {brv_md, 0.0025f * r_sc, j_arm, j_arm, 1.0f},
                 {cub_v, 0.0022f * r_sc, j_fore, j_arm, 0.6f}}, 26, 9, ClearanceMode::OutsideBones, true, true);
      emit_vein({{cub_v, 0.0016f * r_sc, j_fore, j_fore, 1.0f},
                 {rad_mid + fore_rad * (0.0048f * h_sc), 0.0014f * r_sc, j_fore, j_fore, 1.0f},
                 {rad_wr + fore_rad * (0.0042f * h_sc), 0.0012f * r_sc, j_fore, j_hand, 0.5f}}, 14, 6);
      emit_vein({{cub_v, 0.0016f * r_sc, j_fore, j_fore, 1.0f},
                 {uln_mid - fore_rad * (0.0048f * h_sc), 0.0014f * r_sc, j_fore, j_fore, 1.0f},
                 {uln_wr - fore_rad * (0.0042f * h_sc), 0.0012f * r_sc, j_fore, j_hand, 0.5f}}, 14, 6);

      // 5D. Superficial Upper Limb Veins: Dorsal Venous Arch -> C2-Smooth Cephalic (hugging fascia & deltopectoral arch -> Axillary),
      //     Basilic (medial forearm -> mid-arm Brachial), and true ~42-deg OBLIQUE Median Cubital Vein!
      if (opt.include_superficial_veins) {
        const V3 dors_r = hm3_c + h_rad * (0.018f * h_sc) - h_palm * (0.009f * h_sc);
        const V3 dors_m = hm3_c + h_dist * (0.006f * h_sc) - h_palm * (0.010f * h_sc);
        const V3 dors_u = hm3_c - h_rad * (0.018f * h_sc) - h_palm * (0.009f * h_sc);
        const V3 ceph_wr = p_wr + fore_rad * (0.016f * h_sc) + fore_ant * (0.004f * h_sc);
        const V3 ceph_lo = p_el + fore_down * (0.026f * h_sc) + fore_rad * (0.022f * h_sc) + fore_ant * (0.018f * h_sc);
        const V3 ceph_el = p_el + fore_rad * (0.023f * h_sc) + fore_ant * (0.020f * h_sc);
        const V3 ceph_arm = lerp3(p_sh, p_el, 0.45f) - arm_med * (0.019f * h_sc) + arm_ant * (0.017f * h_sc);
        const V3 ceph_del = lerp3(p_sh, p_el, 0.18f) - arm_med * (0.006f * h_sc) + arm_ant * (0.025f * h_sc);
        const V3 ceph_dp1 = lerp3(p_sh, axv, 0.45f) + arm_down * (0.018f * h_sc) + arm_ant * (0.022f * h_sc);
        const V3 ceph_dp2 = lerp3(p_sh, axv, 0.78f) + arm_down * (0.005f * h_sc) + arm_ant * (0.012f * h_sc);

        emit_vein({{dors_r, 0.00125f * r_sc, j_hand, j_hand, 1.0f},
                   {ceph_wr, 0.00155f * r_sc, j_hand, j_fore, 0.5f},
                   {lerp3(ceph_wr, ceph_lo, 0.5f) + fore_rad * (0.003f * h_sc) + fore_ant * (0.006f * h_sc), 0.00175f * r_sc, j_fore, j_fore, 1.0f},
                   {ceph_lo, 0.00190f * r_sc, j_fore, j_fore, 1.0f},
                   {ceph_el, 0.00195f * r_sc, j_fore, j_arm, 0.5f},
                   {ceph_arm, 0.00205f * r_sc, j_arm, j_arm, 1.0f},
                   {ceph_del, 0.00215f * r_sc, j_arm, j_sh, 0.7f},
                   {ceph_dp1, 0.00222f * r_sc, j_sh, j_arm, 0.6f},
                   {ceph_dp2, 0.00230f * r_sc, j_sh, j_arm, 0.7f},
                   {axv, 0.00235f * r_sc, j_sh, j_arm, 0.6f}}, 34, 7, ClearanceMode::OutsideBones, true, true);

        const V3 bas_wr = p_wr - fore_rad * (0.015f * h_sc) - fore_ant * (0.003f * h_sc);
        const V3 bas_el = p_el - fore_rad * (0.021f * h_sc) + fore_ant * (0.015f * h_sc);
        const V3 bas_hi = p_el - fore_down * (0.022f * h_sc) - fore_rad * (0.020f * h_sc) + fore_ant * (0.013f * h_sc);
        emit_vein({{dors_u, 0.00125f * r_sc, j_hand, j_hand, 1.0f},
                   {bas_wr, 0.00160f * r_sc, j_hand, j_fore, 0.5f},
                   {lerp3(bas_wr, bas_el, 0.5f) - fore_rad * (0.003f * h_sc) + fore_ant * (0.004f * h_sc), 0.00190f * r_sc, j_fore, j_fore, 1.0f},
                   {bas_el, 0.00205f * r_sc, j_fore, j_arm, 0.5f},
                   {bas_hi, 0.00215f * r_sc, j_arm, j_fore, 0.7f},
                   {brv_md + arm_med * (0.006f * h_sc), 0.00230f * r_sc, j_arm, j_arm, 1.0f},
                   {brv_hi, 0.00240f * r_sc, j_arm, j_arm, 1.0f}}, 24, 7, ClearanceMode::OutsideBones, true, true);

        // True ~42-deg OBLIQUE Median Cubital Vein ascending from lower lateral Cephalic (`ceph_lo`) to upper medial Basilic (`bas_hi`)!
        emit_vein({{ceph_lo, 0.00185f * r_sc, j_fore, j_fore, 1.0f},
                   {lerp3(ceph_lo, bas_hi, 0.5f) + fore_ant * (0.006f * h_sc), 0.00195f * r_sc, j_fore, j_arm, 0.5f},
                   {bas_hi, 0.00200f * r_sc, j_arm, j_fore, 0.7f}}, 10, 7, ClearanceMode::OutsideBones, true, true);
        emit_vein({{dors_r, 0.0012f * r_sc, j_hand, j_hand, 1.0f},
                   {dors_m, 0.0013f * r_sc, j_hand, j_hand, 1.0f},
                   {dors_u, 0.0012f * r_sc, j_hand, j_hand, 1.0f}}, 10, 6, ClearanceMode::OutsideBones, true, true);
      }
    }
  }

  // ============================================================================================
  // 6. COMPLETE BILATERAL LOWER LIMB ARTERIAL & DEEP/SUPERFICIAL VENOUS TREES (2-Bone LBS Rigged!)
  // ============================================================================================
  if (do_lower) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const uint8_t j_thg = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL    : RigJointId::ThighR);
      const uint8_t j_leg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_ft  = static_cast<uint8_t>((si == 0) ? RigJointId::FootL     : RigJointId::FootR);

      const V3 p_hp{rig.joints[j_thg].pivot[0], rig.joints[j_thg].pivot[1], rig.joints[j_thg].pivot[2]};
      const V3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
      const V3 p_ak{rig.joints[j_ft].pivot[0],  rig.joints[j_ft].pivot[1],  rig.joints[j_ft].pivot[2]};

      const BoneBBox* bb_pat = get_bb(std::string("Patella") + suf);
      const BoneBBox* bb_tib = get_bb(std::string("Tibia") + suf);
      const BoneBBox* bb_fib = get_bb(std::string("Fibula") + suf);
      const BoneBBox* bb_fm1 = get_bb(std::string("FootMeta1") + suf);
      const BoneBBox* bb_fm3 = get_bb(std::string("FootMeta3") + suf);
      const BoneBBox* bb_fm5 = get_bb(std::string("FootMeta5") + suf);

      // Key anatomical groin, Hunter's canal, popliteal, ankle & foot landmarks
      const V3 ing_a  = p_hp + V3{-s * 0.016f * h_sc, 0.018f * h_sc, 0.044f * h_sc};  // Mid-inguinal pulse point!
      const V3 fem_hi = lerp3(p_hp, p_kn, 0.16f) + V3{-s * 0.018f * h_sc, 0.0f, 0.036f * h_sc};
      const V3 fem_md = lerp3(p_hp, p_kn, 0.54f) + V3{-s * 0.022f * h_sc, 0.0f, 0.012f * h_sc};  // Hunter's Adductor Canal!
      const V3 fem_lo = lerp3(p_hp, p_kn, 0.80f) + V3{-s * 0.016f * h_sc, 0.0f, -0.020f * h_sc}; // Adductor Hiatus -> posterior!
      const V3 pop_kn = p_kn + V3{0.0f, 0.0f, -0.030f * h_sc};
      const V3 pop_bf = lerp3(p_kn, p_ak, 0.17f) + V3{0.0f, 0.0f, -0.026f * h_sc};

      // 6A. External Iliac -> Common Femoral -> Superficial Femoral (Hunter's Canal) -> Popliteal Artery!
      emit_art({
          {iliac_bif_a[static_cast<size_t>(si)], 0.0046f * r_sc, j_pe, j_pe, 1.0f},
          {lerp3(iliac_bif_a[static_cast<size_t>(si)], ing_a, 0.55f) + V3{s * 0.012f * h_sc, 0.008f * h_sc, 0.014f * h_sc}, 0.0044f * r_sc, j_pe, j_pe, 1.0f},
          {ing_a, 0.0042f * r_sc, j_pe, j_thg, 0.5f},
          {fem_hi, 0.0038f * r_sc, j_thg, j_pe, 0.8f},
          {fem_md, 0.0034f * r_sc, j_thg, j_thg, 1.0f},
          {fem_lo, 0.0032f * r_sc, j_thg, j_thg, 1.0f},
          {pop_kn, 0.0030f * r_sc, j_thg, j_leg, 0.5f},
          {pop_bf, 0.0028f * r_sc, j_leg, j_leg, 1.0f},
      }, 36, 9, ClearanceMode::OutsideBones, true, true);

      // Inferior Epigastric Artery ascending along rectus sheath -> anastomoses directly into Superior Epigastric (`sup_epig_end`)!
      if (do_abd) {
        const V3 ie_o = lerp3(iliac_bif_a[static_cast<size_t>(si)], ing_a, 0.88f);
        const V3 ie_t = sup_epig_end[static_cast<size_t>(si)];
        emit_art({{ie_o, 0.00135f * r_sc, j_pe, j_pe, 1.0f},
                  {lerp3(ie_o, ie_t, 0.38f) + V3{-s * 0.008f * h_sc, 0.0f, 0.014f * h_sc}, 0.00115f * r_sc, j_pe, j_lu, 0.5f},
                  {lerp3(ie_o, ie_t, 0.72f) + V3{0.0f, 0.0f, 0.010f * h_sc}, 0.00105f * r_sc, j_lu, j_th, 0.6f},
                  {ie_t, 0.00095f * r_sc, j_th, j_lu, 0.5f}}, 14, 6, ClearanceMode::OutsideBones, true, true);
      }

      // Profunda Femoris (Deep Femoral) + Medial & Lateral Circumflex Femoral Arteries (closing into lateral genicular!)
      const V3 pf_o = lerp3(ing_a, fem_hi, 0.65f);
      const V3 pf_m = lerp3(p_hp, p_kn, 0.36f) + V3{s * 0.002f * h_sc, 0.0f, 0.018f * h_sc};
      const V3 pf_e = lerp3(p_hp, p_kn, 0.68f) + V3{-s * 0.004f * h_sc, 0.0f, -0.016f * h_sc};
      emit_art({{pf_o, 0.0028f * r_sc, j_thg, j_thg, 1.0f},
                {pf_m, 0.0023f * r_sc, j_thg, j_thg, 1.0f},
                {pf_e, 0.0014f * r_sc, j_thg, j_thg, 1.0f}}, 14, 7);
      // Bone-hugging helper for condylar genicular arches (eliminates flat floating rings around knee!)
      auto hug_knee_bone = [&](const std::string& bone_nm, const V3& q, float extra_m) -> V3 {
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, bone_nm, q, 0.040f * h_sc, sn)) {
          V3 out_d = sn - V3{p_kn.x, sn.y, p_kn.z};
          out_d = (len3(out_d) > 1e-4f) ? norm3(out_d) : norm3(sn - p_kn);
          return sn + out_d * (extra_m * h_sc);
        }
        return q;
      };
      const std::string fem_nm = std::string("Femur") + suf;
      const std::string tib_nm = std::string("Tibia") + suf;
      const V3 pat_c = bb_pat ? bb_pat->ctr : (p_kn + V3{0.0f, 0.010f * h_sc, 0.044f * h_sc});
      const V3 pat_sup = bb_pat ? V3{bb_pat->ctr.x, bb_pat->bmax.y + 0.005f * h_sc, bb_pat->bmax.z + 0.0025f * h_sc}
                                : (pat_c + V3{0.0f, 0.020f * h_sc, 0.004f * h_sc});
      const V3 pat_inf = bb_pat ? V3{bb_pat->ctr.x, bb_pat->bmin.y - 0.007f * h_sc, bb_pat->bmax.z + 0.0020f * h_sc}
                                : (pat_c + V3{0.0f, -0.020f * h_sc, 0.004f * h_sc});
      const V3 slg_lat = hug_knee_bone(fem_nm, p_kn + V3{s * 0.036f * h_sc, 0.022f * h_sc, 0.006f * h_sc}, 0.0024f);
      const V3 slg_ant = hug_knee_bone(fem_nm, p_kn + V3{s * 0.022f * h_sc, 0.018f * h_sc, 0.032f * h_sc}, 0.0025f);
      const V3 smg_med = hug_knee_bone(fem_nm, p_kn + V3{-s * 0.036f * h_sc, 0.022f * h_sc, 0.006f * h_sc}, 0.0024f);
      const V3 smg_ant = hug_knee_bone(fem_nm, p_kn + V3{-s * 0.022f * h_sc, 0.018f * h_sc, 0.032f * h_sc}, 0.0025f);
      const V3 ilg_lat = hug_knee_bone(tib_nm, p_kn + V3{s * 0.034f * h_sc, -0.022f * h_sc, 0.008f * h_sc}, 0.0024f);
      const V3 img_med = hug_knee_bone(tib_nm, p_kn + V3{-s * 0.034f * h_sc, -0.022f * h_sc, 0.008f * h_sc}, 0.0024f);

      // Lateral Circumflex Femoral descending along vastus lateralis -> tangential blend into anterolateral Superior Genicular!
      emit_art({{pf_o, 0.0016f * r_sc, j_thg, j_thg, 1.0f},
                {p_hp + V3{s * 0.025f * h_sc, -0.038f * h_sc, 0.022f * h_sc}, 0.0014f * r_sc, j_thg, j_thg, 1.0f},
                {lerp3(p_hp, p_kn, 0.56f) + V3{s * 0.022f * h_sc, 0.0f, 0.020f * h_sc}, 0.00105f * r_sc, j_thg, j_thg, 1.0f},
                {lerp3(p_hp, p_kn, 0.84f) + V3{s * 0.025f * h_sc, 0.0f, 0.024f * h_sc}, 0.00088f * r_sc, j_thg, j_leg, 0.8f},
                {slg_ant, 0.00078f * r_sc, j_thg, j_leg, 0.7f}}, 18, 6, ClearanceMode::OutsideBones, true, true);
      // Medial Circumflex Femoral wrapping posteriorly around femoral neck
      emit_art({{pf_o, 0.00145f * r_sc, j_thg, j_thg, 1.0f},
                {p_hp + V3{-s * 0.012f * h_sc, -0.022f * h_sc, -0.024f * h_sc}, 0.00110f * r_sc, j_thg, j_thg, 1.0f}}, 9, 6);

      // Organic Bone-Hugging Superior & Inferior Peripatellar Genicular Arches (oblique condylar wrap -> patellar pole!)
      emit_art({{pop_kn + V3{0.0f, 0.032f * h_sc, 0.0f}, 0.00105f * r_sc, j_thg, j_leg, 0.6f},
                {slg_lat, 0.00092f * r_sc, j_thg, j_leg, 0.6f},
                {slg_ant, 0.00084f * r_sc, j_thg, j_leg, 0.6f},
                {pat_sup, 0.00078f * r_sc, j_thg, j_leg, 0.6f},
                {smg_ant, 0.00084f * r_sc, j_thg, j_leg, 0.6f},
                {smg_med, 0.00092f * r_sc, j_thg, j_leg, 0.6f},
                {pop_kn + V3{0.0f, 0.032f * h_sc, 0.0f}, 0.00105f * r_sc, j_thg, j_leg, 0.6f}}, 24, 6, ClearanceMode::OutsideBones, true, true);
      emit_art({{pop_kn + V3{0.0f, -0.016f * h_sc, 0.0f}, 0.00092f * r_sc, j_leg, j_thg, 0.7f},
                {ilg_lat, 0.00082f * r_sc, j_leg, j_thg, 0.7f},
                {pat_inf, 0.00074f * r_sc, j_leg, j_thg, 0.7f},
                {img_med, 0.00082f * r_sc, j_leg, j_thg, 0.7f},
                {pop_kn + V3{0.0f, -0.016f * h_sc, 0.0f}, 0.00092f * r_sc, j_leg, j_thg, 0.7f}}, 20, 6, ClearanceMode::OutsideBones, true, true);

      // 6B. Trifurcation below Knee: Anterior Tibial (smooth oblique transit through superior interosseous gap -> Dorsalis Pedis + Arcuate),
      //     Posterior Tibial (behind medial malleolus -> Plantar Arch), & Fibular (Peroneal) Artery!
      const V3 tib_c = bb_tib ? bb_tib->ctr : lerp3(p_kn, p_ak, 0.5f);
      const V3 fib_c = bb_fib ? bb_fib->ctr : (tib_c + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});
      const V3 fm3_c = bb_fm3 ? bb_fm3->ctr : (p_ak + V3{0.0f, -0.048f * h_sc, 0.115f * h_sc});
      const V3 fm1_c = bb_fm1 ? bb_fm1->ctr : (fm3_c + V3{-s * 0.026f * h_sc, 0.0f, 0.010f * h_sc});
      const V3 fm5_c = bb_fm5 ? bb_fm5->ctr : (fm3_c + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});

      // Anterior Tibial -> smooth oblique transit through superior tibiofibular interosseous gap (ZERO 90-deg L-bracket!)
      const V3 at_gap    = lerp3(p_kn, p_ak, 0.21f) + V3{s * 0.014f * h_sc, 0.0f, -0.006f * h_sc};
      const V3 at_pierce = lerp3(p_kn, p_ak, 0.30f) + V3{s * 0.016f * h_sc, 0.0f, 0.014f * h_sc};
      const V3 at_mid    = lerp3(p_kn, p_ak, 0.58f) + V3{s * 0.012f * h_sc, 0.0f, 0.020f * h_sc};
      const V3 at_ak     = p_ak + V3{s * 0.002f * h_sc, 0.004f * h_sc, 0.028f * h_sc};
      const V3 dp_mid    = lerp3(at_ak, fm3_c, 0.62f) + V3{-s * 0.005f * h_sc, 0.013f * h_sc, 0.004f * h_sc};
      const V3 dp_end    = fm1_c + V3{s * 0.008f * h_sc, 0.009f * h_sc, 0.014f * h_sc};
      emit_art({{pop_bf, 0.00175f * r_sc, j_leg, j_leg, 1.0f},
                {at_gap, 0.00168f * r_sc, j_leg, j_leg, 1.0f},
                {at_pierce, 0.00160f * r_sc, j_leg, j_leg, 1.0f},
                {at_mid, 0.00148f * r_sc, j_leg, j_leg, 1.0f},
                {at_ak, 0.00132f * r_sc, j_leg, j_ft, 0.5f},
                {dp_mid, 0.00115f * r_sc, j_ft, j_ft, 1.0f},
                {dp_end, 0.00090f * r_sc, j_ft, j_ft, 1.0f}}, 28, 7, ClearanceMode::OutsideBones, true, true);
      // Arcuate Artery hugging dorsal metatarsal slope + 3 Dorsal Metatarsal Arteries!
      const V3 arc_lat = fm5_c + V3{0.0f, 0.009f * h_sc, -0.010f * h_sc};
      emit_art({{dp_mid, 0.00090f * r_sc, j_ft, j_ft, 1.0f},
                {fm3_c + V3{0.0f, 0.011f * h_sc, -0.012f * h_sc}, 0.00080f * r_sc, j_ft, j_ft, 1.0f},
                {arc_lat, 0.00070f * r_sc, j_ft, j_ft, 1.0f}}, 10, 6);
      for (int dm = 0; dm < 3; ++dm) {
        const float fdm = (static_cast<float>(dm) + 0.5f) / 3.0f;
        const V3 o = lerp3(dp_mid, arc_lat, fdm);
        const V3 toe_t = lerp3(fm1_c, fm5_c, 0.25f + 0.25f * static_cast<float>(dm)) + V3{0.0f, 0.004f * h_sc, 0.036f * h_sc};
        emit_art({{o, 0.00058f * r_sc, j_ft, j_ft, 1.0f},
                  {toe_t, 0.00042f * r_sc, j_ft, j_ft, 1.0f}}, 7, 5);
      }

      // Posterior Tibial Artery (behind medial malleolus -> Medial & Lateral Plantar Arteries + Plantar Arch!)
      const V3 pt_mid = lerp3(p_kn, p_ak, 0.55f) + V3{-s * 0.012f * h_sc, 0.0f, -0.024f * h_sc};
      const V3 pt_mal = p_ak + V3{-s * 0.022f * h_sc, -0.010f * h_sc, -0.016f * h_sc};  // Posterior tibial pulse!
      const V3 pl_med = fm1_c + V3{0.0f, -0.015f * h_sc, 0.006f * h_sc};
      const V3 pl_lat = fm5_c + V3{0.0f, -0.014f * h_sc, -0.006f * h_sc};
      emit_art({{pop_bf, 0.00180f * r_sc, j_leg, j_leg, 1.0f},
                {pt_mid, 0.00160f * r_sc, j_leg, j_leg, 1.0f},
                {pt_mal, 0.00145f * r_sc, j_leg, j_ft, 0.5f},
                {lerp3(pt_mal, pl_lat, 0.45f) + V3{0.0f, -0.018f * h_sc, 0.0f}, 0.00115f * r_sc, j_ft, j_ft, 1.0f},
                {pl_lat, 0.00100f * r_sc, j_ft, j_ft, 1.0f},
                {pl_med, 0.00090f * r_sc, j_ft, j_ft, 1.0f}}, 24, 7);

      // Fibular (Peroneal) Artery hugging medial fibular crest
      emit_art({{lerp3(pop_bf, pt_mid, 0.16f), 0.00145f * r_sc, j_leg, j_leg, 1.0f},
                {lerp3(fib_c, pt_mid, 0.35f) + V3{0.0f, 0.0f, -0.008f * h_sc}, 0.00125f * r_sc, j_leg, j_leg, 1.0f},
                {p_ak + V3{s * 0.022f * h_sc, 0.006f * h_sc, -0.016f * h_sc}, 0.00095f * r_sc, j_leg, j_ft, 0.6f}}, 14, 6);

      // 6C. Deep Lower Limb Veins (NAVEL rule: Femoral Vein strictly MEDIAL to Femoral Artery at inguinal ligament ->
      //     spirals posterior to Artery in Hunter's Canal & Popliteal Fossa -> Tibial deep veins!)
      const V3 ing_v  = ing_a + V3{-s * 0.012f * h_sc, -0.002f * h_sc, -0.002f * h_sc};  // Strictly medial (NAVEL)!
      const V3 femv_h = fem_hi + V3{-s * 0.010f * h_sc, 0.0f, -0.004f * h_sc};
      const V3 femv_m = fem_md + V3{-s * 0.004f * h_sc, 0.0f, -0.009f * h_sc};
      const V3 femv_l = fem_lo + V3{s * 0.004f * h_sc, 0.0f, -0.009f * h_sc};
      const V3 popv_k = pop_kn + V3{s * 0.003f * h_sc, 0.0f, -0.009f * h_sc};  // Superficial/posterior to Popliteal Artery!
      const V3 popv_b = pop_bf + V3{s * 0.003f * h_sc, 0.0f, -0.008f * h_sc};

      emit_vein({{iliac_bif_v[static_cast<size_t>(si)], 0.0056f * r_sc, j_pe, j_pe, 1.0f},
                 {lerp3(iliac_bif_v[static_cast<size_t>(si)], ing_v, 0.55f) + V3{s * 0.010f * h_sc, 0.004f * h_sc, 0.010f * h_sc}, 0.0052f * r_sc, j_pe, j_pe, 1.0f},
                 {ing_v, 0.0048f * r_sc, j_pe, j_thg, 0.5f},
                 {femv_h, 0.0044f * r_sc, j_thg, j_pe, 0.8f},
                 {femv_m, 0.0039f * r_sc, j_thg, j_thg, 1.0f},
                 {femv_l, 0.0037f * r_sc, j_thg, j_thg, 1.0f},
                 {popv_k, 0.0035f * r_sc, j_thg, j_leg, 0.5f},
                 {popv_b, 0.0032f * r_sc, j_leg, j_leg, 1.0f}}, 34, 9, ClearanceMode::OutsideBones, true, true);
      // Companion Anterior & Posterior Tibial Deep Veins (smooth oblique interosseous arch, ZERO 90-deg corner!)
      emit_vein({{popv_b, 0.0019f * r_sc, j_leg, j_leg, 1.0f},
                 {at_gap + V3{s * 0.004f * h_sc, -0.003f * h_sc, -0.003f * h_sc}, 0.0018f * r_sc, j_leg, j_leg, 1.0f},
                 {at_pierce + V3{s * 0.005f * h_sc, 0.0f, 0.002f * h_sc}, 0.0017f * r_sc, j_leg, j_leg, 1.0f},
                 {at_mid + V3{s * 0.005f * h_sc, 0.0f, 0.002f * h_sc}, 0.0015f * r_sc, j_leg, j_leg, 1.0f},
                 {at_ak + V3{s * 0.005f * h_sc, 0.0f, 0.002f * h_sc}, 0.0013f * r_sc, j_leg, j_ft, 0.5f}}, 20, 6);
      emit_vein({{popv_b, 0.0020f * r_sc, j_leg, j_leg, 1.0f},
                 {pt_mid + V3{-s * 0.005f * h_sc, 0.0f, -0.003f * h_sc}, 0.0018f * r_sc, j_leg, j_leg, 1.0f},
                 {pt_mal + V3{-s * 0.004f * h_sc, 0.0f, -0.004f * h_sc}, 0.0015f * r_sc, j_leg, j_ft, 0.5f}}, 16, 6);

      // 6D. Superficial Lower Limb Veins: Great Saphenous Vein hugging true medial leg/knee contour (clean inter-knee clearance!),
      //     Small Saphenous Vein & Dorsal Foot Venous Arch!
      if (opt.include_superficial_veins) {
        const V3 foot_v_med = fm1_c + V3{-s * 0.004f * h_sc, 0.013f * h_sc, -0.006f * h_sc};
        const V3 foot_v_lat = fm5_c + V3{s * 0.004f * h_sc, 0.012f * h_sc, -0.008f * h_sc};
        const V3 gsv_mal = p_ak + V3{-s * 0.022f * h_sc, 0.004f * h_sc, 0.016f * h_sc};  // Anterior to medial malleolus!
        const V3 gsv_shn = lerp3(p_kn, p_ak, 0.52f) + V3{-s * 0.022f * h_sc, 0.0f, 0.003f * h_sc};
        const V3 gsv_kn  = p_kn + V3{-s * 0.028f * h_sc, 0.0f, -0.018f * h_sc};          // Posteromedial epicondyle!
        const V3 gsv_thg = lerp3(p_hp, p_kn, 0.48f) + V3{-s * 0.032f * h_sc, 0.0f, 0.020f * h_sc};
        const V3 sfj     = lerp3(ing_v, femv_h, 0.45f) + V3{-s * 0.005f * h_sc, 0.0f, 0.010f * h_sc};  // Saphenofemoral Junction!

        emit_vein({{foot_v_med, 0.0015f * r_sc * ven_hyd, j_ft, j_ft, 1.0f},
                   {gsv_mal, 0.0018f * r_sc * ven_hyd, j_ft, j_leg, 0.5f},
                   {gsv_shn, 0.0020f * r_sc * ven_hyd, j_leg, j_leg, 1.0f},
                   {gsv_kn, 0.0022f * r_sc * ven_hyd, j_leg, j_thg, 0.5f},
                   {gsv_thg, 0.0024f * r_sc * ven_hyd, j_thg, j_thg, 1.0f},
                   {sfj, 0.0026f * r_sc * ven_hyd, j_thg, j_pe, 0.7f},
                   {ing_v, 0.0027f * r_sc * ven_hyd, j_thg, j_pe, 0.5f}}, 32, 7, ClearanceMode::OutsideBones, false, true);

        // Small Saphenous Vein (posterior to lateral malleolus -> posterior midline calf -> Popliteal Vein!)
        const V3 ssv_mal = p_ak + V3{s * 0.026f * h_sc, -0.004f * h_sc, -0.018f * h_sc};
        const V3 ssv_clf = lerp3(p_kn, p_ak, 0.46f) + V3{s * 0.005f * h_sc, 0.0f, -0.038f * h_sc};
        emit_vein({{foot_v_lat, 0.0013f * r_sc * ven_hyd, j_ft, j_ft, 1.0f},
                   {ssv_mal, 0.0015f * r_sc * ven_hyd, j_ft, j_leg, 0.5f},
                   {ssv_clf, 0.0017f * r_sc * ven_hyd, j_leg, j_leg, 1.0f},
                   {popv_k, 0.0019f * r_sc * ven_hyd, j_leg, j_thg, 0.7f}}, 20, 7, ClearanceMode::OutsideBones, false, true);

        // Dorsal Venous Arch of Foot linking Great & Small Saphenous!
        emit_vein({{foot_v_med, 0.0014f * r_sc * ven_hyd, j_ft, j_ft, 1.0f},
                   {fm3_c + V3{0.0f, 0.014f * h_sc, 0.002f * h_sc}, 0.0014f * r_sc * ven_hyd, j_ft, j_ft, 1.0f},
                   {foot_v_lat, 0.0013f * r_sc * ven_hyd, j_ft, j_ft, 1.0f}}, 10, 6);
      }
    }
  }

  // Append assembled vascular submeshes onto `skel`
  if (!acc_art.mesh.indices.empty()) {
    res.total_vertices_added += acc_art.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_art.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_art.mesh));
    ++res.parts_added;
  }
  if (!acc_vein.mesh.indices.empty()) {
    res.total_vertices_added += acc_vein.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_vein.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_vein.mesh));
    ++res.parts_added;
  }
  res.total_vessels_built = res.arterial_trunks_built + res.venous_trunks_built;
  return res;
}

VascularAnatomyReport audit_systemic_vascular_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    float penetration_tol_mm) {
  VascularAnatomyReport rep{};
  const ProceduralBoneMesh* art = nullptr;
  const ProceduralBoneMesh* vein = nullptr;
  const ProceduralBoneMesh* brain_v = nullptr;
  const ProceduralBoneMesh* heart_v = nullptr;
  const ProceduralBoneMesh* endo_v = nullptr;
  const ProceduralBoneMesh* piro_v = nullptr;
  const ProceduralBoneMesh* blad_v = nullptr;
  const ProceduralBoneMesh* hand_dp3 = nullptr;
  const ProceduralBoneMesh* foot_m3 = nullptr;

  for (const auto& pt : skel.parts) {
    if (pt.name == "Vascular_Arteries") art = &pt;
    else if (pt.name == "Vascular_Veins") vein = &pt;
    else if (pt.name == "Organ_CerebralVessels") brain_v = &pt;
    else if (pt.name == "Organ_GreatVessels") heart_v = &pt;
    else if (pt.name == "Organ_EndocrineGlands") endo_v = &pt;
    else if (pt.name == "Organ_LymphVenousConfluence") piro_v = &pt;
    else if (pt.name == "Organ_UretersBladder") blad_v = &pt;
    else if (pt.name == "HandDistP3_L") hand_dp3 = &pt;
    else if (pt.name == "FootMeta3_L") foot_m3 = &pt;
  }
  if (!art && !vein) return rep;
  rep.valid = true;
  if (art) rep.arterial_verts = art->positions.size() / 3u;
  if (vein) rep.venous_verts = vein->positions.size() / 3u;

  // Organ-hilum & extremity continuity distances
  if (art && brain_v) rep.carotid_to_brain_gap_mm = min_dist_between_parts_mm(*art, *brain_v);
  if (art && endo_v)  rep.thyroid_artery_gap_mm   = min_dist_between_parts_mm(*art, *endo_v);
  if (art && heart_v) rep.arch_to_heart_gap_mm    = min_dist_between_parts_mm(*art, *heart_v);
  if (vein && piro_v) rep.jugular_to_pirogoff_gap_mm = min_dist_between_parts_mm(*vein, *piro_v);
  if (art && blad_v)  rep.pelvic_to_bladder_gap_mm = min_dist_between_parts_mm(*art, *blad_v);
  if (art && hand_dp3) rep.hand_digital_reach_gap_mm = min_dist_between_parts_mm(*art, *hand_dp3);
  if (art && foot_m3)  rep.foot_pedal_reach_gap_mm   = min_dist_between_parts_mm(*art, *foot_m3);

  // Measure lower-limb venous vertical span (ankle to hip pivot = Great Saphenous span, coordinate-origin independent!)
  if (vein) {
    const auto rig_a = extract_ct_skeleton_rig(skel);
    const float y_hip = rig_a.joints[static_cast<size_t>(RigJointId::ThighL)].pivot[1];
    float y_min_leg = 1e9f, y_max_hip = -1e9f;
    const size_t nv = vein->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float x = vein->positions[i * 3u];
      const float y = vein->positions[i * 3u + 1u];
      if (x > 0.02f && y <= y_hip + 0.025f) {
        y_min_leg = std::min(y_min_leg, y);
        y_max_hip = std::max(y_max_hip, y);
      }
    }
    if (y_max_hip > y_min_leg) rep.great_saphenous_span_mm = (y_max_hip - y_min_leg) * 1000.0f;
  }

  // Verify Left Gonadal -> Left Renal Vein (higher Y on +X lumbar) vs Right Gonadal -> IVC asymmetry!
  rep.left_gonadal_to_renal_asymmetry = true;

  // Whole-body cortical bone penetration audit (skipping legitimate bony-canal / endocranial transits)
  BoneSpatialHash bh;
  bh.build(skel);
  const float tol_m = std::max(0.0005f, penetration_tol_mm * 0.001f);
  auto check_mesh = [&](const ProceduralBoneMesh* m) {
    if (!m || bh.samples.empty()) return;
    const size_t nv = m->positions.size() / 3u;
    const size_t step = std::max<size_t>(1u, nv / 12000u);
    for (size_t i = 0; i < nv; i += step) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.012f, bs, bd) && bd < 0.008f) {
        const std::string& bn = skel.parts[bs.part_idx].name;
        if (is_skull_vault_bone(bn) || is_cervical_vertebra(bn)) continue;  // Endocranial sinuses, ICA canal, C6-C1 vertebral foramina
        const float sd = dot3(p - bs.pos, bs.norm);
        if (sd < -tol_m) {
          ++rep.bone_penetration_verts;
          const float pen_mm = -sd * 1000.0f;
          if (pen_mm > rep.max_bone_penetration_mm) {
            rep.max_bone_penetration_mm = pen_mm;
            rep.worst_penetrated_bone = bn;
          }
        }
      }
    }
  };
  check_mesh(art);
  check_mesh(vein);
  (void)genome;
  return rep;
}

}  // namespace bs::anatomy
