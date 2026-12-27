// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/vascular/vascular_common.h"

namespace bs::anatomy::vascular_detail {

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

void BoneSpatialHash::build(const ProceduralSkeleton& skel) {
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

bool BoneSpatialHash::nearest(const V3& q, float max_d, Sample& out_s, float& out_d) const {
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

void CranialVaultEnvelope::build(const ProceduralSkeleton& skel) {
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

float CranialVaultEnvelope::sample_inner_r(const V3& dir) const {
  const float phi = std::asin(std::clamp(dir.y, -1.0f, 1.0f));
  const float th = std::atan2(dir.z, dir.x);
  const int ip = std::clamp(static_cast<int>(((phi + 0.5f * kPi) / kPi) * static_cast<float>(kPhi)), 0, kPhi - 1);
  const int it = std::clamp(static_cast<int>(((th + kPi) / (2.0f * kPi)) * static_cast<float>(kTh)), 0, kTh - 1);
  return r_inner[static_cast<size_t>(ip * kTh + it)];
}

void VascularMeshAccum::append_submesh(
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
    bool pin_start,
    bool pin_end,
    uint8_t base_ao) {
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


}  // namespace bs::anatomy::vascular_detail
