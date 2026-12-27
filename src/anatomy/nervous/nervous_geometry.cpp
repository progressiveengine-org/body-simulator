// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/nervous/nervous_internal.h"

namespace bs::anatomy::nervous_detail {

namespace {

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

}  // namespace

void BoneSpatialHash::build(const ProceduralSkeleton& skel) {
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

bool BoneSpatialHash::push_outside_bones(V3& p, float min_clear_m) const {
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

void NerveMeshAccum::append_submesh(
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

void append_nerve_tube(
    NerveMeshAccum& acc,
    const std::vector<NerveCtrl>& ctrl,
    int rings,
    int segs,
    bool enforce_bone_clear,
    const BoneSpatialHash* bh,
    size_t& push_counter,
    bool pin_start,
    bool pin_end,
    float oval_ratio) {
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
    int lat_segs,
    int lon_segs) {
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

}  // namespace bs::anatomy::nervous_detail
