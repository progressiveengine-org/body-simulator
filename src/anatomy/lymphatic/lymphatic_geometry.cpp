// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/lymphatic/lymphatic_common.h"

namespace bs::anatomy::lymphatic_detail {

bool is_rigid_cortical_bone(const ProceduralBoneMesh& pt) noexcept {
  if (pt.positions.empty()) return false;
  if (pt.name.rfind("Organ_", 0) == 0 || pt.name.rfind("Vascular_", 0) == 0 ||
      pt.name.rfind("Muscles_", 0) == 0 || pt.name.rfind("Body_", 0) == 0 ||
      pt.name.rfind("Ligaments_", 0) == 0 || pt.name.rfind("Nerves_", 0) == 0 ||
      pt.name.rfind("Lymph_", 0) == 0 || pt.name.rfind("Fascia_", 0) == 0 ||
      pt.name.rfind("Adipose_", 0) == 0 || pt.name.rfind("DriveSim_", 0) == 0 ||
      pt.name.rfind("Surgery_", 0) == 0) {
    return false;
  }
  return pt.material == BoneMaterialKind::CorticalBone ||
         pt.material == BoneMaterialKind::CostalCartilage ||
         pt.material == BoneMaterialKind::ArticularCartilage ||
         pt.material == BoneMaterialKind::IntervertebralDisc ||
         pt.material == BoneMaterialKind::PubicSymphysis;
}

void BoneSpatialHash::build(const ProceduralSkeleton& skel) {
  pts.clear();
  grid.clear();
  for (const auto& pt : skel.parts) {
    if (!is_rigid_cortical_bone(pt)) continue;
    const size_t nv = pt.positions.size() / 3u;
    if (nv == 0u) continue;
    const bool has_n = (pt.normals.size() == nv * 3u);
    const size_t stride = std::max<size_t>(1u, nv / 900u);
    for (size_t i = 0; i < nv; i += stride) {
      Sample s{};
      s.p = {pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      s.n = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                  : V3{0.0f, 1.0f, 0.0f};
      const uint32_t idx = static_cast<uint32_t>(pts.size());
      pts.push_back(s);
      const int ix = static_cast<int>(std::floor(s.p.x / kCell));
      const int iy = static_cast<int>(std::floor(s.p.y / kCell));
      const int iz = static_cast<int>(std::floor(s.p.z / kCell));
      grid[key_of(ix, iy, iz)].push_back(idx);
    }
  }
}

bool BoneSpatialHash::nearest(const V3& p, float max_r, Sample& out_s, float& out_d) const {
  const int cx = static_cast<int>(std::floor(p.x / kCell));
  const int cy = static_cast<int>(std::floor(p.y / kCell));
  const int cz = static_cast<int>(std::floor(p.z / kCell));
  float best_d2 = max_r * max_r;
  bool found = false;
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        const auto it = grid.find(key_of(cx + dx, cy + dy, cz + dz));
        if (it == grid.end()) continue;
        for (uint32_t idx : it->second) {
          const Sample& s = pts[idx];
          const V3 d = p - s.p;
          const float d2 = dot3(d, d);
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

bool BoneSpatialHash::push_outside_bones(V3& p, float min_clear_m) const {
  const int cx = static_cast<int>(std::floor(p.x / kCell));
  const int cy = static_cast<int>(std::floor(p.y / kCell));
  const int cz = static_cast<int>(std::floor(p.z / kCell));
  const float r2 = min_clear_m * min_clear_m;
  V3 acc_push{0.0f, 0.0f, 0.0f};
  float max_pen = 0.0f;
  V3 worst_n{0.0f, 0.0f, 1.0f};
  int hits = 0;
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        const auto it = grid.find(key_of(cx + dx, cy + dy, cz + dz));
        if (it == grid.end()) continue;
        for (uint32_t idx : it->second) {
          const Sample& s = pts[idx];
          const V3 diff = p - s.p;
          const float d2 = dot3(diff, diff);
          if (d2 >= r2) continue;
          const float signed_d = dot3(diff, s.n);
          const float pen = min_clear_m - signed_d;
          if (pen <= 0.0f) continue;
          V3 dir = (signed_d <= 0.0004f || d2 < 1e-9f) ? s.n : norm3(diff);
          acc_push = acc_push + dir * pen;
          if (pen > max_pen) {
            max_pen = pen;
            worst_n = dir;
          }
          ++hits;
        }
      }
    }
  }
  if (hits == 0) return false;
  V3 avg = acc_push * (1.0f / static_cast<float>(hits));
  if (len3(avg) < max_pen * 0.25f) {
    // Opposing bone walls cancelled out in a tight corridor (e.g. intercostal / intermetacarpal):
    // glide gently along worst_n + slight anterior/superior relief to exit the pinch without ping-pong!
    avg = norm3(worst_n + V3{0.0f, 0.15f, 0.35f}) * (max_pen * 0.70f);
  } else {
    avg = norm3(avg) * std::min(max_pen * 0.75f + 0.0003f, min_clear_m * 0.90f);
  }
  p = p + avg;
  return true;
}

/// Appends a smooth C1 Catmull-Rom valved / beaded collecting lymphatic vessel with crisp
/// periodic bicuspid lymphangion valve rings along its path (`morph=1, rig=1` fixed topology!).
void LymphMeshAccum::append_beaded_vessel(
    const std::vector<CtrlPt>& ctrl,
    int samples,
    int radial_segs,
    BoneMaterialKind mat,
    float bead_amp,
    float valve_spacing_m,
    const BoneSpatialHash* bh,
    bool enforce_clear,
    size_t& push_counter) {
  if (ctrl.size() < 2u || samples < 3 || radial_segs < 5) return;
  const size_t nc = ctrl.size();
  std::vector<V3> spine(static_cast<size_t>(samples));
  std::vector<float> rad(static_cast<size_t>(samples));
  std::vector<uint8_t> j_a(static_cast<size_t>(samples));
  std::vector<uint8_t> j_b(static_cast<size_t>(samples));
  std::vector<float> w_a(static_cast<size_t>(samples));

  for (int i = 0; i < samples; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(samples - 1);
    const float sf = u * static_cast<float>(nc - 1u);
    const size_t seg = std::min(nc - 2u, static_cast<size_t>(std::floor(sf)));
    const float lt = sf - static_cast<float>(seg);
    const size_t i0 = (seg > 0u) ? (seg - 1u) : 0u;
    const size_t i1 = seg;
    const size_t i2 = seg + 1u;
    const size_t i3 = std::min(nc - 1u, seg + 2u);
    V3 q = catmull_rom(ctrl[i0].p, ctrl[i1].p, ctrl[i2].p, ctrl[i3].p, lt);
    const float r = ctrl[i1].r * (1.0f - lt) + ctrl[i2].r * lt;
    if (enforce_clear && bh) {
      const float clr = std::max(0.0038f, r + 0.0024f);
      for (int pass = 0; pass < 3; ++pass) {
        if (bh->push_outside_bones(q, clr)) {
          ++push_counter;
        } else {
          break;
        }
      }
    }
    spine[static_cast<size_t>(i)] = q;
    rad[static_cast<size_t>(i)] = r;
    const CtrlPt& src = (lt < 0.5f) ? ctrl[i1] : ctrl[i2];
    j_a[static_cast<size_t>(i)] = src.ja;
    j_b[static_cast<size_t>(i)] = src.jb;
    w_a[static_cast<size_t>(i)] = src.wa;
  }

  // Compute cumulative arc length for authentic physiological valve spacing (~10-20 mm)
  std::vector<float> arc(static_cast<size_t>(samples), 0.0f);
  for (int i = 1; i < samples; ++i) {
    arc[static_cast<size_t>(i)] = arc[static_cast<size_t>(i - 1)] +
                                  len3(spine[static_cast<size_t>(i)] - spine[static_cast<size_t>(i - 1)]);
  }
  const float inv_valv = 1.0f / std::max(0.005f, valve_spacing_m);
  for (int i = 0; i < samples; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(samples - 1);
    // Taper gently only at tips so beaded valve silhouette stays vivid along the full vessel
    const float end_env = std::clamp(std::min(t, 1.0f - t) * 8.0f, 0.0f, 1.0f);
    // Bicuspid valve pinch: sharp narrow constriction + rounded lymphangion chamber belly!
    const float phase = arc[static_cast<size_t>(i)] * inv_valv * kPi;
    const float chamber = std::pow(std::fabs(std::sin(phase)), 0.55f);
    const float bead = 1.0f + bead_amp * end_env * (chamber * 1.45f - 0.52f);
    rad[static_cast<size_t>(i)] = std::max(0.00048f, rad[static_cast<size_t>(i)] * bead);
  }

  // Parallel-transport Bishop frame for zero-twist smooth tubular sweep
  const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  V3 prev_t = norm3(spine[1] - spine[0]);
  V3 up = (std::fabs(prev_t.y) < 0.90f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 nrm = norm3(cross3(prev_t, up));
  V3 bin = norm3(cross3(prev_t, nrm));

  const uint8_t mat_u8 = static_cast<uint8_t>(mat);
  for (int i = 0; i < samples; ++i) {
    const V3 cur_t = (i == 0)
                         ? norm3(spine[1] - spine[0])
                         : ((i == samples - 1)
                                ? norm3(spine[static_cast<size_t>(i)] - spine[static_cast<size_t>(i - 1)])
                                : norm3(spine[static_cast<size_t>(i + 1)] - spine[static_cast<size_t>(i - 1)]));
    if (i > 0) {
      const V3 rot_ax = cross3(prev_t, cur_t);
      const float sin_a = len3(rot_ax);
      if (sin_a > 1e-5f) {
        const V3 k = rot_ax * (1.0f / sin_a);
        const float cos_a = std::clamp(dot3(prev_t, cur_t), -1.0f, 1.0f);
        auto rodrigues = [&](const V3& v) -> V3 {
          return v * cos_a + cross3(k, v) * sin_a + k * (dot3(k, v) * (1.0f - cos_a));
        };
        nrm = norm3(rodrigues(nrm));
        nrm = norm3(nrm - cur_t * dot3(nrm, cur_t));
        bin = norm3(cross3(cur_t, nrm));
      }
    }
    prev_t = cur_t;
    const float r = rad[static_cast<size_t>(i)];
    const uint8_t ja = j_a[static_cast<size_t>(i)];
    const uint8_t jb = j_b[static_cast<size_t>(i)];
    const float wa = w_a[static_cast<size_t>(i)];
    const auto f_oct = encode_oct_fiber_i8(cur_t.x, cur_t.y, cur_t.z);
    for (int s = 0; s < radial_segs; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(radial_segs);
      const V3 dir = norm3(nrm * std::cos(ang) + bin * std::sin(ang));
      V3 vp = spine[static_cast<size_t>(i)] + dir * r;
      if (enforce_clear && bh) {
        for (int pass = 0; pass < 4; ++pass) {
          if (!bh->push_outside_bones(vp, 0.0024f)) break;
        }
      }
      mesh.positions.push_back(vp.x);
      mesh.positions.push_back(vp.y);
      mesh.positions.push_back(vp.z);
      mesh.normals.push_back(dir.x);
      mesh.normals.push_back(dir.y);
      mesh.normals.push_back(dir.z);
      mesh.vertex_ao.push_back(234u);
      mesh.vertex_material.push_back(mat_u8);
      mesh.vertex_joint_id.push_back(ja);
      mesh.vertex_joint_id_b.push_back(jb);
      mesh.vertex_joint_w_a.push_back(wa);
      mesh.vertex_fiber_oct.push_back(f_oct[0]);
      mesh.vertex_fiber_oct.push_back(f_oct[1]);
    }
  }

  // Verified outward CCW triangle winding (cross(cur_t, radial_dir) matches +theta!)
  for (int i = 0; i < samples - 1; ++i) {
    for (int s = 0; s < radial_segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % radial_segs);
      const uint32_t a = v_base + static_cast<uint32_t>(i * radial_segs + s);
      const uint32_t b = v_base + static_cast<uint32_t>(i * radial_segs) + sn;
      const uint32_t c = v_base + static_cast<uint32_t>((i + 1) * radial_segs + s);
      const uint32_t d = v_base + static_cast<uint32_t>((i + 1) * radial_segs) + sn;
      mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(d);
      mesh.indices.push_back(a); mesh.indices.push_back(d); mesh.indices.push_back(b);
    }
  }

  // End caps so every duct is watertight
  auto emit_cap = [&](int ring_idx, bool flip) {
    const uint32_t cap_c = static_cast<uint32_t>(mesh.positions.size() / 3u);
    const V3& cp = spine[static_cast<size_t>(ring_idx)];
    const V3 cn = (ring_idx == 0)
                      ? norm3(spine[0] - spine[1])
                      : norm3(spine[static_cast<size_t>(samples - 1)] - spine[static_cast<size_t>(samples - 2)]);
    const auto f_oct = encode_oct_fiber_i8(cn.x, cn.y, cn.z);
    mesh.positions.push_back(cp.x); mesh.positions.push_back(cp.y); mesh.positions.push_back(cp.z);
    mesh.normals.push_back(cn.x);   mesh.normals.push_back(cn.y);   mesh.normals.push_back(cn.z);
    mesh.vertex_ao.push_back(228u);
    mesh.vertex_material.push_back(mat_u8);
    mesh.vertex_joint_id.push_back(j_a[static_cast<size_t>(ring_idx)]);
    mesh.vertex_joint_id_b.push_back(j_b[static_cast<size_t>(ring_idx)]);
    mesh.vertex_joint_w_a.push_back(w_a[static_cast<size_t>(ring_idx)]);
    mesh.vertex_fiber_oct.push_back(f_oct[0]);
    mesh.vertex_fiber_oct.push_back(f_oct[1]);
    for (int s = 0; s < radial_segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % radial_segs);
      const uint32_t a = v_base + static_cast<uint32_t>(ring_idx * radial_segs + s);
      const uint32_t b = v_base + static_cast<uint32_t>(ring_idx * radial_segs) + sn;
      if (flip) {
        mesh.indices.push_back(cap_c); mesh.indices.push_back(b); mesh.indices.push_back(a);
      } else {
        mesh.indices.push_back(cap_c); mesh.indices.push_back(a); mesh.indices.push_back(b);
      }
    }
  };
  emit_cap(0, false);
  emit_cap(samples - 1, true);
}

/// Appends an anatomically sculpted kidney-bean encapsulated lymph node (or lobulated MALT tonsil)
/// with concave medial hilum, outward-verified smooth normals & baked bone clearance!
void LymphMeshAccum::append_lymph_node(
    V3 ctr,
    const V3& long_axis,
    const V3& hilum_dir,
    float len_r,
    float wid_r,
    float thk_r,
    uint8_t ja,
    uint8_t jb,
    float wa,
    BoneMaterialKind mat,
    const BoneSpatialHash* bh,
    bool enforce_clear,
    size_t& push_counter,
    float lobule_amp) {
  if (enforce_clear && bh) {
    const float clr = std::max(0.0040f, std::max(wid_r, thk_r) + 0.0020f);
    for (int pass = 0; pass < 3; ++pass) {
      if (bh->push_outside_bones(ctr, clr)) {
        ++push_counter;
      } else {
        break;
      }
    }
  }

  constexpr int kLat = 7;
  constexpr int kLon = 10;
  const V3 ey = norm3(long_axis);
  V3 ex = hilum_dir - ey * dot3(hilum_dir, ey);
  if (len3(ex) < 0.15f) ex = cross3(ey, (std::fabs(ey.z) < 0.9f) ? V3{0.0f, 0.0f, 1.0f} : V3{1.0f, 0.0f, 0.0f});
  ex = norm3(ex);
  const V3 ez = norm3(cross3(ex, ey));

  const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  const uint8_t mat_u8 = static_cast<uint8_t>(mat);
  const auto f_oct = encode_oct_fiber_i8(ey.x, ey.y, ey.z);

  std::vector<V3> pts;
  pts.reserve(static_cast<size_t>(kLat + 1) * static_cast<size_t>(kLon));
  for (int i = 0; i <= kLat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(kLat);
    const float st = std::sin(th);
    const float ct = std::cos(th);
    for (int j = 0; j < kLon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kLon);
      const float cph = std::cos(ph);
      const float sph = std::sin(ph);
      // Concave hilum dimple along +ex, convex renal-bean arch on -ex + optional MALT crypt bossing
      const float hilum_dimple = (cph > 0.0f) ? (0.34f * std::pow(cph, 1.75f) * st * st) : 0.0f;
      const float bean_bend = -0.15f * (1.0f - ct * ct);
      const float crypt = (lobule_amp > 0.0f)
                              ? (1.0f + lobule_amp * std::sin(3.0f * ph) * std::sin(3.0f * th))
                              : 1.0f;
      const float lx = (st * cph * (1.0f - hilum_dimple) + bean_bend) * wid_r * crypt;
      const float ly = ct * len_r * crypt;
      const float lz = st * sph * thk_r * crypt;
      V3 vp = ctr + ex * lx + ey * ly + ez * lz;
      if (enforce_clear && bh) {
        for (int pass = 0; pass < 4; ++pass) {
          if (!bh->push_outside_bones(vp, 0.0024f)) break;
        }
      }
      pts.push_back(vp);
    }
  }

  const size_t nv = pts.size();
  std::vector<V3> nrms(nv, {0.0f, 0.0f, 0.0f});
  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>(kLat * kLon * 6));
  for (int i = 0; i < kLat; ++i) {
    for (int j = 0; j < kLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
      const uint32_t a = static_cast<uint32_t>(i * kLon + j);
      const uint32_t b = static_cast<uint32_t>(i * kLon) + jn;
      const uint32_t c = static_cast<uint32_t>((i + 1) * kLon + j);
      const uint32_t d = static_cast<uint32_t>((i + 1) * kLon) + jn;
      // Outward winding verified against +ex, +ey, +ez right-handed frame
      const uint32_t tri_pair[6] = {a, d, c, a, b, d};
      for (int t = 0; t < 2; ++t) {
        const uint32_t t0 = tri_pair[t * 3 + 0];
        const uint32_t t1 = tri_pair[t * 3 + 1];
        const uint32_t t2 = tri_pair[t * 3 + 2];
        const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
        nrms[t0] = nrms[t0] + fn;
        nrms[t1] = nrms[t1] + fn;
        nrms[t2] = nrms[t2] + fn;
        tris.push_back(v_base + t0);
        tris.push_back(v_base + t1);
        tris.push_back(v_base + t2);
      }
    }
  }

  for (size_t i = 0; i < nv; ++i) {
    const V3 vn = norm3(nrms[i]);
    mesh.positions.push_back(pts[i].x);
    mesh.positions.push_back(pts[i].y);
    mesh.positions.push_back(pts[i].z);
    mesh.normals.push_back(vn.x);
    mesh.normals.push_back(vn.y);
    mesh.normals.push_back(vn.z);
    mesh.vertex_ao.push_back(230u);
    mesh.vertex_material.push_back(mat_u8);
    mesh.vertex_joint_id.push_back(ja);
    mesh.vertex_joint_id_b.push_back(jb);
    mesh.vertex_joint_w_a.push_back(wa);
    mesh.vertex_fiber_oct.push_back(f_oct[0]);
    mesh.vertex_fiber_oct.push_back(f_oct[1]);
  }
  mesh.indices.insert(mesh.indices.end(), tris.begin(), tris.end());
}

/// Appends the saccular, multi-chambered retroperitoneal Cisterna Chyli ampulla (`ChyleLacteal`).
void LymphMeshAccum::append_cisterna_chyli(
    const std::vector<V3>& ctrl,
    int samples,
    float base_r,
    float belly_r,
    uint8_t ja,
    uint8_t jb,
    float wa,
    const BoneSpatialHash* bh,
    bool enforce_clear,
    size_t& push_counter) {
  if (ctrl.size() < 2u || samples < 6) return;
  std::vector<CtrlPt> cps;
  cps.reserve(ctrl.size());
  for (size_t i = 0; i < ctrl.size(); ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(ctrl.size() - 1u);
    const float env = std::sin(kPi * std::clamp(t, 0.05f, 0.95f));
    const float r = base_r + (belly_r - base_r) * std::pow(env, 0.78f);
    cps.push_back({ctrl[i], r, ja, jb, wa});
  }
  append_beaded_vessel(cps, samples, 12, BoneMaterialKind::ChyleLacteal,
                       0.16f, 0.011f, bh, enforce_clear, push_counter);
}

std::unordered_map<std::string, PartBBox> index_all_parts(const ProceduralSkeleton& skel) {
  std::unordered_map<std::string, PartBBox> pm;
  pm.reserve(skel.parts.size());
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (pt.positions.empty()) continue;
    PartBBox b{};
    b.part_idx = pi;
    const size_t nv = pt.positions.size() / 3u;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = pt.positions[i * 3u];
      const float y = pt.positions[i * 3u + 1u];
      const float z = pt.positions[i * 3u + 2u];
      b.bmin.x = std::min(b.bmin.x, x); b.bmax.x = std::max(b.bmax.x, x);
      b.bmin.y = std::min(b.bmin.y, y); b.bmax.y = std::max(b.bmax.y, y);
      b.bmin.z = std::min(b.bmin.z, z); b.bmax.z = std::max(b.bmax.z, z);
      sx += x; sy += y; sz += z;
    }
    b.ctr = {static_cast<float>(sx / static_cast<double>(nv)),
             static_cast<float>(sy / static_cast<double>(nv)),
             static_cast<float>(sz / static_cast<double>(nv))};
    b.ok = true;
    pm.emplace(pt.name, b);
  }
  return pm;
}

bool snap_to_part_vertex(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& name,
    const V3& target,
    float max_dist_m,
    V3& out_pt) {
  const auto it = pm.find(name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  const size_t stride = std::max<size_t>(1u, nv / 2500u);
  float best2 = max_dist_m * max_dist_m;
  bool hit = false;
  for (size_t i = 0; i < nv; i += stride) {
    const V3 v{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
    const float d2 = dot3(v - target, v - target);
    if (d2 < best2) {
      best2 = d2;
      out_pt = v;
      hit = true;
    }
  }
  return hit;
}

bool part_min_z_near_x(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& name,
    float x_ref,
    float half_dx,
    float& out_min_z) {
  const auto it = pm.find(name);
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

float min_dist_part_to_point_mm(const ProceduralBoneMesh& a, const V3& p) {
  const size_t na = a.positions.size() / 3u;
  if (na == 0u) return 999.0f;
  float best2 = 1e9f;
  for (size_t i = 0; i < na; ++i) {
    const float dx = a.positions[i * 3u] - p.x;
    const float dy = a.positions[i * 3u + 1u] - p.y;
    const float dz = a.positions[i * 3u + 2u] - p.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best2) best2 = d2;
  }
  return std::sqrt(best2) * 1000.0f;
}


}  // namespace bs::anatomy::lymphatic_detail
