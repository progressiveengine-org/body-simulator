// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/nervous/nervous_internal.h"

#include "core/parallel_for.h"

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

inline V3 initial_ortho_axis(const V3& t) noexcept {
  const float ax = std::fabs(t.x);
  const float ay = std::fabs(t.y);
  const float az = std::fabs(t.z);
  V3 ref{0.0f, 0.0f, 1.0f};
  if (ax <= ay && ax <= az) {
    ref = {1.0f, 0.0f, 0.0f};
  } else if (ay <= az) {
    ref = {0.0f, 1.0f, 0.0f};
  }
  return norm3(cross3(ref, t));
}

/// Wang et al. (2008) double-reflection Rotation-Minimizing Frames `(b_n, b_b, tang)`
/// with right-handed orientation (`b_n x b_b = tang`, `tang x b_n = b_b`) and zero twist kinks.
void compute_nerve_rmf_frames(
    const std::vector<V3>& spine,
    std::vector<V3>& tang_out,
    std::vector<V3>& bn_out,
    std::vector<V3>& bb_out) {
  const size_t n = spine.size();
  tang_out.resize(n);
  bn_out.resize(n);
  bb_out.resize(n);
  if (n < 2u) {
    if (n == 1u) {
      tang_out[0] = {0.0f, 1.0f, 0.0f};
      bn_out[0] = {1.0f, 0.0f, 0.0f};
      bb_out[0] = {0.0f, 0.0f, 1.0f};
    }
    return;
  }

  for (size_t i = 0; i < n; ++i) {
    V3 d{};
    if (i == 0u) {
      d = spine[1] - spine[0];
    } else if (i + 1u == n) {
      d = spine[n - 1u] - spine[n - 2u];
    } else {
      d = spine[i + 1u] - spine[i - 1u];
      if (len3(d) < 1e-7f) d = spine[i + 1u] - spine[i];
      if (len3(d) < 1e-7f) d = spine[i] - spine[i - 1u];
    }
    if (len3(d) < 1e-7f) {
      tang_out[i] = (i > 0u) ? tang_out[i - 1u] : V3{0.0f, 1.0f, 0.0f};
    } else {
      tang_out[i] = norm3(d);
    }
  }
  if (len3(spine[1] - spine[0]) < 1e-7f) {
    for (size_t i = 1u; i < n; ++i) {
      if (len3(spine[i] - spine[0]) >= 1e-7f) {
        tang_out[0] = norm3(spine[i] - spine[0]);
        break;
      }
    }
  }

  bn_out[0] = initial_ortho_axis(tang_out[0]);
  bb_out[0] = norm3(cross3(tang_out[0], bn_out[0]));

  for (size_t i = 1u; i < n; ++i) {
    const V3& t_prev = tang_out[i - 1u];
    const V3& t_curr = tang_out[i];
    const V3& n_prev = bn_out[i - 1u];
    const V3 v1 = spine[i] - spine[i - 1u];
    const float c1 = dot3(v1, v1);
    V3 n_curr{};
    if (c1 > 1e-12f) {
      const float inv_c1 = 2.0f / c1;
      const V3 r_l = n_prev - v1 * (inv_c1 * dot3(v1, n_prev));
      const V3 t_l = t_prev - v1 * (inv_c1 * dot3(v1, t_prev));
      const V3 v2 = t_curr - t_l;
      const float c2 = dot3(v2, v2);
      n_curr = (c2 > 1e-12f) ? (r_l - v2 * ((2.0f / c2) * dot3(v2, r_l))) : r_l;
    } else {
      const V3 rot_ax = cross3(t_prev, t_curr);
      const float sin_a = len3(rot_ax);
      if (sin_a > 1e-5f) {
        const V3 k = rot_ax * (1.0f / sin_a);
        const float cos_a = std::clamp(dot3(t_prev, t_curr), -1.0f, 1.0f);
        n_curr = n_prev * cos_a + cross3(k, n_prev) * sin_a + k * (dot3(k, n_prev) * (1.0f - cos_a));
      } else {
        n_curr = n_prev;
      }
    }
    n_curr = n_curr - t_curr * dot3(n_curr, t_curr);
    if (len3(n_curr) < 1e-5f) {
      n_curr = initial_ortho_axis(t_curr);
    } else {
      n_curr = norm3(n_curr);
    }
    bn_out[i] = n_curr;
    bb_out[i] = norm3(cross3(t_curr, n_curr));
  }
}

}  // namespace

void BoneSpatialHash::build(const ProceduralSkeleton& skel) {
  pts.clear();
  grid.clear();
  struct PartSpan {
    size_t part_idx = 0u;
    size_t stride = 1u;
    size_t offset = 0u;
    bool cranial_vault = false;
  };
  std::vector<PartSpan> spans;
  spans.reserve(skel.parts.size());
  size_t total = 0u;
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (!is_rigid_cortical_bone(pt)) continue;
    const size_t nv = pt.positions.size() / 3u;
    if (nv == 0u) continue;
    const size_t stride = std::max<size_t>(1u, nv / 900u);
    const size_t cnt = (nv + stride - 1u) / stride;
    spans.push_back({pi, stride, total, is_cranial_foramen_bone(pt.name)});
    total += cnt;
  }
  if (total == 0u) return;

  pts.resize(total);
  std::vector<int64_t> keys(total);
  const float inv_cell = 1.0f / kCell;

  bs::parallel_for(0u, spans.size(), [&](size_t si) {
    const PartSpan& sp = spans[si];
    const auto& pt = skel.parts[sp.part_idx];
    const size_t nv = pt.positions.size() / 3u;
    const bool has_n = (pt.normals.size() == nv * 3u);
    size_t dst = sp.offset;
    for (size_t i = 0; i < nv; i += sp.stride) {
      Sample s{};
      s.p = {pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      s.n = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                  : V3{0.0f, 1.0f, 0.0f};
      s.cranial_vault = sp.cranial_vault;
      pts[dst] = s;
      const int ix = static_cast<int>(std::floor(s.p.x * inv_cell));
      const int iy = static_cast<int>(std::floor(s.p.y * inv_cell));
      const int iz = static_cast<int>(std::floor(s.p.z * inv_cell));
      keys[dst] = key_of(ix, iy, iz);
      ++dst;
    }
  });

  if (total >= 8192u && bs::default_num_threads() > 1u) {
    constexpr size_t kShards = 8u;
    std::array<std::unordered_map<int64_t, std::vector<uint32_t>>, kShards> shards;
    bs::parallel_for(0u, kShards, [&](size_t sh) {
      auto& local = shards[sh];
      local.max_load_factor(0.5f);
      local.reserve(total / (kShards * 4u) + 64u);
      for (size_t idx = 0; idx < total; ++idx) {
        const int64_t k = keys[idx];
        const size_t s = static_cast<size_t>((static_cast<uint64_t>(k) * 11400714819323198485ULL) >> 61);
        if (s == sh) local[k].push_back(static_cast<uint32_t>(idx));
      }
    });
    size_t unique_cells = 0u;
    for (size_t sh = 0; sh < kShards; ++sh) unique_cells += shards[sh].size();
    grid.max_load_factor(0.5f);
    grid.reserve(unique_cells + 32u);
    for (size_t sh = 0; sh < kShards; ++sh) {
      for (auto& kv : shards[sh]) {
        grid.emplace(kv.first, std::move(kv.second));
      }
    }
  } else {
    grid.max_load_factor(0.5f);
    grid.reserve(total / 2u + 128u);
    for (size_t idx = 0; idx < total; ++idx) {
      grid[keys[idx]].push_back(static_cast<uint32_t>(idx));
    }
  }
}

bool BoneSpatialHash::push_outside_bones(V3& p, float min_clear_m) const {
  if (grid.empty()) return false;
  const float inv_cell = 1.0f / kCell;
  const int cx = static_cast<int>(std::floor(p.x * inv_cell));
  const int cy = static_cast<int>(std::floor(p.y * inv_cell));
  const int cz = static_cast<int>(std::floor(p.z * inv_cell));
  const float search_r = min_clear_m + 0.008f;
  const float r_pad = search_r + 1e-5f;
  const int dx0 = std::max(-1, static_cast<int>(std::floor((p.x - r_pad) * inv_cell)) - cx);
  const int dx1 = std::min(1, static_cast<int>(std::floor((p.x + r_pad) * inv_cell)) - cx);
  const int dy0 = std::max(-1, static_cast<int>(std::floor((p.y - r_pad) * inv_cell)) - cy);
  const int dy1 = std::min(1, static_cast<int>(std::floor((p.y + r_pad) * inv_cell)) - cy);
  const int dz0 = std::max(-1, static_cast<int>(std::floor((p.z - r_pad) * inv_cell)) - cz);
  const int dz1 = std::min(1, static_cast<int>(std::floor((p.z + r_pad) * inv_cell)) - cz);

  float best_d2 = search_r * search_r;
  const Sample* best = nullptr;
  for (int dx = dx0; dx <= dx1; ++dx) {
    for (int dy = dy0; dy <= dy1; ++dy) {
      for (int dz = dz0; dz <= dz1; ++dz) {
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
  const size_t ni = tris.size();
  if (nv < 3u || ni < 3u) return;
  const size_t prev_v = mesh.positions.size() / 3u;
  const size_t prev_i = mesh.indices.size();
  const uint32_t base = static_cast<uint32_t>(prev_v);
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t i = 0; i + 2u < ni; i += 3u) {
    const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
    nrm[a] = nrm[a] + cr;
    nrm[b] = nrm[b] + cr;
    nrm[c] = nrm[c] + cr;
  }

  const size_t new_v = prev_v + nv;
  mesh.positions.resize(new_v * 3u);
  mesh.normals.resize(new_v * 3u);
  mesh.vertex_ao.resize(new_v);
  mesh.vertex_material.resize(new_v);
  mesh.vertex_joint_id.resize(new_v);
  mesh.vertex_joint_id_b.resize(new_v);
  mesh.vertex_joint_w_a.resize(new_v);
  const uint8_t mat_u8 = static_cast<uint8_t>(mesh.material);

  auto write_vert = [&](size_t i) {
    const size_t dst = prev_v + i;
    const V3 n = norm3(nrm[i]);
    mesh.positions[dst * 3u + 0u] = pts[i].x;
    mesh.positions[dst * 3u + 1u] = pts[i].y;
    mesh.positions[dst * 3u + 2u] = pts[i].z;
    mesh.normals[dst * 3u + 0u] = n.x;
    mesh.normals[dst * 3u + 1u] = n.y;
    mesh.normals[dst * 3u + 2u] = n.z;
    mesh.vertex_ao[dst] = (i < ao_v.size()) ? ao_v[i] : 230u;
    mesh.vertex_material[dst] = mat_u8;
    mesh.vertex_joint_id[dst] = (i < ja_v.size()) ? ja_v[i] : 0u;
    mesh.vertex_joint_id_b[dst] = (i < jb_v.size()) ? jb_v[i] : 0u;
    mesh.vertex_joint_w_a[dst] = (i < wa_v.size()) ? wa_v[i] : 1.0f;
  };
  if (nv >= 16384u && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, nv, write_vert);
  } else {
    for (size_t i = 0; i < nv; ++i) write_vert(i);
  }

  mesh.indices.resize(prev_i + ni);
  for (size_t k = 0; k < ni; ++k) {
    mesh.indices[prev_i + k] = base + tris[k];
  }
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

  const size_t n_rings = static_cast<size_t>(rings);
  std::vector<V3> spine(n_rings);
  std::vector<float> rad(n_rings);
  std::vector<uint8_t> ja_r(n_rings);
  std::vector<uint8_t> jb_r(n_rings);
  std::vector<float> wa_r(n_rings);
  std::vector<uint8_t> pushed_flag(n_rings, 0u);

  const int nc = static_cast<int>(ctrl.size());
  auto eval_ring_spine = [&](size_t r_idx) {
    const int ri = static_cast<int>(r_idx);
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
        pushed_flag[r_idx] = 1u;
      }
    }
    spine[r_idx] = pt;
    rad[r_idx] = std::max(0.00028f, r);
    const auto& src = (lt < 0.5f) ? ctrl[static_cast<size_t>(i1)] : ctrl[static_cast<size_t>(i2)];
    ja_r[r_idx] = src.j_a;
    jb_r[r_idx] = src.j_b;
    wa_r[r_idx] = src.w_a;
  };

  if (enforce_bone_clear && bh && rings >= 128 && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, n_rings, eval_ring_spine);
  } else {
    for (size_t ri = 0; ri < n_rings; ++ri) eval_ring_spine(ri);
  }
  for (uint8_t f : pushed_flag) push_counter += f;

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

  // Twist-free Wang et al. (2008) double-reflection Rotation-Minimizing Frames along nerve trunk.
  std::vector<V3> tang_r, bn_r, bb_r;
  compute_nerve_rmf_frames(spine, tang_r, bn_r, bb_r);

  const size_t n_segs = static_cast<size_t>(segs);
  const size_t ring_verts = n_rings * n_segs;
  const size_t total_verts = ring_verts + 2u;
  std::vector<V3> pts(total_verts);
  std::vector<uint8_t> ao_v(total_verts), ja_v(total_verts), jb_v(total_verts);
  std::vector<float> wa_v(total_verts);

  std::vector<float> cos_flute(n_segs), sin_flute(n_segs);
  for (int si = 0; si < segs; ++si) {
    const float ang = (2.0f * kPi * static_cast<float>(si)) / static_cast<float>(segs);
    const float flute = 1.0f + 0.035f * std::cos(3.0f * ang);
    cos_flute[static_cast<size_t>(si)] = std::cos(ang) * flute;
    sin_flute[static_cast<size_t>(si)] = std::sin(ang) * flute;
  }

  const float inv_sqrt_oval = 1.0f / std::sqrt(std::max(0.5f, oval_ratio));
  auto build_ring = [&](size_t ri) {
    const float r = rad[ri];
    const float r_major = r * oval_ratio;
    const float r_minor = r * inv_sqrt_oval;
    const float end_ao = (ri == 0u || ri + 1u == n_rings) ? 0.88f : 1.0f;
    const uint8_t ao_u8 = static_cast<uint8_t>(std::clamp(236.0f * end_ao, 175.0f, 246.0f));
    const V3& ctr = spine[ri];
    const V3& bn = bn_r[ri];
    const V3& bb = bb_r[ri];
    const size_t base = ri * n_segs;
    for (size_t si = 0; si < n_segs; ++si) {
      const size_t idx = base + si;
      pts[idx] = ctr + bn * (cos_flute[si] * r_major) + bb * (sin_flute[si] * r_minor);
      ao_v[idx] = ao_u8;
      ja_v[idx] = ja_r[ri];
      jb_v[idx] = jb_r[ri];
      wa_v[idx] = wa_r[ri];
    }
  };
  if (ring_verts >= 4096u && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, n_rings, build_ring);
  } else {
    for (size_t ri = 0; ri < n_rings; ++ri) build_ring(ri);
  }

  // Smooth rounded watertight dome caps aligned with outward terminal tangents.
  const uint32_t cap0 = static_cast<uint32_t>(ring_verts);
  pts[cap0] = spine.front() - tang_r.front() * (rad.front() * 0.45f);
  ao_v[cap0] = 216u; ja_v[cap0] = ja_r.front(); jb_v[cap0] = jb_r.front(); wa_v[cap0] = wa_r.front();
  const uint32_t cap1 = static_cast<uint32_t>(ring_verts + 1u);
  pts[cap1] = spine.back() + tang_r.back() * (rad.back() * 0.45f);
  ao_v[cap1] = 216u; ja_v[cap1] = ja_r.back(); jb_v[cap1] = jb_r.back(); wa_v[cap1] = wa_r.back();

  // Verified outward CCW 2-manifold winding matching right-handed (b_n, b_b, tang) frame and dome caps.
  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((rings - 1) * segs * 6 + segs * 6));
  for (int ri = 0; ri + 1 < rings; ++ri) {
    const uint32_t r0 = static_cast<uint32_t>(ri * segs);
    const uint32_t r1 = static_cast<uint32_t>((ri + 1) * segs);
    for (int si = 0; si < segs; ++si) {
      const uint32_t s0 = static_cast<uint32_t>(si);
      const uint32_t s1 = static_cast<uint32_t>((si + 1) % segs);
      tris.push_back(r0 + s0); tris.push_back(r0 + s1); tris.push_back(r1 + s1);
      tris.push_back(r0 + s0); tris.push_back(r1 + s1); tris.push_back(r1 + s0);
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
  if (lat_segs < 2 || lon_segs < 4) return;
  const V3 u = norm3(axis_dir);
  const V3 vx = initial_ortho_axis(u);
  const V3 vz = norm3(cross3(vx, u));  // Right-handed (vx, u, vz): vx x u = vz, u x vz = vx

  const size_t n_int_rings = static_cast<size_t>(lat_segs - 1);
  const size_t nv = 2u + n_int_rings * static_cast<size_t>(lon_segs);
  std::vector<V3> pts;
  std::vector<uint8_t> ao_v, ja_v, jb_v;
  std::vector<float> wa_v;
  pts.reserve(nv);
  ao_v.reserve(nv);
  ja_v.reserve(nv);
  jb_v.reserve(nv);
  wa_v.reserve(nv);

  // Single watertight south pole vertex (-u).
  const uint32_t south_idx = 0u;
  pts.push_back(center - u * ry_axis);
  ao_v.push_back(214u); ja_v.push_back(j_a); jb_v.push_back(j_b); wa_v.push_back(w_a);

  for (int il = 1; il < lat_segs; ++il) {
    const float v = static_cast<float>(il) / static_cast<float>(lat_segs);
    const float phi = (v - 0.5f) * kPi;
    const float cp = std::cos(phi);
    const float sp = std::sin(phi);
    const float spindle = 1.0f - 0.10f * sp * sp;
    const uint8_t ao_u8 = static_cast<uint8_t>(214 + static_cast<int>(24.0f * cp));
    for (int io = 0; io < lon_segs; ++io) {
      const float th = (2.0f * kPi * static_cast<float>(io)) / static_cast<float>(lon_segs);
      const float lx = cp * std::cos(th) * rx * spindle;
      const float ly = sp * ry_axis;
      const float lz = cp * std::sin(th) * rz * spindle;
      pts.push_back(center + vx * lx + u * ly + vz * lz);
      ao_v.push_back(ao_u8);
      ja_v.push_back(j_a);
      jb_v.push_back(j_b);
      wa_v.push_back(w_a);
    }
  }

  // Single watertight north pole vertex (+u).
  const uint32_t north_idx = static_cast<uint32_t>(pts.size());
  pts.push_back(center + u * ry_axis);
  ao_v.push_back(214u); ja_v.push_back(j_a); jb_v.push_back(j_b); wa_v.push_back(w_a);

  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((lat_segs - 2) * lon_segs * 6 + lon_segs * 6));
  const uint32_t r_first = 1u;
  for (int io = 0; io < lon_segs; ++io) {
    const uint32_t s0 = static_cast<uint32_t>(io);
    const uint32_t s1 = static_cast<uint32_t>((io + 1) % lon_segs);
    tris.push_back(south_idx); tris.push_back(r_first + s0); tris.push_back(r_first + s1);
  }
  for (int il = 0; il + 1 < lat_segs - 1; ++il) {
    const uint32_t r0 = 1u + static_cast<uint32_t>(il * lon_segs);
    const uint32_t r1 = 1u + static_cast<uint32_t>((il + 1) * lon_segs);
    for (int io = 0; io < lon_segs; ++io) {
      const uint32_t s0 = static_cast<uint32_t>(io);
      const uint32_t s1 = static_cast<uint32_t>((io + 1) % lon_segs);
      tris.push_back(r0 + s0); tris.push_back(r1 + s0); tris.push_back(r1 + s1);
      tris.push_back(r0 + s0); tris.push_back(r1 + s1); tris.push_back(r0 + s1);
    }
  }
  const uint32_t r_last = 1u + static_cast<uint32_t>((lat_segs - 2) * lon_segs);
  for (int io = 0; io < lon_segs; ++io) {
    const uint32_t s0 = static_cast<uint32_t>(io);
    const uint32_t s1 = static_cast<uint32_t>((io + 1) % lon_segs);
    tris.push_back(north_idx); tris.push_back(r_last + s1); tris.push_back(r_last + s0);
  }
  acc.append_submesh(pts, tris, ao_v, ja_v, jb_v, wa_v);
}

std::unordered_map<std::string, PartBBox> index_all_parts(const ProceduralSkeleton& skel) {
  const size_t np = skel.parts.size();
  std::vector<PartBBox> boxes(np);
  bs::parallel_for(0u, np, [&](size_t pi) {
    const auto& pt = skel.parts[pi];
    const size_t nv = pt.positions.size() / 3u;
    if (nv == 0u) return;
    PartBBox bb{};
    bb.part_idx = pi;
    for (size_t i = 0; i < nv; ++i) {
      const float x = pt.positions[i * 3u];
      const float y = pt.positions[i * 3u + 1u];
      const float z = pt.positions[i * 3u + 2u];
      bb.bmin.x = std::min(bb.bmin.x, x); bb.bmax.x = std::max(bb.bmax.x, x);
      bb.bmin.y = std::min(bb.bmin.y, y); bb.bmax.y = std::max(bb.bmax.y, y);
      bb.bmin.z = std::min(bb.bmin.z, z); bb.bmax.z = std::max(bb.bmax.z, z);
    }
    bb.ctr = (bb.bmin + bb.bmax) * 0.5f;
    bb.ok = true;
    boxes[pi] = bb;
  });

  std::unordered_map<std::string, PartBBox> mp;
  mp.reserve(np * 2u + 16u);
  for (size_t pi = 0; pi < np; ++pi) {
    if (boxes[pi].ok) mp[skel.parts[pi].name] = boxes[pi];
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
  const float max_d2 = max_snap_m * max_snap_m;

  if (nv >= 65536u && bs::default_num_threads() > 1u) {
    constexpr size_t kBlocks = 32u;
    std::array<float, kBlocks> b_d2{};
    std::array<size_t, kBlocks> b_idx{};
    b_d2.fill(max_d2);
    b_idx.fill(nv);
    const size_t chunk = (nv + kBlocks - 1u) / kBlocks;
    bs::parallel_for(0u, kBlocks, [&](size_t b) {
      const size_t i0 = b * chunk;
      const size_t i1 = std::min(nv, i0 + chunk);
      float best_d2 = max_d2;
      size_t best_i = nv;
      for (size_t i = i0; i < i1; ++i) {
        const float dx = pt.positions[i * 3u] - query.x;
        const float dy = pt.positions[i * 3u + 1u] - query.y;
        const float dz = pt.positions[i * 3u + 2u] - query.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) {
          best_d2 = d2;
          best_i = i;
        }
      }
      b_d2[b] = best_d2;
      b_idx[b] = best_i;
    });
    float best_d2 = max_d2;
    size_t best_i = nv;
    for (size_t b = 0; b < kBlocks; ++b) {
      if (b_idx[b] < nv && (b_d2[b] < best_d2 || (b_d2[b] == best_d2 && b_idx[b] < best_i))) {
        best_d2 = b_d2[b];
        best_i = b_idx[b];
      }
    }
    if (best_i < nv) {
      out_pt = {pt.positions[best_i * 3u], pt.positions[best_i * 3u + 1u], pt.positions[best_i * 3u + 2u]};
      return true;
    }
    return false;
  }

  float best_d2 = max_d2;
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

  const size_t n_a = (na + sa - 1u) / sa;
  const size_t n_b = (nb + sb - 1u) / sb;
  std::vector<V3> b_pts(n_b);
  for (size_t k = 0, j = 0; j < nb; ++k, j += sb) {
    b_pts[k] = {b.positions[j * 3u], b.positions[j * 3u + 1u], b.positions[j * 3u + 2u]};
  }

  if (n_a * n_b < 250000u || bs::default_num_threads() <= 1u) {
    float best2 = 1e9f;
    for (size_t ka = 0; ka < n_a; ++ka) {
      const size_t i = ka * sa;
      const float ax = a.positions[i * 3u];
      const float ay = a.positions[i * 3u + 1u];
      const float az = a.positions[i * 3u + 2u];
      for (size_t kb = 0; kb < n_b; ++kb) {
        const float dx = ax - b_pts[kb].x;
        const float dy = ay - b_pts[kb].y;
        const float dz = az - b_pts[kb].z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best2) best2 = d2;
      }
    }
    return std::sqrt(best2) * 1000.0f;
  }

  constexpr size_t kBlocks = 64u;
  const size_t n_blocks = std::min<size_t>(kBlocks, std::max<size_t>(1u, (n_a + 15u) / 16u));
  std::array<float, kBlocks> block_best{};
  block_best.fill(1e9f);
  const size_t chunk = (n_a + n_blocks - 1u) / n_blocks;

  bs::parallel_for(0u, n_blocks, [&](size_t blk) {
    const size_t ka0 = blk * chunk;
    const size_t ka1 = std::min(n_a, ka0 + chunk);
    float local_best = 1e9f;
    for (size_t ka = ka0; ka < ka1; ++ka) {
      const size_t i = ka * sa;
      const float ax = a.positions[i * 3u];
      const float ay = a.positions[i * 3u + 1u];
      const float az = a.positions[i * 3u + 2u];
      for (size_t kb = 0; kb < n_b; ++kb) {
        const float dx = ax - b_pts[kb].x;
        const float dy = ay - b_pts[kb].y;
        const float dz = az - b_pts[kb].z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < local_best) local_best = d2;
      }
    }
    block_best[blk] = local_best;
  });

  float best2 = 1e9f;
  for (size_t blk = 0; blk < n_blocks; ++blk) {
    best2 = std::min(best2, block_best[blk]);
  }
  return std::sqrt(best2) * 1000.0f;
}

}  // namespace bs::anatomy::nervous_detail
