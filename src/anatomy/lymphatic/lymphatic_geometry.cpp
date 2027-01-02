// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/lymphatic/lymphatic_common.h"

#include "core/parallel_for.h"

namespace bs::anatomy::lymphatic_detail {

namespace {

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

/// Wang et al. (2008) double-reflection Rotation-Minimizing Frames `(nrm, bin, tang)`
/// with right-handed orientation (`nrm x bin = tang`, `tang x nrm = bin`) and zero twist kinks.
void compute_lymph_rmf_frames(
    const std::vector<V3>& spine,
    std::vector<V3>& tang_out,
    std::vector<V3>& nrm_out,
    std::vector<V3>& bin_out) {
  const size_t n = spine.size();
  tang_out.resize(n);
  nrm_out.resize(n);
  bin_out.resize(n);
  if (n < 2u) {
    if (n == 1u) {
      tang_out[0] = {0.0f, 1.0f, 0.0f};
      nrm_out[0] = {1.0f, 0.0f, 0.0f};
      bin_out[0] = {0.0f, 0.0f, 1.0f};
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

  nrm_out[0] = initial_ortho_axis(tang_out[0]);
  bin_out[0] = norm3(cross3(tang_out[0], nrm_out[0]));

  for (size_t i = 1u; i < n; ++i) {
    const V3& t_prev = tang_out[i - 1u];
    const V3& t_curr = tang_out[i];
    const V3& n_prev = nrm_out[i - 1u];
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
    nrm_out[i] = n_curr;
    bin_out[i] = norm3(cross3(t_curr, n_curr));
  }
}

}  // namespace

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
  struct PartSpan {
    size_t part_idx = 0u;
    size_t stride = 1u;
    size_t offset = 0u;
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
    spans.push_back({pi, stride, total});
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

bool BoneSpatialHash::nearest(const V3& p, float max_r, Sample& out_s, float& out_d) const {
  if (grid.empty()) return false;
  const float inv_cell = 1.0f / kCell;
  const int cx = static_cast<int>(std::floor(p.x * inv_cell));
  const int cy = static_cast<int>(std::floor(p.y * inv_cell));
  const int cz = static_cast<int>(std::floor(p.z * inv_cell));
  const float r_pad = max_r + 1e-5f;
  const int dx0 = std::max(-1, static_cast<int>(std::floor((p.x - r_pad) * inv_cell)) - cx);
  const int dx1 = std::min(1, static_cast<int>(std::floor((p.x + r_pad) * inv_cell)) - cx);
  const int dy0 = std::max(-1, static_cast<int>(std::floor((p.y - r_pad) * inv_cell)) - cy);
  const int dy1 = std::min(1, static_cast<int>(std::floor((p.y + r_pad) * inv_cell)) - cy);
  const int dz0 = std::max(-1, static_cast<int>(std::floor((p.z - r_pad) * inv_cell)) - cz);
  const int dz1 = std::min(1, static_cast<int>(std::floor((p.z + r_pad) * inv_cell)) - cz);

  float best_d2 = max_r * max_r;
  bool found = false;
  for (int dx = dx0; dx <= dx1; ++dx) {
    for (int dy = dy0; dy <= dy1; ++dy) {
      for (int dz = dz0; dz <= dz1; ++dz) {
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
  if (grid.empty()) return false;
  const float inv_cell = 1.0f / kCell;
  const int cx = static_cast<int>(std::floor(p.x * inv_cell));
  const int cy = static_cast<int>(std::floor(p.y * inv_cell));
  const int cz = static_cast<int>(std::floor(p.z * inv_cell));
  const float r_pad = min_clear_m + 1e-5f;
  const int dx0 = std::max(-1, static_cast<int>(std::floor((p.x - r_pad) * inv_cell)) - cx);
  const int dx1 = std::min(1, static_cast<int>(std::floor((p.x + r_pad) * inv_cell)) - cx);
  const int dy0 = std::max(-1, static_cast<int>(std::floor((p.y - r_pad) * inv_cell)) - cy);
  const int dy1 = std::min(1, static_cast<int>(std::floor((p.y + r_pad) * inv_cell)) - cy);
  const int dz0 = std::max(-1, static_cast<int>(std::floor((p.z - r_pad) * inv_cell)) - cz);
  const int dz1 = std::min(1, static_cast<int>(std::floor((p.z + r_pad) * inv_cell)) - cz);

  const float r2 = min_clear_m * min_clear_m;
  V3 acc_push{0.0f, 0.0f, 0.0f};
  float max_pen = 0.0f;
  V3 worst_n{0.0f, 0.0f, 1.0f};
  int hits = 0;
  for (int dx = dx0; dx <= dx1; ++dx) {
    for (int dy = dy0; dy <= dy1; ++dy) {
      for (int dz = dz0; dz <= dz1; ++dz) {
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
    // glide gently along worst_n + slight anterior/superior relief to exit the pinch without ping-pong.
    avg = norm3(worst_n + V3{0.0f, 0.15f, 0.35f}) * (max_pen * 0.70f);
  } else {
    avg = norm3(avg) * std::min(max_pen * 0.75f + 0.0003f, min_clear_m * 0.90f);
  }
  p = p + avg;
  return true;
}

/// Appends a smooth C1 Catmull-Rom valved / beaded collecting lymphatic vessel with crisp
/// periodic bicuspid lymphangion valve rings along its path (`morph=1, rig=1` fixed topology).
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
  const size_t n_samp = static_cast<size_t>(samples);
  const size_t n_rad = static_cast<size_t>(radial_segs);
  std::vector<V3> spine(n_samp);
  std::vector<float> rad(n_samp);
  std::vector<uint8_t> j_a(n_samp);
  std::vector<uint8_t> j_b(n_samp);
  std::vector<float> w_a(n_samp);
  std::vector<uint8_t> spine_pushes(n_samp, 0u);

  auto eval_spine = [&](size_t i) {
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
      uint8_t pcnt = 0u;
      for (int pass = 0; pass < 3; ++pass) {
        if (bh->push_outside_bones(q, clr)) {
          ++pcnt;
        } else {
          break;
        }
      }
      spine_pushes[i] = pcnt;
    }
    spine[i] = q;
    rad[i] = r;
    const CtrlPt& src = (lt < 0.5f) ? ctrl[i1] : ctrl[i2];
    j_a[i] = src.ja;
    j_b[i] = src.jb;
    w_a[i] = src.wa;
  };
  if (enforce_clear && bh && samples >= 128 && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, n_samp, eval_spine);
  } else {
    for (size_t i = 0; i < n_samp; ++i) eval_spine(i);
  }
  for (uint8_t pc : spine_pushes) push_counter += pc;

  // Compute cumulative arc length for authentic physiological valve spacing (~10-20 mm).
  std::vector<float> arc(n_samp, 0.0f);
  for (size_t i = 1u; i < n_samp; ++i) {
    arc[i] = arc[i - 1u] + len3(spine[i] - spine[i - 1u]);
  }
  const float inv_valv = 1.0f / std::max(0.005f, valve_spacing_m);
  for (size_t i = 0; i < n_samp; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(samples - 1);
    const float end_env = std::clamp(std::min(t, 1.0f - t) * 8.0f, 0.0f, 1.0f);
    const float phase = arc[i] * inv_valv * kPi;
    const float chamber = std::pow(std::fabs(std::sin(phase)), 0.55f);
    const float bead = 1.0f + bead_amp * end_env * (chamber * 1.45f - 0.52f);
    rad[i] = std::max(0.00048f, rad[i] * bead);
  }

  // Twist-free double-reflection RMF frame along the beaded lymphatic centerline.
  std::vector<V3> tang_r, nrm_r, bin_r;
  compute_lymph_rmf_frames(spine, tang_r, nrm_r, bin_r);

  std::vector<float> cos_tbl(n_rad), sin_tbl(n_rad);
  for (size_t s = 0; s < n_rad; ++s) {
    const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(radial_segs);
    cos_tbl[s] = std::cos(ang);
    sin_tbl[s] = std::sin(ang);
  }

  const size_t ring_verts = n_samp * n_rad;
  const size_t local_nv = ring_verts + 2u;
  std::vector<V3> pts(local_nv);
  std::vector<std::array<int8_t, 2>> f_oct_v(local_nv);

  auto eval_ring_verts = [&](size_t i) {
    const V3& ctr = spine[i];
    const V3& nr = nrm_r[i];
    const V3& bn = bin_r[i];
    const float r = rad[i];
    const auto f_oct = encode_oct_fiber_i8(tang_r[i].x, tang_r[i].y, tang_r[i].z);
    const size_t base = i * n_rad;
    for (size_t s = 0; s < n_rad; ++s) {
      const V3 dir = norm3(nr * cos_tbl[s] + bn * sin_tbl[s]);
      V3 vp = ctr + dir * r;
      if (enforce_clear && bh) {
        for (int pass = 0; pass < 4; ++pass) {
          if (!bh->push_outside_bones(vp, 0.0024f)) break;
        }
      }
      pts[base + s] = vp;
      f_oct_v[base + s] = f_oct;
    }
  };
  if (enforce_clear && bh && ring_verts >= 512u && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, n_samp, eval_ring_verts);
  } else {
    for (size_t i = 0; i < n_samp; ++i) eval_ring_verts(i);
  }

  // Watertight rounded dome end caps (cleared against cortical bone so zero penetration occurs).
  const uint32_t cap0_local = static_cast<uint32_t>(ring_verts);
  const uint32_t cap1_local = static_cast<uint32_t>(ring_verts + 1u);
  V3 cp0 = spine.front() - tang_r.front() * (rad.front() * 0.42f);
  V3 cp1 = spine.back() + tang_r.back() * (rad.back() * 0.42f);
  if (enforce_clear && bh) {
    for (int pass = 0; pass < 4; ++pass) {
      if (!bh->push_outside_bones(cp0, 0.0024f)) break;
    }
    for (int pass = 0; pass < 4; ++pass) {
      if (!bh->push_outside_bones(cp1, 0.0024f)) break;
    }
  }
  pts[cap0_local] = cp0;
  pts[cap1_local] = cp1;
  f_oct_v[cap0_local] = encode_oct_fiber_i8(-tang_r.front().x, -tang_r.front().y, -tang_r.front().z);
  f_oct_v[cap1_local] = encode_oct_fiber_i8(tang_r.back().x, tang_r.back().y, tang_r.back().z);

  // Verified outward CCW 2-manifold triangulation matching right-handed (nrm, bin, tang) frame.
  const size_t n_side_tris = (n_samp - 1u) * n_rad * 2u;
  const size_t n_cap_tris = n_rad * 2u;
  std::vector<uint32_t> local_tris;
  local_tris.reserve((n_side_tris + n_cap_tris) * 3u);
  for (int i = 0; i < samples - 1; ++i) {
    const uint32_t r0 = static_cast<uint32_t>(i * radial_segs);
    const uint32_t r1 = static_cast<uint32_t>((i + 1) * radial_segs);
    for (int s = 0; s < radial_segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % radial_segs);
      const uint32_t a = r0 + static_cast<uint32_t>(s);
      const uint32_t b = r0 + sn;
      const uint32_t c = r1 + static_cast<uint32_t>(s);
      const uint32_t d = r1 + sn;
      local_tris.push_back(a); local_tris.push_back(b); local_tris.push_back(d);
      local_tris.push_back(a); local_tris.push_back(d); local_tris.push_back(c);
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((samples - 1) * radial_segs);
  for (int s = 0; s < radial_segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % radial_segs);
    local_tris.push_back(cap0_local); local_tris.push_back(sn); local_tris.push_back(static_cast<uint32_t>(s));
    local_tris.push_back(cap1_local); local_tris.push_back(last_r + static_cast<uint32_t>(s)); local_tris.push_back(last_r + sn);
  }

  // Smooth bead-aware area-weighted surface normals capturing bicuspid valve curvature cleanly.
  std::vector<V3> nrms(local_nv, {0.0f, 0.0f, 0.0f});
  for (size_t k = 0; k + 2u < local_tris.size(); k += 3u) {
    const uint32_t t0 = local_tris[k];
    const uint32_t t1 = local_tris[k + 1u];
    const uint32_t t2 = local_tris[k + 2u];
    const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
    nrms[t0] = nrms[t0] + fn;
    nrms[t1] = nrms[t1] + fn;
    nrms[t2] = nrms[t2] + fn;
  }

  const size_t prev_v = mesh.positions.size() / 3u;
  const size_t prev_i = mesh.indices.size();
  const uint32_t v_base = static_cast<uint32_t>(prev_v);
  const uint8_t mat_u8 = static_cast<uint8_t>(mat);

  mesh.positions.resize((prev_v + local_nv) * 3u);
  mesh.normals.resize((prev_v + local_nv) * 3u);
  mesh.vertex_ao.resize(prev_v + local_nv);
  mesh.vertex_material.resize(prev_v + local_nv);
  mesh.vertex_joint_id.resize(prev_v + local_nv);
  mesh.vertex_joint_id_b.resize(prev_v + local_nv);
  mesh.vertex_joint_w_a.resize(prev_v + local_nv);
  mesh.vertex_fiber_oct.resize((prev_v + local_nv) * 2u);

  for (size_t i = 0; i < local_nv; ++i) {
    const size_t dst = prev_v + i;
    const V3 vn = norm3(nrms[i]);
    const size_t ring_i = (i < ring_verts) ? (i / n_rad) : ((i == cap0_local) ? 0u : (n_samp - 1u));
    mesh.positions[dst * 3u + 0u] = pts[i].x;
    mesh.positions[dst * 3u + 1u] = pts[i].y;
    mesh.positions[dst * 3u + 2u] = pts[i].z;
    mesh.normals[dst * 3u + 0u] = vn.x;
    mesh.normals[dst * 3u + 1u] = vn.y;
    mesh.normals[dst * 3u + 2u] = vn.z;
    mesh.vertex_ao[dst] = (i < ring_verts) ? 234u : 228u;
    mesh.vertex_material[dst] = mat_u8;
    mesh.vertex_joint_id[dst] = j_a[ring_i];
    mesh.vertex_joint_id_b[dst] = j_b[ring_i];
    mesh.vertex_joint_w_a[dst] = w_a[ring_i];
    mesh.vertex_fiber_oct[dst * 2u + 0u] = f_oct_v[i][0];
    mesh.vertex_fiber_oct[dst * 2u + 1u] = f_oct_v[i][1];
  }

  mesh.indices.resize(prev_i + local_tris.size());
  for (size_t k = 0; k < local_tris.size(); ++k) {
    mesh.indices[prev_i + k] = v_base + local_tris[k];
  }
}

/// Appends an anatomically sculpted kidney-bean encapsulated lymph node (or lobulated MALT tonsil)
/// with concave medial hilum, watertight single-pole 2-manifold topology, smooth normals & bone clearance.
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
  const V3 ez = norm3(cross3(ex, ey));  // Right-handed (ex, ey, ez): ex x ey = ez

  constexpr size_t kInteriorRings = static_cast<size_t>(kLat - 1);
  constexpr size_t kNv = 2u + kInteriorRings * static_cast<size_t>(kLon);
  std::array<V3, kNv> pts{};

  auto eval_vert = [&](size_t idx) {
    V3 vp{};
    if (idx == 0u) {
      // North pole (th = 0, +ey)
      vp = ctr + ey * len_r;
    } else if (idx + 1u == kNv) {
      // South pole (th = pi, -ey)
      vp = ctr - ey * len_r;
    } else {
      const size_t k = idx - 1u;
      const int i = 1 + static_cast<int>(k / static_cast<size_t>(kLon));
      const int j = static_cast<int>(k % static_cast<size_t>(kLon));
      const float th = kPi * static_cast<float>(i) / static_cast<float>(kLat);
      const float st = std::sin(th);
      const float ct = std::cos(th);
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kLon);
      const float cph = std::cos(ph);
      const float sph = std::sin(ph);
      const float hilum_dimple = (cph > 0.0f) ? (0.34f * std::pow(cph, 1.75f) * st * st) : 0.0f;
      const float bean_bend = -0.15f * (1.0f - ct * ct);
      const float crypt = (lobule_amp > 0.0f)
                              ? (1.0f + lobule_amp * std::sin(3.0f * ph) * std::sin(3.0f * th))
                              : 1.0f;
      const float lx = (st * cph * (1.0f - hilum_dimple) + bean_bend) * wid_r * crypt;
      const float ly = ct * len_r * crypt;
      const float lz = st * sph * thk_r * crypt;
      vp = ctr + ex * lx + ey * ly + ez * lz;
    }
    if (enforce_clear && bh) {
      for (int pass = 0; pass < 4; ++pass) {
        if (!bh->push_outside_bones(vp, 0.0024f)) break;
      }
    }
    pts[idx] = vp;
  };
  if (enforce_clear && bh && kNv >= 256u && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, kNv, eval_vert, 8u);
  } else {
    for (size_t idx = 0; idx < kNv; ++idx) eval_vert(idx);
  }

  const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  const uint8_t mat_u8 = static_cast<uint8_t>(mat);
  const auto f_oct = encode_oct_fiber_i8(ey.x, ey.y, ey.z);

  std::array<V3, kNv> nrms{};
  constexpr size_t kNumTris = static_cast<size_t>(kLon * 2 + (kLat - 2) * kLon * 2);
  std::array<uint32_t, kNumTris * 3u> tris{};
  size_t ti = 0u;

  auto emit_tri = [&](uint32_t t0, uint32_t t1, uint32_t t2) {
    const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
    nrms[t0] = nrms[t0] + fn;
    nrms[t1] = nrms[t1] + fn;
    nrms[t2] = nrms[t2] + fn;
    tris[ti++] = v_base + t0;
    tris[ti++] = v_base + t1;
    tris[ti++] = v_base + t2;
  };

  // Watertight outward CCW north pole fan (pole = 0, ring 1 starts at index 1).
  for (int j = 0; j < kLon; ++j) {
    const uint32_t a = 1u + static_cast<uint32_t>(j);
    const uint32_t b = 1u + static_cast<uint32_t>((j + 1) % kLon);
    emit_tri(0u, b, a);
  }
  // Interior latitude bands.
  for (int i = 0; i < kLat - 2; ++i) {
    const uint32_t r0 = 1u + static_cast<uint32_t>(i * kLon);
    const uint32_t r1 = 1u + static_cast<uint32_t>((i + 1) * kLon);
    for (int j = 0; j < kLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
      const uint32_t a = r0 + static_cast<uint32_t>(j);
      const uint32_t b = r0 + jn;
      const uint32_t c = r1 + static_cast<uint32_t>(j);
      const uint32_t d = r1 + jn;
      emit_tri(a, d, c);
      emit_tri(a, b, d);
    }
  }
  // Watertight outward CCW south pole fan (pole = kNv - 1).
  const uint32_t south = static_cast<uint32_t>(kNv - 1u);
  const uint32_t r_last = 1u + static_cast<uint32_t>((kLat - 2) * kLon);
  for (int j = 0; j < kLon; ++j) {
    const uint32_t a = r_last + static_cast<uint32_t>(j);
    const uint32_t b = r_last + static_cast<uint32_t>((j + 1) % kLon);
    emit_tri(south, a, b);
  }

  const size_t prev_v = mesh.positions.size() / 3u;
  mesh.positions.resize((prev_v + kNv) * 3u);
  mesh.normals.resize((prev_v + kNv) * 3u);
  mesh.vertex_ao.resize(prev_v + kNv);
  mesh.vertex_material.resize(prev_v + kNv);
  mesh.vertex_joint_id.resize(prev_v + kNv);
  mesh.vertex_joint_id_b.resize(prev_v + kNv);
  mesh.vertex_joint_w_a.resize(prev_v + kNv);
  mesh.vertex_fiber_oct.resize((prev_v + kNv) * 2u);

  for (size_t i = 0; i < kNv; ++i) {
    const size_t dst = prev_v + i;
    const V3 vn = norm3(nrms[i]);
    mesh.positions[dst * 3u + 0u] = pts[i].x;
    mesh.positions[dst * 3u + 1u] = pts[i].y;
    mesh.positions[dst * 3u + 2u] = pts[i].z;
    mesh.normals[dst * 3u + 0u] = vn.x;
    mesh.normals[dst * 3u + 1u] = vn.y;
    mesh.normals[dst * 3u + 2u] = vn.z;
    mesh.vertex_ao[dst] = 230u;
    mesh.vertex_material[dst] = mat_u8;
    mesh.vertex_joint_id[dst] = ja;
    mesh.vertex_joint_id_b[dst] = jb;
    mesh.vertex_joint_w_a[dst] = wa;
    mesh.vertex_fiber_oct[dst * 2u + 0u] = f_oct[0];
    mesh.vertex_fiber_oct[dst * 2u + 1u] = f_oct[1];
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
  const size_t np = skel.parts.size();
  std::vector<PartBBox> boxes(np);
  bs::parallel_for(0u, np, [&](size_t pi) {
    const auto& pt = skel.parts[pi];
    if (pt.positions.empty()) return;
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
    boxes[pi] = b;
  });

  std::unordered_map<std::string, PartBBox> pm;
  pm.reserve(np * 2u + 16u);
  for (size_t pi = 0; pi < np; ++pi) {
    if (boxes[pi].ok) pm.emplace(skel.parts[pi].name, boxes[pi]);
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

float min_dist_part_to_point_mm(const ProceduralBoneMesh& a, const V3& p) {
  const size_t na = a.positions.size() / 3u;
  if (na == 0u) return 999.0f;
  if (na >= 32768u && bs::default_num_threads() > 1u) {
    constexpr size_t kBlocks = 32u;
    std::array<float, kBlocks> blk{};
    blk.fill(1e9f);
    const size_t chunk = (na + kBlocks - 1u) / kBlocks;
    bs::parallel_for(0u, kBlocks, [&](size_t b) {
      const size_t i0 = b * chunk;
      const size_t i1 = std::min(na, i0 + chunk);
      float best2 = 1e9f;
      for (size_t i = i0; i < i1; ++i) {
        const float dx = a.positions[i * 3u] - p.x;
        const float dy = a.positions[i * 3u + 1u] - p.y;
        const float dz = a.positions[i * 3u + 2u] - p.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best2) best2 = d2;
      }
      blk[b] = best2;
    });
    float best2 = 1e9f;
    for (size_t b = 0; b < kBlocks; ++b) best2 = std::min(best2, blk[b]);
    return std::sqrt(best2) * 1000.0f;
  }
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
