// SPDX-License-Identifier: AGPL-3.0-only
/**
 * 12 mm 3D spatial-hash grid indexing 100% of the live underlying muscles, ligaments, bones and
 * organs. Provides the normal-guided cylindrical probes and anterior-surface queries that make
 * every fascia and adipose envelope conform to whatever substrate is currently attached.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/adipose/adipose_common.h"

#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace adipose_detail {

namespace {

constexpr size_t kBodyShards = 64u;
constexpr size_t kHeadShards = 16u;
constexpr float kHeadCell = 0.012f;
constexpr int kHeadCoordBias = 2048;
constexpr int kHeadCoordMin = -2048;
constexpr int kHeadCoordMax = 2047;
// Disjoint top-24-bit tags: body cell_key(ix, iy, iz) always has bits [40..63] all-0 or all-1 for |coord| < 100 m.
constexpr int64_t kHeadGridTag = static_cast<int64_t>(0x5A5A5A0000000000ULL);
constexpr int64_t kHeadMetaKey = static_cast<int64_t>(0x5A5A5B0000000000ULL);

inline size_t mix_shard(int64_t key, size_t mask) noexcept {
  uint64_t x = static_cast<uint64_t>(key);
  x ^= (x >> 33u);
  x *= 0xff51afd7ed558ccdULL;
  x ^= (x >> 33u);
  return static_cast<size_t>(x & static_cast<uint64_t>(mask));
}

inline int64_t head_cell_key(int ix, int iy, int iz) noexcept {
  const uint64_t ux = static_cast<uint64_t>(ix + kHeadCoordBias) & 0xFFFu;
  const uint64_t uy = static_cast<uint64_t>(iy + kHeadCoordBias) & 0xFFFu;
  const uint64_t uz = static_cast<uint64_t>(iz + kHeadCoordBias) & 0xFFFu;
  return static_cast<int64_t>(static_cast<uint64_t>(kHeadGridTag) | (ux << 24u) | (uy << 12u) | uz);
}

inline uint32_t float_to_u32(float v) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

inline float u32_to_float(uint32_t u) noexcept {
  float v = 0.0f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Live substrate spatial-hash grid: spatial keys, joint masks and grid construction.
// ---------------------------------------------------------------------------------------------
int64_t LiveSubstrateGrid::cell_key(int ix, int iy, int iz) noexcept {
  return (static_cast<int64_t>(ix) * 73856093LL) ^
         (static_cast<int64_t>(iy) * 19349663LL) ^
         (static_cast<int64_t>(iz) * 83492791LL);
}

uint32_t LiveSubstrateGrid::region_joint_mask(uint8_t part_region) noexcept {
  auto b = [](RigJointId j) -> uint32_t { return 1u << static_cast<uint8_t>(j); };
  switch (part_region) {
    case 1u:  // Left Arm
      return b(RigJointId::ShoulderL) | b(RigJointId::UpperArmL) | b(RigJointId::ForearmL) | b(RigJointId::HandL);
    case 2u:  // Right Arm
      return b(RigJointId::ShoulderR) | b(RigJointId::UpperArmR) | b(RigJointId::ForearmR) | b(RigJointId::HandR);
    case 3u:  // Left Leg
      return b(RigJointId::PelvisRoot) | b(RigJointId::ThighL) | b(RigJointId::LowerLegL) | b(RigJointId::FootL);
    case 4u:  // Right Leg
      return b(RigJointId::PelvisRoot) | b(RigJointId::ThighR) | b(RigJointId::LowerLegR) | b(RigJointId::FootR);
    default:  // Torso / Neck-Base / Pelvis / Gluteal Core
      return b(RigJointId::PelvisRoot) | b(RigJointId::Lumbar) | b(RigJointId::Thorax) |
             b(RigJointId::Cervical) | b(RigJointId::ShoulderL) | b(RigJointId::ShoulderR) |
             b(RigJointId::ThighL) | b(RigJointId::ThighR);
  }
}

// ---------------------------------------------------------------------------------------------
// Build the 14 mm cell-clustered substrate grid and 12 mm head spatial index in parallel.
// ---------------------------------------------------------------------------------------------
void LiveSubstrateGrid::build(const ProceduralSkeleton& skel, const SkeletonRig& rig, float h_sc) {
  samples.clear();
  grid.clear();
  head_samples.clear();
  bowel_pts.clear();
  h_scale = h_sc;
  has_live_muscles = false;

  const float sh_y = 0.5f * (rig.joints[static_cast<size_t>(RigJointId::UpperArmL)].pivot[1] +
                             rig.joints[static_cast<size_t>(RigJointId::UpperArmR)].pivot[1]);
  const float head_neck_lo_y = sh_y + 0.055f * h_sc;
  const float head_neck_hi_y = sh_y + 0.125f * h_sc;

  struct PartSlice {
    size_t part_idx = 0u;
    size_t i_begin = 0u;
    size_t i_end = 0u;
    size_t stride = 1u;
    uint8_t def_j = 0u;
    bool is_bowel = false;
    bool is_mus = false;
    bool is_head_neck = false;
  };

  std::vector<PartSlice> slices;
  slices.reserve(skel.parts.size() + 128u);

  for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (pt.name == "Organ_SmallIntestine" || pt.name == "Organ_LargeIntestine") {
      const size_t nv = pt.positions.size() / 3u;
      if (nv == 0u) continue;
      const size_t st = std::max<size_t>(1u, nv / 4800u);
      slices.push_back({pi, 0u, nv, st, 0u, true, false, false});
      continue;
    }
    if (!is_musculoskeletal_substrate(pt)) continue;
    const bool is_mus = (pt.name.rfind("Muscles_", 0) == 0);
    if (is_mus) has_live_muscles = true;
    const size_t nv = pt.positions.size() / 3u;
    if (nv == 0u) continue;
    const uint8_t def_j = static_cast<uint8_t>(classify_bone_joint(pt.name));
    // Full resolution (`stride = 1`) on ALL muscles so zero hypertrophied peaks are ever missed!
    const size_t stride = is_mus ? 1u : std::max<size_t>(1u, nv / 4500u);
    const bool is_head_neck = (pt.name == "Muscles_HeadNeck");
    const size_t step_chunk = 16384u * stride;
    for (size_t i0 = 0u; i0 < nv; i0 += step_chunk) {
      const size_t i1 = std::min(nv, i0 + step_chunk);
      slices.push_back({pi, i0, i1, stride, def_j, false, is_mus, is_head_neck});
    }
  }

  struct SliceOut {
    std::vector<V3> bowel;
    std::vector<Sample> head;
    std::vector<int64_t> head_keys;
    std::vector<Sample> body;
    std::vector<int64_t> body_keys;
    std::array<uint32_t, kBodyShards> body_shard_counts{};
    std::array<uint32_t, kHeadShards> head_shard_counts{};
    V3 h_bmin{1e9f, 1e9f, 1e9f};
    V3 h_bmax{-1e9f, -1e9f, -1e9f};
    bool head_grid_ok = true;
  };

  std::vector<SliceOut> outs(slices.size());
  const uint8_t j_cr = static_cast<uint8_t>(RigJointId::Cranium);
  const uint8_t j_md = static_cast<uint8_t>(RigJointId::Mandible);

  bs::parallel_for(
      0u, slices.size(),
      [&](size_t si) {
        const PartSlice& sl = slices[si];
        const auto& pt = skel.parts[sl.part_idx];
        SliceOut& out = outs[si];
        const size_t est = (sl.i_end - sl.i_begin + sl.stride - 1u) / sl.stride;
        if (sl.is_bowel) {
          out.bowel.reserve(est);
          for (size_t i = sl.i_begin; i < sl.i_end; i += sl.stride) {
            out.bowel.push_back({pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]});
          }
          return;
        }
        const size_t nv = pt.positions.size() / 3u;
        const bool has_j = (pt.vertex_joint_id.size() == nv);
        const bool has_n = (pt.normals.size() == nv * 3u);
        if (sl.def_j != j_cr && sl.def_j != j_md) {
          out.body.reserve(est);
          out.body_keys.reserve(est);
        } else {
          out.head.reserve(est);
          out.head_keys.reserve(est);
        }
        for (size_t i = sl.i_begin; i < sl.i_end; i += sl.stride) {
          const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
          const V3 n = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                             : V3{0.0f, 0.0f, 1.0f};
          const uint8_t jid = has_j ? pt.vertex_joint_id[i] : sl.def_j;
          const Sample s{p, n, jid, static_cast<uint8_t>(sl.is_mus ? 1u : 0u)};

          const bool is_head_joint = (jid == j_cr || jid == j_md);
          if (is_head_joint || (sl.is_head_neck && p.y > head_neck_lo_y)) {
            out.head.push_back(s);
            out.h_bmin.x = std::min(out.h_bmin.x, p.x);
            out.h_bmin.y = std::min(out.h_bmin.y, p.y);
            out.h_bmin.z = std::min(out.h_bmin.z, p.z);
            out.h_bmax.x = std::max(out.h_bmax.x, p.x);
            out.h_bmax.y = std::max(out.h_bmax.y, p.y);
            out.h_bmax.z = std::max(out.h_bmax.z, p.z);
            const int hix = static_cast<int>(std::floor(p.x / kHeadCell));
            const int hiy = static_cast<int>(std::floor(p.y / kHeadCell));
            const int hiz = static_cast<int>(std::floor(p.z / kHeadCell));
            if (hix < kHeadCoordMin || hix > kHeadCoordMax ||
                hiy < kHeadCoordMin || hiy > kHeadCoordMax ||
                hiz < kHeadCoordMin || hiz > kHeadCoordMax) {
              out.head_grid_ok = false;
              out.head_keys.push_back(0LL);
            } else {
              const int64_t hk = head_cell_key(hix, hiy, hiz);
              out.head_keys.push_back(hk);
              ++out.head_shard_counts[mix_shard(hk, kHeadShards - 1u)];
            }
            // Keep lower/mid cervical muscles in the body grid too so the mid-neck cuff wraps live SCM/trapezius!
            if (is_head_joint || p.y > head_neck_hi_y) continue;
          }
          const int ix = static_cast<int>(std::floor(p.x / kCell));
          const int iy = static_cast<int>(std::floor(p.y / kCell));
          const int iz = static_cast<int>(std::floor(p.z / kCell));
          const int64_t ck = cell_key(ix, iy, iz);
          out.body.push_back(s);
          out.body_keys.push_back(ck);
          ++out.body_shard_counts[mix_shard(ck, kBodyShards - 1u)];
        }
      },
      1u);

  // Prefix sums for deterministic assembly and lock-free shard scattering.
  const size_t n_slices = slices.size();
  std::vector<size_t> bowel_off(n_slices, 0u);
  std::vector<size_t> head_off(n_slices, 0u);
  std::vector<size_t> body_off(n_slices, 0u);
  std::vector<std::array<uint32_t, kBodyShards>> body_shard_off(n_slices);
  std::vector<std::array<uint32_t, kHeadShards>> head_shard_off(n_slices);
  std::array<uint32_t, kBodyShards> body_shard_tot{};
  std::array<uint32_t, kHeadShards> head_shard_tot{};

  size_t tot_bowel = 0u;
  size_t tot_head = 0u;
  size_t tot_body = 0u;
  V3 h_bmin{1e9f, 1e9f, 1e9f};
  V3 h_bmax{-1e9f, -1e9f, -1e9f};
  bool head_grid_ok = true;

  for (size_t si = 0u; si < n_slices; ++si) {
    const SliceOut& o = outs[si];
    bowel_off[si] = tot_bowel;
    tot_bowel += o.bowel.size();
    head_off[si] = tot_head;
    tot_head += o.head.size();
    body_off[si] = tot_body;
    tot_body += o.body.size();
    if (!o.head.empty()) {
      h_bmin.x = std::min(h_bmin.x, o.h_bmin.x);
      h_bmin.y = std::min(h_bmin.y, o.h_bmin.y);
      h_bmin.z = std::min(h_bmin.z, o.h_bmin.z);
      h_bmax.x = std::max(h_bmax.x, o.h_bmax.x);
      h_bmax.y = std::max(h_bmax.y, o.h_bmax.y);
      h_bmax.z = std::max(h_bmax.z, o.h_bmax.z);
      if (!o.head_grid_ok) head_grid_ok = false;
    }
    for (size_t sh = 0u; sh < kBodyShards; ++sh) {
      body_shard_off[si][sh] = body_shard_tot[sh];
      body_shard_tot[sh] += o.body_shard_counts[sh];
    }
    for (size_t sh = 0u; sh < kHeadShards; ++sh) {
      head_shard_off[si][sh] = head_shard_tot[sh];
      head_shard_tot[sh] += o.head_shard_counts[sh];
    }
  }

  bowel_pts.resize(tot_bowel);
  head_samples.resize(tot_head);
  std::vector<Sample> raw_body(tot_body);

  struct KeyId {
    int64_t key = 0LL;
    uint32_t id = 0u;
  };
  std::array<std::vector<KeyId>, kBodyShards> body_shards;
  for (size_t sh = 0u; sh < kBodyShards; ++sh) {
    body_shards[sh].resize(body_shard_tot[sh]);
  }
  std::array<std::vector<KeyId>, kHeadShards> head_shards;
  if (head_grid_ok && tot_head > 0u) {
    for (size_t sh = 0u; sh < kHeadShards; ++sh) {
      head_shards[sh].resize(head_shard_tot[sh]);
    }
  }

  bs::parallel_for(
      0u, n_slices,
      [&](size_t si) {
        const SliceOut& o = outs[si];
        if (!o.bowel.empty()) {
          std::copy(o.bowel.begin(), o.bowel.end(), bowel_pts.begin() + static_cast<std::ptrdiff_t>(bowel_off[si]));
        }
        if (!o.head.empty()) {
          const size_t ho = head_off[si];
          std::copy(o.head.begin(), o.head.end(), head_samples.begin() + static_cast<std::ptrdiff_t>(ho));
          if (head_grid_ok) {
            auto pos = head_shard_off[si];
            for (size_t k = 0u; k < o.head_keys.size(); ++k) {
              const int64_t hk = o.head_keys[k];
              const size_t sh = mix_shard(hk, kHeadShards - 1u);
              head_shards[sh][pos[sh]++] = {hk, static_cast<uint32_t>(ho + k)};
            }
          }
        }
        if (!o.body.empty()) {
          const size_t bo = body_off[si];
          std::copy(o.body.begin(), o.body.end(), raw_body.begin() + static_cast<std::ptrdiff_t>(bo));
          auto pos = body_shard_off[si];
          for (size_t k = 0u; k < o.body_keys.size(); ++k) {
            const int64_t ck = o.body_keys[k];
            const size_t sh = mix_shard(ck, kBodyShards - 1u);
            body_shards[sh][pos[sh]++] = {ck, static_cast<uint32_t>(bo + k)};
          }
        }
      },
      1u);

  // Free per-slice scratch buffers early to minimize peak memory footprint.
  outs.clear();
  outs.shrink_to_fit();

  // Sort body and head shards in one fused parallel_for (POD BodyCellRun avoids concurrent tiny mallocs).
  struct BodyCellRun {
    int64_t key = 0LL;
    std::array<uint32_t, 10> meta{};
  };
  std::array<std::vector<BodyCellRun>, kBodyShards> body_cell_runs;
  std::array<std::vector<std::pair<int64_t, std::vector<uint32_t>>>, kHeadShards> head_cell_lists;
  std::array<uint32_t, kBodyShards> body_shard_base{};
  {
    uint32_t cur = 0u;
    for (size_t sh = 0u; sh < kBodyShards; ++sh) {
      body_shard_base[sh] = cur;
      cur += body_shard_tot[sh];
    }
  }
  samples.resize(tot_body);

  const size_t n_head_tasks = (head_grid_ok && tot_head > 0u) ? kHeadShards : 0u;
  bs::parallel_for(
      0u, kBodyShards + n_head_tasks,
      [&](size_t task_idx) {
        if (task_idx < kBodyShards) {
          const size_t sh = task_idx;
          auto& pairs = body_shards[sh];
          if (pairs.empty()) return;
          std::sort(pairs.begin(), pairs.end(), [](const KeyId& a, const KeyId& b) noexcept {
            return (a.key < b.key) || (a.key == b.key && a.id < b.id);
          });
          auto& runs = body_cell_runs[sh];
          runs.reserve(pairs.size() / 8u + 16u);
          uint32_t dst = body_shard_base[sh];
          size_t i = 0u;
          const size_t n = pairs.size();
          while (i < n) {
            const int64_t ck = pairs[i].key;
            const uint32_t r_begin = dst;
            uint32_t jmask = 0u;
            V3 bmin{1e9f, 1e9f, 1e9f};
            V3 bmax{-1e9f, -1e9f, -1e9f};
            while (i < n && pairs[i].key == ck) {
              const Sample& sm = raw_body[pairs[i].id];
              samples[dst++] = sm;
              if (sm.jid < 20u) jmask |= (1u << sm.jid);
              bmin.x = std::min(bmin.x, sm.p.x); bmax.x = std::max(bmax.x, sm.p.x);
              bmin.y = std::min(bmin.y, sm.p.y); bmax.y = std::max(bmax.y, sm.p.y);
              bmin.z = std::min(bmin.z, sm.p.z); bmax.z = std::max(bmax.z, sm.p.z);
              ++i;
            }
            const float cx_b = 0.5f * (bmin.x + bmax.x);
            const float cy_b = 0.5f * (bmin.y + bmax.y);
            const float cz_b = 0.5f * (bmin.z + bmax.z);
            const float hx_b = 0.5f * (bmax.x - bmin.x) + 1e-4f;
            const float hy_b = 0.5f * (bmax.y - bmin.y) + 1e-4f;
            const float hz_b = 0.5f * (bmax.z - bmin.z) + 1e-4f;
            const float hdiag_b = std::sqrt(hx_b * hx_b + hy_b * hy_b + hz_b * hz_b) + 1e-4f;
            runs.push_back({ck, {
                r_begin, dst, jmask,
                float_to_u32(cx_b), float_to_u32(cy_b), float_to_u32(cz_b),
                float_to_u32(hx_b), float_to_u32(hy_b), float_to_u32(hz_b),
                float_to_u32(hdiag_b)}});
          }
        } else {
          const size_t sh = task_idx - kBodyShards;
          auto& pairs = head_shards[sh];
          if (pairs.empty()) return;
          std::sort(pairs.begin(), pairs.end(), [](const KeyId& a, const KeyId& b) noexcept {
            return (a.key < b.key) || (a.key == b.key && a.id < b.id);
          });
          auto& out_lists = head_cell_lists[sh];
          out_lists.reserve(pairs.size() / 8u + 16u);
          size_t i = 0u;
          const size_t n = pairs.size();
          while (i < n) {
            const int64_t hk = pairs[i].key;
            size_t j = i + 1u;
            while (j < n && pairs[j].key == hk) ++j;
            std::vector<uint32_t> ids(j - i);
            for (size_t k = 0u; k < j - i; ++k) ids[k] = pairs[i + k].id;
            out_lists.emplace_back(hk, std::move(ids));
            i = j;
          }
        }
      },
      1u);

  size_t total_grid_entries = 1u;
  for (size_t sh = 0u; sh < kBodyShards; ++sh) total_grid_entries += body_cell_runs[sh].size();
  for (size_t sh = 0u; sh < kHeadShards; ++sh) total_grid_entries += head_cell_lists[sh].size();
  grid.reserve(total_grid_entries + (total_grid_entries >> 1u) + 64u);

  for (size_t sh = 0u; sh < kBodyShards; ++sh) {
    for (const auto& run : body_cell_runs[sh]) {
      grid.emplace(run.key, std::vector<uint32_t>(run.meta.begin(), run.meta.end()));
    }
  }
  if (head_grid_ok && tot_head > 0u) {
    for (size_t sh = 0u; sh < kHeadShards; ++sh) {
      for (auto& entry : head_cell_lists[sh]) {
        grid.emplace(entry.first, std::move(entry.second));
      }
    }
    grid.emplace(kHeadMetaKey, std::vector<uint32_t>{
        float_to_u32(h_bmin.x), float_to_u32(h_bmin.y), float_to_u32(h_bmin.z),
        float_to_u32(h_bmax.x), float_to_u32(h_bmax.y), float_to_u32(h_bmax.z),
        static_cast<uint32_t>(tot_head)});
  }
}

// ---------------------------------------------------------------------------------------------
// Normal-guided shrink-wrapping, retromammary anchoring, omental draping & facial projection.
// ---------------------------------------------------------------------------------------------
/// Normal-guided cylindrical directional probe from reference manifold vertex `p_ref` along `n_ref`.
/// Returns the signed distance `out_s` (in meters, along `n_ref`) to the LIVE outermost underlying
/// muscle/bone surface within a tight `cyl_r` lateral tube!
bool LiveSubstrateGrid::probe_live_surface(
    const V3& p_ref,
    const V3& n_ref,
    uint8_t part_region,
    float cyl_r,
    float s_min,
    float s_max,
    float& out_s) const {
  const uint32_t jmask = region_joint_mask(part_region);
  const float cyl_r2 = cyl_r * cyl_r;
  const float cyl_r_safe = std::max(1e-6f, cyl_r);
  const uint8_t j_shl = static_cast<uint8_t>(RigJointId::ShoulderL);
  const uint8_t j_shr = static_cast<uint8_t>(RigJointId::ShoulderR);
  const uint8_t j_thl = static_cast<uint8_t>(RigJointId::ThighL);
  const uint8_t j_thr = static_cast<uint8_t>(RigJointId::ThighR);
  const bool check_axilla = (part_region == 0u && p_ref.y < 1.32f * h_scale);
  const bool check_perineal = (part_region == 0u &&
                               std::fabs(p_ref.x) < 0.052f * h_scale &&
                               p_ref.y < 0.865f * h_scale);
  const float axilla_y_lim = 1.31f * h_scale;
  const float perineal_x_lim = 0.022f * h_scale;
  const float an_x = std::fabs(n_ref.x);
  const float an_y = std::fabs(n_ref.y);
  const float an_z = std::fabs(n_ref.z);

  float best_s = -1e9f;
  bool hit = false;

  const int n_steps = 9;
  constexpr size_t kVisCap = 512u;
  constexpr size_t kVisMask = kVisCap - 1u;
  std::array<int64_t, kVisCap> vis_keys;
  std::array<uint8_t, kVisCap> vis_used{};
  int prev_cx = std::numeric_limits<int>::min();
  int prev_cy = std::numeric_limits<int>::min();
  int prev_cz = std::numeric_limits<int>::min();

  // Traverse outside-in (s_max -> s_min) so outermost muscle bellies raise best_s immediately.
  // Pruning uses each bucket's actual sample AABB (valid even for hash-colliding cell_key buckets).
  for (int st = n_steps - 1; st >= 0; --st) {
    const float frac = static_cast<float>(st) / static_cast<float>(n_steps - 1);
    const float sc = s_min + (s_max - s_min) * frac;
    const V3 pc = p_ref + n_ref * sc;
    const int cx = static_cast<int>(std::floor(pc.x / kCell));
    const int cy = static_cast<int>(std::floor(pc.y / kCell));
    const int cz = static_cast<int>(std::floor(pc.z / kCell));
    if (cx == prev_cx && cy == prev_cy && cz == prev_cz) continue;
    prev_cx = cx; prev_cy = cy; prev_cz = cz;

    for (int dx = -1; dx <= 1; ++dx) {
      const int64_t kx = static_cast<int64_t>(cx + dx) * 73856093LL;
      for (int dy = -1; dy <= 1; ++dy) {
        const int64_t kxy = kx ^ (static_cast<int64_t>(cy + dy) * 19349663LL);
        for (int dz = -1; dz <= 1; ++dz) {
          const int64_t ck = kxy ^ (static_cast<int64_t>(cz + dz) * 83492791LL);
          size_t slot = static_cast<size_t>((static_cast<uint64_t>(ck) ^ (static_cast<uint64_t>(ck) >> 17u)) & kVisMask);
          bool seen = false;
          while (vis_used[slot]) {
            if (vis_keys[slot] == ck) { seen = true; break; }
            slot = (slot + 1u) & kVisMask;
          }
          if (seen) continue;
          vis_used[slot] = 1u;
          vis_keys[slot] = ck;

          const auto it = grid.find(ck);
          if (it == grid.end()) continue;
          const auto& meta = it->second;
          if (meta.size() < 10u || (meta[2] & jmask) == 0u) continue;
          const float ccx = u32_to_float(meta[3]) - p_ref.x;
          const float ccy = u32_to_float(meta[4]) - p_ref.y;
          const float ccz = u32_to_float(meta[5]) - p_ref.z;
          const float c_along = ccx * n_ref.x + ccy * n_ref.y + ccz * n_ref.z;
          const float h_along = u32_to_float(meta[6]) * an_x +
                                u32_to_float(meta[7]) * an_y +
                                u32_to_float(meta[8]) * an_z;
          if (c_along + h_along < s_min || c_along - h_along > s_max) continue;
          if (hit && (c_along + h_along) <= best_s) continue;
          const float cpx = ccx - n_ref.x * c_along;
          const float cpy = ccy - n_ref.y * c_along;
          const float cpz = ccz - n_ref.z * c_along;
          const float r_lim = cyl_r + u32_to_float(meta[9]);
          if (cpx * cpx + cpy * cpy + cpz * cpz > r_lim * r_lim) continue;

          const uint32_t sb = meta[0];
          const uint32_t se = meta[1];
          for (uint32_t idx = sb; idx < se; ++idx) {
            const auto& sm = samples[idx];
            if (sm.jid >= 20u || ((jmask >> sm.jid) & 1u) == 0u) continue;
            // Guard medial thighs so Left leg never grabs Right thigh vertices across x = 0!
            if (part_region == 3u && sm.p.x < -0.002f) continue;
            if (part_region == 4u && sm.p.x >  0.002f) continue;
            // Reject strictly opposing back-facing surfaces (prevents lateral chest ray from
            // grabbing the medial inner face of biceps/triceps across the empty armpit gap!)
            if (dot3(sm.n, n_ref) < -0.15f) continue;
            // Guard lateral ribcage/axilla: Torso vertices below the shoulder cap NEVER pull toward
            // Shoulder/Arm muscles across the axillary gap!
            if (check_axilla && (sm.jid == j_shl || sm.jid == j_shr) && sm.p.y < axilla_y_lim) {
              continue;
            }
            // Guard perineal midline arch (`|x| < 52mm, y < 0.865`) so it NEVER explodes downward
            // into medial ThighL/ThighR adductor muscles!
            if (check_perineal && (sm.jid == j_thl || sm.jid == j_thr) && std::fabs(sm.p.x) > perineal_x_lim) {
              continue;
            }
            const V3 d = sm.p - p_ref;
            const float along = dot3(d, n_ref);
            if (along < s_min || along > s_max) continue;
            if (hit && along <= best_s) continue;
            const V3 perp = d - n_ref * along;
            const float r2 = dot3(perp, perp);
            if (r2 > cyl_r2) continue;
            // Gentle quadratic penalty for lateral offset so exact-on-ray bellies dominate over grazing edges
            const float eff_s = along - 0.14f * (r2 / cyl_r_safe);
            if (eff_s > best_s) {
              best_s = eff_s;
              hit = true;
            }
          }
        }
      }
    }
  }
  if (hit) out_s = best_s;
  return hit;
}

/// Queries anterior (+Z) live chest surface (Pectoralis Major + Ribcage) for retromammary anchoring!
float LiveSubstrateGrid::sample_anterior_chest_z(float x_q, float y_q, float radius_xy, float fallback_z) const {
  const float r2 = radius_xy * radius_xy;
  const float z_floor = fallback_z - 0.065f;
  const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
  const uint8_t j_shl = static_cast<uint8_t>(RigJointId::ShoulderL);
  const uint8_t j_shr = static_cast<uint8_t>(RigJointId::ShoulderR);
  const uint32_t chest_mask = (1u << j_th) | (1u << j_shl) | (1u << j_shr);

  float max_z = -1e9f;
  bool hit = false;
  const int cx = static_cast<int>(std::floor(x_q / kCell));
  const int cy = static_cast<int>(std::floor(y_q / kCell));
  const int cz0 = static_cast<int>(std::floor((fallback_z - 0.055f) / kCell));
  const int cz1 = static_cast<int>(std::floor((fallback_z + 0.075f) / kCell));
  const int r_cells = std::max(1, static_cast<int>(std::ceil(radius_xy / kCell)));
  for (int dx = -r_cells; dx <= r_cells; ++dx) {
    const int64_t kx = static_cast<int64_t>(cx + dx) * 73856093LL;
    for (int dy = -r_cells; dy <= r_cells; ++dy) {
      const int64_t kxy = kx ^ (static_cast<int64_t>(cy + dy) * 19349663LL);
      for (int iz = cz1; iz >= cz0; --iz) {
        const auto it = grid.find(kxy ^ (static_cast<int64_t>(iz) * 83492791LL));
        if (it == grid.end()) continue;
        const auto& meta = it->second;
        if (meta.size() < 10u || (meta[2] & chest_mask) == 0u) continue;
        // Exact bucket max_z bound (valid even under cell_key hash collisions).
        const float b_max_z = u32_to_float(meta[5]) + u32_to_float(meta[8]);
        if (b_max_z <= z_floor || (hit && b_max_z <= max_z)) continue;
        const uint32_t sb = meta[0];
        const uint32_t se = meta[1];
        for (uint32_t idx = sb; idx < se; ++idx) {
          const auto& s = samples[idx];
          if (s.jid != j_th && s.jid != j_shl && s.jid != j_shr) continue;
          if (s.p.z <= z_floor || (hit && s.p.z <= max_z)) continue;
          const float ex = s.p.x - x_q;
          const float ey = s.p.y - y_q;
          if (ex * ex + ey * ey <= r2) {
            max_z = s.p.z;
            hit = true;
          }
        }
      }
    }
  }
  return hit ? max_z : fallback_z;
}

/// Queries anterior (+Z) live bowel surface (Small & Large Intestine) for Greater Omentum draping!
float LiveSubstrateGrid::sample_anterior_bowel_z(float x_q, float y_q, float radius_xy, float fallback_z) const {
  const size_t n = bowel_pts.size();
  if (n == 0u) return fallback_z;
  const float r2 = radius_xy * radius_xy;
  if (n < 4096u || bs::default_num_threads() <= 1u || bs::detail::g_in_parallel_region) {
    float max_z = -1e9f;
    bool hit = false;
    for (const auto& p : bowel_pts) {
      if (hit && p.z <= max_z) continue;
      const float dx = p.x - x_q;
      const float dy = p.y - y_q;
      if (dx * dx + dy * dy <= r2) {
        max_z = p.z;
        hit = true;
      }
    }
    return hit ? max_z : fallback_z;
  }

  constexpr size_t kBlock = 2048u;
  const size_t nb = (n + kBlock - 1u) / kBlock;
  std::vector<float> blk_z(nb, -1e9f);
  std::vector<uint8_t> blk_hit(nb, 0u);
  bs::parallel_for(
      0u, nb,
      [&](size_t b) {
        const size_t i0 = b * kBlock;
        const size_t i1 = std::min(n, i0 + kBlock);
        float mz = -1e9f;
        bool h = false;
        for (size_t i = i0; i < i1; ++i) {
          const auto& p = bowel_pts[i];
          if (h && p.z <= mz) continue;
          const float dx = p.x - x_q;
          const float dy = p.y - y_q;
          if (dx * dx + dy * dy <= r2) {
            mz = p.z;
            h = true;
          }
        }
        blk_z[b] = mz;
        blk_hit[b] = h ? 1u : 0u;
      },
      1u);
  float max_z = -1e9f;
  bool hit = false;
  for (size_t b = 0u; b < nb; ++b) {
    if (blk_hit[b] && (!hit || blk_z[b] > max_z)) {
      max_z = blk_z[b];
      hit = true;
    }
  }
  return hit ? max_z : fallback_z;
}

/// Projects a facial point radially onto the OUTER live skull+facial-muscle surface within an 8.2 mm
/// ray cylinder using inverse-distance weighting over the outer 4.5 mm shell so Rohrich & Pessa
/// facial fat compartments curve flush around the zygoma and temporal fossa with ZERO floating edges!
V3 LiveSubstrateGrid::project_onto_head_surface(const V3& ref_c, const V3& target_p, float offset_m) const {
  const V3 ray = norm3(target_p - ref_c);
  constexpr float kTightR = 0.0082f;
  constexpr float kTightR2 = kTightR * kTightR;

  struct TightHit {
    uint32_t hi = 0u;
    float along = 0.0f;
    float pd2 = 0.0f;
  };

  // Fast 12 mm 3D spatial-hash ray march over head_samples (bit-exact with linear scan).
  const auto meta_it = grid.find(kHeadMetaKey);
  if (meta_it != grid.end() && meta_it->second.size() == 7u &&
      meta_it->second[6] == static_cast<uint32_t>(head_samples.size()) && !head_samples.empty()) {
    const V3 hbmin{u32_to_float(meta_it->second[0]), u32_to_float(meta_it->second[1]), u32_to_float(meta_it->second[2])};
    const V3 hbmax{u32_to_float(meta_it->second[3]), u32_to_float(meta_it->second[4]), u32_to_float(meta_it->second[5])};
    const float half_proj =
        0.5f * kHeadCell * (std::fabs(ray.x) + std::fabs(ray.y) + std::fabs(ray.z)) + 1e-4f;
    constexpr size_t kVisCap = 1024u;
    constexpr size_t kVisMask = kVisCap - 1u;
    std::array<int64_t, kVisCap> vis_keys;
    std::array<uint8_t, kVisCap> vis_used{};
    size_t n_vis = 0u;
    bool hit = false;

    constexpr float kBoxPad = kTightR + 0.0005f;
    float t_lo = 0.025f;
    float t_hi = 1e9f;
    auto clip_slab = [&](float o, float d, float lo, float hi) noexcept -> bool {
      if (std::fabs(d) < 1e-8f) return (o >= lo && o <= hi);
      const float inv_d = 1.0f / d;
      float t0 = (lo - o) * inv_d;
      float t1 = (hi - o) * inv_d;
      if (t0 > t1) std::swap(t0, t1);
      t_lo = std::max(t_lo, t0);
      t_hi = std::min(t_hi, t1);
      return t_lo <= t_hi;
    };
    if (clip_slab(ref_c.x, ray.x, hbmin.x - kBoxPad, hbmax.x + kBoxPad) &&
        clip_slab(ref_c.y, ray.y, hbmin.y - kBoxPad, hbmax.y + kBoxPad) &&
        clip_slab(ref_c.z, ray.z, hbmin.z - kBoxPad, hbmax.z + kBoxPad)) {
      t_lo = std::max(0.025f, t_lo - 0.002f);
      t_hi = t_hi + 0.002f;
      constexpr float kMaxCellPerp = kTightR + (0.5f * 1.7320508f * kHeadCell) + 1e-4f;
      constexpr float kMaxCellPerp2 = kMaxCellPerp * kMaxCellPerp;
      bool had_vis_overflow = false;

      std::vector<TightHit> tight_hits;
      tight_hits.reserve(96u);
      float best_outer = -1e9f;

      const int n_steps = std::max(1, static_cast<int>(std::ceil((t_hi - t_lo) / 0.004f))) + 1;
      int prev_cx = std::numeric_limits<int>::min();
      int prev_cy = std::numeric_limits<int>::min();
      int prev_cz = std::numeric_limits<int>::min();

      for (int st = n_steps - 1; st >= 0; --st) {
        const float frac = (n_steps > 1) ? (static_cast<float>(st) / static_cast<float>(n_steps - 1)) : 0.0f;
        const float sc = t_lo + (t_hi - t_lo) * frac;
        const V3 pc = ref_c + ray * sc;
        const int cx = static_cast<int>(std::floor(pc.x / kHeadCell));
        const int cy = static_cast<int>(std::floor(pc.y / kHeadCell));
        const int cz = static_cast<int>(std::floor(pc.z / kHeadCell));
        if (cx == prev_cx && cy == prev_cy && cz == prev_cz) continue;
        prev_cx = cx; prev_cy = cy; prev_cz = cz;

        for (int dx = -1; dx <= 1; ++dx) {
          const int ix = cx + dx;
          if (ix < kHeadCoordMin || ix > kHeadCoordMax) continue;
          const float ccx = (static_cast<float>(ix) + 0.5f) * kHeadCell - ref_c.x;
          for (int dy = -1; dy <= 1; ++dy) {
            const int iy = cy + dy;
            if (iy < kHeadCoordMin || iy > kHeadCoordMax) continue;
            const float ccy = (static_cast<float>(iy) + 0.5f) * kHeadCell - ref_c.y;
            for (int dz = -1; dz <= 1; ++dz) {
              const int iz = cz + dz;
              if (iz < kHeadCoordMin || iz > kHeadCoordMax) continue;
              const int64_t hk = head_cell_key(ix, iy, iz);
              if (n_vis < (kVisCap / 2u)) {
                size_t slot = static_cast<size_t>((static_cast<uint64_t>(hk) ^ (static_cast<uint64_t>(hk) >> 13u)) & kVisMask);
                bool seen = false;
                while (vis_used[slot]) {
                  if (vis_keys[slot] == hk) { seen = true; break; }
                  slot = (slot + 1u) & kVisMask;
                }
                if (seen) continue;
                vis_used[slot] = 1u;
                vis_keys[slot] = hk;
                ++n_vis;
              } else {
                had_vis_overflow = true;
              }

              const float ccz = (static_cast<float>(iz) + 0.5f) * kHeadCell - ref_c.z;
              const float c_along = ccx * ray.x + ccy * ray.y + ccz * ray.z;
              if (c_along + half_proj <= 0.025f) continue;
              if (hit && (c_along + half_proj) < (best_outer - 0.0045f)) continue;
              const float cpx = ccx - ray.x * c_along;
              const float cpy = ccy - ray.y * c_along;
              const float cpz = ccz - ray.z * c_along;
              if (cpx * cpx + cpy * cpy + cpz * cpz > kMaxCellPerp2) continue;

              const auto it = grid.find(hk);
              if (it == grid.end()) continue;
              for (uint32_t hi : it->second) {
                const auto& s = head_samples[hi];
                const V3 d = s.p - ref_c;
                const float along = dot3(d, ray);
                if (along <= 0.025f) continue;
                if (hit && along < best_outer - 0.0045f) continue;
                const V3 perp = d - ray * along;
                const float pd2 = dot3(perp, perp);
                if (pd2 <= kTightR2) {
                  if (along > best_outer) {
                    best_outer = along;
                    hit = true;
                  }
                  tight_hits.push_back({hi, along, pd2});
                }
              }
            }
          }
        }
      }

      if (hit && (best_outer - 0.0045f > 0.025f)) {
        std::sort(tight_hits.begin(), tight_hits.end(),
                  [](const TightHit& a, const TightHit& b) noexcept { return a.hi < b.hi; });
        if (had_vis_overflow) {
          tight_hits.erase(
              std::unique(tight_hits.begin(), tight_hits.end(),
                          [](const TightHit& a, const TightHit& b) noexcept { return a.hi == b.hi; }),
              tight_hits.end());
        }
        double wsum = 0.0;
        double asum = 0.0;
        const float lo_shell = best_outer - 0.0045f;
        const float hi_shell = best_outer + 0.0005f;
        for (const auto& th : tight_hits) {
          if (th.along < lo_shell || th.along > hi_shell) continue;
          const double w = 1.0 / (static_cast<double>(th.pd2) + 1.5e-5);
          wsum += w;
          asum += w * static_cast<double>(th.along);
        }
        const float avg = (wsum > 1e-8) ? static_cast<float>(asum / wsum) : best_outer;
        return ref_c + ray * (avg + offset_m);
      }
    }

    // Fast 22 mm fallback cylinder march over the same collision-free 12 mm head grid when tight 8.2 mm misses!
    if (!hit) {
      constexpr float kFbR = 0.022f;
      constexpr float kFbR2 = kFbR * kFbR;
      constexpr float kFbBoxPad = kFbR + 0.0005f;
      float fb_lo = 0.025f;
      float fb_hi = 1e9f;
      auto clip_fb = [&](float o, float d, float lo, float hi) noexcept -> bool {
        if (std::fabs(d) < 1e-8f) return (o >= lo && o <= hi);
        const float inv_d = 1.0f / d;
        float t0 = (lo - o) * inv_d;
        float t1 = (hi - o) * inv_d;
        if (t0 > t1) std::swap(t0, t1);
        fb_lo = std::max(fb_lo, t0);
        fb_hi = std::min(fb_hi, t1);
        return fb_lo <= fb_hi;
      };
      if (!clip_fb(ref_c.x, ray.x, hbmin.x - kFbBoxPad, hbmax.x + kFbBoxPad) ||
          !clip_fb(ref_c.y, ray.y, hbmin.y - kFbBoxPad, hbmax.y + kFbBoxPad) ||
          !clip_fb(ref_c.z, ray.z, hbmin.z - kFbBoxPad, hbmax.z + kFbBoxPad)) {
        return target_p;
      }
      fb_lo = std::max(0.025f, fb_lo - 0.002f);
      fb_hi = fb_hi + 0.002f;
      constexpr float kMaxFbPerp = kFbR + (0.5f * 1.7320508f * kHeadCell) + 1e-4f;
      constexpr float kMaxFbPerp2 = kMaxFbPerp * kMaxFbPerp;

      vis_used.fill(0u);
      n_vis = 0u;
      float fb_d2 = kFbR2;
      float fb_along = 0.0f;
      uint32_t fb_hi_idx = std::numeric_limits<uint32_t>::max();
      bool fb_found = false;

      const int n_fb_steps = std::max(1, static_cast<int>(std::ceil((fb_hi - fb_lo) / 0.003f))) + 1;
      int prev_cx = std::numeric_limits<int>::min();
      int prev_cy = std::numeric_limits<int>::min();
      int prev_cz = std::numeric_limits<int>::min();
      for (int st = n_fb_steps - 1; st >= 0; --st) {
        const float frac = (n_fb_steps > 1) ? (static_cast<float>(st) / static_cast<float>(n_fb_steps - 1)) : 0.0f;
        const float sc = fb_lo + (fb_hi - fb_lo) * frac;
        const V3 pc = ref_c + ray * sc;
        const int cx = static_cast<int>(std::floor(pc.x / kHeadCell));
        const int cy = static_cast<int>(std::floor(pc.y / kHeadCell));
        const int cz = static_cast<int>(std::floor(pc.z / kHeadCell));
        if (cx == prev_cx && cy == prev_cy && cz == prev_cz) continue;
        prev_cx = cx; prev_cy = cy; prev_cz = cz;

        for (int dx = -2; dx <= 2; ++dx) {
          const int ix = cx + dx;
          if (ix < kHeadCoordMin || ix > kHeadCoordMax) continue;
          const float ccx = (static_cast<float>(ix) + 0.5f) * kHeadCell - ref_c.x;
          for (int dy = -2; dy <= 2; ++dy) {
            const int iy = cy + dy;
            if (iy < kHeadCoordMin || iy > kHeadCoordMax) continue;
            const float ccy = (static_cast<float>(iy) + 0.5f) * kHeadCell - ref_c.y;
            for (int dz = -2; dz <= 2; ++dz) {
              const int iz = cz + dz;
              if (iz < kHeadCoordMin || iz > kHeadCoordMax) continue;
              const float ccz = (static_cast<float>(iz) + 0.5f) * kHeadCell - ref_c.z;
              const float c_along = ccx * ray.x + ccy * ray.y + ccz * ray.z;
              if (c_along + half_proj <= 0.025f) continue;
              const float cpx = ccx - ray.x * c_along;
              const float cpy = ccy - ray.y * c_along;
              const float cpz = ccz - ray.z * c_along;
              if (cpx * cpx + cpy * cpy + cpz * cpz > kMaxFbPerp2) continue;

              const int64_t hk = head_cell_key(ix, iy, iz);
              if (n_vis < (kVisCap / 2u)) {
                size_t slot = static_cast<size_t>((static_cast<uint64_t>(hk) ^ (static_cast<uint64_t>(hk) >> 13u)) & kVisMask);
                bool seen = false;
                while (vis_used[slot]) {
                  if (vis_keys[slot] == hk) { seen = true; break; }
                  slot = (slot + 1u) & kVisMask;
                }
                if (seen) continue;
                vis_used[slot] = 1u;
                vis_keys[slot] = hk;
                ++n_vis;
              }

              const auto it = grid.find(hk);
              if (it == grid.end()) continue;
              for (uint32_t hi : it->second) {
                const auto& s = head_samples[hi];
                const V3 d = s.p - ref_c;
                const float along = dot3(d, ray);
                if (along <= 0.025f) continue;
                const V3 perp = d - ray * along;
                const float pd2 = dot3(perp, perp);
                if (pd2 < fb_d2 || (fb_found && pd2 == fb_d2 && hi < fb_hi_idx)) {
                  fb_d2 = pd2;
                  fb_along = along;
                  fb_hi_idx = hi;
                  fb_found = true;
                }
              }
            }
          }
        }
      }
      return fb_found ? (ref_c + ray * (fb_along + offset_m)) : target_p;
    }
  }

  // Exact linear fallback (only reached on rare grazing misses or degenerate near-origin rays).
  float best_outer = -1e9f;
  float fallback_d2 = 1e9f;
  float fallback_along = 0.0f;
  bool hit = false;
  std::vector<TightHit> tight_hits;
  tight_hits.reserve(64u);
  const size_t nh = head_samples.size();
  for (size_t i = 0u; i < nh; ++i) {
    const auto& s = head_samples[i];
    const V3 d = s.p - ref_c;
    const float along = dot3(d, ray);
    if (along <= 0.025f) continue;
    if (hit && along < best_outer - 0.0045f) continue;
    const V3 perp = d - ray * along;
    const float pd2 = dot3(perp, perp);
    if (pd2 <= kTightR2) {
      if (along > best_outer) { best_outer = along; hit = true; }
      tight_hits.push_back({static_cast<uint32_t>(i), along, pd2});
    }
    if (!hit && pd2 < fallback_d2) {
      fallback_d2 = pd2;
      fallback_along = along;
    }
  }
  if (hit) {
    double wsum = 0.0;
    double asum = 0.0;
    if (best_outer - 0.0045f > 0.025f) {
      const float lo_shell = best_outer - 0.0045f;
      const float hi_shell = best_outer + 0.0005f;
      for (const auto& th : tight_hits) {
        if (th.along < lo_shell || th.along > hi_shell) continue;
        const double w = 1.0 / (static_cast<double>(th.pd2) + 1.5e-5);
        wsum += w;
        asum += w * static_cast<double>(th.along);
      }
    } else {
      for (const auto& s : head_samples) {
        const V3 d = s.p - ref_c;
        const float along = dot3(d, ray);
        if (along < best_outer - 0.0045f || along > best_outer + 0.0005f) continue;
        const V3 perp = d - ray * along;
        const float pd2 = dot3(perp, perp);
        if (pd2 <= kTightR2) {
          const double w = 1.0 / (static_cast<double>(pd2) + 1.5e-5);
          wsum += w;
          asum += w * static_cast<double>(along);
        }
      }
    }
    const float avg = (wsum > 1e-8) ? static_cast<float>(asum / wsum) : best_outer;
    return ref_c + ray * (avg + offset_m);
  }
  if (fallback_d2 < 0.022f * 0.022f) return ref_c + ray * (fallback_along + offset_m);
  return target_p;
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
