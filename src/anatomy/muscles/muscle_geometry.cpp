// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `MuscleSystem` geometry kernels: live-CT bone indexing and cortical projection, the sculpted
 * muscle-belly loft generator, the closed curved-sheet (aponeurosis) builder, and the mesh
 * normal / winding finalizers. Verbatim extraction from the monolithic `muscle_system.cpp`.
 */
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/muscles/muscle_common.h"

namespace bs::anatomy::muscle_detail {

BoneIndex index_bone(const ProceduralBoneMesh& m) {
  BoneIndex bi{};
  bi.mesh = &m;
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u) return bi;
  double sx = 0.0, sy = 0.0, sz = 0.0;
  for (size_t i = 0u; i < nv; ++i) {
    const float x = m.positions[i * 3u + 0u];
    const float y = m.positions[i * 3u + 1u];
    const float z = m.positions[i * 3u + 2u];
    bi.bmin.x = std::min(bi.bmin.x, x); bi.bmax.x = std::max(bi.bmax.x, x);
    bi.bmin.y = std::min(bi.bmin.y, y); bi.bmax.y = std::max(bi.bmax.y, y);
    bi.bmin.z = std::min(bi.bmin.z, z); bi.bmax.z = std::max(bi.bmax.z, z);
    sx += x; sy += y; sz += z;
  }
  bi.center = {static_cast<float>(sx / nv), static_cast<float>(sy / nv), static_cast<float>(sz / nv)};
  bi.span = {
      std::max(bi.bmax.x - bi.bmin.x, 1e-4f),
      std::max(bi.bmax.y - bi.bmin.y, 1e-4f),
      std::max(bi.bmax.z - bi.bmin.z, 1e-4f),
  };
  if (m.name.size() >= 2u && m.name[m.name.size() - 2u] == '_') {
    if (m.name.back() == 'L') bi.side = 1.0f;
    else if (m.name.back() == 'R') bi.side = -1.0f;
  }
  if (!m.vertex_joint_id.empty()) {
    bi.joint_id = m.vertex_joint_id[m.vertex_joint_id.size() / 2u];
  } else {
    bi.joint_id = static_cast<uint8_t>(classify_bone_joint(m.name));
  }
  return bi;
}
AnchorPoint project_world_to_bone(const BoneIndex* bi, const Vec3& target, Vec3 pref_n, float tuck_mm) {
  AnchorPoint out{};
  if (!bi || !bi->mesh) return out;
  const auto& m = *bi->mesh;
  const size_t nv = m.positions.size() / 3u;
  if (nv < 4u) return out;
  const bool has_n = (m.normals.size() == nv * 3u);
  const bool use_pn = (length(pref_n) > 0.1f);
  if (use_pn) pref_n = normalize(pref_n);
  const float ref_diag = std::max(0.010f, length(bi->span) * 0.20f);
  float best_score = 1e18f;
  size_t best_i = 0u;
  const size_t stride = (nv > 7000u) ? 2u : 1u;
  for (size_t i = 0u; i < nv; i += stride) {
    const Vec3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
    const float d = length(p - target);
    float pen = 0.0f;
    if (use_pn && has_n) {
      const Vec3 vn{m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]};
      pen = (1.0f - std::clamp(dot(vn, pref_n), -1.0f, 1.0f)) * (0.075f * ref_diag);
    }
    const float sc = d + pen;
    if (sc < best_score) { best_score = sc; best_i = i; }
  }
  const Vec3 p_surf{m.positions[best_i * 3u], m.positions[best_i * 3u + 1u], m.positions[best_i * 3u + 2u]};
  const Vec3 n_surf = has_n
                          ? normalize({m.normals[best_i * 3u], m.normals[best_i * 3u + 1u], m.normals[best_i * 3u + 2u]})
                          : (use_pn ? pref_n : Vec3{0.0f, 0.0f, 1.0f});
  out.pos = p_surf - n_surf * (tuck_mm * 0.001f);
  out.normal = n_surf;
  out.joint_id = (!m.vertex_joint_id.empty()) ? m.vertex_joint_id[best_i] : bi->joint_id;
  out.valid = true;
  return out;
}
/// Normal-guided projection of normalized bone-local `(u_lat_or_x, u_y, u_z)` onto live CT bone surface.
///   - Paired bones (`bi->side != 0`): `u_lat = 0` MEDIAL, `1` LATERAL; `pref_n.x > 0` LATERAL (mirrored for `_R`).
///   - Midline bones (`bi->side == 0`): `u_x = 0` Right (-X), `0.5` Midline, `1` Left (+X).
AnchorPoint resolve_bone_anchor(
    const BoneIndex* bi, float u_lat_or_x, float u_y, float u_z,
    Vec3 pref_n, float tuck_mm) {
  if (!bi || !bi->mesh) return {};
  const float wx = (bi->side > 0.0f)
                       ? (bi->bmin.x + u_lat_or_x * bi->span.x)
                       : ((bi->side < 0.0f) ? (bi->bmax.x - u_lat_or_x * bi->span.x)
                                            : (bi->bmin.x + u_lat_or_x * bi->span.x));
  const float wy = bi->bmin.y + u_y * bi->span.y;
  const float wz = bi->bmin.z + u_z * bi->span.z;
  Vec3 pn = pref_n;
  if (bi->side < 0.0f) pn.x = -pn.x;
  return project_world_to_bone(bi, {wx, wy, wz}, pn, tuck_mm);
}
/// Returns a bone-hugging world point on the live cortex of `bi` offset cleanly outward along `pref_n` by `offset_mm`.
/// Guarantees via-points ALWAYS track the real CT bone shaft/surface without ever floating in mid-air!
Vec3 bone_hug_via(
    const BoneIndex* bi, float u_lat_or_x, float u_y, float u_z,
    Vec3 pref_n, float offset_mm) {
  const AnchorPoint ap = resolve_bone_anchor(bi, u_lat_or_x, u_y, u_z, pref_n, 0.0f);
  if (!ap.valid) return {};
  Vec3 dir = pref_n;
  if (bi && bi->side < 0.0f) dir.x = -dir.x;
  dir = (length(dir) > 0.1f) ? normalize(dir) : ap.normal;
  return ap.pos + dir * (offset_mm * 0.001f);
}
/// Smoothly deflects a 3D point outside a bone surface if it penetrates closer than `min_clear_m`.
Vec3 deflect_from_bone(const Vec3& q, const BoneIndex* bi, float min_clear_m) {
  if (!bi || !bi->mesh) return q;
  if (q.x < bi->bmin.x - min_clear_m || q.x > bi->bmax.x + min_clear_m ||
      q.y < bi->bmin.y - min_clear_m || q.y > bi->bmax.y + min_clear_m ||
      q.z < bi->bmin.z - min_clear_m || q.z > bi->bmax.z + min_clear_m) {
    return q;
  }
  const auto& m = *bi->mesh;
  const size_t nv = m.positions.size() / 3u;
  if (nv < 12u || m.normals.size() != nv * 3u) return q;
  const size_t step = std::max<size_t>(1u, nv / 800u);
  float best_d2 = 1e9f;
  size_t best_i = 0u;
  for (size_t i = 0u; i < nv; i += step) {
    const float dx = m.positions[i * 3u] - q.x;
    const float dy = m.positions[i * 3u + 1u] - q.y;
    const float dz = m.positions[i * 3u + 2u] - q.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best_d2) { best_d2 = d2; best_i = i; }
  }
  const float search_r = std::max(0.018f, min_clear_m * 1.45f);
  if (best_d2 < search_r * search_r) {
    const Vec3 ps{m.positions[best_i * 3u], m.positions[best_i * 3u + 1u], m.positions[best_i * 3u + 2u]};
    const Vec3 ns = normalize({m.normals[best_i * 3u], m.normals[best_i * 3u + 1u], m.normals[best_i * 3u + 2u]});
    const float sd = dot(q - ps, ns);
    if (sd < min_clear_m) {
      return q + ns * (min_clear_m - sd);
    }
  }
  return q;
}
void finalize_mesh_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  m.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t], i1 = m.indices[t + 1u], i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3 a{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const Vec3 b{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const Vec3 c{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const Vec3 cr = cross(b - a, c - a);
    for (uint32_t idx : {i0, i1, i2}) {
      m.normals[idx * 3u + 0u] += cr.x;
      m.normals[idx * 3u + 1u] += cr.y;
      m.normals[idx * 3u + 2u] += cr.z;
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    const Vec3 n = normalize({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
    m.normals[i * 3u + 0u] = n.x;
    m.normals[i * 3u + 1u] = n.y;
    m.normals[i * 3u + 2u] = n.z;
  }
}

void ensure_positive_signed_volume(ProceduralBoneMesh& dst, size_t idx_begin, const Vec3& ctr) {
  double vol6 = 0.0;
  for (size_t t = idx_begin; t + 2u < dst.indices.size(); t += 3u) {
    const uint32_t ia = dst.indices[t], ib = dst.indices[t + 1u], ic = dst.indices[t + 2u];
    const Vec3 va{dst.positions[ia * 3u] - ctr.x, dst.positions[ia * 3u + 1u] - ctr.y, dst.positions[ia * 3u + 2u] - ctr.z};
    const Vec3 vb{dst.positions[ib * 3u] - ctr.x, dst.positions[ib * 3u + 1u] - ctr.y, dst.positions[ib * 3u + 2u] - ctr.z};
    const Vec3 vc{dst.positions[ic * 3u] - ctr.x, dst.positions[ic * 3u + 1u] - ctr.y, dst.positions[ic * 3u + 2u] - ctr.z};
    vol6 += static_cast<double>(dot(va, cross(vb, vc)));
  }
  if (vol6 < 0.0) {
    for (size_t t = idx_begin; t + 2u < dst.indices.size(); t += 3u) {
      std::swap(dst.indices[t + 1u], dst.indices[t + 2u]);
    }
  }
}
/// Smooth interpolating spline through `p0`, optional `via1`/`via2`, and `p1` (ZERO overshoot handles!).
Vec3 eval_guide_curve(const Vec3& p0, const Vec3& p1, const MuscleLoftSpec& sp, float u) noexcept {
  if (sp.has_via1 && sp.has_via2) {
    // Piecewise quadratic C1-blended pass through via1 (at u=1/3) and via2 (at u=2/3)
    const Vec3 a = lerp3(p0, sp.via1, std::clamp(u * 3.0f, 0.0f, 1.0f));
    const Vec3 b = lerp3(sp.via1, sp.via2, std::clamp((u - 1.0f / 3.0f) * 3.0f, 0.0f, 1.0f));
    const Vec3 c = lerp3(sp.via2, p1, std::clamp((u - 2.0f / 3.0f) * 3.0f, 0.0f, 1.0f));
    const Vec3 ab = lerp3(a, b, std::clamp(u * 1.5f, 0.0f, 1.0f));
    const Vec3 bc = lerp3(b, c, std::clamp((u - 1.0f / 3.0f) * 1.5f, 0.0f, 1.0f));
    return lerp3(ab, bc, u);
  }
  if (sp.has_via1) {
    // Non-overshooting gentle weighted quadratic blend through via1 at u=0.5!
    const float w_via = 4.0f * u * (1.0f - u);
    const Vec3 chord_pt = lerp3(p0, p1, u);
    const Vec3 mid_chord = (p0 + p1) * 0.5f;
    return chord_pt + (sp.via1 - mid_chord) * w_via;
  }
  return lerp3(p0, p1, u);
}
/// Appends one watertight, fixed-topology (`morph=1`) sculpted anatomical muscle belly + tapered feathered tendons
/// (or aponeurotic fascia sheet) and returns its actual wrapped MTU path length in meters.
float append_muscle_belly(
    ProceduralBoneMesh& dst,
    const AnchorPoint& a0, const AnchorPoint& a1,
    Vec3 out_hint,
    const MuscleLoftSpec& sp,
    float radial_scale,
    float bulge_ratio,
    BoneMaterialKind belly_mat) {
  if (!a0.valid || !a1.valid) return 0.0f;

  Vec3 p0 = a0.pos;
  Vec3 p1 = a1.pos;
  Vec3 chord = p1 - p0;
  float dist = length(chord);
  if (dist < 0.008f) {
    const Vec3 sep = (dist > 1e-5f) ? (chord * (1.0f / dist)) : Vec3{0.0f, -1.0f, 0.0f};
    p1 = p0 + sep * 0.008f;
    dist = 0.008f;
  }

  Vec3 out_dir = (length(out_hint) > 0.1f) ? normalize(out_hint) : normalize(a0.normal + a1.normal);
  if (length(out_dir) < 0.1f) out_dir = {0.0f, 0.0f, 1.0f};

  constexpr int kLenSegs = 16;
  constexpr int kRing = 10;

  const float w_orig_m = std::max(0.003f, sp.width_origin_mm * 0.001f * radial_scale);
  const float w_ins_m  = std::max(0.003f, sp.width_insert_mm * 0.001f * radial_scale);
  const float w_bel_m  = std::max(0.005f, sp.width_belly_mm * 0.001f * radial_scale * (sp.is_aponeurosis ? 1.0f : bulge_ratio));
  const float t_bel_m  = std::max(0.0025f, sp.thick_belly_mm * 0.001f * radial_scale * (sp.is_aponeurosis ? 1.0f : bulge_ratio));
  // Never double-bow when a live bone-hugging via-point already shapes the arch!
  const float bow_m    = (sp.has_via1 ? std::min(sp.bow_out_mm, 4.0f) : sp.bow_out_mm) * 0.001f;

  // Smooth anatomical belly envelope that tapers cleanly DOWN to sleek tendon dimensions BEFORE the MTJ!
  auto belly_env = [&](float u) -> float {
    if (sp.is_aponeurosis) {
      return std::pow(std::max(0.0f, std::sin(kPi * std::clamp(u, 0.0f, 1.0f))), 0.45f);
    }
    const float u0 = std::clamp(sp.t_tendon_prox * 0.55f, 0.0f, 0.40f);
    const float u1 = std::clamp(sp.t_tendon_dist + (1.0f - sp.t_tendon_dist) * 0.30f, 0.55f, 1.0f);
    if (u <= u0 || u >= u1) return 0.0f;
    const float ul = (u - u0) / std::max(0.05f, u1 - u0);
    const float pk = std::clamp((sp.u_peak - u0) / std::max(0.05f, u1 - u0), 0.18f, 0.82f);
    const float s = (ul <= pk) ? (ul / pk) : ((1.0f - ul) / (1.0f - pk));
    const float sn = std::sin(0.5f * kPi * std::clamp(s, 0.0f, 1.0f));
    return std::pow(std::max(0.0f, sn), 1.15f);
  };

  // 1. Sample 17-point bone-hugging spine
  std::array<Vec3, kLenSegs + 1> spine{};
  for (int i = 0; i <= kLenSegs; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(kLenSegs);
    Vec3 q = eval_guide_curve(p0, p1, sp, u);
    q = q + out_dir * (bow_m * std::sin(kPi * u));
    if (i > 0 && i < kLenSegs) {
      const float env = belly_env(u);
      const float local_t = std::max(0.0025f, t_bel_m * (0.24f + 0.76f * env));
      const float clear_m = local_t * sp.flat_inner * 0.38f + 0.0010f;
      for (const BoneIndex* ab : sp.avoid) {
        if (ab) q = deflect_from_bone(q, ab, clear_m);
      }
    }
    spine[static_cast<size_t>(i)] = q;
  }

  // 2. Smooth 4-pass Laplacian smoothing on interior spine nodes (zero S-kinks!)
  for (int pass = 0; pass < 4; ++pass) {
    std::array<Vec3, kLenSegs + 1> sm = spine;
    for (int i = 1; i < kLenSegs; ++i) {
      sm[static_cast<size_t>(i)] =
          spine[static_cast<size_t>(i - 1)] * 0.24f +
          spine[static_cast<size_t>(i)]     * 0.52f +
          spine[static_cast<size_t>(i + 1)] * 0.24f;
    }
    spine = sm;
  }

  float path_len_m = 0.0f;
  Vec3 ctr{};
  for (int i = 0; i <= kLenSegs; ++i) {
    ctr = ctr + spine[static_cast<size_t>(i)];
    if (i > 0) path_len_m += length(spine[static_cast<size_t>(i)] - spine[static_cast<size_t>(i - 1)]);
  }
  ctr = ctr * (1.0f / static_cast<float>(kLenSegs + 1));

  // 3. Emit watertight rings via parallel-transport frame
  const uint32_t base_v = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t idx_begin = dst.indices.size();

  Vec3 prev_n = out_dir;
  for (int i = 0; i <= kLenSegs; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(kLenSegs);
    const Vec3 tan = normalize(
        (i == 0) ? (spine[1] - spine[0])
                 : ((i == kLenSegs) ? (spine[static_cast<size_t>(kLenSegs)] - spine[static_cast<size_t>(kLenSegs - 1)])
                                    : (spine[static_cast<size_t>(i + 1)] - spine[static_cast<size_t>(i - 1)])));

    Vec3 n_orth = prev_n - tan * dot(prev_n, tan);
    Vec3 hint_orth = out_dir - tan * dot(out_dir, tan);
    if (length(hint_orth) > 0.08f) {
      hint_orth = normalize(hint_orth);
      n_orth = (length(n_orth) > 0.08f) ? normalize(normalize(n_orth) * 0.76f + hint_orth * 0.24f) : hint_orth;
    } else if (length(n_orth) > 0.08f) {
      n_orth = normalize(n_orth);
    } else {
      const Vec3 up_fb = (std::fabs(tan.y) < 0.85f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
      n_orth = normalize(cross(tan, up_fb));
    }
    prev_n = n_orth;
    const Vec3 b_lat = normalize(cross(tan, n_orth));

    const float env = belly_env(u);
    const float end_taper = (i == 0 || i == kLenSegs) ? 0.28f : ((i == 1 || i == kLenSegs - 1) ? 0.72f : 1.0f);

    // Sleek tendon cross-section outside belly (eliminates thick white poles at Achilles/forearm/patella!)
    const float w_tend = (w_orig_m * (1.0f - u) + w_ins_m * u) * (0.72f + 0.28f * end_taper);
    const float half_w = 0.5f * (sp.is_aponeurosis
                                     ? (w_orig_m * (1.0f - u) + w_ins_m * u + (w_bel_m - 0.5f * (w_orig_m + w_ins_m)) * env)
                                     : (w_tend * (1.0f - env) + w_bel_m * env)) *
                         ((i == 0 || i == kLenSegs) ? 0.80f : 1.0f);

    const float t_tend = std::clamp(std::min(w_orig_m, w_ins_m) * 0.45f, 0.0028f, 0.0068f);
    float inscr_mod = 1.0f;
    if (sp.rectus_inscriptions) {
      // Sculpted anatomical tendinous intersections on Rectus Abdominis (at u = 0.22, 0.46, 0.68)!
      for (float ui : {0.22f, 0.46f, 0.68f}) {
        const float du = (u - ui) / 0.038f;
        inscr_mod -= 0.24f * std::exp(-du * du);
      }
    }
    const float half_t = 0.5f * (sp.is_aponeurosis
                                     ? (t_bel_m * (0.42f + 0.58f * end_taper))
                                     : ((t_tend * (1.0f - env) + t_bel_m * env) * end_taper * inscr_mod));

    // Smooth 2-bone Linear Blend Skinning (LBS) across origin -> belly -> insertion:
    // eliminates rigid joint-boundary tearing & sawtooth spikes in deep Squat, Sitting, and DriveSim poses!
    auto smooth01_lbs = [](float e0, float e1, float x) -> float {
      const float t = std::clamp((x - e0) / std::max(1e-4f, e1 - e0), 0.0f, 1.0f);
      return t * t * (3.0f - 2.0f * t);
    };
    const uint8_t j_mid = (sp.belly_joint_override >= 0)
                              ? static_cast<uint8_t>(sp.belly_joint_override)
                              : a0.joint_id;
    uint8_t ring_jid = j_mid;
    uint8_t ring_jid_b = j_mid;
    float ring_wa = 1.0f;
    if (a0.joint_id == j_mid && j_mid == a1.joint_id) {
      ring_jid = a0.joint_id;
      ring_jid_b = a0.joint_id;
      ring_wa = 1.0f;
    } else if (u < 0.50f) {
      // Blend smoothly across the proximal tendon/joint crossing (`u in [0, 0.18]`):
      // keeps the muscle belly firmly attached to `j_mid` while eliminating rigid seam tears!
      const float tb = smooth01_lbs(0.00f, 0.18f, u);
      ring_jid = (tb < 0.5f) ? a0.joint_id : j_mid;
      ring_jid_b = (tb < 0.5f) ? j_mid : a0.joint_id;
      ring_wa = (tb < 0.5f) ? (1.0f - tb) : tb;
    } else {
      const float tb = smooth01_lbs(0.82f, 1.00f, u);
      ring_jid = (tb < 0.5f) ? j_mid : a1.joint_id;
      ring_jid_b = (tb < 0.5f) ? a1.joint_id : j_mid;
      ring_wa = (tb < 0.5f) ? (1.0f - tb) : tb;
    }

    const Vec3 c_pos = spine[static_cast<size_t>(i)];
    for (int k = 0; k < kRing; ++k) {
      const float theta = (2.0f * kPi * static_cast<float>(k)) / static_cast<float>(kRing);
      const float ct = std::cos(theta);  // +1 superficial outward, -1 deep bone-facing
      const float st = std::sin(theta);  // +/-1 lateral width
      const float rad_t = (ct >= 0.0f) ? half_t : (half_t * sp.flat_inner);
      const float flute = 1.0f + (sp.is_aponeurosis ? 0.010f : (sp.fascicle_amp * env)) *
                                     std::cos(static_cast<float>(sp.fascicle_count) * theta);
      const float end_sink = (i == 0 || i == kLenSegs) ? -0.0010f : 0.0f;
      const Vec3 vpos = c_pos + n_orth * (ct * rad_t * flute + end_sink) + b_lat * (st * half_w * flute);
      dst.positions.push_back(vpos.x);
      dst.positions.push_back(vpos.y);
      dst.positions.push_back(vpos.z);

      // Continuous sub-pixel feathered Myotendinous Junction (MTJ) encoding in aMat [50..98]!
      // 50 = 100% crimson skeletal muscle belly -> 98 = 100% glistening pearly-ivory collagen tendon!
      auto smoothstep01 = [](float edge0, float edge1, float x) -> float {
        const float t = std::clamp((x - edge0) / std::max(1e-4f, edge1 - edge0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
      };
      uint8_t encoded_mat = static_cast<uint8_t>(belly_mat);
      if (sp.is_aponeurosis) {
        encoded_mat = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
      } else {
        const float mtj_wave = 0.045f * ct;  // Superficial aponeurotic tongue + lateral myofibril feathering
        const float u_prox = std::clamp(sp.t_tendon_prox + mtj_wave * (sp.t_tendon_prox > 0.05f ? 1.0f : 0.3f), 0.0f, 0.44f);
        const float u_dist = std::clamp(sp.t_tendon_dist - mtj_wave, 0.44f, 1.0f);
        float tend_w = 0.0f;
        if (sp.t_tendon_prox > 0.02f) {
          tend_w = std::max(tend_w, 1.0f - smoothstep01(std::max(0.0f, u_prox - 0.08f), u_prox + 0.08f, u));
        }
        if (sp.t_tendon_dist < 0.98f) {
          tend_w = std::max(tend_w, smoothstep01(u_dist - 0.09f, std::min(1.0f, u_dist + 0.09f), u));
        }
        if (sp.rectus_inscriptions && ct > 0.15f) {
          // Smooth tendinous inscription bands on Rectus Abdominis (subtle glistening fibrous septa!)
          for (float ui : {0.22f, 0.46f, 0.68f}) {
            const float du = (u - ui) / 0.032f;
            tend_w = std::max(tend_w, 0.72f * std::exp(-du * du));
          }
        }
        if (belly_mat == BoneMaterialKind::SkeletalMuscleBelly) {
          encoded_mat = static_cast<uint8_t>(50 + static_cast<int>(std::lround(std::clamp(tend_w, 0.0f, 1.0f) * 48.0f)));
        } else if (tend_w > 0.55f) {
          encoded_mat = static_cast<uint8_t>(BoneMaterialKind::DenseTendon);
        }
      }

      const float ao_f = 0.76f + 0.16f * std::max(0.0f, ct) + 0.08f * env * (0.5f + 0.5f * ct);
      dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(ao_f * 255.0f, 170.0f, 255.0f)));
      dst.vertex_joint_id.push_back(ring_jid);
      dst.vertex_joint_id_b.push_back(ring_jid_b);
      dst.vertex_joint_w_a.push_back(ring_wa);
      dst.vertex_material.push_back(encoded_mat);
      const auto fo = encode_oct_fiber_i8(tan.x, tan.y, tan.z);
      dst.vertex_fiber_oct.push_back(fo[0]);
      dst.vertex_fiber_oct.push_back(fo[1]);
    }
  }

  const uint32_t cap0_v = static_cast<uint32_t>(dst.positions.size() / 3u);
  const uint8_t mat0 = sp.is_aponeurosis
                           ? static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis)
                           : ((belly_mat == BoneMaterialKind::SkeletalMuscleBelly)
                                  ? static_cast<uint8_t>(sp.t_tendon_prox > 0.02f ? 98u : 56u)
                                  : static_cast<uint8_t>(BoneMaterialKind::DenseTendon));
  const uint8_t mat1 = sp.is_aponeurosis
                           ? static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis)
                           : ((belly_mat == BoneMaterialKind::SkeletalMuscleBelly) ? 98u
                                                                                  : static_cast<uint8_t>(BoneMaterialKind::DenseTendon));
  const Vec3 tan0 = normalize(spine[1] - spine[0]);
  const Vec3 tan1 = normalize(spine[static_cast<size_t>(kLenSegs)] - spine[static_cast<size_t>(kLenSegs - 1)]);
  const auto fo0 = encode_oct_fiber_i8(tan0.x, tan0.y, tan0.z);
  const auto fo1 = encode_oct_fiber_i8(tan1.x, tan1.y, tan1.z);
  dst.positions.push_back(spine[0].x); dst.positions.push_back(spine[0].y); dst.positions.push_back(spine[0].z);
  dst.vertex_ao.push_back(192u);
  dst.vertex_joint_id.push_back(a0.joint_id);
  dst.vertex_joint_id_b.push_back(a0.joint_id);
  dst.vertex_joint_w_a.push_back(1.0f);
  dst.vertex_material.push_back(mat0);
  dst.vertex_fiber_oct.push_back(fo0[0]);
  dst.vertex_fiber_oct.push_back(fo0[1]);

  const uint32_t cap1_v = cap0_v + 1u;
  dst.positions.push_back(spine[kLenSegs].x); dst.positions.push_back(spine[kLenSegs].y); dst.positions.push_back(spine[kLenSegs].z);
  dst.vertex_ao.push_back(192u);
  dst.vertex_joint_id.push_back(a1.joint_id);
  dst.vertex_joint_id_b.push_back(a1.joint_id);
  dst.vertex_joint_w_a.push_back(1.0f);
  dst.vertex_material.push_back(mat1);
  dst.vertex_fiber_oct.push_back(fo1[0]);
  dst.vertex_fiber_oct.push_back(fo1[1]);

  for (int i = 0; i < kLenSegs; ++i) {
    const uint32_t r0 = base_v + static_cast<uint32_t>(i * kRing);
    const uint32_t r1 = base_v + static_cast<uint32_t>((i + 1) * kRing);
    for (int k = 0; k < kRing; ++k) {
      const uint32_t kn = static_cast<uint32_t>((k + 1) % kRing);
      dst.indices.push_back(r0 + static_cast<uint32_t>(k));
      dst.indices.push_back(r1 + static_cast<uint32_t>(k));
      dst.indices.push_back(r1 + kn);
      dst.indices.push_back(r0 + static_cast<uint32_t>(k));
      dst.indices.push_back(r1 + kn);
      dst.indices.push_back(r0 + kn);
    }
  }
  const uint32_t last_ring = base_v + static_cast<uint32_t>(kLenSegs * kRing);
  for (int k = 0; k < kRing; ++k) {
    const uint32_t kn = static_cast<uint32_t>((k + 1) % kRing);
    dst.indices.push_back(cap0_v);
    dst.indices.push_back(base_v + kn);
    dst.indices.push_back(base_v + static_cast<uint32_t>(k));

    dst.indices.push_back(cap1_v);
    dst.indices.push_back(last_ring + static_cast<uint32_t>(k));
    dst.indices.push_back(last_ring + kn);
  }

  ensure_positive_signed_volume(dst, idx_begin, ctr);
  return path_len_m;
}
std::string to_lower_ascii(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (char c : s) o.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return o;
}
/// Builds a smooth, closed, watertight 2D anatomical curved sheet muscle or aponeurosis
/// from a `(nu x nv)` grid of live bone-anchored 3D points (`pts[iu * nv + iv]`) and outward
/// normals (`nrms[iu * nv + iv]`), with per-grid thickness `thick_m(iu, iv)` and feathered MTJ.
/// Eliminates boxy/sausage artifacts on broad sheets (Latissimus dorsi, Thoracolumbar fascia,
/// Rectus abdominis, Occipitofrontalis + Galea, Temporalis, Masseter, Orbicularis, Patellar tendon).
void append_curved_sheet(
    ProceduralBoneMesh& dst,
    int nu, int nv,
    const std::vector<Vec3>& pts,
    const std::vector<Vec3>& nrms,
    const std::vector<float>& thick_m,
    const std::vector<uint8_t>& mat_ids,
    const std::vector<uint8_t>& jids,
    float inner_frac,
    const std::vector<uint8_t>* jids_b,
    const std::vector<float>* weights_a,
    bool closed_u) {
  if (nu < 2 || nv < 2 || pts.size() != static_cast<size_t>(nu * nv)) return;
  const uint32_t top_base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t ngrid = static_cast<size_t>(nu * nv);
  const uint32_t bot_base = top_base + static_cast<uint32_t>(ngrid);
  const size_t idx_begin = dst.indices.size();
  const bool has_lbs2 = (jids_b && weights_a && jids_b->size() == ngrid && weights_a->size() == ngrid);

  Vec3 ctr{};
  for (const auto& p : pts) ctr = ctr + p;
  ctr = ctr * (1.0f / static_cast<float>(ngrid));

  // Emit front (outer) and back (deep bone-hugging) sheet surfaces with tapered feathered borders
  for (int layer = 0; layer < 2; ++layer) {
    const bool is_top = (layer == 0);
    for (int iu = 0; iu < nu; ++iu) {
      const float fu = static_cast<float>(iu) / static_cast<float>(nu - 1);
      const float eu = closed_u ? 1.0f : std::sin(kPi * fu);
      for (int iv = 0; iv < nv; ++iv) {
        const float fv = static_cast<float>(iv) / static_cast<float>(nv - 1);
        const float ev = std::sin(kPi * fv);
        const float edge_env = std::sqrt(std::clamp(eu * ev, 0.0f, 1.0f));
        const size_t k = static_cast<size_t>(iu * nv + iv);
        const float ht = std::max(0.00025f, thick_m[k] * (0.14f + 0.86f * edge_env));
        const float off = is_top ? ht : (-ht * inner_frac);
        const Vec3 vp = pts[k] + nrms[k] * off;
        dst.positions.push_back(vp.x);
        dst.positions.push_back(vp.y);
        dst.positions.push_back(vp.z);
        const float ao_v = is_top ? (0.80f + 0.16f * edge_env) : 0.68f;
        dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(ao_v * 255.0f, 150.0f, 250.0f)));
        dst.vertex_joint_id.push_back(jids[k]);
        dst.vertex_joint_id_b.push_back(has_lbs2 ? (*jids_b)[k] : jids[k]);
        dst.vertex_joint_w_a.push_back(has_lbs2 ? (*weights_a)[k] : 1.0f);
        dst.vertex_material.push_back(mat_ids[k]);
        // Exact anatomical streamline tangent along sheet `iu` axis (wraps seamlessly for concentric Orbicularis/Sphincters!)
        const int iu_p = closed_u ? ((iu - 1 + (nu - 1)) % (nu - 1)) : std::max(0, iu - 1);
        const int iu_n = closed_u ? ((iu + 1) % (nu - 1)) : std::min(nu - 1, iu + 1);
        const Vec3 f_u = normalize(pts[static_cast<size_t>(iu_n * nv + iv)] - pts[static_cast<size_t>(iu_p * nv + iv)]);
        const auto fo_s = encode_oct_fiber_i8(f_u.x, f_u.y, f_u.z);
        dst.vertex_fiber_oct.push_back(fo_s[0]);
        dst.vertex_fiber_oct.push_back(fo_s[1]);
      }
    }
  }

  auto vid = [nv](uint32_t base, int iu, int iv) -> uint32_t {
    return base + static_cast<uint32_t>(iu * nv + iv);
  };
  for (int iu = 0; iu + 1 < nu; ++iu) {
    for (int iv = 0; iv + 1 < nv; ++iv) {
      // Top surface
      const uint32_t a = vid(top_base, iu, iv);
      const uint32_t b = vid(top_base, iu + 1, iv);
      const uint32_t c = vid(top_base, iu + 1, iv + 1);
      const uint32_t d = vid(top_base, iu, iv + 1);
      dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
      dst.indices.push_back(a); dst.indices.push_back(c); dst.indices.push_back(d);
      // Bottom surface (reversed winding)
      const uint32_t ba = vid(bot_base, iu, iv);
      const uint32_t bb = vid(bot_base, iu + 1, iv);
      const uint32_t bc = vid(bot_base, iu + 1, iv + 1);
      const uint32_t bd = vid(bot_base, iu, iv + 1);
      dst.indices.push_back(ba); dst.indices.push_back(bc); dst.indices.push_back(bb);
      dst.indices.push_back(ba); dst.indices.push_back(bd); dst.indices.push_back(bc);
    }
  }
  // Stitch all 4 boundary skirts so the sheet is 100% closed & manifold
  auto stitch = [&](uint32_t t0, uint32_t t1, uint32_t b0, uint32_t b1) {
    dst.indices.push_back(t0); dst.indices.push_back(b0); dst.indices.push_back(b1);
    dst.indices.push_back(t0); dst.indices.push_back(b1); dst.indices.push_back(t1);
  };
  for (int iu = 0; iu + 1 < nu; ++iu) {
    stitch(vid(top_base, iu, 0), vid(top_base, iu + 1, 0), vid(bot_base, iu, 0), vid(bot_base, iu + 1, 0));
    stitch(vid(top_base, iu + 1, nv - 1), vid(top_base, iu, nv - 1), vid(bot_base, iu + 1, nv - 1), vid(bot_base, iu, nv - 1));
  }
  if (!closed_u) {
    for (int iv = 0; iv + 1 < nv; ++iv) {
      stitch(vid(top_base, 0, iv + 1), vid(top_base, 0, iv), vid(bot_base, 0, iv + 1), vid(bot_base, 0, iv));
      stitch(vid(top_base, nu - 1, iv), vid(top_base, nu - 1, iv + 1), vid(bot_base, nu - 1, iv), vid(bot_base, nu - 1, iv + 1));
    }
  }
  ensure_positive_signed_volume(dst, idx_begin, ctr);
}
}  // namespace bs::anatomy::muscle_detail
