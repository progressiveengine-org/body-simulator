// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/muscle_system.h"
#include "anatomy/myology_atlas.h"
#include "anatomy/skeleton_rig.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <unordered_map>

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

float dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float length(const Vec3& a) noexcept { return std::sqrt(std::max(0.0f, dot(a, a))); }
Vec3 normalize(const Vec3& a) noexcept {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}
Vec3 lerp3(const Vec3& a, const Vec3& b, float t) noexcept { return a + (b - a) * t; }
inline float sin_pi01(float u) noexcept { return std::max(0.0f, std::sin(kPi * std::clamp(u, 0.0f, 1.0f))); }

struct BoneIndex {
  const ProceduralBoneMesh* mesh = nullptr;
  Vec3 bmin{1e9f, 1e9f, 1e9f};
  Vec3 bmax{-1e9f, -1e9f, -1e9f};
  Vec3 center{};
  Vec3 span{1e-4f, 1e-4f, 1e-4f};
  float side = 0.0f;  // +1 Left (_L), -1 Right (_R), 0 Midline
  uint8_t joint_id = 0u;
};

struct AnchorPoint {
  Vec3 pos{};
  Vec3 normal{0.0f, 0.0f, 1.0f};
  uint8_t joint_id = 0u;
  bool valid = false;
};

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

AnchorPoint project_world_to_bone(const BoneIndex* bi, const Vec3& target, Vec3 pref_n, float tuck_mm = 1.2f) {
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
    Vec3 pref_n, float tuck_mm = 1.2f) {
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

struct MuscleLoftSpec {
  float width_origin_mm = 16.0f;
  float width_belly_mm = 30.0f;
  float width_insert_mm = 10.0f;
  float thick_belly_mm = 16.0f;
  float u_peak = 0.45f;           // Longitudinal peak of muscle belly [0.15..0.85]
  float t_tendon_prox = 0.09f;    // Proximal MTJ transition u (DenseTendon -> SkeletalMuscleBelly)
  float t_tendon_dist = 0.86f;    // Distal MTJ transition u (SkeletalMuscleBelly -> DenseTendon)
  float bow_out_mm = 3.0f;        // Subtle anatomical fullness (kept tight so muscles NEVER float!)
  float flat_inner = 0.46f;       // Bone-facing flattening factor (hugs underlying bone/fascia cleanly!)
  float fascicle_amp = 0.036f;    // Longitudinal myofibril fluting relief
  int fascicle_count = 6;
  bool is_aponeurosis = false;    // True -> DeepFasciaAponeurosis flat sheet
  bool prox_is_aponeurosis = false;
  bool rectus_inscriptions = false;  // Sculpted 3-band tendinous intersections on Rectus Abdominis!
  bool has_via1 = false;
  Vec3 via1{};
  bool has_via2 = false;
  Vec3 via2{};
  std::array<const BoneIndex*, 4> avoid{};
  int belly_joint_override = -1;  // Optional RigJointId override for muscle belly rings (0.10 < u < 0.90)
};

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
    float inner_frac = 0.25f,
    const std::vector<uint8_t>* jids_b = nullptr,
    const std::vector<float>* weights_a = nullptr,
    bool closed_u = false) {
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

}  // namespace

float evaluate_hill_muscle_force_n(
    const MuscleMechanicalState& st,
    float norm_fiber_length,
    float norm_fiber_velocity,
    float activation,
    float ecm_collagen_factor,
    float* out_active_n,
    float* out_passive_n) noexcept {
  const float a = std::clamp(activation, 0.0f, 1.0f);
  const float l = std::clamp(norm_fiber_length, 0.45f, 1.75f);
  const float v = std::clamp(norm_fiber_velocity, -1.0f, 1.2f);
  const float fatigue_cap = std::clamp(1.0f - st.compartment_fatigued, 0.05f, 1.0f);
  const float f_max = std::max(0.0f, st.max_isometric_force_n);

  const float dl = (l - 1.0f) / 0.44f;
  const float f_l = std::exp(-dl * dl);

  float f_v = 1.0f;
  if (v < 0.0f) {
    constexpr float kHillA = 0.25f;
    f_v = std::max(0.0f, (1.0f + v) / std::max(1e-4f, 1.0f - v / kHillA));
  } else if (v > 0.0f) {
    constexpr float kEccMax = 1.40f;
    constexpr float kEccScale = 0.16f;
    f_v = 1.0f + (kEccMax - 1.0f) * (v / (v + kEccScale));
  }

  float f_pe = 0.0f;
  if (l > 1.0f) {
    const float strain = l - 1.0f;
    const float k_pe = 4.2f;
    const float ecm = std::clamp(ecm_collagen_factor, 0.30f, 1.80f);
    f_pe = ecm * (std::exp(k_pe * strain / 0.60f) - 1.0f) / (std::exp(k_pe) - 1.0f);
    f_pe = std::min(f_pe, 2.5f);
  }

  const float cos_pen = std::cos(std::clamp(st.pennation_angle_deg, 0.0f, 55.0f) * kDeg2Rad);
  const float active_n = st.is_aponeurosis ? 0.0f : (f_max * fatigue_cap * a * f_l * f_v * cos_pen);
  const float passive_n = f_max * f_pe * cos_pen;

  if (out_active_n) *out_active_n = active_n;
  if (out_passive_n) *out_passive_n = passive_n;
  return std::max(0.0f, active_n + passive_n);
}

void step_muscle_fatigue(MuscleMechanicalState& st, float target_load, float dt_s) noexcept {
  if (dt_s <= 0.0f || st.is_aponeurosis) return;
  const float tl = std::clamp(target_load, 0.0f, 1.0f);
  const float slow = std::clamp(st.slow_twitch_fraction, 0.10f, 0.90f);
  const float k_f = 0.014f * (1.85f - 1.25f * slow);
  const float k_r = 0.0042f * (0.75f + 0.65f * slow);
  const float k_ld = 10.0f;

  const int substeps = std::max(1, static_cast<int>(std::ceil(dt_s / 0.05f)));
  const float h = dt_s / static_cast<float>(substeps);

  float mr = std::clamp(st.compartment_resting, 0.0f, 1.0f);
  float ma = std::clamp(st.compartment_active, 0.0f, 1.0f);
  float mf = std::clamp(st.compartment_fatigued, 0.0f, 1.0f);

  for (int i = 0; i < substeps; ++i) {
    float c_t = 0.0f;
    if (ma < tl) {
      c_t = (mr > (tl - ma)) ? (k_ld * (tl - ma)) : (k_ld * mr);
    } else {
      c_t = k_ld * (tl - ma);
    }
    const float dmr = -c_t + k_r * mf;
    const float dma = c_t - k_f * ma;
    const float dmf = k_f * ma - k_r * mf;

    mr = std::clamp(mr + dmr * h, 0.0f, 1.0f);
    ma = std::clamp(ma + dma * h, 0.0f, 1.0f);
    mf = std::clamp(mf + dmf * h, 0.0f, 1.0f);
    const float sum = std::max(mr + ma + mf, 1e-6f);
    mr /= sum; ma /= sum; mf /= sum;
  }

  st.compartment_resting = mr;
  st.compartment_active = ma;
  st.compartment_fatigued = mf;
}

void step_muscle_jiggle_dynamics(
    MuscleMechanicalState& st, float transverse_accel_mps2, float dt_s) noexcept {
  if (dt_s <= 0.0f || st.is_aponeurosis) return;
  const float mass = std::max(0.025f, st.belly_mass_kg);
  const float act = std::clamp(st.activation, 0.0f, 1.0f);
  const float k_eff = std::max(60.0f, st.jiggle_stiffness_npm) * (1.0f + 6.5f * act);
  const float zeta = 0.24f + 0.52f * act;
  const float c_eff = 2.0f * zeta * std::sqrt(k_eff * mass);

  const int substeps = std::max(1, static_cast<int>(std::ceil(dt_s / 0.0025f)));
  const float h = dt_s / static_cast<float>(substeps);
  float x = st.jiggle_disp_m;
  float v = st.jiggle_vel_mps;

  for (int i = 0; i < substeps; ++i) {
    const float a_tissue = (-k_eff * x - c_eff * v) / mass - transverse_accel_mps2;
    v += a_tissue * h;
    x += v * h;
    x = std::clamp(x, -0.018f, 0.018f);
  }
  st.jiggle_disp_m = x;
  st.jiggle_vel_mps = v;
}

MuscleAssemblyResult build_skeleton_muscles_and_fasciae(
    const ProceduralSkeleton& skel, const BodyGenome& genome, const MuscleBuildOptions& opts) {
  MuscleAssemblyResult res{};

  std::unordered_map<std::string, BoneIndex> bones;
  bones.reserve(skel.parts.size());
  for (const auto& p : skel.parts) {
    if (!p.positions.empty()) bones.emplace(p.name, index_bone(p));
  }
  auto get_b = [&](const std::string& nm) -> const BoneIndex* {
    const auto it = bones.find(nm);
    return (it != bones.end()) ? &it->second : nullptr;
  };
  auto get_b_fb = [&](const std::string& primary, const std::string& fallback) -> const BoneIndex* {
    if (const auto* p = get_b(primary)) return p;
    return get_b(fallback);
  };

  const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_over_35 = std::clamp((age_y - 35.0f) / 55.0f, 0.0f, 1.0f);
  const float sarcopenia_csa = 1.0f - 0.34f * std::pow(age_over_35, 1.25f);
  const float sarcopenia_qual = 1.0f - 0.22f * std::pow(age_over_35, 1.20f);
  res.age_sarcopenia_factor = sarcopenia_csa * sarcopenia_qual;

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float base_smmi = is_male ? 8.8f : 7.6f;
  const float smmi = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.2, 14.5));
  const float smmi_area_ratio = std::clamp(smmi / base_smmi, 0.48f, 1.75f);
  const float smmi_rad_scale = std::sqrt(smmi_area_ratio * sarcopenia_csa);
  res.smmi_hypertrophy_scale = smmi_rad_scale;

  const float h_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.80, 1.25));
  const float sex_rad = is_male ? 1.09f : 0.98f;
  const float global_rad_scale = std::clamp(h_scale * sex_rad * smmi_rad_scale, 0.60f, 1.48f);
  const float specific_tension_ncm2 = 33.0f * sarcopenia_qual;
  const float ecm_col1 = static_cast<float>(std::clamp(genome.ecm.collagen_I_factor, 0.30, 1.80));

  auto make_region_mesh = [](const char* fma, const char* nm) {
    ProceduralBoneMesh m;
    m.fma_id = fma;
    m.name = nm;
    m.material = BoneMaterialKind::SkeletalMuscleBelly;
    m.hounsfield_units = 55.0f;
    m.represented_bone_count = 0u;
    return m;
  };

  auto resolve_preset_activation = [&](std::string_view mname, MuscleRegionMask reg, bool is_apo) -> std::pair<float, float> {
    if (is_apo) return {0.0f, 0.0f};
    float act = 0.06f;
    float fat = 0.0f;
    switch (opts.preset) {
      case MuscleActivationPreset::Relaxed:
        act = 0.06f;
        break;
      case MuscleActivationPreset::BicepCurlFlex:
        if (mname.find("Biceps") != std::string_view::npos || mname.find("Brachialis") != std::string_view::npos ||
            mname.find("Brachioradialis") != std::string_view::npos || mname.find("ForearmFlexor") != std::string_view::npos) {
          act = 0.94f;
        } else if (mname.find("Deltoid") != std::string_view::npos || mname.find("Pectoralis") != std::string_view::npos) {
          act = 0.34f;
        } else {
          act = 0.08f;
        }
        break;
      case MuscleActivationPreset::JawClenchBite:
        if (mname.find("Masseter") != std::string_view::npos || mname.find("Temporalis") != std::string_view::npos) {
          act = 0.96f;
        } else if (reg == MuscleRegionMask::HeadNeck) {
          act = 0.28f;
        } else {
          act = 0.06f;
        }
        break;
      case MuscleActivationPreset::AthleticFullFlex:
        act = 0.88f;
        break;
      case MuscleActivationPreset::RunningStride:
        if (reg == MuscleRegionMask::HipThigh || reg == MuscleRegionMask::LowerLeg) act = 0.84f;
        else if (reg == MuscleRegionMask::TrunkCore) act = 0.42f;
        else act = 0.25f;
        break;
      case MuscleActivationPreset::FatiguedStrain:
        act = 0.72f;
        fat = 0.68f;
        break;
    }
    if (opts.global_activation_override >= 0.0f) act = std::clamp(opts.global_activation_override, 0.0f, 1.0f);
    if (opts.global_fatigue_override >= 0.0f) fat = std::clamp(opts.global_fatigue_override, 0.0f, 1.0f);
    return {act, fat};
  };

  auto add_muscle = [&](ProceduralBoneMesh& dst,
                        const std::string& name, const char* ta2, const char* latin,
                        const std::string& orig_bone, const std::string& ins_bone,
                        const AnchorPoint& a0, const AnchorPoint& a1,
                        Vec3 out_hint,
                        const MuscleLoftSpec& sp,
                        MuscleRegionMask region,
                        float base_pcsa_cm2, float pennation_deg, float slow_frac) {
    if (!a0.valid || !a1.valid) return;
    if (sp.is_aponeurosis && !opts.include_fasciae) return;

    const auto [act, fat] = resolve_preset_activation(name, region, sp.is_aponeurosis);
    const float l_eff = sp.is_aponeurosis
                            ? 1.0f
                            : std::clamp(opts.strain_probe_l_norm - 0.22f * act, 0.62f, 1.55f);
    const float bulge = sp.is_aponeurosis ? 1.0f : std::clamp(1.0f / std::sqrt(std::max(0.55f, l_eff)), 0.86f, 1.26f);

    const BoneMaterialKind b_mat =
        sp.is_aponeurosis
            ? BoneMaterialKind::DeepFasciaAponeurosis
            : ((fat >= 0.55f) ? BoneMaterialKind::FatiguedStrainedMuscle : BoneMaterialKind::SkeletalMuscleBelly);

    const float len_m = append_muscle_belly(dst, a0, a1, out_hint, sp, global_rad_scale, bulge, b_mat);

    MuscleMechanicalState st{};
    st.name = name;
    st.ta2_code = ta2;
    st.latin_name = latin;
    st.bone_origin = orig_bone;
    st.bone_insertion = ins_bone;
    st.region = region;
    st.primary_material = b_mat;
    st.is_aponeurosis = sp.is_aponeurosis;
    st.rest_mtu_length_mm = len_m * 1000.0f;
    const float belly_frac = sp.is_aponeurosis ? 0.0f : std::clamp(sp.t_tendon_dist - sp.t_tendon_prox, 0.25f, 0.85f);
    st.optimal_fiber_length_mm = std::max(12.0f, st.rest_mtu_length_mm * belly_frac * 0.72f);
    st.tendon_slack_length_mm = std::max(6.0f, st.rest_mtu_length_mm * (1.0f - belly_frac * 0.68f));
    st.pennation_angle_deg = pennation_deg;
    st.pcsa_cm2 = base_pcsa_cm2 * smmi_area_ratio * sarcopenia_csa * (is_male ? 1.16f : 0.94f) * (h_scale * h_scale);
    st.slow_twitch_fraction = slow_frac;
    st.max_isometric_force_n = st.pcsa_cm2 * specific_tension_ncm2;
    st.activation = act;
    st.norm_fiber_length = opts.strain_probe_l_norm;
    st.norm_fiber_velocity = opts.velocity_probe_norm;
    st.compartment_fatigued = fat;
    st.compartment_active = std::min(act, 1.0f - fat);
    st.compartment_resting = std::max(0.0f, 1.0f - st.compartment_fatigued - st.compartment_active);
    st.belly_bulge_ratio = bulge;
    const float vol_cm3 = st.is_aponeurosis ? 0.0f : (st.pcsa_cm2 * (st.optimal_fiber_length_mm * 0.1f));
    st.belly_mass_kg = std::max(0.025f, vol_cm3 * 0.00106f);
    st.jiggle_stiffness_npm = 260.0f + 16.0f * st.pcsa_cm2;

    st.total_tendon_force_n = evaluate_hill_muscle_force_n(
        st, st.norm_fiber_length, st.norm_fiber_velocity, st.activation, ecm_col1,
        &st.active_force_n, &st.passive_force_n);

    if (name.find("Masseter") != std::string::npos || name.find("Temporalis") != std::string_view::npos) {
      res.bilateral_jaw_bite_force_n += st.total_tendon_force_n * 0.62f;
    }

    res.total_muscle_volume_cm3 += vol_cm3;
    ++res.total_muscles_built;
    if (sp.is_aponeurosis) ++res.aponeurosis_count;
    else ++res.active_muscle_count;
    res.states.push_back(std::move(st));
  };

  auto side_out = [](float s, Vec3 v) -> Vec3 { return {v.x * s, v.y, v.z}; };

  // =================================================================================================
  // CLINICAL MRI MYOLOGY ATLAS PATH (`BMYO0001` — BodyParts3D 4.0 CC-BY-4.0 registered onto
  // 102-adult OpenSkeleton CT SSM + sculpted anatomical sheets for Facial, Latissimus, Rectus & Patella!)
  // =================================================================================================
  if (const auto* atlas = MyologyAtlas::global(); atlas && atlas->is_loaded()) {
    const float w_sex = is_male ? 1.0f : 0.0f;
    const float w_age = std::clamp((age_y - atlas->ref_age_young) /
                                       std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
                                   0.0f, 1.0f);
    // Live CT stature scaling: BMYO0001 vertices are registered directly onto floor-grounded
    // OpenSkeleton CT targets (F23=1.74m, M25=1.78m, F85=1.74m, floor_y=0.0m), so scaling by
    // `genome.height_m / ref_h` yields exact 1.0000 alignment on all reference adults!
    const float ref_h = atlas->ref_female_height_m +
                        (atlas->ref_male_height_m - atlas->ref_female_height_m) * w_sex;
    const float st_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.20f, ref_h), 0.78f, 1.28f);
    const float floor_y = 0.0f;

    // 5 canonical regional meshes (strict morph=1 fixed topology!)
    struct RegDef { MuscleRegionMask mask; const char* fma; const char* name; };
    const std::array<RegDef, 5> rdefs{{
        {MuscleRegionMask::HeadNeck,  "FMA:71287", "Muscles_HeadNeck"},
        {MuscleRegionMask::TrunkCore, "FMA:71288", "Muscles_TrunkCore"},
        {MuscleRegionMask::UpperLimb, "FMA:71294", "Muscles_UpperLimb"},
        {MuscleRegionMask::HipThigh,  "FMA:71299", "Muscles_HipThigh"},
        {MuscleRegionMask::LowerLeg,  "FMA:71300", "Muscles_LowerLeg"},
    }};
    std::array<ProceduralBoneMesh, 5> rmeshes;
    for (size_t r = 0; r < 5u; ++r) {
      rmeshes[r] = make_region_mesh(rdefs[r].fma, rdefs[r].name);
    }

    auto resolve_atlas_activation = [&](const std::string& nm_l, MuscleRegionMask reg, bool is_apo) -> std::pair<float, float> {
      if (is_apo) return {0.0f, 0.0f};
      float act = 0.06f;
      float fat = 0.0f;
      switch (opts.preset) {
        case MuscleActivationPreset::Relaxed: act = 0.06f; break;
        case MuscleActivationPreset::BicepCurlFlex:
          if (nm_l.find("biceps brachii") != std::string::npos || nm_l.find("brachialis") != std::string::npos ||
              nm_l.find("brachioradialis") != std::string::npos || nm_l.find("coracobrachialis") != std::string::npos ||
              nm_l.find("flexor carpi") != std::string::npos || nm_l.find("flexor digitorum") != std::string::npos ||
              nm_l.find("pronator") != std::string::npos) {
            act = 0.96f;
          } else if (nm_l.find("deltoid") != std::string::npos || nm_l.find("pectoralis") != std::string::npos ||
                     nm_l.find("trapezius") != std::string::npos || nm_l.find("triceps") != std::string::npos) {
            act = 0.52f;
          } else {
            act = 0.12f;
          }
          break;
        case MuscleActivationPreset::JawClenchBite:
          if (nm_l.find("masseter") != std::string::npos || nm_l.find("temporalis") != std::string::npos) act = 0.96f;
          else if (reg == MuscleRegionMask::HeadNeck) act = 0.28f;
          else act = 0.06f;
          break;
        case MuscleActivationPreset::AthleticFullFlex: act = 0.92f; break;
        case MuscleActivationPreset::RunningStride:
          if (nm_l.find("rectus femoris") != std::string::npos || nm_l.find("vastus") != std::string::npos ||
              nm_l.find("gluteus maximus") != std::string::npos || nm_l.find("gluteus medius") != std::string::npos ||
              nm_l.find("gastrocnemius") != std::string::npos || nm_l.find("soleus") != std::string::npos ||
              nm_l.find("tibialis anterior") != std::string::npos || nm_l.find("biceps femoris") != std::string::npos ||
              nm_l.find("semitendinosus") != std::string::npos) {
            act = 0.94f;
          } else if (reg == MuscleRegionMask::HipThigh || reg == MuscleRegionMask::LowerLeg) {
            act = 0.68f;
          } else if (nm_l.find("deltoid") != std::string::npos || nm_l.find("biceps brachii") != std::string::npos ||
                     nm_l.find("rectus abdominis") != std::string::npos || nm_l.find("external oblique") != std::string::npos) {
            act = 0.62f;
          } else if (reg == MuscleRegionMask::TrunkCore) {
            act = 0.44f;
          } else {
            act = 0.22f;
          }
          break;
        case MuscleActivationPreset::FatiguedStrain: act = 0.72f; fat = 0.68f; break;
      }
      if (opts.global_activation_override >= 0.0f) act = std::clamp(opts.global_activation_override, 0.0f, 1.0f);
      if (opts.global_fatigue_override >= 0.0f) fat = std::clamp(opts.global_fatigue_override, 0.0f, 1.0f);
      return {act, fat};
    };

    // Calibrated physiological SMMI radial hypertrophy/atrophy gain (0.0 at baseline SMMI;
    // visibly expands muscle bellies & overlying aponeuroses for athletic/bodybuilder SMMI!)
    const float smmi_bulge_k = (smmi_rad_scale >= 1.0f)
                                   ? std::clamp((smmi_rad_scale - 1.0f) * 7.6f, 0.0f, 2.75f)
                                   : std::clamp((smmi_rad_scale - 1.0f) * 3.8f, -0.82f, 0.0f);
    for (const auto& s : atlas->structures()) {
      const size_t rid = std::min<size_t>(s.region_id, 4u);
      if (!has_muscle_region(opts.regions, rdefs[rid].mask)) continue;
      // Superseded by high-resolution sex-dimorphic 3-layer TA2 Perineum (`COMPLEMENT 3B`)
      if (s.fj_id == "FJ2543" || s.fj_id == "FJ2548") continue;
      // Superseded by separate bone-conformal Dorsal/Palmar Interossei & Lumbricals (`COMPLEMENT 2B`)
      if (s.fj_id == "FJ1509" || s.fj_id == "FJ1509M" ||
          s.fj_id == "FJ1510" || s.fj_id == "FJ1510M" ||
          s.fj_id == "FJ1511" || s.fj_id == "FJ1511M") continue;
      const bool is_apo = (s.is_aponeurosis != 0u);
      if (is_apo && !opts.include_fasciae) continue;

      const std::string nl = to_lower_ascii(s.name);
      const auto [act, fat] = resolve_atlas_activation(nl, rdefs[rid].mask, is_apo);
      const float l_eff = is_apo ? 1.0f : std::clamp(opts.strain_probe_l_norm - 0.24f * act, 0.60f, 1.55f);
      const float bulge = is_apo ? 1.0f : std::clamp(1.0f / std::sqrt(std::max(0.55f, l_eff)), 0.86f, 1.29f);
      // Physiological Hill constant-volume belly bulging on actively contracting prime movers (calibrated <= 8 mm radial).
      const float act_bulge = is_apo ? 0.0f : (0.36f * std::pow(std::clamp((act - 0.12f) / 0.84f, 0.0f, 1.0f), 1.15f));
      const float bulge_k = is_apo ? std::clamp(smmi_bulge_k * 0.65f, -0.40f, 1.40f)
                                   : std::clamp(smmi_bulge_k + (bulge - 1.0f) * 1.15f + act_bulge, -0.82f, 2.75f);

      auto& dst = rmeshes[rid];
      const uint32_t vbase = static_cast<uint32_t>(dst.positions.size() / 3u);
      const size_t nv = static_cast<size_t>(s.num_verts);
      dst.positions.reserve(dst.positions.size() + nv * 3u);
      dst.vertex_ao.reserve(dst.vertex_ao.size() + nv);
      dst.vertex_joint_id.reserve(dst.vertex_joint_id.size() + nv);
      dst.vertex_joint_id_b.reserve(dst.vertex_joint_id_b.size() + nv);
      dst.vertex_joint_w_a.reserve(dst.vertex_joint_w_a.size() + nv);
      dst.vertex_material.reserve(dst.vertex_material.size() + nv);
      dst.vertex_fiber_oct.reserve(dst.vertex_fiber_oct.size() + nv * 2u);
      const bool has_v3_fiber = (s.fiber_oct.size() == nv * 2u);

      const float sm = w_sex * s.scale_male;
      const float sa = w_age * s.scale_age;
      const float sb = bulge_k * s.scale_bulge;
      const bool fatigued = (!is_apo && fat >= 0.55f);
      // Deepen inter-muscle AO crevice contrast slightly on strongly tensed prime movers so contraction reads crisply!
      const float tense_ao_c = (!is_apo && act > 0.55f) ? std::clamp((act - 0.55f) / 0.40f, 0.0f, 1.0f) : 0.0f;

      const bool has_v2_lbs = (s.joint_id_b.size() == nv && s.joint_w_a.size() == nv);
      for (size_t i = 0; i < nv; ++i) {
        const float px = (s.pos_female[i * 3u + 0u] + sm * static_cast<float>(s.d_male[i * 3u + 0u]) +
                          sa * static_cast<float>(s.d_age[i * 3u + 0u]) + sb * static_cast<float>(s.d_bulge[i * 3u + 0u])) * st_scale;
        const float py = (s.pos_female[i * 3u + 1u] + sm * static_cast<float>(s.d_male[i * 3u + 1u]) +
                          sa * static_cast<float>(s.d_age[i * 3u + 1u]) + sb * static_cast<float>(s.d_bulge[i * 3u + 1u])) * st_scale + floor_y;
        const float pz = (s.pos_female[i * 3u + 2u] + sm * static_cast<float>(s.d_male[i * 3u + 2u]) +
                          sa * static_cast<float>(s.d_age[i * 3u + 2u]) + sb * static_cast<float>(s.d_bulge[i * 3u + 2u])) * st_scale;
        dst.positions.push_back(px);
        dst.positions.push_back(py);
        dst.positions.push_back(pz);
        uint8_t ao_v = s.ao[i];
        if (tense_ao_c > 0.01f) {
          const float a01 = static_cast<float>(ao_v) / 255.0f;
          const float a_boost = std::clamp(0.5f + (a01 - 0.5f) * (1.0f + 0.42f * tense_ao_c) + 0.03f * tense_ao_c, 0.34f, 1.0f);
          ao_v = static_cast<uint8_t>(std::lround(a_boost * 255.0f));
        }
        dst.vertex_ao.push_back(ao_v);
        dst.vertex_joint_id.push_back(s.joint_id[i]);
        dst.vertex_joint_id_b.push_back(has_v2_lbs ? s.joint_id_b[i] : s.joint_id[i]);
        dst.vertex_joint_w_a.push_back(has_v2_lbs ? (static_cast<float>(s.joint_w_a[i]) / 255.0f) : 1.0f);
        uint8_t vm = s.mat_id[i];
        if (fatigued && vm >= 50u && vm < 74u) {
          vm = static_cast<uint8_t>(BoneMaterialKind::FatiguedStrainedMuscle);
        }
        dst.vertex_material.push_back(vm);
        dst.vertex_fiber_oct.push_back(has_v3_fiber ? s.fiber_oct[i * 2u + 0u] : int8_t{0});
        dst.vertex_fiber_oct.push_back(has_v3_fiber ? s.fiber_oct[i * 2u + 1u] : int8_t{127});
      }
      dst.indices.reserve(dst.indices.size() + s.indices.size());
      for (uint32_t idx : s.indices) dst.indices.push_back(vbase + idx);

      // Populate full Hill 3-element MTU & Xia-Frey-Law diagnostics for every clinical MRI muscle
      MuscleMechanicalState st{};
      st.name = s.name;
      st.ta2_code = s.fma_id;
      st.latin_name = s.name;
      st.region = rdefs[rid].mask;
      st.primary_material = is_apo ? BoneMaterialKind::DeepFasciaAponeurosis
                                   : (fatigued ? BoneMaterialKind::FatiguedStrainedMuscle : BoneMaterialKind::SkeletalMuscleBelly);
      st.is_aponeurosis = is_apo;
      st.rest_mtu_length_mm = s.rest_length_mm * st_scale;
      st.optimal_fiber_length_mm = std::max(12.0f, st.rest_mtu_length_mm * 0.52f);
      st.tendon_slack_length_mm = std::max(6.0f, st.rest_mtu_length_mm * 0.48f);
      st.pennation_angle_deg = 12.0f;
      st.pcsa_cm2 = s.pcsa_cm2_f * smmi_area_ratio * sarcopenia_csa * (is_male ? 1.18f : 1.00f) * (st_scale * st_scale);
      st.slow_twitch_fraction = (rid == 1u || rid == 4u) ? 0.62f : 0.48f;
      st.max_isometric_force_n = st.pcsa_cm2 * specific_tension_ncm2;
      st.activation = act;
      st.norm_fiber_length = opts.strain_probe_l_norm;
      st.norm_fiber_velocity = opts.velocity_probe_norm;
      st.compartment_fatigued = fat;
      st.compartment_active = std::min(act, 1.0f - fat);
      st.compartment_resting = std::max(0.0f, 1.0f - st.compartment_fatigued - st.compartment_active);
      st.belly_bulge_ratio = bulge;
      const float vol_cm3 = is_apo ? 0.0f : (s.volume_cm3_f * smmi_area_ratio * sarcopenia_csa * (is_male ? 1.24f : 1.00f) * (st_scale * st_scale * st_scale));
      st.belly_mass_kg = std::max(0.015f, vol_cm3 * 0.00106f);
      st.jiggle_stiffness_npm = 260.0f + 16.0f * st.pcsa_cm2;
      st.total_tendon_force_n = evaluate_hill_muscle_force_n(
          st, st.norm_fiber_length, st.norm_fiber_velocity, st.activation, ecm_col1,
          &st.active_force_n, &st.passive_force_n);
      res.total_muscle_volume_cm3 += vol_cm3;
      ++res.total_muscles_built;
      if (is_apo) ++res.aponeurosis_count;
      else ++res.active_muscle_count;
      res.states.push_back(std::move(st));
    }

    // Helper: register a sculpted curved-sheet complement for the 4 groups omitted in BP3D 4.0
    auto record_sheet_state = [&](const std::string& name, const char* ta2, const char* latin,
                                  MuscleRegionMask reg, bool is_apo, float rest_mm, float base_pcsa_cm2, float pen_deg) {
      const auto [act, fat] = resolve_preset_activation(name, reg, is_apo);
      const float l_eff = is_apo ? 1.0f : std::clamp(opts.strain_probe_l_norm - 0.22f * act, 0.62f, 1.55f);
      const float bulge = is_apo ? 1.0f : std::clamp(1.0f / std::sqrt(std::max(0.55f, l_eff)), 0.86f, 1.26f);
      MuscleMechanicalState st{};
      st.name = name; st.ta2_code = ta2; st.latin_name = latin; st.region = reg;
      st.is_aponeurosis = is_apo;
      st.primary_material = is_apo ? BoneMaterialKind::DeepFasciaAponeurosis
                                   : ((fat >= 0.55f) ? BoneMaterialKind::FatiguedStrainedMuscle : BoneMaterialKind::SkeletalMuscleBelly);
      st.rest_mtu_length_mm = rest_mm;
      st.optimal_fiber_length_mm = std::max(14.0f, rest_mm * 0.55f);
      st.tendon_slack_length_mm = std::max(6.0f, rest_mm * 0.45f);
      st.pennation_angle_deg = pen_deg;
      st.pcsa_cm2 = base_pcsa_cm2 * smmi_area_ratio * sarcopenia_csa * (is_male ? 1.18f : 0.96f) * (st_scale * st_scale);
      st.max_isometric_force_n = st.pcsa_cm2 * specific_tension_ncm2;
      st.activation = act; st.norm_fiber_length = opts.strain_probe_l_norm; st.norm_fiber_velocity = opts.velocity_probe_norm;
      st.compartment_fatigued = fat; st.compartment_active = std::min(act, 1.0f - fat);
      st.compartment_resting = std::max(0.0f, 1.0f - fat - st.compartment_active);
      st.belly_bulge_ratio = bulge;
      const float vol_cm3 = is_apo ? 0.0f : (st.pcsa_cm2 * st.optimal_fiber_length_mm * 0.1f);
      st.belly_mass_kg = std::max(0.02f, vol_cm3 * 0.00106f);
      st.jiggle_stiffness_npm = 260.0f + 16.0f * st.pcsa_cm2;
      st.total_tendon_force_n = evaluate_hill_muscle_force_n(
          st, st.norm_fiber_length, st.norm_fiber_velocity, st.activation, ecm_col1,
          &st.active_force_n, &st.passive_force_n);
      if (name.find("Masseter") != std::string::npos || name.find("Temporalis") != std::string::npos) {
        res.bilateral_jaw_bite_force_n += st.total_tendon_force_n * 0.62f;
      }
      res.total_muscle_volume_cm3 += vol_cm3;
      ++res.total_muscles_built;
      if (is_apo) ++res.aponeurosis_count;
      else ++res.active_muscle_count;
      res.states.push_back(std::move(st));
    };

    // COMPLEMENT 1 (HeadNeck): Full-Resolution Skull-Conformal 4-Layer Freilinger (1987) / Hur / Marur
    // Facial Mimetic, Nasal Cartilage & Masticatory System — ZERO levitation, ZERO air gaps, ZERO orbital tearing!
    if (has_muscle_region(opts.regions, MuscleRegionMask::HeadNeck)) {
      auto& hm = rmeshes[0];
      const BoneIndex* hd = get_b("Head");
      const BoneIndex* jaw = get_b("Jaw");
      const uint8_t j_cr = static_cast<uint8_t>(RigJointId::Cranium);
      const uint8_t j_jaw = static_cast<uint8_t>(RigJointId::Mandible);
      if (hd) {
        // Full-resolution 5.5 mm voxel hash of ALL ectocranial & mandibular vertices (zero subsampling!)
        struct SkullVoxelGrid {
          float cell = 0.0055f;
          struct Vtx { Vec3 pos; Vec3 norm; bool is_jaw; };
          std::vector<Vtx> verts;
          std::unordered_map<int64_t, std::vector<uint32_t>> grid;

          static int64_t key(int ix, int iy, int iz) noexcept {
            return (static_cast<int64_t>(ix) * 73856093LL) ^
                   (static_cast<int64_t>(iy) * 19349663LL) ^
                   (static_cast<int64_t>(iz) * 83492791LL);
          }

          void add_sample(const Vec3& p, const Vec3& n, bool is_jaw) {
            const uint32_t id = static_cast<uint32_t>(verts.size());
            verts.push_back({p, normalize(n), is_jaw});
            const int ix = static_cast<int>(std::floor(p.x / cell));
            const int iy = static_cast<int>(std::floor(p.y / cell));
            const int iz = static_cast<int>(std::floor(p.z / cell));
            grid[key(ix, iy, iz)].push_back(id);
          }

          void add_bone(const BoneIndex* bi, bool is_jaw) {
            if (!bi || !bi->mesh) return;
            const auto& m = *bi->mesh;
            const size_t nv = m.positions.size() / 3u;
            if (nv == 0u || m.normals.size() != nv * 3u) return;
            verts.reserve(verts.size() + nv);
            for (size_t i = 0; i < nv; ++i) {
              add_sample({m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]},
                         {m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}, is_jaw);
            }
          }

          // Snap to nearest outer bone/cartilage surface whose normal agrees with `pref_n` (prevents inner-orbit traps!).
          bool snap_outer(const Vec3& q, const Vec3& pref_n, float max_r, float min_dot,
                          Vec3& out_pos, Vec3& out_norm, int filter = 0) const {
            const Vec3 pn = normalize(pref_n);
            const int cx = static_cast<int>(std::floor(q.x / cell));
            const int cy = static_cast<int>(std::floor(q.y / cell));
            const int cz = static_cast<int>(std::floor(q.z / cell));
            const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
            float best_sc = max_r * 1.45f;
            uint32_t best_id = 0xFFFFFFFFu;
            for (int dx = -rad; dx <= rad; ++dx)
              for (int dy = -rad; dy <= rad; ++dy)
                for (int dz = -rad; dz <= rad; ++dz) {
                  auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
                  if (it == grid.end()) continue;
                  for (uint32_t id : it->second) {
                    const auto& v = verts[id];
                    if (filter == 1 && v.is_jaw) continue;
                    if (filter == 2 && !v.is_jaw) continue;
                    const float nd = dot(v.norm, pn);
                    if (nd < min_dot) continue;
                    const float d = length(v.pos - q);
                    if (d > max_r) continue;
                    const float sc = d + (1.0f - nd) * 0.0045f;
                    if (sc < best_sc) { best_sc = sc; best_id = id; }
                  }
                }
            if (best_id == 0xFFFFFFFFu) return false;
            out_pos = verts[best_id].pos;
            out_norm = verts[best_id].norm;
            return true;
          }
        };

        SkullVoxelGrid sk_grid;
        sk_grid.add_bone(hd, false);
        sk_grid.add_bone(jaw, true);
        if (const BoneIndex* ud = get_b("UpperDentition16")) sk_grid.add_bone(ud, false);
        if (const BoneIndex* ld = get_b("LowerDentition16")) sk_grid.add_bone(ld, true);

        auto smooth_grid = [](std::vector<Vec3>& pts, int nu, int nv, int passes, bool lock_u_ends = true,
                              bool lock_v_edges = false) {
          for (int p = 0; p < passes; ++p) {
            std::vector<Vec3> nxt = pts;
            for (int iu = 0; iu < nu; ++iu) {
              for (int iv = 0; iv < nv; ++iv) {
                if (lock_u_ends && (iu == 0 || iu == nu - 1)) continue;
                if (lock_v_edges && (iv == 0 || iv == nv - 1)) continue;
                Vec3 sum = pts[static_cast<size_t>(iu * nv + iv)] * 4.0f;
                float w = 4.0f;
                if (iu > 0)      { sum = sum + pts[static_cast<size_t>((iu - 1) * nv + iv)]; w += 1.0f; }
                if (iu + 1 < nu) { sum = sum + pts[static_cast<size_t>((iu + 1) * nv + iv)]; w += 1.0f; }
                if (iv > 0)      { sum = sum + pts[static_cast<size_t>(iu * nv + (iv - 1))]; w += 1.0f; }
                if (iv + 1 < nv) { sum = sum + pts[static_cast<size_t>(iu * nv + (iv + 1))]; w += 1.0f; }
                nxt[static_cast<size_t>(iu * nv + iv)] = sum * (1.0f / w);
              }
            }
            pts = std::move(nxt);
          }
        };

        // Exact skull-conformal facial muscle synthesizer:
        //   - `fu = 0`: anchored 0.0-0.5 mm flush on live bone periosteum (ZERO floating end lift!)
        //   - interior: smoothly hugs live outer skull/jaw/nasal cartilage via `sk_grid` without clipping bone
        //   - `fu = 1`: flows cleanly into bony insertion OR interdigitates directly INTO Orbicularis/Modiolus/Frontalis!
        auto emit_conformal_facial = [&](const std::string& name, const char* ta2, const char* latin,
                                         const Vec3& p_orig, const Vec3& p_ins, const Vec3& out_n,
                                         float w0_m, float w_mid_m, float w1_m, float thick_m,
                                         float layer_lift_mm, float conform_w, int bone_filter,
                                         bool snap_orig_bone, bool snap_ins_bone,
                                         uint8_t j_a, uint8_t j_b, float pcsa_cm2) {
          constexpr int kU = 19, kV = 11;
          std::vector<Vec3> sp(kU * kV), sn(kU * kV);
          std::vector<float> st(kU * kV);
          std::vector<uint8_t> sm(kU * kV, 51u), sj(kU * kV, j_a), sjb(kU * kV, j_b);
          std::vector<float> swa(kU * kV, 1.0f);

          const float lift_m = std::clamp(layer_lift_mm, 0.35f, 3.0f) * 0.001f;
          const float span_len = std::max(0.010f, length(p_ins - p_orig));
          const Vec3 tang = normalize(p_ins - p_orig);
          const Vec3 n0 = normalize(out_n - tang * dot(out_n, tang));
          const Vec3 lat = normalize(cross(tang, n0));
          // Gentle organic rounded end-caps eliminate 90-deg corners WITHOUT turning broad muscles into pointy petals!
          const float cap_len = std::clamp(0.22f * w_mid_m / span_len, 0.04f, 0.11f);

          for (int iu = 0; iu < kU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
            // Smooth natural anatomical strap rounding at BOTH ends (broad rounded origins/insertions, zero 90-deg corners!)
            const float end_round_w = 0.54f + 0.46f * std::pow(sin_pi01(fu), 0.30f);
            const float w_u = ((fu < 0.5f) ? (w0_m + (w_mid_m - w0_m) * std::sin(kPi * fu))
                                           : (w1_m + (w_mid_m - w1_m) * std::sin(kPi * fu))) * end_round_w;
            const float wa_u = 1.0f - (fu * fu * (3.0f - 2.0f * fu));
            for (int iv = 0; iv < kV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
              const float lf = (fv - 0.5f) * 2.0f;
              // Superelliptical semicircular end-cap rounding: lateral fibers tuck cleanly inward along `tang`!
              const float cap_r = 1.0f - std::sqrt(std::max(0.0f, 1.0f - lf * lf));
              const float fu_eff = std::clamp(
                  fu + cap_len * cap_r * (1.0f - 2.0f * fu) * (1.0f - 0.55f * std::sin(kPi * fu)),
                  0.0f, 1.0f);
              const Vec3 c_lin = lerp3(p_orig, p_ins, fu_eff);
              const Vec3 n_est = normalize(n0 + lat * (0.28f * lf));
              Vec3 q = c_lin + lat * (lf * 0.5f * w_u);

              Vec3 bp{}, bn{};
              const bool at_orig = (iu == 0 && snap_orig_bone);
              const bool at_ins  = (iu == kU - 1 && snap_ins_bone);
              const float search_r = (at_orig || at_ins) ? 0.018f : 0.016f;
              if (sk_grid.snap_outer(q, n_est, search_r, 0.18f, bp, bn, bone_filter)) {
                const float sd = dot(q - bp, bn);
                const float target_lift = (at_orig || at_ins) ? std::min(lift_m, 0.00040f) : lift_m;
                const Vec3 q_proj = bp + bn * target_lift;
                if (at_orig || at_ins) {
                  const Vec3 q_norm_proj = q + bn * (target_lift - sd);
                  Vec3 q_bl = lerp3(q_norm_proj, q_proj, 0.35f);
                  q_bl.y = std::clamp(q_bl.y, q.y - 0.0018f, q.y + 0.0018f);
                  q = q_bl;
                } else if (sd < target_lift) {
                  q = q + bn * (target_lift - sd);
                } else if (conform_w > 0.01f && sd < 0.011f) {
                  const float end_taper = snap_ins_bone ? 1.0f : (1.0f - 0.85f * fu * fu);
                  const float pull = std::clamp(conform_w * end_taper, 0.0f, 0.92f);
                  Vec3 q_bl = lerp3(q, q_proj, pull);
                  q_bl.y = std::clamp(q_bl.y, q.y - 0.0022f, q.y + 0.0022f);
                  q = q_bl;
                }
                sn[static_cast<size_t>(iu * kV + iv)] = normalize(lerp3(n_est, bn, 0.55f));
              } else {
                sn[static_cast<size_t>(iu * kV + iv)] = n_est;
              }
              // Smooth perimeter feathering so edges melt naturally into bone / OrbicularisOris / Modiolus!
              const float edge_tuck = (1.0f - std::sin(kPi * fu) * std::sqrt(std::max(0.0f, 1.0f - lf * lf)));
              if (!snap_ins_bone && fu > 0.68f) {
                const float t_in = (fu - 0.68f) / 0.32f;
                q = q - n_est * (0.00058f * t_in * t_in);
              } else if (edge_tuck > 0.35f) {
                q = q - n_est * (0.00028f * (edge_tuck - 0.35f));
              }
              const size_t k = static_cast<size_t>(iu * kV + iv);
              sp[k] = q;
              const float u_env = std::pow(sin_pi01(fu), 0.72f);
              const float v_env = std::pow(std::max(0.0f, 1.0f - lf * lf), 0.72f);
              st[k] = std::max(0.00007f, thick_m * (0.06f + 0.94f * u_env * v_env));
              sm[k] = 51u;
              swa[k] = (j_a == j_b) ? 1.0f : wa_u;
            }
          }
          smooth_grid(sp, kU, kV, 3, true, false);
          // Final interior bone-clearance clamp so smoothing never dips into maxilla/zygoma/mandible
          for (int iu = 1; iu + 1 < kU; ++iu) {
            for (int iv = 0; iv < kV; ++iv) {
              const size_t k = static_cast<size_t>(iu * kV + iv);
              Vec3 bp{}, bn{};
              if (sk_grid.snap_outer(sp[k], sn[k], 0.012f, 0.18f, bp, bn, bone_filter)) {
                const float sd = dot(sp[k] - bp, bn);
                const float min_clear = std::max(0.00050f, lift_m * 0.72f);
                if (sd < min_clear) sp[k] = sp[k] + bn * (min_clear - sd);
              }
            }
          }
          append_curved_sheet(hm, kU, kV, sp, sn, st, sm, sj, 0.14f, &sjb, &swa, false);
          record_sheet_state(name, ta2, latin, MuscleRegionMask::HeadNeck, false,
                             length(p_ins - p_orig) * 1000.0f, pcsa_cm2, 0.0f);
        };

        // -----------------------------------------------------------------------------------------
        // STRUCTURAL SCAFFOLD: Exact Live Nasal-Bridge + Bilateral Orbital Craniofacial Frame
        // Measures the true anterior nasal midline peak directly on `Head` so facial muscles, eyes,
        // and nasal cartilage sit dead-center over the skull's bony orbits & nasal bridge (<0.3 mm)!
        // -----------------------------------------------------------------------------------------
        float nasal_mid_x = hd->center.x;
        {
          const auto& hp = hd->mesh->positions;
          const size_t hnv = hp.size() / 3u;
          float nz_max = -1e9f;
          for (size_t i = 0; i < hnv; ++i) {
            const float x = hp[i * 3u + 0u];
            const float y = hp[i * 3u + 1u];
            const float z = hp[i * 3u + 2u];
            const float uy = (y - hd->bmin.y) / std::max(0.08f, hd->span.y);
            if (uy >= 0.34f && uy <= 0.44f && std::fabs(x - hd->center.x) < 0.030f && z > nz_max) {
              nz_max = z;
              nasal_mid_x = x;
            }
          }
        }
        const float u_mid_x = std::clamp((nasal_mid_x - hd->bmin.x) / std::max(0.08f, hd->span.x), 0.40f, 0.60f);
        const AnchorPoint ref_sup_l = resolve_bone_anchor(hd, u_mid_x + 0.22f, 0.49f, 0.94f, { 0.22f, 0.15f, 0.96f}, 0.0f);
        const AnchorPoint ref_sup_r = resolve_bone_anchor(hd, u_mid_x - 0.22f, 0.49f, 0.94f, {-0.22f, 0.15f, 0.96f}, 0.0f);
        const AnchorPoint ref_inf_l = resolve_bone_anchor(hd, u_mid_x + 0.22f, 0.34f, 0.92f, { 0.24f, -0.10f, 0.96f}, 0.0f);
        const AnchorPoint ref_inf_r = resolve_bone_anchor(hd, u_mid_x - 0.22f, 0.34f, 0.92f, {-0.24f, -0.10f, 0.96f}, 0.0f);
        const AnchorPoint ref_med_l = resolve_bone_anchor(hd, u_mid_x + 0.10f, 0.41f, 0.95f, { 0.14f, 0.0f, 0.99f}, 0.0f);
        const AnchorPoint ref_med_r = resolve_bone_anchor(hd, u_mid_x - 0.10f, 0.41f, 0.95f, {-0.14f, 0.0f, 0.99f}, 0.0f);
        const AnchorPoint ref_lat_l = resolve_bone_anchor(hd, u_mid_x + 0.35f, 0.41f, 0.84f, { 0.56f, 0.0f, 0.83f}, 0.0f);
        const AnchorPoint ref_lat_r = resolve_bone_anchor(hd, u_mid_x - 0.35f, 0.41f, 0.84f, {-0.56f, 0.0f, 0.83f}, 0.0f);
        const float face_mid_x = nasal_mid_x;

        // Strictly symmetric bilateral facial anchor sampler around `face_mid_x`:
        // samples BOTH Left & Right sides on the live CT skull/jaw and mirrors (|dx|, y, z) symmetrically!
        auto sym_face_anchor = [&](const BoneIndex* bi, float ux_abs, float uy, float uz,
                                   float nx_abs, float ny, float nz) -> std::array<Vec3, 2> {
          const float bi_umid = std::clamp((face_mid_x - bi->bmin.x) / std::max(0.06f, bi->span.x), 0.40f, 0.60f);
          const AnchorPoint al = resolve_bone_anchor(bi, bi_umid + ux_abs, uy, uz, { nx_abs, ny, nz}, 0.0f);
          const AnchorPoint ar = resolve_bone_anchor(bi, bi_umid - ux_abs, uy, uz, {-nx_abs, ny, nz}, 0.0f);
          if (al.valid && ar.valid) {
            const float dx = 0.5f * (std::fabs(al.pos.x - face_mid_x) + std::fabs(ar.pos.x - face_mid_x));
            const float py = 0.5f * (al.pos.y + ar.pos.y);
            // Prefer anterior cortical margin when one side dips into an open orbital/piriform fossa
            const float pz = 0.35f * std::min(al.pos.z, ar.pos.z) + 0.65f * std::max(al.pos.z, ar.pos.z);
            return {Vec3{face_mid_x + dx, py, pz}, Vec3{face_mid_x - dx, py, pz}};
          }
          const Vec3 p = al.valid ? al.pos : ar.pos;
          const float dx = std::fabs(p.x - face_mid_x);
          return {Vec3{face_mid_x + dx, p.y, p.z}, Vec3{face_mid_x - dx, p.y, p.z}};
        };

        // -----------------------------------------------------------------------------------------
        // ANATOMICAL 5-PART NASAL HYALINE CARTILAGE COMPLEX (Twist-Free UV Arch Coordinates):
        //   1) Recessed Midline Septal Cartilage (`Cartilago septi nasi`, TA2:3227)
        //   2) Paired Triangular Upper Lateral Cartilages (`Cartilago nasi lateralis` L/R, TA2:3229)
        //      extending 68% down to seamlessly overlap the Greater Alar scroll joint (0.0 mm gap!)
        //   3) Paired Greater Alar Cartilages (`Cartilago alaris major` L/R, TA2:3230):
        //      - Sculpted teardrop domal tip + curved lateral crus arching over OPEN DARK NOSTRILS
        //      - Slim paired medial crus forming the anatomical columella down to ANS!
        // -----------------------------------------------------------------------------------------
        Vec3 nasal_bridge_pt{}, nasal_tip_pt{}, nasal_base_pt{};
        std::array<Vec3, 2> nasal_ala_pt{};
        {
          // CRITICAL: sample Anterior Nasal Spine (`ans`) at `uy = 0.195f` on solid maxillary floor (NOT `0.255` inside
          // the empty piriform aperture where nearest-vertex snapped upward to nasal bones and collapsed nose height!)
          const AnchorPoint rhin = resolve_bone_anchor(hd, 0.50f, 0.37f, 0.985f, {0.0f, 0.20f, 0.98f}, 0.0f);
          const AnchorPoint ans  = resolve_bone_anchor(hd, 0.50f, 0.195f, 0.905f, {0.0f, -0.18f, 0.98f}, 0.0f);
          const auto pir_lr = sym_face_anchor(hd, 0.095f, 0.245f, 0.92f, 0.65f, 0.05f, 0.75f);
          if (rhin.valid && ans.valid) {
            nasal_bridge_pt = {face_mid_x, rhin.pos.y, rhin.pos.z};
            const float ans_y = std::min(ans.pos.y, nasal_bridge_pt.y - 0.028f * h_scale);
            nasal_base_pt   = {face_mid_x, ans_y, ans.pos.z};
            const float nose_h = std::max(0.028f * h_scale, nasal_bridge_pt.y - nasal_base_pt.y);
            const float half_w_pir = std::clamp(0.5f * (pir_lr[0].x - pir_lr[1].x), 0.0095f * h_scale, 0.0138f * h_scale);
            nasal_tip_pt = {
                face_mid_x,
                nasal_base_pt.y + nose_h * 0.24f,
                std::max(nasal_bridge_pt.z, nasal_base_pt.z) + 0.0094f * h_scale,
            };
            const Vec3 scroll_dors = lerp3(nasal_bridge_pt, nasal_tip_pt, 0.64f);
            const uint8_t m_cart = static_cast<uint8_t>(BoneMaterialKind::CostalCartilage);

            // 1. Midline Septal Hyaline Cartilage Plate (`Cartilago septi nasi`, TA2:3227 — cleanly recessed behind bridge!)
            {
              constexpr int kSU = 10, kSV = 6;
              std::vector<Vec3> sp(kSU * kSV), sn(kSU * kSV);
              std::vector<float> st(kSU * kSV, 0.00095f * h_scale);
              std::vector<uint8_t> sm(kSU * kSV, m_cart), sj(kSU * kSV, j_cr);
              const Vec3 sep_ant_top = nasal_bridge_pt + Vec3{0.0f, -0.0008f * h_scale, -0.0014f * h_scale};
              const Vec3 sep_ant_tip = nasal_tip_pt + Vec3{0.0f, 0.0005f * h_scale, -0.0028f * h_scale};
              const Vec3 sep_ant_bot = nasal_base_pt + Vec3{0.0f, 0.0008f * h_scale, -0.0004f * h_scale};
              const Vec3 sep_post_top = {face_mid_x, nasal_bridge_pt.y - 0.002f * h_scale, nasal_base_pt.z - 0.011f * h_scale};
              const Vec3 sep_post_bot = {face_mid_x, nasal_base_pt.y + 0.001f * h_scale, nasal_base_pt.z - 0.011f * h_scale};
              for (int iu = 0; iu < kSU; ++iu) {
                const float fu = static_cast<float>(iu) / static_cast<float>(kSU - 1);
                const Vec3 front_p = (fu < 0.65f) ? lerp3(sep_ant_top, sep_ant_tip, fu / 0.65f)
                                                  : lerp3(sep_ant_tip, sep_ant_bot, (fu - 0.65f) / 0.35f);
                const Vec3 back_p  = lerp3(sep_post_top, sep_post_bot, fu);
                for (int iv = 0; iv < kSV; ++iv) {
                  const float fv = static_cast<float>(iv) / static_cast<float>(kSV - 1);
                  const size_t k = static_cast<size_t>(iu * kSV + iv);
                  sp[k] = lerp3(back_p, front_p, fv);
                  sn[k] = {1.0f, 0.0f, 0.0f};
                  st[k] = (0.00085f + 0.00035f * std::sin(kPi * fv)) * h_scale;
                }
              }
              append_curved_sheet(hm, kSU, kSV, sp, sn, st, sm, sj, 0.18f);
              record_sheet_state("NasalSeptalCartilage", "TA2:3227", "Cartilago septi nasi",
                                 MuscleRegionMask::HeadNeck, true, nose_h * 1000.0f, 0.18f, 0.0f);
            }

            // 2 & 3. Paired Triangular Upper Lateral Cartilages + Twist-Free Greater Alar Dome & Columella (L & R!)
            for (int si = 0; si < 2; ++si) {
              const float s = (si == 0) ? 1.0f : -1.0f;
              const char* suf = (si == 0) ? "_L" : "_R";

              // 2. Upper Lateral Nasal Cartilage (`Cartilago nasi lateralis`, TA2:3229 — continuous dorsal tent roof!)
              {
                constexpr int kUU = 11, kUV = 9;
                std::vector<Vec3> up(kUU * kUV), un(kUU * kUV);
                std::vector<float> ut(kUU * kUV, 0.00078f * h_scale);
                std::vector<uint8_t> um(kUU * kUV, m_cart), uj(kUU * kUV, j_cr);
                const Vec3 lat_top = {face_mid_x + s * (half_w_pir * 0.54f),
                                      nasal_bridge_pt.y - 0.0010f * h_scale,
                                      nasal_bridge_pt.z - 0.0040f * h_scale};
                const Vec3 lat_bot = {face_mid_x + s * (half_w_pir * 0.96f),
                                      scroll_dors.y - 0.0012f * h_scale,
                                      pir_lr[static_cast<size_t>(si)].z - 0.0004f * h_scale};
                for (int iu = 0; iu < kUU; ++iu) {
                  const float fu = static_cast<float>(iu) / static_cast<float>(kUU - 1);  // 0=Rhinion .. 1=Scroll overlap
                  const Vec3 med_p = lerp3(nasal_bridge_pt, scroll_dors, fu);
                  const Vec3 lat_p = lerp3(lat_top, lat_bot, fu);
                  for (int iv = 0; iv < kUV; ++iv) {
                    const float fv = static_cast<float>(iv) / static_cast<float>(kUV - 1);  // 0=Midline dorsum .. 1=Piriform rim
                    Vec3 q = lerp3(med_p, lat_p, fv);
                    q.z += 0.00045f * std::sin(kPi * fv) * h_scale;
                    if (fu > 0.85f) q.z -= 0.0003f * ((fu - 0.85f) / 0.15f) * h_scale;
                    const size_t k = static_cast<size_t>(iu * kUV + iv);
                    up[k] = q;
                    un[k] = normalize({s * (0.58f + 0.34f * fv), 0.16f, 0.80f - 0.36f * fv});
                    ut[k] = (0.00065f + 0.00035f * std::sin(kPi * fu) * std::sin(kPi * fv)) * h_scale;
                    sk_grid.add_sample(q, un[k], false);
                  }
                }
                append_curved_sheet(hm, kUU, kUV, up, un, ut, um, uj, 0.20f);
                record_sheet_state(std::string("UpperLateralNasalCartilage") + suf, "TA2:3229",
                                   "Cartilago nasi lateralis", MuscleRegionMask::HeadNeck, true,
                                   nose_h * 680.0f, 0.18f, 0.0f);
              }

              // 3A. Greater Alar Cartilage — Lateral Crus & Domal Tip Hood (`Cartilago alaris major`, TA2:3230)
              //     Explicit twist-free UV arch flowing flush from UpperLateral scroll -> rounded tip -> arched open nostril!
              {
                constexpr int kAU = 15, kAV = 9;
                std::vector<Vec3> ap(kAU * kAV), an(kAU * kAV);
                std::vector<float> at(kAU * kAV);
                std::vector<uint8_t> am(kAU * kAV, m_cart), aj(kAU * kAV, j_cr);
                const float z_pir = pir_lr[static_cast<size_t>(si)].z - 0.0005f * h_scale;
                for (int iu = 0; iu < kAU; ++iu) {
                  const float fu = static_cast<float>(iu) / static_cast<float>(kAU - 1);  // 0=Midline tip .. 1=Piriform alar base
                  const float ang = fu * (0.50f * kPi);
                  const float sa = std::sin(ang), ca = std::cos(ang);
                  const float wing_x = face_mid_x + s * (half_w_pir * 1.00f * std::pow(sa, 0.90f)) * h_scale;
                  // Lower border arches smoothly UPWARD over the open nostril (+3.4 mm arch above nasal_base_pt.y)!
                  const float nostril_arch = 0.0034f * std::sin(kPi * std::pow(fu, 0.85f)) * h_scale;
                  const float y_low = std::lerp(nasal_tip_pt.y - 0.0020f * h_scale, nasal_base_pt.y + 0.0012f * h_scale,
                                                std::pow(fu, 0.78f)) + nostril_arch;
                  // Upper border meets UpperLateral scroll seamlessly at `scroll_dors` (0.0 mm profile visor step!)
                  const float y_hi = std::lerp(scroll_dors.y + 0.0006f * h_scale, scroll_dors.y - 0.0014f * h_scale, fu);
                  const float z_scroll = std::lerp(scroll_dors.z + 0.00015f * h_scale, z_pir, std::pow(fu, 1.10f));
                  const float z_tip_arc = std::lerp(z_pir, nasal_tip_pt.z, std::pow(std::max(0.0f, ca), 0.85f));
                  for (int iv = 0; iv < kAV; ++iv) {
                    const float fv = static_cast<float>(iv) / static_cast<float>(kAV - 1);  // 0=Nostril rim .. 1=Scroll junction
                    const float y_q = std::lerp(y_low, y_hi, fv);
                    // Gentle natural anatomical tip convexity tapering cleanly to 0 at scroll (`fv -> 1`)!
                    const float tip_curve = (0.00075f * std::sin(kPi * fv) - 0.0011f * (1.0f - fv) * (1.0f - fv)) *
                                            (0.35f + 0.65f * ca) * h_scale;
                    const float x_q = std::lerp(wing_x, face_mid_x + s * (half_w_pir * 0.94f * std::pow(sa, 0.92f)) * h_scale,
                                                fv * 0.65f);
                    const float z_q = std::lerp(z_tip_arc, z_scroll, std::pow(fv, 0.85f)) + tip_curve;
                    const size_t k = static_cast<size_t>(iu * kAV + iv);
                    ap[k] = {x_q, y_q, z_q};
                    an[k] = normalize({s * (0.12f + 0.80f * sa), -0.25f * (1.0f - fv) + 0.16f * fv,
                                       std::max(0.18f, 0.94f * ca)});
                    const float edge_t = 0.45f + 0.55f * std::sin(kPi * fv) * (0.55f + 0.45f * std::sin(kPi * fu));
                    at[k] = (0.00058f * edge_t) * h_scale;
                    sk_grid.add_sample(ap[k], an[k], false);
                  }
                }
                smooth_grid(ap, kAU, kAV, 1, true, true);
                nasal_ala_pt[static_cast<size_t>(si)] = ap[static_cast<size_t>(11 * kAV + 3)];
                append_curved_sheet(hm, kAU, kAV, ap, an, at, am, aj, 0.18f);
                record_sheet_state(std::string("GreaterAlarCartilage") + suf, "TA2:3230",
                                   "Cartilago alaris major (crus laterale)", MuscleRegionMask::HeadNeck, true,
                                   22.0f, 0.16f, 0.0f);
              }

              // 3B. Greater Alar Cartilage — Medial Crus / Columella (`Crus mediale`, framing medial border of open naris!)
              {
                constexpr int kMU = 9, kMV = 5;
                std::vector<Vec3> mp(kMU * kMV), mn(kMU * kMV);
                std::vector<float> mt(kMU * kMV, 0.00055f * h_scale);
                std::vector<uint8_t> mm(kMU * kMV, m_cart), mj(kMU * kMV, j_cr);
                const Vec3 c_top = {face_mid_x + s * 0.0011f * h_scale, nasal_tip_pt.y - 0.0018f * h_scale, nasal_tip_pt.z - 0.0008f * h_scale};
                const Vec3 c_bot = {face_mid_x + s * 0.0013f * h_scale, nasal_base_pt.y + 0.0002f * h_scale, nasal_base_pt.z + 0.0008f * h_scale};
                for (int iu = 0; iu < kMU; ++iu) {
                  const float fu = static_cast<float>(iu) / static_cast<float>(kMU - 1);
                  const Vec3 ctr = lerp3(c_top, c_bot, fu) + Vec3{0.0f, -0.0005f * std::sin(kPi * fu) * h_scale, 0.0f};
                  const float hw = (0.0013f + 0.0004f * std::sin(kPi * fu)) * h_scale;
                  for (int iv = 0; iv < kMV; ++iv) {
                    const float fv = static_cast<float>(iv) / static_cast<float>(kMV - 1);
                    const size_t k = static_cast<size_t>(iu * kMV + iv);
                    mp[k] = {face_mid_x + s * (0.0002f * h_scale + fv * hw * 2.0f), ctr.y + 0.0004f * fv * h_scale, ctr.z};
                    mn[k] = normalize({s * (0.15f + 0.65f * fv), -0.82f, 0.38f * (1.0f - fu)});
                  }
                }
                append_curved_sheet(hm, kMU, kMV, mp, mn, mt, mm, mj, 0.16f);
              }
            }
          }
        }

        // -----------------------------------------------------------------------------------------
        // LAYER 3 (Epicranial Cap): Full-Res Skull-Conformal Occipitofrontalis + Galea Aponeurotica!
        // Extends cleanly down onto the supraorbital brow ridges so it meets Orbicularis Oculi & Procerus!
        // -----------------------------------------------------------------------------------------
        std::array<Vec3, 3> frontalis_brow_pts{};  // [0]=L mid-brow, [1]=R mid-brow, [2]=glabella midline
        if (opts.include_fasciae) {
          constexpr int kU = 28, kV = 24;
          std::vector<Vec3> g_p(kU * kV), g_n(kU * kV);
          std::vector<float> g_t(kU * kV, 0.0014f);
          std::vector<uint8_t> g_m(kU * kV, 51u), g_j(kU * kV, j_cr);
          for (int iu = 0; iu < kU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0=Supraorbital brow .. 1=Occiput
            for (int iv = 0; iv < kV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);  // 0=Right .. 1=Left
              const float lat = (fv - 0.5f) * 2.0f;
              const float alat = std::fabs(lat);
              const float brow_arch = 0.020f + 0.010f * std::exp(-alat * alat * 9.0f) + 0.036f * alat * alat;
              const float occ_arch  = 0.905f - 0.030f * alat * alat;
              const float ang_ap = (brow_arch + (occ_arch - brow_arch) * fu) * kPi;
              const float end_round = std::pow(sin_pi01(0.06f + 0.88f * fu), 0.14f);
              const float lat_w = ((fu < 0.34f) ? (0.96f - 0.04f * (fu / 0.34f))
                                                : (0.88f + 0.07f * std::sin(kPi * fu))) * end_round;
              const Vec3 dir = normalize({lat * lat_w, std::sin(ang_ap), std::cos(ang_ap)});
              const Vec3 target = Vec3{face_mid_x, hd->center.y, hd->center.z} +
                                  Vec3{dir.x * hd->span.x * 0.55f,
                                       dir.y * hd->span.y * 0.56f,
                                       dir.z * hd->span.z * 0.56f};
              Vec3 bp{}, bn{};
              const size_t k = static_cast<size_t>(iu * kV + iv);
              if (sk_grid.snap_outer(target, dir, 0.038f, 0.15f, bp, bn, 1)) {
                g_p[k] = bp + bn * 0.00055f;
                g_n[k] = normalize(lerp3(bn, dir, 0.35f));
              } else {
                const AnchorPoint ap = project_world_to_bone(hd, target, dir, -0.6f);
                g_p[k] = ap.valid ? ap.pos : target;
                g_n[k] = ap.valid ? normalize(lerp3(ap.normal, dir, 0.35f)) : dir;
              }
              const float front_edge = 0.27f - 0.042f * std::exp(-alat * alat * 14.0f) - 0.036f * alat * alat;
              const float occ_edge   = 0.78f + 0.032f * std::exp(-alat * alat * 10.0f);
              if (fu > front_edge + 0.07f && fu < occ_edge - 0.07f) {
                g_m[k] = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
                g_t[k] = 0.0011f;
              } else {
                const float trans = (fu <= 0.5f)
                                        ? std::clamp((fu - (front_edge - 0.05f)) / 0.12f, 0.0f, 1.0f)
                                        : std::clamp(((occ_edge + 0.05f) - fu) / 0.12f, 0.0f, 1.0f);
                const float lat_feather = std::clamp((alat - 0.84f) / 0.16f, 0.0f, 1.0f);
                const float tw = std::clamp(std::max(trans, 0.60f * lat_feather), 0.0f, 1.0f);
                g_m[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 46.0f)));
                g_t[k] = (0.0010f + 0.00075f * (1.0f - tw)) * global_rad_scale;
              }
            }
          }
          smooth_grid(g_p, kU, kV, 2, false, false);
          for (size_t k = 0; k < g_p.size(); ++k) {
            Vec3 bp{}, bn{};
            if (sk_grid.snap_outer(g_p[k], g_n[k], 0.015f, 0.18f, bp, bn, 1)) {
              g_p[k] = bp + bn * 0.00055f;
              g_n[k] = bn;
            }
          }
          frontalis_brow_pts[0] = g_p[static_cast<size_t>(1 * kV + (kV * 3) / 4)];
          frontalis_brow_pts[1] = g_p[static_cast<size_t>(1 * kV + kV / 4)];
          frontalis_brow_pts[2] = g_p[static_cast<size_t>(1 * kV + kV / 2)];
          append_curved_sheet(hm, kU, kV, g_p, g_n, g_t, g_m, g_j, 0.10f);
          record_sheet_state("OccipitofrontalisGalea", "TA2:2053", "Musculus occipitofrontalis & Galea aponeurotica",
                             MuscleRegionMask::HeadNeck, true, 248.0f, 4.4f, 0.0f);
        } else {
          const AnchorPoint gl = resolve_bone_anchor(hd, 0.50f, 0.49f, 0.96f, {0.0f, 0.15f, 0.99f}, 0.0f);
          frontalis_brow_pts[2] = {face_mid_x, gl.pos.y, gl.pos.z};
          frontalis_brow_pts[0] = frontalis_brow_pts[2] + Vec3{ 0.025f * h_scale, 0.004f, -0.004f};
          frontalis_brow_pts[1] = frontalis_brow_pts[2] + Vec3{-0.025f * h_scale, 0.004f, -0.004f};
        }

        // -----------------------------------------------------------------------------------------
        // ANATOMICAL EYEBALLS (Gullstrand Globe Metrics: R_sclera=11.6mm, R_cornea=7.8mm, R_limbus=5.65mm)
        // Recessed deep inside the bony orbital cavity (~5.2 mm behind supraorbital brow arch!)
        // + LAYER 1 (Periorbital): Smooth 360-deg Globe-Draped Orbicularis Oculi (100% mirrored L/R!)
        // -----------------------------------------------------------------------------------------
        const float dx_med = 0.5f * (std::fabs(ref_med_l.pos.x - face_mid_x) + std::fabs(ref_med_r.pos.x - face_mid_x));
        const float dx_lat = 0.5f * (std::fabs(ref_lat_l.pos.x - face_mid_x) + std::fabs(ref_lat_r.pos.x - face_mid_x));
        const float orb_dx_sym = std::clamp(0.50f * (dx_med + dx_lat), 0.0285f * h_scale, 0.0325f * h_scale);
        const float orb_y_sym = 0.25f * (ref_sup_l.pos.y + ref_sup_r.pos.y + ref_inf_l.pos.y + ref_inf_r.pos.y) + 0.0005f * h_scale;
        const float orb_z_sym = 0.25f * (ref_sup_l.pos.z + ref_sup_r.pos.z + ref_inf_l.pos.z + ref_inf_r.pos.z) + 0.0005f * h_scale;
        const float z_floor_rim_sym = std::max({ref_sup_l.pos.z, ref_sup_r.pos.z, ref_inf_l.pos.z, ref_inf_r.pos.z}) - 0.012f * h_scale;

        // Synthesize watertight bilateral anatomical Eyeballs (`Eyeball_L`, `Eyeball_R`) recessed cleanly
        // inside the bony orbits (corneal apex sits flush inside the orbital rim, NEVER protruding!)
        const float r_globe = 0.0116f * h_scale;
        const float r_limbus = 0.00560f * h_scale;
        std::array<Vec3, 2> eye_center{};
        for (int si = 0; si < 2; ++si) {
          const float s = (si == 0) ? 1.0f : -1.0f;
          const char* suf = (si == 0) ? "_L" : "_R";
          // Hertel exophthalmometry-calibrated globe: corneal apex sits ~2.6 mm behind supraorbital brow arch
          // so Orbicularis Oculi drapes in a naturally CONVEX dome over the cornea across both Female & Male orbits!
          const Vec3 ec = {face_mid_x + s * orb_dx_sym, orb_y_sym - 0.0008f * h_scale, orb_z_sym - r_globe - 0.0026f * h_scale};
          eye_center[static_cast<size_t>(si)] = ec;
          const Vec3 gaze = normalize({s * 0.028f, -0.022f, 0.999f});
          const Vec3 e_rt = normalize(cross({0.0f, 1.0f, 0.0f}, gaze));
          const Vec3 e_up = normalize(cross(gaze, e_rt));

          constexpr int kAz = 32;
          constexpr int kIrisRings = 7;
          constexpr int kScleraRings = 12;
          const float phi_limbus = std::asin(std::clamp(r_limbus / r_globe, 0.1f, 0.85f));
          const uint32_t base_v = static_cast<uint32_t>(hm.positions.size() / 3u);
          const size_t idx_begin = hm.indices.size();

          auto push_eye_v = [&](const Vec3& p, uint8_t mat_id, uint8_t ao_u8) {
            hm.positions.push_back(p.x);
            hm.positions.push_back(p.y);
            hm.positions.push_back(p.z);
            hm.vertex_ao.push_back(ao_u8);
            hm.vertex_joint_id.push_back(j_cr);
            hm.vertex_joint_id_b.push_back(j_cr);
            hm.vertex_joint_w_a.push_back(1.0f);
            hm.vertex_material.push_back(mat_id);
            hm.vertex_fiber_oct.push_back(0);
            hm.vertex_fiber_oct.push_back(127);
          };

          const float cornea_bulge = 0.0012f * h_scale;
          push_eye_v(ec + gaze * (r_globe + cornea_bulge),
                     static_cast<uint8_t>(BoneMaterialKind::IrisBlue), 0u);

          for (int ir = 1; ir <= kIrisRings; ++ir) {
            const float fr = static_cast<float>(ir) / static_cast<float>(kIrisRings);
            const float phi = phi_limbus * fr;
            const float sp = std::sin(phi), cp = std::cos(phi);
            const float c_lift = cornea_bulge * (1.0f - fr * fr);
            const uint8_t ao_iris = static_cast<uint8_t>(std::clamp(std::lround(fr * 255.0f), 0L, 255L));
            for (int ia = 0; ia < kAz; ++ia) {
              const float th = 2.0f * kPi * static_cast<float>(ia) / static_cast<float>(kAz);
              const Vec3 dir = gaze * cp + e_rt * (sp * std::cos(th)) + e_up * (sp * std::sin(th));
              push_eye_v(ec + dir * r_globe + gaze * c_lift,
                         static_cast<uint8_t>(BoneMaterialKind::IrisBlue), ao_iris);
            }
          }
          for (int ir = 0; ir < kScleraRings; ++ir) {
            const float fs = static_cast<float>(ir) / static_cast<float>(kScleraRings);
            const float phi = phi_limbus + (kPi - phi_limbus) * fs;
            const float sp = std::sin(phi), cp = std::cos(phi);
            const uint8_t ao_sc = static_cast<uint8_t>(std::clamp(std::lround((0.88f + 0.12f * (1.0f - fs)) * 255.0f), 190L, 255L));
            for (int ia = 0; ia < kAz; ++ia) {
              const float th = 2.0f * kPi * static_cast<float>(ia) / static_cast<float>(kAz);
              const Vec3 dir = gaze * cp + e_rt * (sp * std::cos(th)) + e_up * (sp * std::sin(th));
              push_eye_v(ec + dir * r_globe, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), ao_sc);
            }
          }
          const uint32_t post_pole = static_cast<uint32_t>(hm.positions.size() / 3u);
          push_eye_v(ec - gaze * r_globe, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), 192u);

          const uint32_t r1_base = base_v + 1u;
          for (int ia = 0; ia < kAz; ++ia) {
            const uint32_t nxt = static_cast<uint32_t>((ia + 1) % kAz);
            hm.indices.push_back(base_v);
            hm.indices.push_back(r1_base + static_cast<uint32_t>(ia));
            hm.indices.push_back(r1_base + nxt);
          }
          const int total_rings = kIrisRings + kScleraRings;
          for (int r = 0; r < total_rings - 1; ++r) {
            if (r == kIrisRings - 1) continue;
            const uint32_t a0 = base_v + 1u + static_cast<uint32_t>(r * kAz);
            const uint32_t a1 = base_v + 1u + static_cast<uint32_t>((r + 1) * kAz);
            for (int ia = 0; ia < kAz; ++ia) {
              const uint32_t nxt = static_cast<uint32_t>((ia + 1) % kAz);
              hm.indices.push_back(a0 + static_cast<uint32_t>(ia));
              hm.indices.push_back(a1 + static_cast<uint32_t>(ia));
              hm.indices.push_back(a1 + nxt);
              hm.indices.push_back(a0 + static_cast<uint32_t>(ia));
              hm.indices.push_back(a1 + nxt);
              hm.indices.push_back(a0 + nxt);
            }
          }
          const uint32_t last_r = base_v + 1u + static_cast<uint32_t>((total_rings - 1) * kAz);
          for (int ia = 0; ia < kAz; ++ia) {
            const uint32_t nxt = static_cast<uint32_t>((ia + 1) % kAz);
            hm.indices.push_back(last_r + static_cast<uint32_t>(ia));
            hm.indices.push_back(post_pole);
            hm.indices.push_back(last_r + nxt);
          }
          ensure_positive_signed_volume(hm, idx_begin, ec);
          record_sheet_state(std::string("Eyeball") + suf, "TA2:6734", "Bulbus oculi",
                             MuscleRegionMask::HeadNeck, true, 24.0f, 0.2f, 0.0f);
        }

        // Build FLAT, THIN, BONE-HUGGING 360-deg Left Orbicularis Oculi (Pars Orbitalis plastered flush
        // onto Frontal/Zygomatic/Maxillary orbital rim + Pars Palpebralis draped tightly over Gullstrand globe!),
        // then mirror EVERY vertex across `face_mid_x` for Right Orbicularis Oculi -> ZERO floating goggle cups!
        constexpr int kOrbSeg = 37, kOrbRad = 11;
        std::array<Vec3, 2> orb_inf_rim{}, orb_med_rim{}, orb_sup_rim{};
        {
          const Vec3 ec_l = eye_center[0];
          const Vec3 fn_l = normalize({0.18f, 0.02f, 0.983f});
          const Vec3 rt_l = normalize(cross({0.0f, 1.0f, 0.0f}, fn_l));
          const Vec3 up_l = normalize(cross(fn_l, rt_l));
          const Vec3 rim_c_l = {face_mid_x + orb_dx_sym, orb_y_sym, orb_z_sym - 0.0020f * h_scale};

          std::vector<Vec3> op_l(kOrbSeg * kOrbRad), on_l(kOrbSeg * kOrbRad);
          std::vector<float> ot_l(kOrbSeg * kOrbRad);
          std::vector<uint8_t> om_l(kOrbSeg * kOrbRad, 51u), oj_l(kOrbSeg * kOrbRad, j_cr);

          for (int iu = 0; iu < kOrbSeg; ++iu) {
            const float th = (iu == kOrbSeg - 1) ? 0.0f : (2.0f * kPi * static_cast<float>(iu) / static_cast<float>(kOrbSeg - 1));
            const float cth = std::cos(th), sth = std::sin(th);
            const bool is_med = ((rt_l.x * cth) < 0.0f);
            // Anatomical outer Pars Orbitalis margin hugging the bony Frontal/Zygomatic/Maxilla rim tightly!
            const float rx_out = (is_med ? 0.0176f : 0.0230f) * h_scale;
            const float ry_out = ((sth >= 0.0f) ? 0.0172f : 0.0186f) * h_scale;
            const float wrap_out = (is_med ? 0.0012f : 0.0108f) * cth * cth * h_scale + 0.0016f * sth * sth * h_scale;
            Vec3 p_out = rim_c_l + rt_l * (cth * rx_out) + up_l * (sth * ry_out) - fn_l * wrap_out;
            const Vec3 n_out = normalize(fn_l + rt_l * ((is_med ? 0.18f : 0.34f) * cth) + up_l * (0.24f * sth));
            // Pull outer orbital margin FLUSH onto the bony orbital rim along `fn_l` (both inward & outward!)
            // so the outer skirt NEVER hovers in air off the zygoma/brow!
            {
              Vec3 bp{}, bn{};
              if (sk_grid.snap_outer(p_out, fn_l, 0.016f, 0.32f, bp, bn, 1) && bp.z >= z_floor_rim_sym - 0.004f) {
                const float sd = dot(p_out - bp, bn);
                const float dz = std::clamp((0.00085f - sd) / std::max(0.55f, dot(fn_l, bn)), -0.0065f, 0.0055f);
                p_out = p_out + fn_l * dz;
              }
            }

            // Calm, natural almond palpebral fissure cleanly embracing the full eyeball
            const float slit_x = (is_med ? 0.0118f : 0.0126f) * h_scale;
            const float slit_y = ((sth >= 0.0f) ? 0.0045f : 0.0038f) * std::pow(std::fabs(sth), 1.15f) * h_scale;
            const float corner_wrap = (is_med ? 0.0018f : 0.0034f) * cth * cth * h_scale;
            const Vec3 lid_c = {ec_l.x, ec_l.y + 0.0002f * h_scale, ec_l.z + r_globe + 0.0010f * h_scale};
            Vec3 p_in = lid_c + rt_l * (cth * slit_x) + up_l * ((sth >= 0.0f ? 1.0f : -1.0f) * slit_y) - fn_l * corner_wrap;
            const Vec3 d_in = p_in - ec_l;
            const float r_in = length(d_in);
            const float min_r_in = r_globe + 0.00095f * h_scale;
            if (r_in < min_r_in && r_in > 1e-5f) p_in = ec_l + d_in * (min_r_in / r_in);

            for (int iv = 0; iv < kOrbRad; ++iv) {
              const float fr = static_cast<float>(iv) / static_cast<float>(kOrbRad - 1);
              Vec3 p = lerp3(p_in, p_out, fr);
              const Vec3 d_ec = p - ec_l;
              const float r_cur = length(d_ec);
              const float min_r = r_globe + (0.00090f + 0.00025f * std::sin(kPi * fr)) * h_scale;
              if (r_cur < min_r && r_cur > 1e-5f) p = ec_l + d_ec * (min_r / r_cur);
              const Vec3 n_est = normalize(lerp3(normalize(p - ec_l), n_out, std::pow(fr, 0.65f)));
              if (fr >= 0.45f) {
                Vec3 bp{}, bn{};
                if (sk_grid.snap_outer(p, fn_l, 0.013f, 0.32f, bp, bn, 1) && bp.z >= z_floor_rim_sym - 0.004f) {
                  const float sd = dot(p - bp, bn);
                  const float pull_w = std::clamp((fr - 0.45f) / 0.55f, 0.0f, 1.0f);
                  const float dz = (sd < 0.00085f)
                                       ? std::min(0.0050f, (0.00085f - sd) / std::max(0.55f, dot(fn_l, bn)))
                                       : (-pull_w * std::min(0.0045f, (sd - 0.00085f) / std::max(0.55f, dot(fn_l, bn))));
                  p = p + fn_l * dz;
                }
              }
              const size_t k = static_cast<size_t>(iu * kOrbRad + iv);
              op_l[k] = p;
              on_l[k] = n_est;
              // Paper-thin sleek anatomical eyelid sheet (0.34..0.68 mm — ZERO puffy rubber donut lip!)
              ot_l[k] = (0.00032f + 0.00034f * std::sin(kPi * std::pow(fr, 0.78f))) * global_rad_scale;
            }
          }
          // Smooth interior ring (4 passes for silky bone-hugging transition along `fn_l`)
          for (int pass = 0; pass < 4; ++pass) {
            std::vector<Vec3> nxt = op_l;
            for (int iu = 0; iu < kOrbSeg - 1; ++iu) {
              const int ip = (iu + kOrbSeg - 2) % (kOrbSeg - 1);
              const int inx = (iu + 1) % (kOrbSeg - 1);
              for (int iv = 1; iv < kOrbRad; ++iv) {
                const size_t k = static_cast<size_t>(iu * kOrbRad + iv);
                Vec3 sum = op_l[k] * 4.0f + op_l[static_cast<size_t>(ip * kOrbRad + iv)] + op_l[static_cast<size_t>(inx * kOrbRad + iv)];
                float w = 6.0f;
                if (iv > 0)           { sum = sum + op_l[static_cast<size_t>(iu * kOrbRad + (iv - 1))]; w += 1.0f; }
                if (iv + 1 < kOrbRad) { sum = sum + op_l[static_cast<size_t>(iu * kOrbRad + (iv + 1))]; w += 1.0f; }
                Vec3 q = sum * (1.0f / w);
                const Vec3 d_ec = q - ec_l;
                const float rc = length(d_ec);
                const float mr = r_globe + 0.00090f * h_scale;
                if (rc < mr && rc > 1e-5f) q = ec_l + d_ec * (mr / rc);
                if (iv >= 4) {
                  Vec3 bp{}, bn{};
                  if (sk_grid.snap_outer(q, fn_l, 0.011f, 0.32f, bp, bn, 1) && bp.z >= z_floor_rim_sym - 0.004f) {
                    const float sd = dot(q - bp, bn);
                    if (sd < 0.00080f) {
                      const float dz = std::min(0.0045f, (0.00080f - sd) / std::max(0.55f, dot(fn_l, bn)));
                      q = q + fn_l * dz;
                    }
                  }
                }
                nxt[k] = q;
              }
            }
            for (int iv = 0; iv < kOrbRad; ++iv) nxt[static_cast<size_t>((kOrbSeg - 1) * kOrbRad + iv)] = nxt[static_cast<size_t>(iv)];
            op_l = std::move(nxt);
          }

          // Mirror Left grid EXACTLY across `face_mid_x` (reversing `iu` order so winding stays outward!)
          const Vec3 fn_r = {-fn_l.x, fn_l.y, fn_l.z};
          std::vector<Vec3> op_r(kOrbSeg * kOrbRad), on_r(kOrbSeg * kOrbRad);
          std::vector<float> ot_r(kOrbSeg * kOrbRad);
          for (int iu = 0; iu < kOrbSeg; ++iu) {
            const int src_u = (kOrbSeg - 1) - iu;
            for (int iv = 0; iv < kOrbRad; ++iv) {
              const size_t ks = static_cast<size_t>(src_u * kOrbRad + iv);
              const size_t kd = static_cast<size_t>(iu * kOrbRad + iv);
              Vec3 pr = {2.0f * face_mid_x - op_l[ks].x, op_l[ks].y, op_l[ks].z};
              const Vec3 nr = {-on_l[ks].x, on_l[ks].y, on_l[ks].z};
              // Guard against right-side bone intrusion strictly along `fn_r` (never collapses X symmetry!)
              if (iv >= 3) {
                Vec3 bp{}, bn{};
                if (sk_grid.snap_outer(pr, fn_r, 0.011f, 0.30f, bp, bn, 1) && bp.z >= z_floor_rim_sym - 0.003f) {
                  const float sd = dot(pr - bp, bn);
                  if (sd < 0.00090f) {
                    const float dz = std::min(0.0045f, (0.00090f - sd) / std::max(0.50f, dot(fn_r, bn)));
                    pr = pr + fn_r * dz;
                  }
                }
              }
              op_r[kd] = pr;
              on_r[kd] = nr;
              ot_r[kd] = ot_l[ks];
            }
          }

          orb_sup_rim[0] = op_l[static_cast<size_t>((kOrbSeg / 4) * kOrbRad + (kOrbRad - 2))];
          orb_inf_rim[0] = op_l[static_cast<size_t>(((3 * kOrbSeg) / 4) * kOrbRad + (kOrbRad - 2))];
          orb_med_rim[0] = op_l[static_cast<size_t>((kOrbSeg / 2) * kOrbRad + (kOrbRad - 2))];
          orb_sup_rim[1] = {2.0f * face_mid_x - orb_sup_rim[0].x, orb_sup_rim[0].y, orb_sup_rim[0].z};
          orb_inf_rim[1] = {2.0f * face_mid_x - orb_inf_rim[0].x, orb_inf_rim[0].y, orb_inf_rim[0].z};
          orb_med_rim[1] = {2.0f * face_mid_x - orb_med_rim[0].x, orb_med_rim[0].y, orb_med_rim[0].z};

          append_curved_sheet(hm, kOrbSeg, kOrbRad, op_l, on_l, ot_l, om_l, oj_l, 0.10f, nullptr, nullptr, true);
          record_sheet_state("OrbicularisOculi_L", "TA2:2063", "Musculus orbicularis oculi",
                             MuscleRegionMask::HeadNeck, false, 48.0f, 1.8f, 0.0f);
          append_curved_sheet(hm, kOrbSeg, kOrbRad, op_r, on_r, ot_r, om_l, oj_l, 0.10f, nullptr, nullptr, true);
          record_sheet_state("OrbicularisOculi_R", "TA2:2063", "Musculus orbicularis oculi",
                             MuscleRegionMask::HeadNeck, false, 48.0f, 1.8f, 0.0f);
        }

        // -----------------------------------------------------------------------------------------
        // LAYER 3 (Perioral Hub): Anatomical Two-Zone Dental-Arch-Conformal Orbicularis Oris!
        //   - Inner `Pars marginalis` (fr <= 0.34): delicate Cupid's-bow vermilion rim + central tubercle
        //   - Outer `Pars labialis` (fr > 0.34): flat thin muscular apron with concave philtrum & mentolabial fold
        //   - Tight dental-arch wrap (ZERO inflated rubber banana / duck-bill protrusion!)
        // -----------------------------------------------------------------------------------------
        Vec3 mouth_c{};
        std::array<Vec3, 2> modiolus{};
        auto eval_orbicularis_oris_pt = [&](float th, float fr) -> Vec3 {
          const float cth = std::cos(th), sth = std::sin(th);
          const float abs_s = std::fabs(sth);
          const float mid_gauss = std::exp(-cth * cth * 22.0f);
          const float peak_gauss = std::exp(-std::pow((std::fabs(cth) - 0.26f) / 0.16f, 2.0f));
          // Authentic anatomical Cupid's bow on upper vermilion border + subtle midline labial tubercle:
          const float cupids_bow = (sth > 0.0f)
              ? ((-0.0017f * mid_gauss + 0.0011f * peak_gauss) * sth * (1.0f - 0.65f * fr) * h_scale)
              : (0.0005f * mid_gauss * (-sth) * (1.0f - fr) * h_scale);
          // Slight natural upper-lip commissure curve (mouth corners settle gently without cartoon grin)
          const float rx = (0.0218f + 0.0112f * fr) * h_scale;
          const float ry_inner = (sth >= 0.0f) ? 0.0007f : 0.0008f;
          const float ry_outer = (sth >= 0.0f) ? 0.0148f : 0.0156f;
          const float ry = (ry_inner + ry_outer * fr) * h_scale * (0.22f + 0.78f * std::pow(abs_s, 0.85f));
          const float dx = cth * rx;
          const float dy = sth * ry + cupids_bow;
          const float u_arch = dx / std::max(0.010f, 0.032f * h_scale);

          // Pars marginalis subtle vermilion ridge (`fr ~ 0.18`), flattening smoothly onto bone in Pars labialis!
          const float marg_bump = 0.0016f * std::exp(-std::pow((fr - 0.18f) / 0.18f, 2.0f)) * std::pow(abs_s, 0.75f);
          // Class I natural profile: upper lip sits ~0.9 mm slightly ahead of lower lip
          const float upper_lead = (sth > 0.0f) ? (0.0009f * sth * (1.0f - 0.45f * fr)) : 0.0f;
          // Sculpted central philtral hollow flanked by delicate philtral columns on upper Pars labialis!
          const float phil_w = (sth > 0.0f) ? (std::clamp((fr - 0.30f) / 0.25f, 0.0f, 1.0f) * (1.0f - 0.35f * fr) * sth) : 0.0f;
          const float philtrum_z = (-0.0011f * mid_gauss + 0.00045f * peak_gauss) * phil_w;
          // Mentolabial hollow below lower vermilion border
          const float mento_z = (sth < 0.0f) ? (-0.0012f * std::exp(-std::pow((fr - 0.72f) / 0.24f, 2.0f)) * (-sth)) : 0.0f;

          const float wrap_z = (-0.0235f * (u_arch * u_arch) - 0.0034f * fr * (sth * sth) +
                                marg_bump + upper_lead + philtrum_z + mento_z) * h_scale;
          Vec3 q = mouth_c + Vec3{dx, dy, wrap_z};
          const Vec3 n_est = normalize({u_arch * 0.74f, dy * 3.2f, 1.0f});
          Vec3 bp{}, bn{};
          float lift_need = 0.0f;
          // Smooth dental-arch clearance over UpperDentition16 + LowerDentition16 + Maxilla/Mandible (ZERO teeth poke-through!)
          const float min_c = (fr > 0.60f) ? 0.0014f : 0.0022f;
          if (sk_grid.snap_outer(q, n_est, 0.015f, 0.12f, bp, bn, 0)) {
            lift_need = std::max(lift_need, min_c - dot(q - bp, bn));
          }
          const Vec3 qm = {2.0f * face_mid_x - q.x, q.y, q.z};
          const Vec3 nm = {-n_est.x, n_est.y, n_est.z};
          if (sk_grid.snap_outer(qm, nm, 0.015f, 0.12f, bp, bn, 0)) {
            lift_need = std::max(lift_need, min_c - dot(qm - bp, bn));
          }
          if (lift_need > 0.0f) q = q + n_est * lift_need;
          return q;
        };
        if (jaw) {
          const AnchorPoint u_lip = resolve_bone_anchor(hd, 0.50f, 0.15f, 0.95f, {0.0f, -0.04f, 1.0f}, -1.8f);
          const AnchorPoint l_lip = resolve_bone_anchor(jaw, 0.50f, 0.66f, 0.95f, {0.0f, 0.04f, 1.0f}, -1.8f);
          mouth_c = {face_mid_x, 0.46f * u_lip.pos.y + 0.54f * l_lip.pos.y - 0.0012f,
                     std::max(u_lip.pos.z, l_lip.pos.z) + 0.0034f};

          constexpr int kSeg = 49, kRad = 13;
          std::vector<Vec3> lp(kSeg * kRad), ln(kSeg * kRad);
          std::vector<float> lt(kSeg * kRad);
          std::vector<uint8_t> lm(kSeg * kRad, 51u), lj(kSeg * kRad, j_cr), lj_b(kSeg * kRad, j_jaw);
          std::vector<float> lw_a(kSeg * kRad, 0.5f);
          for (int iu = 0; iu < kSeg; ++iu) {
            const float th = (iu == kSeg - 1) ? 0.0f : (2.0f * kPi * static_cast<float>(iu) / static_cast<float>(kSeg - 1));
            const float cth = std::cos(th), sth = std::sin(th);
            for (int iv = 0; iv < kRad; ++iv) {
              const float fr = static_cast<float>(iv) / static_cast<float>(kRad - 1);
              const size_t k = static_cast<size_t>(iu * kRad + iv);
              lp[k] = eval_orbicularis_oris_pt(th, fr);
              ln[k] = normalize({cth * 0.72f, sth * 0.18f, 0.96f});
              // Realistic flat thin sheet thickness (`0.08..1.08 mm`), feathering razor-flush at outer border (`fr -> 1`)!
              const float marg_t = std::exp(-std::pow((fr - 0.20f) / 0.24f, 2.0f));
              const float outer_feather = std::pow(std::max(0.0f, 1.0f - fr), 0.65f);
              const float inner_feather = 0.30f + 0.70f * std::pow(std::min(1.0f, fr / 0.15f), 0.60f);
              lt[k] = (0.00009f + 0.00086f * outer_feather * inner_feather * (0.35f + 0.65f * marg_t) *
                       (0.32f + 0.68f * std::fabs(sth))) * global_rad_scale;
              lw_a[k] = std::clamp(0.5f + 0.5f * sth, 0.0f, 1.0f);
            }
          }
          // Periodic circumferential + radial fairing eliminates dental-ridge wrinkles while keeping exact seam closure!
          for (int pass = 0; pass < 3; ++pass) {
            std::vector<Vec3> nxt = lp;
            for (int iu = 0; iu < kSeg - 1; ++iu) {
              const int iu_p = (iu + kSeg - 2) % (kSeg - 1);
              const int iu_n = (iu + 1) % (kSeg - 1);
              for (int iv = 0; iv < kRad; ++iv) {
                const size_t k = static_cast<size_t>(iu * kRad + iv);
                Vec3 sum = lp[k] * 4.0f + lp[static_cast<size_t>(iu_p * kRad + iv)] +
                           lp[static_cast<size_t>(iu_n * kRad + iv)];
                float w = 6.0f;
                if (iv > 0)        { sum = sum + lp[static_cast<size_t>(iu * kRad + iv - 1)]; w += 1.0f; }
                if (iv + 1 < kRad) { sum = sum + lp[static_cast<size_t>(iu * kRad + iv + 1)]; w += 1.0f; }
                nxt[k] = sum * (1.0f / w);
              }
            }
            for (int iv = 0; iv < kRad; ++iv) nxt[static_cast<size_t>((kSeg - 1) * kRad + iv)] = nxt[static_cast<size_t>(iv)];
            lp = std::move(nxt);
          }
          // Re-verify post-smooth dental-crown clearance symmetrically so ZERO tooth cusp ever pokes through!
          for (int iu = 0; iu < kSeg - 1; ++iu) {
            for (int iv = 0; iv < kRad; ++iv) {
              const size_t k = static_cast<size_t>(iu * kRad + iv);
              const float fr = static_cast<float>(iv) / static_cast<float>(kRad - 1);
              const float min_c = (fr > 0.60f) ? 0.0013f : 0.0020f;
              Vec3 bp{}, bn{};
              float lift_need = 0.0f;
              if (sk_grid.snap_outer(lp[k], ln[k], 0.014f, 0.12f, bp, bn, 0)) {
                lift_need = std::max(lift_need, min_c - dot(lp[k] - bp, bn));
              }
              const Vec3 qm = {2.0f * face_mid_x - lp[k].x, lp[k].y, lp[k].z};
              const Vec3 nm = {-ln[k].x, ln[k].y, ln[k].z};
              if (sk_grid.snap_outer(qm, nm, 0.014f, 0.12f, bp, bn, 0)) {
                lift_need = std::max(lift_need, min_c - dot(qm - bp, bn));
              }
              if (lift_need > 0.0f) lp[k] = lp[k] + ln[k] * lift_need;
            }
          }
          for (int iv = 0; iv < kRad; ++iv) lp[static_cast<size_t>((kSeg - 1) * kRad + iv)] = lp[static_cast<size_t>(iv)];
          modiolus[0] = lp[static_cast<size_t>(0 * kRad + (kRad - 2))];
          modiolus[1] = lp[static_cast<size_t>(((kSeg - 1) / 2) * kRad + (kRad - 2))];

          append_curved_sheet(hm, kSeg, kRad, lp, ln, lt, lm, lj, 0.10f, &lj_b, &lw_a, true);
          record_sheet_state("OrbicularisOris", "TA2:2084", "Musculus orbicularis oris",
                             MuscleRegionMask::HeadNeck, false, 68.0f, 2.0f, 0.0f);
        }

        auto lip_insert_pt = [&](float s, float deg_from_commissure) -> Vec3 {
          const float rad = deg_from_commissure * kDeg2Rad;
          const float th = (s > 0.0f) ? rad : (kPi - rad);
          return eval_orbicularis_oris_pt(th, 0.80f);
        };

        // Midline Procerus: symmetric broad pyramidal nasal-glabellar sheet dead on `face_mid_x`
        {
          const AnchorPoint pr_o = resolve_bone_anchor(hd, 0.50f, 0.36f, 0.975f, {0.0f, 0.12f, 0.99f}, 0.0f);
          if (pr_o.valid) {
            const Vec3 pr_orig{face_mid_x, pr_o.pos.y, pr_o.pos.z};
            const Vec3 pr_ins{face_mid_x, frontalis_brow_pts[2].y + 0.0020f, frontalis_brow_pts[2].z};
            emit_conformal_facial("Procerus", "TA2:2068", "Musculus procerus",
                                  pr_orig, pr_ins, {0.0f, 0.12f, 0.99f},
                                  0.0110f * h_scale, 0.0138f * h_scale, 0.0175f * h_scale,
                                  0.00058f * global_rad_scale, 0.52f, 0.94f, 1, true, false, j_cr, j_cr, 0.55f);
          }
        }

        // Pre-sample ALL paired craniofacial bony origins symmetrically around `face_mid_x`!
        // Completely eliminates L/R CT ethmoid/maxilla asymmetry (e.g. high-shooting left LLSAN!).
        const auto cor_lr   = jaw ? sym_face_anchor(jaw, 0.40f, 0.76f, 0.44f, 1.00f,  0.10f, 0.10f) : std::array<Vec3, 2>{};
        const auto buc_u_lr = sym_face_anchor(hd,  0.33f, 0.18f, 0.62f, 0.85f, -0.10f, 0.50f);
        const auto buc_l_lr = jaw ? sym_face_anchor(jaw, 0.34f, 0.44f, 0.60f, 0.88f,  0.05f, 0.46f) : std::array<Vec3, 2>{};
        const auto lao_lr   = sym_face_anchor(hd,  0.20f, 0.24f, 0.87f, 0.35f, -0.08f, 0.93f);
        const auto mn_o_lr  = jaw ? sym_face_anchor(jaw, 0.075f, 0.44f, 0.94f, 0.14f,  0.05f, 0.99f) : std::array<Vec3, 2>{};
        const auto mn_i_lr  = jaw ? sym_face_anchor(jaw, 0.058f, 0.12f, 0.95f, 0.10f, -0.25f, 0.96f) : std::array<Vec3, 2>{};
        const auto cs_o_lr  = sym_face_anchor(hd,  0.055f, 0.46f, 0.96f, 0.12f,  0.10f, 0.99f);
        const auto ns_o_lr  = sym_face_anchor(hd,  0.105f, 0.34f, 0.945f, 0.48f,  0.08f, 0.87f);
        // LLSAN strictly anchored at medial frontal process of maxilla (below medial canthus — NEVER above orbit!)
        const auto ll_o_raw = sym_face_anchor(hd,  0.095f, 0.385f, 0.955f, 0.22f, 0.06f, 0.97f);
        const float ll_y_cap = std::min(ll_o_raw[0].y, orb_med_rim[0].y - 0.0020f * h_scale);
        const std::array<Vec3, 2> ll_o_lr = {
            Vec3{ll_o_raw[0].x, ll_y_cap, ll_o_raw[0].z},
            Vec3{ll_o_raw[1].x, ll_y_cap, ll_o_raw[1].z},
        };
        const auto lls_o_lr = sym_face_anchor(hd,  0.215f, 0.32f, 0.91f, 0.32f, -0.04f, 0.94f);
        const auto zmn_o_lr = sym_face_anchor(hd,  0.315f, 0.31f, 0.85f, 0.52f, -0.04f, 0.85f);
        const auto zmj_o_lr = sym_face_anchor(hd,  0.385f, 0.30f, 0.78f, 0.64f, -0.02f, 0.76f);
        const auto dli_o_lr = jaw ? sym_face_anchor(jaw, 0.195f, 0.16f, 0.87f, 0.36f, -0.10f, 0.92f) : std::array<Vec3, 2>{};
        const auto dao_o_lr = jaw ? sym_face_anchor(jaw, 0.275f, 0.14f, 0.79f, 0.48f, -0.14f, 0.86f) : std::array<Vec3, 2>{};
        const auto au_o_lr  = sym_face_anchor(hd,  0.45f, 0.56f, 0.48f, 0.94f,  0.28f, -0.02f);
        const auto au_i_lr  = sym_face_anchor(hd,  0.46f, 0.44f, 0.46f, 0.98f,  0.05f, -0.04f);

        // -----------------------------------------------------------------------------------------
        // BILATERAL 4-LAYER CONFORMAL FACIAL MIMETIC & MASTICATORY ARCHITECTURE
        // -----------------------------------------------------------------------------------------
        for (int si = 0; si < 2; ++si) {
          const float s = (si == 0) ? 1.0f : -1.0f;
          const char* suf = (si == 0) ? "_L" : "_R";
          const Vec3 mod = modiolus[static_cast<size_t>(si)];

          if (jaw) {
            // 1. Broad skull-conformal Temporalis fan (symmetrized temporal line -> coronoid)
            constexpr int kU = 13, kV = 12;
            std::vector<Vec3> tp(kU * kV), tn(kU * kV);
            std::vector<float> tt(kU * kV);
            std::vector<uint8_t> tm(kU * kV), tj(kU * kV, j_cr), tjb(kU * kV, j_jaw);
            std::vector<float> twa(kU * kV, 1.0f);
            const Vec3 cor_p = cor_lr[static_cast<size_t>(si)];
            for (int iu = 0; iu < kU; ++iu) {
              const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
              for (int iv = 0; iv < kV; ++iv) {
                const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
                const float uz_top = 0.66f - 0.38f * fv;
                const float uy_top = 0.56f + 0.20f * std::sin(kPi * fv);
                const auto rim_lr = sym_face_anchor(hd, 0.46f, uy_top, uz_top, 0.90f, 0.36f, 0.14f - 0.30f * fv);
                const Vec3 p_raw = lerp3(rim_lr[static_cast<size_t>(si)], cor_p, fu);
                const Vec3 out_n = normalize({s * 0.96f, 0.22f * (1.0f - fu), 0.12f * (0.5f - fv)});
                Vec3 bp{}, bn{};
                const size_t k = static_cast<size_t>(iu * kV + iv);
                if (fu < 0.72f && sk_grid.snap_outer(p_raw, out_n, 0.018f, 0.20f, bp, bn, 1)) {
                  const float blend = std::clamp((fu - 0.48f) / 0.24f, 0.0f, 1.0f);
                  tp[k] = lerp3(bp + bn * 0.00055f, p_raw, blend);
                  tn[k] = normalize(lerp3(bn, out_n, blend));
                } else {
                  tp[k] = p_raw;
                  tn[k] = out_n;
                }
                const float fan_env = std::sin(kPi * fu) * (0.45f + 0.55f * std::sin(kPi * fv));
                tt[k] = (0.0013f + 0.0046f * fan_env) * global_rad_scale;
                const float tw = std::max(std::clamp((fu - 0.68f) / 0.26f, 0.0f, 1.0f),
                                          0.35f * std::clamp((0.12f - fu) / 0.12f, 0.0f, 1.0f));
                tm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 46.0f)));
                const float jt = std::clamp((fu - 0.65f) / 0.30f, 0.0f, 1.0f);
                twa[k] = 1.0f - (jt * jt * (3.0f - 2.0f * jt));
              }
            }
            smooth_grid(tp, kU, kV, 2, true, false);
            append_curved_sheet(hm, kU, kV, tp, tn, tt, tm, tj, 0.16f, &tjb, &twa);
            record_sheet_state(std::string("Temporalis") + suf, "TA2:2106", "Musculus temporalis",
                               MuscleRegionMask::HeadNeck, false, 78.0f, 11.4f, 14.0f);

            // 2. Sculpted Two-Layer Quadrilateral Masseter (symmetrized zygomatic arch -> mandibular ramus & angle)
            constexpr int kMU = 10, kMV = 9;
            std::vector<Vec3> mp(kMU * kMV), mn(kMU * kMV);
            std::vector<float> mt(kMU * kMV);
            std::vector<uint8_t> mm(kMU * kMV), mj(kMU * kMV, j_cr), mjb(kMU * kMV, j_jaw);
            std::vector<float> mwa(kMU * kMV, 0.0f);
            for (int iu = 0; iu < kMU; ++iu) {
              const float fu = static_cast<float>(iu) / static_cast<float>(kMU - 1);
              for (int iv = 0; iv < kMV; ++iv) {
                const float fv = static_cast<float>(iv) / static_cast<float>(kMV - 1);
                const auto zt_lr = sym_face_anchor(hd,  0.45f, 0.25f, 0.63f - 0.20f * fv, 1.0f, -0.22f, 0.18f);
                const auto jb_lr = sym_face_anchor(jaw, 0.47f, 0.14f + 0.15f * fv, 0.47f - 0.26f * fv, 1.0f, -0.10f, 0.10f);
                const size_t k = static_cast<size_t>(iu * kMV + iv);
                mp[k] = lerp3(zt_lr[static_cast<size_t>(si)], jb_lr[static_cast<size_t>(si)], fu);
                mn[k] = normalize({s * 0.94f, -0.05f, 0.28f * (1.0f - fv)});
                const float round_m = std::sin(kPi * fu) * (0.50f + 0.50f * std::sin(kPi * fv));
                mt[k] = (0.0015f + 0.0068f * round_m) * global_rad_scale;
                const float tw = std::max(0.70f * std::clamp((0.12f - fu) / 0.12f, 0.0f, 1.0f),
                                          0.75f * std::clamp((fu - 0.86f) / 0.14f, 0.0f, 1.0f));
                mm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 42.0f)));
                const float jt = std::clamp((fu - 0.18f) / 0.42f, 0.0f, 1.0f);
                mwa[k] = 1.0f - (jt * jt * (3.0f - 2.0f * jt));
              }
            }
            smooth_grid(mp, kMU, kMV, 1, true, false);
            const Vec3 masseter_ant_mid = mp[static_cast<size_t>((kMU / 2) * kMV + 0)] +
                                          mn[static_cast<size_t>((kMU / 2) * kMV + 0)] * (0.0038f * global_rad_scale);
            append_curved_sheet(hm, kMU, kMV, mp, mn, mt, mm, mj, 0.22f, &mjb, &mwa);
            record_sheet_state(std::string("Masseter") + suf, "TA2:2103", "Musculus masseter",
                               MuscleRegionMask::HeadNeck, false, 58.0f, 12.2f, 16.0f);

            // 3. Buccinator (deep cheek wall: symmetric alveolar margins -> directly INTO Modiolus)
            {
              constexpr int kBU = 11, kBV = 7;
              std::vector<Vec3> bp(kBU * kBV), bn(kBU * kBV);
              std::vector<float> bt(kBU * kBV);
              std::vector<uint8_t> bm(kBU * kBV, 52u), bj(kBU * kBV, j_cr), bjb(kBU * kBV, j_jaw);
              std::vector<float> bwa(kBU * kBV, 0.5f);
              const Vec3 p_post_top = buc_u_lr[static_cast<size_t>(si)];
              const Vec3 p_post_bot = buc_l_lr[static_cast<size_t>(si)];
              for (int iu = 0; iu < kBU; ++iu) {
                const float fu = static_cast<float>(iu) / static_cast<float>(kBU - 1);
                for (int iv = 0; iv < kBV; ++iv) {
                  const float fv = static_cast<float>(iv) / static_cast<float>(kBV - 1);
                  const Vec3 o_v = lerp3(p_post_bot, p_post_top, fv);
                  const Vec3 i_v = mod + Vec3{-s * 0.0015f, (fv - 0.5f) * 0.0115f * h_scale, -0.0012f};
                  Vec3 q = lerp3(o_v, i_v, fu);
                  q.x += s * 0.0034f * std::sin(kPi * fu) * h_scale;
                  const Vec3 n_est = normalize({s * (0.88f - 0.25f * fu), (fv - 0.5f) * 0.18f, 0.45f + 0.30f * fu});
                  Vec3 sbp{}, sbn{};
                  if (iu > 0 && sk_grid.snap_outer(q, n_est, 0.012f, 0.15f, sbp, sbn, 0)) {
                    const float sd = dot(q - sbp, sbn);
                    if (sd < 0.00055f) q = q + sbn * (0.00055f - sd);
                  }
                  const size_t k = static_cast<size_t>(iu * kBV + iv);
                  bp[k] = q;
                  bn[k] = n_est;
                  bt[k] = (0.0010f + 0.0014f * std::sin(kPi * fu)) * global_rad_scale;
                  bwa[k] = fv;
                }
              }
              append_curved_sheet(hm, kBU, kBV, bp, bn, bt, bm, bj, 0.16f, &bjb, &bwa);
              record_sheet_state(std::string("Buccinator") + suf, "TA2:2089", "Musculus buccinator",
                                 MuscleRegionMask::HeadNeck, false, 44.0f, 1.8f, 0.0f);
            }

            // 4. Levator Anguli Oris (deep canine fossa -> Modiolus)
            emit_conformal_facial(std::string("LevatorAnguliOris") + suf, "TA2:2082", "Musculus levator anguli oris",
                                  lao_lr[static_cast<size_t>(si)], mod - Vec3{0.0f, 0.0f, 0.0008f}, {s * 0.40f, 0.0f, 0.92f},
                                  0.0100f * h_scale, 0.0092f * h_scale, 0.0068f * h_scale,
                                  0.00095f * global_rad_scale, 0.55f, 0.80f, 1, true, false, j_cr, j_jaw, 0.65f);

            // 5. Mentalis (broad twin chin pads seamlessly carpeting mental symphysis!)
            emit_conformal_facial(std::string("Mentalis") + suf, "TA2:2088", "Musculus mentalis",
                                  mn_o_lr[static_cast<size_t>(si)], mn_i_lr[static_cast<size_t>(si)], {s * 0.14f, -0.10f, 0.98f},
                                  0.0128f * h_scale, 0.0155f * h_scale, 0.0138f * h_scale,
                                  0.00105f * global_rad_scale, 0.60f, 0.95f, 2, true, true, j_jaw, j_jaw, 0.70f);

            // 6. Corrugator Supercilii (sleek tapered oblique brow arch blending smoothly into brow)
            emit_conformal_facial(std::string("CorrugatorSupercilii") + suf, "TA2:2066", "Musculus corrugator supercilii",
                                  cs_o_lr[static_cast<size_t>(si)], orb_sup_rim[static_cast<size_t>(si)], {s * 0.24f, 0.14f, 0.96f},
                                  0.0078f * h_scale, 0.0076f * h_scale, 0.0040f * h_scale,
                                  0.00062f * global_rad_scale, 0.45f, 0.94f, 1, true, false, j_cr, j_cr, 0.45f);

            // 7. Nasalis (delicate Pars transversa across upper-lateral nasal bridge + Pars alaris hugging nostril crease!)
            if (length(nasal_tip_pt - nasal_bridge_pt) > 0.005f) {
              const Vec3 ns_dorsum = lerp3(nasal_bridge_pt, nasal_tip_pt, 0.26f) + Vec3{0.0f, 0.0008f, 0.0011f};
              const Vec3 ns_orig_s = ns_o_lr[static_cast<size_t>(si)];
              emit_conformal_facial(std::string("Nasalis") + suf, "TA2:2069", "Musculus nasalis (pars transversa)",
                                    ns_orig_s, ns_dorsum, {s * 0.48f, 0.16f, 0.86f},
                                    0.0052f * h_scale, 0.0058f * h_scale, 0.0048f * h_scale,
                                    0.00042f * global_rad_scale, 0.92f, 0.92f, 1, true, false, j_cr, j_cr, 0.45f);
              emit_conformal_facial(std::string("NasalisAlaris") + suf, "TA2:2070", "Musculus nasalis (pars alaris)",
                                    ns_orig_s + Vec3{0.0f, -0.0055f * h_scale, 0.0010f * h_scale},
                                    nasal_ala_pt[static_cast<size_t>(si)] + Vec3{s * 0.0008f, -0.0012f * h_scale, 0.0008f},
                                    {s * 0.72f, -0.08f, 0.68f},
                                    0.0044f * h_scale, 0.0048f * h_scale, 0.0038f * h_scale,
                                    0.00038f * global_rad_scale, 0.85f, 0.90f, 1, true, false, j_cr, j_cr, 0.22f);
              emit_conformal_facial(std::string("DepressorSeptiNasi") + suf, "TA2:2072", "Musculus depressor septi nasi",
                                    lip_insert_pt(s, 78.0f), nasal_base_pt + Vec3{s * 0.0028f * h_scale, 0.0006f, 0.0008f},
                                    {s * 0.22f, -0.05f, 0.97f},
                                    0.0068f * h_scale, 0.0068f * h_scale, 0.0052f * h_scale,
                                    0.00055f * global_rad_scale, 0.68f, 0.88f, 1, false, true, j_cr, j_cr, 0.28f);
            }

            // --- LAYER 2 (Broad Overlapping Midface Sheets: Netter/Freilinger continuous symmetrical drape!) ---
            // 8. LLSAN (strictly mirrored below medial canthus -> upper lip & alar base!)
            emit_conformal_facial(std::string("LevatorLabiiSupAlaequeNasi") + suf, "TA2:2080", "Musculus levator labii superioris alaeque nasi",
                                  ll_o_lr[static_cast<size_t>(si)], lip_insert_pt(s, 68.0f), {s * 0.26f, 0.04f, 0.96f},
                                  0.0098f * h_scale, 0.0118f * h_scale, 0.0122f * h_scale,
                                  0.00078f * global_rad_scale, 0.78f, 0.90f, 1, true, false, j_cr, j_cr, 0.55f);

            // 9. Levator Labii Superioris (broad flat infraorbital drape seamlessly meeting LLSAN & ZygMinor!)
            emit_conformal_facial(std::string("LevatorLabiiSuperioris") + suf, "TA2:2079", "Musculus levator labii superioris",
                                  lls_o_lr[static_cast<size_t>(si)], lip_insert_pt(s, 48.0f), {s * 0.34f, 0.02f, 0.94f},
                                  0.0225f * h_scale, 0.0205f * h_scale, 0.0175f * h_scale,
                                  0.00085f * global_rad_scale, 0.88f, 0.88f, 1, true, false, j_cr, j_cr, 0.85f);

            // 10. Zygomaticus Minor (flat malar ribbon -> upper lip lateral to LLS!)
            emit_conformal_facial(std::string("ZygomaticusMinor") + suf, "TA2:2083", "Musculus zygomaticus minor",
                                  zmn_o_lr[static_cast<size_t>(si)], lip_insert_pt(s, 26.0f), {s * 0.48f, 0.02f, 0.88f},
                                  0.0102f * h_scale, 0.0098f * h_scale, 0.0090f * h_scale,
                                  0.00080f * global_rad_scale, 0.98f, 0.72f, 1, true, false, j_cr, j_cr, 0.55f);

            // 11. Zygomaticus Major (graceful flat malar ribbon -> Modiolus!)
            emit_conformal_facial(std::string("ZygomaticusMajor") + suf, "TA2:2081", "Musculus zygomaticus major",
                                  zmj_o_lr[static_cast<size_t>(si)], mod + Vec3{0.0f, 0.0004f, 0.0005f}, {s * 0.56f, 0.03f, 0.83f},
                                  0.0115f * h_scale, 0.0118f * h_scale, 0.0088f * h_scale,
                                  0.00090f * global_rad_scale, 1.08f, 0.50f, 1, true, false, j_cr, j_jaw, 1.15f);

            // 12. Depressor Labii Inferioris (broad flat lower-lip apron seamlessly overlapping Mentalis!)
            emit_conformal_facial(std::string("DepressorLabiiInferioris") + suf, "TA2:2087", "Musculus depressor labii inferioris",
                                  dli_o_lr[static_cast<size_t>(si)], lip_insert_pt(s, -56.0f), {s * 0.30f, -0.06f, 0.95f},
                                  0.0225f * h_scale, 0.0210f * h_scale, 0.0185f * h_scale,
                                  0.00082f * global_rad_scale, 0.82f, 0.92f, 2, true, false, j_jaw, j_jaw, 0.80f);

            // 13. Risorius (delicate thin fan hugging Buccinator from anterior Masseter -> Modiolus!)
            emit_conformal_facial(std::string("Risorius") + suf, "TA2:2085", "Musculus risorius",
                                  masseter_ant_mid, mod + Vec3{s * 0.0003f, -0.0003f, 0.0007f}, {s * 0.78f, 0.0f, 0.62f},
                                  0.0155f * h_scale, 0.0115f * h_scale, 0.0072f * h_scale,
                                  0.00062f * global_rad_scale, 1.05f, 0.38f, 0, false, false, j_jaw, j_jaw, 0.45f);

            // --- LAYER 1 (Superficial Lower Face): Broad triangular Depressor Anguli Oris -> Modiolus! ---
            emit_conformal_facial(std::string("DepressorAnguliOris") + suf, "TA2:2086", "Musculus depressor anguli oris",
                                  dao_o_lr[static_cast<size_t>(si)], mod + Vec3{0.0f, -0.0006f, 0.0010f}, {s * 0.46f, -0.05f, 0.88f},
                                  0.0260f * h_scale, 0.0170f * h_scale, 0.0088f * h_scale,
                                  0.00085f * global_rad_scale, 1.22f, 0.82f, 2, true, false, j_jaw, j_jaw, 0.95f);
          }

          // Auricularis Superior (symmetric flush temporal fan above ear)
          emit_conformal_facial(std::string("AuricularisSuperior") + suf, "TA2:2061", "Musculus auricularis superior",
                                au_o_lr[static_cast<size_t>(si)], au_i_lr[static_cast<size_t>(si)], {s * 0.96f, 0.16f, -0.03f},
                                0.016f * h_scale, 0.011f * h_scale, 0.005f * h_scale,
                                0.00068f * global_rad_scale, 0.55f, 0.96f, 1, true, true, j_cr, j_cr, 0.35f);
        }
      }
    }

    // COMPLEMENT 2 (TrunkCore): Organically Rounded Broad Fan Latissimus Dorsi + Seamless Diamond
    // Thoracolumbar Fascia + Sculpted 6-Pack Rectus Abdominis & Pyramidalis!
    if (has_muscle_region(opts.regions, MuscleRegionMask::TrunkCore)) {
      auto& tm = rmeshes[1];
      const BoneIndex* st = get_b("Sternum");
      const BoneIndex* t7 = get_b("T7");
      const BoneIndex* t10 = get_b("T10");
      const BoneIndex* l3 = get_b("L3");
      const BoneIndex* sac = get_b("Sacrum");
      const BoneIndex* pl_l = get_b("Pelvis_L");
      const BoneIndex* pl_r = get_b("Pelvis_R");
      const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
      const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
      const uint8_t j_pv = static_cast<uint8_t>(RigJointId::PelvisRoot);

      // Sample live posterior Z envelope of deep BP3D back muscles (Erector spinae, Serratus posterior inferior)
      // EXCLUDING ascending Trapezius (which sits SUPERFICIAL to upper Latissimus at T6..T11!)
      const size_t bp3d_trunk_nv = tm.positions.size() / 3u;
      auto sample_back_env_z = [&](float qx, float qy, float fallback_z) -> float {
        float min_z = fallback_z;
        for (size_t i = 0; i < bp3d_trunk_nv; ++i) {
          const float px = tm.positions[i * 3u + 0u];
          const float py = tm.positions[i * 3u + 1u];
          const float pz = tm.positions[i * 3u + 2u];
          if (pz < -0.045f && std::fabs(px - qx) < 0.024f && std::fabs(py - qy) < 0.024f) {
            // Only push behind deep paraspinal erectors (not behind superficial ascending trapezius at upper back!)
            if (py < 1.24f * h_scale || std::fabs(px) > 0.068f * h_scale) {
              min_z = std::min(min_z, pz);
            }
          }
        }
        return min_z;
      };

      // 2a. Silky-Smooth Diamond Thoracolumbar Aponeurosis draped flush over lumbar Erector Spinae (T11..Sacrum)
      if (opts.include_fasciae && t10 && sac && pl_l && pl_r) {
        constexpr int kU = 18, kV = 14;
        std::vector<Vec3> fp(kU * kV), fn(kU * kV);
        std::vector<float> ft(kU * kV, 0.0014f);
        // Pearly-ivory aponeurotic tendon tone (96u) matches medial LatissimusDorsi aponeurosis seamlessly!
        std::vector<uint8_t> fm(kU * kV, 96u);
        std::vector<uint8_t> fj(kU * kV, j_lu), fjb(kU * kV, j_lu);
        std::vector<float> fwa(kU * kV, 1.0f);
        const AnchorPoint top_c = resolve_bone_anchor(t10, 0.50f, 0.15f, 0.08f, {0.0f, 0.0f, -1.0f}, -1.5f);
        const AnchorPoint bot_c = resolve_bone_anchor(sac, 0.50f, 0.25f, 0.08f, {0.0f, 0.0f, -1.0f}, -1.5f);
        const AnchorPoint ic_l = resolve_bone_anchor(pl_l, 0.45f, 0.88f, 0.22f, {0.30f, 0.15f, -0.92f}, -1.5f);
        const AnchorPoint ic_r = resolve_bone_anchor(pl_r, 0.45f, 0.88f, 0.22f, {-0.30f, 0.15f, -0.92f}, -1.5f);
        for (int iu = 0; iu < kU; ++iu) {
          const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0=T11 .. 1=Sacrum
          const Vec3 mid_p = lerp3(top_c.pos, bot_c.pos, fu);
          const float half_w = (0.006f + 0.044f * std::pow(sin_pi01(std::pow(fu, 0.88f)), 1.15f)) * h_scale;
          for (int iv = 0; iv < kV; ++iv) {
            const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
            const float lat = (fv - 0.5f) * 2.0f;
            const Vec3 ic_side = (lat >= 0.0f) ? ic_l.pos : ic_r.pos;
            Vec3 p = {mid_p.x + lat * half_w, mid_p.y, mid_p.z + 0.020f * (lat * lat)};
            if (fu > 0.55f && std::fabs(lat) > 0.42f) {
              p = lerp3(p, ic_side, 0.28f * ((fu - 0.55f) / 0.45f) * std::sin(kPi * fv));
            }
            const float env_z = sample_back_env_z(p.x, p.y, p.z);
            p.z = std::min(p.z, env_z - 0.0014f);
            const size_t k = static_cast<size_t>(iu * kV + iv);
            fp[k] = p;
            fn[k] = normalize({lat * 0.28f, 0.0f, -0.96f});
            if (fu < 0.40f) {
              fj[k] = j_th; fjb[k] = j_lu; fwa[k] = std::clamp((0.40f - fu) / 0.40f, 0.0f, 1.0f);
            } else {
              fj[k] = j_lu; fjb[k] = j_pv; fwa[k] = std::clamp((1.0f - fu) / 0.60f, 0.0f, 1.0f);
            }
          }
        }
        for (int pass = 0; pass < 2; ++pass) {
          for (int iu = 1; iu + 1 < kU; ++iu) {
            for (int iv = 1; iv + 1 < kV; ++iv) {
              const size_t k = static_cast<size_t>(iu * kV + iv);
              fp[k].z = 0.50f * fp[k].z + 0.125f * (fp[(iu-1)*kV + iv].z + fp[(iu+1)*kV + iv].z +
                                                    fp[iu*kV + (iv-1)].z + fp[iu*kV + (iv+1)].z);
            }
          }
        }
        append_curved_sheet(tm, kU, kV, fp, fn, ft, fm, fj, 0.18f, &fjb, &fwa);
        record_sheet_state("ThoracolumbarFascia", "TA2:2391", "Fascia thoracolumbalis",
                           MuscleRegionMask::TrunkCore, true, 240.0f, 8.0f, 0.0f);
      }

      // 2a2. Upper-Back Trapezius Speculum Rhomboideum Aponeurosis & Nuchal Raphe (C2..T8 midline):
      // Bridges BP3D's transverse/ascending Trapezius diamond recess seamlessly and covers C2/C3 bifid spinous tips!
      const BoneIndex* c2 = get_b("C2");
      const BoneIndex* c7 = get_b("C7");
      const BoneIndex* t8_sp = get_b("T8");
      if (opts.include_fasciae && c7 && (t8_sp || t7)) {
        constexpr int kTU = 22, kTV = 13;
        std::vector<Vec3> sp(kTU * kTV), sn(kTU * kTV);
        std::vector<float> st_a(kTU * kTV, 0.0010f);
        std::vector<uint8_t> sm(kTU * kTV, 95u), sj(kTU * kTV, j_th), sjb(kTU * kTV, j_th);
        std::vector<float> swa(kTU * kTV, 1.0f);
        const uint8_t j_nk = static_cast<uint8_t>(RigJointId::Cervical);
        const AnchorPoint p_top = resolve_bone_anchor(c2 ? c2 : c7, 0.50f, 0.72f, 0.08f, {0.0f, 0.0f, -1.0f}, -0.8f);
        const AnchorPoint p_c7  = resolve_bone_anchor(c7, 0.50f, 0.50f, 0.06f, {0.0f, 0.0f, -1.0f}, -3.2f);
        const AnchorPoint p_bot = resolve_bone_anchor(t8_sp ? t8_sp : t7, 0.50f, 0.15f, 0.06f, {0.0f, 0.0f, -1.0f}, -0.9f);
        for (int iu = 0; iu < kTU; ++iu) {
          const float fu = static_cast<float>(iu) / static_cast<float>(kTU - 1);  // 0=C2 nuchal .. 0.36=C7 .. 1.0=T8
          const Vec3 mid_p = (fu < 0.36f) ? lerp3(p_top.pos, p_c7.pos, fu / 0.36f)
                                          : lerp3(p_c7.pos, p_bot.pos, (fu - 0.36f) / 0.64f);
          // Slim anatomical nuchal raphe over C2..C6 flaring modestly into speculum rhomboideum across C7..T6!
          const float diam = std::exp(-std::pow((fu - 0.56f) / 0.25f, 2.0f));
          const float end_pin = sin_pi01(fu);
          const float half_w = (0.0045f + 0.026f * diam) * (0.35f + 0.65f * std::pow(end_pin, 0.35f)) * h_scale;
          for (int iv = 0; iv < kTV; ++iv) {
            const float fv = static_cast<float>(iv) / static_cast<float>(kTV - 1);
            const float lat = (fv - 0.5f) * 2.0f;
            Vec3 q = {mid_p.x + lat * half_w, mid_p.y, mid_p.z + 0.008f * (lat * lat) * end_pin * h_scale};
            if (iu > 0 && iu + 1 < kTU) {
              float min_z = q.z;
              for (size_t i = 0; i < bp3d_trunk_nv; ++i) {
                const float px = tm.positions[i * 3u + 0u];
                const float py = tm.positions[i * 3u + 1u];
                const float pz = tm.positions[i * 3u + 2u];
                if (pz < -0.055f && std::fabs(px - q.x) < 0.026f && std::fabs(py - q.y) < 0.026f) {
                  min_z = std::min(min_z, pz);
                }
              }
              const float t5_boost = std::exp(-std::pow((fu - 0.72f) / 0.14f, 2.0f));
              const float z_tgt = std::min(q.z, min_z - (0.0012f + 0.0022f * t5_boost) * (1.0f - 0.45f * lat * lat));
              q.z = std::lerp(q.z, z_tgt, std::pow(end_pin, 0.40f));
            }
            const size_t k = static_cast<size_t>(iu * kTV + iv);
            sp[k] = q;
            sn[k] = normalize({lat * 0.24f, 0.0f, -0.97f});
            st_a[k] = (0.00060f + 0.00065f * std::sin(kPi * fv) * (0.45f + 0.55f * diam)) * h_scale;
            // Realistic slender pearly central speculum feathering smoothly into crimson Trapezius muscle!
            const float red_edge = std::clamp((std::fabs(lat) - 0.34f) / 0.44f, 0.0f, 1.0f);
            const float low_red = std::clamp((fu - 0.62f) / 0.24f, 0.0f, 1.0f);
            const float w_red = std::max(red_edge, low_red * 0.92f);
            sm[k] = static_cast<uint8_t>(94 - static_cast<int>(std::lround(w_red * 43.0f)));
            sj[k] = (fu < 0.36f) ? j_nk : j_th;
            sjb[k] = j_th;
            swa[k] = (fu < 0.36f) ? std::clamp((0.36f - fu) / 0.28f, 0.0f, 1.0f) : 1.0f;
          }
        }
        for (int pass = 0; pass < 2; ++pass) {
          for (int iu = 1; iu + 1 < kTU; ++iu) {
            for (int iv = 1; iv + 1 < kTV; ++iv) {
              const size_t k = static_cast<size_t>(iu * kTV + iv);
              sp[k].z = 0.50f * sp[k].z + 0.125f * (sp[(iu - 1) * kTV + iv].z + sp[(iu + 1) * kTV + iv].z +
                                                    sp[iu * kTV + (iv - 1)].z + sp[iu * kTV + (iv + 1)].z);
            }
          }
        }
        append_curved_sheet(tm, kTU, kTV, sp, sn, st_a, sm, sj, 0.16f, &sjb, &swa);
        record_sheet_state("TrapeziusSpeculumAponeurosis", "TA2:2256", "Aponeurosis musculi trapezii (speculum rhomboideum)",
                           MuscleRegionMask::TrunkCore, true, 165.0f, 4.2f, 0.0f);
      }

      // 2b. Bilateral Organically Rounded Sweeping Fan Latissimus Dorsi + Sculpted 6-Pack Rectus Abdominis!
      const BoneIndex* t6 = get_b("T6");
      const BoneIndex* t12 = get_b("T12");
      const BoneIndex* l4 = get_b("L4");
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const char* suf = (si == 0) ? "_L" : "_R";
        const BoneIndex* pelv = get_b(std::string("Pelvis") + suf);
        const BoneIndex* hum = get_b(std::string("Humerus") + suf);
        const BoneIndex* scap = get_b(std::string("Scapula") + suf);
        const BoneIndex* r6 = get_b(std::string("Rib6") + suf);
        const BoneIndex* r8 = get_b(std::string("Rib8") + suf);
        const BoneIndex* r10 = get_b(std::string("Rib10") + suf);
        const uint8_t j_arm = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);

        // Organically Rounded Broad Fan Latissimus Dorsi (24 x 20 grid, parabolic corner rounding -> ZERO 90-deg corners!)
        if ((t6 || t7) && l3 && pelv && hum) {
          constexpr int kU = 24, kV = 20;
          std::vector<Vec3> lp(kU * kV), ln(kU * kV);
          std::vector<float> lt(kU * kV);
          std::vector<uint8_t> lm(kU * kV), lj(kU * kV, j_th), lj_b(kU * kV, j_arm);
          std::vector<float> lw_a(kU * kV, 1.0f);
          const AnchorPoint o_top = resolve_bone_anchor(t6 ? t6 : t7, 0.50f, 0.42f, 0.06f, {s * 0.15f, 0.0f, -0.98f}, -3.0f);
          const AnchorPoint o_t12 = resolve_bone_anchor(t12 ? t12 : t10, 0.50f, 0.50f, 0.06f, {s * 0.18f, 0.0f, -0.98f}, -3.6f);
          const AnchorPoint o_l4  = resolve_bone_anchor(l4 ? l4 : l3, 0.50f, 0.45f, 0.06f, {s * 0.22f, 0.0f, -0.97f}, -3.6f);
          const AnchorPoint o_ic  = resolve_bone_anchor(pelv, 0.56f, 0.78f, 0.28f, {s * 0.48f, 0.12f, -0.86f}, -2.4f);
          const AnchorPoint h_ins = resolve_bone_anchor(hum, 0.26f, 0.84f, 0.55f, {-s * 0.50f, 0.0f, 0.85f}, 1.0f);
          const Vec3 ax_via = scap ? bone_hug_via(scap, 0.62f, 0.14f, 0.12f, {s * 0.36f, -0.04f, -0.93f}, 14.0f)
                                   : lerp3(o_top.pos, h_ins.pos, 0.55f);
          const Vec3 mid_rib = r8 ? bone_hug_via(r8, 0.90f, 0.46f, 0.34f, {s * 0.72f, 0.0f, -0.68f}, 13.0f)
                                  : lerp3(o_t12.pos, h_ins.pos, 0.52f);
          const Vec3 low_rib = r10 ? bone_hug_via(r10, 0.88f, 0.42f, 0.38f, {s * 0.78f, -0.05f, -0.60f}, 11.0f)
                                   : lerp3(o_ic.pos, h_ins.pos, 0.48f);

          for (int iu = 0; iu < kU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0=Medial/Iliac origin .. 1=Humerus insertion
            for (int iv = 0; iv < kV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);  // 0=Superior (T6) .. 1=Inferior (Iliac crest)
              Vec3 orig_v{};
              if (fv < 0.36f) orig_v = lerp3(o_top.pos, o_t12.pos, fv / 0.36f);
              else if (fv < 0.72f) orig_v = lerp3(o_t12.pos, o_l4.pos, (fv - 0.36f) / 0.36f);
              else orig_v = lerp3(o_l4.pos, o_ic.pos, (fv - 0.72f) / 0.28f);

              // Smooth anatomical rounding while sweeping cleanly OVER the inferior angle of the scapula!
              const float sup_round = std::pow(1.0f - fv, 2.4f);
              const float inf_round = std::pow(fv, 3.0f);
              orig_v.x += s * (0.010f * sup_round + 0.004f);
              orig_v.y -= (0.006f * sup_round - 0.010f * inf_round) * (1.0f - fu);

              // Parabolic smooth blend across vertical control rail (ax_via -> mid_rib -> low_rib)
              const float omv = 1.0f - fv;
              const Vec3 ctrl_v = ax_via * (omv * omv) + mid_rib * (2.0f * omv * fv) + low_rib * (fv * fv);
              const float fu_eff = std::clamp(fu + (0.07f * sup_round + 0.08f * inf_round) * (1.0f - fu) * (1.0f - fu), 0.0f, 1.0f);
              const float om = 1.0f - fu_eff;
              Vec3 p = orig_v * (om * om) + ctrl_v * (2.0f * om * fu_eff) + h_ins.pos * (fu_eff * fu_eff);
              for (const BoneIndex* rb : {r6, r8, r10}) {
                if (rb) p = deflect_from_bone(p, rb, 0.0080f);
              }
              if (scap) p = deflect_from_bone(p, scap, 0.0105f);
              if (fu < 0.68f) {
                const float drape_w = std::clamp((0.68f - fu) / 0.25f, 0.0f, 1.0f);
                const float env_z = sample_back_env_z(p.x, p.y, p.z);
                // Keep only medial spine strip tucked gently beneath ascending Trapezius (NEVER over lateral scapula tip!)
                const float trap_tuck = (fv < 0.28f && fu < 0.28f) ? (0.0022f * (1.0f - fv / 0.28f) * (1.0f - fu / 0.28f)) : 0.0f;
                const float target_z = std::min(p.z, env_z - 0.0032f * drape_w) + trap_tuck;
                p.z = lerp3(p, {p.x, p.y, target_z}, drape_w).z;
              }
              const Vec3 n_out = normalize({s * (0.24f + 0.66f * fu), -0.08f * fv, -(0.94f - 0.55f * fu)});
              const size_t k = static_cast<size_t>(iu * kV + iv);
              lp[k] = p;
              ln[k] = n_out;
              const float border_taper = std::pow(sin_pi01(fu) * (0.35f + 0.65f * sin_pi01(fv)), 0.70f);
              lt[k] = (0.0014f + 0.0056f * border_taper) * global_rad_scale;
              // Silky curved thoracolumbar aponeurosis feathering (matches diamond ThoracolumbarFascia seamlessly!)
              const float apo_med = 0.05f + 0.26f * std::pow(sin_pi01((fv - 0.22f) / 0.78f), 1.25f);
              const float tw = std::max(std::clamp((apo_med - fu) / 0.14f, 0.0f, 1.0f),
                                        std::clamp((fu - 0.80f) / 0.16f, 0.0f, 1.0f));
              lm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 46.0f)));
              lj[k] = (fu < 0.35f && fv > 0.45f) ? j_lu : j_th;
              lj_b[k] = j_arm;
              const float arm_t = std::clamp((fu - 0.70f) / 0.28f, 0.0f, 1.0f);
              lw_a[k] = 1.0f - (arm_t * arm_t * (3.0f - 2.0f * arm_t));
            }
          }
          // 2-pass spatial smooth across Latissimus surface (silky-smooth contour, ZERO jagged edges!)
          for (int pass = 0; pass < 2; ++pass) {
            std::vector<Vec3> nxt = lp;
            for (int iu = 1; iu + 1 < kU; ++iu) {
              for (int iv = 0; iv < kV; ++iv) {
                const size_t k = static_cast<size_t>(iu * kV + iv);
                Vec3 sum = lp[k] * 4.0f + lp[(iu - 1) * kV + iv] + lp[(iu + 1) * kV + iv];
                float w = 6.0f;
                if (iv > 0)      { sum = sum + lp[iu * kV + (iv - 1)]; w += 1.0f; }
                if (iv + 1 < kV) { sum = sum + lp[iu * kV + (iv + 1)]; w += 1.0f; }
                nxt[k] = sum * (1.0f / w);
              }
            }
            lp = std::move(nxt);
          }
          append_curved_sheet(tm, kU, kV, lp, ln, lt, lm, lj, 0.18f, &lj_b, &lw_a);
          record_sheet_state(std::string("LatissimusDorsi") + suf, "TA2:2342", "Musculus latissimus dorsi",
                             MuscleRegionMask::TrunkCore, false, 340.0f, 18.5f, 12.0f);
        }

        // Crisp Sculpted 6-Pack Rectus Abdominis (proud inside tucked Linea Semilunaris rectus window — ZERO slits!)
        if (st && pelv) {
          constexpr int kU = 24, kV = 10;
          std::vector<Vec3> rp(kU * kV), rn(kU * kV);
          std::vector<float> rt(kU * kV);
          std::vector<uint8_t> rm(kU * kV), rj(kU * kV, j_lu), rjb(kU * kV, j_lu);
          std::vector<float> rwa(kU * kV, 1.0f);
          const AnchorPoint top_m = resolve_bone_anchor(st, 0.50f + s * 0.24f, 0.22f, 0.86f, {s * 0.12f, 0.0f, 0.99f}, -3.6f);
          const AnchorPoint bot_m = resolve_bone_anchor(pelv, 0.10f, 0.14f, 0.89f, {s * 0.08f, 0.10f, 0.98f}, -2.8f);
          const Vec3 top_med{s * 0.0065f * h_scale, top_m.pos.y - 0.006f * h_scale, top_m.pos.z + 0.0012f};
          const Vec3 bot_med{s * 0.0048f * h_scale, bot_m.pos.y, bot_m.pos.z + 0.0095f};
          const Vec3 top_lat = top_med + Vec3{s * 0.072f * h_scale, 0.014f * h_scale, -0.014f * h_scale};
          const Vec3 bot_lat = bot_med + Vec3{s * 0.034f * h_scale, 0.002f * h_scale, -0.004f * h_scale};
          for (int iu = 0; iu < kU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
            // Smooth physiological anterior abdominal wall contour (tucks softly beneath inferior Pectoralis border at top!)
            const float ant_bow = (0.034f * sin_pi01(std::pow(fu, 0.82f)) + 0.0065f * sin_pi01(fu * fu)) * h_scale;
            const float top_tuck = (fu < 0.14f) ? (-0.0042f * (1.0f - fu / 0.14f)) : 0.0f;
            const float pub_taper = (fu > 0.82f) ? (1.0f - 0.38f * std::pow((fu - 0.82f) / 0.18f, 1.5f)) : 1.0f;
            const float width_curve = (1.0f + 0.14f * sin_pi01(fu)) * pub_taper;
            for (int iv = 0; iv < kV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);  // 0=Linea Alba .. 1=Linea Semilunaris
              const Vec3 p_med = lerp3(top_med, bot_med, fu);
              const Vec3 p_lat_raw = lerp3(top_lat, bot_lat, fu);
              const Vec3 p_lat = p_med + (p_lat_raw - p_med) * width_curve;
              Vec3 p = lerp3(p_med, p_lat, fv);
              // Sculpted 6-pack pillow convexity + crisp transverse inscription dimples!
              float insc = 0.0f;
              for (float ui : {0.20f, 0.43f, 0.65f}) {
                const float du = (fu - ui) / 0.026f;
                insc = std::max(insc, std::exp(-du * du));
              }
              p.z += ant_bow * (1.0f - 0.44f * fv * fv) + (0.0052f - 0.0036f * insc) * sin_pi01(fv) + top_tuck;
              const size_t k = static_cast<size_t>(iu * kV + iv);
              rp[k] = p;
              rn[k] = normalize({s * (0.28f * fv - 0.06f * (1.0f - fv)), 0.0f, 0.96f});
              const float lat_env = std::pow(sin_pi01(fv), 0.50f);
              rt[k] = (0.0034f + 0.0082f * sin_pi01(fu) * lat_env * (1.0f - 0.55f * insc)) * global_rad_scale;
              const float tw = std::max({insc * 0.85f,
                                         std::clamp((0.08f - fu) / 0.08f, 0.0f, 1.0f),
                                         std::clamp((fu - 0.88f) / 0.12f, 0.0f, 1.0f),
                                         0.62f * std::clamp((fv - 0.88f) / 0.12f, 0.0f, 1.0f)});
              rm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 46.0f)));
              if (fu < 0.42f) {
                rj[k] = j_th; rjb[k] = j_lu; rwa[k] = std::clamp((0.42f - fu) / 0.34f, 0.0f, 1.0f);
              } else {
                rj[k] = j_lu; rjb[k] = j_pv; rwa[k] = std::clamp((0.96f - fu) / 0.34f, 0.0f, 1.0f);
              }
            }
          }
          append_curved_sheet(tm, kU, kV, rp, rn, rt, rm, rj, 0.28f, &rjb, &rwa);
          record_sheet_state(std::string("RectusAbdominis") + suf, "TA2:2435", "Musculus rectus abdominis",
                             MuscleRegionMask::TrunkCore, false, 310.0f, 12.0f, 0.0f);
        }
      }
    }

    // COMPLEMENT 2B (UpperLimb — Hand & 10 Digits):
    //   1) Sculpted Palmar Aponeurosis fan bridging flexor retinaculum to MCP heads 2..5
    //   2) 10 Articulated Dorsal Digital Extensor Expansion Hoods (EDC/EPL + MCP sagittal bands)
    //   3) 10 Articulated Palmar Digital Flexor Tendon Sheaths (FDS/FDP/FPL + A1..A5 annular pulleys)
    //   Subdivided densely along every single phalanx (`kU = 25`) so DriveSim finger curling bends
    //   silky-smoothly around steering wheels, levers, and gear knobs with ZERO stretched cobwebs!
    if (has_muscle_region(opts.regions, MuscleRegionMask::UpperLimb)) {
      auto& um = rmeshes[2];
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const char* suf = (si == 0) ? "_L" : "_R";
        const uint8_t j_hd = static_cast<uint8_t>((si == 0) ? RigJointId::HandL : RigJointId::HandR);

        // Exact neutral CT anatomical hand basis (matches `drivesim_cockpit_ik.cpp::hand_rest_basis`)
        const Vec3 h_prox = normalize({s * -0.115f, 0.990f, -0.080f});
        const Vec3 h_palm = normalize(Vec3{0.0f, 0.0f, 1.0f} - h_prox * dot({0.0f, 0.0f, 1.0f}, h_prox));

        auto bone_end_along = [](const BoneIndex* bi, const Vec3& dir) -> Vec3 {
          if (!bi || !bi->mesh || bi->mesh->positions.empty()) return {};
          const auto& pos = bi->mesh->positions;
          const size_t nv = pos.size() / 3u;
          float best_d = -1e9f;
          for (size_t i = 0; i < nv; ++i) {
            const float d = pos[i * 3u] * dir.x + pos[i * 3u + 1u] * dir.y + pos[i * 3u + 2u] * dir.z;
            if (d > best_d) best_d = d;
          }
          Vec3 sum{};
          int cnt = 0;
          for (size_t i = 0; i < nv; ++i) {
            const Vec3 p{pos[i * 3u], pos[i * 3u + 1u], pos[i * 3u + 2u]};
            if (dot(p, dir) >= best_d - 0.0022f) { sum = sum + p; ++cnt; }
          }
          return (cnt > 0) ? (sum * (1.0f / static_cast<float>(cnt))) : bi->center;
        };

        auto bone_surface_pt = [](const BoneIndex* bi, const Vec3& c_pt, const Vec3& out_dir, float lift_m) -> Vec3 {
          if (!bi || !bi->mesh || bi->mesh->positions.empty()) return c_pt + out_dir * lift_m;
          const auto& pos = bi->mesh->positions;
          const size_t nv = pos.size() / 3u;
          float max_proj = -1e9f;
          bool found = false;
          for (size_t i = 0; i < nv; ++i) {
            const Vec3 p{pos[i * 3u], pos[i * 3u + 1u], pos[i * 3u + 2u]};
            const Vec3 d = p - c_pt;
            const float ax_off = length(d - out_dir * dot(d, out_dir));
            if (ax_off < 0.0075f) {
              const float pr = dot(d, out_dir);
              if (pr > max_proj) { max_proj = pr; found = true; }
            }
          }
          return c_pt + out_dir * ((found ? max_proj : 0.0042f) + lift_m);
        };

        // 1. Sculpted Palmar Aponeurosis fan (`HandCapitatum` -> MCP 2..5 palmar heads)
        const BoneIndex* cap = get_b(std::string("HandCapitatum") + suf);
        const BoneIndex* m2  = get_b(std::string("HandMeta2") + suf);
        const BoneIndex* m3  = get_b(std::string("HandMeta3") + suf);
        const BoneIndex* m4  = get_b(std::string("HandMeta4") + suf);
        const BoneIndex* m5  = get_b(std::string("HandMeta5") + suf);
        if (opts.include_fasciae && cap && m2 && m3 && m4 && m5) {
          const Vec3 dist_dir = h_prox * -1.0f;
          const Vec3 p_apex = bone_surface_pt(cap, cap->center, h_palm, 0.0024f * h_scale);
          const std::array<Vec3, 4> mcp_p = {
              bone_surface_pt(m2, bone_end_along(m2, dist_dir), h_palm, 0.0018f * h_scale),
              bone_surface_pt(m3, bone_end_along(m3, dist_dir), h_palm, 0.0020f * h_scale),
              bone_surface_pt(m4, bone_end_along(m4, dist_dir), h_palm, 0.0020f * h_scale),
              bone_surface_pt(m5, bone_end_along(m5, dist_dir), h_palm, 0.0018f * h_scale),
          };
          constexpr int kPU = 11, kPV = 13;
          std::vector<Vec3> pp(kPU * kPV), pn(kPU * kPV);
          std::vector<float> pt(kPU * kPV, 0.0012f * h_scale);
          std::vector<uint8_t> pm(kPU * kPV, static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis));
          std::vector<uint8_t> pj(kPU * kPV, j_hd);
          const Vec3 fan_lat = normalize(mcp_p[0] - mcp_p[3]);
          for (int iu = 0; iu < kPU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kPU - 1);
            for (int iv = 0; iv < kPV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kPV - 1);
              const float s_idx = fv * 3.0f;
              const int i0 = std::clamp(static_cast<int>(std::floor(s_idx)), 0, 2);
              const float f0 = s_idx - static_cast<float>(i0);
              const Vec3 p_dst = lerp3(mcp_p[static_cast<size_t>(i0)], mcp_p[static_cast<size_t>(i0 + 1)], f0);
              const Vec3 p_src = p_apex + fan_lat * ((0.5f - fv) * 0.012f * h_scale);
              Vec3 q = lerp3(p_src, p_dst, fu) + h_palm * (0.0018f * std::sin(kPi * fu) * std::sin(kPi * fv) * h_scale);
              const size_t k = static_cast<size_t>(iu * kPV + iv);
              pp[k] = q;
              pn[k] = normalize(h_palm + fan_lat * ((0.5f - fv) * 0.18f));
              pt[k] = (0.00075f + 0.00085f * std::sin(kPi * fu) * (0.45f + 0.55f * std::sin(kPi * fv))) * h_scale;
            }
          }
          append_curved_sheet(um, kPU, kPV, pp, pn, pt, pm, pj, 0.25f);
          record_sheet_state(std::string("PalmarAponeurosis") + suf, "TA2:2598", "Aponeurosis palmaris",
                             MuscleRegionMask::UpperLimb, true, 54.0f, 1.4f, 0.0f);
        }

        // 1B. Separate High-Res Bone-Conformal Hand Intrinsics (Replaces coarse merged BP3D FJ1509/1510/1511!)
        //     - 4 Dorsal Interossei (TA2:2589): bipennate fleshy cushions tucked strictly BETWEEN metacarpal shafts
        //       (recessed cleanly below dorsal bone crests -> ZERO protrusion through bone, ZERO 90-deg tearing!)
        //     - 3 Palmar Interossei (TA2:2590) + 4 Lumbricals (TA2:2588): clean palmar intermetacarpal slips!
        const BoneIndex* m1 = get_b(std::string("HandMeta1") + suf);
        const std::array<const BoneIndex*, 5> metas = {m1, m2, m3, m4, m5};
        {
          const Vec3 dist_dir = h_prox * -1.0f;
          const Vec3 h_dors = h_palm * -1.0f;
          auto emit_hand_intrinsic = [&](const std::string& nm, const char* ta2, const char* latin,
                                         const Vec3& p0, const Vec3& p1, const Vec3& out_n,
                                         float w_mid_m, float thick_m, float pcsa_cm2) {
            constexpr int kU = 13, kV = 7;
            std::vector<Vec3> sp(kU * kV), sn(kU * kV);
            std::vector<float> st(kU * kV);
            std::vector<uint8_t> sm(kU * kV, 51u), sj(kU * kV, j_hd);
            const Vec3 tang = normalize(p1 - p0);
            const Vec3 n_u = normalize(out_n - tang * dot(out_n, tang));
            const Vec3 lat = normalize(cross(tang, n_u));
            for (int iu = 0; iu < kU; ++iu) {
              const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
              const Vec3 c_u = lerp3(p0, p1, fu);
              const float w_u = w_mid_m * (0.28f + 0.72f * std::pow(sin_pi01(fu), 0.55f));
              for (int iv = 0; iv < kV; ++iv) {
                const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
                const float lf = (fv - 0.5f) * 2.0f;
                const size_t k = static_cast<size_t>(iu * kV + iv);
                sp[k] = c_u + lat * (lf * 0.5f * w_u) + n_u * (0.0005f * (1.0f - lf * lf) * sin_pi01(fu));
                sn[k] = normalize(n_u + lat * (0.35f * lf));
                const float env = std::pow(sin_pi01(fu), 0.50f) * std::sqrt(std::max(0.0f, 1.0f - lf * lf));
                st[k] = std::max(0.00045f, thick_m * (0.20f + 0.80f * env));
                const float tw = std::max(0.60f * std::clamp((0.12f - fu) / 0.12f, 0.0f, 1.0f),
                                          0.65f * std::clamp((fu - 0.86f) / 0.14f, 0.0f, 1.0f));
                sm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 42.0f)));
              }
            }
            append_curved_sheet(um, kU, kV, sp, sn, st, sm, sj, 0.48f);
            record_sheet_state(nm, ta2, latin, MuscleRegionMask::UpperLimb, false,
                               length(p1 - p0) * 1000.0f, pcsa_cm2, 0.0f);
          };

          // 4 Dorsal Interossei nestled cleanly in intermetacarpal spaces M1-M2, M2-M3, M3-M4, M4-M5!
          // Origin anchored flush at proximal intermetacarpal base (`f0 = 0.08`, biased toward M2 on DI1) -> <2 mm gap!
          for (int di = 0; di < 4; ++di) {
            const BoneIndex* ba = metas[static_cast<size_t>(di)];
            const BoneIndex* bb = metas[static_cast<size_t>(di + 1)];
            if (!ba || !bb) continue;
            const Vec3 a0 = bone_end_along(ba, h_prox);
            const Vec3 a1 = bone_end_along(ba, dist_dir);
            const Vec3 b0 = bone_end_along(bb, h_prox);
            const Vec3 b1 = bone_end_along(bb, dist_dir);
            const float f0 = (di == 0) ? 0.08f : 0.12f;
            const float f1 = (di == 0) ? 0.78f : 0.82f;
            const float wb0 = (di == 0) ? 0.68f : 0.50f;
            const float wb1 = (di == 0) ? 0.72f : 0.50f;
            const Vec3 p0 = lerp3(lerp3(a0, a1, f0), lerp3(b0, b1, f0), wb0) + h_dors * (0.0002f * h_scale);
            const Vec3 p1 = lerp3(lerp3(a0, a1, f1), lerp3(b0, b1, f1), wb1) + h_dors * (0.0002f * h_scale);
            const float gap_w = std::clamp(length(lerp3(a0, a1, 0.5f) - lerp3(b0, b1, 0.5f)) - 0.0068f * h_scale,
                                           0.0044f * h_scale, (di == 0 ? 0.0110f : 0.0074f) * h_scale);
            emit_hand_intrinsic("DorsalInterosseous" + std::to_string(di + 1) + suf, "TA2:2589",
                                "Musculus interosseus dorsalis manus",
                                p0, p1, h_dors, gap_w, (di == 0 ? 0.0034f : 0.0024f) * global_rad_scale,
                                (di == 0 ? 1.8f : 1.0f));
          }

          // 3 Palmar Interossei (M2, M4, M5 palmar intermetacarpal valleys) + 4 Lumbricals (radial palmar M2..M5)
          const std::array<int, 3> pi_idx = {1, 3, 4};
          for (int k = 0; k < 3; ++k) {
            const BoneIndex* bm = metas[static_cast<size_t>(pi_idx[static_cast<size_t>(k)])];
            if (!bm || !m3) continue;
            const Vec3 m_base = bone_end_along(bm, h_prox);
            const Vec3 m_head = bone_end_along(bm, dist_dir);
            const Vec3 to_m3 = normalize(m3->center - bm->center);
            const Vec3 p0 = lerp3(m_base, m_head, 0.14f) + h_palm * (0.0020f * h_scale) + to_m3 * (0.0020f * h_scale);
            const Vec3 p1 = lerp3(m_base, m_head, 0.82f) + h_palm * (0.0018f * h_scale) + to_m3 * (0.0016f * h_scale);
            emit_hand_intrinsic("PalmarInterosseous" + std::to_string(k + 1) + suf, "TA2:2590",
                                "Musculus interosseus palmaris",
                                p0, p1, h_palm, 0.0052f * h_scale, 0.0020f * global_rad_scale, 0.70f);
          }
          for (int li = 0; li < 4; ++li) {
            const BoneIndex* bm = metas[static_cast<size_t>(li + 1)];
            if (!bm) continue;
            const Vec3 m_base = bone_end_along(bm, h_prox);
            const Vec3 m_head = bone_end_along(bm, dist_dir);
            const Vec3 rad_dir = (m2 && m5) ? normalize(m2->center - m5->center) : Vec3{s, 0.0f, 0.0f};
            const Vec3 p0 = lerp3(m_base, m_head, 0.18f) + h_palm * (0.0030f * h_scale) + rad_dir * (0.0018f * h_scale);
            const Vec3 p1 = lerp3(m_base, m_head, 0.88f) + h_palm * (0.0026f * h_scale) + rad_dir * (0.0022f * h_scale);
            emit_hand_intrinsic("Lumbrical" + std::to_string(li + 1) + suf, "TA2:2588",
                                "Musculus lumbricalis manus",
                                p0, p1, h_palm, 0.0038f * h_scale, 0.0016f * global_rad_scale, 0.45f);
          }
        }

        // 2 & 3. Articulated Per-Digit Dorsal Extensor Expansion Hoods (flush across dorsal metacarpal -> DistP!)
        //        + Palmar Flexor Tendon Sheaths & A1-A5 Pulleys (Digits 1..5!)
        for (int dig = 1; dig <= 5; ++dig) {
          const std::string ds = std::to_string(dig);
          const BoneIndex* bm = get_b("HandMeta"  + ds + suf);
          const BoneIndex* bp = get_b("HandProxP" + ds + suf);
          const BoneIndex* bd = get_b("HandDistP" + ds + suf);
          const BoneIndex* bmid = (dig >= 2) ? get_b("HandMidP" + ds + suf) : nullptr;
          if (!bm || !bp || !bd) continue;

          const Vec3 dist_dir = normalize(bd->center - bm->center);
          Vec3 d_palm = h_palm;
          if (dig == 1) {
            const Vec3 to_palm = m3 ? normalize(m3->center - bm->center) : h_palm;
            d_palm = normalize(h_palm * 0.65f + to_palm * 0.55f);
          }
          d_palm = normalize(d_palm - dist_dir * dot(d_palm, dist_dir));
          const Vec3 d_dors = d_palm * -1.0f;

          std::vector<Vec3> dors_nodes, palm_nodes;
          std::vector<float> dors_w, palm_w;
          const float dig_scale = (dig == 1) ? 1.10f : ((dig == 5) ? 0.80f : ((dig == 3) ? 1.00f : 0.92f));
          const Vec3 meta_base = bone_end_along(bm, dist_dir * -1.0f);
          const Vec3 meta_mid  = bm->center;
          const Vec3 meta_head = bone_end_along(bm, dist_dir);
          const Vec3 prox_base = bone_end_along(bp, dist_dir * -1.0f);
          const Vec3 prox_mid  = bp->center;
          const Vec3 prox_head = bone_end_along(bp, dist_dir);
          const Vec3 dist_base = bone_end_along(bd, dist_dir * -1.0f);
          const Vec3 dist_mid  = lerp3(dist_base, bd->center, 0.55f);

          // Each dorsal extensor tendon fans smoothly from its own carpometacarpal base (NO single-point tent-pole!)
          if (dig >= 2 && cap) {
            const Vec3 wrist_entry = lerp3(bone_surface_pt(bm, meta_base, d_dors, 0.0008f * h_scale) - dist_dir * (0.011f * h_scale),
                                           bone_surface_pt(cap, cap->center, d_dors, 0.0008f * h_scale), 0.35f);
            dors_nodes.push_back(wrist_entry); dors_w.push_back(0.0028f * dig_scale * h_scale);
          }
          dors_nodes.push_back(bone_surface_pt(bm, meta_base, d_dors, 0.0007f * h_scale)); dors_w.push_back(0.0030f * dig_scale * h_scale);
          dors_nodes.push_back(bone_surface_pt(bm, meta_mid,  d_dors, 0.0006f * h_scale)); dors_w.push_back(0.0034f * dig_scale * h_scale);
          dors_nodes.push_back(bone_surface_pt(bm, meta_head, d_dors, 0.0009f * h_scale)); dors_w.push_back(0.0064f * dig_scale * h_scale);
          dors_nodes.push_back(bone_surface_pt(bp, prox_base, d_dors, 0.0009f * h_scale)); dors_w.push_back(0.0060f * dig_scale * h_scale);
          dors_nodes.push_back(bone_surface_pt(bp, prox_mid,  d_dors, 0.0007f * h_scale)); dors_w.push_back(0.0046f * dig_scale * h_scale);
          dors_nodes.push_back(bone_surface_pt(bp, prox_head, d_dors, 0.0008f * h_scale)); dors_w.push_back(0.0044f * dig_scale * h_scale);

          palm_nodes.push_back(bone_surface_pt(bm, meta_head, d_palm, 0.0009f * h_scale)); palm_w.push_back(0.0052f * dig_scale * h_scale);
          palm_nodes.push_back(bone_surface_pt(bp, prox_base, d_palm, 0.0009f * h_scale)); palm_w.push_back(0.0054f * dig_scale * h_scale);
          palm_nodes.push_back(bone_surface_pt(bp, prox_mid,  d_palm, 0.0008f * h_scale)); palm_w.push_back(0.0048f * dig_scale * h_scale);
          palm_nodes.push_back(bone_surface_pt(bp, prox_head, d_palm, 0.0008f * h_scale)); palm_w.push_back(0.0044f * dig_scale * h_scale);

          if (bmid) {
            const Vec3 mid_base = bone_end_along(bmid, dist_dir * -1.0f);
            const Vec3 mid_ctr  = bmid->center;
            const Vec3 mid_head = bone_end_along(bmid, dist_dir);
            dors_nodes.push_back(bone_surface_pt(bmid, mid_base, d_dors, 0.0008f * h_scale)); dors_w.push_back(0.0042f * dig_scale * h_scale);
            dors_nodes.push_back(bone_surface_pt(bmid, mid_ctr,  d_dors, 0.0006f * h_scale)); dors_w.push_back(0.0036f * dig_scale * h_scale);
            dors_nodes.push_back(bone_surface_pt(bmid, mid_head, d_dors, 0.0007f * h_scale)); dors_w.push_back(0.0034f * dig_scale * h_scale);

            palm_nodes.push_back(bone_surface_pt(bmid, mid_base, d_palm, 0.0008f * h_scale)); palm_w.push_back(0.0042f * dig_scale * h_scale);
            palm_nodes.push_back(bone_surface_pt(bmid, mid_ctr,  d_palm, 0.0008f * h_scale)); palm_w.push_back(0.0040f * dig_scale * h_scale);
            palm_nodes.push_back(bone_surface_pt(bmid, mid_head, d_palm, 0.0007f * h_scale)); palm_w.push_back(0.0035f * dig_scale * h_scale);
          }
          dors_nodes.push_back(bone_surface_pt(bd, dist_base, d_dors, 0.0006f * h_scale)); dors_w.push_back(0.0030f * dig_scale * h_scale);
          dors_nodes.push_back(bone_surface_pt(bd, dist_mid,  d_dors, 0.0004f * h_scale)); dors_w.push_back(0.0022f * dig_scale * h_scale);

          palm_nodes.push_back(bone_surface_pt(bd, dist_base, d_palm, 0.0006f * h_scale)); palm_w.push_back(0.0030f * dig_scale * h_scale);
          palm_nodes.push_back(bone_surface_pt(bd, dist_mid,  d_palm, 0.0005f * h_scale)); palm_w.push_back(0.0022f * dig_scale * h_scale);

          auto emit_digit_tendon_sheet = [&](const std::string& nm, const char* ta2, const char* latin,
                                             const std::vector<Vec3>& nodes, const std::vector<float>& widths,
                                             const Vec3& out_n, float base_thick_m, bool add_pulleys) {
            constexpr int kU = 65, kV = 9;
            std::vector<Vec3> sp(kU * kV), sn(kU * kV);
            std::vector<float> st(kU * kV);
            std::vector<uint8_t> sm(kU * kV, 96u), sj(kU * kV, j_hd);
            const size_t n_seg = nodes.size() - 1u;
            for (int iu = 0; iu < kU; ++iu) {
              const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
              const float fseg = fu * static_cast<float>(n_seg);
              const size_t s0 = std::min(n_seg - 1u, static_cast<size_t>(std::floor(fseg)));
              const float fl = std::clamp(fseg - static_cast<float>(s0), 0.0f, 1.0f);
              const Vec3 c_u = lerp3(nodes[s0], nodes[s0 + 1u], fl);
              const float w_u = widths[s0] * (1.0f - fl) + widths[s0 + 1u] * fl;
              const Vec3 tang = normalize(nodes[s0 + 1u] - nodes[s0]);
              const Vec3 n_u = normalize(out_n - tang * dot(out_n, tang));
              const Vec3 lat = normalize(cross(tang, n_u));
              float pulley_boost = 0.0f;
              if (add_pulleys) {
                for (float up : {0.10f, 0.34f, 0.56f, 0.74f, 0.88f}) {
                  const float du = (fu - up) / 0.042f;
                  pulley_boost = std::max(pulley_boost, std::exp(-du * du));
                }
              }
              for (int iv = 0; iv < kV; ++iv) {
                const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
                const float lf = (fv - 0.5f) * 2.0f;
                const size_t k = static_cast<size_t>(iu * kV + iv);
                const float wrap_in = (0.0008f * dig_scale * h_scale) * lf * lf;
                sp[k] = c_u + lat * (lf * 0.5f * w_u) - n_u * wrap_in;
                sn[k] = normalize(n_u + lat * (0.42f * lf));
                const float v_env = 0.30f + 0.70f * std::sqrt(std::max(0.0f, 1.0f - lf * lf));
                const float u_env = 0.42f + 0.58f * std::pow(sin_pi01(fu), 0.25f);
                st[k] = std::max(0.00038f, base_thick_m * (1.0f + 0.28f * pulley_boost) * u_env * v_env);
                sm[k] = (add_pulleys && pulley_boost > 0.55f)
                            ? static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis)
                            : 96u;
              }
            }
            // Smooth 4-pass longitudinal fairing so carpal-to-knuckle and thumb MCP flow is silky continuous!
            for (int pass = 0; pass < 4; ++pass) {
              std::vector<Vec3> nxt = sp;
              for (int iu = 1; iu + 1 < kU; ++iu) {
                for (int iv = 0; iv < kV; ++iv) {
                  const size_t k = static_cast<size_t>(iu * kV + iv);
                  nxt[k] = (sp[static_cast<size_t>((iu - 1) * kV + iv)] + sp[k] * 2.0f +
                            sp[static_cast<size_t>((iu + 1) * kV + iv)]) * 0.25f;
                }
              }
              sp = std::move(nxt);
            }
            append_curved_sheet(um, kU, kV, sp, sn, st, sm, sj, 0.28f);
            record_sheet_state(nm, ta2, latin, MuscleRegionMask::UpperLimb, true,
                               length(nodes.back() - nodes.front()) * 1000.0f, 0.35f, 0.0f);
          };

          emit_digit_tendon_sheet("ExtensorHood_D" + ds + suf, "TA2:2595", "Aponeurosis dorsalis digiti",
                                  dors_nodes, dors_w, d_dors, 0.00062f * h_scale, false);
          emit_digit_tendon_sheet("FlexorSheath_D" + ds + suf, "TA2:2596", "Vagina fibrosa digiti manus (A1-A5)",
                                  palm_nodes, palm_w, d_palm, 0.00095f * h_scale, true);
        }
      }
    }

    // COMPLEMENT 3 (HipThigh): High-Res Patella-Hugging Quadriceps Tendon + Patellar Ligament Hood!
    // Tracked cleanly by `pat_l`/`pat_r` inside `apply_posed_kinematics_to_skeleton` -> ZERO knee detachment!
    if (has_muscle_region(opts.regions, MuscleRegionMask::HipThigh) && opts.include_fasciae) {
      auto& qm = rmeshes[3];
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const char* suf = (si == 0) ? "_L" : "_R";
        const BoneIndex* fem = get_b(std::string("Femur") + suf);
        const BoneIndex* pat = get_b(std::string("Patella") + suf);
        const BoneIndex* tib = get_b(std::string("Tibia") + suf);
        const uint8_t j_th = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL : RigJointId::ThighR);
        const uint8_t j_lg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
        if (fem && pat && tib) {
          const AnchorPoint q_top = resolve_bone_anchor(fem, 0.50f, 0.16f, 0.88f, {0.0f, 0.0f, 1.0f}, -3.0f);
          const AnchorPoint p_sup = resolve_bone_anchor(pat, 0.50f, 0.82f, 0.94f, {0.0f, 0.12f, 0.99f}, -1.0f);
          const AnchorPoint p_mid = resolve_bone_anchor(pat, 0.50f, 0.50f, 0.96f, {0.0f, 0.0f, 1.0f}, -0.8f);
          const AnchorPoint p_inf = resolve_bone_anchor(pat, 0.50f, 0.15f, 0.94f, {0.0f, -0.12f, 0.99f}, -0.9f);
          const AnchorPoint t_tub = resolve_bone_anchor(tib, 0.50f, 0.84f, 0.92f, {0.0f, 0.0f, 1.0f}, 0.8f);
          constexpr int kU = 18, kV = 10;
          std::vector<Vec3> pp(kU * kV), pn(kU * kV);
          std::vector<float> pt(kU * kV, 0.0028f);
          std::vector<uint8_t> pm(kU * kV, 98u), pj(kU * kV, j_th), pj_b(kU * kV, j_lg);
          std::vector<float> pw_a(kU * kV, 1.0f);
          for (int iu = 0; iu < kU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
            Vec3 ctr_u{};
            if (fu < 0.30f) ctr_u = lerp3(q_top.pos, p_sup.pos, fu / 0.30f);
            else if (fu < 0.50f) ctr_u = lerp3(p_sup.pos, p_mid.pos, (fu - 0.30f) / 0.20f);
            else if (fu < 0.68f) ctr_u = lerp3(p_mid.pos, p_inf.pos, (fu - 0.50f) / 0.18f);
            else ctr_u = lerp3(p_inf.pos, t_tub.pos, (fu - 0.68f) / 0.32f);
            const float hw = (0.0210f - 0.0075f * fu) * h_scale;
            const float lg_t = std::clamp((fu - 0.22f) / 0.68f, 0.0f, 1.0f);
            const float wa_u = 1.0f - (lg_t * lg_t * (3.0f - 2.0f * lg_t));
            for (int iv = 0; iv < kV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
              const float lat = (fv - 0.5f) * 2.0f;
              const size_t k = static_cast<size_t>(iu * kV + iv);
              pp[k] = {ctr_u.x + lat * hw * s, ctr_u.y, ctr_u.z - 0.0062f * lat * lat};
              pn[k] = normalize({s * lat * 0.32f, 0.0f, 0.95f});
              pj[k] = j_th;
              pj_b[k] = j_lg;
              pw_a[k] = wa_u;
            }
          }
          append_curved_sheet(qm, kU, kV, pp, pn, pt, pm, pj, 0.26f, &pj_b, &pw_a);
          record_sheet_state(std::string("PatellarTendon") + suf, "TA2:2601", "Ligamentum patellae",
                             MuscleRegionMask::HipThigh, true, 95.0f, 4.0f, 0.0f);
        }
      }
    }

    // COMPLEMENT 3B (HipThigh — Perineum & Pelvic Floor): Complete High-Res Strictly Symmetric 3-Layer
    // Sex-Dimorphic TA2 Perineal Musculature (`morph=1` fixed topology smoothly driven by `w_sex`):
    //   - Layer 3 (+13.5 mm cranial): Puboperinealis / Pubovaginalis deep anterior levator-ani sling
    //   - Layer 2 (+7.0 mm cranial):  Sculpted triangular PerinealMembrane, trapezoidal DeepTransversePerineal,
    //                                 and retropubic ExternalUrethralSphincter (ZERO Layer-1 collision!)
    //   - Layer 1 (0..+1.5 mm outlet): Fibromuscular PerinealBody central hub, dimorphic Bulbospongiosus
    //                                  (vaginal vestibule cuff in F vs midline raphe in M), bone-conformal
    //                                  Ischiocavernosus hugging medial ischiopubic ramus (ZERO bone piercing!),
    //                                  organically flared SuperficialTransversePerineal, and 3-tier teardrop
    //                                  ExternalAnalSphincter continuous with PerinealBody & AnococcygealBody!
    if (has_muscle_region(opts.regions, MuscleRegionMask::HipThigh)) {
      const BoneIndex* pl_l = get_b("Pelvis_L");
      const BoneIndex* pl_r = get_b("Pelvis_R");
      const BoneIndex* sac  = get_b("Sacrum");
      const BoneIndex* coc  = get_b("Coccyx");
      if (pl_l && pl_r && sac) {
        auto& qm = rmeshes[3];
        const uint8_t j_pv = static_cast<uint8_t>(RigJointId::PelvisRoot);

        // Local Pelvic Outlet Bone Cortex Voxel Grid (`Pelvis_L`, `Pelvis_R`, `Sacrum`, `Coccyx`) so
        // Ischiocavernosus & PerinealMembrane hug the medial-inferior ramus periosteum with ZERO piercing!
        struct PelvisCortexGrid {
          float cell = 0.0075f;
          struct Vtx { Vec3 pos; Vec3 norm; };
          std::vector<Vtx> verts;
          std::unordered_map<int64_t, std::vector<uint32_t>> grid;
          static int64_t key(int ix, int iy, int iz) noexcept {
            return (static_cast<int64_t>(ix) * 73856093LL) ^
                   (static_cast<int64_t>(iy) * 19349663LL) ^
                   (static_cast<int64_t>(iz) * 83492791LL);
          }
          void add_bone(const BoneIndex* bi) {
            if (!bi || !bi->mesh) return;
            const auto& m = *bi->mesh;
            const size_t nv = m.positions.size() / 3u;
            if (nv == 0u || m.normals.size() != nv * 3u) return;
            for (size_t i = 0; i < nv; ++i) {
              const Vec3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
              const Vec3 n = normalize({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
              const uint32_t id = static_cast<uint32_t>(verts.size());
              verts.push_back({p, n});
              grid[key(static_cast<int>(std::floor(p.x / cell)),
                       static_cast<int>(std::floor(p.y / cell)),
                       static_cast<int>(std::floor(p.z / cell)))].push_back(id);
            }
          }
          void push_clear(Vec3& q, const Vec3& pref_out, float min_clear_m) const {
            const int cx = static_cast<int>(std::floor(q.x / cell));
            const int cy = static_cast<int>(std::floor(q.y / cell));
            const int cz = static_cast<int>(std::floor(q.z / cell));
            float best_d2 = 0.018f * 0.018f;
            uint32_t best_id = 0xFFFFFFFFu;
            for (int dx = -2; dx <= 2; ++dx)
              for (int dy = -2; dy <= 2; ++dy)
                for (int dz = -2; dz <= 2; ++dz) {
                  auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
                  if (it == grid.end()) continue;
                  for (uint32_t id : it->second) {
                    const Vec3 d = verts[id].pos - q;
                    const float d2 = dot(d, d);
                    if (d2 < best_d2) { best_d2 = d2; best_id = id; }
                  }
                }
            if (best_id == 0xFFFFFFFFu) return;
            const auto& v = verts[best_id];
            const float sd = dot(q - v.pos, v.norm);
            if (sd < min_clear_m && sd > -0.018f) {
              // Escape along whichever of bone normal or medial/inferior outlet normal points cleanly out of bone!
              const Vec3 esc = (dot(v.norm, pref_out) > -0.15f) ? v.norm : normalize(v.norm * 0.45f + pref_out * 0.55f);
              q = q + esc * (min_clear_m - sd);
            }
          }
        };
        PelvisCortexGrid pelv_grid;
        pelv_grid.add_bone(pl_l);
        pelv_grid.add_bone(pl_r);
        pelv_grid.add_bone(get_b("PubicSymphysisFibrocartilage"));
        pelv_grid.add_bone(sac);
        pelv_grid.add_bone(coc);

        // Strictly bilaterally mirrored Pelvic Outlet Landmark Sampler!
        // IMPORTANT: `resolve_bone_anchor` ALREADY mirrors `u_lat` (0=medial -> 1=lateral) & `pref_n.x`
        // internally when `bi->side < 0` (`Pelvis_R`), so BOTH `pl_l` and `pl_r` take identical `(ux_from_med, nx_med)`!
        const AnchorPoint pub_l_raw = resolve_bone_anchor(pl_l, 0.02f, 0.16f, 0.94f, { 0.0f, -0.70f, 0.50f}, 0.0f);
        const AnchorPoint pub_r_raw = resolve_bone_anchor(pl_r, 0.02f, 0.16f, 0.94f, { 0.0f, -0.70f, 0.50f}, 0.0f);
        const float pelv_mid_x = (pub_l_raw.valid && pub_r_raw.valid)
                                     ? (0.5f * (pub_l_raw.pos.x + pub_r_raw.pos.x))
                                     : 0.0f;
        auto sym_pelv_anchor = [&](float ux_from_med, float uy, float uz,
                                   float nx_med, float ny, float nz) -> std::array<Vec3, 2> {
          const AnchorPoint al = resolve_bone_anchor(pl_l, ux_from_med, uy, uz, {nx_med, ny, nz}, 0.0f);
          const AnchorPoint ar = resolve_bone_anchor(pl_r, ux_from_med, uy, uz, {nx_med, ny, nz}, 0.0f);
          if (al.valid && ar.valid) {
            const float dx = 0.5f * (std::fabs(al.pos.x - pelv_mid_x) + std::fabs(ar.pos.x - pelv_mid_x));
            const float py = 0.5f * (al.pos.y + ar.pos.y);
            const float pz = 0.5f * (al.pos.z + ar.pos.z);
            return {Vec3{pelv_mid_x + dx, py, pz}, Vec3{pelv_mid_x - dx, py, pz}};
          }
          const Vec3 p = al.valid ? al.pos : ar.pos;
          const float dx = std::fabs(p.x - pelv_mid_x);
          return {Vec3{pelv_mid_x + dx, p.y, p.z}, Vec3{pelv_mid_x - dx, p.y, p.z}};
        };

        const auto pub_lr  = sym_pelv_anchor(0.02f, 0.16f, 0.94f, -0.10f, -0.70f,  0.50f);
        const auto pubp_lr = sym_pelv_anchor(0.04f, 0.22f, 0.88f, -0.15f, -0.20f, -0.95f);
        const auto it_lr   = sym_pelv_anchor(0.28f, 0.04f, 0.34f, -0.58f, -0.80f, -0.10f);
        const auto ram_lr  = sym_pelv_anchor(0.15f, 0.09f, 0.64f, -0.78f, -0.60f,  0.12f);
        const AnchorPoint it_raw_l = resolve_bone_anchor(pl_l, 0.28f, 0.04f, 0.34f, {-0.58f, -0.80f, -0.10f}, 0.0f);
        const AnchorPoint it_raw_r = resolve_bone_anchor(pl_r, 0.28f, 0.04f, 0.34f, {-0.58f, -0.80f, -0.10f}, 0.0f);
        const AnchorPoint coc_a = coc
                                      ? resolve_bone_anchor(coc, 0.50f, 0.10f, 0.55f, {0.0f, -0.72f, 0.64f}, 0.0f)
                                      : resolve_bone_anchor(sac, 0.50f, 0.04f, 0.45f, {0.0f, -0.75f, 0.60f}, 0.0f);

        if (pub_l_raw.valid && pub_r_raw.valid && coc_a.valid) {
          const Vec3 pub_inf  = {pelv_mid_x, 0.5f * (pub_lr[0].y + pub_lr[1].y),  0.5f * (pub_lr[0].z + pub_lr[1].z)};
          const Vec3 isch_mid = {pelv_mid_x, 0.5f * (it_lr[0].y + it_lr[1].y),    0.5f * (it_lr[0].z + it_lr[1].z)};
          const Vec3 coc_tip  = {pelv_mid_x, coc_a.pos.y, coc_a.pos.z};
          const float half_isch = std::max(0.038f, 0.5f * std::fabs(it_lr[0].x - it_lr[1].x));

          // Central Fibromuscular Perineal Body (TA2:2482, Centrum perinei):
          // sits strictly on the midline between urogenital & anal triangles, dividing vagina/bulb from anus!
          const Vec3 pb_c = {
              pelv_mid_x,
              isch_mid.y + 0.0025f * h_scale,
              lerp3(isch_mid, pub_inf, 0.10f).z,
          };
          // Anal canal center: positioned cleanly between PerinealBody & Coccyx so teardrop EAS decussates INTO both!
          const Vec3 anus_c = {
              pelv_mid_x,
              isch_mid.y + 0.0010f * h_scale,
              lerp3(pb_c, coc_tip, 0.44f).z,
          };
          // Urethral sphincter center: seated in LAYER 2 (+7.5 mm cranial to Layer-1 Bulbospongiosus — ZERO overlap!)
          const Vec3 ureth_c = {
              pelv_mid_x,
              lerp3(pb_c, pub_inf, 0.72f).y + 0.0085f * h_scale,
              lerp3(pb_c, pub_inf, 0.74f).z,
          };

          // High-res organic perineal strap synthesizer (`kU=25, kV=11`) with live PelvisCortexGrid clearance!
          auto emit_perineal_strap = [&](const std::string& name, const char* ta2, const char* latin,
                                         const Vec3& p0, const Vec3& p1, const Vec3& mid_ctrl, const Vec3& out_n,
                                         float w0_m, float w_mid_m, float w1_m, float thick_m,
                                         uint8_t mat_id, bool is_apo, float pcsa_cm2,
                                         bool check_bone = true, bool medial_raphe_tendon = false, float raphe_side = 0.0f) {
            constexpr int kU = 25, kV = 11;
            std::vector<Vec3> sp(kU * kV), sn(kU * kV);
            std::vector<float> st(kU * kV);
            std::vector<uint8_t> sm(kU * kV, mat_id), sj(kU * kV, j_pv);
            const Vec3 n_ref = normalize(out_n);
            for (int iu = 0; iu < kU; ++iu) {
              const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
              const float om = 1.0f - fu;
              const Vec3 c_u = p0 * (om * om) + mid_ctrl * (2.0f * om * fu) + p1 * (fu * fu);
              const Vec3 tang = normalize((mid_ctrl - p0) * (2.0f * om) + (p1 - mid_ctrl) * (2.0f * fu));
              const Vec3 n_u = normalize(n_ref - tang * dot(n_ref, tang));
              const Vec3 lat = normalize(cross(tang, n_u));
              const float end_taper = 0.26f + 0.74f * std::pow(sin_pi01(fu), 0.36f);
              const float w_u = ((fu < 0.5f) ? (w0_m + (w_mid_m - w0_m) * sin_pi01(fu))
                                             : (w1_m + (w_mid_m - w1_m) * sin_pi01(fu))) * end_taper;
              for (int iv = 0; iv < kV; ++iv) {
                const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
                const float lf = (fv - 0.5f) * 2.0f;
                const size_t k = static_cast<size_t>(iu * kV + iv);
                // Organic curved lens cross-section (gently arched superficially, tapered feathered edges!)
                const float arch = 0.0014f * (1.0f - lf * lf) * sin_pi01(fu) * h_scale;
                Vec3 q = c_u + lat * (lf * 0.5f * w_u) + n_u * arch;
                if (check_bone) {
                  pelv_grid.push_clear(q, n_u, 0.0013f);
                }
                sp[k] = q;
                sn[k] = normalize(n_u + lat * (0.26f * lf));
                const float u_env = 0.20f + 0.80f * std::pow(sin_pi01(fu), 0.44f);
                const float v_env = 0.26f + 0.74f * std::sqrt(std::max(0.0f, 1.0f - lf * lf));
                st[k] = std::max(0.00050f, thick_m * u_env * v_env);
                if (!is_apo && mat_id == 51u) {
                  float tw = std::max(0.65f * std::clamp((0.10f - fu) / 0.10f, 0.0f, 1.0f),
                                      0.65f * std::clamp((fu - 0.90f) / 0.10f, 0.0f, 1.0f));
                  if (medial_raphe_tendon && std::fabs(q.x - pelv_mid_x) < 0.0052f * h_scale) {
                    const float rw = 1.0f - std::clamp((std::fabs(q.x - pelv_mid_x) - 0.0012f * h_scale) / (0.0040f * h_scale), 0.0f, 1.0f);
                    tw = std::max(tw, 0.82f * rw);
                  }
                  (void)raphe_side;
                  sm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 44.0f)));
                }
              }
            }
            // 3-pass spatial smooth preserving endpoint periosteal contact & silky bone clearance (ZERO end kinks!)
            for (int pass = 0; pass < 3; ++pass) {
              std::vector<Vec3> nxt = sp;
              for (int iu = 0; iu < kU; ++iu) {
                const bool is_end = (iu == 0 || iu + 1 == kU);
                for (int iv = 0; iv < kV; ++iv) {
                  const size_t k = static_cast<size_t>(iu * kV + iv);
                  Vec3 sum = sp[k] * (is_end ? 6.0f : 4.0f);
                  float w = is_end ? 6.0f : 4.0f;
                  if (iu > 0)      { sum = sum + sp[static_cast<size_t>((iu - 1) * kV + iv)]; w += 1.0f; }
                  if (iu + 1 < kU) { sum = sum + sp[static_cast<size_t>((iu + 1) * kV + iv)]; w += 1.0f; }
                  if (iv > 0)      { sum = sum + sp[static_cast<size_t>(iu * kV + (iv - 1))]; w += 1.0f; }
                  if (iv + 1 < kV) { sum = sum + sp[static_cast<size_t>(iu * kV + (iv + 1))]; w += 1.0f; }
                  Vec3 q = sum * (1.0f / w);
                  if (check_bone) pelv_grid.push_clear(q, sn[k], 0.0012f);
                  nxt[k] = q;
                }
              }
              sp = std::move(nxt);
            }
            append_curved_sheet(qm, kU, kV, sp, sn, st, sm, sj, 0.30f);
            record_sheet_state(name, ta2, latin, MuscleRegionMask::HipThigh, is_apo,
                               length(p1 - p0) * 1000.0f, pcsa_cm2, 0.0f);
          };

          // High-res anatomical 3-tier teardrop/elliptical sphincter synthesizer (`kSeg=41, kRad=11`)
          // Supports anterior & posterior apex elongation so ExternalAnalSphincter seamlessly fuses into
          // PerinealBody anteriorly & AnococcygealBody posteriorly (true anatomical figure-8 continuity!)
          auto emit_perineal_sphincter = [&](const std::string& name, const char* ta2, const char* latin,
                                             const Vec3& ctr, const Vec3& axis_inf,
                                             float rx_in, float rz_in, float rx_out, float rz_out,
                                             float thick_m, float funnel_h_m, float ap_taper_boost, float pcsa_cm2) {
            constexpr int kSeg = 41, kRad = 11;
            std::vector<Vec3> sp(kSeg * kRad), sn(kSeg * kRad);
            std::vector<float> st(kSeg * kRad);
            std::vector<uint8_t> sm(kSeg * kRad, 51u), sj(kSeg * kRad, j_pv);
            const Vec3 ax = normalize(axis_inf);
            const Vec3 rt = normalize(cross({0.0f, 0.0f, 1.0f}, ax));
            const Vec3 fw = normalize(cross(ax, rt));
            for (int iu = 0; iu < kSeg; ++iu) {
              const float th = (iu == kSeg - 1) ? 0.0f : (2.0f * kPi * static_cast<float>(iu) / static_cast<float>(kSeg - 1));
              const float cth = std::cos(th), sth = std::sin(th);
              // Elliptical anteroposterior decussation peaks at th = +pi/2 (PerinealBody) & -pi/2 (Anococcygeal)
              const float ap_peak = std::pow(std::fabs(sth), 3.0f);
              for (int iv = 0; iv < kRad; ++iv) {
                const float fr = static_cast<float>(iv) / static_cast<float>(kRad - 1);
                const float rx = (rx_in + (rx_out - rx_in) * fr) * (1.0f - 0.16f * ap_taper_boost * ap_peak * fr);
                const float rz = (rz_in + (rz_out - rz_in) * fr) * (1.0f + ap_taper_boost * ap_peak * fr);
                // Smooth 3-tier funnel profile (deep -> superficial -> subcutaneous collar)
                const float tier_wave = 0.00055f * std::sin(3.0f * kPi * fr) * h_scale;
                const float lift = -funnel_h_m * (1.0f - fr) * 0.62f + 0.0018f * std::sin(kPi * fr) * h_scale + tier_wave;
                const size_t k = static_cast<size_t>(iu * kRad + iv);
                sp[k] = ctr + rt * (cth * rx) + fw * (sth * rz) + ax * lift;
                sn[k] = normalize(ax + rt * (0.28f * cth * (fr - 0.5f)) + fw * (0.28f * sth * (fr - 0.5f)));
                st[k] = thick_m * (0.32f + 0.68f * std::sin(kPi * fr)) * (1.0f - 0.25f * ap_peak * fr);
                const float tw = 0.58f * ap_peak * std::clamp((fr - 0.55f) / 0.45f, 0.0f, 1.0f);
                sm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 44.0f)));
              }
            }
            append_curved_sheet(qm, kSeg, kRad, sp, sn, st, sm, sj, 0.42f, nullptr, nullptr, true);
            record_sheet_state(name, ta2, latin, MuscleRegionMask::HipThigh, false,
                               2.0f * kPi * 0.5f * (rx_in + rx_out) * 1000.0f, pcsa_cm2, 0.0f);
          };

          const Vec3 outlet_inf = normalize({0.0f, -0.94f, -0.34f});

          // --- LAYER 1 (Superficial Perineal Outlet) ---
          // 1. Sculpted Fibromuscular PerinealBody (TA2:2482 — central septum dividing vagina/bulb from anus!)
          emit_perineal_strap("PerinealBody", "TA2:2482", "Corpus perineale (Centrum perinei)",
                              pb_c + Vec3{-0.0115f * h_scale, 0.0f, 0.0f},
                              pb_c + Vec3{+0.0115f * h_scale, 0.0f, 0.0f},
                              pb_c + Vec3{0.0f, 0.0018f * h_scale, 0.0010f * h_scale},
                              outlet_inf,
                              0.0100f * h_scale, 0.0155f * h_scale, 0.0100f * h_scale,
                              0.0054f * global_rad_scale, 95u, true, 0.9f, false);

          // 2. 3-Tier Teardrop ExternalAnalSphincter (TA2:2478 — anteriorly fused to PerinealBody, posteriorly to Anococcygeal!)
          const float anal_ap = std::clamp(length(pb_c - coc_tip) * 0.29f, 0.0135f * h_scale, 0.0195f * h_scale);
          emit_perineal_sphincter("ExternalAnalSphincter", "TA2:2478", "Musculus sphincter ani externus",
                                  anus_c, outlet_inf,
                                  0.0056f * h_scale, 0.0068f * h_scale,
                                  anal_ap * 0.84f, anal_ap * 1.06f,
                                  0.0038f * global_rad_scale, 0.0105f * h_scale, 0.38f, 1.85f);

          // 3. AnococcygealBody (TA2:2480 — posterior fibromuscular raphe fusing anus + Puborectalis to Coccyx!)
          const Vec3 anus_post = anus_c + Vec3{0.0f, 0.0022f * h_scale, -anal_ap * 0.52f};
          const Vec3 ac_mid = lerp3(anus_post, coc_tip, 0.48f) + Vec3{0.0f, 0.0020f * h_scale, 0.0f};
          emit_perineal_strap("AnococcygealBody", "TA2:2480", "Corpus anococcygeum (Ligamentum anococcygeum)",
                              anus_post, coc_tip, ac_mid,
                              normalize({0.0f, -0.78f, -0.62f}),
                              0.0185f * h_scale, 0.0210f * h_scale, 0.0115f * h_scale,
                              0.0052f * global_rad_scale, 95u, true, 0.6f, false);

          // --- LAYER 2 (Intermediate / Urogenital Diaphragm, +7.2 mm cranial to Layer 1 -> ZERO overlap!) ---
          // 4. ExternalUrethralSphincter (TA2:2486 — cranial retropubic striated collar!)
          const float ur_in  = (0.0040f - 0.0009f * w_sex) * h_scale;
          const float ur_out = (0.0092f - 0.0015f * w_sex) * h_scale;
          emit_perineal_sphincter("ExternalUrethralSphincter", "TA2:2486", "Musculus sphincter urethrae externus",
                                  ureth_c, normalize({0.0f, -0.96f, 0.26f}),
                                  ur_in, ur_in, ur_out, ur_out * 1.06f,
                                  0.0028f * global_rad_scale, 0.0055f * h_scale, 0.12f, 0.75f);

          // 5. PerinealMembrane (TA2:2483 — contoured triangular fascia spanning subpubic arch cleanly!)
          if (opts.include_fasciae) {
            for (int si = 0; si < 2; ++si) {
              const float s = (si == 0) ? 1.0f : -1.0f;
              const char* suf = (si == 0) ? "_L" : "_R";
              const Vec3 r_pt  = ram_lr[static_cast<size_t>(si)];
              const Vec3 it_pt = it_lr[static_cast<size_t>(si)];
              const float hiatus_x = (0.0155f * (1.0f - w_sex) + 0.0046f * w_sex) * h_scale;
              constexpr int kMU = 15, kMV = 11;
              std::vector<Vec3> mp(kMU * kMV), mn(kMU * kMV);
              std::vector<float> mt(kMU * kMV, 0.0014f * h_scale);
              std::vector<uint8_t> mm(kMU * kMV, 93u);
              std::vector<uint8_t> mj(kMU * kMV, j_pv);
              const Vec3 lat_post = lerp3(it_pt, r_pt, 0.32f) + Vec3{-s * 0.0035f * h_scale, 0.0075f * h_scale, 0.002f};
              const Vec3 lat_ant  = pub_inf + Vec3{s * 0.0075f * h_scale, 0.0070f * h_scale, -0.008f * h_scale};
              const Vec3 lat_mid  = r_pt + Vec3{-s * 0.0055f * h_scale, 0.0072f * h_scale, 0.001f};
              for (int iu = 0; iu < kMU; ++iu) {
                const float fu = static_cast<float>(iu) / static_cast<float>(kMU - 1);
                const float om = 1.0f - fu;
                const Vec3 lat_edge = lat_post * (om * om) + lat_mid * (2.0f * om * fu) + lat_ant * (fu * fu);
                const float h_env = std::sin(kPi * fu);
                const Vec3 med_edge = lerp3(pb_c + Vec3{s * 0.0035f * h_scale, 0.0072f * h_scale, 0.002f * h_scale},
                                            pub_inf + Vec3{s * 0.0028f * h_scale, 0.0070f * h_scale, -0.011f * h_scale}, fu) +
                                      Vec3{s * hiatus_x * h_env, 0.0f, 0.0f};
                for (int iv = 0; iv < kMV; ++iv) {
                  const float fv = static_cast<float>(iv) / static_cast<float>(kMV - 1);
                  const size_t k = static_cast<size_t>(iu * kMV + iv);
                  Vec3 q = lerp3(med_edge, lat_edge, fv);
                  q.y += 0.0012f * std::sin(kPi * fv) * h_scale;
                  const Vec3 n_est = normalize({-s * 0.16f, -0.97f, 0.12f});
                  if (iv + 1 < kMV) pelv_grid.push_clear(q, n_est, 0.0009f);
                  mp[k] = q;
                  mn[k] = n_est;
                  mt[k] = (0.0010f + 0.0006f * std::sin(kPi * fu) * std::sin(kPi * fv)) * h_scale;
                }
              }
              append_curved_sheet(qm, kMU, kMV, mp, mn, mt, mm, mj, 0.25f);
              record_sheet_state(std::string("PerinealMembrane") + suf, "TA2:2483", "Membrana perinei",
                                 MuscleRegionMask::HipThigh, true, length(r_pt - pb_c) * 1000.0f, 0.8f, 0.0f);
            }
          }

          // --- PAIRED STRICTLY SYMMETRIC SUPERFICIAL, INTERMEDIATE & DEEP PERINEAL MUSCLES ---
          for (int si = 0; si < 2; ++si) {
            const float s = (si == 0) ? 1.0f : -1.0f;
            const char* suf = (si == 0) ? "_L" : "_R";
            const Vec3 it_pt  = (si == 0)
                                    ? (it_raw_l.valid ? lerp3(it_lr[0], it_raw_l.pos, 0.45f) : it_lr[0])
                                    : (it_raw_r.valid ? lerp3(it_lr[1], it_raw_r.pos, 0.45f) : it_lr[1]);
            const Vec3 ram_pt = ram_lr[static_cast<size_t>(si)];

            // 6. SuperficialTransversePerineal (TA2:2491: flared muscular band from medial ischial tuberosity -> PerinealBody!)
            const Vec3 stp_o = it_pt + Vec3{-s * 0.0006f * h_scale, 0.0020f * h_scale, 0.0015f * h_scale};
            const Vec3 stp_i = pb_c  + Vec3{ s * 0.0025f * h_scale, -0.0008f * h_scale, 0.0f};
            const Vec3 stp_m = lerp3(stp_o, stp_i, 0.50f) + Vec3{0.0f, -0.0014f * h_scale, 0.0025f * h_scale};
            emit_perineal_strap(std::string("SuperficialTransversePerineal") + suf, "TA2:2491",
                                "Musculus transversus perinei superficialis",
                                stp_o, stp_i, stp_m, outlet_inf,
                                0.0075f * h_scale, 0.0098f * h_scale, 0.0115f * h_scale,
                                0.0030f * global_rad_scale, 51u, false, 0.65f, true);

            // 7. DeepTransversePerineal (TA2:2485: broad trapezoidal cranial muscular sheet behind PerinealMembrane!)
            const Vec3 dtp_o = lerp3(it_pt, ram_pt, 0.28f) + Vec3{-s * 0.0008f * h_scale, 0.0080f * h_scale, 0.0020f * h_scale};
            const Vec3 dtp_i = pb_c + Vec3{s * 0.0025f * h_scale, 0.0076f * h_scale, 0.0022f * h_scale};
            emit_perineal_strap(std::string("DeepTransversePerineal") + suf, "TA2:2485",
                                "Musculus transversus perinei profundus",
                                dtp_o, dtp_i,
                                lerp3(dtp_o, dtp_i, 0.50f) + Vec3{0.0f, 0.0014f * h_scale, 0.0025f * h_scale},
                                outlet_inf,
                                0.0115f * h_scale, 0.0130f * h_scale, 0.0120f * h_scale,
                                0.0028f * global_rad_scale, 51u, false, 0.75f, true);

            // 8. Bulbospongiosus (TA2:2490 — TRUE SEXUAL DIMORPHISM via `w_sex`, cleanly medial of Ischiocavernosus!)
            //    Female (`w_sex=0`): wide gracefully curved crescent embracing the vaginal vestibule cleanly!
            //    Male   (`w_sex=1`): broad symmetric pennate halves converging along pearly central raphe!
            const float bs_arch_x = (0.0170f * (1.0f - w_sex) + 0.0062f * w_sex) * h_scale;
            const Vec3 bs_orig = pb_c + Vec3{s * (0.0040f - 0.0012f * w_sex) * h_scale, -0.0010f * h_scale, 0.0045f * h_scale};
            const Vec3 bs_ins  = pub_inf + Vec3{s * (0.0052f - 0.0022f * w_sex) * h_scale, -0.0028f * h_scale, -0.0065f * h_scale};
            const Vec3 bs_mid  = lerp3(bs_orig, bs_ins, 0.48f) +
                                 Vec3{s * bs_arch_x, -0.0032f * h_scale, 0.0005f * h_scale};
            emit_perineal_strap(std::string("Bulbospongiosus") + suf, "TA2:2490",
                                "Musculus bulbospongiosus",
                                bs_orig, bs_ins, bs_mid,
                                normalize({s * 0.22f * (1.0f - 0.5f * w_sex), -0.95f, 0.16f}),
                                0.0092f * h_scale, (0.0115f + 0.0022f * w_sex) * h_scale, 0.0046f * h_scale,
                                0.0034f * global_rad_scale, 51u, false, 1.15f, true, (w_sex > 0.5f), s);

            // 9. Ischiocavernosus (TA2:2489 — strictly hugging MEDIAL-INFERIOR ischiopubic ramus, ZERO bone piercing,
            //    and separated cleanly lateral from Bulbospongiosus anteriorly!)
            const Vec3 ic_orig = it_pt  + Vec3{-s * 0.0020f * h_scale,  0.0002f * h_scale,  0.0020f * h_scale};
            const Vec3 ic_ins  = pub_inf + Vec3{ s * 0.0102f * h_scale, -0.0046f * h_scale, -0.0086f * h_scale};
            const Vec3 ic_mid  = ram_pt + Vec3{-s * (0.0114f + 0.0020f * w_sex) * h_scale, -0.0056f * h_scale,  0.0002f * h_scale};
            emit_perineal_strap(std::string("Ischiocavernosus") + suf, "TA2:2489",
                                "Musculus ischiocavernosus",
                                ic_orig, ic_ins, ic_mid,
                                normalize({-s * 0.54f, -0.83f, 0.14f}),
                                0.0082f * h_scale, 0.0084f * h_scale, 0.0044f * h_scale,
                                0.0030f * global_rad_scale, 51u, false, 1.10f, true);

            // 10. LAYER 3 — Puboperinealis / Pubovaginalis (TA2:2471: deep anterior levator-ani sling anchored flush
            //     on the posterior pubic body & cranial apex of PerinealBody/DeepTransversePerineal!)
            const float pv_lat = (0.0155f * (1.0f - w_sex) + 0.0078f * w_sex) * h_scale;
            const Vec3 pv_orig = pubp_lr[static_cast<size_t>(si)] + Vec3{s * 0.0025f * h_scale, 0.0018f * h_scale, -0.0012f * h_scale};
            const Vec3 pv_ins  = pb_c + Vec3{s * 0.0042f * h_scale, 0.0088f * h_scale, 0.0018f * h_scale};
            const Vec3 pv_mid  = lerp3(pv_orig, pv_ins, 0.50f) + Vec3{s * pv_lat, 0.0065f * h_scale, 0.0f};
            emit_perineal_strap(std::string("Puboperinealis") + suf, "TA2:2471",
                                "Musculus puboperinealis (pubovaginalis / puboprostaticus)",
                                pv_orig, pv_ins, pv_mid,
                                normalize({-s * 0.20f, -0.95f, -0.18f}),
                                0.0095f * h_scale, 0.0115f * h_scale, 0.0095f * h_scale,
                                0.0032f * global_rad_scale, 51u, false, 0.90f, true);

            (void)half_isch;
          }
        }
      }
    }

    // COMPLEMENT 4 (LowerLeg): Superior & Inferior Extensor Retinacula wrapping OVER distal ankle tendons!
    // Samples live anterior tendon envelope (`lm.positions`) + bone cortex with exact L/R mirroring -> ZERO shin clipping!
    if (has_muscle_region(opts.regions, MuscleRegionMask::LowerLeg) && opts.include_fasciae) {
      auto& lm = rmeshes[4];
      const size_t leg_tendon_nv = lm.positions.size() / 3u;
      auto sample_ant_ankle_z = [&](float qx, float qy, float base_z) -> float {
        float max_z = base_z;
        for (size_t i = 0; i < leg_tendon_nv; ++i) {
          const float px = lm.positions[i * 3u + 0u];
          const float py = lm.positions[i * 3u + 1u];
          const float pz = lm.positions[i * 3u + 2u];
          if (std::fabs(px - qx) < 0.014f && std::fabs(py - qy) < 0.018f) {
            max_z = std::max(max_z, pz);
          }
        }
        return max_z;
      };
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const char* suf = (si == 0) ? "_L" : "_R";
        const BoneIndex* tib = get_b(std::string("Tibia") + suf);
        const BoneIndex* fib = get_b(std::string("Fibula") + suf);
        const uint8_t j_lg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
        if (tib && fib) {
          const float ux_med = (si == 0) ? 0.14f : 0.86f;
          const float ux_lat = (si == 0) ? 0.86f : 0.14f;
          const AnchorPoint t_med = resolve_bone_anchor(tib, ux_med, 0.14f, 0.56f, {-s * 0.78f, 0.0f, 0.62f}, 0.0f);
          const AnchorPoint t_ant = resolve_bone_anchor(tib, 0.50f,  0.14f, 0.94f, { s * 0.08f, 0.0f, 0.99f}, -2.4f);
          const AnchorPoint f_lat = resolve_bone_anchor(fib, ux_lat, 0.14f, 0.52f, { s * 0.82f, 0.0f, 0.55f}, 0.0f);
          if (t_med.valid && t_ant.valid && f_lat.valid) {
            constexpr int kRU = 19, kRV = 7;
            std::vector<Vec3> rp(kRU * kRV), rn(kRU * kRV);
            std::vector<float> rt(kRU * kRV, 0.0011f * h_scale);
            std::vector<uint8_t> rm(kRU * kRV, 95u), rj(kRU * kRV, j_lg);
            const float band_h = 0.025f * h_scale;
            for (int iu = 0; iu < kRU; ++iu) {
              const float fu = static_cast<float>(iu) / static_cast<float>(kRU - 1);
              const float om = 1.0f - fu;
              const Vec3 p_mid = t_ant.pos + Vec3{0.0f, 0.0f, 0.0115f * h_scale};
              const Vec3 c_u = t_med.pos * (om * om) + p_mid * (2.0f * om * fu) + f_lat.pos * (fu * fu);
              const Vec3 n_u = normalize({s * (fu - 0.48f) * 1.45f, 0.0f, 0.82f + 0.18f * std::sin(kPi * fu)});
              const float mid_w = std::sin(kPi * fu);
              for (int iv = 0; iv < kRV; ++iv) {
                const float fv = static_cast<float>(iv) / static_cast<float>(kRV - 1);
                Vec3 q = c_u + Vec3{0.0f, (fv - 0.5f) * band_h, 0.0f};
                if (mid_w > 0.15f) {
                  const float env_z = sample_ant_ankle_z(q.x, q.y, q.z);
                  q.z = std::max(q.z, env_z + 0.0016f * mid_w * h_scale);
                }
                q = deflect_from_bone(q, tib, 0.0018f * h_scale);
                q = deflect_from_bone(q, fib, 0.0018f * h_scale);
                const size_t k = static_cast<size_t>(iu * kRV + iv);
                rp[k] = q;
                rn[k] = n_u;
                rt[k] = (0.00075f + 0.00055f * std::sin(kPi * fv)) * h_scale;
              }
            }
            for (int pass = 0; pass < 2; ++pass) {
              for (int iu = 1; iu + 1 < kRU; ++iu) {
                for (int iv = 0; iv < kRV; ++iv) {
                  const size_t k = static_cast<size_t>(iu * kRV + iv);
                  rp[k].z = 0.50f * rp[k].z + 0.25f * (rp[(iu - 1) * kRV + iv].z + rp[(iu + 1) * kRV + iv].z);
                }
              }
            }
            append_curved_sheet(lm, kRU, kRV, rp, rn, rt, rm, rj, 0.22f);
            record_sheet_state(std::string("SuperiorExtensorRetinaculum") + suf, "TA2:2674",
                               "Retinaculum musculorum extensorum superius",
                               MuscleRegionMask::LowerLeg, true, 58.0f, 1.2f, 0.0f);
          }
        }
      }
    }

    for (size_t r = 0; r < 5u; ++r) {
      if (!has_muscle_region(opts.regions, rdefs[r].mask)) continue;
      finalize_mesh_normals(rmeshes[r]);
      if (!rmeshes[r].indices.empty()) res.meshes.push_back(std::move(rmeshes[r]));
    }
    return res;
  }

  // =================================================================================================
  // 1. HEAD & NECK (`Muscles_HeadNeck`): Broad 3-slip Temporalis fan, Masseter, SCM, Splenius, Scalenus
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::HeadNeck)) {
    auto mesh = make_region_mesh("FMA:71287", "Muscles_HeadNeck");
    const BoneIndex* hd  = get_b("Head");
    const BoneIndex* jaw = get_b("Jaw");
    const BoneIndex* st  = get_b("Sternum");
    const BoneIndex* c4  = get_b("C4");
    const BoneIndex* c7  = get_b("C7");
    const BoneIndex* t2  = get_b("T2");

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const BoneIndex* clav = get_b(std::string("Clavicula") + suf);
      const BoneIndex* rib1 = get_b(std::string("Rib1") + suf);

      if (hd && jaw) {
        // 1a. Temporalis (3 flush skull-hugging slips filling the temporal fossa -> coronoid process; ZERO bunny-ear winging!)
        const AnchorPoint t_ins = resolve_bone_anchor(jaw, 0.5f + s * 0.40f, 0.78f, 0.44f, {s, 0.15f, 0.15f}, 0.8f);
        const std::array<std::tuple<const char*, float, float, float, float>, 3> temp_slips = {{
            {"TemporalisAnterior",  0.39f, 0.65f, 0.60f, 4.0f},
            {"TemporalisMiddle",    0.42f, 0.66f, 0.44f, 4.2f},
            {"TemporalisPosterior", 0.37f, 0.54f, 0.30f, 3.0f},
        }};
        for (const auto& [tnm, ux_off, uy, uz, pcsa] : temp_slips) {
          const AnchorPoint t_o = resolve_bone_anchor(hd, 0.5f + s * ux_off, uy, uz, {s, 0.14f, (uz - 0.44f)}, 0.0f);
          MuscleLoftSpec sp_t{};
          sp_t.width_origin_mm = 22.0f; sp_t.width_belly_mm = 26.0f; sp_t.width_insert_mm = 8.0f;
          sp_t.thick_belly_mm = 3.8f; sp_t.u_peak = 0.42f; sp_t.t_tendon_prox = 0.05f; sp_t.t_tendon_dist = 0.84f;
          sp_t.bow_out_mm = 0.2f; sp_t.flat_inner = 0.85f; sp_t.avoid = {hd, nullptr, nullptr, nullptr};
          sp_t.has_via1 = true;
          sp_t.via1 = bone_hug_via(hd, 0.5f + s * 0.44f, 0.48f, 0.5f * (uz + 0.44f), {s, 0.02f, (uz - 0.44f)}, 0.8f);
          sp_t.belly_joint_override = static_cast<int>(RigJointId::Cranium);
          add_muscle(mesh, std::string(tnm) + suf, "TA2:2107", "Musculus temporalis",
                     "Head", "Jaw", t_o, t_ins, side_out(s, {0.98f, 0.10f, (uz - 0.44f)}),
                     sp_t, MuscleRegionMask::HeadNeck, pcsa, 14.0f, 0.46f);
        }

        // 1b. Masseter (flush sculpted cheek mastication powerhouse: zygomatic arch -> mandibular angle!)
        const AnchorPoint m_o = resolve_bone_anchor(hd, 0.5f + s * 0.44f, 0.34f, 0.56f, {s, -0.05f, 0.35f}, 0.8f);
        const AnchorPoint m_i = resolve_bone_anchor(jaw, 0.5f + s * 0.45f, 0.18f, 0.28f, {s, -0.10f, 0.20f}, 0.8f);
        MuscleLoftSpec sp_m{};
        sp_m.width_origin_mm = 25.0f; sp_m.width_belly_mm = 30.0f; sp_m.width_insert_mm = 25.0f;
        sp_m.thick_belly_mm = 11.5f; sp_m.u_peak = 0.50f; sp_m.t_tendon_prox = 0.06f; sp_m.t_tendon_dist = 0.93f;
        sp_m.bow_out_mm = 1.8f; sp_m.flat_inner = 0.60f; sp_m.avoid = {jaw, nullptr, nullptr, nullptr};
        sp_m.belly_joint_override = static_cast<int>(RigJointId::Mandible);
        add_muscle(mesh, std::string("Masseter") + suf, "TA2:2105", "Musculus masseter",
                   "Head", "Jaw", m_o, m_i, side_out(s, {0.96f, 0.0f, 0.28f}),
                   sp_m, MuscleRegionMask::HeadNeck, 10.6f, 16.0f, 0.44f);

        // 1b2. Mimetic Facial Muscles (Frontalis brow sheet, Zygomaticus Major, Buccinator — paper-thin skull-hugging!)
        {
          const AnchorPoint fr_o = resolve_bone_anchor(hd, 0.5f + s * 0.15f, 0.82f, 0.84f, {s * 0.18f, 0.42f, 0.88f}, 0.0f);
          const AnchorPoint fr_i = resolve_bone_anchor(hd, 0.5f + s * 0.16f, 0.58f, 0.94f, {s * 0.16f, 0.10f, 0.98f}, 0.0f);
          MuscleLoftSpec sp_fr{};
          sp_fr.width_origin_mm = 20.0f; sp_fr.width_belly_mm = 26.0f; sp_fr.width_insert_mm = 22.0f;
          sp_fr.thick_belly_mm = 1.4f; sp_fr.u_peak = 0.50f; sp_fr.t_tendon_prox = 0.22f; sp_fr.t_tendon_dist = 0.94f;
          sp_fr.bow_out_mm = 0.0f; sp_fr.flat_inner = 0.92f; sp_fr.avoid = {hd, nullptr, nullptr, nullptr};
          sp_fr.has_via1 = true;
          sp_fr.via1 = bone_hug_via(hd, 0.5f + s * 0.16f, 0.70f, 0.92f, {s * 0.18f, 0.24f, 0.95f}, 0.3f);
          sp_fr.belly_joint_override = static_cast<int>(RigJointId::Cranium);
          add_muscle(mesh, std::string("Frontalis") + suf, "TA2:2058", "Musculus occipitofrontalis (venter frontalis)",
                     "Head", "Head", fr_o, fr_i, side_out(s, {0.18f, 0.24f, 0.95f}),
                     sp_fr, MuscleRegionMask::HeadNeck, 1.4f, 0.0f, 0.54f);

          const AnchorPoint zy_o = resolve_bone_anchor(hd, 0.5f + s * 0.38f, 0.36f, 0.72f, {s * 0.72f, 0.0f, 0.68f}, 0.5f);
          const AnchorPoint zy_i = resolve_bone_anchor(jaw, 0.5f + s * 0.22f, 0.50f, 0.88f, {s * 0.32f, 0.0f, 0.94f}, 0.5f);
          MuscleLoftSpec sp_zy{};
          sp_zy.width_origin_mm = 7.5f; sp_zy.width_belly_mm = 9.0f; sp_zy.width_insert_mm = 7.0f;
          sp_zy.thick_belly_mm = 3.2f; sp_zy.u_peak = 0.50f; sp_zy.t_tendon_prox = 0.06f; sp_zy.t_tendon_dist = 0.94f;
          sp_zy.bow_out_mm = 0.8f; sp_zy.flat_inner = 0.75f; sp_zy.avoid = {hd, jaw, nullptr, nullptr};
          sp_zy.belly_joint_override = static_cast<int>(RigJointId::Cranium);
          add_muscle(mesh, std::string("ZygomaticusMajor") + suf, "TA2:2084", "Musculus zygomaticus major",
                     "Head", "Jaw", zy_o, zy_i, side_out(s, {0.58f, 0.0f, 0.81f}),
                     sp_zy, MuscleRegionMask::HeadNeck, 0.9f, 0.0f, 0.42f);

          const AnchorPoint bu_o = resolve_bone_anchor(hd, 0.5f + s * 0.34f, 0.26f, 0.66f, {s * 0.82f, 0.0f, 0.56f}, 0.4f);
          const AnchorPoint bu_i = resolve_bone_anchor(jaw, 0.5f + s * 0.24f, 0.44f, 0.84f, {s * 0.45f, 0.0f, 0.88f}, 0.4f);
          MuscleLoftSpec sp_bu{};
          sp_bu.width_origin_mm = 14.0f; sp_bu.width_belly_mm = 18.0f; sp_bu.width_insert_mm = 12.0f;
          sp_bu.thick_belly_mm = 3.6f; sp_bu.u_peak = 0.50f; sp_bu.t_tendon_prox = 0.05f; sp_bu.t_tendon_dist = 0.95f;
          sp_bu.bow_out_mm = 1.0f; sp_bu.flat_inner = 0.80f; sp_bu.avoid = {jaw, nullptr, nullptr, nullptr};
          sp_bu.belly_joint_override = static_cast<int>(RigJointId::Mandible);
          add_muscle(mesh, std::string("Buccinator") + suf, "TA2:2089", "Musculus buccinator",
                     "Head", "Jaw", bu_o, bu_i, side_out(s, {0.72f, 0.0f, 0.68f}),
                     sp_bu, MuscleRegionMask::HeadNeck, 1.3f, 0.0f, 0.52f);
        }
      }

      // 1c. Sternocleidomastoid (Sternal + Clavicular sleek sculpted V-neck ribbons)
      if (hd && st) {
        const AnchorPoint scm_o = resolve_bone_anchor(st, 0.5f + s * 0.14f, 0.90f, 0.86f, {s * 0.2f, 0.2f, 1.0f}, 1.0f);
        const AnchorPoint scm_i = resolve_bone_anchor(hd, 0.5f + s * 0.36f, 0.23f, 0.30f, {s * 0.85f, -0.2f, -0.25f}, 1.0f);
        MuscleLoftSpec sp_scm{};
        sp_scm.width_origin_mm = 8.0f; sp_scm.width_belly_mm = 18.0f; sp_scm.width_insert_mm = 14.0f;
        sp_scm.thick_belly_mm = 10.0f; sp_scm.u_peak = 0.54f; sp_scm.t_tendon_prox = 0.12f; sp_scm.t_tendon_dist = 0.91f;
        sp_scm.bow_out_mm = 3.5f; sp_scm.flat_inner = 0.50f; sp_scm.avoid = {c4, c7, nullptr, nullptr};
        sp_scm.belly_joint_override = static_cast<int>(RigJointId::Cervical);
        add_muscle(mesh, std::string("SternocleidomastoidSternal") + suf, "TA2:2166", "Musculus sternocleidomastoideus (caput sternale)",
                   "Sternum", "Head", scm_o, scm_i, side_out(s, {0.72f, 0.05f, 0.68f}), sp_scm, MuscleRegionMask::HeadNeck, 4.4f, 5.0f, 0.42f);
      }
      if (hd && clav) {
        const AnchorPoint scmc_o = resolve_bone_anchor(clav, 0.24f, 0.76f, 0.65f, {0.1f, 0.6f, 0.7f}, 1.0f);
        const AnchorPoint scmc_i = resolve_bone_anchor(hd, 0.5f + s * 0.34f, 0.22f, 0.24f, {s * 0.80f, -0.2f, -0.35f}, 1.0f);
        MuscleLoftSpec sp_scmc{};
        sp_scmc.width_origin_mm = 12.0f; sp_scmc.width_belly_mm = 16.0f; sp_scmc.width_insert_mm = 12.0f;
        sp_scmc.thick_belly_mm = 8.5f; sp_scmc.u_peak = 0.52f; sp_scmc.t_tendon_prox = 0.10f; sp_scmc.t_tendon_dist = 0.91f;
        sp_scmc.bow_out_mm = 3.0f; sp_scmc.flat_inner = 0.50f; sp_scmc.avoid = {c4, nullptr, nullptr, nullptr};
        sp_scmc.belly_joint_override = static_cast<int>(RigJointId::Cervical);
        add_muscle(mesh, std::string("SternocleidomastoidClavicular") + suf, "TA2:2166", "Musculus sternocleidomastoideus (caput claviculare)",
                   std::string("Clavicula") + suf, "Head", scmc_o, scmc_i, side_out(s, {0.82f, 0.05f, 0.55f}), sp_scmc, MuscleRegionMask::HeadNeck, 3.2f, 6.0f, 0.44f);
      }
      if (hd && (t2 || c7)) {
        const BoneIndex* sp_orig = t2 ? t2 : c7;
        const AnchorPoint spl_o = resolve_bone_anchor(sp_orig, 0.5f + s * 0.08f, 0.52f, 0.12f, {s * 0.2f, 0.0f, -1.0f}, 1.0f);
        const AnchorPoint spl_i = resolve_bone_anchor(hd, 0.5f + s * 0.24f, 0.24f, 0.14f, {s * 0.45f, -0.2f, -0.88f}, 1.0f);
        MuscleLoftSpec sp_spl{};
        sp_spl.width_origin_mm = 14.0f; sp_spl.width_belly_mm = 22.0f; sp_spl.width_insert_mm = 18.0f;
        sp_spl.thick_belly_mm = 10.5f; sp_spl.u_peak = 0.54f; sp_spl.t_tendon_prox = 0.08f; sp_spl.t_tendon_dist = 0.91f;
        sp_spl.bow_out_mm = 4.0f; sp_spl.avoid = {c4, c7, nullptr, nullptr};
        sp_spl.belly_joint_override = static_cast<int>(RigJointId::Cervical);
        add_muscle(mesh, std::string("SpleniusCapitis") + suf, "TA2:2261", "Musculus splenius capitis",
                   sp_orig->mesh->name, "Head", spl_o, spl_i, side_out(s, {0.35f, 0.0f, -0.92f}), sp_spl, MuscleRegionMask::HeadNeck, 4.6f, 6.0f, 0.64f);
      }
      if (c4 && rib1) {
        const AnchorPoint sc_o = resolve_bone_anchor(c4, 0.5f + s * 0.46f, 0.50f, 0.50f, {s, 0.0f, 0.25f}, 1.0f);
        const AnchorPoint sc_i = resolve_bone_anchor(rib1, 0.62f, 0.86f, 0.58f, {0.4f, 0.8f, 0.2f}, 1.0f);
        MuscleLoftSpec sp_sc{};
        sp_sc.width_origin_mm = 10.0f; sp_sc.width_belly_mm = 15.0f; sp_sc.width_insert_mm = 10.0f;
        sp_sc.thick_belly_mm = 8.5f; sp_sc.u_peak = 0.50f; sp_sc.t_tendon_prox = 0.08f; sp_sc.t_tendon_dist = 0.90f;
        sp_sc.bow_out_mm = 2.0f;
        sp_sc.belly_joint_override = static_cast<int>(RigJointId::Cervical);
        add_muscle(mesh, std::string("Scalenus") + suf, "TA2:2174", "Musculus scalenus medius",
                   "C4", std::string("Rib1") + suf, sc_o, sc_i, side_out(s, {0.92f, 0.1f, 0.35f}), sp_sc, MuscleRegionMask::HeadNeck, 2.8f, 8.0f, 0.58f);
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }

  // =================================================================================================
  // 2. TRUNK & CORE (`Muscles_TrunkCore`): Broad 5-band Pectoralis fan, continuous inscribed Rectus Abdominis
  //    + Linea Alba, 3-band External Oblique, 4-band kite Trapezius, 3-band rib-hugging Latissimus Dorsi,
  //    Erector Spinae, Thoracolumbar Fascia
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::TrunkCore)) {
    auto mesh = make_region_mesh("FMA:71290", "Muscles_TrunkCore");
    const BoneIndex* hd  = get_b("Head");
    const BoneIndex* c5  = get_b("C5");
    const BoneIndex* st  = get_b("Sternum");
    const BoneIndex* xip = get_b_fb("XiphoidProcess", "Sternum");
    const BoneIndex* t1  = get_b("T1");
    const BoneIndex* t4  = get_b("T4");
    const BoneIndex* t7  = get_b("T7");
    const BoneIndex* t10 = get_b("T10");
    const BoneIndex* t11 = get_b("T11");
    const BoneIndex* l3  = get_b("L3");
    const BoneIndex* sac = get_b("Sacrum");
    const BoneIndex* pel_l = get_b("Pelvis_L");
    const BoneIndex* pel_r = get_b("Pelvis_R");

    // 2a. Midline Linea Alba (narrow silvery aponeurosis strip connecting Xiphoid -> Pubic Symphysis)
    if (xip && pel_l && pel_r) {
      const AnchorPoint la_o = resolve_bone_anchor(xip, 0.50f, 0.12f, 0.85f, {0.0f, -0.1f, 1.0f}, 0.6f);
      const AnchorPoint pl_p = resolve_bone_anchor(pel_l, 0.04f, 0.24f, 0.94f, {0.0f, 0.1f, 1.0f}, 0.6f);
      const AnchorPoint pr_p = resolve_bone_anchor(pel_r, 0.04f, 0.24f, 0.94f, {0.0f, 0.1f, 1.0f}, 0.6f);
      AnchorPoint la_i = pl_p;
      la_i.pos = (pl_p.pos + pr_p.pos) * 0.5f;
      la_i.normal = {0.0f, 0.0f, 1.0f};
      MuscleLoftSpec sp_la{};
      sp_la.width_origin_mm = 11.0f; sp_la.width_belly_mm = 13.0f; sp_la.width_insert_mm = 7.5f;
      sp_la.thick_belly_mm = 4.0f; sp_la.u_peak = 0.45f; sp_la.bow_out_mm = 5.5f;
      sp_la.is_aponeurosis = true; sp_la.flat_inner = 0.85f;
      sp_la.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
      add_muscle(mesh, "LineaAlba", "TA2:2372", "Linea alba",
                 xip->mesh->name, "Pelvis_L", la_o, la_i, {0.0f, 0.0f, 1.0f}, sp_la, MuscleRegionMask::TrunkCore, 1.8f, 0.0f, 1.0f);
    }

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const BoneIndex* clav = get_b(std::string("Clavicula") + suf);
      const BoneIndex* scap = get_b(std::string("Scapula") + suf);
      const BoneIndex* hum  = get_b(std::string("Humerus") + suf);
      const BoneIndex* pel  = get_b(std::string("Pelvis") + suf);
      const BoneIndex* rib2 = get_b(std::string("Rib2") + suf);
      const BoneIndex* rib3 = get_b(std::string("Rib3") + suf);
      const BoneIndex* rib4 = get_b(std::string("Rib4") + suf);
      const BoneIndex* rib5 = get_b(std::string("Rib5") + suf);
      const BoneIndex* rib6 = get_b(std::string("Rib6") + suf);
      const BoneIndex* rib7 = get_b(std::string("Rib7") + suf);
      const BoneIndex* rib8 = get_b(std::string("Rib8") + suf);
      const BoneIndex* rib9 = get_b(std::string("Rib9") + suf);

      // 2b. Pectoralis Major (4 broad flat overlapping sculpted fan sheets -> ZERO gaps, ZERO hot-dog sausages!)
      if (hum && st) {
        const AnchorPoint pec_i1 = resolve_bone_anchor(hum, 0.46f, 0.78f, 0.74f, {0.15f, 0.0f, 0.98f}, 0.6f);
        const AnchorPoint pec_i2 = resolve_bone_anchor(hum, 0.46f, 0.80f, 0.72f, {0.15f, 0.0f, 0.98f}, 0.6f);
        const AnchorPoint pec_i3 = resolve_bone_anchor(hum, 0.45f, 0.82f, 0.70f, {0.15f, 0.0f, 0.98f}, 0.6f);

        if (clav) {
          const AnchorPoint pc_o = resolve_bone_anchor(clav, 0.28f, 0.36f, 0.88f, {0.0f, -0.15f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_pc{};
          sp_pc.width_origin_mm = 42.0f; sp_pc.width_belly_mm = 44.0f; sp_pc.width_insert_mm = 15.0f;
          sp_pc.thick_belly_mm = 8.8f; sp_pc.u_peak = 0.42f; sp_pc.t_tendon_prox = 0.04f; sp_pc.t_tendon_dist = 0.88f;
          sp_pc.bow_out_mm = 2.0f; sp_pc.flat_inner = 0.78f; sp_pc.avoid = {rib2, rib3, clav, nullptr};
          sp_pc.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("PectoralisMajorClavicular") + suf, "TA2:2324", "Musculus pectoralis major (pars clavicularis)",
                     std::string("Clavicula") + suf, std::string("Humerus") + suf, pc_o, pec_i1,
                     side_out(s, {0.25f, 0.10f, 0.96f}), sp_pc, MuscleRegionMask::TrunkCore, 7.2f, 14.0f, 0.42f);
        }

        // Upper Sternocostal band (manubrium/body junction -> humerus)
        {
          const AnchorPoint ps1_o = resolve_bone_anchor(st, 0.5f + s * 0.22f, 0.70f, 0.90f, {s * 0.08f, 0.0f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_ps{};
          sp_ps.width_origin_mm = 46.0f; sp_ps.width_belly_mm = 54.0f; sp_ps.width_insert_mm = 17.0f;
          sp_ps.thick_belly_mm = 10.2f; sp_ps.u_peak = 0.40f; sp_ps.t_tendon_prox = 0.04f; sp_ps.t_tendon_dist = 0.88f;
          sp_ps.bow_out_mm = 2.4f; sp_ps.flat_inner = 0.78f; sp_ps.avoid = {rib3, rib4, nullptr, nullptr};
          if (rib3) {
            sp_ps.has_via1 = true;
            sp_ps.via1 = bone_hug_via(rib3, 0.54f, 0.50f, 0.92f, {0.25f, 0.0f, 0.96f}, 5.5f);
          }
          sp_ps.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("PectoralisMajorUpperSternal") + suf, "TA2:2325", "Musculus pectoralis major (pars sternocostalis superior)",
                     "Sternum", std::string("Humerus") + suf, ps1_o, pec_i2,
                     side_out(s, {0.25f, 0.0f, 0.97f}), sp_ps, MuscleRegionMask::TrunkCore, 7.6f, 16.0f, 0.40f);
        }
        // Lower Sternocostal band (mid/lower sternum -> hugs Rib 4/5 -> twists smoothly into humerus)
        {
          const AnchorPoint ps2_o = resolve_bone_anchor(st, 0.5f + s * 0.24f, 0.38f, 0.90f, {s * 0.08f, 0.0f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_ps2{};
          sp_ps2.width_origin_mm = 48.0f; sp_ps2.width_belly_mm = 56.0f; sp_ps2.width_insert_mm = 17.0f;
          sp_ps2.thick_belly_mm = 10.2f; sp_ps2.u_peak = 0.38f; sp_ps2.t_tendon_prox = 0.04f; sp_ps2.t_tendon_dist = 0.88f;
          sp_ps2.bow_out_mm = 2.0f; sp_ps2.flat_inner = 0.78f; sp_ps2.avoid = {rib4, rib5, nullptr, nullptr};
          if (rib4) {
            sp_ps2.has_via1 = true;
            sp_ps2.via1 = bone_hug_via(rib4, 0.60f, 0.48f, 0.90f, {0.35f, 0.0f, 0.94f}, 5.8f);
          }
          sp_ps2.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("PectoralisMajorLowerSternal") + suf, "TA2:2325", "Musculus pectoralis major (pars sternocostalis inferior)",
                     "Sternum", std::string("Humerus") + suf, ps2_o, pec_i3,
                     side_out(s, {0.30f, -0.05f, 0.95f}), sp_ps2, MuscleRegionMask::TrunkCore, 7.4f, 16.0f, 0.40f);
        }
        // Abdominal/Costal head (Rib 6 margin -> wraps smoothly up into anterior axillary fold!)
        {
          const AnchorPoint pa_o = rib6
              ? resolve_bone_anchor(rib6, 0.16f, 0.45f, 0.96f, {0.10f, -0.1f, 0.99f}, 0.8f)
              : resolve_bone_anchor(st, 0.5f + s * 0.30f, 0.14f, 0.88f, {s * 0.15f, -0.1f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_pa{};
          sp_pa.width_origin_mm = 42.0f; sp_pa.width_belly_mm = 48.0f; sp_pa.width_insert_mm = 16.0f;
          sp_pa.thick_belly_mm = 8.8f; sp_pa.u_peak = 0.38f; sp_pa.t_tendon_prox = 0.05f; sp_pa.t_tendon_dist = 0.88f;
          sp_pa.bow_out_mm = 1.6f; sp_pa.flat_inner = 0.78f; sp_pa.avoid = {rib5, rib6, rib4, nullptr};
          if (rib5) {
            sp_pa.has_via1 = true;
            sp_pa.via1 = bone_hug_via(rib5, 0.70f, 0.50f, 0.86f, {0.46f, 0.0f, 0.88f}, 5.5f);
          }
          sp_pa.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("PectoralisMajorAbdominal") + suf, "TA2:2326", "Musculus pectoralis major (pars abdominalis)",
                     rib6 ? rib6->mesh->name : "Sternum", std::string("Humerus") + suf, pa_o, pec_i3,
                     side_out(s, {0.36f, -0.08f, 0.92f}), sp_pa, MuscleRegionMask::TrunkCore, 6.4f, 18.0f, 0.40f);
        }
      }

      // 2c. Serratus Anterior (2 tight rib-hugging lateral costal slips under scapula)
      if (scap && rib4 && rib7) {
        const AnchorPoint sa1_o = resolve_bone_anchor(rib4, 0.88f, 0.45f, 0.64f, {0.85f, 0.0f, 0.45f}, 1.0f);
        const AnchorPoint sa1_i = resolve_bone_anchor(scap, 0.14f, 0.42f, 0.48f, {-0.4f, 0.0f, 0.6f}, 1.0f);
        MuscleLoftSpec sp_sa{};
        sp_sa.width_origin_mm = 24.0f; sp_sa.width_belly_mm = 30.0f; sp_sa.width_insert_mm = 24.0f;
        sp_sa.thick_belly_mm = 8.0f; sp_sa.u_peak = 0.48f; sp_sa.t_tendon_prox = 0.05f; sp_sa.t_tendon_dist = 0.92f;
        sp_sa.bow_out_mm = 3.5f; sp_sa.flat_inner = 0.36f; sp_sa.avoid = {rib4, rib5, rib6, nullptr};
        sp_sa.belly_joint_override = static_cast<int>(RigJointId::Thorax);
        add_muscle(mesh, std::string("SerratusAnteriorUpper") + suf, "TA2:2331", "Musculus serratus anterior (pars media)",
                   std::string("Rib4") + suf, std::string("Scapula") + suf, sa1_o, sa1_i,
                   side_out(s, {0.96f, 0.0f, 0.15f}), sp_sa, MuscleRegionMask::TrunkCore, 5.4f, 6.0f, 0.56f);

        const AnchorPoint sa2_o = resolve_bone_anchor(rib7, 0.88f, 0.45f, 0.66f, {0.85f, 0.0f, 0.45f}, 1.0f);
        const AnchorPoint sa2_i = resolve_bone_anchor(scap, 0.28f, 0.12f, 0.45f, {0.1f, -0.3f, 0.6f}, 1.0f);
        sp_sa.avoid = {rib6, rib7, rib5, nullptr};
        add_muscle(mesh, std::string("SerratusAnteriorLower") + suf, "TA2:2331", "Musculus serratus anterior (pars inferior)",
                   std::string("Rib7") + suf, std::string("Scapula") + suf, sa2_o, sa2_i,
                   side_out(s, {0.95f, -0.1f, 0.18f}), sp_sa, MuscleRegionMask::TrunkCore, 6.2f, 6.0f, 0.58f);
      }

      // 2d. Rectus Abdominis (ONE continuous midline-flanking sculpted strap with anatomical tendinous inscriptions!)
      if (st && pel) {
        const AnchorPoint ra_o = resolve_bone_anchor(st, 0.5f + s * 0.48f, 0.10f, 0.90f, {s * 0.1f, 0.0f, 1.0f}, 0.8f);
        AnchorPoint ra_o_adj = ra_o;
        ra_o_adj.pos.x = st->center.x + s * 0.032f;  // Flanking Linea Alba seamlessly with zero spine gap!
        const AnchorPoint ra_i = resolve_bone_anchor(pel, 0.08f, 0.24f, 0.95f, {0.0f, 0.1f, 1.0f}, 0.8f);
        AnchorPoint ra_i_adj = ra_i;
        ra_i_adj.pos.x = st->center.x + s * 0.022f;

        MuscleLoftSpec sp_ra{};
        sp_ra.width_origin_mm = 50.0f; sp_ra.width_belly_mm = 52.0f; sp_ra.width_insert_mm = 26.0f;
        sp_ra.thick_belly_mm = 13.5f; sp_ra.u_peak = 0.42f; sp_ra.t_tendon_prox = 0.06f; sp_ra.t_tendon_dist = 0.90f;
        sp_ra.bow_out_mm = 7.0f; sp_ra.flat_inner = 0.45f; sp_ra.rectus_inscriptions = true;
        sp_ra.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
        add_muscle(mesh, std::string("RectusAbdominis") + suf, "TA2:2366", "Musculus rectus abdominis",
                   "Sternum", std::string("Pelvis") + suf, ra_o_adj, ra_i_adj,
                   side_out(s, {0.10f, 0.0f, 0.99f}), sp_ra, MuscleRegionMask::TrunkCore, 12.0f, 2.0f, 0.48f);
      }

      // 2e. External Oblique (3 broad overlapping flat flank sheets closing the anterolateral waist!)
      if (pel && rib6 && rib8 && rib9) {
        const AnchorPoint eo1_o = resolve_bone_anchor(rib6, 0.72f, 0.35f, 0.84f, {0.52f, 0.0f, 0.85f}, 1.0f);
        const AnchorPoint eo1_i = resolve_bone_anchor(pel, 0.64f, 0.66f, 0.86f, {0.42f, 0.1f, 0.90f}, 1.0f);
        MuscleLoftSpec sp_eo{};
        sp_eo.width_origin_mm = 46.0f; sp_eo.width_belly_mm = 52.0f; sp_eo.width_insert_mm = 42.0f;
        sp_eo.thick_belly_mm = 10.0f; sp_eo.u_peak = 0.46f; sp_eo.t_tendon_prox = 0.05f; sp_eo.t_tendon_dist = 0.82f;
        sp_eo.bow_out_mm = 4.5f; sp_eo.flat_inner = 0.40f; sp_eo.avoid = {rib7, rib8, nullptr, nullptr};
        sp_eo.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
        add_muscle(mesh, std::string("ExternalObliqueAnterior") + suf, "TA2:2368", "Musculus obliquus externus abdominis (pars anterior)",
                   std::string("Rib6") + suf, std::string("Pelvis") + suf, eo1_o, eo1_i,
                   side_out(s, {0.55f, 0.0f, 0.83f}), sp_eo, MuscleRegionMask::TrunkCore, 5.2f, 8.0f, 0.54f);

        const AnchorPoint eo2_o = resolve_bone_anchor(rib8, 0.86f, 0.40f, 0.64f, {0.82f, 0.0f, 0.56f}, 1.0f);
        const AnchorPoint eo2_i = resolve_bone_anchor(pel, 0.82f, 0.80f, 0.72f, {0.75f, 0.2f, 0.62f}, 1.0f);
        sp_eo.width_belly_mm = 50.0f; sp_eo.avoid = {rib8, rib9, nullptr, nullptr};
        add_muscle(mesh, std::string("ExternalObliqueMid") + suf, "TA2:2368", "Musculus obliquus externus abdominis (pars intermedia)",
                   std::string("Rib8") + suf, std::string("Pelvis") + suf, eo2_o, eo2_i,
                   side_out(s, {0.84f, 0.0f, 0.54f}), sp_eo, MuscleRegionMask::TrunkCore, 5.0f, 8.0f, 0.54f);

        const AnchorPoint eo3_o = resolve_bone_anchor(rib9, 0.92f, 0.44f, 0.40f, {0.98f, 0.0f, 0.12f}, 1.0f);
        const AnchorPoint eo3_i = resolve_bone_anchor(pel, 0.92f, 0.88f, 0.46f, {0.96f, 0.2f, 0.12f}, 1.0f);
        sp_eo.width_belly_mm = 46.0f; sp_eo.bow_out_mm = 3.5f;
        add_muscle(mesh, std::string("ExternalObliqueLateral") + suf, "TA2:2368", "Musculus obliquus externus abdominis (pars lateralis)",
                   std::string("Rib9") + suf, std::string("Pelvis") + suf, eo3_o, eo3_i,
                   side_out(s, {0.98f, 0.0f, 0.10f}), sp_eo, MuscleRegionMask::TrunkCore, 4.4f, 8.0f, 0.54f);
      }

      // 2f. Trapezius (4 anatomically contoured sheets with concave cervical swoop -> ZERO Dracula bat-wings!)
      if (scap) {
        const BoneIndex* c7_tr = get_b("C7");
        if (hd && clav) {
          const AnchorPoint tu_o = resolve_bone_anchor(hd, 0.5f + s * 0.09f, 0.18f, 0.10f, {s * 0.14f, -0.1f, -0.98f}, 0.6f);
          const AnchorPoint tu_i = resolve_bone_anchor(clav, 0.76f, 0.70f, 0.22f, {0.18f, 0.68f, -0.68f}, 0.6f);
          MuscleLoftSpec sp_tu{};
          sp_tu.width_origin_mm = 15.0f; sp_tu.width_belly_mm = 25.0f; sp_tu.width_insert_mm = 22.0f;
          sp_tu.thick_belly_mm = 7.8f; sp_tu.u_peak = 0.62f; sp_tu.t_tendon_prox = 0.06f; sp_tu.t_tendon_dist = 0.92f;
          sp_tu.bow_out_mm = 1.2f; sp_tu.flat_inner = 0.68f;
          if (c7_tr || c5) {
            const BoneIndex* c_ref = c7_tr ? c7_tr : c5;
            sp_tu.has_via1 = true;
            // Tuck inward tightly along posterolateral neck base to form real concave human neck-shoulder curve!
            sp_tu.via1 = bone_hug_via(c_ref, 0.5f + s * 0.68f, 0.52f, 0.26f, {s * 0.52f, 0.18f, -0.82f}, 11.0f);
          }
          sp_tu.belly_joint_override = static_cast<int>(RigJointId::Cervical);
          add_muscle(mesh, std::string("TrapeziusUpper") + suf, "TA2:2253", "Musculus trapezius (pars descendens)",
                     "Head", std::string("Clavicula") + suf, tu_o, tu_i,
                     side_out(s, {0.28f, 0.35f, -0.89f}), sp_tu, MuscleRegionMask::TrunkCore, 5.4f, 6.0f, 0.58f);
        }
        if (c5 && scap) {
          const AnchorPoint tc_o = resolve_bone_anchor(c5, 0.5f + s * 0.07f, 0.50f, 0.10f, {s * 0.12f, 0.0f, -0.98f}, 0.6f);
          const AnchorPoint tc_i = resolve_bone_anchor(scap, 0.86f, 0.88f, 0.22f, {0.35f, 0.45f, -0.82f}, 0.6f);
          MuscleLoftSpec sp_tc{};
          sp_tc.width_origin_mm = 26.0f; sp_tc.width_belly_mm = 38.0f; sp_tc.width_insert_mm = 24.0f;
          sp_tc.thick_belly_mm = 8.2f; sp_tc.u_peak = 0.52f; sp_tc.t_tendon_prox = 0.06f; sp_tc.t_tendon_dist = 0.92f;
          sp_tc.bow_out_mm = 1.6f; sp_tc.flat_inner = 0.68f;
          if (c7_tr) {
            sp_tc.has_via1 = true;
            sp_tc.via1 = bone_hug_via(c7_tr, 0.5f + s * 0.55f, 0.42f, 0.16f, {s * 0.32f, 0.10f, -0.94f}, 12.0f);
          }
          sp_tc.belly_joint_override = static_cast<int>(RigJointId::Cervical);
          add_muscle(mesh, std::string("TrapeziusCervical") + suf, "TA2:2253", "Musculus trapezius (pars cervicalis)",
                     "C5", std::string("Scapula") + suf, tc_o, tc_i,
                     side_out(s, {0.20f, 0.22f, -0.95f}), sp_tc, MuscleRegionMask::TrunkCore, 4.4f, 5.0f, 0.58f);
        }
        if (t1 && t4) {
          const AnchorPoint tm_o = resolve_bone_anchor(t1, 0.5f + s * 0.08f, 0.50f, 0.08f, {s * 0.1f, 0.0f, -1.0f}, 0.8f);
          const AnchorPoint tm_i = resolve_bone_anchor(scap, 0.78f, 0.82f, 0.16f, {0.2f, 0.22f, -0.95f}, 0.8f);
          MuscleLoftSpec sp_tm{};
          sp_tm.width_origin_mm = 64.0f; sp_tm.width_belly_mm = 68.0f; sp_tm.width_insert_mm = 32.0f;
          sp_tm.thick_belly_mm = 9.0f; sp_tm.u_peak = 0.45f; sp_tm.t_tendon_prox = 0.06f; sp_tm.t_tendon_dist = 0.90f;
          sp_tm.bow_out_mm = 2.0f; sp_tm.flat_inner = 0.72f; sp_tm.avoid = {scap, nullptr, nullptr, nullptr};
          sp_tm.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("TrapeziusMiddle") + suf, "TA2:2254", "Musculus trapezius (pars transversa)",
                     "T1", std::string("Scapula") + suf, tm_o, tm_i,
                     side_out(s, {0.15f, 0.08f, -0.98f}), sp_tm, MuscleRegionMask::TrunkCore, 6.2f, 5.0f, 0.58f);
        }
        if (t10) {
          const AnchorPoint tl_o = resolve_bone_anchor(t10, 0.5f + s * 0.08f, 0.50f, 0.08f, {s * 0.1f, 0.0f, -1.0f}, 0.8f);
          const AnchorPoint tl_i = resolve_bone_anchor(scap, 0.24f, 0.66f, 0.14f, {0.0f, 0.1f, -1.0f}, 0.8f);
          MuscleLoftSpec sp_tl{};
          sp_tl.width_origin_mm = 36.0f; sp_tl.width_belly_mm = 60.0f; sp_tl.width_insert_mm = 28.0f;
          sp_tl.thick_belly_mm = 8.5f; sp_tl.u_peak = 0.54f; sp_tl.t_tendon_prox = 0.08f; sp_tl.t_tendon_dist = 0.89f;
          sp_tl.bow_out_mm = 2.0f; sp_tl.flat_inner = 0.72f; sp_tl.avoid = {scap, rib7, nullptr, nullptr};
          sp_tl.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("TrapeziusLower") + suf, "TA2:2255", "Musculus trapezius (pars ascendens)",
                     "T10", std::string("Scapula") + suf, tl_o, tl_i,
                     side_out(s, {0.12f, -0.10f, -0.98f}), sp_tl, MuscleRegionMask::TrunkCore, 5.6f, 5.0f, 0.60f);
        }
      }

      // 2g. Latissimus Dorsi (3 broad overlapping flat rib-hugging V-back sheets -> proximal Humerus!)
      if (hum && t7 && t11 && pel) {
        const AnchorPoint ld_i = resolve_bone_anchor(hum, 0.42f, 0.79f, 0.44f, {-0.4f, 0.0f, -0.5f}, 0.8f);
        const AnchorPoint ld1_o = resolve_bone_anchor(t7, 0.5f + s * 0.12f, 0.45f, 0.10f, {s * 0.15f, 0.0f, -1.0f}, 0.8f);
        MuscleLoftSpec sp_ld{};
        sp_ld.width_origin_mm = 58.0f; sp_ld.width_belly_mm = 68.0f; sp_ld.width_insert_mm = 15.0f;
        sp_ld.thick_belly_mm = 8.5f; sp_ld.u_peak = 0.46f; sp_ld.t_tendon_prox = 0.10f; sp_ld.t_tendon_dist = 0.85f;
        sp_ld.prox_is_aponeurosis = true;
        sp_ld.bow_out_mm = 1.6f; sp_ld.flat_inner = 0.72f; sp_ld.avoid = {scap, rib6, rib7, nullptr};
        sp_ld.belly_joint_override = static_cast<int>(RigJointId::Thorax);
        if (scap) {
          sp_ld.has_via1 = true;
          sp_ld.via1 = bone_hug_via(scap, 0.38f, 0.12f, 0.16f, {0.25f, -0.15f, -0.95f}, 4.2f);
        }
        add_muscle(mesh, std::string("LatissimusDorsiUpper") + suf, "TA2:2256", "Musculus latissimus dorsi (pars vertebralis)",
                   "T7", std::string("Humerus") + suf, ld1_o, ld_i,
                   side_out(s, {0.42f, 0.0f, -0.90f}), sp_ld, MuscleRegionMask::TrunkCore, 7.8f, 10.0f, 0.50f);

        const AnchorPoint ld2_o = resolve_bone_anchor(t11, 0.5f + s * 0.16f, 0.42f, 0.10f, {s * 0.2f, 0.0f, -1.0f}, 0.8f);
        MuscleLoftSpec sp_ld2 = sp_ld;
        sp_ld2.width_origin_mm = 60.0f; sp_ld2.width_belly_mm = 70.0f; sp_ld2.t_tendon_prox = 0.18f;
        sp_ld2.avoid = {rib7, rib8, scap, nullptr};
        if (rib7) {
          sp_ld2.has_via1 = true;
          sp_ld2.via1 = bone_hug_via(rib7, 0.90f, 0.45f, 0.32f, {0.72f, 0.0f, -0.68f}, 3.8f);
        }
        add_muscle(mesh, std::string("LatissimusDorsiMid") + suf, "TA2:2256", "Musculus latissimus dorsi (pars costalis)",
                   "T11", std::string("Humerus") + suf, ld2_o, ld_i,
                   side_out(s, {0.62f, 0.0f, -0.78f}), sp_ld2, MuscleRegionMask::TrunkCore, 8.2f, 10.0f, 0.50f);

        const AnchorPoint ld3_o = resolve_bone_anchor(pel, 0.48f, 0.92f, 0.20f, {0.35f, 0.3f, -0.88f}, 0.8f);
        MuscleLoftSpec sp_ld3 = sp_ld2;
        sp_ld3.width_origin_mm = 48.0f; sp_ld3.width_belly_mm = 60.0f; sp_ld3.t_tendon_prox = 0.24f;
        sp_ld3.avoid = {rib8, rib9, scap, nullptr};
        if (rib9) {
          sp_ld3.has_via1 = true;
          sp_ld3.via1 = bone_hug_via(rib9, 0.92f, 0.50f, 0.34f, {0.84f, 0.0f, -0.54f}, 3.8f);
        }
        add_muscle(mesh, std::string("LatissimusDorsiIliac") + suf, "TA2:2256", "Musculus latissimus dorsi (pars iliaca)",
                   std::string("Pelvis") + suf, std::string("Humerus") + suf, ld3_o, ld_i,
                   side_out(s, {0.78f, 0.0f, -0.62f}), sp_ld3, MuscleRegionMask::TrunkCore, 6.4f, 12.0f, 0.52f);
      }

      // 2h. Erector Spinae & Thoracolumbar Fascia (tightly hugging the lumbar paravertebral gutters!)
      if (sac && t1) {
        const AnchorPoint es_o = resolve_bone_anchor(sac, 0.5f + s * 0.30f, 0.52f, 0.14f, {s * 0.2f, 0.0f, -1.0f}, 1.0f);
        const AnchorPoint es_i = rib4
            ? resolve_bone_anchor(rib4, 0.24f, 0.50f, 0.10f, {0.2f, 0.0f, -1.0f}, 1.0f)
            : resolve_bone_anchor(t1, 0.5f + s * 0.44f, 0.50f, 0.12f, {s * 0.2f, 0.0f, -1.0f}, 1.0f);
        MuscleLoftSpec sp_es{};
        sp_es.width_origin_mm = 28.0f; sp_es.width_belly_mm = 36.0f; sp_es.width_insert_mm = 22.0f;
        sp_es.thick_belly_mm = 16.0f; sp_es.u_peak = 0.36f; sp_es.t_tendon_prox = 0.12f; sp_es.t_tendon_dist = 0.92f;
        sp_es.prox_is_aponeurosis = true;
        sp_es.bow_out_mm = 5.5f; sp_es.flat_inner = 0.45f; sp_es.avoid = {l3, t10, t7, nullptr};
        sp_es.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
        add_muscle(mesh, std::string("ErectorSpinae") + suf, "TA2:2268", "Musculus erector spinae",
                   "Sacrum", rib4 ? (std::string("Rib4") + suf) : "T1", es_o, es_i,
                   side_out(s, {0.22f, 0.0f, -0.97f}), sp_es, MuscleRegionMask::TrunkCore, 15.5f, 10.0f, 0.74f);
      }
      if (sac && t11 && pel) {
        const AnchorPoint tlf_o = resolve_bone_anchor(sac, 0.5f + s * 0.20f, 0.36f, 0.10f, {s * 0.15f, 0.0f, -1.0f}, 0.6f);
        const AnchorPoint tlf_i = resolve_bone_anchor(t11, 0.5f + s * 0.14f, 0.45f, 0.08f, {s * 0.1f, 0.0f, -1.0f}, 0.6f);
        MuscleLoftSpec sp_tlf{};
        sp_tlf.width_origin_mm = 32.0f; sp_tlf.width_belly_mm = 46.0f; sp_tlf.width_insert_mm = 24.0f;
        sp_tlf.thick_belly_mm = 3.8f; sp_tlf.u_peak = 0.46f; sp_tlf.bow_out_mm = 10.0f;
        sp_tlf.is_aponeurosis = true; sp_tlf.flat_inner = 0.85f; sp_tlf.avoid = {l3, nullptr, nullptr, nullptr};
        sp_tlf.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
        add_muscle(mesh, std::string("ThoracolumbarFascia") + suf, "TA2:2322", "Fascia thoracolumbalis",
                   "Sacrum", "T11", tlf_o, tlf_i,
                   side_out(s, {0.25f, 0.0f, -0.97f}), sp_tlf, MuscleRegionMask::TrunkCore, 2.5f, 0.0f, 1.0f);
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }

  // =================================================================================================
  // 3. UPPER LIMB (`Muscles_UpperLimb`): Tightly cupped 3-head Deltoid, Rotator Cuff, Teres Major,
  //    sculpted Biceps (Long+Short), Brachialis, Triceps (Long+Lat), Brachioradialis, Forearm Flex/Ext
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::UpperLimb)) {
    auto mesh = make_region_mesh("FMA:71294", "Muscles_UpperLimb");
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const int j_arm  = static_cast<int>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const int j_fore = static_cast<int>((si == 0) ? RigJointId::ForearmL : RigJointId::ForearmR);
      const BoneIndex* clav = get_b(std::string("Clavicula") + suf);
      const BoneIndex* scap = get_b(std::string("Scapula") + suf);
      const BoneIndex* hum  = get_b(std::string("Humerus") + suf);
      const BoneIndex* rad  = get_b(std::string("Radius") + suf);
      const BoneIndex* uln  = get_b(std::string("Ulna") + suf);
      const BoneIndex* hm3  = get_b(std::string("HandMeta3") + suf);

      if (hum && scap) {
        const AnchorPoint delt_ins = resolve_bone_anchor(hum, 0.84f, 0.56f, 0.48f, {1.0f, 0.0f, 0.05f}, 1.0f);

        // 3a. Deltoid Anterior (Clavicular head hugging anterolateral humeral head!)
        if (clav) {
          const AnchorPoint da_o = resolve_bone_anchor(clav, 0.78f, 0.50f, 0.84f, {0.2f, 0.25f, 0.94f}, 1.0f);
          MuscleLoftSpec sp_da{};
          sp_da.width_origin_mm = 26.0f; sp_da.width_belly_mm = 32.0f; sp_da.width_insert_mm = 11.0f;
          sp_da.thick_belly_mm = 13.5f; sp_da.u_peak = 0.40f; sp_da.t_tendon_prox = 0.05f; sp_da.t_tendon_dist = 0.88f;
          sp_da.bow_out_mm = 2.5f; sp_da.flat_inner = 0.36f; sp_da.avoid = {hum, nullptr, nullptr, nullptr};
          sp_da.has_via1 = true;
          sp_da.via1 = bone_hug_via(hum, 0.76f, 0.84f, 0.84f, {0.55f, 0.1f, 0.82f}, 8.0f);
          sp_da.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("DeltoidAnterior") + suf, "TA2:2433", "Musculus deltoideus (pars clavicularis)",
                     std::string("Clavicula") + suf, std::string("Humerus") + suf, da_o, delt_ins,
                     side_out(s, {0.62f, 0.10f, 0.78f}), sp_da, MuscleRegionMask::UpperLimb, 8.6f, 18.0f, 0.52f);
        }
        // 3b. Deltoid Lateral (Acromial cap tightly hugging greater tubercle -> ZERO epaulette air gap!)
        {
          const AnchorPoint dl_o = resolve_bone_anchor(scap, 0.96f, 0.92f, 0.36f, {0.85f, 0.50f, 0.10f}, 1.0f);
          MuscleLoftSpec sp_dl{};
          sp_dl.width_origin_mm = 28.0f; sp_dl.width_belly_mm = 40.0f; sp_dl.width_insert_mm = 13.0f;
          sp_dl.thick_belly_mm = 15.5f; sp_dl.u_peak = 0.38f; sp_dl.t_tendon_prox = 0.05f; sp_dl.t_tendon_dist = 0.86f;
          sp_dl.bow_out_mm = 2.5f; sp_dl.flat_inner = 0.36f; sp_dl.avoid = {hum, nullptr, nullptr, nullptr};
          sp_dl.has_via1 = true;
          sp_dl.via1 = bone_hug_via(hum, 0.94f, 0.84f, 0.48f, {0.98f, 0.12f, 0.04f}, 9.0f);
          sp_dl.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("DeltoidLateral") + suf, "TA2:2434", "Musculus deltoideus (pars acromialis)",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, dl_o, delt_ins,
                     side_out(s, {0.98f, 0.12f, 0.04f}), sp_dl, MuscleRegionMask::UpperLimb, 12.2f, 22.0f, 0.54f);
        }
        // 3c. Deltoid Posterior (Scapular spine head hugging posterior humeral head!)
        {
          const AnchorPoint dp_o = resolve_bone_anchor(scap, 0.68f, 0.78f, 0.10f, {0.25f, 0.15f, -0.95f}, 1.0f);
          MuscleLoftSpec sp_dp{};
          sp_dp.width_origin_mm = 28.0f; sp_dp.width_belly_mm = 34.0f; sp_dp.width_insert_mm = 11.0f;
          sp_dp.thick_belly_mm = 13.5f; sp_dp.u_peak = 0.40f; sp_dp.t_tendon_prox = 0.06f; sp_dp.t_tendon_dist = 0.88f;
          sp_dp.bow_out_mm = 2.5f; sp_dp.flat_inner = 0.36f; sp_dp.avoid = {hum, nullptr, nullptr, nullptr};
          sp_dp.has_via1 = true;
          sp_dp.via1 = bone_hug_via(hum, 0.80f, 0.83f, 0.18f, {0.60f, 0.05f, -0.80f}, 8.0f);
          sp_dp.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("DeltoidPosterior") + suf, "TA2:2435", "Musculus deltoideus (pars spinalis)",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, dp_o, delt_ins,
                     side_out(s, {0.62f, 0.05f, -0.78f}), sp_dp, MuscleRegionMask::UpperLimb, 7.8f, 18.0f, 0.54f);
        }
        // 3d. Supraspinatus, Infraspinatus, Teres Major
        {
          const AnchorPoint sup_o = resolve_bone_anchor(scap, 0.35f, 0.88f, 0.32f, {0.0f, 0.85f, -0.45f}, 1.0f);
          const AnchorPoint sup_i = resolve_bone_anchor(hum, 0.72f, 0.96f, 0.52f, {0.5f, 0.85f, 0.0f}, 1.0f);
          MuscleLoftSpec sp_rot{};
          sp_rot.width_origin_mm = 18.0f; sp_rot.width_belly_mm = 24.0f; sp_rot.width_insert_mm = 10.0f;
          sp_rot.thick_belly_mm = 11.0f; sp_rot.u_peak = 0.42f; sp_rot.t_tendon_prox = 0.06f; sp_rot.t_tendon_dist = 0.80f;
          sp_rot.bow_out_mm = 2.5f; sp_rot.flat_inner = 0.42f;
          sp_rot.belly_joint_override = static_cast<int>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
          add_muscle(mesh, std::string("Supraspinatus") + suf, "TA2:2436", "Musculus supraspinatus",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, sup_o, sup_i,
                     side_out(s, {0.15f, 0.96f, -0.20f}), sp_rot, MuscleRegionMask::UpperLimb, 5.2f, 12.0f, 0.55f);

          const AnchorPoint inf_o = resolve_bone_anchor(scap, 0.28f, 0.48f, 0.14f, {0.0f, 0.0f, -1.0f}, 1.0f);
          const AnchorPoint inf_i = resolve_bone_anchor(hum, 0.76f, 0.92f, 0.26f, {0.5f, 0.1f, -0.85f}, 1.0f);
          sp_rot.width_origin_mm = 32.0f; sp_rot.width_belly_mm = 40.0f; sp_rot.width_insert_mm = 12.0f;
          sp_rot.thick_belly_mm = 12.0f; sp_rot.t_tendon_dist = 0.82f; sp_rot.bow_out_mm = 4.0f;
          add_muscle(mesh, std::string("Infraspinatus") + suf, "TA2:2437", "Musculus infraspinatus",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, inf_o, inf_i,
                     side_out(s, {0.15f, 0.0f, -0.98f}), sp_rot, MuscleRegionMask::UpperLimb, 8.8f, 18.0f, 0.52f);

          const AnchorPoint tm_o = resolve_bone_anchor(scap, 0.44f, 0.18f, 0.24f, {0.2f, -0.2f, -0.92f}, 1.0f);
          const AnchorPoint tm_i = resolve_bone_anchor(hum, 0.36f, 0.78f, 0.46f, {-0.5f, 0.0f, -0.6f}, 1.0f);
          sp_rot.width_origin_mm = 22.0f; sp_rot.width_belly_mm = 26.0f; sp_rot.width_insert_mm = 11.0f;
          sp_rot.thick_belly_mm = 13.0f; sp_rot.bow_out_mm = 3.5f;
          add_muscle(mesh, std::string("TeresMajor") + suf, "TA2:2439", "Musculus teres major",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, tm_o, tm_i,
                     side_out(s, {0.35f, -0.15f, -0.92f}), sp_rot, MuscleRegionMask::UpperLimb, 6.6f, 15.0f, 0.46f);
        }

        // 3e. Biceps Brachii (Long + Short heads tightly hugging anterior Humerus -> Radial tuberosity!)
        if (rad) {
          const AnchorPoint bic_ins = resolve_bone_anchor(rad, 0.22f, 0.85f, 0.74f, {-0.2f, 0.1f, 0.95f}, 1.0f);
          const AnchorPoint bl_o = resolve_bone_anchor(scap, 0.88f, 0.72f, 0.66f, {0.3f, 0.5f, 0.80f}, 1.0f);
          const AnchorPoint bs_o = resolve_bone_anchor(scap, 0.80f, 0.80f, 0.92f, {0.1f, 0.1f, 0.98f}, 1.0f);

          MuscleLoftSpec sp_bl{};
          sp_bl.width_origin_mm = 7.0f; sp_bl.width_belly_mm = 24.0f; sp_bl.width_insert_mm = 8.0f;
          sp_bl.thick_belly_mm = 19.0f; sp_bl.u_peak = 0.52f; sp_bl.t_tendon_prox = 0.22f; sp_bl.t_tendon_dist = 0.84f;
          sp_bl.bow_out_mm = 2.5f; sp_bl.flat_inner = 0.52f; sp_bl.avoid = {hum, nullptr, nullptr, nullptr};
          sp_bl.has_via1 = true;
          sp_bl.via1 = bone_hug_via(hum, 0.62f, 0.50f, 0.90f, {0.25f, 0.0f, 0.97f}, 11.0f);
          sp_bl.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("BicepsBrachiiLong") + suf, "TA2:2455", "Musculus biceps brachii (caput longum)",
                     std::string("Scapula") + suf, std::string("Radius") + suf, bl_o, bic_ins,
                     side_out(s, {0.24f, 0.0f, 0.97f}), sp_bl, MuscleRegionMask::UpperLimb, 5.4f, 0.0f, 0.44f);

          MuscleLoftSpec sp_bs = sp_bl;
          sp_bs.width_origin_mm = 8.0f; sp_bs.width_belly_mm = 23.0f; sp_bs.thick_belly_mm = 18.0f;
          sp_bs.t_tendon_prox = 0.16f; sp_bs.u_peak = 0.50f;
          sp_bs.via1 = bone_hug_via(hum, 0.36f, 0.50f, 0.90f, {-0.22f, 0.0f, 0.97f}, 10.5f);
          add_muscle(mesh, std::string("BicepsBrachiiShort") + suf, "TA2:2456", "Musculus biceps brachii (caput breve)",
                     std::string("Scapula") + suf, std::string("Radius") + suf, bs_o, bic_ins,
                     side_out(s, {-0.22f, 0.0f, 0.97f}), sp_bs, MuscleRegionMask::UpperLimb, 4.6f, 0.0f, 0.44f);
        }

        // 3f. Brachialis & Triceps Brachii (Long + Lateral tightly hugging posterior Humerus!)
        if (uln) {
          const AnchorPoint br_o = resolve_bone_anchor(hum, 0.50f, 0.48f, 0.84f, {0.0f, 0.0f, 1.0f}, 1.0f);
          const AnchorPoint br_i = resolve_bone_anchor(uln, 0.45f, 0.86f, 0.84f, {0.0f, 0.1f, 0.98f}, 1.0f);
          MuscleLoftSpec sp_br{};
          sp_br.width_origin_mm = 22.0f; sp_br.width_belly_mm = 28.0f; sp_br.width_insert_mm = 11.0f;
          sp_br.thick_belly_mm = 14.0f; sp_br.u_peak = 0.48f; sp_br.t_tendon_prox = 0.06f; sp_br.t_tendon_dist = 0.86f;
          sp_br.bow_out_mm = 4.5f; sp_br.avoid = {hum, nullptr, nullptr, nullptr};
          sp_br.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("Brachialis") + suf, "TA2:2459", "Musculus brachialis",
                     std::string("Humerus") + suf, std::string("Ulna") + suf, br_o, br_i,
                     side_out(s, {0.05f, 0.0f, 0.99f}), sp_br, MuscleRegionMask::UpperLimb, 7.6f, 8.0f, 0.48f);

          const AnchorPoint tri_ins = resolve_bone_anchor(uln, 0.50f, 0.96f, 0.12f, {0.0f, 0.3f, -0.95f}, 1.0f);
          const AnchorPoint tl_o = resolve_bone_anchor(scap, 0.82f, 0.56f, 0.40f, {0.2f, -0.3f, -0.92f}, 1.0f);
          MuscleLoftSpec sp_trl{};
          sp_trl.width_origin_mm = 12.0f; sp_trl.width_belly_mm = 28.0f; sp_trl.width_insert_mm = 14.0f;
          sp_trl.thick_belly_mm = 20.0f; sp_trl.u_peak = 0.42f; sp_trl.t_tendon_prox = 0.12f; sp_trl.t_tendon_dist = 0.72f;
          sp_trl.bow_out_mm = 2.5f; sp_trl.flat_inner = 0.50f; sp_trl.avoid = {hum, nullptr, nullptr, nullptr};
          sp_trl.has_via1 = true;
          sp_trl.via1 = bone_hug_via(hum, 0.34f, 0.56f, 0.12f, {-0.25f, 0.0f, -0.97f}, 11.0f);
          sp_trl.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("TricepsLong") + suf, "TA2:2461", "Musculus triceps brachii (caput longum)",
                     std::string("Scapula") + suf, std::string("Ulna") + suf, tl_o, tri_ins,
                     side_out(s, {-0.24f, 0.0f, -0.97f}), sp_trl, MuscleRegionMask::UpperLimb, 10.2f, 12.0f, 0.36f);

          const AnchorPoint tlat_o = resolve_bone_anchor(hum, 0.78f, 0.76f, 0.18f, {0.65f, 0.0f, -0.75f}, 1.0f);
          MuscleLoftSpec sp_trlat = sp_trl;
          sp_trlat.width_origin_mm = 16.0f; sp_trlat.width_belly_mm = 27.0f; sp_trlat.thick_belly_mm = 18.0f;
          sp_trlat.u_peak = 0.36f; sp_trlat.t_tendon_dist = 0.70f;
          sp_trlat.via1 = bone_hug_via(hum, 0.72f, 0.54f, 0.14f, {0.55f, 0.0f, -0.84f}, 10.0f);
          add_muscle(mesh, std::string("TricepsLateral") + suf, "TA2:2462", "Musculus triceps brachii (caput laterale)",
                     std::string("Humerus") + suf, std::string("Ulna") + suf, tlat_o, tri_ins,
                     side_out(s, {0.55f, 0.0f, -0.83f}), sp_trlat, MuscleRegionMask::UpperLimb, 9.4f, 14.0f, 0.34f);

          // Triceps Medial head (deep distal posterior elbow fill!)
          const AnchorPoint tmed_o = resolve_bone_anchor(hum, 0.46f, 0.52f, 0.22f, {-0.15f, 0.0f, -0.98f}, 0.8f);
          MuscleLoftSpec sp_trmed = sp_trl;
          sp_trmed.width_origin_mm = 18.0f; sp_trmed.width_belly_mm = 26.0f; sp_trmed.thick_belly_mm = 14.0f;
          sp_trmed.u_peak = 0.52f; sp_trmed.t_tendon_prox = 0.05f; sp_trmed.t_tendon_dist = 0.86f;
          sp_trmed.has_via1 = false; sp_trmed.bow_out_mm = 2.0f;
          add_muscle(mesh, std::string("TricepsMedial") + suf, "TA2:2463", "Musculus triceps brachii (caput mediale)",
                     std::string("Humerus") + suf, std::string("Ulna") + suf, tmed_o, tri_ins,
                     side_out(s, {0.0f, 0.0f, -1.0f}), sp_trmed, MuscleRegionMask::UpperLimb, 6.2f, 12.0f, 0.56f);
        }

        // 3g. Brachioradialis + Full Forearm Flexor/Extensor Sleeve + Hand Thenar/Hypothenar Pads!
        if (rad && uln) {
          const int j_hand = static_cast<int>((si == 0) ? RigJointId::HandL : RigJointId::HandR);
          const BoneIndex* hm1 = get_b(std::string("HandMeta1") + suf);
          const BoneIndex* hm5 = get_b(std::string("HandMeta5") + suf);

          const AnchorPoint brr_o = resolve_bone_anchor(hum, 0.86f, 0.22f, 0.56f, {0.90f, 0.0f, 0.40f}, 0.8f);
          const AnchorPoint brr_i = resolve_bone_anchor(rad, 0.86f, 0.08f, 0.62f, {0.90f, 0.0f, 0.40f}, 0.8f);
          MuscleLoftSpec sp_brr{};
          sp_brr.width_origin_mm = 13.0f; sp_brr.width_belly_mm = 24.0f; sp_brr.width_insert_mm = 7.0f;
          sp_brr.thick_belly_mm = 16.0f; sp_brr.u_peak = 0.30f; sp_brr.t_tendon_prox = 0.06f; sp_brr.t_tendon_dist = 0.66f;
          sp_brr.bow_out_mm = 4.0f; sp_brr.avoid = {rad, hum, nullptr, nullptr};
          sp_brr.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("Brachioradialis") + suf, "TA2:2488", "Musculus brachioradialis",
                     std::string("Humerus") + suf, std::string("Radius") + suf, brr_o, brr_i,
                     side_out(s, {0.82f, 0.0f, 0.56f}), sp_brr, MuscleRegionMask::UpperLimb, 3.6f, 2.0f, 0.42f);

          // Pronator Teres (oblique cubital crease contour from medial epicondyle -> mid lateral radius)
          const AnchorPoint pt_o = resolve_bone_anchor(hum, 0.14f, 0.14f, 0.64f, {-0.65f, 0.0f, 0.76f}, 0.8f);
          const AnchorPoint pt_i = resolve_bone_anchor(rad, 0.78f, 0.54f, 0.70f, {0.65f, 0.0f, 0.76f}, 0.8f);
          MuscleLoftSpec sp_pt{};
          sp_pt.width_origin_mm = 13.0f; sp_pt.width_belly_mm = 19.0f; sp_pt.width_insert_mm = 10.0f;
          sp_pt.thick_belly_mm = 12.0f; sp_pt.u_peak = 0.45f; sp_pt.t_tendon_prox = 0.06f; sp_pt.t_tendon_dist = 0.88f;
          sp_pt.bow_out_mm = 3.0f; sp_pt.avoid = {rad, uln, nullptr, nullptr};
          sp_pt.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("PronatorTeres") + suf, "TA2:2470", "Musculus pronator teres",
                     std::string("Humerus") + suf, std::string("Radius") + suf, pt_o, pt_i,
                     side_out(s, {0.0f, 0.0f, 1.0f}), sp_pt, MuscleRegionMask::UpperLimb, 3.4f, 9.0f, 0.46f);

          const AnchorPoint flx_o = resolve_bone_anchor(hum, 0.12f, 0.12f, 0.52f, {-0.80f, 0.0f, 0.58f}, 0.8f);
          const AnchorPoint flx_i = hm3
              ? resolve_bone_anchor(hm3, 0.50f, 0.86f, 0.84f, {0.0f, 0.0f, 1.0f}, 0.8f)
              : resolve_bone_anchor(rad, 0.38f, 0.05f, 0.84f, {0.0f, 0.0f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_flx{};
          sp_flx.width_origin_mm = 15.0f; sp_flx.width_belly_mm = 33.0f; sp_flx.width_insert_mm = 9.5f;
          sp_flx.thick_belly_mm = 18.5f; sp_flx.u_peak = 0.28f; sp_flx.t_tendon_prox = 0.06f; sp_flx.t_tendon_dist = 0.65f;
          sp_flx.bow_out_mm = 4.5f; sp_flx.avoid = {uln, rad, nullptr, nullptr};
          sp_flx.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("ForearmFlexors") + suf, "TA2:2469", "Musculi flexores antebrachii",
                     std::string("Humerus") + suf, hm3 ? hm3->mesh->name : rad->mesh->name, flx_o, flx_i,
                     side_out(s, {-0.26f, 0.0f, 0.96f}), sp_flx, MuscleRegionMask::UpperLimb, 9.2f, 10.0f, 0.46f);

          // Flexor Carpi Ulnaris (fills ulnar medial forearm silhouette!)
          const AnchorPoint fcu_o = resolve_bone_anchor(uln, 0.22f, 0.90f, 0.34f, {-0.85f, 0.0f, -0.35f}, 0.8f);
          const AnchorPoint fcu_i = hm5
              ? resolve_bone_anchor(hm5, 0.35f, 0.90f, 0.72f, {-0.65f, 0.0f, 0.75f}, 0.8f)
              : resolve_bone_anchor(uln, 0.25f, 0.06f, 0.68f, {-0.75f, 0.0f, 0.65f}, 0.8f);
          MuscleLoftSpec sp_fcu{};
          sp_fcu.width_origin_mm = 12.0f; sp_fcu.width_belly_mm = 21.0f; sp_fcu.width_insert_mm = 7.0f;
          sp_fcu.thick_belly_mm = 14.0f; sp_fcu.u_peak = 0.34f; sp_fcu.t_tendon_prox = 0.06f; sp_fcu.t_tendon_dist = 0.72f;
          sp_fcu.bow_out_mm = 3.0f; sp_fcu.avoid = {uln, nullptr, nullptr, nullptr};
          sp_fcu.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("FlexorCarpiUlnaris") + suf, "TA2:2474", "Musculus flexor carpi ulnaris",
                     std::string("Ulna") + suf, hm5 ? hm5->mesh->name : uln->mesh->name, fcu_o, fcu_i,
                     side_out(s, {-0.92f, 0.0f, 0.36f}), sp_fcu, MuscleRegionMask::UpperLimb, 3.8f, 12.0f, 0.48f);

          const AnchorPoint ext_o = resolve_bone_anchor(hum, 0.88f, 0.12f, 0.34f, {0.82f, 0.0f, -0.56f}, 0.8f);
          const AnchorPoint ext_i = hm3
              ? resolve_bone_anchor(hm3, 0.50f, 0.82f, 0.16f, {0.0f, 0.0f, -1.0f}, 0.8f)
              : resolve_bone_anchor(rad, 0.55f, 0.05f, 0.16f, {0.0f, 0.0f, -1.0f}, 0.8f);
          MuscleLoftSpec sp_ext{};
          sp_ext.width_origin_mm = 14.0f; sp_ext.width_belly_mm = 30.0f; sp_ext.width_insert_mm = 9.0f;
          sp_ext.thick_belly_mm = 16.0f; sp_ext.u_peak = 0.28f; sp_ext.t_tendon_prox = 0.06f; sp_ext.t_tendon_dist = 0.66f;
          sp_ext.bow_out_mm = 4.0f; sp_ext.avoid = {rad, uln, nullptr, nullptr};
          sp_ext.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("ForearmExtensors") + suf, "TA2:2491", "Musculi extensores antebrachii",
                     std::string("Humerus") + suf, hm3 ? hm3->mesh->name : rad->mesh->name, ext_o, ext_i,
                     side_out(s, {0.28f, 0.0f, -0.96f}), sp_ext, MuscleRegionMask::UpperLimb, 6.8f, 9.0f, 0.46f);

          // Extensor Carpi Radialis (fills lateral dorsal forearm ridge!)
          const AnchorPoint ecr_o = resolve_bone_anchor(hum, 0.90f, 0.16f, 0.44f, {0.95f, 0.0f, -0.25f}, 0.8f);
          const AnchorPoint ecr_i = hm3
              ? resolve_bone_anchor(hm3, 0.72f, 0.86f, 0.24f, {0.55f, 0.0f, -0.82f}, 0.8f)
              : resolve_bone_anchor(rad, 0.78f, 0.06f, 0.28f, {0.70f, 0.0f, -0.70f}, 0.8f);
          MuscleLoftSpec sp_ecr{};
          sp_ecr.width_origin_mm = 12.0f; sp_ecr.width_belly_mm = 20.0f; sp_ecr.width_insert_mm = 6.5f;
          sp_ecr.thick_belly_mm = 13.0f; sp_ecr.u_peak = 0.28f; sp_ecr.t_tendon_prox = 0.06f; sp_ecr.t_tendon_dist = 0.64f;
          sp_ecr.bow_out_mm = 3.0f; sp_ecr.avoid = {rad, nullptr, nullptr, nullptr};
          sp_ecr.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("ExtensorCarpiRadialis") + suf, "TA2:2489", "Musculus extensor carpi radialis longus",
                     std::string("Humerus") + suf, hm3 ? hm3->mesh->name : rad->mesh->name, ecr_o, ecr_i,
                     side_out(s, {0.90f, 0.0f, -0.42f}), sp_ecr, MuscleRegionMask::UpperLimb, 3.2f, 8.0f, 0.46f);

          // Intrinsic Hand Palm Pads: Thenar & Hypothenar Eminences!
          if (hm1) {
            const AnchorPoint th_o = resolve_bone_anchor(hm1, 0.35f, 0.88f, 0.80f, {-0.20f, 0.0f, 0.98f}, 0.5f);
            const AnchorPoint th_i = resolve_bone_anchor(hm1, 0.55f, 0.14f, 0.84f, {0.20f, 0.0f, 0.98f}, 0.5f);
            MuscleLoftSpec sp_th{};
            sp_th.width_origin_mm = 16.0f; sp_th.width_belly_mm = 22.0f; sp_th.width_insert_mm = 10.0f;
            sp_th.thick_belly_mm = 12.0f; sp_th.u_peak = 0.44f; sp_th.t_tendon_prox = 0.04f; sp_th.t_tendon_dist = 0.92f;
            sp_th.bow_out_mm = 3.2f; sp_th.flat_inner = 0.65f; sp_th.avoid = {hm1, nullptr, nullptr, nullptr};
            sp_th.belly_joint_override = j_hand;
            add_muscle(mesh, std::string("ThenarEminence") + suf, "TA2:2513", "Musculi thenaris",
                       hm1->mesh->name, hm1->mesh->name, th_o, th_i,
                       side_out(s, {0.25f, 0.0f, 0.96f}), sp_th, MuscleRegionMask::UpperLimb, 2.2f, 6.0f, 0.54f);
          }
          if (hm5) {
            const AnchorPoint hy_o = resolve_bone_anchor(hm5, 0.30f, 0.90f, 0.80f, {-0.45f, 0.0f, 0.88f}, 0.5f);
            const AnchorPoint hy_i = resolve_bone_anchor(hm5, 0.40f, 0.14f, 0.80f, {-0.45f, 0.0f, 0.88f}, 0.5f);
            MuscleLoftSpec sp_hy{};
            sp_hy.width_origin_mm = 11.0f; sp_hy.width_belly_mm = 15.0f; sp_hy.width_insert_mm = 8.0f;
            sp_hy.thick_belly_mm = 9.5f; sp_hy.u_peak = 0.46f; sp_hy.t_tendon_prox = 0.04f; sp_hy.t_tendon_dist = 0.92f;
            sp_hy.bow_out_mm = 2.4f; sp_hy.flat_inner = 0.65f; sp_hy.avoid = {hm5, nullptr, nullptr, nullptr};
            sp_hy.belly_joint_override = j_hand;
            add_muscle(mesh, std::string("HypothenarEminence") + suf, "TA2:2517", "Musculi hypothenaris",
                       hm5->mesh->name, hm5->mesh->name, hy_o, hy_i,
                       side_out(s, {-0.45f, 0.0f, 0.89f}), sp_hy, MuscleRegionMask::UpperLimb, 1.6f, 6.0f, 0.54f);
          }
        }
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }

  // =================================================================================================
  // 4. HIP & THIGH (`Muscles_HipThigh`): Cohesive bone-hugging Quadriceps, Glutes, IT Band,
  //    Sartorius, Adductors, Iliopsoas, Hamstrings (ZERO floating lateral bow-handles!)
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::HipThigh)) {
    auto mesh = make_region_mesh("FMA:71297", "Muscles_HipThigh");
    const BoneIndex* sac = get_b("Sacrum");
    const BoneIndex* l3  = get_b("L3");

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const int j_thigh = static_cast<int>((si == 0) ? RigJointId::ThighL : RigJointId::ThighR);
      const BoneIndex* pel = get_b(std::string("Pelvis") + suf);
      const BoneIndex* fem = get_b(std::string("Femur") + suf);
      const BoneIndex* pat = get_b(std::string("Patella") + suf);
      const BoneIndex* tib = get_b(std::string("Tibia") + suf);
      const BoneIndex* fib = get_b(std::string("Fibula") + suf);

      if (pel && fem) {
        // 4a. Gluteus Maximus (3 wide overlapping sculpted posterior hip bundles -> cohesive gluteal hemisphere!)
        const AnchorPoint gm1_o = resolve_bone_anchor(pel, 0.46f, 0.86f, 0.14f, {0.20f, 0.25f, -0.94f}, 0.8f);
        const AnchorPoint gm1_i = resolve_bone_anchor(fem, 0.86f, 0.74f, 0.28f, {0.85f, 0.0f, -0.52f}, 0.8f);
        MuscleLoftSpec sp_gm{};
        sp_gm.width_origin_mm = 54.0f; sp_gm.width_belly_mm = 70.0f; sp_gm.width_insert_mm = 32.0f;
        sp_gm.thick_belly_mm = 24.0f; sp_gm.u_peak = 0.46f; sp_gm.t_tendon_prox = 0.05f; sp_gm.t_tendon_dist = 0.88f;
        sp_gm.bow_out_mm = 9.0f; sp_gm.flat_inner = 0.66f; sp_gm.avoid = {pel, fem, nullptr, nullptr};
        sp_gm.belly_joint_override = static_cast<int>(RigJointId::PelvisRoot);
        add_muscle(mesh, std::string("GluteusMaximusUpper") + suf, "TA2:2602", "Musculus gluteus maximus (pars superior)",
                   std::string("Pelvis") + suf, std::string("Femur") + suf, gm1_o, gm1_i,
                   side_out(s, {0.42f, 0.08f, -0.90f}), sp_gm, MuscleRegionMask::HipThigh, 13.5f, 16.0f, 0.52f);

        const AnchorPoint gm2_o = sac
            ? resolve_bone_anchor(sac, 0.5f + s * 0.36f, 0.56f, 0.12f, {s * 0.15f, 0.0f, -0.98f}, 0.8f)
            : resolve_bone_anchor(pel, 0.22f, 0.54f, 0.12f, {0.10f, 0.0f, -0.99f}, 0.8f);
        const AnchorPoint gm2_i = resolve_bone_anchor(fem, 0.78f, 0.70f, 0.20f, {0.65f, 0.0f, -0.76f}, 0.8f);
        sp_gm.width_origin_mm = 58.0f; sp_gm.width_belly_mm = 74.0f; sp_gm.width_insert_mm = 34.0f;
        sp_gm.thick_belly_mm = 27.0f; sp_gm.bow_out_mm = 12.0f;
        add_muscle(mesh, std::string("GluteusMaximusMid") + suf, "TA2:2602", "Musculus gluteus maximus (pars media)",
                   sac ? "Sacrum" : pel->mesh->name, std::string("Femur") + suf, gm2_o, gm2_i,
                   side_out(s, {0.32f, 0.0f, -0.95f}), sp_gm, MuscleRegionMask::HipThigh, 16.5f, 18.0f, 0.52f);

        const AnchorPoint gm3_o = sac
            ? resolve_bone_anchor(sac, 0.5f + s * 0.26f, 0.24f, 0.16f, {s * 0.10f, -0.15f, -0.98f}, 0.8f)
            : resolve_bone_anchor(pel, 0.26f, 0.22f, 0.18f, {0.10f, -0.15f, -0.98f}, 0.8f);
        const AnchorPoint gm3_i = resolve_bone_anchor(fem, 0.68f, 0.64f, 0.18f, {0.45f, 0.0f, -0.89f}, 0.8f);
        sp_gm.width_origin_mm = 52.0f; sp_gm.width_belly_mm = 66.0f; sp_gm.width_insert_mm = 30.0f;
        sp_gm.thick_belly_mm = 24.0f; sp_gm.bow_out_mm = 10.5f;
        add_muscle(mesh, std::string("GluteusMaximusLower") + suf, "TA2:2602", "Musculus gluteus maximus (pars inferior)",
                   sac ? "Sacrum" : pel->mesh->name, std::string("Femur") + suf, gm3_o, gm3_i,
                   side_out(s, {0.25f, -0.12f, -0.96f}), sp_gm, MuscleRegionMask::HipThigh, 12.2f, 18.0f, 0.52f);

        // 4b. Gluteus Medius + Gluteus Minimus + Pectineus (closes lateral hip & anterior inguinal triangle!)
        const AnchorPoint gmed_o = resolve_bone_anchor(pel, 0.80f, 0.82f, 0.44f, {0.92f, 0.25f, -0.25f}, 0.8f);
        const AnchorPoint gmed_i = resolve_bone_anchor(fem, 0.94f, 0.86f, 0.44f, {0.96f, 0.10f, -0.15f}, 0.8f);
        MuscleLoftSpec sp_gmed{};
        sp_gmed.width_origin_mm = 58.0f; sp_gmed.width_belly_mm = 62.0f; sp_gmed.width_insert_mm = 24.0f;
        sp_gmed.thick_belly_mm = 20.0f; sp_gmed.u_peak = 0.42f; sp_gmed.t_tendon_prox = 0.05f; sp_gmed.t_tendon_dist = 0.86f;
        sp_gmed.bow_out_mm = 4.5f; sp_gmed.flat_inner = 0.58f; sp_gmed.avoid = {pel, fem, nullptr, nullptr};
        sp_gmed.belly_joint_override = static_cast<int>(RigJointId::PelvisRoot);
        add_muscle(mesh, std::string("GluteusMedius") + suf, "TA2:2603", "Musculus gluteus medius",
                   std::string("Pelvis") + suf, std::string("Femur") + suf, gmed_o, gmed_i,
                   side_out(s, {0.95f, 0.10f, -0.24f}), sp_gmed, MuscleRegionMask::HipThigh, 18.5f, 19.0f, 0.58f);

        {
          const AnchorPoint pec_o = resolve_bone_anchor(pel, 0.30f, 0.32f, 0.88f, {-0.15f, 0.10f, 0.98f}, 0.8f);
          const AnchorPoint pec_i = resolve_bone_anchor(fem, 0.32f, 0.72f, 0.56f, {-0.45f, 0.0f, 0.88f}, 0.8f);
          MuscleLoftSpec sp_pec{};
          sp_pec.width_origin_mm = 24.0f; sp_pec.width_belly_mm = 28.0f; sp_pec.width_insert_mm = 16.0f;
          sp_pec.thick_belly_mm = 13.0f; sp_pec.u_peak = 0.46f; sp_pec.t_tendon_prox = 0.06f; sp_pec.t_tendon_dist = 0.90f;
          sp_pec.bow_out_mm = 2.5f; sp_pec.flat_inner = 0.65f; sp_pec.avoid = {pel, fem, nullptr, nullptr};
          sp_pec.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("Pectineus") + suf, "TA2:2622", "Musculus pectineus",
                     std::string("Pelvis") + suf, std::string("Femur") + suf, pec_o, pec_i,
                     side_out(s, {-0.30f, 0.0f, 0.95f}), sp_pec, MuscleRegionMask::HipThigh, 5.2f, 8.0f, 0.52f);
        }

        // 4c. Iliopsoas (tucked smoothly inside iliac fossa over anterior pelvic brim -> lesser trochanter!)
        if (l3) {
          const AnchorPoint il_o = resolve_bone_anchor(l3, 0.5f + s * 0.42f, 0.48f, 0.62f, {s * 0.6f, 0.0f, 0.78f}, 1.0f);
          const AnchorPoint il_i = resolve_bone_anchor(fem, 0.24f, 0.80f, 0.42f, {-0.5f, 0.0f, 0.75f}, 1.0f);
          MuscleLoftSpec sp_il{};
          sp_il.width_origin_mm = 20.0f; sp_il.width_belly_mm = 26.0f; sp_il.width_insert_mm = 11.0f;
          sp_il.thick_belly_mm = 15.0f; sp_il.u_peak = 0.44f; sp_il.t_tendon_prox = 0.06f; sp_il.t_tendon_dist = 0.84f;
          sp_il.bow_out_mm = 2.0f;
          sp_il.has_via1 = true;
          sp_il.via1 = bone_hug_via(pel, 0.42f, 0.44f, 0.78f, {0.0f, 0.2f, 0.96f}, 4.0f);
          sp_il.avoid = {pel, fem, nullptr, nullptr};
          sp_il.belly_joint_override = static_cast<int>(RigJointId::PelvisRoot);
          add_muscle(mesh, std::string("Iliopsoas") + suf, "TA2:2599", "Musculus iliopsoas",
                     "L3", std::string("Femur") + suf, il_o, il_i,
                     side_out(s, {0.20f, 0.0f, 0.98f}), sp_il, MuscleRegionMask::HipThigh, 14.2f, 10.0f, 0.50f);
        }

        // 4d. Tensor Fasciae Latae (TFL) + Iliotibial Band (hugging lateral Vastus Lateralis smoothly!)
        const AnchorPoint tfl_o = resolve_bone_anchor(pel, 0.88f, 0.74f, 0.82f, {0.72f, 0.15f, 0.68f}, 1.0f);
        const AnchorPoint tfl_i = resolve_bone_anchor(fem, 0.92f, 0.72f, 0.56f, {0.96f, 0.0f, 0.22f}, 1.0f);
        MuscleLoftSpec sp_tfl{};
        sp_tfl.width_origin_mm = 22.0f; sp_tfl.width_belly_mm = 28.0f; sp_tfl.width_insert_mm = 18.0f;
        sp_tfl.thick_belly_mm = 14.0f; sp_tfl.u_peak = 0.44f; sp_tfl.t_tendon_prox = 0.05f; sp_tfl.t_tendon_dist = 0.86f;
        sp_tfl.bow_out_mm = 5.0f; sp_tfl.avoid = {fem, pel, nullptr, nullptr};
        sp_tfl.belly_joint_override = j_thigh;
        add_muscle(mesh, std::string("TensorFasciaeLatae") + suf, "TA2:2605", "Musculus tensor fasciae latae",
                   std::string("Pelvis") + suf, std::string("Femur") + suf, tfl_o, tfl_i,
                   side_out(s, {0.86f, 0.0f, 0.50f}), sp_tfl, MuscleRegionMask::HipThigh, 4.4f, 3.0f, 0.48f);

        if (tib) {
          const AnchorPoint itb_o = resolve_bone_anchor(pel, 0.90f, 0.78f, 0.60f, {0.96f, 0.15f, 0.20f}, 0.6f);
          const AnchorPoint itb_i = resolve_bone_anchor(tib, 0.90f, 0.93f, 0.74f, {0.88f, 0.0f, 0.46f}, 0.6f);
          MuscleLoftSpec sp_itb{};
          sp_itb.width_origin_mm = 28.0f; sp_itb.width_belly_mm = 32.0f; sp_itb.width_insert_mm = 18.0f;
          sp_itb.thick_belly_mm = 3.4f; sp_itb.u_peak = 0.50f; sp_itb.bow_out_mm = 1.0f;
          sp_itb.is_aponeurosis = true; sp_itb.flat_inner = 0.88f; sp_itb.avoid = {fem, nullptr, nullptr, nullptr};
          sp_itb.has_via1 = true;
          // Flushly hugs Vastus Lateralis outer contour (`15.0 mm` + distal `9.5 mm`) -> ZERO floating bowstring!
          sp_itb.via1 = bone_hug_via(fem, 0.88f, 0.54f, 0.54f, {0.98f, 0.0f, 0.15f}, 15.0f);
          sp_itb.has_via2 = true;
          sp_itb.via2 = bone_hug_via(fem, 0.90f, 0.22f, 0.58f, {0.96f, 0.0f, 0.25f}, 9.5f);
          sp_itb.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("IliotibialBand") + suf, "TA2:2678", "Tractus iliotibialis",
                     std::string("Pelvis") + suf, std::string("Tibia") + suf, itb_o, itb_i,
                     side_out(s, {0.98f, 0.0f, 0.16f}), sp_itb, MuscleRegionMask::HipThigh, 3.2f, 0.0f, 1.0f);

          // 4e. Sartorius (flush oblique anteromedial strap hugging quadriceps cleanly!)
          const AnchorPoint sar_o = resolve_bone_anchor(pel, 0.86f, 0.68f, 0.88f, {0.45f, 0.0f, 0.88f}, 1.0f);
          const AnchorPoint sar_i = resolve_bone_anchor(tib, 0.12f, 0.88f, 0.62f, {-0.88f, 0.0f, 0.46f}, 1.0f);
          MuscleLoftSpec sp_sar{};
          sp_sar.width_origin_mm = 15.0f; sp_sar.width_belly_mm = 21.0f; sp_sar.width_insert_mm = 10.0f;
          sp_sar.thick_belly_mm = 9.5f; sp_sar.u_peak = 0.48f; sp_sar.t_tendon_prox = 0.05f; sp_sar.t_tendon_dist = 0.90f;
          sp_sar.bow_out_mm = 3.0f; sp_sar.flat_inner = 0.48f; sp_sar.avoid = {fem, nullptr, nullptr, nullptr};
          sp_sar.has_via1 = true;
          sp_sar.via1 = bone_hug_via(fem, 0.34f, 0.50f, 0.86f, {-0.38f, 0.0f, 0.92f}, 23.0f);
          sp_sar.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("Sartorius") + suf, "TA2:2613", "Musculus sartorius",
                     std::string("Pelvis") + suf, std::string("Tibia") + suf, sar_o, sar_i,
                     side_out(s, {-0.30f, 0.0f, 0.95f}), sp_sar, MuscleRegionMask::HipThigh, 2.8f, 0.0f, 0.50f);
        }

        // 4f. Quadriceps Femoris (4 cohesive bone-hugging heads converging into Quadriceps Tendon -> Patella!)
        const AnchorPoint pat_top = pat
            ? resolve_bone_anchor(pat, 0.50f, 0.92f, 0.68f, {0.0f, 0.45f, 0.88f}, 1.0f)
            : resolve_bone_anchor(fem, 0.50f, 0.10f, 0.94f, {0.0f, 0.0f, 1.0f}, 1.0f);
        const AnchorPoint pat_lat = pat
            ? resolve_bone_anchor(pat, 0.86f, 0.82f, 0.66f, {0.55f, 0.30f, 0.78f}, 1.0f)
            : resolve_bone_anchor(fem, 0.75f, 0.10f, 0.92f, {0.4f, 0.0f, 0.9f}, 1.0f);
        const AnchorPoint pat_med = pat
            ? resolve_bone_anchor(pat, 0.16f, 0.76f, 0.66f, {-0.55f, 0.25f, 0.78f}, 1.0f)
            : resolve_bone_anchor(fem, 0.25f, 0.10f, 0.92f, {-0.4f, 0.0f, 0.9f}, 1.0f);
        const std::string pat_nm = pat ? pat->mesh->name : fem->mesh->name;

        {
          // Rectus Femoris
          const AnchorPoint rf_o = resolve_bone_anchor(pel, 0.68f, 0.50f, 0.84f, {0.15f, 0.0f, 0.98f}, 1.0f);
          MuscleLoftSpec sp_rf{};
          sp_rf.width_origin_mm = 15.0f; sp_rf.width_belly_mm = 42.0f; sp_rf.width_insert_mm = 20.0f;
          sp_rf.thick_belly_mm = 26.0f; sp_rf.u_peak = 0.44f; sp_rf.t_tendon_prox = 0.10f; sp_rf.t_tendon_dist = 0.82f;
          sp_rf.bow_out_mm = 3.0f; sp_rf.flat_inner = 0.50f; sp_rf.avoid = {fem, nullptr, nullptr, nullptr};
          sp_rf.has_via1 = true;
          sp_rf.via1 = bone_hug_via(fem, 0.52f, 0.52f, 0.92f, {0.06f, 0.0f, 0.99f}, 16.0f);
          sp_rf.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("RectusFemoris") + suf, "TA2:2615", "Musculus rectus femoris",
                     std::string("Pelvis") + suf, pat_nm, rf_o, pat_top,
                     side_out(s, {0.05f, 0.0f, 0.99f}), sp_rf, MuscleRegionMask::HipThigh, 13.5f, 14.0f, 0.38f);

          // Vastus Lateralis (tightly hugging lateral Femur shaft -> ZERO floating banana handle!)
          const AnchorPoint vl_o = resolve_bone_anchor(fem, 0.90f, 0.82f, 0.46f, {0.92f, 0.0f, 0.36f}, 1.0f);
          MuscleLoftSpec sp_vl{};
          sp_vl.width_origin_mm = 24.0f; sp_vl.width_belly_mm = 54.0f; sp_vl.width_insert_mm = 22.0f;
          sp_vl.thick_belly_mm = 26.0f; sp_vl.u_peak = 0.46f; sp_vl.t_tendon_prox = 0.06f; sp_vl.t_tendon_dist = 0.84f;
          sp_vl.bow_out_mm = 2.0f; sp_vl.flat_inner = 0.46f; sp_vl.avoid = {fem, nullptr, nullptr, nullptr};
          sp_vl.has_via1 = true;
          sp_vl.via1 = bone_hug_via(fem, 0.86f, 0.50f, 0.56f, {0.90f, 0.0f, 0.42f}, 10.0f);
          sp_vl.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("VastusLateralis") + suf, "TA2:2616", "Musculus vastus lateralis",
                     std::string("Femur") + suf, pat_nm, vl_o, pat_lat,
                     side_out(s, {0.86f, 0.0f, 0.50f}), sp_vl, MuscleRegionMask::HipThigh, 34.0f, 18.0f, 0.44f);

          // Vastus Medialis Obliquus (sculpted distal medial teardrop right above patella!)
          const AnchorPoint vm_o = resolve_bone_anchor(fem, 0.24f, 0.68f, 0.54f, {-0.85f, 0.0f, 0.52f}, 1.0f);
          MuscleLoftSpec sp_vm{};
          sp_vm.width_origin_mm = 18.0f; sp_vm.width_belly_mm = 46.0f; sp_vm.width_insert_mm = 20.0f;
          sp_vm.thick_belly_mm = 27.0f; sp_vm.u_peak = 0.66f; sp_vm.t_tendon_prox = 0.06f; sp_vm.t_tendon_dist = 0.90f;
          sp_vm.bow_out_mm = 2.5f; sp_vm.flat_inner = 0.48f; sp_vm.avoid = {fem, nullptr, nullptr, nullptr};
          sp_vm.has_via1 = true;
          sp_vm.via1 = bone_hug_via(fem, 0.20f, 0.34f, 0.72f, {-0.78f, 0.0f, 0.62f}, 11.0f);
          sp_vm.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("VastusMedialis") + suf, "TA2:2618", "Musculus vastus medialis",
                     std::string("Femur") + suf, pat_nm, vm_o, pat_med,
                     side_out(s, {-0.76f, 0.0f, 0.64f}), sp_vm, MuscleRegionMask::HipThigh, 22.0f, 22.0f, 0.52f);

          // Vastus Intermedius (deep anterior femoral sleeve)
          const AnchorPoint vi_o = resolve_bone_anchor(fem, 0.54f, 0.76f, 0.84f, {0.0f, 0.0f, 1.0f}, 1.0f);
          MuscleLoftSpec sp_vi{};
          sp_vi.width_origin_mm = 26.0f; sp_vi.width_belly_mm = 38.0f; sp_vi.width_insert_mm = 20.0f;
          sp_vi.thick_belly_mm = 19.0f; sp_vi.u_peak = 0.46f; sp_vi.t_tendon_prox = 0.06f; sp_vi.t_tendon_dist = 0.82f;
          sp_vi.bow_out_mm = 5.5f; sp_vi.avoid = {fem, nullptr, nullptr, nullptr};
          sp_vi.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("VastusIntermedius") + suf, "TA2:2617", "Musculus vastus intermedius",
                     std::string("Femur") + suf, pat_nm, vi_o, pat_top,
                     side_out(s, {0.0f, 0.0f, 1.0f}), sp_vi, MuscleRegionMask::HipThigh, 18.0f, 10.0f, 0.50f);
        }

        // 4g. Adductor Longus, Adductor Magnus & Gracilis
        {
          const AnchorPoint al_o = resolve_bone_anchor(pel, 0.14f, 0.24f, 0.88f, {-0.35f, 0.0f, 0.92f}, 1.0f);
          const AnchorPoint al_i = resolve_bone_anchor(fem, 0.22f, 0.46f, 0.44f, {-0.90f, 0.0f, 0.25f}, 1.0f);
          MuscleLoftSpec sp_ad{};
          sp_ad.width_origin_mm = 16.0f; sp_ad.width_belly_mm = 36.0f; sp_ad.width_insert_mm = 20.0f;
          sp_ad.thick_belly_mm = 22.0f; sp_ad.u_peak = 0.44f; sp_ad.t_tendon_prox = 0.09f; sp_ad.t_tendon_dist = 0.90f;
          sp_ad.bow_out_mm = 5.0f; sp_ad.avoid = {fem, nullptr, nullptr, nullptr};
          sp_ad.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("AdductorLongus") + suf, "TA2:2624", "Musculus adductor longus",
                     std::string("Pelvis") + suf, std::string("Femur") + suf, al_o, al_i,
                     side_out(s, {-0.76f, 0.0f, 0.64f}), sp_ad, MuscleRegionMask::HipThigh, 10.5f, 8.0f, 0.52f);

          const AnchorPoint am_o = resolve_bone_anchor(pel, 0.22f, 0.12f, 0.48f, {-0.55f, -0.2f, -0.60f}, 1.0f);
          const AnchorPoint am_i = resolve_bone_anchor(fem, 0.16f, 0.16f, 0.42f, {-0.92f, 0.0f, -0.25f}, 1.0f);
          sp_ad.width_origin_mm = 24.0f; sp_ad.width_belly_mm = 46.0f; sp_ad.width_insert_mm = 16.0f;
          sp_ad.thick_belly_mm = 26.0f; sp_ad.u_peak = 0.36f; sp_ad.t_tendon_dist = 0.85f; sp_ad.bow_out_mm = 6.0f;
          add_muscle(mesh, std::string("AdductorMagnus") + suf, "TA2:2626", "Musculus adductor magnus",
                     std::string("Pelvis") + suf, std::string("Femur") + suf, am_o, am_i,
                     side_out(s, {-0.88f, 0.0f, -0.45f}), sp_ad, MuscleRegionMask::HipThigh, 24.5f, 14.0f, 0.56f);

          if (tib) {
            const AnchorPoint gr_o = resolve_bone_anchor(pel, 0.10f, 0.16f, 0.72f, {-0.90f, -0.2f, 0.30f}, 1.0f);
            const AnchorPoint gr_i = resolve_bone_anchor(tib, 0.10f, 0.88f, 0.54f, {-0.98f, 0.0f, 0.10f}, 1.0f);
            MuscleLoftSpec sp_gr{};
            sp_gr.width_origin_mm = 16.0f; sp_gr.width_belly_mm = 24.0f; sp_gr.width_insert_mm = 8.0f;
            sp_gr.thick_belly_mm = 14.0f; sp_gr.u_peak = 0.36f; sp_gr.t_tendon_prox = 0.07f; sp_gr.t_tendon_dist = 0.76f;
            sp_gr.bow_out_mm = 4.0f; sp_gr.avoid = {fem, nullptr, nullptr, nullptr};
            sp_gr.belly_joint_override = j_thigh;
            add_muscle(mesh, std::string("Gracilis") + suf, "TA2:2627", "Musculus gracilis",
                       std::string("Pelvis") + suf, std::string("Tibia") + suf, gr_o, gr_i,
                       side_out(s, {-0.99f, 0.0f, 0.08f}), sp_gr, MuscleRegionMask::HipThigh, 4.2f, 4.0f, 0.52f);
          }
        }

        // 4h. Hamstrings (tightly bone-hugging posterior thigh columns!)
        if (tib) {
          const AnchorPoint bf_o = resolve_bone_anchor(pel, 0.34f, 0.10f, 0.30f, {0.20f, -0.2f, -0.96f}, 1.0f);
          const AnchorPoint bf_i = fib
              ? resolve_bone_anchor(fib, 0.76f, 0.94f, 0.34f, {0.75f, 0.1f, -0.65f}, 1.0f)
              : resolve_bone_anchor(tib, 0.88f, 0.92f, 0.24f, {0.75f, 0.0f, -0.65f}, 1.0f);
          MuscleLoftSpec sp_bf{};
          sp_bf.width_origin_mm = 18.0f; sp_bf.width_belly_mm = 44.0f; sp_bf.width_insert_mm = 11.0f;
          sp_bf.thick_belly_mm = 28.0f; sp_bf.u_peak = 0.44f; sp_bf.t_tendon_prox = 0.10f; sp_bf.t_tendon_dist = 0.78f;
          sp_bf.bow_out_mm = 2.5f; sp_bf.flat_inner = 0.48f; sp_bf.avoid = {fem, nullptr, nullptr, nullptr};
          sp_bf.has_via1 = true;
          sp_bf.via1 = bone_hug_via(fem, 0.68f, 0.50f, 0.14f, {0.42f, 0.0f, -0.90f}, 14.0f);
          sp_bf.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("BicepsFemoris") + suf, "TA2:2631", "Musculus biceps femoris",
                     std::string("Pelvis") + suf, fib ? fib->mesh->name : tib->mesh->name, bf_o, bf_i,
                     side_out(s, {0.42f, 0.0f, -0.90f}), sp_bf, MuscleRegionMask::HipThigh, 15.8f, 11.0f, 0.48f);

          const AnchorPoint st_o = resolve_bone_anchor(pel, 0.24f, 0.10f, 0.30f, {-0.15f, -0.2f, -0.96f}, 1.0f);
          const AnchorPoint st_i = resolve_bone_anchor(tib, 0.16f, 0.90f, 0.32f, {-0.65f, 0.0f, -0.75f}, 1.0f);
          MuscleLoftSpec sp_st = sp_bf;
          sp_st.width_belly_mm = 42.0f; sp_st.thick_belly_mm = 26.0f; sp_st.u_peak = 0.40f; sp_st.t_tendon_dist = 0.72f;
          sp_st.via1 = bone_hug_via(fem, 0.32f, 0.50f, 0.14f, {-0.38f, 0.0f, -0.92f}, 13.0f);
          add_muscle(mesh, std::string("Semitendinosus") + suf, "TA2:2634", "Musculus semitendinosus",
                     std::string("Pelvis") + suf, std::string("Tibia") + suf, st_o, st_i,
                     side_out(s, {-0.38f, 0.0f, -0.92f}), sp_st, MuscleRegionMask::HipThigh, 17.5f, 10.0f, 0.50f);
        }
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }

  // =================================================================================================
  // 5. LOWER LEG & FOOT (`Muscles_LowerLeg`): Sculpted heart-shaped Gastrocnemius tapering cleanly
  //    into ONE sleek shared Achilles Tendon + Soleus, bone-hugging Tibialis Anterior & Fibularis!
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::LowerLeg)) {
    auto mesh = make_region_mesh("FMA:71300", "Muscles_LowerLeg");
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const int j_leg  = static_cast<int>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const int j_foot = static_cast<int>((si == 0) ? RigJointId::FootL : RigJointId::FootR);
      const BoneIndex* fem  = get_b(std::string("Femur") + suf);
      const BoneIndex* tib  = get_b(std::string("Tibia") + suf);
      const BoneIndex* fib  = get_b(std::string("Fibula") + suf);
      const BoneIndex* cal  = get_b(std::string("Cal") + suf);
      const BoneIndex* tal  = get_b(std::string("Tal") + suf);
      const BoneIndex* nav  = get_b(std::string("Nav") + suf);
      const BoneIndex* cub  = get_b(std::string("Cub") + suf);
      const BoneIndex* mcun = get_b(std::string("MedCun") + suf);
      const BoneIndex* fm3  = get_b(std::string("FootMeta3") + suf);

      // 5a. Gastrocnemius (Sculpted twin heads converging into ONE sleek midline Achilles Tendon!)
      if (fem && tib && cal) {
        const AnchorPoint ach_ins = resolve_bone_anchor(cal, 0.50f, 0.48f, 0.05f, {0.0f, 0.0f, -1.0f}, 1.0f);
        const Vec3 ach_mid = bone_hug_via(tib, 0.50f, 0.34f, 0.12f, {0.0f, 0.0f, -1.0f}, 14.0f);

        const AnchorPoint gm_o = resolve_bone_anchor(fem, 0.26f, 0.08f, 0.18f, {-0.30f, 0.0f, -0.95f}, 1.0f);
        MuscleLoftSpec sp_gm{};
        sp_gm.width_origin_mm = 15.0f; sp_gm.width_belly_mm = 38.0f; sp_gm.width_insert_mm = 9.0f;
        sp_gm.thick_belly_mm = 26.0f; sp_gm.u_peak = 0.32f; sp_gm.t_tendon_prox = 0.06f; sp_gm.t_tendon_dist = 0.56f;
        sp_gm.bow_out_mm = 2.0f; sp_gm.flat_inner = 0.48f; sp_gm.avoid = {tib, fib, nullptr, nullptr};
        sp_gm.has_via1 = true; sp_gm.via1 = bone_hug_via(tib, 0.26f, 0.72f, 0.12f, {-0.35f, 0.0f, -0.94f}, 16.0f);
        sp_gm.has_via2 = true; sp_gm.via2 = ach_mid;
        sp_gm.belly_joint_override = j_leg;
        add_muscle(mesh, std::string("GastrocnemiusMedial") + suf, "TA2:2650", "Musculus gastrocnemius (caput mediale)",
                   std::string("Femur") + suf, std::string("Cal") + suf, gm_o, ach_ins,
                   side_out(s, {-0.30f, 0.0f, -0.95f}), sp_gm, MuscleRegionMask::LowerLeg, 21.0f, 17.0f, 0.50f);

        const AnchorPoint gl_o = resolve_bone_anchor(fem, 0.80f, 0.08f, 0.18f, {0.32f, 0.0f, -0.94f}, 1.0f);
        MuscleLoftSpec sp_gl = sp_gm;
        sp_gl.width_belly_mm = 34.0f; sp_gl.thick_belly_mm = 23.0f; sp_gl.u_peak = 0.28f; sp_gl.t_tendon_dist = 0.52f;
        sp_gl.via1 = bone_hug_via(tib, 0.78f, 0.76f, 0.12f, {0.38f, 0.0f, -0.92f}, 14.0f);
        sp_gl.via2 = ach_mid;
        add_muscle(mesh, std::string("GastrocnemiusLateral") + suf, "TA2:2649", "Musculus gastrocnemius (caput laterale)",
                   std::string("Femur") + suf, std::string("Cal") + suf, gl_o, ach_ins,
                   side_out(s, {0.34f, 0.0f, -0.94f}), sp_gl, MuscleRegionMask::LowerLeg, 13.5f, 12.0f, 0.48f);

        // 5b. Soleus + Sleek Achilles Tendon Core (`Tendo calcaneus`)
        const AnchorPoint sol_o = resolve_bone_anchor(tib, 0.58f, 0.82f, 0.16f, {0.15f, 0.0f, -0.98f}, 1.0f);
        MuscleLoftSpec sp_sol{};
        sp_sol.width_origin_mm = 26.0f; sp_sol.width_belly_mm = 50.0f; sp_sol.width_insert_mm = 11.5f;
        sp_sol.thick_belly_mm = 20.0f; sp_sol.u_peak = 0.42f; sp_sol.t_tendon_prox = 0.05f; sp_sol.t_tendon_dist = 0.70f;
        sp_sol.bow_out_mm = 3.0f; sp_sol.flat_inner = 0.46f; sp_sol.avoid = {tib, fib, nullptr, nullptr};
        sp_sol.has_via1 = true;
        sp_sol.via1 = bone_hug_via(tib, 0.52f, 0.52f, 0.12f, {0.05f, 0.0f, -0.99f}, 12.0f);
        sp_sol.belly_joint_override = j_leg;
        add_muscle(mesh, std::string("SoleusAchilles") + suf, "TA2:2651", "Musculus soleus (tendo calcaneus)",
                   std::string("Tibia") + suf, std::string("Cal") + suf, sol_o, ach_ins,
                   side_out(s, {0.05f, 0.0f, -0.99f}), sp_sol, MuscleRegionMask::LowerLeg, 46.0f, 25.0f, 0.84f);
      }

      // 5c. Tibialis Anterior (flush anterolateral shin muscle hugging Tibia!)
      if (tib) {
        const BoneIndex* ta_tgt = mcun ? mcun : (nav ? nav : tal);
        if (ta_tgt) {
          const AnchorPoint ta_o = resolve_bone_anchor(tib, 0.74f, 0.86f, 0.76f, {0.65f, 0.0f, 0.75f}, 1.0f);
          const AnchorPoint ta_i = resolve_bone_anchor(ta_tgt, 0.20f, 0.56f, 0.64f, {-0.55f, 0.45f, 0.65f}, 1.0f);
          MuscleLoftSpec sp_ta{};
          sp_ta.width_origin_mm = 16.0f; sp_ta.width_belly_mm = 26.0f; sp_ta.width_insert_mm = 7.0f;
          sp_ta.thick_belly_mm = 18.0f; sp_ta.u_peak = 0.32f; sp_ta.t_tendon_prox = 0.05f; sp_ta.t_tendon_dist = 0.68f;
          sp_ta.bow_out_mm = 2.0f; sp_ta.flat_inner = 0.46f; sp_ta.avoid = {tib, tal, nullptr, nullptr};
          sp_ta.has_via1 = true;
          sp_ta.via1 = bone_hug_via(tib, 0.74f, 0.56f, 0.82f, {0.55f, 0.0f, 0.84f}, 8.0f);
          sp_ta.has_via2 = true;
          sp_ta.via2 = bone_hug_via(tib, 0.45f, 0.10f, 0.88f, {0.0f, 0.0f, 1.0f}, 5.0f);
          sp_ta.belly_joint_override = j_leg;
          add_muscle(mesh, std::string("TibialisAnterior") + suf, "TA2:2639", "Musculus tibialis anterior",
                     std::string("Tibia") + suf, ta_tgt->mesh->name, ta_o, ta_i,
                     side_out(s, {0.52f, 0.0f, 0.85f}), sp_ta, MuscleRegionMask::LowerLeg, 10.6f, 9.0f, 0.72f);
        }
      }

      // 5d. Fibularis Longus (tightly hugging lateral Fibula & passing cleanly behind lateral malleolus!)
      if (fib) {
        const BoneIndex* fl_tgt = cub ? cub : cal;
        if (fl_tgt) {
          const AnchorPoint fl_o = resolve_bone_anchor(fib, 0.78f, 0.88f, 0.46f, {0.96f, 0.0f, 0.10f}, 1.0f);
          const AnchorPoint fl_i = resolve_bone_anchor(fl_tgt, 0.84f, 0.36f, 0.52f, {0.85f, -0.25f, 0.10f}, 1.0f);
          MuscleLoftSpec sp_fl{};
          sp_fl.width_origin_mm = 14.0f; sp_fl.width_belly_mm = 22.0f; sp_fl.width_insert_mm = 6.5f;
          sp_fl.thick_belly_mm = 14.5f; sp_fl.u_peak = 0.30f; sp_fl.t_tendon_prox = 0.06f; sp_fl.t_tendon_dist = 0.65f;
          sp_fl.bow_out_mm = 2.0f; sp_fl.flat_inner = 0.46f; sp_fl.avoid = {fib, tib, nullptr, nullptr};
          sp_fl.has_via1 = true;
          sp_fl.via1 = bone_hug_via(fib, 0.86f, 0.56f, 0.46f, {0.98f, 0.0f, -0.08f}, 7.0f);
          sp_fl.has_via2 = true;
          sp_fl.via2 = bone_hug_via(fib, 0.84f, 0.08f, 0.22f, {0.75f, 0.0f, -0.65f}, 4.0f);
          sp_fl.belly_joint_override = j_leg;
          add_muscle(mesh, std::string("FibularisLongus") + suf, "TA2:2645", "Musculus fibularis longus",
                     std::string("Fibula") + suf, fl_tgt->mesh->name, fl_o, fl_i,
                     side_out(s, {0.98f, 0.0f, -0.10f}), sp_fl, MuscleRegionMask::LowerLeg, 10.2f, 10.0f, 0.62f);
        }
      }

      // 5e. Extensor Digitorum Longus (tightly hugging anterior Fibula/interosseous trough!)
      if (fib && (fm3 || nav || tal)) {
        const BoneIndex* edl_tgt = fm3 ? fm3 : (nav ? nav : tal);
        const AnchorPoint edl_o = resolve_bone_anchor(fib, 0.50f, 0.84f, 0.74f, {0.55f, 0.0f, 0.82f}, 1.0f);
        const AnchorPoint edl_i = resolve_bone_anchor(edl_tgt, 0.50f, 0.78f, 0.56f, {0.0f, 0.90f, 0.40f}, 1.0f);
        MuscleLoftSpec sp_edl{};
        sp_edl.width_origin_mm = 13.0f; sp_edl.width_belly_mm = 19.0f; sp_edl.width_insert_mm = 7.0f;
        sp_edl.thick_belly_mm = 13.0f; sp_edl.u_peak = 0.34f; sp_edl.t_tendon_prox = 0.06f; sp_edl.t_tendon_dist = 0.68f;
        sp_edl.bow_out_mm = 2.0f; sp_edl.flat_inner = 0.48f; sp_edl.avoid = {fib, tib, tal, nullptr};
        sp_edl.has_via1 = true;
        sp_edl.via1 = bone_hug_via(fib, 0.45f, 0.54f, 0.82f, {0.50f, 0.0f, 0.86f}, 7.0f);
        sp_edl.has_via2 = true;
        sp_edl.via2 = bone_hug_via(tib, 0.72f, 0.08f, 0.88f, {0.35f, 0.0f, 0.94f}, 4.5f);
        sp_edl.belly_joint_override = j_leg;
        add_muscle(mesh, std::string("ExtensorDigitorumLongus") + suf, "TA2:2640", "Musculus extensor digitorum longus",
                   std::string("Fibula") + suf, edl_tgt->mesh->name, edl_o, edl_i,
                   side_out(s, {0.65f, 0.0f, 0.75f}), sp_edl, MuscleRegionMask::LowerLeg, 5.8f, 11.0f, 0.48f);
      }

      // 5f. Plantar Aponeurosis (tucked neatly inside plantar foot arch!)
      if (cal && (fm3 || cub || nav)) {
        const BoneIndex* pa_tgt = fm3 ? fm3 : (cub ? cub : nav);
        const AnchorPoint pa_o = resolve_bone_anchor(cal, 0.50f, 0.18f, 0.34f, {0.0f, -1.0f, 0.0f}, 2.2f);
        const AnchorPoint pa_i = resolve_bone_anchor(pa_tgt, 0.50f, 0.24f, 0.74f, {0.0f, -1.0f, 0.0f}, 2.2f);
        MuscleLoftSpec sp_pa{};
        sp_pa.width_origin_mm = 11.0f; sp_pa.width_belly_mm = 16.0f; sp_pa.width_insert_mm = 18.0f;
        sp_pa.thick_belly_mm = 2.8f; sp_pa.u_peak = 0.58f; sp_pa.bow_out_mm = 0.8f;
        sp_pa.is_aponeurosis = true; sp_pa.flat_inner = 0.85f;
        sp_pa.belly_joint_override = j_foot;
        add_muscle(mesh, std::string("PlantarAponeurosis") + suf, "TA2:2690", "Aponeurosis plantaris",
                   std::string("Cal") + suf, pa_tgt->mesh->name, pa_o, pa_i,
                   {0.0f, -1.0f, 0.0f}, sp_pa, MuscleRegionMask::LowerLeg, 2.2f, 0.0f, 1.0f);
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }

  return res;
}

namespace {

struct BoneCortexSample {
  Vec3 pos;
  Vec3 norm;
  uint16_t part_idx = 0u;
};

struct BoneCortexHash {
  float cell = 0.022f;  // Matches 22 mm query radius so spatial lookup stays 3x3x3 (rad=1, 4.6x faster!)
  std::vector<BoneCortexSample> samples;
  std::vector<std::string> part_names;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
  }

  static bool is_bone_cortex_part(const std::string& n) noexcept {
    if (n.rfind("Muscles_", 0) == 0 || n.rfind("Ligaments_", 0) == 0 ||
        n.rfind("Nerves_", 0) == 0 || n.rfind("Vascular_", 0) == 0 ||
        n.rfind("Lymph_", 0) == 0 || n.rfind("Organ_", 0) == 0 ||
        n.rfind("Fascia_", 0) == 0 || n.rfind("Adipose_", 0) == 0 ||
        n.rfind("DriveSim_", 0) == 0 || n.rfind("Surgery_", 0) == 0) {
      return false;
    }
    if (n.find("Cartilage") != std::string::npos && n != "HyalineCostalCartilages20") return false;
    if (n.find("Meniscus") != std::string::npos || n.find("Labrum") != std::string::npos) return false;
    return true;
  }

  void build(const ProceduralSkeleton& skel) {
    samples.clear();
    part_names.clear();
    grid.clear();
    for (const auto& p : skel.parts) {
      if (!is_bone_cortex_part(p.name)) continue;
      const size_t nv = p.positions.size() / 3u;
      if (nv == 0u || p.normals.size() != nv * 3u) continue;
      const uint16_t pidx = static_cast<uint16_t>(part_names.size());
      part_names.push_back(p.name);
      const size_t step = (nv > 8000u) ? 2u : 1u;
      for (size_t i = 0; i < nv; i += step) {
        const Vec3 vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
        const Vec3 vn = normalize({p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]});
        const uint32_t sid = static_cast<uint32_t>(samples.size());
        samples.push_back({vp, vn, pidx});
        const int ix = static_cast<int>(std::floor(vp.x / cell));
        const int iy = static_cast<int>(std::floor(vp.y / cell));
        const int iz = static_cast<int>(std::floor(vp.z / cell));
        grid[key(ix, iy, iz)].push_back(sid);
      }
    }
  }

  bool nearest_aligned(const Vec3& q, const Vec3& q_nrm, float max_r,
                       bool require_same_hemi, BoneCortexSample& out_s, float& out_d) const {
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    float best_d2 = max_r * max_r;
    uint32_t best_i = 0xFFFFFFFFu;
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
          if (it == grid.end()) continue;
          for (uint32_t sid : it->second) {
            const auto& s = samples[sid];
            if (require_same_hemi && dot(q_nrm, s.norm) < 0.15f) continue;
            const Vec3 d = s.pos - q;
            const float d2 = dot(d, d);
            if (d2 < best_d2) { best_d2 = d2; best_i = sid; }
          }
        }
    if (best_i == 0xFFFFFFFFu) return false;
    out_s = samples[best_i];
    out_d = std::sqrt(best_d2);
    return true;
  }
};

bool is_eyeball_vertex(uint8_t vm) noexcept {
  return vm == static_cast<uint8_t>(BoneMaterialKind::ScleraCornea) ||
         vm == static_cast<uint8_t>(BoneMaterialKind::IrisBlue);
}

bool is_auditable_muscle_vertex(uint8_t vm) noexcept {
  // Audit striated muscle bellies [50..71], fatigued bellies, and deep fasciae/aponeuroses;
  // skip eyeballs (42/43) and pure collagen tendon entheses [72..99] inserting into bone periosteum.
  if (is_eyeball_vertex(vm)) return false;
  if (vm >= 50u && vm < 72u) return true;
  if (vm == static_cast<uint8_t>(BoneMaterialKind::SkeletalMuscleBelly) ||
      vm == static_cast<uint8_t>(BoneMaterialKind::FatiguedStrainedMuscle) ||
      vm == static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis)) {
    return true;
  }
  return false;
}

}  // namespace

MuscleBonePenetrationReport audit_muscle_bone_clearance(
    const ProceduralSkeleton& skel, float clearance_tol_mm, bool emit_stderr_warnings) {
  MuscleBonePenetrationReport rep{};
  BoneCortexHash bhash;
  bhash.build(skel);
  if (bhash.samples.empty()) return rep;

  const float tol_m = -std::max(0.0f, clearance_tol_mm) * 0.001f;
  std::vector<float> pen_depths_mm;

  for (const auto& part : skel.parts) {
    if (part.name.rfind("Muscles_", 0) != 0) continue;
    const size_t nv = part.positions.size() / 3u;
    if (nv == 0u || part.normals.size() != nv * 3u) continue;
    const bool has_vm = (part.vertex_material.size() == nv);

    // Connected-component labeling so localized 100%-piercing straps (e.g. Ischiocavernosus) never hide in global averages!
    std::vector<uint32_t> parent(nv);
    for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
    auto find_r = [&](uint32_t x) {
      while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
      return x;
    };
    for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
      const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
      if (a < nv && b < nv && c < nv) {
        const uint32_t ra = find_r(a), rb = find_r(b), rc = find_r(c);
        if (ra != rb) parent[rb] = ra;
        if (ra != rc) parent[rc] = ra;
      }
    }
    struct CompBoneStat { size_t total = 0u, pen = 0u; float max_mm = 0.0f; Vec3 ctr{}; };
    std::unordered_map<uint32_t, CompBoneStat> cstat;

    for (size_t i = 0; i < nv; ++i) {
      const uint8_t vm = has_vm ? part.vertex_material[i] : static_cast<uint8_t>(part.material);
      if (!is_auditable_muscle_vertex(vm)) continue;
      ++rep.total_belly_verts;
      const Vec3 vp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
      const Vec3 vn = normalize({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
      auto& cs = cstat[find_r(static_cast<uint32_t>(i))];
      ++cs.total;
      cs.ctr = cs.ctr + vp;
      BoneCortexSample bs{};
      float d = 0.0f;
      if (!bhash.nearest_aligned(vp, vn, 0.022f, false, bs, d)) continue;
      const float sd = dot(vp - bs.pos, bs.norm);
      if (sd < tol_m && sd > -0.020f) {
        const float depth_mm = (tol_m - sd) * 1000.0f;
        ++rep.penetrating_verts;
        ++cs.pen;
        cs.max_mm = std::max(cs.max_mm, depth_mm);
        pen_depths_mm.push_back(depth_mm);
        if (depth_mm > rep.max_penetration_mm) {
          rep.max_penetration_mm = depth_mm;
          rep.worst_muscle_part = part.name;
          rep.worst_bone_part = bhash.part_names[bs.part_idx];
          rep.worst_pos_m = {vp.x, vp.y, vp.z};
        }
      }
    }
    for (const auto& [r, cs] : cstat) {
      if (cs.total < 24u) continue;
      const float pct = 100.0f * static_cast<float>(cs.pen) / static_cast<float>(cs.total);
      if (pct > rep.worst_component_pen_pct) rep.worst_component_pen_pct = pct;
      if (pct > 18.0f) {
        ++rep.flagged_components;
        if (emit_stderr_warnings) {
          const Vec3 c = cs.ctr * (1.0f / static_cast<float>(cs.total));
          std::fprintf(stderr,
                       "[bs_muscle_validator] WARNING: Localized bone piercing in %s "
                       "(verts=%zu/%zu = %.1f%%, max=%.1fmm, ctr=[%.3f,%.3f,%.3f]m)\n",
                       part.name.c_str(), cs.pen, cs.total, pct, cs.max_mm, c.x, c.y, c.z);
        }
      }
    }
  }
  if (!pen_depths_mm.empty()) {
    std::sort(pen_depths_mm.begin(), pen_depths_mm.end());
    const size_t p99_i = std::min(pen_depths_mm.size() - 1u, (pen_depths_mm.size() * 99u) / 100u);
    rep.p99_penetration_mm = pen_depths_mm[p99_i];
  }
  return rep;
}

size_t resolve_muscle_bone_penetrations(
    ProceduralSkeleton& skel, float min_clearance_mm, int iterations) {
  BoneCortexHash bhash;
  bhash.build(skel);
  if (bhash.samples.empty()) return 0u;

  const float min_c = std::clamp(min_clearance_mm, 0.4f, 6.0f) * 0.001f;
  size_t total_resolved = 0u;

  for (auto& part : skel.parts) {
    if (part.name.rfind("Muscles_", 0) != 0) continue;
    const float part_min_c = (part.name == "Muscles_HeadNeck") ? std::min(min_c, 0.00045f) : min_c;
    const size_t nv = part.positions.size() / 3u;
    if (nv == 0u || part.indices.empty()) continue;
    if (part.normals.size() != nv * 3u) finalize_mesh_normals(part);
    const bool has_vm = (part.vertex_material.size() == nv);

    std::vector<std::vector<uint32_t>> adj(nv);
    for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
      const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
      if (a < nv && b < nv && c < nv) {
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
      }
    }

    for (int it = 0; it < std::max(1, iterations); ++it) {
      std::vector<Vec3> push(nv, {0.0f, 0.0f, 0.0f});
      size_t iter_hits = 0u;
      for (size_t i = 0; i < nv; ++i) {
        const uint8_t vm = has_vm ? part.vertex_material[i] : static_cast<uint8_t>(part.material);
        if (!is_auditable_muscle_vertex(vm)) continue;
        const Vec3 vp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
        const Vec3 vn = normalize({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
        BoneCortexSample bs{};
        float d = 0.0f;
        if (bhash.nearest_aligned(vp, vn, 0.022f, false, bs, d)) {
          const float sd = dot(vp - bs.pos, bs.norm);
          const float req_c = (dot(vn, bs.norm) > 0.10f) ? part_min_c : (0.55f * part_min_c);
          if (sd < req_c && sd > -0.020f) {
            const float mag = std::min(0.016f, req_c - sd);
            push[i] = bs.norm * mag;
            ++iter_hits;
          }
        }
      }
      if (iter_hits == 0u) break;
      total_resolved += iter_hits;

      for (int sp = 0; sp < 2; ++sp) {
        std::vector<Vec3> next_p = push;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          Vec3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + push[nb];
          avg = avg * (1.0f / static_cast<float>(adj[i].size()));
          const float m_self = length(push[i]);
          const float m_avg = length(avg);
          if (m_self > 1e-6f) {
            const Vec3 blended = push[i] * 0.78f + avg * 0.22f;
            const float mb = length(blended);
            next_p[i] = (mb > 1e-6f && mb < m_self) ? (blended * (m_self / mb)) : blended;
          } else if (m_avg > 1e-5f) {
            next_p[i] = avg * 0.45f;
          }
        }
        push = std::move(next_p);
      }

      for (size_t i = 0; i < nv; ++i) {
        if (length(push[i]) > 1e-6f) {
          part.positions[i * 3u + 0u] += push[i].x;
          part.positions[i * 3u + 1u] += push[i].y;
          part.positions[i * 3u + 2u] += push[i].z;
        }
      }
      finalize_mesh_normals(part);
    }
  }
  return total_resolved;
}

namespace {

// Fast union-find connected-component labeling across all `Muscles_*` parts so every individual
// muscle/sheet gets a unique `comp_id` for systemic inter-muscle & fascia contact auditing!
struct MuscleCompVertex {
  Vec3 pos;
  Vec3 norm;
  uint32_t comp_id = 0u;
  uint16_t part_idx = 0u;
  uint32_t local_v = 0u;
  uint8_t vm = 50u;
};

struct MuscleContactHash {
  float cell = 0.014f;
  std::vector<MuscleCompVertex> verts;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;
  std::unordered_map<int64_t, std::vector<uint32_t>> fascia_grid;  // Fast dedicated index for DeepFasciaAponeurosis!
  size_t num_components = 0u;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
  }

  void build(const ProceduralSkeleton& skel,
             std::vector<std::vector<uint32_t>>& out_part_comp,
             bool include_tendons = false,
             bool include_eyeballs = false) {
    verts.clear();
    grid.clear();
    fascia_grid.clear();
    out_part_comp.assign(skel.parts.size(), {});
    uint32_t next_comp = 1u;
    constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);

    for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
      const auto& part = skel.parts[pi];
      if (part.name.rfind("Muscles_", 0) != 0) continue;
      const size_t nv = part.positions.size() / 3u;
      if (nv == 0u || part.normals.size() != nv * 3u) continue;

      std::vector<uint32_t> parent(nv);
      for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
      auto find_r = [&](uint32_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
      };
      auto unite = [&](uint32_t a, uint32_t b) {
        const uint32_t ra = find_r(a), rb = find_r(b);
        if (ra != rb) parent[rb] = ra;
      };
      for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
        const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
        if (a < nv && b < nv && c < nv) { unite(a, b); unite(b, c); }
      }
      std::unordered_map<uint32_t, uint32_t> root_to_id;
      out_part_comp[pi].resize(nv, 0u);
      const bool has_vm = (part.vertex_material.size() == nv);
      const bool is_hip_part = (part.name == "Muscles_HipThigh");
      for (size_t i = 0; i < nv; ++i) {
        const uint32_t r = find_r(static_cast<uint32_t>(i));
        auto [it, ins] = root_to_id.emplace(r, next_comp);
        if (ins) ++next_comp;
        const uint32_t cid = it->second;
        out_part_comp[pi][i] = cid;

        const uint8_t vm = has_vm ? part.vertex_material[i] : static_cast<uint8_t>(part.material);
        if (is_eyeball_vertex(vm) && !include_eyeballs) continue;
        if (!include_tendons && !is_eyeball_vertex(vm) && !is_auditable_muscle_vertex(vm)) continue;
        const Vec3 vp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
        const Vec3 vn = normalize({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
        const uint32_t vid = static_cast<uint32_t>(verts.size());
        verts.push_back({vp, vn, cid, static_cast<uint16_t>(pi), static_cast<uint32_t>(i), vm});
        const int64_t hk = key(static_cast<int>(std::floor(vp.x / cell)),
                               static_cast<int>(std::floor(vp.y / cell)),
                               static_cast<int>(std::floor(vp.z / cell)));
        grid[hk].push_back(vid);
        if (is_hip_part && vm == kFascia) fascia_grid[hk].push_back(vid);
      }
    }
    num_components = static_cast<size_t>(next_comp - 1u);
  }

  bool nearest_other_comp(const Vec3& q, uint32_t my_comp, float max_r,
                          MuscleCompVertex& out_v, float& out_d,
                          int filter_fascia = 0) const {
    const auto& gmap = (filter_fascia == 1) ? fascia_grid : grid;
    if (gmap.empty()) return false;
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    float best_d2 = max_r * max_r;
    uint32_t best_i = 0xFFFFFFFFu;
    constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = gmap.find(key(cx + dx, cy + dy, cz + dz));
          if (it == gmap.end()) continue;
          for (uint32_t vid : it->second) {
            const auto& cand = verts[vid];
            if (cand.comp_id == my_comp) continue;
            if (filter_fascia == -1 && cand.vm == kFascia) continue;
            const Vec3 d = cand.pos - q;
            const float d2 = dot(d, d);
            if (d2 < best_d2) { best_d2 = d2; best_i = vid; }
          }
        }
    if (best_i == 0xFFFFFFFFu) return false;
    out_v = verts[best_i];
    out_d = std::sqrt(best_d2);
    return true;
  }
};

}  // namespace

MuscleMuscleContactReport audit_muscle_muscle_interpenetration(
    const ProceduralSkeleton& skel, float overlap_tol_mm, bool emit_stderr_warnings) {
  MuscleMuscleContactReport rep{};
  std::vector<std::vector<uint32_t>> part_comp;
  MuscleContactHash mhash;
  mhash.build(skel, part_comp);
  rep.distinct_components = mhash.num_components;
  if (mhash.verts.empty()) return rep;

  const float tol_m = -std::max(0.0f, overlap_tol_mm) * 0.001f;
  constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
  std::vector<float> depths_mm;
  struct CompStat { uint16_t part_idx = 0u; size_t total = 0u, hits = 0u; float max_mm = 0.0f; Vec3 ctr{}; };
  std::unordered_map<uint32_t, CompStat> cstats;

  for (const auto& mv : mhash.verts) {
    ++rep.total_audited_verts;
    auto& cs = cstats[mv.comp_id];
    cs.part_idx = mv.part_idx;
    ++cs.total;
    cs.ctr = cs.ctr + mv.pos;

    bool hit = false;
    float depth_mm = 0.0f;

    // A) Same-facing fascia piercing check: detects a deeper muscle belly (e.g. Vastus Lateralis)
    //    poking OUTWARD through the superficial face of an overlying aponeurosis (Iliotibial Band)!
    if (mv.vm != kFascia && skel.parts[mv.part_idx].name == "Muscles_HipThigh") {
      MuscleCompVertex f_other{};
      float fd = 0.0f;
      if (mhash.nearest_other_comp(mv.pos, mv.comp_id, 0.011f, f_other, fd, /*filter_fascia=*/1)) {
        const float nd = dot(mv.norm, f_other.norm);
        const float sd = dot(mv.pos - f_other.pos, f_other.norm);
        const float tang_d = length((mv.pos - f_other.pos) - f_other.norm * sd);
        if (nd > 0.62f && sd > 0.0016f && sd < 0.012f && tang_d < 0.0055f) {
          hit = true;
          depth_mm = sd * 1000.0f;
          ++rep.fascia_pierce_verts;
        }
      }
    }

    // B) Opposing-face & oblique-strap volumetric interpenetration check
    if (!hit) {
      MuscleCompVertex other{};
      float d = 0.0f;
      if (mhash.nearest_other_comp(mv.pos, mv.comp_id, 0.010f, other, d)) {
        const bool is_fine_zone = (skel.parts[mv.part_idx].name == "Muscles_HeadNeck") ||
                                  (skel.parts[mv.part_idx].name == "Muscles_HipThigh" &&
                                   mv.pos.y < 0.94f && std::fabs(mv.pos.x) < 0.14f);
        const float nd_cap = is_fine_zone ? +0.10f : -0.15f;
        if (dot(mv.norm, other.norm) <= nd_cap) {
          const float sd = dot(mv.pos - other.pos, other.norm);
          const float eff_tol = is_fine_zone ? std::min(tol_m, -0.0014f) : tol_m;
          if (sd < eff_tol && sd > -0.010f) {
            hit = true;
            depth_mm = (eff_tol - sd) * 1000.0f;
          }
        }
      }
    }

    if (hit) {
      ++rep.interpenetrating_verts;
      ++cs.hits;
      cs.max_mm = std::max(cs.max_mm, depth_mm);
      depths_mm.push_back(depth_mm);
      if (depth_mm > rep.max_interpenetration_mm) {
        rep.max_interpenetration_mm = depth_mm;
        rep.worst_muscle_part = skel.parts[mv.part_idx].name;
      }
    }
  }
  for (const auto& [cid, cs] : cstats) {
    if (cs.total < 24u) continue;
    const float pct = 100.0f * static_cast<float>(cs.hits) / static_cast<float>(cs.total);
    if (pct > rep.worst_component_overlap_pct) rep.worst_component_overlap_pct = pct;
    if (pct > 30.0f) {
      ++rep.flagged_components;
      if (emit_stderr_warnings) {
        const Vec3 c = cs.ctr * (1.0f / static_cast<float>(cs.total));
        std::fprintf(stderr,
                     "[bs_muscle_validator] WARNING: High localized muscle/fascia overlap in %s "
                     "(verts=%zu/%zu = %.1f%%, max=%.1fmm, ctr=[%.3f,%.3f,%.3f]m)\n",
                     skel.parts[cs.part_idx].name.c_str(), cs.hits, cs.total, pct, cs.max_mm, c.x, c.y, c.z);
      }
    }
  }
  if (!depths_mm.empty()) {
    std::sort(depths_mm.begin(), depths_mm.end());
    const size_t p99_i = std::min(depths_mm.size() - 1u, (depths_mm.size() * 99u) / 100u);
    rep.p99_interpenetration_mm = depths_mm[p99_i];
  }
  return rep;
}

size_t resolve_muscle_muscle_contacts(
    ProceduralSkeleton& skel, float target_gap_mm, int iterations) {
  const float gap_m = std::clamp(target_gap_mm, 0.0f, 3.0f) * 0.001f;
  constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
  size_t total_resolved = 0u;

  for (int it = 0; it < std::max(1, iterations); ++it) {
    std::vector<std::vector<uint32_t>> part_comp;
    MuscleContactHash mhash;
    mhash.build(skel, part_comp);
    if (mhash.verts.empty()) break;

    std::vector<std::vector<Vec3>> pushes(skel.parts.size());
    for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
      if (skel.parts[pi].name.rfind("Muscles_", 0) == 0) {
        pushes[pi].assign(skel.parts[pi].positions.size() / 3u, {0.0f, 0.0f, 0.0f});
      }
    }

    size_t iter_hits = 0u;
    for (const auto& mv : mhash.verts) {
      // 1) Same-facing fascia drape solver: if a thigh muscle belly (Vastus Lateralis) pokes OUTWARD
      //    through overlying DeepFasciaAponeurosis (Iliotibial Band), tuck the protruding belly nub
      //    smoothly inward AND lift the overlying fascia cleanly outward -> ZERO red nubs through ITB!
      if (mv.vm != kFascia && skel.parts[mv.part_idx].name == "Muscles_HipThigh") {
        MuscleCompVertex f_other{};
        float fd = 0.0f;
        if (mhash.nearest_other_comp(mv.pos, mv.comp_id, 0.012f, f_other, fd, /*filter_fascia=*/1)) {
          const float nd = dot(mv.norm, f_other.norm);
          const float sd = dot(mv.pos - f_other.pos, f_other.norm);
          const float tang_d = length((mv.pos - f_other.pos) - f_other.norm * sd);
          if (nd > 0.55f && sd > 0.0003f && sd < 0.014f && tang_d < 0.0068f) {
            const float tuck_m = std::min(0.0110f, 0.85f * (sd + 0.0016f));
            const float lift_f = std::min(0.0085f, 0.55f * (sd + 0.0016f));
            pushes[mv.part_idx][mv.local_v] = f_other.norm * (-tuck_m);
            if (length(pushes[f_other.part_idx][f_other.local_v]) < lift_f) {
              pushes[f_other.part_idx][f_other.local_v] = f_other.norm * lift_f;
            }
            ++iter_hits;
            continue;
          }
        }
      }

      // 2) Symmetric opposing-face & oblique-strap fascial-plane separation
      MuscleCompVertex other{};
      float d = 0.0f;
      if (!mhash.nearest_other_comp(mv.pos, mv.comp_id, 0.010f, other, d)) continue;
      const bool is_fine_zone = (skel.parts[mv.part_idx].name == "Muscles_HeadNeck") ||
                                (skel.parts[mv.part_idx].name == "Muscles_HipThigh" &&
                                 mv.pos.y < 0.94f && std::fabs(mv.pos.x) < 0.14f);
      const float nd_cap = is_fine_zone ? +0.10f : -0.15f;
      if (dot(mv.norm, other.norm) > nd_cap) continue;
      const float sd = dot(mv.pos - other.pos, other.norm);
      if (sd < gap_m && sd > -0.010f) {
        const float mag = std::min(0.0055f, 0.55f * (gap_m - sd));
        pushes[mv.part_idx][mv.local_v] = other.norm * mag;
        ++iter_hits;
      }
    }
    if (iter_hits == 0u) break;
    total_resolved += iter_hits;

    for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
      if (pushes[pi].empty()) continue;
      auto& part = skel.parts[pi];
      const size_t nv = pushes[pi].size();
      std::vector<std::vector<uint32_t>> adj(nv);
      for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
        const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
        if (a < nv && b < nv && c < nv) {
          adj[a].push_back(b); adj[a].push_back(c);
          adj[b].push_back(a); adj[b].push_back(c);
          adj[c].push_back(a); adj[c].push_back(b);
        }
      }
      auto& pvec = pushes[pi];
      for (int sp = 0; sp < 2; ++sp) {
        std::vector<Vec3> next_p = pvec;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          Vec3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + pvec[nb];
          avg = avg * (1.0f / static_cast<float>(adj[i].size()));
          const float m_self = length(pvec[i]);
          if (m_self > 1e-6f) {
            const Vec3 bl = pvec[i] * 0.78f + avg * 0.22f;
            const float mb = length(bl);
            next_p[i] = (mb > 1e-6f && mb < m_self) ? (bl * (m_self / mb)) : bl;
          } else {
            next_p[i] = avg * 0.45f;
          }
        }
        pvec = std::move(next_p);
      }
      bool mod = false;
      for (size_t i = 0; i < nv; ++i) {
        if (length(pvec[i]) > 1e-6f) {
          part.positions[i * 3u + 0u] += pvec[i].x;
          part.positions[i * 3u + 1u] += pvec[i].y;
          part.positions[i * 3u + 2u] += pvec[i].z;
          mod = true;
        }
      }
      if (mod) finalize_mesh_normals(part);
    }
  }
  return total_resolved;
}

BilateralSymmetryReport audit_bilateral_symmetry(
    const ProceduralSkeleton& skel, float max_asym_mm, bool emit_stderr_warnings) {
  BilateralSymmetryReport rep{};
  std::vector<std::vector<uint32_t>> part_comp;
  MuscleContactHash mhash;
  mhash.build(skel, part_comp, /*include_tendons=*/true);
  if (mhash.verts.empty()) return rep;

  // Estimate live geometric sagittal midlines & anatomical bounds for Face and Perineum!
  float head_mid_x = 0.0f, head_min_y = 1.48f, head_cz = 0.0f;
  float pelv_mid_x = 0.0f, pelv_min_y = 1e9f;
  bool has_pl = false, has_pr = false;
  float pl_med_x = 0.0f, pr_med_x = 0.0f;
  for (const auto& p : skel.parts) {
    if (p.positions.empty()) continue;
    const size_t nv = p.positions.size() / 3u;
    float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f, minz = 1e9f, maxz = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      minx = std::min(minx, x); maxx = std::max(maxx, x);
      miny = std::min(miny, y); maxy = std::max(maxy, y);
      minz = std::min(minz, z); maxz = std::max(maxz, z);
    }
    if (p.name == "Head") {
      head_min_y = miny;
      head_cz = 0.5f * (minz + maxz);
      float ominx = 1e9f, omaxx = -1e9f;
      for (size_t i = 0; i < nv; ++i) {
        const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
        if (z > head_cz + 0.025f && y > miny + 0.25f * (maxy - miny) && y < miny + 0.55f * (maxy - miny)) {
          ominx = std::min(ominx, x);
          omaxx = std::max(omaxx, x);
        }
      }
      head_mid_x = (ominx < omaxx) ? (0.5f * (ominx + omaxx)) : (0.5f * (minx + maxx));
    } else if (p.name == "Pelvis_L") {
      pl_med_x = minx; pelv_min_y = std::min(pelv_min_y, miny); has_pl = true;
    } else if (p.name == "Pelvis_R") {
      pr_med_x = maxx; pelv_min_y = std::min(pelv_min_y, miny); has_pr = true;
    }
  }
  if (has_pl && has_pr) pelv_mid_x = 0.5f * (pl_med_x + pr_med_x);

  struct CompBox {
    uint16_t part_idx = 0u;
    size_t n = 0u;
    Vec3 ctr{}, bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  };
  std::unordered_map<uint32_t, CompBox> cbox;
  for (const auto& mv : mhash.verts) {
    auto& cb = cbox[mv.comp_id];
    cb.part_idx = mv.part_idx;
    ++cb.n;
    cb.ctr = cb.ctr + mv.pos;
    cb.bmin.x = std::min(cb.bmin.x, mv.pos.x); cb.bmax.x = std::max(cb.bmax.x, mv.pos.x);
    cb.bmin.y = std::min(cb.bmin.y, mv.pos.y); cb.bmax.y = std::max(cb.bmax.y, mv.pos.y);
    cb.bmin.z = std::min(cb.bmin.z, mv.pos.z); cb.bmax.z = std::max(cb.bmax.z, mv.pos.z);
  }
  for (auto& [cid, cb] : cbox) {
    if (cb.n > 0u) cb.ctr = cb.ctr * (1.0f / static_cast<float>(cb.n));
  }
  // Refine `head_mid_x` to exact bilateral OrbicularisOculi (verts==814) symmetry center if present
  {
    float o_lx = 0.0f, o_rx = 0.0f;
    bool got_l = false, got_r = false;
    for (const auto& [cid, cb] : cbox) {
      if (skel.parts[cb.part_idx].name == "Muscles_HeadNeck" && cb.n == 814u) {
        if (cb.ctr.x > head_mid_x) { o_lx = cb.ctr.x; got_l = true; }
        else { o_rx = cb.ctr.x; got_r = true; }
      }
    }
    if (got_l && got_r) head_mid_x = 0.5f * (o_lx + o_rx);
  }

  // Audit anterior facial mimetic (`Muscles_HeadNeck`) and superficial/deep perineal outlet (`Muscles_HipThigh`) pairs!
  if (pelv_min_y > 1e8f) pelv_min_y = 0.82f;
  for (const auto& [cid, cb] : cbox) {
    if (cb.n < 36u) continue;
    const std::string& rn = skel.parts[cb.part_idx].name;
    // Audit anterior facial mimetic (`Muscles_HeadNeck`) and procedural 3-layer perineal outlet (`Muscles_HipThigh`) pairs!
    const bool is_face = (rn == "Muscles_HeadNeck" && cb.ctr.z > head_cz + 0.048f && cb.ctr.y > head_min_y + 0.008f);
    const bool is_peri = (rn == "Muscles_HipThigh" && cb.n >= 300u &&
                          cb.ctr.y >= pelv_min_y - 0.025f && cb.ctr.y <= pelv_min_y + 0.055f &&
                          std::fabs(cb.ctr.x - pelv_mid_x) < 0.075f && cb.ctr.z < 0.018f);
    if (!is_face && !is_peri) continue;
    const float mid_x = is_face ? head_mid_x : pelv_mid_x;
    if (cb.ctr.x <= mid_x + 0.010f) continue;  // Evaluate each L/R pair once from the +X (Left) side

    const Vec3 mirror_c{2.0f * mid_x - cb.ctr.x, cb.ctr.y, cb.ctr.z};
    const Vec3 sp_a = cb.bmax - cb.bmin;
    float best_d = 1e9f;
    float best_span_d = 0.0f;
    bool found = false;
    for (const auto& [oid, ob] : cbox) {
      if (oid == cid || ob.part_idx != cb.part_idx) continue;
      if (ob.n < cb.n / 2u || ob.n > cb.n * 2u) continue;
      if (ob.ctr.x >= mid_x - 0.004f) continue;
      const float cd = length(ob.ctr - mirror_c);
      if (cd < best_d) {
        best_d = cd;
        const Vec3 sp_b = ob.bmax - ob.bmin;
        best_span_d = std::max(std::fabs(sp_a.y - sp_b.y), std::fabs(sp_a.z - sp_b.z));
        found = true;
      }
    }
    ++rep.audited_paired_components;
    const float c_mm = found ? (best_d * 1000.0f) : 99.0f;
    const float s_mm = found ? (best_span_d * 1000.0f) : 99.0f;
    rep.max_centroid_asym_mm = std::max(rep.max_centroid_asym_mm, c_mm);
    rep.max_span_asym_mm = std::max(rep.max_span_asym_mm, s_mm);
    if (c_mm > max_asym_mm || s_mm > max_asym_mm * 1.4f) {
      ++rep.asymmetric_components;
      rep.violations.push_back({rn, cb.n, c_mm, s_mm, {cb.ctr.x, cb.ctr.y, cb.ctr.z}});
      if (emit_stderr_warnings) {
        std::fprintf(stderr,
                     "[bs_muscle_validator] WARNING: Bilateral asymmetry in %s "
                     "(verts=%zu, ctr=[%.3f,%.3f,%.3f]m, centroid_asym=%.1fmm, span_asym=%.1fmm)\n",
                     rn.c_str(), cb.n, cb.ctr.x, cb.ctr.y, cb.ctr.z, c_mm, s_mm);
      }
    }
  }
  return rep;
}

MeshTopologyAuditReport audit_mesh_manifold_topology(
    const ProceduralSkeleton& skel, bool emit_stderr_warnings) {
  MeshTopologyAuditReport rep{};
  for (const auto& part : skel.parts) {
    if (part.name.rfind("Muscles_", 0) != 0) continue;
    ++rep.total_parts;
    const size_t nv = part.positions.size() / 3u;
    const size_t nt = part.indices.size() / 3u;
    rep.total_verts += nv;
    rep.total_tris += nt;

    for (size_t i = 0; i < nv; ++i) {
      const float x = part.positions[i * 3u], y = part.positions[i * 3u + 1u], z = part.positions[i * 3u + 2u];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) ++rep.non_finite_verts;
      if (part.normals.size() == nv * 3u) {
        const float nx = part.normals[i * 3u], ny = part.normals[i * 3u + 1u], nz = part.normals[i * 3u + 2u];
        const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (!std::isfinite(nl) || nl < 0.85f || nl > 1.15f) ++rep.bad_normal_verts;
      }
    }
    std::unordered_map<uint64_t, uint32_t> edge_val;
    edge_val.reserve(nt * 2u);
    auto ekey = [](uint32_t a, uint32_t b) -> uint64_t {
      if (a > b) std::swap(a, b);
      return (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
    };
    for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
      const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) { ++rep.out_of_bounds_indices; continue; }
      if (a == b || b == c || a == c) { ++rep.degenerate_tris; continue; }
      const Vec3 pa{part.positions[a * 3u], part.positions[a * 3u + 1u], part.positions[a * 3u + 2u]};
      const Vec3 pb{part.positions[b * 3u], part.positions[b * 3u + 1u], part.positions[b * 3u + 2u]};
      const Vec3 pc{part.positions[c * 3u], part.positions[c * 3u + 1u], part.positions[c * 3u + 2u]};
      if (0.5f * length(cross(pb - pa, pc - pa)) < 1e-11f) ++rep.degenerate_tris;
      ++edge_val[ekey(a, b)];
      ++edge_val[ekey(b, c)];
      ++edge_val[ekey(c, a)];
    }
    for (const auto& [ek, cnt] : edge_val) {
      if (cnt > 2u) ++rep.non_manifold_edges;
    }
  }
  if (emit_stderr_warnings && (rep.non_finite_verts > 0u || rep.out_of_bounds_indices > 0u || rep.bad_normal_verts > 0u)) {
    std::fprintf(stderr,
                 "[bs_muscle_validator] WARNING: Topology issue (non_finite=%zu, oob=%zu, bad_nrm=%zu, deg=%zu, non_manif=%zu)\n",
                 rep.non_finite_verts, rep.out_of_bounds_indices, rep.bad_normal_verts,
                 rep.degenerate_tris, rep.non_manifold_edges);
  }
  return rep;
}

MuscleAttachmentAuditReport audit_muscle_attachments(
    const ProceduralSkeleton& skel,
    float max_endpoint_gap_mm,
    float max_head_float_mm,
    bool emit_stderr_warnings) {
  MuscleAttachmentAuditReport rep{};
  BoneCortexHash bhash;
  bhash.build(skel);
  std::vector<std::vector<uint32_t>> part_comp;
  MuscleContactHash mhash;
  mhash.build(skel, part_comp, /*include_tendons=*/true, /*include_eyeballs=*/true);
  if (mhash.verts.empty()) return rep;

  struct CompAccum {
    uint16_t part_idx = 0u;
    bool is_eyeball = false;
    std::vector<uint32_t> v_indices;
  };
  std::unordered_map<uint32_t, CompAccum> comps;
  comps.reserve(mhash.num_components);
  for (uint32_t vid = 0u; vid < static_cast<uint32_t>(mhash.verts.size()); ++vid) {
    const auto& mv = mhash.verts[vid];
    auto& acc = comps[mv.comp_id];
    acc.part_idx = mv.part_idx;
    if (is_eyeball_vertex(mv.vm)) acc.is_eyeball = true;
    acc.v_indices.push_back(vid);
  }
  rep.total_components = comps.size();

  for (const auto& [cid, acc] : comps) {
    if (acc.v_indices.size() < 12u || acc.is_eyeball) continue;
    const std::string& rname = skel.parts[acc.part_idx].name;
    const bool is_head = (rname == "Muscles_HeadNeck");

    // Compute centroid, finite-coordinate guard & bounding span
    Vec3 ctr{}, bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
    bool has_non_finite = false;
    for (uint32_t vid : acc.v_indices) {
      const Vec3& p = mhash.verts[vid].pos;
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        has_non_finite = true;
        continue;
      }
      ctr = ctr + p;
      bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
      bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
      bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
    }
    if (has_non_finite) {
      ++rep.detached_components;
      if (is_head) ++rep.head_detached_components;
      rep.max_origin_gap_mm = 999.0f;
      rep.max_insertion_gap_mm = 999.0f;
      if (is_head) rep.max_head_p95_float_mm = 999.0f;
      rep.violations.push_back({rname, acc.v_indices.size(), 999.0f, 999.0f, 999.0f, {0.0f, 0.0f, 0.0f}});
      if (emit_stderr_warnings) {
        std::fprintf(stderr,
                     "[bs_muscle_validator] ERROR: Non-finite (NaN/Inf) vertex in %s (verts=%zu)!\n",
                     rname.c_str(), acc.v_indices.size());
      }
      continue;
    }
    ctr = ctr * (1.0f / static_cast<float>(acc.v_indices.size()));

    // 3x3 covariance dominant longitudinal axis via power iteration
    double cxx = 0.0, cxy = 0.0, cxz = 0.0, cyy = 0.0, cyz = 0.0, czz = 0.0;
    for (uint32_t vid : acc.v_indices) {
      const Vec3 d = mhash.verts[vid].pos - ctr;
      cxx += d.x * d.x; cxy += d.x * d.y; cxz += d.x * d.z;
      cyy += d.y * d.y; cyz += d.y * d.z; czz += d.z * d.z;
    }
    const Vec3 sp = bmax - bmin;
    Vec3 axis = (sp.y >= sp.x && sp.y >= sp.z) ? Vec3{0.0f, 1.0f, 0.0f}
                                               : ((sp.x >= sp.z) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f});
    for (int it = 0; it < 5; ++it) {
      const Vec3 nxt{
          static_cast<float>(cxx * axis.x + cxy * axis.y + cxz * axis.z),
          static_cast<float>(cxy * axis.x + cyy * axis.y + cyz * axis.z),
          static_cast<float>(cxz * axis.x + cyz * axis.y + czz * axis.z),
      };
      if (length(nxt) > 1e-10f) axis = normalize(nxt);
    }

    float t_min = 1e9f, t_max = -1e9f;
    for (uint32_t vid : acc.v_indices) {
      const float t = dot(mhash.verts[vid].pos - ctr, axis);
      t_min = std::min(t_min, t);
      t_max = std::max(t_max, t);
    }
    const float t_span = std::max(1e-4f, t_max - t_min);

    float min_orig_mm = 1e6f;
    float min_ins_mm = 1e6f;
    std::vector<float> all_supp_mm;
    all_supp_mm.reserve(acc.v_indices.size());

    const size_t stride = (acc.v_indices.size() > 600u) ? (acc.v_indices.size() / 400u) : 1u;
    for (size_t idx = 0; idx < acc.v_indices.size(); ++idx) {
      const uint32_t vid = acc.v_indices[idx];
      const auto& mv = mhash.verts[vid];
      const float u = (dot(mv.pos - ctr, axis) - t_min) / t_span;
      const bool is_end = (u <= 0.14f || u >= 0.86f);
      if (!is_end && (idx % stride) != 0u) continue;

      float best_m = 0.055f;
      BoneCortexSample bs{};
      float db = 0.0f;
      if (bhash.nearest_aligned(mv.pos, mv.norm, best_m, false, bs, db)) {
        best_m = std::min(best_m, db);
      }
      MuscleCompVertex other{};
      float dm = 0.0f;
      if (mhash.nearest_other_comp(mv.pos, cid, best_m, other, dm)) {
        best_m = std::min(best_m, dm);
      }
      const float d_mm = best_m * 1000.0f;
      if (u <= 0.14f) min_orig_mm = std::min(min_orig_mm, d_mm);
      if (u >= 0.86f) min_ins_mm  = std::min(min_ins_mm,  d_mm);
      all_supp_mm.push_back(d_mm);
    }

    float p50_mm = 0.0f;
    if (!all_supp_mm.empty()) {
      std::sort(all_supp_mm.begin(), all_supp_mm.end());
      p50_mm = all_supp_mm[all_supp_mm.size() / 2u];
    }

    const bool is_anterior_face = (is_head && ctr.z > 0.015f);
    rep.max_origin_gap_mm = std::max(rep.max_origin_gap_mm, min_orig_mm);
    rep.max_insertion_gap_mm = std::max(rep.max_insertion_gap_mm, min_ins_mm);
    if (is_anterior_face) rep.max_head_p95_float_mm = std::max(rep.max_head_p95_float_mm, p50_mm);

    // Strict endpoint attachment threshold: 4.8 mm on all facial/perineal/major muscles (>=80 verts),
    // 12.0 mm on tiny QEM-decimated BP3D rib/vertebral slips (<80 verts).
    const float eff_end_tol = (is_anterior_face || acc.v_indices.size() >= 80u)
                                  ? std::max(max_endpoint_gap_mm, 4.8f)
                                  : std::max(max_endpoint_gap_mm, 12.0f);
    const bool end_fail = (min_orig_mm > eff_end_tol || min_ins_mm > eff_end_tol);
    const bool head_float_fail = (is_anterior_face && p50_mm > max_head_float_mm);
    if (end_fail || head_float_fail) {
      ++rep.detached_components;
      if (is_head) ++rep.head_detached_components;
      rep.violations.push_back({
          rname, acc.v_indices.size(), min_orig_mm, min_ins_mm, p50_mm, {ctr.x, ctr.y, ctr.z},
      });
      if (emit_stderr_warnings) {
        std::fprintf(stderr,
                     "[bs_muscle_validator] WARNING: Detached/levitating component in %s "
                     "(verts=%zu, ctr=[%.3f,%.3f,%.3f]m, orig_gap=%.1fmm, ins_gap=%.1fmm, p50_float=%.1fmm)\n",
                     rname.c_str(), acc.v_indices.size(), ctr.x, ctr.y, ctr.z,
                     min_orig_mm, min_ins_mm, p50_mm);
      }
    }
  }
  return rep;
}

MuscleAssemblyResult attach_muscles_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const MuscleBuildOptions& opts) {
  auto res = build_skeleton_muscles_and_fasciae(skel, genome, opts);
  const size_t start_idx = skel.parts.size();
  for (auto& m : res.meshes) {
    skel.parts.push_back(m);
  }
  // Systemic anatomical clearance stack: 1) Muscle-vs-Bone cortex -> 2) Muscle-vs-Muscle & Fascia drape -> 3) Final Bone guard!
  (void)resolve_muscle_bone_penetrations(skel, 1.4f, 3);
  (void)resolve_muscle_muscle_contacts(skel, 0.4f, 2);
  (void)resolve_muscle_bone_penetrations(skel, 1.2f, 1);
  // Hard engine validators (emit hard stderr warnings on levitation or bilateral facial/perineal asymmetry!)
  (void)audit_muscle_attachments(skel, 4.5f, 7.5f, true);
  (void)audit_bilateral_symmetry(skel, 5.0f, true);
  for (size_t i = 0; i < res.meshes.size() && (start_idx + i) < skel.parts.size(); ++i) {
    res.meshes[i] = skel.parts[start_idx + i];
  }
  return res;
}

MuscleRegionMask parse_muscle_region_mask(std::string_view token) noexcept {
  const std::string t = to_lower_ascii(token);
  if (t.empty() || t == "all" || t == "full" || t == "on" || t == "1") return MuscleRegionMask::All;
  if (t == "none" || t == "off" || t == "0") return MuscleRegionMask::None;
  MuscleRegionMask mask = MuscleRegionMask::None;
  if (t.find("head") != std::string::npos || t.find("neck") != std::string::npos || t.find("jaw") != std::string::npos) {
    mask = mask | MuscleRegionMask::HeadNeck;
  }
  if (t.find("trunk") != std::string::npos || t.find("core") != std::string::npos || t.find("chest") != std::string::npos ||
      t.find("back") != std::string::npos || t.find("thorax") != std::string::npos) {
    mask = mask | MuscleRegionMask::TrunkCore;
  }
  if (t.find("upper") != std::string::npos || t.find("arm") != std::string::npos || t.find("shoulder") != std::string::npos) {
    mask = mask | MuscleRegionMask::UpperLimb;
  }
  if (t.find("hip") != std::string::npos || t.find("thigh") != std::string::npos || t.find("pelvis") != std::string::npos ||
      t.find("quad") != std::string::npos || t.find("glut") != std::string::npos) {
    mask = mask | MuscleRegionMask::HipThigh;
  }
  if (t.find("lower") != std::string::npos || t.find("leg") != std::string::npos || t.find("calf") != std::string::npos ||
      t.find("foot") != std::string::npos || t.find("achilles") != std::string::npos) {
    mask = mask | MuscleRegionMask::LowerLeg;
  }
  return (mask == MuscleRegionMask::None) ? MuscleRegionMask::All : mask;
}

MuscleActivationPreset parse_muscle_activation_preset(std::string_view token) noexcept {
  const std::string t = to_lower_ascii(token);
  if (t == "bicep" || t == "bicep_flex" || t == "bicep_curl" || t == "curl") return MuscleActivationPreset::BicepCurlFlex;
  if (t == "jaw" || t == "jaw_clench" || t == "bite" || t == "clench") return MuscleActivationPreset::JawClenchBite;
  if (t == "athletic" || t == "flex" || t == "full_flex") return MuscleActivationPreset::AthleticFullFlex;
  if (t == "run" || t == "running" || t == "stride" || t == "sprint") return MuscleActivationPreset::RunningStride;
  if (t == "fatigue" || t == "fatigued" || t == "strain") return MuscleActivationPreset::FatiguedStrain;
  return MuscleActivationPreset::Relaxed;
}

}  // namespace bs::anatomy
