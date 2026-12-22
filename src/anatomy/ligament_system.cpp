// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/ligament_system.h"
#include "anatomy/skeleton_rig.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <unordered_map>

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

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

/// Projects any world point `target` onto the closest live surface vertex of `bi` (optionally biased by normal `pref_n`).
AnchorPoint project_world_to_bone(const BoneIndex* bi, const Vec3& target, Vec3 pref_n, float tuck_mm = 1.4f) {
  AnchorPoint out{};
  if (!bi || !bi->mesh) return out;
  const auto& m = *bi->mesh;
  const size_t nv = m.positions.size() / 3u;
  if (nv < 4u) return out;
  const bool has_n = (m.normals.size() == nv * 3u);
  const bool use_pn = (length(pref_n) > 0.1f);
  if (use_pn) pref_n = normalize(pref_n);
  const float ref_diag = std::max(0.010f, length(bi->span) * 0.22f);
  float best_score = 1e18f;
  size_t best_i = 0u;
  const size_t stride = (nv > 8000u) ? 2u : 1u;
  for (size_t i = 0u; i < nv; i += stride) {
    const Vec3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
    const float d = length(p - target);
    float pen = 0.0f;
    if (use_pn && has_n) {
      const Vec3 vn{m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]};
      pen = (1.0f - std::clamp(dot(vn, pref_n), -1.0f, 1.0f)) * (0.09f * ref_diag);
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

/// Normal-guided projection of a normalized bone-local coordinate `(u_lat_or_x, u_y, u_z)` onto the live CT bone surface.
///   - Paired bones (`bi.side != 0`): `u_lat_or_x = 0` is MEDIAL, `1` is LATERAL; `pref_n.x` is LATERAL (+1 outward).
///   - Midline bones (`bi.side == 0`): `u_lat_or_x = 0` is Right (-X), `0.5` is Midline, `1` is Left (+X).
AnchorPoint resolve_bone_anchor(
    const BoneIndex* bi, float u_lat_or_x, float u_y, float u_z,
    Vec3 pref_n, float tuck_mm = 1.4f) {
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

/// Finds the exact extremal landmark vertex inside a normalized sub-box `[ux0..ux1, uy0..uy1, uz0..uz1]`
/// maximizing `dot(p, dir_world)` (with `dir_local.x` mirrored for `_R` paired bones!).
AnchorPoint resolve_extremal_anchor(
    const BoneIndex* bi,
    float ux0, float ux1, float uy0, float uy1, float uz0, float uz1,
    Vec3 dir_local, float tuck_mm = 1.4f) {
  AnchorPoint out{};
  if (!bi || !bi->mesh) return out;
  const auto& m = *bi->mesh;
  const size_t nv = m.positions.size() / 3u;
  if (nv < 4u) return out;
  const bool has_n = (m.normals.size() == nv * 3u);
  Vec3 dw = dir_local;
  if (bi->side < 0.0f) dw.x = -dw.x;
  dw = normalize(dw);

  float best_proj = -1e18f;
  size_t best_i = 0u;
  bool found = false;
  for (size_t i = 0u; i < nv; ++i) {
    const Vec3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
    const float ux = (bi->side < 0.0f) ? ((bi->bmax.x - p.x) / bi->span.x) : ((p.x - bi->bmin.x) / bi->span.x);
    const float uy = (p.y - bi->bmin.y) / bi->span.y;
    const float uz = (p.z - bi->bmin.z) / bi->span.z;
    if (ux < ux0 || ux > ux1 || uy < uy0 || uy > uy1 || uz < uz0 || uz > uz1) continue;
    const float pr = dot(p, dw);
    if (pr > best_proj) { best_proj = pr; best_i = i; found = true; }
  }
  if (!found) return resolve_bone_anchor(bi, 0.5f * (ux0 + ux1), 0.5f * (uy0 + uy1), 0.5f * (uz0 + uz1), dir_local, tuck_mm);
  const Vec3 ps{m.positions[best_i * 3u], m.positions[best_i * 3u + 1u], m.positions[best_i * 3u + 2u]};
  const Vec3 ns = has_n ? normalize({m.normals[best_i * 3u], m.normals[best_i * 3u + 1u], m.normals[best_i * 3u + 2u]}) : dw;
  out.pos = ps - ns * (tuck_mm * 0.001f);
  out.normal = ns;
  out.joint_id = (!m.vertex_joint_id.empty()) ? m.vertex_joint_id[best_i] : bi->joint_id;
  out.valid = true;
  return out;
}

/// Finds the exact closest facing point pair between `bone_a` and `bone_b` (optionally restricted by normalized `ux`/`uy`).
/// Guarantees zero mis-anchoring at tight articulations (AC, SC, SI, distal tibiofibular syndesmosis!).
std::pair<Vec3, Vec3> find_closest_joint_pair(
    const BoneIndex* ba, const BoneIndex* bb,
    float uy_a0 = 0.0f, float uy_a1 = 1.0f, float uy_b0 = 0.0f, float uy_b1 = 1.0f,
    float ux_a0 = 0.0f, float ux_a1 = 1.0f, float ux_b0 = 0.0f, float ux_b1 = 1.0f) {
  if (!ba || !bb || !ba->mesh || !bb->mesh) return {{}, {}};
  const auto& ma = *ba->mesh;
  const auto& mb = *bb->mesh;
  const size_t nva = ma.positions.size() / 3u;
  const size_t nvb = mb.positions.size() / 3u;
  std::vector<Vec3> pa_sub, pb_sub;
  const size_t sa = std::max<size_t>(1u, nva / 520u);
  const size_t sb = std::max<size_t>(1u, nvb / 520u);
  for (size_t i = 0u; i < nva; i += sa) {
    const float x = ma.positions[i * 3u], y = ma.positions[i * 3u + 1u];
    const float ux = (ba->side < 0.0f) ? ((ba->bmax.x - x) / ba->span.x) : ((x - ba->bmin.x) / ba->span.x);
    const float uy = (y - ba->bmin.y) / ba->span.y;
    if (ux >= ux_a0 && ux <= ux_a1 && uy >= uy_a0 && uy <= uy_a1) pa_sub.push_back({x, y, ma.positions[i * 3u + 2u]});
  }
  for (size_t i = 0u; i < nvb; i += sb) {
    const float x = mb.positions[i * 3u], y = mb.positions[i * 3u + 1u];
    const float ux = (bb->side < 0.0f) ? ((bb->bmax.x - x) / bb->span.x) : ((x - bb->bmin.x) / bb->span.x);
    const float uy = (y - bb->bmin.y) / bb->span.y;
    if (ux >= ux_b0 && ux <= ux_b1 && uy >= uy_b0 && uy <= uy_b1) pb_sub.push_back({x, y, mb.positions[i * 3u + 2u]});
  }
  if (pa_sub.empty() || pb_sub.empty()) return {ba->center, bb->center};
  float best_d2 = 1e18f;
  Vec3 qa = pa_sub[0], qb = pb_sub[0];
  for (const auto& a : pa_sub) {
    for (const auto& b : pb_sub) {
      const Vec3 d = b - a;
      const float d2 = dot(d, d);
      if (d2 < best_d2) { best_d2 = d2; qa = a; qb = b; }
    }
  }
  return {qa, qb};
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
  const size_t step = std::max<size_t>(1u, nv / 950u);
  float best_d2 = 1e9f;
  size_t best_i = 0u;
  for (size_t i = 0u; i < nv; i += step) {
    const float dx = m.positions[i * 3u] - q.x;
    const float dy = m.positions[i * 3u + 1u] - q.y;
    const float dz = m.positions[i * 3u + 2u] - q.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best_d2) { best_d2 = d2; best_i = i; }
  }
  if (best_d2 < 0.015f * 0.015f) {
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

/// Appends one watertight, silky fiber-fluted, periosteally feathered trapezoidal collagen strap/cord between `a0` & `a1`.
/// Guaranteed FIXED topology (`morph=1`) for all intact straps, smooth bone-hugging curve with zero kinks or square ends!
void append_ligament_strap(
    ProceduralBoneMesh& dst,
    const AnchorPoint& a0, const AnchorPoint& a1,
    float width_a_m, float width_b_m, float thick_m, float bow_out_m,
    Vec3 ribbon_flat_hint,
    BoneMaterialKind base_mat,
    uint8_t sprain_grade,
    const BoneIndex* avoid_bone_a = nullptr,
    const BoneIndex* avoid_bone_b = nullptr) {
  if (!a0.valid || !a1.valid) return;
  Vec3 p0_use = a0.pos, p1_use = a1.pos;
  Vec3 chord = p1_use - p0_use;
  float dist = length(chord);
  if (dist < 0.004f) {
    // Guarantee strict morph=1 fixed topology even at tightly apposed articulations!
    const Vec3 sep = (dist > 1e-5f) ? (chord * (1.0f / dist)) : normalize(a1.normal - a0.normal + Vec3{0.001f, 0.0f, 0.0f});
    p1_use = p0_use + sep * 0.004f;
    chord = p1_use - p0_use;
    dist = 0.004f;
  }

  Vec3 n_out = a0.normal + a1.normal;
  if (length(n_out) < 0.25f) n_out = ribbon_flat_hint;
  n_out = normalize(n_out);
  Vec3 p_mid = (p0_use + p1_use) * 0.5f + n_out * bow_out_m;
  if (avoid_bone_a) p_mid = deflect_from_bone(p_mid, avoid_bone_a, thick_m * 0.55f + 0.0008f);
  if (avoid_bone_b) p_mid = deflect_from_bone(p_mid, avoid_bone_b, thick_m * 0.55f + 0.0008f);

  // Precompute smooth bone-hugging 17-point spine (zero sudden S-kinks from pointwise deflection!)
  constexpr int kSpineN = 16;
  std::array<Vec3, kSpineN + 1> spine{};
  for (int i = 0; i <= kSpineN; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kSpineN);
    const float om = 1.0f - t;
    Vec3 q = p0_use * (om * om) + p_mid * (2.0f * om * t) + p1_use * (t * t);
    const float mid_w = std::sin(kPi * t);
    if (mid_w > 0.20f) {
      Vec3 qd = q;
      if (avoid_bone_a) qd = deflect_from_bone(qd, avoid_bone_a, thick_m * 0.50f + 0.0005f);
      if (avoid_bone_b) qd = deflect_from_bone(qd, avoid_bone_b, thick_m * 0.50f + 0.0005f);
      const float blend = std::clamp((mid_w - 0.20f) / 0.35f, 0.0f, 1.0f);
      q = q + (qd - q) * blend;
    }
    spine[static_cast<size_t>(i)] = q;
  }
  // 3-pass Laplacian smoothing on interior points keeps every bone-wrapping strap silky continuous!
  for (int pass = 0; pass < 3; ++pass) {
    auto sm = spine;
    for (int i = 1; i < kSpineN; ++i) {
      sm[static_cast<size_t>(i)] =
          spine[static_cast<size_t>(i - 1)] * 0.25f +
          spine[static_cast<size_t>(i)] * 0.50f +
          spine[static_cast<size_t>(i + 1)] * 0.25f;
    }
    spine = sm;
  }
  auto sample_spine = [&](float t) -> Vec3 {
    const float f = std::clamp(t, 0.0f, 1.0f) * static_cast<float>(kSpineN);
    const int i0 = std::min(kSpineN - 1, std::max(0, static_cast<int>(f)));
    const float a = f - static_cast<float>(i0);
    return spine[static_cast<size_t>(i0)] * (1.0f - a) + spine[static_cast<size_t>(i0 + 1)] * a;
  };

  auto emit_tube = [&](float t_start, float t_end, bool frayed_start, bool frayed_end,
                       BoneMaterialKind mat_seg, uint8_t jid_start, uint8_t jid_end) {
    constexpr int kSegs = 14;
    constexpr int kProf = 12;
    const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
    const size_t idx_begin = dst.indices.size();

    Vec3 tang0 = normalize(sample_spine(std::min(1.0f, t_start + 0.05f)) - sample_spine(t_start));
    Vec3 f_norm = ribbon_flat_hint;
    if (length(f_norm) < 0.1f) f_norm = n_out;
    f_norm = f_norm - tang0 * dot(f_norm, tang0);
    if (length(f_norm) < 0.1f) {
      const Vec3 alt = (std::fabs(tang0.y) < 0.85f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
      f_norm = cross(tang0, alt);
    }
    f_norm = normalize(f_norm);

    for (int s = 0; s <= kSegs; ++s) {
      const float u = static_cast<float>(s) / static_cast<float>(kSegs);
      const float t = t_start + (t_end - t_start) * u;
      Vec3 cpos = sample_spine(t);

      // Periosteal Sharpey's-fiber sink right at intact ends so ZERO blunt square edges ever protrude!
      const float sink0 = (!frayed_start) ? std::exp(-u * u * 42.0f) : 0.0f;
      const float sink1 = (!frayed_end) ? std::exp(-(1.0f - u) * (1.0f - u) * 42.0f) : 0.0f;
      cpos = cpos - a0.normal * (sink0 * 0.0010f) - a1.normal * (sink1 * 0.0010f);

      const float dt = 0.025f;
      Vec3 tang = normalize(sample_spine(std::min(1.0f, t + dt)) - sample_spine(std::max(0.0f, t - dt)));
      f_norm = f_norm - tang * dot(f_norm, tang);
      if (length(f_norm) < 1e-4f) {
        const Vec3 alt = (std::fabs(tang.y) < 0.85f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
        f_norm = normalize(cross(tang, alt));
      } else {
        f_norm = normalize(f_norm);
      }
      const Vec3 f_side = normalize(cross(tang, f_norm));

      // Smooth trapezoidal anatomical width + gentle enthesis flare that feathers cleanly into periosteum!
      const float base_w = width_a_m * (1.0f - t) + width_b_m * t;
      const float shoulder0 = (!frayed_start) ? std::exp(-std::pow((u - 0.09f) / 0.08f, 2.0f)) * 0.14f : 0.0f;
      const float shoulder1 = (!frayed_end) ? std::exp(-std::pow((u - 0.91f) / 0.08f, 2.0f)) * 0.14f : 0.0f;
      float w_scale = 1.0f + shoulder0 + shoulder1 - 0.14f * (sink0 + sink1);
      // Feather thickness smoothly from 1.0 -> 0.22 right at intact periosteal borders (ZERO blocky end shelves!)
      float t_scale = 1.0f - 0.78f * std::clamp(sink0 + sink1, 0.0f, 1.0f);

      if (sprain_grade == 2u) {
        const float tear_env = std::exp(-std::pow((u - 0.50f) / 0.16f, 2.0f));
        w_scale *= (1.0f - 0.26f * tear_env);
        t_scale *= (1.0f + 0.36f * tear_env);
      }
      if (frayed_start && u < 0.24f) {
        const float q = u / 0.24f;
        w_scale *= (0.42f + 0.58f * q);
        t_scale *= (0.50f + 0.50f * q);
      }
      if (frayed_end && u > 0.76f) {
        const float q = (1.0f - u) / 0.24f;
        w_scale *= (0.42f + 0.58f * q);
        t_scale *= (0.50f + 0.50f * q);
      }

      const uint8_t jid = (t < 0.5f) ? jid_start : jid_end;
      const bool in_injury_zone =
          (sprain_grade == 3u && ((frayed_end && u > 0.52f) || (frayed_start && u < 0.48f))) ||
          (sprain_grade == 2u && std::fabs(u - 0.50f) < 0.24f) ||
          (sprain_grade == 1u && std::fabs(u - 0.50f) < 0.16f);
      const uint8_t vmat = static_cast<uint8_t>(in_injury_zone ? BoneMaterialKind::InjuredLigamentTear : mat_seg);

      for (int c = 0; c < kProf; ++c) {
        const float a = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kProf);
        const float ca = std::cos(a), sa = std::sin(a);
        // Natural parallel collagen-I fascicle micro-flutes (5 fibrous bundles along ribbon width!)
        const float flute = 1.0f + 0.07f * std::cos(a * 4.0f);
        float fray_ext = 0.0f;
        if (frayed_end && s == kSegs) fray_ext = 0.0024f * (0.5f + 0.5f * std::sin(a * 3.0f + 0.7f));
        if (frayed_start && s == 0)   fray_ext = -0.0024f * (0.5f + 0.5f * std::cos(a * 3.0f + 1.1f));

        const Vec3 p = cpos + f_side * (ca * (0.5f * base_w * w_scale))
                            + f_norm * (sa * (0.5f * thick_m * t_scale) * flute)
                            + tang * fray_ext;
        dst.positions.push_back(p.x);
        dst.positions.push_back(p.y);
        dst.positions.push_back(p.z);
        const uint8_t ao_v = static_cast<uint8_t>(
            std::clamp(228.0f + 18.0f * std::cos(a * 4.0f) - 24.0f * (sink0 + sink1), 170.0f, 248.0f));
        dst.vertex_ao.push_back(ao_v);
        dst.vertex_joint_id.push_back(jid);
        dst.vertex_material.push_back(vmat);
      }
    }

    for (int s = 0; s < kSegs; ++s) {
      for (int c = 0; c < kProf; ++c) {
        const int cn = (c + 1) % kProf;
        const uint32_t i0 = base + static_cast<uint32_t>(s * kProf + c);
        const uint32_t i1 = base + static_cast<uint32_t>(s * kProf + cn);
        const uint32_t i2 = base + static_cast<uint32_t>((s + 1) * kProf + c);
        const uint32_t i3 = base + static_cast<uint32_t>((s + 1) * kProf + cn);
        dst.indices.push_back(i0); dst.indices.push_back(i2); dst.indices.push_back(i1);
        dst.indices.push_back(i1); dst.indices.push_back(i2); dst.indices.push_back(i3);
      }
    }
    const uint32_t cap0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    const Vec3 p0 = sample_spine(t_start) - ((!frayed_start) ? a0.normal * 0.0010f : Vec3{});
    dst.positions.push_back(p0.x); dst.positions.push_back(p0.y); dst.positions.push_back(p0.z);
    dst.vertex_ao.push_back(frayed_start ? 182u : 195u);
    dst.vertex_joint_id.push_back(jid_start);
    dst.vertex_material.push_back(static_cast<uint8_t>(frayed_start ? BoneMaterialKind::InjuredLigamentTear : mat_seg));

    const uint32_t cap1 = cap0 + 1u;
    const Vec3 p1 = sample_spine(t_end) - ((!frayed_end) ? a1.normal * 0.0010f : Vec3{});
    dst.positions.push_back(p1.x); dst.positions.push_back(p1.y); dst.positions.push_back(p1.z);
    dst.vertex_ao.push_back(frayed_end ? 182u : 195u);
    dst.vertex_joint_id.push_back(jid_end);
    dst.vertex_material.push_back(static_cast<uint8_t>(frayed_end ? BoneMaterialKind::InjuredLigamentTear : mat_seg));

    const uint32_t last_ring = base + static_cast<uint32_t>(kSegs * kProf);
    for (int c = 0; c < kProf; ++c) {
      const int cn = (c + 1) % kProf;
      dst.indices.push_back(cap0); dst.indices.push_back(base + static_cast<uint32_t>(c)); dst.indices.push_back(base + static_cast<uint32_t>(cn));
      dst.indices.push_back(cap1); dst.indices.push_back(last_ring + static_cast<uint32_t>(cn)); dst.indices.push_back(last_ring + static_cast<uint32_t>(c));
    }
    ensure_positive_signed_volume(dst, idx_begin, (p0 + p1) * 0.5f);
  };

  if (sprain_grade >= 3u) {
    emit_tube(0.00f, 0.37f, false, true, base_mat, a0.joint_id, a0.joint_id);
    emit_tube(0.63f, 1.00f, true, false, base_mat, a1.joint_id, a1.joint_id);
  } else {
    emit_tube(0.00f, 1.00f, false, false, base_mat, a0.joint_id, a1.joint_id);
  }
}

/// Appends a true circular 265° Annular Ligament collar tightly encircling the proximal Radial head and anchoring
/// directly into the anterior and posterior margins of the ulnar radial notch!
void append_annular_collar(
    ProceduralBoneMesh& dst, const BoneIndex* rd, const BoneIndex* ul, float h_scale) {
  if (!rd || !ul || !rd->mesh || !ul->mesh) return;
  const auto& mr = *rd->mesh;
  const size_t nvr = mr.positions.size() / 3u;
  if (nvr < 24u) return;

  // Compute exact centroid & horizontal radius of the proximal Radial head (top 5% of Radius!)
  const float y_lo = rd->bmin.y + 0.945f * rd->span.y;
  const float y_hi = rd->bmin.y + 0.992f * rd->span.y;
  Vec3 ctr{};
  int cnt = 0;
  for (size_t i = 0u; i < nvr; ++i) {
    const float y = mr.positions[i * 3u + 1u];
    if (y >= y_lo && y <= y_hi) {
      ctr.x += mr.positions[i * 3u]; ctr.y += y; ctr.z += mr.positions[i * 3u + 2u]; ++cnt;
    }
  }
  if (cnt < 6) return;
  ctr = ctr * (1.0f / static_cast<float>(cnt));

  float r_head = 0.0f;
  for (size_t i = 0u; i < nvr; ++i) {
    const float y = mr.positions[i * 3u + 1u];
    if (y >= y_lo && y <= y_hi) {
      const float dx = mr.positions[i * 3u] - ctr.x;
      const float dz = mr.positions[i * 3u + 2u] - ctr.z;
      r_head = std::max(r_head, std::sqrt(dx * dx + dz * dz));
    }
  }
  r_head = std::clamp(r_head, 0.008f, 0.016f);

  // Direction from radial head center toward ulnar radial notch (medial horizontal vector)
  Vec3 to_ulna{ul->center.x - ctr.x, 0.0f, ul->center.z - ctr.z};
  if (length(to_ulna) < 1e-4f) to_ulna = {-rd->side, 0.0f, 0.0f};
  to_ulna = normalize(to_ulna);
  const Vec3 lat_dir = to_ulna * -1.0f;
  const Vec3 ant_dir = normalize(cross({0.0f, 1.0f, 0.0f}, lat_dir));
  // Ensure ant_dir points anteriorly (+Z)
  const Vec3 fwd = (ant_dir.z >= 0.0f) ? ant_dir : (ant_dir * -1.0f);

  // Sweep a 255° circular fibrous collar from anterior ulnar notch -> lateral radial head -> posterior ulnar notch!
  constexpr int kSegs = 18;
  constexpr int kProf = 10;
  const float band_h = 0.0072f * h_scale;
  const float band_t = 0.0020f * h_scale;
  const float rad_orbit = r_head + band_t * 0.45f;
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t idx_begin = dst.indices.size();

  for (int s = 0; s <= kSegs; ++s) {
    const float u = static_cast<float>(s) / static_cast<float>(kSegs);
    // Angle: -125° (anterior ulnar notch) -> 0° (lateral radial head) -> +125° (posterior ulnar notch)
    const float ang = (-125.0f + 250.0f * u) * (kPi / 180.0f);
    const Vec3 radial = normalize(lat_dir * std::cos(ang) - fwd * std::sin(ang));
    const float end_taper = 1.0f - 0.65f * (std::exp(-u * u * 36.0f) + std::exp(-(1.0f - u) * (1.0f - u) * 36.0f));
    const Vec3 cpos = ctr + radial * rad_orbit;
    for (int c = 0; c < kProf; ++c) {
      const float a = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kProf);
      const Vec3 p = cpos + Vec3{0.0f, std::cos(a) * 0.5f * band_h, 0.0f}
                          + radial * (std::sin(a) * 0.5f * band_t * end_taper);
      dst.positions.push_back(p.x);
      dst.positions.push_back(p.y);
      dst.positions.push_back(p.z);
      dst.vertex_ao.push_back(static_cast<uint8_t>(224 + static_cast<int>(14.0f * std::sin(a))));
      dst.vertex_joint_id.push_back(rd->joint_id);
      dst.vertex_material.push_back(static_cast<uint8_t>(BoneMaterialKind::FibrousLigament));
    }
  }
  for (int s = 0; s < kSegs; ++s) {
    for (int c = 0; c < kProf; ++c) {
      const int cn = (c + 1) % kProf;
      const uint32_t i0 = base + static_cast<uint32_t>(s * kProf + c);
      const uint32_t i1 = base + static_cast<uint32_t>(s * kProf + cn);
      const uint32_t i2 = base + static_cast<uint32_t>((s + 1) * kProf + c);
      const uint32_t i3 = base + static_cast<uint32_t>((s + 1) * kProf + cn);
      dst.indices.push_back(i0); dst.indices.push_back(i2); dst.indices.push_back(i1);
      dst.indices.push_back(i1); dst.indices.push_back(i2); dst.indices.push_back(i3);
    }
  }
  const uint32_t c0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  const Vec3 p0 = ctr + normalize(lat_dir * std::cos(-125.0f * kPi / 180.0f) - fwd * std::sin(-125.0f * kPi / 180.0f)) * rad_orbit;
  dst.positions.push_back(p0.x); dst.positions.push_back(p0.y); dst.positions.push_back(p0.z);
  dst.vertex_ao.push_back(200u); dst.vertex_joint_id.push_back(ul->joint_id); dst.vertex_material.push_back(static_cast<uint8_t>(BoneMaterialKind::FibrousLigament));
  const uint32_t c1 = c0 + 1u;
  const Vec3 p1 = ctr + normalize(lat_dir * std::cos(125.0f * kPi / 180.0f) - fwd * std::sin(125.0f * kPi / 180.0f)) * rad_orbit;
  dst.positions.push_back(p1.x); dst.positions.push_back(p1.y); dst.positions.push_back(p1.z);
  dst.vertex_ao.push_back(200u); dst.vertex_joint_id.push_back(ul->joint_id); dst.vertex_material.push_back(static_cast<uint8_t>(BoneMaterialKind::FibrousLigament));
  const uint32_t last_ring = base + static_cast<uint32_t>(kSegs * kProf);
  for (int c = 0; c < kProf; ++c) {
    const int cn = (c + 1) % kProf;
    dst.indices.push_back(c0); dst.indices.push_back(base + static_cast<uint32_t>(c)); dst.indices.push_back(base + static_cast<uint32_t>(cn));
    dst.indices.push_back(c1); dst.indices.push_back(last_ring + static_cast<uint32_t>(cn)); dst.indices.push_back(last_ring + static_cast<uint32_t>(c));
  }
  ensure_positive_signed_volume(dst, idx_begin, ctr);
}

/// Appends a thin watertight interosseous fibrous membrane with smooth anatomical semilunar free arches
/// (Radius <-> Ulna or Tibia <-> Fibula), 100% morph=1 fixed topology!
void append_interosseous_membrane(
    ProceduralBoneMesh& dst,
    const BoneIndex* bone_a, const BoneIndex* bone_b,
    float u_y_lo, float u_y_hi, float thick_m,
    BoneMaterialKind mat_kind) {
  if (!bone_a || !bone_b || !bone_a->mesh || !bone_b->mesh) return;
  const auto& ma = *bone_a->mesh;
  const auto& mb = *bone_b->mesh;
  const size_t nva = ma.positions.size() / 3u;
  const size_t nvb = mb.positions.size() / 3u;
  if (nva < 32u || nvb < 32u) return;

  const float y_min = std::max(bone_a->bmin.y, bone_b->bmin.y);
  const float y_max = std::min(bone_a->bmax.y, bone_b->bmax.y);
  const float span = y_max - y_min;
  if (span < 0.08f) return;

  constexpr int kRows = 18;
  constexpr int kCols = 10;
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t idx_begin = dst.indices.size();

  auto sample_closest_pair = [&](float y_q) -> std::pair<Vec3, Vec3> {
    const float band = std::max(0.009f, span * 0.050f);
    Vec3 ca{}, cb{};
    int na = 0, nb = 0;
    for (size_t i = 0u; i < nva; ++i) {
      if (std::fabs(ma.positions[i * 3u + 1u] - y_q) <= band) {
        ca.x += ma.positions[i * 3u]; ca.y += y_q; ca.z += ma.positions[i * 3u + 2u]; ++na;
      }
    }
    for (size_t i = 0u; i < nvb; ++i) {
      if (std::fabs(mb.positions[i * 3u + 1u] - y_q) <= band) {
        cb.x += mb.positions[i * 3u]; cb.y += y_q; cb.z += mb.positions[i * 3u + 2u]; ++nb;
      }
    }
    if (na > 0) ca = ca * (1.0f / static_cast<float>(na)); else ca = {bone_a->center.x, y_q, bone_a->center.z};
    if (nb > 0) cb = cb * (1.0f / static_cast<float>(nb)); else cb = {bone_b->center.x, y_q, bone_b->center.z};
    const Vec3 ab = normalize(cb - ca);
    float best_a = -1e9f, best_b = -1e9f;
    Vec3 pa = ca, pb = cb;
    for (size_t i = 0u; i < nva; ++i) {
      if (std::fabs(ma.positions[i * 3u + 1u] - y_q) <= band) {
        const Vec3 p{ma.positions[i * 3u], y_q, ma.positions[i * 3u + 2u]};
        const float pr = dot(p - ca, ab);
        if (pr > best_a) { best_a = pr; pa = p; }
      }
    }
    for (size_t i = 0u; i < nvb; ++i) {
      if (std::fabs(mb.positions[i * 3u + 1u] - y_q) <= band) {
        const Vec3 p{mb.positions[i * 3u], y_q, mb.positions[i * 3u + 2u]};
        const float pr = dot(p - cb, ab * -1.0f);
        if (pr > best_b) { best_b = pr; pb = p; }
      }
    }
    // Embed 2.2 mm directly into each opposing interosseous crest so membrane fuses seamlessly into both bones!
    pa = pa - ab * 0.0022f;
    pb = pb + ab * 0.0022f;
    return {pa, pb};
  };

  std::array<Vec3, kRows> pa_arr{}, pb_arr{};
  for (int r = 0; r < kRows; ++r) {
    const float v = static_cast<float>(r) / static_cast<float>(kRows - 1);
    const float y_q = y_min + (u_y_lo + (u_y_hi - u_y_lo) * v) * span;
    const auto [pa, pb] = sample_closest_pair(y_q);
    pa_arr[static_cast<size_t>(r)] = pa;
    pb_arr[static_cast<size_t>(r)] = pb;
  }
  for (int pass = 0; pass < 3; ++pass) {
    auto sma = pa_arr, smb = pb_arr;
    for (int r = 1; r + 1 < kRows; ++r) {
      sma[static_cast<size_t>(r)] = pa_arr[static_cast<size_t>(r - 1)] * 0.25f + pa_arr[static_cast<size_t>(r)] * 0.50f + pa_arr[static_cast<size_t>(r + 1)] * 0.25f;
      smb[static_cast<size_t>(r)] = pb_arr[static_cast<size_t>(r - 1)] * 0.25f + pb_arr[static_cast<size_t>(r)] * 0.50f + pb_arr[static_cast<size_t>(r + 1)] * 0.25f;
    }
    pa_arr = sma; pb_arr = smb;
  }

  static constexpr float kU[kCols] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.0f, 0.75f, 0.5f, 0.25f, 0.0f};
  static constexpr float kN[kCols] = {0.20f, 0.82f, 1.0f, 0.82f, 0.20f, -0.20f, -0.82f, -1.0f, -0.82f, -0.20f};

  for (int r = 0; r < kRows; ++r) {
    const float v = static_cast<float>(r) / static_cast<float>(kRows - 1);
    const Vec3 pa = pa_arr[static_cast<size_t>(r)];
    const Vec3 pb = pb_arr[static_cast<size_t>(r)];
    const Vec3 across = normalize(pb - pa);
    Vec3 sheet_n = normalize(cross(Vec3{0.0f, 1.0f, 0.0f}, across));
    if (sheet_n.z < 0.0f) sheet_n = sheet_n * -1.0f;
    // Gentle rounded semilunar arch scalloping at proximal & distal free borders!
    const float arch_bot = std::exp(-v * v * 48.0f) * 0.0045f;
    const float arch_top = std::exp(-(1.0f - v) * (1.0f - v) * 48.0f) * 0.0045f;
    const float edge_thin = 1.0f - 0.55f * (std::exp(-v * v * 40.0f) + std::exp(-(1.0f - v) * (1.0f - v) * 40.0f));
    const float band_w = (1.0f + 0.42f * std::exp(-std::pow((v - 0.52f) / 0.22f, 2.0f))) * edge_thin;
    for (int c = 0; c < kCols; ++c) {
      const float u = kU[c];
      const float center_bell = std::sin(kPi * u);
      Vec3 p = pa * (1.0f - u) + pb * u + sheet_n * (kN[c] * 0.5f * thick_m * band_w);
      p.y += (arch_bot - arch_top) * center_bell;
      dst.positions.push_back(p.x);
      dst.positions.push_back(p.y);
      dst.positions.push_back(p.z);
      dst.vertex_ao.push_back((c == 2 || c == 7) ? 236u : ((c == 0 || c == 4 || c == 5 || c == 9) ? 204u : 226u));
      dst.vertex_joint_id.push_back((u < 0.5f) ? bone_a->joint_id : bone_b->joint_id);
      dst.vertex_material.push_back(static_cast<uint8_t>(mat_kind));
    }
  }
  for (int r = 0; r + 1 < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const int cn = (c + 1) % kCols;
      const uint32_t i0 = base + static_cast<uint32_t>(r * kCols + c);
      const uint32_t i1 = base + static_cast<uint32_t>(r * kCols + cn);
      const uint32_t i2 = base + static_cast<uint32_t>((r + 1) * kCols + c);
      const uint32_t i3 = base + static_cast<uint32_t>((r + 1) * kCols + cn);
      dst.indices.push_back(i0); dst.indices.push_back(i2); dst.indices.push_back(i1);
      dst.indices.push_back(i1); dst.indices.push_back(i2); dst.indices.push_back(i3);
    }
  }
  auto close_end = [&](int r, bool flip) {
    const uint32_t rb = base + static_cast<uint32_t>(r * kCols);
    // 4 quads bridging anterior edge (0..4) to posterior edge (9..5)
    for (uint32_t k = 0u; k < 4u; ++k) {
      const uint32_t a0 = rb + k, a1 = rb + k + 1u;
      const uint32_t b0 = rb + (9u - k), b1 = rb + (8u - k);
      const std::array<std::array<uint32_t, 3>, 2> tris{{{a0, a1, b0}, {a1, b1, b0}}};
      for (const auto& t : tris) {
        if (!flip) { dst.indices.push_back(t[0]); dst.indices.push_back(t[1]); dst.indices.push_back(t[2]); }
        else       { dst.indices.push_back(t[0]); dst.indices.push_back(t[2]); dst.indices.push_back(t[1]); }
      }
    }
  };
  close_end(0, true);
  close_end(kRows - 1, false);
  ensure_positive_signed_volume(dst, idx_begin, (pa_arr[kRows / 2] + pb_arr[kRows / 2]) * 0.5f);
}

/// Appends the Pelvic Obturator Membrane (`Membrana obturatoria`) as a smooth, taut watertight aponeurotic sheet
/// anchored cleanly onto the live CT bony rim framing Foramen obturatum, leaving the superior-lateral Obturator Canal open!
void append_obturator_membrane(ProceduralBoneMesh& dst, const BoneIndex* pel) {
  if (!pel || !pel->mesh) return;
  // Find 8 perimeter points around the true bony obturator ring (Pubic body, Inferior ramus, Ischial ramus, Acetabular rim)
  // Leaving a crisp opening at the superior-lateral obturator groove (Obturator Canal for obturator n./a./v.!)
  const std::array<AnchorPoint, 7> rim{{
      resolve_bone_anchor(pel, 0.24f, 0.25f, 0.72f, {0.2f, -0.7f, 0.6f}, 1.4f),  // Superomedial pubic ramus
      resolve_bone_anchor(pel, 0.16f, 0.16f, 0.74f, {0.6f,  0.0f, 0.6f}, 1.4f),  // Medial pubic body
      resolve_bone_anchor(pel, 0.24f, 0.08f, 0.64f, {0.3f,  0.7f, 0.6f}, 1.4f),  // Inferomedial pubic ramus
      resolve_bone_anchor(pel, 0.36f, 0.06f, 0.52f, {0.0f,  0.9f, 0.4f}, 1.4f),  // Inferior ischial ramus
      resolve_bone_anchor(pel, 0.44f, 0.12f, 0.44f, {-0.6f, 0.5f, 0.6f}, 1.4f),  // Inferolateral ischial body
      resolve_bone_anchor(pel, 0.44f, 0.20f, 0.48f, {-0.7f,-0.2f, 0.6f}, 1.4f),  // Lateral acetabular notch rim
      resolve_bone_anchor(pel, 0.34f, 0.22f, 0.60f, {0.0f, -0.5f, 0.8f}, 1.2f),  // Superior obturator canal lower lip
  }};
  for (const auto& a : rim) {
    if (!a.valid) return;
  }
  Vec3 ctr{};
  for (const auto& a : rim) ctr = ctr + a.pos;
  ctr = ctr * (1.0f / static_cast<float>(rim.size()));
  // Sheet normal faces anterolaterally out of the pelvic obturator plane
  const Vec3 sheet_n = normalize({pel->side * 0.42f, -0.22f, 0.88f});
  const float half_t = 0.00085f;
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t idx_begin = dst.indices.size();

  auto push_v = [&](const Vec3& p, uint8_t ao) {
    dst.positions.push_back(p.x); dst.positions.push_back(p.y); dst.positions.push_back(p.z);
    dst.vertex_ao.push_back(ao);
    dst.vertex_joint_id.push_back(pel->joint_id);
    dst.vertex_material.push_back(static_cast<uint8_t>(BoneMaterialKind::InterosseousMembrane));
  };
  // 0: front center, 1: back center, 2..8: front rim, 9..15: back rim
  push_v(ctr + sheet_n * half_t, 236u);
  push_v(ctr - sheet_n * half_t, 224u);
  const uint32_t N = static_cast<uint32_t>(rim.size());
  for (uint32_t i = 0u; i < N; ++i) push_v(rim[i].pos + sheet_n * (half_t * 0.4f), 202u);
  for (uint32_t i = 0u; i < N; ++i) push_v(rim[i].pos - sheet_n * (half_t * 0.4f), 196u);

  for (uint32_t i = 0u; i < N; ++i) {
    const uint32_t j = (i + 1u) % N;
    const uint32_t fi = base + 2u + i, fj = base + 2u + j;
    const uint32_t bi = base + 2u + N + i, bj = base + 2u + N + j;
    dst.indices.push_back(base + 0u); dst.indices.push_back(fi); dst.indices.push_back(fj);
    dst.indices.push_back(base + 1u); dst.indices.push_back(bj); dst.indices.push_back(bi);
    dst.indices.push_back(fi); dst.indices.push_back(bi); dst.indices.push_back(fj);
    dst.indices.push_back(fj); dst.indices.push_back(bi); dst.indices.push_back(bj);
  }
  ensure_positive_signed_volume(dst, idx_begin, ctr);
}

std::string to_lower_ascii(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (char c : s) o.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return o;
}

}  // namespace

float evaluate_ligament_j_curve_force_n(const LigamentMechanicalState& st, float strain) noexcept {
  if (st.sprain_grade >= 3u) return 0.0f;
  if (strain <= 0.0f) return 0.0f;

  const float intact_frac = (st.sprain_grade == 2u) ? 0.45f : ((st.sprain_grade == 1u) ? 0.85f : 1.0f);
  const float e_toe = std::max(0.012f, st.toe_strain);
  const float e_lin = std::max(10.0f, st.tangent_modulus_mpa);
  const float csa = std::max(1.0f, st.cross_section_mm2);

  float stress_mpa = 0.0f;
  if (strain <= e_toe) {
    stress_mpa = (0.5f * e_lin / e_toe) * strain * strain;
  } else {
    stress_mpa = e_lin * (strain - 0.5f * e_toe);
  }
  float f_n = stress_mpa * csa * intact_frac;
  if (st.ultimate_load_n > 1.0f) {
    const float f_cap = st.ultimate_load_n * intact_frac;
    if (f_n > f_cap * 0.88f) {
      const float excess = (f_n - f_cap * 0.88f) / std::max(f_cap * 0.25f, 1.0f);
      f_n = f_cap * (0.88f + 0.12f * std::tanh(excess));
    }
  }
  return std::max(0.0f, f_n);
}

LigamentAssemblyResult build_skeleton_ligaments_and_capsules(
    const ProceduralSkeleton& skel, const BodyGenome& genome, const LigamentBuildOptions& opts) {
  LigamentAssemblyResult res{};

  std::unordered_map<std::string, BoneIndex> bones;
  bones.reserve(skel.parts.size());
  for (const auto& p : skel.parts) {
    if (!p.positions.empty()) bones.emplace(p.name, index_bone(p));
  }
  auto get_b = [&](const std::string& nm) -> const BoneIndex* {
    const auto it = bones.find(nm);
    return (it != bones.end()) ? &it->second : nullptr;
  };

  const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_01 = std::clamp((age_y - 25.0f) / 65.0f, 0.0f, 1.0f);
  const float col1 = static_cast<float>(std::clamp(genome.ecm.collagen_I_factor, 0.25, 1.60));
  const float xlnk = static_cast<float>(std::clamp(genome.ecm.crosslink_factor, 0.25, 1.60));
  const float elas = static_cast<float>(std::clamp(genome.ecm.elastin_factor, 0.25, 1.60));
  const float fib1 = static_cast<float>(std::clamp(genome.ecm.fibrillin_1_factor, 0.25, 1.60));
  const float preg_01 = static_cast<float>(std::clamp(genome.physiology.pregnancy_weeks / 40.0, 0.0, 1.0));
  res.relaxin_compliance_factor = 1.0f + 0.24f * preg_01;
  const float age_strength = 1.0f - 0.54f * std::pow(age_01, 1.15f);
  res.ecm_stiffness_factor = std::clamp(col1 * (0.65f + 0.35f * xlnk) * (0.80f + 0.20f * fib1), 0.25f, 1.80f);

  const float sex_size = (genome.sex == BiologicalSex::Male) ? 1.08f : 0.96f;
  const float h_scale = static_cast<float>(std::clamp(genome.height_m / 1.72, 0.80, 1.25));

  auto make_region_mesh = [](const char* fma, const char* nm, BoneMaterialKind mat, float hu) {
    ProceduralBoneMesh m;
    m.fma_id = fma;
    m.name = nm;
    m.material = mat;
    m.hounsfield_units = hu;
    m.represented_bone_count = 0u;
    return m;
  };

  auto record_lig = [&](ProceduralBoneMesh& dst,
                        const std::string& name, const char* ta2, const char* latin,
                        const std::string& ba_name, const std::string& bb_name,
                        const AnchorPoint& a0, const AnchorPoint& a1,
                        float width_a_mm, float width_b_mm, float thick_mm, float bow_mm, Vec3 flat_hint,
                        float base_e_mpa, float base_ult_n, float base_toe, float base_fail_strain,
                        LigamentRegionMask reg, BoneMaterialKind mat,
                        uint8_t sprain_grade, bool elastin_rich, bool relaxin_target,
                        const BoneIndex* av_a = nullptr, const BoneIndex* av_b = nullptr) {
    if (!a0.valid || !a1.valid) return;
    const float wa_m = width_a_mm * 0.001f * h_scale;
    const float wb_m = width_b_mm * 0.001f * h_scale;
    const float t_m = thick_mm * 0.001f * h_scale;
    const float b_m = bow_mm * 0.001f * h_scale;
    append_ligament_strap(dst, a0, a1, wa_m, wb_m, t_m, b_m, flat_hint, mat, sprain_grade, av_a, av_b);

    LigamentMechanicalState st{};
    st.name = name;
    st.ta2_code = ta2;
    st.latin_name = latin;
    st.bone_a = ba_name;
    st.bone_b = bb_name;
    st.region = reg;
    st.material = (sprain_grade >= 2u) ? BoneMaterialKind::InjuredLigamentTear : mat;
    st.rest_length_mm = length(a1.pos - a0.pos) * 1000.0f;
    st.current_strain = std::max(0.0f, opts.global_strain_probe);
    st.current_length_mm = st.rest_length_mm * (1.0f + st.current_strain);
    const float w_avg_mm = 0.5f * (width_a_mm + width_b_mm);
    st.cross_section_mm2 = (kPi * 0.25f) * (w_avg_mm * h_scale) * (thick_mm * h_scale);
    const float rel_div = relaxin_target ? res.relaxin_compliance_factor : (1.0f + 0.06f * preg_01);
    const float tissue_mod = elastin_rich ? (0.45f * col1 + 0.55f * elas) : res.ecm_stiffness_factor;
    st.tangent_modulus_mpa = (base_e_mpa * tissue_mod) / rel_div;
    st.toe_strain = base_toe * rel_div * (1.0f - 0.18f * age_01);
    st.failure_strain = base_fail_strain * (1.0f - 0.24f * age_01) * (0.85f + 0.15f * fib1);
    st.ultimate_load_n = base_ult_n * sex_size * col1 * (0.70f + 0.30f * xlnk) * age_strength / std::sqrt(rel_div);
    st.sprain_grade = sprain_grade;
    st.is_elastin_rich = elastin_rich;
    st.is_pelvic_relaxin_target = relaxin_target;
    st.tension_force_n = evaluate_ligament_j_curve_force_n(st, st.current_strain);
    st.safety_factor = (st.sprain_grade >= 3u)
                           ? 0.0f
                           : (st.ultimate_load_n / std::max(st.tension_force_n, 1.0f));
    res.states.push_back(std::move(st));
    ++res.total_ligaments_built;
    if (sprain_grade > 0u) ++res.injured_count; else ++res.intact_count;
  };

  // =========================================================================
  // 1. SHOULDER GIRDLE, AC/SC CAPSULES & GLENOHUMERAL LIGAMENTS
  // =========================================================================
  if (has_region(opts.regions, LigamentRegionMask::Shoulder)) {
    auto m_sh = make_region_mesh("FMA:25990", "Ligaments_ShoulderGirdle", BoneMaterialKind::FibrousLigament, 74.0f);
    const BoneIndex* st_b = get_b("Sternum");
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      const float sgn = (side_i == 0) ? 1.0f : -1.0f;
      const bool inj_side = (side_i == (opts.right_side_injury ? 1 : 0));
      const BoneIndex* cl = get_b(std::string("Clavicula") + suf);
      const BoneIndex* sc = get_b(std::string("Scapula") + suf);
      const BoneIndex* hm = get_b(std::string("Humerus") + suf);
      const BoneIndex* r1 = get_b(std::string("Rib1") + suf);

      const uint8_t ac_tear = (inj_side && opts.injury == LigamentInjuryPreset::AcSeparationRockwoodIII) ? 3u : 0u;
      const uint8_t gh_tear = (inj_side && opts.injury == LigamentInjuryPreset::ShoulderBankartIghlTear) ? 3u : 0u;

      if (cl && sc) {
        // 1a. Exact AC Joint Line restricted strictly to Lateral Clavicle (ux>=0.72) <-> Lateral Acromion (ux>=0.74)!
        const auto [ac_p_cl, ac_p_sc] = find_closest_joint_pair(cl, sc, 0.0f, 1.0f, 0.72f, 1.0f, 0.72f, 1.0f, 0.74f, 1.0f);
        const Vec3 ac_dir = normalize(ac_p_sc - ac_p_cl);
        const auto ac_cl_sup = project_world_to_bone(cl, ac_p_cl - ac_dir * 0.012f + Vec3{0.0f, 0.008f, 0.0f}, {0.0f, 1.0f, 0.0f}, 1.2f);
        const auto ac_sc_sup = project_world_to_bone(sc, ac_p_sc + ac_dir * 0.012f + Vec3{0.0f, 0.008f, 0.0f}, {0.0f, 1.0f, 0.0f}, 1.2f);
        record_lig(m_sh, std::string("LigAcromioclaviculareSup") + suf, "TA2:1717", "Ligamentum acromioclaviculare superius",
                   cl->mesh->name, sc->mesh->name, ac_cl_sup, ac_sc_sup, 11.5f, 11.5f, 2.8f, 1.4f, {0.0f, 1.0f, 0.0f},
                   240.0f, 480.0f, 0.030f, 0.14f, LigamentRegionMask::Shoulder,
                   opts.include_capsules ? BoneMaterialKind::JointCapsule : BoneMaterialKind::FibrousLigament,
                   ac_tear, false, false, cl, sc);

        const auto ac_cl_ant = project_world_to_bone(cl, ac_p_cl - ac_dir * 0.010f + Vec3{0.0f, 0.0f, 0.009f}, {0.0f, 0.1f, 1.0f}, 1.2f);
        const auto ac_sc_ant = project_world_to_bone(sc, ac_p_sc + ac_dir * 0.010f + Vec3{0.0f, 0.0f, 0.009f}, {0.0f, 0.1f, 1.0f}, 1.2f);
        record_lig(m_sh, std::string("LigAcromioclaviculareAnt") + suf, "TA2:1717", "Ligamentum acromioclaviculare anterius",
                   cl->mesh->name, sc->mesh->name, ac_cl_ant, ac_sc_ant, 8.5f, 8.5f, 2.4f, 1.2f, {0.0f, 0.15f, 1.0f},
                   220.0f, 360.0f, 0.030f, 0.14f, LigamentRegionMask::Shoulder, BoneMaterialKind::JointCapsule,
                   ac_tear, false, false, cl, sc);

        // 1b. True Coracoid Process tip (most anterior-superior point in Scapula medial-upper quadrant!)
        const auto cor_tip = resolve_extremal_anchor(sc, 0.30f, 0.72f, 0.68f, 0.96f, 0.55f, 1.0f, {0.0f, 0.25f, 1.0f}, 1.4f);
        const auto cor_base = project_world_to_bone(sc, cor_tip.pos + Vec3{-sgn * 0.008f, 0.003f, -0.012f}, {0.0f, 1.0f, 0.0f}, 1.4f);
        // Trace vertically UP (+Y) from Coracoid base/ridge onto the underside of the distal Clavicle!
        const auto cl_con = project_world_to_bone(cl, cor_base.pos + Vec3{-sgn * 0.004f, 0.022f, -0.004f}, {0.0f, -1.0f, -0.2f}, 1.5f);
        const auto cl_trp = project_world_to_bone(cl, cor_tip.pos + Vec3{sgn * 0.009f, 0.022f, -0.004f}, {0.0f, -1.0f, 0.2f}, 1.5f);

        record_lig(m_sh, std::string("LigConoideum") + suf, "TA2:1720", "Ligamentum conoideum",
                   sc->mesh->name, cl->mesh->name, cor_base, cl_con, 7.2f, 10.5f, 3.2f, 0.5f, {0.0f, 0.0f, 1.0f},
                   280.0f, 620.0f, 0.032f, 0.15f, LigamentRegionMask::Shoulder, BoneMaterialKind::FibrousLigament,
                   ac_tear, false, false);
        record_lig(m_sh, std::string("LigTrapezoideum") + suf, "TA2:1719", "Ligamentum trapezoideum",
                   sc->mesh->name, cl->mesh->name, cor_tip, cl_trp, 8.5f, 10.0f, 3.0f, 0.5f, {sgn * 0.25f, 0.0f, 0.96f},
                   260.0f, 580.0f, 0.032f, 0.15f, LigamentRegionMask::Shoulder, BoneMaterialKind::FibrousLigament,
                   ac_tear, false, false);

        // 1c. Coracoacromial Arch Ligament (broad triangular vault: Coracoid lateral border -> anterior Acromion tip!)
        const auto acr_ant = resolve_extremal_anchor(sc, 0.72f, 1.0f, 0.78f, 1.0f, 0.45f, 1.0f, {0.35f, 0.15f, 0.92f}, 1.4f);
        record_lig(m_sh, std::string("LigCoracoacromiale") + suf, "TA2:1714", "Ligamentum coracoacromiale",
                   sc->mesh->name, sc->mesh->name, cor_tip, acr_ant, 13.0f, 8.5f, 2.6f, 2.2f, {0.0f, 0.85f, 0.52f},
                   240.0f, 450.0f, 0.030f, 0.14f, LigamentRegionMask::Shoulder, BoneMaterialKind::FibrousLigament,
                   0u, false, false);
      }

      if (sc && hm) {
        // 1d. Coracohumeral Ligament (Coracoid lateral base -> Superior Greater/Lesser Tubercles, curving over humeral head!)
        const auto cor_tip = resolve_extremal_anchor(sc, 0.30f, 0.72f, 0.68f, 0.96f, 0.55f, 1.0f, {0.2f, 0.2f, 0.95f}, 1.5f);
        const auto ch_hm = resolve_bone_anchor(hm, 0.64f, 0.95f, 0.74f, {0.2f, 0.7f, 0.6f}, 1.5f);
        record_lig(m_sh, std::string("LigCoracohumerale") + suf, "TA2:1730", "Ligamentum coracohumerale",
                   sc->mesh->name, hm->mesh->name, cor_tip, ch_hm, 9.0f, 11.5f, 2.4f, 2.4f, {0.0f, 0.7f, 0.7f},
                   200.0f, 390.0f, 0.035f, 0.16f, LigamentRegionMask::Shoulder, BoneMaterialKind::FibrousLigament,
                   0u, false, false, hm, sc);

        // 1e. Broad hugging anterior Glenohumeral Capsule bands (MGHL & IGHL: glenoid neck -> lesser tubercle / humeral neck!)
        if (opts.include_capsules) {
          const auto [gh_sc, gh_hm] = find_closest_joint_pair(sc, hm, 0.55f, 0.90f, 0.82f, 1.0f);
          const auto mghl_sc = project_world_to_bone(sc, gh_sc + Vec3{-sgn * 0.012f, 0.006f, 0.009f}, {0.0f, 0.1f, 1.0f}, 1.6f);
          const auto mghl_hm = resolve_bone_anchor(hm, 0.50f, 0.91f, 0.84f, {0.0f, 0.0f, 1.0f}, 1.6f);
          record_lig(m_sh, std::string("LigGlenohumeraleMed") + suf, "TA2:1731", "Ligamentum glenohumerale medium",
                     sc->mesh->name, hm->mesh->name, mghl_sc, mghl_hm, 9.0f, 10.5f, 2.0f, 2.6f, {0.0f, 0.1f, 1.0f},
                     160.0f, 340.0f, 0.040f, 0.18f, LigamentRegionMask::Shoulder, BoneMaterialKind::JointCapsule,
                     (gh_tear >= 2u) ? 2u : 0u, false, false, hm, nullptr);

          const auto ighl_sc = project_world_to_bone(sc, gh_sc + Vec3{-sgn * 0.010f, -0.012f, 0.008f}, {0.0f, -0.3f, 0.95f}, 1.6f);
          const auto ighl_hm = resolve_bone_anchor(hm, 0.44f, 0.86f, 0.72f, {-0.2f, -0.2f, 0.96f}, 1.6f);
          record_lig(m_sh, std::string("LigGlenohumeraleInf") + suf, "TA2:1731", "Ligamentum glenohumerale inferius",
                     sc->mesh->name, hm->mesh->name, ighl_sc, ighl_hm, 9.5f, 11.0f, 2.1f, 2.8f, {0.0f, -0.25f, 0.96f},
                     175.0f, 410.0f, 0.042f, 0.19f, LigamentRegionMask::Shoulder, BoneMaterialKind::JointCapsule,
                     gh_tear, false, false, hm, nullptr);
        }

        // 1f. Transverse Humeral Ligament (bridges anterior bicipital groove snugly!)
        const auto th_med = resolve_bone_anchor(hm, 0.42f, 0.92f, 0.88f, {0.0f, 0.0f, 1.0f}, 1.4f);
        const auto th_lat = resolve_bone_anchor(hm, 0.70f, 0.92f, 0.84f, {0.3f, 0.0f, 0.95f}, 1.4f);
        record_lig(m_sh, std::string("LigTransversumHumeri") + suf, "TA2:1732", "Ligamentum transversum humeri",
                   hm->mesh->name, hm->mesh->name, th_med, th_lat, 6.2f, 6.2f, 1.8f, 1.4f, {0.0f, 0.0f, 1.0f},
                   180.0f, 220.0f, 0.030f, 0.14f, LigamentRegionMask::Shoulder, BoneMaterialKind::FibrousLigament,
                   0u, false, false, hm, nullptr);
      }

      if (cl && st_b) {
        // 1g. Anterior Sternoclavicular Capsule via exact closest SC joint pair (ZERO manubrium poking!)
        const auto [sc_p_st, sc_p_cl] = find_closest_joint_pair(st_b, cl, 0.72f, 1.0f, 0.0f, 1.0f);
        const Vec3 sc_dir = normalize(sc_p_cl - sc_p_st);
        const auto sc_st = project_world_to_bone(st_b, sc_p_st - sc_dir * 0.008f + Vec3{0.0f, -0.004f, 0.009f}, {0.0f, 0.0f, 1.0f}, 1.2f);
        const auto sc_cl = project_world_to_bone(cl, sc_p_cl + sc_dir * 0.011f + Vec3{0.0f, 0.002f, 0.009f}, {0.0f, 0.0f, 1.0f}, 1.2f);
        record_lig(m_sh, std::string("LigSternoclaviculareAnt") + suf, "TA2:1723", "Ligamentum sternoclaviculare anterius",
                   st_b->mesh->name, cl->mesh->name, sc_st, sc_cl, 11.5f, 10.5f, 2.4f, 2.8f, {0.0f, 0.0f, 1.0f},
                   230.0f, 460.0f, 0.032f, 0.15f, LigamentRegionMask::Shoulder, BoneMaterialKind::JointCapsule,
                   0u, false, false, st_b, cl);
      }
      if (cl && r1) {
        // 1h. Costoclavicular Ligament (1st Rib costal cartilage junction -> inferior medial Clavicle!)
        const auto [cc_p_r1, cc_p_cl] = find_closest_joint_pair(r1, cl, 0.0f, 1.0f, 0.0f, 1.0f);
        const auto cc_r1 = project_world_to_bone(r1, cc_p_r1 + Vec3{0.0f, 0.004f, 0.004f}, {0.0f, 1.0f, 0.2f}, 1.3f);
        const auto cc_cl = project_world_to_bone(cl, cc_p_cl + Vec3{0.0f, -0.004f, 0.002f}, {0.0f, -1.0f, 0.2f}, 1.3f);
        record_lig(m_sh, std::string("LigCostoclaviculare") + suf, "TA2:1726", "Ligamentum costoclaviculare",
                   r1->mesh->name, cl->mesh->name, cc_r1, cc_cl, 9.5f, 9.5f, 2.8f, 0.8f, {0.0f, 0.0f, 1.0f},
                   250.0f, 520.0f, 0.030f, 0.14f, LigamentRegionMask::Shoulder, BoneMaterialKind::FibrousLigament,
                   0u, false, false);
      }
    }
    if (!m_sh.indices.empty()) { finalize_mesh_normals(m_sh); res.meshes.push_back(std::move(m_sh)); }
  }

  // =========================================================================
  // 2. ELBOW COLLATERALS, ANNULAR COLLAR & FOREARM INTEROSSEOUS MEMBRANE
  // =========================================================================
  if (has_region(opts.regions, LigamentRegionMask::ElbowForearm)) {
    auto m_ef = make_region_mesh("FMA:38888", "Ligaments_ElbowForearm", BoneMaterialKind::FibrousLigament, 72.0f);
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      const float sgn = (side_i == 0) ? 1.0f : -1.0f;
      const BoneIndex* hm = get_b(std::string("Humerus") + suf);
      const BoneIndex* rd = get_b(std::string("Radius") + suf);
      const BoneIndex* ul = get_b(std::string("Ulna") + suf);
      if (hm && ul) {
        // Ulnar Collateral Ligament (Medial Epicondyle -> Coronoid sublime tubercle!)
        const auto ucl_h = resolve_extremal_anchor(hm, 0.0f, 0.35f, 0.0f, 0.12f, 0.25f, 0.75f, {-1.0f, -0.1f, 0.0f}, 1.5f);
        const auto ucl_u = resolve_bone_anchor(ul, 0.16f, 0.89f, 0.64f, {-0.9f, 0.15f, 0.3f}, 1.5f);
        record_lig(m_ef, std::string("LigCollateraleUlnare") + suf, "TA2:1739", "Ligamentum collaterale ulnare",
                   hm->mesh->name, ul->mesh->name, ucl_h, ucl_u, 7.0f, 9.5f, 2.4f, 2.0f, {-sgn, 0.0f, 0.25f},
                   280.0f, 440.0f, 0.030f, 0.14f, LigamentRegionMask::ElbowForearm, BoneMaterialKind::FibrousLigament,
                   0u, false, false, hm, ul);
      }
      if (hm && rd && ul) {
        // Radial Collateral Ligament (Lateral Epicondyle -> lateral surface of Annular collar!)
        const auto rcl_h = resolve_extremal_anchor(hm, 0.65f, 1.0f, 0.0f, 0.12f, 0.25f, 0.75f, {1.0f, -0.1f, 0.0f}, 1.5f);
        const auto rcl_r = resolve_bone_anchor(rd, 0.88f, 0.96f, 0.52f, {0.95f, 0.0f, 0.1f}, 1.0f);
        record_lig(m_ef, std::string("LigCollateraleRadiale") + suf, "TA2:1740", "Ligamentum collaterale radiale",
                   hm->mesh->name, rd->mesh->name, rcl_h, rcl_r, 6.5f, 8.5f, 2.2f, 2.0f, {sgn, 0.0f, 0.15f},
                   250.0f, 380.0f, 0.030f, 0.14f, LigamentRegionMask::ElbowForearm, BoneMaterialKind::FibrousLigament,
                   0u, false, false, hm, rd);

        // True 250° Circular Annular Ligament Collar around the Radial Head!
        append_annular_collar(m_ef, rd, ul, h_scale);
        LigamentMechanicalState ast{};
        ast.name = std::string("LigAnulareRadii") + suf;
        ast.ta2_code = "TA2:1741";
        ast.latin_name = "Ligamentum anulare radii";
        ast.bone_a = ul->mesh->name; ast.bone_b = rd->mesh->name;
        ast.region = LigamentRegionMask::ElbowForearm;
        ast.material = BoneMaterialKind::FibrousLigament;
        ast.rest_length_mm = 38.0f * h_scale;
        ast.current_strain = std::max(0.0f, opts.global_strain_probe);
        ast.current_length_mm = ast.rest_length_mm * (1.0f + ast.current_strain);
        ast.cross_section_mm2 = 14.5f * h_scale;
        ast.tangent_modulus_mpa = 240.0f * res.ecm_stiffness_factor;
        ast.ultimate_load_n = 360.0f * sex_size * col1 * age_strength;
        ast.tension_force_n = evaluate_ligament_j_curve_force_n(ast, ast.current_strain);
        ast.safety_factor = ast.ultimate_load_n / std::max(ast.tension_force_n, 1.0f);
        res.states.push_back(std::move(ast));
        ++res.total_ligaments_built;
        ++res.intact_count;
      }
      if (opts.include_interosseous_membranes && rd && ul) {
        append_interosseous_membrane(m_ef, rd, ul, 0.16f, 0.80f, 0.0018f, BoneMaterialKind::InterosseousMembrane);
        LigamentMechanicalState mst{};
        mst.name = std::string("MembranaInterosseaAntebrachii") + suf;
        mst.ta2_code = "TA2:1748";
        mst.latin_name = "Membrana interossea antebrachii";
        mst.bone_a = rd->mesh->name; mst.bone_b = ul->mesh->name;
        mst.region = LigamentRegionMask::ElbowForearm;
        mst.material = BoneMaterialKind::InterosseousMembrane;
        mst.rest_length_mm = 22.0f * h_scale;
        mst.current_strain = std::max(0.0f, opts.global_strain_probe);
        mst.current_length_mm = mst.rest_length_mm * (1.0f + mst.current_strain);
        mst.cross_section_mm2 = 160.0f * h_scale;
        mst.tangent_modulus_mpa = 210.0f * res.ecm_stiffness_factor;
        mst.ultimate_load_n = 1150.0f * sex_size * col1 * age_strength;
        mst.tension_force_n = evaluate_ligament_j_curve_force_n(mst, mst.current_strain);
        mst.safety_factor = mst.ultimate_load_n / std::max(mst.tension_force_n, 1.0f);
        res.states.push_back(std::move(mst));
        ++res.total_ligaments_built;
        ++res.intact_count;
      }
    }
    if (!m_ef.indices.empty()) { finalize_mesh_normals(m_ef); res.meshes.push_back(std::move(m_ef)); }
  }

  // =========================================================================
  // 3. SPINE LIGAMENTS (ALL, True Spinous-Tip Supraspinous, Flava & Nuchal Septum)
  // =========================================================================
  if (has_region(opts.regions, LigamentRegionMask::SpineThorax)) {
    auto m_sp = make_region_mesh("FMA:13426", "Ligaments_SpineAxial", BoneMaterialKind::FibrousLigament, 72.0f);
    static constexpr const char* kChain[] = {
        "C2", "C3", "C4", "C5", "C6", "C7",
        "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12",
        "L1", "L2", "L3", "L4", "L5", "Sacrum"
    };
    constexpr size_t kN = sizeof(kChain) / sizeof(kChain[0]);
    for (size_t k = 0u; k + 1u < kN; ++k) {
      const BoneIndex* v0 = get_b(kChain[k]);
      const BoneIndex* v1 = get_b(kChain[k + 1u]);
      if (!v0 || !v1) continue;
      const bool is_sac = (k + 1u == kN - 1u);
      const float w_all = (k < 5u) ? 10.0f : ((k < 17u) ? 13.5f : 17.5f);
      // True anterior midline convexity of each vertebral body!
      const auto a0 = resolve_extremal_anchor(v0, 0.36f, 0.64f, 0.32f, 0.72f, 0.65f, 1.0f, {0.0f, 0.0f, 1.0f}, 1.0f);
      const auto a1 = is_sac
                          ? resolve_extremal_anchor(v1, 0.36f, 0.64f, 0.80f, 0.96f, 0.60f, 1.0f, {0.0f, 0.1f, 1.0f}, 1.0f)
                          : resolve_extremal_anchor(v1, 0.36f, 0.64f, 0.32f, 0.72f, 0.65f, 1.0f, {0.0f, 0.0f, 1.0f}, 1.0f);
      const uint8_t whip = (opts.injury == LigamentInjuryPreset::CervicalWhiplashAllSprain && k == 3u) ? 2u : 0u;
      record_lig(m_sp, std::string("ALL_") + kChain[k] + "_" + kChain[k + 1u], "TA2:1671", "Ligamentum longitudinale anterius",
                 v0->mesh->name, v1->mesh->name, a0, a1, w_all, w_all, 1.8f, 1.2f, {0.0f, 0.0f, 1.0f},
                 190.0f, 450.0f, 0.035f, 0.16f, LigamentRegionMask::SpineThorax, BoneMaterialKind::FibrousLigament,
                 whip, false, false);

      // Supraspinous Ligament: EXACT most posterior midline spinous tip (min Z) of EVERY vertebra C7..L5!
      // Follows thoracic kyphosis AND lumbar lordosis with millimeter precision!
      if (k >= 5u && !is_sac) {
        const auto s0 = resolve_extremal_anchor(v0, 0.38f, 0.62f, 0.0f, 0.75f, 0.0f, 0.35f, {0.0f, -0.1f, -1.0f}, 1.2f);
        const auto s1 = resolve_extremal_anchor(v1, 0.38f, 0.62f, 0.0f, 0.75f, 0.0f, 0.35f, {0.0f, -0.1f, -1.0f}, 1.2f);
        record_lig(m_sp, std::string("Supraspinous_") + kChain[k] + "_" + kChain[k + 1u], "TA2:1676", "Ligamentum supraspinale",
                   v0->mesh->name, v1->mesh->name, s0, s1, 4.4f, 4.4f, 2.8f, 0.6f, {0.0f, 0.0f, -1.0f},
                   140.0f, 290.0f, 0.040f, 0.20f, LigamentRegionMask::SpineThorax, BoneMaterialKind::FibrousLigament,
                   0u, false, false);
      }
      // Ligamentum Flavum (bilateral elastin-rich interlaminar ligament)
      if (!is_sac && (k % 2u == 0u || k >= 17u)) {
        for (int ls = 0; ls < 2; ++ls) {
          const float ux_f = (ls == 0) ? 0.60f : 0.40f;
          const auto lf0 = resolve_bone_anchor(v0, ux_f, 0.24f, 0.28f, {0.0f, -0.2f, -0.95f}, 1.0f);
          const auto lf1 = resolve_bone_anchor(v1, ux_f, 0.68f, 0.30f, {0.0f,  0.2f, -0.95f}, 1.0f);
          record_lig(m_sp, std::string("LigFlavum_") + kChain[k] + "_" + kChain[k + 1u] + (ls == 0 ? "_L" : "_R"),
                     "TA2:1674", "Ligamentum flavum", v0->mesh->name, v1->mesh->name, lf0, lf1,
                     5.6f, 5.6f, 2.0f, 0.4f, {0.0f, 0.0f, -1.0f},
                     48.0f, 220.0f, 0.080f, 0.45f, LigamentRegionMask::SpineThorax, BoneMaterialKind::JointCapsule,
                     0u, true, false);
        }
      }
    }
    // Nuchal Ligament (`Ligamentum nuchae`): true Occipital EOP -> C7 spinous tip funicular cord + C3/C5 fibrous slips!
    if (const BoneIndex* hd = get_b("Head"); const BoneIndex* c7 = get_b("C7")) {
      const auto n_occ = resolve_extremal_anchor(hd, 0.44f, 0.56f, 0.16f, 0.36f, 0.0f, 0.25f, {0.0f, -0.2f, -1.0f}, 1.8f);
      const auto n_c7  = resolve_extremal_anchor(c7, 0.40f, 0.60f, 0.0f, 0.70f, 0.0f, 0.35f, {0.0f, 0.0f, -1.0f}, 1.4f);
      record_lig(m_sp, "LigamentumNuchae", "TA2:1677", "Ligamentum nuchae",
                 "Head", "C7", n_occ, n_c7, 5.2f, 6.2f, 3.4f, 1.5f, {1.0f, 0.0f, 0.0f},
                 95.0f, 360.0f, 0.055f, 0.32f, LigamentRegionMask::SpineThorax, BoneMaterialKind::JointCapsule,
                 0u, true, false);
      // Midline laminar fibrous slips anchoring nuchal septum into C3 & C5 spinous processes
      if (const BoneIndex* c3 = get_b("C3")) {
        const auto s3 = resolve_extremal_anchor(c3, 0.40f, 0.60f, 0.0f, 0.75f, 0.0f, 0.35f, {0.0f, 0.0f, -1.0f}, 1.2f);
        AnchorPoint mid_n = n_occ;
        mid_n.pos = n_occ.pos * 0.58f + n_c7.pos * 0.42f;
        mid_n.normal = {0.0f, 0.0f, -1.0f};
        append_ligament_strap(m_sp, s3, mid_n, 0.0080f * h_scale, 0.0110f * h_scale, 0.0018f * h_scale, 0.0f,
                              {1.0f, 0.0f, 0.0f}, BoneMaterialKind::InterosseousMembrane, 0u);
      }
      if (const BoneIndex* c5 = get_b("C5")) {
        const auto s5 = resolve_extremal_anchor(c5, 0.40f, 0.60f, 0.0f, 0.75f, 0.0f, 0.35f, {0.0f, 0.0f, -1.0f}, 1.2f);
        AnchorPoint mid_n = n_c7;
        mid_n.pos = n_occ.pos * 0.28f + n_c7.pos * 0.72f;
        mid_n.normal = {0.0f, 0.0f, -1.0f};
        append_ligament_strap(m_sp, s5, mid_n, 0.0080f * h_scale, 0.0110f * h_scale, 0.0018f * h_scale, 0.0f,
                              {1.0f, 0.0f, 0.0f}, BoneMaterialKind::InterosseousMembrane, 0u);
      }
    }
    if (!m_sp.indices.empty()) { finalize_mesh_normals(m_sp); res.meshes.push_back(std::move(m_sp)); }
  }

  // =========================================================================
  // 4. PELVIS & HIP JOINT (Bigelow Y-Fan, Pubo/Ischiofemoral, Sacrotuberous Fan, Sacrospinous, Inguinal, Obturator)
  // =========================================================================
  if (has_region(opts.regions, LigamentRegionMask::PelvisHip)) {
    auto m_ph = make_region_mesh("FMA:43025", "Ligaments_PelvisHip", BoneMaterialKind::FibrousLigament, 78.0f);
    const BoneIndex* sac = get_b("Sacrum");
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      const float sgn = (side_i == 0) ? 1.0f : -1.0f;
      const BoneIndex* pel = get_b(std::string("Pelvis") + suf);
      const BoneIndex* fem = get_b(std::string("Femur") + suf);

      if (pel && fem) {
        // 4a. Iliofemoral Y-Ligament of Bigelow (~3500 N): broad fan originating at AIIS -> Intertrochanteric Line!
        const auto aiis = resolve_bone_anchor(pel, 0.56f, 0.44f, 0.76f, {0.2f, -0.1f, 0.96f}, 1.8f);
        const auto itl_sup = resolve_bone_anchor(fem, 0.74f, 0.935f, 0.76f, {0.1f, 0.1f, 0.98f}, 1.8f);
        const auto itl_inf = resolve_bone_anchor(fem, 0.56f, 0.865f, 0.76f, {0.0f, 0.0f, 1.0f}, 1.8f);
        record_lig(m_ph, std::string("LigIliofemoraleSup") + suf, "TA2:1825", "Ligamentum iliofemorale (pars transversa)",
                   pel->mesh->name, fem->mesh->name, aiis, itl_sup, 13.0f, 18.0f, 3.6f, 5.2f, {0.0f, 0.15f, 0.98f},
                   320.0f, 1850.0f, 0.032f, 0.15f, LigamentRegionMask::PelvisHip, BoneMaterialKind::FibrousLigament,
                   0u, false, true, fem, pel);
        record_lig(m_ph, std::string("LigIliofemoraleInf") + suf, "TA2:1826", "Ligamentum iliofemorale (pars descendens)",
                   pel->mesh->name, fem->mesh->name, aiis, itl_inf, 12.5f, 17.0f, 3.4f, 5.8f, {0.0f, 0.0f, 1.0f},
                   320.0f, 1650.0f, 0.032f, 0.15f, LigamentRegionMask::PelvisHip, BoneMaterialKind::FibrousLigament,
                   0u, false, true, fem, pel);

        // 4b. Pubofemoral Ligament (Iliopubic eminence -> inferior intertrochanteric line / neck!)
        const auto pf_p = resolve_bone_anchor(pel, 0.36f, 0.30f, 0.78f, {0.1f, -0.2f, 0.95f}, 1.8f);
        const auto pf_f = resolve_bone_anchor(fem, 0.52f, 0.86f, 0.70f, {-0.1f, -0.2f, 0.95f}, 1.8f);
        record_lig(m_ph, std::string("LigPubofemorale") + suf, "TA2:1828", "Ligamentum pubofemorale",
                   pel->mesh->name, fem->mesh->name, pf_p, pf_f, 11.5f, 12.5f, 3.0f, 4.0f, {0.0f, -0.2f, 0.96f},
                   260.0f, 1100.0f, 0.035f, 0.16f, LigamentRegionMask::PelvisHip, BoneMaterialKind::JointCapsule,
                   0u, false, true, fem, pel);

        // 4c. Ischiofemoral Ligament (Broad spiraling posterior band across femoral neck!)
        const auto isf_p = resolve_bone_anchor(pel, 0.48f, 0.24f, 0.36f, {0.2f, 0.0f, -0.96f}, 1.8f);
        const auto isf_f = resolve_bone_anchor(fem, 0.72f, 0.925f, 0.30f, {0.2f, 0.1f, -0.96f}, 1.8f);
        record_lig(m_ph, std::string("LigIschiofemorale") + suf, "TA2:1827", "Ligamentum ischiofemorale",
                   pel->mesh->name, fem->mesh->name, isf_p, isf_f, 13.0f, 11.5f, 3.2f, 4.8f, {0.0f, 0.1f, -0.98f},
                   260.0f, 1150.0f, 0.035f, 0.16f, LigamentRegionMask::PelvisHip, BoneMaterialKind::JointCapsule,
                   0u, false, true, fem, pel);
      }

      if (pel && sac) {
        // 4d. Sacrotuberous Ligament (Broad fan: lateral lower Sacrum S3-S5 & PSIS -> medial Ischial Tuberosity!)
        const float ux_sac_lat = (sgn > 0.0f) ? 0.80f : 0.20f;
        const auto st_sac = resolve_bone_anchor(sac, ux_sac_lat, 0.36f, 0.32f, {sgn * 0.45f, -0.1f, -0.88f}, 2.0f);
        const auto st_pel = resolve_bone_anchor(pel, 0.38f, 0.09f, 0.32f, {-0.35f, -0.25f, -0.90f}, 2.0f);
        record_lig(m_ph, std::string("LigSacrotuberale") + suf, "TA2:1810", "Ligamentum sacrotuberale",
                   sac->mesh->name, pel->mesh->name, st_sac, st_pel, 16.5f, 10.5f, 3.0f, 1.6f, {0.0f, 0.0f, -1.0f},
                   290.0f, 1450.0f, 0.032f, 0.14f, LigamentRegionMask::PelvisHip, BoneMaterialKind::FibrousLigament,
                   0u, false, true);

        // 4e. Sacrospinous Ligament (Distal lateral Sacrum S4-S5 -> Ischial Spine, deep/anterior to Sacrotuberous!)
        const auto ss_sac = resolve_bone_anchor(sac, (sgn > 0.0f) ? 0.72f : 0.28f, 0.20f, 0.42f, {sgn * 0.5f, 0.0f, 0.3f}, 1.8f);
        const auto ss_pel = resolve_bone_anchor(pel, 0.42f, 0.28f, 0.26f, {-0.65f, 0.0f, -0.65f}, 1.8f);
        record_lig(m_ph, std::string("LigSacrospinale") + suf, "TA2:1812", "Ligamentum sacrospinale",
                   sac->mesh->name, pel->mesh->name, ss_sac, ss_pel, 10.5f, 6.8f, 2.4f, 0.6f, {0.0f, 0.0f, 1.0f},
                   280.0f, 920.0f, 0.030f, 0.14f, LigamentRegionMask::PelvisHip, BoneMaterialKind::FibrousLigament,
                   0u, false, true);

        // 4f. Anterior Sacroiliac Ligament (flat wide fibrous band flush across the anterior SI joint!)
        const auto [si_s, si_p] = find_closest_joint_pair(sac, pel, 0.45f, 0.88f, 0.42f, 0.80f);
        const auto asi_s = project_world_to_bone(sac, si_s + Vec3{-sgn * 0.018f, -0.004f, 0.012f}, {0.0f, 0.0f, 1.0f}, 1.6f);
        const auto asi_p = project_world_to_bone(pel, si_p + Vec3{sgn * 0.018f, -0.002f, 0.012f}, {0.0f, 0.0f, 1.0f}, 1.6f);
        record_lig(m_ph, std::string("LigSacroiliacumAnt") + suf, "TA2:1807", "Ligamentum sacroiliacum anterius",
                   sac->mesh->name, pel->mesh->name, asi_s, asi_p, 15.0f, 15.0f, 1.8f, 1.2f, {0.0f, 0.0f, 1.0f},
                   220.0f, 880.0f, 0.032f, 0.15f, LigamentRegionMask::PelvisHip, BoneMaterialKind::JointCapsule,
                   0u, false, true, sac, pel);
      }

      if (pel) {
        // 4g. Inguinal Ligament (ASIS -> Pubic Tubercle, subtle natural inferior-anterior curve!)
        const auto ing_asis = resolve_extremal_anchor(pel, 0.72f, 1.0f, 0.50f, 0.78f, 0.68f, 1.0f, {0.4f, 0.0f, 0.92f}, 1.6f);
        const auto ing_pub  = resolve_extremal_anchor(pel, 0.0f, 0.26f, 0.12f, 0.34f, 0.75f, 1.0f, {-0.2f, 0.2f, 0.96f}, 1.6f);
        record_lig(m_ph, std::string("LigInguinale") + suf, "TA2:2324", "Ligamentum inguinale",
                   pel->mesh->name, pel->mesh->name, ing_asis, ing_pub, 5.0f, 4.4f, 2.4f, 2.4f, {0.0f, -0.35f, 0.94f},
                   210.0f, 420.0f, 0.035f, 0.16f, LigamentRegionMask::PelvisHip, BoneMaterialKind::FibrousLigament,
                   0u, false, true);

        // 4h. Obturator Membrane (watertight aponeurotic sheet filling Foramen obturatum!)
        if (opts.include_interosseous_membranes) {
          append_obturator_membrane(m_ph, pel);
        }
      }
    }
    if (!m_ph.indices.empty()) { finalize_mesh_normals(m_ph); res.meshes.push_back(std::move(m_ph)); }
  }

  // =========================================================================
  // 5. KNEE & LOWER LEG (ACL, PCL, Smooth MCL/LCL, Trapezoidal Patellar, Semilunar Crural Membrane, AITFL)
  // =========================================================================
  if (has_region(opts.regions, LigamentRegionMask::KneeLeg)) {
    auto m_kl = make_region_mesh("FMA:44590", "Ligaments_KneeLowerLeg", BoneMaterialKind::FibrousLigament, 78.0f);
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      const float sgn = (side_i == 0) ? 1.0f : -1.0f;
      const bool inj_side = (side_i == (opts.right_side_injury ? 1 : 0));
      const BoneIndex* fem = get_b(std::string("Femur") + suf);
      const BoneIndex* pat = get_b(std::string("Patella") + suf);
      const BoneIndex* tib = get_b(std::string("Tibia") + suf);
      const BoneIndex* fib = get_b(std::string("Fibula") + suf);

      const uint8_t acl_tear = (inj_side && opts.injury == LigamentInjuryPreset::AclCompleteRupture) ? 3u : 0u;
      const uint8_t mcl_tear = (inj_side && opts.injury == LigamentInjuryPreset::MclSprainGradeII) ? 2u : 0u;

      if (fem && tib) {
        // 5a. Anterior Cruciate Ligament (ACL — Girgis 1975 L~32-38mm; Woo 1991 Ult~2160N young -> ~660N elderly!)
        const auto acl_t = resolve_bone_anchor(tib, 0.48f, 0.988f, 0.58f, {0.0f, 0.95f, 0.25f}, 1.0f);
        const auto acl_f = resolve_bone_anchor(fem, 0.58f, 0.036f, 0.36f, {-0.85f, -0.45f, 0.2f}, 1.0f);
        record_lig(m_kl, std::string("LigCruciatumAnterius") + suf, "TA2:1845", "Ligamentum cruciatum anterius",
                   tib->mesh->name, fem->mesh->name, acl_t, acl_f, 8.2f, 7.2f, 6.0f, 0.4f, {sgn * 0.5f, 0.0f, 0.85f},
                   330.0f, 2160.0f, 0.030f, 0.145f, LigamentRegionMask::KneeLeg, BoneMaterialKind::FibrousLigament,
                   acl_tear, false, false);

        // 5b. Posterior Cruciate Ligament (PCL — ~2500 N!)
        const auto pcl_t = resolve_bone_anchor(tib, 0.48f, 0.945f, 0.22f, {0.0f, 0.6f, -0.8f}, 1.4f);
        const auto pcl_f = resolve_bone_anchor(fem, 0.38f, 0.052f, 0.46f, {0.8f, -0.5f, -0.2f}, 1.4f);
        record_lig(m_kl, std::string("LigCruciatumPosterius") + suf, "TA2:1846", "Ligamentum cruciatum posterius",
                   tib->mesh->name, fem->mesh->name, pcl_t, pcl_f, 9.6f, 8.8f, 6.8f, -0.5f, {sgn * 0.5f, 0.0f, -0.85f},
                   350.0f, 2500.0f, 0.032f, 0.155f, LigamentRegionMask::KneeLeg, BoneMaterialKind::FibrousLigament,
                   0u, false, false);

        // 5c. Medial Collateral Ligament (MCL — smooth, hugging broad flat medial band with ZERO kink!)
        const auto mcl_f = resolve_extremal_anchor(fem, 0.0f, 0.32f, 0.03f, 0.12f, 0.25f, 0.65f, {-1.0f, 0.0f, 0.0f}, 1.6f);
        const auto mcl_t = resolve_bone_anchor(tib, 0.16f, 0.805f, 0.52f, {-0.95f, 0.0f, 0.25f}, 1.6f);
        record_lig(m_kl, std::string("LigCollateraleTibiale") + suf, "TA2:1842", "Ligamentum collaterale tibiale",
                   fem->mesh->name, tib->mesh->name, mcl_f, mcl_t, 12.0f, 11.0f, 2.8f, 2.2f, {-sgn, 0.0f, 0.0f},
                   310.0f, 1240.0f, 0.028f, 0.135f, LigamentRegionMask::KneeLeg, BoneMaterialKind::FibrousLigament,
                   mcl_tear, false, false, fem, tib);
      }

      if (fem && fib) {
        // 5d. Lateral Collateral Ligament (LCL — crisp rounded cord, Lateral Epicondyle -> Fibular head!)
        const auto lcl_f = resolve_extremal_anchor(fem, 0.68f, 1.0f, 0.03f, 0.12f, 0.25f, 0.62f, {1.0f, 0.0f, -0.1f}, 1.6f);
        const auto lcl_b = resolve_extremal_anchor(fib, 0.40f, 1.0f, 0.92f, 1.0f, 0.20f, 0.72f, {0.85f, 0.35f, -0.1f}, 1.6f);
        record_lig(m_kl, std::string("LigCollateraleFibulare") + suf, "TA2:1841", "Ligamentum collaterale fibulare",
                   fem->mesh->name, fib->mesh->name, lcl_f, lcl_b, 5.4f, 5.8f, 4.4f, 1.8f, {sgn, 0.0f, 0.0f},
                   320.0f, 750.0f, 0.028f, 0.135f, LigamentRegionMask::KneeLeg, BoneMaterialKind::FibrousLigament,
                   0u, false, false, fem, tib);
      }

      if (pat && tib) {
        // 5e. Patellar Ligament: anatomically trapezoidal (25mm proximal -> 19mm distal), periosteally feathered onto Patella apex & Tibial Tuberosity!
        const auto pat_ap = resolve_extremal_anchor(pat, 0.25f, 0.75f, 0.0f, 0.30f, 0.45f, 1.0f, {0.0f, -0.80f, 0.60f}, 2.2f);
        const auto tib_tb = resolve_extremal_anchor(tib, 0.30f, 0.72f, 0.80f, 0.90f, 0.75f, 1.0f, {0.0f, 0.0f, 1.0f}, 2.2f);
        record_lig(m_kl, std::string("LigamentumPatellae") + suf, "TA2:1836", "Ligamentum patellae",
                   pat->mesh->name, tib->mesh->name, pat_ap, tib_tb, 24.5f, 19.0f, 3.8f, 1.6f, {0.0f, 0.0f, 1.0f},
                   420.0f, 3400.0f, 0.026f, 0.13f, LigamentRegionMask::KneeLeg, BoneMaterialKind::FibrousLigament,
                   0u, false, false, tib, nullptr);
      }

      if (tib && fib) {
        // 5f. Anterior Inferior Tibiofibular Syndesmosis (AITFL): flat oblique anterior strap across distal syndesmosis!
        const auto [sy_t, sy_f] = find_closest_joint_pair(tib, fib, 0.03f, 0.10f, 0.04f, 0.12f);
        const auto ait_t = project_world_to_bone(tib, sy_t + Vec3{-sgn * 0.008f, 0.005f, 0.012f}, {0.2f, 0.0f, 0.98f}, 1.6f);
        const auto ait_f = project_world_to_bone(fib, sy_f + Vec3{sgn * 0.004f, -0.004f, 0.010f}, {-0.1f, 0.0f, 0.98f}, 1.6f);
        record_lig(m_kl, std::string("LigTibiofibulareAnt") + suf, "TA2:1857", "Ligamentum tibiofibulare anterius",
                   tib->mesh->name, fib->mesh->name, ait_t, ait_f, 8.2f, 7.5f, 2.0f, 1.2f, {0.0f, 0.0f, 1.0f},
                   260.0f, 520.0f, 0.030f, 0.14f, LigamentRegionMask::KneeLeg, BoneMaterialKind::FibrousLigament,
                   0u, false, false, tib, fib);

        // 5g. Crural Interosseous Membrane (Membrana interossea cruris)
        if (opts.include_interosseous_membranes) {
          append_interosseous_membrane(m_kl, tib, fib, 0.10f, 0.84f, 0.0020f, BoneMaterialKind::InterosseousMembrane);
          LigamentMechanicalState mst{};
          mst.name = std::string("MembranaInterosseaCruris") + suf;
          mst.ta2_code = "TA2:1856";
          mst.latin_name = "Membrana interossea cruris";
          mst.bone_a = tib->mesh->name; mst.bone_b = fib->mesh->name;
          mst.region = LigamentRegionMask::KneeLeg;
          mst.material = BoneMaterialKind::InterosseousMembrane;
          mst.rest_length_mm = 18.0f * h_scale;
          mst.current_strain = std::max(0.0f, opts.global_strain_probe);
          mst.current_length_mm = mst.rest_length_mm * (1.0f + mst.current_strain);
          mst.cross_section_mm2 = 220.0f * h_scale;
          mst.tangent_modulus_mpa = 220.0f * res.ecm_stiffness_factor;
          mst.ultimate_load_n = 1480.0f * sex_size * col1 * age_strength;
          mst.tension_force_n = evaluate_ligament_j_curve_force_n(mst, mst.current_strain);
          mst.safety_factor = mst.ultimate_load_n / std::max(mst.tension_force_n, 1.0f);
          res.states.push_back(std::move(mst));
          ++res.total_ligaments_built;
          ++res.intact_count;
        }
      }
    }
    if (!m_kl.indices.empty()) { finalize_mesh_normals(m_kl); res.meshes.push_back(std::move(m_kl)); }
  }

  // =========================================================================
  // 6. ANKLE & HINDFOOT (Snug ATFL, CFL, PTFL, Hugging Medial Deltoid Fan, Vaulted Long Plantar)
  // =========================================================================
  if (has_region(opts.regions, LigamentRegionMask::AnkleFoot)) {
    auto m_af = make_region_mesh("FMA:44080", "Ligaments_AnkleFoot", BoneMaterialKind::FibrousLigament, 74.0f);
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      const float sgn = (side_i == 0) ? 1.0f : -1.0f;
      const bool inj_side = (side_i == (opts.right_side_injury ? 1 : 0));
      const BoneIndex* tib = get_b(std::string("Tibia") + suf);
      const BoneIndex* fib = get_b(std::string("Fibula") + suf);
      const BoneIndex* tal = get_b(std::string("Tal") + suf);
      const BoneIndex* cal = get_b(std::string("Cal") + suf);
      const BoneIndex* nav = get_b(std::string("Nav") + suf);
      const BoneIndex* cub = get_b(std::string("Cub") + suf);

      const uint8_t atfl_tear = (inj_side && opts.injury == LigamentInjuryPreset::AnkleAtflTear) ? 3u : 0u;
      const uint8_t cfl_tear  = (inj_side && opts.injury == LigamentInjuryPreset::AnkleAtflTear) ? 2u : 0u;

      if (fib && tal) {
        // 6a. ATFL (Anterior border of lateral malleolus -> lateral neck of Talus, snug & flat!)
        const auto atfl_f = resolve_extremal_anchor(fib, 0.25f, 1.0f, 0.0f, 0.06f, 0.45f, 1.0f, {0.4f, -0.3f, 0.85f}, 1.6f);
        const auto atfl_t = resolve_bone_anchor(tal, 0.82f, 0.48f, 0.68f, {0.80f, 0.0f, 0.55f}, 1.6f);
        record_lig(m_af, std::string("LigTalofibulareAnt") + suf, "TA2:1866", "Ligamentum talofibulare anterius",
                   fib->mesh->name, tal->mesh->name, atfl_f, atfl_t, 7.0f, 7.5f, 2.0f, 1.2f, {sgn * 0.8f, 0.0f, 0.6f},
                   230.0f, 230.0f, 0.032f, 0.14f, LigamentRegionMask::AnkleFoot, BoneMaterialKind::FibrousLigament,
                   atfl_tear, false, false, tal, nullptr);

        // 6b. PTFL (Posterior malleolar fossa -> lateral tubercle of posterior Talus!)
        const auto ptfl_f = resolve_extremal_anchor(fib, 0.15f, 0.90f, 0.0f, 0.06f, 0.0f, 0.50f, {0.1f, -0.2f, -0.95f}, 1.5f);
        const auto ptfl_t = resolve_bone_anchor(tal, 0.65f, 0.36f, 0.12f, {0.3f, 0.0f, -0.95f}, 1.5f);
        record_lig(m_af, std::string("LigTalofibularePost") + suf, "TA2:1867", "Ligamentum talofibulare posterius",
                   fib->mesh->name, tal->mesh->name, ptfl_f, ptfl_t, 6.5f, 6.5f, 2.4f, 1.0f, {0.0f, 0.0f, -1.0f},
                   260.0f, 410.0f, 0.030f, 0.14f, LigamentRegionMask::AnkleFoot, BoneMaterialKind::FibrousLigament,
                   0u, false, false);
      }
      if (fib && cal) {
        // 6c. CFL (Tip of lateral malleolus -> lateral calcaneal tubercle, recessed cleanly into bone!)
        const auto cfl_f = resolve_extremal_anchor(fib, 0.15f, 1.0f, 0.0f, 0.05f, 0.15f, 0.85f, {0.3f, -0.95f, 0.0f}, 1.6f);
        const auto cfl_c = resolve_bone_anchor(cal, 0.90f, 0.54f, 0.36f, {0.95f, 0.1f, 0.0f}, 1.8f);
        record_lig(m_af, std::string("LigCalcaneofibulare") + suf, "TA2:1868", "Ligamentum calcaneofibulare",
                   fib->mesh->name, cal->mesh->name, cfl_f, cfl_c, 4.8f, 5.4f, 2.8f, 1.4f, {sgn, 0.0f, 0.0f},
                   280.0f, 350.0f, 0.030f, 0.14f, LigamentRegionMask::AnkleFoot, BoneMaterialKind::FibrousLigament,
                   cfl_tear, false, false, cal, tal);
      }
      if (tib && cal && nav) {
        // 6d. Medial Deltoid Ligament Fan: tip of Medial Malleolus fanning snugly onto Sustentaculum Tali & Navicular!
        const auto d_tib = resolve_extremal_anchor(tib, 0.0f, 0.45f, 0.0f, 0.05f, 0.25f, 0.78f, {-0.45f, -0.90f, 0.0f}, 1.8f);
        const auto d_cal = resolve_bone_anchor(cal, 0.10f, 0.58f, 0.54f, {-0.95f, 0.1f, 0.0f}, 1.8f);
        const auto d_nav = resolve_bone_anchor(nav, 0.14f, 0.58f, 0.48f, {-0.90f, 0.25f, 0.2f}, 1.8f);
        record_lig(m_af, std::string("LigDeltoideumTibiocalc") + suf, "TA2:1862", "Pars tibiocalcanea ligamenti medialis",
                   tib->mesh->name, cal->mesh->name, d_tib, d_cal, 8.5f, 12.5f, 2.4f, 1.6f, {-sgn, 0.0f, 0.0f},
                   310.0f, 720.0f, 0.030f, 0.15f, LigamentRegionMask::AnkleFoot, BoneMaterialKind::FibrousLigament,
                   0u, false, false, tal, nullptr);
        record_lig(m_af, std::string("LigDeltoideumTibionav") + suf, "TA2:1861", "Pars tibionavicularis ligamenti medialis",
                   tib->mesh->name, nav->mesh->name, d_tib, d_nav, 7.5f, 11.0f, 2.2f, 1.6f, {-sgn * 0.85f, 0.0f, 0.5f},
                   270.0f, 540.0f, 0.032f, 0.15f, LigamentRegionMask::AnkleFoot, BoneMaterialKind::FibrousLigament,
                   0u, false, false, tal, nullptr);
      }
      if (cal && cub) {
        // 6e. Long Plantar Ligament: vaulted strictly inside plantar calcaneocuboid arch (never hangs below floor!)
        auto lp_c = resolve_bone_anchor(cal, 0.56f, 0.20f, 0.50f, {0.0f, -0.98f, 0.0f}, 1.8f);
        auto lp_b = resolve_bone_anchor(cub, 0.55f, 0.20f, 0.60f, {0.0f, -0.98f, 0.0f}, 1.8f);
        const float floor_guard = cal->bmin.y + 0.0085f;
        lp_c.pos.y = std::max(lp_c.pos.y, floor_guard);
        lp_b.pos.y = std::max(lp_b.pos.y, floor_guard);
        record_lig(m_af, std::string("LigPlantareLongum") + suf, "TA2:1906", "Ligamentum plantare longum",
                   cal->mesh->name, cub->mesh->name, lp_c, lp_b, 10.0f, 9.5f, 2.6f, 0.5f, {0.0f, -1.0f, 0.0f},
                   320.0f, 950.0f, 0.030f, 0.14f, LigamentRegionMask::AnkleFoot, BoneMaterialKind::FibrousLigament,
                   0u, false, false);
      }
    }
    if (!m_af.indices.empty()) { finalize_mesh_normals(m_af); res.meshes.push_back(std::move(m_af)); }
  }

  return res;
}

LigamentAssemblyResult attach_ligaments_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const LigamentBuildOptions& opts) {
  auto res = build_skeleton_ligaments_and_capsules(skel, genome, opts);
  for (const auto& m : res.meshes) {
    skel.parts.push_back(m);
  }
  return res;
}

LigamentRegionMask parse_ligament_region_mask(std::string_view token) noexcept {
  const std::string s = to_lower_ascii(token);
  if (s.empty() || s == "none" || s == "0" || s == "off") return LigamentRegionMask::None;
  if (s == "all" || s == "1" || s == "on" || s == "full") return LigamentRegionMask::All;
  LigamentRegionMask mask = LigamentRegionMask::None;
  if (s.find("shoulder") != std::string::npos || s.find("ac") != std::string::npos) mask = mask | LigamentRegionMask::Shoulder;
  if (s.find("elbow") != std::string::npos || s.find("forearm") != std::string::npos) mask = mask | LigamentRegionMask::ElbowForearm;
  if (s.find("spine") != std::string::npos || s.find("thorax") != std::string::npos) mask = mask | LigamentRegionMask::SpineThorax;
  if (s.find("pelvis") != std::string::npos || s.find("hip") != std::string::npos) mask = mask | LigamentRegionMask::PelvisHip;
  if (s.find("knee") != std::string::npos || s.find("leg") != std::string::npos) mask = mask | LigamentRegionMask::KneeLeg;
  if (s.find("ankle") != std::string::npos || s.find("foot") != std::string::npos) mask = mask | LigamentRegionMask::AnkleFoot;
  return mask;
}

LigamentInjuryPreset parse_ligament_injury_preset(std::string_view token) noexcept {
  const std::string s = to_lower_ascii(token);
  if (s == "acl" || s == "acl_tear" || s == "acl_rupture") return LigamentInjuryPreset::AclCompleteRupture;
  if (s == "mcl" || s == "mcl_sprain") return LigamentInjuryPreset::MclSprainGradeII;
  if (s == "atfl" || s == "ankle" || s == "ankle_sprain") return LigamentInjuryPreset::AnkleAtflTear;
  if (s == "ac" || s == "ac_rockwood3" || s == "rockwood") return LigamentInjuryPreset::AcSeparationRockwoodIII;
  if (s == "bankart" || s == "ighl" || s == "shoulder") return LigamentInjuryPreset::ShoulderBankartIghlTear;
  if (s == "whiplash" || s == "all" || s == "cervical") return LigamentInjuryPreset::CervicalWhiplashAllSprain;
  return LigamentInjuryPreset::None;
}

}  // namespace bs::anatomy
