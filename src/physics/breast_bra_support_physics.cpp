// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Coupled 2-Way Dynamic Breast Soft-Tissue & Elastic Bra Support, Putting-On/Unclasping
 * & Locomotion Bounce Physics Engine Implementation (`bs::physics`, C++20/C++23).
 */
#include "physics/breast_bra_support_physics.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/parallel_for.h"

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDefaultGravity = 9.81f;

struct Vec3 { float x = 0.0f, y = 0.0f, z = 0.0f; };

[[nodiscard]] inline Vec3 make_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
[[nodiscard]] inline std::array<float, 3> to_arr3(const Vec3& v) noexcept { return {v.x, v.y, v.z}; }
[[nodiscard]] inline Vec3 add3(const Vec3& a, const Vec3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] inline Vec3 sub3(const Vec3& a, const Vec3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] inline Vec3 scale3(const Vec3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] inline float dot3(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float len_sq3(const Vec3& a) noexcept { return dot3(a, a); }
[[nodiscard]] inline float len3(const Vec3& a) noexcept { return std::sqrt(std::max(0.0f, len_sq3(a))); }
[[nodiscard]] inline Vec3 norm3(const Vec3& a, const Vec3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1.0e-8f && std::isfinite(l)) ? scale3(a, 1.0f / l) : fb;
}
[[nodiscard]] inline bool is_finite3(const Vec3& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
[[nodiscard]] inline float clampf(float v, float lo, float hi) noexcept {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : lo;
}
[[nodiscard]] inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
[[nodiscard]] inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1.0e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
[[nodiscard]] inline float smootherstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1.0e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}
[[nodiscard]] inline float mexican_hat_c2(float d_m, float half_w_m) noexcept {
  const float u = std::fabs(d_m) / std::max(0.003f, half_w_m);
  if (u >= 3.2f) return 0.0f;
  const float env = 1.0f - smootherstep01(2.2f, 3.2f, u);
  const float rim_arg = (u - 1.80f) / 0.68f;
  return (-std::exp(-u * u * 1.35f) + 0.28f * std::exp(-rim_arg * rim_arg)) * env;
}
[[nodiscard]] inline Vec3 load_v3(const std::vector<float>& buf, size_t i) noexcept {
  return {buf[i * 3u], buf[i * 3u + 1u], buf[i * 3u + 2u]};
}
inline void store_v3(std::vector<float>& buf, size_t i, const Vec3& v) noexcept {
  buf[i * 3u] = v.x; buf[i * 3u + 1u] = v.y; buf[i * 3u + 2u] = v.z;
}

template <typename RangeFn>
void run_parallel_range(size_t begin, size_t end, size_t min_chunk, uint32_t tc, RangeFn&& fn) {
  if (end <= begin) return;
  if (tc == 1u) { fn(begin, end); return; }
  bs::parallel_for_range(begin, end, std::forward<RangeFn>(fn), std::max<size_t>(1u, min_chunk));
}

/// Solves `k * x * (1 + beta * (x / d_toe)^2) = rhs` for `x >= 0` (`rhs >= 0`) via Newton iteration.
[[nodiscard]] float solve_jcurve_positive(float k, float beta, float d_toe, float rhs) noexcept {
  if (rhs <= 1.0e-7f || k <= 1.0e-6f) return 0.0f;
  const float d = std::max(0.004f, d_toe);
  const float inv_d2 = 1.0f / (d * d);
  float x = std::min(rhs / k, 0.16f);
  for (int it = 0; it < 20; ++it) {
    const float x2 = x * x;
    const float f = k * x * (1.0f + beta * x2 * inv_d2) - rhs;
    const float df = k * (1.0f + 3.0f * beta * x2 * inv_d2);
    if (std::fabs(df) < 1.0e-8f) break;
    const float dx = f / df;
    x = std::max(0.0f, x - dx);
    if (std::fabs(dx) < 1.0e-7f) break;
  }
  return x;
}

// ============================================================================
// Deterministic Parallel Smooth Normal Recomputation (Bit-Exact 1T vs 8T)
// ============================================================================

void recompute_smooth_normals_parallel(anatomy::ProceduralBoneMesh& part, uint32_t tc) {
  const size_t nv = part.positions.size() / 3u;
  const size_t nt = part.indices.size() / 3u;
  if (nv < 3u || nt == 0u) return;

  std::vector<Vec3> face_n(nt);
  run_parallel_range(0u, nt, 256u, tc, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      const uint32_t ia = part.indices[t * 3u], ib = part.indices[t * 3u + 1u], ic = part.indices[t * 3u + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) { face_n[t] = {}; continue; }
      const Vec3 a = load_v3(part.positions, ia), bp = load_v3(part.positions, ib), c = load_v3(part.positions, ic);
      face_n[t] = (is_finite3(a) && is_finite3(bp) && is_finite3(c)) ? cross3(sub3(bp, a), sub3(c, a)) : Vec3{};
    }
  });

  std::vector<uint32_t> counts(nv, 0u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t ia = part.indices[t * 3u], ib = part.indices[t * 3u + 1u], ic = part.indices[t * 3u + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    ++counts[ia]; ++counts[ib]; ++counts[ic];
  }
  std::vector<uint32_t> offsets(nv + 1u, 0u);
  for (size_t i = 0u; i < nv; ++i) offsets[i + 1u] = offsets[i] + counts[i];
  std::vector<uint32_t> adj(offsets[nv], 0u);
  std::vector<uint32_t> cur = offsets;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t ia = part.indices[t * 3u], ib = part.indices[t * 3u + 1u], ic = part.indices[t * 3u + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const uint32_t tu = static_cast<uint32_t>(t);
    adj[cur[ia]++] = tu; adj[cur[ib]++] = tu; adj[cur[ic]++] = tu;
  }

  if (part.normals.size() != nv * 3u) part.normals.assign(nv * 3u, 0.0f);
  run_parallel_range(0u, nv, 256u, tc, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      Vec3 sum{};
      for (uint32_t k = offsets[i]; k < offsets[i + 1u]; ++k) sum = add3(sum, face_n[adj[k]]);
      const Vec3 prev = load_v3(part.normals, i);
      const Vec3 fb = is_finite3(prev) ? norm3(prev, {0.0f, 0.0f, 1.0f}) : Vec3{0.0f, 0.0f, 1.0f};
      store_v3(part.normals, i, norm3(sum, fb));
    }
  });
}

// ============================================================================
// Part Classification, Anatomical Anchors & C2 Diffeomorphic Deformation Field
// ============================================================================

enum class DeformPartRole : uint8_t { Ignore = 0u, BodySkin = 1u, BodySubcutaneous = 2u, BraOrSwimsuitGarment = 3u };

[[nodiscard]] bool starts_with(std::string_view s, std::string_view pfx) noexcept {
  return s.size() >= pfx.size() && s.substr(0u, pfx.size()) == pfx;
}

[[nodiscard]] std::string to_lower_ascii(std::string_view s) {
  std::string out(s.size(), '\0');
  for (size_t i = 0u; i < s.size(); ++i) out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
  return out;
}

[[nodiscard]] bool has_token_word(std::string_view s, std::string_view w) noexcept {
  for (size_t pos = s.find(w); pos != std::string_view::npos; pos = s.find(w, pos + 1u)) {
    const bool l_ok = (pos == 0u) || !std::isalpha(static_cast<unsigned char>(s[pos - 1u]));
    const size_t ep = pos + w.size();
    const bool r_ok = (ep >= s.size()) || !std::isalpha(static_cast<unsigned char>(s[ep]));
    if (l_ok && r_ok) return true;
  }
  return false;
}

[[nodiscard]] DeformPartRole classify_part(const anatomy::ProceduralBoneMesh& part) noexcept {
  const std::string_view n = part.name;
  if (starts_with(n, "Subcutaneous_Body_Envelope") || starts_with(n, "Skin_IntegumentTorso") ||
      n == "Skin_Torso" || starts_with(n, "Nipple_") || starts_with(n, "Areola_")) {
    return DeformPartRole::BodySkin;
  }
  if (starts_with(n, "Adipose_TorsoSubcutaneous") || starts_with(n, "Adipose_Mammary")) {
    return DeformPartRole::BodySubcutaneous;
  }
  if (part.material == anatomy::BoneMaterialKind::ModestyGarment) return DeformPartRole::BraOrSwimsuitGarment;
  const std::string lo = to_lower_ascii(n);
  if (has_token_word(lo, "bra") || lo.find("bralette") != std::string::npos ||
      lo.find("sportsbra") != std::string::npos || lo.find("underwire") != std::string::npos ||
      lo.find("swimsuit") != std::string::npos || lo.find("bikini") != std::string::npos ||
      lo.find("leotard") != std::string::npos || lo.find("modesty") != std::string::npos ||
      lo.find("lingerie") != std::string::npos || lo.find("bustier") != std::string::npos) {
    return DeformPartRole::BraOrSwimsuitGarment;
  }
  return DeformPartRole::Ignore;
}

struct TorsoBreastAnchors {
  bool valid = false;
  Vec3 apex[2]{};  // 0 = Left (+X), 1 = Right (-X)
  Vec3 base[2]{};
  float chest_base_z = 0.082f, imf_y = 1.188f, shoulder_y = 1.445f;
  float breast_rx[2]{0.068f, 0.068f}, breast_ry[2]{0.064f, 0.064f}, breast_proj[2]{0.056f, 0.056f};
};

[[nodiscard]] TorsoBreastAnchors detect_torso_breast_anchors(
    const anatomy::ProceduralSkeleton& skel,
    const BreastBraSupportSnapshot& snap,
    const BreastBraMeshDeformConfig& cfg) noexcept {
  TorsoBreastAnchors out{};
  const float hs = clampf(cfg.height_scale, 0.72f, 1.35f);
  out.breast_rx[0] = clampf(snap.left.radius_m * 1.05f, 0.045f, 0.130f);
  out.breast_rx[1] = clampf(snap.right.radius_m * 1.05f, 0.045f, 0.130f);
  out.breast_ry[0] = clampf(snap.left.radius_m * 0.96f, 0.042f, 0.125f);
  out.breast_ry[1] = clampf(snap.right.radius_m * 0.96f, 0.042f, 0.125f);
  out.breast_proj[0] = clampf(snap.left.projection_m, 0.025f, 0.115f);
  out.breast_proj[1] = clampf(snap.right.projection_m, 0.025f, 0.115f);

  if (cfg.use_explicit_anchors) {
    out.valid = true;
    out.apex[0] = make_v3(cfg.left_breast_apex_m);
    out.apex[1] = make_v3(cfg.right_breast_apex_m);
    out.chest_base_z = cfg.chest_base_z_m;
    out.imf_y = cfg.inframammary_y_m;
    out.shoulder_y = cfg.shoulder_crest_y_m;
    for (int si = 0; si < 2; ++si) out.base[si] = {out.apex[si].x, out.apex[si].y, out.chest_base_z};
    return out;
  }

  float env_ymin = 1.0e9f, env_ymax = -1.0e9f;
  bool found_body = false;
  for (const auto& pt : skel.parts) {
    const DeformPartRole role = classify_part(pt);
    if (role != DeformPartRole::BodySkin && role != DeformPartRole::BodySubcutaneous) continue;
    for (size_t i = 0u; i < pt.positions.size() / 3u; ++i) {
      const Vec3 p = load_v3(pt.positions, i);
      if (!is_finite3(p)) continue;
      env_ymin = std::min(env_ymin, p.y); env_ymax = std::max(env_ymax, p.y); found_body = true;
    }
  }
  if (!found_body) return out;

  const float y_span = std::max(0.05f, env_ymax - env_ymin);
  const float band_ylo = (y_span > 0.70f) ? (env_ymin + 0.56f * y_span) : (env_ymin + 0.18f * y_span);
  const float band_yhi = env_ymin + 0.82f * y_span;

  float best_z[2] = {-1.0e9f, -1.0e9f};
  bool has_side[2] = {false, false};
  float sternum_z_sum = 0.0f;
  size_t sternum_z_cnt = 0u;
  for (const auto& pt : skel.parts) {
    const DeformPartRole role = classify_part(pt);
    if (role != DeformPartRole::BodySkin && role != DeformPartRole::BodySubcutaneous) continue;
    for (size_t i = 0u; i < pt.positions.size() / 3u; ++i) {
      const Vec3 p = load_v3(pt.positions, i);
      if (!is_finite3(p) || p.y < band_ylo || p.y > band_yhi) continue;
      const float ax = std::fabs(p.x);
      if (ax < 0.022f && p.z > 0.0f) { sternum_z_sum += p.z; ++sternum_z_cnt; }
      if (ax < 0.025f || ax > 0.185f) continue;
      const int si = (p.x >= 0.0f) ? 0 : 1;
      if (p.z > best_z[si]) { best_z[si] = p.z; has_side[si] = true; }
    }
  }
  if (!has_side[0] && !has_side[1]) return out;

  Vec3 sum_apex[2]{};
  size_t cnt_apex[2] = {0u, 0u};
  for (const auto& pt : skel.parts) {
    const DeformPartRole role = classify_part(pt);
    if (role != DeformPartRole::BodySkin && role != DeformPartRole::BodySubcutaneous) continue;
    for (size_t i = 0u; i < pt.positions.size() / 3u; ++i) {
      const Vec3 p = load_v3(pt.positions, i);
      if (!is_finite3(p) || p.y < band_ylo || p.y > band_yhi) continue;
      const float ax = std::fabs(p.x);
      if (ax < 0.025f || ax > 0.185f) continue;
      const int si = (p.x >= 0.0f) ? 0 : 1;
      if (has_side[si] && p.z >= best_z[si] - 0.0045f) { sum_apex[si] = add3(sum_apex[si], p); ++cnt_apex[si]; }
    }
  }
  for (int si = 0; si < 2; ++si) {
    if (cnt_apex[si] > 0u) out.apex[si] = scale3(sum_apex[si], 1.0f / static_cast<float>(cnt_apex[si]));
  }
  if (cnt_apex[0] > 0u && cnt_apex[1] == 0u) out.apex[1] = {-out.apex[0].x, out.apex[0].y, out.apex[0].z};
  if (cnt_apex[1] > 0u && cnt_apex[0] == 0u) out.apex[0] = {-out.apex[1].x, out.apex[1].y, out.apex[1].z};

  const float mean_az = 0.5f * (out.apex[0].z + out.apex[1].z);
  const float mean_ay = 0.5f * (out.apex[0].y + out.apex[1].y);
  const float mean_proj = 0.5f * (out.breast_proj[0] + out.breast_proj[1]);
  const float mean_ry = 0.5f * (out.breast_ry[0] + out.breast_ry[1]);
  out.chest_base_z = (sternum_z_cnt > 0u) ? (sternum_z_sum / static_cast<float>(sternum_z_cnt)) : (mean_az - mean_proj);
  out.chest_base_z = clampf(out.chest_base_z, mean_az - 1.45f * mean_proj, mean_az - 0.35f * mean_proj);
  out.imf_y = mean_ay - 0.94f * mean_ry;
  out.shoulder_y = std::min(env_ymax - 0.015f, mean_ay + 0.185f * hs);
  for (int si = 0; si < 2; ++si) out.base[si] = {out.apex[si].x, out.apex[si].y, out.chest_base_z};
  out.valid = true;
  return out;
}

struct VertexDeformSample { Vec3 disp{}; float band_indent_mm = 0.0f, strap_indent_mm = 0.0f; };

[[nodiscard]] VertexDeformSample evaluate_breast_bra_field(
    const Vec3& p, const Vec3& n_out, const TorsoBreastAnchors& anc,
    const BreastBraSupportSnapshot& snap, bool bare_standing_rest, bool apply_indents, float height_scale) noexcept {
  VertexDeformSample out{};
  const size_t si = (p.x >= 0.0f) ? 0u : 1u;
  const float side_sign = (si == 0u) ? 1.0f : -1.0f;
  const BreastDynamicState& bs_st = (si == 0u) ? snap.left : snap.right;
  const Vec3 disp_vec = bare_standing_rest ? make_v3(bs_st.delta_from_bare_standing_m) : make_v3(bs_st.disp_m);

  const Vec3 base = anc.base[si];
  const float rx = anc.breast_rx[si], ry = anc.breast_ry[si], proj = anc.breast_proj[si];
  const float dx_rel = p.x - base.x, dy_rel = p.y - base.y, dz_rel = p.z - anc.chest_base_z;
  const float ux = dx_rel / std::max(0.030f, rx * 1.18f), uy = dy_rel / std::max(0.030f, ry * 1.24f);
  const float u_rad = std::hypot(ux, uy);

  const float w_rad = 1.0f - smootherstep01(0.05f, 1.48f, u_rad);
  const float w_ant = smootherstep01(-0.012f, std::max(0.014f, 0.35f * proj), dz_rel);
  const float w_mid = smootherstep01(0.004f, 0.026f, std::fabs(p.x));
  const float w_breast = w_rad * w_ant * w_mid;

  if (w_breast > 1.0e-5f) {
    Vec3 d = scale3(disp_vec, w_breast);
    const float dz_pos = std::max(0.0f, dz_rel);
    if (std::fabs(bs_st.pitch_rad) > 1.0e-5f) {
      const float cp = std::cos(bs_st.pitch_rad), sp = std::sin(bs_st.pitch_rad);
      d.y += ((cp - 1.0f) * dy_rel + sp * dz_pos) * w_breast * 0.65f;
      d.z += (-sp * dy_rel + (cp - 1.0f) * dz_pos) * w_breast * 0.65f;
    }
    const float roll = bs_st.roll_rad * side_sign;
    if (std::fabs(roll) > 1.0e-5f) {
      const float cr = std::cos(roll), sr = std::sin(roll);
      d.x += ((cr - 1.0f) * dx_rel + sr * dz_pos) * w_breast * 0.55f;
      d.z += (-sr * dx_rel + (cr - 1.0f) * dz_pos) * w_breast * 0.55f;
    }
    if (bs_st.lower_pole_rounding_01 > 1.0e-4f) {
      const float lo_q = smootherstep01(0.18f * ry, -0.78f * ry, dy_rel);
      const float rnd = bs_st.lower_pole_rounding_01 * std::exp(-u_rad * u_rad * 1.15f) * lo_q * w_ant * w_mid;
      d.y += 0.0045f * rnd;
      d.z += 0.0038f * rnd;
    }
    if (bs_st.medial_shift_from_bare_m > 1.0e-4f) {
      const float outer = smootherstep01(-0.15f * rx, 0.95f * rx, side_sign * dx_rel);
      d.x += (-side_sign) * clampf(bs_st.medial_shift_from_bare_m * 0.28f, 0.0f, 0.006f) * outer * w_breast;
    }
    if (bs_st.compression_ap_m > 1.0e-4f) {
      const float comp = bs_st.compression_ap_m;
      const float apex_c = std::exp(-u_rad * u_rad * 1.65f) * smootherstep01(0.0f, 0.55f * proj, dz_rel);
      const float up_f = std::exp(-std::pow((dy_rel - 0.62f * ry) / (0.42f * ry), 2.0f)) *
                         std::exp(-ux * ux * 1.25f) * w_ant;
      const float extra_flat = std::max(0.0f, comp - std::max(0.0f, -disp_vec.z) * 0.65f);
      d.z += (-extra_flat * apex_c + 0.20f * comp * up_f) * w_mid;
      d.y += (0.14f * comp * up_f) * w_mid;
    }
    if (std::fabs(p.x) > 0.002f && ((p.x + d.x) * p.x) < 0.0f) d.x = (side_sign * 0.002f) - p.x;
    const float dl = len3(d);
    if (dl > 0.095f) d = scale3(d, 0.095f / dl);
    out.disp = add3(out.disp, d);
  }

  if (apply_indents) {
    const float hs = clampf(height_scale, 0.72f, 1.35f);
    if (snap.forces.rib_band_indent_mm > 0.01f && std::fabs(p.y - anc.imf_y) < 0.055f * hs) {
      const float prof = mexican_hat_c2(p.y - anc.imf_y, 0.014f * hs);
      const float stern = (p.z > anc.chest_base_z - 0.01f)
                              ? (0.45f + 0.55f * smootherstep01(0.012f, 0.042f, std::fabs(p.x)))
                              : 1.0f;
      const float dn = prof * (snap.forces.rib_band_indent_mm * 1.0e-3f) * stern;
      out.disp = add3(out.disp, scale3(n_out, dn));
      if (prof < 0.0f) out.band_indent_mm = std::max(out.band_indent_mm, std::fabs(dn) * 1000.0f);
    }
    const float st_mm = (si == 0u) ? snap.forces.left_shoulder_strap_indent_mm : snap.forces.right_shoulder_strap_indent_mm;
    if (st_mm > 0.01f && std::fabs(p.y - anc.shoulder_y) < 0.080f * hs) {
      const float dx_st = p.x - side_sign * (std::fabs(base.x) + 0.008f * hs);
      const float sh_w = std::exp(-std::pow((p.y - anc.shoulder_y) / (0.042f * hs), 2.0f)) *
                         smootherstep01(0.15f, 0.55f, n_out.y);
      if (std::fabs(dx_st) < 0.045f * hs && sh_w > 1.0e-4f) {
        const float prof = mexican_hat_c2(dx_st, 0.0095f * hs);
        const float dn = prof * (st_mm * 1.0e-3f) * sh_w;
        out.disp = add3(out.disp, scale3(n_out, dn));
        if (prof < 0.0f) out.strap_indent_mm = std::max(out.strap_indent_mm, std::fabs(dn) * 1000.0f);
      }
    }
  }
  return out;
}

// ============================================================================
// Exact Closest-Point-on-Triangle & Deterministic Read-Only Spatial Hash Grid
// ============================================================================

struct ClosestTriResult { Vec3 pt{}; Vec3 bary{1.0f, 0.0f, 0.0f}; float d2 = std::numeric_limits<float>::max(); };

[[nodiscard]] ClosestTriResult closest_point_on_triangle(
    const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) noexcept {
  const Vec3 ab = sub3(b, a), ac = sub3(c, a), ap = sub3(p, a);
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return {a, {1.0f, 0.0f, 0.0f}, len_sq3(sub3(p, a))};

  const Vec3 bp = sub3(p, b);
  const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return {b, {0.0f, 1.0f, 0.0f}, len_sq3(sub3(p, b))};

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1.0e-12f, d1 - d3);
    const Vec3 q = add3(a, scale3(ab, v));
    return {q, {1.0f - v, v, 0.0f}, len_sq3(sub3(p, q))};
  }
  const Vec3 cp = sub3(p, c);
  const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return {c, {0.0f, 0.0f, 1.0f}, len_sq3(sub3(p, c))};

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1.0e-12f, d2 - d6);
    const Vec3 q = add3(a, scale3(ac, w));
    return {q, {1.0f - w, 0.0f, w}, len_sq3(sub3(p, q))};
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1.0e-12f, (d4 - d3) + (d5 - d6));
    const Vec3 q = add3(b, scale3(sub3(c, b), w));
    return {q, {0.0f, 1.0f - w, w}, len_sq3(sub3(p, q))};
  }
  const float denom = 1.0f / std::max(1.0e-12f, va + vb + vc);
  const float v = vb * denom, w = vc * denom;
  const Vec3 q = add3(a, add3(scale3(ab, v), scale3(ac, w)));
  return {q, {1.0f - v - w, v, w}, len_sq3(sub3(p, q))};
}

struct BodyTriRef { Vec3 a{}, b{}, c{}, na{}, nb{}, nc{}, fn{}; };

struct BodySurfaceHashGrid {
  static constexpr float kCell = 0.022f;
  std::vector<BodyTriRef> tris;
  std::unordered_map<int64_t, std::vector<uint32_t>> cells;

  [[nodiscard]] static int64_t pack_key(int ix, int iy, int iz) noexcept {
    const uint64_t ux = static_cast<uint64_t>(static_cast<int64_t>(ix) + 0x100000LL) & 0x1FFFFFULL;
    const uint64_t uy = static_cast<uint64_t>(static_cast<int64_t>(iy) + 0x100000LL) & 0x1FFFFFULL;
    const uint64_t uz = static_cast<uint64_t>(static_cast<int64_t>(iz) + 0x100000LL) & 0x1FFFFFULL;
    return static_cast<int64_t>((ux << 42u) | (uy << 21u) | uz);
  }
  [[nodiscard]] static int cell_coord(float v) noexcept { return static_cast<int>(std::floor(v / kCell)); }

  void build(const anatomy::ProceduralSkeleton& skel) {
    tris.clear(); cells.clear();
    bool has_skin = false;
    for (const auto& pt : skel.parts) {
      if (classify_part(pt) == DeformPartRole::BodySkin && pt.indices.size() >= 3u) { has_skin = true; break; }
    }
    for (const auto& pt : skel.parts) {
      const DeformPartRole role = classify_part(pt);
      if (has_skin ? (role != DeformPartRole::BodySkin) : (role != DeformPartRole::BodySubcutaneous)) continue;
      const size_t nv = pt.positions.size() / 3u, nt = pt.indices.size() / 3u;
      const bool has_n = (pt.normals.size() == nv * 3u);
      for (size_t t = 0u; t < nt; ++t) {
        const uint32_t ia = pt.indices[t * 3u], ib = pt.indices[t * 3u + 1u], ic = pt.indices[t * 3u + 2u];
        if (ia >= nv || ib >= nv || ic >= nv) continue;
        const Vec3 a = load_v3(pt.positions, ia), b = load_v3(pt.positions, ib), c = load_v3(pt.positions, ic);
        if (!is_finite3(a) || !is_finite3(b) || !is_finite3(c)) continue;
        const Vec3 fn = norm3(cross3(sub3(b, a), sub3(c, a)), {0.0f, 0.0f, 1.0f});
        const uint32_t tid = static_cast<uint32_t>(tris.size());
        tris.push_back({a, b, c,
                        has_n ? norm3(load_v3(pt.normals, ia), fn) : fn,
                        has_n ? norm3(load_v3(pt.normals, ib), fn) : fn,
                        has_n ? norm3(load_v3(pt.normals, ic), fn) : fn, fn});
        const float pad = 0.004f;
        const int ix0 = cell_coord(std::min({a.x, b.x, c.x}) - pad), ix1 = cell_coord(std::max({a.x, b.x, c.x}) + pad);
        const int iy0 = cell_coord(std::min({a.y, b.y, c.y}) - pad), iy1 = cell_coord(std::max({a.y, b.y, c.y}) + pad);
        const int iz0 = cell_coord(std::min({a.z, b.z, c.z}) - pad), iz1 = cell_coord(std::max({a.z, b.z, c.z}) + pad);
        for (int ix = ix0; ix <= ix1; ++ix)
          for (int iy = iy0; iy <= iy1; ++iy)
            for (int iz = iz0; iz <= iz1; ++iz) cells[pack_key(ix, iy, iz)].push_back(tid);
      }
    }
  }

  bool query_closest(const Vec3& q, float max_d, Vec3& out_c, Vec3& out_n, float& out_s) const noexcept {
    if (tris.empty()) return false;
    const int cx = cell_coord(q.x), cy = cell_coord(q.y), cz = cell_coord(q.z);
    const int r = std::max(1, static_cast<int>(std::ceil(max_d / kCell)));
    float best_d2 = max_d * max_d;
    bool found = false;
    Vec3 best_pt{}, best_n{0.0f, 0.0f, 1.0f};
    uint32_t best_tid = std::numeric_limits<uint32_t>::max();

    for (int dx = -r; dx <= r; ++dx) {
      for (int dy = -r; dy <= r; ++dy) {
        for (int dz = -r; dz <= r; ++dz) {
          const auto it = cells.find(pack_key(cx + dx, cy + dy, cz + dz));
          if (it == cells.end()) continue;
          for (uint32_t tid : it->second) {
            const BodyTriRef& tr = tris[tid];
            const ClosestTriResult res = closest_point_on_triangle(q, tr.a, tr.b, tr.c);
            if (res.d2 < best_d2 - 1.0e-12f || (std::fabs(res.d2 - best_d2) <= 1.0e-12f && tid < best_tid)) {
              best_d2 = res.d2; best_pt = res.pt; best_tid = tid; found = true;
              best_n = norm3(add3(scale3(tr.na, res.bary.x), add3(scale3(tr.nb, res.bary.y), scale3(tr.nc, res.bary.z))), tr.fn);
            }
          }
        }
      }
    }
    if (!found) return false;
    out_c = best_pt; out_n = best_n; out_s = dot3(sub3(q, best_pt), best_n);
    return true;
  }
};

}  // namespace

// ============================================================================
// 1. Enum Name Helpers & Specification Builders
// ============================================================================

const char* bra_support_preset_name(BraSupportPreset preset) noexcept {
  switch (preset) {
    case BraSupportPreset::BareUnsupported:       return "BareUnsupported";
    case BraSupportPreset::SoftBralette:          return "SoftBralette";
    case BraSupportPreset::EverydayUnderwireBra:  return "EverydayUnderwireBra";
    case BraSupportPreset::CompressionSportsBra:  return "CompressionSportsBra";
    case BraSupportPreset::WhiteOnePieceSwimsuit: return "WhiteOnePieceSwimsuit";
    case BraSupportPreset::BikiniTriangleTop:     return "BikiniTriangleTop";
  }
  return "Unknown";
}

const char* bra_wear_stage_name(BraWearStage stage) noexcept {
  switch (stage) {
    case BraWearStage::Bare:                     return "Bare";
    case BraWearStage::WrappingBand:             return "WrappingBand";
    case BraWearStage::SlidingStrapsAndScooping: return "SlidingStrapsAndScooping";
    case BraWearStage::FullySupported:           return "FullySupported";
    case BraWearStage::UnclaspingAndReleasing:   return "UnclaspingAndReleasing";
  }
  return "Unknown";
}

BilateralBreastSpec make_bilateral_breast_spec_from_genome(
    const BodyGenome& genome, float cup_volume_ml_override, float lr_asymmetry_ratio) noexcept {
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float bf = clampf(static_cast<float>(genome.metabolic.body_fat_fraction), 0.08f, 0.50f);
  const float vs = clampf(static_cast<float>(genome.phenotype.breast_volume_scale), 0.45f, 2.00f);
  const float base_ml = (cup_volume_ml_override > 0.0f)
                            ? clampf(cup_volume_ml_override, 190.0f, 1700.0f)
                            : clampf((310.0f + 420.0f * (bf - 0.14f)) * vs, 190.0f, 1700.0f);
  const float asym = clampf(lr_asymmetry_ratio, -0.25f, 0.25f);

  BreastTissueSpec base{};
  base.density_kg_m3 = 940.0f;
  base.age_years = age;
  base.elastin_factor = clampf(static_cast<float>(genome.ecm.elastin_factor), 0.35f, 1.50f);
  base.collagen_factor = clampf(static_cast<float>(genome.ecm.collagen_I_factor), 0.35f, 1.50f);
  base.parity_count = clampf(static_cast<float>(genome.physiology.parity_count), 0.0f, 8.0f);
  base.ptosis_bias = clampf(static_cast<float>(genome.phenotype.breast_ptosis_bias), -0.50f, 1.50f);
  base.upper_pole_bias = clampf(static_cast<float>(genome.phenotype.breast_upper_pole_bias), -1.0f, 1.0f);
  base.body_fat_fraction = bf;
  base.is_female_anatomy = (genome.sex == BiologicalSex::Female);

  BilateralBreastSpec out{base, base};
  out.left.cup_volume_ml = clampf(base_ml * (1.0f + asym), 190.0f, 1700.0f);
  out.right.cup_volume_ml = clampf(base_ml * (1.0f - asym), 190.0f, 1700.0f);
  return out;
}

BraMechanicsSpec make_bra_mechanics_spec(BraSupportPreset preset) noexcept {
  BraMechanicsSpec s{};
  s.preset = preset;
  switch (preset) {
    case BraSupportPreset::BareUnsupported:
      return s;
    case BraSupportPreset::BikiniTriangleTop:
      s.vertical_stiffness_n_m = 74.0f;  s.vertical_damping_n_s_m = 3.2f;
      s.upper_rebound_stiffness_n_m = 64.0f; s.upper_rebound_damping_n_s_m = 2.8f;
      s.lateral_stiffness_n_m = 68.0f;   s.lateral_damping_n_s_m = 3.4f;
      s.ap_stiffness_n_m = 82.0f;        s.ap_damping_n_s_m = 3.6f;
      s.underband_load_share_01 = 0.50f; s.strap_load_share_01 = 0.50f;
      s.target_lift_y_m = 0.0020f;       s.target_medial_shift_m = 0.0030f;
      s.target_ap_compression_frac = 0.045f; s.lower_pole_rounding_01 = 0.28f;
      s.posture_constraint_gain = 0.22f; s.underband_preload_n = 1.85f;
      s.underband_width_m = 0.014f;      s.strap_width_m = 0.008f; s.strap_preload_n = 0.14f;
      s.band_indent_gain = 0.95f;        s.strap_indent_gain = 0.90f;
      return s;
    case BraSupportPreset::SoftBralette:
      // Fitted European cotton-elastane soft bralette: sleek 20.5 mm micro-ribbed elastic underband (68% cradle share)
      // + slender 9.2 mm adjustable shoulder straps (32% share), delivering >= 55% running-bounce reduction & gentle uplift.
      s.vertical_stiffness_n_m = 165.0f; s.vertical_damping_n_s_m = 7.6f;
      s.upper_rebound_stiffness_n_m = 156.0f; s.upper_rebound_damping_n_s_m = 7.0f;
      s.lateral_stiffness_n_m = 158.0f;  s.lateral_damping_n_s_m = 7.4f;
      s.ap_stiffness_n_m = 172.0f;       s.ap_damping_n_s_m = 7.6f;
      s.underband_load_share_01 = 0.68f; s.strap_load_share_01 = 0.32f;
      s.target_lift_y_m = -0.0008f;      s.target_medial_shift_m = 0.0040f;
      s.target_ap_compression_frac = 0.048f; s.lower_pole_rounding_01 = 0.46f;
      s.posture_constraint_gain = 0.36f; s.underband_preload_n = 2.25f;
      s.underband_width_m = 0.0205f;     s.strap_width_m = 0.0092f; s.strap_preload_n = 0.12f;
      s.band_indent_gain = 1.04f;        s.strap_indent_gain = 0.72f;
      return s;
    case BraSupportPreset::WhiteOnePieceSwimsuit:
      s.vertical_stiffness_n_m = 236.0f; s.vertical_damping_n_s_m = 9.4f;
      s.upper_rebound_stiffness_n_m = 222.0f; s.upper_rebound_damping_n_s_m = 8.8f;
      s.lateral_stiffness_n_m = 265.0f;  s.lateral_damping_n_s_m = 10.0f;
      s.ap_stiffness_n_m = 315.0f;       s.ap_damping_n_s_m = 10.6f;
      s.underband_load_share_01 = 0.62f; s.strap_load_share_01 = 0.38f;
      s.target_lift_y_m = 0.0004f;       s.target_medial_shift_m = 0.0048f;
      s.target_ap_compression_frac = 0.115f; s.lower_pole_rounding_01 = 0.48f;
      s.posture_constraint_gain = 0.56f; s.underband_preload_n = 2.65f;
      s.underband_width_m = 0.032f;      s.strap_width_m = 0.018f; s.strap_preload_n = 0.22f;
      s.band_indent_gain = 1.20f;        s.strap_indent_gain = 1.10f;
      return s;
    case BraSupportPreset::EverydayUnderwireBra:
      // 80% underband/underwire cradle vs 20% elastic shoulder strap vertical load split.
      s.vertical_stiffness_n_m = 320.0f; s.vertical_damping_n_s_m = 12.6f;
      s.upper_rebound_stiffness_n_m = 292.0f; s.upper_rebound_damping_n_s_m = 11.4f;
      s.lateral_stiffness_n_m = 326.0f;  s.lateral_damping_n_s_m = 11.8f;
      s.ap_stiffness_n_m = 315.0f;       s.ap_damping_n_s_m = 11.4f;
      s.underband_load_share_01 = 0.80f; s.strap_load_share_01 = 0.20f;
      s.target_lift_y_m = 0.0056f;       s.target_medial_shift_m = 0.0068f;
      s.target_ap_compression_frac = 0.015f; s.lower_pole_rounding_01 = 0.86f;
      s.posture_constraint_gain = 0.65f; s.underband_preload_n = 2.60f;
      s.underband_width_m = 0.028f;      s.strap_width_m = 0.015f; s.strap_preload_n = 0.14f;
      s.band_indent_gain = 1.40f;        s.strap_indent_gain = 1.05f;
      s.has_underwire = true;
      return s;
    case BraSupportPreset::CompressionSportsBra:
      // High-modulus 4-way elastane compression + wide underband (~82% bounce reduction, 12..25% AP flattening).
      s.vertical_stiffness_n_m = 640.0f; s.vertical_damping_n_s_m = 18.8f;
      s.upper_rebound_stiffness_n_m = 685.0f; s.upper_rebound_damping_n_s_m = 18.5f;
      s.lateral_stiffness_n_m = 740.0f;  s.lateral_damping_n_s_m = 19.5f;
      s.ap_stiffness_n_m = 800.0f;       s.ap_damping_n_s_m = 20.5f;
      s.underband_load_share_01 = 0.76f; s.strap_load_share_01 = 0.24f;
      s.target_lift_y_m = -0.0052f;      s.target_medial_shift_m = 0.0042f;
      s.target_ap_compression_frac = 0.220f; s.lower_pole_rounding_01 = 0.35f;
      s.posture_constraint_gain = 0.96f; s.underband_preload_n = 4.50f;
      s.underband_width_m = 0.040f;      s.strap_width_m = 0.028f; s.strap_preload_n = 0.26f;
      s.band_indent_gain = 1.50f;        s.strap_indent_gain = 1.15f;
      return s;
  }
  return s;
}

// ============================================================================
// 2. BreastBraSupportSolver Implementation
// ============================================================================

BreastBraSupportSolver::BreastBraSupportSolver(
    const BilateralBreastSpec& tissue_spec, const BreastBraSolverConfig& config)
    : tissue_spec_(tissue_spec), config_(config), bra_spec_(make_bra_mechanics_spec(BraSupportPreset::BareUnsupported)) {
  configure_tissue(tissue_spec_, true);
}

BreastBraSupportSolver::BreastBraSupportSolver(
    const BodyGenome& genome, const BreastBraSolverConfig& config, float cup_volume_ml_override)
    : config_(config), bra_spec_(make_bra_mechanics_spec(BraSupportPreset::BareUnsupported)) {
  configure_from_genome(genome, cup_volume_ml_override, true);
}

void BreastBraSupportSolver::rebuild_resolved_params() noexcept {
  for (size_t si = 0u; si < 2u; ++si) {
    const BreastTissueSpec& sp = (si == 0u) ? tissue_spec_.left : tissue_spec_.right;
    ResolvedBreastParams p{};
    const float age_c = clampf(sp.age_years, 18.0f, 95.0f);
    const float density = clampf(sp.density_kg_m3, 850.0f, 1080.0f);
    const float vol_ml = clampf(sp.cup_volume_ml, 190.0f, 1700.0f);

    p.active = sp.is_female_anatomy;
    p.mass_kg = p.active ? clampf(vol_ml * 1.0e-6f * density, 0.18f, 1.60f) : 0.18f;
    p.vol_scale = std::cbrt(vol_ml / 360.0f);
    p.radius_m = 0.068f * p.vol_scale;
    p.projection_m = 0.056f * p.vol_scale;
    p.pendulum_arm_m = 0.042f * p.vol_scale;
    const float rc = 0.72f * p.radius_m;
    p.contact_area_m2 = kPi * rc * rc;

    const float s_age = smoothstep01(20.0f, 82.0f, age_c);
    const float l_age = clamp01((age_c - 20.0f) / 70.0f);
    const float elastin = clampf(sp.elastin_factor, 0.35f, 1.50f);
    const float collagen = clampf(sp.collagen_factor, 0.35f, 1.50f);
    p.laxity_01 = clamp01(
        0.62f * s_age + 0.38f * l_age + 0.055f * std::min(clampf(sp.parity_count, 0.0f, 8.0f), 6.0f) +
        0.22f * clampf(sp.ptosis_bias, -0.50f, 1.50f) - 0.18f * (elastin - 1.0f) - 0.12f * (collagen - 1.0f));

    p.mass_scale = std::pow(p.mass_kg / 0.34f, 0.78f);
    const float coll_gain = 0.65f + 0.35f * collagen;
    p.ky_down = 86.0f * (1.0f - 0.70f * p.laxity_01) * p.mass_scale * coll_gain;
    p.ky_up = (1.25f * p.ky_down) + 16.0f * p.mass_scale;
    p.dy_toe = (0.032f + 0.040f * p.laxity_01) * p.vol_scale;
    p.dy_up_toe = 0.028f * p.vol_scale;
    p.kx = 74.0f * (1.0f - 0.56f * p.laxity_01) * p.mass_scale * coll_gain;
    p.dx_toe = (0.028f + 0.020f * p.laxity_01) * p.vol_scale;
    p.kz_ant = 68.0f * (1.0f - 0.58f * p.laxity_01) * p.mass_scale * coll_gain;
    p.kz_post = 92.0f * (1.0f - 0.35f * p.laxity_01) * p.mass_scale;
    p.dz_toe = (0.040f + 0.030f * p.laxity_01) * p.vol_scale;
    p.dz_post_toe = 0.024f * p.vol_scale;

    const float zeta_y = 0.34f + 0.05f * p.laxity_01;
    p.cy_tissue = 2.0f * zeta_y * std::sqrt(std::max(28.0f, p.ky_down * 1.95f) * p.mass_kg);
    p.cx_tissue = 2.0f * (zeta_y + 0.05f) * std::sqrt(std::max(24.0f, p.kx * 1.4f) * p.mass_kg);
    p.cz_tissue = 2.0f * (zeta_y + 0.04f) * std::sqrt(std::max(26.0f, p.kz_ant * 1.5f) * p.mass_kg);
    p.skin_rebound_tau_s = clampf(18.0f + 88.0f * p.laxity_01, 15.0f, 120.0f);
    p.tissue_softness = clampf(0.75f + 1.15f * (clampf(sp.body_fat_fraction, 0.08f, 0.50f) - 0.14f) +
                               0.22f * p.laxity_01, 0.65f, 1.40f);
    params_[si] = p;
  }
}

std::array<float, 3> BreastBraSupportSolver::compute_bare_standing_equilibrium(size_t si) const noexcept {
  const ResolvedBreastParams& p = params_[si];
  if (!p.active) return {0.0f, 0.0f, 0.0f};
  const float side_sign = (si == 0u) ? 1.0f : -1.0f;
  const float mg = p.mass_kg * kDefaultGravity;
  return {
      side_sign * solve_jcurve_positive(p.kx, 0.85f, p.dx_toe, 0.14f * mg),
      -solve_jcurve_positive(p.ky_down, 0.68f, p.dy_toe, mg),
      solve_jcurve_positive(p.kz_ant, 0.44f, p.dz_toe, 0.06f * (0.4f + 0.6f * p.laxity_01) * mg),
  };
}

void BreastBraSupportSolver::configure_tissue(
    const BilateralBreastSpec& tissue_spec, bool reset_to_bare_standing) noexcept {
  tissue_spec_ = tissue_spec;
  tissue_spec_.left.age_years = clampf(tissue_spec_.left.age_years, 18.0f, 95.0f);
  tissue_spec_.right.age_years = clampf(tissue_spec_.right.age_years, 18.0f, 95.0f);
  rebuild_resolved_params();

  for (size_t si = 0u; si < 2u; ++si) {
    BreastDynamicState& st = side_state_[si];
    st.side = (si == 0u) ? BreastSide::Left : BreastSide::Right;
    st.mass_kg = params_[si].mass_kg;
    st.radius_m = params_[si].radius_m;
    st.projection_m = params_[si].projection_m;
    st.age_laxity_01 = params_[si].laxity_01;
    st.bare_standing_eq_m = compute_bare_standing_equilibrium(si);
    if (reset_to_bare_standing) {
      st.disp_m = st.bare_standing_eq_m;
      st.vel_m_s = {0.0f, 0.0f, 0.0f};
      st.accel_m_s2 = {0.0f, 0.0f, 0.0f};
      const float arm = std::max(0.03f, params_[si].pendulum_arm_m);
      const float sgn = (si == 0u) ? 1.0f : -1.0f;
      st.pitch_rad = clampf((st.disp_m[1] / arm) * 0.28f, -0.45f, 0.45f);
      st.roll_rad = clampf(((sgn * st.disp_m[0]) / arm) * 0.25f, -0.40f, 0.45f);
      st.pitch_vel_rad_s = 0.0f; st.roll_vel_rad_s = 0.0f;
      st.compression_ap_m = 0.0f; st.compression_ap_fraction_01 = 0.0f; st.lower_pole_rounding_01 = 0.0f;
    }
  }
  const TorsoMotionInput rest{};
  const std::array<float, 3> g_unit{0.0f, -1.0f, 0.0f};
  refresh_derived_outputs(
      evaluate_side_forces(0u, side_state_[0].disp_m, side_state_[0].vel_m_s, rest, g_unit),
      evaluate_side_forces(1u, side_state_[1].disp_m, side_state_[1].vel_m_s, rest, g_unit));
}

void BreastBraSupportSolver::configure_from_genome(
    const BodyGenome& genome, float cup_volume_ml_override, bool reset_to_bare_standing) noexcept {
  configure_tissue(make_bilateral_breast_spec_from_genome(genome, cup_volume_ml_override, 0.0f), reset_to_bare_standing);
}

void BreastBraSupportSolver::set_bra_preset(BraSupportPreset preset, bool wear_immediately) noexcept {
  set_bra_mechanics_override(make_bra_mechanics_spec(preset), wear_immediately);
}

void BreastBraSupportSolver::set_bra_mechanics_override(
    const BraMechanicsSpec& spec, bool wear_immediately) noexcept {
  bra_spec_ = spec;
  if (bra_spec_.preset == BraSupportPreset::BareUnsupported) {
    wear_stage_ = BraWearStage::Bare; wear_progress_01_ = 0.0f;
    attachment_.band_clasped_01 = 0.0f; attachment_.cup_enclosure_01 = 0.0f;
    attachment_.left_strap_on_01 = 0.0f; attachment_.right_strap_on_01 = 0.0f;
  } else if (wear_immediately) {
    wear_stage_ = BraWearStage::FullySupported; wear_progress_01_ = 1.0f;
    attachment_.band_clasped_01 = 1.0f; attachment_.cup_enclosure_01 = 1.0f;
    attachment_.left_strap_on_01 = 1.0f; attachment_.right_strap_on_01 = 1.0f;
  }

  const TorsoMotionInput rest{};
  const std::array<float, 3> g_unit{0.0f, -1.0f, 0.0f};
  const SideForcesInternal fl = evaluate_side_forces(0u, side_state_[0].disp_m, side_state_[0].vel_m_s, rest, g_unit);
  const SideForcesInternal fr = evaluate_side_forces(1u, side_state_[1].disp_m, side_state_[1].vel_m_s, rest, g_unit);
  refresh_derived_outputs(fl, fr);

  if (wear_immediately && bra_spec_.preset != BraSupportPreset::BareUnsupported) {
    const float bw = std::max(0.010f, bra_spec_.underband_width_m);
    const float soft = 0.5f * (params_[0].tissue_softness + params_[1].tissue_softness);
    const float b_mm = clampf((forces_.underband_tension_n / (0.145f * bw)) * 1.0e-3f * 1.08f * bra_spec_.band_indent_gain * soft, 0.0f, 2.45f);
    band_indent_elastic_mm_ = 0.68f * b_mm; band_indent_creep_mm_ = 0.32f * b_mm;

    const float sw = std::max(0.006f, bra_spec_.strap_width_m);
    const float tl = clampf((forces_.left_strap_tension_n / (0.045f * sw)) * 1.0e-3f * 0.68f * bra_spec_.strap_indent_gain * params_[0].tissue_softness, 0.0f, 1.85f);
    const float tr = clampf((forces_.right_strap_tension_n / (0.045f * sw)) * 1.0e-3f * 0.68f * bra_spec_.strap_indent_gain * params_[1].tissue_softness, 0.0f, 1.85f);
    strap_indent_elastic_mm_[0] = 0.68f * tl; strap_indent_creep_mm_[0] = 0.32f * tl;
    strap_indent_elastic_mm_[1] = 0.68f * tr; strap_indent_creep_mm_[1] = 0.32f * tr;
    refresh_derived_outputs(fl, fr);
  }
}

void BreastBraSupportSolver::begin_put_on(BraSupportPreset preset, float duration_s) noexcept {
  bra_spec_ = make_bra_mechanics_spec(preset);
  wear_progress_01_ = 0.0f;
  attachment_.band_clasped_01 = 0.0f; attachment_.cup_enclosure_01 = 0.0f;
  attachment_.left_strap_on_01 = 0.0f; attachment_.right_strap_on_01 = 0.0f;
  if (preset == BraSupportPreset::BareUnsupported) { wear_stage_ = BraWearStage::Bare; return; }
  transition_duration_s_ = (duration_s > 0.05f) ? duration_s : std::max(0.25f, config_.put_on_duration_s);
  wear_stage_ = BraWearStage::WrappingBand;
}

void BreastBraSupportSolver::begin_unclasp_and_remove(float duration_s) noexcept {
  if (wear_stage_ == BraWearStage::Bare && attachment_.band_clasped_01 <= 1.0e-4f && attachment_.cup_enclosure_01 <= 1.0e-4f) return;
  transition_duration_s_ = (duration_s > 0.05f) ? duration_s : std::max(0.15f, config_.unclasp_duration_s);
  unclasp_elapsed_s_ = 0.0f;
  wear_stage_ = BraWearStage::UnclaspingAndReleasing;
}

void BreastBraSupportSolver::set_attachment_state(const BraAttachmentState& a) noexcept {
  attachment_.band_clasped_01 = clamp01(a.band_clasped_01);
  attachment_.left_strap_on_01 = clamp01(a.left_strap_on_01);
  attachment_.right_strap_on_01 = clamp01(a.right_strap_on_01);
  attachment_.cup_enclosure_01 = clamp01(a.cup_enclosure_01);
  attachment_.band_tightness_scale = clampf(a.band_tightness_scale, 0.5f, 1.5f);
  attachment_.left_strap_tightness_scale = clampf(a.left_strap_tightness_scale, 0.5f, 1.5f);
  attachment_.right_strap_tightness_scale = clampf(a.right_strap_tightness_scale, 0.5f, 1.5f);
}
void BreastBraSupportSolver::set_band_clasped(float v) noexcept { attachment_.band_clasped_01 = clamp01(v); }
void BreastBraSupportSolver::set_left_strap_on(float v) noexcept { attachment_.left_strap_on_01 = clamp01(v); }
void BreastBraSupportSolver::set_right_strap_on(float v) noexcept { attachment_.right_strap_on_01 = clamp01(v); }
void BreastBraSupportSolver::set_cup_enclosure(float v) noexcept { attachment_.cup_enclosure_01 = clamp01(v); }

void BreastBraSupportSolver::update_wear_transition(float dt_s) noexcept {
  if (wear_stage_ == BraWearStage::WrappingBand || wear_stage_ == BraWearStage::SlidingStrapsAndScooping) {
    wear_progress_01_ = clamp01(wear_progress_01_ + dt_s / std::max(0.05f, transition_duration_s_));
    const float p = wear_progress_01_;
    attachment_.band_clasped_01 = smoothstep01(0.02f, 0.30f, p);
    attachment_.left_strap_on_01 = smoothstep01(0.30f, 0.62f, p);
    attachment_.right_strap_on_01 = smoothstep01(0.34f, 0.66f, p);
    attachment_.cup_enclosure_01 = 0.20f * smoothstep01(0.08f, 0.30f, p) + 0.80f * smoothstep01(0.30f, 0.80f, p);
    if (p < 0.30f) {
      wear_stage_ = BraWearStage::WrappingBand;
    } else if (p < 1.0f) {
      wear_stage_ = BraWearStage::SlidingStrapsAndScooping;
    } else {
      wear_stage_ = BraWearStage::FullySupported;
      attachment_.band_clasped_01 = 1.0f; attachment_.cup_enclosure_01 = 1.0f;
      attachment_.left_strap_on_01 = 1.0f; attachment_.right_strap_on_01 = 1.0f;
    }
  } else if (wear_stage_ == BraWearStage::UnclaspingAndReleasing) {
    unclasp_elapsed_s_ += dt_s;
    const float u = clamp01(unclasp_elapsed_s_ / std::max(0.05f, transition_duration_s_));
    wear_progress_01_ = 1.0f - u;
    attachment_.band_clasped_01 = 1.0f - smoothstep01(0.00f, 0.22f, u);
    attachment_.cup_enclosure_01 = 1.0f - smoothstep01(0.04f, 0.36f, u);
    attachment_.left_strap_on_01 = 1.0f - smoothstep01(0.16f, 0.72f, u);
    attachment_.right_strap_on_01 = 1.0f - smoothstep01(0.20f, 0.78f, u);
    if (u >= 1.0f) {
      wear_stage_ = BraWearStage::Bare; wear_progress_01_ = 0.0f;
      attachment_.band_clasped_01 = 0.0f; attachment_.cup_enclosure_01 = 0.0f;
      attachment_.left_strap_on_01 = 0.0f; attachment_.right_strap_on_01 = 0.0f;
    }
  }
}

BreastBraSupportSolver::SideForcesInternal BreastBraSupportSolver::evaluate_side_forces(
    size_t si, const std::array<float, 3>& disp, const std::array<float, 3>& vel,
    const TorsoMotionInput& motion, const std::array<float, 3>& g_unit) const noexcept {
  SideForcesInternal out{};
  const ResolvedBreastParams& p = params_[si];
  if (!p.active) return out;

  const float sgn = (si == 0u) ? 1.0f : -1.0f;
  const float mg = p.mass_kg * clampf(motion.gravity_mag_m_s2, 0.0f, 30.0f);
  const float x_lat = sgn * disp[0], vx_lat = sgn * vel[0];
  const float y = disp[1], vy = vel[1], z = disp[2], vz = vel[2];

  // 1. Gravity, convex ribcage slope coupling, torso linear/rotational accelerations & arm lift.
  Vec3 f_ext{mg * g_unit[0], mg * g_unit[1], mg * g_unit[2]};
  const float g_down = clamp01(-g_unit[1]), g_up = clamp01(g_unit[1]), g_post = clamp01(-g_unit[2]);
  const float g_fwd = clamp01(g_unit[2]);
  const float fwd_pend = smoothstep01(0.45f, 0.88f, g_fwd);
  f_ext.x += sgn * (0.14f * g_down + 0.62f * g_post + 0.10f * g_up) * mg;
  f_ext.y += (0.16f * g_post) * mg;
  f_ext.z += (0.06f * (0.4f + 0.6f * p.laxity_01) * g_down + 0.18f * g_post - 0.12f * g_up +
              0.80f * fwd_pend * (0.55f + 0.45f * p.laxity_01)) * mg;

  f_ext.x -= p.mass_kg * clampf(motion.torso_linear_accel_m_s2[0], -120.0f, 120.0f);
  f_ext.y -= p.mass_kg * clampf(motion.torso_linear_accel_m_s2[1], -120.0f, 120.0f);
  f_ext.z -= p.mass_kg * clampf(motion.torso_linear_accel_m_s2[2], -120.0f, 120.0f);

  const Vec3 omega = make_v3(motion.torso_angular_vel_rad_s), alpha = make_v3(motion.torso_angular_accel_rad_s2);
  if (len_sq3(omega) > 1.0e-8f || len_sq3(alpha) > 1.0e-8f) {
    const Vec3 r_com{sgn * (0.088f * p.vol_scale) + disp[0], disp[1], 0.115f * p.vol_scale + disp[2]};
    const Vec3 a_rot = add3(cross3(omega, cross3(omega, r_com)), cross3(alpha, r_com));
    f_ext.x -= p.mass_kg * clampf(a_rot.x, -80.0f, 80.0f);
    f_ext.y -= p.mass_kg * clampf(a_rot.y, -80.0f, 80.0f);
    f_ext.z -= p.mass_kg * clampf(a_rot.z, -80.0f, 80.0f);
  }
  const float arm_lift = clamp01(clampf((si == 0u) ? motion.left_shoulder_elev_deg : motion.right_shoulder_elev_deg, 0.0f, 180.0f) / 150.0f);
  f_ext.y += 0.30f * mg * arm_lift;
  f_ext.z -= 0.10f * mg * arm_lift;

  // 2. Nonlinear J-curve Cooper's suspensory ligaments + dermal envelope + internal viscoelastic damping.
  const float uy = (y < 0.0f) ? ((-y) / std::max(0.004f, p.dy_toe)) : (y / std::max(0.004f, p.dy_up_toe));
  const float f_cy = (y < 0.0f) ? (-p.ky_down * y * (1.0f + 0.68f * uy * uy)) : (-p.ky_up * y * (1.0f + 1.40f * uy * uy));
  const float ux = (x_lat >= 0.0f) ? (x_lat / std::max(0.004f, p.dx_toe)) : ((-x_lat) / std::max(0.004f, 0.65f * p.dx_toe));
  const float f_cx = (x_lat >= 0.0f) ? (-p.kx * x_lat * (1.0f + 0.85f * ux * ux)) : (-1.25f * p.kx * x_lat * (1.0f + 2.80f * ux * ux));
  const float uz = (z >= 0.0f) ? (z / std::max(0.004f, p.dz_toe)) : ((-z) / std::max(0.004f, p.dz_post_toe));
  const float f_cz = (z >= 0.0f) ? (-p.kz_ant * z * (1.0f + 0.44f * uz * uz)) : (-p.kz_post * z * (1.0f + 2.20f * uz * uz));
  const Vec3 f_coop{sgn * f_cx, f_cy, f_cz};
  out.cooper_tension_n = len3(f_coop);
  const Vec3 f_damp{-p.cx_tissue * vel[0], -p.cy_tissue * vy, -p.cz_tissue * vz};

  // 3. Coupled 2-way elastic bra / swimsuit support load paths (underband cradle + shoulder strap + cup).
  Vec3 f_bra{};
  const float band_eng = clamp01(attachment_.band_clasped_01);
  const float strap_eng = clamp01((si == 0u) ? attachment_.left_strap_on_01 : attachment_.right_strap_on_01);
  const float cup_eng = clamp01(attachment_.cup_enclosure_01);
  const float band_tight = clampf(attachment_.band_tightness_scale, 0.5f, 1.5f);
  const float strap_tight = clampf((si == 0u) ? attachment_.left_strap_tightness_scale : attachment_.right_strap_tightness_scale, 0.5f, 1.5f);
  const bool bra_active = (bra_spec_.preset != BraSupportPreset::BareUnsupported) &&
                          (band_eng > 1.0e-4f || strap_eng > 1.0e-4f || cup_eng > 1.0e-4f);

  if (bra_active) {
    const float w_band = band_eng * (0.25f + 0.75f * cup_eng);
    const float w_strap = strap_eng * cup_eng;
    const float w_cup = cup_eng * (0.62f * band_eng + 0.38f * strap_eng);
    const float w_upper = cup_eng * (0.42f * band_eng + 0.58f * strap_eng);

    const float kv = bra_spec_.vertical_stiffness_n_m * p.mass_scale * (0.85f + 0.15f * band_tight);
    const float cv = bra_spec_.vertical_damping_n_s_m * p.mass_scale;
    const float k_band_y = kv * clamp01(bra_spec_.underband_load_share_01) * w_band;
    const float c_band_y = cv * clamp01(bra_spec_.underband_load_share_01) * w_band;
    const float k_strap_y = kv * clamp01(bra_spec_.strap_load_share_01) * w_strap * (0.80f + 0.20f * strap_tight);
    const float c_strap_y = cv * clamp01(bra_spec_.strap_load_share_01) * w_strap;

    const float y_target_base = (bra_spec_.target_lift_y_m - 0.010f * p.laxity_01) * p.vol_scale;
    const float y_cradle_target = y_target_base - 0.0068f * (1.0f - strap_eng) * (0.75f + 0.45f * p.laxity_01);

    const float f_band_up = std::max(0.0f, k_band_y * std::max(0.0f, y_cradle_target - y) - c_band_y * vy);
    const float f_strap_up = std::max(0.0f, k_strap_y * std::max(0.0f, y_target_base - y) - c_strap_y * vy);
    const float k_up = (bra_spec_.upper_rebound_stiffness_n_m + bra_spec_.posture_constraint_gain * 240.0f) * p.mass_scale * w_upper;
    const float c_up = bra_spec_.upper_rebound_damping_n_s_m * p.mass_scale * w_upper;
    f_bra.y = f_band_up + f_strap_up - k_up * std::max(0.0f, y - y_cradle_target) - c_up * std::max(0.0f, vy) - 0.30f * c_up * vy;

    out.underband_vert_n = f_band_up;
    out.strap_vert_n = f_strap_up;
    out.cup_normal_lift_n = f_band_up + f_strap_up;
    const float strap_pre = bra_spec_.strap_preload_n * w_strap * strap_tight * (1.0f + 0.35f * arm_lift);
    out.strap_tension_n = (w_strap > 1.0e-4f) ? (strap_pre + f_strap_up / 0.95f) : 0.0f;

    const float fwd_lean = clamp01(g_unit[2]);
    const float kx_cup = (bra_spec_.lateral_stiffness_n_m + bra_spec_.posture_constraint_gain * 110.0f * g_post) * p.mass_scale * w_cup;
    const float x_tgt = -bra_spec_.target_medial_shift_m * p.vol_scale * w_cup;
    f_bra.x = sgn * (kx_cup * (x_tgt - x_lat) -
                     bra_spec_.lateral_damping_n_s_m * p.mass_scale * w_cup * vx_lat);

    // Elastic cup anterior containment with progressive J-curve encapsulation under 45-65 deg forward pitch
    const float comp_tgt = bra_spec_.target_ap_compression_frac * p.projection_m * w_cup * (0.85f + 0.15f * band_tight);
    const float kz_cup = (bra_spec_.ap_stiffness_n_m + bra_spec_.posture_constraint_gain * 340.0f * fwd_lean) *
                         p.mass_scale * w_cup * (0.85f + 0.15f * band_tight);
    const float uz_bra = std::max(0.0f, z / std::max(0.012f, 0.55f * p.dz_toe));
    const float jcurve_bra_z = 1.0f + (0.70f + 1.20f * bra_spec_.posture_constraint_gain) * fwd_lean * uz_bra * uz_bra;
    const float z_preload_fwd = 0.20f * bra_spec_.posture_constraint_gain * fwd_lean * p.projection_m * p.vol_scale * w_cup;
    f_bra.z = kz_cup * jcurve_bra_z * (-comp_tgt - z_preload_fwd - z) -
              bra_spec_.ap_damping_n_s_m * p.mass_scale * w_cup * vz;

    const float live_comp = clampf(comp_tgt * 0.65f + std::max(0.0f, -z) * 0.35f * w_cup, 0.0f, 0.32f * p.projection_m);
    const float e_eff = 14.5f * (1.0f - 0.25f * p.laxity_01) * (0.85f + 0.15f * band_tight);
    const float lean_kpa = (std::max(0.0f, -f_bra.z) / std::max(0.004f, p.contact_area_m2)) * 1.0e-3f;
    out.target_comp_ap_m = live_comp;
    out.anterior_comp_kpa = clampf(e_eff * (live_comp / std::max(0.020f, p.projection_m)) + 0.45f * lean_kpa, 0.0f, 12.0f);
    out.anterior_comp_n = out.anterior_comp_kpa * 1.0e3f * p.contact_area_m2;
    out.lower_pole_rounding_01 = bra_spec_.lower_pole_rounding_01 * w_cup * (0.70f + 0.30f * band_eng);
  }

  const float arm = std::max(0.030f, p.pendulum_arm_m);
  const float td = 1.0f - 0.55f * (bra_active ? (bra_spec_.posture_constraint_gain * cup_eng) : 0.0f);
  out.target_pitch_rad = clampf((y / arm) * 0.32f * td + g_unit[2] * 0.18f * td, -0.52f, 0.52f);
  out.target_roll_rad = clampf((x_lat / arm) * 0.30f * td, -0.45f, 0.52f);
  out.total_force_n = to_arr3(add3(add3(f_ext, f_coop), add3(f_damp, f_bra)));
  return out;
}

void BreastBraSupportSolver::update_skin_indentations(
    float dt_s, float band_p_kpa, float l_strap_p_kpa, float r_strap_p_kpa) noexcept {
  const float soft_b = 0.5f * (params_[0].tissue_softness + params_[1].tissue_softness);
  const float tau_reb = 0.5f * (params_[0].skin_rebound_tau_s + params_[1].skin_rebound_tau_s);
  const float a_fast = 1.0f - std::exp(-dt_s / 0.14f);

  const float b_tgt = clampf(band_p_kpa * 1.08f * bra_spec_.band_indent_gain * soft_b, 0.0f, 2.45f);
  band_indent_elastic_mm_ += (0.68f * b_tgt - band_indent_elastic_mm_) * a_fast;
  if (config_.enable_skin_indent_memory) {
    const float ct = 0.32f * b_tgt;
    const float tau_c = (ct >= band_indent_creep_mm_) ? 10.0f : tau_reb;
    band_indent_creep_mm_ += (ct - band_indent_creep_mm_) * (1.0f - std::exp(-dt_s / std::max(1.0f, tau_c)));
  } else {
    band_indent_creep_mm_ = 0.0f;
  }

  const std::array<float, 2> sp{l_strap_p_kpa, r_strap_p_kpa};
  for (size_t si = 0u; si < 2u; ++si) {
    const float s_tgt = clampf(sp[si] * 0.68f * bra_spec_.strap_indent_gain * params_[si].tissue_softness, 0.0f, 1.85f);
    strap_indent_elastic_mm_[si] += (0.68f * s_tgt - strap_indent_elastic_mm_[si]) * a_fast;
    if (config_.enable_skin_indent_memory) {
      const float ct = 0.32f * s_tgt;
      const float tau_c = (ct >= strap_indent_creep_mm_[si]) ? 10.0f : params_[si].skin_rebound_tau_s;
      strap_indent_creep_mm_[si] += (ct - strap_indent_creep_mm_[si]) * (1.0f - std::exp(-dt_s / std::max(1.0f, tau_c)));
    } else {
      strap_indent_creep_mm_[si] = 0.0f;
    }
  }
}

void BreastBraSupportSolver::refresh_derived_outputs(
    const SideForcesInternal& fl, const SideForcesInternal& fr) noexcept {
  const std::array<const SideForcesInternal*, 2> sf{&fl, &fr};
  for (size_t si = 0u; si < 2u; ++si) {
    BreastDynamicState& st = side_state_[si];
    const float sgn = (si == 0u) ? 1.0f : -1.0f;
    for (size_t k = 0u; k < 3u; ++k) st.delta_from_bare_standing_m[k] = st.disp_m[k] - st.bare_standing_eq_m[k];
    st.medial_shift_from_bare_m = -sgn * st.delta_from_bare_standing_m[0];
    st.compression_ap_fraction_01 = clamp01(st.compression_ap_m / std::max(0.020f, params_[si].projection_m));
    st.cooper_ligament_tension_n = sf[si]->cooper_tension_n;
    st.cup_normal_lift_n = sf[si]->cup_normal_lift_n;
    st.underband_vertical_load_n = sf[si]->underband_vert_n;
    st.strap_vertical_load_n = sf[si]->strap_vert_n;
    st.strap_tension_n = sf[si]->strap_tension_n;
    st.anterior_compression_kpa = sf[si]->anterior_comp_kpa;
    st.shoulder_strap_indent_mm = std::max(0.0f, strap_indent_elastic_mm_[si] + strap_indent_creep_mm_[si]);
  }

  const float band_eng = clamp01(attachment_.band_clasped_01);
  const float band_tight = clampf(attachment_.band_tightness_scale, 0.5f, 1.5f);
  const float band_v = fl.underband_vert_n + fr.underband_vert_n;
  const float straps_v = fl.strap_vert_n + fr.strap_vert_n;
  const float bra_v = band_v + straps_v;
  const bool has_band = (bra_spec_.preset != BraSupportPreset::BareUnsupported) && (band_eng > 1.0e-4f);

  forces_.underband_tension_n = has_band ? (bra_spec_.underband_preload_n * band_eng * band_tight + 0.65f * band_v) : 0.0f;
  forces_.left_strap_tension_n = fl.strap_tension_n;
  forces_.right_strap_tension_n = fr.strap_tension_n;
  forces_.left_cup_normal_lift_n = fl.cup_normal_lift_n;
  forces_.right_cup_normal_lift_n = fr.cup_normal_lift_n;
  forces_.cup_normal_lift_n = fl.cup_normal_lift_n + fr.cup_normal_lift_n;
  forces_.anterior_compression_kpa = 0.5f * (fl.anterior_comp_kpa + fr.anterior_comp_kpa);
  forces_.rib_band_indent_mm = std::max(0.0f, band_indent_elastic_mm_ + band_indent_creep_mm_);
  forces_.left_shoulder_strap_indent_mm = side_state_[0].shoulder_strap_indent_mm;
  forces_.right_shoulder_strap_indent_mm = side_state_[1].shoulder_strap_indent_mm;
  forces_.shoulder_strap_indent_mm = 0.5f * (forces_.left_shoulder_strap_indent_mm + forces_.right_shoulder_strap_indent_mm);
  forces_.underband_vertical_load_n = band_v;
  forces_.straps_vertical_load_n = straps_v;
  forces_.underband_load_share_01 = (bra_v > 1.0e-4f) ? (band_v / bra_v) : 0.0f;
  forces_.straps_load_share_01 = (bra_v > 1.0e-4f) ? (straps_v / bra_v) : 0.0f;
  forces_.total_breast_weight_n = (params_[0].mass_kg + params_[1].mass_kg) * kDefaultGravity;
  forces_.total_cooper_load_n = fl.cooper_tension_n + fr.cooper_tension_n;
  forces_.skin_rebound_tau_s = 0.5f * (params_[0].skin_rebound_tau_s + params_[1].skin_rebound_tau_s);
}

void BreastBraSupportSolver::step(float dt_s, const TorsoMotionInput& motion) noexcept {
  if (!std::isfinite(dt_s) || dt_s <= 0.0f) return;
  const std::array<float, 3> g_unit = to_arr3(norm3(make_v3(motion.gravity_dir), {0.0f, -1.0f, 0.0f}));
  const float clamped_dt = std::min(dt_s, 10.0f);
  const int n_sub = std::clamp(static_cast<int>(std::ceil(clamped_dt / clampf(config_.max_substep_dt_s, 1.0e-4f, 0.005f))), 1, 5000);
  const float h = clamped_dt / static_cast<float>(n_sub);
  const float a_cnt = 1.0f - std::exp(-h / 0.045f);
  SideForcesInternal fl{}, fr{};

  for (int sub = 0; sub < n_sub; ++sub) {
    update_wear_transition(h);
    fl = evaluate_side_forces(0u, side_state_[0].disp_m, side_state_[0].vel_m_s, motion, g_unit);
    fr = evaluate_side_forces(1u, side_state_[1].disp_m, side_state_[1].vel_m_s, motion, g_unit);
    const std::array<const SideForcesInternal*, 2> sf{&fl, &fr};

    for (size_t si = 0u; si < 2u; ++si) {
      BreastDynamicState& st = side_state_[si];
      const float inv_m = 1.0f / std::max(0.10f, params_[si].mass_kg);
      for (size_t k = 0u; k < 3u; ++k) {
        st.accel_m_s2[k] = sf[si]->total_force_n[k] * inv_m;
        st.vel_m_s[k] = clampf(st.vel_m_s[k] + st.accel_m_s2[k] * h, -6.0f, 6.0f);
        st.disp_m[k] += st.vel_m_s[k] * h;
      }
      st.disp_m[0] = clampf(st.disp_m[0], -0.11f, 0.11f);
      st.disp_m[1] = clampf(st.disp_m[1], -0.16f, 0.09f);
      st.disp_m[2] = clampf(st.disp_m[2], -0.048f, 0.14f);

      if (config_.enable_pendular_tilt) {
        constexpr float w_t = 22.0f, z_t = 0.45f;
        const float ap = w_t * w_t * (sf[si]->target_pitch_rad - st.pitch_rad) - 2.0f * z_t * w_t * st.pitch_vel_rad_s;
        const float ar = w_t * w_t * (sf[si]->target_roll_rad - st.roll_rad) - 2.0f * z_t * w_t * st.roll_vel_rad_s;
        st.pitch_vel_rad_s = clampf(st.pitch_vel_rad_s + ap * h, -12.0f, 12.0f);
        st.roll_vel_rad_s = clampf(st.roll_vel_rad_s + ar * h, -12.0f, 12.0f);
        st.pitch_rad = clampf(st.pitch_rad + st.pitch_vel_rad_s * h, -0.60f, 0.60f);
        st.roll_rad = clampf(st.roll_rad + st.roll_vel_rad_s * h, -0.55f, 0.55f);
      }
      st.compression_ap_m += (sf[si]->target_comp_ap_m - st.compression_ap_m) * a_cnt;
      st.lower_pole_rounding_01 += (sf[si]->lower_pole_rounding_01 - st.lower_pole_rounding_01) * a_cnt;
    }

    const float band_eng = clamp01(attachment_.band_clasped_01);
    const float t_band = (bra_spec_.preset != BraSupportPreset::BareUnsupported && band_eng > 1.0e-4f)
                             ? (bra_spec_.underband_preload_n * band_eng * clampf(attachment_.band_tightness_scale, 0.5f, 1.5f) +
                                0.65f * (fl.underband_vert_n + fr.underband_vert_n))
                             : 0.0f;
    const float bw = std::max(0.010f, bra_spec_.underband_width_m), sw = std::max(0.006f, bra_spec_.strap_width_m);
    update_skin_indentations(h, (t_band / (0.145f * bw)) * 1.0e-3f,
                             (fl.strap_tension_n / (0.045f * sw)) * 1.0e-3f,
                             (fr.strap_tension_n / (0.045f * sw)) * 1.0e-3f);
    sim_time_s_ += h;
  }
  refresh_derived_outputs(fl, fr);
}

void BreastBraSupportSolver::settle_to_equilibrium(const TorsoMotionInput& motion, float max_time_s, float dt_s) noexcept {
  const float step_dt = clampf(dt_s, 1.0f / 480.0f, 1.0f / 30.0f);
  const float t_lim = clampf(max_time_s, step_dt, 30.0f);
  for (float elapsed = 0.0f; elapsed < t_lim; elapsed += step_dt) {
    step(step_dt, motion);
    const bool in_trans = (wear_stage_ == BraWearStage::WrappingBand ||
                           wear_stage_ == BraWearStage::SlidingStrapsAndScooping ||
                           wear_stage_ == BraWearStage::UnclaspingAndReleasing);
    if (!in_trans && elapsed >= 0.35f &&
        len3(make_v3(side_state_[0].vel_m_s)) < 2.0e-4f && len3(make_v3(side_state_[1].vel_m_s)) < 2.0e-4f &&
        len3(make_v3(side_state_[0].accel_m_s2)) < 5.0e-3f && len3(make_v3(side_state_[1].accel_m_s2)) < 5.0e-3f) {
      break;
    }
  }
}

BreastBraSupportSnapshot BreastBraSupportSolver::snapshot() const noexcept {
  return {wear_stage_, bra_spec_.preset, wear_progress_01_, sim_time_s_, attachment_, side_state_[0], side_state_[1], forces_};
}

// ============================================================================
// 3. Parallel C2 Diffeomorphic 3D Mesh Deformation Applicator
// ============================================================================

BreastBraDeformReport apply_breast_bra_deformation_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const BreastBraSupportSnapshot& snapshot,
    const BreastBraMeshDeformConfig& config) {
  BreastBraDeformReport rep{};
  const TorsoBreastAnchors anchors = detect_torso_breast_anchors(skel, snapshot, config);
  if (!anchors.valid) { rep.valid = true; return rep; }

  constexpr size_t kBlock = 256u;
  struct BodyBlockStats { size_t def = 0u, nf = 0u; float md = 0.0f, mb = 0.0f, ms = 0.0f; };

  for (auto& pt : skel.parts) {
    const DeformPartRole role = classify_part(pt);
    const bool is_skin = (role == DeformPartRole::BodySkin) && config.deform_body_skin;
    const bool is_sat = (role == DeformPartRole::BodySubcutaneous) && config.deform_subcutaneous_adipose;
    if (!is_skin && !is_sat) continue;

    const size_t nv = pt.positions.size() / 3u;
    if (nv == 0u) continue;
    const bool has_n = (pt.normals.size() == nv * 3u);
    const size_t nb = (nv + kBlock - 1u) / kBlock;
    std::vector<BodyBlockStats> bstats(nb);

    run_parallel_range(0u, nb, 1u, config.thread_count, [&](size_t bb, size_t be) {
      for (size_t bi = bb; bi < be; ++bi) {
        BodyBlockStats st{};
        for (size_t i = bi * kBlock, v1 = std::min(nv, i + kBlock); i < v1; ++i) {
          const Vec3 p = load_v3(pt.positions, i);
          if (!is_finite3(p)) { ++st.nf; continue; }
          const Vec3 n_out = has_n ? norm3(load_v3(pt.normals, i), norm3({p.x, 0.0f, p.z})) : norm3({p.x, 0.0f, p.z});
          const VertexDeformSample ev = evaluate_breast_bra_field(
              p, n_out, anchors, snapshot, config.mesh_is_bare_standing_rest, config.apply_skin_indentations, config.height_scale);
          const float d_mm = len3(ev.disp) * 1000.0f;
          if (d_mm > 1.0e-4f) {
            store_v3(pt.positions, i, add3(p, ev.disp));
            ++st.def;
            st.md = std::max(st.md, d_mm);
            st.mb = std::max(st.mb, ev.band_indent_mm);
            st.ms = std::max(st.ms, ev.strap_indent_mm);
          }
        }
        bstats[bi] = st;
      }
    });

    size_t part_def = 0u;
    for (const BodyBlockStats& st : bstats) {
      part_def += st.def; rep.non_finite_vertices += st.nf;
      rep.max_body_disp_mm = std::max(rep.max_body_disp_mm, st.md);
      rep.max_band_indent_applied_mm = std::max(rep.max_band_indent_applied_mm, st.mb);
      rep.max_strap_indent_applied_mm = std::max(rep.max_strap_indent_applied_mm, st.ms);
    }
    if (is_sat) rep.sat_verts_deformed += part_def; else rep.body_verts_deformed += part_def;
    if (part_def > 0u && config.recompute_normals && pt.indices.size() >= 3u) {
      recompute_smooth_normals_parallel(pt, config.thread_count);
    }
  }

  bool any_bra = false;
  if (config.conform_bra_garment) {
    for (const auto& pt : skel.parts) {
      if (classify_part(pt) == DeformPartRole::BraOrSwimsuitGarment && !pt.positions.empty()) { any_bra = true; break; }
    }
  }

  if (any_bra) {
    BodySurfaceHashGrid grid{};
    grid.build(skel);
    const float min_clear = clampf(config.min_garment_clearance_m, 0.0005f, 0.012f);
    struct BraBlockStats {
      size_t conf = 0u, push = 0u, clip = 0u, nf = 0u;
      float md = 0.0f, mc = std::numeric_limits<float>::max();
      bool has_c = false;
    };
    float global_mc = std::numeric_limits<float>::max();
    bool has_any_c = false;

    for (auto& pt : skel.parts) {
      if (classify_part(pt) != DeformPartRole::BraOrSwimsuitGarment) continue;
      const size_t nv = pt.positions.size() / 3u;
      if (nv == 0u) continue;
      const bool has_n = (pt.normals.size() == nv * 3u);
      const size_t nb = (nv + kBlock - 1u) / kBlock;
      std::vector<BraBlockStats> bstats(nb);

      run_parallel_range(0u, nb, 1u, config.thread_count, [&](size_t bb, size_t be) {
        for (size_t bi = bb; bi < be; ++bi) {
          BraBlockStats st{};
          for (size_t i = bi * kBlock, v1 = std::min(nv, i + kBlock); i < v1; ++i) {
            const Vec3 p0 = load_v3(pt.positions, i);
            if (!is_finite3(p0)) { ++st.nf; continue; }
            const Vec3 n0 = has_n ? norm3(load_v3(pt.normals, i), norm3({p0.x, 0.0f, p0.z})) : norm3({p0.x, 0.0f, p0.z});
            const VertexDeformSample ev = evaluate_breast_bra_field(
                p0, n0, anchors, snapshot, config.mesh_is_bare_standing_rest, false, config.height_scale);
            Vec3 q = add3(p0, ev.disp);

            Vec3 cl{}, sn{};
            float sc = 0.0f;
            if (grid.query_closest(q, 0.048f, cl, sn, sc)) {
              // Seat SoftBralette central gore close to the sternum so elastic fabric conforms organically
              // over the intermammary valley instead of tenting across the breasts like a rigid plank.
              if (snapshot.active_preset == BraSupportPreset::SoftBralette) {
                const float ax = std::fabs(p0.x);
                const float mean_ay = 0.5f * (anchors.apex[0].y + anchors.apex[1].y);
                if (ax < 0.026f && p0.z > anchors.chest_base_z - 0.010f &&
                    p0.y > anchors.imf_y - 0.020f && p0.y < mean_ay + 0.020f &&
                    sc > min_clear + 0.0014f && sc < 0.016f) {
                  const float w_gore = (1.0f - smootherstep01(0.008f, 0.026f, ax)) *
                                       smootherstep01(anchors.imf_y - 0.020f, anchors.imf_y + 0.004f, p0.y) *
                                       (1.0f - smootherstep01(mean_ay - 0.018f, mean_ay + 0.020f, p0.y));
                  const float target_sc = min_clear + 0.0004f;
                  q = add3(q, scale3(sn, (target_sc - sc) * (0.62f * w_gore)));
                  sc = dot3(sub3(q, cl), sn);
                }
              }
              if (sc < min_clear) { q = add3(cl, scale3(sn, min_clear)); ++st.push; }
              Vec3 cc{}, cn{};
              float cs = min_clear;
              if (grid.query_closest(q, 0.048f, cc, cn, cs)) {
                if (cs < min_clear - 1.0e-4f) { q = add3(cc, scale3(cn, min_clear)); cs = min_clear; }
                st.mc = std::min(st.mc, cs * 1000.0f); st.has_c = true;
                if (cs < -1.0e-4f) ++st.clip;
              }
            }
            store_v3(pt.positions, i, q);
            ++st.conf;
            st.md = std::max(st.md, len3(sub3(q, p0)) * 1000.0f);
          }
          bstats[bi] = st;
        }
      });

      for (const BraBlockStats& st : bstats) {
        rep.bra_verts_conformed += st.conf; rep.bra_verts_pushed_for_clearance += st.push;
        rep.clipped_bra_vertices += st.clip; rep.non_finite_vertices += st.nf;
        rep.max_bra_disp_mm = std::max(rep.max_bra_disp_mm, st.md);
        if (st.has_c) { global_mc = std::min(global_mc, st.mc); has_any_c = true; }
      }
      if (config.recompute_normals && pt.indices.size() >= 3u) {
        recompute_smooth_normals_parallel(pt, config.thread_count);
      }
    }
    if (has_any_c) rep.min_bra_to_body_clearance_mm = global_mc;
  }

  rep.valid = (rep.non_finite_vertices == 0u && rep.clipped_bra_vertices == 0u);
  return rep;
}

BreastBraDeformReport apply_breast_bra_deformation_to_skeleton(
    anatomy::ProceduralSkeleton& skel, const BreastBraSupportSolver& solver, const BreastBraMeshDeformConfig& config) {
  return apply_breast_bra_deformation_to_skeleton(skel, solver.snapshot(), config);
}

}  // namespace bs::physics
