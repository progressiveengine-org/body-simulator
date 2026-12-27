// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared oral-cavity geometry kernel and constant-volume hydrostat field.
 *
 * `HydrostatTongueField` implements the Kier & Smith (1985) constant-volume
 * muscular-hydrostat kinematics (`lambda_s * lambda_x * lambda_y == 1`), the
 * sculpted dorsal relief (median sulcus, sulcus terminalis, foramen caecum,
 * fissuring) and the exact octahedral fiber frame every tongue layer samples.
 * The mesh sinks (`push_oral_vert`, `push_tri`, `recompute_smooth_normals`) are
 * shared by the body, muscle and palate builders.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "anatomy/oral_tongue_system.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace oral_detail {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }

inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }

inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}

inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }

inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }

inline std::array<float, 3> to_arr3(const V3& v) noexcept { return {v.x, v.y, v.z}; }

inline V3 rotate_around_x(const V3& p, const V3& pivot, float angle_rad) noexcept {
  const float dy = p.y - pivot.y;
  const float dz = p.z - pivot.z;
  const float c = std::cos(angle_rad);
  const float s = std::sin(angle_rad);
  // Positive jaw_rot_rad opens the anterior mandible downward (-Y) & slightly posteriorly (-Z)
  return {p.x, pivot.y + dy * c - dz * s, pivot.z + dy * s + dz * c};
}

inline std::string lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

inline float rand01(uint32_t seed) noexcept {
  return static_cast<float>(hash_u32(seed) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline uint32_t push_oral_vert(
    ProceduralBoneMesh& dst,
    const V3& p,
    const V3& n,
    uint8_t mat_u8,
    uint8_t ao_u8,
    uint8_t jid_a,
    uint8_t jid_b,
    float w_a,
    const V3& fiber_dir,
    float u,
    float v) {
  const uint32_t idx = static_cast<uint32_t>(dst.positions.size() / 3u);
  dst.positions.push_back(p.x);
  dst.positions.push_back(p.y);
  dst.positions.push_back(p.z);
  const V3 nn = norm3(n);
  dst.normals.push_back(nn.x);
  dst.normals.push_back(nn.y);
  dst.normals.push_back(nn.z);
  dst.vertex_material.push_back(mat_u8);
  dst.vertex_ao.push_back(ao_u8);
  dst.vertex_joint_id.push_back(jid_a);
  dst.vertex_joint_id_b.push_back(jid_b);
  dst.vertex_joint_w_a.push_back(clamp01(w_a));
  const auto fo = encode_oct_fiber_i8(fiber_dir.x, fiber_dir.y, fiber_dir.z);
  dst.vertex_fiber_oct.push_back(fo[0]);
  dst.vertex_fiber_oct.push_back(fo[1]);
  dst.vertex_uv.push_back(clamp01(u));
  dst.vertex_uv.push_back(clamp01(v));
  return idx;
}

inline void push_tri(ProceduralBoneMesh& dst, uint32_t a, uint32_t b, uint32_t c) {
  dst.indices.push_back(a);
  dst.indices.push_back(b);
  dst.indices.push_back(c);
}

inline void recompute_smooth_normals(ProceduralBoneMesh& m, size_t start_v, size_t start_i) {
  const size_t nv = m.positions.size() / 3u;
  if (start_v >= nv) return;
  std::vector<V3> acc(nv - start_v, {0.0f, 0.0f, 0.0f});
  for (size_t ti = start_i; ti + 2u < m.indices.size(); ti += 3u) {
    const uint32_t a = m.indices[ti], b = m.indices[ti + 1u], c = m.indices[ti + 2u];
    if (a < start_v || b < start_v || c < start_v || a >= nv || b >= nv || c >= nv) continue;
    const V3 pa{m.positions[a * 3u], m.positions[a * 3u + 1u], m.positions[a * 3u + 2u]};
    const V3 pb{m.positions[b * 3u], m.positions[b * 3u + 1u], m.positions[b * 3u + 2u]};
    const V3 pc{m.positions[c * 3u], m.positions[c * 3u + 1u], m.positions[c * 3u + 2u]};
    const V3 fn = cross3(pb - pa, pc - pa);
    acc[a - start_v] = acc[a - start_v] + fn;
    acc[b - start_v] = acc[b - start_v] + fn;
    acc[c - start_v] = acc[c - start_v] + fn;
  }
  for (size_t i = start_v; i < nv; ++i) {
    if (len3(acc[i - start_v]) > 1e-10f) {
      const V3 nn = norm3(acc[i - start_v]);
      m.normals[i * 3u] = nn.x;
      m.normals[i * 3u + 1u] = nn.y;
      m.normals[i * 3u + 2u] = nn.z;
    }
  }
}

/// Constant-volume Kier & Smith (1985) muscular hydrostat tongue kinematics & frame evaluator!
struct HydrostatTongueField {
  V3 root_origin{};
  V3 tmj_pivot{};
  float h_scale = 1.0f;
  float sex_scale = 1.0f;
  float macro_scale = 1.0f;
  float jaw_rot_rad = 0.0f;
  float lambda_s = 1.0f;  // Longitudinal elongation factor (>1 on protrusion)
  float lambda_x = 1.0f;  // Lateral hydrostat factor
  float lambda_y = 1.0f;  // Dorsoventral hydrostat factor (lambda_s * lambda_x * lambda_y == 1.0!)
  TongueArticulationParams art{};
  TongueClinicalState clin{};

  // Evaluates tongue centerline point, tangent, lateral right-axis (+X), and dorsal up-axis (+Y) at s in [0=apex..1=root]
  struct Frame {
    V3 ctr{};
    V3 tang{};   // Points posteriorly (apex -> root)
    V3 lat{};    // Points anatomical Left (+X)
    V3 up{};     // Points dorsally (superiorly on oral 2/3, anteriorly on pharyngeal 1/3)
    float rx = 0.018f;
    float ry_top = 0.008f;
    float ry_bot = 0.006f;
    float jaw_w = 1.0f;
  };

  // Un-rotated rest-frame centerline curve & exact local-Jacobian Cavalieri constant-volume hydrostat!
  V3 eval_centerline(float s_in, bool articulated) const noexcept {
    const float s = clamp01(s_in);
    const float sc = h_scale * sex_scale * macro_scale;
    const float oral_t = clamp01(s / 0.66f);
    const float phar_t = clamp01((s - 0.66f) / 0.34f);

    // Rest anatomical arc (~55 mm oral + ~30 mm pharyngeal = 85 mm curved midline)
    float z = (0.0305f - 0.0560f * oral_t - 0.0090f * std::pow(phar_t, 1.35f)) * sc;
    float y = (0.0020f + 0.0095f * std::sin(oral_t * kPi * 0.84f) - 0.0300f * std::pow(phar_t, 1.28f)) * sc;
    float x = 0.0f;

    if (articulated) {
      const float prot = clampf(art.protrusion_01, -0.35f, 1.0f);
      const float tip_el = clampf(art.tip_elevation_01, -1.0f, 1.0f);
      const float d_arch = clampf(art.dorsum_arch_01, -1.0f, 1.0f);
      const float lat_dev = clampf(art.lateral_deviation_01, -1.0f, 1.0f);
      const float w_mob = 1.0f - smoothstep01(0.55f, 0.92f, s);
      const float w_tip = std::pow(clamp01(1.0f - s / 0.62f), 1.40f);
      const float w_mid = std::exp(-std::pow((s - 0.44f) / 0.24f, 2.0f));

      if (std::fabs(prot) > 1e-4f) {
        z += prot * 0.0285f * w_mob * sc;
        if (prot > 0.0f) y -= prot * 0.0072f * w_tip * sc;
      }
      if (std::fabs(tip_el) > 1e-4f) {
        y += tip_el * 0.0295f * w_tip * sc;
        z -= std::fabs(tip_el) * 0.0052f * w_tip * sc;
      }
      if (std::fabs(d_arch) > 1e-4f) {
        y += d_arch * 0.0082f * w_mid * sc;
      }
      if (std::fabs(lat_dev) > 1e-4f) {
        x += lat_dev * 0.0170f * std::pow(clamp01(1.0f - s / 0.72f), 1.35f) * sc;
      }
    }

    const float jaw_w = 1.0f - smoothstep01(0.62f, 0.96f, s);
    V3 p = root_origin + V3{x, y, z};
    if (jaw_rot_rad > 1e-4f && jaw_w > 1e-4f) {
      p = rotate_around_x(p, tmj_pivot, jaw_rot_rad * jaw_w);
    }
    return p;
  }

  Frame eval_frame(float s_in) const noexcept {
    const float s = clamp01(s_in);
    const float sc = h_scale * sex_scale * macro_scale;
    const float d_arch = clampf(art.dorsum_arch_01, -1.0f, 1.0f);
    constexpr float eps = 0.005f;
    const float s0 = std::max(0.0f, s - eps);
    const float s1 = std::min(1.0f, s + eps);
    const float ds_rest = std::max(1e-5f, len3(eval_centerline(s1, false) - eval_centerline(s0, false)));
    const float ds_art  = std::max(1e-5f, len3(eval_centerline(s1, true)  - eval_centerline(s0, true)));
    // Exact local Cavalieri hydrostat stretch factor (`lambda_loc * (rx_scale * ry_scale) == 1.0`!)
    const float lam_loc = std::clamp(ds_art / ds_rest, 0.72f, 1.65f);
    const float lx_loc = (1.0f / std::sqrt(lam_loc)) * (1.0f - 0.08f * d_arch);
    const float ly_loc = 1.0f / std::max(0.25f, lam_loc * lx_loc);

    // Clinical adult MRI morphometry (Stone 2018 / Lauder & Muhl 1991: ~58-76 cm^3 total muscular volume!):
    // Thin tapered mobile apex -> broad fleshy mid-body (~47 mm wide, ~25 mm muscular depth) -> pharyngeal root
    const float apex_env = std::pow(smoothstep01(0.0f, 0.14f, s), 0.50f);
    const float root_env = 1.0f - 0.50f * smoothstep01(0.84f, 1.0f, s);
    const float width_prof = (0.0115f + 0.0128f * std::sin(std::pow(s, 0.72f) * kPi * 0.88f)) * apex_env * root_env;
    const float rx = std::max(0.0014f * sc, width_prof * lx_loc * sc);

    const float th_prof = (0.0036f + 0.0108f * std::sin(std::pow(s, 0.82f) * kPi * 0.90f)) * apex_env *
                          (1.0f - 0.42f * smoothstep01(0.88f, 1.0f, s));
    const float ry_top = std::max(0.0012f * sc, th_prof * 1.05f * ly_loc * sc);
    const float ry_bot = std::max(0.0010f * sc, th_prof * 0.95f * ly_loc * sc);

    Frame fr{};
    fr.ctr = eval_centerline(s, true);
    fr.rx = rx;
    fr.ry_top = ry_top;
    fr.ry_bot = ry_bot;
    fr.jaw_w = 1.0f - smoothstep01(0.62f, 0.96f, s);
    return fr;
  }

  Frame eval_frame_with_basis(float s) const noexcept {
    constexpr float eps = 0.004f;
    Frame fr = eval_frame(s);
    const Frame fm = eval_frame(std::max(0.0f, s - eps));
    const Frame fp = eval_frame(std::min(1.0f, s + eps));
    fr.tang = norm3(fp.ctr - fm.ctr);  // Points posteriorly (apex -> root)
    // Lateral +X vector orthogonalized against tangent
    V3 lat_raw{1.0f, 0.0f, 0.0f};
    lat_raw = lat_raw - fr.tang * dot3(lat_raw, fr.tang);
    fr.lat = norm3(lat_raw);
    // Dorsal up vector = cross(tang, lat) -> points +Y when tang points -Z and lat points +X!
    fr.up = norm3(cross3(fr.tang, fr.lat));
    return fr;
  }

  // Evaluates exact 3D surface point on the tongue body at longitudinal `s in [0..1]` and angle `phi in [0..2*pi)`
  // (`phi = 0` Left border, `phi = pi/2` Dorsal midline, `phi = pi` Right border, `phi = 3*pi/2` Ventral midline!)
  V3 eval_surface_point(float s, float phi, float* out_dorsal_relief = nullptr) const noexcept {
    const Frame fr = eval_frame_with_basis(s);
    const float sc = h_scale * sex_scale;
    const float cph = std::cos(phi);
    const float sph = std::sin(phi);

    // Flattened organic anatomical cross-section (gently arched dorsum, slightly flatter ventral blade with rounded borders!)
    const float x_sign = (cph >= 0.0f) ? 1.0f : -1.0f;
    const float y_sign = (sph >= 0.0f) ? 1.0f : -1.0f;
    const float ux = x_sign * std::pow(std::fabs(cph), 0.86f);
    const float uy = y_sign * std::pow(std::fabs(sph), 0.92f);

    float local_x = ux * fr.rx;
    float local_y = uy * ((sph >= 0.0f) ? fr.ry_top : fr.ry_bot);
    float relief_m = 0.0f;

    // 1. Median lingual sulcus (`sulcus medianus linguae`) along anterior 2/3 dorsal midline!
    if (sph > 0.10f && s > 0.03f && s < 0.66f) {
      const float mid_w = std::exp(-std::pow(cph / 0.16f, 2.0f)) * smoothstep01(0.03f, 0.12f, s) *
                          (1.0f - smoothstep01(0.58f, 0.66f, s)) * smoothstep01(0.10f, 0.55f, sph);
      const float sulcus_d = (0.0014f + 0.0046f * clamp01(art.longitudinal_groove_01)) * sc;
      relief_m -= sulcus_d * mid_w;
      // When tongue-rolling / longitudinal grooving is active, curl lateral borders slightly upward!
      if (art.longitudinal_groove_01 > 0.02f) {
        const float edge_curl = std::pow(std::fabs(cph), 1.8f) * smoothstep01(0.05f, 0.20f, s) *
                                (1.0f - smoothstep01(0.52f, 0.68f, s));
        local_y += 0.0048f * art.longitudinal_groove_01 * edge_curl * sc;
        local_x *= (1.0f - 0.18f * art.longitudinal_groove_01 * edge_curl);
      }
    }

    // 2. V-shaped `Sulcus terminalis` + central `Foramen caecum` dimple (`s_v = 0.65 - 0.10 * |cph|`)!
    if (sph > 0.05f && s > 0.48f && s < 0.74f) {
      const float s_term = 0.655f - 0.095f * std::fabs(cph);
      const float term_g = std::exp(-std::pow((s - s_term) / 0.022f, 2.0f)) * smoothstep01(0.05f, 0.45f, sph);
      const float caecum = std::exp(-std::pow((s - 0.655f) / 0.020f, 2.0f)) *
                           std::exp(-std::pow(cph / 0.12f, 2.0f)) * smoothstep01(0.35f, 0.80f, sph);
      relief_m -= (0.0011f * term_g + 0.0014f * caecum) * sc;
    }

    // 3. Macroglossia lateral dental scalloping impressions along molar borders!
    if (clin.macroglossia_01 > 0.04f && std::fabs(cph) > 0.76f && s > 0.14f && s < 0.62f) {
      const float border_w = smoothstep01(0.76f, 0.94f, std::fabs(cph)) *
                             smoothstep01(0.14f, 0.22f, s) * (1.0f - smoothstep01(0.54f, 0.62f, s));
      const float dent_wave = std::sin((s - 0.14f) / 0.48f * 6.0f * kPi);
      local_x -= x_sign * 0.0011f * clin.macroglossia_01 * border_w * (0.5f + 0.5f * dent_wave) * sc;
    }

    // 4. Lingua plicata (fissured tongue) — branching secondary dorsal grooves!
    if (clin.fissured_tongue_01 > 0.05f && sph > 0.25f && s > 0.08f && s < 0.60f) {
      const float fis_env = smoothstep01(0.25f, 0.65f, sph) * (1.0f - smoothstep01(0.52f, 0.60f, s)) *
                            smoothstep01(0.08f, 0.18f, s);
      const float branch = std::pow(1.0f - std::fabs(std::sin((s * 22.0f - std::fabs(cph) * 6.5f) * kPi)), 5.0f);
      const float mid_f = std::exp(-std::pow(cph / 0.10f, 2.0f));
      relief_m -= (0.0013f * mid_f + 0.00095f * branch) * clin.fissured_tongue_01 * fis_env * sc;
    }

    if (out_dorsal_relief) *out_dorsal_relief = relief_m;
    return fr.ctr + fr.lat * local_x + fr.up * (local_y + relief_m);
  }
};

/// Emits a smooth tapered 3D muscular fascicle tube with Bishop parallel transport & octahedral fiber tangents!
void emit_muscle_fascicle_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float rx_m,
    float ry_m,
    int sides,
    uint8_t mat_u8,
    uint8_t jid_a,
    uint8_t jid_b,
    float w_a,
    float end_taper = 0.42f,
    bool tendinous_ends = false);

/// Emits one sculpted 3D papilla dome + optional moat (`vallum` for circumvallate papillae!) directly on a surface frame.
void emit_papilla_dome(
    ProceduralBoneMesh& dst,
    const V3& base_p,
    const V3& surf_n,
    const V3& tang_u,
    float radius_m,
    float height_m,
    bool with_vallum_moat,
    uint8_t mat_u8,
    uint8_t ao_top,
    uint8_t jid_a,
    uint8_t jid_b,
    float w_a,
    float uv_u,
    float uv_v);

/// Computes exact signed closed-surface volume in cm^3 for a range of triangles using the divergence theorem.
float compute_mesh_volume_cm3(const ProceduralBoneMesh& m, size_t start_tri_idx, size_t end_tri_idx) noexcept;

}  // namespace oral_detail

}  // namespace bs::anatomy
