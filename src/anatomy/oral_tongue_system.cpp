// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/oral_tongue_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace {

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
  const float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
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
    bool tendinous_ends = false) {
  const size_t n = spine.size();
  if (n < 2u || sides < 4) return;

  std::vector<V3> tangs(n);
  for (size_t i = 0; i < n; ++i) {
    const V3 d = (i == 0u) ? (spine[1] - spine[0])
                           : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u]));
    tangs[i] = norm3(d);
  }
  V3 ref_up = (std::fabs(tangs[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tangs[0], ref_up));
  V3 e2 = norm3(cross3(tangs[0], e1));

  const uint32_t v_base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t i_base = dst.indices.size();

  for (size_t i = 0; i < n; ++i) {
    if (i > 0u) {
      V3 e1p = e1 - tangs[i] * dot3(e1, tangs[i]);
      if (len3(e1p) > 1e-5f) {
        e1 = norm3(e1p);
        e2 = norm3(cross3(tangs[i], e1));
      }
    }
    const float t = static_cast<float>(i) / static_cast<float>(n - 1u);
    const float belly = std::max(0.0f, std::sin(t * kPi));
    const float sc = end_taper + (1.0f - end_taper) * std::pow(belly, 0.55f);
    const uint8_t vmat = (tendinous_ends && (t < 0.14f || t > 0.86f))
                             ? static_cast<uint8_t>(BoneMaterialKind::DenseTendon)
                             : mat_u8;
    const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(158 + 70.0f * belly), 120, 238));
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float ca = std::cos(ang), sa = std::sin(ang);
      const V3 p = spine[i] + e1 * (ca * rx_m * sc) + e2 * (sa * ry_m * sc);
      const V3 nrm = norm3(e1 * (ca / std::max(1e-4f, rx_m)) + e2 * (sa / std::max(1e-4f, ry_m)));
      push_oral_vert(dst, p, nrm, vmat, ao, jid_a, jid_b, w_a, tangs[i], static_cast<float>(s) / static_cast<float>(sides), t);
    }
  }
  // End caps for watertight solid muscle fibers
  const uint32_t cap0 = push_oral_vert(
      dst, spine[0], tangs[0] * -1.0f,
      tendinous_ends ? static_cast<uint8_t>(BoneMaterialKind::DenseTendon) : mat_u8,
      152u, jid_a, jid_b, w_a, tangs[0], 0.5f, 0.0f);
  const uint32_t cap1 = push_oral_vert(
      dst, spine[n - 1u], tangs[n - 1u],
      tendinous_ends ? static_cast<uint8_t>(BoneMaterialKind::DenseTendon) : mat_u8,
      152u, jid_a, jid_b, w_a, tangs[n - 1u], 0.5f, 1.0f);

  for (size_t i = 0; i + 1u < n; ++i) {
    const uint32_t r0 = v_base + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t r1 = v_base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, r0 + static_cast<uint32_t>(s), r1 + static_cast<uint32_t>(s), r1 + sn);
      push_tri(dst, r0 + static_cast<uint32_t>(s), r1 + sn, r0 + sn);
    }
  }
  const uint32_t r_end = v_base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
  for (int s = 0; s < sides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
    push_tri(dst, cap0, v_base + sn, v_base + static_cast<uint32_t>(s));
    push_tri(dst, cap1, r_end + static_cast<uint32_t>(s), r_end + sn);
  }
  recompute_smooth_normals(dst, v_base, i_base);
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
    float uv_v) {
  const V3 n = norm3(surf_n);
  const V3 e1 = norm3(tang_u - n * dot3(tang_u, n));
  const V3 e2 = norm3(cross3(n, e1));

  constexpr int kSeg = 10;
  constexpr int kRings = 4;  // 0..1 dome, +optional 2 moat/rim rings
  const int total_rings = with_vallum_moat ? (kRings + 2) : kRings;

  const uint32_t apex_v = push_oral_vert(
      dst, base_p + n * height_m, n, mat_u8, ao_top, jid_a, jid_b, w_a, n, uv_u, uv_v);
  std::vector<uint32_t> r_starts;
  r_starts.reserve(static_cast<size_t>(total_rings));

  for (int r = 1; r <= total_rings; ++r) {
    float rr = 0.0f;
    float hh = 0.0f;
    uint8_t r_ao = ao_top;
    if (r <= kRings) {
      const float fr = static_cast<float>(r) / static_cast<float>(kRings);
      // Slight mushroom-shaped top overhang (`papilla` dome) tapering into moat base!
      rr = radius_m * (0.28f + 0.72f * std::sin(fr * 0.5f * kPi));
      hh = height_m * std::cos(fr * 0.5f * kPi) - (with_vallum_moat && r == kRings ? height_m * 0.32f : 0.0f);
      r_ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_top) - r * (with_vallum_moat ? 18 : 10), 115, 245));
    } else if (r == kRings + 1) {
      // Recessed circumvallate circular trench (`vallum` moat)
      rr = radius_m * 1.24f;
      hh = -height_m * 0.35f;
      r_ao = 112u;
    } else {
      // Raised outer annular vallum rim
      rr = radius_m * 1.56f;
      hh = height_m * 0.24f;
      r_ao = static_cast<uint8_t>(std::min(238, static_cast<int>(ao_top) - 6));
    }
    const uint32_t r0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    r_starts.push_back(r0);
    for (int s = 0; s < kSeg; ++s) {
      const float ph = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kSeg);
      const V3 rad = e1 * std::cos(ph) + e2 * std::sin(ph);
      const V3 p = base_p + rad * rr + n * hh;
      const V3 vn = norm3(n * 0.65f + rad * 0.35f);
      push_oral_vert(dst, p, vn, mat_u8, r_ao, jid_a, jid_b, w_a, n, uv_u, uv_v);
    }
  }
  const size_t i_base = dst.indices.size();
  for (int s = 0; s < kSeg; ++s) {
    push_tri(dst, apex_v, r_starts[0] + static_cast<uint32_t>(s), r_starts[0] + static_cast<uint32_t>((s + 1) % kSeg));
  }
  for (int r = 0; r + 1 < total_rings; ++r) {
    const uint32_t ra = r_starts[static_cast<size_t>(r)];
    const uint32_t rb = r_starts[static_cast<size_t>(r + 1)];
    for (int s = 0; s < kSeg; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kSeg);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + static_cast<uint32_t>(s), rb + sn);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + sn, ra + sn);
    }
  }
  recompute_smooth_normals(dst, apex_v, i_base);
}

/// Computes exact signed closed-surface volume in cm^3 for a range of triangles using the divergence theorem.
float compute_mesh_volume_cm3(const ProceduralBoneMesh& m, size_t start_tri_idx, size_t end_tri_idx) noexcept {
  double vol_m3 = 0.0;
  const size_t nv = m.positions.size() / 3u;
  for (size_t ti = start_tri_idx; ti + 2u < end_tri_idx && ti + 2u < m.indices.size(); ti += 3u) {
    const uint32_t ia = m.indices[ti], ib = m.indices[ti + 1u], ic = m.indices[ti + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const double ax = m.positions[ia * 3u], ay = m.positions[ia * 3u + 1u], az = m.positions[ia * 3u + 2u];
    const double bx = m.positions[ib * 3u], by = m.positions[ib * 3u + 1u], bz = m.positions[ib * 3u + 2u];
    const double cx = m.positions[ic * 3u], cy = m.positions[ic * 3u + 1u], cz = m.positions[ic * 3u + 2u];
    const double cross_x = by * cz - bz * cy;
    const double cross_y = bz * cx - bx * cz;
    const double cross_z = bx * cy - by * cx;
    vol_m3 += (ax * cross_x + ay * cross_y + az * cross_z) / 6.0;
  }
  return static_cast<float>(std::fabs(vol_m3) * 1.0e6);
}

}  // namespace

bool parse_tongue_articulation_preset(std::string_view name, TongueArticulationParams& out_art) noexcept {
  const std::string s = lower_slug(name);
  out_art = TongueArticulationParams{};
  if (s == "rest" || s == "neutral" || s == "closed") {
    return true;
  }
  if (s == "open_neutral" || s == "open") {
    out_art.jaw_open_01 = 0.78f;
    out_art.protrusion_01 = 0.12f;
    out_art.dorsum_arch_01 = -0.18f;
    return true;
  }
  if (s == "protrude" || s == "stick_out" || s == "ahh" || s == "clinical") {
    out_art.jaw_open_01 = 0.85f;
    out_art.protrusion_01 = 0.92f;
    out_art.tip_elevation_01 = -0.12f;
    out_art.dorsum_arch_01 = -0.22f;
    return true;
  }
  if (s == "tip_up" || s == "frenulum" || s == "ventral" || s == "elevate") {
    out_art.jaw_open_01 = 0.90f;
    out_art.protrusion_01 = 0.25f;
    out_art.tip_elevation_01 = 0.92f;
    out_art.dorsum_arch_01 = -0.15f;
    return true;
  }
  if (s == "lateral_l" || s == "left" || s == "cn12_palsy_l") {
    out_art.jaw_open_01 = 0.82f;
    out_art.protrusion_01 = 0.78f;
    out_art.lateral_deviation_01 = 0.76f;
    return true;
  }
  if (s == "lateral_r" || s == "right" || s == "cn12_palsy_r") {
    out_art.jaw_open_01 = 0.82f;
    out_art.protrusion_01 = 0.78f;
    out_art.lateral_deviation_01 = -0.76f;
    return true;
  }
  if (s == "groove" || s == "roll" || s == "trough") {
    out_art.jaw_open_01 = 0.84f;
    out_art.protrusion_01 = 0.72f;
    out_art.longitudinal_groove_01 = 0.92f;
    return true;
  }
  if (s == "velar" || s == "arch" || s == "swallow") {
    out_art.jaw_open_01 = 0.55f;
    out_art.protrusion_01 = -0.12f;
    out_art.dorsum_arch_01 = 0.85f;
    return true;
  }
  return false;
}

TongueClinicalState evaluate_tongue_clinical_state(
    const BodyGenome& genome,
    const TongueClinicalState& base_clinical,
    const physiology::SystemicDiseaseStack* disease_stack) noexcept {
  TongueClinicalState c = base_clinical;
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float age_01 = smoothstep01(45.0f, 90.0f, age_f);

  // Subtle physiologic aging: mild lingual fissuring increase & slight salivary hydration reduction in 70-95y
  c.fissured_tongue_01 = clamp01(std::max(c.fissured_tongue_01, 0.24f * age_01));
  c.hydration_01 = clamp01(c.hydration_01 - 0.14f * age_01);

  if (disease_stack != nullptr) {
    auto sev_of = [&](physiology::SystemicDiseaseKind k) -> float {
      for (size_t i = 0; i < disease_stack->count && i < physiology::kMaxSystemicDiseases; ++i) {
        if (disease_stack->items[i].kind == k) return clamp01(disease_stack->items[i].severity_01);
      }
      return 0.0f;
    };
    const float anemia = std::max(sev_of(physiology::SystemicDiseaseKind::IronDeficiencyAnemia),
                                  sev_of(physiology::SystemicDiseaseKind::VitaminB12FolateAnemia));
    const float copd = sev_of(physiology::SystemicDiseaseKind::Copd);
    const float pe   = sev_of(physiology::SystemicDiseaseKind::PulmonaryEmbolismDvt);
    const float ckd  = sev_of(physiology::SystemicDiseaseKind::ChronicKidneyDisease);
    const float hypo = sev_of(physiology::SystemicDiseaseKind::Hypothyroidism);
    const float osa  = sev_of(physiology::SystemicDiseaseKind::ObstructiveSleepApnea);

    if (anemia > 0.05f) {
      // Iron/B12 deficiency -> classic Hunter's smooth glazed atrophic glossitis (depapillated dorsum!)
      c.atrophic_glossitis_01 = clamp01(std::max(c.atrophic_glossitis_01, anemia * 0.88f));
      c.coating_01 *= (1.0f - 0.70f * anemia);
    }
    if (copd > 0.05f || pe > 0.05f) {
      // Central hypoxemia -> bluish-violet ventral/marginal lingual cyanosis!
      c.cyanosis_01 = clamp01(std::max(c.cyanosis_01, std::max(copd * 0.72f, pe * 0.65f)));
    }
    if (ckd > 0.05f) {
      // Uremic xerostomia & thick furred dorsal tongue coating
      c.hydration_01 = clamp01(c.hydration_01 - 0.38f * ckd);
      c.coating_01 = clamp01(std::max(c.coating_01, 0.28f + 0.56f * ckd));
    }
    if (hypo > 0.05f || osa > 0.05f) {
      // Myxedematous hypothyroidism / OSA -> macroglossia with lateral dental scalloping!
      c.macroglossia_01 = clamp01(std::max(c.macroglossia_01, std::max(hypo * 0.82f, osa * 0.45f)));
    }
  }
  c.coating_01 = clamp01(c.coating_01 + (1.0f - c.hydration_01) * 0.22f);
  return c;
}

OralTongueShaderUniforms evaluate_oral_tongue_shader_uniforms(const TongueClinicalState& clinical) noexcept {
  OralTongueShaderUniforms u{};
  u.oral_params = {
      clamp01(clinical.coating_01),
      clamp01(clinical.geographic_tongue_01),
      clamp01(clinical.atrophic_glossitis_01),
      clamp01(clinical.hydration_01),
  };
  u.oral_params2 = {
      clamp01(clinical.fissured_tongue_01),
      clamp01(clinical.cyanosis_01),
      clamp01(clinical.macroglossia_01),
      1.0f,
  };
  return u;
}

OralCavityLandmarks extract_oral_cavity_landmarks(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const OralTongueBuildOptions& opt) {
  OralCavityLandmarks lm{};
  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);

  const ProceduralBoneMesh* jaw = nullptr;
  const ProceduralBoneMesh* hyoid = nullptr;
  const ProceduralBoneMesh* up_teeth = nullptr;
  const ProceduralBoneMesh* lo_teeth = nullptr;
  const ProceduralBoneMesh* head = nullptr;

  for (const auto& p : skel.parts) {
    if (p.positions.empty()) continue;
    if (p.name == "Jaw") jaw = &p;
    else if (p.name == "Hyoid") hyoid = &p;
    else if (p.name == "UpperDentition16") up_teeth = &p;
    else if (p.name == "LowerDentition16") lo_teeth = &p;
    else if (p.name == "Head") head = &p;
  }

  auto bbox_of = [](const ProceduralBoneMesh& m, V3& mn, V3& mx) {
    mn = {1e9f, 1e9f, 1e9f};
    mx = {-1e9f, -1e9f, -1e9f};
    for (size_t i = 0; i + 2u < m.positions.size(); i += 3u) {
      mn.x = std::min(mn.x, m.positions[i]);      mx.x = std::max(mx.x, m.positions[i]);
      mn.y = std::min(mn.y, m.positions[i + 1u]); mx.y = std::max(mx.y, m.positions[i + 1u]);
      mn.z = std::min(mn.z, m.positions[i + 2u]); mx.z = std::max(mx.z, m.positions[i + 2u]);
    }
  };

  // Start from live facial mouth reference if provided, else derive from live cranium/jaw.
  // Never trust an unset zero-vector `tmj_pivot_ref` — always anchor TMJ on live `Jaw` condyle when unset!
  const bool has_valid_tmj_ref = opt.has_live_mouth_ref && (len3(to_v3(opt.tmj_pivot_ref)) > 0.05f);
  V3 m_ctr = opt.has_live_mouth_ref ? to_v3(opt.mouth_ctr_ref) : V3{0.0f, 0.618f * h_scale, 0.095f * h_scale};
  V3 tmj = has_valid_tmj_ref ? to_v3(opt.tmj_pivot_ref) : V3{0.0f, 0.668f * h_scale, 0.008f * h_scale};

  if (up_teeth && lo_teeth) {
    V3 umn, umx, lmn, lmx;
    bbox_of(*up_teeth, umn, umx);
    bbox_of(*lo_teeth, lmn, lmx);
    lm.found_live_dentition = true;
    lm.upper_arch_rx = std::clamp(0.5f * (umx.x - umn.x) * 0.94f, 0.020f * h_scale, 0.036f * h_scale);
    lm.upper_arch_rz = std::clamp((umx.z - umn.z) * 0.92f, 0.022f * h_scale, 0.042f * h_scale);
    lm.upper_arch_ctr = {0.5f * (umn.x + umx.x), 0.5f * (umn.y + umx.y) + 0.0045f * h_scale, umn.z + 0.003f * h_scale};

    lm.lower_arch_rx = std::clamp(0.5f * (lmx.x - lmn.x) * 0.94f, 0.018f * h_scale, 0.034f * h_scale);
    lm.lower_arch_rz = std::clamp((lmx.z - lmn.z) * 0.92f, 0.020f * h_scale, 0.040f * h_scale);
    lm.lower_arch_ctr = {0.5f * (lmn.x + lmx.x), 0.5f * (lmn.y + lmx.y) - 0.0040f * h_scale, lmn.z + 0.003f * h_scale};

    if (!opt.has_live_mouth_ref) {
      m_ctr = {0.5f * (lmn.x + lmx.x), 0.5f * (umn.y + lmx.y), std::max(umx.z, lmx.z) + 0.009f * h_scale};
    }
    lm.hard_palate_y = umx.y + 0.0095f * h_scale;
  } else {
    lm.upper_arch_ctr = {m_ctr.x, m_ctr.y + 0.009f * h_scale, m_ctr.z - 0.046f * h_scale};
    lm.lower_arch_ctr = {m_ctr.x, m_ctr.y - 0.009f * h_scale, m_ctr.z - 0.047f * h_scale};
    lm.upper_arch_rx = 0.0275f * h_scale;
    lm.upper_arch_rz = 0.0315f * h_scale;
    lm.lower_arch_rx = 0.0255f * h_scale;
    lm.lower_arch_rz = 0.0295f * h_scale;
    lm.hard_palate_y = m_ctr.y + 0.022f * h_scale;
  }

  if (jaw) {
    V3 jmn, jmx;
    bbox_of(*jaw, jmn, jmx);
    lm.found_live_jaw = true;
    if (!has_valid_tmj_ref) {
      tmj = {0.5f * (jmn.x + jmx.x), jmx.y - 0.006f * h_scale, jmn.z + 0.010f * h_scale};
    }
    // Locate exact posterior symphyseal mental spines (spinae mentales — M. genioglossus origin!)
    float best_z = 1e9f;
    V3 best_gt{0.0f, jmn.y + 0.014f * h_scale, jmx.z - 0.012f * h_scale};
    bool found_gt = false;
    for (size_t i = 0; i + 2u < jaw->positions.size(); i += 3u) {
      const float vx = jaw->positions[i];
      const float vy = jaw->positions[i + 1u];
      const float vz = jaw->positions[i + 2u];
      if (std::fabs(vx) < 0.009f * h_scale && vy > jmn.y + 0.006f * h_scale && vy < jmn.y + 0.026f * h_scale &&
          vz > jmx.z - 0.026f * h_scale) {
        if (vz < best_z) {
          best_z = vz;
          best_gt = {0.0f, vy, vz};
          found_gt = true;
        }
      }
    }
    if (found_gt) {
      lm.genial_tubercle = to_arr3(best_gt);
    } else {
      lm.genial_tubercle = {0.0f, jmn.y + 0.014f * h_scale, jmx.z - 0.012f * h_scale};
    }
  } else {
    lm.genial_tubercle = {m_ctr.x, m_ctr.y - 0.026f * h_scale, m_ctr.z - 0.024f * h_scale};
  }

  if (hyoid) {
    V3 hmn, hmx;
    bbox_of(*hyoid, hmn, hmx);
    lm.found_live_hyoid = true;
    lm.hyoid_body = {0.5f * (hmn.x + hmx.x), 0.5f * (hmn.y + hmx.y), hmx.z - 0.004f * h_scale};
    lm.hyoid_cornu_l = {hmx.x - 0.002f * h_scale, hmx.y - 0.003f * h_scale, hmn.z + 0.006f * h_scale};
    lm.hyoid_cornu_r = {hmn.x + 0.002f * h_scale, hmx.y - 0.003f * h_scale, hmn.z + 0.006f * h_scale};
  } else {
    lm.hyoid_body = {m_ctr.x, m_ctr.y - 0.068f * h_scale, m_ctr.z - 0.072f * h_scale};
    lm.hyoid_cornu_l = {m_ctr.x + 0.021f * h_scale, m_ctr.y - 0.060f * h_scale, m_ctr.z - 0.090f * h_scale};
    lm.hyoid_cornu_r = {m_ctr.x - 0.021f * h_scale, m_ctr.y - 0.060f * h_scale, m_ctr.z - 0.090f * h_scale};
  }

  // Bilateral temporal styloid processes (inferior petrous base, ~14 mm medial/inferior to TMJ)
  float sty_x = 0.041f * h_scale;
  float sty_y = tmj.y - 0.018f * h_scale;
  float sty_z = tmj.z - 0.010f * h_scale;
  if (head) {
    V3 hmn, hmx;
    bbox_of(*head, hmn, hmx);
    sty_x = std::clamp(0.28f * (hmx.x - hmn.x), 0.036f * h_scale, 0.048f * h_scale);
  }
  lm.styloid_l = {sty_x, sty_y, sty_z};
  lm.styloid_r = {-sty_x, sty_y, sty_z};
  lm.mouth_ctr = to_arr3(m_ctr);
  lm.tmj_pivot = to_arr3(tmj);
  return lm;
}

OralTongueBuildResult attach_oral_tongue_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const OralTongueBuildOptions& opt) {
  OralTongueBuildResult res{};

  // Remove any previous `Oral_*` layers cleanly before rebuilding
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Oral_", 0) == 0;
  });

  const TongueClinicalState clin = evaluate_tongue_clinical_state(genome, opt.clinical, opt.disease_stack);
  res.shader = evaluate_oral_tongue_shader_uniforms(clin);
  res.landmarks = extract_oral_cavity_landmarks(skel, genome, opt);
  const auto& lm = res.landmarks;

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const float sex_scale = (genome.sex == BiologicalSex::Male) ? 1.045f : 0.965f;
  const float macro_scale = 1.0f + 0.14f * clamp01(clin.macroglossia_01);
  const float jaw_rot = (opt.jaw_rot_rad_ref > 1e-4f)
                            ? opt.jaw_rot_rad_ref
                            : (clamp01(opt.articulation.jaw_open_01) * (15.5f * kPi / 180.0f));

  // Exact Kier & Smith (1985) constant-volume hydrostat scaling factors: lambda_s * lambda_x * lambda_y == 1.0!
  const float prot = clampf(opt.articulation.protrusion_01, -0.35f, 1.0f);
  const float d_arch = clampf(opt.articulation.dorsum_arch_01, -1.0f, 1.0f);
  const float lambda_s = std::clamp(1.0f + 0.34f * std::max(0.0f, prot) + 0.16f * std::min(0.0f, prot), 0.84f, 1.38f);
  const float lambda_x = (1.0f / std::sqrt(lambda_s)) * (1.0f - 0.08f * d_arch);
  const float lambda_y = 1.0f / std::max(0.25f, lambda_s * lambda_x);

  // Position oral tongue resting origin cleanly inside the live mandibular dental arch!
  const float z_lo_front = lm.lower_arch_ctr[2] + lm.lower_arch_rz;
  const V3 tongue_origin{
      lm.lower_arch_ctr[0],
      lm.lower_arch_ctr[1] + 0.0025f * h_scale,
      z_lo_front - 0.0325f * h_scale * sex_scale,
  };

  HydrostatTongueField field{};
  field.root_origin = tongue_origin;
  field.tmj_pivot = to_v3(lm.tmj_pivot);
  field.h_scale = h_scale;
  field.sex_scale = sex_scale;
  field.macro_scale = macro_scale;
  field.jaw_rot_rad = jaw_rot;
  field.lambda_s = lambda_s;
  field.lambda_x = lambda_x;
  field.lambda_y = lambda_y;
  field.art = opt.articulation;
  field.clin = clin;

  // Measure anatomical length & max width for clinical audit telemetry
  {
    float arc_m = 0.0f;
    float max_w = 0.0f;
    V3 prev = field.eval_frame(0.0f).ctr;
    for (int k = 1; k <= 32; ++k) {
      const float s = static_cast<float>(k) / 32.0f;
      const auto fr = field.eval_frame(s);
      arc_m += len3(fr.ctr - prev);
      max_w = std::max(max_w, fr.rx * 2.0f);
      prev = fr.ctr;
    }
    res.tongue_length_mm = arc_m * 1000.0f;
    res.tongue_max_width_mm = max_w * 1000.0f;
  }

  const uint8_t j_cran = static_cast<uint8_t>(RigJointId::Cranium);
  const uint8_t j_mand = static_cast<uint8_t>(RigJointId::Mandible);
  const uint8_t j_cerv = static_cast<uint8_t>(RigJointId::Cervical);
  const uint8_t m_dors = static_cast<uint8_t>(BoneMaterialKind::TongueDorsumMucosa);
  const uint8_t m_vent = static_cast<uint8_t>(BoneMaterialKind::TongueVentralMucosa);
  const uint8_t m_pal  = static_cast<uint8_t>(BoneMaterialKind::OralPalateGingiva);
  const uint8_t m_sal  = static_cast<uint8_t>(BoneMaterialKind::SalivaryGlandParenchyma);
  const uint8_t m_mus  = static_cast<uint8_t>(BoneMaterialKind::SkeletalMuscleBelly);
  const uint8_t m_tend = static_cast<uint8_t>(BoneMaterialKind::DenseTendon);

  // ============================================================================================
  // 1. `Oral_TongueBody` — 48x64 Sculpted Tongue, 3D Papillae, Frenulum & Plicae Fimbriatae
  // ============================================================================================
  if (opt.include_tongue_body) {
    ProceduralBoneMesh tongue{};
    tongue.fma_id = "FMA54640";
    tongue.name = "Oral_TongueBody";
    tongue.material = BoneMaterialKind::TongueDorsumMucosa;
    tongue.hounsfield_units = 45.0f;

    constexpr int kS = 48;    // Longitudinal rings (apex -> pharyngeal root)
    constexpr int kPhi = 64;  // Circumferential samples around dorsum & ventral blade
    const uint32_t body_v0 = 0u;
    const size_t body_i0 = 0u;

    const auto fr_apex = field.eval_frame_with_basis(0.0f);
    const uint32_t apex_idx = push_oral_vert(
        tongue, fr_apex.ctr - fr_apex.tang * (0.0018f * h_scale), fr_apex.tang * -1.0f,
        m_dors, 232u, j_mand, j_cerv, 1.0f, fr_apex.tang, 0.5f, 0.0f);

    std::vector<uint32_t> ring_v0;
    ring_v0.reserve(kS);
    for (int is = 1; is <= kS; ++is) {
      const float s = static_cast<float>(is) / static_cast<float>(kS + 1);
      const auto fr = field.eval_frame_with_basis(s);
      const uint32_t r0 = static_cast<uint32_t>(tongue.positions.size() / 3u);
      ring_v0.push_back(r0);
      for (int ip = 0; ip < kPhi; ++ip) {
        const float phi = 2.0f * kPi * static_cast<float>(ip) / static_cast<float>(kPhi);
        const float cph = std::cos(phi);
        const float sph = std::sin(phi);
        float rel_m = 0.0f;
        const V3 p = field.eval_surface_point(s, phi, &rel_m);
        const V3 n_approx = norm3(fr.lat * cph + fr.up * sph);
        // Ventral anterior mucosa exposes thin glistening epithelium + blue deep lingual veins!
        const bool is_ventral = (sph < -0.18f && s < 0.62f);
        const uint8_t vmat = is_ventral ? m_vent : m_dors;
        // Subtle crevice AO along median sulcus, sulcus terminalis, and deep posterior root
        float ao_f = 0.88f - 0.16f * smoothstep01(0.68f, 1.0f, s) + clampf(rel_m / (0.0035f * h_scale), -0.34f, 0.06f);
        if (is_ventral) ao_f *= 0.90f;
        const uint8_t ao_u8 = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), 96L, 248L));
        const float u_uv = 0.5f + 0.5f * cph;
        push_oral_vert(tongue, p, n_approx, vmat, ao_u8, j_mand, j_cerv, fr.jaw_w, fr.tang, u_uv, s);
      }
    }

    const auto fr_root = field.eval_frame_with_basis(1.0f);
    const uint32_t root_idx = push_oral_vert(
        tongue, fr_root.ctr + fr_root.tang * (0.0020f * h_scale), fr_root.tang,
        m_dors, 148u, j_mand, j_cerv, fr_root.jaw_w, fr_root.tang, 0.5f, 1.0f);

    // Connect apex fan -> intermediate rings -> pharyngeal root fan (outward CCW winding!)
    for (int ip = 0; ip < kPhi; ++ip) {
      const uint32_t ipn = static_cast<uint32_t>((ip + 1) % kPhi);
      push_tri(tongue, apex_idx, ring_v0[0] + static_cast<uint32_t>(ip), ring_v0[0] + ipn);
    }
    for (int is = 0; is + 1 < kS; ++is) {
      const uint32_t ra = ring_v0[static_cast<size_t>(is)];
      const uint32_t rb = ring_v0[static_cast<size_t>(is + 1)];
      for (int ip = 0; ip < kPhi; ++ip) {
        const uint32_t ipn = static_cast<uint32_t>((ip + 1) % kPhi);
        push_tri(tongue, ra + static_cast<uint32_t>(ip), rb + static_cast<uint32_t>(ip), rb + ipn);
        push_tri(tongue, ra + static_cast<uint32_t>(ip), rb + ipn, ra + ipn);
      }
    }
    const uint32_t r_last = ring_v0.back();
    for (int ip = 0; ip < kPhi; ++ip) {
      const uint32_t ipn = static_cast<uint32_t>((ip + 1) % kPhi);
      push_tri(tongue, r_last + static_cast<uint32_t>(ip), root_idx, r_last + ipn);
    }

    // Measure exact closed muscular-hydrostat tongue body volume BEFORE adding surface papillae or cutaway!
    const size_t body_i_end = tongue.indices.size();
    res.tongue_volume_cm3 = compute_mesh_volume_cm3(tongue, body_i0, body_i_end);
    recompute_smooth_normals(tongue, body_v0, body_i0);

    // Optional sagittal cutaway mode: cleanly slice Right half (`x < -0.001 m`) of the outer tongue mucosa
    // to reveal the internal 3D intrinsic/extrinsic hydrostat fibers & fibrous septum!
    if (opt.sagittal_cutaway_mode) {
      std::vector<uint32_t> keep;
      keep.reserve(tongue.indices.size() / 2u);
      for (size_t ti = 0; ti + 2u < tongue.indices.size(); ti += 3u) {
        const uint32_t a = tongue.indices[ti], b = tongue.indices[ti + 1u], c = tongue.indices[ti + 2u];
        const float xc = (tongue.positions[a * 3u] + tongue.positions[b * 3u] + tongue.positions[c * 3u]) / 3.0f;
        if (xc >= -0.0008f * h_scale) {
          keep.push_back(a); keep.push_back(b); keep.push_back(c);
        }
      }
      tongue.indices.swap(keep);
    }

    // Helper: evaluate exact local surface normal on tongue dorsum/border by finite differences
    auto eval_surf_nrm = [&](float s, float phi) -> V3 {
      const V3 p0 = field.eval_surface_point(s, phi);
      const V3 ps = field.eval_surface_point(std::min(0.99f, s + 0.006f), phi);
      const V3 pp = field.eval_surface_point(s, phi + 0.03f);
      return norm3(cross3(pp - p0, ps - p0));
    };

    const float pap_atrophy = 1.0f - 0.82f * clamp01(clin.atrophic_glossitis_01);

    // 1A. 9 Sculpted 3D `Papillae vallatae` (Circumvallate Papillae w/ Circular Vallum Moats in V-Chevron!)
    for (int k = -4; k <= 4; ++k) {
      const float fk = static_cast<float>(k) / 4.0f;  // [-1..+1]
      const float ak = std::fabs(fk);
      const float s_v = 0.618f - 0.088f * ak;
      const float phi_v = 0.5f * kPi - fk * 0.96f;  // Spread across dorsum chevron
      const V3 bp = field.eval_surface_point(s_v, phi_v);
      if (opt.sagittal_cutaway_mode && bp.x < -0.0005f * h_scale) continue;
      const V3 sn = eval_surf_nrm(s_v, phi_v);
      const auto fr = field.eval_frame_with_basis(s_v);
      const float rad = (0.00105f - 0.00014f * ak) * h_scale;
      const float ht  = (0.00062f + 0.00012f * (1.0f - ak)) * h_scale * (0.45f + 0.55f * pap_atrophy);
      emit_papilla_dome(
          tongue, bp - sn * (0.00018f * h_scale), sn, fr.tang, rad, ht, true,
          m_dors, 224u, j_mand, j_cerv, fr.jaw_w, 0.5f + 0.5f * std::cos(phi_v), s_v);
      ++res.papillae_vallatae_count;
    }

    // 1B. 48 Sculpted 3D Anterior `Papillae fungiformes` (Vascular Mushroom Domes on Apex & Lateral Margins!)
    constexpr int kFungiCount = 48;
    for (int fi = 0; fi < kFungiCount; ++fi) {
      const uint32_t seed = 0xF061u + static_cast<uint32_t>(fi * 2654435761u);
      // Concentrated preferentially near apex (`s = 0.04..0.44`) & anterolateral borders!
      const float u_s = rand01(seed + 1u);
      const float s_f = 0.035f + 0.44f * std::pow(u_s, 1.25f);
      const float side = (fi & 1) ? 1.0f : -1.0f;
      const float lat_bias = 0.16f + 0.82f * std::pow(rand01(seed + 2u), 0.72f);
      const float phi_f = 0.5f * kPi - side * lat_bias * 1.18f;
      const V3 bp = field.eval_surface_point(s_f, phi_f);
      if (opt.sagittal_cutaway_mode && bp.x < -0.0005f * h_scale) continue;
      const V3 sn = eval_surf_nrm(s_f, phi_f);
      const auto fr = field.eval_frame_with_basis(s_f);
      const float rad = (0.00036f + 0.00014f * rand01(seed + 3u)) * h_scale;
      const float ht  = (0.00026f + 0.00010f * rand01(seed + 4u)) * h_scale * pap_atrophy;
      emit_papilla_dome(
          tongue, bp - sn * (0.00008f * h_scale), sn, fr.tang, rad, std::max(0.00005f * h_scale, ht), false,
          m_dors, 240u, j_mand, j_cerv, fr.jaw_w, 0.5f + 0.5f * std::cos(phi_f), s_f);
      ++res.papillae_fungiformes_count;
    }

    // 1C. 12 Bilateral Vertical `Papillae foliatae` Ridges (6 Left + 6 Right along Posterolateral Margin!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      if (opt.sagittal_cutaway_mode && side < 0.0f) continue;
      for (int ri = 0; ri < 6; ++ri) {
        const float s_r = 0.535f + static_cast<float>(ri) * 0.019f;
        const auto fr = field.eval_frame_with_basis(s_r);
        std::vector<V3> ridge_pts;
        ridge_pts.reserve(6u);
        for (int k = 0; k < 6; ++k) {
          const float fk = static_cast<float>(k) / 5.0f;
          const float phi_r = (side > 0.0f) ? (-0.28f + fk * 0.72f) : (kPi + 0.28f - fk * 0.72f);
          const V3 sp = field.eval_surface_point(s_r, phi_r);
          const V3 sn = eval_surf_nrm(s_r, phi_r);
          ridge_pts.push_back(sp + sn * (0.00028f * h_scale * std::sin(fk * kPi)));
        }
        emit_muscle_fascicle_tube(
            tongue, ridge_pts, 0.00048f * h_scale, 0.00038f * h_scale, 6,
            m_dors, j_mand, j_cerv, fr.jaw_w, 0.25f, false);
        ++res.papillae_foliatae_ridges;
      }
    }

    // 1D. 20 Pharyngeal `Folliculi linguales` (Cobblestone Lingual Tonsil Nodules on Posterior 1/3!)
    for (int li = 0; li < 20; ++li) {
      const uint32_t seed = 0x7051u + static_cast<uint32_t>(li * 374761393u);
      const float s_l = 0.695f + 0.215f * rand01(seed + 1u);
      const float phi_l = 0.5f * kPi + (rand01(seed + 2u) * 2.0f - 1.0f) * 0.95f;
      const V3 bp = field.eval_surface_point(s_l, phi_l);
      if (opt.sagittal_cutaway_mode && bp.x < -0.0005f * h_scale) continue;
      const V3 sn = eval_surf_nrm(s_l, phi_l);
      const auto fr = field.eval_frame_with_basis(s_l);
      const float rad = (0.00145f + 0.00055f * rand01(seed + 3u)) * h_scale;
      const float ht  = (0.00075f + 0.00030f * rand01(seed + 4u)) * h_scale;
      emit_papilla_dome(
          tongue, bp - sn * (0.00022f * h_scale), sn, fr.tang, rad, ht, false,
          static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt), 205u, j_mand, j_cerv, fr.jaw_w,
          0.5f + 0.5f * std::cos(phi_l), s_l);
    }

    // 1E. Sculpted 3D `Frenulum linguae` (Dynamic Ventral Midline Web Tethering Tongue to Oral Floor!)
    {
      constexpr int kFU = 12, kFV = 6;
      const uint32_t fr_v0 = static_cast<uint32_t>(tongue.positions.size() / 3u);
      const size_t fr_i0 = tongue.indices.size();
      V3 floor_anchor{lm.lower_arch_ctr[0], lm.lower_arch_ctr[1] - 0.0085f * h_scale, z_lo_front - 0.0085f * h_scale};
      if (jaw_rot > 1e-4f) floor_anchor = rotate_around_x(floor_anchor, to_v3(lm.tmj_pivot), jaw_rot);

      for (int iu = 0; iu <= kFU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kFU);  // 0 anterior free margin -> 1 posterior floor base
        const float s_top = 0.14f + 0.30f * u;
        const V3 p_top = field.eval_surface_point(s_top, 1.5f * kPi);
        const V3 p_bot = floor_anchor + V3{0.0f, -0.0012f * u * h_scale, -0.0175f * u * h_scale};
        // Slight crescentic anterior concavity along the free leading edge of the frenulum!
        for (int iv = 0; iv <= kFV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kFV);  // 0 tongue ventral -> 1 oral floor
          const float bow_z = -0.0024f * (1.0f - u) * std::sin(v * kPi) * h_scale;
          const V3 mid = p_top * (1.0f - v) + p_bot * v + V3{0.0f, 0.0f, bow_z};
          const float half_th = (0.00055f + 0.00075f * u + 0.00060f * v) * h_scale;
          // Emit thin bilateral ridge wall (L & R faces)
          push_oral_vert(tongue, mid + V3{half_th, 0.0f, 0.0f}, V3{1.0f, 0.0f, 0.0f},
                         m_vent, 206u, j_mand, j_cerv, 1.0f, V3{0.0f, 1.0f, 0.0f}, 0.52f, 0.15f + 0.30f * u);
          push_oral_vert(tongue, mid - V3{half_th, 0.0f, 0.0f}, V3{-1.0f, 0.0f, 0.0f},
                         m_vent, 206u, j_mand, j_cerv, 1.0f, V3{0.0f, 1.0f, 0.0f}, 0.48f, 0.15f + 0.30f * u);
        }
      }
      const int stride = (kFV + 1) * 2;
      for (int iu = 0; iu < kFU; ++iu) {
        for (int iv = 0; iv < kFV; ++iv) {
          const uint32_t r00 = fr_v0 + static_cast<uint32_t>(iu * stride + iv * 2);
          const uint32_t r01 = fr_v0 + static_cast<uint32_t>(iu * stride + (iv + 1) * 2);
          const uint32_t r10 = fr_v0 + static_cast<uint32_t>((iu + 1) * stride + iv * 2);
          const uint32_t r11 = fr_v0 + static_cast<uint32_t>((iu + 1) * stride + (iv + 1) * 2);
          // Left (+X) face
          push_tri(tongue, r00, r10, r11);
          push_tri(tongue, r00, r11, r01);
          // Right (-X) face
          push_tri(tongue, r00 + 1u, r11 + 1u, r10 + 1u);
          push_tri(tongue, r00 + 1u, r01 + 1u, r11 + 1u);
        }
      }
      // Stitch smooth rounded leading anterior crest (`iu == 0`)!
      for (int iv = 0; iv < kFV; ++iv) {
        const uint32_t aL = fr_v0 + static_cast<uint32_t>(iv * 2);
        const uint32_t bL = fr_v0 + static_cast<uint32_t>((iv + 1) * 2);
        push_tri(tongue, aL, bL, bL + 1u);
        push_tri(tongue, aL, bL + 1u, aL + 1u);
      }
      recompute_smooth_normals(tongue, fr_v0, fr_i0);
    }

    // 1F. Bilateral `Plicae fimbriatae` (Fringed Ventral Mucosal Folds Flanking the Frenulum!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      if (opt.sagittal_cutaway_mode && side < 0.0f) continue;
      std::vector<V3> fimb_pts;
      fimb_pts.reserve(10u);
      for (int k = 0; k < 10; ++k) {
        const float fk = static_cast<float>(k) / 9.0f;
        const float s_f = 0.10f + 0.34f * fk;
        const float phi_f = 1.5f * kPi + side * (0.24f + 0.28f * fk);
        const V3 sp = field.eval_surface_point(s_f, phi_f);
        const auto fr = field.eval_frame_with_basis(s_f);
        // Delicate serrated fringe undulations along the ventral plica!
        const float frill = (0.00055f + 0.00028f * std::sin(fk * 5.0f * kPi)) * h_scale;
        fimb_pts.push_back(sp - fr.up * frill);
      }
      emit_muscle_fascicle_tube(
          tongue, fimb_pts, 0.00062f * h_scale, 0.00042f * h_scale, 6,
          m_vent, j_mand, j_cerv, 1.0f, 0.28f, false);
    }

    res.total_vertices_added += tongue.positions.size() / 3u;
    res.total_triangles_added += tongue.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(tongue));
  }

  // ============================================================================================
  // 2. `Oral_TongueIntrinsicMuscles` — 4 Paired Muscular-Hydrostat Intrinsic Muscles + Septum!
  // ============================================================================================
  if (opt.include_intrinsic_muscles) {
    ProceduralBoneMesh intr{};
    intr.fma_id = "FMA46690";
    intr.name = "Oral_TongueIntrinsicMuscles";
    intr.material = BoneMaterialKind::SkeletalMuscleBelly;
    intr.hounsfield_units = 52.0f;

    // 2A. M. longitudinalis superior (5 parallel dorsal submucosal ribbons curling apex upward)
    for (int lane = -2; lane <= 2; ++lane) {
      const float fl = static_cast<float>(lane) / 2.4f;
      std::vector<V3> sp;
      sp.reserve(14u);
      for (int k = 0; k <= 13; ++k) {
        const float s = 0.04f + 0.84f * (static_cast<float>(k) / 13.0f);
        const auto fr = field.eval_frame_with_basis(s);
        sp.push_back(fr.ctr + fr.lat * (fl * fr.rx * 0.62f) + fr.up * (fr.ry_top * 0.68f));
      }
      emit_muscle_fascicle_tube(intr, sp, 0.0021f * h_scale, 0.0012f * h_scale, 6, m_mus, j_mand, j_cerv, 0.85f, 0.35f, false);
    }
    ++res.muscles_built;

    // 2B. M. longitudinalis inferior (bilateral paired ventral cylindrical bundles)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      std::vector<V3> sp;
      sp.reserve(12u);
      for (int k = 0; k <= 11; ++k) {
        const float s = 0.08f + 0.72f * (static_cast<float>(k) / 11.0f);
        const auto fr = field.eval_frame_with_basis(s);
        sp.push_back(fr.ctr + fr.lat * (side * fr.rx * 0.42f) - fr.up * (fr.ry_bot * 0.46f));
      }
      emit_muscle_fascicle_tube(intr, sp, 0.0026f * h_scale, 0.0021f * h_scale, 8, m_mus, j_mand, j_cerv, 0.90f, 0.35f, false);
    }
    ++res.muscles_built;

    // 2C. M. transversus linguae (10 paired L/R transverse bands radiating horizontally from midline Septum linguae!)
    for (int ti = 0; ti < 10; ++ti) {
      const float s = 0.12f + 0.62f * (static_cast<float>(ti) / 9.0f);
      const auto fr = field.eval_frame_with_basis(s);
      for (int si = 0; si < 2; ++si) {
        const float side = (si == 0) ? 1.0f : -1.0f;
        std::vector<V3> sp;
        for (int k = 0; k <= 5; ++k) {
          const float u = static_cast<float>(k) / 5.0f;
          sp.push_back(fr.ctr + fr.lat * (side * fr.rx * (0.04f + 0.74f * u)) + fr.up * (fr.ry_top * 0.14f));
        }
        emit_muscle_fascicle_tube(intr, sp, 0.0014f * h_scale, 0.0011f * h_scale, 6, m_mus, j_mand, j_cerv, fr.jaw_w, 0.40f, false);
      }
    }
    ++res.muscles_built;

    // 2D. M. verticalis linguae (8 paired L/R vertical muscular pillars flattening/widening anterior tongue!)
    for (int vi = 0; vi < 8; ++vi) {
      const float s = 0.14f + 0.48f * (static_cast<float>(vi) / 7.0f);
      const auto fr = field.eval_frame_with_basis(s);
      for (int si = 0; si < 2; ++si) {
        const float side = (si == 0) ? 1.0f : -1.0f;
        std::vector<V3> sp;
        for (int k = 0; k <= 4; ++k) {
          const float u = static_cast<float>(k) / 4.0f;
          const float y_off = -fr.ry_bot * 0.64f + (fr.ry_bot * 0.64f + fr.ry_top * 0.64f) * u;
          sp.push_back(fr.ctr + fr.lat * (side * fr.rx * 0.56f) + fr.up * y_off);
        }
        emit_muscle_fascicle_tube(intr, sp, 0.0012f * h_scale, 0.0012f * h_scale, 6, m_mus, j_mand, j_cerv, fr.jaw_w, 0.45f, false);
      }
    }
    ++res.muscles_built;

    // 2E. Central Fibrous `Septum linguae` (midline sagittal aponeurotic sheet separating L/R halves!)
    {
      constexpr int kSU = 16, kSV = 5;
      const uint32_t sv0 = static_cast<uint32_t>(intr.positions.size() / 3u);
      const size_t si0 = intr.indices.size();
      for (int iu = 0; iu <= kSU; ++iu) {
        const float s = 0.08f + 0.78f * (static_cast<float>(iu) / static_cast<float>(kSU));
        const auto fr = field.eval_frame_with_basis(s);
        for (int iv = 0; iv <= kSV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kSV);
          const float yo = -fr.ry_bot * 0.66f + (fr.ry_bot * 0.66f + fr.ry_top * 0.68f) * v;
          const V3 p = fr.ctr + fr.up * yo;
          const float half_th = 0.00055f * h_scale;
          push_oral_vert(intr, p + fr.lat * half_th, fr.lat, m_tend, 226u, j_mand, j_cerv, fr.jaw_w, fr.tang, v, s);
          push_oral_vert(intr, p - fr.lat * half_th, fr.lat * -1.0f, m_tend, 226u, j_mand, j_cerv, fr.jaw_w, fr.tang, v, s);
        }
      }
      const int stride = (kSV + 1) * 2;
      for (int iu = 0; iu < kSU; ++iu) {
        for (int iv = 0; iv < kSV; ++iv) {
          const uint32_t r00 = sv0 + static_cast<uint32_t>(iu * stride + iv * 2);
          const uint32_t r01 = sv0 + static_cast<uint32_t>(iu * stride + (iv + 1) * 2);
          const uint32_t r10 = sv0 + static_cast<uint32_t>((iu + 1) * stride + iv * 2);
          const uint32_t r11 = sv0 + static_cast<uint32_t>((iu + 1) * stride + (iv + 1) * 2);
          push_tri(intr, r00, r10, r11); push_tri(intr, r00, r11, r01);
          push_tri(intr, r00 + 1u, r11 + 1u, r10 + 1u); push_tri(intr, r00 + 1u, r01 + 1u, r11 + 1u);
        }
      }
      recompute_smooth_normals(intr, sv0, si0);
    }

    res.total_vertices_added += intr.positions.size() / 3u;
    res.total_triangles_added += intr.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(intr));
  }

  // ============================================================================================
  // 3. `Oral_TongueExtrinsicMuscles` — 4 Extrinsic Tongue Muscles + Geniohyoid & Mylohyoid Sling
  //    (Anchored 1:1 to Live CT Mental Spines, Live Hyoid Bone, and Temporal Styloid Processes!)
  // ============================================================================================
  if (opt.include_extrinsic_muscles) {
    ProceduralBoneMesh extr{};
    extr.fma_id = "FMA46689";
    extr.name = "Oral_TongueExtrinsicMuscles";
    extr.material = BoneMaterialKind::SkeletalMuscleBelly;
    extr.hounsfield_units = 54.0f;

    V3 gt_live = to_v3(lm.genial_tubercle);
    if (jaw_rot > 1e-4f) gt_live = rotate_around_x(gt_live, to_v3(lm.tmj_pivot), jaw_rot);
    const V3 hy_body = to_v3(lm.hyoid_body);
    const V3 hy_l = to_v3(lm.hyoid_cornu_l);
    const V3 hy_r = to_v3(lm.hyoid_cornu_r);
    const V3 sty_l = to_v3(lm.styloid_l);
    const V3 sty_r = to_v3(lm.styloid_r);

    // 3A. M. genioglossus (L & R, iconic 7-ray fan radiating from live mandibular mental spines -> tongue & hyoid!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 orig = gt_live + V3{side * 0.0022f * h_scale, 0.0018f * h_scale, -0.0005f * h_scale};
      if (si == 0) res.genioglossus_anchor_err_mm = len3(orig - gt_live) * 1000.0f;
      for (int ray = 0; ray < 7; ++ray) {
        const float fr_ray = static_cast<float>(ray) / 6.0f;
        const float s_dst = 0.16f + 0.78f * fr_ray;
        const auto tf = field.eval_frame_with_basis(s_dst);
        const V3 dst = (ray == 6)
                           ? (hy_body + V3{side * 0.0040f * h_scale, 0.0032f * h_scale, 0.0015f * h_scale})
                           : (tf.ctr + tf.lat * (side * tf.rx * 0.24f) + tf.up * (tf.ry_top * 0.35f));
        std::vector<V3> sp;
        sp.reserve(7u);
        for (int k = 0; k <= 6; ++k) {
          const float u = static_cast<float>(k) / 6.0f;
          const V3 p = orig * (1.0f - u) + dst * u + V3{0.0f, 0.0032f * std::sin(u * kPi) * (1.0f - fr_ray) * h_scale, 0.0f};
          sp.push_back(p);
        }
        emit_muscle_fascicle_tube(
            extr, sp, 0.0022f * h_scale, 0.0016f * h_scale, 6,
            m_mus, j_mand, j_cerv, 1.0f - 0.55f * fr_ray, 0.42f, true);
      }
    }
    ++res.muscles_built;

    // 3B. M. hyoglossus (L & R, 4-strip quadrilateral sheet ascending from live Hyoid greater cornu -> lateral tongue!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 cornu = (si == 0) ? hy_l : hy_r;
      for (int bi = 0; bi < 4; ++bi) {
        const float fb = static_cast<float>(bi) / 3.0f;
        const V3 orig = hy_body * (1.0f - fb) + cornu * fb + V3{side * 0.0045f * (1.0f - fb) * h_scale, 0.002f * h_scale, 0.0f};
        if (si == 0 && bi == 0) res.hyoglossus_anchor_err_mm = len3(orig - hy_body) * 1000.0f;
        const float s_dst = 0.36f + 0.38f * fb;
        const auto tf = field.eval_frame_with_basis(s_dst);
        const V3 dst = tf.ctr + tf.lat * (side * tf.rx * 0.72f) - tf.up * (tf.ry_bot * 0.15f);
        std::vector<V3> sp;
        for (int k = 0; k <= 5; ++k) {
          const float u = static_cast<float>(k) / 5.0f;
          sp.push_back(orig * (1.0f - u) + dst * u + V3{side * 0.0020f * std::sin(u * kPi) * h_scale, 0.0f, 0.0f});
        }
        emit_muscle_fascicle_tube(
            extr, sp, 0.0020f * h_scale, 0.0013f * h_scale, 6,
            m_mus, j_cerv, j_mand, 0.55f, 0.45f, true);
      }
    }
    ++res.muscles_built;

    // 3C. M. styloglossus (L & R, graceful curved retractor/elevator from temporal styloid process -> lateral tongue!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 orig = (si == 0) ? sty_l : sty_r;
      const auto tf_mid = field.eval_frame_with_basis(0.56f);
      const auto tf_ant = field.eval_frame_with_basis(0.28f);
      const V3 p1 = tf_mid.ctr + tf_mid.lat * (side * tf_mid.rx * 0.85f) + tf_mid.up * (tf_mid.ry_top * 0.10f);
      const V3 p2 = tf_ant.ctr + tf_ant.lat * (side * tf_ant.rx * 0.76f) - tf_ant.up * (tf_ant.ry_bot * 0.10f);
      std::vector<V3> sp;
      for (int k = 0; k <= 8; ++k) {
        const float u = static_cast<float>(k) / 8.0f;
        const float om = 1.0f - u;
        sp.push_back(orig * (om * om) + p1 * (2.0f * om * u) + p2 * (u * u));
      }
      emit_muscle_fascicle_tube(
          extr, sp, 0.0024f * h_scale, 0.0017f * h_scale, 8,
          m_mus, j_cran, j_mand, 0.55f, 0.36f, true);
    }
    ++res.muscles_built;

    // 3D. M. palatoglossus (L & R, anterior faucial pillar muscular arch descending from soft palate -> posterolateral tongue!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 pal_top{side * 0.011f * h_scale, lm.hard_palate_y - 0.004f * h_scale, lm.upper_arch_ctr[2] - 0.015f * h_scale};
      const auto tf_pg = field.eval_frame_with_basis(0.62f);
      const V3 dst = tf_pg.ctr + tf_pg.lat * (side * tf_pg.rx * 0.84f);
      const V3 ctrl{side * 0.025f * h_scale, 0.5f * (pal_top.y + dst.y) + 0.003f * h_scale, 0.5f * (pal_top.z + dst.z)};
      std::vector<V3> sp;
      for (int k = 0; k <= 7; ++k) {
        const float u = static_cast<float>(k) / 7.0f;
        const float om = 1.0f - u;
        sp.push_back(pal_top * (om * om) + ctrl * (2.0f * om * u) + dst * (u * u));
      }
      emit_muscle_fascicle_tube(
          extr, sp, 0.0018f * h_scale, 0.0014f * h_scale, 6,
          m_mus, j_cran, j_mand, 0.65f, 0.42f, false);
    }
    ++res.muscles_built;

    // 3E. M. geniohyoideus (paired midline floor rope: inferior mental spine -> live Hyoid body!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 orig = gt_live + V3{side * 0.0034f * h_scale, -0.0032f * h_scale, -0.0010f * h_scale};
      const V3 dst  = hy_body + V3{side * 0.0046f * h_scale, -0.0012f * h_scale,  0.0015f * h_scale};
      std::vector<V3> sp;
      for (int k = 0; k <= 5; ++k) {
        const float u = static_cast<float>(k) / 5.0f;
        sp.push_back(orig * (1.0f - u) + dst * u);
      }
      emit_muscle_fascicle_tube(
          extr, sp, 0.0034f * h_scale, 0.0024f * h_scale, 8,
          m_mus, j_mand, j_cerv, 0.60f, 0.55f, true);
    }
    ++res.muscles_built;

    // 3F. M. mylohyoideus (Oral Diaphragm Hammock spanning L/R mandibular mylohyoid lines to midline raphe & hyoid!)
    for (int mi = 0; mi < 6; ++mi) {
      const float fm = static_cast<float>(mi) / 5.0f;
      const V3 mid_pt = (gt_live + V3{0.0f, -0.0065f * h_scale, -0.004f * h_scale}) * (1.0f - fm) +
                        (hy_body + V3{0.0f, -0.0030f * h_scale,  0.001f * h_scale}) * fm;
      for (int si = 0; si < 2; ++si) {
        const float side = (si == 0) ? 1.0f : -1.0f;
        V3 mand_rim{
            side * (0.014f + 0.024f * fm) * h_scale,
            lm.lower_arch_ctr[1] - (0.018f + 0.004f * fm) * h_scale,
            lm.lower_arch_ctr[2] + lm.lower_arch_rz * (0.68f - 1.18f * fm),
        };
        if (jaw_rot > 1e-4f) mand_rim = rotate_around_x(mand_rim, to_v3(lm.tmj_pivot), jaw_rot);
        std::vector<V3> sp;
        for (int k = 0; k <= 4; ++k) {
          const float u = static_cast<float>(k) / 4.0f;
          sp.push_back(mid_pt * (1.0f - u) + mand_rim * u + V3{0.0f, -0.0022f * std::sin(u * kPi) * h_scale, 0.0f});
        }
        emit_muscle_fascicle_tube(
            extr, sp, 0.0028f * h_scale, 0.0013f * h_scale, 6,
            m_mus, j_mand, j_cerv, 0.65f, 0.55f, false);
      }
    }
    ++res.muscles_built;

    res.total_vertices_added += extr.positions.size() / 3u;
    res.total_triangles_added += extr.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(extr));
  }

  // ============================================================================================
  // 4. `Oral_PalateGingivaUvula` — Scalloped Gingiva, Hard Palate w/ 3D Rugae, Soft Palate,
  //    Uvula, Tonsillar Arches, Sublingual Floor & Lobulated Sublingual Salivary Glands!
  // ============================================================================================
  if (opt.include_palate_gingiva_uvula) {
    ProceduralBoneMesh pal{};
    pal.fma_id = "FMA54549";
    pal.name = "Oral_PalateGingivaUvula";
    pal.material = BoneMaterialKind::OralPalateGingiva;
    pal.hounsfield_units = 44.0f;

    // 4A. Maxillary & Mandibular Attached Gingiva Collars w/ Scalloped Interdental Papillae (32 teeth!)
    auto emit_gingiva_collar = [&](bool is_upper) {
      constexpr int kU = 36, kV = 10;
      const uint8_t jid = is_upper ? j_cran : j_mand;
      const V3 ac = is_upper ? to_v3(lm.upper_arch_ctr) : to_v3(lm.lower_arch_ctr);
      const float rx = is_upper ? lm.upper_arch_rx : lm.lower_arch_rx;
      const float rz = is_upper ? lm.upper_arch_rz : lm.lower_arch_rz;
      const float tube_r = (is_upper ? 0.0052f : 0.0046f) * h_scale;
      const uint32_t vb = static_cast<uint32_t>(pal.positions.size() / 3u);
      const size_t ib = pal.indices.size();

      for (int iu = 0; iu <= kU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kU);
        const float ang = -0.74f * kPi + u * 1.48f * kPi;
        const float sa = std::sin(ang), ca = std::cos(ang);
        // 16 scalloped interdental gingival festoons along the dental arch!
        const float scallop = std::sin(u * 16.0f * 2.0f * kPi) * 0.00085f * h_scale;
        V3 c{ac.x + sa * rx, ac.y + (is_upper ? (0.0022f * h_scale - scallop) : (-0.0020f * h_scale + scallop)), ac.z + ca * rz};
        const V3 rad = norm3({sa, 0.0f, ca});
        const V3 tang = norm3({ca, 0.0f, -sa});
        for (int iv = 0; iv < kV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const V3 n = norm3(rad * std::cos(ph) + V3{0.0f, std::sin(ph), 0.0f});
          V3 p = c + n * tube_r;
          if (!is_upper && jaw_rot > 1e-4f) p = rotate_around_x(p, to_v3(lm.tmj_pivot), jaw_rot);
          const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(172 + 52.0f * std::max(0.0f, ca)), 130, 232));
          push_oral_vert(pal, p, n, m_pal, ao, jid, jid, 1.0f, tang, u, static_cast<float>(iv) / static_cast<float>(kV));
        }
      }
      for (int iu = 0; iu < kU; ++iu) {
        for (int iv = 0; iv < kV; ++iv) {
          const uint32_t a0 = vb + static_cast<uint32_t>(iu * kV + iv);
          const uint32_t a1 = vb + static_cast<uint32_t>(iu * kV + (iv + 1) % kV);
          const uint32_t b0 = vb + static_cast<uint32_t>((iu + 1) * kV + iv);
          const uint32_t b1 = vb + static_cast<uint32_t>((iu + 1) * kV + (iv + 1) % kV);
          push_tri(pal, a0, b0, b1); push_tri(pal, a0, b1, a1);
        }
      }
      recompute_smooth_normals(pal, vb, ib);
    };
    emit_gingiva_collar(true);
    emit_gingiva_collar(false);

    // 4B. Vaulted Hard Palate (`Palatum durum`) w/ 5 Pairs of 3D `Rugae palatinae` + Soft Palate (`Velum palatinum`)!
    {
      constexpr int kPX = 24, kPZ = 26;
      const uint32_t pv0 = static_cast<uint32_t>(pal.positions.size() / 3u);
      const size_t pi0 = pal.indices.size();
      const V3 ac = to_v3(lm.upper_arch_ctr);
      const float z_front = ac.z + lm.upper_arch_rz - 0.002f * h_scale;
      const float z_back  = ac.z - 0.030f * h_scale;  // Posterior soft-palate edge above uvula!
      res.palatine_rugae_pairs = 5u;

      for (int iz = 0; iz <= kPZ; ++iz) {
        const float vz = static_cast<float>(iz) / static_cast<float>(kPZ);  // 0 anterior behind incisors -> 1 posterior soft palate
        const float pz = z_front + (z_back - z_front) * vz;
        // Parabolic maxillary width profile tapering toward anterior incisive papilla
        const float w_half = lm.upper_arch_rx * (0.28f + 0.72f * std::sin(std::pow(std::min(1.0f, vz * 1.25f), 0.70f) * 0.5f * kPi));
        // Soft palate curves gently downward posteriorly (`vz > 0.65`)
        const float soft_drop = smoothstep01(0.62f, 1.0f, vz) * 0.0155f * h_scale;
        for (int ix = 0; ix <= kPX; ++ix) {
          const float ux = static_cast<float>(ix) / static_cast<float>(kPX) * 2.0f - 1.0f;  // [-1..+1]
          const float px = ac.x + ux * w_half;
          const float vault = (1.0f - ux * ux) * 0.0125f * h_scale;
          float py = ac.y + 0.002f * h_scale + vault - soft_drop;

          // Sculpt 5 pairs of authentic curved transverse `Rugae palatinae` + central palatine raphe on anterior hard palate!
          if (vz > 0.07f && vz < 0.50f) {
            const float ruga_env = smoothstep01(0.07f, 0.14f, vz) * (1.0f - smoothstep01(0.42f, 0.50f, vz)) *
                                   smoothstep01(0.08f, 0.25f, std::fabs(ux)) * (1.0f - smoothstep01(0.75f, 0.94f, std::fabs(ux)));
            const float ruga_ph = (vz - 0.07f) / 0.43f * 5.0f * 2.0f * kPi - std::fabs(ux) * 1.15f;
            py -= (0.5f + 0.5f * std::sin(ruga_ph)) * 0.00095f * ruga_env * h_scale;
          }
          // Anterior median incisive papilla bead (`vz ~ 0.08, ux ~ 0`) + median palatine raphe ridge
          const float inc_pap = std::exp(-std::pow((vz - 0.09f) / 0.045f, 2.0f)) * std::exp(-std::pow(ux / 0.14f, 2.0f));
          const float raphe   = std::exp(-std::pow(ux / 0.06f, 2.0f)) * (1.0f - smoothstep01(0.55f, 0.72f, vz));
          py -= (0.0011f * inc_pap + 0.00045f * raphe) * h_scale;

          const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(192 - 48.0f * vz), 125, 224));
          // Normals point INFERIORLY into the oral cavity (-Y)!
          push_oral_vert(pal, {px, py, pz}, {0.0f, -1.0f, 0.0f}, m_pal, ao, j_cran, j_cran, 1.0f,
                         {0.0f, 0.0f, -1.0f}, 0.5f + 0.5f * ux, vz);
        }
      }
      const int row = kPX + 1;
      for (int iz = 0; iz < kPZ; ++iz) {
        for (int ix = 0; ix < kPX; ++ix) {
          const uint32_t a0 = pv0 + static_cast<uint32_t>(iz * row + ix);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = a0 + static_cast<uint32_t>(row);
          const uint32_t b1 = b0 + 1u;
          // Downward-facing cavity ceiling winding
          push_tri(pal, a0, a1, b1); push_tri(pal, a0, b1, b0);
        }
      }
      recompute_smooth_normals(pal, pv0, pi0);

      // 4C. Sculpted Teardrop `Uvula palatina` hanging cleanly from the posterior soft palate midline!
      const V3 uv_top{ac.x, ac.y + 0.0145f * h_scale - 0.0155f * h_scale, z_back};
      const V3 uv_tip{ac.x, uv_top.y - 0.0115f * h_scale, z_back - 0.0022f * h_scale};
      std::vector<V3> uv_sp;
      for (int k = 0; k <= 7; ++k) {
        const float u = static_cast<float>(k) / 7.0f;
        uv_sp.push_back(uv_top * (1.0f - u) + uv_tip * u + V3{0.0f, 0.0f, 0.0014f * std::sin(u * kPi) * h_scale});
      }
      emit_muscle_fascicle_tube(pal, uv_sp, 0.0034f * h_scale, 0.0030f * h_scale, 10, m_pal, j_cran, j_cran, 1.0f, 0.52f, false);

      // 4D. Bilateral Faucial Tonsillar Pillar Arches (`Arcus palatoglossus` & `Arcus palatopharyngeus`)!
      for (int si = 0; si < 2; ++si) {
        const float side = (si == 0) ? 1.0f : -1.0f;
        for (int arch = 0; arch < 2; ++arch) {
          const float z_off = (arch == 0) ? 0.0025f : -0.0055f;
          std::vector<V3> arc_sp;
          for (int k = 0; k <= 8; ++k) {
            const float u = static_cast<float>(k) / 8.0f;
            const float ax = side * (0.0032f + 0.0185f * std::sin(u * 0.5f * kPi)) * h_scale;
            const float ay = uv_top.y + (0.0015f - 0.032f * std::pow(u, 1.25f)) * h_scale;
            const float az = z_back + (z_off + (arch == 0 ? 0.0045f * u : -0.0035f * u)) * h_scale;
            arc_sp.push_back({ac.x + ax, ay, az});
          }
          emit_muscle_fascicle_tube(pal, arc_sp, 0.0026f * h_scale, 0.0021f * h_scale, 8, m_pal, j_cran, j_cerv, 0.72f, 0.45f, false);
        }
      }
    }

    // 4E. Sublingual Oral Floor, `Carunculae sublinguales` (Wharton Duct Openings) & Lobulated Sublingual Salivary Glands!
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      // Sublingual caruncle bead flanking lingual frenulum base
      V3 car_p{side * 0.0036f * h_scale, lm.lower_arch_ctr[1] - 0.0082f * h_scale, z_lo_front - 0.0095f * h_scale};
      if (jaw_rot > 1e-4f) car_p = rotate_around_x(car_p, to_v3(lm.tmj_pivot), jaw_rot);
      emit_papilla_dome(pal, car_p, {0.0f, 1.0f, 0.2f}, {0.0f, 0.0f, -1.0f},
                        0.0015f * h_scale, 0.0011f * h_scale, false, m_vent, 228u, j_mand, j_mand, 1.0f, 0.5f, 0.12f);

      // Almond-shaped lobulated Sublingual Salivary Gland (`Glandula sublingualis`, SalivaryGlandParenchyma 204!)
      std::vector<V3> gl_sp;
      for (int k = 0; k <= 6; ++k) {
        const float u = static_cast<float>(k) / 6.0f;
        V3 gp{
            side * (0.0075f + 0.0115f * u) * h_scale,
            lm.lower_arch_ctr[1] - (0.0125f + 0.0025f * u) * h_scale,
            z_lo_front - (0.011f + 0.024f * u) * h_scale,
        };
        if (jaw_rot > 1e-4f) gp = rotate_around_x(gp, to_v3(lm.tmj_pivot), jaw_rot);
        gl_sp.push_back(gp);
      }
      emit_muscle_fascicle_tube(pal, gl_sp, 0.0044f * h_scale, 0.0032f * h_scale, 8, m_sal, j_mand, j_mand, 1.0f, 0.35f, false);
    }

    res.total_vertices_added += pal.positions.size() / 3u;
    res.total_triangles_added += pal.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(pal));
  }

  return res;
}

OralTongueAuditReport audit_oral_tongue_anatomy(const ProceduralSkeleton& skel) {
  OralTongueAuditReport rep{};
  const ProceduralBoneMesh* tongue = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name.rfind("Oral_", 0) != 0 || p.positions.empty()) continue;
    ++rep.oral_layer_count;
    rep.total_vertices += p.positions.size() / 3u;
    rep.total_triangles += p.indices.size() / 3u;
    for (float c : p.positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (float c : p.normals) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    if (p.name == "Oral_TongueBody") {
      tongue = &p;
      // Check presence of dorsal + ventral mucosa materials (frenulum + plicae) & elevated papilla count
      bool has_dors = false, has_vent = false;
      for (uint8_t m : p.vertex_material) {
        if (m == static_cast<uint8_t>(BoneMaterialKind::TongueDorsumMucosa)) has_dors = true;
        if (m == static_cast<uint8_t>(BoneMaterialKind::TongueVentralMucosa)) has_vent = true;
      }
      rep.has_papillae_relief = has_dors && (p.indices.size() / 3u > 6500u);
      rep.has_frenulum = has_vent;
    } else if (p.name == "Oral_TongueIntrinsicMuscles") {
      rep.has_intrinsic_muscles = (p.indices.size() / 3u > 1200u);
    } else if (p.name == "Oral_TongueExtrinsicMuscles") {
      rep.has_extrinsic_muscles = (p.indices.size() / 3u > 1200u);
    } else if (p.name == "Oral_PalateGingivaUvula") {
      rep.has_uvula = (p.indices.size() / 3u > 1200u);
    }
  }
  if (tongue && tongue->indices.size() >= 3u) {
    // Compute signed volume of the closed 48x64 body shell (first 6144 tris = 48*64*2 + 64 + 64 = 6144)
    const size_t body_idx_cnt = std::min(tongue->indices.size(), static_cast<size_t>((48 * 64 * 2) * 3));
    rep.tongue_volume_cm3 = compute_mesh_volume_cm3(*tongue, 0u, body_idx_cnt);
  }
  rep.valid = (rep.oral_layer_count >= 1u && rep.total_vertices > 2000u &&
               rep.total_triangles > 3000u && rep.non_finite_verts == 0u &&
               rep.has_papillae_relief && rep.has_frenulum);
  return rep;
}

}  // namespace bs::anatomy
