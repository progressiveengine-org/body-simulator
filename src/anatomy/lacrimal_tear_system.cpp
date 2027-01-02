// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/lacrimal_tear_system.h"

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
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 0.0f, 1.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }

inline std::string lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

inline uint32_t push_lac_v(
    ProceduralBoneMesh& dst,
    const V3& p,
    const V3& n,
    uint8_t mat_u8,
    uint8_t ao_u8,
    float uv_u,
    float uv_v) {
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
  const uint8_t j_cran = static_cast<uint8_t>(RigJointId::Cranium);
  dst.vertex_joint_id.push_back(j_cran);
  dst.vertex_joint_id_b.push_back(j_cran);
  dst.vertex_joint_w_a.push_back(1.0f);
  dst.vertex_uv.push_back(clamp01(uv_u));
  dst.vertex_uv.push_back(clamp01(uv_v));
  return idx;
}

inline void push_tri(ProceduralBoneMesh& dst, uint32_t a, uint32_t b, uint32_t c) {
  dst.indices.push_back(a);
  dst.indices.push_back(b);
  dst.indices.push_back(c);
}

inline void recompute_normals_range(ProceduralBoneMesh& m, size_t v0, size_t i0) {
  const size_t nv = m.positions.size() / 3u;
  if (v0 >= nv) return;
  std::vector<V3> acc(nv - v0, {0.0f, 0.0f, 0.0f});
  for (size_t ti = i0; ti + 2u < m.indices.size(); ti += 3u) {
    const uint32_t a = m.indices[ti], b = m.indices[ti + 1u], c = m.indices[ti + 2u];
    if (a < v0 || b < v0 || c < v0 || a >= nv || b >= nv || c >= nv) continue;
    const V3 pa{m.positions[a * 3u], m.positions[a * 3u + 1u], m.positions[a * 3u + 2u]};
    const V3 pb{m.positions[b * 3u], m.positions[b * 3u + 1u], m.positions[b * 3u + 2u]};
    const V3 pc{m.positions[c * 3u], m.positions[c * 3u + 1u], m.positions[c * 3u + 2u]};
    const V3 fn = cross3(pb - pa, pc - pa);
    acc[a - v0] = acc[a - v0] + fn;
    acc[b - v0] = acc[b - v0] + fn;
    acc[c - v0] = acc[c - v0] + fn;
  }
  for (size_t i = v0; i < nv; ++i) {
    if (len3(acc[i - v0]) > 1e-10f) {
      const V3 nn = norm3(acc[i - v0]);
      m.normals[i * 3u] = nn.x;
      m.normals[i * 3u + 1u] = nn.y;
      m.normals[i * 3u + 2u] = nn.z;
    }
  }
}

/// Smooth inverse-distance-weighted live `Skin_HeadFace` projector so every cheek tear trail & droplet
/// clings directly to the morphed/FACS cheek topography with sub-millimeter precision (ZERO floating tears!).
struct FaceSkinProjector {
  std::vector<V3> pos;
  std::vector<V3> nrm;

  void build(const ProceduralBoneMesh* face_mesh, const V3& eye_mid, float h_scale) {
    if (!face_mesh || face_mesh->positions.empty()) return;
    const size_t nv = face_mesh->positions.size() / 3u;
    const bool has_n = (face_mesh->normals.size() == face_mesh->positions.size());
    pos.reserve(4000u);
    nrm.reserve(4000u);
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{face_mesh->positions[i * 3u], face_mesh->positions[i * 3u + 1u], face_mesh->positions[i * 3u + 2u]};
      // Keep anterior face/cheek/nose/lip region around the eyes down to jawline
      if (p.z < eye_mid.z - 0.045f * h_scale) continue;
      if (p.y > eye_mid.y + 0.025f * h_scale || p.y < eye_mid.y - 0.145f * h_scale) continue;
      if (std::fabs(p.x) > 0.088f * h_scale) continue;
      const V3 n = has_n ? norm3({face_mesh->normals[i * 3u], face_mesh->normals[i * 3u + 1u], face_mesh->normals[i * 3u + 2u]})
                         : V3{0.0f, 0.0f, 1.0f};
      if (n.z < -0.15f) continue;
      pos.push_back(p);
      nrm.push_back(n);
    }
  }

  bool empty() const noexcept { return pos.empty(); }

  void project(const V3& q, V3& out_p, V3& out_n, float* out_dist = nullptr) const noexcept {
    if (pos.empty()) {
      out_p = q;
      out_n = {0.0f, 0.0f, 1.0f};
      if (out_dist) *out_dist = 0.0f;
      return;
    }
    // K=4 nearest anterior skin vertices -> smooth C1 surface & normal interpolation!
    constexpr int kK = 4;
    std::array<float, kK> best_d2{1e9f, 1e9f, 1e9f, 1e9f};
    std::array<size_t, kK> best_i{0u, 0u, 0u, 0u};
    for (size_t i = 0; i < pos.size(); ++i) {
      const V3 d = pos[i] - q;
      const float d2 = dot3(d, d);
      if (d2 < best_d2[kK - 1]) {
        int slot = kK - 1;
        while (slot > 0 && d2 < best_d2[static_cast<size_t>(slot - 1)]) {
          best_d2[static_cast<size_t>(slot)] = best_d2[static_cast<size_t>(slot - 1)];
          best_i[static_cast<size_t>(slot)] = best_i[static_cast<size_t>(slot - 1)];
          --slot;
        }
        best_d2[static_cast<size_t>(slot)] = d2;
        best_i[static_cast<size_t>(slot)] = i;
      }
    }
    V3 p_acc{}, n_acc{};
    float w_sum = 0.0f;
    for (int k = 0; k < kK; ++k) {
      if (best_d2[static_cast<size_t>(k)] > 1e8f) continue;
      const float w = 1.0f / (best_d2[static_cast<size_t>(k)] + 2.5e-7f);
      p_acc = p_acc + pos[best_i[static_cast<size_t>(k)]] * w;
      n_acc = n_acc + nrm[best_i[static_cast<size_t>(k)]] * w;
      w_sum += w;
    }
    out_p = (w_sum > 1e-8f) ? (p_acc * (1.0f / w_sum)) : pos[best_i[0]];
    out_n = (w_sum > 1e-8f) ? norm3(n_acc) : nrm[best_i[0]];
    // Prevent convex-hull inward sag on curved malar cheeks by clamping up to local tangent plane
    const float sag = dot3(pos[best_i[0]] - out_p, out_n);
    if (sag > 0.0f && sag < 0.0025f) out_p = out_p + out_n * sag;
    if (out_dist) *out_dist = std::fabs(dot3(out_p - pos[best_i[0]], out_n));
  }
};

/// Emits a tapered smooth anatomical tube (for lacrimal ductules, canaliculi, sac, nasolacrimal duct & tear lake!).
void emit_smooth_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    const std::vector<float>& radii,
    int sides,
    uint8_t mat_u8,
    uint8_t ao_base,
    float uv_v_const) {
  const size_t n = spine.size();
  if (n < 2u || radii.size() != n || sides < 5) return;
  std::vector<V3> tangs(n);
  for (size_t i = 0; i < n; ++i) {
    const V3 d = (i == 0u) ? (spine[1] - spine[0])
                           : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u]));
    tangs[i] = norm3(d);
  }
  V3 ref_up = (std::fabs(tangs[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tangs[0], ref_up));
  V3 e2 = norm3(cross3(tangs[0], e1));

  const uint32_t v0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t i0 = dst.indices.size();
  for (size_t i = 0; i < n; ++i) {
    if (i > 0u) {
      V3 e1p = e1 - tangs[i] * dot3(e1, tangs[i]);
      if (len3(e1p) > 1e-5f) {
        e1 = norm3(e1p);
        e2 = norm3(cross3(tangs[i], e1));
      }
    }
    const float t = static_cast<float>(i) / static_cast<float>(n - 1u);
    const float r = radii[i];
    for (int s = 0; s < sides; ++s) {
      const float ph = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const V3 nrm = norm3(e1 * std::cos(ph) + e2 * std::sin(ph));
      push_lac_v(dst, spine[i] + nrm * r, nrm, mat_u8, ao_base, t, uv_v_const);
    }
  }
  const uint32_t c0 = push_lac_v(dst, spine[0], tangs[0] * -1.0f, mat_u8, ao_base, 0.0f, uv_v_const);
  const uint32_t c1 = push_lac_v(dst, spine[n - 1u], tangs[n - 1u], mat_u8, ao_base, 1.0f, uv_v_const);
  for (size_t i = 0; i + 1u < n; ++i) {
    const uint32_t ra = v0 + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t rb = v0 + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      // Outward winding: (e1, e2, tangs) is right-handed -> (ra->rb) x (ra->ra_sn) = -nrm, so reverse!
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + sn, rb + static_cast<uint32_t>(s));
      push_tri(dst, ra + static_cast<uint32_t>(s), ra + sn, rb + sn);
    }
  }
  const uint32_t re = v0 + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
  for (int s = 0; s < sides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
    push_tri(dst, c0, v0 + static_cast<uint32_t>(s), v0 + sn);
    push_tri(dst, c1, re + sn, re + static_cast<uint32_t>(s));
  }
  recompute_normals_range(dst, v0, i0);
}

/// Emits one authentic gravity-elongated sessile tear droplet (`contact angle ~38 deg`) sitting flush on live skin!
/// Encodes optical thickness in `vertex_ao` (255 at heavy belly -> 38 at feathered skirt) and `uv.y = 1.0` for Pass 2T!
void emit_sessile_teardrop(
    ProceduralBoneMesh& dst,
    const V3& surf_p,
    const V3& surf_n,
    const V3& flow_down,
    float radius_x_m,
    float tail_up_m,
    float belly_dn_m,
    float height_m,
    uint8_t mat_u8) {
  const V3 n = norm3(surf_n);
  const V3 d_dn = norm3(flow_down - n * dot3(flow_down, n));
  const V3 d_lat = norm3(cross3(n, d_dn));

  constexpr int kRings = 7;
  constexpr int kSeg = 16;
  const uint32_t v0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t i0 = dst.indices.size();

  // Gravity shifts peak bulge slightly toward the inferior leading belly of the teardrop!
  const V3 apex_off = d_dn * (belly_dn_m * 0.24f) + n * height_m;
  const uint32_t apex_idx = push_lac_v(dst, surf_p + apex_off, n, mat_u8, 255u, 0.5f, 1.0f);

  std::vector<uint32_t> r_starts;
  r_starts.reserve(kRings);
  for (int ir = 1; ir <= kRings; ++ir) {
    const float fr = static_cast<float>(ir) / static_cast<float>(kRings);  // 0 apex -> 1 contact skirt
    // Rounded convex sessile cap transitioning smoothly into a slight concave contact skirt at fr -> 1!
    const float h_prof = std::pow(std::max(0.0f, std::cos(fr * 0.5f * kPi)), 0.78f);
    const float h_cur = height_m * h_prof + 0.00020f;
    // Optical thickness encoded in `vertex_ao` (thick refracting belly -> soft invisible feather at outer rim)
    const uint8_t ao_th = static_cast<uint8_t>(std::clamp(std::lround((0.14f + 0.86f * std::pow(1.0f - fr, 0.65f)) * 255.0f), 32L, 255L));
    const uint32_t r0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    r_starts.push_back(r0);
    for (int is = 0; is < kSeg; ++is) {
      const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSeg);
      const float cph = std::cos(ph);  // lateral
      const float sph = std::sin(ph);  // +1 inferior leading belly, -1 superior tapered tail!
      const float r_long = (sph >= 0.0f) ? belly_dn_m : tail_up_m;
      // Classic teardrop taper narrows the trailing superior tail while rounding the heavy gravity-pulled belly!
      const float width_taper = (sph < 0.0f) ? (1.0f - 0.34f * (-sph)) : (1.0f + 0.08f * sph);
      const float lx = cph * radius_x_m * width_taper * fr;
      const float ly = (sph * r_long * fr) + belly_dn_m * 0.24f * (1.0f - fr);
      const V3 p = surf_p + d_lat * lx + d_dn * ly + n * h_cur;
      const V3 vn = norm3(n * (0.45f + 0.55f * h_prof) + d_lat * (cph * fr * 0.72f) + d_dn * (sph * fr * 0.72f));
      push_lac_v(dst, p, vn, mat_u8, ao_th, 0.5f + 0.5f * sph, 1.0f);
    }
  }
  for (int is = 0; is < kSeg; ++is) {
    // Outward dome winding: (d_lat x d_dn) == -n -> wind clockwise in (is) for outward +n normals!
    push_tri(dst, apex_idx, r_starts[0] + static_cast<uint32_t>((is + 1) % kSeg), r_starts[0] + static_cast<uint32_t>(is));
  }
  for (int ir = 0; ir + 1 < kRings; ++ir) {
    const uint32_t ra = r_starts[static_cast<size_t>(ir)];
    const uint32_t rb = r_starts[static_cast<size_t>(ir + 1)];
    for (int is = 0; is < kSeg; ++is) {
      const uint32_t sn = static_cast<uint32_t>((is + 1) % kSeg);
      push_tri(dst, ra + static_cast<uint32_t>(is), rb + sn, rb + static_cast<uint32_t>(is));
      push_tri(dst, ra + static_cast<uint32_t>(is), ra + sn, rb + sn);
    }
  }
  recompute_normals_range(dst, v0, i0);
}

/// Emits a sleek glistening wet capillary wake trail clinging 0.16 mm above live `Skin_HeadFace`!
void emit_wet_capillary_trail(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    float half_width_m,
    float height_m,
    uint8_t mat_u8) {
  const size_t n = pts.size();
  if (n < 2u || nrms.size() != n) return;
  constexpr int kProf = 6;  // Smooth arched cross-section across width (-1 -> +1)
  const uint32_t v0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t i0 = dst.indices.size();

  for (size_t i = 0; i < n; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(n - 1u);
    const V3 tang = norm3((i == 0u) ? (pts[1] - pts[0])
                                    : ((i + 1u == n) ? (pts[n - 1u] - pts[n - 2u]) : (pts[i + 1u] - pts[i - 1u])));
    const V3 sn = norm3(nrms[i]);
    const V3 lat = norm3(cross3(sn, tang));
    // Subtle organic beading / pinch-and-swell along the capillary wake trail (Plateau-Rayleigh instability!)
    const float pr_swell = 0.82f + 0.28f * (0.5f + 0.5f * std::sin(t * 14.0f));
    const float w_cur = half_width_m * pr_swell * (0.65f + 0.35f * smoothstep01(0.0f, 0.20f, t));
    const float h_cur = height_m * pr_swell * (0.72f + 0.28f * t);
    const float end_fade = smoothstep01(0.0f, 0.10f, t);

    for (int k = 0; k <= kProf; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kProf) * 2.0f - 1.0f;  // [-1..+1]
      const float arch = std::sqrt(std::max(0.0f, 1.0f - u * u));
      const V3 p = pts[i] + lat * (u * w_cur) + sn * (h_cur * arch + 0.00026f);
      const V3 vn = norm3(sn * (0.55f + 0.45f * arch) + lat * (u * 0.55f));
      const uint8_t ao_u8 = static_cast<uint8_t>(std::clamp(std::lround((0.12f + 0.72f * arch * end_fade) * 255.0f), 28L, 232L));
      // `uv.y = 0.25` marks thin wet capillary wake trail vs `uv.y = 1.0` heavy refractive teardrop!
      push_lac_v(dst, p, vn, mat_u8, ao_u8, t, 0.25f);
    }
  }
  const int stride = kProf + 1;
  for (size_t i = 0; i + 1u < n; ++i) {
    for (int k = 0; k < kProf; ++k) {
      const uint32_t a0 = v0 + static_cast<uint32_t>(i * static_cast<size_t>(stride) + static_cast<size_t>(k));
      const uint32_t a1 = a0 + 1u;
      const uint32_t b0 = a0 + static_cast<uint32_t>(stride);
      const uint32_t b1 = b0 + 1u;
      push_tri(dst, a0, b0, b1);
      push_tri(dst, a0, b1, a1);
    }
  }
  recompute_normals_range(dst, v0, i0);
}

/// Emits a concave quarter-round lower-lid liquid tear meniscus arc clinging directly to the live
/// anterior eyeball globe (`r_globe`), widening smoothly into the medial lacrimal lake (`Lacus lacrimalis`)
/// with specular-catching curved water normals (IOR 1.337, height scaled from live `meniscus_height_mm`).
void emit_concave_tear_meniscus(
    ProceduralBoneMesh& dst,
    const V3& globe_c,
    float s_side,
    float r_globe,
    float st_scale,
    float meniscus_height_mm,
    float pool_w,
    uint8_t mat_u8) {
  constexpr int kMU = 28;
  constexpr int kMV = 10;
  const uint32_t v0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  const float h_base_m = clampf(meniscus_height_mm * 0.001f, 0.00028f, 0.00165f) * (st_scale / 1.095f);
  const float d_base_m = h_base_m * (0.82f + 0.16f * pool_w);
  const uint8_t ao_core = static_cast<uint8_t>(std::clamp(static_cast<int>(182 + 68 * pool_w), 160, 250));
  const uint8_t ao_edge = static_cast<uint8_t>(std::clamp(static_cast<int>(110 + 55 * pool_w), 96, 190));

  for (int iu = 0; iu <= kMU; ++iu) {
    const float u = static_cast<float>(iu) / static_cast<float>(kMU);  // 0 medial canthus -> 1 lateral canthus
    const float x_off = s_side * (-0.0094f + 0.0188f * u) * st_scale;
    const float arc = std::max(0.0f, std::sin(u * kPi));
    const float end_t = std::pow(arc, 1.20f);
    const float med_pool = 1.0f + (0.48f + 0.24f * pool_w) * std::pow(1.0f - u, 2.0f) * smoothstep01(0.01f, 0.18f, u);
    const float med_rise = 0.00138f * std::pow(1.0f - u, 2.0f);
    const float lat_rise = 0.00175f * std::pow(u, 1.95f);
    const float y_off = (-0.00465f - 0.00080f * arc + med_rise + lat_rise) * st_scale;
    const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
    const float z_scl = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_off * y_off));
    const float h_cur = h_base_m * end_t * med_pool;
    const float d_cur = d_base_m * end_t * med_pool;
    const float lat_rad = std::clamp(x_off / std::max(1e-5f, r_globe), -0.78f, 0.78f);

    for (int iv = 0; iv < kMV; ++iv) {
      const float v_ang = static_cast<float>(iv) / static_cast<float>(kMV);
      float dy_m = 0.0f;
      float dz_m = 0.0f;
      V3 n_m{0.0f, 0.34f, 0.94f};
      uint8_t ao_v = ao_core;
      if (v_ang <= 0.70f) {
        const float tv = v_ang / 0.70f;  // 0 sclera wetting lip -> 1 front lid-margin crest
        const float th_c = tv * 0.5f * kPi;
        dy_m = h_cur * (1.0f - std::sin(th_c));
        dz_m = d_cur * (1.0f - std::cos(th_c)) + 0.00018f * end_t * st_scale;
        n_m = norm3({lat_rad * 0.22f, 0.18f + 0.30f * tv, 0.97f - 0.10f * tv});
        ao_v = (tv < 0.15f) ? ao_edge : ao_core;
      } else {
        const float tb = (v_ang - 0.70f) / 0.30f;
        dy_m = h_cur * tb * 0.18f;
        dz_m = d_cur * (1.0f - tb) + 0.00014f * end_t * st_scale;
        n_m = norm3({lat_rad * 0.18f, 0.32f, 0.93f});
        ao_v = ao_edge;
      }
      push_lac_v(dst, globe_c + V3{x_off, y_off + dy_m, z_scl + dz_m}, n_m, mat_u8, ao_v, u, 0.72f);
    }
  }
  for (int iu = 0; iu < kMU; ++iu) {
    for (int iv = 0; iv < kMV; ++iv) {
      const uint32_t a0 = v0 + static_cast<uint32_t>(iu * kMV + iv);
      const uint32_t a1 = v0 + static_cast<uint32_t>(iu * kMV + (iv + 1) % kMV);
      const uint32_t b0 = v0 + static_cast<uint32_t>((iu + 1) * kMV + iv);
      const uint32_t b1 = v0 + static_cast<uint32_t>((iu + 1) * kMV + (iv + 1) % kMV);
      if (s_side > 0.0f) {
        push_tri(dst, a0, a1, b1);
        push_tri(dst, a0, b1, b0);
      } else {
        push_tri(dst, a0, b0, b1);
        push_tri(dst, a0, b1, a1);
      }
    }
  }
}

}  // namespace

bool parse_tear_trigger_preset(std::string_view slug, TearTriggerKind& out_trigger) noexcept {
  const std::string s = lower_slug(slug);
  if (s == "basal" || s == "normal" || s == "none") { out_trigger = TearTriggerKind::Basal; return true; }
  if (s == "welling" || s == "brimming" || s == "teary") { out_trigger = TearTriggerKind::Welling; return true; }
  if (s == "reflex" || s == "wind" || s == "irritant") { out_trigger = TearTriggerKind::Reflex; return true; }
  if (s == "emotional" || s == "crying" || s == "cry" || s == "tears") { out_trigger = TearTriggerKind::Emotional; return true; }
  if (s == "sobbing" || s == "weeping" || s == "heavy") { out_trigger = TearTriggerKind::Sobbing; return true; }
  if (s == "dry_eye" || s == "sicca" || s == "dry") { out_trigger = TearTriggerKind::DryEyeSicca; return true; }
  if (s == "epiphora_l" || s == "epiphora_left") { out_trigger = TearTriggerKind::EpiphoraLeft; return true; }
  if (s == "epiphora_r" || s == "epiphora_right") { out_trigger = TearTriggerKind::EpiphoraRight; return true; }
  return false;
}

TearPhysiologyState evaluate_tear_physiology(
    const BodyGenome& genome,
    TearTriggerKind trigger,
    float intensity_override_01) noexcept {
  TearPhysiologyState p{};
  p.trigger = trigger;
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float age_dry = smoothstep01(55.0f, 92.0f, age_f);
  const float inten = (intensity_override_01 >= 0.0f) ? clamp01(intensity_override_01) : 1.0f;

  switch (trigger) {
    case TearTriggerKind::Basal:
      p.secretion_ul_per_min = 1.35f - 0.55f * age_dry;
      p.tear_breakup_time_s = 13.5f - 4.5f * age_dry;
      p.osmolarity_mosm_l = 300.0f + 12.0f * age_dry;
      // Clinical adult lower tear meniscus height: ~0.38 mm (0.3-0.5 mm glistening arc) tapering to 0.24 mm in 90y
      p.meniscus_height_mm = 0.38f - 0.14f * age_dry;
      p.welling_01 = 0.12f;
      break;
    case TearTriggerKind::Welling:
      p.secretion_ul_per_min = 12.0f * inten + 1.2f;
      p.tear_breakup_time_s = 14.0f;
      p.osmolarity_mosm_l = 296.0f;
      p.meniscus_height_mm = 0.36f + 0.84f * inten;
      p.welling_01 = 0.30f + 0.65f * inten;
      p.conjunctival_redness_01 = 0.24f * inten;
      p.periorbital_flush_01 = 0.22f * inten;
      break;
    case TearTriggerKind::Reflex:
      p.secretion_ul_per_min = 42.0f * inten + 2.0f;
      p.tear_breakup_time_s = 11.0f;
      p.osmolarity_mosm_l = 294.0f;
      p.meniscus_height_mm = 0.42f + 0.98f * inten;
      p.welling_01 = 0.40f + 0.55f * inten;
      p.overflow_l_01 = 0.68f * inten;
      p.overflow_r_01 = 0.62f * inten;
      p.conjunctival_redness_01 = 0.52f * inten;
      p.periorbital_flush_01 = 0.18f * inten;
      p.rhinorrhea_sheen_01 = 0.42f * inten;
      break;
    case TearTriggerKind::Emotional:
      p.secretion_ul_per_min = 34.0f * inten + 2.5f;
      p.tear_breakup_time_s = 12.8f;
      p.osmolarity_mosm_l = 295.0f;
      p.meniscus_height_mm = 0.45f + 1.02f * inten;
      p.welling_01 = 0.45f + 0.55f * inten;
      p.overflow_l_01 = 0.82f * inten;
      p.overflow_r_01 = 0.68f * inten;
      p.conjunctival_redness_01 = 0.46f * inten;
      p.periorbital_flush_01 = 0.54f * inten;
      p.rhinorrhea_sheen_01 = 0.56f * inten;
      break;
    case TearTriggerKind::Sobbing:
      p.secretion_ul_per_min = 72.0f * inten + 4.0f;
      p.tear_breakup_time_s = 13.0f;
      p.osmolarity_mosm_l = 292.0f;
      p.meniscus_height_mm = 0.55f + 1.10f * inten;
      p.welling_01 = 0.65f + 0.35f * inten;
      p.overflow_l_01 = 1.00f * inten;
      p.overflow_r_01 = 0.94f * inten;
      p.conjunctival_redness_01 = 0.78f * inten;
      p.periorbital_flush_01 = 0.84f * inten;
      p.rhinorrhea_sheen_01 = 0.88f * inten;
      break;
    case TearTriggerKind::DryEyeSicca:
      p.secretion_ul_per_min = std::max(0.20f, 0.55f * (1.0f - 0.55f * inten));
      p.tear_breakup_time_s = std::max(2.0f, 4.2f - 1.8f * inten);
      p.osmolarity_mosm_l = 322.0f + 26.0f * inten;
      p.meniscus_height_mm = std::max(0.11f, 0.19f - 0.06f * inten);
      p.welling_01 = 0.02f;
      p.conjunctival_redness_01 = 0.58f * inten;
      break;
    case TearTriggerKind::EpiphoraLeft:
      p.secretion_ul_per_min = 6.5f * inten + 1.5f;
      p.tear_breakup_time_s = 11.5f;
      p.osmolarity_mosm_l = 301.0f;
      p.meniscus_height_mm = 0.45f + 0.88f * inten;
      p.welling_01 = 0.55f * inten;
      p.overflow_l_01 = 0.88f * inten;
      p.overflow_r_01 = 0.0f;
      break;
    case TearTriggerKind::EpiphoraRight:
      p.secretion_ul_per_min = 6.5f * inten + 1.5f;
      p.tear_breakup_time_s = 11.5f;
      p.osmolarity_mosm_l = 301.0f;
      p.meniscus_height_mm = 0.45f + 0.88f * inten;
      p.welling_01 = 0.55f * inten;
      p.overflow_l_01 = 0.0f;
      p.overflow_r_01 = 0.88f * inten;
      break;
  }
  return p;
}

LacrimalBuildResult attach_lacrimal_tears_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const LacrimalBuildOptions& opt) {
  LacrimalBuildResult res{};
  res.physio = evaluate_tear_physiology(genome, opt.trigger, opt.intensity_01);

  // Remove any previously attached `Lacrimal_*` layers cleanly
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Lacrimal_", 0) == 0;
  });

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const float st_scale = h_scale * 1.095f;
  float r_globe_live = 0.01245f * st_scale;

  // Locate live bilateral eye landmarks & exact anterior Gullstrand globe centers so the dynamic
  // tear meniscus and medial caruncle moisture bead align 1:1 with `Eyes_GullstrandGlobes` (zero bury!).
  V3 eye_l{ 0.0315f * h_scale, 0.692f * h_scale, 0.088f * h_scale};
  V3 eye_r{-0.0315f * h_scale, 0.692f * h_scale, 0.088f * h_scale};
  V3 nose_tip{0.0f, 0.648f * h_scale, 0.118f * h_scale};
  V3 globe_l = eye_l + V3{ 0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};
  V3 globe_r = eye_r + V3{-0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};

  bool found_live_globes = false;
  for (const auto& p : skel.parts) {
    if (p.name == "Eyes_GullstrandGlobes" && !p.positions.empty()) {
      const size_t nv = p.positions.size() / 3u;
      const bool has_vm = (p.vertex_material.size() == nv);
      V3 sl{}, sr{};
      size_t cl = 0u, cr = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (has_vm && p.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::ScleraCornea)) continue;
        const V3 q{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
        if (q.x >= 0.0f) { sl = sl + q; ++cl; } else { sr = sr + q; ++cr; }
      }
      if (cl > 24u && cr > 24u) {
        globe_l = sl * (1.0f / static_cast<float>(cl));
        globe_r = sr * (1.0f / static_cast<float>(cr));
        double rad_sum = 0.0;
        size_t rad_cnt = 0u;
        for (size_t i = 0u; i < nv; ++i) {
          if (has_vm && p.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::ScleraCornea)) continue;
          const V3 q{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          const V3 gc = (q.x >= 0.0f) ? globe_l : globe_r;
          rad_sum += static_cast<double>(len3(q - gc));
          ++rad_cnt;
        }
        if (rad_cnt > 24u) {
          r_globe_live = clampf(static_cast<float>(rad_sum / static_cast<double>(rad_cnt)),
                                0.0095f * h_scale, 0.0165f * h_scale);
        }
        found_live_globes = true;
      }
      break;
    }
  }

  if (opt.has_live_face_landmarks) {
    eye_l = to_v3(opt.live_face_landmarks.eye_l);
    eye_r = to_v3(opt.live_face_landmarks.eye_r);
    nose_tip = to_v3(opt.live_face_landmarks.nose_tip);
    if (!found_live_globes) {
      globe_l = eye_l + V3{ 0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};
      globe_r = eye_r + V3{-0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};
    }
  } else if (found_live_globes) {
    eye_l = globe_l - V3{ 0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};
    eye_r = globe_r - V3{-0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};
    nose_tip = {0.0f, 0.5f * (eye_l.y + eye_r.y) - 0.044f * h_scale, 0.5f * (eye_l.z + eye_r.z) + 0.028f * h_scale};
  }
  const V3 eye_mid = (eye_l + eye_r) * 0.5f;

  const ProceduralBoneMesh* face_mesh = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace" && !p.positions.empty()) {
      face_mesh = &p;
      break;
    }
  }

  // ============================================================================================
  // 1. `Lacrimal_GlandsAndDrainage` — Full Bilateral Secretory & Nasolacrimal Drainage Anatomy
  // ============================================================================================
  if (opt.include_anatomy_glands) {
    ProceduralBoneMesh anat{};
    anat.fma_id = "FMA59101";
    anat.name = "Lacrimal_GlandsAndDrainage";
    anat.material = BoneMaterialKind::SalivaryGlandParenchyma;
    anat.hounsfield_units = 34.0f;

    const uint8_t m_gl = static_cast<uint8_t>(BoneMaterialKind::SalivaryGlandParenchyma);
    const uint8_t m_dt = static_cast<uint8_t>(BoneMaterialKind::OralPalateGingiva);

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const V3 ec = (si == 0) ? eye_l : eye_r;

      // 1A. Orbital Lobe (`Pars orbitalis glandulae lacrimalis`) nestled in frontal lacrimal fossa (~16x10x5 mm)
      std::vector<V3> orb_sp;
      std::vector<float> orb_r;
      for (int k = 0; k <= 6; ++k) {
        const float u = static_cast<float>(k) / 6.0f;
        orb_sp.push_back(ec + V3{s * (0.0085f + 0.0095f * u) * h_scale,
                                 (0.0135f - 0.0045f * u) * h_scale,
                                 (0.0030f - 0.0075f * u) * h_scale});
        orb_r.push_back((0.0022f + 0.0024f * std::sin(u * kPi)) * h_scale);
      }
      emit_smooth_tube(anat, orb_sp, orb_r, 10, m_gl, 224u, 0.3f);

      // 1B. Palpebral Lobe (`Pars palpebralis`) inferior-anterior to levator aponeurosis
      std::vector<V3> pal_sp;
      std::vector<float> pal_r;
      for (int k = 0; k <= 5; ++k) {
        const float u = static_cast<float>(k) / 5.0f;
        pal_sp.push_back(ec + V3{s * (0.0095f + 0.0070f * u) * h_scale,
                                 (0.0092f - 0.0022f * u) * h_scale,
                                 (0.0065f - 0.0035f * u) * h_scale});
        pal_r.push_back((0.0014f + 0.0015f * std::sin(u * kPi)) * h_scale);
      }
      emit_smooth_tube(anat, pal_sp, pal_r, 8, m_gl, 218u, 0.3f);

      // 1C. 6 Excretory Ductules (`Ductuli excretorii`) draining into superior lateral conjunctival fornix!
      for (int di = 0; di < 6; ++di) {
        const float fd = static_cast<float>(di) / 5.0f;
        const V3 p0 = ec + V3{s * (0.010f + 0.0055f * fd) * h_scale, 0.0092f * h_scale, (0.0055f - 0.0028f * fd) * h_scale};
        const V3 p1 = ec + V3{s * (0.006f + 0.0065f * fd) * h_scale, 0.0045f * h_scale, 0.0098f * h_scale};
        emit_smooth_tube(anat, {p0, (p0 + p1) * 0.5f + V3{0.0f, 0.0006f * h_scale, 0.0008f * h_scale}, p1},
                         {0.00038f * h_scale, 0.00032f * h_scale, 0.00028f * h_scale}, 6, m_dt, 206u, 0.5f);
        ++res.ductules_emitted;
      }

      // 1D. Superior & Inferior Lacrimal Puncta + Canaliculi (`Canaliculi lacrimales`) -> Common Canaliculus
      const V3 sac_top = ec + V3{-s * 0.0155f * h_scale,  0.0012f * h_scale, 0.0042f * h_scale};
      const V3 sac_mid = ec + V3{-s * 0.0158f * h_scale, -0.0042f * h_scale, 0.0038f * h_scale};
      const V3 sac_bot = ec + V3{-s * 0.0156f * h_scale, -0.0098f * h_scale, 0.0030f * h_scale};
      const V3 nld_end = ec + V3{-s * 0.0172f * h_scale, -0.0275f * h_scale, -0.0018f * h_scale};  // Inferior nasal meatus!

      // Superior canaliculus (2 mm vertical ampulla + 8 mm horizontal tube -> sac)
      const V3 up_punc = ec + V3{-s * 0.0082f * h_scale, 0.0032f * h_scale, 0.0092f * h_scale};
      const V3 up_knee = ec + V3{-s * 0.0088f * h_scale, 0.0048f * h_scale, 0.0084f * h_scale};
      emit_smooth_tube(anat, {up_punc, up_knee, (up_knee + sac_mid) * 0.5f + V3{0.0f, 0.001f * h_scale, 0.0f}, sac_mid},
                       {0.00048f * h_scale, 0.00062f * h_scale, 0.00056f * h_scale, 0.00065f * h_scale}, 6, m_dt, 212u, 0.6f);

      // Inferior canaliculus
      const V3 lo_punc = ec + V3{-s * 0.0076f * h_scale, -0.0036f * h_scale, 0.0094f * h_scale};
      const V3 lo_knee = ec + V3{-s * 0.0082f * h_scale, -0.0054f * h_scale, 0.0086f * h_scale};
      emit_smooth_tube(anat, {lo_punc, lo_knee, (lo_knee + sac_mid) * 0.5f - V3{0.0f, 0.0006f * h_scale, 0.0f}, sac_mid},
                       {0.00050f * h_scale, 0.00064f * h_scale, 0.00058f * h_scale, 0.00068f * h_scale}, 6, m_dt, 212u, 0.6f);

      // 1E. `Saccus lacrimalis` (12 mm x 4.5 mm lacrimal sac) -> `Ductus nasolacrimalis` (18 mm into inferior meatus!)
      emit_smooth_tube(anat, {sac_top, sac_mid, sac_bot, (sac_bot + nld_end) * 0.5f, nld_end},
                       {0.0018f * h_scale, 0.0024f * h_scale, 0.0021f * h_scale, 0.0016f * h_scale, 0.0015f * h_scale},
                       10, m_dt, 200u, 0.72f);
    }

    res.total_vertices_added += anat.positions.size() / 3u;
    res.total_triangles_added += anat.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(anat));
  }

  // ============================================================================================
  // 2. `Lacrimal_DynamicTears` — Pass 2T Refractive Welling Lake, Geodesic Trails & Sessile Drops
  // ============================================================================================
  const bool any_dynamic = opt.include_dynamic_tears &&
                           (res.physio.welling_01 > 0.16f || res.physio.overflow_l_01 > 0.04f ||
                            res.physio.overflow_r_01 > 0.04f);
  if (any_dynamic) {
    ProceduralBoneMesh tears{};
    tears.fma_id = "FMA59102";
    tears.name = "Lacrimal_DynamicTears";
    tears.material = BoneMaterialKind::TearDropletRefractive;
    tears.hounsfield_units = 10.0f;

    FaceSkinProjector proj{};
    proj.build(face_mesh, eye_mid, h_scale);

    const uint8_t m_tear = static_cast<uint8_t>(BoneMaterialKind::TearDropletRefractive);
    const float t_run = clampf(opt.tear_time_s, 0.2f, 12.0f);

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const V3 ec = (si == 0) ? eye_l : eye_r;
      const V3 gc = (si == 0) ? globe_l : globe_r;
      const float ov = (si == 0) ? res.physio.overflow_l_01 : res.physio.overflow_r_01;
      const float well = res.physio.welling_01;

      // 2A. Concave Glistening Lower-Lid Tear Meniscus & Medial Caruncle Moisture Pool (`Lacus lacrimalis`)!
      //     Seated 1:1 onto the live anterior eyeball globe (`gc`, `r_globe_live`) and scaled by `meniscus_height_mm`!
      if (well > 0.18f || ov > 0.04f) {
        const float pool_w = std::max(well, ov);
        emit_concave_tear_meniscus(
            tears, gc, s, r_globe_live, st_scale, res.physio.meniscus_height_mm, pool_w, m_tear);

        // Medial caruncle moisture bead pooled directly in the medial canthal recess (`Lacus lacrimalis`)
        const V3 car_bead_p = gc + V3{-s * 0.00955f * st_scale, -0.00162f * st_scale, 0.00805f * st_scale};
        const V3 car_bead_n = norm3({s * 0.18f, 0.28f, 0.94f});
        const float br_med = (0.00058f + 0.00034f * pool_w) * st_scale;
        emit_sessile_teardrop(
            tears, car_bead_p, car_bead_n, {s * 0.25f, -0.97f, 0.0f},
            br_med, br_med * 1.15f, br_med * 1.10f, br_med * 0.52f, m_tear);
        ++res.droplets_emitted;

        // Brimming spillover bead perched right on the lower lid edge when tearing is active!
        if (ov > 0.12f) {
          const V3 brim_raw = gc + V3{-s * 0.0038f * st_scale, -0.0056f * st_scale, r_globe_live * 0.96f};
          V3 bp = brim_raw, bn{0.0f, 0.0f, 1.0f};
          if (!proj.empty()) proj.project(brim_raw, bp, bn);
          emit_sessile_teardrop(
              tears, bp, bn, {0.0f, -1.0f, 0.0f},
              (0.00125f + 0.00045f * ov) * h_scale, (0.0014f + 0.0004f * ov) * h_scale,
              (0.0015f + 0.0005f * ov) * h_scale, (0.00075f + 0.00035f * ov) * h_scale, m_tear);
          ++res.droplets_emitted;
        }
      }

      // 2B. Geodesic Gravity-Driven Cheek Tear Streams + Heavy Sessile Droplet Heads!
      if (ov > 0.08f) {
        const int num_streams = (ov > 0.55f) ? 2 : 1;
        for (int tr = 0; tr < num_streams; ++tr) {
          // Asymmetric organic spillover points & lengths between Left & Right eyes!
          const float asym_len = (si == 0) ? (tr == 0 ? 1.00f : 0.64f) : (tr == 0 ? 0.82f : 0.52f);
          const float time_frac = clamp01(t_run / 4.2f) * asym_len;
          const float stream_len_m = (0.018f + 0.068f * ov * time_frac) * h_scale;
          const float start_x = (tr == 0) ? (-s * (si == 0 ? 0.0042f : 0.0024f)) : (s * (si == 0 ? 0.0052f : 0.0068f));
          const V3 start_raw = ec + V3{start_x * h_scale, -0.0072f * h_scale, 0.0138f * h_scale};

          constexpr int kSteps = 26;
          const float step_m = stream_len_m / static_cast<float>(kSteps);
          std::vector<V3> t_pts;
          std::vector<V3> t_nrms;
          t_pts.reserve(kSteps + 1);
          t_nrms.reserve(kSteps + 1);

          V3 cur_p = start_raw, cur_n{0.0f, 0.0f, 1.0f};
          float d_gap = 0.0f;
          if (!proj.empty()) {
            proj.project(start_raw, cur_p, cur_n, &d_gap);
            res.max_skin_gap_mm = std::max(res.max_skin_gap_mm, d_gap * 1000.0f);
          }
          t_pts.push_back(cur_p);
          t_nrms.push_back(cur_n);

          for (int k = 1; k <= kSteps; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kSteps);
            // Real gravity tangent on cheek + subtle natural lateral meander along malar/nasolabial slope!
            const float meander = (tr == 0 ? (s * 0.14f) : (s * 0.24f)) * std::sin(u * 4.2f + (si == 0 ? 0.4f : 1.7f));
            const V3 g_dir = norm3({meander + (tr == 0 ? -s * 0.06f * (1.0f - u) : s * 0.10f), -1.0f, 0.08f});
            V3 tang = g_dir - cur_n * dot3(g_dir, cur_n);
            if (len3(tang) < 1e-4f) tang = {0.0f, -1.0f, 0.0f};
            tang = norm3(tang);
            const V3 cand = cur_p + tang * step_m;
            if (!proj.empty()) {
              proj.project(cand, cur_p, cur_n, &d_gap);
              res.max_skin_gap_mm = std::max(res.max_skin_gap_mm, d_gap * 1000.0f);
            } else {
              cur_p = cand;
            }
            t_pts.push_back(cur_p);
            t_nrms.push_back(cur_n);
          }

          // Emit glossy capillary wet wake ribbon trailing smoothly behind the running drop!
          const float wake_hw = (tr == 0 ? (0.00058f + 0.00038f * ov) : (0.00046f + 0.00028f * ov)) * h_scale;
          const float wake_h  = (0.00018f + 0.00010f * ov) * h_scale;
          emit_wet_capillary_trail(tears, t_pts, t_nrms, wake_hw, wake_h, m_tear);
          ++res.trails_emitted;

          // Emit heavy leading gravity-pulled sessile teardrop at the head of the stream!
          const V3 head_p = t_pts.back();
          const V3 head_n = t_nrms.back();
          const V3 head_dir = norm3(t_pts.back() - t_pts[t_pts.size() - 2u]);
          const float dr = (tr == 0 ? (0.00165f + 0.00055f * ov) : (0.00130f + 0.00040f * ov)) * h_scale;
          emit_sessile_teardrop(
              tears, head_p, head_n, head_dir,
              dr, dr * 1.85f, dr * 1.18f, dr * 0.68f, m_tear);
          ++res.droplets_emitted;

          // Emit 1-2 smaller secondary trailing micro-beads clinging along the wet track!
          const size_t mid_idx = t_pts.size() / 2u;
          const V3 mid_dir = norm3(t_pts[mid_idx + 1u] - t_pts[mid_idx - 1u]);
          const float mr = dr * 0.62f;
          emit_sessile_teardrop(
              tears, t_pts[mid_idx], t_nrms[mid_idx], mid_dir,
              mr, mr * 1.65f, mr * 1.10f, mr * 0.58f, m_tear);
          ++res.droplets_emitted;
        }
      }
    }

    // 2C. Subtle Nasolacrimal Rhinorrhea Nostril Sill Sheen when heavy emotional crying / sobbing!
    if (res.physio.rhinorrhea_sheen_01 > 0.35f) {
      const float rh = res.physio.rhinorrhea_sheen_01;
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const V3 sill_raw = nose_tip + V3{s * 0.0068f * h_scale, -0.0082f * h_scale, -0.0075f * h_scale};
        V3 sp = sill_raw, sn{0.0f, -0.2f, 0.98f};
        if (!proj.empty()) proj.project(sill_raw, sp, sn);
        const float r_rh = (0.00085f + 0.00045f * rh) * h_scale;
        emit_sessile_teardrop(tears, sp, sn, {0.0f, -1.0f, 0.0f}, r_rh, r_rh * 1.3f, r_rh * 1.1f, r_rh * 0.48f, m_tear);
        ++res.droplets_emitted;
      }
    }

    res.total_vertices_added += tears.positions.size() / 3u;
    res.total_triangles_added += tears.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(tears));
  }

  return res;
}

LacrimalAuditReport audit_lacrimal_anatomy(const ProceduralSkeleton& skel) {
  LacrimalAuditReport rep{};
  for (const auto& p : skel.parts) {
    if (p.name.rfind("Lacrimal_", 0) != 0 || p.positions.empty()) continue;
    ++rep.lacrimal_layer_count;
    rep.total_vertices += p.positions.size() / 3u;
    rep.total_triangles += p.indices.size() / 3u;
    for (float c : p.positions) if (!std::isfinite(c)) ++rep.non_finite_verts;
    for (float c : p.normals) if (!std::isfinite(c)) ++rep.non_finite_verts;
    if (p.name == "Lacrimal_GlandsAndDrainage") rep.has_glands_and_drainage = (p.indices.size() / 3u > 400u);
    if (p.name == "Lacrimal_DynamicTears") rep.has_dynamic_tears = (p.indices.size() / 3u > 200u);
  }
  rep.valid = (rep.lacrimal_layer_count >= 1u && rep.total_vertices > 200u &&
               rep.total_triangles > 200u && rep.non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
