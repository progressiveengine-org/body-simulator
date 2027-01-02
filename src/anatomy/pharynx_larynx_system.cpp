// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/pharynx_larynx_system.h"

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
constexpr float kDeg2Rad = kPi / 180.0f;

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

inline std::string lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

inline uint32_t push_pl_v(
    ProceduralBoneMesh& dst,
    const V3& p,
    const V3& n,
    uint8_t mat_u8,
    uint8_t ao_u8,
    const V3& fiber_dir,
    float uv_u = 0.5f,
    float uv_v = 0.5f) {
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
  const uint8_t j_cerv = static_cast<uint8_t>(RigJointId::Cervical);
  dst.vertex_joint_id.push_back(j_cerv);
  dst.vertex_joint_id_b.push_back(j_cerv);
  dst.vertex_joint_w_a.push_back(1.0f);
  const auto fo = encode_oct_fiber_i8(fiber_dir.x, fiber_dir.y, fiber_dir.z);
  dst.vertex_fiber_oct.push_back(fo[0]);
  dst.vertex_fiber_oct.push_back(fo[1]);
  dst.vertex_uv.push_back(clamp01(uv_u));
  dst.vertex_uv.push_back(clamp01(uv_v));
  return idx;
}

inline void push_tri(ProceduralBoneMesh& dst, uint32_t a, uint32_t b, uint32_t c) {
  dst.indices.push_back(a);
  dst.indices.push_back(b);
  dst.indices.push_back(c);
}

inline void emit_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    const std::vector<float>& rx_v,
    const std::vector<float>& ry_v,
    int sides,
    uint8_t mat_u8,
    uint8_t ao_base) {
  const size_t n = spine.size();
  if (n < 2u || rx_v.size() != n || ry_v.size() != n || sides < 3) return;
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
  for (size_t i = 0; i < n; ++i) {
    if (i > 0u) {
      V3 e1p = e1 - tangs[i] * dot3(e1, tangs[i]);
      if (len3(e1p) > 1e-5f) {
        e1 = norm3(e1p);
        e2 = norm3(cross3(tangs[i], e1));
      }
    }
    const float t = static_cast<float>(i) / static_cast<float>(n - 1u);
    for (int s = 0; s < sides; ++s) {
      const float ph = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float cph = std::cos(ph), sph = std::sin(ph);
      const V3 off = e1 * (cph * rx_v[i]) + e2 * (sph * ry_v[i]);
      const V3 nrm = norm3(e1 * (cph / std::max(1e-4f, rx_v[i])) + e2 * (sph / std::max(1e-4f, ry_v[i])));
      push_pl_v(dst, spine[i] + off, nrm, mat_u8, ao_base, tangs[i], t, static_cast<float>(s) / static_cast<float>(sides));
    }
  }
  for (size_t i = 0; i + 1u < n; ++i) {
    const uint32_t ra = v0 + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t rb = v0 + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, ra + static_cast<uint32_t>(s), ra + sn, rb + sn);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + sn, rb + static_cast<uint32_t>(s));
    }
  }
  const uint32_t c0 = push_pl_v(dst, spine[0], tangs[0] * -1.0f, mat_u8, ao_base, tangs[0], 0.0f, 0.5f);
  const uint32_t c1 = push_pl_v(dst, spine[n - 1u], tangs[n - 1u], mat_u8, ao_base, tangs[n - 1u], 1.0f, 0.5f);
  const uint32_t rl = v0 + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
  for (int s = 0; s < sides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
    push_tri(dst, c0, v0 + sn, v0 + static_cast<uint32_t>(s));
    push_tri(dst, c1, rl + static_cast<uint32_t>(s), rl + sn);
  }
}

/// Emits a watertight closed periodic ring tube (zero internal midline seam cap, outward-oriented quads!).
inline void emit_closed_ring_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& ring,
    const std::vector<float>& rx_v,
    const std::vector<float>& ry_v,
    int sides,
    uint8_t mat_u8,
    uint8_t ao_base) {
  const size_t n = ring.size();
  if (n < 3u || rx_v.size() != n || ry_v.size() != n || sides < 3) return;
  V3 ctr{};
  for (const auto& p : ring) ctr = ctr + p;
  ctr = ctr * (1.0f / static_cast<float>(n));

  const uint32_t v0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0; i < n; ++i) {
    const V3 prev = ring[(i + n - 1u) % n];
    const V3 next = ring[(i + 1u) % n];
    const V3 tang = norm3(next - prev);
    // Outward radial axis projected perpendicular to ring tangent for twist-free periodic frame!
    V3 rad = ring[i] - ctr;
    rad = rad - tang * dot3(rad, tang);
    const V3 e1 = (len3(rad) > 1e-5f) ? norm3(rad) : norm3(cross3(tang, V3{0.0f, 1.0f, 0.0f}));
    const V3 e2 = norm3(cross3(tang, e1));
    const float t = static_cast<float>(i) / static_cast<float>(n);
    for (int s = 0; s < sides; ++s) {
      const float ph = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float cph = std::cos(ph), sph = std::sin(ph);
      const V3 off = e1 * (cph * rx_v[i]) + e2 * (sph * ry_v[i]);
      const V3 nrm = norm3(e1 * (cph / std::max(1e-4f, rx_v[i])) + e2 * (sph / std::max(1e-4f, ry_v[i])));
      push_pl_v(dst, ring[i] + off, nrm, mat_u8, ao_base, tang, t, static_cast<float>(s) / static_cast<float>(sides));
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t ni = (i + 1u) % n;
    const uint32_t ra = v0 + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t rb = v0 + static_cast<uint32_t>(ni * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, ra + static_cast<uint32_t>(s), ra + sn, rb + sn);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + sn, rb + static_cast<uint32_t>(s));
    }
  }
}

/// Emits a watertight, zero-degenerate-pole ellipsoid with crisp outward normals and optional tonsillar crypts.
inline void emit_ellipsoid(
    ProceduralBoneMesh& dst,
    const V3& ctr,
    const V3& rad,
    int nu,
    int nv,
    uint8_t mat_u8,
    uint8_t ao_u8,
    float crypt_amp = 0.0f) {
  const int rings = std::max(2, nv - 1);
  const uint32_t top_v = push_pl_v(dst, ctr + V3{0.0f, rad.y, 0.0f}, {0.0f, 1.0f, 0.0f},
                                   mat_u8, ao_u8, {0.0f, 1.0f, 0.0f}, 0.5f, 0.0f);
  const uint32_t ring0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int iv = 1; iv <= rings; ++iv) {
    const float fv = static_cast<float>(iv) / static_cast<float>(rings + 1);
    const float th = fv * kPi;
    const float sth = std::sin(th), cth = std::cos(th);
    for (int iu = 0; iu < nu; ++iu) {
      const float fu = static_cast<float>(iu) / static_cast<float>(nu);
      const float ph = fu * 2.0f * kPi;
      const float dx = sth * std::cos(ph), dy = cth, dz = sth * std::sin(ph);
      const float crypt = (crypt_amp > 1e-4f)
                              ? (1.0f - crypt_amp * std::pow(std::max(0.0f, std::sin(ph * 5.0f) * std::sin(th * 4.0f)), 2.0f))
                              : 1.0f;
      const V3 p = ctr + V3{dx * rad.x * crypt, dy * rad.y * crypt, dz * rad.z * crypt};
      const V3 nrm = norm3({dx / std::max(1e-4f, rad.x), dy / std::max(1e-4f, rad.y), dz / std::max(1e-4f, rad.z)});
      push_pl_v(dst, p, nrm, mat_u8,
                static_cast<uint8_t>(std::clamp(static_cast<int>(ao_u8 * (0.86f + 0.14f * crypt)), 110, 248)),
                {0.0f, 1.0f, 0.0f}, fu, fv);
    }
  }
  const uint32_t bot_v = push_pl_v(dst, ctr + V3{0.0f, -rad.y, 0.0f}, {0.0f, -1.0f, 0.0f},
                                   mat_u8, ao_u8, {0.0f, 1.0f, 0.0f}, 0.5f, 1.0f);
  for (int iu = 0; iu < nu; ++iu) {
    const uint32_t inx = static_cast<uint32_t>((iu + 1) % nu);
    push_tri(dst, top_v, ring0 + inx, ring0 + static_cast<uint32_t>(iu));
  }
  for (int ir = 0; ir + 1 < rings; ++ir) {
    const uint32_t ra = ring0 + static_cast<uint32_t>(ir * nu);
    const uint32_t rb = ring0 + static_cast<uint32_t>((ir + 1) * nu);
    for (int iu = 0; iu < nu; ++iu) {
      const uint32_t inx = static_cast<uint32_t>((iu + 1) % nu);
      push_tri(dst, ra + static_cast<uint32_t>(iu), ra + inx, rb + inx);
      push_tri(dst, ra + static_cast<uint32_t>(iu), rb + inx, rb + static_cast<uint32_t>(iu));
    }
  }
  const uint32_t rl = ring0 + static_cast<uint32_t>((rings - 1) * nu);
  for (int iu = 0; iu < nu; ++iu) {
    const uint32_t inx = static_cast<uint32_t>((iu + 1) % nu);
    push_tri(dst, bot_v, rl + static_cast<uint32_t>(iu), rl + inx);
  }
}

/// Emits a watertight thick curved sheet/shell (`(nu+1) x (nv+1)` grid) with strictly consistent outward rim winding!
inline void emit_curved_plate(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& gp,
    const std::vector<V3>& gn,
    int nu,
    int nv,
    float half_thick_m,
    uint8_t mat_u8,
    uint8_t ao_u8) {
  const int cols = nu + 1;
  const int rows = nv + 1;
  if (static_cast<int>(gp.size()) != cols * rows || static_cast<int>(gn.size()) != cols * rows) return;
  const uint32_t vf0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(nv);
    for (int c = 0; c < cols; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(nu);
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = norm3(gn[k]);
      push_pl_v(dst, gp[k] + n * half_thick_m, n, mat_u8, ao_u8, {0.0f, 1.0f, 0.0f}, fu, fv);
    }
  }
  const uint32_t vb0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(nv);
    for (int c = 0; c < cols; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(nu);
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = norm3(gn[k]);
      push_pl_v(dst, gp[k] - n * half_thick_m, n * -1.0f, mat_u8,
                static_cast<uint8_t>(std::max(135, static_cast<int>(ao_u8) - 20)), {0.0f, 1.0f, 0.0f}, fu, fv);
    }
  }
  for (int r = 0; r < nv; ++r) {
    for (int c = 0; c < nu; ++c) {
      const uint32_t k00 = static_cast<uint32_t>(r * cols + c);
      const uint32_t k10 = k00 + 1u;
      const uint32_t k01 = k00 + static_cast<uint32_t>(cols);
      const uint32_t k11 = k01 + 1u;
      push_tri(dst, vf0 + k00, vf0 + k10, vf0 + k11);
      push_tri(dst, vf0 + k00, vf0 + k11, vf0 + k01);
      push_tri(dst, vb0 + k00, vb0 + k11, vb0 + k10);
      push_tri(dst, vb0 + k00, vb0 + k01, vb0 + k11);
    }
  }
  // Stitch all 4 boundary rims with strictly opposite half-edge direction relative to front & back faces (watertight!).
  auto stitch = [&](uint32_t k0, uint32_t k1) {
    push_tri(dst, vf0 + k0, vb0 + k0, vb0 + k1);
    push_tri(dst, vf0 + k0, vb0 + k1, vf0 + k1);
  };
  for (int c = 0; c < nu; ++c) {
    stitch(static_cast<uint32_t>(c), static_cast<uint32_t>(c + 1));
    const uint32_t b = static_cast<uint32_t>(nv * cols + c);
    stitch(b + 1u, b);
  }
  for (int r = 0; r < nv; ++r) {
    const uint32_t l = static_cast<uint32_t>(r * cols);
    stitch(l + static_cast<uint32_t>(cols), l);
    const uint32_t ri = static_cast<uint32_t>(r * cols + nu);
    stitch(ri, ri + static_cast<uint32_t>(cols));
  }
}

/// Emits a sculpted watertight cover-body True Vocal Fold (`Plica vocalis`) with active mucosal-wave phase geometry!
inline void emit_vocal_fold_mucosal_wave(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    const std::vector<float>& rx_v,
    const std::vector<float>& ry_v,
    float sgn,
    float wave_amp_m,
    float subglottic_slope,
    float falsetto_thin,
    uint8_t mat_u8,
    uint8_t ao_base) {
  const size_t n = spine.size();
  constexpr int kProf = 12;
  if (n < 2u || rx_v.size() != n || ry_v.size() != n) return;
  const uint32_t v0 = static_cast<uint32_t>(dst.positions.size() / 3u);

  for (size_t i = 0; i < n; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(n - 1u);
    const V3 tang = norm3((i == 0u) ? (spine[1] - spine[0])
                                    : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u])));
    // Right-handed local frame: e_lat points laterally (+sgn * X), e_up points superiorly (+Y), tang ~ -Z
    const V3 e_lat{sgn, 0.0f, 0.0f};
    const V3 e_up{0.0f, 1.0f, 0.0f};
    // Active mucosal wave concentrated over membranous anterior 2/3 (`u in [0.05..0.76]`)
    const float mem_env = std::sin(kPi * clamp01((u - 0.03f) / 0.75f));
    const float rx = rx_v[i];
    const float ry = ry_v[i];

    for (int s = 0; s < kProf; ++s) {
      // Cross-section parameter around fold perimeter: ph_s=0 lateral wall, +pi/2 superior floor, pi medial vibratory lip, -pi/2 conus elasticus
      // Flip traversal sign when sgn > 0 so `(e_lat, dphi, tang)` is strictly right-handed (outward winding on both L & R folds!).
      const float ph = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kProf);
      const float ph_s = (sgn > 0.0f) ? -ph : ph;
      const float c_s = std::cos(ph_s), s_s = std::sin(ph_s);
      // Flatten superior shelf slightly, sharpen medial vibratory edge (`c_s < 0`), slope subglottic conus elasticus (`s_s < 0`)
      const float med_w = clamp01(-c_s);
      const float sup_flat = (s_s > 0.0f) ? (1.0f - 0.22f * s_s) : (1.0f + subglottic_slope * (-s_s));
      // Caudocranial traveling mucosal-wave vertical phase lag (inferior margin leads superior lip by ~65 deg!)
      const float vert_phase = 1.15f * s_s;
      const float wave_med = wave_amp_m * mem_env * med_w * std::sin(u * 2.0f * kPi - vert_phase + 0.55f);
      const float wave_sup = 0.35f * wave_amp_m * mem_env * med_w * std::cos(u * 2.0f * kPi - vert_phase);
      const float lip_taper = 1.0f - (0.18f + 0.14f * falsetto_thin) * med_w * (1.0f - std::fabs(s_s));

      const float dx_use = c_s * rx - wave_med;
      const float dy_use = s_s * ry * sup_flat * lip_taper + wave_sup;
      const V3 p = spine[i] + e_lat * dx_use + e_up * dy_use;
      const V3 nrm = norm3(e_lat * (c_s / std::max(1e-4f, rx)) + e_up * (s_s / std::max(1e-4f, ry)));
      const uint8_t ao_v = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_base) + static_cast<int>(10.0f * med_w), 140, 250));
      push_pl_v(dst, p, nrm, mat_u8, ao_v, tang, u, static_cast<float>(s) / static_cast<float>(kProf));
    }
  }
  for (size_t i = 0; i + 1u < n; ++i) {
    const uint32_t ra = v0 + static_cast<uint32_t>(i * static_cast<size_t>(kProf));
    const uint32_t rb = v0 + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(kProf));
    for (int s = 0; s < kProf; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kProf);
      push_tri(dst, ra + static_cast<uint32_t>(s), ra + sn, rb + sn);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + sn, rb + static_cast<uint32_t>(s));
    }
  }
  const V3 t0 = norm3(spine[1] - spine[0]);
  const V3 t1 = norm3(spine[n - 1u] - spine[n - 2u]);
  const uint32_t c0 = push_pl_v(dst, spine.front(), t0 * -1.0f, mat_u8, ao_base, t0, 0.0f, 0.5f);
  const uint32_t c1 = push_pl_v(dst, spine.back(), t1, mat_u8, ao_base, t1, 1.0f, 0.5f);
  const uint32_t rl = v0 + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(kProf));
  for (int s = 0; s < kProf; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % kProf);
    push_tri(dst, c0, v0 + sn, v0 + static_cast<uint32_t>(s));
    push_tri(dst, c1, rl + static_cast<uint32_t>(s), rl + sn);
  }
}

inline void count_non_finite(const ProceduralBoneMesh& m, size_t& out_cnt) noexcept {
  for (float v : m.positions) if (!std::isfinite(v)) ++out_cnt;
  for (float v : m.normals) if (!std::isfinite(v)) ++out_cnt;
}

}  // namespace

bool parse_larynx_glottic_state(std::string_view slug, LarynxGlotticState& out_state) noexcept {
  const std::string s = lower_slug(slug);
  if (s == "breathing" || s == "quiet" || s == "rest") { out_state = LarynxGlotticState::QuietBreathing; return true; }
  if (s == "inspiration" || s == "deep" || s == "abduct") { out_state = LarynxGlotticState::DeepInspiration; return true; }
  if (s == "phonation" || s == "modal" || s == "voice" || s == "speak") { out_state = LarynxGlotticState::PhonationModal; return true; }
  if (s == "falsetto" || s == "high_pitch" || s == "sing") { out_state = LarynxGlotticState::FalsettoHighPitch; return true; }
  if (s == "whisper") { out_state = LarynxGlotticState::Whisper; return true; }
  if (s == "swallow" || s == "swallowing" || s == "deglutition") { out_state = LarynxGlotticState::SwallowingProtective; return true; }
  return false;
}

bool parse_larynx_pathology_preset(std::string_view slug, LarynxClinicalParams& out_clin) noexcept {
  const std::string s = lower_slug(slug);
  out_clin = LarynxClinicalParams{};
  if (s == "healthy" || s == "normal" || s == "none") return true;
  if (s == "nodules" || s == "singers_nodules") { out_clin.vocal_nodules_01 = 0.90f; return true; }
  if (s == "reinke_edema" || s == "reinke" || s == "polypoid") { out_clin.reinke_edema_01 = 0.88f; return true; }
  if (s == "gerd_laryngitis" || s == "laryngitis" || s == "gerd") { out_clin.laryngitis_gerd_01 = 0.90f; return true; }
  if (s == "rln_paralysis" || s == "paralysis" || s == "palsy") { out_clin.rln_paralysis_l_01 = 0.95f; return true; }
  if (s == "osa_tonsils" || s == "tonsils" || s == "tonsillitis") { out_clin.tonsillar_hypertrophy_01 = 0.92f; return true; }
  return false;
}

LarynxPhysiologyState evaluate_larynx_physiology(
    const BodyGenome& genome,
    LarynxGlotticState state,
    const LarynxClinicalParams& clin_in,
    const physiology::SystemicDiseaseStack* disease_stack,
    LarynxClinicalParams* out_resolved_clin) noexcept {
  LarynxClinicalParams clin = clin_in;
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);

  // Automatic geriatric presbyphonia bowing (65-95y) & systemic disease coupling!
  const float age_presby = smoothstep01(62.0f, 90.0f, age_f);
  clin.presbyphonia_bowing_01 = clamp01(std::max(clin.presbyphonia_bowing_01, 0.72f * age_presby));
  if (disease_stack != nullptr) {
    for (size_t i = 0; i < disease_stack->count && i < physiology::kMaxSystemicDiseases; ++i) {
      const auto k = disease_stack->items[i].kind;
      const float sev = clamp01(disease_stack->items[i].severity_01);
      if (k == physiology::SystemicDiseaseKind::Gerd) {
        clin.laryngitis_gerd_01 = clamp01(std::max(clin.laryngitis_gerd_01, 0.85f * sev));
      } else if (k == physiology::SystemicDiseaseKind::Copd) {
        clin.reinke_edema_01 = clamp01(std::max(clin.reinke_edema_01, 0.75f * sev));
      } else if (k == physiology::SystemicDiseaseKind::ObstructiveSleepApnea) {
        clin.tonsillar_hypertrophy_01 = clamp01(std::max(clin.tonsillar_hypertrophy_01, 0.82f * sev));
      }
    }
  }
  if (out_resolved_clin != nullptr) *out_resolved_clin = clin;

  LarynxPhysiologyState st{};
  // Sexually dimorphic thyroid shield angle (90 deg male Adam's apple vs 120 deg female arch) & vocal fold length!
  st.thyroid_angle_deg = is_male ? 90.0f : 120.0f;
  float base_len_mm = (is_male ? 19.2f : 13.4f) * h_scale;
  float abd_target = 0.56f;
  float ct_stretch = 0.0f;
  st.epiglottis_tilt_deg = 14.0f;

  switch (state) {
    case LarynxGlotticState::QuietBreathing:
      abd_target = 0.56f;
      break;
    case LarynxGlotticState::DeepInspiration:
      abd_target = 1.00f;
      st.epiglottis_tilt_deg = 8.0f;
      break;
    case LarynxGlotticState::PhonationModal:
      abd_target = 0.03f;
      ct_stretch = 0.04f;
      break;
    case LarynxGlotticState::FalsettoHighPitch:
      abd_target = 0.02f;
      ct_stretch = 0.19f;  // Cricothyroid tilt elongates vocal ligament +19%!
      break;
    case LarynxGlotticState::Whisper:
      abd_target = 0.24f;  // Posterior cartilaginous chink triangle open
      break;
    case LarynxGlotticState::SwallowingProtective:
      abd_target = 0.0f;
      // Full swallow retroflexion (~80 deg young -> ~76.5 deg geriatric 90y, always > 70 deg protective seal!)
      st.epiglottis_tilt_deg = 76.0f + 4.0f * (1.0f - age_presby);
      break;
  }

  st.vocal_fold_length_mm = base_len_mm * (1.0f + ct_stretch);
  // Unilateral Left RLN paralysis freezes Left fold near paramedian (0.14) regardless of abduction effort!
  const float par_l = clamp01(clin.rln_paralysis_l_01);
  st.arytenoid_abduction_l_01 = abd_target * (1.0f - par_l) + 0.14f * par_l;
  st.arytenoid_abduction_r_01 = abd_target;

  const float max_gap_mm = (is_male ? 15.8f : 13.2f) * h_scale;
  const float bow_mm = 1.4f * clin.presbyphonia_bowing_01;
  const float edema_narrow = 1.0f - 0.30f * clin.reinke_edema_01;
  st.glottic_aperture_mm = std::max(0.0f, 0.5f * (st.arytenoid_abduction_l_01 + st.arytenoid_abduction_r_01) * max_gap_mm * edema_narrow +
                                              ((state == LarynxGlotticState::SwallowingProtective) ? 0.0f : bow_mm * 0.45f));
  if (state == LarynxGlotticState::SwallowingProtective) {
    st.glottic_aperture_mm = 0.0f;
    st.glottic_area_mm2 = 0.0f;
  } else if (state == LarynxGlotticState::Whisper) {
    // Triangular posterior whisper chink (~28 mm^2)
    st.glottic_area_mm2 = 0.5f * (st.vocal_fold_length_mm * 0.40f) * (st.glottic_aperture_mm * 1.15f);
  } else {
    st.glottic_area_mm2 = 0.52f * st.vocal_fold_length_mm * st.glottic_aperture_mm;
  }

  // Titze (1989/2000) acoustic fundamental frequency F0 (Hz): inversely proportional to fold length & mass!
  if (state == LarynxGlotticState::PhonationModal || state == LarynxGlotticState::FalsettoHighPitch) {
    const float base_f0 = (is_male ? 116.0f : 214.0f) / std::max(0.75f, h_scale);
    const float pitch_mul = (state == LarynxGlotticState::FalsettoHighPitch) ? 1.82f : 1.0f;
    // Reinke's edema adds vocal fold mass -> lowers pitch ~22%; male aging raises slightly, female lowers slightly!
    const float mass_mul = 1.0f - 0.22f * clin.reinke_edema_01 - 0.06f * clin.vocal_nodules_01;
    const float age_mul = is_male ? (1.0f + 0.14f * age_presby) : (1.0f - 0.12f * age_presby);
    st.fundamental_freq_hz = clampf(base_f0 * pitch_mul * mass_mul * age_mul, 65.0f, 520.0f);
  } else {
    st.fundamental_freq_hz = 0.0f;
  }

  // Clinical Brodsky palatine tonsil grade (1 = normal <=25%, 4 = "kissing tonsils" >75%!)
  st.brodsky_tonsil_grade = static_cast<uint8_t>(std::clamp(1 + static_cast<int>(std::lround(clin.tonsillar_hypertrophy_01 * 3.0f)), 1, 4));
  return st;
}

PharynxLarynxReport attach_pharynx_larynx_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const PharynxLarynxBuildOptions& opt) {
  PharynxLarynxReport rep{};
  rep.physio = evaluate_larynx_physiology(genome, opt.state, opt.clinical, opt.disease_stack, &rep.resolved_clinical);
  const auto& st = rep.physio;
  const auto& clin = rep.resolved_clinical;

  // Remove any previous Stage 4.16 `Pharynx_*` / `Larynx_*` layers cleanly
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Pharynx_", 0) == 0 || p.name.rfind("Larynx_", 0) == 0;
  });

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float sex_l = is_male ? 1.12f : 0.90f;

  // Locate live anatomical anchor (`Hyoid` bone -> C3-C6 larynx directly below Hyoid; fallback to `Jaw`/`Head`!)
  V3 hyoid_c{0.0f, 1.485f * h_scale, 0.022f * h_scale};
  bool found_hyoid = false;
  for (const auto& p : skel.parts) {
    if (p.name == "Hyoid" && !p.positions.empty()) {
      V3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
      for (size_t i = 0; i + 2u < p.positions.size(); i += 3u) {
        mn.x = std::min(mn.x, p.positions[i]);      mx.x = std::max(mx.x, p.positions[i]);
        mn.y = std::min(mn.y, p.positions[i + 1u]); mx.y = std::max(mx.y, p.positions[i + 1u]);
        mn.z = std::min(mn.z, p.positions[i + 2u]); mx.z = std::max(mx.z, p.positions[i + 2u]);
      }
      hyoid_c = {0.5f * (mn.x + mx.x), 0.5f * (mn.y + mx.y), 0.5f * (mn.z + mx.z)};
      found_hyoid = true;
      break;
    }
  }
  if (!found_hyoid) {
    for (const auto& p : skel.parts) {
      if (p.name == "Jaw" && !p.positions.empty()) {
        V3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
        for (size_t i = 0; i + 2u < p.positions.size(); i += 3u) {
          mn.x = std::min(mn.x, p.positions[i]);      mx.x = std::max(mx.x, p.positions[i]);
          mn.y = std::min(mn.y, p.positions[i + 1u]); mx.y = std::max(mx.y, p.positions[i + 1u]);
          mn.z = std::min(mn.z, p.positions[i + 2u]); mx.z = std::max(mx.z, p.positions[i + 2u]);
        }
        hyoid_c = {0.5f * (mn.x + mx.x), mn.y - 0.022f * h_scale, mn.z + 0.35f * (mx.z - mn.z)};
        break;
      }
    }
  }

  // Laryngeal vertical landmarks anchored strictly beneath Hyoid (C3=Hyoid, C4-C5=Thyroid/Glottis, C6=Cricoid!)
  // Coupled hyolaryngeal deglutition excursion (+6.2 mm superior, +3.2 mm anterior during protective swallowing!)
  const bool is_swallow = (opt.state == LarynxGlotticState::SwallowingProtective);
  const float sw_elev_y = is_swallow ? (0.0062f * h_scale) : 0.0f;
  const float sw_ant_z  = is_swallow ? (0.0032f * h_scale) : 0.0f;
  const float y_hyoid   = hyoid_c.y;
  const float y_glottis = y_hyoid - 0.026f * h_scale + sw_elev_y;
  const float y_cricoid = y_glottis - 0.017f * h_scale;
  const float z_larynx  = hyoid_c.z - 0.002f * h_scale + sw_ant_z;
  const float x_mid     = hyoid_c.x;
  const float eff_epi_tilt_deg = opt.posterior_laryngoscopy_cutaway ? -26.0f : st.epiglottis_tilt_deg;
  const float eff_epi_tilt_rad = eff_epi_tilt_deg * kDeg2Rad;
  // Precompute shared epiglottic leaf lateral hinge anchor so aryepiglottic folds stay 100% attached in ALL states!
  const V3 epi_petiole{x_mid, y_glottis + 0.0065f * h_scale, z_larynx + 0.0115f * sex_l * h_scale};
  auto eval_epi_midline = [&](float fv) -> V3 {
    const float len_e = fv * 0.032f * h_scale;
    // Two-zone physiological retroflexion: distal blade bends gently further down over arytenoid hood in swallow!
    const float extra_bend = is_swallow ? (0.24f * fv * fv) : 0.0f;
    const float ang = eff_epi_tilt_rad + extra_bend;
    const float cy = epi_petiole.y + std::cos(ang) * len_e;
    const float cz = epi_petiole.z - std::sin(ang) * len_e - 0.0026f * std::sin(fv * kPi) * h_scale;
    return {x_mid, cy, cz};
  };

  const uint8_t m_lcart = static_cast<uint8_t>(BoneMaterialKind::LaryngealCartilage);
  const uint8_t m_tcart = static_cast<uint8_t>(BoneMaterialKind::TrachealCartilage);
  const uint8_t m_ecart = static_cast<uint8_t>(BoneMaterialKind::AuricularElasticCartilage);
  const uint8_t m_muco  = static_cast<uint8_t>(BoneMaterialKind::NasalRespiratoryMucosa);
  const uint8_t m_ging  = static_cast<uint8_t>(BoneMaterialKind::OralPalateGingiva);
  const uint8_t m_vocal = static_cast<uint8_t>(BoneMaterialKind::DenseTendon);
  const uint8_t m_malt  = static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt);
  const uint8_t m_mus   = static_cast<uint8_t>(BoneMaterialKind::SkeletalMuscleBelly);

  // ============================================================================================
  // 1. `Pharynx_LarynxFramework` — Dimorphic Thyroid Shield (Adam's Apple!), Cricoid,
  //    Rotating Arytenoids/Corniculates, Retroflexing Elastic Epiglottis & 5 Tracheal C-Rings!
  // ============================================================================================
  if (opt.include_cartilage_framework) {
    ProceduralBoneMesh fw{};
    fw.fma_id = "FMA55097";
    fw.name = "Pharynx_LarynxFramework";
    fw.material = BoneMaterialKind::LaryngealCartilage;
    fw.hounsfield_units = 95.0f;

    // 1A. Sexually Dimorphic Thyroid Cartilage (`Cartilago thyroidea`, 90 deg male keel vs 120 deg female arch!)
    {
      constexpr int kU = 18;
      constexpr int kV = 8;
      const float th_half_rad = (st.thyroid_angle_deg * 0.5f) * kDeg2Rad;
      const float lam_w = 0.026f * sex_l * h_scale;
      const float lam_h = 0.024f * sex_l * h_scale;
      // Male laryngeal prominence protrudes noticeably sharper anteriorly along the superior midline!
      const float keel_prom = (is_male ? 0.0052f : 0.0014f) * h_scale;
      const int u_start = opt.sagittal_cutaway_mode ? (kU / 2) : 0;
      const int u_span = kU - u_start;
      std::vector<V3> gp((u_span + 1) * (kV + 1)), gn((u_span + 1) * (kV + 1));
      for (int r = 0; r <= kV; ++r) {
        const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 = inferior border, 1 = superior notch
        for (int ci = 0; ci <= u_span; ++ci) {
          const int c = u_start + ci;
          const float fu = (static_cast<float>(c) / static_cast<float>(kU)) * 2.0f - 1.0f;  // -1 R -> 0 midline -> +1 L
          const float af = std::fabs(fu);
          const float sgn = (fu >= 0.0f) ? 1.0f : -1.0f;
          // Superior midline V-shaped thyroid notch (`Incisura thyroidea superior`)
          const float notch = std::exp(-std::pow(af / 0.18f, 2.0f)) * fv * 0.0046f * h_scale;
          const float x = x_mid + sgn * (std::sin(th_half_rad) * lam_w * std::pow(af, 0.90f));
          const float z = z_larynx + 0.0155f * sex_l * h_scale + keel_prom * (1.0f - af) * (0.35f + 0.65f * fv)
                          - std::cos(th_half_rad) * lam_w * af * 1.15f;
          const float y = (y_glottis - 0.0095f * h_scale) + fv * lam_h - notch;
          gp[static_cast<size_t>(r * (u_span + 1) + ci)] = {x, y, z};
          gn[static_cast<size_t>(r * (u_span + 1) + ci)] = norm3({sgn * std::cos(th_half_rad), 0.0f, std::sin(th_half_rad)});
        }
      }
      emit_curved_plate(fw, gp, gn, u_span, kV, 0.0014f * h_scale, m_lcart, 232u);

      // Superior & inferior thyroid horns (`Cornu superius` -> Hyoid, `Cornu inferius` -> Cricoid articulation)
      for (float sgn : {-1.0f, 1.0f}) {
        if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
        const float px = x_mid + sgn * std::sin(th_half_rad) * lam_w;
        const float pz = z_larynx + 0.0155f * sex_l * h_scale - std::cos(th_half_rad) * lam_w * 1.15f;
        emit_tube(fw, {{px, y_glottis + 0.012f * h_scale, pz}, {px * 0.96f, y_hyoid - 0.002f * h_scale, pz - 0.002f * h_scale}},
                  {0.0018f * h_scale, 0.0014f * h_scale}, {0.0018f * h_scale, 0.0014f * h_scale}, 7, m_lcart, 226u);
        emit_tube(fw, {{px, y_glottis - 0.008f * h_scale, pz}, {px * 0.88f, y_cricoid, pz + 0.002f * h_scale}},
                  {0.0018f * h_scale, 0.0015f * h_scale}, {0.0018f * h_scale, 0.0015f * h_scale}, 7, m_lcart, 224u);
      }
    }

    // 1B. Signet-Ring Cricoid Cartilage (`Cartilago cricoidea`: seamless closed ring or clean sagittal cutaway arc!)
    {
      constexpr int kSeg = 24;
      const float r_x = 0.0118f * sex_l * h_scale;
      const float r_z = 0.0122f * sex_l * h_scale;
      std::vector<V3> sp;
      std::vector<float> rx_v, ry_v;
      if (!opt.sagittal_cutaway_mode) {
        for (int k = 0; k < kSeg; ++k) {
          const float ang = static_cast<float>(k) / static_cast<float>(kSeg) * 2.0f * kPi;
          const float post_w = smoothstep01(-0.15f, 0.85f, -std::cos(ang));
          sp.push_back({x_mid + std::sin(ang) * r_x, y_cricoid + post_w * 0.0062f * h_scale, z_larynx + std::cos(ang) * r_z});
          rx_v.push_back(0.0018f * h_scale);
          ry_v.push_back((0.0032f + 0.0064f * post_w) * h_scale);
        }
        emit_closed_ring_tube(fw, sp, rx_v, ry_v, 8, m_lcart, 228u);
      } else {
        for (int k = 0; k <= kSeg / 2; ++k) {
          const float ang = static_cast<float>(k) / static_cast<float>(kSeg / 2) * kPi;  // 0 (+Z) -> +pi/2 (+X) -> pi (-Z)
          const float post_w = smoothstep01(-0.15f, 0.85f, -std::cos(ang));
          sp.push_back({x_mid + std::sin(ang) * r_x, y_cricoid + post_w * 0.0062f * h_scale, z_larynx + std::cos(ang) * r_z});
          rx_v.push_back(0.0018f * h_scale);
          ry_v.push_back((0.0032f + 0.0064f * post_w) * h_scale);
        }
        emit_tube(fw, sp, rx_v, ry_v, 8, m_lcart, 228u);
      }

      // Median Cricothyroid Ligament & Subglottic Collar bridging Thyroid inferior arch <-> Cricoid superior rim!
      constexpr int kCU = 12, kCV = 4;
      const int u0 = opt.sagittal_cutaway_mode ? (kCU / 2) : 0;
      const int uspan = kCU - u0;
      std::vector<V3> gp((uspan + 1) * (kCV + 1)), gn((uspan + 1) * (kCV + 1));
      for (int r = 0; r <= kCV; ++r) {
        const float fv = static_cast<float>(r) / static_cast<float>(kCV);
        const float y = (y_cricoid + 0.0020f * h_scale) + fv * ((y_glottis - 0.0085f * h_scale) - (y_cricoid + 0.0020f * h_scale));
        for (int ci = 0; ci <= uspan; ++ci) {
          const int c = u0 + ci;
          const float a = (-78.0f + 156.0f * static_cast<float>(c) / static_cast<float>(kCU)) * kDeg2Rad;
          const float rx_l = (0.0110f + 0.0016f * fv) * sex_l * h_scale;
          const float rz_l = (0.0115f + 0.0022f * fv) * sex_l * h_scale;
          gp[static_cast<size_t>(r * (uspan + 1) + ci)] = {x_mid + std::sin(a) * rx_l, y, z_larynx + std::cos(a) * rz_l};
          gn[static_cast<size_t>(r * (uspan + 1) + ci)] = norm3({std::sin(a), 0.0f, std::cos(a)});
        }
      }
      emit_curved_plate(fw, gp, gn, uspan, kCV, 0.00085f * h_scale, m_ecart, 220u);
    }

    // 1C. Paired Rotating Pyramidal Arytenoid & Corniculate Cartilages atop posterior Cricoid lamina!
    //     During protective swallowing, arytenoids tilt anteromedially (+2.2 mm) beneath the epiglottic tubercle!
    const float ary_sw_ant_z = is_swallow ? (0.0022f * h_scale) : 0.0f;
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      const float abd = (si == 0) ? st.arytenoid_abduction_l_01 : st.arytenoid_abduction_r_01;
      const float ax = x_mid + sgn * (0.0030f + 0.0052f * abd) * sex_l * h_scale;
      const float ay = y_glottis + 0.0015f * h_scale;
      const float az = z_larynx - 0.0102f * sex_l * h_scale + ary_sw_ant_z;
      emit_ellipsoid(fw, {ax, ay + 0.0022f * h_scale, az},
                     {0.0034f * h_scale, 0.0056f * h_scale, 0.0038f * h_scale}, 10, 8, m_lcart, 232u);
      const float vp_x = x_mid + sgn * (0.0004f + 0.0062f * abd) * sex_l * h_scale;
      emit_tube(fw, {{ax, ay - 0.0010f * h_scale, az}, {vp_x, y_glottis, az + 0.0052f * sex_l * h_scale}},
                {0.0018f * h_scale, 0.0010f * h_scale}, {0.0018f * h_scale, 0.0010f * h_scale}, 6, m_ecart, 236u);
      emit_ellipsoid(fw, {ax - sgn * 0.0006f * h_scale, ay + 0.0080f * h_scale, az - 0.0008f * h_scale + ary_sw_ant_z * 0.45f},
                     {0.0016f * h_scale, 0.0022f * h_scale, 0.0018f * h_scale}, 8, 6, m_ecart, 238u);
    }

    // 1D. Leaf-Shaped Elastic Epiglottis (`Epiglottis`) — coupled two-zone retroflexion sealing arytenoids in swallow!
    {
      constexpr int kU = 10;
      constexpr int kV = 12;
      const int u_start = opt.sagittal_cutaway_mode ? (kU / 2) : 0;
      const int u_span = kU - u_start;
      std::vector<V3> gp((u_span + 1) * (kV + 1)), gn((u_span + 1) * (kV + 1));
      for (int r = 0; r <= kV; ++r) {
        const float fv = static_cast<float>(r) / static_cast<float>(kV);
        const float leaf_w = (0.0028f + 0.0115f * std::sin(std::pow(fv, 0.72f) * kPi * 0.88f)) * sex_l * h_scale;
        const V3 mid_p = eval_epi_midline(fv);
        const float extra_bend = is_swallow ? (0.24f * fv * fv) : 0.0f;
        const float ang = eff_epi_tilt_rad + extra_bend;
        for (int ci = 0; ci <= u_span; ++ci) {
          const int c = u_start + ci;
          const float fu = (static_cast<float>(c) / static_cast<float>(kU)) * 2.0f - 1.0f;
          const float x = x_mid + fu * leaf_w;
          const float z = mid_p.z - (1.0f - fu * fu) * 0.0032f * h_scale;
          gp[static_cast<size_t>(r * (u_span + 1) + ci)] = {x, mid_p.y, z};
          gn[static_cast<size_t>(r * (u_span + 1) + ci)] = norm3({fu * 0.25f, std::sin(ang), std::cos(ang)});
        }
      }
      emit_curved_plate(fw, gp, gn, u_span, kV, 0.0012f * h_scale, m_ecart, 234u);
    }

    // 1E. Continuous Watertight Fibroelastic Tracheal Airway Wall (`Ligamenta anularia` + Posterior `M. trachealis`)
    //     + 5 Embedded Hyaline Tracheal C-Rings (`Cartilagines tracheales`) descending seamlessly from Cricoid!
    {
      constexpr int kTrU = 20;
      constexpr int kTrV = 12;
      const float y_top = y_cricoid - 0.0025f * h_scale;
      const float y_bot = y_cricoid - 0.0365f * h_scale;
      const float r_tr  = 0.0096f * sex_l * h_scale;
      if (!opt.sagittal_cutaway_mode) {
        // True periodic seamless double-walled D-shaped tracheal sleeve (zero internal seam, watertight top/bottom rims!)
        const float ht = 0.00080f * h_scale;
        const uint32_t vo0 = static_cast<uint32_t>(fw.positions.size() / 3u);
        for (int r = 0; r <= kTrV; ++r) {
          const float fv = static_cast<float>(r) / static_cast<float>(kTrV);
          const float y = y_bot + fv * (y_top - y_bot);
          const float ring_wave = 0.00035f * h_scale * std::cos(fv * 5.0f * 2.0f * kPi);
          for (int c = 0; c < kTrU; ++c) {
            const float fu = static_cast<float>(c) / static_cast<float>(kTrU);
            const float ang = (-180.0f + 360.0f * fu) * kDeg2Rad;
            const float post_flat = smoothstep01(-0.45f, -0.92f, std::cos(ang));
            const float rx_t = r_tr + ring_wave * (1.0f - post_flat);
            const float rz_t = (r_tr + ring_wave) * (1.0f - 0.24f * post_flat);
            const V3 n = norm3({std::sin(ang), 0.0f, std::cos(ang)});
            const V3 p{x_mid + std::sin(ang) * rx_t, y, z_larynx + std::cos(ang) * rz_t};
            push_pl_v(fw, p + n * ht, n, m_muco, 212u, {0.0f, 1.0f, 0.0f}, fu, fv);
          }
        }
        const uint32_t vi0 = static_cast<uint32_t>(fw.positions.size() / 3u);
        for (int r = 0; r <= kTrV; ++r) {
          const float fv = static_cast<float>(r) / static_cast<float>(kTrV);
          const float y = y_bot + fv * (y_top - y_bot);
          const float ring_wave = 0.00035f * h_scale * std::cos(fv * 5.0f * 2.0f * kPi);
          for (int c = 0; c < kTrU; ++c) {
            const float fu = static_cast<float>(c) / static_cast<float>(kTrU);
            const float ang = (-180.0f + 360.0f * fu) * kDeg2Rad;
            const float post_flat = smoothstep01(-0.45f, -0.92f, std::cos(ang));
            const float rx_t = r_tr + ring_wave * (1.0f - post_flat);
            const float rz_t = (r_tr + ring_wave) * (1.0f - 0.24f * post_flat);
            const V3 n = norm3({std::sin(ang), 0.0f, std::cos(ang)});
            const V3 p{x_mid + std::sin(ang) * rx_t, y, z_larynx + std::cos(ang) * rz_t};
            push_pl_v(fw, p - n * ht, n * -1.0f, m_muco, 192u, {0.0f, 1.0f, 0.0f}, fu, fv);
          }
        }
        for (int r = 0; r < kTrV; ++r) {
          for (int c = 0; c < kTrU; ++c) {
            const int cn = (c + 1) % kTrU;
            const uint32_t k00 = static_cast<uint32_t>(r * kTrU + c), k10 = static_cast<uint32_t>(r * kTrU + cn);
            const uint32_t k01 = static_cast<uint32_t>((r + 1) * kTrU + c), k11 = static_cast<uint32_t>((r + 1) * kTrU + cn);
            push_tri(fw, vo0 + k00, vo0 + k10, vo0 + k11); push_tri(fw, vo0 + k00, vo0 + k11, vo0 + k01);
            push_tri(fw, vi0 + k00, vi0 + k11, vi0 + k10); push_tri(fw, vi0 + k00, vi0 + k01, vi0 + k11);
          }
        }
        // Watertight bottom (`r = 0`) and top (`r = kTrV`) annular rims
        for (int c = 0; c < kTrU; ++c) {
          const uint32_t c0 = static_cast<uint32_t>(c), c1 = static_cast<uint32_t>((c + 1) % kTrU);
          push_tri(fw, vo0 + c0, vi0 + c0, vi0 + c1); push_tri(fw, vo0 + c0, vi0 + c1, vo0 + c1);
          const uint32_t t0 = static_cast<uint32_t>(kTrV * kTrU) + c0;
          const uint32_t t1 = static_cast<uint32_t>(kTrV * kTrU) + c1;
          push_tri(fw, vo0 + t1, vi0 + t1, vi0 + t0); push_tri(fw, vo0 + t1, vi0 + t0, vo0 + t0);
        }
      } else {
        const int u0 = kTrU / 2;
        const int uspan = kTrU - u0;
        std::vector<V3> gp((uspan + 1) * (kTrV + 1)), gn((uspan + 1) * (kTrV + 1));
        for (int r = 0; r <= kTrV; ++r) {
          const float fv = static_cast<float>(r) / static_cast<float>(kTrV);
          const float y = y_bot + fv * (y_top - y_bot);
          const float ring_wave = 0.00035f * h_scale * std::cos(fv * 5.0f * 2.0f * kPi);
          for (int ci = 0; ci <= uspan; ++ci) {
            const int c = u0 + ci;
            const float ang = (-180.0f + 360.0f * static_cast<float>(c) / static_cast<float>(kTrU)) * kDeg2Rad;
            const float post_flat = smoothstep01(-0.45f, -0.92f, std::cos(ang));
            const float rx_t = (r_tr + ring_wave * (1.0f - post_flat));
            const float rz_t = (r_tr + ring_wave) * (1.0f - 0.24f * post_flat);
            gp[static_cast<size_t>(r * (uspan + 1) + ci)] = {x_mid + std::sin(ang) * rx_t, y, z_larynx + std::cos(ang) * rz_t};
            gn[static_cast<size_t>(r * (uspan + 1) + ci)] = norm3({std::sin(ang), 0.0f, std::cos(ang)});
          }
        }
        emit_curved_plate(fw, gp, gn, uspan, kTrV, 0.00080f * h_scale, m_muco, 212u);
      }

      for (int ri = 0; ri < 5; ++ri) {
        const float y_r = y_cricoid - (0.0072f + static_cast<float>(ri) * 0.0062f) * h_scale;
        std::vector<V3> rsp;
        std::vector<float> rx_v, ry_v;
        constexpr int kSeg = 18;
        for (int k = 0; k <= kSeg; ++k) {
          const float a = (-125.0f + 250.0f * static_cast<float>(k) / static_cast<float>(kSeg)) * kDeg2Rad;
          const float px = x_mid + std::sin(a) * 0.0102f * sex_l * h_scale;
          if (opt.sagittal_cutaway_mode && px < x_mid - 0.001f) continue;
          rsp.push_back({px, y_r, z_larynx + std::cos(a) * 0.0102f * sex_l * h_scale});
          rx_v.push_back(0.00125f * h_scale);
          ry_v.push_back(0.00185f * h_scale);
        }
        if (rsp.size() >= 2u) emit_tube(fw, rsp, rx_v, ry_v, 8, m_tcart, 226u);
      }
    }

    rep.framework_triangles = fw.indices.size() / 3u;
    count_non_finite(fw, rep.non_finite_verts);
    ++rep.layers_built;
    skel.parts.push_back(std::move(fw));
  }

  // ============================================================================================
  // 2. `Larynx_VocalFoldsGlottis` — Pearlescent True Vocal Ligaments (`Plicae vocales`),
  //    False Vestibular Folds (`Plicae vestibulares`), Singer's Nodules & Reinke's Edema!
  // ============================================================================================
  if (opt.include_vocal_folds) {
    ProceduralBoneMesh vf{};
    vf.fma_id = "FMA55459";
    vf.name = "Larynx_VocalFoldsGlottis";
    vf.material = BoneMaterialKind::DenseTendon;
    vf.hounsfield_units = 62.0f;

    const float vf_len = st.vocal_fold_length_mm * 0.001f;
    const V3 ant_comm{x_mid, y_glottis, z_larynx + 0.0125f * sex_l * h_scale};
    const float reinke = clamp01(clin.reinke_edema_01);
    const float nod = clamp01(clin.vocal_nodules_01);
    const float gerd = clamp01(clin.laryngitis_gerd_01);
    const float bow = clamp01(clin.presbyphonia_bowing_01);

    const float ary_sw_ant_z = is_swallow ? (0.0022f * h_scale) : 0.0f;
    const bool is_phon = (opt.state == LarynxGlotticState::PhonationModal || opt.state == LarynxGlotticState::FalsettoHighPitch);
    const float fal_w = (opt.state == LarynxGlotticState::FalsettoHighPitch) ? 1.0f : 0.0f;
    const float wave_damp = std::max(0.25f, 1.0f - 0.50f * nod - 0.42f * reinke);
    const float wave_amp_m = is_phon ? ((0.00048f - 0.00024f * fal_w) * wave_damp * h_scale) : 0.0f;

    // Anterior Commissure Broyle's Ligament Bridge fusing bilateral true vocal folds cleanly onto inner thyroid keel!
    if (!opt.sagittal_cutaway_mode) {
      emit_ellipsoid(vf, ant_comm + V3{0.0f, 0.0f, 0.0006f * h_scale},
                     {0.0016f * h_scale, 0.0019f * h_scale, 0.0015f * h_scale}, 8, 6, m_vocal, 240u);
    }

    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      const float abd = (si == 0) ? st.arytenoid_abduction_l_01 : st.arytenoid_abduction_r_01;
      const float post_x = x_mid + sgn * (0.0005f + 0.0068f * abd) * sex_l * h_scale;
      const float post_z = ant_comm.z - vf_len + ary_sw_ant_z * 0.55f;

      // 2A. Sculpted Cover-Body Pearlescent True Vocal Fold (`Plica vocalis`) with Mucosal-Wave Geometry!
      std::vector<V3> tvf_sp;
      std::vector<float> rx_v, ry_v;
      constexpr int kSeg = 18;
      for (int k = 0; k <= kSeg; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kSeg);
        const float arch = std::sin(u * kPi);
        const float u_abd = (opt.state == LarynxGlotticState::Whisper) ? smoothstep01(0.55f, 1.0f, u) : u;
        const float bow_lat = is_swallow ? 0.0f : (sgn * (0.0015f * bow - 0.0012f * reinke) * arch * h_scale);
        const float x_ant = x_mid + sgn * (is_swallow ? 0.0003f : 0.0006f) * h_scale;
        const float x = x_ant + (post_x - x_ant) * u_abd + bow_lat;
        const float z = ant_comm.z + (post_z - ant_comm.z) * u;
        tvf_sp.push_back({x, y_glottis, z});
        const float thin_fal = 1.0f - 0.28f * fal_w;
        const float ed_bulge = 1.0f + 0.85f * reinke * arch;
        const float atrophy = 1.0f - 0.14f * bow;
        rx_v.push_back((0.0014f + 0.0012f * arch) * thin_fal * ed_bulge * atrophy * h_scale);
        ry_v.push_back((0.0016f + 0.0010f * arch) * thin_fal * ed_bulge * atrophy * h_scale);
      }
      const uint8_t m_tvf = (reinke > 0.55f) ? m_ging : m_vocal;
      emit_vocal_fold_mucosal_wave(vf, tvf_sp, rx_v, ry_v, sgn, wave_amp_m, 0.34f, fal_w, m_tvf, 242u);

      // 2B. Bilateral Vocal Fold Nodules ("Singer's Nodules") at exact anterior-middle 1/3 junction (`u = 0.36`)!
      if (nod > 0.12f) {
        const size_t ni = static_cast<size_t>(std::lround(0.36f * static_cast<float>(kSeg)));
        const V3 n_pt = tvf_sp[ni] + V3{-sgn * 0.0010f * h_scale, 0.0002f * h_scale, 0.0f};
        const float nr = (0.0009f + 0.0012f * nod) * h_scale;
        emit_ellipsoid(vf, n_pt, {nr * 0.95f, nr * 0.85f, nr * 1.35f}, 10, 8, m_vocal, 248u);
      }

      // 2C. False Vestibular Fold (`Plica vestibularis`) — compresses medially & inferiorly in swallow sphincter seal!
      std::vector<V3> fvf_sp;
      std::vector<float> frx, fry;
      const float sw_close = is_swallow ? 0.18f : 1.0f;
      const float sw_drop_y = is_swallow ? (-0.0012f * h_scale) : 0.0f;
      for (int k = 0; k <= 10; ++k) {
        const float u = static_cast<float>(k) / 10.0f;
        const float x = x_mid + sgn * ((0.0022f + 0.0066f * u) * sw_close + 0.0020f * abd * u) * sex_l * h_scale;
        const float z = ant_comm.z - u * (vf_len * 0.96f - ary_sw_ant_z * 0.45f);
        fvf_sp.push_back({x, y_glottis + 0.0048f * h_scale + sw_drop_y, z});
        const float a = std::sin(u * kPi);
        frx.push_back((0.0022f + 0.0014f * a) * h_scale);
        fry.push_back((0.0020f + 0.0012f * a) * h_scale);
      }
      emit_tube(vf, fvf_sp, frx, fry, 10, m_muco, 218u);

      // 2D. Coupled Aryepiglottic Fold anchored directly between live Arytenoid apex & exact Epiglottic lateral margin!
      const V3 ae0{x_mid + sgn * (0.0032f + 0.0048f * abd) * sex_l * h_scale,
                   y_glottis + 0.0085f * h_scale,
                   z_larynx - 0.0095f * sex_l * h_scale + ary_sw_ant_z};
      const V3 epi_lat_mid = eval_epi_midline(0.56f);
      const float epi_lat_w = (0.0028f + 0.0115f * std::sin(std::pow(0.56f, 0.72f) * kPi * 0.88f)) * sex_l * h_scale;
      const V3 ae1{x_mid + sgn * epi_lat_w * 0.94f, epi_lat_mid.y, epi_lat_mid.z};
      emit_tube(vf, {ae0, (ae0 + ae1) * 0.5f + V3{sgn * (is_swallow ? 0.0008f : 0.0018f) * h_scale, 0.0014f * h_scale, 0.0f}, ae1},
                {0.0020f * h_scale, 0.0022f * h_scale, 0.0018f * h_scale},
                {0.0022f * h_scale, 0.0024f * h_scale, 0.0020f * h_scale}, 8, m_muco, 216u);
    }

    // Posterior Commissure / Interarytenoid Mucosa Cushion (markedly thickened & crimson hyperemic in GERD laryngitis!)
    if (gerd > 0.12f || !opt.sagittal_cutaway_mode) {
      const float pc_r = (0.0024f + 0.0026f * gerd) * h_scale;
      emit_ellipsoid(vf, {x_mid, y_glottis + 0.0035f * h_scale, z_larynx - 0.0112f * sex_l * h_scale},
                     {0.0052f * sex_l * h_scale, pc_r, pc_r * 0.85f}, 10, 8, m_muco, gerd > 0.3f ? 202u : 220u);
    }

    rep.vocal_fold_triangles = vf.indices.size() / 3u;
    count_non_finite(vf, rep.non_finite_verts);
    ++rep.layers_built;
    skel.parts.push_back(std::move(vf));
  }

  // ============================================================================================
  // 3. `Pharynx_MucosaTonsils` — Nasopharynx (`Torus tubarius` + Eustachian Orifices + Adenoid),
  //    Oropharynx (Tonsillar Pillars + Brodsky 1-4 Palatine Tonsils) & Valleculae!
  // ============================================================================================
  if (opt.include_naso_oropharynx) {
    ProceduralBoneMesh ph{};
    ph.fma_id = "FMA46688";
    ph.name = "Pharynx_MucosaTonsils";
    ph.material = BoneMaterialKind::NasalRespiratoryMucosa;
    ph.hounsfield_units = 38.0f;

    const float y_oro = y_hyoid + 0.030f * h_scale;
    const float y_naso = y_hyoid + 0.072f * h_scale;
    const float z_post = z_larynx - 0.0185f * h_scale;

    // 3A. Posterior & Lateral Pharyngeal Mucosal Wall (omitted in laryngoscopy cutaway so glottis is unobstructed!)
    if (!opt.posterior_laryngoscopy_cutaway) {
      constexpr int kU = 14;
      constexpr int kV = 12;
      const int u_start = opt.sagittal_cutaway_mode ? (kU / 2) : 0;
      const int u_span = kU - u_start;
      std::vector<V3> gp((u_span + 1) * (kV + 1)), gn((u_span + 1) * (kV + 1));
      for (int r = 0; r <= kV; ++r) {
        const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 = hypopharynx, 1 = nasopharyngeal roof
        const float y = y_cricoid + fv * (y_naso + 0.014f * h_scale - y_cricoid);
        const float rx = (0.0155f + 0.0055f * std::sin(fv * kPi)) * h_scale;
        const float rz = 0.0125f * h_scale;
        for (int ci = 0; ci <= u_span; ++ci) {
          const int c = u_start + ci;
          const float a = (-105.0f + 210.0f * static_cast<float>(c) / static_cast<float>(kU)) * kDeg2Rad;
          const float x = x_mid + std::sin(a) * rx;
          const float z = z_post + (1.0f - std::cos(a)) * rz;
          gp[static_cast<size_t>(r * (u_span + 1) + ci)] = {x, y, z};
          gn[static_cast<size_t>(r * (u_span + 1) + ci)] = norm3({-std::sin(a), 0.0f, std::cos(a)});
        }
      }
      emit_curved_plate(ph, gp, gn, u_span, kV, 0.0014f * h_scale, m_muco, 206u);
    }

    // 3B. Nasopharyngeal Adenoid (`Tonsilla pharyngealis`) at posterosuperior vault (involutes gently with age!)
    const float aden_age = 1.0f - 0.45f * smoothstep01(25.0f, 70.0f, static_cast<float>(genome.age_years));
    emit_ellipsoid(ph, {x_mid, y_naso + 0.0075f * h_scale, z_post + 0.0030f * h_scale},
                   {0.0085f * h_scale, 0.0055f * aden_age * h_scale, 0.0042f * aden_age * h_scale},
                   12, 8, m_malt, 224u, 0.16f);

    // 3C. Bilateral Eustachian Tube Cushion (`Torus tubarius`) + Salpingopharyngeal Fold & Palatine Tonsils!
    const float ton_sc = 1.0f + 0.85f * clamp01(clin.tonsillar_hypertrophy_01);
    for (float sgn : {-1.0f, 1.0f}) {
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      // Horseshoe cartilage cushion (`Torus tubarius`) framing Eustachian orifice on lateral nasopharynx wall!
      std::vector<V3> tor_sp;
      std::vector<float> trx, try_v;
      for (int k = 0; k <= 10; ++k) {
        const float a = (-0.85f + 1.70f * static_cast<float>(k) / 10.0f) * kPi * 0.72f;
        tor_sp.push_back({x_mid + sgn * 0.0155f * h_scale,
                          y_naso + std::cos(a) * 0.0052f * h_scale,
                          z_post + 0.0085f * h_scale + std::sin(a) * 0.0048f * h_scale});
        trx.push_back(0.0020f * h_scale);
        try_v.push_back(0.0022f * h_scale);
      }
      emit_tube(ph, tor_sp, trx, try_v, 8, m_ecart, 226u);

      // Bilateral Crypt-Pitted Palatine Tonsil (`Tonsilla palatina` — Brodsky Grade 1-4!)
      const V3 ton_c{x_mid + sgn * (0.0152f - 0.0038f * clin.tonsillar_hypertrophy_01) * h_scale,
                     y_oro, z_post + 0.0145f * h_scale};
      emit_ellipsoid(ph, ton_c, {0.0052f * ton_sc * h_scale, 0.0095f * ton_sc * h_scale, 0.0068f * ton_sc * h_scale},
                     12, 10, m_malt, 228u, 0.22f);

      // Anterior (`Arcus palatoglossus`) & Posterior (`Arcus palatopharyngeus`) Tonsillar Pillars framing each tonsil!
      emit_tube(ph,
                {{x_mid + sgn * 0.012f * h_scale, y_oro + 0.013f * h_scale, z_post + 0.020f * h_scale},
                 {x_mid + sgn * 0.016f * h_scale, y_oro,                    z_post + 0.021f * h_scale},
                 {x_mid + sgn * 0.017f * h_scale, y_oro - 0.013f * h_scale, z_post + 0.018f * h_scale}},
                {0.0018f * h_scale, 0.0020f * h_scale, 0.0018f * h_scale},
                {0.0018f * h_scale, 0.0020f * h_scale, 0.0018f * h_scale}, 7, m_ging, 218u);
      emit_tube(ph,
                {{x_mid + sgn * 0.011f * h_scale, y_oro + 0.013f * h_scale, z_post + 0.012f * h_scale},
                 {x_mid + sgn * 0.015f * h_scale, y_oro,                    z_post + 0.009f * h_scale},
                 {x_mid + sgn * 0.015f * h_scale, y_oro - 0.015f * h_scale, z_post + 0.007f * h_scale}},
                {0.0018f * h_scale, 0.0020f * h_scale, 0.0018f * h_scale},
                {0.0018f * h_scale, 0.0020f * h_scale, 0.0018f * h_scale}, 7, m_ging, 214u);
    }

    rep.mucosa_tonsil_triangles = ph.indices.size() / 3u;
    count_non_finite(ph, rep.non_finite_verts);
    ++rep.layers_built;
    skel.parts.push_back(std::move(ph));
  }

  // ============================================================================================
  // 4. `Larynx_IntrinsicMuscles` — Posterior/Lateral Cricoarytenoid (PCA/LCA), Cricothyroid (CT),
  //    Thyroarytenoid/Vocalis (TA) & Interarytenoid!
  // ============================================================================================
  if (opt.include_intrinsic_muscles) {
    ProceduralBoneMesh mus{};
    mus.fma_id = "FMA46566";
    mus.name = "Larynx_IntrinsicMuscles";
    mus.material = BoneMaterialKind::SkeletalMuscleBelly;
    mus.hounsfield_units = 55.0f;

    for (float sgn : {-1.0f, 1.0f}) {
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      // 4A. Posterior Cricoarytenoid (`M. cricoarytenoideus posterior` — SOLE glottic abductor!)
      emit_tube(mus,
                {{x_mid + sgn * 0.0022f * h_scale, y_cricoid - 0.0025f * h_scale, z_larynx - 0.0135f * sex_l * h_scale},
                 {x_mid + sgn * 0.0092f * sex_l * h_scale, y_glottis + 0.0005f * h_scale, z_larynx - 0.0110f * sex_l * h_scale}},
                {0.0032f * h_scale, 0.0022f * h_scale}, {0.0020f * h_scale, 0.0018f * h_scale}, 8, m_mus, 214u);

      // 4B. Lateral Cricoarytenoid (`M. cricoarytenoideus lateralis` — glottic adductor!)
      emit_tube(mus,
                {{x_mid + sgn * 0.0118f * sex_l * h_scale, y_cricoid + 0.0025f * h_scale, z_larynx + 0.0015f * h_scale},
                 {x_mid + sgn * 0.0085f * sex_l * h_scale, y_glottis + 0.0008f * h_scale, z_larynx - 0.0095f * sex_l * h_scale}},
                {0.0022f * h_scale, 0.0018f * h_scale}, {0.0026f * h_scale, 0.0018f * h_scale}, 7, m_mus, 216u);

      // 4C. Cricothyroid (`M. cricothyroideus` — primary pitch tensor tilting thyroid forward for falsetto!)
      emit_tube(mus,
                {{x_mid + sgn * 0.0065f * sex_l * h_scale, y_cricoid - 0.0005f * h_scale, z_larynx + 0.0115f * sex_l * h_scale},
                 {x_mid + sgn * 0.0135f * sex_l * h_scale, y_glottis - 0.0075f * h_scale, z_larynx + 0.0065f * sex_l * h_scale}},
                {0.0028f * h_scale, 0.0030f * h_scale}, {0.0018f * h_scale, 0.0018f * h_scale}, 8, m_mus, 224u);

      // 4D. Thyroarytenoid / Vocalis belly flanking lateral aspect of each true vocal ligament!
      emit_tube(mus,
                {{x_mid + sgn * 0.0032f * h_scale, y_glottis - 0.0005f * h_scale, z_larynx + 0.0112f * sex_l * h_scale},
                 {x_mid + sgn * 0.0075f * sex_l * h_scale, y_glottis - 0.0005f * h_scale, z_larynx - 0.0082f * sex_l * h_scale}},
                {0.0022f * h_scale, 0.0022f * h_scale}, {0.0028f * h_scale, 0.0026f * h_scale}, 8, m_mus, 212u);
    }

    // 4E. Transverse Interarytenoid (`M. arytenoideus transversus` — unpaired posterior glottic closer!)
    if (!opt.sagittal_cutaway_mode) {
      emit_tube(mus,
                {{x_mid - 0.0065f * sex_l * h_scale, y_glottis + 0.0028f * h_scale, z_larynx - 0.0125f * sex_l * h_scale},
                 {x_mid + 0.0065f * sex_l * h_scale, y_glottis + 0.0028f * h_scale, z_larynx - 0.0125f * sex_l * h_scale}},
                {0.0018f * h_scale, 0.0018f * h_scale}, {0.0032f * h_scale, 0.0032f * h_scale}, 8, m_mus, 210u);
    }

    rep.muscle_triangles = mus.indices.size() / 3u;
    count_non_finite(mus, rep.non_finite_verts);
    ++rep.layers_built;
    skel.parts.push_back(std::move(mus));
  }

  const float sag_scale = opt.sagittal_cutaway_mode ? 0.45f : 1.0f;
  rep.valid = (rep.non_finite_verts == 0u && rep.layers_built > 0u &&
               (!opt.include_cartilage_framework ||
                rep.framework_triangles > static_cast<size_t>(400.0f * sag_scale)) &&
               (!opt.include_vocal_folds ||
                rep.vocal_fold_triangles > static_cast<size_t>(180.0f * sag_scale)) &&
               (!opt.include_naso_oropharynx ||
                rep.mucosa_tonsil_triangles > static_cast<size_t>(200.0f * sag_scale)) &&
               (!opt.include_intrinsic_muscles ||
                rep.muscle_triangles > static_cast<size_t>(110.0f * sag_scale)));
  return rep;
}

}  // namespace bs::anatomy
