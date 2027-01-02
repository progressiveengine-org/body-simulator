// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skin_thin_shell_xpbd.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 { float x = 0.0f; float y = 0.0f; float z = 0.0f; };

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float sqr(float v) noexcept { return v * v; }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

/// Outward-biased asymmetric hanging skin fold profile in [0..1] (rounded upper slope, crisp lower overhang lip).
inline float hanging_fold_crest(float phase) noexcept {
  const float s = std::sin(phase + 0.35f * std::sin(phase));
  return std::pow(clamp01(0.5f + 0.5f * s), 1.35f);
}

inline int64_t seam_key(const V3& p) noexcept {
  const int64_t ix = static_cast<int64_t>(std::llround(p.x * 4000.0f)) + 100000;
  const int64_t iy = static_cast<int64_t>(std::llround(p.y * 4000.0f)) + 100000;
  const int64_t iz = static_cast<int64_t>(std::llround(p.z * 4000.0f)) + 100000;
  return ((ix & 0x1FFFFFLL) << 42) | ((iy & 0x1FFFFFLL) << 21) | (iz & 0x1FFFFFLL);
}

inline int64_t grid_cell_key(int ix, int iy, int iz) noexcept {
  const int64_t kx = static_cast<int64_t>(ix + 100000);
  const int64_t ky = static_cast<int64_t>(iy + 100000);
  const int64_t kz = static_cast<int64_t>(iz + 100000);
  return ((kx & 0x1FFFFFLL) << 42) | ((ky & 0x1FFFFFLL) << 21) | (kz & 0x1FFFFFLL);
}

inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32) | static_cast<uint64_t>(std::max(a, b));
}

float eval_asym_wave(const V3& pn, uint32_t seed) noexcept {
  const float ph1 = static_cast<float>(seed & 0xFFu) * 0.0245f;
  const float ph2 = static_cast<float>((seed >> 8u) & 0xFFu) * 0.0245f;
  return 0.62f * std::sin(pn.x * 7.3f + pn.y * 11.4f + pn.z * 5.9f + ph1) +
         0.38f * std::cos(pn.x * 13.7f - pn.y * 19.2f + pn.z * 9.1f + ph2);
}

/// Live body-frame-invariant landmarks extracted from bones & skin shells (aligns canonical AND `hannah_moeller`!).
struct BodyLandmarks {
  V3 sh_l{ 0.176f, 1.340f, -0.020f}, sh_r{-0.176f, 1.340f, -0.020f};
  V3 el_l{ 0.205f, 1.045f, -0.024f}, el_r{-0.205f, 1.045f, -0.024f};
  V3 wr_l{ 0.262f, 0.840f, -0.020f}, wr_r{-0.262f, 0.840f, -0.020f};
  V3 pat_l{ 0.088f, 0.478f, 0.032f}, pat_r{-0.088f, 0.478f, 0.032f};
  float subgl_yn = 0.776f, asis_yn = 0.946f;
  std::array<float, 16> torso_cz{};

  float eval_cz(float yn) const noexcept {
    const float f = std::clamp(yn * 10.0f, 0.0f, 14.999f);
    const size_t i0 = static_cast<size_t>(std::floor(f));
    const size_t i1 = std::min<size_t>(15u, i0 + 1u);
    const float t = clamp01(f - static_cast<float>(i0));
    return torso_cz[i0] * (1.0f - t) + torso_cz[i1] * t;
  }
};

void proj_segment(const V3& p, const V3& a, const V3& b, float& u_out, float& rad_out) noexcept {
  const V3 ab = b - a;
  u_out = dot3(p - a, ab) / std::max(1e-6f, dot3(ab, ab));
  rad_out = len3(p - (a + ab * clamp01(u_out)));
}

BodyLandmarks extract_body_landmarks(
    const ProceduralSkeleton& skel,
    const ProceduralBoneMesh* skin_tor,
    const ProceduralBoneMesh* skin_lmb,
    float st_scale) {
  BodyLandmarks lm{};
  lm.sh_l = lm.sh_l * st_scale; lm.sh_r = lm.sh_r * st_scale;
  lm.el_l = lm.el_l * st_scale; lm.el_r = lm.el_r * st_scale;
  lm.wr_l = lm.wr_l * st_scale; lm.wr_r = lm.wr_r * st_scale;
  lm.pat_l = lm.pat_l * st_scale; lm.pat_r = lm.pat_r * st_scale;
  const float inv_s = 1.0f / std::max(0.55f, st_scale);

  std::array<double, 16> zsum{};
  std::array<size_t, 16> zcnt{};
  auto accum_cz = [&](const ProceduralBoneMesh* m, bool limbs) {
    if (!m) return;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      const float x = m->positions[i * 3u], y = m->positions[i * 3u + 1u], z = m->positions[i * 3u + 2u];
      const float yn = y * inv_s;
      if (limbs && (yn > 0.78f || std::fabs(x) * inv_s > 0.22f)) continue;
      const size_t b = static_cast<size_t>(std::clamp(static_cast<int>(std::floor(yn * 10.0f)), 0, 15));
      zsum[b] += static_cast<double>(z); ++zcnt[b];
    }
  };
  accum_cz(skin_tor, false); accum_cz(skin_lmb, true);
  for (size_t b = 0u; b < 16u; ++b) {
    lm.torso_cz[b] = (zcnt[b] > 0u) ? static_cast<float>(zsum[b] / static_cast<double>(zcnt[b])) : 0.0f;
  }
  for (size_t b = 0u; b < 16u; ++b) {
    if (zcnt[b] > 0u) continue;
    for (size_t off = 1u; off < 16u; ++off) {
      if (b >= off && zcnt[b - off] > 0u) { lm.torso_cz[b] = lm.torso_cz[b - off]; break; }
      if (b + off < 16u && zcnt[b + off] > 0u) { lm.torso_cz[b] = lm.torso_cz[b + off]; break; }
    }
  }
  std::array<float, 16> cz_sm = lm.torso_cz;
  for (size_t b = 1u; b < 15u; ++b) {
    cz_sm[b] = 0.25f * lm.torso_cz[b - 1u] + 0.50f * lm.torso_cz[b] + 0.25f * lm.torso_cz[b + 1u];
  }
  lm.torso_cz = cz_sm;

  auto band_ctr = [](const ProceduralBoneMesh& pt, int mode, V3& out) -> bool {
    const size_t nv = pt.positions.size() / 3u;
    if (nv < 4u) return false;
    float y0 = 1e9f, y1 = -1e9f;
    for (size_t i = 0u; i < nv; ++i) { y0 = std::min(y0, pt.positions[i * 3u + 1u]); y1 = std::max(y1, pt.positions[i * 3u + 1u]); }
    const float thr = (mode > 0) ? (y1 - 0.14f * std::max(0.01f, y1 - y0)) : (y0 + 0.14f * std::max(0.01f, y1 - y0));
    V3 acc{}; size_t cnt = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      const float y = pt.positions[i * 3u + 1u];
      if (mode == 0 || (mode > 0 ? (y >= thr) : (y <= thr))) {
        acc.x += pt.positions[i * 3u]; acc.y += y; acc.z += pt.positions[i * 3u + 2u]; ++cnt;
      }
    }
    if (cnt == 0u) return false;
    out = acc * (1.0f / static_cast<float>(cnt));
    return true;
  };

  bool has_hl = false, has_hr = false, has_ul = false, has_ur = false, has_pl = false, has_pr = false;
  float pelv_lo = 1e9f, pelv_hi = -1e9f;
  for (const auto& pt : skel.parts) {
    if (pt.positions.empty()) continue;
    if (pt.name == "Patella_L") has_pl = band_ctr(pt, 0, lm.pat_l);
    else if (pt.name == "Patella_R") has_pr = band_ctr(pt, 0, lm.pat_r);
    else if (pt.name == "Humerus_L") { has_hl = band_ctr(pt, 1, lm.sh_l) && band_ctr(pt, -1, lm.el_l); }
    else if (pt.name == "Humerus_R") { has_hr = band_ctr(pt, 1, lm.sh_r) && band_ctr(pt, -1, lm.el_r); }
    else if (pt.name == "Ulna_L") { has_ul = band_ctr(pt, -1, lm.wr_l); if (!has_hl) (void)band_ctr(pt, 1, lm.el_l); }
    else if (pt.name == "Ulna_R") { has_ur = band_ctr(pt, -1, lm.wr_r); if (!has_hr) (void)band_ctr(pt, 1, lm.el_r); }
    else if (pt.name == "Pelvis_L" || pt.name == "Pelvis_R") {
      for (size_t i = 0u; i < pt.positions.size() / 3u; ++i) {
        const float y = pt.positions[i * 3u + 1u];
        pelv_lo = std::min(pelv_lo, y); pelv_hi = std::max(pelv_hi, y);
      }
    }
  }
  if (pelv_lo < pelv_hi) {
    lm.subgl_yn = std::clamp(pelv_lo * inv_s + 0.012f, 0.745f, 0.805f);
    lm.asis_yn = std::clamp(pelv_hi * inv_s - 0.032f, 0.915f, 0.975f);
  }
  if (skin_lmb && skin_lmb->vertex_joint_id.size() == skin_lmb->positions.size() / 3u) {
    const size_t nv = skin_lmb->positions.size() / 3u;
    auto j_ext = [&](RigJointId jid, bool top, V3& out) {
      float y0 = 1e9f, y1 = -1e9f;
      for (size_t i = 0u; i < nv; ++i) {
        if (skin_lmb->vertex_joint_id[i] == static_cast<uint8_t>(jid)) {
          y0 = std::min(y0, skin_lmb->positions[i * 3u + 1u]); y1 = std::max(y1, skin_lmb->positions[i * 3u + 1u]);
        }
      }
      if (y0 >= y1) return;
      const float thr = top ? (y1 - 0.14f * (y1 - y0)) : (y0 + 0.14f * (y1 - y0));
      V3 acc{}; size_t cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        const float y = skin_lmb->positions[i * 3u + 1u];
        if (skin_lmb->vertex_joint_id[i] == static_cast<uint8_t>(jid) && (top ? (y >= thr) : (y <= thr))) {
          acc.x += skin_lmb->positions[i * 3u]; acc.y += y; acc.z += skin_lmb->positions[i * 3u + 2u]; ++cnt;
        }
      }
      if (cnt > 0u) out = acc * (1.0f / static_cast<float>(cnt));
    };
    if (!has_hl) { j_ext(RigJointId::UpperArmL, true, lm.sh_l); j_ext(RigJointId::UpperArmL, false, lm.el_l); }
    if (!has_hr) { j_ext(RigJointId::UpperArmR, true, lm.sh_r); j_ext(RigJointId::UpperArmR, false, lm.el_r); }
    if (!has_ul) j_ext(RigJointId::ForearmL, false, lm.wr_l);
    if (!has_ur) j_ext(RigJointId::ForearmR, false, lm.wr_r);
    if (!has_pl) j_ext(RigJointId::LowerLegL, true, lm.pat_l);
    if (!has_pr) j_ext(RigJointId::LowerLegR, true, lm.pat_r);
  }
  return lm;
}

/// Exact topological open-cuff lock (`0.000` on neck/wrist/ankle open boundary loops, feathered across 4-6 rings).
std::vector<float> compute_open_cuff_guard(
    const ProceduralBoneMesh& m,
    const std::unordered_map<int64_t, uint8_t>& seam_mask,
    const BodyLandmarks& lm,
    float st_scale,
    bool subdivided) {
  const size_t nv = m.positions.size() / 3u, nt = m.indices.size() / 3u;
  std::vector<float> guard(nv, 1.0f);
  if (nv < 3u || nt == 0u) return guard;

  std::vector<uint64_t> raw_e(nt * 3u);
  bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
    for (size_t t = tb; t < te; ++t) {
      const uint32_t a = m.indices[t * 3u], b = m.indices[t * 3u + 1u], c = m.indices[t * 3u + 2u];
      raw_e[t * 3u] = edge_key(a, b); raw_e[t * 3u + 1u] = edge_key(b, c); raw_e[t * 3u + 2u] = edge_key(c, a);
    }
  }, 16384u);
  const int max_r = subdivided ? 6 : 4;
  std::vector<int> ring(nv, max_r + 2);
  auto mark_open = [&](auto it0, auto it1) {
    std::sort(it0, it1);
    for (auto it = it0; it < it1;) {
      auto it2 = it + 1;
      while (it2 < it1 && *it2 == *it) ++it2;
      if (it2 - it == 1) {
        const uint32_t a = static_cast<uint32_t>(*it >> 32u), bv = static_cast<uint32_t>(*it & 0xFFFFFFFFu);
        if (a < nv) std::atomic_ref<int>(ring[a]).store(0, std::memory_order_relaxed);
        if (bv < nv) std::atomic_ref<int>(ring[bv]).store(0, std::memory_order_relaxed);
      }
      it = it2;
    }
  };
  if (nt < 16384u) {
    mark_open(raw_e.begin(), raw_e.end());
  } else {
    constexpr size_t kB = 16u;
    std::array<size_t, kB> cnt{}, off{};
    for (uint64_t ek : raw_e) ++cnt[(ek >> 32u) & (kB - 1u)];
    size_t sum = 0u;
    for (size_t b = 0u; b < kB; ++b) { off[b] = sum; sum += cnt[b]; }
    std::vector<uint64_t> b_edges(raw_e.size());
    auto cur = off;
    for (uint64_t ek : raw_e) b_edges[cur[(ek >> 32u) & (kB - 1u)]++] = ek;
    bs::parallel_for(0u, kB, [&](size_t b) {
      auto it0 = b_edges.begin() + static_cast<ptrdiff_t>(off[b]);
      mark_open(it0, it0 + static_cast<ptrdiff_t>(cnt[b]));
    }, 1u);
  }
  if (!seam_mask.empty()) {
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const auto sit = seam_mask.find(seam_key({m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]}));
        if (sit != seam_mask.end() && sit->second == 3u) ring[i] = 0;
      }
    }, 4096u);
  }

  std::vector<uint32_t> a_off(nv + 1u, 0u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = m.indices[t * 3u], b = m.indices[t * 3u + 1u], c = m.indices[t * 3u + 2u];
    if (a < nv && b < nv && c < nv) { a_off[a + 1u] += 2u; a_off[b + 1u] += 2u; a_off[c + 1u] += 2u; }
  }
  for (size_t i = 0u; i < nv; ++i) a_off[i + 1u] += a_off[i];
  std::vector<uint32_t> a_cur = a_off, a_nbr(a_off[nv]);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = m.indices[t * 3u], b = m.indices[t * 3u + 1u], c = m.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    a_nbr[a_cur[a]++] = b; a_nbr[a_cur[a]++] = c;
    a_nbr[a_cur[b]++] = a; a_nbr[a_cur[b]++] = c;
    a_nbr[a_cur[c]++] = a; a_nbr[a_cur[c]++] = b;
  }
  std::vector<uint32_t> frontier, next_frontier;
  frontier.reserve(nv / 8u);
  for (size_t i = 0u; i < nv; ++i) { if (ring[i] == 0) frontier.push_back(static_cast<uint32_t>(i)); }
  for (int r = 1; r <= max_r && !frontier.empty(); ++r) {
    next_frontier.clear();
    for (uint32_t u : frontier) {
      for (uint32_t k = a_off[u]; k < a_off[u + 1u]; ++k) {
        const uint32_t nb = a_nbr[k];
        if (ring[nb] > max_r) { ring[nb] = r; next_frontier.push_back(nb); }
      }
    }
    frontier.swap(next_frontier);
  }

  const float inv_s = 1.0f / std::max(0.55f, st_scale);
  const bool is_limbs = (m.name == "Skin_IntegumentLimbs");
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const float top_g = (ring[i] == 0) ? 0.0f : smoothstep01(0.5f, static_cast<float>(max_r) - 0.15f, static_cast<float>(ring[i]));
      const V3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
      const float yn = p.y * inv_s;
      const float d_wr = is_limbs ? (std::min(len3(p - lm.wr_l), len3(p - lm.wr_r)) * inv_s) : 1.0f;
      const float sp_g = (1.0f - smoothstep01(1.445f, 1.495f, yn)) *
                         smoothstep01(0.105f, 0.155f, yn) * smoothstep01(0.020f, 0.050f, d_wr);
      guard[i] = top_g * sp_g;
    }
  }, 4096u);
  return guard;
}

struct CutaneousCompartment {
  float pin_stiffness = 0.70f;
  float excess_area = 0.0f;
  float grav_weight = 0.40f;
  float bend_softness = 0.50f;
};

/// Peer-reviewed anatomical cutaneous retaining-ligament & gravitational draping compartment map.
CutaneousCompartment eval_cutaneous_compartment(
    const V3& p, const V3& n, const BodyLandmarks& lm, float cuff_guard,
    float st_scale, bool is_male, float elast_01, float asym_str, uint32_t asym_seed) noexcept {
  CutaneousCompartment out{};
  if (cuff_guard < 0.02f) { out.pin_stiffness = 1.0f; out.grav_weight = 0.0f; out.bend_softness = 0.0f; return out; }

  const float inv_s = 1.0f / std::max(0.55f, st_scale);
  const float xn = p.x * inv_s, yn = p.y * inv_s, zn = p.z * inv_s;
  const float z_rel = (p.z - lm.eval_cz(yn)) * inv_s;
  const float axn = std::fabs(xn), sgn_x = (xn >= 0.0f) ? 1.0f : -1.0f;
  const float asym = eval_asym_wave({xn, yn, zn}, asym_seed) * asym_str;
  const float ant_n = smoothstep01(0.08f, 0.58f, n.z);
  const float post_n = smoothstep01(0.08f, 0.58f, -n.z);
  const float med_n = smoothstep01(0.08f, 0.62f, -n.x * sgn_x);
  const float lat_n = smoothstep01(0.18f, 0.72f, n.x * sgn_x);
  const float left_bias = (sgn_x > 0.0f) ? (1.0f + 0.12f * asym_str) : (1.0f - 0.09f * asym_str);

  // 1. Retaining-ligament & bony-periosteal anchors (cuffs, clavicle, sternum, IMF, ASIS, inguinal, spine, patella, shin)
  float pin = std::max(0.24f, (1.0f - cuff_guard) * 0.98f);
  const float clav_pin = std::exp(-sqr((yn - (1.408f + 0.012f * sgn_x * asym_str * 0.008f)) / 0.020f)) *
                         ant_n * (1.0f - smoothstep01(0.15f, 0.20f, axn));
  const float stern_pin = std::exp(-sqr(axn / 0.022f)) * smoothstep01(1.16f, 1.24f, yn) *
                          (1.0f - smoothstep01(1.40f, 1.45f, yn)) * ant_n;
  const float imf_y = is_male ? 1.215f : (1.132f - 0.009f * sgn_x * asym_str);
  const float imf_pin = std::exp(-sqr((yn - imf_y) / 0.014f)) * smoothstep01(0.028f, 0.060f, axn) *
                        (1.0f - smoothstep01(0.145f, 0.185f, axn)) * ant_n;
  const float asis_pin = std::exp(-sqr((yn - lm.asis_yn) / 0.020f)) * smoothstep01(0.105f, 0.145f, axn);
  const float ing_pin = std::exp(-sqr((yn - (0.835f + 0.55f * std::max(0.0f, axn - 0.035f))) / 0.016f)) *
                        ant_n * (1.0f - smoothstep01(0.125f, 0.165f, axn));
  const float spine_pin = std::exp(-sqr(axn / 0.018f)) * smoothstep01(0.96f, 1.04f, yn) *
                          (1.0f - smoothstep01(1.42f, 1.48f, yn)) * post_n;
  const V3& pat = (sgn_x > 0.0f) ? lm.pat_l : lm.pat_r;
  const float pat_yn = pat.y * inv_s;
  const float pat_pin = std::exp(-sqr((yn - (pat_yn - 0.014f)) / 0.020f)) * ant_n *
                        (1.0f - smoothstep01(0.055f, 0.095f, std::fabs(p.x - pat.x) * inv_s));
  const float shin_pin = smoothstep01(0.12f, 0.18f, yn) *
                         (1.0f - smoothstep01(pat_yn - 0.065f, pat_yn - 0.020f, yn)) * smoothstep01(0.45f, 0.88f, n.z);
  pin = std::max(pin, std::max({clav_pin * 0.88f, stern_pin * 0.84f, imf_pin * (is_male ? 0.62f : 0.90f),
                                asis_pin * 0.78f, ing_pin * 0.84f, spine_pin * 0.86f, pat_pin * 0.52f, shin_pin * 0.84f}));

  float excess = 0.0f, grav = 0.35f, bend_soft = 0.45f;
  auto apply_pocket = [&](float w, float p_lo, float p_span, float ex_g, float gr_g, float bs_g) {
    if (w <= 0.01f) return;
    pin = std::min(pin, p_lo + p_span * (1.0f - w));
    excess = std::max(excess, ex_g * w);
    grav = std::max(grav, gr_g * w);
    bend_soft = std::max(bend_soft, bs_g * w);
  };

  // 2A. Female Mammary Envelope: breast shape and extreme pendulous ptosis are owned exclusively by
  //     `adipose_mammary_and_assembly` + `geriatric_ptosis_physics` so thin-shell XPBD never shreds or
  //     double-sculpts the breast surface into harsh triangular flaps.
  // 2B. Triceps Batwing Gravity Drape + Elbow & Forearm Crepe (live humerus & forearm axes)
  {
    const V3& sh = (sgn_x > 0.0f) ? lm.sh_l : lm.sh_r;
    const V3& el = (sgn_x > 0.0f) ? lm.el_l : lm.el_r;
    const V3& wr = (sgn_x > 0.0f) ? lm.wr_l : lm.wr_r;
    float u_ua = 0.0f, r_ua = 1e9f, u_fa = 0.0f, r_fa = 1e9f;
    proj_segment(p, sh, el, u_ua, r_ua);
    proj_segment(p, el, wr, u_fa, r_fa);
    const float r_uan = r_ua * inv_s, r_fan = r_fa * inv_s;
    if (u_ua > 0.14f && u_ua < 0.96f && r_uan < 0.095f && axn > 0.148f) {
      const float pm_dir = smoothstep01(-0.12f, 0.65f, -n.z * 0.72f - n.x * sgn_x * 0.60f);
      const float w_bat = smoothstep01(0.16f, 0.34f, u_ua) * (1.0f - smoothstep01(0.80f, 0.96f, u_ua)) *
                          (1.0f - smoothstep01(0.068f, 0.095f, r_uan)) * (0.35f + 0.65f * pm_dir) *
                          smoothstep01(0.148f, 0.180f, axn);
      apply_pocket(w_bat, 0.24f, 0.30f, 0.028f * (1.0f + 0.15f * asym), 0.92f * left_bias, 0.65f);
    }
    if (u_fa > -0.06f && u_fa < 0.76f && r_fan < 0.080f && axn > 0.150f) {
      const float w_fa = smoothstep01(-0.06f, 0.12f, u_fa) * (1.0f - smoothstep01(0.58f, 0.76f, u_fa)) *
                         (1.0f - smoothstep01(0.056f, 0.080f, r_fan)) * smoothstep01(0.150f, 0.180f, axn);
      apply_pocket(w_fa, 0.38f, 0.32f, 0.015f * (1.0f + 0.14f * asym), 0.42f, 0.55f);
    }
  }
  // 2C. Posterior Subscapular / Axillary Flank Wing Folds (smooth low-excess dermal drape, zero corduroy)
  if (yn > 1.04f && yn < 1.31f && axn > 0.055f && axn < 0.190f && z_rel < -0.010f) {
    const float w_sc = smoothstep01(1.04f, 1.12f, yn) * (1.0f - smoothstep01(1.23f, 1.31f, yn)) *
                       smoothstep01(0.055f, 0.105f, axn) * (1.0f - smoothstep01(0.155f, 0.190f, axn)) * post_n;
    apply_pocket(w_sc, 0.34f, 0.32f, 0.018f * (1.0f + 0.18f * asym), 0.52f * left_bias, 0.55f);
  }
  // 2D. Lax Abdominal Crepe Apron & Anterolateral Flank Folds
  if (yn > 0.855f && yn < 1.135f && axn < 0.185f && z_rel > -0.025f) {
    const float w_ab = smoothstep01(0.855f, 0.915f, yn) * (1.0f - smoothstep01(1.065f, 1.135f, yn)) *
                       (1.0f - smoothstep01(0.130f, 0.185f, axn)) * std::max(ant_n, 0.60f * lat_n);
    apply_pocket(w_ab, 0.28f, 0.32f, 0.024f * (1.0f + 0.16f * asym), 0.78f * left_bias, 0.62f);
  }
  // 2E. Double Subgluteal Banana-Fold Drapes, Lateral Hip Crepe & Medial Thigh Curtain
  if (yn > pat_yn + 0.075f && yn < 0.955f && axn < 0.195f) {
    const float w_gl = smoothstep01(lm.subgl_yn - 0.065f, lm.subgl_yn + 0.018f, yn) *
                       (1.0f - smoothstep01(0.885f, 0.950f, yn)) * post_n;
    const float w_mt = smoothstep01(pat_yn + 0.080f, pat_yn + 0.160f, yn) * (1.0f - smoothstep01(0.745f, 0.820f, yn)) *
                       smoothstep01(0.12f, 0.64f, med_n * 0.82f + ant_n * 0.35f) * (1.0f - smoothstep01(0.065f, 0.125f, axn));
    const float w_lh = smoothstep01(0.715f, 0.785f, yn) * (1.0f - smoothstep01(0.875f, 0.935f, yn)) * lat_n;
    apply_pocket(w_gl, 0.28f, 0.32f, 0.024f * (1.0f + 0.14f * asym), 0.82f * left_bias, 0.62f);
    apply_pocket(w_mt, 0.30f, 0.32f, 0.022f * (1.0f + 0.15f * asym), 0.70f * left_bias, 0.60f);
    apply_pocket(w_lh, 0.38f, 0.32f, 0.016f * (1.0f + 0.15f * asym), 0.48f, 0.52f);
  }
  // 2F. Suprapatellar Knee Accordion Pouch & Lax Posterior Popliteal Folds
  if (yn > pat_yn - 0.050f && yn < pat_yn + 0.130f && axn > 0.022f && axn < 0.195f) {
    const float dx_k = std::fabs(p.x - pat.x) * inv_s;
    const float x_env = 1.0f - smoothstep01(0.052f, 0.090f, dx_k);
    const float w_kp = smoothstep01(pat_yn + 0.008f, pat_yn + 0.038f, yn) *
                       (1.0f - smoothstep01(pat_yn + 0.088f, pat_yn + 0.128f, yn)) * x_env * ant_n;
    const float w_pop = smoothstep01(pat_yn - 0.048f, pat_yn - 0.012f, yn) *
                        (1.0f - smoothstep01(pat_yn + 0.052f, pat_yn + 0.092f, yn)) * x_env * post_n;
    apply_pocket(w_kp, 0.42f, 0.30f, 0.010f * (1.0f + 0.14f * asym), 0.34f * left_bias, 0.52f);
    apply_pocket(w_pop, 0.42f, 0.30f, 0.011f * (1.0f + 0.14f * asym), 0.36f, 0.50f);
  }
  // 2G. Upper-Chest Decolletage Crepe
  if (yn > 1.325f && yn < 1.400f && z_rel > 0.015f && axn > 0.018f && axn < 0.145f) {
    const float w_dc = smoothstep01(1.325f, 1.355f, yn) * (1.0f - smoothstep01(1.385f, 1.400f, yn)) * ant_n;
    apply_pocket(w_dc, 0.44f, 0.30f, 0.012f * (1.0f + 0.15f * asym), 0.38f, 0.50f);
  }

  out.pin_stiffness = clamp01(pin + (1.0f - elast_01) * (0.94f - pin));
  out.excess_area = excess * elast_01 * cuff_guard;
  out.grav_weight = grav * elast_01 * cuff_guard;
  out.bend_softness = clamp01(bend_soft * elast_01 * cuff_guard);
  return out;
}

struct EdgeConstraint { uint32_t i = 0u, j = 0u; float rest_len = 0.0f; };
struct HingeConstraint { uint32_t a = 0u, b = 0u, c = 0u, d = 0u; float rest_dihedral = 0.0f, bend_compliance = 0.01f; };

float compute_dihedral_angle(const V3& pa, const V3& pb, const V3& pc, const V3& pd) noexcept {
  const V3 e = pb - pa;
  const float el = len3(e);
  if (el < 1e-7f) return 0.0f;
  const V3 n1 = cross3(pb - pa, pc - pa), n2 = cross3(pd - pa, pb - pa);
  const float l1 = len3(n1), l2 = len3(n2);
  if (l1 < 1e-10f || l2 < 1e-10f) return 0.0f;
  const V3 u1 = n1 * (1.0f / l1), u2 = n2 * (1.0f / l2);
  return std::atan2(dot3(cross3(u1, u2), e * (1.0f / el)), std::clamp(dot3(u1, u2), -1.0f, 1.0f));
}

/// Deterministic 1T==NT bit-exact 2-barrier parallel smooth normal recomputation via int64 fixed-point accumulation.
void recompute_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u, nt = m.indices.size() / 3u;
  if (nv == 0u || nt == 0u) return;
  constexpr double kNormScale = 1.0e14;
  std::vector<int64_t> acc(nv * 3u, 0);
  bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
    for (size_t t = tb; t < te; ++t) {
      const uint32_t i0 = m.indices[t * 3u], i1 = m.indices[t * 3u + 1u], i2 = m.indices[t * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const V3 p0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
      const V3 p1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
      const V3 p2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
      const V3 fn = cross3(p1 - p0, p2 - p0);
      const int64_t qx = std::llround(std::clamp(static_cast<double>(fn.x) * kNormScale, -1.0e15, 1.0e15));
      const int64_t qy = std::llround(std::clamp(static_cast<double>(fn.y) * kNormScale, -1.0e15, 1.0e15));
      const int64_t qz = std::llround(std::clamp(static_cast<double>(fn.z) * kNormScale, -1.0e15, 1.0e15));
      for (uint32_t idx : {i0, i1, i2}) {
        std::atomic_ref<int64_t>(acc[idx * 3u]).fetch_add(qx, std::memory_order_relaxed);
        std::atomic_ref<int64_t>(acc[idx * 3u + 1u]).fetch_add(qy, std::memory_order_relaxed);
        std::atomic_ref<int64_t>(acc[idx * 3u + 2u]).fetch_add(qz, std::memory_order_relaxed);
      }
    }
  }, 8192u);
  m.normals.resize(nv * 3u);
  const double eps = 1e-8 * kNormScale;
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const double dx = static_cast<double>(acc[i * 3u]), dy = static_cast<double>(acc[i * 3u + 1u]), dz = static_cast<double>(acc[i * 3u + 2u]);
      const double l = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (l > eps) { m.normals[i * 3u] = static_cast<float>(dx / l); m.normals[i * 3u + 1u] = static_cast<float>(dy / l); m.normals[i * 3u + 2u] = static_cast<float>(dz / l); }
      else { m.normals[i * 3u] = 0.0f; m.normals[i * 3u + 1u] = 1.0f; m.normals[i * 3u + 2u] = 0.0f; }
    }
  }, 16384u);
}

/// Phase G7B Photo-Calibrated 90y Dermatochalasis Folding Pass:
/// Strictly 0.000 mm for `age_years <= 30.0`, full photo amplitude at `age = 85..95`,
/// full `hannah_moeller` support for `age_years > 45.0`, topological cuff lock (`0.000 mm`), zero bone poke-through.
void apply_geriatric_photo_calibrated_sculpt(
    ProceduralBoneMesh* skin_tor,
    ProceduralBoneMesh* skin_lmb,
    const BodyGenome& genome,
    const BodyLandmarks& lm,
    const std::unordered_map<int64_t, uint8_t>& seam_mask,
    float st_scale, bool is_male, float asym_str, uint32_t asym_seed, bool subdivided, bool update_ao) {
  const float age_f = static_cast<float>(genome.age_years);
  if (age_f <= 30.0f) return;
  const float ger_base = std::pow(clamp01(smoothstep01(30.0f, 88.0f, age_f)), 1.65f);
  const bool is_hannah_aged = (genome.preset_id == "hannah_moeller" && age_f > 45.0f);
  const float ger_90 = is_hannah_aged
                           ? std::max(ger_base, std::pow(clamp01(smoothstep01(45.0f, 86.0f, age_f)), 1.25f))
                           : ger_base;
  if (ger_90 < 0.008f) return;

  std::vector<ProceduralBoneMesh*> parts;
  if (skin_tor) parts.push_back(skin_tor);
  if (skin_lmb) parts.push_back(skin_lmb);
  if (parts.empty()) return;

  std::unordered_map<int64_t, V3> seam_n;
  if (skin_tor && skin_lmb) {
    auto add_n = [&](const ProceduralBoneMesh& m) {
      const size_t nv = m.positions.size() / 3u;
      if (m.normals.size() != nv * 3u) return;
      for (size_t i = 0u; i < nv; ++i) {
        const int64_t k = seam_key({m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]});
        const auto sit = seam_mask.find(k);
        if (sit != seam_mask.end() && sit->second == 3u) {
          seam_n[k] = seam_n[k] + V3{m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]};
        }
      }
    };
    add_n(*skin_tor); add_n(*skin_lmb);
    for (auto& kv : seam_n) kv.second = norm3(kv.second);
  }

  const float inv_s = 1.0f / std::max(0.55f, st_scale);
  for (auto* pt_ptr : parts) {
    ProceduralBoneMesh& pt = *pt_ptr;
    const size_t nv = pt.positions.size() / 3u;
    const bool has_n = (pt.normals.size() == nv * 3u);
    const auto cuff_guard = compute_open_cuff_guard(pt, seam_mask, lm, st_scale, subdivided);
    if (update_ao && pt.vertex_ao.size() != nv) pt.vertex_ao.assign(nv, 232u);

    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const float cg = cuff_guard[i];
      if (cg < 0.005f) continue;

      V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      V3 n = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]}) : V3{0.0f, 0.0f, 1.0f};
      const auto sn_it = seam_n.find(seam_key(p));
      if (sn_it != seam_n.end()) n = sn_it->second;

      const float xn = p.x * inv_s, yn = p.y * inv_s, zn = p.z * inv_s;
      const float z_rel = (p.z - lm.eval_cz(yn)) * inv_s;
      const float axn = std::fabs(xn), sx = (xn >= 0.0f) ? 1.0f : -1.0f;
      const float asym = eval_asym_wave({xn, yn, zn}, asym_seed) * asym_str;
      const float ant_n = smoothstep01(0.10f, 0.60f, n.z);
      const float post_n = smoothstep01(0.10f, 0.60f, -n.z);
      const float med_n = smoothstep01(0.10f, 0.62f, -n.x * sx);
      const float lat_n = smoothstep01(0.20f, 0.74f, n.x * sx);

      V3 dp{0.0f, 0.0f, 0.0f};
      float fold_ao = 0.0f;

      // (a) Subtle bony upper chest & supraclavicular hollows
      if (ant_n > 0.02f && yn > 1.28f && yn < 1.45f && axn < 0.170f) {
        const float up_ch = smoothstep01(1.28f, 1.34f, yn) * (1.0f - smoothstep01(1.40f, 1.45f, yn)) *
                            ant_n * (1.0f - smoothstep01(0.130f, 0.170f, axn));
        dp.z -= 0.0045f * up_ch * ger_90 * st_scale;
      }
      // (b) Breast envelope owned exclusively by adipose_mammary_and_assembly + geriatric_ptosis_physics (no double sculpt!).
      (void)is_male;
      // (c) Smooth Lax Abdominal Apron & Gentle Subcostal/Flank Drape (no harsh shelf steps!)
      if (yn > 0.855f && yn < 1.135f && axn < 0.185f && z_rel > -0.025f) {
        const float ab_env = smoothstep01(0.855f, 0.915f, yn) * (1.0f - smoothstep01(1.060f, 1.130f, yn)) *
                             (1.0f - smoothstep01(0.110f, 0.165f, axn)) * ant_n;
        if (ab_env > 0.01f) {
          const float y_ab = yn + 0.16f * (xn * xn) / 0.036f + 0.0045f * std::sin(xn * 18.0f) * asym_str;
          const float cr_ab = hanging_fold_crest((y_ab - 0.880f) * (2.0f * kPi / 0.030f) + 0.25f * asym);
          const float apron_w = smoothstep01(0.865f, 0.915f, yn) * (1.0f - smoothstep01(0.960f, 1.015f, yn)) *
                                (1.0f - smoothstep01(0.085f, 0.138f, axn));
          const float umb_hood = std::exp(-sqr((yn - 1.018f) / 0.016f)) * std::exp(-sqr(axn / 0.038f));
          dp = dp + n * ((0.0014f * cr_ab + 0.0020f * apron_w + 0.0012f * umb_hood) * ab_env * ger_90 * st_scale);
          dp.y -= (0.0042f * apron_w + 0.0018f * umb_hood + 0.0010f * cr_ab) * ab_env * ger_90 * st_scale;
          fold_ao = std::max(fold_ao, 0.11f * (1.0f - cr_ab) * ab_env);
        }
        const float sc_w = smoothstep01(0.955f, 1.020f, yn) * (1.0f - smoothstep01(1.105f, 1.155f, yn)) *
                           smoothstep01(0.060f, 0.100f, axn) * (1.0f - smoothstep01(0.148f, 0.185f, axn)) *
                           std::max(ant_n * 0.75f, lat_n);
        if (sc_w > 0.01f) {
          const float cr_fl = hanging_fold_crest((yn + 0.28f * z_rel) * (2.0f * kPi / 0.030f) + 0.40f * asym);
          dp = dp + n * ((0.0011f * cr_fl * lat_n) * sc_w * ger_90 * st_scale);
          dp.y -= (0.0022f * lat_n * sc_w) * ger_90 * st_scale;
          fold_ao = std::max(fold_ao, 0.09f * (1.0f - cr_fl) * sc_w);
        }
      }
      // (d) Gentle Triceps Batwing Gravity Drape + Smooth Elbow Crepe (live humerus/forearm axes)
      {
        const V3& sh = (sx > 0.0f) ? lm.sh_l : lm.sh_r;
        const V3& el = (sx > 0.0f) ? lm.el_l : lm.el_r;
        const V3& wr = (sx > 0.0f) ? lm.wr_l : lm.wr_r;
        float u_ua = 0.0f, r_ua = 1e9f, u_fa = 0.0f, r_fa = 1e9f;
        proj_segment(p, sh, el, u_ua, r_ua);
        proj_segment(p, el, wr, u_fa, r_fa);
        const float r_uan = r_ua * inv_s, r_fan = r_fa * inv_s;

        if (u_ua > 0.14f && u_ua < 0.96f && r_uan < 0.095f && axn > 0.148f) {
          const float ua_env = smoothstep01(0.16f, 0.34f, u_ua) * (1.0f - smoothstep01(0.80f, 0.95f, u_ua)) *
                               (1.0f - smoothstep01(0.068f, 0.095f, r_uan)) * smoothstep01(0.148f, 0.180f, axn);
          if (ua_env > 0.01f) {
            const float pm_w = smoothstep01(-0.10f, 0.65f, -n.z * 0.70f - n.x * sx * 0.62f);
            const float bat_w = ua_env * pm_w;
            const float cr_obl = hanging_fold_crest(
                (u_ua * 4.2f + (n.z * 0.95f - n.x * sx * 0.75f) * 1.6f) * kPi + 0.40f * asym);
            dp.y -= (0.0068f * bat_w + 0.0009f * cr_obl * bat_w) * ger_90 * st_scale;
            dp.x -= sx * (0.0022f * bat_w) * ger_90 * st_scale;
            dp.z -= (0.0026f * bat_w) * ger_90 * st_scale;
            dp = dp + n * ((0.0012f * cr_obl * bat_w) * ger_90 * st_scale);
            fold_ao = std::max(fold_ao, 0.11f * (1.0f - cr_obl) * bat_w);
          }
        }
        const float dy_el = (p.y - el.y) * inv_s;
        if (std::fabs(dy_el) < 0.065f && std::min(r_uan, r_fan) < 0.095f && axn > 0.150f) {
          const float el_env = std::exp(-sqr(dy_el / 0.036f)) *
                               (1.0f - smoothstep01(0.062f, 0.092f, std::min(r_uan, r_fan))) *
                               smoothstep01(0.150f, 0.180f, axn);
          if (el_env > 0.01f) {
            const float cr_el = hanging_fold_crest(dy_el * (2.0f * kPi / 0.024f) + 0.35f * asym);
            const float ol_pt = std::exp(-sqr(dy_el / 0.018f)) * post_n;
            dp = dp + n * ((0.0012f * cr_el + 0.0016f * ol_pt) * el_env * ger_90 * st_scale);
            dp.y -= (0.0014f * cr_el * el_env) * ger_90 * st_scale;
            fold_ao = std::max(fold_ao, 0.12f * (1.0f - cr_el) * el_env);
          }
        }
      }
      // (e) Smooth Suprapatellar Crescentic Knee Folds + Gentle Popliteal Crepe
      {
        const V3& pat = (sx > 0.0f) ? lm.pat_l : lm.pat_r;
        const float dy_k = (p.y - pat.y) * inv_s, dx_k = (p.x - pat.x) * inv_s, adx_k = std::fabs(dx_k);
        if (dy_k > -0.055f && dy_k < 0.120f && adx_k < 0.095f) {
          const float knee_asym = (sx > 0.0f) ? (1.0f + 0.14f * asym_str) : (1.0f - 0.10f * asym_str);
          const float x_env = 1.0f - smoothstep01(0.054f, 0.090f, adx_k);
          const float h_cresc = dy_k + 0.34f * (dx_k * dx_k) / 0.042f;
          const float w_sup = smoothstep01(0.000f, 0.020f, h_cresc) *
                              (1.0f - smoothstep01(0.070f, 0.106f, h_cresc)) * x_env * ant_n;
          if (w_sup > 0.01f) {
            const float cr_k = hanging_fold_crest((h_cresc - 0.008f) * (2.0f * kPi / 0.028f) + 0.28f * asym);
            dp = dp + n * (0.0009f * cr_k * w_sup * knee_asym * ger_90 * st_scale);
            dp.y -= ((0.0014f + 0.0009f * cr_k) * w_sup * knee_asym) * ger_90 * st_scale;
            fold_ao = std::max(fold_ao, 0.05f * (1.0f - cr_k) * w_sup);
          }
          const float pat_knob = std::exp(-sqr(dy_k / 0.026f)) * x_env * ant_n;
          const float med_ost = std::exp(-sqr((dy_k - 0.004f) / 0.025f)) * smoothstep01(0.22f, 0.78f, med_n);
          dp.z += 0.0018f * pat_knob * knee_asym * ger_90 * st_scale;
          dp.x -= sx * 0.0016f * med_ost * knee_asym * ger_90 * st_scale;

          const float w_pop = smoothstep01(-0.050f, -0.016f, dy_k) *
                              (1.0f - smoothstep01(0.050f, 0.088f, dy_k)) * x_env * post_n;
          if (w_pop > 0.01f) {
            const float cr_pop = hanging_fold_crest((dx_k + 0.12f * dy_k) * (2.0f * kPi / 0.024f) + 0.40f * asym);
            dp = dp + n * (0.0012f * cr_pop * w_pop * ger_90 * st_scale);
            dp.y -= 0.0016f * w_pop * ger_90 * st_scale;
            fold_ao = std::max(fold_ao, 0.10f * (1.0f - cr_pop) * w_pop);
          }
        }
      }
      // (f) Gentle Medial Thigh Soft Curtain
      {
        const float pat_yn = ((sx > 0.0f) ? lm.pat_l.y : lm.pat_r.y) * inv_s;
        if (yn > pat_yn + 0.075f && yn < 0.825f && axn < 0.145f) {
          const float am_n = smoothstep01(0.14f, 0.65f, med_n * 0.82f + ant_n * 0.40f);
          const float w_mt = smoothstep01(pat_yn + 0.080f, pat_yn + 0.155f, yn) *
                             (1.0f - smoothstep01(0.755f, 0.822f, yn)) * (1.0f - smoothstep01(0.075f, 0.138f, axn)) * am_n;
          if (w_mt > 0.01f) {
            const float cr_mt = hanging_fold_crest((z_rel + 0.22f * (yn - 0.66f) + 0.14f * axn) * (2.0f * kPi / 0.028f) + 0.45f * asym);
            dp = dp + n * (0.0014f * cr_mt * w_mt * ger_90 * st_scale);
            dp.y -= 0.0032f * w_mt * ger_90 * st_scale;
            fold_ao = std::max(fold_ao, 0.11f * (1.0f - cr_mt) * w_mt);
          }
        }
      }
      // (g) Smooth Subgluteal Banana-Fold Drapes & Deflated Glutes
      if (yn > 0.640f && yn < 0.955f && axn < 0.195f) {
        if (post_n > 0.02f) {
          const float gl_flat = smoothstep01(lm.subgl_yn + 0.008f, lm.subgl_yn + 0.068f, yn) *
                                (1.0f - smoothstep01(0.890f, 0.950f, yn)) * post_n;
          dp.z += 0.0062f * gl_flat * ger_90 * st_scale;
          const float y_ban = yn + 0.14f * std::max(0.0f, axn - 0.042f);
          const float x_gl = smoothstep01(0.014f, 0.045f, axn) * (1.0f - smoothstep01(0.145f, 0.188f, axn));
          const float ban1 = std::exp(-sqr((y_ban - lm.subgl_yn) / 0.015f)) * x_gl * post_n;
          const float sul1 = std::exp(-sqr((y_ban - (lm.subgl_yn - 0.019f)) / 0.010f)) * x_gl * post_n;
          const float ban2 = std::exp(-sqr((y_ban - (lm.subgl_yn - 0.034f)) / 0.015f)) * x_gl * post_n;
          const float sul2 = std::exp(-sqr((y_ban - (lm.subgl_yn - 0.052f)) / 0.010f)) * x_gl * post_n;
          dp.z += (-0.0028f * ban1 + 0.0010f * sul1 - 0.0022f * ban2 + 0.0008f * sul2) * ger_90 * st_scale;
          dp.y -= (0.0042f * ban1 + 0.0032f * ban2) * ger_90 * st_scale;
          fold_ao = std::max(fold_ao, 0.16f * std::max(sul1, 0.85f * sul2));
        }
        if (lat_n > 0.02f && yn > 0.720f && yn < 0.930f) {
          const float w_lh = smoothstep01(0.720f, 0.775f, yn) * (1.0f - smoothstep01(0.875f, 0.928f, yn)) * lat_n;
          if (w_lh > 0.01f) {
            const float cr_lh = hanging_fold_crest((yn - 0.55f * z_rel) * (2.0f * kPi / 0.030f) + 0.40f * asym);
            dp = dp + n * (0.0011f * cr_lh * w_lh * ger_90 * st_scale);
            dp.y -= 0.0016f * w_lh * ger_90 * st_scale;
            fold_ao = std::max(fold_ao, 0.08f * (1.0f - cr_lh) * w_lh);
          }
        }
      }
      // (h) Dorsal thoracolumbar scoliotic spinous bead ridge + subtle right-thoracic rib hump
      if (post_n > 0.02f && yn > 0.96f && yn < 1.42f && axn < 0.155f) {
        const float bk_env = smoothstep01(0.96f, 1.03f, yn) * (1.0f - smoothstep01(1.36f, 1.42f, yn)) * post_n;
        const float sc_x = 0.0095f * std::sin((yn - 1.04f) * (2.0f * kPi / 0.36f)) * asym_str;
        const float sp_bead = std::exp(-sqr((xn - sc_x) / 0.011f)) * (0.60f + 0.40f * sqr(0.5f + 0.5f * std::sin(yn * 265.0f)));
        const float parasp_h = std::exp(-sqr((std::fabs(xn - sc_x) - 0.024f) / 0.012f));
        const float rib_hump = std::exp(-sqr((xn + 0.065f) / 0.042f)) * std::exp(-sqr((yn - 1.24f) / 0.075f)) * asym_str;
        dp.z += (-0.0036f * sp_bead + 0.0020f * parasp_h - 0.0032f * rib_hump) * bk_env * ger_90 * st_scale;
      }
      // (i) Taut Achilles tendon cord w/ bilateral Kager hollows (normal-gated -> Hannah-safe!)
      if (post_n > 0.05f && yn > 0.115f && yn < 0.275f && axn > 0.025f && axn < 0.175f) {
        const float leg_cx = std::fabs((sx > 0.0f) ? lm.pat_l.x : lm.pat_r.x) * inv_s;
        const float ach_y = smoothstep01(0.115f, 0.148f, yn) * (1.0f - smoothstep01(0.225f, 0.275f, yn)) * post_n;
        const float ach_c = std::exp(-sqr((axn - leg_cx) / 0.0085f));
        const float kager = std::exp(-sqr((std::fabs(axn - leg_cx) - 0.017f) / 0.0085f));
        dp.z += (-0.0026f * ach_c + 0.0022f * kager) * ach_y * ger_90 * st_scale;
      }

      p = p + dp * cg;
      if (yn < 0.82f && axn < 0.032f) {
        const float min_x = 0.0018f * st_scale;
        if (xn > 0.0f && p.x < min_x) p.x = min_x;
        if (xn < 0.0f && p.x > -min_x) p.x = -min_x;
      }
      if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
        pt.positions[i * 3u] = p.x; pt.positions[i * 3u + 1u] = p.y; pt.positions[i * 3u + 2u] = p.z;
      }
      if (update_ao && fold_ao > 0.01f) {
        const float ao0 = static_cast<float>(pt.vertex_ao[i]) / 255.0f;
        const float ao1 = ao0 * (1.0f - std::min(0.32f, fold_ao) * ger_90 * cg);
        pt.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao1 * 255.0f), 72L, 255L));
      }
    }
    }, 2048u);
    recompute_normals(pt);
  }
}

}  // namespace

void subdivide_skin_mesh_4x(ProceduralBoneMesh& mesh) {
  const size_t nv_orig = mesh.positions.size() / 3u;
  const size_t ni_orig = mesh.indices.size();
  if (nv_orig < 3u || ni_orig < 3u) return;

  const bool has_n = (mesh.normals.size() == nv_orig * 3u), has_vm = (mesh.vertex_material.size() == nv_orig);
  const bool has_ao = (mesh.vertex_ao.size() == nv_orig), has_j1 = (mesh.vertex_joint_id.size() == nv_orig);
  const bool has_j2 = (mesh.vertex_joint_id_b.size() == nv_orig), has_jw = (mesh.vertex_joint_w_a.size() == nv_orig);
  const bool has_fb = (mesh.vertex_fiber_oct.size() == nv_orig * 2u), has_uv = (mesh.vertex_uv.size() == nv_orig * 2u);
  std::unordered_map<uint64_t, uint32_t> mid_map; mid_map.reserve(ni_orig);
  std::vector<std::pair<uint32_t, uint32_t>> uniq_edges; uniq_edges.reserve(ni_orig);
  auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
    const auto [it, ins] = mid_map.emplace(edge_key(a, b), static_cast<uint32_t>(nv_orig + uniq_edges.size()));
    if (ins) uniq_edges.emplace_back(a, b);
    return it->second;
  };
  std::vector<uint32_t> new_idx; new_idx.reserve(ni_orig * 4u);
  for (size_t t = 0u; t + 2u < ni_orig; t += 3u) {
    const uint32_t a = mesh.indices[t], b = mesh.indices[t + 1u], c = mesh.indices[t + 2u];
    if (a >= nv_orig || b >= nv_orig || c >= nv_orig) continue;
    const uint32_t mab = get_mid(a, b), mbc = get_mid(b, c), mca = get_mid(c, a);
    new_idx.insert(new_idx.end(), {a, mab, mca, mab, b, mbc, mca, mbc, c, mab, mbc, mca});
  }
  const size_t ne = uniq_edges.size(), nv_new = nv_orig + ne;
  mesh.positions.resize(nv_new * 3u);
  if (has_n) mesh.normals.resize(nv_new * 3u);
  if (has_vm) mesh.vertex_material.resize(nv_new);
  if (has_ao) mesh.vertex_ao.resize(nv_new);
  if (has_j1) mesh.vertex_joint_id.resize(nv_new);
  if (has_j2) mesh.vertex_joint_id_b.resize(nv_new);
  if (has_jw) mesh.vertex_joint_w_a.resize(nv_new);
  if (has_fb) mesh.vertex_fiber_oct.resize(nv_new * 2u);
  if (has_uv) mesh.vertex_uv.resize(nv_new * 2u);

  bs::parallel_for_range(0u, ne, [&](size_t eb, size_t ee) {
    for (size_t e = eb; e < ee; ++e) {
      const uint32_t a = uniq_edges[e].first, b = uniq_edges[e].second;
      const size_t nid = nv_orig + e;
      mesh.positions[nid * 3u] = 0.5f * (mesh.positions[a * 3u] + mesh.positions[b * 3u]);
      mesh.positions[nid * 3u + 1u] = 0.5f * (mesh.positions[a * 3u + 1u] + mesh.positions[b * 3u + 1u]);
      mesh.positions[nid * 3u + 2u] = 0.5f * (mesh.positions[a * 3u + 2u] + mesh.positions[b * 3u + 2u]);
      if (has_n) {
        const V3 nn = norm3({mesh.normals[a * 3u] + mesh.normals[b * 3u],
                             mesh.normals[a * 3u + 1u] + mesh.normals[b * 3u + 1u],
                             mesh.normals[a * 3u + 2u] + mesh.normals[b * 3u + 2u]});
        mesh.normals[nid * 3u] = nn.x; mesh.normals[nid * 3u + 1u] = nn.y; mesh.normals[nid * 3u + 2u] = nn.z;
      }
      if (has_vm) mesh.vertex_material[nid] = std::min(mesh.vertex_material[a], mesh.vertex_material[b]);
      if (has_ao) mesh.vertex_ao[nid] = static_cast<uint8_t>((static_cast<int>(mesh.vertex_ao[a]) + static_cast<int>(mesh.vertex_ao[b])) / 2);
      if (has_j1) {
        // Exact order-symmetric 2-bone additive LBS weight merge across (a, b) for crack-free pose deformation.
        std::array<uint8_t, 4u> jids{}; std::array<float, 4u> jws{}; size_t jcnt = 0u;
        auto accum_j = [&](uint8_t jid, float w) noexcept {
          if (w <= 1e-6f) return;
          for (size_t q = 0u; q < jcnt; ++q) { if (jids[q] == jid) { jws[q] += w; return; } }
          if (jcnt < 4u) { jids[jcnt] = jid; jws[jcnt] = w; ++jcnt; }
        };
        const float wa = has_jw ? clamp01(mesh.vertex_joint_w_a[a]) : 1.0f;
        const float wb = has_jw ? clamp01(mesh.vertex_joint_w_a[b]) : 1.0f;
        const uint8_t ja1 = mesh.vertex_joint_id[a], jb1 = mesh.vertex_joint_id[b];
        const uint8_t ja2 = has_j2 ? mesh.vertex_joint_id_b[a] : ja1;
        const uint8_t jb2 = has_j2 ? mesh.vertex_joint_id_b[b] : jb1;
        accum_j(ja1, 0.5f * wa); accum_j(ja2, 0.5f * (1.0f - wa));
        accum_j(jb1, 0.5f * wb); accum_j(jb2, 0.5f * (1.0f - wb));
        for (size_t p1 = 0u; p1 < jcnt; ++p1) {
          for (size_t p2 = p1 + 1u; p2 < jcnt; ++p2) {
            if (jws[p2] > jws[p1] + 1e-6f || (std::fabs(jws[p2] - jws[p1]) <= 1e-6f && jids[p2] < jids[p1])) {
              std::swap(jids[p1], jids[p2]); std::swap(jws[p1], jws[p2]);
            }
          }
        }
        const uint8_t out_j1 = (jcnt > 0u) ? jids[0] : std::min(ja1, jb1);
        const uint8_t out_j2 = (jcnt > 1u) ? jids[1] : out_j1;
        const float denom = (jcnt > 1u) ? (jws[0] + jws[1]) : 1.0f;
        const float out_wa = (jcnt > 1u && denom > 1e-6f) ? clamp01(jws[0] / denom) : 1.0f;
        mesh.vertex_joint_id[nid] = out_j1;
        if (has_j2) mesh.vertex_joint_id_b[nid] = out_j2;
        if (has_jw) mesh.vertex_joint_w_a[nid] = out_wa;
      } else {
        if (has_j2) mesh.vertex_joint_id_b[nid] = std::min(mesh.vertex_joint_id_b[a], mesh.vertex_joint_id_b[b]);
        if (has_jw) mesh.vertex_joint_w_a[nid] = 0.5f * (mesh.vertex_joint_w_a[a] + mesh.vertex_joint_w_a[b]);
      }
      if (has_fb) {
        const auto fa = decode_oct_fiber_i8(mesh.vertex_fiber_oct[a * 2u], mesh.vertex_fiber_oct[a * 2u + 1u]);
        const auto fb = decode_oct_fiber_i8(mesh.vertex_fiber_oct[b * 2u], mesh.vertex_fiber_oct[b * 2u + 1u]);
        const auto oct = encode_oct_fiber_i8(fa[0] + fb[0], fa[1] + fb[1], fa[2] + fb[2]);
        mesh.vertex_fiber_oct[nid * 2u] = oct[0]; mesh.vertex_fiber_oct[nid * 2u + 1u] = oct[1];
      }
      if (has_uv) {
        mesh.vertex_uv[nid * 2u] = 0.5f * (mesh.vertex_uv[a * 2u] + mesh.vertex_uv[b * 2u]);
        mesh.vertex_uv[nid * 2u + 1u] = 0.5f * (mesh.vertex_uv[a * 2u + 1u] + mesh.vertex_uv[b * 2u + 1u]);
      }
    }
  }, 4096u);
  mesh.indices.swap(new_idx);
}

SkinThinShellReport simulate_skin_thin_shell_xpbd(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SkinThinShellOptions& opt) {
  SkinThinShellReport rep{};
  if (!opt.enable_gravity_draping) return rep;

  // Strictly 0.000 for age <= 30y; ramps smoothly to full photo-calibrated 90y amplitude at age = 85..95!
  const float age_f = static_cast<float>(genome.age_years);
  const float age_elast = (age_f <= 30.0f) ? 0.0f : std::pow(clamp01(smoothstep01(30.0f, 88.0f, age_f)), 1.55f);
  const float ecm_elast = clamp01(1.0f - static_cast<float>(genome.ecm.elastin_factor));
  const float elast_01 = clamp01(std::max(age_elast, ecm_elast * 0.85f));
  rep.effective_elastosis_01 = elast_01;
  if (elast_01 < 0.015f) return rep;

  ProceduralBoneMesh* skin_tor = nullptr;
  ProceduralBoneMesh* skin_lmb = nullptr;
  for (auto& pt : skel.parts) {
    if (pt.name == "Skin_IntegumentTorso" && !pt.positions.empty() && pt.indices.size() >= 3u) skin_tor = &pt;
    else if (pt.name == "Skin_IntegumentLimbs" && !pt.positions.empty() && pt.indices.size() >= 3u) skin_lmb = &pt;
  }
  std::vector<ProceduralBoneMesh*> targets;
  if (skin_tor) targets.push_back(skin_tor);
  if (skin_lmb) targets.push_back(skin_lmb);
  if (targets.empty()) return rep;

  // Smooth severe LBS joint-weight cliffs (e.g. >0.35 L1 jump at mid-deltoid (2,6)<->(6,8)) across
  // a local 3-ring neighborhood BEFORE 4x subdivision so flexed geriatric poses never shear into a crease!
  auto smooth_joint_cliffs = [&](ProceduralBoneMesh& m) {
    const size_t nv = m.positions.size() / 3u;
    if (nv < 12u || m.vertex_joint_id.size() != nv || m.vertex_joint_id_b.size() != nv ||
        m.vertex_joint_w_a.size() != nv || m.indices.size() < 3u) return;
    std::vector<std::vector<uint32_t>> adj(nv);
    std::unordered_map<uint64_t, uint8_t> ecnt;
    ecnt.reserve(m.indices.size());
    for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
      const uint32_t a = m.indices[t], b = m.indices[t + 1u], c = m.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      ++ecnt[edge_key(a, b)]; ++ecnt[edge_key(b, c)]; ++ecnt[edge_key(c, a)];
      adj[a].push_back(b); adj[a].push_back(c);
      adj[b].push_back(a); adj[b].push_back(c);
      adj[c].push_back(a); adj[c].push_back(b);
    }
    std::vector<uint8_t> lock_v(nv, 0u), active(nv, 0u);
    for (const auto& [ek, cnt] : ecnt) {
      if (cnt == 1u) {
        lock_v[static_cast<uint32_t>(ek >> 32u)] = 1u;
        lock_v[static_cast<uint32_t>(ek & 0xFFFFFFFFu)] = 1u;
      }
    }
    auto j_diff = [&](uint32_t u, uint32_t v) noexcept -> float {
      std::array<uint8_t, 4u> js{}; std::array<float, 4u> du{}, dv{}; size_t n = 0u;
      auto add = [&](uint8_t j, float w, bool is_u) {
        if (w <= 1e-5f) return;
        for (size_t q = 0u; q < n; ++q) { if (js[q] == j) { (is_u ? du[q] : dv[q]) += w; return; } }
        if (n < 4u) { js[n] = j; (is_u ? du[n] : dv[n]) = w; ++n; }
      };
      const float wu = clamp01(m.vertex_joint_w_a[u]), wv = clamp01(m.vertex_joint_w_a[v]);
      add(m.vertex_joint_id[u], wu, true); add(m.vertex_joint_id_b[u], 1.0f - wu, true);
      add(m.vertex_joint_id[v], wv, false); add(m.vertex_joint_id_b[v], 1.0f - wv, false);
      float s = 0.0f;
      for (size_t q = 0u; q < n; ++q) s += std::fabs(du[q] - dv[q]);
      return 0.5f * s;
    };
    bool any_cliff = false;
    for (size_t u = 0u; u < nv; ++u) {
      if (lock_v[u]) continue;
      for (uint32_t v : adj[u]) {
        if (u < v && !lock_v[v] && j_diff(static_cast<uint32_t>(u), v) > 0.35f) {
          active[u] = 1u; active[v] = 1u; any_cliff = true;
        }
      }
    }
    if (!any_cliff) return;
    // Dilate active zone 3 rings around detected cliff
    for (int r = 0; r < 3; ++r) {
      auto next = active;
      for (size_t u = 0u; u < nv; ++u) {
        if (!active[u]) continue;
        for (uint32_t v : adj[u]) { if (!lock_v[v]) next[v] = 1u; }
      }
      active.swap(next);
    }
    for (int pass = 0; pass < 4; ++pass) {
      auto n_ja = m.vertex_joint_id, n_jb = m.vertex_joint_id_b;
      auto n_wa = m.vertex_joint_w_a;
      bs::parallel_for_range(0u, nv, [&](size_t ub, size_t ue) {
      for (size_t u = ub; u < ue; ++u) {
        if (!active[u] || lock_v[u] || adj[u].empty()) continue;
        std::array<uint8_t, 8u> jids{}; std::array<float, 8u> jws{}; size_t jcnt = 0u;
        auto acc = [&](uint8_t j, float w) {
          if (w <= 1e-6f) return;
          for (size_t q = 0u; q < jcnt; ++q) { if (jids[q] == j) { jws[q] += w; return; } }
          if (jcnt < 8u) { jids[jcnt] = j; jws[jcnt] = w; ++jcnt; }
        };
        const float wu = clamp01(m.vertex_joint_w_a[u]);
        acc(m.vertex_joint_id[u], 0.50f * wu); acc(m.vertex_joint_id_b[u], 0.50f * (1.0f - wu));
        const float inv_n = 0.50f / static_cast<float>(adj[u].size());
        for (uint32_t nb : adj[u]) {
          const float wn = clamp01(m.vertex_joint_w_a[nb]);
          acc(m.vertex_joint_id[nb], inv_n * wn); acc(m.vertex_joint_id_b[nb], inv_n * (1.0f - wn));
        }
        for (size_t p1 = 0u; p1 < jcnt; ++p1) {
          for (size_t p2 = p1 + 1u; p2 < jcnt; ++p2) {
            if (jws[p2] > jws[p1] + 1e-6f || (std::fabs(jws[p2] - jws[p1]) <= 1e-6f && jids[p2] < jids[p1])) {
              std::swap(jids[p1], jids[p2]); std::swap(jws[p1], jws[p2]);
            }
          }
        }
        if (jcnt > 0u) {
          n_ja[u] = jids[0];
          n_jb[u] = (jcnt > 1u) ? jids[1] : jids[0];
          const float den = (jcnt > 1u) ? (jws[0] + jws[1]) : 1.0f;
          n_wa[u] = (jcnt > 1u && den > 1e-6f) ? clamp01(jws[0] / den) : 1.0f;
        }
      }
      }, 4096u);
      m.vertex_joint_id.swap(n_ja); m.vertex_joint_id_b.swap(n_jb); m.vertex_joint_w_a.swap(n_wa);
    }
  };
  if (skin_lmb) smooth_joint_cliffs(*skin_lmb);

  if (opt.subdivide_4x) {
    for (auto* m : targets) subdivide_skin_mesh_4x(*m);
    rep.subdivided = true;
  }

  const float st_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.78, 1.30));
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const BodyLandmarks lm = extract_body_landmarks(skel, skin_tor, skin_lmb, st_scale);

  auto build_seam_mask = [&]() {
    std::unordered_map<int64_t, uint8_t> sm;
    if (skin_tor && skin_lmb) {
      auto mark_part = [&](const ProceduralBoneMesh& m, uint8_t bit) {
        for (size_t i = 0u; i < m.positions.size() / 3u; ++i) {
          sm[seam_key({m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]})] |= bit;
        }
      };
      mark_part(*skin_tor, 1u); mark_part(*skin_lmb, 2u);
    }
    return sm;
  };
  const auto pre_seam = build_seam_mask();

  // Phase G7B photo-calibrated 90y dermatochalasis folding sculpt BEFORE XPBD draping
  apply_geriatric_photo_calibrated_sculpt(
      skin_tor, skin_lmb, genome, lm, pre_seam, st_scale, is_male,
      opt.asymmetry_strength_01, opt.asymmetry_seed, rep.subdivided, opt.update_fold_cavity_ao);

  const auto seam_mask = build_seam_mask();
  const float max_disp_m = std::max(0.005f, opt.max_drape_displacement_mm * 0.001f) * st_scale;
  const V3 grav_u = norm3({opt.gravity_dir[0], opt.gravity_dir[1], opt.gravity_dir[2]});
  const int substeps = std::clamp(opt.substeps, 4, 48);
  const float dt = std::clamp(opt.dt_s, 0.004f, 0.025f);
  const float dt2 = dt * dt;

  double sum_disp_m = 0.0, left_dy_sum = 0.0, right_dy_sum = 0.0;
  size_t cnt_disp = 0u, left_cnt = 0u, right_cnt = 0u;

  for (auto* m : targets) {
    const size_t nv = m->positions.size() / 3u, nt = m->indices.size() / 3u;
    if (nv < 4u || nt < 2u) continue;
    ++rep.parts_simulated; rep.total_vertices += nv; rep.total_triangles += nt;

    const bool has_n = (m->normals.size() == nv * 3u);
    const auto cuff_guard = compute_open_cuff_guard(*m, seam_mask, lm, st_scale, rep.subdivided);
    std::vector<V3> p_rest(nv), n_rest(nv), p(nv), v(nv, {0.0f, 0.0f, 0.0f}), ext_dv(nv, {0.0f, 0.0f, 0.0f});
    std::vector<CutaneousCompartment> comp(nv);
    std::vector<float> inv_m(nv, 1.0f);
    std::vector<uint8_t> is_seam(nv, 0u);

    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        p_rest[i] = {m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
        n_rest[i] = has_n ? norm3({m->normals[i * 3u], m->normals[i * 3u + 1u], m->normals[i * 3u + 2u]}) : V3{0.0f, 0.0f, 1.0f};
        p[i] = p_rest[i];
        const auto sit = seam_mask.find(seam_key(p_rest[i]));
        if (sit != seam_mask.end() && sit->second == 3u) is_seam[i] = 1u;
        comp[i] = eval_cutaneous_compartment(
            p_rest[i], n_rest[i], lm, cuff_guard[i], st_scale, is_male, elast_01, opt.asymmetry_strength_01, opt.asymmetry_seed);
        if (is_seam[i] || cuff_guard[i] < 0.02f) {
          comp[i].pin_stiffness = 1.0f; comp[i].excess_area = 0.0f; comp[i].grav_weight = 0.0f;
        }
        inv_m[i] = (comp[i].pin_stiffness >= 0.96f) ? 0.0f : (1.0f - 0.65f * comp[i].pin_stiffness);
        if (inv_m[i] > 0.0f) {
          if (comp[i].grav_weight > 1e-4f) {
            const float buck = comp[i].excess_area * (0.55f + 0.45f * eval_asym_wave(p_rest[i] * (1.0f / st_scale), opt.asymmetry_seed + 37u));
            ext_dv[i] = grav_u * (opt.gravity_m_s2 * comp[i].grav_weight * 0.58f * dt) + n_rest[i] * (buck * 0.22f * dt);
          }
          v[i] = ext_dv[i] * 0.78f;
          p[i] = p_rest[i] + v[i] * dt;
        }
      }
    }, 2048u);

    // Parallel canonical 16-bucket contiguous vertex-range edge & hinge build (disjoint cache lines -> zero false sharing!).
    struct HalfEdge { uint64_t key; uint32_t opp; };
    std::vector<HalfEdge> raw_he(nt * 3u, {UINT64_MAX, 0u});
    bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
      for (size_t t = tb; t < te; ++t) {
        const uint32_t i0 = m->indices[t * 3u], i1 = m->indices[t * 3u + 1u], i2 = m->indices[t * 3u + 2u];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        raw_he[t * 3u] = {edge_key(i0, i1), i2};
        raw_he[t * 3u + 1u] = {edge_key(i1, i2), i0};
        raw_he[t * 3u + 2u] = {edge_key(i2, i0), i1};
      }
    }, 8192u);
    constexpr size_t kEB = 16u;
    auto edge_bucket = [nv](uint64_t k) noexcept -> size_t {
      return std::min(kEB - 1u, (static_cast<size_t>(k >> 32u) * kEB) / nv);
    };
    std::array<std::vector<HalfEdge>, kEB> he_b;
    std::array<size_t, kEB> he_cnt{};
    for (const auto& he : raw_he) { if (he.key != UINT64_MAX) ++he_cnt[edge_bucket(he.key)]; }
    for (size_t b = 0u; b < kEB; ++b) he_b[b].reserve(he_cnt[b]);
    for (const auto& he : raw_he) { if (he.key != UINT64_MAX) he_b[edge_bucket(he.key)].push_back(he); }

    std::array<std::vector<EdgeConstraint>, kEB> edges_b;
    std::array<std::vector<HingeConstraint>, kEB> hinges_b;
    std::array<std::vector<uint64_t>, kEB> edge_keys_b;
    bs::parallel_for(0u, kEB, [&](size_t b) {
      auto& hv = he_b[b];
      std::sort(hv.begin(), hv.end(), [](const HalfEdge& x, const HalfEdge& y) {
        return (x.key != y.key) ? (x.key < y.key) : (x.opp < y.opp);
      });
      auto& eb = edges_b[b]; auto& hb = hinges_b[b]; auto& kb = edge_keys_b[b];
      eb.reserve(hv.size() / 2u + 1u); hb.reserve(hv.size() / 2u + 1u); kb.reserve(hv.size() / 2u + 1u);
      for (size_t s = 0u; s < hv.size();) {
        const uint64_t k = hv[s].key;
        const uint32_t c_v = hv[s].opp;
        uint32_t d_v = 0u; bool has_d = false;
        size_t e2 = s + 1u;
        while (e2 < hv.size() && hv[e2].key == k) {
          if (!has_d && hv[e2].opp != c_v) { d_v = hv[e2].opp; has_d = true; }
          ++e2;
        }
        kb.push_back(k);
        const uint32_t a = static_cast<uint32_t>(k >> 32u), bv = static_cast<uint32_t>(k & 0xFFFFFFFFu);
        const float l0 = len3(p_rest[bv] - p_rest[a]);
        if (l0 >= 1e-6f) {
          eb.push_back({a, bv, l0 * (1.0f + 0.5f * (comp[a].excess_area + comp[bv].excess_area))});
          if (has_d) {
            const float th0 = compute_dihedral_angle(p_rest[a], p_rest[bv], p_rest[c_v], p_rest[d_v]);
            const float soft = 0.5f * (comp[a].bend_softness + comp[bv].bend_softness);
            hb.push_back({a, bv, c_v, d_v, th0, 0.0025f + 0.035f * soft});
          }
        }
        s = e2;
      }
    }, 1u);

    std::vector<EdgeConstraint> edges;
    std::vector<HingeConstraint> hinges;
    size_t tot_e = 0u, tot_h = 0u;
    for (size_t b = 0u; b < kEB; ++b) { tot_e += edges_b[b].size(); tot_h += hinges_b[b].size(); }
    edges.reserve(tot_e); hinges.reserve(tot_h);
    for (size_t b = 0u; b < kEB; ++b) {
      edges.insert(edges.end(), edges_b[b].begin(), edges_b[b].end());
      hinges.insert(hinges.end(), hinges_b[b].begin(), hinges_b[b].end());
    }
    rep.total_edges += edges.size(); rep.total_hinges += hinges.size();

    // Low-barrier Jacobi-damped XPBD via deterministic int64 fixed-point accumulation (only 5 barriers/substep, bit-exact 1T==NT!).
    std::vector<EdgeConstraint> active_edges;
    std::vector<HingeConstraint> active_hinges;
    active_edges.reserve(edges.size());
    active_hinges.reserve(hinges.size());
    std::vector<uint32_t> deg_e(nv, 0u), deg_h(nv, 0u);
    for (const auto& ec : edges) {
      if (inv_m[ec.i] + inv_m[ec.j] <= 0.0f) continue;
      active_edges.push_back(ec);
      ++deg_e[ec.i]; ++deg_e[ec.j];
    }
    for (const auto& hc : hinges) {
      if (inv_m[hc.c] + inv_m[hc.d] <= 0.0f) continue;
      active_hinges.push_back(hc);
      ++deg_h[hc.c]; ++deg_h[hc.d];
    }
    std::vector<float> edge_w(nv, 0.0f), hinge_w(nv, 0.0f);
    for (size_t i = 0u; i < nv; ++i) {
      if (deg_e[i] > 0u) edge_w[i] = std::min(1.0f, 1.55f / static_cast<float>(deg_e[i]));
      if (deg_h[i] > 0u) hinge_w[i] = std::min(1.0f, 2.00f / static_cast<float>(deg_h[i]));
    }
    constexpr double kPosScale = static_cast<double>(1LL << 36);
    constexpr double kInvPosScale = 1.0 / kPosScale;
    std::vector<int64_t> dp_q(nv * 3u, 0);
    auto add_dp = [&](uint32_t vid, const V3& dv) noexcept {
      std::atomic_ref<int64_t>(dp_q[vid * 3u]).fetch_add(std::llround(static_cast<double>(dv.x) * kPosScale), std::memory_order_relaxed);
      std::atomic_ref<int64_t>(dp_q[vid * 3u + 1u]).fetch_add(std::llround(static_cast<double>(dv.y) * kPosScale), std::memory_order_relaxed);
      std::atomic_ref<int64_t>(dp_q[vid * 3u + 2u]).fetch_add(std::llround(static_cast<double>(dv.z) * kPosScale), std::memory_order_relaxed);
    };

    const float alpha_stretch = 1.8e-5f / std::max(1e-6f, dt2), alpha_compress = 1.6e-4f / std::max(1e-6f, dt2);
    const float inv_dt = 1.0f / dt, inv_dt2 = 1.0f / std::max(1e-6f, dt2);
    std::vector<uint32_t> sc_active;
    if (opt.enable_self_collision) {
      sc_active.reserve(nv / 4u);
      for (size_t i = 0u; i < nv; ++i) { if (inv_m[i] > 0.0f && comp[i].excess_area >= 0.02f) sc_active.push_back(static_cast<uint32_t>(i)); }
    }
    auto has_edge_key = [&](uint32_t ia, uint32_t ib) noexcept -> bool {
      const uint64_t k = edge_key(ia, ib);
      const auto& kb = edge_keys_b[edge_bucket(k)];
      return std::binary_search(kb.begin(), kb.end(), k);
    };
    std::vector<std::pair<int64_t, uint32_t>> sc_entries;
    std::vector<std::pair<size_t, size_t>> sc_runs;

    for (int step = 0; step < substeps; ++step) {
      const bool has_next = (step + 1 < substeps);
      // Barrier 1: All active stretch/compression edges in ONE cache-local parallel dispatch (int64 fixed-point -> bit-exact!)
      bs::parallel_for_range(0u, active_edges.size(), [&](size_t eb, size_t ee) {
        for (size_t k = eb; k < ee; ++k) {
          const auto& ec = active_edges[k];
          const float w1 = inv_m[ec.i], w2 = inv_m[ec.j], wsum = w1 + w2;
          const V3 diff = p[ec.j] - p[ec.i];
          const float d = len3(diff);
          if (d < 1e-7f) continue;
          const float C = d - ec.rest_len;
          const V3 corr = diff * ((-C / (wsum + ((C > 0.0f) ? alpha_stretch : alpha_compress))) / d);
          if (w1 > 0.0f) add_dp(ec.i, corr * (-w1));
          if (w2 > 0.0f) add_dp(ec.j, corr * w2);
        }
      }, 4096u);

      // Barrier 2: Apply damped Jacobi edge corrections & zero dp_q (sequential on 1x 8k parts -> zero tiny-CV latency!)
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const int64_t qx = dp_q[i * 3u], qy = dp_q[i * 3u + 1u], qz = dp_q[i * 3u + 2u];
          if (qx | qy | qz) {
            const float ew = edge_w[i];
            p[i].x += static_cast<float>(static_cast<double>(qx) * kInvPosScale) * ew;
            p[i].y += static_cast<float>(static_cast<double>(qy) * kInvPosScale) * ew;
            p[i].z += static_cast<float>(static_cast<double>(qz) * kInvPosScale) * ew;
            dp_q[i * 3u] = 0; dp_q[i * 3u + 1u] = 0; dp_q[i * 3u + 2u] = 0;
          }
        }
      }, 16384u);

      // Barrier 3: All active dihedral bending hinges in ONE cache-local parallel dispatch!
      bs::parallel_for_range(0u, active_hinges.size(), [&](size_t hb, size_t he) {
        for (size_t k = hb; k < he; ++k) {
          const auto& hc = active_hinges[k];
          const float wc = inv_m[hc.c], wd = inv_m[hc.d], wsum = wc + wd;
          float dth = compute_dihedral_angle(p[hc.a], p[hc.b], p[hc.c], p[hc.d]) - hc.rest_dihedral;
          if (dth > kPi) dth -= 2.0f * kPi;
          if (dth < -kPi) dth += 2.0f * kPi;
          if (std::fabs(dth) < 1e-4f) continue;
          const V3 n1 = norm3(cross3(p[hc.b] - p[hc.a], p[hc.c] - p[hc.a]));
          const V3 n2 = norm3(cross3(p[hc.d] - p[hc.a], p[hc.b] - p[hc.a]));
          const float cm = std::clamp(-dth * 0.12f * std::max(0.002f, len3(p[hc.b] - p[hc.a])) / (wsum + hc.bend_compliance * inv_dt2), -0.0018f, 0.0018f);
          if (wc > 0.0f) add_dp(hc.c, n1 * (cm * wc));
          if (wd > 0.0f) add_dp(hc.d, n2 * (cm * wd));
        }
      }, 2048u);

      // Barrier 4: Fused hinge apply + pin + inner-SAT floor + cap (+ writeback + next-step integration on non-SC steps!)
      const bool do_sc = (opt.enable_self_collision && (step & 1) == 1 && sc_active.size() >= 2u);
      std::atomic<size_t> step_nf{0u};
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        size_t loc_nf = 0u;
        for (size_t i = b; i < e; ++i) {
          const int64_t qx = dp_q[i * 3u], qy = dp_q[i * 3u + 1u], qz = dp_q[i * 3u + 2u];
          if (qx | qy | qz) {
            const float hw = hinge_w[i];
            p[i].x += static_cast<float>(static_cast<double>(qx) * kInvPosScale) * hw;
            p[i].y += static_cast<float>(static_cast<double>(qy) * kInvPosScale) * hw;
            p[i].z += static_cast<float>(static_cast<double>(qz) * kInvPosScale) * hw;
            dp_q[i * 3u] = 0; dp_q[i * 3u + 1u] = 0; dp_q[i * 3u + 2u] = 0;
          }
          if (inv_m[i] <= 0.0f) { p[i] = p_rest[i]; continue; }
          p[i] = p[i] - (p[i] - p_rest[i]) * (comp[i].pin_stiffness * 0.25f);
          const float n_proj = dot3(p[i] - p_rest[i], n_rest[i]), min_in = -0.0012f * st_scale;
          if (n_proj < min_in) p[i] = p[i] + n_rest[i] * (min_in - n_proj);
          if (p_rest[i].y < 0.82f * st_scale && std::fabs(p_rest[i].x) < 0.025f * st_scale) {
            const float min_x = 0.0010f * st_scale;
            if (p_rest[i].x > 0.0f && p[i].x < min_x) p[i].x = min_x;
            if (p_rest[i].x < 0.0f && p[i].x > -min_x) p[i].x = -min_x;
          }
          const V3 d_cap = p[i] - p_rest[i];
          const float dl = len3(d_cap);
          if (dl > max_disp_m) p[i] = p_rest[i] + d_cap * (max_disp_m / dl);
          if (!do_sc) {
            const V3 prev{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
            v[i] = (p[i] - prev) * inv_dt;
            if (std::isfinite(p[i].x) && std::isfinite(p[i].y) && std::isfinite(p[i].z)) {
              m->positions[i * 3u] = p[i].x; m->positions[i * 3u + 1u] = p[i].y; m->positions[i * 3u + 2u] = p[i].z;
            } else { p[i] = p_rest[i]; v[i] = {0.0f, 0.0f, 0.0f}; ++loc_nf; }
            if (has_next) { v[i] = (v[i] + ext_dv[i]) * 0.78f; p[i] = p[i] + v[i] * dt; }
          }
        }
        if (loc_nf > 0u) step_nf.fetch_add(loc_nf, std::memory_order_relaxed);
      }, 8192u);

      if (do_sc) {
        const float cell_h = 0.0085f * st_scale, min_sep = 0.0026f * st_scale;
        const float min_sep2 = min_sep * min_sep, inv_h = 1.0f / cell_h;
        sc_entries.resize(sc_active.size());
        bs::parallel_for_range(0u, sc_active.size(), [&](size_t b, size_t e) {
          for (size_t k = b; k < e; ++k) {
            const uint32_t vi = sc_active[k];
            sc_entries[k] = {grid_cell_key(static_cast<int>(std::floor(p[vi].x * inv_h)),
                                           static_cast<int>(std::floor(p[vi].y * inv_h)),
                                           static_cast<int>(std::floor(p[vi].z * inv_h))), vi};
          }
        }, 8192u);
        std::sort(sc_entries.begin(), sc_entries.end());
        sc_runs.clear();
        for (size_t s = 0u; s < sc_entries.size();) {
          size_t e2 = s + 1u;
          while (e2 < sc_entries.size() && sc_entries[e2].first == sc_entries[s].first) ++e2;
          if (e2 - s >= 2u) sc_runs.emplace_back(s, e2);
          s = e2;
        }
        if (!sc_runs.empty()) {
          std::atomic<size_t> sc_hits{0u};
          bs::parallel_for_range(0u, sc_runs.size(), [&](size_t rb, size_t re) {
            size_t loc_hits = 0u;
            for (size_t r = rb; r < re; ++r) {
              const size_t s0 = sc_runs[r].first, nb = std::min<size_t>(sc_runs[r].second - s0, 16u);
              for (size_t a_idx = 0u; a_idx < nb; ++a_idx) {
                const uint32_t ia = sc_entries[s0 + a_idx].second;
                for (size_t b_idx = a_idx + 1u; b_idx < nb; ++b_idx) {
                  const uint32_t ib = sc_entries[s0 + b_idx].second;
                  if (has_edge_key(ia, ib) || len2_3(p_rest[ib] - p_rest[ia]) < 0.00010f) continue;
                  const V3 d = p[ib] - p[ia];
                  const float d2 = len2_3(d);
                  if (d2 < min_sep2 && d2 > 1e-10f) {
                    const float dist = std::sqrt(d2);
                    const V3 push = d * (0.42f * (min_sep - dist) / dist);
                    p[ia] = p[ia] - push; p[ib] = p[ib] + push;
                    ++loc_hits;
                  }
                }
              }
            }
            if (loc_hits > 0u) sc_hits.fetch_add(loc_hits, std::memory_order_relaxed);
          }, 512u);
          rep.self_collisions_resolved += sc_hits.load(std::memory_order_relaxed);
        }
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          size_t loc_nf = 0u;
          for (size_t i = b; i < e; ++i) {
            if (inv_m[i] <= 0.0f) continue;
            const V3 prev{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
            v[i] = (p[i] - prev) * inv_dt;
            if (std::isfinite(p[i].x) && std::isfinite(p[i].y) && std::isfinite(p[i].z)) {
              m->positions[i * 3u] = p[i].x; m->positions[i * 3u + 1u] = p[i].y; m->positions[i * 3u + 2u] = p[i].z;
            } else { p[i] = p_rest[i]; v[i] = {0.0f, 0.0f, 0.0f}; ++loc_nf; }
            if (has_next) { v[i] = (v[i] + ext_dv[i]) * 0.78f; p[i] = p[i] + v[i] * dt; }
          }
          if (loc_nf > 0u) step_nf.fetch_add(loc_nf, std::memory_order_relaxed);
        }, 16384u);
      }
      rep.non_finite_verts += step_nf.load(std::memory_order_relaxed);
    }

    // Seam-locked Taubin fairing pass eliminates any residual triangular corduroy while keeping cuffs & seams 0.000 mm exact
    {
      std::vector<uint32_t> f_off(nv + 1u, 0u);
      for (const auto& ec : edges) { ++f_off[ec.i + 1u]; ++f_off[ec.j + 1u]; }
      for (size_t i = 0u; i < nv; ++i) f_off[i + 1u] += f_off[i];
      std::vector<uint32_t> f_cur = f_off, f_nbr(f_off[nv]);
      for (const auto& ec : edges) { f_nbr[f_cur[ec.i]++] = ec.j; f_nbr[f_cur[ec.j]++] = ec.i; }
      std::vector<V3> tmp_p(nv);
      const float kTap[2] = {0.26f, -0.24f};
      for (int it = 0; it < 3; ++it) {
        for (int ph = 0; ph < 2; ++ph) {
          bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              const uint32_t k0 = f_off[i], k1 = f_off[i + 1u];
              if (inv_m[i] <= 0.0f || is_seam[i] || cuff_guard[i] < 0.10f || k0 == k1) { tmp_p[i] = p[i]; continue; }
              V3 avg{0.0f, 0.0f, 0.0f};
              for (uint32_t k = k0; k < k1; ++k) avg = avg + p[f_nbr[k]];
              avg = avg * (1.0f / static_cast<float>(k1 - k0));
              const V3 cand = p[i] + (avg - p[i]) * (kTap[ph] * cuff_guard[i]);
              tmp_p[i] = (std::isfinite(cand.x) && std::isfinite(cand.y) && std::isfinite(cand.z)) ? cand : p[i];
            }
          }, 8192u);
          p.swap(tmp_p);
        }
      }
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (inv_m[i] <= 0.0f) continue;
          m->positions[i * 3u] = p[i].x; m->positions[i * 3u + 1u] = p[i].y; m->positions[i * 3u + 2u] = p[i].z;
        }
      }, 16384u);
    }

    recompute_normals(*m);
    if (opt.update_fold_cavity_ao) {
      if (m->vertex_ao.size() != nv) m->vertex_ao.assign(nv, 232u);
      std::vector<uint32_t> crease_bits(nv, 0u);
      auto atomic_max_f = [&](uint32_t vid, float val) noexcept {
        const uint32_t bits = std::bit_cast<uint32_t>(val);
        std::atomic_ref<uint32_t> slot(crease_bits[vid]);
        uint32_t cur = slot.load(std::memory_order_relaxed);
        while (bits > cur && !slot.compare_exchange_weak(cur, bits, std::memory_order_relaxed)) {}
      };
      bs::parallel_for_range(0u, hinges.size(), [&](size_t hb, size_t he) {
        for (size_t hi = hb; hi < he; ++hi) {
          const auto& hc = hinges[hi];
          float dth = compute_dihedral_angle(p[hc.a], p[hc.b], p[hc.c], p[hc.d]) - hc.rest_dihedral;
          if (dth > kPi) dth -= 2.0f * kPi;
          if (dth < -kPi) dth += 2.0f * kPi;
          if (dth < -0.04f) {
            const float occ = clamp01((-dth - 0.04f) * 0.85f);
            atomic_max_f(hc.a, occ); atomic_max_f(hc.b, occ);
          }
        }
      }, 4096u);
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const float occ = std::bit_cast<float>(crease_bits[i]);
          if (occ > 0.01f) {
            const float ao1 = (static_cast<float>(m->vertex_ao[i]) / 255.0f) * (1.0f - 0.56f * occ);
            m->vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao1 * 255.0f), 64L, 255L));
          }
        }
      }, 8192u);
    }
    {
      constexpr size_t kBlk = 16u;
      struct DStat { double s_disp = 0.0, l_dy = 0.0, r_dy = 0.0; size_t c_disp = 0u, l_c = 0u, r_c = 0u; float max_mm = 0.0f; };
      std::array<DStat, kBlk> st_arr{};
      bs::parallel_for(0u, kBlk, [&](size_t bi) {
        const size_t i0 = (bi * nv) / kBlk, i1 = ((bi + 1u) * nv) / kBlk;
        auto& st = st_arr[bi];
        for (size_t i = i0; i < i1; ++i) {
          const V3 disp = p[i] - p_rest[i];
          const float dl = len3(disp);
          st.s_disp += dl; ++st.c_disp;
          st.max_mm = std::max(st.max_mm, dl * 1000.0f);
          if (comp[i].grav_weight > 0.45f) {
            if (p_rest[i].x > 0.03f * st_scale) { st.l_dy += disp.y; ++st.l_c; }
            else if (p_rest[i].x < -0.03f * st_scale) { st.r_dy += disp.y; ++st.r_c; }
          }
        }
      }, (nv >= 16384u) ? 1u : kBlk);
      for (const auto& st : st_arr) {
        sum_disp_m += st.s_disp; cnt_disp += st.c_disp;
        left_dy_sum += st.l_dy; left_cnt += st.l_c;
        right_dy_sum += st.r_dy; right_cnt += st.r_c;
        rep.max_drape_mm = std::max(rep.max_drape_mm, st.max_mm);
      }
    }
  }

  if (skin_tor && skin_lmb) {
    constexpr size_t kSB = 16u;
    auto sb_of = [](int64_t k) noexcept -> size_t {
      return static_cast<size_t>((static_cast<uint64_t>(k) * 11400714819323198485ULL) >> 60u);
    };
    struct SRec { int64_t k; V3 n; };
    std::array<std::vector<SRec>, kSB> slists;
    auto push_n = [&](const ProceduralBoneMesh& m) {
      const size_t n = m.positions.size() / 3u;
      for (size_t i = 0u; i < n; ++i) {
        const int64_t k = seam_key({m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]});
        slists[sb_of(k)].push_back({k, {m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}});
      }
    };
    push_n(*skin_tor); push_n(*skin_lmb);
    std::array<std::unordered_map<int64_t, V3>, kSB> sbuckets;
    bs::parallel_for(0u, kSB, [&](size_t b) {
      auto& mp = sbuckets[b];
      mp.reserve(slists[b].size());
      for (const auto& r : slists[b]) mp[r.k] = mp[r.k] + r.n;
      for (auto& kv : mp) kv.second = norm3(kv.second);
    }, 1u);
    auto apply_n = [&](ProceduralBoneMesh& m) {
      const size_t n = m.positions.size() / 3u;
      bs::parallel_for_range(0u, n, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const int64_t k = seam_key({m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]});
          const auto& mp = sbuckets[sb_of(k)];
          const auto it = mp.find(k);
          if (it != mp.end()) { m.normals[i * 3u] = it->second.x; m.normals[i * 3u + 1u] = it->second.y; m.normals[i * 3u + 2u] = it->second.z; }
        }
      }, 8192u);
    };
    apply_n(*skin_tor); apply_n(*skin_lmb);
  }

  if (cnt_disp > 0u) rep.mean_drape_mm = static_cast<float>((sum_disp_m / static_cast<double>(cnt_disp)) * 1000.0);
  if (left_cnt > 0u && right_cnt > 0u) {
    rep.lr_asymmetry_mm = static_cast<float>(
        std::fabs(left_dy_sum / static_cast<double>(left_cnt) - right_dy_sum / static_cast<double>(right_cnt)) * 1000.0);
  }
  rep.executed = (rep.parts_simulated > 0u);
  return rep;
}

void apply_geriatric_head_face_sculpt(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    float asymmetry_strength_01) {
  const float ger_90 = smoothstep01(68.0f, 92.0f, static_cast<float>(genome.age_years));
  if (ger_90 < 0.01f) return;
  const float st_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.78, 1.30));

  for (auto& pt : skel.parts) {
    if (pt.name != "Skin_HeadFace" || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
    for (size_t i = 0u; i < nv; ++i) {
      bmin.x = std::min(bmin.x, pt.positions[i * 3u]); bmax.x = std::max(bmax.x, pt.positions[i * 3u]);
      bmin.y = std::min(bmin.y, pt.positions[i * 3u + 1u]); bmax.y = std::max(bmax.y, pt.positions[i * 3u + 1u]);
      bmin.z = std::min(bmin.z, pt.positions[i * 3u + 2u]); bmax.z = std::max(bmax.z, pt.positions[i * 3u + 2u]);
    }
    const float head_h = std::max(0.16f, bmax.y - bmin.y), head_cz = 0.5f * (bmin.z + bmax.z);
    const float eye_y = bmax.y - 0.435f * head_h, mouth_y = bmax.y - 0.675f * head_h, chin_y = bmax.y - 0.785f * head_h;

    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f, ax = std::fabs(p.x);
      const float ant = smoothstep01(head_cz + 0.008f * st_scale, head_cz + 0.055f * st_scale, p.z);
      const float lr_as = (sx >= 0.0f) ? (1.0f + 0.08f * asymmetry_strength_01) : (1.0f - 0.08f * asymmetry_strength_01);

      const float brow_r = std::exp(-sqr((ax - 0.032f * st_scale) / (0.022f * st_scale))) *
                           std::exp(-sqr((p.y - (eye_y + 0.018f * st_scale)) / (0.0075f * st_scale))) * ant;
      const float orb_cav = std::exp(-sqr((ax - 0.030f * st_scale) / (0.017f * st_scale))) *
                            std::exp(-sqr((p.y - (eye_y + 0.002f * st_scale)) / (0.011f * st_scale))) * ant;
      const float lip_col = std::exp(-sqr(ax / (0.034f * st_scale))) * std::exp(-sqr((p.y - mouth_y) / (0.014f * st_scale))) * ant;
      const float chin_pr = std::exp(-sqr(ax / (0.030f * st_scale))) * std::exp(-sqr((p.y - chin_y) / (0.015f * st_scale))) * ant;
      const float ear_w = smoothstep01(0.072f * st_scale, 0.086f * st_scale, ax) *
                          smoothstep01(chin_y + 0.010f * st_scale, eye_y - 0.015f * st_scale, p.y) *
                          (1.0f - smoothstep01(eye_y + 0.010f * st_scale, eye_y + 0.035f * st_scale, p.y));
      p.z += (0.0021f * brow_r - 0.0032f * orb_cav - 0.0032f * lip_col + 0.0044f * chin_pr) * ger_90 * st_scale;
      p.y += (0.0022f * chin_pr) * ger_90 * st_scale;
      p.x += sx * 0.0026f * ear_w * ger_90 * st_scale;

      if (p.y < chin_y - 0.006f * st_scale && p.y > bmin.y + 0.016f * st_scale && p.z > head_cz) {
        const float nk_v = smoothstep01(bmin.y + 0.016f * st_scale, bmin.y + 0.034f * st_scale, p.y) *
                           (1.0f - smoothstep01(chin_y - 0.020f * st_scale, chin_y - 0.006f * st_scale, p.y));
        const float plat_c = std::exp(-sqr((ax - 0.011f * st_scale) / (0.0036f * st_scale)));
        const float scm_c = std::exp(-sqr((ax - 0.030f * st_scale) / (0.0055f * st_scale)));
        const float mid_pit = std::exp(-sqr(ax / (0.0070f * st_scale))) +
                              0.85f * std::exp(-sqr((ax - 0.020f * st_scale) / (0.0045f * st_scale)));
        p.z += (0.0032f * plat_c * lr_as + 0.0036f * scm_c - 0.0034f * mid_pit) * nk_v * ant * ger_90 * st_scale;
      }
      if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
        pt.positions[i * 3u] = p.x; pt.positions[i * 3u + 1u] = p.y; pt.positions[i * 3u + 2u] = p.z;
      }
    }
    }, 2048u);
    recompute_normals(pt);
  }
}

}  // namespace bs::anatomy
