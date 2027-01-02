// SPDX-License-Identifier: AGPL-3.0-only
/**
 * High-resolution adult (18-95y) female external pelvic and perineal soft-tissue
 * geometry synthesis, fluid-emitter landmark extraction, and anatomical audit.
 * Strictly guarded under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 */
#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#include "anatomy/reproductive/perineal_organic_sculpt.h"
#include "anatomy/reproductive/vaginal_introitus_detail.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_rig.h"
#include "core/invariants.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

namespace {

struct SubRegionMeta {
  const char* name;
  const char* fma;
};

constexpr std::array<SubRegionMeta, kPerinealSubRegionCount> kSubRegionMeta{{
    {"None", "FMA20462"}, {"MonsPubis", "FMA20462"}, {"LabiaMajoraL", "FMA20366"},
    {"LabiaMajoraR", "FMA20367"}, {"LabiaMinoraL", "FMA20370"}, {"LabiaMinoraR", "FMA20371"},
    {"ClitoralHood", "FMA20378"}, {"ClitoralGlans", "FMA20380"}, {"ClitoralFrenulum", "FMA20382"},
    {"Vestibule", "FMA20388"}, {"UrethralMeatus", "FMA19667"}, {"VaginalIntroitus", "FMA19986"},
    {"Fourchette", "FMA20374"}, {"PerinealBody", "FMA20390"},
}};

inline float clamp_adult_age_f(float age_years) noexcept {
  return std::clamp(age_years, static_cast<float>(kMinAdultAgeYears), static_cast<float>(kMaxAdultAgeYears));
}
inline float clamp01_f(float x) noexcept { return std::clamp(x, 0.0f, 1.0f); }
inline float smoothstep_f(float e0, float e1, float x) noexcept {
  const float d = (std::fabs(e1 - e0) < 1e-6f) ? ((e1 >= e0) ? 1e-6f : -1e-6f) : (e1 - e0);
  const float t = clamp01_f((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

inline constexpr float kPi = 3.14159265358979323846f;
using RGB = std::array<float, 3>;

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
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
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, -1.0f, 0.0f};
}
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a * (1.0f - t) + b * t; }
inline std::array<float, 3> to_arr3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 from_arr3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline uint8_t ao_u8(float v, long lo, long hi) noexcept {
  return static_cast<uint8_t>(std::clamp(std::lround(v * 255.0f), lo, hi));
}
inline RGB lerp_rgb(const RGB& a, const RGB& b, float t) noexcept {
  const float c = clamp01_f(t);
  return {a[0] + (b[0] - a[0]) * c, a[1] + (b[1] - a[1]) * c, a[2] + (b[2] - a[2]) * c};
}
inline RGB eval_mucosa_rgb(const RGB& rest, const RGB& aroused, float ar_eff, float ger_p) noexcept {
  return lerp_rgb(lerp_rgb(rest, RGB{0.81f, 0.59f, 0.57f}, 0.24f * ger_p), aroused, ar_eff);
}

inline double compute_signed_volume6(const std::vector<V3>& pts, const std::vector<uint32_t>& tris) noexcept {
  if (pts.empty() || tris.size() < 3u) return 0.0;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  for (const auto& p : pts) { cx += p.x; cy += p.y; cz += p.z; }
  const double inv = 1.0 / static_cast<double>(pts.size());
  cx *= inv; cy *= inv; cz *= inv;
  double vol6 = 0.0;
  const size_t nt = tris.size() / 3u;
  for (size_t t = 0u; t < nt; ++t) {
    const V3& p0 = pts[tris[t * 3u + 0u]];
    const V3& p1 = pts[tris[t * 3u + 1u]];
    const V3& p2 = pts[tris[t * 3u + 2u]];
    const double ax = p0.x - cx, ay = p0.y - cy, az = p0.z - cz;
    const double bx = p1.x - cx, by = p1.y - cy, bz = p1.z - cz;
    const double dx = p2.x - cx, dy = p2.y - cy, dz = p2.z - cz;
    vol6 += ax * (by * dz - bz * dy) + ay * (bz * dx - bx * dz) + az * (bx * dy - by * dx);
  }
  return vol6;
}

inline void orient_closed_submesh_outward(
    const std::vector<V3>& pts, const std::vector<V3>& refs, std::vector<uint32_t>& tris, bool collapsed) noexcept {
  const size_t nt = tris.size() / 3u;
  if (nt == 0u) return;
  bool flip = false;
  if (!collapsed) {
    flip = (compute_signed_volume6(pts, tris) < 0.0);
  } else {
    double s = 0.0;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      s += static_cast<double>(dot3(cross3(pts[b] - pts[a], pts[c] - pts[a]), refs[a] + refs[b] + refs[c]));
    }
    flip = (s < 0.0);
  }
  if (flip) {
    for (size_t t = 0u; t < nt; ++t) std::swap(tris[t * 3u + 1u], tris[t * 3u + 2u]);
  }
}

struct SubmeshBuffers {
  std::vector<V3> pts, out_refs;
  std::vector<uint8_t> aos, mats;
  std::vector<RGB> rgbs;
  std::vector<float> wets;
  std::vector<std::array<float, 2>> uvs;
  std::vector<uint32_t> tris;

  void init(size_t nv, uint8_t ao, BoneMaterialKind mat, const RGB& rgb, float wet) {
    pts.assign(nv, {});
    out_refs.assign(nv, {0.0f, -1.0f, 0.0f});
    aos.assign(nv, ao);
    mats.assign(nv, static_cast<uint8_t>(mat));
    rgbs.assign(nv, rgb);
    wets.assign(nv, wet);
    uvs.assign(nv, {0.0f, 0.0f});
  }
};

inline std::vector<uint32_t> build_closed_tube_indices(int n_u, int n_v) {
  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((n_u - 1) * n_v * 6 + n_v * 6));
  for (int iu = 0; iu + 1 < n_u; ++iu) {
    for (int iv = 0; iv < n_v; ++iv) {
      const int ivn = (iv + 1) % n_v;
      const uint32_t a = static_cast<uint32_t>(iu * n_v + iv), b = static_cast<uint32_t>(iu * n_v + ivn);
      const uint32_t c = static_cast<uint32_t>((iu + 1) * n_v + iv), d = static_cast<uint32_t>((iu + 1) * n_v + ivn);
      tris.insert(tris.end(), {a, b, d, a, d, c});
    }
  }
  const uint32_t c0 = static_cast<uint32_t>(n_u * n_v), c1 = c0 + 1u, lr = static_cast<uint32_t>((n_u - 1) * n_v);
  for (int iv = 0; iv < n_v; ++iv) {
    const uint32_t v0 = static_cast<uint32_t>(iv), v1 = static_cast<uint32_t>((iv + 1) % n_v);
    tris.insert(tris.end(), {c0, v1, v0, c1, lr + v0, lr + v1});
  }
  return tris;
}

inline std::vector<uint32_t> build_closed_torus_indices(int n_u, int n_v) {
  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>(n_u * n_v * 6));
  for (int iu = 0; iu < n_u; ++iu) {
    const int iun = (iu + 1) % n_u;
    for (int iv = 0; iv < n_v; ++iv) {
      const int ivn = (iv + 1) % n_v;
      const uint32_t a = static_cast<uint32_t>(iu * n_v + iv), b = static_cast<uint32_t>(iu * n_v + ivn);
      const uint32_t c = static_cast<uint32_t>(iun * n_v + iv), d = static_cast<uint32_t>(iun * n_v + ivn);
      tris.insert(tris.end(), {a, b, d, a, d, c});
    }
  }
  return tris;
}

inline std::vector<uint32_t> build_closed_cushion_indices(int n_u, int n_v) {
  const uint32_t lnv = static_cast<uint32_t>(n_u * n_v);
  const size_t perim = static_cast<size_t>(2 * (n_u - 1) + 2 * (n_v - 1));
  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((n_u - 1) * (n_v - 1) * 12) + perim * 6u);
  for (int iu = 0; iu + 1 < n_u; ++iu) {
    for (int iv = 0; iv + 1 < n_v; ++iv) {
      const uint32_t t00 = static_cast<uint32_t>(iu * n_v + iv), t01 = t00 + 1u;
      const uint32_t t10 = static_cast<uint32_t>((iu + 1) * n_v + iv), t11 = t10 + 1u;
      tris.insert(tris.end(), {t00, t10, t11, t00, t11, t01,
                               lnv + t00, lnv + t11, lnv + t10, lnv + t00, lnv + t01, lnv + t11});
    }
  }
  std::vector<uint32_t> ring;
  ring.reserve(perim);
  for (int iu = 0; iu + 1 < n_u; ++iu) ring.push_back(static_cast<uint32_t>(iu * n_v));
  for (int iv = 0; iv + 1 < n_v; ++iv) ring.push_back(static_cast<uint32_t>((n_u - 1) * n_v + iv));
  for (int iu = n_u - 1; iu > 0; --iu) ring.push_back(static_cast<uint32_t>(iu * n_v + (n_v - 1)));
  for (int iv = n_v - 1; iv > 0; --iv) ring.push_back(static_cast<uint32_t>(iv));
  for (size_t k = 0u; k < ring.size(); ++k) {
    const uint32_t ta = ring[k], tb = ring[(k + 1u) % ring.size()];
    tris.insert(tris.end(), {tb, ta, lnv + ta, tb, lnv + ta, lnv + tb});
  }
  return tris;
}

inline void cap_tube_ends(
    SubmeshBuffers& sb, int kU, int kV, const V3& dir0, const V3& dir1,
    float bulge, const V3& collapse_ctr, bool f_col, uint8_t ao0, uint8_t ao1) {
  V3 r0{}, r1{};
  for (int iv = 0; iv < kV; ++iv) {
    r0 = r0 + sb.pts[static_cast<size_t>(iv)];
    r1 = r1 + sb.pts[static_cast<size_t>((kU - 1) * kV + iv)];
  }
  const float inv = 1.0f / static_cast<float>(kV);
  const size_t c0 = static_cast<size_t>(kU * kV), c1 = c0 + 1u;
  sb.pts[c0] = f_col ? (collapse_ctr + dir0 * 0.00015f) : (r0 * inv + dir0 * bulge);
  sb.pts[c1] = f_col ? (collapse_ctr + dir1 * 0.00015f) : (r1 * inv + dir1 * bulge);
  sb.out_refs[c0] = dir0;
  sb.out_refs[c1] = dir1;
  sb.aos[c0] = ao0;
  sb.aos[c1] = ao1;
  sb.uvs[c0] = {0.5f, 0.0f};
  sb.uvs[c1] = {0.5f, 1.0f};
}

void append_subregion_to_result(
    FemalePerinealBuildResult& out, PerinealSubRegion region, const SubmeshBuffers& sb,
    uint8_t joint_id, const V3& fiber_dir, BoneMaterialKind primary_mat,
    float age_y, float arousal_01, bool collapsed) {
  const size_t nv = sb.pts.size(), nt = sb.tris.size() / 3u;
  if (nv == 0u || nt == 0u) return;

  std::vector<V3> face_n(nt);
  bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      face_n[t] = cross3(sb.pts[sb.tris[t * 3u + 1u]] - sb.pts[sb.tris[t * 3u]],
                         sb.pts[sb.tris[t * 3u + 2u]] - sb.pts[sb.tris[t * 3u]]);
    }
  }, 64u);

  std::vector<V3> nrms(nv);
  for (size_t t = 0u; t < nt; ++t) {
    const V3& fn = face_n[t];
    for (int k = 0; k < 3; ++k) nrms[sb.tris[t * 3u + static_cast<size_t>(k)]] = nrms[sb.tris[t * 3u + static_cast<size_t>(k)]] + fn;
  }

  const uint32_t v_base = static_cast<uint32_t>(out.mesh.positions.size() / 3u);
  const uint32_t idx_base = static_cast<uint32_t>(out.mesh.indices.size());
  const size_t new_nv = static_cast<size_t>(v_base) + nv;
  auto& m = out.mesh;
  m.positions.resize(new_nv * 3u); m.normals.resize(new_nv * 3u);
  m.vertex_ao.resize(new_nv); m.vertex_material.resize(new_nv);
  m.vertex_joint_id.resize(new_nv); m.vertex_joint_id_b.resize(new_nv); m.vertex_joint_w_a.resize(new_nv);
  m.vertex_fiber_oct.resize(new_nv * 2u); m.vertex_uv.resize(new_nv * 2u);
  m.indices.resize(static_cast<size_t>(idx_base) + sb.tris.size());
  out.vertex_subregion.resize(new_nv); out.vertex_mucosa_rgb.resize(new_nv); out.vertex_wetness_01.resize(new_nv);

  const auto f_oct = encode_oct_fiber_i8(fiber_dir.x, fiber_dir.y, fiber_dir.z);
  const bool align_mons_top = (!collapsed && region == PerinealSubRegion::MonsPubis);
  const bool align_maj_skirt = (!collapsed && (region == PerinealSubRegion::LabiaMajoraL || region == PerinealSubRegion::LabiaMajoraR));
  const bool align_pbody_top = (!collapsed && region == PerinealSubRegion::PerinealBody);
  const size_t half_nv = nv / 2u;
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const size_t d = static_cast<size_t>(v_base) + i;
      V3 vn = (!collapsed && len3(nrms[i]) > 1e-10f) ? norm3(nrms[i]) : norm3(sb.out_refs[i]);
      if (align_mons_top && i < half_nv) {
        const float uf = clamp01_f(sb.uvs[i][1]), ax = std::fabs(sb.uvs[i][0] * 2.0f - 1.0f);
        if (uf > 0.01f && uf < 0.99f && ax < 0.99f) {
          const float inner = perineal_sculpt::smootherstep(0.0f, 0.26f, uf) *
                              (1.0f - perineal_sculpt::smootherstep(0.66f, 1.0f, uf)) *
                              (1.0f - perineal_sculpt::smootherstep(0.58f, 1.0f, ax));
          const V3 cand = norm3(lerp3(norm3(sb.out_refs[i]), vn, inner));
          if (dot3(cand, vn) > 0.45f) vn = cand;
        }
      } else if (align_maj_skirt) {
        const float vf = sb.uvs[i][0], uf = clamp01_f(sb.uvs[i][1]);
        const float cph = std::cos(2.0f * kPi * vf), sph = std::sin(2.0f * kPi * vf);
        const float pole_w = std::max(1.0f - perineal_sculpt::smootherstep(0.0f, 0.22f, uf),
                                      perineal_sculpt::smootherstep(0.78f, 1.0f, uf));
        const float lat_w = perineal_sculpt::smootherstep(0.56f, 0.94f, cph);
        // Smooth C2 normal blend into live pelvic/groin SAT strictly on exposed top apron & poles.
        const float skirt_w = std::max(lat_w, pole_w * 0.72f) * perineal_sculpt::smootherstep(0.24f, 0.58f, sph);
        if (skirt_w > 0.01f) {
          const V3 cand = norm3(lerp3(vn, norm3(sb.out_refs[i]), skirt_w * 0.44f));
          if (dot3(cand, vn) > 0.58f) vn = cand;
        }
      } else if (align_pbody_top && i < half_nv) {
        const float uf = clamp01_f(sb.uvs[i][1]), ax = std::fabs(sb.uvs[i][0] * 2.0f - 1.0f);
        const float edge_w = std::max(perineal_sculpt::smootherstep(0.36f, 0.94f, ax),
                                      perineal_sculpt::smootherstep(0.50f, 0.96f, uf));
        if (edge_w > 0.01f) {
          const V3 cand = norm3(lerp3(vn, norm3(sb.out_refs[i]), edge_w * 0.62f));
          if (dot3(cand, vn) > 0.50f) vn = cand;
        }
      }
      m.positions[d * 3u] = sb.pts[i].x; m.positions[d * 3u + 1u] = sb.pts[i].y; m.positions[d * 3u + 2u] = sb.pts[i].z;
      m.normals[d * 3u] = vn.x; m.normals[d * 3u + 1u] = vn.y; m.normals[d * 3u + 2u] = vn.z;
      m.vertex_ao[d] = sb.aos[i]; m.vertex_material[d] = sb.mats[i];
      m.vertex_joint_id[d] = joint_id; m.vertex_joint_id_b[d] = joint_id; m.vertex_joint_w_a[d] = 1.0f;
      m.vertex_fiber_oct[d * 2u] = f_oct[0]; m.vertex_fiber_oct[d * 2u + 1u] = f_oct[1];
      m.vertex_uv[d * 2u] = sb.uvs[i][0]; m.vertex_uv[d * 2u + 1u] = sb.uvs[i][1];
      out.vertex_subregion[d] = region; out.vertex_mucosa_rgb[d] = sb.rgbs[i]; out.vertex_wetness_01[d] = sb.wets[i];
    }
  }, 128u);

  bs::parallel_for_range(0u, sb.tris.size(), [&](size_t b, size_t e) {
    for (size_t k = b; k < e; ++k) m.indices[static_cast<size_t>(idx_base) + k] = v_base + sb.tris[k];
  }, 256u);

  V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  double sx = 0.0, sy = 0.0, sz = 0.0, sr = 0.0, sg = 0.0, sb_c = 0.0;
  for (size_t i = 0u; i < nv; ++i) {
    const V3& p = sb.pts[i];
    bmin = {std::min(bmin.x, p.x), std::min(bmin.y, p.y), std::min(bmin.z, p.z)};
    bmax = {std::max(bmax.x, p.x), std::max(bmax.y, p.y), std::max(bmax.z, p.z)};
    sx += p.x; sy += p.y; sz += p.z; sr += sb.rgbs[i][0]; sg += sb.rgbs[i][1]; sb_c += sb.rgbs[i][2];
  }
  const double inv = 1.0 / static_cast<double>(nv);
  out.subregions.push_back(PerinealSubRegionSpan{
      region, perineal_subregion_name(region), perineal_subregion_fma(region),
      v_base, static_cast<uint32_t>(nv), idx_base, static_cast<uint32_t>(sb.tris.size()), primary_mat,
      {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)},
      to_arr3(bmin), to_arr3(bmax),
      {static_cast<float>(sr * inv), static_cast<float>(sg * inv), static_cast<float>(sb_c * inv)},
      evaluate_perineal_tissue_properties(region, age_y, arousal_01)});
  if (!collapsed) ++out.structures_built;
}

struct PerinealArchCurve {
  static constexpr int kN = 64;
  std::array<V3, kN> p{}, n{}, t{};
  std::array<float, kN> s_arc{};
  float total_arc_m = 0.0f;

  void eval(float u, V3& po, V3& no, V3& to) const noexcept {
    const float uf = clamp01_f(u) * static_cast<float>(kN - 1);
    const int i0 = std::clamp(static_cast<int>(std::floor(uf)), 0, kN - 2);
    const float f = uf - static_cast<float>(i0);
    po = lerp3(p[static_cast<size_t>(i0)], p[static_cast<size_t>(i0 + 1)], f);
    no = norm3(lerp3(n[static_cast<size_t>(i0)], n[static_cast<size_t>(i0 + 1)], f));
    to = norm3(lerp3(t[static_cast<size_t>(i0)], t[static_cast<size_t>(i0 + 1)], f));
  }
  float arc_at(float u) const noexcept {
    const float uf = clamp01_f(u) * static_cast<float>(kN - 1);
    const int i0 = std::clamp(static_cast<int>(std::floor(uf)), 0, kN - 2);
    const float f = uf - static_cast<float>(i0);
    return s_arc[static_cast<size_t>(i0)] * (1.0f - f) + s_arc[static_cast<size_t>(i0 + 1)] * f;
  }
  float u_at_arc(float s) const noexcept {
    const float sc = std::clamp(s, 0.0f, total_arc_m);
    for (int k = 0; k + 1 < kN; ++k) {
      const float s0 = s_arc[static_cast<size_t>(k)], s1 = s_arc[static_cast<size_t>(k + 1)];
      if (sc <= s1 || k + 2 == kN) {
        return (static_cast<float>(k) + clamp01_f((sc - s0) / std::max(1e-6f, s1 - s0))) / static_cast<float>(kN - 1);
      }
    }
    return 1.0f;
  }
  float u_at_arc_offset(float u0, float ds) const noexcept { return u_at_arc(arc_at(u0) + ds); }
};

#endif  // BS_EDITION_FULL

}  // namespace

const char* perineal_subregion_name(PerinealSubRegion region) noexcept {
  const size_t i = static_cast<size_t>(region);
  return (i < kPerinealSubRegionCount) ? kSubRegionMeta[i].name : "Unknown";
}

const char* perineal_subregion_fma(PerinealSubRegion region) noexcept {
  const size_t i = static_cast<size_t>(region);
  return (i < kPerinealSubRegionCount) ? kSubRegionMeta[i].fma : "FMA20462";
}

PerinealTissueProperties evaluate_perineal_tissue_properties(
    PerinealSubRegion region, float age_years, float arousal_01) noexcept {
  PerinealTissueProperties tp{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const float age_c = clamp_adult_age_f(age_years);
  const float ar = clamp01_f(arousal_01);
  const float ger_p = smoothstep_f(64.0f, 92.0f, age_c);
  const float soft = 1.0f - 0.28f * ger_p, dry = 1.0f - 0.34f * ger_p;
  switch (region) {
    case PerinealSubRegion::MonsPubis:
      tp = {14.0f * soft, 1.4e-4f / soft, 0.32f, 22.0f * (1.0f - 0.45f * ger_p), 0.48f, 0.08f, 0.14f}; break;
    case PerinealSubRegion::LabiaMajoraL:
    case PerinealSubRegion::LabiaMajoraR:
      tp = {12.5f * soft * (1.0f + 0.12f * ar), 1.7e-4f / soft, 0.30f, 13.5f * (1.0f - 0.34f * ger_p), 0.42f, 0.16f + 0.18f * ar, 0.26f + 0.22f * ar}; break;
    case PerinealSubRegion::LabiaMinoraL:
    case PerinealSubRegion::LabiaMinoraR:
      tp = {8.5f * (1.0f + 0.28f * ar) * (1.0f - 0.18f * ger_p), 3.1e-4f / (1.0f + 0.25f * ar), 0.24f, 3.6f * (1.0f - 0.24f * ger_p), 0.20f - 0.08f * ar, clamp01_f((0.36f + 0.46f * ar) * dry), clamp01_f(0.54f + 0.36f * ar)}; break;
    case PerinealSubRegion::ClitoralHood:
      tp = {10.5f * (1.0f + 0.18f * ar) * soft, 2.4e-4f, 0.25f, 2.2f * (1.0f - 0.18f * ger_p), 0.24f, clamp01_f((0.28f + 0.36f * ar) * dry), clamp01_f(0.42f + 0.32f * ar)}; break;
    case PerinealSubRegion::ClitoralGlans:
      tp = {18.0f * (1.0f + 0.85f * ar) * (1.0f - 0.14f * ger_p), 9.5e-5f / (1.0f + 0.75f * ar), 0.18f, 5.5f * (1.0f + 0.26f * ar), 0.14f - 0.05f * ar, clamp01_f((0.46f + 0.48f * ar) * dry), clamp01_f(0.68f + 0.32f * ar)}; break;
    case PerinealSubRegion::ClitoralFrenulum:
      tp = {11.0f * (1.0f + 0.22f * ar) * soft, 2.3e-4f, 0.22f, 1.8f, 0.20f, clamp01_f((0.38f + 0.44f * ar) * dry), clamp01_f(0.52f + 0.32f * ar)}; break;
    case PerinealSubRegion::Vestibule:
      tp = {15.0f * (1.0f + 0.14f * ar) * soft, 1.5e-4f, 0.26f, 3.2f, 0.12f - 0.05f * ar, clamp01_f((0.58f + 0.40f * ar) * dry), clamp01_f(0.62f + 0.34f * ar)}; break;
    case PerinealSubRegion::UrethralMeatus:
      tp = {17.0f * soft, 1.3e-4f, 0.24f, 2.6f, 0.13f, clamp01_f((0.62f + 0.32f * ar) * dry), clamp01_f(0.58f + 0.28f * ar)}; break;
    case PerinealSubRegion::VaginalIntroitus:
      tp = {16.5f * (1.0f + 0.18f * ar) * soft, 1.4e-4f, 0.26f, 3.8f, 0.10f - 0.04f * ar, clamp01_f((0.66f + 0.32f * ar) * dry), clamp01_f(0.66f + 0.30f * ar)}; break;
    case PerinealSubRegion::Fourchette:
      tp = {13.5f * (1.0f + 0.14f * ar) * soft, 1.9e-4f, 0.24f, 2.4f, 0.16f, clamp01_f((0.52f + 0.40f * ar) * dry), clamp01_f(0.50f + 0.32f * ar)}; break;
    case PerinealSubRegion::PerinealBody:
      tp = {26.0f * (1.0f - 0.22f * ger_p), 7.5e-5f / (1.0f - 0.20f * ger_p), 0.34f, 9.0f, 0.44f, clamp01_f((0.20f + 0.24f * ar) * dry), 0.22f}; break;
    case PerinealSubRegion::None:
    case PerinealSubRegion::Count: break;
  }
#else
  (void)region; (void)age_years; (void)arousal_01;
#endif
  return tp;
}

PerinealPelvicAnchors extract_perineal_pelvic_anchors(const ProceduralSkeleton& skel, float stature_scale) noexcept {
  PerinealPelvicAnchors anchors{};
  const float st = std::clamp(stature_scale, 0.75f, 1.30f);
  anchors.symphysis_center = {0.0f, 0.875f * st, 0.064f * st};
  anchors.pelvis_center = {0.0f, 0.905f * st, 0.000f};
  anchors.collapse_center = anchors.pelvis_center;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  bool has_sym = false, has_sac = false;
  V3 sym_c{0.0f, 0.875f * st, 0.064f * st}, sac_c{0.0f, 0.935f * st, -0.065f * st};
  auto centroid = [](const ProceduralBoneMesh& m, V3& c) -> bool {
    const size_t nv = m.positions.size() / 3u;
    if (nv == 0u) return false;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (size_t i = 0u; i < nv; ++i) { sx += m.positions[i * 3u]; sy += m.positions[i * 3u + 1u]; sz += m.positions[i * 3u + 2u]; }
    const double inv = 1.0 / static_cast<double>(nv);
    c = {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
    return true;
  };
  for (const auto& pt : skel.parts) {
    if (pt.positions.empty()) continue;
    if (pt.name == "PubicSymphysisFibrocartilage") has_sym = centroid(pt, sym_c);
    else if (pt.name == "Sacrum") has_sac = centroid(pt, sac_c);
    else if (pt.name == "Adipose_TorsoSubcutaneous") {
      anchors.sat_positions_xyz = pt.positions.data();
      anchors.sat_vertex_count = pt.positions.size() / 3u;
    } else if (pt.name == "Organ_Vagina" || pt.name == "Organ_ReproductiveFemale") {
      const size_t nv = pt.positions.size() / 3u;
      float min_y = 1e9f;
      for (size_t i = 0u; i < nv; ++i) {
        if (std::fabs(pt.positions[i * 3u]) < 0.028f * st) min_y = std::min(min_y, pt.positions[i * 3u + 1u]);
      }
      if (min_y < 1e8f) {
        double ix = 0.0, iy = 0.0, iz = 0.0;
        size_t cnt = 0u;
        for (size_t i = 0u; i < nv; ++i) {
          const float px = pt.positions[i * 3u], py = pt.positions[i * 3u + 1u], pz = pt.positions[i * 3u + 2u];
          if (std::fabs(px) < 0.022f * st && py <= min_y + 0.010f * st) { ix += px; iy += py; iz += pz; ++cnt; }
        }
        if (cnt > 0u) {
          const double inv = 1.0 / static_cast<double>(cnt);
          anchors.has_vagina_introitus = true;
          anchors.vagina_introitus_pos = {static_cast<float>(ix * inv), static_cast<float>(iy * inv), static_cast<float>(iz * inv)};
        }
      }
    }
  }
  if (has_sym) anchors.symphysis_center = to_arr3(sym_c);
  if (has_sym || has_sac) {
    anchors.pelvis_center = {0.0f, 0.5f * (sac_c.y + sym_c.y), 0.5f * (sac_c.z + sym_c.z)};
    anchors.collapse_center = anchors.pelvis_center;
  }
#else
  (void)skel;
#endif
  return anchors;
}

FemalePerinealBuildResult build_female_external_perineal_anatomy(
    const FemalePerinealOptions& opt, const PerinealPelvicAnchors& anchors) {
  FemalePerinealBuildResult out{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  out.edition_enabled = true;
  out.collapsed = opt.collapse_to_homologue;

  const float age_y = clamp_adult_age_f(opt.age_years);
  const float st_scale = std::clamp(opt.stature_scale, 0.75f, 1.30f);
  const float bf_frac = std::clamp(opt.body_fat_fraction, 0.08f, 0.55f);
  const float parity_mod = clamp01_f(std::clamp(opt.parity_count, 0.0f, 8.0f) / 4.0f);
  const float arousal = clamp01_f(opt.arousal_01);
  out.effective_age_years = age_y;
  out.effective_arousal_01 = arousal;

  const BodyPhenotypeParams& ph = opt.phenotype;
  const float mons_f = std::clamp(static_cast<float>(ph.mons_pubis_fullness), 0.45f, 1.85f);
  const float maj_f = std::clamp(static_cast<float>(ph.labia_majora_fullness), 0.45f, 1.85f);
  const float ap_sc = std::clamp(static_cast<float>(ph.labia_majora_length_mm) / 93.0f, 0.75f, 1.30f);
  const float clf_d = std::clamp(static_cast<float>(ph.pudendal_cleft_depth), 0.40f, 1.85f);
  const float min_pm = std::clamp(static_cast<float>(ph.labia_minora_protrusion_mm), -4.0f, 24.0f) * 0.001f * st_scale;
  const float min_as = std::clamp(static_cast<float>(ph.labia_minora_asymmetry), -1.0f, 1.0f);
  const float clit_s = std::clamp(static_cast<float>(ph.clitoral_hood_length_mm) / 18.0f, 0.45f, 1.75f);
  const float pbody_sc = std::clamp(static_cast<float>(ph.perineal_body_length_mm) / 31.0f, 0.50f, 1.60f);

  // Adult age remodeling (18-95y): postmenopausal adipose atrophy, dermal laxity & mucosal thinning.
  const float mid_age = clamp01_f((age_y - 25.0f) / 65.0f);
  const float postmeno = smoothstep_f(48.0f, 64.0f, age_y);
  const float ger_p = smoothstep_f(64.0f, 92.0f, age_y);
  const float fat_mod = std::clamp(0.86f + 0.65f * (bf_frac - 0.22f), 0.72f, 1.24f);
  const float mons_age = (1.0f - 0.10f * postmeno) * (1.0f - 0.44f * ger_p);
  const float maj_rx_age = (1.0f - 0.08f * mid_age) * (1.0f - 0.24f * ger_p);
  const float maj_rn_age = (1.0f - 0.12f * mid_age) * (1.0f - 0.34f * ger_p);
  const float min_age = (1.0f - 0.18f * mid_age) * (1.0f - 0.34f * ger_p);
  const float glans_age = 1.0f - 0.14f * ger_p;
  const float dry_age = 1.0f - 0.34f * ger_p;
  const float arousal_eff = arousal * (1.0f - 0.22f * ger_p);

  const V3 sym_c = from_arr3(anchors.symphysis_center), collapse_ctr = from_arr3(anchors.collapse_center);
  const bool f_col = opt.collapse_to_homologue;
  const uint8_t j_pe = opt.pelvis_joint_id;

  out.mesh.fma_id = "FMA20462";
  out.mesh.name = "Adipose_PerinealGenital";
  out.mesh.material = BoneMaterialKind::SubcutaneousAdipose;
  out.mesh.hounsfield_units = -82.0f;

  // Live torso/pelvis SAT queries (pr_clean == 0 strictly excludes medial thighs).
  const float* sat_xyz = anchors.sat_positions_xyz;
  const size_t n_sat = (sat_xyz != nullptr) ? anchors.sat_vertex_count : 0u;
  const uint8_t* sat_pr = anchors.sat_part_regions;
  auto sample_arch_y = [&](float z_q, float fb) -> float {
    if (n_sat == 0u) return fb;
    float min_y = 1e9f; bool hit = false;
    for (size_t i = 0u; i < n_sat; ++i) {
      if (sat_pr != nullptr && sat_pr[i] != 0u) continue;
      const float px = sat_xyz[i * 3u], py = sat_xyz[i * 3u + 1u], pz = sat_xyz[i * 3u + 2u];
      if (std::fabs(px) > 0.022f * st_scale || py > sym_c.y + 0.005f * st_scale ||
          py < sym_c.y - 0.085f * st_scale || std::fabs(pz - z_q) > 0.016f * st_scale) continue;
      if (py < min_y) { min_y = py; hit = true; }
    }
    return hit ? std::max(min_y, sym_c.y - 0.072f * st_scale) : fb;
  };
  auto sample_pubic_z = [&](float y_q, float fb) -> float {
    if (n_sat == 0u) return fb;
    float max_z = -1e9f; bool hit = false;
    for (size_t i = 0u; i < n_sat; ++i) {
      if (sat_pr != nullptr && sat_pr[i] != 0u) continue;
      const float px = sat_xyz[i * 3u], py = sat_xyz[i * 3u + 1u], pz = sat_xyz[i * 3u + 2u];
      if (std::fabs(px) > 0.024f * st_scale || std::fabs(py - y_q) > 0.014f * st_scale || pz < 0.010f * st_scale) continue;
      if (pz > max_z) { max_z = pz; hit = true; }
    }
    return hit ? max_z : fb;
  };

  // Build C2-smooth, strictly anterior-to-posterior monotonic sagittal arch curve P_arch(u).
  const float y_nadir_live = sample_arch_y(0.0f, sym_c.y - 0.056f * st_scale);
  const float y_comm_live = y_nadir_live + 0.038f * st_scale;
  const float z_comm_live = sample_pubic_z(y_comm_live, sym_c.z + 0.018f * st_scale);
  const float z_ant = std::clamp(z_comm_live - 0.001f * st_scale + 0.003f * (mons_f - 1.0f) * st_scale,
                                 0.048f * st_scale, 0.145f * st_scale);
  const float z_mid = 0.008f * st_scale;
  const float z_pos = (-0.026f * ap_sc - 0.024f * pbody_sc) * st_scale;

  PerinealArchCurve arch{};
  for (int k = 0; k < PerinealArchCurve::kN; ++k) {
    const float u = static_cast<float>(k) / static_cast<float>(PerinealArchCurve::kN - 1);
    const float phi = u * (0.90f * kPi), cph = std::cos(phi), sph = std::sin(phi);
    const float rx_z = (cph >= 0.0f) ? std::max(0.024f * st_scale, z_ant - z_mid)
                                     : std::max(0.028f * st_scale, z_mid - z_pos);
    const float ry_a = (cph >= 0.0f) ? (0.038f * st_scale) : (0.016f * st_scale);
    float z_k = z_mid + cph * rx_z;
    float y_k = (y_nadir_live + ry_a) - sph * ry_a;
    if (u < 0.36f) {
      const float z_surf = sample_pubic_z(y_k, z_k);
      z_k += (z_surf - z_k) * (0.80f * (1.0f - smoothstep_f(0.22f, 0.36f, u)));
    } else {
      y_k = std::min(y_k, sample_arch_y(z_k, y_nadir_live)) + 0.011f * st_scale * smoothstep_f(0.72f, 1.0f, u);
    }
    arch.p[static_cast<size_t>(k)] = {0.0f, y_k, z_k};
  }
  for (int k = 1; k < PerinealArchCurve::kN; ++k) {
    const float zp = arch.p[static_cast<size_t>(k - 1)].z;
    if (arch.p[static_cast<size_t>(k)].z > zp - 0.0008f * st_scale) arch.p[static_cast<size_t>(k)].z = zp - 0.0008f * st_scale;
  }
  for (int sp = 0; sp < 4; ++sp) {
    auto nxt = arch.p;
    for (int k = 1; k + 1 < PerinealArchCurve::kN; ++k) {
      nxt[static_cast<size_t>(k)] = arch.p[static_cast<size_t>(k - 1)] * 0.25f +
                                    arch.p[static_cast<size_t>(k)] * 0.50f +
                                    arch.p[static_cast<size_t>(k + 1)] * 0.25f;
    }
    arch.p = nxt;
  }
  for (int k = 1; k < PerinealArchCurve::kN; ++k) {
    arch.s_arc[static_cast<size_t>(k)] = arch.s_arc[static_cast<size_t>(k - 1)] +
                                         len3(arch.p[static_cast<size_t>(k)] - arch.p[static_cast<size_t>(k - 1)]);
  }
  arch.total_arc_m = arch.s_arc[PerinealArchCurve::kN - 1];
  for (int k = 0; k < PerinealArchCurve::kN; ++k) {
    const V3 tr = (k == 0) ? (arch.p[1] - arch.p[0])
                           : ((k + 1 == PerinealArchCurve::kN)
                                  ? (arch.p[PerinealArchCurve::kN - 1] - arch.p[PerinealArchCurve::kN - 2])
                                  : (arch.p[static_cast<size_t>(k + 1)] - arch.p[static_cast<size_t>(k - 1)]));
    arch.t[static_cast<size_t>(k)] = norm3(tr);
    V3 no = norm3(cross3(arch.t[static_cast<size_t>(k)], V3{1.0f, 0.0f, 0.0f}));
    if (no.y > 0.15f) no = norm3(V3{0.0f, -0.60f, std::max(0.25f, no.z)});
    arch.n[static_cast<size_t>(k)] = no;
  }

  // Clinical arc-length landmark stations along P_arch(u), aligned 1:1 with Organ_Vagina (~+12 mm Z).
  const float ap_m = 0.88f + 0.12f * ap_sc;
  const float u_glans = std::clamp(arch.u_at_arc(0.044f * st_scale * ap_m), 0.22f, 0.34f);
  const float u_meatus = std::clamp(arch.u_at_arc_offset(u_glans, 0.022f * st_scale * ap_m), u_glans + 0.09f, 0.58f);
  float u_introitus = std::clamp(arch.u_at_arc_offset(u_meatus, 0.020f * st_scale * ap_m), u_meatus + 0.09f, 0.74f);
  const float u_fourchette = std::clamp(arch.u_at_arc_offset(u_introitus, 0.022f * st_scale * ap_m), u_introitus + 0.09f, 0.87f);
  const float u_perineal_mid = std::clamp(arch.u_at_arc_offset(u_fourchette, 0.017f * st_scale * pbody_sc), u_fourchette + 0.05f, 0.96f);

  V3 vag_align_offset{};
  if (anchors.has_vagina_introitus && !f_col) {
    const V3 vp = from_arr3(anchors.vagina_introitus_pos);
    float best_u = u_introitus, best_d2 = 1e9f;
    for (int k = 0; k < PerinealArchCurve::kN; ++k) {
      const float uk = static_cast<float>(k) / static_cast<float>(PerinealArchCurve::kN - 1);
      if (uk < u_meatus + 0.07f || uk > u_fourchette - 0.07f) continue;
      const V3 d = arch.p[static_cast<size_t>(k)] - vp;
      const float d2 = dot3(d, d);
      if (d2 < best_d2) { best_d2 = d2; best_u = uk; }
    }
    u_introitus = std::clamp(u_introitus * 0.45f + best_u * 0.55f, u_meatus + 0.08f, u_fourchette - 0.08f);
    V3 pi{}, ni{}, ti{};
    arch.eval(u_introitus, pi, ni, ti);
    const V3 raw = vp - pi;
    const float rl = len3(raw), lim = 0.0040f * st_scale;
    vag_align_offset = (rl > lim) ? (raw * (lim / rl)) : raw;
    vag_align_offset.z = std::clamp(vag_align_offset.z, -0.0025f * st_scale, 0.0025f * st_scale);
  }

  const RGB skin_col = lerp_rgb({0.87f, 0.70f, 0.61f}, {0.82f, 0.66f, 0.58f}, 0.35f * ger_p);
  const RGB kMinoraRest{0.88f, 0.58f, 0.57f}, kMinoraAr{0.72f, 0.22f, 0.27f};
  const RGB kGlansRest{0.89f, 0.55f, 0.56f}, kGlansAr{0.70f, 0.18f, 0.23f};
  const float part_01 = clamp01_f(opt.labial_parting_01);
  const float abd_01 = clamp01_f(opt.thigh_abduction_01);
  const float labial_open = clamp01_f(0.80f * abd_01 + 0.90f * part_01);

  // Pre-collect live pelvic/perineal SAT cloud via shared header sampler for seamless lateral feathering
  // and guaranteed vestibular clearance above live torso skin (zero poke-through!).
  perineal_sculpt::PelvicSatSampler sat_sampler{};
  sat_sampler.build(sat_xyz, n_sat, sat_pr, y_nadir_live - 0.032f * st_scale,
                    y_comm_live + 0.055f * st_scale, z_pos - 0.025f * st_scale,
                    z_ant + 0.032f * st_scale, st_scale);
  const bool has_pelvic_sat = sat_sampler.has_pelvic();
  auto sample_pelvic_sat_with_normal = [&](const V3& q, const V3& na_dir, float& out_surf_s, V3& out_n) -> bool {
    out_n = na_dir;
    return has_pelvic_sat && perineal_sculpt::PelvicSatSampler::sample_cloud_with_normal(
        sat_sampler.pelvic, q.x, q.y, q.z, na_dir.x, na_dir.y, na_dir.z,
        0.0120f * st_scale, st_scale, out_surf_s, out_n.x, out_n.y, out_n.z);
  };

  if (!f_col && sat_sampler.has_midline()) {
    std::array<float, PerinealArchCurve::kN> lift{};
    for (int k = 0; k < PerinealArchCurve::kN; ++k) {
      const float uk = static_cast<float>(k) / static_cast<float>(PerinealArchCurve::kN - 1);
      const float zone_w = smoothstep_f(std::max(0.08f, u_glans - 0.12f), u_glans, uk) *
                           (1.0f - smoothstep_f(u_fourchette, std::min(0.98f, u_fourchette + 0.10f), uk));
      if (zone_w < 1e-3f) continue;
      float mid_dn = 0.0f;
      const V3& pk = arch.p[static_cast<size_t>(k)];
      const V3& nk = arch.n[static_cast<size_t>(k)];
      if (perineal_sculpt::PelvicSatSampler::sample_cloud(
              sat_sampler.midline_torso, pk.x, pk.y, pk.z, nk.x, nk.y, nk.z, 0.012f * st_scale, st_scale, mid_dn)) {
        const float needed = (mid_dn + 0.00115f * st_scale) - 0.00055f * st_scale;
        if (needed > 0.0f) lift[static_cast<size_t>(k)] = std::min(needed, 0.0032f * st_scale) * zone_w;
      }
    }
    for (int sp = 0; sp < 4; ++sp) {
      auto nxt = lift;
      for (int k = 1; k + 1 < PerinealArchCurve::kN; ++k) {
        nxt[static_cast<size_t>(k)] = 0.25f * lift[static_cast<size_t>(k - 1)] + 0.50f * lift[static_cast<size_t>(k)] +
                                      0.25f * lift[static_cast<size_t>(k + 1)];
      }
      lift = nxt;
    }
    for (int k = 0; k < PerinealArchCurve::kN; ++k) {
      arch.p[static_cast<size_t>(k)] = arch.p[static_cast<size_t>(k)] + arch.n[static_cast<size_t>(k)] * lift[static_cast<size_t>(k)];
    }
  }
  const float vest_base_n = (0.00135f - 0.00050f * clamp01_f(clf_d - 0.75f)) * st_scale;

  // Build coupled high-resolution Vestibule (urethral carina + fossa navicularis + open portal)
  // and VaginalIntroitus (apposed H/crescentic slit, asymmetric hymenal carunculae & deep rugated canal).
  IntroitusArchFrame arch_frame{};
  for (int k = 0; k < PerinealArchCurve::kN; ++k) {
    const size_t ku = static_cast<size_t>(k);
    arch_frame.p[ku] = to_arr3(arch.p[ku]);
    arch_frame.n[ku] = to_arr3(arch.n[ku]);
    arch_frame.t[ku] = to_arr3(arch.t[ku]);
    arch_frame.s_arc[ku] = arch.s_arc[ku];
  }
  arch_frame.total_arc_m = arch.total_arc_m;

  VaginalIntroitusDetailParams intro_params{};
  intro_params.age_years = age_y;
  intro_params.stature_scale = st_scale;
  intro_params.parity_mod = parity_mod;
  intro_params.arousal_01 = arousal;
  intro_params.arousal_eff = arousal_eff;
  intro_params.labial_parting_01 = part_01;
  intro_params.thigh_abduction_01 = abd_01;
  intro_params.maj_f = maj_f;
  intro_params.clf_d = clf_d;
  intro_params.u_glans = u_glans;
  intro_params.u_meatus = u_meatus;
  intro_params.u_introitus = u_introitus;
  intro_params.u_fourchette = u_fourchette;
  intro_params.pelvis_joint_id = j_pe;
  intro_params.collapse_to_homologue = f_col;
  intro_params.collapse_center = to_arr3(collapse_ctr);
  intro_params.vag_align_offset = to_arr3(vag_align_offset);
  intro_params.has_vagina_target = anchors.has_vagina_introitus;
  intro_params.vagina_target_pos = anchors.vagina_introitus_pos;
  const VaginalIntroitusDetailResult intro_detail = build_vaginal_introitus_detail(arch_frame, intro_params);

  auto to_submesh_buffers = [](const IntroitusSubmeshOutput& src) -> SubmeshBuffers {
    SubmeshBuffers sb{};
    sb.pts.resize(src.pts.size());
    sb.out_refs.resize(src.out_refs.size());
    for (size_t i = 0u; i < src.pts.size(); ++i) {
      sb.pts[i] = from_arr3(src.pts[i]);
      sb.out_refs[i] = from_arr3(src.out_refs[i]);
    }
    sb.aos = src.aos; sb.mats = src.mats; sb.rgbs = src.rgbs;
    sb.wets = src.wets; sb.uvs = src.uvs; sb.tris = src.tris;
    return sb;
  };

  // 1. MonsPubis (28x24 closed watertight subcutaneous fat cushion conformally feathered beneath torso skin)
  V3 mons_peak_pos{};
  const float mons_peak_thick_mm = (14.0f + 13.0f * mons_f) * fat_mod * mons_age * st_scale;
  {
    constexpr int kU = 28, kV = 24;
    const size_t lnv = static_cast<size_t>(kU * kV);
    SubmeshBuffers sb{};
    sb.init(lnv * 2u, 242u, BoneMaterialKind::SubcutaneousAdipose, skin_col, 0.08f);
    const float y_base = y_comm_live - 0.002f * st_scale, y_span = 0.098f * st_scale;
    const float mons_lax_y = -0.0042f * ger_p * st_scale;
    const float mons_proj = (0.0038f + 0.0068f * mons_f) * fat_mod * mons_age * st_scale;

    // Fit local anterior pubic torso SAT surface via shared WLS helper for seamless MonsPubis feathering.
    perineal_sculpt::PubicSatSurfaceFitter pubic_fit{};
    pubic_fit.build(sat_xyz, n_sat, sat_pr, y_base - 0.035f * st_scale,
                    y_base + y_span + 0.045f * st_scale, st_scale);
    const bool has_local_sat = pubic_fit.ready();
    auto sample_local_pubic_surface = [&](float xq, float yq, float z_fb, V3& out_n) -> float {
      return pubic_fit.sample(xq, yq, z_fb, st_scale, out_n.x, out_n.y, out_n.z);
    };

    bs::parallel_for(0u, static_cast<size_t>(kU), [&](size_t iu_s) {
      const float uf = static_cast<float>(iu_s) / static_cast<float>(kU - 1);
      const float y_row = y_base + uf * y_span + mons_lax_y * (1.0f - 0.45f * uf);
      const float hw = (0.020f + 0.036f * std::pow(uf, 0.72f)) * st_scale;
      const float z_fb = z_ant + (0.0095f * std::sin(kPi * std::pow(uf, 0.85f)) + 0.0025f * uf) * st_scale;
      const float dome_u = std::exp(-std::pow((uf - 0.46f) / 0.34f, 2.0f)), edge_u = std::sin(kPi * uf);
      const float crease = -0.00055f * ger_p * std::sin(uf * 6.0f * kPi) * edge_u * st_scale;
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1), sl = vf * 2.0f - 1.0f, ax = std::fabs(sl);
        const float xp = sl * hw, ex = std::cos(0.5f * kPi * ax);
        const float feather = smoothstep_f(0.0f, 0.28f, uf) * (1.0f - smoothstep_f(0.62f, 1.0f, uf)) *
                              (1.0f - smoothstep_f(0.54f, 1.0f, ax));
        V3 nt_v = norm3({sl * 0.22f, 0.12f * (uf - 0.45f), 1.0f});
        float z_out = 0.0f;
        if (has_local_sat) {
          // Live torso SAT already sculpts the seamless Gaussian Mons Pubis mound (`adipose_torso_sat.cpp`).
          // Tuck this subcutaneous cushion conformally beneath Skin_IntegumentTorso across the entire outer margin
          // so Skin_IntegumentPerineal (+0.75 mm) NEVER produces a visible triangular perimeter seam!
          const float z_sat_loc = sample_local_pubic_surface(xp, y_row, z_fb - 0.0055f * ax * ax * st_scale, nt_v);
          const float low_tuck = (1.0f - smoothstep_f(0.0f, 0.22f, uf)) * 0.0028f;
          const float tuck_m = (0.0020f + 0.0034f * (1.0f - feather) + low_tuck) * st_scale;
          z_out = z_sat_loc - tuck_m + crease;
        } else {
          const float ing = -0.0024f * smoothstep_f(0.58f, 1.0f, ax) * smoothstep_f(0.20f, 0.85f, uf) * st_scale;
          z_out = z_fb - 0.0050f * ax * ax * st_scale +
                  mons_proj * dome_u * std::exp(-std::pow(ax / 0.68f, 2.0f)) * feather + ing -
                  0.0024f * (1.0f - feather) * st_scale + crease;
        }
        const float cth = (0.0017f + 0.0034f * edge_u * ex) * st_scale;
        const size_t it = iu_s * static_cast<size_t>(kV) + static_cast<size_t>(iv), ib = lnv + it;
        sb.pts[it] = f_col ? (collapse_ctr + V3{xp, y_row - y_base, 0.002f} * 0.008f) : V3{xp, y_row, z_out};
        sb.pts[ib] = f_col ? (collapse_ctr + V3{xp, y_row - y_base, -0.002f} * 0.008f) : V3{xp, y_row, z_out - cth};
        sb.out_refs[it] = nt_v; sb.out_refs[ib] = nt_v * -1.0f;
        sb.aos[it] = ao_u8(0.955f - 0.025f * smoothstep_f(0.75f, 1.0f, ax), 220L, 248L);
        sb.aos[ib] = 156u; sb.uvs[it] = {vf, uf}; sb.uvs[ib] = {vf, uf};
      }
    });
    sb.tris = build_closed_cushion_indices(kU, kV);
    orient_closed_submesh_outward(sb.pts, sb.out_refs, sb.tris, f_col);
    mons_peak_pos = sb.pts[static_cast<size_t>((kU / 2) * kV + (kV / 2))];
    append_subregion_to_result(out, PerinealSubRegion::MonsPubis, sb, j_pe, {0.0f, 1.0f, 0.0f},
                               BoneMaterialKind::SubcutaneousAdipose, age_y, arousal, f_col);
  }

  // 2 & 3. LabiaMajoraL (+X) & LabiaMajoraR (-X): soft lower-profile organic adipose cushions
  //        with wide 12-16 mm C2 feathered groin/mons apron, open light-wrapping medial cheeks,
  //        ~3.8% L/R micro-asymmetry & 0.25-0.45 mm cutaneous transverse micro-rugae.
  const float cleft_half_gap = std::clamp(
      (0.0024f - 0.0004f * (maj_f - 1.0f) + 0.0018f * arousal_eff + 0.0064f * labial_open) * st_scale,
      0.0014f * st_scale, 0.0124f * st_scale);
  double maj_vol_proxy_m3 = 0.0;
  const float u_maj_start = 0.088f;
  const float u_maj_end = std::min(0.92f, u_fourchette + 0.042f);
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const PerinealSubRegion reg = (si == 0) ? PerinealSubRegion::LabiaMajoraL : PerinealSubRegion::LabiaMajoraR;
    constexpr int kU = 60, kV = 34;
    SubmeshBuffers sb{};
    sb.init(static_cast<size_t>(kU * kV + 2), 240u, BoneMaterialKind::SubcutaneousAdipose, skin_col, 0.12f);
    std::array<float, kU> ring_area{};
    const RGB inner_muc = eval_mucosa_rgb({0.87f, 0.62f, 0.60f}, {0.74f, 0.28f, 0.31f}, arousal_eff, ger_p);
    bs::parallel_for(0u, static_cast<size_t>(kU), [&](size_t iu_s) {
      const float uf = static_cast<float>(iu_s) / static_cast<float>(kU - 1);
      const float u_arch = u_maj_start + (u_maj_end - u_maj_start) * uf;
      V3 pa{}, na{}, ta{};
      arch.eval(u_arch, pa, na, ta);
      const auto lon = perineal_sculpt::eval_majora_longitudinal(uf, s, st_scale);
      const float rx = std::max(0.00048f * st_scale,
                                (0.0082f + 0.0025f * maj_f) * fat_mod * maj_rx_age * lon.env_x * st_scale);
      const float rn = std::max(0.00036f * st_scale,
                                (0.0028f + 0.0016f * maj_f) * fat_mod * maj_rn_age * lon.env_n * st_scale);
      ring_area[iu_s] = kPi * rx * rn;
      const V3 c_ring =
          pa + V3{s * (cleft_half_gap + rx * 1.03f) + lon.medial_meander_m + lon.comm_pull_x_m,
                  -0.0044f * ger_p * lon.env_n * st_scale, 0.0f} +
          na * ((0.0001f + 0.00085f * maj_f * maj_rn_age) * lon.env_n * st_scale + lon.pole_tuck_m);
      float pole_sat_dn = 0.0f, mid_sat_dn = 0.0f, out_sat_dn = 0.0f;
      V3 pole_sat_n = na, mid_sat_n = na, out_sat_n = na;
      const bool has_pole_sat = (!f_col && has_pelvic_sat && lon.pole_blend_w > 0.04f &&
                                 sample_pelvic_sat_with_normal(c_ring, na, pole_sat_dn, pole_sat_n));
      const bool has_mid_sat = (!f_col && has_pelvic_sat &&
                                sample_pelvic_sat_with_normal(c_ring + V3{s * rx * 0.92f, 0.0f, 0.0f}, na, mid_sat_dn, mid_sat_n));
      const bool has_out_sat = (!f_col && has_pelvic_sat &&
                                sample_pelvic_sat_with_normal(c_ring + V3{s * rx * 1.65f, 0.0f, 0.0f}, na, out_sat_dn, out_sat_n));
      const bool has_lat_sat = has_mid_sat || has_out_sat;
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV);
        const float ph_a = 2.0f * kPi * vf, cph = std::cos(ph_a), sph = std::sin(ph_a);
        const auto cs = perineal_sculpt::eval_majora_cross_section(vf, uf, s, lon.env_n, rx, rn, ger_p, st_scale);
        const size_t idx = iu_s * static_cast<size_t>(kV) + static_cast<size_t>(iv);
        sb.mats[idx] = static_cast<uint8_t>((cs.harts_w > 0.55f) ? BoneMaterialKind::LipMucosa : BoneMaterialKind::SubcutaneousAdipose);
        const RGB medial_warm = lerp_rgb(skin_col, inner_muc, 0.26f * cs.dermal_warm_w);
        sb.rgbs[idx] = lerp_rgb(medial_warm, inner_muc, cs.harts_w);
        sb.wets[idx] = clamp01_f((0.10f + 0.08f * cs.dermal_warm_w + 0.30f * cs.harts_w + 0.24f * cs.harts_w * arousal_eff) *
                                 (0.75f + 0.25f * dry_age));
        sb.uvs[idx] = {vf, uf};
        if (f_col) {
          sb.pts[idx] = collapse_ctr + V3{cs.lx, cs.ln, (uf - 0.5f) * 0.01f} * 0.012f;
          sb.out_refs[idx] = norm3({s * cph, sph, 0.0f});
          sb.aos[idx] = 200u;
        } else {
          V3 wp = c_ring + V3{cs.lx, 0.0f, 0.0f} + na * cs.ln;
          V3 sat_n_loc = na;
          // Smooth 3-station ring-coherent C2 conformance into live pelvic & thigh-groin SAT (0 seam, 0 inversions!).
          const float blend_w = clamp01_f(std::max(cs.lat_skirt_w, lon.pole_blend_w * 0.94f));
          if (has_pelvic_sat && blend_w > 0.01f && (has_lat_sat || has_pole_sat)) {
            const float out_t = perineal_sculpt::smootherstep(0.28f, 0.92f, clamp01_f(cph));
            const float lat_dn = (has_mid_sat && has_out_sat)
                                     ? (mid_sat_dn * (1.0f - out_t) + out_sat_dn * out_t)
                                     : (has_out_sat ? out_sat_dn : mid_sat_dn);
            const V3 lat_n = (has_mid_sat && has_out_sat)
                                 ? norm3(lerp3(mid_sat_n, out_sat_n, out_t))
                                 : (has_out_sat ? out_sat_n : mid_sat_n);
            const float ref_dn = (has_lat_sat && has_pole_sat)
                                     ? (lat_dn * (1.0f - lon.pole_blend_w) + pole_sat_dn * lon.pole_blend_w)
                                     : (has_lat_sat ? lat_dn : pole_sat_dn);
            sat_n_loc = (has_lat_sat && has_pole_sat)
                            ? norm3(lerp3(lat_n, pole_sat_n, lon.pole_blend_w))
                            : (has_lat_sat ? lat_n : pole_sat_n);
            const float skirt_depth = (0.00058f + 0.00112f * lon.pole_blend_w) * st_scale;
            const float shift_dn = std::clamp(ref_dn - skirt_depth, -0.013f * st_scale, 0.0045f * st_scale);
            wp = wp + na * (shift_dn * blend_w);
          }
          if (s > 0.0f && wp.x < 0.0007f * st_scale) wp.x = 0.0007f * st_scale;
          if (s < 0.0f && wp.x > -0.0007f * st_scale) wp.x = -0.0007f * st_scale;
          sb.pts[idx] = wp;
          const V3 raw_ref = norm3(wp - c_ring);
          const float flat_ref = std::max(cs.lat_skirt_w, lon.pole_blend_w * 0.85f) * smoothstep_f(0.16f, 0.54f, sph);
          sb.out_refs[idx] = norm3(lerp3(raw_ref, sat_n_loc, flat_ref * 0.78f));
          const float rug_ao = std::clamp(cs.rugae_m / std::max(1e-5f, 0.00028f * st_scale), -1.0f, 1.0f) * 0.013f;
          const float soft_gc = cs.lat_skirt_w * smoothstep_f(-0.15f, 0.45f, sph) * 0.009f;
          sb.aos[idx] = ao_u8(0.978f - clamp01_f(-cph) * (0.056f + 0.020f * clamp01_f(clf_d * 0.7f)) - soft_gc - 0.036f * clamp01_f(-sph) + rug_ao, 212L, 250L);
        }
      }
    });
    V3 p0{}, n0{}, t0{}, p1{}, n1{}, t1{};
    arch.eval(u_maj_start, p0, n0, t0); arch.eval(u_maj_end, p1, n1, t1);
    cap_tube_ends(sb, kU, kV, t0 * -1.0f, t1, 0.00035f * st_scale, collapse_ctr, f_col, 224u, 220u);
    if (!f_col) {
      const float ds = (arch.arc_at(u_maj_end) - arch.arc_at(u_maj_start)) / static_cast<float>(kU - 1);
      for (float a : ring_area) maj_vol_proxy_m3 += static_cast<double>(a * ds);
    }
    sb.tris = build_closed_tube_indices(kU, kV);
    orient_closed_submesh_outward(sb.pts, sb.out_refs, sb.tris, f_col);
    append_subregion_to_result(out, reg, sb, j_pe, {0.0f, 0.0f, -1.0f},
                               BoneMaterialKind::SubcutaneousAdipose, age_y, arousal, f_col);
  }

  // 4. Vestibule (48x24 smooth C2 cosine-rolled mucosal floor w/ anterior urethral carina & fossa navicularis)
  {
    const SubmeshBuffers sb = to_submesh_buffers(intro_detail.vestibule);
    append_subregion_to_result(out, PerinealSubRegion::Vestibule, sb, j_pe, from_arr3(intro_detail.vestibule.fiber_dir),
                               intro_detail.vestibule.primary_material, age_y, arousal, f_col);
  }

  // 5 & 6. LabiaMinoraL & LabiaMinoraR (2 x [56x26] delicate organically undulating mucosal folds)
  const float maj_crown_ref = (0.0038f + 0.0014f * maj_f) * maj_rn_age * st_scale;
  float min_prot_l_mm = 0.0f, min_prot_r_mm = 0.0f, min_th_sum_mm = 0.0f;
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const PerinealSubRegion reg = (si == 0) ? PerinealSubRegion::LabiaMinoraL : PerinealSubRegion::LabiaMinoraR;
    // Subtle natural living L/R asymmetry (~4%) plus explicit phenotype asymmetry slider.
    const float side_asym = std::clamp(1.0f + s * (0.022f + 0.34f * min_as), 0.56f, 1.50f);
    constexpr int kU = 56, kV = 26;
    const RGB base_c = eval_mucosa_rgb(kMinoraRest, kMinoraAr, arousal_eff, ger_p);
    const RGB edge_c = eval_mucosa_rgb({0.84f, 0.51f, 0.52f}, {0.68f, 0.18f, 0.23f}, arousal_eff, ger_p);
    const RGB outer_skin_blend = lerp_rgb(skin_col, base_c, 0.45f);
    SubmeshBuffers sb{};
    sb.init(static_cast<size_t>(kU * kV + 2), 236u, BoneMaterialKind::LipMucosa, base_c,
            clamp01_f((0.40f + 0.44f * arousal_eff) * dry_age));
    const float u_m0 = std::max(0.18f, u_glans - 0.008f), u_m1 = u_fourchette;
    const float full_th = std::clamp(
        (0.0029f + 0.0014f * clamp01_f(min_pm / (0.020f * st_scale))) * (1.0f + 0.14f * arousal_eff) * (1.0f - 0.24f * ger_p),
        0.0025f, 0.0052f) * st_scale;
    min_th_sum_mm += full_th * 1000.0f;
    std::array<float, kU> peak_out{};

    bs::parallel_for(0u, static_cast<size_t>(kU), [&](size_t iu_s) {
      const float uf = static_cast<float>(iu_s) / static_cast<float>(kU - 1);
      V3 pa{}, na{}, ta{};
      arch.eval(u_m0 + (u_m1 - u_m0) * uf, pa, na, ta);
      const auto ms = perineal_sculpt::eval_minora_station(
          uf, s, min_pm, min_as, full_th, arousal_eff, labial_open, st_scale);
      const float eff = (min_pm > 0.0f)
                            ? (maj_crown_ref * 0.72f + min_pm * (1.02f + 0.08f * arousal_eff))
                            : std::max(0.0026f * st_scale, maj_crown_ref * 0.72f + min_pm * 0.30f);
      const float tout = std::max(0.0016f * st_scale, eff * side_asym * min_age) * ms.env * ms.scal + vest_base_n * 0.35f;
      peak_out[iu_s] = tout;
      const float root_d = vest_base_n - 0.0014f * st_scale;
      const float hh = std::max(0.00085f * st_scale, 0.5f * (tout - root_d)), mn = 0.5f * (tout + root_d);
      const V3 cm = pa + V3{ms.x_base_m, 0.0f, 0.0f} + na * mn;
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV);
        const auto mcs = perineal_sculpt::eval_minora_cross_section(vf, uf, s, ms, hh, labial_open, st_scale);
        const size_t idx = iu_s * static_cast<size_t>(kV) + static_cast<size_t>(iv);
        sb.mats[idx] = static_cast<uint8_t>((mcs.muc_w < 0.45f) ? BoneMaterialKind::SubcutaneousAdipose : BoneMaterialKind::LipMucosa);
        const RGB fold_rgb = lerp_rgb(base_c, edge_c, 0.44f * mcs.rim_w + 0.24f * mcs.medial_w);
        sb.rgbs[idx] = lerp_rgb(outer_skin_blend, fold_rgb, mcs.muc_w);
        sb.wets[idx] = clamp01_f((0.20f + 0.22f * mcs.muc_w + 0.24f * mcs.medial_w + 0.34f * arousal_eff) * dry_age);
        sb.uvs[idx] = {vf, uf};
        if (f_col) {
          sb.pts[idx] = collapse_ctr + V3{s * 0.0002f + mcs.lx * 0.02f, mcs.ln * 0.01f, (uf - 0.5f) * 0.004f};
          sb.out_refs[idx] = norm3({std::cos(2.0f * kPi * vf), std::sin(2.0f * kPi * vf), 0.0f}); sb.aos[idx] = 228u;
        } else {
          V3 wp = cm + V3{mcs.lx, 0.0f, 0.0f} + na * mcs.ln;
          if (s > 0.0f && wp.x < 0.0003f * st_scale) wp.x = 0.0003f * st_scale;
          if (s < 0.0f && wp.x > -0.0003f * st_scale) wp.x = -0.0003f * st_scale;
          sb.pts[idx] = wp; sb.out_refs[idx] = norm3(wp - cm);
          sb.aos[idx] = ao_u8(mcs.ao_01, 228L, 248L);
        }
      }
    });
    float mp = 0.0f;
    for (float v : peak_out) mp = std::max(mp, v);
    if (si == 0) min_prot_l_mm = mp * 1000.0f; else min_prot_r_mm = mp * 1000.0f;
    V3 p0{}, n0{}, t0{}, p1{}, n1{}, t1{};
    arch.eval(u_m0, p0, n0, t0); arch.eval(u_m1, p1, n1, t1);
    cap_tube_ends(sb, kU, kV, t0 * -1.0f, t1, 0.00030f * st_scale, collapse_ctr, f_col, 232u, 230u);
    sb.tris = build_closed_tube_indices(kU, kV);
    orient_closed_submesh_outward(sb.pts, sb.out_refs, sb.tris, f_col);
    append_subregion_to_result(out, reg, sb, j_pe, {0.0f, 0.0f, -1.0f},
                               BoneMaterialKind::LipMucosa, age_y, arousal, f_col);
  }

  // 7. ClitoralGlans (22x20 closed ovoid dome w/ 15-35% arousal tumescence & warm rose flush)
  V3 p_cl{}, n_cl{}, t_cl{};
  arch.eval(u_glans, p_cl, n_cl, t_cl);
  const float hood_base_out = vest_base_n + (0.00030f + 0.00040f * maj_f * maj_rn_age) * st_scale;
  const float gl_tum = 1.0f + 0.26f * arousal_eff, gl_sc = (0.92f + 0.14f * clit_s) * glans_age;
  const float gl_rx = 0.00185f * gl_sc * gl_tum * st_scale;
  const float gl_rt = 0.00265f * gl_sc * (1.0f + 0.24f * arousal_eff) * st_scale;
  const float gl_rn = 0.00160f * gl_sc * gl_tum * st_scale;
  const float gl_ctr_n = hood_base_out + (-0.00050f + 0.00115f * arousal_eff) * st_scale;
  const V3 gl_ctr = p_cl + n_cl * gl_ctr_n;
  const V3 glans_apex_pos = gl_ctr + n_cl * gl_rn;
  {
    constexpr int kU = 22, kV = 20;
    SubmeshBuffers sb{};
    sb.init(static_cast<size_t>(kU * kV + 2), 238u, BoneMaterialKind::LipMucosa,
            eval_mucosa_rgb(kGlansRest, kGlansAr, arousal_eff, ger_p), clamp01_f((0.50f + 0.46f * arousal_eff) * dry_age));
    bs::parallel_for(0u, static_cast<size_t>(kU), [&](size_t iu_s) {
      const float uf = (static_cast<float>(iu_s) + 0.5f) / static_cast<float>(kU);
      const float th = kPi * (0.08f + 0.84f * uf), sth = std::sin(th), cth = std::cos(th);
      const float cor = 1.0f + 0.06f * std::exp(-std::pow((uf - 0.34f) / 0.16f, 2.0f));
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV), ph = 2.0f * kPi * vf;
        const float cph = std::cos(ph), sph = std::sin(ph);
        const V3 loc = V3{cph * sth * gl_rx * cor, 0.0f, 0.0f} + n_cl * (sph * sth * gl_rn * cor) + t_cl * (-cth * gl_rt);
        const size_t idx = iu_s * static_cast<size_t>(kV) + static_cast<size_t>(iv);
        sb.pts[idx] = f_col ? (collapse_ctr + loc * 0.03f) : (gl_ctr + loc);
        sb.out_refs[idx] = norm3(loc);
        sb.aos[idx] = ao_u8(0.925f + 0.045f * clamp01_f(sph) - 0.030f * clamp01_f(cth), 228L, 248L);
        sb.uvs[idx] = {vf, uf};
      }
    });
    const size_t c0 = static_cast<size_t>(kU * kV), c1 = c0 + 1u;
    sb.pts[c0] = f_col ? (collapse_ctr - t_cl * 0.0001f) : (gl_ctr - t_cl * gl_rt);
    sb.pts[c1] = f_col ? (collapse_ctr + t_cl * 0.0001f) : (gl_ctr + t_cl * gl_rt);
    sb.out_refs[c0] = t_cl * -1.0f; sb.out_refs[c1] = t_cl;
    sb.aos[c0] = 230u; sb.aos[c1] = 246u; sb.uvs[c0] = {0.5f, 0.0f}; sb.uvs[c1] = {0.5f, 1.0f};
    sb.tris = build_closed_tube_indices(kU, kV);
    orient_closed_submesh_outward(sb.pts, sb.out_refs, sb.tris, f_col);
    append_subregion_to_result(out, PerinealSubRegion::ClitoralGlans, sb, j_pe, t_cl,
                               BoneMaterialKind::LipMucosa, age_y, arousal, f_col);
  }

  // 8. ClitoralHood (36x28 soft low-profile rounded organic dermal fold nestled beneath anterior
  //    commissure, softly rolled ~0.88 mm free rim, seamlessly splitting into LabiaMinoraL/R)
  V3 hood_apex_pos{};
  const float u_hood_ant = std::max(0.145f, u_glans - 0.056f * clit_s);
  const float u_hood_post_mid = std::clamp(u_glans + 0.015f * (0.80f + 0.20f * clit_s) - 0.040f * arousal_eff,
                                           u_hood_ant + 0.024f, u_glans + 0.030f);
  const float u_gl_hs = 0.024f * gl_sc * (1.0f + 0.24f * arousal_eff);
  const float glans_exposure_01 = clamp01_f((u_glans + u_gl_hs - u_hood_post_mid) / std::max(1e-4f, 2.0f * u_gl_hs));
  {
    constexpr int kU = 36, kV = 28;
    const RGB hood_muc = eval_mucosa_rgb({0.88f, 0.59f, 0.58f}, {0.73f, 0.24f, 0.28f}, arousal_eff, ger_p);
    const RGB hood_skin = lerp_rgb(skin_col, hood_muc, 0.22f);
    SubmeshBuffers sb{};
    sb.init(static_cast<size_t>(kU * kV + 2), 238u, BoneMaterialKind::LipMucosa, hood_muc,
            clamp01_f((0.30f + 0.36f * arousal_eff) * dry_age));
    const float glans_top_n = gl_ctr_n + gl_rn;
    bs::parallel_for(0u, static_cast<size_t>(kU), [&](size_t iu_s) {
      const float uf = static_cast<float>(iu_s) / static_cast<float>(kU - 1);
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV);
        const float ph = 2.0f * kPi * vf, cph = std::cos(ph), sph = std::sin(ph);
        const auto hs = perineal_sculpt::eval_clitoral_hood_sample(
            uf, vf, u_hood_ant, u_hood_post_mid, u_meatus,
            hood_base_out, glans_top_n, clit_s, arousal_eff, glans_age, ger_p, st_scale);
        V3 pv{}, nva{}, tva{};
        arch.eval(hs.u_arch, pv, nva, tva);
        const V3 e_cowl = norm3(V3{hs.cowl_x, 0.0f, 0.0f} + nva * hs.cowl_n);
        const V3 wp = pv + V3{hs.x_off, 0.0f, 0.0f} + nva * hs.n_mid + e_cowl * hs.th_off;
        const size_t idx = iu_s * static_cast<size_t>(kV) + static_cast<size_t>(iv);
        sb.pts[idx] = f_col ? (collapse_ctr + (wp - gl_ctr) * 0.02f) : wp;
        sb.out_refs[idx] = norm3(e_cowl * sph + tva * (cph * 0.55f));
        sb.mats[idx] = static_cast<uint8_t>((hs.muc_w < 0.45f) ? BoneMaterialKind::SubcutaneousAdipose : BoneMaterialKind::LipMucosa);
        sb.rgbs[idx] = lerp_rgb(hood_skin, hood_muc, hs.muc_w);
        sb.wets[idx] = clamp01_f((0.14f + 0.24f * hs.muc_w + 0.34f * arousal_eff) * dry_age);
        sb.aos[idx] = ao_u8(hs.ao_01, 227L, 248L);
        sb.uvs[idx] = {vf, uf};
      }
    });
    cap_tube_ends(sb, kU, kV, {-1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 0.00034f * st_scale, collapse_ctr, f_col, 232u, 232u);
    hood_apex_pos = sb.pts[static_cast<size_t>((kU / 2) * kV + (kV / 4))];
    sb.tris = build_closed_tube_indices(kU, kV);
    orient_closed_submesh_outward(sb.pts, sb.out_refs, sb.tris, f_col);
    append_subregion_to_result(out, PerinealSubRegion::ClitoralHood, sb, j_pe, {0.0f, 0.0f, -1.0f},
                               BoneMaterialKind::LipMucosa, age_y, arousal, f_col);
  }

  // 9. ClitoralFrenulum (paired 22x16 recessed ventral V-bands tucked cleanly under glans into anterior minora)
  {
    constexpr int kU = 22, kV = 16;
    SubmeshBuffers combined{};
    const RGB f_rgb = eval_mucosa_rgb(kMinoraRest, kMinoraAr, arousal_eff, ger_p);
    const float f_wet = clamp01_f((0.44f + 0.42f * arousal_eff) * dry_age);
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      SubmeshBuffers sb{};
      sb.init(static_cast<size_t>(kU * kV + 2), 234u, BoneMaterialKind::LipMucosa, f_rgb, f_wet);
      const V3 ps = gl_ctr + V3{s * 0.00055f * st_scale, 0.0f, 0.0f} - n_cl * (gl_rn * 0.62f) + t_cl * (gl_rt * 0.30f);
      V3 pea{}, nea{}, tea{};
      arch.eval(u_glans + 0.026f, pea, nea, tea);
      const V3 pe = pea + V3{s * 0.0029f * st_scale, 0.0f, 0.0f} + nea * (vest_base_n - 0.00015f * st_scale);
      const V3 pm = lerp3(ps, pe, 0.50f) - n_cl * (0.00012f * st_scale);
      bs::parallel_for(0u, static_cast<size_t>(kU), [&](size_t iu_s) {
        const float uf = static_cast<float>(iu_s) / static_cast<float>(kU - 1), om = 1.0f - uf;
        const V3 cp = ps * (om * om) + pm * (2.0f * om * uf) + pe * (uf * uf);
        const V3 tg = norm3((pm - ps) * (2.0f * om) + (pe - pm) * (2.0f * uf));
        const V3 eb = norm3(cross3(tg, n_cl)), en = norm3(cross3(eb, tg));
        const float rb = (0.00028f + 0.00014f * std::sin(kPi * uf)) * (1.0f + 0.10f * arousal_eff) * st_scale;
        for (int iv = 0; iv < kV; ++iv) {
          const float vf = static_cast<float>(iv) / static_cast<float>(kV), ph = 2.0f * kPi * vf;
          const V3 off = eb * (std::cos(ph) * rb * 0.85f) + en * (std::sin(ph) * rb * 0.95f);
          const size_t idx = iu_s * static_cast<size_t>(kV) + static_cast<size_t>(iv);
          sb.pts[idx] = f_col ? (collapse_ctr + off * 0.03f) : (cp + off);
          sb.out_refs[idx] = norm3(off);
          sb.aos[idx] = ao_u8(0.925f + 0.035f * std::sin(ph), 228L, 246L);
          sb.uvs[idx] = {vf, uf};
        }
      });
      cap_tube_ends(sb, kU, kV, norm3(ps - pm), norm3(pe - pm), 0.00022f * st_scale, collapse_ctr, f_col, 230u, 230u);
      sb.tris = build_closed_tube_indices(kU, kV);
      orient_closed_submesh_outward(sb.pts, sb.out_refs, sb.tris, f_col);
      const uint32_t voff = static_cast<uint32_t>(combined.pts.size());
      combined.pts.insert(combined.pts.end(), sb.pts.begin(), sb.pts.end());
      combined.out_refs.insert(combined.out_refs.end(), sb.out_refs.begin(), sb.out_refs.end());
      combined.aos.insert(combined.aos.end(), sb.aos.begin(), sb.aos.end());
      combined.mats.insert(combined.mats.end(), sb.mats.begin(), sb.mats.end());
      combined.rgbs.insert(combined.rgbs.end(), sb.rgbs.begin(), sb.rgbs.end());
      combined.wets.insert(combined.wets.end(), sb.wets.begin(), sb.wets.end());
      combined.uvs.insert(combined.uvs.end(), sb.uvs.begin(), sb.uvs.end());
      for (uint32_t ti : sb.tris) combined.tris.push_back(voff + ti);
    }
    append_subregion_to_result(out, PerinealSubRegion::ClitoralFrenulum, combined, j_pe, t_cl,
                               BoneMaterialKind::LipMucosa, age_y, arousal, f_col);
  }

  // 10. UrethralMeatus (28x16 low-profile bilabial periurethral mucosal papillae w/ stellate dimple flush on vestibule)
  V3 pm_u{}, nm_u{}, tm_u{};
  arch.eval(u_meatus, pm_u, nm_u, tm_u);
  const V3 meatus_ctr = pm_u + nm_u * (vest_base_n + 0.00026f * st_scale);
  {
    constexpr int kU = 28, kV = 16;
    SubmeshBuffers sb{};
    sb.init(static_cast<size_t>(kU * kV), 236u, BoneMaterialKind::LipMucosa,
            eval_mucosa_rgb({0.87f, 0.54f, 0.55f}, {0.70f, 0.19f, 0.24f}, arousal_eff, ger_p),
            clamp01_f((0.64f + 0.30f * arousal_eff) * dry_age));
    bs::parallel_for(0u, static_cast<size_t>(kU), [&](size_t iu_s) {
      const float uf = static_cast<float>(iu_s) / static_cast<float>(kU);
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV);
        const auto ms = perineal_sculpt::eval_urethral_meatus_sample(uf, vf, arousal_eff, st_scale);
        const V3 off = V3{ms.x_off, 0.0f, 0.0f} + tm_u * ms.t_off + nm_u * ms.n_off;
        const size_t idx = iu_s * static_cast<size_t>(kV) + static_cast<size_t>(iv);
        sb.pts[idx] = f_col ? (collapse_ctr + off * 0.03f) : (meatus_ctr + off);
        sb.out_refs[idx] = norm3(V3{ms.ref_x, 0.0f, 0.0f} + tm_u * ms.ref_t + nm_u * ms.ref_n);
        sb.aos[idx] = ao_u8(ms.ao_01, 228L, 248L);
        sb.uvs[idx] = {vf, uf};
      }
    });
    sb.tris = build_closed_torus_indices(kU, kV);
    orient_closed_submesh_outward(sb.pts, sb.out_refs, sb.tris, f_col);
    append_subregion_to_result(out, PerinealSubRegion::UrethralMeatus, sb, j_pe, nm_u,
                               BoneMaterialKind::LipMucosa, age_y, arousal, f_col);
  }

  // 11. VaginalIntroitus (64x56 apposed H/crescentic slit, scalloped carunculae & recessed rugated canal)
  {
    const SubmeshBuffers sb = to_submesh_buffers(intro_detail.introitus);
    append_subregion_to_result(out, PerinealSubRegion::VaginalIntroitus, sb, j_pe, from_arr3(intro_detail.introitus.fiber_dir),
                               intro_detail.introitus.primary_material, age_y, arousal, f_col);
  }

  // 12. Fourchette (28x16 delicate C2-feathered crescentic posterior mucosal web welded to vestibule & minora)
  V3 pf_u{}, nf_u{}, tf_u{};
  arch.eval(u_fourchette, pf_u, nf_u, tf_u);
  {
    constexpr int kU = 28, kV = 16;
    SubmeshBuffers sb{};
    sb.init(static_cast<size_t>(kU * kV + 2), 236u, BoneMaterialKind::LipMucosa,
            eval_mucosa_rgb(kMinoraRest, kMinoraAr, arousal_eff, ger_p), clamp01_f((0.52f + 0.40f * arousal_eff) * dry_age));
    bs::parallel_for(0u, static_cast<size_t>(kU), [&](size_t iu_s) {
      const float uf = static_cast<float>(iu_s) / static_cast<float>(kU - 1);
      const auto fs = perineal_sculpt::eval_fourchette_station(uf, vest_base_n, parity_mod, ger_p, st_scale);
      const V3 pc = pf_u + V3{fs.x_off, 0.0f, 0.0f} + tf_u * fs.t_off + nf_u * fs.n_off;
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV), ph = 2.0f * kPi * vf;
        const V3 off = tf_u * (std::cos(ph) * fs.r_t) + nf_u * (std::sin(ph) * fs.r_n);
        const size_t idx = iu_s * static_cast<size_t>(kV) + static_cast<size_t>(iv);
        sb.pts[idx] = f_col ? (collapse_ctr + off * 0.03f) : (pc + off);
        sb.out_refs[idx] = norm3(off);
        sb.aos[idx] = ao_u8(0.930f + 0.032f * std::sin(ph), 228L, 246L);
        sb.uvs[idx] = {vf, uf};
      }
    });
    cap_tube_ends(sb, kU, kV, {-1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 0.00024f * st_scale, collapse_ctr, f_col, 232u, 232u);
    sb.tris = build_closed_tube_indices(kU, kV);
    orient_closed_submesh_outward(sb.pts, sb.out_refs, sb.tris, f_col);
    append_subregion_to_result(out, PerinealSubRegion::Fourchette, sb, j_pe, {1.0f, 0.0f, 0.0f},
                               BoneMaterialKind::LipMucosa, age_y, arousal, f_col);
  }

  // 13. PerinealBody (20x18 closed watertight C2-feathered perineal bridge conformally blended into pelvic SAT)
  V3 drip_ridge_pos{}, drip_ridge_n{0.0f, -1.0f, 0.0f};
  {
    constexpr int kU = 20, kV = 18;
    const size_t lnv = static_cast<size_t>(kU * kV);
    SubmeshBuffers sb{};
    sb.init(lnv * 2u, 224u, BoneMaterialKind::SubcutaneousAdipose, skin_col,
            clamp01_f((0.18f + 0.22f * arousal_eff) * dry_age));
    const float u_pb0 = std::min(0.92f, u_fourchette + 0.008f);
    bs::parallel_for(0u, static_cast<size_t>(kU), [&](size_t iu_s) {
      const float uf = static_cast<float>(iu_s) / static_cast<float>(kU - 1);
      V3 pa{}, na{}, ta{};
      arch.eval(u_pb0 + (1.0f - u_pb0) * uf, pa, na, ta);
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1), sl = vf * 2.0f - 1.0f;
        const auto pbs = perineal_sculpt::eval_perineal_body_sample(uf, vf, vest_base_n, parity_mod, ger_p, st_scale);
        const size_t it = iu_s * static_cast<size_t>(kV) + static_cast<size_t>(iv), ib = lnv + it;
        V3 pt = pa + V3{pbs.x_off, pbs.y_lax, 0.0f} + na * pbs.n_top;
        V3 ref_n = na;
        if (!f_col && has_pelvic_sat && pbs.sat_blend_w > 0.01f) {
          float sat_dn = 0.0f;
          V3 sat_n = na;
          if (sample_pelvic_sat_with_normal(pt, na, sat_dn, sat_n)) {
            const float target_dn = std::clamp(sat_dn - (0.00060f + 0.00125f * pbs.sat_blend_w) * st_scale,
                                               -0.012f * st_scale, 0.0025f * st_scale);
            pt = pt + na * (target_dn * pbs.sat_blend_w);
            ref_n = norm3(lerp3(na, sat_n, pbs.sat_blend_w * 0.85f));
          }
        }
        sb.pts[it] = f_col ? (collapse_ctr + V3{sl * 0.0003f, (uf - 0.5f) * 0.0003f, 0.0002f}) : pt;
        sb.pts[ib] = f_col ? (collapse_ctr + V3{sl * 0.0003f, (uf - 0.5f) * 0.0003f, -0.0002f}) : (pt - na * pbs.thick);
        sb.out_refs[it] = ref_n; sb.out_refs[ib] = na * -1.0f;
        sb.aos[it] = ao_u8(pbs.ao_01, 218L, 248L); sb.aos[ib] = 176u;
        sb.uvs[it] = {vf, uf}; sb.uvs[ib] = {vf, uf};
      }
    });
    const int iud = std::clamp(
        static_cast<int>(std::lround(clamp01_f((u_perineal_mid - u_pb0) / std::max(1e-4f, 1.0f - u_pb0)) * static_cast<float>(kU - 1))),
        1, kU - 2);
    drip_ridge_pos = sb.pts[static_cast<size_t>(iud * kV + (kV / 2))];
    V3 pdt{}, tdt{};
    arch.eval(u_perineal_mid, pdt, drip_ridge_n, tdt);
    sb.tris = build_closed_cushion_indices(kU, kV);
    orient_closed_submesh_outward(sb.pts, sb.out_refs, sb.tris, f_col);
    append_subregion_to_result(out, PerinealSubRegion::PerinealBody, sb, j_pe, {0.0f, 0.0f, -1.0f},
                               BoneMaterialKind::SubcutaneousAdipose, age_y, arousal, f_col);
  }

  out.total_vertices = out.mesh.positions.size() / 3u;
  out.total_triangles = out.mesh.indices.size() / 3u;
  // Map all vertices onto continuous `kTileTorso` groin UVs (`u in [0.06..0.16], v in [0.674..0.700]`)
  // matching `Skin_IntegumentTorso` dermal pore scale 1:1 so `eval_skin_mat_gpu` renders living skin grain!
  if (out.mesh.vertex_uv.size() == out.total_vertices * 2u) {
    bs::parallel_for_range(0u, out.total_vertices, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const auto uv = f_col ? std::array<float, 2>{0.110f, 0.684f}
                              : perineal_sculpt::eval_perineal_torso_skin_uv(
                                    out.mesh.positions[i * 3u + 0u], out.mesh.positions[i * 3u + 1u],
                                    out.mesh.positions[i * 3u + 2u], y_nadir_live, z_pos, st_scale);
        out.mesh.vertex_uv[i * 2u + 0u] = uv[0];
        out.mesh.vertex_uv[i * 2u + 1u] = uv[1];
      }
    }, 256u);
  }
  if (!f_col) {
    V3 p_comm{}, n_comm{}, t_comm{};
    arch.eval(0.0f, p_comm, n_comm, t_comm);
    const V3 intro_ctr_v = from_arr3(intro_detail.introitus_center);
    out.landmarks = PerinealFluidLandmarks{
        true, to_arr3(mons_peak_pos), to_arr3(p_comm), to_arr3(hood_apex_pos), to_arr3(glans_apex_pos),
        to_arr3(meatus_ctr), intro_detail.introitus_center, intro_detail.bartholin_l_pos, intro_detail.bartholin_r_pos,
        intro_detail.fourchette_pool_pos, to_arr3(drip_ridge_pos),
        intro_detail.introitus_normal, to_arr3(norm3(nm_u)), intro_detail.fourchette_pool_normal, to_arr3(norm3(drip_ridge_n)),
        len3(meatus_ctr - gl_ctr) * 1000.0f, len3(intro_ctr_v - meatus_ctr) * 1000.0f,
        (2.0f * gl_rx) * 1000.0f, glans_exposure_01, min_prot_l_mm, min_prot_r_mm,
        0.5f * min_th_sum_mm, static_cast<float>(maj_vol_proxy_m3 * 1.0e6), mons_peak_thick_mm,
        intro_detail.slit_width_mm, intro_detail.slit_height_mm, intro_detail.canal_recess_depth_mm,
        intro_detail.canal_rugae_amplitude_mm, intro_detail.hymenal_carunculae_relief_mm,
        intro_detail.hymenal_lr_asymmetry_mm, intro_detail.urethral_carina_height_mm,
        intro_detail.fossa_navicularis_depth_mm};
  }
#else
  (void)opt; (void)anchors;
#endif
  return out;
}

FemalePerinealBuildResult build_female_external_perineal_anatomy(
    const BodyGenome& genome, const PerinealPelvicAnchors& anchors, float arousal_01, bool collapse_to_homologue) {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  FemalePerinealOptions opt{};
  opt.age_years = static_cast<float>(genome.age_years);
  opt.stature_scale = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15) / 1.74);
  opt.body_fat_fraction = static_cast<float>(genome.metabolic.body_fat_fraction);
  opt.parity_count = static_cast<float>(genome.physiology.parity_count);
  opt.arousal_01 = arousal_01;
  opt.phenotype = genome.phenotype;
  opt.pelvis_joint_id = static_cast<uint8_t>(RigJointId::PelvisRoot);
  opt.collapse_to_homologue = collapse_to_homologue || (genome.sex == BiologicalSex::Male);
  return build_female_external_perineal_anatomy(opt, anchors);
#else
  (void)genome; (void)anchors; (void)arousal_01; (void)collapse_to_homologue;
  return FemalePerinealBuildResult{};
#endif
}

ProceduralBoneMesh extract_perineal_subregion_mesh(const FemalePerinealBuildResult& built, PerinealSubRegion region) {
  ProceduralBoneMesh sub{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (!built.edition_enabled) return sub;
  auto slice = [](auto& dst, const auto& src, size_t off, size_t cnt) {
    if (src.size() >= off + cnt) {
      dst.assign(src.begin() + static_cast<std::ptrdiff_t>(off), src.begin() + static_cast<std::ptrdiff_t>(off + cnt));
    }
  };
  for (const auto& sp : built.subregions) {
    if (sp.region != region) continue;
    const size_t v0 = sp.vertex_offset, nv = sp.vertex_count, i0 = sp.index_offset, ni = sp.index_count;
    if (v0 + nv > built.mesh.positions.size() / 3u || i0 + ni > built.mesh.indices.size()) return {};
    sub.fma_id = sp.fma_id; sub.name = sp.name; sub.material = sp.primary_material;
    sub.hounsfield_units = (sp.primary_material == BoneMaterialKind::SubcutaneousAdipose) ? -82.0f : 36.0f;
    slice(sub.positions, built.mesh.positions, v0 * 3u, nv * 3u);
    slice(sub.normals, built.mesh.normals, v0 * 3u, nv * 3u);
    slice(sub.vertex_ao, built.mesh.vertex_ao, v0, nv);
    slice(sub.vertex_material, built.mesh.vertex_material, v0, nv);
    slice(sub.vertex_joint_id, built.mesh.vertex_joint_id, v0, nv);
    slice(sub.vertex_joint_id_b, built.mesh.vertex_joint_id_b, v0, nv);
    slice(sub.vertex_joint_w_a, built.mesh.vertex_joint_w_a, v0, nv);
    slice(sub.vertex_fiber_oct, built.mesh.vertex_fiber_oct, v0 * 2u, nv * 2u);
    slice(sub.vertex_uv, built.mesh.vertex_uv, v0 * 2u, nv * 2u);
    sub.indices.resize(ni);
    for (size_t k = 0u; k < ni; ++k) sub.indices[k] = built.mesh.indices[i0 + k] - sp.vertex_offset;
    break;
  }
#else
  (void)built; (void)region;
#endif
  return sub;
}

FemalePerinealAuditReport audit_female_perineal_anatomy(const FemalePerinealBuildResult& built) {
  FemalePerinealAuditReport rep{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  rep.edition_enabled = built.edition_enabled;
  if (!built.edition_enabled || built.collapsed) return rep;

  const size_t nv = built.mesh.positions.size() / 3u, nt = built.mesh.indices.size() / 3u;
  rep.total_vertices = nv; rep.total_triangles = nt; rep.subregion_count = built.subregions.size();

  float min_y = 1e9f, min_z = 1e9f, max_z = -1e9f;
  for (size_t i = 0u; i < nv; ++i) {
    const float x = built.mesh.positions[i * 3u], y = built.mesh.positions[i * 3u + 1u], z = built.mesh.positions[i * 3u + 2u];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || std::fabs(x) > 1.2f || y < -0.15f || y > 2.5f || std::fabs(z) > 1.2f) {
      ++rep.non_finite_vertices;
    } else {
      min_y = std::min(min_y, y); min_z = std::min(min_z, z); max_z = std::max(max_z, z);
    }
    if (i * 3u + 2u < built.mesh.normals.size()) {
      const float nx = built.mesh.normals[i * 3u], ny = built.mesh.normals[i * 3u + 1u], nz = built.mesh.normals[i * 3u + 2u];
      const float nl = std::sqrt(std::max(0.0f, nx * nx + ny * ny + nz * nz));
      if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) || nl < 0.90f || nl > 1.10f) ++rep.non_finite_normals;
    } else {
      ++rep.non_finite_normals;
    }
  }
  rep.min_y_m = (min_y < 1e8f) ? min_y : 0.0f;
  rep.min_z_m = (min_z < 1e8f) ? min_z : 0.0f;
  rep.max_z_m = (max_z > -1e8f) ? max_z : 0.0f;

  std::array<bool, kPerinealSubRegionCount> seen{};
  bool maj_l = false, maj_r = false, min_l = false, min_r = false;
  for (const auto& sp : built.subregions) {
    const size_t r = static_cast<size_t>(sp.region);
    if (r > 0u && r < kPerinealSubRegionCount && sp.vertex_count > 0u && sp.index_count > 0u) seen[r] = true;
    if (sp.region == PerinealSubRegion::LabiaMajoraL && sp.centroid[0] > 0.0f) maj_l = true;
    if (sp.region == PerinealSubRegion::LabiaMajoraR && sp.centroid[0] < 0.0f) maj_r = true;
    if (sp.region == PerinealSubRegion::LabiaMinoraL && sp.centroid[0] > 0.0f) min_l = true;
    if (sp.region == PerinealSubRegion::LabiaMinoraR && sp.centroid[0] < 0.0f) min_r = true;
  }
  rep.all_subregions_present = true;
  for (size_t r = 1u; r < kPerinealSubRegionCount; ++r) { if (!seen[r]) rep.all_subregions_present = false; }
  const auto& lm = built.landmarks;
  rep.bilateral_complete = maj_l && maj_r && min_l && min_r && lm.valid &&
                           (lm.bartholin_l_pos[0] > 0.002f) && (lm.bartholin_r_pos[0] < -0.002f);
  rep.landmarks_ordered_ap =
      lm.valid &&
      (lm.mons_pubis_pos[2] > lm.anterior_commissure_pos[2]) &&
      (lm.anterior_commissure_pos[2] > lm.clitoral_glans_pos[2]) &&
      (lm.clitoral_glans_pos[2] > lm.skene_urethral_pos[2]) &&
      (lm.skene_urethral_pos[2] > lm.introitus_emitter_pos[2]) &&
      (lm.introitus_emitter_pos[2] > lm.fourchette_pool_pos[2]) &&
      (lm.fourchette_pool_pos[2] > lm.perineal_drip_ridge_pos[2]);
  rep.clitoris_to_meatus_mm = lm.clitoris_to_meatus_mm;
  rep.glans_width_mm = lm.glans_width_mm;

  std::unordered_map<uint64_t, int> he;
  he.reserve(nt * 3u);
  auto ek = [](uint32_t a, uint32_t b) noexcept -> uint64_t { return (static_cast<uint64_t>(a) << 32u) | b; };
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = built.mesh.indices[t * 3u], i1 = built.mesh.indices[t * 3u + 1u], i2 = built.mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i2 == i0) { ++rep.degenerate_triangles; continue; }
    const V3 p0{built.mesh.positions[i0 * 3u], built.mesh.positions[i0 * 3u + 1u], built.mesh.positions[i0 * 3u + 2u]};
    const V3 p1{built.mesh.positions[i1 * 3u], built.mesh.positions[i1 * 3u + 1u], built.mesh.positions[i1 * 3u + 2u]};
    const V3 p2{built.mesh.positions[i2 * 3u], built.mesh.positions[i2 * 3u + 1u], built.mesh.positions[i2 * 3u + 2u]};
    const float a2 = len3(cross3(p1 - p0, p2 - p0));
    if (!std::isfinite(a2) || a2 < 1e-11f) ++rep.degenerate_triangles;
    ++he[ek(i0, i1)]; ++he[ek(i1, i2)]; ++he[ek(i2, i0)];
  }
  for (const auto& [k, c] : he) {
    if (c != 1) ++rep.non_manifold_edges;
    else if (he.find(ek(static_cast<uint32_t>(k & 0xffffffffu), static_cast<uint32_t>(k >> 32u))) == he.end()) ++rep.boundary_edges;
  }
  rep.watertight_manifold = (rep.boundary_edges == 0u && rep.non_manifold_edges == 0u);

  for (const auto& sp : built.subregions) {
    std::vector<V3> spts(sp.vertex_count);
    for (size_t i = 0u; i < sp.vertex_count; ++i) {
      const size_t vi = static_cast<size_t>(sp.vertex_offset) + i;
      spts[i] = {built.mesh.positions[vi * 3u], built.mesh.positions[vi * 3u + 1u], built.mesh.positions[vi * 3u + 2u]};
    }
    std::vector<uint32_t> stris(sp.index_count);
    for (size_t k = 0u; k < sp.index_count; ++k) stris[k] = built.mesh.indices[sp.index_offset + k] - sp.vertex_offset;
    if (compute_signed_volume6(spts, stris) <= 0.0) ++rep.inverted_subregions;
  }
  rep.outward_normals_valid = (rep.inverted_subregions == 0u && rep.non_finite_normals == 0u);
  rep.valid = rep.edition_enabled && rep.all_subregions_present && rep.bilateral_complete &&
              rep.landmarks_ordered_ap && rep.watertight_manifold && rep.outward_normals_valid &&
              (rep.non_finite_vertices == 0u) && (rep.degenerate_triangles == 0u) &&
              (built.vertex_subregion.size() == nv) && (built.vertex_mucosa_rgb.size() == nv) &&
              (built.vertex_wetness_01.size() == nv);
#else
  (void)built;
#endif
  return rep;
}

FemalePerinealAuditReport audit_female_perineal_anatomy(
    const FemalePerinealOptions& opt, const PerinealPelvicAnchors& anchors) {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  FemalePerinealOptions base_opt = opt;
  base_opt.collapse_to_homologue = false;
  FemalePerinealAuditReport rep = audit_female_perineal_anatomy(build_female_external_perineal_anatomy(base_opt, anchors));
  rep.comparative_suite_ran = true;

  FemalePerinealOptions r_opt = base_opt; r_opt.arousal_01 = 0.0f;
  FemalePerinealOptions a_opt = base_opt; a_opt.arousal_01 = 1.0f;
  const auto rest = build_female_external_perineal_anatomy(r_opt, anchors);
  const auto arou = build_female_external_perineal_anatomy(a_opt, anchors);
  const float gr = std::max(1e-4f, rest.landmarks.glans_width_mm);
  rep.arousal_glans_growth_pct = ((arou.landmarks.glans_width_mm - gr) / gr) * 100.0f;
  rep.arousal_tumescence_valid = (rep.arousal_glans_growth_pct >= 15.0f && rep.arousal_glans_growth_pct <= 35.0f);
  rep.arousal_hood_retraction_valid = (arou.landmarks.glans_exposure_01 > rest.landmarks.glans_exposure_01 + 0.20f);
  auto span_rgb = [](const FemalePerinealBuildResult& r, PerinealSubRegion reg) -> RGB {
    for (const auto& sp : r.subregions) { if (sp.region == reg) return sp.mean_mucosa_rgb; }
    return {0.0f, 0.0f, 0.0f};
  };
  const RGB rgb0 = span_rgb(rest, PerinealSubRegion::ClitoralGlans);
  const RGB rgb1 = span_rgb(arou, PerinealSubRegion::ClitoralGlans);
  rep.arousal_color_shift_valid = ((rgb1[0] / std::max(1e-4f, rgb1[1])) > (rgb0[0] / std::max(1e-4f, rgb0[1])) * 1.5f) &&
                                  (rgb1[1] < rgb0[1] - 0.15f);

  FemalePerinealOptions y22 = base_opt; y22.age_years = 22.0f; y22.arousal_01 = 0.0f;
  y22.phenotype.labia_minora_protrusion_mm = std::max(6.0, y22.phenotype.labia_minora_protrusion_mm);
  FemalePerinealOptions y90 = y22; y90.age_years = 90.0f;
  const auto b22 = build_female_external_perineal_anatomy(y22, anchors);
  const auto b90 = build_female_external_perineal_anatomy(y90, anchors);
  const float maj22 = std::max(1e-4f, b22.landmarks.labia_majora_volume_proxy_cm3);
  const float min22 = std::max(1e-4f, b22.landmarks.labia_minora_left_protrusion_mm);
  rep.age_majora_involution_pct = ((maj22 - b90.landmarks.labia_majora_volume_proxy_cm3) / maj22) * 100.0f;
  rep.age_minora_involution_pct = ((min22 - b90.landmarks.labia_minora_left_protrusion_mm) / min22) * 100.0f;
  rep.age_involution_valid = (b90.landmarks.mons_thickness_mm < b22.landmarks.mons_thickness_mm * 0.70f) &&
                             (rep.age_majora_involution_pct > 25.0f) && (rep.age_minora_involution_pct > 25.0f) &&
                             (b90.total_vertices == b22.total_vertices) && (b90.total_triangles == b22.total_triangles);
  rep.valid = rep.valid && rep.arousal_tumescence_valid && rep.arousal_hood_retraction_valid &&
              rep.arousal_color_shift_valid && rep.age_involution_valid;
  return rep;
#else
  (void)opt; (void)anchors;
  return FemalePerinealAuditReport{};
#endif
}

}  // namespace bs::anatomy
