// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/reproductive_submm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

#if BS_EDITION_FULL
namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& v) { return std::sqrt(std::max(0.0f, dot3(v, v))); }
inline V3 norm3(const V3& v) {
  const float l = len3(v);
  return (l > 1e-8f) ? V3{v.x / l, v.y / l, v.z / l} : V3{0.0f, 1.0f, 0.0f};
}
inline V3 lerp3(const V3& a, const V3& b, float t) { return a + (b - a) * t; }
inline float smoothstep01(float t) {
  const float c = std::clamp(t, 0.0f, 1.0f);
  return c * c * (3.0f - 2.0f * c);
}

void append_submesh(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& pts,
    const std::vector<uint32_t>& tris,
    const std::vector<uint8_t>& mat_v,
    const std::vector<uint8_t>& ao_v,
    uint8_t j_pelv) {
  const size_t nv = pts.size();
  if (nv < 3u || tris.size() < 3u) return;
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
    const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
    nrm[a] = nrm[a] + cr;
    nrm[b] = nrm[b] + cr;
    nrm[c] = nrm[c] + cr;
  }
  mesh.positions.reserve(mesh.positions.size() + nv * 3u);
  mesh.normals.reserve(mesh.normals.size() + nv * 3u);
  mesh.vertex_ao.reserve(mesh.vertex_ao.size() + nv);
  mesh.vertex_material.reserve(mesh.vertex_material.size() + nv);
  mesh.vertex_joint_id.reserve(mesh.vertex_joint_id.size() + nv);
  mesh.vertex_joint_id_b.reserve(mesh.vertex_joint_id_b.size() + nv);
  mesh.vertex_joint_w_a.reserve(mesh.vertex_joint_w_a.size() + nv);
  for (size_t i = 0; i < nv; ++i) {
    const V3 n = norm3(nrm[i]);
    mesh.positions.push_back(pts[i].x);
    mesh.positions.push_back(pts[i].y);
    mesh.positions.push_back(pts[i].z);
    mesh.normals.push_back(n.x);
    mesh.normals.push_back(n.y);
    mesh.normals.push_back(n.z);
    mesh.vertex_ao.push_back((i < ao_v.size()) ? ao_v[i] : static_cast<uint8_t>(224u));
    mesh.vertex_material.push_back((i < mat_v.size()) ? mat_v[i] : static_cast<uint8_t>(mesh.material));
    mesh.vertex_joint_id.push_back(j_pelv);
    mesh.vertex_joint_id_b.push_back(j_pelv);
    mesh.vertex_joint_w_a.push_back(1.0f);
  }
  mesh.indices.reserve(mesh.indices.size() + tris.size());
  for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
    const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
    mesh.indices.push_back(base + a);
    mesh.indices.push_back(base + b);
    mesh.indices.push_back(base + c);
  }
}

/// Resamples a control polyline with C1-smooth Catmull-Rom spline interpolation (zero sharp corners!).
std::vector<V3> resample_catmull_rom(const std::vector<V3>& ctrl, int out_n) {
  if (ctrl.size() < 2u || out_n < 2) return ctrl;
  std::vector<V3> out;
  out.reserve(static_cast<size_t>(out_n));
  const int nseg = static_cast<int>(ctrl.size()) - 1;
  for (int i = 0; i < out_n; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(out_n - 1) * static_cast<float>(nseg);
    const int s = std::min(nseg - 1, static_cast<int>(std::floor(u)));
    const float t = u - static_cast<float>(s);
    const V3 p0 = ctrl[static_cast<size_t>(std::max(0, s - 1))];
    const V3 p1 = ctrl[static_cast<size_t>(s)];
    const V3 p2 = ctrl[static_cast<size_t>(std::min(nseg, s + 1))];
    const V3 p3 = ctrl[static_cast<size_t>(std::min(nseg, s + 2))];
    const float t2 = t * t, t3 = t2 * t;
    const V3 pt{
        0.5f * ((2.0f * p1.x) + (-p0.x + p2.x) * t + (2.0f * p0.x - 5.0f * p1.x + 4.0f * p2.x - p3.x) * t2 + (-p0.x + 3.0f * p1.x - 3.0f * p2.x + p3.x) * t3),
        0.5f * ((2.0f * p1.y) + (-p0.y + p2.y) * t + (2.0f * p0.y - 5.0f * p1.y + 4.0f * p2.y - p3.y) * t2 + (-p0.y + 3.0f * p1.y - 3.0f * p2.y + p3.y) * t3),
        0.5f * ((2.0f * p1.z) + (-p0.z + p2.z) * t + (2.0f * p0.z - 5.0f * p1.z + 4.0f * p2.z - p3.z) * t2 + (-p0.z + 3.0f * p1.z - 3.0f * p2.z + p3.z) * t3),
    };
    out.push_back(pt);
  }
  return out;
}

/// Appends a parallel-transport right-handed elliptical variable-radius tube with watertight end caps.
void append_smooth_tube(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& path,
    const std::vector<float>& rx,
    const std::vector<float>& ry,
    int segs,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv,
    bool clip_x_neg = false,
    float clip_x_plane = 0.0f) {
  const int nr = static_cast<int>(path.size());
  if (nr < 2 || segs < 5 || rx.size() != path.size() || ry.size() != path.size()) return;
  std::vector<V3> pts;
  std::vector<uint8_t> ao_v;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(nr * segs) + 2u);
  ao_v.reserve(static_cast<size_t>(nr * segs) + 2u);

  V3 prev_u{1.0f, 0.0f, 0.0f};
  for (int i = 0; i < nr; ++i) {
    const V3 tang = (i == 0) ? norm3(path[1] - path[0])
                             : ((i + 1 == nr) ? norm3(path[nr - 1] - path[nr - 2])
                                              : norm3(path[i + 1] - path[i - 1]));
    V3 u_ax = prev_u - tang * dot3(prev_u, tang);
    if (len3(u_ax) < 0.15f) {
      const V3 fallback = (std::fabs(tang.z) < 0.85f) ? V3{0.0f, 0.0f, 1.0f} : V3{0.0f, 1.0f, 0.0f};
      u_ax = cross3(fallback, tang);
    }
    u_ax = norm3(u_ax);
    prev_u = u_ax;
    const V3 v_ax = norm3(cross3(tang, u_ax));
    const float rxi = rx[static_cast<size_t>(i)];
    const float ryi = ry[static_cast<size_t>(i)];
    for (int s = 0; s < segs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      pts.push_back(path[static_cast<size_t>(i)] + u_ax * (rxi * std::cos(a)) + v_ax * (ryi * std::sin(a)));
      ao_v.push_back(ao_val);
    }
  }
  const V3 t_start = norm3(path[1] - path[0]);
  const V3 t_end   = norm3(path[nr - 1] - path[nr - 2]);
  const float r0_cap = 0.275f * (rx.front() + ry.front());
  const float r1_cap = 0.275f * (rx.back()  + ry.back());
  const uint32_t c0 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.front() - t_start * r0_cap); ao_v.push_back(ao_val);
  const uint32_t c1 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.back()  + t_end   * r1_cap); ao_v.push_back(ao_val);

  auto keep = [&](uint32_t a, uint32_t b, uint32_t c) -> bool {
    if (!clip_x_neg) return true;
    return ((pts[a].x + pts[b].x + pts[c].x) / 3.0f) >= clip_x_plane;
  };
  for (int i = 0; i + 1 < nr; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * segs);
    const uint32_t rB = static_cast<uint32_t>((i + 1) * segs);
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      if (keep(rA + static_cast<uint32_t>(s), rA + sn, rB + sn)) {
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
      }
      if (keep(rA + static_cast<uint32_t>(s), rB + sn, rB + static_cast<uint32_t>(s))) {
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
      }
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((nr - 1) * segs);
  for (int s = 0; s < segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
    if (keep(c0, sn, static_cast<uint32_t>(s))) {
      tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
    }
    if (keep(c1, last_r + static_cast<uint32_t>(s), last_r + sn)) {
      tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
    }
  }
  const size_t nv = pts.size();
  append_submesh(mesh, pts, tris, std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)), ao_v, j_pelv);
}

void append_round_tube(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& path,
    const std::vector<float>& r,
    int segs,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv,
    bool clip_x_neg = false,
    float clip_x_plane = 0.0f) {
  append_smooth_tube(mesh, path, r, r, segs, mat, ao_val, j_pelv, clip_x_neg, clip_x_plane);
}

/// Appends a smooth right-handed UV ellipsoid (guaranteed outward normals even if basis is reflected).
void append_ellipsoid(
    ProceduralBoneMesh& mesh,
    const V3& ctr,
    V3 ex,
    V3 ey,
    V3 ez,
    int lat,
    int lon,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv) {
  if (dot3(cross3(ex, ey), ez) < 0.0f) ez = ez * -1.0f;
  std::vector<V3> pts;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>((lat + 1) * lon));
  for (int ir = 0; ir <= lat; ++ir) {
    const float phi = -0.5f * kPi + kPi * (static_cast<float>(ir) / static_cast<float>(lat));
    const float cp = std::cos(phi), sp = std::sin(phi);
    for (int is = 0; is < lon; ++is) {
      const float th = (2.0f * kPi * static_cast<float>(is)) / static_cast<float>(lon);
      pts.push_back(ctr + ex * (cp * std::cos(th)) + ey * (cp * std::sin(th)) + ez * sp);
    }
  }
  for (int ir = 0; ir < lat; ++ir) {
    const uint32_t rA = static_cast<uint32_t>(ir * lon);
    const uint32_t rB = static_cast<uint32_t>((ir + 1) * lon);
    for (int is = 0; is < lon; ++is) {
      const uint32_t sn = static_cast<uint32_t>((is + 1) % lon);
      tris.push_back(rA + static_cast<uint32_t>(is)); tris.push_back(rA + sn); tris.push_back(rB + sn);
      tris.push_back(rA + static_cast<uint32_t>(is)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(is));
    }
  }
  const size_t nv = pts.size();
  append_submesh(mesh, pts, tris,
                 std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)),
                 std::vector<uint8_t>(nv, ao_val), j_pelv);
}

/// Appends a watertight bilaminar organic peritoneal sheet with gently rounded perimeter edges.
void append_bilaminar_peritoneal_sheet(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& grid,
    int nu,
    int nv,
    float thickness_m,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv) {
  if (nu < 2 || nv < 2 || grid.size() != static_cast<size_t>(nu * nv)) return;
  const size_t n = static_cast<size_t>(nu * nv);
  std::vector<V3> nrm(n, V3{0.0f, 0.0f, 1.0f});
  auto at = [&](int iu, int iv) -> const V3& { return grid[static_cast<size_t>(iu * nv + iv)]; };
  for (int iu = 0; iu < nu; ++iu) {
    for (int iv = 0; iv < nv; ++iv) {
      const V3 du = at(std::min(nu - 1, iu + 1), iv) - at(std::max(0, iu - 1), iv);
      const V3 dv = at(iu, std::min(nv - 1, iv + 1)) - at(iu, std::max(0, iv - 1));
      const V3 c = cross3(du, dv);
      nrm[static_cast<size_t>(iu * nv + iv)] = (len3(c) > 1e-7f) ? norm3(c) : V3{0.0f, 0.0f, 1.0f};
    }
  }
  const float ht = 0.5f * thickness_m;
  std::vector<V3> pts(n * 2u);
  std::vector<uint8_t> ao(n * 2u, ao_val);
  for (int iu = 0; iu < nu; ++iu) {
    for (int iv = 0; iv < nv; ++iv) {
      const size_t idx = static_cast<size_t>(iu * nv + iv);
      pts[idx] = grid[idx] + nrm[idx] * ht;
      pts[n + idx] = grid[idx] - nrm[idx] * ht;
      const float tu = static_cast<float>(iu) / static_cast<float>(nu - 1);
      const float tv = static_cast<float>(iv) / static_cast<float>(nv - 1);
      const float shade = 0.88f + 0.12f * std::sin(kPi * tu) * std::sin(kPi * tv);
      const uint8_t av = static_cast<uint8_t>(std::clamp(static_cast<float>(ao_val) * shade, 165.0f, 248.0f));
      ao[idx] = av;
      ao[n + idx] = static_cast<uint8_t>(static_cast<float>(av) * 0.94f);
    }
  }
  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((nu - 1) * (nv - 1) * 12 + (nu + nv) * 12));
  const uint32_t off = static_cast<uint32_t>(n);
  for (int iu = 0; iu + 1 < nu; ++iu) {
    for (int iv = 0; iv + 1 < nv; ++iv) {
      const uint32_t a = static_cast<uint32_t>(iu * nv + iv);
      const uint32_t b = static_cast<uint32_t>((iu + 1) * nv + iv);
      const uint32_t c = static_cast<uint32_t>((iu + 1) * nv + (iv + 1));
      const uint32_t d = static_cast<uint32_t>(iu * nv + (iv + 1));
      tris.push_back(a); tris.push_back(b); tris.push_back(c);
      tris.push_back(a); tris.push_back(c); tris.push_back(d);
      tris.push_back(off + a); tris.push_back(off + c); tris.push_back(off + b);
      tris.push_back(off + a); tris.push_back(off + d); tris.push_back(off + c);
    }
  }
  auto stitch = [&](uint32_t p0, uint32_t p1) {
    tris.push_back(p0); tris.push_back(off + p1); tris.push_back(p1);
    tris.push_back(p0); tris.push_back(off + p0); tris.push_back(off + p1);
  };
  for (int iv = 0; iv + 1 < nv; ++iv) {
    stitch(static_cast<uint32_t>(iv + 1), static_cast<uint32_t>(iv));
    stitch(static_cast<uint32_t>((nu - 1) * nv + iv), static_cast<uint32_t>((nu - 1) * nv + iv + 1));
  }
  for (int iu = 0; iu + 1 < nu; ++iu) {
    stitch(static_cast<uint32_t>(iu * nv), static_cast<uint32_t>((iu + 1) * nv));
    stitch(static_cast<uint32_t>((iu + 1) * nv + (nv - 1)), static_cast<uint32_t>(iu * nv + (nv - 1)));
  }
  const size_t tot = pts.size();
  append_submesh(mesh, pts, tris, std::vector<uint8_t>(tot, static_cast<uint8_t>(mat)), ao, j_pelv);
}

/// Appends a sub-millimeter Follicular Adult Ovary (36x48) with 14 developing antral follicle domes,
/// cycle-day dominant Graafian follicle w/ translucent Stigma OR scalloped golden Corpus Luteum,
/// White Line of Farre-Waldeyer, Corpora Albicantia scars, & optional hemisected ovarian histology cutaway!
void append_follicular_ovary(
    ProceduralBoneMesh& mesh,
    const V3& ctr,
    V3 ex,
    V3 ey,
    V3 ez,
    float cycle_day,
    float age_u,
    float sgn,
    bool hemisect_cutaway,
    uint8_t j_pelv) {
  if (dot3(cross3(ex, ey), ez) < 0.0f) ez = ez * -1.0f;
  constexpr int kLat = 44;
  constexpr int kLonFull = 56;
  const int kLonUse = hemisect_cutaway ? (kLonFull / 2 + 1) : kLonFull;

  // 14 deterministic developing antral follicles (smooth cortical domes — ZERO flat-triangle vMat sawtooth!)
  struct FolSpot { float dx, dy, dz, ang_w, amp; };
  const std::array<FolSpot, 14> spots = {{
      { 0.56f,  0.60f,  0.57f, 0.31f, 0.12f}, {-0.44f,  0.56f,  0.70f, 0.28f, 0.11f},
      { 0.22f, -0.70f,  0.68f, 0.27f, 0.10f}, {-0.68f, -0.24f,  0.69f, 0.29f, 0.11f},
      { 0.45f, -0.35f, -0.82f, 0.28f, 0.10f}, {-0.36f,  0.74f, -0.56f, 0.30f, 0.11f},
      { 0.78f,  0.18f, -0.60f, 0.26f, 0.09f}, {-0.55f, -0.68f, -0.48f, 0.29f, 0.10f},
      { 0.10f,  0.86f,  0.50f, 0.25f, 0.09f}, { 0.85f, -0.30f,  0.43f, 0.24f, 0.08f},
      {-0.82f,  0.32f,  0.47f, 0.26f, 0.10f}, { 0.05f, -0.45f, -0.89f, 0.25f, 0.09f},
      {-0.18f,  0.22f,  0.96f, 0.27f, 0.11f}, { 0.34f,  0.12f, -0.93f, 0.24f, 0.08f},
  }};
  const float repro_active = std::clamp(1.0f - age_u * 1.45f, 0.0f, 1.0f);
  const bool is_luteal = (cycle_day >= 16.0f && cycle_day <= 26.5f) && (repro_active > 0.25f);
  const bool is_dom_foll = (cycle_day >= 8.5f && cycle_day < 16.0f) && (repro_active > 0.25f);
  const V3 dom_dir = norm3(V3{0.34f * sgn, 0.48f, 0.81f});

  std::vector<V3> pts;
  std::vector<uint8_t> mats;
  std::vector<uint8_t> ao;
  pts.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
  mats.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
  ao.reserve(static_cast<size_t>((kLat + 1) * kLonUse));

  for (int ir = 0; ir <= kLat; ++ir) {
    const float v = static_cast<float>(ir) / static_cast<float>(kLat);
    const float phi = -0.5f * kPi + kPi * v;
    const float cp = std::cos(phi), sp = std::sin(phi);
    for (int is = 0; is < kLonUse; ++is) {
      const float th = hemisect_cutaway
          ? (kPi * static_cast<float>(is) / static_cast<float>(kLonUse - 1))
          : (2.0f * kPi * static_cast<float>(is) / static_cast<float>(kLonFull));
      const float ux = cp * std::cos(th), uy = cp * std::sin(th), uz = sp;
      const V3 udir{ux, uy, uz};

      float r_mul = 1.0f + 0.022f * std::sin(ux * 8.0f + uy * 5.5f) * std::cos(uz * 6.5f);
      const float hilum_d = std::max(0.0f, -uy * 0.68f - uz * 0.73f);
      r_mul -= 0.13f * std::pow(hilum_d, 3.0f);
      const float farre_line = std::exp(-std::pow((hilum_d - 0.56f) / 0.08f, 2.0f));
      r_mul += 0.028f * farre_line;

      float foll_h = 0.0f;
      for (const auto& sp_i : spots) {
        const float ang_d = std::acos(std::clamp(ux * sp_i.dx + uy * sp_i.dy + uz * sp_i.dz, -1.0f, 1.0f));
        if (ang_d < sp_i.ang_w) {
          const float q = 1.0f - (ang_d / sp_i.ang_w);
          foll_h += sp_i.amp * smoothstep01(q) * repro_active;
        }
      }
      r_mul += foll_h;

      const float dom_ang = std::acos(std::clamp(dot3(udir, dom_dir), -1.0f, 1.0f));
      // Keep intact exterior shell cleanly in ReproductiveGonad (`173`) to eliminate flat-triangle vMat sawtooth!
      const BoneMaterialKind vmat = BoneMaterialKind::ReproductiveGonad;
      if (is_dom_foll && dom_ang < 0.54f) {
        const float q = 1.0f - dom_ang / 0.54f;
        const float stigma = (dom_ang < 0.16f) ? (0.05f * smoothstep01(1.0f - dom_ang / 0.16f)) : 0.0f;
        r_mul += (0.24f * smoothstep01(q) + stigma) * repro_active;
      } else if (is_luteal && dom_ang < 0.56f) {
        const float q = 1.0f - dom_ang / 0.56f;
        const float scallop = 0.86f + 0.14f * std::cos(th * 11.0f + phi * 7.0f);
        const float crater = (dom_ang < 0.14f) ? (-0.08f * smoothstep01(1.0f - dom_ang / 0.14f)) : 0.0f;
        r_mul += (0.20f * smoothstep01(q) * scallop + crater) * repro_active;
      }
      if (age_u > 0.18f) {
        const float scar = std::sin(ux * 14.0f + uz * 9.5f) * std::sin(uy * 12.0f - ux * 8.0f);
        r_mul -= 0.085f * age_u * std::max(0.0f, scar);
      }

      pts.push_back(ctr + (ex * ux + ey * uy + ez * uz) * r_mul);
      mats.push_back(static_cast<uint8_t>(vmat));
      const float ao_f = std::clamp(218.0f + (r_mul - 1.0f) * 145.0f - hilum_d * 38.0f, 152.0f, 248.0f);
      ao.push_back(static_cast<uint8_t>(ao_f));
    }
  }

  std::vector<uint32_t> tris;
  const int segs = hemisect_cutaway ? (kLonUse - 1) : kLonFull;
  tris.reserve(static_cast<size_t>(kLat * segs * 6));
  for (int ir = 0; ir < kLat; ++ir) {
    const uint32_t rA = static_cast<uint32_t>(ir * kLonUse);
    const uint32_t rB = static_cast<uint32_t>((ir + 1) * kLonUse);
    for (int is = 0; is < segs; ++is) {
      const uint32_t s0 = static_cast<uint32_t>(is);
      const uint32_t s1 = static_cast<uint32_t>(hemisect_cutaway ? (is + 1) : ((is + 1) % kLonFull));
      tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
      tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
    }
  }
  append_submesh(mesh, pts, tris, mats, ao, j_pelv);

  // Hemisected Ovarian Histological Cut Face: Tunica Albuginea rim -> Cortical Stroma -> Vascular Medulla + Follicles!
  if (hemisect_cutaway) {
    constexpr int kRCols = 6;
    std::vector<V3> cp;
    std::vector<uint8_t> cm, ca;
    std::vector<uint32_t> ct;
    cp.reserve(static_cast<size_t>((kLat + 1) * kRCols));
    cm.reserve(static_cast<size_t>((kLat + 1) * kRCols));
    ca.reserve(static_cast<size_t>((kLat + 1) * kRCols));
    const float fr[kRCols] = {0.0f, 0.09f, 0.34f, 0.66f, 0.91f, 1.0f};
    const uint8_t m_tun = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad);
    const uint8_t m_cor = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGlandularStroma);
    const uint8_t m_med = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
    const uint8_t mr[kRCols] = {m_tun, m_tun, m_cor, m_med, m_cor, m_tun};
    const uint8_t ar[kRCols] = {242u, 232u, 214u, 190u, 214u, 242u};
    for (int ir = 0; ir <= kLat; ++ir) {
      const V3 p0 = pts[static_cast<size_t>(ir * kLonUse)];
      const V3 p1 = pts[static_cast<size_t>(ir * kLonUse + (kLonUse - 1))];
      for (int c = 0; c < kRCols; ++c) {
        cp.push_back(lerp3(p0, p1, fr[c]));
        cm.push_back(mr[c]);
        ca.push_back(ar[c]);
      }
    }
    for (int ir = 0; ir < kLat; ++ir) {
      for (int c = 0; c < kRCols - 1; ++c) {
        const uint32_t a = static_cast<uint32_t>(ir * kRCols + c);
        const uint32_t b = a + 1u;
        const uint32_t d = static_cast<uint32_t>((ir + 1) * kRCols + c);
        const uint32_t e = d + 1u;
        ct.push_back(a); ct.push_back(d); ct.push_back(e);
        ct.push_back(a); ct.push_back(e); ct.push_back(b);
      }
    }
    append_submesh(mesh, cp, ct, cm, ca, j_pelv);

    // 5 recessed glassy-translucent Antral & Graafian Follicle cavities + Scalloped Festooned Corpus Luteum!
    const V3 cut_out = norm3(ey) * -1.0f;
    const V3 u_ax = norm3(ex), v_ax = norm3(ez);
    struct CutFol { float fx, fz, rad; };
    const std::array<CutFol, 5> cfols = {{
        { 0.44f,  0.26f, 0.28f},  // Dominant Graafian follicle antrum!
        {-0.46f,  0.28f, 0.18f},
        { 0.08f,  0.50f, 0.15f},
        { 0.36f, -0.34f, 0.14f},
        {-0.52f, -0.10f, 0.13f},
    }};
    for (const auto& cf : cfols) {
      const V3 fc = ctr + ex * cf.fx + ez * cf.fz + cut_out * 0.00008f;
      const float r_base = len3(ez) * cf.rad;
      // Thin pearly theca interna rim + smooth glassy-translucent liquor folliculi pool!
      append_ellipsoid(mesh, fc, u_ax * (r_base * 1.12f), cut_out * (r_base * 0.10f), v_ax * (r_base * 1.12f),
                       10, 16, BoneMaterialKind::ReproductiveGonad, 232u, j_pelv);
      append_ellipsoid(mesh, fc + cut_out * 0.00010f, u_ax * (r_base * 0.92f), cut_out * (r_base * 0.12f), v_ax * (r_base * 0.92f),
                       10, 16, BoneMaterialKind::ReproductiveFollicleFluid, 240u, j_pelv);
    }
    // Authentic Flush Low-Relief Organically Crenulated Corpus Luteum + Dark Fibrin Core + Pearly Corpus Albicans!
    {
      const V3 cl_c = ctr + ex * -0.18f + ez * -0.36f;
      const float cl_r = len3(ez) * 0.22f;
      constexpr int kClN = 48;
      std::vector<V3> cl_pts;
      std::vector<uint8_t> cl_mats, cl_ao;
      std::vector<uint32_t> cl_tris;
      const uint8_t m_lut = static_cast<uint8_t>(BoneMaterialKind::AdrenalGland);
      const uint8_t m_fib = static_cast<uint8_t>(BoneMaterialKind::ReproductiveJunctionalZone);
      // 0 = center of fibrin core; 1..kClN = inner festooned rim; (1+kClN)..(2*kClN) = outer festooned lutein wall!
      cl_pts.push_back(cl_c + cut_out * 0.00010f); cl_mats.push_back(m_fib); cl_ao.push_back(132u);
      for (int k = 0; k < kClN; ++k) {
        const float a = (2.0f * kPi * static_cast<float>(k)) / static_cast<float>(kClN);
        const float wave_in = 0.54f + 0.06f * std::sin(a * 6.0f + 0.4f) + 0.03f * std::cos(a * 9.0f);
        cl_pts.push_back(cl_c + (u_ax * std::cos(a) + v_ax * std::sin(a)) * (cl_r * wave_in) + cut_out * 0.00014f);
        cl_mats.push_back(m_fib); cl_ao.push_back(156u);
      }
      for (int k = 0; k < kClN; ++k) {
        const float a = (2.0f * kPi * static_cast<float>(k)) / static_cast<float>(kClN);
        const float wave_out = 1.00f + 0.09f * std::sin(a * 6.0f) + 0.05f * std::cos(a * 9.0f + 1.1f);
        cl_pts.push_back(cl_c + (u_ax * std::cos(a) + v_ax * std::sin(a)) * (cl_r * wave_out) + cut_out * 0.00010f);
        cl_mats.push_back(m_lut); cl_ao.push_back(228u);
      }
      // Note: cross(u_ax, v_ax) = cross(ex, ez) = -ey = +cut_out -> CCW (0, i0, i1) faces +cut_out (provoking=i1 -> m_fib),
      // and BOTH (i0, o0, o1) & (i1, i0, o1) face +cut_out with provoking vertex = o1 -> 100% solid golden m_lut!
      for (int k = 0; k < kClN; ++k) {
        const uint32_t i0 = static_cast<uint32_t>(1 + k);
        const uint32_t i1 = static_cast<uint32_t>(1 + ((k + 1) % kClN));
        const uint32_t o0 = static_cast<uint32_t>(1 + kClN + k);
        const uint32_t o1 = static_cast<uint32_t>(1 + kClN + ((k + 1) % kClN));
        cl_tris.push_back(0u); cl_tris.push_back(i0); cl_tris.push_back(i1);
        cl_tris.push_back(i0); cl_tris.push_back(o0); cl_tris.push_back(o1);
        cl_tris.push_back(i1); cl_tris.push_back(i0); cl_tris.push_back(o1);
      }
      append_submesh(mesh, cl_pts, cl_tris, cl_mats, cl_ao, j_pelv);

      // Subtle pearly white Corpus Albicans scar tucked in lower cortical stroma
      const V3 ca_c = ctr + ex * 0.14f + ez * -0.52f + cut_out * 0.00009f;
      const float ca_r = len3(ez) * 0.11f;
      append_ellipsoid(mesh, ca_c, u_ax * (ca_r * 1.15f), cut_out * (ca_r * 0.09f), v_ax * (ca_r * 0.85f),
                       8, 12, BoneMaterialKind::ReproductiveGonad, 236u, j_pelv);
    }
  }
}

/// Appends ONE SINGLE NON-SELF-INTERSECTING C2-SMOOTH MULTILOBULAR Seminal Vesicle (`72x48`,
/// Kim et al. 3D morphometry: ~37 x 14 x 8.5 mm, plump rounded saccular lobules separated by
/// gentle C2 concave valleys — ZERO colliding dual meshes, ZERO sharp pinch creases, ZERO poking arteries!).
void append_coiled_seminal_vesicle(
    ProceduralBoneMesh& mesh,
    const V3& sv_base,
    const V3& sv_tip,
    float sgn,
    float h_scale,
    bool show_honeycomb_cut,
    uint8_t j_pelv) {
  const float asym = (sgn < 0.0f) ? 1.035f : 0.985f;
  const V3 axis = norm3(sv_tip - sv_base);
  const float total_len = len3(sv_tip - sv_base) * asym;
  const V3 v_end = sv_base + axis * total_len;
  const V3 u_lat = norm3(cross3(axis, V3{0.0f, 0.0f, 1.0f}));
  const V3 v_ap = norm3(cross3(axis, u_lat));

  constexpr int kSvR = 72;
  constexpr int kSvS = 48;
  std::vector<V3> sp_c(kSvR);
  std::vector<float> max_ry(kSvR);
  for (int i = 0; i < kSvR; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kSvR - 1);
    const V3 arch = V3{sgn * 0.0022f, 0.0025f, -0.0018f} * (std::sin(kPi * t) * h_scale);
    const float sbend = 0.0012f * std::sin(kPi * 2.0f * t) * h_scale;
    sp_c[static_cast<size_t>(i)] = lerp3(sv_base, v_end, t) + arch + u_lat * sbend;
  }
  {
    std::vector<V3> pts;
    std::vector<uint8_t> ao_v;
    std::vector<uint32_t> tris;
    pts.reserve(static_cast<size_t>(kSvR * kSvS) + 2u);
    ao_v.reserve(static_cast<size_t>(kSvR * kSvS) + 2u);
    for (int i = 0; i < kSvR; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(kSvR - 1);
      const V3 tang = (i == 0) ? norm3(sp_c[1] - sp_c[0])
                               : ((i + 1 == kSvR) ? norm3(sp_c[kSvR - 1] - sp_c[kSvR - 2])
                                                  : norm3(sp_c[i + 1] - sp_c[i - 1]));
      const V3 loc_u = norm3(u_lat - tang * dot3(u_lat, tang));
      const V3 loc_v = norm3(cross3(tang, loc_u));
      const float neck = smoothstep01((t - 0.03f) / 0.18f);
      const float dome = (t > 0.78f) ? std::sqrt(std::max(0.02f, 1.0f - std::pow(std::max(0.0f, (t - 0.78f) / 0.22f), 2.0f))) : 1.0f;
      const float base_rx = (0.0019f + 0.0052f * std::pow(neck, 0.78f)) * dome * asym * h_scale;
      const float base_ry = (0.0018f + 0.0031f * std::pow(neck, 0.82f)) * dome * asym * h_scale;
      const float gyri_env = neck * smoothstep01((0.90f - t) / 0.22f);
      // Track exact posterior surface radius (a = +pi/2 -> ca=0, sa=+1) so vesiculodeferential artery hugs flush!
      const float w1_p = std::sin(t * kPi * 7.0f);
      const float w2_p = std::cos(t * kPi * 4.5f - kPi + 0.45f);
      const float w3_p = std::sin(t * kPi * 9.0f + kPi - 0.5f);
      const float lobe_p = 0.56f * w1_p + 0.32f * w2_p + 0.12f * w3_p;
      max_ry[static_cast<size_t>(i)] = base_ry * (1.0f + 0.145f * lobe_p * gyri_env);
      for (int s = 0; s < kSvS; ++s) {
        const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSvS);
        const float ca = std::cos(a), sa = std::sin(a);
        // Authentic Kim et al. (2009) C2-smooth non-folding saccular Seminal Vesicle lobules (ZERO pinched lip folds!)
        const float w1 = std::sin(t * kPi * 7.0f + 0.70f * ca);
        const float w2 = std::cos(t * kPi * 4.5f - 2.0f * a + 0.45f);
        const float w3 = std::sin(t * kPi * 9.0f + 2.0f * a - 0.5f);
        const float lobe = 0.56f * w1 + 0.32f * w2 + 0.12f * w3;
        const float div_bulge = 0.032f * (ca * ca) * std::sin(t * kPi * 6.0f) * smoothstep01((0.84f - t) / 0.20f);
        const float mul = 1.0f + (0.145f * lobe + div_bulge) * gyri_env;
        pts.push_back(sp_c[static_cast<size_t>(i)] + loc_u * (base_rx * mul * ca) + loc_v * (base_ry * mul * sa));
        const float sulc_ao = std::clamp(208.0f + 32.0f * lobe * gyri_env, 170.0f, 244.0f);
        ao_v.push_back(static_cast<uint8_t>(sulc_ao));
      }
    }
    const uint32_t c0 = static_cast<uint32_t>(pts.size());
    pts.push_back(sp_c.front()); ao_v.push_back(205u);
    const uint32_t c1 = static_cast<uint32_t>(pts.size());
    pts.push_back(sp_c.back());  ao_v.push_back(234u);
    for (int i = 0; i + 1 < kSvR; ++i) {
      const uint32_t rA = static_cast<uint32_t>(i * kSvS);
      const uint32_t rB = static_cast<uint32_t>((i + 1) * kSvS);
      for (int s = 0; s < kSvS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kSvS);
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
      }
    }
    const uint32_t last_r = static_cast<uint32_t>((kSvR - 1) * kSvS);
    for (int s = 0; s < kSvS; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kSvS);
      tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
      tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
    }
    const size_t nv = pts.size();
    append_submesh(mesh, pts, tris,
                   std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad)), ao_v, j_pelv);
  }

  // Delicate subcapsular vesiculodeferential arterial branch hugging exact posterior SV contour (`+v_ap`, ZERO floating ends!)
  {
    std::vector<V3> art_p(28);
    std::vector<float> art_r(28);
    for (int k = 0; k < 28; ++k) {
      const float fk = static_cast<float>(k) / 27.0f;
      const float t = 0.06f + fk * 0.78f;
      const int idx = std::clamp(static_cast<int>(t * static_cast<float>(kSvR - 1)), 0, kSvR - 1);
      const float end_tuck = std::sin(kPi * fk);
      const float tap = std::sqrt(std::max(0.14f, end_tuck));
      art_p[static_cast<size_t>(k)] = sp_c[static_cast<size_t>(idx)] +
                                      u_lat * (sgn * 0.0010f * std::sin(t * kPi * 3.5f) * end_tuck * h_scale) +
                                      v_ap * (max_ry[static_cast<size_t>(idx)] + (0.00032f * end_tuck - 0.00018f * (1.0f - end_tuck)) * h_scale);
      art_r[static_cast<size_t>(k)] = 0.00036f * tap * h_scale;
    }
    append_round_tube(mesh, art_p, art_r, 6, BoneMaterialKind::SystemicArtery, 224u, j_pelv);
  }
  (void)show_honeycomb_cut;
}

/// Appends a sub-millimeter Adult Testis (44x27x24 mm), 3-Region Comma-Shaped Epididymis (Caput/Corpus/Cauda
/// + Coni Vasculosi + Appendix Testis), 8-Vein Braided Pampiniform Venous Plexus, Testicular Artery,
/// and (when `hemisect_cutaway` is true) a surgical Testicular Cutaway revealing Tunica Albuginea,
/// Mediastinum Testis, Rete Testis, 14 Fibrous Septula, Convoluted Seminiferous Lobules & Ductuli Efferentes!
/// Returns exact Cauda Epididymidis distal exit point so Vas Deferens joins with 0.00 mm seam!
struct CaudaExit {
  V3 pos;
  V3 tang;
};

CaudaExit append_testis_epididymis_cord(
    ProceduralBoneMesh& mesh,
    const V3& testis_ctr,
    const V3& inguinal_ring,
    float sgn,
    float h_scale,
    bool hemisect_cutaway,
    uint8_t j_pelv) {
  // Anatomical ovoid dimensions: ~44 mm long (oblique superior-anterior tilt ~19 deg), 24 mm wide, 27 mm AP!
  // Right-handed anatomical basis:
  //   t_up  ~ (+Y tilted +Z)  (superior-anterior long axis)
  //   t_lat ~ (+X)            (transverse lateral axis; +sgn*t_lat = strictly lateral!)
  //   t_ant ~ (+Z)            (strictly anterior! -t_ant = posterior Epididymis & Mediastinum!)
  // Check: cross(t_ant, t_lat) = +t_up -> strictly right-handed!
  const V3 t_up  = norm3(V3{sgn * 0.08f, 0.94f, 0.33f});
  const V3 t_lat = norm3(cross3(t_up, V3{0.0f, 0.0f, 1.0f}));
  const V3 t_ant = norm3(cross3(t_lat, t_up));
  V3 ex = t_ant * (0.0132f * h_scale);
  V3 ey = t_lat * (0.0118f * h_scale);
  V3 ez = t_up  * (0.0218f * h_scale);
  if (dot3(cross3(ex, ey), ez) < 0.0f) ey = ey * -1.0f;

  // 1. Testis Shell (`36x44`) — in cutaway mode, hemisect Left testis along medial sagittal plane (theta in [0, pi])!
  constexpr int kLat = 36;
  constexpr int kLonFull = 44;
  const int kLonUse = hemisect_cutaway ? (kLonFull / 2 + 1) : kLonFull;
  {
    std::vector<V3> pts;
    std::vector<uint8_t> ao_t;
    std::vector<uint32_t> tris;
    pts.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
    ao_t.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
    for (int ir = 0; ir <= kLat; ++ir) {
      const float phi = -0.5f * kPi + kPi * (static_cast<float>(ir) / static_cast<float>(kLat));
      const float cp = std::cos(phi), sp = std::sin(phi);
      for (int is = 0; is < kLonUse; ++is) {
        const float th = hemisect_cutaway
            ? (kPi * static_cast<float>(is) / static_cast<float>(kLonUse - 1))
            : (2.0f * kPi * static_cast<float>(is) / static_cast<float>(kLonFull));
        const float ux = cp * std::cos(th), uy = cp * std::sin(th), uz = sp;
        // Subtle posterior mediastinal indentation along -t_ant (theta ~ pi)
        const float med_ind = std::pow(std::max(0.0f, -std::cos(th)), 3.0f) * cp * 0.07f;
        pts.push_back(testis_ctr + ex * (ux * (1.0f - med_ind)) + ey * uy + ez * uz);
        ao_t.push_back(static_cast<uint8_t>(std::clamp(234.0f - 28.0f * med_ind * 10.0f, 195.0f, 242.0f)));
      }
    }
    const int segs = hemisect_cutaway ? (kLonUse - 1) : kLonFull;
    for (int ir = 0; ir < kLat; ++ir) {
      const uint32_t rA = static_cast<uint32_t>(ir * kLonUse);
      const uint32_t rB = static_cast<uint32_t>((ir + 1) * kLonUse);
      for (int is = 0; is < segs; ++is) {
        const uint32_t s0 = static_cast<uint32_t>(is);
        const uint32_t s1 = static_cast<uint32_t>(hemisect_cutaway ? (is + 1) : ((is + 1) % kLonFull));
        tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
        tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
      }
    }
    const size_t nv = pts.size();
    append_submesh(mesh, pts, tris,
                   std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad)), ao_t, j_pelv);

    // Surgical Hemisected Testicular Histology Cut Face:
    //   0.8 mm Pearly Tunica Albuginea -> Warm Amber-Salmon Seminiferous Lobules (`178`) ->
    //   Posterior Wedge-Shaped Mediastinum Testis (`173`) & Rete Testis (`179`) + 14 Radiating Fibrous Septula!
    if (hemisect_cutaway) {
      constexpr int kTCols = 6;
      std::vector<V3> cp;
      std::vector<uint8_t> cm, ca;
      std::vector<uint32_t> ct;
      const uint8_t m_tun = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad);
      const uint8_t m_lob = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGlandularStroma);
      const uint8_t m_ret = static_cast<uint8_t>(BoneMaterialKind::ReproductiveFollicleFluid);
      for (int ir = 0; ir <= kLat; ++ir) {
        const float v = static_cast<float>(ir) / static_cast<float>(kLat);
        const V3 p_ant = pts[static_cast<size_t>(ir * kLonUse)];
        const V3 p_post = pts[static_cast<size_t>(ir * kLonUse + (kLonUse - 1))];
        // Align Mediastinum/Rete Testis strip cleanly to exact root span of the 12 Septula (ZERO hanging white rectangle!)
        const float med_env = smoothstep01((v - 0.36f) / 0.06f) * smoothstep01((0.76f - v) / 0.06f);
        const bool in_med = (med_env > 0.35f);
        const float fr_row[kTCols] = {0.0f, 0.07f, 0.42f, 0.78f, 0.93f - 0.07f * med_env, 1.0f};
        const uint8_t mr[kTCols] = {m_tun, m_tun, m_lob, m_lob, in_med ? m_ret : m_lob, m_tun};
        const uint8_t ar[kTCols] = {244u, 232u, 224u, 212u, static_cast<uint8_t>(in_med ? 236u : 220u), 240u};
        for (int c = 0; c < kTCols; ++c) {
          cp.push_back(lerp3(p_ant, p_post, fr_row[c]));
          cm.push_back(mr[c]);
          ca.push_back(ar[c]);
        }
      }
      for (int ir = 0; ir < kLat; ++ir) {
        for (int c = 0; c < kTCols - 1; ++c) {
          const uint32_t a = static_cast<uint32_t>(ir * kTCols + c);
          const uint32_t b = a + 1u;
          const uint32_t d = static_cast<uint32_t>((ir + 1) * kTCols + c);
          const uint32_t e = d + 1u;
          ct.push_back(a); ct.push_back(d); ct.push_back(e);
          ct.push_back(a); ct.push_back(e); ct.push_back(b);
        }
      }
      append_submesh(mesh, cp, ct, cm, ca, j_pelv);

      // 12 Radiating Fibrous Septula Testis fanning gracefully in genuine CONICAL lobule wedges from the
      // compact posterior-superior Mediastinum Testis (`-0.20..+0.44*ez`, neither a pinpoint nor parallel slats!)
      const V3 face_out = norm3(ey) * -0.00020f;
      constexpr int kSepta = 12;
      std::array<V3, kSepta> s_root{}, s_rim{};
      for (int s = 0; s < kSepta; ++s) {
        const float ts = static_cast<float>(s) / static_cast<float>(kSepta - 1);
        const float ang = -1.26f + ts * 2.52f;
        const float z_med = -0.18f + ts * 0.62f;
        const float x_med = -0.68f + 0.06f * std::sin(kPi * ts);
        s_root[static_cast<size_t>(s)] = testis_ctr + ex * x_med + ez * z_med;
        s_rim[static_cast<size_t>(s)]  = testis_ctr + ex * (std::cos(ang) * 0.89f) + ez * (std::sin(ang) * 0.89f);
        std::vector<V3> sp = {s_root[static_cast<size_t>(s)] + face_out,
                              lerp3(s_root[static_cast<size_t>(s)], s_rim[static_cast<size_t>(s)], 0.5f) + face_out,
                              s_rim[static_cast<size_t>(s)] + face_out};
        std::vector<float> sr = {0.00024f * h_scale, 0.00021f * h_scale, 0.00017f * h_scale};
        append_round_tube(mesh, sp, sr, 6, BoneMaterialKind::ReproductiveGonad, 240u, j_pelv);
      }

      // Delicate anastomosing Rete Testis channels nestled strictly INSIDE the posterior Mediastinum Testis!
      for (int rt = 0; rt < 3; ++rt) {
        std::vector<V3> rp(16);
        std::vector<float> rr(16, 0.00020f * h_scale);
        const float x_off = -0.76f + static_cast<float>(rt) * 0.045f;
        for (int k = 0; k < 16; ++k) {
          const float tk = static_cast<float>(k) / 15.0f;
          const float wig = 0.018f * std::sin(tk * kPi * 6.0f + static_cast<float>(rt) * 2.1f);
          rp[static_cast<size_t>(k)] = testis_ctr + ex * (x_off + wig) + ez * (-0.22f + tk * 0.72f) + face_out * 1.1f;
        }
        append_round_tube(mesh, rp, rr, 6, BoneMaterialKind::ReproductiveFollicleFluid, 234u, j_pelv);
      }

      // 22 Densely-Packed Irregular Organic Convoluted Seminiferous Tubules (2 nested meandering strands
      // per conical lobule wedge -> authentic microscopic histology, ZERO mechanical resistor zigzags!)
      for (int s = 0; s < kSepta - 1; ++s) {
        const V3 r0 = s_root[static_cast<size_t>(s)], r1 = s_root[static_cast<size_t>(s + 1)];
        const V3 t0 = s_rim[static_cast<size_t>(s)],  t1 = s_rim[static_cast<size_t>(s + 1)];
        for (int strand = 0; strand < 2; ++strand) {
          constexpr int kLoops = 24;
          std::vector<V3> st_ctrl(kLoops);
          const float ph_s = static_cast<float>(s) * 1.37f + static_cast<float>(strand) * 2.41f;
          for (int k = 0; k < kLoops; ++k) {
            const float f01 = static_cast<float>(k) / static_cast<float>(kLoops - 1);
            // Organic non-uniform axial meander along lobule depth
            const float tk = std::clamp(0.08f + f01 * 0.85f + 0.022f * std::sin(f01 * 17.0f + ph_s), 0.06f, 0.94f);
            const V3 p_lo = lerp3(r0, t0, tk);
            const V3 p_hi = lerp3(r1, t1, tk);
            const float base_lo = (strand == 0) ? 0.16f : 0.44f;
            const float base_hi = (strand == 0) ? 0.56f : 0.84f;
            const float osc = 0.5f + 0.5f * std::sin(static_cast<float>(k) * 2.85f + ph_s + 0.45f * std::cos(static_cast<float>(k) * 1.1f));
            const float frac = base_lo + (base_hi - base_lo) * osc;
            st_ctrl[static_cast<size_t>(k)] = lerp3(p_lo, p_hi, frac) + face_out * (1.02f + 0.08f * static_cast<float>(strand));
          }
          const std::vector<V3> st_p = resample_catmull_rom(st_ctrl, 68);
          std::vector<float> st_r(68, (strand == 0 ? 0.000175f : 0.000160f) * h_scale);
          append_round_tube(mesh, st_p, st_r, 6, BoneMaterialKind::ReproductiveGlandularStroma,
                            static_cast<uint8_t>(strand == 0 ? 232u : 220u), j_pelv);
        }
      }

      // 8 delicate Ductuli Efferentes (`0.34 mm`) entering strictly INSIDE inferior concave hilum of Caput Epididymidis!
      for (int e = 0; e < 8; ++e) {
        const float te = static_cast<float>(e) / 7.0f;
        const V3 e0 = testis_ctr - ex * (0.68f - 0.08f * te) + ez * (0.48f + 0.24f * te) + face_out;
        const V3 e1 = testis_ctr - ex * (0.56f + 0.20f * te) + ez * (0.78f + 0.14f * te) + face_out;
        std::vector<V3> ep = {e0, lerp3(e0, e1, 0.5f) + ez * 0.0008f, e1};
        std::vector<float> er = {0.00032f * h_scale, 0.00035f * h_scale, 0.00030f * h_scale};
        append_round_tube(mesh, ep, er, 6, BoneMaterialKind::ReproductiveFollicleFluid, 236u, j_pelv);
      }
    }
  }

  // 2. Snug Comma-Shaped 3-Region Epididymis (Caput hugging superior pole -> Corpus -> Seamless Tapered Cauda-Vas U-Bend!)
  {
    std::vector<V3> epi_ctrl = {
        testis_ctr + ex * 0.14f + ez * 0.99f,                                  // Snug anterior pole of Caput!
        testis_ctr - ex * 0.52f + ez * 1.04f + ey * (sgn * 0.18f),             // Plump Caput crest hugging pole
        testis_ctr - ex * 1.02f + ez * 0.58f + ey * (sgn * 0.26f),             // Upper Corpus
        testis_ctr - ex * 1.10f + ez * 0.00f + ey * (sgn * 0.24f),             // Mid Corpus (Sinus of Epididymis!)
        testis_ctr - ex * 1.02f - ez * 0.58f + ey * (sgn * 0.16f),             // Lower Corpus
        testis_ctr - ex * 0.86f - ez * 0.94f + ey * (sgn * 0.04f),             // Smooth gentle Cauda U-bend
        testis_ctr - ex * 1.04f - ez * 0.78f - ey * (sgn * 0.05f),             // Smooth upward transition
        testis_ctr - ex * 1.05f - ez * 0.48f - ey * (sgn * 0.08f),             // Seamless flush join into ascending Vas!
    };
    constexpr int kEpiN = 56;
    const std::vector<V3> epi_p = resample_catmull_rom(epi_ctrl, kEpiN);
    std::vector<float> epi_rx(kEpiN), epi_ry(kEpiN);
    for (int k = 0; k < kEpiN; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(kEpiN - 1);
      const float caput = std::exp(-std::pow((t - 0.15f) / 0.15f, 2.0f));
      const float cauda = std::exp(-std::pow((t - 0.74f) / 0.12f, 2.0f));
      const float tail_match = smoothstep01((t - 0.72f) / 0.26f);
      const float coil_rip = 1.0f + 0.04f * std::sin(t * kPi * 24.0f) * (1.0f - tail_match);
      const float base_r = ((0.00220f + 0.00220f * caput + 0.00032f * cauda) * (1.0f - tail_match) +
                            0.00145f * tail_match) * coil_rip * h_scale;
      const float end_cap = (t < 0.06f) ? std::sqrt(std::max(0.28f, t / 0.06f)) : 1.0f;
      epi_rx[static_cast<size_t>(k)] = base_r * (1.08f - 0.08f * tail_match) * end_cap;
      epi_ry[static_cast<size_t>(k)] = base_r * (0.86f + 0.14f * tail_match) * end_cap;
    }
    append_smooth_tube(mesh, epi_p, epi_rx, epi_ry, 14, BoneMaterialKind::ReproductiveGonad, 222u, j_pelv);

    // Delicate sessile Appendix Testis (Hydatid of Morgagni, 2.0 mm) tucked snugly in superior epididy-testicular groove!
    append_ellipsoid(mesh, testis_ctr + ex * 0.24f + ez * 0.95f,
                     t_ant * (0.00100f * h_scale), t_lat * (0.00095f * h_scale), t_up * (0.00110f * h_scale),
                     8, 10, BoneMaterialKind::ReproductivePeritonealFold, 232u, j_pelv);

    // 3. Spermatic Cord: Tortuous Testicular Artery + 7 Organic Longitudinal Meandering Pampiniform Veins
    //    tucked cleanly behind the lateral cut plane into the posterior mediastinal hilum (ZERO blunt cut ends!)
    const V3 cord_bot = testis_ctr - ex * 0.94f + ez * 0.44f + ey * (sgn * 0.28f);
    const V3 cord_mid = lerp3(cord_bot, inguinal_ring, 0.52f) + V3{sgn * 0.003f * h_scale, 0.0f, 0.004f * h_scale};
    const std::vector<V3> cord_sp = resample_catmull_rom({cord_bot, cord_mid, inguinal_ring}, 36);
    const V3 cord_ax = norm3(inguinal_ring - cord_bot);
    const V3 cord_u = norm3(cross3(cord_ax, V3{0.0f, 0.0f, 1.0f}));
    const V3 cord_v = norm3(cross3(cord_ax, cord_u));

    std::vector<V3> ta_p(36), gn_p(36);
    std::vector<float> ta_r(36), gn_r(36);
    for (int k = 0; k < 36; ++k) {
      const float t = static_cast<float>(k) / 35.0f;
      const float ang = t * kPi * 7.5f;
      const float root_t = smoothstep01(t / 0.10f);
      ta_p[static_cast<size_t>(k)] = cord_sp[static_cast<size_t>(k)] +
                                     (cord_u * std::cos(ang) + cord_v * std::sin(ang)) * (0.00085f * root_t * h_scale);
      gn_p[static_cast<size_t>(k)] = cord_sp[static_cast<size_t>(k)] +
                                     cord_u * (sgn * 0.0029f * h_scale) + cord_v * (-0.0015f * h_scale);
      ta_r[static_cast<size_t>(k)] = (0.00038f + 0.00040f * root_t) * h_scale;
      gn_r[static_cast<size_t>(k)] = (0.00028f + 0.00026f * root_t) * h_scale;
    }
    append_round_tube(mesh, ta_p, ta_r, 8, BoneMaterialKind::SystemicArtery,  230u, j_pelv);
    append_round_tube(mesh, gn_p, gn_r, 6, BoneMaterialKind::PeripheralNerve, 232u, j_pelv);

    const std::array<float, 7> v_twist = {{0.85f, -0.65f, 1.25f, -1.05f, 0.55f, -0.80f, 1.45f}};
    const std::array<float, 7> v_freq  = {{3.2f, 4.1f, 2.8f, 3.7f, 4.5f, 3.0f, 3.9f}};
    for (int pv = 0; pv < 7; ++pv) {
      const float ph0 = (2.0f * kPi * static_cast<float>(pv)) / 7.0f + 0.31f * static_cast<float>(pv);
      std::vector<V3> vp(36);
      std::vector<float> vr(36);
      for (int k = 0; k < 36; ++k) {
        const float t = static_cast<float>(k) / 35.0f;
        const float root_in = smoothstep01(t / 0.16f);
        const float ang = ph0 + t * kPi * v_twist[static_cast<size_t>(pv)] +
                          0.45f * std::sin(t * kPi * v_freq[static_cast<size_t>(pv)] + ph0);
        const float spread = ((0.0004f + 0.0024f * root_in) * (1.0f - 0.52f * t)) * h_scale;
        vp[static_cast<size_t>(k)] = cord_sp[static_cast<size_t>(k)] +
                                     (cord_u * std::cos(ang) + cord_v * std::sin(ang)) * spread;
        vr[static_cast<size_t>(k)] = (0.00024f + (0.00042f + 0.00020f * (1.0f - 0.4f * t)) * root_in) * h_scale;
      }
      append_round_tube(mesh, vp, vr, 7, BoneMaterialKind::SystemicVein, 222u, j_pelv);
    }
    // Return exact terminal point + C1 tangent so Vas Deferens continues seamlessly with 0.000 mm step!
    return CaudaExit{epi_p.back(), norm3(epi_p.back() - epi_p[static_cast<size_t>(kEpiN - 3)])};
  }
}

}  // namespace
#endif  // BS_EDITION_FULL

void build_female_reproductive_submm(
    ProceduralBoneMesh& out_mesh,
    const float cervix_base_in[3],
    const PelvicReproFrame& pf,
    float scale_lin,
    float ovary_scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
#if BS_EDITION_FULL
  const V3 cervix_base{cervix_base_in[0], cervix_base_in[1], cervix_base_in[2]};

  // ============================================================================================
  // 1. TRUE DUAL-AXIS ANATOMICAL UTERUS/CERVIX + ASYMMETRIC HOLLOW VAGINA + FUSED FEMALE URETHRA
  //    Grounded in Barnhart (2006) & Luo/Betschart MRI + DeLancey Levels I-III + Danforth (1983):
  //    - 67 mm Anterior Vaginal Wall (fused 38 mm Female Urethra, Urethral Carina & Tubercle,
  //      fine lower rugae, smooth rugae-free Pawlik's Triangle, shallow 6.5 mm Anterior Fornix)
  //    - 93 mm Posterior Vaginal Wall (+26 mm longer! Perineal body pelvic flexure, 16 deep
  //      coarse offset chevron Rugae, roomy 18 mm deep Posterior Fornix dome beneath Douglas pouch)
  //    - Oblique ~80 deg anteverted Cervix w/ plump rounded 3D Portio Vaginalis (shorter thicker
  //      Anterior Lip vs longer thinner Posterior Lip), pale squamous ectocervix, distinct denser
  //      Fibrous Cervical Stroma, fusiform Endocervical Canal w/ true 3D branching Plicae Palmatae
  //      (Arbor Vitae) & Nabothian cysts -> Internal Os -> 4-layer Anteverted Uterus & Pear Fundus!
  //    - ZERO coplanar overlap, ZERO Z-fighting, exact polygon-edge-aligned fornix ring!
  // ============================================================================================
  constexpr int kUtR = 84;
  constexpr int kPortioR = 16;  // Ring 16 follows the exact oblique 360-deg Vaginal Fornix attachment line!
  constexpr int kSegs = 64;     // Divisible by 4 -> s=48 exact anterior midline, s=16 exact posterior midline!
  constexpr int kHalfSegs = kSegs / 2 + 1;  // 33 meridians covering exact +X hemisphere (s = (48 + m) % 64)!

  const V3 ext_os = cervix_base + V3{0.0f, -0.004f * scale_lin, -0.004f * scale_lin};
  const float ut_len = 0.079f * scale_lin;

  auto eval_ut_spine = [&](float u) -> V3 {
    const float uc = std::clamp(u, 0.0f, 1.0f);
    const float y_off = ut_len * (0.91f * uc - 0.14f * uc * uc);
    const float z_off = ut_len * (0.31f * uc + 0.17f * uc * uc);
    return {ext_os.x, ext_os.y + y_off, ext_os.z + z_off};
  };
  auto eval_ut_tang = [&](float u) -> V3 {
    const float u0 = std::max(0.0f, u - 0.004f);
    const float u1 = std::min(1.0f, u + 0.004f);
    return norm3(eval_ut_spine(u1) - eval_ut_spine(u0));
  };
  auto eval_ut_radii = [&](float u, float& out_rx, float& out_rya, float& out_ryp) {
    // True plump rounded bullnose ectocervical dome over u = 0.00..0.16 (ZERO flat-bottomed 90-deg box corners!)
    const float lip_t = std::clamp(u / 0.165f, 0.0f, 1.0f);
    const float lip_dome = 0.14f + 0.86f * std::sin(kPi * 0.5f * std::pow(lip_t, 0.78f));
    const float isth = 1.0f - 0.12f * std::exp(-std::pow((u - 0.41f) / 0.075f, 2.0f));
    const float ub = std::clamp((u - 0.38f) / 0.62f, 0.0f, 1.0f);
    const float corp_w = smoothstep01(ub / 0.58f);
    // Purely u-dependent ellipsoidal pear dome (`sqrt(1 - td_u^2)`) -> 0.0000 mm exact match between outer shell & cutaway!
    const float td_u = std::clamp((u - 0.76f) / 0.24f, 0.0f, 1.0f);
    const float dome = std::sqrt(std::max(0.0f, 1.0f - td_u * td_u));
    out_rx = std::max(0.00025f, (0.0118f + 0.0148f * corp_w) * lip_dome * isth * dome) * scale_lin;
    const float ap_base = (0.0102f + 0.0067f * corp_w) * lip_dome * isth * dome;
    // Anterior cervical lip is shorter & thicker (+8%); posterior lip is longer & sleeker (-7%); corpus fuller posteriorly
    out_rya = std::max(0.00025f, ap_base * (1.0f + 0.08f * (1.0f - corp_w) - 0.09f * corp_w)) * scale_lin;
    out_ryp = std::max(0.00025f, ap_base * (1.0f - 0.07f * (1.0f - corp_w) + 0.09f * corp_w)) * scale_lin;
  };
  // Oblique 360-deg Vaginal-Fornix attachment level along cervix:
  //   Anterior (sa=-1): u = 0.132 (~10.4 mm -> shallow Anterior Fornix, shorter Anterior Lip)
  //   Lateral  (sa= 0): u = 0.215 (~17.0 mm -> Lateral Fornices)
  //   Posterior(sa=+1): u = 0.322 (~25.4 mm -> deep arched Posterior Fornix, longer Posterior Lip!)
  auto u_attach_fn = [&](float sa) -> float {
    return 0.215f + 0.095f * sa + 0.012f * sa * sa;
  };

  // 1A. Ring-Warped Polygon-Edge-Aligned Uterus + Cervix Outer Shell (`84x64`)
  //     Rings 0..16 = intravaginal Portio Vaginalis (pale smooth squamous ectocervix `174`)
  //     Rings 16..83 = supravaginal Cervix + Corpus + Ellipsoidal Pear Fundus (`172`) -> ZERO vMat sawtooth!
  std::array<V3, kSegs> fornix_ring{};
  std::array<V3, kSegs> fornix_sup{};
  {
    const int n_cols_sh = sagittal_cutaway ? kHalfSegs : kSegs;
    std::vector<V3> pts;
    std::vector<uint8_t> mats, ao_v;
    std::vector<uint32_t> tris;
    pts.reserve(static_cast<size_t>(kUtR * n_cols_sh) + 2u);
    mats.reserve(static_cast<size_t>(kUtR * n_cols_sh) + 2u);
    ao_v.reserve(static_cast<size_t>(kUtR * n_cols_sh) + 2u);

    const uint8_t m_ect = static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa);
    const uint8_t m_ser = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);

    for (int i = 0; i < kUtR; ++i) {
      const float fi = static_cast<float>(i);
      const float f_sup = (i > kPortioR) ? ((fi - static_cast<float>(kPortioR)) / static_cast<float>(kUtR - 1 - kPortioR)) : 0.0f;
      // Ellipsoidal pear dome pacing on final 28% (`du/df -> 0` matching `cos(pi/2*td)` -> ZERO cone pole!)
      const float f_paced = (f_sup <= 0.72f)
          ? f_sup
          : (0.72f + 0.28f * std::sin(kPi * 0.5f * ((f_sup - 0.72f) / 0.28f)));
      for (int m = 0; m < n_cols_sh; ++m) {
        const int s = sagittal_cutaway ? ((48 + m) % kSegs) : m;
        const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float u_att = u_attach_fn(sa);
        const float u = (i <= kPortioR)
            ? (u_att * (fi / static_cast<float>(kPortioR)))
            : (u_att + (1.0f - u_att) * f_paced);
        const V3 sp = eval_ut_spine(u);
        const V3 tang = eval_ut_tang(u);
        const V3 u_ax{1.0f, 0.0f, 0.0f};
        const V3 v_ax = norm3(cross3(tang, u_ax));  // +v_ax = posterior, -v_ax = anterior
        float rx_i = 0.0f, rya = 0.0f, ryp = 0.0f;
        eval_ut_radii(u, rx_i, rya, ryp);
        const float ry_s = (sa >= 0.0f) ? ryp : rya;
        const float cornu_env = std::exp(-std::pow((u - 0.77f) / 0.072f, 2.0f));
        const float cornu_x = 0.0024f * cornu_env * std::pow(std::fabs(ca), 3.0f) * scale_lin;
        const float dome_fade = smoothstep01((1.0f - u) / 0.10f);
        const float post_ridge = (sa > 0.0f && i > kPortioR) ? (0.00050f * std::pow(sa, 3.0f) * std::sin(kPi * f_sup) * scale_lin) : 0.0f;
        const float micro = (i > kPortioR) ? ((0.00012f * std::sin(u * 42.0f + ang * 3.0f)) * std::sin(kPi * f_sup) * dome_fade * scale_lin) : 0.0f;
        const V3 p = sp + u_ax * (ca * (rx_i + cornu_x + micro)) + v_ax * (sa * (ry_s + micro) + post_ridge);
        pts.push_back(p);
        mats.push_back((i <= kPortioR) ? m_ect : m_ser);
        const float isth_ao = 12.0f * std::exp(-std::pow((u - 0.41f) / 0.075f, 2.0f));
        const float forn_ao = sagittal_cutaway
            ? (16.0f * std::exp(-std::pow((fi - static_cast<float>(kPortioR)) / 2.2f, 2.0f)))
            : 0.0f;
        const float lat_ao  = 9.0f * std::pow(std::fabs(ca), 4.0f) * (1.0f - 0.5f * cornu_env) * dome_fade;
        ao_v.push_back(static_cast<uint8_t>(std::clamp(236.0f - isth_ao - forn_ao - lat_ao, 188.0f, 244.0f)));
        if (i == kPortioR) fornix_ring[static_cast<size_t>(s)] = p;
        if (i == kPortioR + 4) fornix_sup[static_cast<size_t>(s)] = p;
      }
      // In cutaway mode, also fill the -X half of fornix_ring/fornix_sup symmetrically (unused for cutaway but keeps arrays valid)
      if (sagittal_cutaway && (i == kPortioR || i == kPortioR + 4)) {
        for (int s = 0; s < kSegs; ++s) {
          const int sm = (kSegs - s) % kSegs;
          if (std::cos((2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs)) < -1e-4f) {
            const V3& src = (i == kPortioR) ? fornix_ring[static_cast<size_t>(sm)] : fornix_sup[static_cast<size_t>(sm)];
            V3 mir{2.0f * ext_os.x - src.x, src.y, src.z};
            if (i == kPortioR) fornix_ring[static_cast<size_t>(s)] = mir;
            else               fornix_sup[static_cast<size_t>(s)] = mir;
          }
        }
      }
    }

    const int seg_cnt = sagittal_cutaway ? (kHalfSegs - 1) : kSegs;
    for (int i = 0; i + 1 < kUtR; ++i) {
      const uint32_t rA = static_cast<uint32_t>(i * n_cols_sh);
      const uint32_t rB = static_cast<uint32_t>((i + 1) * n_cols_sh);
      for (int m = 0; m < seg_cnt; ++m) {
        const uint32_t s0 = static_cast<uint32_t>(m);
        const uint32_t s1 = static_cast<uint32_t>(sagittal_cutaway ? (m + 1) : ((m + 1) % kSegs));
        // Provoking vertex is on rB (i+1), so i=0..15 -> ring 1..16 (m_ect), i=16..82 -> ring 17..83 (m_ser)!
        tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
        tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
      }
    }
    if (!sagittal_cutaway) {
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(eval_ut_spine(0.03f)); mats.push_back(m_ect); ao_v.push_back(130u);  // Dimpled External Os!
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(eval_ut_spine(1.0f));  mats.push_back(m_ser); ao_v.push_back(240u);
      const uint32_t last_r = static_cast<uint32_t>((kUtR - 1) * kSegs);
      for (int s = 0; s < kSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
        tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
        tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
      }
    }
    append_submesh(out_mesh, pts, tris, mats, ao_v, j_pelv);
  }

  // 1B. TRUE ASYMMETRIC HOLLOW 3D VAGINA (`112x64` Silky High-Res Outer Muscularis + `112x33` Sculpted Inner Mucosa +
  //     3-Layer Sagittal Cut Walls): 67 mm Anterior Wall (Urethral Carina + fine lower rugae + smooth
  //     rugae-free Pawlik's Triangle + shallow 6.5 mm Anterior Fornix) vs 93 mm Posterior Wall (+26 mm
  //     longer! Perineal flexure + 16 silky coarse offset chevron Rugae + roomy 18 mm deep Posterior Fornix!)
  constexpr int kVagR = 112;
  const float max_bot_z = pf.valid ? (pf.sym_post_z - 0.022f * scale_lin) : (cervix_base.z + 0.021f * scale_lin);
  const float bot_z = std::min(cervix_base.z + 0.021f * scale_lin, max_bot_z);
  const V3 vag_bot{cervix_base.x, cervix_base.y - 0.062f * scale_lin, bot_z};
  const V3 vag_flex{cervix_base.x, cervix_base.y - 0.036f * scale_lin, bot_z - 0.0115f * scale_lin};
  const V3 t_cerv = eval_ut_tang(0.18f);
  const V3 v_cerv = norm3(cross3(t_cerv, V3{1.0f, 0.0f, 0.0f}));  // +v_cerv = posterior, -v_cerv = anterior

  const int n_vcols = sagittal_cutaway ? kHalfSegs : kSegs;
  std::vector<V3> v_in(static_cast<size_t>(kVagR * n_vcols));
  std::vector<V3> v_out(static_cast<size_t>(kVagR * n_vcols));
  std::vector<uint8_t> v_in_ao(static_cast<size_t>(kVagR * n_vcols), 220u);
  std::vector<uint8_t> v_out_ao(static_cast<size_t>(kVagR * n_vcols), 228u);

  for (int m = 0; m < n_vcols; ++m) {
    const int s = sagittal_cutaway ? ((48 + m) % kSegs) : m;
    const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
    const float ca = std::cos(ang), sa = std::sin(ang);
    const float w_ant  = std::max(0.0f, -sa);
    const float w_post = std::max(0.0f, sa);

    // Cubic Bezier control points for inner mucosal meridian `s`:
    //   B0 = Introitus (Level III: 25.6 x 10.0 mm transverse elliptical slit)
    //   B1 = Pelvic Flexure (Level III->II: generous posterior sweep so cervix NEVER pokes through back wall!)
    //   B2 = Capacious Fornix Vault Dome clearing the protruding Portio Vaginalis (+4.6 mm ant, +7.2 mm lat, +13.5 mm post!)
    //   B3 = Exact oblique Fornix Attachment Ring `fornix_ring[s]` on Cervix (0.000 mm seam!)
    const V3 B0 = vag_bot + V3{0.0112f * ca * scale_lin, 0.0f, -0.0048f * sa * scale_lin};
    const V3 B1 = vag_flex + V3{0.0128f * ca * scale_lin, 0.0012f * sa * scale_lin, -(0.0056f * w_ant + 0.0092f * w_post) * sa * scale_lin};
    const V3 B3 = fornix_ring[static_cast<size_t>(s)];
    const V3 n_rad = norm3(V3{ca, 0.0f, 0.0f} + v_cerv * sa);
    const float forn_clear = (0.0029f * w_ant + 0.0064f * (1.0f - std::fabs(sa)) + 0.0135f * w_post) * scale_lin;
    const float forn_drop  = (0.0085f * w_ant + 0.0115f * (1.0f - std::fabs(sa)) + 0.0175f * w_post) * scale_lin;
    const V3 B2 = B3 + n_rad * forn_clear - t_cerv * forn_drop;

    const V3 Psup = fornix_sup[static_cast<size_t>(s)];
    const float u_att_s = u_attach_fn(sa);
    for (int i = 0; i < kVagR; ++i) {
      const float tv = static_cast<float>(i) / static_cast<float>(kVagR - 1);
      const float u = 1.0f - tv;
      V3 p_base = B0 * (u * u * u) + B1 * (3.0f * u * u * tv) + B2 * (3.0f * u * tv * tv) + B3 * (tv * tv * tv);

      // Analytical safety clearance around the protruding Portio Vaginalis (`u in [0, u_att_s]`) so the
      // posterior/anterior cervical lips NEVER poke through the vaginal wall (strictly >= 2.4 mm hollow pocket!)
      if (tv > 0.35f && tv < 0.96f) {
        const V3 rel_c = p_base - ext_os;
        const float u_proj = dot3(rel_c, t_cerv) / ut_len;
        if (u_proj > -0.04f && u_proj < u_att_s - 0.015f) {
          const float u_cl = std::clamp(u_proj, 0.0f, u_att_s);
          const V3 sp_c = eval_ut_spine(u_cl);
          float rx_c = 0.0f, rya_c = 0.0f, ryp_c = 0.0f;
          eval_ut_radii(u_cl, rx_c, rya_c, ryp_c);
          const float ry_c = (sa >= 0.0f) ? ryp_c : rya_c;
          const float r_cerv = std::sqrt((rx_c * ca) * (rx_c * ca) + (ry_c * sa) * (ry_c * sa));
          const float min_r = r_cerv + (0.0024f * smoothstep01((0.96f - tv) / 0.14f)) * scale_lin;
          const V3 d_lat = p_base - sp_c - t_cerv * dot3(p_base - sp_c, t_cerv);
          const float cur_r = len3(d_lat);
          if (cur_r < min_r) {
            p_base = p_base + n_rad * (min_r - cur_r);
          }
        }
      }

      // DeLancey Level II W/H-shape lateral longitudinal vaginal sulci (ATFP grooves along ca = +-1!)
      const float lvl2_w = smoothstep01((tv - 0.14f) / 0.16f) * smoothstep01((0.76f - tv) / 0.16f);
      const float wh_lat = -0.0014f * std::pow(std::fabs(ca), 3.0f) * lvl2_w * scale_lin;

      // DISTINCT ANTERIOR vs POSTERIOR WALL MUCOSAL RELIEF:
      // 1. ANTERIOR WALL (sa < 0):
      //    - Urethral Carina (carina urethralis vaginae) + Urethral Tubercle on lower 52%
      //    - Finer, shallower anterior transverse rugae ONLY on lower 52%
      //    - Completely SMOOTH, rugae-free Pawlik's Triangle across upper 42% (tv = 0.56..0.94)!
      const float carina_len = smoothstep01((tv - 0.02f) / 0.07f) * smoothstep01((0.55f - tv) / 0.11f);
      const float ur_tubercle = std::exp(-std::pow((tv - 0.11f) / 0.055f, 2.0f));
      const float carina_in = (0.00145f * carina_len + 0.00085f * ur_tubercle) * std::pow(w_ant, 2.2f) * scale_lin;
      const float ant_rug_env = smoothstep01((tv - 0.04f) / 0.06f) * smoothstep01((0.53f - tv) / 0.09f) * w_ant;
      const float ant_rug = 0.00030f * std::sin(tv * 14.0f * 2.0f * kPi) * ant_rug_env * scale_lin;

      // 2. POSTERIOR WALL (sa > 0):
      //    - Slightly off-center Posterior Column of Rugae (interdigitates w/ anterior column!)
      //    - 16 BOLD, SILKY-SMOOTH (0.72 mm), COARSE CHEVRON-SHAPED POSTERIOR RUGAE rising 74% up the wall
      //      (180-deg phase-shifted vs anterior rugae, angling upward-laterally like overlapping chevrons!)
      //    - Smooth glossy dome inside the deep 18 mm Posterior Fornix (tv = 0.78..1.00)!
      const float post_col_env = smoothstep01((tv - 0.03f) / 0.08f) * smoothstep01((0.76f - tv) / 0.12f);
      const float post_col = 0.00070f * post_col_env * std::pow(w_post, 2.4f) * scale_lin;
      const float post_rug_env = smoothstep01((tv - 0.04f) / 0.06f) * smoothstep01((0.75f - tv) / 0.10f) * w_post;
      const float post_chevron = std::sin(tv * 16.0f * 2.0f * kPi - 1.15f * std::fabs(ca) + kPi);
      const float post_rug = 0.00072f * post_chevron * post_rug_env * scale_lin;

      // Approximate local outward normal for wall thickness & mucosal embossing
      const V3 n_out = norm3(V3{ca, 0.0f, 0.0f} + lerp3(V3{0.0f, 0.0f, -1.0f}, v_cerv, tv) * sa);
      const float in_relief = carina_in + post_col + ant_rug + post_rug;
      const V3 pi = p_base + n_out * (wh_lat - in_relief);

      // Wall thickness: thicker anterior urethrovaginal wall (4.1 mm) thinning to 2.8 mm at Pawlik's triangle;
      // steady 3.2 mm posterior rectovaginal muscularis (3.7 mm over perineal body)!
      const float th_ant = (0.0041f * (1.0f - smoothstep01((tv - 0.45f) / 0.18f)) +
                            0.0028f * smoothstep01((tv - 0.45f) / 0.18f));
      const float th_post = 0.0032f + 0.0006f * std::exp(-std::pow((tv - 0.16f) / 0.12f, 2.0f));
      const float wall_th = (th_ant * w_ant + th_post * w_post + 0.0031f * (1.0f - w_ant - w_post)) * scale_lin;
      const float carina_out = 0.00075f * (carina_len + 0.5f * ur_tubercle) * std::pow(w_ant, 2.0f) * scale_lin;
      const V3 po_raw = p_base + n_out * (wh_lat + wall_th + carina_out);
      // Long C2-smooth external muscularis continuity from anterior/lateral vagina into supravaginal cervix `fornix_sup[s]`
      const float sup_bl = smoothstep01((tv - 0.62f) / 0.38f);
      const V3 po = lerp3(po_raw, Psup + n_out * (0.00012f * scale_lin), sup_bl * sup_bl);

      const size_t idx = static_cast<size_t>(i * n_vcols + m);
      v_in[idx]  = pi;
      v_out[idx] = po;

      const float forn_shade = 68.0f * std::exp(-std::pow((tv - 0.94f) / 0.08f, 2.0f)) * (0.6f + 0.4f * w_post);
      const float rug_ao = (ant_rug / (0.00032f * scale_lin + 1e-6f)) * 18.0f +
                           (post_rug / (0.00072f * scale_lin + 1e-6f)) * 42.0f;
      const float car_ao = 16.0f * carina_len * std::pow(w_ant, 2.0f);
      v_in_ao[idx]  = static_cast<uint8_t>(std::clamp(192.0f + rug_ao + car_ao - forn_shade, 98.0f, 242.0f));
      const float sulc_out_ao = 20.0f * std::pow(std::fabs(ca), 3.0f) * lvl2_w;
      v_out_ao[idx] = static_cast<uint8_t>(std::clamp(232.0f - sulc_out_ao, 194.0f, 242.0f));
    }
  }

  // Emit Vagina Outer Muscularis Shell (`vag_outer`)
  {
    std::vector<V3> pts = v_out;
    std::vector<uint8_t> ao_v = v_out_ao;
    std::vector<uint32_t> tris;
    const int seg_cnt = sagittal_cutaway ? (kHalfSegs - 1) : kSegs;
    for (int i = 0; i + 1 < kVagR; ++i) {
      const uint32_t rA = static_cast<uint32_t>(i * n_vcols);
      const uint32_t rB = static_cast<uint32_t>((i + 1) * n_vcols);
      for (int m = 0; m < seg_cnt; ++m) {
        const uint32_t s0 = static_cast<uint32_t>(m);
        const uint32_t s1 = static_cast<uint32_t>(sagittal_cutaway ? (m + 1) : ((m + 1) % kSegs));
        tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
        tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
      }
    }
    if (!sagittal_cutaway) {
      // Watertight bottom recessed Introitus cap & top internal cap using UNSHARED perimeter vertices
      // so horizontal cap normals NEVER crease the smooth outward normals of the cervicovaginal junction!
      const uint32_t bot_ring = static_cast<uint32_t>(pts.size());
      for (int s = 0; s < kSegs; ++s) {
        pts.push_back(v_out[static_cast<size_t>(s)]);
        ao_v.push_back(176u);
      }
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(vag_bot + V3{0.0f, 0.0020f * scale_lin, 0.0f}); ao_v.push_back(152u);

      const uint32_t top_ring = static_cast<uint32_t>(pts.size());
      const size_t last_r_off = static_cast<size_t>((kVagR - 1) * kSegs);
      for (int s = 0; s < kSegs; ++s) {
        pts.push_back(v_out[last_r_off + static_cast<size_t>(s)]);
        ao_v.push_back(218u);
      }
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(eval_ut_spine(0.24f)); ao_v.push_back(210u);

      for (int s = 0; s < kSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
        tris.push_back(c0); tris.push_back(bot_ring + sn); tris.push_back(bot_ring + static_cast<uint32_t>(s));
        tris.push_back(c1); tris.push_back(top_ring + static_cast<uint32_t>(s)); tris.push_back(top_ring + sn);
      }
    }
    const size_t nv = pts.size();
    append_submesh(out_mesh, pts, tris,
                   std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                   ao_v, j_pelv);
  }

  // In Cutaway mode: emit Hollow Inner Vaginal Mucosa (`vag_inner`, inward-facing!) + 3-Layer Sagittal Wall Cut Strips!
  if (sagittal_cutaway) {
    // 1. Hollow Inner Vaginal Mucosal Wall (reveals Urethral Carina, Pawlik's Triangle, Posterior Chevron Rugae & Fornices!)
    {
      std::vector<uint32_t> tris;
      tris.reserve(static_cast<size_t>((kVagR - 1) * (kHalfSegs - 1) * 6));
      for (int i = 0; i + 1 < kVagR; ++i) {
        const uint32_t rA = static_cast<uint32_t>(i * kHalfSegs);
        const uint32_t rB = static_cast<uint32_t>((i + 1) * kHalfSegs);
        for (int m = 0; m + 1 < kHalfSegs; ++m) {
          const uint32_t s0 = static_cast<uint32_t>(m);
          const uint32_t s1 = static_cast<uint32_t>(m + 1);
          // Reversed inward winding -> normal points strictly into lumen toward `-X` camera!
          tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rA + s1);
          tris.push_back(rA + s0); tris.push_back(rB + s0); tris.push_back(rB + s1);
        }
      }
      const size_t nv = v_in.size();
      append_submesh(out_mesh, v_in, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)),
                     v_in_ao, j_pelv);
    }

    // 2. 3-Layer Sagittal Cut Wall Cross-Sections (Anterior 67 mm wall `m=0` & Posterior 93 mm wall `m=32`)!
    const uint8_t m_myo = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
    const uint8_t m_jz  = static_cast<uint8_t>(BoneMaterialKind::ReproductiveJunctionalZone);
    const uint8_t m_muc = static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa);
    for (int side_w = 0; side_w < 2; ++side_w) {
      const bool is_ant = (side_w == 0);
      const int m_idx = is_ant ? 0 : (kHalfSegs - 1);
      std::vector<V3> wp;
      std::vector<uint8_t> wm, wa;
      std::vector<uint32_t> wt;
      wp.reserve(static_cast<size_t>(kVagR * 4));
      wm.reserve(static_cast<size_t>(kVagR * 4));
      wa.reserve(static_cast<size_t>(kVagR * 4));
      for (int i = 0; i < kVagR; ++i) {
        const V3 po = v_out[static_cast<size_t>(i * kHalfSegs + m_idx)] + V3{-0.00004f, 0.0f, 0.0f};
        const V3 pi = v_in[static_cast<size_t>(i * kHalfSegs + m_idx)]  + V3{-0.00004f, 0.0f, 0.0f};
        // Anterior moves +Z->-Z from po to pi; Posterior moves +Z->-Z from pi to po -> BOTH face strictly `-X`!
        const V3 p0 = is_ant ? po : pi;
        const V3 p3 = is_ant ? pi : po;
        const V3 p1 = lerp3(p0, p3, is_ant ? 0.62f : 0.20f);
        const V3 p2 = lerp3(p0, p3, is_ant ? 0.80f : 0.38f);
        wp.push_back(p0); wp.push_back(p1); wp.push_back(p2); wp.push_back(p3);
        if (is_ant) {
          wm.push_back(m_myo); wm.push_back(m_myo); wm.push_back(m_jz); wm.push_back(m_muc);
          wa.push_back(234u);  wa.push_back(224u);  wa.push_back(202u); wa.push_back(228u);
        } else {
          wm.push_back(m_muc); wm.push_back(m_muc); wm.push_back(m_jz); wm.push_back(m_myo);
          wa.push_back(228u);  wa.push_back(202u);  wa.push_back(224u); wa.push_back(234u);
        }
      }
      for (int i = 0; i + 1 < kVagR; ++i) {
        for (int c = 0; c < 3; ++c) {
          const uint32_t p00 = static_cast<uint32_t>(i * 4 + c);
          const uint32_t p01 = p00 + 1u;
          const uint32_t p10 = static_cast<uint32_t>((i + 1) * 4 + c);
          const uint32_t p11 = p10 + 1u;
          wt.push_back(p00); wt.push_back(p10); wt.push_back(p11);
          wt.push_back(p00); wt.push_back(p11); wt.push_back(p01);
        }
      }
      append_submesh(out_mesh, wp, wt, wm, wa, j_pelv);
    }

    // ==========================================================================================
    // 1C. TRUE HISTOLOGICAL UTERUS & CERVIX MID-SAGITTAL CUTAWAY (`84x13`)
    //     - Smooth pale squamous Ectocervix rim (`m_muc`) wrapping asymmetrically to shallow Ant
    //       Fornix (u=0.132) & deep Post Fornix (u=0.322)
    //     - Distinct paler dense Fibrous Cervical Stroma (`178`) stopping cleanly at Internal Os
    //     - Fusiform Endocervical Canal w/ TRUE 3D Branching Plicae Palmatae (Arbor Vitae Uteri)
    //       + 2 glistening translucent Nabothian Cysts near transformation zone
    //     - 4-Layer Anteverted Uterine Corpus (Myometrium + Arcuate Vessels -> JZ -> Endometrium)
    // ==========================================================================================
    const float repro_act = std::clamp(1.0f - age_u * 1.25f, 0.18f, 1.0f);
    const float endo_frac = (cycle_day <= 4.0f) ? 0.16f : (0.16f + 0.24f * std::clamp((cycle_day - 4.0f) / 18.0f, 0.0f, 1.0f));
    const float endo_scale = endo_frac * repro_act;

    constexpr int kUCols = 13;
    std::vector<V3> cap_pts;
    std::vector<uint8_t> cap_mats, cap_ao;
    std::vector<uint32_t> cap_tris;
    cap_pts.reserve(static_cast<size_t>(kUtR * kUCols));
    cap_mats.reserve(static_cast<size_t>(kUtR * kUCols));
    cap_ao.reserve(static_cast<size_t>(kUtR * kUCols));

    const uint8_t m_cerv = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGlandularStroma);
    const float u_att_ant  = u_attach_fn(-1.0f);
    const float u_att_post = u_attach_fn(+1.0f);

    for (int i = 0; i < kUtR; ++i) {
      const float lin = static_cast<float>(i) / static_cast<float>(kUtR - 1);
      const float u = (lin <= 0.76f)
          ? lin
          : (0.76f + 0.24f * std::sin(kPi * 0.5f * ((lin - 0.76f) / 0.24f)));
      const V3 sp = eval_ut_spine(u);
      const V3 tang = eval_ut_tang(u);
      const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));  // +v_ap = anterior, -v_ap = posterior
      float rx_i = 0.0f, ra = 0.0f, rp = 0.0f;
      eval_ut_radii(u, rx_i, ra, rp);
      const float x_c = sp.x - 0.00006f;

      const float fund_open = smoothstep01((0.88f - u) / 0.12f);
      // Fusiform (spindle-shaped) Endocervical Canal (narrow External Os -> wide mid-cervix spindle -> narrow Internal Os -> Uterine Cavity!)
      const float cerv_spindle = 0.13f + 0.19f * std::sin(kPi * std::clamp(u / 0.42f, 0.0f, 1.0f));
      const float int_os_n = 1.0f - 0.36f * std::exp(-std::pow((u - 0.42f) / 0.048f, 2.0f));
      const float w_corp = smoothstep01((u - 0.39f) / 0.07f);
      const float cav_corp = (0.14f + 0.16f * smoothstep01((u - 0.46f) / 0.16f)) * int_os_n * fund_open;
      const float cav_f = (cerv_spindle * (1.0f - w_corp) + cav_corp * w_corp) * fund_open;

      const float f_rim = 0.86f + 0.05f * smoothstep01((u - 0.14f) / 0.12f);  // Plump continuous pale squamous ectocervical rim around rounded lips!
      const float f_muc_f = std::min(0.62f, std::max(cav_f + 0.05f, (0.24f * (1.0f - w_corp) + endo_scale * 1.15f * w_corp) * int_os_n * fund_open));
      // Smoothly tapered inner cervical fibrous ring (`jz_taper`) growing organically from lip core -> full 4 mm JZ in corpus (ZERO chopped bar!)
      const float jz_taper = smoothstep01((u - 0.07f) / 0.14f);
      const float f_jz_f  = std::min(0.74f, f_muc_f + ((0.16f * jz_taper) * (1.0f - w_corp) + 0.22f * w_corp) * fund_open);

      const float ap[kUCols] = {
          +ra * 1.00f, +ra * f_rim, +ra * f_jz_f, +ra * f_muc_f,
          +ra * (cav_f * 0.90f), +ra * (cav_f * 0.48f),
          0.0f,
          -rp * (cav_f * 0.48f), -rp * (cav_f * 0.90f),
          -rp * f_muc_f, -rp * f_jz_f, -rp * f_rim, -rp * 1.00f,
      };
      const float lum_d = (0.0024f * (1.0f - w_corp) + 0.0022f * w_corp) * fund_open * scale_lin;
      const float xo[kUCols] = {
          0.0f, 0.0f, 0.0f, 0.0f,
          lum_d * 0.52f, lum_d * 0.90f, lum_d * 1.00f, lum_d * 0.90f, lum_d * 0.52f,
          0.0f, 0.0f, 0.0f, 0.0f,
      };

      const bool hm = (fund_open > 0.06f);
      const bool in_cerv = (u < 0.41f);
      const bool at_lip_tip = (u < 0.055f);
      const uint8_t m_ra = (u < u_att_ant)  ? m_muc : m_myo;
      const uint8_t m_rp = (u < u_att_post) ? m_muc : m_myo;
      const uint8_t m_wall = at_lip_tip ? m_muc : (in_cerv ? m_cerv : m_myo);
      const uint8_t m_inner = at_lip_tip ? m_muc : (hm ? ((jz_taper < 0.18f) ? m_cerv : m_jz) : m_myo);
      const uint8_t m_lm = hm ? m_muc : m_myo;
      // Exact 12-strip symmetry (provoking vertex = col b+1, 1..12!):
      const uint8_t mrow[kUCols] = {
          m_ra, m_ra, m_wall, m_inner, m_lm,
          m_lm, m_lm, m_lm, m_lm,
          m_lm, m_inner, m_wall, m_rp,
      };
      const uint8_t a_mid = static_cast<uint8_t>(hm ? 132u : 222u);
      const uint8_t a_sh  = static_cast<uint8_t>(hm ? 186u : 226u);
      const uint8_t arow[kUCols] = {
          236u, 228u, 214u, 222u,
          a_sh, a_mid, static_cast<uint8_t>(hm ? 104u : 220u), a_mid, a_sh,
          222u, 214u, 228u, 236u,
      };
      for (int c = 0; c < kUCols; ++c) {
        cap_pts.push_back({x_c + xo[c], sp.y + v_ap.y * ap[c], sp.z + v_ap.z * ap[c]});
        cap_mats.push_back(mrow[c]);
        cap_ao.push_back(arow[c]);
      }
    }
    for (int i = 0; i + 1 < kUtR; ++i) {
      for (int b = 0; b < kUCols - 1; ++b) {
        const uint32_t p00 = static_cast<uint32_t>(i * kUCols + b);
        const uint32_t p01 = p00 + 1u;
        const uint32_t p10 = static_cast<uint32_t>((i + 1) * kUCols + b);
        const uint32_t p11 = p10 + 1u;
        cap_tris.push_back(p00); cap_tris.push_back(p10); cap_tris.push_back(p11);
        cap_tris.push_back(p00); cap_tris.push_back(p11); cap_tris.push_back(p01);
      }
    }
    append_submesh(out_mesh, cap_pts, cap_tris, cap_mats, cap_ao, j_pelv);

    // Soft Organically Curved Half-Embedded 3D Plicae Palmatae (Arbor Vitae Uteri) inside Fusiform Endocervical Canal!
    {
      constexpr int kStemN = 18;
      std::vector<V3> stem_p(kStemN);
      std::vector<float> stem_r(kStemN);
      for (int k = 0; k < kStemN; ++k) {
        const float tk = static_cast<float>(k) / static_cast<float>(kStemN - 1);
        const float u = 0.065f + tk * 0.320f;
        const V3 sp = eval_ut_spine(u);
        stem_p[static_cast<size_t>(k)] = {sp.x + 0.00228f * scale_lin, sp.y, sp.z};
        const float tap = std::sin(kPi * (0.12f + 0.76f * tk));
        stem_r[static_cast<size_t>(k)] = 0.00042f * tap * scale_lin;
      }
      append_round_tube(out_mesh, stem_p, stem_r, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);

      for (int pf_i = 0; pf_i < 7; ++pf_i) {
        const float u0 = 0.080f + static_cast<float>(pf_i) * 0.040f;
        const float u1 = std::min(0.400f, u0 + 0.046f);
        const V3 sp0 = eval_ut_spine(u0);
        const V3 sp1 = eval_ut_spine(u1);
        const V3 t1 = eval_ut_tang(u1);
        const V3 vap1 = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, t1));
        float rx_d = 0.0f, ra_d = 0.0f, rp_d = 0.0f;
        eval_ut_radii(u1, rx_d, ra_d, rp_d);
        const float sp_w = (0.13f + 0.19f * std::sin(kPi * std::clamp(u1 / 0.42f, 0.0f, 1.0f))) * 0.80f;
        for (int dir = -1; dir <= 1; dir += 2) {
          const float reach = (dir > 0 ? ra_d : rp_d) * sp_w;
          const V3 pA{sp0.x + 0.00232f * scale_lin, sp0.y, sp0.z};
          const V3 pB = sp1 + vap1 * (static_cast<float>(dir) * reach) + V3{0.00125f * scale_lin, 0.0f, 0.0f};
          const V3 pM = lerp3(pA, pB, 0.48f) + t1 * (0.00055f * scale_lin) + V3{0.00032f * scale_lin, 0.0f, 0.0f};
          const std::vector<V3> fr_p = resample_catmull_rom({pA, pM, pB}, 7);
          std::vector<float> fr_r(7);
          for (int fk = 0; fk < 7; ++fk) {
            const float ft = static_cast<float>(fk) / 6.0f;
            fr_r[static_cast<size_t>(fk)] = (0.00038f - 0.00018f * ft) * scale_lin;
          }
          append_round_tube(out_mesh, fr_p, fr_r, 6, BoneMaterialKind::ReproductiveMucosa, 228u, j_pelv);
        }
      }

      // 2 subtle flush translucent Nabothian retention cysts (ovula Nabothi, 1.1 & 1.2 mm) tucked cleanly inside cervical stroma!
      const std::array<std::array<float, 3>, 2> nabs = {{{0.135f, +0.62f, 0.00058f},
                                                         {0.195f, -0.58f, 0.00052f}}};
      for (const auto& nb : nabs) {
        const V3 sp = eval_ut_spine(nb[0]);
        const V3 tn = eval_ut_tang(nb[0]);
        const V3 vap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tn));
        float rx_n = 0.0f, ra_n = 0.0f, rp_n = 0.0f;
        eval_ut_radii(nb[0], rx_n, ra_n, rp_n);
        const float r_side = (nb[1] > 0.0f) ? ra_n : rp_n;
        const V3 nc = sp + vap * (nb[1] * r_side) + V3{-0.00009f, 0.0f, 0.0f};
        const float r = nb[2] * scale_lin;
        append_ellipsoid(out_mesh, nc, V3{0.00010f * scale_lin, 0.0f, 0.0f}, tn * r, vap * r,
                         8, 10, BoneMaterialKind::ReproductiveFollicleFluid, 232u, j_pelv);
      }
    }

    // 14 FLUSH Sub-Millimeter Cut Cross-Sections of Arcuate & Radial Myometrial Vessels (`stratum vasculare`)
    for (int av = 0; av < 14; ++av) {
      const float u_av = 0.45f + static_cast<float>(av) * 0.036f;
      if (u_av > 0.94f) break;
      const V3 sp = eval_ut_spine(u_av);
      const V3 tang = eval_ut_tang(u_av);
      const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
      float rx_d = 0.0f, ra_d = 0.0f, rp_d = 0.0f;
      eval_ut_radii(u_av, rx_d, ra_d, rp_d);
      const bool ant_side = (av % 2 == 0);
      const float r_wall = ant_side ? ra_d : rp_d;
      const float s_dir = ant_side ? 1.0f : -1.0f;
      const V3 vc = sp + v_ap * (s_dir * r_wall * 0.78f) + V3{-0.00012f, 0.0f, 0.0f};
      const float vr = (0.00058f + 0.00014f * static_cast<float>(av % 3)) * scale_lin;
      append_ellipsoid(out_mesh, vc, V3{0.00008f, 0.0f, 0.0f}, tang * vr, v_ap * (vr * 0.85f),
                       6, 10, (av % 3 == 0) ? BoneMaterialKind::SystemicVein : BoneMaterialKind::SystemicArtery,
                       228u, j_pelv);
      append_ellipsoid(out_mesh, vc + V3{-0.00006f, 0.0f, 0.0f}, V3{0.00004f, 0.0f, 0.0f}, tang * (vr * 0.44f), v_ap * (vr * 0.40f),
                       6, 8, BoneMaterialKind::ReproductiveJunctionalZone, 90u, j_pelv);
    }
  }

  // 1D. INTIMATELY FUSED FEMALE URETHRA (38 mm, embedded directly in Anterior Vaginal Wall / Carina Urethralis —
  //     ZERO air gap, ZERO stray clipped cap!) + Embedded Skene's Paraurethral Glands + Posterolateral Bartholin's!
  {
    constexpr int kUrN = 24;
    std::vector<V3> fu_p(kUrN);
    std::vector<float> fu_r(kUrN);
    for (int k = 0; k < kUrN; ++k) {
      const float tk = static_cast<float>(k) / static_cast<float>(kUrN - 1);
      // Runs superior-to-inferior from bladder neck (i ~ 62 on 112-ring anterior wall) down to Urethral Tubercle (i = 3)!
      const float fi = 62.0f - tk * 59.0f;
      const int i0 = std::clamp(static_cast<int>(fi), 0, kVagR - 2);
      const float tf = fi - static_cast<float>(i0);
      const int ant_col = sagittal_cutaway ? 0 : 48;
      const V3 p_ant = lerp3(v_out[static_cast<size_t>(i0 * n_vcols + ant_col)],
                             v_out[static_cast<size_t>((i0 + 1) * n_vcols + ant_col)], tf);
      // Intimately fused inside anterior urethrovaginal fascia: subtle flat contour externally, crisp open lumen in cutaway!
      const float neck_curve = (sagittal_cutaway ? 0.0012f : 0.00055f) * std::pow(1.0f - tk, 3.0f);
      const float z_proud = sagittal_cutaway ? 0.00075f : 0.00012f;
      fu_p[static_cast<size_t>(k)] = p_ant + V3{0.0f, 0.00025f * (1.0f - tk) * scale_lin, (z_proud + neck_curve) * scale_lin};
      const float top_tap = (tk < 0.22f) ? (0.42f + 0.58f * smoothstep01(tk / 0.22f)) : 1.0f;
      fu_r[static_cast<size_t>(k)] = (0.00255f - 0.00025f * tk) * top_tap * scale_lin;
    }
    if (!sagittal_cutaway) {
      // Smoothly flattened organic urethral ridge fused flush into anterior urethrovaginal muscularis (ZERO hotdog tube!)
      std::vector<float> fu_rx(kUrN), fu_ry(kUrN);
      for (int k = 0; k < kUrN; ++k) {
        fu_rx[static_cast<size_t>(k)] = fu_r[static_cast<size_t>(k)] * 1.12f;
        fu_ry[static_cast<size_t>(k)] = fu_r[static_cast<size_t>(k)] * 0.58f;
      }
      append_smooth_tube(out_mesh, fu_p, fu_rx, fu_ry, 16, BoneMaterialKind::ReproductiveUterusProstate, 226u, j_pelv);
    } else {
      // Exact +X half muscular sleeve (m=0..7 from -pi/2 -> +pi/2, ZERO stray cap triangle!) + open concave pink lumen!
      constexpr int kUH = 12;
      std::vector<V3> fm_pts;
      std::vector<uint8_t> fm_ao;
      std::vector<uint32_t> fm_tri;
      for (int k = 0; k < kUrN; ++k) {
        const V3 tang = (k == 0) ? norm3(fu_p[1] - fu_p[0])
                                 : ((k + 1 == kUrN) ? norm3(fu_p[kUrN - 1] - fu_p[kUrN - 2])
                                                    : norm3(fu_p[k + 1] - fu_p[k - 1]));
        const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
        const float ro = fu_r[static_cast<size_t>(k)];
        for (int s = 0; s <= kUH; ++s) {
          const float a = (kPi * static_cast<float>(s)) / static_cast<float>(kUH);
          const float ca = std::cos(a), sa = std::sin(a);
          fm_pts.push_back({fu_p[static_cast<size_t>(k)].x + ro * sa,
                            fu_p[static_cast<size_t>(k)].y + v_ap.y * (ro * ca),
                            fu_p[static_cast<size_t>(k)].z + v_ap.z * (ro * ca)});
          fm_ao.push_back(224u);
        }
      }
      for (int k = 0; k + 1 < kUrN; ++k) {
        const uint32_t rA = static_cast<uint32_t>(k * (kUH + 1));
        const uint32_t rB = static_cast<uint32_t>((k + 1) * (kUH + 1));
        for (int s = 0; s < kUH; ++s) {
          fm_tri.push_back(rA + static_cast<uint32_t>(s)); fm_tri.push_back(rA + static_cast<uint32_t>(s + 1)); fm_tri.push_back(rB + static_cast<uint32_t>(s + 1));
          fm_tri.push_back(rA + static_cast<uint32_t>(s)); fm_tri.push_back(rB + static_cast<uint32_t>(s + 1)); fm_tri.push_back(rB + static_cast<uint32_t>(s));
        }
      }
      const size_t nv_fm = fm_pts.size();
      append_submesh(out_mesh, fm_pts, fm_tri,
                     std::vector<uint8_t>(nv_fm, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)), fm_ao, j_pelv);

      // Open concave pink urethral mucosal lumen facing `-X` camera + thin anterior & posterior muscular cut walls!
      constexpr int kUS = 12;
      std::vector<V3> u_pts;
      std::vector<uint8_t> u_ao;
      std::vector<uint32_t> u_tri;
      for (int k = 0; k < kUrN; ++k) {
        const V3 tang = (k == 0) ? norm3(fu_p[1] - fu_p[0])
                                 : ((k + 1 == kUrN) ? norm3(fu_p[kUrN - 1] - fu_p[kUrN - 2])
                                                    : norm3(fu_p[k + 1] - fu_p[k - 1]));
        const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
        const float r_lum = fu_r[static_cast<size_t>(k)] * 0.62f;
        for (int s = 0; s <= kUS; ++s) {
          const float a = (kPi * static_cast<float>(s)) / static_cast<float>(kUS);
          const float ca = std::cos(a), sa = std::sin(a);
          u_pts.push_back({fu_p[static_cast<size_t>(k)].x - 0.00004f + r_lum * 0.85f * sa,
                           fu_p[static_cast<size_t>(k)].y + v_ap.y * (r_lum * ca),
                           fu_p[static_cast<size_t>(k)].z + v_ap.z * (r_lum * ca)});
          u_ao.push_back(static_cast<uint8_t>(std::clamp(234.0f - 118.0f * sa, 108.0f, 238.0f)));
        }
      }
      for (int k = 0; k + 1 < kUrN; ++k) {
        const uint32_t rA = static_cast<uint32_t>(k * (kUS + 1));
        const uint32_t rB = static_cast<uint32_t>((k + 1) * (kUS + 1));
        for (int s = 0; s < kUS; ++s) {
          u_tri.push_back(rA + static_cast<uint32_t>(s)); u_tri.push_back(rB + static_cast<uint32_t>(s)); u_tri.push_back(rB + static_cast<uint32_t>(s + 1));
          u_tri.push_back(rA + static_cast<uint32_t>(s)); u_tri.push_back(rB + static_cast<uint32_t>(s + 1)); u_tri.push_back(rA + static_cast<uint32_t>(s + 1));
        }
      }
      const size_t nv_u = u_pts.size();
      append_submesh(out_mesh, u_pts, u_tri,
                     std::vector<uint8_t>(nv_u, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)), u_ao, j_pelv);
    }

    // Paired Skene's Paraurethral Glands (tucked discreetly inside periurethral fascia) & Bartholin's (4 & 8 o'clock)!
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      if (sagittal_cutaway && sgn < 0.0f) continue;
      const V3 skene_c = fu_p[19] + V3{sgn * 0.0019f * scale_lin, 0.0f, -0.0016f * scale_lin};
      append_ellipsoid(out_mesh, skene_c,
                       V3{0.00115f * scale_lin, 0.0f, 0.0f}, V3{0.0f, 0.0016f * scale_lin, 0.0f}, V3{0.0f, 0.0f, 0.00095f * scale_lin},
                       8, 10, BoneMaterialKind::ReproductiveGlandularStroma, 224u, j_pelv);
      const V3 barth_c = vag_bot + V3{sgn * 0.0102f * scale_lin, 0.0068f * scale_lin, -0.0096f * scale_lin};
      append_ellipsoid(out_mesh, barth_c,
                       V3{0.0028f * scale_lin, 0.0f, 0.0f}, V3{0.0f, 0.0034f * scale_lin, 0.0f}, V3{0.0f, 0.0f, 0.0026f * scale_lin},
                       10, 12, BoneMaterialKind::ReproductiveGlandularStroma, 224u, j_pelv);
      std::vector<V3> bd_p(8);
      std::vector<float> bd_r(8, 0.00046f * scale_lin);
      const V3 bd_end = vag_bot + V3{sgn * 0.0056f * scale_lin, 0.0030f * scale_lin, -0.0022f * scale_lin};
      for (int k = 0; k < 8; ++k) {
        const float t = static_cast<float>(k) / 7.0f;
        bd_p[static_cast<size_t>(k)] = lerp3(barth_c, bd_end, t);
      }
      append_round_tube(out_mesh, bd_p, bd_r, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);
    }
  }

  // ============================================================================================
  // 2. Bilateral Adnexa: 110 mm 4-Zone Fallopian Tubes + Velvet Leaf-Petal Infundibulum +
  //    Follicular Ovaries + Unobstructed Ovary Cutaway + Contained Ligaments & Pelvic Vessels!
  // ============================================================================================
  auto sample_ut_spine = [&](float f_idx) -> V3 {
    return eval_ut_spine(std::clamp(f_idx / 71.0f, 0.0f, 1.0f));
  };
  auto sample_ut_rx = [&](float f_idx) -> float {
    const float u = std::clamp(f_idx / 71.0f, 0.0f, 1.0f);
    float rx = 0.0f, rya = 0.0f, ryp = 0.0f;
    eval_ut_radii(u, rx, rya, ryp);
    return rx;
  };

  const V3 cornu_mid   = sample_ut_spine(54.5f);  // u ~ 0.77 uterine cornu peak
  const V3 isth_mid    = sample_ut_spine(29.0f);  // u ~ 0.41 isthmus
  const V3 cervix_post = sample_ut_spine(22.0f);  // u ~ 0.31 posterior supravaginal cervix above Posterior Fornix!

  for (int side_i = 0; side_i < 2; ++side_i) {
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    if (sagittal_cutaway && sgn < 0.0f) continue;

    const V3 cornu = cornu_mid + V3{sgn * 0.020f * scale_lin, 0.001f * scale_lin, 0.0f};
    const V3 ovary_ctr{
        cervix_base.x + sgn * 0.0415f * scale_lin,
        cervix_base.y + 0.0415f * scale_lin,
        cervix_base.z + 0.0035f * scale_lin,
    };

    // 2A. 4-Zone Serpentine Fallopian Tube (`56x48`, 110 mm) w/ Continuous Scalloped Floral Infundibulum
    //     shifted cleanly +5.5 mm clear of Ovary (ZERO ovary-funnel collision, ZERO seam ring!)
    constexpr int kTubePts = 56;
    constexpr int kTubeSegs = 48;
    std::vector<V3> t_path(kTubePts);
    std::vector<float> t_rad(kTubePts);
    const V3 t_c0 = cornu;
    const V3 t_c1 = cornu + V3{sgn * 0.017f * scale_lin, +0.0105f * scale_lin, -0.002f * scale_lin};
    const V3 t_c2 = ovary_ctr + V3{sgn * 0.014f * scale_lin, +0.0215f * scale_lin, -0.005f * scale_lin};
    const V3 t_c3 = ovary_ctr + V3{sgn * 0.0135f * scale_lin, +0.0140f * scale_lin, -0.0145f * scale_lin};
    for (int k = 0; k < kTubePts; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(kTubePts - 1);
      const float u = 1.0f - t;
      const float amp_env = std::sin(kPi * std::clamp((t - 0.16f) / 0.72f, 0.0f, 1.0f));
      const V3 wiggle{
          sgn * 0.0014f * std::sin(kPi * 4.5f * t) * amp_env * scale_lin,
          0.0020f * std::sin(kPi * 5.0f * t) * amp_env * scale_lin,
          0.0016f * std::cos(kPi * 4.0f * t) * amp_env * scale_lin,
      };
      t_path[static_cast<size_t>(k)] =
          t_c0 * (u * u * u) + t_c1 * (3.0f * u * u * t) + t_c2 * (3.0f * u * t * t) + t_c3 * (t * t * t) + wiggle;
      const float sac = 1.0f + 0.050f * std::sin(kPi * 12.0f * t) * amp_env;
      t_rad[static_cast<size_t>(k)] =
          (0.0019f + 0.0021f * std::pow(t, 1.35f) +
           0.0024f * std::pow(std::max(0.0f, t - 0.70f) / 0.30f, 1.65f)) * sac * scale_lin;
    }
    V3 inf_u{0.0f, 1.0f, 0.0f}, inf_v{1.0f, 0.0f, 0.0f}, inf_t{0.0f, 0.0f, -1.0f};
    {
      std::vector<V3> pts;
      std::vector<uint8_t> ao_t;
      std::vector<uint32_t> tris;
      pts.reserve(static_cast<size_t>((kTubePts + 8) * kTubeSegs) + 2u);
      ao_t.reserve(static_cast<size_t>((kTubePts + 8) * kTubeSegs) + 2u);
      V3 prev_u{0.0f, 1.0f, 0.0f};
      for (int k = 0; k < kTubePts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kTubePts - 1);
        const V3 tang = (k == 0) ? norm3(t_path[1] - t_path[0])
                                 : ((k + 1 == kTubePts) ? norm3(t_path[kTubePts - 1] - t_path[kTubePts - 2])
                                                        : norm3(t_path[k + 1] - t_path[k - 1]));
        V3 u_ax = prev_u - tang * dot3(prev_u, tang);
        if (len3(u_ax) < 0.15f) u_ax = cross3(V3{0.0f, 0.0f, 1.0f}, tang);
        u_ax = norm3(u_ax);
        prev_u = u_ax;
        const V3 v_ax = norm3(cross3(tang, u_ax));
        if (k + 1 == kTubePts) { inf_u = u_ax; inf_v = v_ax; inf_t = tang; }
        const float flute_w = smoothstep01((t - 0.42f) / 0.58f);
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          const float flute = 1.0f + 0.075f * flute_w * std::cos(12.0f * ang);
          const float rr = t_rad[static_cast<size_t>(k)] * flute;
          pts.push_back(t_path[static_cast<size_t>(k)] + u_ax * (rr * std::cos(ang)) + v_ax * (rr * 0.94f * std::sin(ang)));
          ao_t.push_back(static_cast<uint8_t>(std::clamp(228.0f + 10.0f * (flute - 1.0f) * 14.0f, 190.0f, 242.0f)));
        }
      }
      // Smooth velvety floral bell turning softly into recessed dark Abdominal Ostium (ZERO lampshade pleats!)
      const float r_mouth = t_rad.back();
      for (int fk = 1; fk <= 8; ++fk) {
        const float lip_z = (fk <= 3)
            ? (0.0014f * std::sin(kPi * 0.5f * (static_cast<float>(fk) / 3.0f)))
            : (0.0014f - 0.0072f * ((static_cast<float>(fk - 3)) / 5.0f));
        const float rf = (fk <= 3)
            ? (r_mouth * (1.0f + 0.14f * std::sin(kPi * 0.5f * (static_cast<float>(fk) / 3.0f))))
            : (r_mouth * (1.14f - 0.90f * ((static_cast<float>(fk - 3)) / 5.0f)));
        const V3 ctr_f = t_path.back() + inf_t * (lip_z * scale_lin);
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          const float plica = 1.0f + (fk <= 3 ? 0.018f : 0.025f) * std::cos(14.0f * ang);
          pts.push_back(ctr_f + inf_u * (rf * plica * std::cos(ang)) + inf_v * (rf * plica * 0.94f * std::sin(ang)));
          const float ao_f = (fk <= 3) ? 228.0f : (214.0f - 114.0f * (static_cast<float>(fk - 3) / 5.0f));
          ao_t.push_back(static_cast<uint8_t>(std::clamp(ao_f + 5.0f * std::cos(14.0f * ang), 98.0f, 234.0f)));
        }
      }
      const int total_rings = kTubePts + 8;
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(t_path.front()); ao_t.push_back(210u);
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(t_path.back() - inf_t * (0.0064f * scale_lin)); ao_t.push_back(94u);
      for (int k = 0; k + 1 < total_rings; ++k) {
        const uint32_t rA = static_cast<uint32_t>(k * kTubeSegs);
        const uint32_t rB = static_cast<uint32_t>((k + 1) * kTubeSegs);
        for (int s = 0; s < kTubeSegs; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kTubeSegs);
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
        }
      }
      const uint32_t last_r = static_cast<uint32_t>((total_rings - 1) * kTubeSegs);
      for (int s = 0; s < kTubeSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kTubeSegs);
        tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
        tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
      }
      const size_t nv = pts.size();
      append_submesh(out_mesh, pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)), ao_t, j_pelv);
    }

    // 2B. 20 Organically Varied Ruffled Mucosal Fimbrial Fronds around the Infundibulum (authentic laparoscopic
    //     irregularity: varied lengths 5.2..11.8 mm, widths, undulating curls & ovarian-facing length bias!)
    const V3 infund = t_path.back() + inf_t * (0.0002f * scale_lin);
    const float r_rim = t_rad.back() * 0.90f;
    const V3 fimb_dir = norm3(ovary_ctr - infund);
    for (int f = 0; f < 20; ++f) {
      const float ff = static_cast<float>(f);
      const float ang = (2.0f * kPi * ff) / 20.0f + 0.11f * std::sin(ff * 2.3f + 0.4f) + 0.06f * std::cos(ff * 3.7f);
      const V3 rad = norm3(inf_u * std::cos(ang) + inf_v * (0.94f * std::sin(ang)));
      const V3 tan_f = norm3(inf_u * (-std::sin(ang)) + inf_v * std::cos(ang));
      const V3 root_p = infund + rad * r_rim;
      const float ov_bias = std::max(0.0f, dot3(rad, fimb_dir));
      const float len_var = (0.0056f + 0.0036f * ov_bias + 0.0018f * std::sin(ff * 1.93f + 0.6f) +
                             0.0011f * std::cos(ff * 3.17f)) * scale_lin;
      const float curl_k = 0.50f + 0.42f * (0.5f + 0.5f * std::sin(ff * 2.71f + 1.1f));
      const float flare_a = (0.0009f + 0.0015f * (0.5f + 0.5f * std::cos(ff * 2.13f))) * scale_lin;
      const float wave_a  = (0.00050f + 0.00065f * std::sin(ff * 3.41f)) * scale_lin;
      const float w_var   = 0.72f + 0.44f * (0.5f + 0.5f * std::sin(ff * 1.73f + 0.8f));
      const float twist_a = 0.42f * std::sin(ff * 2.53f + 0.3f);
      constexpr int kFP = 12, kFS = 10;
      std::vector<V3> pts_f;
      std::vector<uint8_t> ao_f;
      std::vector<uint32_t> tri_f;
      std::vector<V3> ctr_f(kFP);
      for (int j = 0; j < kFP; ++j) {
        const float tfm = static_cast<float>(j) / static_cast<float>(kFP - 1);
        const float flare = flare_a * std::sin(kPi * 0.72f * tfm) + 0.00045f * tfm * scale_lin;
        const float wave  = wave_a * std::sin(kPi * 1.85f * tfm + ff * 1.4f) * tfm;
        const V3 dir_bl = norm3(lerp3(inf_t, fimb_dir, smoothstep01(tfm / 0.76f) * curl_k));
        ctr_f[static_cast<size_t>(j)] = root_p + dir_bl * (len_var * tfm) + rad * flare + tan_f * wave;
      }
      for (int j = 0; j < kFP; ++j) {
        const float tfm = static_cast<float>(j) / static_cast<float>(kFP - 1);
        const V3 tg = (j == 0) ? norm3(ctr_f[1] - ctr_f[0])
                               : ((j + 1 == kFP) ? norm3(ctr_f[kFP - 1] - ctr_f[kFP - 2]) : norm3(ctr_f[j + 1] - ctr_f[j - 1]));
        const V3 u_raw = norm3(tan_f - tg * dot3(tan_f, tg));
        const V3 v_raw = norm3(cross3(tg, u_raw));
        const float tw = twist_a * tfm;
        const V3 u_leaf = u_raw * std::cos(tw) + v_raw * std::sin(tw);
        const V3 v_leaf = v_raw * std::cos(tw) - u_raw * std::sin(tw);
        const float tip_r = (tfm > 0.70f) ? std::sqrt(std::max(0.14f, 1.0f - std::pow((tfm - 0.70f) / 0.30f, 2.0f))) : 1.0f;
        const float ruff = 1.0f + 0.14f * std::sin(kPi * 2.5f * tfm + ff);
        const float w_leaf = (0.00084f * w_var * ruff * (0.68f + 0.38f * std::sin(kPi * tfm))) * tip_r * scale_lin;
        const float h_leaf = 0.00026f * tip_r * scale_lin;
        for (int s = 0; s < kFS; ++s) {
          const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kFS);
          pts_f.push_back(ctr_f[static_cast<size_t>(j)] + u_leaf * (w_leaf * std::cos(a)) + v_leaf * (h_leaf * std::sin(a)));
          ao_f.push_back(static_cast<uint8_t>(std::clamp(218.0f + 12.0f * std::sin(a), 196.0f, 232.0f)));
        }
      }
      const V3 t_end = norm3(ctr_f[kFP - 1] - ctr_f[kFP - 2]);
      const uint32_t c0 = static_cast<uint32_t>(pts_f.size());
      pts_f.push_back(ctr_f.front()); ao_f.push_back(200u);
      const uint32_t c1 = static_cast<uint32_t>(pts_f.size());
      pts_f.push_back(ctr_f.back() + t_end * (0.00022f * scale_lin)); ao_f.push_back(224u);
      for (int j = 0; j + 1 < kFP; ++j) {
        const uint32_t rA = static_cast<uint32_t>(j * kFS);
        const uint32_t rB = static_cast<uint32_t>((j + 1) * kFS);
        for (int s = 0; s < kFS; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kFS);
          tri_f.push_back(rA + static_cast<uint32_t>(s)); tri_f.push_back(rA + sn); tri_f.push_back(rB + sn);
          tri_f.push_back(rA + static_cast<uint32_t>(s)); tri_f.push_back(rB + sn); tri_f.push_back(rB + static_cast<uint32_t>(s));
        }
      }
      const uint32_t last_r = static_cast<uint32_t>((kFP - 1) * kFS);
      for (int s = 0; s < kFS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kFS);
        tri_f.push_back(c0); tri_f.push_back(sn); tri_f.push_back(static_cast<uint32_t>(s));
        tri_f.push_back(c1); tri_f.push_back(last_r + static_cast<uint32_t>(s)); tri_f.push_back(last_r + sn);
      }
      const size_t nvf = pts_f.size();
      append_submesh(out_mesh, pts_f, tri_f,
                     std::vector<uint8_t>(nvf, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)), ao_f, j_pelv);
    }

    const V3 ox = norm3(V3{sgn * 0.55f, -0.62f, -0.56f}) * (0.0172f * ovary_scale_lin);  // 34.4 mm length
    const V3 oy = norm3(V3{sgn * 0.45f,  0.78f, -0.43f}) * (0.0094f * ovary_scale_lin);  // 18.8 mm width
    {
      // Broad ruffled rim-anchored Fimbria Ovarica draping seamlessly from the ovarian-facing infundibular rim onto the ovary!
      const V3 rim_ov = norm3(fimb_dir - inf_t * dot3(fimb_dir, inf_t));
      const V3 fo0 = infund + rim_ov * r_rim;
      const V3 fo2 = ovary_ctr + ox * 0.34f + oy * 0.88f;
      const V3 fo1 = lerp3(fo0, fo2, 0.48f) + rim_ov * (0.0018f * scale_lin) + V3{0.0f, 0.0018f * scale_lin, -0.0012f * scale_lin};
      const std::vector<V3> fo_p = resample_catmull_rom({fo0, fo1, fo2}, 16);
      std::vector<float> fo_rx(16), fo_ry(16);
      for (int k = 0; k < 16; ++k) {
        const float t = static_cast<float>(k) / 15.0f;
        const float ruff = 1.0f + 0.16f * std::sin(kPi * 3.0f * t);
        const float tap = (1.0f - 0.42f * t) * ((t > 0.74f) ? std::sqrt(std::max(0.16f, 1.0f - std::pow((t - 0.74f) / 0.26f, 2.0f))) : 1.0f);
        fo_rx[static_cast<size_t>(k)] = 0.00095f * ruff * tap * scale_lin;
        fo_ry[static_cast<size_t>(k)] = 0.00032f * tap * scale_lin;
      }
      append_smooth_tube(out_mesh, fo_p, fo_rx, fo_ry, 10, BoneMaterialKind::ReproductiveMucosa, 226u, j_pelv);
    }

    // 2C. Sub-Millimeter Follicular Ovary (36x48) + Hemisected Ovarian Histology Cutaway in Cutaway mode!
    // Orient right-handed basis (ex_ov = 34.4 mm length, ez_ov = 18.8 mm width, ey_ov = 12.8 mm thickness)
    // so longitudinal hemisection exposes the broad 34.4 x 18.8 mm cortex/medulla/follicle face cleanly!
    const V3 ey_ov = norm3(cross3(oy, ox)) * (0.0064f * ovary_scale_lin);
    append_follicular_ovary(out_mesh, ovary_ctr, ox, ey_ov, oy, cycle_day, age_u, sgn, sagittal_cutaway, j_pelv);

    // 2D. Silky Translucent Organic Peritoneal Broad Ligament (`180` Mesometrium + Mesosalpinx + Mesovarium)
    //     anchored strictly behind the mesovarian hilum so BOTH intact f03 & cutaway f07 stay 100% unobstructed!
    {
      constexpr int kBmU = 24, kBmV = 16;
      std::vector<V3> bm_grid(static_cast<size_t>(kBmU * kBmV));
      const float lat_reach = sagittal_cutaway ? 0.028f : 0.039f;
      for (int iu = 0; iu < kBmU; ++iu) {
        const float tu = static_cast<float>(iu) / static_cast<float>(kBmU - 1);
        const float f_idx = 18.0f + tu * 36.0f;
        const V3 sp_u = sample_ut_spine(f_idx);
        const float rx_u = sample_ut_rx(f_idx);
        const V3 med_pt = sp_u + V3{sgn * (rx_u * 0.86f), 0.0f, -0.0032f * scale_lin};
        const float curve_w = 0.84f + 0.18f * std::sin(kPi * tu) - 0.06f * (1.0f - tu);
        const V3 lat_pt{
            cervix_base.x + sgn * (lat_reach * curve_w) * scale_lin,
            sp_u.y - (0.004f * (1.0f - tu)) * scale_lin,
            sp_u.z - (0.012f * (0.45f + 0.55f * tu)) * scale_lin,
        };
        for (int iv = 0; iv < kBmV; ++iv) {
          const float tv = static_cast<float>(iv) / static_cast<float>(kBmV - 1);
          const float drape_y = -0.0030f * std::sin(kPi * tv) * (1.0f - 0.35f * tu) * scale_lin;
          const float drape_z = -0.0022f * std::sin(kPi * tv) * std::sin(kPi * tu) * scale_lin;
          bm_grid[static_cast<size_t>(iu * kBmV + iv)] = lerp3(med_pt, lat_pt, tv) + V3{0.0f, drape_y, drape_z};
        }
      }
      append_bilaminar_peritoneal_sheet(out_mesh, bm_grid, kBmU, kBmV, 0.00042f * scale_lin,
                                        BoneMaterialKind::ReproductivePeritonealFold, 232u, j_pelv);

      // Mesosalpinx: delicate 0.26 mm peritoneal veil anchored strictly behind the mesovarian hilum (`+ey_ov`
      // is posterior to the `-ey_ov` cutaway face -> ZERO sheet crossing over the ovary cutaway in f07!)
      constexpr int kMsU = 20, kMsV = 10;
      std::vector<V3> ms_grid(static_cast<size_t>(kMsU * kMsV));
      const V3 hilum_back = ey_ov * (sagittal_cutaway ? 1.25f : 0.80f);
      const V3 ov_med_h = ovary_ctr - ox * 0.65f - oy * 0.38f + hilum_back;
      const V3 ov_lat_h = ovary_ctr + ox * 0.34f - oy * 0.32f + hilum_back;
      const int tube_stop = sagittal_cutaway ? (kTubePts - 18) : (kTubePts - 14);
      for (int iu = 0; iu < kMsU; ++iu) {
        const float tu = static_cast<float>(iu) / static_cast<float>(kMsU - 1);
        const float fk = tu * static_cast<float>(tube_stop);
        const int k0 = std::clamp(static_cast<int>(fk), 0, kTubePts - 2);
        const V3 top_p = lerp3(t_path[static_cast<size_t>(k0)], t_path[static_cast<size_t>(k0 + 1)], fk - static_cast<float>(k0))
                       + V3{0.0f, -t_rad[static_cast<size_t>(k0)] * 0.65f, 0.0f}
                       + (sagittal_cutaway ? (ey_ov * (0.65f * tu)) : V3{0.0f, 0.0f, 0.0f});
        const V3 bot_p = (tu < 0.38f)
            ? lerp3(cornu + V3{0.0f, -0.0045f * scale_lin, -0.0035f * scale_lin}, ov_med_h, tu / 0.38f)
            : lerp3(ov_med_h, ov_lat_h, (tu - 0.38f) / 0.62f);
        for (int iv = 0; iv < kMsV; ++iv) {
          const float tv = static_cast<float>(iv) / static_cast<float>(kMsV - 1);
          ms_grid[static_cast<size_t>(iu * kMsV + iv)] =
              lerp3(top_p, bot_p, tv) + V3{0.0f, 0.0f, -0.0012f * std::sin(kPi * tv) * scale_lin};
        }
      }
      append_bilaminar_peritoneal_sheet(out_mesh, ms_grid, kMsU, kMsV, 0.00026f * scale_lin,
                                        BoneMaterialKind::ReproductivePeritonealFold, 236u, j_pelv);

      // Epoophoron (Organ of Rosenmuller): longitudinal Gartner duct + 7 transverse mesonephric tubules (0.35 mm)!
      std::vector<V3> gart_p(8);
      std::vector<float> gart_r(8, 0.00034f * scale_lin);
      for (int e = 0; e < 8; ++e) {
        const int iu = 6 + e;
        const V3 mp = ms_grid[static_cast<size_t>(iu * kMsV + 3)] + V3{0.0f, 0.0f, -0.00030f * scale_lin};
        gart_p[static_cast<size_t>(e)] = mp;
        if (e < 7) {
          const V3 tp = ms_grid[static_cast<size_t>(iu * kMsV + 8)] + V3{0.0f, 0.0f, -0.00030f * scale_lin};
          append_round_tube(out_mesh, {mp, lerp3(mp, tp, 0.5f), tp},
                            {0.00028f * scale_lin, 0.00026f * scale_lin, 0.00022f * scale_lin},
                            6, BoneMaterialKind::ReproductivePeritonealFold, 240u, j_pelv);
        }
      }
      append_round_tube(out_mesh, gart_p, gart_r, 6, BoneMaterialKind::ReproductivePeritonealFold, 242u, j_pelv);
    }

    // 2E. Proper Ovarian Ligament + Subtle Integrated Cardinal Band + Soft Flattened Round & Uterosacral Folds!
    const V3 ov_med = ovary_ctr - ox * 0.78f;
    {
      std::vector<V3> ovl_p(14);
      std::vector<float> ovl_r(14, 0.00135f * scale_lin);
      const V3 ovl0 = cornu + V3{-sgn * 0.003f * scale_lin, -0.004f * scale_lin, -0.004f * scale_lin};
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        ovl_p[static_cast<size_t>(k)] = lerp3(ovl0, ov_med, t) +
            V3{0.0f, -0.0024f * std::sin(kPi * t) * scale_lin, -0.0024f * std::sin(kPi * t) * scale_lin};
      }
      append_round_tube(out_mesh, ovl_p, ovl_r, 10, BoneMaterialKind::ReproductivePeritonealFold, 226u, j_pelv);
    }
    // Subtle Cardinal (Mackenrodt) Ligament thickening tucked strictly INSIDE Broad Ligament base (ZERO lateral stub!)
    {
      std::vector<V3> cp(18);
      std::vector<float> crx(18), cry(18);
      const V3 c_orig = isth_mid + V3{sgn * 0.009f * scale_lin, -0.0046f * scale_lin, -0.0042f * scale_lin};
      const V3 c_ins{cervix_base.x + sgn * (sagittal_cutaway ? 0.023f : 0.030f) * scale_lin,
                     c_orig.y - 0.0022f * scale_lin, c_orig.z - 0.0058f * scale_lin};
      for (int k = 0; k < 18; ++k) {
        const float t = static_cast<float>(k) / 17.0f;
        cp[static_cast<size_t>(k)] = lerp3(c_orig, c_ins, t) + V3{0.0f, -0.0012f * std::sin(kPi * t) * scale_lin, 0.0f};
        const float tip_s = std::sqrt(std::max(0.06f, 1.0f - std::pow(t, 2.5f)));
        crx[static_cast<size_t>(k)] = 0.0018f * tip_s * scale_lin;
        cry[static_cast<size_t>(k)] = 0.00070f * tip_s * scale_lin;
      }
      append_smooth_tube(out_mesh, cp, crx, cry, 12, BoneMaterialKind::ReproductivePeritonealFold, 218u, j_pelv);
    }
    // Slender organically draped Round Ligament & Posterior Peritoneal Uterosacral Folds (ZERO stiff tusks/horns!)
    if (!sagittal_cutaway) {
      std::vector<V3> rdl_p(26);
      std::vector<float> rdl_rx(26), rdl_ry(26);
      const V3 rdl0 = cornu + V3{-sgn * 0.003f * scale_lin, -0.002f * scale_lin, +0.003f * scale_lin};
      const V3 rdl_c1 = cornu + V3{sgn * 0.015f * scale_lin, +0.002f * scale_lin, +0.006f * scale_lin};
      const V3 rdl_c2{cervix_base.x + sgn * 0.036f * scale_lin,
                      pf.valid ? (pf.sym_top_y + 0.049f * scale_lin) : (cervix_base.y + 0.045f * scale_lin),
                      pf.valid ? (pf.sym_post_z - 0.013f * scale_lin) : (cornu.z + 0.010f * scale_lin)};
      const V3 rdl_end{cervix_base.x + sgn * 0.040f * scale_lin,
                       pf.valid ? (pf.sym_top_y + 0.041f * scale_lin) : (cervix_base.y + 0.037f * scale_lin),
                       pf.valid ? (pf.sym_post_z - 0.009f * scale_lin) : (cornu.z + 0.012f * scale_lin)};
      for (int k = 0; k < 26; ++k) {
        const float t = static_cast<float>(k) / 25.0f;
        const float u = 1.0f - t;
        rdl_p[static_cast<size_t>(k)] =
            rdl0 * (u * u * u) + rdl_c1 * (3.0f * u * u * t) + rdl_c2 * (3.0f * u * t * t) + rdl_end * (t * t * t);
        const float tap = (1.0f - 0.30f * t * t) * std::sqrt(std::max(0.28f, 1.0f - std::pow(t, 4.0f)));
        rdl_rx[static_cast<size_t>(k)] = 0.00115f * tap * scale_lin;
        rdl_ry[static_cast<size_t>(k)] = 0.00055f * tap * scale_lin;
      }
      append_smooth_tube(out_mesh, rdl_p, rdl_rx, rdl_ry, 12, BoneMaterialKind::ReproductivePeritonealFold, 226u, j_pelv);

      std::vector<V3> usl_p(26);
      std::vector<float> usl_rx(26), usl_ry(26);
      const V3 usl0 = cervix_post + V3{sgn * 0.0090f * scale_lin, 0.001f * scale_lin, -0.0055f * scale_lin};
      const V3 usl_end{cervix_base.x + sgn * 0.017f * scale_lin, cervix_base.y + 0.032f * scale_lin,
                       pf.valid ? (pf.sac_hollow_z + 0.015f * scale_lin) : (cervix_base.z - 0.030f * scale_lin)};
      for (int k = 0; k < 26; ++k) {
        const float t = static_cast<float>(k) / 25.0f;
        usl_p[static_cast<size_t>(k)] = lerp3(usl0, usl_end, t) +
            V3{sgn * 0.010f * std::sin(kPi * t) * scale_lin, -0.0015f * std::sin(kPi * t) * scale_lin, 0.0f};
        const float flare = (1.0f + 0.18f * std::exp(-t * 4.5f) - 0.34f * t * t) *
                            std::sqrt(std::max(0.28f, 1.0f - std::pow(t, 4.0f)));
        usl_rx[static_cast<size_t>(k)] = 0.00068f * flare * scale_lin;
        usl_ry[static_cast<size_t>(k)] = 0.00150f * flare * scale_lin;
      }
      append_smooth_tube(out_mesh, usl_p, usl_rx, usl_ry, 12, BoneMaterialKind::ReproductivePeritonealFold, 222u, j_pelv);
    }

    // 2F. 8-Coil Corkscrew Uterine Artery + Uterovaginal Venous Plexus (tucked strictly inside Broad Ligament!)
    //     + Ovarian Artery & 4-Vein Pampiniform Plexus + Posterior-Hilum Tubo-Ovarian Arcade!
    {
      constexpr int kUaPts = 64;
      std::vector<V3> ua_p(kUaPts), uv_p(kUaPts);
      std::vector<float> ua_r(kUaPts), uv_r(kUaPts);
      const V3 ua_lat{cervix_base.x + sgn * (sagittal_cutaway ? 0.024f : 0.031f) * scale_lin,
                      isth_mid.y - 0.0028f * scale_lin, isth_mid.z - 0.0020f * scale_lin};
      for (int k = 0; k < kUaPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kUaPts - 1);
        const float root_tap = std::sqrt(std::max(0.18f, smoothstep01(t / 0.10f)));
        if (t < 0.26f) {
          const float tt = t / 0.26f;
          const V3 bp = lerp3(ua_lat, isth_mid + V3{sgn * 0.0125f * scale_lin, 0.0f, +0.0010f * scale_lin}, tt);
          ua_p[static_cast<size_t>(k)] = bp + V3{0.0f, 0.0008f * std::sin(kPi * 3.0f * tt) * scale_lin, +0.0009f * scale_lin};
          uv_p[static_cast<size_t>(k)] = bp + V3{0.0f, -0.0016f * scale_lin, -0.0004f * scale_lin};
        } else {
          const float ta = (t - 0.26f) / 0.74f;
          const float f_idx = 27.0f + ta * 28.0f;
          const V3 sp = sample_ut_spine(f_idx);
          const float rx_u = sample_ut_rx(f_idx);
          const float helix = ta * kPi * 16.0f;
          const float h_r = 0.00130f * scale_lin;
          ua_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0015f * scale_lin + std::cos(helix) * h_r * 0.65f),
              std::sin(helix) * h_r * 0.45f,
              +0.0020f * scale_lin + std::sin(helix) * h_r * 0.50f,
          };
          uv_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0029f * scale_lin),
              -0.0007f * scale_lin,
              +0.0003f * scale_lin + std::cos(helix * 0.5f) * 0.0008f * scale_lin,
          };
        }
        ua_r[static_cast<size_t>(k)] = (0.00100f - 0.00022f * t) * root_tap * scale_lin;
        uv_r[static_cast<size_t>(k)] = (0.00116f - 0.00018f * t) * root_tap * scale_lin;
      }
      append_round_tube(out_mesh, ua_p, ua_r, 8, BoneMaterialKind::SystemicArtery, 232u, j_pelv);
      append_round_tube(out_mesh, uv_p, uv_r, 8, BoneMaterialKind::SystemicVein,   224u, j_pelv);

      // Ovarian Artery + 4-Strand Ovarian Pampiniform Venous Plexus cleanly entering posterior mesovarian hilum!
      constexpr int kOvN = 24;
      const V3 hilum = ovary_ctr + V3{sgn * 0.003f * scale_lin, 0.004f * scale_lin, 0.001f * scale_lin} +
                       (sagittal_cutaway ? (ey_ov * 1.15f) : V3{0.0f, 0.0f, 0.0f});
      const V3 brim_top{cervix_base.x + sgn * 0.049f * scale_lin, cervix_base.y + 0.077f * scale_lin, cervix_base.z - 0.012f * scale_lin};
      std::vector<V3> oa_p(kOvN);
      std::vector<float> oa_r(kOvN);
      for (int k = 0; k < kOvN; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kOvN - 1);
        const float top_t = std::sqrt(std::max(0.24f, smoothstep01((1.0f - t) / 0.14f)));
        const V3 cp = lerp3(hilum, brim_top, t) + V3{sgn * 0.004f * std::sin(kPi * t) * scale_lin, 0.0f, -0.004f * std::sin(kPi * t) * scale_lin};
        oa_p[static_cast<size_t>(k)] = cp + V3{std::sin(t * kPi * 7.0f) * 0.00085f * (1.0f - 0.7f * t) * scale_lin, 0.0f,
                                               std::cos(t * kPi * 7.0f) * 0.00085f * (1.0f - 0.7f * t) * scale_lin};
        oa_r[static_cast<size_t>(k)] = 0.00080f * top_t * scale_lin;
      }
      append_round_tube(out_mesh, oa_p, oa_r, 8, BoneMaterialKind::SystemicArtery, 230u, j_pelv);
      for (int pv = 0; pv < 4; ++pv) {
        const float ph = (0.5f * kPi) * static_cast<float>(pv);
        std::vector<V3> ov_p(kOvN);
        std::vector<float> ov_r(kOvN);
        for (int k = 0; k < kOvN; ++k) {
          const float t = static_cast<float>(k) / static_cast<float>(kOvN - 1);
          const float top_t = std::sqrt(std::max(0.55f, smoothstep01((1.0f - t) / 0.12f)));
          const V3 cp = lerp3(hilum, brim_top, t) + V3{sgn * 0.004f * std::sin(kPi * t) * scale_lin, 0.0f, -0.004f * std::sin(kPi * t) * scale_lin};
          const float tw_env = 1.0f - smoothstep01((t - 0.65f) / 0.35f);
          const float sp_r = (0.00145f - 0.00055f * t) * scale_lin;
          ov_p[static_cast<size_t>(k)] = cp + V3{std::cos(ph + t * kPi * 2.4f * tw_env) * sp_r, 0.0008f * scale_lin,
                                                 -0.0012f * scale_lin + std::sin(ph + t * kPi * 2.4f * tw_env) * sp_r};
          ov_r[static_cast<size_t>(k)] = 0.00056f * top_t * scale_lin;
        }
        append_round_tube(out_mesh, ov_p, ov_r, 8, BoneMaterialKind::SystemicVein, 222u, j_pelv);
      }

      // Tubo-Ovarian Anastomotic Arterial Arcade routed cleanly behind mesovarian hilum (ZERO front V-elbow in f07!)
      std::vector<V3> anast_p(14);
      std::vector<float> anast_r(14, 0.00060f * scale_lin);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        anast_p[static_cast<size_t>(k)] = lerp3(ua_p.back(), hilum, t) +
            V3{0.0f, 0.0032f * std::sin(kPi * t) * scale_lin, -0.0022f * std::sin(kPi * t) * scale_lin};
      }
      append_round_tube(out_mesh, anast_p, anast_r, 6, BoneMaterialKind::SystemicArtery, 228u, j_pelv);
    }
  }
#else
  (void)out_mesh; (void)cervix_base_in; (void)pf; (void)scale_lin; (void)ovary_scale_lin;
  (void)cycle_day; (void)age_u; (void)sagittal_cutaway; (void)j_pelv;
#endif
}

void build_male_reproductive_submm(
    ProceduralBoneMesh& out_mesh,
    const float prost_ctr_in[3],
    const PelvicReproFrame& pf,
    float bph_s,
    float h_scale,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
#if BS_EDITION_FULL
  const V3 prost_ctr{prost_ctr_in[0], prost_ctr_in[1], prost_ctr_in[2]};

  // ============================================================================================
  // 1. High-Resolution Myers/McNeal Sculpted Chestnut Prostate (`56x68` = 7,616 tris!)
  //    Anterior commissural facet, superoposterior ejaculatory base indentation, deep Posterior
  //    Median Sulcus, Myers' anterior apical notch & Berry BPH (25y -> 85y)!
  // ============================================================================================
  constexpr int kLat = 56;
  constexpr int kLonFull = 68;
  const int kLonUse = sagittal_cutaway ? (kLonFull / 2 + 1) : kLonFull;

  const float rx_base = 0.0198f * bph_s * h_scale;
  const float ry_base = 0.0158f * bph_s * h_scale;
  const float rz_base = 0.0144f * bph_s * h_scale;

  auto eval_prostate_pt = [&](float phi, float theta, uint8_t& out_ao) -> V3 {
    const float cp = std::cos(phi), sp = std::sin(phi);
    const float ct = std::cos(theta), st = std::sin(theta);
    const float u_up = std::clamp(0.5f * (sp + 1.0f), 0.0f, 1.0f);

    const float cone = 0.72f + 0.42f * std::pow(u_up, 0.85f) - 0.14f * std::pow(u_up, 3.2f);
    // C2-smooth superior base flattening + superoposterior ejaculatory base notch + Berry BPH median lobe!
    const float sf_w = smoothstep01((sp - 0.35f) / 0.65f);
    float y_mod = sp - 0.075f * sf_w * (sp - 0.35f);
    const float post_w = std::max(0.0f, -ct);
    const float ant_w  = std::max(0.0f, ct);
    // Superoposterior ejaculatory duct entry dimple at base
    const float ej_notch = std::pow(post_w, 2.5f) * std::exp(-(st * st) / 0.14f) * sf_w;
    y_mod -= 0.07f * ej_notch;
    if (age_u > 0.12f) {
      const float med_lobe = std::exp(-(st * st) / 0.24f) * std::max(0.0f, -ct * 0.85f + 0.15f) * cp;
      y_mod += 0.15f * age_u * med_lobe * sf_w;
    }

    // Distinct Posterior Median Sulcus + Smooth Anterior Commissural Flattening (NO sharp anterior notch!)
    const float sulcus = std::pow(post_w, 2.2f) * std::exp(-(st * st) / 0.055f) * cp;
    const float ant_flat = 0.07f * std::pow(ant_w, 2.6f) * cp;
    const float apical_notch = 0.025f * std::pow(ant_w, 3.0f) * smoothstep01((-sp - 0.44f) / 0.50f) * cp;
    const float lat_lobe = std::pow(std::fabs(st), 1.4f) * (0.068f + 0.068f * age_u) * cp;
    const float lob = (0.010f + 0.014f * age_u) *
                      (std::sin(theta * 5.0f + phi * 4.0f) * 0.55f + std::cos(theta * 8.0f - phi * 6.0f) * 0.45f) * cp;

    const float px = (st * cp) * rx_base * cone * (1.0f + lat_lobe + lob);
    const float py = y_mod * ry_base * (1.0f + 0.32f * lob);
    const float pz = (ct * cp) * rz_base * cone * (1.0f - 0.22f * sulcus - ant_flat - apical_notch + lob);

    const float ao_f = std::clamp(232.0f - 50.0f * sulcus - 22.0f * ej_notch + lob * 180.0f - 16.0f * std::max(0.0f, -sp), 165.0f, 244.0f);
    out_ao = static_cast<uint8_t>(ao_f);
    return prost_ctr + V3{px, py, pz};
  };

  {
    std::vector<V3> pts;
    std::vector<uint8_t> ao_p;
    std::vector<uint32_t> tris;
    pts.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
    ao_p.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
    for (int ir = 0; ir <= kLat; ++ir) {
      const float phi = -0.5f * kPi + kPi * (static_cast<float>(ir) / static_cast<float>(kLat));
      for (int is = 0; is < kLonUse; ++is) {
        const float theta = sagittal_cutaway
            ? (kPi * static_cast<float>(is) / static_cast<float>(kLonUse - 1))
            : (2.0f * kPi * static_cast<float>(is) / static_cast<float>(kLonFull));
        uint8_t av = 230u;
        pts.push_back(eval_prostate_pt(phi, theta, av));
        ao_p.push_back(av);
      }
    }
    const int segs = sagittal_cutaway ? (kLonUse - 1) : kLonFull;
    for (int ir = 0; ir < kLat; ++ir) {
      const uint32_t rA = static_cast<uint32_t>(ir * kLonUse);
      const uint32_t rB = static_cast<uint32_t>((ir + 1) * kLonUse);
      for (int is = 0; is < segs; ++is) {
        const uint32_t s0 = static_cast<uint32_t>(is);
        const uint32_t s1 = static_cast<uint32_t>(sagittal_cutaway ? (is + 1) : ((is + 1) % kLonFull));
        tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
        tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
      }
    }
    const size_t nv = pts.size();
    append_submesh(out_mesh, pts, tris,
                   std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                   ao_p, j_pelv);

    // True Boundary-Aligned Vector-Crisp 4-Zone McNeal Mid-Sagittal Prostate Cutaway:
    //   1. Smooth 5-col base plane: Capsule Rim (`173`) | Anterior Fibromuscular Stroma (`172`) |
    //      Peripheral Zone Stroma (`178`) | Posterior Capsule Rim (`173`) — ZERO sawtooth teeth!
    //   2. Dedicated boundary-aligned Concentric Oval Transition Zone (`178`) + Crisp Curved Dark
    //      Surgical Capsule Ring (`177`) + subtle low-relief BPH lobules — ZERO shark-teeth, ZERO diagonal streak!
    //   3. Dedicated boundary-aligned Smooth Conical Central Zone (`177`) around Ejaculatory Duct!
    //   4. Boundary-aligned Smooth 35-deg Concave Prostatic Urethra Channel + Verumontanum + Utricle +
    //      Oblique 16 mm Ejaculatory Duct Channel — ZERO jagged triangle edges!
    if (sagittal_cutaway) {
      const uint8_t m_afms = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
      const uint8_t m_tzpz = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGlandularStroma);
      const uint8_t m_czsc = static_cast<uint8_t>(BoneMaterialKind::ReproductiveJunctionalZone);
      const uint8_t m_caps = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad);
      const uint8_t m_muc  = static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa);

      // 1. Base Boundary-Aligned Cut Plane (`56x5`: Capsule -> AFMS -> PZ Stroma -> Posterior Capsule)
      {
        constexpr int kBCols = 5;
        std::vector<V3> bp;
        std::vector<uint8_t> bm, ba;
        std::vector<uint32_t> bt;
        const uint8_t brow[kBCols] = {m_caps, m_caps, m_afms, m_tzpz, m_caps};
        const uint8_t arow[kBCols] = {240u, 234u, 222u, 228u, 236u};
        for (int ir = 0; ir <= kLat; ++ir) {
          const float v = static_cast<float>(ir) / static_cast<float>(kLat);
          const V3 p_ant = pts[static_cast<size_t>(ir * kLonUse)];
          const V3 p_post = pts[static_cast<size_t>(ir * kLonUse + (kLonUse - 1))];
          const float f_af = 0.16f + 0.06f * (1.0f - v);
          const float fr[kBCols] = {0.0f, 0.045f, f_af, 0.955f, 1.0f};
          for (int c = 0; c < kBCols; ++c) {
            bp.push_back(lerp3(p_ant, p_post, fr[c]));
            bm.push_back(brow[c]);
            ba.push_back(arow[c]);
          }
        }
        for (int ir = 0; ir < kLat; ++ir) {
          for (int b = 0; b < kBCols - 1; ++b) {
            const uint32_t a = static_cast<uint32_t>(ir * kBCols + b);
            const uint32_t bb = a + 1u;
            const uint32_t c = static_cast<uint32_t>((ir + 1) * kBCols + b);
            const uint32_t d = c + 1u;
            bt.push_back(a); bt.push_back(c); bt.push_back(d);
            bt.push_back(a); bt.push_back(d); bt.push_back(bb);
          }
        }
        append_submesh(out_mesh, bp, bt, bm, ba, j_pelv);
      }

      // Helper to evaluate prostate sagittal point at `(v in [0,1], f in [0,1])` strictly inside contour
      auto sample_sag = [&](float v, float f) -> V3 {
        const float vc = std::clamp(v, 0.04f, 0.96f) * static_cast<float>(kLat);
        const int i0 = std::min(kLat - 1, static_cast<int>(vc));
        const float tf = vc - static_cast<float>(i0);
        const V3 a0 = pts[static_cast<size_t>(i0 * kLonUse)];
        const V3 a1 = pts[static_cast<size_t>((i0 + 1) * kLonUse)];
        const V3 p0 = pts[static_cast<size_t>(i0 * kLonUse + (kLonUse - 1))];
        const V3 p1 = pts[static_cast<size_t>((i0 + 1) * kLonUse + (kLonUse - 1))];
        return lerp3(lerp3(a0, a1, tf), lerp3(p0, p1, tf), std::clamp(f, 0.05f, 0.95f));
      };

      // 2. Boundary-Aligned Concentric Oval Transition Zone (`178`) + Crisp Curved Dark Surgical Capsule (`177`)!
      {
        constexpr int kSeg = 48;
        const float vc = 0.66f, fc = 0.34f + 0.04f * age_u;
        const float rv_in = 0.17f + 0.055f * age_u, rf_in = 0.11f + 0.075f * age_u;
        const float rv_out = rv_in + 0.032f, rf_out = rf_in + 0.028f;
        std::vector<V3> op;
        std::vector<uint8_t> om, oa;
        std::vector<uint32_t> ot;
        // Ring 0 = center, Ring 1 = inner TZ (`178`), Ring 2 = outer Surgical Capsule rim (`177`)!
        const V3 ctr_tz = sample_sag(vc, fc) + V3{-0.00013f, 0.0f, 0.0f};
        op.push_back(ctr_tz); om.push_back(m_tzpz); oa.push_back(238u);
        for (int s = 0; s < kSeg; ++s) {
          const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSeg);
          const float ca = std::cos(a), sa = std::sin(a);
          // Subtle smooth organic BPH contour wave in older adults
          const float w = 1.0f + 0.06f * age_u * std::sin(a * 4.0f + 0.5f);
          op.push_back(sample_sag(vc + rv_in * w * sa, fc + rf_in * w * ca) + V3{-0.00013f, 0.0f, 0.0f});
          om.push_back(m_tzpz); oa.push_back(232u);
        }
        for (int s = 0; s < kSeg; ++s) {
          const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSeg);
          const float ca = std::cos(a), sa = std::sin(a);
          const float w = 1.0f + 0.06f * age_u * std::sin(a * 4.0f + 0.5f);
          op.push_back(sample_sag(vc + rv_out * w * sa, fc + rf_out * w * ca) + V3{-0.00010f, 0.0f, 0.0f});
          om.push_back(m_czsc); oa.push_back(186u);
        }
        // Triangle winding facing strictly `-X` (`cross(r1[s]-ctr, r1[sn]-ctr)`):
        //   as `a` increases: `ca` (+post/-Z) -> `sa` (+sup/+Y), so `cross(-Z, +Y) = +X` -> reverse `(0, sn, s)` faces `-X`!
        for (int s = 0; s < kSeg; ++s) {
          const uint32_t s0 = static_cast<uint32_t>(1 + s);
          const uint32_t s1 = static_cast<uint32_t>(1 + ((s + 1) % kSeg));
          const uint32_t o0 = static_cast<uint32_t>(1 + kSeg + s);
          const uint32_t o1 = static_cast<uint32_t>(1 + kSeg + ((s + 1) % kSeg));
          // Inner TZ disc (provoking vertex s0 -> m_tzpz!)
          ot.push_back(0u); ot.push_back(s1); ot.push_back(s0);
          // Outer curved dark Surgical Capsule ring (provoking vertex o0/o1 -> m_czsc!)
          ot.push_back(s0); ot.push_back(s1); ot.push_back(o1);
          ot.push_back(s0); ot.push_back(o1); ot.push_back(o0);
        }
        append_submesh(out_mesh, op, ot, om, oa, j_pelv);

        // Subtle organically irregular BPH adenoma lobules tucked cleanly INSIDE the curved Surgical Capsule
        // (ultra-low-relief non-circular organic lobular swells — ZERO coin discs, ZERO urethral clipping!)
        if (age_u > 0.25f) {
          const std::array<std::array<float, 4>, 5> nods = {{{0.73f, fc - 0.04f, 0.0024f, 0.3f},
                                                             {0.62f, fc + 0.05f, 0.0027f, 1.4f},
                                                             {0.57f, fc - 0.05f, 0.0021f, 2.5f},
                                                             {0.76f, fc + 0.04f, 0.0020f, 3.8f},
                                                             {0.67f, fc - 0.01f, 0.0018f, 4.9f}}};
          for (const auto& nd : nods) {
            constexpr int kNS = 24;
            const V3 nc = sample_sag(nd[0], nd[1]) + V3{-0.00014f, 0.0f, 0.0f};
            const float r = nd[2] * h_scale;
            std::vector<V3> np;
            std::vector<uint8_t> na;
            std::vector<uint32_t> nt;
            np.push_back(nc + V3{-0.00009f * h_scale, 0.0f, 0.0f}); na.push_back(238u);
            for (int s = 0; s < kNS; ++s) {
              const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kNS);
              const float org = 1.0f + 0.14f * std::sin(a * 3.0f + nd[3]) + 0.07f * std::cos(a * 5.0f - nd[3]);
              np.push_back(nc + V3{-0.00002f * h_scale, r * 1.06f * org * std::sin(a), -r * 0.88f * org * std::cos(a)});
              na.push_back(214u);
            }
            for (int s = 0; s < kNS; ++s) {
              const uint32_t s0 = static_cast<uint32_t>(1 + s);
              const uint32_t s1 = static_cast<uint32_t>(1 + ((s + 1) % kNS));
              nt.push_back(0u); nt.push_back(s1); nt.push_back(s0);
            }
            const size_t nv_n = np.size();
            append_submesh(out_mesh, np, nt, std::vector<uint8_t>(nv_n, m_tzpz), na, j_pelv);
          }
        }
      }

      // 3. Boundary-Aligned Smooth Conical Central Zone Wedge (`177`) wrapping oblique Ejaculatory Duct!
      {
        constexpr int kCzR = 16;
        std::vector<V3> cp;
        std::vector<uint8_t> cm, ca;
        std::vector<uint32_t> ct;
        for (int i = 0; i <= kCzR; ++i) {
          const float t = static_cast<float>(i) / static_cast<float>(kCzR);
          const float v = 0.46f + t * 0.48f;
          const float f_ant = 0.50f - 0.04f * t;
          const float f_post = 0.52f + 0.30f * std::pow(t, 0.85f);
          cp.push_back(sample_sag(v, f_ant)  + V3{-0.00006f, 0.0f, 0.0f}); cm.push_back(m_czsc); ca.push_back(202u);
          cp.push_back(sample_sag(v, f_post) + V3{-0.00006f, 0.0f, 0.0f}); cm.push_back(m_czsc); ca.push_back(196u);
        }
        for (int i = 0; i < kCzR; ++i) {
          const uint32_t a = static_cast<uint32_t>(i * 2), b = a + 1u;
          const uint32_t c = a + 2u, d = a + 3u;
          ct.push_back(a); ct.push_back(c); ct.push_back(d);
          ct.push_back(a); ct.push_back(d); ct.push_back(b);
        }
        append_submesh(out_mesh, cp, ct, cm, ca, j_pelv);
      }

      // 4. Boundary-Aligned Smooth 35-deg Open Concave Prostatic Urethral Channel + Verumontanum + Utricle +
      //    Oblique 16 mm Ejaculatory Duct Channel (ZERO shark-teeth, ZERO backing-plane occlusion!)
      auto emit_concave_channel = [&](const std::vector<V3>& path, const std::vector<float>& rad,
                                      uint8_t mat_c, float x_base, float x_crest, float x_floor) {
        const int nr = static_cast<int>(path.size());
        constexpr int kS = 16;
        std::vector<V3> pts_c;
        std::vector<uint8_t> ao_c;
        std::vector<uint32_t> tri_c;
        for (int i = 0; i < nr; ++i) {
          const V3 tang = (i == 0) ? norm3(path[1] - path[0])
                                   : ((i + 1 == nr) ? norm3(path[nr - 1] - path[nr - 2])
                                                    : norm3(path[i + 1] - path[i - 1]));
          const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
          const float r = rad[static_cast<size_t>(i)];
          for (int s = 0; s <= kS; ++s) {
            const float us = static_cast<float>(s) / static_cast<float>(kS);
            const float a = kPi * us;
            const float ca = std::cos(a), sa = std::sin(a);
            // Smooth flush outer margin -> soft rolled mucosal rim -> shaded concave lumen trough strictly in front of TZ/CZ!
            const float edge_t = smoothstep01(std::min(us, 1.0f - us) / 0.16f);
            const float x_in = x_crest + (x_floor - x_crest) * std::pow(sa, 1.6f);
            const float x_off = x_base * (1.0f - edge_t) + x_in * edge_t;
            pts_c.push_back({path[static_cast<size_t>(i)].x + x_off,
                             path[static_cast<size_t>(i)].y + v_ap.y * (r * ca),
                             path[static_cast<size_t>(i)].z + v_ap.z * (r * ca)});
            ao_c.push_back(static_cast<uint8_t>(std::clamp(236.0f - 126.0f * std::pow(sa, 1.4f), 100.0f, 240.0f)));
          }
        }
        for (int i = 0; i + 1 < nr; ++i) {
          const uint32_t rA = static_cast<uint32_t>(i * (kS + 1));
          const uint32_t rB = static_cast<uint32_t>((i + 1) * (kS + 1));
          for (int s = 0; s < kS; ++s) {
            tri_c.push_back(rA + static_cast<uint32_t>(s));
            tri_c.push_back(rB + static_cast<uint32_t>(s));
            tri_c.push_back(rB + static_cast<uint32_t>(s + 1));
            tri_c.push_back(rA + static_cast<uint32_t>(s));
            tri_c.push_back(rB + static_cast<uint32_t>(s + 1));
            tri_c.push_back(rA + static_cast<uint32_t>(s + 1));
          }
        }
        const size_t nv_c = pts_c.size();
        append_submesh(out_mesh, pts_c, tri_c, std::vector<uint8_t>(nv_c, mat_c), ao_c, j_pelv);
      };

      std::vector<V3> ur_p(32);
      std::vector<float> ur_r(32);
      const float y_ur_top = +0.90f * ry_base;
      const float y_ur_bot = -ry_base - 0.0195f * h_scale;
      for (int k = 0; k < 32; ++k) {
        const float t = static_cast<float>(k) / 31.0f;
        const float y_u = y_ur_top + (y_ur_bot - y_ur_top) * t;
        float z_u = 0.0f;
        if (t < 0.35f) {
          const float tt = t / 0.35f;
          z_u = (0.18f - 0.34f * tt) * rz_base;
        } else if (t < 0.64f) {
          const float tt = (t - 0.35f) / 0.29f;
          z_u = (-0.16f + 0.28f * tt) * rz_base;
        } else {
          const float tt = (t - 0.64f) / 0.36f;
          z_u = 0.12f * rz_base + 0.0020f * tt * h_scale;
        }
        ur_p[static_cast<size_t>(k)] = prost_ctr + V3{0.0f, y_u, z_u};
        const float veru = 1.0f + 0.34f * std::exp(-std::pow((t - 0.35f) / 0.075f, 2.0f));
        const float memb = (t > 0.64f) ? 0.88f : 1.0f;
        ur_r[static_cast<size_t>(k)] = (0.00190f * veru * memb) * h_scale;
      }
      emit_concave_channel(ur_p, ur_r, m_muc, -0.00018f, -0.00060f, -0.00034f);

      // Elongated teardrop Verumontanum (crista urethralis) rising subtly from floor of urethral trough + slit Utricle!
      const V3 veru_c = ur_p[11] + V3{-0.00038f, 0.0f, -0.0007f * h_scale};
      append_ellipsoid(out_mesh, veru_c,
                       V3{0.00024f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.0036f * h_scale, 0.0f}, V3{0.0f, 0.0f, 0.00090f * h_scale},
                       10, 12, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);
      append_ellipsoid(out_mesh, veru_c + V3{-0.00020f * h_scale, 0.0f, 0.00012f * h_scale},
                       V3{0.00012f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.00095f * h_scale, 0.0f}, V3{0.0f, 0.0f, 0.00034f * h_scale},
                       8, 10, BoneMaterialKind::ReproductiveJunctionalZone, 108u, j_pelv);

      // Smooth Boundary-Aligned Oblique Ejaculatory Duct extending continuously from superoposterior prostate base notch!
      uint8_t dummy_ao_ej = 220u;
      const V3 post_base = eval_prostate_pt(+0.62f, kPi, dummy_ao_ej);
      const V3 ej0{prost_ctr.x, post_base.y + 0.0002f * h_scale, post_base.z + 0.0004f * h_scale};
      const V3 ej1 = veru_c + V3{0.00038f, -0.0002f * h_scale, -0.0001f * h_scale};
      std::vector<V3> ej_p(16);
      std::vector<float> ej_r(16);
      for (int k = 0; k < 16; ++k) {
        const float t = static_cast<float>(k) / 15.0f;
        ej_p[static_cast<size_t>(k)] = lerp3(ej0, ej1, t) + V3{0.0f, 0.0009f * std::sin(kPi * t) * h_scale, 0.0f};
        const float entry_flare = 1.0f + 0.28f * std::exp(-t * 8.0f);
        ej_r[static_cast<size_t>(k)] = (0.00088f - 0.00030f * t) * entry_flare * h_scale;
      }
      emit_concave_channel(ej_p, ej_r, m_caps, -0.00016f, -0.00044f, -0.00030f);

      // Membranous Urethra posterior shell + Rhabdosphincter half-sleeve below prostatic apex!
      std::vector<V3> mu_p(12);
      std::vector<float> mu_r(12);
      for (int k = 0; k < 12; ++k) {
        const float t = static_cast<float>(k) / 11.0f;
        const int uk = std::min(31, 20 + k);
        mu_p[static_cast<size_t>(k)] = ur_p[static_cast<size_t>(uk)] + V3{0.0002f, 0.0f, 0.0f};
        mu_r[static_cast<size_t>(k)] = (0.00180f - 0.00018f * t) * h_scale;
      }
      append_round_tube(out_mesh, mu_p, mu_r, 12, BoneMaterialKind::ReproductiveMucosa, 224u,
                        j_pelv, true, prost_ctr.x + 0.0002f);

      std::vector<V3> rhab_p(10);
      std::vector<float> rhab_r(10);
      for (int k = 0; k < 10; ++k) {
        const float t = static_cast<float>(k) / 9.0f;
        rhab_p[static_cast<size_t>(k)] = lerp3(mu_p.front(), mu_p[7], t);
        rhab_r[static_cast<size_t>(k)] = (0.0035f * std::sin(kPi * (0.15f + 0.70f * t))) * h_scale;
      }
      append_round_tube(out_mesh, rhab_p, rhab_r, 12, BoneMaterialKind::ReproductiveUterusProstate, 216u,
                        j_pelv, true, prost_ctr.x + 0.0002f);
    } else {
      // Intact Mode: Continuous Membranous Urethra + Seamless Barrel-Shaped External Striated Rhabdosphincter!
      std::vector<V3> mu_p(16);
      std::vector<float> mu_r(16);
      const V3 mu_top = prost_ctr + V3{0.0f, -0.82f * ry_base, +0.0010f * h_scale};
      const V3 mu_bot = prost_ctr + V3{0.0f, -ry_base - 0.0190f * h_scale, +0.0034f * h_scale};
      for (int k = 0; k < 16; ++k) {
        const float t = static_cast<float>(k) / 15.0f;
        mu_p[static_cast<size_t>(k)] = lerp3(mu_top, mu_bot, t) + V3{0.0f, 0.0f, -0.0010f * std::sin(kPi * t) * h_scale};
        mu_r[static_cast<size_t>(k)] = (0.0027f - 0.0003f * t) * h_scale;
      }
      append_round_tube(out_mesh, mu_p, mu_r, 14, BoneMaterialKind::ReproductiveMucosa, 226u, j_pelv);

      std::vector<V3> slv_p(14);
      std::vector<float> slv_r(14);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        slv_p[static_cast<size_t>(k)] = lerp3(mu_top, lerp3(mu_top, mu_bot, 0.62f), t);
        const float barrel = std::sin(kPi * std::clamp(t * 0.88f + 0.06f, 0.0f, 1.0f));
        slv_r[static_cast<size_t>(k)] = (0.0029f + 0.0025f * std::pow(std::max(0.0f, barrel), 0.75f)) * h_scale;
      }
      append_round_tube(out_mesh, slv_p, slv_r, 18, BoneMaterialKind::ReproductiveUterusProstate, 218u, j_pelv);
    }
  }

  // ============================================================================================
  // 2. Bilateral True 9-Coil/12-Diverticula Seminal Vesicles + Sacculated Ampullae + Full
  //    Pelvic-Inguinal-Scrotal Vas Deferens + Capsule-Hugging Walsh NVBs + Cowper's Glands +
  //    Bilateral Ovoid Testes, 3-Region Epididymides & 8-Vein Braided Pampiniform Plexus!
  // ============================================================================================
  const float sym_bot_y  = pf.valid ? pf.sym_bot_y  : (prost_ctr.y - 0.005f * h_scale);
  const float sym_top_y  = pf.valid ? pf.sym_top_y  : (prost_ctr.y + 0.036f * h_scale);
  const float sym_ant_z  = pf.valid ? pf.sym_ant_z  : (prost_ctr.z + 0.044f * h_scale);

  for (int si = 0; si < 2; ++si) {
    const float sgn = (si == 0) ? 1.0f : -1.0f;  // +1 = Left (+X), -1 = Right (-X)
    if (sagittal_cutaway && sgn < 0.0f) continue;

    // 2A. True 3D 9-Turn Hairpin Coiled-Tubule + 12-Diverticula Seminal Vesicle (~37 x 14 x 8.5 mm)!
    const V3 sv_base = prost_ctr + V3{sgn * 0.0054f * h_scale, +0.62f * ry_base, -0.58f * rz_base};
    const V3 sv_tip  = prost_ctr + V3{sgn * 0.0285f * h_scale, +0.0365f * h_scale, -0.0205f * h_scale};
    append_coiled_seminal_vesicle(out_mesh, sv_base, sv_tip, sgn, h_scale, sagittal_cutaway, j_pelv);

    // 2B. Bilateral Testes, 3-Region Epididymides & Spermatic Cord (Left testis authentically ~7.5 mm lower!)
    const float left_drop = (sgn > 0.0f) ? -0.0075f : 0.0f;
    const V3 testis_ctr{
        prost_ctr.x + sgn * 0.0165f * h_scale,
        sym_bot_y + (-0.056f + left_drop) * h_scale,
        sym_ant_z + 0.018f * h_scale,
    };
    const V3 sup_ing_ring{
        prost_ctr.x + sgn * 0.033f * h_scale,
        sym_top_y + 0.016f * h_scale,
        sym_ant_z + 0.016f * h_scale,
    };
    const CaudaExit cauda_ex =
        append_testis_epididymis_cord(out_mesh, testis_ctr, sup_ing_ring, sgn, h_scale, sagittal_cutaway, j_pelv);
    const V3 cauda_end = cauda_ex.pos;

    // 2C. Complete Continuous Pelvic -> Inguinal -> Scrotal Vas Deferens + Sacculated Ampulla + Artery of Vas!
    {
      const V3 cauda_tan_pt = cauda_end + cauda_ex.tang * (0.0075f * h_scale);
      const V3 cord_up   = lerp3(cauda_tan_pt, sup_ing_ring, 0.55f) + V3{sgn * 0.003f * h_scale, 0.0f, -0.002f * h_scale};
      const V3 deep_ing{
          prost_ctr.x + sgn * 0.048f * h_scale,
          sym_top_y + 0.040f * h_scale,
          pf.valid ? (pf.sym_post_z - 0.010f * h_scale) : (prost_ctr.z + 0.018f * h_scale),
      };
      const V3 pelv_arch{prost_ctr.x + sgn * 0.028f * h_scale, prost_ctr.y + 0.045f * h_scale, prost_ctr.z - 0.002f * h_scale};
      const V3 amp_mid{prost_ctr.x + sgn * 0.0115f * h_scale, prost_ctr.y + 0.031f * h_scale, prost_ctr.z - 0.0145f * h_scale};
      const V3 amp_end = prost_ctr + V3{sgn * 0.0038f * h_scale, +0.62f * ry_base, -0.58f * rz_base};

      const std::vector<V3> vd_ctrl = {cauda_end, cauda_tan_pt, cord_up, sup_ing_ring, deep_ing, pelv_arch, amp_mid, amp_end};
      constexpr int kVdN = 76;
      std::vector<V3> vd_pts = resample_catmull_rom(vd_ctrl, kVdN);
      std::vector<V3> va_pts(kVdN);
      std::vector<float> vd_r(kVdN), va_r(kVdN, 0.00062f * h_scale);
      for (int k = 0; k < kVdN; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kVdN - 1);
        // Terminal Ampulla of Vas Deferens across t = 0.72..0.96 (medial to Seminal Vesicle!)
        const float amp_env = std::exp(-0.5f * std::pow((t - 0.85f) / 0.075f, 2.0f));
        const float sac = 0.5f + 0.5f * std::sin(t * kPi * 36.0f);
        vd_pts[static_cast<size_t>(k)] = vd_pts[static_cast<size_t>(k)] + V3{
            sgn * 0.00065f * std::sin(t * kPi * 24.0f) * amp_env * h_scale,
            0.00050f * std::cos(t * kPi * 24.0f) * amp_env * h_scale,
            -0.00055f * std::sin(t * kPi * 20.0f) * amp_env * h_scale,
        };
        vd_r[static_cast<size_t>(k)] = (0.00145f + (0.00110f + 0.00045f * sac) * amp_env) * h_scale;
        const float va_tap = std::sqrt(std::max(0.10f, smoothstep01(t / 0.08f)));
        va_pts[static_cast<size_t>(k)] = vd_pts[static_cast<size_t>(k)] +
                                         V3{-sgn * 0.0015f * va_tap * h_scale, -0.0007f * va_tap * h_scale, 0.0009f * va_tap * h_scale};
        va_r[static_cast<size_t>(k)] = 0.00058f * va_tap * h_scale;
      }
      append_round_tube(out_mesh, vd_pts, vd_r, 12, BoneMaterialKind::ReproductiveGonad, 232u, j_pelv);
      append_round_tube(out_mesh, va_pts, va_r, 6,  BoneMaterialKind::SystemicArtery,   228u, j_pelv);
    }

    // 2D. Capsule-Hugging Neurovascular Bundle of Walsh tapering cleanly onto apical capsule (ZERO spear tips!)
    {
      constexpr int kNvPts = 24;
      std::vector<V3> nvb_a(kNvPts), nvb_v(kNvPts), nvb_n(kNvPts);
      std::vector<float> r_a(kNvPts), r_v(kNvPts), r_n(kNvPts);
      const float th_walsh = (sgn > 0.0f) ? (0.68f * kPi) : (1.32f * kPi);
      for (int k = 0; k < kNvPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kNvPts - 1);
        const float phi = 0.68f - 1.34f * t;
        const float weave = 0.00038f * std::sin(t * kPi * 4.0f) * h_scale;
        uint8_t dummy_ao = 220u;
        const V3 surf_p = eval_prostate_pt(phi, th_walsh, dummy_ao);
        const V3 out_n = norm3(surf_p - prost_ctr);
        const V3 tang_lat = norm3(cross3(V3{0.0f, 1.0f, 0.0f}, out_n));
        const float hug = std::sin(kPi * t);
        const V3 base_c = surf_p + out_n * ((0.00018f + 0.00056f * hug) * h_scale);
        nvb_a[static_cast<size_t>(k)] = base_c + tang_lat * weave;
        nvb_v[static_cast<size_t>(k)] = base_c + tang_lat * (sgn * 0.00110f * hug * h_scale - weave * 0.6f) + out_n * (0.00016f * h_scale);
        nvb_n[static_cast<size_t>(k)] = base_c - tang_lat * (sgn * 0.00105f * hug * h_scale + weave * 0.5f);
        const float end_t = std::pow(std::max(0.08f, hug), 0.55f);
        r_a[static_cast<size_t>(k)] = 0.00060f * end_t * h_scale;
        r_v[static_cast<size_t>(k)] = 0.00076f * end_t * h_scale;
        r_n[static_cast<size_t>(k)] = 0.00050f * end_t * h_scale;
      }
      append_round_tube(out_mesh, nvb_a, r_a, 8, BoneMaterialKind::SystemicArtery,  228u, j_pelv);
      append_round_tube(out_mesh, nvb_v, r_v, 8, BoneMaterialKind::SystemicVein,    220u, j_pelv);
      append_round_tube(out_mesh, nvb_n, r_n, 8, BoneMaterialKind::PeripheralNerve, 232u, j_pelv);
    }

    // 2E. Paired Compound Multi-Lobular Mulberry-Shaped Bulbourethral (Cowper's) Gland (~6.0 mm, 4 fused lobules!)
    {
      const V3 cowper_ctr = prost_ctr + V3{sgn * 0.0054f * h_scale, -ry_base - 0.0072f * h_scale, -0.0020f * h_scale};
      const std::array<std::array<float, 4>, 4> clobs = {{{ 0.0000f,  0.0000f,  0.0000f, 0.0022f},
                                                          { 0.0010f, +0.0008f, -0.0004f, 0.0017f},
                                                          {-0.0007f, +0.0007f, -0.0006f, 0.0016f},
                                                          { 0.0004f, -0.0009f, -0.0004f, 0.0016f}}};
      for (const auto& cl : clobs) {
        const float r = cl[3] * h_scale;
        append_ellipsoid(out_mesh, cowper_ctr + V3{sgn * cl[0] * h_scale, cl[1] * h_scale, cl[2] * h_scale},
                         V3{r, 0.0f, 0.0f}, V3{0.0f, r * 0.96f, 0.0f}, V3{0.0f, 0.0f, r * 0.92f},
                         9, 12, BoneMaterialKind::ReproductiveGlandularStroma, 224u, j_pelv);
      }
      std::vector<V3> cd_p(12);
      std::vector<float> cd_r(12, 0.00050f * h_scale);
      const V3 cd_end = prost_ctr + V3{sgn * 0.0012f * h_scale, -ry_base - 0.0170f * h_scale, +0.0026f * h_scale};
      for (int k = 0; k < 12; ++k) {
        const float t = static_cast<float>(k) / 11.0f;
        cd_p[static_cast<size_t>(k)] = lerp3(cowper_ctr, cd_end, t) +
            V3{sgn * 0.0008f * std::sin(kPi * t) * h_scale, 0.0f, 0.0009f * std::sin(kPi * t) * h_scale};
      }
      append_round_tube(out_mesh, cd_p, cd_r, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);
    }

    // 2F. Paired Slender Anterior Puboprostatic Fascial Sheets seated discreetly lateral to Santorini arch (ZERO peeking tips!)
    if (!sagittal_cutaway) {
      uint8_t dummy_ao = 220u;
      const float th_pp = (sgn > 0.0f) ? 0.66f : (2.0f * kPi - 0.66f);
      const V3 pp0 = eval_prostate_pt(-0.46f, th_pp, dummy_ao);
      const V3 pp1 = pp0 + V3{sgn * 0.0018f * h_scale, -0.0010f * h_scale, +0.0022f * h_scale};
      append_smooth_tube(out_mesh, {pp0, lerp3(pp0, pp1, 0.5f), pp1},
                         {0.0010f * h_scale, 0.00085f * h_scale, 0.00038f * h_scale},
                         {0.00028f * h_scale, 0.00024f * h_scale, 0.00014f * h_scale},
                         8, BoneMaterialKind::ReproductivePeritonealFold, 218u, j_pelv);
    }
  }

  // 2G. Smooth C-Infinity Curved Dorsal Venous Complex (Santorini Plexus) + 2 Symmetric Anterior Prostatic Tributaries!
  if (!sagittal_cutaway) {
    constexpr int n_sv = 40;
    std::vector<V3> sant_p(static_cast<size_t>(n_sv));
    std::vector<float> sant_r(static_cast<size_t>(n_sv));
    for (int k = 0; k < n_sv; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(n_sv - 1);
      const float th = -1.18f + 2.36f * t;
      const float sth = std::sin(th);
      // C-infinity smooth sin^2(th) arch — ZERO V-cusp at anterior midline th = 0!
      const float phi = -0.50f + 0.46f * (sth * sth);
      uint8_t dummy_ao = 220u;
      const V3 sp = eval_prostate_pt(phi, (th < 0.0f) ? (2.0f * kPi + th) : th, dummy_ao);
      const V3 out_n = norm3(sp - prost_ctr);
      sant_p[static_cast<size_t>(k)] = sp + out_n * (0.00080f * h_scale);
      const float tap = std::sqrt(std::max(0.20f, std::sin(kPi * (0.05f + 0.90f * t))));
      sant_r[static_cast<size_t>(k)] = 0.00090f * tap * h_scale;
    }
    append_round_tube(out_mesh, sant_p, sant_r, 8, BoneMaterialKind::SystemicVein, 218u, j_pelv);
    // Two delicate anterior prostatic venous tributaries ascending from the Santorini arch over the anterior capsule
    for (int side = 0; side < 2; ++side) {
      const float s_th = (side == 0) ? 1.0f : -1.0f;
      std::vector<V3> trib_p(14);
      std::vector<float> trib_r(14);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        const float th = s_th * (0.18f + 0.48f * t);
        const float phi = -0.46f + 0.62f * t + 0.06f * std::sin(kPi * t);
        uint8_t dummy_ao = 220u;
        const V3 sp = eval_prostate_pt(phi, (th < 0.0f) ? (2.0f * kPi + th) : th, dummy_ao);
        trib_p[static_cast<size_t>(k)] = sp + norm3(sp - prost_ctr) * (0.00055f * h_scale);
        trib_r[static_cast<size_t>(k)] = (0.00054f * (1.0f - 0.55f * t)) * h_scale;
      }
      append_round_tube(out_mesh, trib_p, trib_r, 7, BoneMaterialKind::SystemicVein, 220u, j_pelv);
    }
  }
#else
  (void)out_mesh; (void)prost_ctr_in; (void)pf; (void)bph_s; (void)h_scale;
  (void)age_u; (void)sagittal_cutaway; (void)j_pelv;
#endif
}

}  // namespace bs::anatomy
