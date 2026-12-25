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
  const uint32_t c0 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.front()); ao_v.push_back(ao_val);
  const uint32_t c1 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.back());  ao_v.push_back(ao_val);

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
  constexpr int kLat = 36;
  constexpr int kLonFull = 48;
  const int kLonUse = hemisect_cutaway ? (kLonFull / 2 + 1) : kLonFull;

  // 14 deterministic developing antral follicles (2..8 mm domes across reproductive cortex!)
  struct FolSpot { float dx, dy, dz, ang_w, amp; };
  const std::array<FolSpot, 14> spots = {{
      { 0.56f,  0.60f,  0.57f, 0.31f, 0.14f}, {-0.44f,  0.56f,  0.70f, 0.28f, 0.12f},
      { 0.22f, -0.70f,  0.68f, 0.27f, 0.11f}, {-0.68f, -0.24f,  0.69f, 0.29f, 0.13f},
      { 0.45f, -0.35f, -0.82f, 0.28f, 0.11f}, {-0.36f,  0.74f, -0.56f, 0.30f, 0.12f},
      { 0.78f,  0.18f, -0.60f, 0.26f, 0.10f}, {-0.55f, -0.68f, -0.48f, 0.29f, 0.11f},
      { 0.10f,  0.86f,  0.50f, 0.25f, 0.10f}, { 0.85f, -0.30f,  0.43f, 0.24f, 0.09f},
      {-0.82f,  0.32f,  0.47f, 0.26f, 0.11f}, { 0.05f, -0.45f, -0.89f, 0.25f, 0.10f},
      {-0.18f,  0.22f,  0.96f, 0.27f, 0.12f}, { 0.34f,  0.12f, -0.93f, 0.24f, 0.09f},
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

      float r_mul = 1.0f + 0.025f * std::sin(ux * 8.0f + uy * 5.5f) * std::cos(uz * 6.5f);
      // Recessed mesovarial hilum + delicate raised White Line of Farre-Waldeyer ridge!
      const float hilum_d = std::max(0.0f, -uy * 0.68f - uz * 0.73f);
      r_mul -= 0.14f * std::pow(hilum_d, 3.0f);
      const float farre_line = std::exp(-std::pow((hilum_d - 0.56f) / 0.08f, 2.0f));
      r_mul += 0.032f * farre_line;

      float foll_h = 0.0f;
      bool translucent_dome = false;
      for (const auto& sp_i : spots) {
        const float ang_d = std::acos(std::clamp(ux * sp_i.dx + uy * sp_i.dy + uz * sp_i.dz, -1.0f, 1.0f));
        if (ang_d < sp_i.ang_w) {
          const float q = 1.0f - (ang_d / sp_i.ang_w);
          const float h = sp_i.amp * smoothstep01(q) * repro_active;
          foll_h += h;
          if (ang_d < sp_i.ang_w * 0.52f && repro_active > 0.35f) translucent_dome = true;
        }
      }
      r_mul += foll_h;

      const float dom_ang = std::acos(std::clamp(dot3(udir, dom_dir), -1.0f, 1.0f));
      BoneMaterialKind vmat = translucent_dome ? BoneMaterialKind::ReproductiveFollicleFluid : BoneMaterialKind::ReproductiveGonad;
      if (is_dom_foll && dom_ang < 0.56f) {
        const float q = 1.0f - dom_ang / 0.56f;
        // Pre-ovulatory Graafian follicle bulge + delicate translucent apical Stigma nipple!
        const float stigma = (dom_ang < 0.16f) ? (0.06f * smoothstep01(1.0f - dom_ang / 0.16f)) : 0.0f;
        r_mul += (0.28f * smoothstep01(q) + stigma) * repro_active;
        if (dom_ang < 0.42f) vmat = BoneMaterialKind::ReproductiveFollicleFluid;
      } else if (is_luteal && dom_ang < 0.58f) {
        const float q = 1.0f - dom_ang / 0.58f;
        const float scallop = 0.84f + 0.16f * std::cos(th * 11.0f + phi * 7.0f);
        const float crater = (dom_ang < 0.14f) ? (-0.09f * smoothstep01(1.0f - dom_ang / 0.14f)) : 0.0f;
        r_mul += (0.24f * smoothstep01(q) * scallop + crater) * repro_active;
        if (dom_ang < 0.13f) vmat = BoneMaterialKind::ReproductiveMucosa;  // Central fibrin clot!
        else if (dom_ang < 0.42f) vmat = BoneMaterialKind::AdrenalGland;   // Golden-saffron lutein wall!
      }
      if (age_u > 0.18f) {
        const float scar = std::sin(ux * 14.0f + uz * 9.5f) * std::sin(uy * 12.0f - ux * 8.0f);
        r_mul -= 0.095f * age_u * std::max(0.0f, scar);
      }

      pts.push_back(ctr + (ex * ux + ey * uy + ez * uz) * r_mul);
      mats.push_back(static_cast<uint8_t>(vmat));
      const float ao_f = std::clamp(216.0f + (r_mul - 1.0f) * 150.0f - hilum_d * 42.0f, 148.0f, 248.0f);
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
    // Authentic Scalloped / Festooned Golden-Lutein Corpus Luteum Ring (12 undulating waves around dark fibrin core!)
    {
      const V3 cl_c = ctr + ex * -0.18f + ez * -0.38f + cut_out * 0.00012f;
      const float cl_r = len3(ez) * 0.20f;
      constexpr int kClN = 36;
      std::vector<V3> cl_p(kClN + 1);
      std::vector<float> cl_rad(kClN + 1);
      for (int k = 0; k <= kClN; ++k) {
        const float a = (2.0f * kPi * static_cast<float>(k)) / static_cast<float>(kClN);
        const float festoon = 1.0f + 0.16f * std::sin(a * 10.0f);
        cl_p[static_cast<size_t>(k)] = cl_c + (u_ax * std::cos(a) + v_ax * std::sin(a)) * (cl_r * festoon);
        cl_rad[static_cast<size_t>(k)] = cl_r * (0.28f + 0.06f * std::cos(a * 10.0f));
      }
      append_round_tube(mesh, cl_p, cl_rad, 8, BoneMaterialKind::AdrenalGland, 234u, j_pelv);
      // Dark central fibrin-hemorrhagic coagulum inside the scalloped lutein ring!
      append_ellipsoid(mesh, cl_c, u_ax * (cl_r * 0.62f), cut_out * (cl_r * 0.12f), v_ax * (cl_r * 0.62f),
                       8, 12, BoneMaterialKind::ReproductiveJunctionalZone, 140u, j_pelv);
    }
  }
}

/// Appends a TRUE CLINICAL-ATLAS MULTILOBULAR CONVOLUTED Seminal Vesicle (`Glandula vesiculosa`,
/// Kim et al. 3D morphometry: ~37 mm length, ~14 mm width, ~8.5 mm AP flat, densely packed tightly-fused
/// serpentine lobular coils bound in delicate adventitia — ZERO open radiator air gaps or bead pimples!).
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

  // 1. Densely Lobulated Piriform Parenchymal Body (48x36) sculpted with deep serpentine 3D gyri & sulci
  //    so the entire Seminal Vesicle reads as ONE cohesive, plump, folded-tubule mulberry gland!
  constexpr int kSvR = 48;
  constexpr int kSvS = 36;
  std::vector<V3> sp_c(kSvR);
  for (int i = 0; i < kSvR; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kSvR - 1);
    const V3 arch = V3{sgn * 0.0024f, 0.0028f, -0.0020f} * (std::sin(kPi * t) * h_scale);
    // Gentle organic S-bend characteristic of retrovesical seminal vesicles
    const float sbend = 0.0014f * std::sin(kPi * 2.0f * t) * h_scale;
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
      // Piriform profile: slender excretory neck (2.2 mm) -> plump body (7.0 mm half-width, 4.4 mm half-AP) -> rounded blind fundus
      const float neck = smoothstep01((t - 0.02f) / 0.16f);
      const float dome = (t > 0.80f) ? std::sqrt(std::max(0.02f, 1.0f - std::pow(std::max(0.0f, (t - 0.80f) / 0.20f), 2.0f))) : 1.0f;
      const float base_rx = (0.0018f + 0.0049f * std::pow(neck, 0.78f)) * dome * asym * h_scale;
      const float base_ry = (0.0017f + 0.0028f * std::pow(neck, 0.82f)) * dome * asym * h_scale;
      const float gyri_env = neck * (1.0f - 0.30f * std::pow(std::max(0.0f, (t - 0.85f) / 0.15f), 2.0f));
      for (int s = 0; s < kSvS; ++s) {
        const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSvS);
        const float ca = std::cos(a), sa = std::sin(a);
        // Deep 3D convoluted-tubule gyri (8 oblique transverse folds + 5 longitudinal lobulations = authentic mulberry look!)
        const float fold_a = std::sin(t * kPi * 15.0f + 1.15f * ca);
        const float fold_b = std::cos(t * kPi * 9.5f - 2.2f * a);
        const float gyrus = 0.5f + 0.5f * fold_a;
        const float sac = 0.82f + 0.26f * std::pow(std::max(0.0f, gyrus), 0.72f) + 0.09f * fold_b;
        const float mul = 1.0f + (sac - 1.0f) * gyri_env;
        pts.push_back(sp_c[static_cast<size_t>(i)] + loc_u * (base_rx * mul * ca) + loc_v * (base_ry * mul * sa));
        // Darken recessed inter-lobular sulci crisply for photorealistic deep fold contrast!
        const float sulc_ao = std::clamp(192.0f + 50.0f * gyrus + 14.0f * fold_b, 152.0f, 244.0f);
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

  // 2. Tightly-Adherent Plump Coiled Main Duct Loops (7 smooth overlapping U-bends hugging the parenchymal core
  //    with ZERO open radiator air gaps!) + 3 plump blind-ending saccular fundic diverticula!
  std::vector<V3> ctrl;
  ctrl.reserve(18u);
  ctrl.push_back(sv_base);
  constexpr int kCoils = 7;
  for (int i = 0; i < kCoils; ++i) {
    const float t0 = 0.15f + (static_cast<float>(i) / static_cast<float>(kCoils)) * 0.72f;
    const float side = (i % 2 == 0) ? 1.0f : -1.0f;
    const float env = std::sin(kPi * std::clamp((t0 - 0.04f) / 0.96f, 0.0f, 1.0f));
    const int idx = std::clamp(static_cast<int>(t0 * static_cast<float>(kSvR - 1)), 0, kSvR - 1);
    const float w_lat = (0.0028f + 0.0024f * env) * asym * h_scale;
    const float w_ap  = 0.0018f * std::sin(static_cast<float>(i) * 1.9f + 0.6f) * env * h_scale;
    ctrl.push_back(sp_c[static_cast<size_t>(idx)] + u_lat * (side * w_lat) + v_ap * w_ap);
  }
  ctrl.push_back(sp_c[kSvR - 3] + u_lat * (0.0018f * h_scale) + v_ap * (-0.0008f * h_scale));
  constexpr int kSamples = 96;
  const std::vector<V3> tub_p = resample_catmull_rom(ctrl, kSamples);
  std::vector<float> tub_rx(kSamples), tub_ry(kSamples);
  for (int k = 0; k < kSamples; ++k) {
    const float t = static_cast<float>(k) / static_cast<float>(kSamples - 1);
    const float neck = smoothstep01((t - 0.04f) / 0.16f);
    const float end_s = (t > 0.88f) ? std::sqrt(std::max(0.25f, 1.0f - std::pow(std::max(0.0f, (t - 0.88f) / 0.12f), 2.0f))) : 1.0f;
    const float r = (0.0014f + 0.0017f * neck) * (1.0f + 0.10f * std::sin(t * kPi * 16.0f)) * end_s * asym * h_scale;
    tub_rx[static_cast<size_t>(k)] = r;
    tub_ry[static_cast<size_t>(k)] = r * 0.86f;
  }
  append_smooth_tube(mesh, tub_p, tub_rx, tub_ry, 14, BoneMaterialKind::ReproductiveGonad, 230u, j_pelv);

  // Delicate vesiculodeferential arterial twig hugging smoothly along the posterior sulcus (NO front sawtooth!)
  {
    std::vector<V3> art_p(22);
    std::vector<float> art_r(22, 0.00044f * h_scale);
    for (int k = 0; k < 22; ++k) {
      const float t = static_cast<float>(k) / 21.0f;
      const int idx = std::clamp(static_cast<int>(t * static_cast<float>(kSvR - 1)), 0, kSvR - 1);
      const float env = std::sin(kPi * std::clamp(t, 0.0f, 1.0f));
      art_p[static_cast<size_t>(k)] = sp_c[static_cast<size_t>(idx)] +
                                      u_lat * (sgn * 0.0018f * std::sin(t * kPi * 3.0f) * env * h_scale) +
                                      v_ap * (-(0.0020f + 0.0024f * env) * h_scale);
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
V3 append_testis_epididymis_cord(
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
      const float fr[kTCols] = {0.0f, 0.07f, 0.42f, 0.78f, 0.91f, 1.0f};
      const uint8_t m_tun = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad);
      const uint8_t m_lob = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGlandularStroma);
      const uint8_t m_ret = static_cast<uint8_t>(BoneMaterialKind::ReproductiveFollicleFluid);
      for (int ir = 0; ir <= kLat; ++ir) {
        const float v = static_cast<float>(ir) / static_cast<float>(kLat);
        const V3 p_ant = pts[static_cast<size_t>(ir * kLonUse)];
        const V3 p_post = pts[static_cast<size_t>(ir * kLonUse + (kLonUse - 1))];
        const bool in_med = (v > 0.25f && v < 0.86f);
        const uint8_t mr[kTCols] = {m_tun, m_tun, m_lob, m_lob, in_med ? m_ret : m_lob, m_tun};
        const uint8_t ar[kTCols] = {244u, 232u, 224u, 212u, static_cast<uint8_t>(in_med ? 236u : 220u), 240u};
        for (int c = 0; c < kTCols; ++c) {
          cp.push_back(lerp3(p_ant, p_post, fr[c]));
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

      // 14 crisp radiating white fibrous Septula Testis (`0.30 mm`) + 13 silk-smooth Catmull-Rom convoluted
      // Seminiferous Tubule lobule loops (`36` smooth points per lobule — ZERO jagged zigzags!)
      const V3 med_hub = testis_ctr - ex * 0.70f + ez * 0.14f;
      const V3 face_out = norm3(ey) * -0.00024f;
      for (int s = 0; s < 14; ++s) {
        const float ang = -1.26f + (static_cast<float>(s) / 13.0f) * 2.52f;
        const V3 rim_p = testis_ctr + ex * (std::cos(ang) * 0.88f) + ez * (std::sin(ang) * 0.88f);
        std::vector<V3> sp = {med_hub + face_out, lerp3(med_hub, rim_p, 0.5f) + face_out, rim_p + face_out};
        std::vector<float> sr = {0.00030f * h_scale, 0.00026f * h_scale, 0.00020f * h_scale};
        append_round_tube(mesh, sp, sr, 6, BoneMaterialKind::ReproductiveGonad, 240u, j_pelv);

        if (s < 13) {
          const float ang_m = ang + (2.52f / 26.0f);
          const V3 lob_tip = testis_ctr + ex * (std::cos(ang_m) * 0.84f) + ez * (std::sin(ang_m) * 0.84f);
          const V3 lob_dir = norm3(lob_tip - med_hub);
          const V3 lob_tan = norm3(cross3(norm3(ey), lob_dir));
          std::vector<V3> st_ctrl(11);
          for (int k = 0; k < 11; ++k) {
            const float tk = 0.14f + (static_cast<float>(k) / 10.0f) * 0.80f;
            const float side = (k % 2 == 0) ? 1.0f : -1.0f;
            const float amp = (0.00048f + 0.00072f * tk) * h_scale;
            st_ctrl[static_cast<size_t>(k)] = lerp3(med_hub, lob_tip, tk) + lob_tan * (side * amp) + face_out * 1.05f;
          }
          const std::vector<V3> st_p = resample_catmull_rom(st_ctrl, 36);
          std::vector<float> st_r(36, 0.00024f * h_scale);
          append_round_tube(mesh, st_p, st_r, 6, BoneMaterialKind::ReproductiveGlandularStroma, 232u, j_pelv);
        }
      }

      // 8 delicate Ductuli Efferentes (`0.38 mm`) piercing from superior Mediastinum Testis into Caput Epididymidis!
      for (int e = 0; e < 8; ++e) {
        const float te = static_cast<float>(e) / 7.0f;
        const V3 e0 = testis_ctr - ex * (0.64f - 0.10f * te) + ez * (0.46f + 0.34f * te) + face_out;
        const V3 e1 = testis_ctr - ex * (0.66f + 0.28f * te) + ez * (0.86f + 0.22f * te) + face_out;
        std::vector<V3> ep = {e0, lerp3(e0, e1, 0.5f) + ez * 0.0012f, e1};
        std::vector<float> er = {0.00038f * h_scale, 0.00042f * h_scale, 0.00038f * h_scale};
        append_round_tube(mesh, ep, er, 6, BoneMaterialKind::ReproductiveFollicleFluid, 236u, j_pelv);
      }
    }
  }

  // 2. Snug Comma-Shaped 3-Region Epididymis (Caput hugging superior pole -> Corpus -> Cauda!)
  {
    std::vector<V3> epi_ctrl = {
        testis_ctr + ex * 0.14f + ez * 1.00f,                                  // Snug anterior pole of Caput!
        testis_ctr - ex * 0.52f + ez * 1.05f + ey * (sgn * 0.18f),             // Plump Caput crest hugging pole
        testis_ctr - ex * 1.02f + ez * 0.58f + ey * (sgn * 0.26f),             // Upper Corpus
        testis_ctr - ex * 1.10f + ez * 0.00f + ey * (sgn * 0.24f),             // Mid Corpus (Sinus of Epididymis!)
        testis_ctr - ex * 1.00f - ez * 0.64f + ey * (sgn * 0.18f),             // Lower Corpus
        testis_ctr - ex * 0.66f - ez * 1.04f + ey * (sgn * 0.08f),             // Cauda inferior curve
        testis_ctr - ex * 0.94f - ez * 0.86f - ey * (sgn * 0.12f),             // Ascending convoluted Cauda-Vas loop!
    };
    constexpr int kEpiN = 48;
    const std::vector<V3> epi_p = resample_catmull_rom(epi_ctrl, kEpiN);
    std::vector<float> epi_rx(kEpiN), epi_ry(kEpiN);
    for (int k = 0; k < kEpiN; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(kEpiN - 1);
      // Plump Caput (~4.4 mm) -> slim Corpus (~2.4 mm) -> slightly wider Cauda (~3.2 mm) -> Vas transition (~1.9 mm)!
      const float caput = std::exp(-std::pow((t - 0.15f) / 0.15f, 2.0f));
      const float cauda = std::exp(-std::pow((t - 0.84f) / 0.13f, 2.0f));
      const float coil_rip = 1.0f + 0.07f * std::sin(t * kPi * 26.0f);
      const float base_r = (0.00230f + 0.00230f * caput + 0.00095f * cauda) * coil_rip * h_scale;
      const float end_cap = (t < 0.06f) ? std::sqrt(std::max(0.28f, t / 0.06f)) : 1.0f;
      epi_rx[static_cast<size_t>(k)] = base_r * 1.10f * end_cap;
      epi_ry[static_cast<size_t>(k)] = base_r * 0.84f * end_cap;
    }
    append_smooth_tube(mesh, epi_p, epi_rx, epi_ry, 14, BoneMaterialKind::ReproductiveGonad, 222u, j_pelv);

    // Delicate sessile Appendix Testis (Hydatid of Morgagni, 2.1 mm) tucked snugly in superior epididy-testicular groove!
    append_ellipsoid(mesh, testis_ctr + ex * 0.24f + ez * 0.96f,
                     t_ant * (0.00105f * h_scale), t_lat * (0.00100f * h_scale), t_up * (0.00115f * h_scale),
                     8, 10, BoneMaterialKind::ReproductivePeritonealFold, 232u, j_pelv);

    // 3. Spermatic Cord: Tortuous Testicular Artery + Organic Longitudinal Meandering 7-Vein Pampiniform
    //    Venous Plexus (natural gentle irregular meandering & convergence — ZERO mechanical diamond wicker braid!)
    const V3 cord_bot = testis_ctr - ex * 0.84f + ez * 0.34f;
    const V3 cord_mid = lerp3(cord_bot, inguinal_ring, 0.52f) + V3{sgn * 0.003f * h_scale, 0.0f, 0.004f * h_scale};
    const std::vector<V3> cord_sp = resample_catmull_rom({cord_bot, cord_mid, inguinal_ring}, 36);
    const V3 cord_ax = norm3(inguinal_ring - cord_bot);
    const V3 cord_u = norm3(cross3(cord_ax, V3{0.0f, 0.0f, 1.0f}));
    const V3 cord_v = norm3(cross3(cord_ax, cord_u));

    std::vector<V3> ta_p(36), gn_p(36);
    std::vector<float> ta_r(36, 0.00078f * h_scale), gn_r(36, 0.00054f * h_scale);
    for (int k = 0; k < 36; ++k) {
      const float t = static_cast<float>(k) / 35.0f;
      const float ang = t * kPi * 7.5f;
      ta_p[static_cast<size_t>(k)] = cord_sp[static_cast<size_t>(k)] +
                                     (cord_u * std::cos(ang) + cord_v * std::sin(ang)) * (0.0009f * h_scale);
      gn_p[static_cast<size_t>(k)] = cord_sp[static_cast<size_t>(k)] +
                                     cord_u * (sgn * 0.0031f * h_scale) + cord_v * (-0.0016f * h_scale);
    }
    append_round_tube(mesh, ta_p, ta_r, 8, BoneMaterialKind::SystemicArtery,  230u, j_pelv);
    append_round_tube(mesh, gn_p, gn_r, 6, BoneMaterialKind::PeripheralNerve, 232u, j_pelv);

    // 7 Organic Longitudinal Anastomosing Veins of the Pampiniform Plexus (gentle slow 0.8..1.6 turn meander!)
    const std::array<float, 7> v_twist = {{0.85f, -0.65f, 1.25f, -1.05f, 0.55f, -0.80f, 1.45f}};
    const std::array<float, 7> v_freq  = {{3.2f, 4.1f, 2.8f, 3.7f, 4.5f, 3.0f, 3.9f}};
    for (int pv = 0; pv < 7; ++pv) {
      const float ph0 = (2.0f * kPi * static_cast<float>(pv)) / 7.0f + 0.31f * static_cast<float>(pv);
      std::vector<V3> vp(36);
      std::vector<float> vr(36);
      for (int k = 0; k < 36; ++k) {
        const float t = static_cast<float>(k) / 35.0f;
        // Root smoothly inside posterior mediastinum at t = 0 and converge smoothly into 2 testicular veins at top!
        const float root_in = smoothstep01(t / 0.14f);
        const float ang = ph0 + t * kPi * v_twist[static_cast<size_t>(pv)] +
                          0.45f * std::sin(t * kPi * v_freq[static_cast<size_t>(pv)] + ph0);
        const float spread = ((0.0007f + 0.0024f * root_in) * (1.0f - 0.52f * t)) * h_scale;
        vp[static_cast<size_t>(k)] = cord_sp[static_cast<size_t>(k)] +
                                     (cord_u * std::cos(ang) + cord_v * std::sin(ang)) * spread;
        vr[static_cast<size_t>(k)] = (0.00062f + 0.00024f * (1.0f - 0.4f * t) * (0.7f + 0.3f * std::sin(t * kPi * 5.0f + ph0))) * h_scale;
      }
      append_round_tube(mesh, vp, vr, 7, BoneMaterialKind::SystemicVein, 222u, j_pelv);
    }
    return epi_ctrl.back();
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
  // 1A. High-Resolution Asymmetric Piriform Uterus & Protruding Intravaginal Cervix (`72x56`)
  //     Nulliparous MRI morphometry: 76 mm total (48 mm corpus + 28 mm cervix), 46 mm fundal width,
  //     26 mm AP thickness, flattened vesical face, convex intestinal face, Portio vaginalis lips!
  // ============================================================================================
  constexpr int kUtRings = 72;
  constexpr int kUtSegs = 56;
  std::vector<V3> ut_spine(kUtRings);
  std::vector<float> ut_rx(kUtRings), ut_ry_ant(kUtRings), ut_ry_post(kUtRings), ut_u(kUtRings);
  const float ut_len = 0.076f * scale_lin;
  for (int i = 0; i < kUtRings; ++i) {
    const float lin = static_cast<float>(i) / static_cast<float>(kUtRings - 1);
    const float u = (lin <= 0.72f)
        ? lin
        : (0.72f + 0.28f * std::sin(kPi * 0.5f * ((lin - 0.72f) / 0.28f)));
    ut_u[static_cast<size_t>(i)] = u;
    const float y_off = ut_len * (0.90f * u - 0.14f * u * u);
    const float z_off = ut_len * (0.28f * u + 0.20f * u * u);
    ut_spine[static_cast<size_t>(i)] = {cervix_base.x, cervix_base.y + y_off, cervix_base.z + z_off};

    // Subtle anatomical Isthmus waist at u = 0.34 (internal cervical os transition)
    const float isth = 1.0f - 0.095f * std::exp(-std::pow((u - 0.34f) / 0.070f, 2.0f));
    float wx = 0.0114f, wy = 0.0102f;
    if (u < 0.34f) {
      const float uc = u / 0.34f;
      // Plump rounded Portio Vaginalis dome projecting cleanly into upper vaginal vault!
      const float ecto = (u < 0.075f)
          ? std::sqrt(std::max(0.24f, 1.0f - std::pow(std::max(0.0f, (0.075f - u) / 0.075f), 2.0f)))
          : 1.0f;
      wx = (0.0124f - 0.0014f * uc) * ecto * isth;
      wy = (0.0112f - 0.0012f * uc) * ecto * isth;
    } else {
      const float ub = (u - 0.34f) / 0.66f;
      const float t_dome = std::clamp((ub - 0.72f) / 0.28f, 0.0f, 1.0f);
      const float dome = std::sqrt(std::max(0.0f, 1.0f - t_dome * t_dome));
      const float body_w = (0.0106f + 0.0148f * std::sin(kPi * 0.5f * std::min(1.0f, ub / 0.76f))) * isth;
      const float body_ap = (0.0096f + 0.0064f * std::sin(kPi * 0.5f * std::min(1.0f, ub / 0.74f))) * isth;
      wx = std::max(0.0004f, body_w * dome);
      wy = std::max(0.0004f, body_ap * dome);
    }
    const float asym_w = std::clamp((u - 0.30f) / 0.44f, 0.0f, 1.0f);
    ut_rx[static_cast<size_t>(i)] = wx * scale_lin;
    ut_ry_ant[static_cast<size_t>(i)] = wy * (1.0f - 0.13f * asym_w) * scale_lin;
    ut_ry_post[static_cast<size_t>(i)] = wy * (1.0f + 0.09f * asym_w) * scale_lin;
  }

  {
    std::vector<V3> pts;
    std::vector<uint8_t> ao_v;
    std::vector<uint32_t> tris;
    pts.reserve(static_cast<size_t>(kUtRings * kUtSegs) + 2u);
    ao_v.reserve(static_cast<size_t>(kUtRings * kUtSegs) + 2u);
    for (int i = 0; i < kUtRings; ++i) {
      const V3 tang = (i == 0) ? norm3(ut_spine[1] - ut_spine[0])
                               : ((i + 1 == kUtRings) ? norm3(ut_spine[kUtRings - 1] - ut_spine[kUtRings - 2])
                                                      : norm3(ut_spine[i + 1] - ut_spine[i - 1]));
      const V3 u_ax{1.0f, 0.0f, 0.0f};
      const V3 v_ax = norm3(cross3(tang, u_ax));  // +v_ax = posterior intestinal face; -v_ax = anterior vesical face
      const float u = ut_u[static_cast<size_t>(i)];
      const float cornu_env = std::exp(-std::pow((u - 0.78f) / 0.072f, 2.0f));
      const float rx_i = ut_rx[static_cast<size_t>(i)];
      const float rya = ut_ry_ant[static_cast<size_t>(i)];
      const float ryp = ut_ry_post[static_cast<size_t>(i)];
      for (int s = 0; s < kUtSegs; ++s) {
        const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kUtSegs);
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float ry_s = (sa >= 0.0f) ? ryp : rya;
        const float cornu_x = 0.0026f * cornu_env * std::pow(std::fabs(ca), 3.0f) * scale_lin;
        const float post_ridge = (sa > 0.0f) ? (0.00065f * std::pow(sa, 3.0f) * std::sin(kPi * u) * scale_lin) : 0.0f;
        const float micro = (0.00020f * std::sin(u * 30.0f + ang * 3.0f) +
                             0.00014f * std::cos(ang * 7.0f - u * 21.0f)) * std::sin(kPi * u) * scale_lin;
        // Distinct anterior & posterior ectocervical lips framing transverse External Os slit!
        const float lip_y = (u < 0.10f) ? (-0.0022f * std::fabs(sa) * (1.0f - u / 0.10f) * scale_lin) : 0.0f;
        pts.push_back(ut_spine[static_cast<size_t>(i)] +
                      u_ax * (ca * (rx_i + cornu_x + micro)) +
                      v_ax * (sa * (ry_s + micro) + post_ridge) +
                      tang * lip_y);
        const float isth_ao = 14.0f * std::exp(-std::pow((u - 0.34f) / 0.070f, 2.0f));
        const float lat_ao = 12.0f * std::pow(std::fabs(ca), 4.0f) * (1.0f - 0.5f * cornu_env);
        ao_v.push_back(static_cast<uint8_t>(std::clamp(234.0f - isth_ao - lat_ao, 185.0f, 242.0f)));
      }
    }
    const uint32_t c0 = static_cast<uint32_t>(pts.size());
    pts.push_back(ut_spine.front() + V3{0.0f, 0.0018f * scale_lin, 0.0f}); ao_v.push_back(150u);  // Recessed External Os!
    const uint32_t c1 = static_cast<uint32_t>(pts.size());
    pts.push_back(ut_spine.back()); ao_v.push_back(240u);

    auto keep_u = [&](uint32_t a, uint32_t b, uint32_t c) -> bool {
      if (!sagittal_cutaway) return true;
      return ((pts[a].x + pts[b].x + pts[c].x) / 3.0f) >= cervix_base.x + 0.0004f;
    };
    for (int i = 0; i + 1 < kUtRings; ++i) {
      const uint32_t rA = static_cast<uint32_t>(i * kUtSegs);
      const uint32_t rB = static_cast<uint32_t>((i + 1) * kUtSegs);
      for (int s = 0; s < kUtSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kUtSegs);
        if (keep_u(rA + static_cast<uint32_t>(s), rA + sn, rB + sn)) {
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
        }
        if (keep_u(rA + static_cast<uint32_t>(s), rB + sn, rB + static_cast<uint32_t>(s))) {
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
        }
      }
    }
    const uint32_t last_r = static_cast<uint32_t>((kUtRings - 1) * kUtSegs);
    for (int s = 0; s < kUtSegs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kUtSegs);
      if (keep_u(c0, sn, static_cast<uint32_t>(s))) {
        tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
      }
      if (keep_u(c1, last_r + static_cast<uint32_t>(s), last_r + sn)) {
        tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
      }
    }
    const size_t nv = pts.size();
    append_submesh(out_mesh, pts, tris,
                   std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                   ao_v, j_pelv);
  }

  // ============================================================================================
  // 1B. Complete Full-Length Anatomical Vaginal Canal (75/88 mm) Embracing Portio Vaginalis
  //     w/ Anterior Fornix (7 mm), Deep Posterior Fornix (16 mm), H-shaped cross-section,
  //     Columnae Rugarum & 24 Transverse Rugae + Posterolateral Bartholin's Glands!
  // ============================================================================================
  constexpr int kVagRings = 64;
  constexpr int kVagSegs = 44;
  std::vector<V3> vag_spine(kVagRings);
  std::vector<float> vag_rx(kVagRings), vag_ry_ant(kVagRings), vag_ry_post(kVagRings);
  const float max_bot_z = pf.valid ? (pf.sym_post_z - 0.013f * scale_lin) : (cervix_base.z + 0.028f * scale_lin);
  const float bot_z = std::min(cervix_base.z + 0.026f * scale_lin, max_bot_z);
  const V3 vag_bot{cervix_base.x, cervix_base.y - 0.056f * scale_lin, bot_z};
  const V3 vag_top = cervix_base + V3{0.0f, +0.0165f * scale_lin, +0.0018f * scale_lin};
  for (int i = 0; i < kVagRings; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kVagRings - 1);
    const float curve_z = -0.0030f * std::sin(kPi * t) * scale_lin;
    vag_spine[static_cast<size_t>(i)] = lerp3(vag_bot, vag_top, t) + V3{0.0f, 0.0f, curve_z};
    // Smooth wide upper vaginal vault blending seamlessly onto the supravaginal cervix!
    const float vault = std::exp(-std::pow((t - 0.78f) / 0.18f, 2.0f));
    const float top_close = (t > 0.84f) ? (1.0f - 0.28f * smoothstep01((t - 0.84f) / 0.16f)) : 1.0f;
    const float bot_taper = (t < 0.10f) ? (0.86f + 0.14f * (t / 0.10f)) : 1.0f;
    const float ext_rug = 1.0f + 0.010f * std::sin(t * kPi * 24.0f) * (1.0f - 0.65f * t);
    vag_rx[static_cast<size_t>(i)] = (0.0128f + 0.0022f * vault) * top_close * bot_taper * ext_rug * scale_lin;
    vag_ry_ant[static_cast<size_t>(i)]  = (0.0074f + 0.0042f * vault) * top_close * bot_taper * ext_rug * scale_lin;
    vag_ry_post[static_cast<size_t>(i)] = (0.0082f + 0.0062f * vault) * top_close * bot_taper * ext_rug * scale_lin;
  }
  {
    std::vector<V3> pts;
    std::vector<uint8_t> ao_v;
    std::vector<uint32_t> tris;
    pts.reserve(static_cast<size_t>(kVagRings * kVagSegs) + 2u);
    ao_v.reserve(static_cast<size_t>(kVagRings * kVagSegs) + 2u);
    for (int i = 0; i < kVagRings; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(kVagRings - 1);
      const V3 tang = (i == 0) ? norm3(vag_spine[1] - vag_spine[0])
                               : ((i + 1 == kVagRings) ? norm3(vag_spine[kVagRings - 1] - vag_spine[kVagRings - 2])
                                                       : norm3(vag_spine[i + 1] - vag_spine[i - 1]));
      const V3 u_ax{1.0f, 0.0f, 0.0f};
      const V3 v_ax = norm3(cross3(tang, u_ax));  // +v_ax = posterior
      for (int s = 0; s < kVagSegs; ++s) {
        const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kVagSegs);
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float r_ap = (sa >= 0.0f) ? vag_ry_post[static_cast<size_t>(i)] : vag_ry_ant[static_cast<size_t>(i)];
        // Authentic subtle H-shaped lateral sulci & midline Anterior/Posterior Columnae Rugarum!
        const float h_col = 1.0f + 0.045f * std::cos(2.0f * ang) * (1.0f - 0.5f * t);
        pts.push_back(vag_spine[static_cast<size_t>(i)] +
                      u_ax * (ca * vag_rx[static_cast<size_t>(i)]) +
                      v_ax * (sa * r_ap * h_col));
        ao_v.push_back(static_cast<uint8_t>(std::clamp(226.0f - 10.0f * std::fabs(ca) * std::fabs(ca), 198.0f, 236.0f)));
      }
    }
    const uint32_t c0 = static_cast<uint32_t>(pts.size());
    pts.push_back(vag_spine.front()); ao_v.push_back(200u);
    const uint32_t c1 = static_cast<uint32_t>(pts.size());
    pts.push_back(vag_spine.back());  ao_v.push_back(218u);

    auto keep_v = [&](uint32_t a, uint32_t b, uint32_t c) -> bool {
      if (!sagittal_cutaway) return true;
      return ((pts[a].x + pts[b].x + pts[c].x) / 3.0f) >= cervix_base.x + 0.0004f;
    };
    for (int i = 0; i + 1 < kVagRings; ++i) {
      const uint32_t rA = static_cast<uint32_t>(i * kVagSegs);
      const uint32_t rB = static_cast<uint32_t>((i + 1) * kVagSegs);
      for (int s = 0; s < kVagSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kVagSegs);
        if (keep_v(rA + static_cast<uint32_t>(s), rA + sn, rB + sn)) {
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
        }
        if (keep_v(rA + static_cast<uint32_t>(s), rB + sn, rB + static_cast<uint32_t>(s))) {
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
        }
      }
    }
    const uint32_t last_r = static_cast<uint32_t>((kVagRings - 1) * kVagSegs);
    for (int s = 0; s < kVagSegs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kVagSegs);
      if (keep_v(c0, sn, static_cast<uint32_t>(s))) {
        tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
      }
      if (keep_v(c1, last_r + static_cast<uint32_t>(s), last_r + sn)) {
        tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
      }
    }
    const size_t nv = pts.size();
    append_submesh(out_mesh, pts, tris,
                   std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                   ao_v, j_pelv);
  }

  // Bilateral Greater Vestibular (Bartholin's, 8.2x6.2 mm) Glands tucked organically at 4 & 8 o'clock posterolaterally!
  for (int si = 0; si < 2; ++si) {
    const float sgn = (si == 0) ? 1.0f : -1.0f;
    if (sagittal_cutaway && sgn < 0.0f) continue;
    const V3 barth_c = vag_bot + V3{sgn * 0.0134f * scale_lin, +0.0075f * scale_lin, -0.0062f * scale_lin};
    append_ellipsoid(out_mesh, barth_c,
                     V3{0.0036f * scale_lin, 0.0f, 0.0f}, V3{0.0f, 0.0042f * scale_lin, 0.0f}, V3{0.0f, 0.0f, 0.0032f * scale_lin},
                     10, 12, BoneMaterialKind::ReproductiveGlandularStroma, 224u, j_pelv);
    append_ellipsoid(out_mesh, barth_c + V3{sgn * 0.0016f * scale_lin, +0.0016f * scale_lin, -0.0009f * scale_lin},
                     V3{0.0021f * scale_lin, 0.0f, 0.0f}, V3{0.0f, 0.0023f * scale_lin, 0.0f}, V3{0.0f, 0.0f, 0.0019f * scale_lin},
                     8, 10, BoneMaterialKind::ReproductiveGlandularStroma, 228u, j_pelv);
    std::vector<V3> bd_p(10);
    std::vector<float> bd_r(10, 0.00058f * scale_lin);
    const V3 bd_end = vag_bot + V3{sgn * 0.0072f * scale_lin, +0.0020f * scale_lin, +0.0022f * scale_lin};
    for (int k = 0; k < 10; ++k) {
      const float t = static_cast<float>(k) / 9.0f;
      bd_p[static_cast<size_t>(k)] = lerp3(barth_c, bd_end, t) + V3{sgn * 0.0010f * std::sin(kPi * t) * scale_lin, 0.0f, 0.0f};
    }
    append_round_tube(out_mesh, bd_p, bd_r, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);
  }

  // ============================================================================================
  // 1C. SOTA 4-Layer Sub-Millimeter Mid-Sagittal Uterine + Cervical + Vaginal Cutaway
  //     SILK-SMOOTH Outer Myometrium (`172`) + Flush Cut Arcuate Vessels -> Smooth Dark 4 mm
  //     Junctional Zone (`177`) -> Cycle-Day Endometrium (`174`) -> Sculpted Recessed Lumen w/
  //     Portio Vaginalis Lips, Anterior/Posterior Fornices & Smooth Organic Mucosal Folds!
  // ============================================================================================
  if (sagittal_cutaway) {
    const float repro_act = std::clamp(1.0f - age_u * 1.25f, 0.18f, 1.0f);
    const float endo_frac = (cycle_day <= 4.0f) ? 0.16f : (0.16f + 0.24f * std::clamp((cycle_day - 4.0f) / 18.0f, 0.0f, 1.0f));
    const float endo_scale = endo_frac * repro_act;

    auto emit_4layer_cut_face = [&](const std::vector<V3>& sp_list,
                                    const std::vector<float>& ry_ant_l,
                                    const std::vector<float>& ry_post_l,
                                    bool is_uterus) {
      const int nr = static_cast<int>(sp_list.size());
      constexpr int kCols = 9;
      std::vector<V3> cap_pts;
      std::vector<uint8_t> cap_mats;
      std::vector<uint8_t> cap_ao;
      std::vector<uint32_t> cap_tris;
      cap_pts.reserve(static_cast<size_t>(nr * kCols));
      cap_mats.reserve(static_cast<size_t>(nr * kCols));
      cap_ao.reserve(static_cast<size_t>(nr * kCols));
      const uint8_t m_myo = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
      const uint8_t m_jz  = static_cast<uint8_t>(BoneMaterialKind::ReproductiveJunctionalZone);
      const uint8_t m_muc = static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa);

      for (int i = 0; i < nr; ++i) {
        const float u_pos = static_cast<float>(i) / static_cast<float>(nr - 1);
        const V3 tang = (i == 0) ? norm3(sp_list[1] - sp_list[0])
                                 : ((i + 1 == nr) ? norm3(sp_list[nr - 1] - sp_list[nr - 2])
                                                  : norm3(sp_list[i + 1] - sp_list[i - 1]));
        const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));  // +v_ap = anterior
        const float ra = ry_ant_l[static_cast<size_t>(i)];
        const float rp = ry_post_l[static_cast<size_t>(i)];
        const V3 sp = sp_list[static_cast<size_t>(i)];
        const float x_c = sp.x - 0.00010f;

        float muc_a = 0.0f, muc_p = 0.0f, jz_f = 0.0f, cav_dep = 0.0f, lum_ripple = 0.0f;
        if (is_uterus) {
          const float u = ut_u[static_cast<size_t>(i)];
          const float isth_p = 1.0f - 0.34f * std::exp(-std::pow((u - 0.34f) / 0.055f, 2.0f));
          const float fund_fade = (u < 0.88f) ? smoothstep01((0.88f - u) / 0.14f) : 0.0f;
          // Smooth inner endometrial & endocervical mucosal layer (ZERO sawtooth on outer JZ!)
          const float base_m = (u > 0.34f ? (endo_scale * 1.15f) : 0.22f) * isth_p * fund_fade;
          const float arbor_w = (u < 0.33f && u > 0.03f) ? (0.045f * std::sin(u * kPi * 36.0f)) : 0.0f;
          muc_a = std::max(0.0f, base_m + arbor_w);
          muc_p = std::max(0.0f, base_m - arbor_w);
          // Smooth 4 mm dark Junctional Zone (strictly independent of mucosal folds -> ZERO zigzag!)
          jz_f  = std::min(0.66f, base_m + (u > 0.34f ? 0.23f : 0.26f) * fund_fade);
          cav_dep = (u < 0.86f) ? (0.0022f * scale_lin * fund_fade) : 0.0f;
          lum_ripple = (u < 0.33f && u > 0.03f) ? (0.00045f * std::sin(u * kPi * 36.0f) * scale_lin) : 0.0f;
        } else {
          // Vaginal canal: smooth outer muscularis & submucosa (ZERO sawtooth!), sculpted transverse rugae
          // ONLY along the recessed mucosal surface + distinct Anterior (7 mm) & Deep Posterior (16 mm) Fornices!
          const float fornix_w = smoothstep01((u_pos - 0.68f) / 0.16f);
          const float top_close = (u_pos > 0.88f) ? smoothstep01((1.0f - u_pos) / 0.12f) : 1.0f;
          const float base_m = 0.30f * (0.28f + 0.72f * top_close);
          const float rug_w = 0.065f * std::sin(u_pos * kPi * 44.0f) * (1.0f - 0.80f * fornix_w);
          // At the upper vault (u_pos > 0.70), Posterior Fornix pockets deeper posteriorly (-v_ap)!
          muc_a = std::clamp(base_m + rug_w + 0.14f * fornix_w * top_close, 0.02f, 0.56f);
          muc_p = std::clamp(base_m - rug_w + 0.26f * fornix_w * top_close, 0.02f, 0.68f);
          jz_f  = std::min(0.76f, std::max(muc_a, muc_p) + 0.16f * (1.0f - 0.45f * fornix_w));
          cav_dep = (0.0024f + 0.0018f * fornix_w * top_close) * scale_lin;
          lum_ripple = 0.00060f * std::sin(u_pos * kPi * 44.0f) * (1.0f - 0.80f * fornix_w) * scale_lin;
        }

        const float myo_mid = 0.5f * (1.0f + jz_f);
        const float ap[kCols] = {+ra, +ra * myo_mid, +ra * jz_f, +ra * muc_a, 0.0f,
                                 -rp * muc_p, -rp * jz_f, -rp * myo_mid, -rp};
        const float xo[kCols] = {0.0f, 0.0f, 0.0f, 0.00025f + lum_ripple, cav_dep + lum_ripple * 0.6f,
                                 0.00025f - lum_ripple, 0.0f, 0.0f, 0.0f};
        const bool hm = (std::max(muc_a, muc_p) > 0.02f);
        const uint8_t mj = hm ? m_jz : m_myo;
        const uint8_t mm = hm ? m_muc : m_myo;
        const uint8_t mrow[kCols] = {m_myo, m_myo, mj, mm, mm, mm, mj, m_myo, m_myo};
        const float r_shade = 18.0f * (lum_ripple / (0.00060f * scale_lin + 1e-6f));
        const uint8_t ae_a = static_cast<uint8_t>(std::clamp((hm ? 236.0f : 220.0f) + r_shade, 175.0f, 246.0f));
        const uint8_t ae_p = static_cast<uint8_t>(std::clamp((hm ? 236.0f : 220.0f) - r_shade, 175.0f, 246.0f));
        const uint8_t ac = static_cast<uint8_t>(hm ? 94u : 216u);
        const uint8_t arow[kCols] = {234u, 228u, 212u, ae_a, ac, ae_p, 212u, 228u, 232u};
        for (int c = 0; c < kCols; ++c) {
          cap_pts.push_back({x_c + xo[c], sp.y + v_ap.y * ap[c], sp.z + v_ap.z * ap[c]});
          cap_mats.push_back(mrow[c]);
          cap_ao.push_back(arow[c]);
        }
      }
      for (int i = 0; i + 1 < nr; ++i) {
        for (int b = 0; b < kCols - 1; ++b) {
          const uint32_t p00 = static_cast<uint32_t>(i * kCols + b);
          const uint32_t p01 = p00 + 1u;
          const uint32_t p10 = static_cast<uint32_t>((i + 1) * kCols + b);
          const uint32_t p11 = p10 + 1u;
          cap_tris.push_back(p00); cap_tris.push_back(p11); cap_tris.push_back(p01);
          cap_tris.push_back(p00); cap_tris.push_back(p10); cap_tris.push_back(p11);
        }
      }
      append_submesh(out_mesh, cap_pts, cap_tris, cap_mats, cap_ao, j_pelv);
    };
    emit_4layer_cut_face(ut_spine, ut_ry_ant, ut_ry_post, true);
    emit_4layer_cut_face(vag_spine, vag_ry_ant, vag_ry_post, false);

    // 14 FLUSH Sub-Millimeter Cut Cross-Sections of Arcuate & Radial Myometrial Vessels (`stratum vasculare`)
    // — razor-thin flat vessel ostia flush with the cut plane (ZERO protruding thumbtack beads!)
    for (int av = 0; av < 14; ++av) {
      const int idx = 24 + av * 3;
      if (idx >= kUtRings - 3) break;
      const V3 tang = norm3(ut_spine[static_cast<size_t>(idx + 1)] - ut_spine[static_cast<size_t>(idx - 1)]);
      const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
      const bool ant_side = (av % 2 == 0);
      const float r_wall = ant_side ? ut_ry_ant[static_cast<size_t>(idx)] : ut_ry_post[static_cast<size_t>(idx)];
      const float s_dir = ant_side ? 1.0f : -1.0f;
      const V3 vc = ut_spine[static_cast<size_t>(idx)] + v_ap * (s_dir * r_wall * 0.74f) + V3{-0.00014f, 0.0f, 0.0f};
      const float vr = (0.00062f + 0.00016f * static_cast<float>(av % 3)) * scale_lin;
      // Flat flush vessel wall disc + tiny dark central lumen dot!
      append_ellipsoid(out_mesh, vc, V3{0.00009f, 0.0f, 0.0f}, tang * vr, v_ap * (vr * 0.85f),
                       6, 10, (av % 3 == 0) ? BoneMaterialKind::SystemicVein : BoneMaterialKind::SystemicArtery,
                       228u, j_pelv);
      append_ellipsoid(out_mesh, vc + V3{-0.00007f, 0.0f, 0.0f}, V3{0.00005f, 0.0f, 0.0f}, tang * (vr * 0.45f), v_ap * (vr * 0.40f),
                       6, 8, BoneMaterialKind::ReproductiveJunctionalZone, 90u, j_pelv);
    }

    // Continuous Curved Mucosal Rugae Ribbons sculpted FLUSH across the concave inner vaginal lumen wall
    // (curved transverse mucosal crescent arches inside the canal — ZERO floating coffee beans or straight pegs!)
    for (int rg = 0; rg < 16; ++rg) {
      const int idx = 5 + rg * 3;
      if (idx >= kVagRings - 14) break;
      const V3 tang = norm3(vag_spine[static_cast<size_t>(idx + 1)] - vag_spine[static_cast<size_t>(idx - 1)]);
      const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
      const float ra = vag_ry_ant[static_cast<size_t>(idx)] * 0.28f;
      const float rp = vag_ry_post[static_cast<size_t>(idx)] * 0.28f;
      std::vector<V3> arch_p(9);
      std::vector<float> arch_rx(9), arch_ry(9);
      for (int k = 0; k < 9; ++k) {
        const float tk = static_cast<float>(k) / 8.0f;
        const float ap_c = ra * (1.0f - tk) - rp * tk;
        const float x_dep = 0.00025f + 0.0021f * std::sin(kPi * tk) * scale_lin;
        arch_p[static_cast<size_t>(k)] = vag_spine[static_cast<size_t>(idx)] +
                                         V3{x_dep, v_ap.y * ap_c, v_ap.z * ap_c} +
                                         tang * (0.00055f * std::sin(kPi * tk) * scale_lin);
        const float tr = (0.00038f + 0.00018f * std::sin(kPi * tk)) * scale_lin;
        arch_rx[static_cast<size_t>(k)] = tr;
        arch_ry[static_cast<size_t>(k)] = tr * 0.72f;
      }
      append_smooth_tube(out_mesh, arch_p, arch_rx, arch_ry, 8, BoneMaterialKind::ReproductiveMucosa, 232u, j_pelv);
    }
  }

  // ============================================================================================
  // 2. Bilateral Adnexa: 110 mm 4-Zone Fallopian Tubes + Open Plical Ostium + 22 Multi-Tiered
  //    Branched Fimbriae + Fimbria Ovarica + Follicular Ovaries (+ Hemisected Ovarian Cutaway!)
  //    + Silky Translucent Broad Ligament (180) + Epoophoron + Pelvic Vessels & Folds!
  // ============================================================================================
  auto sample_ut_spine = [&](float f_idx) -> V3 {
    const float cl = std::clamp(f_idx, 0.0f, static_cast<float>(kUtRings - 1));
    const int i0 = std::min(kUtRings - 2, static_cast<int>(cl));
    return lerp3(ut_spine[static_cast<size_t>(i0)], ut_spine[static_cast<size_t>(i0 + 1)], cl - static_cast<float>(i0));
  };
  auto sample_ut_rx = [&](float f_idx) -> float {
    const float cl = std::clamp(f_idx, 0.0f, static_cast<float>(kUtRings - 1));
    const int i0 = std::min(kUtRings - 2, static_cast<int>(cl));
    return ut_rx[static_cast<size_t>(i0)] + (ut_rx[static_cast<size_t>(i0 + 1)] - ut_rx[static_cast<size_t>(i0)]) * (cl - static_cast<float>(i0));
  };

  const V3 cornu_mid   = sample_ut_spine(54.5f);  // u ~ 0.78 uterine cornu peak
  const V3 isth_mid    = sample_ut_spine(24.5f);  // u ~ 0.34 isthmus
  const V3 cervix_post = sample_ut_spine(15.0f);

  for (int side_i = 0; side_i < 2; ++side_i) {
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    if (sagittal_cutaway && sgn < 0.0f) continue;

    const V3 cornu = cornu_mid + V3{sgn * 0.020f * scale_lin, 0.001f * scale_lin, 0.0f};
    const V3 ovary_ctr{
        cervix_base.x + sgn * 0.0415f * scale_lin,
        cervix_base.y + 0.0415f * scale_lin,
        cervix_base.z + 0.0035f * scale_lin,
    };

    // 2A. 4-Zone Serpentine Fallopian Tube (`56x36`, 110 mm) w/ Rolled Plical Abdominal Ostium Funnel!
    constexpr int kTubePts = 56;
    constexpr int kTubeSegs = 36;
    std::vector<V3> t_path(kTubePts);
    std::vector<float> t_rad(kTubePts);
    const V3 t_c0 = cornu;
    const V3 t_c1 = cornu + V3{sgn * 0.017f * scale_lin, +0.0095f * scale_lin, -0.002f * scale_lin};
    const V3 t_c2 = ovary_ctr + V3{sgn * 0.012f * scale_lin, +0.0185f * scale_lin, -0.004f * scale_lin};
    const V3 t_c3 = ovary_ctr + V3{sgn * 0.0085f * scale_lin, +0.0085f * scale_lin, -0.0115f * scale_lin};
    for (int k = 0; k < kTubePts; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(kTubePts - 1);
      const float u = 1.0f - t;
      const float amp_env = std::sin(kPi * std::clamp((t - 0.16f) / 0.72f, 0.0f, 1.0f));
      const V3 wiggle{
          sgn * 0.0015f * std::sin(kPi * 4.5f * t) * amp_env * scale_lin,
          0.0022f * std::sin(kPi * 5.0f * t) * amp_env * scale_lin,
          0.0018f * std::cos(kPi * 4.0f * t) * amp_env * scale_lin,
      };
      t_path[static_cast<size_t>(k)] =
          t_c0 * (u * u * u) + t_c1 * (3.0f * u * u * t) + t_c2 * (3.0f * u * t * t) + t_c3 * (t * t * t) + wiggle;
      const float sac = 1.0f + 0.055f * std::sin(kPi * 12.0f * t) * amp_env;
      t_rad[static_cast<size_t>(k)] =
          (0.0019f + 0.0022f * std::pow(t, 1.35f) +
           0.0022f * std::pow(std::max(0.0f, t - 0.72f) / 0.28f, 1.65f)) * sac * scale_lin;
    }
    V3 inf_u{0.0f, 1.0f, 0.0f}, inf_v{1.0f, 0.0f, 0.0f}, inf_t{0.0f, 0.0f, -1.0f};
    // Emit fluted ampulla + smoothly rolled infundibulum rim w/ 12 radiating Plicae Tubariae inside open ostium!
    {
      std::vector<V3> pts;
      std::vector<uint8_t> ao_t;
      std::vector<uint32_t> tris;
      pts.reserve(static_cast<size_t>((kTubePts + 6) * kTubeSegs) + 2u);
      ao_t.reserve(static_cast<size_t>((kTubePts + 6) * kTubeSegs) + 2u);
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
        const float flute_w = smoothstep01((t - 0.34f) / 0.56f);
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          const float flute = 1.0f + 0.060f * flute_w * std::cos(12.0f * ang + t * 3.5f);
          const float rr = t_rad[static_cast<size_t>(k)] * flute;
          pts.push_back(t_path[static_cast<size_t>(k)] + u_ax * (rr * std::cos(ang)) + v_ax * (rr * 0.94f * std::sin(ang)));
          ao_t.push_back(static_cast<uint8_t>(std::clamp(228.0f + 12.0f * (flute - 1.0f) * 14.0f, 185.0f, 242.0f)));
        }
      }
      // 2 Soft Rolled Lip Rings + 4 Recessed Plical Funnel Rings spiraling deep inside dark Abdominal Ostium!
      const float r_mouth = t_rad.back();
      for (int fk = 1; fk <= 6; ++fk) {
        const float ft = static_cast<float>(fk) / 6.0f;
        const float lip_z = (fk <= 2) ? (+0.0009f * static_cast<float>(fk)) : (-0.0072f * ((ft - 0.33f) / 0.67f));
        const float rf = (fk <= 2) ? (r_mouth * (1.0f + 0.08f * static_cast<float>(fk) * (fk == 1 ? 1.0f : 0.4f)))
                                   : (r_mouth * (1.0f - 0.78f * ((ft - 0.33f) / 0.67f)));
        const V3 ctr_f = t_path.back() + inf_t * (lip_z * scale_lin);
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          const float plica = 1.0f + (fk <= 2 ? 0.08f : 0.22f) * std::cos(12.0f * ang + ft * 2.0f);
          pts.push_back(ctr_f + inf_u * (rf * plica * std::cos(ang)) + inf_v * (rf * plica * 0.94f * std::sin(ang)));
          const float ao_f = (fk <= 2) ? 232.0f : (220.0f - 110.0f * ((ft - 0.33f) / 0.67f));
          ao_t.push_back(static_cast<uint8_t>(std::clamp(ao_f + 16.0f * std::cos(12.0f * ang), 96.0f, 238.0f)));
        }
      }
      const int total_rings = kTubePts + 6;
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(t_path.front()); ao_t.push_back(210u);
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(t_path.back() - inf_t * (0.0078f * scale_lin)); ao_t.push_back(94u);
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

    // 2B. 22 Delicate Feather-Like Tapering Organic Fimbriae (14 primary slender wavy floral fronds rooted
    //     DIRECTLY onto the rolled infundibular rim w/ ZERO gap + 8 delicate wispy secondary sub-fronds)
    //     + Elongated 21.5 mm Fimbria Ovarica tethered cleanly onto tubal pole of Ovary!
    const V3 infund = t_path.back();
    const float r_rim = t_rad.back() * 0.90f;
    const V3 fimb_dir = norm3(ovary_ctr - infund);
    for (int f = 0; f < 14; ++f) {
      const float ang = (2.0f * kPi * static_cast<float>(f)) / 14.0f + 0.14f;
      const V3 rad = inf_u * std::cos(ang) + inf_v * (0.94f * std::sin(ang));
      const V3 tan_f = inf_u * (-std::sin(ang)) + inf_v * std::cos(ang);
      const V3 root_p = infund - inf_t * (0.0005f * scale_lin) + rad * r_rim;
      const float len_var = (0.0085f + 0.0038f * std::sin(ang * 2.0f + 0.9f) + 0.0018f * std::cos(ang * 3.0f)) * scale_lin;
      std::vector<V3> fp(14);
      std::vector<float> frx(14), fry(14);
      for (int j = 0; j < 14; ++j) {
        const float tfm = static_cast<float>(j) / 13.0f;
        const float flare = (0.0030f * std::sin(kPi * 0.85f * tfm) + 0.0010f * tfm) * scale_lin;
        const float wave = 0.0015f * std::sin(kPi * 1.8f * tfm + ang * 2.0f) * tfm * scale_lin;
        const V3 dir_bl = norm3(lerp3(inf_t, fimb_dir, smoothstep01(tfm / 0.55f)));
        fp[static_cast<size_t>(j)] = root_p + dir_bl * (len_var * tfm) + rad * flare + tan_f * wave;
        // Slender tapering petal: 1.05 mm at infundibular attachment -> delicate 0.22 mm wispy tip!
        const float taper = std::pow(std::max(0.06f, 1.0f - 0.84f * tfm), 0.72f);
        const float ruffle = 1.0f + 0.16f * std::sin(tfm * kPi * 3.0f + ang);
        const float wf = 0.00095f * taper * ruffle * scale_lin;
        frx[static_cast<size_t>(j)] = wf * 1.15f;
        fry[static_cast<size_t>(j)] = wf * 0.52f;
      }
      append_smooth_tube(out_mesh, fp, frx, fry, 10, BoneMaterialKind::ReproductiveMucosa, 234u, j_pelv);

      if (f % 2 == 0 || f < 4) {
        const V3 bud_orig = fp[6];
        const float b_sgn = (f % 2 == 0) ? 1.0f : -1.0f;
        std::vector<V3> sf(8);
        std::vector<float> srx(8), sry(8);
        for (int j = 0; j < 8; ++j) {
          const float ts = static_cast<float>(j) / 7.0f;
          sf[static_cast<size_t>(j)] = bud_orig + fimb_dir * (0.0042f * ts * scale_lin) +
                                       tan_f * (b_sgn * 0.0020f * ts * scale_lin) + rad * (0.0009f * std::sin(kPi * ts) * scale_lin);
          const float sw = 0.00055f * std::pow(std::max(0.08f, 1.0f - 0.85f * ts), 0.75f) * scale_lin;
          srx[static_cast<size_t>(j)] = sw * 1.10f;
          sry[static_cast<size_t>(j)] = sw * 0.55f;
        }
        append_smooth_tube(out_mesh, sf, srx, sry, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);
      }
    }

    // Dedicated elongated Fimbria Ovarica (~21.5 mm) anchoring cleanly onto superior-lateral tubal pole of Ovary!
    const V3 ox = norm3(V3{sgn * 0.55f, -0.62f, -0.56f}) * (0.0172f * ovary_scale_lin);  // 34.4 mm length
    const V3 oy = norm3(V3{sgn * 0.45f,  0.78f, -0.43f}) * (0.0094f * ovary_scale_lin);  // 18.8 mm width
    {
      const V3 ov_tubal_pole = ovary_ctr + ox * 0.74f + oy * 0.50f;
      std::vector<V3> fo_p(14);
      std::vector<float> fo_rx(14), fo_ry(14);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        fo_p[static_cast<size_t>(k)] = lerp3(infund + inf_v * (-r_rim * 0.75f), ov_tubal_pole, t) +
            inf_u * (0.0018f * std::sin(kPi * t) * scale_lin);
        fo_rx[static_cast<size_t>(k)] = (0.00120f * (1.0f - 0.42f * t)) * scale_lin;
        fo_ry[static_cast<size_t>(k)] = (0.00060f * (1.0f - 0.35f * t)) * scale_lin;
      }
      append_smooth_tube(out_mesh, fo_p, fo_rx, fo_ry, 10, BoneMaterialKind::ReproductiveMucosa, 226u, j_pelv);
    }

    // 2C. Sub-Millimeter Follicular Ovary (36x48) + Hemisected Ovarian Histology Cutaway in Cutaway mode!
    // Orient right-handed basis (ex_ov = 34.4 mm length, ez_ov = 18.8 mm width, ey_ov = 12.8 mm thickness)
    // so longitudinal hemisection exposes the broad 34.4 x 18.8 mm cortex/medulla/follicle face cleanly!
    const V3 ey_ov = norm3(cross3(oy, ox)) * (0.0064f * ovary_scale_lin);
    append_follicular_ovary(out_mesh, ovary_ctr, ox, ey_ov, oy, cycle_day, age_u, sgn, sagittal_cutaway, j_pelv);

    // 2D. Silky Translucent Organic Peritoneal Broad Ligament (`180` Mesometrium + Mesosalpinx + Mesovarium)
    //     w/ Softly Curved Scalloped Free Lateral Drape + Embedded Epoophoron Mesonephric Tubules!
    {
      constexpr int kBmU = 24, kBmV = 16;
      std::vector<V3> bm_grid(static_cast<size_t>(kBmU * kBmV));
      const float lat_reach = sagittal_cutaway ? 0.030f : 0.041f;
      for (int iu = 0; iu < kBmU; ++iu) {
        const float tu = static_cast<float>(iu) / static_cast<float>(kBmU - 1);
        const float f_idx = 18.0f + tu * 36.0f;
        const V3 sp_u = sample_ut_spine(f_idx);
        const float rx_u = sample_ut_rx(f_idx);
        const V3 med_pt = sp_u + V3{sgn * (rx_u * 0.86f), 0.0f, -0.0028f * scale_lin};
        // Organic curved lateral peritoneal margin (NO stiff square cardboard edge!)
        const float curve_w = 0.84f + 0.18f * std::sin(kPi * tu) - 0.06f * (1.0f - tu);
        const V3 lat_pt{
            cervix_base.x + sgn * (lat_reach * curve_w) * scale_lin,
            sp_u.y - (0.004f * (1.0f - tu)) * scale_lin,
            sp_u.z - (0.011f * (0.45f + 0.55f * tu)) * scale_lin,
        };
        for (int iv = 0; iv < kBmV; ++iv) {
          const float tv = static_cast<float>(iv) / static_cast<float>(kBmV - 1);
          const float drape_y = -0.0032f * std::sin(kPi * tv) * (1.0f - 0.35f * tu) * scale_lin;
          const float drape_z = -0.0024f * std::sin(kPi * tv) * std::sin(kPi * tu) * scale_lin;
          bm_grid[static_cast<size_t>(iu * kBmV + iv)] = lerp3(med_pt, lat_pt, tv) + V3{0.0f, drape_y, drape_z};
        }
      }
      append_bilaminar_peritoneal_sheet(out_mesh, bm_grid, kBmU, kBmV, 0.00075f * scale_lin,
                                        BoneMaterialKind::ReproductivePeritonealFold, 232u, j_pelv);

      // Mesosalpinx: translucent peritoneal veil between Fallopian tube and Ovary + Epoophoron micro-tubules!
      constexpr int kMsU = 20, kMsV = 10;
      std::vector<V3> ms_grid(static_cast<size_t>(kMsU * kMsV));
      const V3 ov_med_h = ovary_ctr - ox * 0.72f;
      const V3 ov_lat_h = ovary_ctr + ox * 0.62f;
      for (int iu = 0; iu < kMsU; ++iu) {
        const float tu = static_cast<float>(iu) / static_cast<float>(kMsU - 1);
        const float fk = tu * static_cast<float>(kTubePts - 6);
        const int k0 = std::clamp(static_cast<int>(fk), 0, kTubePts - 2);
        const V3 top_p = lerp3(t_path[static_cast<size_t>(k0)], t_path[static_cast<size_t>(k0 + 1)], fk - static_cast<float>(k0))
                       + V3{0.0f, -t_rad[static_cast<size_t>(k0)] * 0.65f, 0.0f};
        const V3 bot_p = (tu < 0.38f)
            ? lerp3(cornu + V3{0.0f, -0.0045f * scale_lin, -0.0030f * scale_lin}, ov_med_h, tu / 0.38f)
            : lerp3(ov_med_h, ov_lat_h, (tu - 0.38f) / 0.62f);
        for (int iv = 0; iv < kMsV; ++iv) {
          const float tv = static_cast<float>(iv) / static_cast<float>(kMsV - 1);
          ms_grid[static_cast<size_t>(iu * kMsV + iv)] =
              lerp3(top_p, bot_p, tv) + V3{0.0f, 0.0f, -0.0014f * std::sin(kPi * tv) * scale_lin};
        }
      }
      append_bilaminar_peritoneal_sheet(out_mesh, ms_grid, kMsU, kMsV, 0.00055f * scale_lin,
                                        BoneMaterialKind::ReproductivePeritonealFold, 236u, j_pelv);

      // Epoophoron (Organ of Rosenmuller): longitudinal Gartner duct + 7 transverse mesonephric tubules (0.35 mm)!
      std::vector<V3> gart_p(8);
      std::vector<float> gart_r(8, 0.00038f * scale_lin);
      for (int e = 0; e < 8; ++e) {
        const int iu = 6 + e;
        const V3 mp = ms_grid[static_cast<size_t>(iu * kMsV + 3)] + V3{0.0f, 0.0f, -0.00045f * scale_lin};
        gart_p[static_cast<size_t>(e)] = mp;
        if (e < 7) {
          const V3 tp = ms_grid[static_cast<size_t>(iu * kMsV + 8)] + V3{0.0f, 0.0f, -0.00045f * scale_lin};
          append_round_tube(out_mesh, {mp, lerp3(mp, tp, 0.5f), tp},
                            {0.00032f * scale_lin, 0.00030f * scale_lin, 0.00026f * scale_lin},
                            6, BoneMaterialKind::ReproductivePeritonealFold, 240u, j_pelv);
        }
      }
      append_round_tube(out_mesh, gart_p, gart_r, 6, BoneMaterialKind::ReproductivePeritonealFold, 242u, j_pelv);
    }

    // 2E. Proper Ovarian Ligament + Condensed Cardinal Band + Soft Anatomical Round & Uterosacral Folds!
    const V3 ov_med = ovary_ctr - ox * 0.78f;
    {
      std::vector<V3> ovl_p(14);
      std::vector<float> ovl_r(14, 0.00155f * scale_lin);
      const V3 ovl0 = cornu + V3{-sgn * 0.003f * scale_lin, -0.004f * scale_lin, -0.004f * scale_lin};
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        ovl_p[static_cast<size_t>(k)] = lerp3(ovl0, ov_med, t) +
            V3{0.0f, -0.0026f * std::sin(kPi * t) * scale_lin, -0.0026f * std::sin(kPi * t) * scale_lin};
      }
      append_round_tube(out_mesh, ovl_p, ovl_r, 10, BoneMaterialKind::ReproductivePeritonealFold, 226u, j_pelv);
    }
    // Unified soft Cardinal (Mackenrodt) Ligament band integrated seamlessly along base of Broad Ligament
    {
      std::vector<V3> cp(18);
      std::vector<float> crx(18), cry(18);
      const V3 c_orig = isth_mid + V3{sgn * 0.009f * scale_lin, -0.0052f * scale_lin, -0.0032f * scale_lin};
      const V3 c_ins{cervix_base.x + sgn * (sagittal_cutaway ? 0.029f : 0.039f) * scale_lin,
                     c_orig.y - 0.0030f * scale_lin, c_orig.z - 0.0052f * scale_lin};
      for (int k = 0; k < 18; ++k) {
        const float t = static_cast<float>(k) / 17.0f;
        cp[static_cast<size_t>(k)] = lerp3(c_orig, c_ins, t) + V3{0.0f, -0.0016f * std::sin(kPi * t) * scale_lin, 0.0f};
        const float tip_s = std::sqrt(std::max(0.08f, 1.0f - std::pow(t, 4.0f)));
        crx[static_cast<size_t>(k)] = 0.0036f * tip_s * scale_lin;
        cry[static_cast<size_t>(k)] = 0.0014f * tip_s * scale_lin;
      }
      append_smooth_tube(out_mesh, cp, crx, cry, 12, BoneMaterialKind::ReproductivePeritonealFold, 218u, j_pelv);
    }
    // Soft anatomical Round Ligament & Rectum-Flanking Uterosacral Peritoneal Folds (omitted in surgical cutaway!)
    if (!sagittal_cutaway) {
      std::vector<V3> rdl_p(26);
      std::vector<float> rdl_rx(26), rdl_ry(26);
      const V3 rdl0 = cornu + V3{-sgn * 0.003f * scale_lin, -0.002f * scale_lin, +0.003f * scale_lin};
      const V3 rdl_c1 = cornu + V3{sgn * 0.018f * scale_lin, +0.004f * scale_lin, +0.008f * scale_lin};
      const V3 rdl_c2{cervix_base.x + sgn * 0.043f * scale_lin,
                      pf.valid ? (pf.sym_top_y + 0.053f * scale_lin) : (cervix_base.y + 0.049f * scale_lin),
                      pf.valid ? (pf.sym_post_z - 0.008f * scale_lin) : (cornu.z + 0.014f * scale_lin)};
      const V3 rdl_end{cervix_base.x + sgn * 0.048f * scale_lin,
                       pf.valid ? (pf.sym_top_y + 0.043f * scale_lin) : (cervix_base.y + 0.039f * scale_lin),
                       pf.valid ? (pf.sym_post_z - 0.001f * scale_lin) : (cornu.z + 0.018f * scale_lin)};
      for (int k = 0; k < 26; ++k) {
        const float t = static_cast<float>(k) / 25.0f;
        const float u = 1.0f - t;
        rdl_p[static_cast<size_t>(k)] =
            rdl0 * (u * u * u) + rdl_c1 * (3.0f * u * u * t) + rdl_c2 * (3.0f * u * t * t) + rdl_end * (t * t * t);
        const float tap = (1.0f - 0.42f * t * t) * std::sqrt(std::max(0.08f, 1.0f - std::pow(t, 5.0f)));
        rdl_rx[static_cast<size_t>(k)] = 0.0019f * tap * scale_lin;
        rdl_ry[static_cast<size_t>(k)] = 0.0012f * tap * scale_lin;
      }
      append_smooth_tube(out_mesh, rdl_p, rdl_rx, rdl_ry, 12, BoneMaterialKind::ReproductivePeritonealFold, 226u, j_pelv);

      std::vector<V3> usl_p(26);
      std::vector<float> usl_rx(26), usl_ry(26);
      const V3 usl0 = cervix_post + V3{sgn * 0.0095f * scale_lin, 0.002f * scale_lin, -0.0055f * scale_lin};
      const V3 usl_end{cervix_base.x + sgn * 0.020f * scale_lin, cervix_base.y + 0.043f * scale_lin,
                       pf.valid ? (pf.sac_hollow_z + 0.007f * scale_lin) : (cervix_base.z - 0.036f * scale_lin)};
      for (int k = 0; k < 26; ++k) {
        const float t = static_cast<float>(k) / 25.0f;
        usl_p[static_cast<size_t>(k)] = lerp3(usl0, usl_end, t) +
            V3{sgn * 0.021f * std::sin(kPi * t) * scale_lin, -0.0025f * std::sin(kPi * t) * scale_lin, 0.0f};
        const float flare = (1.0f + 0.28f * std::exp(-t * 4.5f) - 0.40f * t * t) *
                            std::sqrt(std::max(0.08f, 1.0f - std::pow(t, 5.0f)));
        usl_rx[static_cast<size_t>(k)] = 0.00125f * flare * scale_lin;
        usl_ry[static_cast<size_t>(k)] = 0.00245f * flare * scale_lin;
      }
      append_smooth_tube(out_mesh, usl_p, usl_rx, usl_ry, 12, BoneMaterialKind::ReproductivePeritonealFold, 222u, j_pelv);
    }

    // 2F. 8-Coil Corkscrew Uterine Artery + Uterovaginal Venous Plexus + Ovarian Artery & 4-Vein Pampiniform Plexus!
    {
      constexpr int kUaPts = 64;
      std::vector<V3> ua_p(kUaPts), uv_p(kUaPts);
      std::vector<float> ua_r(kUaPts), uv_r(kUaPts);
      const V3 ua_lat{cervix_base.x + sgn * (sagittal_cutaway ? 0.029f : 0.040f) * scale_lin,
                      isth_mid.y - 0.0028f * scale_lin, isth_mid.z - 0.0010f * scale_lin};
      for (int k = 0; k < kUaPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kUaPts - 1);
        if (t < 0.26f) {
          const float tt = t / 0.26f;
          const V3 bp = lerp3(ua_lat, isth_mid + V3{sgn * 0.013f * scale_lin, 0.0f, +0.0018f * scale_lin}, tt);
          ua_p[static_cast<size_t>(k)] = bp + V3{0.0f, 0.0009f * std::sin(kPi * 3.0f * tt) * scale_lin, +0.0011f * scale_lin};
          uv_p[static_cast<size_t>(k)] = bp + V3{0.0f, -0.0018f * scale_lin, -0.0004f * scale_lin};
        } else {
          const float ta = (t - 0.26f) / 0.74f;
          const float f_idx = 22.0f + ta * 33.0f;
          const V3 sp = sample_ut_spine(f_idx);
          const float rx_u = sample_ut_rx(f_idx);
          const float helix = ta * kPi * 16.0f;  // 8 crisp corkscrew coils!
          const float h_r = 0.00135f * scale_lin;
          ua_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0016f * scale_lin + std::cos(helix) * h_r * 0.65f),
              std::sin(helix) * h_r * 0.45f,
              +0.0022f * scale_lin + std::sin(helix) * h_r * 0.50f,
          };
          uv_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0031f * scale_lin),
              -0.0007f * scale_lin,
              +0.0004f * scale_lin + std::cos(helix * 0.5f) * 0.0008f * scale_lin,
          };
        }
        ua_r[static_cast<size_t>(k)] = (0.00105f - 0.00022f * t) * scale_lin;
        uv_r[static_cast<size_t>(k)] = (0.00125f - 0.00018f * t) * scale_lin;
      }
      append_round_tube(out_mesh, ua_p, ua_r, 8, BoneMaterialKind::SystemicArtery, 232u, j_pelv);
      append_round_tube(out_mesh, uv_p, uv_r, 8, BoneMaterialKind::SystemicVein,   224u, j_pelv);

      // Ovarian Artery + 4-Strand Braided Ovarian Pampiniform Venous Plexus ascending across pelvic brim!
      constexpr int kOvN = 24;
      const V3 hilum = ovary_ctr + V3{sgn * 0.003f * scale_lin, 0.004f * scale_lin, 0.001f * scale_lin};
      const V3 brim_top{cervix_base.x + sgn * 0.049f * scale_lin, cervix_base.y + 0.077f * scale_lin, cervix_base.z - 0.012f * scale_lin};
      std::vector<V3> oa_p(kOvN);
      std::vector<float> oa_r(kOvN, 0.00088f * scale_lin);
      for (int k = 0; k < kOvN; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kOvN - 1);
        const V3 cp = lerp3(hilum, brim_top, t) + V3{sgn * 0.004f * std::sin(kPi * t) * scale_lin, 0.0f, -0.004f * std::sin(kPi * t) * scale_lin};
        oa_p[static_cast<size_t>(k)] = cp + V3{std::sin(t * kPi * 8.0f) * 0.0011f * scale_lin, 0.0f, std::cos(t * kPi * 8.0f) * 0.0011f * scale_lin};
      }
      append_round_tube(out_mesh, oa_p, oa_r, 8, BoneMaterialKind::SystemicArtery, 230u, j_pelv);
      for (int pv = 0; pv < 4; ++pv) {
        const float ph = (0.5f * kPi) * static_cast<float>(pv);
        std::vector<V3> ov_p(kOvN);
        std::vector<float> ov_r(kOvN, 0.00068f * scale_lin);
        for (int k = 0; k < kOvN; ++k) {
          const float t = static_cast<float>(k) / static_cast<float>(kOvN - 1);
          const V3 cp = lerp3(hilum, brim_top, t) + V3{sgn * 0.004f * std::sin(kPi * t) * scale_lin, 0.0f, -0.004f * std::sin(kPi * t) * scale_lin};
          const float sp_r = (0.0020f - 0.0009f * t) * scale_lin;
          ov_p[static_cast<size_t>(k)] = cp + V3{std::cos(ph + t * kPi * 5.0f) * sp_r, 0.0008f * scale_lin,
                                                 -0.0014f * scale_lin + std::sin(ph + t * kPi * 5.0f) * sp_r};
        }
        append_round_tube(out_mesh, ov_p, ov_r, 6, BoneMaterialKind::SystemicVein, 222u, j_pelv);
      }

      // Tubo-Ovarian Anastomotic Arterial Arcade inside Mesosalpinx
      std::vector<V3> anast_p(14);
      std::vector<float> anast_r(14, 0.00064f * scale_lin);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        anast_p[static_cast<size_t>(k)] = lerp3(ua_p.back(), hilum, t) +
            V3{0.0f, 0.0030f * std::sin(kPi * t) * scale_lin, -0.0018f * std::sin(kPi * t) * scale_lin};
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

    // Distinct Posterior Median Sulcus + Anterior Commissural Flattening + Myers' Anterior Apical Notch!
    const float sulcus = std::pow(post_w, 2.2f) * std::exp(-(st * st) / 0.055f) * cp;
    const float ant_flat = 0.08f * std::pow(ant_w, 2.6f) * cp;
    const float apical_notch = 0.10f * std::pow(ant_w, 3.0f) * smoothstep01((-sp - 0.38f) / 0.55f) * cp;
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

    // True 4-Zone McNeal Mid-Sagittal Prostate Cut Face (`56x10` w/ distinct AFMS, TZ + BPH nodules, dark Surgical
    // Capsule, dark conical Central Zone around Ejaculatory Duct, and Peripheral Zone horseshoe cup!)
    if (sagittal_cutaway) {
      constexpr int kZCols = 10;
      std::vector<V3> cap_p;
      std::vector<uint8_t> cap_m, cap_ao;
      std::vector<uint32_t> cap_t;
      cap_p.reserve(static_cast<size_t>((kLat + 1) * kZCols));
      cap_m.reserve(static_cast<size_t>((kLat + 1) * kZCols));
      cap_ao.reserve(static_cast<size_t>((kLat + 1) * kZCols));
      const uint8_t m_afms = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
      const uint8_t m_tzpz = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGlandularStroma);
      const uint8_t m_czsc = static_cast<uint8_t>(BoneMaterialKind::ReproductiveJunctionalZone);
      const uint8_t m_caps = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad);

      for (int ir = 0; ir <= kLat; ++ir) {
        const float v = static_cast<float>(ir) / static_cast<float>(kLat);  // 0 = apex, 1 = bladder base
        const V3 p_ant = pts[static_cast<size_t>(ir * kLonUse)];
        const V3 p_post = pts[static_cast<size_t>(ir * kLonUse + (kLonUse - 1))];
        // Transition Zone sits proximal to Verumontanum (v > 0.42) and expands smoothly in Berry BPH!
        const float tz_w = smoothstep01((v - 0.42f) / 0.16f) * (0.20f + 0.24f * age_u);
        // Conical Central Zone wedge sits at posterior base (v > 0.46) wrapping the ejaculatory duct!
        const float cz_w = smoothstep01((v - 0.46f) / 0.32f) * (0.28f - 0.08f * age_u);
        const float f_afms = 0.17f;
        const float f_tz1  = std::min(0.62f, f_afms + tz_w);
        const float f_sc   = std::min(0.66f, f_tz1 + (tz_w > 0.08f ? 0.032f : 0.002f));
        const float f_cz1  = std::min(0.88f, f_sc + cz_w);
        const float fr[kZCols] = {0.0f, 0.04f, f_afms, 0.5f * (f_afms + f_tz1), f_tz1, f_sc, f_cz1,
                                  0.5f * (f_cz1 + 0.96f), 0.96f, 1.0f};
        const bool in_tz = (tz_w > 0.08f);
        const bool in_cz = (cz_w > 0.06f);
        const uint8_t mrow[kZCols] = {
            m_caps, m_caps, m_afms,
            in_tz ? m_tzpz : m_afms, in_tz ? m_tzpz : m_afms,
            in_tz ? m_czsc : m_tzpz,  // Clean Surgical Capsule ONLY around active TZ (zero stray apical streak!)
            in_cz ? m_czsc : m_tzpz,  // Conical dark Central Zone!
            m_tzpz, m_tzpz, m_caps,   // Outer Peripheral Zone + thin fibrous capsule rim!
        };
        const uint8_t arow[kZCols] = {240u, 234u, 224u, 236u, 228u, static_cast<uint8_t>(in_tz ? 186u : 226u), 202u, 228u, 222u, 236u};
        for (int c = 0; c < kZCols; ++c) {
          cap_p.push_back(lerp3(p_ant, p_post, fr[c]));
          cap_m.push_back(mrow[c]);
          cap_ao.push_back(arow[c]);
        }
      }
      for (int ir = 0; ir < kLat; ++ir) {
        for (int b = 0; b < kZCols - 1; ++b) {
          const uint32_t a = static_cast<uint32_t>(ir * kZCols + b);
          const uint32_t bb = a + 1u;
          const uint32_t c = static_cast<uint32_t>((ir + 1) * kZCols + b);
          const uint32_t d = c + 1u;
          cap_t.push_back(a); cap_t.push_back(c); cap_t.push_back(d);
          cap_t.push_back(a); cap_t.push_back(d); cap_t.push_back(bb);
        }
      }
      append_submesh(out_mesh, cap_p, cap_t, cap_m, cap_ao, j_pelv);

      // Sculpted Low-Relief BPH Adenomatous Transition-Zone Nodules on cut face in older adult prostate!
      if (age_u > 0.25f) {
        for (int bn = 0; bn < 6; ++bn) {
          const float by = (0.14f + 0.13f * static_cast<float>(bn % 4)) * ry_base;
          const float bz = (0.10f + 0.18f * static_cast<float>(bn / 2)) * rz_base;
          const float br = (0.0021f + 0.0013f * age_u * (0.7f + 0.3f * static_cast<float>(bn % 3))) * h_scale;
          append_ellipsoid(out_mesh, prost_ctr + V3{-0.00014f, by, bz},
                           V3{0.00042f * h_scale, 0.0f, 0.0f}, V3{0.0f, br, 0.0f}, V3{0.0f, 0.0f, br * 0.88f},
                           10, 12, BoneMaterialKind::ReproductiveGlandularStroma, 236u, j_pelv);
        }
      }

      // True 35-Degree Angulated Prostatic + Membranous Urethra w/ Urethral Crest, Verumontanum,
      // Recessed Prostatic Utricle & Strictly Internal 16 mm Oblique Ejaculatory Duct!
      std::vector<V3> ur_p(28);
      std::vector<float> ur_r(28);
      const float y_ur_top = +0.86f * ry_base;
      const float y_ur_bot = -ry_base - 0.0195f * h_scale;
      for (int k = 0; k < 28; ++k) {
        const float t = static_cast<float>(k) / 27.0f;
        const float y_u = y_ur_top + (y_ur_bot - y_ur_top) * t;
        // Authentic 35-deg anterior angulation right at the Verumontanum (t = 0.35)!
        float z_u = 0.0f;
        if (t < 0.35f) {
          const float tt = t / 0.35f;
          z_u = (0.20f - 0.36f * tt) * rz_base;
        } else if (t < 0.64f) {
          const float tt = (t - 0.35f) / 0.29f;
          z_u = (-0.16f + 0.28f * tt) * rz_base;
        } else {
          const float tt = (t - 0.64f) / 0.36f;
          z_u = 0.12f * rz_base + 0.0020f * tt * h_scale;
        }
        ur_p[static_cast<size_t>(k)] = prost_ctr + V3{-0.00050f, y_u, z_u};
        const float veru = 1.0f + 0.42f * std::exp(-std::pow((t - 0.35f) / 0.075f, 2.0f));
        const float memb = (t > 0.64f) ? 0.88f : 1.0f;
        ur_r[static_cast<size_t>(k)] = (0.00180f * veru * memb) * h_scale;
      }
      append_round_tube(out_mesh, ur_p, ur_r, 14, BoneMaterialKind::ReproductiveMucosa, 234u, j_pelv);

      // Elevated Verumontanum (`Colliculus seminalis`) + Recessed Midline Prostatic Utricle (`Utriculus prostaticus`)!
      const V3 veru_c = ur_p[10] + V3{-0.0006f, 0.0f, -0.0014f * h_scale};
      append_ellipsoid(out_mesh, veru_c,
                       V3{0.0014f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.0034f * h_scale, 0.0f}, V3{0.0f, 0.0f, 0.0018f * h_scale},
                       10, 12, BoneMaterialKind::ReproductiveMucosa, 236u, j_pelv);
      // Tiny dark Prostatic Utricle pocket on Verumontanum crest!
      append_ellipsoid(out_mesh, veru_c + V3{-0.0011f * h_scale, 0.0f, 0.0003f * h_scale},
                       V3{0.00055f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.0010f * h_scale, 0.0f}, V3{0.0f, 0.0f, 0.00075f * h_scale},
                       8, 10, BoneMaterialKind::ReproductiveJunctionalZone, 118u, j_pelv);

      // Strictly Internal 16 mm Oblique Ejaculatory Duct (1.8 mm -> 1.0 mm) through dark Central Zone into Verumontanum!
      uint8_t dummy_ao = 220u;
      const V3 post_base = eval_prostate_pt(+0.56f, kPi, dummy_ao);
      const V3 ej0{prost_ctr.x - 0.0006f, post_base.y - 0.0012f * h_scale, post_base.z + 0.0020f * h_scale};
      const V3 ej1 = veru_c + V3{0.0f, -0.0004f * h_scale, -0.0005f * h_scale};
      std::vector<V3> ej_p(14);
      std::vector<float> ej_r(14);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        ej_p[static_cast<size_t>(k)] = lerp3(ej0, ej1, t) + V3{0.0f, 0.0010f * std::sin(kPi * t) * h_scale, 0.0f};
        ej_r[static_cast<size_t>(k)] = (0.00095f - 0.00032f * t) * h_scale;
      }
      append_round_tube(out_mesh, ej_p, ej_r, 10, BoneMaterialKind::ReproductiveGonad, 232u, j_pelv);

      // Flush integrated External Rhabdosphincter half-sleeve along membranous urethra
      std::vector<V3> rhab_p(10);
      std::vector<float> rhab_r(10);
      for (int k = 0; k < 10; ++k) {
        const float t = static_cast<float>(k) / 9.0f;
        rhab_p[static_cast<size_t>(k)] = prost_ctr + V3{0.0002f, -ry_base * (0.94f + 0.56f * t), +0.0020f * h_scale};
        rhab_r[static_cast<size_t>(k)] = (0.0036f * std::sin(kPi * (0.15f + 0.70f * t))) * h_scale;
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
    const V3 cauda_end =
        append_testis_epididymis_cord(out_mesh, testis_ctr, sup_ing_ring, sgn, h_scale, sagittal_cutaway, j_pelv);

    // 2C. Complete Continuous Pelvic -> Inguinal -> Scrotal Vas Deferens + Sacculated Ampulla + Artery of Vas!
    {
      const V3 cord_up   = lerp3(cauda_end, sup_ing_ring, 0.55f) + V3{sgn * 0.003f * h_scale, 0.0f, -0.002f * h_scale};
      const V3 deep_ing{
          prost_ctr.x + sgn * 0.048f * h_scale,
          sym_top_y + 0.040f * h_scale,
          pf.valid ? (pf.sym_post_z - 0.010f * h_scale) : (prost_ctr.z + 0.018f * h_scale),
      };
      const V3 pelv_arch{prost_ctr.x + sgn * 0.028f * h_scale, prost_ctr.y + 0.045f * h_scale, prost_ctr.z - 0.002f * h_scale};
      const V3 amp_mid{prost_ctr.x + sgn * 0.0115f * h_scale, prost_ctr.y + 0.031f * h_scale, prost_ctr.z - 0.0145f * h_scale};
      const V3 amp_end = prost_ctr + V3{sgn * 0.0038f * h_scale, +0.62f * ry_base, -0.58f * rz_base};

      const std::vector<V3> vd_ctrl = {cauda_end, cord_up, sup_ing_ring, deep_ing, pelv_arch, amp_mid, amp_end};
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
        va_pts[static_cast<size_t>(k)] = vd_pts[static_cast<size_t>(k)] +
                                         V3{-sgn * 0.0016f * h_scale, -0.0008f * h_scale, 0.0010f * h_scale};
      }
      append_round_tube(out_mesh, vd_pts, vd_r, 12, BoneMaterialKind::ReproductiveGonad, 232u, j_pelv);
      append_round_tube(out_mesh, va_pts, va_r, 6,  BoneMaterialKind::SystemicArtery,   228u, j_pelv);
    }

    // 2D. Capsule-Hugging Neurovascular Bundle of Walsh (sampled directly off Prostate at 5 & 7 o'clock!)
    {
      constexpr int kNvPts = 24;
      std::vector<V3> nvb_a(kNvPts), nvb_v(kNvPts), nvb_n(kNvPts);
      std::vector<float> r_a(kNvPts), r_v(kNvPts), r_n(kNvPts);
      const float th_walsh = (sgn > 0.0f) ? (0.68f * kPi) : (1.32f * kPi);
      for (int k = 0; k < kNvPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kNvPts - 1);
        const float phi = 0.72f - 1.48f * t;
        const float weave = 0.00042f * std::sin(t * kPi * 4.0f) * h_scale;
        uint8_t dummy_ao = 220u;
        const V3 surf_p = eval_prostate_pt(phi, th_walsh, dummy_ao);
        const V3 out_n = norm3(surf_p - prost_ctr);
        const V3 tang_lat = norm3(cross3(V3{0.0f, 1.0f, 0.0f}, out_n));
        const V3 base_c = surf_p + out_n * (0.00080f * h_scale);
        nvb_a[static_cast<size_t>(k)] = base_c + tang_lat * weave;
        nvb_v[static_cast<size_t>(k)] = base_c + tang_lat * (sgn * 0.00125f * h_scale - weave * 0.6f) + out_n * (0.00022f * h_scale);
        nvb_n[static_cast<size_t>(k)] = base_c - tang_lat * (sgn * 0.00115f * h_scale + weave * 0.5f);
        const float end_t = std::sqrt(std::max(0.18f, std::sin(kPi * (0.06f + 0.88f * t))));
        r_a[static_cast<size_t>(k)] = 0.00065f * end_t * h_scale;
        r_v[static_cast<size_t>(k)] = 0.00084f * end_t * h_scale;
        r_n[static_cast<size_t>(k)] = 0.00055f * end_t * h_scale;
      }
      append_round_tube(out_mesh, nvb_a, r_a, 8, BoneMaterialKind::SystemicArtery,  228u, j_pelv);
      append_round_tube(out_mesh, nvb_v, r_v, 8, BoneMaterialKind::SystemicVein,    220u, j_pelv);
      append_round_tube(out_mesh, nvb_n, r_n, 8, BoneMaterialKind::PeripheralNerve, 232u, j_pelv);
    }

    // 2E. Paired Compound Multi-Lobular Bulbourethral (Cowper's) Gland (~6.8 mm) + Excretory Duct
    {
      const V3 cowper_ctr = prost_ctr + V3{sgn * 0.0058f * h_scale, -ry_base - 0.0072f * h_scale, -0.0022f * h_scale};
      append_ellipsoid(out_mesh, cowper_ctr,
                       V3{0.0031f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.0029f * h_scale, 0.0f}, V3{0.0f, 0.0f, 0.0028f * h_scale},
                       10, 12, BoneMaterialKind::AdrenalGland, 226u, j_pelv);
      append_ellipsoid(out_mesh, cowper_ctr + V3{sgn * 0.0014f * h_scale, +0.0013f * h_scale, -0.0010f * h_scale},
                       V3{0.0019f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.0018f * h_scale, 0.0f}, V3{0.0f, 0.0f, 0.0017f * h_scale},
                       8, 10, BoneMaterialKind::AdrenalGland, 230u, j_pelv);
      append_ellipsoid(out_mesh, cowper_ctr + V3{-sgn * 0.0010f * h_scale, -0.0012f * h_scale, -0.0012f * h_scale},
                       V3{0.0017f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.0016f * h_scale, 0.0f}, V3{0.0f, 0.0f, 0.0016f * h_scale},
                       8, 10, BoneMaterialKind::AdrenalGland, 224u, j_pelv);
      std::vector<V3> cd_p(12);
      std::vector<float> cd_r(12, 0.00060f * h_scale);
      const V3 cd_end = prost_ctr + V3{sgn * 0.0012f * h_scale, -ry_base - 0.0172f * h_scale, +0.0028f * h_scale};
      for (int k = 0; k < 12; ++k) {
        const float t = static_cast<float>(k) / 11.0f;
        cd_p[static_cast<size_t>(k)] = lerp3(cowper_ctr, cd_end, t) +
            V3{sgn * 0.0009f * std::sin(kPi * t) * h_scale, 0.0f, 0.0010f * std::sin(kPi * t) * h_scale};
      }
      append_round_tube(out_mesh, cd_p, cd_r, 8, BoneMaterialKind::ReproductiveMucosa, 226u, j_pelv);
    }

    // 2F. Paired Anterior Puboprostatic Ligaments (fibrous bands anchoring anterior prostatic apex to pubic fascia)
    if (!sagittal_cutaway) {
      uint8_t dummy_ao = 220u;
      const float th_pp = (sgn > 0.0f) ? 0.28f : (2.0f * kPi - 0.28f);
      const V3 pp0 = eval_prostate_pt(-0.34f, th_pp, dummy_ao);
      const V3 pp1 = pp0 + V3{sgn * 0.0018f * h_scale, +0.0015f * h_scale, +0.0072f * h_scale};
      append_smooth_tube(out_mesh, {pp0, lerp3(pp0, pp1, 0.5f), pp1},
                         {0.0016f * h_scale, 0.0015f * h_scale, 0.0011f * h_scale},
                         {0.0009f * h_scale, 0.0008f * h_scale, 0.0006f * h_scale},
                         8, BoneMaterialKind::ReproductivePeritonealFold, 224u, j_pelv);
    }
  }

  // 2G. Flush Capsule-Conforming Anterior Prostatic Venous Plexus of Santorini (Main Arcade + 2 Tributaries!)
  {
    const int n_sv = sagittal_cutaway ? 16 : 28;
    std::vector<V3> sant_p(static_cast<size_t>(n_sv));
    std::vector<float> sant_r(static_cast<size_t>(n_sv));
    for (int k = 0; k < n_sv; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(n_sv - 1);
      const float th = sagittal_cutaway ? (0.14f + 1.06f * t) : (-1.18f + 2.36f * t);
      const float phi = -0.52f + 0.48f * std::fabs(std::sin(th));
      uint8_t dummy_ao = 220u;
      const V3 sp = eval_prostate_pt(phi, (th < 0.0f) ? (2.0f * kPi + th) : th, dummy_ao);
      const V3 out_n = norm3(sp - prost_ctr);
      sant_p[static_cast<size_t>(k)] = sp + out_n * (0.00090f * h_scale);
      const float tap = std::sqrt(std::max(0.22f, std::sin(kPi * (0.05f + 0.90f * t))));
      sant_r[static_cast<size_t>(k)] = 0.00098f * tap * h_scale;
    }
    append_round_tube(out_mesh, sant_p, sant_r, 8, BoneMaterialKind::SystemicVein, 218u, j_pelv);
  }
#else
  (void)out_mesh; (void)prost_ctr_in; (void)pf; (void)bph_s; (void)h_scale;
  (void)age_u; (void)sagittal_cutaway; (void)j_pelv;
#endif
}

}  // namespace bs::anatomy
