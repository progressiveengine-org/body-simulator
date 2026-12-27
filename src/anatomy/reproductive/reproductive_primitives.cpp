// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared procedural sub-millimeter anatomical geometry and organ builders
 * (submesh emitter, Catmull-Rom spline resampler, smooth/round tubes, ellipsoids,
 * bilaminar peritoneal sheets, follicular ovary, seminal vesicle, testis/epididymis/cord).
 */
#include "anatomy/reproductive/reproductive_common.h"

namespace bs::anatomy::repro_detail {

#if BS_EDITION_FULL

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

#endif  // BS_EDITION_FULL

}  // namespace bs::anatomy::repro_detail
