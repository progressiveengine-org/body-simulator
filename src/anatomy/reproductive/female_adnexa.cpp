// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Sub-millimeter adult Female Bilateral Adnexa: 4-zone Bishop-transport Fallopian Tubes +
 * velvety ruffled fimbrial petals, watertight follicular Ovaries (22y reproductive vs smooth
 * atrophic 90y postmenopausal) + cutaway, watertight Broad Ligament, round/uterosacral/cardinal
 * folds, and corkscrew Uterine & Ovarian vascular pedicles.
 */
#include "anatomy/reproductive/reproductive_common.h"

#include "core/parallel_for.h"

namespace bs::anatomy::repro_detail {

#if BS_EDITION_FULL

namespace {

// Deterministic double-precision area-weighted smooth vertex normals (1T == 8T; sub-mm safe).
std::vector<V3> compute_smooth_normals_adx(const std::vector<V3>& pts, const std::vector<uint32_t>& tris) {
  const size_t nv = pts.size();
  const size_t nt = tris.size() / 3u;
  std::vector<V3> nrm(nv, {0.0f, 1.0f, 0.0f});
  if (nv < 3u || nt == 0u) return nrm;
  struct D3 { double x = 0.0, y = 0.0, z = 0.0; };
  std::vector<D3> acc(nv);
  auto face_cross = [&](uint32_t a, uint32_t b, uint32_t c) -> D3 {
    const double e1x = static_cast<double>(pts[b].x) - static_cast<double>(pts[a].x);
    const double e1y = static_cast<double>(pts[b].y) - static_cast<double>(pts[a].y);
    const double e1z = static_cast<double>(pts[b].z) - static_cast<double>(pts[a].z);
    const double e2x = static_cast<double>(pts[c].x) - static_cast<double>(pts[a].x);
    const double e2y = static_cast<double>(pts[c].y) - static_cast<double>(pts[a].y);
    const double e2z = static_cast<double>(pts[c].z) - static_cast<double>(pts[a].z);
    return {e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x};
  };
  if (nt >= 1000u) {
    std::vector<D3> fcr(nt);
    bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) {
        const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
        if (a < nv && bb < nv && c < nv) fcr[t] = face_cross(a, bb, c);
      }
    }, 128u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || bb >= nv || c >= nv) continue;
      for (uint32_t idx : {a, bb, c}) {
        acc[idx].x += fcr[t].x; acc[idx].y += fcr[t].y; acc[idx].z += fcr[t].z;
      }
    }
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const double l = std::sqrt(acc[i].x * acc[i].x + acc[i].y * acc[i].y + acc[i].z * acc[i].z);
        nrm[i] = (l > 1e-24) ? V3{static_cast<float>(acc[i].x / l), static_cast<float>(acc[i].y / l), static_cast<float>(acc[i].z / l)}
                             : V3{0.0f, 1.0f, 0.0f};
      }
    }, 256u);
  } else {
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || bb >= nv || c >= nv) continue;
      const D3 cr = face_cross(a, bb, c);
      for (uint32_t idx : {a, bb, c}) {
        acc[idx].x += cr.x; acc[idx].y += cr.y; acc[idx].z += cr.z;
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      const double l = std::sqrt(acc[i].x * acc[i].x + acc[i].y * acc[i].y + acc[i].z * acc[i].z);
      nrm[i] = (l > 1e-24) ? V3{static_cast<float>(acc[i].x / l), static_cast<float>(acc[i].y / l), static_cast<float>(acc[i].z / l)}
                           : V3{0.0f, 1.0f, 0.0f};
    }
  }
  return nrm;
}

void append_submesh_adx(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& pts,
    const std::vector<uint32_t>& tris,
    const std::vector<uint8_t>& mat_v,
    const std::vector<uint8_t>& ao_v,
    uint8_t j_pelv) {
  const size_t nv = pts.size();
  if (nv < 3u || tris.size() < 3u) return;
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  const std::vector<V3> nrm = compute_smooth_normals_adx(pts, tris);

  mesh.positions.reserve(mesh.positions.size() + nv * 3u);
  mesh.normals.reserve(mesh.normals.size() + nv * 3u);
  mesh.vertex_ao.reserve(mesh.vertex_ao.size() + nv);
  mesh.vertex_material.reserve(mesh.vertex_material.size() + nv);
  mesh.vertex_joint_id.reserve(mesh.vertex_joint_id.size() + nv);
  mesh.vertex_joint_id_b.reserve(mesh.vertex_joint_id_b.size() + nv);
  mesh.vertex_joint_w_a.reserve(mesh.vertex_joint_w_a.size() + nv);
  for (size_t i = 0u; i < nv; ++i) {
    mesh.positions.push_back(pts[i].x);
    mesh.positions.push_back(pts[i].y);
    mesh.positions.push_back(pts[i].z);
    mesh.normals.push_back(nrm[i].x);
    mesh.normals.push_back(nrm[i].y);
    mesh.normals.push_back(nrm[i].z);
    mesh.vertex_ao.push_back((i < ao_v.size()) ? ao_v[i] : static_cast<uint8_t>(224u));
    mesh.vertex_material.push_back((i < mat_v.size()) ? mat_v[i] : static_cast<uint8_t>(mesh.material));
    mesh.vertex_joint_id.push_back(j_pelv);
    mesh.vertex_joint_id_b.push_back(j_pelv);
    mesh.vertex_joint_w_a.push_back(1.0f);
  }
  mesh.indices.reserve(mesh.indices.size() + tris.size());
  for (size_t i = 0u; i + 2u < tris.size(); i += 3u) {
    const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
    mesh.indices.push_back(base + a);
    mesh.indices.push_back(base + b);
    mesh.indices.push_back(base + c);
  }
}

void merge_bone_mesh_adx(ProceduralBoneMesh& dst, const ProceduralBoneMesh& src) {
  if (src.positions.empty() || src.indices.empty()) return;
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  dst.positions.insert(dst.positions.end(), src.positions.begin(), src.positions.end());
  dst.normals.insert(dst.normals.end(), src.normals.begin(), src.normals.end());
  dst.vertex_ao.insert(dst.vertex_ao.end(), src.vertex_ao.begin(), src.vertex_ao.end());
  dst.vertex_material.insert(dst.vertex_material.end(), src.vertex_material.begin(), src.vertex_material.end());
  dst.vertex_joint_id.insert(dst.vertex_joint_id.end(), src.vertex_joint_id.begin(), src.vertex_joint_id.end());
  dst.vertex_joint_id_b.insert(dst.vertex_joint_id_b.end(), src.vertex_joint_id_b.begin(), src.vertex_joint_id_b.end());
  dst.vertex_joint_w_a.insert(dst.vertex_joint_w_a.end(), src.vertex_joint_w_a.begin(), src.vertex_joint_w_a.end());
  dst.indices.reserve(dst.indices.size() + src.indices.size());
  for (uint32_t idx : src.indices) dst.indices.push_back(base + idx);
}

// Single-pole watertight ellipsoid (open_edges == 0, deg == 0, inv == 0).
void append_watertight_ellipsoid_adx(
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
  if (lat < 3 || lon < 4) return;
  if (dot3(cross3(ex, ey), ez) < 0.0f) ez = ez * -1.0f;

  const int n_int = lat - 1;
  std::vector<V3> pts;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(n_int * lon + 2));

  const uint32_t p_south = 0u;
  pts.push_back(ctr - ez);
  for (int ir = 1; ir < lat; ++ir) {
    const float phi = -0.5f * kPi + kPi * (static_cast<float>(ir) / static_cast<float>(lat));
    const float cp = std::cos(phi), sp = std::sin(phi);
    for (int is = 0; is < lon; ++is) {
      const float th = (2.0f * kPi * static_cast<float>(is)) / static_cast<float>(lon);
      pts.push_back(ctr + ex * (cp * std::cos(th)) + ey * (cp * std::sin(th)) + ez * sp);
    }
  }
  const uint32_t p_north = static_cast<uint32_t>(pts.size());
  pts.push_back(ctr + ez);

  const uint32_t r0 = 1u;
  for (int is = 0; is < lon; ++is) {
    const uint32_t sn = static_cast<uint32_t>((is + 1) % lon);
    tris.push_back(p_south); tris.push_back(r0 + sn); tris.push_back(r0 + static_cast<uint32_t>(is));
  }
  for (int ir = 0; ir + 1 < n_int; ++ir) {
    const uint32_t rA = 1u + static_cast<uint32_t>(ir * lon);
    const uint32_t rB = 1u + static_cast<uint32_t>((ir + 1) * lon);
    for (int is = 0; is < lon; ++is) {
      const uint32_t sn = static_cast<uint32_t>((is + 1) % lon);
      tris.push_back(rA + static_cast<uint32_t>(is)); tris.push_back(rA + sn); tris.push_back(rB + sn);
      tris.push_back(rA + static_cast<uint32_t>(is)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(is));
    }
  }
  const uint32_t r_last = 1u + static_cast<uint32_t>((n_int - 1) * lon);
  for (int is = 0; is < lon; ++is) {
    const uint32_t sn = static_cast<uint32_t>((is + 1) % lon);
    tris.push_back(p_north); tris.push_back(r_last + static_cast<uint32_t>(is)); tris.push_back(r_last + sn);
  }
  const size_t nv = pts.size();
  append_submesh_adx(mesh, pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)),
                     std::vector<uint8_t>(nv, ao_val), j_pelv);
}

// Twist-free Bishop parallel-transport watertight tube with domed end caps (open_edges == 0, inv == 0).
void append_bishop_tube(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& path,
    const std::vector<float>& rx,
    const std::vector<float>& ry,
    int segs,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv) {
  const int nr = static_cast<int>(path.size());
  if (nr < 2 || segs < 5 || rx.size() != path.size() || ry.size() != path.size()) return;

  std::vector<V3> u_fr(static_cast<size_t>(nr)), v_fr(static_cast<size_t>(nr)), t_fr(static_cast<size_t>(nr));
  V3 prev_u{1.0f, 0.0f, 0.0f}, prev_t{};
  for (int i = 0; i < nr; ++i) {
    const V3 tang = (i == 0) ? norm3(path[1] - path[0])
                             : ((i + 1 == nr) ? norm3(path[static_cast<size_t>(nr - 1)] - path[static_cast<size_t>(nr - 2)])
                                              : norm3(path[static_cast<size_t>(i + 1)] - path[static_cast<size_t>(i - 1)]));
    V3 u_ax;
    if (i == 0) {
      const V3 ref = (std::fabs(tang.x) < 0.85f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f};
      u_ax = norm3(ref - tang * dot3(ref, tang));
    } else {
      const V3 b = cross3(prev_t, tang);
      const float bl = len3(b);
      if (bl > 1e-6f) {
        const V3 k = b * (1.0f / bl);
        const float ca = std::clamp(dot3(prev_t, tang), -1.0f, 1.0f);
        const float sa = std::sqrt(std::max(0.0f, 1.0f - ca * ca));
        u_ax = prev_u * ca + cross3(k, prev_u) * sa + k * (dot3(k, prev_u) * (1.0f - ca));
      } else {
        u_ax = prev_u;
      }
      u_ax = norm3(u_ax - tang * dot3(u_ax, tang));
    }
    prev_u = u_ax;
    prev_t = tang;
    t_fr[static_cast<size_t>(i)] = tang;
    u_fr[static_cast<size_t>(i)] = u_ax;
    v_fr[static_cast<size_t>(i)] = norm3(cross3(tang, u_ax));
  }

  const int total_r = nr + 2;
  std::vector<V3> pts;
  std::vector<uint8_t> ao_v;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(total_r * segs + 2));
  ao_v.reserve(static_cast<size_t>(total_r * segs + 2));

  const float r0_cap = 0.50f * (rx.front() + ry.front());
  const float r1_cap = 0.50f * (rx.back() + ry.back());

  // Curvature-safe radius guard so consecutive cross-section rings never self-cross on tight bends (`inv == 0`)!
  std::vector<float> rx_s = rx, ry_s = ry;
  for (int i = 1; i + 1 < nr; ++i) {
    const float d0 = len3(path[static_cast<size_t>(i)] - path[static_cast<size_t>(i - 1)]);
    const float d1 = len3(path[static_cast<size_t>(i + 1)] - path[static_cast<size_t>(i)]);
    const float min_d = std::min(d0, d1);
    const V3 t0 = norm3(path[static_cast<size_t>(i)] - path[static_cast<size_t>(i - 1)]);
    const V3 t1 = norm3(path[static_cast<size_t>(i + 1)] - path[static_cast<size_t>(i)]);
    const float bend = 0.5f * len3(t1 - t0);
    if (bend > 0.015f && min_d > 1e-6f) {
      const float r_lim = 0.28f * min_d / bend;
      const float r_max = std::max(rx_s[static_cast<size_t>(i)], ry_s[static_cast<size_t>(i)]);
      if (r_max > r_lim) {
        const float sc = std::max(0.12f, r_lim / r_max);
        rx_s[static_cast<size_t>(i)] *= sc;
        ry_s[static_cast<size_t>(i)] *= sc;
      }
    }
  }
  for (int rp = 0; rp < 2; ++rp) {
    std::vector<float> rxt = rx_s, ryt = ry_s;
    for (int i = 1; i + 1 < nr; ++i) {
      const size_t idx = static_cast<size_t>(i);
      rxt[idx] = std::min(rx_s[idx], 0.5f * rx_s[idx] + 0.25f * (rx_s[idx - 1u] + rx_s[idx + 1u]));
      ryt[idx] = std::min(ry_s[idx], 0.5f * ry_s[idx] + 0.25f * (ry_s[idx - 1u] + ry_s[idx + 1u]));
    }
    rx_s.swap(rxt);
    ry_s.swap(ryt);
  }
  rx_s[0] = std::min(rx_s[0], rx_s[1] * 1.15f); ry_s[0] = std::min(ry_s[0], ry_s[1] * 1.15f);
  rx_s[static_cast<size_t>(nr - 1)] = std::min(rx_s[static_cast<size_t>(nr - 1)], rx_s[static_cast<size_t>(nr - 2)] * 1.15f);
  ry_s[static_cast<size_t>(nr - 1)] = std::min(ry_s[static_cast<size_t>(nr - 1)], ry_s[static_cast<size_t>(nr - 2)] * 1.15f);

  auto emit_ring = [&](const V3& c, const V3& ua, const V3& va, float rxi, float ryi) {
    for (int s = 0; s < segs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      pts.push_back(c + ua * (rxi * std::cos(a)) + va * (ryi * std::sin(a)));
      ao_v.push_back(ao_val);
    }
  };

  emit_ring(path.front() - t_fr.front() * (r0_cap * 0.45f), u_fr.front(), v_fr.front(),
            rx_s.front() * 0.68f, ry_s.front() * 0.68f);
  for (int i = 0; i < nr; ++i) {
    emit_ring(path[static_cast<size_t>(i)], u_fr[static_cast<size_t>(i)], v_fr[static_cast<size_t>(i)],
              rx_s[static_cast<size_t>(i)], ry_s[static_cast<size_t>(i)]);
  }
  emit_ring(path.back() + t_fr.back() * (r1_cap * 0.45f), u_fr.back(), v_fr.back(),
            rx_s.back() * 0.68f, ry_s.back() * 0.68f);

  const uint32_t c0 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.front() - t_fr.front() * (r0_cap * 0.72f));
  ao_v.push_back(ao_val);
  const uint32_t c1 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.back() + t_fr.back() * (r1_cap * 0.72f));
  ao_v.push_back(ao_val);

  for (int i = 0; i + 1 < total_r; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * segs);
    const uint32_t rB = static_cast<uint32_t>((i + 1) * segs);
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
      tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((total_r - 1) * segs);
  for (int s = 0; s < segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
    tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
    tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
  }
  const size_t nv = pts.size();
  append_submesh_adx(mesh, pts, tris, std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)), ao_v, j_pelv);
}

void append_bishop_round_tube(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& path,
    const std::vector<float>& r,
    int segs,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv) {
  append_bishop_tube(mesh, path, r, r, segs, mat, ao_val, j_pelv);
}

// Watertight bilaminar peritoneal sheet with rounded mid-rim ring (open_edges == 0, inv == 0!).
void append_watertight_peritoneal_sheet(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& grid,
    int nu,
    int nv_g,
    float thickness_m,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv) {
  if (nu < 2 || nv_g < 2 || grid.size() != static_cast<size_t>(nu * nv_g)) return;
  const size_t n = static_cast<size_t>(nu * nv_g);
  std::vector<V3> nrm(n, V3{0.0f, 0.0f, 1.0f});
  auto at = [&](int iu, int iv) -> const V3& { return grid[static_cast<size_t>(iu * nv_g + iv)]; };
  for (int iu = 0; iu < nu; ++iu) {
    for (int iv = 0; iv < nv_g; ++iv) {
      const V3 du = at(std::min(nu - 1, iu + 1), iv) - at(std::max(0, iu - 1), iv);
      const V3 dv = at(iu, std::min(nv_g - 1, iv + 1)) - at(iu, std::max(0, iv - 1));
      const V3 c = cross3(du, dv);
      nrm[static_cast<size_t>(iu * nv_g + iv)] = (len3(c) > 1e-7f) ? norm3(c) : V3{0.0f, 0.0f, 1.0f};
    }
  }
  const float ht = 0.5f * thickness_m;
  std::vector<V3> pts(n * 2u);
  std::vector<uint8_t> ao(n * 2u, ao_val);
  for (int iu = 0; iu < nu; ++iu) {
    for (int iv = 0; iv < nv_g; ++iv) {
      const size_t idx = static_cast<size_t>(iu * nv_g + iv);
      pts[idx] = grid[idx] + nrm[idx] * ht;
      pts[n + idx] = grid[idx] - nrm[idx] * ht;
      const float tu = static_cast<float>(iu) / static_cast<float>(nu - 1);
      const float tv = static_cast<float>(iv) / static_cast<float>(nv_g - 1);
      const float shade = 0.88f + 0.12f * std::sin(kPi * tu) * std::sin(kPi * tv);
      const uint8_t av = static_cast<uint8_t>(std::clamp(static_cast<float>(ao_val) * shade, 165.0f, 248.0f));
      ao[idx] = av;
      ao[n + idx] = static_cast<uint8_t>(static_cast<float>(av) * 0.94f);
    }
  }

  // Ordered closed perimeter loop of `(iu, iv)` grid indices (CCW around front face so rim expands outward)
  struct PerimPt { uint32_t idx; int iu; int iv; };
  std::vector<PerimPt> perim;
  perim.reserve(static_cast<size_t>(2 * (nu + nv_g - 2)));
  for (int iv = nv_g - 1; iv > 0; --iv) perim.push_back({static_cast<uint32_t>(iv), 0, iv});
  for (int iu = 0; iu + 1 < nu; ++iu) perim.push_back({static_cast<uint32_t>(iu * nv_g), iu, 0});
  for (int iv = 0; iv + 1 < nv_g; ++iv) perim.push_back({static_cast<uint32_t>((nu - 1) * nv_g + iv), nu - 1, iv});
  for (int iu = nu - 1; iu > 0; --iu) perim.push_back({static_cast<uint32_t>(iu * nv_g + (nv_g - 1)), iu, nv_g - 1});

  // Rounded mid-rim ring pushed strictly outward away from the sheet interior (ZERO corner inversions!)
  const uint32_t rim_base = static_cast<uint32_t>(pts.size());
  const size_t np = perim.size();
  pts.reserve(pts.size() + np);
  ao.reserve(ao.size() + np);
  for (size_t k = 0u; k < np; ++k) {
    const PerimPt& pp = perim[k];
    const int iu_in = (pp.iu == 0) ? 1 : ((pp.iu == nu - 1) ? (nu - 2) : pp.iu);
    const int iv_in = (pp.iv == 0) ? 1 : ((pp.iv == nv_g - 1) ? (nv_g - 2) : pp.iv);
    const V3& pc = grid[pp.idx];
    const V3& pin = at(iu_in, iv_in);
    V3 out_rim = pc - pin;
    out_rim = out_rim - nrm[pp.idx] * dot3(out_rim, nrm[pp.idx]);
    out_rim = (len3(out_rim) > 1e-7f) ? norm3(out_rim) : norm3(cross3(grid[perim[(k + 1u) % np].idx] - grid[perim[(k + np - 1u) % np].idx], nrm[pp.idx]));
    pts.push_back(pc + out_rim * (ht * 0.90f));
    ao.push_back(static_cast<uint8_t>(std::max<int>(165, static_cast<int>(ao[pp.idx]) - 6)));
  }

  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((nu - 1) * (nv_g - 1) * 12) + np * 12u);
  const uint32_t off = static_cast<uint32_t>(n);
  for (int iu = 0; iu + 1 < nu; ++iu) {
    for (int iv = 0; iv + 1 < nv_g; ++iv) {
      const uint32_t a = static_cast<uint32_t>(iu * nv_g + iv);
      const uint32_t b = static_cast<uint32_t>((iu + 1) * nv_g + iv);
      const uint32_t c = static_cast<uint32_t>((iu + 1) * nv_g + (iv + 1));
      const uint32_t d = static_cast<uint32_t>(iu * nv_g + (iv + 1));
      tris.push_back(a); tris.push_back(b); tris.push_back(c);
      tris.push_back(a); tris.push_back(c); tris.push_back(d);
      tris.push_back(off + a); tris.push_back(off + c); tris.push_back(off + b);
      tris.push_back(off + a); tris.push_back(off + d); tris.push_back(off + c);
    }
  }
  for (size_t k = 0u; k < np; ++k) {
    const size_t kn = (k + 1u) % np;
    const uint32_t f0 = perim[k].idx, f1 = perim[kn].idx;
    const uint32_t m0 = rim_base + static_cast<uint32_t>(k);
    const uint32_t m1 = rim_base + static_cast<uint32_t>(kn);
    const uint32_t b0 = off + f0, b1 = off + f1;
    // Front -> mid-rim
    tris.push_back(f0); tris.push_back(m1); tris.push_back(f1);
    tris.push_back(f0); tris.push_back(m0); tris.push_back(m1);
    // Mid-rim -> back
    tris.push_back(m0); tris.push_back(b1); tris.push_back(m1);
    tris.push_back(m0); tris.push_back(b0); tris.push_back(b1);
  }
  const size_t tot = pts.size();
  append_submesh_adx(mesh, pts, tris, std::vector<uint8_t>(tot, static_cast<uint8_t>(mat)), ao, j_pelv);
}

// Refined Watertight Follicular Adult Ovary (44x56):
//   - Reproductive 22y (`age <= 60`, `postmeno_w == 0`): C2-smooth raised-cosine cortical domes
//     for 14 antral follicles + dominant Graafian follicle w/ stigma OR scalloped Corpus Luteum +
//     White Line of Farre-Waldeyer hilum ridge.
//   - Postmenopausal 60y-90y (`postmeno_w > 0`): smooth atrophic fibrotic cortical surface with
//     vanishing follicular bumps and gentle broad C2 gyriform albicantia regression.
//   - Intact mode uses single South/North poles (open_edges == 0, deg == 0, inv == 0).
void append_follicular_ovary_refined(
    ProceduralBoneMesh& mesh,
    const V3& ctr,
    V3 ex,
    V3 ey,
    V3 ez,
    float cycle_day,
    float age_u,
    float postmeno_w,
    float sgn,
    bool hemisect_cutaway,
    uint8_t j_pelv) {
  if (dot3(cross3(ex, ey), ez) < 0.0f) ez = ez * -1.0f;
  constexpr int kLat = 44;
  constexpr int kLonFull = 56;
  const int kLonUse = hemisect_cutaway ? (kLonFull / 2 + 1) : kLonFull;

  struct FolSpot { float dx, dy, dz, ang_w, amp; };
  const std::array<FolSpot, 14> spots = {{
      { 0.56f,  0.60f,  0.57f, 0.33f, 0.115f}, {-0.44f,  0.56f,  0.70f, 0.30f, 0.105f},
      { 0.22f, -0.70f,  0.68f, 0.29f, 0.098f}, {-0.68f, -0.24f,  0.69f, 0.31f, 0.105f},
      { 0.45f, -0.35f, -0.82f, 0.30f, 0.098f}, {-0.36f,  0.74f, -0.56f, 0.32f, 0.105f},
      { 0.78f,  0.18f, -0.60f, 0.28f, 0.090f}, {-0.55f, -0.68f, -0.48f, 0.31f, 0.096f},
      { 0.10f,  0.86f,  0.50f, 0.27f, 0.088f}, { 0.85f, -0.30f,  0.43f, 0.26f, 0.082f},
      {-0.82f,  0.32f,  0.47f, 0.28f, 0.095f}, { 0.05f, -0.45f, -0.89f, 0.27f, 0.088f},
      {-0.18f,  0.22f,  0.96f, 0.29f, 0.105f}, { 0.34f,  0.12f, -0.93f, 0.26f, 0.082f},
  }};
  const float repro_active = std::clamp(1.0f - age_u * 1.45f, 0.0f, 1.0f) * (1.0f - postmeno_w);
  const bool is_luteal = (cycle_day >= 16.0f && cycle_day <= 26.5f) && (repro_active > 0.25f);
  const bool is_dom_foll = (cycle_day >= 8.5f && cycle_day < 16.0f) && (repro_active > 0.25f);
  const V3 dom_dir = norm3(V3{0.34f * sgn, 0.48f, 0.81f});

  // C2 raised-cosine dome profile: strictly zero slope at both perimeter (q=0) and apex (q=1)!
  auto dome_c2 = [](float q) -> float {
    const float c = std::clamp(q, 0.0f, 1.0f);
    const float s = std::sin(0.5f * kPi * c);
    return s * s;
  };

  auto eval_ovary_pt = [&](float ux, float uy, float uz, float th, float phi, uint8_t& out_ao) -> V3 {
    const V3 udir{ux, uy, uz};
    // Gentle cortical contour (smooths further toward sleek atrophic ovoid in postmenopausal 90y)
    float r_mul = 1.0f + (0.018f * (1.0f - 0.65f * postmeno_w)) * std::sin(ux * 7.5f + uy * 5.0f) * std::cos(uz * 6.0f);
    const float hilum_d = std::max(0.0f, -uy * 0.68f - uz * 0.73f);
    r_mul -= (0.12f - 0.03f * postmeno_w) * std::pow(hilum_d, 3.0f);
    const float farre_line = std::exp(-std::pow((hilum_d - 0.56f) / 0.09f, 2.0f));
    r_mul += (0.024f * (1.0f - 0.45f * postmeno_w)) * farre_line;

    if (repro_active > 1e-4f) {
      float foll_h = 0.0f;
      for (const auto& sp_i : spots) {
        const float ang_d = std::acos(std::clamp(ux * sp_i.dx + uy * sp_i.dy + uz * sp_i.dz, -1.0f, 1.0f));
        if (ang_d < sp_i.ang_w) {
          foll_h += sp_i.amp * dome_c2(1.0f - ang_d / sp_i.ang_w) * repro_active;
        }
      }
      r_mul += foll_h;

      const float dom_ang = std::acos(std::clamp(dot3(udir, dom_dir), -1.0f, 1.0f));
      if (is_dom_foll && dom_ang < 0.54f) {
        const float q = 1.0f - dom_ang / 0.54f;
        const float stigma = (dom_ang < 0.16f) ? (0.045f * dome_c2(1.0f - dom_ang / 0.16f)) : 0.0f;
        r_mul += (0.22f * dome_c2(q) + stigma) * repro_active;
      } else if (is_luteal && dom_ang < 0.56f) {
        const float q = 1.0f - dom_ang / 0.56f;
        const float scallop = 0.88f + 0.12f * std::cos(th * 9.0f + phi * 6.0f);
        const float crater = (dom_ang < 0.14f) ? (-0.06f * dome_c2(1.0f - dom_ang / 0.14f)) : 0.0f;
        r_mul += (0.19f * dome_c2(q) * scallop + crater) * repro_active;
      }
    }

    // Smooth postmenopausal cortical fibrosis / gentle broad gyriform regression (strictly smooth C2;
    // zero sharp high-frequency facets, exact 0 impact on 22y Hannah where age_u == 0!)
    if (age_u > 0.22f) {
      const float fib_w = smoothstep01((age_u - 0.22f) / 0.78f);
      const float broad_sulc = std::sin(ux * 5.2f + uz * 4.4f) * std::cos(uy * 4.8f - ux * 3.6f);
      // Smoothly attenuate roughness toward atrophic smoothness at 90y while keeping gentle pearly lobulation
      const float amp = 0.032f * fib_w * (1.0f - 0.45f * postmeno_w);
      r_mul -= amp * (0.5f + 0.5f * broad_sulc);
    }

    const float ao_f = std::clamp(220.0f + (r_mul - 1.0f) * 140.0f - hilum_d * 34.0f + 6.0f * postmeno_w, 158.0f, 248.0f);
    out_ao = static_cast<uint8_t>(ao_f);
    return ctr + (ex * ux + ey * uy + ez * uz) * r_mul;
  };

  if (!hemisect_cutaway) {
    // Intact watertight single-pole UV sphere (open_edges == 0, deg == 0, inv == 0!)
    const int n_int = kLat - 1;
    std::vector<V3> pts;
    std::vector<uint8_t> ao;
    pts.reserve(static_cast<size_t>(n_int * kLonFull + 2));
    ao.reserve(static_cast<size_t>(n_int * kLonFull + 2));

    uint8_t ao_s = 220u, ao_n = 220u;
    const uint32_t p_south = 0u;
    pts.push_back(eval_ovary_pt(0.0f, 0.0f, -1.0f, 0.0f, -0.5f * kPi, ao_s));
    ao.push_back(ao_s);

    for (int ir = 1; ir < kLat; ++ir) {
      const float phi = -0.5f * kPi + kPi * (static_cast<float>(ir) / static_cast<float>(kLat));
      const float cp = std::cos(phi), sp = std::sin(phi);
      for (int is = 0; is < kLonFull; ++is) {
        const float th = (2.0f * kPi * static_cast<float>(is)) / static_cast<float>(kLonFull);
        uint8_t aov = 220u;
        pts.push_back(eval_ovary_pt(cp * std::cos(th), cp * std::sin(th), sp, th, phi, aov));
        ao.push_back(aov);
      }
    }
    const uint32_t p_north = static_cast<uint32_t>(pts.size());
    pts.push_back(eval_ovary_pt(0.0f, 0.0f, 1.0f, 0.0f, 0.5f * kPi, ao_n));
    ao.push_back(ao_n);

    std::vector<uint32_t> tris;
    tris.reserve(static_cast<size_t>((n_int - 1) * kLonFull * 6 + kLonFull * 6));
    const uint32_t r0 = 1u;
    for (int is = 0; is < kLonFull; ++is) {
      const uint32_t sn = static_cast<uint32_t>((is + 1) % kLonFull);
      tris.push_back(p_south); tris.push_back(r0 + sn); tris.push_back(r0 + static_cast<uint32_t>(is));
    }
    for (int ir = 0; ir + 1 < n_int; ++ir) {
      const uint32_t rA = 1u + static_cast<uint32_t>(ir * kLonFull);
      const uint32_t rB = 1u + static_cast<uint32_t>((ir + 1) * kLonFull);
      for (int is = 0; is < kLonFull; ++is) {
        const uint32_t sn = static_cast<uint32_t>((is + 1) % kLonFull);
        tris.push_back(rA + static_cast<uint32_t>(is)); tris.push_back(rA + sn); tris.push_back(rB + sn);
        tris.push_back(rA + static_cast<uint32_t>(is)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(is));
      }
    }
    const uint32_t r_last = 1u + static_cast<uint32_t>((n_int - 1) * kLonFull);
    for (int is = 0; is < kLonFull; ++is) {
      const uint32_t sn = static_cast<uint32_t>((is + 1) % kLonFull);
      tris.push_back(p_north); tris.push_back(r_last + static_cast<uint32_t>(is)); tris.push_back(r_last + sn);
    }
    const size_t nv = pts.size();
    append_submesh_adx(mesh, pts, tris,
                       std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad)), ao, j_pelv);
    return;
  }

  // Hemisected Ovarian Histology Cutaway (fixed morph=1 topology across 22y -> 90y!)
  std::vector<V3> pts;
  std::vector<uint8_t> ao;
  pts.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
  ao.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
  for (int ir = 0; ir <= kLat; ++ir) {
    const float v = static_cast<float>(ir) / static_cast<float>(kLat);
    // Tiny pole clamp keeps cutaway meridian endpoints non-degenerate
    const float phi = -0.494f * kPi + 0.988f * kPi * v;
    const float cp = std::cos(phi), sp = std::sin(phi);
    for (int is = 0; is < kLonUse; ++is) {
      const float th = kPi * static_cast<float>(is) / static_cast<float>(kLonUse - 1);
      uint8_t aov = 220u;
      pts.push_back(eval_ovary_pt(cp * std::cos(th), cp * std::sin(th), sp, th, phi, aov));
      ao.push_back(aov);
    }
  }
  std::vector<uint32_t> tris;
  const int segs = kLonUse - 1;
  tris.reserve(static_cast<size_t>(kLat * segs * 6));
  for (int ir = 0; ir < kLat; ++ir) {
    const uint32_t rA = static_cast<uint32_t>(ir * kLonUse);
    const uint32_t rB = static_cast<uint32_t>((ir + 1) * kLonUse);
    for (int is = 0; is < segs; ++is) {
      const uint32_t s0 = static_cast<uint32_t>(is);
      const uint32_t s1 = static_cast<uint32_t>(is + 1);
      tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
      tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
    }
  }
  const size_t nv = pts.size();
  append_submesh_adx(mesh, pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad)), ao, j_pelv);

  // Hemisection cut face: Tunica Albuginea -> Cortical Stroma -> Vascular Medulla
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
  append_submesh_adx(mesh, cp, ct, cm, ca, j_pelv);

  // 5 Antral/Graafian follicle cavities (regressing smoothly into small fibrotic scars postmenopausally!)
  const V3 cut_out = norm3(ey) * -1.0f;
  const V3 u_ax = norm3(ex), v_ax = norm3(ez);
  const float fol_cut_scale = 1.0f - 0.72f * postmeno_w;
  const BoneMaterialKind fol_mat = (postmeno_w > 0.5f)
      ? BoneMaterialKind::ReproductiveGonad
      : BoneMaterialKind::ReproductiveFollicleFluid;
  struct CutFol { float fx, fz, rad; };
  const std::array<CutFol, 5> cfols = {{
      { 0.44f,  0.26f, 0.28f},
      {-0.46f,  0.28f, 0.18f},
      { 0.08f,  0.50f, 0.15f},
      { 0.36f, -0.34f, 0.14f},
      {-0.52f, -0.10f, 0.13f},
  }};
  for (const auto& cf : cfols) {
    const V3 fc = ctr + ex * cf.fx + ez * cf.fz + cut_out * 0.00008f;
    const float r_base = len3(ez) * cf.rad * fol_cut_scale;
    append_watertight_ellipsoid_adx(mesh, fc, u_ax * (r_base * 1.12f), cut_out * (r_base * 0.10f), v_ax * (r_base * 1.12f),
                                    10, 16, BoneMaterialKind::ReproductiveGonad, 232u, j_pelv);
    append_watertight_ellipsoid_adx(mesh, fc + cut_out * 0.00010f, u_ax * (r_base * 0.92f), cut_out * (r_base * 0.12f), v_ax * (r_base * 0.92f),
                                    10, 16, fol_mat, 240u, j_pelv);
  }
  // Festooned Corpus Luteum (regresses smoothly into fibrotic Corpus Albicans at 90y!) + Corpus Albicans scar
  {
    const V3 cl_c = ctr + ex * -0.18f + ez * -0.36f;
    const float cl_r = len3(ez) * 0.22f * (1.0f - 0.58f * postmeno_w);
    constexpr int kClN = 48;
    std::vector<V3> cl_pts;
    std::vector<uint8_t> cl_mats, cl_ao;
    std::vector<uint32_t> cl_tris;
    const uint8_t m_lut = static_cast<uint8_t>(postmeno_w > 0.5f ? BoneMaterialKind::ReproductiveGonad : BoneMaterialKind::AdrenalGland);
    const uint8_t m_fib = static_cast<uint8_t>(postmeno_w > 0.5f ? BoneMaterialKind::ReproductiveGlandularStroma : BoneMaterialKind::ReproductiveJunctionalZone);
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
    for (int k = 0; k < kClN; ++k) {
      const uint32_t i0 = static_cast<uint32_t>(1 + k);
      const uint32_t i1 = static_cast<uint32_t>(1 + ((k + 1) % kClN));
      const uint32_t o0 = static_cast<uint32_t>(1 + kClN + k);
      const uint32_t o1 = static_cast<uint32_t>(1 + kClN + ((k + 1) % kClN));
      cl_tris.push_back(0u); cl_tris.push_back(i0); cl_tris.push_back(i1);
      cl_tris.push_back(i0); cl_tris.push_back(o0); cl_tris.push_back(o1);
      cl_tris.push_back(i1); cl_tris.push_back(i0); cl_tris.push_back(o1);
    }
    append_submesh_adx(mesh, cl_pts, cl_tris, cl_mats, cl_ao, j_pelv);

    const V3 ca_c = ctr + ex * 0.14f + ez * -0.52f + cut_out * 0.00009f;
    const float ca_r = len3(ez) * (0.11f + 0.03f * postmeno_w);
    append_watertight_ellipsoid_adx(mesh, ca_c, u_ax * (ca_r * 1.15f), cut_out * (ca_r * 0.09f), v_ax * (ca_r * 0.85f),
                                    8, 12, BoneMaterialKind::ReproductiveGonad, 236u, j_pelv);
  }
}

}  // namespace

void build_female_adnexa_submm(
    ProceduralBoneMesh& out_mesh,
    const V3& cervix_base,
    const PelvicReproFrame& pf,
    float scale_lin,
    float ovary_scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
  // Postmenopausal senescence factor matching female_uterocervix_vagina.cpp (exact 0.0000 for age <= 60y!)
  constexpr float kAge60U = 37.0f / 62.0f;
  const float postmeno_w = (age_u > kAge60U)
      ? smoothstep01((age_u - kAge60U) / (1.0f - kAge60U))
      : 0.0f;

  const V3 ext_os = cervix_base + V3{0.0f, -0.004f * scale_lin, -0.004f * scale_lin};
  const float ut_len = 0.079f * (1.0f - 0.065f * postmeno_w) * scale_lin;

  auto eval_ut_spine = [&](float u) -> V3 {
    const float uc = std::clamp(u, 0.0f, 1.0f);
    const float flex_k = 1.0f - 0.14f * postmeno_w;
    const float y_off = ut_len * (0.91f * uc - 0.14f * flex_k * uc * uc);
    const float z_off = ut_len * (0.31f * uc + 0.17f * flex_k * uc * uc);
    return {ext_os.x, ext_os.y + y_off, ext_os.z + z_off};
  };
  auto eval_ut_radii = [&](float u, float& out_rx, float& out_rya, float& out_ryp) {
    const float lip_t = std::clamp(u / 0.165f, 0.0f, 1.0f);
    const float lip_dome = 0.14f + 0.86f * std::sin(kPi * 0.5f * std::pow(lip_t, 0.78f));
    const float isth = 1.0f - (0.12f - 0.04f * postmeno_w) * std::exp(-std::pow((u - 0.41f) / 0.075f, 2.0f));
    const float ub = std::clamp((u - 0.38f) / 0.62f, 0.0f, 1.0f);
    const float corp_w = smoothstep01(ub / 0.58f);
    const float corp_inv_x = 1.0f - 0.14f * postmeno_w * corp_w;
    const float corp_inv_ap = 1.0f - 0.16f * postmeno_w * corp_w;
    const float cerv_inv = 1.0f - 0.05f * postmeno_w * (1.0f - corp_w);
    const float td_u = std::clamp((u - 0.76f) / 0.24f, 0.0f, 1.0f);
    const float dome = std::sqrt(std::max(0.0f, 1.0f - td_u * td_u));
    out_rx = std::max(0.00055f, (0.0118f + 0.0148f * corp_w) * lip_dome * isth * dome * corp_inv_x * cerv_inv) * scale_lin;
    const float ap_base = (0.0102f + 0.0067f * corp_w) * lip_dome * isth * dome * corp_inv_ap * cerv_inv;
    out_rya = std::max(0.00055f, ap_base * (1.0f + 0.08f * (1.0f - corp_w) - 0.09f * corp_w)) * scale_lin;
    out_ryp = std::max(0.00055f, ap_base * (1.0f - 0.07f * (1.0f - corp_w) + 0.09f * corp_w)) * scale_lin;
  };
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
  const V3 cervix_post = sample_ut_spine(22.0f);  // u ~ 0.31 posterior supravaginal cervix

  const int n_sides = sagittal_cutaway ? 1 : 2;
  std::vector<ProceduralBoneMesh> side_meshes(static_cast<size_t>(n_sides));
  for (auto& sm : side_meshes) sm.material = out_mesh.material;

  // Build Left & Right bilateral adnexa in parallel (deterministic index-ordered merge below!)
  bs::parallel_for(0u, static_cast<size_t>(n_sides), [&](size_t side_u) {
    const int side_i = static_cast<int>(side_u);
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    ProceduralBoneMesh& dst = side_meshes[side_u];

    const V3 cornu = cornu_mid + V3{sgn * 0.020f * (1.0f - 0.12f * postmeno_w) * scale_lin, 0.001f * scale_lin, 0.0f};
    const V3 ovary_ctr{
        cervix_base.x + sgn * 0.0415f * scale_lin,
        cervix_base.y + 0.0415f * scale_lin,
        cervix_base.z + 0.0035f * scale_lin,
    };

    // 2A. 4-Zone Serpentine Fallopian Tube (`56x48`) w/ Bishop Parallel-Transport Frame & Smooth C2
    //     Rolled Velvet Infundibulum Bell (12-fold aligned plicae, ZERO inverted rim triangles!)
    constexpr int kTubePts = 56;
    constexpr int kTubeSegs = 48;
    constexpr int kBellRings = 12;
    std::vector<V3> t_path(kTubePts);
    std::vector<float> t_rad(kTubePts);
    const float tube_age_r = 1.0f - 0.12f * postmeno_w;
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
      const float sac = 1.0f + (0.048f * (1.0f - 0.35f * postmeno_w)) * std::sin(kPi * 12.0f * t) * amp_env;
      t_rad[static_cast<size_t>(k)] =
          (0.0019f + 0.0021f * std::pow(t, 1.35f) +
           0.0024f * std::pow(std::max(0.0f, t - 0.70f) / 0.30f, 1.65f)) * sac * tube_age_r * scale_lin;
    }

    V3 inf_u{0.0f, 1.0f, 0.0f}, inf_v{1.0f, 0.0f, 0.0f}, inf_t{0.0f, 0.0f, -1.0f};
    {
      std::vector<V3> pts;
      std::vector<uint8_t> ao_t;
      std::vector<uint32_t> tris;
      const int total_rings = 1 + kTubePts + kBellRings;
      pts.reserve(static_cast<size_t>(total_rings * kTubeSegs + 2));
      ao_t.reserve(static_cast<size_t>(total_rings * kTubeSegs + 2));

      // Compute Bishop parallel-transport frame along the full Fallopian tube
      std::vector<V3> u_fr(kTubePts), v_fr(kTubePts), t_fr(kTubePts);
      V3 prev_u{0.0f, 1.0f, 0.0f}, prev_t{};
      for (int k = 0; k < kTubePts; ++k) {
        const V3 tang = (k == 0) ? norm3(t_path[1] - t_path[0])
                                 : ((k + 1 == kTubePts) ? norm3(t_path[kTubePts - 1] - t_path[kTubePts - 2])
                                                        : norm3(t_path[k + 1] - t_path[k - 1]));
        V3 u_ax;
        if (k == 0) {
          u_ax = prev_u - tang * dot3(prev_u, tang);
          if (len3(u_ax) < 0.15f) u_ax = cross3(V3{0.0f, 0.0f, 1.0f}, tang);
          u_ax = norm3(u_ax);
        } else {
          const V3 b = cross3(prev_t, tang);
          const float bl = len3(b);
          if (bl > 1e-6f) {
            const V3 ax = b * (1.0f / bl);
            const float ca = std::clamp(dot3(prev_t, tang), -1.0f, 1.0f);
            const float sa = std::sqrt(std::max(0.0f, 1.0f - ca * ca));
            u_ax = prev_u * ca + cross3(ax, prev_u) * sa + ax * (dot3(ax, prev_u) * (1.0f - ca));
          } else {
            u_ax = prev_u;
          }
          u_ax = norm3(u_ax - tang * dot3(u_ax, tang));
        }
        prev_u = u_ax;
        prev_t = tang;
        t_fr[static_cast<size_t>(k)] = tang;
        u_fr[static_cast<size_t>(k)] = u_ax;
        v_fr[static_cast<size_t>(k)] = norm3(cross3(tang, u_ax));
      }
      inf_u = u_fr.back();
      inf_v = v_fr.back();
      inf_t = t_fr.back();

      // Domed medial corneal start bevel ring (ring 0)
      {
        const float r0 = t_rad.front();
        const V3 c_b0 = t_path.front() - t_fr.front() * (r0 * 0.45f);
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          pts.push_back(c_b0 + u_fr.front() * (r0 * 0.68f * std::cos(ang)) + v_fr.front() * (r0 * 0.68f * 0.94f * std::sin(ang)));
          ao_t.push_back(218u);
        }
      }
      const float flute_age = 1.0f - 0.30f * postmeno_w;
      for (int k = 0; k < kTubePts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kTubePts - 1);
        const float flute_w = smoothstep01((t - 0.42f) / 0.58f) * flute_age;
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          const float flute = 1.0f + 0.068f * flute_w * std::cos(12.0f * ang);
          const float rr = t_rad[static_cast<size_t>(k)] * flute;
          pts.push_back(t_path[static_cast<size_t>(k)] + u_fr[static_cast<size_t>(k)] * (rr * std::cos(ang)) +
                        v_fr[static_cast<size_t>(k)] * (rr * 0.94f * std::sin(ang)));
          ao_t.push_back(static_cast<uint8_t>(std::clamp(228.0f + 10.0f * (flute - 1.0f) * 14.0f, 192.0f, 242.0f)));
        }
      }

      // Smooth C2 rolled velvet floral bell -> gently curving 180-deg lip -> recessed dark Abdominal Ostium!
      // All 12 rings use aligned 12-fold plicae and smooth tangent arc so ZERO triangles invert!
      const float r_mouth = t_rad.back();
      const float r_roll = 0.00085f * tube_age_r * scale_lin;  // Smooth 0.85 mm rolled velvet lip thickness!
      for (int fk = 1; fk <= kBellRings; ++fk) {
        float lip_z = 0.0f;
        float rf = r_mouth;
        float plica_amp = 0.055f * flute_age;
        float ao_f = 228.0f;
        if (fk <= 3) {
          // Outer flare trumpet expanding gently
          const float q = static_cast<float>(fk) / 3.0f;
          lip_z = 0.0014f * scale_lin * std::sin(0.5f * kPi * q);
          rf = r_mouth * (1.0f + 0.14f * std::sin(0.5f * kPi * q));
          plica_amp = (0.068f - 0.025f * q) * flute_age;
          ao_f = 230.0f;
        } else if (fk <= 7) {
          // Smooth 180-degree semicircular lip rollover (theta: 0 -> pi, outer -> forward -> inner!)
          const float q = static_cast<float>(fk - 3) / 4.0f;
          const float th_r = kPi * q;
          const float r_arch_c = r_mouth * 1.14f - r_roll;
          lip_z = 0.0014f * scale_lin + r_roll * std::sin(th_r);
          rf = r_arch_c + r_roll * std::cos(th_r);
          plica_amp = (0.043f - 0.015f * q) * flute_age;
          ao_f = 230.0f - 22.0f * q;
        } else {
          // Smooth concave funnel tapering down into recessed dark Abdominal Ostium
          const float q = static_cast<float>(fk - 7) / static_cast<float>(kBellRings - 7);
          const float r_in0 = r_mouth * 1.14f - 2.0f * r_roll;
          lip_z = (0.0014f - 0.0066f * q) * scale_lin;
          rf = std::max(0.00045f * scale_lin, r_in0 * (1.0f - 0.78f * q));
          plica_amp = 0.026f * (1.0f - 0.65f * q) * flute_age;
          ao_f = 208.0f - 106.0f * q;
        }
        const V3 ctr_f = t_path.back() + inf_t * lip_z;
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          const float plica = 1.0f + plica_amp * std::cos(12.0f * ang);
          pts.push_back(ctr_f + inf_u * (rf * plica * std::cos(ang)) + inf_v * (rf * plica * 0.94f * std::sin(ang)));
          ao_t.push_back(static_cast<uint8_t>(std::clamp(ao_f + 5.0f * std::cos(12.0f * ang), 96.0f, 236.0f)));
        }
      }

      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(t_path.front() - t_fr.front() * (t_rad.front() * 0.72f));
      ao_t.push_back(210u);
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(t_path.back() + inf_t * ((0.0014f - 0.0072f) * scale_lin));
      ao_t.push_back(92u);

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
      append_submesh_adx(dst, pts, tris,
                         std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)), ao_t, j_pelv);
    }

    // 2B. 20 Velvety C2-Smooth Ruffled Mucosal Fimbrial Petals around the Infundibulum!
    //     Upgraded to 16x12 Bishop-transport smooth cupped petals w/ rounded dome tips (inv == 0, open_edges == 0).
    const V3 infund = t_path.back() + inf_t * (0.0004f * scale_lin);
    const float r_rim = t_rad.back() * 0.94f;
    const V3 fimb_dir = norm3(ovary_ctr - infund);
    const float fimb_age_len = 1.0f - 0.16f * postmeno_w;
    const float fimb_age_ruf = 1.0f - 0.45f * postmeno_w;

    constexpr int kNumFimb = 20;
    std::vector<ProceduralBoneMesh> fimb_slots(kNumFimb);
    for (auto& fm : fimb_slots) fm.material = out_mesh.material;
    bs::parallel_for(0u, static_cast<size_t>(kNumFimb), [&](size_t fu) {
      const int f = static_cast<int>(fu);
      const float ff = static_cast<float>(f);
      const float ang = (2.0f * kPi * ff) / 20.0f + 0.10f * std::sin(ff * 2.3f + 0.4f) + 0.05f * std::cos(ff * 3.7f);
      const V3 rad = norm3(inf_u * std::cos(ang) + inf_v * (0.94f * std::sin(ang)));
      const V3 tan_f = norm3(inf_u * (-std::sin(ang)) + inf_v * std::cos(ang));
      const V3 root_p = infund + rad * r_rim;
      const float ov_bias = std::max(0.0f, dot3(rad, fimb_dir));
      const float len_var = (0.0056f + 0.0036f * ov_bias + 0.0017f * std::sin(ff * 1.93f + 0.6f) +
                             0.0010f * std::cos(ff * 3.17f)) * fimb_age_len * scale_lin;
      const float curl_k = 0.50f + 0.40f * (0.5f + 0.5f * std::sin(ff * 2.71f + 1.1f));
      const float flare_a = (0.0009f + 0.0014f * (0.5f + 0.5f * std::cos(ff * 2.13f))) * (0.55f + 0.45f * ov_bias) * scale_lin;
      const float wave_a  = (0.00045f + 0.00058f * std::sin(ff * 3.41f)) * fimb_age_ruf * scale_lin;
      const float w_var   = 0.76f + 0.40f * (0.5f + 0.5f * std::sin(ff * 1.73f + 0.8f));
      const float twist_a = 0.36f * std::sin(ff * 2.53f + 0.3f);

      constexpr int kFP = 16, kFS = 12;
      std::vector<V3> ctr_f(kFP);
      // Smooth cubic Bezier frond centerline (prevents sharp root curvature inversions when curling toward ovary!)
      const V3 p0 = root_p;
      const V3 p3 = root_p + norm3(lerp3(inf_t, fimb_dir, curl_k)) * len_var + rad * (0.00045f * scale_lin);
      const V3 p1 = root_p + inf_t * (len_var * 0.34f) + rad * (flare_a * 0.85f);
      const V3 p2 = lerp3(p0, p3, 0.70f) + rad * (flare_a * 0.55f) + tan_f * (wave_a * 0.65f);
      for (int j = 0; j < kFP; ++j) {
        const float tfm = static_cast<float>(j) / static_cast<float>(kFP - 1);
        const float u = 1.0f - tfm;
        const float wave = wave_a * 0.45f * std::sin(kPi * 1.6f * tfm + ff * 1.4f) * std::sin(kPi * tfm);
        ctr_f[static_cast<size_t>(j)] =
            p0 * (u * u * u) + p1 * (3.0f * u * u * tfm) + p2 * (3.0f * u * tfm * tfm) + p3 * (tfm * tfm * tfm) + tan_f * wave;
      }
      for (int sp = 0; sp < 2; ++sp) {
        std::vector<V3> ctmp = ctr_f;
        for (int j = 1; j + 1 < kFP; ++j) {
          ctmp[static_cast<size_t>(j)] =
              ctr_f[static_cast<size_t>(j)] * 0.50f +
              (ctr_f[static_cast<size_t>(j - 1)] + ctr_f[static_cast<size_t>(j + 1)]) * 0.25f;
        }
        ctr_f.swap(ctmp);
      }

      // Bishop parallel-transport along each petal centerline for twist-free velvet curvature
      std::vector<V3> u_fr(kFP), v_fr(kFP), t_fr(kFP);
      V3 prev_u{}, prev_t{};
      for (int j = 0; j < kFP; ++j) {
        const V3 tg = (j == 0) ? norm3(ctr_f[1] - ctr_f[0])
                               : ((j + 1 == kFP) ? norm3(ctr_f[kFP - 1] - ctr_f[kFP - 2]) : norm3(ctr_f[j + 1] - ctr_f[j - 1]));
        V3 u_ax;
        if (j == 0) {
          u_ax = norm3(tan_f - tg * dot3(tan_f, tg));
        } else {
          const V3 b = cross3(prev_t, tg);
          const float bl = len3(b);
          if (bl > 1e-6f) {
            const V3 ax = b * (1.0f / bl);
            const float ca = std::clamp(dot3(prev_t, tg), -1.0f, 1.0f);
            const float sa = std::sqrt(std::max(0.0f, 1.0f - ca * ca));
            u_ax = prev_u * ca + cross3(ax, prev_u) * sa + ax * (dot3(ax, prev_u) * (1.0f - ca));
          } else {
            u_ax = prev_u;
          }
          u_ax = norm3(u_ax - tg * dot3(u_ax, tg));
        }
        prev_u = u_ax;
        prev_t = tg;
        t_fr[static_cast<size_t>(j)] = tg;
        u_fr[static_cast<size_t>(j)] = u_ax;
        v_fr[static_cast<size_t>(j)] = norm3(cross3(tg, u_ax));
      }

      const int total_fr = kFP + 2;
      std::vector<V3> pts_f;
      std::vector<uint8_t> ao_f;
      std::vector<uint32_t> tri_f;
      pts_f.reserve(static_cast<size_t>(total_fr * kFS + 2));
      ao_f.reserve(static_cast<size_t>(total_fr * kFS + 2));

      auto petal_wh = [&](float tfm, float& w_out, float& h_out) {
        const float root_s = 0.72f + 0.28f * smoothstep01(tfm / 0.20f);
        const float tip_q = std::clamp((tfm - 0.65f) / 0.35f, 0.0f, 1.0f);
        const float tip_r = std::sqrt(std::max(0.10f, 1.0f - tip_q * tip_q));
        const float ruff = 1.0f + 0.12f * fimb_age_ruf * std::sin(kPi * 2.4f * tfm + ff) * std::sin(kPi * tfm);
        w_out = (0.00080f * w_var * ruff * (0.68f + 0.34f * std::sin(kPi * tfm))) * root_s * tip_r * scale_lin;
        h_out = 0.00028f * root_s * tip_r * scale_lin;
      };
      // Curvature-safe petal cross-section guard -> ZERO self-intersecting inner petal folds (`inv == 0`)!
      std::vector<float> pw(kFP), ph(kFP);
      for (int j = 0; j < kFP; ++j) {
        const float tfm = static_cast<float>(j) / static_cast<float>(kFP - 1);
        petal_wh(tfm, pw[static_cast<size_t>(j)], ph[static_cast<size_t>(j)]);
      }
      for (int j = 1; j + 1 < kFP; ++j) {
        const float d0 = len3(ctr_f[static_cast<size_t>(j)] - ctr_f[static_cast<size_t>(j - 1)]);
        const float d1 = len3(ctr_f[static_cast<size_t>(j + 1)] - ctr_f[static_cast<size_t>(j)]);
        const float bend = 0.5f * len3(norm3(ctr_f[static_cast<size_t>(j + 1)] - ctr_f[static_cast<size_t>(j)]) -
                                       norm3(ctr_f[static_cast<size_t>(j)] - ctr_f[static_cast<size_t>(j - 1)]));
        const float min_d = std::min(d0, d1);
        if (bend > 0.015f && min_d > 1e-6f) {
          const float lim = 0.30f * min_d / bend;
          if (pw[static_cast<size_t>(j)] > lim) pw[static_cast<size_t>(j)] = std::max(0.00014f * scale_lin, lim);
          if (ph[static_cast<size_t>(j)] > lim) ph[static_cast<size_t>(j)] = std::max(0.00012f * scale_lin, lim);
        }
      }
      pw[0] = std::min(pw[0], pw[1] * 1.08f);
      pw[kFP - 1] = std::min(pw[kFP - 1], pw[kFP - 2] * 0.85f);
      // Monotonic 2-pass cross-section smoothing (never exceeds curvature limit!)
      for (int sp = 0; sp < 2; ++sp) {
        std::vector<float> pwn = pw;
        for (int j = 1; j + 1 < kFP; ++j) {
          pwn[static_cast<size_t>(j)] = std::min(pw[static_cast<size_t>(j)],
              0.50f * pw[static_cast<size_t>(j)] + 0.25f * (pw[static_cast<size_t>(j - 1)] + pw[static_cast<size_t>(j + 1)]));
        }
        pw.swap(pwn);
      }

      auto emit_petal_ring = [&](const V3& c, const V3& u_raw, const V3& v_raw, float tw, float wl, float hl, float cup) {
        const V3 u_leaf = u_raw * std::cos(tw) + v_raw * std::sin(tw);
        const V3 v_leaf = v_raw * std::cos(tw) - u_raw * std::sin(tw);
        for (int s = 0; s < kFS; ++s) {
          const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kFS);
          const float ca = std::cos(a), sa = std::sin(a);
          const float cup_off = cup * (ca * ca) * hl * 0.22f;
          pts_f.push_back(c + u_leaf * (wl * ca) + v_leaf * (hl * sa + cup_off));
          ao_f.push_back(static_cast<uint8_t>(std::clamp(220.0f + 12.0f * sa, 198.0f, 234.0f)));
        }
      };

      const float w0 = pw.front(), h0 = ph.front(), w1 = pw.back(), h1 = ph.back();
      const float r0_cap = 0.50f * (w0 + h0);
      const float r1_cap = 0.50f * (w1 + h1);

      emit_petal_ring(ctr_f.front() - t_fr.front() * (r0_cap * 0.42f), u_fr.front(), v_fr.front(),
                      0.0f, w0 * 0.68f, h0 * 0.68f, 0.0f);
      for (int j = 0; j < kFP; ++j) {
        const float tfm = static_cast<float>(j) / static_cast<float>(kFP - 1);
        const float cup = std::sin(kPi * tfm);
        emit_petal_ring(ctr_f[static_cast<size_t>(j)], u_fr[static_cast<size_t>(j)], v_fr[static_cast<size_t>(j)],
                        twist_a * tfm, pw[static_cast<size_t>(j)], ph[static_cast<size_t>(j)], cup);
      }
      emit_petal_ring(ctr_f.back() + t_fr.back() * (r1_cap * 0.48f), u_fr.back(), v_fr.back(),
                      twist_a, w1 * 0.66f, h1 * 0.66f, 0.0f);

      const uint32_t c0 = static_cast<uint32_t>(pts_f.size());
      pts_f.push_back(ctr_f.front() - t_fr.front() * (r0_cap * 0.72f));
      ao_f.push_back(202u);
      const uint32_t c1 = static_cast<uint32_t>(pts_f.size());
      pts_f.push_back(ctr_f.back() + t_fr.back() * (r1_cap * 0.78f));
      ao_f.push_back(228u);

      for (int j = 0; j + 1 < total_fr; ++j) {
        const uint32_t rA = static_cast<uint32_t>(j * kFS);
        const uint32_t rB = static_cast<uint32_t>((j + 1) * kFS);
        for (int s = 0; s < kFS; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kFS);
          tri_f.push_back(rA + static_cast<uint32_t>(s)); tri_f.push_back(rA + sn); tri_f.push_back(rB + sn);
          tri_f.push_back(rA + static_cast<uint32_t>(s)); tri_f.push_back(rB + sn); tri_f.push_back(rB + static_cast<uint32_t>(s));
        }
      }
      const uint32_t last_r = static_cast<uint32_t>((total_fr - 1) * kFS);
      for (int s = 0; s < kFS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kFS);
        tri_f.push_back(c0); tri_f.push_back(sn); tri_f.push_back(static_cast<uint32_t>(s));
        tri_f.push_back(c1); tri_f.push_back(last_r + static_cast<uint32_t>(s)); tri_f.push_back(last_r + sn);
      }
      const size_t nvf = pts_f.size();
      append_submesh_adx(fimb_slots[fu], pts_f, tri_f,
                         std::vector<uint8_t>(nvf, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)), ao_f, j_pelv);
    });
    for (const auto& fm : fimb_slots) merge_bone_mesh_adx(dst, fm);

    const V3 ox = norm3(V3{sgn * 0.55f, -0.62f, -0.56f}) * (0.0172f * ovary_scale_lin);  // 34.4 mm length
    const V3 oy = norm3(V3{sgn * 0.45f,  0.78f, -0.43f}) * (0.0094f * ovary_scale_lin);  // 18.8 mm width
    {
      // Broad ruffled rim-anchored Fimbria Ovarica draping cleanly onto the ovary (watertight Bishop sweep!)
      const V3 rim_ov = norm3(fimb_dir - inf_t * dot3(fimb_dir, inf_t));
      const V3 fo0 = infund + rim_ov * r_rim;
      const V3 fo2 = ovary_ctr + ox * 0.34f + oy * 0.88f;
      const V3 fo1 = lerp3(fo0, fo2, 0.48f) + rim_ov * (0.0018f * scale_lin) + V3{0.0f, 0.0018f * scale_lin, -0.0012f * scale_lin};
      const std::vector<V3> fo_p = resample_catmull_rom({fo0, fo1, fo2}, 16);
      std::vector<float> fo_rx(16), fo_ry(16);
      for (int k = 0; k < 16; ++k) {
        const float t = static_cast<float>(k) / 15.0f;
        const float ruff = 1.0f + 0.14f * fimb_age_ruf * std::sin(kPi * 3.0f * t) * std::sin(kPi * t);
        const float tap = (1.0f - 0.42f * t) * ((t > 0.74f) ? std::sqrt(std::max(0.16f, 1.0f - std::pow((t - 0.74f) / 0.26f, 2.0f))) : 1.0f);
        fo_rx[static_cast<size_t>(k)] = 0.00095f * ruff * tap * scale_lin;
        fo_ry[static_cast<size_t>(k)] = 0.00032f * tap * scale_lin;
      }
      append_bishop_tube(dst, fo_p, fo_rx, fo_ry, 12, BoneMaterialKind::ReproductiveMucosa, 226u, j_pelv);
    }

    // 2C. Refined Watertight Follicular Ovary (22y follicular bosselation vs smooth atrophic 90y!)
    const V3 ey_ov = norm3(cross3(oy, ox)) * (0.0064f * ovary_scale_lin);
    append_follicular_ovary_refined(dst, ovary_ctr, ox, ey_ov, oy, cycle_day, age_u, postmeno_w, sgn, sagittal_cutaway, j_pelv);

    // 2D. Silky Translucent Watertight Broad Ligament (Mesometrium + Mesosalpinx + Epoophoron)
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
      append_watertight_peritoneal_sheet(dst, bm_grid, kBmU, kBmV, 0.00044f * scale_lin,
                                         BoneMaterialKind::ReproductivePeritonealFold, 232u, j_pelv);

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
      append_watertight_peritoneal_sheet(dst, ms_grid, kMsU, kMsV, 0.00028f * scale_lin,
                                         BoneMaterialKind::ReproductivePeritonealFold, 236u, j_pelv);

      // Epoophoron (Organ of Rosenmuller): Gartner duct + 7 transverse mesonephric tubules
      std::vector<V3> gart_p(8);
      std::vector<float> gart_r(8, 0.00034f * scale_lin);
      for (int e = 0; e < 8; ++e) {
        const int iu = 6 + e;
        const V3 mp = ms_grid[static_cast<size_t>(iu * kMsV + 3)] + V3{0.0f, 0.0f, -0.00030f * scale_lin};
        gart_p[static_cast<size_t>(e)] = mp;
        if (e < 7) {
          const V3 tp = ms_grid[static_cast<size_t>(iu * kMsV + 8)] + V3{0.0f, 0.0f, -0.00030f * scale_lin};
          append_bishop_round_tube(dst, {mp, lerp3(mp, tp, 0.5f), tp},
                                   {0.00028f * scale_lin, 0.00026f * scale_lin, 0.00022f * scale_lin},
                                   6, BoneMaterialKind::ReproductivePeritonealFold, 240u, j_pelv);
        }
      }
      append_bishop_round_tube(dst, gart_p, gart_r, 6, BoneMaterialKind::ReproductivePeritonealFold, 242u, j_pelv);
    }

    // 2E. Proper Ovarian Ligament + Cardinal Band + Round & Uterosacral Folds (watertight Bishop sweeps!)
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
      append_bishop_round_tube(dst, ovl_p, ovl_r, 10, BoneMaterialKind::ReproductivePeritonealFold, 226u, j_pelv);
    }
    {
      std::vector<V3> cp(18);
      std::vector<float> crx(18), cry(18);
      const V3 c_orig = isth_mid + V3{sgn * 0.009f * scale_lin, -0.0046f * scale_lin, -0.0042f * scale_lin};
      const V3 c_ins{cervix_base.x + sgn * (sagittal_cutaway ? 0.023f : 0.030f) * scale_lin,
                     c_orig.y - 0.0022f * scale_lin, c_orig.z - 0.0058f * scale_lin};
      for (int k = 0; k < 18; ++k) {
        const float t = static_cast<float>(k) / 17.0f;
        cp[static_cast<size_t>(k)] = lerp3(c_orig, c_ins, t) + V3{0.0f, -0.0012f * std::sin(kPi * t) * scale_lin, 0.0f};
        const float tip_s = std::sqrt(std::max(0.08f, 1.0f - std::pow(t, 2.5f)));
        crx[static_cast<size_t>(k)] = 0.0018f * tip_s * scale_lin;
        cry[static_cast<size_t>(k)] = 0.00070f * tip_s * scale_lin;
      }
      append_bishop_tube(dst, cp, crx, cry, 12, BoneMaterialKind::ReproductivePeritonealFold, 218u, j_pelv);
    }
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
      append_bishop_tube(dst, rdl_p, rdl_rx, rdl_ry, 12, BoneMaterialKind::ReproductivePeritonealFold, 226u, j_pelv);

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
      append_bishop_tube(dst, usl_p, usl_rx, usl_ry, 12, BoneMaterialKind::ReproductivePeritonealFold, 222u, j_pelv);
    }

    // 2F. 8-Coil Corkscrew Uterine Artery + Uterovaginal Venous Plexus + Ovarian Artery +
    //     4-Strand Pampiniform Plexus + Tubo-Ovarian Arcade (smooth curvature-safe Bishop sweeps!)
    {
      constexpr int kUaPts = 112;
      std::vector<V3> ua_p(kUaPts), uv_p(kUaPts);
      std::vector<float> ua_r(kUaPts), uv_r(kUaPts);
      const V3 ua_lat{cervix_base.x + sgn * (sagittal_cutaway ? 0.024f : 0.031f) * scale_lin,
                      isth_mid.y - 0.0028f * scale_lin, isth_mid.z - 0.0020f * scale_lin};
      for (int k = 0; k < kUaPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kUaPts - 1);
        const float root_tap = std::sqrt(std::max(0.24f, smoothstep01(t / 0.10f)));
        if (t < 0.26f) {
          const float tt = t / 0.26f;
          const V3 bp = lerp3(ua_lat, isth_mid + V3{sgn * 0.0125f * scale_lin, 0.0f, +0.0010f * scale_lin}, tt);
          ua_p[static_cast<size_t>(k)] = bp + V3{0.0f, 0.0005f * std::sin(kPi * 2.0f * tt) * scale_lin, +0.0009f * scale_lin};
          uv_p[static_cast<size_t>(k)] = bp + V3{0.0f, -0.0016f * scale_lin, -0.0004f * scale_lin};
        } else {
          const float ta = (t - 0.26f) / 0.74f;
          const float f_idx = 27.0f + ta * 28.0f;
          const V3 sp = sample_ut_spine(f_idx);
          const float rx_u = sample_ut_rx(f_idx);
          const float helix = ta * kPi * 10.0f;
          const float h_r = 0.00078f * smoothstep01(ta / 0.14f) * scale_lin;
          ua_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0015f * scale_lin + std::cos(helix) * h_r * 0.65f),
              std::sin(helix) * h_r * 0.40f,
              +0.0020f * scale_lin + std::sin(helix) * h_r * 0.50f,
          };
          uv_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0029f * scale_lin),
              -0.0007f * scale_lin,
              +0.0003f * scale_lin + std::cos(helix * 0.5f) * 0.00070f * scale_lin,
          };
        }
        ua_r[static_cast<size_t>(k)] = (0.00080f - 0.00016f * t) * root_tap * scale_lin;
        uv_r[static_cast<size_t>(k)] = (0.00098f - 0.00015f * t) * root_tap * scale_lin;
      }
      // Gentle Laplacian polyline corner smoothing across isthmus elbow (eliminates sharp bends!)
      auto smooth_elbow = [](std::vector<V3>& poly, int passes) {
        const size_t n = poly.size();
        for (int pass = 0; pass < passes; ++pass) {
          std::vector<V3> tmp = poly;
          for (size_t i = 1u; i + 1u < n; ++i) {
            tmp[i] = poly[i] * 0.50f + (poly[i - 1u] + poly[i + 1u]) * 0.25f;
          }
          poly.swap(tmp);
        }
      };
      smooth_elbow(ua_p, 12);
      smooth_elbow(uv_p, 20);
      append_bishop_round_tube(dst, ua_p, ua_r, 8, BoneMaterialKind::SystemicArtery, 232u, j_pelv);
      append_bishop_round_tube(dst, uv_p, uv_r, 8, BoneMaterialKind::SystemicVein,   224u, j_pelv);

      constexpr int kOvN = 36;
      const V3 hilum = ovary_ctr + V3{sgn * 0.003f * scale_lin, 0.004f * scale_lin, 0.001f * scale_lin} +
                       (sagittal_cutaway ? (ey_ov * 1.15f) : V3{0.0f, 0.0f, 0.0f});
      const V3 brim_top{cervix_base.x + sgn * 0.049f * scale_lin, cervix_base.y + 0.077f * scale_lin, cervix_base.z - 0.012f * scale_lin};
      std::vector<V3> oa_p(kOvN);
      std::vector<float> oa_r(kOvN);
      for (int k = 0; k < kOvN; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kOvN - 1);
        const float top_t = std::sqrt(std::max(0.24f, smoothstep01((1.0f - t) / 0.14f)));
        const V3 cp = lerp3(hilum, brim_top, t) + V3{sgn * 0.004f * std::sin(kPi * t) * scale_lin, 0.0f, -0.004f * std::sin(kPi * t) * scale_lin};
        oa_p[static_cast<size_t>(k)] = cp + V3{std::sin(t * kPi * 6.0f) * 0.00072f * (1.0f - 0.7f * t) * scale_lin, 0.0f,
                                               std::cos(t * kPi * 6.0f) * 0.00072f * (1.0f - 0.7f * t) * scale_lin};
        oa_r[static_cast<size_t>(k)] = 0.00076f * top_t * scale_lin;
      }
      append_bishop_round_tube(dst, oa_p, oa_r, 8, BoneMaterialKind::SystemicArtery, 230u, j_pelv);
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
        append_bishop_round_tube(dst, ov_p, ov_r, 8, BoneMaterialKind::SystemicVein, 222u, j_pelv);
      }

      std::vector<V3> anast_p(14);
      std::vector<float> anast_r(14, 0.00060f * scale_lin);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        anast_p[static_cast<size_t>(k)] = lerp3(ua_p.back(), hilum, t) +
            V3{0.0f, 0.0032f * std::sin(kPi * t) * scale_lin, -0.0022f * std::sin(kPi * t) * scale_lin};
      }
      append_bishop_round_tube(dst, anast_p, anast_r, 6, BoneMaterialKind::SystemicArtery, 228u, j_pelv);
    }
  });

  // Deterministic serial merge (Left side 0, then Right side 1) -> 1T == 8T bit-for-bit identical!
  for (const auto& sm : side_meshes) merge_bone_mesh_adx(out_mesh, sm);
}

#endif  // BS_EDITION_FULL

}  // namespace bs::anatomy::repro_detail
