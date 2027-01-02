// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Sub-millimeter adult Female Internal Reproductive Anatomy: dual-axis Uterus/Cervix,
 * asymmetric hollow Vagina w/ 4-layer histological cutaway, refined Anterior/Posterior
 * Vaginal Fornices & smooth transverse mucosal rugae, postmenopausal 60y-90y involution,
 * fused Female Urethra, Skene's & Bartholin's Glands, and `build_female_reproductive_submm`.
 */
#include "anatomy/reproductive/reproductive_common.h"

#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace repro_detail;

namespace repro_detail {

#if BS_EDITION_FULL

namespace {

// Deterministic double-precision area-weighted smooth vertex normals (1T == 8T; sub-mm safe).
std::vector<V3> compute_smooth_normals_det(const std::vector<V3>& pts, const std::vector<uint32_t>& tris) {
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

void append_submesh_det(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& pts,
    const std::vector<uint32_t>& tris,
    const std::vector<uint8_t>& mat_v,
    const std::vector<uint8_t>& ao_v,
    uint8_t j_pelv) {
  const size_t nv = pts.size();
  if (nv < 3u || tris.size() < 3u) return;
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  const std::vector<V3> nrm = compute_smooth_normals_det(pts, tris);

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

// Single-pole watertight right-handed UV ellipsoid (open_edges == 0, deg == 0, inv == 0).
void append_watertight_ellipsoid(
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
    tris.push_back(p_south);
    tris.push_back(r0 + sn);
    tris.push_back(r0 + static_cast<uint32_t>(is));
  }
  for (int ir = 0; ir + 1 < n_int; ++ir) {
    const uint32_t rA = 1u + static_cast<uint32_t>(ir * lon);
    const uint32_t rB = 1u + static_cast<uint32_t>((ir + 1) * lon);
    for (int is = 0; is < lon; ++is) {
      const uint32_t sn = static_cast<uint32_t>((is + 1) % lon);
      tris.push_back(rA + static_cast<uint32_t>(is));
      tris.push_back(rA + sn);
      tris.push_back(rB + sn);
      tris.push_back(rA + static_cast<uint32_t>(is));
      tris.push_back(rB + sn);
      tris.push_back(rB + static_cast<uint32_t>(is));
    }
  }
  const uint32_t r_last = 1u + static_cast<uint32_t>((n_int - 1) * lon);
  for (int is = 0; is < lon; ++is) {
    const uint32_t sn = static_cast<uint32_t>((is + 1) % lon);
    tris.push_back(p_north);
    tris.push_back(r_last + static_cast<uint32_t>(is));
    tris.push_back(r_last + sn);
  }
  const size_t nv = pts.size();
  append_submesh_det(mesh, pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)),
                     std::vector<uint8_t>(nv, ao_val), j_pelv);
}

// Bishop parallel-transport watertight tube with domed end caps (open_edges == 0, inv == 0).
void append_watertight_tube(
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

  std::vector<V3> u_frames(static_cast<size_t>(nr));
  std::vector<V3> v_frames(static_cast<size_t>(nr));
  std::vector<V3> t_frames(static_cast<size_t>(nr));
  V3 prev_u{1.0f, 0.0f, 0.0f};
  V3 prev_t{};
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
    t_frames[static_cast<size_t>(i)] = tang;
    u_frames[static_cast<size_t>(i)] = u_ax;
    v_frames[static_cast<size_t>(i)] = norm3(cross3(tang, u_ax));
  }

  // Add 1 smooth dome ring before start and 1 after end so cap transitions smoothly (inv == 0).
  const int total_r = nr + 2;
  std::vector<V3> pts;
  std::vector<uint8_t> ao_v;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(total_r * segs + 2));
  ao_v.reserve(static_cast<size_t>(total_r * segs + 2));

  const float r0_cap = 0.50f * (rx.front() + ry.front());
  const float r1_cap = 0.50f * (rx.back() + ry.back());

  auto emit_ring = [&](const V3& c, const V3& ua, const V3& va, float rxi, float ryi) {
    for (int s = 0; s < segs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      pts.push_back(c + ua * (rxi * std::cos(a)) + va * (ryi * std::sin(a)));
      ao_v.push_back(ao_val);
    }
  };

  // Start bevel ring (60 deg dome step)
  emit_ring(path.front() - t_frames.front() * (r0_cap * 0.45f), u_frames.front(), v_frames.front(),
            rx.front() * 0.68f, ry.front() * 0.68f);
  for (int i = 0; i < nr; ++i) {
    emit_ring(path[static_cast<size_t>(i)], u_frames[static_cast<size_t>(i)], v_frames[static_cast<size_t>(i)],
              rx[static_cast<size_t>(i)], ry[static_cast<size_t>(i)]);
  }
  // End bevel ring (60 deg dome step)
  emit_ring(path.back() + t_frames.back() * (r1_cap * 0.45f), u_frames.back(), v_frames.back(),
            rx.back() * 0.68f, ry.back() * 0.68f);

  const uint32_t c0 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.front() - t_frames.front() * (r0_cap * 0.72f));
  ao_v.push_back(ao_val);
  const uint32_t c1 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.back() + t_frames.back() * (r1_cap * 0.72f));
  ao_v.push_back(ao_val);

  for (int i = 0; i + 1 < total_r; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * segs);
    const uint32_t rB = static_cast<uint32_t>((i + 1) * segs);
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      tris.push_back(rA + static_cast<uint32_t>(s));
      tris.push_back(rA + sn);
      tris.push_back(rB + sn);
      tris.push_back(rA + static_cast<uint32_t>(s));
      tris.push_back(rB + sn);
      tris.push_back(rB + static_cast<uint32_t>(s));
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((total_r - 1) * segs);
  for (int s = 0; s < segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
    tris.push_back(c0);
    tris.push_back(sn);
    tris.push_back(static_cast<uint32_t>(s));
    tris.push_back(c1);
    tris.push_back(last_r + static_cast<uint32_t>(s));
    tris.push_back(last_r + sn);
  }
  const size_t nv = pts.size();
  append_submesh_det(mesh, pts, tris, std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)), ao_v, j_pelv);
}

void append_watertight_round_tube(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& path,
    const std::vector<float>& r,
    int segs,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv) {
  append_watertight_tube(mesh, path, r, r, segs, mat, ao_val, j_pelv);
}

void merge_bone_mesh(ProceduralBoneMesh& dst, const ProceduralBoneMesh& src) {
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

}  // namespace

void build_female_uterocervix_vagina_submm(
    ProceduralBoneMesh& out_mesh,
    const V3& cervix_base,
    const PelvicReproFrame& pf,
    float scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
  // ============================================================================================
  // 1. TRUE DUAL-AXIS ANATOMICAL UTERUS/CERVIX + ASYMMETRIC HOLLOW VAGINA + FUSED FEMALE URETHRA
  //    Grounded in Barnhart (2006), Luo/Betschart MRI, DeLancey Levels I-III, Danforth (1983),
  //    and Merz (1996) / Mac Bride (2010) postmenopausal involution physiology:
  //    - 67 mm Anterior Vaginal Wall (fused 38 mm Female Urethra, Urethral Carina & Tubercle,
  //      fine lower transverse rugae, smooth Pawlik's Triangle, shallow Anterior Fornix)
  //    - 93 mm Posterior Vaginal Wall (+26 mm longer, perineal pelvic flexure, 16 silky chevron
  //      mucosal rugae, roomy 18 mm deep Posterior Fornix dome beneath Pouch of Douglas)
  //    - Oblique ~80 deg anteverted Cervix w/ plump rounded 3D Portio Vaginalis (shorter thicker
  //      Anterior Lip vs longer sleeker Posterior Lip), smooth C2 fornix pocket clearance,
  //      and postmenopausal involution strictly gated to age >= 60 (exact 0.0000 on 22y Hannah!)
  //    - 100% watertight intact topology (open_edges == 0, inv == 0), deterministic parallel build!
  // ============================================================================================
  constexpr int kUtR = 84;
  constexpr int kPortioR = 16;  // Ring 16 follows the exact oblique 360-deg Vaginal Fornix attachment line!
  constexpr int kSegs = 64;     // Divisible by 4 -> s=48 anterior midline, s=16 posterior midline!
  constexpr int kHalfSegs = kSegs / 2 + 1;

  // Postmenopausal senescence factor strictly zero for age <= 60y (age_u = (age - 23)/62 <= 37/62):
  // exact 0.0000 change on 22y Hannah and all premenopausal / <= 60y adults, ramping smoothly 60y -> 85y/90y!
  constexpr float kAge60U = 37.0f / 62.0f;
  const float postmeno_w = (age_u > kAge60U)
      ? smoothstep01((age_u - kAge60U) / (1.0f - kAge60U))
      : 0.0f;

  // Postmenopausal uterine corpus involution (Merz 1996): corpus/fundus regresses selectively
  // relative to the denser fibrous cervix (shifting corpus:cervix ratio from ~2:1 toward ~1.1:1),
  // while vaginal rugae efface and fornices shallow gently (GSM estrogen depletion).
  const V3 ext_os = cervix_base + V3{0.0f, -0.004f * scale_lin, -0.004f * scale_lin};
  const float ut_len = 0.079f * (1.0f - 0.065f * postmeno_w) * scale_lin;

  auto eval_ut_spine = [&](float u) -> V3 {
    const float uc = std::clamp(u, 0.0f, 1.0f);
    // Slight reduction in anteflexion curvature in late postmenopausal atrophic uterus
    const float flex_k = 1.0f - 0.14f * postmeno_w;
    const float y_off = ut_len * (0.91f * uc - 0.14f * flex_k * uc * uc);
    const float z_off = ut_len * (0.31f * uc + 0.17f * flex_k * uc * uc);
    return {ext_os.x, ext_os.y + y_off, ext_os.z + z_off};
  };
  auto eval_ut_tang = [&](float u) -> V3 {
    const float u0 = std::max(0.0f, u - 0.004f);
    const float u1 = std::min(1.0f, u + 0.004f);
    return norm3(eval_ut_spine(u1) - eval_ut_spine(u0));
  };
  auto eval_ut_radii = [&](float u, float& out_rx, float& out_rya, float& out_ryp) {
    // True plump rounded bullnose ectocervical dome over u = 0.00..0.165 (ZERO flat-bottomed corners!)
    const float lip_t = std::clamp(u / 0.165f, 0.0f, 1.0f);
    const float lip_dome = 0.14f + 0.86f * std::sin(kPi * 0.5f * std::pow(lip_t, 0.78f));
    const float isth = 1.0f - (0.12f - 0.04f * postmeno_w) * std::exp(-std::pow((u - 0.41f) / 0.075f, 2.0f));
    const float ub = std::clamp((u - 0.38f) / 0.62f, 0.0f, 1.0f);
    const float corp_w = smoothstep01(ub / 0.58f);
    // Selective postmenopausal myometrial corpus involution (zero change when postmeno_w == 0)
    const float corp_inv_x = 1.0f - 0.14f * postmeno_w * corp_w;
    const float corp_inv_ap = 1.0f - 0.16f * postmeno_w * corp_w;
    // Slight cervical portio slenderizing & flattening in late senescence (postmeno_w > 0)
    const float cerv_inv = 1.0f - 0.05f * postmeno_w * (1.0f - corp_w);
    // Purely u-dependent ellipsoidal pear dome -> exact 0.0000 mm match between outer shell & cutaway!
    const float td_u = std::clamp((u - 0.76f) / 0.24f, 0.0f, 1.0f);
    const float dome = std::sqrt(std::max(0.0f, 1.0f - td_u * td_u));
    out_rx = std::max(0.00055f, (0.0118f + 0.0148f * corp_w) * lip_dome * isth * dome * corp_inv_x * cerv_inv) * scale_lin;
    const float ap_base = (0.0102f + 0.0067f * corp_w) * lip_dome * isth * dome * corp_inv_ap * cerv_inv;
    // Anterior cervical lip shorter & thicker (+8%); posterior lip longer & sleeker (-7%); corpus fuller posteriorly
    out_rya = std::max(0.00055f, ap_base * (1.0f + 0.08f * (1.0f - corp_w) - 0.09f * corp_w)) * scale_lin;
    out_ryp = std::max(0.00055f, ap_base * (1.0f - 0.07f * (1.0f - corp_w) + 0.09f * corp_w)) * scale_lin;
  };
  // Oblique 360-deg Vaginal-Fornix attachment line along cervix:
  //   Anterior (sa=-1): u = 0.132 (~10.4 mm -> shallow Anterior Fornix, shorter Anterior Lip)
  //   Lateral  (sa= 0): u = 0.215 (~17.0 mm -> Lateral Fornices)
  //   Posterior(sa=+1): u = 0.322 (~25.4 mm -> deep arched Posterior Fornix, longer Posterior Lip)
  // Postmenopausal portio vaginalis flattens slightly toward flush vault (exact 0 change for age <= 60).
  auto u_attach_fn = [&](float sa) -> float {
    const float portio_scale = 1.0f - 0.16f * postmeno_w;
    return (0.215f + 0.095f * sa + 0.012f * sa * sa) * portio_scale;
  };

  // 1A. Ring-Warped Polygon-Edge-Aligned Uterus + Cervix Outer Shell (`84x64`), built in parallel!
  std::array<V3, kSegs> fornix_ring{};
  std::array<V3, kSegs> fornix_sup{};
  {
    const int n_cols_sh = sagittal_cutaway ? kHalfSegs : kSegs;
    const size_t grid_n = static_cast<size_t>(kUtR * n_cols_sh);
    std::vector<V3> pts(grid_n);
    std::vector<uint8_t> mats(grid_n);
    std::vector<uint8_t> ao_v(grid_n);

    const uint8_t m_ect = static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa);
    const uint8_t m_ser = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);

    bs::parallel_for(0u, static_cast<size_t>(kUtR), [&](size_t iu) {
      const int i = static_cast<int>(iu);
      const float fi = static_cast<float>(i);
      const float f_sup = (i > kPortioR)
          ? ((fi - static_cast<float>(kPortioR)) / static_cast<float>(kUtR - 1 - kPortioR))
          : 0.0f;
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
        const float cornu_x = 0.0024f * (1.0f - 0.18f * postmeno_w) * cornu_env * std::pow(std::fabs(ca), 3.0f) * scale_lin;
        const float dome_fade = smoothstep01((1.0f - u) / 0.10f);
        const float post_ridge = (sa > 0.0f && i > kPortioR)
            ? (0.00050f * std::pow(sa, 3.0f) * std::sin(kPi * f_sup) * scale_lin)
            : 0.0f;
        const float micro = (i > kPortioR)
            ? ((0.00012f * std::sin(u * 42.0f + ang * 3.0f)) * std::sin(kPi * f_sup) * dome_fade * scale_lin)
            : 0.0f;
        const V3 p = sp + u_ax * (ca * (rx_i + cornu_x + micro)) + v_ax * (sa * (ry_s + micro) + post_ridge);
        const size_t idx = static_cast<size_t>(i * n_cols_sh + m);
        pts[idx] = p;
        mats[idx] = (i <= kPortioR) ? m_ect : m_ser;
        const float isth_ao = 12.0f * std::exp(-std::pow((u - 0.41f) / 0.075f, 2.0f));
        const float forn_ao = sagittal_cutaway
            ? (16.0f * std::exp(-std::pow((fi - static_cast<float>(kPortioR)) / 2.2f, 2.0f)))
            : 0.0f;
        const float lat_ao = 9.0f * std::pow(std::fabs(ca), 4.0f) * (1.0f - 0.5f * cornu_env) * dome_fade;
        ao_v[idx] = static_cast<uint8_t>(std::clamp(236.0f - isth_ao - forn_ao - lat_ao, 188.0f, 244.0f));
      }
    });

    for (int m = 0; m < n_cols_sh; ++m) {
      const int s = sagittal_cutaway ? ((48 + m) % kSegs) : m;
      fornix_ring[static_cast<size_t>(s)] = pts[static_cast<size_t>(kPortioR * n_cols_sh + m)];
      fornix_sup[static_cast<size_t>(s)] = pts[static_cast<size_t>((kPortioR + 4) * n_cols_sh + m)];
    }
    if (sagittal_cutaway) {
      for (int s = 0; s < kSegs; ++s) {
        const int sm = (kSegs - s) % kSegs;
        if (std::cos((2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs)) < -1e-4f) {
          const V3& src_r = fornix_ring[static_cast<size_t>(sm)];
          const V3& src_s = fornix_sup[static_cast<size_t>(sm)];
          fornix_ring[static_cast<size_t>(s)] = {2.0f * ext_os.x - src_r.x, src_r.y, src_r.z};
          fornix_sup[static_cast<size_t>(s)] = {2.0f * ext_os.x - src_s.x, src_s.y, src_s.z};
        }
      }
    }

    std::vector<uint32_t> tris;
    const int seg_cnt = sagittal_cutaway ? (kHalfSegs - 1) : kSegs;
    tris.reserve(static_cast<size_t>((kUtR + 2) * seg_cnt * 6));
    for (int i = 0; i + 1 < kUtR; ++i) {
      const uint32_t rA = static_cast<uint32_t>(i * n_cols_sh);
      const uint32_t rB = static_cast<uint32_t>((i + 1) * n_cols_sh);
      for (int m = 0; m < seg_cnt; ++m) {
        const uint32_t s0 = static_cast<uint32_t>(m);
        const uint32_t s1 = static_cast<uint32_t>(sagittal_cutaway ? (m + 1) : ((m + 1) % kSegs));
        tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
        tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
      }
    }
    if (!sagittal_cutaway) {
      // Smooth rounded External Os dimple bevel (2 rings + recessed center) so normals transition cleanly (inv == 0)!
      const V3 os_ctr0 = eval_ut_spine(0.0f);
      const V3 os_tang = eval_ut_tang(0.0f);
      const uint32_t b0_off = static_cast<uint32_t>(pts.size());
      for (int s = 0; s < kSegs; ++s) {
        const V3 r0_p = pts[static_cast<size_t>(s)];
        pts.push_back(lerp3(r0_p, os_ctr0, 0.36f) + os_tang * (0.00032f * scale_lin));
        mats.push_back(m_ect);
        ao_v.push_back(186u);
      }
      const uint32_t b1_off = static_cast<uint32_t>(pts.size());
      for (int s = 0; s < kSegs; ++s) {
        const V3 r0_p = pts[static_cast<size_t>(s)];
        pts.push_back(lerp3(r0_p, os_ctr0, 0.72f) + os_tang * (0.00090f * scale_lin));
        mats.push_back(m_ect);
        ao_v.push_back(152u);
      }
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(os_ctr0 + os_tang * (0.00125f * scale_lin));
      mats.push_back(m_ect);
      ao_v.push_back(126u);

      // Smooth rounded fundus apex pole (exact convex dome cap, inv == 0, open_edges == 0)
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(eval_ut_spine(1.0f) + eval_ut_tang(1.0f) * (0.00016f * scale_lin));
      mats.push_back(m_ser);
      ao_v.push_back(240u);

      const uint32_t last_r = static_cast<uint32_t>((kUtR - 1) * kSegs);
      for (int s = 0; s < kSegs; ++s) {
        const uint32_t su = static_cast<uint32_t>(s);
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
        // Bottom bevel strips: b0 -> ring 0, b1 -> b0, c0 -> b1 (outward downward-dimpled winding)
        tris.push_back(b0_off + su); tris.push_back(b0_off + sn); tris.push_back(sn);
        tris.push_back(b0_off + su); tris.push_back(sn);          tris.push_back(su);
        tris.push_back(b1_off + su); tris.push_back(b1_off + sn); tris.push_back(b0_off + sn);
        tris.push_back(b1_off + su); tris.push_back(b0_off + sn); tris.push_back(b0_off + su);
        tris.push_back(c0);          tris.push_back(b1_off + sn); tris.push_back(b1_off + su);
        // Top fundus pole cap
        tris.push_back(c1);          tris.push_back(last_r + su); tris.push_back(last_r + sn);
      }
    }
    append_submesh_det(out_mesh, pts, tris, mats, ao_v, j_pelv);
  }

  // 1B. TRUE ASYMMETRIC HOLLOW 3D VAGINA (`112x64` Outer Muscularis + `112x33` Sculpted Inner Mucosa +
  //     3-Layer Sagittal Cut Walls): refined C2-smooth Anterior/Posterior Vaginal Fornices surrounding
  //     the cervical ectocervix, smooth bi-harmonic rounded transverse vaginal rugae & mucosal folds,
  //     and postmenopausal GSM rugal smoothing / fornix shallowing (exact 0.0000 change on 22y!).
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

  const float rugae_age_gain = 1.0f - 0.68f * postmeno_w;
  const float wall_age_gain  = 1.0f - 0.18f * postmeno_w;
  const float vault_x_gain   = 1.0f - 0.09f * postmeno_w;
  const float forn_depth_age = 1.0f - 0.24f * postmeno_w;

  bs::parallel_for(0u, static_cast<size_t>(n_vcols), [&](size_t mu) {
    const int m = static_cast<int>(mu);
    const int s = sagittal_cutaway ? ((48 + m) % kSegs) : m;
    const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
    const float ca = std::cos(ang), sa = std::sin(ang);
    const float w_ant = std::max(0.0f, -sa);
    const float w_post = std::max(0.0f, sa);
    const float w_lat = std::max(0.0f, 1.0f - std::fabs(sa));

    // Cubic Bezier control points for inner mucosal meridian `s`:
    //   B0 = Introitus (Level III transverse elliptical slit)
    //   B1 = Pelvic Flexure (Level III->II smooth posterior sweep)
    //   B2 = Arched Fornix Vault Dome clearing the protruding Portio Vaginalis (anterior shallow,
    //        lateral arched, deep roomy posterior fornix dome beneath Pouch of Douglas!)
    //   B3 = Exact oblique Fornix Attachment Ring `fornix_ring[s]` on Cervix (0.000 mm seam!)
    const V3 B0 = vag_bot + V3{0.0112f * ca * scale_lin, 0.0f, -0.0048f * sa * scale_lin};
    const V3 B1 = vag_flex + V3{0.0128f * vault_x_gain * ca * scale_lin, 0.0012f * sa * scale_lin,
                                -(0.0056f * w_ant + 0.0094f * w_post) * sa * scale_lin};
    const V3 B3 = fornix_ring[static_cast<size_t>(s)];
    const V3 n_rad = norm3(V3{ca, 0.0f, 0.0f} + v_cerv * sa);
    const float forn_clear = (0.0033f * w_ant + 0.0068f * w_lat + 0.0142f * w_post) * forn_depth_age * scale_lin;
    const float forn_drop  = (0.0088f * w_ant + 0.0118f * w_lat + 0.0182f * w_post) * forn_depth_age * scale_lin;
    const V3 B2 = B3 + n_rad * forn_clear - t_cerv * forn_drop;

    const V3 Psup = fornix_sup[static_cast<size_t>(s)];
    const float u_att_s = u_attach_fn(sa);
    for (int i = 0; i < kVagR; ++i) {
      const float tv = static_cast<float>(i) / static_cast<float>(kVagR - 1);
      const float u = 1.0f - tv;
      V3 p_base = B0 * (u * u * u) + B1 * (3.0f * u * u * tv) + B2 * (3.0f * u * tv * tv) + B3 * (tv * tv * tv);

      // Subtle arched circumferential fornix vault expansion (tv = 0.72..0.98) framing cervical ectocervix
      const float forn_vault_env = smoothstep01((tv - 0.68f) / 0.16f) * smoothstep01((0.99f - tv) / 0.14f);
      const float vault_arch = (0.00055f * w_ant + 0.00085f * w_lat + 0.00145f * w_post) * forn_vault_env * forn_depth_age * scale_lin;
      p_base = p_base + n_rad * vault_arch;

      // C2-smooth analytical clearance around protruding Portio Vaginalis (ZERO hard slope kinks,
      // guaranteed hollow circumferential fornix pocket around anterior & posterior cervical lips!)
      if (tv > 0.32f && tv < 0.97f) {
        const V3 rel_c = p_base - ext_os;
        const float u_proj = dot3(rel_c, t_cerv) / std::max(1e-5f, ut_len);
        const float proj_win = smoothstep01((u_proj + 0.05f) / 0.06f) * smoothstep01((u_att_s - u_proj) / 0.05f);
        if (proj_win > 1e-4f) {
          const float u_cl = std::clamp(u_proj, 0.0f, u_att_s);
          const V3 sp_c = eval_ut_spine(u_cl);
          float rx_c = 0.0f, rya_c = 0.0f, ryp_c = 0.0f;
          eval_ut_radii(u_cl, rx_c, rya_c, ryp_c);
          const float ry_c = (sa >= 0.0f) ? ryp_c : rya_c;
          const float r_cerv = std::sqrt((rx_c * ca) * (rx_c * ca) + (ry_c * sa) * (ry_c * sa));
          const float clear_mm = (0.0025f * (1.0f - 0.22f * postmeno_w)) * smoothstep01((0.97f - tv) / 0.15f);
          const float min_r = r_cerv + clear_mm * scale_lin;
          const V3 d_lat = p_base - sp_c - t_cerv * dot3(p_base - sp_c, t_cerv);
          const float cur_r = len3(d_lat);
          const float deficit = min_r - cur_r;
          const float eps = 0.00045f * scale_lin;
          const float soft_push = 0.5f * (deficit + std::sqrt(deficit * deficit + eps * eps)) - 0.5f * eps;
          if (soft_push > 0.0f) {
            p_base = p_base + n_rad * (soft_push * proj_win);
          }
        }
      }

      // DeLancey Level II W/H-shape lateral longitudinal vaginal sulci (ATFP grooves along ca = +-1)
      const float lvl2_w = smoothstep01((tv - 0.14f) / 0.16f) * smoothstep01((0.76f - tv) / 0.16f);
      const float wh_lat = -0.0014f * std::pow(std::fabs(ca), 3.0f) * lvl2_w * scale_lin;

      // DISTINCT ANTERIOR vs POSTERIOR WALL MUCOSAL RELIEF:
      // 1. ANTERIOR WALL (sa < 0):
      //    - Carina urethralis vaginae + Urethral Tubercle on lower 52%
      //    - Smooth rounded bi-harmonic anterior transverse rugae on lower 52%
      //    - Smooth rugae-free Pawlik's Triangle across upper 42% (tv = 0.56..0.94)
      const float carina_len = smoothstep01((tv - 0.02f) / 0.07f) * smoothstep01((0.55f - tv) / 0.11f);
      const float ur_tubercle = std::exp(-std::pow((tv - 0.11f) / 0.055f, 2.0f));
      const float carina_in = (0.00145f * carina_len + 0.00085f * ur_tubercle) * std::pow(w_ant, 2.1f) * scale_lin;
      const float ant_rug_env = smoothstep01((tv - 0.04f) / 0.06f) * smoothstep01((0.53f - tv) / 0.09f) * w_ant;
      const float ant_ph = tv * 14.0f * 2.0f * kPi + 0.45f * std::fabs(ca);
      // Rounded fleshy mucosal crest profile (broad smooth crest, delicate narrow trough)
      const float ant_wave = std::sin(ant_ph) + 0.14f * std::sin(2.0f * ant_ph - 0.5f * kPi);
      const float ant_rug = 0.00031f * ant_wave * ant_rug_env * rugae_age_gain * scale_lin;

      // 2. POSTERIOR WALL (sa > 0):
      //    - Slightly off-center Posterior Column of Rugae (interdigitates w/ anterior column)
      //    - 16 silky-smooth, rounded-crest chevron posterior transverse rugae rising 75% up wall
      //    - Delicate lateral mucosal micro-folds blending into the smooth glossy Posterior Fornix dome
      const float post_col_env = smoothstep01((tv - 0.03f) / 0.08f) * smoothstep01((0.76f - tv) / 0.12f);
      const float post_col = 0.00070f * post_col_env * std::pow(w_post, 2.3f) * (0.55f + 0.45f * rugae_age_gain) * scale_lin;
      const float post_rug_env = smoothstep01((tv - 0.04f) / 0.06f) * smoothstep01((0.75f - tv) / 0.10f) * w_post;
      const float post_ph = tv * 16.0f * 2.0f * kPi - 1.15f * std::fabs(ca) + kPi;
      const float post_chevron = std::sin(post_ph) + 0.16f * std::sin(2.0f * post_ph - 0.5f * kPi);
      const float post_rug = 0.00070f * post_chevron * post_rug_env * rugae_age_gain * scale_lin;
      const float lat_fold_env = smoothstep01((tv - 0.08f) / 0.10f) * smoothstep01((0.72f - tv) / 0.12f) * w_lat;
      const float lat_fold = 0.00022f * std::sin(tv * 15.0f * 2.0f * kPi + 0.5f * kPi) * lat_fold_env * rugae_age_gain * scale_lin;

      const V3 n_out = norm3(V3{ca, 0.0f, 0.0f} + lerp3(V3{0.0f, 0.0f, -1.0f}, v_cerv, tv) * sa);
      const float in_relief = carina_in + post_col + ant_rug + post_rug + lat_fold;
      const V3 pi = p_base + n_out * (wh_lat - in_relief);

      // Wall thickness: thicker anterior urethrovaginal wall (4.1 mm) thinning to 2.8 mm at Pawlik's triangle;
      // steady 3.2 mm posterior rectovaginal muscularis (3.8 mm over perineal body), thinning postmenopausally.
      const float th_ant = (0.0041f * (1.0f - smoothstep01((tv - 0.45f) / 0.18f)) +
                            0.0028f * smoothstep01((tv - 0.45f) / 0.18f));
      const float th_post = 0.0032f + 0.0006f * std::exp(-std::pow((tv - 0.16f) / 0.12f, 2.0f));
      const float wall_th = (th_ant * w_ant + th_post * w_post + 0.0031f * w_lat) * wall_age_gain * scale_lin;
      const float carina_out = 0.00075f * (carina_len + 0.5f * ur_tubercle) * std::pow(w_ant, 2.0f) * scale_lin;
      const V3 po_raw = p_base + n_out * (wh_lat + wall_th + carina_out);
      const float sup_bl = smoothstep01((tv - 0.62f) / 0.38f);
      const V3 po = lerp3(po_raw, Psup + n_out * (0.00012f * scale_lin), sup_bl * sup_bl);

      const size_t idx = static_cast<size_t>(i * n_vcols + m);
      v_in[idx] = pi;
      v_out[idx] = po;

      const float forn_shade = 68.0f * std::exp(-std::pow((tv - 0.94f) / 0.08f, 2.0f)) * (0.6f + 0.4f * w_post) * forn_depth_age;
      const float rug_ao = (ant_rug / (0.00032f * scale_lin + 1e-6f)) * 18.0f +
                           (post_rug / (0.00072f * scale_lin + 1e-6f)) * 40.0f;
      const float car_ao = 16.0f * carina_len * std::pow(w_ant, 2.0f);
      v_in_ao[idx] = static_cast<uint8_t>(std::clamp(192.0f + rug_ao + car_ao - forn_shade, 98.0f, 242.0f));
      const float sulc_out_ao = 20.0f * std::pow(std::fabs(ca), 3.0f) * lvl2_w;
      v_out_ao[idx] = static_cast<uint8_t>(std::clamp(232.0f - sulc_out_ao, 194.0f, 242.0f));
    }
  });

  // Emit Vagina Outer Muscularis Shell (`vag_outer`) with watertight rounded bevel caps (open_edges == 0, inv == 0!)
  {
    std::vector<V3> pts = v_out;
    std::vector<uint8_t> ao_v = v_out_ao;
    std::vector<uint32_t> tris;
    const int seg_cnt = sagittal_cutaway ? (kHalfSegs - 1) : kSegs;
    tris.reserve(static_cast<size_t>((kVagR + 4) * seg_cnt * 6));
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
      // Watertight bottom rounded introitus dome (2 shared-edge bevel rings + pole) -> ZERO open edges, ZERO wall crease!
      V3 bot_ctr{};
      for (int s = 0; s < kSegs; ++s) bot_ctr = bot_ctr + v_out[static_cast<size_t>(s)];
      bot_ctr = bot_ctr * (1.0f / static_cast<float>(kSegs));

      const uint32_t bb1 = static_cast<uint32_t>(pts.size());
      for (int s = 0; s < kSegs; ++s) {
        pts.push_back(lerp3(v_out[static_cast<size_t>(s)], bot_ctr, 0.22f) + V3{0.0f, -0.0010f * scale_lin, 0.0f});
        ao_v.push_back(194u);
      }
      const uint32_t bb0 = static_cast<uint32_t>(pts.size());
      for (int s = 0; s < kSegs; ++s) {
        pts.push_back(lerp3(v_out[static_cast<size_t>(s)], bot_ctr, 0.62f) + V3{0.0f, -0.0015f * scale_lin, 0.0f});
        ao_v.push_back(172u);
      }
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(bot_ctr + V3{0.0f, -0.0017f * scale_lin, 0.0f});
      ao_v.push_back(156u);

      // Watertight top rounded cervicovaginal cap (exact ring centroid + 2 shared-edge bevel rings) -> open_edges == 0!
      const size_t last_r_off = static_cast<size_t>((kVagR - 1) * kSegs);
      V3 top_ctr{};
      for (int s = 0; s < kSegs; ++s) top_ctr = top_ctr + v_out[last_r_off + static_cast<size_t>(s)];
      top_ctr = top_ctr * (1.0f / static_cast<float>(kSegs));
      const V3 t_top = eval_ut_tang(0.24f);

      const uint32_t tb0 = static_cast<uint32_t>(pts.size());
      for (int s = 0; s < kSegs; ++s) {
        pts.push_back(lerp3(v_out[last_r_off + static_cast<size_t>(s)], top_ctr, 0.26f) + t_top * (0.0009f * scale_lin));
        ao_v.push_back(222u);
      }
      const uint32_t tb1 = static_cast<uint32_t>(pts.size());
      for (int s = 0; s < kSegs; ++s) {
        pts.push_back(lerp3(v_out[last_r_off + static_cast<size_t>(s)], top_ctr, 0.66f) + t_top * (0.0015f * scale_lin));
        ao_v.push_back(216u);
      }
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(top_ctr + t_top * (0.0017f * scale_lin));
      ao_v.push_back(212u);

      const uint32_t last_r = static_cast<uint32_t>(last_r_off);
      for (int s = 0; s < kSegs; ++s) {
        const uint32_t su = static_cast<uint32_t>(s);
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
        // Bottom cap strips: bb1 -> ring 0, bb0 -> bb1, c0 -> bb0
        tris.push_back(bb1 + su); tris.push_back(bb1 + sn); tris.push_back(sn);
        tris.push_back(bb1 + su); tris.push_back(sn);       tris.push_back(su);
        tris.push_back(bb0 + su); tris.push_back(bb0 + sn); tris.push_back(bb1 + sn);
        tris.push_back(bb0 + su); tris.push_back(bb1 + sn); tris.push_back(bb1 + su);
        tris.push_back(c0);       tris.push_back(bb0 + sn); tris.push_back(bb0 + su);
        // Top cap strips: last_r -> tb0, tb0 -> tb1, tb1 -> c1
        tris.push_back(last_r + su); tris.push_back(last_r + sn); tris.push_back(tb0 + sn);
        tris.push_back(last_r + su); tris.push_back(tb0 + sn);    tris.push_back(tb0 + su);
        tris.push_back(tb0 + su);    tris.push_back(tb0 + sn);    tris.push_back(tb1 + sn);
        tris.push_back(tb0 + su);    tris.push_back(tb1 + sn);    tris.push_back(tb1 + su);
        tris.push_back(c1);          tris.push_back(tb1 + su);    tris.push_back(tb1 + sn);
      }
    }
    const size_t nv = pts.size();
    append_submesh_det(out_mesh, pts, tris,
                       std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                       ao_v, j_pelv);
  }

  // In Cutaway mode: emit Hollow Inner Vaginal Mucosa + 3-Layer Sagittal Wall Cut Strips + Uterus Cutaway!
  if (sagittal_cutaway) {
    // 1. Hollow Inner Vaginal Mucosal Wall (inward-facing toward -X camera)
    {
      std::vector<uint32_t> tris;
      tris.reserve(static_cast<size_t>((kVagR - 1) * (kHalfSegs - 1) * 6));
      for (int i = 0; i + 1 < kVagR; ++i) {
        const uint32_t rA = static_cast<uint32_t>(i * kHalfSegs);
        const uint32_t rB = static_cast<uint32_t>((i + 1) * kHalfSegs);
        for (int m = 0; m + 1 < kHalfSegs; ++m) {
          const uint32_t s0 = static_cast<uint32_t>(m);
          const uint32_t s1 = static_cast<uint32_t>(m + 1);
          tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rA + s1);
          tris.push_back(rA + s0); tris.push_back(rB + s0); tris.push_back(rB + s1);
        }
      }
      const size_t nv = v_in.size();
      append_submesh_det(out_mesh, v_in, tris,
                         std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)),
                         v_in_ao, j_pelv);
    }

    // 2. 3-Layer Sagittal Cut Wall Cross-Sections (Anterior 67 mm wall & Posterior 93 mm wall)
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
        const V3 pi = v_in[static_cast<size_t>(i * kHalfSegs + m_idx)] + V3{-0.00004f, 0.0f, 0.0f};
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
      append_submesh_det(out_mesh, wp, wt, wm, wa, j_pelv);
    }

    // 1C. TRUE HISTOLOGICAL UTERUS & CERVIX MID-SAGITTAL CUTAWAY (`84x13`)
    const float repro_act = std::clamp(1.0f - age_u * 1.25f, 0.14f, 1.0f) * (1.0f - 0.35f * postmeno_w);
    const float endo_frac = (cycle_day <= 4.0f) ? 0.16f
        : (0.16f + 0.24f * std::clamp((cycle_day - 4.0f) / 18.0f, 0.0f, 1.0f));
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
      const float cerv_spindle = (0.13f + 0.19f * std::sin(kPi * std::clamp(u / 0.42f, 0.0f, 1.0f))) *
                                 (1.0f - 0.25f * postmeno_w);
      const float int_os_n = 1.0f - 0.36f * std::exp(-std::pow((u - 0.42f) / 0.048f, 2.0f));
      const float w_corp = smoothstep01((u - 0.39f) / 0.07f);
      const float cav_corp = (0.14f + 0.16f * smoothstep01((u - 0.46f) / 0.16f)) * int_os_n * fund_open *
                             (1.0f - 0.32f * postmeno_w);
      const float cav_f = (cerv_spindle * (1.0f - w_corp) + cav_corp * w_corp) * fund_open;

      const float f_rim = 0.86f + 0.05f * smoothstep01((u - 0.14f) / 0.12f);
      const float f_muc_f = std::min(0.62f, std::max(cav_f + 0.045f,
          (0.24f * (1.0f - w_corp) + endo_scale * 1.15f * w_corp) * int_os_n * fund_open));
      const float jz_taper = smoothstep01((u - 0.07f) / 0.14f);
      const float f_jz_f = std::min(0.74f,
          f_muc_f + ((0.16f * jz_taper) * (1.0f - w_corp) + (0.22f - 0.05f * postmeno_w) * w_corp) * fund_open);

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
      const uint8_t m_ra = (u < u_att_ant) ? m_muc : m_myo;
      const uint8_t m_rp = (u < u_att_post) ? m_muc : m_myo;
      const uint8_t m_wall = at_lip_tip ? m_muc : (in_cerv ? m_cerv : m_myo);
      const uint8_t m_inner = at_lip_tip ? m_muc : (hm ? ((jz_taper < 0.18f) ? m_cerv : m_jz) : m_myo);
      const uint8_t m_lm = hm ? m_muc : m_myo;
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
    append_submesh_det(out_mesh, cap_pts, cap_tris, cap_mats, cap_ao, j_pelv);

    // Organically Curved 3D Plicae Palmatae (Arbor Vitae Uteri) inside Fusiform Endocervical Canal!
    // Smoothly flattens in late postmenopausal senescence (postmeno_w > 0) while preserving exact topology.
    {
      const float plica_age = 1.0f - 0.50f * postmeno_w;
      constexpr int kStemN = 18;
      std::vector<V3> stem_p(kStemN);
      std::vector<float> stem_r(kStemN);
      for (int k = 0; k < kStemN; ++k) {
        const float tk = static_cast<float>(k) / static_cast<float>(kStemN - 1);
        const float u = 0.065f + tk * 0.320f;
        const V3 sp = eval_ut_spine(u);
        stem_p[static_cast<size_t>(k)] = {sp.x + 0.00228f * scale_lin, sp.y, sp.z};
        const float tap = std::sin(kPi * (0.12f + 0.76f * tk));
        stem_r[static_cast<size_t>(k)] = 0.00042f * plica_age * tap * scale_lin;
      }
      append_watertight_round_tube(out_mesh, stem_p, stem_r, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);

      for (int pf_i = 0; pf_i < 7; ++pf_i) {
        const float u0 = 0.080f + static_cast<float>(pf_i) * 0.040f;
        const float u1 = std::min(0.400f, u0 + 0.046f);
        const V3 sp0 = eval_ut_spine(u0);
        const V3 sp1 = eval_ut_spine(u1);
        const V3 t1 = eval_ut_tang(u1);
        const V3 vap1 = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, t1));
        float rx_d = 0.0f, ra_d = 0.0f, rp_d = 0.0f;
        eval_ut_radii(u1, rx_d, ra_d, rp_d);
        const float sp_w = (0.13f + 0.19f * std::sin(kPi * std::clamp(u1 / 0.42f, 0.0f, 1.0f))) * 0.80f *
                           (1.0f - 0.25f * postmeno_w);
        for (int dir = -1; dir <= 1; dir += 2) {
          const float reach = (dir > 0 ? ra_d : rp_d) * sp_w;
          const V3 pA{sp0.x + 0.00232f * scale_lin, sp0.y, sp0.z};
          const V3 pB = sp1 + vap1 * (static_cast<float>(dir) * reach) + V3{0.00125f * scale_lin, 0.0f, 0.0f};
          const V3 pM = lerp3(pA, pB, 0.48f) + t1 * (0.00055f * scale_lin) + V3{0.00032f * scale_lin, 0.0f, 0.0f};
          const std::vector<V3> fr_p = resample_catmull_rom({pA, pM, pB}, 7);
          std::vector<float> fr_r(7);
          for (int fk = 0; fk < 7; ++fk) {
            const float ft = static_cast<float>(fk) / 6.0f;
            fr_r[static_cast<size_t>(fk)] = (0.00038f - 0.00018f * ft) * plica_age * scale_lin;
          }
          append_watertight_round_tube(out_mesh, fr_p, fr_r, 6, BoneMaterialKind::ReproductiveMucosa, 228u, j_pelv);
        }
      }

      // 2 flush translucent Nabothian retention cysts (single-pole watertight ellipsoids)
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
        append_watertight_ellipsoid(out_mesh, nc, V3{0.00010f * scale_lin, 0.0f, 0.0f}, tn * r, vap * r,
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
      append_watertight_ellipsoid(out_mesh, vc, V3{0.00008f, 0.0f, 0.0f}, tang * vr, v_ap * (vr * 0.85f),
                                  6, 10, (av % 3 == 0) ? BoneMaterialKind::SystemicVein : BoneMaterialKind::SystemicArtery,
                                  228u, j_pelv);
      append_watertight_ellipsoid(out_mesh, vc + V3{-0.00006f, 0.0f, 0.0f}, V3{0.00004f, 0.0f, 0.0f},
                                  tang * (vr * 0.44f), v_ap * (vr * 0.40f),
                                  6, 8, BoneMaterialKind::ReproductiveJunctionalZone, 90u, j_pelv);
    }
  }

  // 1D. INTIMATELY FUSED FEMALE URETHRA (38 mm) + Embedded Skene's Paraurethral Glands + Bartholin's!
  {
    constexpr int kUrN = 24;
    std::vector<V3> fu_p(kUrN);
    std::vector<float> fu_r(kUrN);
    for (int k = 0; k < kUrN; ++k) {
      const float tk = static_cast<float>(k) / static_cast<float>(kUrN - 1);
      const float fi = 62.0f - tk * 59.0f;
      const int i0 = std::clamp(static_cast<int>(fi), 0, kVagR - 2);
      const float tf = fi - static_cast<float>(i0);
      const int ant_col = sagittal_cutaway ? 0 : 48;
      const V3 p_ant = lerp3(v_out[static_cast<size_t>(i0 * n_vcols + ant_col)],
                             v_out[static_cast<size_t>((i0 + 1) * n_vcols + ant_col)], tf);
      const float neck_curve = (sagittal_cutaway ? 0.0012f : 0.00055f) * std::pow(1.0f - tk, 3.0f);
      const float z_proud = sagittal_cutaway ? 0.00075f : 0.00012f;
      fu_p[static_cast<size_t>(k)] = p_ant + V3{0.0f, 0.00025f * (1.0f - tk) * scale_lin, (z_proud + neck_curve) * scale_lin};
      const float top_tap = (tk < 0.22f) ? (0.42f + 0.58f * smoothstep01(tk / 0.22f)) : 1.0f;
      fu_r[static_cast<size_t>(k)] = (0.00255f - 0.00025f * tk) * top_tap * scale_lin;
    }
    if (!sagittal_cutaway) {
      std::vector<float> fu_rx(kUrN), fu_ry(kUrN);
      for (int k = 0; k < kUrN; ++k) {
        fu_rx[static_cast<size_t>(k)] = fu_r[static_cast<size_t>(k)] * 1.12f;
        fu_ry[static_cast<size_t>(k)] = fu_r[static_cast<size_t>(k)] * 0.58f;
      }
      append_watertight_tube(out_mesh, fu_p, fu_rx, fu_ry, 16, BoneMaterialKind::ReproductiveUterusProstate, 226u, j_pelv);
    } else {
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
      append_submesh_det(out_mesh, fm_pts, fm_tri,
                         std::vector<uint8_t>(nv_fm, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)), fm_ao, j_pelv);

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
      append_submesh_det(out_mesh, u_pts, u_tri,
                         std::vector<uint8_t>(nv_u, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)), u_ao, j_pelv);
    }

    // Paired Skene's Paraurethral Glands & Bartholin's Glands (watertight single-pole ellipsoids + domed ducts!)
    const float gland_age = 1.0f - 0.16f * postmeno_w;
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      if (sagittal_cutaway && sgn < 0.0f) continue;
      const V3 skene_c = fu_p[19] + V3{sgn * 0.0019f * scale_lin, 0.0f, -0.0016f * scale_lin};
      append_watertight_ellipsoid(out_mesh, skene_c,
                                  V3{0.00115f * gland_age * scale_lin, 0.0f, 0.0f},
                                  V3{0.0f, 0.0016f * gland_age * scale_lin, 0.0f},
                                  V3{0.0f, 0.0f, 0.00095f * gland_age * scale_lin},
                                  8, 10, BoneMaterialKind::ReproductiveGlandularStroma, 224u, j_pelv);
      const V3 barth_c = vag_bot + V3{sgn * 0.0102f * scale_lin, 0.0068f * scale_lin, -0.0096f * scale_lin};
      append_watertight_ellipsoid(out_mesh, barth_c,
                                  V3{0.0028f * gland_age * scale_lin, 0.0f, 0.0f},
                                  V3{0.0f, 0.0034f * gland_age * scale_lin, 0.0f},
                                  V3{0.0f, 0.0f, 0.0026f * gland_age * scale_lin},
                                  10, 12, BoneMaterialKind::ReproductiveGlandularStroma, 224u, j_pelv);
      std::vector<V3> bd_p(8);
      std::vector<float> bd_r(8, 0.00046f * scale_lin);
      const V3 bd_end = vag_bot + V3{sgn * 0.0056f * scale_lin, 0.0030f * scale_lin, -0.0022f * scale_lin};
      for (int k = 0; k < 8; ++k) {
        const float t = static_cast<float>(k) / 7.0f;
        bd_p[static_cast<size_t>(k)] = lerp3(barth_c, bd_end, t);
      }
      append_watertight_round_tube(out_mesh, bd_p, bd_r, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);
    }
  }
}

#endif  // BS_EDITION_FULL

}  // namespace repro_detail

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
  // Build Uterocervix/Vagina and Bilateral Adnexa concurrently into deterministic slots, then merge!
  ProceduralBoneMesh m_ut{};
  ProceduralBoneMesh m_adx{};
  m_ut.material = out_mesh.material;
  m_adx.material = out_mesh.material;
  bs::parallel_for(0u, 2u, [&](size_t task_i) {
    if (task_i == 0u) {
      repro_detail::build_female_uterocervix_vagina_submm(
          m_ut, cervix_base, pf, scale_lin, cycle_day, age_u, sagittal_cutaway, j_pelv);
    } else {
      repro_detail::build_female_adnexa_submm(
          m_adx, cervix_base, pf, scale_lin, ovary_scale_lin, cycle_day, age_u, sagittal_cutaway, j_pelv);
    }
  });
  repro_detail::merge_bone_mesh(out_mesh, m_ut);
  repro_detail::merge_bone_mesh(out_mesh, m_adx);
#else
  (void)out_mesh; (void)cervix_base_in; (void)pf; (void)scale_lin; (void)ovary_scale_lin;
  (void)cycle_day; (void)age_u; (void)sagittal_cutaway; (void)j_pelv;
#endif
}

}  // namespace bs::anatomy
