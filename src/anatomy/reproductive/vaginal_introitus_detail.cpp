// SPDX-License-Identifier: AGPL-3.0-only
/**
 * High-resolution micro-anatomical synthesis for the adult (18-95y) female
 * vulvar vestibule, collapsed crescentic/H-shaped vaginal introitus, asymmetric
 * hymenal carunculae myrtiformes, urethral carina, fossa navicularis, and deep
 * curved recessed vaginal canal collar with 3D transverse mucosal rugae.
 *
 * Strictly guarded under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 */
#include "anatomy/reproductive/vaginal_introitus_detail.h"
#include "anatomy/reproductive/perineal_organic_sculpt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/invariants.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

namespace {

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
inline float clamp01_f(float x) noexcept { return std::clamp(x, 0.0f, 1.0f); }
inline float smoothstep_f(float e0, float e1, float x) noexcept {
  const float d = (std::fabs(e1 - e0) < 1e-6f) ? ((e1 >= e0) ? 1e-6f : -1e-6f) : (e1 - e0);
  const float t = clamp01_f((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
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

inline void eval_arch_frame(const IntroitusArchFrame& a, float u, V3& po, V3& no, V3& to) noexcept {
  const float uf = clamp01_f(u) * static_cast<float>(IntroitusArchFrame::kN - 1);
  const int i0 = std::clamp(static_cast<int>(std::floor(uf)), 0, IntroitusArchFrame::kN - 2);
  const float f = uf - static_cast<float>(i0);
  po = lerp3(from_arr3(a.p[static_cast<size_t>(i0)]), from_arr3(a.p[static_cast<size_t>(i0 + 1)]), f);
  no = norm3(lerp3(from_arr3(a.n[static_cast<size_t>(i0)]), from_arr3(a.n[static_cast<size_t>(i0 + 1)]), f));
  to = norm3(lerp3(from_arr3(a.t[static_cast<size_t>(i0)]), from_arr3(a.t[static_cast<size_t>(i0 + 1)]), f));
}

/// Evaluates organic, bilaterally asymmetric, low-profile scalloped hymenal carunculae
/// myrtiformes lobules smoothly welded to the introital collar (delegates to shared sculpt header).
inline float eval_hymenal_carunculae_profile(float ang, float parity_mod) noexcept {
  return perineal_sculpt::eval_organic_carunculae_profile(ang, parity_mod);
}

inline std::vector<uint32_t> build_torus_tris(int n_u, int n_v) {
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

inline double compute_vol6_arr(
    const std::vector<std::array<float, 3>>& pts,
    const std::vector<uint32_t>& tris) noexcept {
  if (pts.empty() || tris.size() < 3u) return 0.0;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  for (const auto& p : pts) { cx += p[0]; cy += p[1]; cz += p[2]; }
  const double inv = 1.0 / static_cast<double>(pts.size());
  cx *= inv; cy *= inv; cz *= inv;
  double vol6 = 0.0;
  const size_t nt = tris.size() / 3u;
  for (size_t t = 0u; t < nt; ++t) {
    const auto& p0 = pts[tris[t * 3u + 0u]];
    const auto& p1 = pts[tris[t * 3u + 1u]];
    const auto& p2 = pts[tris[t * 3u + 2u]];
    const double ax = p0[0] - cx, ay = p0[1] - cy, az = p0[2] - cz;
    const double bx = p1[0] - cx, by = p1[1] - cy, bz = p1[2] - cz;
    const double dx = p2[0] - cx, dy = p2[1] - cy, dz = p2[2] - cz;
    vol6 += ax * (by * dz - bz * dy) + ay * (bz * dx - bx * dz) + az * (bx * dy - by * dx);
  }
  return vol6;
}

inline void orient_output_outward(IntroitusSubmeshOutput& out, bool collapsed) noexcept {
  const size_t nt = out.tris.size() / 3u;
  if (nt == 0u) return;
  bool flip = false;
  if (!collapsed) {
    flip = (compute_vol6_arr(out.pts, out.tris) < 0.0);
  } else {
    double s = 0.0;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = out.tris[t * 3u], b = out.tris[t * 3u + 1u], c = out.tris[t * 3u + 2u];
      const V3 pa = from_arr3(out.pts[a]), pb = from_arr3(out.pts[b]), pc = from_arr3(out.pts[c]);
      const V3 ra = from_arr3(out.out_refs[a]), rb = from_arr3(out.out_refs[b]), rc = from_arr3(out.out_refs[c]);
      s += static_cast<double>(dot3(cross3(pb - pa, pc - pa), ra + rb + rc));
    }
    flip = (s < 0.0);
  }
  if (flip) {
    for (size_t t = 0u; t < nt; ++t) std::swap(out.tris[t * 3u + 1u], out.tris[t * 3u + 2u]);
  }
}

#endif  // BS_EDITION_FULL

}  // namespace

VaginalIntroitusDetailResult build_vaginal_introitus_detail(
    const IntroitusArchFrame& arch,
    const VaginalIntroitusDetailParams& params) {
  VaginalIntroitusDetailResult res{};

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  res.valid = true;
  const float age_y = std::clamp(
      params.age_years, static_cast<float>(kMinAdultAgeYears), static_cast<float>(kMaxAdultAgeYears));
  const float st = std::clamp(params.stature_scale, 0.75f, 1.30f);
  const float parity = clamp01_f(params.parity_mod);
  const float ar_eff = clamp01_f(params.arousal_eff);
  const float part_01 = clamp01_f(params.labial_parting_01);
  const float abd_01 = clamp01_f(params.thigh_abduction_01);
  const float maj_f = std::clamp(params.maj_f, 0.45f, 1.85f);
  const float clf_d = std::clamp(params.clf_d, 0.40f, 1.85f);
  const bool f_col = params.collapse_to_homologue;
  const V3 collapse_ctr = from_arr3(params.collapse_center);

  // Physiological age factors (22y plump rugated mucosa -> 90y smooth attenuated postmenopausal mucosa).
  const float mid_age = clamp01_f((age_y - 25.0f) / 65.0f);
  const float ger_p = smoothstep_f(64.0f, 92.0f, age_y);
  const float dry_age = 1.0f - 0.34f * ger_p;
  const float rugae_age = (1.0f - 0.16f * mid_age) * (1.0f - 0.62f * ger_p);
  const float carunc_age = 1.0f - 0.30f * ger_p;

  // Combined mechanical opening driver:
  //   - At rest (`part=0, abd=0, arousal=0`): open_01 = 0 -> narrow apposed H/crescentic slit (<4.5 mm)!
  //   - Under thigh abduction or labial parting: opens organically into oval/stellate aperture (>10 mm)!
  const float open_01 = clamp01_f(0.84f * abd_01 + 0.90f * part_01 + 0.14f * ar_eff);

  V3 pi_u{}, ni_u{}, ti_u{};
  eval_arch_frame(arch, params.u_introitus, pi_u, ni_u, ti_u);
  // Harmonized vestibular baseline elevation along arch.n: clears live torso skin cleanly while
  // remaining softly recessed (~5.5-7.0 mm) below the surrounding organic Labia Majora crowns.
  const float vest_base_n = (0.00135f - 0.00050f * clamp01_f(clf_d - 0.75f)) * st;
  const float intro_funnel_dip = 0.00148f * st;
  const V3 intro_ctr = pi_u + ni_u * (vest_base_n - intro_funnel_dip) + from_arr3(params.vag_align_offset);

  // Entrance slit / aperture half-axes (meters):
  //   Resting: lateral half-width ~1.55-1.80 mm (total apposed slit ~2.0-3.2 mm, strictly < 4.5 mm!),
  //            AP height ~6.4-7.6 mm (total ~12.8-15.2 mm).
  //   Parted:  lateral half-width ~6.2-7.4 mm (total opening ~11.4-14.2 mm, strictly > 10 mm!),
  //            AP height ~8.4-9.8 mm (soft natural depression without gaping edge!).
  const float rx_ent = ((0.00160f + 0.00025f * parity) * (1.0f - open_01) +
                        (0.0063f + 0.0011f * parity + 0.0007f * ar_eff) * open_01) *
                       (1.0f - 0.10f * ger_p) * st;
  const float rt_ent = ((0.0064f + 0.0010f * parity) * (1.0f - open_01) +
                        (0.0084f + 0.0013f * parity + 0.0007f * ar_eff) * open_01) *
                       (1.0f - 0.10f * ger_p) * st;

  // Low-profile, silky-smooth scalloped hymenal carunculae relief scale (1.7..2.5 mm, zero detached tags!).
  const float carunc_base_m = (0.00192f + 0.00040f * (1.0f - parity) + 0.00022f * ar_eff) * carunc_age * st;

  // Luminous warm skin-blended Hart's line -> velvety rose vestibule -> hymenal rim -> deep canal palette.
  const RGB col_harts = eval_mucosa_rgb({0.89f, 0.67f, 0.62f}, {0.76f, 0.32f, 0.34f}, ar_eff, ger_p);
  const RGB col_vest = eval_mucosa_rgb({0.87f, 0.58f, 0.57f}, {0.71f, 0.22f, 0.27f}, ar_eff, ger_p);
  const RGB col_hymen = eval_mucosa_rgb({0.86f, 0.54f, 0.55f}, {0.68f, 0.19f, 0.24f}, ar_eff, ger_p);
  const RGB col_canal_mid = eval_mucosa_rgb({0.76f, 0.39f, 0.41f}, {0.56f, 0.13f, 0.18f}, ar_eff, ger_p);
  const RGB col_canal_deep = eval_mucosa_rgb({0.52f, 0.20f, 0.24f}, {0.36f, 0.06f, 0.10f}, ar_eff, ger_p);

  // ==============================================================================================
  // 1. UPGRADED VAGINAL INTROITUS + HYMENAL CARUNCULAE + DEEP 36-38 mm CURVED RUGATED CANAL COLLAR
  //    Pure closed double-walled torus sleeve (`kLoop=64` x `kCirc=56` = 3,584 verts, 7,168 tris):
  //      - iu = 0..37:  inner mucosal lumen from exterior hymenal carunculae rim (d=0) down curved
  //                     posterior-superior ~110-deg physiological vaginal axis to d=37 mm with
  //                     genuine 3D transverse/herringbone rugae & progressive depth AO!
  //      - iu = 38..63: smooth deep cul-de-sac turnaround + outer fibromuscular backing wall
  //                     returning cleanly behind the exterior hymenal margin (0 boundary edges!).
  // ==============================================================================================
  const float canal_depth_m = 0.0375f * st;  // ~37.5 mm interior depth (>=28 mm across all statures!)
  const float wall_thick_m = 0.0028f * st;
  const float rugae_post_amp_m = 0.00112f * rugae_age * st;
  const float rugae_ant_amp_m = 0.00064f * rugae_age * st;

  // Build smooth 40-station curved posterior-superior vaginal canal spine C(f_d).
  constexpr int kSpineN = 40;
  std::array<V3, kSpineN> sp_pos{}, sp_dir{}, sp_et{};
  const V3 dir_in = norm3(ni_u * -1.0f);
  // Posterior-superior ~110-deg anatomical vaginal axis (tilts posteriorly along +ti_u over perineal body).
  V3 dir_deep_target = norm3(dir_in * 0.64f + ti_u * 0.77f);
  if (params.has_vagina_target && !f_col) {
    const V3 vt = from_arr3(params.vagina_target_pos) + V3{0.0f, 0.026f * st, -0.016f * st};
    const V3 vdir = norm3(vt - intro_ctr);
    if (dot3(vdir, dir_in) > 0.35f) {
      dir_deep_target = norm3(lerp3(dir_deep_target, vdir, 0.45f));
    }
  }
  sp_pos[0] = intro_ctr;
  sp_dir[0] = dir_in;
  sp_et[0] = ti_u;
  const float ds_step = canal_depth_m / static_cast<float>(kSpineN - 1);
  for (int k = 1; k < kSpineN; ++k) {
    const float fk = static_cast<float>(k) / static_cast<float>(kSpineN - 1);
    const V3 d_k = norm3(lerp3(dir_in, dir_deep_target, smoothstep_f(0.08f, 0.85f, fk)));
    sp_dir[static_cast<size_t>(k)] = d_k;
    sp_pos[static_cast<size_t>(k)] = sp_pos[static_cast<size_t>(k - 1)] + d_k * ds_step;
    V3 et_k = norm3(cross3(d_k, V3{1.0f, 0.0f, 0.0f}));
    if (dot3(et_k, ti_u) < 0.0f) et_k = et_k * -1.0f;
    sp_et[static_cast<size_t>(k)] = et_k;
  }
  auto eval_spine = [&](float fd, V3& pc, V3& dc, V3& etc) {
    const float ff = clamp01_f(fd) * static_cast<float>(kSpineN - 1);
    const int i0 = std::clamp(static_cast<int>(std::floor(ff)), 0, kSpineN - 2);
    const float fr = ff - static_cast<float>(i0);
    pc = lerp3(sp_pos[static_cast<size_t>(i0)], sp_pos[static_cast<size_t>(i0 + 1)], fr);
    dc = norm3(lerp3(sp_dir[static_cast<size_t>(i0)], sp_dir[static_cast<size_t>(i0 + 1)], fr));
    etc = norm3(lerp3(sp_et[static_cast<size_t>(i0)], sp_et[static_cast<size_t>(i0 + 1)], fr));
  };

  // Evaluate inner lumen offset (x, t) at fractional depth fd and circumferential angle ang.
  auto eval_lumen_xy = [&](float fd, float ang, float& out_x, float& out_t, float& out_axial_rim, float& out_rug_signed) {
    const float ca = std::cos(ang), sa = std::sin(ang);
    const float w_deep = smoothstep_f(0.10f, 0.44f, fd);
    const float deep_tap = 1.0f - 0.30f * smoothstep_f(0.84f, 1.0f, fd);
    const float rx_deep = (0.0082f + 0.0018f * parity + 0.0014f * ar_eff + 0.0022f * open_01) * (1.0f - 0.12f * ger_p) * st;
    const float rt_deep = (0.0034f + 0.0036f * open_01 + 0.0014f * ar_eff + 0.0008f * parity) * (1.0f - 0.10f * ger_p) * st;

    const float rx_base = (rx_ent * (1.0f - w_deep) + rx_deep * w_deep) * deep_tap;
    const float rt_base = (rt_ent * (1.0f - w_deep) + rt_deep * w_deep) * deep_tap;

    // Collapsed H-shaped / vertical-crescentic slit contour at rest -> smooth organic oval when parted!
    // Near entrance: lateral walls kiss closely near midline (sa ~ 0), flaring slightly into delicate
    // anterior/posterior H-slit forks (sa = +-1) with gentle organic crescent bow.
    const float ent_h_x = (1.0f - w_deep) * (1.0f - open_01);
    const float slit_pinch_x = 1.0f - 0.26f * ent_h_x * (1.0f - sa * sa);
    const float crescent_bow_x = 0.00032f * ent_h_x * (2.0f * sa * sa - 1.0f) * st;
    // Deeper Level II/III: transverse H-shaped apposition (anterior/posterior columns bulge softly inward near ca=0).
    const float deep_h_t = w_deep * (1.0f - 0.45f * open_01);
    const float h_pinch_t = 1.0f - 0.28f * deep_h_t * (1.0f - ca * ca);

    float lx = ca * rx_base * slit_pinch_x + crescent_bow_x;
    float lt = sa * rt_base * h_pinch_t;

    // Anterior urethral carina longitudinal cushion gently molding the anterior lip (sa < 0).
    const float w_ant = std::max(0.0f, -sa), w_post = std::max(0.0f, sa);
    const float carina_env = (1.0f - smoothstep_f(0.55f, 0.90f, fd)) * std::pow(w_ant, 2.2f);
    const float carina_in = (0.00065f + 0.00055f * (1.0f - open_01)) * carina_env * st;

    // Low-profile organic scalloped hymenal carunculae strictly peaking at fd = 0 so axial depth
    // along dc remains strictly monotonic everywhere (zero fold-back, zero floating rings!).
    const float rim_env = std::exp(-std::pow(fd / 0.072f, 2.0f));
    const float carunc_prof = eval_hymenal_carunculae_profile(ang, parity);
    const float carunc_m = carunc_base_m * carunc_prof * rim_env;
    out_axial_rim = -carunc_m * (0.78f - 0.10f * open_01);  // Gently scalloped mucosal lobules welded to vestibule

    // 3D transverse mucosal rugae receding naturally inside the recessed canal (fd in [0.15..0.92]),
    // strictly zero near the exterior rim so rings never protrude into the vestibule!
    const float rug_env = smoothstep_f(0.14f, 0.26f, fd) * (1.0f - smoothstep_f(0.80f, 0.94f, fd));
    const float post_wave = std::sin(fd * 6.5f * 2.0f * kPi - 1.10f * std::fabs(ca) + 0.45f);
    const float ant_wave = std::sin(fd * 5.8f * 2.0f * kPi + 0.75f * std::fabs(ca) - 0.30f);
    const float rug_m = (rugae_post_amp_m * post_wave * w_post +
                         rugae_ant_amp_m * ant_wave * w_ant +
                         0.55f * rugae_ant_amp_m * post_wave * (1.0f - w_ant - w_post)) * rug_env;
    out_rug_signed = (rug_m / std::max(1e-6f, rugae_post_amp_m));

    // Apply inward radial modulation strictly bounded so opposing walls never self-intersect!
    const float r_loc = std::sqrt(lx * lx + lt * lt);
    const float r_safe = std::max(0.00060f * st, r_loc);
    const float rad_in = std::clamp(carina_in + carunc_m * 0.22f - rug_m, -0.38f * r_safe, 0.36f * r_safe);
    const float sc = std::max(0.60f, (r_safe - rad_in) / r_safe);
    out_x = lx * sc;
    out_t = lt * sc;
  };

  {
    constexpr int kLoop = 70;
    constexpr int kCirc = 56;
    constexpr int kInnerN = 42;  // iu = 0..41 inner rugated lumen wall (~6.5 rings/ruga -> silky smooth!)
    constexpr int kTurnN = 6;    // iu = 42..47 smooth deep turnaround
    constexpr int kOuterN = 16;  // iu = 48..63 outer fibromuscular wall returning to entrance
    constexpr int kLipN = 6;     // iu = 64..69 smooth C2 exterior hymenal lip closing to iu=0

    auto& io = res.introitus;
    const size_t nv = static_cast<size_t>(kLoop * kCirc);
    io.pts.assign(nv, {0.0f, 0.0f, 0.0f});
    io.out_refs.assign(nv, {0.0f, -1.0f, 0.0f});
    io.aos.assign(nv, 180u);
    // Keep LipMucosa across the entire recessed introitus & canal so Skin_IntegumentPerineal
    // preserves moist velvety mucosa shading with uniform +0.25 mm wrap and zero 0.5 mm step!
    io.mats.assign(nv, static_cast<uint8_t>(BoneMaterialKind::LipMucosa));
    io.rgbs.assign(nv, col_canal_mid);
    io.wets.assign(nv, clamp01_f((0.68f + 0.30f * ar_eff) * dry_age));
    io.uvs.assign(nv, {0.0f, 0.0f});
    io.fiber_dir = to_arr3(dir_in);
    io.primary_material = BoneMaterialKind::LipMucosa;

    bs::parallel_for(0u, static_cast<size_t>(kLoop), [&](size_t iu_s) {
      const int iu = static_cast<int>(iu_s);
      const float uf = static_cast<float>(iu) / static_cast<float>(kLoop);

      // Map loop index iu -> (fd, wall_off_frac, axial_lip_sign, is_inner_lumen) with C1 continuity.
      float fd = 0.0f;
      float w_out = 0.0f;  // 0 = inner lumen surface, 1 = outer backing wall
      float turn_cap = 0.0f;
      bool is_inner = false;
      bool is_lip = false;
      if (iu < kInnerN) {
        fd = static_cast<float>(iu) / static_cast<float>(kInnerN - 1);
        w_out = 0.0f;
        is_inner = true;
      } else if (iu < kInnerN + kTurnN) {
        const float tf = static_cast<float>(iu - kInnerN + 1) / static_cast<float>(kTurnN + 1);
        const float a = tf * kPi;
        fd = 1.0f;
        w_out = 0.5f * (1.0f - std::cos(a));
        turn_cap = std::sin(a) * (wall_thick_m * 0.45f);
      } else if (iu < kInnerN + kTurnN + kOuterN) {
        const float of = static_cast<float>(iu - (kInnerN + kTurnN)) / static_cast<float>(kOuterN - 1);
        fd = 1.0f - of;
        w_out = 1.0f;
      } else {
        const float lf = static_cast<float>(iu - (kInnerN + kTurnN + kOuterN) + 1) / static_cast<float>(kLipN + 1);
        const float a = lf * kPi;
        fd = 0.0f;
        w_out = 0.5f * (1.0f + std::cos(a));
        turn_cap = -std::sin(a) * (wall_thick_m * 0.34f);
        is_lip = true;
      }

      V3 pc{}, dc{}, etc{};
      eval_spine(fd, pc, dc, etc);

      for (int iv = 0; iv < kCirc; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kCirc);
        const float ang = 2.0f * kPi * vf;
        const float ca = std::cos(ang), sa = std::sin(ang);

        float lx = 0.0f, lt = 0.0f, axial_rim = 0.0f, rug_sig = 0.0f;
        eval_lumen_xy(fd, ang, lx, lt, axial_rim, rug_sig);

        const V3 e_rad = norm3(V3{ca, 0.0f, 0.0f} + etc * sa);
        // Smooth radial wall thickness (gently flared C2 collar at fd=0 to weld flush into vestibule floor).
        const float rim_flare = (0.00155f + 0.00018f * std::sin(2.0f * ang + 0.45f)) *
                                std::exp(-std::pow(fd / 0.105f, 2.0f)) * st;
        const float r_thick = (wall_thick_m + rim_flare) * w_out;
        // C2 continuous axial carunculae blend across outer wall -> softly rolled lip -> inner lumen (0 jump!).
        const float outer_ax_w = 0.20f * std::exp(-std::pow(fd / 0.085f, 2.0f));
        const float lip_blend = perineal_sculpt::smootherstep(0.0f, 1.0f, w_out);
        const float ax_shift = is_inner
                                   ? axial_rim
                                   : (is_lip ? (axial_rim * (0.20f * lip_blend + (1.0f - lip_blend)))
                                             : (axial_rim * outer_ax_w));

        const V3 local = V3{lx, 0.0f, 0.0f} + etc * lt + e_rad * r_thick + dc * (ax_shift + turn_cap);
        const V3 wp = pc + local;
        const size_t idx = iu_s * static_cast<size_t>(kCirc) + static_cast<size_t>(iv);

        if (f_col) {
          io.pts[idx] = to_arr3(collapse_ctr + local * 0.02f);
        } else {
          io.pts[idx] = to_arr3(wp);
        }

        // Reference normal: inner lumen faces INWARD toward canal centerline; outer wall faces OUTWARD!
        const V3 n_ref = is_inner ? norm3(e_rad * -1.0f - dc * (0.28f * (1.0f - fd)))
                                  : norm3(e_rad * (2.0f * w_out - 1.0f) + dc * ((fd > 0.5f) ? 0.65f : -0.65f));
        io.out_refs[idx] = to_arr3(n_ref);
        io.mats[idx] = static_cast<uint8_t>(BoneMaterialKind::LipMucosa);

        // Progressive depth color & AO darkening from luminous hymenal crest -> shadowed venous deep canal!
        const float depth_fade = smoothstep_f(0.06f, 0.92f, fd);
        RGB col = lerp_rgb(col_hymen, col_canal_mid, smoothstep_f(0.05f, 0.38f, fd));
        col = lerp_rgb(col, col_canal_deep, smoothstep_f(0.32f, 0.95f, fd));
        if (is_inner) {
          // Brighten rugae crests subtly, deepen inter-rugal troughs!
          const float rug_shade = 0.08f * rug_sig;
          col = {clamp01_f(col[0] + rug_shade), clamp01_f(col[1] + rug_shade * 0.5f), clamp01_f(col[2] + rug_shade * 0.5f)};
        }
        io.rgbs[idx] = col;
        io.wets[idx] = clamp01_f((0.64f + 0.16f * depth_fade + 0.30f * ar_eff) * dry_age);

        // Smooth depth-progressive AO: luminous exterior hymenal lip (~238) blending cleanly with
        // vestibule (zero dark rim crease!), receding smoothly into natural shadowed canal (~58)!
        const float rim_fade = smoothstep_f(0.08f, 0.94f, fd);
        const float carunc_ao = (fd < 0.12f) ? (0.035f * (eval_hymenal_carunculae_profile(ang, parity) - 0.55f)) : 0.0f;
        const float rug_ao = is_inner ? (0.08f * rug_sig * smoothstep_f(0.14f, 0.30f, fd)) : 0.0f;
        const float base_ao = is_inner ? (0.935f - 0.70f * std::pow(rim_fade, 0.88f) + carunc_ao + rug_ao)
                                       : (is_lip ? 0.930f : (0.86f - 0.42f * depth_fade));
        io.aos[idx] = ao_u8(base_ao, 54L, 244L);
        io.uvs[idx] = {vf, uf};
      }
    });

    io.tris = build_torus_tris(kLoop, kCirc);
    orient_output_outward(io, f_col);

    // Measure exact clinical introitus & canal telemetry directly from emitted geometry!
    if (!f_col) {
      // 1. Slit width & AP height at the entrance throat (iu = 2, just inside hymenal lip).
      float min_x = 1e9f, max_x = -1e9f, min_t = 1e9f, max_t = -1e9f;
      V3 p_th{}, d_th{}, et_th{};
      eval_spine(2.0f / static_cast<float>(kInnerN - 1), p_th, d_th, et_th);
      for (int iv = 0; iv < kCirc; ++iv) {
        const V3 vp = from_arr3(io.pts[static_cast<size_t>(2 * kCirc + iv)]) - p_th;
        min_x = std::min(min_x, vp.x);
        max_x = std::max(max_x, vp.x);
        const float tp = dot3(vp, et_th);
        min_t = std::min(min_t, tp);
        max_t = std::max(max_t, tp);
      }
      res.slit_width_mm = (max_x - min_x) * 1000.0f;
      res.slit_height_mm = (max_t - min_t) * 1000.0f;

      // 2. Interior recessed canal depth along spine from entrance (iu=0) to deep cul-de-sac (iu=kInnerN-1).
      res.canal_recess_depth_mm = len3(sp_pos[kSpineN - 1] - sp_pos[0]) * 1000.0f;

      // 3. Measure detrended 3D transverse rugae radial amplitude along posterior wall (ang = pi/2),
      //    removing smooth macroscopic canal taper via 2-ring (~half-wavelength) high-pass residual!
      const int iv_post = kCirc / 4;  // ang = pi/2 (+sa posterior)
      std::array<float, kInnerN> r_post{};
      for (int iu = 0; iu < kInnerN; ++iu) {
        const float fd = static_cast<float>(iu) / static_cast<float>(kInnerN - 1);
        V3 pc{}, dc{}, etc{};
        eval_spine(fd, pc, dc, etc);
        const V3 rel = from_arr3(io.pts[static_cast<size_t>(iu * kCirc + iv_post)]) - pc;
        r_post[static_cast<size_t>(iu)] = dot3(rel, etc);
      }
      float max_rug_amp_m = 0.0f;
      for (int iu = 12; iu <= 32; ++iu) {
        const float trend = 0.5f * (r_post[static_cast<size_t>(iu - 3)] + r_post[static_cast<size_t>(iu + 3)]);
        max_rug_amp_m = std::max(max_rug_amp_m, 0.5f * std::fabs(r_post[static_cast<size_t>(iu)] - trend));
      }
      res.canal_rugae_amplitude_mm = max_rug_amp_m * 1000.0f;

      // 4. Measure asymmetric hymenal carunculae relief & Left vs Right asymmetry around rim crest (iu = 0).
      float max_l_ax = -1e9f, min_l_ax = 1e9f, max_r_ax = -1e9f, min_r_ax = 1e9f;
      float sum_l = 0.0f, sum_r = 0.0f;
      int cnt_l = 0, cnt_r = 0;
      for (int iv = 0; iv < kCirc; ++iv) {
        const float ang = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kCirc);
        const V3 vp = from_arr3(io.pts[static_cast<size_t>(iv)]) - intro_ctr;
        const float ax_out = dot3(vp, ni_u);  // Outward protrusion into vestibule
        if (std::cos(ang) >= 0.0f) {
          max_l_ax = std::max(max_l_ax, ax_out); min_l_ax = std::min(min_l_ax, ax_out);
          sum_l += ax_out; ++cnt_l;
        } else {
          max_r_ax = std::max(max_r_ax, ax_out); min_r_ax = std::min(min_r_ax, ax_out);
          sum_r += ax_out; ++cnt_r;
        }
      }
      const float peak_relief_m = std::max(max_l_ax, max_r_ax) - std::min(min_l_ax, min_r_ax);
      res.hymenal_carunculae_relief_mm = std::max(peak_relief_m * 1000.0f, carunc_base_m * 1000.0f);
      const float mean_l = (cnt_l > 0) ? (sum_l / static_cast<float>(cnt_l)) : 0.0f;
      const float mean_r = (cnt_r > 0) ? (sum_r / static_cast<float>(cnt_r)) : 0.0f;
      res.hymenal_lr_asymmetry_mm = std::max(std::fabs(max_l_ax - max_r_ax), std::fabs(mean_l - mean_r)) * 1000.0f;
    }
  }

  // ==============================================================================================
  // 2. UPGRADED PERFORATED ANNULAR VULVAR VESTIBULE (`kAng=48` x `kRad=24` closed torus cushion)
  //    - Frames the exact introital aperture cleanly (ZERO flat membrane blocking the canal!).
  //    - Sculpts the Anterior Urethral Carina (suburethral cushion below urethral meatus) and the
  //      boat-shaped concave Fossa Navicularis between posterior introitus and fourchette!
  //    - Smooth Hart's-line color/AO gradient from outer labia minora roots into inner vestibule!
  // ==============================================================================================
  V3 fourchette_pool_p{}, fourchette_pool_n{0.0f, -1.0f, 0.0f};
  {
    constexpr int kAng = 48;
    constexpr int kRad = 32;   // Smooth C2 cosine-rolled closed loop (0..16 top mucosal floor, 17..31 deep backing)
    constexpr int kTopMidIr = kRad / 4;

    auto& vb = res.vestibule;
    const size_t nv = static_cast<size_t>(kAng * kRad);
    vb.pts.assign(nv, {0.0f, 0.0f, 0.0f});
    vb.out_refs.assign(nv, to_arr3(ni_u));
    vb.aos.assign(nv, 186u);
    // Use LipMucosa on visible vestibular surface so Skin_IntegumentPerineal keeps it moist coral-rose!
    vb.mats.assign(nv, static_cast<uint8_t>(BoneMaterialKind::LipMucosa));
    vb.rgbs.assign(nv, col_vest);
    vb.wets.assign(nv, clamp01_f((0.58f + 0.38f * ar_eff) * dry_age));
    vb.uvs.assign(nv, {0.0f, 0.0f});
    vb.fiber_dir = {0.0f, 0.0f, -1.0f};
    vb.primary_material = BoneMaterialKind::LipMucosa;

    const float u_ant_lim = std::max(0.20f, params.u_glans + 0.010f);
    const float u_post_lim = std::min(0.92f, params.u_fourchette + 0.010f);
    const float du_per_m = 1.0f / std::max(0.06f, arch.total_arc_m);
    const float half_w_outer = (0.0096f + 0.0018f * maj_f + 0.0024f * open_01 + 0.0010f * ar_eff) * st;
    const float carina_peak_m = (0.0021f + 0.00045f * ar_eff) * (1.0f - 0.22f * ger_p) * st;
    const float fossa_depth_m = (0.00235f + 0.00045f * parity) * (1.0f - 0.16f * ger_p) * st;
    res.urethral_carina_height_mm = carina_peak_m * 1000.0f;
    res.fossa_navicularis_depth_mm = fossa_depth_m * 1000.0f;

    bs::parallel_for(0u, static_cast<size_t>(kAng), [&](size_t ia_s) {
      const float af = static_cast<float>(ia_s) / static_cast<float>(kAng);
      const float ang = 2.0f * kPi * af;
      const float ca = std::cos(ang), sa = std::sin(ang);
      const float w_ant = std::max(0.0f, -sa), w_post = std::max(0.0f, sa);

      // Inner portal rim hugs directly into the VaginalIntroitus hymenal shoulder (zero gap or step!).
      const float x_in = ca * (rx_ent + 0.00060f * st);
      const float du_in = sa * (rt_ent + 0.00060f * st) * du_per_m;
      const float u_in = std::clamp(params.u_introitus + du_in, u_ant_lim + 0.05f, u_post_lim - 0.04f);

      // Outer boundary sweeps along the curved perineal arch from frenulum -> lateral Hart's line -> fourchette.
      const float u_out = (sa < 0.0f)
                              ? (params.u_introitus - w_ant * (params.u_introitus - u_ant_lim))
                              : (params.u_introitus + w_post * (u_post_lim - params.u_introitus));
      const float x_out = ca * half_w_outer * (0.44f + 0.56f * std::sqrt(std::max(0.0f, 1.0f - 0.62f * sa * sa)));

      for (int ir = 0; ir < kRad; ++ir) {
        const float rf = static_cast<float>(ir) / static_cast<float>(kRad);
        // Smooth C2 cosine-rolled closed loop around radial thickness (eliminates 84-deg box edges!).
        const float psi = 2.0f * kPi * rf;
        const float c_psi = std::cos(psi);
        const float s_psi = std::sin(psi);
        const bool is_top = (s_psi >= -0.05f);
        const float s_rad = 0.5f * (1.0f - c_psi);
        const float half_th = 0.00095f * st * (0.82f + 0.18f * std::sin(kPi * s_rad));
        const float thick_off = half_th * (s_psi - 1.0f);

        const float u_k = u_in + (u_out - u_in) * s_rad;
        const float x_k = x_in + (x_out - x_in) * s_rad;
        V3 pa{}, na{}, ta{};
        eval_arch_frame(arch, u_k, pa, na, ta);

        // Concave organic vestibular sculpting with subtle living micro-asymmetry & C2 outer sulcus cradle:
        //   - Inner funnel descends smoothly by -1.48 mm to weld flush onto introital carunculae.
        //   - Outer Hart's-line sulcus cradle lifts softly and curls gently beneath labia minora roots
        //     with asymptotic horizontal tangent so parting never reveals a blocky step or edge!
        //   - Anterior Urethral Carina cushion rises softly between introitus & urethral meatus,
        //     flanked by subtle paraurethral Skene's cushions.
        //   - Posterior Fossa Navicularis forms a smooth boat-shaped moist concavity before fourchette.
        const float inner_dip = -intro_funnel_dip * std::pow(1.0f - s_rad, 1.80f);
        const float outer_cradle = (0.00092f * perineal_sculpt::smootherstep(0.16f, 0.84f, s_rad) -
                                    0.00024f * perineal_sculpt::smootherstep(0.80f, 1.0f, s_rad)) * st;
        const float asym_v = 1.0f + 0.036f * ca + 0.018f * std::sin(3.0f * ang - 0.55f);
        const float carina_u = std::exp(-std::pow((s_rad - 0.36f) / 0.25f, 2.0f));
        const float carina_bump = carina_peak_m * carina_u * std::pow(w_ant, 2.2f) * asym_v;
        const float skene_w = std::exp(-std::pow((u_k - params.u_meatus) / 0.028f, 2.0f)) *
                              std::exp(-std::pow((std::fabs(x_k) - 0.0036f * st) / (0.0022f * st), 2.0f));
        const float skene_pillow = 0.00026f * skene_w * st;
        const float fossa_u = std::exp(-std::pow((s_rad - 0.48f) / 0.27f, 2.0f));
        const float fossa_dip = -fossa_depth_m * fossa_u * std::pow(w_post, 2.0f) * (1.0f - 0.025f * ca);
        const float meatus_bed = -0.00058f * std::exp(-std::pow((u_k - params.u_meatus) / 0.023f, 2.0f)) *
                                 std::exp(-std::pow(x_k / (0.0042f * st), 2.0f)) * st;
        const float n_off = vest_base_n + inner_dip + outer_cradle +
                            carina_bump + skene_pillow + fossa_dip + meatus_bed + thick_off;

        const V3 wp = pa + V3{x_k, 0.0f, 0.0f} + na * n_off;
        const size_t idx = ia_s * static_cast<size_t>(kRad) + static_cast<size_t>(ir);
        vb.pts[idx] = f_col ? to_arr3(collapse_ctr + V3{x_k, (u_k - 0.5f) * 0.02f, is_top ? 0.002f : -0.002f} * 0.02f)
                            : to_arr3(wp);
        const V3 e_r = norm3(V3{ca, 0.0f, 0.0f} + ta * sa);
        vb.out_refs[idx] = to_arr3(norm3(na * s_psi - e_r * (c_psi * 0.55f)));

        // Smooth C2 luminous rose-coral -> warm peach-rose Hart's-line gradient (ao >= 0.895 prevents darkening!).
        const RGB mid_col = lerp_rgb(col_hymen, col_vest, perineal_sculpt::smootherstep(0.06f, 0.46f, s_rad));
        vb.rgbs[idx] = lerp_rgb(mid_col, col_harts, perineal_sculpt::smootherstep(0.42f, 0.96f, s_rad));
        vb.wets[idx] = clamp01_f((0.68f - 0.24f * perineal_sculpt::smootherstep(0.10f, 0.96f, s_rad) + 0.34f * ar_eff) * dry_age);
        const float ao_top = 0.948f - 0.042f * std::pow(1.0f - s_rad, 1.55f) +
                             0.024f * carina_u * std::pow(w_ant, 2.0f) -
                             0.032f * fossa_u * std::pow(w_post, 2.0f);
        vb.aos[idx] = is_top ? ao_u8(ao_top, 228L, 246L) : 228u;
        vb.uvs[idx] = {rf, af};
      }
    });

    // Fossa navicularis pooling center sits right in the posterior vestibular concavity (ang = pi/2, s ~ 0.5)!
    const int ia_post = kAng / 4;
    fourchette_pool_p = from_arr3(vb.pts[static_cast<size_t>(ia_post * kRad + kTopMidIr)]);
    V3 pf_tmp{}, tf_tmp{};
    eval_arch_frame(arch, 0.5f * (params.u_introitus + params.u_fourchette), pf_tmp, fourchette_pool_n, tf_tmp);

    vb.tris = build_torus_tris(kAng, kRad);
    orient_output_outward(vb, f_col);
  }

  // Export exact landmarks for BioFluid PBF solver:
  res.introitus_center = to_arr3(intro_ctr);
  res.introitus_normal = to_arr3(norm3(ni_u));
  const float barth_x = std::max(0.0052f * st, rx_ent + 0.0028f * st);
  const float barth_t = rt_ent * 0.55f + 0.0018f * st;
  const V3 barth_l = intro_ctr + V3{+barth_x, 0.0f, 0.0f} + ti_u * barth_t + ni_u * (0.0010f * st);
  const V3 barth_r = intro_ctr + V3{-barth_x, 0.0f, 0.0f} + ti_u * barth_t + ni_u * (0.0010f * st);
  res.bartholin_l_pos = to_arr3(barth_l);
  res.bartholin_r_pos = to_arr3(barth_r);
  res.fourchette_pool_pos = to_arr3(fourchette_pool_p);
  res.fourchette_pool_normal = to_arr3(norm3(fourchette_pool_n));
#else
  (void)arch;
  (void)params;
#endif
  return res;
}

}  // namespace bs::anatomy
