// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Macro organic 3D sculpting math for adult (18-95y) female external perineal
 * anatomy and vulvar vestibule/introitus transitions (`bs_anatomy`).
 *
 * Strictly guarded under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 * Under `CENSORED` builds (`BS_EDITION_FULL == 0`), compiles cleanly as an empty
 * guarded header with zero symbols and zero warnings.
 */
#pragma once

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bs::anatomy::perineal_sculpt {

/// Lightweight 3D pelvic SAT sampler used to blend LabiaMajora/PerinealBody skirts flush
/// into live torso/thigh subcutaneous tissue and keep the vestibule clear of torso skin.
struct PelvicSatSampler {
  struct Pt { float x = 0.0f, y = 0.0f, z = 0.0f; };
  std::vector<Pt> pelvic;
  std::vector<Pt> midline_torso;

  void build(const float* sat_xyz, size_t n_sat, const uint8_t* sat_pr,
             float y_lo, float y_hi, float z_lo, float z_hi, float st_scale) {
    pelvic.clear();
    midline_torso.clear();
    if (!sat_xyz || n_sat == 0u) return;
    pelvic.reserve(768u);
    midline_torso.reserve(192u);
    const float x_lim = 0.068f * st_scale;
    const float x_mid = 0.014f * st_scale;
    for (size_t i = 0u; i < n_sat; ++i) {
      const float px = sat_xyz[i * 3u], py = sat_xyz[i * 3u + 1u], pz = sat_xyz[i * 3u + 2u];
      if (std::fabs(px) <= x_lim && py >= y_lo && py <= y_hi && pz >= z_lo && pz <= z_hi) {
        pelvic.push_back({px, py, pz});
        if ((sat_pr == nullptr || sat_pr[i] == 0u) && std::fabs(px) <= x_mid) {
          midline_torso.push_back({px, py, pz});
        }
      }
    }
  }

  bool has_pelvic() const noexcept { return pelvic.size() >= 12u; }
  bool has_midline() const noexcept { return midline_torso.size() >= 6u; }

  static bool sample_cloud(const std::vector<Pt>& cloud,
                           float qx, float qy, float qz,
                           float nx, float ny, float nz,
                           float sig, float st_scale, float& out_dn) noexcept {
    if (cloud.size() < 4u) return false;
    const float inv2s2 = 0.5f / (sig * sig);
    const float r2_lim = 9.0f * sig * sig;
    const float r2_near = 1.8f * sig * sig;
    const float dn_lim = 0.042f * st_scale;
    double sw = 0.0, ss = 0.0;
    float min_dn = 1e9f;
    for (const Pt& p : cloud) {
      const float dx = p.x - qx, dy = p.y - qy, dz = p.z - qz;
      const float dn = dx * nx + dy * ny + dz * nz;
      if (std::fabs(dn) > dn_lim) continue;
      const float px = dx - nx * dn, py = dy - ny * dn, pz = dz - nz * dn;
      const float r2 = px * px + py * py + pz * pz;
      if (r2 > r2_lim) continue;
      const double w = std::exp(-static_cast<double>(r2 * inv2s2));
      sw += w;
      ss += w * static_cast<double>(dn);
      if (r2 < r2_near) min_dn = std::min(min_dn, dn);
    }
    if (sw < 1e-4) return false;
    const float avg_dn = static_cast<float>(ss / sw);
    out_dn = (min_dn < 1e8f) ? (0.48f * min_dn + 0.52f * avg_dn) : avg_dn;
    return std::isfinite(out_dn);
  }
};

/// Local 2D weighted-least-squares anterior pubic torso SAT surface fitter for seamless MonsPubis feathering.
struct PubicSatSurfaceFitter {
  struct Pt { float x = 0.0f, y = 0.0f, z = 0.0f; };
  std::vector<Pt> pts;

  void build(const float* sat_xyz, size_t n_sat, const uint8_t* sat_pr,
             float y_lo, float y_hi, float st_scale) {
    pts.clear();
    if (!sat_xyz || n_sat == 0u) return;
    pts.reserve(512u);
    const float x_lim = 0.095f * st_scale;
    const float z_min = 0.008f * st_scale;
    for (size_t i = 0u; i < n_sat; ++i) {
      if (sat_pr != nullptr && sat_pr[i] != 0u) continue;
      const float px = sat_xyz[i * 3u], py = sat_xyz[i * 3u + 1u], pz = sat_xyz[i * 3u + 2u];
      if (std::fabs(px) <= x_lim && py >= y_lo && py <= y_hi && pz > z_min) {
        pts.push_back({px, py, pz});
      }
    }
  }

  bool ready() const noexcept { return pts.size() >= 6u; }

  float sample(float xq, float yq, float z_fb, float st_scale,
               float& out_nx, float& out_ny, float& out_nz) const noexcept {
    const float dlen = std::sqrt(xq * xq * 10.24f + 0.0064f + 1.0f);
    out_nx = (xq * 3.2f) / dlen;
    out_ny = 0.08f / dlen;
    out_nz = 1.0f / dlen;
    if (!ready()) return z_fb;
    for (int pass = 0; pass < 2; ++pass) {
      const float sig = ((pass == 0) ? 0.011f : 0.026f) * st_scale;
      const float inv2s2 = 0.5f / (sig * sig);
      double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, syy = 0.0, sz = 0.0, sxz = 0.0, syz = 0.0;
      float z_min_loc = 1e9f;
      for (const Pt& p : pts) {
        const float dx = p.x - xq, dy = p.y - yq, r2 = dx * dx + dy * dy;
        if (r2 > 9.0f * sig * sig) continue;
        const double w = std::exp(-static_cast<double>(r2 * inv2s2));
        sw += w; sx += w * dx; sy += w * dy;
        sxx += w * dx * dx; sxy += w * dx * dy; syy += w * dy * dy;
        sz += w * p.z; sxz += w * dx * p.z; syz += w * dy * p.z;
        if (r2 <= 1.6f * sig * sig) z_min_loc = std::min(z_min_loc, p.z);
      }
      if (sw < 1e-4) continue;
      const float z_avg = static_cast<float>(sz / sw);
      const float z_cap = (z_min_loc < 1e8f) ? (0.45f * z_min_loc + 0.55f * z_avg) : z_avg;
      const double reg = 1.0e-6 * sw;
      const double a00 = sw, a01 = sx, a02 = sy;
      const double a11 = sxx + reg, a12 = sxy, a22 = syy + reg;
      const double d00 = a11 * a22 - a12 * a12;
      const double d01 = -(a01 * a22 - a12 * a02);
      const double d02 = a01 * a12 - a11 * a02;
      const double det = a00 * d00 + a01 * d01 + a02 * d02;
      if (std::fabs(det) > 1e-18) {
        const double inv_det = 1.0 / det;
        const double d11 = a00 * a22 - a02 * a02;
        const double d12 = -(a00 * a12 - a01 * a02);
        const double d22 = a00 * a11 - a01 * a01;
        const float c0 = static_cast<float>((d00 * sz + d01 * sxz + d02 * syz) * inv_det);
        const float gx = std::clamp(static_cast<float>((d01 * sz + d11 * sxz + d12 * syz) * inv_det), -1.1f, 1.1f);
        const float gy = std::clamp(static_cast<float>((d02 * sz + d12 * sxz + d22 * syz) * inv_det), -1.1f, 1.1f);
        if (std::isfinite(c0)) {
          const float nl = std::sqrt(gx * gx + gy * gy + 1.0f);
          out_nx = -gx / nl; out_ny = -gy / nl; out_nz = 1.0f / nl;
          return std::min(c0, z_cap);
        }
      }
      return z_cap;
    }
    return z_fb;
  }
};

inline constexpr float kPi = 3.14159265358979323846f;

inline float clamp01(float x) noexcept { return std::clamp(x, 0.0f, 1.0f); }

inline float smoothstep(float e0, float e1, float x) noexcept {
  const float d = (std::fabs(e1 - e0) < 1e-6f) ? ((e1 >= e0) ? 1e-6f : -1e-6f) : (e1 - e0);
  const float t = clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline float smootherstep(float e0, float e1, float x) noexcept {
  const float d = (std::fabs(e1 - e0) < 1e-6f) ? ((e1 >= e0) ? 1e-6f : -1e-6f) : (e1 - e0);
  const float t = clamp01((x - e0) / d);
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

/// Compensates the +0.50 mm offset difference in `Skin_IntegumentPerineal` between
/// `HumanSkin` (+0.75 mm) and `LipMucosa` (+0.25 mm) across a mucocutaneous zone
/// so the final rendered integument surface remains C1 smooth with zero ledge.
inline float skin_mucosa_step_comp_m(float muc_weight_01, float st_scale) noexcept {
  const float w = smoothstep(0.32f, 0.68f, muc_weight_01);
  return 0.00046f * w * st_scale;
}

/// Evaluates continuous groin skin UVs inside `kTileTorso` (`u in [0.060..0.160]`,
/// `v in [0.674..0.700]`) matching `Skin_IntegumentTorso` pore scale 1:1 so
/// `eval_skin_mat_gpu` renders authentic pores, mottling, and dermal micro-grain
/// across MonsPubis, LabiaMajora, and PerinealBody with zero seam or clay fallback.
inline std::array<float, 2> eval_perineal_torso_skin_uv(
    float x, float y, float z, float y_nadir, float z_pos, float st_scale) noexcept {
  const float sc = std::max(0.5f, st_scale);
  const float u = std::clamp(0.110f + (x / (0.058f * sc)) * 0.046f, 0.060f, 0.160f);
  const float s_v = (y - y_nadir) + 0.65f * (z - z_pos);
  const float v = std::clamp(0.674f + (s_v / (0.235f * sc)) * 0.025f, 0.674f, 0.700f);
  return {u, v};
}

/// Longitudinal organic adipose fullness & smooth C2 pole-taper profile for Labia Majora.
/// Eliminates capsule-like sausage ends, shifts fullness naturally anterior-mid, and
/// introduces subtle living L/R biological micro-asymmetry (~3.5-5.5%).
struct MajoraLongitudinalSample {
  float env_x = 0.0f;           // Lateral half-width envelope [0.05..1.18]
  float env_n = 0.0f;           // Outward adipose height envelope [0.04..1.20]
  float pole_tuck_m = 0.0f;     // Smooth anterior/posterior commissural tuck (m)
  float pole_blend_w = 0.0f;    // Pole blending weight into mons / perineal SAT [0..1]
  float medial_meander_m = 0.0f;// Delicate organic medial crest undulation (m)
  float side_asym_scale = 1.0f; // Subtle L/R biological fullness asymmetry (~4%)
};

inline MajoraLongitudinalSample eval_majora_longitudinal(
    float uf, float side_s, float st_scale) noexcept {
  MajoraLongitudinalSample out{};
  const float u = clamp01(uf);
  const float s_u = std::max(0.0f, std::sin(kPi * u));

  // Subtle biological L/R micro-asymmetry: ~3.8% fullness delta + 0.028 longitudinal peak shift.
  out.side_asym_scale = (side_s > 0.0f) ? 1.019f : 0.981f;
  const float u_peak = (side_s > 0.0f) ? 0.345f : 0.373f;

  // Anatomically realistic anterior-mid adipose fullness tapering smoothly posteriorly.
  const float ant_full = 1.0f + 0.20f * std::exp(-std::pow((u - u_peak) / 0.23f, 2.0f)) -
                         0.20f * smootherstep(0.54f, 0.96f, u);

  // Smooth C2 pole taper: height flattens faster (pow 1.55) than width (pow 1.04) so both
  // anterior and posterior ends melt seamlessly into mons pubis and perineal body (0 sausage cap!).
  const float env_x_raw = std::pow(s_u, 1.04f) * ant_full * out.side_asym_scale;
  const float env_n_raw = std::pow(s_u, 1.55f) * ant_full * out.side_asym_scale;
  out.env_x = 0.055f + 0.945f * env_x_raw;
  out.env_n = 0.036f + 0.964f * env_n_raw;

  // Wide C2 commissural tuck pulling both pole tips gently flush into mons pubis & perineal body.
  const float ant_tuck = 1.0f - smootherstep(0.0f, 0.34f, u);
  const float post_tuck = smootherstep(0.68f, 1.0f, u);
  out.pole_blend_w = std::max(ant_tuck, post_tuck);
  out.pole_tuck_m = (-0.0044f * ant_tuck - 0.0038f * post_tuck) * st_scale;

  // Delicate non-mirrored organic meander along the medial cleft margin (~0.35 mm).
  const float phase_s = (side_s > 0.0f) ? 0.42f : -0.88f;
  out.medial_meander_m =
      (0.00028f * std::sin(u * 3.0f * kPi + phase_s) +
       0.00014f * std::cos(u * 5.5f * kPi - 1.3f * phase_s)) *
      std::pow(s_u, 1.2f) * st_scale;
  return out;
}

/// Cross-sectional organic pillow geometry & Langer's-line cutaneous micro-rugae for Labia Majora.
/// Uses a feathered Gaussian/bell lateral shoulder (d(ln)/d(lx) -> 0 toward genitocrural junction)
/// so the pillow blends seamlessly into surrounding skin without a harsh tubular crease or cliff.
struct MajoraCrossSectionSample {
  float lx = 0.0f;           // Lateral offset along +X (signed by side_s, meters)
  float ln = 0.0f;           // Normal offset along arch.n (meters)
  float lat_skirt_w = 0.0f;  // Outer lateral feathering weight [0..1]
  float harts_w = 0.0f;      // Medial Hart's-line mucocutaneous transition [0..1]
  float rugae_m = 0.0f;      // Adult cutaneous transverse micro-rugae relief (meters)
  float crown_w = 0.0f;      // Exposed cutaneous pillow crown weight [0..1]
};

inline MajoraCrossSectionSample eval_majora_cross_section(
    float vf, float uf, float side_s, float env_n, float rx, float rn,
    float ger_p, float st_scale) noexcept {
  MajoraCrossSectionSample out{};
  const float ph = 2.0f * kPi * vf;
  const float cph = std::cos(ph);
  const float sph = std::sin(ph);
  const float u = clamp01(uf);
  const float s_u = std::max(0.0f, std::sin(kPi * u));

  // Wide C2 smoothstep lateral apron mask (0 on medial cheek & crown apex, rising smoothly to 1
  // across a 12-16 mm feathered groin margin) so majora blend seamlessly into groin/mons skin!
  const float lat_pos = clamp01(cph);
  const float med_pos = clamp01(-cph);
  const float lat_w = smootherstep(0.02f, 0.90f, lat_pos);
  const float med_w = smootherstep(0.10f, 0.92f, med_pos);
  out.lat_skirt_w = smootherstep(0.16f, 0.88f, lat_pos);

  // Keep the entire visible medial cheek of LabiaMajora (sph >= 0) continuous fair skin; tuck the
  // Hart's-line mucocutaneous transition gently onto the hidden deep medial sulcus underside
  // (smoothly spanning ~5 rows with zero visible dark vertical stripe and zero geometric pinch!).
  const float body_u_w = smoothstep(0.12f, 0.28f, u) * (1.0f - smoothstep(0.72f, 0.88f, u));
  out.harts_w = smoothstep(-0.68f, -0.94f, cph) *
                smoothstep(-0.92f, -0.45f, sph) * (1.0f - smoothstep(-0.18f, 0.0f, sph)) * body_u_w;

  // Wide feathered lateral genitocrural apron (1.82x -> >=14 mm smooth taper) + gentle medial roll
  // so majora emerge organically from surrounding groin skin instead of pasted-on oval pillows!
  const float lat_flare = (cph > 0.0f)
                              ? (1.0f + 0.82f * std::pow(lat_pos, 1.55f))
                              : (1.0f + 0.08f * med_pos * med_pos);
  out.lx = side_s * cph * rx * lat_flare;

  // Smooth C1/C2 bell-shaped lateral feathering descending flush beneath groin plane before turn-under.
  float ln_base = 0.0f;
  if (sph >= 0.0f) {
    const float crown_exp = 1.0f + 1.32f * lat_w + 0.32f * med_w;
    const float lat_feather = 1.0f - 0.42f * smootherstep(0.34f, 0.96f, lat_pos);
    const float crown_dome = (0.22f * sph + 0.78f * std::pow(sph, crown_exp)) * lat_feather;
    const float skirt_tuck = (-0.23f * lat_w - 0.05f * med_w) * (1.0f - sph);
    ln_base = (crown_dome + skirt_tuck) * rn;
  } else {
    const float skirt_tuck = -0.23f * lat_w - 0.05f * med_w;
    ln_base = (skirt_tuck + (0.78f - 0.06f * lat_w) * sph) * rn;
  }

  // Delicate adult cutaneous transverse micro-rugae (0.25-0.45 mm) along Langer's lines,
  // active across all adult ages (18-95y) and subtly deepening with geriatric dermal laxity.
  // Fades cleanly to zero at poles, feathered lateral skirt, and smooth moist medial mucosa.
  const float cutaneous_mask =
      smoothstep(0.15f, 0.62f, sph) *
      (1.0f - smoothstep(0.62f, 0.94f, lat_pos)) *
      (1.0f - out.harts_w) *
      std::pow(s_u, 1.1f);
  out.crown_w = cutaneous_mask;

  const float ph_l = (side_s > 0.0f) ? 0.35f : -1.18f;
  // Slightly oblique transverse Langer-line ripples (wavelength ~6.5-10 mm + ~4.8 mm secondary harmonic).
  const float w1 = std::sin(u * 13.0f * kPi + cph * 1.45f + ph_l);
  const float w2 = std::cos(u * 21.0f * kPi - cph * 2.10f - 0.75f * ph_l);
  const float w3 = std::sin(u * 7.5f * kPi + cph * 0.85f + 1.60f * ph_l);
  // Base peak-to-peak micro-rugae ~0.34 mm at 23y (amplitude ~0.175 mm -> p2p ~0.35 mm),
  // deepening modestly with age while staying strictly organic (0.25-0.48 mm).
  const float rug_amp_m = (0.000175f + 0.000095f * ger_p) * std::clamp(env_n, 0.25f, 1.15f) * st_scale;
  out.rugae_m = rug_amp_m * (0.58f * w1 + 0.27f * w2 + 0.15f * w3) * cutaneous_mask;

  // Compensate +0.50 mm skin/mucosa wrap delta strictly on exposed outward faces (sph > 0)
  // so hidden underside Hart's-line vertices never pinch inward or invert triangles.
  const float step_comp = skin_mucosa_step_comp_m(out.harts_w, st_scale) * clamp01(sph) * body_u_w;
  out.ln = ln_base + out.rugae_m + step_comp;
  return out;
}

/// Evaluates one vertex on the thin, organic, triangular-hooded Clitoral Prepuce (Hood).
/// Guarantees:
///   - Smooth C2 non-inverting airfoil/teardrop cross-section (0 inverted tris, 0 sharp cut edge).
///   - Body thickness ~2.1 mm tapering smoothly to ~0.90 mm at the softly rounded free rim.
///   - Emerges smoothly from the anterior labial commissure and divides cleanly posterolaterally
///     into delicate lateral crura joining the anterior labia minora.
///   - Smooth outer cutaneous (`HumanSkin`) -> inner mucosal (`LipMucosa`) transition with
///     exact skin-wrap thickness compensation.
struct ClitoralHoodSample {
  float u_arch = 0.25f;
  float x_off = 0.0f;
  float n_mid = 0.0f;
  float cowl_x = 0.0f;
  float cowl_n = 1.0f;
  float th_off = 0.0f;       // Signed offset along cowl normal (meters)
  float total_thick_m = 0.0f;// Local full wall thickness (meters)
  float muc_w = 1.0f;        // 0 = outer anterior cutaneous skin, 1 = inner/rim mucosa
  float ao_01 = 0.85f;
};

inline ClitoralHoodSample eval_clitoral_hood_sample(
    float uf, float vf, float u_hood_ant, float u_hood_post_mid, float u_meatus,
    float hood_base_n, float glans_top_n, float clit_s, float arousal_eff,
    float glans_age, float ger_p, float st_scale) noexcept {
  ClitoralHoodSample out{};
  const float sl = 2.0f * clamp01(uf) - 1.0f;   // -1 = Right crus, 0 = dorsal apex, +1 = Left crus
  const float lf = std::fabs(sl);
  const float ph = 2.0f * kPi * vf;
  const float cph = std::cos(ph);
  const float sph = std::sin(ph);               // +1 = outer dorsal surface, -1 = inner preputial surface
  const float t_ap = 0.5f * (1.0f + cph);       // 0 = anterior commissural root, 1 = posterior free rim

  // Soft, low-profile, smoothly rounded dermal prepuce arch (NO sharp conical peak/helmet!)
  // whose lateral crura sweep gently posteriorly to merge seamlessly into LabiaMinoraL/R.
  const float span_u = std::max(0.022f, u_hood_post_mid - u_hood_ant);
  const float u_post_k = u_hood_post_mid + (0.20f * span_u) * lf * lf;
  const float u_ant_k = u_hood_ant + (0.16f * span_u) * lf * lf;
  const float u_mk = 0.5f * (u_ant_k + u_post_k);
  const float crus_round = 0.28f + 0.72f * std::cos(0.45f * kPi * lf);
  const float hu = std::max(0.0058f, 0.5f * (u_post_k - u_ant_k) * (0.28f + 0.72f * crus_round));
  out.u_arch = std::clamp(u_mk + cph * hu, 0.07f, u_meatus - 0.025f);

  // Softly rounded organic hood span (~6.8-7.2 mm total) seamlessly matching anterior minora crura.
  const float asym_x = 1.0f + 0.020f * sl;
  const float rx_peak = (0.00285f + 0.00050f * clit_s + 0.00040f * arousal_eff) * glans_age * st_scale;
  const float rx_t = rx_peak * (0.96f + 0.04f * smootherstep(0.0f, 0.85f, t_ap)) * asym_x;
  out.x_off = sl * rx_t + 0.00004f * std::sin(t_ap * kPi) * std::cos(sl * 2.0f) * st_scale;

  // Low-profile, softly domed organic dermal fold (broad rounded crest, zero pointed beak!)
  // arching gently over the glans with >= 0.60 mm positive clearance and a softly rolled free lip.
  const float hood_clear_n = glans_top_n + 0.00168f * st_scale;
  const float ridge_w = 0.80f + 0.32f * smootherstep(0.0f, 0.75f, t_ap);
  const float dome_s = std::exp(-std::pow(lf / ridge_w, 2.0f)) * std::cos(0.41f * kPi * lf);
  const float arch_rise = smootherstep(0.0f, 0.36f, t_ap) * (1.0f - 0.06f * smootherstep(0.76f, 1.0f, t_ap));
  const float root_tuck = -0.00145f * (1.0f - t_ap) * (1.0f - t_ap) * crus_round * st_scale;
  const float wing_blend = hood_base_n + 0.00032f * st_scale;
  out.n_mid = wing_blend * (1.0f - arch_rise * dome_s) + hood_clear_n * (arch_rise * dome_s) + root_tuck;

  // Smooth outward cowl normal tilting gently laterally -> strictly non-inverting!
  const float cx_raw = 0.30f * sl;
  const float cn_raw = 0.94f + 0.06f * (1.0f - lf * lf);
  const float clen = std::sqrt(cx_raw * cx_raw + cn_raw * cn_raw);
  out.cowl_x = cx_raw / std::max(1e-6f, clen);
  out.cowl_n = cn_raw / std::max(1e-6f, clen);

  // Delicate thin cutaneous-mucosal fold: ~2.04 mm body thickness tapering to ~0.88 mm softly rolled rim.
  const float rim_taper = smootherstep(0.28f, 1.0f, t_ap);
  const float body_half_th = 0.00102f * (1.0f - 0.16f * ger_p);
  const float rim_half_th = 0.00044f * (1.0f - 0.12f * ger_p);
  const float lat_thin = 0.54f + 0.46f * crus_round;
  const float h_th = (body_half_th * (1.0f - rim_taper) + rim_half_th * rim_taper) * lat_thin * st_scale;
  out.total_thick_m = 2.0f * h_th;

  // Keep the entire visible arched ClitoralHood (sph >= 0) unified seamless moist LipMucosa matching
  // LabiaMinora and Vestibule (ZERO stark pale skin sticker cutout on top of the hood!),
  // while tucking the cutaneous commissure attachment root cleanly inside the buried anterior underside.
  const float buried_root_skin = (1.0f - smoothstep(0.03f, 0.14f, t_ap)) * smoothstep(-0.02f, -0.32f, sph);
  out.muc_w = clamp01(1.0f - buried_root_skin);

  // Smooth skin/mucosa wrap compensation strictly on the outer surface (faded at crus tips).
  const float comp = (sph > 0.0f) ? (skin_mucosa_step_comp_m(out.muc_w, st_scale) * sph * (1.0f - 0.7f * lf * lf)) : 0.0f;
  out.th_off = sph * h_th + comp;

  // Luminous soft AO gradient (stays >= 0.89 so moist inner rim never darkens murky grey-brown).
  out.ao_01 = std::clamp(0.955f - 0.045f * clamp01(-sph) - 0.025f * lf * (1.0f - 0.4f * t_ap), 0.89f, 0.98f);
  return out;
}

/// Evaluates delicate organic Labia Minora fold envelope, margin undulation (0.5-1.2 mm),
/// natural L/R micro-asymmetry, and tapered base-to-rim cross-section.
struct MinoraStationSample {
  float env = 0.0f;
  float scal = 1.0f;
  float wave_m = 0.0f;       // Organic 0.5-1.2 mm free-margin lateral undulation (meters)
  float x_base_m = 0.0f;     // Attached vestibular base lateral position (meters)
  float half_thick_m = 0.0f; // Local fold half-thickness (meters)
};

inline MinoraStationSample eval_minora_station(
    float uf, float side_s, float min_pm, float min_as, float full_th,
    float arousal_eff, float labial_open, float st_scale) noexcept {
  MinoraStationSample out{};
  const float u = clamp01(uf);
  const float s_u = std::max(0.0f, std::sin(kPi * u));

  // Smooth organic fold height profile: emerges seamlessly from anterior hood lateral crura
  // (zero detached side tabs!), peaks gently mid-vestibule, and tapers softly into fourchette.
  const float ant_merge = smootherstep(0.0f, 0.26f, u);
  const float post_merge = 1.0f - smootherstep(0.76f, 1.0f, u);
  out.env = (0.05f + 0.95f * std::pow(s_u, 0.78f)) * (1.06f - 0.24f * u) * (0.28f + 0.72f * ant_merge * post_merge);

  // Subtle biological L/R scalloped edge undulation (distinct non-mirrored phases L vs R).
  const float ph_s = (side_s > 0.0f) ? 0.62f : -1.04f;
  out.scal = 1.0f + 0.052f * std::sin(u * 5.0f * kPi + ph_s) +
             0.028f * std::cos(u * 9.0f * kPi - 1.25f * ph_s) +
             0.012f * std::sin(u * 14.0f * kPi + 0.55f * ph_s);

  // Delicate organic margin undulation (0.45-1.1 mm at baseline, gracefully deeper with protrusion).
  const float prot_01 = clamp01(min_pm / (0.020f * st_scale));
  const float asym_wave = 1.0f + side_s * (0.05f + 0.11f * min_as);
  const float wave_amp = (0.00055f + 0.00090f * prot_01 + 0.00022f * labial_open) * asym_wave * st_scale;
  out.wave_m = wave_amp *
               (0.72f * std::sin(u * 4.5f * kPi + ph_s * 1.4f) +
                0.28f * std::cos(u * 8.5f * kPi - ph_s * 0.9f)) *
               std::pow(s_u, 1.05f);

  // Attached base emerges flush from ClitoralHood lateral crura (~3.1 mm), curves gracefully
  // around the vestibule staying strictly medial to LabiaMajora even when parted, and merges into fourchette.
  const float ant_blend = smootherstep(0.0f, 0.26f, u);
  const float x_ant_crus = 0.0031f;
  const float x_vest_arc = (0.0031f + 0.0023f * s_u + 0.0006f * arousal_eff + 0.0014f * labial_open * s_u) *
                           (1.0f - 0.18f * smoothstep(0.78f, 1.0f, u));
  out.x_base_m = side_s * (x_ant_crus * (1.0f - ant_blend) + x_vest_arc * ant_blend) * st_scale;

  // Fold half-thickness tapers delicately toward anterior hood crus & posterior fourchette attachments.
  out.half_thick_m = std::max(0.00034f * st_scale, 0.5f * full_th * (0.44f + 0.56f * s_u));
  return out;
}

/// Evaluates organic, bilaterally asymmetric, low-profile scalloped hymenal carunculae myrtiformes
/// profile [0.18..1.05] smoothly welded to the vestibular introital rim (zero detached petals!).
inline float eval_organic_carunculae_profile(float ang, float parity_mod) noexcept {
  auto wrap_diff = [](float a, float b) noexcept {
    float d = a - b;
    while (d > kPi) d -= 2.0f * kPi;
    while (d < -kPi) d += 2.0f * kPi;
    return d;
  };
  struct Lobule { float center; float width; float weight; };
  // Seven broad, ultra-soft, non-mirrored mucosal scallops (Left +X vs Right -X organically distinct).
  static constexpr std::array<Lobule, 7> kLobules{{
      { 0.20f, 0.48f, 0.58f},  // Left mid-lateral soft scallop
      { 0.98f, 0.46f, 0.52f},  // Left posterolateral scallop
      { 1.76f, 0.52f, 0.48f},  // Posterior-left soft continuous rim
      {-0.60f, 0.46f, 0.52f},  // Left anterolateral scallop
      { 2.58f, 0.48f, 0.58f},  // Right posterolateral scallop
      {-2.82f, 0.50f, 0.94f},  // Right mid-lateral fuller scallop (natural L/R asymmetry)
      {-2.00f, 0.46f, 0.50f},  // Right anterolateral scallop
  }};
  float val = 0.24f * (1.0f - 0.42f * parity_mod);
  for (const auto& lb : kLobules) {
    const float d = wrap_diff(ang, lb.center);
    const float w_eff = lb.width * (1.0f - 0.12f * parity_mod);
    val += lb.weight * std::exp(-(d * d) / (2.0f * w_eff * w_eff));
  }
  const float micro = 0.022f * std::sin(7.0f * ang + 0.45f) + 0.014f * std::cos(11.0f * ang - 0.82f);
  return std::clamp(val + micro, 0.18f, 1.06f);
}

}  // namespace bs::anatomy::perineal_sculpt

#endif  // BS_EDITION_FULL
