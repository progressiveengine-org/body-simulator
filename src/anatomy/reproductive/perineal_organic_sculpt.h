// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Macro organic 3D C2 sculpting math for adult (18-95y) female external perineal
 * anatomy and vulvar vestibule/introitus transitions (`bs_anatomy`).
 *
 * Provides smooth C2 surface continuity between surrounding pelvic/groin/thigh skin
 * (`Skin_IntegumentTorso`) and all external vulvar structures: mons pubis,
 * genitocrural creases, labia majora, interlabial sulcus, labia minora, clitoral
 * hood/glans/frenulum, urethral meatus, vestibular fossa, posterior fourchette,
 * and perineal body.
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

/// Lightweight 3D pelvic/groin/thigh SAT sampler used to blend LabiaMajora and
/// PerinealBody skirts with C2 position and normal continuity into live torso/thigh
/// subcutaneous skin, and to keep the vestibule clear of underlying torso skin.
struct PelvicSatSampler {
  struct Pt { float x = 0.0f, y = 0.0f, z = 0.0f; };
  std::vector<Pt> pelvic;
  std::vector<Pt> midline_torso;

  void build(const float* sat_xyz, size_t n_sat, const uint8_t* sat_pr,
             float y_lo, float y_hi, float z_lo, float z_hi, float st_scale) {
    pelvic.clear();
    midline_torso.clear();
    if (!sat_xyz || n_sat == 0u) return;
    pelvic.reserve(1024u);
    midline_torso.reserve(256u);
    // Wide lateral reach (88 mm) captures genitocrural & medial thigh-groin crease geometry.
    const float x_lim = 0.088f * st_scale;
    const float x_mid = 0.015f * st_scale;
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
    const float dn_lim = 0.044f * st_scale;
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
    out_dn = (min_dn < 1e8f) ? (0.44f * min_dn + 0.56f * avg_dn) : avg_dn;
    return std::isfinite(out_dn);
  }

  /// Fits a local Gaussian-weighted tangent plane over `cloud` around `(qx, qy, qz)`
  /// in the local frame with normal `(nx, ny, nz)`. Returns BOTH the smooth signed
  /// offset `out_dn` to the live pelvic/thigh skin surface AND its fitted outward
  /// unit normal `(out_snx, out_sny, out_snz)` for seamless C2 position + shading blend.
  static bool sample_cloud_with_normal(
      const std::vector<Pt>& cloud,
      float qx, float qy, float qz,
      float nx, float ny, float nz,
      float sig, float st_scale,
      float& out_dn,
      float& out_snx, float& out_sny, float& out_snz) noexcept {
    out_snx = nx; out_sny = ny; out_snz = nz;
    if (cloud.size() < 6u) return sample_cloud(cloud, qx, qy, qz, nx, ny, nz, sig, st_scale, out_dn);

    // Orthonormal local tangent basis (e1, e2) perpendicular to unit (nx, ny, nz).
    float rx = (std::fabs(nx) < 0.85f) ? 1.0f : 0.0f;
    float ry = (std::fabs(nx) < 0.85f) ? 0.0f : 1.0f;
    float rz = 0.0f;
    const float d_rn = rx * nx + ry * ny + rz * nz;
    rx -= nx * d_rn; ry -= ny * d_rn; rz -= nz * d_rn;
    const float rl = std::sqrt(std::max(1e-12f, rx * rx + ry * ry + rz * rz));
    const float e1x = rx / rl, e1y = ry / rl, e1z = rz / rl;
    const float e2x = ny * e1z - nz * e1y;
    const float e2y = nz * e1x - nx * e1z;
    const float e2z = nx * e1y - ny * e1x;

    const float dn_lim = 0.044f * st_scale;
    for (int pass = 0; pass < 2; ++pass) {
      const float s_loc = (pass == 0) ? sig : (sig * 1.85f);
      const float inv2s2 = 0.5f / (s_loc * s_loc);
      const float r2_lim = 9.0f * s_loc * s_loc;
      const float r2_near = 1.8f * s_loc * s_loc;
      double sw = 0.0, su = 0.0, sv = 0.0, suu = 0.0, suv = 0.0, svv = 0.0;
      double sh = 0.0, suh = 0.0, svh = 0.0;
      float min_dn = 1e9f;
      for (const Pt& p : cloud) {
        const float dx = p.x - qx, dy = p.y - qy, dz = p.z - qz;
        const float h = dx * nx + dy * ny + dz * nz;
        if (std::fabs(h) > dn_lim) continue;
        const float u = dx * e1x + dy * e1y + dz * e1z;
        const float v = dx * e2x + dy * e2y + dz * e2z;
        const float r2 = u * u + v * v;
        if (r2 > r2_lim) continue;
        const double w = std::exp(-static_cast<double>(r2 * inv2s2));
        sw += w; su += w * u; sv += w * v;
        suu += w * u * u; suv += w * u * v; svv += w * v * v;
        sh += w * h; suh += w * u * h; svh += w * v * h;
        if (r2 < r2_near) min_dn = std::min(min_dn, h);
      }
      if (sw < 1e-4) continue;
      const float h_avg = static_cast<float>(sh / sw);
      const float h_cap = (min_dn < 1e8f) ? (0.40f * min_dn + 0.60f * h_avg) : h_avg;
      const double reg = 1.5e-6 * sw;
      const double a00 = sw, a01 = su, a02 = sv;
      const double a11 = suu + reg, a12 = suv, a22 = svv + reg;
      const double d00 = a11 * a22 - a12 * a12;
      const double d01 = -(a01 * a22 - a12 * a02);
      const double d02 = a01 * a12 - a11 * a02;
      const double det = a00 * d00 + a01 * d01 + a02 * d02;
      if (std::fabs(det) > 1e-18) {
        const double inv_det = 1.0 / det;
        const double d11 = a00 * a22 - a02 * a02;
        const double d12 = -(a00 * a12 - a01 * a02);
        const double d22 = a00 * a11 - a01 * a01;
        const float c0 = static_cast<float>((d00 * sh + d01 * suh + d02 * svh) * inv_det);
        const float gu = std::clamp(static_cast<float>((d01 * sh + d11 * suh + d12 * svh) * inv_det), -0.95f, 0.95f);
        const float gv = std::clamp(static_cast<float>((d02 * sh + d12 * suh + d22 * svh) * inv_det), -0.95f, 0.95f);
        if (std::isfinite(c0)) {
          const float sx = nx - e1x * gu - e2x * gv;
          const float sy = ny - e1y * gu - e2y * gv;
          const float sz = nz - e1z * gu - e2z * gv;
          const float sl = std::sqrt(std::max(1e-12f, sx * sx + sy * sy + sz * sz));
          out_snx = sx / sl; out_sny = sy / sl; out_snz = sz / sl;
          out_dn = std::min(c0, h_cap);
          return std::isfinite(out_dn);
        }
      }
      out_dn = h_cap;
      return std::isfinite(out_dn);
    }
    return false;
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
    const float x_lim = 0.098f * st_scale;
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
      const float sig = ((pass == 0) ? 0.0115f : 0.026f) * st_scale;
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

/// Compensates the +0.50 mm offset difference in `Skin_IntegumentPerineal` between
/// `HumanSkin` (+0.75 mm) and `LipMucosa` (+0.25 mm) across a mucocutaneous zone
/// so the final rendered integument surface remains C2 smooth with zero ledge.
inline float skin_mucosa_step_comp_m(float muc_weight_01, float st_scale) noexcept {
  const float w = smootherstep(0.30f, 0.70f, muc_weight_01);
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
/// Eliminates capsule-like ends, shifts fullness naturally anterior-mid, converges gently
/// into anterior/posterior labial commissures, and preserves living L/R micro-asymmetry (~3.8%).
struct MajoraLongitudinalSample {
  float env_x = 0.0f;           // Lateral half-width envelope [0.06..1.20]
  float env_n = 0.0f;           // Outward adipose height envelope [0.03..1.22]
  float pole_tuck_m = 0.0f;     // Smooth C2 anterior/posterior commissural tuck (m)
  float pole_blend_w = 0.0f;    // Pole blending weight into mons / perineal SAT [0..1]
  float medial_meander_m = 0.0f;// Delicate organic medial crest undulation (m)
  float side_asym_scale = 1.0f; // Subtle L/R biological fullness asymmetry (~3.8%)
  float comm_pull_x_m = 0.0f;   // Soft commissural medial convergence at poles (m)
};

inline MajoraLongitudinalSample eval_majora_longitudinal(
    float uf, float side_s, float st_scale) noexcept {
  MajoraLongitudinalSample out{};
  const float u = clamp01(uf);
  const float s_u = std::max(0.0f, std::sin(kPi * u));

  // Subtle biological L/R micro-asymmetry: ~3.8% fullness delta + 0.028 longitudinal peak shift.
  out.side_asym_scale = (side_s > 0.0f) ? 1.019f : 0.981f;
  const float u_peak = (side_s > 0.0f) ? 0.340f : 0.368f;

  // Anatomically realistic anterior-mid adipose fullness tapering smoothly posteriorly.
  const float ant_full = 1.0f + 0.22f * std::exp(-std::pow((u - u_peak) / 0.23f, 2.0f)) -
                         0.22f * smootherstep(0.52f, 0.96f, u);

  // Smooth C2 pole taper: height flattens faster (pow 1.56) than width (pow 1.02) so both
  // anterior and posterior ends melt seamlessly into mons pubis and perineal body (0 sausage cap!).
  const float env_x_raw = std::pow(s_u, 1.02f) * ant_full * out.side_asym_scale;
  const float env_n_raw = std::pow(s_u, 1.56f) * ant_full * out.side_asym_scale;
  out.env_x = 0.056f + 0.944f * env_x_raw;
  out.env_n = 0.038f + 0.962f * env_n_raw;

  // Wide C2 commissural tuck pulling both pole tips gently flush into mons pubis & perineal body.
  const float ant_tuck = 1.0f - smootherstep(0.0f, 0.36f, u);
  const float post_tuck = smootherstep(0.66f, 1.0f, u);
  out.pole_blend_w = std::max(ant_tuck, post_tuck);
  out.pole_tuck_m = (-0.0046f * ant_tuck - 0.0040f * post_tuck) * st_scale;

  // Soft commissural medial convergence draws the anterior & posterior poles smoothly toward
  // the midline anterior commissure (mons) and posterior commissure (perineal body).
  out.comm_pull_x_m = -side_s * (0.0012f * ant_tuck + 0.0010f * post_tuck) * st_scale;

  // Delicate non-mirrored organic meander along the medial cleft margin (~0.36 mm).
  const float phase_s = (side_s > 0.0f) ? 0.42f : -0.88f;
  out.medial_meander_m =
      (0.00028f * std::sin(u * 3.0f * kPi + phase_s) +
       0.00015f * std::cos(u * 5.5f * kPi - 1.3f * phase_s)) *
      std::pow(s_u, 1.15f) * st_scale;
  return out;
}

/// Cross-sectional C2-continuous organic pillow geometry & Langer-line cutaneous micro-rugae
/// for Labia Majora. Guarantees exact C2 derivative continuity across sph == 0 (eliminating
/// sharp lateral/medial perimeter kinks), wide S-curve genitocrural lateral feathering into
/// groin/thigh skin, and smooth dermal-to-mucosal transition into the interlabial sulcus.
struct MajoraCrossSectionSample {
  float lx = 0.0f;            // Lateral offset along +X (signed by side_s, meters)
  float ln = 0.0f;            // Normal offset along arch.n (meters)
  float lat_skirt_w = 0.0f;   // Outer lateral C2 feathering weight [0..1]
  float harts_w = 0.0f;       // Deep medial Hart's-line mucocutaneous transition [0..1]
  float dermal_warm_w = 0.0f; // Smooth visible medial-cheek warmth gradient [0..1]
  float rugae_m = 0.0f;       // Adult cutaneous transverse micro-rugae relief (meters)
  float crown_w = 0.0f;       // Exposed cutaneous pillow crown weight [0..1]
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

  // Wide C2 quintic lateral apron mask (0 on medial cheek & crown apex, rising smoothly to 1
  // across a 14-18 mm feathered genitocrural margin) so majora merge seamlessly into groin skin.
  const float lat_pos = clamp01(cph);
  const float med_pos = clamp01(-cph);
  const float lat_w = smootherstep(0.02f, 0.90f, lat_pos);
  const float med_w = smootherstep(0.10f, 0.92f, med_pos);
  out.lat_skirt_w = smootherstep(0.14f, 0.86f, lat_pos);

  // Smooth visible vascular warmth along medial cheek rolling gently into the interlabial sulcus
  // (continuous color/wetness progression with zero hard vertical line!).
  const float body_u_w = smootherstep(0.10f, 0.28f, u) * (1.0f - smootherstep(0.72f, 0.90f, u));
  out.dermal_warm_w = smootherstep(-0.22f, -0.92f, cph) * smootherstep(-0.35f, 0.40f, sph) * body_u_w;

  // Tuck the material switch (`HumanSkin` -> `LipMucosa`, Hart's line) softly into the hidden
  // deep medial interlabial sulcus underside (sph < 0) so the exposed cutaneous surface never
  // shows a harsh 2-material stripe while preserving authentic anatomical mucocutaneous zoning.
  out.harts_w = smootherstep(-0.66f, -0.94f, cph) *
                smootherstep(-0.92f, -0.44f, sph) * (1.0f - smootherstep(-0.18f, 0.0f, sph)) * body_u_w;

  // Wide feathered lateral genitocrural apron (1.80x -> >=14.5 mm smooth taper into thigh-groin crease)
  // plus gentle anatomical medial cushion roll into the pudendal cleft.
  const float lat_flare = (cph > 0.0f)
                              ? (1.0f + 0.80f * std::pow(lat_pos, 1.55f))
                              : (1.0f + 0.09f * med_pos * med_pos);
  out.lx = side_s * cph * rx * lat_flare;

  // Strictly C2-continuous unified soft-flesh cross-section across sph == 0 with generous turnaround fillet!
  // Every piecewise branch uses exponent >= 2.05 so f(0)=f'(0)=f''(0)=0 -> ZERO crease & low dihedral (<26 deg)!
  const float lat_feather = 1.0f - 0.36f * smootherstep(0.34f, 0.96f, lat_pos);
  const float crown_shift = 1.0f + 0.09f * std::exp(-std::pow((cph + 0.16f) / 0.56f, 2.0f));
  const float skirt_off = -0.22f * lat_w - 0.050f * med_w;
  const float base_slope = 0.74f * (1.0f - 0.08f * lat_w) + 0.04f * med_w;
  const float sp_pos = std::max(0.0f, sph);
  const float sp_neg = std::max(0.0f, -sph);
  const float tuck_env = 1.0f - std::pow(sp_pos, 2.05f);
  const float dome_exp = 2.05f + 0.35f * lat_w;
  const float crown_lift = std::pow(sp_pos, dome_exp) * (1.0f - base_slope) * lat_feather * crown_shift;
  const float under_roll = -0.06f * std::pow(sp_neg, 2.05f);
  const float ln_base = (skirt_off * tuck_env + base_slope * sph + crown_lift + under_roll) * rn;

  // Delicate adult cutaneous transverse micro-rugae (0.25-0.44 mm p2p) along Langer's lines,
  // active across all adult ages (18-95y) with subtle multi-octave non-mirrored organic grain.
  const float cutaneous_mask =
      smootherstep(0.14f, 0.60f, sph) *
      (1.0f - smootherstep(0.58f, 0.92f, lat_pos)) *
      (1.0f - out.harts_w) *
      std::pow(s_u, 1.08f);
  out.crown_w = cutaneous_mask;

  const float ph_l = (side_s > 0.0f) ? 0.35f : -1.18f;
  const float w1 = std::sin(u * 13.0f * kPi + cph * 1.45f + ph_l);
  const float w2 = std::cos(u * 21.0f * kPi - cph * 2.10f - 0.75f * ph_l);
  const float w3 = std::sin(u * 7.5f * kPi + cph * 0.85f + 1.60f * ph_l);
  const float rug_amp_m = (0.000172f + 0.000092f * ger_p) * std::clamp(env_n, 0.25f, 1.15f) * st_scale;
  out.rugae_m = rug_amp_m * (0.56f * w1 + 0.28f * w2 + 0.16f * w3) * cutaneous_mask;

  // Compensate +0.50 mm skin/mucosa wrap delta strictly on exposed outward faces (sph > 0).
  const float step_comp = skin_mucosa_step_comp_m(out.harts_w, st_scale) * clamp01(sph) * body_u_w;
  out.ln = ln_base + out.rugae_m + step_comp;
  return out;
}

/// Evaluates one vertex on the thin, organic, smoothly blended Clitoral Prepuce (Hood).
/// Guarantees:
///   - Smooth C2 non-inverting airfoil/teardrop cross-section (0 inverted tris, 0 sharp cut edge).
///   - Body thickness ~2.04 mm tapering smoothly to ~0.88 mm softly rolled free rim.
///   - Smooth anterior commissure emergence and posterolateral crura sweeping continuously
///     into the anterior origins of LabiaMinoraL/R.
struct ClitoralHoodSample {
  float u_arch = 0.25f;
  float x_off = 0.0f;
  float n_mid = 0.0f;
  float cowl_x = 0.0f;
  float cowl_n = 1.0f;
  float th_off = 0.0f;        // Signed offset along cowl normal (meters)
  float total_thick_m = 0.0f; // Local full wall thickness (meters)
  float muc_w = 1.0f;         // 0 = buried anterior cutaneous root, 1 = visible moist mucosa
  float ao_01 = 0.92f;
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

  // Soft, low-profile, smoothly rounded dermal prepuce arch whose lateral crura sweep
  // posterolaterally and inferiorly to fuse seamlessly into anterior LabiaMinoraL/R.
  const float span_u = std::max(0.022f, u_hood_post_mid - u_hood_ant);
  const float crus_sweep = smootherstep(0.18f, 1.0f, lf);
  const float u_post_k = u_hood_post_mid + (0.24f * span_u) * crus_sweep;
  const float u_ant_k = u_hood_ant + (0.18f * span_u) * crus_sweep;
  const float u_mk = 0.5f * (u_ant_k + u_post_k);
  const float crus_round = 0.28f + 0.72f * std::cos(0.45f * kPi * lf);
  const float hu = std::max(0.0058f, 0.5f * (u_post_k - u_ant_k) * (0.28f + 0.72f * crus_round));
  out.u_arch = std::clamp(u_mk + cph * hu, 0.07f, u_meatus - 0.025f);

  // Softly rounded organic hood span (~6.8-7.2 mm total) seamlessly matching anterior minora crura.
  const float asym_x = 1.0f + 0.022f * sl;
  const float rx_peak = (0.00285f + 0.00050f * clit_s + 0.00040f * arousal_eff) * glans_age * st_scale;
  const float rx_t = rx_peak * (0.95f + 0.05f * smootherstep(0.0f, 0.85f, t_ap)) * asym_x;
  out.x_off = sl * rx_t + 0.000045f * std::sin(t_ap * kPi) * std::cos(sl * 2.2f + 0.3f) * st_scale;

  // Low-profile, softly domed organic fold curving gently over the glans (>= 0.60 mm clearance)
  // and descending smoothly at its lateral crura (outside glans width) into anterior minora plane.
  const float hood_clear_n = glans_top_n + 0.00182f * st_scale;
  const float ridge_w = 0.84f + 0.30f * smootherstep(0.0f, 0.75f, t_ap);
  const float dome_s = std::exp(-std::pow(lf / ridge_w, 2.0f)) * std::cos(0.41f * kPi * lf);
  const float arch_rise = smootherstep(0.0f, 0.36f, t_ap) * (1.0f - 0.06f * smootherstep(0.76f, 1.0f, t_ap));
  const float root_tuck = -0.00142f * (1.0f - t_ap) * (1.0f - t_ap) * crus_round * st_scale;
  const float crus_nest = -0.00024f * smootherstep(0.62f, 1.0f, lf) * st_scale;
  const float wing_blend = hood_base_n + 0.00032f * st_scale + crus_nest;
  out.n_mid = wing_blend * (1.0f - arch_rise * dome_s) + hood_clear_n * (arch_rise * dome_s) + root_tuck;

  // Smooth outward cowl normal tilting gently laterally -> strictly non-inverting.
  const float cx_raw = 0.32f * sl;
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

  // Keep the entire visible arched ClitoralHood (sph >= 0) unified seamless moist LipMucosa
  // matching LabiaMinora & Vestibule; tuck anterior cutaneous root cleanly inside buried underside.
  const float buried_root_skin = (1.0f - smoothstep(0.03f, 0.14f, t_ap)) * smoothstep(-0.02f, -0.32f, sph);
  out.muc_w = clamp01(1.0f - buried_root_skin);

  const float comp = (sph > 0.0f) ? (skin_mucosa_step_comp_m(out.muc_w, st_scale) * sph * (1.0f - 0.7f * lf * lf)) : 0.0f;
  out.th_off = sph * h_th + comp;
  out.ao_01 = std::clamp(0.958f - 0.042f * clamp01(-sph) - 0.022f * lf * (1.0f - 0.4f * t_ap), 0.90f, 0.98f);
  return out;
}

/// Evaluates delicate organic Labia Minora longitudinal fold envelope, scalloped margin
/// undulation (0.5-1.2 mm), natural L/R micro-asymmetry, and tapered base-to-rim thickness.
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
  // (zero detached side tabs!), peaks gently anterior-mid vestibule, tapers softly into fourchette.
  const float ant_merge = smootherstep(0.0f, 0.25f, u);
  const float post_merge = 1.0f - smootherstep(0.75f, 1.0f, u);
  out.env = (0.05f + 0.95f * std::pow(s_u, 0.76f)) * (1.07f - 0.25f * u) * (0.28f + 0.72f * ant_merge * post_merge);

  // Subtle biological L/R scalloped edge undulation (distinct non-mirrored phases L vs R).
  const float ph_s = (side_s > 0.0f) ? 0.62f : -1.04f;
  out.scal = 1.0f + 0.054f * std::sin(u * 5.0f * kPi + ph_s) +
             0.030f * std::cos(u * 9.0f * kPi - 1.25f * ph_s) +
             0.014f * std::sin(u * 14.0f * kPi + 0.55f * ph_s);

  // Delicate organic margin undulation (0.45-1.15 mm at baseline, gracefully deeper with protrusion).
  const float prot_01 = clamp01(min_pm / (0.020f * st_scale));
  const float asym_wave = 1.0f + side_s * (0.05f + 0.11f * min_as);
  const float wave_amp = (0.00056f + 0.00090f * prot_01 + 0.00022f * labial_open) * asym_wave * st_scale;
  out.wave_m = wave_amp *
               (0.70f * std::sin(u * 4.5f * kPi + ph_s * 1.4f) +
                0.30f * std::cos(u * 8.5f * kPi - ph_s * 0.9f)) *
               std::pow(s_u, 1.05f);

  // Attached base emerges flush from ClitoralHood lateral crura (~3.0 mm), curves gracefully
  // around the vestibule staying strictly medial to LabiaMajora even when parted, and merges into fourchette.
  const float ant_blend = smootherstep(0.0f, 0.25f, u);
  const float x_ant_crus = 0.0030f;
  const float x_vest_arc = (0.0030f + 0.0023f * s_u + 0.0006f * arousal_eff + 0.0014f * labial_open * s_u) *
                           (1.0f - 0.18f * smootherstep(0.76f, 1.0f, u));
  out.x_base_m = side_s * (x_ant_crus * (1.0f - ant_blend) + x_vest_arc * ant_blend) * st_scale;

  // Fold half-thickness tapers delicately toward anterior hood crus & posterior fourchette attachments.
  out.half_thick_m = std::max(0.00034f * st_scale, 0.5f * full_th * (0.44f + 0.56f * s_u));
  return out;
}

/// Evaluates an organic teardrop-flared cross-section for Labia Minora with a smooth C2
/// basal pedestal merging into both the interlabial sulcus and vestibular floor, subtle
/// medial rest-drape -> outward eversion under parting, and softly rounded free rim.
struct MinoraCrossSectionSample {
  float lx = 0.0f;
  float ln = 0.0f;
  float muc_w = 1.0f;
  float rim_w = 0.0f;
  float medial_w = 0.0f;
  float ao_01 = 0.94f;
};

inline MinoraCrossSectionSample eval_minora_cross_section(
    float vf, float uf, float side_s, const MinoraStationSample& ms,
    float hh, float labial_open, float st_scale) noexcept {
  MinoraCrossSectionSample out{};
  const float ph = 2.0f * kPi * vf;
  const float cph = std::cos(ph);
  const float sph = std::sin(ph);
  const float u = clamp01(uf);
  const float s_u = std::max(0.0f, std::sin(kPi * u));
  const float fr = clamp01(0.5f * (sph + 1.0f));  // 0 = buried basal root, 1 = free mucosal rim
  out.rim_w = fr;
  out.medial_w = clamp01(-cph * side_s);

  // Smooth C2 flared pedestal near the attached vestibular & interlabial sulcus base (fr -> 0)
  // tapering softly into a supple, rounded/beaded mucosal free margin (fr -> 1).
  const float base_flare = 1.0f + 0.34f * std::pow(1.0f - fr, 2.2f) * (0.55f + 0.45f * s_u);
  const float rim_thin = (1.0f - 0.46f * smootherstep(0.18f, 1.0f, fr)) * base_flare;
  // Subtle micro-beaded velvety thickness ripple along the free margin.
  const float bead = 1.0f + 0.045f * std::sin(u * 17.0f * kPi + side_s * 0.9f) * fr * fr * s_u;

  // Keep visible delicate fold body & free rim seamless LipMucosa; cutaneous root tucked at outer base.
  const float outer_lat_w = smootherstep(0.45f, 0.92f, cph * side_s) * (1.0f - smootherstep(0.06f, 0.24f, fr));
  out.muc_w = clamp01(1.0f - outer_lat_w);
  const float comp = 0.00036f * smootherstep(0.25f, 0.75f, out.muc_w) * clamp01(cph * side_s) * st_scale;

  // Gentle medial rest drape (folds nestle softly inward when closed) -> smooth outward eversion when parted!
  const float drape_curve = (-0.00055f * (1.0f - labial_open) + 0.00080f * labial_open) *
                            std::pow(fr, 1.55f) * s_u * st_scale;
  out.lx = cph * ms.half_thick_m * rim_thin * bead + side_s * (comp + drape_curve) + ms.wave_m * fr * fr;
  out.ln = sph * hh;
  out.ao_01 = std::clamp(0.912f + 0.062f * fr - 0.014f * out.medial_w, 0.895f, 0.975f);
  return out;
}

/// Evaluates low-profile, organically folded bilabial periurethral mucosal papillae with
/// a delicate stellate/vertical slit depression nestled flush into the anterior vestibule
/// bed directly superior to the urethral carina (eliminating a protruding torus cheerio!).
struct UrethralMeatusSample {
  float x_off = 0.0f;
  float t_off = 0.0f;
  float n_off = 0.0f;
  float ref_x = 0.0f;
  float ref_t = 0.0f;
  float ref_n = 1.0f;
  float ao_01 = 0.93f;
};

inline UrethralMeatusSample eval_urethral_meatus_sample(
    float uf, float vf, float arousal_eff, float st_scale) noexcept {
  UrethralMeatusSample out{};
  const float ang = 2.0f * kPi * uf;
  const float ca = std::cos(ang), sa = std::sin(ang);
  const float ph = 2.0f * kPi * vf;
  const float cph = std::cos(ph), sph = std::sin(ph);

  // Delicate vertical-oval / inverted-Y bilabial periurethral cushion (~3.8 mm x 5.0 mm overall,
  // low ~0.46 mm vertical relief with softly feathered outer shoulder into vestibular floor).
  const float rx_maj = 0.00195f * st_scale;
  const float rt_maj = 0.00265f * st_scale;
  const float bilab = 1.0f + 0.16f * std::cos(2.0f * ang) + 0.06f * std::sin(3.0f * ang + 0.35f) +
                      0.04f * std::cos(ang - 0.5f);
  const float r_tube = 0.00072f * (1.0f + 0.08f * arousal_eff) * st_scale;
  const float outer_feather = (cph > 0.0f) ? (1.0f + 0.32f * cph * cph) : 1.0f;
  const float n_flat = (cph > 0.0f) ? (0.48f - 0.12f * cph * cph) : 0.54f;

  // Subtle central stellate/vertical-slit mucosal dimple on inner orifice lip (cph < 0).
  const float inner_dip = -0.00018f * clamp01(-cph) * (0.70f + 0.30f * sa * sa) * st_scale;
  const float rad_m = cph * r_tube * bilab * outer_feather;
  out.x_off = ca * (rx_maj + rad_m);
  out.t_off = sa * (rt_maj + rad_m);
  out.n_off = sph * r_tube * n_flat + inner_dip;

  const float rx = ca * cph, rt = sa * cph, rn = sph * 0.75f;
  const float rl = std::sqrt(std::max(1e-12f, rx * rx + rt * rt + rn * rn));
  out.ref_x = rx / rl; out.ref_t = rt / rl; out.ref_n = rn / rl;
  out.ao_01 = std::clamp(0.956f - clamp01(-cph) * 0.044f + 0.024f * sph, 0.892f, 0.972f);
  return out;
}

/// Evaluates a smoothly feathered crescentic Posterior Fourchette mucosal web bridging
/// the posterior bases of LabiaMinoraL and LabiaMinoraR into Fossa Navicularis & PerinealBody.
struct FourchetteStationSample {
  float x_off = 0.0f;
  float t_off = 0.0f;
  float n_off = 0.0f;
  float r_t = 0.0f;
  float r_n = 0.0f;
};

inline FourchetteStationSample eval_fourchette_station(
    float uf, float vest_base_n, float parity_mod, float ger_p, float st_scale) noexcept {
  FourchetteStationSample out{};
  const float sl = 2.0f * clamp01(uf) - 1.0f;
  const float ax = std::fabs(sl);
  const float mid_w = std::pow(std::max(0.0f, 1.0f - ax * ax), 1.15f);
  const float hspan = (0.0064f + 0.0009f * parity_mod) * st_scale;
  const float rh = 0.00084f * (1.0f - 0.16f * parity_mod) * (1.0f - 0.20f * ger_p) * st_scale;
  out.x_off = sl * hspan;
  // Soft crescent bowing gently posteriorly at midline and sweeping anteriorly into minora wings.
  out.t_off = mid_w * 0.0020f * st_scale;
  // Smooth C2 vertical feathering down into vestibule/perineal transition at lateral tips.
  out.n_off = vest_base_n + (0.00008f + 0.00044f * mid_w - 0.00018f * smootherstep(0.60f, 1.0f, ax)) * st_scale;
  const float rt = std::max(0.00030f * st_scale, rh * (0.34f + 0.66f * mid_w));
  out.r_t = rt * 1.24f;
  out.r_n = rt * 0.78f;
  return out;
}

/// Evaluates an organically contoured, C2-feathered Perineal Body fibromuscular-cutaneous bridge
/// with delicate midline perineal raphe and feathered lateral/posterior margins (no boxy cushion!).
struct PerinealBodySample {
  float x_off = 0.0f;
  float y_lax = 0.0f;
  float n_top = 0.0f;
  float thick = 0.0f;
  float sat_blend_w = 0.0f;
  float ao_01 = 0.92f;
};

inline PerinealBodySample eval_perineal_body_sample(
    float uf, float vf, float vest_base_n, float parity_mod, float ger_p, float st_scale) noexcept {
  PerinealBodySample out{};
  const float u = clamp01(uf);
  const float sl = 2.0f * clamp01(vf) - 1.0f;
  const float ax = std::fabs(sl);
  const float s_u = std::max(0.0f, std::sin(kPi * u));
  // Smooth organic widening across mid-perineal body then tapering cleanly toward perianal junction.
  const float hw = (0.0125f + 0.0070f * std::pow(s_u, 0.85f) + 0.0020f * smootherstep(0.15f, 0.75f, u)) * st_scale;
  out.x_off = sl * hw;
  out.y_lax = -0.0021f * (ger_p + 0.35f * parity_mod) * s_u * st_scale;

  // Delicate organic midline perineal raphe + smooth C2 transverse dome fading seamlessly to 0 at edges.
  const float lat_fade = 1.0f - smootherstep(0.35f, 1.0f, ax);
  const float post_fade = 1.0f - smootherstep(0.58f, 1.0f, u);
  const float raphe = 0.00062f * std::exp(-std::pow(ax / 0.20f, 2.0f)) * s_u * st_scale;
  const float dome = 0.00125f * lat_fade * (0.35f + 0.65f * s_u) * st_scale;
  const float ant_join = vest_base_n * (1.0f - smootherstep(0.0f, 0.40f, u)) * (0.35f + 0.65f * lat_fade);
  const float edge_tuck = -0.00135f * (1.0f - lat_fade * post_fade) * st_scale;

  out.n_top = ant_join + dome + raphe + edge_tuck;
  // Taper thickness gently toward perimeter while staying strictly positive for clean watertight manifold.
  out.thick = (0.00135f + 0.00145f * lat_fade * (0.45f + 0.55f * s_u)) * st_scale;
  out.sat_blend_w = clamp01(std::max(smootherstep(0.32f, 0.94f, ax), smootherstep(0.48f, 0.96f, u)));
  out.ao_01 = std::clamp(0.952f - 0.036f * (1.0f - lat_fade) - 0.020f * u, 0.875f, 0.965f);
  return out;
}

/// Evaluates organic, bilaterally asymmetric, low-profile scalloped hymenal carunculae myrtiformes
/// profile [0.18..1.06] smoothly welded to the vestibular introital rim (zero detached petals!).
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
      { 0.20f, 0.50f, 0.56f},  // Left mid-lateral soft scallop
      { 0.98f, 0.48f, 0.52f},  // Left posterolateral scallop
      { 1.76f, 0.54f, 0.48f},  // Posterior-left soft continuous rim
      {-0.60f, 0.48f, 0.52f},  // Left anterolateral scallop
      { 2.58f, 0.50f, 0.58f},  // Right posterolateral scallop
      {-2.82f, 0.52f, 0.94f},  // Right mid-lateral fuller scallop (natural L/R asymmetry)
      {-2.00f, 0.48f, 0.50f},  // Right anterolateral scallop
  }};
  float val = 0.24f * (1.0f - 0.42f * parity_mod);
  for (const auto& lb : kLobules) {
    const float d = wrap_diff(ang, lb.center);
    const float w_eff = lb.width * (1.0f - 0.12f * parity_mod);
    val += lb.weight * std::exp(-(d * d) / (2.0f * w_eff * w_eff));
  }
  const float micro = 0.020f * std::sin(7.0f * ang + 0.45f) + 0.013f * std::cos(11.0f * ang - 0.82f);
  return std::clamp(val + micro, 0.18f, 1.06f);
}

}  // namespace bs::anatomy::perineal_sculpt

#endif  // BS_EDITION_FULL
