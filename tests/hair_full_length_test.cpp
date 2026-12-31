// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standalone Unit Test: Full-Length Hair Optical Marschner BSDF & Root-to-Tip Shading.
 *
 * Verifies:
 *   1. Strictly finite, non-negative, physically bounded outputs across u_along in [0, 1],
 *      adult ages 20 / 50 / 90y (plus 18 / 95y limits), and blonde / brunette / red / black / silver hair.
 *   2. Strict energy conservation (w_r + w_tt + w_trt + w_ms <= 1.0 per RGB channel) and dual-scattering
 *      interior lift preventing dark wet-clump shadows on dense blonde/auburn/silver hair.
 *   3. Cuticle tilt separation (alpha in [-3.5..-2.5] deg) shifting primary specular R lobe cleanly away
 *      from warmer secondary TRT highlight lobe.
 *   4. Monotonic root-to-tip sun-lightening, distal UV photo-oxidation (stronger on long vs short hair),
 *      soft follicular root depth, rising cuticle porosity/roughness, and enhanced distal TT transmission.
 *   5. Deterministic, bounded, non-zero stochastic per-strand highlight/lowlight variance & clump coherence.
 *   6. Biologically accurate salt-and-pepper strandwise graying transition across ages 20y -> 50y -> 90y
 *      plus integration with live `bs::anatomy::evaluate_hair_shader_uniforms` adult character presets.
 *   7. Feathered micro-tip optical tapering (`tip_opacity_factor`) smoothly fading to 0.0 over final 5-8%.
 *   8. Defensive NaN / +/-Inf / out-of-range bounds safety across all public entry points.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

#include "anatomy/hair_system.h"
#include "core/human_genotype.h"
#include "render/pathtracer/pt_hair_full_length.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[hair_full_length_test] FAIL: %s\n", msg);
    ++g_failures;
  }
}

bool finite_nonneg_v3(const bs::render::pt::V3& v, float max_val = 1.0e6f) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
         v.x >= 0.0f && v.y >= 0.0f && v.z >= 0.0f &&
         v.x <= max_val && v.y <= max_val && v.z <= max_val;
}

struct HairPhenotypeCase {
  const char* name;
  float eumelanin;
  float pheomelanin;
  float graying;
};

constexpr std::array<HairPhenotypeCase, 5> kPhenotypes = {{
    {"blonde",   0.07f, 0.16f, 0.00f},
    {"brunette", 0.45f, 0.18f, 0.00f},
    {"red",      0.06f, 0.80f, 0.00f},
    {"black",    0.92f, 0.05f, 0.00f},
    {"silver",   0.25f, 0.10f, 0.98f},
}};

void test_finite_bounds_sweep() {
  using namespace bs::render::pt;
  constexpr std::array<float, 11> kU = {
      0.0f, 0.05f, 0.12f, 0.16f, 0.30f, 0.55f, 0.75f, 0.90f, 0.95f, 0.98f, 1.0f};
  constexpr std::array<float, 5> kAges = {18.0f, 20.0f, 50.0f, 90.0f, 95.0f};
  constexpr std::array<float, 3> kLengths = {0.10f, 0.55f, 1.00f};

  int checked = 0;
  for (const auto& ph : kPhenotypes) {
    for (float age : kAges) {
      for (float len_f : kLengths) {
        for (uint32_t sid = 1u; sid <= 7u; ++sid) {
          for (float u : kU) {
            const auto prof = eval_hair_longitudinal_profile(
                u, sid * 17u, ph.eumelanin, ph.pheomelanin, ph.graying, age, len_f, 0.26f);
            expect(std::isfinite(prof.eff_eumelanin) && prof.eff_eumelanin >= 0.0f && prof.eff_eumelanin <= 1.0f,
                   "eff_eumelanin finite in [0, 1]");
            expect(std::isfinite(prof.eff_pheomelanin) && prof.eff_pheomelanin >= 0.0f && prof.eff_pheomelanin <= 1.0f,
                   "eff_pheomelanin finite in [0, 1]");
            expect(std::isfinite(prof.strand_silver_01) && prof.strand_silver_01 >= 0.0f && prof.strand_silver_01 <= 1.0f,
                   "strand_silver_01 finite in [0, 1]");
            expect(finite_nonneg_v3(prof.sigma_a, 10.0f), "sigma_a finite non-negative");
            expect(finite_nonneg_v3(prof.albedo, 1.0f), "albedo finite in [0, 1]");
            expect(finite_nonneg_v3(prof.tt_tint, 1.0f), "tt_tint finite in [0, 1]");
            expect(finite_nonneg_v3(prof.trt_tint, 1.0f), "trt_tint finite in [0, 1]");
            expect(std::isfinite(prof.root_depth_factor) && prof.root_depth_factor >= 0.70f && prof.root_depth_factor <= 1.0f,
                   "root_depth_factor finite in [0.70, 1.0]");
            expect(std::isfinite(prof.scalp_soft_ao) && prof.scalp_soft_ao >= 0.70f && prof.scalp_soft_ao <= 1.0f,
                   "scalp_soft_ao finite soft in [0.70, 1.0]");
            expect(std::isfinite(prof.uv_bleach_01) && prof.uv_bleach_01 >= 0.0f && prof.uv_bleach_01 <= 1.0f,
                   "uv_bleach_01 finite in [0, 1]");
            expect(std::isfinite(prof.cuticle_tilt_deg) &&
                       prof.cuticle_tilt_deg >= -3.501f && prof.cuticle_tilt_deg <= -2.499f,
                   "cuticle_tilt_deg strictly inside [-3.5, -2.5] deg");
            expect(std::isfinite(prof.beta_m) && prof.beta_m >= 0.14f && prof.beta_m <= 0.52f,
                   "beta_m finite in [0.14, 0.52]");
            expect(std::isfinite(prof.beta_n) && prof.beta_n >= 0.18f && prof.beta_n <= 0.62f,
                   "beta_n finite in [0.18, 0.62]");
            expect(std::isfinite(prof.porosity_01) && prof.porosity_01 >= 0.0f && prof.porosity_01 <= 1.0f,
                   "porosity_01 finite in [0, 1]");
            expect(std::isfinite(prof.tt_transmission_boost) &&
                       prof.tt_transmission_boost >= 1.0f && prof.tt_transmission_boost <= 1.50f,
                   "tt_transmission_boost finite in [1.0, 1.5]");
            expect(std::isfinite(prof.azimuthal_glint_mod) &&
                       prof.azimuthal_glint_mod >= 0.80f && prof.azimuthal_glint_mod <= 1.20f,
                   "azimuthal_glint_mod finite in [0.80, 1.20]");
            expect(std::isfinite(prof.tip_opacity) && prof.tip_opacity >= 0.0f && prof.tip_opacity <= 1.0f,
                   "tip_opacity finite in [0, 1]");
            ++checked;
          }
        }
      }
    }
  }
  std::printf("[hair_full_length_test] Finite/bounds sweep passed across %d profile evaluations.\n", checked);
}

void test_energy_conservation_and_dual_scattering() {
  using namespace bs::render::pt;
  constexpr std::array<float, 4> kCosTd = {0.20f, 0.50f, 0.80f, 1.00f};
  constexpr std::array<float, 5> kImpact = {-0.95f, -0.45f, 0.0f, 0.44f, 0.95f};
  constexpr std::array<float, 4> kDepth = {0.0f, 0.35f, 0.75f, 1.0f};
  constexpr std::array<float, 4> kU = {0.02f, 0.35f, 0.78f, 0.96f};

  float max_channel_sum = 0.0f;
  int evals = 0;

  for (const auto& ph : kPhenotypes) {
    for (float u : kU) {
      const auto prof = eval_hair_longitudinal_profile(
          u, 101u, ph.eumelanin, ph.pheomelanin, ph.graying, 24.0f, 0.90f, 0.25f);
      for (float ctd : kCosTd) {
        for (float h : kImpact) {
          for (float d : kDepth) {
            const auto mw = eval_hair_full_length_ms_weight(prof, ctd, h, d);
            expect(finite_nonneg_v3(mw.w_r, 1.0f), "w_r finite in [0, 1]");
            expect(finite_nonneg_v3(mw.w_tt, 1.0f), "w_tt finite in [0, 1]");
            expect(finite_nonneg_v3(mw.w_trt, 1.0f), "w_trt finite in [0, 1]");
            expect(finite_nonneg_v3(mw.w_ms, 1.0f), "w_ms finite in [0, 1]");
            expect(finite_nonneg_v3(mw.total, 1.0f), "total energy strictly <= 1.0");
            const float sum_r = mw.w_r.x + mw.w_tt.x + mw.w_trt.x + mw.w_ms.x;
            const float sum_g = mw.w_r.y + mw.w_tt.y + mw.w_trt.y + mw.w_ms.y;
            const float sum_b = mw.w_r.z + mw.w_tt.z + mw.w_trt.z + mw.w_ms.z;
            expect(sum_r <= 1.0f && sum_g <= 1.0f && sum_b <= 1.0f,
                   "R + TT + TRT + MS strictly <= 1.0 on all RGB channels");
            max_channel_sum = std::max(max_channel_sum, std::max({sum_r, sum_g, sum_b}));
            ++evals;
          }
        }
      }
    }
  }

  // Verify dual-scattering interior lift: dense blonde/silver interiors get strong warm/pearlescent MS,
  // while jet-black interiors stay dark velvety without chalky washout.
  const auto p_blonde = eval_hair_longitudinal_profile(0.50f, 42u, 0.07f, 0.16f, 0.0f, 22.0f, 0.85f);
  const auto p_red    = eval_hair_longitudinal_profile(0.50f, 42u, 0.06f, 0.80f, 0.0f, 23.0f, 0.85f);
  const auto p_black  = eval_hair_longitudinal_profile(0.50f, 42u, 0.92f, 0.05f, 0.0f, 21.0f, 0.85f);
  const auto p_silver = eval_hair_longitudinal_profile(0.50f, 42u, 0.25f, 0.10f, 0.99f, 70.0f, 0.60f);

  const auto ms_blonde_outer = eval_hair_full_length_ms_weight(p_blonde, 0.85f, 0.35f, 0.0f);
  const auto ms_blonde_inner = eval_hair_full_length_ms_weight(p_blonde, 0.85f, 0.35f, 0.85f);
  const auto ms_red_inner    = eval_hair_full_length_ms_weight(p_red, 0.85f, 0.35f, 0.85f);
  const auto ms_black_inner  = eval_hair_full_length_ms_weight(p_black, 0.85f, 0.35f, 0.85f);
  const auto ms_silver_inner = eval_hair_full_length_ms_weight(p_silver, 0.85f, 0.35f, 0.85f);

  expect(luminance3(ms_blonde_inner.w_ms) > luminance3(ms_blonde_outer.w_ms) + 0.05f,
         "Dense blonde interior canopy has significantly higher dual-scattering MS than isolated outer strand");
  expect(luminance3(ms_blonde_inner.w_ms) > 5.0f * luminance3(ms_black_inner.w_ms),
         "Blonde interior dual-scattering MS strongly exceeds jet-black MS (keeps dark hair velvety)");
  expect(luminance3(ms_silver_inner.w_ms) > luminance3(ms_blonde_inner.w_ms),
         "Silver interior dual-scattering MS is highest among phenotypes");
  expect(ms_red_inner.w_ms.x > ms_red_inner.w_ms.y && ms_red_inner.w_ms.y > ms_red_inner.w_ms.z,
         "Auburn/red interior dual-scattering preserves warm copper spectral ordering R > G > B");

  // Verify directional BSDF evaluation is finite, firefly-free, and separates R vs TRT longitudinal peaks
  const V3 fiber{0.0f, 1.0f, 0.0f};
  const V3 wo{0.0f, 0.0f, 1.0f};
  float peak_r_theta = 0.0f, peak_r_val = -1.0f;
  float peak_trt_theta = 0.0f, peak_trt_val = -1.0f;
  for (int i = -40; i <= 40; ++i) {
    const float theta_i = static_cast<float>(i) * (kPi / 180.0f) * 0.5f;  // [-20..+20] deg
    const V3 wi = norm3({0.0f, std::sin(theta_i), std::cos(theta_i)});
    const auto b = eval_hair_full_length_bsdf(p_blonde, fiber, wo, wi, 0.35f, 0.50f);
    expect(finite_nonneg_v3(b.total, 3.5f), "Directional BSDF strictly finite, non-negative, firefly-free");
    if (b.r_long > peak_r_val) { peak_r_val = b.r_long; peak_r_theta = theta_i; }
    if (b.trt_long > peak_trt_val) { peak_trt_val = b.trt_long; peak_trt_theta = theta_i; }
  }
  const float sep_deg = (peak_trt_theta - peak_r_theta) * (180.0f / kPi);
  expect(peak_r_theta < 0.0f && peak_trt_theta > 0.0f && sep_deg >= 10.0f,
         "Cuticle tilt cleanly separates primary R highlight toward root from secondary TRT toward tip");

  std::printf("[hair_full_length_test] Energy conservation passed (%d checks, max sum=%.4f <= 1.0, R/TRT sep=%.1f deg).\n",
              evals, max_channel_sum, sep_deg);
}

void test_monotonic_root_to_tip_lightening_and_porosity() {
  using namespace bs::render::pt;

  for (size_t pi = 0u; pi < 4u; ++pi) {  // blonde, brunette, red, black
    const auto& ph = kPhenotypes[pi];
    float prev_lum = -1.0f;
    float root_lum = 0.0f;
    float tip_lum = 0.0f;
    for (int s = 0; s <= 25; ++s) {
      const float u = static_cast<float>(s) / 25.0f;
      const auto prof = eval_hair_longitudinal_profile(
          u, 313u, ph.eumelanin, ph.pheomelanin, ph.graying, 23.0f, 1.0f, 0.26f);
      const float lum = luminance3(prof.albedo);
      if (s > 0) {
        expect(lum >= prev_lum - 1e-6f, "Long-hair root-to-tip reflectance luminance must be monotonically non-decreasing");
      }
      if (s == 0) root_lum = lum;
      if (s == 23) tip_lum = lum;  // u = 0.92 (full distal sun-bleached zone before micro-tip fade)
      prev_lum = lum;
    }
    expect(tip_lum > root_lum * 1.15f, "Long hair distal tips must exhibit clear sun-kissed lightening vs roots");
  }

  // Long hair vs short hair UV photo-oxidation contrast + cuticle porosity/TT halo rise toward distal tips
  const auto long_root = eval_hair_longitudinal_profile(0.02f, 77u, 0.14f, 0.18f, 0.0f, 22.0f, 1.00f);
  const auto long_mid  = eval_hair_longitudinal_profile(0.35f, 77u, 0.14f, 0.18f, 0.0f, 22.0f, 1.00f);
  const auto long_tip  = eval_hair_longitudinal_profile(0.92f, 77u, 0.14f, 0.18f, 0.0f, 22.0f, 1.00f);
  const auto short_tip = eval_hair_longitudinal_profile(0.92f, 77u, 0.14f, 0.18f, 0.0f, 22.0f, 0.08f);

  expect(long_root.root_depth_factor < 0.92f && long_mid.root_depth_factor > 0.99f,
         "Natural root depth darkens proximal u < 0.16 smoothly then reaches 1.0 in mid-shaft");
  expect(long_root.scalp_soft_ao >= 0.80f && long_root.scalp_soft_ao < 0.96f,
         "Scalp-proximity ambient shading stays gently soft (zero harsh dark wig seam)");
  expect(long_tip.uv_bleach_01 > short_tip.uv_bleach_01 * 2.0f,
         "Distal UV photo-oxidation is substantially stronger on long hair than short cropped hair");
  expect(luminance3(long_tip.albedo) > luminance3(short_tip.albedo),
         "Long hair distal tips lighten more than short hair distal tips");
  expect(long_tip.porosity_01 > long_mid.porosity_01 &&
             long_tip.beta_m > long_mid.beta_m &&
             long_tip.beta_n > long_mid.beta_n,
         "Distal weathered tips have higher cuticle porosity and slightly broader beta_m/beta_n roughness");
  expect(long_tip.tt_transmission_boost > long_mid.tt_transmission_boost + 0.15f,
         "Distal tips gain higher forward TT transmission boost for backlit sunlight halos");

  std::printf("[hair_full_length_test] Root-to-tip lightening/porosity passed (long tip/root=%.2fx, UV long=%.2f vs short=%.2f).\n",
              luminance3(long_tip.albedo) / std::max(1e-4f, luminance3(long_root.albedo)),
              long_tip.uv_bleach_01, short_tip.uv_bleach_01);
}

void test_stochastic_strand_variance_and_clump_coherence() {
  using namespace bs::render::pt;

  for (size_t pi = 0u; pi < 4u; ++pi) {
    const auto& ph = kPhenotypes[pi];
    constexpr uint32_t kN = 256u;
    double sum = 0.0, sum2 = 0.0;
    float min_lum = 1e9f, max_lum = -1e9f;
    for (uint32_t s = 0u; s < kN; ++s) {
      const auto p1 = eval_hair_longitudinal_profile(
          0.50f, s + 1000u, ph.eumelanin, ph.pheomelanin, ph.graying, 24.0f, 0.70f);
      const auto p2 = eval_hair_longitudinal_profile(
          0.50f, s + 1000u, ph.eumelanin, ph.pheomelanin, ph.graying, 24.0f, 0.70f);
      expect(p1.albedo.x == p2.albedo.x && p1.albedo.y == p2.albedo.y && p1.albedo.z == p2.albedo.z,
             "Per-strand profile evaluation must be strictly deterministic");
      const float lum = luminance3(p1.albedo);
      sum += lum;
      sum2 += static_cast<double>(lum) * static_cast<double>(lum);
      min_lum = std::min(min_lum, lum);
      max_lum = std::max(max_lum, lum);
    }
    const double mean = sum / static_cast<double>(kN);
    const double var = std::max(0.0, sum2 / static_cast<double>(kN) - mean * mean);
    const double std_dev = std::sqrt(var);
    const double cv = std_dev / std::max(1e-5, mean);
    expect(var > 1e-8 && cv > 0.03 && cv < 0.45,
           "Per-strand stochastic variance must be strictly > 0 and realistically bounded");
    expect(min_lum > 0.005f && max_lum < 0.95f,
           "Per-strand highlight/lowlight distribution stays inside physical reflectance bounds");
  }

  // Verify clump-level warmth coherence: strands within the same clump share clump_warmth_shift
  HairLongitudinalInput in_a{};
  in_a.u_along = 0.50f; in_a.strand_hash = 500u; in_a.clump_hash = 7777u;
  in_a.base_eumelanin = 0.09f; in_a.base_pheomelanin = 0.16f;
  HairLongitudinalInput in_b = in_a;
  in_b.strand_hash = 501u;  // Same clump_hash, different strand
  HairLongitudinalInput in_c = in_a;
  in_c.clump_hash = 8888u;  // Different clump
  const auto pa = eval_hair_longitudinal_profile(in_a);
  const auto pb = eval_hair_longitudinal_profile(in_b);
  const auto pc = eval_hair_longitudinal_profile(in_c);
  expect(pa.clump_warmth_shift == pb.clump_warmth_shift,
         "Strands sharing clump_hash exhibit coherent clump warmth shift");
  expect(pa.strand_tone_shift != pb.strand_tone_shift,
         "Distinct strands in the same clump still carry independent fine highlight/lowlight jitter");
  expect(pa.clump_warmth_shift != pc.clump_warmth_shift,
         "Distinct clumps exhibit distinct macro ribbon warmth shifts");

  std::printf("[hair_full_length_test] Per-strand stochastic variance & clump coherence passed.\n");
}

void test_salt_and_pepper_graying_and_presets() {
  using namespace bs::render::pt;

  constexpr uint32_t kStrands = 512u;
  auto count_silver = [&](float age_years, float base_gray, double& out_mean_lum) -> std::array<int, 3> {
    int pig = 0, mid = 0, sil = 0;
    double lsum = 0.0;
    for (uint32_t s = 0u; s < kStrands; ++s) {
      const auto p = eval_hair_longitudinal_profile(0.50f, s + 100u, 0.45f, 0.16f, base_gray, age_years, 0.60f);
      lsum += luminance3(p.albedo);
      if (p.strand_silver_01 < 0.10f) ++pig;
      else if (p.strand_silver_01 > 0.90f) ++sil;
      else ++mid;
    }
    out_mean_lum = lsum / static_cast<double>(kStrands);
    return {pig, mid, sil};
  };

  double lum20 = 0.0, lum50 = 0.0, lum90 = 0.0;
  const auto c20 = count_silver(20.0f, 0.0f, lum20);
  const auto c50 = count_silver(50.0f, 0.0f, lum50);
  const auto c90 = count_silver(90.0f, 0.0f, lum90);

  expect(c20[2] == 0 && c20[0] == static_cast<int>(kStrands),
         "Young 20y adult hair with base_graying=0 must have 0% silver strands");
  expect(c50[2] > 60 && c50[0] > 250 && c50[1] < 100,
         "Age 50y exhibits authentic salt-and-pepper mix (distinct pigmented + silver strands, not flat gray wash)");
  expect(c90[2] > 430, "Age 90y exhibits predominantly silver-white strands (>= 84%)");
  expect(lum20 < lum50 && lum50 < lum90,
         "Mean hair luminance rises monotonically with age graying (20y < 50y < 90y)");

  // Integration check with live bs::anatomy::evaluate_hair_shader_uniforms across iconic adult presets
  const std::array<bs::CharacterGenotypePreset, 5> kCast = {{
      bs::CharacterGenotypePreset::HannahMoeller,
      bs::CharacterGenotypePreset::SabineSova2,
      bs::CharacterGenotypePreset::KiraNeumann,
      bs::CharacterGenotypePreset::AnnaHartmann,
      bs::CharacterGenotypePreset::HeinrichEngelhardt,
  }};
  for (const auto cp : kCast) {
    const auto gt = bs::make_character_genotype_preset(cp);
    const auto hu = bs::anatomy::evaluate_hair_shader_uniforms(gt);
    bs::render::PtRenderOptions opt{};
    opt.age_years = static_cast<float>(gt.age_years);
    opt.hair = hu;
    HitInfo hit{};
    hit.hit = true;
    hit.pos = {0.04f, 1.62f, -0.02f};
    hit.n_geom = {0.0f, 0.0f, 1.0f};
    hit.n_shade = {0.0f, 0.0f, 1.0f};
    hit.fiber = norm3({0.1f, -0.95f, 0.25f});
    hit.ao = 0.72f;
    hit.mat_id = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairStrand);

    const auto prof = eval_hair_full_length_for_hit(hit, opt, 0.75f);
    expect(finite_nonneg_v3(prof.albedo, 1.0f), "Character preset hit profile albedo finite in [0, 1]");
    const auto mw = eval_hair_full_length_ms_weight(prof, 0.85f, 0.40f, 0.50f);
    expect(finite_nonneg_v3(mw.total, 1.0f), "Character preset hit MS weights energy-conserving <= 1.0");
  }

  std::printf("[hair_full_length_test] Salt-and-pepper aging passed (20y=%d/%u, 50y=%d/%u, 90y=%d/%u silver).\n",
              c20[2], kStrands, c50[2], kStrands, c90[2], kStrands);
}

void test_feathered_tip_opacity_tapering() {
  using namespace bs::render::pt;

  // Default 7% feather span: solid 1.0 up to u = 0.93, smooth C2 fade down to 0.0 at u = 1.0
  expect(tip_opacity_factor(0.0f) == 1.0f, "tip_opacity_factor(0.0) == 1.0");
  expect(tip_opacity_factor(0.50f) == 1.0f, "tip_opacity_factor(0.5) == 1.0");
  expect(tip_opacity_factor(0.92f) == 1.0f, "tip_opacity_factor(0.92) == 1.0");

  float prev = tip_opacity_factor(0.93f);
  expect(std::fabs(prev - 1.0f) < 1e-5f, "tip_opacity_factor begins tapering smoothly at 0.93");
  for (int i = 1; i <= 14; ++i) {
    const float u = 0.93f + 0.07f * (static_cast<float>(i) / 14.0f);
    const float op = tip_opacity_factor(u);
    expect(std::isfinite(op) && op >= 0.0f && op <= prev,
           "tip_opacity_factor must taper monotonically smoothly toward tip");
    prev = op;
  }
  const float mid_op = tip_opacity_factor(0.965f);
  expect(mid_op > 0.45f && mid_op < 0.55f, "tip_opacity_factor midpoint at 0.965 is smoothly centered (~0.5)");
  expect(tip_opacity_factor(1.0f) == 0.0f, "tip_opacity_factor(1.0) tapers cleanly to 0.0 soft edge");

  // Verify 5% and 8% boundary feather spans
  expect(tip_opacity_factor(0.94f, 0.05f) == 1.0f && tip_opacity_factor(0.975f, 0.05f) < 0.60f,
         "5% tip feather span operates cleanly");
  expect(tip_opacity_factor(0.91f, 0.08f) == 1.0f && tip_opacity_factor(0.94f, 0.08f) < 0.95f,
         "8% tip feather span operates cleanly");

  std::printf("[hair_full_length_test] Feathered micro-tip opacity tapering passed (mid=%.3f, end=%.3f).\n",
              mid_op, tip_opacity_factor(1.0f));
}

void test_nan_and_bounds_safety() {
  using namespace bs::render::pt;
  const float kNan = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();

  const std::array<float, 5> kBad = {kNan, kInf, -kInf, -100.0f, 100.0f};
  for (float bad : kBad) {
    HairLongitudinalInput in{};
    in.u_along = bad;
    in.strand_hash = 0xDEADBEEFu;
    in.base_eumelanin = bad;
    in.base_pheomelanin = bad;
    in.base_graying = bad;
    in.age_years = bad;
    in.hair_length_factor = bad;
    in.base_roughness = bad;
    in.base_albedo = {bad, bad, bad};
    in.scalp_ao = bad;

    const auto prof = eval_hair_longitudinal_profile(in);
    expect(finite_nonneg_v3(prof.albedo, 1.0f), "NaN/Inf profile albedo safely finite in [0, 1]");
    expect(finite_nonneg_v3(prof.sigma_a, 10.0f), "NaN/Inf profile sigma_a safely finite >= 0");
    expect(std::isfinite(prof.cuticle_tilt_deg) && prof.cuticle_tilt_deg >= -3.501f && prof.cuticle_tilt_deg <= -2.499f,
           "NaN/Inf profile cuticle_tilt_deg bounded");
    expect(std::isfinite(prof.tip_opacity) && prof.tip_opacity >= 0.0f && prof.tip_opacity <= 1.0f,
           "NaN/Inf profile tip_opacity bounded");

    const float op = tip_opacity_factor(bad, bad);
    expect(std::isfinite(op) && op >= 0.0f && op <= 1.0f, "NaN/Inf tip_opacity_factor bounded");

    const auto mw = eval_hair_full_length_ms_weight(prof, bad, bad, bad, bad);
    expect(finite_nonneg_v3(mw.total, 1.0f), "NaN/Inf MS weights strictly finite & <= 1.0");

    const auto bsdf = eval_hair_full_length_bsdf(prof, {bad, bad, bad}, {bad, 0.0f, bad}, {0.0f, bad, 1.0f}, bad, bad);
    expect(finite_nonneg_v3(bsdf.total, 3.5f), "NaN/Inf BSDF strictly finite & bounded");
  }

  // Verify apply_hair_full_length_surface_props leaves eyelashes/eyebrows untouched
  bs::render::PtRenderOptions opt{};
  HitInfo lash_hit{};
  lash_hit.ao = 0.12f;
  SurfaceProps lash_sp{};
  lash_sp.cls = BsdfClass::HairStrand;
  lash_sp.albedo = {0.012f, 0.010f, 0.010f};
  lash_sp.roughness = 0.24f;
  apply_hair_full_length_surface_props(lash_hit, opt, lash_sp, 0.90f);
  expect(lash_sp.albedo.x == 0.012f && lash_sp.roughness == 0.24f && lash_sp.transmission == 1.0f,
         "apply_hair_full_length_surface_props leaves dark eyelashes completely untouched with full opacity");

  std::printf("[hair_full_length_test] NaN / Inf / out-of-range safety passed.\n");
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Unit Test: Full-Length Hair Optical Marschner BSDF ===\n");
  test_finite_bounds_sweep();
  test_energy_conservation_and_dual_scattering();
  test_monotonic_root_to_tip_lightening_and_porosity();
  test_stochastic_strand_variance_and_clump_coherence();
  test_salt_and_pepper_graying_and_presets();
  test_feathered_tip_opacity_tapering();
  test_nan_and_bounds_safety();

  if (g_failures == 0) {
    std::printf("[PASS] All Full-Length Hair Optical Marschner BSDF checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
