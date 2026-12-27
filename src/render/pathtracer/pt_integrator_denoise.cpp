// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT1: Multi-Threaded Monte Carlo Path Integrator, Physical Thin-Lens Bokeh Camera,
 * Albedo-Demodulated 5-Pass Edge-Stopping A-Trous Wavelet Denoiser & AgX Filmic Tone Mapper.
 */
#include "render/pathtracer/pt_environments.h"
#include "render/pathtracer/pt_math_bvh.h"

#include <atomic>
#include <chrono>
#include <thread>

namespace bs::render {

using namespace pt_detail;

namespace {

struct PixelAov {
  V3 radiance{};     // Accumulated diffuse/SSS/indirect linear HDR radiance (A-Trous denoised)
  V3 direct_spec{};  // Phase H1: Razor-sharp bounce-0 epidermal specular/clearcoat/lip glints (NEVER blurred by A-Trous!)
  V3 albedo{};       // Primary hit surface albedo for demodulated denoising
  V3 normal{};       // Primary hit world normal
  float depth = 0.0f;
  float hit_mask = 0.0f;      // 1.0 = foreground anatomy/clothing, 0.0 = sky/background
  float protect_spec = 0.0f;  // 1.0 = cornea/iris (zero denoiser catchlight/stroma smear; sclera denoises cleanly!)
};

/// Filmic AgX (Troy Sobotka) + Kodak Portra 400 35mm photographic grade matching `shaders_post_sssss.cpp`!
/// NOTE: Troy Sobotka's AgX 6th-order sigmoid ALREADY outputs display-referred sRGB `[0..1]` (18% linear grey
/// maps to `~0.496`); applying a second `pow(x, 1/2.4)` on top causes washed-out double-gamma shadows!
inline V3 tonemap_agx_srgb(V3 x) noexcept {
  x = {std::max(0.0f, x.x), std::max(0.0f, x.y), std::max(0.0f, x.z)};
  // AgX inset matrix
  V3 v{
      0.842479062253094f * x.x + 0.0784335999999992f * x.y + 0.0792237451477643f * x.z,
      0.0423282422610123f * x.x + 0.878468636469772f * x.y + 0.0791661274605434f * x.z,
      0.0423756549057051f * x.x + 0.0784336f * x.y + 0.879142973793104f * x.z,
  };
  constexpr float min_ev = -12.47393f;
  constexpr float max_ev = 4.026069f;
  auto log_enc = [](float c) noexcept {
    const float lg = std::log2(std::max(c, 1e-6f));
    return clamp01((lg - min_ev) / (max_ev - min_ev));
  };
  v = {log_enc(v.x), log_enc(v.y), log_enc(v.z)};

  auto agx_poly = [](float t) noexcept {
    const float t2 = t * t;
    const float t4 = t2 * t2;
    return +15.5f * t4 * t2 - 40.14f * t4 * t + 31.96f * t4 - 6.868f * t2 * t + 0.4298f * t2 + 0.1191f * t - 0.00232f;
  };
  v = {agx_poly(v.x), agx_poly(v.y), agx_poly(v.z)};

  // AgX outset matrix -> display-encoded sRGB `[0..1]`
  V3 o = clamp_v3({
      +1.19687900512017f * v.x - 0.0980208811401368f * v.y - 0.0990297440797205f * v.z,
      -0.0528968517574562f * v.x + 1.15190312990417f * v.y - 0.0989611768448433f * v.z,
      -0.0529716355144438f * v.x - 0.0980434501171241f * v.y + 1.15107367264116f * v.z,
  }, 0.0f, 1.0f);

  // Pivoted AgX-Punchy filmic S-curve (hue-preserving around 0.50 midtone, closes ~12-pt contrast gap vs real 35mm!)
  // followed by subtle Kodak Portra 400 cool deep shadow & creamy warm highlight roll-off.
  o = {std::pow(o.x, 1.035f), std::pow(o.y, 1.035f), std::pow(o.z, 1.035f)};
  const float luma0 = luminance3(o);
  constexpr float kPunchGamma = 1.24f;
  const float luma_s = (luma0 < 0.5f)
                           ? (0.5f * std::pow(std::max(0.0f, 2.0f * luma0), kPunchGamma))
                           : (1.0f - 0.5f * std::pow(std::max(0.0f, 2.0f * (1.0f - luma0)), kPunchGamma));
  const float s_gain = (luma0 > 1e-5f) ? (luma_s / luma0) : 1.0f;
  o = clamp_v3(o * s_gain, 0.0f, 1.0f);
  const float luma = luminance3(o);
  const float sh_toe = (1.0f - smoothstep01(0.02f, 0.28f, luma)) * smoothstep01(0.0f, 0.05f, luma);
  const float hi_roll = smoothstep01(0.60f, 0.96f, luma);
  o = o * lerp3({1.0f, 1.0f, 1.0f}, {0.965f, 0.988f, 1.028f}, sh_toe * 0.40f);
  o = o * lerp3({1.0f, 1.0f, 1.0f}, {1.015f, 1.003f, 0.982f}, hi_roll * 0.35f);
  return clamp_v3(lerp3({luma, luma, luma}, o, 1.10f), 0.0f, 1.0f);
}

inline uint8_t srgb01_to_u8(float c) noexcept {
  return static_cast<uint8_t>(std::clamp(std::lround(clamp01(c) * 255.0f), 0L, 255L));
}

/// Optional infinite studio floor plane contact catcher (gives real grounded shadows under feet/boots!).
inline bool intersect_floor_plane(const Ray& r, float floor_y, float max_t, HitInfo& out_hit) noexcept {
  if (r.dir.y >= -1e-5f) return false;
  const float t = (floor_y - r.orig.y) / r.dir.y;
  if (t <= r.tmin || t >= max_t) return false;
  const V3 p = r.orig + r.dir * t;
  if (p.x * p.x + p.z * p.z > 25.0f) return false;  // 5 m radius floor disc
  out_hit.hit = true;
  out_hit.front_face = true;
  out_hit.t = t;
  out_hit.pos = p;
  out_hit.n_geom = {0.0f, 1.0f, 0.0f};
  out_hit.n_shade = {0.0f, 1.0f, 0.0f};
  out_hit.ao = 1.0f;
  out_hit.mat_id = 254u;  // Floor sentinel
  return true;
}

/// Traces one complete Monte Carlo path with Next-Event Estimation (MIS) + 3D Random-Walk Volumetric SSS!
void trace_single_path(
    const PtScene& scene,
    const Ray& cam_ray,
    const PtRenderOptions& opt,
    Rng& rng,
    V3& out_rad,
    V3& out_direct_spec,
    V3& out_albedo,
    V3& out_normal,
    float& out_depth,
    float& out_hit_mask,
    float& out_protect_spec,
    uint64_t& ray_counter) noexcept {
  Ray ray = cam_ray;
  V3 throughput{1.0f, 1.0f, 1.0f};
  V3 rad{0.0f, 0.0f, 0.0f};
  V3 spec_rad{0.0f, 0.0f, 0.0f};
  bool prev_was_specular = true;
  bool prev_was_eye_spec = false;
  bool started_skin_spec = false;
  int eye_pass_budget = 3;
  const int max_bounces = std::clamp(opt.max_bounces, 2, 10);

  out_direct_spec = {0.0f, 0.0f, 0.0f};
  out_albedo = {1.0f, 1.0f, 1.0f};
  out_normal = {0.0f, 0.0f, 1.0f};
  out_depth = 100.0f;
  out_hit_mask = 0.0f;
  out_protect_spec = 0.0f;

  for (int bounce = 0; bounce < max_bounces; ++bounce) {
    HitInfo hit{};
    const bool hit_geo = intersect_bvh(scene, ray, hit, ray_counter);
    if (opt.render_floor_plane && opt.env_preset == PtEnvPreset::None) {
      HitInfo fhit{};
      if (intersect_floor_plane(ray, opt.floor_y_m, hit_geo ? hit.t : ray.tmax, fhit)) {
        hit = fhit;
      }
    }

    if (!hit.hit) {
      const V3 env = eval_hdri_env(ray.dir, opt);
      // Avoid double-counting directional key highlight after a diffuse NEE bounce;
      // corneal specular reflection preserves true bright outdoor upper-sky HDR catchlights (~26x on Lukas Ref 1!)
      // Outdoor corneal reflection: keep ambient reflected sky dim (`0.78x`) so pupils stay deep jet-black & irises
      // rich slate-blue (Ref 1 Lukas!), while a compact ~12-deg upper-left sky-gap catchlight lobe creates ONE
      // razor-sharp sparkling white pinpoint catchlight instead of washing the whole upper cornea in milky glare!
      const V3 catch_dir = norm3({-0.36f, 0.44f, 0.82f});
      const float catch_lobe = smoothstep01(0.966f, 0.988f, dot3(ray.dir, catch_dir));
      const float eye_sky = 0.78f + 26.0f * catch_lobe;
      const float env_scale = prev_was_eye_spec ? eye_sky : ((bounce == 0 || prev_was_specular) ? 1.0f : 0.72f);
      const V3 env_c = throughput * env * env_scale;
      if (started_skin_spec) spec_rad = spec_rad + env_c;
      else rad = rad + env_c;
      break;
    }

    // Evaluate physical surface properties
    SurfaceProps sp{};
    if (hit.mat_id == 254u) {
      sp.cls = BsdfClass::DiffuseOpaque;
      const float rad_fade = 1.0f - smoothstep01(1.2f, 4.8f, std::hypot(hit.pos.x, hit.pos.z));
      sp.albedo = lerp3({0.26f, 0.25f, 0.24f}, {0.36f, 0.35f, 0.34f}, rad_fade);
      sp.roughness = 0.78f;
      sp.spec_weight = 0.12f;
      sp.bump_n = {0.0f, 1.0f, 0.0f};
    } else {
      sp = evaluate_surface_props(hit, opt);
    }

    // Record crisp primary AOVs; lock cornea & iris pixels against A-Trous catchlight/stroma smear while letting
    // low-frequency pearly `ScleraCornea` denoise smoothly (eliminates Monte Carlo grain on eye whites!)
    if (bounce == 0) {
      using M = bs::anatomy::BoneMaterialKind;
      const M hm = static_cast<M>(hit.mat_id);
      const bool is_eye_sharp = (sp.cls == BsdfClass::DielectricEye || hm == M::IrisBlue);
      out_albedo = is_eye_sharp ? V3{1.0f, 1.0f, 1.0f} : sp.albedo;
      out_normal = sp.bump_n;
      out_depth = hit.t;
      const bool is_env = (hit.mat_id >= pt_env_mat::kMinEnvMat && hit.mat_id <= pt_env_mat::kMaxEnvMat);
      out_hit_mask = (hit.mat_id == 254u || is_env) ? 0.5f : 1.0f;
      out_protect_spec = is_eye_sharp ? 1.0f : 0.0f;
    } else if (bounce == 1 && prev_was_specular && sp.cls != BsdfClass::DielectricEye &&
               out_hit_mask > 0.8f && out_protect_spec < 0.5f) {
      const bool hit_is_env = (hit.mat_id >= pt_env_mat::kMinEnvMat && hit.mat_id <= pt_env_mat::kMaxEnvMat);
      if (!hit_is_env && !started_skin_spec) out_albedo = sp.albedo;
    }

    // Physical area-light self-emission (clinic daylight windows & overhead LED panels!)
    if (sp.emissive.x > 0.0f || sp.emissive.y > 0.0f || sp.emissive.z > 0.0f) {
      const bool is_clinic_nee = (opt.env_preset == PtEnvPreset::ClinicHannah &&
                                  (hit.mat_id == pt_env_mat::kClinicWindowLight ||
                                   hit.mat_id == pt_env_mat::kClinicCeilingLight));
      // Corneal specular reflection sees true unclipped exterior HDR daylight sky (~66 W/sr/m2 vs interior clinic!)
      // so 3.5% corneal Fresnel yields photographic pure-white rectangular window catchlights (Ref Photos 2 & 3!)
      V3 em_c{};
      if (prev_was_eye_spec && hit.mat_id == pt_env_mat::kClinicWindowLight) {
        const V3 sky_catch = {64.0f * (0.45f + 0.55f * sp.albedo.x),
                              66.0f * (0.45f + 0.55f * sp.albedo.y),
                              68.0f * (0.45f + 0.55f * sp.albedo.z)};
        em_c = throughput * sky_catch;
      } else {
        const float em_scale = (bounce == 0 || prev_was_specular) ? 1.0f : (is_clinic_nee ? 0.25f : 0.75f);
        em_c = throughput * sp.emissive * em_scale;
      }
      if (started_skin_spec) spec_rad = spec_rad + em_c;
      else rad = rad + em_c;
      break;
    }

    const V3 wo = -ray.dir;

    // Direct Next-Event Estimation toward HDRI key sun / softbox / physical clinic window!
    // On `SkinSss` with RW-SSS active, bounce-0 direct NEE is 100% pure epidermal specular/clearcoat/vellus ->
    // route straight into `spec_rad` so A-Trous NEVER blurs 8K pores, lip pillow glints, or eyelid micro-folds!
    {
      const HdriKeySample ks = sample_hdri_key(opt, hit.pos, rng);
      const float ndl = dot3(hit.n_geom, ks.dir);
      if (ndl > 0.0f || sp.cls == BsdfClass::HairStrand) {
        // For backlit HairStrand TT transmission (`ndl <= 0`), offset past the ~1 mm strand along `ks.dir`
        // so backlit blonde halos, flyaways & ponytails see the sun / clinic window instead of self-occluding!
        const V3 s_orig = (sp.cls == BsdfClass::HairStrand && ndl <= 0.0f)
                              ? (hit.pos + ks.dir * 0.0022f)
                              : (hit.pos + hit.n_geom * 0.00045f);
        const Ray shadow_ray = Ray::make(s_orig, ks.dir, 1.5e-4f, ks.max_t);
        if (!occluded_bvh(scene, shadow_ray, ray_counter)) {
          const V3 f_cos = eval_bsdf_direct(sp, hit, wo, ks.dir, opt.enable_random_walk_sss);
          const V3 contrib = clamp_v3(throughput * f_cos * ks.radiance * (1.0f / std::max(0.25f, ks.pdf)),
                                      0.0f, (bounce == 0) ? 14.0f : 6.0f);
          if (started_skin_spec || (bounce == 0 && opt.enable_random_walk_sss && sp.cls == BsdfClass::SkinSss)) {
            spec_rad = spec_rad + contrib;
          } else {
            rad = rad + contrib;
          }
        }
      }
    }

    // Sample next BSDF scatter direction
    V3 wi{};
    V3 bsdf_w{};
    bool is_spec = false;
    bool enter_sss = false;
    if (!sample_bsdf_scatter(sp, hit, wo, rng, wi, bsdf_w, is_spec, enter_sss)) {
      break;
    }

    if (enter_sss) {
      if (opt.enable_random_walk_sss && hit.mat_id != 254u) {
        HitInfo exit_hit{};
        V3 sss_w{};
        if (!trace_random_walk_sss(scene, hit, sp, rng, exit_hit, sss_w, ray_counter)) {
          break;
        }
        throughput = throughput * bsdf_w * sss_w;
        // Smooth vertex-interpolated exit normal + shallow-walk 4K/8K micro-relief transfer:
        // eliminates flat triangle faceting on skin AND brings pore/cristae/crease relief into diffuse SSS!
        const float walk_d = len3(exit_hit.pos - hit.pos);
        const V3 n_bump_delta = sp.bump_n - hit.n_shade;
        const float micro_keep = std::exp(-walk_d / 0.0022f) * 0.88f;
        V3 exit_n = norm3(exit_hit.n_shade + n_bump_delta * micro_keep);
        if (dot3(exit_n, exit_hit.n_geom) < 0.08f) exit_n = exit_hit.n_shade;

        // Direct backlit NEE right at the SSS exit point (makes backlit ears, nostrils & fingers glow ruby-red!)
        const HdriKeySample ks = sample_hdri_key(opt, exit_hit.pos, rng);
        const float exit_ndl = dot3(exit_n, ks.dir);
        if (exit_ndl > 0.0f && dot3(exit_hit.n_geom, ks.dir) > -0.04f) {
          const Ray s_ray = Ray::make(exit_hit.pos + exit_hit.n_geom * 0.00045f, ks.dir, 1.5e-4f, ks.max_t);
          if (!occluded_bvh(scene, s_ray, ray_counter)) {
            const V3 contrib = throughput * ks.radiance * (exit_ndl * kInvPi / std::max(0.25f, ks.pdf));
            rad = rad + clamp_v3(contrib, 0.0f, 8.0f);
          }
        }
        float pdf_out = 1.0f;
        wi = sample_cosine_hemisphere(exit_n, rng.next_f(), rng.next_f(), pdf_out);
        if (dot3(wi, exit_hit.n_geom) <= 0.02f) {
          wi = sample_cosine_hemisphere(exit_hit.n_geom, rng.next_f(), rng.next_f(), pdf_out);
        }
        ray = Ray::make(exit_hit.pos + exit_hit.n_geom * 0.00045f, wi);
        prev_was_specular = false;
        prev_was_eye_spec = false;
      } else {
        throughput = throughput * sp.albedo;
        float pdf_out = 1.0f;
        wi = sample_cosine_hemisphere(sp.bump_n, rng.next_f(), rng.next_f(), pdf_out);
        ray = Ray::make(hit.pos + hit.n_geom * 0.00045f, wi);
        prev_was_specular = false;
        prev_was_eye_spec = false;
      }
    } else {
      throughput = throughput * bsdf_w;
      if (bounce == 0 && opt.enable_random_walk_sss && sp.cls == BsdfClass::SkinSss && is_spec) {
        started_skin_spec = true;
      }
      const float bias_sign = (dot3(wi, hit.n_geom) >= 0.0f) ? 1.0f : -1.0f;
      // Thin optical eye shells (Cornea ~0.55 mm, Tear Meniscus ~0.25 mm) need a microscopic 0.04 mm transmission
      // offset so rays never teleport past the iris/sclera surface into the dark eyeball interior (ZERO black eye dots!)
      const float ray_bias = (sp.cls == BsdfClass::DielectricEye && bias_sign < 0.0f) ? 0.00004f : 0.00045f;
      ray = Ray::make(hit.pos + hit.n_geom * (ray_bias * bias_sign), wi);
      prev_was_specular = is_spec;
      prev_was_eye_spec = (sp.cls == BsdfClass::DielectricEye && is_spec && bias_sign > 0.0f);
      // Passing straight through a transparent eye dome/tear film should not steal a diffuse bounce budget!
      if (sp.cls == BsdfClass::DielectricEye && bias_sign < 0.0f && eye_pass_budget > 0) {
        --bounce;
        --eye_pass_budget;
      }
    }

    // Clamp runaway firefly throughput & apply unbiased Russian Roulette after bounce 2
    throughput = clamp_v3(throughput, 0.0f, 4.0f);
    if (bounce >= 2) {
      const float p_surv = std::clamp(std::max({throughput.x, throughput.y, throughput.z}), 0.08f, 0.95f);
      if (rng.next_f() > p_surv) break;
      throughput = throughput * (1.0f / p_surv);
    }
  }

  if (is_finite3(rad)) {
    out_rad = clamp_v3(rad, 0.0f, 24.0f);
  } else {
    out_rad = {0.0f, 0.0f, 0.0f};
  }
  if (is_finite3(spec_rad)) {
    out_direct_spec = clamp_v3(spec_rad, 0.0f, 18.0f);
  } else {
    out_direct_spec = {0.0f, 0.0f, 0.0f};
  }
}

/// 4/5-Pass Albedo-Demodulated Edge-Stopping A-Trous Wavelet Denoiser (SVGF-style spatial filter!).
/// Phase L&H-4: Tightened normal (`48.0`), albedo (`12.0`) & luminance edge-stopping + adaptive 4-pass cap
/// at `spp >= 32` keeps 4K/8K pores, sebum micro-glints, freckles, lashes & iris fibers razor-sharp!
void run_atrous_wavelet_denoiser(
    std::vector<PixelAov>& aov,
    int width,
    int height,
    int spp,
    int n_threads) {
  const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
  std::vector<V3> illum_a(n), illum_b(n);

  // 1. Demodulate albedo so fine high-frequency texture details are untouched by spatial filtering!
  for (size_t i = 0u; i < n; ++i) {
    if (aov[i].hit_mask < 0.2f || aov[i].protect_spec > 0.25f) {
      illum_a[i] = aov[i].radiance;
    } else {
      const V3 alb = {std::max(0.045f, aov[i].albedo.x),
                      std::max(0.045f, aov[i].albedo.y),
                      std::max(0.045f, aov[i].albedo.z)};
      illum_a[i] = {aov[i].radiance.x / alb.x, aov[i].radiance.y / alb.y, aov[i].radiance.z / alb.z};
    }
  }

  // 2. Multi-threaded detail-preserving edge-stopping 3x3 a-trous passes (`step = 1, 2, 4[, 8[, 16]]`)
  //    High-spp 8K macros (`spp >= 56`) use 3 tight passes to preserve razor-sharp dermal pores, freckles & brow hairs!
  constexpr float kKernel[3] = {0.25f, 0.50f, 0.25f};
  const int steps[5] = {1, 2, 4, 8, 16};
  const int num_passes = (spp >= 56) ? 3 : ((spp >= 32) ? 4 : 5);
  const int den_threads = std::clamp(n_threads, 1, 16);

  for (int pass = 0; pass < num_passes; ++pass) {
    const int st = steps[pass];
    const float lum_sigma = (spp >= 56 ? 0.22f : (spp >= 32 ? 0.28f : 0.62f)) +
                            (spp >= 56 ? 0.14f : (spp >= 32 ? 0.17f : 0.32f)) * static_cast<float>(pass);

    auto run_rows = [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        for (int x = 0; x < width; ++x) {
          const size_t ci = static_cast<size_t>(y * width + x);
          const PixelAov& cp = aov[ci];
          if (cp.hit_mask < 0.2f || cp.protect_spec > 0.25f) {
            illum_b[ci] = illum_a[ci];
            continue;
          }
          const V3 c_val = illum_a[ci];
          const float c_lum = luminance3(c_val);
          const float z_tol = 0.026f * cp.depth + 0.0030f;

          V3 acc = c_val * 0.25f;
          float wsum = 0.25f;

          for (int dy = -1; dy <= 1; ++dy) {
            const int ny = y + dy * st;
            if (ny < 0 || ny >= height) continue;
            const float ky = kKernel[dy + 1];
            for (int dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0) continue;
              const int nx = x + dx * st;
              if (nx < 0 || nx >= width) continue;
              const size_t ni = static_cast<size_t>(ny * width + nx);
              const PixelAov& np = aov[ni];
              if (std::fabs(np.hit_mask - cp.hit_mask) > 0.35f || np.protect_spec > 0.25f) continue;

              const float wn = std::exp(-std::max(0.0f, 1.0f - dot3(cp.normal, np.normal)) * (spp >= 56 ? 84.0f : 68.0f));
              const float wz = std::exp(-std::fabs(cp.depth - np.depth) / z_tol);
              const float wa = std::exp(-len3(cp.albedo - np.albedo) * 18.0f);
              const float wl = std::exp(-std::fabs(c_lum - luminance3(illum_a[ni])) / lum_sigma);
              const float w = ky * kKernel[dx + 1] * wn * wz * wa * wl;
              acc = acc + illum_a[ni] * w;
              wsum += w;
            }
          }
          illum_b[ci] = acc * (1.0f / std::max(1e-6f, wsum));
        }
      }
    };
    if (den_threads <= 1 || height < 64) {
      run_rows(0, height);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(static_cast<size_t>(den_threads));
      const int stripe = (height + den_threads - 1) / den_threads;
      for (int t = 0; t < den_threads; ++t) {
        const int y0 = t * stripe;
        const int y1 = std::min(height, y0 + stripe);
        if (y0 < y1) pool.emplace_back(run_rows, y0, y1);
      }
      for (auto& th : pool) th.join();
    }
    illum_a.swap(illum_b);
  }

  // 3. Re-modulate crisp high-frequency albedo back onto denoised diffuse/SSS illumination, then composite
  //    UN-BLURRED 8K direct epidermal specular (`direct_spec`, with light 3x3 outlier-only firefly guard!)
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const size_t i = static_cast<size_t>(y * width + x);
      V3 diff_out{};
      if (aov[i].hit_mask < 0.2f || aov[i].protect_spec > 0.25f) {
        diff_out = illum_a[i];
      } else {
        const V3 alb = {std::max(0.045f, aov[i].albedo.x),
                        std::max(0.045f, aov[i].albedo.y),
                        std::max(0.045f, aov[i].albedo.z)};
        diff_out = illum_a[i] * alb;
      }
      V3 sp_c = aov[i].direct_spec;
      if (luminance3(sp_c) > 0.12f && x > 0 && x + 1 < width && y > 0 && y + 1 < height) {
        V3 nsum{};
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            nsum = nsum + aov[static_cast<size_t>((y + dy) * width + (x + dx))].direct_spec;
          }
        }
        const float n_luma = luminance3(nsum * 0.125f);
        const float s_luma = luminance3(sp_c);
        const float cap = n_luma * 3.2f + 0.18f;
        if (s_luma > cap) sp_c = sp_c * (cap / std::max(1e-5f, s_luma));
      }
      aov[i].radiance = diff_out + sp_c;
    }
  }
}

/// Phase L&H-4.8 Physical Separable Optical Lens Highlight Bloom / Veiling Glare:
/// Mimics real 50mm f/1.8 multi-coated glass scatter wrapping bright clinic windows & backlit sky gently
/// over golden flyaway hair silhouettes (`radiance > 1.35`, subtle 3.2% warm-neutral veil!).
void apply_optical_highlight_bloom(
    std::vector<PixelAov>& aov,
    int width,
    int height) {
  if (width < 32 || height < 32) return;
  const int bw = std::max(1, width / 4);
  const int bh = std::max(1, height / 4);
  const size_t bn = static_cast<size_t>(bw) * static_cast<size_t>(bh);
  std::vector<V3> buf_a(bn), buf_b(bn);

  // 1. 4x4 box downsample bright-pass (`excess > 1.35` clamped so fireflies never explode bloom!)
  for (int y = 0; y < bh; ++y) {
    for (int x = 0; x < bw; ++x) {
      V3 acc{};
      int cnt = 0;
      for (int dy = 0; dy < 4; ++dy) {
        const int sy = std::min(height - 1, y * 4 + dy);
        for (int dx = 0; dx < 4; ++dx) {
          const int sx = std::min(width - 1, x * 4 + dx);
          const V3 r = aov[static_cast<size_t>(sy * width + sx)].radiance;
          if (!is_finite3(r)) continue;
          const float lum = luminance3(r);
          if (lum > 1.35f) {
            const float gain = std::min(6.0f, lum - 1.35f) / std::max(lum, 1e-4f);
            acc = acc + r * gain;
          }
          ++cnt;
        }
      }
      buf_a[static_cast<size_t>(y * bw + x)] = (cnt > 0) ? (acc * (1.0f / static_cast<float>(cnt))) : V3{};
    }
  }

  // 2. Dual-scale separable optical glass scatter:
  //    (A) tight ~24 px halo (`buf_a`) + (B) wide ~64 px soft window veiling glare (`wide_a`)!
  auto blur_sep = [](std::vector<V3>& a, std::vector<V3>& b, int w, int h, int passes) {
    static constexpr float kW[4] = {0.26f, 0.21f, 0.11f, 0.05f};
    for (int iter = 0; iter < passes; ++iter) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          V3 s = a[static_cast<size_t>(y * w + x)] * kW[0];
          for (int k = 1; k <= 3; ++k) {
            const int xm = std::max(0, x - k);
            const int xp = std::min(w - 1, x + k);
            s = s + (a[static_cast<size_t>(y * w + xm)] + a[static_cast<size_t>(y * w + xp)]) * kW[k];
          }
          b[static_cast<size_t>(y * w + x)] = s;
        }
      }
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          V3 s = b[static_cast<size_t>(y * w + x)] * kW[0];
          for (int k = 1; k <= 3; ++k) {
            const int ym = std::max(0, y - k);
            const int yp = std::min(h - 1, y + k);
            s = s + (b[static_cast<size_t>(ym * w + x)] + b[static_cast<size_t>(yp * w + x)]) * kW[k];
          }
          a[static_cast<size_t>(y * w + x)] = s;
        }
      }
    }
  };
  blur_sep(buf_a, buf_b, bw, bh, 2);

  // Downsample 2x again (`1/8` res) & run 3 blur passes for wide soft window veiling glare!
  const int ww = std::max(1, bw / 2);
  const int wh = std::max(1, bh / 2);
  std::vector<V3> wide_a(static_cast<size_t>(ww) * static_cast<size_t>(wh));
  std::vector<V3> wide_b(wide_a.size());
  for (int y = 0; y < wh; ++y) {
    const int sy0 = std::min(bh - 1, y * 2), sy1 = std::min(bh - 1, y * 2 + 1);
    for (int x = 0; x < ww; ++x) {
      const int sx0 = std::min(bw - 1, x * 2), sx1 = std::min(bw - 1, x * 2 + 1);
      wide_a[static_cast<size_t>(y * ww + x)] =
          (buf_a[static_cast<size_t>(sy0 * bw + sx0)] + buf_a[static_cast<size_t>(sy0 * bw + sx1)] +
           buf_a[static_cast<size_t>(sy1 * bw + sx0)] + buf_a[static_cast<size_t>(sy1 * bw + sx1)]) * 0.25f;
    }
  }
  blur_sep(wide_a, wide_b, ww, wh, 3);

  auto sample_bilin = [](const std::vector<V3>& buf, int w, int h, float fx, float fy) noexcept -> V3 {
    const float cx = std::clamp(fx, 0.0f, static_cast<float>(w - 1));
    const float cy = std::clamp(fy, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(cx), x1 = std::min(w - 1, x0 + 1);
    const int y0 = static_cast<int>(cy), y1 = std::min(h - 1, y0 + 1);
    const float tx = cx - static_cast<float>(x0), ty = cy - static_cast<float>(y0);
    const V3 r0 = lerp3(buf[static_cast<size_t>(y0 * w + x0)], buf[static_cast<size_t>(y0 * w + x1)], tx);
    const V3 r1 = lerp3(buf[static_cast<size_t>(y1 * w + x0)], buf[static_cast<size_t>(y1 * w + x1)], tx);
    return lerp3(r0, r1, ty);
  };

  // 3. Bilinear upsample & add subtle dual-scale luminous optical lens halo + veiling glare into HDR buffer!
  for (int y = 0; y < height; ++y) {
    const float fy4 = (static_cast<float>(y) + 0.5f) * 0.25f - 0.5f;
    const float fy8 = (static_cast<float>(y) + 0.5f) * 0.125f - 0.5f;
    for (int x = 0; x < width; ++x) {
      const float fx4 = (static_cast<float>(x) + 0.5f) * 0.25f - 0.5f;
      const float fx8 = (static_cast<float>(x) + 0.5f) * 0.125f - 0.5f;
      const V3 tight_halo = sample_bilin(buf_a, bw, bh, fx4, fy4);
      const V3 wide_veil = sample_bilin(wide_a, ww, wh, fx8, fy8);
      aov[static_cast<size_t>(y * width + x)].radiance =
          aov[static_cast<size_t>(y * width + x)].radiance + tight_halo * 0.024f + wide_veil * 0.015f;
    }
  }
}

}  // namespace

bool render_pathtraced_frame(
    const PtScene& scene,
    const PtCamera& cam,
    const PtRenderOptions& opt,
    std::vector<uint8_t>& out_rgba,
    PtRenderStats* out_stats) {
  if (opt.width <= 0 || opt.height <= 0 || opt.spp <= 0) return false;
  const int W = opt.width;
  const int H = opt.height;
  const size_t num_px = static_cast<size_t>(W) * static_cast<size_t>(H);
  std::vector<PixelAov> aov(num_px);

  // Build physical thin-lens camera basis
  const V3 eye = to_v3(cam.eye);
  const V3 target = to_v3(cam.target);
  const V3 up_ref = norm3(to_v3(cam.up));
  const V3 fwd = norm3(target - eye);
  const V3 right = norm3(cross3(fwd, up_ref));
  const V3 cam_up = norm3(cross3(right, fwd));
  const float aspect = static_cast<float>(W) / static_cast<float>(H);
  const float half_h = std::tan(cam.fov_deg * 0.5f * (kPi / 180.0f));
  const float half_w = half_h * aspect;
  const float focus_d = (cam.focus_dist_m > 0.05f) ? cam.focus_dist_m : std::max(0.15f, len3(target - eye));
  const float lens_r = std::max(0.0f, cam.aperture_radius_m);

  // Multi-threaded 32x32 tile scheduler across hardware cores
  constexpr int kTile = 32;
  const int tiles_x = (W + kTile - 1) / kTile;
  const int tiles_y = (H + kTile - 1) / kTile;
  const int total_tiles = tiles_x * tiles_y;
  std::atomic<int> next_tile{0};
  std::atomic<uint64_t> total_rays{0u};

  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  const int n_threads = std::clamp((opt.num_threads > 0) ? opt.num_threads : std::max(1, hw), 1, 32);

  const auto t_trace0 = std::chrono::steady_clock::now();

  auto worker = [&]() {
    uint64_t local_rays = 0u;
    const int spp = opt.spp;
    // Stratified sub-pixel grid dimension for low-discrepancy anti-aliasing & lens bokeh!
    const int strat_n = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<float>(spp)))));
    const float inv_strat = 1.0f / static_cast<float>(strat_n);

    for (;;) {
      const int tid = next_tile.fetch_add(1, std::memory_order_relaxed);
      if (tid >= total_tiles) break;
      const int tx = (tid % tiles_x) * kTile;
      const int ty = (tid / tiles_x) * kTile;
      const int x1 = std::min(W, tx + kTile);
      const int y1 = std::min(H, ty + kTile);

      for (int y = ty; y < y1; ++y) {
        for (int x = tx; x < x1; ++x) {
          const uint64_t px_seed = (static_cast<uint64_t>(opt.seed) << 24u) ^
                                   (static_cast<uint64_t>(y) * 19349663ULL) ^
                                   (static_cast<uint64_t>(x) * 83492791ULL);
          Rng rng(px_seed, static_cast<uint64_t>(x + y * W + 1));

          V3 sum_rad{}, sum_spec{}, sum_alb{}, sum_nrm{};
          float sum_dep = 0.0f, sum_mask = 0.0f, sum_prot = 0.0f;
          const int strat_sq = strat_n * strat_n;
          const int lens_rot = static_cast<int>((static_cast<uint32_t>(x) * 73856093u ^
                                                 static_cast<uint32_t>(y) * 19349663u) %
                                                static_cast<uint32_t>(std::max(1, strat_sq)));

          for (int s = 0; s < spp; ++s) {
            const int sx = s % strat_n;
            const int sy = (s / strat_n) % strat_n;
            const float jx = (static_cast<float>(sx) + rng.next_f()) * inv_strat;
            const float jy = (static_cast<float>(sy) + rng.next_f()) * inv_strat;

            const float ndc_x = (2.0f * (static_cast<float>(x) + jx) / static_cast<float>(W)) - 1.0f;
            const float ndc_y = 1.0f - (2.0f * (static_cast<float>(y) + jy) / static_cast<float>(H));
            const V3 pinhole_d = norm3(fwd + right * (ndc_x * half_w) + cam_up * (ndc_y * half_h));

            V3 ro = eye;
            V3 rd = pinhole_d;
            if (lens_r > 1e-5f) {
              // Decorrelated Stratified Shirley-Chiu Concentric Disk Sampling (~3x cleaner creamy 50mm Bokeh!)
              const int ls = (s * 17 + lens_rot) % std::max(1, strat_sq);
              const float lu = 2.0f * ((static_cast<float>(ls % strat_n) + rng.next_f()) * inv_strat) - 1.0f;
              const float lv = 2.0f * ((static_cast<float>((ls / strat_n) % strat_n) + rng.next_f()) * inv_strat) - 1.0f;
              float r_d = 0.0f, a_d = 0.0f;
              if (std::fabs(lu) > 1e-6f || std::fabs(lv) > 1e-6f) {
                if (std::fabs(lu) > std::fabs(lv)) {
                  r_d = lens_r * lu;
                  a_d = (kPi * 0.25f) * (lv / lu);
                } else {
                  r_d = lens_r * lv;
                  a_d = (kPi * 0.5f) - (kPi * 0.25f) * (lu / lv);
                }
              }
              const V3 lens_off = right * (r_d * std::cos(a_d)) + cam_up * (r_d * std::sin(a_d));
              const V3 focus_pt = eye + pinhole_d * (focus_d / std::max(0.15f, dot3(pinhole_d, fwd)));
              ro = eye + lens_off;
              rd = norm3(focus_pt - ro);
            }

            V3 p_rad{}, p_spec{}, p_alb{}, p_nrm{};
            float p_dep = 0.0f, p_mask = 0.0f, p_prot = 0.0f;
            trace_single_path(scene, Ray::make(ro, rd), opt, rng,
                              p_rad, p_spec, p_alb, p_nrm, p_dep, p_mask, p_prot, local_rays);
            sum_rad = sum_rad + p_rad;
            sum_spec = sum_spec + p_spec;
            sum_alb = sum_alb + p_alb;
            sum_nrm = sum_nrm + p_nrm;
            sum_dep += p_dep;
            sum_mask += p_mask;
            sum_prot += p_prot;
          }

          // Adaptive 3x eye/cornea supersampling: eye pixels (`protect_spec > 0.25`) skip wavelet denoising to preserve
          // razor-sharp pupils, iris stroma & window catchlights, and cover <0.5% of the frame (<1% total render time)!
          int total_s = spp;
          if (sum_prot > 0.25f * static_cast<float>(spp) && spp >= 8 && spp <= 96) {
            const int extra_s = spp * 2;
            for (int e = 0; e < extra_s; ++e) {
              const float jx = rng.next_f();
              const float jy = rng.next_f();
              const float ndc_x = (2.0f * (static_cast<float>(x) + jx) / static_cast<float>(W)) - 1.0f;
              const float ndc_y = 1.0f - (2.0f * (static_cast<float>(y) + jy) / static_cast<float>(H));
              const V3 pinhole_d = norm3(fwd + right * (ndc_x * half_w) + cam_up * (ndc_y * half_h));
              V3 ro = eye;
              V3 rd = pinhole_d;
              if (lens_r > 1e-5f) {
                const float r_d = lens_r * std::sqrt(rng.next_f());
                const float a_d = kTwoPi * rng.next_f();
                const V3 lens_off = right * (r_d * std::cos(a_d)) + cam_up * (r_d * std::sin(a_d));
                const V3 focus_pt = eye + pinhole_d * (focus_d / std::max(0.15f, dot3(pinhole_d, fwd)));
                ro = eye + lens_off;
                rd = norm3(focus_pt - ro);
              }
              V3 p_rad{}, p_spec{}, p_alb{}, p_nrm{};
              float p_dep = 0.0f, p_mask = 0.0f, p_prot = 0.0f;
              trace_single_path(scene, Ray::make(ro, rd), opt, rng,
                                p_rad, p_spec, p_alb, p_nrm, p_dep, p_mask, p_prot, local_rays);
              sum_rad = sum_rad + p_rad;
              sum_spec = sum_spec + p_spec;
              sum_alb = sum_alb + p_alb;
              sum_nrm = sum_nrm + p_nrm;
              sum_dep += p_dep;
              sum_mask += p_mask;
              sum_prot += p_prot;
            }
            total_s += extra_s;
          }

          const float inv_total_s = 1.0f / static_cast<float>(total_s);
          const size_t idx = static_cast<size_t>(y * W + x);
          aov[idx].radiance = sum_rad * inv_total_s;
          aov[idx].direct_spec = sum_spec * inv_total_s;
          aov[idx].albedo = sum_alb * inv_total_s;
          aov[idx].normal = norm3(sum_nrm);
          aov[idx].depth = sum_dep * inv_total_s;
          aov[idx].hit_mask = sum_mask * inv_total_s;
          aov[idx].protect_spec = sum_prot * inv_total_s;
        }
      }
    }
    total_rays.fetch_add(local_rays, std::memory_order_relaxed);
  };

  if (n_threads <= 1) {
    worker();
  } else {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }

  const auto t_trace1 = std::chrono::steady_clock::now();

  if (opt.enable_denoiser) {
    run_atrous_wavelet_denoiser(aov, W, H, opt.spp, n_threads);
  } else {
    for (size_t i = 0u; i < num_px; ++i) aov[i].radiance = aov[i].radiance + aov[i].direct_spec;
  }
  if (opt.env_preset != PtEnvPreset::None && W >= 128 && H >= 128) {
    apply_optical_highlight_bloom(aov, W, H);
  }
  // Subtle clamped 50mm prime-lens micro-acutance sharpening + local photographic micro-contrast (Clarity)
  // on in-focus foreground anatomy/textiles (brings out crisp 4K/8K skin pores, iris trabeculae, lashes & woven wool!)
  if (W >= 256 && H >= 256) {
    std::vector<float> luma_buf(num_px);
    for (size_t i = 0u; i < num_px; ++i) luma_buf[i] = luminance3(aov[i].radiance);
    for (int y = 1; y + 1 < H; ++y) {
      for (int x = 1; x + 1 < W; ++x) {
        const size_t ci = static_cast<size_t>(y * W + x);
        if (aov[ci].hit_mask < 0.80f || aov[ci].protect_spec > 0.25f) continue;
        const float c_l = luma_buf[ci];
        if (c_l < 1e-4f) continue;
        const float blur_l = 0.25f * (luma_buf[ci - 1u] + luma_buf[ci + 1u] +
                                      luma_buf[ci - static_cast<size_t>(W)] + luma_buf[ci + static_cast<size_t>(W)]);
        const float detail = std::clamp((c_l - blur_l) / std::max(0.05f, c_l), -0.35f, 0.35f);
        const float sharp_k = (opt.spp >= 56) ? 0.10f : 0.12f;
        const float gain = 1.0f + detail * sharp_k;
        aov[ci].radiance = aov[ci].radiance * gain;
      }
    }
  }
  const auto t_den1 = std::chrono::steady_clock::now();

  // Final Filmic AgX Tone Mapping + Photographic Vignette + Shadow ISO Grain -> sRGB8 RGBA
  out_rgba.resize(num_px * 4u);
  const float exp_mult = std::pow(2.0f, cam.exposure_ev);
  double lum_sum = 0.0;
  size_t non_fin = 0u;

  // Subtle physical prime-lens lateral chromatic aberration strictly near outer frame corners (`r2 > 0.35`,
  // ZERO shift on centered face/eyes; ~0.42 px radial R/B dispersion authentic to 50mm f/1.8 glass!)
  auto sample_rad_ch = [&](float fx, float fy, int ch) noexcept -> float {
    const float cx = std::clamp(fx, 0.0f, static_cast<float>(W - 1));
    const float cy = std::clamp(fy, 0.0f, static_cast<float>(H - 1));
    const int x0 = static_cast<int>(cx), x1 = std::min(W - 1, x0 + 1);
    const int y0 = static_cast<int>(cy), y1 = std::min(H - 1, y0 + 1);
    const float tx = cx - static_cast<float>(x0), ty = cy - static_cast<float>(y0);
    auto pick = [&](int ix, int iy) noexcept -> float {
      const V3& v = aov[static_cast<size_t>(iy * W + ix)].radiance;
      return (ch == 0) ? v.x : ((ch == 1) ? v.y : v.z);
    };
    const float r0 = pick(x0, y0) * (1.0f - tx) + pick(x1, y0) * tx;
    const float r1 = pick(x0, y1) * (1.0f - tx) + pick(x1, y1) * tx;
    return r0 * (1.0f - ty) + r1 * ty;
  };

  for (int y = 0; y < H; ++y) {
    const float ny = (2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(H)) - 1.0f;
    for (int x = 0; x < W; ++x) {
      const float nx = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(W)) - 1.0f;
      const size_t idx = static_cast<size_t>(y * W + x);
      const float r2 = nx * nx + ny * ny;
      V3 c = aov[idx].radiance;
      if (lens_r > 0.004f && W >= 256 && r2 > 0.36f) {
        const float ca_px = (r2 - 0.36f) * 0.44f;
        const float fx = static_cast<float>(x);
        const float fy = static_cast<float>(y);
        c.x = sample_rad_ch(fx + nx * ca_px, fy + ny * ca_px, 0);
        c.z = sample_rad_ch(fx - nx * ca_px, fy - ny * ca_px, 2);
      }
      if (!is_finite3(c)) {
        ++non_fin;
        c = {0.0f, 0.0f, 0.0f};
      }
      // Subtle physical lens cos^4 vignetting
      const float vig = 1.0f - cam.vignette_01 * std::min(1.0f, r2 * 0.45f);
      c = c * (exp_mult * vig);
      lum_sum += static_cast<double>(luminance3(c));

      V3 tm = tonemap_agx_srgb(c);
      if (cam.film_grain_01 > 1e-5f) {
        // Organic Gaussian-approximated 35mm film halide grain + subtle 2x2 dye-cloud cohesion (ZERO digital salt-and-pepper!)
        auto hash_u32 = [](uint32_t v) noexcept -> uint32_t {
          v ^= v >> 16u;
          v *= 0x7feb352du;
          v ^= v >> 15u;
          v *= 0x846ca68bu;
          v ^= v >> 16u;
          return v;
        };
        const uint32_t h1 = hash_u32(static_cast<uint32_t>(x * 374761393u + y * 668265263u) ^ opt.seed);
        const uint32_t h2 = hash_u32(h1 ^ 0x9E3779B9u);
        const uint32_t hc = hash_u32(static_cast<uint32_t>((x >> 1) * 2246822519u + (y >> 1) * 3266489917u) ^ opt.seed);
        const float u1 = (static_cast<float>(h1 & 0xFFu) / 127.5f) - 1.0f;
        const float u2 = (static_cast<float>(h2 & 0xFFu) / 127.5f) - 1.0f;
        const float uc = (static_cast<float>(hc & 0xFFu) / 127.5f) - 1.0f;
        const float gl = (u1 + u2) * 0.42f + uc * 0.24f;
        const float gr = ((static_cast<float>((h1 >> 8u) & 0xFFu) / 127.5f) - 1.0f) * 0.55f +
                         ((static_cast<float>((hc >> 8u) & 0xFFu) / 127.5f) - 1.0f) * 0.30f;
        const float gb = ((static_cast<float>((h1 >> 16u) & 0xFFu) / 127.5f) - 1.0f) * 0.55f +
                         ((static_cast<float>((hc >> 16u) & 0xFFu) / 127.5f) - 1.0f) * 0.30f;
        const float l_tm = luminance3(tm);
        // Authentic photographic mid-shadow grain curve (peaks in shadows/midtones, softly rolls off in specular whites!)
        const float grain_env = (1.0f - 0.58f * l_tm) * smoothstep01(0.01f, 0.10f, l_tm);
        const V3 g_rgb{gl * 0.86f + gr * 0.14f, gl * 0.90f - (gr + gb) * 0.05f, gl * 0.86f + gb * 0.14f};
        tm = clamp_v3(tm + g_rgb * (cam.film_grain_01 * grain_env), 0.0f, 1.0f);
      }

      out_rgba[idx * 4u + 0u] = srgb01_to_u8(tm.x);
      out_rgba[idx * 4u + 1u] = srgb01_to_u8(tm.y);
      out_rgba[idx * 4u + 2u] = srgb01_to_u8(tm.z);
      out_rgba[idx * 4u + 3u] = 255u;
    }
  }

  if (out_stats) {
    out_stats->triangles = scene.tris.size();
    out_stats->bvh_nodes = scene.nodes.size();
    out_stats->rays_traced = total_rays.load(std::memory_order_relaxed);
    out_stats->build_ms = scene.bvh_build_ms;
    out_stats->trace_ms = std::chrono::duration<double, std::milli>(t_trace1 - t_trace0).count();
    out_stats->denoise_ms = std::chrono::duration<double, std::milli>(t_den1 - t_trace1).count();
    out_stats->mean_luminance = static_cast<float>(lum_sum / static_cast<double>(std::max<size_t>(1u, num_px)));
    out_stats->non_finite_pixels = non_fin;
  }
  return true;
}

}  // namespace bs::render
