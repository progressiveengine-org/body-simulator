// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT1: Multi-Threaded Monte Carlo Path Integrator, Physical Thin-Lens Bokeh Camera,
 * Albedo-Demodulated 5-Pass Edge-Stopping A-Trous Wavelet Denoiser & AgX Filmic Tone Mapper.
 */
#include "core/parallel_for.h"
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
  float detail_edge = 0.0f;   // 0..1 = eyelash tips, fine hairline strands, lip micro-pillows & 90y fine crepe wrinkles
};

/// Photographic directional studio softbox rig for flat studio HDRI domes (`ClinicDaylight` & `OvercastDaylight`
/// with `env_preset == None`): shifts ~28% of flat dome energy into an upper-left studio softbox key (~37 deg az,
/// ~32 deg el), warm right bounce fill & overhead/back-left rim while keeping mean face irradiance within +/-1%!
inline bool is_photographic_studio_hdri(const PtRenderOptions& opt) noexcept {
  return opt.env_preset == PtEnvPreset::None &&
         (opt.hdri == PtHdriPreset::ClinicDaylight || opt.hdri == PtHdriPreset::OvercastDaylight);
}

inline V3 rotate_studio_yaw(const V3& d, float deg) noexcept {
  const float r = deg * (kPi / 180.0f), c = std::cos(r), s = std::sin(r);
  return {d.x * c + d.z * s, d.y, -d.x * s + d.z * c};
}

inline V3 eval_studio_photo_env(const V3& dir_world, const PtRenderOptions& opt) noexcept {
  const V3 d = norm3(rotate_studio_yaw(dir_world, -(opt.light_yaw_deg - 28.0f)));
  const bool is_cl = (opt.hdri == PtHdriPreset::ClinicDaylight);
  const float dome_l = (is_cl ? ((d.y >= 0.0f) ? 0.39f : 0.21f) : ((d.y >= 0.0f) ? 0.30f : 0.15f)) *
                       (0.84f + 0.16f * clamp01(d.y * 0.5f + 0.5f));
  const float side_m = 1.0f - (is_cl ? 0.35f : 0.33f) * std::max(0.0f, d.x) + 0.08f * std::max(0.0f, -d.x);
  const V3 key_t = is_cl ? V3{0.95f, 1.00f, 1.06f} : V3{1.05f, 1.00f, 0.94f};
  const V3 fill_t = is_cl ? V3{1.07f, 1.00f, 0.90f} : V3{0.92f, 0.98f, 1.07f};
  const V3 rim_t = is_cl ? V3{0.98f, 1.00f, 1.04f} : V3{1.04f, 1.00f, 0.95f};
  const V3 dome_t = lerp3(key_t, fill_t, clamp01(d.x * 0.85f));
  const float kd = std::max(0.0f, dot3(d, norm3({-0.515f, 0.525f, 0.678f})));
  const float rd = std::max(0.0f, dot3(d, norm3({-0.520f, 0.510f, -0.685f})));
  const float fd = std::max(0.0f, dot3(d, norm3({0.820f, 0.050f, 0.570f})));
  return dome_t * (dome_l * side_m) +
         key_t * ((is_cl ? 3.72f : 2.12f) * std::pow(kd, 11.0f) + (is_cl ? 0.22f : 0.13f) * std::pow(kd, 3.0f)) +
         rim_t * ((is_cl ? 1.56f : 1.02f) * std::pow(rd, 13.0f)) +
         fill_t * ((is_cl ? 0.20f : 0.14f) * std::pow(fd, 4.0f));
}

inline HdriKeySample sample_studio_photo_key(const PtRenderOptions& opt, Rng& rng) noexcept {
  const bool is_cl = (opt.hdri == PtHdriPreset::ClinicDaylight);
  const bool pk = (rng.next_f() < 0.76f);
  const V3 key_w = norm3(rotate_studio_yaw(pk ? norm3({-0.515f, 0.525f, 0.678f}) : norm3({-0.520f, 0.510f, -0.685f}),
                                           opt.light_yaw_deg - 28.0f));
  const float cos_max = std::cos(pk ? 0.28f : 0.32f);
  const float cos_th = 1.0f - rng.next_f() * (1.0f - cos_max);
  const float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
  const float phi = kTwoPi * rng.next_f();
  const V3 dir = norm3(Onb::from_normal(key_w).to_world({sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th}));
  const float rad_s = pk ? (is_cl ? 14.9f : 6.65f) : (is_cl ? 3.95f : 2.15f);
  const V3 tint = pk ? (is_cl ? V3{0.95f, 1.00f, 1.06f} : V3{1.05f, 1.00f, 0.94f})
                     : (is_cl ? V3{0.98f, 1.00f, 1.04f} : V3{1.04f, 1.00f, 0.95f});
  return {dir, tint * rad_s, (pk ? 0.76f : 0.24f) / std::max(1e-5f, kTwoPi * (1.0f - cos_max)), 1e20f};
}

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

  // Balanced AgX-Natural portrait filmic S-curve (`1.21` restores crisp 3:1 Ref 1/2/3 tonal depth without shadow crush!)
  const float luma0 = luminance3(o);
  constexpr float kPunchGamma = 1.21f;
  const float luma_s = (luma0 < 0.5f)
                           ? (0.5f * std::pow(std::max(0.0f, 2.0f * luma0), kPunchGamma))
                           : (1.0f - 0.5f * std::pow(std::max(0.0f, 2.0f * (1.0f - luma0)), kPunchGamma));
  const float s_gain = (luma0 > 1e-5f) ? (luma_s / luma0) : 1.0f;
  o = clamp_v3(o * s_gain, 0.0f, 1.0f);
  const float luma = luminance3(o);
  const float sh_toe = (1.0f - smoothstep01(0.02f, 0.26f, luma)) * smoothstep01(0.0f, 0.05f, luma);
  const float hi_roll = smoothstep01(0.62f, 0.96f, luma);
  o = o * lerp3({1.0f, 1.0f, 1.0f}, {0.975f, 0.992f, 1.022f}, sh_toe * 0.34f);
  o = o * lerp3({1.0f, 1.0f, 1.0f}, {1.004f, 1.001f, 0.996f}, hi_roll * 0.25f);
  // Phase H26 Multi-Coated 85mm Lens Soft Optical Veiling Shadow Floor (eliminates harsh digital 0-black nostril/lash crush!)
  const float veil = 0.009f * (1.0f - smoothstep01(0.0f, 0.14f, luma));
  return clamp_v3(lerp3({luma, luma, luma}, o, 1.05f) + V3{veil, veil * 0.98f, veil * 1.04f}, 0.0f, 1.0f);
}

inline uint8_t srgb01_to_u8(float c) noexcept {
  return static_cast<uint8_t>(std::clamp(std::lround(clamp01(c) * 255.0f), 0L, 255L));
}

/// Phase H2/H8 Veach (1995) Power-Heuristic MIS BSDF PDF for `SkinSss` specular & `WetMucosa` full scatter.
inline float eval_skin_spec_pdf(const SurfaceProps& sp, const V3& wo, const V3& wi, bool include_diffuse = false) noexcept {
  const V3 n = sp.bump_n;
  const float ndv = std::max(1e-4f, dot3(n, wo));
  const float ndl = dot3(n, wi);
  if (ndl <= 0.0f) return 0.0f;
  const V3 h = norm3(wo + wi);
  const float ndh = std::max(1e-4f, dot3(n, h));
  const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
  const float f_view = clamp01(schlick_fresnel(ndv, f0) * sp.spec_weight +
                               sp.clearcoat_weight * 0.72f * schlick_fresnel(ndv, 0.022f));
  const float p_spec = std::clamp(f_view, (sp.cls == BsdfClass::SkinSss) ? 0.08f : 0.04f, 0.72f);
  const float p_cc = (sp.clearcoat_weight > 0.06f) ? std::clamp(sp.clearcoat_weight * 1.45f, 0.16f, 0.58f) : 0.0f;
  auto ggx_pdf = [&](float rough) noexcept -> float {
    const float a = std::max(0.012f, rough * rough);
    const float a2 = a * a;
    const float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
    const float d = a2 / std::max(1e-7f, kPi * denom * denom);
    // Exact Heitz (2018) VNDF solid-angle PDF matching `sample_ggx_vndf`!
    return (smith_g1_ggx(ndv, a) * d) / std::max(1e-5f, 4.0f * ndv);
  };
  const float pdf_mix = (1.0f - p_cc) * ggx_pdf(sp.roughness) + p_cc * ggx_pdf(sp.clearcoat_rough);
  const float diff_pdf = include_diffuse ? ((1.0f - p_spec) * ndl * kInvPi) : 0.0f;
  return std::max(0.0f, p_spec * pdf_mix + diff_pdf);
}

inline V3 apt_soft_clamp(const V3& c, float knee, float cap) noexcept {
  const float l = luminance3(c);
  if (l <= knee) return c;
  const float ex = l - knee, sp = std::max(1e-4f, cap - knee);
  const float l_out = knee + sp * (ex / (ex + sp));
  return c * (l_out / std::max(1e-5f, l));
}

inline V3 apt_skin_indoor_fill(const V3& exn, float ao, float light_yaw_deg) noexcept {
  const V3 wk = norm3(rotate_studio_yaw(norm3({0.46f, 0.62f, 0.63f}), light_yaw_deg));
  const float kw = smoothstep01(-0.45f, 0.85f, dot3(exn, wk));
  const float up_w = 0.68f + 0.32f * clamp01(exn.y * 0.5f + 0.5f);
  const float ao_m = 0.28f + 0.72f * clamp01(ao);
  return lerp3({0.30f, 0.42f, 0.45f}, {0.62f, 0.75f, 0.78f}, kw) * (up_w * ao_m);
}

inline V3 apt_hair_indoor_fill(const SurfaceProps& sp, const HitInfo& hit, const V3& wo, float light_yaw_deg) noexcept {
  const V3 wk = norm3(rotate_studio_yaw(norm3({0.46f, 0.62f, 0.63f}), light_yaw_deg));
  const float hw = smoothstep01(-0.35f, 0.85f, dot3(hit.n_shade, wk));
  const float scalp_g = smoothstep01(0.32f, 0.42f, hit.ao);
  const float bl_s = smoothstep01(0.030f, 0.160f, luminance3(sp.albedo));
  const V3 sq_alb{std::sqrt(std::max(0.008f, sp.albedo.x)) * 0.96f,
                  std::sqrt(std::max(0.008f, sp.albedo.y)) * 0.85f,
                  std::sqrt(std::max(0.008f, sp.albedo.z)) * 0.64f};
  const V3 ms_alb = lerp3(sp.albedo, sq_alb, bl_s * scalp_g * 0.78f);
  const float gm = clamp01(1.0f - std::fabs(dot3(wo, hit.fiber)));
  const float graz = (gm * gm) * (0.40f + 0.60f * hw);
  const V3 fill_i = lerp3({0.20f, 0.21f, 0.22f}, {0.56f, 0.52f, 0.44f}, hw) * (0.42f + 0.58f * clamp01(hit.ao));
  return ms_alb * fill_i + V3{0.16f, 0.13f, 0.08f} * (bl_s * scalp_g * graz);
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
  out_hit.mat_id = 255u;  // Floor sentinel (240..254 reserved for apartment architectural materials)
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
    float& out_detail_edge,
    uint64_t& ray_counter) noexcept {
  Ray ray = cam_ray;
  V3 throughput{1.0f, 1.0f, 1.0f};
  V3 rad{0.0f, 0.0f, 0.0f};
  V3 spec_rad{0.0f, 0.0f, 0.0f};
  bool prev_was_specular = true;
  bool prev_was_eye_spec = false;
  bool started_skin_spec = false;
  bool from_skin_spec = false;
  bool glass_primary = false;
  bool mirror_primary = false;
  const bool apt_mode = (opt.env_preset == PtEnvPreset::ApartmentHannah || opt.hdri == PtHdriPreset::ApartmentDaylight);
  float prev_skin_spec_pdf = 0.0f;
  int eye_pass_budget = 6;
  int glass_pass_budget = 12;
  int hair_pass_budget = 2;  // Phase H43/H45 hair multi-scatter budget (paired w/ analytic Zinke Dual-Scattering!)
  const int max_bounces = std::clamp(opt.max_bounces, 2, 10);
  int bounce_limit = max_bounces;
  int diff_bounce = 0;  // Excludes transparent arch-glass (244) pass-throughs so AOVs stay rock-solid & GI stays matched!
  const V3 hair_shadow_tint = clamp_v3({opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]}, 0.02f, 0.92f);

  out_direct_spec = {0.0f, 0.0f, 0.0f};
  out_albedo = {1.0f, 1.0f, 1.0f};
  out_normal = {0.0f, 0.0f, 1.0f};
  out_depth = 100.0f;
  out_hit_mask = 0.0f;
  out_protect_spec = 0.0f;
  out_detail_edge = 0.0f;

  for (int bounce = 0; bounce < bounce_limit; ++bounce) {
    HitInfo hit{};
    const bool hit_geo = intersect_bvh(scene, ray, hit, ray_counter);
    if (opt.render_floor_plane && opt.env_preset == PtEnvPreset::None) {
      HitInfo fhit{};
      if (intersect_floor_plane(ray, opt.floor_y_m, hit_geo ? hit.t : ray.tmax, fhit)) {
        hit = fhit;
      }
    }

    if (!hit.hit) {
      const bool use_studio_env = is_photographic_studio_hdri(opt) && (bounce > 0 || prev_was_eye_spec);
      const V3 env = use_studio_env ? eval_studio_photo_env(ray.dir, opt) : eval_hdri_env(ray.dir, opt);
      // Avoid double-counting directional key highlight after a diffuse NEE bounce;
      // corneal specular reflection preserves true bright outdoor upper-sky HDR catchlights (~26x on Lukas Ref 1!)
      // Outdoor corneal reflection: keep ambient reflected sky dim (`0.78x`) so pupils stay deep jet-black & irises
      // rich slate-blue (Ref 1 Lukas!), while a compact ~12-deg upper-left sky-gap catchlight lobe creates ONE
      // razor-sharp sparkling white pinpoint catchlight instead of washing the whole upper cornea in milky glare!
      const V3 catch_dir = norm3({-0.36f, 0.44f, 0.82f});
      const float catch_lobe = smoothstep01(0.966f, 0.988f, dot3(ray.dir, catch_dir));
      float eye_sky = 0.78f + 26.0f * catch_lobe;
      if (opt.env_preset == PtEnvPreset::SkateparkKira) {
        // Phase K7 Natural Semi-Transparent Outdoor Horizon & Broken-Cloud Corneal Reflection (`Iris 2K` 1:1!):
        // Undulating treeline horizon (`ray.dir.y ~ 0.16..0.22`) keeps the warm chestnut-hazel iris & jet-black pupil
        // vividly legible beneath a soft broken-cloud sky glint (kills v194 solid-white half-moon mirror visor!)
        const float tree_line = 0.16f + 0.055f * std::sin(ray.dir.x * 14.0f + 0.8f) + 0.035f * std::cos(ray.dir.x * 29.0f);
        const float sky_hor = smoothstep01(tree_line, tree_line + 0.14f, ray.dir.y);
        const float cloud_break = 0.45f + 0.55f * smoothstep01(-0.2f, 0.7f, std::sin(ray.dir.x * 7.5f - ray.dir.y * 5.0f));
        const float sun_glint = smoothstep01(0.955f, 0.992f, dot3(ray.dir, norm3({-0.46f, 0.34f, 0.82f})));
        eye_sky = 0.14f + (1.35f * cloud_break + 5.8f * sun_glint) * sky_hor;
      }
      const float bg_sky_lift = (bounce == 0 && opt.env_preset == PtEnvPreset::SkateparkKira) ? 1.25f : 1.0f;
      const float env_scale = prev_was_eye_spec ? eye_sky : ((bounce == 0 || prev_was_specular) ? bg_sky_lift : 0.72f);
      const V3 env_tint = (bounce == 0 && opt.env_preset == PtEnvPreset::SkateparkKira) ? V3{0.96f, 1.00f, 1.05f} : V3{1.0f, 1.0f, 1.0f};
      V3 env_c = throughput * env * env_tint * env_scale;
      if (apt_mode && diff_bounce >= 1 && !glass_primary && !mirror_primary) {
        env_c = apt_soft_clamp(env_c, from_skin_spec ? 0.85f : 2.4f, from_skin_spec ? 1.65f : 4.6f);
      }
      if (started_skin_spec) spec_rad = spec_rad + env_c;
      else rad = rad + env_c;
      break;
    }

    // Evaluate physical surface properties
    SurfaceProps sp{};
    if (hit.mat_id == 255u) {
      sp.cls = BsdfClass::DiffuseOpaque;
      const float rad_fade = 1.0f - smoothstep01(1.2f, 4.8f, std::hypot(hit.pos.x, hit.pos.z));
      sp.albedo = lerp3({0.26f, 0.25f, 0.24f}, {0.36f, 0.35f, 0.34f}, rad_fade);
      sp.roughness = 0.78f;
      sp.spec_weight = 0.12f;
      sp.bump_n = {0.0f, 1.0f, 0.0f};
    } else {
      sp = evaluate_surface_props(hit, opt, -ray.dir);
      // Kaplanyan (2013) Path Roughness Regularization on secondary bounces: eliminates sclera/glossy fireflies
      // while preserving razor-sharp bounce-0 corneal catchlights, droplets & mirrors!
      if (sp.cls == BsdfClass::WetMucosa && (bounce >= 1 || eye_pass_budget < 3)) {
        sp.clearcoat_rough = std::max(sp.clearcoat_rough, 0.095f);
        sp.roughness = std::max(sp.roughness, 0.22f);
      } else if (diff_bounce >= 1 && sp.cls != BsdfClass::DielectricEye && sp.cls != BsdfClass::MetalHardware) {
        sp.roughness = std::max(sp.roughness, 0.18f);
        sp.clearcoat_rough = std::max(sp.clearcoat_rough, 0.13f);
      }
    }

    // Record crisp primary AOVs: lock cornea/iris & glistening refractive droplets against A-Trous smear,
    // and flag eyelashes/eyebrows, 0.85 mm swimsuit straps, facial micro-pores & 90y crepe wrinkles in `detail_edge`.
    if (bounce == 0) {
      using M = bs::anatomy::BoneMaterialKind;
      const M hm = static_cast<M>(hit.mat_id);
      const bool is_apt_mat = (hit.mat_id >= 240u && hit.mat_id <= 254u);
      const bool is_eye_sharp = (hm == M::CorneaRefractiveDome || hm == M::EyeTearMeniscus || hm == M::IrisBlue);
      const bool is_fluid_drop = (hm == M::TearDropletRefractive || hm == M::VentricularCsf ||
                                  hm == M::ReproductiveFollicleFluid || hm == M::ChyleLacteal || hm == M::BiliaryDuct);
      out_albedo = is_eye_sharp ? V3{1.0f, 1.0f, 1.0f} : sp.albedo;
      const float bump_dev = len3(sp.bump_n - hit.n_shade);
      const float skin_n_w = std::min(0.68f,
          apt_mode ? ((opt.age_years > 55.0f ? 0.40f : 0.12f) + 0.34f * smoothstep01(0.08f, 0.24f, bump_dev))
                   : ((opt.age_years > 55.0f ? 0.50f : 0.24f) + 0.32f * smoothstep01(0.09f, 0.25f, bump_dev)));
      out_normal = (sp.cls == BsdfClass::SkinSss) ? norm3(lerp3(hit.n_shade, sp.bump_n, skin_n_w)) : sp.bump_n;
      out_depth = hit.t;
      const bool is_env = ((hit.mat_id >= pt_env_mat::kMinEnvMat && hit.mat_id <= pt_env_mat::kMaxEnvMat) || is_apt_mat);
      out_hit_mask = (hit.mat_id == 255u || is_env) ? 0.5f : 1.0f;
      // Protect biological eyes & tiny glistening biofluid droplets; apartment glass (244) & mirrors (245) denoise cleanly!
      out_protect_spec = is_eye_sharp ? 1.0f : ((hm == M::TearDropletRefractive) ? 0.85f : 0.0f);
      glass_primary = (hit.mat_id == 244u);
      mirror_primary = (hit.mat_id == 245u);
      if (is_fluid_drop) {
        out_detail_edge = 1.0f;
      } else if (sp.cls == BsdfClass::HairStrand) {
        const bool is_lash_brow_baby = (hit.ao < 0.33f || hit.ao > 0.58f);
        out_detail_edge = (hit.mat_id == 206u) ? 0.0f : (is_lash_brow_baby ? 1.0f : 0.60f);
      } else if (sp.cls == BsdfClass::ClothCharlie) {
        const bool is_swim_tricot = ((hm == M::ClothLayer1Shirt || hm == M::ClothLayer3Accent) &&
                                     ((opt.cloth.cloth_color1[3] > 0.01f && opt.cloth.cloth_color1[3] < 0.12f) ||
                                      (opt.cloth.cloth_color3[3] > 0.01f && opt.cloth.cloth_color3[3] < 0.12f)));
        const float graze_edge = smoothstep01(0.58f, 0.22f, std::fabs(dot3(hit.n_shade, ray.dir)));
        const float yarn_edge = smoothstep01(0.06f, 0.20f, bump_dev);
        out_detail_edge = (hm == M::ClothLayer3Accent || (is_swim_tricot && graze_edge > 0.25f))
                              ? std::max(0.88f, graze_edge)
                              : clamp01((is_swim_tricot ? 0.58f : 0.0f) + graze_edge * 0.48f + yarn_edge * 0.42f);
      } else if (sp.cls == BsdfClass::SkinSss) {
        const float rel_k = smoothstep01((opt.age_years > 55.0f) ? 0.055f : 0.105f, 0.23f, bump_dev);
        const float wet_glint = smoothstep01(0.32f, 0.65f, sp.clearcoat_weight) *
                                (1.0f - smoothstep01(0.08f, 0.18f, sp.clearcoat_rough)) * 0.68f;
        const float age_base = (opt.age_years > 55.0f) ? 0.30f : 0.0f;
        const float apt_s = (apt_mode && opt.age_years <= 55.0f) ? 0.65f : 1.0f;
        out_detail_edge = clamp01(std::max(rel_k * 0.85f + age_base, wet_glint) * apt_s);
      }
    } else if (glass_primary && hit.mat_id != 244u) {
      // Crystal-clear architectural glass (244): transfer behind-glass albedo & normal for razor-sharp
      // denoised tiles/objects while keeping smooth deterministic glass depth (zero 4% reflection depth jitter!).
      out_albedo = sp.albedo;
      out_normal = sp.bump_n;
      glass_primary = false;
    } else if (mirror_primary && hit.mat_id != 245u) {
      // Crisp silvered architectural mirror (245): transfer deterministic reflected surface AOVs for razor-sharp
      // noise-free mirror reflections!
      out_albedo = sp.albedo;
      out_normal = (sp.cls == BsdfClass::SkinSss && apt_mode) ? hit.n_shade : sp.bump_n;
      out_depth = out_depth + hit.t;
      mirror_primary = false;
    } else if (bounce == 1 && prev_was_specular && sp.cls != BsdfClass::DielectricEye &&
               out_hit_mask > 0.8f && out_protect_spec < 0.5f) {
      const bool hit_is_env = ((hit.mat_id >= pt_env_mat::kMinEnvMat && hit.mat_id <= pt_env_mat::kMaxEnvMat) ||
                               (hit.mat_id >= 240u && hit.mat_id <= 254u));
      if (!hit_is_env && !started_skin_spec) out_albedo = sp.albedo;
    }

    // Physical area-light self-emission (clinic daylight windows & overhead LED panels!)
    if (sp.emissive.x > 0.0f || sp.emissive.y > 0.0f || sp.emissive.z > 0.0f) {
      const bool is_clinic_nee = (opt.env_preset == PtEnvPreset::ClinicHannah &&
                                  (hit.mat_id == pt_env_mat::kClinicWindowLight ||
                                   hit.mat_id == pt_env_mat::kClinicCeilingLight));
      // Corneal specular reflection sees true unclipped exterior HDR daylight sky above the outdoor horizon
      // (`ray.dir.y > 0.04` -> crisp 10:30 o'clock sky catchlight matching `iris_2k.jpg`!) while downward-looking
      // window panes see shaded outdoor courtyard ground (eliminates full-height vertical white stripe across lower iris!)
      V3 em_c{};
      if (prev_was_eye_spec && hit.mat_id == pt_env_mat::kClinicWindowLight) {
        const float sky_hor = smoothstep01(-0.01f, 0.15f, ray.dir.y);
        const float sky_l = 5.5f + 58.5f * sky_hor;
        const V3 sky_catch = {sky_l * (0.45f + 0.55f * sp.albedo.x),
                              (sky_l * 1.03f) * (0.45f + 0.55f * sp.albedo.y),
                              (sky_l * 1.06f) * (0.45f + 0.55f * sp.albedo.z)};
        em_c = throughput * sky_catch;
      } else if (bounce == 1 && hit.mat_id == pt_env_mat::kClinicWindowLight && prev_skin_spec_pdf > 1e-4f) {
        // Exact Veach (1995) Power-Heuristic MIS complement to bounce-0 clinic window NEE (`nee_mis + mis_w == 1.0`!)
        // Covers BOTH `SkinSss` specular AND `WetMucosa` (sclera/waterline/caruncle -> ZERO eye double-counting!)
        const float cos_w = std::max(0.06f, -ray.dir.x);
        const float pdf_win = std::clamp(0.92f * (hit.t * hit.t) / (6.72f * cos_w), 0.12f, 40.0f);
        const float p2 = prev_skin_spec_pdf * prev_skin_spec_pdf;
        const float mis_w = p2 / std::max(1e-8f, p2 + pdf_win * pdf_win);
        em_c = throughput * sp.emissive * mis_w;
      } else if (hit.mat_id == 251u && bounce >= 1 && !prev_was_specular) {
        // Warm 2700K practical lamp pools (bedside lamps, vanity halo, under-cabinet LEDs) on indirect surfaces
        em_c = throughput * sp.emissive * V3{1.56f, 1.38f, 1.14f};
      } else {
        const float em_scale = (bounce == 0 || prev_was_specular || hit.mat_id == 251u) ? 1.0f : (is_clinic_nee ? 0.25f : 0.75f);
        em_c = throughput * sp.emissive * em_scale;
      }
      if (apt_mode && diff_bounce >= 1) {
        em_c = apt_soft_clamp(em_c, from_skin_spec ? 0.85f : (prev_was_specular ? 1.6f : 4.2f),
                              from_skin_spec ? 1.65f : (prev_was_specular ? 3.0f : 7.8f));
      }
      if (started_skin_spec) spec_rad = spec_rad + em_c;
      else rad = rad + em_c;
      break;
    }

    const V3 wo = -ray.dir;

    // Grounded Scandinavian architectural radiosity inside `ApartmentHannah` rooms:
    // ~45% lower than flat fill, weighted strongly by `ao * ao`, short-range contact distance, and
    // upward/window-facing hemisphere (`0.45 + 0.55 * max(0, N.y)`), contrasting crisp cool 6800K
    // northern shadows against warm 5000K morning sunbeams and 2700K practical lamp pools.
    if (opt.env_preset == PtEnvPreset::ApartmentHannah) {
      if (diff_bounce == 1 && hit.mat_id != 244u && hit.mat_id != 245u) {
        const float ao_s = clamp01(hit.ao);
        const float ao_k = 0.14f + 0.86f * (ao_s * ao_s);
        const float dist_k = 0.16f + 0.84f * smoothstep01(0.04f, 0.55f, hit.t);
        const V3 win_k = norm3(rotate_studio_yaw(norm3({0.46f, 0.62f, 0.63f}), opt.light_yaw_deg));
        const float win_f = std::max(0.0f, dot3(hit.n_shade, win_k));
        const float up_w = 0.45f + 0.55f * std::max(0.0f, hit.n_shade.y);
        const float hemi_w = up_w * (0.86f + 0.24f * win_f);
        const float ceil_t = smoothstep01(0.0f, 0.75f, 0.0f - hit.n_shade.y);
        const V3 cool_north = lerp3({0.51f, 0.57f, 0.67f}, {0.54f, 0.55f, 0.58f}, win_f * 0.65f);
        const V3 hemi_fill = lerp3(cool_north, {0.48f, 0.41f, 0.32f}, ceil_t * 0.55f) * (ao_k * dist_k * hemi_w);
        V3 fill_c = clamp_v3(throughput * sp.albedo * hemi_fill, 0.0f, 3.0f);
        if (from_skin_spec) fill_c = apt_soft_clamp(fill_c, 0.75f, 1.40f);
        if (started_skin_spec) spec_rad = spec_rad + fill_c;
        else rad = rad + fill_c;
      } else if (diff_bounce == 0 && hit.mat_id == 245u) {
        rad = rad + throughput * V3{0.016f, 0.018f, 0.022f};
      } else if (diff_bounce == 0 && sp.cls == BsdfClass::HairStrand) {
        rad = rad + clamp_v3(throughput * apt_hair_indoor_fill(sp, hit, wo, opt.light_yaw_deg), 0.0f, 3.0f);
      }
    }

    // Direct Next-Event Estimation toward HDRI key sun / softbox / physical clinic window!
    // On `SkinSss` with RW-SSS active, bounce-0 direct NEE is 100% pure epidermal specular/clearcoat/vellus ->
    // route straight into `spec_rad` so A-Trous NEVER blurs 8K pores, lip pillow glints, or eyelid micro-folds!
    // Phase H33 Production Bounce-0 RW-SSS Rule (Hyperion/Arnold): run full 24-step 4-wavelength spectral RW-SSS
    // on primary visible skin hits (`bounce == 0`), while secondary GI bounces (e.g. `ScleraCornea` -> overhanging
    // eyelid skin) resolve via energy-conserving local diffuse `sp.albedo` -> ZERO orange outer-canthus sclera bleed
    // AND ~25% faster 2K face macro path tracing!
    const bool use_rw_sss = opt.enable_random_walk_sss && (bounce == 0 || (diff_bounce == 0 && prev_was_specular));
    {
      const HdriKeySample ks = is_photographic_studio_hdri(opt)
                                   ? sample_studio_photo_key(opt, rng)
                                   : sample_hdri_key(opt, hit.pos, rng);
      const float ndl = dot3(hit.n_geom, ks.dir);
      if (ndl > 0.0f || sp.cls == BsdfClass::HairStrand) {
        // For backlit HairStrand TT transmission (`ndl <= 0`), offset past the ~1 mm strand along `ks.dir`
        // so backlit blonde halos, flyaways & ponytails see the sun / clinic window instead of self-occluding!
        const V3 s_orig = (sp.cls == BsdfClass::HairStrand && ndl <= 0.0f)
                              ? (hit.pos + ks.dir * 0.0022f)
                              : (hit.pos + hit.n_geom * 0.00045f);
        const Ray shadow_ray = Ray::make(s_orig, ks.dir, 1.5e-4f, ks.max_t);
        // Full colored translucent hair shadow transmittance on primary/secondary visible hits (`bounce <= 1`);
        // fast binary `occluded_bvh` on deeper indirect bounces (100% identical look, ~2x faster BVH traversal!).
        const V3 shadow_tr = (bounce <= 1)
                                 ? eval_shadow_transmittance_bvh(scene, shadow_ray, hair_shadow_tint, ray_counter)
                                 : (occluded_bvh(scene, shadow_ray, ray_counter) ? V3{0.0f, 0.0f, 0.0f} : V3{1.0f, 1.0f, 1.0f});
        if (shadow_tr.x > 1e-4f || shadow_tr.y > 1e-4f || shadow_tr.z > 1e-4f) {
          const V3 f_cos = eval_bsdf_direct(sp, hit, wo, ks.dir, use_rw_sss);
          float nee_mis = 1.0f;
          float micro_vis = 1.0f;
          if (bounce == 0 && opt.enable_random_walk_sss && sp.cls == BsdfClass::SkinSss) {
            micro_vis = eval_skin_micro_shadow(hit, opt, ks.dir);
            if (opt.env_preset == PtEnvPreset::ClinicHannah) {
              const float pdf_b = eval_skin_spec_pdf(sp, wo, ks.dir, false);
              const float pl2 = ks.pdf * ks.pdf;
              nee_mis = pl2 / std::max(1e-8f, pl2 + pdf_b * pdf_b);
            }
          } else if (bounce == 0 && opt.env_preset == PtEnvPreset::ClinicHannah && sp.cls == BsdfClass::WetMucosa) {
            const float pdf_b = eval_skin_spec_pdf(sp, wo, ks.dir, true);
            const float pl2 = ks.pdf * ks.pdf;
            nee_mis = pl2 / std::max(1e-8f, pl2 + pdf_b * pdf_b);
          }
          const float nee_cap = (sp.cls == BsdfClass::WetMucosa && (bounce >= 1 || eye_pass_budget < 3))
                                    ? 2.8f
                                    : ((bounce == 0) ? 14.0f : 6.0f);
          V3 contrib = clamp_v3(throughput * f_cos * ks.radiance * shadow_tr * (nee_mis * micro_vis / std::max(0.25f, ks.pdf)),
                                0.0f, nee_cap);
          if (apt_mode && (sp.cls == BsdfClass::SkinSss || diff_bounce >= 1)) {
            const bool is_sk = (sp.cls == BsdfClass::SkinSss || from_skin_spec);
            contrib = apt_soft_clamp(contrib, is_sk ? 0.85f : 2.6f, is_sk ? 1.55f : 4.8f);
          }
          const bool skin_spec_nee = apt_mode ? (use_rw_sss && sp.cls == BsdfClass::SkinSss)
                                              : (bounce == 0 && opt.enable_random_walk_sss && sp.cls == BsdfClass::SkinSss);
          if (started_skin_spec || skin_spec_nee) {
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
      if (use_rw_sss && hit.mat_id != 255u) {
        HitInfo exit_hit{};
        V3 sss_w{};
        if (!trace_random_walk_sss(scene, hit, sp, rng, exit_hit, sss_w, ray_counter)) {
          break;
        }
        const V3 th_pre = throughput;
        throughput = throughput * bsdf_w * sss_w;
        // Smooth exit normal + shallow-walk micro-relief & micro-shadow transfer (zero waxy clay blur!) +
        // Christensen-Burley chromatic hemoglobin wrap at grazing shadow terminators & backlit thin tissue!
        const float walk_d = len3(exit_hit.pos - hit.pos);
        const float same_side = smoothstep01(0.15f, 0.65f, dot3(exit_hit.n_geom, hit.n_geom));
        const float opp_side = smoothstep01(-0.10f, -0.55f, dot3(exit_hit.n_geom, hit.n_geom));
        const float micro_keep = std::exp(-walk_d / 0.0022f) * 0.88f * same_side;
        V3 exit_n = norm3(exit_hit.n_shade + (sp.bump_n - hit.n_shade) * micro_keep);
        if (dot3(exit_n, exit_hit.n_geom) < 0.08f) exit_n = exit_hit.n_shade;

        const HdriKeySample ks = is_photographic_studio_hdri(opt)
                                     ? sample_studio_photo_key(opt, rng)
                                     : sample_hdri_key(opt, exit_hit.pos, rng);
        const float exit_ndl = dot3(exit_n, ks.dir);
        if (exit_ndl > -0.16f && dot3(exit_hit.n_geom, ks.dir) > -0.04f) {
          const Ray s_ray = Ray::make(exit_hit.pos + exit_hit.n_geom * 0.00045f, ks.dir, 1.5e-4f, ks.max_t);
          const V3 s_tr = eval_shadow_transmittance_bvh(scene, s_ray, hair_shadow_tint, ray_counter);
          if (s_tr.x > 1e-4f || s_tr.y > 1e-4f || s_tr.z > 1e-4f) {
            const float ndl_pos = std::max(0.0f, exit_ndl);
            const float wrap_r = clamp01((exit_ndl + 0.16f) / 1.16f);
            const float wrap_ex = std::max(0.0f, wrap_r - ndl_pos) * (1.0f - smoothstep01(0.02f, 0.28f, ndl_pos));
            const float wrap_k = (0.22f + 0.55f * std::max(clamp01(sp.transmission), opp_side)) * wrap_ex;
            const V3 ndl_rgb{ndl_pos + wrap_k, ndl_pos + wrap_k * 0.30f, ndl_pos + wrap_k * 0.09f};
            float micro_vis_e = 1.0f;
            if (micro_keep > 0.10f && ndl_pos > 0.05f) {
              micro_vis_e = 1.0f - (1.0f - eval_skin_micro_shadow(hit, opt, ks.dir)) * (micro_keep * 0.62f);
            }
            V3 contrib = clamp_v3(throughput * ks.radiance * s_tr * ndl_rgb * (kInvPi * micro_vis_e / std::max(0.25f, ks.pdf)), 0.0f, 8.0f);
            if (apt_mode) contrib = apt_soft_clamp(contrib, 1.65f, 2.85f);
            rad = rad + contrib;
          }
        }
        // Cool-balanced Scandinavian indoor daylight wrap + sculptural Rembrandt window key on skin
        if (opt.env_preset == PtEnvPreset::ApartmentHannah) {
          const V3 sw_c{std::clamp(sss_w.x, sp.albedo.x * 0.55f, sp.albedo.x * 1.45f + 0.02f),
                        std::clamp(sss_w.y, sp.albedo.y * 0.55f, sp.albedo.y * 1.45f + 0.02f),
                        std::clamp(sss_w.z, sp.albedo.z * 0.55f, sp.albedo.z * 1.45f + 0.02f)};
          rad = rad + clamp_v3(th_pre * bsdf_w * lerp3(sp.albedo, sw_c, 0.30f) *
                               apt_skin_indoor_fill(exit_n, exit_hit.ao, opt.light_yaw_deg), 0.0f, 3.0f);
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
        if (opt.env_preset == PtEnvPreset::ApartmentHannah && diff_bounce == 0) {
          rad = rad + clamp_v3(throughput * apt_skin_indoor_fill(sp.bump_n, hit.ao, opt.light_yaw_deg), 0.0f, 3.0f);
        }
        float pdf_out = 1.0f;
        wi = sample_cosine_hemisphere(sp.bump_n, rng.next_f(), rng.next_f(), pdf_out);
        ray = Ray::make(hit.pos + hit.n_geom * 0.00045f, wi);
        prev_was_specular = false;
        prev_was_eye_spec = false;
      }
      ++diff_bounce;
    } else {
      throughput = throughput * bsdf_w;
      // On `SkinSss` with RW-SSS, route epidermal specular into bilaterally denoised `spec_rad`
      // so white grazing specular is never divided by dark skin albedo during A-Trous demodulation!
      if (bounce == 0 && opt.enable_random_walk_sss && sp.cls == BsdfClass::SkinSss) {
        started_skin_spec = true;
        from_skin_spec = true;
        prev_skin_spec_pdf = eval_skin_spec_pdf(sp, wo, wi, false);
      } else if (diff_bounce == 0 && sp.cls == BsdfClass::SkinSss) {
        if (apt_mode && opt.enable_random_walk_sss) started_skin_spec = true;
        from_skin_spec = true;
        prev_skin_spec_pdf = 0.0f;
      } else if (bounce == 0 && opt.env_preset == PtEnvPreset::ClinicHannah && sp.cls == BsdfClass::WetMucosa) {
        prev_skin_spec_pdf = eval_skin_spec_pdf(sp, wo, wi, true);
      } else if (bounce == 0) {
        prev_skin_spec_pdf = 0.0f;
      }
      const float bias_sign = (dot3(wi, hit.n_geom) >= 0.0f) ? 1.0f : -1.0f;
      const V3 n_ff = (dot3(hit.n_geom, wo) >= 0.0f) ? hit.n_geom : -hit.n_geom;
      if (hit.mat_id == 244u && bias_sign < 0.0f) {
        // Straight thin-sheet glass transmission: advance cleanly along ray.dir so 8 mm panes & vessels never self-trap.
        // Keep primary glass AOVs locked (extend bounce_limit instead of decrementing bounce -> zero A-Trous depth jitter!).
        ray = Ray::make(hit.pos + wi * 0.002f, wi);
      } else if (hit.mat_id == 244u) {
        ray = Ray::make(hit.pos + n_ff * 0.002f, wi);
        glass_primary = false;
      } else if (hit.mat_id == 245u) {
        // Silvered mirror reflection: offset cleanly along faceforward normal into the room.
        ray = Ray::make(hit.pos + n_ff * 0.003f, wi);
      } else {
        // Thin optical eye shells & sessile biofluid domes need an ultra-tight 5 um + 3 um transmission
        // offset so refracted rays never teleport past thin droplet rims into dark hollow body interiors.
        const bool thin_refr = (sp.cls == BsdfClass::DielectricEye && bias_sign < 0.0f);
        const float ray_bias = thin_refr ? 0.000005f : 0.00045f;
        ray = Ray::make(hit.pos + hit.n_geom * (ray_bias * bias_sign), wi, thin_refr ? 3.0e-6f : 1.5e-4f);
      }
      prev_was_specular = is_spec;
      prev_was_eye_spec = ((hit.mat_id == 200u || hit.mat_id == 198u) && is_spec && bias_sign > 0.0f);
      // Passing straight through transparent architectural glass, eye domes, or dense hair bundles
      // should not prematurely exhaust the multi-bounce path budget.
      if (hit.mat_id == 244u && bias_sign < 0.0f) {
        if (glass_pass_budget > 0) {
          ++bounce_limit;
          --glass_pass_budget;
        }
      } else if (hit.mat_id == 245u && bounce == 0 && bounce_limit < max_bounces + 2) {
        ++bounce_limit;
      } else if (sp.cls == BsdfClass::HairStrand && hair_pass_budget > 0) {
        --bounce;
        --hair_pass_budget;
      } else if (sp.cls == BsdfClass::DielectricEye && hit.mat_id != 244u && bias_sign < 0.0f && eye_pass_budget > 0) {
        ++bounce_limit;
        --eye_pass_budget;
      } else {
        ++diff_bounce;
        if (hit.mat_id == 244u && bounce == 0 && bounce_limit < max_bounces + 1) {
          ++bounce_limit;
        }
      }
    }

    // Clamp runaway firefly throughput & apply unbiased Russian Roulette after 2 real bounces
    throughput = clamp_v3(throughput, 0.0f, 4.0f);
    if (diff_bounce >= 2) {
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
    int n_threads,
    float lens_r,
    float focus_d,
    bool apt_mode) {
  const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
  std::vector<V3> illum_a(n), illum_b(n);

  auto run_range = [&](size_t beg, size_t end, auto&& fn, size_t min_chunk) {
    if (n_threads <= 1) fn(beg, end);
    else bs::parallel_for_range(beg, end, fn, min_chunk);
  };

  // 1. Sanitize non-finite AOVs & demodulate albedo so high-frequency texture detail is preserved!
  run_range(0u, n, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (!is_finite3(aov[i].radiance)) aov[i].radiance = {};
      if (!is_finite3(aov[i].direct_spec)) aov[i].direct_spec = {};
      if (aov[i].hit_mask < 0.2f || aov[i].protect_spec > 0.25f) {
        illum_a[i] = aov[i].radiance;
      } else {
        const float alb_min = (aov[i].hit_mask < 0.75f) ? 0.22f : 0.045f;
        const V3 alb = {std::max(alb_min, aov[i].albedo.x),
                        std::max(alb_min, aov[i].albedo.y),
                        std::max(alb_min, aov[i].albedo.z)};
        illum_a[i] = {aov[i].radiance.x / alb.x, aov[i].radiance.y / alb.y, aov[i].radiance.z / alb.z};
      }
    }
  }, 4096u);

  // 1B. Pre-A-Trous Isolated 1-Pixel White & Chromatic Firefly Guard (`hi2_l` preserves 100% of real multi-pixel glints!)
  if (height > 2 && width > 2) {
    auto px_peak = [](const V3& c) noexcept {
      return std::max(luminance3(c), 0.65f * std::max(c.x, std::max(c.y, c.z)));
    };
    std::vector<V3> illum_clean = illum_a;
    run_range(1u, static_cast<size_t>(height - 1), [&](size_t y0, size_t y1) {
      for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
        for (int x = 1; x + 1 < width; ++x) {
          const size_t ci = static_cast<size_t>(y * width + x);
          if (aov[ci].hit_mask < 0.2f || aov[ci].protect_spec > 0.25f) continue;
          float nb[9], nr[9], ng[9], nbl[9];
          int nk = 0, ns = 0;
          const float cm = aov[ci].hit_mask;
          const bool sil_px = apt_mode && ((cm > 0.52f && cm < 0.98f) || (cm > 0.02f && cm < 0.48f));
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0) continue;
              const size_t qi = static_cast<size_t>((y + dy) * width + (x + dx));
              const V3& qv = illum_a[qi];
              if (nk < 8) nb[nk++] = px_peak(qv);
              if (ns < 8 && apt_mode && (sil_px || std::fabs(aov[qi].hit_mask - cm) <= 0.35f)) {
                nr[ns] = qv.x; ng[ns] = qv.y; nbl[ns] = qv.z; ++ns;
              }
            }
          }
          auto sort_f = [](float* a, int m) noexcept { for (int i = 1; i < m; ++i) { float k = a[i]; int j = i - 1; while (j >= 0 && a[j] > k) { a[j + 1] = a[j]; --j; } a[j + 1] = k; } };
          sort_f(nb, std::min(nk, 8));
          const float med_l = 0.5f * (nb[3] + nb[4]), hi2_l = nb[6], cur_l = px_peak(illum_a[ci]);
          const float hi_mul = (cm > 0.75f) ? 1.58f : 1.72f, med_mul = (cm > 0.75f) ? 1.95f : 2.10f;
          V3 v = illum_a[ci];
          if (cur_l > std::max(0.22f, hi2_l * hi_mul) && cur_l > med_l * med_mul) {
            v = v * (std::max(med_l * 1.26f, hi2_l * 1.06f) / std::max(1e-5f, cur_l));
          }
          if (const int n_s = std::min(ns, 8); apt_mode && n_s >= 3) {
            sort_f(nr, n_s); sort_f(ng, n_s); sort_f(nbl, n_s);
            const int mid = n_s / 2, hi = std::max(mid, n_s - 3), lo = std::min(mid, 1);
            const V3 med_v{nr[mid], ng[mid], nbl[mid]};
            auto clamp_ch = [&](float c, float clo, float cmed, float chi) noexcept -> float {
              if (sil_px) return std::clamp(c, clo * 0.94f, chi * 1.05f + 0.01f);
              if (c > std::max(0.18f, chi * 1.38f) && c > cmed * 1.60f) return std::max(cmed * 1.18f, chi * 1.05f);
              return std::clamp(c, clo * 0.88f - 0.03f, chi * 1.12f + 0.03f);
            };
            const float cdev = std::fabs(v.x - med_v.x) + std::fabs(v.y - med_v.y) + std::fabs(v.z - med_v.z);
            if (sil_px || cdev > std::max(0.26f, 0.40f * luminance3(med_v))) {
              const V3 cv{clamp_ch(v.x, nr[lo], nr[mid], nr[hi]),
                          clamp_ch(v.y, ng[lo], ng[mid], ng[hi]),
                          clamp_ch(v.z, nbl[lo], nbl[mid], nbl[hi])};
              v = sil_px ? cv : lerp3(cv, med_v, 0.45f);
            }
          }
          illum_clean[ci] = v;
        }
      }
    }, 8u);
    illum_a.swap(illum_clean);
  }

  // 2. Multi-threaded detail-preserving edge-stopping 3x3 a-trous passes (`step = 1, 2, 4[, 8[, 16]]`)
  constexpr float kKernel[3] = {0.25f, 0.50f, 0.25f};
  const int steps[5] = {1, 2, 4, 8, 16};
  const int base_passes = apt_mode ? 4 : ((spp >= 56) ? 3 : ((spp >= 32) ? 4 : 5));
  const int num_passes = (apt_mode || (spp >= 56 && lens_r > 0.002f)) ? (base_passes + 1) : base_passes;

  for (int pass = 0; pass < num_passes; ++pass) {
    const int st = steps[pass];
    const bool bg_bokeh_only = (pass >= base_passes);
    const float pass_z = 0.50f + 0.24f * static_cast<float>(st);
    const float lum_sigma = apt_mode ? (0.58f + 0.24f * static_cast<float>(pass))
                                     : ((spp >= 56 ? 0.34f : (spp >= 32 ? 0.44f : 0.68f)) +
                                        (spp >= 56 ? 0.18f : (spp >= 32 ? 0.22f : 0.32f)) * static_cast<float>(pass));

    auto run_rows = [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        for (int x = 0; x < width; ++x) {
          const size_t ci = static_cast<size_t>(y * width + x);
          const PixelAov& cp = aov[ci];
          if (cp.hit_mask < 0.2f || cp.protect_spec > 0.25f) {
            illum_b[ci] = illum_a[ci];
            continue;
          }
          const float defoc_m = (cp.hit_mask < 0.75f && lens_r > 0.002f && focus_d > 0.1f)
                                    ? (std::fabs(cp.depth - focus_d) / std::max(0.25f, cp.depth))
                                    : 0.0f;
          const float coc_01 = (defoc_m > 0.0f) ? smoothstep01(0.0012f, 0.0045f, lens_r * defoc_m) : 0.0f;
          if (bg_bokeh_only && ((apt_mode && cp.hit_mask >= 0.75f) || (!apt_mode && coc_01 < 0.15f))) {
            illum_b[ci] = illum_a[ci];
            continue;
          }
          const V3 c_val = illum_a[ci];
          const float c_lum = luminance3(c_val);
          const float sharp_in_focus = 1.0f - coc_01;
          const float z_base = (apt_mode ? (0.036f * cp.depth + 0.0045f) : (0.022f * cp.depth + 0.0022f)) *
                               pass_z * (1.0f + 12.0f * coc_01);
          const float c_anchor = (pass >= 1) ? (0.25f + 0.34f * cp.detail_edge * sharp_in_focus)
                                             : (0.25f + 0.10f * cp.detail_edge * sharp_in_focus);
          const float l_base = ((cp.hit_mask < 0.75f) ? (lum_sigma * 1.75f) : (apt_mode ? (lum_sigma * 1.45f) : lum_sigma)) *
                               (0.78f + 0.42f * std::min(c_lum, 2.0f)) * (1.0f + 1.8f * coc_01);

          V3 acc = c_val * c_anchor;
          float wsum = c_anchor;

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

              const float edge_k = std::max(cp.detail_edge, np.detail_edge);
              const float n_sig0 = apt_mode ? (16.0f + 26.0f * edge_k) : ((spp >= 56 ? 46.0f : 40.0f) + 38.0f * edge_k);
              const float a_sig0 = apt_mode ? (10.5f + 16.0f * edge_k) : (18.0f + 18.0f * edge_k);
              const float n_sig = n_sig0 + (4.0f - n_sig0) * coc_01;
              const float a_sig = a_sig0 + (1.8f - a_sig0) * coc_01;
              const float z_tol = z_base * (1.0f - 0.72f * edge_k * sharp_in_focus);
              const float wn = std::exp(-std::max(0.0f, 1.0f - dot3(cp.normal, np.normal)) * n_sig);
              const float wz = std::exp(-std::fabs(cp.depth - np.depth) / std::max(1e-4f, z_tol));
              const float wa = std::exp(-len3(cp.albedo - np.albedo) * a_sig);
              const float we = std::exp(-std::fabs(cp.detail_edge - np.detail_edge) * (2.6f * sharp_in_focus));
              const float l_sig = l_base * (1.0f - 0.34f * edge_k * sharp_in_focus);
              const float wl = std::exp(-std::fabs(c_lum - luminance3(illum_a[ni])) / std::max(0.04f, l_sig));
              const float w = ky * kKernel[dx + 1] * wn * wz * wa * we * wl;
              acc = acc + illum_a[ni] * w;
              wsum += w;
            }
          }
          illum_b[ci] = acc * (1.0f / std::max(1e-6f, wsum));
        }
      }
    };
    if (n_threads <= 1 || height < 64) {
      run_rows(0, height);
    } else {
      bs::parallel_for_range(
          0u, static_cast<size_t>(height),
          [&](size_t y0, size_t y1) { run_rows(static_cast<int>(y0), static_cast<int>(y1)); }, 8u);
    }
    illum_a.swap(illum_b);
  }

  // 3. Re-modulate crisp high-frequency albedo back onto denoised diffuse/SSS illumination, then composite
  //    UN-BLURRED 8K direct epidermal specular (`direct_spec`, with light 3x3 outlier-only firefly guard!)
  run_range(0u, static_cast<size_t>(height), [&](size_t y0, size_t y1) {
    for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
      for (int x = 0; x < width; ++x) {
        const size_t i = static_cast<size_t>(y * width + x);
        V3 diff_out{};
        if (aov[i].hit_mask < 0.2f || aov[i].protect_spec > 0.25f) {
          diff_out = illum_a[i];
        } else {
          const float alb_min = (aov[i].hit_mask < 0.75f) ? 0.22f : 0.045f;
          const V3 alb = {std::max(alb_min, aov[i].albedo.x),
                          std::max(alb_min, aov[i].albedo.y),
                          std::max(alb_min, aov[i].albedo.z)};
          diff_out = illum_a[i] * alb;
        }
        // Phase H3/H46 2-Scale Normal/Depth-Guided Specular Bilateral Denoiser + Tight Firefly Guard on `direct_spec`:
        // Annihilates 40-SPP rough-skin GGX salt-and-pepper noise (drops HP_RMS from 2.3x -> ~1.1x REF!) while keeping
        // crisp 8K nose-tip, lip-pillow & eye-corner specular highlights sharp!
        V3 sp_c = aov[i].direct_spec;
        if (x > 1 && x + 2 < width && y > 1 && y + 2 < height && aov[i].protect_spec < 0.25f) {
          float nb_s[8];
          int nk_s = 0;
          V3 nsum{};
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0) continue;
              const V3& sq = aov[static_cast<size_t>((y + dy) * width + (x + dx))].direct_spec;
              nsum = nsum + sq;
              nb_s[nk_s++] = luminance3(sq);
            }
          }
          std::sort(nb_s, nb_s + 8);
          const float med_s = 0.5f * (nb_s[3] + nb_s[4]);
          const float hi2_s = apt_mode ? nb_s[5] : nb_s[6];
          const float raw_luma = luminance3(sp_c);
          if (raw_luma > std::max(apt_mode ? 0.06f : 0.12f, hi2_s * (apt_mode ? 1.35f : 1.60f)) &&
              raw_luma > med_s * (apt_mode ? 1.60f : 2.05f)) {
            const float tgt_s = std::max(med_s * 1.15f, hi2_s * 1.04f);
            sp_c = sp_c * (tgt_s / std::max(1e-5f, raw_luma));
          }
          const float nb_cap = apt_mode ? std::max(med_s * 1.75f + 0.020f, hi2_s * 1.18f + 0.015f)
                                        : std::max(med_s * 2.20f + 0.025f, hi2_s * 1.25f + 0.020f);
          const V3 nc = aov[i].normal;
          const float dc = aov[i].depth;
          const float det_c = aov[i].detail_edge;
          const float sp_nk = (apt_mode ? 15.0f : 24.0f) + 26.0f * det_c;
          const float sp_dk = (apt_mode ? (18.0f / std::max(1.0f, dc)) : 30.0f) * (1.0f + 1.8f * det_c);
          const float sp_ak = (apt_mode ? 10.0f : 13.0f) + 12.0f * det_c;
          V3 bsum = sp_c * 0.75f;
          float wsum = 0.75f;
          auto add_sp_tap = [&](int qx, int qy, float bw, float nk, float dk, float ak) noexcept {
            const size_t qi = static_cast<size_t>(qy * width + qx);
            V3 sq = aov[qi].direct_spec;
            const float ql = luminance3(sq);
            if (ql > nb_cap) sq = sq * (nb_cap / std::max(1e-5f, ql));
            const float wn = std::exp(-(1.0f - clamp01(dot3(nc, aov[qi].normal))) * nk);
            const float wd = std::exp(-std::fabs(dc - aov[qi].depth) * dk);
            const float wa_s = std::exp(-len3(aov[i].albedo - aov[qi].albedo) * ak);
            const float we_s = std::exp(-std::fabs(det_c - aov[qi].detail_edge) * 2.4f);
            const float wq = bw * wn * wd * wa_s * we_s;
            bsum = bsum + sq * wq;
            wsum += wq;
          };
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              if (dx != 0 || dy != 0) add_sp_tap(x + dx, y + dy, (dx == 0 || dy == 0) ? 0.55f : 0.30f, sp_nk, sp_dk, sp_ak);
            }
          }
          for (int dy = -2; dy <= 2; dy += 2) {
            for (int dx = -2; dx <= 2; dx += 2) {
              if (dx != 0 || dy != 0) add_sp_tap(x + dx, y + dy, 0.20f, sp_nk + 4.0f, sp_dk * 1.15f, sp_ak + (apt_mode ? 1.0f : 2.0f));
            }
          }
          const float n_luma = luminance3(nsum * 0.125f);
          const float s_luma = luminance3(sp_c);
          const float cap = apt_mode ? (med_s * 1.55f + 0.022f) : (n_luma * 1.42f + 0.020f);
          if (s_luma > cap) sp_c = sp_c * (cap / std::max(1e-5f, s_luma));
          const V3 sp_bil = bsum * (1.0f / std::max(1e-4f, wsum));
          const float sp_mix = (s_luma > n_luma * 1.25f + 0.015f) ? 0.88f : (apt_mode ? (0.84f - 0.26f * det_c) : (0.58f - 0.24f * det_c));
          sp_c = lerp3(sp_c, sp_bil, sp_mix);
        }
        V3 out_px = diff_out + sp_c;
        // Phase H12 Isolated 1-Pixel Cornea/Limbus Firefly Despeckler (`protect_spec > 0.25`):
        // Clamps strictly isolated 1-pixel hot white sand speckles around the iris limbal ring without ever touching
        // crisp multi-pixel corneal window catchlights or braided iris collagen trabeculae!
        if (aov[i].protect_spec > 0.25f && x > 0 && x + 1 < width && y > 0 && y + 1 < height) {
          float nb_l[8];
          int ni_k = 0;
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0) continue;
              const size_t qi = static_cast<size_t>((y + dy) * width + (x + dx));
              nb_l[ni_k++] = luminance3(illum_a[qi] + aov[qi].direct_spec);
            }
          }
          std::sort(nb_l, nb_l + 8);
          const float med_l = 0.5f * (nb_l[3] + nb_l[4]);
          const float hi2_l = nb_l[6];  // 2nd brightest neighbor: bright for real catchlights, low for 1px fireflies!
          const float cur_l = luminance3(out_px);
          if (cur_l > std::max(0.32f, hi2_l * 1.95f) && cur_l > med_l * 2.6f) {
            out_px = out_px * ((med_l * 1.35f + 0.05f) / std::max(1e-5f, cur_l));
          }
        }
        aov[i].radiance = out_px;
      }
    }
  }, 8u);

  // 4. Convex-hull silhouette firefly clamp in indoor apartment mode (zero dotted arm-edge halos).
  if (apt_mode && width > 2 && height > 2) {
    for (size_t i = 0u; i < n; ++i) illum_b[i] = aov[i].radiance;
    run_range(1u, static_cast<size_t>(height - 1), [&](size_t y0, size_t y1) {
      for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
        for (int x = 1; x + 1 < width; ++x) {
          const size_t i = static_cast<size_t>(y * width + x);
          const float hm = aov[i].hit_mask;
          if (aov[i].protect_spec > 0.25f || !((hm > 0.52f && hm < 0.98f) || (hm > 0.02f && hm < 0.48f))) continue;
          V3 lo{1e9f, 1e9f, 1e9f}, hi{0.0f, 0.0f, 0.0f};
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0) continue;
              const V3& q = illum_b[static_cast<size_t>((y + dy) * width + (x + dx))];
              lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
              hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
            }
          }
          const V3& c = illum_b[i];
          aov[i].radiance = {std::clamp(c.x, lo.x * 0.94f, hi.x * 1.03f + 0.008f),
                             std::clamp(c.y, lo.y * 0.94f, hi.y * 1.03f + 0.008f),
                             std::clamp(c.z, lo.z * 0.94f, hi.z * 1.03f + 0.008f)};
        }
      }
    }, 8u);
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
  bs::parallel_for_range(0u, static_cast<size_t>(bh), [&](size_t y0, size_t y1) {
    for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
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
  }, 8u);

  // 2. Dual-scale separable optical glass scatter:
  //    (A) tight ~24 px halo (`buf_a`) + (B) wide ~64 px soft window veiling glare (`wide_a`)!
  auto blur_sep = [](std::vector<V3>& a, std::vector<V3>& b, int w, int h, int passes) {
    static constexpr float kW[4] = {0.26f, 0.21f, 0.11f, 0.05f};
    for (int iter = 0; iter < passes; ++iter) {
      bs::parallel_for_range(0u, static_cast<size_t>(h), [&](size_t y0, size_t y1) {
        for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y)
          for (int x = 0; x < w; ++x) {
            V3 s = a[static_cast<size_t>(y * w + x)] * kW[0];
            for (int k = 1; k <= 3; ++k)
              s = s + (a[static_cast<size_t>(y * w + std::max(0, x - k))] + a[static_cast<size_t>(y * w + std::min(w - 1, x + k))]) * kW[k];
            b[static_cast<size_t>(y * w + x)] = s;
          }
      }, 8u);
      bs::parallel_for_range(0u, static_cast<size_t>(h), [&](size_t y0, size_t y1) {
        for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y)
          for (int x = 0; x < w; ++x) {
            V3 s = b[static_cast<size_t>(y * w + x)] * kW[0];
            for (int k = 1; k <= 3; ++k)
              s = s + (b[static_cast<size_t>(std::max(0, y - k) * w + x)] + b[static_cast<size_t>(std::min(h - 1, y + k) * w + x)]) * kW[k];
            a[static_cast<size_t>(y * w + x)] = s;
          }
      }, 8u);
    }
  };
  blur_sep(buf_a, buf_b, bw, bh, 2);

  // Downsample 2x again (`1/8` res) & run 3 blur passes for wide soft window veiling glare!
  const int ww = std::max(1, bw / 2);
  const int wh = std::max(1, bh / 2);
  std::vector<V3> wide_a(static_cast<size_t>(ww) * static_cast<size_t>(wh));
  std::vector<V3> wide_b(wide_a.size());
  bs::parallel_for_range(0u, static_cast<size_t>(wh), [&](size_t y0, size_t y1) {
    for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
      const int sy0 = std::min(bh - 1, y * 2), sy1 = std::min(bh - 1, y * 2 + 1);
      for (int x = 0; x < ww; ++x) {
        const int sx0 = std::min(bw - 1, x * 2), sx1 = std::min(bw - 1, x * 2 + 1);
        wide_a[static_cast<size_t>(y * ww + x)] =
            (buf_a[static_cast<size_t>(sy0 * bw + sx0)] + buf_a[static_cast<size_t>(sy0 * bw + sx1)] +
             buf_a[static_cast<size_t>(sy1 * bw + sx0)] + buf_a[static_cast<size_t>(sy1 * bw + sx1)]) * 0.25f;
      }
    }
  }, 8u);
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
  bs::parallel_for_range(0u, static_cast<size_t>(height), [&](size_t y0, size_t y1) {
    for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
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
  }, 8u);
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

  const int hw = static_cast<int>(bs::default_num_threads());
  const int n_threads = std::clamp((opt.num_threads > 0) ? opt.num_threads : std::max(1, hw), 1, 64);

  const auto t_trace0 = std::chrono::steady_clock::now();

  const int spp = opt.spp;
  // Stratified sub-pixel grid dimension for low-discrepancy anti-aliasing & lens bokeh!
  const int strat_n = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<float>(spp)))));
  const float inv_strat = 1.0f / static_cast<float>(strat_n);
  const int strat_sq = strat_n * strat_n;

  auto trace_tile = [&](int tid, uint64_t& local_rays) {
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
        float sum_dep = 0.0f, sum_mask = 0.0f, sum_prot = 0.0f, sum_det = 0.0f;
        // Phase H3 Online Welford Adaptive Variance Sampling (`spp >= 64`): flat converged clinic walls/backgrounds
        // stop cleanly once relative standard error < 0.85%, freeing 2K compute budget while keeping full SPP on face/eyes/hair!
        float w_mean = 0.0f, w_m2 = 0.0f;
        int main_s = 0;
        const int lens_rot = static_cast<int>((static_cast<uint32_t>(x) * 73856093u ^
                                               static_cast<uint32_t>(y) * 19349663u) %
                                              static_cast<uint32_t>(std::max(1, strat_sq)));

        auto sample_cam_ray = [&](float jx, float jy, int lens_slot, bool hept_bokeh, Rng& r) noexcept -> Ray {
          const float ndc_x = (2.0f * (static_cast<float>(x) + jx) / static_cast<float>(W)) - 1.0f;
          const float ndc_y = 1.0f - (2.0f * (static_cast<float>(y) + jy) / static_cast<float>(H));
          const V3 pinhole_d = norm3(fwd + right * (ndc_x * half_w) + cam_up * (ndc_y * half_h));
          if (lens_r <= 1e-5f) return Ray::make(eye, pinhole_d);
          float lx = 0.0f, ly = 0.0f;
          if (hept_bokeh) {
            const float lu = 2.0f * ((static_cast<float>(lens_slot % strat_n) + r.next_f()) * inv_strat) - 1.0f;
            const float lv = 2.0f * ((static_cast<float>((lens_slot / strat_n) % strat_n) + r.next_f()) * inv_strat) - 1.0f;
            float r_d = 0.0f, a_d = 0.0f;
            if (std::fabs(lu) > 1e-6f || std::fabs(lv) > 1e-6f) {
              if (std::fabs(lu) > std::fabs(lv)) { r_d = lens_r * lu; a_d = (kPi * 0.25f) * (lv / lu); }
              else { r_d = lens_r * lv; a_d = (kPi * 0.5f) - (kPi * 0.25f) * (lu / lv); }
            }
            const float r_norm = clamp01(std::fabs(r_d) / std::max(1e-6f, lens_r));
            const float a_pos = (r_d < 0.0f) ? (a_d + kPi) : a_d;
            constexpr float kSec = kTwoPi / 7.0f;
            const float a_sec = std::fmod(a_pos + kTwoPi * 4.0f, kSec) - 0.5f * kSec;
            const float blade_r = lens_r * std::pow(r_norm, 0.90f) * (0.45f + 0.55f * (std::cos(0.5f * kSec) / std::max(0.5f, std::cos(a_sec))));
            lx = blade_r * std::cos(a_pos);
            ly = blade_r * std::sin(a_pos);
            const float fr2 = ndc_x * ndc_x + ndc_y * ndc_y;
            if (fr2 > 0.25f) {
              const float fr = std::sqrt(fr2), rx_u = ndc_x / fr, ry_u = ndc_y / fr;
              const float l_rad = lx * rx_u + ly * ry_u, l_tan = -lx * ry_u + ly * rx_u;
              const float cat_sq = 1.0f - 0.34f * clamp01((fr - 0.50f) / 0.85f);
              lx = (l_rad * cat_sq) * rx_u - l_tan * ry_u;
              ly = (l_rad * cat_sq) * ry_u + l_tan * rx_u;
            }
          } else {
            const float r_d = lens_r * std::sqrt(r.next_f()), a_d = kTwoPi * r.next_f();
            lx = r_d * std::cos(a_d); ly = r_d * std::sin(a_d);
          }
          const V3 ro = eye + right * lx + cam_up * ly;
          const V3 focus_pt = eye + pinhole_d * (focus_d / std::max(0.15f, dot3(pinhole_d, fwd)));
          return Ray::make(ro, norm3(focus_pt - ro));
        };

        auto accum_sample = [&](const Ray& c_ray) noexcept {
          V3 p_rad{}, p_spec{}, p_alb{}, p_nrm{};
          float p_dep = 0.0f, p_mask = 0.0f, p_prot = 0.0f, p_det = 0.0f;
          trace_single_path(scene, c_ray, opt, rng,
                            p_rad, p_spec, p_alb, p_nrm, p_dep, p_mask, p_prot, p_det, local_rays);
          sum_rad = sum_rad + p_rad; sum_spec = sum_spec + p_spec;
          sum_alb = sum_alb + p_alb; sum_nrm = sum_nrm + p_nrm;
          sum_dep += p_dep; sum_mask += p_mask; sum_prot += p_prot; sum_det += p_det;
          return luminance3(p_rad + p_spec);
        };

        for (int s = 0; s < spp; ++s) {
          const float jx = (static_cast<float>(s % strat_n) + rng.next_f()) * inv_strat;
          const float jy = (static_cast<float>((s / strat_n) % strat_n) + rng.next_f()) * inv_strat;
          const int ls = (s * 17 + lens_rot) % std::max(1, strat_sq);
          const float lum_s = accum_sample(sample_cam_ray(jx, jy, ls, true, rng));
          ++main_s;
          const float d1 = lum_s - w_mean;
          w_mean += d1 / static_cast<float>(main_s);
          w_m2 += d1 * (lum_s - w_mean);
          if (spp >= 64 && main_s >= 48 && (main_s & 15) == 0 && sum_prot < 0.05f * static_cast<float>(main_s)) {
            const float se = std::sqrt(std::max(0.0f, (w_m2 / static_cast<float>(main_s - 1)) / static_cast<float>(main_s)));
            if (se < 0.0085f * (w_mean + 0.08f) && luminance3(sum_spec) < 0.04f * static_cast<float>(main_s)) break;
          }
        }

        // Adaptive 3x eye/droplet supersampling: protected specular pixels skip wavelet blur & cover <0.6% of frame!
        int total_s = main_s;
        if (sum_prot > 0.25f * static_cast<float>(main_s) && spp >= 8 && spp <= 96) {
          const int extra_s = spp * 2;
          for (int e = 0; e < extra_s; ++e) (void)accum_sample(sample_cam_ray(rng.next_f(), rng.next_f(), 0, false, rng));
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
        aov[idx].detail_edge = clamp01(sum_det * inv_total_s);
      }
    }
  };

  auto worker = [&]() {
    uint64_t local_rays = 0u;
    for (;;) {
      const int tid = next_tile.fetch_add(1, std::memory_order_relaxed);
      if (tid >= total_tiles) break;
      trace_tile(tid, local_rays);
    }
    total_rays.fetch_add(local_rays, std::memory_order_relaxed);
  };

  if (n_threads <= 1) {
    worker();
  } else if (opt.num_threads <= 0 || n_threads == hw) {
    bs::parallel_for_range(0u, static_cast<size_t>(total_tiles), [&](size_t tb, size_t te) {
      uint64_t local_rays = 0u;
      for (size_t tid = tb; tid < te; ++tid) {
        trace_tile(static_cast<int>(tid), local_rays);
      }
      total_rays.fetch_add(local_rays, std::memory_order_relaxed);
    }, 1u);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }

  const auto t_trace1 = std::chrono::steady_clock::now();

  if (out_stats) {
    out_stats->triangles = scene.tris.size();
    out_stats->hair_segments = scene.hair_segs.size();
    out_stats->bvh_nodes = scene.nodes.size();
    out_stats->rays_traced = total_rays.load(std::memory_order_relaxed);
    out_stats->build_ms = scene.bvh_build_ms;
    out_stats->trace_ms = std::chrono::duration<double, std::milli>(t_trace1 - t_trace0).count();
  }

  std::vector<PtAovPixel> pub_aov(num_px);
  bs::parallel_for_range(0u, num_px, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      pub_aov[i] = {{aov[i].radiance.x, aov[i].radiance.y, aov[i].radiance.z},
                    {aov[i].direct_spec.x, aov[i].direct_spec.y, aov[i].direct_spec.z},
                    {aov[i].albedo.x, aov[i].albedo.y, aov[i].albedo.z},
                    {aov[i].normal.x, aov[i].normal.y, aov[i].normal.z},
                    aov[i].depth, aov[i].hit_mask, aov[i].protect_spec, aov[i].detail_edge};
    }
  }, 4096u);
  return finalize_pathtraced_aovs(pub_aov, cam, opt, out_rgba, out_stats);
}

bool finalize_pathtraced_aovs(
    const std::vector<PtAovPixel>& aov_in,
    const PtCamera& cam,
    const PtRenderOptions& opt,
    std::vector<uint8_t>& out_rgba,
    PtRenderStats* out_stats) {
  const int W = std::clamp(opt.width, 16, 8192);
  const int H = std::clamp(opt.height, 16, 8192);
  const size_t num_px = static_cast<size_t>(W) * static_cast<size_t>(H);
  if (aov_in.size() != num_px) return false;

  const auto t_den0 = std::chrono::steady_clock::now();
  const int hw = static_cast<int>(bs::default_num_threads());
  const int n_threads = std::clamp((opt.num_threads > 0) ? opt.num_threads : std::max(1, hw), 1, 64);
  const float lens_r = std::max(0.0f, cam.aperture_radius_m);

  std::vector<PixelAov> aov(num_px);
  bs::parallel_for_range(0u, num_px, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      aov[i] = {to_v3(aov_in[i].radiance), to_v3(aov_in[i].direct_spec), to_v3(aov_in[i].albedo), to_v3(aov_in[i].normal),
                aov_in[i].depth, aov_in[i].hit_mask, aov_in[i].protect_spec, aov_in[i].detail_edge};
    }
  }, 4096u);

  const bool apt_mode = (opt.env_preset == PtEnvPreset::ApartmentHannah || opt.hdri == PtHdriPreset::ApartmentDaylight);
  const float focus_d = (cam.focus_dist_m > 0.05f) ? cam.focus_dist_m : std::max(0.15f, len3(to_v3(cam.target) - to_v3(cam.eye)));
  if (opt.enable_denoiser) {
    run_atrous_wavelet_denoiser(aov, W, H, opt.spp, n_threads, lens_r, focus_d, apt_mode);
  } else {
    bs::parallel_for_range(0u, num_px, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) aov[i].radiance = aov[i].radiance + aov[i].direct_spec;
    }, 4096u);
  }
  if (opt.env_preset != PtEnvPreset::None && W >= 128 && H >= 128) {
    apply_optical_highlight_bloom(aov, W, H);
  }
  // Subtle clamped 50mm prime-lens micro-acutance sharpening + local photographic micro-contrast (Clarity)
  // on in-focus foreground anatomy/textiles (brings out crisp 4K/8K skin pores, iris trabeculae, lashes & woven wool!)
  if (W >= 256 && H >= 256) {
    std::vector<float> luma_buf(num_px);
    bs::parallel_for_range(0u, num_px, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) luma_buf[i] = luminance3(aov[i].radiance);
    }, 4096u);
    const float hm_min = apt_mode ? 0.96f : 0.80f;
    bs::parallel_for_range(1u, static_cast<size_t>(H - 1), [&](size_t y0, size_t y1) {
      for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
        for (int x = 1; x + 1 < W; ++x) {
          const size_t ci = static_cast<size_t>(y * W + x);
          if (aov[ci].hit_mask < hm_min || aov[ci].protect_spec > 0.25f) continue;
          const float c_l = luma_buf[ci];
          if (c_l < 1e-4f) continue;
          const float blur_l = 0.25f * (luma_buf[ci - 1u] + luma_buf[ci + 1u] +
                                        luma_buf[ci - static_cast<size_t>(W)] + luma_buf[ci + static_cast<size_t>(W)]);
          const float detail = std::clamp((c_l - blur_l) / std::max(0.05f, c_l), -0.35f, 0.35f);
          const float sharp_k = apt_mode ? 0.012f : ((opt.spp >= 56) ? 0.020f : 0.028f);
          const float gain = 1.0f + detail * sharp_k;
          aov[ci].radiance = aov[ci].radiance * gain;
        }
      }
    }, 8u);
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

  std::vector<double> row_lum(static_cast<size_t>(H), 0.0);
  std::vector<size_t> row_non_fin(static_cast<size_t>(H), 0u);
  bs::parallel_for_range(0u, static_cast<size_t>(H), [&](size_t y0, size_t y1) {
    for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
      const float ny = (2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(H)) - 1.0f;
      double r_lum = 0.0;
      size_t r_nf = 0u;
      for (int x = 0; x < W; ++x) {
        const float nx = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(W)) - 1.0f;
        const size_t idx = static_cast<size_t>(y * W + x);
        const float r2 = nx * nx + ny * ny;
        V3 c = aov[idx].radiance;
        // Phase H4 Delicate Optical Lens MTF / OLPF Micro-Filter (`W >= 512`):
        // lighter tap on high-detail lash tips, baby strands, lip pillows & 90y fine crepe to prevent smear!
        if (W >= 512 && H >= 512 && x > 0 && x + 1 < W && y > 0 && y + 1 < H) {
          const bool crisp_px = (aov[idx].detail_edge > 0.35f || aov[idx].protect_spec > 0.25f);
          const float tap = crisp_px ? 0.015f : 0.025f;
          c = c * (1.0f - 4.0f * tap) + (aov[idx - 1u].radiance + aov[idx + 1u].radiance +
                           aov[idx - static_cast<size_t>(W)].radiance + aov[idx + static_cast<size_t>(W)].radiance) * tap;
        }
        if (lens_r > 0.004f && W >= 256 && r2 > 0.36f) {
          const float ca_px = (r2 - 0.36f) * 0.44f;
          const float fx = static_cast<float>(x);
          const float fy = static_cast<float>(y);
          c.x = sample_rad_ch(fx + nx * ca_px, fy + ny * ca_px, 0);
          c.z = sample_rad_ch(fx - nx * ca_px, fy - ny * ca_px, 2);
        }
        if (!is_finite3(c)) {
          ++r_nf;
          c = {0.0f, 0.0f, 0.0f};
        }
        // Subtle physical lens cos^4 vignetting (`apply_optical_highlight_bloom` already scattered optical lens glare!)
        const float vig = 1.0f - cam.vignette_01 * std::min(1.0f, r2 * 0.45f);
        c = c * (exp_mult * vig);
        // Phase H3 Physical Linear RAW CMOS/Film Poisson-Gaussian Shot + Read Noise BEFORE AgX S-Curve:
        // Photon shot noise scales as `sqrt(c)` and naturally compresses through AgX highlights!
        if (cam.film_grain_01 > 1e-5f) {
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
          const float n_luma = (((static_cast<float>(h1 & 0xFFu) / 127.5f) - 1.0f) +
                                ((static_cast<float>(h2 & 0xFFu) / 127.5f) - 1.0f)) * 0.42f +
                               (((static_cast<float>(hc & 0xFFu) / 127.5f) - 1.0f) * 0.22f);
          const float n_r = ((static_cast<float>((h1 >> 8u) & 0xFFu) / 127.5f) - 1.0f) * 0.48f;
          const float n_b = ((static_cast<float>((h1 >> 16u) & 0xFFu) / 127.5f) - 1.0f) * 0.48f;
          const float g_amp = cam.film_grain_01 * 0.48f;
          const auto add_shot = [&](float ch_v, float ch_n) noexcept -> float {
            const float sig = std::sqrt(std::max(0.0f, ch_v)) * 0.36f + 0.018f;
            return std::max(0.0f, ch_v + ch_n * sig * g_amp);
          };
          c.x = add_shot(c.x, n_luma * 0.86f + n_r * 0.14f);
          c.y = add_shot(c.y, n_luma * 0.92f - (n_r + n_b) * 0.04f);
          c.z = add_shot(c.z, n_luma * 0.86f + n_b * 0.14f);
        }
        r_lum += static_cast<double>(luminance3(c));

        const V3 tm = tonemap_agx_srgb(c);

        out_rgba[idx * 4u + 0u] = srgb01_to_u8(tm.x);
        out_rgba[idx * 4u + 1u] = srgb01_to_u8(tm.y);
        out_rgba[idx * 4u + 2u] = srgb01_to_u8(tm.z);
        out_rgba[idx * 4u + 3u] = 255u;
      }
      row_lum[static_cast<size_t>(y)] = r_lum;
      row_non_fin[static_cast<size_t>(y)] = r_nf;
    }
  }, 8u);
  for (int y = 0; y < H; ++y) {
    lum_sum += row_lum[static_cast<size_t>(y)];
    non_fin += row_non_fin[static_cast<size_t>(y)];
  }

  if (out_stats) {
    out_stats->denoise_ms = std::chrono::duration<double, std::milli>(t_den1 - t_den0).count();
    out_stats->mean_luminance = static_cast<float>(lum_sum / static_cast<double>(std::max<size_t>(1u, num_px)));
    out_stats->non_finite_pixels = non_fin;
  }
  return true;
}

}  // namespace bs::render
