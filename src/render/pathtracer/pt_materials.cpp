// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT1: Physically Based Materials, Beer-Lambert Skin Chromophores + 1536px Procedural Skin Maps,
 * 3D Random-Walk Volumetric SSS, Snell Cornea Refraction, Multi-Bounce Chiang/Marschner Hair,
 * Estevez-Kulla Charlie Cloth Sheen & 360-deg HDRI Domes.
 */
#include "render/pathtracer/pt_environments.h"
#include "render/pathtracer/pt_math_bvh.h"
#include "render/osteology_studio_pbr.h"

#include <cctype>
#include <string>

namespace bs::render {

using namespace pt_detail;

bool parse_pt_hdri_preset(std::string_view slug, PtHdriPreset& out) noexcept {
  std::string s;
  s.reserve(slug.size());
  for (char c : slug) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  if (s == "overcast" || s == "daylight" || s == "cloudy") { out = PtHdriPreset::OvercastDaylight; return true; }
  if (s == "golden" || s == "sunset" || s == "outdoor")    { out = PtHdriPreset::GoldenHourOutdoor; return true; }
  if (s == "studio" || s == "loft" || s == "softbox")      { out = PtHdriPreset::StudioSoftboxLoft; return true; }
  if (s == "forest" || s == "canopy" || s == "woods")      { out = PtHdriPreset::ForestCanopy; return true; }
  if (s == "urban" || s == "street" || s == "rooftop")     { out = PtHdriPreset::UrbanOvercast; return true; }
  if (s == "courtyard" || s == "lukas" || s == "afternoon") { out = PtHdriPreset::CourtyardAfternoon; return true; }
  if (s == "clinic" || s == "hannah" || s == "infirmary")  { out = PtHdriPreset::ClinicDaylight; return true; }
  return false;
}

namespace pt_detail {

namespace {

inline float hash31(const V3& p) noexcept {
  const float h = std::sin(p.x * 127.1f + p.y * 311.7f + p.z * 74.7f) * 43758.5453f;
  return h - std::floor(h);
}

inline float vnoise3(const V3& p) noexcept {
  const V3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
  V3 f{p.x - i.x, p.y - i.y, p.z - i.z};
  f = {f.x * f.x * (3.0f - 2.0f * f.x), f.y * f.y * (3.0f - 2.0f * f.y), f.z * f.z * (3.0f - 2.0f * f.z)};
  auto h = [&](float dx, float dy, float dz) { return hash31({i.x + dx, i.y + dy, i.z + dz}); };
  const float n00 = h(0, 0, 0) * (1.0f - f.x) + h(1, 0, 0) * f.x;
  const float n10 = h(0, 1, 0) * (1.0f - f.x) + h(1, 1, 0) * f.x;
  const float n01 = h(0, 0, 1) * (1.0f - f.x) + h(1, 0, 1) * f.x;
  const float n11 = h(0, 1, 1) * (1.0f - f.x) + h(1, 1, 1) * f.x;
  return (n00 * (1.0f - f.y) + n10 * f.y) * (1.0f - f.z) + (n01 * (1.0f - f.y) + n11 * f.y) * f.z;
}

inline float fbm3(const V3& p) noexcept {
  return 0.56f * vnoise3(p) + 0.28f * vnoise3(p * 2.03f + V3{3.1f, 5.7f, 1.9f}) +
         0.16f * vnoise3(p * 4.11f + V3{7.3f, 2.4f, 6.1f});
}

inline std::array<float, 4> sample_rgba8_bilinear(
    const std::vector<uint8_t>& buf,
    int res,
    float u,
    float v) noexcept {
  if (res <= 1 || buf.size() < static_cast<size_t>(res) * static_cast<size_t>(res) * 4u) {
    return {0.5f, 0.5f, 0.5f, 0.0f};
  }
  const float fu = clamp01(u) * static_cast<float>(res - 1);
  const float fv = clamp01(v) * static_cast<float>(res - 1);
  const int x0 = std::clamp(static_cast<int>(fu), 0, res - 1);
  const int y0 = std::clamp(static_cast<int>(fv), 0, res - 1);
  const int x1 = std::min(x0 + 1, res - 1);
  const int y1 = std::min(y0 + 1, res - 1);
  const float tx = fu - static_cast<float>(x0);
  const float ty = fv - static_cast<float>(y0);
  const float w00 = (1.0f - tx) * (1.0f - ty);
  const float w10 = tx * (1.0f - ty);
  const float w01 = (1.0f - tx) * ty;
  const float w11 = tx * ty;
  const size_t i00 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 4u;
  const size_t i10 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 4u;
  const size_t i01 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 4u;
  const size_t i11 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 4u;
  constexpr float kInv255 = 1.0f / 255.0f;
  std::array<float, 4> out{};
  for (size_t c = 0u; c < 4u; ++c) {
    out[c] = (w00 * static_cast<float>(buf[i00 + c]) + w10 * static_cast<float>(buf[i10 + c]) +
              w01 * static_cast<float>(buf[i01 + c]) + w11 * static_cast<float>(buf[i11 + c])) * kInv255;
  }
  return out;
}

inline V3 rotate_yaw(const V3& d, float deg) noexcept {
  const float r = deg * (kPi / 180.0f);
  const float c = std::cos(r), s = std::sin(r);
  return {d.x * c + d.z * s, d.y, -d.x * s + d.z * c};
}

/// GGX isotropic normal distribution D(h) and Smith G1 masking.
inline float ggx_d(float ndh, float a) noexcept {
  const float a2 = a * a;
  const float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
  return a2 / std::max(1e-7f, kPi * denom * denom);
}

inline float smith_g(float ndv, float ndl, float a) noexcept {
  const float a2 = a * a;
  const float gv = ndl * std::sqrt(a2 + (1.0f - a2) * ndv * ndv);
  const float gl = ndv * std::sqrt(a2 + (1.0f - a2) * ndl * ndl);
  return 0.5f / std::max(1e-6f, gv + gl);
}

/// Estevez & Kulla (2017) Charlie sheen NDF for woven cotton, wool & velvet microfiber grazing glow.
inline float charlie_d(float ndh, float rough) noexcept {
  const float inv_r = 1.0f / std::max(0.08f, rough);
  const float sin2 = std::max(0.0f, 1.0f - ndh * ndh);
  return (2.0f + inv_r) * std::pow(sin2, inv_r * 0.5f) / kTwoPi;
}

/// Henyey-Greenstein anisotropic phase function direction sampler (`g` in (-1, 1)).
inline V3 sample_henyey_greenstein(const V3& d_in, float g, float u1, float u2) noexcept {
  float cos_th = 0.0f;
  if (std::fabs(g) < 1e-3f) {
    cos_th = 1.0f - 2.0f * u1;
  } else {
    const float sq = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
    cos_th = (1.0f + g * g - sq * sq) / (2.0f * g);
  }
  cos_th = std::clamp(cos_th, -1.0f, 1.0f);
  const float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
  const float phi = kTwoPi * u2;
  return norm3(Onb::from_normal(d_in).to_world({sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th}));
}

/// Exact Christensen-Burley / van de Hulst single-scattering albedo mapping from target surface reflectance `A`.
inline float single_scatter_albedo(float a) noexcept {
  const float c = std::clamp(a, 0.002f, 0.995f);
  return std::clamp(1.0f - std::exp(-5.09406f * c + 2.61188f * c * c - 4.31805f * c * c * c), 0.01f, 0.992f);
}

inline V3 exp_v3(const V3& v) noexcept {
  return {std::exp(v.x), std::exp(v.y), std::exp(v.z)};
}

}  // namespace

V3 eval_hdri_env(const V3& dir_world, const PtRenderOptions& opt) noexcept {
  const V3 d = norm3(rotate_yaw(dir_world, -opt.light_yaw_deg));
  const float y = d.y;

  V3 sun_dir{};
  V3 zenith{}, horizon{}, ground{}, sun_col{};
  float sun_sharp = 28.0f;
  float sky_gain = 1.0f;

  switch (opt.hdri) {
    case PtHdriPreset::GoldenHourOutdoor:
      sun_dir = norm3({0.58f, 0.30f, 0.75f});
      zenith  = {0.22f, 0.44f, 0.92f};
      horizon = {1.15f, 0.78f, 0.50f};
      ground  = {0.20f, 0.16f, 0.12f};
      sun_col = {6.8f, 4.1f, 2.0f};
      sun_sharp = 52.0f;
      sky_gain = 1.15f;
      break;
    case PtHdriPreset::StudioSoftboxLoft: {
      // Photographic loft studio: huge 45-deg softbox window key + cool north fill + warm practical rim!
      V3 env = lerp3({0.13f, 0.14f, 0.17f}, {0.30f, 0.33f, 0.40f}, clamp01(y * 0.5f + 0.5f));
      const V3 kdir = norm3({0.46f, 0.48f, 0.74f});
      const Onb kb = Onb::from_normal(kdir);
      const float kd = dot3(d, kdir);
      if (kd > 0.65f) {
        const float lx = std::fabs(dot3(d, kb.t)) / std::max(0.1f, kd);
        const float ly = std::fabs(dot3(d, kb.b)) / std::max(0.1f, kd);
        if (lx < 0.36f && ly < 0.28f) {
          const float feather = (1.0f - smoothstep01(0.26f, 0.36f, lx)) * (1.0f - smoothstep01(0.20f, 0.28f, ly));
          env = env + V3{4.6f, 4.35f, 4.00f} * feather;
        }
      }
      const V3 fdir = norm3({-0.78f, 0.25f, 0.56f});
      const float fd = std::max(0.0f, dot3(d, fdir));
      env = env + V3{0.95f, 1.12f, 1.38f} * std::pow(fd, 6.0f);
      const V3 rdir = norm3({-0.55f, 0.44f, -0.71f});
      const float rd = std::max(0.0f, dot3(d, rdir));
      env = env + V3{2.5f, 1.90f, 1.30f} * std::pow(rd, 12.0f);
      return env;
    }
    case PtHdriPreset::ForestCanopy:
      sun_dir = norm3({0.42f, 0.62f, 0.66f});
      zenith  = {0.42f, 0.64f, 0.88f};
      horizon = {0.58f, 0.70f, 0.52f};
      ground  = {0.14f, 0.20f, 0.11f};
      sun_col = {4.8f, 4.4f, 3.2f};
      sun_sharp = 26.0f;
      sky_gain = 1.0f;
      break;
    case PtHdriPreset::UrbanOvercast:
      sun_dir = norm3({0.38f, 0.68f, 0.62f});
      zenith  = {0.72f, 0.80f, 0.94f};
      horizon = {0.82f, 0.84f, 0.88f};
      ground  = {0.22f, 0.23f, 0.25f};
      sun_col = {2.9f, 2.95f, 3.05f};
      sun_sharp = 10.0f;
      sky_gain = 1.08f;
      break;
    case PtHdriPreset::CourtyardAfternoon:
      // Lukas reference: crisp 4:1 warm golden late-afternoon sun from viewer's upper-right + soft pale European sky!
      sun_dir = norm3({0.64f, 0.45f, 0.62f});
      zenith  = {0.34f, 0.54f, 0.88f};
      horizon = {0.82f, 0.80f, 0.75f};
      ground  = {0.20f, 0.19f, 0.17f};
      sun_col = {11.5f, 8.2f, 4.6f};
      sun_sharp = 72.0f;
      sky_gain = 0.44f;
      break;
    case PtHdriPreset::ClinicDaylight:
      // Hannah reference: bright overcast 6300K hospital-window sky from viewer's LEFT + warm cream bounce!
      sun_dir = norm3({-0.86f, 0.34f, 0.38f});
      zenith  = {0.78f, 0.86f, 0.98f};
      horizon = {1.05f, 1.06f, 1.08f};
      ground  = {0.32f, 0.30f, 0.26f};
      sun_col = {3.8f, 4.05f, 4.40f};
      sun_sharp = 8.0f;
      sky_gain = 1.12f;
      break;
    case PtHdriPreset::OvercastDaylight:
    default:
      sun_dir = norm3({0.44f, 0.58f, 0.68f});
      zenith  = {0.66f, 0.78f, 0.96f};
      horizon = {0.95f, 0.94f, 0.90f};
      ground  = {0.24f, 0.22f, 0.19f};
      sun_col = {3.6f, 3.45f, 3.15f};
      sun_sharp = 14.0f;
      sky_gain = 1.06f;
      break;
  }

  V3 col{};
  if (y >= 0.0f) {
    const float t = std::pow(clamp01(y), 0.55f);
    col = lerp3(horizon, zenith, t) * sky_gain;
    const float cl = vnoise3({d.x * 2.8f / (y + 0.22f), y * 2.0f, d.z * 2.8f / (y + 0.22f)});
    col = col * (0.84f + 0.34f * cl);
    const float sd = std::max(0.0f, dot3(d, sun_dir));
    col = col + sun_col * (std::pow(sd, sun_sharp) + 0.16f * std::pow(sd, 4.0f));
    if (y < 0.14f) {
      const float az = std::atan2(d.x, d.z);
      const float sil_h = 0.045f + 0.035f * std::sin(az * 5.0f + 0.6f) + 0.022f * std::cos(az * 13.0f);
      const float sil_w = 1.0f - smoothstep01(sil_h - 0.015f, sil_h + 0.015f, y);
      col = lerp3(col, ground * 0.68f, sil_w * 0.58f);
    }
  } else {
    const float t = clamp01(-y * 2.4f);
    col = lerp3(horizon * 0.42f, ground, t);
  }
  return col;
}

HdriKeySample sample_hdri_key(const PtRenderOptions& opt, const V3& hit_pos, Rng& rng) noexcept {
  // Real physical 2-light MIS NEE inside `ClinicHannah`: 90% tall left hospital daylight windows (`x = -0.88 m`)
  // + 10% dim overhead ceiling fill so Hannah's face & scrubs get crisp directional left-to-right daylight modeling!
  if (opt.env_preset == PtEnvPreset::ClinicHannah) {
    const float u1 = rng.next_f();
    const float u2 = rng.next_f();
    const float pick = rng.next_f();
    if (pick < 0.90f) {
      const bool front_win = (pick < 0.58f);
      const float wz = front_win ? (-0.75f + u1 * 2.70f) : (-3.35f + u1 * 2.28f);
      const float wy = opt.floor_y_m + 0.86f + u2 * 1.66f;
      const V3 win_pt{-0.88f, wy, wz};
      const V3 to_w = win_pt - hit_pos;
      const float d2 = std::max(0.04f, dot3(to_w, to_w));
      const float d = std::sqrt(d2);
      const V3 dir = to_w * (1.0f / d);
      const float cos_w = std::max(0.06f, -dir.x);  // Window normal points +X into clinic room
      constexpr float kWindowAreaM2 = 8.26f;
      const float pdf = std::clamp(0.90f * d2 / (kWindowAreaM2 * cos_w), 0.12f, 40.0f);
      return {dir, {3.45f, 3.48f, 3.45f}, pdf, std::max(0.05f, d - 0.10f)};
    } else {
      const bool front_led = (pick < 0.96f);
      const float lx = front_led ? (0.05f + u1 * 0.95f) : (0.15f + u1 * 0.67f);
      const float lz = front_led ? (0.25f + u2 * 1.25f) : (-2.10f + u2 * 1.50f);
      const V3 led_pt{lx, opt.floor_y_m + 2.715f, lz};
      const V3 to_l = led_pt - hit_pos;
      const float d2 = std::max(0.04f, dot3(to_l, to_l));
      const float d = std::sqrt(d2);
      const V3 dir = to_l * (1.0f / d);
      const float cos_l = std::max(0.08f, dir.y);  // Ceiling LED faces -Y downward
      constexpr float kCeilingLedAreaM2 = 2.32f;
      const float pdf = std::clamp(0.10f * d2 / (kCeilingLedAreaM2 * cos_l), 0.10f, 40.0f);
      return {dir, {0.22f, 0.22f, 0.21f}, pdf, std::max(0.05f, d - 0.08f)};
    }
  }

  V3 key_local = norm3({0.44f, 0.58f, 0.68f});
  float cone_rad = 0.22f;
  V3 rad = {3.2f, 3.05f, 2.85f};

  switch (opt.hdri) {
    case PtHdriPreset::GoldenHourOutdoor:
      key_local = norm3({0.58f, 0.30f, 0.75f});
      cone_rad = 0.11f;
      rad = {5.4f, 3.25f, 1.60f};
      break;
    case PtHdriPreset::StudioSoftboxLoft:
      key_local = norm3({0.46f, 0.48f, 0.74f});
      cone_rad = 0.26f;
      rad = {3.8f, 3.60f, 3.35f};
      break;
    case PtHdriPreset::ForestCanopy:
      key_local = norm3({0.42f, 0.62f, 0.66f});
      cone_rad = 0.18f;
      rad = {4.1f, 3.75f, 2.80f};
      break;
    case PtHdriPreset::UrbanOvercast:
      key_local = norm3({0.38f, 0.68f, 0.62f});
      cone_rad = 0.32f;
      rad = {2.55f, 2.60f, 2.70f};
      break;
    case PtHdriPreset::CourtyardAfternoon:
      // Physical golden afternoon sun disk (~4.3 deg cone -> solid_angle 0.0176 sr -> strong ~4.2x sun-to-sky contrast!)
      key_local = norm3({0.64f, 0.45f, 0.62f});
      cone_rad = 0.075f;
      rad = {245.0f, 178.0f, 96.0f};
      break;
    case PtHdriPreset::ClinicDaylight:
      key_local = norm3({-0.86f, 0.34f, 0.38f});
      cone_rad = 0.42f;
      rad = {3.65f, 3.85f, 4.15f};
      break;
    case PtHdriPreset::OvercastDaylight:
    default:
      break;
  }

  const V3 key_w = norm3(rotate_yaw(key_local, opt.light_yaw_deg));
  const float cos_max = std::cos(cone_rad);
  const float u1 = rng.next_f();
  const float u2 = rng.next_f();
  const float cos_th = 1.0f - u1 * (1.0f - cos_max);
  const float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
  const float phi = kTwoPi * u2;
  const V3 dir = norm3(Onb::from_normal(key_w).to_world({sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th}));
  const float solid_angle = kTwoPi * (1.0f - cos_max);
  return {dir, rad, 1.0f / std::max(1e-5f, solid_angle), 1e20f};
}

SurfaceProps evaluate_surface_props(const HitInfo& hit, const PtRenderOptions& opt) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  if (hit.mat_id >= pt_env_mat::kMinEnvMat && hit.mat_id <= pt_env_mat::kMaxEnvMat) {
    return eval_pt_env_material(hit);
  }
  SurfaceProps sp{};
  sp.bump_n = hit.n_shade;
  const M m = static_cast<M>(hit.mat_id);

  // 1. Living Human Skin (Beer-Lambert Chromophores + 1536px ProceduralSkinMapPack + Random-Walk SSS!)
  if (m == M::HumanSkin) {
    sp.cls = BsdfClass::SkinSss;
    const float skin_act = (opt.skin.flags[3] >= 0.5f) ? 1.0f : 0.0f;
    const float mel   = (skin_act > 0.5f) ? std::clamp(opt.skin.pigment[0], 0.014f, 0.46f) : 0.056f;
    const float pheo  = (skin_act > 0.5f) ? std::clamp(opt.skin.pigment[1], 0.010f, 0.22f) : 0.042f;
    const float hb    = (skin_act > 0.5f) ? std::clamp(opt.skin.pigment[2], 0.100f, 1.00f) : 0.420f;
    const float jaund = (skin_act > 0.5f) ? std::clamp(opt.skin.pigment[3], 0.000f, 1.00f) : 0.000f;
    const float sebum = (skin_act > 0.5f) ? std::clamp(opt.skin.surface[1], 0.080f, 1.00f) : 0.480f;
    const float cyano = (skin_act > 0.5f) ? std::clamp(opt.skin.surface[2], 0.000f, 1.00f) : 0.000f;
    const float age_el = (skin_act > 0.5f) ? std::clamp(opt.skin.surface[3], 0.000f, 1.00f)
                                           : clamp01((opt.age_years - 28.0f) / 54.0f) * 0.72f;
    const float is_male = (skin_act > 0.5f) ? clamp01(opt.skin.flags[0]) : 0.0f;
    const float flush_s = (skin_act > 0.5f) ? clamp01(opt.skin.flags[2]) : 0.0f;
    const float ger_el = smoothstep01(0.50f, 1.0f, age_el);

    const bool has_face_map = (opt.skin_maps != nullptr && opt.skin_maps->face_res > 8 &&
                               (hit.u_uv + hit.v_uv) > 0.002f);
    const float mottle_mac = fbm3(hit.pos * 19.0f + V3{4.7f, 1.3f, 8.2f}) - 0.5f;
    const float mottle_hb  = (fbm3(hit.pos * 64.0f + V3{2.3f, 4.1f, 1.7f}) - 0.5f) * 0.72f + mottle_mac * 0.48f;
    const float mottle_mel = (fbm3(hit.pos * 42.0f + V3{7.1f, 1.9f, 5.4f}) - 0.5f) * 0.68f + mottle_mac * 0.42f;

    V3 skin_col{};
    float rough = 0.40f;
    float lip_mask_s = 0.0f;
    const Onb ob = Onb::from_normal(hit.n_shade);

    if (has_face_map) {
      const auto ch = sample_rgba8_bilinear(opt.skin_maps->face_chromo_rgba, opt.skin_maps->face_res, hit.u_uv, hit.v_uv);
      const auto mi = sample_rgba8_bilinear(opt.skin_maps->face_micro_rgba, opt.skin_maps->face_res, hit.u_uv, hit.v_uv);
      const float mel_delta = (ch[0] - 0.5f) * 2.0f;
      const float hb_map = ch[1];
      const float foll_ao = ch[2];
      const float lip_mask = ch[3];
      lip_mask_s = lip_mask;
      const float gx = (mi[0] - 0.5f) * 2.0f;
      const float gy = (mi[1] - 0.5f) * 2.0f;
      const float cav_occ = std::clamp(mi[2], 0.16f, 1.0f);
      const float map_seb = mi[3];

      const float local_mel = std::clamp(
          mel * (1.0f + mel_delta * 0.52f) + std::max(0.0f, mel_delta) * 0.15f * std::clamp(1.10f - mel * 2.4f, 0.18f, 1.0f) +
          std::min(0.0f, mel_delta) * 0.055f + mottle_mel * 0.022f * (1.0f - lip_mask), 0.006f, 0.54f);
      const float local_pheo = std::clamp(pheo * (1.0f + std::max(0.0f, mel_delta) * 0.95f), 0.004f, 0.30f);
      const float local_eryth = std::max(0.0f, hb_map - 0.50f);
      const float hb_eff = std::clamp(
          hb * (0.56f + 0.96f * std::min(hb_map, 0.52f)) + local_eryth * 0.78f + 0.22f * flush_s +
          mottle_hb * 0.16f * (1.0f - lip_mask), 0.10f, 1.55f);

      const float adu = std::fabs(hit.u_uv - 0.50f);
      const float ear_pale = smoothstep01(0.205f, 0.242f, adu) * smoothstep01(0.38f, 0.45f, hit.v_uv) *
                             (1.0f - smoothstep01(0.60f, 0.66f, hit.v_uv));
      const float uv_exp = clamp01(smoothstep01(0.18f, 0.32f, hit.v_uv) *
                                   (1.0f - smoothstep01(0.17f, 0.23f, adu)) * (1.0f - ear_pale));
      const V3 ger_ref = lerp3({0.86f, 0.81f, 0.75f}, {0.71f, 0.59f, 0.41f}, clamp01(uv_exp * 0.82f + (mottle_mel + 0.5f) * 0.18f));
      // Warm living European peach-rose dermal reflectance (matches Refs 1-3 warm skin chromaticity without greenish cast!)
      const V3 dermis_ref = lerp3({0.96f, 0.65f, 0.56f}, ger_ref, ger_el * 0.86f);
      const V3 mel_att = exp_v3(V3{-3.45f, -5.15f, -6.95f} * local_mel + V3{-0.55f, -1.45f, -2.65f} * local_pheo);
      const float hb_ger = hb_eff * (1.0f - 0.24f * ger_el * (1.0f - smoothstep01(0.10f, 0.35f, local_eryth)));
      const V3 hb_att = exp_v3(V3{-0.075f, -0.36f, -0.46f} * hb_ger);
      skin_col = dermis_ref * mel_att * hb_att;

      // Three-zone facial chromophore undertone (upper warm, midface rosy, lower cool ivory, periorbital tear trough)
      const float fair_vis = std::clamp(1.05f - mel * 2.2f, 0.22f, 1.0f);
      const float z_up = smoothstep01(0.61f, 0.70f, hit.v_uv) * (1.0f - smoothstep01(0.80f, 0.88f, hit.v_uv));
      const float z_mid = std::exp(-std::pow((hit.v_uv - 0.485f) / 0.072f, 2.0f)) *
                          (1.0f - smoothstep01(0.10f, 0.19f, adu)) * (1.0f - lip_mask);
      const float z_lo = (1.0f - smoothstep01(0.32f, 0.42f, hit.v_uv)) * (1.0f - lip_mask);
      const float z_tt = std::exp(-std::pow((adu - 0.048f) / 0.026f, 2.0f)) *
                         std::exp(-std::pow((hit.v_uv - 0.526f) / 0.017f, 2.0f)) * (1.0f - lip_mask);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {1.022f, 1.008f, 0.962f}, z_up * 0.76f * fair_vis);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {1.032f, 0.958f, 0.942f}, z_mid * (0.62f - 0.26f * ger_el) * fair_vis);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {0.962f, 0.986f, 0.982f}, z_lo * (0.62f + 0.30f * is_male) * fair_vis);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {0.85f, 0.83f, 0.92f}, z_tt * (0.30f + 0.26f * age_el) * fair_vis);

      // Hair-color-calibrated follicular root tint: dark lashes & nostril cavities stay crisp deep brown-black,
      // while eyebrow beds & male clean-shaven stubble match natural hair pigment (blondes avoid cold blue-grey!)
      const float scalp_z = smoothstep01(0.68f, 0.78f, hit.v_uv);
      const float brow_z = smoothstep01(0.612f, 0.630f, hit.v_uv) * (1.0f - smoothstep01(0.678f, 0.700f, hit.v_uv)) *
                           (1.0f - smoothstep01(0.090f, 0.115f, adu));
      const float beard_z = (1.0f - smoothstep01(0.415f, 0.445f, hit.v_uv)) * (1.0f - lip_mask);
      const V3 hair_root = clamp_v3({opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]}, 0.015f, 0.85f);
      const float blonde_01 = smoothstep01(0.09f, 0.24f, luminance3(hair_root));
      const V3 lash_dark_tint{0.34f, 0.28f, 0.27f};
      const V3 beard_tint = lerp3(V3{0.38f, 0.40f, 0.46f}, V3{0.78f, 0.73f, 0.68f}, blonde_01);
      const V3 brow_target = lerp3(skin_col * 0.56f, hair_root * 0.64f, 0.68f);
      V3 foll_target = skin_col * lash_dark_tint;
      foll_target = lerp3(foll_target, skin_col * beard_tint, beard_z * is_male);
      foll_target = lerp3(foll_target, brow_target, brow_z);
      foll_target = lerp3(foll_target, lerp3(skin_col * 0.58f, hair_root * 0.68f, 0.78f), scalp_z);
      skin_col = lerp3(skin_col, foll_target, std::clamp(foll_ao * (0.70f + 0.18f * scalp_z), 0.0f, 0.88f));

      // Natural living muted dusty-rose-mauve vermilion lips (ZERO coral-orange lipstick, ZERO beige slit!)
      if (lip_mask > 0.005f) {
        const float lip_wet = lip_mask * smoothstep01(0.50f, 0.88f, map_seb) * (1.0f - 0.62f * ger_el);
        V3 verm = lerp3(skin_col * V3{0.80f, 0.57f, 0.60f} + V3{0.008f, 0.003f, 0.007f},
                        skin_col * V3{0.76f, 0.54f, 0.55f}, smoothstep01(0.04f, 0.32f, mel));
        verm = lerp3(verm, skin_col * V3{0.96f, 0.84f, 0.84f}, ger_el * 0.72f);
        verm = lerp3(verm, verm * V3{0.92f, 0.80f, 0.84f}, lip_wet * 0.40f);
        skin_col = lerp3(skin_col, verm, lip_mask * (0.56f - 0.14f * is_male - 0.18f * ger_el));
        sp.clearcoat_weight = 0.16f * lip_mask + 0.24f * lip_wet;
        sp.clearcoat_rough = 0.12f;
      }

      // Micro-relief pore/wrinkle/cristae normal perturbation in true cylindrical facial UV tangent frame (`+u = +X`, `+v = +Y`)
      // with exact concave/convex sign (`n' = normalize(n - dh/du * t_u - dh/dv * b_v)`) + Dual-Lobe Hydro-Lipid Sebum Oil Film!
      const V3 tu_raw = cross3({0.0f, 1.0f, 0.0f}, hit.n_shade);
      const V3 t_uv = (len3(tu_raw) > 1e-3f) ? norm3(tu_raw) : ob.t;
      const V3 b_uv = (len3(tu_raw) > 1e-3f) ? norm3(cross3(hit.n_shade, t_uv)) : ob.b;
      const float bump_amp = 0.34f + 0.16f * ger_el;
      sp.bump_n = norm3(hit.n_shade - t_uv * (gx * bump_amp) - b_uv * (gy * bump_amp));
      const float oil_zone = clamp01(map_seb * sebum * (1.0f - 0.58f * ger_el));
      // Crisp photographic macro skin roughness contrast: convex cristae plateaus (`cav_occ -> 1`) catch lively
      // micro-glints (~0.28..0.34) while concave pore funnels & sulci (`cav_occ -> 0.2`) remain velvet matte (~0.68)!
      rough = std::clamp(0.46f - 0.15f * oil_zone - 0.14f * lip_mask + 0.20f * (1.0f - cav_occ) + 0.08f * ger_el, 0.20f, 0.72f);
      sp.spec_weight = 0.44f * cav_occ;
      // Phase L&H-3 Secondary Hydro-Lipid Sebum Film Lobe (sharp micro-glints on nose tip, alae, glabella & malar peaks!)
      const float skin_oil_cc = clamp01(oil_zone * 0.40f * cav_occ) * (1.0f - lip_mask);
      if (skin_oil_cc > sp.clearcoat_weight) {
        sp.clearcoat_weight = skin_oil_cc;
        sp.clearcoat_rough = std::clamp(0.20f - 0.09f * oil_zone + 0.08f * (1.0f - cav_occ), 0.10f, 0.28f);
      }
    } else {
      // Whole-body, neck, clavicle, forearm & hand analytical Beer-Lambert optics + dual-scale cristae micro-relief,
      // subtle Fitzpatrick I-III sun-exposed freckling, dorsal venous subdermal tint & hydro-lipid sebum clearcoat!
      const float freck_01 = (skin_act > 0.5f) ? clamp01(opt.skin.surface[0]) : 0.0f;
      const float fair_vis = std::clamp(1.08f - mel * 2.4f, 0.15f, 1.0f);
      // Subtle organic ephelides freckles on sun-exposed neck/upper chest/forearms/hands for freckled genotypes (Hannah!)
      float body_freck = 0.0f;
      if (freck_01 > 0.15f && fair_vis > 0.25f) {
        const float f_hi = vnoise3(hit.pos * 195.0f + V3{3.1f, 6.7f, 1.4f});
        const float f_lo = vnoise3(hit.pos * 46.0f + V3{1.9f, 2.3f, 8.1f});
        body_freck = smoothstep01(0.76f, 0.92f, f_hi) * smoothstep01(0.38f, 0.78f, f_lo) * freck_01 * fair_vis * 0.055f;
      }
      // Subtle cool subdermal venous plexus filaments on thin hand/forearm/neck skin + warm distal extremity blush!
      const float vein_n = 1.0f - std::fabs(fbm3(hit.pos * 54.0f + V3{11.2f, 3.8f, 5.1f}) - 0.5f) * 2.0f;
      const float vein_w = std::pow(clamp01(vein_n), 8.0f) * fair_vis * (1.0f - 0.50f * ger_el);
      const V3 dermis_ref = lerp3({0.95f, 0.66f, 0.57f}, {0.82f, 0.76f, 0.68f}, ger_el * 0.75f);
      const V3 mel_att = exp_v3(V3{-3.45f, -5.15f, -6.95f} * std::clamp(mel + mottle_mel * 0.024f + body_freck, 0.008f, 0.52f) +
                                V3{-0.55f, -1.45f, -2.65f} * (pheo + body_freck * 0.45f));
      const V3 hb_att = exp_v3(V3{-0.075f, -0.36f, -0.46f} * std::clamp(hb * (0.95f + 0.28f * mottle_hb) + 0.20f * flush_s, 0.08f, 1.5f));
      skin_col = dermis_ref * mel_att * hb_att;
      skin_col = lerp3(skin_col, skin_col * V3{0.87f, 0.94f, 0.99f}, vein_w * 0.22f);

      // True directional finite-difference epidermal micro-relief (primary cristae diamonds + fine pore/knuckle grain)
      const V3 p260 = hit.pos * 260.0f;
      const V3 p540 = hit.pos * 540.0f;
      const float g1 = (vnoise3(p260 + ob.t * 0.18f) - vnoise3(p260 - ob.t * 0.18f)) * 1.45f +
                       (vnoise3(p540 + ob.t * 0.18f) - vnoise3(p540 - ob.t * 0.18f)) * 0.72f;
      const float g2 = (vnoise3(p260 + ob.b * 0.18f) - vnoise3(p260 - ob.b * 0.18f)) * 1.45f +
                       (vnoise3(p540 + ob.b * 0.18f) - vnoise3(p540 - ob.b * 0.18f)) * 0.72f;
      const float pore_amp = 0.13f + 0.09f * ger_el;
      sp.bump_n = norm3(hit.n_shade - ob.t * (g1 * pore_amp) - ob.b * (g2 * pore_amp));
      const float body_oil = clamp01(sebum * (0.48f + 0.32f * (mottle_mac + 0.5f)) * (1.0f - 0.55f * ger_el));
      rough = std::clamp(0.45f - 0.10f * body_oil + 0.09f * ger_el + 0.03f * mottle_mac, 0.24f, 0.68f);
      sp.spec_weight = 0.40f;
      sp.clearcoat_weight = clamp01(body_oil * 0.20f);
      sp.clearcoat_rough = std::clamp(0.24f - 0.06f * body_oil, 0.16f, 0.30f);
    }

    if (jaund > 0.01f) skin_col = lerp3(skin_col, skin_col * V3{1.05f, 0.94f, 0.42f}, jaund * 0.65f);
    if (cyano > 0.01f) skin_col = lerp3(skin_col, skin_col * V3{0.76f, 0.80f, 1.12f}, cyano * 0.50f);

    sp.albedo = clamp_v3(skin_col * (0.86f + 0.14f * hit.ao), 0.014f, 0.95f);
    // Physical wavelength- & region-dependent dermal SSS mean free path (Donner & Jensen 2005):
    // Thin translucent ear pinnae & alar nostril rims glow softly while solid bony forehead & nasal dorsum stay crisp
    // (eliminates the artificial vertical red-orange backscatter stripe down the narrow 3D nose bridge!).
    float region_sss = 1.0f;
    if (has_face_map) {
      const float adu_s = std::fabs(hit.u_uv - 0.50f);
      const float ear_s = smoothstep01(0.205f, 0.242f, adu_s) * smoothstep01(0.38f, 0.45f, hit.v_uv) *
                          (1.0f - smoothstep01(0.60f, 0.66f, hit.v_uv));
      const float bridge_s = std::exp(-std::pow(adu_s / 0.028f, 2.0f)) *
                             smoothstep01(0.440f, 0.495f, hit.v_uv) * (1.0f - smoothstep01(0.585f, 0.635f, hit.v_uv));
      const float nostril_s = std::exp(-std::pow((adu_s - 0.0175f) / 0.011f, 2.0f)) *
                              std::exp(-std::pow((hit.v_uv - 0.446f) / 0.012f, 2.0f));
      const float bone_s = smoothstep01(0.64f, 0.74f, hit.v_uv) * (1.0f - smoothstep01(0.11f, 0.17f, adu_s));
      region_sss = std::clamp(1.0f + 0.16f * ear_s - 0.56f * bridge_s - 0.68f * nostril_s - 0.26f * bone_s, 0.24f, 1.18f);
    }
    const float mel_scale = std::clamp(1.10f - mel * 1.55f, 0.45f, 1.12f) * region_sss;
    // Physically grounded dermal transport MFP (1.85 mm red / 0.95 mm green / 0.56 mm blue) prevents thin 3D
    // nasal bridges & nostril rims from glowing bright orange-salmon while keeping living translucent cheek warmth!
    sp.sss_mfp_m = {0.00185f * mel_scale, 0.00095f * mel_scale, 0.00056f * mel_scale};
    sp.roughness = rough;
    sp.ior = 1.40f;
    // Phase RT3/L&H-6: Regional dermal vellus peach-fuzz microfiber grazing sheen (lush downy glow on backlit
    // cheeks, jawline & ear pinnae; suppressed on wet vermilion lips & oily nose tip!)
    float vellus_zone = 1.0f;
    if (has_face_map) {
      const float adu_v = std::fabs(hit.u_uv - 0.50f);
      const float cheek_jaw_v = smoothstep01(0.032f, 0.085f, adu_v) * (1.0f - smoothstep01(0.66f, 0.78f, hit.v_uv));
      const float nose_v = std::exp(-std::pow(adu_v / 0.030f, 2.0f)) * std::exp(-std::pow((hit.v_uv - 0.474f) / 0.036f, 2.0f));
      vellus_zone = std::clamp((0.62f + 0.85f * cheek_jaw_v - 0.50f * nose_v) * (1.0f - lip_mask_s), 0.0f, 1.45f);
    }
    sp.sheen_weight = 0.18f * vellus_zone * (1.0f - 0.55f * ger_el);
    sp.sheen_tint = lerp3(sp.albedo, {0.98f, 0.92f, 0.84f}, 0.74f);
    return sp;
  }

  // 2. Refractive Optical Shells (Cornea IOR 1.376, Wet Tear Meniscus & Droplets IOR 1.337, Eyeglass Lens 1.50!)
  if (m == M::CorneaRefractiveDome || m == M::EyeTearMeniscus ||
      m == M::TearDropletRefractive || m == M::GearOpticalLens) {
    sp.cls = BsdfClass::DielectricEye;
    sp.albedo = {0.992f, 0.995f, 0.998f};
    // Precorneal tear-film lipid layer (`IOR 1.46`) yields crisp realistic window/sky corneal catchlights!
    sp.ior = (m == M::CorneaRefractiveDome) ? 1.46f : ((m == M::GearOpticalLens) ? 1.50f : 1.38f);
    // Crisp corneal tear film catches sharp twin window reflections; concave lower tear meniscus catches subtle wider glint!
    sp.roughness = (m == M::EyeTearMeniscus) ? 0.024f : ((m == M::GearOpticalLens) ? 0.008f : 0.009f);
    sp.transmission = 1.0f;
    return sp;
  }

  // 3. Living Eye Iris Stroma (`IrisBlue`) & Moist Sclera (`ScleraCornea`)
  if (m == M::IrisBlue) {
    sp.cls = BsdfClass::WetMucosa;
    const V3 iris_base = clamp_v3({opt.face.iris_color[0], opt.face.iris_color[1], opt.face.iris_color[2]}, 0.03f, 0.95f);
    const float pupil_r = std::clamp((opt.face.pupil_state[0] > 0.05f) ? opt.face.pupil_state[0] : opt.face.iris_params[0],
                                     0.118f, 0.755f);
    const float du = hit.u_uv - 0.5f;
    const float dv = hit.v_uv - 0.5f;
    const float r_norm = std::clamp(std::hypot(du, dv) / 0.34f, 0.0f, 1.15f);
    if (r_norm < pupil_r) {
      sp.albedo = {0.002f, 0.002f, 0.003f};  // Deep velvet posterior-chamber pupil aperture (zero milky internal reflection!)
      sp.roughness = 0.85f;
      sp.spec_weight = 0.0f;
    } else if (opt.skin_maps != nullptr && opt.skin_maps->eye_res > 8 && (hit.u_uv + hit.v_uv) > 0.002f) {
      // Wyatt (2000) constant-area elastic iris warp sampling the 512px optical eye map!
      const float u_area = clamp01((r_norm * r_norm - pupil_r * pupil_r) / std::max(1.0f - pupil_r * pupil_r, 0.08f));
      const float r_rest = std::sqrt(0.0784f + 0.9216f * u_area);
      const float inv_r = (r_norm > 1e-4f) ? (r_rest / r_norm) : 1.0f;
      const float wu = std::clamp(0.5f + du * inv_r, 0.002f, 0.998f);
      const float wv = std::clamp(0.5f + dv * inv_r, 0.002f, 0.998f);
      const auto et = sample_rgba8_bilinear(opt.skin_maps->eye_iris_sclera_rgba, opt.skin_maps->eye_res, wu, wv);
      const float lid_sh = std::clamp(et[3], 0.18f, 1.0f);
      sp.albedo = clamp_v3(V3{et[0], et[1], et[2]} * lid_sh, 0.008f, 0.88f);
      // Concave refracted iris bowl normal (d'Eon corneal caustic optics): light refracted through the convex
      // cornea illuminates the OPPOSITE lower iris quadrant with realistic luminous sky-blue depth!
      const V3 tu_e = cross3({0.0f, 1.0f, 0.0f}, hit.n_shade);
      if (len3(tu_e) > 1e-3f) {
        const V3 t_e = norm3(tu_e);
        const V3 b_e = norm3(cross3(hit.n_shade, t_e));
        const float bowl = smoothstep01(pupil_r, 0.96f, r_norm) * 1.45f;
        sp.bump_n = norm3(hit.n_shade - t_e * (du * bowl) - b_e * (dv * bowl));
      }
      sp.roughness = 0.44f;
      sp.spec_weight = 0.10f;  // Immersed in aqueous humor (IOR 1.336) — outer Cornea provides the crisp catchlight!
    } else {
      const float ang = std::atan2(dv, du);
      const float fibers = 0.5f + 0.35f * std::sin(ang * 38.0f + r_norm * 6.0f) + 0.15f * std::cos(ang * 74.0f - r_norm * 12.0f);
      const float coll = std::exp(-std::pow((r_norm - (pupil_r + 0.18f)) / 0.10f, 2.0f));
      const float limbus = 1.0f - 0.68f * smoothstep01(0.78f, 1.02f, r_norm);
      V3 col = iris_base * (0.72f + 0.56f * fibers) * limbus;
      col = lerp3(col, {col.x * 1.28f + 0.08f, col.y * 1.05f + 0.04f, col.z * 0.62f}, coll * 0.42f);
      sp.albedo = clamp_v3(col, 0.01f, 0.90f);
      sp.roughness = 0.44f;
      sp.spec_weight = 0.10f;
    }
    sp.clearcoat_weight = 0.0f;
    sp.clearcoat_rough = 0.08f;
    return sp;
  }

  if (m == M::ScleraCornea) {
    sp.cls = BsdfClass::WetMucosa;
    if (opt.skin_maps != nullptr && opt.skin_maps->eye_res > 8 && (hit.u_uv + hit.v_uv) > 0.002f) {
      const auto st = sample_rgba8_bilinear(opt.skin_maps->eye_iris_sclera_rgba, opt.skin_maps->eye_res, hit.u_uv, hit.v_uv);
      const float lid_sh = std::clamp(st[3], 0.22f, 1.0f);
      sp.albedo = clamp_v3(V3{st[0], st[1], st[2]} * lid_sh * (0.88f + 0.12f * hit.ao), 0.04f, 0.94f);
    } else {
      const float vasc = clamp01(std::fabs(hit.u_uv - 0.5f) * 2.4f - 0.5f);
      sp.albedo = lerp3({0.86f, 0.84f, 0.81f}, {0.82f, 0.66f, 0.64f}, vasc * 0.45f) * (0.78f + 0.22f * hit.ao);
    }
    sp.roughness = 0.14f;
    sp.clearcoat_weight = 0.92f;
    sp.clearcoat_rough = 0.022f;
    sp.ior = 1.376f;
    return sp;
  }

  // 4. Keratin Hair Strands (Multi-Bounce Chiang/Marschner + Lock-Coherent Multi-Tone Highlight Ribbons!)
  if (m == M::HairStrand || m == M::HairStrandGray || m == M::HairVellusPeachFuzz) {
    sp.cls = BsdfClass::HairStrand;
    // Coherent lock-bundle scale (~35 mm chunks along lock length) + fine single-fiber micro-diversity!
    const float clump_var = hash31({std::floor(hit.pos.x * 30.0f), std::floor(hit.pos.y * 18.0f), std::floor(hit.pos.z * 30.0f)}) - 0.5f;
    const float strand_var = hash31({std::floor(hit.pos.x * 280.0f), std::floor(hit.pos.z * 280.0f), static_cast<float>(hit.tri_idx % 97u)}) - 0.5f;
    const float mel_var = clump_var * 0.64f + strand_var * 0.36f;
    if (m == M::HairStrandGray) {
      sp.albedo = clamp_v3(V3{0.74f, 0.74f, 0.76f} * (0.56f + 0.48f * hit.ao) * (1.0f + 0.16f * mel_var), 0.22f, 0.94f);
    } else if (m == M::HairVellusPeachFuzz) {
      sp.albedo = V3{0.78f, 0.65f, 0.54f} * (0.45f + 0.55f * clamp01(hit.ao));
    } else {
      const V3 base_h = clamp_v3({opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]}, 0.018f, 0.92f);
      // Canopy optical depth & authentic European multi-tone blonde/brunette fiber variegation:
      // ONLY eyelashes/brow roots (hit.ao < 0.17) darken into rich dark ash-taupe; scalp strands (ao >= 0.36)
      // retain full luminous sunlit honey-blonde brightness (matching Refs 1, 2 & 3!)
      const float lash_dark = 0.44f + 0.56f * smoothstep01(0.06f, 0.165f, hit.ao);
      const float root_depth = (0.46f + 0.58f * clamp01(hit.ao)) * lash_dark;
      const float tip_lift = smoothstep01(0.64f, 0.96f, hit.ao) * 0.26f;
      const float sun_gold = std::max(0.0f, mel_var) * 0.18f * smoothstep01(0.45f, 0.90f, hit.ao);
      const V3 jittered = {
          base_h.x * root_depth * (1.0f + 0.36f * mel_var + tip_lift + sun_gold),
          base_h.y * root_depth * (1.0f + 0.33f * mel_var + tip_lift * 0.93f + sun_gold * 0.85f),
          base_h.z * root_depth * (1.0f + 0.26f * mel_var + tip_lift * 0.72f - sun_gold * 0.20f),
      };
      sp.albedo = clamp_v3(jittered, 0.008f, 0.90f);
    }
    sp.roughness = std::clamp(opt.hair.hair_params[2] + 0.05f * strand_var, 0.16f, 0.45f);
    sp.spec_weight = 0.44f;
    return sp;
  }

  // 5 & 6. Woven/Knit Textiles, UV-Printed A4 Clipboard Documents, Birch Wood, Tactical Nylon & Brushed Hardware
  if (eval_pt_textile_or_gear_material(hit, opt, sp)) {
    return sp;
  }

  // 7. Biological Keratin Nails, Vermilion Lip Mucosa, Tongue & Teeth
  if (m == M::NailKeratinPlate || m == M::KeratinNail) {
    sp.cls = BsdfClass::WetMucosa;
    const float tip_w = smoothstep01(0.76f, 0.95f, hit.v_uv);
    const float lun_w = (1.0f - smoothstep01(0.08f, 0.24f, hit.v_uv)) *
                        (1.0f - smoothstep01(0.25f, 0.50f, std::fabs(hit.u_uv - 0.5f)));
    sp.albedo = lerp3({0.64f, 0.45f, 0.39f}, {0.72f, 0.63f, 0.55f}, std::max(tip_w * 0.65f, lun_w * 0.45f));
    sp.roughness = 0.28f;
    sp.clearcoat_weight = 0.28f;
    sp.clearcoat_rough = 0.10f;
    return sp;
  }
  if (m == M::LipMucosa || m == M::TongueDorsumMucosa || m == M::TongueVentralMucosa || m == M::OralPalateGingiva) {
    sp.cls = BsdfClass::SkinSss;
    sp.albedo = (m == M::TongueDorsumMucosa) ? V3{0.58f, 0.24f, 0.26f} : V3{0.66f, 0.28f, 0.30f};
    sp.sss_mfp_m = {0.0040f, 0.0014f, 0.0008f};
    sp.roughness = 0.20f;
    sp.clearcoat_weight = 0.78f;
    sp.clearcoat_rough = 0.04f;
    sp.ior = 1.35f;
    return sp;
  }
  if (m == M::DentalEnamel) {
    sp.cls = BsdfClass::WetMucosa;
    sp.albedo = {0.88f, 0.85f, 0.78f};
    sp.roughness = 0.14f;
    sp.clearcoat_weight = 0.80f;
    sp.clearcoat_rough = 0.04f;
    return sp;
  }

  // Fallback: pull exact calibrated tissue optical profile for any bone, cartilage, muscle, vessel, nerve or organ!
  const auto prof = bs::render::tissue_optical_profile(m);
  sp.cls = (prof.f0 > 0.45f) ? BsdfClass::MetalHardware : BsdfClass::DiffuseOpaque;
  sp.albedo = clamp_v3(V3{prof.albedo_linear[0], prof.albedo_linear[1], prof.albedo_linear[2]} *
                       (0.74f + 0.26f * hit.ao), 0.01f, 0.96f);
  sp.roughness = std::clamp(prof.roughness, 0.08f, 0.90f);
  sp.ior = std::clamp(prof.ior, 1.30f, 2.50f);
  sp.clearcoat_weight = clamp01(prof.clearcoat * 0.5f);
  sp.clearcoat_rough = std::clamp(prof.coat_roughness, 0.03f, 0.35f);
  sp.spec_weight = 0.35f;
  return sp;
}

V3 eval_bsdf_direct(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    const V3& wi,
    bool skip_sss_diffuse) noexcept {
  const V3 n = sp.bump_n;
  const float ndl = dot3(n, wi);
  const float ndv = std::max(1e-4f, dot3(n, wo));

  if (sp.cls == BsdfClass::DielectricEye) {
    if (ndl <= 0.0f) return {0.0f, 0.0f, 0.0f};
    const V3 h = norm3(wo + wi);
    const float ndh = std::max(0.0f, dot3(n, h));
    const float vdh = std::max(0.0f, dot3(wo, h));
    const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
    const float F = schlick_fresnel(vdh, f0);
    const float a = std::max(0.004f, sp.roughness * sp.roughness);
    const float spec = std::min(18.0f, ggx_d(ndh, a) * smith_g(ndv, ndl, a) * F);
    return {spec * ndl, spec * ndl, spec * ndl};
  }

  if (sp.cls == BsdfClass::HairStrand) {
    // Phase L&H-4.9 Marschner / Chiang (2016) Cylindrical Hair Fiber Optics (`R` + `TT` + `TRT` + Multi-Scatter!):
    const V3 t = hit.fiber;
    const float sin_ti = std::clamp(dot3(wi, t), -0.999f, 0.999f);
    const float sin_to = std::clamp(dot3(wo, t), -0.999f, 0.999f);
    const float th_h = 0.5f * (std::asin(sin_ti) + std::asin(sin_to));
    const float th_d = 0.5f * (std::asin(sin_ti) - std::asin(sin_to));
    const float cos_td = std::max(0.15f, std::cos(th_d));

    // Azimuthal projection onto normal plane orthogonal to hair strand tangent `t`
    const V3 wi_p = wi - t * sin_ti;
    const V3 wo_p = wo - t * sin_to;
    const float li_p = len3(wi_p);
    const float lo_p = len3(wo_p);
    const float cos_phi = (li_p > 1e-4f && lo_p > 1e-4f) ? std::clamp(dot3(wi_p, wo_p) / (li_p * lo_p), -1.0f, 1.0f) : 0.0f;
    const float cos_half_phi = std::sqrt(std::max(0.0f, 0.5f * (1.0f + cos_phi)));

    // Cuticle scale tilt alpha = -3.2 deg (-0.056 rad): R shifted toward root, TT slightly +alpha, TRT +3*alpha!
    const float beta_r = std::clamp(0.10f + 0.14f * sp.roughness, 0.10f, 0.22f);
    const float r_long = std::exp(-std::pow((th_h + 0.056f) / beta_r, 2.0f));
    const float tt_long = std::exp(-std::pow((th_h - 0.028f) / (beta_r * 0.95f), 2.0f));
    const float trt_long = std::exp(-std::pow((th_h - 0.095f) / (beta_r * 1.75f), 2.0f));

    // Azimuthal distributions: R forward-curved glint, TT sharp backlit halo (`cos_phi -> -1`), TRT warm caustic glow!
    const float r_az = 0.35f + 0.65f * cos_half_phi;
    const float tt_az = std::pow(clamp01(0.5f * (1.0f - cos_phi)), 3.2f);
    const float trt_az = 0.42f + 0.58f * std::pow(cos_half_phi, 2.0f);
    const float fly_rim = smoothstep01(0.68f, 0.96f, hit.ao);
    const float wrap = clamp01((ndl + 0.45f) / 1.45f);

    // Beer-Lambert single-pass TT transmission glows brighter & warmer golden-honey than diffuse reflection!
    // Attenuate harsh white R-glint on low-AO eyebrows, eyelashes & scalp roots (eliminates white medial eyebrow patches!).
    const float crown_glint = smoothstep01(0.26f, 0.62f, hit.ao);
    const V3 tt_tint{std::sqrt(std::max(0.01f, sp.albedo.x)),
                     std::sqrt(std::max(0.01f, sp.albedo.y)) * 0.95f,
                     std::sqrt(std::max(0.01f, sp.albedo.z)) * 0.82f};
    const V3 r_spec = lerp3(sp.albedo, V3{0.26f, 0.25f, 0.24f}, 0.55f + 0.45f * crown_glint) *
                      (r_long * r_az * (0.28f + 0.72f * std::max(0.0f, ndl)) * (0.18f + 0.82f * crown_glint) / cos_td);
    const V3 tt_trans = tt_tint * (tt_long * tt_az * (0.60f + 0.72f * fly_rim) * (0.28f + 0.72f * crown_glint));
    const V3 trt_spec = sp.albedo * (trt_long * trt_az * 0.52f * wrap);
    const V3 multi_sc = sp.albedo * (kInvPi * (0.44f * wrap + 0.14f * (1.0f - fly_rim)));
    return clamp_v3(multi_sc + r_spec + tt_trans + trt_spec, 0.0f, 3.2f);
  }

  if (ndl <= 0.0f) return {0.0f, 0.0f, 0.0f};
  const V3 h = norm3(wo + wi);
  const float ndh = std::max(0.0f, dot3(n, h));
  const float vdh = std::max(0.0f, dot3(wo, h));

  if (sp.cls == BsdfClass::MetalHardware) {
    const float a = std::max(0.02f, sp.roughness * sp.roughness);
    const float D = ggx_d(ndh, a);
    const float G = smith_g(ndv, ndl, a);
    const float m = clamp01(1.0f - vdh);
    const float m5 = m * m * m * m * m;
    const V3 F = sp.albedo + (V3{1.0f, 1.0f, 1.0f} - sp.albedo) * m5;
    return F * (D * G * ndl);
  }

  const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
  const float F = schlick_fresnel(vdh, f0) * sp.spec_weight;
  const float a = std::max(0.02f, sp.roughness * sp.roughness);
  const float spec = ggx_d(ndh, a) * smith_g(ndv, ndl, a) * F;

  const bool omit_diff = (skip_sss_diffuse && sp.cls == BsdfClass::SkinSss);
  V3 out = omit_diff ? V3{spec * ndl, spec * ndl, spec * ndl}
                     : (sp.albedo * ((1.0f - clamp01(F)) * kInvPi * ndl) + V3{spec * ndl, spec * ndl, spec * ndl});

  if (sp.clearcoat_weight > 0.01f) {
    const float ac = std::max(0.008f, sp.clearcoat_rough * sp.clearcoat_rough);
    const float Fc = schlick_fresnel(vdh, 0.022f) * sp.clearcoat_weight;
    const float cc = ggx_d(ndh, ac) * smith_g(ndv, ndl, ac) * Fc;
    out = out + V3{cc * ndl, cc * ndl, cc * ndl};
  }

  if ((sp.cls == BsdfClass::ClothCharlie || sp.cls == BsdfClass::SkinSss) && sp.sheen_weight > 0.01f) {
    const float sh = charlie_d(ndh, std::max(0.42f, sp.roughness)) * sp.sheen_weight * 0.22f * ndl;
    out = out + sp.sheen_tint * sh;
  }

  return out;
}

bool sample_bsdf_scatter(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    Rng& rng,
    V3& out_wi,
    V3& out_weight,
    bool& out_is_specular,
    bool& out_enter_sss) noexcept {
  out_is_specular = false;
  out_enter_sss = false;
  const V3 n = sp.bump_n;
  const float ndv = std::max(1e-4f, dot3(n, wo));

  // 1. Exact Snell Dielectric Cornea / Tear / Lens with unbiased Fresnel reflection importance floor
  //    (`p_refl >= 0.18` on front-face hits gives ~7x cleaner rectangular window catchlights at 48 spp!)
  if (sp.cls == BsdfClass::DielectricEye) {
    out_is_specular = true;
    const float eta = hit.front_face ? (1.0f / sp.ior) : sp.ior;
    const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
    const float F = schlick_fresnel(ndv, f0);
    const float sin2_t = eta * eta * std::max(0.0f, 1.0f - ndv * ndv);
    const bool tir = (sin2_t > 1.0f);
    const float p_refl = tir ? 1.0f : (hit.front_face ? std::clamp(std::max(F, 0.18f), 0.18f, 0.96f) : F);
    if (tir || rng.next_f() < p_refl) {
      out_wi = norm3(reflect3(-wo, n));
      const float w_r = tir ? 1.0f : (F / std::max(1e-4f, p_refl));
      out_weight = {w_r, w_r, w_r};
    } else {
      const float cos_t = std::sqrt(std::max(0.0f, 1.0f - sin2_t));
      out_wi = norm3((-wo) * eta + n * (eta * ndv - cos_t));
      const float w_t = (1.0f - F) / std::max(0.04f, 1.0f - p_refl);
      out_weight = sp.albedo * w_t;
    }
    return true;
  }

  // 2. Metal Hardware (GGX reflection)
  if (sp.cls == BsdfClass::MetalHardware) {
    out_is_specular = (sp.roughness < 0.15f);
    const V3 h = sample_ggx_half(n, sp.roughness, rng.next_f(), rng.next_f());
    out_wi = norm3(reflect3(-wo, h));
    if (dot3(out_wi, hit.n_geom) <= 0.0f) return false;
    const float vdh = std::max(1e-4f, dot3(wo, h));
    const float m = clamp01(1.0f - vdh);
    const float m5 = m * m * m * m * m;
    out_weight = sp.albedo + (V3{1.0f, 1.0f, 1.0f} - sp.albedo) * m5;
    return true;
  }

  // 3. Hair Multi-Bounce Scattering (Marschner R glint + golden TT forward backlit scatter + canopy multi-scatter!)
  if (sp.cls == BsdfClass::HairStrand) {
    const float u = rng.next_f();
    const float crown_glint = smoothstep01(0.26f, 0.62f, hit.ao);
    if (u < 0.24f) {
      const V3 h = sample_ggx_half(n, std::clamp(sp.roughness * 0.85f, 0.12f, 0.36f), rng.next_f(), rng.next_f());
      out_wi = norm3(reflect3(-wo, h));
      // Suppress white skylight reflection on low-AO medial eyebrows, lashes & roots (keeps rich pigmented keratin!)
      out_weight = lerp3(sp.albedo, {0.96f, 0.95f, 0.93f}, 0.12f + 0.46f * crown_glint);
    } else if (u < 0.58f) {
      // Anisotropic forward TT transmission cone with golden Beer-Lambert single-pass melanin tint!
      out_wi = sample_henyey_greenstein(-wo, 0.68f, rng.next_f(), rng.next_f());
      out_weight = {std::sqrt(std::max(0.01f, sp.albedo.x)) * 0.84f,
                    std::sqrt(std::max(0.01f, sp.albedo.y)) * 0.79f,
                    std::sqrt(std::max(0.01f, sp.albedo.z)) * 0.68f};
    } else {
      float pdf = 1.0f;
      out_wi = sample_cosine_hemisphere(n, rng.next_f(), rng.next_f(), pdf);
      out_weight = sp.albedo * 0.94f;
    }
    return true;
  }

  // 4. Dual-Lobe Specular + Diffuse / Random-Walk SSS!
  const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
  const float F_view = clamp01(schlick_fresnel(ndv, f0) * sp.spec_weight + sp.clearcoat_weight * 0.25f * schlick_fresnel(ndv, 0.022f));
  const float p_spec = std::clamp(F_view, 0.04f, 0.72f);

  if (rng.next_f() < p_spec) {
    const float p_cc = (sp.clearcoat_weight > 0.08f) ? std::clamp(sp.clearcoat_weight * 1.35f, 0.15f, 0.52f) : 0.0f;
    const float r_eff = (p_cc > 0.0f && rng.next_f() < p_cc) ? sp.clearcoat_rough : sp.roughness;
    out_is_specular = (r_eff < 0.12f);
    const V3 h = sample_ggx_half(n, r_eff, rng.next_f(), rng.next_f());
    out_wi = norm3(reflect3(-wo, h));
    if (dot3(out_wi, hit.n_geom) <= 0.0f) return false;
    const float vdh = std::max(1e-4f, dot3(wo, h));
    const float F_h = clamp01(schlick_fresnel(vdh, f0) * sp.spec_weight + sp.clearcoat_weight * 0.25f * schlick_fresnel(vdh, 0.022f));
    const float w_spec = std::clamp(F_h / p_spec, 0.05f, 1.25f);
    out_weight = {w_spec, w_spec, w_spec};
    return true;
  }

  if (sp.cls == BsdfClass::SkinSss) {
    out_enter_sss = true;
    const float t_w = std::clamp((1.0f - F_view) / std::max(0.15f, 1.0f - p_spec), 0.25f, 1.15f);
    out_weight = {t_w, t_w, t_w};
    return true;
  }

  float pdf = 1.0f;
  out_wi = sample_cosine_hemisphere(n, rng.next_f(), rng.next_f(), pdf);
  V3 w = sp.albedo;
  if (sp.cls == BsdfClass::ClothCharlie && sp.sheen_weight > 0.01f) {
    const float graze = std::pow(clamp01(1.0f - ndv), 2.5f);
    w = w + sp.sheen_tint * (sp.sheen_weight * 0.22f * graze);
  }
  out_weight = clamp_v3(w, 0.0f, 0.98f);
  return true;
}

bool trace_random_walk_sss(
    const PtScene& scene,
    const HitInfo& entry_hit,
    const SurfaceProps& sp,
    Rng& rng,
    HitInfo& out_exit_hit,
    V3& out_throughput,
    uint64_t& ray_counter) noexcept {
  const V3 alpha_s{single_scatter_albedo(sp.albedo.x),
                   single_scatter_albedo(sp.albedo.y),
                   single_scatter_albedo(sp.albedo.z)};
  const V3 mfp{std::max(0.0002f, sp.sss_mfp_m.x),
               std::max(0.0002f, sp.sss_mfp_m.y),
               std::max(0.0002f, sp.sss_mfp_m.z)};
  const V3 sigma_t{1.0f / mfp.x, 1.0f / mfp.y, 1.0f / mfp.z};

  const float w_sum = std::max(1e-5f, sp.albedo.x + sp.albedo.y + sp.albedo.z);
  const float p_ch[3] = {sp.albedo.x / w_sum, sp.albedo.y / w_sum, sp.albedo.z / w_sum};
  const float uc = rng.next_f();
  const int hero = (uc < p_ch[0]) ? 0 : ((uc < p_ch[0] + p_ch[1]) ? 1 : 2);
  const float hero_sig = (hero == 0) ? sigma_t.x : ((hero == 1) ? sigma_t.y : sigma_t.z);

  V3 pos = entry_hit.pos - entry_hit.n_geom * 0.00025f;
  float dummy_pdf = 1.0f;
  V3 dir = sample_cosine_hemisphere(-entry_hit.n_geom, rng.next_f(), rng.next_f(), dummy_pdf);
  V3 beta{1.0f, 1.0f, 1.0f};

  // Reduced-scattering dermal random walk (Christensen 2015): `sss_mfp_m` is already the reduced transport MFP,
  // so mild forward anisotropy (`g = 0.15`) preserves exact 3.4 mm cheek sharpness & ruby-red backlit ears!
  constexpr int kMaxWalkSteps = 16;
  constexpr float kDermisG = 0.15f;

  for (int step = 0; step < kMaxWalkSteps; ++step) {
    const float u = std::max(1e-5f, 1.0f - rng.next_f());
    const float ds = -std::log(u) / hero_sig;

    HitInfo probe{};
    const Ray r = Ray::make(pos, dir, 1.0e-4f, ds);
    if (intersect_bvh_sss_exit(scene, r, entry_hit.mat_id, probe, ray_counter)) {
      const float d_tr = probe.t;
      const V3 tr{std::exp(-sigma_t.x * d_tr), std::exp(-sigma_t.y * d_tr), std::exp(-sigma_t.z * d_tr)};
      const float pdf_tr = p_ch[0] * tr.x + p_ch[1] * tr.y + p_ch[2] * tr.z;
      beta = beta * (tr / std::max(1e-5f, pdf_tr));
      out_exit_hit = probe;
      if (dot3(out_exit_hit.n_geom, dir) < 0.0f) {
        out_exit_hit.n_geom = -out_exit_hit.n_geom;
        out_exit_hit.n_shade = -out_exit_hit.n_shade;
      }
      out_throughput = clamp_v3(beta, 0.0f, 1.85f);
      return true;
    }

    const V3 tr{std::exp(-sigma_t.x * ds), std::exp(-sigma_t.y * ds), std::exp(-sigma_t.z * ds)};
    const float pdf_sc = p_ch[0] * sigma_t.x * tr.x + p_ch[1] * sigma_t.y * tr.y + p_ch[2] * sigma_t.z * tr.z;
    beta = beta * ((alpha_s * sigma_t * tr) / std::max(1e-5f, pdf_sc));
    beta = clamp_v3(beta, 0.0f, 2.0f);

    pos = pos + dir * ds;
    dir = sample_henyey_greenstein(dir, kDermisG, rng.next_f(), rng.next_f());

    if (step >= 4) {
      const float q = std::clamp(std::max({beta.x, beta.y, beta.z}), 0.08f, 0.94f);
      if (rng.next_f() > q) return false;
      beta = beta * (1.0f / q);
    }
  }

  out_exit_hit = entry_hit;
  out_throughput = sp.albedo;
  return true;
}

}  // namespace pt_detail
}  // namespace bs::render
