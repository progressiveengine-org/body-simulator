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
      // Lukas reference: warm golden late-afternoon sun from viewer's upper-right + crisp pale azure German sky!
      sun_dir = norm3({0.64f, 0.45f, 0.62f});
      zenith  = {0.42f, 0.66f, 1.05f};
      horizon = {1.12f, 1.08f, 0.98f};
      ground  = {0.26f, 0.25f, 0.22f};
      sun_col = {6.4f, 4.85f, 3.10f};
      sun_sharp = 64.0f;
      sky_gain = 1.18f;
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
  // Real physical area-light NEE onto the twin giant left hospital daylight windows inside `ClinicHannah`!
  if (opt.env_preset == PtEnvPreset::ClinicHannah) {
    const float u1 = rng.next_f();
    const float u2 = rng.next_f();
    const bool front_win = (rng.next_f() < 0.55f);
    const float wz = front_win ? (-0.02f + u1 * 2.00f) : (-2.44f + u1 * 2.08f);
    const float wy = opt.floor_y_m + 0.90f + u2 * 1.92f;
    const V3 win_pt{-2.35f, wy, wz};
    const V3 to_w = win_pt - hit_pos;
    const float d2 = std::max(0.04f, dot3(to_w, to_w));
    const float d = std::sqrt(d2);
    const V3 dir = to_w * (1.0f / d);
    const float cos_w = std::max(0.06f, -dir.x);  // Window normal points +X into clinic room
    constexpr float kWindowAreaM2 = 7.80f;
    const float pdf = std::clamp(d2 / (kWindowAreaM2 * cos_w), 0.12f, 40.0f);
    return {dir, {3.85f, 4.15f, 4.55f}, pdf, std::max(0.05f, d - 0.12f)};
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
      key_local = norm3({0.64f, 0.45f, 0.62f});
      cone_rad = 0.085f;
      rad = {6.1f, 4.65f, 3.05f};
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
    const Onb ob = Onb::from_normal(hit.n_shade);

    if (has_face_map) {
      const auto ch = sample_rgba8_bilinear(opt.skin_maps->face_chromo_rgba, opt.skin_maps->face_res, hit.u_uv, hit.v_uv);
      const auto mi = sample_rgba8_bilinear(opt.skin_maps->face_micro_rgba, opt.skin_maps->face_res, hit.u_uv, hit.v_uv);
      const float mel_delta = (ch[0] - 0.5f) * 2.0f;
      const float hb_map = ch[1];
      const float foll_ao = ch[2];
      const float lip_mask = ch[3];
      const float gx = (mi[0] - 0.5f) * 2.0f;
      const float gy = (mi[1] - 0.5f) * 2.0f;
      const float cav_occ = std::clamp(mi[2], 0.16f, 1.0f);
      const float map_seb = mi[3];

      const float local_mel = std::clamp(
          mel * (1.0f + mel_delta * 0.52f) + std::max(0.0f, mel_delta) * 0.15f * std::clamp(1.10f - mel * 2.4f, 0.18f, 1.0f) +
          std::min(0.0f, mel_delta) * 0.055f + mottle_mel * 0.022f * (1.0f - lip_mask), 0.006f, 0.54f);
      const float local_pheo = std::clamp(pheo * (1.0f + std::max(0.0f, mel_delta) * 0.95f), 0.004f, 0.30f);
      const float local_eryth = std::max(0.0f, hb_map - 0.48f);
      const float hb_eff = std::clamp(
          hb * (0.48f + 1.15f * std::min(hb_map, 0.52f)) + local_eryth * 1.85f + 0.24f * flush_s +
          mottle_hb * 0.20f * (1.0f - lip_mask), 0.08f, 1.95f);

      const float adu = std::fabs(hit.u_uv - 0.50f);
      const float ear_pale = smoothstep01(0.205f, 0.242f, adu) * smoothstep01(0.38f, 0.45f, hit.v_uv) *
                             (1.0f - smoothstep01(0.60f, 0.66f, hit.v_uv));
      const float uv_exp = clamp01(smoothstep01(0.18f, 0.32f, hit.v_uv) *
                                   (1.0f - smoothstep01(0.17f, 0.23f, adu)) * (1.0f - ear_pale));
      const V3 ger_ref = lerp3({0.86f, 0.81f, 0.75f}, {0.71f, 0.59f, 0.41f}, clamp01(uv_exp * 0.82f + (mottle_mel + 0.5f) * 0.18f));
      const V3 dermis_ref = lerp3({0.89f, 0.75f, 0.67f}, ger_ref, ger_el * 0.86f);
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

      // Follicular root tint (brows, lashes, male beard bed, scalp hairline)
      const float scalp_z = smoothstep01(0.68f, 0.78f, hit.v_uv);
      const V3 hair_root = clamp_v3({opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]}, 0.015f, 0.85f);
      const V3 foll_tint = lerp3({0.50f, 0.42f, 0.40f}, {0.34f, 0.36f, 0.42f}, is_male * 0.65f);
      const V3 foll_target = lerp3(skin_col * foll_tint, lerp3(skin_col * 0.58f, hair_root * 0.68f, 0.78f), scalp_z);
      skin_col = lerp3(skin_col, foll_target, std::clamp(foll_ao * (0.72f + 0.18f * scalp_z), 0.0f, 0.90f));

      // Natural living vermilion lip dry/wet border
      if (lip_mask > 0.005f) {
        const float lip_wet = lip_mask * smoothstep01(0.50f, 0.88f, map_seb) * (1.0f - 0.62f * ger_el);
        V3 verm = lerp3(skin_col * V3{1.04f, 0.56f, 0.56f} + V3{0.018f, 0.002f, 0.004f},
                        skin_col * V3{0.88f, 0.56f, 0.53f}, smoothstep01(0.04f, 0.32f, mel));
        verm = lerp3(verm, skin_col * V3{0.97f, 0.82f, 0.82f}, ger_el * 0.72f);
        verm = lerp3(verm, verm * V3{0.95f, 0.79f, 0.82f}, lip_wet * 0.55f);
        skin_col = lerp3(skin_col, verm, lip_mask * (0.78f - 0.18f * is_male - 0.24f * ger_el));
        sp.clearcoat_weight = 0.22f * lip_mask + 0.35f * lip_wet;
        sp.clearcoat_rough = 0.09f;
      }

      // Micro-relief pore/wrinkle/cristae normal perturbation + zonal sebum roughness!
      const float bump_amp = 0.14f + 0.10f * ger_el;
      sp.bump_n = norm3(hit.n_shade + ob.t * (gx * bump_amp) + ob.b * (gy * bump_amp));
      rough = std::clamp(0.46f - 0.14f * map_seb * sebum - 0.14f * lip_mask + 0.10f * (1.0f - cav_occ) + 0.08f * ger_el, 0.18f, 0.68f);
      sp.spec_weight = 0.44f * cav_occ;
    } else {
      // Whole-body analytical Beer-Lambert chromophore optics + multi-scale pore & cristae-cutis micro-relief
      const V3 dermis_ref = lerp3({0.88f, 0.74f, 0.66f}, {0.82f, 0.76f, 0.68f}, ger_el * 0.75f);
      const V3 mel_att = exp_v3(V3{-3.45f, -5.15f, -6.95f} * std::clamp(mel + mottle_mel * 0.024f, 0.008f, 0.52f) +
                                V3{-0.55f, -1.45f, -2.65f} * pheo);
      const V3 hb_att = exp_v3(V3{-0.075f, -0.36f, -0.46f} * std::clamp(hb * (0.95f + 0.25f * mottle_hb) + 0.20f * flush_s, 0.08f, 1.5f));
      skin_col = dermis_ref * mel_att * hb_att;

      const float g1 = vnoise3(hit.pos * 310.0f + V3{1.3f, 0.0f, 0.0f}) - vnoise3(hit.pos * 310.0f);
      const float g2 = vnoise3(hit.pos * 310.0f + V3{0.0f, 1.3f, 0.0f}) - vnoise3(hit.pos * 310.0f);
      const float pore_amp = 0.10f + 0.08f * ger_el;
      sp.bump_n = norm3(hit.n_shade + ob.t * (g1 * pore_amp) + ob.b * (g2 * pore_amp));
      rough = std::clamp(0.44f - 0.10f * sebum + 0.09f * ger_el + 0.03f * mottle_mac, 0.22f, 0.68f);
      sp.spec_weight = 0.38f;
    }

    if (jaund > 0.01f) skin_col = lerp3(skin_col, skin_col * V3{1.05f, 0.94f, 0.42f}, jaund * 0.65f);
    if (cyano > 0.01f) skin_col = lerp3(skin_col, skin_col * V3{0.76f, 0.80f, 1.12f}, cyano * 0.50f);

    sp.albedo = clamp_v3(skin_col * (0.86f + 0.14f * hit.ao), 0.014f, 0.95f);
    // Physical wavelength-dependent dermal SSS mean free path (meters): red >> green > blue!
    const float mel_scale = std::clamp(1.12f - mel * 1.55f, 0.45f, 1.15f);
    sp.sss_mfp_m = {0.0034f * mel_scale, 0.00125f * mel_scale, 0.00062f * mel_scale};
    sp.roughness = rough;
    sp.ior = 1.40f;
    // Phase RT3: Delicate dermal vellus peach-fuzz microfiber grazing sheen on cheeks, jaw & ears!
    sp.sheen_weight = 0.14f * (1.0f - 0.55f * ger_el);
    sp.sheen_tint = lerp3(sp.albedo, {0.98f, 0.92f, 0.84f}, 0.72f);
    return sp;
  }

  // 2. Refractive Optical Shells (Cornea IOR 1.376, Wet Tear Meniscus & Droplets IOR 1.337, Eyeglass Lens 1.50!)
  if (m == M::CorneaRefractiveDome || m == M::EyeTearMeniscus ||
      m == M::TearDropletRefractive || m == M::GearOpticalLens) {
    sp.cls = BsdfClass::DielectricEye;
    sp.albedo = {0.992f, 0.995f, 0.998f};
    sp.ior = (m == M::CorneaRefractiveDome) ? 1.376f : ((m == M::GearOpticalLens) ? 1.50f : 1.337f);
    sp.roughness = (m == M::GearOpticalLens) ? 0.008f : 0.005f;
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
      sp.albedo = {0.004f, 0.004f, 0.006f};  // Deep velvet posterior-chamber pupil aperture!
      sp.roughness = 0.22f;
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
      sp.roughness = 0.30f;
    } else {
      const float ang = std::atan2(dv, du);
      const float fibers = 0.5f + 0.35f * std::sin(ang * 38.0f + r_norm * 6.0f) + 0.15f * std::cos(ang * 74.0f - r_norm * 12.0f);
      const float coll = std::exp(-std::pow((r_norm - (pupil_r + 0.18f)) / 0.10f, 2.0f));
      const float limbus = 1.0f - 0.68f * smoothstep01(0.78f, 1.02f, r_norm);
      V3 col = iris_base * (0.72f + 0.56f * fibers) * limbus;
      col = lerp3(col, {col.x * 1.28f + 0.08f, col.y * 1.05f + 0.04f, col.z * 0.62f}, coll * 0.42f);
      sp.albedo = clamp_v3(col, 0.01f, 0.90f);
      sp.roughness = 0.38f;
    }
    sp.clearcoat_weight = 0.30f;
    sp.clearcoat_rough = 0.04f;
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

  // 4. Keratin Hair Strands (Multi-Bounce Chiang/Marschner + Phase RT3 Per-Strand Melanin Jitter!)
  if (m == M::HairStrand || m == M::HairStrandGray || m == M::HairVellusPeachFuzz) {
    sp.cls = BsdfClass::HairStrand;
    const float strand_var = hash31({std::floor(hit.pos.x * 260.0f), std::floor(hit.pos.z * 260.0f), static_cast<float>(hit.tri_idx % 97u)}) - 0.5f;
    if (m == M::HairStrandGray) {
      sp.albedo = clamp_v3(V3{0.74f, 0.74f, 0.76f} * (1.0f + 0.14f * strand_var), 0.25f, 0.94f);
    } else if (m == M::HairVellusPeachFuzz) {
      sp.albedo = {0.86f, 0.76f, 0.64f};
    } else {
      const V3 base_h = clamp_v3({opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]}, 0.018f, 0.92f);
      // Natural biological strand-to-strand eumelanin variation (+ subtle warm sun-bleached tip lift)
      const float tip_lift = clamp01(hit.v_uv) * 0.14f;
      const V3 jittered = {
          base_h.x * (1.0f + 0.24f * strand_var + tip_lift),
          base_h.y * (1.0f + 0.22f * strand_var + tip_lift * 0.92f),
          base_h.z * (1.0f + 0.18f * strand_var + tip_lift * 0.75f),
      };
      sp.albedo = clamp_v3(jittered, 0.015f, 0.94f);
    }
    sp.roughness = std::clamp(opt.hair.hair_params[2] + 0.04f * strand_var, 0.16f, 0.45f);
    sp.spec_weight = 0.44f;
    return sp;
  }

  // 5. Woven & Knit Textiles (`188..193u` - Estevez-Kulla Charlie Microfiber Sheen + Phase RT3 Twill/Rib Weave!)
  if (m == M::ClothLayer0Cotton || m == M::ClothLayer0Heavy || m == M::ClothLayer1Shirt ||
      m == M::ClothLayer1Knit || m == M::ClothLayer2Trousers || m == M::ClothLayer3Accent ||
      m == M::ModestyGarment) {
    sp.cls = BsdfClass::ClothCharlie;
    std::array<float, 4> c{0.15f, 0.17f, 0.22f, 0.25f};
    if (m == M::ClothLayer0Cotton || m == M::ClothLayer0Heavy) c = opt.cloth.cloth_color0;
    else if (m == M::ClothLayer1Shirt || m == M::ClothLayer1Knit) c = opt.cloth.cloth_color1;
    else if (m == M::ClothLayer2Trousers) c = opt.cloth.cloth_color2;
    else if (m == M::ClothLayer3Accent) c = opt.cloth.cloth_color3;

    V3 base_c{c[0], c[1], c[2]};
    const float macro_wear = vnoise3(hit.pos * 14.0f) - 0.5f;
    const float base_luma = luminance3(base_c);
    float wv_u = std::sin(hit.pos.x * 380.0f) * std::sin(hit.pos.y * 380.0f);
    float wv_v = macro_wear;
    float custom_rough = -1.0f;
    float custom_sheen = -1.0f;

    // Phase L&H-2 High-Resolution 2D Procedural Printed A4 Clipboard Paper (`vertex_uv` > 0.01)!
    if (m == M::ClothLayer1Shirt && hit.u_uv > 0.01f && hit.v_uv > 0.01f) {
      sp.cls = BsdfClass::DiffuseOpaque;
      const float paper_grain = (vnoise3(hit.pos * 180.0f) - 0.5f) * 0.03f;
      V3 paper{0.84f + paper_grain, 0.83f + paper_grain, 0.80f + paper_grain};
      const float v = clamp01((hit.v_uv - 0.02f) / 0.96f);  // 0 bottom -> 1 top
      if (hit.u_uv < 0.50f) {
        // Lukas Weber: German Municipal Street Map (upper 58%) + Printed Baunatal Council Roster (lower 42%)!
        const float u = clamp01((hit.u_uv - 0.02f) / 0.46f);
        const bool in_margin = (u < 0.06f || u > 0.94f || v < 0.05f || v > 0.93f);
        if (!in_margin && v > 0.42f) {
          // Top map viewport box
          const float mu = (u - 0.06f) / 0.88f;
          const float mv = (v - 0.42f) / 0.51f;
          paper = {0.82f, 0.81f, 0.76f};  // Warm cartographic paper tint
          // Green municipal park & forest parcels
          const float park_n = vnoise3({mu * 4.5f + 1.2f, mv * 4.5f + 2.7f, 0.5f});
          if (park_n > 0.64f) paper = {0.58f, 0.72f, 0.52f};
          // Pale blue Bauna stream winding across lower-right map
          const float river_y = 0.28f + 0.16f * std::sin(mu * 4.8f + 0.6f);
          if (std::fabs(mv - river_y) < 0.026f) paper = {0.52f, 0.68f, 0.80f};
          // City blocks & primary/secondary road network
          const float gx = std::fabs(std::sin((mu * 5.2f + mv * 0.6f) * kPi));
          const float gy = std::fabs(std::sin((mv * 4.4f - mu * 0.5f) * kPi));
          if (gx < 0.075f || gy < 0.085f) paper = {0.26f, 0.27f, 0.29f};
          // Warm yellow arterial highway crossing
          const float main_y = 0.62f + 0.12f * mu;
          if (std::fabs(mv - main_y) < 0.022f) paper = {0.86f, 0.74f, 0.34f};
          // Crisp dark border frame around map viewport
          if (mu < 0.018f || mu > 0.982f || mv < 0.022f || mv > 0.978f) paper = {0.16f, 0.17f, 0.19f};
        } else if (!in_margin) {
          // Lower printed council roster table rows + column dividers + simulated text ink!
          const float tu = (u - 0.06f) / 0.88f;
          const float tv = (v - 0.05f) / 0.34f;
          const float row_f = tv * 9.0f;
          const float row_fr = row_f - std::floor(row_f);
          if (row_fr < 0.09f || tv > 0.96f || tu < 0.015f || tu > 0.985f || std::fabs(tu - 0.34f) < 0.010f) {
            paper = {0.20f, 0.22f, 0.25f};
          } else if (row_fr > 0.35f && row_fr < 0.68f && tu > 0.04f && tu < 0.86f) {
            const float word_n = vnoise3({tu * 36.0f, std::floor(row_f) * 3.7f, 1.3f});
            if (word_n > 0.42f) paper = {0.24f, 0.25f, 0.28f};
          }
        }
      } else {
        // Hannah Moeller: Crisp Printed German Clinical Intake & Triage Chart w/ Table, Text & Blue Ink Notes!
        const float u = clamp01((hit.u_uv - 0.52f) / 0.46f);
        const bool in_margin = (u < 0.07f || u > 0.93f || v < 0.06f || v > 0.91f);
        if (!in_margin) {
          const float tu = (u - 0.07f) / 0.86f;
          const float tv = (v - 0.06f) / 0.85f;
          if (tv > 0.91f && tv < 0.965f) {
            // Bold dark hospital header strip
            paper = (tu < 0.68f) ? V3{0.18f, 0.22f, 0.28f} : V3{0.68f, 0.72f, 0.76f};
          } else if (tv < 0.88f) {
            const float row_f = tv * 18.0f;
            const float row_fr = row_f - std::floor(row_f);
            const int row_i = static_cast<int>(std::floor(row_f));
            if (row_fr < 0.065f || tu < 0.012f || tu > 0.988f || std::fabs(tu - 0.38f) < 0.008f) {
              paper = {0.24f, 0.26f, 0.30f};
            } else if (row_fr > 0.32f && row_fr < 0.68f && tu > 0.03f && tu < 0.92f) {
              const float wn = vnoise3({tu * 42.0f, static_cast<float>(row_i) * 4.1f, 2.9f});
              if (tu < 0.35f && wn > 0.38f) {
                paper = {0.22f, 0.24f, 0.27f};  // Printed German field labels
              } else if (tu > 0.41f && tu < 0.84f && wn > 0.48f) {
                // Handwritten blue ballpoint clinical chart notes & vitals!
                paper = ((row_i % 3) == 1) ? V3{0.14f, 0.26f, 0.56f} : V3{0.25f, 0.27f, 0.31f};
              }
            }
          }
        }
      }
      sp.albedo = clamp_v3(paper, 0.05f, 0.94f);
      sp.roughness = 0.86f;
      sp.spec_weight = 0.14f;
      sp.ior = 1.44f;
      sp.bump_n = hit.n_shade;
      return sp;
    }
    if (m == M::ClothLayer1Shirt && base_luma > 0.65f) {
      // Crisp matte white cotton medical scrub poplin (Hannah top & trousers!): fine plain cotton weave!
      wv_u = std::sin(hit.pos.x * 460.0f) * 0.72f;
      wv_v = std::sin(hit.pos.y * 460.0f) * 0.72f;
      custom_rough = 0.79f;
      custom_sheen = 0.30f;
    } else if (m == M::ClothLayer2Trousers) {
      if (base_luma > 0.58f) {
        // Crisp matte-soft white cotton medical scrub trousers — fine plain cotton weave, ZERO indigo fade!
        wv_u = std::sin(hit.pos.x * 460.0f) * 0.75f;
        wv_v = std::sin(hit.pos.y * 460.0f) * 0.75f;
        custom_rough = 0.78f;
        custom_sheen = 0.28f;
      } else if (base_c.y > base_c.z * 1.15f && base_luma < 0.28f) {
        // Olive-drab waffle-knit thermal shirt sleeves & V-neck peek (Hannah!): true 3D square waffle relief!
        const float wx = std::sin(hit.pos.x * 290.0f + hit.pos.z * 220.0f);
        const float wy = std::sin(hit.pos.y * 290.0f);
        const float waffle = wx * wy;
        wv_u = wx * 1.45f;
        wv_v = wy * 1.45f;
        base_c = base_c * (0.86f + 0.24f * (0.5f + 0.5f * waffle));
        custom_rough = 0.88f;
        custom_sheen = 0.48f;
      } else {
        // 45-deg diagonal faded indigo denim twill + subtle thigh vertical slub fade + hip whiskering (Lukas!)
        const float diag = std::sin((hit.pos.x + hit.pos.y) * 520.0f + hit.pos.z * 340.0f);
        const float slub = vnoise3({hit.pos.x * 48.0f, hit.pos.y * 9.0f, hit.pos.z * 48.0f}) - 0.5f;
        const float thigh_fade = smoothstep01(-0.08f, -0.35f, hit.pos.y) * (1.0f - smoothstep01(-0.55f, -0.78f, hit.pos.y)) *
                                 clamp01(hit.n_shade.z);
        wv_u = diag * 1.35f;
        wv_v = std::sin((hit.pos.x - hit.pos.y) * 260.0f) * 0.45f;
        base_c = lerp3(base_c, base_c * 1.32f + V3{0.035f, 0.042f, 0.058f},
                       clamp01(0.5f + 0.5f * diag) * 0.16f + thigh_fade * 0.18f + std::max(0.0f, slub) * 0.10f);
      }
    } else if (m == M::ClothLayer1Knit) {
      const bool is_olive_thermal = (base_c.y > base_c.z * 1.18f && base_luma < 0.28f);
      const bool is_heather_marl = (std::fabs(base_c.x - base_c.z) < 0.06f && base_luma > 0.16f && base_luma < 0.58f);
      if (is_olive_thermal) {
        // Horizontal waffle-knit thermal shirt (Hannah sleeves & V-neck peek!): true 3D square waffle relief!
        const float wx = std::sin(hit.pos.x * 290.0f + hit.pos.z * 220.0f);
        const float wy = std::sin(hit.pos.y * 290.0f);
        const float waffle = wx * wy;
        wv_u = wx * 1.45f;
        wv_v = wy * 1.45f;
        base_c = base_c * (0.86f + 0.24f * (0.5f + 0.5f * waffle));
        custom_rough = 0.88f;
        custom_sheen = 0.48f;
      } else if (is_heather_marl) {
        // Salt-and-pepper heather marl wool sweater (Lukas!): authentic 2-tone twisted charcoal & pale-oatmeal yarn flecks!
        const float jersey = std::sin(hit.pos.x * 340.0f + hit.pos.z * 260.0f);
        const float purl = std::sin(hit.pos.y * 490.0f);
        const float fleck_a = vnoise3(hit.pos * 235.0f);
        const float fleck_b = vnoise3(hit.pos * 470.0f + V3{4.2f, 1.9f, 7.1f});
        const float marl = (fleck_a * 0.62f + fleck_b * 0.38f) - 0.5f;
        wv_u = jersey * 1.45f;
        wv_v = purl * 1.15f;
        base_c = base_c * (0.84f + 0.46f * marl + 0.12f * (0.5f + 0.5f * jersey));
        custom_rough = 0.89f;
        custom_sheen = 0.64f;
      } else {
        // Chunky vertical cable/rib knit wales & horizontal purl loops
        const float rib = std::sin(hit.pos.x * 240.0f + hit.pos.z * 180.0f);
        const float purl = std::sin(hit.pos.y * 460.0f);
        wv_u = rib * 1.65f;
        wv_v = purl * 1.15f;
        base_c = base_c * (0.90f + 0.16f * (0.5f + 0.5f * rib));
      }
    } else if (m == M::ClothLayer0Heavy) {
      // Felted boiled wool coat (Lukas) or heavy ripstop tactical vest (Hannah): subtle brushed wool fiber nap!
      const float nap = vnoise3(hit.pos * 190.0f) - 0.5f;
      const float fine = vnoise3(hit.pos * 420.0f) - 0.5f;
      wv_u = nap * 1.25f;
      wv_v = fine * 1.10f;
      base_c = base_c * (0.94f + 0.14f * nap);
      custom_rough = 0.84f;
      custom_sheen = 0.56f;
    } else if (m == M::ClothLayer3Accent && base_c.z > base_c.x * 1.35f && base_luma > 0.18f) {
      // Sky-blue matte-satin nitrile medical exam gloves (Hannah!): smooth synthetic elastomer sheen, zero wool fuzz!
      sp.cls = BsdfClass::DiffuseOpaque;
      sp.albedo = clamp_v3(base_c * (0.86f + 0.14f * hit.ao), 0.02f, 0.94f);
      sp.roughness = 0.34f;
      sp.spec_weight = 0.54f;
      sp.ior = 1.46f;
      sp.bump_n = hit.n_shade;
      return sp;
    }
    if (m == M::ClothLayer1Shirt && opt.cloth.cloth_pattern[0] > 0.3f) {
      const float px = std::fabs(std::sin(hit.pos.x * 78.0f));
      const float py = std::fabs(std::sin(hit.pos.y * 78.0f));
      const float stripe = smoothstep01(0.76f, 0.94f, std::max(px, py));
      base_c = lerp3(base_c, base_c * 0.28f, stripe * opt.cloth.cloth_pattern[0] * 0.72f);
    }
    if (opt.cloth.cloth_pattern[2] > 0.1f) {
      const float grime = smoothstep01(0.35f, 0.85f, vnoise3(hit.pos * 9.5f)) * opt.cloth.cloth_pattern[2];
      base_c = base_c * (1.0f - 0.32f * grime);
    }
    const Onb ob = Onb::from_normal(hit.n_shade);
    sp.bump_n = norm3(hit.n_shade + ob.t * (wv_u * 0.060f) + ob.b * (wv_v * 0.042f));
    sp.albedo = clamp_v3(base_c * (0.84f + 0.16f * hit.ao) * (1.0f + 0.08f * macro_wear), 0.01f, 0.95f);
    sp.roughness = (custom_rough > 0.0f) ? custom_rough : ((m == M::ClothLayer1Knit) ? 0.86f : ((m == M::ClothLayer0Heavy) ? 0.78f : 0.70f));
    sp.sheen_weight = (custom_sheen > 0.0f) ? custom_sheen : ((m == M::ClothLayer1Knit) ? 0.62f : 0.36f);
    sp.sheen_tint = lerp3(sp.albedo, {0.95f, 0.95f, 0.96f}, 0.55f);
    return sp;
  }

  // 6. Distressed Saddle Leather / Matte Black Tactical Nylon & Rubber / Natural Birch Wood (`194u`) & Metal (`195u`)
  if (m == M::GearLeather) {
    sp.cls = BsdfClass::DiffuseOpaque;
    if (hit.ao > 0.895f) {
      // Natural warm birch plywood clipboard (Lukas!) with crisp horizontal wood-grain streaks!
      const float wg = vnoise3({hit.pos.x * 22.0f, hit.pos.y * 140.0f, hit.pos.z * 22.0f}) - 0.5f;
      sp.albedo = clamp_v3(V3{0.56f, 0.41f, 0.26f} * (0.90f + 0.22f * wg), 0.12f, 0.82f);
      sp.roughness = std::clamp(0.54f + 0.08f * wg, 0.38f, 0.72f);
      sp.spec_weight = 0.28f;
      sp.ior = 1.46f;
    } else if (hit.ao < 0.755f) {
      // Matte black tactical nylon webbing, stethoscope tubing, Motorola radio & trauma shear rings!
      const float grain = vnoise3(hit.pos * 180.0f) - 0.5f;
      sp.albedo = clamp_v3(V3{0.036f, 0.038f, 0.042f} * (0.90f + 0.20f * grain), 0.012f, 0.12f);
      sp.roughness = std::clamp(0.46f + 0.08f * grain, 0.30f, 0.66f);
      sp.spec_weight = 0.44f;
      sp.ior = 1.49f;
    } else {
      const float grain = vnoise3(hit.pos * 140.0f) - 0.5f;
      sp.albedo = clamp_v3(V3{0.14f, 0.075f, 0.042f} * (0.85f + 0.25f * grain) * (0.75f + 0.25f * hit.ao), 0.01f, 0.45f);
      sp.roughness = std::clamp(0.42f + 0.10f * grain, 0.25f, 0.62f);
      sp.spec_weight = 0.52f;
      sp.ior = 1.48f;
    }
    return sp;
  }
  if (m == M::GearMetalHardware) {
    sp.cls = BsdfClass::MetalHardware;
    sp.albedo = {0.68f, 0.69f, 0.72f};
    sp.metallic = 0.92f;
    sp.roughness = 0.24f;
    return sp;
  }

  // 7. Biological Keratin Nails, Vermilion Lip Mucosa, Tongue & Teeth
  if (m == M::NailKeratinPlate || m == M::KeratinNail) {
    sp.cls = BsdfClass::WetMucosa;
    const float tip_w = smoothstep01(0.74f, 0.94f, hit.v_uv);
    const float lun_w = (1.0f - smoothstep01(0.08f, 0.24f, hit.v_uv)) *
                        (1.0f - smoothstep01(0.25f, 0.50f, std::fabs(hit.u_uv - 0.5f)));
    sp.albedo = lerp3({0.78f, 0.56f, 0.52f}, {0.88f, 0.84f, 0.76f}, std::max(tip_w, lun_w * 0.65f));
    sp.roughness = 0.20f;
    sp.clearcoat_weight = 0.70f;
    sp.clearcoat_rough = 0.055f;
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
    const V3 t = hit.fiber;
    const float sin_ti = std::clamp(dot3(wi, t), -1.0f, 1.0f);
    const float sin_to = std::clamp(dot3(wo, t), -1.0f, 1.0f);
    const float th_h = 0.5f * (std::asin(sin_ti) + std::asin(sin_to));
    const float r_lobe = std::exp(-std::pow((th_h + 0.055f) / 0.14f, 2.0f));
    const float trt_lobe = std::exp(-std::pow((th_h - 0.085f) / 0.24f, 2.0f));
    const float tt_back = smoothstep01(-0.15f, -0.95f, dot3(wi, wo));
    const float wrap = clamp01((ndl + 0.45f) / 1.45f);
    const V3 diff = sp.albedo * (kInvPi * (0.52f * wrap + 0.48f * tt_back));
    const V3 spec = V3{0.26f, 0.25f, 0.24f} * (r_lobe * std::max(0.0f, ndl)) +
                    sp.albedo * (0.42f * trt_lobe * wrap);
    return diff + spec;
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

  // 1. Exact Snell Dielectric Cornea / Tear / Lens!
  if (sp.cls == BsdfClass::DielectricEye) {
    out_is_specular = true;
    const float eta = hit.front_face ? (1.0f / sp.ior) : sp.ior;
    const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
    const float F = schlick_fresnel(ndv, f0);
    const float sin2_t = eta * eta * std::max(0.0f, 1.0f - ndv * ndv);
    const bool tir = (sin2_t > 1.0f);
    if (tir || rng.next_f() < F) {
      out_wi = norm3(reflect3(-wo, n));
      out_weight = {1.0f, 1.0f, 1.0f};
    } else {
      const float cos_t = std::sqrt(std::max(0.0f, 1.0f - sin2_t));
      out_wi = norm3((-wo) * eta + n * (eta * ndv - cos_t));
      out_weight = sp.albedo;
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

  // 3. Hair Multi-Bounce Scattering (reflect + backlit TT forward scatter!)
  if (sp.cls == BsdfClass::HairStrand) {
    const float u = rng.next_f();
    if (u < 0.28f) {
      const V3 h = sample_ggx_half(n, sp.roughness, rng.next_f(), rng.next_f());
      out_wi = norm3(reflect3(-wo, h));
      out_weight = lerp3(sp.albedo, {0.95f, 0.94f, 0.92f}, 0.55f);
    } else if (u < 0.58f) {
      out_wi = sample_henyey_greenstein(-wo, 0.55f, rng.next_f(), rng.next_f());
      out_weight = sp.albedo * 0.92f;
    } else {
      float pdf = 1.0f;
      out_wi = sample_cosine_hemisphere(n, rng.next_f(), rng.next_f(), pdf);
      out_weight = sp.albedo;
    }
    return true;
  }

  // 4. Dual-Lobe Specular + Diffuse / Random-Walk SSS!
  const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
  const float F_view = clamp01(schlick_fresnel(ndv, f0) * sp.spec_weight + sp.clearcoat_weight * 0.25f * schlick_fresnel(ndv, 0.022f));
  const float p_spec = std::clamp(F_view, 0.04f, 0.72f);

  if (rng.next_f() < p_spec) {
    const float r_eff = (sp.clearcoat_weight > 0.25f && rng.next_f() < 0.5f) ? sp.clearcoat_rough : sp.roughness;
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
    if (intersect_bvh(scene, r, probe, ray_counter)) {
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
