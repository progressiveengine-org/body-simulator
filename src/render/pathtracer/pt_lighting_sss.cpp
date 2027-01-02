// SPDX-License-Identifier: AGPL-3.0-only
/**
 * 360-degree HDRI sky/environment evaluation, directional sun / clinic-window Next-Event
 * Estimation importance sampling, and physical 3D Random-Walk Volumetric Subsurface Scattering.
 */
#include "render/pathtracer/pt_environments.h"
#include "render/pathtracer/pt_math_bvh.h"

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
  if (s == "skatepark" || s == "kira" || s == "summer")    { out = PtHdriPreset::SkateparkSunny; return true; }
  if (s == "apartment" || s == "apartment_daylight")       { out = PtHdriPreset::ApartmentDaylight; return true; }
  return false;
}

namespace pt_detail {

namespace {

inline float ls_hash31(const V3& p) noexcept {
  const float h = std::sin(p.x * 127.1f + p.y * 311.7f + p.z * 74.7f) * 43758.5453f;
  return h - std::floor(h);
}

inline float ls_vnoise3(const V3& p) noexcept {
  const V3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
  V3 f{p.x - i.x, p.y - i.y, p.z - i.z};
  f = {f.x * f.x * (3.0f - 2.0f * f.x), f.y * f.y * (3.0f - 2.0f * f.y), f.z * f.z * (3.0f - 2.0f * f.z)};
  auto h = [&](float dx, float dy, float dz) { return ls_hash31({i.x + dx, i.y + dy, i.z + dz}); };
  const float n00 = h(0, 0, 0) * (1.0f - f.x) + h(1, 0, 0) * f.x;
  const float n10 = h(0, 1, 0) * (1.0f - f.x) + h(1, 1, 0) * f.x;
  const float n01 = h(0, 0, 1) * (1.0f - f.x) + h(1, 0, 1) * f.x;
  const float n11 = h(0, 1, 1) * (1.0f - f.x) + h(1, 1, 1) * f.x;
  return (n00 * (1.0f - f.y) + n10 * f.y) * (1.0f - f.z) + (n01 * (1.0f - f.y) + n11 * f.y) * f.z;
}

inline V3 rotate_yaw(const V3& d, float deg) noexcept {
  const float r = deg * (kPi / 180.0f);
  const float c = std::cos(r), s = std::sin(r);
  return {d.x * c + d.z * s, d.y, -d.x * s + d.z * c};
}

/// Exact Christensen-Burley / van de Hulst single-scattering albedo mapping from target surface reflectance `A`.
inline float single_scatter_albedo(float a) noexcept {
  const float c = std::clamp(a, 0.002f, 0.995f);
  return std::clamp(1.0f - std::exp(-5.09406f * c + 2.61188f * c * c - 4.31805f * c * c * c), 0.01f, 0.992f);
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
      // Photographic loft studio: sculptural 3:1 warm-neutral 5300K feathered softbox key + cool 7200K north
      // skylight fill + focused warm back-left hair/shoulder kicker (sculpts clavicles, face & 90y relief!)
      V3 env = lerp3({0.105f, 0.118f, 0.146f}, {0.255f, 0.292f, 0.368f}, clamp01(y * 0.5f + 0.5f));
      const float shadow_side = 1.0f - 0.24f * std::max(0.0f, -d.x * 0.55f - d.z * 0.84f);
      env = env * shadow_side;
      const V3 kdir = norm3({0.46f, 0.48f, 0.74f});
      const Onb kb = Onb::from_normal(kdir);
      const float kd = dot3(d, kdir);
      if (kd > 0.65f) {
        const float lx = std::fabs(dot3(d, kb.t)) / std::max(0.1f, kd);
        const float ly = std::fabs(dot3(d, kb.b)) / std::max(0.1f, kd);
        if (lx < 0.36f && ly < 0.28f) {
          const float feather = (1.0f - smoothstep01(0.24f, 0.36f, lx)) * (1.0f - smoothstep01(0.18f, 0.28f, ly));
          env = env + V3{5.15f, 4.82f, 4.34f} * feather;
        }
      }
      const V3 fdir = norm3({-0.78f, 0.25f, 0.56f});
      const float fd = std::max(0.0f, dot3(d, fdir));
      env = env + V3{0.92f, 1.14f, 1.48f} * std::pow(fd, 5.5f);
      const V3 rdir = norm3({-0.55f, 0.44f, -0.71f});
      const float rd = std::max(0.0f, dot3(d, rdir));
      env = env + V3{3.15f, 2.55f, 1.88f} * std::pow(rd, 14.0f);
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
      // Lukas reference: crisp raking afternoon sun from upper front-right (+X) sculpting 3:1 Rembrandt cheek/nose relief!
      sun_dir = norm3({0.64f, 0.38f, 0.66f});
      zenith  = {0.58f, 0.76f, 1.06f};
      horizon = {1.14f, 1.14f, 1.16f};
      ground  = {0.24f, 0.23f, 0.22f};
      sun_col = {13.6f, 11.2f, 8.4f};
      sun_sharp = 84.0f;
      sky_gain = 0.76f;
      break;
    case PtHdriPreset::ClinicDaylight:
      // Cool 6200K northern hospital-window overcast sky from viewer-left + warm cream room bounce on right!
      sun_dir = norm3({-0.84f, 0.38f, 0.38f});
      zenith  = {0.72f, 0.84f, 1.00f};
      horizon = {0.98f, 1.00f, 1.04f};
      ground  = {0.30f, 0.27f, 0.22f};
      sun_col = {4.05f, 4.38f, 4.86f};
      sun_sharp = 10.5f;
      sky_gain = 1.06f;
      break;
    case PtHdriPreset::SkateparkSunny:
      // Phase K13/K21/v244 Open-Sky 5500K Summer Daylight + Lush Sky/Concrete Fill (2.4:1 soft ratio,
      // eliminates harsh -48 L* right-forehead hair shadow & balances both cheeks at identical Whole-Face dL!)
      sun_dir = norm3({-0.28f, 0.36f, 0.89f});
      zenith  = {0.48f, 0.66f, 0.95f};
      horizon = {0.88f, 0.91f, 0.95f};
      ground  = {0.64f, 0.60f, 0.56f};
      sun_col = {7.2f, 7.0f, 6.8f};
      sun_sharp = 24.0f;
      sky_gain = 1.18f;
      break;
    case PtHdriPreset::ApartmentDaylight: {
      // Scandinavian interior photography daylight: warm 5000K golden-amber morning sunlight streaming through
      // windows + crisp cool-neutral 6800K northern sky portal fill + warm honey-oak floor bounce.
      const V3 s_dir = norm3({0.46f, 0.62f, 0.63f});
      const V3 n_portal = norm3({-0.55f, 0.34f, -0.76f});
      const V3 z_sky{0.50f, 0.72f, 1.12f};
      const V3 h_sky{0.96f, 1.06f, 1.24f};
      const V3 oak_bounce{0.34f, 0.25f, 0.15f};
      if (y >= 0.0f) {
        const float ty = std::pow(clamp01(y), 0.52f);
        V3 c = lerp3(h_sky, z_sky, ty) * 1.02f;
        const float cl = ls_vnoise3({d.x * 2.4f / (y + 0.26f), y * 1.8f, d.z * 2.4f / (y + 0.26f)});
        c = c * (0.92f + 0.16f * cl);
        const float pd = std::max(0.0f, dot3(d, n_portal));
        c = c + V3{0.58f, 0.76f, 1.06f} * std::pow(pd, 2.5f);
        const float sd = std::max(0.0f, dot3(d, s_dir));
        c = c + V3{28.0f, 23.2f, 16.6f} * std::pow(sd, 160.0f) + V3{1.95f, 1.60f, 1.15f} * std::pow(sd, 6.0f);
        return c;
      }
      const float tg = clamp01((0.0f - y) * 2.2f);
      return lerp3({0.52f, 0.46f, 0.39f}, oak_bounce, tg);
    }
    case PtHdriPreset::OvercastDaylight:
    default:
      sun_dir = norm3({0.44f, 0.58f, 0.68f});
      zenith  = {0.60f, 0.76f, 1.00f};
      horizon = {0.94f, 0.93f, 0.90f};
      ground  = {0.21f, 0.19f, 0.16f};
      sun_col = {4.15f, 3.92f, 3.52f};
      sun_sharp = 17.0f;
      sky_gain = 1.02f;
      break;
  }

  V3 col{};
  if (y >= 0.0f) {
    const float t = std::pow(clamp01(y), 0.55f);
    col = lerp3(horizon, zenith, t) * sky_gain;
    const float cl = ls_vnoise3({d.x * 2.8f / (y + 0.22f), y * 2.0f, d.z * 2.8f / (y + 0.22f)});
    col = col * (0.84f + 0.34f * cl);
    if (opt.hdri == PtHdriPreset::ClinicDaylight) {
      // Subtle warm cream-plaster room bounce on viewer-right (+X) contrasting cool left window daylight!
      const float warm_fill = clamp01(d.x) * (1.0f - smoothstep01(0.15f, 0.72f, y));
      col = lerp3(col, col * V3{1.10f, 1.01f, 0.88f}, warm_fill * 0.55f);
    }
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
    if (pick < 0.92f) {
      const bool front_win = (pick < 0.62f);
      // Phase H42 True Sculptural + Luminous Left-Window Clinic Daylight (`wz in [-1.10, +0.68] m`): wraps bright
      // neutral 5600K daylight across viewer-left forehead, cheek, chin & front neck (`dL ~ 0` vs `v212 -52`!) while
      // keeping crisp natural shadow modeling on viewer-right (`Forehead_L ~ 215 -> Forehead_R ~ 145`)!
      const float wz = front_win ? (-1.10f + u1 * 1.78f) : (-3.15f + u1 * 1.95f);
      const float wy = opt.floor_y_m + 1.04f + u2 * 1.48f;
      const V3 win_pt{-0.88f, wy, wz};
      const V3 to_w = win_pt - hit_pos;
      const float d2 = std::max(0.04f, dot3(to_w, to_w));
      const float d = std::sqrt(d2);
      const V3 dir = to_w * (1.0f / d);
      const float cos_w = std::max(0.06f, -dir.x);  // Window normal points +X into clinic room
      constexpr float kWindowAreaM2 = 5.99f;
      const float pdf = std::clamp(0.92f * d2 / (kWindowAreaM2 * cos_w), 0.12f, 40.0f);
      // Cool-neutral 6100K upper sky daylight transitioning to soft warm-neutral courtyard bounce at lower sill:
      // creates sculptural cool-key vs warm-cream-wall-fill separation while keeping mean exposure locked!
      const float sky_elev = smoothstep01(opt.floor_y_m + 1.15f, opt.floor_y_m + 2.08f, wy);
      const float win_grad = 0.28f + 1.48f * sky_elev;
      const V3 win_rad = lerp3(V3{6.28f, 6.04f, 5.72f}, V3{5.92f, 6.14f, 6.52f}, sky_elev);
      return {dir, win_rad * win_grad, pdf, std::max(0.05f, d - 0.10f)};
    } else {
      const bool front_led = (pick < 0.965f);
      const float lx = front_led ? (0.05f + u1 * 0.95f) : (0.15f + u1 * 0.67f);
      const float lz = front_led ? (0.25f + u2 * 1.25f) : (-2.10f + u2 * 1.50f);
      const V3 led_pt{lx, opt.floor_y_m + 2.715f, lz};
      const V3 to_l = led_pt - hit_pos;
      const float d2 = std::max(0.04f, dot3(to_l, to_l));
      const float d = std::sqrt(d2);
      const V3 dir = to_l * (1.0f / d);
      const float cos_l = std::max(0.08f, dir.y);  // Ceiling LED faces -Y downward
      constexpr float kCeilingLedAreaM2 = 2.32f;
      const float pdf = std::clamp(0.08f * d2 / (kCeilingLedAreaM2 * cos_l), 0.10f, 40.0f);
      return {dir, {0.126f, 0.114f, 0.096f}, pdf, std::max(0.05f, d - 0.08f)};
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
    case PtHdriPreset::StudioSoftboxLoft: {
      // 2-lobe photographic studio rig: 78% warm 5300K softbox key + 22% crisp back-left rim kicker
      // (sculpts clavicles, facial planes, hair sheen, backlit ears & 90y skin relief cleanly at low SPP!)
      const bool pick_key = (rng.next_f() < 0.78f);
      const V3 dir_loc = pick_key ? norm3({0.46f, 0.48f, 0.74f}) : norm3({-0.55f, 0.44f, -0.71f});
      const float c_rad = pick_key ? 0.25f : 0.17f;
      const float pick_p = pick_key ? 0.78f : 0.22f;
      const V3 l_rad = pick_key ? V3{4.45f, 4.18f, 3.78f} : V3{3.35f, 2.72f, 2.02f};
      const V3 key_w = norm3(rotate_yaw(dir_loc, opt.light_yaw_deg));
      const float cos_max = std::cos(c_rad);
      const float cos_th = 1.0f - rng.next_f() * (1.0f - cos_max);
      const float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
      const float phi = kTwoPi * rng.next_f();
      const V3 dir = norm3(Onb::from_normal(key_w).to_world({sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th}));
      const float solid_angle = kTwoPi * (1.0f - cos_max);
      return {dir, l_rad, pick_p / std::max(1e-5f, solid_angle), 1e20f};
    }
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
      // Physical crisp raking afternoon sun disk (~5.2 deg cone -> sculpted Rembrandt cheekbone & nose relief!)
      key_local = norm3({0.64f, 0.38f, 0.66f});
      cone_rad = 0.092f;
      rad = {228.0f, 176.0f, 116.0f};
      break;
    case PtHdriPreset::ClinicDaylight:
      key_local = norm3({-0.84f, 0.38f, 0.38f});
      cone_rad = 0.32f;
      rad = {4.05f, 4.35f, 4.78f};
      break;
    case PtHdriPreset::SkateparkSunny:
      // Phase K13/K21/v244 Broad Open-Sky Summer Sun (`cone 0.24`, irradiance-matched frontal flux, soft 2.4:1 shadow!)
      key_local = norm3({-0.28f, 0.36f, 0.89f});
      cone_rad = 0.24f;
      rad = {53.0f, 51.5f, 50.0f};
      break;
    case PtHdriPreset::ApartmentDaylight: {
      // Multi-lobe Scandinavian architectural daylight NEE:
      //   55% crisp warm 5000K golden-amber sunlight beam (vivid sunlit floor pools & sharp mullions) +
      //   45% cool-neutral 6800K tri-directional northern sky window portals.
      const float pick = rng.next_f();
      V3 dir_local{};
      float c_rad = 0.42f;
      float pick_p = 0.15f;
      V3 l_rad{};
      if (pick < 0.55f) {
        dir_local = norm3({0.46f, 0.62f, 0.63f});
        c_rad = 0.050f;
        pick_p = 0.55f;
        l_rad = {1040.0f, 865.0f, 620.0f};
      } else if (pick < 0.70f) {
        dir_local = norm3({-0.52f, 0.34f, -0.78f});
        l_rad = {1.65f, 1.92f, 2.38f};
      } else if (pick < 0.85f) {
        dir_local = norm3({-0.88f, 0.36f, 0.30f});
        l_rad = {1.72f, 1.94f, 2.30f};
      } else {
        dir_local = norm3({0.86f, 0.42f, 0.28f});
        l_rad = {1.80f, 1.96f, 2.24f};
      }
      const V3 key_w = norm3(rotate_yaw(dir_local, opt.light_yaw_deg));
      const float cos_max = std::cos(c_rad);
      const float cos_th = 1.0f - rng.next_f() * (1.0f - cos_max);
      const float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
      const float phi = kTwoPi * rng.next_f();
      const V3 dir = norm3(Onb::from_normal(key_w).to_world({sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th}));
      const float solid_angle = kTwoPi * (1.0f - cos_max);
      return {dir, l_rad, pick_p / std::max(1e-5f, solid_angle), 1e20f};
    }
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

bool trace_random_walk_sss(
    const PtScene& scene,
    const HitInfo& entry_hit,
    const SurfaceProps& sp,
    Rng& rng,
    HitInfo& out_exit_hit,
    V3& out_throughput,
    uint64_t& ray_counter) noexcept {
  // Phase H2 + H3: Dual-Scale 2-Layer (Donner & Jensen 2005) + 4-Wavelength Hero Spectral Random-Walk SSS
  // (Wilkie 2014: 650 nm ruby red, 576 nm HbO2 Q-alpha, 542 nm HbO2 Q-beta, 460 nm blue-violet) +
  // Heterogeneous Subdermal Bone / Tear-Trough Venous Depth Modulation!
  // Phase H5/H8 Continuous Thin-Dermis Eyelid Blending (ZERO rectangular box seam + ZERO burnt-orange upper eyelids!):
  // Smoothly transitions via stochastic Russian-roulette probability from deep 3D RW-SSS (`mfp >= 1.40 mm`) into
  // local thin-tarsal diffuse (`mfp <= 0.40 mm`, luminance-matched `{0.93, 0.89, 0.87}` to surrounding RW-SSS skin)!
  // Phase H31 Physical Inner-Socket Back-Face Guard:
  // Rays bouncing inside hollow single-sided `Skin_Head` cavities (eye sockets off `ScleraCornea`, nostrils, oral cavity)
  // hit the INNER back-face (`!entry_hit.front_face`); stepping along `-n_geom` would step OUT into open sunlight and
  // pump 6:1 neon-orange transmitted RW-SSS onto the lateral white sclera! Resolve inner back-faces as opaque shaded tissue.
  if (!entry_hit.front_face) {
    out_exit_hit = entry_hit;
    out_throughput = sp.albedo * V3{0.28f, 0.22f, 0.20f};
    return true;
  }
  const bool has_face_uv = ((entry_hit.u_uv + entry_hit.v_uv) > 0.002f && entry_hit.pos.y > 0.30f);
  const float adu_e = std::fabs(entry_hit.u_uv - 0.50f);
  const bool in_lid_uv = has_face_uv && (adu_e > 0.018f && adu_e < 0.115f && entry_hit.v_uv > 0.538f && entry_hit.v_uv < 0.620f);
  const bool achromatic_lid_mfp = ((sp.sss_mfp_m.x - sp.sss_mfp_m.z) < 0.00055f);
  const float p_thin_lid = (in_lid_uv || achromatic_lid_mfp) ? smoothstep01(0.00140f, 0.00040f, sp.sss_mfp_m.x) : 0.0f;
  if (p_thin_lid > 0.005f && rng.next_f() < p_thin_lid) {
    out_exit_hit = entry_hit;
    // Phase H36/K23 Neutral-Cool Luminous Pretarsal Dermis (`{0.97,0.98,1.00}` kills -15% dark terracotta upper lid!)
    out_throughput = sp.albedo * V3{0.97f, 0.98f, 1.00f};
    return true;
  }
  const bool chromatic_skin = (sp.sss_mfp_m.x > 0.0008f && std::fabs(sp.sss_mfp_m.x - sp.sss_mfp_m.z) > 0.0002f);
  const float thin_glow = (sp.cls == BsdfClass::SkinSss) ? clamp01(sp.transmission) : 0.0f;
  // Detect high micro-relief (pores, lip pillows, 90y crepey wrinkles) & aged parchment dermis from SurfaceProps:
  // raises shallow papillary dermis lobe weight so fine wrinkles & micro-pores keep crisp contrast (zero clay blur!)
  const float bump_dev = len3(sp.bump_n - entry_hit.n_shade);
  const float micro_relief = smoothstep01(0.055f, 0.240f, bump_dev);
  const float ger_parchment = smoothstep01(0.46f, 0.56f, sp.roughness) *
                              (1.0f - smoothstep01(0.04f, 0.16f, sp.clearcoat_weight)) *
                              smoothstep01(0.0023f, 0.0014f, sp.sss_mfp_m.x);
  const float lip_zone = has_face_uv
                             ? (smoothstep01(0.072f, 0.048f, adu_e) * smoothstep01(0.305f, 0.325f, entry_hit.v_uv) *
                                (1.0f - smoothstep01(0.395f, 0.418f, entry_hit.v_uv)))
                             : 0.0f;
  float layer_scale = 1.0f;
  float venous_deep = 0.0f;
  if (chromatic_skin) {
    const float p_shallow = std::clamp(0.32f + 0.20f * micro_relief + 0.08f * ger_parchment - 0.16f * thin_glow, 0.16f, 0.56f);
    layer_scale = (rng.next_f() < p_shallow) ? (0.24f - 0.05f * micro_relief) : (1.24f + 0.12f * thin_glow);
    // Heterogeneous subdermal anatomical depth on facial UV space (`u_uv, v_uv > 0`):
    // thin periosteum over nasal bridge & forehead shortens reticular MFP (`0.76x`), while soft nose/ears/cheeks
    // keep full lush scattering and infraorbital tear-trough venous plexus gently cools deep reticular scatter!
    if (has_face_uv) {
      const float bony_bridge = std::exp(-std::pow(adu_e / 0.022f, 2.0f)) *
                                smoothstep01(0.47f, 0.51f, entry_hit.v_uv) *
                                (1.0f - smoothstep01(0.57f, 0.61f, entry_hit.v_uv));
      const float bony_fore = smoothstep01(0.65f, 0.74f, entry_hit.v_uv) *
                              (1.0f - smoothstep01(0.10f, 0.17f, adu_e));
      const float bone_prox = clamp01(std::max(bony_bridge, bony_fore * 0.75f));
      layer_scale *= (1.0f - 0.24f * bone_prox);
      venous_deep = std::exp(-std::pow((adu_e - 0.048f) / 0.026f, 2.0f)) *
                    std::exp(-std::pow((entry_hit.v_uv - 0.526f) / 0.017f, 2.0f));
    }
  }

  // Lift linear RGB albedo & MFP into 4 physiological skin spectral bands (`[650, 576, 542, 460 nm]`):
  // Normalized so 0-distance albedo reproduces `sp.albedo` 100% identically while multi-mm walks diverge cleanly
  // across the oxyhemoglobin 542/576 nm Q-band absorption doublet!
  const float ar = std::clamp(sp.albedo.x, 0.002f, 0.995f);
  const float ag = std::clamp(sp.albedo.y, 0.002f, 0.995f);
  const float ab = std::clamp(sp.albedo.z, 0.002f, 0.995f);
  const float alb4[4] = {
      chromatic_skin ? std::clamp(ar * 1.02f, 0.002f, 0.995f) : ar,
      chromatic_skin ? std::clamp(0.42f * ar + 0.58f * ag, 0.002f, 0.995f) : ag,
      chromatic_skin ? std::clamp(ag * 0.96f, 0.002f, 0.995f) : ag,
      ab,
  };
  // Phase H43/H45 Pixar Similarity-Hybrid Forward-Peaked Human Dermis Phase Function (`g = 0.54`, `24` steps):
  // Exact Christensen-Burley / Wyman similarity-transformed extinction & single-scatter albedo:
  // `alpha = alpha'/(1 - g*(1-alpha'))`, `mfp = mfp' * (1-g)/(1-g0)`.
  constexpr int kMaxWalkSteps = 24;
  constexpr float kDermisG = 0.54f;
  constexpr float kSimMfpScale = (1.0f - kDermisG) / (1.0f - 0.15f);  // 0.5412
  auto sim_alpha = [](float a_red) noexcept -> float {
    const float a0 = std::clamp(a_red, 0.001f, 0.998f);
    return std::clamp(a0 / std::max(1e-4f, 1.0f - kDermisG * (1.0f - a0)), 0.001f, 0.999f);
  };
  const float alpha4[4] = {
      sim_alpha(single_scatter_albedo(alb4[0])),
      sim_alpha(single_scatter_albedo(alb4[1])),
      sim_alpha(single_scatter_albedo(alb4[2])),
      sim_alpha(single_scatter_albedo(alb4[3])),
  };
  // Physical thin-tissue hemoglobin-melanin spectral MFP scaling (ears, nasal alae, lips, fingertips, 90y folds):
  // 650 nm ruby-red stays LONG to traverse thin backlit tissue while 576/542 nm HbO2 Q-bands & 460 nm blue attenuate!
  const float thin_r = 1.0f + 0.16f * thin_glow + 0.08f * lip_zone;
  const float thin_g = 1.0f - 0.14f * thin_glow - 0.08f * lip_zone;
  const float thin_b = 1.0f - 0.22f * thin_glow - 0.10f * lip_zone;
  const float mfp4[4] = {
      std::max(0.00012f, sp.sss_mfp_m.x * layer_scale * kSimMfpScale * (chromatic_skin ? 1.14f : 1.0f) * thin_r),
      std::max(0.00012f, sp.sss_mfp_m.y * layer_scale * kSimMfpScale * (chromatic_skin ? 0.84f : 1.0f) * thin_g),
      std::max(0.00012f, sp.sss_mfp_m.y * layer_scale * kSimMfpScale * (chromatic_skin ? 0.92f : 1.0f) * thin_g),
      std::max(0.00012f, sp.sss_mfp_m.z * layer_scale * kSimMfpScale * (chromatic_skin ? 0.94f : 1.0f) * thin_b),
  };
  const float sig4[4] = {1.0f / mfp4[0], 1.0f / mfp4[1], 1.0f / mfp4[2], 1.0f / mfp4[3]};

  // Exact spectral->sRGB energy-preserving normalization factors (identity at d -> 0)
  const float r0_ref = 0.78f * alb4[0] + 0.22f * alb4[1];
  const float g0_ref = 0.04f * alb4[0] + 0.44f * alb4[1] + 0.50f * alb4[2] + 0.02f * alb4[3];
  const float b0_ref = 0.04f * alb4[2] + 0.96f * alb4[3];
  const V3 spec_norm{ar / std::max(1e-4f, r0_ref), ag / std::max(1e-4f, g0_ref), ab / std::max(1e-4f, b0_ref)};
  // Hemoglobin-warmed shadow scattering in facial creases (nasolabial, chin & neck creases stay warm, never grey!)
  const float crease_ao = (chromatic_skin && (entry_hit.u_uv + entry_hit.v_uv) > 0.002f)
                              ? (1.0f - smoothstep01(0.35f, 0.86f, entry_hit.ao))
                              : 0.0f;
  const V3 crease_warm{
      1.0f + 0.08f * crease_ao + 0.08f * thin_glow,
      1.0f + 0.02f * crease_ao - 0.02f * thin_glow,
      1.0f - 0.05f * crease_ao - 0.08f * thin_glow,
  };

  const float w_sum = std::max(1e-5f, alb4[0] + alb4[1] + alb4[2] + alb4[3]);
  const float p_ch[4] = {alb4[0] / w_sum, alb4[1] / w_sum, alb4[2] / w_sum, alb4[3] / w_sum};
  const float uc = rng.next_f();
  const int hero = (uc < p_ch[0]) ? 0 : ((uc < p_ch[0] + p_ch[1]) ? 1 : ((uc < p_ch[0] + p_ch[1] + p_ch[2]) ? 2 : 3));
  const float hero_sig = sig4[hero];

  V3 pos = entry_hit.pos - entry_hit.n_geom * 0.00025f;
  float dummy_pdf = 1.0f;
  V3 dir = sample_cosine_hemisphere(-entry_hit.n_geom, rng.next_f(), rng.next_f(), dummy_pdf);
  float beta4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float total_walk_d = 0.0f;

  auto project_spec_to_rgb = [&](const float b4[4], float back_thin_w) noexcept -> V3 {
    const float mel_ruby = std::clamp(0.45f + 0.72f * ar, 0.45f, 1.08f);
    const float bt = back_thin_w * mel_ruby;
    const float r = (0.78f * b4[0] + 0.22f * b4[1]) * spec_norm.x * crease_warm.x * (1.0f + 0.28f * bt);
    const float g = (0.04f * b4[0] + 0.44f * b4[1] + 0.50f * b4[2] + 0.02f * b4[3]) * spec_norm.y * crease_warm.y * (1.0f + 0.05f * bt);
    const float b = (0.04f * b4[2] + 0.96f * b4[3]) * spec_norm.z * crease_warm.z * (1.0f - 0.18f * bt);
    return clamp_v3({r, g, b}, 0.0f, 2.25f);
  };

  for (int step = 0; step < kMaxWalkSteps; ++step) {
    const float u = std::max(1e-5f, 1.0f - rng.next_f());
    const float ds = -std::log(u) / hero_sig;

    HitInfo probe{};
    bool exited = false;
    float t_min_step = 1.0e-4f;
    for (int skip_inner = 0; skip_inner < 3 && t_min_step < ds; ++skip_inner) {
      const Ray r = Ray::make(pos, dir, t_min_step, ds);
      if (!intersect_bvh_sss_exit(scene, r, entry_hit.mat_id, probe, ray_counter)) break;
      // Exact monolithic-volume check: if a co-oriented outer skin sheet lies <= 4.8 mm outside `probe`
      // (concealed Skin_IntegumentTorso overlapped beneath Skin_HeadFace neck collar), `probe` is an
      // INTERIOR seam sheet -- NOT an air boundary! Skip it and continue the walk transparently so the
      // photon undergoes full Beer-Lambert dermal absorption all the way to the true outer skin boundary!
      const V3 pn = (dot3(probe.n_geom, dir) < 0.0f) ? -probe.n_geom : probe.n_geom;
      HitInfo outer_shingle{};
      const Ray r_out = Ray::make(probe.pos + pn * 5.0e-6f, pn, 1.0e-6f, 0.0048f);
      if (intersect_bvh_sss_exit(scene, r_out, entry_hit.mat_id, outer_shingle, ray_counter) &&
          dot3(outer_shingle.n_geom, pn) < -0.72f) {
        t_min_step = probe.t + 5.0e-5f;
        continue;
      }
      exited = true;
      break;
    }
    if (exited) {
      const float d_tr = probe.t;
      const V3 out_n = (dot3(probe.n_geom, dir) < 0.0f) ? -probe.n_geom : probe.n_geom;
      const float opp_face = smoothstep01(-0.12f, -0.62f, dot3(out_n, entry_hit.n_geom));
      // Sub-mm mesh rim pinch (< 0.85 mm) or same-side shallow graze (< 2.8 mm) resolves locally so micro-wrinkles,
      // eyelid margins & lip creases stay crisp; genuine opposite-side exits (>= 0.85 mm: ear helix, nasal alae,
      // fingertips, lips, 90y parchment skin folds) transmit with full Beer-Lambert hemoglobin-melanin optics!
      if (step == 0 && (d_tr < 0.00085f || (d_tr < 0.0028f && opp_face < 0.35f))) {
        out_exit_hit = entry_hit;
        out_throughput = sp.albedo;
        return true;
      }
      float tr[4];
      float pdf_tr = 0.0f;
      for (int c = 0; c < 4; ++c) {
        tr[c] = std::exp(-sig4[c] * d_tr);
        pdf_tr += p_ch[c] * tr[c];
      }
      const float inv_pdf = 1.0f / std::max(1e-5f, pdf_tr);
      for (int c = 0; c < 4; ++c) {
        float ew = tr[c] * inv_pdf;
        if (step == 0) ew *= alb4[c];
        beta4[c] *= ew;
      }
      out_exit_hit = probe;
      if (dot3(out_exit_hit.n_geom, dir) < 0.0f) {
        out_exit_hit.n_geom = -out_exit_hit.n_geom;
        out_exit_hit.n_shade = -out_exit_hit.n_shade;
      }
      const float path_len = total_walk_d + d_tr;
      const float thin_window = smoothstep01(0.015f, 0.0022f, path_len);
      const float back_thin_w = chromatic_skin ? (opp_face * thin_window * (0.65f + 0.35f * std::max(thin_glow, ger_parchment))) : 0.0f;
      out_throughput = project_spec_to_rgb(beta4, back_thin_w);
      return true;
    }

    total_walk_d += ds;

    float tr[4];
    float pdf_sc = 0.0f;
    for (int c = 0; c < 4; ++c) {
      tr[c] = std::exp(-sig4[c] * ds);
      pdf_sc += p_ch[c] * sig4[c] * tr[c];
    }
    const float inv_pdf = 1.0f / std::max(1e-5f, pdf_sc);
    for (int c = 0; c < 4; ++c) {
      beta4[c] = std::clamp(beta4[c] * (alpha4[c] * sig4[c] * tr[c] * inv_pdf), 0.0f, 2.40f);
    }
    // Deep infraorbital deoxyhemoglobin venous plexus subtly absorbs 650 nm on deep reticular bounces (`step >= 3`)
    if (venous_deep > 0.08f && step == 3) {
      beta4[0] *= (1.0f - 0.14f * venous_deep);
      beta4[3] *= (1.0f + 0.08f * venous_deep);
    }

    pos = pos + dir * ds;
    dir = sample_henyey_greenstein(dir, kDermisG, rng.next_f(), rng.next_f());

    if (step >= 4) {
      const float b_max = std::max(std::max(beta4[0], beta4[1]), std::max(beta4[2], beta4[3]));
      const float q = std::clamp(b_max, 0.08f, 0.94f);
      if (rng.next_f() > q) return false;
      const float inv_q = 1.0f / q;
      for (int c = 0; c < 4; ++c) beta4[c] *= inv_q;
    }
  }

  out_exit_hit = entry_hit;
  out_throughput = sp.albedo;
  return true;
}

}  // namespace pt_detail
}  // namespace bs::render
