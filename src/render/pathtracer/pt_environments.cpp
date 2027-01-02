// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase L&H-1: Real 3D Procedural Photographic Environments (`CourtyardLukas` & `ClinicHannah`).
 *
 * Coordinate convention matches `ProceduralSkeleton`:
 *   - Subject stands near X = 0, Z = 0, feet resting at `Y = floor_y_m` (~ -0.90 m), head at `Y ~ floor_y + 1.68..1.81 m`.
 *   - Subject faces `+Z` toward the camera (`cam_z > 0`), so background architecture sits in `-Z`!
 *   - Viewer's LEFT is `-X` (subject's anatomical right), Viewer's RIGHT is `+X` (subject's anatomical left).
 */
#include "render/pathtracer/pt_environments.h"
#include "render/pathtracer/pt_apartment_exterior.h"
#include "render/pathtracer/pt_math_bvh.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>

namespace bs::render {

bool parse_pt_env_preset(std::string_view slug, PtEnvPreset& out) noexcept {
  std::string s;
  s.reserve(slug.size());
  for (char c : slug) {
    s.push_back((c == '-' || c == ' ') ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (s.empty() || s == "none" || s == "studio" || s == "off") { out = PtEnvPreset::None; return true; }
  if (s == "courtyard_lukas" || s == "courtyard" || s == "lukas" || s == "plaza") {
    out = PtEnvPreset::CourtyardLukas;
    return true;
  }
  if (s == "clinic_hannah" || s == "clinic" || s == "hannah" || s == "infirmary") {
    out = PtEnvPreset::ClinicHannah;
    return true;
  }
  if (s == "skatepark_kira" || s == "skatepark" || s == "kira") {
    out = PtEnvPreset::SkateparkKira;
    return true;
  }
  if (s == "apartment_hannah" || s == "apartment") {
    out = PtEnvPreset::ApartmentHannah;
    return true;
  }
  return false;
}

namespace {

using F3 = std::array<float, 3>;

inline uint32_t env_hash(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

inline float env_rand(uint32_t& s) noexcept {
  s = env_hash(s + 0x9E3779B9u);
  return static_cast<float>(s & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline F3 sub3(F3 a, F3 b) noexcept { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

inline F3 unit_normal(F3 a, F3 b, F3 c) noexcept {
  const F3 e1 = sub3(b, a);
  const F3 e2 = sub3(c, a);
  const float nx = e1[1] * e2[2] - e1[2] * e2[1];
  const float ny = e1[2] * e2[0] - e1[0] * e2[2];
  const float nz = e1[0] * e2[1] - e1[1] * e2[0];
  const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
  if (l < 1e-8f) return {0.0f, 1.0f, 0.0f};
  return {nx / l, ny / l, nz / l};
}

void add_tri(
    std::vector<PtTriangle>& out,
    F3 p0,
    F3 p1,
    F3 p2,
    uint8_t mat,
    std::array<float, 2> uv0 = {0.0f, 0.0f},
    std::array<float, 2> uv1 = {1.0f, 0.0f},
    std::array<float, 2> uv2 = {1.0f, 1.0f},
    float ao = 0.92f) {
  const F3 n = unit_normal(p0, p1, p2);
  PtTriangle tr{};
  tr.p0 = p0; tr.p1 = p1; tr.p2 = p2;
  tr.n0 = n; tr.n1 = n; tr.n2 = n; tr.fn = n;
  tr.f0 = tr.f1 = tr.f2 = {0.0f, 1.0f, 0.0f};
  tr.uv0 = uv0; tr.uv1 = uv1; tr.uv2 = uv2;
  tr.ao0 = tr.ao1 = tr.ao2 = ao;
  tr.mat_id = mat;
  out.push_back(tr);
}

void add_quad(
    std::vector<PtTriangle>& out,
    F3 a,
    F3 b,
    F3 c,
    F3 d,
    uint8_t mat,
    float uv_u = 1.0f,
    float uv_v = 1.0f,
    float ao = 0.92f) {
  add_tri(out, a, b, c, mat, {0.0f, 0.0f}, {uv_u, 0.0f}, {uv_u, uv_v}, ao);
  add_tri(out, a, c, d, mat, {0.0f, 0.0f}, {uv_u, uv_v}, {0.0f, uv_v}, ao);
}

void add_box(
    std::vector<PtTriangle>& out,
    float x0,
    float y0,
    float z0,
    float x1,
    float y1,
    float z1,
    uint8_t mat,
    float color_tag = 0.5f,
    float ao = 0.92f) {
  const float u = color_tag;
  // +Z front
  add_quad(out, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, mat, u, 1.0f, ao);
  // -Z back
  add_quad(out, {x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, mat, u, 1.0f, ao);
  // -X left
  add_quad(out, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}, mat, u, 1.0f, ao);
  // +X right
  add_quad(out, {x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, mat, u, 1.0f, ao);
  // +Y top
  add_quad(out, {x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}, mat, u, 1.0f, ao);
  // -Y bottom
  add_quad(out, {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, mat, u, 1.0f, ao);
}

void add_cylinder(
    std::vector<PtTriangle>& out,
    F3 p0,
    F3 p1,
    float r0,
    float r1,
    int segs,
    uint8_t mat,
    float color_tag = 0.5f) {
  const F3 ax = sub3(p1, p0);
  const float len = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
  if (len < 1e-4f) return;
  const F3 w{ax[0] / len, ax[1] / len, ax[2] / len};
  const F3 ref = (std::fabs(w[1]) < 0.9f) ? F3{0.0f, 1.0f, 0.0f} : F3{1.0f, 0.0f, 0.0f};
  F3 u{
      ref[1] * w[2] - ref[2] * w[1],
      ref[2] * w[0] - ref[0] * w[2],
      ref[0] * w[1] - ref[1] * w[0],
  };
  const float ul = std::max(1e-6f, std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]));
  u = {u[0] / ul, u[1] / ul, u[2] / ul};
  const F3 v{
      w[1] * u[2] - w[2] * u[1],
      w[2] * u[0] - w[0] * u[2],
      w[0] * u[1] - w[1] * u[0],
  };

  constexpr float kTwoPi = 6.283185307179586f;
  for (int i = 0; i < segs; ++i) {
    const float a0 = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
    const float a1 = kTwoPi * static_cast<float>(i + 1) / static_cast<float>(segs);
    const float c0 = std::cos(a0), s0 = std::sin(a0);
    const float c1 = std::cos(a1), s1 = std::sin(a1);
    const F3 d0{u[0] * c0 + v[0] * s0, u[1] * c0 + v[1] * s0, u[2] * c0 + v[2] * s0};
    const F3 d1{u[0] * c1 + v[0] * s1, u[1] * c1 + v[1] * s1, u[2] * c1 + v[2] * s1};
    const F3 q0{p0[0] + d0[0] * r0, p0[1] + d0[1] * r0, p0[2] + d0[2] * r0};
    const F3 q1{p0[0] + d1[0] * r0, p0[1] + d1[1] * r0, p0[2] + d1[2] * r0};
    const F3 q2{p1[0] + d1[0] * r1, p1[1] + d1[1] * r1, p1[2] + d1[2] * r1};
    const F3 q3{p1[0] + d0[0] * r1, p1[1] + d0[1] * r1, p1[2] + d0[2] * r1};
    add_quad(out, q0, q1, q2, q3, mat, color_tag, 1.0f, 0.90f);
  }
}

/// Builds a realistic European spring silver-birch tree with dark-lenticel white trunk,
/// ascending branches, and hundreds of sunlit translucent yellow-green diamond leaf cards!
void add_birch_tree(
    std::vector<PtTriangle>& out,
    float cx,
    float floor_y,
    float cz,
    float height_m,
    float crown_rad,
    uint32_t seed) {
  using namespace pt_env_mat;
  uint32_t s = seed;
  // Slender leaning European silver-birch trunk (2 segments + fine secondary twigs!)
  const float lean_x = (env_rand(s) - 0.5f) * 0.16f;
  const float lean_z = (env_rand(s) - 0.5f) * 0.14f;
  const F3 base{cx, floor_y, cz};
  const F3 mid{cx + lean_x * 0.5f, floor_y + height_m * 0.52f, cz + lean_z * 0.5f};
  const F3 top{cx + lean_x, floor_y + height_m * 0.92f, cz + lean_z};
  add_cylinder(out, base, mid, 0.066f, 0.048f, 8, kBirchBark);
  add_cylinder(out, mid, top, 0.048f, 0.022f, 8, kBirchBark);

  // 8 primary birch boughs + secondary forks radiating upward & outward
  for (int b = 0; b < 8; ++b) {
    const float frac = 0.34f + 0.075f * static_cast<float>(b);
    const float ang = static_cast<float>(b) * 2.39996f + env_rand(s) * 0.45f;
    const float blen = crown_rad * (0.72f + 0.42f * env_rand(s));
    const F3 b0{cx + lean_x * frac, floor_y + height_m * frac, cz + lean_z * frac};
    const F3 b1{b0[0] + std::cos(ang) * blen, b0[1] + blen * (0.48f + 0.25f * env_rand(s)),
                b0[2] + std::sin(ang) * blen};
    add_cylinder(out, b0, b1, 0.024f, 0.008f, 5, kBirchBark);
    const F3 b2{b1[0] + std::cos(ang + 0.55f) * blen * 0.42f, b1[1] + blen * 0.18f,
                b1[2] + std::sin(ang + 0.55f) * blen * 0.42f};
    add_cylinder(out, b1, b2, 0.009f, 0.004f, 4, kBirchBark);
  }

  // 1,420 delicate fine spring silver-birch leaf cards (2.2..4.2 cm) in a lush airy European spring canopy!
  constexpr int kLeafClusters = 1420;
  for (int k = 0; k < kLeafClusters; ++k) {
    const float th = env_rand(s) * 6.2831853f;
    const float u_h = env_rand(s);
    const float rad_env = std::sin(std::clamp(u_h, 0.05f, 0.98f) * 3.1415926f);
    const float rr = crown_rad * (0.20f + 0.92f * std::sqrt(env_rand(s))) * (0.50f + 0.50f * rad_env);
    const float lx = cx + lean_x * 0.7f + std::cos(th) * rr;
    const float ly = floor_y + height_m * (0.32f + 0.74f * u_h);
    const float lz = cz + lean_z * 0.7f + std::sin(th) * rr * 0.78f;
    const float sz = 0.022f + 0.020f * env_rand(s);
    const float yaw = env_rand(s) * 6.2831853f;
    const float pit = (env_rand(s) - 0.35f) * 1.15f;
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pit), sp = std::sin(pit);
    const F3 right{cy * sz * 0.72f, sp * sz * 0.35f, sy * sz * 0.72f};
    const F3 up{-sy * sp * sz * 1.35f, cp * sz * 1.35f, cy * sp * sz * 1.35f};
    const F3 p0{lx - right[0], ly - right[1], lz - right[2]};
    const F3 p1{lx + up[0],    ly + up[1],    lz + up[2]};
    const F3 p2{lx + right[0], ly + right[1], lz + right[2]};
    const F3 p3{lx - up[0],    ly - up[1],    lz - up[2]};
    const float hue_tag = 0.25f + 0.65f * env_rand(s);  // Varies sunlit chartreuse vs deeper birch green
    add_quad(out, p0, p1, p2, p3, kBirchFoliage, hue_tag, 1.0f, 0.94f);
  }
}

/// Adds a natural angled conversing pedestrian figure (turned slightly toward partner, tapered stride, relaxed arms!)
void add_distant_person(std::vector<PtTriangle>& out, float x, float floor_y, float z, float h_m, float jacket_tag, float face_sign) {
  using namespace pt_env_mat;
  // Natural slight stance stride + tapered denim/chino trouser legs
  add_cylinder(out, {x - 0.060f, floor_y, z - 0.025f * face_sign}, {x - 0.052f, floor_y + h_m * 0.47f, z}, 0.042f, 0.058f, 8, kDistantFigureCloth, 0.14f);
  add_cylinder(out, {x + 0.064f, floor_y, z + 0.030f * face_sign}, {x + 0.052f, floor_y + h_m * 0.47f, z}, 0.042f, 0.058f, 8, kDistantFigureCloth, 0.14f);
  // Natural tailored coat/jacket torso slightly angled toward conversation partner
  add_cylinder(out, {x, floor_y + h_m * 0.44f, z}, {x + 0.015f * face_sign, floor_y + h_m * 0.80f, z}, 0.115f, 0.135f, 10, kDistantFigureCloth, jacket_tag);
  add_cylinder(out, {x - 0.125f, floor_y + h_m * 0.77f, z}, {x - 0.115f + 0.045f * face_sign, floor_y + h_m * 0.50f, z + 0.05f}, 0.040f, 0.030f, 7, kDistantFigureCloth, jacket_tag);
  add_cylinder(out, {x + 0.125f, floor_y + h_m * 0.77f, z}, {x + 0.115f + 0.040f * face_sign, floor_y + h_m * 0.50f, z + 0.04f}, 0.040f, 0.030f, 7, kDistantFigureCloth, jacket_tag);
  // Neck, smooth rounded head & dark hair cap tilted gently toward partner
  add_cylinder(out, {x + 0.015f * face_sign, floor_y + h_m * 0.80f, z}, {x + 0.020f * face_sign, floor_y + h_m * 0.87f, z}, 0.046f, 0.042f, 8, kDistantFigureCloth, 0.76f);
  add_cylinder(out, {x + 0.022f * face_sign, floor_y + h_m * 0.86f, z}, {x + 0.026f * face_sign, floor_y + h_m * 0.96f, z}, 0.070f, 0.064f, 10, kDistantFigureCloth, 0.78f);
  add_cylinder(out, {x + 0.020f * face_sign, floor_y + h_m * 0.935f, z - 0.005f}, {x + 0.022f * face_sign, floor_y + h_m * 0.995f, z - 0.008f}, 0.074f, 0.052f, 10, kDistantFigureCloth, 0.09f);
}

/// Builds a 3-story recessed glass window bay with dark mullions & subtle horizontal blinds.
void add_building_window_bay(
    std::vector<PtTriangle>& out,
    float x0,
    float x1,
    float y0,
    float y1,
    float z_wall,
    bool facing_plus_z,
    bool facing_plus_x,
    float x_wall,
    float z0,
    float z1) {
  using namespace pt_env_mat;
  if (facing_plus_z) {
    // Window glass recessed 0.14 m behind facade wall
    add_quad(out, {x0, y0, z_wall - 0.14f}, {x1, y0, z_wall - 0.14f},
             {x1, y1, z_wall - 0.14f}, {x0, y1, z_wall - 0.14f}, kFacadeWindowGlass, 1.0f, 1.0f, 0.85f);
    // Dark anodized frame surround + central mullion
    const float xm = 0.5f * (x0 + x1);
    add_box(out, x0, y0, z_wall - 0.14f, x1, y0 + 0.08f, z_wall + 0.03f, kDarkWindowFrame);
    add_box(out, x0, y1 - 0.08f, z_wall - 0.14f, x1, y1, z_wall + 0.03f, kDarkWindowFrame);
    add_box(out, xm - 0.035f, y0, z_wall - 0.12f, xm + 0.035f, y1, z_wall + 0.01f, kDarkWindowFrame);
  } else if (facing_plus_x) {
    add_quad(out, {x_wall - 0.14f, y0, z1}, {x_wall - 0.14f, y0, z0},
             {x_wall - 0.14f, y1, z0}, {x_wall - 0.14f, y1, z1}, kFacadeWindowGlass, 1.0f, 1.0f, 0.85f);
    const float zm = 0.5f * (z0 + z1);
    add_box(out, x_wall - 0.14f, y0, z0, x_wall + 0.04f, y0 + 0.08f, z1, kDarkWindowFrame);
    add_box(out, x_wall - 0.14f, y1 - 0.08f, z0, x_wall + 0.04f, y1, z1, kDarkWindowFrame);
    add_box(out, x_wall - 0.12f, y0, zm - 0.035f, x_wall + 0.02f, y1, zm + 0.035f, kDarkWindowFrame);
  }
}

/// Environment 1: German Municipal School / Rathaus Concrete Courtyard Plaza (Lukas Weber Reference!).
/// Frustum-calibrated for 3:4 portrait (`fov=32`, `cam_z ~ +1.83`): broad grey concrete steps right behind Lukas's
/// thighs, 3-story sunlit brutalist precast wing ending cleanly on upper-left beside bright pale sky, lower 2-story
/// concrete school wing w/ horizontal ribbon windows on right, spring silver-birches & 2 conversing pedestrians!
void build_courtyard_lukas(float floor_y, std::vector<PtTriangle>& out) {
  using namespace pt_env_mat;

  // 1. Wide interlocking grey concrete courtyard ground plaza
  add_quad(out, {-18.0f, floor_y, 8.0f}, {18.0f, floor_y, 8.0f},
           {18.0f, floor_y, -18.0f}, {-18.0f, floor_y, -18.0f}, kConcretePlaza, 24.0f, 24.0f, 0.94f);

  // 2. Three broad horizontal grey concrete courtyard steps RIGHT behind Lukas's thighs/hips (`z = -1.05..-2.35 m`)
  //    with crisp weathered riser shadow-grooves & chamfered sunlit step nosing lips (Ref 1 foreground!)
  for (int st = 0; st < 3; ++st) {
    const float sy0 = floor_y + static_cast<float>(st) * 0.165f;
    const float sy1 = sy0 + 0.165f;
    const float sz1 = -1.05f - static_cast<float>(st) * 0.42f;
    add_box(out, -6.5f, sy0, -16.5f, 9.5f, sy1, sz1, kConcretePlaza, 0.46f + 0.03f * static_cast<float>(st));
    // Dark recessed shadow crease along bottom riser-tread junction + lighter sunlit top step bevel
    add_box(out, -6.5f, sy0, sz1 - 0.01f, 9.5f, sy0 + 0.018f, sz1 + 0.014f, kConcretePlaza, 0.24f, 0.68f);
    add_box(out, -6.5f, sy1 - 0.018f, sz1 - 0.01f, 9.5f, sy1 + 0.004f, sz1 + 0.016f, kConcretePlaza, 0.62f, 0.94f);
  }
  const float plaza_y = floor_y + 0.495f;
  // Low concrete planter retaining wall & galvanized steel stair handrail w/ vertical stanchion posts
  add_box(out, -4.5f, plaza_y, -7.2f, -1.10f, plaza_y + 0.52f, -6.45f, kConcreteFacade, 0.48f);
  add_box(out,  1.42f, plaza_y, -5.8f,  3.20f, plaza_y + 0.62f, -5.10f, kConcreteFacade, 0.44f);
  add_cylinder(out, {-1.95f, plaza_y + 0.72f, -6.40f}, {-1.50f, plaza_y + 0.72f, -7.20f}, 0.018f, 0.018f, 6, kDarkWindowFrame);
  add_cylinder(out, {-1.95f, plaza_y, -6.40f}, {-1.95f, plaza_y + 0.72f, -6.40f}, 0.016f, 0.016f, 6, kDarkWindowFrame);
  add_cylinder(out, {-1.50f, plaza_y, -7.20f}, {-1.50f, plaza_y + 0.72f, -7.20f}, 0.016f, 0.016f, 6, kDarkWindowFrame);

  // 3. Left 3-Story Sunlit Precast Concrete Wing (`x = -0.82..-6.5 m`, `z = -5.6..-11.2 m`) ending right beside Lukas's head!
  //    Bright pale-limestone sunlit ground & upper stories w/ deep louvered shadow bays & sentinel pilasters (Ref 1 BgMidL!)
  const float lw_x = -0.82f;
  // Ground-floor sunlit concrete facade + recessed shadowed railing bays & protruding sun-hoods
  add_box(out, -6.5f, plaza_y, -11.0f, lw_x - 0.25f, plaza_y + 2.45f, -5.80f, kConcreteFacade, 0.88f);
  for (float cz : {-5.85f, -8.35f, -10.85f}) {
    add_box(out, lw_x - 0.34f, plaza_y, cz - 0.20f, lw_x, plaza_y + 2.50f, cz + 0.20f, kConcreteFacade, 0.92f);
  }
  // Deep shadowed recessed ribbon bays + protruding concrete sun-hoods & louvers (high BgLeft contrast sd~50!)
  for (float wx0 : {-5.55f, -3.75f, -1.95f}) {
    add_box(out, wx0, plaza_y + 0.52f, -5.78f, wx0 + 1.42f, plaza_y + 2.02f, -5.64f, kDarkWindowFrame, 0.16f, 0.72f);
    add_box(out, wx0 - 0.10f, plaza_y + 2.02f, -5.62f, wx0 + 1.52f, plaza_y + 2.26f, -5.38f, kConcreteFacade, 0.94f);
    for (float lv : {0.88f, 1.18f, 1.48f, 1.76f}) {
      add_box(out, wx0 + 0.04f, plaza_y + lv, -5.73f, wx0 + 1.38f, plaza_y + lv + 0.040f, -5.66f, kConcreteFacade, 0.78f);
    }
    add_box(out, wx0 + 0.68f, plaza_y + 0.52f, -5.75f, wx0 + 0.74f, plaza_y + 2.02f, -5.65f, kConcreteFacade, 0.84f);
  }
  // Upper 2 stories sunlit warm pale-limestone precast concrete wall + horizontal slab bands facing camera (`+Z`) & plaza (`+X`)!
  add_box(out, -6.5f, plaza_y + 2.45f, -11.2f, lw_x, plaza_y + 6.95f, -5.60f, kConcreteFacade, 0.88f);
  for (float ly : {2.45f, 4.70f, 6.85f}) {
    add_box(out, -6.6f, plaza_y + ly - 0.12f, -11.3f, lw_x + 0.14f, plaza_y + ly + 0.18f, -5.48f, kConcreteFacade, 0.94f);
  }
  // Upper-floor reflective window bays + iconic pulled-down silver external roller-blind (`Rollladen`) on
  // rightmost upper bay (`bx == 0 && fl == 1`) directly beside Lukas's head (exact Ref Photo 1 landmark!)
  for (int fl = 0; fl < 2; ++fl) {
    const float wy0 = plaza_y + 2.80f + static_cast<float>(fl) * 2.25f;
    const float wy1 = wy0 + 1.55f;
    for (int bx = 0; bx < 3; ++bx) {
      const float wx1 = lw_x - 0.18f - static_cast<float>(bx) * 1.48f;
      const float wx0 = wx1 - 1.24f;
      add_building_window_bay(out, wx0, wx1, wy0, wy1, -5.58f, true, false, 0.0f, 0.0f, 0.0f);
      if (fl == 1 && bx == 0) {
        // Pulled-down bright silver-grey ribbed aluminum Rollladen shutter covering the top-right window bay!
        add_box(out, wx0 + 0.03f, wy0 + 0.08f, -5.66f, wx1 - 0.03f, wy1 - 0.06f, -5.56f, kClinicWhiteCabinet, 0.84f, 0.90f);
        for (int sl = 0; sl < 12; ++sl) {
          const float sy = wy0 + 0.14f + static_cast<float>(sl) * 0.115f;
          add_box(out, wx0 + 0.03f, sy, -5.565f, wx1 - 0.03f, sy + 0.018f, -5.545f, kDarkWindowFrame, 0.25f, 0.75f);
        }
        // Dark anodized bottom rail of pulled-down shutter
        add_box(out, wx0 + 0.02f, wy0 + 0.05f, -5.66f, wx1 - 0.02f, wy0 + 0.11f, -5.53f, kDarkWindowFrame, 0.15f, 0.82f);
      }
    }
  }

  // 4. Rear 2-Story Shaded Cool-Grey Precast Concrete Wing (`z = -11.5 m`, cooler darker shadow matching Ref 1 BgRight!)
  const float rw_z = -11.5f;
  add_box(out, -1.5f, plaza_y, rw_z - 2.5f, 9.5f, plaza_y + 3.05f, rw_z, kConcreteFacade, 0.10f);
  for (float ly : {1.88f, 3.00f}) {
    add_box(out, -1.5f, plaza_y + ly - 0.08f, rw_z - 0.1f, 9.5f, plaza_y + ly + 0.12f, rw_z + 0.14f, kConcreteFacade, 0.15f);
  }
  // Ground-floor dark glass entrance w/ subtle aluminum door mullions & push bars + 2nd-story ribbon windows!
  add_box(out, -0.5f, plaza_y, rw_z - 0.35f, 8.5f, plaza_y + 1.82f, rw_z + 0.02f, kDarkWindowFrame, 0.10f, 0.70f);
  for (float dx : {0.45f, 1.55f, 2.65f, 3.75f}) {
    add_box(out, dx - 0.035f, plaza_y, rw_z - 0.04f, dx + 0.035f, plaza_y + 1.82f, rw_z + 0.05f, kClinicStainless, 0.5f, 0.85f);
  }
  add_box(out, 0.55f, plaza_y + 0.88f, rw_z + 0.03f, 2.55f, plaza_y + 0.93f, rw_z + 0.08f, kClinicStainless, 0.5f, 0.90f);
  for (int bx = 0; bx < 5; ++bx) {
    const float wx0 = -0.35f + static_cast<float>(bx) * 1.72f;
    add_building_window_bay(out, wx0, wx0 + 1.52f, plaza_y + 2.05f, plaza_y + 2.88f, rw_z + 0.02f, true, false, 0.0f, 0.0f, 0.0f);
  }

  // 5. Spring Silver-Birch Trees framed cleanly behind Lukas (pushed back so delicate leaves melt into f/2.0 Bokeh!)
  add_birch_tree(out, -1.68f, plaza_y, -5.15f, 5.10f, 1.62f, 0x104A51u);
  add_birch_tree(out, -2.05f, plaza_y + 1.55f, -4.15f, 3.25f, 1.48f, 0x104A73u);  // Lush sunlit upper-left birch foliage canopy!
  add_birch_tree(out, -1.85f, plaza_y + 2.15f, -4.45f, 2.70f, 1.35f, 0x104ABBu);  // Overhanging spring canopy framing upper-left corner (Ref 1!)
  add_birch_tree(out,  1.04f, plaza_y, -8.75f, 5.45f, 1.65f, 0x104A97u);
  add_birch_tree(out,  1.98f, plaza_y + 1.72f, -4.35f, 3.20f, 1.46f, 0x104AE3u);  // Lush sunlit upper-right spring foliage frame!
  add_birch_tree(out,  1.78f, plaza_y + 2.20f, -4.55f, 2.70f, 1.38f, 0x104AF1u);  // Overhanging spring canopy framing upper-right (Ref 1!)

  // 5B. Dark anodized steel plaza stair-gate grille & vertical stanchion balusters (iconic dark depth framing in Ref 1!)
  add_box(out, -0.95f, plaza_y, -6.52f, 1.42f, plaza_y + 0.045f, -6.46f, kDarkWindowFrame);  // Top rail
  add_box(out, -0.95f, plaza_y + 0.86f, -6.52f, 1.42f, plaza_y + 0.91f, -6.46f, kDarkWindowFrame);  // Upper rail
  for (float bx = -0.88f; bx <= 1.36f; bx += 0.145f) {
    add_box(out, bx - 0.014f, plaza_y, -6.51f, bx + 0.014f, plaza_y + 0.91f, -6.47f, kDarkWindowFrame);
  }

  // 6. Two soft-focus conversing pedestrians + right foreground concrete planter block (pushed slightly back into creamy bokeh!)
  add_box(out,  1.52f, plaza_y, -5.65f,  2.65f, plaza_y + 0.64f, -4.45f, kConcreteFacade, 0.48f);
  add_distant_person(out, 1.48f, plaza_y, -10.85f, 1.72f, 0.48f,  1.0f);
  add_distant_person(out, 1.96f, plaza_y, -11.05f, 1.62f, 0.18f, -1.0f);
}

/// Environment 2: Bright Overcast European Hospital / School Infirmary Clinic (Hannah Moeller References!).
/// Frustum-calibrated for 3:4 portrait (`fov=32`, `cam_z ~ +1.70`): twin giant white-framed left daylight windows,
/// wall dispenser, lower-left stainless rolling trolley w/ stacked grey bins, rear glass apothecary medicine cabinet,
/// right green chalkboard + rolling shelf, and acoustic drop-ceiling tiles -- ALL cleanly visible in the 3:4 frame!
void build_clinic_hannah(float floor_y, std::vector<PtTriangle>& out) {
  using namespace pt_env_mat;

  // Phase H20 Restored Ref 2/3 Left-Window Distance (`xL = -0.96 m`) & Forward Corneal-Catchlight Window Span!
  // Keeps twin tall hospital windows visible in Ref 2/3 left 20% AND extends front glass to `z = +1.85 m`
  // so Hannah's 10 o'clock corneal reflection ray (`z_hit ~ +1.0 m, y_hit ~ +2.45 m`) hits bright overcast glass!
  const float xL = -0.96f;
  const float xR =  1.88f;
  const float zB = -3.60f;
  const float zF =  3.40f;
  const float yC = floor_y + 2.74f;

  // 1. Speckled clinic linoleum floor & matte acoustic drop-ceiling with recessed LED fixture
  add_quad(out, {xL, floor_y, zF}, {xR, floor_y, zF}, {xR, floor_y, zB}, {xL, floor_y, zB},
           kClinicFloorLinoleum, 10.0f, 10.0f, 0.94f);
  add_quad(out, {xL, yC, zB}, {xR, yC, zB}, {xR, yC, zF}, {xL, yC, zF},
           kClinicWallPlaster, 6.0f, 6.0f, 0.64f);
  add_quad(out, {0.15f, yC - 0.015f, -2.10f}, {0.82f, yC - 0.015f, -2.10f},
           {0.82f, yC - 0.015f, -0.60f}, {0.15f, yC - 0.015f, -0.60f}, kClinicCeilingLight, 1.0f, 1.0f, 1.0f);
  // Recessed brushed-aluminum louvered fluorescent fixture surround & baffle blades (iconic Ref 2 & Ref 3 ceiling!)
  add_box(out, 0.12f, yC - 0.045f, -2.13f, 0.16f, yC, -0.57f, kClinicStainless, 0.65f, 0.88f);
  add_box(out, 0.81f, yC - 0.045f, -2.13f, 0.85f, yC, -0.57f, kClinicStainless, 0.65f, 0.88f);
  for (int lv = 0; lv < 7; ++lv) {
    const float lz = -2.08f + static_cast<float>(lv) * 0.245f;
    add_box(out, 0.15f, yC - 0.040f, lz, 0.82f, yC - 0.012f, lz + 0.014f, kClinicStainless, 0.60f, 0.84f);
  }
  // Recessed clinic rear-center fill fixture + subtle rear-upper-left rim strip for clean crown & shoulder separation
  add_quad(out, {-0.10f, yC - 0.015f, -0.80f}, {0.85f, yC - 0.015f, -0.80f},
           {0.85f, yC - 0.015f, 0.10f}, {-0.10f, yC - 0.015f, 0.10f}, kClinicCeilingLight, 1.0f, 1.0f, 1.0f);
  add_quad(out, {-0.66f, yC - 0.015f, -1.52f}, {0.26f, yC - 0.015f, -1.52f},
           {0.26f, yC - 0.015f, -0.78f}, {-0.66f, yC - 0.015f, -0.78f}, kClinicCeilingLight, 1.0f, 1.0f, 1.0f);

  // 2. Warm cream clinic back wall (`z = zB`), right wall (`x = xR`), and behind-camera bounce wall (`z = zF`)
  // Physically realistic dark corridor behind camera (`ao = 0.22`) & warm right bounce fill (`ao = 0.44`) preserve
  // sculptural 2.8:1 cool-key / warm-fill modeling across clavicles, facial planes & 90y skin relief!
  add_quad(out, {xL, floor_y, zB}, {xR, floor_y, zB}, {xR, yC, zB}, {xL, yC, zB},
           kClinicWallPlaster, 4.0f, 3.0f, 0.96f);
  add_quad(out, {xR, floor_y, zB}, {xR, floor_y, zF}, {xR, yC, zF}, {xR, yC, zB},
           kClinicWallPlaster, 4.0f, 3.0f, 0.44f);
  add_quad(out, {xR, floor_y, zF}, {xL, floor_y, zF}, {xL, yC, zF}, {xR, yC, zF},
           kClinicWallPlaster, 4.0f, 3.0f, 0.22f);
  // Controlled clinic exam desk bounce card ahead-below (`ao = 0.64` gently opens submental shadow while preserving
  // crisp cheekbone, clavicle, platysmal & 90y skin relief!)
  add_quad(out, {-0.75f, floor_y + 0.78f, 0.65f}, {0.65f, floor_y + 0.78f, 0.65f},
           {0.65f, floor_y + 0.78f, 1.65f}, {-0.75f, floor_y + 0.78f, 1.65f},
           kClinicWhiteCabinet, 1.0f, 1.0f, 0.64f);
  add_box(out, xL, floor_y, zB, xR, floor_y + 0.12f, zB + 0.03f, kClinicWoodTrim);

  // 3. LEFT WALL (`x = xL = -0.96 m`): Twin Tall Multi-Pane Putty-Framed Hospital Daylight Windows + Backlit Shadow Piers!
  add_box(out, xL - 0.12f, floor_y, zB, xL, floor_y + 0.86f, zF, kClinicWallPlaster, 0.5f, 0.66f);
  add_box(out, xL - 0.12f, floor_y + 2.56f, zB, xL, yC, zF, kClinicWallPlaster, 0.5f, 0.66f);
  add_box(out, xL - 0.12f, floor_y, -1.70f, xL + 0.08f, yC, -1.34f, kClinicWallPlaster, 0.5f, 0.64f);
  add_box(out, xL - 0.12f, floor_y,  1.85f, xL + 0.08f, yC, zF, kClinicWallPlaster, 0.5f, 0.64f);

  const float win_y0 = floor_y + 1.02f;
  const float win_y1 = floor_y + 2.52f;
  const std::array<std::array<float, 2>, 2> win_z = {{{-3.40f, -1.70f}, {-1.34f, 1.85f}}};
  for (const auto& wz : win_z) {
    add_quad(out, {xL - 0.06f, win_y0, wz[0]}, {xL - 0.06f, win_y0, wz[1]},
             {xL - 0.06f, win_y1, wz[1]}, {xL - 0.06f, win_y1, wz[0]}, kClinicWindowLight, 1.0f, 1.0f, 1.0f);
    // Warm putty-grey clinic window sill, frame, center mullion & horizontal transoms (authentic Ref 2/3 left tones!)
    add_box(out, xL - 0.08f, win_y0 - 0.04f, wz[0] - 0.04f, xL + 0.10f, win_y0 + 0.04f, wz[1] + 0.04f, kClinicWhiteCabinet, 0.80f);
    add_box(out, xL - 0.07f, win_y1 - 0.04f, wz[0] - 0.04f, xL + 0.04f, win_y1 + 0.04f, wz[1] + 0.04f, kClinicWhiteCabinet, 0.80f);
    const float zm = 0.5f * (wz[0] + wz[1]);
    // Phase H14 Slim satin-white photographic clinic window mullions (0.012m -> soft airy corneal catchlight, zero black bar!)
    add_box(out, xL - 0.06f, win_y0, zm - 0.012f, xL + 0.024f, win_y1, zm + 0.012f, kClinicWhiteCabinet, 0.88f);
    // Place horizontal transoms cleanly below & above eye horizon (`0.30` / `0.80`) so no dark bar slices the corneal catchlight!
    for (float fy : {0.30f, 0.80f}) {
      const float ty = win_y0 + (win_y1 - win_y0) * fy;
      add_box(out, xL - 0.06f, ty - 0.011f, wz[0], xL + 0.024f, ty + 0.011f, wz[1], kClinicWhiteCabinet, 0.88f);
    }
    // Crisp German tilt-turn white window latch handle on center mullion!
    add_box(out, xL + 0.02f, win_y0 + 0.46f, zm - 0.014f, xL + 0.058f, win_y0 + 0.58f, zm + 0.014f, kClinicWhiteCabinet, 0.85f);
  }
  // White ribbed clinic wall radiator panel directly under the left hospital windows (iconic Ref 2/3 lower-left detail!)
  for (int rib = 0; rib < 14; ++rib) {
    const float rz = -2.15f + static_cast<float>(rib) * 0.11f;
    add_box(out, xL + 0.02f, floor_y + 0.14f, rz, xL + 0.14f, floor_y + 0.72f, rz + 0.055f, kClinicWhiteCabinet, 0.84f);
  }
  // White wall-mounted clinic hand-sanitizer dispenser + vertical painted conduit pipe on window pier + lower cabinet w/ gooseneck lamp!
  add_cylinder(out, {xL + 0.028f, floor_y, -1.42f}, {xL + 0.028f, yC, -1.42f}, 0.014f, 0.014f, 8, kClinicWallPlaster, 0.72f);
  add_box(out, xL + 0.02f, floor_y + 1.38f, zB + 0.03f, xL + 0.24f, floor_y + 1.62f, zB + 0.18f, kClinicWhiteCabinet, 0.90f);
  // Warm espresso-brown lower-left clinic cabinet under daylight windows (authentic Ref 2/3 BgBotL shadow mass!)
  add_box(out, xL + 0.02f, floor_y + 0.02f, -2.95f, xL + 0.44f, floor_y + 0.96f, -2.10f, kClinicWoodTrim, 0.22f);
  // Gooseneck clinical exam lamp rising behind the lower-left rolling trolley (distinctive silhouette in Ref Photo 2!)
  add_cylinder(out, {xL + 0.16f, floor_y + 0.96f, -2.65f}, {xL + 0.24f, floor_y + 1.24f, -2.42f}, 0.010f, 0.010f, 6, kClinicStainless);
  add_cylinder(out, {xL + 0.24f, floor_y + 1.24f, -2.42f}, {xL + 0.42f, floor_y + 1.18f, -2.26f}, 0.010f, 0.032f, 8, kClinicWhiteCabinet);

  // 4. White Glass-Front Apothecary Medicine Cabinet directly behind Hannah's center-right (`x = -0.26..+0.80, z = -3.56..-3.12`)
  //    giving clean visual room for the iconic Ref 2 dark-green clinic chalkboard along the upper-right frame!
  const float cab_z0 = zB + 0.02f;
  const float cab_z1 = zB + 0.44f;
  add_box(out, -0.26f, floor_y, cab_z0, 0.80f, floor_y + 0.92f, cab_z1, kClinicWhiteCabinet, 0.92f);
  add_box(out, -0.28f, floor_y + 0.91f, cab_z0, 0.82f, floor_y + 0.96f, cab_z1 + 0.03f, kClinicWoodTrim, 0.65f);
  add_box(out, -0.26f, floor_y + 0.96f, cab_z0, -0.20f, floor_y + 2.02f, cab_z1, kClinicWhiteCabinet);
  add_box(out,  0.74f, floor_y + 0.96f, cab_z0,  0.80f, floor_y + 2.02f, cab_z1, kClinicWhiteCabinet);
  add_box(out,  0.24f, floor_y + 0.96f, cab_z0,  0.30f, floor_y + 2.02f, cab_z1, kClinicWhiteCabinet);
  add_box(out, -0.26f, floor_y + 1.96f, cab_z0,  0.80f, floor_y + 2.04f, cab_z1 + 0.02f, kClinicWhiteCabinet);
  // Crisp stainless vertical door handles & white glass-door horizontal mid-muntin rails (Ref 2 & Ref 3!)
  add_box(out, -0.20f, floor_y + 1.46f, cab_z1 - 0.025f, 0.74f, floor_y + 1.49f, cab_z1 + 0.008f, kClinicWhiteCabinet, 0.92f);
  add_cylinder(out, {0.20f, floor_y + 1.28f, cab_z1 + 0.025f}, {0.20f, floor_y + 1.48f, cab_z1 + 0.025f}, 0.008f, 0.008f, 6, kClinicStainless);
  add_cylinder(out, {0.34f, floor_y + 1.28f, cab_z1 + 0.025f}, {0.34f, floor_y + 1.48f, cab_z1 + 0.025f}, 0.008f, 0.008f, 6, kClinicStainless);
  add_cylinder(out, {0.20f, floor_y + 0.62f, cab_z1 + 0.025f}, {0.20f, floor_y + 0.78f, cab_z1 + 0.025f}, 0.008f, 0.008f, 6, kClinicStainless);
  add_cylinder(out, {0.34f, floor_y + 0.62f, cab_z1 + 0.025f}, {0.34f, floor_y + 0.78f, cab_z1 + 0.025f}, 0.008f, 0.008f, 6, kClinicStainless);
  // Subtle muted cream/putty medical supply boxes sitting on top of the apothecary cabinet (Ref 2 & Ref 3!)
  add_box(out, -0.18f, floor_y + 2.04f, cab_z0 + 0.08f, 0.14f, floor_y + 2.18f, cab_z1 - 0.06f, kClinicWhiteCabinet, 0.86f);
  add_box(out,  0.34f, floor_y + 2.04f, cab_z0 + 0.08f, 0.70f, floor_y + 2.16f, cab_z1 - 0.08f, kClinicWhiteCabinet, 0.78f);
  add_quad(out, {-0.20f, floor_y + 0.96f, cab_z0 + 0.03f}, {0.74f, floor_y + 0.96f, cab_z0 + 0.03f},
           {0.74f, floor_y + 1.96f, cab_z0 + 0.03f}, {-0.20f, floor_y + 1.96f, cab_z0 + 0.03f},
           kClinicWhiteCabinet, 0.94f, 0.94f, 0.94f);

  uint32_t s = 0xC1141C07u;
  for (int sh = 0; sh < 4; ++sh) {
    const float sy = floor_y + 1.00f + static_cast<float>(sh) * 0.25f;
    add_box(out, -0.20f, sy - 0.02f, cab_z0 + 0.04f, 0.74f, sy, cab_z1 - 0.03f, kClinicWhiteCabinet);
    for (int bi = 0; bi < 9; ++bi) {
      const float bx = -0.15f + static_cast<float>(bi) * 0.098f + (env_rand(s) - 0.5f) * 0.015f;
      if (std::fabs(bx - 0.27f) < 0.048f) continue;
      const float bw = 0.036f + 0.028f * env_rand(s);
      const float bh = 0.072f + 0.098f * env_rand(s);
      const float bz = cab_z0 + 0.14f + 0.14f * env_rand(s);
      const float col_tag = env_rand(s);
      if ((bi + sh) % 3 != 0) {
        // Cylindrical glass apothecary medicine vial + tapered neck + white/dark cap!
        const float rad = bw * 0.48f;
        const float cx_b = bx + rad;
        add_cylinder(out, {cx_b, sy, bz}, {cx_b, sy + bh * 0.78f, bz}, rad, rad, 8, kClinicMedBottle, col_tag);
        add_cylinder(out, {cx_b, sy + bh * 0.78f, bz}, {cx_b, sy + bh * 0.90f, bz}, rad * 0.92f, rad * 0.48f, 8, kClinicMedBottle, col_tag);
        add_cylinder(out, {cx_b, sy + bh * 0.90f, bz}, {cx_b, sy + bh, bz}, rad * 0.52f, rad * 0.52f, 8,
                     (col_tag < 0.45f) ? kDarkWindowFrame : kClinicWhiteCabinet, 0.90f);
      } else {
        // Sterile rectangular bandage/medicine supply carton
        add_box(out, bx, sy, bz - bw * 0.45f, bx + bw * 1.15f, sy + bh * 0.85f, bz + bw * 0.45f, kClinicMedBottle, col_tag);
      }
    }
  }
  // White notice paper pinned beside green chalkboard, clinic wall baseboard trim & subtle cabinet glass glare!
  add_box(out, 1.12f, floor_y + 1.56f, zB + 0.072f, 1.34f, floor_y + 1.84f, zB + 0.076f, kClinicWhiteCabinet, 0.94f);
  add_box(out, 1.40f, floor_y + 1.62f, zB + 0.072f, 1.64f, floor_y + 1.88f, zB + 0.076f, kClinicWhiteCabinet, 0.90f);
  add_box(out, xL, floor_y, zB + 0.01f, xR, floor_y + 0.11f, zB + 0.032f, kClinicWoodTrim);
  add_box(out, xR - 0.032f, floor_y, zB, xR, floor_y + 0.11f, zF, kClinicWoodTrim);

  // 5. Phase H25 Brushed Stainless Rolling Medical Trolley w/ Euro-Crates shifted cleanly into Ref 2/3 lower-left frame!
  const float tx0 = -0.90f, tx1 = -0.36f, tz0 = -1.58f, tz1 = -0.80f;
  for (float ty : {0.22f, 0.56f, 0.92f}) {
    add_box(out, tx0, floor_y + ty, tz0, tx1, floor_y + ty + 0.03f, tz1, kClinicStainless);
  }
  for (float lx : {tx0 + 0.02f, tx1 - 0.02f}) {
    for (float lz : {tz0 + 0.02f, tz1 - 0.02f}) {
      add_cylinder(out, {lx, floor_y + 0.07f, lz}, {lx, floor_y + 1.03f, lz}, 0.014f, 0.014f, 6, kClinicStainless);
      // Rubber swivel caster wheel at base of each trolley leg
      add_cylinder(out, {lx - 0.016f, floor_y + 0.036f, lz}, {lx + 0.016f, floor_y + 0.036f, lz}, 0.036f, 0.036f, 8, kDarkWindowFrame);
    }
  }
  // Horizontal stainless push bar connecting front legs above top tray
  add_cylinder(out, {tx0 + 0.02f, floor_y + 1.03f, tz1 - 0.02f}, {tx1 - 0.02f, floor_y + 1.03f, tz1 - 0.02f}, 0.013f, 0.013f, 6, kClinicStainless);
  add_box(out, tx0 + 0.06f, floor_y + 0.95f, tz0 + 0.08f, tx0 + 0.34f, floor_y + 1.07f, tz1 - 0.10f, kClinicWhiteCabinet, 0.90f);
  add_box(out, tx0 + 0.38f, floor_y + 0.95f, tz0 + 0.12f, tx1 - 0.06f, floor_y + 1.05f, tz1 - 0.14f, kClinicMedBottle, 0.25f);
  // Stacked perforated grey plastic Euro-crates on lower & middle trolley shelves w/ recessed handle slots (Ref 2!)
  add_box(out, tx0 + 0.08f, floor_y + 0.59f, tz0 + 0.08f, tx1 - 0.10f, floor_y + 0.80f, tz1 - 0.10f, kClinicWhiteCabinet, 0.74f);
  add_box(out, tx0 + 0.16f, floor_y + 0.72f, tz1 - 0.105f, tx1 - 0.18f, floor_y + 0.76f, tz1 - 0.092f, kDarkWindowFrame, 0.25f);
  add_box(out, tx0 + 0.08f, floor_y + 0.25f, tz0 + 0.08f, tx1 - 0.10f, floor_y + 0.48f, tz1 - 0.10f, kClinicWhiteCabinet, 0.68f);
  add_box(out, tx0 + 0.16f, floor_y + 0.40f, tz1 - 0.105f, tx1 - 0.18f, floor_y + 0.44f, tz1 - 0.092f, kDarkWindowFrame, 0.25f);

  // 6. Right-Side Green Clinic Chalkboard (clearly framed on Ref 2 upper-right!), Rear Rolling Cart & Birch Shelf!
  add_box(out, 0.86f, floor_y + 1.24f, zB + 0.02f, 1.80f, floor_y + 2.06f, zB + 0.07f, kClinicChalkboard);
  add_box(out, 0.84f, floor_y + 1.21f, zB + 0.02f, 1.82f, floor_y + 1.25f, zB + 0.09f, kClinicWoodTrim);
  // Secondary slim stainless rolling cart standing under the right green chalkboard (exact Ref Photo 2 right background!)
  for (float cy_s : {0.34f, 0.84f}) {
    add_box(out, 1.04f, floor_y + cy_s, zB + 0.16f, 1.66f, floor_y + cy_s + 0.026f, zB + 0.56f, kClinicStainless);
  }
  for (float lx_s : {1.06f, 1.64f}) {
    for (float lz_s : {zB + 0.18f, zB + 0.54f}) {
      add_cylinder(out, {lx_s, floor_y + 0.05f, lz_s}, {lx_s, floor_y + 0.90f, lz_s}, 0.011f, 0.011f, 6, kClinicStainless);
    }
  }
  add_box(out, 1.12f, floor_y + 0.866f, zB + 0.22f, 1.42f, floor_y + 0.98f, zB + 0.46f, kClinicWhiteCabinet, 0.90f);
  // Navy-blue vinyl padded medical examination table peeking on far right edge (iconic Ref Photo 2 right-edge detail!)
  add_box(out, 0.96f, floor_y + 0.68f, -2.55f, 1.84f, floor_y + 0.74f, -1.05f, kClinicStainless, 0.55f);
  add_box(out, 0.94f, floor_y + 0.74f, -2.58f, 1.86f, floor_y + 0.83f, -1.02f, kDarkWindowFrame, 0.20f);
  add_box(out, 0.98f, floor_y + 0.83f, -2.52f, 1.82f, floor_y + 0.855f, -1.10f, kClinicWhiteCabinet, 0.92f);  // White paper couch roll!
  add_box(out, 1.00f, floor_y, -2.50f, 1.05f, floor_y + 0.68f, -2.45f, kClinicStainless);
  add_box(out, 1.00f, floor_y, -1.10f, 1.05f, floor_y + 0.68f, -1.05f, kClinicStainless);
  // Warm birch-wood clinic wall shelf unit along right wall (`x = +1.42..+1.86`, visible on right edge of Ref Photo 3!)
  for (float sy : {1.12f, 1.48f, 1.84f}) {
    add_box(out, 1.44f, floor_y + sy, -2.65f, 1.86f, floor_y + sy + 0.032f, -1.45f, kClinicWoodTrim, 0.58f);
    add_box(out, 1.48f, floor_y + sy + 0.032f, -2.42f, 1.80f, floor_y + sy + 0.22f, -1.96f, kClinicWhiteCabinet, 0.86f);
    add_box(out, 1.50f, floor_y + sy + 0.032f, -1.86f, 1.82f, floor_y + sy + 0.19f, -1.52f, kClinicMedBottle, 0.35f);
  }
  add_box(out, 1.44f, floor_y + 0.78f, -2.65f, 1.48f, floor_y + 1.92f, -2.60f, kClinicWoodTrim, 0.52f);
  add_box(out, 1.44f, floor_y + 0.78f, -1.50f, 1.48f, floor_y + 1.92f, -1.45f, kClinicWoodTrim, 0.52f);
  // Bright sunlit cream-white clinic wall/cabinet & clean towel dispenser panel behind Hannah's left hip (Ref 2 BgBotR!)
  add_box(out, 1.06f, floor_y + 0.30f, -2.86f, 1.84f, floor_y + 1.44f, -2.68f, kClinicWallPlaster, 0.96f);
  add_box(out, 1.12f, floor_y + 0.54f, -2.68f, 1.72f, floor_y + 0.86f, -2.64f, kClinicWhiteCabinet, 0.96f);
  add_box(out, 1.08f, floor_y + 1.42f, -2.88f, 1.84f, floor_y + 1.48f, -2.66f, kClinicWhiteCabinet, 0.82f);
}

// ============================================================================================================
// 3. `SkateparkKira` -- Sunlit German Concrete Skatepark, Steel Coping, Terracotta-Roof Village & Green Hills!
//    Matches `#29 Kira Neumann` main concept (`kira_neumann_light_denim_halter...png`) in soft optical Bokeh!
// ============================================================================================================
void build_skatepark_kira(float floor_y, std::vector<PtTriangle>& out) {
  using namespace pt_env_mat;
  // Phase K12/K26 Authentic Poured Weathered Concrete Skatepark Plaza, Bank Ledge, Chamfered Steps & Summer Trees!
  // Uses dedicated `kSkateparkConcrete` for smooth large poured slabs + expansion seams (ZERO courtyard brick pavers!)
  add_quad(out, {-16.0f, floor_y, -18.0f}, {16.0f, floor_y, -18.0f},
           {16.0f, floor_y, 8.0f}, {-16.0f, floor_y, 8.0f}, kSkateparkConcrete, 1.0f, 1.0f, 0.94f);

  // Iconic concrete skatepark ledge behind Kira (`y = 0..0.88 m`) with cylindrical galvanized steel coping pipe!
  add_box(out, -9.0f, floor_y, -2.40f, 0.42f, floor_y + 0.88f, -0.58f, kSkateparkConcrete, 0.5f, 0.88f);
  // Left low bank / skatepark quarter-kicker (`x = -4.6..-0.82`, `z = -2.30..-0.64`) adding authentic layered concrete mass!
  add_quad(out, {-4.60f, floor_y, -0.64f}, {-0.82f, floor_y, -0.64f},
           {-0.82f, floor_y + 0.46f, -0.64f}, {-4.60f, floor_y + 0.46f, -0.64f}, kSkateparkConcrete, 1.0f, 1.0f, 0.84f);
  add_quad(out, {-4.60f, floor_y + 0.46f, -0.64f}, {-0.82f, floor_y + 0.46f, -0.64f},
           {-0.82f, floor_y + 0.82f, -1.05f}, {-4.60f, floor_y + 0.82f, -1.05f}, kSkateparkConcrete, 0.7f, 0.7f, 0.90f);
  // Cylindrical weathered galvanized steel coping pipe seated along main concrete ledge lip (`z = -0.58`, `y = +0.875`)
  add_cylinder(out, {-8.8f, floor_y + 0.878f, -0.575f}, {0.41f, floor_y + 0.878f, -0.575f},
               0.022f, 0.022f, 10, kClinicStainless, 0.42f);
  // Subtle concrete frame expansion seam grooves on rear concrete face (`z = -0.576`)
  for (float sx_seam : {-2.4f, -1.2f, 0.0f}) {
    add_box(out, sx_seam - 0.012f, floor_y + 0.02f, -0.582f, sx_seam + 0.012f, floor_y + 0.855f, -0.570f,
            kSkateparkConcrete, 0.28f, 0.48f);
  }

  // Phase K26 Sculpted Concrete Skatepark Bank, Cheek Wall & Weathered Steps on viewer-right (`x = +0.42..+3.8`)
  // Starts cleanly clear of Kira's left hip/leg (`+0.24 m`) inside the 3:4 portrait frame, with NO cyan metal stripe!
  add_quad(out, {0.42f, floor_y, -0.58f}, {0.42f, floor_y, 0.88f},
           {0.42f, floor_y + 0.22f, 0.88f}, {0.42f, floor_y + 0.89f, -0.58f}, kSkateparkConcrete, 1.0f, 1.0f, 0.78f);
  add_quad(out, {0.42f, floor_y, 0.88f}, {0.52f, floor_y, 0.88f},
           {0.52f, floor_y + 0.22f, 0.88f}, {0.42f, floor_y + 0.22f, 0.88f}, kSkateparkConcrete, 0.4f, 0.4f, 0.82f);
  // Chamfered weathered concrete cheek top + slim brushed-steel coping pipe tucked along upper edge (`r = 1.9 cm`)
  add_quad(out, {0.452f, floor_y + 0.24f, 0.88f}, {0.452f, floor_y + 0.90f, -0.58f},
           {0.535f, floor_y + 0.90f, -0.58f}, {0.535f, floor_y + 0.24f, 0.88f}, kSkateparkConcrete, 0.6f, 0.6f, 0.88f);
  add_cylinder(out, {0.428f, floor_y + 0.235f, 0.86f}, {0.428f, floor_y + 0.895f, -0.57f},
               0.019f, 0.019f, 10, kClinicStainless, 0.44f);
  // Subtle vertical concrete formwork expansion seams down the sloped cheek wall
  for (int cs = 0; cs < 3; ++cs) {
    const float cf = (static_cast<float>(cs) + 0.5f) / 3.0f;
    const float cz = 0.88f + (-0.58f - 0.88f) * cf;
    const float cy = floor_y + (0.22f + 0.68f * cf);
    add_quad(out, {0.417f, floor_y + 0.04f, cz - 0.012f}, {0.417f, floor_y + 0.04f, cz + 0.012f},
             {0.417f, cy - 0.012f, cz + 0.012f}, {0.417f, cy - 0.012f, cz - 0.012f},
             kSkateparkConcrete, 0.25f, 0.25f, 0.46f);
  }
  // Four authentic weathered concrete skatepark steps with crisp chamfered nosing & delicate summer grass tufts!
  for (int st = 0; st < 4; ++st) {
    const float sy0 = floor_y + static_cast<float>(st) * 0.22f;
    const float sz0 = -0.52f + static_cast<float>(3 - st) * 0.35f;
    add_box(out, 0.48f, floor_y, sz0 - 0.35f, 3.8f, sy0 + 0.22f, sz0, kSkateparkConcrete, 0.5f, 0.86f);
    // Dark recessed riser base shadow crease + lighter sunlit concrete tread nose bevel
    add_box(out, 0.48f, sy0, sz0 - 0.01f, 3.8f, sy0 + 0.022f, sz0 + 0.010f, kSkateparkConcrete, 0.5f, 0.44f);
    add_box(out, 0.49f, sy0 + 0.206f, sz0 - 0.01f, 3.8f, sy0 + 0.222f, sz0 + 0.014f, kSkateparkConcrete, 0.5f, 0.95f);
    // Delicate feathery summer grass wedges emerging organically from stair corner concrete joint
    for (int gi = 0; gi < 7; ++gi) {
      const float gx = 0.455f + static_cast<float>(gi % 3) * 0.018f + static_cast<float>(gi / 3) * 0.006f;
      const float gz = sz0 + 0.008f + static_cast<float>(gi % 2) * 0.013f;
      const float fan = (static_cast<float>(gi) - 3.0f) * 0.011f;
      const float gh = 0.026f + 0.016f * static_cast<float>(gi % 3);
      add_tri(out, {gx - 0.0022f, sy0, gz}, {gx + 0.0022f, sy0, gz},
              {gx + fan, sy0 + gh, gz + 0.018f}, kBirchFoliage,
              {0.30f, 0.0f}, {0.30f, 0.0f}, {0.68f, 1.0f}, 0.76f);
    }
  }

  // Lower distant concrete quarter-pipe bank (`+0.88 m`) framing sunlit Bavarian village & trees behind Kira
  add_box(out, -14.0f, floor_y, -7.8f, 14.0f, floor_y + 0.88f, -5.6f, kSkateparkConcrete, 0.5f, 0.92f);

  // Phase K18/K26 Distant Sunlit Bavarian Valley Village (`z = -35..-40 m`, authentic townhouses w/ gable pediments,
  // overhanging terracotta eaves, shuttered recessed windows, solar arrays & interleaved summer garden trees!)
  const float hx_pos[6] = {-11.2f, -6.2f, -1.8f, 2.8f, 7.2f, 11.8f};
  for (int hi = 0; hi < 6; ++hi) {
    const float hx = hx_pos[hi];
    const float hz = -35.8f - static_cast<float>(hi % 2) * 3.8f;
    const float hw = 1.48f;
    const float hy0 = floor_y + 0.10f;
    const float hh = 2.18f + static_cast<float>(hi % 3) * 0.28f;
    // Warm cream-ivory Bavarian stucco townhouse body + subtle darker stone plinth
    add_box(out, hx - hw, hy0, hz - 2.8f, hx + hw, hy0 + hh, hz, kClinicWallPlaster, 0.92f);
    add_box(out, hx - hw - 0.02f, hy0, hz - 2.82f, hx + hw + 0.02f, hy0 + 0.34f, hz + 0.015f, kSkateparkConcrete, 0.4f, 0.72f);
    // Triangular stucco gable pediments closing the pitched roof ends cleanly
    add_tri(out, {hx - hw, hy0 + hh, hz + 0.04f}, {hx + hw, hy0 + hh, hz + 0.04f},
            {hx, hy0 + hh + 1.30f, hz + 0.04f}, kClinicWallPlaster, {0.90f, 0.90f}, {0.90f, 0.90f}, {0.90f, 0.12f}, 0.90f);
    // Steep warm terracotta pitched roof with overhanging dark eaves
    add_quad(out, {hx - hw - 0.24f, hy0 + hh - 0.04f, hz + 0.20f}, {hx + hw + 0.24f, hy0 + hh - 0.04f, hz + 0.20f},
             {hx + hw + 0.24f, hy0 + hh + 1.32f, hz - 1.38f}, {hx - hw - 0.24f, hy0 + hh + 1.32f, hz - 1.38f},
             kTerracottaRoof, 3.0f, 2.0f, 0.94f);
    add_box(out, hx - hw - 0.24f, hy0 + hh - 0.08f, hz + 0.16f, hx + hw + 0.24f, hy0 + hh - 0.01f, hz + 0.24f,
            kDarkWindowFrame, 0.20f, 0.74f);
    // Rooftop photovoltaic solar panel arrays on select Bavarian roofs (Main Concept!)
    if (hi == 1 || hi == 2 || hi == 4) {
      add_quad(out, {hx - hw * 0.64f, hy0 + hh + 0.22f, hz + 0.04f},
               {hx + hw * 0.64f, hy0 + hh + 0.22f, hz + 0.04f},
               {hx + hw * 0.64f, hy0 + hh + 1.06f, hz - 0.98f},
               {hx - hw * 0.64f, hy0 + hh + 1.06f, hz - 0.98f},
               kFacadeWindowGlass, 4.0f, 2.0f, 0.88f);
    }
    // Recessed dark-framed windows with pale mullions & flanking rustic dark shutters (breaks flat white wall!)
    for (float wx : {-0.72f, 0.0f, 0.72f}) {
      add_quad(out, {hx + wx - 0.24f, hy0 + 1.12f, hz + 0.022f}, {hx + wx + 0.24f, hy0 + 1.12f, hz + 0.022f},
               {hx + wx + 0.24f, hy0 + 1.84f, hz + 0.022f}, {hx + wx - 0.24f, hy0 + 1.84f, hz + 0.022f},
               kDarkWindowFrame, 1.0f, 1.0f, 0.78f);
      add_quad(out, {hx + wx - 0.19f, hy0 + 1.17f, hz + 0.036f}, {hx + wx + 0.19f, hy0 + 1.17f, hz + 0.036f},
               {hx + wx + 0.19f, hy0 + 1.79f, hz + 0.036f}, {hx + wx - 0.19f, hy0 + 1.79f, hz + 0.036f},
               kFacadeWindowGlass, 1.0f, 1.0f, 0.76f);
      for (float sh : {-0.34f, 0.34f}) {
        add_quad(out, {hx + wx + sh - 0.10f, hy0 + 1.17f, hz + 0.032f}, {hx + wx + sh + 0.10f, hy0 + 1.17f, hz + 0.032f},
                 {hx + wx + sh + 0.10f, hy0 + 1.79f, hz + 0.032f}, {hx + wx + sh - 0.10f, hy0 + 1.79f, hz + 0.032f},
                 kTerracottaRoof, 0.5f, 0.8f, 0.68f);
      }
    }
    // Low garden hedge strip anchoring each Bavarian house into the valley floor
    add_box(out, hx - hw - 0.55f, hy0, hz + 0.02f, hx + hw + 0.55f, hy0 + 0.52f, hz + 0.55f,
            kBirchFoliage, 0.42f, 0.76f);
  }

  // Phase K14/K26 Photorealistic Organic Multi-Branch Bavarian Summer Deciduous Trees (lush sunlit 10-lobe foliage crowns
  // with slender diamond leaf blades -- melts into creamy photographic Bokeh behind Kira!)
  auto add_summer_tree = [&](float tx, float tz, float th, float trad, uint32_t tseed) {
    uint32_t ts = tseed;
    add_cylinder(out, {tx, floor_y, tz}, {tx, floor_y + th * 0.60f, tz}, 0.145f, 0.065f, 7, kClinicWoodTrim, 0.32f);
    struct Lobe { float cx, cy, cz, rx, ry; };
    std::array<Lobe, 10> lobes{};
    for (int li = 0; li < 10; ++li) {
      const float la = static_cast<float>(li) * 2.39996f + env_rand(ts) * 0.55f;
      const float uh = 0.38f + 0.54f * (static_cast<float>(li) / 9.0f);
      const float env = std::sin(std::clamp((uh - 0.28f) / 0.72f, 0.08f, 0.96f) * 3.14159f);
      const float lr = trad * (0.26f + 0.46f * env) * (0.76f + 0.38f * env_rand(ts));
      lobes[static_cast<size_t>(li)] = {
          tx + std::cos(la) * lr, floor_y + th * uh, tz + std::sin(la) * lr * 0.68f,
          trad * (0.34f + 0.16f * env), th * (0.14f + 0.07f * env)};
      if (li < 7) {
        const float by0 = floor_y + th * (0.30f + 0.055f * static_cast<float>(li));
        add_cylinder(out, {tx, by0, tz},
                     {lobes[static_cast<size_t>(li)].cx, lobes[static_cast<size_t>(li)].cy, lobes[static_cast<size_t>(li)].cz},
                     0.052f, 0.020f, 5, kClinicWoodTrim, 0.30f);
      }
    }
    constexpr int kLeaves = 4000;
    for (int ci = 0; ci < kLeaves; ++ci) {
      const auto& lb = lobes[static_cast<size_t>(ci % 10)];
      const float a1 = env_rand(ts) * 6.2831853f;
      const float a2 = (env_rand(ts) - 0.5f) * 3.1415926f;
      const float r_shell = std::pow(env_rand(ts), 0.46f);
      const float lx = lb.cx + std::cos(a1) * std::cos(a2) * lb.rx * r_shell;
      const float ly = lb.cy + std::sin(a2) * lb.ry * r_shell;
      const float lz = lb.cz + std::sin(a1) * std::cos(a2) * lb.rx * 0.72f * r_shell;
      const float w_lf = 0.044f + 0.038f * env_rand(ts);
      const float l_lf = w_lf * (1.55f + 0.55f * env_rand(ts));
      const float yaw = env_rand(ts) * 6.2831853f;
      const float pch = (env_rand(ts) - 0.5f) * 2.2f;
      const float cy = std::cos(yaw), sy = std::sin(yaw);
      const float cp = std::cos(pch), sp = std::sin(pch);
      const F3 ax_u{cy * w_lf, sp * 0.4f * w_lf, sy * w_lf};
      const F3 ax_v{-sy * cp * l_lf, sp * l_lf, cy * cp * l_lf};
      const float sun_h = std::clamp((ly - floor_y) / std::max(1.0f, th), 0.0f, 1.0f);
      // Sun-facing upper-left leaves glow golden spring chartreuse; shaded inner foliage stays rich deep green!
      const float sun_left = std::clamp(0.55f - 0.35f * ((lx - tx) / std::max(0.5f, trad)) + 0.35f * sun_h, 0.18f, 0.98f);
      add_quad(out,
               {lx - ax_v[0], ly - ax_v[1], lz - ax_v[2]},
               {lx + ax_u[0], ly + ax_u[1], lz + ax_u[2]},
               {lx + ax_v[0], ly + ax_v[1], lz + ax_v[2]},
               {lx - ax_u[0], ly - ax_u[1], lz - ax_u[2]},
               kBirchFoliage, 0.14f + 0.76f * sun_left, 1.0f, 0.75f + 0.19f * sun_h);
    }
  };
  // Framing summer trees pushed back cleanly into lush soft Bokeh behind Kira (`z = -18..-24 m`)
  add_summer_tree(-7.4f, -18.5f, 6.6f, 2.8f, 0x714Au);
  add_summer_tree(-4.6f, -23.5f, 5.6f, 2.5f, 0x715Bu);
  add_summer_tree( 5.4f, -22.5f, 6.0f, 2.5f, 0x716Cu);
  add_summer_tree( 8.6f, -18.5f, 6.4f, 2.7f, 0x717Du);
  // Organic Bavarian village garden trees interleaved between the terracotta-roofed townhouses
  add_summer_tree(-3.8f, -30.8f, 4.8f, 2.1f, 0x718Eu);
  add_summer_tree( 0.6f, -32.2f, 4.6f, 2.0f, 0x719Fu);
  add_summer_tree( 4.9f, -30.5f, 5.0f, 2.1f, 0x71A0u);
  add_summer_tree(-8.7f, -32.5f, 4.9f, 2.2f, 0x71B1u);
  add_summer_tree( 9.6f, -32.0f, 5.1f, 2.2f, 0x71C2u);

  // Phase K26 Lush Rolling Forested Bavarian Hills & Sunlit Meadow Ridge behind village (`z = -45..-52 m`):
  // Slopes gracefully upward to the right (`+3.4 m` left -> `+15.5 m` right) matching 2K Main Concept!
  // Uses brighter sunlit chartreuse canopy tags (`ao = 0.68..0.86`) so it renders rich summer woodland instead of a flat dark wall!
  {
    constexpr int kRidgeCols = 12;
    auto ridge_y = [&](float x) -> float {
      const float rf = std::clamp((x + 32.0f) / 64.0f, 0.0f, 1.0f);
      return floor_y + 3.0f + 12.8f * std::pow(rf, 1.15f) +
             1.15f * std::sin(x * 0.14f + 0.4f) + 0.55f * std::sin(x * 0.34f - 0.8f);
    };
    for (int ci = 0; ci < kRidgeCols; ++ci) {
      const float x0 = -32.0f + 64.0f * static_cast<float>(ci) / static_cast<float>(kRidgeCols);
      const float x1 = -32.0f + 64.0f * static_cast<float>(ci + 1) / static_cast<float>(kRidgeCols);
      const float y0 = ridge_y(x0);
      const float y1 = ridge_y(x1);
      // Dark shaded lower forest slope beneath sunlit ridge crest (distant woodland band `ao < 0.72`)
      add_quad(out, {x0, floor_y - 0.6f, -50.5f}, {x1, floor_y - 0.6f, -50.5f},
               {x1, y1 - 0.4f, -48.5f}, {x0, y0 - 0.4f, -48.5f},
               kBirchFoliage, 0.24f, 1.0f, 0.64f);
      add_quad(out, {x0, y0 - 0.5f, -48.5f}, {x1, y1 - 0.5f, -48.5f},
               {x1, y1 + 0.35f, -47.5f}, {x0, y0 + 0.35f, -47.5f},
               kBirchFoliage, 0.48f, 1.0f, 0.68f);
    }
    // Layered sunlit Bavarian treetop canopy billows along the undulating ridge silhouette
    uint32_t rs = 0x91827u;
    for (int ri = 0; ri < 34; ++ri) {
      const float rx = -18.0f + static_cast<float>(ri) * 1.12f;
      const float ry_top = ridge_y(rx) + (env_rand(rs) - 0.35f) * 0.75f;
      const float rz = -47.2f + (env_rand(rs) - 0.5f) * 1.5f;
      for (int li = 0; li < 80; ++li) {
        const float a1 = env_rand(rs) * 6.2831853f;
        const float rr = 0.24f + 1.32f * std::sqrt(env_rand(rs));
        const float lx = rx + std::cos(a1) * rr * 1.18f;
        const float ly = ry_top - 0.50f + std::sin(a1) * rr * 0.68f;
        const float lz = rz + (env_rand(rs) - 0.5f) * 0.9f;
        const float w_d = 0.11f + 0.08f * env_rand(rs);
        const float h_d = w_d * (1.45f + 0.55f * env_rand(rs));
        const float crest_sun = std::clamp(0.20f + 0.70f * ((ly - (ry_top - 0.8f)) / 1.3f), 0.12f, 0.88f);
        add_quad(out, {lx, ly - h_d, lz}, {lx + w_d, ly, lz},
                 {lx, ly + h_d, lz}, {lx - w_d, ly, lz},
                 kBirchFoliage, crest_sun, 1.0f, 0.64f + 0.06f * crest_sun);
      }
    }
  }

  // Phase K26 Sculpted Orthonormal 7-Ply Honey-Maple Skateboard Resting on Its Rear Wheels + Tail Tip!
  // Exact physical 2-point concrete contact: tail tip at `y = floor_y + 0.007 m`, lower truck wheels seated at
  // `y = floor_y + 0.001 m`, angled diagonally up-left in front of Kira's right Vans sneaker (ZERO shoe clipping!).
  {
    const float bx0 = -0.115f;
    // Exact rear-truck ground contact math: y_axle = by0 + tu*dir_l.y - axle_drop*dir_n.y;
    // with tu = 0.175, dir_l.y = 0.462, dir_n.y = 0.820, axle_drop = 0.052, r_wheel = 0.028:
    const float by0 = floor_y - 0.0108f;
    const float bz0 = 0.212f;
    // Orthonormal deck frame computed explicitly from desired diagonal tilt + camera-facing maple bank:
    F3 dir_l = {-0.884f, 0.462f, 0.071f};
    F3 dir_n = {0.395f, 0.820f, -0.414f};
    F3 dir_w = {
        dir_n[1] * dir_l[2] - dir_n[2] * dir_l[1],
        dir_n[2] * dir_l[0] - dir_n[0] * dir_l[2],
        dir_n[0] * dir_l[1] - dir_n[1] * dir_l[0],
    };
    auto deck_pt = [&](float u, float v, float h) -> F3 {
      const float kick = (u < 0.14f) ? (0.022f * std::pow((0.14f - u) / 0.14f, 2.2f))
                                     : ((u > 0.62f) ? (0.028f * std::pow((u - 0.62f) / 0.12f, 2.2f)) : 0.0f);
      return {bx0 + dir_l[0] * u + dir_w[0] * v + dir_n[0] * (h + kick),
              by0 + dir_l[1] * u + dir_w[1] * v + dir_n[1] * (h + kick),
              bz0 + dir_l[2] * u + dir_w[2] * v + dir_n[2] * (h + kick)};
    };
    const float L = 0.74f, W = 0.106f, T = 0.014f;
    // 16-slice smooth rounded popsicle deck outline (continuous concave kicktail + laminated maple ply rim!)
    constexpr int kDS = 16;
    auto half_w = [&](float u) -> float {
      const float d_end = std::min(u, L - u);
      if (d_end >= W) return W;
      const float e = (W - d_end) / W;
      return W * std::sqrt(std::max(0.018f, 1.0f - e * e));
    };
    for (int si = 0; si < kDS; ++si) {
      const float u0 = L * static_cast<float>(si) / static_cast<float>(kDS);
      const float u1 = L * static_cast<float>(si + 1) / static_cast<float>(kDS);
      const float w0 = half_w(u0), w1 = half_w(u1);
      // Warm honey-maple laminated underside (camera-facing!), dark griptape top, & maple ply sidewall rim
      add_quad(out, deck_pt(u0, -w0, 0.0f), deck_pt(u1, -w1, 0.0f), deck_pt(u1, w1, 0.0f), deck_pt(u0, w0, 0.0f),
               kClinicWoodTrim, 0.92f, 1.0f, 0.96f);
      add_quad(out, deck_pt(u0, w0, T), deck_pt(u1, w1, T), deck_pt(u1, -w1, T), deck_pt(u0, -w0, T),
               kDarkWindowFrame, 0.84f, 1.0f, 0.88f);
      add_quad(out, deck_pt(u0, -w0, 0.0f), deck_pt(u0, -w0, T), deck_pt(u1, -w1, T), deck_pt(u1, -w1, 0.0f),
               kClinicWoodTrim, 0.80f, 1.0f, 0.86f);
      add_quad(out, deck_pt(u0, w0, 0.0f), deck_pt(u1, w1, 0.0f), deck_pt(u1, w1, T), deck_pt(u0, w0, T),
               kClinicWoodTrim, 0.80f, 1.0f, 0.86f);
    }
    // Rounded nose & tail end caps (closes popsicle tips cleanly against crisp silhouette!)
    add_tri(out, deck_pt(0.0f, -half_w(0.0f), 0.0f), deck_pt(0.0f, 0.0f, 0.0f), deck_pt(0.0f, half_w(0.0f), 0.0f),
            kClinicWoodTrim, {0.0f, 0.0f}, {0.5f, 0.0f}, {1.0f, 0.0f}, 0.86f);
    add_tri(out, deck_pt(L, half_w(L), 0.0f), deck_pt(L, 0.0f, 0.0f), deck_pt(L, -half_w(L), 0.0f),
            kClinicWoodTrim, {1.0f, 0.0f}, {0.5f, 0.0f}, {0.0f, 0.0f}, 0.86f);
    // Twin sculpted brushed-aluminum cast hanger trucks + dark kingpin/bushings + 4 creamy 54mm urethane wheels w/ hubs!
    for (float tu : {0.175f, 0.560f}) {
      const F3 base_p = deck_pt(tu, 0.0f, -0.003f);
      const F3 ax_c = deck_pt(tu, 0.0f, -0.054f);
      const F3 mid_b = deck_pt(tu, 0.0f, -0.022f);
      const F3 ax_l = deck_pt(tu, -W * 0.96f, -0.052f);
      const F3 ax_r = deck_pt(tu, W * 0.96f, -0.052f);
      // Cast aluminum baseplate + tapered hanger body + brushed steel axle + kingpin/urethane bushing core!
      add_cylinder(out, base_p, mid_b, 0.026f, 0.019f, 10, kClinicStainless, 0.96f);
      add_cylinder(out, mid_b, ax_c, 0.018f, 0.014f, 10, kClinicStainless, 0.96f);
      // Central kingpin & dark polyurethane pivot bushing dropping along deck normal between baseplate & hanger!
      add_cylinder(out, deck_pt(tu, 0.0f, -0.005f), deck_pt(tu, 0.0f, -0.046f),
                   0.0088f, 0.0088f, 8, kDarkWindowFrame, 0.88f);
      add_cylinder(out, deck_pt(tu, 0.0f, -0.012f), deck_pt(tu, 0.0f, -0.024f),
                   0.0115f, 0.0115f, 8, kDarkWindowFrame, 0.82f);
      add_cylinder(out, ax_l, ax_r, 0.0085f, 0.0085f, 8, kClinicStainless, 0.96f);
      // 4 creamy 54 mm urethane wheels with beveled shoulders + recessed metallic bearing hub cores!
      const float r_w = 0.0285f;
      for (float ws : {-1.0f, 1.0f}) {
        const F3 w_in = deck_pt(tu, ws * W * 0.64f, -0.052f);
        const F3 w_mid = deck_pt(tu, ws * W * 0.84f, -0.052f);
        const F3 w_out = deck_pt(tu, ws * W * 1.04f, -0.052f);
        add_cylinder(out, w_in, w_mid, r_w * 0.86f, r_w, 14, kClinicWhiteCabinet, 0.90f);
        add_cylinder(out, w_mid, w_out, r_w, r_w * 0.86f, 14, kClinicWhiteCabinet, 0.92f);
        // Recessed metallic bearing shield & axle nut
        add_cylinder(out, w_in, w_out, 0.0085f, 0.0085f, 8, kClinicStainless, 0.96f);
        add_cylinder(out, w_out, deck_pt(tu, ws * W * 1.08f, -0.052f), 0.0056f, 0.0048f, 6, kDarkWindowFrame, 0.80f);
      }
    }
  }
}

}  // namespace

void append_pt_environment_triangles(
    PtEnvPreset preset,
    float floor_y_m,
    std::vector<PtTriangle>& out_tris) {
  if (preset == PtEnvPreset::CourtyardLukas) {
    build_courtyard_lukas(floor_y_m, out_tris);
  } else if (preset == PtEnvPreset::ClinicHannah) {
    build_clinic_hannah(floor_y_m, out_tris);
  } else if (preset == PtEnvPreset::SkateparkKira) {
    build_skatepark_kira(floor_y_m, out_tris);
  } else if (preset == PtEnvPreset::ApartmentHannah) {
    append_apartment_exterior_backdrop(-3.45f, floor_y_m, -1.45f, out_tris);
  }
}

namespace pt_detail {

namespace {
inline float env_hash31(const V3& p) noexcept {
  const float h = std::sin(p.x * 127.1f + p.y * 311.7f + p.z * 74.7f) * 43758.5453f;
  return h - std::floor(h);
}
inline float env_vnoise3(const V3& p) noexcept {
  const V3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
  V3 f{p.x - i.x, p.y - i.y, p.z - i.z};
  f = {f.x * f.x * (3.0f - 2.0f * f.x), f.y * f.y * (3.0f - 2.0f * f.y), f.z * f.z * (3.0f - 2.0f * f.z)};
  auto h = [&](float dx, float dy, float dz) { return env_hash31({i.x + dx, i.y + dy, i.z + dz}); };
  const float n00 = h(0, 0, 0) * (1.0f - f.x) + h(1, 0, 0) * f.x;
  const float n10 = h(0, 1, 0) * (1.0f - f.x) + h(1, 1, 0) * f.x;
  const float n01 = h(0, 0, 1) * (1.0f - f.x) + h(1, 0, 1) * f.x;
  const float n11 = h(0, 1, 1) * (1.0f - f.x) + h(1, 1, 1) * f.x;
  return (n00 * (1.0f - f.y) + n10 * f.y) * (1.0f - f.z) + (n01 * (1.0f - f.y) + n11 * f.y) * f.z;
}
inline float env_fbm3(const V3& p) noexcept {
  return 0.56f * env_vnoise3(p) + 0.28f * env_vnoise3(p * 2.03f + V3{3.1f, 5.7f, 1.9f}) +
         0.16f * env_vnoise3(p * 4.11f + V3{7.3f, 2.4f, 6.1f});
}
}  // namespace

SurfaceProps eval_pt_env_material(const HitInfo& hit) noexcept {
  using namespace pt_env_mat;
  SurfaceProps sp{};
  sp.bump_n = hit.n_shade;
  const uint8_t m = hit.mat_id;
  const float n1 = env_vnoise3(hit.pos * 3.5f);
  const float n2 = env_fbm3(hit.pos * 18.0f);

  switch (m) {
    case kSkateparkConcrete: {
      // Phase K12/K16 Photorealistic Weathered German Skatepark Concrete: coarse 3D aggregate micro-bump,
      // mottled warm-beige/olive-grey weathering patina, vertical rainwater streaks & ground-contact grime!
      const float sx = hit.pos.x * 0.56f;
      const float sz = hit.pos.z * 0.56f;
      const float fx = sx - std::floor(sx);
      const float fz = sz - std::floor(sz);
      const float seam_x = 1.0f - smoothstep01(0.004f, 0.015f, std::min(fx, 1.0f - fx));
      const float seam_z = 1.0f - smoothstep01(0.004f, 0.015f, std::min(fz, 1.0f - fz));
      const float seam = std::max(seam_x, seam_z) * (std::fabs(hit.n_shade.y) > 0.5f ? 1.0f : 0.45f);
      const float stain = env_fbm3(hit.pos * 1.35f);
      const float patch = env_fbm3(hit.pos * 0.45f + V3{4.2f, 1.1f, 7.3f});
      const float streak = env_vnoise3({hit.pos.x * 5.8f, hit.pos.y * 0.55f, hit.pos.z * 5.8f});
      const float agg = env_vnoise3(hit.pos * 78.0f) - 0.5f;
      const float agg2 = env_vnoise3(hit.pos * 190.0f) - 0.5f;
      // Vertical concrete wall weathering: darker rainwater-grime band near floor base + subtle top coping wax scuffs!
      const bool is_wall = (std::fabs(hit.n_shade.y) < 0.45f);
      const float base_grime = is_wall ? (1.0f - smoothstep01(0.0f, 0.34f, std::max(0.0f, hit.pos.y + 0.02f))) : 0.0f;
      const float rain_drip = is_wall ? smoothstep01(0.45f, 0.88f, env_vnoise3({hit.pos.x * 11.5f, hit.pos.y * 0.8f, hit.pos.z * 11.5f})) : 0.0f;
      // Phase K21 Authentic poured-concrete formwork tie-rod dimples (`0.85 m` spacing on vertical skatepark walls!)
      const float tie_u = std::fmod(std::fabs(hit.pos.x + hit.pos.z) * 1.18f, 1.0f) - 0.5f;
      const float tie_v = std::fmod(std::fabs(hit.pos.y) * 1.55f, 1.0f) - 0.5f;
      const float tie_hole = is_wall ? (1.0f - smoothstep01(0.016f, 0.032f, std::hypot(tie_u, tie_v))) : 0.0f;
      // Phase K24 Deeper Warm Weathered Bavarian Skatepark Concrete Patina (top coping wax scuffs + rain streaks!)
      const float top_wax = is_wall ? (1.0f - smoothstep01(0.0f, 0.14f, std::fabs(hit.pos.y - 0.90f))) : 0.0f;
      const V3 base_c = lerp3({0.23f, 0.215f, 0.185f}, {0.45f, 0.415f, 0.355f}, stain * 0.52f + patch * 0.28f + n2 * 0.20f);
      sp.albedo = base_c * (1.0f - 0.50f * seam - 0.42f * tie_hole - 0.22f * top_wax) * (0.82f + 0.28f * streak) *
                  (1.0f - 0.28f * base_grime - 0.22f * rain_drip) * (1.0f + 0.18f * agg + 0.11f * agg2) * hit.ao;
      // True 3D poured-concrete aggregate & formwork micro-bump (kills smooth synthetic Blender-wall look!)
      const Onb ob_c = Onb::from_normal(hit.n_shade);
      const float bx_c = (env_vnoise3(hit.pos * 78.0f + ob_c.t * 0.22f) - env_vnoise3(hit.pos * 78.0f - ob_c.t * 0.22f)) * 0.18f +
                         (env_vnoise3(hit.pos * 22.0f + ob_c.t * 0.30f) - env_vnoise3(hit.pos * 22.0f - ob_c.t * 0.30f)) * 0.14f;
      const float by_c = (env_vnoise3(hit.pos * 78.0f + ob_c.b * 0.22f) - env_vnoise3(hit.pos * 78.0f - ob_c.b * 0.22f)) * 0.18f +
                         (env_vnoise3(hit.pos * 22.0f + ob_c.b * 0.30f) - env_vnoise3(hit.pos * 22.0f - ob_c.b * 0.30f)) * 0.14f;
      sp.bump_n = norm3(hit.n_shade + ob_c.t * bx_c + ob_c.b * by_c);
      sp.roughness = 0.88f;
      sp.spec_weight = 0.10f;
      break;
    }
    case kConcretePlaza: {
      // Authentic German running-bond rectangular courtyard pavers (`2:1` aspect w/ half-stone row stagger & mortar!)
      const float tz = hit.pos.z * 6.4f;
      const float bz = std::floor(tz);
      const float row_shift = (std::fmod(std::fabs(bz), 2.0f) >= 1.0f) ? 0.5f : 0.0f;
      const float tx = hit.pos.x * 3.2f + row_shift;
      const float bx = std::floor(tx);
      const float fx = tx - bx;
      const float fz = tz - bz;
      const float tile_h = env_hash31({bx, 0.0f, bz});
      const float grain_f = env_vnoise3(hit.pos * 76.0f) - 0.5f;
      const float joint_x = 1.0f - smoothstep01(0.018f, 0.052f, std::min(fx, 1.0f - fx));
      const float joint_z = 1.0f - smoothstep01(0.032f, 0.085f, std::min(fz, 1.0f - fz));
      const float joint = std::max(joint_x, joint_z);
      const V3 base = lerp3({0.28f, 0.28f, 0.27f}, {0.44f, 0.42f, 0.39f}, tile_h * 0.48f + n1 * 0.32f + n2 * 0.20f);
      sp.albedo = base * (1.0f - 0.40f * joint) * (1.0f + 0.08f * grain_f) * hit.ao;
      sp.roughness = 0.84f;
      sp.spec_weight = 0.14f;
      break;
    }
    case kConcreteFacade: {
      const float panel = 1.0f - smoothstep01(0.015f, 0.05f, std::fabs(std::sin(hit.pos.y * 1.15f))) * 0.45f;
      // Subtle vertical precast concrete slab panel joints + gentle rainwater weathering streaks
      const float v_seam = 1.0f - smoothstep01(0.012f, 0.036f, std::fabs(std::sin(hit.pos.x * 1.35f + hit.pos.z * 1.15f))) * 0.34f;
      const float rain_strk = clamp01((env_vnoise3({hit.pos.x * 6.5f, hit.pos.y * 0.45f, hit.pos.z * 6.5f}) - 0.42f) * 1.5f);
      // Wide dynamic shade range (energy-conserved <= 0.94): shaded rear courtyard wing (`u_uv ~ 0.10`) stays cool
      // deep shadow concrete (`~0.14`), while sunlit left precast facade (`u_uv ~ 0.88`) reaches bright pale limestone!
      const V3 base = lerp3({0.11f, 0.115f, 0.12f}, {0.96f, 0.92f, 0.80f}, clamp01(hit.u_uv * 0.86f + n1 * 0.18f));
      sp.albedo = clamp_v3(base * (0.78f + 0.22f * panel) * v_seam * (0.88f + 0.20f * (n2 - 0.5f)) *
                           (1.0f - 0.12f * rain_strk) * hit.ao, 0.02f, 0.94f);
      sp.roughness = 0.86f;
      sp.spec_weight = 0.12f;
      break;
    }
    case kDarkWindowFrame:
      sp.albedo = {0.036f, 0.042f, 0.050f};
      sp.roughness = 0.38f;
      sp.spec_weight = 0.55f;
      break;
    case kFacadeWindowGlass: {
      if (hit.u_uv > 1.5f) {
        // Deep-recessed German residential casement window: per-window varied draped sheer curtains,
        // warm-dark room interior depth, subtle double-pane thermal pillow bow & crisp sky reflection.
        const float ws = hit.u_uv - std::floor(hit.u_uv);
        const float h_coord = (std::fabs(hit.n_shade.x) > std::fabs(hit.n_shade.z)) ? hit.pos.z : hit.pos.x;
        const float pan_u = std::fabs(std::fmod(std::fabs(h_coord) * 1.12f + ws * 3.7f, 1.0f) - 0.5f) * 2.0f;
        const float curt_edge = 0.58f + 0.28f * ws;
        const float curt_fold = 0.5f + 0.5f * std::sin(h_coord * 46.0f + ws * 12.0f);
        const float curt_mask = smoothstep01(curt_edge - 0.16f, curt_edge + 0.12f, pan_u) * (0.68f + 0.32f * curt_fold);
        const float upper_sky = smoothstep01(0.25f, 2.25f, hit.pos.y);
        const V3 room_dark = lerp3({0.018f, 0.022f, 0.028f}, {0.052f, 0.048f, 0.042f}, ws * 0.65f + upper_sky * 0.35f);
        const V3 sheer_curt = lerp3({0.46f, 0.44f, 0.40f}, {0.62f, 0.60f, 0.55f}, curt_fold * 0.6f + n1 * 0.4f);
        sp.albedo = lerp3(room_dark, sheer_curt, curt_mask * (0.35f + 0.45f * (1.0f - ws * 0.5f)));
        const Onb ob_g = Onb::from_normal(hit.n_shade);
        const float bow_u = std::sin(h_coord * 3.6f + ws * 6.28f) * 0.010f;
        const float bow_v = std::sin(hit.pos.y * 2.8f + ws * 4.1f) * 0.010f;
        sp.bump_n = norm3(hit.n_shade + ob_g.t * bow_u + ob_g.b * bow_v);
        sp.roughness = 0.042f;
        sp.ior = 1.52f;
        sp.spec_weight = 0.96f;
        sp.clearcoat_weight = 0.92f;
        sp.clearcoat_rough = 0.024f;
      } else {
        const float blind = smoothstep01(0.25f, 0.85f, std::sin(hit.pos.y * 92.0f) * 0.5f + 0.5f);
        sp.albedo = lerp3({0.022f, 0.032f, 0.048f}, {0.30f, 0.32f, 0.36f}, blind * 0.52f);
        sp.roughness = 0.08f;
        sp.ior = 1.52f;
        sp.spec_weight = 0.92f;
      }
      break;
    }
    case kBirchBark: {
      const float lent = smoothstep01(0.66f, 0.85f, env_vnoise3({hit.pos.x * 5.0f, hit.pos.y * 38.0f, hit.pos.z * 5.0f}));
      const float peel = env_vnoise3({hit.pos.x * 8.0f, hit.pos.y * 22.0f, hit.pos.z * 8.0f}) - 0.5f;
      sp.albedo = lerp3({0.80f, 0.78f, 0.73f}, {0.10f, 0.09f, 0.08f}, lent * 0.85f) * (0.94f + 0.12f * peel) * hit.ao;
      const Onb ob_b = Onb::from_normal(hit.n_shade);
      sp.bump_n = norm3(hit.n_shade + ob_b.b * (lent * 0.09f + peel * 0.04f));
      sp.roughness = 0.78f;
      sp.spec_weight = 0.15f;
      break;
    }
    case kBirchFoliage: {
      const float h = clamp01(hit.u_uv);
      sp.cls = BsdfClass::ClothCharlie;
      if (hit.ao < 0.72f) {
        // Rich Bavarian woodland & shaded courtyard lawn (`ao < 0.72`, natural olive/pine away from neon green).
        const float canopy = env_fbm3(hit.pos * 0.42f);
        sp.albedo = lerp3({0.036f, 0.078f, 0.026f}, {0.145f, 0.235f, 0.056f}, clamp01(canopy * 0.62f + h * 0.38f)) *
                    (0.86f + 0.24f * n2);
        sp.roughness = 0.86f;
        sp.spec_weight = 0.10f;
        sp.sheen_weight = 0.18f;
        sp.sheen_tint = {0.16f, 0.24f, 0.08f};
      } else {
        // Sunlit summer deciduous foliage crowns & concrete-crack grass tufts (`ao >= 0.72`).
        sp.albedo = lerp3({0.095f, 0.230f, 0.046f}, {0.35f, 0.50f, 0.115f}, h) * (0.88f + 0.24f * n2);
        sp.roughness = 0.48f;
        sp.spec_weight = 0.32f;
        sp.sheen_weight = 0.54f;
        sp.sheen_tint = {0.58f, 0.72f, 0.18f};
      }
      break;
    }
    case kDistantFigureCloth: {
      const float t = clamp01(hit.u_uv);
      if (t > 0.65f)      sp.albedo = {0.58f, 0.42f, 0.34f};  // Warm sunlit skin
      else if (t > 0.38f) sp.albedo = {0.28f, 0.19f, 0.12f};  // Warm tan-brown outdoor coat (Ref 1 male pedestrian!)
      else                sp.albedo = lerp3({0.05f, 0.07f, 0.11f}, {0.15f, 0.17f, 0.21f}, t * 2.4f);
      sp.roughness = 0.82f;
      break;
    }
    case kClinicWallPlaster: {
      // Phase H14 Warm European Antique Cream-Ochre Clinic Plaster (`B/R ~ 0.76` supplies rich warm bounce fill
      // opposite the cool 6100K north hospital daylight windows for natural warm/cool portrait modeling!)
      const float dado_w = 1.0f - smoothstep01(0.28f, 0.34f, hit.pos.y);
      const float corner_fall = 0.91f + 0.09f * smoothstep01(0.10f, 1.40f, hit.pos.y);
      V3 wall = lerp3({0.85f, 0.77f, 0.62f}, {0.90f, 0.82f, 0.67f}, n1) * (hit.ao * corner_fall);
      wall = wall * lerp3({1.0f, 1.0f, 1.0f}, {0.94f, 0.89f, 0.82f}, dado_w);
      if (hit.n_shade.y < -0.75f) {
        const float cx = std::fabs(std::sin(hit.pos.x * 5.2f));
        const float cz = std::fabs(std::sin(hit.pos.z * 5.2f));
        const float grid = 1.0f - smoothstep01(0.02f, 0.06f, std::min(cx, cz));
        wall = wall * (1.0f - 0.18f * grid);
      }
      sp.albedo = clamp_v3(wall, 0.02f, 0.94f);
      sp.roughness = 0.82f;
      sp.spec_weight = 0.14f;
      // Phase H4 Brushed matte European clinic lime-plaster micro-relief (removes synthetic flat polygon wall!)
      const float pw_u = env_vnoise3(hit.pos * 42.0f) - 0.5f;
      const float pw_v = env_vnoise3(hit.pos * 42.0f + V3{3.1f, 7.4f, 1.9f}) - 0.5f;
      const Onb ob_w = Onb::from_normal(hit.n_shade);
      sp.bump_n = norm3(hit.n_shade + ob_w.t * (pw_u * 0.045f) + ob_w.b * (pw_v * 0.045f));
      break;
    }
    case kClinicFloorLinoleum: {
      const float speck = env_vnoise3(hit.pos * 48.0f);
      // Soft diagonal daylight sunbeam bars cast from tall left clinic windows across speckled clinic linoleum (Ref 2!)
      const float beam_u = hit.pos.z + hit.pos.x * 0.42f;
      const float win_patch = smoothstep01(-0.15f, 0.35f, std::sin(beam_u * 2.55f)) *
                              smoothstep01(-0.20f, 0.95f, hit.pos.x) * (1.0f - smoothstep01(0.4f, 1.8f, hit.pos.z));
      const V3 base_fl = lerp3({0.36f, 0.35f, 0.33f}, {0.50f, 0.48f, 0.45f}, speck * 0.6f + n1 * 0.4f);
      sp.albedo = base_fl * (1.0f + 0.56f * win_patch) * hit.ao;
      sp.roughness = 0.28f;
      sp.spec_weight = 0.42f;
      break;
    }
    case kClinicWhiteCabinet: {
      // Differentiate matte grey Euro-crates (`u_uv < 0.76`), warm putty window frames (`0.76..0.83`),
      // and satin white clinical apothecary enamel (`>= 0.84`) so BgLeft matches real Ref 2/3 tonal depth!
      if (hit.u_uv > 0.05f && hit.u_uv < 0.76f) {
        sp.albedo = {0.34f, 0.35f, 0.34f};
        sp.roughness = 0.56f;
        sp.spec_weight = 0.24f;
      } else if (hit.u_uv >= 0.76f && hit.u_uv <= 0.83f) {
        sp.albedo = {0.54f, 0.53f, 0.50f};
        sp.roughness = 0.40f;
        sp.spec_weight = 0.32f;
      } else {
        sp.albedo = {0.95f, 0.94f, 0.90f};
        sp.roughness = 0.28f;
        sp.spec_weight = 0.42f;
      }
      break;
    }
    case kClinicWindowLight: {
      // Photographic cool 6100K northern overcast clinic window with directional upper-front softbox key gradient:
      // sculpts clavicles, facial planes, hair sheen & 90y relief against warm cream-plaster room fill!
      const float sky_grad = smoothstep01(-0.10f, 1.55f, hit.pos.y);
      const float cloud_n = env_fbm3({0.0f, hit.pos.y * 1.45f + 2.1f, hit.pos.z * 1.25f - 0.8f});
      const float tree_n = env_fbm3({0.0f, hit.pos.y * 2.8f, hit.pos.z * 2.4f});
      const float out_leaf = smoothstep01(0.30f, 0.68f, tree_n) * (1.0f - smoothstep01(0.55f, 1.35f, hit.pos.y));
      const float ext_bldg = (1.0f - smoothstep01(-0.15f, 0.65f, hit.pos.y)) * smoothstep01(-2.4f, -0.2f, hit.pos.z);
      // Directional upper-front sky focus (~34 deg azimuth, ~30 deg elevation) vs calmer lower sill
      const float upper_key = smoothstep01(0.52f, 1.40f, hit.pos.y) * smoothstep01(-0.15f, 1.22f, hit.pos.z);
      const float dir_mod = 0.78f + 0.48f * upper_key;
      V3 win_tint = lerp3({0.88f, 0.86f, 0.82f}, {0.92f, 0.97f, 1.05f}, clamp01(sky_grad * 0.80f + cloud_n * 0.32f));
      win_tint = lerp3(win_tint, {0.54f, 0.60f, 0.48f}, out_leaf * 0.40f);
      win_tint = lerp3(win_tint, {0.64f, 0.60f, 0.52f}, ext_bldg * 0.46f);
      const float ext_dim = (1.0f - 0.28f * out_leaf - 0.30f * ext_bldg) * dir_mod;
      sp.albedo = clamp_v3(win_tint, 0.04f, 1.0f);
      sp.emissive = {0.82f * win_tint.x * ext_dim, 0.85f * win_tint.y * ext_dim, 0.89f * win_tint.z * ext_dim};
      sp.roughness = 0.20f;
      break;
    }
    case kClinicCeilingLight:
      // Warm-neutral 4400K recessed ceiling panel contrasting cool 6100K north clinic window daylight
      sp.albedo = {0.96f, 0.95f, 0.92f};
      sp.emissive = {0.218f, 0.198f, 0.172f};
      sp.roughness = 0.25f;
      break;
    case kClinicStainless: {
      const float br = env_vnoise3({hit.pos.x * 16.0f, hit.pos.y * 180.0f, hit.pos.z * 16.0f}) - 0.5f;
      sp.cls = BsdfClass::MetalHardware;
      sp.albedo = V3{0.74f, 0.76f, 0.78f} * (1.0f + br * 0.04f);
      sp.metallic = 0.92f;
      sp.roughness = std::clamp(0.24f + br * 0.03f, 0.20f, 0.28f);
      break;
    }
    case kClinicMedBottle: {
      // Muted authentic clinical glass apothecary palette (amber glass, white porcelain, emerald-teal, cobalt, beige gauze)
      const float tag = clamp01(hit.u_uv);
      if (tag < 0.22f)      sp.albedo = {0.28f, 0.15f, 0.06f};
      else if (tag < 0.48f) sp.albedo = {0.86f, 0.87f, 0.85f};
      else if (tag < 0.66f) sp.albedo = {0.16f, 0.40f, 0.36f};
      else if (tag < 0.84f) sp.albedo = {0.19f, 0.32f, 0.52f};
      else                  sp.albedo = {0.68f, 0.63f, 0.51f};
      sp.roughness = 0.20f;
      sp.spec_weight = 0.62f;
      break;
    }
    case kClinicChalkboard: {
      // Dusty muted olive-slate German clinic chalkboard (matches Ref 2 `(99, 98, 83)`, removes vivid neon green!)
      const float chalk = smoothstep01(0.44f, 0.82f, env_fbm3(hit.pos * 5.2f)) * 0.18f;
      const float cl_lines = smoothstep01(0.86f, 0.95f, env_vnoise3({hit.pos.x * 16.0f, hit.pos.y * 42.0f, hit.pos.z * 6.0f})) * 0.28f;
      const V3 green = lerp3({0.18f, 0.24f, 0.16f}, {0.25f, 0.32f, 0.21f}, n1);
      sp.albedo = lerp3(green, {0.72f, 0.72f, 0.64f}, clamp01(chalk + cl_lines));
      sp.roughness = 0.76f;
      sp.spec_weight = 0.15f;
      break;
    }
    case kClinicWoodTrim: {
      if (hit.ao > 0.945f) {
        // Phase K26 Laminated 7-ply honey-maple skateboard deck underside (separate from clinic walnut & tree bark!)
        const float gr = env_vnoise3({hit.pos.x * 14.0f, hit.pos.y * 48.0f, hit.pos.z * 14.0f});
        const float fine_ply = env_vnoise3({hit.pos.x * 28.0f, hit.pos.y * 108.0f, hit.pos.z * 28.0f}) - 0.5f;
        const float ply_stripe = 0.5f + 0.5f * std::sin((hit.pos.x * 0.88f + hit.pos.y * 0.42f + hit.pos.z * 0.24f) * 240.0f);
        sp.albedo = lerp3({0.36f, 0.23f, 0.11f}, {0.58f, 0.41f, 0.21f}, clamp01(gr * 0.72f + ply_stripe * 0.28f)) *
                    (0.94f + 0.12f * fine_ply);
        sp.roughness = 0.42f;
        sp.spec_weight = 0.38f;
      } else {
        const float gr = env_vnoise3({hit.pos.x * 12.0f, hit.pos.y * 42.0f, hit.pos.z * 12.0f});
        sp.albedo = lerp3({0.26f, 0.18f, 0.10f}, {0.40f, 0.29f, 0.17f}, gr) * (0.68f + 0.32f * hit.ao);
        sp.roughness = 0.48f;
        sp.spec_weight = 0.32f;
      }
      break;
    }
    case kTerracottaRoof: {
      if (hit.u_uv >= 1.5f) {
        // Orientation-invariant interlocking German clay pan tiles (`Frankfurter Pfanne` / terracotta & anthracite).
        const V3 n_s = norm3(hit.n_shade);
        V3 slope_up = V3{0.0f, 1.0f, 0.0f} - n_s * n_s.y;
        const float sl_len = len3(slope_up);
        slope_up = (sl_len > 0.05f) ? (slope_up * (1.0f / sl_len)) : V3{0.0f, 0.0f, 1.0f};
        const V3 along_r = norm3(cross3(slope_up, n_s));
        const float u_r = dot3(hit.pos, along_r);
        const float v_r = dot3(hit.pos, slope_up);
        constexpr float kTileW = 0.26f;
        constexpr float kTileH = 0.34f;
        const float col_f = std::floor(u_r / kTileW);
        const float row_f = std::floor(v_r / kTileH);
        const float u_loc = (u_r / kTileW) - col_f;
        const float v_loc = (v_r / kTileH) - row_f;
        const float tile_h = env_hash31({col_f, row_f, 7.3f});
        const float tile_w = env_hash31({col_f + 13.0f, row_f * 2.0f, 19.1f});
        const float pan_ph = u_loc * 6.2831853f;
        const float pan_crest = 0.5f + 0.5f * std::cos(pan_ph);
        const float step_ao = 0.42f + 0.58f * smoothstep01(0.0f, 0.16f, v_loc);
        const float step_lip = 1.0f - smoothstep01(0.02f, 0.14f, v_loc);
        const float moss_m = smoothstep01(0.56f, 0.86f, env_fbm3(hit.pos * 1.65f)) * (1.0f - pan_crest * 0.65f);
        const bool is_anthracite = (hit.u_uv >= 4.5f);
        V3 clay = is_anthracite
                      ? lerp3({0.072f, 0.078f, 0.088f}, {0.148f, 0.155f, 0.168f}, tile_h * 0.62f + n1 * 0.38f)
                      : lerp3({0.30f, 0.108f, 0.062f}, {0.53f, 0.205f, 0.108f}, tile_h * 0.58f + n1 * 0.42f);
        clay = clay * (0.86f + 0.22f * pan_crest) * (0.90f + 0.18f * tile_w) * step_ao;
        clay = lerp3(clay, is_anthracite ? V3{0.12f, 0.135f, 0.10f} : V3{0.18f, 0.195f, 0.12f}, moss_m * 0.48f);
        sp.albedo = clamp_v3(clay * (0.76f + 0.24f * hit.ao), 0.02f, 0.85f);
        const float gx = std::sin(pan_ph) * 0.34f + (n2 - 0.5f) * 0.04f;
        const float gy = (0.0f - step_lip) * 0.28f + (n2 - 0.5f) * 0.04f;
        const V3 pn = norm3(n_s + along_r * gx + slope_up * gy);
        sp.bump_n = (dot3(pn, n_s) > 0.25f) ? pn : n_s;
        sp.roughness = std::clamp((is_anthracite ? 0.56f : 0.66f) + moss_m * 0.22f + (1.0f - pan_crest) * 0.08f, 0.52f, 0.88f);
        sp.ior = 1.50f;
        sp.spec_weight = is_anthracite ? 0.36f : 0.26f;
      } else if (hit.u_uv < 0.46f) {
        // Weathered German red-brown brick chimney masonry with recessed mortar joints.
        const float by = hit.pos.y * 12.5f;
        const float row_i = std::floor(by);
        const float stag = (std::fmod(std::fabs(row_i), 2.0f) >= 1.0f) ? 0.5f : 0.0f;
        const float bx = (hit.pos.x + hit.pos.z) * 4.4f + stag;
        const float fx = bx - std::floor(bx);
        const float fy = by - row_i;
        const float mortar = std::max(1.0f - smoothstep01(0.03f, 0.08f, std::min(fx, 1.0f - fx)),
                                      1.0f - smoothstep01(0.06f, 0.14f, std::min(fy, 1.0f - fy)));
        const float bh = env_hash31({std::floor(bx), row_i, 3.1f});
        const V3 brick = lerp3({0.26f, 0.095f, 0.065f}, {0.42f, 0.175f, 0.115f}, bh * 0.65f + n1 * 0.35f);
        sp.albedo = lerp3(brick, {0.44f, 0.42f, 0.38f}, mortar * 0.85f) * (0.76f + 0.24f * hit.ao);
        sp.roughness = 0.84f;
        sp.spec_weight = 0.14f;
      } else {
        // Weathered matte clay terracotta flower pots, window boxes & ridge caps.
        sp.albedo = lerp3({0.36f, 0.145f, 0.082f}, {0.54f, 0.230f, 0.128f}, n1 * 0.6f + n2 * 0.4f) * (0.76f + 0.24f * hit.ao);
        sp.roughness = 0.78f;
        sp.spec_weight = 0.18f;
      }
      break;
    }
    default:
      sp.albedo = {0.5f, 0.5f, 0.5f};
      sp.roughness = 0.75f;
      break;
  }
  return sp;
}

}  // namespace pt_detail

}  // namespace bs::render
