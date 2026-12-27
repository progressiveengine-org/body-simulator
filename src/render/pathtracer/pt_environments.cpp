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
  // Slightly leaning white birch trunk (2 segments)
  const float lean_x = (env_rand(s) - 0.5f) * 0.16f;
  const float lean_z = (env_rand(s) - 0.5f) * 0.14f;
  const F3 base{cx, floor_y, cz};
  const F3 mid{cx + lean_x * 0.5f, floor_y + height_m * 0.52f, cz + lean_z * 0.5f};
  const F3 top{cx + lean_x, floor_y + height_m * 0.92f, cz + lean_z};
  add_cylinder(out, base, mid, 0.135f, 0.095f, 8, kBirchBark);
  add_cylinder(out, mid, top, 0.095f, 0.042f, 8, kBirchBark);

  // 7 primary birch boughs radiating upward & outward
  for (int b = 0; b < 7; ++b) {
    const float frac = 0.36f + 0.08f * static_cast<float>(b);
    const float ang = static_cast<float>(b) * 2.39996f + env_rand(s) * 0.45f;
    const float blen = crown_rad * (0.72f + 0.42f * env_rand(s));
    const F3 b0{cx + lean_x * frac, floor_y + height_m * frac, cz + lean_z * frac};
    const F3 b1{b0[0] + std::cos(ang) * blen, b0[1] + blen * (0.48f + 0.25f * env_rand(s)),
                b0[2] + std::sin(ang) * blen};
    add_cylinder(out, b0, b1, 0.036f, 0.012f, 5, kBirchBark);
  }

  // 240 randomized sunlit spring birch leaf cluster cards in an airy drooping birch crown
  constexpr int kLeafClusters = 240;
  for (int k = 0; k < kLeafClusters; ++k) {
    const float th = env_rand(s) * 6.2831853f;
    const float u_h = env_rand(s);
    const float rad_env = std::sin(std::clamp(u_h, 0.05f, 0.98f) * 3.1415926f);
    const float rr = crown_rad * (0.28f + 0.85f * std::sqrt(env_rand(s))) * (0.55f + 0.45f * rad_env);
    const float lx = cx + lean_x * 0.7f + std::cos(th) * rr;
    const float ly = floor_y + height_m * (0.34f + 0.72f * u_h);
    const float lz = cz + lean_z * 0.7f + std::sin(th) * rr * 0.82f;
    const float sz = 0.095f + 0.085f * env_rand(s);
    const float yaw = env_rand(s) * 6.2831853f;
    const float pit = (env_rand(s) - 0.35f) * 1.15f;
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pit), sp = std::sin(pit);
    const F3 right{cy * sz, sp * sz * 0.4f, sy * sz};
    const F3 up{-sy * sp * sz, cp * sz, cy * sp * sz};
    const F3 p0{lx - right[0], ly - right[1], lz - right[2]};
    const F3 p1{lx + up[0],    ly + up[1],    lz + up[2]};
    const F3 p2{lx + right[0], ly + right[1], lz + right[2]};
    const F3 p3{lx - up[0],    ly - up[1],    lz - up[2]};
    const float hue_tag = 0.25f + 0.65f * env_rand(s);  // Varies sunlit chartreuse vs deeper birch green
    add_quad(out, p0, p1, p2, p3, kBirchFoliage, hue_tag, 1.0f, 0.94f);
  }
}

/// Adds a blurred distant pedestrian silhouette (head, jacket torso, trousers) for realistic outdoor plaza scale!
void add_distant_person(std::vector<PtTriangle>& out, float x, float floor_y, float z, float h_m, float jacket_tag) {
  using namespace pt_env_mat;
  // Legs
  add_box(out, x - 0.14f, floor_y, z - 0.09f, x - 0.02f, floor_y + h_m * 0.48f, z + 0.09f, kDistantFigureCloth, 0.15f);
  add_box(out, x + 0.02f, floor_y, z - 0.09f, x + 0.14f, floor_y + h_m * 0.48f, z + 0.09f, kDistantFigureCloth, 0.15f);
  // Torso jacket
  add_box(out, x - 0.22f, floor_y + h_m * 0.46f, z - 0.13f, x + 0.22f, floor_y + h_m * 0.84f, z + 0.13f,
          kDistantFigureCloth, jacket_tag);
  // Head
  add_box(out, x - 0.09f, floor_y + h_m * 0.86f, z - 0.10f, x + 0.09f, floor_y + h_m * 0.99f, z + 0.10f,
          kDistantFigureCloth, 0.78f);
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
void build_courtyard_lukas(float floor_y, std::vector<PtTriangle>& out) {
  using namespace pt_env_mat;

  // 1. Wide interlocking grey concrete courtyard ground plaza
  add_quad(out, {-18.0f, floor_y, 8.0f}, {18.0f, floor_y, 8.0f},
           {18.0f, floor_y, -18.0f}, {-18.0f, floor_y, -18.0f}, kConcretePlaza, 24.0f, 24.0f, 0.94f);

  // 2. Stepped concrete plaza stairs rising slightly into the courtyard behind Lukas (`z = -3.8..-6.2 m`)
  for (int st = 0; st < 4; ++st) {
    const float sy0 = floor_y + static_cast<float>(st) * 0.16f;
    const float sy1 = sy0 + 0.16f;
    const float sz1 = -3.80f - static_cast<float>(st) * 0.42f;
    const float sz0 = -16.0f;
    add_box(out, -3.5f, sy0, sz0, 12.0f, sy1, sz1, kConcretePlaza, 0.48f);
  }
  // Low concrete planter/retaining parapet wall on viewer's left midground
  add_box(out, -4.8f, floor_y, -6.5f, -0.55f, floor_y + 0.72f, -5.85f, kConcreteFacade, 0.42f);
  // Metal stair handrail on right-midground steps
  add_cylinder(out, {1.05f, floor_y + 0.92f, -3.75f}, {1.05f, floor_y + 1.56f, -5.45f}, 0.022f, 0.022f, 6, kDarkWindowFrame);
  add_cylinder(out, {1.05f, floor_y, -3.75f}, {1.05f, floor_y + 0.92f, -3.75f}, 0.020f, 0.020f, 6, kDarkWindowFrame);
  add_cylinder(out, {1.05f, floor_y + 0.64f, -5.45f}, {1.05f, floor_y + 1.56f, -5.45f}, 0.020f, 0.020f, 6, kDarkWindowFrame);

  // 3. Left 3-Story Precast Concrete Wing (`x = -2.35..-7.5 m`, `z = -2.6..-12.5 m`) with recessed glass & blinds!
  const float lw_x = -2.35f;
  // Ground-floor dark recessed portico + concrete columns
  add_box(out, -6.5f, floor_y, -11.8f, lw_x - 0.85f, floor_y + 3.1f, -2.9f, kDarkWindowFrame, 0.12f, 0.65f);
  for (float cz : {-3.1f, -5.8f, -8.5f, -11.2f}) {
    add_box(out, lw_x - 0.36f, floor_y, cz - 0.22f, lw_x, floor_y + 3.15f, cz + 0.22f, kConcreteFacade, 0.52f);
  }
  // Upper 2 stories concrete wall + horizontal slab cornices facing +X into the plaza
  add_box(out, -6.8f, floor_y + 3.10f, -12.0f, lw_x, floor_y + 9.40f, -2.60f, kConcreteFacade, 0.56f);
  for (float ly : {3.10f, 6.20f, 9.25f}) {
    add_box(out, -6.9f, floor_y + ly - 0.12f, -12.1f, lw_x + 0.16f, floor_y + ly + 0.22f, -2.50f, kConcreteFacade, 0.64f);
  }
  // Upper-floor reflective window bays along the left wing
  for (int fl = 0; fl < 2; ++fl) {
    const float wy0 = floor_y + 3.65f + static_cast<float>(fl) * 3.05f;
    const float wy1 = wy0 + 1.95f;
    for (int bay = 0; bay < 3; ++bay) {
      const float wz1 = -3.15f - static_cast<float>(bay) * 2.75f;
      const float wz0 = wz1 - 2.15f;
      add_building_window_bay(out, 0.0f, 0.0f, wy0, wy1, 0.0f, false, true, lw_x + 0.02f, wz0, wz1);
    }
  }

  // 4. Rear Sunlit Precast Concrete School / Rathaus Building (`z = -11.8 m`) across the back of the courtyard!
  const float rw_z = -11.8f;
  add_box(out, -8.0f, floor_y + 0.60f, rw_z - 2.5f, 13.0f, floor_y + 10.2f, rw_z, kConcreteFacade, 0.62f);
  for (float ly : {3.40f, 6.60f, 9.95f}) {
    add_box(out, -8.0f, floor_y + ly - 0.12f, rw_z - 0.1f, 13.0f, floor_y + ly + 0.24f, rw_z + 0.18f, kConcreteFacade, 0.70f);
  }
  for (int fl = 0; fl < 3; ++fl) {
    const float wy0 = floor_y + 1.15f + static_cast<float>(fl) * 3.15f;
    const float wy1 = wy0 + 1.95f;
    for (int bx = -2; bx <= 3; ++bx) {
      const float wx0 = -1.2f + static_cast<float>(bx) * 2.55f;
      const float wx1 = wx0 + 1.95f;
      add_building_window_bay(out, wx0, wx1, wy0, wy1, rw_z + 0.02f, true, false, 0.0f, 0.0f, 0.0f);
    }
  }

  // 5. Flanking Spring Birch Trees catching warm golden late-afternoon sun!
  //    Left midground birch + Right foreground-midground birch (matching bright green Bokeh on right & left!)
  add_birch_tree(out, -1.70f, floor_y, -4.35f, 5.40f, 1.45f, 0x104A51u);
  add_birch_tree(out,  1.95f, floor_y, -3.55f, 5.80f, 1.65f, 0x104A97u);
  add_birch_tree(out,  3.85f, floor_y + 0.64f, -7.80f, 6.20f, 1.80f, 0x104AE3u);

  // 6. Distant background pedestrians standing near the right courtyard portico steps
  add_distant_person(out, 0.88f, floor_y + 0.64f, -7.15f, 1.74f, 0.18f);
  add_distant_person(out, 2.05f, floor_y + 0.64f, -8.25f, 1.68f, 0.32f);
}

/// Environment 2: Bright Overcast European Hospital / School Infirmary Clinic (Hannah Moeller References!).
void build_clinic_hannah(float floor_y, std::vector<PtTriangle>& out) {
  using namespace pt_env_mat;

  const float xL = -2.35f;
  const float xR =  2.65f;
  const float zB = -2.65f;
  const float zF =  3.80f;
  const float yC = floor_y + 3.15f;

  // 1. Speckled clinic linoleum floor & matte white acoustic ceiling
  add_quad(out, {xL, floor_y, zF}, {xR, floor_y, zF}, {xR, floor_y, zB}, {xL, floor_y, zB},
           kClinicFloorLinoleum, 10.0f, 10.0f, 0.94f);
  add_quad(out, {xL, yC, zB}, {xR, yC, zB}, {xR, yC, zF}, {xL, yC, zF},
           kClinicWallPlaster, 6.0f, 6.0f, 0.95f);

  // Subtle recessed LED ceiling light panel providing gentle clinical overhead fill
  add_quad(out, {-0.65f, yC - 0.015f, -0.55f}, {0.65f, yC - 0.015f, -0.55f},
           {0.65f, yC - 0.015f, 0.85f}, {-0.65f, yC - 0.015f, 0.85f}, kClinicCeilingLight, 1.0f, 1.0f, 1.0f);

  // 2. Back wall (`z = zB`), Right wall (`x = xR`), and Camera-behind bounce wall (`z = zF`)
  add_quad(out, {xL, floor_y, zB}, {xR, floor_y, zB}, {xR, yC, zB}, {xL, yC, zB},
           kClinicWallPlaster, 4.0f, 3.0f, 0.93f);
  add_quad(out, {xR, floor_y, zB}, {xR, floor_y, zF}, {xR, yC, zF}, {xR, yC, zB},
           kClinicWallPlaster, 4.0f, 3.0f, 0.93f);
  add_quad(out, {xR, floor_y, zF}, {xL, floor_y, zF}, {xL, yC, zF}, {xR, yC, zF},
           kClinicWallPlaster, 4.0f, 3.0f, 0.93f);
  // Warm wood dado rail / baseboard trim around back & right clinic walls
  add_box(out, xL, floor_y, zB, xR, floor_y + 0.14f, zB + 0.03f, kClinicWoodTrim);
  add_box(out, xL, floor_y + 0.98f, zB, xR, floor_y + 1.06f, zB + 0.03f, kClinicWoodTrim);

  // 3. LEFT WALL (`x = xL`): Two Giant Tall Multi-Pane Overcast Hospital Daylight Windows!
  //    Lower sill wall (`floor_y..floor_y + 0.86 m`) + upper lintel (`floor_y + 2.86..yC`) + corner piers
  add_box(out, xL - 0.12f, floor_y, zB, xL, floor_y + 0.86f, zF, kClinicWallPlaster);
  add_box(out, xL - 0.12f, floor_y + 2.86f, zB, xL, yC, zF, kClinicWallPlaster);
  add_box(out, xL - 0.12f, floor_y, -0.32f, xL + 0.04f, yC, -0.06f, kClinicWallPlaster);
  add_box(out, xL - 0.12f, floor_y, 2.05f, xL + 0.04f, yC, zF, kClinicWallPlaster);

  // Two bright emissive daylight window glass panels pouring soft cool 6300K light from viewer's LEFT!
  const float win_y0 = floor_y + 0.88f;
  const float win_y1 = floor_y + 2.84f;
  const std::array<std::array<float, 2>, 2> win_z = {{{-2.48f, -0.34f}, {-0.04f, 2.02f}}};
  for (const auto& wz : win_z) {
    // Emissive overcast sky window pane
    add_quad(out, {xL - 0.06f, win_y0, wz[0]}, {xL - 0.06f, win_y0, wz[1]},
             {xL - 0.06f, win_y1, wz[1]}, {xL - 0.06f, win_y1, wz[0]}, kClinicWindowLight, 1.0f, 1.0f, 1.0f);
    // Crisp white window frame, sill, vertical center mullion & 2 horizontal transoms (gives iconic window Bokeh!)
    add_box(out, xL - 0.08f, win_y0 - 0.04f, wz[0] - 0.04f, xL + 0.10f, win_y0 + 0.04f, wz[1] + 0.04f, kClinicWhiteCabinet);
    add_box(out, xL - 0.07f, win_y1 - 0.04f, wz[0] - 0.04f, xL + 0.04f, win_y1 + 0.04f, wz[1] + 0.04f, kClinicWhiteCabinet);
    const float zm = 0.5f * (wz[0] + wz[1]);
    add_box(out, xL - 0.06f, win_y0, zm - 0.032f, xL + 0.03f, win_y1, zm + 0.032f, kClinicWhiteCabinet);
    for (float fy : {0.36f, 0.72f}) {
      const float ty = win_y0 + (win_y1 - win_y0) * fy;
      add_box(out, xL - 0.06f, ty - 0.025f, wz[0], xL + 0.03f, ty + 0.025f, wz[1], kClinicWhiteCabinet);
    }
  }
  // Ribbed white clinic radiator under rear-left window
  add_box(out, xL + 0.02f, floor_y + 0.12f, -2.20f, xL + 0.16f, floor_y + 0.74f, -0.75f, kClinicWhiteCabinet, 0.85f);

  // 4. White Glass-Front Apothecary Medicine Cabinet directly behind Hannah (`x = -0.58..+0.92`, `z = -2.62..-2.18`)!
  const float cab_z0 = zB + 0.02f;
  const float cab_z1 = zB + 0.44f;
  // Lower closed cabinet base + countertop
  add_box(out, -0.58f, floor_y, cab_z0, 0.92f, floor_y + 0.92f, cab_z1, kClinicWhiteCabinet, 0.92f);
  add_box(out, -0.60f, floor_y + 0.91f, cab_z0, 0.94f, floor_y + 0.96f, cab_z1 + 0.03f, kClinicWoodTrim, 0.65f);
  // Upper open/glass-front apothecary shelves with vertical divider & frame
  add_box(out, -0.58f, floor_y + 0.96f, cab_z0, -0.51f, floor_y + 2.22f, cab_z1, kClinicWhiteCabinet);
  add_box(out,  0.85f, floor_y + 0.96f, cab_z0,  0.92f, floor_y + 2.22f, cab_z1, kClinicWhiteCabinet);
  add_box(out,  0.14f, floor_y + 0.96f, cab_z0,  0.20f, floor_y + 2.22f, cab_z1, kClinicWhiteCabinet);
  add_box(out, -0.58f, floor_y + 2.16f, cab_z0,  0.92f, floor_y + 2.24f, cab_z1 + 0.02f, kClinicWhiteCabinet);
  // Dark interior backing shadow so pharmacy bottles pop softly in Bokeh
  add_quad(out, {-0.51f, floor_y + 0.96f, cab_z0 + 0.03f}, {0.85f, floor_y + 0.96f, cab_z0 + 0.03f},
           {0.85f, floor_y + 2.16f, cab_z0 + 0.03f}, {-0.51f, floor_y + 2.16f, cab_z0 + 0.03f},
           kClinicWallPlaster, 1.0f, 1.0f, 0.72f);

  uint32_t s = 0xC1141C07u;
  for (int sh = 0; sh < 4; ++sh) {
    const float sy = floor_y + 1.00f + static_cast<float>(sh) * 0.30f;
    add_box(out, -0.51f, sy - 0.02f, cab_z0 + 0.04f, 0.85f, sy, cab_z1 - 0.03f, kClinicWhiteCabinet);
    // Stock each shelf with 11 colorful pharmacy bottles, ointment jars & first-aid boxes!
    for (int bi = 0; bi < 11; ++bi) {
      const float bx = -0.46f + static_cast<float>(bi) * 0.118f + (env_rand(s) - 0.5f) * 0.02f;
      if (std::fabs(bx - 0.17f) < 0.055f) continue;  // Skip center wooden mullion
      const float bw = 0.042f + 0.035f * env_rand(s);
      const float bh = 0.085f + 0.115f * env_rand(s);
      const float bz = cab_z0 + 0.12f + 0.14f * env_rand(s);
      const float col_tag = env_rand(s);  // Encodes amber/white/teal/red/blue bottle hue in `pt_materials.cpp`!
      add_box(out, bx, sy, bz, bx + bw, sy + bh, bz + bw * 0.9f, kClinicMedBottle, col_tag);
    }
  }

  // 5. Brushed Stainless Rolling Medical Trolley on viewer's lower-left (`x = -1.62..-0.86`, `z = -1.78..-1.22`)!
  const float tx0 = -1.62f, tx1 = -0.86f, tz0 = -1.78f, tz1 = -1.22f;
  for (float ty : {0.22f, 0.56f, 0.90f}) {
    add_box(out, tx0, floor_y + ty, tz0, tx1, floor_y + ty + 0.03f, tz1, kClinicStainless);
  }
  for (float lx : {tx0 + 0.02f, tx1 - 0.02f}) {
    for (float lz : {tz0 + 0.02f, tz1 - 0.02f}) {
      add_cylinder(out, {lx, floor_y, lz}, {lx, floor_y + 0.98f, lz}, 0.015f, 0.015f, 6, kClinicStainless);
    }
  }
  // Stacked grey/blue sterile supply bins & gauze packs sitting on trolley shelves
  add_box(out, tx0 + 0.06f, floor_y + 0.93f, tz0 + 0.08f, tx0 + 0.36f, floor_y + 1.12f, tz1 - 0.10f, kClinicMedBottle, 0.22f);
  add_box(out, tx0 + 0.42f, floor_y + 0.93f, tz0 + 0.12f, tx1 - 0.06f, floor_y + 1.09f, tz1 - 0.14f, kClinicWhiteCabinet, 0.88f);
  add_box(out, tx0 + 0.10f, floor_y + 0.59f, tz0 + 0.08f, tx1 - 0.12f, floor_y + 0.78f, tz1 - 0.10f, kClinicMedBottle, 0.62f);

  // 6. Right-Side Clinic Green Noticeboard/Chalkboard + Exam Table (`x = +1.15..+2.50`)!
  add_box(out, 1.12f, floor_y + 1.18f, zB + 0.02f, 2.38f, floor_y + 2.12f, zB + 0.07f, kClinicChalkboard);
  add_box(out, 1.10f, floor_y + 1.15f, zB + 0.02f, 2.40f, floor_y + 1.19f, zB + 0.09f, kClinicWoodTrim);
  // Examination couch / supply table along right wall
  add_box(out, 1.38f, floor_y + 0.68f, -1.95f, 2.55f, floor_y + 0.78f, -0.45f, kClinicWhiteCabinet, 0.86f);
  add_box(out, 1.44f, floor_y, -1.90f, 1.50f, floor_y + 0.68f, -1.84f, kClinicStainless);
  add_box(out, 1.44f, floor_y, -0.52f, 1.50f, floor_y + 0.68f, -0.46f, kClinicStainless);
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
    case kConcretePlaza: {
      const float gx = std::fabs(std::sin(hit.pos.x * 10.5f));
      const float gz = std::fabs(std::sin(hit.pos.z * 10.5f));
      const float joint = 1.0f - smoothstep01(0.03f, 0.09f, std::min(gx, gz));
      const V3 base = lerp3({0.33f, 0.34f, 0.34f}, {0.46f, 0.45f, 0.43f}, n1 * 0.65f + n2 * 0.35f);
      sp.albedo = base * (1.0f - 0.36f * joint) * hit.ao;
      sp.roughness = 0.84f;
      sp.spec_weight = 0.14f;
      break;
    }
    case kConcreteFacade: {
      const float panel = 1.0f - smoothstep01(0.015f, 0.05f, std::fabs(std::sin(hit.pos.y * 1.15f))) * 0.45f;
      const V3 base = lerp3({0.46f, 0.44f, 0.40f}, {0.62f, 0.59f, 0.53f}, clamp01(hit.u_uv * 0.55f + n1 * 0.45f));
      sp.albedo = base * (0.78f + 0.22f * panel) * (0.90f + 0.18f * (n2 - 0.5f)) * hit.ao;
      sp.roughness = 0.86f;
      sp.spec_weight = 0.12f;
      break;
    }
    case kDarkWindowFrame:
      sp.albedo = {0.065f, 0.072f, 0.082f};
      sp.roughness = 0.38f;
      sp.spec_weight = 0.55f;
      break;
    case kFacadeWindowGlass: {
      const float blind = smoothstep01(0.25f, 0.85f, std::sin(hit.pos.y * 92.0f) * 0.5f + 0.5f);
      sp.albedo = lerp3({0.04f, 0.06f, 0.09f}, {0.34f, 0.36f, 0.39f}, blind * 0.55f);
      sp.roughness = 0.08f;
      sp.ior = 1.52f;
      sp.spec_weight = 0.92f;
      break;
    }
    case kBirchBark: {
      const float lent = smoothstep01(0.68f, 0.86f, env_vnoise3({hit.pos.x * 5.0f, hit.pos.y * 38.0f, hit.pos.z * 5.0f}));
      sp.albedo = lerp3({0.80f, 0.78f, 0.73f}, {0.10f, 0.09f, 0.08f}, lent * 0.85f) * hit.ao;
      sp.roughness = 0.78f;
      sp.spec_weight = 0.15f;
      break;
    }
    case kBirchFoliage: {
      const float h = clamp01(hit.u_uv);
      sp.albedo = lerp3({0.14f, 0.34f, 0.065f}, {0.42f, 0.62f, 0.12f}, h) * (0.88f + 0.24f * n2);
      sp.roughness = 0.44f;
      sp.spec_weight = 0.34f;
      sp.sheen_weight = 0.20f;
      sp.sheen_tint = {0.58f, 0.72f, 0.20f};
      break;
    }
    case kDistantFigureCloth: {
      const float t = clamp01(hit.u_uv);
      sp.albedo = (t > 0.65f) ? V3{0.58f, 0.42f, 0.34f}
                              : lerp3({0.06f, 0.08f, 0.12f}, {0.22f, 0.24f, 0.27f}, t * 1.5f);
      sp.roughness = 0.82f;
      break;
    }
    case kClinicWallPlaster:
      sp.albedo = lerp3({0.78f, 0.75f, 0.68f}, {0.86f, 0.83f, 0.76f}, n1) * hit.ao;
      sp.roughness = 0.82f;
      sp.spec_weight = 0.14f;
      break;
    case kClinicFloorLinoleum: {
      const float speck = env_vnoise3(hit.pos * 48.0f);
      sp.albedo = lerp3({0.46f, 0.45f, 0.43f}, {0.62f, 0.61f, 0.58f}, speck * 0.6f + n1 * 0.4f) * hit.ao;
      sp.roughness = 0.34f;
      sp.spec_weight = 0.36f;
      break;
    }
    case kClinicWhiteCabinet:
      sp.albedo = {0.86f, 0.87f, 0.88f};
      sp.roughness = 0.28f;
      sp.spec_weight = 0.42f;
      break;
    case kClinicWindowLight:
      sp.albedo = {0.96f, 0.98f, 1.00f};
      sp.emissive = {3.85f, 4.15f, 4.55f};
      sp.roughness = 0.20f;
      break;
    case kClinicCeilingLight:
      sp.albedo = {0.98f, 0.99f, 0.97f};
      sp.emissive = {1.35f, 1.40f, 1.38f};
      sp.roughness = 0.25f;
      break;
    case kClinicStainless:
      sp.cls = BsdfClass::MetalHardware;
      sp.albedo = {0.72f, 0.74f, 0.76f};
      sp.metallic = 0.92f;
      sp.roughness = 0.22f;
      break;
    case kClinicMedBottle: {
      const float tag = clamp01(hit.u_uv);
      if (tag < 0.18f)      sp.albedo = {0.36f, 0.16f, 0.04f};
      else if (tag < 0.36f) sp.albedo = {0.86f, 0.87f, 0.85f};
      else if (tag < 0.54f) sp.albedo = {0.16f, 0.52f, 0.44f};
      else if (tag < 0.72f) sp.albedo = {0.18f, 0.38f, 0.68f};
      else if (tag < 0.86f) sp.albedo = {0.72f, 0.18f, 0.16f};
      else                  sp.albedo = {0.78f, 0.66f, 0.38f};
      sp.roughness = 0.26f;
      sp.spec_weight = 0.48f;
      break;
    }
    case kClinicChalkboard:
      sp.albedo = lerp3({0.09f, 0.22f, 0.15f}, {0.13f, 0.27f, 0.19f}, n1);
      sp.roughness = 0.74f;
      sp.spec_weight = 0.16f;
      break;
    case kClinicWoodTrim: {
      const float gr = env_vnoise3({hit.pos.x * 12.0f, hit.pos.y * 42.0f, hit.pos.z * 12.0f});
      sp.albedo = lerp3({0.42f, 0.29f, 0.16f}, {0.58f, 0.44f, 0.27f}, gr);
      sp.roughness = 0.48f;
      sp.spec_weight = 0.32f;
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
