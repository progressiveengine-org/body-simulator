// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Interior Architectural Material Shaders (`240..254`) for the CPU Monte Carlo Path Tracer.
 *
 * Implements 15 physically calibrated procedural Scandinavian apartment and gymnastics studio shaders
 * using integer-hashed C2 quintic value noise (zero trigonometric banding, zero low-res camouflage blobs),
 * metric tile/plank bevels with analytical normal gradients, micro-weave textiles, waxy veined foliage,
 * clean architectural glass, silvered mirrors, anisotropic brushed metals, and 2700K practical lamps.
 */
#include "render/pathtracer/pt_apartment_materials.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace bs::render::pt_detail {

namespace {

inline float mixf(float a, float b, float t) noexcept {
  return a + (b - a) * t;
}

inline V3 neg3(const V3& v) noexcept {
  return {0.0f - v.x, 0.0f - v.y, 0.0f - v.z};
}

inline float sanitize_ao(float ao) noexcept {
  return std::isfinite(ao) ? clamp01(ao) : 0.90f;
}

inline float sanitize_uv(float uv) noexcept {
  return std::isfinite(uv) ? uv : 0.50f;
}

// Fast artifact-free integer hash (Wang/Murmur finalizer) in [0, 1).
inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

inline float hash_i2(int ix, int iy, uint32_t salt = 0u) noexcept {
  const uint32_t ux = static_cast<uint32_t>(ix);
  const uint32_t uy = static_cast<uint32_t>(iy);
  const uint32_t h = hash_u32(ux * 374761393u + uy * 668265263u + salt * 2246822519u + 0x9e3779b9u);
  return static_cast<float>(h >> 8u) * (1.0f / 16777216.0f);
}

inline float hash_i3(int ix, int iy, int iz, uint32_t salt = 0u) noexcept {
  const uint32_t ux = static_cast<uint32_t>(ix);
  const uint32_t uy = static_cast<uint32_t>(iy);
  const uint32_t uz = static_cast<uint32_t>(iz);
  const uint32_t h = hash_u32(ux * 374761393u + uy * 668265263u + uz * 2147483647u + salt * 2246822519u + 0x85ebca6bu);
  return static_cast<float>(h >> 8u) * (1.0f / 16777216.0f);
}

inline float quintic(float t) noexcept {
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline float vnoise2(float x, float y, uint32_t salt = 0u) noexcept {
  const float fx0 = std::floor(x);
  const float fy0 = std::floor(y);
  const int ix = static_cast<int>(fx0);
  const int iy = static_cast<int>(fy0);
  const float tx = quintic(x - fx0);
  const float ty = quintic(y - fy0);
  const float v00 = hash_i2(ix, iy, salt);
  const float v10 = hash_i2(ix + 1, iy, salt);
  const float v01 = hash_i2(ix, iy + 1, salt);
  const float v11 = hash_i2(ix + 1, iy + 1, salt);
  return mixf(mixf(v00, v10, tx), mixf(v01, v11, tx), ty);
}

inline float vnoise3(const V3& p, uint32_t salt = 0u) noexcept {
  const float fx0 = std::floor(p.x);
  const float fy0 = std::floor(p.y);
  const float fz0 = std::floor(p.z);
  const int ix = static_cast<int>(fx0);
  const int iy = static_cast<int>(fy0);
  const int iz = static_cast<int>(fz0);
  const float tx = quintic(p.x - fx0);
  const float ty = quintic(p.y - fy0);
  const float tz = quintic(p.z - fz0);
  const float c000 = hash_i3(ix, iy, iz, salt);
  const float c100 = hash_i3(ix + 1, iy, iz, salt);
  const float c010 = hash_i3(ix, iy + 1, iz, salt);
  const float c110 = hash_i3(ix + 1, iy + 1, iz, salt);
  const float c001 = hash_i3(ix, iy, iz + 1, salt);
  const float c101 = hash_i3(ix + 1, iy, iz + 1, salt);
  const float c011 = hash_i3(ix, iy + 1, iz + 1, salt);
  const float c111 = hash_i3(ix + 1, iy + 1, iz + 1, salt);
  const float x00 = mixf(c000, c100, tx);
  const float x10 = mixf(c010, c110, tx);
  const float x01 = mixf(c001, c101, tx);
  const float x11 = mixf(c011, c111, tx);
  return mixf(mixf(x00, x10, ty), mixf(x01, x11, ty), tz);
}

// 3-octave 2D FBM with domain rotation between octaves (eliminates axis-aligned grid artifacts).
inline float fbm2(float x, float y, uint32_t salt = 0u) noexcept {
  float sum = 0.56f * vnoise2(x, y, salt);
  const float x1 = x * 1.62f - y * 1.24f + 3.17f;
  const float y1 = x * 1.24f + y * 1.62f + 5.71f;
  sum += 0.29f * vnoise2(x1, y1, salt + 11u);
  const float x2 = x1 * 1.66f - y1 * 1.18f + 7.43f;
  const float y2 = x1 * 1.18f + y1 * 1.66f + 2.89f;
  sum += 0.15f * vnoise2(x2, y2, salt + 29u);
  return sum;
}

inline float fbm3(const V3& p, uint32_t salt = 0u) noexcept {
  return 0.55f * vnoise3(p, salt) +
         0.30f * vnoise3(p * 2.04f + V3{3.1f, 5.7f, 1.9f}, salt + 17u) +
         0.15f * vnoise3(p * 4.13f + V3{7.3f, 2.4f, 6.1f}, salt + 43u);
}

struct ChipCell2D {
  float d1 = 10.0f;
  float edge_dist = 10.0f;
  float id = 0.0f;
  float id2 = 0.0f;
  float gx = 0.0f;
  float gy = 0.0f;
};

// Fast 3x3 jittered cellular Voronoi for angular crushed-marble Jura-Terrazzo aggregate chips.
inline ChipCell2D voronoi_chip2(float x, float y, uint32_t salt) noexcept {
  const float fx0 = std::floor(x);
  const float fy0 = std::floor(y);
  const int ix = static_cast<int>(fx0);
  const int iy = static_cast<int>(fy0);
  float d1 = 10.0f;
  float d2 = 10.0f;
  float best_id = 0.0f;
  float best_id2 = 0.0f;
  float best_dx = 0.0f;
  float best_dy = 0.0f;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const int cx = ix + dx;
      const int cy = iy + dy;
      const float ox = 0.14f + 0.72f * hash_i2(cx, cy, salt);
      const float oy = 0.14f + 0.72f * hash_i2(cx, cy, salt + 37u);
      const float rx = (static_cast<float>(cx) + ox) - x;
      const float ry = (static_cast<float>(cy) + oy) - y;
      // Blend Euclidean + chamfered L1 metric so terrazzo marble chips have crisp fractured facets.
      const float de = std::sqrt(rx * rx + ry * ry);
      const float dl = 0.72f * de + 0.28f * (std::fabs(rx) + std::fabs(ry));
      if (dl < d1) {
        d2 = d1;
        d1 = dl;
        best_id = hash_i2(cx, cy, salt + 83u);
        best_id2 = hash_i2(cx, cy, salt + 149u);
        best_dx = rx;
        best_dy = ry;
      } else if (dl < d2) {
        d2 = dl;
      }
    }
  }
  const float inv = 1.0f / std::max(1e-4f, std::hypot(best_dx, best_dy));
  return {d1, d2 - d1, best_id, best_id2, best_dx * inv, best_dy * inv};
}

struct SurfaceFrame {
  V3 t{};
  V3 b{};
  float u = 0.0f;
  float v = 0.0f;
};

// World-metric triplanar architectural frame: floors project onto (X, Z), walls project onto (horiz, Y).
inline SurfaceFrame make_arch_frame(const V3& pos, const V3& n) noexcept {
  SurfaceFrame sf{};
  const float ax = std::fabs(n.x);
  const float ay = std::fabs(n.y);
  const float az = std::fabs(n.z);
  if (ay >= ax && ay >= az) {
    sf.t = norm3(V3{1.0f, 0.0f, 0.0f} - n * n.x);
    sf.b = norm3(cross3(n, sf.t));
    sf.u = pos.x;
    sf.v = pos.z;
  } else if (ax >= az) {
    sf.t = norm3(V3{0.0f, 0.0f, (n.x >= 0.0f) ? 1.0f : -1.0f} - n * ((n.x >= 0.0f) ? n.z : (0.0f - n.z)));
    sf.b = norm3(V3{0.0f, 1.0f, 0.0f} - n * n.y);
    sf.u = pos.z;
    sf.v = pos.y;
  } else {
    sf.t = norm3(V3{(n.z >= 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f} - n * ((n.z >= 0.0f) ? n.x : (0.0f - n.x)));
    sf.b = norm3(V3{0.0f, 1.0f, 0.0f} - n * n.y);
    sf.u = pos.x;
    sf.v = pos.y;
  }
  return sf;
}

inline V3 safe_perturb_normal(const V3& n, const V3& t, const V3& b, float gx, float gy) noexcept {
  const float max_g = 0.42f;
  const float cx = std::clamp(gx, -max_g, max_g);
  const float cy = std::clamp(gy, -max_g, max_g);
  const V3 pn = norm3(n + t * cx + b * cy);
  return (dot3(pn, n) > 0.25f) ? pn : n;
}

// ============================================================================
// 240: Oiled European Wide-Plank Oak Parquet (0.18 m x 1.50 m, 2 mm V-groove)
// ============================================================================
SurfaceProps eval_oak_parquet_floor(const HitInfo& hit, const V3& n, const V3& wo, float ao) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  constexpr float kPlankW = 0.18f;
  constexpr float kPlankL = 1.50f;
  const float row_f = std::floor(sf.v / kPlankW);
  const int row_i = static_cast<int>(row_f);
  const int row_mod3 = ((row_i % 3) + 3) % 3;
  const float row_jitter = (hash_i2(row_i, 17, 101u) - 0.5f) * 0.22f;
  const float row_shift = (static_cast<float>(row_mod3) * (1.0f / 3.0f) + 0.17f + row_jitter) * kPlankL;

  const float u_shifted = sf.u + row_shift;
  const float col_f = std::floor(u_shifted / kPlankL);
  const int col_i = static_cast<int>(col_f);

  const float u_m = u_shifted - col_f * kPlankL;  // [0, 1.50] m along plank length
  const float v_m = sf.v - row_f * kPlankW;       // [0, 0.18] m across plank width

  // Crisp 2.0 mm darkened beveled V-grooves + 4.5 mm chamfered plank shoulders with realistic crevice AO.
  const float dv_lo = v_m;
  const float dv_hi = kPlankW - v_m;
  const float dv_edge = std::min(dv_lo, dv_hi);
  const float du_lo = u_m;
  const float du_hi = kPlankL - u_m;
  const float du_edge = std::min(du_lo, du_hi);

  const float groove_v = 1.0f - smoothstep01(0.0008f, 0.0023f, dv_edge);
  const float groove_u = 1.0f - smoothstep01(0.0007f, 0.0021f, du_edge);
  const float groove = std::max(groove_v, groove_u);

  const float bev_v = (1.0f - smoothstep01(0.0011f, 0.0056f, dv_edge)) * ((dv_lo < dv_hi) ? -1.0f : 1.0f);
  const float bev_u = (1.0f - smoothstep01(0.0010f, 0.0048f, du_edge)) * ((du_lo < du_hi) ? -1.0f : 1.0f);
  const float bev_ao = 1.0f - 0.28f * std::max(std::fabs(bev_v), std::fabs(bev_u));

  // Per-plank independent seeds for natural sapwood/heartwood tone, warmth, micro-cupping & sheen.
  const float h_tone = hash_i2(col_i, row_i, 211u);
  const float h_warm = hash_i2(col_i, row_i, 307u);
  const float h_ox   = hash_i2(col_i, row_i, 409u) * 37.0f;
  const float h_oz   = hash_i2(col_i, row_i, 521u) * 29.0f;
  const float h_freq = 0.86f + 0.30f * hash_i2(col_i, row_i, 613u);
  const float h_rgh  = hash_i2(col_i, row_i, 733u);
  const float h_knot = hash_i2(col_i, row_i, 857u);
  const float h_tilt = (hash_i2(col_i, row_i, 991u) - 0.5f) * 0.016f;

  // Optional subtle organic oak pin-knot (~32% of planks, 1.4..2.4 cm elongated ellipse).
  float knot_bend = 0.0f;
  float knot_core = 0.0f;
  if (h_knot > 0.68f) {
    const float ku = (0.18f + 0.64f * hash_i2(col_i, row_i, 919u)) * kPlankL;
    const float kv = (0.24f + 0.52f * hash_i2(col_i, row_i, 977u)) * kPlankW;
    const float dx_k = (u_m - ku) * 3.8f;
    const float dz_k = (v_m - kv) * 18.0f;
    const float r2_k = dx_k * dx_k + dz_k * dz_k;
    knot_bend = std::exp(-r2_k * 1.35f) * 1.50f;
    knot_core = std::exp(-r2_k * 11.2f);
  }

  // Asymmetric quarter-sawn European oak cathedral growth rings (sharp latewood edge, gentle earlywood slope).
  const float gx = u_m * 0.62f + h_ox;
  const float gz = v_m * 14.5f * h_freq + h_oz;
  const float flow_warp = (fbm2(gx * 1.15f, gz * 0.34f, 1103u) - 0.5f) * 0.96f;
  const float cat_arch = 0.24f * std::sin(u_m * (2.0f + 0.9f * h_tone) + h_ox);
  const float ring_coord = gz * 2.55f + flow_warp * 2.85f + cat_arch + knot_bend;
  const float ring_frac = ring_coord - std::floor(ring_coord);
  const float latewood = smoothstep01(0.56f, 0.92f, ring_frac) * (1.0f - smoothstep01(0.92f, 1.00f, ring_frac) * 0.65f);

  // Continuous longitudinal wood-grain fibers, open oak vessel pores & chatoyant medullary ray flecks.
  const float fiber_lo  = vnoise2(u_m * 5.2f + h_ox, v_m * 82.0f + h_oz, 1181u);
  const float fiber_mid = vnoise2(u_m * 15.0f + h_ox * 1.7f, v_m * 260.0f + h_oz * 2.3f, 1217u);
  const float fiber_hi  = vnoise2(u_m * 42.0f + h_ox * 2.9f, v_m * 560.0f + h_oz * 3.1f, 1301u);
  const float open_pore = smoothstep01(0.70f, 0.92f, fiber_mid) * 0.68f + smoothstep01(0.66f, 0.90f, fiber_hi) * 0.32f;
  const float ray_raw = vnoise2(u_m * 48.0f + h_ox, v_m * 24.0f + h_oz, 1409u) *
                        smoothstep01(0.35f, 0.85f, vnoise2(u_m * 9.5f + h_ox, v_m * 14.0f + h_oz, 1453u));
  const float ndv = clamp01(std::fabs(dot3(n, wo)));
  const float ray_chatoy = 0.55f + 0.65f * std::pow(1.0f - ndv, 1.25f);
  const float med_ray = smoothstep01(0.56f, 0.84f, ray_raw) * 0.105f * ray_chatoy;

  // Natural oiled European oak parquet palette with realistic blonde/honey/amber board variation (linear sRGB).
  const V3 pale_oak   = lerp3({0.485f, 0.344f, 0.192f}, {0.382f, 0.254f, 0.128f}, h_warm);
  const V3 honey_oak  = lerp3({0.282f, 0.178f, 0.084f}, {0.198f, 0.118f, 0.052f}, h_warm);
  const V3 pore_tint  = {0.138f, 0.082f, 0.039f};
  const V3 knot_tint  = {0.098f, 0.054f, 0.025f};
  const V3 groove_col = {0.030f, 0.018f, 0.009f};

  const float plank_luma = 0.82f + 0.34f * h_tone;
  const float grain_mix = clamp01(latewood * 0.78f + (fiber_lo - 0.5f) * 0.22f + (fiber_mid - 0.5f) * 0.20f);
  V3 col = lerp3(pale_oak, honey_oak, grain_mix) * plank_luma;
  col = lerp3(col, pore_tint, open_pore * 0.42f);
  col = col + V3{0.082f, 0.064f, 0.040f} * med_ray;
  col = lerp3(col, knot_tint, knot_core * 0.82f);
  col = lerp3(col, groove_col, groove * 0.95f) * bev_ao;
  sp.albedo = clamp_v3(col * (0.58f + 0.42f * ao), 0.014f, 0.74f);

  // Directional open-pore micro-bump, subtle board-to-board micro-cupping & beveled V-groove catchlights.
  const float eps_u = 0.0018f;
  const float eps_v = 0.00085f;
  const float h_du = (vnoise2((u_m + eps_u) * 42.0f + h_ox * 2.9f, v_m * 560.0f + h_oz * 3.1f, 1301u) - fiber_hi) * 0.032f;
  const float h_dv = (vnoise2(u_m * 42.0f + h_ox * 2.9f, (v_m + eps_v) * 560.0f + h_oz * 3.1f, 1301u) - fiber_hi) * 0.076f +
                     std::cos(ring_coord * kTwoPi) * 0.024f;
  const float board_cup = ((v_m / kPlankW) - 0.5f) * 0.014f;
  const float gx_n = bev_u * 0.42f + (h_du + h_tilt) * (1.0f - groove);
  const float gy_n = bev_v * 0.42f + (h_dv + board_cup - h_tilt * 0.7f) * (1.0f - groove);
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx_n, gy_n);

  // Warm satin-oil anisotropic oak roughness strictly in [0.28..0.44] (matte 0.86 in V-groove) -- zero plastic lacquer!
  const float plank_rough = std::clamp(
      0.282f + 0.068f * h_rgh + 0.095f * open_pore + 0.026f * (1.0f - latewood) - 0.022f * med_ray,
      0.28f, 0.44f);
  sp.roughness = mixf(plank_rough, 0.86f, groove);
  sp.ior = 1.50f;
  sp.spec_weight = mixf(0.62f, 0.09f, groove);
  sp.clearcoat_weight = (0.32f + 0.06f * (1.0f - h_rgh)) * (1.0f - groove);
  sp.clearcoat_rough = 0.175f + 0.065f * h_rgh;
  // Anisotropic specular stretches physically across longitudinal wood fibers (`sf.b`) for silk-satin chatoyance.
  sp.tangent = sf.b;
  sp.anisotropy = 0.34f * (1.0f - groove);
  return sp;
}

// ============================================================================
// 241: German Rauhfaser / Mineral Lime Plaster (Interior) & Baunatal Stucco (u >= 2.0)
// ============================================================================
SurfaceProps eval_wall_plaster_fine(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  if (u_uv >= 2.0f) {
    // Exterior Baunatal/Hessian scraped mineral stucco (`Kratzputz`) with 5 balanced architectural palettes
    // (calibrated reflectance so sunlit German townhouse facades keep crisp texture without white clipping!).
    const float pt = clamp01(u_uv - 2.0f);
    V3 stucco{0.62f, 0.585f, 0.515f};
    if (pt < 0.24f) {
      stucco = lerp3({0.64f, 0.60f, 0.525f}, {0.62f, 0.525f, 0.395f}, smoothstep01(0.14f, 0.24f, pt));
    } else if (pt < 0.48f) {
      stucco = lerp3({0.62f, 0.525f, 0.395f}, {0.53f, 0.51f, 0.465f}, smoothstep01(0.36f, 0.48f, pt));
    } else if (pt < 0.78f) {
      stucco = lerp3({0.53f, 0.51f, 0.465f}, {0.61f, 0.475f, 0.405f}, smoothstep01(0.62f, 0.76f, pt));
    } else {
      stucco = lerp3({0.61f, 0.475f, 0.405f}, {0.70f, 0.68f, 0.635f}, smoothstep01(0.78f, 0.88f, pt));
    }
    const float w_cloud = fbm3(hit.pos * 0.72f, 2111u) - 0.5f;
    const float rain_str = vnoise3({hit.pos.x * 4.8f, hit.pos.y * 0.62f, hit.pos.z * 4.8f}, 2153u) - 0.5f;
    const float grit = vnoise3(hit.pos * 48.0f, 2203u) * 0.58f + vnoise3(hit.pos * 125.0f, 2311u) * 0.42f;
    const float scrape = vnoise3(hit.pos * 18.0f + V3{2.1f, 0.7f, 4.3f}, 2357u) - 0.5f;
    const V3 ext_c = stucco * (1.0f + w_cloud * 0.11f - std::max(0.0f, rain_str) * 0.105f +
                               (grit - 0.5f) * 0.088f + scrape * 0.052f);
    sp.albedo = clamp_v3(ext_c * (0.62f + 0.38f * ao), 0.10f, 0.76f);
    const float eps = 0.007f;
    const float gx = (vnoise3((hit.pos + sf.t * eps) * 48.0f, 2203u) - vnoise3((hit.pos - sf.t * eps) * 48.0f, 2203u)) * 0.115f;
    const float gy = (vnoise3((hit.pos + sf.b * eps) * 48.0f, 2203u) - vnoise3((hit.pos - sf.b * eps) * 48.0f, 2203u)) * 0.115f;
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);
    sp.roughness = std::clamp(0.89f + (grit - 0.5f) * 0.06f, 0.84f, 0.95f);
    sp.ior = 1.46f;
    sp.spec_weight = 0.11f;
    return sp;
  }

  // Interior velvety matte German mineral lime plaster (`Kalkputz`) & delicate fine-grain `Rauhfaser` micro-relief.
  const float cloud = fbm3(hit.pos * 0.86f, 2111u) - 0.5f;
  const float trowel = fbm3(hit.pos * 2.55f + V3{1.7f, 3.3f, 2.1f}, 2141u) - 0.5f;
  const float sand_mid = vnoise3(hit.pos * 128.0f, 2203u);
  const float sand_hi  = vnoise3(hit.pos * 295.0f + V3{2.3f, 4.1f, 1.7f}, 2311u);
  // Subtle organic Rauhfaser wood-fiber micro-flecks distributed naturally across matte lime wall paint.
  const float chip_fleck = smoothstep01(0.76f, 0.93f, vnoise3(hit.pos * 190.0f + V3{5.1f, 1.9f, 3.7f}, 2389u));
  const float stipple = sand_mid * 0.50f + sand_hi * 0.38f + chip_fleck * 0.12f;

  // Warm photographic floor-to-ceiling tonal shift & grounded architectural corner AO.
  const float low_warm = 1.0f - smoothstep01(0.04f, 1.25f, hit.pos.y);
  const float hi_crisp = smoothstep01(1.85f, 2.70f, hit.pos.y);
  const float is_ceil  = smoothstep01(-0.55f, -0.88f, n.y);
  V3 base{0.752f, 0.716f, 0.662f};
  base = lerp3(base, {0.770f, 0.722f, 0.648f}, low_warm * 0.48f);
  base = lerp3(base, {0.790f, 0.768f, 0.728f}, hi_crisp * 0.32f);
  base = lerp3(base, {0.830f, 0.814f, 0.778f}, is_ceil * 0.66f);
  base = base * (1.0f + cloud * 0.058f + trowel * 0.040f + (stipple - 0.5f) * 0.054f - chip_fleck * 0.018f);
  const float ao_k = 0.52f + 0.48f * ao * (0.70f + 0.30f * ao);
  sp.albedo = clamp_v3(base * ao_k, 0.10f, 0.89f);

  // Tri-scale hand-troweled Kalkputz undulation + crisp Rauhfaser / quartz-sand mineral micro-grain relief.
  const float eps_f = 0.0024f;
  const float eps_c = 0.0042f;
  const float eps_b = 0.045f;
  const float gx = (vnoise3((hit.pos + sf.t * eps_f) * 210.0f, 2311u) - vnoise3((hit.pos - sf.t * eps_f) * 210.0f, 2311u)) * 0.082f +
                   (vnoise3((hit.pos + sf.t * eps_c) * 128.0f, 2203u) - vnoise3((hit.pos - sf.t * eps_c) * 128.0f, 2203u)) * 0.068f +
                   (vnoise3((hit.pos + sf.t * eps_b) * 3.6f, 2141u) - vnoise3((hit.pos - sf.t * eps_b) * 3.6f, 2141u)) * 0.048f;
  const float gy = (vnoise3((hit.pos + sf.b * eps_f) * 210.0f, 2311u) - vnoise3((hit.pos - sf.b * eps_f) * 210.0f, 2311u)) * 0.082f +
                   (vnoise3((hit.pos + sf.b * eps_c) * 128.0f, 2203u) - vnoise3((hit.pos - sf.b * eps_c) * 128.0f, 2203u)) * 0.068f +
                   (vnoise3((hit.pos + sf.b * eps_b) * 3.6f, 2141u) - vnoise3((hit.pos - sf.b * eps_b) * 3.6f, 2141u)) * 0.048f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);

  sp.roughness = std::clamp(0.87f + (stipple - 0.5f) * 0.075f - trowel * 0.035f + chip_fleck * 0.03f, 0.81f, 0.94f);
  sp.ior = 1.46f;
  sp.spec_weight = 0.16f;
  return sp;
}

// ============================================================================
// 242: Honed Bathroom Limestone/Travertine Tile & Stairwell Jura-Terrazzo
// ============================================================================
SurfaceProps eval_limestone_tile(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  // Detect shared German stairwell (`Treppenhaus` z < 0.05) & Wanddurchbruch hallway stone threshold (`u ~ 0.50`)
  // -> authentic honed German Jura-Terrazzo with angular multi-mineral marble & basalt aggregate flecks!
  const bool is_stairwell_terrazzo =
      (hit.pos.z < 0.05f) ||
      (u_uv > 0.485f && u_uv < 0.515f && hit.pos.y < 0.25f && hit.pos.z < 4.45f);
  if (is_stairwell_terrazzo) {
    // Subtle 1.20 m architectural brass/mortar expansion-joint hairline seams on landing slabs.
    constexpr float kSlabSize = 1.20f;
    const float lu_s = sf.u - std::floor(sf.u / kSlabSize) * kSlabSize;
    const float lv_s = sf.v - std::floor(sf.v / kSlabSize) * kSlabSize;
    const float de_s = std::min(std::min(lu_s, kSlabSize - lu_s), std::min(lv_s, kSlabSize - lv_s));
    const float joint = (std::fabs(n.y) > 0.6f) ? (1.0f - smoothstep01(0.0008f, 0.0022f, de_s)) : 0.0f;

    // Dual-scale crushed Jura marble / sandstone / basalt / quartz aggregate chips.
    const ChipCell2D coarse = voronoi_chip2(sf.u * 42.0f, sf.v * 42.0f, 3517u);
    const ChipCell2D medium = voronoi_chip2(sf.u * 96.0f + 13.7f, sf.v * 96.0f - 7.3f, 3613u);
    const float micro_quartz = vnoise2(sf.u * 340.0f, sf.v * 340.0f, 3709u);

    const float c_fill = (1.0f - smoothstep01(0.24f, 0.36f, coarse.d1)) * smoothstep01(0.03f, 0.14f, coarse.edge_dist);
    const float m_fill = (1.0f - smoothstep01(0.22f, 0.35f, medium.d1)) * smoothstep01(0.03f, 0.13f, medium.edge_dist) * (1.0f - c_fill);
    const float chip_mask = clamp01(c_fill + m_fill);
    const float cid = (c_fill >= m_fill) ? coarse.id : medium.id;
    const float cid2 = (c_fill >= m_fill) ? coarse.id2 : medium.id2;

    // Classic Bavarian/Hessian Jura-Terrazzo mineral chip palette.
    V3 chip_col{0.64f, 0.61f, 0.545f};  // Warm Jura cream calcite
    if (cid < 0.24f) {
      chip_col = lerp3({0.13f, 0.135f, 0.145f}, {0.22f, 0.225f, 0.235f}, cid2);  // Dark basalt / slate fleck
    } else if (cid < 0.48f) {
      chip_col = lerp3({0.56f, 0.47f, 0.34f}, {0.65f, 0.56f, 0.42f}, cid2);       // Warm Hessian ochre limestone
    } else if (cid < 0.72f) {
      chip_col = lerp3({0.33f, 0.335f, 0.33f}, {0.44f, 0.435f, 0.42f}, cid2);     // Cool dove granite chip
    } else if (cid < 0.84f) {
      chip_col = lerp3({0.50f, 0.35f, 0.28f}, {0.58f, 0.43f, 0.36f}, cid2);       // Subtle rose-terracotta porphyry
    } else {
      chip_col = lerp3({0.66f, 0.635f, 0.575f}, {0.74f, 0.715f, 0.655f}, cid2);   // Pale fossil calcite
    }

    const float binder_var = fbm2(sf.u * 4.2f, sf.v * 4.2f, 3821u);
    const V3 binder = lerp3({0.425f, 0.415f, 0.390f}, {0.515f, 0.500f, 0.468f}, binder_var) *
                      (0.95f + 0.10f * (micro_quartz - 0.5f));
    V3 ter = lerp3(binder, chip_col, chip_mask * 0.92f);
    ter = ter + V3{0.055f, 0.052f, 0.046f} * smoothstep01(0.84f, 0.96f, micro_quartz);
    const V3 joint_col{0.20f, 0.195f, 0.185f};
    ter = lerp3(ter, joint_col, joint * 0.90f);
    sp.albedo = clamp_v3(ter * (0.68f + 0.32f * ao), 0.05f, 0.84f);

    // Subtle ground-stone micro-bevel around harder aggregate chips + fine honed matrix grain.
    const float edge_rim = (1.0f - smoothstep01(0.02f, 0.11f, (c_fill >= m_fill) ? coarse.edge_dist : medium.edge_dist)) * chip_mask;
    const float gx = ((c_fill >= m_fill) ? coarse.gx : medium.gx) * edge_rim * 0.045f + (micro_quartz - 0.5f) * 0.018f;
    const float gy = ((c_fill >= m_fill) ? coarse.gy : medium.gy) * edge_rim * 0.045f - (micro_quartz - 0.5f) * 0.018f;
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx * (1.0f - joint), gy * (1.0f - joint));

    // Honed Jura-Terrazzo polish: polished marble chips (0.19..0.24) vs satin binder (0.26..0.32), matte 0.85 joint.
    const float ter_r = std::clamp(mixf(0.285f + (1.0f - binder_var) * 0.035f, 0.195f + 0.040f * cid2, chip_mask), 0.18f, 0.32f);
    sp.roughness = mixf(ter_r, 0.85f, joint);
    sp.ior = 1.54f;
    sp.spec_weight = mixf(0.64f, 0.10f, joint);
    sp.clearcoat_weight = (0.26f + 0.12f * chip_mask) * (1.0f - joint);
    sp.clearcoat_rough = 0.17f;
    return sp;
  }

  // Bathroom honed 60 x 60 cm architectural travertine/limestone tile (monolithic seamless slab when u_uv > 0.70).
  const bool is_vanity_slab = (u_uv > 0.70f);
  constexpr float kTileSize = 0.60f;
  const float fi = std::floor(sf.u / kTileSize);
  const float fj = std::floor(sf.v / kTileSize);
  const int ti = is_vanity_slab ? 0 : static_cast<int>(fi);
  const int tj = is_vanity_slab ? 0 : static_cast<int>(fj);
  const float lu = is_vanity_slab ? sf.u : (sf.u - fi * kTileSize);
  const float lv = is_vanity_slab ? sf.v : (sf.v - fj * kTileSize);

  // Crisp 2.6 mm recessed cementitious mortar grout lines with crevice micro-AO & tile shoulder bevel.
  float grout = 0.0f;
  float bev_u = 0.0f;
  float bev_v = 0.0f;
  float grout_ao = 1.0f;
  if (!is_vanity_slab) {
    const float du_lo = lu;
    const float du_hi = kTileSize - lu;
    const float dv_lo = lv;
    const float dv_hi = kTileSize - lv;
    const float du = std::min(du_lo, du_hi);
    const float dv = std::min(dv_lo, dv_hi);

    const float gr_u = 1.0f - smoothstep01(0.0007f, 0.0020f, du);
    const float gr_v = 1.0f - smoothstep01(0.0007f, 0.0020f, dv);
    grout = std::max(gr_u, gr_v);
    bev_u = (1.0f - smoothstep01(0.0011f, 0.0048f, du)) * ((du_lo < du_hi) ? -1.0f : 1.0f);
    bev_v = (1.0f - smoothstep01(0.0011f, 0.0048f, dv)) * ((dv_lo < dv_hi) ? -1.0f : 1.0f);
    // Crevice micro-AO darkening both the recessed grout trough and immediate chamfer lip.
    grout_ao = (1.0f - 0.30f * grout) * (1.0f - 0.14f * std::max(std::fabs(bev_u), std::fabs(bev_v)));
  }

  // Per-tile cut-stone seed & orientation so sedimentary travertine veins terminate cleanly at grout seams.
  const float h_tone = hash_i2(ti, tj, 3109u);
  const float h_ang  = is_vanity_slab ? 0.18f : (hash_i2(ti, tj, 3203u) * kTwoPi);
  const float h_ox   = hash_i2(ti, tj, 3307u) * 19.0f;
  const float h_oy   = hash_i2(ti, tj, 3407u) * 19.0f;
  const float h_rgh  = hash_i2(ti, tj, 3511u);

  const float ca = std::cos(h_ang);
  const float sa = std::sin(h_ang);
  const float ru = (lu * ca - lv * sa) * 4.4f + h_ox;
  const float rv = (lu * sa + lv * ca) * 4.4f + h_oy;

  const float strata_w = fbm2(ru * 1.45f, rv * 0.62f, 3607u);
  const float bed_n = fbm2(ru * 0.82f + strata_w * 1.25f, rv * 2.8f - strata_w * 0.58f, 3701u);
  const float vein_ridge = std::pow(clamp01(1.0f - std::fabs(fbm2(ru * 2.3f + bed_n * 1.5f, rv * 1.55f, 3803u) * 2.0f - 1.0f)), 5.2f);
  const float dark_stylolite = std::pow(clamp01(1.0f - std::fabs(fbm2(ru * 3.1f - strata_w, rv * 2.1f + 4.2f, 3863u) * 2.0f - 1.0f)), 7.5f);
  const float trav_pore = smoothstep01(0.74f, 0.92f, vnoise2(ru * 16.0f, rv * 5.5f, 3917u));
  const float mineral_speck = vnoise2(lu * 68.0f + h_ox, lv * 68.0f + h_oy, 3907u) - 0.5f;

  // Warm dove-grey honed limestone / Roman travertine palette with deep matte mortar grout contrast.
  const V3 stone_dark{0.375f, 0.365f, 0.342f};
  const V3 stone_lite{0.540f, 0.522f, 0.488f};
  const V3 calcite_vein{0.665f, 0.648f, 0.608f};
  const V3 stylolite_col{0.285f, 0.270f, 0.248f};
  const V3 grout_col{0.215f, 0.210f, 0.198f};

  V3 stone = lerp3(stone_dark, stone_lite, clamp01(bed_n * 0.66f + strata_w * 0.34f)) * (0.93f + 0.14f * h_tone);
  stone = lerp3(stone, calcite_vein, vein_ridge * 0.40f);
  stone = lerp3(stone, stylolite_col, clamp01(dark_stylolite * 0.48f + trav_pore * 0.22f));
  stone = stone * (1.0f + mineral_speck * 0.065f);
  const V3 final_col = lerp3(stone, grout_col, grout) * grout_ao;
  sp.albedo = clamp_v3(final_col * (0.70f + 0.30f * ao), 0.05f, 0.84f);

  // Honed travertine micro-pitting + crisp recessed grout bevel & mortar texture normal.
  const float gr_x = (vnoise2((lu + 0.004f) * 62.0f + h_ox, lv * 62.0f + h_oy, 3907u) -
                      vnoise2((lu - 0.004f) * 62.0f + h_ox, lv * 62.0f + h_oy, 3907u)) * 0.036f;
  const float gr_y = (vnoise2(lu * 62.0f + h_ox, (lv + 0.004f) * 62.0f + h_oy, 3907u) -
                      vnoise2(lu * 62.0f + h_ox, (lv - 0.004f) * 62.0f + h_oy, 3907u)) * 0.036f;
  const float grout_grit = (vnoise2(sf.u * 280.0f, sf.v * 280.0f, 3989u) - 0.5f) * 0.08f * grout;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b,
                                  bev_u * 0.34f + gr_x * (1.0f - grout) + grout_grit,
                                  bev_v * 0.34f + gr_y * (1.0f - grout) - grout_grit);

  // Soft honed ceramic/limestone specular sheen strictly in [0.18..0.32], recessed matte grout at 0.85!
  const float honed_r = std::clamp(
      0.215f + 0.058f * (1.0f - bed_n) + 0.042f * h_rgh + 0.035f * trav_pore - 0.032f * vein_ridge,
      0.18f, 0.32f);
  sp.roughness = mixf(honed_r, 0.85f, grout);
  sp.ior = 1.54f;
  sp.spec_weight = mixf(0.64f, 0.10f, grout);
  sp.clearcoat_weight = 0.28f * (1.0f - grout);
  sp.clearcoat_rough = 0.18f;
  return sp;
}

// ============================================================================
// 243: Artisanal Glazed Warm-White 7.5 x 22 cm Staggered Subway Ceramic Tiles
// ============================================================================
SurfaceProps eval_subway_wall_tile(const HitInfo& hit, const V3& n, float ao) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  constexpr float kTileW = 0.220f;
  constexpr float kTileH = 0.075f;
  const float row_f = std::floor(sf.v / kTileH);
  const int row_i = static_cast<int>(row_f);
  const float u_off = ((row_i & 1) != 0) ? (0.5f * kTileW) : 0.0f;
  const float col_f = std::floor((sf.u + u_off) / kTileW);
  const int col_i = static_cast<int>(col_f);

  const float lu = (sf.u + u_off) - col_f * kTileW;
  const float lv = sf.v - row_f * kTileH;

  // Recessed 2.2 mm matte mortar grout (crevice micro-AO + roughness 0.85) + cushioned ceramic glaze bevel.
  const float du_lo = lu;
  const float du_hi = kTileW - lu;
  const float dv_lo = lv;
  const float dv_hi = kTileH - lv;
  const float du = std::min(du_lo, du_hi);
  const float dv = std::min(dv_lo, dv_hi);

  const float gr_u = 1.0f - smoothstep01(0.0007f, 0.0019f, du);
  const float gr_v = 1.0f - smoothstep01(0.0007f, 0.0019f, dv);
  const float grout = std::max(gr_u, gr_v);

  const float cushion_u = (1.0f - smoothstep01(0.0010f, 0.0074f, du)) * ((du_lo < du_hi) ? -1.0f : 1.0f);
  const float cushion_v = (1.0f - smoothstep01(0.0010f, 0.0064f, dv)) * ((dv_lo < dv_hi) ? -1.0f : 1.0f);
  const float grout_ao = (1.0f - 0.30f * grout) * (1.0f - 0.12f * std::max(std::fabs(cushion_u), std::fabs(cushion_v)));

  const float h_tile = hash_i2(col_i, row_i, 4111u);
  const float h_glz  = hash_i2(col_i, row_i, 4217u);
  const float h_tilt = (hash_i2(col_i, row_i, 4327u) - 0.5f) * 0.018f;

  // Subtle handmade artisanal ceramic glaze ripple + tiny per-tile bedding variation catching window light.
  const float wave_x = std::cos(lu * 38.0f + h_glz * kTwoPi) * 0.020f + h_tilt;
  const float wave_y = std::cos(lv * 54.0f + h_tile * kTwoPi) * 0.020f - h_tilt * 0.8f;
  const float grout_grit = (vnoise2(sf.u * 290.0f, sf.v * 290.0f, 4409u) - 0.5f) * 0.075f * grout;
  sp.bump_n = safe_perturb_normal(
      n, sf.t, sf.b,
      cushion_u * 0.36f + wave_x * (1.0f - grout) + grout_grit,
      cushion_v * 0.36f + wave_y * (1.0f - grout) - grout_grit);

  const float glaze_pool = 1.0f - 0.035f * (1.0f - smoothstep01(0.004f, 0.018f, std::min(du, dv)));
  const V3 tile_col = lerp3({0.815f, 0.798f, 0.764f}, {0.882f, 0.868f, 0.838f}, h_tile) * glaze_pool;
  const V3 grout_col{0.275f, 0.270f, 0.258f};
  sp.albedo = clamp_v3(lerp3(tile_col, grout_col, grout) * grout_ao * (0.66f + 0.34f * ao), 0.07f, 0.92f);

  // Honed-gloss ceramic specular sheen (0.18..0.24) + matte cement grout at 0.85!
  sp.roughness = mixf(0.185f + (h_glz - 0.5f) * 0.036f, 0.85f, grout);
  sp.ior = 1.54f;
  sp.spec_weight = mixf(0.76f, 0.09f, grout);
  sp.clearcoat_weight = 0.78f * (1.0f - grout);
  sp.clearcoat_rough = 0.062f + 0.018f * h_glz;
  return sp;
}

// ============================================================================
// 244: Architectural Clear Glass, Tempered Shower Enclosure & Smoked Oven Glass
// ============================================================================
SurfaceProps eval_clear_arch_glass(const HitInfo& hit, const V3& n) noexcept {
  SurfaceProps sp{};
  sp.bump_n = n;
  const V3 p = hit.pos;

  // Built-in kitchen oven smoked dark ceramic glass door (clean low-variance specular, zero speckles).
  if (p.x > 9.18f && p.x < 9.24f && p.y > 0.20f && p.y < 0.66f && p.z > 1.80f && p.z < 2.36f) {
    const float dy = (p.y - 0.42f) / 0.18f;
    const float dz = (p.z - 2.08f) / 0.23f;
    const float rim_v = smoothstep01(0.55f, 1.05f, std::hypot(dy, dz));
    sp.cls = BsdfClass::DiffuseOpaque;
    sp.albedo = lerp3({0.020f, 0.022f, 0.025f}, {0.012f, 0.013f, 0.015f}, rim_v);
    sp.ior = 1.54f;
    sp.roughness = 0.14f;
    sp.spec_weight = 0.66f;
    sp.clearcoat_weight = 0.44f;
    sp.clearcoat_rough = 0.075f;
    return sp;
  }

  // Bathroom frameless 8 mm tempered shower glass panel & corner shelf with iron-oxide green edges.
  const bool is_shower_pane = (p.x > 8.68f && p.x < 8.85f && p.z > 6.28f && p.z < 7.38f && p.y < 2.20f);
  const bool is_shower_shelf = (p.x > 9.50f && p.x < 9.86f && p.z > 7.06f && p.z < 7.38f && p.y > 1.22f && p.y < 1.32f);
  if (is_shower_pane || is_shower_shelf) {
    const bool is_cut_edge = (is_shower_pane && std::fabs(n.x) < 0.55f) ||
                             (is_shower_shelf && std::fabs(n.y) < 0.55f);
    if (is_cut_edge) {
      // Polished 8 mm float-glass emerald/jade iron-oxide edge catchlight.
      sp.cls = BsdfClass::DiffuseOpaque;
      sp.albedo = {0.14f, 0.40f, 0.31f};
      sp.ior = 1.52f;
      sp.roughness = 0.055f;
      sp.spec_weight = 0.94f;
      sp.clearcoat_weight = 0.86f;
      sp.clearcoat_rough = 0.032f;
      return sp;
    }
    // Broad tempered shower face: subtle green-iron float tint + crisp edge-bevel halo & stronger Fresnel.
    float bevel_tint = 0.0f;
    if (is_shower_pane) {
      const float dz_front = std::fabs(p.z - 6.360f);
      const float dy_top = std::fabs(2.120f - p.y);
      bevel_tint = std::max(1.0f - smoothstep01(0.002f, 0.020f, dz_front),
                            1.0f - smoothstep01(0.002f, 0.020f, dy_top));
    }
    sp.cls = BsdfClass::DielectricEye;
    sp.albedo = lerp3({0.885f, 0.955f, 0.925f}, {0.42f, 0.72f, 0.60f}, bevel_tint * 0.65f);
    sp.ior = 1.52f;
    sp.roughness = 0.018f;
    sp.spec_weight = 1.0f;
    sp.clearcoat_weight = 1.0f;  // Dual-interface thick tempered glass Fresnel marker (`R0 = 0.082`)
    sp.transmission = 0.92f;
    return sp;
  }

  // Optically clear exterior window panes & table glassware.
  sp.cls = BsdfClass::DielectricEye;
  sp.albedo = {0.96f, 0.99f, 0.98f};
  sp.ior = 1.52f;
  sp.roughness = 0.022f;
  sp.spec_weight = 1.0f;
  sp.clearcoat_weight = 0.0f;
  sp.transmission = 0.96f;
  return sp;
}

// ============================================================================
// 245: True Crisp Architectural Silvered Mirror (metallic 0.96, rough 0.014)
// ============================================================================
SurfaceProps eval_silvered_mirror(const V3& n) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::MetalHardware;
  sp.albedo = {0.93f, 0.95f, 0.94f};
  sp.metallic = 0.96f;
  sp.roughness = 0.014f;
  sp.ior = 1.52f;
  sp.spec_weight = 1.0f;
  sp.bump_n = n;
  return sp;
}

// ============================================================================
// 246: Woven Scandinavian Oatmeal / Ivory / Blush Linen, Sheer Curtains & Tissue
// ============================================================================
SurfaceProps eval_linen_fabric(const HitInfo& hit, const V3& n, const V3& wo, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::ClothCharlie;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  // Subtle embossed soft 2-ply bathroom tissue paper (`u_uv >= 0.91`).
  if (u_uv >= 0.91f) {
    const float dimple_u = std::sin(sf.u * 420.0f);
    const float dimple_v = std::sin(sf.v * 420.0f);
    const float emboss = dimple_u * dimple_v;
    const float fiber = vnoise3(hit.pos * 380.0f, 5483u) - 0.5f;
    sp.albedo = clamp_v3(V3{0.895f, 0.888f, 0.868f} * (0.97f + 0.032f * emboss + 0.04f * fiber) * (0.62f + 0.38f * ao),
                         0.12f, 0.93f);
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b,
                                    std::cos(sf.u * 420.0f) * dimple_v * 0.055f + fiber * 0.025f,
                                    dimple_u * std::cos(sf.v * 420.0f) * 0.055f - fiber * 0.025f);
    sp.roughness = 0.90f;
    sp.ior = 1.46f;
    sp.spec_weight = 0.09f;
    sp.sheen_weight = 0.54f;
    sp.sheen_tint = {0.96f, 0.95f, 0.93f};
    return sp;
  }

  // Preserve palette distinctions across sofa, blush throw pillows, ivory duvet & sheer curtains via u_uv.
  const V3 flax_stone{0.53f, 0.49f, 0.43f};
  const V3 oatmeal{0.70f, 0.655f, 0.580f};
  const V3 blush_linen{0.73f, 0.52f, 0.50f};
  const V3 warm_ivory{0.855f, 0.832f, 0.788f};

  V3 base_col = oatmeal;
  if (u_uv < 0.36f) {
    base_col = lerp3(flax_stone, oatmeal, smoothstep01(0.16f, 0.36f, u_uv));
  } else if (u_uv < 0.68f) {
    base_col = lerp3(oatmeal, blush_linen, smoothstep01(0.56f, 0.65f, u_uv));
  } else {
    base_col = lerp3(blush_linen, warm_ivory, smoothstep01(0.72f, 0.82f, u_uv));
  }

  // Detect pleated sheer linen curtains flanking exterior apartment windows (primary + East Twin Wing).
  const bool near_win_wall = (hit.pos.x < 0.42f || hit.pos.z < 0.42f ||
                              (hit.pos.x > 9.52f && hit.pos.x < 10.10f) || hit.pos.x > 16.75f);
  const bool is_sheer_curtain = (u_uv >= 0.82f && u_uv <= 0.875f && std::fabs(n.y) < 0.50f && near_win_wall);

  // Tactile interlaced plain-weave warp/weft linen + organic Belgian-flax slubs & boucle nubs.
  const float kFreq = 1220.0f;
  const float su = sf.u * kFreq;
  const float sv = sf.v * kFreq;
  const float warp_s = std::sin(su);
  const float weft_s = std::sin(sv);
  const float over_under = warp_s * weft_s;
  const float slub_u = vnoise2(sf.u * 15.0f, sf.v * 155.0f, 5101u) - 0.5f;
  const float slub_v = vnoise2(sf.u * 155.0f, sf.v * 15.0f, 5209u) - 0.5f;
  const float yarn_cross = vnoise2(sf.u * 310.0f, sf.v * 310.0f, 5261u) - 0.5f;
  const float boucle = vnoise3(hit.pos * 195.0f, 5303u) - 0.5f;
  const float macro_fold = fbm3(hit.pos * 4.1f, 5407u) - 0.5f;

  // Fine micro-cavity shading in the interstices between warp & weft yarns.
  const float yarn_gap = 1.0f - 0.085f * (1.0f - std::fabs(over_under));
  const float ortho_weave = over_under * 0.064f + yarn_cross * 0.086f;
  const float thread_mod = yarn_gap * (1.0f + ortho_weave + (slub_u + slub_v) * 0.125f + boucle * 0.078f + macro_fold * 0.072f);

  if (is_sheer_curtain) {
    const float ndv = clamp01(std::fabs(dot3(n, wo)));
    const float sheer_rim = std::pow(1.0f - ndv, 1.75f);
    const V3 sheer_ivory = V3{0.900f, 0.876f, 0.822f} * thread_mod + V3{0.095f, 0.086f, 0.068f} * sheer_rim;
    sp.albedo = clamp_v3(sheer_ivory * (0.68f + 0.32f * ao), 0.14f, 0.94f);
    sp.roughness = std::clamp(0.80f + boucle * 0.05f, 0.74f, 0.86f);
    sp.sheen_weight = 0.92f;
    sp.sheen_tint = {1.00f, 0.97f, 0.90f};
  } else {
    sp.albedo = clamp_v3(base_col * thread_mod * (0.52f + 0.48f * ao), 0.05f, 0.92f);
    sp.roughness = std::clamp(0.86f + boucle * 0.06f, 0.80f, 0.93f);
    sp.sheen_weight = 0.72f;
    sp.sheen_tint = lerp3(base_col, {0.97f, 0.95f, 0.91f}, 0.60f);
  }

  const float gx = std::cos(su) * (0.065f + 0.055f * weft_s) + slub_u * 0.105f + yarn_cross * 0.068f;
  const float gy = std::cos(sv) * (0.065f + 0.055f * warp_s) + slub_v * 0.105f - yarn_cross * 0.068f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);

  sp.ior = 1.48f;
  sp.spec_weight = 0.12f;
  return sp;
}

// ============================================================================
// 247: Looped-Pile Woven Wool / Jute Rug & Plush Cotton Terry Bath Towel
// ============================================================================
SurfaceProps eval_woven_rug_towel(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::ClothCharlie;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  const bool is_towel = (std::fabs(n.y) < 0.62f) || (u_uv > 0.72f);
  if (is_towel) {
    // Plush organic tufted cotton terry bath towel & chunky cable-knit throw blanket.
    const V3 towel_base = (u_uv > 0.84f) ? V3{0.835f, 0.805f, 0.752f}
                        : ((u_uv < 0.35f) ? V3{0.555f, 0.618f, 0.585f} : V3{0.765f, 0.732f, 0.678f});
    const float rib_ph = sf.u * 310.0f;
    const float rib = 0.5f + 0.5f * std::sin(rib_ph);
    const float tuft_lo = vnoise3(hit.pos * 240.0f, 6047u) - 0.5f;
    const float loop = vnoise3(hit.pos * 510.0f, 6101u) - 0.5f;
    const float fine_loop = vnoise3(hit.pos * 1020.0f, 6203u) - 0.5f;
    const float loop_ao = 0.90f + 0.14f * smoothstep01(-0.35f, 0.40f, loop + tuft_lo * 0.6f);
    sp.albedo = clamp_v3(towel_base * loop_ao * (0.94f + 0.095f * rib + 0.085f * fine_loop) * (0.54f + 0.46f * ao),
                         0.07f, 0.90f);

    const float gx = std::cos(rib_ph) * 0.125f + loop * 0.115f + tuft_lo * 0.075f;
    const float gy = fine_loop * 0.125f + (vnoise3(hit.pos * 510.0f + V3{2.3f, 1.7f, 4.1f}, 6151u) - 0.5f) * 0.110f;
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);
    sp.roughness = 0.92f;
    sp.sheen_weight = 0.78f;
    sp.sheen_tint = lerp3(towel_base, {0.98f, 0.965f, 0.935f}, 0.58f);
  } else {
    // Scandinavian looped-pile braided wool/jute area rug.
    const float braid_row = std::floor(sf.v * 74.0f);
    const float braid_sign = ((static_cast<int>(braid_row) & 1) != 0) ? 1.0f : -1.0f;
    const float braid_ph = sf.u * 148.0f + braid_sign * sf.v * 214.0f;
    const float rib_ph = sf.v * 74.0f * kTwoPi;
    const float braid = 0.5f + 0.5f * std::sin(braid_ph);
    const float rib = 0.5f + 0.5f * std::sin(rib_ph);
    const float wool_pile = vnoise2(sf.u * 260.0f, sf.v * 260.0f, 6301u) - 0.5f;
    const float jute_fleck = smoothstep01(0.70f, 0.91f, vnoise2(sf.u * 40.0f, sf.v * 116.0f, 6421u));

    const V3 wool_cream{0.635f, 0.585f, 0.505f};
    const V3 jute_warm{0.395f, 0.328f, 0.242f};
    V3 rug = lerp3(wool_cream, jute_warm, clamp01(0.35f * (1.0f - braid) + 0.46f * jute_fleck));
    rug = rug * (0.87f + 0.20f * rib + 0.12f * wool_pile);
    sp.albedo = clamp_v3(rug * (0.48f + 0.52f * ao), 0.055f, 0.84f);

    const float gx = std::cos(braid_ph) * 0.165f + wool_pile * 0.105f;
    const float gy = std::cos(rib_ph) * 0.180f + braid_sign * std::cos(braid_ph) * 0.090f;
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);
    sp.roughness = 0.91f;
    sp.sheen_weight = 0.68f;
    sp.sheen_tint = lerp3(wool_cream, {0.95f, 0.92f, 0.86f}, 0.48f);
  }

  sp.ior = 1.46f;
  sp.spec_weight = 0.08f;
  return sp;
}

// ============================================================================
// 248: Sanitary White Glazed Porcelain & Artisan Speckled Stoneware Ceramic
// ============================================================================
SurfaceProps eval_glazed_porcelain(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  const float glaze_ripple = (vnoise3(hit.pos * 22.0f, 7103u) - 0.5f) * 0.010f;
  if (u_uv < 0.89f) {
    // Handmade speckled stoneware mugs, breakfast bowls, bud vases & toothbrush tumbler.
    const float throw_ring = std::sin(hit.pos.y * 420.0f) * 0.012f;
    const float speck_n = vnoise3(hit.pos * 260.0f, 7211u);
    const float iron_speck = smoothstep01(0.84f, 0.95f, speck_n);
    const V3 cream_glaze = (u_uv < 0.50f) ? V3{0.66f, 0.68f, 0.65f}
                                          : lerp3({0.785f, 0.752f, 0.695f}, {0.865f, 0.842f, 0.798f}, clamp01((u_uv - 0.68f) / 0.21f));
    const V3 speck_col{0.24f, 0.19f, 0.14f};
    const V3 body = lerp3(cream_glaze, speck_col, iron_speck * 0.68f) * (1.0f + glaze_ripple + throw_ring * 0.4f);
    sp.albedo = clamp_v3(body * (0.74f + 0.26f * ao), 0.16f, 0.92f);
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, glaze_ripple * 0.8f, std::cos(hit.pos.y * 420.0f) * 0.016f);
    sp.roughness = std::clamp(0.145f + iron_speck * 0.18f, 0.13f, 0.34f);
    sp.ior = 1.54f;
    sp.spec_weight = 0.74f;
    sp.clearcoat_weight = 0.68f * (1.0f - 0.45f * iron_speck);
    sp.clearcoat_rough = 0.085f;
    return sp;
  }

  sp.albedo = clamp_v3(V3{0.89f, 0.896f, 0.886f} * (0.78f + 0.22f * ao) * (1.0f + glaze_ripple), 0.20f, 0.94f);
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, glaze_ripple * 0.5f, glaze_ripple * 0.5f);

  sp.roughness = 0.092f;
  sp.ior = 1.54f;
  sp.spec_weight = 0.84f;
  sp.clearcoat_weight = 0.84f;
  sp.clearcoat_rough = 0.058f;
  return sp;
}

// ============================================================================
// 249: Brushed Stainless Steel / Polished Sanitary Chrome / Satin Brass Hardware
// ============================================================================
SurfaceProps eval_brushed_chrome_brass(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::MetalHardware;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  // Fine belt-brushed metallic micro-grooves running along `sf.t` (`u`), with subtle rolling grain bands.
  const float brush_a = vnoise2(sf.u * 14.0f, sf.v * 620.0f, 8101u);
  const float brush_b = vnoise2(sf.u * 34.0f, sf.v * 1380.0f, 8209u);
  const float brush = brush_a * 0.60f + brush_b * 0.40f;
  const float roll_band = std::sin(sf.v * 20.0f + brush_a * 1.5f) * 0.032f;

  V3 metal_col{0.745f, 0.768f, 0.794f};  // Brushed architectural stainless steel (intercoms, fridge, handles)
  float base_r = 0.205f;
  float aniso = 0.74f;
  float brush_contrast = 0.115f;
  if (u_uv < 0.35f) {
    // Warm architectural satin brushed brass (door levers, towel ring, cabinet edge pulls, lamp collars).
    metal_col = {0.865f, 0.672f, 0.318f};
    base_r = 0.215f;
    aniso = 0.66f;
    brush_contrast = 0.105f;
  } else if (u_uv >= 0.72f) {
    // Crisp sanitary polished chrome (faucets, rain showerhead, shower hinges/clamps, TP fixture, flush).
    metal_col = {0.905f, 0.922f, 0.942f};
    base_r = 0.108f;
    aniso = 0.20f;
    brush_contrast = 0.042f;
  }

  sp.albedo = clamp_v3(metal_col * (0.95f + brush_contrast * (brush - 0.5f) + roll_band) * (0.76f + 0.24f * ao),
                       0.22f, 0.97f);
  sp.metallic = 0.96f;
  sp.roughness = std::clamp(base_r + (brush - 0.5f) * ((u_uv >= 0.72f) ? 0.030f : 0.062f), 0.085f, 0.29f);
  sp.ior = 2.35f;
  sp.spec_weight = 1.0f;
  // Align GGX stretch axis (`sp.tangent = sf.b`) perpendicular to brushed grooves for authentic brushed-metal sheen!
  sp.tangent = sf.b;
  sp.anisotropy = aniso;

  const float bump_s = (u_uv >= 0.72f) ? 0.006f : 0.026f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, roll_band * 0.20f, (brush - 0.5f) * bump_s);
  return sp;
}

// ============================================================================
// 250: Smooth Powder-Coated Charcoal Metal, Curtain Rods, Induction Glass, TV
// ============================================================================
SurfaceProps eval_dark_anodized_metal(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  if (u_uv >= 0.78f) {
    // Smooth glossy obsidian induction cooktop glass / off OLED TV screen (zero firefly speckle variance).
    sp.albedo = {0.032f, 0.035f, 0.039f};
    sp.metallic = 0.06f;
    sp.roughness = 0.18f;
    sp.ior = 1.56f;
    sp.spec_weight = 0.68f;
    sp.clearcoat_weight = 0.34f;
    sp.clearcoat_rough = 0.14f;
    sp.bump_n = n;
    return sp;
  }

  // Smooth matte powder-coated charcoal aluminum / appliance frame (low-variance satin finish).
  const float grain = vnoise3(hit.pos * 85.0f, 9103u) - 0.5f;
  const float macro = fbm3(hit.pos * 5.5f, 9209u) - 0.5f;
  const V3 charcoal{0.044f, 0.046f, 0.050f};
  sp.albedo = clamp_v3(charcoal * (1.0f + macro * 0.08f + grain * 0.04f) * (0.78f + 0.22f * ao), 0.015f, 0.14f);
  sp.metallic = 0.30f;
  sp.roughness = std::clamp(0.36f + grain * 0.035f + macro * 0.025f, 0.32f, 0.42f);
  sp.ior = 1.56f;
  sp.spec_weight = 0.48f;
  sp.clearcoat_weight = 0.08f;
  sp.clearcoat_rough = 0.28f;

  const float gx = (vnoise3((hit.pos + sf.t * 0.004f) * 85.0f, 9103u) - vnoise3((hit.pos - sf.t * 0.004f) * 85.0f, 9103u)) * 0.006f;
  const float gy = (vnoise3((hit.pos + sf.b * 0.004f) * 85.0f, 9103u) - vnoise3((hit.pos - sf.b * 0.004f) * 85.0f, 9103u)) * 0.006f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);
  return sp;
}

// ============================================================================
// 251: Warm 2700K Emissive Practical Lighting (Lamps, Mirror Halo, Under-Cab)
// ============================================================================
SurfaceProps eval_warm_practical_lamp(const HitInfo& hit, const V3& n, float u_uv, float v_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  const float weave = (vnoise2(sf.u * 260.0f, sf.v * 260.0f, 10103u) - 0.5f) * 0.05f;
  sp.albedo = clamp_v3(V3{0.92f, 0.87f, 0.78f} * (1.0f + weave), 0.75f, 0.96f);
  sp.bump_n = n;
  sp.roughness = 0.65f;
  sp.ior = 1.45f;
  sp.spec_weight = 0.18f;

  if (u_uv > 0.82f) {
    // Crisp warm-white 2900K bathroom mirror halo & kitchen under-cabinet LED strips (~1.6x luminous fill).
    sp.emissive = {6.56f, 4.72f, 2.85f};
  } else {
    // Warm 2700K linen lampshade with organic internal incandescent bulb gradient (~1.6x luminous fill).
    const float v_clamped = clamp01(v_uv);
    const float bulb_heart = 0.88f + 0.24f * std::exp(-std::pow((v_clamped - 0.48f) / 0.34f, 2.0f));
    sp.emissive = V3{6.08f, 4.08f, 2.32f} * bulb_heart * (1.0f + weave * 0.45f);
  }
  return sp;
}

// ============================================================================
// 252: Oiled European Oak/Beech Furniture Joinery & Organic Potting Soil
// ============================================================================
SurfaceProps eval_turned_oak_wood(const HitInfo& hit, const V3& n, const V3& wo, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  const bool is_soil = (u_uv < 0.12f);
  if (is_soil) {
    // Rich damp organic potting soil & dark pine-bark humus with coarse mineral clod bump.
    const float clod_a = fbm3(hit.pos * 64.0f, 11503u);
    const float clod_b = vnoise3(hit.pos * 195.0f, 11617u);
    const float perlite = smoothstep01(0.88f, 0.96f, vnoise3(hit.pos * 240.0f + V3{3.1f, 1.7f, 2.9f}, 11701u));
    V3 humus = lerp3({0.044f, 0.030f, 0.019f}, {0.115f, 0.078f, 0.050f}, clod_a * 0.65f + clod_b * 0.35f);
    humus = lerp3(humus, {0.58f, 0.56f, 0.51f}, perlite * 0.45f);
    sp.albedo = clamp_v3(humus * (0.56f + 0.44f * ao), 0.015f, 0.55f);
    const float eps = 0.0022f;
    const float gx = (vnoise3((hit.pos + sf.t * eps) * 145.0f, 11617u) - vnoise3((hit.pos - sf.t * eps) * 145.0f, 11617u)) * 0.24f;
    const float gy = (vnoise3((hit.pos + sf.b * eps) * 145.0f, 11617u) - vnoise3((hit.pos - sf.b * eps) * 145.0f, 11617u)) * 0.24f;
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);
    sp.roughness = std::clamp(0.91f + (0.5f - clod_b) * 0.06f, 0.85f, 0.96f);
    sp.ior = 1.46f;
    sp.spec_weight = 0.08f;
    return sp;
  }

  // Continuous 3D grain aligned to fiber tangent or long horizontal axis (ZERO floor-plank seams!).
  V3 grain_axis = sf.t;
  if (len3(hit.fiber) > 0.5f) {
    const V3 proj = hit.fiber - n * dot3(hit.fiber, n);
    if (len3(proj) > 0.25f) grain_axis = norm3(proj);
  }
  const V3 cross_axis = norm3(cross3(n, grain_axis));

  const float along = dot3(hit.pos, grain_axis);
  const float across = dot3(hit.pos, cross_axis);
  const float depth = dot3(hit.pos, n);

  const float warp = (fbm3(hit.pos * 2.8f, 11113u) - 0.5f) * 0.045f;
  const float ring_r = std::hypot(across + warp, depth * 0.85f + warp * 0.7f) * 44.0f +
                       fbm3({along * 1.15f, across * 5.2f, depth * 5.2f}, 11213u) * 1.20f;
  const float ring_f = ring_r - std::floor(ring_r);
  const float ring = smoothstep01(0.55f, 0.92f, ring_f) * (1.0f - smoothstep01(0.92f, 1.00f, ring_f) * 0.60f);

  // Fine continuous longitudinal oak/beech vessels, open pores & quarter-sawn medullary rays.
  const float fib_a = vnoise3({along * 18.0f, across * 280.0f, depth * 280.0f}, 11311u);
  const float fib_b = vnoise3({along * 48.0f, across * 560.0f, depth * 560.0f}, 11411u);
  const float pore = smoothstep01(0.70f, 0.92f, fib_a) * 0.70f + smoothstep01(0.68f, 0.92f, fib_b) * 0.30f;
  const float ndv = clamp01(std::fabs(dot3(n, wo)));
  const float med_ray = smoothstep01(0.68f, 0.88f, vnoise3({along * 52.0f, across * 28.0f, depth * 28.0f}, 11489u)) *
                        (0.055f + 0.050f * std::pow(1.0f - ndv, 1.3f));

  // Natural oiled European beech/oak furniture palette (warm satin depth, zero plastic flatness).
  V3 early_w{0.482f, 0.336f, 0.184f};
  V3 late_w{0.302f, 0.192f, 0.096f};
  if (u_uv > 0.68f) {
    // Pale turned European beech (gymnastics rings, ballet barre, Swedish wall rungs).
    early_w = {0.562f, 0.422f, 0.258f};
    late_w  = {0.398f, 0.275f, 0.150f};
  } else if (u_uv < 0.30f) {
    // Deeper warm smoked/oiled oak accent (wanddurchbruch casing, stool, walnut handles).
    early_w = {0.358f, 0.234f, 0.122f};
    late_w  = {0.205f, 0.128f, 0.062f};
  }

  V3 wood = lerp3(early_w, late_w, clamp01(ring * 0.68f + (fib_a - 0.5f) * 0.26f));
  wood = lerp3(wood, late_w * 0.64f, clamp01(pore) * 0.38f);
  wood = wood + V3{0.070f, 0.055f, 0.034f} * med_ray;
  sp.albedo = clamp_v3(wood * (0.60f + 0.40f * ao), 0.025f, 0.78f);

  const float gx = (vnoise3({(along + 0.002f) * 44.0f, across * 480.0f, depth * 480.0f}, 11411u) - fib_b) * 0.020f;
  const float gy = (vnoise3({along * 44.0f, (across + 0.001f) * 480.0f, depth * 480.0f}, 11411u) - fib_b) * 0.054f +
                   std::cos(ring_r * kTwoPi) * 0.018f;
  sp.bump_n = safe_perturb_normal(n, grain_axis, cross_axis, gx, gy);

  // Warm satin-oil anisotropic roughness strictly in [0.28..0.44].
  sp.roughness = std::clamp(0.305f + pore * 0.105f - ring * 0.022f - med_ray * 0.03f, 0.28f, 0.44f);
  sp.ior = 1.50f;
  sp.spec_weight = 0.56f;
  sp.clearcoat_weight = 0.28f;
  sp.clearcoat_rough = 0.19f;
  sp.tangent = cross_axis;
  sp.anisotropy = 0.30f;
  return sp;
}

// ============================================================================
// 253: Rich Deep-Emerald Translucent Monstera / Ficus Botanical Foliage
// ============================================================================
SurfaceProps eval_botanical_leaf(const HitInfo& hit, const V3& n, const V3& wo, float ao, float u_uv, float v_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::ClothCharlie;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  if (u_uv >= 2.0f) {
    // Velvety exterior window-box German geranium & balcony lavender blossoms.
    const float gt = clamp01(u_uv - 2.0f);
    const float pn = vnoise3(hit.pos * 48.0f, 12101u) - 0.5f;
    V3 petal = (gt < 0.55f)
                   ? lerp3({0.56f, 0.042f, 0.062f}, {0.78f, 0.115f, 0.125f}, gt / 0.55f)
                   : lerp3({0.78f, 0.115f, 0.125f}, {0.62f, 0.44f, 0.72f}, (gt - 0.55f) / 0.45f);
    sp.albedo = clamp_v3(petal * (0.94f + 0.14f * pn) * (0.72f + 0.28f * ao), 0.03f, 0.88f);
    sp.bump_n = n;
    sp.roughness = 0.58f;
    sp.ior = 1.46f;
    sp.spec_weight = 0.26f;
    sp.sheen_weight = 0.62f;
    sp.sheen_tint = lerp3(petal, {0.98f, 0.86f, 0.90f}, 0.45f);
    return sp;
  }

  const float patch = fbm3(hit.pos * 6.5f, 12101u);
  const float fine_cell = vnoise3(hit.pos * 195.0f, 12203u) - 0.5f;

  // Pinnate Monstera/Ficus central midrib + angled herring-bone lateral venation + fine sub-veins.
  const float leaf_cell_u = std::fmod(std::fabs(sf.u) * 5.6f + 0.5f, 1.0f) - 0.5f;
  const float leaf_v = sf.v * 5.6f;
  const float rib_d = std::fabs(leaf_cell_u + (patch - 0.5f) * 0.08f);
  const float midrib = std::exp(-rib_d * rib_d * 520.0f);
  const float lat_ph = (rib_d * 8.8f - leaf_v * 3.9f + (patch - 0.5f) * 0.45f) * kTwoPi;
  const float lat_vein = std::pow(0.5f + 0.5f * std::cos(lat_ph), 6.0f) * (1.0f - smoothstep01(0.36f, 0.50f, rib_d));
  const float sub_vein = std::pow(0.5f + 0.5f * std::sin(lat_ph * 2.2f + leaf_v * 9.0f), 8.0f) * 0.28f;
  const float vein_mask = clamp01(std::max(midrib * 0.92f, std::max(lat_vein * 0.72f, sub_vein)));

  // Deep forest-emerald core foliage (`u_uv < 0.25`) to sunlit waxy Monstera/Ficus chlorophyll & young shoots.
  const float tip_thin = smoothstep01(0.25f, 0.95f, clamp01(v_uv));
  const float young_leaf = clamp01(0.32f * patch + 0.52f * clamp01(u_uv) + 0.16f * tip_thin);
  const V3 deep_emerald = (u_uv < 0.25f) ? V3{0.020f, 0.084f, 0.020f} : V3{0.036f, 0.142f, 0.034f};
  const V3 rich_emerald{0.084f, 0.242f, 0.056f};
  const V3 vein_green{0.145f, 0.312f, 0.070f};

  V3 leaf = lerp3(deep_emerald, rich_emerald, young_leaf);
  leaf = lerp3(leaf, vein_green, vein_mask * 0.38f);
  leaf = leaf * (1.0f + fine_cell * 0.075f);

  // Physically calibrated backlit chlorophyll green-gold translucency at thin leaf tips & grazing angles.
  const float ndv = clamp01(std::fabs(dot3(n, wo)));
  const float rim_trans = std::pow(1.0f - ndv, 1.75f);
  const float sun_dapple = smoothstep01(0.32f, 0.85f, patch) * clamp01(n.y * 0.5f + 0.5f);
  const float trans_k = (0.65f + 0.35f * tip_thin) * (1.0f - 0.50f * midrib);
  leaf = leaf + V3{0.078f, 0.148f, 0.020f} * trans_k * (rim_trans * 0.52f + sun_dapple * 0.28f * clamp01(u_uv));
  sp.albedo = clamp_v3(leaf * (0.60f + 0.40f * ao), 0.014f, 0.50f);

  // Tactile vein ridge & cellular cuticle normal relief.
  const float gx = std::sin(lat_ph) * 0.076f + fine_cell * 0.022f;
  const float gy = (0.0f - std::sin(lat_ph)) * 0.054f + fine_cell * 0.022f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);

  // Waxy cuticular sheen + backlit translucent green-gold Charlie grazing glow.
  sp.roughness = std::clamp(0.245f + vein_mask * 0.085f - fine_cell * 0.02f, 0.22f, 0.36f);
  sp.ior = 1.49f;
  sp.spec_weight = 0.66f;
  sp.clearcoat_weight = 0.62f * (1.0f - 0.35f * vein_mask);
  sp.clearcoat_rough = 0.115f;
  sp.sheen_weight = 0.64f;
  sp.sheen_tint = {0.32f, 0.60f, 0.105f};
  return sp;
}

// ============================================================================
// 254: Matte Pebbled Gymnastics Mat Vinyl & Soft Blush-Rose Anti-Burst Rubber
// ============================================================================
SurfaceProps eval_pebbled_gym_vinyl(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  // Distinguish matte gymnastics mat vinyl (slate-blue / charcoal) vs soft blush-rose anti-burst rubber via u_uv.
  V3 base_col{0.20f, 0.34f, 0.47f};  // Scandinavian dusty slate-blue gym crash mat vinyl
  if (u_uv >= 0.58f) {
    // Soft blush-rose anti-burst Swiss gym ball / studio band rubber.
    base_col = {0.74f, 0.365f, 0.405f};
  } else if (u_uv >= 0.26f && u_uv <= 0.44f) {
    // Matte charcoal-slate studio mat / yoga block vinyl.
    base_col = {0.23f, 0.255f, 0.285f};
  }

  // Crisp dual-scale micro-pebble vinyl/rubber grain (finite-difference normal relief).
  const V3 p_peb = hit.pos * 340.0f;
  const float peb_a = vnoise3(p_peb, 13103u);
  const float peb_b = vnoise3(hit.pos * 680.0f + V3{3.7f, 1.9f, 5.3f}, 13217u);
  const float pebble = std::sqrt(clamp01(peb_a * 0.72f + peb_b * 0.28f));

  const float eps = 0.0011f;
  const float gx = (vnoise3((hit.pos + sf.t * eps) * 340.0f, 13103u) - vnoise3((hit.pos - sf.t * eps) * 340.0f, 13103u)) * 0.095f;
  const float gy = (vnoise3((hit.pos + sf.b * eps) * 340.0f, 13103u) - vnoise3((hit.pos - sf.b * eps) * 340.0f, 13103u)) * 0.095f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);

  sp.albedo = clamp_v3(base_col * (0.94f + 0.11f * pebble) * (0.68f + 0.32f * ao), 0.04f, 0.88f);
  sp.roughness = std::clamp(0.44f + (0.65f - pebble) * 0.07f, 0.40f, 0.50f);
  sp.ior = 1.49f;
  sp.spec_weight = 0.46f;
  sp.clearcoat_weight = 0.10f;
  sp.clearcoat_rough = 0.34f;
  return sp;
}

}  // namespace

SurfaceProps eval_pt_apartment_material(const HitInfo& hit, const V3& wo) noexcept {
  using namespace pt_apt_mat;
  const V3 n = norm3(hit.n_shade);
  const float ao = sanitize_ao(hit.ao);
  const float u_uv = sanitize_uv(hit.u_uv);
  const float v_uv = sanitize_uv(hit.v_uv);

  switch (hit.mat_id) {
    case kOakParquetFloor:    return eval_oak_parquet_floor(hit, n, wo, ao);
    case kWallPlasterFine:    return eval_wall_plaster_fine(hit, n, ao, u_uv);
    case kLimestoneTile:      return eval_limestone_tile(hit, n, ao, u_uv);
    case kSubwayWallTile:     return eval_subway_wall_tile(hit, n, ao);
    case kClearArchGlass:     return eval_clear_arch_glass(hit, n);
    case kSilveredMirror:     return eval_silvered_mirror(n);
    case kLinenFabric:        return eval_linen_fabric(hit, n, wo, ao, u_uv);
    case kWovenRugTowel:      return eval_woven_rug_towel(hit, n, ao, u_uv);
    case kGlazedPorcelain:    return eval_glazed_porcelain(hit, n, ao, u_uv);
    case kBrushedChromeBrass: return eval_brushed_chrome_brass(hit, n, ao, u_uv);
    case kDarkAnodizedMetal:  return eval_dark_anodized_metal(hit, n, ao, u_uv);
    case kWarmPracticalLamp:  return eval_warm_practical_lamp(hit, n, u_uv, v_uv);
    case kTurnedOakWood:      return eval_turned_oak_wood(hit, n, wo, ao, u_uv);
    case kBotanicalLeaf:      return eval_botanical_leaf(hit, n, wo, ao, u_uv, v_uv);
    case kPebbledGymVinyl:    return eval_pebbled_gym_vinyl(hit, n, ao, u_uv);
    default: {
      SurfaceProps sp{};
      sp.cls = BsdfClass::DiffuseOpaque;
      sp.albedo = {0.5f, 0.5f, 0.5f};
      sp.roughness = 0.70f;
      sp.bump_n = n;
      return sp;
    }
  }
}

V3 eval_pt_arch_glass_direct(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    const V3& wi) noexcept {
  if (!hit.front_face) return {0.0f, 0.0f, 0.0f};
  const V3 n = (dot3(sp.bump_n, wo) >= 0.0f) ? sp.bump_n : neg3(sp.bump_n);
  const float ndl = dot3(n, wi);
  if (ndl <= 0.0f) return {0.0f, 0.0f, 0.0f};
  const float ndv = std::max(1e-4f, dot3(n, wo));
  const V3 h = norm3(wo + wi);
  const float ndh = std::max(0.0f, dot3(n, h));
  const float vdh = std::max(0.0f, dot3(wo, h));
  const float m = clamp01(1.0f - vdh);
  const float m2 = m * m;
  const float f0 = (sp.clearcoat_weight > 0.5f) ? 0.082f : 0.042f;
  const float fmax = (sp.clearcoat_weight > 0.5f) ? 0.78f : 0.66f;
  const float f_thin = std::min(fmax, f0 + (1.0f - f0) * (m2 * m2 * m));
  const float r_eff = std::max(0.018f, sp.roughness);
  const float a = std::max(0.002f, r_eff * r_eff);
  const float a2 = a * a;
  const float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
  const float d_ggx = a2 / std::max(1e-7f, kPi * denom * denom);
  const float gv = ndl * std::sqrt(a2 + (1.0f - a2) * ndv * ndv);
  const float gl = ndv * std::sqrt(a2 + (1.0f - a2) * ndl * ndl);
  const float g_vis = 0.5f / std::max(1e-6f, gv + gl);
  const float s = f_thin * std::min(14.0f, d_ggx * g_vis) * ndl;
  return {s, s, s};
}

bool sample_pt_arch_glass_scatter(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    Rng& rng,
    V3& out_wi,
    V3& out_weight,
    bool& out_is_specular) noexcept {
  const V3 neg_wo = neg3(wo);
  if (!hit.front_face) {
    out_wi = neg_wo;
    out_weight = {1.0f, 1.0f, 1.0f};
    out_is_specular = true;
    return true;
  }
  const V3 n_ff = (dot3(sp.bump_n, wo) >= 0.0f) ? sp.bump_n : neg3(sp.bump_n);
  const V3 ng_ff = (dot3(hit.n_geom, wo) >= 0.0f) ? hit.n_geom : neg3(hit.n_geom);
  const float ndv = clamp01(std::fabs(dot3(n_ff, wo)));
  const float m = 1.0f - ndv;
  const float m2 = m * m;
  const float f0 = (sp.clearcoat_weight > 0.5f) ? 0.082f : 0.042f;
  const float fmax = (sp.clearcoat_weight > 0.5f) ? 0.78f : 0.66f;
  const float f_thin = std::min(fmax, f0 + (1.0f - f0) * (m2 * m2 * m));
  if (rng.next_f() < f_thin) {
    const V3 rd = norm3(reflect3(neg_wo, n_ff));
    const Onb ro = Onb::from_normal(rd);
    const float ang = kTwoPi * rng.next_f();
    const float r_eff = std::max(0.018f, sp.roughness);
    const float rad = r_eff * 0.45f * std::sqrt(rng.next_f());
    out_wi = norm3(rd + ro.t * (rad * std::cos(ang)) + ro.b * (rad * std::sin(ang)));
    if (dot3(out_wi, ng_ff) <= 0.01f) out_wi = (dot3(rd, ng_ff) > 0.01f) ? rd : ng_ff;
    out_weight = {1.0f, 1.0f, 1.0f};
    out_is_specular = true;
  } else {
    out_wi = neg_wo;
    out_weight = sp.albedo;
    out_is_specular = true;
  }
  return true;
}

bool sample_pt_mirror_scatter(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    Rng& rng,
    V3& out_wi,
    V3& out_weight) noexcept {
  const V3 n_ff = (dot3(sp.bump_n, wo) >= 0.0f) ? sp.bump_n : neg3(sp.bump_n);
  const V3 ng_ff = (dot3(hit.n_geom, wo) >= 0.0f) ? hit.n_geom : neg3(hit.n_geom);
  const float ndv = std::max(1e-4f, dot3(n_ff, wo));
  const V3 rd = norm3(reflect3(neg3(wo), n_ff));
  const Onb ro = Onb::from_normal(rd);
  const float ang = kTwoPi * rng.next_f();
  const float rad = sp.roughness * sp.roughness * 2.0f * std::sqrt(rng.next_f());
  out_wi = norm3(rd + ro.t * (rad * std::cos(ang)) + ro.b * (rad * std::sin(ang)));
  if (dot3(out_wi, ng_ff) <= 0.01f) out_wi = (dot3(rd, ng_ff) > 0.01f) ? rd : ng_ff;
  const float m = clamp01(1.0f - ndv);
  const float m5 = m * m * m * m * m;
  out_weight = sp.albedo + (V3{1.0f, 1.0f, 1.0f} - sp.albedo) * m5;
  return true;
}

}  // namespace bs::render::pt_detail
