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
// 240: Scandinavian Wide-Plank Light Oak Parquet (0.18 m x 1.50 m, 2 mm V-groove)
// ============================================================================
SurfaceProps eval_oak_parquet_floor(const HitInfo& hit, const V3& n, float ao) noexcept {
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

  // Crisp 2.0 mm darkened beveled V-grooves between planks (half-width 1.0 mm + 2.8 mm micro-chamfer).
  const float dv_lo = v_m;
  const float dv_hi = kPlankW - v_m;
  const float dv_edge = std::min(dv_lo, dv_hi);
  const float du_lo = u_m;
  const float du_hi = kPlankL - u_m;
  const float du_edge = std::min(du_lo, du_hi);

  const float groove_v = 1.0f - smoothstep01(0.0009f, 0.0024f, dv_edge);
  const float groove_u = 1.0f - smoothstep01(0.0008f, 0.0022f, du_edge);
  const float groove = std::max(groove_v, groove_u);

  const float bev_v = (1.0f - smoothstep01(0.0011f, 0.0054f, dv_edge)) * ((dv_lo < dv_hi) ? -1.0f : 1.0f);
  const float bev_u = (1.0f - smoothstep01(0.0010f, 0.0046f, du_edge)) * ((du_lo < du_hi) ? -1.0f : 1.0f);
  const float bev_ao = 1.0f - 0.24f * std::max(std::fabs(bev_v), std::fabs(bev_u));

  // Per-plank independent seeds so every board has unique grain, knots, honey warmth, and sheen.
  const float h_tone = hash_i2(col_i, row_i, 211u);
  const float h_warm = hash_i2(col_i, row_i, 307u);
  const float h_ox   = hash_i2(col_i, row_i, 409u) * 37.0f;
  const float h_oz   = hash_i2(col_i, row_i, 521u) * 29.0f;
  const float h_freq = 0.88f + 0.28f * hash_i2(col_i, row_i, 613u);
  const float h_rgh  = hash_i2(col_i, row_i, 733u);
  const float h_knot = hash_i2(col_i, row_i, 857u);

  // Optional subtle organic oak pin-knot (~30% of planks, realistic 1.5..2.2 cm elongated ellipse).
  float knot_bend = 0.0f;
  float knot_core = 0.0f;
  if (h_knot > 0.70f) {
    const float ku = (0.18f + 0.64f * hash_i2(col_i, row_i, 919u)) * kPlankL;
    const float kv = (0.24f + 0.52f * hash_i2(col_i, row_i, 977u)) * kPlankW;
    const float dx_k = (u_m - ku) * 3.8f;
    const float dz_k = (v_m - kv) * 18.0f;
    const float r2_k = dx_k * dx_k + dz_k * dz_k;
    knot_bend = std::exp(-r2_k * 1.35f) * 1.45f;
    knot_core = std::exp(-r2_k * 11.5f);
  }

  // Stretched directional Scandinavian quarter-sawn oak cathedral rings (zero isotropic blobs!).
  const float gx = u_m * 0.62f + h_ox;
  const float gz = v_m * 14.0f * h_freq + h_oz;
  const float flow_warp = (fbm2(gx * 1.15f, gz * 0.34f, 1103u) - 0.5f) * 0.92f;
  const float cat_arch = 0.22f * std::sin(u_m * (2.0f + 0.9f * h_tone) + h_ox);
  const float ring_coord = gz * 2.55f + flow_warp * 2.85f + cat_arch + knot_bend;
  const float ring_raw = 0.5f + 0.5f * std::sin(ring_coord * kTwoPi);
  const float latewood = std::pow(clamp01(ring_raw), 2.15f);

  // High-frequency fine longitudinal oak wood fibers, open vessel pores & faint medullary ray flecks.
  const float fiber_mid = vnoise2(u_m * 14.0f + h_ox * 1.7f, v_m * 240.0f + h_oz * 2.3f, 1217u);
  const float fiber_hi  = vnoise2(u_m * 38.0f + h_ox * 2.9f, v_m * 520.0f + h_oz * 3.1f, 1301u);
  const float open_pore = smoothstep01(0.72f, 0.93f, fiber_mid) * 0.72f + smoothstep01(0.68f, 0.91f, fiber_hi) * 0.28f;
  const float med_ray   = smoothstep01(0.71f, 0.89f, vnoise2(u_m * 46.0f + h_ox, v_m * 26.0f + h_oz, 1409u)) * 0.075f;

  // European oiled oak parquet palette with rich plank-to-plank blonde/honey/amber grain contrast (linear sRGB).
  const V3 pale_oak   = lerp3({0.490f, 0.348f, 0.194f}, {0.388f, 0.258f, 0.130f}, h_warm);
  const V3 honey_oak  = lerp3({0.292f, 0.184f, 0.088f}, {0.210f, 0.125f, 0.056f}, h_warm);
  const V3 pore_tint  = {0.148f, 0.090f, 0.044f};
  const V3 knot_tint  = {0.105f, 0.058f, 0.028f};
  const V3 groove_col = {0.036f, 0.022f, 0.011f};

  const float plank_luma = 0.83f + 0.32f * h_tone;
  V3 col = lerp3(pale_oak, honey_oak, clamp01(latewood * 0.76f + (fiber_mid - 0.5f) * 0.24f)) * plank_luma;
  col = lerp3(col, pore_tint, open_pore * 0.38f);
  col = col + V3{0.072f, 0.058f, 0.038f} * med_ray;
  col = lerp3(col, knot_tint, knot_core * 0.80f);
  col = lerp3(col, groove_col, groove * 0.94f) * bev_ao;
  sp.albedo = clamp_v3(col * (0.60f + 0.40f * ao), 0.015f, 0.74f);

  // Directional wood-grain pore micro-bump + crisp beveled V-groove edge catchlights.
  const float eps_u = 0.0018f;
  const float eps_v = 0.0009f;
  const float h_du = (vnoise2((u_m + eps_u) * 38.0f + h_ox * 2.9f, v_m * 480.0f + h_oz * 3.1f, 1301u) - fiber_hi) * 0.030f;
  const float h_dv = (vnoise2(u_m * 38.0f + h_ox * 2.9f, (v_m + eps_v) * 480.0f + h_oz * 3.1f, 1301u) - fiber_hi) * 0.068f +
                     std::cos(ring_coord * kTwoPi) * 0.026f;
  const float gx_n = bev_u * 0.40f + h_du * (1.0f - groove);
  const float gy_n = bev_v * 0.40f + h_dv * (1.0f - groove);
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx_n, gy_n);

  // Satin-varnished European oak roughness variation (0.20..0.44 across varnished earlywood vs matte pores, 0.86 in V-groove).
  const float plank_rough = std::clamp(
      0.200f + 0.095f * h_rgh + 0.115f * open_pore + 0.045f * (1.0f - latewood), 0.20f, 0.44f);
  sp.roughness = mixf(plank_rough, 0.86f, groove);
  sp.ior = 1.50f;
  sp.spec_weight = mixf(0.72f, 0.10f, groove);
  sp.clearcoat_weight = 0.56f * (1.0f - groove);
  sp.clearcoat_rough = 0.095f + 0.085f * h_rgh;
  sp.tangent = sf.t;
  sp.anisotropy = 0.28f * (1.0f - groove);
  return sp;
}

// ============================================================================
// 241: German Fine Matte Mineral Lime Plaster (Interior) & Baunatal Stucco (u >= 2.0)
// ============================================================================
SurfaceProps eval_wall_plaster_fine(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  if (u_uv >= 2.0f) {
    // Exterior Baunatal/Hessian scraped mineral stucco (`Kratzputz`) with 5 warm architectural palettes.
    const float pt = clamp01(u_uv - 2.0f);
    V3 stucco{0.75f, 0.71f, 0.62f};
    if (pt < 0.24f) {
      stucco = lerp3({0.76f, 0.72f, 0.63f}, {0.73f, 0.63f, 0.48f}, smoothstep01(0.14f, 0.24f, pt));
    } else if (pt < 0.48f) {
      stucco = lerp3({0.73f, 0.63f, 0.48f}, {0.64f, 0.61f, 0.56f}, smoothstep01(0.36f, 0.48f, pt));
    } else if (pt < 0.78f) {
      stucco = lerp3({0.64f, 0.61f, 0.56f}, {0.71f, 0.58f, 0.50f}, smoothstep01(0.62f, 0.76f, pt));
    } else {
      stucco = lerp3({0.71f, 0.58f, 0.50f}, {0.82f, 0.80f, 0.75f}, smoothstep01(0.78f, 0.88f, pt));
    }
    const float w_cloud = fbm3(hit.pos * 0.72f, 2111u) - 0.5f;
    const float rain_str = vnoise3({hit.pos.x * 4.5f, hit.pos.y * 0.65f, hit.pos.z * 4.5f}, 2153u) - 0.5f;
    const float grit = vnoise3(hit.pos * 44.0f, 2203u) * 0.60f + vnoise3(hit.pos * 115.0f, 2311u) * 0.40f;
    const V3 ext_c = stucco * (1.0f + w_cloud * 0.095f - std::max(0.0f, rain_str) * 0.088f + (grit - 0.5f) * 0.068f);
    sp.albedo = clamp_v3(ext_c * (0.66f + 0.34f * ao), 0.12f, 0.90f);
    const float eps = 0.008f;
    const float gx = (vnoise3((hit.pos + sf.t * eps) * 44.0f, 2203u) - vnoise3((hit.pos - sf.t * eps) * 44.0f, 2203u)) * 0.092f;
    const float gy = (vnoise3((hit.pos + sf.b * eps) * 44.0f, 2203u) - vnoise3((hit.pos - sf.b * eps) * 44.0f, 2203u)) * 0.092f;
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);
    sp.roughness = std::clamp(0.88f + (grit - 0.5f) * 0.06f, 0.82f, 0.94f);
    sp.ior = 1.46f;
    sp.spec_weight = 0.13f;
    return sp;
  }

  // Interior velvety matte German mineral lime plaster (`Kalkputz`) with authentic micro-stucco grain & corner depth.
  const float cloud = fbm3(hit.pos * 0.92f, 2111u) - 0.5f;
  const float trowel = fbm3(hit.pos * 2.45f + V3{1.7f, 3.3f, 2.1f}, 2141u) - 0.5f;
  const float stipple_a = vnoise3(hit.pos * 96.0f, 2203u);
  const float stipple_b = vnoise3(hit.pos * 235.0f + V3{2.3f, 4.1f, 1.7f}, 2311u);
  const float stipple = stipple_a * 0.56f + stipple_b * 0.44f;

  // Architectural floor-to-ceiling vertical tonal shift & grounded architectural corner AO.
  const float low_warm = 1.0f - smoothstep01(0.04f, 1.25f, hit.pos.y);
  const float hi_crisp = smoothstep01(1.85f, 2.70f, hit.pos.y);
  const float is_ceil  = smoothstep01(-0.55f, -0.88f, n.y);
  V3 base{0.758f, 0.724f, 0.672f};
  base = lerp3(base, {0.774f, 0.728f, 0.656f}, low_warm * 0.45f);
  base = lerp3(base, {0.794f, 0.774f, 0.736f}, hi_crisp * 0.30f);
  base = lerp3(base, {0.834f, 0.818f, 0.784f}, is_ceil * 0.65f);
  base = base * (1.0f + cloud * 0.056f + trowel * 0.036f + (stipple - 0.5f) * 0.044f);
  const float ao_k = 0.54f + 0.46f * ao * (0.72f + 0.28f * ao);
  sp.albedo = clamp_v3(base * ao_k, 0.10f, 0.90f);

  // Dual-scale hand-trowel Kalkputz undulation + crisp lime-sand mineral micro-stucco relief.
  const float eps_f = 0.0032f;
  const float eps_b = 0.045f;
  const float gx = (vnoise3((hit.pos + sf.t * eps_f) * 120.0f, 2203u) - vnoise3((hit.pos - sf.t * eps_f) * 120.0f, 2203u)) * 0.072f +
                   (vnoise3((hit.pos + sf.t * eps_b) * 3.6f, 2141u) - vnoise3((hit.pos - sf.t * eps_b) * 3.6f, 2141u)) * 0.048f;
  const float gy = (vnoise3((hit.pos + sf.b * eps_f) * 120.0f, 2203u) - vnoise3((hit.pos - sf.b * eps_f) * 120.0f, 2203u)) * 0.072f +
                   (vnoise3((hit.pos + sf.b * eps_b) * 3.6f, 2141u) - vnoise3((hit.pos - sf.b * eps_b) * 3.6f, 2141u)) * 0.048f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);

  sp.roughness = std::clamp(0.86f + (stipple - 0.5f) * 0.07f - trowel * 0.04f, 0.80f, 0.93f);
  sp.ior = 1.46f;
  sp.spec_weight = 0.18f;
  return sp;
}

// ============================================================================
// 242: Honed Warm Dove-Grey 60 x 60 cm Architectural Bathroom Limestone Tiles
// ============================================================================
SurfaceProps eval_limestone_tile(const HitInfo& hit, const V3& n, float ao) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  constexpr float kTileSize = 0.60f;
  const float fi = std::floor(sf.u / kTileSize);
  const float fj = std::floor(sf.v / kTileSize);
  const int ti = static_cast<int>(fi);
  const int tj = static_cast<int>(fj);
  const float lu = sf.u - fi * kTileSize;
  const float lv = sf.v - fj * kTileSize;

  // Crisp 2.5 mm recessed grout lines (half-width 1.25 mm) with micro-bevel tile shoulder.
  const float du_lo = lu;
  const float du_hi = kTileSize - lu;
  const float dv_lo = lv;
  const float dv_hi = kTileSize - lv;
  const float du = std::min(du_lo, du_hi);
  const float dv = std::min(dv_lo, dv_hi);

  const float gr_u = 1.0f - smoothstep01(0.0007f, 0.0018f, du);
  const float gr_v = 1.0f - smoothstep01(0.0007f, 0.0018f, dv);
  const float grout = std::max(gr_u, gr_v);
  const float bev_u = (1.0f - smoothstep01(0.0010f, 0.0044f, du)) * ((du_lo < du_hi) ? -1.0f : 1.0f);
  const float bev_v = (1.0f - smoothstep01(0.0010f, 0.0044f, dv)) * ((dv_lo < dv_hi) ? -1.0f : 1.0f);

  // Per-tile cut-stone seed & orientation so natural sedimentary veins stop cleanly at grout seams.
  const float h_tone = hash_i2(ti, tj, 3109u);
  const float h_ang  = hash_i2(ti, tj, 3203u) * kTwoPi;
  const float h_ox   = hash_i2(ti, tj, 3307u) * 19.0f;
  const float h_oy   = hash_i2(ti, tj, 3407u) * 19.0f;
  const float h_rgh  = hash_i2(ti, tj, 3511u);

  const float ca = std::cos(h_ang);
  const float sa = std::sin(h_ang);
  const float ru = (lu * ca - lv * sa) * 4.2f + h_ox;
  const float rv = (lu * sa + lv * ca) * 4.2f + h_oy;

  const float strata_w = fbm2(ru * 1.4f, rv * 0.65f, 3607u);
  const float bed_n = fbm2(ru * 0.85f + strata_w * 1.15f, rv * 2.6f - strata_w * 0.55f, 3701u);
  const float vein_ridge = std::pow(clamp01(1.0f - std::fabs(fbm2(ru * 2.2f + bed_n * 1.4f, rv * 1.5f, 3803u) * 2.0f - 1.0f)), 5.5f);
  const float mineral_speck = vnoise2(lu * 64.0f + h_ox, lv * 64.0f + h_oy, 3907u) - 0.5f;

  // Warm dove-grey architectural limestone palette with deep matte mortar grout contrast.
  const V3 stone_dark{0.38f, 0.37f, 0.35f};
  const V3 stone_lite{0.53f, 0.515f, 0.485f};
  const V3 calcite_vein{0.64f, 0.625f, 0.59f};
  const V3 grout_col{0.21f, 0.205f, 0.195f};

  V3 stone = lerp3(stone_dark, stone_lite, clamp01(bed_n * 0.68f + strata_w * 0.32f)) * (0.93f + 0.14f * h_tone);
  stone = lerp3(stone, calcite_vein, vein_ridge * 0.36f);
  stone = stone * (1.0f + mineral_speck * 0.060f);
  const V3 final_col = lerp3(stone, grout_col, grout);
  sp.albedo = clamp_v3(final_col * (0.72f + 0.28f * ao), 0.06f, 0.82f);

  // Honed limestone micro-pitting + crisp recessed grout bevel normal.
  const float gr_x = (vnoise2((lu + 0.004f) * 58.0f + h_ox, lv * 58.0f + h_oy, 3907u) -
                      vnoise2((lu - 0.004f) * 58.0f + h_ox, lv * 58.0f + h_oy, 3907u)) * 0.032f;
  const float gr_y = (vnoise2(lu * 58.0f + h_ox, (lv + 0.004f) * 58.0f + h_oy, 3907u) -
                      vnoise2(lu * 58.0f + h_ox, (lv - 0.004f) * 58.0f + h_oy, 3907u)) * 0.032f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, bev_u * 0.32f + gr_x * (1.0f - grout), bev_v * 0.32f + gr_y * (1.0f - grout));

  // Satin-honed specular (roughness 0.26..0.42 on stone, matte mortar 0.90 in grout).
  const float honed_r = std::clamp(0.27f + 0.085f * (1.0f - bed_n) + 0.065f * h_rgh - 0.03f * vein_ridge, 0.26f, 0.42f);
  sp.roughness = mixf(honed_r, 0.90f, grout);
  sp.ior = 1.54f;
  sp.spec_weight = mixf(0.58f, 0.10f, grout);
  sp.clearcoat_weight = 0.24f * (1.0f - grout);
  sp.clearcoat_rough = 0.20f;
  return sp;
}

// ============================================================================
// 243: Glossy Warm-White 7.5 x 22 cm Staggered Subway Ceramic Tiles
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

  // Recessed 2.0 mm matte mortar grout + glossy cushioned ceramic tile bevel.
  const float du_lo = lu;
  const float du_hi = kTileW - lu;
  const float dv_lo = lv;
  const float dv_hi = kTileH - lv;
  const float du = std::min(du_lo, du_hi);
  const float dv = std::min(dv_lo, dv_hi);

  const float gr_u = 1.0f - smoothstep01(0.0007f, 0.0017f, du);
  const float gr_v = 1.0f - smoothstep01(0.0007f, 0.0017f, dv);
  const float grout = std::max(gr_u, gr_v);

  const float cushion_u = (1.0f - smoothstep01(0.0010f, 0.0070f, du)) * ((du_lo < du_hi) ? -1.0f : 1.0f);
  const float cushion_v = (1.0f - smoothstep01(0.0010f, 0.0060f, dv)) * ((dv_lo < dv_hi) ? -1.0f : 1.0f);

  const float h_tile = hash_i2(col_i, row_i, 4111u);
  const float h_glz  = hash_i2(col_i, row_i, 4217u);

  // Subtle artisanal ceramic glaze undulation catching crisp bathroom/kitchen light shimmer.
  const float wave_x = std::cos(lu * 38.0f + h_glz * kTwoPi) * 0.018f;
  const float wave_y = std::cos(lv * 54.0f + h_tile * kTwoPi) * 0.018f;
  sp.bump_n = safe_perturb_normal(
      n, sf.t, sf.b,
      cushion_u * 0.34f + wave_x * (1.0f - grout),
      cushion_v * 0.34f + wave_y * (1.0f - grout));

  const V3 tile_col = lerp3({0.820f, 0.806f, 0.774f}, {0.878f, 0.865f, 0.835f}, h_tile);
  const V3 grout_col{0.28f, 0.275f, 0.265f};
  sp.albedo = clamp_v3(lerp3(tile_col, grout_col, grout) * (0.66f + 0.34f * ao), 0.08f, 0.92f);

  sp.roughness = mixf(0.105f + (h_glz - 0.5f) * 0.025f, 0.90f, grout);
  sp.ior = 1.54f;
  sp.spec_weight = mixf(0.82f, 0.08f, grout);
  sp.clearcoat_weight = 0.86f * (1.0f - grout);
  sp.clearcoat_rough = 0.042f;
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
// 246: Woven Scandinavian Oatmeal / Ivory / Blush Linen & Sheer Daylight Curtains
// ============================================================================
SurfaceProps eval_linen_fabric(const HitInfo& hit, const V3& n, const V3& wo, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::ClothCharlie;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  // Preserve palette distinctions across sofa, blush throw pillows, ivory duvet & sheer curtains via u_uv.
  const V3 flax_stone{0.54f, 0.50f, 0.44f};
  const V3 oatmeal{0.70f, 0.66f, 0.585f};
  const V3 blush_linen{0.74f, 0.53f, 0.51f};
  const V3 warm_ivory{0.85f, 0.83f, 0.79f};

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

  // Tactile orthogonal warp/weft woven linen + organic flax slub & boucle nubs.
  const float kFreq = 1150.0f;
  const float su = sf.u * kFreq;
  const float sv = sf.v * kFreq;
  const float warp_crest = 0.5f + 0.5f * std::sin(su);
  const float weft_crest = 0.5f + 0.5f * std::sin(sv);
  const float slub_u = vnoise2(sf.u * 14.0f, sf.v * 145.0f, 5101u) - 0.5f;
  const float slub_v = vnoise2(sf.u * 145.0f, sf.v * 14.0f, 5209u) - 0.5f;
  const float yarn_cross = vnoise2(sf.u * 290.0f, sf.v * 290.0f, 5261u) - 0.5f;
  const float boucle = vnoise3(hit.pos * 185.0f, 5303u) - 0.5f;
  const float macro_fold = fbm3(hit.pos * 3.8f, 5407u) - 0.5f;

  const float ortho_weave = (warp_crest - 0.5f) * 0.052f + (weft_crest - 0.5f) * 0.052f + yarn_cross * 0.082f;
  const float thread_mod = 1.0f + ortho_weave + (slub_u + slub_v) * 0.115f + boucle * 0.074f + macro_fold * 0.068f;

  if (is_sheer_curtain) {
    const float ndv = clamp01(std::fabs(dot3(n, wo)));
    const float sheer_rim = std::pow(1.0f - ndv, 1.85f);
    const V3 sheer_ivory = V3{0.900f, 0.878f, 0.826f} * thread_mod + V3{0.085f, 0.078f, 0.062f} * sheer_rim;
    sp.albedo = clamp_v3(sheer_ivory * (0.68f + 0.32f * ao), 0.14f, 0.94f);
    sp.roughness = std::clamp(0.80f + boucle * 0.05f, 0.74f, 0.86f);
    sp.sheen_weight = 0.88f;
    sp.sheen_tint = {1.00f, 0.97f, 0.90f};
  } else {
    sp.albedo = clamp_v3(base_col * thread_mod * (0.52f + 0.48f * ao), 0.05f, 0.92f);
    sp.roughness = std::clamp(0.85f + boucle * 0.06f, 0.79f, 0.92f);
    sp.sheen_weight = 0.62f;
    sp.sheen_tint = lerp3(base_col, {0.96f, 0.94f, 0.90f}, 0.56f);
  }

  const float gx = std::cos(su) * 0.095f + slub_u * 0.095f + yarn_cross * 0.065f;
  const float gy = std::cos(sv) * 0.095f + slub_v * 0.095f - yarn_cross * 0.065f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);

  sp.ior = 1.48f;
  sp.spec_weight = 0.14f;
  return sp;
}

// ============================================================================
// 247: Looped-Pile Woven Wool / Jute Rug & Ribbed Cotton Terry Towel
// ============================================================================
SurfaceProps eval_woven_rug_towel(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::ClothCharlie;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  const bool is_towel = (std::fabs(n.y) < 0.62f) || (u_uv > 0.72f);
  if (is_towel) {
    // Plush ribbed cotton terry bath towel.
    const V3 towel_base = (u_uv > 0.84f) ? V3{0.82f, 0.79f, 0.74f}
                        : ((u_uv < 0.35f) ? V3{0.58f, 0.63f, 0.60f} : V3{0.77f, 0.74f, 0.69f});
    const float rib_ph = sf.u * 290.0f;
    const float rib = 0.5f + 0.5f * std::sin(rib_ph);
    const float loop = vnoise3(hit.pos * 460.0f, 6101u) - 0.5f;
    const float fine_loop = vnoise3(hit.pos * 920.0f, 6203u) - 0.5f;
    sp.albedo = clamp_v3(towel_base * (0.93f + 0.10f * rib + 0.10f * loop) * (0.56f + 0.44f * ao), 0.08f, 0.90f);

    const float gx = std::cos(rib_ph) * 0.12f + loop * 0.08f;
    const float gy = fine_loop * 0.10f;
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);
    sp.sheen_tint = lerp3(towel_base, {0.96f, 0.95f, 0.92f}, 0.50f);
  } else {
    // Scandinavian looped-pile braided wool/jute area rug.
    const float braid_row = std::floor(sf.v * 72.0f);
    const float braid_sign = ((static_cast<int>(braid_row) & 1) != 0) ? 1.0f : -1.0f;
    const float braid_ph = sf.u * 145.0f + braid_sign * sf.v * 210.0f;
    const float rib_ph = sf.v * 72.0f * kTwoPi;
    const float braid = 0.5f + 0.5f * std::sin(braid_ph);
    const float rib = 0.5f + 0.5f * std::sin(rib_ph);
    const float wool_pile = vnoise2(sf.u * 240.0f, sf.v * 240.0f, 6301u) - 0.5f;
    const float jute_fleck = smoothstep01(0.72f, 0.92f, vnoise2(sf.u * 38.0f, sf.v * 110.0f, 6421u));

    const V3 wool_cream{0.63f, 0.58f, 0.50f};
    const V3 jute_warm{0.40f, 0.335f, 0.248f};
    V3 rug = lerp3(wool_cream, jute_warm, clamp01(0.34f * (1.0f - braid) + 0.44f * jute_fleck));
    rug = rug * (0.89f + 0.18f * rib + 0.11f * wool_pile);
    sp.albedo = clamp_v3(rug * (0.50f + 0.50f * ao), 0.06f, 0.84f);

    const float gx = std::cos(braid_ph) * 0.155f + wool_pile * 0.095f;
    const float gy = std::cos(rib_ph) * 0.170f + braid_sign * std::cos(braid_ph) * 0.085f;
    sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);
    sp.sheen_tint = lerp3(wool_cream, {0.94f, 0.91f, 0.85f}, 0.45f);
  }

  sp.roughness = 0.91f;
  sp.ior = 1.46f;
  sp.spec_weight = 0.08f;
  sp.sheen_weight = 0.66f;
  return sp;
}

// ============================================================================
// 248: Sanitary White Glazed Ceramic Porcelain (roughness 0.08, crisp coat)
// ============================================================================
SurfaceProps eval_glazed_porcelain(const HitInfo& hit, const V3& n, float ao) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  const float glaze_ripple = (vnoise3(hit.pos * 18.0f, 7103u) - 0.5f) * 0.008f;
  sp.albedo = clamp_v3(V3{0.88f, 0.89f, 0.88f} * (0.78f + 0.22f * ao) * (1.0f + glaze_ripple), 0.20f, 0.94f);
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, glaze_ripple * 0.5f, glaze_ripple * 0.5f);

  sp.roughness = 0.10f;
  sp.ior = 1.54f;
  sp.spec_weight = 0.82f;
  sp.clearcoat_weight = 0.80f;
  sp.clearcoat_rough = 0.075f;
  return sp;
}

// ============================================================================
// 249: Brushed Stainless Steel / Polished Chrome / Satin Brass Fixtures
// ============================================================================
SurfaceProps eval_brushed_chrome_brass(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::MetalHardware;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  const float brush_a = vnoise2(sf.u * 16.0f, sf.v * 540.0f, 8101u);
  const float brush_b = vnoise2(sf.u * 36.0f, sf.v * 1180.0f, 8209u);
  const float brush = brush_a * 0.62f + brush_b * 0.38f;
  const float roll_band = std::sin(sf.v * 18.0f + brush_a * 1.4f) * 0.028f;

  V3 metal_col{0.72f, 0.745f, 0.77f};
  float base_r = 0.205f;
  float aniso = 0.68f;
  if (u_uv < 0.35f) {
    // Warm architectural satin brushed brass.
    metal_col = {0.85f, 0.66f, 0.31f};
    base_r = 0.210f;
    aniso = 0.58f;
  } else if (u_uv >= 0.72f) {
    // Bright sanitary chrome (faucets, showerhead, towel rail).
    metal_col = {0.88f, 0.90f, 0.92f};
    base_r = 0.145f;
    aniso = 0.22f;
  }

  sp.albedo = clamp_v3(metal_col * (0.95f + 0.10f * (brush - 0.5f) + roll_band) * (0.76f + 0.24f * ao), 0.20f, 0.96f);
  sp.metallic = 0.94f;
  sp.roughness = std::clamp(base_r + (brush - 0.5f) * 0.055f, 0.13f, 0.28f);
  sp.ior = 2.25f;
  sp.spec_weight = 1.0f;
  sp.tangent = sf.t;
  sp.anisotropy = aniso;

  const float bump_s = (u_uv >= 0.72f) ? 0.008f : 0.022f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, roll_band * 0.18f, (brush - 0.5f) * bump_s);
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
// 252: Fine Natural Scandinavian Oak/Beech Furniture & Gymnastics Wood
// ============================================================================
SurfaceProps eval_turned_oak_wood(const HitInfo& hit, const V3& n, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::DiffuseOpaque;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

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

  const float warp = (fbm3(hit.pos * 2.8f, 11113u) - 0.5f) * 0.042f;
  const float ring_r = std::hypot(across + warp, depth * 0.85f + warp * 0.7f) * 44.0f +
                       fbm3({along * 1.1f, across * 5.2f, depth * 5.2f}, 11213u) * 1.15f;
  const float ring = std::pow(0.5f + 0.5f * std::sin(ring_r * kTwoPi), 2.35f);

  // Fine continuous longitudinal oak/beech vessels & fibers.
  const float fib_a = vnoise3({along * 18.0f, across * 260.0f, depth * 260.0f}, 11311u);
  const float fib_b = vnoise3({along * 48.0f, across * 520.0f, depth * 520.0f}, 11411u);
  const float pore = smoothstep01(0.72f, 0.93f, fib_a) * 0.68f + (fib_b - 0.5f) * 0.24f;

  // Natural Scandinavian beech/oak palette (richer satin oiled contrast & joinery depth).
  V3 early_w{0.485f, 0.340f, 0.186f};
  V3 late_w{0.312f, 0.200f, 0.102f};
  if (u_uv > 0.68f) {
    // Pale turned European beech (gymnastics rings, ballet barre, Swedish wall rungs).
    early_w = {0.565f, 0.425f, 0.262f};
    late_w  = {0.405f, 0.282f, 0.156f};
  } else if (u_uv < 0.30f) {
    // Deeper warm oiled oak accent & dark potting soil (`u_uv < 0.12`).
    early_w = (u_uv < 0.12f) ? V3{0.105f, 0.072f, 0.048f} : V3{0.365f, 0.240f, 0.128f};
    late_w  = (u_uv < 0.12f) ? V3{0.055f, 0.038f, 0.024f} : V3{0.215f, 0.135f, 0.068f};
  }

  V3 wood = lerp3(early_w, late_w, clamp01(ring * 0.64f + (fib_a - 0.5f) * 0.26f));
  wood = lerp3(wood, late_w * 0.68f, clamp01(pore) * 0.34f);
  sp.albedo = clamp_v3(wood * (0.62f + 0.38f * ao), 0.025f, 0.78f);

  const float gx = (vnoise3({(along + 0.002f) * 42.0f, across * 440.0f, depth * 440.0f}, 11411u) - fib_b) * 0.018f;
  const float gy = (vnoise3({along * 42.0f, (across + 0.001f) * 440.0f, depth * 440.0f}, 11411u) - fib_b) * 0.046f +
                   std::cos(ring_r * kTwoPi) * 0.016f;
  sp.bump_n = safe_perturb_normal(n, grain_axis, cross_axis, gx, gy);

  const bool is_soil = (u_uv < 0.12f);
  sp.roughness = is_soil ? 0.92f : std::clamp(0.30f + pore * 0.06f - ring * 0.02f, 0.26f, 0.38f);
  sp.ior = 1.50f;
  sp.spec_weight = is_soil ? 0.08f : 0.54f;
  sp.clearcoat_weight = is_soil ? 0.0f : 0.32f;
  sp.clearcoat_rough = 0.17f;
  sp.tangent = grain_axis;
  sp.anisotropy = 0.22f;
  return sp;
}

// ============================================================================
// 253: Rich Deep-Emerald Monstera / Ficus Botanical Foliage
// ============================================================================
SurfaceProps eval_botanical_leaf(const HitInfo& hit, const V3& n, const V3& wo, float ao, float u_uv) noexcept {
  SurfaceProps sp{};
  sp.cls = BsdfClass::ClothCharlie;
  const SurfaceFrame sf = make_arch_frame(hit.pos, n);

  if (u_uv >= 2.0f) {
    // Velvety exterior window-box German geranium blossoms (crimson, scarlet-coral & blush-ivory).
    const float gt = clamp01(u_uv - 2.0f);
    const float pn = vnoise3(hit.pos * 48.0f, 12101u) - 0.5f;
    V3 petal = (gt < 0.55f)
                   ? lerp3({0.56f, 0.042f, 0.062f}, {0.78f, 0.115f, 0.125f}, gt / 0.55f)
                   : lerp3({0.78f, 0.115f, 0.125f}, {0.88f, 0.58f, 0.62f}, (gt - 0.55f) / 0.45f);
    sp.albedo = clamp_v3(petal * (0.94f + 0.14f * pn) * (0.72f + 0.28f * ao), 0.03f, 0.90f);
    sp.bump_n = n;
    sp.roughness = 0.58f;
    sp.ior = 1.46f;
    sp.spec_weight = 0.26f;
    sp.sheen_weight = 0.58f;
    sp.sheen_tint = lerp3(petal, {1.00f, 0.84f, 0.86f}, 0.45f);
    return sp;
  }

  const float patch = fbm3(hit.pos * 6.5f, 12101u);
  const float fine_cell = vnoise3(hit.pos * 180.0f, 12203u) - 0.5f;

  // Pinnate Monstera/Ficus central midrib + angled herring-bone lateral venation relief.
  const float leaf_cell_u = std::fmod(std::fabs(sf.u) * 5.5f + 0.5f, 1.0f) - 0.5f;
  const float leaf_v = sf.v * 5.5f;
  const float rib_d = std::fabs(leaf_cell_u + (patch - 0.5f) * 0.08f);
  const float midrib = std::exp(-rib_d * rib_d * 520.0f);
  const float lat_ph = (rib_d * 8.5f - leaf_v * 3.8f + (patch - 0.5f) * 0.45f) * kTwoPi;
  const float lat_vein = std::pow(0.5f + 0.5f * std::cos(lat_ph), 6.0f) * (1.0f - smoothstep01(0.36f, 0.50f, rib_d));
  const float vein_mask = clamp01(std::max(midrib * 0.90f, lat_vein * 0.70f));

  // Deep forest-emerald core foliage (`u_uv < 0.25`) to rich Monstera/Ficus waxy chlorophyll & young shoots.
  const float young_leaf = clamp01(0.34f * patch + 0.54f * clamp01(u_uv));
  const V3 deep_emerald = (u_uv < 0.25f) ? V3{0.022f, 0.088f, 0.022f} : V3{0.038f, 0.145f, 0.036f};
  const V3 rich_emerald{0.082f, 0.235f, 0.056f};
  const V3 vein_green{0.135f, 0.295f, 0.068f};

  V3 leaf = lerp3(deep_emerald, rich_emerald, young_leaf);
  leaf = lerp3(leaf, vein_green, vein_mask * 0.36f);
  leaf = leaf * (1.0f + fine_cell * 0.07f);

  // Translucent backlit chlorophyll green-gold SSS glow at grazing & sunlit upward lamina angles.
  const float ndv = clamp01(std::fabs(dot3(n, wo)));
  const float rim_trans = std::pow(1.0f - ndv, 1.9f);
  const float sun_dapple = smoothstep01(0.35f, 0.85f, patch) * clamp01(n.y * 0.5f + 0.5f);
  leaf = leaf + V3{0.062f, 0.115f, 0.016f} * (rim_trans * 0.44f + sun_dapple * 0.22f * clamp01(u_uv));
  sp.albedo = clamp_v3(leaf * (0.62f + 0.38f * ao), 0.014f, 0.46f);

  // Tactile vein ridge normal relief.
  const float gx = std::sin(lat_ph) * 0.068f + fine_cell * 0.020f;
  const float gy = (0.0f - std::sin(lat_ph)) * 0.048f + fine_cell * 0.020f;
  sp.bump_n = safe_perturb_normal(n, sf.t, sf.b, gx, gy);

  // Glossy waxy cuticle finish + warm backlit translucent green-gold Charlie sheen.
  sp.roughness = std::clamp(0.28f + vein_mask * 0.05f - fine_cell * 0.02f, 0.24f, 0.36f);
  sp.ior = 1.49f;
  sp.spec_weight = 0.64f;
  sp.clearcoat_weight = 0.56f;
  sp.clearcoat_rough = 0.14f;
  sp.sheen_weight = 0.56f;
  sp.sheen_tint = {0.28f, 0.54f, 0.095f};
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
    case kOakParquetFloor:    return eval_oak_parquet_floor(hit, n, ao);
    case kWallPlasterFine:    return eval_wall_plaster_fine(hit, n, ao, u_uv);
    case kLimestoneTile:      return eval_limestone_tile(hit, n, ao);
    case kSubwayWallTile:     return eval_subway_wall_tile(hit, n, ao);
    case kClearArchGlass:     return eval_clear_arch_glass(hit, n);
    case kSilveredMirror:     return eval_silvered_mirror(n);
    case kLinenFabric:        return eval_linen_fabric(hit, n, wo, ao, u_uv);
    case kWovenRugTowel:      return eval_woven_rug_towel(hit, n, ao, u_uv);
    case kGlazedPorcelain:    return eval_glazed_porcelain(hit, n, ao);
    case kBrushedChromeBrass: return eval_brushed_chrome_brass(hit, n, ao, u_uv);
    case kDarkAnodizedMetal:  return eval_dark_anodized_metal(hit, n, ao, u_uv);
    case kWarmPracticalLamp:  return eval_warm_practical_lamp(hit, n, u_uv, v_uv);
    case kTurnedOakWood:      return eval_turned_oak_wood(hit, n, ao, u_uv);
    case kBotanicalLeaf:      return eval_botanical_leaf(hit, n, wo, ao, u_uv);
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
