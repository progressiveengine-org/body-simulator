// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Internal SIMD-friendly vector math, PCG32 RNG, orthonormal basis, ray intersection,
 * material BSDF evaluation, and 360-deg HDRI environment helpers for `src/render/pathtracer/`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "render/pathtracer/pt_scene.h"

namespace bs::render::pt_detail {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvPi = 1.0f / kPi;
constexpr float kTwoPi = 2.0f * kPi;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator-(const V3& a) noexcept { return {-a.x, -a.y, -a.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 operator*(float s, const V3& a) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 operator*(const V3& a, const V3& b) noexcept { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline V3 operator/(const V3& a, float s) noexcept { const float inv = 1.0f / s; return {a.x * inv, a.y * inv, a.z * inv}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline V3 vmin3(const V3& a, const V3& b) noexcept {
  return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline V3 vmax3(const V3& a, const V3& b) noexcept {
  return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline V3 clamp_v3(const V3& v, float lo, float hi) noexcept {
  return {std::clamp(v.x, lo, hi), std::clamp(v.y, lo, hi), std::clamp(v.z, lo, hi)};
}
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a + (b - a) * t; }
inline float luminance3(const V3& c) noexcept { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
inline bool is_finite3(const V3& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline V3 reflect3(const V3& wi, const V3& n) noexcept {
  return wi - n * (2.0f * dot3(wi, n));
}

/// Deterministic fast PCG32 pseudo-random number generator (zero locks, exact reproducibility).
struct Rng {
  uint64_t state = 0x853c49e6748fea9bULL;
  uint64_t inc = 0xda3e39cb94b95bdbULL;

  explicit Rng(uint64_t seed = 1u, uint64_t seq = 1u) noexcept {
    state = 0u;
    inc = (seq << 1u) | 1u;
    (void)next_u32();
    state += seed;
    (void)next_u32();
  }
  uint32_t next_u32() noexcept {
    const uint64_t old = state;
    state = old * 6364136223846793005ULL + inc;
    const uint32_t xsh = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
    const uint32_t rot = static_cast<uint32_t>(old >> 59u);
    return (xsh >> rot) | (xsh << ((~rot + 1u) & 31u));
  }
  float next_f() noexcept {
    return std::min(0.99999994f, static_cast<float>(next_u32() >> 8u) * (1.0f / 16777216.0f));
  }
};

/// Branchless Frisvad (2012) / Duff (2017) orthonormal basis around unit normal `n`.
struct Onb {
  V3 t{};
  V3 b{};
  V3 n{};

  static Onb from_normal(const V3& nn) noexcept {
    Onb o{};
    o.n = nn;
    const float s = std::copysign(1.0f, nn.z);
    const float a = -1.0f / (s + nn.z);
    const float bb = nn.x * nn.y * a;
    o.t = {1.0f + s * nn.x * nn.x * a, s * bb, -s * nn.x};
    o.b = {bb, s + nn.y * nn.y * a, -nn.y};
    return o;
  }
  V3 to_world(const V3& local) const noexcept {
    return t * local.x + b * local.y + n * local.z;
  }
};

struct Ray {
  V3 orig{};
  V3 dir{};
  V3 inv_dir{};
  float tmin = 1e-4f;
  float tmax = 1e30f;

  static Ray make(const V3& o, const V3& d, float t0 = 1.5e-4f, float t1 = 1e30f) noexcept {
    Ray r{};
    r.orig = o;
    r.dir = norm3(d);
    auto safe_inv = [](float v) noexcept { return (std::fabs(v) > 1e-12f) ? (1.0f / v) : ((v >= 0.0f) ? 1e12f : -1e12f); };
    r.inv_dir = {safe_inv(r.dir.x), safe_inv(r.dir.y), safe_inv(r.dir.z)};
    r.tmin = t0;
    r.tmax = t1;
    return r;
  }
};

struct HitInfo {
  bool hit = false;
  bool front_face = true;
  float t = 1e30f;
  uint32_t tri_idx = 0u;
  V3 pos{};
  V3 n_geom{};
  V3 n_shade{};
  V3 fiber{};
  float u_uv = 0.0f;
  float v_uv = 0.0f;
  float ao = 0.9f;
  uint8_t mat_id = 0u;
};

/// Fast BVH traversal (`pt_bvh.cpp`).
bool intersect_bvh(const PtScene& scene, const Ray& ray, HitInfo& out_hit, uint64_t& ray_counter) noexcept;
bool intersect_bvh_sss_exit(
    const PtScene& scene, const Ray& ray, uint8_t sss_mat_id, HitInfo& out_hit, uint64_t& ray_counter) noexcept;
bool occluded_bvh(const PtScene& scene, const Ray& ray, uint64_t& ray_counter) noexcept;
/// Phase H43 Zinke (2008) / Chiang (2016) Dual-Scattering Translucent Hair Shadow Transmittance:
/// Returns `{0,0,0}` on any opaque anatomy/cloth/room hit, while transmitting colored Beer-Lambert light
/// through blonde/brown hair strands (eliminates harsh black straw self-shadowing & forehead shadow bars!).
V3 eval_shadow_transmittance_bvh(
    const PtScene& scene,
    const Ray& ray,
    const V3& hair_base_tint,
    uint64_t& ray_counter) noexcept;

/// Cosine-weighted hemisphere sampling around `n`.
inline V3 sample_cosine_hemisphere(const V3& n, float u1, float u2, float& out_pdf) noexcept {
  const float r = std::sqrt(std::max(0.0f, u1));
  const float phi = kTwoPi * u2;
  const float lx = r * std::cos(phi);
  const float ly = r * std::sin(phi);
  const float lz = std::sqrt(std::max(0.0f, 1.0f - u1));
  out_pdf = std::max(1e-6f, lz * kInvPi);
  return Onb::from_normal(n).to_world({lx, ly, lz});
}

/// Heitz (2018) Exact Sampling of the GGX Distribution of Visible Normals (VNDF):
/// Eliminates backfacing wasted rays & cuts grazing skin/lip/cloth specular noise by 2-3x!
inline V3 sample_ggx_vndf(const V3& n, const V3& wo, float rough, float u1, float u2) noexcept {
  const float a = std::max(0.012f, rough * rough);
  const Onb ob = Onb::from_normal(n);
  const V3 v_loc{dot3(wo, ob.t), dot3(wo, ob.b), std::max(1e-4f, dot3(wo, ob.n))};
  const V3 vh = norm3({a * v_loc.x, a * v_loc.y, v_loc.z});
  const float lensq = vh.x * vh.x + vh.y * vh.y;
  const V3 t1 = (lensq > 1e-8f) ? (V3{-vh.y, vh.x, 0.0f} * (1.0f / std::sqrt(lensq))) : V3{1.0f, 0.0f, 0.0f};
  const V3 t2 = cross3(vh, t1);
  const float r = std::sqrt(clamp01(u1));
  const float phi = kTwoPi * u2;
  const float p1 = r * std::cos(phi);
  float p2 = r * std::sin(phi);
  const float s = 0.5f * (1.0f + vh.z);
  p2 = (1.0f - s) * std::sqrt(std::max(0.0f, 1.0f - p1 * p1)) + s * p2;
  const V3 nh = t1 * p1 + t2 * p2 + vh * std::sqrt(std::max(0.0f, 1.0f - p1 * p1 - p2 * p2));
  const V3 ne = norm3({a * nh.x, a * nh.y, std::max(0.0f, nh.z)});
  return norm3(ob.to_world(ne));
}

/// Exact Smith G1(v) masking for GGX VNDF PDF matching & Turquin (2019) multi-scattering energy compensation!
inline float smith_g1_ggx(float ndv, float a) noexcept {
  const float a2 = a * a;
  const float ndv2 = std::max(1e-6f, ndv * ndv);
  return 2.0f / (1.0f + std::sqrt(1.0f + a2 * (1.0f - ndv2) / ndv2));
}

inline float ggx_multiscatter_gain(float ndv, float rough, float f0) noexcept {
  const float r = clamp01(rough);
  const float mu = clamp01(ndv);
  const float om = 1.0f - mu;
  const float e_ess = std::clamp(1.0f - r * r * (0.28f + 0.32f * om * om) * (1.0f - 0.35f * r), 0.52f, 1.0f);
  return 1.0f + f0 * ((1.0f / e_ess) - 1.0f);
}

/// GGX microfacet half-vector importance sampling (legacy helper for hair cylindrical lobes).
inline V3 sample_ggx_half(const V3& n, float rough, float u1, float u2) noexcept {
  const float a = std::max(0.008f, rough * rough);
  const float a2 = a * a;
  const float phi = kTwoPi * u1;
  const float cos_th = std::sqrt(std::max(0.0f, (1.0f - u2) / (1.0f + (a2 - 1.0f) * u2)));
  const float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
  return norm3(Onb::from_normal(n).to_world({sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th}));
}

inline float schlick_fresnel(float cos_th, float f0) noexcept {
  const float m = clamp01(1.0f - cos_th);
  const float m2 = m * m;
  return f0 + (1.0f - f0) * (m2 * m2 * m);
}

/// Phase H4 Physical Airy Two-Interface Thin-Film Spectral Reflectance (Belcour & Barla 2017):
/// Models the ~95-110 nm biological precorneal tear-lipid layer (`n1 = 1.48` over `n2 = 1.337` aqueous tear)
/// at `(650, 550, 460 nm)` for subtle lifelike pearlescent wet eye depth (zero synthetic soap-bubble rainbow!).
inline V3 eval_thin_film_fresnel(float cos_i, float thickness_nm, float ior_film, float ior_sub) noexcept {
  const float ci = clamp01(cos_i);
  const float sin2_t = (1.0f - ci * ci) / std::max(1.0f, ior_film * ior_film);
  const float ct = std::sqrt(std::max(0.01f, 1.0f - sin2_t));
  const float r01 = (1.0f - ior_film) / (1.0f + ior_film);
  const float r12 = (ior_film - ior_sub) / (ior_film + ior_sub);
  const float r01_s = schlick_fresnel(ci, r01 * r01);
  const float r12_s = schlick_fresnel(ct, r12 * r12);
  const float amp = 2.0f * std::sqrt(std::max(0.0f, r01_s * r12_s));
  const float opd = 2.0f * ior_film * thickness_nm * ct;
  auto ch = [&](float wl_nm) noexcept -> float {
    const float ph = (kTwoPi * opd / wl_nm) + kPi;  // Pi phase flip at air->lipid boundary
    return clamp01(r01_s + r12_s + amp * std::cos(ph));
  };
  return {ch(650.0f), ch(550.0f), ch(460.0f)};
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

enum class BsdfClass : uint8_t {
  DiffuseOpaque = 0u,
  SkinSss = 1u,
  DielectricEye = 2u,
  HairStrand = 3u,
  ClothCharlie = 4u,
  MetalHardware = 5u,
  WetMucosa = 6u,
};

struct SurfaceProps {
  BsdfClass cls = BsdfClass::DiffuseOpaque;
  V3 albedo{0.7f, 0.7f, 0.7f};
  V3 emissive{0.0f, 0.0f, 0.0f};            // Physical area-light self-emission (clinic windows, ceiling LEDs)
  V3 sss_mfp_m{0.0032f, 0.0012f, 0.0006f};  // Wavelength-dependent volumetric SSS mean free path (m)
  V3 sheen_tint{1.0f, 1.0f, 1.0f};
  float roughness = 0.45f;
  float metallic = 0.0f;
  float ior = 1.40f;
  float spec_weight = 0.25f;
  float sheen_weight = 0.0f;
  float clearcoat_weight = 0.0f;
  float clearcoat_rough = 0.06f;
  float transmission = 0.0f;
  float anisotropy = 0.0f;  // Phase H7 Burley (2012) GGX microfacet anisotropy [-0.8..+0.8] (lip pillows & Langer skin!)
  V3 bump_n{};              // Micro-relief perturbed shading normal
  V3 tangent{};             // Local tangent axis for anisotropic GGX microfacets
};

struct HdriKeySample {
  V3 dir{};
  V3 radiance{};
  float pdf = 1.0f;
  float max_t = 1e20f;
};

/// 360-deg HDRI sky/environment evaluation & directional sun / clinic-window importance sampling (`pt_lighting_sss.cpp`).
V3 eval_hdri_env(const V3& dir, const PtRenderOptions& opt) noexcept;
HdriKeySample sample_hdri_key(const PtRenderOptions& opt, const V3& hit_pos, Rng& rng) noexcept;

/// Evaluates physical surface BSDF properties, 8K POM micro-relief & 3D raymarched iris stroma (`pt_materials.cpp`).
SurfaceProps evaluate_surface_props(
    const HitInfo& hit,
    const PtRenderOptions& opt,
    const V3& wo = {0.0f, 0.0f, 1.0f}) noexcept;

/// Evaluates 3-step 8K tangent-space micro-horizon self-shadowing across cheek pores, lip creases & eyelid folds!
float eval_skin_micro_shadow(const HitInfo& hit, const PtRenderOptions& opt, const V3& wi) noexcept;

/// Evaluates procedural PBR material for 3D photographic environment IDs (`220..239`, `pt_environments.cpp`).
SurfaceProps eval_pt_env_material(const HitInfo& hit) noexcept;

/// Evaluates physically based woven/knit textiles, UV-printed A4 clipboard pages & gear (`pt_textiles_and_docs.cpp`).
bool eval_pt_textile_or_gear_material(const HitInfo& hit, const PtRenderOptions& opt, SurfaceProps& out) noexcept;

/// Evaluates full direct BSDF `f(wo, wi) * |dot(n, wi)|` for next-event estimation (`pt_materials.cpp`).
/// When `skip_sss_diffuse` is true, omits the Lambert diffuse lobe on `SkinSss` (handled by Random-Walk SSS!).
V3 eval_bsdf_direct(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    const V3& wi,
    bool skip_sss_diffuse = false) noexcept;

/// Samples next scattered path direction + throughput weight `f * |cos| / pdf` (`pt_materials.cpp`).
bool sample_bsdf_scatter(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    Rng& rng,
    V3& out_wi,
    V3& out_weight,
    bool& out_is_specular,
    bool& out_enter_sss) noexcept;

/// Executes physical 3D Random-Walk Volumetric Subsurface Scattering inside `HumanSkin` (`pt_lighting_sss.cpp`).
bool trace_random_walk_sss(
    const PtScene& scene,
    const HitInfo& entry_hit,
    const SurfaceProps& sp,
    Rng& rng,
    HitInfo& out_exit_hit,
    V3& out_throughput,
    uint64_t& ray_counter) noexcept;

}  // namespace bs::render::pt_detail
