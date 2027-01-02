// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skin_system.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace bs::anatomy {
namespace {

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline int64_t quant_key(const V3& p) noexcept {
  // 0.25 mm spatial weld key to unify torso & limb boundary normals cleanly across the seam
  const int64_t ix = static_cast<int64_t>(std::llround(p.x * 4000.0f)) + 100000;
  const int64_t iy = static_cast<int64_t>(std::llround(p.y * 4000.0f)) + 100000;
  const int64_t iz = static_cast<int64_t>(std::llround(p.z * 4000.0f)) + 100000;
  return ((ix & 0x1FFFFFLL) << 42) | ((iy & 0x1FFFFFLL) << 21) | (iz & 0x1FFFFFLL);
}

/// Evaluates Lee & Hwang (2002) continuous 3D regional epidermis + dermis thickness (meters) at standing body coord `p`.
/// Smoothly blends across torso/thigh & torso/shoulder transitions with ZERO partition step so
/// `Skin_IntegumentTorso` and `Skin_IntegumentLimbs` share bit-exact watertight seam vertices!
inline float eval_regional_skin_thickness_m(
    const V3& p,
    const V3& n,
    const physiology::RegionalSkinThicknessMm& t,
    float st_scale) noexcept {
  const float y = p.y / std::max(0.5f, st_scale);
  const float ax = std::fabs(p.x) / std::max(0.5f, st_scale);

  // Smooth anatomical region masks (continuous in 3D space across SAT_Torso / SAT_Limbs cut!)
  const float post_w = smoothstep01(0.12f, 0.52f, -n.z);
  const float up_back_w = smoothstep01(1.12f, 1.38f, y) * post_w;
  const float lo_back_w = smoothstep01(0.92f, 1.15f, y) * (1.0f - smoothstep01(1.22f, 1.38f, y)) * post_w;
  const float glute_w = (1.0f - smoothstep01(0.92f, 1.02f, y)) * post_w;
  const float chest_w = smoothstep01(1.15f, 1.36f, y) * smoothstep01(0.05f, 0.45f, n.z);
  const float neck_w = smoothstep01(1.42f, 1.52f, y);
  const float peri_w = (1.0f - smoothstep01(0.80f, 0.87f, y)) * (1.0f - smoothstep01(0.03f, 0.08f, ax));

  float mm_torso = t.abdomen_mm;
  mm_torso = mm_torso + (t.anterior_chest_mm - mm_torso) * chest_w;
  mm_torso = mm_torso + (t.upper_back_mm - mm_torso) * up_back_w;
  mm_torso = mm_torso + (t.lower_back_mm - mm_torso) * lo_back_w;
  mm_torso = mm_torso + (t.gluteal_mm - mm_torso) * glute_w;
  mm_torso = mm_torso + (t.neck_mm - mm_torso) * neck_w;
  mm_torso = mm_torso + (1.15f - mm_torso) * peri_w;
  const float neck_cuff = smoothstep01(1.475f, 1.585f, y);
  mm_torso *= (1.0f - 0.44f * neck_cuff);

  // Upper limb continuous thickness (blends smoothly outward across deltoid/axilla ax = 0.14..0.20)
  const float arm_w = smoothstep01(0.145f, 0.205f, ax) * smoothstep01(0.76f, 0.90f, y);
  const float fore_w = 1.0f - smoothstep01(0.96f, 1.12f, y);
  float mm_arm = t.upper_arm_mm + (t.forearm_mm - t.upper_arm_mm) * fore_w;
  const float wrist_cuff = 1.0f - smoothstep01(0.79f, 0.88f, y);
  mm_arm *= (1.0f - 0.52f * wrist_cuff);

  // Lower limb continuous thickness (blends smoothly downward across hip/inguinal fold y = 0.78..0.90)
  const float leg_w = (1.0f - smoothstep01(0.76f, 0.90f, y)) * (1.0f - arm_w);
  const float thigh_mm = t.anterior_thigh_mm + (t.posterior_thigh_mm - t.anterior_thigh_mm) * post_w;
  const float calf_w = 1.0f - smoothstep01(0.42f, 0.56f, y);
  float mm_leg = thigh_mm + (t.calf_shin_mm - thigh_mm) * calf_w;
  const float ankle_cuff = 1.0f - smoothstep01(0.08f, 0.17f, y);
  mm_leg *= (1.0f - 0.52f * ankle_cuff);
  const float med_w = (1.0f - smoothstep01(0.010f, 0.045f, ax)) * smoothstep01(0.55f, 0.80f, y);
  mm_leg *= (1.0f - 0.45f * med_w);

  float mm = mm_torso + (mm_arm - mm_torso) * arm_w;
  mm = mm + (mm_leg - mm) * leg_w;

  // Clamp strictly inside clinical living adult dermal-epidermal barrier bounds [0.65 mm, 4.4 mm]
  return std::clamp(mm, 0.65f, 4.40f) * 0.001f * std::clamp(st_scale, 0.80f, 1.25f);
}

struct WeldCell { V3 n{}; uint8_t mask = 0u; };

/// 16-bucket parallel spatial-hash normal & seam-mask welder (preserves exact sequential accumulation order -> bit-exact!).
struct ParallelNormalWeld {
  static constexpr size_t kB = 16u;
  std::array<std::unordered_map<int64_t, WeldCell>, kB> buckets;

  static inline size_t bucket_of(int64_t k) noexcept {
    return static_cast<size_t>((static_cast<uint64_t>(k) * 11400714819323198485ULL) >> 60u);
  }

  void build(const ProceduralBoneMesh* m1, uint8_t b1, const ProceduralBoneMesh* m2, uint8_t b2) {
    struct Rec { int64_t k; V3 n; uint8_t bit; };
    std::array<std::vector<Rec>, kB> lists;
    auto push_mesh = [&](const ProceduralBoneMesh* src, uint8_t bit) {
      if (!src || src->positions.empty()) return;
      const size_t nv = src->positions.size() / 3u;
      const bool has_n = (src->normals.size() == src->positions.size());
      for (size_t i = 0u; i < nv; ++i) {
        const int64_t k = quant_key({src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]});
        const V3 n = has_n ? V3{src->normals[i * 3u], src->normals[i * 3u + 1u], src->normals[i * 3u + 2u]}
                           : V3{0.0f, 1.0f, 0.0f};
        lists[bucket_of(k)].push_back({k, n, bit});
      }
    };
    push_mesh(m1, b1);
    push_mesh(m2, b2);
    bs::parallel_for(0u, kB, [&](size_t b) {
      auto& mp = buckets[b];
      mp.reserve(lists[b].size());
      for (const auto& r : lists[b]) {
        auto& cell = mp[r.k];
        cell.n = cell.n + r.n;
        cell.mask |= r.bit;
      }
      for (auto& kv : mp) kv.second.n = norm3(kv.second.n);
    }, 1u);
  }

  const WeldCell* find(int64_t k) const noexcept {
    const auto& mp = buckets[bucket_of(k)];
    const auto it = mp.find(k);
    return (it != mp.end()) ? &it->second : nullptr;
  }
};

/// Deterministic 1T==NT bit-exact 2-barrier parallel area-weighted smooth normal solver via int64 fixed-point accumulation.
void recompute_skin_normals_parallel(ProceduralBoneMesh& dst) {
  const size_t nv = dst.positions.size() / 3u, nt = dst.indices.size() / 3u;
  if (nv == 0u || nt == 0u) return;
  constexpr double kNormScale = 1.0e14;
  std::vector<int64_t> acc(nv * 3u, 0);
  bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
    for (size_t t = tb; t < te; ++t) {
      const uint32_t i0 = dst.indices[t * 3u], i1 = dst.indices[t * 3u + 1u], i2 = dst.indices[t * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const V3 p0{dst.positions[i0 * 3u], dst.positions[i0 * 3u + 1u], dst.positions[i0 * 3u + 2u]};
      const V3 p1{dst.positions[i1 * 3u], dst.positions[i1 * 3u + 1u], dst.positions[i1 * 3u + 2u]};
      const V3 p2{dst.positions[i2 * 3u], dst.positions[i2 * 3u + 1u], dst.positions[i2 * 3u + 2u]};
      const V3 fn = cross3(p1 - p0, p2 - p0);
      const int64_t qx = std::llround(std::clamp(static_cast<double>(fn.x) * kNormScale, -1.0e15, 1.0e15));
      const int64_t qy = std::llround(std::clamp(static_cast<double>(fn.y) * kNormScale, -1.0e15, 1.0e15));
      const int64_t qz = std::llround(std::clamp(static_cast<double>(fn.z) * kNormScale, -1.0e15, 1.0e15));
      for (uint32_t idx : {i0, i1, i2}) {
        std::atomic_ref<int64_t>(acc[idx * 3u]).fetch_add(qx, std::memory_order_relaxed);
        std::atomic_ref<int64_t>(acc[idx * 3u + 1u]).fetch_add(qy, std::memory_order_relaxed);
        std::atomic_ref<int64_t>(acc[idx * 3u + 2u]).fetch_add(qz, std::memory_order_relaxed);
      }
    }
  }, 4096u);
  dst.normals.resize(nv * 3u);
  const double eps = 1e-7 * kNormScale;
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const double dx = static_cast<double>(acc[i * 3u]), dy = static_cast<double>(acc[i * 3u + 1u]), dz = static_cast<double>(acc[i * 3u + 2u]);
      const double l = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (l > eps) {
        dst.normals[i * 3u] = static_cast<float>(dx / l);
        dst.normals[i * 3u + 1u] = static_cast<float>(dy / l);
        dst.normals[i * 3u + 2u] = static_cast<float>(dz / l);
      } else {
        dst.normals[i * 3u] = 0.0f; dst.normals[i * 3u + 1u] = 1.0f; dst.normals[i * 3u + 2u] = 0.0f;
      }
    }
  }, 4096u);
}

void build_skin_layer_from_sat_pair(
    const ProceduralBoneMesh* sat_tor,
    const ProceduralBoneMesh* sat_lmb,
    const physiology::RegionalSkinThicknessMm& thick_mm,
    float st_scale,
    bool is_male,
    float lean_01,
    float age_y,
    bool is_hannah,
    bool hemisect_mode,
    bool include_torso,
    bool include_limbs,
    ProceduralBoneMesh& out_tor,
    ProceduralBoneMesh& out_lmb) {
  // 1. Collect unified welded normals AND cross-part seam bitmask across BOTH torso and limb SAT shells
  //    so skin displacement at shoulder/axilla/hip boundaries has 0.000 mm seam gap and 100% C1 continuous normals!
  ParallelNormalWeld weld;
  weld.build(sat_tor, 1u, sat_lmb, 2u);

  auto synthesize_one = [&](const ProceduralBoneMesh* src, bool is_torso_part,
                            const char* fma, const char* name, ProceduralBoneMesh& dst) {
    if (!src || src->positions.empty() || src->indices.empty()) return;
    dst = *src;
    dst.fma_id = fma;
    dst.name = name;
    dst.material = BoneMaterialKind::HumanSkin;
    dst.hounsfield_units = 42.0f;

    const size_t nv = dst.positions.size() / 3u;
    const size_t nt = dst.indices.size() / 3u;
    dst.vertex_material.assign(nv, static_cast<uint8_t>(BoneMaterialKind::HumanSkin));
    if (dst.vertex_ao.size() != nv) dst.vertex_ao.assign(nv, 232u);

    // 2. Smooth extrusion normal field across 1-ring neighbors (2 passes) while PINNING shared torso/limb
    //    seam vertices strictly to `weld` so BOTH halves displace identically with 0.000 mm crack!
    std::vector<V3> ext_n(nv);
    std::vector<uint8_t> is_shared_seam(nv, 0u);
    const bool src_has_n = (src->normals.size() == src->positions.size());
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const V3 p0{src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]};
        const WeldCell* wc = weld.find(quant_key(p0));
        if (wc != nullptr && wc->mask == 3u) is_shared_seam[i] = 1u;
        ext_n[i] = (wc != nullptr)
                       ? wc->n
                       : (src_has_n
                              ? norm3({src->normals[i * 3u], src->normals[i * 3u + 1u], src->normals[i * 3u + 2u]})
                              : V3{0.0f, 1.0f, 0.0f});
      }
    }, 2048u);
    {
      constexpr double kSmScale = static_cast<double>(1LL << 40);
      std::vector<int64_t> acc_n(nv * 3u, 0);
      for (int sp = 0; sp < 2; ++sp) {
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            acc_n[i * 3u] = std::llround(static_cast<double>(ext_n[i].x) * kSmScale);
            acc_n[i * 3u + 1u] = std::llround(static_cast<double>(ext_n[i].y) * kSmScale);
            acc_n[i * 3u + 2u] = std::llround(static_cast<double>(ext_n[i].z) * kSmScale);
          }
        }, 8192u);
        bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
          for (size_t t = tb; t < te; ++t) {
            const uint32_t i0 = dst.indices[t * 3u], i1 = dst.indices[t * 3u + 1u], i2 = dst.indices[t * 3u + 2u];
            if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
            auto add_pair = [&](uint32_t dst_v, uint32_t a, uint32_t b) noexcept {
              const V3 d = (ext_n[a] + ext_n[b]) * 0.25f;
              std::atomic_ref<int64_t>(acc_n[dst_v * 3u]).fetch_add(std::llround(static_cast<double>(d.x) * kSmScale), std::memory_order_relaxed);
              std::atomic_ref<int64_t>(acc_n[dst_v * 3u + 1u]).fetch_add(std::llround(static_cast<double>(d.y) * kSmScale), std::memory_order_relaxed);
              std::atomic_ref<int64_t>(acc_n[dst_v * 3u + 2u]).fetch_add(std::llround(static_cast<double>(d.z) * kSmScale), std::memory_order_relaxed);
            };
            add_pair(i0, i1, i2); add_pair(i1, i0, i2); add_pair(i2, i0, i1);
          }
        }, 4096u);
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            if (is_shared_seam[i]) continue;
            const double dx = static_cast<double>(acc_n[i * 3u]), dy = static_cast<double>(acc_n[i * 3u + 1u]), dz = static_cast<double>(acc_n[i * 3u + 2u]);
            const double l = std::sqrt(dx * dx + dy * dy + dz * dz);
            ext_n[i] = (l > 1e-7 * kSmScale) ? V3{static_cast<float>(dx / l), static_cast<float>(dy / l), static_cast<float>(dz / l)} : V3{0.0f, 1.0f, 0.0f};
          }
        }, 8192u);
      }
    }

    // Displace each SAT vertex outward along the smoothed unified normal by continuous regional skin thickness
    const float inv_sc = 1.0f / std::max(0.5f, st_scale);
    const float youth_sculpt = 1.0f - smoothstep01(52.0f, 78.0f, age_y);
    const float hannah_k = is_hannah ? 1.0f : 0.0f;
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 p0{src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]};
      const V3 n_u = ext_n[i];
      const float yn = p0.y * inv_sc;
      const float axn = std::fabs(p0.x) * inv_sc;
      const float zn = p0.z * inv_sc;

      float d_skin = eval_regional_skin_thickness_m(p0, n_u, thick_mm, st_scale);
      // Pure C1 smooth sternal/clavicular SAT clearance floor (replaces hard y<1.48 cutoff -> ZERO horizontal mid-neck band!)
      const float chest_floor_w = smoothstep01(1.13f, 1.19f, yn) *
                                  (1.0f - smoothstep01(1.432f, 1.492f, yn)) *
                                  smoothstep01(0.018f, 0.056f, zn) *
                                  (1.0f - smoothstep01(0.145f, 0.180f, axn));
      d_skin = std::max(d_skin, (0.00080f + 0.00105f * chest_floor_w) * st_scale);
      // Smoothly maintain >= 1.9 mm dermal floor across superior shoulder ridge (C1 smoothstep -> ZERO step folds!)
      const float sh_floor_w = smoothstep01(1.33f, 1.41f, yn) *
                               (1.0f - smoothstep01(1.468f, 1.520f, yn)) *
                               (1.0f - smoothstep01(0.18f, 0.24f, axn)) *
                               smoothstep01(0.10f, 0.45f, n_u.y);
      d_skin = std::max(d_skin, (0.00118f + 0.00082f * sh_floor_w) * st_scale);
      // Phase L&H-8/v259 Anatomical Anterior Neck, Delicate Clavicle, Suprasternal Notch & Gentle SCM Relief:
      // Pure C1 smooth envelopes strictly >= 0.78 mm over SAT (ZERO horizontal neck step, ZERO SAT poke-through!).
      float neck_hollow_ao = 0.0f;
      float crest_ao_lift = 0.0f;
      if (is_torso_part && !is_shared_seam[i] && n_u.z > 0.08f &&
          yn > 1.355f && yn < 1.565f && axn < 0.165f) {
        const float front_w = smoothstep01(0.08f, 0.54f, n_u.z);
        const float rel_amp = (0.46f + 0.54f * lean_01 + 0.22f * hannah_k) * front_w;
        const float collar_env = smoothstep01(1.362f, 1.392f, yn) * (1.0f - smoothstep01(1.462f, 1.498f, yn)) *
                                 (1.0f - smoothstep01(0.132f, 0.160f, axn));
        // Twin graceful V-shaped sternocleidomastoid (SCM) cords descending from mastoid to sternum,
        // fading smoothly out BEFORE `Skin_HeadFace` anterior collar (`yn = 1.488`) so torso SCM never forms a neck step!
        const float t_scm = std::clamp((yn - 1.418f) / 0.088f, 0.0f, 1.0f);
        const float x_scm = 0.015f + 0.030f * t_scm;
        const float scm_w = std::exp(-std::pow((axn - x_scm) / 0.0112f, 2.0f)) *
                            smoothstep01(1.408f, 1.426f, yn) * (1.0f - smoothstep01(1.454f, 1.486f, yn));
        // Slender athletic horizontal-S clavicular bony ridges + medial sternoclavicular heads
        // (aligned 1:1 with `adipose_mammary_and_assembly.cpp` `y_clav = 1.418 + 0.015 * smoothstep(0.024..0.132)`!)
        const float y_clav = 1.418f + 0.015f * smoothstep01(0.024f, 0.132f, axn);
        const float clav_taper = 1.0f - 0.20f * smoothstep01(0.072f, 0.132f, axn);
        const float clav_w = std::exp(-std::pow((yn - y_clav) / 0.0098f, 2.0f)) *
                             smoothstep01(0.018f, 0.036f, axn) * (1.0f - smoothstep01(0.125f, 0.154f, axn)) * clav_taper;
        const float sc_head = std::exp(-std::pow((axn - 0.024f) / 0.0095f, 2.0f)) *
                              std::exp(-std::pow((yn - 1.418f) / 0.0095f, 2.0f));
        // Subtle male thyroid cartilage ("Adam's apple") at anterior midline (`y ~ 1.498, ax < 0.015`)
        const float adam_w = is_male
                                 ? (std::exp(-std::pow(axn / 0.012f, 2.0f)) * std::exp(-std::pow((yn - 1.498f) / 0.013f, 2.0f)))
                                 : 0.0f;
        // Authentic suprasternal (jugular) notch, supraclavicular & delicate infraclavicular concavities
        const float jug_w = std::exp(-std::pow(axn / 0.017f, 2.0f)) * std::exp(-std::pow((yn - 1.419f) / 0.0145f, 2.0f));
        const float sup_w = std::exp(-std::pow((yn - (y_clav + 0.0195f)) / 0.0135f, 2.0f)) *
                            smoothstep01(0.034f, 0.056f, axn) * (1.0f - smoothstep01(0.106f, 0.134f, axn));
        const float inf_w = std::exp(-std::pow((yn - (y_clav - 0.022f)) / 0.0165f, 2.0f)) *
                            smoothstep01(0.026f, 0.048f, axn) * (1.0f - smoothstep01(0.112f, 0.138f, axn));
        const float ath_relief = (0.42f + 0.58f * hannah_k) * youth_sculpt;
        const float base_lift = 0.00048f * ath_relief * collar_env * front_w;
        const float ridge_lift = (0.00205f * scm_w + (0.00230f + 0.00045f * hannah_k) * clav_w +
                                  0.00105f * ath_relief * sc_head + 0.00180f * adam_w) * rel_amp;
        const float hollow_carve = (0.00118f * jug_w + 0.00096f * sup_w + 0.00042f * inf_w) * ath_relief * rel_amp;
        d_skin = std::max(d_skin + (base_lift + ridge_lift - hollow_carve) * st_scale, 0.00078f * st_scale);
        neck_hollow_ao = ((0.18f + 0.06f * hannah_k) * jug_w + (0.14f + 0.05f * hannah_k) * sup_w +
                          0.07f * ath_relief * inf_w) * rel_amp;
        crest_ao_lift = (0.035f * clav_w + 0.025f * scm_w) * ath_relief * rel_amp;
      }
      if (neck_hollow_ao > 0.004f || crest_ao_lift > 0.004f) {
        const float ao0 = static_cast<float>(dst.vertex_ao[i]) / 255.0f;
        dst.vertex_ao[i] = static_cast<uint8_t>(
            std::clamp(std::lround((ao0 - neck_hollow_ao + crest_ao_lift) * 255.0f), 92L, 255L));
      }
      // In HemisectedLayerDissection mode, peel skin cleanly off the Right anatomical side (`x < 0`)
      // by tapering thickness to 0 right at the midline and filtering triangles strictly on x >= -0.002 m!
      if (hemisect_mode) {
        const float side_w = smoothstep01(-0.004f * st_scale, 0.012f * st_scale, p0.x);
        d_skin *= (0.18f + 0.82f * side_w);
      }

      V3 p_out = p0 + n_u * d_skin;

      // Guarantee medial thigh separation on non-seam leg vertices so skin thickness never crosses x = 0,
      // while keeping shared torso/limb seam vertices bit-exact watertight & torso perineal skin unclamped!
      if (!is_torso_part && !is_shared_seam[i] && p0.y < 0.82f * st_scale && std::fabs(p0.x) < 0.025f * st_scale) {
        const float min_med = 0.00025f * st_scale;
        if (p0.x > 0.0f && p_out.x < min_med) p_out.x = min_med;
        if (p0.x < 0.0f && p_out.x > -min_med) p_out.x = -min_med;
      }
      (void)is_torso_part;

      if (!std::isfinite(p_out.x) || !std::isfinite(p_out.y) || !std::isfinite(p_out.z)) {
        p_out = p0;
      }
      dst.positions[i * 3u] = p_out.x;
      dst.positions[i * 3u + 1u] = p_out.y;
      dst.positions[i * 3u + 2u] = p_out.z;
    }
    }, 1024u);

    // 2B. Upper-neck C2 surface fairing strictly on non-boundary torso neck interior (yn in 1.452..1.575):
    //     operates strictly on compact active neck vertex list (ZERO full-mesh copies or wasted barriers!).
    std::vector<std::vector<uint32_t>> neck_adj;
    std::vector<uint8_t> neck_open_bnd;
    std::vector<uint32_t> neck_all_v, neck_int_v;
    if (is_torso_part && !hemisect_mode) {
      std::unordered_map<uint64_t, uint32_t> e_cnt;
      e_cnt.reserve(4096u);
      auto pe = [](uint32_t a, uint32_t b) noexcept -> uint64_t {
        return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
      };
      neck_adj.resize(nv);
      for (size_t t = 0; t + 2u < dst.indices.size(); t += 3u) {
        const uint32_t i0 = dst.indices[t], i1 = dst.indices[t + 1u], i2 = dst.indices[t + 2u];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const float ym = std::max({src->positions[i0 * 3u + 1u], src->positions[i1 * 3u + 1u], src->positions[i2 * 3u + 1u]}) * inv_sc;
        if (ym < 1.435f) continue;
        ++e_cnt[pe(i0, i1)]; ++e_cnt[pe(i1, i2)]; ++e_cnt[pe(i2, i0)];
        neck_adj[i0].push_back(i1); neck_adj[i0].push_back(i2);
        neck_adj[i1].push_back(i0); neck_adj[i1].push_back(i2);
        neck_adj[i2].push_back(i0); neck_adj[i2].push_back(i1);
      }
      neck_open_bnd.assign(nv, 0u);
      for (const auto& kv : e_cnt) {
        if (kv.second == 1u) {
          neck_open_bnd[static_cast<uint32_t>(kv.first >> 32u)] = 1u;
          neck_open_bnd[static_cast<uint32_t>(kv.first & 0xFFFFFFFFu)] = 1u;
        }
      }
      for (size_t i = 0; i < nv; ++i) {
        if (is_shared_seam[i] || neck_adj[i].empty()) continue;
        neck_all_v.push_back(static_cast<uint32_t>(i));
        if (!neck_open_bnd[i]) neck_int_v.push_back(static_cast<uint32_t>(i));
      }
      const float min_clr = 0.00072f * st_scale;
      const float sm_gain = is_hannah ? 0.34f : 0.22f;
      std::vector<V3> upd_p(neck_int_v.size());
      for (int pass = 0; pass < 2; ++pass) {
        bs::parallel_for_range(0u, neck_int_v.size(), [&](size_t b, size_t e) {
          for (size_t k = b; k < e; ++k) {
            const uint32_t i = neck_int_v[k];
            const V3 p0{src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]};
            const V3 cur{dst.positions[i * 3u], dst.positions[i * 3u + 1u], dst.positions[i * 3u + 2u]};
            const float yn = p0.y * inv_sc;
            const float w_sm = smoothstep01(1.450f, 1.482f, yn) * (1.0f - smoothstep01(1.545f, 1.578f, yn));
            if (w_sm < 0.01f) { upd_p[k] = cur; continue; }
            V3 avg{0.0f, 0.0f, 0.0f};
            for (uint32_t nb : neck_adj[i]) {
              avg.x += dst.positions[nb * 3u]; avg.y += dst.positions[nb * 3u + 1u]; avg.z += dst.positions[nb * 3u + 2u];
            }
            avg = avg * (1.0f / static_cast<float>(neck_adj[i].size()));
            V3 p_new = cur + (avg - cur) * (sm_gain * w_sm);
            const float dn = dot3(p_new - p0, ext_n[i]);
            if (dn < min_clr) p_new = p_new + ext_n[i] * (min_clr - dn);
            upd_p[k] = (std::isfinite(p_new.x) && std::isfinite(p_new.y) && std::isfinite(p_new.z)) ? p_new : cur;
          }
        }, 2048u);
        for (size_t k = 0u; k < neck_int_v.size(); ++k) {
          const uint32_t i = neck_int_v[k];
          dst.positions[i * 3u] = upd_p[k].x; dst.positions[i * 3u + 1u] = upd_p[k].y; dst.positions[i * 3u + 2u] = upd_p[k].z;
        }
      }
      if (is_hannah && age_y < 35.0f) {
        const float nape_clr = 0.00078f * st_scale;
        for (uint32_t i : neck_all_v) {
          const V3 p0{src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]};
          const float yn = p0.y * inv_sc, axn = std::fabs(p0.x) * inv_sc, zn = p0.z * inv_sc;
          if (yn < 1.495f || yn > 1.555f || zn > -0.012f || axn > 0.044f || ext_n[i].z > -0.25f) continue;
          const float w_post = smoothstep01(-0.012f, -0.022f, zn) * (1.0f - smoothstep01(0.032f, 0.044f, axn));
          V3 cur{dst.positions[i * 3u], dst.positions[i * 3u + 1u], dst.positions[i * 3u + 2u]};
          const float w_cap = smoothstep01(1.505f, 1.524f, yn) * w_post;
          if (w_cap > 0.01f) {
            const float dn = dot3(cur - p0, ext_n[i]), d_tgt = 0.00086f * st_scale;
            if (dn > d_tgt) cur = cur - ext_n[i] * ((dn - d_tgt) * (0.85f * w_cap));
          }
          if (!neck_open_bnd[i]) {
            const float w_tooth = smoothstep01(1.521f, 1.528f, yn) * w_post;
            if (w_tooth > 0.01f) cur.y -= 0.0036f * st_scale * w_tooth;
          }
          const float dn_post = dot3(cur - p0, ext_n[i]);
          if (dn_post < nape_clr) cur = cur + ext_n[i] * (nape_clr - dn_post);
          if (std::isfinite(cur.x) && std::isfinite(cur.y) && std::isfinite(cur.z)) {
            dst.positions[i * 3u] = cur.x; dst.positions[i * 3u + 1u] = cur.y; dst.positions[i * 3u + 2u] = cur.z;
          }
        }
        for (int pass = 0; pass < 4; ++pass) {
          bs::parallel_for_range(0u, neck_int_v.size(), [&](size_t b, size_t e) {
            for (size_t k = b; k < e; ++k) {
              const uint32_t i = neck_int_v[k];
              const V3 p0{src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]};
              const V3 cur{dst.positions[i * 3u], dst.positions[i * 3u + 1u], dst.positions[i * 3u + 2u]};
              const float yn = p0.y * inv_sc, axn = std::fabs(p0.x) * inv_sc, zn = p0.z * inv_sc;
              const float w = smoothstep01(1.495f, 1.514f, yn) * (1.0f - smoothstep01(1.536f, 1.552f, yn)) *
                              smoothstep01(-0.012f, -0.022f, zn) * (1.0f - smoothstep01(0.032f, 0.044f, axn)) *
                              smoothstep01(-0.25f, -0.60f, ext_n[i].z);
              if (w < 0.01f) { upd_p[k] = cur; continue; }
              V3 avg{0.0f, 0.0f, 0.0f};
              for (uint32_t nb : neck_adj[i]) {
                avg.x += dst.positions[nb * 3u]; avg.y += dst.positions[nb * 3u + 1u]; avg.z += dst.positions[nb * 3u + 2u];
              }
              avg = avg * (1.0f / static_cast<float>(neck_adj[i].size()));
              V3 p_new = cur + (avg - cur) * (0.35f * w);
              const float dn = dot3(p_new - p0, ext_n[i]);
              if (dn < nape_clr) p_new = p_new + ext_n[i] * (nape_clr - dn);
              upd_p[k] = (std::isfinite(p_new.x) && std::isfinite(p_new.y) && std::isfinite(p_new.z)) ? p_new : cur;
            }
          }, 2048u);
          for (size_t k = 0u; k < neck_int_v.size(); ++k) {
            const uint32_t i = neck_int_v[k];
            dst.positions[i * 3u] = upd_p[k].x; dst.positions[i * 3u + 1u] = upd_p[k].y; dst.positions[i * 3u + 2u] = upd_p[k].z;
          }
        }
      }
    }

    // 2C. Posterior upper-arm & axillary fold C2 outward-biased fairing strictly on young Hannah (`age < 35`):
    const bool do_arm_fair = (is_hannah && age_y < 35.0f && !hemisect_mode);
    std::vector<std::vector<uint32_t>> arm_adj;
    std::vector<uint8_t> arm_open_bnd;
    std::vector<uint32_t> arm_int_v;
    if (do_arm_fair) {
      std::unordered_map<uint64_t, uint32_t> e_cnt;
      e_cnt.reserve(4096u);
      auto pe = [](uint32_t a, uint32_t b) noexcept -> uint64_t {
        return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
      };
      arm_adj.resize(nv);
      for (size_t t = 0; t + 2u < dst.indices.size(); t += 3u) {
        const uint32_t i0 = dst.indices[t], i1 = dst.indices[t + 1u], i2 = dst.indices[t + 2u];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const float ym = std::max({src->positions[i0 * 3u + 1u], src->positions[i1 * 3u + 1u], src->positions[i2 * 3u + 1u]}) * inv_sc;
        const float xm = std::max({std::fabs(src->positions[i0 * 3u]), std::fabs(src->positions[i1 * 3u]), std::fabs(src->positions[i2 * 3u])}) * inv_sc;
        if (ym < 0.96f || ym > 1.44f || xm < 0.105f) continue;
        ++e_cnt[pe(i0, i1)]; ++e_cnt[pe(i1, i2)]; ++e_cnt[pe(i2, i0)];
        arm_adj[i0].push_back(i1); arm_adj[i0].push_back(i2);
        arm_adj[i1].push_back(i0); arm_adj[i1].push_back(i2);
        arm_adj[i2].push_back(i0); arm_adj[i2].push_back(i1);
      }
      arm_open_bnd.assign(nv, 0u);
      for (const auto& kv : e_cnt) {
        if (kv.second == 1u) {
          arm_open_bnd[static_cast<uint32_t>(kv.first >> 32u)] = 1u;
          arm_open_bnd[static_cast<uint32_t>(kv.first & 0xFFFFFFFFu)] = 1u;
        }
      }
      for (size_t i = 0; i < nv; ++i) {
        if (!is_shared_seam[i] && !arm_open_bnd[i] && !arm_adj[i].empty()) arm_int_v.push_back(static_cast<uint32_t>(i));
      }
      if (!is_torso_part && !arm_int_v.empty()) {
        const float min_clr = 0.00078f * st_scale;
        std::vector<V3> upd_p(arm_int_v.size());
        for (int pass = 0; pass < 8; ++pass) {
          bs::parallel_for_range(0u, arm_int_v.size(), [&](size_t b, size_t e) {
            for (size_t k = b; k < e; ++k) {
              const uint32_t i = arm_int_v[k];
              const V3 p0{src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]};
              const V3 cur{dst.positions[i * 3u], dst.positions[i * 3u + 1u], dst.positions[i * 3u + 2u]};
              const float yn = p0.y * inv_sc, axn = std::fabs(p0.x) * inv_sc;
              const float w = smoothstep01(1.00f, 1.06f, yn) * (1.0f - smoothstep01(1.33f, 1.39f, yn)) *
                              smoothstep01(0.115f, 0.132f, axn) * (1.0f - smoothstep01(0.195f, 0.230f, axn)) *
                              smoothstep01(0.35f, -0.05f, ext_n[i].z);
              if (w < 0.01f) { upd_p[k] = cur; continue; }
              V3 avg{0.0f, 0.0f, 0.0f};
              for (uint32_t nb : arm_adj[i]) {
                avg.x += dst.positions[nb * 3u]; avg.y += dst.positions[nb * 3u + 1u]; avg.z += dst.positions[nb * 3u + 2u];
              }
              avg = avg * (1.0f / static_cast<float>(arm_adj[i].size()));
              const V3 diff = avg - cur;
              const float dn_d = dot3(diff, ext_n[i]);
              const V3 tan_d = diff - ext_n[i] * dn_d;
              V3 p_new = cur + tan_d * (0.42f * w) + ext_n[i] * (dn_d * ((dn_d > 0.0f ? 0.55f : 0.18f) * w));
              const float dn = dot3(p_new - p0, ext_n[i]);
              if (dn < min_clr) p_new = p_new + ext_n[i] * (min_clr - dn);
              upd_p[k] = (std::isfinite(p_new.x) && std::isfinite(p_new.y) && std::isfinite(p_new.z)) ? p_new : cur;
            }
          }, 2048u);
          for (size_t k = 0u; k < arm_int_v.size(); ++k) {
            const uint32_t i = arm_int_v[k];
            dst.positions[i * 3u] = upd_p[k].x; dst.positions[i * 3u + 1u] = upd_p[k].y; dst.positions[i * 3u + 2u] = upd_p[k].z;
          }
        }
      }
    }

    // 3. Recompute crisp outward smooth normals on the displaced skin shell in parallel (bit-exact!)
    recompute_skin_normals_parallel(dst);
    if (do_arm_fair && is_torso_part && !neck_all_v.empty()) {
      for (uint32_t i : neck_all_v) {
        const V3 p0{src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]};
        const float yn = p0.y * inv_sc, axn = std::fabs(p0.x) * inv_sc, zn = p0.z * inv_sc;
        const float w_pn = smoothstep01(1.504f, 1.520f, yn) * smoothstep01(-0.012f, -0.022f, zn) *
                           (1.0f - smoothstep01(0.032f, 0.044f, axn)) *
                           smoothstep01(-0.35f, -0.70f, dst.normals[i * 3u + 2u]);
        if (w_pn < 0.01f) continue;
        V3 nn{dst.normals[i * 3u], dst.normals[i * 3u + 1u], dst.normals[i * 3u + 2u]};
        const float ny_tgt = 0.22f + 0.14f * smoothstep01(1.518f, 1.534f, yn);
        if (nn.y < ny_tgt) nn.y = nn.y + (ny_tgt - nn.y) * w_pn;
        nn.x *= (1.0f - 0.22f * w_pn * smoothstep01(1.520f, 1.532f, yn));
        nn = norm3(nn);
        dst.normals[i * 3u] = nn.x; dst.normals[i * 3u + 1u] = nn.y; dst.normals[i * 3u + 2u] = nn.z;
      }
      std::vector<V3> upd_n(neck_int_v.size());
      for (int pass = 0; pass < 3; ++pass) {
        bs::parallel_for_range(0u, neck_int_v.size(), [&](size_t b, size_t e) {
          for (size_t k = b; k < e; ++k) {
            const uint32_t i = neck_int_v[k];
            const V3 ncur{dst.normals[i * 3u], dst.normals[i * 3u + 1u], dst.normals[i * 3u + 2u]};
            const V3 p0{src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]};
            const float yn = p0.y * inv_sc, axn = std::fabs(p0.x) * inv_sc, zn = p0.z * inv_sc;
            const float w = smoothstep01(1.498f, 1.514f, yn) * (1.0f - smoothstep01(1.538f, 1.552f, yn)) *
                            smoothstep01(-0.012f, -0.022f, zn) * (1.0f - smoothstep01(0.032f, 0.044f, axn)) *
                            smoothstep01(-0.30f, -0.65f, ext_n[i].z);
            if (w < 0.01f) { upd_n[k] = ncur; continue; }
            V3 navg{0.0f, 0.0f, 0.0f};
            for (uint32_t nb : neck_adj[i]) {
              navg.x += dst.normals[nb * 3u]; navg.y += dst.normals[nb * 3u + 1u]; navg.z += dst.normals[nb * 3u + 2u];
            }
            const float inv_c = 1.0f / static_cast<float>(neck_adj[i].size());
            upd_n[k] = norm3(ncur * (1.0f - 0.50f * w) + (navg * inv_c) * (0.50f * w));
          }
        }, 2048u);
        for (size_t k = 0u; k < neck_int_v.size(); ++k) {
          const uint32_t i = neck_int_v[k];
          dst.normals[i * 3u] = upd_n[k].x; dst.normals[i * 3u + 1u] = upd_n[k].y; dst.normals[i * 3u + 2u] = upd_n[k].z;
        }
      }
    }
    if (do_arm_fair && !arm_int_v.empty()) {
      const int n_passes = is_torso_part ? 3 : 5;
      std::vector<V3> upd_n(arm_int_v.size());
      std::vector<uint8_t> upd_ao(arm_int_v.size());
      for (int pass = 0; pass < n_passes; ++pass) {
        bs::parallel_for_range(0u, arm_int_v.size(), [&](size_t b, size_t e) {
          for (size_t k = b; k < e; ++k) {
            const uint32_t i = arm_int_v[k];
            const V3 ncur{dst.normals[i * 3u], dst.normals[i * 3u + 1u], dst.normals[i * 3u + 2u]};
            const V3 p0{src->positions[i * 3u], src->positions[i * 3u + 1u], src->positions[i * 3u + 2u]};
            const float yn = p0.y * inv_sc, axn = std::fabs(p0.x) * inv_sc;
            const float y_lo = is_torso_part ? 1.24f : 1.00f;
            const float x_hi = is_torso_part ? 0.195f : 0.230f;
            const float w = smoothstep01(y_lo, y_lo + 0.05f, yn) * (1.0f - smoothstep01(1.34f, 1.40f, yn)) *
                            smoothstep01(0.115f, 0.132f, axn) * (1.0f - smoothstep01(x_hi - 0.030f, x_hi, axn)) *
                            smoothstep01(0.35f, -0.05f, ext_n[i].z);
            if (w < 0.01f) { upd_n[k] = ncur; upd_ao[k] = dst.vertex_ao[i]; continue; }
            V3 navg{0.0f, 0.0f, 0.0f};
            float ao_avg = 0.0f;
            for (uint32_t nb : arm_adj[i]) {
              navg.x += dst.normals[nb * 3u]; navg.y += dst.normals[nb * 3u + 1u]; navg.z += dst.normals[nb * 3u + 2u];
              ao_avg += static_cast<float>(dst.vertex_ao[nb]);
            }
            const float inv_cnt = 1.0f / static_cast<float>(arm_adj[i].size());
            upd_n[k] = norm3(ncur * (1.0f - 0.55f * w) + (navg * inv_cnt) * (0.55f * w));
            const float ao_cur = static_cast<float>(dst.vertex_ao[i]);
            upd_ao[k] = static_cast<uint8_t>(std::clamp(std::lround(ao_cur + (ao_avg * inv_cnt - ao_cur) * (0.50f * w)), 92L, 255L));
          }
        }, 2048u);
        for (size_t k = 0u; k < arm_int_v.size(); ++k) {
          const uint32_t i = arm_int_v[k];
          dst.normals[i * 3u] = upd_n[k].x; dst.normals[i * 3u + 1u] = upd_n[k].y; dst.normals[i * 3u + 2u] = upd_n[k].z;
          dst.vertex_ao[i] = upd_ao[k];
        }
      }
    }

    // 4. Hemisected anatomical dissection window (Left +X keeps Living Skin; Right -X exposes SAT/Fascia/Muscles!)
    if (hemisect_mode) {
      std::vector<uint32_t> kept;
      kept.reserve(dst.indices.size() / 2u);
      for (size_t t = 0; t + 2u < dst.indices.size(); t += 3u) {
        const uint32_t i0 = dst.indices[t];
        const uint32_t i1 = dst.indices[t + 1u];
        const uint32_t i2 = dst.indices[t + 2u];
        const float xc =
            (dst.positions[i0 * 3u] + dst.positions[i1 * 3u] + dst.positions[i2 * 3u]) / 3.0f;
        if (xc >= -0.001f * st_scale) {
          kept.push_back(i0);
          kept.push_back(i1);
          kept.push_back(i2);
        }
      }
      dst.indices.swap(kept);
    }

    // Re-soften baked AO gently on living skin so dermal SSS looks natural rather than over-darkened
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const float ao = static_cast<float>(dst.vertex_ao[i]) / 255.0f;
        const float skin_ao = 0.28f + 0.72f * ao;
        dst.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(skin_ao * 255.0f), 92L, 255L));
      }
    }, 8192u);
  };

  if (include_torso) {
    synthesize_one(sat_tor, true, "FMA7163", "Skin_IntegumentTorso", out_tor);
  }
  if (include_limbs) {
    synthesize_one(sat_lmb, false, "FMA7163", "Skin_IntegumentLimbs", out_lmb);
  }

  // 5. Re-unify boundary normals between Skin_IntegumentTorso and Skin_IntegumentLimbs in parallel (bit-exact!)
  if (!out_tor.positions.empty() && !out_lmb.positions.empty()) {
    ParallelNormalWeld seam_w;
    seam_w.build(&out_tor, 1u, &out_lmb, 2u);
    auto apply_n = [&](ProceduralBoneMesh& m) {
      const size_t nv = m.positions.size() / 3u;
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const V3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
          if (const WeldCell* wc = seam_w.find(quant_key(p))) {
            m.normals[i * 3u] = wc->n.x;
            m.normals[i * 3u + 1u] = wc->n.y;
            m.normals[i * 3u + 2u] = wc->n.z;
          }
        }
      }, 4096u);
    };
    apply_n(out_tor);
    apply_n(out_lmb);
  }
}

}  // namespace

SkinBuildResult attach_skin_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const SkinBuildOptions& opt) {
  SkinBuildResult res{};
  res.physio = physiology::evaluate_skin_physiology(genome, genotype, opt.disease_opt, opt.physio_in);

  auto find_part = [&](const char* nm) -> const ProceduralBoneMesh* {
    for (const auto& pt : skel.parts) {
      if (pt.name == nm && !pt.positions.empty() && !pt.indices.empty()) {
        return &pt;
      }
    }
    return nullptr;
  };

  // Remove any previously attached Skin_* layers cleanly before rebuilding
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& pt) {
    return pt.name.rfind("Skin_", 0) == 0;
  });

  if (opt.ensure_underlying_sat &&
      (!find_part("Adipose_TorsoSubcutaneous") || !find_part("Adipose_LimbsGluteal"))) {
    AdiposeFasciaOptions sat_opts = opt.sat_options;
    if (opt.view_mode == SkinViewMode::HemisectedLayerDissection) {
      sat_opts.view_mode = AdiposeFasciaViewMode::FullBody;
    }
    (void)attach_adipose_fascia_to_skeleton(skel, genome, sat_opts);
  }

  const ProceduralBoneMesh* sat_tor = find_part("Adipose_TorsoSubcutaneous");
  const ProceduralBoneMesh* sat_lmb = find_part("Adipose_LimbsGluteal");
  res.conformed_to_live_sat = (sat_tor != nullptr || sat_lmb != nullptr);
  if (!res.conformed_to_live_sat) {
    return res;
  }

  const float st_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.78, 1.30));
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float lean_01 = std::clamp((0.32f - static_cast<float>(genome.metabolic.body_fat_fraction)) / 0.18f, 0.0f, 1.0f);
  const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  CharacterGenotypePreset skin_cp{};
  const bool is_hannah =
      (parse_character_genotype_preset(genotype.preset_id, skin_cp) ||
       parse_character_genotype_preset(genome.preset_id, skin_cp)) &&
      skin_cp == CharacterGenotypePreset::HannahMoeller &&
      age_y < 50.0f;
  const bool hemi = (opt.view_mode == SkinViewMode::HemisectedLayerDissection);
  const bool do_tor = opt.include_torso_skin;
  const bool do_lmb = opt.include_limbs_skin && (opt.view_mode != SkinViewMode::TorsoFocus);

  ProceduralBoneMesh skin_tor{};
  ProceduralBoneMesh skin_lmb{};
  build_skin_layer_from_sat_pair(
      sat_tor, sat_lmb, res.physio.thickness_mm, st_scale, is_male, lean_01, age_y, is_hannah, hemi, do_tor, do_lmb, skin_tor, skin_lmb);

  auto push_part = [&](ProceduralBoneMesh& m) {
    if (m.positions.empty() || m.indices.empty()) return;
    res.total_vertices_added += m.positions.size() / 3u;
    res.total_triangles_added += m.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(m));
  };
  push_part(skin_tor);
  push_part(skin_lmb);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Wrap FULL-edition external perineal/genital cutaneous regions (`SubcutaneousAdipose` -> `HumanSkin` +0.75 mm)
  // while preserving moist mucosal structures (`LipMucosa` +0.25 mm) and exact `morph=1, rig=1` invariance!
  if (do_tor && !hemi) {
    if (const ProceduralBoneMesh* sat_per = find_part("Adipose_PerinealGenital")) {
      ProceduralBoneMesh skin_per = *sat_per;
      skin_per.fma_id = "FMA7163";
      skin_per.name = "Skin_IntegumentPerineal";
      skin_per.material = BoneMaterialKind::HumanSkin;
      skin_per.hounsfield_units = 42.0f;
      const size_t nv = skin_per.positions.size() / 3u;
      if (skin_per.vertex_material.size() != nv) {
        skin_per.vertex_material.assign(nv, static_cast<uint8_t>(BoneMaterialKind::HumanSkin));
      }
      const bool has_n = (skin_per.normals.size() == skin_per.positions.size());
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const uint8_t vm = skin_per.vertex_material[i];
          const bool is_muc = (vm == static_cast<uint8_t>(BoneMaterialKind::LipMucosa));
          if (!is_muc) skin_per.vertex_material[i] = static_cast<uint8_t>(BoneMaterialKind::HumanSkin);
          const float d = (is_muc ? 0.00025f : 0.00075f) * st_scale;
          if (has_n) {
            const V3 n_v = norm3({skin_per.normals[i * 3u], skin_per.normals[i * 3u + 1u], skin_per.normals[i * 3u + 2u]});
            const float px = skin_per.positions[i * 3u] + n_v.x * d;
            const float py = skin_per.positions[i * 3u + 1u] + n_v.y * d;
            const float pz = skin_per.positions[i * 3u + 2u] + n_v.z * d;
            if (std::isfinite(px) && std::isfinite(py) && std::isfinite(pz)) {
              skin_per.positions[i * 3u] = px;
              skin_per.positions[i * 3u + 1u] = py;
              skin_per.positions[i * 3u + 2u] = pz;
            }
          }
        }
      }, 512u);
      push_part(skin_per);
    }
  }
#endif

  return res;
}

SkinAuditReport audit_skin_anatomy(const ProceduralSkeleton& skel, bool is_male) {
  SkinAuditReport rep{};
  const ProceduralBoneMesh* skin_tor = nullptr;
  const ProceduralBoneMesh* skin_lmb = nullptr;
  const ProceduralBoneMesh* sat_tor = nullptr;
  const ProceduralBoneMesh* sat_lmb = nullptr;

  for (const auto& pt : skel.parts) {
    if (pt.positions.empty()) continue;
    if (pt.name.rfind("Skin_", 0) == 0) {
      ++rep.skin_layer_count;
      rep.total_vertices += pt.positions.size() / 3u;
      rep.total_triangles += pt.indices.size() / 3u;
      for (float c : pt.positions) {
        if (!std::isfinite(c)) ++rep.non_finite_verts;
      }
      for (float c : pt.normals) {
        if (!std::isfinite(c)) ++rep.non_finite_verts;
      }
    }
    if (pt.name == "Skin_IntegumentTorso") skin_tor = &pt;
    if (pt.name == "Skin_IntegumentLimbs") skin_lmb = &pt;
    if (pt.name == "Adipose_TorsoSubcutaneous") sat_tor = &pt;
    if (pt.name == "Adipose_LimbsGluteal") sat_lmb = &pt;
  }

  float min_clr_m = 1e9f;
  double back_sum_m = 0.0;
  size_t back_cnt = 0u;
  double fore_sum_m = 0.0;
  size_t fore_cnt = 0u;

  auto measure_pair = [&](const ProceduralBoneMesh* skin, const ProceduralBoneMesh* sat, bool is_tor) {
    if (!skin || !sat || skin->positions.size() != sat->positions.size()) return;
    const size_t nv = skin->positions.size() / 3u;
    constexpr size_t kBlk = 32u;
    struct BlkStat { float min_c = 1e9f; double b_sum = 0.0, f_sum = 0.0; size_t b_cnt = 0u, f_cnt = 0u; };
    std::array<BlkStat, kBlk> bs_arr{};
    bs::parallel_for(0u, kBlk, [&](size_t bi) {
      const size_t i0 = (bi * nv) / kBlk, i1 = ((bi + 1u) * nv) / kBlk;
      auto& st = bs_arr[bi];
      for (size_t i = i0; i < i1; ++i) {
        const V3 ps{skin->positions[i * 3u], skin->positions[i * 3u + 1u], skin->positions[i * 3u + 2u]};
        const V3 pa{sat->positions[i * 3u], sat->positions[i * 3u + 1u], sat->positions[i * 3u + 2u]};
        const float d = len3(ps - pa);
        const bool medial_thigh_contact = (!is_tor && std::fabs(pa.x) < 0.0055f && pa.y < 1.05f);
        if (d > 1e-5f && !medial_thigh_contact) st.min_c = std::min(st.min_c, d);
        if (is_tor && ps.y > 1.18f && ps.y < 1.40f && ps.z < -0.05f && std::fabs(ps.x) < 0.14f) {
          st.b_sum += d; ++st.b_cnt;
        }
        if (!is_tor && ps.y > 0.86f && ps.y < 1.02f && std::fabs(ps.x) > 0.16f) {
          st.f_sum += d; ++st.f_cnt;
        }
      }
    }, 1u);
    for (const auto& st : bs_arr) {
      min_clr_m = std::min(min_clr_m, st.min_c);
      back_sum_m += st.b_sum; back_cnt += st.b_cnt;
      fore_sum_m += st.f_sum; fore_cnt += st.f_cnt;
    }
  };
  measure_pair(skin_tor, sat_tor, true);
  measure_pair(skin_lmb, sat_lmb, false);

  if (min_clr_m < 1e8f) rep.min_sat_clearance_mm = min_clr_m * 1000.0f;
  if (back_cnt > 0u) rep.mean_back_thickness_mm = static_cast<float>((back_sum_m / static_cast<double>(back_cnt)) * 1000.0);
  if (fore_cnt > 0u) rep.mean_forearm_thickness_mm = static_cast<float>((fore_sum_m / static_cast<double>(fore_cnt)) * 1000.0);

  // Measure female suprapubic mons pubis anterior peak height relative to lower anterior commissure
  if (!is_male && skin_tor != nullptr) {
    const size_t nv = skin_tor->positions.size() / 3u;
    float y_nadir = 1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = skin_tor->positions[i * 3u];
      const float y = skin_tor->positions[i * 3u + 1u];
      const float z = skin_tor->positions[i * 3u + 2u];
      if (std::fabs(x) < 0.025f && y > 0.72f && y < 0.86f && std::fabs(z) < 0.040f) {
        y_nadir = std::min(y_nadir, y);
      }
    }
    if (y_nadir < 1e5f) {
      const float y_comm = y_nadir + 0.038f;
      float best_z = -1e9f;
      float y_peak = y_comm;
      for (size_t i = 0; i < nv; ++i) {
        const float x = skin_tor->positions[i * 3u];
        const float y = skin_tor->positions[i * 3u + 1u];
        const float z = skin_tor->positions[i * 3u + 2u];
        if (std::fabs(x) < 0.032f && y >= y_comm && y <= y_nadir + 0.165f && z > best_z) {
          best_z = z;
          y_peak = y;
        }
      }
      rep.female_mons_peak_above_commissure_mm = (y_peak - y_comm) * 1000.0f;
    }
  }

  rep.valid = (rep.skin_layer_count >= 1u && rep.total_vertices > 1000u && rep.total_triangles > 1000u &&
               rep.non_finite_verts == 0u && rep.min_sat_clearance_mm >= 0.45f);
  return rep;
}

}  // namespace bs::anatomy
