// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared math helpers and internal builder declarations for the modular
 * `src/anatomy/reproductive/` sub-millimeter reproductive anatomy subsystem.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/reproductive_submm.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy::repro_detail {

#if BS_EDITION_FULL

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& v) { return std::sqrt(std::max(0.0f, dot3(v, v))); }
inline V3 norm3(const V3& v) {
  const float l = len3(v);
  return (l > 1e-8f) ? V3{v.x / l, v.y / l, v.z / l} : V3{0.0f, 1.0f, 0.0f};
}
inline V3 lerp3(const V3& a, const V3& b, float t) { return a + (b - a) * t; }
inline float smoothstep01(float t) {
  const float c = std::clamp(t, 0.0f, 1.0f);
  return c * c * (3.0f - 2.0f * c);
}

// Shared geometry & organ submesh primitives (`reproductive_primitives.cpp`)
void append_submesh(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& pts,
    const std::vector<uint32_t>& tris,
    const std::vector<uint8_t>& mat_v,
    const std::vector<uint8_t>& ao_v,
    uint8_t j_pelv);
std::vector<V3> resample_catmull_rom(const std::vector<V3>& ctrl, int out_n);
void append_smooth_tube(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& path,
    const std::vector<float>& rx,
    const std::vector<float>& ry,
    int segs,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv,
    bool clip_x_neg = false,
    float clip_x_plane = 0.0f);
void append_round_tube(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& path,
    const std::vector<float>& r,
    int segs,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv,
    bool clip_x_neg = false,
    float clip_x_plane = 0.0f);
void append_ellipsoid(
    ProceduralBoneMesh& mesh,
    const V3& ctr,
    V3 ex,
    V3 ey,
    V3 ez,
    int lat,
    int lon,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv);
void append_bilaminar_peritoneal_sheet(
    ProceduralBoneMesh& mesh,
    const std::vector<V3>& grid,
    int nu,
    int nv,
    float thickness_m,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv);
void append_follicular_ovary(
    ProceduralBoneMesh& mesh,
    const V3& ctr,
    V3 ex,
    V3 ey,
    V3 ez,
    float cycle_day,
    float age_u,
    float sgn,
    bool hemisect_cutaway,
    uint8_t j_pelv);

struct CaudaExit {
  V3 pos;
  V3 tang;
};

void append_coiled_seminal_vesicle(
    ProceduralBoneMesh& mesh,
    const V3& sv_base,
    const V3& sv_tip,
    float sgn,
    float h_scale,
    bool show_honeycomb_cut,
    uint8_t j_pelv);
CaudaExit append_testis_epididymis_cord(
    ProceduralBoneMesh& mesh,
    const V3& testis_ctr,
    const V3& inguinal_ring,
    float sgn,
    float h_scale,
    bool hemisect_cutaway,
    uint8_t j_pelv);

// Female internal reproductive builders (`female_uterocervix_vagina.cpp`, `female_adnexa.cpp`)
void build_female_uterocervix_vagina_submm(
    ProceduralBoneMesh& out_mesh,
    const V3& cervix_base,
    const PelvicReproFrame& pf,
    float scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv);
void build_female_adnexa_submm(
    ProceduralBoneMesh& out_mesh,
    const V3& cervix_base,
    const PelvicReproFrame& pf,
    float scale_lin,
    float ovary_scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv);

#endif  // BS_EDITION_FULL

}  // namespace bs::anatomy::repro_detail
