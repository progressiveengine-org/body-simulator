// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared math primitives, mesh builders, dental/tooth geometry helpers, and internal
 * category dispatch declarations for the modular `src/anatomy/pathology/` subsystem.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "anatomy/skeleton_pathology.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy::pathology_detail {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

// Core math and hashing helpers
// Core math and hashing helpers (defined in pathology_neoplastic.cpp)
Vec3f cross3(const Vec3f& a, const Vec3f& b) noexcept;
float len3(const Vec3f& a) noexcept;
Vec3f norm3(const Vec3f& a) noexcept;
float det_hash(uint32_t s) noexcept;

struct BoneBBox {
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f ctr{0.0f, 0.0f, 0.0f};
  bool valid = false;
};
struct ToothCluster {
  std::vector<uint8_t> mask;
  Vec3f ctr{0.0f, 0.0f, 0.0f};
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f occ_pt{0.0f, 0.0f, 0.0f};
  Vec3f out_dir{0.0f, 0.0f, 1.0f};
  size_t count = 0u;
};

// Core mesh and geometry builder declarations
void recompute_mesh_normals(ProceduralBoneMesh& m);
BoneBBox compute_bone_bbox(const ProceduralBoneMesh& m);
std::pair<Vec3f, float> compute_slice_center_radius(
    const ProceduralBoneMesh& m, float y0, float y1);
void append_lobulated_mass(
    ProceduralBoneMesh& dst, const Vec3f& center, const Vec3f& radii, int lat_segs,
    int lon_segs, float lobe_amp, uint8_t ao_val, uint8_t jid, uint32_t seed);
void append_sunburst_spicule(
    ProceduralBoneMesh& dst, const Vec3f& origin, const Vec3f& dir_in, float length_m,
    float base_radius_m, int sides, uint8_t jid);
void append_codman_periosteal_cuff(
    ProceduralBoneMesh& dst, const Vec3f& center, float r_narrow, float r_flared,
    float y_narrow, float y_flared, int segs, uint8_t jid);
void append_syndesmophyte_ring(
    ProceduralBoneMesh& dst, const Vec3f& c_bot, const Vec3f& c_top,
    float rx, float rz, float bulge_m, int segs, uint8_t jid);
void synthesize_long_bone_osteosarcoma(
    ProceduralSkeleton& skel, const std::string& host_bone_name, const std::string& tumor_name,
    const std::string& lytic_name, float y_frac_from_bottom, float severity, uint8_t jid);
void append_organic_bony_tube(
    ProceduralBoneMesh& dst, const std::vector<Vec3f>& pts, const std::vector<float>& rx,
    const std::vector<float>& ry, int segs, uint8_t ao_val, uint8_t jid);
ProceduralBoneMesh* find_bone_mut(ProceduralSkeleton& skel, const char* name);

// Dental geometry helpers
Vec3f resolve_fdi_tooth_crown_point(const ProceduralBoneMesh& enamel, uint8_t fdi, bool is_lower);
ToothCluster extract_single_tooth_cluster(
    const ProceduralBoneMesh& enamel, uint8_t fdi, bool is_lower);
void remove_masked_triangles(ProceduralBoneMesh& mesh, const std::vector<uint8_t>& mask);
void remove_natural_root_at(ProceduralSkeleton& skel, bool is_lower, const Vec3f& crown_ctr);
void append_threaded_titanium_implant(
    ProceduralBoneMesh& dst, const Vec3f& crest_pt, float root_dir_y, float len_m, float rad_m,
    int n_threads, uint8_t jid);
void append_endo_gutta_percha(
    ProceduralBoneMesh& dst, const Vec3f& crown_ctr, float root_dir_y, bool is_molar, uint8_t jid);
void append_conformal_tooth_crown_shell(
    ProceduralBoneMesh& dst, const ProceduralBoneMesh& enamel, const ToothCluster& tc,
    float inflate_m, uint8_t ao_val, uint8_t jid);

// Category evaluators (eval_single_pathology_layer dispatch)
void eval_neoplastic_cases(
    SkeletalPathologyKind kind, PathologyBiomechImpact& r, double sev, bool is_female,
    double age) noexcept;
void eval_musculoskeletal_cases(
    SkeletalPathologyKind kind, PathologyBiomechImpact& r, const BodyGenome& g,
    const SkeletalPathologySpec& sp, double sev, bool is_female, double age) noexcept;
void eval_dental_enamel_cases(
    SkeletalPathologyKind kind, PathologyBiomechImpact& r, const SkeletalPathologySpec& sp,
    double sev, double age) noexcept;
void eval_dental_restorative_cases(
    SkeletalPathologyKind kind, PathologyBiomechImpact& r, const SkeletalPathologySpec& sp,
    double sev, double age) noexcept;

// Category mesh appliers (apply_single_pathology_layer dispatch)
void apply_neoplastic_layer(
    ProceduralSkeleton& skel, SkeletalPathologyKind kind, const SkeletalPathologySpec& sp,
    float sev);
void apply_musculoskeletal_layer(
    ProceduralSkeleton& skel, SkeletalPathologyKind kind, const SkeletalPathologySpec& sp,
    const PathologyBiomechImpact& imp, float sev);
void apply_dental_enamel_layer(
    ProceduralSkeleton& skel, SkeletalPathologyKind kind, const SkeletalPathologySpec& sp,
    const PathologyBiomechImpact& imp, float sev);
void apply_dental_restorative_layer(
    ProceduralSkeleton& skel, SkeletalPathologyKind kind, const SkeletalPathologySpec& sp,
    float sev);

}  // namespace bs::anatomy::pathology_detail
