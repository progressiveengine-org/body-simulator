// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Internal shared declarations for the modular `src/anatomy/skeleton_ssm/` CT statistical shape
 * model (SSM) engine.
 *
 * Every helper, POD record, and rigid-transform primitive that the SSM translation units share is
 * declared here once inside `bs::anatomy::ssm_detail`; the matching definitions live in
 * `ssm_common.cpp`, `ssm_model_loader_morph.cpp`, `ssm_posture_alignment.cpp`,
 * `ssm_joint_calibration.cpp`, and `ssm_regional_eval.cpp`. The public API is unchanged and still
 * lives in `anatomy/skeleton_ssm.h`.
 */
#pragma once

#include "anatomy/skeleton_ssm.h"
#include "anatomy/dental_atlas.h"
#include "anatomy/myology_atlas.h"
#include "anatomy/organ_atlas.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/face_atlas.h"
#include "anatomy/extremity_atlas.h"
#include "anatomy/skeleton_complementary.h"
#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_cranium22.h"
#include "anatomy/skeleton_ossicles.h"
#include "anatomy/skeleton_pathology.h"
#include "anatomy/skeleton_temporal_micro.h"
#include "anatomy/skeleton_micro_bones.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace bs::anatomy::ssm_detail {

// ---------------------------------------------------------------------------------------------
// Binary little-endian scalar readers for the packed `BSSM0001` payload.
// ---------------------------------------------------------------------------------------------
float read_f32(const uint8_t* p);
uint32_t read_u32(const uint8_t* p);
int16_t read_i16(const uint8_t* p);

// ---------------------------------------------------------------------------------------------
// Vertex-grid LOD decimation record keys (spatial cell + dominant-axis normal bucket).
// ---------------------------------------------------------------------------------------------
struct CellKey {
  int32_t x, y, z;
  int8_t nb;  // Dominant-axis signed normal bucket (0..5) preventing opposite-wall merging on thin bones!
  bool operator==(const CellKey& o) const noexcept { return x == o.x && y == o.y && z == o.z && nb == o.nb; }
};
struct CellKeyHash {
  size_t operator()(const CellKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ull;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ull;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ull;
    h ^= static_cast<uint64_t>(static_cast<uint8_t>(k.nb)) * 2654435761ull;
    return static_cast<size_t>(h);
  }
};

int8_t normal_bucket_6(float nx, float ny, float nz) noexcept;

// ---------------------------------------------------------------------------------------------
// Axis-aligned part bounds (centroid + 6-plane box) used by every posture/joint calibrator.
// ---------------------------------------------------------------------------------------------
struct PartBounds {
  float cx = 0.0f, cy = 0.0f, cz = 0.0f;
  std::array<float, 6> b{1e9f, 1e9f, 1e9f, -1e9f, -1e9f, -1e9f};
  bool valid = false;
};

// ---------------------------------------------------------------------------------------------
// Pure rigid 3D transform: rotation matrix R (row-major 3x3) + translation t.
// ---------------------------------------------------------------------------------------------
struct RigidXform {
  // Pure rigid 3D transform: rotation matrix R (row-major 3x3) + translation t
  float r[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
  float t[3]{0, 0, 0};

  std::array<float, 3> apply_pt(float x, float y, float z) const noexcept {
    return {
        r[0] * x + r[1] * y + r[2] * z + t[0],
        r[3] * x + r[4] * y + r[5] * z + t[1],
        r[6] * x + r[7] * y + r[8] * z + t[2],
    };
  }
  std::array<float, 3> apply_dir(float x, float y, float z) const noexcept {
    return {
        r[0] * x + r[1] * y + r[2] * z,
        r[3] * x + r[4] * y + r[5] * z,
        r[6] * x + r[7] * y + r[8] * z,
    };
  }
};

// ---------------------------------------------------------------------------------------------
// BSSM0001 header JSON field extraction.
// ---------------------------------------------------------------------------------------------
double extract_json_number(const std::string& json, const std::string& key, double fallback = 0.0);
std::string extract_json_string(const std::string& obj, const std::string& key);
std::array<float, 3> extract_json_vec3(const std::string& obj, const std::string& key);

// ---------------------------------------------------------------------------------------------
// Mesh normal / skeleton anchoring helpers.
// ---------------------------------------------------------------------------------------------
void recompute_smooth_normals(ProceduralBoneMesh& mesh);
void center_skeleton_at_origin(ProceduralSkeleton& skel);
void floor_ground_skeleton(ProceduralSkeleton& skel);

// ---------------------------------------------------------------------------------------------
// Rigid transform composition and rigid mesh application.
// ---------------------------------------------------------------------------------------------
RigidXform compose_rigid(const RigidXform& a, const RigidXform& b) noexcept;
RigidXform make_rot_x_pivot(float rad, float py, float pz) noexcept;
void apply_rigid_to_mesh(ProceduralBoneMesh& p, const RigidXform& xf);
void translate_mesh(ProceduralBoneMesh& p, float dx, float dy, float dz);
void rotate_mesh_z(ProceduralBoneMesh& p, float cx, float cy, float c_ang, float s_ang);
void rotate_mesh_y(ProceduralBoneMesh& p, float cx, float cz, float c_ang, float s_ang);

// ---------------------------------------------------------------------------------------------
// Anatomical part-name predicates.
// ---------------------------------------------------------------------------------------------
bool starts_with(const std::string& s, const char* prefix);
bool ends_with_cstr(const std::string& n, const char* suf);
bool is_foot_part_side(const std::string& n, const char* suf);
bool is_below_knee_side(const std::string& n, const char* suf);
bool is_leg_part_side(const std::string& n, const char* suf);
bool is_hand_part_side(const std::string& n, const char* suf);
bool is_forearm_and_hand_side(const std::string& n, const char* suf);
bool is_arm_part_side(const std::string& n, const char* suf);
bool is_shoulder_and_arm_side(const std::string& n, const char* suf);
bool is_lower_body_part(const std::string& n);

// ---------------------------------------------------------------------------------------------
// CT part bounds, robust quantiles, and supine-CT head/jaw unyaw.
// ---------------------------------------------------------------------------------------------
PartBounds compute_part_bounds(const ProceduralBoneMesh& p);
float quantile_of(std::vector<float>& vals, float q01);
void unyaw_ct_head_and_jaw(
    ProceduralBoneMesh* hd,
    ProceduralBoneMesh* jw,
    const ProceduralBoneMesh* c1,
    float target_mid_x);

// ---------------------------------------------------------------------------------------------
// Standing posture, costovertebral seating, allometric and adult-aging calibration passes.
// ---------------------------------------------------------------------------------------------
void align_standing_full_skeleton_plumb(ProceduralSkeleton& skel);
void align_thoracic_cage_level(ProceduralSkeleton& skel);
void seat_posterior_floating_rib_heads(ProceduralSkeleton& skel);
void calibrate_standing_major_joints(ProceduralSkeleton& skel, const BodyGenome& genome);
void apply_ansur2_allometric_calibration(
    ProceduralSkeleton& skel, const BodyGenome& genome, const OsteologyDimorphismProfile& dim);
void apply_hierarchical_adult_aging(ProceduralSkeleton& skel, const BodyGenome& genome);

}  // namespace bs::anatomy::ssm_detail
