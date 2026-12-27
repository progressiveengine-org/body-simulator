// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared 3D math, bone-surface raycasting, medullary centerline extraction,
 * watertight orthopedic hardware builder (`HardwareBuilder`), and internal
 * surgical procedure handler declarations for `src/anatomy/surgery/`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_fracture.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_surgery.h"

namespace bs::anatomy::surgery_detail {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3f operator+(Vec3f a, Vec3f b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(Vec3f a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3f a, Vec3f b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross3(Vec3f a, Vec3f b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3f a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3f norm3(Vec3f a, Vec3f fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : fb;
}
inline Vec3f lerp3(Vec3f a, Vec3f b, float t) noexcept { return a + (b - a) * t; }

inline void ortho_basis(Vec3f axis, Vec3f& u, Vec3f& v) noexcept {
  const Vec3f a = norm3(axis);
  const Vec3f ref = (std::fabs(a.y) < 0.85f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
  u = norm3(cross3(ref, a));
  v = cross3(a, u);
}

// Bone bounds, surface probing, plate frames & centerline extraction (`surgery_geometry_hardware.cpp`)
struct BBox3 {
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f ctr{0.0f, 0.0f, 0.0f};
  Vec3f span{0.01f, 0.01f, 0.01f};
};

BBox3 compute_bbox(const ProceduralBoneMesh& m) noexcept;
const ProceduralBoneMesh* find_part(const ProceduralSkeleton& skel, const std::string& name) noexcept;

struct RayHit {
  float t = 0.0f;
  Vec3f pos{};
  Vec3f norm{};
};
void raycast_mesh_line(const ProceduralBoneMesh& m, Vec3f orig, Vec3f dir, std::vector<RayHit>& hits);

struct SurfaceProbe {
  bool hit = false;
  Vec3f near_pos{};
  Vec3f near_norm{};
  Vec3f far_pos{};
  float bicortical_thickness_m = 0.025f;
};
SurfaceProbe probe_bone_surface(const ProceduralBoneMesh& m, Vec3f orig, Vec3f out_dir,
                                float fallback_thick_m = 0.024f);

struct FirstSolidChord {
  bool hit = false;
  float t_entry = 0.0f;       // Distance from head_pos to near cortex
  float wall_thick_m = 0.0f;  // Exact single-wall bone thickness (t_exit - t_entry)
  float total_len_m = 0.0f;   // Exact distance from head_pos to far cortex (t_exit)
};
FirstSolidChord measure_first_solid_chord(
    const ProceduralBoneMesh& m, Vec3f head_pos, Vec3f dir_into_bone, float fallback_thick_m);

struct PlateFrame {
  Vec3f pos{};
  Vec3f tang{};
  Vec3f side{};
  Vec3f up{};
};
std::vector<PlateFrame> build_zero_clip_plate_frames(
    const std::vector<const ProceduralBoneMesh*>& bones,
    std::vector<Vec3f> spine,
    std::vector<Vec3f> normals,
    float half_w,
    int smooth_passes = 2);

std::vector<Vec3f> extract_long_bone_centerline_y(
    const ProceduralBoneMesh& m, int n_pts, float u0, float u1);
std::vector<Vec3f> extract_bone_centerline_x(
    const ProceduralBoneMesh& m, int n_pts, float u0, float u1, bool left_to_right);

// High-precision watertight orthopedic hardware geometry builder (`surgery_geometry_hardware.cpp`)
struct HardwareBuilder {
  ProceduralBoneMesh mesh;
  uint8_t default_jid = 0u;

  HardwareBuilder(const std::string& name, BoneMaterialKind mat, float hu, uint8_t jid);
  uint32_t add_v(Vec3f p, Vec3f n, uint8_t ao = 232u);
  void add_tri(uint32_t a, uint32_t b, uint32_t c);
  void add_quad(uint32_t a, uint32_t b, uint32_t c, uint32_t d);
  void add_sphere(Vec3f c, float r, int stacks = 14, int slices = 20, uint8_t ao = 240u);
  void add_lathe(Vec3f origin, Vec3f axis, const std::vector<float>& z_prof,
                 const std::vector<float>& r_prof, const std::vector<uint8_t>& ao_prof,
                 int slices = 16);
  void add_orthopedic_screw(
      Vec3f head_pos, Vec3f dir_into_bone, float total_len_m,
      float shaft_r, float head_r, float head_h,
      float thread_pitch_m, float threaded_frac, bool with_washer = false, int slices = 14);
  void add_swept_tube(const std::vector<Vec3f>& pts, const std::vector<float>& radii,
                      int slices = 16, bool cap_ends = true, uint8_t ao = 236u);
  void add_oriented_box(Vec3f ctr, Vec3f ax_x, Vec3f ax_y, Vec3f ax_z,
                        float hx, float hy, float hz, uint8_t ao = 230u);
  void add_conformal_plate_frames(
      const std::vector<PlateFrame>& frames,
      float half_width_m,
      float thickness_m,
      int n_holes,
      float standoff_m = 0.0006f);
  void add_conformal_plate(
      const std::vector<Vec3f>& spine,
      const std::vector<Vec3f>& normals,
      float half_width_m,
      float thickness_m,
      int n_holes,
      float standoff_m = 0.0006f);
  void add_pedicle_tulip(Vec3f base_pos, Vec3f screw_out_dir, Vec3f rod_dir,
                         float outer_r = 0.0056f, float height_m = 0.0135f);
  void add_hemispherical_cup(Vec3f ctr, Vec3f open_dir, float r_inner, float r_outer,
                             int rings = 10, int slices = 22);
};

void push_hardware_mesh(
    ProceduralSkeleton& skel,
    HardwareBuilder&& hb,
    SurgeryReport& rep,
    const std::string& category,
    const std::string& alloy,
    float length_mm,
    float diameter_mm,
    float mass_g,
    Vec3f anchor);
bool is_right_distal_leg_part(const std::string& name, bool right_side) noexcept;
uint32_t count_entheses_for_bones(
    const ProceduralSkeleton& skel, const BodyGenome& genome,
    const std::vector<std::string>& bone_names);

// Procedure-specific surgical builders
void apply_pelvis_tile_c_orif(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_spine_pedicle_fusion(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_spine_laminectomy(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_cranium_craniotomy(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_femur_intramedullary_nail(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_femur_lcp_plate(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_tibia_nail_fibula_plate(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_clavicle_lcp_plate(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_total_hip_arthroplasty(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_transfemoral_amputation(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);
void apply_rib_partial_resection(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap);

}  // namespace bs::anatomy::surgery_detail
