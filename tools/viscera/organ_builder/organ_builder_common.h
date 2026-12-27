// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Internal shared header for the modular Clinical MRI Visceral Organ Atlas Builder
 * (`bs_organ_builder`, output `vault_staging/bodyparts3d/bs_organ_atlas.bin`, `BORG0001`).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"

namespace bs::organ_builder_detail {

constexpr double kPi = 3.14159265358979323846;

struct D3 {
  double x = 0.0, y = 0.0, z = 0.0;
  D3 operator+(const D3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  D3 operator-(const D3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  D3 operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
};

inline double dot3(const D3& a, const D3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline D3 cross3(const D3& a, const D3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double len3(const D3& a) noexcept { return std::sqrt(std::max(0.0, dot3(a, a))); }
inline D3 norm3(const D3& a) noexcept {
  const double l = len3(a);
  return (l > 1e-12) ? (a * (1.0 / l)) : D3{0.0, 1.0, 0.0};
}

std::string to_lower(std::string_view s);

struct TriMesh {
  std::vector<D3> verts;
  std::vector<std::array<uint32_t, 3>> tris;
};

bool load_bp3d_obj(const std::filesystem::path& path, TriMesh& out);
void append_mesh(TriMesh& dst, const TriMesh& src);
void strip_flat_cap_at_y(TriMesh& m, double y_plane, double tol);
void clip_mesh_above_y(TriMesh& m, double y_min, bool add_bottom_cap);
void clip_mesh_below_y(TriMesh& m, double y_max);

// ================================================================================================
// Garland-Heckbert QEM Mesh Simplifier & Surface Processing
// ================================================================================================
struct Quadric {
  double q[10]{};
  void add_plane(double a, double b, double c, double d, double w = 1.0) noexcept;
  Quadric operator+(const Quadric& o) const noexcept;
  double eval(const D3& p) const noexcept;
};

void weld_duplicate_verts(TriMesh& m, double eps = 1e-6);
void simplify_qem(TriMesh& m, size_t target_tris);
void taubin_smooth(TriMesh& m, int iters, double lambda = 0.34, double mu = -0.35);
std::vector<D3> compute_normals(const TriMesh& m);
double compute_signed_volume_cm3(const TriMesh& m);
void subdivide_once_smooth(TriMesh& m, int smooth_iters);

// ================================================================================================
// 3D Thin-Plate Spline (TPS) Thoracic Cage Registration & Landmark Extraction
// ================================================================================================
struct Tps3D {
  std::vector<D3> ctrl;
  std::vector<D3> w;
  D3 a0{}, ax{}, ay{}, az{};

  bool fit(const std::vector<D3>& src, const std::vector<D3>& dst, double reg = 3.0e-3);
  D3 eval(const D3& p) const noexcept;
};

std::string map_bp3d_thorax_bone_to_os(const std::string& raw_name);
std::vector<D3> extract_thorax_bone_landmarks(const std::vector<D3>& pts, const std::string& os_name);

// ================================================================================================
// Spatial Hash for Cortical Bone Clearance & Epicardial Adhesion
// ================================================================================================
struct SurfaceGrid {
  double cell = 0.008;
  struct Sample { D3 pos; D3 norm; };
  std::vector<Sample> samples;
  std::unordered_map<int64_t, std::vector<uint32_t>> bins;

  static int64_t key(int ix, int iy, int iz) noexcept;
  void add(const D3& p, const D3& n);
  bool nearest(const D3& q, double max_r, D3& out_p, D3& out_n, double& out_d) const;
};

SurfaceGrid build_thorax_bone_grid(const bs::anatomy::ProceduralSkeleton& sk);
size_t enforce_thoracic_bone_clearance(
    std::vector<D3>& verts,
    const std::vector<std::array<uint32_t, 3>>& tris,
    const SurfaceGrid& bone_grid,
    const D3& mediastinum_ctr,
    double min_clr_m,
    bool use_surface_normal_only);

// ================================================================================================
// Crevice & Sulcus Ambient Occlusion Baking
// ================================================================================================
std::vector<uint8_t> bake_organ_ao(const TriMesh& m, const std::vector<D3>& nrm);

// ================================================================================================
// Binary Serialization Helpers & Shared Quantization / Skinning Utilities
// ================================================================================================
template <typename T>
void write_pod(std::ofstream& out, const T& v) {
  out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
void write_str(std::ofstream& out, const std::string& s);

void quantize_vec3(const std::vector<D3>& base, const std::vector<D3>& tgt, bool is_delta,
                   float& out_scale, std::vector<int16_t>& out_q);

std::unordered_map<std::string, std::vector<D3>> collect_os_bones(
    const bs::anatomy::ProceduralSkeleton& sk);
double bone_y_impl(const std::unordered_map<std::string, std::vector<D3>>& os_f23,
                   const std::string& nm, double fallback);
D3 centroid_of(const std::vector<D3>& pts);
std::vector<D3> extract_pelvis_lm(const std::vector<D3>& pts, double side_sgn);
std::vector<std::string> get_fma_fjs_impl(
    const std::unordered_map<std::string, std::vector<std::string>>& fma_to_els,
    const std::filesystem::path& obj_dir,
    const std::string& fma,
    const std::unordered_set<std::string>& excl);

void assign_spine_skin_impl(const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s,
                            double y_l3, double y_t11, double y_t1, double y_c5);
void assign_abdominopelvic_skin_impl(const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s,
                                     double y_l5_f23, double y_l3, double y_t11,
                                     double y_t1, double y_c5);

// ================================================================================================
// Diaphragm Underside Seating & Abdominopelvic GI Bone Clearance Grid
// ================================================================================================
struct DiaphUndersideField {
  enum { kN = 56 };
  double x_mn = -0.17, x_mx = 0.17, z_mn = -0.15, z_mx = 0.17;
  std::vector<std::vector<double>> hm;
  bool valid = false;

  void build(const std::vector<D3>& dpts);
  double eval(double x, double z) const;
};

void seat_below_diaphragm(std::vector<D3>& pts, const std::vector<std::array<uint32_t, 3>>& tris,
                          const DiaphUndersideField& duf, double margin_m);

struct GiBoneGrid {
  double cell = 0.008;
  struct Sample { D3 pos; D3 norm; uint8_t is_axial; };
  std::vector<Sample> samples;
  std::unordered_map<int64_t, std::vector<uint32_t>> bins;
  D3 pelv_ctr{0.0, -0.02, 0.01};

  void build(const bs::anatomy::ProceduralSkeleton& sk);
  bool nearest(const D3& q, double max_r, Sample& out_s, double& out_d) const;
};

struct GiTpsData {
  Tps3D tps_gi_f23, tps_gi_m25, tps_gi_f85;
  bool has_gi_tps = false;
  double y_l1_bp = 1.075, y_l3_bp = 1.010;
  double y_l5_f23 = 0.065;
  GiBoneGrid gbone_f23, gbone_m25, gbone_f85;
};

D3 eval_gi_tps_impl(const D3& v, const Tps3D& t_upper, const Tps3D& t_lower, const GiTpsData& gi);
size_t enforce_gi_bone_clearance(std::vector<D3>& pts,
                                 const std::vector<std::array<uint32_t, 3>>& tris,
                                 const GiBoneGrid& gb, const D3& abd_c,
                                 double clr_m, bool is_tube);

// ================================================================================================
// Shared OrganBuilder Pipeline State & Wave Entry Points
// ================================================================================================
struct OrganBuilderState {
  // Inputs & skeleton maps
  std::filesystem::path obj_dir;
  const bs::anatomy::ProceduralSkeleton* sk_f23 = nullptr;
  const bs::anatomy::ProceduralSkeleton* sk_m25 = nullptr;
  const bs::anatomy::ProceduralSkeleton* sk_f85 = nullptr;
  std::unordered_map<std::string, std::vector<D3>> os_f23;
  std::unordered_map<std::string, std::vector<D3>> os_m25;
  std::unordered_map<std::string, std::vector<D3>> os_f85;
  std::unordered_map<std::string, std::vector<D3>> bp_bones;
  std::unordered_map<std::string, std::vector<std::string>> fma_to_els;

  // Thoracic TPS & bone grids
  std::vector<D3> s_lm, tf_lm, tm_lm, ta_lm;
  Tps3D tps_f23, tps_m25, tps_f85;
  SurfaceGrid bone_f23, bone_m25, bone_f85;

  // Live spine Y-levels for smooth 2-bone LBS joint skinning
  double y_l3 = 0.14;
  double y_t11 = 0.25;
  double y_t1 = 0.49;
  double y_c5 = 0.56;

  // Wave 1 heart anatomical frame
  D3 heart_ctr_f23{0.025, 0.345, 0.040};
  D3 heart_ctr_m25{0.026, 0.360, 0.042};
  D3 heart_ctr_f85{0.025, 0.320, 0.036};
  D3 heart_apex_f23{0.070, 0.295, 0.085};
  D3 heart_base_f23{0.005, 0.385, 0.015};
  D3 heart_axis_f23 = norm3(heart_apex_f23 - heart_base_f23);

  // Wave 2 -> Wave 3 diaphragm & F23->M25/F85 TPS
  Tps3D tps_f23_to_m25, tps_f23_to_f85;
  bool has_f23_tps = false;
  std::vector<D3> diaph_pf, diaph_pm, diaph_pa;
  D3 diaph_ctr_f23{0.0, 0.255, 0.015};

  // Wave 3 -> Wave 4/5 abdominopelvic geometry
  DiaphUndersideField duf_f23, duf_m25, duf_f85;
  D3 abd_ctr_f23{}, abd_ctr_m25{}, abd_ctr_f85{};

  // Wave 4 -> Wave 5/7 abdominopelvic TPS & bone grid
  GiTpsData gi_tps;

  // Output accumulators
  std::vector<bs::anatomy::OrganAtlasStructure> built;
  size_t total_tris_out = 0u;
  size_t total_bone_pushes = 0u;
};

struct RespiratoryBuildContext {
  double diaph_top_r = 0.290;
  double diaph_top_l = 0.275;
  std::array<std::vector<D3>, 5> lobe_bronch_pts_f23;  // 0=RU, 1=RM, 2=RL, 3=LU, 4=LL
  std::vector<D3> trachea_pts_f23;
  D3 hilum_r_f23{-0.042, 0.395, 0.005};
  D3 hilum_l_f23{+0.048, 0.392, 0.002};
  std::array<size_t, 5> lobar_bronch_built_idx = {SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX};
  std::array<std::vector<D3>, 5> lobar_bronch_pf_store;
  std::array<std::vector<D3>, 5> lobar_bronch_pm_store;
  std::array<std::vector<D3>, 5> lobar_bronch_pa_store;
};

struct Wave1Spec {
  std::string key;
  std::string fma_id;
  std::string name;
  bs::anatomy::CardiacStructureRole role;
  bs::anatomy::BoneMaterialKind mat;
  int8_t side;
  float hu;
  size_t target_tris;
  int taubin_iters;
  std::vector<std::string> fj_ids;
};

D3 eval_resp_delta_impl(const D3& p, int8_t side_hint,
                        const RespiratoryBuildContext& rctx,
                        double y_t1);

void build_wave1_thorax(OrganBuilderState& st);
void build_wave2_respiratory(OrganBuilderState& st);
void build_wave2_lungs(OrganBuilderState& st, RespiratoryBuildContext& rctx);
void build_wave3_hepatobiliary(OrganBuilderState& st);
void build_wave4_gi(OrganBuilderState& st);
void build_wave5_renal(OrganBuilderState& st);
void build_wave6_cns(OrganBuilderState& st);
void build_wave7_endocrine_repro(OrganBuilderState& st);
void build_wave8_lymphatic(OrganBuilderState& st);

std::array<float, 3> calc_ref_med(const bs::anatomy::ProceduralSkeleton& sk);
bool write_organ_atlas_bin(
    const std::filesystem::path& out_path,
    const std::vector<bs::anatomy::OrganAtlasStructure>& built,
    const std::array<float, 3>& ref_med_f23,
    const std::array<float, 3>& ref_med_m25,
    const std::array<float, 3>& ref_med_f85,
    size_t total_tris_out,
    size_t total_bone_pushes);

}  // namespace bs::organ_builder_detail
