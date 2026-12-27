// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared internal declarations for the Phase 6A live substrate-conformal deep fascia,
 * subcutaneous adipose (SAT), mammary, facial fat pad, structural visceral pad and
 * perineal/genital fat layer synthesizers.
 *
 * Every translation unit in `anatomy/adipose/` owns exactly one functional seam:
 *   - `adipose_geometry.cpp`              part bboxes, snapping, surface sampling, normals, AO
 *   - `adipose_substrate_grid.cpp`        12 mm spatial-hash live muscle/ligament/bone/organ grid
 *   - `adipose_tissue_mesh.cpp`           organic pad / facial compartment / fibrous tube emitters
 *   - `adipose_manifold_emit.cpp`         regional SAT thickness, manifold subset, fallback shells
 *   - `adipose_full_edition_layers.cpp`   FULL-edition verified grid surface + perineal anatomy
 *   - `adipose_body_envelope.cpp`         standing spine, manifold scaffolding, deep fascia shell
 *   - `adipose_torso_sat.cpp`             subcutaneous adipose relief & live breast-apex coupling
 *   - `adipose_mammary_and_assembly.cpp`  mammary tree, facial pads, structural pads, assembly
 *   - `adipose_fascia_attach.cpp`         public entry points and audit report
 *
 * All public entry points keep the exact `morph=1, rig=1` topology contract declared by
 * `anatomy/adipose_fascia_system.h`; the numerical behavior below is unchanged.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"
#include "physiology/adipose_fascia_physiology.h"

namespace bs::anatomy {
namespace adipose_detail {

// ------------------------------------------------------------------------------------------------
// Small vector math shared by every seam (inline, zero-cost).
// ------------------------------------------------------------------------------------------------
inline constexpr float kPi = 3.14159265358979323846f;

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
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a * (1.0f - t) + b * t; }
inline float clamp01(float x) noexcept { return std::clamp(x, 0.0f, 1.0f); }

/// Smooth Hermite ramp with a degenerate-interval guard (bit-identical to the historic helper).
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float denom = (std::fabs(e1 - e0) < 1e-6f) ? ((e1 >= e0) ? 1e-6f : -1e-6f) : (e1 - e0);
  const float t = clamp01((x - e0) / denom);
  return t * t * (3.0f - 2.0f * t);
}

/// Authentic Mallucci & Branford (2012) 45/55 Gravity-Draped Breast Elevation Field (C2 continuous,
/// tapering seamlessly to 0 at chest wall -> ZERO glued-on oval seam, ZERO Tail-of-Spence horns,
/// ZERO high-BF slits, ZERO male chest Z-fighting!). Shared by the SAT and mammary seams.
inline float gravity_draped_breast_offset(
    float u_norm, float cph, float sph, bool is_male, float mam_proj) noexcept {
  if (is_male || u_norm >= 1.0f) return 0.0f;
  const float u = clamp01(u_norm);
  const float c = std::cos(u * 0.5f * kPi);
  const float smooth_edge = (1.0f - smoothstep01(0.72f, 1.0f, u));
  const float lower_full = 1.0f + 0.28f * clamp01(-sph) * std::sin(u * kPi);
  const float upper_slope = 1.0f - 0.24f * clamp01(sph) * std::pow(u, 0.78f);
  const float lat_full = 1.0f + 0.07f * cph * std::sin(u * kPi);
  const float base_h = (0.42f * std::pow(std::max(0.0f, c), 1.15f) + 0.58f * c * c) *
                       (0.35f + 0.65f * smooth_edge);
  return mam_proj * std::max(0.0f, base_h * lower_full * upper_slope * lat_full);
}

// ------------------------------------------------------------------------------------------------
// Part identity, bounding boxes and vertex snapping.
// ------------------------------------------------------------------------------------------------
struct PartBBox {
  size_t part_idx = 0u;
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  V3 ctr{};
  bool ok = false;
};

bool is_adipose_or_fascia_part(const std::string& nm) noexcept;
bool is_musculoskeletal_substrate(const ProceduralBoneMesh& pt) noexcept;

std::unordered_map<std::string, PartBBox> index_all_parts(const ProceduralSkeleton& skel);

bool snap_to_part_vertex(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& name,
    const V3& target,
    float max_dist_m,
    V3& out_pt,
    V3* out_nrm = nullptr);

float min_dist_between_parts_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b);

// ------------------------------------------------------------------------------------------------
// Fast 12 mm 3D Spatial-Hash Grid indexing 100% of LIVE underlying muscles, ligaments, bones & organs!
// Enables millisecond-scale normal-guided shrink-wrapping of the seamless MRI body manifold onto
// live underlying musculoskeletal geometry so ANY muscle edit, ligament refinement, or SMMI
// hypertrophy automatically propagates 1:1 into Fascia_DeepInvesting & Subcutaneous Adipose!
// ------------------------------------------------------------------------------------------------
struct LiveSubstrateGrid {
  static constexpr float kCell = 0.014f;  // 14 mm voxel buckets

  struct Sample {
    V3 p;
    V3 n;
    uint8_t jid = 0u;
    uint8_t is_muscle = 0u;
  };

  std::vector<Sample> samples;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;
  std::vector<Sample> head_samples;
  std::vector<V3> bowel_pts;
  float h_scale = 1.0f;
  bool has_live_muscles = false;

  static int64_t cell_key(int ix, int iy, int iz) noexcept;

  static uint32_t region_joint_mask(uint8_t part_region) noexcept;

  void build(const ProceduralSkeleton& skel, const SkeletonRig& rig, float h_sc);

  /// Normal-guided cylindrical directional probe from reference manifold vertex `p_ref` along `n_ref`.
  /// Returns the signed distance `out_s` (in meters, along `n_ref`) to the LIVE outermost underlying
  /// muscle/bone surface within a tight `cyl_r` lateral tube!
  bool probe_live_surface(
      const V3& p_ref,
      const V3& n_ref,
      uint8_t part_region,
      float cyl_r,
      float s_min,
      float s_max,
      float& out_s) const;

  /// Queries anterior (+Z) live chest surface (Pectoralis Major + Ribcage) for retromammary anchoring!
  float sample_anterior_chest_z(float x_q, float y_q, float radius_xy, float fallback_z) const;

  /// Queries anterior (+Z) live bowel surface (Small & Large Intestine) for Greater Omentum draping!
  float sample_anterior_bowel_z(float x_q, float y_q, float radius_xy, float fallback_z) const;

  /// Projects a facial point radially onto the OUTER live skull+facial-muscle surface within an 8.2 mm
  /// ray cylinder using inverse-distance weighting over the outer 4.5 mm shell so Rohrich & Pessa
  /// facial fat compartments curve flush around the zygoma and temporal fossa with ZERO floating edges!
  V3 project_onto_head_surface(const V3& ref_c, const V3& target_p, float offset_m) const;
};

// ------------------------------------------------------------------------------------------------
// Free-form manifold sampling and sculpted anatomical shading.
// ------------------------------------------------------------------------------------------------
float sample_pts_anterior_z(
    const std::vector<V3>& pts,
    float x_q,
    float y_q,
    float radius_xy,
    float fallback_z,
    bool conservative_min = false);

float sample_mesh_anterior_z(
    const ProceduralBoneMesh& m,
    float x_q,
    float y_q,
    float radius_xy,
    float fallback_z);

std::vector<V3> compute_mesh_normals(const std::vector<V3>& pts, const std::vector<uint32_t>& idx);

/// Computes sculpted curvature-based anatomical crevice ambient occlusion directly on a manifold!
/// Convex muscle bellies & fat domes glow cleanly (0.94..1.00); intermuscular clefts, deltopectoral
/// groove, umbilicus, inguinal V-fold, gluteal cleft & infragluteal fold shade richly (0.34..0.62)!
std::vector<uint8_t> bake_manifold_crevice_ao(
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<uint8_t>& crease_tether,
    float crease_gain,
    float curv_gain);

// ------------------------------------------------------------------------------------------------
// Organic tissue mesh accumulator shared by every layer builder.
// ------------------------------------------------------------------------------------------------
struct TissueMeshAccum {
  ProceduralBoneMesh mesh{};

  void init(const char* fma_id, const char* name, BoneMaterialKind mat, float hu);

  /// Appends a smooth sculpted organic pad with verified outward CCW winding & 2-bone LBS!
  void append_sculpted_pad(
      const V3& ctr,
      const V3& ax_u,
      const V3& ax_v,
      float ru,
      float rv,
      float rw,
      int n_lat,
      int n_lon,
      uint8_t ja,
      uint8_t jb,
      float wa,
      BoneMaterialKind mat,
      float wedge_taper = 0.0f,
      float concave_back = 0.0f,
      float lobule_amp = 0.05f,
      float z_clamp_min = -1e9f,
      float z_clamp_max = 1e9f,
      uint8_t base_ao = 232u);

  /// Appends a contoured Rohrich & Pessa (2007) skull/muscle-conformal facial fat compartment
  /// with superellipse polygonal tiling (`shape_pow = 2.0` oval .. `3.4` interlocking tile),
  /// crescent/teardrop modulation, and crisp recessed retaining-ligament septal rim AO!
  void append_facial_compartment(
      const LiveSubstrateGrid& grid,
      const V3& ref_c,
      const V3& ctr_hint,
      const V3& ax_u,
      const V3& ax_v,
      float ru,
      float rv,
      float max_thick_m,
      float base_offset_m,
      float crescent_bend,
      float teardrop_taper,
      uint8_t ja,
      uint8_t jb,
      float wa,
      float shape_pow = 2.6f,
      BoneMaterialKind mat_kind = BoneMaterialKind::SubcutaneousAdipose);

  /// Appends a smooth curved fibrous Cooper retinaculum / lactiferous duct / epicardial fat cord!
  void append_curved_tube(
      const V3& p0,
      const V3& p1,
      const V3& p2,
      float r0,
      float r1,
      uint8_t ja,
      uint8_t jb,
      float wa,
      BoneMaterialKind mat = BoneMaterialKind::DeepFasciaAponeurosis,
      float ampulla_bulge = 0.0f);
};

// ------------------------------------------------------------------------------------------------
// Regional adipose thickness, surgical cutaway window and seamless manifold emitters.
// ------------------------------------------------------------------------------------------------
/// Evaluates peer-reviewed regional ultrasound/MRI subcutaneous adipose thickness (in meters)
/// on the seamless body manifold from `sat_region_id` + anatomical position + bony/crease masks!
float eval_manifold_sat_thickness_m(
    const V3& p,
    const V3& n,
    uint8_t sat_id,
    float lm_thin,
    float cr_tether,
    const physiology::RegionalSatThicknessMm& sat,
    float effective_bf,
    bool is_male,
    float h_sc);

/// Optional surgical mammary cutaway oval window (ONLY active in `MammaryCutaway` mode `a09`!)
struct MammaryCutWindow {
  bool active = false;
  float cx = 0.0f;
  float cy = 0.0f;
  float rx = 0.06f;
  float ry = 0.06f;
};

/// Emits a clean subset of triangles from a unified seamless manifold while copying exact vertex
/// positions AND unified smooth normals -> ZERO visible seam across `Adipose_TorsoSubcutaneous` and
/// `Adipose_LimbsGluteal`! In `hemisect_left_only` dissection mode, straddling triangles are sliced
/// EXACTLY on the sagittal plane `x == 0.0f` and (when `pts_fas_for_bevel` is supplied) bridged
/// cleanly down to the deep investing fascia with a beveled subcutaneous fat cross-section wall.
/// In `MammaryCutaway` mode (`cut_win.active`), carves a beveled surgical window over the right breast.
void emit_unified_manifold_subset(
    const EnvelopeAtlas& atlas,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& ja_clean,
    const std::vector<uint8_t>& jb_clean,
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    const std::vector<uint8_t>& aos,
    BoneMaterialKind mat,
    int region_filter,  // -1 = all, 0 = torso only, 1 = limbs only
    bool hemisect_left_only,
    TissueMeshAccum& acc,
    const std::vector<V3>* pts_fas_for_bevel = nullptr,
    const MammaryCutWindow* cut_win = nullptr);

/// Clean procedural fallback envelope used ONLY if `bs_envelope_atlas.bin` is absent on disk.
void build_fallback_body_shells(
    const LiveSubstrateGrid& grid,
    const SkeletonRig& rig,
    const physiology::RegionalSatThicknessMm& sat,
    float fas_thick,
    float h_sc,
    bool do_fas,
    bool do_tor,
    bool do_lmb,
    bool m_hemi,
    TissueMeshAccum& acc_fas,
    TissueMeshAccum& acc_tor,
    TissueMeshAccum& acc_lmb);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
/// Emits a smooth `n_u x n_v` parametric surface grid with mathematically verified outward CCW winding
/// (against explicit per-vertex outward reference vectors `out_refs`), smooth area-weighted normals,
/// organic baked AO, and fixed topology (`morph=1, rig=1` invariance across sex/age/BF/phenotypes!).
void append_verified_grid_surface(
    TissueMeshAccum& acc,
    const std::vector<V3>& pts,
    const std::vector<V3>& out_refs,
    const std::vector<uint8_t>& aos,
    int n_u,
    int n_v,
    bool wrap_v,
    BoneMaterialKind mat,
    uint8_t j_a,
    uint8_t j_b,
    float w_a,
    const V3& fiber_dir,
    bool is_collapsed);

/// Synthesizes high-resolution (`~1.2-1.8 mm`) FULL-edition adult external perineal & genital anatomy
/// (`Adipose_PerinealGenital`, `FMA20462`), dynamically anchored to the LIVE sculpted `pts_sat_intact`
/// perineal arch & anterior pubic surface with exact `morph=1, rig=1` invariance across sex/age/BF!
/// Clinical references (strictly adults 18-95y):
///   - Female: Lloyd 2005 (BJOG, n=50), Kreklau 2018 (BJOG, n=657), PMC12941697 (2026 labia minora meta)
///   - Male:   Veale et al. 2015 (BJU Int, n=15,521)
size_t build_adult_perineal_genital_layer(
    TissueMeshAccum& acc,
    const std::vector<V3>& pts_sat_intact,
    const std::vector<uint8_t>& pr_clean,
    const V3& sym_c,
    const V3& pelv_c,
    bool is_male,
    float age_y,
    float st_scale,
    const BodyPhenotypeParams& ph,
    uint8_t j_pe);
#endif  // BS_EDITION_FULL

// ------------------------------------------------------------------------------------------------
// Orchestration contexts. Every member is stored by pointer or plain value so both structs stay
// aggregate-initializable, and each seam body can re-declare the historic local names on entry.
// ------------------------------------------------------------------------------------------------
struct AttachContext {
  ProceduralSkeleton* skel = nullptr;
  const BodyGenome* genome = nullptr;
  const AdiposeFasciaOptions* opt = nullptr;
  AdiposeFasciaResult* res = nullptr;
  LiveSubstrateGrid* grid = nullptr;
  const std::unordered_map<std::string, PartBBox>* pm = nullptr;
  const SkeletonRig* rig = nullptr;
  const physiology::RegionalSatThicknessMm* sat = nullptr;

  bool is_male = false;
  float h_sc = 1.0f;
  float age_y = 18.0f;

  uint8_t j_pe = 0u;
  uint8_t j_lu = 0u;
  uint8_t j_th = 0u;
  uint8_t j_cv = 0u;
  uint8_t j_cr = 0u;
  uint8_t j_md = 0u;

  V3 head_c{};
  V3 jaw_c{};
  V3 stern_top{};
  V3 stern_bot{};
  V3 sym_c{};
  V3 pelv_c{};
  float t12_y = 0.0f;
  float l3_y = 0.0f;

  bool m_full = false;
  bool m_hemi = false;
  bool m_mcut = false;
  bool m_peri = false;
  bool do_fas = false;
  bool do_fac = false;
  bool do_tor = false;
  bool do_mam = false;
  bool do_str = false;
  bool do_lmb = false;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  bool do_per = false;
#endif

  float fas_thick = 0.0f;

  TissueMeshAccum* acc_fas = nullptr;
  TissueMeshAccum* acc_fac = nullptr;
  TissueMeshAccum* acc_tor = nullptr;
  TissueMeshAccum* acc_mam = nullptr;
  TissueMeshAccum* acc_str = nullptr;
  TissueMeshAccum* acc_lmb = nullptr;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  TissueMeshAccum* acc_per = nullptr;
#endif

  float mam_rx = 0.0f;
  float mam_ry = 0.0f;
  float mam_proj = 0.0f;
  float ptosis_m = 0.0f;
  float gland_sc = 0.0f;
  float mam_x_off = 0.0f;
  float mam_y_ctr = 0.0f;
  bool used_standing_benv2 = false;
};

struct EnvelopeContext {
  const EnvelopeAtlas* atlas = nullptr;
  size_t nv = 0u;
  bool has_v2 = false;
  float st_scale = 1.0f;
  float bf = 0.0f;

  std::vector<V3> p_ref;
  std::vector<V3> p_anthro;
  std::vector<std::vector<uint32_t>> adj;
  std::vector<uint8_t> is_cuff;
  std::vector<uint8_t> cuff_ring;
  std::vector<uint8_t> pr_clean;
  std::vector<uint8_t> ja_clean;
  std::vector<uint8_t> jb_clean;
  std::vector<V3> pts_fas;
  std::vector<V3> nrm_fas;
  std::vector<uint8_t> ao_fas;
  std::vector<V3> pts_sat_intact;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::vector<uint8_t> pr_clean_saved;
#endif
};

// ------------------------------------------------------------------------------------------------
// Seam entry points (exactly one definition each, in the matching translation unit).
// ------------------------------------------------------------------------------------------------
/// Manifold spine: selects the live atlas envelope or the procedural fallback body shells.
void attach_standing_envelope(AttachContext& ctx, EnvelopeContext& env);

/// 1A. Standing anthropometric target, lean substrate reference, topology scaffolding & cuff rings.
void build_standing_manifold_scaffold(AttachContext& ctx, EnvelopeContext& env);

/// 1B. `Fascia_DeepInvesting` live-conformal shrink-wrapped deep investing fascial shell.
void build_deep_fascia_shell(AttachContext& ctx, EnvelopeContext& env);

/// 1C. `Adipose_TorsoSubcutaneous` + `Adipose_LimbsGluteal` viscoelastic standing SAT relief.
void build_subcutaneous_adipose(AttachContext& ctx, EnvelopeContext& env);

/// 2. `Adipose_MammaryCooper` compound tubuloalveolar glandular tree, ducts & Cooper retinacula.
void build_mammary_glandular_tree(AttachContext& ctx, const EnvelopeContext& env);

/// 3. `Adipose_FacialPads` interlocking Rohrich & Pessa facial fat compartment mosaic.
void build_facial_fat_compartments(AttachContext& ctx);

/// 4. `Adipose_StructuralVisceralPads` perirenal, omental, epicardial, Retzius, Hoffa, Kager, heel.
void build_structural_visceral_pads(AttachContext& ctx);

/// 5 & 6. FULL-edition perineal layer plus final ordered mesh assembly onto the skeleton.
void assemble_adipose_layer_meshes(AttachContext& ctx, const EnvelopeContext& env);

}  // namespace adipose_detail
}  // namespace bs::anatomy
