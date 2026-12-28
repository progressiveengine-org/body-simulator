// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared math helpers, skin substrate descriptors, garment drape parameters, and internal
 * geometry/prop builder declarations for the modular `src/anatomy/clothing/` subsystem.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/clothing_props_system.h"

namespace bs::anatomy::clothing_detail {

constexpr float kPi = 3.14159265358979323846f;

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
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline std::string to_lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}


struct SkinSubstrate {
  std::vector<V3> pos;
  std::vector<V3> nrm;
  std::vector<uint8_t> jid_a;
  std::vector<uint8_t> jid_b;
  std::vector<float> jw_a;
  std::vector<uint8_t> is_torso;  // 1=Torso, 0=Limbs
  std::vector<uint32_t> tris;
};

struct NeckAnchor {
  float cx = 0.0f;
  float cz = -0.012f;
  float rx = 0.068f;
  float rz = 0.066f;
  float y_base = 1.442f;
};


enum class CollarStyle : uint8_t {
  None = 0u,
  RibbedCrewNeck = 1u,
  StandingStormCollar = 2u,
  TurnedDownShirtCollar = 3u,
  DrapedHoodieHood = 4u,
  DrapedShawlCollar = 5u,
};

enum class FootwearStyle : uint8_t {
  HeavyBoots = 0u,
  LowTopSneakersWithCrewSocks = 1u,
  TrailRunningShoes = 2u,
  Barefoot = 3u,
};

enum class HeadwearStyle : uint8_t {
  None = 0u,
  KnitBeanie = 1u,
  FullBalaclava = 2u,
  HoodPulledUp = 3u,
};

struct SkirtSpec {
  float y_waist_h = 1.00f;
  float y_hem_h = 0.62f;
  float offset_m = 0.012f;
  float hem_flare_m = 0.036f;
  float hang_curtain = 0.995f;
  int pleat_count = 0;          // 0 = smooth A-line / cargo; 18-24 = crisp knife/box pleats!
  float pleat_depth_m = 0.0f;
  bool emit_cargo_pockets = false;
  uint8_t primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
};

struct GarmentSpec {
  float y_bottom_h = 0.90f;      // Hem height in normalized (y / h_scale) meters
  float y_top_h = 1.46f;         // Collar/shoulder top height
  float sleeve_min_y_h = 0.85f;  // Lowest sleeve height (0.85 long, 1.04 rolled, 1.24 short, 2.0 sleeveless!)
  bool is_lower_garment = false; // Trousers/jeans mode
  bool open_front = false;       // Open jacket/coat/cardigan/vest with split anterior lapels
  float front_gap_m = 0.042f;    // Half-gap between left & right lapels on open front
  bool v_neck = false;           // V-neck scrub or waistcoat cut
  float v_neck_depth_m = 0.055f;
  float offset_m = 0.008f;       // Minimum radial fabric clearance above live skin
  float sleeve_ease_m = 0.006f;  // Extra radial sleeve ease (relaxed woven jacket/flannel/parka sleeves!)
  float chest_bridge_01 = 0.78f; // 0=form-fitting, 1=flat coat/apron/vest gravity curtain across bust/sternum!
  float hang_stiffness = 0.992f; // Per-bin downward gravity curtain persistence (0.975 tee -> 0.998 rigid coat/apron!)
  float waist_flare_m = 0.015f;  // Natural gravity flare below ribcage/hips
  float hem_flare_m = 0.018f;    // Skirt/coat hem looseness
  float fold_amp_m = 0.0030f;    // Organic 3D gravity + joint crease fold amplitude
  int smooth_iters = 6;
  uint8_t primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
  uint8_t sleeve_mat = 0u;       // Optional distinct sleeve material
  float sleeve_split_y_h = 0.0f;
  bool apron_bib_cut = false;    // Anna Hartmann Tafel front canvas apron bib + waist wrap
  bool arm_only_sleeves = false; // Hannah Moeller dark-olive long thermal under-sleeves!
  bool rolled_cuff_ring = false; // Thick folded 3D rolled cuff band at sleeve hem (Artjom, Marek!)
  bool emit_cuff_band = true;    // Sculpted finished cuff ring on all sleeves
  bool emit_lapel_buttons = false;
  uint8_t button_mat = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  CollarStyle collar_style = CollarStyle::None;
  float collar_height_m = 0.046f;
  float collar_clearance_m = 0.012f;
  uint8_t collar_mat = 0u;
  bool hood_drawstrings = false;
  // Phase C2 Athletic & Summer Cuts (racerback tank, halter/bralette crop, bikini bottom, fitted leggings!)
  bool racerback_tank = false;
  bool halter_crop = false;
  bool bikini_bottom = false;
  bool fitted_leggings = false;
  // Phase L&H-2/3.5 Tailored Realism Controls (bunched thermal sleeves, straight coat plackets, belt-cinch pleats & ribbed hems!)
  bool bunched_forearm_folds = false;
  bool straight_placket = false;
  bool emit_vneck_trim = false;
  bool belt_cinch_pleats = false;
  bool ribbed_waist_hem = false;
  bool emit_waistband_hardware = true;
  bool frayed_denim_hem = false; // Phase K4: Raw cutoff denim shorts ragged fringe hem threads (Kira!)
  float button_ao_01 = 0.86f;
};

/// Builds tailored double-walled 3D collars, turned-down jacket/shirt lapels, standing storm collars,
/// draped 3D hoodie hoods w/ drawstrings, and chunky ribbed shawl collars locked to the live neck!

// Geometry primitives (`clothing_primitives.cpp`)
void push_vert(
    ProceduralBoneMesh& dst, const V3& p, const V3& n, uint8_t mat, uint8_t joint_id,
    float ao_01 = 0.90f);
void emit_box(
    ProceduralBoneMesh& dst, const V3& ctr, const V3& ax_x, const V3& ax_y, const V3& ax_z,
    const V3& half_ext, uint8_t mat, uint8_t joint_id, float ao_01 = 0.86f);
void emit_tube_var(
    ProceduralBoneMesh& dst, const std::vector<V3>& spine, const std::vector<float>& rx_v,
    const std::vector<float>& ry_v, int sides, bool closed_loop, uint8_t mat, uint8_t joint_id,
    float ao_01 = 0.88f, bool cap_ends = false);
void emit_tube(
    ProceduralBoneMesh& dst, const std::vector<V3>& spine, float radius_x, float radius_y,
    int sides, bool closed_loop, uint8_t mat, uint8_t joint_id,
    float ao_01 = 0.88f, bool cap_ends = false);
void emit_cylinder(
    ProceduralBoneMesh& dst, const V3& p0, const V3& p1, float r0, float r1, int sides,
    bool cap_ends, uint8_t mat, uint8_t joint_id, float ao_01 = 0.86f);
void emit_thick_cloth_sheet(
    ProceduralBoneMesh& dst, const std::vector<V3>& pts, const std::vector<V3>& nrms,
    int nu, int nv, float thick_m, uint8_t mat, uint8_t joint_id,
    float ao_outer = 0.88f, float ao_inner = 0.68f, bool wrap_u = false);
void emit_eyeglasses(
    ProceduralBoneMesh& dst, const V3& eye_l, const V3& eye_r, float h_scale,
    bool tortoiseshell_thick, bool include_neck_cord);
void emit_sculpted_boots(
    ProceduralBoneMesh& dst, const ProceduralSkeleton& skel, float h_scale, uint8_t upper_mat);
void emit_waist_belt_over_garments(
    ProceduralBoneMesh& dst, const SkinSubstrate& sub, const ProceduralBoneMesh* ref_a,
    const ProceduralBoneMesh* ref_b, float h_scale, float y_belt_h, float extra_clr_m,
    bool cartridge_loops = false, bool emit_buckle = true, float belt_ao = 0.80f);

// Draped garment builders (`garment_draping.cpp`)
NeckAnchor measure_neck_anchor(const SkinSubstrate& sub, float h_scale);
float sample_garment_front_z(
    const ProceduralBoneMesh& mesh, float x, float y, float h_scale, float fallback_z);
SkinSubstrate merge_skin_substrate(const ProceduralSkeleton& skel);
void emit_tailored_collar(ProceduralBoneMesh& dst, const NeckAnchor& na, const GarmentSpec& gs, float h_scale);
void emit_front_plackets_and_vneck(ProceduralBoneMesh& dst, const NeckAnchor& na, const GarmentSpec& gs, float h_scale);
void emit_lower_waistband_hardware(
    ProceduralBoneMesh& dst, const std::vector<V3>& cur_p, const GarmentSpec& gs, float h_scale);
void append_draped_garment(
    ProceduralBoneMesh& dst, const SkinSubstrate& sub, const NeckAnchor& na,
    const GarmentSpec& gs, float h_scale);
void emit_patch_pocket(
    ProceduralBoneMesh& dst, const ProceduralBoneMesh& ref_mesh, float cx_h, float cy_h,
    float hw_h, float hh_h, float h_scale, uint8_t body_mat, uint8_t btn_mat = 0u,
    bool with_flap = true);
void emit_sleeve_hv_stripes(
    ProceduralBoneMesh& dst, const ProceduralBoneMesh& ref_mesh, float h_scale, uint8_t stripe_mat);

// Phase C2 Skirts, Athletic/Sneaker Footwear, Headwear, Volumetric Fur & Climbing Harness (`garment_skirts_and_gear.cpp`)
void emit_draped_skirt(
    ProceduralBoneMesh& dst, const SkinSubstrate& sub, const SkirtSpec& sk, float h_scale);
void emit_footwear_variant(
    ProceduralBoneMesh& dst, const ProceduralSkeleton& skel, const SkinSubstrate& sub, float h_scale,
    FootwearStyle style, uint8_t upper_mat, uint8_t accent_mat);
void emit_headwear(
    ProceduralBoneMesh& dst, const ProceduralSkeleton& skel, const NeckAnchor& na, float h_scale,
    HeadwearStyle style, uint8_t mat);
void emit_volumetric_fur_trim(
    ProceduralBoneMesh& dst, const NeckAnchor& na, float h_scale,
    float collar_clearance_m, float collar_height_m, uint8_t fur_mat);
void emit_climbing_harness(
    ProceduralBoneMesh& dst, const SkinSubstrate& sub, const ProceduralBoneMesh* ref_lower, float h_scale);

// Dedicated SOTA One-Piece Athletic Swimsuit Builder (`garment_swimsuit.cpp`)
void emit_hannah_white_swimsuit(
    ProceduralBoneMesh& dst, const SkinSubstrate& sub, const NeckAnchor& na, float h_scale);

// Signature 3D props for all adult universe characters (`character_props.cpp` & `hero_props_lukas_hannah.cpp`)
void emit_lukas_hero_props(
    ProceduralBoneMesh& props,
    const SkinSubstrate& sub,
    const ProceduralBoneMesh& base_mesh,
    const ProceduralBoneMesh& low_mesh,
    const ProceduralBoneMesh& out_mesh,
    float h_scale,
    ClothingBuildResult& res);
void emit_hannah_stethoscope(
    ProceduralBoneMesh& dst,
    const NeckAnchor& na,
    const ProceduralBoneMesh& base_mesh,
    const ProceduralBoneMesh& out_mesh,
    const ProceduralBoneMesh& live_chest_ref,
    float h_scale,
    ClothingBuildResult& res);
void emit_hannah_hero_props(
    ProceduralBoneMesh& props,
    const SkinSubstrate& sub,
    const NeckAnchor& na,
    const ProceduralBoneMesh& base_mesh,
    const ProceduralBoneMesh& out_mesh,
    const ProceduralBoneMesh& live_chest_ref,
    float h_scale,
    ClothingBuildResult& res);
void emit_character_signature_props(
    ProceduralBoneMesh& props,
    CharacterOutfitPreset outfit,
    const ProceduralSkeleton& skel,
    const SkinSubstrate& sub,
    const NeckAnchor& na,
    const ProceduralBoneMesh& base_mesh,
    const ProceduralBoneMesh& low_mesh,
    const ProceduralBoneMesh& out_mesh,
    const ProceduralBoneMesh& live_chest_ref,
    const V3& eye_l,
    const V3& eye_r,
    float h_scale,
    ClothingBuildResult& res);

}  // namespace bs::anatomy::clothing_detail
