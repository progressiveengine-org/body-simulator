// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared internal math, cortical bone clearance hash, cranial vault envelope, vessel tube
 * lofting accumulator, and `VascularBuildCtx` for the modular `src/anatomy/vascular/` subsystem.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_rig.h"
#include "anatomy/vascular_system.h"

namespace bs::anatomy::vascular_detail {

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

struct BoneBBox {
  bool ok = false;
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  V3 ctr{0.0f, 0.0f, 0.0f};
  size_t part_idx = 0u;
};

struct CtrlPt {
  V3 p{};
  float r = 0.002f;
  uint8_t ja = 0u;
  uint8_t jb = 0u;
  float wa = 1.0f;
};

enum class ClearanceMode : uint8_t {
  None = 0u,
  OutsideBones = 1u,
  InsideCranialVault = 2u
};

bool is_cortical_skeleton_part(const ProceduralBoneMesh& pt);
bool is_skull_vault_bone(const std::string& nm);
bool is_cervical_vertebra(const std::string& nm);

struct BoneSpatialHash {
  struct Sample {
    V3 pos;
    V3 norm;
    uint16_t part_idx;
  };
  float cell = 0.024f;
  std::vector<Sample> samples;
  std::unordered_map<int64_t, std::vector<uint32_t>> bins;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) & 0x1FFFFFLL) |
           ((static_cast<int64_t>(iy) & 0x1FFFFFLL) << 21) |
           ((static_cast<int64_t>(iz) & 0x1FFFFFLL) << 42);
  }


  void build(const ProceduralSkeleton& skel);
  bool nearest(const V3& q, float max_d, Sample& out_s, float& out_d) const;
};

struct CranialVaultEnvelope {
  bool valid = false;
  V3 ctr{0.0f, 0.66f, 0.01f};
  static constexpr int kPhi = 18;
  static constexpr int kTh = 36;
  std::array<float, kPhi * kTh> r_inner{};

  void build(const ProceduralSkeleton& skel);
  float sample_inner_r(const V3& dir) const;
};

struct VascularMeshAccum {
  ProceduralBoneMesh mesh;

  void init(const char* fma, const char* nm, BoneMaterialKind mat, float hu) {
    mesh = ProceduralBoneMesh{};
    mesh.fma_id = fma;
    mesh.name = nm;
    mesh.material = mat;
    mesh.hounsfield_units = hu;
  }

  void append_submesh(
      const std::vector<V3>& pts, const std::vector<uint32_t>& tris,
      const std::vector<uint8_t>& ao_v, const std::vector<uint8_t>& ja_v,
      const std::vector<uint8_t>& jb_v, const std::vector<float>& wa_v);
};

void append_vascular_vessel(
    VascularMeshAccum& acc, const std::vector<CtrlPt>& ctrl, int rings, int segs,
    ClearanceMode clr_mode, const BoneSpatialHash* bh, const CranialVaultEnvelope* vault,
    const ProceduralSkeleton* skel, size_t& out_pushes,
    bool pin_start = true, bool pin_end = false, uint8_t base_ao = 228u);

std::unordered_map<std::string, BoneBBox> index_all_parts(const ProceduralSkeleton& skel);
bool snap_to_part_vertex(
    const ProceduralSkeleton& skel, const std::unordered_map<std::string, BoneBBox>& pm,
    const std::string& part_name, const V3& query, float max_snap_m, V3& out_pt);
bool part_min_z_near_x(
    const ProceduralSkeleton& skel, const std::unordered_map<std::string, BoneBBox>& pm,
    const std::string& part_name, float x_ref, float half_dx, float& out_min_z);
float min_dist_between_parts_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b);

struct VascularBuildCtx {
  ProceduralSkeleton& skel;
  const BodyGenome& genome;
  const VascularBuildOptions& opt;
  VascularBuildResult res{};

  bool want_art = true, want_vein = true, focus_head = false, focus_limbs = false;
  bool do_core = true, do_head = true, do_sinus = true, do_thorax = true;
  bool do_abd = true, do_upper = true, do_lower = true;

  std::unordered_map<std::string, BoneBBox> pm;
  SkeletonRig rig{};
  float h_sc = 1.0f, sex_r = 1.0f, r_sc = 1.0f, ven_hyd = 1.0f;
  bool is_male = false;

  BoneSpatialHash bh;
  CranialVaultEnvelope vault;
  const BoneSpatialHash* bh_ptr = nullptr;
  const CranialVaultEnvelope* vault_ptr = nullptr;

  uint8_t j_pe = 0u, j_lu = 0u, j_th = 0u, j_cv = 0u, j_cr = 0u;
  V3 c1{}, c3{}, c5{}, c6{}, t1{}, t4{}, t8{}, t12{}, l1{}, l2{}, l4{}, l5{};
  const BoneBBox* bb_stern = nullptr;
  const BoneBBox* bb_sac = nullptr;
  const BoneBBox* bb_sym = nullptr;
  const BoneBBox* bb_head = nullptr;
  const BoneBBox* bb_jaw = nullptr;
  V3 stern_top{}, stern_bot{}, sac_c{}, sym_c{}, head_c{};
  float max_retrostern_z = 0.0f;
  V3 ao_root{}, ao_arch_r{}, ao_arch_top{}, ao_arch_l{}, ao_t8{}, ao_t12{}, ao_l2{}, ao_l4{};
  V3 svc_top{}, svc_ra{}, ivc_t8{}, ivc_l2{}, ivc_l5{};
  V3 pirogoff_l{}, pirogoff_r{};

  // Shared cross-region junction hubs computed in `build_axial_and_head` and consumed by limbs/pelvis
  V3 bc_top{};
  std::array<V3, 2> subc_root{};
  std::array<V3, 2> subc_r1{};
  std::array<V3, 2> scv_r1_hub{};
  std::array<V3, 2> sup_epig_end{};

  VascularMeshAccum acc_art, acc_vein;

  VascularBuildCtx(ProceduralSkeleton& s, const BodyGenome& g, const VascularBuildOptions& o)
      : skel(s), genome(g), opt(o) {}

  [[nodiscard]] const BoneBBox* get_bb(const std::string& nm) const {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  }
  [[nodiscard]] V3 ctr_of(const std::string& nm, V3 fb) const {
    const BoneBBox* b = get_bb(nm);
    return b ? b->ctr : fb;
  }
  [[nodiscard]] V3 vert_ant(const std::string& nm, V3 fb) const {
    const BoneBBox* b = get_bb(nm);
    return b ? V3{b->ctr.x, b->ctr.y, b->bmax.z + 0.006f * h_sc} : fb;
  }
  void emit_art(
      const std::vector<CtrlPt>& ctrl, int rings, int segs,
      ClearanceMode cm = ClearanceMode::OutsideBones, bool pin0 = true, bool pin1 = false) {
    if (!want_art) return;
    append_vascular_vessel(acc_art, ctrl, rings, segs, cm, bh_ptr, vault_ptr, &skel,
                           res.bone_clearance_pushes, pin0, pin1, 232u);
    ++res.arterial_trunks_built;
  }
  void emit_vein(
      const std::vector<CtrlPt>& ctrl, int rings, int segs,
      ClearanceMode cm = ClearanceMode::OutsideBones, bool pin0 = true, bool pin1 = false) {
    if (!want_vein) return;
    append_vascular_vessel(acc_vein, ctrl, rings, segs, cm, bh_ptr, vault_ptr, &skel,
                           res.bone_clearance_pushes, pin0, pin1, 224u);
    ++res.venous_trunks_built;
  }

  void initialize();
  void build_axial_and_head();
  void build_pelvis_and_limbs();
  void finalize_meshes();
};

}  // namespace bs::anatomy::vascular_detail
