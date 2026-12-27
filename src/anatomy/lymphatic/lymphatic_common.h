// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared internal math, bone clearance spatial hash, valved lymphatic mesh accumulator,
 * and `LymphBuildCtx` state for the modular `src/anatomy/lymphatic/` subsystem.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/lymphatic_system.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy::lymphatic_detail {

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
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a * (1.0f - t) + b * t; }
inline V3 catmull_rom(const V3& p0, const V3& p1, const V3& p2, const V3& p3, float t) noexcept {
  const float t2 = t * t;
  const float t3 = t2 * t;
  return (p1 * 2.0f + (p2 - p0) * t +
          (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
          (p0 * -1.0f + p1 * 3.0f - p2 * 3.0f + p3) * t3) * 0.5f;
}

struct PartBBox {
  size_t part_idx = 0u;
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  V3 ctr{};
  bool ok = false;
};

inline bool is_lymph_part_name(const std::string& nm) noexcept {
  return nm.rfind("Lymph_", 0) == 0;
}

bool is_rigid_cortical_bone(const ProceduralBoneMesh& pt) noexcept;

struct BoneSpatialHash {
  static constexpr float kCell = 0.022f;
  struct Sample {
    V3 p;
    V3 n;
  };
  std::vector<Sample> pts;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;

  static int64_t key_of(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix + 2048) << 24) |
           (static_cast<int64_t>(iy + 2048) << 12) |
           static_cast<int64_t>(iz + 2048);
  }

  void build(const ProceduralSkeleton& skel);
  bool nearest(const V3& p, float max_r, Sample& out_s, float& out_d) const;
  bool push_outside_bones(V3& p, float min_clear_m) const;
};

struct CtrlPt {
  V3 p{};
  float r = 0.0012f;
  uint8_t ja = 0u;
  uint8_t jb = 0u;
  float wa = 1.0f;
};

struct LymphMeshAccum {
  ProceduralBoneMesh mesh{};

  void init(const char* fma_id, const char* name, BoneMaterialKind mat, float hu) {
    mesh = {};
    mesh.fma_id = fma_id;
    mesh.name = name;
    mesh.material = mat;
    mesh.hounsfield_units = hu;
    mesh.represented_bone_count = 0u;
  }

  void append_beaded_vessel(
      const std::vector<CtrlPt>& ctrl, int samples, int radial_segs,
      BoneMaterialKind mat, float bead_amp, float valve_spacing_m,
      const BoneSpatialHash* bh, bool enforce_clear, size_t& push_counter);

  void append_lymph_node(
      V3 ctr, const V3& long_axis, const V3& hilum_dir,
      float len_r, float wid_r, float thk_r,
      uint8_t ja, uint8_t jb, float wa, BoneMaterialKind mat,
      const BoneSpatialHash* bh, bool enforce_clear, size_t& push_counter,
      float lobule_amp = 0.0f);

  void append_cisterna_chyli(
      const std::vector<V3>& ctrl, int samples, float base_r, float belly_r,
      uint8_t ja, uint8_t jb, float wa,
      const BoneSpatialHash* bh, bool enforce_clear, size_t& push_counter);
};

std::unordered_map<std::string, PartBBox> index_all_parts(const ProceduralSkeleton& skel);
bool snap_to_part_vertex(
    const ProceduralSkeleton& skel, const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& name, const V3& target, float max_dist_m, V3& out_pt);
bool part_min_z_near_x(
    const ProceduralSkeleton& skel, const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& name, float x_ref, float half_dx, float& out_min_z);
float min_dist_between_parts_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b);
float min_dist_part_to_point_mm(const ProceduralBoneMesh& a, const V3& p);

struct LymphBuildCtx {
  ProceduralSkeleton& skel;
  const BodyGenome& genome;
  const LymphaticSystemOptions& opt;
  LymphaticSystemResult res{};
  std::unordered_map<std::string, PartBBox> pm;
  SkeletonRig rig{};

  float h_sc = 1.0f;
  float sex_r = 1.0f;
  float r_sc = 1.0f;
  float n_sc = 1.0f;
  float t_sc = 1.0f;
  float td_r = 0.0015f;
  BoneSpatialHash bh;
  const BoneSpatialHash* bh_ptr = nullptr;

  uint8_t j_pe = 0u, j_lu = 0u, j_th = 0u, j_cv = 0u, j_cr = 0u, j_md = 0u;
  const PartBBox* bb_head = nullptr;
  const PartBBox* bb_jaw = nullptr;
  const PartBBox* bb_stern = nullptr;
  const PartBBox* bb_sac = nullptr;
  const PartBBox* bb_sym = nullptr;

  V3 head_c{}, jaw_c{}, stern_top{}, stern_bot{}, sac_c{}, sym_c{}, pelv_mid{};
  V3 p_c2{}, p_c4{}, p_c6{}, p_c7{}, p_t2{}, p_t5{}, p_t8{}, p_t12{}, p_l1{}, p_l2{}, p_l4{};
  V3 va_left{}, va_right{};
  std::array<V3, 2> subclav_hub{};
  V3 cis_bot{}, cis_mid{}, cis_top{}, rd_root{}, td_t5_pt{};
  std::array<V3, 2> lumb_bot_anchor{};
  std::array<V3, 2> ext_iliac_anchor{};

  bool m_full = true, do_hn = false, do_td = false, do_med = false, do_abd = false, do_ul = false, do_ll = false;
  LymphMeshAccum acc_hn, acc_td, acc_med, acc_abd, acc_ul, acc_ll;

  LymphBuildCtx(ProceduralSkeleton& s, const BodyGenome& g, const LymphaticSystemOptions& o)
      : skel(s), genome(g), opt(o) {}

  [[nodiscard]] const PartBBox* get_bb(const std::string& nm) const {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  }
  [[nodiscard]] V3 vert_ant(const std::string& nm, V3 fb) const {
    const PartBBox* b = get_bb(nm);
    return b ? V3{b->ctr.x, b->ctr.y, b->bmax.z + 0.0085f * h_sc} : fb;
  }
  [[nodiscard]] V3 hug_surface(const std::string& part_nm, const V3& ref_c, const V3& q, float extra_m) const {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, part_nm, q, 0.048f * h_sc, sn)) {
      const V3 out_d = norm3(sn - ref_c);
      return sn + out_d * (extra_m * h_sc);
    }
    return q;
  }
  void emit_node_chain(
      LymphMeshAccum& acc, const std::vector<V3>& pts, const V3& hilum_dir,
      float r_len, float r_wid, float r_thk, float duct_r,
      uint8_t ja, uint8_t jb, float wa, const V3& drain_target,
      BoneMaterialKind duct_mat = BoneMaterialKind::LymphaticVessel,
      bool enforce_clear = true);

  void initialize();
  void build_axial_layers();
  void build_limb_layers();
  void finalize_layers();
};

}  // namespace bs::anatomy::lymphatic_detail
