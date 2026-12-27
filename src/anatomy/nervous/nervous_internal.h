// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/nervous_system.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy::nervous_detail {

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
inline float len3(const V3& a) noexcept { return std::sqrt(dot3(a, a)); }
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

struct BoneSpatialHash {
  static constexpr float kCell = 0.022f;
  struct Sample {
    V3 p;
    V3 n;
    bool cranial_vault = false;
  };
  std::vector<Sample> pts;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;

  static int64_t key_of(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix + 4096) << 30) |
           (static_cast<int64_t>(iy + 4096) << 15) |
           static_cast<int64_t>(iz + 4096);
  }
  void build(const ProceduralSkeleton& skel);
  bool push_outside_bones(V3& p, float min_clear_m) const;
};

struct NerveMeshAccum {
  ProceduralBoneMesh mesh;

  void init(const char* fma, const char* nm, BoneMaterialKind mat, float hu) {
    mesh = ProceduralBoneMesh{};
    mesh.fma_id = fma;
    mesh.name = nm;
    mesh.material = mat;
    mesh.hounsfield_units = hu;
  }

  void append_submesh(
      const std::vector<V3>& pts,
      const std::vector<uint32_t>& tris,
      const std::vector<uint8_t>& ao_v,
      const std::vector<uint8_t>& ja_v,
      const std::vector<uint8_t>& jb_v,
      const std::vector<float>& wa_v);
};

struct NerveCtrl {
  V3 p{};
  float r = 0.0014f;
  uint8_t j_a = 0u;
  uint8_t j_b = 0u;
  float w_a = 1.0f;
};

void append_nerve_tube(
    NerveMeshAccum& acc,
    const std::vector<NerveCtrl>& ctrl,
    int rings,
    int segs,
    bool enforce_bone_clear,
    const BoneSpatialHash* bh,
    size_t& push_counter,
    bool pin_start = true,
    bool pin_end = false,
    float oval_ratio = 1.0f);

void append_ganglion_node(
    NerveMeshAccum& acc,
    const V3& center,
    const V3& axis_dir,
    float rx,
    float ry_axis,
    float rz,
    uint8_t j_a,
    uint8_t j_b,
    float w_a,
    int lat_segs = 7,
    int lon_segs = 10);

std::unordered_map<std::string, PartBBox> index_all_parts(const ProceduralSkeleton& skel);

bool snap_to_part_vertex(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& part_name,
    const V3& query,
    float max_snap_m,
    V3& out_pt);

bool part_min_z_near_x(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& part_name,
    float x_ref,
    float half_dx,
    float& out_min_z);

float min_dist_between_parts_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b);

struct NervousBuildCtx {
  const ProceduralSkeleton& skel;
  const NervousBuildOptions& opt;
  const std::unordered_map<std::string, PartBBox>& pm;
  const SkeletonRig& rig;
  const BoneSpatialHash* bh_ptr = nullptr;
  NervousBuildResult& res;

  bool mode_full = true;
  bool do_upper_arm = true;
  bool do_gang = true;
  float h_sc = 1.0f;
  float r_sc = 1.0f;

  uint8_t j_pe = 0u, j_lu = 0u, j_th = 0u, j_cv = 0u, j_cr = 0u;
  std::array<const char*, 12> t_names{"T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12"};
  std::array<const char*, 5> l_names{"L1", "L2", "L3", "L4", "L5"};

  V3 c1{}, c3{}, c5{}, c6{}, c7{}, t1{}, t4{}, t8{}, t12{}, l1{}, l2{}, l4{}, l5{};
  V3 t1_ant{}, t4_ant{}, t8_ant{}, t12_ant{}, l2_ant{}, l4_ant{};
  V3 stern_top{}, stern_bot{}, head_c{}, jaw_c{}, sac_c{}, coc_c{}, sym_c{};
  float max_retrostern_z = 0.0f;
  V3 bs_midbrain{}, bs_pons{}, bs_medulla{}, ao_arch_under{};
  std::array<V3, 2> rib1_nerve_hub{};
  V3 celiac_l{}, celiac_r{}, smg_hub{}, img_hub{}, shyp_hub{};

  NerveMeshAccum acc_cn{};
  NerveMeshAccum acc_brach{};
  NerveMeshAccum acc_thor{};
  NerveMeshAccum acc_ls{};
  NerveMeshAccum acc_gang{};

  const PartBBox* get_bb(const std::string& nm) const {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  }
  V3 vert_canal(const std::string& nm, V3 fb) const {
    const PartBBox* b = get_bb(nm);
    return b ? V3{b->ctr.x, b->ctr.y, b->ctr.z - 0.004f * h_sc} : fb;
  }
  V3 vert_ant(const std::string& nm, V3 fb) const {
    const PartBBox* b = get_bb(nm);
    return b ? V3{b->ctr.x, b->ctr.y, b->bmax.z + 0.004f * h_sc} : fb;
  }
  V3 hug_surface(const std::string& part_nm, const V3& ref_c, const V3& q, float extra_m) const {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, part_nm, q, 0.045f * h_sc, sn)) {
      const V3 out_d = norm3(sn - ref_c);
      return sn + out_d * (extra_m * h_sc);
    }
    return q;
  }
  void emit_cn(const std::vector<NerveCtrl>& c, int rings, int segs, bool bone_clr = true, bool p0 = true, bool p1 = false) {
    append_nerve_tube(acc_cn, c, rings, segs, bone_clr, bh_ptr, res.bone_clearance_pushes, p0, p1);
    ++res.cranial_nerve_trunks;
  }
  void emit_brach(const std::vector<NerveCtrl>& c, int rings, int segs, bool bone_clr = true, bool p0 = true, bool p1 = false) {
    append_nerve_tube(acc_brach, c, rings, segs, bone_clr, bh_ptr, res.bone_clearance_pushes, p0, p1);
    ++res.spinal_plexus_trunks;
  }
  void emit_thor(const std::vector<NerveCtrl>& c, int rings, int segs, bool bone_clr = true, bool p0 = true, bool p1 = false) {
    append_nerve_tube(acc_thor, c, rings, segs, bone_clr, bh_ptr, res.bone_clearance_pushes, p0, p1);
    ++res.autonomic_trunks;
  }
  void emit_ls(const std::vector<NerveCtrl>& c, int rings, int segs, bool bone_clr = true, bool p0 = true, bool p1 = false, float oval = 1.0f) {
    append_nerve_tube(acc_ls, c, rings, segs, bone_clr, bh_ptr, res.bone_clearance_pushes, p0, p1, oval);
    ++res.spinal_plexus_trunks;
  }
  void emit_gang(const V3& ctr, const V3& axis, float rx, float ry, float rz, uint8_t ja, uint8_t jb, float wa) {
    if (!do_gang) return;
    append_ganglion_node(acc_gang, ctr, axis, rx, ry, rz, ja, jb, wa);
    ++res.ganglia_nodes_built;
  }
};

void build_cranial_nerves(NervousBuildCtx& ctx);
void build_cervical_brachial_plexus(NervousBuildCtx& ctx);
void build_thoracic_and_autonomic(NervousBuildCtx& ctx, bool do_thor, bool do_auto);
void build_lumbosacral_plexus(NervousBuildCtx& ctx);

}  // namespace bs::anatomy::nervous_detail
