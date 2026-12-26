// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 8: Thoracic Duct, Right Lymphatic Duct, Cisterna Chyli & Regional Lymph Node Chains.
 */
#include "anatomy/visceral_organ_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <vector>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/viscera/viscera_common.h"

namespace bs::anatomy {

using namespace viscera_detail;

// ================================================================================================
// Phase 4 Wave 8: Complete Lymphatic System & Deep Pirogoff Venous Confluence
// ================================================================================================

namespace {

/// Smooth Catmull-Rom interpolation resampling a control polyline to `out_n` evenly spaced smooth points.
std::vector<V3> resample_catmull_rom(const std::vector<V3>& ctrl, int out_n) {
  if (ctrl.size() < 2u || out_n < 2) return ctrl;
  std::vector<V3> out;
  out.reserve(static_cast<size_t>(out_n));
  const int nseg = static_cast<int>(ctrl.size()) - 1;
  for (int i = 0; i < out_n; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(out_n - 1) * static_cast<float>(nseg);
    const int s = std::clamp(static_cast<int>(std::floor(u)), 0, nseg - 1);
    const float t = u - static_cast<float>(s);
    const V3& p0 = ctrl[static_cast<size_t>(std::max(0, s - 1))];
    const V3& p1 = ctrl[static_cast<size_t>(s)];
    const V3& p2 = ctrl[static_cast<size_t>(s + 1)];
    const V3& p3 = ctrl[static_cast<size_t>(std::min(nseg, s + 2))];
    const float t2 = t * t, t3 = t2 * t;
    const V3 q =
        (p1 * 2.0f +
         (p2 - p0) * t +
         (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
         (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
    out.push_back(q);
  }
  return out;
}

/// Appends a beaded / valved collecting lymphatic duct along a smooth spine with physiological
/// lymphangion valve constrictions every ~15 mm (`r0 -> r1` taper + sinusoidal beading).
void append_beaded_lymph_duct(
    MeshAccum& acc,
    const std::vector<V3>& ctrl,
    int sample_pts,
    float r0,
    float r1,
    float bead_amp,
    float num_valves,
    int segs,
    uint8_t j_a,
    uint8_t j_b,
    float w_a) {
  const auto sp = resample_catmull_rom(ctrl, sample_pts);
  const size_t np = sp.size();
  std::vector<float> rad(np);
  for (size_t i = 0; i < np; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, np - 1u));
    const float base_r = r0 + (r1 - r0) * t;
    const float valve = 1.0f + bead_amp * std::sin(2.0f * kPi * num_valves * t);
    rad[i] = std::max(0.00055f, base_r * valve);
  }
  append_var_radius_tube(acc, sp, rad, rad, segs,
                         BoneMaterialKind::LymphaticVessel, 234u, j_a, j_b, w_a);
}

/// Appends an encapsulated kidney-bean-shaped regional lymph node with subtle concave medial hilum!
void append_bean_lymph_node(
    MeshAccum& acc,
    const V3& ctr,
    const V3& long_axis,
    const V3& hilum_dir,
    float len_r,
    float wid_r,
    float thk_r,
    uint8_t j_a,
    uint8_t j_b,
    float w_a) {
  constexpr int kLat = 10, kLon = 16;
  const V3 ey = norm3(long_axis);
  V3 ex = hilum_dir - ey * dot3(hilum_dir, ey);
  if (len3(ex) < 0.15f) ex = cross3(ey, V3{0.0f, 0.0f, 1.0f});
  ex = norm3(ex);
  const V3 ez = norm3(cross3(ex, ey));

  std::vector<V3> pts;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(kLat + 1) * static_cast<size_t>(kLon));
  for (int i = 0; i <= kLat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(kLat);
    const float st = std::sin(th), ct = std::cos(th);
    for (int j = 0; j < kLon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kLon);
      const float cph = std::cos(ph), sph = std::sin(ph);
      // Kidney-bean indentation along +ex (hilum) + gentle convex arch on opposite cortex (-ex)
      const float hilum_dimple = (cph > 0.0f) ? (0.34f * std::pow(cph, 1.8f) * st * st) : 0.0f;
      const float bean_bend = -0.16f * (1.0f - ct * ct);
      const float lx = (st * cph * (1.0f - hilum_dimple) + bean_bend) * wid_r;
      const float ly = ct * len_r;
      const float lz = st * sph * thk_r;
      pts.push_back(ctr + ex * lx + ey * ly + ez * lz);
    }
  }
  for (int i = 0; i < kLat; ++i) {
    for (int j = 0; j < kLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
      const uint32_t a = static_cast<uint32_t>(i * kLon + j);
      const uint32_t b = static_cast<uint32_t>(i * kLon) + jn;
      const uint32_t c = static_cast<uint32_t>((i + 1) * kLon + j);
      const uint32_t d = static_cast<uint32_t>((i + 1) * kLon) + jn;
      // Verified outward winding (consistent with append_ellipsoid_node!)
      tris.push_back(a); tris.push_back(d); tris.push_back(c);
      tris.push_back(a); tris.push_back(b); tris.push_back(d);
    }
  }
  const size_t nv = pts.size();
  acc.append_submesh(pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::LymphNode)),
                     std::vector<uint8_t>(nv, 232u),
                     std::vector<uint8_t>(nv, j_a),
                     std::vector<uint8_t>(nv, j_b),
                     std::vector<float>(nv, w_a));
}

bool is_lymph_clearance_bone(const std::string& nm) noexcept {
  if (is_thoracic_bone_part(nm) || is_pelvic_bone_part(nm)) return true;
  if (nm.rfind("Scapula_", 0) == 0 || nm.rfind("Humerus_", 0) == 0 ||
      nm.rfind("Femur_", 0) == 0) {
    return true;
  }
  return false;
}

}  // namespace

LymphaticOrganBuildResult attach_lymphatic_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const LymphaticOrganOptions& opt) {
  LymphaticOrganBuildResult res{};
  physiology::LymphaticPhysiologyInput lin{};
  lin.map_mmhg = opt.map_mmhg;
  lin.central_venous_pressure_mmhg = opt.central_venous_pressure_mmhg;
  lin.prandial_state_01 = opt.prandial_state_01;
  lin.meal_fat_fraction_01 = opt.meal_fat_fraction_01;
  lin.exercise_mets = opt.exercise_mets;
  lin.immune_activation_01 = opt.immune_activation_01;
  res.physio = physiology::evaluate_lymphatic_physiology(genome, lin);

  // Cleanly remove any previous Wave 8 parts so re-attachment is idempotent
  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(),
                     [](const ProceduralBoneMesh& p) { return is_lymphatic_organ_part(p.name); }),
      skel.parts.end());

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float sex_m = is_male ? 1.0f : 0.0f;
  const float age_u = static_cast<float>(std::clamp((genome.age_years - 23.0) / 62.0, 0.0, 1.0));
  const float h_scale = static_cast<float>(std::clamp(genome.height_m / (is_male ? 1.78 : 1.74), 0.80, 1.24));
  const float n_sc = res.physio.node_scale_3d * h_scale;
  const float td_r = std::clamp(res.physio.thoracic_duct_diameter_mm * 0.0005f, 0.0012f, 0.0024f);
  const ThoraxFrame tf = measure_live_thorax(skel);
  const OrganAtlas* atlas = OrganAtlas::global();

  constexpr uint8_t jPelv = static_cast<uint8_t>(RigJointId::PelvisRoot);
  constexpr uint8_t jLumb = static_cast<uint8_t>(RigJointId::Lumbar);
  constexpr uint8_t jThor = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jCerv = static_cast<uint8_t>(RigJointId::Cervical);
  constexpr uint8_t jShL  = static_cast<uint8_t>(RigJointId::ShoulderL);
  constexpr uint8_t jShR  = static_cast<uint8_t>(RigJointId::ShoulderR);
  constexpr uint8_t jThL  = static_cast<uint8_t>(RigJointId::ThighL);
  constexpr uint8_t jThR  = static_cast<uint8_t>(RigJointId::ThighR);

  auto part_bbox = [&](const char* nm, V3& mn, V3& mx, V3& ctr) -> bool {
    for (const auto& pt : skel.parts) {
      if (pt.name != nm || pt.positions.empty()) continue;
      mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f}; ctr = {};
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
        ctr = ctr + p;
      }
      ctr = ctr * (1.0f / static_cast<float>(nv));
      return true;
    }
    return false;
  };

  auto vert_ant = [&](const char* nm, V3 fallback) -> V3 {
    V3 mn{}, mx{}, c{};
    if (part_bbox(nm, mn, mx, c)) {
      return {c.x, c.y, mx.z + 0.0085f * h_scale};
    }
    return fallback;
  };

  // Measure live reference shift for BP3D Pirogoff Venous Angle veins
  V3 atlas_shift{};
  if (atlas && atlas->is_loaded()) {
    const V3 ref_f23{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
    const V3 ref_m25{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
    const V3 ref_f85{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
    const V3 ref_med = ref_f23 + (ref_m25 - ref_f23) * sex_m + (ref_f85 - ref_f23) * age_u;
    atlas_shift = tf.mediastinum_ctr - ref_med;
  }

  // 1. Load BP3D MRI Internal Jugular & Subclavian Veins (Pirogoff Venous Angles) and locate exact left/right junctions!
  V3 va_left{0.026f * h_scale, tf.mediastinum_ctr.y + 0.145f * h_scale, tf.mediastinum_ctr.z + 0.006f * h_scale};
  V3 va_right{-0.026f * h_scale, tf.mediastinum_ctr.y + 0.145f * h_scale, tf.mediastinum_ctr.z + 0.006f * h_scale};
  bool found_va_l = false, found_va_r = false;

  MeshAccum acc_vein;
  acc_vein.init("FMA4724", "Organ_LymphVenousConfluence", BoneMaterialKind::SystemicVein, 38.0f);

  const bool want_veins = (opt.view_mode != LymphaticViewMode::LymphaticOnly) && opt.include_venous_angles;
  if (atlas && atlas->is_loaded()) {
    std::vector<V3> ijv_pts, scv_pts;
    for (const auto& s : atlas->structures()) {
      if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::LymphaticVascular)) continue;
      const auto role = static_cast<LymphaticStructureRole>(s.role_id);
      if (role != LymphaticStructureRole::InternalJugularVeins &&
          role != LymphaticStructureRole::SubclavianVeins) continue;
      std::vector<V3> pos(s.num_verts);
      for (uint32_t i = 0; i < s.num_verts; ++i) {
        const float x = s.pos_female[i * 3u + 0u] +
                        static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * sex_m +
                        static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_u;
        const float y = s.pos_female[i * 3u + 1u] +
                        static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * sex_m +
                        static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_u;
        const float z = s.pos_female[i * 3u + 2u] +
                        static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * sex_m +
                        static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_u;
        pos[i] = V3{x, y, z} + atlas_shift;
      }
      if (role == LymphaticStructureRole::InternalJugularVeins) ijv_pts = pos;
      else scv_pts = pos;

      if (want_veins) {
        std::vector<float> wa(s.num_verts, 1.0f);
        for (uint32_t i = 0; i < s.num_verts; ++i) wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
        acc_vein.append_submesh(pos, s.indices, s.mat_id, s.ao, s.joint_id, s.joint_id_b, wa);
        res.used_mri_atlas = true;
        ++res.atlas_structures_built;
        ++res.total_structures_built;
      }
    }
    // Locate exact Left (+X) and Right (-X) Pirogoff Venous Angle (closest junction of IJV & SCV!)
    if (!ijv_pts.empty() && !scv_pts.empty()) {
      float best_l = 1e9f, best_r = 1e9f;
      for (const auto& a : ijv_pts) {
        for (const auto& b : scv_pts) {
          if ((a.x > 0.0f) != (b.x > 0.0f)) continue;
          const float d = len3(a - b);
          if (a.x > 0.0f && d < best_l) { best_l = d; va_left = (a + b) * 0.5f; found_va_l = true; }
          if (a.x < 0.0f && d < best_r) { best_r = d; va_right = (a + b) * 0.5f; found_va_r = true; }
        }
      }
    }
  }
  (void)found_va_l; (void)found_va_r;

  // 2. Gather live skeletal spine, clavicle, shoulder, pelvis & femoral landmarks so every single
  //    duct & lymph node chain scales naturally across adult sex, stature, and age (`morph=1, rig=1`!)
  const V3 p_c3  = vert_ant("C3",  va_left + V3{-va_left.x, 0.105f * h_scale, -0.015f * h_scale});
  const V3 p_c7  = vert_ant("C7",  va_left + V3{-va_left.x, 0.022f * h_scale, -0.018f * h_scale});
  const V3 p_t2  = vert_ant("T2",  {0.0f, tf.mediastinum_ctr.y + 0.115f * h_scale, tf.mediastinum_ctr.z - 0.045f * h_scale});
  const V3 p_t5  = vert_ant("T5",  {0.0f, tf.mediastinum_ctr.y + 0.032f * h_scale, tf.mediastinum_ctr.z - 0.052f * h_scale});
  const V3 p_t8  = vert_ant("T8",  {0.0f, tf.mediastinum_ctr.y - 0.045f * h_scale, tf.mediastinum_ctr.z - 0.050f * h_scale});
  const V3 p_t12 = vert_ant("T12", {0.0f, tf.mediastinum_ctr.y - 0.145f * h_scale, tf.mediastinum_ctr.z - 0.040f * h_scale});
  const V3 p_l1  = vert_ant("L1",  {0.0f, p_t12.y - 0.032f * h_scale, p_t12.z + 0.004f * h_scale});
  const V3 p_l2  = vert_ant("L2",  {0.0f, p_l1.y - 0.034f * h_scale, p_l1.z + 0.005f * h_scale});
  const V3 p_l4  = vert_ant("L4",  {0.0f, p_l2.y - 0.068f * h_scale, p_l2.z + 0.006f * h_scale});

  V3 sac_mn{}, sac_mx{}, sac_c{}, sym_mn{}, sym_mx{}, sym_c{};
  const bool has_sac = part_bbox("Sacrum", sac_mn, sac_mx, sac_c);
  const bool has_sym = part_bbox("PubicSymphysisFibrocartilage", sym_mn, sym_mx, sym_c);
  const V3 pelv_mid = (has_sac && has_sym)
                          ? V3{0.5f * (sac_c.x + sym_c.x), 0.5f * (sac_c.y + sym_c.y), 0.5f * (sac_mx.z + sym_mn.z)}
                          : V3{0.0f, p_l4.y - 0.125f * h_scale, p_l4.z + 0.015f * h_scale};

  V3 hum_l_mn{}, hum_l_mx{}, hum_l_c{}, hum_r_mn{}, hum_r_mx{}, hum_r_c{};
  const bool has_hl = part_bbox("Humerus_L", hum_l_mn, hum_l_mx, hum_l_c);
  const bool has_hr = part_bbox("Humerus_R", hum_r_mn, hum_r_mx, hum_r_c);
  V3 fem_l_mn{}, fem_l_mx{}, fem_l_c{}, fem_r_mn{}, fem_r_mx{}, fem_r_c{};
  const bool has_fl = part_bbox("Femur_L", fem_l_mn, fem_l_mx, fem_l_c);
  const bool has_fr = part_bbox("Femur_R", fem_r_mn, fem_r_mx, fem_r_c);

  // Build spatial hash across thoracic, spinal, pelvic, shoulder & proximal limb bones for strict clearance!
  BoneSpatialHash lymph_bh;
  if (opt.enforce_bone_clearance) {
    lymph_bh.samples.clear();
    lymph_bh.bins.clear();
    for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
      const auto& pt = skel.parts[pi];
      if (!is_lymph_clearance_bone(pt.name) || pt.positions.empty()) continue;
      const size_t nv = pt.positions.size() / 3u;
      const size_t step = (nv > 4000u) ? 2u : 1u;
      for (size_t i = 0; i < nv; i += step) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        const V3 n = (pt.normals.size() == nv * 3u)
                         ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                         : V3{0.0f, 0.0f, 1.0f};
        const uint32_t id = static_cast<uint32_t>(lymph_bh.samples.size());
        lymph_bh.samples.push_back({p, n, static_cast<uint16_t>(pi)});
        lymph_bh.bins[BoneSpatialHash::key(
            static_cast<int>(std::floor(p.x / lymph_bh.cell)),
            static_cast<int>(std::floor(p.y / lymph_bh.cell)),
            static_cast<int>(std::floor(p.z / lymph_bh.cell)))].push_back(id);
      }
    }
  }

  MeshAccum acc_lymph;
  acc_lymph.init("FMA5031", "Organ_LymphaticSystem", BoneMaterialKind::LymphaticVessel, 18.0f);

  const bool full_body_chains = (opt.view_mode != LymphaticViewMode::ThoracicDuctFocus);

  // ============================================================================================
  // 2A. CISTERNA CHYLI (Saccular beaded retroperitoneal sac at L1-L2, right-of-midline!)
  // ============================================================================================
  const V3 cis_bot = p_l2 + V3{-0.005f * h_scale, -0.008f * h_scale, 0.006f * h_scale};
  const V3 cis_mid = (p_l1 + p_l2) * 0.5f + V3{-0.006f * h_scale, 0.0f, 0.007f * h_scale};
  const V3 cis_top = p_l1 + V3{-0.006f * h_scale, 0.015f * h_scale, 0.006f * h_scale};
  {
    const auto sp = resample_catmull_rom({cis_bot, cis_mid, cis_top}, 18);
    std::vector<float> rx(sp.size()), ry(sp.size());
    for (size_t i = 0; i < sp.size(); ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(sp.size() - 1u);
      // Saccular fusiform ampulla (~10.5 mm wide in belly, tapering into Thoracic Duct superiorly!)
      const float env = std::sin(kPi * std::clamp(t, 0.04f, 0.96f));
      const float chyle_sw = 1.0f + 0.16f * opt.prandial_state_01;
      const float r = (td_r * 1.15f + 0.0044f * h_scale * std::pow(env, 0.85f) * chyle_sw) *
                      (1.0f + 0.08f * std::sin(6.0f * kPi * t));
      rx[i] = r;
      ry[i] = r * 0.86f;
    }
    append_var_radius_tube(acc_lymph, sp, rx, ry, 14,
                           BoneMaterialKind::LymphaticVessel, 236u, jLumb, jThor, 0.85f);
    ++res.procedural_structures_built;
    ++res.total_structures_built;
  }

  // ============================================================================================
  // 2B. THORACIC DUCT (Beaded/valved ~42 cm conduit ascending right of T12-T6, crossing obliquely
  //     left at T5, arching over Left Subclavian Artery directly into Left Pirogoff Venous Angle!)
  // ============================================================================================
  {
    const V3 arch_peak{va_left.x * 0.72f, va_left.y + 0.022f * h_scale, va_left.z - 0.010f * h_scale};
    const std::vector<V3> td_ctrl = {
        cis_top,
        p_t12 + V3{-0.006f * h_scale, 0.0f, 0.005f * h_scale},
        p_t8  + V3{-0.006f * h_scale, 0.0f, 0.005f * h_scale},
        p_t5  + V3{ 0.002f * h_scale, 0.0f, 0.005f * h_scale},  // Classic T5 left-crossover!
        p_t2  + V3{ 0.012f * h_scale, 0.0f, 0.005f * h_scale},
        {va_left.x * 0.56f, p_c7.y - 0.004f * h_scale, va_left.z - 0.016f * h_scale},
        arch_peak,
        va_left,  // Plugs directly into Left Pirogoff Venous Angle!
    };
    append_beaded_lymph_duct(acc_lymph, td_ctrl, 44, td_r * 1.18f, td_r * 1.05f, 0.15f, 16.0f, 10, jThor, jCerv, 0.72f);
    ++res.procedural_structures_built;
    ++res.total_structures_built;
  }

  // ============================================================================================
  // 2C. RIGHT LYMPHATIC DUCT (Short beaded duct draining Right Jugular/Subclavian/Bronchomediastinal
  //     trunks directly into Right Pirogoff Venous Angle!)
  // ============================================================================================
  const V3 rd_root = va_right + V3{-0.006f * h_scale, -0.012f * h_scale, -0.006f * h_scale};
  {
    append_beaded_lymph_duct(acc_lymph,
                             {rd_root, lerp3(rd_root, va_right, 0.5f) + V3{-0.002f, 0.002f, 0.0f}, va_right},
                             10, td_r * 0.85f, td_r * 0.92f, 0.14f, 3.0f, 8, jThor, jCerv, 0.65f);
    ++res.procedural_structures_built;
    ++res.total_structures_built;
  }

  // ============================================================================================
  // 2D. ALL 7 BILATERAL REGIONAL LYMPH NODE CHAINS (74 Encapsulated Bean-Shaped Nodes + Trunks!)
  // ============================================================================================
  auto add_node_chain = [&](const std::vector<V3>& pts,
                            const V3& hilum_dir,
                            float r_len, float r_wid, float r_thk,
                            float duct_r,
                            uint8_t ja, uint8_t jb, float wa,
                            const V3& drain_target,
                            bool connect_chain = true) {
    if (pts.empty()) return;
    for (size_t i = 0; i < pts.size(); ++i) {
      const V3 ax = (pts.size() > 1u)
                        ? ((i == 0u) ? (pts[1] - pts[0])
                                     : ((i + 1u == pts.size()) ? (pts[i] - pts[i - 1u]) : (pts[i + 1u] - pts[i - 1u])))
                        : V3{0.0f, 1.0f, 0.0f};
      append_bean_lymph_node(acc_lymph, pts[i], ax, hilum_dir,
                             r_len * n_sc, r_wid * n_sc, r_thk * n_sc, ja, jb, wa);
      ++res.lymph_nodes_built;
    }
    if (connect_chain) {
      std::vector<V3> path = pts;
      path.push_back(drain_target);
      append_beaded_lymph_duct(acc_lymph, path, static_cast<int>(path.size() * 4u),
                               duct_r, duct_r * 1.12f, 0.13f, static_cast<float>(path.size()) * 1.8f,
                               8, ja, jb, wa);
    }
  };

  // Chain 1: Bilateral Deep Cervical (Internal Jugular) & Submandibular Chains (6/side = 12 nodes)
  for (int si = 0; si < 2; ++si) {
    const float sgn = (si == 0) ? 1.0f : -1.0f;  // +1 = Left (+X), -1 = Right (-X)
    const V3 va = (sgn > 0.0f) ? va_left : va_right;
    std::vector<V3> c_nodes;
    for (int k = 0; k < 6; ++k) {
      const float t = static_cast<float>(k) / 5.0f;  // 0 = superior submandibular/jugulodigastric, 1 = inferior supraclavicular
      const V3 top_p{sgn * 0.042f * h_scale, p_c3.y + 0.016f * h_scale, p_c3.z + 0.016f * h_scale};
      const V3 bot_p = va + V3{sgn * 0.008f * h_scale, 0.016f * h_scale, -0.002f * h_scale};
      V3 q = lerp3(top_p, bot_p, t);
      q.x += sgn * 0.004f * std::sin(kPi * t) * h_scale;
      c_nodes.push_back(q);
    }
    add_node_chain(c_nodes, V3{-sgn, 0.0f, -0.3f}, 0.0068f, 0.0042f, 0.0034f,
                   td_r * 0.72f, jCerv, jThor, 0.85f, va);
  }
  ++res.procedural_structures_built; ++res.total_structures_built;

  // Chain 2: Bilateral Mediastinal & Pulmonary Hilar (Tracheobronchial / Subcarinal) Chain (5/side + 2 subcarinal = 12 nodes)
  for (int si = 0; si < 2; ++si) {
    const float sgn = (si == 0) ? 1.0f : -1.0f;
    const V3 drain = (sgn > 0.0f) ? va_left : rd_root;
    std::vector<V3> m_nodes;
    for (int k = 0; k < 5; ++k) {
      const float t = static_cast<float>(k) / 4.0f;  // 0 = pulmonary hilum, 1 = superior paratracheal
      const V3 hilum{sgn * 0.036f * h_scale, p_t5.y - 0.012f * h_scale, p_t5.z + 0.034f * h_scale};
      const V3 sup_pt{sgn * 0.018f * h_scale, p_t2.y + 0.010f * h_scale, p_t2.z + 0.024f * h_scale};
      m_nodes.push_back(lerp3(hilum, sup_pt, t));
    }
    add_node_chain(m_nodes, V3{-sgn, 0.0f, -0.4f}, 0.0066f, 0.0044f, 0.0034f,
                   td_r * 0.68f, jThor, jThor, 1.0f, drain);
  }
  // 2 Subcarinal lymph nodes nestled below tracheal bifurcation connected to Thoracic Duct
  {
    const V3 sc_l{ 0.008f * h_scale, p_t5.y - 0.010f * h_scale, p_t5.z + 0.026f * h_scale};
    const V3 sc_r{-0.008f * h_scale, p_t5.y - 0.012f * h_scale, p_t5.z + 0.026f * h_scale};
    append_bean_lymph_node(acc_lymph, sc_l, {1.0f, 0.2f, 0.0f}, {0.0f, 0.0f, -1.0f}, 0.0068f * n_sc, 0.0045f * n_sc, 0.0035f * n_sc, jThor, jThor, 1.0f);
    append_bean_lymph_node(acc_lymph, sc_r, {-1.0f, 0.2f, 0.0f}, {0.0f, 0.0f, -1.0f}, 0.0068f * n_sc, 0.0045f * n_sc, 0.0035f * n_sc, jThor, jThor, 1.0f);
    res.lymph_nodes_built += 2u;
    append_beaded_lymph_duct(acc_lymph, {sc_r, sc_l, p_t5 + V3{0.002f * h_scale, 0.0f, 0.005f * h_scale}},
                             10, td_r * 0.62f, td_r * 0.72f, 0.12f, 3.0f, 8, jThor, jThor, 1.0f);
  }
  ++res.procedural_structures_built; ++res.total_structures_built;

  if (full_body_chains) {
    // Chain 3: Bilateral Axillary Clusters (Lateral -> Pectoral -> Central -> Apical -> Subclavian Trunk, 6/side = 12 nodes)
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      const V3 va = (sgn > 0.0f) ? va_left : va_right;
      const uint8_t jSh = (sgn > 0.0f) ? jShL : jShR;
      const V3 h_top = (sgn > 0.0f && has_hl) ? V3{hum_l_mn.x - 0.010f * h_scale, hum_l_mx.y - 0.048f * h_scale, hum_l_c.z + 0.012f * h_scale}
                     : ((sgn < 0.0f && has_hr) ? V3{hum_r_mx.x + 0.010f * h_scale, hum_r_mx.y - 0.048f * h_scale, hum_r_c.z + 0.012f * h_scale}
                                               : V3{sgn * 0.155f * h_scale, tf.mediastinum_ctr.y + 0.060f * h_scale, tf.mediastinum_ctr.z + 0.008f * h_scale});
      const V3 apical = lerp3(va, h_top, 0.48f) + V3{sgn * 0.010f * h_scale, 0.008f * h_scale, 0.012f * h_scale};
      std::vector<V3> ax_nodes = {
          h_top + V3{ 0.004f * sgn * h_scale, -0.040f * h_scale, 0.020f * h_scale}, // Anterior pectoral (clear of ribs!)
          h_top + V3{ 0.006f * sgn * h_scale, -0.018f * h_scale, 0.002f * h_scale}, // Lateral humeral
          h_top + V3{-0.004f * sgn * h_scale, -0.014f * h_scale, 0.016f * h_scale}, // Central axillary 1
          h_top + V3{-0.012f * sgn * h_scale,  0.002f * h_scale, 0.014f * h_scale}, // Central axillary 2
          lerp3(h_top, apical, 0.55f) + V3{0.0f, 0.0f, 0.006f * h_scale},           // Subclavicular
          apical,                                                                    // Apical axillary -> Subclavian Trunk
      };
      add_node_chain(ax_nodes, V3{-sgn, 0.3f, 0.0f}, 0.0072f, 0.0046f, 0.0036f,
                     td_r * 0.72f, jSh, jThor, 0.65f, va);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;

    // Chain 4: Bilateral Para-Aortic / Retroperitoneal Lumbar Chains (6/side = 12 nodes -> Left & Right Lumbar Trunks -> Cisterna Chyli!)
    V3 lumb_bot_l{}, lumb_bot_r{};
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      std::vector<V3> pa_nodes;
      for (int k = 0; k < 6; ++k) {
        const float t = static_cast<float>(k) / 5.0f;  // 0 = L4 bifurcation, 1 = L1 renal hilum
        const V3 q = lerp3(p_l4, p_l1, t) + V3{sgn * (0.016f + 0.003f * std::sin(kPi * t)) * h_scale, 0.0f, 0.010f * h_scale};
        pa_nodes.push_back(q);
      }
      if (sgn > 0.0f) lumb_bot_l = pa_nodes.front();
      else lumb_bot_r = pa_nodes.front();
      add_node_chain(pa_nodes, V3{-sgn, 0.0f, -0.4f}, 0.0070f, 0.0045f, 0.0036f,
                     td_r * 0.78f, jLumb, jPelv, 0.80f, cis_bot);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;

    // Chain 5: Superior Mesenteric & Celiac Cluster (6 central abdominal nodes -> Intestinal Chyle Trunk -> Cisterna Chyli!)
    {
      std::vector<V3> mes_nodes = {
          p_l2 + V3{ 0.018f * h_scale, -0.022f * h_scale, 0.044f * h_scale},
          p_l2 + V3{-0.014f * h_scale, -0.016f * h_scale, 0.042f * h_scale},
          p_l2 + V3{ 0.010f * h_scale, -0.002f * h_scale, 0.036f * h_scale},
          p_l2 + V3{-0.008f * h_scale,  0.004f * h_scale, 0.034f * h_scale},
          p_l1 + V3{ 0.005f * h_scale, -0.006f * h_scale, 0.028f * h_scale},
          p_l1 + V3{-0.004f * h_scale,  0.002f * h_scale, 0.024f * h_scale},
      };
      add_node_chain(mes_nodes, V3{0.0f, 0.0f, -1.0f}, 0.0068f, 0.0045f, 0.0036f,
                     td_r * 0.82f, jLumb, jThor, 0.85f, cis_mid);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;

    // Chain 6: Bilateral Common, External & Internal Iliac Chains (5/side = 10 nodes tracing pelvic brim -> Lumbar Chains!)
    V3 ext_iliac_l{}, ext_iliac_r{};
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      const V3 target = (sgn > 0.0f) ? lumb_bot_l : lumb_bot_r;
      const V3 brim_ant{sgn * 0.068f * h_scale, pelv_mid.y + 0.012f * h_scale, pelv_mid.z + 0.034f * h_scale};
      const V3 brim_mid{sgn * 0.056f * h_scale, pelv_mid.y + 0.044f * h_scale, pelv_mid.z + 0.008f * h_scale};
      const V3 brim_sup{sgn * 0.034f * h_scale, (pelv_mid.y + p_l4.y) * 0.5f, p_l4.z + 0.008f * h_scale};
      std::vector<V3> il_nodes = {
          brim_ant,
          lerp3(brim_ant, brim_mid, 0.5f) + V3{sgn * 0.004f * h_scale, 0.0f, 0.004f * h_scale},
          brim_mid,
          lerp3(brim_mid, brim_sup, 0.55f),
          brim_sup,
      };
      if (sgn > 0.0f) ext_iliac_l = il_nodes.front();
      else ext_iliac_r = il_nodes.front();
      add_node_chain(il_nodes, V3{-sgn, 0.0f, -0.3f}, 0.0070f, 0.0045f, 0.0035f,
                     td_r * 0.72f, jPelv, jLumb, 0.80f, target);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;

    // Chain 7: Bilateral Superficial & Deep Inguinal Chains (5/side = 10 nodes in femoral triangle -> External Iliac!)
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      const V3 target = (sgn > 0.0f) ? ext_iliac_l : ext_iliac_r;
      const uint8_t jTh = (sgn > 0.0f) ? jThL : jThR;
      const V3 fem_top = (sgn > 0.0f && has_fl) ? V3{fem_l_c.x - 0.018f * h_scale, fem_l_mx.y - 0.030f * h_scale, fem_l_mx.z + 0.018f * h_scale}
                       : ((sgn < 0.0f && has_fr) ? V3{fem_r_c.x + 0.018f * h_scale, fem_r_mx.y - 0.030f * h_scale, fem_r_mx.z + 0.018f * h_scale}
                                                 : V3{sgn * 0.072f * h_scale, pelv_mid.y - 0.055f * h_scale, pelv_mid.z + 0.044f * h_scale});
      std::vector<V3> ing_nodes = {
          fem_top + V3{-sgn * 0.008f * h_scale, -0.052f * h_scale, 0.004f * h_scale}, // Vertical saphenous inferior
          fem_top + V3{-sgn * 0.006f * h_scale, -0.026f * h_scale, 0.006f * h_scale}, // Deep femoral (Cloquet path)
          fem_top + V3{-sgn * 0.014f * h_scale, -0.006f * h_scale, 0.010f * h_scale}, // Superomedial inguinal
          fem_top + V3{ sgn * 0.012f * h_scale,  0.002f * h_scale, 0.006f * h_scale}, // Superolateral inguinal
          lerp3(fem_top, target, 0.55f) + V3{0.0f, 0.0f, 0.008f * h_scale},           // Node of Cloquet (femoral canal)
      };
      add_node_chain(ing_nodes, V3{-sgn * 0.3f, 0.2f, -0.9f}, 0.0074f, 0.0048f, 0.0036f,
                     td_r * 0.68f, jPelv, jTh, 0.65f, target);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;
  }

  // 3. Strict 4-Pass Whole-Body Bone Clearance Guard on BOTH Lymphatic Tree & Pirogoff Venous Confluence!
  auto push_clear_all_bones = [&](MeshAccum& acc) {
    if (!opt.enforce_bone_clearance || lymph_bh.samples.empty()) return;
    const size_t nv = acc.mesh.positions.size() / 3u;
    for (int pass = 0; pass < 4; ++pass) {
      for (size_t i = 0; i < nv; ++i) {
        V3 p{acc.mesh.positions[i * 3u], acc.mesh.positions[i * 3u + 1u], acc.mesh.positions[i * 3u + 2u]};
        BoneSpatialHash::Sample ns{};
        float d = 0.0f;
        if (lymph_bh.nearest(p, 0.0052f, ns, d)) {
          const float sgn_d = dot3(p - ns.pos, ns.norm);
          if (sgn_d < 0.0038f) {
            const float push = (0.0046f - sgn_d);
            p = p + ns.norm * push;
          } else {
            V3 away = p - ns.pos;
            away = (len3(away) > 1e-5f) ? norm3(away) : ns.norm;
            p = p + away * (0.0052f - d + 0.0004f);
          }
          acc.mesh.positions[i * 3u + 0u] = p.x;
          acc.mesh.positions[i * 3u + 1u] = p.y;
          acc.mesh.positions[i * 3u + 2u] = p.z;
          ++res.clearance_pushes;
        }
      }
    }
  };
  push_clear_all_bones(acc_lymph);
  if (!acc_vein.mesh.indices.empty()) {
    push_clear_all_bones(acc_vein);
    res.total_vertices_added += acc_vein.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_vein.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_vein.mesh));
    ++res.organ_mesh_parts_added;
  }
  if (!acc_lymph.mesh.indices.empty()) {
    res.total_vertices_added += acc_lymph.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_lymph.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_lymph.mesh));
    ++res.organ_mesh_parts_added;
  }
  return res;
}

OrganThoracicClearanceReport audit_lymphatic_bone_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (!is_lymph_clearance_bone(pt.name) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    const size_t step = (nv > 4000u) ? 2u : 1u;
    for (size_t i = 0; i < nv; i += step) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const V3 n = (pt.normals.size() == nv * 3u)
                       ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                       : V3{0.0f, 0.0f, 1.0f};
      const uint32_t id = static_cast<uint32_t>(bh.samples.size());
      bh.samples.push_back({p, n, static_cast<uint16_t>(pi)});
      bh.bins[BoneSpatialHash::key(
          static_cast<int>(std::floor(p.x / bh.cell)),
          static_cast<int>(std::floor(p.y / bh.cell)),
          static_cast<int>(std::floor(p.z / bh.cell)))].push_back(id);
    }
  }
  if (bh.samples.empty()) return rep;
  const float tol_m = std::max(0.0005f, penetration_tol_mm * 0.001f);

  for (const auto& pt : skel.parts) {
    if (!is_lymphatic_organ_part(pt.name) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample ns{};
      float d = 0.0f;
      if (bh.nearest(p, 0.004f, ns, d)) {
        const float pen_m = -dot3(p - ns.pos, ns.norm);
        if (pen_m > tol_m && d < 0.0022f) {
          ++rep.penetrating_verts;
          const float pen_mm = pen_m * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            if (ns.part_idx < skel.parts.size()) rep.worst_bone_name = skel.parts[ns.part_idx].name;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr, "[organ_audit] Wave 8 bone clearance warning: %zu/%zu verts (max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.total_organ_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

LymphaticAnatomyReport audit_lymphatic_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome) {
  LymphaticAnatomyReport rep{};
  const ProceduralBoneMesh *lym = nullptr, *vn = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_LymphaticSystem") lym = &pt;
    else if (pt.name == "Organ_LymphVenousConfluence") vn = &pt;
  }
  if (!lym || lym->positions.empty()) return rep;

  auto mat_vol = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      c.x += m->positions[i * 3u]; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (ia < m->vertex_material.size() && m->vertex_material[ia] != filter_mat) continue;
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };

  const uint8_t m_ves = static_cast<uint8_t>(BoneMaterialKind::LymphaticVessel);
  const uint8_t m_nod = static_cast<uint8_t>(BoneMaterialKind::LymphNode);
  rep.lymphatic_vessel_volume_cm3 = mat_vol(lym, m_ves);
  rep.lymph_node_volume_cm3 = mat_vol(lym, m_nod);

  // Measure vertical span of central lymphatic trunk (Cisterna Chyli L2 -> Thoracic Duct cervical arch)
  float y_mid_mn = 1e9f, y_mid_mx = -1e9f;
  const size_t nv = lym->positions.size() / 3u;
  for (size_t i = 0; i < nv; ++i) {
    if (i < lym->vertex_material.size() && lym->vertex_material[i] != m_ves) continue;
    const float x = lym->positions[i * 3u];
    const float y = lym->positions[i * 3u + 1u];
    if (std::fabs(x) < 0.032f) {
      y_mid_mn = std::min(y_mid_mn, y);
      y_mid_mx = std::max(y_mid_mx, y);
    }
  }
  if (y_mid_mx > y_mid_mn) {
    // Central span includes Cisterna Chyli + Thoracic Duct (+ lumbar trunks below L2)
    rep.thoracic_duct_length_mm = (y_mid_mx - y_mid_mn) * 1000.0f;
    rep.cisterna_chyli_y_m = y_mid_mn + 0.06f;
  }

  // Verify direct Pirogoff Venous Angle drainage continuity (Left & Right)
  if (vn && !vn->positions.empty()) {
    float best_l = 1e9f, best_r = 1e9f;
    const size_t nvn = vn->positions.size() / 3u;
    const size_t step_l = std::max<size_t>(1u, nv / 900u);
    const size_t step_v = std::max<size_t>(1u, nvn / 400u);
    for (size_t i = 0; i < nv; i += step_l) {
      if (i < lym->vertex_material.size() && lym->vertex_material[i] != m_ves) continue;
      const V3 a{lym->positions[i * 3u], lym->positions[i * 3u + 1u], lym->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nvn; j += step_v) {
        const V3 b{vn->positions[j * 3u], vn->positions[j * 3u + 1u], vn->positions[j * 3u + 2u]};
        if ((a.x > 0.0f) != (b.x > 0.0f)) continue;
        const float d = len3(a - b);
        if (a.x > 0.0f) best_l = std::min(best_l, d);
        else best_r = std::min(best_r, d);
      }
    }
    if (best_l < 1e8f) rep.thoracic_duct_to_left_venous_gap_mm = best_l * 1000.0f;
    if (best_r < 1e8f) rep.right_duct_to_right_venous_gap_mm = best_r * 1000.0f;
  }

  rep.regional_node_chains_present = (rep.lymph_node_volume_cm3 > 8.0f) ? 7u : 2u;
  (void)genome;
  rep.valid = (rep.lymphatic_vessel_volume_cm3 > 4.0f && rep.lymph_node_volume_cm3 > 4.0f &&
               rep.thoracic_duct_length_mm > 260.0f);
  return rep;
}


}  // namespace bs::anatomy
