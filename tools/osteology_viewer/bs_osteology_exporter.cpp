// SPDX-License-Identifier: AGPL-3.0-only
/**
 * CT-Grounded Morphable Osteology Mesh Bundle Exporter (`bs_osteology_exporter`).
 *
 * When a trained `BSSM0001` clinical CT Statistical Shape Model (`bs_osteology_ssm.bin`,
 * trained on 102 adult CT skeletons from OpenSkeleton, CC-BY-4.0) is available, exports:
 *   1. Version-2 morphable binary bundle (`osteology_meshes.bin` + `osteology_meshes_index.json`)
 *      with 1-to-1 vertex correspondence across Female 28y, Male 28y, and Adult 82y remodeling,
 *      baked CT crevice AO, and shared indices -> enabling 60 FPS real-time GPU dimorphism &
 *      age morphing + side-by-side Female vs Male comparison in `tools/osteology_viewer/index.html`.
 *   2. Optional `--export-quasiray <dir>` Wavefront `.obj` suite for photorealistic `QuasiRay++`
 *      WebGPU Global Illumination gallery renders.
 *
 * Falls back cleanly to zero-GLB procedural SDF synthesis when no external CT SSM is staged.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/clothing_props_system.h"
#include "anatomy/containment_audit.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_head_system.h"
#include "anatomy/hair_system.h"
#include "anatomy/histology_micro_system.h"
#include "anatomy/lacrimal_tear_system.h"
#include "anatomy/ligament_system.h"
#include "anatomy/lymphatic_system.h"
#include "anatomy/muscle_system.h"
#include "anatomy/nervous_system.h"
#include "anatomy/pharynx_larynx_system.h"
#include "anatomy/skin_system.h"
#include "anatomy/vascular_system.h"
#include "anatomy/visceral_organ_system.h"
#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/human_genotype.h"
#include "physiology/neuro_sensory_engine.h"

namespace fs_std = std::filesystem;

namespace {

struct TargetEntry {
  const char* key;
  bs::anatomy::BoneIsolationTarget target;
  float fallback_voxel_mm;
};

constexpr TargetEntry kTargets[] = {
    {"PubicBoneRight",           bs::anatomy::BoneIsolationTarget::PubicBoneRight,           1.8f},
    {"IliumRight",               bs::anatomy::BoneIsolationTarget::IliumRight,               3.0f},
    {"IschiumRight",             bs::anatomy::BoneIsolationTarget::IschiumRight,             2.4f},
    {"PelvisSacrum",             bs::anatomy::BoneIsolationTarget::PelvisSacrum,             3.8f},
    {"SacrumCoccyx",             bs::anatomy::BoneIsolationTarget::SacrumCoccyx,             2.6f},
    {"Coccyx",                   bs::anatomy::BoneIsolationTarget::Coccyx,                   1.6f},
    {"AtlasC1",                  bs::anatomy::BoneIsolationTarget::AtlasC1,                  1.6f},
    {"AxisC2",                   bs::anatomy::BoneIsolationTarget::AxisC2,                   1.6f},
    {"CervicalSpineC1C7",        bs::anatomy::BoneIsolationTarget::CervicalSpineC1C7,        2.2f},
    {"ThoracicSpineT1T12",       bs::anatomy::BoneIsolationTarget::ThoracicSpineT1T12,       3.0f},
    {"LumbarVertebraL4",         bs::anatomy::BoneIsolationTarget::LumbarVertebraL4,         2.2f},
    {"VertebraL4Internal",       bs::anatomy::BoneIsolationTarget::VertebraL4Internal,       1.6f},
    {"Sternum",                  bs::anatomy::BoneIsolationTarget::Sternum,                  2.6f},
    {"ThoracicCage",             bs::anatomy::BoneIsolationTarget::ThoracicCage,             4.8f},
    {"CraniumMandible",          bs::anatomy::BoneIsolationTarget::CraniumMandible,          3.4f},
    {"FrontalBone",              bs::anatomy::BoneIsolationTarget::FrontalBone,              2.4f},
    {"ParietalRight",            bs::anatomy::BoneIsolationTarget::ParietalRight,            2.4f},
    {"TemporalRight",            bs::anatomy::BoneIsolationTarget::TemporalRight,            2.2f},
    {"TemporalPetrousMicroRight",bs::anatomy::BoneIsolationTarget::TemporalPetrousMicroRight,1.2f},
    {"CranialBaseCanals",        bs::anatomy::BoneIsolationTarget::CranialBaseCanals,        1.8f},
    {"OccipitalBone",            bs::anatomy::BoneIsolationTarget::OccipitalBone,            2.4f},
    {"SphenoidBone",             bs::anatomy::BoneIsolationTarget::SphenoidBone,             1.8f},
    {"EthmoidBone",              bs::anatomy::BoneIsolationTarget::EthmoidBone,              1.6f},
    {"MaxillaRight",             bs::anatomy::BoneIsolationTarget::MaxillaRight,             2.0f},
    {"ZygomaticRight",           bs::anatomy::BoneIsolationTarget::ZygomaticRight,           1.8f},
    {"NasalBones",               bs::anatomy::BoneIsolationTarget::NasalBones,               1.4f},
    {"LacrimalRight",            bs::anatomy::BoneIsolationTarget::LacrimalRight,            1.2f},
    {"PalatineRight",            bs::anatomy::BoneIsolationTarget::PalatineRight,            1.4f},
    {"InferiorNasalConchaRight", bs::anatomy::BoneIsolationTarget::InferiorNasalConchaRight, 1.4f},
    {"VomerBone",                bs::anatomy::BoneIsolationTarget::VomerBone,                1.4f},
    {"AuditoryOssiclesRight",    bs::anatomy::BoneIsolationTarget::AuditoryOssiclesRight,    0.5f},
    {"Mandible",                 bs::anatomy::BoneIsolationTarget::Mandible,                 2.4f},
    {"MolarCariesSpecimen",      bs::anatomy::BoneIsolationTarget::MolarCariesSpecimen,      0.6f},
    {"Hyoid",                    bs::anatomy::BoneIsolationTarget::Hyoid,                    1.4f},
    {"ScapulaRight",             bs::anatomy::BoneIsolationTarget::ScapulaRight,             3.0f},
    {"ClavicleRight",            bs::anatomy::BoneIsolationTarget::ClavicleRight,            2.4f},
    {"HumerusRight",             bs::anatomy::BoneIsolationTarget::HumerusRight,             3.6f},
    {"RadiusRight",              bs::anatomy::BoneIsolationTarget::RadiusRight,              2.6f},
    {"UlnaRight",                bs::anatomy::BoneIsolationTarget::UlnaRight,                2.6f},
    {"ForearmRight",             bs::anatomy::BoneIsolationTarget::ForearmRight,             3.2f},
    {"HandRight27",              bs::anatomy::BoneIsolationTarget::HandRight27,              2.2f},
    {"TriquetrumRight",          bs::anatomy::BoneIsolationTarget::TriquetrumRight,          1.0f},
    {"FemurRight",               bs::anatomy::BoneIsolationTarget::FemurRight,               4.0f},
    {"FemurProximalTrabecular",  bs::anatomy::BoneIsolationTarget::FemurProximalTrabecular,  2.2f},
    {"FemurRightOsteosarcoma",   bs::anatomy::BoneIsolationTarget::FemurRightOsteosarcoma,   3.6f},
    {"KneeJointRight",           bs::anatomy::BoneIsolationTarget::KneeJointRight,           2.0f},
    {"PatellaRight",             bs::anatomy::BoneIsolationTarget::PatellaRight,             1.8f},
    {"TibiaRight",               bs::anatomy::BoneIsolationTarget::TibiaRight,               3.2f},
    {"FibulaRight",              bs::anatomy::BoneIsolationTarget::FibulaRight,              2.4f},
    {"LowerLegRight",            bs::anatomy::BoneIsolationTarget::LowerLegRight,            3.8f},
    {"FootRight26",              bs::anatomy::BoneIsolationTarget::FootRight26,              2.4f},
    {"FullSkeleton206",          bs::anatomy::BoneIsolationTarget::FullSkeleton206,          3.6f},
};

struct PackedPartRange {
  std::string name;
  uint32_t v_start = 0;
  uint32_t v_count = 0;
  uint32_t i_start = 0;
  uint32_t i_count = 0;
};

struct PackedMorphRecord {
  std::string key;
  std::string source;
  std::string bin_file;
  bool morphable = false;
  bool rigged = false;
  uint64_t byte_offset = 0;
  uint32_t num_verts = 0;
  uint32_t num_indices = 0;
  std::array<float, 3> bmin_f{0, 0, 0};
  std::array<float, 3> bmax_f{0, 0, 0};
  std::array<float, 3> bmin_m{0, 0, 0};
  std::array<float, 3> bmax_m{0, 0, 0};
  std::array<float, 3> bmin_age{0, 0, 0};
  std::array<float, 3> bmax_age{0, 0, 0};
  bs::anatomy::SkeletonRig rig_f{};
  bs::anatomy::SkeletonRig rig_m{};
  bs::anatomy::SkeletonRig rig_age{};
  std::vector<PackedPartRange> parts;
};

struct CellKey {
  int32_t x, y, z;
  int8_t nb;    // Dominant-axis signed normal bucket (0..5): prevents merging outer & inner cranial/scapular walls!
  uint8_t mat;  // Per-vertex material bucket: preserves crisp articular cartilage borders during LOD decimation!
  bool operator==(const CellKey& o) const noexcept {
    return x == o.x && y == o.y && z == o.z && nb == o.nb && mat == o.mat;
  }
};
struct CellKeyHash {
  size_t operator()(const CellKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ull;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ull;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ull;
    h ^= static_cast<uint64_t>(static_cast<uint8_t>(k.nb)) * 2654435761ull;
    h ^= static_cast<uint64_t>(k.mat) * 2246822519ull;
    return static_cast<size_t>(h);
  }
};

inline int8_t normal_bucket_6(float nx, float ny, float nz) noexcept {
  const float ax = std::fabs(nx), ay = std::fabs(ny), az = std::fabs(nz);
  if (ax >= ay && ax >= az) return (nx >= 0.0f) ? 0 : 1;
  if (ay >= ax && ay >= az) return (ny >= 0.0f) ? 2 : 3;
  return (nz >= 0.0f) ? 4 : 5;
}

void recompute_normals_flat(
    const std::vector<float>& pos, const std::vector<uint32_t>& idx, std::vector<float>& norm) {
  const size_t nv = pos.size() / 3u;
  norm.assign(nv * 3u, 0.0f);
  for (size_t t = 0; t + 2 < idx.size(); t += 3u) {
    const uint32_t i0 = idx[t], i1 = idx[t + 1], i2 = idx[t + 2];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const float ax = pos[i0 * 3u], ay = pos[i0 * 3u + 1u], az = pos[i0 * 3u + 2u];
    const float e1x = pos[i1 * 3u] - ax, e1y = pos[i1 * 3u + 1u] - ay, e1z = pos[i1 * 3u + 2u] - az;
    const float e2x = pos[i2 * 3u] - ax, e2y = pos[i2 * 3u + 1u] - ay, e2z = pos[i2 * 3u + 2u] - az;
    const float nx = e1y * e2z - e1z * e2y;
    const float ny = e1z * e2x - e1x * e2z;
    const float nz = e1x * e2y - e1y * e2x;
    for (uint32_t k : {i0, i1, i2}) {
      norm[k * 3u] += nx; norm[k * 3u + 1u] += ny; norm[k * 3u + 2u] += nz;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const float l = std::sqrt(norm[i * 3u] * norm[i * 3u] + norm[i * 3u + 1u] * norm[i * 3u + 1u] +
                              norm[i * 3u + 2u] * norm[i * 3u + 2u]);
    if (l > 1e-10f) {
      norm[i * 3u] /= l; norm[i * 3u + 1u] /= l; norm[i * 3u + 2u] /= l;
    } else {
      norm[i * 3u + 1u] = 1.0f;
    }
  }
}

/// Synchronized vertex-clustering LOD across 3 corresponding CT states (Female, Male, Age82)
/// so they retain 100% identical vertex order and shared triangle indices for 60 FPS GPU morphing!
void decimate_triple_synchronized(
    bs::anatomy::ProceduralSkeleton& sf, bs::anatomy::ProceduralSkeleton& sm,
    bs::anatomy::ProceduralSkeleton& sa, float cell_size_m) {
  if (cell_size_m <= 1e-5f) return;
  const size_t np = std::min({sf.parts.size(), sm.parts.size(), sa.parts.size()});
  for (size_t pi = 0; pi < np; ++pi) {
    auto& pf = sf.parts[pi];
    auto& pm = sm.parts[pi];
    auto& pa = sa.parts[pi];
    const size_t nv = pf.positions.size() / 3u;
    if (pf.material != bs::anatomy::BoneMaterialKind::CorticalBone ||
        pf.name == "HyoidBone" || pf.name == "CoccyxCo1ToCo4" ||
        pf.name == "SphenoidBone" || pf.name == "EthmoidBone" || pf.name == "VomerBone" ||
        pf.name.rfind("Malleus_", 0) == 0 || pf.name.rfind("Incus_", 0) == 0 || pf.name.rfind("Stapes_", 0) == 0 ||
        pf.name.rfind("Lacrimal_", 0) == 0 || pf.name.rfind("Palatine_", 0) == 0 ||
        pf.name.rfind("InferiorNasalConcha_", 0) == 0 ||
        nv < 400u || pm.positions.size() != pf.positions.size() || pa.positions.size() != pf.positions.size()) {
      continue;
    }
    // Keep thin double-walled cranial vault ("Head") at crisp 2.8 mm & sculpted Sternum costal notches at 1.8 mm!
    const float local_cell = (pf.name == "Head") ? std::min(cell_size_m, 0.0028f)
                             : ((pf.name == "Sternum") ? std::min(cell_size_m, 0.0018f)
                             : ((pf.indices.size() / 3u > 12000u) ? cell_size_m : (cell_size_m * 0.58f)));
    const float inv = 1.0f / local_cell;
    const bool has_norm = (pf.normals.size() == nv * 3u), has_ao = (pf.vertex_ao.size() == nv);
    const bool has_jid = (pf.vertex_joint_id.size() == nv), has_vmat = (pf.vertex_material.size() == nv);
    const uint8_t def_mat = static_cast<uint8_t>(pf.material);

    std::unordered_map<CellKey, uint32_t, CellKeyHash> cell_map;
    cell_map.reserve(nv / 2u + 16u);
    std::vector<uint32_t> remap(nv, 0u), cnt;
    std::vector<double> sx_f, sy_f, sz_f, sx_m, sy_m, sz_m, sx_a, sy_a, sz_a, sao, scart;
    std::vector<uint8_t> new_jid, new_vmat;
    for (size_t i = 0; i < nv; ++i) {
      const float mx = 0.5f * (pf.positions[i * 3u] + pm.positions[i * 3u]);
      const float my = 0.5f * (pf.positions[i * 3u + 1u] + pm.positions[i * 3u + 1u]);
      const float mz = 0.5f * (pf.positions[i * 3u + 2u] + pm.positions[i * 3u + 2u]);
      const int8_t nb = has_norm ? normal_bucket_6(pf.normals[i * 3u], pf.normals[i * 3u + 1u], pf.normals[i * 3u + 2u]) : 0;
      const uint8_t vm = has_vmat ? pf.vertex_material[i] : def_mat;
      // Keep cortical bone (0) & smooth articular cartilage (18 or 211..232) welded in the SAME CellKey!
      const bool is_cart_vm = (vm == 18u || (vm >= 211u && vm <= 232u));
      const double cw = (vm >= 211u && vm <= 232u) ? (static_cast<double>(vm - 210u) / 22.0) : (vm == 18u ? 1.0 : 0.0);
      const uint8_t key_mat = is_cart_vm ? 0u : vm;
      const CellKey ck{static_cast<int32_t>(std::floor(mx * inv)), static_cast<int32_t>(std::floor(my * inv)),
                       static_cast<int32_t>(std::floor(mz * inv)), nb, key_mat};
      auto it = cell_map.find(ck);
      uint32_t nid = 0u;
      if (it == cell_map.end()) {
        nid = static_cast<uint32_t>(cnt.size());
        cell_map.emplace(ck, nid);
        sx_f.push_back(pf.positions[i * 3u]); sy_f.push_back(pf.positions[i * 3u + 1u]); sz_f.push_back(pf.positions[i * 3u + 2u]);
        sx_m.push_back(pm.positions[i * 3u]); sy_m.push_back(pm.positions[i * 3u + 1u]); sz_m.push_back(pm.positions[i * 3u + 2u]);
        sx_a.push_back(pa.positions[i * 3u]); sy_a.push_back(pa.positions[i * 3u + 1u]); sz_a.push_back(pa.positions[i * 3u + 2u]);
        sao.push_back(has_ao ? static_cast<double>(pf.vertex_ao[i]) : 225.0);
        scart.push_back(cw);
        new_jid.push_back(has_jid ? pf.vertex_joint_id[i] : 0u);
        if (has_vmat) new_vmat.push_back(key_mat);
        cnt.push_back(1u);
      } else {
        nid = it->second;
        sx_f[nid] += pf.positions[i * 3u]; sy_f[nid] += pf.positions[i * 3u + 1u]; sz_f[nid] += pf.positions[i * 3u + 2u];
        sx_m[nid] += pm.positions[i * 3u]; sy_m[nid] += pm.positions[i * 3u + 1u]; sz_m[nid] += pm.positions[i * 3u + 2u];
        sx_a[nid] += pa.positions[i * 3u]; sy_a[nid] += pa.positions[i * 3u + 1u]; sz_a[nid] += pa.positions[i * 3u + 2u];
        sao[nid] += has_ao ? static_cast<double>(pf.vertex_ao[i]) : 225.0;
        scart[nid] += cw;
        cnt[nid] += 1u;
      }
      remap[i] = nid;
    }

    const size_t new_nv = cnt.size();
    std::vector<float> new_pf(new_nv * 3u), new_pm(new_nv * 3u), new_pa(new_nv * 3u);
    std::vector<uint8_t> new_ao(new_nv);
    for (size_t i = 0; i < new_nv; ++i) {
      const double ic = 1.0 / static_cast<double>(cnt[i]);
      new_pf[i * 3u] = static_cast<float>(sx_f[i] * ic); new_pf[i * 3u + 1u] = static_cast<float>(sy_f[i] * ic); new_pf[i * 3u + 2u] = static_cast<float>(sz_f[i] * ic);
      new_pm[i * 3u] = static_cast<float>(sx_m[i] * ic); new_pm[i * 3u + 1u] = static_cast<float>(sy_m[i] * ic); new_pm[i * 3u + 2u] = static_cast<float>(sz_m[i] * ic);
      new_pa[i * 3u] = static_cast<float>(sx_a[i] * ic); new_pa[i * 3u + 1u] = static_cast<float>(sy_a[i] * ic); new_pa[i * 3u + 2u] = static_cast<float>(sz_a[i] * ic);
      new_ao[i] = static_cast<uint8_t>(std::clamp(sao[i] * ic, 0.0, 255.0));
      if (has_vmat && new_vmat[i] == 0u && (scart[i] * ic) > 0.02) {
        new_vmat[i] = static_cast<uint8_t>(std::clamp(210 + static_cast<int>(std::lround(scart[i] * ic * 22.0)), 211, 232));
      }
    }

    std::vector<uint32_t> new_idx;
    new_idx.reserve(pf.indices.size());
    for (size_t t = 0; t + 2 < pf.indices.size(); t += 3u) {
      const uint32_t oi0 = pf.indices[t], oi1 = pf.indices[t + 1u], oi2 = pf.indices[t + 2u];
      const uint32_t a = remap[oi0], b = remap[oi1], c = remap[oi2];
      if (a == b || b == c || c == a) continue;
      if (has_norm) {
        const float ax = new_pf[a * 3u], ay = new_pf[a * 3u + 1u], az = new_pf[a * 3u + 2u];
        const float e1x = new_pf[b * 3u] - ax, e1y = new_pf[b * 3u + 1u] - ay, e1z = new_pf[b * 3u + 2u] - az;
        const float e2x = new_pf[c * 3u] - ax, e2y = new_pf[c * 3u + 1u] - ay, e2z = new_pf[c * 3u + 2u] - az;
        const float fnx = e1y * e2z - e1z * e2y, fny = e1z * e2x - e1x * e2z, fnz = e1x * e2y - e1y * e2x;
        if (fnx * fnx + fny * fny + fnz * fnz < 1e-20f) continue;
        const float onx = pf.normals[oi0 * 3u] + pf.normals[oi1 * 3u] + pf.normals[oi2 * 3u];
        const float ony = pf.normals[oi0 * 3u + 1u] + pf.normals[oi1 * 3u + 1u] + pf.normals[oi2 * 3u + 1u];
        const float onz = pf.normals[oi0 * 3u + 2u] + pf.normals[oi1 * 3u + 2u] + pf.normals[oi2 * 3u + 2u];
        if ((fnx * onx + fny * ony + fnz * onz) < 0.0f) continue;
      }
      new_idx.push_back(a); new_idx.push_back(b); new_idx.push_back(c);
    }
    if (new_idx.empty()) continue;

    pf.positions = std::move(new_pf); pm.positions = std::move(new_pm); pa.positions = std::move(new_pa);
    pf.vertex_ao = std::move(new_ao);
    if (has_jid) pf.vertex_joint_id = std::move(new_jid);
    if (has_vmat) pf.vertex_material = std::move(new_vmat);
    pf.indices = new_idx; pm.indices = new_idx; pa.indices = new_idx;
    recompute_normals_flat(pf.positions, pf.indices, pf.normals);
    recompute_normals_flat(pm.positions, pm.indices, pm.normals);
    recompute_normals_flat(pa.positions, pa.indices, pa.normals);
  }
}

std::pair<std::array<float, 3>, std::array<float, 3>> compute_bbox(const bs::anatomy::ProceduralSkeleton& skel) {
  std::array<float, 3> mn{1e9f, 1e9f, 1e9f};
  std::array<float, 3> mx{-1e9f, -1e9f, -1e9f};
  for (const auto& p : skel.parts) {
    for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
      mn[0] = std::min(mn[0], p.positions[i]);     mx[0] = std::max(mx[0], p.positions[i]);
      mn[1] = std::min(mn[1], p.positions[i + 1]); mx[1] = std::max(mx[1], p.positions[i + 1]);
      mn[2] = std::min(mn[2], p.positions[i + 2]); mx[2] = std::max(mx[2], p.positions[i + 2]);
    }
  }
  return {mn, mx};
}

void quantize_positions(
    const bs::anatomy::ProceduralSkeleton& skel, const std::array<float, 3>& mn,
    const std::array<float, 3>& mx, std::vector<uint16_t>& out) {
  const float sx = std::max(1e-5f, mx[0] - mn[0]);
  const float sy = std::max(1e-5f, mx[1] - mn[1]);
  const float sz = std::max(1e-5f, mx[2] - mn[2]);
  for (const auto& p : skel.parts) {
    const size_t nv = p.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      out.push_back(static_cast<uint16_t>(std::clamp((p.positions[i * 3u + 0u] - mn[0]) / sx * 65535.0f, 0.0f, 65535.0f)));
      out.push_back(static_cast<uint16_t>(std::clamp((p.positions[i * 3u + 1u] - mn[1]) / sy * 65535.0f, 0.0f, 65535.0f)));
      out.push_back(static_cast<uint16_t>(std::clamp((p.positions[i * 3u + 2u] - mn[2]) / sz * 65535.0f, 0.0f, 65535.0f)));
    }
  }
}

void quantize_normals(const bs::anatomy::ProceduralSkeleton& skel, std::vector<int8_t>& out) {
  for (const auto& p : skel.parts) {
    const size_t nv = p.normals.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      out.push_back(static_cast<int8_t>(std::clamp(p.normals[i * 3u + 0u] * 127.0f, -127.0f, 127.0f)));
      out.push_back(static_cast<int8_t>(std::clamp(p.normals[i * 3u + 1u] * 127.0f, -127.0f, 127.0f)));
      out.push_back(static_cast<int8_t>(std::clamp(p.normals[i * 3u + 2u] * 127.0f, -127.0f, 127.0f)));
    }
  }
}

inline uint64_t pack_grid_key(int32_t ix, int32_t iy, int32_t iz) noexcept {
  const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(ix + 100000)) & 0x1FFFFFull;
  const uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(iy + 100000)) & 0x1FFFFFull;
  const uint64_t uz = static_cast<uint64_t>(static_cast<uint32_t>(iz + 100000)) & 0x1FFFFFull;
  return (ux << 42u) | (uy << 21u) | uz;
}

/// Partitions a bilateral mesh (e.g. Skin_Feet / Skin_Hands) into triangle-connected components
/// and returns per-vertex `is_left` (1 = Left +X component, 0 = Right -X component).
std::vector<uint8_t> compute_component_is_left(const bs::anatomy::ProceduralBoneMesh& p) {
  const size_t nv = p.positions.size() / 3u;
  std::vector<uint8_t> out(nv, 1u);
  if (nv == 0u) return out;
  std::vector<uint32_t> uf(nv);
  for (size_t i = 0u; i < nv; ++i) uf[i] = static_cast<uint32_t>(i);
  auto uf_find = [&](uint32_t x) {
    while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
    return x;
  };
  for (size_t t = 0u; t + 2u < p.indices.size(); t += 3u) {
    const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const uint32_t ra = uf_find(a), rb = uf_find(b), rc = uf_find(c);
    if (ra != rb) uf[rb] = ra;
    if (ra != rc) uf[rc] = ra;
  }
  std::unordered_map<uint32_t, std::pair<double, size_t>> comp_x;
  for (size_t i = 0u; i < nv; ++i) {
    auto& acc = comp_x[uf_find(static_cast<uint32_t>(i))];
    acc.first += static_cast<double>(p.positions[i * 3u]);
    acc.second += 1u;
  }
  for (size_t i = 0u; i < nv; ++i) {
    const auto& acc = comp_x[uf_find(static_cast<uint32_t>(i))];
    const double mx = (acc.second > 0u) ? (acc.first / static_cast<double>(acc.second)) : static_cast<double>(p.positions[i * 3u]);
    out[i] = (mx >= 0.0) ? 1u : 0u;
  }
  return out;
}

void append_morph_bundle_entry(
    bs::anatomy::ProceduralSkeleton& sf, bs::anatomy::ProceduralSkeleton& sm,
    bs::anatomy::ProceduralSkeleton& sa, const std::string& key, const std::string& source,
    bool enable_rig, std::vector<uint8_t>& bin, std::vector<PackedMorphRecord>& manifest) {
  const uint32_t nv_f = static_cast<uint32_t>(sf.total_vertices());
  const uint32_t ni_f = static_cast<uint32_t>(sf.total_triangles() * 3u);
  if (nv_f == 0u || ni_f == 0u) return;

  const bool morphable = (sm.total_vertices() == nv_f && sa.total_vertices() == nv_f &&
                          sm.total_triangles() * 3u == ni_f);
  if (!morphable && key == "FullSkeleton206") {
    std::fprintf(stderr,
                 "[atlas_export] WARNING %s morph=0: F28=%u (parts=%zu), M28=%zu (parts=%zu), F82=%zu (parts=%zu)\n",
                 key.c_str(), nv_f, sf.parts.size(), sm.total_vertices(), sm.parts.size(),
                 sa.total_vertices(), sa.parts.size());
    const size_t mp = std::min({sf.parts.size(), sm.parts.size(), sa.parts.size()});
    for (size_t pi = 0; pi < mp; ++pi) {
      const size_t vf = sf.parts[pi].positions.size() / 3u;
      const size_t vm = sm.parts[pi].positions.size() / 3u;
      const size_t va = sa.parts[pi].positions.size() / 3u;
      if (vf != vm || vf != va || sf.parts[pi].name != sm.parts[pi].name || sf.parts[pi].name != sa.parts[pi].name) {
        std::fprintf(stderr, "  mismatch part[%zu]: F28(%s)=%zu, M28(%s)=%zu, F82(%s)=%zu\n",
                     pi, sf.parts[pi].name.c_str(), vf, sm.parts[pi].name.c_str(), vm,
                     sa.parts[pi].name.c_str(), va);
      }
    }
  }
  while ((bin.size() & 3u) != 0u) bin.push_back(0u);

  const auto [mn_f, mx_f] = compute_bbox(sf);
  const auto [mn_m, mx_m] = morphable ? compute_bbox(sm) : std::make_pair(mn_f, mx_f);
  const auto [mn_a, mx_a] = morphable ? compute_bbox(sa) : std::make_pair(mn_f, mx_f);

  PackedMorphRecord rec{};
  rec.key = key;
  rec.source = source;
  rec.morphable = morphable;
  rec.rigged = enable_rig;
  rec.byte_offset = bin.size();
  rec.num_verts = nv_f;
  rec.num_indices = ni_f;
  rec.bmin_f = mn_f; rec.bmax_f = mx_f;
  rec.bmin_m = mn_m; rec.bmax_m = mx_m;
  rec.bmin_age = mn_a; rec.bmax_age = mx_a;
  if (enable_rig) {
    rec.rig_f = bs::anatomy::extract_ct_skeleton_rig(sf);
    rec.rig_m = morphable ? bs::anatomy::extract_ct_skeleton_rig(sm) : rec.rig_f;
    rec.rig_age = morphable ? bs::anatomy::extract_ct_skeleton_rig(sa) : rec.rig_f;
    bs::anatomy::assign_skeleton_joint_ids(sf, rec.rig_f);
    // Lock bilateral Skin_Feet / Skin_Hands vertices strictly to their connected-component side joints
    // so medial toe vertices near x=0 never inherit the opposite ankle joint and stretch a foot bridge!
    for (auto& p : sf.parts) {
      const bool is_feet = (p.name == "Skin_Feet");
      if (!is_feet && p.name != "Skin_Hands") continue;
      const size_t nv = p.positions.size() / 3u;
      if (nv == 0u || p.vertex_joint_id.size() != nv) continue;
      const auto is_left = compute_component_is_left(p);
      auto fix_side = [is_feet](uint8_t j, bool left) noexcept -> uint8_t {
        if (is_feet) {
          if (left) return (j == 19u) ? 18u : ((j == 17u) ? 16u : ((j == 15u) ? 14u : j));
          return (j == 18u) ? 19u : ((j == 16u) ? 17u : ((j == 14u) ? 15u : j));
        }
        if (left) return (j == 13u) ? 12u : ((j == 11u) ? 10u : ((j == 9u) ? 8u : j));
        return (j == 12u) ? 13u : ((j == 10u) ? 11u : ((j == 8u) ? 9u : j));
      };
      const bool has_jb = (p.vertex_joint_id_b.size() == nv);
      for (size_t i = 0u; i < nv; ++i) {
        p.vertex_joint_id[i] = fix_side(p.vertex_joint_id[i], is_left[i] != 0u);
        if (has_jb) p.vertex_joint_id_b[i] = fix_side(p.vertex_joint_id_b[i], is_left[i] != 0u);
      }
    }
  }

  auto push_bytes = [&](const void* ptr, size_t n) {
    const auto* b = static_cast<const uint8_t*>(ptr);
    bin.insert(bin.end(), b, b + n);
  };

  // Layout (version 3):
  //   1. uint16 pos_f[3*nv]
  //   2. int8   norm_f[3*nv]
  //   3. if morphable: uint16 pos_m[3*nv], int8 norm_m[3*nv], uint16 pos_age[3*nv]
  //   4. uint8  mat[nv]
  //   5. uint8  ao[nv]
  //   6. uint8  joint_id[nv]   (0..19 anatomical RigJointId; 0 if unrigged single bone)
  //   7. pad to 4 bytes
  //   8. uint32 indices[ni]
  std::vector<uint16_t> qpos_f, qpos_m, qpos_a;
  std::vector<int8_t> qnorm_f, qnorm_m, qfiber;
  std::vector<uint8_t> qmat, qao, qjid;
  std::vector<uint32_t> idxs;
  qpos_f.reserve(static_cast<size_t>(nv_f) * 3u);
  qnorm_f.reserve(static_cast<size_t>(nv_f) * 3u);
  qmat.reserve(nv_f);
  qao.reserve(nv_f);
  qjid.reserve(nv_f);
  qfiber.reserve(static_cast<size_t>(nv_f) * 2u);
  idxs.reserve(ni_f);

  quantize_positions(sf, mn_f, mx_f, qpos_f);
  quantize_normals(sf, qnorm_f);
  push_bytes(qpos_f.data(), qpos_f.size() * sizeof(uint16_t));
  push_bytes(qnorm_f.data(), qnorm_f.size() * sizeof(int8_t));

  if (morphable) {
    qpos_m.reserve(static_cast<size_t>(nv_f) * 3u);
    qnorm_m.reserve(static_cast<size_t>(nv_f) * 3u);
    qpos_a.reserve(static_cast<size_t>(nv_f) * 3u);
    quantize_positions(sm, mn_m, mx_m, qpos_m);
    quantize_normals(sm, qnorm_m);
    quantize_positions(sa, mn_a, mx_a, qpos_a);
    push_bytes(qpos_m.data(), qpos_m.size() * sizeof(uint16_t));
    push_bytes(qnorm_m.data(), qnorm_m.size() * sizeof(int8_t));
    push_bytes(qpos_a.data(), qpos_a.size() * sizeof(uint16_t));
  }

  uint32_t v_base = 0u;
  uint32_t i_base = 0u;
  static constexpr const char* kToothLabel[8] = {
      "Central Incisor", "Lateral Incisor", "Canine", "1st Premolar",
      "2nd Premolar", "1st Molar", "2nd Molar", "3rd Molar",
  };
  for (const auto& p : sf.parts) {
    const uint32_t nv = static_cast<uint32_t>(p.positions.size() / 3u);
    const uint32_t ni = static_cast<uint32_t>(p.indices.size());
    const uint8_t mid = static_cast<uint8_t>(p.material);
    const bool has_ao = (p.vertex_ao.size() == nv);
    const bool has_jid = (p.vertex_joint_id.size() == nv);
    const bool has_jid_b = (p.vertex_joint_id_b.size() == nv && p.vertex_joint_w_a.size() == nv);
    const bool has_vmat = (p.vertex_material.size() == nv);
    const bool has_fib = (p.vertex_fiber_oct.size() == nv * 2u);
    const uint8_t fallback_j = enable_rig ? static_cast<uint8_t>(bs::anatomy::classify_bone_joint(p.name)) : 0u;
    for (uint32_t i = 0; i < nv; ++i) {
      qmat.push_back(has_vmat ? p.vertex_material[i] : mid);
      qao.push_back(has_ao ? p.vertex_ao[i] : 225u);
      const uint8_t jid_out = has_jid
                                  ? ((has_jid_b && p.vertex_joint_w_a[i] < 0.5f) ? p.vertex_joint_id_b[i] : p.vertex_joint_id[i])
                                  : fallback_j;
      qjid.push_back(jid_out);
      qfiber.push_back(has_fib ? p.vertex_fiber_oct[i * 2u + 0u] : int8_t{0});
      qfiber.push_back(has_fib ? p.vertex_fiber_oct[i * 2u + 1u] : int8_t{127});
    }
    for (uint32_t idx : p.indices) idxs.push_back(v_base + idx);

    // Expose every single permanent tooth individually (FDI 11-48, both enamel crown & dentin roots!)
    const bool is_dental_16 = (p.name == "UpperDentition16" || p.name == "LowerDentition16" ||
                               p.name == "UpperToothRoots16" || p.name == "LowerToothRoots16");
    if (is_dental_16 && nv % 16u == 0u && ni % 16u == 0u) {
      const bool is_upper = (p.name == "UpperDentition16" || p.name == "UpperToothRoots16");
      const uint32_t tv = nv / 16u;
      const uint32_t ti_cnt = ni / 16u;
      for (uint32_t t_idx = 0u; t_idx < 16u; ++t_idx) {
        // emit_arch order: side=-1 (Right, t_idx 0..7) then side=+1 (Left, t_idx 8..15), tooth 1..8
        const bool is_right = (t_idx < 8u);
        const uint32_t pos = (t_idx % 8u) + 1u;
        const uint32_t quad = is_upper ? (is_right ? 1u : 2u) : (is_right ? 4u : 3u);
        const std::string tname =
            "Tooth FDI " + std::to_string(quad * 10u + pos) + " (" +
            (is_upper ? "Upper " : "Lower ") + (is_right ? "R " : "L ") + kToothLabel[pos - 1u] + ")";
        rec.parts.push_back({tname, v_base + t_idx * tv, tv, i_base + t_idx * ti_cnt, ti_cnt});
      }
    } else if (ni > 0u) {
      rec.parts.push_back({p.name, v_base, nv, i_base, ni});
    }
    v_base += nv;
    i_base += ni;
  }

  push_bytes(qmat.data(), qmat.size());
  push_bytes(qao.data(), qao.size());
  push_bytes(qjid.data(), qjid.size());
  push_bytes(qfiber.data(), qfiber.size());
  while ((bin.size() & 3u) != 0u) bin.push_back(0u);
  push_bytes(idxs.data(), idxs.size() * sizeof(uint32_t));
  manifest.push_back(std::move(rec));
}

/// Eliminates any cross-midline bridging triangles in `Skin_Feet` and keeps left/right medial
/// foot margins cleanly separated by >= 3.0 mm from x=0 across all 3 morph targets (morph=1!).
void sanitize_bilateral_feet_triple(
    bs::anatomy::ProceduralSkeleton& sf,
    bs::anatomy::ProceduralSkeleton& sm,
    bs::anatomy::ProceduralSkeleton& sa) {
  auto find_feet = [](bs::anatomy::ProceduralSkeleton& s) -> bs::anatomy::ProceduralBoneMesh* {
    for (auto& p : s.parts) if (p.name == "Skin_Feet") return &p;
    return nullptr;
  };
  auto* pf = find_feet(sf); auto* pm = find_feet(sm); auto* pa = find_feet(sa);
  if (!pf || pf->positions.empty() || pf->indices.empty()) return;
  const size_t nv = pf->positions.size() / 3u;
  const bool synced = (pm && pa && pm->positions.size() == pf->positions.size() &&
                       pa->positions.size() == pf->positions.size() &&
                       pm->indices.size() == pf->indices.size() && pa->indices.size() == pf->indices.size());
  std::vector<uint32_t> clean_idx;
  clean_idx.reserve(pf->indices.size());
  for (size_t t = 0u; t + 2u < pf->indices.size(); t += 3u) {
    const uint32_t i0 = pf->indices[t], i1 = pf->indices[t + 1u], i2 = pf->indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const float xmn = std::min({pf->positions[i0 * 3u], pf->positions[i1 * 3u], pf->positions[i2 * 3u]});
    const float xmx = std::max({pf->positions[i0 * 3u], pf->positions[i1 * 3u], pf->positions[i2 * 3u]});
    if (xmn < -0.012f && xmx > 0.012f) continue;
    clean_idx.insert(clean_idx.end(), {i0, i1, i2});
  }
  if (clean_idx.size() != pf->indices.size()) {
    pf->indices = clean_idx;
    if (synced) { pm->indices = clean_idx; pa->indices = clean_idx; }
  }
  const auto is_left = compute_component_is_left(*pf);
  auto clamp_midline = [&](bs::anatomy::ProceduralBoneMesh* p) {
    if (!p || p->positions.size() != nv * 3u) return;
    constexpr float kMidMarginM = 0.0030f;
    bool moved = false;
    for (size_t i = 0u; i < nv; ++i) {
      float& vx = p->positions[i * 3u];
      if (is_left[i] && vx < kMidMarginM) { vx = kMidMarginM; moved = true; }
      else if (!is_left[i] && vx > -kMidMarginM) { vx = -kMidMarginM; moved = true; }
    }
    if (moved) recompute_normals_flat(p->positions, p->indices, p->normals);
  };
  clamp_midline(pf);
  if (synced) { clamp_midline(pm); clamp_midline(pa); }
}

/// Ensures occipital & crown `Hair_Scalp` geometry sits cleanly +2.2 mm outside `Skin_HeadFace`
/// (zero occipital scalp skin poke-through while preserving frontal hairline feathering & morph=1!).
void enforce_occipital_hair_clearance(bs::anatomy::ProceduralSkeleton& skel) {
  const bs::anatomy::ProceduralBoneMesh* head = nullptr;
  bs::anatomy::ProceduralBoneMesh* hair = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace" && !p.positions.empty()) head = &p;
    else if (p.name == "Hair_Scalp" && !p.positions.empty()) hair = &p;
  }
  if (!head || !hair) return;
  const size_t hnv = head->positions.size() / 3u, rnv = hair->positions.size() / 3u;
  if (hnv < 64u || rnv == 0u || head->normals.size() != hnv * 3u) return;

  float ymax = -1e9f;
  for (size_t i = 0u; i < hnv; ++i) ymax = std::max(ymax, head->positions[i * 3u + 1u]);
  double cx = 0.0, cy = 0.0, cz = 0.0;
  size_t cn = 0u;
  for (size_t i = 0u; i < hnv; ++i) {
    if (head->positions[i * 3u + 1u] >= ymax - 0.14f) {
      cx += head->positions[i * 3u]; cy += head->positions[i * 3u + 1u]; cz += head->positions[i * 3u + 2u]; ++cn;
    }
  }
  if (cn == 0u) return;
  const float hcx = static_cast<float>(cx / cn), hcy = static_cast<float>(cy / cn), hcz = static_cast<float>(cz / cn);
  constexpr float kCellInv = 50.0f;  // 20 mm cells
  std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
  grid.reserve(hnv / 4u + 64u);
  for (size_t i = 0u; i < hnv; ++i) {
    grid[pack_grid_key(static_cast<int32_t>(std::floor(head->positions[i * 3u] * kCellInv)),
                       static_cast<int32_t>(std::floor(head->positions[i * 3u + 1u] * kCellInv)),
                       static_cast<int32_t>(std::floor(head->positions[i * 3u + 2u] * kCellInv)))].push_back(static_cast<uint32_t>(i));
  }
  auto sstep = [](float e0, float e1, float x) noexcept {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
  };
  constexpr float kOccHairClrM = 0.0022f;  // +2.2 mm outside occipital/crown scalp skin
  for (size_t vi = 0u; vi < rnv; ++vi) {
    float &vx = hair->positions[vi * 3u], &vy = hair->positions[vi * 3u + 1u], &vz = hair->positions[vi * 3u + 2u];
    const float w_ear = 1.0f - sstep(0.058f, 0.072f, std::fabs(vx - hcx)) * (1.0f - sstep(hcy + 0.008f, hcy + 0.032f, vy));
    const float w_zone = std::clamp(std::max(sstep(0.020f, -0.012f, vz - hcz) * sstep(hcy - 0.048f, hcy - 0.012f, vy),
                                             sstep(hcy + 0.032f, hcy + 0.058f, vy)) * w_ear, 0.0f, 1.0f);
    if (w_zone < 0.02f) continue;
    const int32_t gx = static_cast<int32_t>(std::floor(vx * kCellInv));
    const int32_t gy = static_cast<int32_t>(std::floor(vy * kCellInv));
    const int32_t gz = static_cast<int32_t>(std::floor(vz * kCellInv));
    uint32_t best_k = 0u; float best_d2 = 0.024f * 0.024f; bool found = false;
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
      auto it = grid.find(pack_grid_key(gx + dx, gy + dy, gz + dz));
      if (it == grid.end()) continue;
      for (uint32_t ki : it->second) {
        const float ex = head->positions[ki * 3u] - vx, ey = head->positions[ki * 3u + 1u] - vy, ez = head->positions[ki * 3u + 2u] - vz;
        const float d2 = ex * ex + ey * ey + ez * ez;
        if (d2 < best_d2) { best_d2 = d2; best_k = ki; found = true; }
      }
    }
    if (!found) continue;
    const float nx = head->normals[best_k * 3u], ny = head->normals[best_k * 3u + 1u], nz = head->normals[best_k * 3u + 2u];
    const float proj = (vx - head->positions[best_k * 3u]) * nx + (vy - head->positions[best_k * 3u + 1u]) * ny +
                       (vz - head->positions[best_k * 3u + 2u]) * nz;
    const float target_clr = kOccHairClrM * w_zone;
    if (proj > -0.016f && proj < target_clr) {
      const float push = target_clr - proj;
      vx += nx * push; vy += ny * push; vz += nz * push;
    }
  }
}

void build_adj_and_boundary(const std::vector<uint32_t>& idx, size_t nv,
                            std::vector<std::vector<uint32_t>>& adj, std::vector<uint8_t>& bnd) {
  adj.assign(nv, {}); bnd.assign(nv, 0u);
  std::unordered_map<uint64_t, uint32_t> ec;
  ec.reserve(idx.size());
  for (size_t t = 0u; t + 2u < idx.size(); t += 3u) {
    const uint32_t a = idx[t], b = idx[t + 1u], c = idx[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    auto ae = [&](uint32_t u, uint32_t v) {
      adj[u].push_back(v); adj[v].push_back(u);
      ec[(static_cast<uint64_t>(std::min(u, v)) << 32u) | static_cast<uint64_t>(std::max(u, v))] += 1u;
    };
    ae(a, b); ae(b, c); ae(c, a);
  }
  for (const auto& kv : ec) if (kv.second == 1u) {
    bnd[static_cast<uint32_t>(kv.first >> 32u)] = 1u;
    bnd[static_cast<uint32_t>(kv.first & 0xFFFFFFFFu)] = 1u;
  }
}

/// Applies 3-pass volume-preserving Taubin fairing on containment-displaced limb/torso skin (pinning
/// cuff/seam boundaries so morph=1 & watertight welds stay exact) and protects periocular eyelids.
void polish_skin_and_protect_eyes(
    bs::anatomy::ProceduralSkeleton& skel, const std::vector<float>& raw_head,
    const std::vector<float>& raw_torso, const std::vector<float>& raw_limbs) {
  bs::anatomy::ProceduralBoneMesh *head = nullptr, *eyes = nullptr, *torso = nullptr, *limbs = nullptr, *sat_t = nullptr, *sat_l = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace") head = &p; else if (p.name == "Eyes_GullstrandGlobes") eyes = &p;
    else if (p.name == "Skin_IntegumentTorso") torso = &p; else if (p.name == "Skin_IntegumentLimbs") limbs = &p;
    else if (p.name == "Adipose_TorsoSubcutaneous") sat_t = &p; else if (p.name == "Adipose_LimbsGluteal") sat_l = &p;
  }
  if (head && eyes && head->positions.size() == raw_head.size() && !eyes->positions.empty()) {
    std::array<double, 3> sl{0, 0, 0}, sr{0, 0, 0};
    size_t cl = 0u, cr = 0u, env = eyes->positions.size() / 3u;
    const bool hm = (eyes->vertex_material.size() == env);
    for (size_t i = 0u; i < env; ++i) {
      const uint8_t m = hm ? eyes->vertex_material[i] : static_cast<uint8_t>(eyes->material);
      if (m != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::IrisBlue) &&
          m != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::ScleraCornea)) continue;
      auto& acc = (eyes->positions[i * 3u] >= 0.0f) ? sl : sr;
      auto& cnt = (eyes->positions[i * 3u] >= 0.0f) ? cl : cr;
      for (int k = 0; k < 3; ++k) acc[k] += eyes->positions[i * 3u + k];
      ++cnt;
    }
    if (cl > 0u && cr > 0u) {
      const std::array<float, 3> el{static_cast<float>(sl[0] / cl), static_cast<float>(sl[1] / cl), static_cast<float>(sl[2] / cl)};
      const std::array<float, 3> er{static_cast<float>(sr[0] / cr), static_cast<float>(sr[1] / cr), static_cast<float>(sr[2] / cr)};
      for (size_t i = 0u; i < head->positions.size() / 3u; ++i) {
        const float rx = raw_head[i * 3u], ry = raw_head[i * 3u + 1u], rz = raw_head[i * 3u + 2u];
        const auto& ec = (rx >= 0.0f) ? el : er;
        const float d = std::sqrt((rx - ec[0]) * (rx - ec[0]) + (ry - ec[1]) * (ry - ec[1]) + (rz - ec[2]) * (rz - ec[2]));
        if (d < 0.036f) {
          const float t = std::clamp((d - 0.024f) / 0.012f, 0.0f, 1.0f), w = t * t * (3.0f - 2.0f * t);
          for (int k = 0; k < 3; ++k) head->positions[i * 3u + k] = raw_head[i * 3u + k] + (head->positions[i * 3u + k] - raw_head[i * 3u + k]) * w;
        }
      }
      recompute_normals_flat(head->positions, head->indices, head->normals);
    }
  }
  auto taubin_fair = [](bs::anatomy::ProceduralBoneMesh* m, bs::anatomy::ProceduralBoneMesh* sat, const std::vector<float>& raw) {
    if (!m || m->positions.size() != raw.size() || m->indices.size() < 3u) return;
    const size_t nv = m->positions.size() / 3u;
    std::vector<std::vector<uint32_t>> adj; std::vector<uint8_t> bnd;
    build_adj_and_boundary(m->indices, nv, adj, bnd);
    std::vector<float> w(nv, 0.0f); bool any = false;
    for (size_t i = 0u; i < nv; ++i) {
      const float dx = m->positions[i * 3u] - raw[i * 3u], dy = m->positions[i * 3u + 1u] - raw[i * 3u + 1u], dz = m->positions[i * 3u + 2u] - raw[i * 3u + 2u];
      if (dx * dx + dy * dy + dz * dz > 9e-8f) { w[i] = 1.0f; any = true; }
    }
    if (!any) return;
    for (int r = 0; r < 3; ++r) {
      std::vector<float> nw = w;
      for (size_t i = 0u; i < nv; ++i) for (uint32_t nb : adj[i]) nw[i] = std::max(nw[i], w[nb] * 0.72f);
      w.swap(nw);
    }
    const std::vector<float> pre = m->positions;
    constexpr float kCoef[2] = {0.45f, -0.47f};
    for (int pass = 0; pass < 3; ++pass) for (float cf : kCoef) {
      std::vector<float> nxt = m->positions;
      for (size_t i = 0u; i < nv; ++i) {
        if (bnd[i] || w[i] < 0.02f || adj[i].empty()) continue;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        for (uint32_t nb : adj[i]) { sx += m->positions[nb * 3u]; sy += m->positions[nb * 3u + 1u]; sz += m->positions[nb * 3u + 2u]; }
        const float inv = 1.0f / static_cast<float>(adj[i].size()), s = cf * w[i];
        nxt[i * 3u] += (sx * inv - m->positions[i * 3u]) * s;
        nxt[i * 3u + 1u] += (sy * inv - m->positions[i * 3u + 1u]) * s;
        nxt[i * 3u + 2u] += (sz * inv - m->positions[i * 3u + 2u]) * s;
      }
      m->positions.swap(nxt);
    }
    if (sat && sat->positions.size() == m->positions.size()) {
      for (size_t i = 0u; i < m->positions.size(); ++i) sat->positions[i] += (m->positions[i] - pre[i]);
      recompute_normals_flat(sat->positions, sat->indices, sat->normals);
    }
    recompute_normals_flat(m->positions, m->indices, m->normals);
  };
  taubin_fair(torso, sat_t, raw_torso); taubin_fair(limbs, sat_l, raw_limbs);
}

/// Removes raytracer-only translucent EyeOcclusionShell (199) & CorneaRefractiveDome (200) triangles
/// identically across F/M/Age82 so ScleraCornea (42) + IrisBlue (43) stay crisp & morph=1 in WebGL2.
void strip_translucent_eye_shells_triple(
    bs::anatomy::ProceduralSkeleton& sf, bs::anatomy::ProceduralSkeleton& sm, bs::anatomy::ProceduralSkeleton& sa) {
  auto fe = [](bs::anatomy::ProceduralSkeleton& s) -> bs::anatomy::ProceduralBoneMesh* {
    for (auto& p : s.parts) if (p.name == "Eyes_GullstrandGlobes") return &p;
    return nullptr;
  };
  auto *ef = fe(sf), *em = fe(sm), *ea = fe(sa);
  if (!ef || ef->vertex_material.empty()) return;
  const uint8_t m_occ = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeOcclusionShell);
  const uint8_t m_cor = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::CorneaRefractiveDome);
  const size_t nv = ef->vertex_material.size();
  std::vector<uint32_t> keep; keep.reserve(ef->indices.size());
  for (size_t t = 0u; t + 2u < ef->indices.size(); t += 3u) {
    const uint32_t a = ef->indices[t], b = ef->indices[t + 1u], c = ef->indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    auto is_tr = [&](uint32_t v) { return ef->vertex_material[v] == m_occ || ef->vertex_material[v] == m_cor; };
    if (is_tr(a) || is_tr(b) || is_tr(c)) continue;
    keep.insert(keep.end(), {a, b, c});
  }
  if (keep.empty()) return;
  const bool synced = (em && ea && em->indices.size() == ef->indices.size() && ea->indices.size() == ef->indices.size());
  ef->indices = keep;
  if (synced) { em->indices = keep; ea->indices = keep; }
}

/// Builds Hannah's authentic sleek blonde `HannahHighPonytail` within the WebGL2 triangle budget
/// and transfers 1:1 morph-safe (`morph=1`) `Hair_Scalp`, `Hair_Eyebrows`, `Hair_Eyelashes` onto F/M/Age82.
void attach_morph_safe_ponytail_triple(
    bs::anatomy::ProceduralSkeleton& sf, bs::anatomy::ProceduralSkeleton& sm, bs::anatomy::ProceduralSkeleton& sa,
    const bs::BodyGenome& f_genome, const bs::HumanGenotype& gt_f) {
  auto fp = [](const bs::anatomy::ProceduralSkeleton& s, const char* nm) -> const bs::anatomy::ProceduralBoneMesh* {
    for (const auto& p : s.parts) if (p.name == nm) return &p;
    return nullptr;
  };
  const auto *hf = fp(sf, "Skin_HeadFace"), *hm = fp(sm, "Skin_HeadFace"), *ha = fp(sa, "Skin_HeadFace");
  if (!hf || !hm || !ha || hf->positions.size() != hm->positions.size() || hf->positions.size() != ha->positions.size()) return;
  bs::anatomy::ProceduralSkeleton hskel{}; hskel.morphometry = sf.morphometry; hskel.landmarks = sf.landmarks;
  for (const auto& p : sf.parts)
    if (p.name == "Skin_HeadFace" || p.name == "Eyes_GullstrandGlobes" || p.name == "Head" || p.name == "Skin_IntegumentTorso")
      hskel.parts.push_back(p);
  bs::anatomy::HairBuildOptions hopt{};
  hopt.style = bs::anatomy::HairStylePreset::HannahHighPonytail; hopt.preserve_morph_topology = false;
  hopt.density_scale = 0.35f; hopt.include_beard = false; hopt.include_vellus_peach_fuzz = false; hopt.include_body_pubic_hair = false;
  (void)bs::anatomy::attach_hair_to_skeleton(hskel, f_genome, gt_f, hopt);

  const size_t hnv = hf->positions.size() / 3u;
  auto hctr = [&](const bs::anatomy::ProceduralBoneMesh* h) {
    double c[3] = {0, 0, 0};
    for (size_t i = 0u; i < hnv; ++i) for (int k = 0; k < 3; ++k) c[k] += h->positions[i * 3u + k];
    const double inv = (hnv > 0u) ? (1.0 / static_cast<double>(hnv)) : 0.0;
    return std::array<float, 3>{static_cast<float>(c[0] * inv), static_cast<float>(c[1] * inv), static_cast<float>(c[2] * inv)};
  };
  const auto hcf = hctr(hf), hcm = hctr(hm), hca = hctr(ha);
  constexpr float kCellInv = 50.0f;
  std::unordered_map<uint64_t, std::vector<uint32_t>> hgrid; hgrid.reserve(hnv / 4u + 64u);
  for (size_t i = 0u; i < hnv; ++i)
    hgrid[pack_grid_key(static_cast<int32_t>(std::floor(hf->positions[i * 3u] * kCellInv)),
                        static_cast<int32_t>(std::floor(hf->positions[i * 3u + 1u] * kCellInv)),
                        static_cast<int32_t>(std::floor(hf->positions[i * 3u + 2u] * kCellInv)))].push_back(static_cast<uint32_t>(i));

  for (auto& hp : hskel.parts) {
    if (hp.name.rfind("Hair_", 0) != 0 || hp.positions.empty() || hp.indices.empty()) continue;
    hp.hair_curves.clear();
    // Subsample Hair_Scalp strand tubes cleanly to ~160-185K tris: 100% cap + 100% elastic tie + 1/3 ponytail + 1/8 crown
    if (hp.name == "Hair_Scalp" && hp.indices.size() / 3u > 160000u) {
      const size_t nv = hp.positions.size() / 3u, nt = hp.indices.size() / 3u;
      const size_t cap_t = std::min<size_t>(hp.hair_base_cap_tri_count, nt);
      const uint8_t m_tie = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GearLeather);
      const bool hm_p = (hp.vertex_material.size() == nv);
      std::vector<uint8_t> kt(nt, 0u);
      for (size_t t = 0u; t < cap_t; ++t) kt[t] = 1u;
      size_t t0 = cap_t, tail_cnt = 0u, crown_cnt = 0u;
      while (t0 < nt) {
        uint32_t max_v = std::max({hp.indices[t0 * 3u], hp.indices[t0 * 3u + 1u], hp.indices[t0 * 3u + 2u]});
        size_t t1 = t0 + 1u;
        while (t1 < nt && std::min({hp.indices[t1 * 3u], hp.indices[t1 * 3u + 1u], hp.indices[t1 * 3u + 2u]}) <= max_v) {
          max_v = std::max({max_v, hp.indices[t1 * 3u], hp.indices[t1 * 3u + 1u], hp.indices[t1 * 3u + 2u]}); ++t1;
        }
        bool is_tie = false; float mn_z = 1e9f, mn_y = 1e9f, mx_y = -1e9f;
        for (size_t t = t0; t < t1; ++t) {
          const uint32_t v0 = hp.indices[t * 3u];
          if (v0 >= nv) continue;
          if (hm_p && hp.vertex_material[v0] == m_tie) is_tie = true;
          mn_z = std::min(mn_z, hp.positions[v0 * 3u + 2u]);
          mn_y = std::min(mn_y, hp.positions[v0 * 3u + 1u]); mx_y = std::max(mx_y, hp.positions[v0 * 3u + 1u]);
        }
        const bool is_tail = (mn_z < hcf[2] - 0.082f || (mx_y - mn_y) > 0.135f);
        if (is_tie || (is_tail ? ((tail_cnt++ % 3u) == 0u) : ((crown_cnt++ % 8u) == 0u)))
          for (size_t t = t0; t < t1; ++t) kt[t] = 1u;
        t0 = t1;
      }
      std::vector<int32_t> vmap(nv, -1);
      bs::anatomy::ProceduralBoneMesh comp{};
      comp.fma_id = hp.fma_id; comp.name = hp.name; comp.material = hp.material;
      comp.hounsfield_units = hp.hounsfield_units; comp.hair_base_cap_tri_count = hp.hair_base_cap_tri_count;
      const bool has_ao = (hp.vertex_ao.size() == nv), has_j = (hp.vertex_joint_id.size() == nv),
                 has_jb = (hp.vertex_joint_id_b.size() == nv && hp.vertex_joint_w_a.size() == nv),
                 has_fib = (hp.vertex_fiber_oct.size() == nv * 2u), has_n = (hp.normals.size() == nv * 3u);
      auto rv = [&](uint32_t v) -> uint32_t {
        if (vmap[v] >= 0) return static_cast<uint32_t>(vmap[v]);
        const uint32_t ni = static_cast<uint32_t>(comp.positions.size() / 3u); vmap[v] = static_cast<int32_t>(ni);
        for (int k = 0; k < 3; ++k) comp.positions.push_back(hp.positions[v * 3u + k]);
        if (has_n) for (int k = 0; k < 3; ++k) comp.normals.push_back(hp.normals[v * 3u + k]);
        if (has_ao) comp.vertex_ao.push_back(hp.vertex_ao[v]);
        if (has_j) comp.vertex_joint_id.push_back(hp.vertex_joint_id[v]);
        if (has_jb) { comp.vertex_joint_id_b.push_back(hp.vertex_joint_id_b[v]); comp.vertex_joint_w_a.push_back(hp.vertex_joint_w_a[v]); }
        if (hm_p) comp.vertex_material.push_back(hp.vertex_material[v]);
        if (has_fib) { comp.vertex_fiber_oct.push_back(hp.vertex_fiber_oct[v * 2u]); comp.vertex_fiber_oct.push_back(hp.vertex_fiber_oct[v * 2u + 1u]); }
        return ni;
      };
      for (size_t t = 0u; t < nt; ++t) if (kt[t]) {
        comp.indices.push_back(rv(hp.indices[t * 3u])); comp.indices.push_back(rv(hp.indices[t * 3u + 1u])); comp.indices.push_back(rv(hp.indices[t * 3u + 2u]));
      }
      hp = std::move(comp);
    }
    const size_t nv = hp.positions.size() / 3u;
    const uint8_t m_hs = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairStrand);
    if (hp.vertex_ao.size() == nv) {
      for (size_t i = 0u; i < nv; ++i) {
        const uint8_t vm = (hp.vertex_material.size() == nv) ? hp.vertex_material[i] : static_cast<uint8_t>(hp.material);
        if (hp.name == "Hair_Scalp" && vm == m_hs) {
          hp.vertex_ao[i] = static_cast<uint8_t>(std::lround(162.0f + std::clamp((static_cast<float>(hp.vertex_ao[i]) - 85.0f) / 135.0f, 0.0f, 1.0f) * 86.0f));
        } else if (hp.name == "Hair_Eyebrows" && vm == m_hs) {
          hp.vertex_ao[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(hp.vertex_ao[i]) + 44, 85, 152));
        }
      }
    }
    bs::anatomy::ProceduralBoneMesh hm_copy = hp, ha_copy = hp;
    for (size_t vi = 0u; vi < nv; ++vi) {
      const float vx = hp.positions[vi * 3u], vy = hp.positions[vi * 3u + 1u], vz = hp.positions[vi * 3u + 2u];
      const int32_t gx = static_cast<int32_t>(std::floor(vx * kCellInv)), gy = static_cast<int32_t>(std::floor(vy * kCellInv)), gz = static_cast<int32_t>(std::floor(vz * kCellInv));
      uint32_t best_k = 0u; float best_d2 = 0.0016f; bool found = false;
      for (int dx = -2; dx <= 2; ++dx) for (int dy = -2; dy <= 2; ++dy) for (int dz = -2; dz <= 2; ++dz) {
        auto it = hgrid.find(pack_grid_key(gx + dx, gy + dy, gz + dz));
        if (it == hgrid.end()) continue;
        for (uint32_t ki : it->second) {
          const float ex = hf->positions[ki * 3u] - vx, ey = hf->positions[ki * 3u + 1u] - vy, ez = hf->positions[ki * 3u + 2u] - vz, d2 = ex * ex + ey * ey + ez * ez;
          if (d2 < best_d2) { best_d2 = d2; best_k = ki; found = true; }
        }
      }
      const float blend = found ? (1.0f - std::clamp((std::sqrt(best_d2) - 0.015f) / 0.025f, 0.0f, 1.0f)) : 0.0f;
      for (int k = 0; k < 3; ++k) {
        const float dm_r = hcm[k] - hcf[k], da_r = hca[k] - hcf[k];
        const float dm_l = found ? (hm->positions[best_k * 3u + k] - hf->positions[best_k * 3u + k]) : dm_r;
        const float da_l = found ? (ha->positions[best_k * 3u + k] - hf->positions[best_k * 3u + k]) : da_r;
        hm_copy.positions[vi * 3u + k] = hp.positions[vi * 3u + k] + dm_r + (dm_l - dm_r) * blend;
        ha_copy.positions[vi * 3u + k] = hp.positions[vi * 3u + k] + da_r + (da_l - da_r) * blend;
      }
    }
    recompute_normals_flat(hm_copy.positions, hm_copy.indices, hm_copy.normals);
    recompute_normals_flat(ha_copy.positions, ha_copy.indices, ha_copy.normals);
    sf.parts.push_back(std::move(hp)); sm.parts.push_back(std::move(hm_copy)); sa.parts.push_back(std::move(ha_copy));
  }
}

/// Attaches a morph-invariant (1:1 vertex/index) `Clothing_BaseLayer` (`HannahWhiteSwimsuit`) across
/// Hannah 22y (`sf`), Male 28y (`sm`), and Aged 82y (`sa`) without erasing `sf`'s underlying anatomy.
void attach_morph_safe_swimsuit_triple(
    bs::anatomy::ProceduralSkeleton& sf, bs::anatomy::ProceduralSkeleton& sm, bs::anatomy::ProceduralSkeleton& sa,
    const bs::BodyGenome& f_hannah_genome, const bs::HumanGenotype& gt_f, const bs::anatomy::FaceHeadBuildResult& frep_f) {
  bs::anatomy::ProceduralSkeleton cloth_skel{}; cloth_skel.morphometry = sf.morphometry; cloth_skel.landmarks = sf.landmarks;
  for (const auto& p : sf.parts) if (p.name.rfind("Skin_", 0) == 0) cloth_skel.parts.push_back(p);
  if (cloth_skel.parts.empty()) return;
  bs::anatomy::ClothingBuildOptions copt{};
  copt.outfit = bs::anatomy::CharacterOutfitPreset::HannahWhiteSwimsuit;
  copt.include_base_layer = true; copt.include_outer_layer = false; copt.include_lower_layer = false;
  copt.include_footwear = false; copt.include_props = false;
  copt.has_live_face_landmarks = frep_f.used_face_atlas; copt.live_face_landmarks = frep_f.live_landmarks;
  copt.enable_cloth_xpbd = true; copt.subdivide_cloth_4x = false; copt.cloth_xpbd_substeps = 16;
  (void)bs::anatomy::attach_clothing_and_props_to_skeleton(cloth_skel, f_hannah_genome, gt_f, copt);
  const bs::anatomy::ProceduralBoneMesh* raw_suit = nullptr;
  for (const auto& p : cloth_skel.parts) if (p.name == "Clothing_BaseLayer" && !p.positions.empty() && !p.indices.empty()) { raw_suit = &p; break; }
  if (!raw_suit) return;
  auto fp = [](const bs::anatomy::ProceduralSkeleton& s, const char* nm) -> const bs::anatomy::ProceduralBoneMesh* {
    for (const auto& p : s.parts) if (p.name == nm) return &p;
    return nullptr;
  };
  static constexpr const char* kSkinParts[2] = {"Skin_IntegumentTorso", "Skin_IntegumentLimbs"};
  std::vector<std::array<float, 3>> sk_ref, sk_f, sk_m, sk_a, sn_f, sn_m, sn_a;
  for (const char* sname : kSkinParts) {
    const auto *pr = fp(cloth_skel, sname), *pf = fp(sf, sname), *pm = fp(sm, sname), *pa = fp(sa, sname);
    if (!pr || !pf || !pm || !pa) continue;
    const size_t nv = pr->positions.size() / 3u;
    if (nv == 0u || pf->positions.size() != nv * 3u || pm->positions.size() != nv * 3u || pa->positions.size() != nv * 3u) continue;
    const bool hnf = (pf->normals.size() == nv * 3u), hnm = (pm->normals.size() == nv * 3u), hna = (pa->normals.size() == nv * 3u);
    for (size_t i = 0u; i < nv; ++i) {
      sk_ref.push_back({pr->positions[i * 3u], pr->positions[i * 3u + 1u], pr->positions[i * 3u + 2u]});
      sk_f.push_back({pf->positions[i * 3u], pf->positions[i * 3u + 1u], pf->positions[i * 3u + 2u]});
      sk_m.push_back({pm->positions[i * 3u], pm->positions[i * 3u + 1u], pm->positions[i * 3u + 2u]});
      sk_a.push_back({pa->positions[i * 3u], pa->positions[i * 3u + 1u], pa->positions[i * 3u + 2u]});
      sn_f.push_back(hnf ? std::array<float, 3>{pf->normals[i * 3u], pf->normals[i * 3u + 1u], pf->normals[i * 3u + 2u]} : std::array<float, 3>{0, 0, 1});
      sn_m.push_back(hnm ? std::array<float, 3>{pm->normals[i * 3u], pm->normals[i * 3u + 1u], pm->normals[i * 3u + 2u]} : std::array<float, 3>{0, 0, 1});
      sn_a.push_back(hna ? std::array<float, 3>{pa->normals[i * 3u], pa->normals[i * 3u + 1u], pa->normals[i * 3u + 2u]} : std::array<float, 3>{0, 0, 1});
    }
  }
  if (sk_ref.empty()) return;
  constexpr float kCellInv = 40.0f;
  std::unordered_map<uint64_t, std::vector<uint32_t>> grid; grid.reserve(sk_ref.size() / 4u + 64u);
  for (size_t i = 0u; i < sk_ref.size(); ++i)
    grid[pack_grid_key(static_cast<int32_t>(std::floor(sk_ref[i][0] * kCellInv)),
                       static_cast<int32_t>(std::floor(sk_ref[i][1] * kCellInv)),
                       static_cast<int32_t>(std::floor(sk_ref[i][2] * kCellInv)))].push_back(static_cast<uint32_t>(i));
  bs::anatomy::ProceduralBoneMesh cloth_f = *raw_suit, cloth_m = *raw_suit, cloth_a = *raw_suit;
  const size_t cnv = raw_suit->positions.size() / 3u;
  auto enforce_min_clr = [](float& px, float& py, float& pz, const std::array<float, 3>& sp, const std::array<float, 3>& sn) noexcept {
    const float proj = (px - sp[0]) * sn[0] + (py - sp[1]) * sn[1] + (pz - sp[2]) * sn[2];
    if (proj < 0.0022f) { const float p = 0.0022f - proj; px += sn[0] * p; py += sn[1] * p; pz += sn[2] * p; }
  };
  std::vector<uint32_t> nearest_sk(cnv, UINT32_MAX);
  for (size_t vi = 0u; vi < cnv; ++vi) {
    const float vx = raw_suit->positions[vi * 3u], vy = raw_suit->positions[vi * 3u + 1u], vz = raw_suit->positions[vi * 3u + 2u];
    const int32_t cx = static_cast<int32_t>(std::floor(vx * kCellInv)), cy = static_cast<int32_t>(std::floor(vy * kCellInv)), cz = static_cast<int32_t>(std::floor(vz * kCellInv));
    std::array<uint32_t, 3> bk{0u, 0u, 0u}; std::array<float, 3> bd{1e30f, 1e30f, 1e30f}; int found = 0;
    for (int rad = 1; rad <= 3 && found < 3; ++rad)
      for (int dx = -rad; dx <= rad; ++dx) for (int dy = -rad; dy <= rad; ++dy) for (int dz = -rad; dz <= rad; ++dz) {
        if (rad > 1 && std::abs(dx) < rad && std::abs(dy) < rad && std::abs(dz) < rad) continue;
        auto it = grid.find(pack_grid_key(cx + dx, cy + dy, cz + dz));
        if (it == grid.end()) continue;
        for (uint32_t ki : it->second) {
          const float ex = sk_ref[ki][0] - vx, ey = sk_ref[ki][1] - vy, ez = sk_ref[ki][2] - vz, d2 = ex * ex + ey * ey + ez * ez;
          if (d2 < bd[2]) {
            bd[2] = d2; bk[2] = ki; if (found < 3) ++found;
            if (bd[2] < bd[1]) { std::swap(bd[2], bd[1]); std::swap(bk[2], bk[1]); }
            if (bd[1] < bd[0]) { std::swap(bd[1], bd[0]); std::swap(bk[1], bk[0]); }
          }
        }
      }
    if (found == 0) continue;
    float wsum = 0.0f, w[3] = {0, 0, 0};
    for (int j = 0; j < found; ++j) { w[j] = 1.0f / (std::sqrt(bd[j]) + 1e-4f); wsum += w[j]; }
    const float inv_w = (wsum > 1e-9f) ? (1.0f / wsum) : 0.0f;
    float pf[3] = {vx, vy, vz}, pm[3] = {vx, vy, vz}, pa[3] = {vx, vy, vz};
    for (int j = 0; j < found; ++j) {
      const float wj = w[j] * inv_w; const uint32_t kj = bk[j];
      for (int k = 0; k < 3; ++k) {
        pf[k] += wj * (sk_f[kj][k] - sk_ref[kj][k]); pm[k] += wj * (sk_m[kj][k] - sk_ref[kj][k]); pa[k] += wj * (sk_a[kj][k] - sk_ref[kj][k]);
      }
    }
    if (bd[0] < 0.022f * 0.022f) {
      nearest_sk[vi] = bk[0];
      enforce_min_clr(pf[0], pf[1], pf[2], sk_f[bk[0]], sn_f[bk[0]]);
      enforce_min_clr(pm[0], pm[1], pm[2], sk_m[bk[0]], sn_m[bk[0]]);
      enforce_min_clr(pa[0], pa[1], pa[2], sk_a[bk[0]], sn_a[bk[0]]);
    }
    for (int k = 0; k < 3; ++k) {
      cloth_f.positions[vi * 3u + k] = pf[k]; cloth_m.positions[vi * 3u + k] = pm[k]; cloth_a.positions[vi * 3u + k] = pa[k];
    }
  }
  std::vector<std::vector<uint32_t>> cloth_adj; std::vector<uint8_t> is_hem;
  build_adj_and_boundary(raw_suit->indices, cnv, cloth_adj, is_hem);
  auto smooth_and_clamp = [&](bs::anatomy::ProceduralBoneMesh& cm, const std::vector<std::array<float, 3>>& sk_p, const std::vector<std::array<float, 3>>& sk_n) {
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<float> nxt = cm.positions;
      for (size_t vi = 0u; vi < cnv; ++vi) {
        if (is_hem[vi] || cloth_adj[vi].empty()) continue;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        for (uint32_t nb : cloth_adj[vi]) { sx += cm.positions[nb * 3u]; sy += cm.positions[nb * 3u + 1u]; sz += cm.positions[nb * 3u + 2u]; }
        const float inv_n = 1.0f / static_cast<float>(cloth_adj[vi].size());
        float px = cm.positions[vi * 3u] + (sx * inv_n - cm.positions[vi * 3u]) * 0.14f;
        float py = cm.positions[vi * 3u + 1u] + (sy * inv_n - cm.positions[vi * 3u + 1u]) * 0.14f;
        float pz = cm.positions[vi * 3u + 2u] + (sz * inv_n - cm.positions[vi * 3u + 2u]) * 0.14f;
        if (nearest_sk[vi] != UINT32_MAX) enforce_min_clr(px, py, pz, sk_p[nearest_sk[vi]], sk_n[nearest_sk[vi]]);
        nxt[vi * 3u] = px; nxt[vi * 3u + 1u] = py; nxt[vi * 3u + 2u] = pz;
      }
      cm.positions.swap(nxt);
    }
  };
  smooth_and_clamp(cloth_f, sk_f, sn_f); smooth_and_clamp(cloth_m, sk_m, sn_m); smooth_and_clamp(cloth_a, sk_a, sn_a);
  recompute_normals_flat(cloth_f.positions, cloth_f.indices, cloth_f.normals);
  recompute_normals_flat(cloth_m.positions, cloth_m.indices, cloth_m.normals);
  recompute_normals_flat(cloth_a.positions, cloth_a.indices, cloth_a.normals);
  sf.parts.push_back(std::move(cloth_f)); sm.parts.push_back(std::move(cloth_m)); sa.parts.push_back(std::move(cloth_a));
}

}  // namespace

int main(int argc, char** argv) {
  fs_std::path out_dir = "tools/osteology_viewer/data";
  fs_std::path ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  fs_std::path quasiray_dir;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--ssm") == 0 && i + 1 < argc) {
      ssm_path = argv[++i];
    } else if (std::strcmp(argv[i], "--export-quasiray") == 0 && i + 1 < argc) {
      quasiray_dir = argv[++i];
    } else if (argv[i][0] != '-') {
      out_dir = argv[i];
    }
  }
  fs_std::create_directories(out_dir);

  bs::anatomy::OsteologySsmModel ssm;
  bool use_ct_ssm = false;
  if (fs_std::exists(ssm_path)) {
    std::string err;
    if (ssm.load(ssm_path.string(), &err)) {
      use_ct_ssm = true;
      std::printf("[atlas_export] Loaded 102-adult clinical CT SSM (%zu bones, %u PCA modes) from %s\n",
                  ssm.bones().size(), ssm.num_pca_modes(), ssm_path.c_str());
    } else {
      std::fprintf(stderr, "[atlas_export] Warning: failed to load CT SSM (%s), falling back to SDF.\n", err.c_str());
    }
  }

  bs::BodyGenome f28{};
  f28.age_years = 28.0; f28.height_m = 1.65; f28.sex = bs::BiologicalSex::Female;
  bs::BodyGenome m28{};
  m28.age_years = 28.0; m28.height_m = 1.78; m28.sex = bs::BiologicalSex::Male;
  bs::BodyGenome f82 = f28;
  f82.age_years = 82.0;

  // Athletic slim Hannah Moeller (22y F, 1.69 m, 19.5% body fat) for full-body Studio/Apartment export
  bs::HumanGenotype gt_hannah = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  gt_hannah.age_years = 22.0;
  gt_hannah.height_m = 1.69;
  bs::BodyGenome f_hannah{};
  bs::apply_genotype_to_body_genome(f_hannah, gt_hannah);
  f_hannah.age_years = 22.0;
  f_hannah.height_m = 1.69;
  f_hannah.metabolic.body_fat_fraction = 0.195;
  f_hannah.metabolic.skeletal_muscle_mass_index = 7.30;
  bs::BodyGenome f82_hannah = f_hannah;
  f82_hannah.age_years = 82.0;
  f82_hannah.metabolic.skeletal_muscle_mass_index = 6.20;

  const auto df = bs::anatomy::derive_dimorphism_profile(f28);
  const auto dm = bs::anatomy::derive_dimorphism_profile(m28);
  const auto d82 = bs::anatomy::derive_dimorphism_profile(f82);
  const auto df_hannah = bs::anatomy::derive_dimorphism_profile(f_hannah);
  const auto d82_hannah = bs::anatomy::derive_dimorphism_profile(f82_hannah);

  std::vector<uint8_t> bin_full;
  bin_full.reserve(40u * 1024u * 1024u);
  std::vector<uint8_t> bin_regions;
  bin_regions.reserve(80u * 1024u * 1024u);
  std::vector<PackedMorphRecord> manifest;
  std::vector<bs::anatomy::ResolvedEnthesisSite> ent_f, ent_m, ent_a;
  std::unordered_map<std::string, std::array<float, 3>> bone_ctr_f, bone_ctr_m, bone_ctr_a;
  bs::anatomy::ContainmentClearanceResult cont_f{}, cont_m{}, cont_a{};

  auto escape_json = [](const std::string& s) -> std::string {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
      if (c == '\\') out += "\\\\";
      else if (c == '"') out += "\\\"";
      else if (c == '\n') out += "\\n";
      else out.push_back(c);
    }
    return out;
  };
  auto record_bone_centers = [](const bs::anatomy::ProceduralSkeleton& sk,
                                std::unordered_map<std::string, std::array<float, 3>>& out_map) {
    for (const auto& p : sk.parts) {
      if (p.positions.empty() || out_map.count(p.name)) continue;
      float mn[3] = {1e9f, 1e9f, 1e9f}, mx[3] = {-1e9f, -1e9f, -1e9f};
      for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
        for (int k = 0; k < 3; ++k) {
          mn[k] = std::min(mn[k], p.positions[i + k]);
          mx[k] = std::max(mx[k], p.positions[i + k]);
        }
      }
      out_map.emplace(p.name, std::array<float, 3>{
          0.5f * (mn[0] + mx[0]), 0.5f * (mn[1] + mx[1]), 0.5f * (mn[2] + mx[2])});
    }
  };

  // Evaluate Female 28y CT Head & Femur_R once as consistent cut-mask references so separated
  // skull bones and proximal femur trabecular cutaways retain 100% identical topology for 60 FPS morphing!
  bs::anatomy::ProceduralBoneMesh ref_head_f, ref_femur_f;
  const bool has_ref_head = use_ct_ssm && (ssm.find_bone("Head") >= 0);
  const bool has_ref_femur = use_ct_ssm && (ssm.find_bone("Femur_R") >= 0);
  if (has_ref_head) {
    ref_head_f = ssm.evaluate_bone(ssm.find_bone("Head"), f28, df, 0u, false);
  }
  if (has_ref_femur) {
    ref_femur_f = ssm.evaluate_bone(ssm.find_bone("Femur_R"), f28, df, 0u, false);
  }

  for (const auto& t : kTargets) {
    bs::anatomy::ProceduralSkeleton sf, sm, sa;
    std::string src_tag = "Procedural_SDF";
    if (use_ct_ssm) {
      src_tag = (t.target == bs::anatomy::BoneIsolationTarget::AuditoryOssiclesRight ||
                 t.target == bs::anatomy::BoneIsolationTarget::TemporalPetrousMicroRight)
                    ? "OpenEar_125um_MicroCT"
                    : ((t.target == bs::anatomy::BoneIsolationTarget::MolarCariesSpecimen)
                           ? "Dental_Histology_ICDAS"
                           : "OpenSkeleton_CT_SSM_102Adults");
      const bs::anatomy::ProceduralBoneMesh* cref =
          (t.target == bs::anatomy::BoneIsolationTarget::FemurProximalTrabecular)
              ? (has_ref_femur ? &ref_femur_f : nullptr)
              : (has_ref_head ? &ref_head_f : nullptr);
      const bool is_full = (t.target == bs::anatomy::BoneIsolationTarget::FullSkeleton206);
      sf = ssm.evaluate_region(t.target, is_full ? f_hannah : f28, is_full ? df_hannah : df, true, 0.0f, cref);
      sm = ssm.evaluate_region(t.target, m28, dm, true, 0.0f, cref);
      sa = ssm.evaluate_region(t.target, is_full ? f82_hannah : f82, is_full ? d82_hannah : d82, true, 0.0f, cref);
      if (is_full) {
        ent_f = bs::anatomy::resolve_skeleton_entheses(sf, f_hannah);
        ent_m = bs::anatomy::resolve_skeleton_entheses(sm, m28);
        ent_a = bs::anatomy::resolve_skeleton_entheses(sa, f82_hannah);
        record_bone_centers(sf, bone_ctr_f);
        record_bone_centers(sm, bone_ctr_m);
        record_bone_centers(sa, bone_ctr_a);
        decimate_triple_synchronized(sf, sm, sa, 0.0048f);
        bs::BodyGenome f_full_mus = f_hannah, m28_mus = m28, f82_mus = f82_hannah;
        m28_mus.metabolic.skeletal_muscle_mass_index = 9.4;
        auto for_triple = [&](auto&& fn) { fn(sf, f_full_mus); fn(sm, m28_mus); fn(sa, f82_mus); };
        bs::anatomy::LigamentBuildOptions lig_opts{}; lig_opts.regions = bs::anatomy::LigamentRegionMask::All;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_ligaments_to_skeleton(sk, gm, lig_opts); });
        bs::anatomy::MuscleBuildOptions mus_opts{}; mus_opts.regions = bs::anatomy::MuscleRegionMask::All;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_muscles_to_skeleton(sk, gm, mus_opts); });
        bs::anatomy::CardiacOrganOptions org_opts{}; org_opts.cardiac_phase_01 = 0.85f; org_opts.pericardium = bs::anatomy::PericardiumMode::Windowed;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sk, gm, org_opts); });
        bs::anatomy::RespiratoryOrganOptions resp_opts{}; resp_opts.respiration_phase_01 = 0.18f;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sk, gm, resp_opts); });
        bs::anatomy::HepatobiliaryOrganOptions hep_opts{}; hep_opts.respiration_phase_01 = 0.18f;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk, gm, hep_opts); });
        bs::anatomy::GastrointestinalOrganOptions gi_opts{}; gi_opts.include_mesentery = false;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_gastrointestinal_organs_to_skeleton(sk, gm, gi_opts); });
        bs::anatomy::RenalOrganOptions renal_opts{}; renal_opts.respiration_phase_01 = 0.18f; renal_opts.bladder_fill_01 = 0.35f;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_renal_organs_to_skeleton(sk, gm, renal_opts); });
        bs::anatomy::CnsOrganOptions cns_opts{}; cns_opts.include_spinal_cord = true; cns_opts.include_tentorium_dura = false;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_cns_organs_to_skeleton(sk, gm, cns_opts); });
        bs::anatomy::EndocrineReproductiveOptions endo_opts{}; endo_opts.preserve_morph_topology = true;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_endocrine_reproductive_organs_to_skeleton(sk, gm, endo_opts); });
        bs::anatomy::LymphaticOrganOptions lymph_opts{};
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_lymphatic_organs_to_skeleton(sk, gm, lymph_opts); });
        bs::anatomy::VascularBuildOptions vasc_opts{}; vasc_opts.include_core_aorta_cava_trunks = false;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_systemic_vascular_to_skeleton(sk, gm, vasc_opts); });
        bs::anatomy::NervousBuildOptions nerv_opts{};
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_nervous_system_to_skeleton(sk, gm, nerv_opts); });
        bs::anatomy::LymphaticSystemOptions lymph5c_opts{};
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_lymphatic_system_to_skeleton(sk, gm, lymph5c_opts); });
        // Phase 6A/6B: Athletic Slim Hannah 22y (19.5% BF, 1.69m) clean-slate adipose + skin integument
        bs::anatomy::AdiposeFasciaOptions af_opts_f{}, af_opts{};
        af_opts_f.physio_in.body_fat_override = 0.195f;
        (void)bs::anatomy::attach_adipose_fascia_to_skeleton(sf, f_full_mus, af_opts_f);
        (void)bs::anatomy::attach_adipose_fascia_to_skeleton(sm, m28_mus, af_opts);
        (void)bs::anatomy::attach_adipose_fascia_to_skeleton(sa, f82_mus, af_opts);
        bs::HumanGenotype gt_f = gt_hannah;
        bs::HumanGenotype gt_m = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
        gt_m.sex = bs::BiologicalSex::Male; gt_m.age_years = 28.0;
        bs::HumanGenotype gt_a = gt_f; gt_a.age_years = 82.0;
        bs::anatomy::SkinBuildOptions skin_opts{}; skin_opts.ensure_underlying_sat = false;
        (void)bs::anatomy::attach_skin_to_skeleton(sf, f_full_mus, gt_f, skin_opts);
        (void)bs::anatomy::attach_skin_to_skeleton(sm, m28_mus, gt_m, skin_opts);
        (void)bs::anatomy::attach_skin_to_skeleton(sa, f82_mus, gt_a, skin_opts);
        bs::anatomy::FaceHeadBuildOptions face_opts_f{};
        face_opts_f.use_preset_identity = true; face_opts_f.suppress_legacy_face_pads_and_eyes = false;
        face_opts_f.enforce_bone_clearance = false;
        face_opts_f.auricle.include_elastic_cartilage = true; face_opts_f.auricle.include_tragi_and_meatus = false;
        face_opts_f.nasal.include_hyaline_cartilages = true; face_opts_f.nasal.include_mucosa_turbinates = true;
        face_opts_f.nasal.include_paranasal_sinuses = true; face_opts_f.nasal.include_vibrissae = false;
        bs::anatomy::FaceHeadBuildOptions face_opts_m = face_opts_f; face_opts_m.use_preset_identity = false;
        const auto frep_f = bs::anatomy::attach_face_head_to_skeleton(sf, f_full_mus, gt_f, face_opts_f);
        const auto frep_m = bs::anatomy::attach_face_head_to_skeleton(sm, m28_mus, gt_m, face_opts_m);
        const auto frep_a = bs::anatomy::attach_face_head_to_skeleton(sa, f82_mus, gt_a, face_opts_f);
        bs::anatomy::LacrimalBuildOptions lac_f{}, lac_m{}, lac_a{};
        lac_f.include_anatomy_glands = lac_m.include_anatomy_glands = lac_a.include_anatomy_glands = true;
        lac_f.include_dynamic_tears = lac_m.include_dynamic_tears = lac_a.include_dynamic_tears = false;
        lac_f.has_live_face_landmarks = frep_f.used_face_atlas; lac_f.live_face_landmarks = frep_f.live_landmarks;
        lac_m.has_live_face_landmarks = frep_m.used_face_atlas; lac_m.live_face_landmarks = frep_m.live_landmarks;
        lac_a.has_live_face_landmarks = frep_a.used_face_atlas; lac_a.live_face_landmarks = frep_a.live_landmarks;
        (void)bs::anatomy::attach_lacrimal_tears_to_skeleton(sf, f_full_mus, lac_f);
        (void)bs::anatomy::attach_lacrimal_tears_to_skeleton(sm, m28_mus, lac_m);
        (void)bs::anatomy::attach_lacrimal_tears_to_skeleton(sa, f82_mus, lac_a);
        bs::anatomy::PharynxLarynxBuildOptions pl_opts{}; pl_opts.include_naso_oropharynx = true;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_pharynx_larynx_to_skeleton(sk, gm, pl_opts); });
        bs::anatomy::ExtremityBuildOptions ext_opts{}; ext_opts.preserve_morph_topology = true;
        for_triple([&](auto& sk, const auto& gm) { (void)bs::anatomy::attach_extremities_to_skeleton(sk, gm, ext_opts); });
        // Smooth cortical bone containment + 3-pass Taubin limb fairing + periocular eye protection!
        auto snap_skin = [](const bs::anatomy::ProceduralSkeleton& s, const char* nm) -> std::vector<float> {
          for (const auto& p : s.parts) if (p.name == nm) return p.positions;
          return {};
        };
        auto run_smooth_containment = [&](bs::anatomy::ProceduralSkeleton& s, const char* lbl) {
          const auto rh = snap_skin(s, "Skin_HeadFace"), rt = snap_skin(s, "Skin_IntegumentTorso"), rl = snap_skin(s, "Skin_IntegumentLimbs");
          bs::anatomy::ContainmentClearanceOptions co{};
          co.context_label = lbl; co.target_bone_clearance_mm = 1.6f; co.body_smooth_radius_mm = 68.0f;
          co.head_smooth_radius_mm = 18.0f; co.max_vertex_push_mm = 5.5f; co.laplacian_smooth_iters = 5; co.max_passes = 1;
          co.check_muscles_and_ligaments = false; co.check_organs_vessels_nerves = false;
          auto res = bs::anatomy::enforce_skin_containment_clearance(s, co);
          polish_skin_and_protect_eyes(s, rh, rt, rl);
          return res;
        };
        cont_f = run_smooth_containment(sf, "Viewer_Hannah22");
        cont_m = run_smooth_containment(sm, "Viewer_Male28");
        cont_a = run_smooth_containment(sa, "Viewer_Aged82");
        strip_translucent_eye_shells_triple(sf, sm, sa);
        sanitize_bilateral_feet_triple(sf, sm, sa);
        attach_morph_safe_ponytail_triple(sf, sm, sa, f_full_mus, gt_f);
        enforce_occipital_hair_clearance(sf);
        enforce_occipital_hair_clearance(sm);
        enforce_occipital_hair_clearance(sa);
        attach_morph_safe_swimsuit_triple(sf, sm, sa, f_full_mus, gt_f, frep_f);
      } else {
        auto attach_reg_lig = [&](bs::anatomy::LigamentRegionMask mask) {
          bs::anatomy::LigamentBuildOptions lo{}; lo.regions = mask;
          (void)bs::anatomy::attach_ligaments_to_skeleton(sf, f28, lo);
          (void)bs::anatomy::attach_ligaments_to_skeleton(sm, m28, lo);
          (void)bs::anatomy::attach_ligaments_to_skeleton(sa, f82, lo);
        };
        if (t.target == bs::anatomy::BoneIsolationTarget::ThoracicCage) {
          bs::anatomy::CardiacOrganOptions oo{}; oo.cardiac_phase_01 = 0.85f; oo.pericardium = bs::anatomy::PericardiumMode::Windowed;
          bs::anatomy::RespiratoryOrganOptions ro{}; ro.respiration_phase_01 = 0.18f;
          (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sf, f28, oo); (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sf, f28, ro);
          (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sm, m28, oo); (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sm, m28, ro);
          (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sa, f82, oo); (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sa, f82, ro);
        } else if (t.target == bs::anatomy::BoneIsolationTarget::ThoracicSpineT1T12) {
          decimate_triple_synchronized(sf, sm, sa, 0.0026f); attach_reg_lig(bs::anatomy::LigamentRegionMask::SpineThorax);
        } else if (t.target == bs::anatomy::BoneIsolationTarget::KneeJointRight || t.target == bs::anatomy::BoneIsolationTarget::LowerLegRight) {
          attach_reg_lig(bs::anatomy::LigamentRegionMask::KneeLeg);
        } else if (t.target == bs::anatomy::BoneIsolationTarget::PelvisSacrum) {
          attach_reg_lig(bs::anatomy::LigamentRegionMask::PelvisHip);
        } else if (t.target == bs::anatomy::BoneIsolationTarget::ForearmRight) {
          attach_reg_lig(bs::anatomy::LigamentRegionMask::ElbowForearm);
        } else if (t.target == bs::anatomy::BoneIsolationTarget::CervicalSpineC1C7) {
          attach_reg_lig(bs::anatomy::LigamentRegionMask::SpineThorax);
        }
      }
    } else {
      sf = bs::anatomy::build_isolated_bone(f28, t.target, t.fallback_voxel_mm);
      sm = bs::anatomy::build_isolated_bone(m28, t.target, t.fallback_voxel_mm);
      sa = sf;
    }
    const bool enable_rig =
        use_ct_ssm && (t.target == bs::anatomy::BoneIsolationTarget::FullSkeleton206 ||
                       t.target == bs::anatomy::BoneIsolationTarget::CraniumMandible);
    const bool is_full_body = (t.target == bs::anatomy::BoneIsolationTarget::FullSkeleton206);
    auto& target_bin = is_full_body ? bin_full : bin_regions;
    append_morph_bundle_entry(sf, sm, sa, t.key, src_tag, enable_rig, target_bin, manifest);
    if (!manifest.empty()) {
      manifest.back().bin_file = is_full_body ? "osteology_full.bin" : "osteology_regions.bin";
    }
    std::printf("[atlas_export] %-18s [%s]: %7zu tris (morph=%d, rig=%d, bundle=%s)\n",
                t.key, src_tag.c_str(), sf.total_triangles(),
                manifest.empty() ? 0 : static_cast<int>(manifest.back().morphable),
                enable_rig ? 1 : 0,
                is_full_body ? "full" : "regions");
  }

  // Export Stage 4.27 Sub-Millimeter 3D Histological & Cellular Micro-Anatomy Specimens (3.2 um - 1.8 mm)!
  struct HistologyExportEntry { const char* key; bs::anatomy::HistologySpecimenKind kind; };
  constexpr HistologyExportEntry kHistologyTargets[] = {
      {"HistologyRenalNephron", bs::anatomy::HistologySpecimenKind::RenalNephron},
      {"HistologyHepaticLobule", bs::anatomy::HistologySpecimenKind::HepaticLobule},
      {"HistologyIntestinalVillus", bs::anatomy::HistologySpecimenKind::IntestinalVillus},
      {"HistologyPancreaticIslet", bs::anatomy::HistologySpecimenKind::PancreaticIslet},
      {"HistologySarcomereNmj", bs::anatomy::HistologySpecimenKind::SarcomereNmj},
  };
  for (const auto& ht : kHistologyTargets) {
    bs::anatomy::HistologyBuildOptions hopt{}; hopt.kind = ht.kind; hopt.anterior_cutaway = true; hopt.contraction_01 = 0.25f;
    auto hres = bs::anatomy::build_histology_specimen(f28, hopt);
    bs::anatomy::ProceduralSkeleton empty_m{}, empty_a{};
    append_morph_bundle_entry(hres.specimen, empty_m, empty_a, ht.key, "Histology_SubMm_Micro3D", false, bin_regions, manifest);
    if (!manifest.empty()) manifest.back().bin_file = "osteology_regions.bin";
    std::printf("[atlas_export] %-24s [Histology_SubMm_Micro3D]: %6zu tris (span=%.1f um, layers=%zu)\n",
                ht.key, hres.total_triangles, hres.biological_span_um, hres.layers_built);
  }
  { std::ofstream bf(out_dir / "osteology_full.bin", std::ios::binary | std::ios::trunc); bf.write(reinterpret_cast<const char*>(bin_full.data()), static_cast<std::streamsize>(bin_full.size())); }
  { std::ofstream br(out_dir / "osteology_regions.bin", std::ios::binary | std::ios::trunc); br.write(reinterpret_cast<const char*>(bin_regions.data()), static_cast<std::streamsize>(bin_regions.size())); }

  const size_t total_all_bytes = bin_full.size() + bin_regions.size();
  {
    std::ofstream jf(out_dir / "osteology_meshes_index.json", std::ios::trunc);
    jf << "{\n  \"format_version\": 4,\n  \"source_mode\": \"" << (use_ct_ssm ? "OpenSkeleton_CT_SSM_102Adults" : "Procedural_SDF")
       << "\",\n  \"binary_file\": \"osteology_full.bin\",\n  \"total_bytes\": " << total_all_bytes
       << ",\n  \"bundles\": {\n    \"osteology_full.bin\": {\"raw_bytes\": " << bin_full.size() << ", \"views\": 1},\n"
       << "    \"osteology_regions.bin\": {\"raw_bytes\": " << bin_regions.size()
       << ", \"views\": " << (manifest.size() > 0u ? manifest.size() - 1u : 0u) << "}\n  },\n";
    auto write_containment_json = [&](const char* key, const bs::anatomy::ContainmentClearanceResult& cr, bool comma) {
      auto write_rep = [&](const bs::anatomy::ContainmentAuditReport& r) {
        jf << "{\"errors\":" << r.error_part_count << ",\"warnings\":" << r.warning_part_count
           << ",\"poke_verts\":" << r.total_poke_vertices << ",\"thin_verts\":" << r.total_thin_vertices
           << ",\"max_poke_mm\":" << (std::round(r.global_max_poke_mm * 100.0f) * 0.01f)
           << ",\"min_clr_mm\":" << (r.global_min_clearance_mm < 500.0f ? (std::round(r.global_min_clearance_mm * 100.0f) * 0.01f) : 99.0f) << ",\"issues\":[";
        const size_t n_iss = std::min<size_t>(r.issues.size(), 24u);
        for (size_t k = 0u; k < n_iss; ++k) {
          const auto& iss = r.issues[k];
          jf << "{\"part\":\"" << escape_json(iss.part_name) << "\",\"layer\":\"" << bs::anatomy::anatomical_layer_kind_name(iss.layer_kind)
             << "\",\"skin\":\"" << escape_json(iss.nearest_skin_part) << "\",\"sev\":\"" << (iss.severity == bs::anatomy::ContainmentSeverity::PokeThroughError ? "ERROR" : "WARN")
             << "\",\"poke_v\":" << iss.poke_through_vertices << ",\"thin_v\":" << iss.thin_clearance_vertices
             << ",\"max_mm\":" << (std::round(iss.max_poke_mm * 100.0f) * 0.01f) << ",\"min_mm\":" << (std::round(iss.min_clearance_mm * 100.0f) * 0.01f)
             << ",\"pos\":[" << iss.worst_pos_m[0] << "," << iss.worst_pos_m[1] << "," << iss.worst_pos_m[2] << "]}" << (k + 1u < n_iss ? "," : "");
        }
        jf << "]}";
      };
      jf << "    \"" << key << "\":{\"adjusted_verts\":" << cr.skin_vertices_adjusted
         << ",\"max_push_mm\":" << (std::round(cr.max_skin_push_mm * 100.0f) * 0.01f) << ",\"raw\":";
      write_rep(cr.raw_before); jf << ",\"resolved\":"; write_rep(cr.resolved_after); jf << "}" << (comma ? "," : "") << "\n";
    };
    jf << "  \"containment_audit\": {\n";
    write_containment_json("female28", cont_f, true); write_containment_json("male28", cont_m, true); write_containment_json("aged82", cont_a, false);
    jf << "  },\n  \"meshes\": [\n";
    for (size_t i = 0; i < manifest.size(); ++i) {
      const auto& r = manifest[i];
      jf << "    {\"key\":\"" << r.key << "\",\"source\":\"" << r.source << "\",\"bin_file\":\"" << r.bin_file
         << "\",\"morphable\":" << (r.morphable ? "true" : "false") << ",\"rigged\":" << (r.rigged ? "true" : "false")
         << ",\"byte_offset\":" << r.byte_offset << ",\"num_verts\":" << r.num_verts << ",\"num_indices\":" << r.num_indices
         << ",\"bmin_f\":[" << r.bmin_f[0] << "," << r.bmin_f[1] << "," << r.bmin_f[2] << "],\"bmax_f\":[" << r.bmax_f[0] << "," << r.bmax_f[1] << "," << r.bmax_f[2] << "]"
         << ",\"bmin_m\":[" << r.bmin_m[0] << "," << r.bmin_m[1] << "," << r.bmin_m[2] << "],\"bmax_m\":[" << r.bmax_m[0] << "," << r.bmax_m[1] << "," << r.bmax_m[2] << "]"
         << ",\"bmin_age\":[" << r.bmin_age[0] << "," << r.bmin_age[1] << "," << r.bmin_age[2] << "],\"bmax_age\":[" << r.bmax_age[0] << "," << r.bmax_age[1] << "," << r.bmax_age[2] << "]";
      if (r.rigged) {
        jf << ",\"rig\":[";
        for (uint32_t j = 0; j < bs::anatomy::kRigJointCount; ++j) {
          const auto &jf_d = r.rig_f.joints[j], &jm_d = r.rig_m.joints[j], &ja_d = r.rig_age.joints[j];
          jf << "{\"id\":" << j << ",\"parent\":" << jf_d.parent << ",\"name\":\"" << jf_d.name << "\""
             << ",\"pf\":[" << jf_d.pivot[0] << "," << jf_d.pivot[1] << "," << jf_d.pivot[2] << "],\"pm\":[" << jm_d.pivot[0] << "," << jm_d.pivot[1] << "," << jm_d.pivot[2] << "]"
             << ",\"pa\":[" << ja_d.pivot[0] << "," << ja_d.pivot[1] << "," << ja_d.pivot[2] << "],\"rmin\":[" << jf_d.rom_min_deg[0] << "," << jf_d.rom_min_deg[1] << "," << jf_d.rom_min_deg[2]
             << "],\"rmax\":[" << jf_d.rom_max_deg[0] << "," << jf_d.rom_max_deg[1] << "," << jf_d.rom_max_deg[2] << "]}" << (j + 1 < bs::anatomy::kRigJointCount ? "," : "");
        }
        jf << "]";
      }
      if (!r.parts.empty()) {
        jf << ",\"parts\":[";
        for (size_t pi = 0; pi < r.parts.size(); ++pi) {
          const auto& pt = r.parts[pi];
          jf << "[\"" << pt.name << "\"," << pt.v_start << "," << pt.v_count << "," << pt.i_start << "," << pt.i_count << "]" << (pi + 1 < r.parts.size() ? "," : "");
        }
        jf << "]";
      }
      jf << "}" << (i + 1 < manifest.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
  }
  std::printf("[atlas_export] Wrote %zu views (full=%.2f MiB, regions=%.2f MiB, total=%.2f MiB) to %s\n",
              manifest.size(), static_cast<double>(bin_full.size()) / 1048576.0, static_cast<double>(bin_regions.size()) / 1048576.0,
              static_cast<double>(total_all_bytes) / 1048576.0, out_dir.c_str());

  if (!ent_f.empty() && ent_f.size() == ent_m.size() && ent_f.size() == ent_a.size()) {
    std::ofstream ef(out_dir / "entheses_atlas.json", std::ios::trunc);
    ef << "{\n  \"version\": 1,\n  \"count\": " << ent_f.size() << ",\n  \"bone_centers\": {";
    bool first_b = true;
    for (const auto& [bname, cf] : bone_ctr_f) {
      if (bs::anatomy::entheses_for_bone(bname).empty()) continue;
      const auto cm = bone_ctr_m.count(bname) ? bone_ctr_m[bname] : cf, ca = bone_ctr_a.count(bname) ? bone_ctr_a[bname] : cf;
      ef << (first_b ? "\n" : ",\n") << "    \"" << escape_json(bname) << "\":[[" << cf[0] << "," << cf[1] << "," << cf[2] << "],["
         << cm[0] << "," << cm[1] << "," << cm[2] << "],[" << ca[0] << "," << ca[1] << "," << ca[2] << "]]";
      first_b = false;
    }
    ef << "\n  },\n  \"sites\": [\n";
    for (size_t i = 0; i < ent_f.size(); ++i) {
      const auto &rf = ent_f[i], &rm = ent_m[i], &ra = ent_a[i];
      ef << "    {\"id\":" << rf.id << ",\"bone\":\"" << escape_json(rf.bone_name) << "\",\"ta2\":\"" << escape_json(rf.ta2_code)
         << "\",\"latin\":\"" << escape_json(rf.latin_name) << "\",\"name\":\"" << escape_json(rf.english_name)
         << "\",\"att\":\"" << escape_json(rf.attached_structures) << "\",\"reg\":" << static_cast<int>(rf.region)
         << ",\"kind\":" << static_cast<int>(rf.kind) << ",\"hist\":" << static_cast<int>(rf.histology) << ",\"morph\":" << static_cast<int>(rf.morphology)
         << ",\"side\":" << static_cast<int>(rf.side) << ",\"jid\":" << static_cast<int>(rf.joint_id)
         << ",\"pf\":[" << rf.center_m[0] << "," << rf.center_m[1] << "," << rf.center_m[2] << "],\"pm\":[" << rm.center_m[0] << "," << rm.center_m[1] << "," << rm.center_m[2]
         << "],\"pa\":[" << ra.center_m[0] << "," << ra.center_m[1] << "," << ra.center_m[2] << "],\"nf\":[" << rf.normal[0] << "," << rf.normal[1] << "," << rf.normal[2]
         << "],\"area\":" << static_cast<int>(std::round(rf.footprint_area_mm2)) << ",\"load\":" << static_cast<int>(std::round(rf.peak_load_n))
         << ",\"rel\":" << (std::round(rf.effective_relief_mm * 100.0f) * 0.01f) << "}" << (i + 1 < ent_f.size() ? "," : "") << "\n";
    }
    ef << "  ]\n}\n";
    std::printf("[atlas_export] Wrote %zu morphable TA2 enthesis sites -> %s/entheses_atlas.json\n", ent_f.size(), out_dir.c_str());
  }

  // Optional: Export 100% Full-Resolution Clinical CT Wavefront OBJs for QuasiRay++ WebGPU GI Studio!
  if (!quasiray_dir.empty() && use_ct_ssm) {
    fs_std::create_directories(quasiray_dir);
    auto dump = [&](const std::string& fn, const bs::anatomy::ProceduralSkeleton& s) {
      bs::anatomy::export_skeleton_obj(s, (quasiray_dir / fn).string());
      std::printf("[quasiray_export] %-32s: %zu tris\n", fn.c_str(), s.total_triangles());
    };
    // Full-body LOD1 (~450K tris each -> two bodies fit cleanly inside WebGPU 128 MiB storage buffer!)
    dump("ct_full_female_28y_lod1.obj", ssm.evaluate_full_skeleton(f28, df, true, 0.0040f));
    dump("ct_full_male_28y_lod1.obj",   ssm.evaluate_full_skeleton(m28, dm, true, 0.0040f));
    // 100% UN-DECIMATED Full Clinical CT Resolution close-ups!
    dump("ct_pelvis_female_28y.obj",    ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::PelvisSacrum, f28, df, true));
    dump("ct_pelvis_male_28y.obj",      ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::PelvisSacrum, m28, dm, true));
    dump("ct_pubis_female_28y.obj",     ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::PubicBoneRight, f28, df, true));
    dump("ct_pubis_male_28y.obj",       ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::PubicBoneRight, m28, dm, true));
    dump("ct_cranium_female_28y.obj",   ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::CraniumMandible, f28, df, true));
    dump("ct_cranium_male_28y.obj",     ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::CraniumMandible, m28, dm, true));
    dump("ct_thorax_female_28y.obj",    ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::ThoracicCage, f28, df, true));
    dump("ct_scapula_female_28y.obj",   ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::ScapulaRight, f28, df, true));
    dump("ct_hand27_female_28y.obj",    ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::HandRight27, f28, df, true));
    dump("ct_foot28_female_28y.obj",    ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FootRight26, f28, df, true));
    // Cervical/Lumbar spine macro showcase (C1 + C2 + L4 side by side!)
    dump("ct_atlas_c1_female.obj",      ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::AtlasC1, f28, df, true));
    dump("ct_axis_c2_female.obj",       ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::AxisC2, f28, df, true));
    dump("ct_lumbar_l4_female.obj",     ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::LumbarVertebraL4, f28, df, true));
  }

  return 0;
}
