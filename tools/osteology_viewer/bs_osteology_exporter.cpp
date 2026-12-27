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
    const float local_cell = (pf.name == "Head")
                                 ? std::min(cell_size_m, 0.0028f)
                                 : ((pf.name == "Sternum")
                                        ? std::min(cell_size_m, 0.0018f)
                                        : ((pf.indices.size() / 3u > 12000u) ? cell_size_m : (cell_size_m * 0.58f)));
    const float inv = 1.0f / local_cell;
    const bool has_norm = (pf.normals.size() == nv * 3u);

    std::unordered_map<CellKey, uint32_t, CellKeyHash> cell_map;
    cell_map.reserve(nv / 2u + 16u);
    std::vector<uint32_t> remap(nv, 0u);
    std::vector<double> sx_f, sy_f, sz_f, sx_m, sy_m, sz_m, sx_a, sy_a, sz_a, sao, scart;
    std::vector<uint32_t> cnt;
    const bool has_ao = (pf.vertex_ao.size() == nv);
    const bool has_jid = (pf.vertex_joint_id.size() == nv);
    const bool has_vmat = (pf.vertex_material.size() == nv);
    const uint8_t def_mat = static_cast<uint8_t>(pf.material);
    std::vector<uint8_t> new_jid, new_vmat;
    for (size_t i = 0; i < nv; ++i) {
      const float mx = 0.5f * (pf.positions[i * 3u] + pm.positions[i * 3u]);
      const float my = 0.5f * (pf.positions[i * 3u + 1u] + pm.positions[i * 3u + 1u]);
      const float mz = 0.5f * (pf.positions[i * 3u + 2u] + pm.positions[i * 3u + 2u]);
      const int8_t nb = has_norm
                            ? normal_bucket_6(pf.normals[i * 3u], pf.normals[i * 3u + 1u], pf.normals[i * 3u + 2u])
                            : 0;
      const uint8_t vm = has_vmat ? pf.vertex_material[i] : def_mat;
      // Keep cortical bone (0) & smooth articular cartilage (18 or 211..232) welded in the SAME CellKey
      // so synovial joint borders stay 100% watertight & smooth-normal continuous with ZERO sawtooth creases!
      const bool is_cart_vm = (vm == 18u || (vm >= 211u && vm <= 232u));
      const double cw = (vm >= 211u && vm <= 232u) ? (static_cast<double>(vm - 210u) / 22.0) : (vm == 18u ? 1.0 : 0.0);
      const uint8_t key_mat = is_cart_vm ? 0u : vm;
      const CellKey ck{
          static_cast<int32_t>(std::floor(mx * inv)),
          static_cast<int32_t>(std::floor(my * inv)),
          static_cast<int32_t>(std::floor(mz * inv)),
          nb,
          key_mat,
      };
      auto it = cell_map.find(ck);
      uint32_t nid = 0u;
      if (it == cell_map.end()) {
        nid = static_cast<uint32_t>(cnt.size());
        cell_map.emplace(ck, nid);
        sx_f.push_back(pf.positions[i * 3u]);     sy_f.push_back(pf.positions[i * 3u + 1u]); sz_f.push_back(pf.positions[i * 3u + 2u]);
        sx_m.push_back(pm.positions[i * 3u]);     sy_m.push_back(pm.positions[i * 3u + 1u]); sz_m.push_back(pm.positions[i * 3u + 2u]);
        sx_a.push_back(pa.positions[i * 3u]);     sy_a.push_back(pa.positions[i * 3u + 1u]); sz_a.push_back(pa.positions[i * 3u + 2u]);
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
      new_pf[i * 3u] = static_cast<float>(sx_f[i] * ic);
      new_pf[i * 3u + 1u] = static_cast<float>(sy_f[i] * ic);
      new_pf[i * 3u + 2u] = static_cast<float>(sz_f[i] * ic);
      new_pm[i * 3u] = static_cast<float>(sx_m[i] * ic);
      new_pm[i * 3u + 1u] = static_cast<float>(sy_m[i] * ic);
      new_pm[i * 3u + 2u] = static_cast<float>(sz_m[i] * ic);
      new_pa[i * 3u] = static_cast<float>(sx_a[i] * ic);
      new_pa[i * 3u + 1u] = static_cast<float>(sy_a[i] * ic);
      new_pa[i * 3u + 2u] = static_cast<float>(sz_a[i] * ic);
      new_ao[i] = static_cast<uint8_t>(std::clamp(sao[i] * ic, 0.0, 255.0));
      if (has_vmat && new_vmat[i] == 0u) {
        const double avg_c = scart[i] * ic;
        if (avg_c > 0.02) {
          new_vmat[i] = static_cast<uint8_t>(std::clamp(210 + static_cast<int>(std::lround(avg_c * 22.0)), 211, 232));
        }
      }
    }

    std::vector<uint32_t> new_idx;
    new_idx.reserve(pf.indices.size());
    for (size_t t = 0; t + 2 < pf.indices.size(); t += 3u) {
      const uint32_t oi0 = pf.indices[t], oi1 = pf.indices[t + 1u], oi2 = pf.indices[t + 2u];
      const uint32_t a = remap[oi0], b = remap[oi1], c = remap[oi2];
      if (a == b || b == c || c == a) continue;
      // Reject folded/inverted sliver triangles that cause black seam artifacts on thin double-walled shells!
      if (has_norm) {
        const float ax = new_pf[a * 3u], ay = new_pf[a * 3u + 1u], az = new_pf[a * 3u + 2u];
        const float e1x = new_pf[b * 3u] - ax, e1y = new_pf[b * 3u + 1u] - ay, e1z = new_pf[b * 3u + 2u] - az;
        const float e2x = new_pf[c * 3u] - ax, e2y = new_pf[c * 3u + 1u] - ay, e2z = new_pf[c * 3u + 2u] - az;
        const float fnx = e1y * e2z - e1z * e2y;
        const float fny = e1z * e2x - e1x * e2z;
        const float fnz = e1x * e2y - e1y * e2x;
        const float fl = std::sqrt(fnx * fnx + fny * fny + fnz * fnz);
        if (fl < 1e-10f) continue;
        const float onx = pf.normals[oi0 * 3u] + pf.normals[oi1 * 3u] + pf.normals[oi2 * 3u];
        const float ony = pf.normals[oi0 * 3u + 1u] + pf.normals[oi1 * 3u + 1u] + pf.normals[oi2 * 3u + 1u];
        const float onz = pf.normals[oi0 * 3u + 2u] + pf.normals[oi1 * 3u + 2u] + pf.normals[oi2 * 3u + 2u];
        if ((fnx * onx + fny * ony + fnz * onz) < 0.0f) continue;
      }
      new_idx.push_back(a); new_idx.push_back(b); new_idx.push_back(c);
    }
    if (new_idx.empty()) continue;

    pf.positions = std::move(new_pf);
    pm.positions = std::move(new_pm);
    pa.positions = std::move(new_pa);
    pf.vertex_ao = std::move(new_ao);
    if (has_jid) pf.vertex_joint_id = std::move(new_jid);
    if (has_vmat) pf.vertex_material = std::move(new_vmat);
    pf.indices = new_idx;
    pm.indices = new_idx;
    pa.indices = new_idx;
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

  const auto df = bs::anatomy::derive_dimorphism_profile(f28);
  const auto dm = bs::anatomy::derive_dimorphism_profile(m28);
  const auto d82 = bs::anatomy::derive_dimorphism_profile(f82);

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
      sf = ssm.evaluate_region(t.target, f28, df, true, 0.0f, cref);
      sm = ssm.evaluate_region(t.target, m28, dm, true, 0.0f, cref);
      sa = ssm.evaluate_region(t.target, f82, d82, true, 0.0f, cref);
      if (t.target == bs::anatomy::BoneIsolationTarget::FullSkeleton206) {
        // Resolve all 734 canonical TA2 enthesis sites at full un-decimated CT resolution before LOD!
        ent_f = bs::anatomy::resolve_skeleton_entheses(sf, f28);
        ent_m = bs::anatomy::resolve_skeleton_entheses(sm, m28);
        ent_a = bs::anatomy::resolve_skeleton_entheses(sa, f82);
        record_bone_centers(sf, bone_ctr_f);
        record_bone_centers(sm, bone_ctr_m);
        record_bone_centers(sa, bone_ctr_a);
        // Synchronized 4.8 mm LOD so the entire 206-bone CT skeleton stays crisp AND morphs smoothly at 60 FPS!
        decimate_triple_synchronized(sf, sm, sa, 0.0048f);
        // Attach Phase 3.1 live bone-anchored ligaments, capsules & interosseous membranes (100% morph=1 + rigged!)
        bs::anatomy::LigamentBuildOptions lig_opts{};
        lig_opts.regions = bs::anatomy::LigamentRegionMask::All;
        (void)bs::anatomy::attach_ligaments_to_skeleton(sf, f28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sm, m28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sa, f82, lig_opts);
        // Attach Phase 3.3 live bone-anchored volumetric muscles, tendons & deep fasciae (100% morph=1 + rigged!)
        bs::BodyGenome f28_mus = f28, m28_mus = m28, f82_mus = f82;
        f28_mus.metabolic.skeletal_muscle_mass_index = 7.8;
        m28_mus.metabolic.skeletal_muscle_mass_index = 9.4;
        f82_mus.metabolic.skeletal_muscle_mass_index = 6.2;
        bs::anatomy::MuscleBuildOptions mus_opts{};
        mus_opts.regions = bs::anatomy::MuscleRegionMask::All;
        (void)bs::anatomy::attach_muscles_to_skeleton(sf, f28_mus, mus_opts);
        (void)bs::anatomy::attach_muscles_to_skeleton(sm, m28_mus, mus_opts);
        (void)bs::anatomy::attach_muscles_to_skeleton(sa, f82_mus, mus_opts);
        // Attach Phase 4.1 Heart & Great Vessels + Phase 4.2 5-Lobe Lungs, Airway & Diaphragm (100% morph=1 + rigged!)
        bs::anatomy::CardiacOrganOptions org_opts{};
        org_opts.cardiac_phase_01 = 0.85f;
        org_opts.pericardium = bs::anatomy::PericardiumMode::Windowed;
        (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sf, f28_mus, org_opts);
        (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sm, m28_mus, org_opts);
        (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sa, f82_mus, org_opts);
        bs::anatomy::RespiratoryOrganOptions resp_opts{};
        resp_opts.respiration_phase_01 = 0.18f;
        (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sf, f28_mus, resp_opts);
        (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sm, m28_mus, resp_opts);
        (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sa, f82_mus, resp_opts);
        bs::anatomy::HepatobiliaryOrganOptions hep_opts{};
        hep_opts.respiration_phase_01 = 0.18f;
        (void)bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sf, f28_mus, hep_opts);
        (void)bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sm, m28_mus, hep_opts);
        (void)bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sa, f82_mus, hep_opts);
        bs::anatomy::GastrointestinalOrganOptions gi_opts{};
        gi_opts.include_mesentery = false;
        (void)bs::anatomy::attach_gastrointestinal_organs_to_skeleton(sf, f28_mus, gi_opts);
        (void)bs::anatomy::attach_gastrointestinal_organs_to_skeleton(sm, m28_mus, gi_opts);
        (void)bs::anatomy::attach_gastrointestinal_organs_to_skeleton(sa, f82_mus, gi_opts);
        bs::anatomy::RenalOrganOptions renal_opts{};
        renal_opts.respiration_phase_01 = 0.18f;
        renal_opts.bladder_fill_01 = 0.35f;
        (void)bs::anatomy::attach_renal_organs_to_skeleton(sf, f28_mus, renal_opts);
        (void)bs::anatomy::attach_renal_organs_to_skeleton(sm, m28_mus, renal_opts);
        (void)bs::anatomy::attach_renal_organs_to_skeleton(sa, f82_mus, renal_opts);
        bs::anatomy::CnsOrganOptions cns_opts{};
        cns_opts.include_spinal_cord = true;
        cns_opts.include_tentorium_dura = false;
        (void)bs::anatomy::attach_cns_organs_to_skeleton(sf, f28_mus, cns_opts);
        (void)bs::anatomy::attach_cns_organs_to_skeleton(sm, m28_mus, cns_opts);
        (void)bs::anatomy::attach_cns_organs_to_skeleton(sa, f82_mus, cns_opts);
        bs::anatomy::EndocrineReproductiveOptions endo_opts{};
        endo_opts.preserve_morph_topology = true;
        (void)bs::anatomy::attach_endocrine_reproductive_organs_to_skeleton(sf, f28_mus, endo_opts);
        (void)bs::anatomy::attach_endocrine_reproductive_organs_to_skeleton(sm, m28_mus, endo_opts);
        (void)bs::anatomy::attach_endocrine_reproductive_organs_to_skeleton(sa, f82_mus, endo_opts);
        bs::anatomy::LymphaticOrganOptions lymph_opts{};
        (void)bs::anatomy::attach_lymphatic_organs_to_skeleton(sf, f28_mus, lymph_opts);
        (void)bs::anatomy::attach_lymphatic_organs_to_skeleton(sm, m28_mus, lymph_opts);
        (void)bs::anatomy::attach_lymphatic_organs_to_skeleton(sa, f82_mus, lymph_opts);
        // Attach Phase 5A Full-Body Systemic Arterial & Venous Vascular Tree bridging live MRI organ hila (morph=1, rig=1!)
        bs::anatomy::VascularBuildOptions vasc_opts{};
        vasc_opts.include_core_aorta_cava_trunks = false;
        (void)bs::anatomy::attach_systemic_vascular_to_skeleton(sf, f28_mus, vasc_opts);
        (void)bs::anatomy::attach_systemic_vascular_to_skeleton(sm, m28_mus, vasc_opts);
        (void)bs::anatomy::attach_systemic_vascular_to_skeleton(sa, f82_mus, vasc_opts);
        // Attach Phase 5B Full-Body Cranial (CN I-XII), Peripheral Plexus & Autonomic Nervous System (morph=1, rig=1!)
        bs::anatomy::NervousBuildOptions nerv_opts{};
        (void)bs::anatomy::attach_nervous_system_to_skeleton(sf, f28_mus, nerv_opts);
        (void)bs::anatomy::attach_nervous_system_to_skeleton(sm, m28_mus, nerv_opts);
        (void)bs::anatomy::attach_nervous_system_to_skeleton(sa, f82_mus, nerv_opts);
        // Attach Phase 5C Complete Full-Body Lymphatic & Immune System (6 pickable Lymph_* layers, morph=1, rig=1!)
        // Automatically replaces Wave 8 placeholder while preserving MRI Pirogoff Venous Angles & bridging live hila.
        bs::anatomy::LymphaticSystemOptions lymph5c_opts{};
        (void)bs::anatomy::attach_lymphatic_system_to_skeleton(sf, f28_mus, lymph5c_opts);
        (void)bs::anatomy::attach_lymphatic_system_to_skeleton(sm, m28_mus, lymph5c_opts);
        (void)bs::anatomy::attach_lymphatic_system_to_skeleton(sa, f82_mus, lymph5c_opts);
        // Attach Phase 6A Live Substrate-Conformal Deep Fascia, Subcutaneous Adipose, Mammary & Structural Fat Pads!
        bs::anatomy::AdiposeFasciaOptions af_opts{};
        (void)bs::anatomy::attach_adipose_fascia_to_skeleton(sf, f28_mus, af_opts);
        (void)bs::anatomy::attach_adipose_fascia_to_skeleton(sm, m28_mus, af_opts);
        (void)bs::anatomy::attach_adipose_fascia_to_skeleton(sa, f82_mus, af_opts);
        // Attach Phase 6B Live Substrate-Conformal Biological Skin Integument (Skin_IntegumentTorso/Limbs, morph=1, rig=1!)
        bs::HumanGenotype gt_f = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
        bs::HumanGenotype gt_m = gt_f;
        gt_m.sex = bs::BiologicalSex::Male;
        bs::HumanGenotype gt_a = gt_f;
        gt_a.age_years = 82.0;
        bs::anatomy::SkinBuildOptions skin_opts{};
        skin_opts.ensure_underlying_sat = false;
        (void)bs::anatomy::attach_skin_to_skeleton(sf, f28_mus, gt_f, skin_opts);
        (void)bs::anatomy::attach_skin_to_skeleton(sm, m28_mus, gt_m, skin_opts);
        (void)bs::anatomy::attach_skin_to_skeleton(sa, f82_mus, gt_a, skin_opts);
        // Attach Stage 2 Craniofacial Skin_HeadFace + Gullstrand Eyeballs + Stage 4.13 Auricle Elastic Cartilage
        // + Stage 4.14 Nasal Hyaline Cartilages, Erectile Turbinates & 4 Paranasal Sinuses (100% morph=1, rig=1!)
        bs::anatomy::FaceHeadBuildOptions face_opts{};
        face_opts.use_preset_identity = false;
        face_opts.suppress_legacy_face_pads_and_eyes = false;  // Keep Adipose_FacialPads inspectable when Skin is OFF
        face_opts.auricle.include_elastic_cartilage = true;
        face_opts.auricle.include_tragi_and_meatus = false;    // Strict 1:1 morph=1 fixed vertex count across F28/M28/F82!
        face_opts.nasal.include_hyaline_cartilages = true;
        face_opts.nasal.include_mucosa_turbinates = true;
        face_opts.nasal.include_paranasal_sinuses = true;
        face_opts.nasal.include_vibrissae = false;             // Strict 1:1 morph=1 fixed vertex count across F28/M28/F82!
        const auto frep_f = bs::anatomy::attach_face_head_to_skeleton(sf, f28_mus, gt_f, face_opts);
        const auto frep_m = bs::anatomy::attach_face_head_to_skeleton(sm, m28_mus, gt_m, face_opts);
        const auto frep_a = bs::anatomy::attach_face_head_to_skeleton(sa, f82_mus, gt_a, face_opts);
        // Attach Stage 4.10 Bilateral Lacrimal Glands, 12 Ductules, Canaliculi, Sac & NLD (100% morph=1, rig=1!)
        bs::anatomy::LacrimalBuildOptions lac_f{}, lac_m{}, lac_a{};
        lac_f.include_anatomy_glands = lac_m.include_anatomy_glands = lac_a.include_anatomy_glands = true;
        lac_f.include_dynamic_tears = lac_m.include_dynamic_tears = lac_a.include_dynamic_tears = false;
        lac_f.has_live_face_landmarks = frep_f.used_face_atlas; lac_f.live_face_landmarks = frep_f.live_landmarks;
        lac_m.has_live_face_landmarks = frep_m.used_face_atlas; lac_m.live_face_landmarks = frep_m.live_landmarks;
        lac_a.has_live_face_landmarks = frep_a.used_face_atlas; lac_a.live_face_landmarks = frep_a.live_landmarks;
        (void)bs::anatomy::attach_lacrimal_tears_to_skeleton(sf, f28_mus, lac_f);
        (void)bs::anatomy::attach_lacrimal_tears_to_skeleton(sm, m28_mus, lac_m);
        (void)bs::anatomy::attach_lacrimal_tears_to_skeleton(sa, f82_mus, lac_a);
        // Attach Stage 4.16 Pharynx, Dimorphic Larynx (90 deg Male Adam's Apple <-> 120 deg Female), Vocal Folds & Tonsils!
        bs::anatomy::PharynxLarynxBuildOptions pl_opts{};
        pl_opts.include_naso_oropharynx = true;
        (void)bs::anatomy::attach_pharynx_larynx_to_skeleton(sf, f28_mus, pl_opts);
        (void)bs::anatomy::attach_pharynx_larynx_to_skeleton(sm, m28_mus, pl_opts);
        (void)bs::anatomy::attach_pharynx_larynx_to_skeleton(sa, f82_mus, pl_opts);
        // Attach Stage 3 Physical Scalp Hair, Eyebrows & Eyelashes (100% morph=1, rig=1!)
        bs::anatomy::HairBuildOptions hair_opts{};
        hair_opts.preserve_morph_topology = true;
        hair_opts.include_beard = false;
        (void)bs::anatomy::attach_hair_to_skeleton(sf, f28_mus, gt_f, hair_opts);
        (void)bs::anatomy::attach_hair_to_skeleton(sm, m28_mus, gt_m, hair_opts);
        (void)bs::anatomy::attach_hair_to_skeleton(sa, f82_mus, gt_a, hair_opts);
        // Attach Stage 4A Seamless Fleshy Hands & Feet + 20 Keratin Nails (100% morph=1, rig=1!)
        bs::anatomy::ExtremityBuildOptions ext_opts{};
        ext_opts.preserve_morph_topology = true;
        (void)bs::anatomy::attach_extremities_to_skeleton(sf, f28_mus, ext_opts);
        (void)bs::anatomy::attach_extremities_to_skeleton(sm, m28_mus, ext_opts);
        (void)bs::anatomy::attach_extremities_to_skeleton(sa, f82_mus, ext_opts);
        // Run Anatomical Containment Audit + Topology-Preserving C2 Conformal Clearance on all 3 viewer morph targets!
        // Preserves unfiltered raw warnings AND exports both raw & post-clearance diagnostics into the WebGL2 manifest.
        bs::anatomy::ContainmentClearanceOptions copt_f{};
        copt_f.context_label = "Viewer_Female28";
        cont_f = bs::anatomy::enforce_skin_containment_clearance(sf, copt_f);
        bs::anatomy::ContainmentClearanceOptions copt_m = copt_f;
        copt_m.context_label = "Viewer_Male28";
        cont_m = bs::anatomy::enforce_skin_containment_clearance(sm, copt_m);
        bs::anatomy::ContainmentClearanceOptions copt_a = copt_f;
        copt_a.context_label = "Viewer_Aged82";
        cont_a = bs::anatomy::enforce_skin_containment_clearance(sa, copt_a);
      } else if (t.target == bs::anatomy::BoneIsolationTarget::ThoracicCage) {
        // Attach Phase 4.1 Heart + Phase 4.2 Lungs, Bronchial Tree & Diaphragm inside Thoracic Cage specimen!
        bs::anatomy::CardiacOrganOptions org_opts{};
        org_opts.cardiac_phase_01 = 0.85f;
        org_opts.pericardium = bs::anatomy::PericardiumMode::Windowed;
        (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sf, f28, org_opts);
        (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sm, m28, org_opts);
        (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sa, f82, org_opts);
        bs::anatomy::RespiratoryOrganOptions resp_opts{};
        resp_opts.respiration_phase_01 = 0.18f;
        (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sf, f28, resp_opts);
        (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sm, m28, resp_opts);
        (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sa, f82, resp_opts);
      } else if (t.target == bs::anatomy::BoneIsolationTarget::ThoracicSpineT1T12) {
        decimate_triple_synchronized(sf, sm, sa, 0.0026f);
        bs::anatomy::LigamentBuildOptions lig_opts{};
        lig_opts.regions = bs::anatomy::LigamentRegionMask::SpineThorax;
        (void)bs::anatomy::attach_ligaments_to_skeleton(sf, f28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sm, m28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sa, f82, lig_opts);
      } else if (t.target == bs::anatomy::BoneIsolationTarget::KneeJointRight ||
                 t.target == bs::anatomy::BoneIsolationTarget::LowerLegRight) {
        bs::anatomy::LigamentBuildOptions lig_opts{};
        lig_opts.regions = bs::anatomy::LigamentRegionMask::KneeLeg;
        (void)bs::anatomy::attach_ligaments_to_skeleton(sf, f28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sm, m28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sa, f82, lig_opts);
      } else if (t.target == bs::anatomy::BoneIsolationTarget::PelvisSacrum) {
        bs::anatomy::LigamentBuildOptions lig_opts{};
        lig_opts.regions = bs::anatomy::LigamentRegionMask::PelvisHip;
        (void)bs::anatomy::attach_ligaments_to_skeleton(sf, f28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sm, m28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sa, f82, lig_opts);
      } else if (t.target == bs::anatomy::BoneIsolationTarget::ForearmRight) {
        bs::anatomy::LigamentBuildOptions lig_opts{};
        lig_opts.regions = bs::anatomy::LigamentRegionMask::ElbowForearm;
        (void)bs::anatomy::attach_ligaments_to_skeleton(sf, f28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sm, m28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sa, f82, lig_opts);
      } else if (t.target == bs::anatomy::BoneIsolationTarget::CervicalSpineC1C7) {
        bs::anatomy::LigamentBuildOptions lig_opts{};
        lig_opts.regions = bs::anatomy::LigamentRegionMask::SpineThorax;
        (void)bs::anatomy::attach_ligaments_to_skeleton(sf, f28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sm, m28, lig_opts);
        (void)bs::anatomy::attach_ligaments_to_skeleton(sa, f82, lig_opts);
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
  struct HistologyExportEntry {
    const char* key;
    bs::anatomy::HistologySpecimenKind kind;
  };
  constexpr HistologyExportEntry kHistologyTargets[] = {
      {"HistologyRenalNephron",     bs::anatomy::HistologySpecimenKind::RenalNephron},
      {"HistologyHepaticLobule",    bs::anatomy::HistologySpecimenKind::HepaticLobule},
      {"HistologyIntestinalVillus", bs::anatomy::HistologySpecimenKind::IntestinalVillus},
      {"HistologyPancreaticIslet",  bs::anatomy::HistologySpecimenKind::PancreaticIslet},
      {"HistologySarcomereNmj",     bs::anatomy::HistologySpecimenKind::SarcomereNmj},
  };
  for (const auto& ht : kHistologyTargets) {
    bs::anatomy::HistologyBuildOptions hopt{};
    hopt.kind = ht.kind;
    hopt.anterior_cutaway = true;
    hopt.contraction_01 = 0.25f;
    auto hres = bs::anatomy::build_histology_specimen(f28, hopt);
    bs::anatomy::ProceduralSkeleton empty_m{}, empty_a{};
    append_morph_bundle_entry(
        hres.specimen, empty_m, empty_a, ht.key, "Histology_SubMm_Micro3D", false, bin_regions, manifest);
    if (!manifest.empty()) {
      manifest.back().bin_file = "osteology_regions.bin";
    }
    std::printf("[atlas_export] %-24s [Histology_SubMm_Micro3D]: %6zu tris (span=%.1f um, layers=%zu)\n",
                ht.key, hres.total_triangles, hres.biological_span_um, hres.layers_built);
  }

  {
    std::ofstream bf(out_dir / "osteology_full.bin", std::ios::binary | std::ios::trunc);
    bf.write(reinterpret_cast<const char*>(bin_full.data()), static_cast<std::streamsize>(bin_full.size()));
  }
  {
    std::ofstream br(out_dir / "osteology_regions.bin", std::ios::binary | std::ios::trunc);
    br.write(reinterpret_cast<const char*>(bin_regions.data()), static_cast<std::streamsize>(bin_regions.size()));
  }

  const size_t total_all_bytes = bin_full.size() + bin_regions.size();
  {
    std::ofstream jf(out_dir / "osteology_meshes_index.json", std::ios::trunc);
    jf << "{\n"
       << "  \"format_version\": 4,\n"
       << "  \"source_mode\": \"" << (use_ct_ssm ? "OpenSkeleton_CT_SSM_102Adults" : "Procedural_SDF") << "\",\n"
       << "  \"binary_file\": \"osteology_full.bin\",\n"
       << "  \"total_bytes\": " << total_all_bytes << ",\n"
       << "  \"bundles\": {\n"
       << "    \"osteology_full.bin\": {\"raw_bytes\": " << bin_full.size() << ", \"views\": 1},\n"
       << "    \"osteology_regions.bin\": {\"raw_bytes\": " << bin_regions.size()
       << ", \"views\": " << (manifest.size() > 0u ? manifest.size() - 1u : 0u) << "}\n"
       << "  },\n";
    auto write_containment_json = [&](const char* key, const bs::anatomy::ContainmentClearanceResult& cr, bool comma) {
      auto write_rep = [&](const bs::anatomy::ContainmentAuditReport& r) {
        jf << "{\"errors\":" << r.error_part_count
           << ",\"warnings\":" << r.warning_part_count
           << ",\"poke_verts\":" << r.total_poke_vertices
           << ",\"thin_verts\":" << r.total_thin_vertices
           << ",\"max_poke_mm\":" << (std::round(r.global_max_poke_mm * 100.0f) * 0.01f)
           << ",\"min_clr_mm\":" << (r.global_min_clearance_mm < 500.0f ? (std::round(r.global_min_clearance_mm * 100.0f) * 0.01f) : 99.0f)
           << ",\"issues\":[";
        const size_t n_iss = std::min<size_t>(r.issues.size(), 24u);
        for (size_t k = 0u; k < n_iss; ++k) {
          const auto& iss = r.issues[k];
          jf << "{\"part\":\"" << escape_json(iss.part_name)
             << "\",\"layer\":\"" << bs::anatomy::anatomical_layer_kind_name(iss.layer_kind)
             << "\",\"skin\":\"" << escape_json(iss.nearest_skin_part)
             << "\",\"sev\":\"" << (iss.severity == bs::anatomy::ContainmentSeverity::PokeThroughError ? "ERROR" : "WARN")
             << "\",\"poke_v\":" << iss.poke_through_vertices
             << ",\"thin_v\":" << iss.thin_clearance_vertices
             << ",\"max_mm\":" << (std::round(iss.max_poke_mm * 100.0f) * 0.01f)
             << ",\"min_mm\":" << (std::round(iss.min_clearance_mm * 100.0f) * 0.01f)
             << ",\"pos\":[" << iss.worst_pos_m[0] << "," << iss.worst_pos_m[1] << "," << iss.worst_pos_m[2] << "]}"
             << (k + 1u < n_iss ? "," : "");
        }
        jf << "]}";
      };
      jf << "    \"" << key << "\":{\"adjusted_verts\":" << cr.skin_vertices_adjusted
         << ",\"max_push_mm\":" << (std::round(cr.max_skin_push_mm * 100.0f) * 0.01f)
         << ",\"raw\":";
      write_rep(cr.raw_before);
      jf << ",\"resolved\":";
      write_rep(cr.resolved_after);
      jf << "}" << (comma ? "," : "") << "\n";
    };
    jf << "  \"containment_audit\": {\n";
    write_containment_json("female28", cont_f, true);
    write_containment_json("male28", cont_m, true);
    write_containment_json("aged82", cont_a, false);
    jf << "  },\n"
       << "  \"meshes\": [\n";
    for (size_t i = 0; i < manifest.size(); ++i) {
      const auto& r = manifest[i];
      jf << "    {\"key\":\"" << r.key << "\",\"source\":\"" << r.source
         << "\",\"bin_file\":\"" << r.bin_file
         << "\",\"morphable\":" << (r.morphable ? "true" : "false")
         << ",\"rigged\":" << (r.rigged ? "true" : "false")
         << ",\"byte_offset\":" << r.byte_offset
         << ",\"num_verts\":" << r.num_verts
         << ",\"num_indices\":" << r.num_indices
         << ",\"bmin_f\":[" << r.bmin_f[0] << "," << r.bmin_f[1] << "," << r.bmin_f[2] << "]"
         << ",\"bmax_f\":[" << r.bmax_f[0] << "," << r.bmax_f[1] << "," << r.bmax_f[2] << "]"
         << ",\"bmin_m\":[" << r.bmin_m[0] << "," << r.bmin_m[1] << "," << r.bmin_m[2] << "]"
         << ",\"bmax_m\":[" << r.bmax_m[0] << "," << r.bmax_m[1] << "," << r.bmax_m[2] << "]"
         << ",\"bmin_age\":[" << r.bmin_age[0] << "," << r.bmin_age[1] << "," << r.bmin_age[2] << "]"
         << ",\"bmax_age\":[" << r.bmax_age[0] << "," << r.bmax_age[1] << "," << r.bmax_age[2] << "]";
      if (r.rigged) {
        jf << ",\"rig\":[";
        for (uint32_t j = 0; j < bs::anatomy::kRigJointCount; ++j) {
          const auto& jf_d = r.rig_f.joints[j];
          const auto& jm_d = r.rig_m.joints[j];
          const auto& ja_d = r.rig_age.joints[j];
          jf << "{\"id\":" << j << ",\"parent\":" << jf_d.parent << ",\"name\":\"" << jf_d.name << "\""
             << ",\"pf\":[" << jf_d.pivot[0] << "," << jf_d.pivot[1] << "," << jf_d.pivot[2] << "]"
             << ",\"pm\":[" << jm_d.pivot[0] << "," << jm_d.pivot[1] << "," << jm_d.pivot[2] << "]"
             << ",\"pa\":[" << ja_d.pivot[0] << "," << ja_d.pivot[1] << "," << ja_d.pivot[2] << "]"
             << ",\"rmin\":[" << jf_d.rom_min_deg[0] << "," << jf_d.rom_min_deg[1] << "," << jf_d.rom_min_deg[2] << "]"
             << ",\"rmax\":[" << jf_d.rom_max_deg[0] << "," << jf_d.rom_max_deg[1] << "," << jf_d.rom_max_deg[2] << "]}"
             << (j + 1 < bs::anatomy::kRigJointCount ? "," : "");
        }
        jf << "]";
      }
      if (!r.parts.empty()) {
        jf << ",\"parts\":[";
        for (size_t pi = 0; pi < r.parts.size(); ++pi) {
          const auto& pt = r.parts[pi];
          jf << "[\"" << pt.name << "\"," << pt.v_start << "," << pt.v_count << "," << pt.i_start << "," << pt.i_count << "]"
             << (pi + 1 < r.parts.size() ? "," : "");
        }
        jf << "]";
      }
      jf << "}" << (i + 1 < manifest.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
  }

  std::printf("[atlas_export] Wrote %zu views (full=%.2f MiB, regions=%.2f MiB, total=%.2f MiB) to %s\n",
              manifest.size(),
              static_cast<double>(bin_full.size()) / (1024.0 * 1024.0),
              static_cast<double>(bin_regions.size()) / (1024.0 * 1024.0),
              static_cast<double>(total_all_bytes) / (1024.0 * 1024.0),
              out_dir.c_str());

  if (!ent_f.empty() && ent_f.size() == ent_m.size() && ent_f.size() == ent_a.size()) {
    std::ofstream ef(out_dir / "entheses_atlas.json", std::ios::trunc);
    ef << "{\n  \"version\": 1,\n  \"count\": " << ent_f.size() << ",\n  \"bone_centers\": {";
    bool first_b = true;
    for (const auto& [bname, cf] : bone_ctr_f) {
      if (bs::anatomy::entheses_for_bone(bname).empty()) continue;
      const auto cm = bone_ctr_m.count(bname) ? bone_ctr_m[bname] : cf;
      const auto ca = bone_ctr_a.count(bname) ? bone_ctr_a[bname] : cf;
      ef << (first_b ? "\n" : ",\n") << "    \"" << escape_json(bname) << "\":[["
         << cf[0] << "," << cf[1] << "," << cf[2] << "],["
         << cm[0] << "," << cm[1] << "," << cm[2] << "],["
         << ca[0] << "," << ca[1] << "," << ca[2] << "]]";
      first_b = false;
    }
    ef << "\n  },\n  \"sites\": [\n";
    for (size_t i = 0; i < ent_f.size(); ++i) {
      const auto& rf = ent_f[i];
      const auto& rm = ent_m[i];
      const auto& ra = ent_a[i];
      ef << "    {\"id\":" << rf.id
         << ",\"bone\":\"" << escape_json(rf.bone_name) << "\""
         << ",\"ta2\":\"" << escape_json(rf.ta2_code) << "\""
         << ",\"latin\":\"" << escape_json(rf.latin_name) << "\""
         << ",\"name\":\"" << escape_json(rf.english_name) << "\""
         << ",\"att\":\"" << escape_json(rf.attached_structures) << "\""
         << ",\"reg\":" << static_cast<int>(rf.region)
         << ",\"kind\":" << static_cast<int>(rf.kind)
         << ",\"hist\":" << static_cast<int>(rf.histology)
         << ",\"morph\":" << static_cast<int>(rf.morphology)
         << ",\"side\":" << static_cast<int>(rf.side)
         << ",\"jid\":" << static_cast<int>(rf.joint_id)
         << ",\"pf\":[" << rf.center_m[0] << "," << rf.center_m[1] << "," << rf.center_m[2] << "]"
         << ",\"pm\":[" << rm.center_m[0] << "," << rm.center_m[1] << "," << rm.center_m[2] << "]"
         << ",\"pa\":[" << ra.center_m[0] << "," << ra.center_m[1] << "," << ra.center_m[2] << "]"
         << ",\"nf\":[" << rf.normal[0] << "," << rf.normal[1] << "," << rf.normal[2] << "]"
         << ",\"area\":" << static_cast<int>(std::round(rf.footprint_area_mm2))
         << ",\"load\":" << static_cast<int>(std::round(rf.peak_load_n))
         << ",\"rel\":" << (std::round(rf.effective_relief_mm * 100.0f) * 0.01f)
         << "}" << (i + 1 < ent_f.size() ? "," : "") << "\n";
    }
    ef << "  ]\n}\n";
    std::printf("[atlas_export] Wrote %zu morphable TA2 enthesis sites -> %s/entheses_atlas.json\n",
                ent_f.size(), out_dir.c_str());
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
