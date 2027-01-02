// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace bs::anatomy {

namespace {

bool starts_with(const std::string& s, const char* prefix) {
  return s.rfind(prefix, 0) == 0;
}

bool ends_with(const std::string& s, const char* suffix) {
  const size_t slen = std::char_traits<char>::length(suffix);
  return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

struct BBox {
  float minx = 1e9f, miny = 1e9f, minz = 1e9f;
  float maxx = -1e9f, maxy = -1e9f, maxz = -1e9f;
  float cx = 0.0f, cy = 0.0f, cz = 0.0f;
  bool valid = false;
};

BBox mesh_bbox(const ProceduralBoneMesh* m) {
  BBox b{};
  if (!m || m->positions.empty()) return b;
  const size_t nv = m->positions.size() / 3u;
  double sx = 0.0, sy = 0.0, sz = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = m->positions[i * 3u], y = m->positions[i * 3u + 1u], z = m->positions[i * 3u + 2u];
    b.minx = std::min(b.minx, x); b.maxx = std::max(b.maxx, x);
    b.miny = std::min(b.miny, y); b.maxy = std::max(b.maxy, y);
    b.minz = std::min(b.minz, z); b.maxz = std::max(b.maxz, z);
    sx += x; sy += y; sz += z;
  }
  b.cx = static_cast<float>(sx / static_cast<double>(nv));
  b.cy = static_cast<float>(sy / static_cast<double>(nv));
  b.cz = static_cast<float>(sz / static_cast<double>(nv));
  b.valid = true;
  return b;
}

/// Computes mean of vertices near a Y quantile (e.g., top 10% or bottom 10%) of a bone.
/// When medial_bias_sgn != 0, X bounds are computed strictly within that Y slice so long-bone
/// valgus/diaphyseal obliquity (such as the 9.9-deg female femur) never biases the proximal head!
std::array<float, 3> end_centroid(const ProceduralBoneMesh* m, bool top, float frac, float medial_bias_sgn = 0.0f) {
  if (!m || m->positions.empty()) return {0.0f, 0.0f, 0.0f};
  const auto b = mesh_bbox(m);
  const float span_y = std::max(b.maxy - b.miny, 1e-4f);
  const float y_thresh = top ? (b.maxy - frac * span_y) : (b.miny + frac * span_y);
  const size_t nv = m->positions.size() / 3u;

  float slice_minx = 1e9f, slice_maxx = -1e9f;
  for (size_t i = 0; i < nv; ++i) {
    const float x = m->positions[i * 3u], y = m->positions[i * 3u + 1u];
    if (top ? (y < y_thresh) : (y > y_thresh)) continue;
    slice_minx = std::min(slice_minx, x);
    slice_maxx = std::max(slice_maxx, x);
  }
  if (slice_minx > slice_maxx) return {b.cx, top ? b.maxy : b.miny, b.cz};

  float x_cut = 0.0f;
  if (std::fabs(medial_bias_sgn) > 0.5f) {
    // Select inner medial 42% of the proximal slice (exact spherical femoral/humeral head!)
    const float span_x = std::max(slice_maxx - slice_minx, 1e-4f);
    x_cut = (medial_bias_sgn > 0.0f) ? (slice_minx + 0.42f * span_x)
                                     : (slice_maxx - 0.42f * span_x);
  }

  double sx = 0.0, sy = 0.0, sz = 0.0;
  size_t cnt = 0u;
  for (size_t i = 0; i < nv; ++i) {
    const float x = m->positions[i * 3u], y = m->positions[i * 3u + 1u], z = m->positions[i * 3u + 2u];
    if (top ? (y < y_thresh) : (y > y_thresh)) continue;
    if (medial_bias_sgn > 0.5f && x > x_cut) continue;
    if (medial_bias_sgn < -0.5f && x < x_cut) continue;
    sx += x; sy += y; sz += z;
    ++cnt;
  }
  if (cnt == 0u) return {0.5f * (slice_minx + slice_maxx), top ? b.maxy : b.miny, b.cz};
  const double inv = 1.0 / static_cast<double>(cnt);
  return {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
}

}  // namespace

RigJointId classify_bone_joint(const std::string& n) noexcept {
  if (n == "Pelvis_L" || n == "Pelvis_R" || n == "Sacrum" ||
      n == "PubicSymphysisFibrocartilage" || n == "CoccyxCo1ToCo4" ||
      n == "LabrumAcetabulare_L" || n == "LabrumAcetabulare_R") {
    return RigJointId::PelvisRoot;
  }
  if (n == "L1" || n == "L2" || n == "L3" || n == "L4" || n == "L5") {
    return RigJointId::Lumbar;
  }
  if (n == "Sternum" || n == "XiphoidProcess" || n == "HyalineCostalCartilages20" || starts_with(n, "Rib") ||
      (n.size() >= 2 && n[0] == 'T' && n[1] >= '0' && n[1] <= '9')) {
    return RigJointId::Thorax;
  }
  if (n == "HyoidBone" || (n.size() == 2 && n[0] == 'C' && n[1] >= '1' && n[1] <= '7')) {
    return RigJointId::Cervical;
  }
  if (n == "Head" || n == "UpperDentition16" || n == "UpperToothRoots16" || n == "UpperAlveolarProcess16" ||
      n == "PermanentDentition32" || starts_with(n, "StyloidProcess") ||
      n == "FrontalBone" || starts_with(n, "Parietal_") || starts_with(n, "Temporal_") ||
      n == "OccipitalBone" || n == "SphenoidBone" || n == "EthmoidBone" ||
      starts_with(n, "Maxilla_") || starts_with(n, "Zygomatic_") || starts_with(n, "Nasal_") ||
      n == "NasalBones" || starts_with(n, "Lacrimal_") || starts_with(n, "Palatine_") ||
      starts_with(n, "InferiorNasalConcha_") || n == "VomerBone" ||
      starts_with(n, "Malleus_") || starts_with(n, "Incus_") || starts_with(n, "Stapes_")) {
    return RigJointId::Cranium;
  }
  if (n == "Jaw" || n == "LowerDentition16" || n == "LowerToothRoots16" || n == "LowerAlveolarProcess16") {
    return RigJointId::Mandible;
  }
  if (n == "Clavicula_L" || n == "Scapula_L" || n == "LabrumGlenoidale_L") return RigJointId::ShoulderL;
  if (n == "Clavicula_R" || n == "Scapula_R" || n == "LabrumGlenoidale_R") return RigJointId::ShoulderR;
  if (starts_with(n, "Humerus_L")) return RigJointId::UpperArmL;
  if (starts_with(n, "Humerus_R")) return RigJointId::UpperArmR;
  if (starts_with(n, "Radius_L") || starts_with(n, "Ulna_L")) return RigJointId::ForearmL;
  if (starts_with(n, "Radius_R") || starts_with(n, "Ulna_R")) return RigJointId::ForearmR;
  if (starts_with(n, "Hand")) return ends_with(n, "_L") ? RigJointId::HandL : RigJointId::HandR;
  if (starts_with(n, "Femur_L") || n == "Patella_L" || starts_with(n, "OsteosarcomaFemur_L")) return RigJointId::ThighL;
  if (starts_with(n, "Femur_R") || n == "Patella_R" || starts_with(n, "OsteosarcomaFemur_R") ||
      starts_with(n, "OsteolyticFemur_R") || starts_with(n, "OsteophyteFemur_R")) return RigJointId::ThighR;
  if (starts_with(n, "Tibia_L") || starts_with(n, "Fibula_L") || n == "KneeMenisci_L" ||
      starts_with(n, "OsteosarcomaTibia_L")) return RigJointId::LowerLegL;
  if (starts_with(n, "Tibia_R") || starts_with(n, "Fibula_R") || n == "KneeMenisci_R" ||
      starts_with(n, "OsteosarcomaTibia_R") ||
      starts_with(n, "OsteolyticTibia_R") || starts_with(n, "OsteophyteTibia_R")) return RigJointId::LowerLegR;
  if (starts_with(n, "SyndesmophyteLumbar") || starts_with(n, "L5Sacralization")) return RigJointId::Lumbar;
  if (starts_with(n, "SyndesmophyteThoracic")) return RigJointId::Thorax;
  if (starts_with(n, "CervicalRibC7")) return RigJointId::Cervical;
  if (starts_with(n, "OsteolyticCranium") || starts_with(n, "CranialOsteoma") ||
      starts_with(n, "DentalPlaque_Upper") || starts_with(n, "DentalCalculus_Upper") ||
      starts_with(n, "DentalCaries_Upper") || starts_with(n, "DentalPus_Upper") ||
      starts_with(n, "DentalFilling_Upper") || starts_with(n, "DentalCrown_Upper") ||
      starts_with(n, "DentalBridge_Upper") || starts_with(n, "DentalImplant_Upper") ||
      starts_with(n, "DentalEndo_Upper") || starts_with(n, "DentalStain_Upper") ||
      starts_with(n, "DentalWearDentin_Upper")) return RigJointId::Cranium;
  if (starts_with(n, "DentalPlaque_Lower") || starts_with(n, "DentalCalculus_Lower") ||
      starts_with(n, "DentalCaries_Lower") || starts_with(n, "DentalCaries_Periapical") ||
      starts_with(n, "DentalPus_Lower") || starts_with(n, "DentalFilling_Lower") ||
      starts_with(n, "DentalCrown_Lower") || starts_with(n, "DentalBridge_Lower") ||
      starts_with(n, "DentalImplant_Lower") || starts_with(n, "DentalEndo_Lower") ||
      starts_with(n, "DentalStain_Lower") || starts_with(n, "DentalWearDentin_Lower")) return RigJointId::Mandible;
  if (starts_with(n, "OsteolyticPelvis") || starts_with(n, "OsteophyteAcetabulum") ||
      starts_with(n, "ChondrosarcomaPelvis")) return RigJointId::PelvisRoot;
  if (starts_with(n, "EwingSarcomaFemur") || starts_with(n, "OsteochondromaFemur")) {
    return ends_with(n, "_L") ? RigJointId::ThighL : RigJointId::ThighR;
  }
  if (starts_with(n, "PolydactylyHand")) return ends_with(n, "_L") ? RigJointId::HandL : RigJointId::HandR;
  if (starts_with(n, "HalluxBunion")) return ends_with(n, "_L") ? RigJointId::FootL : RigJointId::FootR;
  if (starts_with(n, "Foot") || starts_with(n, "Cal_") || starts_with(n, "Tal_") ||
      starts_with(n, "Nav_") || starts_with(n, "Cub_") || starts_with(n, "MedCun_") ||
      starts_with(n, "InterCun_") || starts_with(n, "LatCun_")) {
    return ends_with(n, "_L") ? RigJointId::FootL : RigJointId::FootR;
  }
  return RigJointId::Thorax;
}

SkeletonRig extract_ct_skeleton_rig(const ProceduralSkeleton& skel) noexcept {
  SkeletonRig rig{};

  static constexpr struct InitSpec {
    RigJointId id;
    int parent;
    const char* name;
    std::array<float, 3> rom_min;
    std::array<float, 3> rom_max;
  } kSpec[kRigJointCount] = {
      {RigJointId::PelvisRoot, -1, "PelvisRoot",  {-180.f, -180.f, -180.f}, {180.f, 180.f, 180.f}},
      {RigJointId::Lumbar,      0, "Lumbar",      {-25.f, -20.f, -25.f},    { 50.f,  20.f,  25.f}},
      {RigJointId::Thorax,      1, "Thorax",      {-20.f, -35.f, -25.f},    { 35.f,  35.f,  25.f}},
      {RigJointId::Cervical,    2, "Cervical",    {-40.f, -45.f, -35.f},    { 45.f,  45.f,  35.f}},
      {RigJointId::Cranium,     3, "Cranium",     {-25.f, -40.f, -18.f},    { 25.f,  40.f,  18.f}},
      {RigJointId::Mandible,    4, "MandibleTMJ", {  0.f,  -8.f,  -5.f},    { 38.f,   8.f,   5.f}},
      {RigJointId::ShoulderL,   2, "ShoulderL",   {-15.f, -20.f, -12.f},    { 15.f,  20.f,  28.f}},
      {RigJointId::ShoulderR,   2, "ShoulderR",   {-15.f, -20.f, -28.f},    { 15.f,  20.f,  12.f}},
      {RigJointId::UpperArmL,   6, "UpperArmL",   {-165.f, -70.f, -10.f},   { 50.f,  85.f, 165.f}},
      {RigJointId::UpperArmR,   7, "UpperArmR",   {-165.f, -85.f, -165.f},  { 50.f,  70.f,  10.f}},
      {RigJointId::ForearmL,    8, "ForearmL",    {-145.f, -85.f,  -8.f},   {  0.f,  85.f,   8.f}},
      {RigJointId::ForearmR,    9, "ForearmR",    {-145.f, -85.f,  -8.f},   {  0.f,  85.f,   8.f}},
      {RigJointId::HandL,      10, "HandL",       {-75.f, -20.f, -30.f},    { 70.f,  20.f,  25.f}},
      {RigJointId::HandR,      11, "HandR",       {-75.f, -20.f, -25.f},    { 70.f,  20.f,  30.f}},
      {RigJointId::ThighL,      0, "ThighL",      {-130.f, -45.f, -18.f},   { 25.f,  45.f,  60.f}},
      {RigJointId::ThighR,      0, "ThighR",      {-130.f, -45.f, -60.f},   { 25.f,  45.f,  18.f}},
      {RigJointId::LowerLegL,  14, "LowerLegL",   {  0.f, -15.f,  -4.f},    {145.f,  15.f,   4.f}},
      {RigJointId::LowerLegR,  15, "LowerLegR",   {  0.f, -15.f,  -4.f},    {145.f,  15.f,   4.f}},
      {RigJointId::FootL,      16, "FootL",       {-25.f, -20.f, -25.f},    { 50.f,  20.f,  25.f}},
      {RigJointId::FootR,      17, "FootR",       {-25.f, -20.f, -25.f},    { 50.f,  20.f,  25.f}},
  };

  for (uint32_t i = 0; i < kRigJointCount; ++i) {
    rig.joints[i].id = kSpec[i].id;
    rig.joints[i].parent = kSpec[i].parent;
    rig.joints[i].name = kSpec[i].name;
    rig.joints[i].rom_min_deg = kSpec[i].rom_min;
    rig.joints[i].rom_max_deg = kSpec[i].rom_max;
  }

  std::unordered_map<std::string, const ProceduralBoneMesh*> m;
  m.reserve(skel.parts.size());
  for (const auto& p : skel.parts) m.emplace(p.name, &p);
  auto get = [&](const char* name) -> const ProceduralBoneMesh* {
    auto it = m.find(name);
    return (it != m.end()) ? it->second : nullptr;
  };

  // Extract exact 3D anatomical joint pivots from the live CT bones in parallel (bit-exact disjoint slots).
  bs::parallel_for(0u, 15u, [&](size_t job) {
    switch (job) {
      case 0u: {
        const auto b_pl = mesh_bbox(get("Pelvis_L")), b_pr = mesh_bbox(get("Pelvis_R"));
        if (b_pl.valid && b_pr.valid)
          rig.joints[0].pivot = {0.5f * (b_pl.cx + b_pr.cx), 0.5f * (b_pl.cy + b_pr.cy), 0.5f * (b_pl.cz + b_pr.cz)};
        break;
      }
      case 1u: if (const auto* l5 = get("L5")) rig.joints[1].pivot = end_centroid(l5, false, 0.25f); break;
      case 2u: if (const auto* t12 = get("T12")) rig.joints[2].pivot = end_centroid(t12, false, 0.25f); break;
      case 3u: if (const auto* c7 = get("C7")) rig.joints[3].pivot = end_centroid(c7, false, 0.25f); break;
      case 4u: if (const auto* c1 = get("C1")) { const auto bc1 = mesh_bbox(c1); rig.joints[4].pivot = {bc1.cx, bc1.maxy, bc1.cz}; } break;
      case 5u: if (const auto* jaw = get("Jaw")) {
        // Bilateral TMJ condyle hinge axis sits at the posterosuperior apex of Mandible!
        const auto bj = mesh_bbox(jaw); rig.joints[5].pivot = {bj.cx, bj.maxy - 0.008f, bj.minz + 0.012f};
      } break;
      case 6u: if (const auto* st = get("Sternum")) {
        const auto bs = mesh_bbox(st);
        rig.joints[6].pivot = {bs.cx + 0.018f, bs.maxy - 0.008f, bs.cz};
        rig.joints[7].pivot = {bs.cx - 0.018f, bs.maxy - 0.008f, bs.cz};
      } break;
      case 7u: if (const auto* hl = get("Humerus_L")) {
        rig.joints[8].pivot = end_centroid(hl, true, 0.14f); rig.joints[10].pivot = end_centroid(hl, false, 0.10f);
      } break;
      case 8u: if (const auto* hr = get("Humerus_R")) {
        rig.joints[9].pivot = end_centroid(hr, true, 0.14f); rig.joints[11].pivot = end_centroid(hr, false, 0.10f);
      } break;
      case 9u: if (const auto* rl = get("Radius_L")) rig.joints[12].pivot = end_centroid(rl, false, 0.10f); break;
      case 10u: if (const auto* rr = get("Radius_R")) rig.joints[13].pivot = end_centroid(rr, false, 0.10f); break;
      case 11u: if (const auto* fl = get("Femur_L")) {
        // Hip joint centers = exact medial femoral head sphere centers (L: medial is -X -> +1 bias; R: medial is +X -> -1 bias)
        rig.joints[14].pivot = end_centroid(fl, true, 0.14f, 1.0f); rig.joints[16].pivot = end_centroid(fl, false, 0.09f);
      } break;
      case 12u: if (const auto* fr = get("Femur_R")) {
        rig.joints[15].pivot = end_centroid(fr, true, 0.14f, -1.0f); rig.joints[17].pivot = end_centroid(fr, false, 0.09f);
      } break;
      case 13u: if (const auto* tl = get("Tibia_L")) rig.joints[18].pivot = end_centroid(tl, false, 0.08f); break;
      case 14u: if (const auto* tr = get("Tibia_R")) rig.joints[19].pivot = end_centroid(tr, false, 0.08f); break;
      default: break;
    }
  }, 1u);

  return rig;
}

void smooth_body_skin_weights(ProceduralSkeleton& skel, const SkeletonRig& rig);

void assign_skeleton_joint_ids(ProceduralSkeleton& skel, const SkeletonRig& rig) {
  const float y_thorax = rig.joints[static_cast<size_t>(RigJointId::Thorax)].pivot[1];
  const float y_cerv = rig.joints[static_cast<size_t>(RigJointId::Cervical)].pivot[1];

  bs::parallel_for_range(0u, skel.parts.size(), [&](size_t pb, size_t pe) {
    for (size_t pi = pb; pi < pe; ++pi) {
      auto& p = skel.parts[pi];
      const size_t nv = p.positions.size() / 3u;
      // Preserve exact per-vertex joint IDs already baked on ALL soft-tissue, skin, face, eye, hair,
      // neural, visceral & clothing meshes (critical so posed kinematics move skin/face/eyes/hair/clothing 1:1 with bones!)
      if ((starts_with(p.name, "Ligaments_") || starts_with(p.name, "Muscles_") ||
           starts_with(p.name, "Body_") || starts_with(p.name, "Nerves_") ||
           starts_with(p.name, "Vascular_") || starts_with(p.name, "Lymph_") ||
           starts_with(p.name, "Fascia_") || starts_with(p.name, "Adipose_") ||
           starts_with(p.name, "Skin_") || starts_with(p.name, "Eyes_") ||
           starts_with(p.name, "Hair_") || starts_with(p.name, "Oral_") ||
           starts_with(p.name, "Lacrimal_") || starts_with(p.name, "Auricle_") ||
           starts_with(p.name, "Nasal_") || starts_with(p.name, "Pharynx_") ||
           starts_with(p.name, "Larynx_") ||
           starts_with(p.name, "Clothing_") || starts_with(p.name, "Props_") ||
           starts_with(p.name, "Gear_") || starts_with(p.name, "Organ_")) &&
          p.vertex_joint_id.size() == nv) {
        continue;
      }
      p.vertex_joint_id.resize(nv);
      if (p.name == "IntervertebralDiscs23") {
        // Assign each intervertebral disc vertex cleanly to Lumbar, Thorax, or Cervical by Y elevation!
        bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
          for (size_t i = vb; i < ve; ++i) {
            const float y = p.positions[i * 3u + 1u];
            if (y >= y_cerv) p.vertex_joint_id[i] = static_cast<uint8_t>(RigJointId::Cervical);
            else if (y >= y_thorax) p.vertex_joint_id[i] = static_cast<uint8_t>(RigJointId::Thorax);
            else p.vertex_joint_id[i] = static_cast<uint8_t>(RigJointId::Lumbar);
          }
        }, 1024u);
      } else {
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(p.name));
        bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
          std::fill(p.vertex_joint_id.begin() + static_cast<std::ptrdiff_t>(vb),
                    p.vertex_joint_id.begin() + static_cast<std::ptrdiff_t>(ve), jid);
        }, 4096u);
      }
    }
  }, 1u);
  smooth_body_skin_weights(skel, rig);
}

namespace {

constexpr float kRigPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kRigPi / 180.0f;

struct Mat4f {
  std::array<float, 16> m{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
};

Mat4f mul4(const Mat4f& a, const Mat4f& b) noexcept {
  Mat4f o{};
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) s += a.m[static_cast<size_t>(k * 4 + r)] * b.m[static_cast<size_t>(c * 4 + k)];
      o.m[static_cast<size_t>(c * 4 + r)] = s;
    }
  }
  return o;
}

Mat4f trans4(float x, float y, float z) noexcept {
  Mat4f o{};
  o.m[12] = x; o.m[13] = y; o.m[14] = z;
  return o;
}

Mat4f euler_xyz4(float rx_deg, float ry_deg, float rz_deg) noexcept {
  const float x = rx_deg * kDeg2Rad, y = ry_deg * kDeg2Rad, z = rz_deg * kDeg2Rad;
  const float cx = std::cos(x), sx = std::sin(x);
  const float cy = std::cos(y), sy = std::sin(y);
  const float cz = std::cos(z), sz = std::sin(z);
  Mat4f mx{}; mx.m[5] = cx; mx.m[6] = sx; mx.m[9] = -sx; mx.m[10] = cx;
  Mat4f my{}; my.m[0] = cy; my.m[2] = -sy; my.m[8] = sy; my.m[10] = cy;
  Mat4f mz{}; mz.m[0] = cz; mz.m[1] = sz; mz.m[4] = -sz; mz.m[5] = cz;
  return mul4(mz, mul4(my, mx));
}

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  V3 operator+(const V3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

float dot3f(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
float len3f(const V3& a) noexcept { return std::sqrt(dot3f(a, a)); }

V3 cross3f(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

V3 norm3f(const V3& a) noexcept {
  const float l = len3f(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{1.0f, 0.0f, 0.0f};
}

V3 xform_pt(const Mat4f& m, const std::array<float, 3>& p) noexcept {
  return {
      m.m[0] * p[0] + m.m[4] * p[1] + m.m[8] * p[2] + m.m[12],
      m.m[1] * p[0] + m.m[5] * p[1] + m.m[9] * p[2] + m.m[13],
      m.m[2] * p[0] + m.m[6] * p[1] + m.m[10] * p[2] + m.m[14],
  };
}

V3 xform_dir(const Mat4f& m, const V3& d) noexcept {
  return {
      m.m[0] * d.x + m.m[4] * d.y + m.m[8] * d.z,
      m.m[1] * d.x + m.m[5] * d.y + m.m[9] * d.z,
      m.m[2] * d.x + m.m[6] * d.y + m.m[10] * d.z,
  };
}

/// Exact closest-point distance between 3D line segments [p0,p1] and [q0,q1] (Ericson Real-Time Collision Detection).
struct SegDistResult {
  float dist = 1e9f;
  V3 p_a{};
  V3 p_b{};
};

SegDistResult segment_segment_dist(const V3& p0, const V3& p1, const V3& q0, const V3& q1) noexcept {
  const V3 d1 = p1 - p0;
  const V3 d2 = q1 - q0;
  const V3 r = p0 - q0;
  const float a = dot3f(d1, d1);
  const float e = dot3f(d2, d2);
  const float f = dot3f(d2, r);
  float s = 0.0f, t = 0.0f;
  if (a <= 1e-10f && e <= 1e-10f) {
    return {len3f(p0 - q0), p0, q0};
  }
  if (a <= 1e-10f) {
    t = std::clamp(f / e, 0.0f, 1.0f);
  } else {
    const float c = dot3f(d1, r);
    if (e <= 1e-10f) {
      s = std::clamp(-c / a, 0.0f, 1.0f);
    } else {
      const float b = dot3f(d1, d2);
      const float denom = a * e - b * b;
      s = (denom > 1e-10f) ? std::clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
      t = (b * s + f) / e;
      if (t < 0.0f) {
        t = 0.0f;
        s = std::clamp(-c / a, 0.0f, 1.0f);
      } else if (t > 1.0f) {
        t = 1.0f;
        s = std::clamp((b - c) / a, 0.0f, 1.0f);
      }
    }
  }
  const V3 ca = p0 + d1 * s;
  const V3 cb = q0 + d2 * t;
  return {len3f(ca - cb), ca, cb};
}

}  // namespace

RigCollisionReport resolve_rig_self_collisions(
    const SkeletonRig& rig,
    std::array<std::array<float, 3>, kRigJointCount>& e,
    const std::array<float, 3>& root_rot_deg) noexcept {
  RigCollisionReport rep{};

  auto eval_fk = [&](std::array<Mat4f, kRigJointCount>& mats, std::array<V3, kRigJointCount>& pw) {
    const auto& p0 = rig.joints[0].pivot;
    mats[0] = mul4(trans4(p0[0], p0[1], p0[2]),
                   mul4(euler_xyz4(root_rot_deg[0] + e[0][0], root_rot_deg[1] + e[0][1], root_rot_deg[2] + e[0][2]),
                        trans4(-p0[0], -p0[1], -p0[2])));
    pw[0] = xform_pt(mats[0], p0);
    for (uint32_t i = 1; i < kRigJointCount; ++i) {
      const auto& j = rig.joints[i];
      const auto& p = j.pivot;
      const Mat4f loc = mul4(trans4(p[0], p[1], p[2]),
                             mul4(euler_xyz4(e[i][0], e[i][1], e[i][2]), trans4(-p[0], -p[1], -p[2])));
      mats[i] = (j.parent >= 0) ? mul4(mats[static_cast<size_t>(j.parent)], loc) : loc;
      pw[i] = xform_pt(mats[i], p);
    }
  };

  std::array<Mat4f, kRigJointCount> mats{};
  std::array<V3, kRigJointCount> pw{};

  for (int iter = 0; iter < 24; ++iter) {
    eval_fk(mats, pw);
    bool any_pen = false;

    // Anatomical bone capsule hitboxes derived directly from live CT joint pivots:
    // 1. Cranium capsule (vault + zygoma + jaw clearance)
    const V3 head_c0 = pw[4] + xform_dir(mats[4], {0.0f, 0.068f, 0.010f});
    const V3 head_c1 = pw[4] + xform_dir(mats[4], {0.0f, 0.128f, 0.008f});
    constexpr float kHeadR = 0.098f;

    // 2. Thorax / Ribcage capsule
    const V3 thx_c0 = pw[1] + xform_dir(mats[2], {0.0f, 0.06f, 0.024f});
    const V3 thx_c1 = pw[3] + xform_dir(mats[2], {0.0f, -0.05f, 0.018f});
    constexpr float kThxR = 0.125f;

    // 3. Pelvis capsule
    const V3 pel_l = pw[0] + xform_dir(mats[0], { 0.085f, 0.02f, 0.015f});
    const V3 pel_r = pw[0] + xform_dir(mats[0], {-0.085f, 0.02f, 0.015f});
    constexpr float kPelR = 0.088f;

    // 4. Left & Right Thigh + Lower Leg capsules
    constexpr float kThighR = 0.056f;
    constexpr float kShinR = 0.044f;

    // 4a. Prevent Thigh-vs-Thigh / Knee-vs-Knee self-penetration
    const auto dd_legs = segment_segment_dist(pw[14], pw[16], pw[15], pw[17]);
    const float pen_legs = (2.0f * kThighR) - dd_legs.dist;
    if (pen_legs > 0.001f) {
      const float push_deg = std::clamp(pen_legs * 180.0f, 0.5f, 12.0f);
      e[14][2] = std::min(rig.joints[14].rom_max_deg[2], e[14][2] + push_deg * 0.5f);
      e[15][2] = std::max(rig.joints[15].rom_min_deg[2], e[15][2] - push_deg * 0.5f);
      rep.deflected_off_legs_midline = true;
      ++rep.contacts_resolved;
      any_pen = true;
    }

    // 4b. Test Left (side=0: joints 8,10,12, sgn=+1) and Right (side=1: joints 9,11,13, sgn=-1) arms
    for (int side = 0; side < 2; ++side) {
      const size_t j_sh = (side == 0) ? 8u : 9u;
      const size_t j_par = static_cast<size_t>(rig.joints[j_sh].parent);
      const size_t j_el = (side == 0) ? 10u : 11u;
      const size_t j_wr = (side == 0) ? 12u : 13u;
      const float sgn = (side == 0) ? 1.0f : -1.0f;  // +X Left, -X Right

      const V3 p_sh = pw[j_sh];
      const V3 p_el = pw[j_el];
      const V3 p_wr = pw[j_wr];
      const V3 p_ht = p_wr + xform_dir(mats[j_wr], {0.0f, -0.145f, 0.0f});
      const V3 z_axis = norm3f(xform_dir(mats[j_par], {0.0f, 0.0f, 1.0f}));
      const V3 x_axis = norm3f(xform_dir(mats[j_sh], {1.0f, 0.0f, 0.0f}));

      struct ArmSeg { V3 a, b; float r; };
      const std::array<ArmSeg, 3> arm_segs = {{
          {p_sh + (p_el - p_sh) * 0.20f, p_el, 0.028f},
          {p_el, p_wr, 0.026f},
          {p_wr, p_ht, 0.032f},
      }};

      // Exact Jacobian-transpose collision projection (works identically when arms hang down, reach forward, or lift overhead!)
      auto resolve_contact = [&](const SegDistResult& d, float pen_m, float gain, bool allow_flex) {
        const V3 raw_n = d.p_a - d.p_b;
        const V3 n_out = (len3f(raw_n) > 1e-5f) ? norm3f(raw_n) : V3{sgn, 0.0f, 0.0f};
        const V3 r_arm = d.p_a - p_sh;
        const V3 v_z = cross3f(z_axis, r_arm);
        const V3 v_x = cross3f(x_axis, r_arm);
        const float jz = dot3f(v_z, n_out);
        const float jx = allow_flex ? dot3f(v_x, n_out) : 0.0f;
        const float denom = std::max(0.012f, jz * jz + jx * jx);
        const float step_scale = (pen_m * gain / denom) * (180.0f / kRigPi);
        const float dz_deg = std::clamp(jz * step_scale, -18.0f, 18.0f);
        const float dx_deg = std::clamp(jx * step_scale, -14.0f, 14.0f);
        // Allow overhead outward deflection even when arm is raised above 90 deg (requires negative Z on Left, positive on Right)
        const float z_lo = std::min(rig.joints[j_sh].rom_min_deg[2], -85.0f);
        const float z_hi = std::max(rig.joints[j_sh].rom_max_deg[2],  85.0f);
        e[j_sh][2] = std::clamp(e[j_sh][2] + dz_deg, z_lo, z_hi);
        if (allow_flex) {
          e[j_sh][0] = std::clamp(e[j_sh][0] + dx_deg,
                                  rig.joints[j_sh].rom_min_deg[0], rig.joints[j_sh].rom_max_deg[0]);
        }
      };

      for (const auto& seg : arm_segs) {
        // Cranium hitbox (prevents raising arms through the skull -> smoothly parts arms around head!)
        const auto dh = segment_segment_dist(seg.a, seg.b, head_c0, head_c1);
        const float pen_h = (seg.r + kHeadR) - dh.dist;
        if (pen_h > 0.001f) {
          resolve_contact(dh, pen_h, 1.10f, false);
          rep.deflected_off_cranium = true;
          ++rep.contacts_resolved;
          any_pen = true;
        }
        // Thorax hitbox
        const auto dt = segment_segment_dist(seg.a, seg.b, thx_c0, thx_c1);
        const float pen_t = (seg.r + kThxR) - dt.dist;
        if (pen_t > 0.001f) {
          resolve_contact(dt, pen_t, 1.05f, false);
          rep.deflected_off_thorax = true;
          ++rep.contacts_resolved;
          any_pen = true;
        }
        // Pelvis hitbox
        const auto dp = segment_segment_dist(seg.a, seg.b, pel_l, pel_r);
        const float pen_p = (seg.r + kPelR) - dp.dist;
        if (pen_p > 0.001f) {
          resolve_contact(dp, pen_p, 1.05f, true);
          rep.deflected_off_thorax = true;
          ++rep.contacts_resolved;
          any_pen = true;
        }
        // Both Thighs & Shins (prevents arms clipping through legs in Ergonomic Squat, Sitting, etc.!)
        const std::array<std::tuple<V3, V3, float>, 4> leg_caps = {{
            {pw[14], pw[16], kThighR}, {pw[15], pw[17], kThighR},
            {pw[16], pw[18], kShinR},  {pw[17], pw[19], kShinR},
        }};
        for (const auto& [la, lb, lr] : leg_caps) {
          const auto dl = segment_segment_dist(seg.a, seg.b, la, lb);
          const float pen_l = (seg.r + lr) - dl.dist;
          if (pen_l > 0.001f) {
            resolve_contact(dl, pen_l, 1.15f, true);
            rep.deflected_off_thigh = true;
            ++rep.contacts_resolved;
            any_pen = true;
          }
        }
      }
      (void)j_el;
    }
    if (!any_pen) break;
  }

  // Final post-resolution minimum clearance audit (in mm)
  eval_fk(mats, pw);
  const V3 head_c0 = pw[4] + xform_dir(mats[4], {0.0f, 0.068f, 0.010f});
  const V3 head_c1 = pw[4] + xform_dir(mats[4], {0.0f, 0.128f, 0.008f});
  float min_clr = 1.0f;
  for (int side = 0; side < 2; ++side) {
    const size_t j_sh = (side == 0) ? 8u : 9u;
    const size_t j_el = (side == 0) ? 10u : 11u;
    const size_t j_wr = (side == 0) ? 12u : 13u;
    const V3 p_ht = pw[j_wr] + xform_dir(mats[j_wr], {0.0f, -0.145f, 0.0f});
    const std::array<std::tuple<V3, V3, float>, 3> segs = {{
        {pw[j_sh] + (pw[j_el] - pw[j_sh]) * 0.20f, pw[j_el], 0.028f},
        {pw[j_el], pw[j_wr], 0.026f},
        {pw[j_wr], p_ht, 0.032f},
    }};
    for (const auto& [sa, sb, sr] : segs) {
      min_clr = std::min(min_clr, segment_segment_dist(sa, sb, head_c0, head_c1).dist - (sr + 0.098f));
      min_clr = std::min(min_clr, segment_segment_dist(sa, sb, pw[14], pw[16]).dist - (sr + 0.056f));
      min_clr = std::min(min_clr, segment_segment_dist(sa, sb, pw[15], pw[17]).dist - (sr + 0.056f));
    }
  }
  rep.min_clearance_mm = min_clr * 1000.0f;
  return rep;
}

namespace {

inline float clamp01_rig(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

inline float smooth01_rig(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01_rig((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline int64_t rig_cell_key(int ix, int iy, int iz) noexcept {
  const int64_t kx = static_cast<int64_t>(ix + 100000);
  const int64_t ky = static_cast<int64_t>(iy + 100000);
  const int64_t kz = static_cast<int64_t>(iz + 100000);
  return ((kx & 0x1FFFFFLL) << 42) | ((ky & 0x1FFFFFLL) << 21) | (kz & 0x1FFFFFLL);
}

inline int64_t rig_cell_key_v(const V3& p, float inv_h) noexcept {
  return rig_cell_key(static_cast<int>(std::floor(p.x * inv_h)),
                      static_cast<int>(std::floor(p.y * inv_h)),
                      static_cast<int>(std::floor(p.z * inv_h)));
}

inline uint64_t rig_edge_key(uint32_t a, uint32_t b) noexcept {
  const uint32_t lo = std::min(a, b);
  const uint32_t hi = std::max(a, b);
  return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

void parallel_sort_u64(std::vector<uint64_t>& v) {
  const size_t n = v.size(), nt = bs::default_num_threads();
  if (n < 16384u || nt <= 1u) { std::sort(v.begin(), v.end()); return; }
  const size_t nb = std::min<size_t>(8u, nt);
  std::array<size_t, 9u> cut{};
  for (size_t i = 0u; i <= nb; ++i) cut[i] = (n * i) / nb;
  bs::parallel_for(0u, nb, [&](size_t i) {
    std::sort(v.begin() + static_cast<std::ptrdiff_t>(cut[i]), v.begin() + static_cast<std::ptrdiff_t>(cut[i + 1u]));
  }, 1u);
  std::vector<uint64_t> tmp(n);
  for (size_t step = 1u; step < nb; step *= 2u) {
    const size_t pairs = (nb + step * 2u - 1u) / (step * 2u);
    bs::parallel_for(0u, pairs, [&](size_t p) {
      const size_t i0 = cut[p * step * 2u], i1 = cut[std::min(nb, (p * 2u + 1u) * step)], i2 = cut[std::min(nb, (p * 2u + 2u) * step)];
      const auto b0 = v.begin() + static_cast<std::ptrdiff_t>(i0), b1 = v.begin() + static_cast<std::ptrdiff_t>(i1), b2 = v.begin() + static_cast<std::ptrdiff_t>(i2);
      if (i1 < i2) std::merge(b0, b1, b1, b2, tmp.begin() + static_cast<std::ptrdiff_t>(i0));
      else std::copy(b0, b1, tmp.begin() + static_cast<std::ptrdiff_t>(i0));
    }, 1u);
    v.swap(tmp);
  }
}

inline float rig_joint_l1_diff(
    uint8_t ja0, uint8_t jb0, float wa0,
    uint8_t ja1, uint8_t jb1, float wa1) noexcept {
  std::array<uint8_t, 4u> js{};
  std::array<float, 4u> w0{}, w1{};
  size_t n = 0u;
  auto add = [&](uint8_t j, float w, bool first) {
    if (w <= 1e-5f) return;
    for (size_t q = 0u; q < n; ++q) {
      if (js[q] == j) {
        if (first) w0[q] += w; else w1[q] += w;
        return;
      }
    }
    if (n < 4u) {
      js[n] = j;
      if (first) w0[n] = w; else w1[n] = w;
      ++n;
    }
  };
  add(ja0, clamp01_rig(wa0), true);
  add(jb0, 1.0f - clamp01_rig(wa0), true);
  add(ja1, clamp01_rig(wa1), false);
  add(jb1, 1.0f - clamp01_rig(wa1), false);
  float sum = 0.0f;
  for (size_t q = 0u; q < n; ++q) sum += std::fabs(w0[q] - w1[q]);
  return 0.5f * sum;
}

std::vector<uint8_t> find_open_boundary_verts(const ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  std::vector<uint8_t> open(nv, 0u);
  if (nv == 0u || m.indices.size() < 3u) return open;
  std::vector<uint64_t> edges;
  edges.reserve(m.indices.size());
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t a = m.indices[t], b = m.indices[t + 1u], c = m.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    edges.push_back(rig_edge_key(a, b));
    edges.push_back(rig_edge_key(b, c));
    edges.push_back(rig_edge_key(c, a));
  }
  parallel_sort_u64(edges);
  for (size_t e = 0u; e < edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
    if (e2 - e == 1u) {
      const uint32_t a = static_cast<uint32_t>(edges[e] >> 32u);
      const uint32_t b = static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu);
      if (a < nv) open[a] = 1u;
      if (b < nv) open[b] = 1u;
    }
    e = e2;
  }
  return open;
}

bool mesh_has_lbs(const ProceduralBoneMesh* m) noexcept {
  if (!m) return false;
  const size_t nv = m->positions.size() / 3u;
  return nv >= 64u && m->indices.size() >= 192u &&
         m->vertex_joint_id.size() == nv &&
         m->vertex_joint_id_b.size() == nv &&
         m->vertex_joint_w_a.size() == nv;
}

bool mesh_needs_weight_smoothing(
    const ProceduralBoneMesh* tor,
    const ProceduralBoneMesh* lmb,
    const ProceduralBoneMesh* feet) {
  auto scan_cliffs = [](const ProceduralBoneMesh* m, float thresh) -> bool {
    if (!mesh_has_lbs(m)) return false;
    const size_t nv = m->positions.size() / 3u, nt = m->indices.size() / 3u;
    std::atomic<bool> found{false};
    bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
      for (size_t ti = tb; ti < te && !found.load(std::memory_order_relaxed); ++ti) {
        const size_t t = ti * 3u;
        const uint32_t tri[3] = {m->indices[t], m->indices[t + 1u], m->indices[t + 2u]};
        if (tri[0] >= nv || tri[1] >= nv || tri[2] >= nv) continue;
        for (int e = 0; e < 3; ++e) {
          const uint32_t u = tri[e], v = tri[(e + 1) % 3];
          if (rig_joint_l1_diff(m->vertex_joint_id[u], m->vertex_joint_id_b[u], m->vertex_joint_w_a[u],
                                m->vertex_joint_id[v], m->vertex_joint_id_b[v], m->vertex_joint_w_a[v]) > thresh) {
            found.store(true, std::memory_order_relaxed);
            return;
          }
        }
      }
    }, 512u);
    return found.load(std::memory_order_relaxed);
  };
  return scan_cliffs(tor, 0.42f) || scan_cliffs(lmb, 0.42f) || scan_cliffs(feet, 0.48f);
}

void smooth_envelope_group(
    ProceduralBoneMesh* tor,
    ProceduralBoneMesh* lmb,
    ProceduralBoneMesh* hands,
    ProceduralBoneMesh* feet,
    ProceduralBoneMesh* head,
    const SkeletonRig& rig,
    float hs) {
  if (!mesh_has_lbs(tor) || !mesh_has_lbs(lmb)) return;

  const float y_L5  = rig.joints[1].pivot[1];
  const float y_T12 = rig.joints[2].pivot[1];
  const float y_C7  = rig.joints[3].pivot[1];
  const float y_sh  = 0.5f * (rig.joints[8].pivot[1] + rig.joints[9].pivot[1]);
  const float y_el  = 0.5f * (rig.joints[10].pivot[1] + rig.joints[11].pivot[1]);
  const float y_wr  = 0.5f * (rig.joints[12].pivot[1] + rig.joints[13].pivot[1]);
  const float y_hip = 0.5f * (rig.joints[14].pivot[1] + rig.joints[15].pivot[1]);
  const float y_kn  = 0.5f * (rig.joints[16].pivot[1] + rig.joints[17].pivot[1]);
  const float y_ank = 0.5f * (rig.joints[18].pivot[1] + rig.joints[19].pivot[1]);
  const V3 p_wr_l{rig.joints[12].pivot[0], rig.joints[12].pivot[1], rig.joints[12].pivot[2]};
  const V3 p_wr_r{rig.joints[13].pivot[0], rig.joints[13].pivot[1], rig.joints[13].pivot[2]};
  const V3 p_ank_l{rig.joints[18].pivot[0], rig.joints[18].pivot[1], rig.joints[18].pivot[2]};
  const V3 p_ank_r{rig.joints[19].pivot[0], rig.joints[19].pivot[1], rig.joints[19].pivot[2]};

  // Verify meshes are in rest standing orientation before computing pivot-anchored harmonic fields.
  float tor_ymin = 1e9f, tor_ymax = -1e9f, lmb_ymin = 1e9f;
  for (size_t i = 1u; i < tor->positions.size(); i += 3u) {
    tor_ymin = std::min(tor_ymin, tor->positions[i]);
    tor_ymax = std::max(tor_ymax, tor->positions[i]);
  }
  for (size_t i = 1u; i < lmb->positions.size(); i += 3u) {
    lmb_ymin = std::min(lmb_ymin, lmb->positions[i]);
  }
  if (tor_ymax < y_C7 - 0.08f * hs || tor_ymin > y_hip + 0.12f * hs ||
      (tor_ymax - tor_ymin) < 0.45f * hs || lmb_ymin > y_kn) {
    return;
  }

  ProceduralBoneMesh* parts[4] = {tor, lmb, mesh_has_lbs(hands) ? hands : nullptr, mesh_has_lbs(feet) ? feet : nullptr};
  std::array<std::vector<uint32_t>, 4> v_to_node{};
  std::vector<V3> n_pos;
  // Region codes: 0=Torso, 1=ArmL, 2=ArmR, 3=LegL, 4=LegR
  std::vector<uint8_t> n_reg;
  std::vector<uint8_t> n_flags;  // bit0=tor, bit1=lmb, bit2=hand, bit3=foot

  const size_t nv_tor = tor->positions.size() / 3u;
  const size_t nv_lmb = lmb->positions.size() / 3u;
  const size_t nv_hnd = parts[2] ? parts[2]->positions.size() / 3u : 0u;
  const size_t nv_ft  = parts[3] ? parts[3]->positions.size() / 3u : 0u;
  n_pos.reserve(nv_tor + nv_lmb + nv_hnd + nv_ft);
  n_reg.reserve(nv_tor + nv_lmb + nv_hnd + nv_ft);
  n_flags.reserve(nv_tor + nv_lmb + nv_hnd + nv_ft);

  std::vector<uint8_t> open_tor, open_lmb;
  bs::parallel_for(0u, 2u, [&](size_t j) {
    if (j == 0u) open_tor = find_open_boundary_verts(*tor);
    else open_lmb = find_open_boundary_verts(*lmb);
  }, 1u);

  // 1. Insert all Torso vertices and index Torso open-boundary vertices for watertight seam welding.
  v_to_node[0].resize(nv_tor);
  const float cell_seam = 0.0025f * hs, inv_seam = 1.0f / std::max(1e-4f, cell_seam);
  std::unordered_map<int64_t, std::vector<uint32_t>> tor_open_hash;
  tor_open_hash.reserve(512u);
  for (size_t i = 0u; i < nv_tor; ++i) {
    const V3 p{tor->positions[i * 3u], tor->positions[i * 3u + 1u], tor->positions[i * 3u + 2u]};
    const uint32_t nid = static_cast<uint32_t>(n_pos.size());
    v_to_node[0][i] = nid; n_pos.push_back(p); n_reg.push_back(0u); n_flags.push_back(1u);
    if (open_tor[i]) tor_open_hash[rig_cell_key_v(p, inv_seam)].push_back(nid);
  }

  auto classify_limb_reg = [&](uint8_t ja, uint8_t jb, const V3& p) noexcept -> uint8_t {
    auto is_j = [&](uint8_t j) noexcept -> uint8_t {
      if (j == 6u || j == 8u || j == 10u || j == 12u) return 1u;
      if (j == 7u || j == 9u || j == 11u || j == 13u) return 2u;
      if (j == 14u || j == 16u || j == 18u) return 3u;
      if (j == 15u || j == 17u || j == 19u) return 4u;
      return 0u;
    };
    const uint8_t ra = is_j(ja);
    if (ra != 0u) return ra;
    const uint8_t rb = is_j(jb);
    if (rb != 0u) return rb;
    if (p.y > y_hip + 0.08f * hs) return (p.x >= 0.0f) ? 1u : 2u;
    return (p.x >= 0.0f) ? 3u : 4u;
  };

  // 2. Insert Limbs vertices, merging Torso<->Limbs open-boundary seam vertices within 1.0 mm!
  v_to_node[1].resize(nv_lmb);
  const float weld_tl_r2 = (0.0012f * hs) * (0.0012f * hs);
  const float cell_cuff = 0.0040f * hs;
  const float inv_cuff = 1.0f / std::max(1e-4f, cell_cuff);
  std::unordered_map<int64_t, std::vector<uint32_t>> lmb_wrist_hash;
  std::unordered_map<int64_t, std::vector<uint32_t>> lmb_ankle_hash;
  lmb_wrist_hash.reserve(256u);
  lmb_ankle_hash.reserve(256u);

  std::vector<uint8_t> lmb_reg(nv_lmb, 0u);
  std::vector<uint32_t> lmb_merged(nv_lmb, UINT32_MAX);
  bs::parallel_for_range(0u, nv_lmb, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const V3 p{lmb->positions[i * 3u], lmb->positions[i * 3u + 1u], lmb->positions[i * 3u + 2u]};
      lmb_reg[i] = classify_limb_reg(lmb->vertex_joint_id[i], lmb->vertex_joint_id_b[i], p);
      if (!open_lmb[i]) continue;
      const int cx = static_cast<int>(std::floor(p.x * inv_seam)), cy = static_cast<int>(std::floor(p.y * inv_seam)), cz = static_cast<int>(std::floor(p.z * inv_seam));
      float best_d2 = weld_tl_r2; uint32_t merged = UINT32_MAX;
      for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const auto it = tor_open_hash.find(rig_cell_key(cx + dx, cy + dy, cz + dz));
            if (it == tor_open_hash.end()) continue;
            for (uint32_t tn : it->second) {
              const V3 d = n_pos[tn] - p; const float d2 = dot3f(d, d);
              if (d2 < best_d2) { best_d2 = d2; merged = tn; }
            }
          }
      lmb_merged[i] = merged;
    }
  }, 256u);
  for (size_t i = 0u; i < nv_lmb; ++i) {
    const V3 p{lmb->positions[i * 3u], lmb->positions[i * 3u + 1u], lmb->positions[i * 3u + 2u]};
    const uint8_t reg = lmb_reg[i]; uint32_t nid = lmb_merged[i];
    if (nid == UINT32_MAX) { nid = static_cast<uint32_t>(n_pos.size()); n_pos.push_back(p); n_reg.push_back(reg); n_flags.push_back(2u); }
    else { n_flags[nid] |= 2u; }
    v_to_node[1][i] = nid;
    if (open_lmb[i] && lmb_merged[i] == UINT32_MAX) {
      const int64_t ck = rig_cell_key_v(p, inv_cuff);
      if ((reg == 1u || reg == 2u) && p.y < y_el - 0.06f * hs) lmb_wrist_hash[ck].push_back(nid);
      else if ((reg == 3u || reg == 4u) && p.y < y_kn - 0.14f * hs) lmb_ankle_hash[ck].push_back(nid);
    }
  }

  // 3. Insert Hands & Feet, welding their cuff loops directly onto Limbs open wrist/ankle boundaries!
  auto add_extremity = [&](size_t pidx, bool is_hand, const std::unordered_map<int64_t, std::vector<uint32_t>>& cuff_hash) {
    ProceduralBoneMesh* m = parts[pidx];
    if (!m) return;
    const size_t nv = m->positions.size() / 3u;
    v_to_node[pidx].resize(nv);
    const float weld_r2 = (0.0026f * hs) * (0.0026f * hs);
    const uint8_t fbit = is_hand ? 4u : 8u;
    std::vector<uint32_t> ext_merged(nv, UINT32_MAX);
    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
        const uint8_t reg = is_hand ? ((p.x >= 0.0f) ? 1u : 2u) : ((p.x >= 0.0f) ? 3u : 4u);
        const int cx = static_cast<int>(std::floor(p.x * inv_cuff)), cy = static_cast<int>(std::floor(p.y * inv_cuff)), cz = static_cast<int>(std::floor(p.z * inv_cuff));
        float best_d2 = weld_r2; uint32_t merged = UINT32_MAX;
        for (int dz = -1; dz <= 1; ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              const auto it = cuff_hash.find(rig_cell_key(cx + dx, cy + dy, cz + dz));
              if (it == cuff_hash.end()) continue;
              for (uint32_t ln : it->second) {
                if (n_reg[ln] != reg) continue;
                const V3 d = n_pos[ln] - p; const float d2 = dot3f(d, d);
                if (d2 < best_d2) { best_d2 = d2; merged = ln; }
              }
            }
        ext_merged[i] = merged;
      }
    }, 256u);
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      const uint8_t reg = is_hand ? ((p.x >= 0.0f) ? 1u : 2u) : ((p.x >= 0.0f) ? 3u : 4u);
      uint32_t nid = ext_merged[i];
      if (nid == UINT32_MAX) { nid = static_cast<uint32_t>(n_pos.size()); n_pos.push_back(p); n_reg.push_back(reg); n_flags.push_back(fbit); }
      else { n_flags[nid] |= fbit; }
      v_to_node[pidx][i] = nid;
    }
  };
  add_extremity(2u, true, lmb_wrist_hash);
  add_extremity(3u, false, lmb_ankle_hash);

  // 4. Build CSR weighted adjacency graph across the unified body (strictly blocking cross-side edges!).
  const size_t nn = n_pos.size();
  std::vector<uint64_t> raw_edges;
  raw_edges.reserve((tor->indices.size() + lmb->indices.size() +
                     (parts[2] ? parts[2]->indices.size() : 0u) +
                     (parts[3] ? parts[3]->indices.size() : 0u)));
  auto add_edge_safe = [&](uint32_t u, uint32_t v) {
    if (u == v || u >= nn || v >= nn) return;
    const uint8_t ru = n_reg[u], rv = n_reg[v];
    if ((ru == 3u && rv == 4u) || (ru == 4u && rv == 3u)) return;
    if ((ru == 1u && rv == 2u) || (ru == 2u && rv == 1u)) return;
    raw_edges.push_back(rig_edge_key(u, v));
  };
  for (size_t pi = 0u; pi < 4u; ++pi) {
    if (!parts[pi]) continue;
    const auto& idx = parts[pi]->indices;
    const auto& map = v_to_node[pi];
    const size_t nv = map.size();
    for (size_t t = 0u; t + 2u < idx.size(); t += 3u) {
      const uint32_t ia = idx[t], ib = idx[t + 1u], ic = idx[t + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const uint32_t a = map[ia], b = map[ib], c = map[ic];
      add_edge_safe(a, b);
      add_edge_safe(b, c);
      add_edge_safe(c, a);
    }
  }
  parallel_sort_u64(raw_edges);
  raw_edges.erase(std::unique(raw_edges.begin(), raw_edges.end()), raw_edges.end());

  std::vector<uint32_t> deg(nn, 0u);
  for (uint64_t ek : raw_edges) {
    ++deg[static_cast<uint32_t>(ek >> 32u)];
    ++deg[static_cast<uint32_t>(ek & 0xFFFFFFFFu)];
  }
  std::vector<uint32_t> row_off(nn + 1u, 0u);
  for (size_t i = 0u; i < nn; ++i) row_off[i + 1u] = row_off[i] + deg[i];
  std::vector<uint32_t> col_idx(row_off[nn]);
  std::vector<float> col_w(row_off[nn]);
  std::vector<float> inv_wsum(nn, 0.0f);
  std::vector<uint32_t> cur = row_off;
  const float eps_l = 0.005f * hs;
  std::vector<float> edge_w(raw_edges.size());
  bs::parallel_for_range(0u, raw_edges.size(), [&](size_t eb, size_t ee) {
    for (size_t k = eb; k < ee; ++k) {
      const uint32_t u = static_cast<uint32_t>(raw_edges[k] >> 32u), v = static_cast<uint32_t>(raw_edges[k] & 0xFFFFFFFFu);
      edge_w[k] = 1.0f / (len3f(n_pos[u] - n_pos[v]) + eps_l);
    }
  }, 1024u);
  for (size_t k = 0u; k < raw_edges.size(); ++k) {
    const uint32_t u = static_cast<uint32_t>(raw_edges[k] >> 32u), v = static_cast<uint32_t>(raw_edges[k] & 0xFFFFFFFFu);
    const float w = edge_w[k];
    const uint32_t pu = cur[u]++; col_idx[pu] = v; col_w[pu] = w; inv_wsum[u] += w;
    const uint32_t pv = cur[v]++; col_idx[pv] = u; col_w[pv] = w; inv_wsum[v] += w;
  }
  bs::parallel_for_range(0u, nn, [&](size_t ib, size_t ie) {
    for (size_t i = ib; i < ie; ++i) inv_wsum[i] = (inv_wsum[i] > 1e-10f) ? (1.0f / inv_wsum[i]) : 0.0f;
  }, 2048u);

  // Fast in-place Gauss-Seidel harmonic solver (strictly bounded [0, 1] by maximum principle!).
  auto solve_harmonic = [&](const std::vector<uint8_t>& pin_state, int iters) -> std::vector<float> {
    std::vector<float> f(nn, 0.5f);
    std::vector<uint32_t> free_nodes;
    free_nodes.reserve(nn / 4u);
    for (size_t i = 0u; i < nn; ++i) {
      if (pin_state[i] == 1u) f[i] = 0.0f;
      else if (pin_state[i] == 2u) f[i] = 1.0f;
      else if (inv_wsum[i] > 0.0f) free_nodes.push_back(static_cast<uint32_t>(i));
    }
    for (int it = 0; it < iters; ++it) {
      for (uint32_t u : free_nodes) {
        float acc = 0.0f;
        const uint32_t b = row_off[u], e = row_off[u + 1u];
        for (uint32_t k = b; k < e; ++k) acc += col_w[k] * f[col_idx[k]];
        f[u] = acc * inv_wsum[u];
      }
    }
    for (float& v : f) v = clamp01_rig(v);
    return f;
  };

  // 5. Solve strictly non-overlapping harmonic fields for Shoulders, Neck, Hips, Wrists & Ankles in parallel!
  const float x_sh_abs = 0.5f * (std::fabs(rig.joints[8].pivot[0]) + std::fabs(rig.joints[9].pivot[0]));
  const float z_sh = 0.5f * (rig.joints[8].pivot[2] + rig.joints[9].pivot[2]);
  const float z_hip = 0.5f * (rig.joints[14].pivot[2] + rig.joints[15].pivot[2]);
  auto build_arm_field = [&](float sgn, uint8_t arm_reg) {
    std::vector<uint8_t> pin(nn, 0u);  // 0=free, 1=pin0, 2=pin1
    for (size_t i = 0u; i < nn; ++i) {
      const V3& p = n_pos[i]; const uint8_t r = n_reg[i]; const bool is_seam = ((n_flags[i] & 3u) == 3u);
      if (!is_seam && r == arm_reg) {
        const float lat01 = smooth01_rig(x_sh_abs - 0.015f * hs, x_sh_abs + 0.025f * hs, std::fabs(p.x));
        if (p.y < y_sh - (0.068f + 0.032f * lat01) * hs) pin[i] = 2u;
      } else if (r != arm_reg && r != 0u) {
        pin[i] = 1u;
      } else if (r == 0u && !is_seam) {
        if (p.x * sgn < 0.088f * hs || p.y < y_sh - 0.165f * hs ||
            (p.z > z_sh + 0.030f * hs && p.y < y_sh - 0.045f * hs) ||
            (p.y > y_C7 + 0.005f * hs && std::fabs(p.x) < 0.118f * hs)) pin[i] = 1u;
      }
    }
    return solve_harmonic(pin, 80);
  };
  auto build_hip_field = [&](float sgn, uint8_t leg_reg) {
    std::vector<uint8_t> pin(nn, 0u);
    for (size_t i = 0u; i < nn; ++i) {
      const V3& p = n_pos[i]; const uint8_t r = n_reg[i]; const bool is_seam = ((n_flags[i] & 3u) == 3u);
      if (r != leg_reg && r != 0u) { pin[i] = 1u; continue; }
      const float xs = p.x * sgn;
      const float post01 = smooth01_rig(z_hip + 0.025f * hs, z_hip - 0.055f * hs, p.z);
      const float lat01 = smooth01_rig(0.030f * hs, 0.145f * hs, xs);
      const float y_pel = y_L5 - (0.008f + 0.024f * (1.0f - post01)) * hs;
      const float y_th = y_hip - ((0.145f - 0.090f * lat01) + 0.025f * post01 * (0.4f + 0.6f * lat01)) * hs;
      if (!is_seam && ((r == 0u && (xs < 0.015f * hs || p.y > y_pel)) ||
                       (r == leg_reg && xs < 0.008f * hs && p.y > y_hip - 0.118f * hs))) pin[i] = 1u;
      else if (!is_seam && ((r == leg_reg && p.y < y_th) || (r == 0u && xs > 0.055f * hs && p.y < y_th - 0.010f * hs))) pin[i] = 2u;
    }
    return solve_harmonic(pin, 85);
  };
  auto build_ankle_field = [&](uint8_t leg_reg, const V3& p_ank) {
    std::vector<uint8_t> pin(nn, 0u);
    for (size_t i = 0u; i < nn; ++i) {
      const V3& p = n_pos[i];
      if (n_reg[i] != leg_reg) { pin[i] = 1u; continue; }
      const bool has_lmb = ((n_flags[i] & 2u) != 0u), has_ft = ((n_flags[i] & 8u) != 0u);
      if (has_lmb && !has_ft && p.y > y_ank + 0.072f * hs) pin[i] = 1u;
      else if (has_ft && !has_lmb && p.y < y_ank + 0.014f * hs &&
               (p.y < y_ank - 0.024f * hs || p.z > p_ank.z + 0.048f * hs || len3f(p - p_ank) > 0.072f * hs)) pin[i] = 2u;
    }
    return solve_harmonic(pin, 65);
  };
  auto build_wrist_field = [&](uint8_t arm_reg, const V3& p_wr) {
    std::vector<uint8_t> pin(nn, 0u);
    for (size_t i = 0u; i < nn; ++i) {
      const V3& p = n_pos[i];
      if (n_reg[i] != arm_reg) { pin[i] = 1u; continue; }
      const bool has_lmb = ((n_flags[i] & 2u) != 0u), has_hnd = ((n_flags[i] & 4u) != 0u);
      if (has_lmb && !has_hnd && p.y > y_wr + 0.058f * hs) pin[i] = 1u;
      else if (has_hnd && !has_lmb && p.y < y_wr + 0.008f * hs &&
               (p.y < y_wr - 0.030f * hs || len3f(p - p_wr) > 0.052f * hs)) pin[i] = 2u;
    }
    return solve_harmonic(pin, 65);
  };
  std::vector<float> u_armL, u_armR, u_hipL, u_hipR, u_footL, u_footR, u_handL, u_handR;
  bs::parallel_for(0u, 8u, [&](size_t job) {
    if (job == 0u) u_armL = build_arm_field( 1.0f, 1u);
    else if (job == 1u) u_armR = build_arm_field(-1.0f, 2u);
    else if (job == 2u) u_hipL = build_hip_field( 1.0f, 3u);
    else if (job == 3u) u_hipR = build_hip_field(-1.0f, 4u);
    else if (job == 4u && parts[3]) u_footL = build_ankle_field(3u, p_ank_l);
    else if (job == 5u && parts[3]) u_footR = build_ankle_field(4u, p_ank_r);
    else if (job == 6u && parts[2]) u_handL = build_wrist_field(1u, p_wr_l);
    else if (job == 7u && parts[2]) u_handR = build_wrist_field(2u, p_wr_r);
  }, 1u);

  std::vector<uint8_t> pin_neck(nn, 0u);
  bs::parallel_for_range(0u, nn, [&](size_t ib, size_t ie) {
    for (size_t i = ib; i < ie; ++i) {
      const V3& p = n_pos[i];
      if (n_reg[i] != 0u || p.y < y_C7 - 0.055f * hs || u_armL[i] > 0.005f || u_armR[i] > 0.005f) pin_neck[i] = 1u;
      else if (p.y > y_C7 + 0.045f * hs && std::fabs(p.x) < 0.072f * hs) pin_neck[i] = 2u;
    }
  }, 1024u);
  const std::vector<float> u_neck = solve_harmonic(pin_neck, 70);

  // 6. Map smooth harmonic fields onto strictly continuous 2-bone serial chains (zero triple points!).
  std::vector<uint8_t> out_ja(nn, 0u), out_jb(nn, 0u);
  std::vector<float> out_wa(nn, 1.0f);
  bs::parallel_for_range(0u, nn, [&](size_t ib, size_t ie) {
    for (size_t i = ib; i < ie; ++i) {
      const V3& p = n_pos[i];
      const uint8_t r = n_reg[i];
      if (u_armL[i] > 1e-4f && (r == 0u || (r == 1u && p.y > y_el + 0.075f * hs))) {
        const float u = u_armL[i];
        if (u <= 0.28f) { out_ja[i] = 2u; out_jb[i] = 6u; out_wa[i] = 1.0f - smooth01_rig(0.0f, 0.28f, u); }
        else { out_ja[i] = 6u; out_jb[i] = 8u; out_wa[i] = 1.0f - smooth01_rig(0.28f, 1.0f, u); }
      } else if (u_armR[i] > 1e-4f && (r == 0u || (r == 2u && p.y > y_el + 0.075f * hs))) {
        const float u = u_armR[i];
        if (u <= 0.28f) { out_ja[i] = 2u; out_jb[i] = 7u; out_wa[i] = 1.0f - smooth01_rig(0.0f, 0.28f, u); }
        else { out_ja[i] = 7u; out_jb[i] = 9u; out_wa[i] = 1.0f - smooth01_rig(0.28f, 1.0f, u); }
      } else if (r == 0u && u_neck[i] > 1e-4f) {
        out_ja[i] = 2u; out_jb[i] = 3u; out_wa[i] = 1.0f - u_neck[i];
      } else if ((r == 0u && u_hipL[i] > 1e-4f) || (r == 3u && p.y > y_kn + 0.085f * hs)) {
        out_ja[i] = 0u; out_jb[i] = 14u; out_wa[i] = 1.0f - u_hipL[i];
      } else if ((r == 0u && u_hipR[i] > 1e-4f) || (r == 4u && p.y > y_kn + 0.085f * hs)) {
        out_ja[i] = 0u; out_jb[i] = 15u; out_wa[i] = 1.0f - u_hipR[i];
      } else if (r == 0u) {
        if (p.y < y_L5 + 0.095f * hs) {
          const float t = clamp01_rig((p.y - (y_L5 - 0.015f * hs)) / std::max(0.02f, 0.110f * hs));
          out_ja[i] = 0u; out_jb[i] = 1u; out_wa[i] = 1.0f - t;
        } else if (p.y < y_T12 + 0.055f * hs) {
          const float t = clamp01_rig((p.y - (y_T12 - 0.045f * hs)) / std::max(0.02f, 0.100f * hs));
          out_ja[i] = 1u; out_jb[i] = 2u; out_wa[i] = 1.0f - t;
        } else { out_ja[i] = 2u; out_jb[i] = 2u; out_wa[i] = 1.0f; }
      } else if (r == 1u || r == 2u) {
        const uint8_t j_ua = (r == 1u) ? 8u : 9u, j_fa = (r == 1u) ? 10u : 11u, j_hd = (r == 1u) ? 12u : 13u;
        if (p.y > y_el - 0.075f * hs) {
          const float t = 1.0f - smooth01_rig(y_el - 0.075f * hs, y_el + 0.075f * hs, p.y);
          out_ja[i] = j_ua; out_jb[i] = j_fa; out_wa[i] = 1.0f - t;
        } else if (parts[2] != nullptr) {
          const float uh = (r == 1u) ? u_handL[i] : u_handR[i];
          out_ja[i] = j_fa; out_jb[i] = j_hd; out_wa[i] = 1.0f - uh;
        } else {
          const float t = 1.0f - smooth01_rig(y_wr - 0.030f * hs, y_wr + 0.055f * hs, p.y);
          out_ja[i] = j_fa; out_jb[i] = j_hd; out_wa[i] = 1.0f - t;
        }
      } else {
        const uint8_t j_th = (r == 3u) ? 14u : 15u, j_ll = (r == 3u) ? 16u : 17u, j_ft = (r == 3u) ? 18u : 19u;
        if (p.y > y_kn - 0.085f * hs) {
          const float t = 1.0f - smooth01_rig(y_kn - 0.085f * hs, y_kn + 0.085f * hs, p.y);
          out_ja[i] = j_th; out_jb[i] = j_ll; out_wa[i] = 1.0f - t;
        } else if (parts[3] != nullptr) {
          const float uf = (r == 3u) ? u_footL[i] : u_footR[i];
          out_ja[i] = j_ll; out_jb[i] = j_ft; out_wa[i] = 1.0f - uf;
        } else {
          const float t = 1.0f - smooth01_rig(y_ank - 0.035f * hs, y_ank + 0.075f * hs, p.y);
          out_ja[i] = j_ll; out_jb[i] = j_ft; out_wa[i] = 1.0f - t;
        }
      }
    }
  }, 1024u);

  for (size_t pi = 0u; pi < 4u; ++pi) {
    if (!parts[pi]) continue;
    auto& m = *parts[pi];
    const auto& map = v_to_node[pi];
    bs::parallel_for_range(0u, map.size(), [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        const uint32_t nid = map[i];
        m.vertex_joint_id[i] = out_ja[nid]; m.vertex_joint_id_b[i] = out_jb[nid]; m.vertex_joint_w_a[i] = out_wa[nid];
      }
    }, 2048u);
  }

  (void)head;
}

/// Geodesic harmonic chin-lock, neck-collar weighting on Skin_HeadFace, and Hair_Scalp under-cap sync:
/// Locks 100% of the chin, mandible, submental floor, lower lip, cheeks & cranium strictly to Cranium(4)
/// while blending the lower neck shaft smoothly to 100% Cervical(3) at the Torso-HeadFace seam (including
/// post-subdivision micro-displaced meshes), and syncs lower-nape Hair_Scalp follicular base-cap vertices
/// 1:1 to Skin_HeadFace so the recessed under-cap never shears out through the neck under axial yaw!
void smooth_head_neck_weights(ProceduralBoneMesh* head, ProceduralBoneMesh* hair, const SkeletonRig& rig, float hs) {
  if (!mesh_has_lbs(head)) return;
  const size_t hnv = head->positions.size() / 3u;
  if (hnv < 64u || head->indices.size() < 96u) return;
  const float y_C7 = rig.joints[3].pivot[1];

  float h_ymin = 1e9f, h_ymax = -1e9f;
  for (size_t i = 0u; i < hnv; ++i) {
    const float y = head->positions[i * 3u + 1u];
    h_ymin = std::min(h_ymin, y); h_ymax = std::max(h_ymax, y);
  }
  // Verify canonical upright rest pose before modifying weights (never touch already-posed heads!).
  if (h_ymin < y_C7 - 0.06f * hs || (h_ymax - h_ymin) < 0.16f * hs) return;

  const auto open_h = find_open_boundary_verts(*head);
  std::vector<uint8_t> neck_col(hnv, 0u);
  float z_cmin = 1e9f, z_cmax = -1e9f, y_cmax = -1e9f;
  size_t ncol_cnt = 0u;
  for (size_t i = 0u; i < hnv; ++i) {
    if (!open_h[i]) continue;
    const float py = head->positions[i * 3u + 1u];
    if (py < h_ymin + 0.085f * hs) {
      const float pz = head->positions[i * 3u + 2u];
      neck_col[i] = 1u; ++ncol_cnt;
      z_cmin = std::min(z_cmin, pz); z_cmax = std::max(z_cmax, pz); y_cmax = std::max(y_cmax, py);
    }
  }
  if (ncol_cnt >= 12u && z_cmax > z_cmin + 0.015f * hs) {
    const float z_cmid = 0.5f * (z_cmin + z_cmax);
    float y_cant = h_ymin;
    bool any_ant = false;
    for (size_t i = 0u; i < hnv; ++i) {
      if (neck_col[i] && head->positions[i * 3u + 2u] > z_cmid) {
        const float py = head->positions[i * 3u + 1u];
        y_cant = any_ant ? std::min(y_cant, py) : py; any_ant = true;
      }
    }

    // Idempotent guard: run if anterior chin carries Cervical(3) OR any Cervical(3)-incident edge has a weight cliff
    // (such as midpoint weight splits introduced by 4x watertight micro-displacement subdivision!).
    bool needs_fix = false;
    for (size_t i = 0u; i < hnv; ++i) {
      if (neck_col[i] || head->positions[i * 3u + 2u] <= z_cmax + 0.004f * hs) continue;
      const uint8_t ja = head->vertex_joint_id[i], jb = head->vertex_joint_id_b[i];
      if ((ja == 3u && head->vertex_joint_w_a[i] > 0.005f) || (jb == 3u && head->vertex_joint_w_a[i] < 0.995f)) {
        needs_fix = true; break;
      }
    }
    for (size_t t = 0u; !needs_fix && t + 2u < head->indices.size(); t += 3u) {
      const uint32_t tri[3] = {head->indices[t], head->indices[t + 1u], head->indices[t + 2u]};
      if (tri[0] >= hnv || tri[1] >= hnv || tri[2] >= hnv) continue;
      for (int e = 0; e < 3; ++e) {
        const uint32_t u = tri[e], v = tri[(e + 1) % 3];
        const uint8_t jau = head->vertex_joint_id[u], jbu = head->vertex_joint_id_b[u];
        const uint8_t jav = head->vertex_joint_id[v], jbv = head->vertex_joint_id_b[v];
        if ((jau == 3u || jbu == 3u || jav == 3u || jbv == 3u) &&
            rig_joint_l1_diff(jau, jbu, head->vertex_joint_w_a[u], jav, jbv, head->vertex_joint_w_a[v]) > 0.28f) {
          needs_fix = true; break;
        }
      }
    }

    if (needs_fix) {
      std::vector<uint8_t> pin(hnv, 0u);
      std::vector<float> uh(hnv, 1.0f);
      bs::parallel_for_range(0u, hnv, [&](size_t ib, size_t ie) {
        for (size_t i = ib; i < ie; ++i) {
          if (neck_col[i]) { pin[i] = 1u; uh[i] = 0.0f; continue; }
          const float py = head->positions[i * 3u + 1u], pz = head->positions[i * 3u + 2u];
          const float y_pin_top = y_cmax + (0.015f + 0.018f * smooth01_rig(z_cmid, z_cmin, pz)) * hs;
          if (pz > z_cmax + 0.003f * hs || py > y_pin_top ||
              (pz > z_cmid + 0.012f * hs && py > y_cant + 0.014f * hs)) {
            pin[i] = 2u;  // 1.0 -> 100% Cranium(4) across entire chin, mandible, submental floor & face!
          } else {
            uh[i] = smooth01_rig(h_ymin, y_pin_top, py);
          }
        }
      }, 1024u);

      std::vector<uint64_t> edges;
      edges.reserve(head->indices.size());
      for (size_t t = 0u; t + 2u < head->indices.size(); t += 3u) {
        const uint32_t a = head->indices[t], b = head->indices[t + 1u], c = head->indices[t + 2u];
        if (a >= hnv || b >= hnv || c >= hnv) continue;
        if (pin[a] != 0u && pin[b] != 0u && pin[c] != 0u) continue;
        edges.push_back(rig_edge_key(a, b)); edges.push_back(rig_edge_key(b, c)); edges.push_back(rig_edge_key(c, a));
      }
      parallel_sort_u64(edges);
      edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

      std::vector<uint32_t> deg(hnv, 0u);
      for (uint64_t ek : edges) { ++deg[static_cast<uint32_t>(ek >> 32u)]; ++deg[static_cast<uint32_t>(ek & 0xFFFFFFFFu)]; }
      std::vector<uint32_t> roff(hnv + 1u, 0u);
      for (size_t i = 0u; i < hnv; ++i) roff[i + 1u] = roff[i] + deg[i];
      std::vector<uint32_t> cidx(roff[hnv]), cur = roff;
      std::vector<float> cw(roff[hnv]), inv_ws(hnv, 0.0f);
      const float eps_l = 0.003f * hs;
      for (uint64_t ek : edges) {
        const uint32_t u = static_cast<uint32_t>(ek >> 32u), v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
        const V3 d{head->positions[u * 3u] - head->positions[v * 3u],
                   head->positions[u * 3u + 1u] - head->positions[v * 3u + 1u],
                   head->positions[u * 3u + 2u] - head->positions[v * 3u + 2u]};
        const float w = 1.0f / (len3f(d) + eps_l);
        const uint32_t pu = cur[u]++; cidx[pu] = v; cw[pu] = w; inv_ws[u] += w;
        const uint32_t pv = cur[v]++; cidx[pv] = u; cw[pv] = w; inv_ws[v] += w;
      }
      std::vector<uint32_t> free_v;
      for (size_t i = 0u; i < hnv; ++i) {
        inv_ws[i] = (inv_ws[i] > 1e-10f) ? (1.0f / inv_ws[i]) : 0.0f;
        if (pin[i] == 0u && inv_ws[i] > 0.0f) free_v.push_back(static_cast<uint32_t>(i));
      }
      for (int it = 0; it < 128; ++it) {
        for (uint32_t u : free_v) {
          float acc = 0.0f;
          for (uint32_t k = roff[u]; k < roff[u + 1u]; ++k) acc += cw[k] * uh[cidx[k]];
          uh[u] = acc * inv_ws[u];
        }
      }
      bs::parallel_for_range(0u, hnv, [&](size_t ib, size_t ie) {
        for (size_t i = ib; i < ie; ++i) {
          const float w4 = clamp01_rig(uh[i]);
          if (w4 >= 0.999f) {
            if (head->vertex_joint_id[i] != 5u && head->vertex_joint_id_b[i] != 5u) {
              head->vertex_joint_id[i] = 4u; head->vertex_joint_id_b[i] = 4u; head->vertex_joint_w_a[i] = 1.0f;
            }
          } else {
            head->vertex_joint_id[i] = 3u; head->vertex_joint_id_b[i] = 4u; head->vertex_joint_w_a[i] = 1.0f - w4;
          }
        }
      }, 1024u);
    }
  }

  // Sync Hair_Scalp follicular base-cap vertices in the cervical-blended nape zone 1:1 to Skin_HeadFace so
  // rigid Cranium(4) under-cap triangles never shear out through Cervical-weighted neck skin under head yaw!
  if (!mesh_has_lbs(hair) || hair->hair_base_cap_tri_count == 0u) return;
  float y_neck_hi = -1e9f;
  for (size_t i = 0u; i < hnv; ++i) {
    const uint8_t ja = head->vertex_joint_id[i], jb = head->vertex_joint_id_b[i];
    if ((ja == 3u && head->vertex_joint_w_a[i] > 0.001f) || (jb == 3u && head->vertex_joint_w_a[i] < 0.999f)) {
      y_neck_hi = std::max(y_neck_hi, head->positions[i * 3u + 1u]);
    }
  }
  if (y_neck_hi < -1e8f) return;

  const float cell_h = 0.012f * hs, inv_h = 1.0f / std::max(1e-4f, cell_h);
  const float y_idx_hi = y_neck_hi + 0.022f * hs, y_cap_hi = y_neck_hi + 0.015f * hs;
  std::unordered_map<int64_t, std::vector<uint32_t>> hgrid;
  hgrid.reserve(1024u);
  for (size_t i = 0u; i < hnv; ++i) {
    const float py = head->positions[i * 3u + 1u];
    if (py > y_idx_hi || head->vertex_joint_id[i] == 5u || head->vertex_joint_id_b[i] == 5u) continue;
    const V3 hp{head->positions[i * 3u], py, head->positions[i * 3u + 2u]};
    hgrid[rig_cell_key_v(hp, inv_h)].push_back(static_cast<uint32_t>(i));
  }
  const size_t hair_nv = hair->positions.size() / 3u;
  const size_t cap_tris = std::min<size_t>(hair->hair_base_cap_tri_count, hair->indices.size() / 3u);
  std::vector<uint8_t> is_cap(hair_nv, 0u);
  for (size_t t = 0u; t < cap_tris * 3u; ++t) if (hair->indices[t] < hair_nv) is_cap[hair->indices[t]] = 1u;
  const float max_r2 = (0.012f * hs) * (0.012f * hs);
  bs::parallel_for_range(0u, hair_nv, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      if (!is_cap[i]) continue;
      const V3 p{hair->positions[i * 3u], hair->positions[i * 3u + 1u], hair->positions[i * 3u + 2u]};
      if (p.y > y_cap_hi) continue;
      const int cx = static_cast<int>(std::floor(p.x * inv_h)), cy = static_cast<int>(std::floor(p.y * inv_h)), cz = static_cast<int>(std::floor(p.z * inv_h));
      float best_d2 = max_r2; uint32_t best = UINT32_MAX;
      for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const auto it = hgrid.find(rig_cell_key(cx + dx, cy + dy, cz + dz));
            if (it == hgrid.end()) continue;
            for (uint32_t hi : it->second) {
              const V3 d{head->positions[hi * 3u] - p.x, head->positions[hi * 3u + 1u] - p.y, head->positions[hi * 3u + 2u] - p.z};
              const float d2 = dot3f(d, d);
              if (d2 < best_d2) { best_d2 = d2; best = hi; }
            }
          }
      if (best != UINT32_MAX) {
        hair->vertex_joint_id[i] = head->vertex_joint_id[best]; hair->vertex_joint_id_b[i] = head->vertex_joint_id_b[best]; hair->vertex_joint_w_a[i] = head->vertex_joint_w_a[best];
      }
    }
  }, 256u);
}

void sync_tight_base_clothing_weights(
    ProceduralBoneMesh* cloth,
    const ProceduralBoneMesh* skin_tor,
    const ProceduralBoneMesh* skin_lmb,
    const SkeletonRig& rig,
    float hs) {
  if (!mesh_has_lbs(cloth) || !mesh_has_lbs(skin_tor) || !mesh_has_lbs(skin_lmb)) return;
  const float cell_h = 0.018f * hs, inv_h = 1.0f / std::max(1e-4f, cell_h);
  struct SkinSample { V3 p; uint8_t ja; uint8_t jb; float wa; bool is_arm; };
  std::vector<SkinSample> samples;
  const size_t n_tor = skin_tor->positions.size() / 3u, n_lmb = skin_lmb->positions.size() / 3u;
  samples.reserve(n_tor + n_lmb);
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;
  grid.reserve((n_tor + n_lmb) / 2u);

  auto insert_skin = [&](const ProceduralBoneMesh* m) {
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      const uint8_t ja = m->vertex_joint_id[i], jb = m->vertex_joint_id_b[i];
      const bool arm = (ja >= 8u && ja <= 13u) || (jb >= 8u && jb <= 13u);
      const uint32_t idx = static_cast<uint32_t>(samples.size());
      samples.push_back({p, ja, jb, m->vertex_joint_w_a[i], arm});
      grid[rig_cell_key_v(p, inv_h)].push_back(idx);
    }
  };
  insert_skin(skin_tor); insert_skin(skin_lmb);

  const float y_hip = 0.5f * (rig.joints[14].pivot[1] + rig.joints[15].pivot[1]);
  const float max_r2 = (0.014f * hs) * (0.014f * hs);
  const size_t cnv = cloth->positions.size() / 3u;
  bs::parallel_for_range(0u, cnv, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const V3 p{cloth->positions[i * 3u], cloth->positions[i * 3u + 1u], cloth->positions[i * 3u + 2u]};
      const uint8_t orig_ja = cloth->vertex_joint_id[i], orig_jb = cloth->vertex_joint_id_b[i];
      const bool cloth_is_arm = (orig_ja >= 8u && orig_ja <= 13u) || (orig_jb >= 8u && orig_jb <= 13u);
      if (!cloth_is_arm && p.y < y_hip - 0.035f * hs && std::fabs(p.x) < 0.014f * hs) {
        cloth->vertex_joint_id[i] = 0u; cloth->vertex_joint_id_b[i] = 0u; cloth->vertex_joint_w_a[i] = 1.0f;
        continue;
      }
      const int cx = static_cast<int>(std::floor(p.x * inv_h)), cy = static_cast<int>(std::floor(p.y * inv_h)), cz = static_cast<int>(std::floor(p.z * inv_h));
      float best_d2 = max_r2; const SkinSample* best = nullptr;
      for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const auto it = grid.find(rig_cell_key(cx + dx, cy + dy, cz + dz));
            if (it == grid.end()) continue;
            for (uint32_t si : it->second) {
              const SkinSample& s = samples[si];
              if (!cloth_is_arm && s.is_arm) continue;
              const V3 d = s.p - p; const float d2 = dot3f(d, d);
              if (d2 < best_d2) { best_d2 = d2; best = &s; }
            }
          }
      if (best != nullptr) {
        uint8_t nja = best->ja, njb = best->jb; float nwa = best->wa;
        if (!cloth_is_arm) {
          if (nja == 8u) nja = 6u; else if (nja == 9u) nja = 7u;
          if (njb == 8u) njb = 6u; else if (njb == 9u) njb = 7u;
          if (nja == njb) nwa = 1.0f;
        }
        cloth->vertex_joint_id[i] = nja; cloth->vertex_joint_id_b[i] = njb; cloth->vertex_joint_w_a[i] = nwa;
      }
    }
  }, 128u);
}

}  // namespace

void smooth_body_skin_weights(ProceduralSkeleton& skel, const SkeletonRig& rig) {
  // Validate real adult anatomical CT rig pivots (skip synthetic single-bone/sphere test rigs).
  const float y_L5  = rig.joints[1].pivot[1], y_T12 = rig.joints[2].pivot[1], y_C7  = rig.joints[3].pivot[1];
  const float y_sh  = 0.5f * (rig.joints[8].pivot[1] + rig.joints[9].pivot[1]);
  const float y_el  = 0.5f * (rig.joints[10].pivot[1] + rig.joints[11].pivot[1]);
  const float y_hip = 0.5f * (rig.joints[14].pivot[1] + rig.joints[15].pivot[1]);
  const float y_kn  = 0.5f * (rig.joints[16].pivot[1] + rig.joints[17].pivot[1]);
  const float y_ank = 0.5f * (rig.joints[18].pivot[1] + rig.joints[19].pivot[1]);
  if (y_C7 <= y_T12 + 0.12f || y_T12 <= y_L5 + 0.05f || y_L5 <= y_hip ||
      y_sh <= y_el + 0.10f || y_hip <= y_kn + 0.15f || y_kn <= y_ank + 0.15f ||
      rig.joints[8].pivot[0] < 0.08f || rig.joints[9].pivot[0] > -0.08f ||
      rig.joints[14].pivot[0] < 0.04f || rig.joints[15].pivot[0] > -0.04f) {
    return;
  }
  const float hs = std::clamp((y_C7 - y_ank) / 1.355f, 0.72f, 1.35f);

  ProceduralBoneMesh *skin_tor = nullptr, *skin_lmb = nullptr;
  ProceduralBoneMesh *skin_hnd = nullptr, *skin_ft = nullptr, *skin_head = nullptr;
  ProceduralBoneMesh *sat_tor = nullptr, *sat_lmb = nullptr;
  ProceduralBoneMesh *cloth_base = nullptr, *hair_scalp = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentTorso") skin_tor = &p;
    else if (p.name == "Skin_IntegumentLimbs") skin_lmb = &p;
    else if (p.name == "Skin_Hands") skin_hnd = &p;
    else if (p.name == "Skin_Feet") skin_ft = &p;
    else if (p.name == "Skin_HeadFace") skin_head = &p;
    else if (p.name == "Adipose_TorsoSubcutaneous") sat_tor = &p;
    else if (p.name == "Adipose_LimbsGluteal") sat_lmb = &p;
    else if (p.name == "Clothing_BaseLayer") cloth_base = &p;
    else if (p.name == "Hair_Scalp") hair_scalp = &p;
  }

  const bool skin_needs = mesh_needs_weight_smoothing(skin_tor, skin_lmb, skin_ft);
  if (skin_needs) smooth_envelope_group(skin_tor, skin_lmb, skin_hnd, skin_ft, skin_head, rig, hs);
  if (skin_head) smooth_head_neck_weights(skin_head, hair_scalp, rig, hs);
  if (cloth_base && mesh_has_lbs(skin_tor) && mesh_has_lbs(skin_lmb)) {
    // Also verify rest standing orientation of cloth_base before syncing so already-posed meshes stay untouched!
    float c_ymin = 1e9f, c_ymax = -1e9f;
    for (size_t i = 1u; i < cloth_base->positions.size(); i += 3u) {
      c_ymin = std::min(c_ymin, cloth_base->positions[i]); c_ymax = std::max(c_ymax, cloth_base->positions[i]);
    }
    const bool cloth_rest = (c_ymax > y_T12 && c_ymin < y_L5 && (c_ymax - c_ymin) > 0.30f * hs);
    if (cloth_rest && (skin_needs || mesh_needs_weight_smoothing(cloth_base, nullptr, nullptr))) {
      sync_tight_base_clothing_weights(cloth_base, skin_tor, skin_lmb, rig, hs);
    }
  }
  if (mesh_has_lbs(sat_tor) && mesh_has_lbs(sat_lmb)) {
    if (mesh_has_lbs(skin_tor) && mesh_has_lbs(skin_lmb) &&
        sat_tor->positions.size() == skin_tor->positions.size() &&
        sat_lmb->positions.size() == skin_lmb->positions.size()) {
      if (skin_needs) {
        sat_tor->vertex_joint_id = skin_tor->vertex_joint_id; sat_tor->vertex_joint_id_b = skin_tor->vertex_joint_id_b; sat_tor->vertex_joint_w_a = skin_tor->vertex_joint_w_a;
        sat_lmb->vertex_joint_id = skin_lmb->vertex_joint_id; sat_lmb->vertex_joint_id_b = skin_lmb->vertex_joint_id_b; sat_lmb->vertex_joint_w_a = skin_lmb->vertex_joint_w_a;
      }
    } else if (mesh_needs_weight_smoothing(sat_tor, sat_lmb, nullptr)) {
      smooth_envelope_group(sat_tor, sat_lmb, nullptr, nullptr, nullptr, rig, hs);
    }
  }
}

}  // namespace bs::anatomy
