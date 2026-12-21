// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_rig.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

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
      n == "PubicSymphysisFibrocartilage" || n == "CoccyxCo1ToCo4") {
    return RigJointId::PelvisRoot;
  }
  if (n == "L1" || n == "L2" || n == "L3" || n == "L4" || n == "L5") {
    return RigJointId::Lumbar;
  }
  if (n == "Sternum" || n == "HyalineCostalCartilages20" || starts_with(n, "Rib") ||
      (n.size() >= 2 && n[0] == 'T' && n[1] >= '0' && n[1] <= '9')) {
    return RigJointId::Thorax;
  }
  if (n == "HyoidBone" || (n.size() == 2 && n[0] == 'C' && n[1] >= '1' && n[1] <= '7')) {
    return RigJointId::Cervical;
  }
  if (n == "Head" || n == "UpperDentition16" || n == "PermanentDentition32" ||
      n == "FrontalBone" || starts_with(n, "Parietal_") || starts_with(n, "Temporal_") ||
      n == "OccipitalBone" || n == "SphenoidBone" || n == "EthmoidBone" ||
      starts_with(n, "Maxilla_") || starts_with(n, "Zygomatic_") || starts_with(n, "Nasal_") ||
      n == "NasalBones" || starts_with(n, "Lacrimal_") || starts_with(n, "Palatine_") ||
      starts_with(n, "InferiorNasalConcha_") || n == "VomerBone" ||
      starts_with(n, "Malleus_") || starts_with(n, "Incus_") || starts_with(n, "Stapes_")) {
    return RigJointId::Cranium;
  }
  if (n == "Jaw" || n == "LowerDentition16") {
    return RigJointId::Mandible;
  }
  if (n == "Clavicula_L" || n == "Scapula_L") return RigJointId::ShoulderL;
  if (n == "Clavicula_R" || n == "Scapula_R") return RigJointId::ShoulderR;
  if (starts_with(n, "Humerus_L")) return RigJointId::UpperArmL;
  if (starts_with(n, "Humerus_R")) return RigJointId::UpperArmR;
  if (starts_with(n, "Radius_L") || starts_with(n, "Ulna_L")) return RigJointId::ForearmL;
  if (starts_with(n, "Radius_R") || starts_with(n, "Ulna_R")) return RigJointId::ForearmR;
  if (starts_with(n, "Hand")) return ends_with(n, "_L") ? RigJointId::HandL : RigJointId::HandR;
  if (starts_with(n, "Femur_L") || n == "Patella_L" || starts_with(n, "OsteosarcomaFemur_L")) return RigJointId::ThighL;
  if (starts_with(n, "Femur_R") || n == "Patella_R" || starts_with(n, "OsteosarcomaFemur_R") ||
      starts_with(n, "OsteolyticFemur_R") || starts_with(n, "OsteophyteFemur_R")) return RigJointId::ThighR;
  if (starts_with(n, "Tibia_L") || starts_with(n, "Fibula_L") || starts_with(n, "OsteosarcomaTibia_L")) return RigJointId::LowerLegL;
  if (starts_with(n, "Tibia_R") || starts_with(n, "Fibula_R") || starts_with(n, "OsteosarcomaTibia_R") ||
      starts_with(n, "OsteolyticTibia_R") || starts_with(n, "OsteophyteTibia_R")) return RigJointId::LowerLegR;
  if (starts_with(n, "SyndesmophyteLumbar")) return RigJointId::Lumbar;
  if (starts_with(n, "SyndesmophyteThoracic")) return RigJointId::Thorax;
  if (starts_with(n, "OsteolyticCranium")) return RigJointId::Cranium;
  if (starts_with(n, "OsteolyticPelvis") || starts_with(n, "OsteophyteAcetabulum")) return RigJointId::PelvisRoot;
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

  // Extract exact 3D anatomical joint pivots from the live CT bones!
  const auto b_pl = mesh_bbox(get("Pelvis_L"));
  const auto b_pr = mesh_bbox(get("Pelvis_R"));
  if (b_pl.valid && b_pr.valid) {
    rig.joints[0].pivot = {0.5f * (b_pl.cx + b_pr.cx), 0.5f * (b_pl.cy + b_pr.cy), 0.5f * (b_pl.cz + b_pr.cz)};
  }
  if (const auto* l5 = get("L5")) rig.joints[1].pivot = end_centroid(l5, false, 0.25f);
  if (const auto* t12 = get("T12")) rig.joints[2].pivot = end_centroid(t12, false, 0.25f);
  if (const auto* c7 = get("C7")) rig.joints[3].pivot = end_centroid(c7, false, 0.25f);
  if (const auto* c1 = get("C1")) {
    const auto bc1 = mesh_bbox(c1);
    rig.joints[4].pivot = {bc1.cx, bc1.maxy, bc1.cz};
  }
  if (const auto* jaw = get("Jaw")) {
    // Bilateral TMJ condyle hinge axis sits at the posterosuperior apex of Mandible!
    const auto bj = mesh_bbox(jaw);
    rig.joints[5].pivot = {bj.cx, bj.maxy - 0.008f, bj.minz + 0.012f};
  }

  if (const auto* st = get("Sternum")) {
    const auto bs = mesh_bbox(st);
    rig.joints[6].pivot = {bs.cx + 0.018f, bs.maxy - 0.008f, bs.cz};
    rig.joints[7].pivot = {bs.cx - 0.018f, bs.maxy - 0.008f, bs.cz};
  }
  if (const auto* hl = get("Humerus_L")) {
    rig.joints[8].pivot = end_centroid(hl, true, 0.14f);
    rig.joints[10].pivot = end_centroid(hl, false, 0.10f);
  }
  if (const auto* hr = get("Humerus_R")) {
    rig.joints[9].pivot = end_centroid(hr, true, 0.14f);
    rig.joints[11].pivot = end_centroid(hr, false, 0.10f);
  }
  if (const auto* rl = get("Radius_L")) rig.joints[12].pivot = end_centroid(rl, false, 0.10f);
  if (const auto* rr = get("Radius_R")) rig.joints[13].pivot = end_centroid(rr, false, 0.10f);

  // Hip joint centers = exact medial femoral head sphere centers (L: medial is -X -> +1 bias; R: medial is +X -> -1 bias)
  if (const auto* fl = get("Femur_L")) {
    rig.joints[14].pivot = end_centroid(fl, true, 0.14f, 1.0f);
    rig.joints[16].pivot = end_centroid(fl, false, 0.09f);
  }
  if (const auto* fr = get("Femur_R")) {
    rig.joints[15].pivot = end_centroid(fr, true, 0.14f, -1.0f);
    rig.joints[17].pivot = end_centroid(fr, false, 0.09f);
  }
  if (const auto* tl = get("Tibia_L")) rig.joints[18].pivot = end_centroid(tl, false, 0.08f);
  if (const auto* tr = get("Tibia_R")) rig.joints[19].pivot = end_centroid(tr, false, 0.08f);

  return rig;
}

void assign_skeleton_joint_ids(ProceduralSkeleton& skel, const SkeletonRig& rig) {
  const float y_thorax = rig.joints[static_cast<size_t>(RigJointId::Thorax)].pivot[1];
  const float y_cerv = rig.joints[static_cast<size_t>(RigJointId::Cervical)].pivot[1];

  for (auto& p : skel.parts) {
    const size_t nv = p.positions.size() / 3u;
    p.vertex_joint_id.resize(nv);
    if (p.name == "IntervertebralDiscs23") {
      // Assign each intervertebral disc vertex cleanly to Lumbar, Thorax, or Cervical by Y elevation!
      for (size_t i = 0; i < nv; ++i) {
        const float y = p.positions[i * 3u + 1u];
        if (y >= y_cerv) p.vertex_joint_id[i] = static_cast<uint8_t>(RigJointId::Cervical);
        else if (y >= y_thorax) p.vertex_joint_id[i] = static_cast<uint8_t>(RigJointId::Thorax);
        else p.vertex_joint_id[i] = static_cast<uint8_t>(RigJointId::Lumbar);
      }
    } else {
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(p.name));
      std::fill(p.vertex_joint_id.begin(), p.vertex_joint_id.end(), jid);
    }
  }
}

}  // namespace bs::anatomy
