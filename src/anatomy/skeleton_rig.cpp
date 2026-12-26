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

}  // namespace bs::anatomy
