// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_entheses.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace {

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3f operator+(Vec3f a, Vec3f b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(Vec3f a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3f a, Vec3f b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross3(Vec3f a, Vec3f b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3f a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3f norm3(Vec3f a, Vec3f fallback = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : fallback;
}
inline float sstep(float e0, float e1, float x) noexcept {
  const float t = std::clamp((x - e0) / std::max(1e-7f, e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// Deterministic multi-frequency spatial hash noise for authentic Sharpey-fiber cortical grain
inline float sharpey_grain(float x, float y, float z) noexcept {
  const float f1 = std::sin(x * 410.0f + y * 290.0f + z * 370.0f) *
                   std::cos(y * 530.0f - z * 310.0f + x * 190.0f);
  const float f2 = std::sin(x * 890.0f - y * 760.0f + z * 640.0f);
  const float f3 = std::cos(x * 1420.0f + y * 1180.0f - z * 1310.0f);
  return 0.55f * f1 + 0.30f * f2 + 0.15f * f3;  // [-1..1]
}

struct BoneBBox {
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f span{0.01f, 0.01f, 0.01f};
};

BoneBBox compute_bbox(const ProceduralBoneMesh& b) {
  BoneBBox bb;
  const size_t nv = b.positions.size() / 3u;
  for (size_t i = 0; i < nv; ++i) {
    const float x = b.positions[i * 3u + 0u];
    const float y = b.positions[i * 3u + 1u];
    const float z = b.positions[i * 3u + 2u];
    bb.mn.x = std::min(bb.mn.x, x); bb.mx.x = std::max(bb.mx.x, x);
    bb.mn.y = std::min(bb.mn.y, y); bb.mx.y = std::max(bb.mx.y, y);
    bb.mn.z = std::min(bb.mn.z, z); bb.mx.z = std::max(bb.mx.z, z);
  }
  bb.span = {std::max(1e-4f, bb.mx.x - bb.mn.x),
             std::max(1e-4f, bb.mx.y - bb.mn.y),
             std::max(1e-4f, bb.mx.z - bb.mn.z)};
  return bb;
}

void recompute_bone_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  m.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t], i1 = m.indices[t + 1u], i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3f p0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const Vec3f p1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const Vec3f p2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const Vec3f fn = cross3(p1 - p0, p2 - p0);
    for (uint32_t k : {i0, i1, i2}) {
      m.normals[k * 3u + 0u] += fn.x;
      m.normals[k * 3u + 1u] += fn.y;
      m.normals[k * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f nn = norm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
    m.normals[i * 3u + 0u] = nn.x;
    m.normals[i * 3u + 1u] = nn.y;
    m.normals[i * 3u + 2u] = nn.z;
  }
}

using EK = EnthesisAttachmentKind;
using EH = EnthesisHistology;
using EM = EnthesisMorphology;
using ER = EnthesisRegion;

struct AtlasBuilder {
  std::vector<EnthesisSiteSpec> sites;

  void add_single(
      std::string bone, std::string ta2, std::string latin, std::string eng, std::string attached,
      ER reg, EK kind, EH hist, EM morph, int8_t side,
      float ux, float uy, float uz,
      float dx, float dy, float dz,
      float ax, float ay, float az,
      float half_len_mm, float half_wid_mm, float relief_mm,
      float sharpey, float area_mm2, float load_n) {
    EnthesisSiteSpec s;
    s.id = static_cast<uint16_t>(sites.size());
    s.bone_name = std::move(bone);
    s.ta2_code = std::move(ta2);
    s.latin_name = std::move(latin);
    s.english_name = std::move(eng);
    s.attached_structures = std::move(attached);
    s.region = reg;
    s.kind = kind;
    s.histology = hist;
    s.morphology = morph;
    s.side = side;
    s.u_x = ux; s.u_y = uy; s.u_z = uz;
    s.dir_x = dx; s.dir_y = dy; s.dir_z = dz;
    s.axis_x = ax; s.axis_y = ay; s.axis_z = az;
    s.half_len_mm = half_len_mm;
    s.half_wid_mm = half_wid_mm;
    s.relief_mm = relief_mm;
    s.sharpey_roughness = sharpey;
    s.footprint_area_mm2 = area_mm2;
    s.peak_load_n = load_n;
    sites.push_back(std::move(s));
  }

  // Paired separate bones: "<base>_L" (side +1) and "<base>_R" (side -1)
  void add_paired(
      const char* bone_base, const char* ta2, const char* latin, const char* eng, const char* attached,
      ER reg, EK kind, EH hist, EM morph,
      float ux_med_to_lat, float uy, float uz,
      float dx_lat, float dy, float dz,
      float ax_lat, float ay, float az,
      float half_len_mm, float half_wid_mm, float relief_mm,
      float sharpey, float area_mm2, float load_n) {
    for (int si = 0; si < 2; ++si) {
      const bool left = (si == 0);
      const std::string bname = std::string(bone_base) + (left ? "_L" : "_R");
      const std::string ename = std::string(eng) + (left ? " (L)" : " (R)");
      add_single(bname, ta2, latin, ename, attached, reg, kind, hist, morph,
                 left ? int8_t{1} : int8_t{-1},
                 ux_med_to_lat, uy, uz, dx_lat, dy, dz, ax_lat, ay, az,
                 half_len_mm, half_wid_mm, relief_mm, sharpey, area_mm2, load_n);
    }
  }

  // Paired bilateral landmarks on a SINGLE midline bone (e.g., Head, Jaw, Sternum, Sacrum, C1..L5).
  // `ux_lat_offset` in [0..0.5]: Left -> 0.5 + ux_lat_offset (+X), Right -> 0.5 - ux_lat_offset (-X).
  void add_mid_bilat(
      const char* bone, const char* ta2, const char* latin, const char* eng, const char* attached,
      ER reg, EK kind, EH hist, EM morph,
      float ux_lat_offset, float uy, float uz,
      float dx_lat, float dy, float dz,
      float ax_lat, float ay, float az,
      float half_len_mm, float half_wid_mm, float relief_mm,
      float sharpey, float area_mm2, float load_n) {
    for (int si = 0; si < 2; ++si) {
      const bool left = (si == 0);
      const float sgn = left ? 1.0f : -1.0f;
      const std::string ename = std::string(eng) + (left ? " (L)" : " (R)");
      add_single(bone, ta2, latin, ename, attached, reg, kind, hist, morph,
                 0,
                 std::clamp(0.5f + sgn * ux_lat_offset, 0.02f, 0.98f), uy, uz,
                 sgn * dx_lat, dy, dz, sgn * ax_lat, ay, az,
                 half_len_mm, half_wid_mm, relief_mm, sharpey, area_mm2, load_n);
    }
  }
};

std::vector<EnthesisSiteSpec> build_canonical_enthesis_atlas() {
  AtlasBuilder b;
  b.sites.reserve(780u);

  // =========================================================================
  // 1. CRANIUM, MANDIBLE & HYOID (~76 canonical TA2 sites)
  // =========================================================================
  // Midline cranial / mandibular / hyoid entheses (10)
  b.add_single("Head", "TA2:571", "Protuberantia occipitalis externa (Inion)", "External Occipital Protuberance",
               "Lig. nuchae; M. trapezius (pars descendens)", ER::CraniumMandible, EK::Ligament,
               EH::Fibrocartilaginous, EM::Tubercle, 0,
               0.50f, 0.28f, 0.04f, 0, -0.25f, -0.97f, 0, 0, 0, 10.0f, 8.0f, 0.65f, 0.72f, 180.0f, 420.0f);
  b.add_single("Head", "TA2:572", "Crista occipitalis externa", "External Occipital Crest",
               "Lig. nuchae (median fibrous septum)", ER::CraniumMandible, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.18f, 0.12f, 0, -0.45f, -0.89f, 0, 1.0f, -0.35f, 18.0f, 4.0f, 0.55f, 0.65f, 140.0f, 260.0f);
  b.add_single("Head", "TA2:556", "Tuberculum pharyngeum", "Pharyngeal Tubercle (Occipital Basilar)",
               "Raphe pharyngis; M. constrictor pharyngis superior; Lig. longitudinale anterius",
               ER::CraniumMandible, EK::AponeurosisFascia, EH::FibrousPeriosteal, EM::Tubercle, 0,
               0.50f, 0.14f, 0.44f, 0, -1.0f, 0.15f, 0, 0, 0, 5.5f, 5.0f, 0.40f, 0.50f, 45.0f, 85.0f);
  b.add_single("Head", "TA2:524", "Glabella", "Glabella (Frontal Nasal Root)",
               "M. procerus; M. corrugator supercilii", ER::CraniumMandible, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Tuberosity, 0,
               0.50f, 0.54f, 0.96f, 0, 0.10f, 0.99f, 0, 0, 0, 8.0f, 6.0f, 0.20f, 0.25f, 70.0f, 35.0f);
  b.add_single("Head", "TA2:762", "Spina nasalis anterior", "Anterior Nasal Spine",
               "M. depressor septi nasi; Cartilago septi nasi", ER::CraniumMandible, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
               0.50f, 0.24f, 0.95f, 0, -0.25f, 0.97f, 0, 0, 0, 4.5f, 3.5f, 0.0f, 0.30f, 24.0f, 22.0f);
  b.add_single("Jaw", "TA2:843", "Protuberantia mentalis", "Mental Protuberance (Gnathion)",
               "M. mentalis; M. platysma (mental fibers)", ER::CraniumMandible, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Tuberosity, 0,
               0.50f, 0.12f, 0.96f, 0, -0.25f, 0.97f, 1.0f, 0, 0, 12.0f, 6.0f, 0.45f, 0.45f, 110.0f, 45.0f);
  b.add_single("HyoidBone", "TA2:871", "Corpus ossis hyoidei — Facies anterior", "Anterior Body of Hyoid",
               "M. mylohyoideus; M. geniohyoideus; M. sternohyoideus; M. omohyoideus",
               ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.55f, 0.92f, 0, 0.10f, 0.99f, 1.0f, 0, 0, 10.0f, 4.5f, 0.30f, 0.50f, 95.0f, 110.0f);
  b.add_single("HyoidBone", "TA2:871b", "Corpus ossis hyoidei — Margo inferior", "Inferior Margin of Hyoid",
               "M. sternohyoideus; M. omohyoideus; Membrana thyrohyoidea",
               ER::CraniumMandible, EK::Ligament, EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.20f, 0.85f, 0, -0.95f, 0.30f, 1.0f, 0, 0, 10.0f, 3.5f, 0.20f, 0.40f, 70.0f, 80.0f);

  // Paired Cranial entheses on "Head" (18 x 2 = 36)
  b.add_mid_bilat("Head", "TA2:589", "Linea temporalis superior", "Superior Temporal Line",
                  "Fascia temporalis (lamina superficialis & profunda)", ER::CraniumMandible, EK::AponeurosisFascia,
                  EH::FibrousPeriosteal, EM::Line, 0.44f, 0.66f, 0.48f, 0.94f, 0.34f, 0.04f, 0.0f, 0.18f, 0.98f,
                  42.0f, 4.5f, 0.45f, 0.50f, 360.0f, 240.0f);
  b.add_mid_bilat("Head", "TA2:590", "Linea temporalis inferior", "Inferior Temporal Line",
                  "M. temporalis (broad fan-shaped origin across temporal fossa)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Line, 0.46f, 0.55f, 0.48f, 0.98f, 0.18f, 0.04f, 0.0f, 0.12f, 0.99f,
                  38.0f, 5.0f, 0.40f, 0.55f, 580.0f, 540.0f);
  b.add_mid_bilat("Head", "TA2:573", "Linea nuchalis superior", "Superior Nuchal Line",
                  "M. trapezius; M. sternocleidomastoideus; M. splenius capitis; M. occipitalis",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
                  0.22f, 0.26f, 0.08f, 0.42f, -0.22f, -0.88f, 0.94f, -0.08f, 0.32f,
                  26.0f, 5.0f, 0.72f, 0.75f, 310.0f, 460.0f);
  b.add_mid_bilat("Head", "TA2:574", "Linea nuchalis inferior", "Inferior Nuchal Line",
                  "M. semispinalis capitis; M. rectus capitis posterior major & minor; M. obliquus capitis superior",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Line,
                  0.19f, 0.16f, 0.15f, 0.35f, -0.58f, -0.73f, 0.92f, -0.05f, 0.38f,
                  22.0f, 4.5f, 0.55f, 0.68f, 260.0f, 320.0f);
  b.add_mid_bilat("Head", "TA2:658", "Processus mastoideus — Apex & Facies lateralis", "Mastoid Process Enthesis",
                  "M. sternocleidomastoideus; M. splenius capitis; M. longissimus capitis",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
                  0.40f, 0.15f, 0.32f, 0.84f, -0.36f, -0.40f, 0.15f, 0.90f, 0.40f,
                  14.0f, 8.5f, 0.65f, 0.78f, 240.0f, 380.0f);
  b.add_mid_bilat("Head", "TA2:659", "Incisura mastoidea", "Mastoid Notch (Digastric Groove)",
                  "M. digastricus (venter posterior)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Sulcus, 0.34f, 0.13f, 0.33f, 0.25f, -0.94f, -0.22f, 0.18f, 0.10f, 0.98f,
                  11.0f, 4.0f, -0.55f, 0.50f, 85.0f, 110.0f);
  b.add_mid_bilat("Head", "TA2:786", "Arcus zygomaticus — Margo inferior", "Zygomatic Arch (Masseteric Origin)",
                  "M. masseter (pars superficialis & pars profunda)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Crest, 0.47f, 0.28f, 0.64f, 0.72f, -0.68f, 0.10f, 0.18f, 0.08f, 0.98f,
                  22.0f, 4.5f, 0.45f, 0.68f, 220.0f, 680.0f);
  b.add_mid_bilat("Head", "TA2:790", "Os zygomaticum — Facies lateralis", "Zygomaticus Major & Minor Origin",
                  "M. zygomaticus major; M. zygomaticus minor; M. levator labii superioris",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
                  0.38f, 0.30f, 0.84f, 0.62f, -0.10f, 0.78f, 0, 0, 0, 9.0f, 6.0f, 0.25f, 0.35f, 95.0f, 45.0f);
  b.add_mid_bilat("Head", "TA2:692", "Tuberculum articulare ossis temporalis", "Articular Tubercle (TMJ Capsule)",
                  "Lig. laterale temporomandibulare; Capsula articularis TMJ",
                  ER::CraniumMandible, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
                  0.44f, 0.24f, 0.48f, 0.65f, -0.75f, 0.12f, 0, 0, 0, 6.5f, 5.5f, 0.35f, 0.45f, 65.0f, 140.0f);
  b.add_mid_bilat("Head", "TA2:742", "Fossa canina maxillae", "Maxillary Canine Fossa",
                  "M. levator anguli oris", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Fossa, 0.21f, 0.25f, 0.89f, 0.32f, -0.05f, 0.94f, 0, 0, 0,
                  8.0f, 7.0f, -0.35f, 0.30f, 80.0f, 38.0f);
  b.add_mid_bilat("Head", "TA2:775", "Processus alveolaris maxillae — Crista buccinatoria", "Maxillary Buccinator Crest",
                  "M. buccinator (maxillary molar alveolar origin)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Crest, 0.24f, 0.14f, 0.78f, 0.85f, -0.15f, 0.50f, 0.20f, 0.0, 0.98f,
                  14.0f, 4.0f, 0.30f, 0.45f, 110.0f, 85.0f);
  b.add_mid_bilat("Head", "TA2:528", "Margo supraorbitalis & Crista lacrimalis", "Medial Palpebral & Orbicularis Origin",
                  "Lig. palpebrale mediale; M. orbicularis oculi; M. corrugator supercilii",
                  ER::CraniumMandible, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                  0.11f, 0.47f, 0.94f, 0.20f, 0.08f, 0.97f, 0, 0, 0, 7.0f, 4.5f, 0.0f, 0.30f, 45.0f, 30.0f);
  b.add_mid_bilat("Head", "TA2:625", "Lamina lateralis processus pterygoidei", "Lateral Pterygoid Plate",
                  "M. pterygoideus lateralis (caput inferius); M. pterygoideus medialis",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.17f, 0.14f, 0.56f, 0.82f, -0.25f, -0.50f, 0, 1.0f, 0, 12.0f, 5.0f, 0.0f, 0.65f, 180.0f, 340.0f);
  b.add_mid_bilat("Head", "TA2:626", "Hamulus pterygoideus & Lamina medialis", "Pterygoid Hamulus (TVP Pulley)",
                  "M. tensor veli palatini (tendon pulley); Raphe pterygomandibularis; M. constrictor pharyngis sup.",
                  ER::CraniumMandible, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
                  0.12f, 0.11f, 0.58f, -0.60f, -0.60f, -0.52f, 0, 1.0f, 0, 7.0f, 3.5f, 0.0f, 0.45f, 52.0f, 75.0f);
  b.add_mid_bilat("Head", "TA2:614", "Crista infratemporalis ossis sphenoidalis", "Infratemporal Crest (Greater Wing)",
                  "M. pterygoideus lateralis (caput superius); M. temporalis deep fibers",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.31f, 0.26f, 0.56f, 0.55f, -0.80f, 0.22f, 0.35f, 0.0, 0.93f, 14.0f, 4.5f, 0.0f, 0.55f, 130.0f, 210.0f);
  b.add_mid_bilat("StyloidProcesses_LR", "TA2:675", "Processus styloideus ossis temporalis", "Temporal Styloid Process (Riolan Bouquet)",
                  "M. styloglossus; M. stylohyoideus; M. stylopharyngeus; Lig. stylohyoideum; Lig. stylomandibulare",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.45f, 0.35f, 0.50f, 0.20f, -0.85f, 0.48f, 0, 1.0f, -0.35f, 12.0f, 3.0f, 0.0f, 0.55f, 65.0f, 120.0f);
  b.add_mid_bilat("HyoidBone", "TA2:873", "Cornu majus ossis hyoidei", "Greater Horn of Hyoid",
                  "M. hyoglossus; M. constrictor pharyngis medius; M. thyrohyoideus; M. digastricus pulley",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.38f, 0.60f, 0.32f, 0.72f, 0.35f, -0.60f, 0.35f, 0.25f, -0.90f, 12.0f, 3.5f, 0.0f, 0.45f, 75.0f, 95.0f);

  // Paired Mandibular entheses on "Jaw" (11 x 2 = 22)
  b.add_mid_bilat("Jaw", "TA2:863", "Processus coronoideus mandibulae", "Mandibular Coronoid Process",
                  "M. temporalis (tendon insertion — anterior, apex & medial temporal crest)",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
                  0.42f, 0.88f, 0.46f, 0.20f, 0.75f, 0.62f, 0, 0.90f, 0.42f, 13.0f, 6.0f, 0.55f, 0.76f, 240.0f, 580.0f);
  b.add_mid_bilat("Jaw", "TA2:866", "Fovea pterygoidea mandibulae", "Pterygoid Fovea (Condylar Neck)",
                  "M. pterygoideus lateralis (inferior & superior heads + TMJ disc)",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Fossa,
                  0.45f, 0.84f, 0.16f, -0.42f, 0.15f, 0.89f, 0, 0, 0, 7.5f, 6.0f, -0.55f, 0.65f, 95.0f, 260.0f);
  b.add_mid_bilat("Jaw", "TA2:865", "Processus condylaris — Polus lateralis", "Lateral Condylar Pole (TMJ Ligament)",
                  "Lig. laterale temporomandibulare; Capsula articularis",
                  ER::CraniumMandible, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
                  0.49f, 0.93f, 0.10f, 0.96f, 0.20f, -0.18f, 0, 0, 0, 5.5f, 5.0f, 0.35f, 0.50f, 55.0f, 145.0f);
  b.add_mid_bilat("Jaw", "TA2:860", "Tuberositas masseterica", "Masseteric Tuberosity (Outer Angle)",
                  "M. masseter (superficial & deep bellies — powerful bite elevation)",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
                  0.45f, 0.30f, 0.22f, 0.92f, -0.20f, -0.32f, 0.10f, 0.75f, 0.65f, 16.0f, 11.0f, 0.65f, 0.82f, 380.0f, 720.0f);
  b.add_mid_bilat("Jaw", "TA2:861", "Tuberositas pterygoidea", "Pterygoid Tuberosity (Inner Angle)",
                  "M. pterygoideus medialis; Lig. stylomandibulare (posterior angle)",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
                  0.40f, 0.28f, 0.24f, -0.92f, -0.15f, -0.32f, 0.10f, 0.75f, 0.65f, 15.0f, 10.0f, 0.72f, 0.80f, 310.0f, 440.0f);
  b.add_mid_bilat("Jaw", "TA2:862", "Lingula mandibulae", "Mandibular Lingula",
                  "Lig. sphenomandibulare (medial mandibular pivot sling)",
                  ER::CraniumMandible, EK::Ligament, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.38f, 0.56f, 0.34f, -0.95f, 0.20f, -0.22f, 0, 0, 0, 6.0f, 4.5f, 0.45f, 0.55f, 42.0f, 95.0f);
  b.add_mid_bilat("Jaw", "TA2:850", "Linea mylohyoidea", "Mylohyoid Line (Inner Body)",
                  "M. mylohyoideus (oral diaphragm); M. constrictor pharyngis superior",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
                  0.28f, 0.26f, 0.62f, -0.86f, 0.45f, -0.22f, 0.55f, -0.28f, 0.78f, 26.0f, 4.0f, 0.65f, 0.62f, 190.0f, 140.0f);
  b.add_mid_bilat("Jaw", "TA2:847", "Linea obliqua mandibulae", "Mandibular External Oblique Line",
                  "M. buccinator; M. depressor anguli oris; M. depressor labii inferioris; M. platysma",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.36f, 0.30f, 0.62f, 0.88f, 0.20f, 0.42f, 0.45f, -0.35f, 0.82f, 24.0f, 4.5f, 0.55f, 0.58f, 175.0f, 120.0f);
  b.add_mid_bilat("Jaw", "TA2:849", "Fossa digastrica mandibulae", "Digastric Fossa (Inferior Chin)",
                  "M. digastricus (venter anterior)", ER::CraniumMandible, EK::MuscleInsertion,
                  EH::FibrousPeriosteal, EM::Fossa, 0.10f, 0.08f, 0.86f, -0.18f, -0.82f, -0.54f, 0, 0, 0,
                  8.0f, 5.5f, -0.55f, 0.62f, 88.0f, 105.0f);
  b.add_mid_bilat("Jaw", "TA2:848a", "Spina mentalis superior", "Superior Mental Spine (Genial Tubercle)",
                  "M. genioglossus (primary tongue protractor anchor)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::Fibrocartilaginous, EM::Tubercle, 0.04f, 0.22f, 0.84f, -0.12f, 0.15f, -0.98f, 0, 0, 0,
                  5.5f, 4.5f, 0.55f, 0.65f, 48.0f, 95.0f);
  b.add_mid_bilat("Jaw", "TA2:848b", "Spina mentalis inferior", "Inferior Mental Spine",
                  "M. geniohyoideus (hyoid elevator & tongue floor support)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::Fibrocartilaginous, EM::Tubercle, 0.04f, 0.14f, 0.85f, -0.12f, -0.22f, -0.96f, 0, 0, 0,
                  5.0f, 4.0f, 0.45f, 0.60f, 42.0f, 80.0f);

  // =========================================================================
  // 2. VERTEBRAL COLUMN: C1-C7, T1-T12, L1-L5, SACRUM & COCCYX (~155 sites)
  // =========================================================================
  // C1 Atlas (8)
  b.add_single("C1", "TA2:1049", "Tuberculum anterius atlantis", "Anterior Tubercle of Atlas",
               "Lig. longitudinale anterius; M. longus colli (superior oblique slip)",
               ER::CervicalSpine, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle, 0,
               0.50f, 0.50f, 0.96f, 0, 0, 1.0f, 0, 0, 0, 5.0f, 4.5f, 0.55f, 0.62f, 45.0f, 180.0f);
  b.add_single("C1", "TA2:1054", "Tuberculum posterius atlantis", "Posterior Tubercle of Atlas",
               "M. rectus capitis posterior minor; Lig. nuchae", ER::CervicalSpine, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Tubercle, 0,
               0.50f, 0.50f, 0.04f, 0, 0, -1.0f, 0, 0, 0, 5.5f, 4.5f, 0.55f, 0.60f, 48.0f, 130.0f);
  b.add_mid_bilat("C1", "TA2:1055", "Processus transversus atlantis", "Transverse Process of Atlas",
                  "M. obliquus capitis superior & inferior; M. rectus capitis lateralis; M. levator scapulae; M. splenius cervicis",
                  ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.46f, 0.50f, 0.50f, 0.96f, 0, 0.25f, 0, 0, 0, 7.5f, 6.0f, 0.50f, 0.68f, 110.0f, 240.0f);
  b.add_mid_bilat("C1", "TA2:1046", "Tuberculum ligamenti transversi atlantis", "Transverse Ligament Tubercle",
                  "Lig. transversum atlantis (cruciate ligament — dens stabilizer)",
                  ER::CervicalSpine, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
                  0.14f, 0.50f, 0.58f, -0.96f, 0, -0.25f, 0, 0, 0, 4.5f, 4.5f, 0.35f, 0.55f, 38.0f, 360.0f);
  b.add_mid_bilat("C1", "TA2:1047", "Massa lateralis atlantis — Margo capsularis", "Atlanto-Occipital Capsule Rim",
                  "Capsula articularis atlantooccipitalis; Membrana atlantooccipitalis anterior/posterior",
                  ER::CervicalSpine, EK::JointCapsule, EH::Fibrocartilaginous, EM::Crest,
                  0.28f, 0.85f, 0.52f, 0.35f, 0.90f, 0.20f, 0, 0, 0, 7.0f, 5.0f, 0.0f, 0.40f, 85.0f, 220.0f);

  // C2 Axis (7)
  b.add_single("C2", "TA2:1059", "Apex dentis axis", "Apex of Dens (Alar & Apical Ligaments)",
               "Lig. apicis dentis; Ligg. alaria (bilateral occipito-odontoid check ligaments)",
               ER::CervicalSpine, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle, 0,
               0.50f, 0.96f, 0.72f, 0, 0.96f, 0.25f, 0, 0, 0, 4.5f, 4.5f, 0.35f, 0.55f, 44.0f, 310.0f);
  b.add_single("C2", "TA2:1063", "Processus spinosus axis (bifidus)", "Bifid Spinous Process of Axis",
               "M. obliquus capitis inferior; M. rectus capitis posterior major; M. semispinalis cervicis; M. spinalis cervicis; Lig. nuchae",
               ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
               0.50f, 0.26f, 0.06f, 0, -0.25f, -0.96f, 1.0f, 0, 0, 9.0f, 6.0f, 0.65f, 0.76f, 165.0f, 340.0f);
  b.add_mid_bilat("C2", "TA2:1062", "Processus transversus axis", "Transverse Process of Axis",
                  "M. levator scapulae; M. scalenus medius; M. splenius cervicis; M. intertransversarii",
                  ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.45f, 0.42f, 0.48f, 0.92f, -0.25f, 0.28f, 0, 0, 0, 6.0f, 5.0f, 0.45f, 0.62f, 78.0f, 190.0f);
  b.add_mid_bilat("C2", "TA2:1061", "Lamina arcus axis — Ligamentum flavum bed", "C2 Lamina Flavum Bed",
                  "Lig. flavum (C2-C3); M. multifidus cervicis", ER::CervicalSpine, EK::Ligament,
                  EH::FibrousPeriosteal, EM::Crest, 0.18f, 0.24f, 0.26f, 0.25f, -0.60f, -0.75f, 0, 0, 0,
                  6.5f, 4.5f, 0.25f, 0.50f, 65.0f, 180.0f);
  b.add_single("C2", "TA2:1058", "Corpus axis — Crista anterior", "Anterior Body of Axis (ALL)",
               "Lig. longitudinale anterius; M. longus colli", ER::CervicalSpine, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.30f, 0.92f, 0, -0.15f, 0.98f, 0, 1.0f, 0, 7.0f, 5.5f, 0.30f, 0.45f, 82.0f, 220.0f);

  // C3..C7 (5 vertebrae x 5 sites = 25 sites)
  for (int v = 3; v <= 7; ++v) {
    const std::string bn = "C" + std::to_string(v);
    const std::string ta_base = "TA2:106" + std::to_string(v);
    const bool is_c7 = (v == 7);
    const char* sp_musc = is_c7
        ? "Lig. nuchae; M. trapezius; M. rhomboideus minor; M. serratus posterior superior; M. splenius capitis"
        : "Lig. nuchae; Lig. interspinale; M. semispinalis cervicis; M. multifidus; M. interspinales";
    b.add_single(bn, ta_base + "s",
                 is_c7 ? "Processus spinosus C7 (Vertebra prominens)" : ("Processus spinosus " + bn),
                 is_c7 ? "C7 Vertebra Prominens Spinous Process" : (bn + " Spinous Process"),
                 sp_musc, ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
                 0.50f, 0.32f, 0.05f, 0, -0.30f, -0.95f, 0, 0, 0,
                 is_c7 ? 8.0f : 6.0f, 5.5f, is_c7 ? 0.80f : 0.45f, 0.70f, is_c7 ? 145.0f : 82.0f, is_c7 ? 380.0f : 195.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "a").c_str(),
                    (v == 6 ? "Tuberculum caroticum (Chassaignac) C6" : ("Tuberculum anterius processus transversi " + bn)).c_str(),
                    (v == 6 ? "C6 Carotid Tubercle (Chassaignac)" : (bn + " Anterior Transverse Tubercle")).c_str(),
                    "M. scalenus anterior; M. longus capitis; M. longus colli",
                    ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tubercle,
                    0.36f, 0.45f, 0.66f, 0.72f, -0.15f, 0.68f, 0, 0, 0, 5.5f, 4.5f, (v == 6 ? 0.65f : 0.40f), 0.58f, 58.0f, 155.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "p").c_str(),
                    ("Tuberculum posterius processus transversi " + bn).c_str(),
                    (bn + " Posterior Transverse Tubercle").c_str(),
                    is_c7 ? "M. scalenus medius & posterior; M. iliocostalis cervicis; M. longissimus cervicis"
                          : "M. scalenus medius; M. levator scapulae; M. splenius cervicis; M. longissimus",
                    ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tubercle,
                    0.44f, 0.42f, 0.48f, 0.88f, -0.20f, -0.42f, 0, 0, 0, 6.0f, 4.5f, 0.45f, 0.60f, 68.0f, 185.0f);
  }

  // T1..T12 (12 vertebrae x 5 sites = 60 sites)
  for (int v = 1; v <= 12; ++v) {
    const std::string bn = "T" + std::to_string(v);
    const std::string ta_base = "TA2:108" + std::to_string(v);
    const char* sp_musc = (v <= 5)
        ? "M. trapezius; M. rhomboideus major; M. splenius; Lig. supraspinale & interspinale; M. spinalis"
        : ((v <= 10)
               ? "M. trapezius (pars ascendens); M. latissimus dorsi; M. multifidus; Lig. supraspinale"
               : "M. latissimus dorsi; M. serratus posterior inferior; Fascia thoracolumbalis; Lig. supraspinale");
    b.add_single(bn, ta_base + "s", "Processus spinosus " + bn, bn + " Spinous Process", sp_musc,
                 ER::ThoracicSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
                 0.50f, 0.24f, 0.04f, 0, -0.42f, -0.90f, 0, 0.55f, -0.83f, 8.0f, 5.5f, 0.55f, 0.72f, 118.0f, 320.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "t").c_str(),
                    ("Processus transversus " + bn).c_str(), (bn + " Transverse Process").c_str(),
                    (v <= 10) ? "Lig. costotransversarium laterale & superius; M. levatores costarum; M. longissimus thoracis; M. rotatores"
                              : "M. longissimus thoracis; M. multifidus; M. intertransversarii; Fascia thoracolumbalis",
                    ER::ThoracicSpine, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
                    0.45f, 0.62f, 0.34f, 0.85f, 0.12f, -0.50f, 0, 0, 0, 7.0f, 5.5f, 0.50f, 0.68f, 98.0f, 280.0f);
    b.add_single(bn, ta_base + "b", "Corpus vertebrae " + bn + " — Facies anterior", bn + " Anterior Body (ALL)",
                 (v == 12) ? "Lig. longitudinale anterius; Crus dextrum/sinistrum diaphragmatis; M. psoas major"
                           : "Lig. longitudinale anterius; Lig. capitis costae radiatum",
                 ER::ThoracicSpine, EK::Ligament, EH::FibrousPeriosteal, EM::Line, 0,
                 0.50f, 0.52f, 0.96f, 0, 0, 1.0f, 1.0f, 0, 0, 11.0f, 5.5f, 0.25f, 0.42f, 140.0f, 410.0f);
    b.add_single(bn, ta_base + "l", "Lamina arcus " + bn + " — Crista ligamenti flavi", bn + " Ligamentum Flavum Crest",
                 "Lig. flavum (elastic interlaminar stabilizer)", ER::ThoracicSpine, EK::Ligament,
                 EH::FibrousPeriosteal, EM::Crest, 0,
                 0.50f, 0.38f, 0.30f, 0, -0.45f, 0.88f, 1.0f, 0, 0, 9.0f, 4.0f, 0.25f, 0.50f, 95.0f, 290.0f);
  }

  // L1..L5 (5 vertebrae x 8 sites = 40 sites)
  for (int v = 1; v <= 5; ++v) {
    const std::string bn = "L" + std::to_string(v);
    const std::string ta_base = "TA2:110" + std::to_string(v);
    const bool is_l5 = (v == 5);
    b.add_single(bn, ta_base + "s", "Processus spinosus " + bn, bn + " Spinous Process",
                 "Fascia thoracolumbalis (lamina posterior); M. latissimus dorsi; M. multifidus; Lig. supraspinale & interspinale",
                 ER::LumbarSpine, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::EpicondyleProcess, 0,
                 0.50f, 0.38f, 0.04f, 0, -0.10f, -0.99f, 0, 1.0f, 0, 10.0f, 6.0f, 0.65f, 0.78f, 185.0f, 540.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "c").c_str(),
                    ("Processus costalis (transversus) " + bn).c_str(), (bn + " Costal Transverse Process").c_str(),
                    is_l5 ? "Lig. iliolumbale (massive pelvic tether); M. psoas major; M. quadratus lumborum; Fascia thoracolumbalis"
                          : "M. psoas major; M. quadratus lumborum; M. transversus abdominis (middle thoracolumbar fascia)",
                    ER::LumbarSpine, is_l5 ? EK::Ligament : EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                    0.46f, 0.54f, 0.42f, 0.94f, 0.05f, 0.32f, 1.0f, 0, 0, 9.0f, 5.5f, 0.60f, 0.74f, 155.0f, is_l5 ? 820.0f : 440.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "m").c_str(),
                    ("Processus mamillaris " + bn).c_str(), (bn + " Mammillary Process").c_str(),
                    "M. multifidus lumborum (deep segmental stabilizers); M. intertransversarii mediales",
                    ER::LumbarSpine, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
                    0.22f, 0.78f, 0.36f, 0.50f, 0.35f, -0.78f, 0, 0, 0, 5.5f, 4.5f, 0.65f, 0.68f, 62.0f, 260.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "a").c_str(),
                    ("Processus accessorius " + bn).c_str(), (bn + " Accessory Process").c_str(),
                    "M. longissimus thoracis (pars lumborum); M. intertransversarii mediales",
                    ER::LumbarSpine, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tubercle,
                    0.32f, 0.50f, 0.36f, 0.45f, -0.25f, -0.85f, 0, 0, 0, 4.5f, 4.0f, 0.50f, 0.64f, 45.0f, 210.0f);
    b.add_single(bn, ta_base + "b", "Corpus vertebrae " + bn + " — Facies anterior", bn + " Anterior Body (ALL & Crura)",
                 (v <= 3) ? "Lig. longitudinale anterius; Crus dextrum/sinistrum diaphragmatis; M. psoas major"
                          : "Lig. longitudinale anterius; M. psoas major",
                 ER::LumbarSpine, EK::Ligament, EH::FibrousPeriosteal, EM::Line, 0,
                 0.50f, 0.50f, 0.96f, 0, 0, 1.0f, 1.0f, 0, 0, 14.0f, 6.5f, 0.25f, 0.45f, 210.0f, 680.0f);
  }

  // Sacrum & Coccyx (15 sites)
  b.add_single("Sacrum", "TA2:1126", "Crista sacralis mediana", "Median Sacral Crest",
               "Aponeurosis m. erectoris spinae; M. multifidus; Lig. supraspinale",
               ER::SacrumCoccyx, EK::AponeurosisFascia, EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.56f, 0.14f, 0, 0.25f, -0.96f, 0, 0.95f, 0.30f, 36.0f, 7.0f, 0.95f, 0.80f, 420.0f, 960.0f);
  b.add_single("Sacrum", "TA2:1118", "Promontorium ossis sacri", "Sacral Promontory (ALL)",
               "Lig. longitudinale anterius (lumbosacral anterior tether)", ER::SacrumCoccyx, EK::Ligament,
               EH::Fibrocartilaginous, EM::Crest, 0,
               0.50f, 0.92f, 0.88f, 0, 0.35f, 0.93f, 1.0f, 0, 0, 18.0f, 6.5f, 0.35f, 0.45f, 210.0f, 780.0f);
  b.add_mid_bilat("Sacrum", "TA2:1132", "Tuberositas ossis sacri", "Sacral Tuberosity (Interosseous SI Lig)",
                  "Ligg. sacroiliaca interossea & posteriora (primary weight-transfer load sling!)",
                  ER::SacrumCoccyx, EK::Ligament, EH::Fibrocartilaginous, EM::Tuberosity,
                  0.30f, 0.72f, 0.30f, 0.62f, 0.20f, -0.76f, 0.25f, 0.92f, 0.28f, 22.0f, 11.0f, 1.15f, 0.92f, 620.0f, 2400.0f);
  b.add_mid_bilat("Sacrum", "TA2:1129", "Crista sacralis lateralis & Margo lateralis", "Lateral Sacral Crest",
                  "Lig. sacrotuberosum; Lig. sacrospinosum; M. gluteus maximus; M. erector spinae",
                  ER::SacrumCoccyx, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                  0.34f, 0.44f, 0.22f, 0.60f, 0.15f, -0.78f, 0.35f, 0.92f, 0.18f, 26.0f, 8.0f, 0.85f, 0.82f, 440.0f, 1450.0f);
  b.add_mid_bilat("Sacrum", "TA2:1120", "Facies pelvica sacri (S2-S4)", "Anterior Sacral Piriformis Origin",
                  "M. piriformis (pelvic S2-S4 lateral mass origin)", ER::SacrumCoccyx, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Fossa, 0.24f, 0.46f, 0.62f, -0.20f, -0.25f, 0.94f, 0, 0.92f, 0.38f,
                  22.0f, 11.0f, -0.35f, 0.48f, 380.0f, 420.0f);
  b.add_mid_bilat("Sacrum", "TA2:1131", "Ala ossis sacri — Margo anterior", "Sacral Ala (Iliolumbar & Ant SI Lig)",
                  "Lig. sacroiliacum anterius; Lig. iliolumbale (lumbosacral band); M. iliacus slip",
                  ER::SacrumCoccyx, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                  0.36f, 0.84f, 0.72f, 0.30f, 0.55f, 0.78f, 0.85f, -0.20f, -0.45f, 18.0f, 7.0f, 0.35f, 0.52f, 240.0f, 850.0f);
  b.add_mid_bilat("Sacrum", "TA2:1127", "Crista sacralis intermedia", "Intermediate Sacral Crest (Multifidus)",
                  "M. multifidus (deep sacral lamina origin); Lig. sacroiliacum posterius longum",
                  ER::SacrumCoccyx, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.16f, 0.54f, 0.18f, 0.25f, 0.20f, -0.94f, 0, 0.95f, 0.30f, 28.0f, 5.5f, 0.60f, 0.70f, 260.0f, 520.0f);
  b.add_single("CoccyxCo1ToCo4", "TA2:1143", "Apex & Margo ossis coccygis", "Coccygeal Pelvic Floor Anchor",
               "M. levator ani (iliococcygeus & pubococcygeus); M. coccygeus; M. sphincter ani externus; Lig. anococcygeum; M. gluteus maximus",
               ER::SacrumCoccyx, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
               0.50f, 0.35f, 0.48f, 0, -0.55f, -0.82f, 0, 1.0f, 0, 10.0f, 6.0f, 0.0f, 0.55f, 130.0f, 185.0f);
  b.add_mid_bilat("CoccyxCo1ToCo4", "TA2:1144", "Cornu coccygeum & Margo lateralis", "Lateral Coccygeal Margin",
                  "Lig. sacrospinosum; Lig. sacrotuberosum; M. coccygeus",
                  ER::SacrumCoccyx, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                  0.38f, 0.68f, 0.45f, 0.88f, 0.15f, -0.45f, 0, 1.0f, 0, 7.0f, 3.5f, 0.0f, 0.48f, 68.0f, 145.0f);

  // =========================================================================
  // 3. THORACIC CAGE: STERNUM, XIPHOID & RIBS 1-12 (~88 sites)
  // =========================================================================
  b.add_single("Sternum", "TA2:1170", "Incisura jugularis sterni", "Jugular Notch (Interclavicular Lig)",
               "Lig. interclaviculare; Fascia cervicalis profunda", ER::ThoracicCage, EK::Ligament,
               EH::Fibrocartilaginous, EM::Sulcus, 0,
               0.50f, 0.96f, 0.45f, 0, 0.98f, 0.15f, 1.0f, 0, 0, 10.0f, 5.0f, 0.0f, 0.45f, 95.0f, 260.0f);
  b.add_mid_bilat("Sternum", "TA2:1171", "Manubrium sterni — Origo m. sternocleidomastoidei", "SCM Sternal Head Origin",
                  "M. sternocleidomastoideus (caput sternale); Lig. sternoclaviculare anterius",
                  ER::ThoracicCage, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
                  0.24f, 0.88f, 0.85f, 0.18f, 0.25f, 0.95f, 0, 0, 0, 9.0f, 7.5f, 0.45f, 0.65f, 130.0f, 320.0f);
  b.add_mid_bilat("Sternum", "TA2:1172", "Manubrium sterni — Facies posterior", "Posterior Manubrium (Infrahyoids)",
                  "M. sternohyoideus; M. sternothyroideus; Lig. sternoclaviculare posterius",
                  ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
                  0.28f, 0.84f, 0.15f, 0.12f, 0.10f, -0.98f, 0.70f, 0.70f, 0, 14.0f, 6.0f, 0.25f, 0.48f, 150.0f, 120.0f);
  b.add_mid_bilat("Sternum", "TA2:1176", "Corpus sterni — Origo m. pectoralis majoris", "Sternal Pectoralis Major Origin",
                  "M. pectoralis major (pars sternocostalis — anterior sternal half)",
                  ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.28f, 0.42f, 0.88f, 0.22f, 0.10f, 0.97f, 0, 0.98f, 0.18f, 44.0f, 9.5f, 0.42f, 0.62f, 680.0f, 740.0f);
  b.add_mid_bilat("Sternum", "TA2:1177", "Corpus sterni — Facies posterior (Transversus Thoracis)", "Posterior Sternal Body",
                  "M. transversus thoracis (inner thoracic wall expiratory muscle)",
                  ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
                  0.24f, 0.28f, 0.18f, 0.15f, 0, -0.98f, 0, 0.98f, 0.18f, 32.0f, 8.0f, 0.20f, 0.42f, 320.0f, 180.0f);
  b.add_single("XiphoidProcess", "TA2:1178a", "Processus xiphoideus — Facies anterior", "Anterior Xiphoid (Rectus & Linea Alba)",
               "Linea alba; M. rectus abdominis (medial slips); Lig. costoxiphoideum",
               ER::ThoracicCage, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::EpicondyleProcess, 0,
               0.50f, 0.55f, 0.88f, 0, 0, 1.0f, 0, 1.0f, 0, 11.0f, 6.0f, 0.0f, 0.48f, 120.0f, 360.0f);
  b.add_single("XiphoidProcess", "TA2:1178b", "Processus xiphoideus — Facies posterior", "Posterior Xiphoid (Sternal Diaphragm)",
               "Diaphragma (pars sternalis); M. transversus thoracis",
               ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line, 0,
               0.50f, 0.48f, 0.12f, 0, -0.10f, -0.99f, 0, 1.0f, 0, 10.0f, 6.0f, 0.0f, 0.45f, 105.0f, 220.0f);

  // Rib 1: Iconic Lisfranc Scalene Tubercle + Subclavian/Costoclavicular landmarks (5 x 2 = 10)
  b.add_paired("Rib1", "TA2:1165", "Tuberculum musculi scaleni anterioris (Lisfranc)", "Scalene Tubercle of Lisfranc (Rib 1)",
               "M. scalenus anterior (separates subclavian vein anteriorly from subclavian artery posteriorly!)",
               ER::ThoracicCage, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.42f, 0.36f, 0.64f, -0.45f, 0.82f, 0.35f, 0, 0, 0, 7.5f, 5.5f, 1.15f, 0.78f, 95.0f, 240.0f);
  b.add_paired("Rib1", "TA2:1166", "Impressio musculi scaleni medii (Costa I)", "Scalenus Medius Impression (Rib 1)",
               "M. scalenus medius (posterior to sulcus arteriae subclaviae)",
               ER::ThoracicCage, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.76f, 0.62f, 0.36f, 0.25f, 0.94f, -0.22f, 0.35f, 0.45f, -0.82f, 11.0f, 6.5f, 0.65f, 0.68f, 130.0f, 220.0f);
  b.add_paired("Rib1", "TA2:1164", "Impressio lig. costoclavicularis (Costa I)", "Costoclavicular & Subclavius Origin",
               "Lig. costoclaviculare (rhomboid lig); M. subclavius", ER::ThoracicCage, EK::Ligament,
               EH::Fibrocartilaginous, EM::Tuberosity,
               0.24f, 0.18f, 0.88f, 0.10f, 0.92f, 0.38f, 0, 0, 0, 9.0f, 6.0f, 0.55f, 0.72f, 115.0f, 480.0f);
  b.add_paired("Rib1", "TA2:1163", "Margo externus costae I — M. serratus anterior", "Rib 1 Serratus Anterior 1st Slip",
               "M. serratus anterior (1st digitation)", ER::ThoracicCage, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Tuberosity,
               0.88f, 0.46f, 0.52f, 0.96f, 0.25f, 0.12f, 0, 0, 0, 8.5f, 5.0f, 0.45f, 0.58f, 88.0f, 165.0f);
  b.add_paired("Rib1", "TA2:1158", "Tuberculum costae I", "Costal Tubercle (Rib 1)",
               "Lig. costotransversarium laterale; M. levator costae", ER::ThoracicCage, EK::Ligament,
               EH::Fibrocartilaginous, EM::Tubercle,
               0.42f, 0.84f, 0.08f, 0.25f, 0.30f, -0.92f, 0, 0, 0, 6.5f, 5.5f, 0.55f, 0.62f, 74.0f, 290.0f);

  // Rib 2: Iconic Tuberositas m. serrati anterioris (3 x 2 = 6)
  b.add_paired("Rib2", "TA2:1167", "Tuberositas musculi serrati anterioris (Costa II)", "Serratus Anterior Tuberosity (Rib 2)",
               "M. serratus anterior (prominent 1st/2nd digitation rough boss!); M. scalenus posterior",
               ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
               0.88f, 0.48f, 0.48f, 0.92f, 0.32f, 0.20f, 0.25f, -0.25f, 0.93f, 16.0f, 6.5f, 1.05f, 0.82f, 185.0f, 310.0f);
  b.add_paired("Rib2", "TA2:1167p", "Impressio m. scaleni posterioris (Costa II)", "Scalenus Posterior Insertion (Rib 2)",
               "M. scalenus posterior; M. serratus posterior superior", ER::ThoracicCage, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Tubercle,
               0.78f, 0.68f, 0.28f, 0.72f, 0.52f, -0.45f, 0, 0, 0, 9.0f, 5.5f, 0.55f, 0.64f, 95.0f, 195.0f);
  b.add_paired("Rib2", "TA2:1159", "Angulus & Tuberculum costae II", "Rib 2 Costal Angle & Tubercle",
               "Lig. costotransversarium; M. iliocostalis cervicis/thoracis", ER::ThoracicCage, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.82f, 0.08f, 0.35f, 0.20f, -0.91f, 0.85f, -0.35f, 0.38f, 12.0f, 5.0f, 0.45f, 0.58f, 110.0f, 260.0f);

  // Ribs 3..10 (8 ribs x 3 paired sites = 48 sites)
  for (int r = 3; r <= 10; ++r) {
    const std::string bn = "Rib" + std::to_string(r);
    const std::string ta = "TA2:116" + std::to_string(r);
    const char* lat_musc = (r <= 5)
        ? "M. pectoralis minor (R3-R5); M. serratus anterior; Mm. intercostales"
        : ((r <= 8)
               ? "M. serratus anterior (R5-R8); M. obliquus externus abdominis (interdigitating slips)"
               : "M. obliquus externus abdominis; M. latissimus dorsi (R9-R10); M. serratus posterior inferior; Diaphragma");
    b.add_paired(bn.c_str(), (ta + "a").c_str(), ("Angulus costae " + std::to_string(r)).c_str(),
                 ("Rib " + std::to_string(r) + " Costal Angle (Iliocostalis)").c_str(),
                 "M. iliocostalis thoracis; M. longissimus thoracis; Fascia thoracolumbalis",
                 ER::ThoracicCage, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
                 0.62f, 0.72f, 0.08f, 0.38f, 0.15f, -0.91f, 0.75f, -0.55f, 0.35f,
                 14.0f, 5.5f, 0.45f, 0.62f, 125.0f, 240.0f);
    b.add_paired(bn.c_str(), (ta + "l").c_str(), ("Corpus costae " + std::to_string(r) + " — Facies externa").c_str(),
                 ("Rib " + std::to_string(r) + " Lateral Shaft Slip").c_str(),
                 lat_musc, ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
                 0.94f, 0.45f, 0.52f, 0.96f, 0.10f, 0.25f, 0.18f, -0.45f, 0.87f,
                 22.0f, 5.5f, 0.35f, 0.55f, 165.0f, 260.0f);
    b.add_paired(bn.c_str(), (ta + "s").c_str(), ("Sulcus costae " + std::to_string(r)).c_str(),
                 ("Rib " + std::to_string(r) + " Costal Groove & Intercostals").c_str(),
                 (r >= 7) ? "Mm. intercostales externi/interni/intimi; Diaphragma (pars costalis internal)"
                          : "Mm. intercostales externi, interni & intimi",
                 ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Sulcus,
                 0.84f, 0.34f, 0.48f, -0.78f, -0.55f, -0.28f, 0.30f, -0.42f, 0.85f,
                 26.0f, 4.5f, 0.0f, 0.42f, 190.0f, 180.0f);
  }
  // Floating Ribs 11..12 (2 x 2 paired = 8 sites)
  for (int r = 11; r <= 12; ++r) {
    const std::string bn = "Rib" + std::to_string(r);
    b.add_paired(bn.c_str(), (r == 11 ? "TA2:1168a" : "TA2:1169a"),
                 ("Corpus costae " + std::to_string(r) + " — Margo inferior").c_str(),
                 ("Rib " + std::to_string(r) + " Quadratus / Oblique Anchor").c_str(),
                 (r == 12) ? "M. quadratus lumborum; Lig. lumbocostale; Lig. arcuatum laterale; M. latissimus dorsi"
                           : "M. serratus posterior inferior; M. obliquus externus & internus abdominis; M. latissimus dorsi",
                 ER::ThoracicCage, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
                 0.62f, 0.46f, 0.44f, 0.45f, -0.75f, -0.48f, 0.80f, -0.45f, 0.38f,
                 18.0f, 5.0f, 0.30f, 0.58f, 150.0f, 310.0f);
    b.add_paired(bn.c_str(), (r == 11 ? "TA2:1168b" : "TA2:1169b"),
                 ("Facies interna costae " + std::to_string(r)).c_str(),
                 ("Rib " + std::to_string(r) + " Costal Diaphragm & Transversus").c_str(),
                 "Diaphragma (pars costalis); M. transversus abdominis", ER::ThoracicCage, EK::MuscleOrigin,
                 EH::FibrousPeriosteal, EM::Line,
                 0.74f, 0.42f, 0.56f, -0.50f, 0.15f, 0.85f, 0.78f, -0.42f, 0.45f,
                 18.0f, 4.5f, 0.0f, 0.45f, 130.0f, 220.0f);
  }

  // =========================================================================
  // 4. SHOULDER GIRDLE: CLAVICULA & SCAPULA (29 x 2 = 58 sites!)
  // =========================================================================
  // Clavicula_L / Clavicula_R (9 x 2 = 18)
  b.add_paired("Clavicula", "TA2:1184", "Impressio ligamenti costoclavicularis", "Costoclavicular Ligament Impression",
               "Lig. costoclaviculare (rhomboid ligament — rough inferior oval pit!)",
               ER::ShoulderGirdle, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.14f, 0.16f, 0.68f, -0.10f, -0.96f, 0.25f, 0.94f, 0.10f, -0.32f, 12.0f, 6.0f, -0.95f, 0.88f, 155.0f, 680.0f);
  b.add_paired("Clavicula", "TA2:1185a", "Clavicula — Origo m. pectoralis majoris", "Clavicular Pectoralis Major Origin",
               "M. pectoralis major (pars clavicularis — anterior medial half)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.30f, 0.44f, 0.90f, 0.12f, -0.10f, 0.98f, 0.95f, 0.12f, -0.28f, 26.0f, 6.5f, 0.65f, 0.74f, 340.0f, 520.0f);
  b.add_paired("Clavicula", "TA2:1185b", "Clavicula — Origo m. sternocleidomastoidei", "SCM Clavicular Head Origin",
               "M. sternocleidomastoideus (caput claviculare — superior medial third)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.22f, 0.84f, 0.66f, -0.10f, 0.96f, -0.25f, 0.94f, 0.12f, -0.30f, 18.0f, 5.5f, 0.50f, 0.65f, 195.0f, 290.0f);
  b.add_paired("Clavicula", "TA2:1185c", "Sulcus musculi subclavii", "Subclavian Groove (Inferior Shaft)",
               "M. subclavius; Fascia clavipectoralis", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Sulcus,
               0.52f, 0.22f, 0.50f, 0.05f, -0.98f, -0.15f, 0.94f, 0.12f, -0.32f, 24.0f, 4.5f, -0.75f, 0.52f, 210.0f, 145.0f);
  b.add_paired("Clavicula", "TA2:1187", "Tuberculum conoideum claviculae", "Conoid Tubercle (Coracoclavicular Lig)",
               "Lig. conoideum (posterior vertical coracoclavicular load suspender!)",
               ER::ShoulderGirdle, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.74f, 0.28f, 0.14f, 0.15f, -0.76f, -0.63f, 0, 0, 0, 8.0f, 6.5f, 1.45f, 0.86f, 125.0f, 740.0f);
  b.add_paired("Clavicula", "TA2:1188", "Linea trapezoidea claviculae", "Trapezoid Line (Coracoclavicular Lig)",
               "Lig. trapezoideum (anterior oblique coracoclavicular ridge)",
               ER::ShoulderGirdle, EK::Ligament, EH::Fibrocartilaginous, EM::Crest,
               0.85f, 0.26f, 0.42f, 0.22f, -0.94f, 0.24f, 0.82f, 0.12f, 0.56f, 14.0f, 5.0f, 0.95f, 0.82f, 145.0f, 680.0f);
  b.add_paired("Clavicula", "TA2:1189a", "Clavicula — Tuberculum deltoideum", "Deltoid Tubercle (Lateral Anterior)",
               "M. deltoideus (pars clavicularis — anterior lateral third)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tubercle,
               0.82f, 0.52f, 0.72f, 0.25f, 0.05f, 0.96f, 0.85f, 0.12f, 0.50f, 18.0f, 6.0f, 0.78f, 0.78f, 230.0f, 440.0f);
  b.add_paired("Clavicula", "TA2:1189b", "Clavicula — Insertio m. trapezii", "Clavicular Trapezius Insertion",
               "M. trapezius (pars descendens — posterior superior lateral third)",
               ER::ShoulderGirdle, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.84f, 0.76f, 0.18f, 0.15f, 0.65f, -0.74f, 0.85f, 0.15f, 0.50f, 20.0f, 6.0f, 0.65f, 0.74f, 245.0f, 490.0f);
  b.add_paired("Clavicula", "TA2:1186", "Extremitas acromialis — Capsula AC", "Acromioclavicular Capsule Rim",
               "Lig. acromioclaviculare superius/inferius; Capsula AC", ER::ShoulderGirdle, EK::JointCapsule,
               EH::Fibrocartilaginous, EM::Crest,
               0.96f, 0.58f, 0.36f, 0.78f, 0.58f, -0.22f, 0, 0, 0, 8.0f, 6.0f, 0.35f, 0.55f, 110.0f, 520.0f);

  // Scapula_L / Scapula_R (20 x 2 = 40)
  b.add_paired("Scapula", "TA2:1214", "Tuberculum supraglenoidale", "Supraglenoid Tubercle (Biceps Long Head)",
               "M. biceps brachii (caput longum); Labrum glenoidale superius",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
               0.82f, 0.78f, 0.68f, 0.58f, 0.76f, 0.28f, 0, 0, 0, 7.5f, 6.0f, 1.15f, 0.80f, 95.0f, 410.0f);
  b.add_paired("Scapula", "TA2:1215", "Tuberculum infraglenoidale", "Infraglenoid Tubercle (Triceps Long Head)",
               "M. triceps brachii (caput longum — rough triangular boss beneath glenoid!)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
               0.76f, 0.56f, 0.56f, 0.68f, -0.72f, 0.14f, 0.45f, -0.88f, 0.15f, 10.0f, 6.5f, 1.25f, 0.84f, 155.0f, 620.0f);
  b.add_paired("Scapula", "TA2:1213", "Margo glenoidalis — Capsula GH", "Glenohumeral Capsule & Labrum Margin",
               "Labrum glenoidale; Ligg. glenohumeralia sup./med./inf.; Lig. coracohumerale",
               ER::ShoulderGirdle, EK::JointCapsule, EH::Fibrocartilaginous, EM::Crest,
               0.84f, 0.68f, 0.66f, 0.85f, 0.10f, 0.50f, 0, 1.0f, 0, 15.0f, 5.0f, 0.35f, 0.55f, 240.0f, 780.0f);
  b.add_paired("Scapula", "TA2:1217a", "Processus coracoideus — Apex", "Coracoid Process Apex (Conjoint Tendon)",
               "M. biceps brachii (caput breve); M. coracobrachialis",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.76f, 0.86f, 0.94f, 0.38f, -0.12f, 0.92f, 0, 0, 0, 9.0f, 7.0f, 0.85f, 0.78f, 145.0f, 480.0f);
  b.add_paired("Scapula", "TA2:1217b", "Processus coracoideus — Margo medialis", "Coracoid Medial Border (Pec Minor)",
               "M. pectoralis minor (insertion)", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::Fibrocartilaginous, EM::Crest,
               0.64f, 0.86f, 0.86f, -0.68f, 0.48f, 0.55f, 0.62f, 0.15f, 0.77f, 11.0f, 5.5f, 0.65f, 0.72f, 125.0f, 340.0f);
  b.add_paired("Scapula", "TA2:1217c", "Processus coracoideus — Knuckle / Basis", "Coracoid Base (CC & CA Ligaments)",
               "Lig. conoideum; Lig. trapezoideum; Lig. coracoacromiale; Lig. coracohumerale",
               ER::ShoulderGirdle, EK::Ligament, EH::Fibrocartilaginous, EM::Tuberosity,
               0.68f, 0.90f, 0.76f, 0.15f, 0.95f, 0.25f, 0.75f, 0.20f, 0.62f, 13.0f, 6.5f, 0.85f, 0.82f, 190.0f, 920.0f);
  b.add_paired("Scapula", "TA2:1197", "Spina scapulae — Labium superius", "Scapular Spine Superior Lip (Trapezius)",
               "M. trapezius (pars transversa & ascendens)", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.52f, 0.82f, 0.16f, 0.05f, 0.58f, -0.80f, 0.92f, 0.36f, 0.14f, 44.0f, 6.5f, 1.05f, 0.84f, 520.0f, 780.0f);
  b.add_paired("Scapula", "TA2:1198", "Spina scapulae — Labium inferius", "Scapular Spine Inferior Lip (Deltoid)",
               "M. deltoideus (pars spinalis / posterior head)", ER::ShoulderGirdle, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Crest,
               0.56f, 0.76f, 0.14f, 0.08f, -0.52f, -0.85f, 0.92f, 0.36f, 0.14f, 44.0f, 6.5f, 1.15f, 0.86f, 540.0f, 840.0f);
  b.add_paired("Scapula", "TA2:1199", "Tuberculum deltoideum spinae scapulae", "Deltoid Tubercle of Scapular Spine",
               "M. trapezius (pars ascendens tendinous insertion apex)",
               ER::ShoulderGirdle, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.36f, 0.76f, 0.12f, -0.10f, 0.20f, -0.97f, 0, 0, 0, 10.0f, 7.5f, 1.25f, 0.82f, 145.0f, 460.0f);
  b.add_paired("Scapula", "TA2:1200", "Acromion — Margo lateralis & Apex", "Acromion Lateral Rim (Middle Deltoid)",
               "M. deltoideus (pars acromialis — multipennate power abductor!); Lig. coracoacromiale; Lig. AC",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Crest,
               0.92f, 0.92f, 0.56f, 0.84f, 0.35f, 0.42f, 0.30f, 0.18f, 0.94f, 20.0f, 7.5f, 0.95f, 0.84f, 380.0f, 920.0f);
  b.add_paired("Scapula", "TA2:1196", "Fossa supraspinata", "Supraspinous Fossa",
               "M. supraspinatus (medial 2/3 muscular origin); Fascia supraspinata",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.36f, 0.88f, 0.36f, -0.15f, 0.75f, -0.64f, 0.92f, 0.25f, 0.28f, 32.0f, 14.0f, -0.65f, 0.45f, 880.0f, 520.0f);
  b.add_paired("Scapula", "TA2:1201", "Fossa infraspinata", "Infraspinous Fossa",
               "M. infraspinatus (broad multipennate origin); Fascia infraspinata",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.36f, 0.46f, 0.24f, -0.18f, -0.15f, -0.97f, 0.45f, 0.88f, 0.15f, 42.0f, 22.0f, -0.55f, 0.50f, 2400.0f, 780.0f);
  b.add_paired("Scapula", "TA2:1194", "Fossa subscapularis — Lineae musculares", "Subscapular Fossa Intramuscular Ridges",
               "M. subscapularis (oblique multipennate tendinous septa ridges!)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.38f, 0.48f, 0.42f, -0.20f, -0.10f, 0.97f, 0.82f, 0.52f, 0.22f, 38.0f, 18.0f, 0.65f, 0.68f, 2600.0f, 1150.0f);
  b.add_paired("Scapula", "TA2:1209", "Angulus superior scapulae", "Superior Angle of Scapula (Levator)",
               "M. levator scapulae (principal superior-angle insertion)",
               ER::ShoulderGirdle, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::EpicondyleProcess,
               0.08f, 0.92f, 0.34f, -0.82f, 0.52f, -0.22f, 0, 0, 0, 11.0f, 7.0f, 0.75f, 0.72f, 165.0f, 340.0f);
  b.add_paired("Scapula", "TA2:1203a", "Margo medialis — Trigonum spinae", "Medial Border Root of Spine (Rhomboid Minor)",
               "M. rhomboideus minor", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.06f, 0.72f, 0.20f, -0.88f, 0.08f, -0.46f, 0.10f, 0.98f, 0.14f, 14.0f, 5.5f, 0.65f, 0.70f, 145.0f, 260.0f);
  b.add_paired("Scapula", "TA2:1203b", "Margo medialis inferior", "Lower Medial Border (Rhomboid Major)",
               "M. rhomboideus major (fibrous arch insertion)", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.08f, 0.36f, 0.22f, -0.86f, -0.15f, -0.48f, 0.18f, 0.97f, 0.12f, 34.0f, 6.0f, 0.72f, 0.74f, 340.0f, 480.0f);
  b.add_paired("Scapula", "TA2:1203c", "Margo medialis — Facies costalis (Serratus)", "Anterior Medial Border (Serratus Anterior)",
               "M. serratus anterior (inferior angle & entire anterior vertebral border!)",
               ER::ShoulderGirdle, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.10f, 0.34f, 0.36f, -0.78f, -0.18f, 0.60f, 0.20f, 0.96f, 0.14f, 42.0f, 7.5f, 0.62f, 0.72f, 580.0f, 760.0f);
  b.add_paired("Scapula", "TA2:1208", "Angulus inferior scapulae", "Inferior Angle (Teres Major & Latissimus)",
               "M. teres major (oval posterior boss); M. latissimus dorsi (scapular slip)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
               0.24f, 0.08f, 0.28f, 0.35f, -0.62f, -0.70f, 0.55f, 0.78f, 0.28f, 16.0f, 10.0f, 0.95f, 0.80f, 320.0f, 540.0f);
  b.add_paired("Scapula", "TA2:1204", "Margo lateralis scapulae", "Lateral (Axillary) Border (Teres Minor)",
               "M. teres minor (upper 2/3 posterior pillar); M. teres major (lower 1/3)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.54f, 0.36f, 0.42f, 0.78f, -0.40f, -0.48f, 0.55f, 0.80f, 0.22f, 34.0f, 7.5f, 0.85f, 0.76f, 420.0f, 460.0f);
  b.add_paired("Scapula", "TA2:1206", "Incisura scapulae", "Suprascapular Notch (Omohyoid & STSL)",
               "Lig. transversum scapulae superius; M. omohyoideus (venter inferior)",
               ER::ShoulderGirdle, EK::Ligament, EH::FibrousPeriosteal, EM::Sulcus,
               0.48f, 0.90f, 0.56f, -0.10f, 0.96f, 0.25f, 0, 0, 0, 8.0f, 5.0f, -0.45f, 0.50f, 65.0f, 110.0f);

  // =========================================================================
  // 5. ARM & FOREARM: HUMERUS, RADIUS & ULNA (42 x 2 = 84 sites!)
  // =========================================================================
  // Humerus_L / Humerus_R (21 x 2 = 42)
  b.add_paired("Humerus", "TA2:1224a", "Tuberculum majus — Impressio superior", "Greater Tubercle Superior Facet (Supraspinatus)",
               "M. supraspinatus (primary rotator-cuff abduction footprint!)",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.76f, 0.97f, 0.54f, 0.58f, 0.78f, 0.22f, 0, 0, 0, 10.0f, 7.5f, 0.85f, 0.82f, 175.0f, 680.0f);
  b.add_paired("Humerus", "TA2:1224b", "Tuberculum majus — Impressio media", "Greater Tubercle Middle Facet (Infraspinatus)",
               "M. infraspinatus (primary external rotator footprint)",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.82f, 0.95f, 0.36f, 0.78f, 0.32f, -0.54f, 0, 0, 0, 11.0f, 7.5f, 0.85f, 0.82f, 210.0f, 720.0f);
  b.add_paired("Humerus", "TA2:1224c", "Tuberculum majus — Impressio inferior", "Greater Tubercle Inferior Facet (Teres Minor)",
               "M. teres minor", ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.78f, 0.91f, 0.26f, 0.65f, -0.18f, -0.74f, 0, 0, 0, 9.0f, 6.5f, 0.75f, 0.76f, 135.0f, 340.0f);
  b.add_paired("Humerus", "TA2:1225", "Tuberculum minus humeri", "Lesser Tubercle (Subscapularis)",
               "M. subscapularis (largest rotator-cuff muscle!); Lig. transversum humeri",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.46f, 0.92f, 0.88f, -0.18f, 0.15f, 0.97f, 0, 0, 0, 11.0f, 8.5f, 1.15f, 0.85f, 260.0f, 1150.0f);
  b.add_paired("Humerus", "TA2:1226", "Sulcus intertubercularis (Bicipitalis)", "Intertubercular (Bicipital) Groove",
               "Tendo capitis longi m. bicipitis brachii (gliding pulley); M. latissimus dorsi (floor)",
               ER::ArmForearm, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.60f, 0.88f, 0.88f, 0.22f, 0.05f, 0.97f, 0.05f, 0.99f, 0.08f, 24.0f, 5.0f, -0.65f, 0.45f, 220.0f, 440.0f);
  b.add_paired("Humerus", "TA2:1227", "Crista tuberculi majoris (Lateral Lip)", "Crest of Greater Tubercle (Pectoralis Major)",
               "M. pectoralis major (bilaminar folded power tendon insertion!)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.68f, 0.80f, 0.84f, 0.46f, 0.0, 0.88f, 0.08f, 0.99f, 0.06f, 28.0f, 5.5f, 1.05f, 0.86f, 310.0f, 1350.0f);
  b.add_paired("Humerus", "TA2:1228", "Crista tuberculi minoris (Medial Lip)", "Crest of Lesser Tubercle (Teres Major)",
               "M. teres major (medial bicipital lip)", ER::ArmForearm, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.48f, 0.80f, 0.78f, -0.45f, 0.0, 0.89f, 0.06f, 0.99f, 0.06f, 24.0f, 5.0f, 0.90f, 0.80f, 220.0f, 640.0f);
  b.add_paired("Humerus", "TA2:1234", "Tuberositas deltoidea", "Deltoid Tuberosity (V-Shaped Boss)",
               "M. deltoideus (all three heads converging into rugged lateral V-crest!)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.78f, 0.56f, 0.56f, 0.94f, 0.0, 0.34f, 0.06f, 0.99f, 0.08f, 26.0f, 8.5f, 0.75f, 0.92f, 460.0f, 1450.0f);
  b.add_paired("Humerus", "TA2:1233", "Impressio m. coracobrachialis", "Coracobrachialis Mid-Medial Impression",
               "M. coracobrachialis (mid-medial shaft opposite deltoid tuberosity)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Line,
               0.34f, 0.54f, 0.52f, -0.96f, 0.0, 0.25f, 0, 1.0f, 0, 20.0f, 5.5f, 0.55f, 0.68f, 185.0f, 290.0f);
  b.add_paired("Humerus", "TA2:1235", "Sulcus nervi radialis (Spiral Groove)", "Radial Spiral Groove & Triceps Borders",
               "M. triceps brachii (caput laterale above, caput mediale below); N. radialis track",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Sulcus,
               0.58f, 0.52f, 0.22f, 0.42f, 0.0, -0.90f, 0.48f, -0.86f, 0.15f, 34.0f, 7.5f, -0.75f, 0.54f, 480.0f, 620.0f);
  b.add_paired("Humerus", "TA2:1232", "Facies anteromedialis/lateralis (Brachialis)", "Distal Anterior Shaft (Brachialis Origin)",
               "M. brachialis (broad lower half anterior humeral shaft)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.54f, 0.30f, 0.76f, 0.10f, 0.0, 0.99f, 0, 1.0f, 0, 38.0f, 13.0f, 0.25f, 0.52f, 980.0f, 780.0f);
  b.add_paired("Humerus", "TA2:1231", "Crista supracondylaris lateralis", "Lateral Supracondylar Ridge",
               "M. brachioradialis (upper 2/3); M. extensor carpi radialis longus (lower 1/3); Lateral septum",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.86f, 0.18f, 0.46f, 0.95f, 0.08f, 0.28f, 0.24f, -0.96f, 0.06f, 30.0f, 5.5f, 1.20f, 0.84f, 320.0f, 460.0f);
  b.add_paired("Humerus", "TA2:1230", "Crista supracondylaris medialis", "Medial Supracondylar Ridge",
               "M. pronator teres (humeral head); Septum intermusculare brachii mediale",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.24f, 0.18f, 0.48f, -0.95f, 0.08f, 0.28f, -0.22f, -0.97f, 0.06f, 26.0f, 5.0f, 0.95f, 0.78f, 240.0f, 340.0f);
  b.add_paired("Humerus", "TA2:1244", "Epicondylus medialis (Common Flexor Origin)", "Medial Epicondyle (Flexor-Pronator)",
               "M. pronator teres; M. FCR; M. palmaris longus; M. FCU; M. FDS; Lig. collaterale ulnare (UCL!)",
               ER::ArmForearm, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.08f, 0.08f, 0.48f, -0.90f, -0.18f, 0.38f, 0, 0, 0, 10.5f, 9.0f, 1.15f, 0.88f, 290.0f, 960.0f);
  b.add_paired("Humerus", "TA2:1245", "Sulcus nervi ulnaris (Cubital Tunnel)", "Ulnar Nerve Groove (Post. Med. Epicondyle)",
               "Retinaculum cubitale (Osborne ligament); N. ulnaris pulley",
               ER::ArmForearm, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.14f, 0.08f, 0.24f, -0.45f, -0.15f, -0.88f, 0.08f, 0.98f, 0.12f, 11.0f, 4.5f, -0.75f, 0.42f, 95.0f, 120.0f);
  b.add_paired("Humerus", "TA2:1246", "Epicondylus lateralis (Common Extensor Origin)", "Lateral Epicondyle (Extensor-Supinator)",
               "M. ECRB; M. EDC; M. EDM; M. ECU; M. supinator; M. anconeus; Lig. collaterale radiale (LCL!)",
               ER::ArmForearm, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.92f, 0.08f, 0.46f, 0.90f, -0.18f, 0.38f, 0, 0, 0, 10.0f, 8.5f, 1.05f, 0.86f, 250.0f, 720.0f);
  b.add_paired("Humerus", "TA2:1242", "Fossa olecrani — Margo capsularis", "Olecranon Fossa & Posterior Capsule",
               "Capsula articularis cubiti (posterior fold); M. articularis cubiti",
               ER::ArmForearm, EK::JointCapsule, EH::FibrousPeriosteal, EM::Fossa,
               0.48f, 0.11f, 0.22f, 0.0, 0.12f, -0.99f, 0, 0, 0, 12.0f, 10.0f, -0.75f, 0.45f, 240.0f, 280.0f);
  b.add_paired("Humerus", "TA2:1240", "Fossa coronoidea & Fossa radialis", "Coronoid & Radial Fossae (Ant. Capsule)",
               "Capsula articularis cubiti (anterior margin)", ER::ArmForearm, EK::JointCapsule,
               EH::FibrousPeriosteal, EM::Fossa,
               0.52f, 0.12f, 0.78f, 0.05f, 0.10f, 0.99f, 1.0f, 0, 0, 14.0f, 8.0f, -0.55f, 0.40f, 220.0f, 260.0f);
  b.add_paired("Humerus", "TA2:1221", "Collum anatomicum humeri — Capsula", "Anatomical Neck (Glenohumeral Capsule)",
               "Capsula articularis humeri (inferior axillary pouch & anterior/posterior bands)",
               ER::ArmForearm, EK::JointCapsule, EH::Fibrocartilaginous, EM::Sulcus,
               0.36f, 0.90f, 0.48f, -0.68f, -0.72f, 0.12f, 0.45f, 0.50f, 0.74f, 18.0f, 5.0f, -0.35f, 0.45f, 260.0f, 640.0f);
  b.add_paired("Humerus", "TA2:1236", "Facies posterior — Caput laterale tricipitis", "Posterior Proximal Crest (Triceps Lateral)",
               "M. triceps brachii (caput laterale linear oblique ridge)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.68f, 0.72f, 0.24f, 0.55f, 0.05f, -0.83f, 0.35f, 0.92f, 0.12f, 28.0f, 5.5f, 0.70f, 0.72f, 280.0f, 680.0f);
  b.add_paired("Humerus", "TA2:1237", "Facies posterior — Caput mediale tricipitis", "Posterior Distal Shaft (Triceps Medial)",
               "M. triceps brachii (caput mediale broad triangular origin)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.48f, 0.34f, 0.22f, -0.10f, 0.0, -0.99f, 0, 1.0f, 0, 36.0f, 11.0f, 0.25f, 0.50f, 680.0f, 590.0f);

  // Radius_L / Radius_R (10 x 2 = 20)
  b.add_paired("Radius", "TA2:1254", "Tuberositas radii (Bicipital Tuberosity)", "Radial Tuberosity (Biceps Brachii)",
               "M. biceps brachii (powerful supinator & elbow flexor tendon!); Bursa bicipitoradialis",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.26f, 0.84f, 0.64f, -0.82f, 0.0, 0.56f, 0, 1.0f, 0, 13.0f, 7.5f, 0.85f, 0.88f, 230.0f, 980.0f);
  b.add_paired("Radius", "TA2:1259a", "Tuberositas pronatoria radii", "Pronator Tuberosity (Mid-Lateral Radius)",
               "M. pronator teres (rough convexity at maximum radial bow!)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.88f, 0.52f, 0.56f, 0.95f, 0.0, 0.30f, 0, 1.0f, 0, 18.0f, 6.0f, 0.95f, 0.84f, 210.0f, 440.0f);
  b.add_paired("Radius", "TA2:1258", "Linea obliqua anterior radii", "Anterior Oblique Line (FDS Radial Head)",
               "M. flexor digitorum superficialis (caput radiale); M. supinator (superior margin)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.48f, 0.72f, 0.86f, 0.22f, 0.0, 0.97f, 0.62f, -0.78f, 0.08f, 24.0f, 4.5f, 0.65f, 0.66f, 195.0f, 340.0f);
  b.add_paired("Radius", "TA2:1256", "Facies lateralis proximalis (Supinator)", "Proximal Lateral Radius (Supinator Wrap)",
               "M. supinator (superficial & deep heads wrapping neck/upper third)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Line,
               0.84f, 0.78f, 0.44f, 0.92f, 0.0, -0.38f, 0, 1.0f, 0, 22.0f, 7.5f, 0.45f, 0.62f, 310.0f, 310.0f);
  b.add_paired("Radius", "TA2:1257", "Facies anterior radii (FPL Origin)", "Anterior Radial Shaft (FPL)",
               "M. flexor pollicis longus (middle half anterior surface)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.52f, 0.42f, 0.86f, 0.05f, 0.0, 0.99f, 0, 1.0f, 0, 36.0f, 7.5f, 0.20f, 0.48f, 410.0f, 290.0f);
  b.add_paired("Radius", "TA2:1260", "Facies posterior radii (APL & EPB)", "Posterior Radial Shaft (APL & EPB)",
               "M. abductor pollicis longus; M. extensor pollicis brevis",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.56f, 0.44f, 0.18f, 0.15f, 0.0, -0.98f, 0, 1.0f, 0, 32.0f, 7.0f, 0.35f, 0.55f, 340.0f, 240.0f);
  b.add_paired("Radius", "TA2:1261", "Margo interosseus radii", "Interosseous Crest of Radius",
               "Membrana interossea antebrachii (central band oblique load transfer!)",
               ER::ArmForearm, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.18f, 0.48f, 0.50f, -0.98f, 0.0, 0.15f, 0, 1.0f, 0, 56.0f, 4.5f, 1.05f, 0.78f, 420.0f, 860.0f);
  b.add_paired("Radius", "TA2:1262", "Facies anterior distalis (Pronator Quadratus)", "Distal Anterior Radius (Pronator Quadratus)",
               "M. pronator quadratus (distal quarter broad insertion)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Fossa,
               0.50f, 0.14f, 0.86f, 0.0, 0.0, 0.99f, 0, 1.0f, 0, 18.0f, 10.0f, -0.35f, 0.52f, 310.0f, 220.0f);
  b.add_paired("Radius", "TA2:1264", "Processus styloideus radii (Base & Apex)", "Radial Styloid (Brachioradialis & RCL)",
               "M. brachioradialis (base); Lig. collaterale carpi radiale; Retinaculum extensorum",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.92f, 0.08f, 0.54f, 0.92f, -0.35f, 0.15f, 0, 1.0f, 0, 11.0f, 6.0f, 0.85f, 0.76f, 145.0f, 420.0f);
  b.add_paired("Radius", "TA2:1265", "Tuberculum dorsale radii (Lister's Tubercle)", "Lister's Dorsal Tubercle (EPL Pulley)",
               "Tendo m. extensoris pollicis longi (3rd dorsal compartment pulley); Retinaculum extensorum",
               ER::ArmForearm, EK::TendonGroove, EH::OsteofibrousGroove, EM::Tubercle,
               0.58f, 0.09f, 0.14f, 0.10f, -0.10f, -0.98f, 0, 1.0f, 0, 9.0f, 5.0f, 1.35f, 0.78f, 95.0f, 210.0f);

  // Ulna_L / Ulna_R (11 x 2 = 22)
  b.add_paired("Ulna", "TA2:1269", "Olecranon — Facies superior & posterior", "Olecranon Process (Triceps Brachii)",
               "M. triceps brachii (massive fibrocartilaginous insertion!); Bursa olecrani",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.50f, 0.96f, 0.22f, 0.0, 0.62f, -0.78f, 1.0f, 0, 0, 13.0f, 9.5f, 1.25f, 0.88f, 340.0f, 1850.0f);
  b.add_paired("Ulna", "TA2:1270", "Facies lateralis olecrani (Anconeus)", "Lateral Olecranon (Anconeus Insertion)",
               "M. anconeus (triangular posterolateral upper ulna)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Fossa,
               0.82f, 0.88f, 0.26f, 0.75f, 0.05f, -0.65f, 0, 1.0f, 0, 18.0f, 7.5f, -0.45f, 0.55f, 210.0f, 165.0f);
  b.add_paired("Ulna", "TA2:1272", "Tuberositas ulnae (Coronoid Base)", "Ulnar Tuberosity (Brachialis Insertion)",
               "M. brachialis (rough triangular prominence below coronoid!); Chorda obliqua",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.48f, 0.82f, 0.88f, 0.0, -0.12f, 0.99f, 0, 1.0f, 0, 14.0f, 8.0f, 0.85f, 0.86f, 260.0f, 840.0f);
  b.add_paired("Ulna", "TA2:1271s", "Tuberculum sublime ulnae", "Sublime Tubercle (Anterior UCL & FDS)",
               "Lig. collaterale ulnare (anterior bundle — valgus elbow stabilizer!); M. FDS ulnar head; M. pronator teres",
               ER::ArmForearm, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.18f, 0.85f, 0.76f, -0.88f, 0.05f, 0.46f, 0, 0, 0, 7.5f, 6.0f, 1.05f, 0.82f, 105.0f, 620.0f);
  b.add_paired("Ulna", "TA2:1275", "Crista musculi supinatoris", "Supinator Crest of Ulna",
               "M. supinator (deep ulnar crest origin); Lig. annulare radii (posterior attachment)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.86f, 0.80f, 0.46f, 0.92f, 0.0, -0.38f, 0, 1.0f, 0, 18.0f, 5.0f, 1.15f, 0.80f, 165.0f, 340.0f);
  b.add_paired("Ulna", "TA2:1278", "Margo posterior ulnae (Subcutaneous Crest)", "Posterior Subcutaneous Border of Ulna",
               "Aponeurosis m. FCU, m. ECU & m. FDP (sharp dorsal palpable crest!)",
               ER::ArmForearm, EK::AponeurosisFascia, EH::FibrousPeriosteal, EM::Crest,
               0.46f, 0.48f, 0.14f, -0.20f, 0.0, -0.98f, 0, 1.0f, 0, 68.0f, 4.5f, 0.95f, 0.78f, 520.0f, 640.0f);
  b.add_paired("Ulna", "TA2:1276", "Facies anterior & medialis ulnae (FDP)", "Anterior/Medial Ulnar Shaft (FDP Origin)",
               "M. flexor digitorum profundus (proximal 3/4 broad origin)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.26f, 0.50f, 0.74f, -0.68f, 0.0, 0.73f, 0, 1.0f, 0, 52.0f, 9.0f, 0.25f, 0.50f, 840.0f, 620.0f);
  b.add_paired("Ulna", "TA2:1277", "Facies posterior ulnae (APL, EPL, EI)", "Posterior Ulnar Shaft (Deep Extensors)",
               "M. abductor pollicis longus; M. extensor pollicis longus; M. extensor indicis",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.68f, 0.42f, 0.22f, 0.52f, 0.0, -0.85f, 0, 1.0f, 0, 48.0f, 6.5f, 0.35f, 0.54f, 460.0f, 280.0f);
  b.add_paired("Ulna", "TA2:1279", "Margo interosseus ulnae", "Interosseous Border of Ulna",
               "Membrana interossea antebrachii", ER::ArmForearm, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest,
               0.88f, 0.50f, 0.52f, 0.98f, 0.0, 0.15f, 0, 1.0f, 0, 56.0f, 4.5f, 1.05f, 0.76f, 410.0f, 840.0f);
  b.add_paired("Ulna", "TA2:1280", "Crista pronatoria ulnae", "Distal Pronator Crest of Ulna",
               "M. pronator quadratus (ulnar origin)", ER::ArmForearm, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Crest,
               0.42f, 0.14f, 0.84f, -0.25f, 0.0, 0.96f, 0, 1.0f, 0, 18.0f, 4.5f, 0.65f, 0.68f, 145.0f, 220.0f);
  b.add_paired("Ulna", "TA2:1283", "Processus styloideus & Fovea ulnae", "Ulnar Styloid & Fovea (TFCC / ECU)",
               "Complexus fibrocartilagineus triangularis (TFCC); Lig. collaterale carpi ulnare; Sulcus m. ECU",
               ER::ArmForearm, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.24f, 0.04f, 0.26f, -0.60f, -0.55f, -0.58f, 0, 1.0f, 0, 7.5f, 5.0f, 0.60f, 0.68f, 82.0f, 360.0f);

  // =========================================================================
  // 6. PELVIS: ILIUM, ISCHIUM & PUBIS (23 x 2 = 46 sites!)
  // =========================================================================
  b.add_paired("Pelvis", "TA2:1330", "Crista iliaca — Labium externum", "Iliac Crest Outer Lip",
               "M. obliquus externus abdominis; M. tensor fasciae latae; M. latissimus dorsi; Fascia lata",
               ER::Pelvis, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.84f, 0.95f, 0.48f, 0.58f, 0.78f, 0.22f, 0.35f, 0.18f, 0.92f, 52.0f, 8.0f, 1.25f, 0.88f, 940.0f, 1450.0f);
  b.add_paired("Pelvis", "TA2:1332", "Crista iliaca — Linea intermedia", "Iliac Crest Intermediate Zone",
               "M. obliquus internus abdominis", ER::Pelvis, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Crest,
               0.80f, 0.98f, 0.50f, 0.18f, 0.98f, 0.10f, 0.35f, 0.18f, 0.92f, 48.0f, 6.0f, 0.85f, 0.76f, 620.0f, 860.0f);
  b.add_paired("Pelvis", "TA2:1333", "Crista iliaca — Labium internum", "Iliac Crest Inner Lip",
               "M. transversus abdominis; M. quadratus lumborum; Fascia thoracolumbalis; M. iliacus",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.74f, 0.94f, 0.48f, -0.55f, 0.80f, 0.22f, 0.35f, 0.18f, 0.92f, 48.0f, 7.0f, 0.95f, 0.80f, 760.0f, 980.0f);
  b.add_paired("Pelvis", "TA2:1331", "Tuberculum iliacum", "Tubercle of Iliac Crest (IT Band)",
               "Tractus iliotibialis; M. gluteus medius aponeurosis (thickest iliac crest boss!)",
               ER::Pelvis, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::Tubercle,
               0.94f, 0.94f, 0.62f, 0.88f, 0.44f, 0.18f, 0.25f, 0.15f, 0.95f, 18.0f, 9.5f, 1.45f, 0.86f, 360.0f, 1180.0f);
  b.add_paired("Pelvis", "TA2:1334", "Spina iliaca anterior superior (ASIS)", "Anterior Superior Iliac Spine (ASIS)",
               "Lig. inguinale (Poupart); M. sartorius; M. tensor fasciae latae (anterior edge)",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.94f, 0.78f, 0.88f, 0.48f, 0.20f, 0.85f, 0, 0, 0, 12.0f, 9.0f, 1.35f, 0.85f, 245.0f, 780.0f);
  b.add_paired("Pelvis", "TA2:1335", "Spina iliaca anterior inferior (AIIS)", "Anterior Inferior Iliac Spine (AIIS)",
               "M. rectus femoris (caput rectum — high-load kicking avulsion site!); Lig. iliofemorale (Y-lig)",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.74f, 0.56f, 0.82f, 0.30f, -0.05f, 0.95f, 0, 0, 0, 11.5f, 8.5f, 1.40f, 0.86f, 235.0f, 1380.0f);
  b.add_paired("Pelvis", "TA2:1335r", "Sulcus supraacetabularis", "Supra-Acetabular Groove (Reflected Rectus)",
               "M. rectus femoris (caput reflexum); Capsula articularis coxae (superior)",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Sulcus,
               0.76f, 0.49f, 0.66f, 0.78f, -0.35f, 0.52f, 0.15f, -0.20f, 0.96f, 16.0f, 6.0f, -0.75f, 0.68f, 195.0f, 720.0f);
  b.add_paired("Pelvis", "TA2:1336", "Spina iliaca posterior superior (PSIS)", "Posterior Superior Iliac Spine (PSIS)",
               "Lig. sacroiliacum posterius longum; M. multifidus; M. gluteus maximus; Fascia thoracolumbalis",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.42f, 0.76f, 0.08f, 0.25f, 0.20f, -0.94f, 0, 0, 0, 13.0f, 9.0f, 1.35f, 0.88f, 280.0f, 1420.0f);
  b.add_paired("Pelvis", "TA2:1337", "Spina iliaca posterior inferior (PIIS)", "Posterior Inferior Iliac Spine (PIIS)",
               "Lig. sacrotuberosum (iliac band); Lig. sacroiliacum posterius",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.40f, 0.58f, 0.14f, 0.20f, -0.30f, -0.93f, 0, 0, 0, 9.5f, 7.0f, 1.05f, 0.80f, 160.0f, 940.0f);
  b.add_paired("Pelvis", "TA2:1339", "Linea glutea anterior", "Anterior Gluteal Line (Gluteus Medius/Minimus)",
               "Boundary crest separating M. gluteus medius (above) & M. gluteus minimus (below)",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.76f, 0.72f, 0.52f, 0.88f, -0.15f, -0.45f, 0.45f, -0.42f, 0.78f, 44.0f, 5.0f, 0.68f, 0.72f, 520.0f, 1650.0f);
  b.add_paired("Pelvis", "TA2:1340", "Linea glutea posterior", "Posterior Gluteal Line (Gluteus Maximus)",
               "M. gluteus maximus (iliac wing posterior crest origin!)",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.54f, 0.76f, 0.20f, 0.72f, 0.05f, -0.69f, 0.25f, 0.94f, -0.22f, 32.0f, 5.5f, 0.78f, 0.78f, 440.0f, 1920.0f);
  b.add_paired("Pelvis", "TA2:1341", "Linea glutea inferior", "Inferior Gluteal Line",
               "Inferior margin of M. gluteus minimus & reflected rectus femoris",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.72f, 0.58f, 0.54f, 0.88f, -0.20f, -0.42f, 0.35f, -0.25f, 0.90f, 32.0f, 4.8f, 0.55f, 0.65f, 340.0f, 840.0f);
  b.add_paired("Pelvis", "TA2:1342", "Fossa iliaca", "Iliac Fossa (Iliacus Origin)",
               "M. iliacus (broad smooth concave internal bowl of ilium!)",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.72f, 0.74f, 0.58f, -0.78f, 0.32f, 0.54f, 0.30f, 0.45f, 0.84f, 42.0f, 26.0f, -0.65f, 0.42f, 3200.0f, 1180.0f);
  b.add_paired("Pelvis", "TA2:1345", "Tuberositas iliaca", "Iliac Tuberosity (Interosseous SI Ligament)",
               "Ligg. sacroiliaca interossea (massive craggy bone-to-bone weight-bearing syndesmosis!)",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::Tuberosity,
               0.42f, 0.74f, 0.22f, -0.82f, 0.15f, -0.55f, 0.20f, 0.88f, 0.42f, 24.0f, 14.0f, 1.55f, 0.96f, 840.0f, 2850.0f);
  b.add_paired("Pelvis", "TA2:1350", "Spina ischiadica", "Ischial Spine (Sacrospinous Lig & Pelvic Floor)",
               "Lig. sacrospinosum; M. gemellus superior; M. coccygeus; M. levator ani (arcus tendineus)",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.36f, 0.38f, 0.30f, -0.75f, 0.10f, -0.65f, 0, 0, 0, 10.0f, 7.0f, 0.85f, 0.80f, 145.0f, 780.0f);
  b.add_paired("Pelvis", "TA2:1352a", "Tuber ischiadicum — Area superolateralis", "Ischial Tuberosity (Semimembranosus)",
               "M. semimembranosus (proximal hamstring tendon footprint!)",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tuberosity,
               0.54f, 0.16f, 0.32f, 0.48f, -0.48f, -0.73f, 0.35f, 0.88f, 0.32f, 16.0f, 11.0f, 0.95f, 0.90f, 360.0f, 2250.0f);
  b.add_paired("Pelvis", "TA2:1352b", "Tuber ischiadicum — Area superomedialis", "Ischial Tuberosity (Conjoint Hamstrings)",
               "M. biceps femoris (caput longum); M. semitendinosus",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tuberosity,
               0.42f, 0.14f, 0.30f, -0.25f, -0.52f, -0.82f, 0.35f, 0.85f, 0.38f, 16.0f, 11.0f, 0.95f, 0.90f, 380.0f, 2400.0f);
  b.add_paired("Pelvis", "TA2:1352c", "Tuber ischiadicum — Area inferior", "Ischial Tuberosity Lower (Adductor Magnus & ST Lig)",
               "M. adductor magnus (ischiocondylar hamstring part); Lig. sacrotuberosum; M. quadratus femoris",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tuberosity,
               0.46f, 0.06f, 0.42f, 0.10f, -0.94f, -0.32f, 0.40f, 0.25f, 0.88f, 18.0f, 11.0f, 0.90f, 0.88f, 440.0f, 1980.0f);
  b.add_paired("Pelvis", "TA2:1351", "Incisura ischiadica minor (Obturator Pulley)", "Lesser Sciatic Notch (Obturator Internus)",
               "Tendo m. obturatorii interni (fibrocartilage pulley); M. gemellus inferior",
               ER::Pelvis, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.42f, 0.26f, 0.28f, 0.25f, 0.10f, -0.96f, 0.40f, 0.88f, 0.25f, 12.0f, 6.0f, -0.65f, 0.42f, 145.0f, 520.0f);
  b.add_paired("Pelvis", "TA2:1356", "Tuberculum pubicum", "Pubic Tubercle (Inguinal Ligament)",
               "Lig. inguinale (medial anchor); M. rectus abdominis (lateral slip); M. cremaster",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.18f, 0.26f, 0.92f, 0.08f, 0.45f, 0.88f, 0, 0, 0, 9.0f, 7.0f, 0.85f, 0.78f, 130.0f, 640.0f);
  b.add_paired("Pelvis", "TA2:1357", "Crista pubica", "Pubic Crest (Rectus Abdominis & Pyramidalis)",
               "M. rectus abdominis (principal inferior anchor!); M. pyramidalis; Conjoint tendon",
               ER::Pelvis, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.10f, 0.27f, 0.94f, -0.10f, 0.78f, 0.62f, 0.95f, -0.12f, -0.28f, 14.0f, 6.0f, 0.85f, 0.76f, 190.0f, 1180.0f);
  b.add_paired("Pelvis", "TA2:1358", "Pecten ossis pubis (Pectineal Line)", "Pectineal Line (Cooper's Lig & Pectineus)",
               "Lig. pectineale (Cooper); M. pectineus; Lig. lacunare (Gimbernat); M. psoas minor",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.36f, 0.34f, 0.78f, 0.15f, 0.85f, 0.50f, 0.76f, 0.38f, -0.52f, 24.0f, 5.0f, 1.05f, 0.78f, 220.0f, 680.0f);
  b.add_paired("Pelvis", "TA2:1361", "Ramus inferior ossis pubis & Corpus", "Anterior Pubic Body & Inferior Ramus (Adductors)",
               "M. adductor longus; M. adductor brevis; M. gracilis; M. obturatorius externus; Crus clitoridis/penis",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Crest,
               0.24f, 0.14f, 0.76f, 0.15f, -0.45f, 0.88f, 0.62f, -0.58f, -0.52f, 26.0f, 8.5f, 0.70f, 0.80f, 480.0f, 1450.0f);

  // =========================================================================
  // 7. THIGH & LEG: FEMUR, PATELLA, TIBIA & FIBULA (52 x 2 = 104 sites!)
  // =========================================================================
  // Femur_L / Femur_R (24 x 2 = 48)
  b.add_paired("Femur", "TA2:1365", "Fovea capitis femoris", "Fovea Capitis (Ligamentum Teres)",
               "Lig. capitis femoris (ligamentum teres — foveal artery & hip micro-stabilizer)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.08f, 0.96f, 0.44f, -0.94f, -0.25f, -0.22f, 0, 0, 0, 7.5f, 6.5f, -0.95f, 0.55f, 115.0f, 340.0f);
  b.add_paired("Femur", "TA2:1367a", "Trochanter major — Apex (Piriformis)", "Greater Trochanter Apex (Piriformis)",
               "M. piriformis (superior medial trochanteric apex insertion)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.82f, 0.94f, 0.42f, 0.25f, 0.94f, -0.22f, 0, 0, 0, 10.0f, 8.0f, 0.85f, 0.80f, 155.0f, 620.0f);
  b.add_paired("Femur", "TA2:1367b", "Trochanter major — Facies anterior (Gluteus Minimus)", "Greater Trochanter Anterior Facet",
               "M. gluteus minimus (anterior trochanteric facet + hip capsule!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.86f, 0.91f, 0.72f, 0.52f, 0.08f, 0.85f, 0.30f, 0.92f, 0.22f, 14.0f, 9.5f, 1.05f, 0.84f, 260.0f, 980.0f);
  b.add_paired("Femur", "TA2:1367c", "Trochanter major — Facies lateralis (Gluteus Medius)", "Greater Trochanter Lateral Facet",
               "M. gluteus medius (superoposterior & lateral oblique ridge — primary single-leg stance stabilizer!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.94f, 0.91f, 0.44f, 0.96f, 0.12f, -0.25f, 0.08f, 0.72f, -0.68f, 18.0f, 10.5f, 1.35f, 0.90f, 440.0f, 2450.0f);
  b.add_paired("Femur", "TA2:1368", "Fossa trochanterica", "Trochanteric Fossa (Short External Rotators)",
               "M. obturatorius externus (deepest floor); M. obturatorius internus; Mm. gemelli sup./inf.",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Fossa,
               0.68f, 0.91f, 0.24f, -0.68f, 0.10f, -0.72f, 0, 1.0f, 0, 11.0f, 7.5f, -1.25f, 0.72f, 195.0f, 680.0f);
  b.add_paired("Femur", "TA2:1372", "Tuberculum quadratum (Crista intertrochanterica)", "Quadrate Tubercle (Quadratus Femoris)",
               "M. quadratus femoris (mid-intertrochanteric crest boss!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tubercle,
               0.66f, 0.87f, 0.14f, 0.20f, 0.0, -0.98f, 0.55f, 0.82f, 0.12f, 11.0f, 7.5f, 1.25f, 0.84f, 175.0f, 460.0f);
  b.add_paired("Femur", "TA2:1370", "Linea intertrochanterica", "Intertrochanteric Line (Iliofemoral Y-Lig)",
               "Lig. iliofemorale (Bigelow — strongest ligament in human body!); M. vastus lateralis & medialis",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Crest,
               0.58f, 0.88f, 0.84f, 0.15f, 0.05f, 0.98f, 0.72f, 0.68f, 0.12f, 28.0f, 7.0f, 1.15f, 0.86f, 420.0f, 3200.0f);
  b.add_paired("Femur", "TA2:1369", "Trochanter minor femoris", "Lesser Trochanter (Iliopsoas Insertion)",
               "M. iliopsoas (M. psoas major & M. iliacus — primary high-load hip flexor!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.34f, 0.82f, 0.24f, -0.78f, 0.10f, -0.62f, 0, 0, 0, 13.0f, 10.5f, 1.35f, 0.90f, 340.0f, 1950.0f);
  b.add_paired("Femur", "TA2:1376", "Tuberositas glutea femoris", "Gluteal Tuberosity (Gluteus Maximus)",
               "M. gluteus maximus (deep lower fibers — rugged posterolateral third-trochanter ridge!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.74f, 0.74f, 0.22f, 0.56f, 0.0, -0.82f, 0.22f, 0.97f, 0.08f, 36.0f, 9.5f, 0.95f, 0.94f, 680.0f, 2650.0f);
  b.add_paired("Femur", "TA2:1377", "Linea pectinea femoris", "Pectineal Line of Femur",
               "M. pectineus (oblique ridge descending from lesser trochanter toward linea aspera)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Line,
               0.44f, 0.75f, 0.22f, -0.32f, 0.0, -0.94f, -0.28f, 0.95f, 0.08f, 26.0f, 5.0f, 0.85f, 0.76f, 240.0f, 540.0f);
  b.add_paired("Femur", "TA2:1374", "Linea aspera — Labium laterale", "Linea Aspera Lateral Lip",
               "M. vastus lateralis; M. biceps femoris (caput breve); M. gluteus maximus; Septum intermusculare laterale",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.60f, 0.50f, 0.20f, 0.42f, 0.0, -0.90f, 0.06f, 0.99f, 0.04f, 88.0f, 6.5f, 0.75f, 0.92f, 1150.0f, 2400.0f);
  b.add_paired("Femur", "TA2:1375", "Linea aspera — Labium mediale", "Linea Aspera Medial Lip",
               "M. vastus medialis; M. adductor longus; M. adductor brevis; M. adductor magnus",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.46f, 0.50f, 0.20f, -0.42f, 0.0, -0.90f, -0.05f, 0.99f, 0.04f, 88.0f, 6.5f, 0.75f, 0.92f, 1180.0f, 2350.0f);
  b.add_paired("Femur", "TA2:1373", "Facies anterior & lateralis (Vastus Intermedius)", "Anterior Femoral Shaft (Vastus Intermedius)",
               "M. vastus intermedius (upper 2/3 broad anterior/lateral shaft)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.56f, 0.52f, 0.84f, 0.25f, 0.0, 0.96f, 0, 1.0f, 0, 82.0f, 16.0f, 0.15f, 0.42f, 2800.0f, 1850.0f);
  b.add_paired("Femur", "TA2:1378", "Linea supracondylaris lateralis", "Lateral Supracondylar Line",
               "M. plantaris; M. gastrocnemius (caput laterale); M. biceps femoris (short head); Lateral septum",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.76f, 0.22f, 0.24f, 0.58f, 0.0, -0.81f, 0.30f, -0.95f, 0.06f, 44.0f, 6.0f, 0.85f, 0.82f, 460.0f, 920.0f);
  b.add_paired("Femur", "TA2:1379", "Linea supracondylaris medialis", "Medial Supracondylar Line (Adductor Hiatus)",
               "M. adductor magnus aponeurosis (interrupted by femoral artery adductor hiatus)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.26f, 0.22f, 0.26f, -0.58f, 0.0, -0.81f, -0.28f, -0.95f, 0.06f, 42.0f, 6.0f, 0.80f, 0.80f, 420.0f, 880.0f);
  b.add_paired("Femur", "TA2:1383", "Tuberculum adductorium femoris", "Adductor Tubercle (Adductor Magnus)",
               "M. adductor magnus (vertical hamstring tendon insertion — sharp medial boss!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.14f, 0.12f, 0.36f, -0.76f, 0.45f, -0.46f, 0, 0, 0, 9.5f, 8.0f, 0.85f, 0.84f, 165.0f, 1120.0f);
  b.add_paired("Femur", "TA2:1382", "Epicondylus medialis femoris", "Medial Femoral Epicondyle (sMCL & MPFL)",
               "Lig. collaterale tibiale (superficial MCL); Lig. patellofemorale mediale (MPFL)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.08f, 0.09f, 0.48f, -0.96f, 0.0, 0.25f, 0, 0, 0, 11.5f, 10.0f, 0.75f, 0.82f, 240.0f, 920.0f);
  b.add_paired("Femur", "TA2:1385", "Epicondylus lateralis femoris", "Lateral Femoral Epicondyle (LCL & Gastroc)",
               "Lig. collaterale fibulare (LCL); M. gastrocnemius (caput laterale)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.92f, 0.09f, 0.44f, 0.96f, 0.0, -0.22f, 0, 0, 0, 11.0f, 9.5f, 0.75f, 0.82f, 220.0f, 780.0f);
  b.add_paired("Femur", "TA2:1386", "Sulcus popliteus femoris", "Popliteal Groove (Popliteus Tendon)",
               "Tendo m. poplitei (intracapsular oblique groove inferior to lateral epicondyle!)",
               ER::ThighLeg, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.90f, 0.06f, 0.36f, 0.92f, -0.20f, -0.32f, 0.12f, 0.52f, 0.84f, 14.0f, 5.5f, -0.65f, 0.52f, 145.0f, 420.0f);
  b.add_paired("Femur", "TA2:1388a", "Fossa intercondylaris — Paries lateralis (ACL)", "ACL Femoral Footprint (Resident's Ridge)",
               "Lig. cruciatum anterius (ACL AM & PL bundles — posteromedial lateral condyle wall!)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.62f, 0.07f, 0.26f, -0.82f, -0.25f, 0.50f, 0, 0, 0, 9.5f, 7.0f, 0.0f, 0.75f, 155.0f, 2160.0f);
  b.add_paired("Femur", "TA2:1388b", "Fossa intercondylaris — Paries medialis (PCL)", "PCL Femoral Footprint",
               "Lig. cruciatum posterius (PCL AL & PM bundles — anterolateral medial condyle wall!)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.38f, 0.07f, 0.34f, 0.82f, -0.25f, 0.50f, 0, 0, 0, 10.5f, 7.5f, 0.0f, 0.75f, 195.0f, 2650.0f);
  b.add_paired("Femur", "TA2:1381g", "Tuberculum gastrocnemii mediale", "Medial Gastrocnemius Supracondylar Tubercle",
               "M. gastrocnemius (caput mediale — rough posteromedial boss above condyle!)",
               ER::ThighLeg, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tuberosity,
               0.26f, 0.13f, 0.22f, -0.28f, 0.10f, -0.95f, 0, 0, 0, 12.0f, 9.0f, 1.15f, 0.84f, 260.0f, 1480.0f);
  b.add_paired("Femur", "TA2:1380a", "Facies anterior distalis (Articularis Genus)", "Suprapatellar Shaft (Articularis Genus)",
               "M. articularis genus (retracts suprapatellar bursa during knee extension)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.50f, 0.18f, 0.84f, 0.0, 0.0, 0.99f, 1.0f, 0, 0, 16.0f, 8.0f, 0.15f, 0.40f, 220.0f, 140.0f);
  b.add_paired("Femur", "TA2:1371", "Crista intertrochanterica — Capsula posterior", "Posterior Intertrochanteric Crest",
               "Thick posterior buttress connecting greater & lesser trochanters",
               ER::ThighLeg, EK::JointCapsule, EH::FibrousPeriosteal, EM::Crest,
               0.58f, 0.86f, 0.18f, 0.15f, 0.05f, -0.98f, 0.65f, 0.75f, 0.08f, 26.0f, 6.5f, 0.95f, 0.76f, 340.0f, 1100.0f);

  // Patella_L / Patella_R (4 x 2 = 8)
  b.add_paired("Patella", "TA2:1391", "Basis patellae (Quadriceps Tendon)", "Patellar Base (Quadriceps Insertion)",
               "Tendo m. quadricipitis femoris (rectus femoris, vastus intermedius, lateralis & medialis)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.50f, 0.94f, 0.62f, 0.0, 0.92f, 0.38f, 1.0f, 0, 0, 16.0f, 7.5f, 0.75f, 0.84f, 340.0f, 5200.0f);
  b.add_paired("Patella", "TA2:1392", "Apex patellae (Patellar Ligament)", "Patellar Apex (Patellar Ligament Origin)",
               "Lig. patellae (rough inferior non-articular beak — jumper's knee site!)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.50f, 0.08f, 0.52f, 0.0, -0.92f, 0.38f, 0, 0, 0, 11.0f, 7.5f, 0.75f, 0.86f, 220.0f, 4800.0f);
  b.add_paired("Patella", "TA2:1393m", "Margo medialis patellae (MPFL & VMO)", "Medial Patellar Margin (MPFL & VMO)",
               "Lig. patellofemorale mediale (MPFL); M. vastus medialis obliquus (VMO); Medial retinaculum",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Crest,
               0.08f, 0.60f, 0.56f, -0.92f, 0.25f, 0.28f, 0, 1.0f, 0, 13.0f, 5.5f, 0.40f, 0.72f, 165.0f, 780.0f);
  b.add_paired("Patella", "TA2:1393l", "Margo lateralis patellae (Lateral Retinaculum)", "Lateral Patellar Margin",
               "Retinaculum patellae laterale; Tractus iliotibialis; M. vastus lateralis",
               ER::ThighLeg, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.92f, 0.60f, 0.56f, 0.92f, 0.25f, 0.28f, 0, 1.0f, 0, 13.0f, 5.5f, 0.40f, 0.70f, 165.0f, 680.0f);

  // Tibia_L / Tibia_R (16 x 2 = 32)
  b.add_paired("Tibia", "TA2:1407", "Tuberositas tibiae", "Tibial Tuberosity (Patellar Tendon)",
               "Lig. patellae (massive fibrocartilaginous apophysis — Osgood-Schlatter / extensor chain!)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Tuberosity,
               0.54f, 0.84f, 0.94f, 0.12f, -0.05f, 0.99f, 0, 1.0f, 0, 18.0f, 11.0f, 0.95f, 0.92f, 440.0f, 5400.0f);
  b.add_paired("Tibia", "TA2:1401g", "Tuberculum tractus iliotibialis (Gerdy's)", "Gerdy's Tubercle (Iliotibial Tract)",
               "Tractus iliotibialis (IT band — anterolateral tibial plateau stabilizer!)",
               ER::ThighLeg, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::Tubercle,
               0.86f, 0.90f, 0.80f, 0.72f, 0.08f, 0.68f, 0, 0, 0, 11.0f, 9.0f, 0.90f, 0.86f, 210.0f, 1180.0f);
  b.add_paired("Tibia", "TA2:1405a", "Area intercondylaris anterior (ACL)", "Anterior Intercondylar Area (ACL & Menisci)",
               "Lig. cruciatum anterius (ACL tibial footprint); Anterior horns of medial & lateral menisci",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.48f, 0.98f, 0.66f, 0.0, 0.98f, 0.18f, 0, 0, 0, 11.0f, 8.5f, 0.0f, 0.74f, 190.0f, 2160.0f);
  b.add_paired("Tibia", "TA2:1406", "Area intercondylaris posterior (PCL)", "Posterior Intercondylar Area (PCL)",
               "Lig. cruciatum posterius (PCL tibial shelf); Posterior roots of medial & lateral menisci",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.48f, 0.94f, 0.14f, 0.0, 0.45f, -0.89f, 0, 0, 0, 11.0f, 9.0f, -0.55f, 0.76f, 210.0f, 2650.0f);
  b.add_paired("Tibia", "TA2:1400s", "Sulcus m. semimembranosi (Condylus medialis)", "Posteromedial Tibial Groove (Semimembranosus)",
               "M. semimembranosus (direct arm & oblique popliteal ligament expansion!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Sulcus,
               0.14f, 0.92f, 0.28f, -0.78f, -0.10f, -0.62f, 0.45f, -0.20f, 0.86f, 14.0f, 6.0f, -0.85f, 0.68f, 185.0f, 1150.0f);
  b.add_paired("Tibia", "TA2:1409p", "Pes anserinus (Proximal Medial Tibia)", "Pes Anserinus Insertion (Goose's Foot)",
               "M. sartorius; M. gracilis; M. semitendinosus (conjoint anteromedial tibial aponeurosis!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.24f, 0.80f, 0.74f, -0.86f, 0.0, 0.50f, 0, 1.0f, 0, 22.0f, 10.5f, 0.80f, 0.84f, 440.0f, 1120.0f);
  b.add_paired("Tibia", "TA2:1409m", "Insertio ligamenti collateralis tibialis", "Distal sMCL Tibial Insertion",
               "Lig. collaterale tibiale (superficial MCL — 6 cm below joint line posterior to pes anserinus)",
               ER::ThighLeg, EK::Ligament, EH::FibrousPeriosteal, EM::Line,
               0.22f, 0.78f, 0.44f, -0.96f, 0.0, -0.25f, 0, 1.0f, 0, 20.0f, 7.0f, 0.55f, 0.72f, 240.0f, 920.0f);
  b.add_paired("Tibia", "TA2:1413", "Linea musculi solei", "Soleal Line (Posterior Tibial Oblique Crest)",
               "M. soleus (fibrous arch & tibial origin); M. popliteus (insertion triangle above); Fascia poplitea",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.48f, 0.76f, 0.20f, -0.18f, 0.0, -0.98f, 0.56f, 0.82f, 0.08f, 42.0f, 6.5f, 0.95f, 0.86f, 480.0f, 1950.0f);
  b.add_paired("Tibia", "TA2:1414", "Margo anterior tibiae (Shin Crest)", "Anterior Tibial Crest",
               "Fascia cruris (sharp subcutaneous anterior shin ridge!)",
               ER::ThighLeg, EK::AponeurosisFascia, EH::FibrousPeriosteal, EM::Crest,
               0.52f, 0.52f, 0.88f, 0.12f, 0.0, 0.99f, 0, 1.0f, 0, 96.0f, 5.5f, 0.65f, 0.72f, 880.0f, 640.0f);
  b.add_paired("Tibia", "TA2:1410", "Facies lateralis tibiae (Tibialis Anterior)", "Lateral Tibial Shaft (Tibialis Anterior)",
               "M. tibialis anterior (proximal 2/3 concave lateral surface + interosseous membrane)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.74f, 0.58f, 0.60f, 0.88f, 0.0, 0.46f, 0, 1.0f, 0, 74.0f, 12.0f, -0.45f, 0.52f, 1450.0f, 920.0f);
  b.add_paired("Tibia", "TA2:1412a", "Facies posterior medialis (FDL Origin)", "Posterior Medial Shaft (FDL)",
               "M. flexor digitorum longus (medial to vertical tibial line below soleal line)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.36f, 0.46f, 0.22f, -0.45f, 0.0, -0.89f, 0, 1.0f, 0, 56.0f, 8.0f, 0.30f, 0.56f, 680.0f, 520.0f);
  b.add_paired("Tibia", "TA2:1412b", "Facies posterior lateralis (Tibialis Posterior)", "Posterior Lateral Shaft (Tibialis Posterior)",
               "M. tibialis posterior (deep posterior compartment arch-supporter!)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.64f, 0.52f, 0.22f, 0.45f, 0.0, -0.89f, 0, 1.0f, 0, 62.0f, 8.5f, 0.35f, 0.58f, 760.0f, 1180.0f);
  b.add_paired("Tibia", "TA2:1416", "Margo interosseus tibiae", "Interosseous Border of Tibia",
               "Membrana interossea cruris (tibiofibular load-sharing membrane)",
               ER::ThighLeg, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.82f, 0.50f, 0.44f, 0.96f, 0.0, -0.25f, 0, 1.0f, 0, 88.0f, 4.5f, 0.95f, 0.78f, 640.0f, 1120.0f);
  b.add_paired("Tibia", "TA2:1419", "Malleolus medialis — Colliculi (Deltoid Lig)", "Medial Malleolus (Deltoid Ligament)",
               "Lig. mediale / deltoideum (tibiotalar, tibionavicular & tibiocalcaneal bands); Flexor retinaculum",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.14f, 0.04f, 0.48f, -0.86f, -0.48f, 0.12f, 0, 0, 0, 11.0f, 7.5f, 0.75f, 0.80f, 210.0f, 1450.0f);
  b.add_paired("Tibia", "TA2:1420", "Sulcus malleolaris tibiae", "Posterior Medial Malleolar Groove",
               "Tendo m. tibialis posterioris & m. FDL (retromalleolar fibrocartilage pulley!)",
               ER::ThighLeg, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.24f, 0.07f, 0.16f, -0.35f, -0.10f, -0.93f, 0.18f, 0.98f, 0.08f, 14.0f, 5.5f, -0.85f, 0.44f, 145.0f, 840.0f);
  b.add_paired("Tibia", "TA2:1422", "Incisura fibularis tibiae (Syndesmosis)", "Distal Tibiofibular Syndesmosis (Chaput/Volkmann)",
               "Lig. tibiofibulare anterius (AITFL / Chaput tubercle) & posterius (PITFL / Volkmann)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.88f, 0.07f, 0.62f, 0.86f, -0.15f, 0.48f, 0, 1.0f, 0, 13.0f, 7.5f, 0.85f, 0.82f, 230.0f, 1380.0f);

  // Fibula_L / Fibula_R (8 x 2 = 16)
  b.add_paired("Fibula", "TA2:1427", "Apex capitis fibulae (Fibular Styloid)", "Fibular Styloid Process (Biceps Femoris & LCL)",
               "M. biceps femoris (conjoint insertion!); Lig. collaterale fibulare (LCL); Lig. popliteum arcuatum",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.62f, 0.97f, 0.34f, 0.52f, 0.72f, -0.45f, 0, 0, 0, 10.0f, 7.5f, 0.85f, 0.86f, 195.0f, 1350.0f);
  b.add_paired("Fibula", "TA2:1430a", "Caput & Facies lateralis proximalis (Fibularis Longus)", "Proximal Lateral Fibula (Fibularis Longus)",
               "M. fibularis longus (upper 2/3 lateral shaft); M. soleus (upper posterior head/neck)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.84f, 0.76f, 0.46f, 0.94f, 0.0, -0.32f, 0, 1.0f, 0, 62.0f, 7.0f, 0.45f, 0.64f, 680.0f, 940.0f);
  b.add_paired("Fibula", "TA2:1430b", "Facies lateralis distalis (Fibularis Brevis)", "Distal Lateral Fibula (Fibularis Brevis)",
               "M. fibularis brevis (lower 2/3 lateral fibular surface)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.84f, 0.38f, 0.52f, 0.94f, 0.0, 0.32f, 0, 1.0f, 0, 56.0f, 6.5f, 0.35f, 0.58f, 540.0f, 620.0f);
  b.add_paired("Fibula", "TA2:1431", "Facies medialis fibulae (EDL, EHL, Fibularis Tertius)", "Anterior Medial Fibula (Dorsiflexors)",
               "M. extensor digitorum longus; M. extensor hallucis longus; M. fibularis tertius",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.26f, 0.52f, 0.78f, -0.68f, 0.0, 0.73f, 0, 1.0f, 0, 74.0f, 5.5f, 0.30f, 0.52f, 580.0f, 440.0f);
  b.add_paired("Fibula", "TA2:1432", "Facies posterior fibulae (FHL & Tibialis Post.)", "Posterior Fibular Shaft (FHL)",
               "M. flexor hallucis longus (lower 2/3 posterior shaft); M. tibialis posterior (medial crest)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.42f, 0.44f, 0.18f, -0.25f, 0.0, -0.96f, 0, 1.0f, 0, 68.0f, 6.0f, 0.55f, 0.64f, 640.0f, 820.0f);
  b.add_paired("Fibula", "TA2:1433", "Margo interosseus fibulae", "Interosseous Crest of Fibula",
               "Membrana interossea cruris", ER::ThighLeg, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest,
               0.18f, 0.52f, 0.54f, -0.96f, 0.0, 0.25f, 0, 1.0f, 0, 82.0f, 4.0f, 0.80f, 0.74f, 480.0f, 840.0f);
  b.add_paired("Fibula", "TA2:1439", "Fossa malleoli lateralis (ATFL/CFL/PTFL)", "Lateral Malleolar Fossa (Ankle Ligaments)",
               "Lig. talofibulare posterius (PTFL — fossa); Lig. talofibulare anterius (ATFL); Lig. calcaneofibulare (CFL)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.36f, 0.04f, 0.34f, -0.62f, -0.45f, -0.64f, 0, 0, 0, 10.0f, 7.0f, -0.75f, 0.80f, 185.0f, 1280.0f);
  b.add_paired("Fibula", "TA2:1440", "Sulcus malleolaris fibulae (Peroneal Groove)", "Retromalleolar Fibular Tendon Groove",
               "Tendines mm. fibularium longi & brevis; Retinaculum mm. fibularium superius",
               ER::ThighLeg, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.62f, 0.07f, 0.16f, 0.35f, -0.10f, -0.93f, 0.08f, 0.99f, 0.08f, 14.0f, 5.0f, -0.75f, 0.44f, 130.0f, 680.0f);

  // =========================================================================
  // 8. HAND: 8 CARPALS, 5 METACARPALS & PHALANGES (34 x 2 = 68 sites!)
  // =========================================================================
  b.add_paired("HandScaphoid", "TA2:1289", "Tuberculum ossis scaphoidei", "Scaphoid Tubercle",
               "Retinaculum musculorum flexorum (transverse carpal lig); M. abductor pollicis brevis; RCL",
               ER::Hand, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.75f, 0.32f, 0.86f, 0.45f, -0.25f, 0.85f, 0, 0, 0, 5.5f, 4.5f, 0.50f, 0.65f, 48.0f, 220.0f);
  b.add_paired("HandTrapezium", "TA2:1294", "Tuberculum ossis trapezii (Ridge)", "Trapezium Ridge (Thenar & Carpal Tunnel)",
               "Retinaculum flexorum; M. opponens pollicis; M. flexor pollicis brevis; M. abductor pollicis brevis; FCR groove",
               ER::Hand, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Crest,
               0.78f, 0.46f, 0.88f, 0.42f, 0.0, 0.90f, 0, 1.0f, 0, 6.5f, 4.0f, 0.55f, 0.68f, 58.0f, 240.0f);
  b.add_paired("HandPisiform", "TA2:1292", "Os pisiforme (FCU Sesamoid Anchor)", "Pisiform Bone (FCU & ADM Anchor)",
               "M. flexor carpi ulnaris (primary insertion!); M. abductor digiti minimi; Retinaculum flexorum; Ligg. pisohamatum/pisometacarpale",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.24f, 0.50f, 0.88f, -0.35f, 0.0, 0.93f, 0, 0, 0, 6.0f, 5.0f, 0.40f, 0.72f, 65.0f, 380.0f);
  b.add_paired("HandHamata", "TA2:1298", "Hamulus ossis hamati", "Hook of Hamate (Guyon's Canal)",
               "Retinaculum flexorum; M. flexor digiti minimi brevis; M. opponens digiti minimi; Lig. pisohamatum",
               ER::Hand, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.35f, 0.36f, 0.90f, -0.25f, -0.15f, 0.95f, 0, 0, 0, 6.0f, 4.5f, 0.50f, 0.70f, 52.0f, 260.0f);
  b.add_paired("HandTriquetrum", "TA2:1291", "Os triquetrum — Crista ulnaris", "Triquetrum Ulnar Ligament Facet",
               "Lig. collaterale carpi ulnare; TFCC ulnar disc; Lig. radiocarpale dorsale",
               ER::Hand, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.25f, 0.58f, 0.28f, -0.68f, 0.35f, -0.64f, 0, 0, 0, 5.0f, 4.0f, 0.0f, 0.52f, 42.0f, 240.0f);
  b.add_paired("HandCapitatum", "TA2:1296", "Os capitatum — Facies palmaris", "Capitate Palmar Origin (Adductor Pollicis)",
               "M. adductor pollicis (caput obliquum); Lig. carpi radiatum (central keystone!)",
               ER::Hand, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
               0.50f, 0.44f, 0.88f, 0.0, -0.10f, 0.99f, 0, 0, 0, 6.5f, 5.5f, 0.35f, 0.60f, 68.0f, 310.0f);
  b.add_paired("HandLuna", "TA2:1290", "Os lunatum — Margines SL/LT", "Lunate Scapholunate/Lunotriquetral Anchors",
               "Lig. scapholunatum interosseum (SLIL); Lig. lunotriquetrum; Lig. radiolunatum",
               ER::Hand, EK::Ligament, EH::Fibrocartilaginous, EM::Crest,
               0.50f, 0.65f, 0.50f, 0.0, 0.70f, 0.70f, 1.0f, 0, 0, 5.5f, 4.0f, 0.0f, 0.48f, 46.0f, 320.0f);
  b.add_paired("HandTrapezoideum", "TA2:1295", "Os trapezoideum — Facies palmaris", "Trapezoid Palmar Anchor (FPB)",
               "M. flexor pollicis brevis (caput profundum); Lig. trapeziotrapezoideum",
               ER::Hand, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tubercle,
               0.50f, 0.46f, 0.88f, 0.0, 0.0, 0.99f, 0, 0, 0, 4.5f, 4.0f, 0.0f, 0.45f, 35.0f, 140.0f);

  // Metacarpals 1..5 (10 x 2 = 20)
  b.add_paired("HandMeta1", "TA2:1303a", "Basis ossis metacarpi I — Tuberculum radiale", "1st Metacarpal Base (APL)",
               "M. abductor pollicis longus (primary radial thumb base insertion!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.82f, 0.86f, 0.56f, 0.88f, 0.35f, 0.32f, 0, 0, 0, 6.5f, 5.0f, 0.55f, 0.72f, 62.0f, 240.0f);
  b.add_paired("HandMeta1", "TA2:1303b", "Corpus ossis metacarpi I — Margo radialis", "1st Metacarpal Radial Crest (Opponens)",
               "M. opponens pollicis (entire anterolateral thumb metacarpal shaft)",
               ER::Hand, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.86f, 0.52f, 0.72f, 0.78f, 0.0, 0.62f, 0, 1.0f, 0, 15.0f, 4.5f, 0.45f, 0.64f, 115.0f, 195.0f);
  b.add_paired("HandMeta2", "TA2:1304a", "Basis ossis metacarpi II — Dorsalis", "2nd Metacarpal Dorsal Base (ECRL)",
               "M. extensor carpi radialis longus (radial wrist extensor!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.74f, 0.88f, 0.16f, 0.45f, 0.25f, -0.85f, 0, 0, 0, 6.5f, 5.0f, 0.55f, 0.72f, 68.0f, 340.0f);
  b.add_paired("HandMeta2", "TA2:1304b", "Basis ossis metacarpi II — Palmaris", "2nd Metacarpal Palmar Base (FCR)",
               "M. flexor carpi radialis (primary wrist flexor insertion!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.62f, 0.88f, 0.86f, 0.25f, 0.20f, 0.94f, 0, 0, 0, 6.5f, 5.0f, 0.50f, 0.70f, 65.0f, 360.0f);
  b.add_paired("HandMeta3", "TA2:1305a", "Processus styloideus ossis metacarpi III", "3rd Metacarpal Styloid (ECRB)",
               "M. extensor carpi radialis brevis (central wrist power extensor!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.76f, 0.92f, 0.16f, 0.45f, 0.45f, -0.77f, 0, 0, 0, 6.5f, 5.0f, 0.60f, 0.74f, 64.0f, 380.0f);
  b.add_paired("HandMeta3", "TA2:1305b", "Crista palmaris ossis metacarpi III", "3rd Metacarpal Palmar Ridge (Adductor Pollicis)",
               "M. adductor pollicis (caput transversum — power key-pinch origin!)",
               ER::Hand, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.50f, 0.88f, 0.10f, 0.0, 0.99f, 0, 1.0f, 0, 18.0f, 4.0f, 0.45f, 0.62f, 110.0f, 290.0f);
  b.add_paired("HandMeta4", "TA2:1306", "Corpus & Basis ossis metacarpi IV", "4th Metacarpal Interosseous Shaft",
               "Mm. interossei dorsales II/III & palmaris II; Lig. metacarpeum transversum profundum",
               ER::Hand, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.50f, 0.52f, 0.50f, 0.50f, 0.0, 0.86f, 0, 1.0f, 0, 18.0f, 4.5f, 0.25f, 0.52f, 105.0f, 160.0f);
  b.add_paired("HandMeta5", "TA2:1307a", "Basis ossis metacarpi V — Tuberculum ulnare", "5th Metacarpal Base Tubercle (ECU)",
               "M. extensor carpi ulnaris; Lig. pisometacarpale", ER::Hand, EK::MuscleInsertion,
               EH::Fibrocartilaginous, EM::Tubercle,
               0.18f, 0.88f, 0.24f, -0.78f, 0.25f, -0.58f, 0, 0, 0, 6.5f, 5.0f, 0.60f, 0.74f, 62.0f, 320.0f);
  b.add_paired("HandMeta5", "TA2:1307b", "Corpus ossis metacarpi V — Margo ulnaris", "5th Metacarpal Ulnar Crest (Opponens DM)",
               "M. opponens digiti minimi (entire ulnar shaft margin)", ER::Hand, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.18f, 0.50f, 0.68f, -0.82f, 0.0, 0.56f, 0, 1.0f, 0, 16.0f, 4.0f, 0.40f, 0.62f, 95.0f, 155.0f);
  b.add_paired("HandThumbSesamoids", "TA2:1319", "Ossa sesamoidea pollicis (Radiale & Ulnare)", "Thumb MCP Sesamoids (FPB & AdP)",
               "M. flexor pollicis brevis (radial); M. adductor pollicis (ulnar); Volar plate",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.50f, 0.85f, 0.0, 0.0, 0.99f, 1.0f, 0, 0, 5.0f, 4.0f, 0.0f, 0.55f, 45.0f, 340.0f);

  // Hand Phalanges: Thumb + Digits 2..5 key flexor/extensor tendon insertions (16 x 2 = 32)
  b.add_paired("HandProxP1", "TA2:1313a", "Basis phalangis proximalis I — Dorsalis", "Thumb PP Dorsal Base (EPB)",
               "M. extensor pollicis brevis; M. abductor pollicis brevis (radial); M. adductor pollicis (ulnar)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.88f, 0.16f, 0.0, 0.25f, -0.96f, 1.0f, 0, 0, 6.0f, 4.0f, 0.30f, 0.62f, 52.0f, 220.0f);
  b.add_paired("HandDistP1", "TA2:1315a", "Basis phalangis distalis I — Palmaris (FPL)", "Thumb DP Palmar Base (FPL)",
               "M. flexor pollicis longus (power pinch terminal tendon!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.50f, 0.82f, 0.88f, 0.0, 0.15f, 0.98f, 1.0f, 0, 0, 5.5f, 4.0f, 0.0f, 0.70f, 48.0f, 360.0f);
  b.add_paired("HandDistP1", "TA2:1315b", "Basis phalangis distalis I — Dorsalis (EPL)", "Thumb DP Dorsal Base (EPL)",
               "M. extensor pollicis longus (terminal thumb extension)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.86f, 0.14f, 0.0, 0.25f, -0.96f, 1.0f, 0, 0, 5.5f, 3.5f, 0.0f, 0.65f, 42.0f, 210.0f);
  for (int d = 2; d <= 5; ++d) {
    const std::string ds = std::to_string(d);
    b.add_paired(("HandProxP" + ds).c_str(), ("TA2:1313p" + ds).c_str(),
                 ("Cristae phalangis proximalis digiti " + ds).c_str(),
                 ("Digit " + ds + " PP Flexor Sheath & Interossei").c_str(),
                 "Vagina fibrosa (A2 pulley lateral crests); Mm. interossei & lumbricales; Collateral ligs",
                 ER::Hand, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                 0.50f, 0.56f, 0.82f, 0.0, 0.0, 0.99f, 0, 1.0f, 0, 11.0f, 3.5f, 0.20f, 0.55f, 65.0f, 240.0f);
    b.add_paired(("HandMidP" + ds).c_str(), ("TA2:1314m" + ds).c_str(),
                 ("Phalanx media digiti " + ds + " (FDS & Central Slip)").c_str(),
                 ("Digit " + ds + " MP FDS Chiasm & Extensor Central Slip").c_str(),
                 "M. flexor digitorum superficialis (Camper's chiasm palmar crests); M. EDC central slip (dorsal base)",
                 ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
                 0.50f, 0.64f, 0.84f, 0.0, 0.0, 0.99f, 0, 1.0f, 0, 7.5f, 3.5f, 0.20f, 0.60f, 52.0f, 280.0f);
    b.add_paired(("HandDistP" + ds).c_str(), ("TA2:1315d" + ds).c_str(),
                 ("Basis phalangis distalis digiti " + ds + " (FDP & EDC)").c_str(),
                 ("Digit " + ds + " DP FDP Flexor & Terminal Extensor").c_str(),
                 "M. flexor digitorum profundus (palmar base — jersey finger site!); M. EDC terminal slip (dorsal base)",
                 ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
                 0.50f, 0.82f, 0.86f, 0.0, 0.15f, 0.98f, 1.0f, 0, 0, 4.5f, 3.5f, 0.0f, 0.65f, 36.0f, 310.0f);
  }

  // =========================================================================
  // 9. FOOT: 7 TARSALS, 5 METATARSALS, SESAMOIDS & PHALANGES (34 x 2 = 68 sites!)
  // =========================================================================
  // Calcaneus (`Cal_L` / `Cal_R`: 8 x 2 = 16)
  b.add_paired("Cal", "TA2:1447", "Tuber calcanei — Area media (Achilles Tendon)", "Calcaneal Tuberosity (Achilles Tendon)",
               "Tendo calcaneus (Achilles: M. gastrocnemius & M. soleus) + M. plantaris (highest tensile load enthesis in foot!)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.50f, 0.44f, 0.04f, 0.0, -0.05f, -0.99f, 1.0f, 0, 0, 13.0f, 10.5f, 1.35f, 0.94f, 480.0f, 4200.0f);
  b.add_paired("Cal", "TA2:1448", "Processus medialis tuberis calcanei", "Medial Calcaneal Process (Plantar Fascia)",
               "Aponeurosis plantaris (classic heel-spur enthesophyte site!); M. abductor hallucis; M. flexor digitorum brevis",
               ER::Foot, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::Tuberosity,
               0.32f, 0.10f, 0.24f, -0.25f, -0.94f, 0.22f, 0.20f, 0.0, 0.98f, 14.0f, 9.0f, 1.20f, 0.90f, 310.0f, 1850.0f);
  b.add_paired("Cal", "TA2:1449", "Processus lateralis tuberis calcanei", "Lateral Calcaneal Process",
               "M. abductor digiti minimi; Lateral band of plantar aponeurosis",
               ER::Foot, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
               0.76f, 0.12f, 0.26f, 0.45f, -0.88f, 0.15f, 0, 0, 0, 9.0f, 7.0f, 0.95f, 0.82f, 165.0f, 640.0f);
  b.add_paired("Cal", "TA2:1451", "Sustentaculum tali (Calcaneus)", "Sustentaculum Tali (Spring & Deltoid Lig)",
               "Lig. calcaneonaviculare plantare (spring lig!); Lig. deltoideum (tibiocalcaneal); Sulcus tendinis m. FHL underneath",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.12f, 0.64f, 0.56f, -0.92f, 0.25f, 0.28f, 0, 0.15f, 0.98f, 11.0f, 7.0f, 0.95f, 0.80f, 220.0f, 1480.0f);
  b.add_paired("Cal", "TA2:1453", "Trochlea fibularis calcanei", "Peroneal Trochlea (Fibularis Pulley)",
               "Retinaculum mm. fibularium inferius (separates fibularis brevis above & fibularis longus below!)",
               ER::Foot, EK::TendonGroove, EH::OsteofibrousGroove, EM::Tubercle,
               0.94f, 0.36f, 0.54f, 0.96f, -0.15f, 0.22f, 0.12f, -0.35f, 0.92f, 10.0f, 6.0f, 1.15f, 0.80f, 130.0f, 580.0f);
  b.add_paired("Cal", "TA2:1450", "Tuberculum calcanei anterius", "Anterior Calcaneal Tubercle (Plantar Ligs)",
               "Lig. plantare longum; Lig. calcaneocuboideum plantare (short plantar arch stabilizer!)",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.52f, 0.14f, 0.78f, 0.0, -0.96f, 0.25f, 0, 0, 1.0f, 11.0f, 7.5f, 0.85f, 0.82f, 210.0f, 1320.0f);
  b.add_paired("Cal", "TA2:1454", "Sinus tarsi & Sulcus calcanei (EDB & Cervical Lig)", "Sinus Tarsi Floor (EDB & Talocalcaneal Lig)",
               "M. extensor digitorum brevis; M. extensor hallucis brevis; Lig. talocalcaneum interosseum; Lig. cervicale",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.74f, 0.68f, 0.72f, 0.45f, 0.84f, 0.28f, 0.72f, 0.15f, 0.68f, 13.0f, 7.5f, -0.75f, 0.74f, 240.0f, 920.0f);
  b.add_paired("Cal", "TA2:1452c", "Facies lateralis calcanei — Tuberculum CFL", "Calcaneal CFL Footprint",
               "Lig. calcaneofibulare (CFL — lateral subtalar/ankle stabilizer)",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.92f, 0.54f, 0.34f, 0.96f, 0.10f, -0.25f, 0, 0, 0, 8.0f, 6.5f, 0.65f, 0.74f, 105.0f, 740.0f);

  // Talus (`Tal_L` / `Tal_R`: 4 x 2 = 8)
  b.add_paired("Tal", "TA2:1443m", "Facies medialis tali (Deep Deltoid)", "Medial Talus (Deep Tibiotalar Lig)",
               "Lig. tibiotalare posterius & anterius (deep deltoid band)", ER::Foot, EK::Ligament,
               EH::Fibrocartilaginous, EM::Fossa,
               0.12f, 0.44f, 0.38f, -0.96f, -0.15f, -0.22f, 0, 0, 0, 9.0f, 7.0f, -0.45f, 0.68f, 145.0f, 1180.0f);
  b.add_paired("Tal", "TA2:1443l", "Collum & Processus lateralis tali (ATFL)", "Lateral Talar Neck (ATFL Footprint)",
               "Lig. talofibulare anterius (ATFL — most commonly sprained ligament in body!)",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.88f, 0.46f, 0.64f, 0.88f, -0.10f, 0.46f, 0, 0, 0, 8.5f, 6.5f, 0.50f, 0.70f, 125.0f, 680.0f);
  b.add_paired("Tal", "TA2:1445", "Sulcus tendinis m. flexoris hallucis longi", "Posterior Talar FHL Groove",
               "Tendo m. flexoris hallucis longi (between medial & lateral posterior tubercles); PTFL",
               ER::Foot, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.42f, 0.32f, 0.08f, -0.18f, -0.20f, -0.96f, -0.25f, 0.94f, 0.20f, 9.0f, 5.0f, -0.70f, 0.50f, 95.0f, 520.0f);
  b.add_paired("Tal", "TA2:1442", "Collum tali — Facies dorsalis", "Dorsal Talar Neck (Talonavicular & Capsule)",
               "Lig. talonaviculare dorsale; Capsula articularis talocruralis anterior",
               ER::Foot, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.72f, 0.76f, 0.0, 0.86f, 0.50f, 1.0f, 0, 0, 11.0f, 6.0f, 0.35f, 0.58f, 130.0f, 540.0f);

  // Navicular, Cuboid, Cuneiforms (`Nav`, `Cub`, `MedCun`, `InterCun`, `LatCun`: 8 x 2 = 16)
  b.add_paired("Nav", "TA2:1461", "Tuberositas ossis navicularis", "Navicular Tuberosity (Tibialis Posterior)",
               "M. tibialis posterior (principal medial longitudinal arch suspender!); Lig. calcaneonaviculare plantare",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.08f, 0.36f, 0.46f, -0.94f, -0.28f, -0.18f, 0, 0, 0, 9.5f, 7.5f, 1.15f, 0.86f, 185.0f, 1420.0f);
  b.add_paired("Nav", "TA2:1460", "Facies dorsalis navicularis", "Dorsal Navicular Ligaments",
               "Lig. talonaviculare; Ligg. cuneonavicularia dorsalia", ER::Foot, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest,
               0.52f, 0.86f, 0.54f, 0.05f, 0.96f, 0.25f, 1.0f, 0, 0, 10.0f, 5.5f, 0.25f, 0.55f, 115.0f, 520.0f);
  b.add_paired("Cub", "TA2:1466", "Tuberositas & Sulcus tendinis m. fibularis longi", "Cuboid Tuberosity & Peroneal Sulcus",
               "Tendo m. fibularis longi (plantar pulley groove!); Lig. plantare longum; M. FHB slip",
               ER::Foot, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.54f, 0.14f, 0.58f, 0.25f, -0.94f, 0.22f, 0.82f, 0.0, 0.56f, 12.0f, 6.0f, -0.75f, 0.72f, 175.0f, 940.0f);
  b.add_paired("Cub", "TA2:1465", "Facies dorsalis cuboidei (Bifurcate Lig)", "Dorsal Cuboid (Bifurcate & Dorsal Ligs)",
               "Lig. bifurcatum (calcaneocuboid band); Ligg. tarsometatarsea dorsalia IV-V",
               ER::Foot, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.86f, 0.44f, 0.20f, 0.96f, -0.18f, 0, 0, 0, 9.0f, 6.0f, 0.25f, 0.52f, 105.0f, 480.0f);
  b.add_paired("MedCun", "TA2:1462m", "Os cuneiforme mediale — Facies medialis", "Medial Cuneiform (Tibialis Anterior)",
               "M. tibialis anterior (medial/plantar primary dorsiflexor insertion!); M. tibialis posterior",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.12f, 0.28f, 0.58f, -0.92f, -0.35f, 0.18f, 0, 0, 1.0f, 10.0f, 6.5f, 0.65f, 0.78f, 145.0f, 960.0f);
  b.add_paired("MedCun", "TA2:1462l", "Os cuneiforme mediale — Lisfranc Facet", "Medial Cuneiform Lisfranc Ligament Anchor",
               "Lig. cuneometatarseum interosseum I (Lisfranc ligament — midfoot keystone!); M. fibularis longus",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.88f, 0.36f, 0.72f, 0.88f, -0.25f, 0.40f, 0, 0, 0, 7.5f, 6.0f, 0.45f, 0.74f, 105.0f, 1280.0f);
  b.add_paired("InterCun", "TA2:1463", "Os cuneiforme intermedium — Plantar/Dorsal", "Intermediate Cuneiform (Tib Post & TMT Ligs)",
               "M. tibialis posterior (plantar slip); Ligg. tarsometatarsea dorsalia & plantaria",
               ER::Foot, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.20f, 0.50f, 0.0, -0.98f, 0.15f, 0, 0, 0, 6.5f, 5.0f, 0.0f, 0.52f, 68.0f, 420.0f);
  b.add_paired("LatCun", "TA2:1464", "Os cuneiforme laterale — Plantaris", "Lateral Cuneiform (FHB & Adductor Hallucis)",
               "M. flexor hallucis brevis; M. adductor hallucis (oblique head); M. tibialis posterior",
               ER::Foot, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
               0.50f, 0.18f, 0.54f, 0.0, -0.98f, 0.15f, 0, 0, 0, 7.5f, 5.5f, 0.25f, 0.60f, 88.0f, 460.0f);

  // Metatarsals 1..5, Sesamoids & Toe Phalanges (14 x 2 = 28)
  b.add_paired("FootMeta1", "TA2:1469a", "Basis ossis metatarsi I — Tuberculum laterale", "1st Metatarsal Plantar-Lateral Base (Fibularis Longus)",
               "M. fibularis longus (plantar first-ray plantarflexor & transverse arch sling!)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.82f, 0.20f, 0.16f, 0.65f, -0.72f, -0.22f, 0, 0, 0, 9.0f, 6.5f, 0.85f, 0.82f, 135.0f, 940.0f);
  b.add_paired("FootMeta1", "TA2:1469b", "Basis ossis metatarsi I — Facies medialis", "1st Metatarsal Medial Base (Tibialis Anterior)",
               "M. tibialis anterior (anterior slip)", ER::Foot, EK::MuscleInsertion,
               EH::Fibrocartilaginous, EM::Tubercle,
               0.14f, 0.36f, 0.16f, -0.92f, -0.28f, -0.25f, 0, 0, 0, 8.0f, 6.0f, 0.60f, 0.74f, 105.0f, 680.0f);
  b.add_paired("FootMeta2", "TA2:1470", "Basis ossis metatarsi II (Lisfranc Insertion)", "2nd Metatarsal Base (Lisfranc Keystone)",
               "Lig. cuneometatarseum interosseum I (Lisfranc lig!); M. adductor hallucis; Mm. interossei dorsales I/II",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.18f, 0.36f, 0.12f, -0.86f, -0.28f, -0.42f, 0, 0, 0, 7.5f, 5.5f, 0.55f, 0.76f, 105.0f, 1280.0f);
  b.add_paired("FootMeta3", "TA2:1471", "Basis & Corpus ossis metatarsi III", "3rd Metatarsal Shaft (Adductor Hallucis & Interossei)",
               "M. adductor hallucis (caput obliquum); Mm. interossei dorsales II/III & plantaris I",
               ER::Foot, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.50f, 0.36f, 0.42f, 0.0, -0.75f, -0.65f, 0, 0, 1.0f, 16.0f, 4.5f, 0.25f, 0.54f, 120.0f, 340.0f);
  b.add_paired("FootMeta4", "TA2:1472", "Basis & Corpus ossis metatarsi IV", "4th Metatarsal Shaft (Interossei)",
               "Mm. interossei dorsales III/IV & plantaris II; M. adductor hallucis (oblique head)",
               ER::Foot, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.50f, 0.36f, 0.42f, 0.0, -0.75f, -0.65f, 0, 0, 1.0f, 15.0f, 4.5f, 0.25f, 0.54f, 115.0f, 310.0f);
  b.add_paired("FootMeta5", "TA2:1473a", "Tuberositas ossis metatarsi V (Styloid)", "5th Metatarsal Tuberosity (Fibularis Brevis)",
               "M. fibularis brevis; Lateral band of plantar aponeurosis (classic Jones/avulsion zone!)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.92f, 0.42f, 0.10f, 0.85f, -0.15f, -0.50f, 0, 0, 0, 9.5f, 7.0f, 1.15f, 0.88f, 160.0f, 920.0f);
  b.add_paired("FootMeta5", "TA2:1473b", "Basis dorsalis ossis metatarsi V (Fibularis Tertius)", "5th Metatarsal Dorsal Base (Fibularis Tertius)",
               "M. fibularis tertius; M. flexor digiti minimi brevis (plantar base)",
               ER::Foot, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tubercle,
               0.62f, 0.84f, 0.24f, 0.25f, 0.95f, -0.18f, 0, 0, 0, 8.5f, 5.5f, 0.45f, 0.65f, 95.0f, 320.0f);
  b.add_paired("FootSesaMed", "TA2:1487m", "Os sesamoideum mediale (Tibiale) hallucis", "Medial Hallux Sesamoid (FHB & AbdH)",
               "M. flexor hallucis brevis (medial head); M. abductor hallucis; Plantar plate",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.30f, 0.50f, 0.0, -0.96f, 0.25f, 0, 0, 0, 5.5f, 4.5f, 0.0f, 0.60f, 58.0f, 680.0f);
  b.add_paired("FootSesaLat", "TA2:1487l", "Os sesamoideum laterale (Fibulare) hallucis", "Lateral Hallux Sesamoid (FHB & AddH)",
               "M. flexor hallucis brevis (lateral head); M. adductor hallucis (oblique & transverse heads)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.30f, 0.50f, 0.0, -0.96f, 0.25f, 0, 0, 0, 5.5f, 4.5f, 0.0f, 0.60f, 56.0f, 640.0f);
  b.add_paired("FootProxP1", "TA2:1481a", "Basis phalangis proximalis I (EHB & Intrinsics)", "Hallux PP Base (EHB, AbdH & AddH)",
               "M. extensor hallucis brevis (dorsal); M. abductor hallucis (medial); M. adductor hallucis (lateral)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.78f, 0.16f, 0.0, 0.85f, -0.52f, 1.0f, 0, 0, 7.5f, 5.0f, 0.35f, 0.68f, 82.0f, 440.0f);
  b.add_paired("FootDistP1", "TA2:1483a", "Basis phalangis distalis I — Plantaris (FHL)", "Hallux DP Plantar Base (FHL Push-Off)",
               "M. flexor hallucis longus (primary toe-off sprint propellant tendon!)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.50f, 0.18f, 0.18f, 0.0, -0.94f, -0.32f, 1.0f, 0, 0, 6.5f, 4.5f, 0.0f, 0.74f, 68.0f, 860.0f);
  b.add_paired("FootDistP1", "TA2:1483b", "Basis phalangis distalis I — Dorsalis (EHL)", "Hallux DP Dorsal Base (EHL)",
               "M. extensor hallucis longus", ER::Foot, EK::MuscleInsertion,
               EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.84f, 0.18f, 0.0, 0.92f, -0.38f, 1.0f, 0, 0, 6.0f, 4.5f, 0.0f, 0.68f, 56.0f, 380.0f);
  b.add_paired("FootDistP2", "TA2:1483t2", "Basis phalangis distalis II (FDL & EDL)", "Toe 2 DP Flexor & Extensor Insertion",
               "M. flexor digitorum longus (plantar); M. extensor digitorum longus (dorsal)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.24f, 0.18f, 0.0, -0.92f, -0.38f, 0, 0, 0, 4.5f, 3.5f, 0.0f, 0.58f, 34.0f, 220.0f);
  b.add_paired("FootMidP2", "TA2:1482t2", "Phalanx media II (FDB & EDB)", "Toe 2 MP FDB & Extensor Hood",
               "M. flexor digitorum brevis (split plantar slips); M. extensor digitorum brevis",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.50f, 0.28f, 0.38f, 0.0, -0.95f, -0.25f, 0, 0, 0, 4.5f, 3.5f, 0.0f, 0.55f, 32.0f, 180.0f);
  for (int t = 3; t <= 5; ++t) {
    const std::string ts = std::to_string(t);
    b.add_paired(("FootDistP" + ts).c_str(), ("TA2:1483t" + ts).c_str(),
                 ("Basis phalangis distalis " + ts + " (FDL & EDL)").c_str(),
                 ("Toe " + ts + " DP FDL & EDL Insertion").c_str(),
                 "M. flexor digitorum longus (plantar); M. extensor digitorum longus (dorsal)",
                 ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
                 0.50f, 0.25f, 0.20f, 0.0, -0.92f, -0.35f, 0, 0, 0, 4.0f, 3.0f, 0.0f, 0.55f, 28.0f, 185.0f);
  }

  return b.sites;
}

bool project_site_to_bone(
    const ProceduralBoneMesh& bone, const EnthesisSiteSpec& spec, const BoneBBox& bb,
    Vec3f& out_center, Vec3f& out_normal, Vec3f& out_tangent) {
  const size_t nv = bone.positions.size() / 3u;
  if (nv == 0u) return false;
  const bool has_norm = (bone.normals.size() == nv * 3u);
  const float side_sgn = (spec.side < 0) ? -1.0f : 1.0f;

  // Map normalized bone coordinates into live world-space bounding box.
  // For paired bones (`side != 0`), u_x=0 is MEDIAL, u_x=1 is LATERAL (mirrored across Left/Right).
  float tx = 0.0f;
  if (spec.side > 0) {
    tx = bb.mn.x + spec.u_x * bb.span.x;
  } else if (spec.side < 0) {
    tx = bb.mx.x - spec.u_x * bb.span.x;
  } else {
    tx = bb.mn.x + spec.u_x * bb.span.x;
  }
  const Vec3f target{tx, bb.mn.y + spec.u_y * bb.span.y, bb.mn.z + spec.u_z * bb.span.z};
  const Vec3f exp_n = norm3({(spec.side != 0 ? side_sgn * spec.dir_x : spec.dir_x),
                             spec.dir_y, spec.dir_z}, {0.0f, 0.0f, 1.0f});
  const Vec3f raw_axis{(spec.side != 0 ? side_sgn * spec.axis_x : spec.axis_x),
                       spec.axis_y, spec.axis_z};

  const float max_span = std::max({bb.span.x, bb.span.y, bb.span.z});
  const float n_pen_scale = std::max(0.0004f, 0.085f * max_span * max_span);

  size_t best_i = 0u;
  float best_score = 1e30f;
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{bone.positions[i * 3u], bone.positions[i * 3u + 1u], bone.positions[i * 3u + 2u]};
    const Vec3f d = vp - target;
    float score = dot3(d, d);
    if (has_norm) {
      const Vec3f vn{bone.normals[i * 3u], bone.normals[i * 3u + 1u], bone.normals[i * 3u + 2u]};
      const float nd = dot3(vn, exp_n);
      if (nd < 0.25f) {
        const float pen = (0.25f - nd);
        score += n_pen_scale * pen * pen;
      }
    }
    if (score < best_score) {
      best_score = score;
      best_i = i;
    }
  }

  // Smooth local surface centroid within 3.5 mm of the best vertex to guarantee rock-solid stability
  const Vec3f bp{bone.positions[best_i * 3u], bone.positions[best_i * 3u + 1u], bone.positions[best_i * 3u + 2u]};
  const float r2 = 0.0038f * 0.0038f;
  Vec3f sp{0.0f, 0.0f, 0.0f}, sn{0.0f, 0.0f, 0.0f};
  float sw = 0.0f;
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{bone.positions[i * 3u], bone.positions[i * 3u + 1u], bone.positions[i * 3u + 2u]};
    const Vec3f dv = vp - bp;
    const float d2 = dot3(dv, dv);
    if (d2 > r2) continue;
    Vec3f vn = exp_n;
    if (has_norm) {
      vn = {bone.normals[i * 3u], bone.normals[i * 3u + 1u], bone.normals[i * 3u + 2u]};
      if (dot3(vn, exp_n) < 0.0f) continue;
    }
    const float w = 1.0f / (1.0f + d2 / (0.0015f * 0.0015f));
    sp = sp + vp * w;
    sn = sn + vn * w;
    sw += w;
  }
  out_center = (sw > 1e-6f) ? (sp * (1.0f / sw)) : bp;
  out_normal = (sw > 1e-6f && len3(sn) > 1e-5f) ? norm3(sn, exp_n) : exp_n;

  // Orthonormalize principal longitudinal crest/groove tangent onto the local surface tangent plane
  Vec3f tang = raw_axis;
  if (len3(tang) < 0.05f) {
    const Vec3f ref = (std::fabs(out_normal.y) < 0.90f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    tang = cross3(ref, out_normal);
  }
  tang = tang - out_normal * dot3(tang, out_normal);
  if (len3(tang) < 1e-4f) {
    const Vec3f ref = (std::fabs(out_normal.y) < 0.90f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    tang = cross3(ref, out_normal);
  }
  out_tangent = norm3(tang, {0.0f, 1.0f, 0.0f});
  return true;
}

float compute_wolff_scale(const BodyGenome& genome, const EnthesisSiteSpec& s) noexcept {
  const float sex_f = (genome.sex == BiologicalSex::Male) ? 1.16f : 0.94f;
  const float smmi = std::clamp(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.5f, 14.0f);
  const float frame = std::clamp(static_cast<float>(genome.skeletal_frame_scale), 0.80f, 1.25f);
  const float robust = std::clamp((0.86f + (smmi - 7.5f) * 0.065f) * frame, 0.72f, 1.32f);
  const float age = std::clamp(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  // Age-related calcific enthesophyte spurring on high-load fibrocartilaginous entheses (>55y)
  float age_f = 1.0f;
  if (age > 55.0f) {
    const float t_age = std::clamp((age - 55.0f) / 35.0f, 0.0f, 1.0f);
    if (s.histology == EnthesisHistology::Fibrocartilaginous && s.peak_load_n >= 1100.0f && s.relief_mm > 0.0f) {
      age_f = 1.0f + 0.34f * t_age;  // Authentic age enthesophytes (Achilles, plantar fascia, patella, iliac crest!)
    } else {
      age_f = 1.0f - 0.08f * t_age;
    }
  }
  return sex_f * robust * age_f;
}

float max_safe_displacement_mm(std::string_view bone_name) noexcept {
  if (bone_name == "Head" || bone_name == "Jaw" || bone_name == "Sternum") return 1.15f;
  if (bone_name.rfind("Rib", 0) == 0 || bone_name == "Scapula_L" || bone_name == "Scapula_R") return 1.45f;
  if (bone_name.rfind("Hand", 0) == 0 || bone_name.rfind("Foot", 0) == 0 ||
      bone_name == "Nav_L" || bone_name == "Nav_R" || bone_name == "Cub_L" || bone_name == "Cub_R" ||
      bone_name == "Tal_L" || bone_name == "Tal_R" || bone_name.find("Cun_") != std::string_view::npos) {
    return 0.95f;
  }
  if (bone_name.size() <= 3u && (bone_name[0] == 'C' || bone_name[0] == 'T' || bone_name[0] == 'L')) {
    return 1.10f;
  }
  return 2.20f;  // Robust load-bearing bones (Femur, Tibia, Pelvis, Humerus, Cal, Sacrum, Clavicula, Radius, Ulna)
}

}  // namespace

const std::vector<EnthesisSiteSpec>& canonical_enthesis_atlas() {
  static const std::vector<EnthesisSiteSpec> kAtlas = build_canonical_enthesis_atlas();
  return kAtlas;
}

const std::vector<const EnthesisSiteSpec*>& entheses_for_bone(std::string_view bone_name) {
  static const std::unordered_map<std::string, std::vector<const EnthesisSiteSpec*>> kMap = [] {
    std::unordered_map<std::string, std::vector<const EnthesisSiteSpec*>> m;
    for (const auto& s : canonical_enthesis_atlas()) {
      m[s.bone_name].push_back(&s);
    }
    return m;
  }();
  static const std::vector<const EnthesisSiteSpec*> kEmpty;
  auto it = kMap.find(std::string(bone_name));
  return (it != kMap.end()) ? it->second : kEmpty;
}

void sculpt_bone_entheses_from_atlas(ProceduralBoneMesh& bone, const BodyGenome& genome) {
  if (bone.positions.empty() || bone.material != BoneMaterialKind::CorticalBone) return;
  const auto& sites = entheses_for_bone(bone.name);
  if (sites.empty()) return;

  const size_t nv = bone.positions.size() / 3u;
  if (bone.normals.size() != nv * 3u) recompute_bone_normals(bone);
  const bool has_vmat = (bone.vertex_material.size() == nv);
  const bool has_ao = (bone.vertex_ao.size() == nv);
  const BoneBBox bb = compute_bbox(bone);

  // Pre-project all active sites onto the un-displaced CT bone surface first (order-independent!)
  struct ActivePatch {
    const EnthesisSiteSpec* spec = nullptr;
    Vec3f center{};
    Vec3f normal{};
    Vec3f t_long{};
    Vec3f t_trans{};
    float half_len_m = 0.008f;
    float half_wid_m = 0.006f;
    float relief_m = 0.0f;
    float max_r2 = 0.0f;
    float sharpey = 0.0f;
  };
  std::vector<ActivePatch> patches;
  patches.reserve(sites.size());

  const float height_scale = std::clamp(static_cast<float>(genome.height_m) / 1.70f, 0.85f, 1.18f);
  for (const auto* s : sites) {
    if (std::fabs(s->relief_mm) < 0.01f && s->sharpey_roughness < 0.15f) continue;
    ActivePatch p;
    p.spec = s;
    if (!project_site_to_bone(bone, *s, bb, p.center, p.normal, p.t_long)) continue;
    p.t_trans = norm3(cross3(p.normal, p.t_long), {1.0f, 0.0f, 0.0f});
    p.half_len_m = std::max(0.0025f, (s->half_len_mm * 0.001f) * height_scale);
    p.half_wid_m = std::max(0.0020f, (s->half_wid_mm * 0.001f) * height_scale);
    const float wolff = compute_wolff_scale(genome, *s);
    p.relief_m = (s->relief_mm * 0.001f) * wolff;
    p.sharpey = s->sharpey_roughness * std::clamp(wolff, 0.75f, 1.25f);
    const float mr = std::max(p.half_len_m, p.half_wid_m) * 2.25f + 0.004f;
    p.max_r2 = mr * mr;
    patches.push_back(p);
  }
  if (patches.empty()) return;

  const float cap_m = max_safe_displacement_mm(bone.name) * 0.001f;
  bool any_displaced = false;

  for (size_t i = 0; i < nv; ++i) {
    // Strictly preserve smooth hyaline articular cartilage surfaces (`vm == 18` or `>= 100`)
    if (has_vmat && bone.vertex_material[i] != 0u) continue;
    const Vec3f vp{bone.positions[i * 3u], bone.positions[i * 3u + 1u], bone.positions[i * 3u + 2u]};
    const Vec3f vn{bone.normals[i * 3u], bone.normals[i * 3u + 1u], bone.normals[i * 3u + 2u]};

    float total_disp = 0.0f;
    float total_ao_drop = 0.0f;

    for (const auto& p : patches) {
      const Vec3f dv = vp - p.center;
      const float d2 = dot3(dv, dv);
      if (d2 > p.max_r2) continue;

      // Strict opposite-cortex normal gate: guarantees thin flat bones (Scapula, Ilium, Head, Ribs)
      // NEVER bleed enthesis relief onto their opposite wall!
      const float nd = dot3(vn, p.normal);
      const float ng = sstep(0.14f, 0.56f, nd);
      if (ng <= 1e-4f) continue;

      const float along = dot3(dv, p.t_long) / p.half_len_m;
      const float across = dot3(dv, p.t_trans) / p.half_wid_m;
      const float norm_off = dot3(dv, p.normal) / std::max(0.007f, p.half_wid_m * 1.45f);
      if (std::fabs(along) > 2.1f || std::fabs(across) > 2.2f || std::fabs(norm_off) > 1.8f) continue;

      const float z_gate = std::exp(-norm_off * norm_off * 0.9f);
      const auto morph = p.spec->morphology;
      float env = 0.0f;
      float disp_shape = 0.0f;

      if (morph == EM::Crest || morph == EM::Line) {
        // Crisp longitudinal bone crest / gluteal / temporal / soleal line!
        const float env_l = std::exp(-std::pow(std::fabs(along), 2.35f) * 1.15f);
        const float sharp = (morph == EM::Crest) ? 1.85f : 2.35f;
        const float env_w = std::exp(-(across * across) * sharp);
        env = env_l * env_w * z_gate * ng;
        disp_shape = env;
      } else if (morph == EM::Sulcus) {
        // Recessed gliding tendon groove framed by subtle raised retaining bony lips!
        const float env_l = std::exp(-std::pow(std::fabs(along), 2.2f) * 1.1f);
        const float groove = std::exp(-(across * across) * 2.1f);
        const float lip = std::exp(-std::pow(std::fabs(across) - 1.18f, 2.0f) * 4.2f) * 0.28f;
        env = env_l * groove * z_gate * ng;
        disp_shape = env_l * (groove - lip) * z_gate * ng;
      } else if (morph == EM::Fossa) {
        // Smooth concave muscular/ligamentous attachment bed
        const float r2_e = along * along + across * across;
        env = std::exp(-r2_e * 1.15f) * z_gate * ng;
        disp_shape = env;
      } else {
        // Tuberosity / Tubercle / EpicondyleProcess: compact sculpted bony prominence
        const float r2_e = along * along + across * across;
        env = std::exp(-r2_e * 1.35f) * z_gate * ng;
        disp_shape = env;
      }

      if (std::fabs(disp_shape) > 1e-4f && std::fabs(p.relief_m) > 1e-6f) {
        const Vec3f rel = vp - bb.mn;
        const float grain = sharpey_grain(rel.x, rel.y, rel.z);
        const float micro = (morph == EM::Sulcus || morph == EM::Fossa)
                                ? (1.0f + 0.08f * p.sharpey * grain)
                                : (1.0f + 0.24f * p.sharpey * grain);
        total_disp += p.relief_m * disp_shape * micro;
      }
      if (env > 0.05f && p.sharpey > 0.15f) {
        // Subtle Sharpey-fiber cortical crevice AO darkening (authentic dry-bone micro-texture!)
        const Vec3f rel = vp - bb.mn;
        const float g = 0.5f + 0.5f * sharpey_grain(rel.x * 1.6f, rel.y * 1.6f, rel.z * 1.6f);
        const float ao_k = (morph == EM::Fossa || morph == EM::Sulcus) ? 14.0f : 17.0f;
        total_ao_drop += env * p.sharpey * ao_k * (0.45f + 0.55f * g);
      }
    }

    if (std::fabs(total_disp) > 1e-6f) {
      total_disp = std::clamp(total_disp, -cap_m, cap_m);
      bone.positions[i * 3u + 0u] += vn.x * total_disp;
      bone.positions[i * 3u + 1u] += vn.y * total_disp;
      bone.positions[i * 3u + 2u] += vn.z * total_disp;
      any_displaced = true;
    }
    if (has_ao && total_ao_drop > 0.5f) {
      const int drop = std::min(28, static_cast<int>(total_ao_drop));
      bone.vertex_ao[i] = static_cast<uint8_t>(std::max(88, static_cast<int>(bone.vertex_ao[i]) - drop));
    }
  }

  if (any_displaced) {
    recompute_bone_normals(bone);
  }
}

std::vector<ResolvedEnthesisSite> resolve_skeleton_entheses(
    const ProceduralSkeleton& skel, const BodyGenome& genome) {
  std::vector<ResolvedEnthesisSite> out;
  const auto& atlas = canonical_enthesis_atlas();
  out.reserve(atlas.size());

  // Index skeleton cortical bone parts by name + precompute bounding boxes once
  std::unordered_map<std::string_view, const ProceduralBoneMesh*> bone_map;
  std::unordered_map<std::string_view, BoneBBox> bbox_map;
  bone_map.reserve(skel.parts.size() * 2u);
  for (const auto& p : skel.parts) {
    if (p.positions.empty()) continue;
    if (bone_map.find(p.name) == bone_map.end()) {
      bone_map.emplace(p.name, &p);
      bbox_map.emplace(p.name, compute_bbox(p));
    }
  }

  const float height_scale = std::clamp(static_cast<float>(genome.height_m) / 1.70f, 0.85f, 1.18f);
  for (const auto& s : atlas) {
    auto it = bone_map.find(s.bone_name);
    if (it == bone_map.end()) continue;
    const auto* bone = it->second;
    const auto& bb = bbox_map[s.bone_name];

    Vec3f ctr{}, nrm{}, tang{};
    const bool matched = project_site_to_bone(*bone, s, bb, ctr, nrm, tang);

    ResolvedEnthesisSite r;
    r.id = s.id;
    r.bone_name = s.bone_name;
    r.ta2_code = s.ta2_code;
    r.latin_name = s.latin_name;
    r.english_name = s.english_name;
    r.attached_structures = s.attached_structures;
    r.region = s.region;
    r.kind = s.kind;
    r.histology = s.histology;
    r.morphology = s.morphology;
    r.side = s.side;
    r.joint_id = static_cast<uint8_t>(classify_bone_joint(s.bone_name));
    r.center_m = {ctr.x, ctr.y, ctr.z};
    r.normal = {nrm.x, nrm.y, nrm.z};
    r.tangent = {tang.x, tang.y, tang.z};
    r.half_len_m = (s.half_len_mm * 0.001f) * height_scale;
    r.half_wid_m = (s.half_wid_mm * 0.001f) * height_scale;
    r.footprint_area_mm2 = s.footprint_area_mm2 * height_scale * height_scale;
    r.peak_load_n = s.peak_load_n * compute_wolff_scale(genome, s);
    r.effective_relief_mm = s.relief_mm * compute_wolff_scale(genome, s);
    r.surface_matched = matched;
    out.push_back(std::move(r));
  }
  return out;
}

const char* enthesis_kind_name(EnthesisAttachmentKind k) noexcept {
  switch (k) {
    case EnthesisAttachmentKind::MuscleOrigin: return "Muscle Origin";
    case EnthesisAttachmentKind::MuscleInsertion: return "Muscle Insertion";
    case EnthesisAttachmentKind::Ligament: return "Ligament";
    case EnthesisAttachmentKind::AponeurosisFascia: return "Aponeurosis / Fascia";
    case EnthesisAttachmentKind::JointCapsule: return "Joint Capsule";
    case EnthesisAttachmentKind::TendonGroove: return "Tendon Groove / Pulley";
  }
  return "Unknown";
}

const char* enthesis_histology_name(EnthesisHistology h) noexcept {
  switch (h) {
    case EnthesisHistology::Fibrocartilaginous: return "Fibrocartilaginous (4-zone tidemark)";
    case EnthesisHistology::FibrousPeriosteal: return "Fibrous Periosteal (Sharpey fibers)";
    case EnthesisHistology::OsteofibrousGroove: return "Osteofibrous Tendon Pulley";
  }
  return "Unknown";
}

const char* enthesis_morphology_name(EnthesisMorphology m) noexcept {
  switch (m) {
    case EnthesisMorphology::Tuberosity: return "Tuberosity";
    case EnthesisMorphology::Tubercle: return "Tubercle";
    case EnthesisMorphology::Crest: return "Crest / Ridge";
    case EnthesisMorphology::Line: return "Periosteal Line";
    case EnthesisMorphology::EpicondyleProcess: return "Epicondyle / Process";
    case EnthesisMorphology::Fossa: return "Fossa / Impression";
    case EnthesisMorphology::Sulcus: return "Sulcus / Groove";
  }
  return "Unknown";
}

const char* enthesis_region_name(EnthesisRegion r) noexcept {
  switch (r) {
    case EnthesisRegion::CraniumMandible: return "Cranium & Mandible";
    case EnthesisRegion::CervicalSpine: return "Cervical Spine";
    case EnthesisRegion::ThoracicSpine: return "Thoracic Spine";
    case EnthesisRegion::LumbarSpine: return "Lumbar Spine";
    case EnthesisRegion::SacrumCoccyx: return "Sacrum & Coccyx";
    case EnthesisRegion::ThoracicCage: return "Thoracic Cage";
    case EnthesisRegion::ShoulderGirdle: return "Shoulder Girdle";
    case EnthesisRegion::ArmForearm: return "Arm & Forearm";
    case EnthesisRegion::Hand: return "Hand";
    case EnthesisRegion::Pelvis: return "Pelvis";
    case EnthesisRegion::ThighLeg: return "Thigh & Leg";
    case EnthesisRegion::Foot: return "Foot";
  }
  return "Unknown";
}

}  // namespace bs::anatomy
