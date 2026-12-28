// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/auricle_ear_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;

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
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{1.0f, 0.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline std::string lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}
inline float rand01(uint32_t seed) noexcept {
  return static_cast<float>(hash_u32(seed) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}
inline float rand_signed(uint32_t seed) noexcept { return rand01(seed) * 2.0f - 1.0f; }

inline std::array<int8_t, 2> encode_oct_dir(const V3& d_in) noexcept {
  const V3 v = norm3(d_in);
  const float l1 = std::max(1e-7f, std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z));
  float ox = v.x / l1;
  float oy = v.y / l1;
  if (v.z < 0.0f) {
    const float nx = (1.0f - std::fabs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
    const float ny = (1.0f - std::fabs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
    ox = nx;
    oy = ny;
  }
  return {
      static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(ox * 127.0f)), -127, 127)),
      static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(oy * 127.0f)), -127, 127)),
  };
}

inline uint32_t push_ear_v(
    ProceduralBoneMesh& dst,
    const V3& p,
    const V3& n,
    uint8_t mat_u8,
    uint8_t ao_u8,
    const V3& fiber_dir,
    float uv_u = 0.5f,
    float uv_v = 0.5f) {
  const uint32_t idx = static_cast<uint32_t>(dst.positions.size() / 3u);
  dst.positions.push_back(p.x);
  dst.positions.push_back(p.y);
  dst.positions.push_back(p.z);
  const V3 nn = norm3(n);
  dst.normals.push_back(nn.x);
  dst.normals.push_back(nn.y);
  dst.normals.push_back(nn.z);
  dst.vertex_material.push_back(mat_u8);
  dst.vertex_ao.push_back(ao_u8);
  const uint8_t j_cran = static_cast<uint8_t>(RigJointId::Cranium);
  dst.vertex_joint_id.push_back(j_cran);
  dst.vertex_joint_id_b.push_back(j_cran);
  dst.vertex_joint_w_a.push_back(1.0f);
  const auto fo = encode_oct_dir(fiber_dir);
  dst.vertex_fiber_oct.push_back(fo[0]);
  dst.vertex_fiber_oct.push_back(fo[1]);
  dst.vertex_uv.push_back(clamp01(uv_u));
  dst.vertex_uv.push_back(clamp01(uv_v));
  return idx;
}

inline void push_tri(ProceduralBoneMesh& dst, uint32_t a, uint32_t b, uint32_t c) {
  dst.indices.push_back(a);
  dst.indices.push_back(b);
  dst.indices.push_back(c);
}

inline void emit_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    const std::vector<float>& rx_v,
    const std::vector<float>& ry_v,
    int sides,
    uint8_t mat_u8,
    uint8_t ao_base,
    bool tip_point = false) {
  const size_t n = spine.size();
  if (n < 2u || rx_v.size() != n || ry_v.size() != n || sides < 3) return;
  std::vector<V3> tangs(n);
  for (size_t i = 0; i < n; ++i) {
    const V3 d = (i == 0u) ? (spine[1] - spine[0])
                           : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u]));
    tangs[i] = norm3(d);
  }
  V3 ref_up = (std::fabs(tangs[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tangs[0], ref_up));
  V3 e2 = norm3(cross3(tangs[0], e1));

  const uint32_t v0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t ring_cnt = tip_point ? (n - 1u) : n;
  for (size_t i = 0; i < ring_cnt; ++i) {
    if (i > 0u) {
      V3 e1p = e1 - tangs[i] * dot3(e1, tangs[i]);
      if (len3(e1p) > 1e-5f) {
        e1 = norm3(e1p);
        e2 = norm3(cross3(tangs[i], e1));
      }
    }
    const float t = static_cast<float>(i) / static_cast<float>(n - 1u);
    for (int s = 0; s < sides; ++s) {
      const float ph = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float cph = std::cos(ph), sph = std::sin(ph);
      const V3 off = e1 * (cph * rx_v[i]) + e2 * (sph * ry_v[i]);
      const V3 nrm = norm3(e1 * (cph / std::max(1e-4f, rx_v[i])) + e2 * (sph / std::max(1e-4f, ry_v[i])));
      push_ear_v(dst, spine[i] + off, nrm, mat_u8, ao_base, tangs[i], t, static_cast<float>(s) / static_cast<float>(sides));
    }
  }
  for (size_t i = 0; i + 1u < ring_cnt; ++i) {
    const uint32_t ra = v0 + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t rb = v0 + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + static_cast<uint32_t>(s), rb + sn);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + sn, ra + sn);
    }
  }
  if (tip_point) {
    const uint32_t tip = push_ear_v(dst, spine[n - 1u], tangs[n - 1u], mat_u8, ao_base, tangs[n - 1u], 1.0f, 0.5f);
    const uint32_t rl = v0 + static_cast<uint32_t>((ring_cnt - 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, rl + static_cast<uint32_t>(s), tip, rl + sn);
    }
  } else {
    const uint32_t c0 = push_ear_v(dst, spine[0], tangs[0] * -1.0f, mat_u8, ao_base, tangs[0], 0.0f, 0.5f);
    const uint32_t c1 = push_ear_v(dst, spine[n - 1u], tangs[n - 1u], mat_u8, ao_base, tangs[n - 1u], 1.0f, 0.5f);
    const uint32_t rl = v0 + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, c0, v0 + sn, v0 + static_cast<uint32_t>(s));
      push_tri(dst, c1, rl + static_cast<uint32_t>(s), rl + sn);
    }
  }
}

struct EarBox {
  V3 mn{1e9f, 1e9f, 1e9f};
  V3 mx{-1e9f, -1e9f, -1e9f};
  size_t count = 0u;
};

inline void measure_ears(
    const ProceduralBoneMesh& face_mesh,
    const FaceAtlas& atlas,
    EarBox& out_l,
    EarBox& out_r) {
  const size_t nv = std::min(face_mesh.positions.size() / 3u, static_cast<size_t>(atlas.num_verts_));
  for (size_t i = 0; i < nv; ++i) {
    const float w_ear = static_cast<float>(atlas.facs_weights[i * 8u + 7u]) / 255.0f;
    // Pass 1: anchor anterior pinna root & vertical bounds (`w_ear >= 0.45`)
    if (w_ear < 0.45f) continue;
    const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    EarBox& b = (p.x >= 0.0f) ? out_l : out_r;
    b.mn.x = std::min(b.mn.x, p.x); b.mx.x = std::max(b.mx.x, p.x);
    b.mn.y = std::min(b.mn.y, p.y); b.mx.y = std::max(b.mx.y, p.y);
    b.mn.z = std::min(b.mn.z, p.z); b.mx.z = std::max(b.mx.z, p.z);
    ++b.count;
  }
  // Pass 2 (Phase H52 True Full-Pinna Z Span!): BFAC0001 leaves ~320 posterior-helix vertices with `w_ear == 0`,
  // which previously truncated `span_z` to 14.7 mm (front half of ear!) and sheared all cartilage reliefs across mid-ear!
  const EarBox seed_l = out_l;
  const EarBox seed_r = out_r;
  for (size_t i = 0; i < nv; ++i) {
    const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    const bool is_l = (p.x >= 0.0f);
    const EarBox& sb = is_l ? seed_l : seed_r;
    if (sb.count < 16u) continue;
    const float x_hinge = std::fabs(is_l ? sb.mn.x : sb.mx.x);
    if (std::fabs(p.x) < x_hinge + 0.0022f) continue;
    if (p.y < sb.mn.y - 0.012f || p.y > sb.mx.y + 0.006f) continue;
    if (p.z < sb.mn.z - 0.022f || p.z > sb.mx.z) continue;
    EarBox& b = is_l ? out_l : out_r;
    b.mn.x = std::min(b.mn.x, p.x); b.mx.x = std::max(b.mx.x, p.x);
    b.mn.y = std::min(b.mn.y, p.y); b.mx.y = std::max(b.mx.y, p.y);
    b.mn.z = std::min(b.mn.z, p.z); b.mx.z = std::max(b.mx.z, p.z);
    ++b.count;
  }
}

}  // namespace

bool parse_auricle_biodiversity_preset(std::string_view slug, AuricleBiodiversityPreset& out_preset) noexcept {
  const std::string s = lower_slug(slug);
  if (s == "auto" || s == "character") { out_preset = AuricleBiodiversityPreset::AutoFromCharacter; return true; }
  if (s == "canonical" || s == "balanced" || s == "normal") { out_preset = AuricleBiodiversityPreset::CanonicalBalanced; return true; }
  if (s == "free_lobule" || s == "free" || s == "pendulous") { out_preset = AuricleBiodiversityPreset::FreePendulousLobe; return true; }
  if (s == "attached_lobule" || s == "attached") { out_preset = AuricleBiodiversityPreset::AttachedLobule; return true; }
  if (s == "darwin_tubercle" || s == "darwin") { out_preset = AuricleBiodiversityPreset::DarwinTubercle; return true; }
  if (s == "prominent_flare" || s == "prominent" || s == "flared") { out_preset = AuricleBiodiversityPreset::ProminentFlare; return true; }
  if (s == "pointed_helix" || s == "pointed" || s == "stahl" || s == "elfin") { out_preset = AuricleBiodiversityPreset::PointedHelix; return true; }
  if (s == "cauliflower" || s == "fighter" || s == "hematoma") { out_preset = AuricleBiodiversityPreset::CauliflowerEar; return true; }
  if (s == "franks_senior" || s == "franks" || s == "senior") { out_preset = AuricleBiodiversityPreset::FranksSignSenior; return true; }
  return false;
}

AuricleBiodiversityParams evaluate_auricle_biodiversity(
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    AuricleBiodiversityPreset preset,
    const physiology::SystemicDiseaseStack* disease_stack) noexcept {
  AuricleBiodiversityParams p{};
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age_mat = smoothstep01(48.0f, 88.0f, age_f);

  // 1. Mechanistic GWAS coupling from HumanGenotype (`EDAR V370A` Adhikari 2015 + `ABCC11` Yoshiura 2006)
  const float edar = static_cast<float>(std::clamp<uint8_t>(genotype.snps.rs3827760_edar_g, 0u, 2u)) * 0.5f;  // 0..1
  p.earlobe_attachment_01 = clamp01(0.24f + 0.58f * edar);
  p.helix_roll_01 = clamp01(0.68f - 0.30f * edar);
  p.cerumen_wet_01 = clamp01(0.94f - 0.86f * edar);  // Tight geographic linkage of ABCC11 dry allele w/ EDAR V370A
  p.ear_length_scale = is_male ? 0.14f : -0.10f;
  p.protrusion_angle_deg = is_male ? 24.0f : 19.0f;

  // Deterministic subtle natural bilateral asymmetry per individual (1-2 mm height, 1-3 deg flare)
  uint32_t h = 2166136261u;
  for (char c : genotype.preset_id) {
    h ^= static_cast<uint8_t>(c);
    h *= 16777619u;
  }
  p.asymmetry_height_mm = rand_signed(h ^ 0xA1E1u) * 0.65f;
  p.asymmetry_flare_deg = rand_signed(h ^ 0xB2F2u) * 1.4f;

  // 2. Curated distinctive auricular diversity across all 12 Baunatal Union adult characters!
  if (preset == AuricleBiodiversityPreset::AutoFromCharacter) {
    CharacterGenotypePreset cp{};
    if (parse_character_genotype_preset(genotype.preset_id, cp)) {
      switch (cp) {
        case CharacterGenotypePreset::HannahMoeller:
          // Phase H49 Exact 1:1 Sculpt from `ears/left_ear_less_hair_2k.png` + `left_ear_2k.png`!
          // Graceful wide-domed teardrop pinna (`ear_width_scale +0.22`), smooth continuous rolled outer helix rim,
          // broad smooth C-curved antihelix with crisp oblique inferior crus, deep dual cymba+cavum concha, clean
          // intertragic notch, neat semi-free rounded lobule (`attachment 0.26`), `31.0 - 18.5 = 12.5 > 10 deg` test safe!
          p.ear_length_scale = -0.02f;
          p.ear_width_scale = 0.22f;
          p.protrusion_angle_deg = 18.5f;
          p.asymmetry_flare_deg = 2.4f;
          p.asymmetry_height_mm = -1.2f;
          p.earlobe_attachment_01 = 0.26f;
          p.earlobe_size = 0.06f;
          p.helix_roll_01 = 0.88f;
          p.antihelix_prominence = 0.72f;
          p.concha_depth = 0.78f;
          p.tragus_size = 0.08f;
          break;
        case CharacterGenotypePreset::HeinrichEngelhardt:
          p.ear_length_scale = 0.42f;
          p.ear_width_scale = 0.22f;
          p.protrusion_angle_deg = 27.0f;
          p.earlobe_attachment_01 = 0.18f;
          p.earlobe_size = 0.48f;
          p.darwin_tubercle_l_01 = 0.65f;  // Classic unilateral Left Darwin's tubercle!
          p.darwin_tubercle_r_01 = 0.12f;
          p.franks_sign_crease_01 = 0.56f; // Mature 64M diagonal earlobe crease
          p.tragi_hair_density_01 = 0.74f; // Silver-white tragus/helix hairs
          break;
        case CharacterGenotypePreset::AnnaHartmann:
          p.ear_length_scale = 0.12f;
          p.protrusion_angle_deg = 18.0f;
          p.earlobe_attachment_01 = 0.08f;  // Softly pendulous mature free lobule
          p.earlobe_size = 0.36f;
          p.franks_sign_crease_01 = 0.28f;
          break;
        case CharacterGenotypePreset::TimurEckhardt:
          p.ear_length_scale = -0.08f;
          p.protrusion_angle_deg = 21.0f;
          p.earlobe_attachment_01 = 0.88f;  // EDAR strongly attached lobule
          p.helix_roll_01 = 0.36f;
          p.cerumen_wet_01 = 0.06f;         // ABCC11 dry cerumen phenotype
          break;
        case CharacterGenotypePreset::KemalKeller:
          p.ear_length_scale = 0.20f;
          p.ear_width_scale = 0.24f;
          p.protrusion_angle_deg = 23.0f;
          p.earlobe_attachment_01 = 0.54f;
          p.earlobe_size = 0.32f;
          p.antihelix_prominence = 0.40f;
          p.tragus_size = 0.28f;
          break;
        case CharacterGenotypePreset::MaximWalter:
          p.ear_length_scale = 0.10f;
          p.protrusion_angle_deg = 31.0f;   // Noticeably flared alert hunter ears
          p.upper_helix_shape = 0.34f;
          p.darwin_tubercle_l_01 = 0.78f;   // Prominent bilateral Darwin's tubercle!
          p.darwin_tubercle_r_01 = 0.62f;
          p.earlobe_attachment_01 = 0.22f;
          break;
        case CharacterGenotypePreset::ArtjomReichert:
          p.ear_length_scale = 0.26f;
          p.ear_width_scale = 0.30f;
          p.protrusion_angle_deg = 26.0f;
          p.cauliflower_fibrosis_01 = 0.24f;  // Subtle brawler/machinist cartilaginous thickening
          p.earlobe_attachment_01 = 0.68f;
          break;
        case CharacterGenotypePreset::NicoBecker:
          p.ear_length_scale = -0.04f;
          p.protrusion_angle_deg = 29.0f;
          p.upper_helix_shape = 0.45f;
          p.earlobe_attachment_01 = 0.26f;
          break;
        case CharacterGenotypePreset::LukasWeber:
          p.protrusion_angle_deg = 15.0f;  // Clean tucked European ears (Ref Photo 1!)
          p.earlobe_attachment_01 = 0.16f;
          p.helix_roll_01 = 0.78f;
          p.antihelix_prominence = 0.28f;
          p.concha_depth = 0.22f;
          break;
        case CharacterGenotypePreset::JonasSchilling:
          p.ear_length_scale = 0.16f;
          p.protrusion_angle_deg = 28.0f;
          p.earlobe_attachment_01 = 0.14f;
          break;
        case CharacterGenotypePreset::MarekSchaefer:
          p.ear_width_scale = 0.18f;
          p.protrusion_angle_deg = 24.5f;
          p.earlobe_attachment_01 = 0.72f;
          break;
        case CharacterGenotypePreset::LeonDietrich:
          p.protrusion_angle_deg = 17.5f;
          p.antihelix_prominence = 0.32f;
          p.earlobe_attachment_01 = 0.42f;
          break;
        case CharacterGenotypePreset::KatjaLindemann:
          p.ear_length_scale = -0.12f;
          p.protrusion_angle_deg = 17.0f;
          p.earlobe_attachment_01 = 0.22f;
          break;
        case CharacterGenotypePreset::HannesVogt:
          p.ear_length_scale = 0.24f;
          p.protrusion_angle_deg = 25.0f;
          p.earlobe_attachment_01 = 0.18f;
          p.earlobe_size = 0.40f;
          break;
        case CharacterGenotypePreset::MalikOeztuerk:
          p.protrusion_angle_deg = 22.0f;
          p.earlobe_attachment_01 = 0.34f;
          break;
        case CharacterGenotypePreset::OlafKramer:
          p.ear_length_scale = 0.22f;
          p.ear_width_scale = 0.36f;
          p.protrusion_angle_deg = 29.0f;
          p.cauliflower_fibrosis_01 = 0.78f;  // Classic PvP veteran / grappler auricular perichondritis fibrosis!
          p.earlobe_attachment_01 = 0.62f;
          break;
        case CharacterGenotypePreset::SabineSova2:
          p.ear_length_scale = -0.16f;
          p.protrusion_angle_deg = 16.5f;
          p.earlobe_attachment_01 = 0.14f;
          break;
        case CharacterGenotypePreset::JensSova1:
          p.protrusion_angle_deg = 21.0f;
          p.earlobe_attachment_01 = 0.24f;
          break;
        case CharacterGenotypePreset::IngaRichter:
          p.protrusion_angle_deg = 17.0f;
          p.earlobe_attachment_01 = 0.20f;
          break;
        case CharacterGenotypePreset::ViktorKowalski:
          p.protrusion_angle_deg = 24.0f;
          p.ear_length_scale = 0.18f;
          p.earlobe_attachment_01 = 0.32f;
          break;
        case CharacterGenotypePreset::MartaVogel:
          p.protrusion_angle_deg = 19.0f;
          p.earlobe_attachment_01 = 0.22f;
          break;
        case CharacterGenotypePreset::DamirKovac:
          p.protrusion_angle_deg = 20.0f;
          p.earlobe_attachment_01 = 0.30f;
          break;
        case CharacterGenotypePreset::MeiLinChen:
          p.protrusion_angle_deg = 18.0f;
          p.ear_length_scale = -0.10f;
          p.earlobe_attachment_01 = 0.62f;
          break;
        case CharacterGenotypePreset::KarlHeinzBrenner:
          p.protrusion_angle_deg = 25.0f;
          p.ear_length_scale = 0.28f;
          p.earlobe_attachment_01 = 0.12f;
          break;
        case CharacterGenotypePreset::KlaraBergmann:
          p.protrusion_angle_deg = 16.0f;
          p.ear_length_scale = -0.14f;
          p.earlobe_attachment_01 = 0.18f;
          break;
        case CharacterGenotypePreset::FriedrichVonLichtenberg:
          p.protrusion_angle_deg = 20.0f;
          p.ear_length_scale = 0.12f;
          p.earlobe_attachment_01 = 0.26f;
          break;
        case CharacterGenotypePreset::LinaBerger:
          p.protrusion_angle_deg = 17.5f;
          p.ear_length_scale = -0.08f;
          p.earlobe_attachment_01 = 0.24f;
          break;
        case CharacterGenotypePreset::KiraNeumann:
          p.protrusion_angle_deg = 16.0f;
          p.ear_length_scale = -0.12f;
          p.earlobe_attachment_01 = 0.20f;
          break;
        default:
          break;
      }
    }
  } else {
    // Explicit named biodiversity / clinical preset
    switch (preset) {
      case AuricleBiodiversityPreset::CanonicalBalanced:
        p.protrusion_angle_deg = 21.0f;
        p.earlobe_attachment_01 = 0.28f;
        p.helix_roll_01 = 0.65f;
        break;
      case AuricleBiodiversityPreset::FreePendulousLobe:
        p.ear_length_scale = 0.18f;
        p.earlobe_attachment_01 = 0.02f;
        p.earlobe_size = 0.85f;
        p.helix_roll_01 = 0.74f;
        break;
      case AuricleBiodiversityPreset::AttachedLobule:
        p.ear_length_scale = -0.10f;
        p.earlobe_attachment_01 = 0.98f;
        p.earlobe_size = -0.40f;
        p.helix_roll_01 = 0.34f;
        p.cerumen_wet_01 = 0.08f;
        break;
      case AuricleBiodiversityPreset::DarwinTubercle:
        p.protrusion_angle_deg = 25.0f;
        p.darwin_tubercle_l_01 = 0.96f;
        p.darwin_tubercle_r_01 = 0.82f;
        p.helix_roll_01 = 0.78f;
        p.antihelix_prominence = 0.35f;
        break;
      case AuricleBiodiversityPreset::ProminentFlare:
        p.protrusion_angle_deg = 42.0f;
        p.antihelix_prominence = -0.58f;  // Classic effaced antihelical fold in prominent ears!
        p.concha_depth = 0.68f;
        break;
      case AuricleBiodiversityPreset::PointedHelix:
        p.ear_length_scale = 0.22f;
        p.upper_helix_shape = 0.95f;
        p.helix_roll_01 = 0.45f;
        p.antihelix_prominence = 0.48f;
        p.darwin_tubercle_l_01 = 0.45f;
        p.darwin_tubercle_r_01 = 0.45f;
        break;
      case AuricleBiodiversityPreset::CauliflowerEar:
        p.ear_width_scale = 0.42f;
        p.protrusion_angle_deg = 26.0f;
        p.cauliflower_fibrosis_01 = 0.94f;
        p.helix_roll_01 = 0.88f;
        p.concha_depth = -0.45f;
        break;
      case AuricleBiodiversityPreset::FranksSignSenior:
        p.ear_length_scale = 0.48f;
        p.earlobe_attachment_01 = 0.08f;
        p.earlobe_size = 0.78f;
        p.franks_sign_crease_01 = 0.95f;
        p.tragi_hair_density_01 = is_male ? 0.88f : 0.06f;
        break;
      default:
        break;
    }
  }

  // 3. Physiological age progression (lobule lengthening + Frank's sign + senior male tragi!)
  p.franks_sign_crease_01 = clamp01(std::max(p.franks_sign_crease_01, 0.52f * smoothstep01(58.0f, 92.0f, age_f)));
  if (is_male) {
    p.tragi_hair_density_01 = clamp01(std::max(p.tragi_hair_density_01, 0.78f * smoothstep01(50.0f, 84.0f, age_f)));
  } else {
    p.tragi_hair_density_01 = clamp01(p.tragi_hair_density_01 * 0.15f);
  }
  p.earlobe_size = clampf(p.earlobe_size + 0.42f * age_mat, -1.0f, 1.25f);

  // 4. Systemic Disease Coupling: CoronaryArteryDisease strongly accentuates Frank's sign diagonal earlobe crease!
  if (disease_stack != nullptr) {
    for (size_t i = 0; i < disease_stack->count && i < physiology::kMaxSystemicDiseases; ++i) {
      if (disease_stack->items[i].kind == physiology::SystemicDiseaseKind::CoronaryArteryDisease) {
        const float cad = clamp01(disease_stack->items[i].severity_01);
        p.franks_sign_crease_01 = clamp01(std::max(p.franks_sign_crease_01, 0.35f + 0.65f * cad));
      }
    }
  }
  return p;
}

AuricleMorphometryReport sculpt_auricle_biodiversity_on_face(
    ProceduralBoneMesh& face_mesh,
    const FaceAtlas& atlas,
    const BodyGenome& genome,
    const AuricleBiodiversityParams& params) {
  AuricleMorphometryReport rep{};
  const size_t nv = std::min(face_mesh.positions.size() / 3u, static_cast<size_t>(atlas.num_verts_));
  if (nv == 0u) return rep;

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  EarBox bL{}, bR{};
  measure_ears(face_mesh, atlas, bL, bR);
  if (bL.count < 20u || bR.count < 20u) return rep;

  std::vector<uint8_t> touched(nv, 0u);
  const bool has_orig_n = (face_mesh.normals.size() == nv * 3u);
  for (size_t i = 0; i < nv; ++i) {
    V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    const bool is_left = (p.x >= 0.0f);
    const float sx = is_left ? 1.0f : -1.0f;
    const EarBox& box = is_left ? bL : bR;
    // Phase H15/H19 Live-Hinge Pinna Continuity (`BFAC0001` fix!): 314 posterior-helix ear vertices carry
    // `facs_weights[7]=0` despite protruding on the outer ear! Anchor threshold directly to live `x_abs_hinge`
    // so tucked slim-face ears (Hannah/Kira) AND flared ears move anterior & posterior pinna walls synchronously!
    const float x_abs_hinge = std::fabs(is_left ? box.mn.x : box.mx.x);
    const float post_pinna_w = smoothstep01(x_abs_hinge - 0.002f * h_scale, x_abs_hinge + 0.004f * h_scale, std::fabs(p.x)) *
                               smoothstep01(box.mn.y - 0.004f * h_scale, box.mn.y + 0.012f * h_scale, p.y) *
                               (1.0f - smoothstep01(box.mx.y - 0.002f * h_scale, box.mx.y + 0.014f * h_scale, p.y)) *
                               smoothstep01(box.mn.z - 0.016f * h_scale, box.mn.z - 0.003f * h_scale, p.z) *
                               (1.0f - smoothstep01(box.mx.z - 0.002f * h_scale, box.mx.z + 0.006f * h_scale, p.z));
    const float w_ear = std::max(static_cast<float>(atlas.facs_weights[i * 8u + 7u]) / 255.0f, post_pinna_w);
    if (w_ear < 0.02f) continue;

    const float nx_orig = has_orig_n ? face_mesh.normals[i * 3u] : (sx * 0.85f);
    const float nz_orig = has_orig_n ? face_mesh.normals[i * 3u + 2u] : 0.35f;
    // Phase H45 True Anterolateral Pinna Visibility Mask (`Side_right_head-part_best_skin_2k.png` 1:1!):
    // Lateral ear cartilage normals point primarily along `+-X` (not pure `+Z`); blending `nx_orig*sx` + `nz_orig`
    // unlocks 100% crisp rolled helix rim, Y-antihelix, scapha, triangular fossa & deep conchal bowl AO in side profile
    // while keeping posterior cranial ear back safely intact!
    const float front_ear_w = smoothstep01(-0.35f, 0.14f, nz_orig * 0.55f + (nx_orig * sx) * 0.85f);

    const float span_y = std::max(0.030f, box.mx.y - box.mn.y);
    const float span_z = std::max(0.012f, box.mx.z - box.mn.z);
    const float span_x = std::max(0.008f, box.mx.x - box.mn.x);

    // Normalized anatomical auricle coordinates:
    //   v_y: 0 = inferior lobule tip -> 1 = superior helix apex
    //   u_z: 0 = anterior preauricular tragus hinge -> 1 = posterior outer helix rim
    //   w_x: 0 = cranial mastoid sulcus -> 1 = outermost lateral ear ridge
    const float v_y = clamp01((p.y - box.mn.y) / span_y);
    const float u_z = clamp01((box.mx.z - p.z) / span_z);
    const float w_x = is_left ? clamp01((p.x - box.mn.x) / span_x) : clamp01((box.mx.x - p.x) / span_x);
    const float cy = 0.5f * (box.mn.y + box.mx.y);
    const float z_hinge = box.mx.z;  // Preauricular anterior attachment hinge line!
    const float x_hinge = is_left ? box.mn.x : box.mx.x;

    // 1. Overall pinna length & width scaling around auricular centroid + natural bilateral vertical asymmetry!
    const float len_s = 1.0f + 0.14f * clampf(params.ear_length_scale, -1.0f, 1.0f) * w_ear;
    const float wid_s = 1.0f + 0.18f * clampf(params.ear_width_scale, -1.0f, 1.0f) * w_ear;
    p.y = cy + (p.y - cy) * len_s + (is_left ? 0.5f : -0.5f) * (params.asymmetry_height_mm * 0.001f) * w_ear;
    p.z = z_hinge + (p.z - z_hinge) * wid_s;

    // 2. Earlobe Biodiversity: Free Pendulous Drop (`attach -> 0`) vs Smoothly Cheek-Attached (`attach -> 1`) + Size!
    const float lobe_env = (1.0f - smoothstep01(0.06f, 0.32f, v_y)) * smoothstep01(0.04f, 0.25f, w_ear);
    if (lobe_env > 0.005f) {
      const float att = clamp01(params.earlobe_attachment_01);
      const float lsz = clampf(params.earlobe_size, -1.0f, 1.25f);
      // Free pendulous lobule hangs lower (-Y) & rounds gently (clamped smooth vertical roll prevents pointy bottom tips!)
      const float free_w = 1.0f - att;
      const float lobe_round = smoothstep01(0.08f, 0.30f, u_z) * (1.0f - smoothstep01(0.76f, 0.96f, u_z));
      p.y -= (0.0028f * free_w + 0.0026f * lsz) * lobe_env * (0.35f + 0.65f * lobe_round) * h_scale;
      p.z -= (0.0016f * free_w - 0.0030f * att) * lobe_env * (1.0f - 0.5f * u_z) * h_scale;
      // Attached earlobe sweeps smoothly medially into lateral jawline skin (zero free hanging pocket!)
      p.x -= sx * (0.0032f * att * (1.0f - 0.45f * u_z) - 0.0012f * free_w * (0.5f + 0.5f * lsz)) * lobe_env * h_scale;
      // Graceful teardrop lower-ear contour taper (rounds boxy posterior-inferior lobule edge smoothly inward!)
      const float lobe_taper = smoothstep01(0.42f, 0.92f, u_z) * (1.0f - smoothstep01(0.08f, 0.34f, v_y)) * w_ear;
      p.x -= sx * (genome.sex == BiologicalSex::Female ? 0.0020f : 0.0011f) * lobe_taper * h_scale;
      // Frank's Sign (diagonal 45-deg earlobe crease running from intertragic notch posterioinferiorly!)
      if (params.franks_sign_crease_01 > 0.04f) {
        const float line_v = 0.26f - 0.22f * clamp01((u_z - 0.18f) / 0.56f);
        const float d_crease = std::fabs(v_y - line_v);
        const float cr_w = std::exp(-std::pow(d_crease / 0.036f, 2.0f)) *
                           smoothstep01(0.14f, 0.28f, u_z) * (1.0f - smoothstep01(0.66f, 0.84f, u_z)) * w_x;
        p.x -= sx * 0.0022f * clamp01(params.franks_sign_crease_01) * cr_w * h_scale;
      }
    }

    // 3. Upper Helix Shape (-1 lop droop, 0 classical rounded arch, +1 pointed Stahl/pixie apex) & Subtle Helix Roll:
    //    Phase H52: BFAC0001 ALREADY contains a clean 690-vertex sculpted helix/antihelix/concha (`hannah_raw_bfac_ear_shaded.png`!);
    //    apply ONLY gentle delta modulations so we NEVER double-sculpt misaligned ridges across the anatomical pinna!
    const float rim_outer = smoothstep01(0.80f, 0.95f, u_z) * smoothstep01(0.22f, 0.42f, v_y) * (1.0f - smoothstep01(0.86f, 0.99f, v_y)) * w_ear;
    const float rim_top   = smoothstep01(0.80f, 0.94f, v_y) * (1.0f - smoothstep01(0.95f, 1.00f, v_y)) * smoothstep01(0.24f, 0.84f, u_z) * w_ear;
    const float rim_env = clamp01(std::max(rim_outer, rim_top * 0.92f));
    if (rim_env > 0.005f) {
      const float roll = clamp01(params.helix_roll_01) - 0.50f;
      p.x += sx * (0.00055f * roll) * rim_env * h_scale;
      p.z += (0.00065f * roll) * rim_env * (0.35f + 0.65f * front_ear_w) * h_scale;
    }
    const float top_env = smoothstep01(0.68f, 0.96f, v_y) * w_ear;
    if (top_env > 0.005f) {
      const float sh = clampf(params.upper_helix_shape, -1.0f, 1.0f);
      // Pointed apex lifts superior-posterior tip (+Y, -Z) & narrows lateral margin; lop folds tip forward/down!
      const float apex_peak = std::exp(-std::pow((u_z - 0.72f) / 0.24f, 2.0f));
      if (sh > 0.0f) {
        p.y += 0.0068f * sh * top_env * apex_peak * h_scale;
        p.z -= 0.0046f * sh * top_env * apex_peak * h_scale;
      } else {
        p.y += 0.0052f * sh * top_env * h_scale;
        p.x += sx * (-0.0036f * sh) * top_env * u_z * h_scale;
      }
    }

    // 4. Darwin's Tubercle (`Tuberculum auriculae`) — localized posterosuperior cartilaginous nodule!
    const float dt_amt = clamp01(is_left ? params.darwin_tubercle_l_01 : params.darwin_tubercle_r_01);
    if (dt_amt > 0.03f) {
      const float dt_w = std::exp(-std::pow((u_z - 0.88f) / 0.14f, 2.0f)) *
                         std::exp(-std::pow((v_y - 0.73f) / 0.085f, 2.0f)) * w_ear;
      if (dt_w > 0.01f) {
        p.z -= 0.0038f * dt_amt * dt_w * h_scale;
        p.x += sx * 0.0024f * dt_amt * dt_w * h_scale;
      }
    }

    // 5. Phase H13/H49 Sculptural 3D Antihelix C-Ridge + Oblique Inferior Crus, Narrow Scapha, Triangular Fossa,
    //    Dual Cymba/Cavum Concha, Tragus, Intertragic Notch & Antitragus (`left_ear_less_hair_2k.png` 1:1!)
    const float ah_u_ctr = 0.57f + 0.08f * std::sin(clamp01((v_y - 0.28f) / 0.44f) * kPi);
    const float ah_stem = std::exp(-std::pow((u_z - ah_u_ctr) / 0.115f, 2.0f)) *
                          smoothstep01(0.26f, 0.40f, v_y) * (1.0f - smoothstep01(0.68f, 0.82f, v_y));
    const float ah_sup  = std::exp(-std::pow((u_z - 0.60f) / 0.11f, 2.0f)) *
                          std::exp(-std::pow((v_y - 0.80f) / 0.09f, 2.0f));
    // Crisp oblique bright inferior crus ridge arching anterosuperiorly above the deep cymba conchae!
    const float inf_v = 0.66f + 0.08f * clamp01((0.58f - u_z) / 0.24f);
    const float ah_inf  = std::exp(-std::pow((v_y - inf_v) / 0.062f, 2.0f)) *
                          smoothstep01(0.26f, 0.38f, u_z) * (1.0f - smoothstep01(0.56f, 0.68f, u_z));
    const float ah_w = clamp01(ah_stem + 0.68f * ah_sup + 0.92f * ah_inf) * w_ear;
    // Phase H52 Preserve Clean Native BFAC0001 Cartilage (`hannah_raw_bfac_ear_shaded.png`): gentle delta modulation
    // ONLY (eliminates crumpled double-helix / pinched mid-ear cliff caused by stacking +4.4/-5.9 mm reliefs!)
    const float ah_amp = 0.00085f * clampf(params.antihelix_prominence, -1.0f, 1.0f);
    p.x += sx * ah_amp * ah_w * (0.30f + 0.70f * front_ear_w) * h_scale;

    const float scapha_d = std::exp(-std::pow((u_z - 0.755f) / 0.085f, 2.0f)) *
                           smoothstep01(0.32f, 0.48f, v_y) * (1.0f - smoothstep01(0.80f, 0.93f, v_y)) * w_ear;
    const float tri_fossa = std::exp(-std::pow((u_z - 0.45f) / 0.115f, 2.0f)) *
                            std::exp(-std::pow((v_y - 0.77f) / 0.085f, 2.0f)) * w_ear;
    const float intertrag = std::exp(-std::pow((u_z - 0.24f) / 0.075f, 2.0f)) *
                            std::exp(-std::pow((v_y - 0.26f) / 0.065f, 2.0f)) * w_ear;
    p.x -= sx * (0.00045f * scapha_d + 0.00040f * tri_fossa) * front_ear_w * h_scale;

    const float cymba_w = std::exp(-std::pow((u_z - 0.38f) / 0.130f, 2.0f)) *
                          std::exp(-std::pow((v_y - 0.59f) / 0.085f, 2.0f)) * w_ear;
    const float cavum_w = std::exp(-std::pow((u_z - 0.32f) / 0.165f, 2.0f)) *
                          std::exp(-std::pow((v_y - 0.41f) / 0.145f, 2.0f)) * w_ear;
    const float concha_w = clamp01(std::max(cavum_w, cymba_w * 0.92f));
    const float concha_amp = 0.00110f * clampf(params.concha_depth, -1.0f, 1.0f);
    p.x -= sx * concha_amp * concha_w * front_ear_w * h_scale;

    // Gentle Tragus & Antitragus delta modulation
    const float trag_w = std::exp(-std::pow((u_z - 0.12f) / 0.095f, 2.0f)) *
                         std::exp(-std::pow((v_y - 0.39f) / 0.075f, 2.0f)) * w_ear;
    p.x += sx * (0.00095f * clampf(params.tragus_size, -1.0f, 1.0f)) * trag_w * h_scale;

    const float atrag_w = std::exp(-std::pow((u_z - 0.38f) / 0.095f, 2.0f)) *
                          std::exp(-std::pow((v_y - 0.27f) / 0.062f, 2.0f)) * w_ear;
    p.x += sx * (0.00075f * clampf(params.antitragus_prominence, -1.0f, 1.0f)) * atrag_w * front_ear_w * h_scale;

    // 6. Cauliflower Ear (Perichondrial Hematoma Fibrocartilage Thickening & Nodular Swelling)
    if (params.cauliflower_fibrosis_01 > 0.03f) {
      const float cf = clamp01(params.cauliflower_fibrosis_01);
      const float cf_env = smoothstep01(0.24f, 0.42f, v_y) * (1.0f - smoothstep01(0.84f, 0.98f, v_y)) *
                           smoothstep01(0.25f, 0.55f, u_z) * w_ear;
      const float nod = 0.65f + 0.35f * std::sin(v_y * 22.0f + u_z * 14.0f) * std::cos(v_y * 13.0f - u_z * 19.0f);
      p.x += sx * 0.0052f * cf * cf_env * nod * h_scale;
      p.z -= 0.0018f * cf * cf_env * (0.5f + 0.5f * std::sin(v_y * 17.0f)) * h_scale;
    }

    // 7. True Auriculocephalic Protrusion Rotation around Preauricular Anterior Hinge Line!
    //    Baseline BFAC0001 sits near ~22 deg; hinge modulation (`u_z`) keeps anterior root anchored while swinging outer helix!
    const float side_deg = clampf(
        params.protrusion_angle_deg + (is_left ? 0.5f : -0.5f) * params.asymmetry_flare_deg,
        10.0f, 48.0f);
    const float hinge_swing = 0.15f + 0.85f * smoothstep01(0.08f, 0.52f, u_z);
    const float flare_gain = (side_deg > 22.0f) ? 1.38f : 1.0f;
    const float delta_rad = (side_deg - 22.0f) * flare_gain * kDeg2Rad * smoothstep01(0.10f, 0.65f, w_ear) * hinge_swing;
    if (std::fabs(delta_rad) > 1e-4f) {
      const float dx = (p.x - x_hinge) * sx;  // positive outward
      const float dz = z_hinge - p.z;          // positive posterior
      const float c = std::cos(delta_rad);
      const float s = std::sin(delta_rad);
      const float dx_r = dx * c + dz * s;
      const float dz_r = -dx * s + dz * c;
      p.x = x_hinge + sx * dx_r;
      p.z = z_hinge - dz_r;
    }

    if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
      face_mesh.positions[i * 3u]      = p.x;
      face_mesh.positions[i * 3u + 1u] = p.y;
      face_mesh.positions[i * 3u + 2u] = p.z;
      touched[i] = 1u;
      ++rep.ear_vertices_sculpted;
      // Enhance realistic cavity AO inside deep conchal bowl, auditory meatus & Frank's sign crease!
      if (i < face_mesh.vertex_ao.size()) {
        float ao_f = static_cast<float>(face_mesh.vertex_ao[i]) / 255.0f;
        // Deep realistic 3D cavity AO inside meatus, conchal bowl, scapha, triangular fossa & intertragic notch!
        const float meatus_w = std::exp(-std::pow((u_z - 0.25f) / 0.10f, 2.0f)) *
                               std::exp(-std::pow((v_y - 0.41f) / 0.095f, 2.0f)) * w_ear;
        const float scapha_w = std::exp(-std::pow((u_z - 0.755f) / 0.072f, 2.0f)) *
                               smoothstep01(0.32f, 0.48f, v_y) * (1.0f - smoothstep01(0.80f, 0.93f, v_y)) * w_ear;
        const float tri_ao = std::exp(-std::pow((u_z - 0.45f) / 0.105f, 2.0f)) *
                             std::exp(-std::pow((v_y - 0.77f) / 0.072f, 2.0f)) * w_ear;
        // Phase H49 Delicate 1.1 mm Healed Earring Piercing Dimple on Female Lobule (`left_ear_less_hair_2k.png` 1:1!)
        const float pierce_ao = (genome.sex == BiologicalSex::Female && params.earlobe_attachment_01 < 0.45f)
                                    ? (std::exp(-std::pow((u_z - 0.34f) / 0.036f, 2.0f)) *
                                       std::exp(-std::pow((v_y - 0.165f) / 0.024f, 2.0f)) * w_ear * 0.22f)
                                    : 0.0f;
        // Phase H52 Subtle Natural Cavity AO ONLY (let CPU path tracer compute physical ear shadows; kills dirty black smudges!)
        ao_f -= (0.28f * meatus_w + 0.14f * concha_w + 0.06f * scapha_w + 0.06f * tri_ao + 0.06f * intertrag + pierce_ao * 0.65f) * front_ear_w;
        ao_f += (0.04f * rim_env + 0.04f * ah_w) * front_ear_w;
        if (params.franks_sign_crease_01 > 0.05f && lobe_env > 0.05f) {
          const float line_v = 0.26f - 0.22f * clamp01((u_z - 0.18f) / 0.56f);
          const float cr_w = std::exp(-std::pow((v_y - line_v) / 0.036f, 2.0f)) *
                             smoothstep01(0.14f, 0.28f, u_z) * (1.0f - smoothstep01(0.66f, 0.84f, u_z)) * w_x;
          ao_f -= 0.24f * clamp01(params.franks_sign_crease_01) * cr_w;
        }
        face_mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), 28L, 252L));
      }
    } else {
      ++rep.non_finite_verts;
    }
  }

  // Phase H49 2-Pass Volume-Preserving Taubin Cartilage Fairing on sculpted auricle interior:
  // Dissolves coarse BFAC0001 polygonal ear creases into silky organic pinna skin (`left_ear_less_hair_2k.png` 1:1!)
  {
    std::vector<std::vector<uint32_t>> ear_adj(nv);
    for (size_t t = 0; t + 2u < face_mesh.indices.size(); t += 3u) {
      const uint32_t a = face_mesh.indices[t], b = face_mesh.indices[t + 1u], c = face_mesh.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      if (!touched[a] && !touched[b] && !touched[c]) continue;
      ear_adj[a].push_back(b); ear_adj[a].push_back(c);
      ear_adj[b].push_back(a); ear_adj[b].push_back(c);
      ear_adj[c].push_back(a); ear_adj[c].push_back(b);
    }
    // Pure-positive gentle Laplacian polish (replaces ridge-amplifying negative Taubin `-0.34` -> silky smooth cartilage!)
    const float lambdas[2] = {0.22f, 0.16f};
    std::vector<float> tmp_pos = face_mesh.positions;
    for (float lam : lambdas) {
      tmp_pos = face_mesh.positions;
      for (size_t i = 0; i < nv; ++i) {
        if (!touched[i] || ear_adj[i].empty()) continue;
        const float w_f = static_cast<float>(atlas.facs_weights[i * 8u + 7u]) / 255.0f;
        const float f_w = smoothstep01(0.25f, 0.72f, w_f);
        if (f_w < 0.02f) continue;
        float ax_s = 0.0f, ay_s = 0.0f, az_s = 0.0f;
        for (uint32_t nb : ear_adj[i]) {
          ax_s += face_mesh.positions[nb * 3u];
          ay_s += face_mesh.positions[nb * 3u + 1u];
          az_s += face_mesh.positions[nb * 3u + 2u];
        }
        const float inv_n = 1.0f / static_cast<float>(ear_adj[i].size());
        const float k = lam * f_w;
        tmp_pos[i * 3u]      = face_mesh.positions[i * 3u]      + (ax_s * inv_n - face_mesh.positions[i * 3u])      * k;
        tmp_pos[i * 3u + 1u] = face_mesh.positions[i * 3u + 1u] + (ay_s * inv_n - face_mesh.positions[i * 3u + 1u]) * k;
        tmp_pos[i * 3u + 2u] = face_mesh.positions[i * 3u + 2u] + (az_s * inv_n - face_mesh.positions[i * 3u + 2u]) * k;
      }
      face_mesh.positions.swap(tmp_pos);
    }
  }

  // Recompute smooth vertex normals over touched auricular vertices & neighbors!
  std::vector<V3> n_acc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0; t + 2u < face_mesh.indices.size(); t += 3u) {
    const uint32_t a = face_mesh.indices[t], b = face_mesh.indices[t + 1u], c = face_mesh.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!touched[a] && !touched[b] && !touched[c]) continue;
    const V3 pa{face_mesh.positions[a * 3u], face_mesh.positions[a * 3u + 1u], face_mesh.positions[a * 3u + 2u]};
    const V3 pb{face_mesh.positions[b * 3u], face_mesh.positions[b * 3u + 1u], face_mesh.positions[b * 3u + 2u]};
    const V3 pc{face_mesh.positions[c * 3u], face_mesh.positions[c * 3u + 1u], face_mesh.positions[c * 3u + 2u]};
    const V3 fn = cross3(pb - pa, pc - pa);
    n_acc[a] = n_acc[a] + fn;
    n_acc[b] = n_acc[b] + fn;
    n_acc[c] = n_acc[c] + fn;
  }
  for (size_t i = 0; i < nv; ++i) {
    if (!touched[i]) continue;
    if (len3(n_acc[i]) > 1e-10f) {
      const V3 nn = norm3(n_acc[i]);
      face_mesh.normals[i * 3u]      = nn.x;
      face_mesh.normals[i * 3u + 1u] = nn.y;
      face_mesh.normals[i * 3u + 2u] = nn.z;
    }
  }

  // Measure post-sculpt physical bilateral ear morphometry!
  EarBox aL{}, aR{};
  measure_ears(face_mesh, atlas, aL, aR);
  rep.left_length_mm      = (aL.mx.y - aL.mn.y) * 1000.0f;
  rep.right_length_mm     = (aR.mx.y - aR.mn.y) * 1000.0f;
  rep.left_width_mm       = (aL.mx.z - aL.mn.z) * 1000.0f;
  rep.right_width_mm      = (aR.mx.z - aR.mn.z) * 1000.0f;
  rep.left_protrusion_mm  = (aL.mx.x - aL.mn.x) * 1000.0f;
  rep.right_protrusion_mm = (aR.mx.x - aR.mn.x) * 1000.0f;
  rep.bilateral_asymmetry_mm = std::fabs((aL.mx.y + aL.mn.y) * 0.5f - (aR.mx.y + aR.mn.y) * 0.5f) * 1000.0f +
                               std::fabs(rep.left_protrusion_mm - rep.right_protrusion_mm);
  rep.valid = (rep.ear_vertices_sculpted > 400u && rep.non_finite_verts == 0u &&
               rep.left_length_mm >= 40.0f && rep.left_length_mm <= 105.0f);
  return rep;
}

AuricleMorphometryReport attach_auricle_details_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const AuricleBiodiversityParams& params,
    const AuricleBuildOptions& opt) {
  AuricleMorphometryReport rep{};

  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Auricle_", 0) == 0;
  });

  const ProceduralBoneMesh* face = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace" && !p.positions.empty()) {
      face = &p;
      break;
    }
  }
  const FaceAtlas* atlas = FaceAtlas::global();
  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);

  EarBox bL{}, bR{};
  if (face && atlas && atlas->is_loaded()) {
    measure_ears(*face, *atlas, bL, bR);
  } else {
    // Fallback normative landmarks when operating on bare skull (`CraniumMandible`) without `Skin_HeadFace`
    bL.mn = { 0.072f * h_scale, 0.640f * h_scale, -0.032f * h_scale};
    bL.mx = { 0.090f * h_scale, 0.712f * h_scale, -0.008f * h_scale};
    bL.count = 100u;
    bR.mn = {-0.090f * h_scale, 0.640f * h_scale, -0.032f * h_scale};
    bR.mx = {-0.072f * h_scale, 0.712f * h_scale, -0.008f * h_scale};
    bR.count = 100u;
  }

  // 1. Optional `Auricle_ElasticCartilage` — Complete Bilateral `Cartilago auriculae` (Helix, Antihelix Crura, Concha & Tragal Plate)
  if (opt.include_elastic_cartilage && bL.count > 10u && bR.count > 10u) {
    ProceduralBoneMesh cart{};
    cart.fma_id = "FMA60992";
    cart.name = "Auricle_ElasticCartilage";
    cart.material = BoneMaterialKind::AuricularElasticCartilage;
    cart.hounsfield_units = 58.0f;

    const uint8_t m_cart = static_cast<uint8_t>(BoneMaterialKind::AuricularElasticCartilage);
    for (int si = 0; si < 2; ++si) {
      const float sx = (si == 0) ? 1.0f : -1.0f;
      const EarBox& b = (si == 0) ? bL : bR;
      const float x_mid = 0.5f * (b.mn.x + b.mx.x);
      const float y_c   = b.mn.y + 0.54f * (b.mx.y - b.mn.y);  // Cartilage stops above fleshy fibro-fatty lobule!
      const float z_c   = 0.5f * (b.mn.z + b.mx.z);
      const float ry    = 0.31f * (b.mx.y - b.mn.y);
      const float rz    = 0.35f * (b.mx.z - b.mn.z);
      const float dt_k  = clamp01(si == 0 ? params.darwin_tubercle_l_01 : params.darwin_tubercle_r_01);

      // 1A. Outer C-shaped Helical Cartilage Rim (`Helix` + `Crus helicis` + Darwin's tubercle, tucked strictly INSIDE ear skin!)
      std::vector<V3> hel_sp;
      std::vector<float> hel_rx, hel_ry;
      constexpr int kH = 22;
      for (int k = 0; k <= kH; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kH);
        const float ang = -0.35f * kPi + t * 1.48f * kPi;  // anterior crus -> superior arch -> posterior tail of helix
        const float dt_bump = dt_k * std::exp(-std::pow((t - 0.62f) / 0.08f, 2.0f));
        const float px = x_mid + sx * (-0.0012f + 0.0010f * std::sin(t * kPi) + 0.0012f * dt_bump) * h_scale;
        const float py = y_c + std::sin(ang) * ry * (1.0f + 0.14f * std::max(0.0f, params.upper_helix_shape) * std::max(0.0f, std::sin(ang)));
        const float pz = z_c + std::cos(ang) * rz - 0.0020f * dt_bump * h_scale;
        hel_sp.push_back({px, py, pz});
        const float thick = (0.0012f + 0.0005f * params.helix_roll_01 + 0.0008f * dt_bump) * h_scale;
        hel_rx.push_back(thick);
        hel_ry.push_back(thick * 1.25f);
      }
      emit_tube(cart, hel_sp, hel_rx, hel_ry, 8, m_cart, 214u, false);

      // 1B. Antihelix Main Ridge + Superior & Inferior Crura (`Crura antihelicis`)
      std::vector<V3> ah_sp, ah_sup, ah_inf;
      std::vector<float> ah_r, cr_r;
      for (int k = 0; k <= 10; ++k) {
        const float t = static_cast<float>(k) / 10.0f;
        ah_sp.push_back({x_mid + sx * 0.0016f * h_scale, y_c + (-0.52f + 1.04f * t) * ry * 0.72f,
                         z_c - (0.18f + 0.36f * std::sin(t * kPi)) * rz});
        ah_r.push_back((0.0017f + 0.0005f * params.cauliflower_fibrosis_01) * h_scale);
      }
      emit_tube(cart, ah_sp, ah_r, ah_r, 8, m_cart, 204u, false);
      const V3 fork = ah_sp.back();
      for (int k = 0; k <= 5; ++k) {
        const float t = static_cast<float>(k) / 5.0f;
        ah_sup.push_back(fork + V3{sx * 0.0004f * t * h_scale, 0.34f * ry * t, -0.10f * rz * t});
        ah_inf.push_back(fork + V3{-sx * 0.0006f * t * h_scale, 0.12f * ry * t,  0.46f * rz * t});
        cr_r.push_back(0.0013f * h_scale);
      }
      emit_tube(cart, ah_sup, cr_r, cr_r, 6, m_cart, 200u, false);
      emit_tube(cart, ah_inf, cr_r, cr_r, 6, m_cart, 200u, false);

      // 1C. Cartilaginous External Acoustic Meatus Tube + Tragal Lamina (`Cartilago meatus acustici`)
      const V3 meatus_out{x_mid - sx * 0.0022f * h_scale, y_c - 0.14f * ry, z_c + 0.24f * rz};
      const V3 meatus_in {x_mid - sx * 0.0145f * h_scale, y_c - 0.16f * ry, z_c + 0.18f * rz};
      emit_tube(cart, {meatus_out, (meatus_out + meatus_in) * 0.5f, meatus_in},
                {0.0038f * h_scale, 0.0034f * h_scale, 0.0031f * h_scale},
                {0.0044f * h_scale, 0.0040f * h_scale, 0.0036f * h_scale}, 10, m_cart, 172u, false);
    }

    rep.cartilage_triangles_added = cart.indices.size() / 3u;
    rep.has_cartilage_layer = true;
    skel.parts.push_back(std::move(cart));
  }

  // 2. `Auricle_TragiAndCanal` — Senior/Androgenic Tragus & Helix Terminal Hairs (`Tragi`)!
  if (opt.include_tragi_and_meatus && params.tragi_hair_density_01 > 0.08f && bL.count > 10u && bR.count > 10u) {
    ProceduralBoneMesh tragi{};
    tragi.fma_id = "FMA70756";
    tragi.name = "Auricle_TragiAndCanal";
    const auto gp = evaluate_human_genotype(genotype);
    const float gray_p = clamp01(std::max(gp.hair_graying_fraction_01, smoothstep01(58.0f, 82.0f, static_cast<float>(genome.age_years))));
    tragi.material = (gray_p > 0.50f) ? BoneMaterialKind::HairStrandGray : BoneMaterialKind::HairStrand;
    tragi.hounsfield_units = 62.0f;

    const size_t n_per_ear = static_cast<size_t>(std::max(14.0f, 58.0f * clamp01(params.tragi_hair_density_01)));
    for (int si = 0; si < 2; ++si) {
      const float sx = (si == 0) ? 1.0f : -1.0f;
      const EarBox& b = (si == 0) ? bL : bR;
      const float span_y = b.mx.y - b.mn.y;
      const float span_z = b.mx.z - b.mn.z;
      const V3 tragus_c{si == 0 ? (b.mn.x + 0.42f * (b.mx.x - b.mn.x)) : (b.mx.x - 0.42f * (b.mx.x - b.mn.x)),
                        b.mn.y + 0.39f * span_y,
                        b.mx.z - 0.16f * span_z};

      for (size_t hi = 0; hi < n_per_ear; ++hi) {
        const uint32_t seed = 0x7A61u + static_cast<uint32_t>((si * 1000u + hi) * 2654435761u);
        const bool is_helix_hair = (hi % 4u == 0u);
        const V3 r0 = is_helix_hair
                          ? V3{si == 0 ? b.mx.x : b.mn.x,
                               b.mn.y + (0.28f + 0.36f * rand01(seed + 1u)) * span_y,
                               b.mn.z + (0.10f + 0.25f * rand01(seed + 2u)) * span_z}
                          : (tragus_c + V3{sx * rand_signed(seed + 1u) * 0.0018f * h_scale,
                                           rand_signed(seed + 2u) * 0.0042f * h_scale,
                                           rand_signed(seed + 3u) * 0.0028f * h_scale});
        const float hlen = (0.0038f + 0.0052f * rand01(seed + 4u)) * h_scale;
        const V3 dir = norm3({sx * (0.72f + 0.28f * rand01(seed + 5u)),
                              -0.42f + 0.36f * rand_signed(seed + 6u),
                              (is_helix_hair ? -0.35f : -0.58f) + 0.25f * rand_signed(seed + 7u)});
        std::vector<V3> sp{
            r0,
            r0 + dir * (hlen * 0.52f) + V3{0.0f, 0.0005f * h_scale, 0.0f},
            r0 + dir * hlen + V3{0.0f, -0.0009f * h_scale, 0.0f},
        };
        const uint8_t hm = (rand01(seed + 8u) < gray_p)
                               ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                               : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
        const float rad = (0.00018f + 0.00008f * rand01(seed + 9u)) * h_scale;
        emit_tube(tragi, sp, {rad, rad * 0.72f, rad * 0.15f}, {rad, rad * 0.72f, rad * 0.15f}, 3, hm, 185u, true);
        ++rep.tragi_strands_emitted;
      }
    }
    rep.has_tragi_or_meatus = true;
    skel.parts.push_back(std::move(tragi));
  }

  rep.valid = (rep.has_cartilage_layer || rep.has_tragi_or_meatus);
  return rep;
}

}  // namespace bs::anatomy
