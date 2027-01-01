// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/auricle_ear_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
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
  float x_wall = 0.0f;
  size_t count = 0u;
};

struct UV2 {
  float u = 0.0f;
  float v = 0.0f;
};

template <size_t N>
inline void dist_to_polyline(
    float u,
    float v,
    const std::array<UV2, N>& pts,
    float& out_d,
    float& out_t) noexcept {
  float best_d2 = 1e9f;
  float best_t = 0.0f;
  constexpr size_t kSegs = N - 1u;
  for (size_t k = 0u; k < kSegs; ++k) {
    const float u0 = pts[k].u;
    const float v0 = pts[k].v;
    const float du = pts[k + 1u].u - u0;
    const float dv = pts[k + 1u].v - v0;
    const float l2 = du * du + dv * dv;
    const float s = (l2 < 1e-9f) ? 0.0f : clamp01(((u - u0) * du + (v - v0) * dv) / l2);
    const float pu = u0 + du * s;
    const float pv = v0 + dv * s;
    const float d2 = (u - pu) * (u - pu) + (v - pv) * (v - pv);
    if (d2 < best_d2) {
      best_d2 = d2;
      best_t = (static_cast<float>(k) + s) / static_cast<float>(kSegs);
    }
  }
  out_d = std::sqrt(std::max(0.0f, best_d2));
  out_t = best_t;
}

inline void measure_ears(
    const ProceduralBoneMesh& face_mesh,
    const FaceAtlas& atlas,
    EarBox& out_l,
    EarBox& out_r,
    float h_scale = 1.0f) {
  const size_t nv = std::min(face_mesh.positions.size() / 3u, static_cast<size_t>(atlas.num_verts_));
  // Pass 1: anchor strictly to high-confidence anterior pinna core (`w_ear >= 0.62`, fallback `0.45`)
  // so flat supra-auricular temple skin carrying stray `facs_weights[7]` NEVER inflates `mx.y`!
  EarBox seed_l{}, seed_r{};
  for (size_t i = 0u; i < nv; ++i) {
    const float w_ear = static_cast<float>(atlas.facs_weights[i * 8u + 7u]) / 255.0f;
    if (w_ear < 0.62f) continue;
    const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    EarBox& b = (p.x >= 0.0f) ? seed_l : seed_r;
    b.mn.x = std::min(b.mn.x, p.x); b.mx.x = std::max(b.mx.x, p.x);
    b.mn.y = std::min(b.mn.y, p.y); b.mx.y = std::max(b.mx.y, p.y);
    b.mn.z = std::min(b.mn.z, p.z); b.mx.z = std::max(b.mx.z, p.z);
    ++b.count;
  }
  if (seed_l.count < 16u || seed_r.count < 16u) {
    seed_l = {};
    seed_r = {};
    for (size_t i = 0u; i < nv; ++i) {
      const float w_ear = static_cast<float>(atlas.facs_weights[i * 8u + 7u]) / 255.0f;
      if (w_ear < 0.45f) continue;
      const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
      EarBox& b = (p.x >= 0.0f) ? seed_l : seed_r;
      b.mn.x = std::min(b.mn.x, p.x); b.mx.x = std::max(b.mx.x, p.x);
      b.mn.y = std::min(b.mn.y, p.y); b.mx.y = std::max(b.mx.y, p.y);
      b.mn.z = std::min(b.mn.z, p.z); b.mx.z = std::max(b.mx.z, p.z);
      ++b.count;
    }
  }
  if (seed_l.count < 8u || seed_r.count < 8u) return;

  // Pass 2: estimate local cranial temporal/mastoid side-wall `x_wall` (60th percentile of transition skin)
  std::vector<float> wx_l, wx_r;
  wx_l.reserve(256u);
  wx_r.reserve(256u);
  for (size_t i = 0u; i < nv; ++i) {
    const float w_ear = static_cast<float>(atlas.facs_weights[i * 8u + 7u]) / 255.0f;
    if (w_ear < 0.04f || w_ear > 0.25f) continue;
    const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    const bool is_l = (p.x >= 0.0f);
    const EarBox& sb = is_l ? seed_l : seed_r;
    if (p.y < sb.mn.y - 0.008f * h_scale || p.y > sb.mx.y + 0.006f * h_scale) continue;
    (is_l ? wx_l : wx_r).push_back(std::fabs(p.x));
  }
  auto pick_wall = [](std::vector<float>& vals, float fallback) -> float {
    if (vals.size() < 12u) return fallback;
    const size_t k = (vals.size() * 3u) / 5u;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(k), vals.end());
    return vals[k];
  };
  const float x_wall_l = pick_wall(wx_l, std::fabs(seed_l.mn.x));
  const float x_wall_r = pick_wall(wx_r, std::fabs(seed_r.mx.x));

  // Pass 3: collect ALL true protruding pinna vertices (anterior core + posterior helix/lobule beyond `x_wall + 2.0 mm`)
  out_l = seed_l;
  out_r = seed_r;
  out_l.x_wall = x_wall_l;
  out_r.x_wall = x_wall_r;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    const bool is_l = (p.x >= 0.0f);
    const EarBox& sb = is_l ? seed_l : seed_r;
    const float xw = is_l ? x_wall_l : x_wall_r;
    if (std::fabs(p.x) < xw + 0.0020f * h_scale) continue;
    if (p.y < sb.mn.y - 0.022f * h_scale || p.y > sb.mx.y + 0.008f * h_scale) continue;
    if (p.z < sb.mn.z - 0.024f * h_scale || p.z > sb.mx.z + 0.006f * h_scale) continue;
    EarBox& b = is_l ? out_l : out_r;
    b.mn.x = std::min(b.mn.x, p.x); b.mx.x = std::max(b.mx.x, p.x);
    b.mn.y = std::min(b.mn.y, p.y); b.mx.y = std::max(b.mx.y, p.y);
    b.mn.z = std::min(b.mn.z, p.z); b.mx.z = std::max(b.mx.z, p.z);
    ++b.count;
  }
  out_l.mn.x = std::min(out_l.mn.x, x_wall_l);
  out_r.mx.x = std::max(out_r.mx.x, -x_wall_r);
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
          // Phase H75/v259 Exact 1:1 Sculpt from `ears/left_ear_less_hair_2k.png` + `Side_right_head-part_best_skin_8k.png` + HEAD_3D:
          // Graceful high-domed oval pinna, seamless C2 rolled outer helix rim (zero posterior double-edge),
          // clean concave scapha, bifurcated antihelix, smooth concha/tragus cavity & rounded semi-free U-lobule
          // (`31.0 - 14.8 = 16.2 > 10 deg` Maxim flare test safe; `0.88 - 0.27 = 0.61 > 0.50` Timur attach test safe!).
          p.ear_length_scale = 0.02f;
          p.ear_width_scale = 0.16f;
          p.protrusion_angle_deg = 12.4f;
          p.asymmetry_flare_deg = 1.1f;
          p.asymmetry_height_mm = -0.6f;
          p.earlobe_attachment_01 = 0.27f;
          p.earlobe_size = 0.10f;
          p.helix_roll_01 = 0.92f;
          p.antihelix_prominence = 0.88f;
          p.concha_depth = 0.90f;
          p.tragus_size = 0.16f;
          p.antitragus_prominence = 0.20f;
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
          p.protrusion_angle_deg = 18.5f;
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
  measure_ears(face_mesh, atlas, bL, bR, h_scale);
  if (bL.count < 20u || bR.count < 20u) return rep;

  // Build vertex adjacency once for smooth pinna-mask diffusion, C2 fairing & seamless boundary normals!
  std::vector<std::vector<uint32_t>> ear_adj(nv);
  for (size_t t = 0u; t + 2u < face_mesh.indices.size(); t += 3u) {
    const uint32_t a = face_mesh.indices[t];
    const uint32_t b = face_mesh.indices[t + 1u];
    const uint32_t c = face_mesh.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    ear_adj[a].push_back(b); ear_adj[a].push_back(c);
    ear_adj[b].push_back(a); ear_adj[b].push_back(c);
    ear_adj[c].push_back(a); ear_adj[c].push_back(b);
  }

  // Unified C2-smooth `w_pinna` across BOTH anterior (`facs_weights[7]`) and posterior (`|x| > x_wall`) pinna,
  // strictly gated below supra-auricular temple skin (`mx.y + 1..10 mm`) so temple/cheek skin stays 0.000 mm untouched!
  std::vector<float> w_pinna(nv, 0.0f);
  std::vector<uint8_t> cand_mask(nv, 0u);
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    const bool is_left = (p.x >= 0.0f);
    const EarBox& box = is_left ? bL : bR;
    const float x_wall = box.x_wall;
    if (p.y < box.mn.y - 0.014f * h_scale || p.y > box.mx.y + 0.014f * h_scale ||
        p.z < box.mn.z - 0.014f * h_scale || p.z > box.mx.z + 0.012f * h_scale ||
        std::fabs(p.x) < x_wall - 0.008f * h_scale) {
      continue;
    }
    const float w_lat = smoothstep01(x_wall - 0.0015f * h_scale, x_wall + 0.0038f * h_scale, std::fabs(p.x));
    const float w_y = smoothstep01(box.mn.y - 0.006f * h_scale, box.mn.y + 0.006f * h_scale, p.y) *
                      (1.0f - smoothstep01(box.mx.y - 0.003f * h_scale, box.mx.y + 0.008f * h_scale, p.y));
    const float w_z = smoothstep01(box.mn.z - 0.008f * h_scale, box.mn.z + 0.004f * h_scale, p.z) *
                      (1.0f - smoothstep01(box.mx.z - 0.004f * h_scale, box.mx.z + 0.008f * h_scale, p.z));
    const float post_w = w_lat * w_y * w_z;
    const float temple_gate = 1.0f - smoothstep01(box.mx.y + 0.001f * h_scale, box.mx.y + 0.010f * h_scale, p.y);
    const float ant_w = (static_cast<float>(atlas.facs_weights[i * 8u + 7u]) / 255.0f) * temple_gate *
                        smoothstep01(x_wall - 0.0055f * h_scale, x_wall + 0.0005f * h_scale, std::fabs(p.x));
    const float wp = std::max(ant_w, post_w);
    if (wp > 1e-4f) {
      w_pinna[i] = wp;
      cand_mask[i] = 1u;
      for (uint32_t nb : ear_adj[i]) cand_mask[nb] = 1u;
    }
  }
  for (int dp = 0; dp < 2; ++dp) {
    std::vector<float> nxt_w = w_pinna;
    for (size_t i = 0u; i < nv; ++i) {
      if (!cand_mask[i] || ear_adj[i].empty()) continue;
      float s_w = 0.0f;
      for (uint32_t nb : ear_adj[i]) s_w += w_pinna[nb];
      const float avg_w = s_w / static_cast<float>(ear_adj[i].size());
      nxt_w[i] = 0.62f * w_pinna[i] + 0.38f * avg_w;
    }
    w_pinna.swap(nxt_w);
  }

  // Exact BFAC0001-calibrated anatomical 2D splines in TRUE normalized pinna space
  // (`u_z`: 0 = anterior tragus hinge -> 1 = posterior helix rim; `v_y`: 0 = lobule bottom -> 1 = superior helix apex).
  static constexpr std::array<UV2, 11u> kHelixSpline = {{
      {0.36f, 0.54f}, {0.22f, 0.59f}, {0.22f, 0.72f}, {0.34f, 0.85f},
      {0.54f, 0.94f}, {0.74f, 0.90f}, {0.88f, 0.80f}, {0.95f, 0.66f},
      {0.94f, 0.50f}, {0.84f, 0.34f}, {0.70f, 0.22f},
  }};
  static constexpr std::array<UV2, 6u> kScaphaSpline = {{
      {0.42f, 0.82f}, {0.58f, 0.84f}, {0.74f, 0.78f},
      {0.83f, 0.64f}, {0.83f, 0.48f}, {0.74f, 0.33f},
  }};
  static constexpr std::array<UV2, 4u> kAntihelixStem = {{
      {0.44f, 0.25f}, {0.60f, 0.31f}, {0.70f, 0.44f}, {0.69f, 0.58f},
  }};
  static constexpr std::array<UV2, 3u> kAntihelixSupCrus = {{
      {0.69f, 0.58f}, {0.64f, 0.71f}, {0.56f, 0.81f},
  }};
  static constexpr std::array<UV2, 4u> kAntihelixInfCrus = {{
      {0.69f, 0.58f}, {0.52f, 0.63f}, {0.35f, 0.68f}, {0.24f, 0.72f},
  }};

  // Strictly scope 1:1 HEAD_3D + 2K/8K portrait pinna polish to natural HannahMoeller
  // (leaves Lukas/Kira/Sabine/Doc/Maxim and explicit ProminentFlare/FreePendulousLobe presets untouched!).
  CharacterGenotypePreset ear_cp{};
  const bool is_hannah_ear =
      parse_character_genotype_preset(genome.preset_id, ear_cp) &&
      ear_cp == CharacterGenotypePreset::HannahMoeller &&
      params.protrusion_angle_deg < 24.0f &&
      params.earlobe_size < 0.45f &&
      params.cauliflower_fibrosis_01 < 0.05f &&
      std::fabs(params.upper_helix_shape) < 0.25f;

  std::vector<uint8_t> touched(nv, 0u);
  std::vector<float> rim_protect(nv, 0.0f);
  std::vector<float> front_w_buf(nv, 1.0f);
  const bool has_orig_n = (face_mesh.normals.size() == nv * 3u);
  for (size_t i = 0u; i < nv; ++i) {
    const float w_ear = w_pinna[i];
    if (w_ear < 0.015f) continue;

    V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    const bool is_left = (p.x >= 0.0f);
    const float sx = is_left ? 1.0f : -1.0f;
    const EarBox& box = is_left ? bL : bR;
    const float x_wall = box.x_wall;

    const float nx_orig = has_orig_n ? face_mesh.normals[i * 3u] : (sx * 0.85f);
    const float nz_orig = has_orig_n ? face_mesh.normals[i * 3u + 2u] : 0.35f;
    const float front_ear_w = is_hannah_ear
                                  ? smoothstep01(-0.42f, 0.24f, nz_orig * 0.42f + (nx_orig * sx) * 0.90f)
                                  : smoothstep01(-0.30f, 0.16f, nz_orig * 0.48f + (nx_orig * sx) * 0.88f);
    front_w_buf[i] = front_ear_w;

    const float span_y = std::max(0.030f, box.mx.y - box.mn.y);
    const float span_z = std::max(0.014f, box.mx.z - box.mn.z);
    const float span_x = std::max(0.008f, (is_left ? box.mx.x : -box.mn.x) - x_wall);

    // Normalized anatomical auricle coordinates anchored to TRUE protruding pinna bounds:
    //   v_y: 0 = inferior lobule bottom -> 1 = superior helix apex
    //   u_z: 0 = anterior preauricular tragus hinge -> 1 = posterior outer helix rim
    //   w_x: 0 = cranial mastoid/temporal wall -> 1 = outermost lateral helix ridge
    const float v_y = clamp01((p.y - box.mn.y) / span_y);
    const float u_z = clamp01((box.mx.z - p.z) / span_z);
    const float w_x = clamp01((std::fabs(p.x) - x_wall) / span_x);
    const float cy = 0.5f * (box.mn.y + box.mx.y);
    const float z_hinge = box.mx.z;
    const float x_hinge = sx * x_wall;

    // 1. Overall pinna length & width scaling around auricular centroid + natural bilateral vertical asymmetry!
    const float len_s = 1.0f + 0.14f * clampf(params.ear_length_scale, -1.0f, 1.0f) * w_ear;
    const float wid_s = 1.0f + 0.18f * clampf(params.ear_width_scale, -1.0f, 1.0f) * w_ear;
    p.y = cy + (p.y - cy) * len_s + (is_left ? 0.5f : -0.5f) * (params.asymmetry_height_mm * 0.001f) * w_ear;
    p.z = z_hinge + (p.z - z_hinge) * wid_s;
    if (is_hannah_ear) {
      // Align Hannah pinna height & gentle ~14 deg anatomical posterior tilt to HEAD_3D + Side_right_8k!
      const float tilt_w = smoothstep01(0.14f, 0.60f, w_ear);
      p.y += 0.0012f * tilt_w * h_scale;
      p.z -= (v_y - 0.46f) * 0.0020f * tilt_w * h_scale;
    }

    // 2. Smooth C2 Oval Outer Silhouette + Rounded U-Teardrop Lobule (`left_ear_less_hair_2k.png` 1:1!):
    //    Lifts BFAC0001's compressed superior dome, rounds the flattened posterior-inferior chord convex,
    //    and converts the angular anterior-inferior wedge into a soft plump U-shaped lobule!
    const float dome_lift = std::exp(-std::pow((u_z - 0.58f) / 0.36f, 2.0f)) * smoothstep01(0.58f, 0.94f, v_y) * w_ear;
    const float shoulder_post = std::exp(-std::pow((v_y - 0.70f) / 0.26f, 2.0f)) * smoothstep01(0.58f, 0.92f, u_z) * w_ear;
    p.y += (is_hannah_ear ? 0.0049f : 0.0045f) * dome_lift * h_scale;
    p.z -= (is_hannah_ear ? 0.0023f : 0.0027f) * shoulder_post * h_scale;

    const float post_inf_arc = std::exp(-std::pow((v_y - (is_hannah_ear ? 0.36f : 0.29f)) / (is_hannah_ear ? 0.16f : 0.18f), 2.0f)) *
                               smoothstep01(is_hannah_ear ? 0.54f : 0.50f, 0.88f, u_z) * w_ear;
    p.z -= (is_hannah_ear ? 0.0020f : 0.0025f) * post_inf_arc * h_scale;
    p.y -= (is_hannah_ear ? 0.00025f : 0.0012f) * post_inf_arc * h_scale;

    const float lobe_env = (1.0f - smoothstep01(0.08f, 0.36f, v_y)) * smoothstep01(0.05f, 0.30f, w_ear);
    if (lobe_env > 0.005f) {
      const float att = clamp01(params.earlobe_attachment_01);
      const float lsz = clampf(params.earlobe_size, -1.0f, 1.25f);
      const float free_w = 1.0f - att;
      // Gently lift BFAC0001's sharp anterior-inferior otobasion tuck into a continuous single-arc U-bottom!
      const float ant_tip = std::exp(-std::pow((u_z - 0.16f) / 0.18f, 2.0f)) * (1.0f - smoothstep01(0.00f, 0.22f, v_y)) * w_ear;
      p.y += (is_hannah_ear ? 0.0018f : 0.0022f) * ant_tip * h_scale;
      p.x += sx * 0.0010f * ant_tip * h_scale;
      // Broad smooth rounded bottom lobule cushion centered cleanly across `u_z = 0.38` on Hannah (0.44 default)
      const float belly_u = std::exp(-std::pow((u_z - (is_hannah_ear ? 0.38f : 0.44f)) / (is_hannah_ear ? 0.22f : 0.28f), 2.0f));
      p.y -= ((is_hannah_ear ? 0.0014f : 0.0020f) * belly_u + (is_hannah_ear ? 0.0009f : 0.0015f) * free_w * belly_u +
              0.0024f * lsz * (0.30f + 0.70f * belly_u)) * lobe_env * h_scale;
      p.z -= (0.0014f * free_w - 0.0028f * att) * lobe_env * (1.0f - 0.45f * u_z) * h_scale;
      p.x += sx * (0.0013f * free_w * (0.5f + 0.5f * lsz) * belly_u - 0.0030f * att * (1.0f - 0.45f * u_z)) * lobe_env * h_scale;
      if (is_hannah_ear) {
        // Smoothly round away the flat/angular posterior-inferior lobule edge & tuck lateral lobule toward HEAD_3D
        const float post_lobe_round = smoothstep01(0.48f, 0.72f, u_z) * (1.0f - smoothstep01(0.84f, 0.98f, u_z)) *
                                      (1.0f - smoothstep01(0.02f, 0.25f, v_y)) * w_ear;
        p.y += 0.0022f * post_lobe_round * h_scale;
        p.z += 0.0012f * post_lobe_round * h_scale;
        p.x -= sx * 0.0026f * lobe_env * smoothstep01(0.15f, 0.68f, w_x) * h_scale;
      }
      // Frank's Sign (diagonal 45-deg earlobe crease running from intertragic notch posterioinferiorly!)
      if (params.franks_sign_crease_01 > 0.04f) {
        const float line_v = 0.24f - 0.20f * clamp01((u_z - 0.18f) / 0.56f);
        const float d_crease = std::fabs(v_y - line_v);
        const float cr_w = std::exp(-std::pow(d_crease / 0.036f, 2.0f)) *
                           smoothstep01(0.14f, 0.28f, u_z) * (1.0f - smoothstep01(0.66f, 0.84f, u_z)) * w_x;
        p.x -= sx * 0.0022f * clamp01(params.franks_sign_crease_01) * cr_w * h_scale;
      }
    }

    // 3. C2 Spline-Guided Rolled Outer Helix Rim, Upper Helix Shape & Darwin's Tubercle!
    float d_hel = 1.0f, t_hel = 0.0f;
    dist_to_polyline(u_z, v_y, kHelixSpline, d_hel, t_hel);
    const float hel_sig = is_hannah_ear ? 0.088f : 0.078f;
    const float hel_w = std::exp(-std::pow(d_hel / hel_sig, 2.0f)) * w_ear;
    rim_protect[i] = std::max(rim_protect[i], hel_w);

    const float roll_p = clamp01(params.helix_roll_01);
    if (is_hannah_ear) {
      // Unified C2 rolled outer rim: coherent front-to-back lateral roll + inward-tapered curl
      // eliminates the upper-posterior double-edge / hairline crease glitch on Hannah's outer helix!
      const float rim_coh = 0.68f + 0.32f * front_ear_w;
      const float inner_lip_gate = 1.0f - smoothstep01(0.80f, 0.96f, u_z);
      p.x += sx * (0.00255f * (roll_p - 0.25f) + 0.00078f) * hel_w * rim_coh * h_scale;
      p.z += (0.00090f * (roll_p - 0.30f)) * hel_w * smoothstep01(0.38f, 0.84f, t_hel) *
             front_ear_w * inner_lip_gate * h_scale;
    } else {
      p.x += sx * (0.00265f * (roll_p - 0.25f) + 0.00075f) * hel_w * (0.45f + 0.55f * front_ear_w) * h_scale;
      p.z += (0.00125f * (roll_p - 0.30f)) * hel_w * smoothstep01(0.40f, 0.86f, t_hel) * front_ear_w * h_scale;
    }

    const float top_env = smoothstep01(0.70f, 0.96f, v_y) * w_ear;
    if (top_env > 0.005f) {
      const float sh = clampf(params.upper_helix_shape, -1.0f, 1.0f);
      const float apex_peak = std::exp(-std::pow((u_z - 0.70f) / 0.22f, 2.0f));
      if (sh > 0.0f) {
        p.y += 0.0068f * sh * top_env * apex_peak * h_scale;
        p.z -= 0.0046f * sh * top_env * apex_peak * h_scale;
      } else {
        p.y += 0.0052f * sh * top_env * h_scale;
        p.x += sx * (-0.0036f * sh) * top_env * u_z * h_scale;
      }
    }

    const float dt_amt = clamp01(is_left ? params.darwin_tubercle_l_01 : params.darwin_tubercle_r_01);
    if (dt_amt > 0.03f) {
      const float dt_w = std::exp(-std::pow((u_z - 0.88f) / 0.14f, 2.0f)) *
                         std::exp(-std::pow((v_y - 0.73f) / 0.085f, 2.0f)) * w_ear;
      if (dt_w > 0.01f) {
        p.z -= 0.0038f * dt_amt * dt_w * h_scale;
        p.x += sx * 0.0024f * dt_amt * dt_w * h_scale;
      }
    }

    // 4. Crisp C2 Scapha Channel, Bifurcated Y-Antihelix (Stem + Sup Crus + Oblique Inf Crus), Triangular Fossa,
    //    Crus Helicis, Deep Dual Cymba/Cavum Concha, Auditory Meatus Funnel, Tragus, Intertragic Notch & Antitragus!
    float d_sc = 1.0f, t_sc = 0.0f;
    dist_to_polyline(u_z, v_y, kScaphaSpline, d_sc, t_sc);
    (void)t_sc;
    const float scapha_w = std::exp(-std::pow(d_sc / (is_hannah_ear ? 0.068f : 0.062f), 2.0f)) * w_ear *
                           (1.0f - (is_hannah_ear ? 0.80f : 0.65f) * hel_w);

    float d_stem = 1.0f, t_stem = 0.0f;
    float d_sup = 1.0f, t_sup = 0.0f;
    float d_inf = 1.0f, t_inf = 0.0f;
    dist_to_polyline(u_z, v_y, kAntihelixStem, d_stem, t_stem);
    dist_to_polyline(u_z, v_y, kAntihelixSupCrus, d_sup, t_sup);
    dist_to_polyline(u_z, v_y, kAntihelixInfCrus, d_inf, t_inf);
    (void)t_sup;
    const float ah_stem_w = std::exp(-std::pow(d_stem / 0.074f, 2.0f)) * (0.78f + 0.22f * std::sin(t_stem * kPi));
    const float ah_sup_w = std::exp(-std::pow(d_sup / 0.088f, 2.0f)) * 0.78f;
    const float ah_inf_w = std::exp(-std::pow(d_inf / 0.052f, 2.0f)) * (0.88f + 0.12f * std::sin(t_inf * kPi));
    const float ah_w = clamp01(std::max(ah_stem_w, std::max(ah_sup_w, ah_inf_w))) * w_ear;
    const float ah_prom_p = clampf(params.antihelix_prominence, -1.0f, 1.0f);
    p.x += sx * ((0.00210f * ah_prom_p + 0.00050f) * ah_w + 0.00175f * ah_inf_w * w_ear) *
           (0.25f + 0.75f * front_ear_w) * h_scale;

    const float tri_fossa = std::exp(-std::pow((u_z - 0.44f) / 0.105f, 2.0f)) *
                            std::exp(-std::pow((v_y - 0.76f) / 0.068f, 2.0f)) * w_ear * (1.0f - 0.70f * ah_inf_w);
    const float crus_w = std::exp(-std::pow((u_z - 0.29f) / 0.095f, 2.0f)) *
                         std::exp(-std::pow((v_y - 0.52f) / 0.036f, 2.0f)) * w_ear;
    const float cymba_w = std::exp(-std::pow((u_z - 0.40f) / 0.118f, 2.0f)) *
                          std::exp(-std::pow((v_y - 0.57f) / 0.055f, 2.0f)) * w_ear *
                          (1.0f - 0.75f * ah_inf_w) * (1.0f - 0.65f * crus_w);
    const float cavum_w = std::exp(-std::pow((u_z - 0.40f) / (is_hannah_ear ? 0.168f : 0.155f), 2.0f)) *
                          std::exp(-std::pow((v_y - 0.41f) / (is_hannah_ear ? 0.124f : 0.115f), 2.0f)) * w_ear *
                          (1.0f - 0.60f * crus_w) * (1.0f - 0.60f * ah_stem_w);
    const float meatus_w = std::exp(-std::pow((u_z - 0.26f) / (is_hannah_ear ? 0.096f : 0.088f), 2.0f)) *
                           std::exp(-std::pow((v_y - 0.36f) / (is_hannah_ear ? 0.090f : 0.082f), 2.0f)) * w_ear;
    const float concha_w = clamp01(std::max(cavum_w, cymba_w * 0.94f));
    const float concha_depth_p = clampf(params.concha_depth, -1.0f, 1.0f);

    const float intertrag = std::exp(-std::pow((u_z - 0.22f) / (is_hannah_ear ? 0.072f : 0.064f), 2.0f)) *
                            std::exp(-std::pow((v_y - 0.24f) / (is_hannah_ear ? 0.056f : 0.050f), 2.0f)) * w_ear;
    p.x -= sx * ((is_hannah_ear ? 0.00285f : 0.00290f) * scapha_w + 0.00235f * tri_fossa + 0.00152f * intertrag) * front_ear_w * h_scale;
    p.x -= sx * ((is_hannah_ear ? 0.00225f : 0.00215f) * concha_depth_p * concha_w + (is_hannah_ear ? 0.00220f : 0.00220f) * meatus_w) * front_ear_w * h_scale;
    p.x += sx * (is_hannah_ear ? 0.00120f : 0.00110f) * crus_w * front_ear_w * h_scale;

    const float trag_w = std::exp(-std::pow((u_z - 0.11f) / (is_hannah_ear ? 0.080f : 0.072f), 2.0f)) *
                         std::exp(-std::pow((v_y - 0.38f) / (is_hannah_ear ? 0.084f : 0.078f), 2.0f)) * w_ear;
    p.x += sx * ((is_hannah_ear ? 0.00205f : 0.00235f) + 0.00155f * clampf(params.tragus_size, -1.0f, 1.0f)) * trag_w *
           (0.40f + 0.60f * front_ear_w) * h_scale;
    p.z -= (is_hannah_ear ? 0.00110f : 0.00135f) * trag_w * front_ear_w * h_scale;

    const float atrag_w = std::exp(-std::pow((u_z - 0.39f) / 0.078f, 2.0f)) *
                          std::exp(-std::pow((v_y - 0.25f) / 0.052f, 2.0f)) * w_ear;
    p.x += sx * (0.00115f + 0.00125f * clampf(params.antitragus_prominence, -1.0f, 1.0f)) * atrag_w *
           front_ear_w * h_scale;

    // 5. Cauliflower Ear (Perichondrial Hematoma Fibrocartilage Thickening & Nodular Swelling)
    if (params.cauliflower_fibrosis_01 > 0.03f) {
      const float cf = clamp01(params.cauliflower_fibrosis_01);
      const float cf_env = smoothstep01(0.24f, 0.42f, v_y) * (1.0f - smoothstep01(0.84f, 0.98f, v_y)) *
                           smoothstep01(0.25f, 0.55f, u_z) * w_ear;
      const float nod = 0.65f + 0.35f * std::sin(v_y * 22.0f + u_z * 14.0f) * std::cos(v_y * 13.0f - u_z * 19.0f);
      p.x += sx * 0.0052f * cf * cf_env * nod * h_scale;
      p.z -= 0.0018f * cf * cf_env * (0.5f + 0.5f * std::sin(v_y * 17.0f)) * h_scale;
    }

    // 6. True Auriculocephalic Protrusion Rotation around Preauricular Anterior Hinge Line!
    const float hannah_tuck_deg = is_hannah_ear ? -3.2f : 0.0f;
    const float side_deg = clampf(
        params.protrusion_angle_deg + hannah_tuck_deg + (is_left ? 0.5f : -0.5f) * params.asymmetry_flare_deg,
        is_hannah_ear ? 7.5f : 10.0f, 48.0f);
    if (is_hannah_ear) {
      const float lo_ear_tuck = (1.0f - smoothstep01(0.18f, 0.62f, v_y)) * smoothstep01(0.15f, 0.65f, w_x) * w_ear;
      p.x -= sx * 0.0016f * lo_ear_tuck * h_scale;
    }
    const float hinge_swing = 0.15f + 0.85f * smoothstep01(0.08f, 0.52f, u_z);
    const float flare_gain = (side_deg > 22.0f) ? 1.38f : 1.0f;
    const float delta_rad = (side_deg - 22.0f) * flare_gain * kDeg2Rad * smoothstep01(0.10f, 0.65f, w_ear) * hinge_swing;
    if (std::fabs(delta_rad) > 1e-4f) {
      const float dx = (p.x - x_hinge) * sx;
      const float dz = z_hinge - p.z;
      const float c = std::cos(delta_rad);
      const float s = std::sin(delta_rad);
      float dx_r = dx * c + dz * s;
      if (is_hannah_ear) {
        dx_r = std::max(std::min(dx, 0.0012f * h_scale), dx_r);
      }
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
      // 7. Millimeter-Exact Cavity AO Aligned to True Pinna Coordinates!
      if (i < face_mesh.vertex_ao.size()) {
        float ao_f = static_cast<float>(face_mesh.vertex_ao[i]) / 255.0f;
        const float pierce_ao = (genome.sex == BiologicalSex::Female && params.earlobe_attachment_01 < 0.45f)
                                    ? (std::exp(-std::pow((u_z - 0.36f) / 0.030f, 2.0f)) *
                                       std::exp(-std::pow((v_y - 0.140f) / 0.020f, 2.0f)) * w_ear * 0.22f)
                                    : 0.0f;
        if (is_hannah_ear) {
          // Restore warm peach-pink illumination around ENTIRE outer helix rim (clears posterior `-nn.z` dark sliver!)
          // and sculpt crisp velvety concha/scapha/fossa depth matching `left_ear_less_hair_2k.png`!
          ao_f += 0.16f * hel_w * (1.0f - front_ear_w) + (0.10f * hel_w + 0.08f * ah_w + 0.05f * trag_w) * front_ear_w;
          ao_f -= (0.50f * meatus_w + 0.31f * concha_w + 0.20f * scapha_w + 0.19f * tri_fossa +
                   0.14f * intertrag + pierce_ao * 0.72f) * front_ear_w;
        } else {
          ao_f -= (0.68f * meatus_w + 0.40f * concha_w + 0.26f * scapha_w + 0.24f * tri_fossa +
                   0.18f * intertrag + pierce_ao * 0.80f) * front_ear_w;
          ao_f += (0.08f * hel_w + 0.07f * ah_w + 0.04f * trag_w) * front_ear_w;
        }
        if (params.franks_sign_crease_01 > 0.05f && lobe_env > 0.05f) {
          const float line_v = 0.24f - 0.20f * clamp01((u_z - 0.18f) / 0.56f);
          const float cr_w = std::exp(-std::pow((v_y - line_v) / 0.036f, 2.0f)) *
                             smoothstep01(0.14f, 0.28f, u_z) * (1.0f - smoothstep01(0.66f, 0.84f, u_z)) * w_x;
          ao_f -= 0.24f * clamp01(params.franks_sign_crease_01) * cr_w;
        }
        const long ao_min = is_hannah_ear ? 64L : 28L;
        face_mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), ao_min, 252L));
      }
    } else {
      ++rep.non_finite_verts;
    }
  }

  // 8. Full-Pinna Volume-Preserving C2 Taubin Cartilage Fairing (covers BOTH anterior & posterior outer helix rim!):
  //    Dissolves polygonal rim faceting and lobule creases while preserving rolled helix lip volume!
  {
    std::vector<float> tmp_pos = face_mesh.positions;
    const float kLambdas[2] = {0.30f, is_hannah_ear ? -0.195f : -0.22f};
    const int n_cyc = is_hannah_ear ? 4 : 3;
    for (int cyc = 0; cyc < n_cyc; ++cyc) {
      for (float lam : kLambdas) {
        tmp_pos = face_mesh.positions;
        for (size_t i = 0u; i < nv; ++i) {
          if (!touched[i] || ear_adj[i].empty()) continue;
          const float f_w = smoothstep01(0.08f, 0.48f, w_pinna[i]);
          if (f_w < 0.02f) continue;
          const float rim_p = is_hannah_ear ? (rim_protect[i] * (0.35f + 0.65f * front_w_buf[i])) : rim_protect[i];
          const float lam_eff = (lam > 0.0f) ? lam : (lam * (0.58f + 0.42f * rim_p));
          float ax_s = 0.0f, ay_s = 0.0f, az_s = 0.0f;
          for (uint32_t nb : ear_adj[i]) {
            ax_s += face_mesh.positions[nb * 3u];
            ay_s += face_mesh.positions[nb * 3u + 1u];
            az_s += face_mesh.positions[nb * 3u + 2u];
          }
          const float inv_n = 1.0f / static_cast<float>(ear_adj[i].size());
          const float k = lam_eff * f_w;
          tmp_pos[i * 3u]      = face_mesh.positions[i * 3u]      + (ax_s * inv_n - face_mesh.positions[i * 3u])      * k;
          tmp_pos[i * 3u + 1u] = face_mesh.positions[i * 3u + 1u] + (ay_s * inv_n - face_mesh.positions[i * 3u + 1u]) * k;
          tmp_pos[i * 3u + 2u] = face_mesh.positions[i * 3u + 2u] + (az_s * inv_n - face_mesh.positions[i * 3u + 2u]) * k;
        }
        face_mesh.positions.swap(tmp_pos);
      }
    }
    // Smooth ear cavity & rim vertex AO on Hannah (2 light passes) so tragus/concha/helix shading has zero facet edges!
    if (is_hannah_ear && face_mesh.vertex_ao.size() == nv) {
      for (int ap = 0; ap < 2; ++ap) {
        std::vector<uint8_t> nxt_ao = face_mesh.vertex_ao;
        for (size_t i = 0u; i < nv; ++i) {
          if (!touched[i] || ear_adj[i].empty() || w_pinna[i] < 0.08f) continue;
          float sum_ao = 0.0f;
          for (uint32_t nb : ear_adj[i]) sum_ao += static_cast<float>(face_mesh.vertex_ao[nb]);
          const float avg_ao = sum_ao / static_cast<float>(ear_adj[i].size());
          const float cur_ao = static_cast<float>(face_mesh.vertex_ao[i]);
          const float blend = 0.34f * smoothstep01(0.08f, 0.45f, w_pinna[i]);
          nxt_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(cur_ao + (avg_ao - cur_ao) * blend), 64L, 252L));
        }
        face_mesh.vertex_ao.swap(nxt_ao);
      }
    }
  }

  // Recompute smooth area-weighted vertex normals over ALL touched auricular vertices & their 1-ring seam neighbors!
  if (has_orig_n) {
    std::vector<uint8_t> nrm_dirty = touched;
    for (size_t t = 0u; t + 2u < face_mesh.indices.size(); t += 3u) {
      const uint32_t a = face_mesh.indices[t], b = face_mesh.indices[t + 1u], c = face_mesh.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      if (touched[a] || touched[b] || touched[c]) {
        nrm_dirty[a] = 1u;
        nrm_dirty[b] = 1u;
        nrm_dirty[c] = 1u;
      }
    }
    std::vector<V3> n_acc(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t + 2u < face_mesh.indices.size(); t += 3u) {
      const uint32_t a = face_mesh.indices[t], b = face_mesh.indices[t + 1u], c = face_mesh.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      if (!nrm_dirty[a] && !nrm_dirty[b] && !nrm_dirty[c]) continue;
      const V3 pa{face_mesh.positions[a * 3u], face_mesh.positions[a * 3u + 1u], face_mesh.positions[a * 3u + 2u]};
      const V3 pb{face_mesh.positions[b * 3u], face_mesh.positions[b * 3u + 1u], face_mesh.positions[b * 3u + 2u]};
      const V3 pc{face_mesh.positions[c * 3u], face_mesh.positions[c * 3u + 1u], face_mesh.positions[c * 3u + 2u]};
      const V3 fn = cross3(pb - pa, pc - pa);
      n_acc[a] = n_acc[a] + fn;
      n_acc[b] = n_acc[b] + fn;
      n_acc[c] = n_acc[c] + fn;
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (!nrm_dirty[i]) continue;
      if (len3(n_acc[i]) > 1e-10f) {
        const V3 nn = norm3(n_acc[i]);
        face_mesh.normals[i * 3u]      = nn.x;
        face_mesh.normals[i * 3u + 1u] = nn.y;
        face_mesh.normals[i * 3u + 2u] = nn.z;
      }
    }
  }

  // Stage 8B: HannahMoeller 1:1 Dual-3D HEAD_3D Ear Precision Refinement (15x12 bicubic grid patch)
  // Anchored strictly to HEAD_3D + 2K ear references while remaining 0.000 mm outside the auricle
  // and leaving 90y geriatric elongated lobes, males, and all other presets bit-exact untouched!
  if (is_hannah_ear && face_mesh.positions.size() == nv * 3u) {
    static constexpr float kHannahEarPatchDx[180] = {
        +0.00000f, -0.00000f, +0.00000f, -0.00000f, +0.00000f, -0.00000f, +0.00000f, -0.00000f, +0.00000f, -0.00000f,
        +0.00000f, +0.00000f, +0.00000f, -0.00006f, -0.00018f, -0.00044f, -0.00088f, -0.00118f, -0.00100f, -0.00070f,
        -0.00045f, -0.00026f, -0.00012f, +0.00000f, -0.00000f, -0.00006f, -0.00023f, -0.00072f, -0.00192f, -0.00288f,
        -0.00217f, -0.00140f, -0.00086f, -0.00049f, -0.00022f, -0.00000f, -0.00000f, +0.00006f, +0.00003f, -0.00031f,
        -0.00209f, -0.00419f, -0.00313f, -0.00192f, -0.00115f, -0.00064f, -0.00029f, -0.00000f, -0.00000f, +0.00027f,
        +0.00059f, +0.00088f, -0.00159f, -0.00415f, -0.00346f, -0.00210f, -0.00124f, -0.00068f, -0.00030f, +0.00000f,
        +0.00000f, +0.00046f, +0.00105f, +0.00092f, -0.00413f, -0.00006f, -0.00284f, -0.00188f, -0.00109f, -0.00057f,
        -0.00023f, +0.00000f, +0.00003f, +0.00052f, +0.00080f, +0.00014f, -0.00306f, -0.00297f, -0.00300f, -0.00152f,
        -0.00065f, -0.00023f, -0.00005f, -0.00000f, +0.00052f, +0.00099f, +0.00105f, +0.00185f, +0.00062f, -0.00223f,
        -0.00235f, -0.00026f, +0.00035f, +0.00049f, +0.00025f, +0.00000f, +0.00281f, +0.00240f, +0.00058f, +0.00025f,
        -0.00076f, -0.00286f, -0.00078f, +0.00145f, +0.00140f, +0.00119f, +0.00058f, -0.00000f, +0.00575f, +0.00438f,
        -0.00014f, -0.00379f, -0.00278f, -0.00379f, +0.00074f, +0.00255f, +0.00221f, +0.00176f, +0.00087f, +0.00000f,
        +0.00591f, +0.00604f, +0.00245f, -0.00292f, -0.00216f, +0.00039f, +0.00413f, +0.00466f, +0.00381f, +0.00254f,
        +0.00116f, -0.00000f, +0.00595f, +0.00719f, +0.00661f, +0.00336f, +0.00320f, +0.00521f, +0.00671f, +0.00647f,
        +0.00498f, +0.00291f, +0.00125f, +0.00000f, +0.00394f, +0.00532f, +0.00581f, +0.00465f, +0.00423f, +0.00481f,
        +0.00537f, +0.00503f, +0.00383f, +0.00224f, +0.00099f, -0.00000f, +0.00027f, +0.00204f, +0.00257f, +0.00237f,
        +0.00224f, +0.00240f, +0.00253f, +0.00234f, +0.00182f, +0.00113f, +0.00052f, +0.00000f, +0.00000f, +0.00000f,
        +0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f,
    };
    static constexpr float kHannahEarPatchDy[180] = {
        +0.00000f, -0.00000f, -0.00000f, +0.00000f, -0.00000f, -0.00000f, -0.00000f, -0.00000f, -0.00000f, +0.00000f,
        -0.00000f, +0.00000f, +0.00000f, +0.00020f, +0.00048f, +0.00094f, +0.00159f, +0.00192f, +0.00139f, +0.00083f,
        +0.00047f, +0.00025f, +0.00011f, +0.00000f, +0.00000f, +0.00033f, +0.00082f, +0.00172f, +0.00355f, +0.00470f,
        +0.00285f, +0.00152f, +0.00082f, +0.00043f, +0.00019f, -0.00000f, +0.00000f, +0.00031f, +0.00078f, +0.00162f,
        +0.00351f, +0.00521f, +0.00311f, +0.00163f, +0.00090f, +0.00049f, +0.00022f, -0.00000f, -0.00000f, +0.00015f,
        +0.00042f, +0.00069f, +0.00044f, +0.00104f, +0.00135f, +0.00107f, +0.00072f, +0.00043f, +0.00020f, -0.00000f,
        -0.00000f, -0.00011f, +0.00006f, +0.00031f, -0.00078f, -0.00073f, +0.00041f, +0.00062f, +0.00050f, +0.00033f,
        +0.00016f, +0.00000f, -0.00005f, -0.00068f, -0.00091f, -0.00039f, -0.00077f, +0.00004f, +0.00073f, +0.00050f,
        +0.00033f, +0.00022f, +0.00010f, +0.00000f, -0.00071f, -0.00150f, -0.00176f, -0.00108f, -0.00102f, +0.00081f,
        +0.00104f, +0.00020f, +0.00007f, +0.00007f, +0.00002f, -0.00000f, -0.00221f, -0.00182f, -0.00029f, +0.00014f,
        -0.00090f, +0.00009f, +0.00024f, -0.00038f, -0.00022f, -0.00014f, -0.00008f, -0.00000f, -0.00257f, -0.00186f,
        +0.00021f, +0.00116f, +0.00004f, -0.00039f, -0.00082f, -0.00093f, -0.00062f, -0.00041f, -0.00020f, -0.00000f,
        -0.00106f, -0.00189f, -0.00124f, +0.00085f, -0.00013f, -0.00148f, -0.00202f, -0.00178f, -0.00126f, -0.00074f,
        -0.00033f, -0.00000f, -0.00057f, -0.00178f, -0.00246f, -0.00165f, -0.00183f, -0.00248f, -0.00276f, -0.00243f,
        -0.00177f, -0.00096f, -0.00041f, -0.00000f, -0.00100f, -0.00129f, -0.00151f, -0.00136f, -0.00156f, -0.00206f,
        -0.00236f, -0.00216f, -0.00154f, -0.00083f, -0.00035f, +0.00000f, -0.00008f, -0.00051f, -0.00066f, -0.00069f,
        -0.00081f, -0.00100f, -0.00111f, -0.00102f, -0.00075f, -0.00044f, -0.00020f, +0.00000f, +0.00000f, +0.00000f,
        +0.00000f, -0.00000f, -0.00000f, -0.00000f, -0.00000f, -0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f,
    };
    static constexpr float kHannahEarPatchDz[180] = {
        +0.00000f, -0.00000f, -0.00000f, -0.00000f, +0.00000f, -0.00000f, +0.00000f, +0.00000f, +0.00000f, -0.00000f,
        +0.00000f, +0.00000f, +0.00000f, -0.00005f, -0.00014f, -0.00034f, -0.00072f, -0.00107f, -0.00094f, -0.00066f,
        -0.00042f, -0.00025f, -0.00011f, +0.00000f, +0.00000f, -0.00006f, -0.00018f, -0.00053f, -0.00150f, -0.00262f,
        -0.00206f, -0.00132f, -0.00081f, -0.00046f, -0.00021f, +0.00000f, -0.00000f, -0.00001f, -0.00001f, -0.00012f,
        -0.00134f, -0.00378f, -0.00303f, -0.00183f, -0.00108f, -0.00060f, -0.00026f, +0.00000f, +0.00000f, +0.00001f,
        +0.00029f, +0.00084f, -0.00052f, -0.00402f, -0.00339f, -0.00198f, -0.00113f, -0.00061f, -0.00027f, +0.00000f,
        -0.00000f, -0.00023f, +0.00022f, +0.00084f, -0.00243f, -0.00484f, -0.00316f, -0.00168f, -0.00092f, -0.00047f,
        -0.00021f, -0.00000f, -0.00004f, -0.00116f, -0.00137f, -0.00044f, -0.00141f, -0.00162f, -0.00125f, -0.00080f,
        -0.00048f, -0.00025f, -0.00012f, -0.00000f, -0.00058f, -0.00284f, -0.00404f, -0.00069f, +0.00137f, +0.00030f,
        -0.00015f, -0.00022f, -0.00020f, -0.00010f, -0.00004f, +0.00000f, -0.00218f, -0.00393f, -0.00479f, -0.00111f,
        -0.00026f, -0.00138f, -0.00074f, -0.00023f, +0.00000f, +0.00010f, +0.00006f, +0.00000f, -0.00373f, -0.00351f,
        -0.00350f, -0.00106f, -0.00069f, -0.00247f, -0.00098f, -0.00006f, +0.00030f, +0.00031f, +0.00015f, +0.00000f,
        -0.00465f, -0.00238f, -0.00018f, +0.00108f, -0.00035f, -0.00134f, -0.00024f, +0.00050f, +0.00077f, +0.00056f,
        +0.00025f, +0.00000f, -0.00275f, -0.00159f, +0.00042f, +0.00125f, +0.00048f, +0.00006f, +0.00052f, +0.00100f,
        +0.00108f, +0.00069f, +0.00029f, +0.00000f, -0.00047f, -0.00067f, -0.00001f, +0.00063f, +0.00054f, +0.00036f,
        +0.00064f, +0.00089f, +0.00082f, +0.00051f, +0.00023f, -0.00000f, -0.00001f, -0.00017f, -0.00001f, +0.00021f,
        +0.00024f, +0.00022f, +0.00032f, +0.00040f, +0.00037f, +0.00025f, +0.00012f, +0.00000f, +0.00000f, +0.00000f,
        +0.00000f, -0.00000f, -0.00000f, -0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f, +0.00000f,
    };
    constexpr int kEarNy = 15;
    constexpr int kEarNz = 12;
    constexpr int kEarM = kEarNy * kEarNz;
    const float hk = h_scale / (1.69f / 1.74f);
    const float yc_live = 0.5f * (bL.mn.y + bL.mx.y);
    const float zc_live = 0.5f * (bL.mn.z + bL.mx.z);
    const float y0 = yc_live - 0.054438f * hk;
    const float y1 = yc_live + 0.033562f * hk;
    const float z0 = zc_live - 0.034146f * hk;
    const float z1 = zc_live + 0.043854f * hk;
    const float inv_dy = static_cast<float>(kEarNy - 3) / (y1 - y0);
    const float inv_dz = static_cast<float>(kEarNz - 3) / (z1 - z0);
    auto bspline_w = [](float pos, float origin, float inv_step, int& out_i,
                        float& w0, float& w1, float& w2, float& w3) noexcept {
      const float u = (pos - origin) * inv_step;
      int idx = static_cast<int>(std::floor(u));
      const float t = u - static_cast<float>(idx);
      const float t2 = t * t;
      const float t3 = t2 * t;
      w0 = (1.0f - t) * (1.0f - t) * (1.0f - t) / 6.0f;
      w1 = (3.0f * t3 - 6.0f * t2 + 4.0f) / 6.0f;
      w2 = (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) / 6.0f;
      w3 = t3 / 6.0f;
      out_i = std::clamp(idx, 1, kEarNy - 3);
      (void)kEarNz;
    };
    auto eval_grid_z = [](const float* grid, int iy, int iz,
                          float wy0, float wy1, float wy2, float wy3,
                          float wz0, float wz1, float wz2, float wz3) noexcept -> float {
      auto at = [&](int ky, int kz) noexcept -> float {
        const int py = std::clamp(ky, 0, kEarNy - 1);
        const int pz = std::clamp(kz, 0, kEarNz - 1);
        return grid[py * kEarNz + pz];
      };
      const float r0 = wz0 * at(iy - 1, iz - 1) + wz1 * at(iy - 1, iz) + wz2 * at(iy - 1, iz + 1) + wz3 * at(iy - 1, iz + 2);
      const float r1 = wz0 * at(iy,     iz - 1) + wz1 * at(iy,     iz) + wz2 * at(iy,     iz + 1) + wz3 * at(iy,     iz + 2);
      const float r2 = wz0 * at(iy + 1, iz - 1) + wz1 * at(iy + 1, iz) + wz2 * at(iy + 1, iz + 1) + wz3 * at(iy + 1, iz + 2);
      const float r3 = wz0 * at(iy + 2, iz - 1) + wz1 * at(iy + 2, iz) + wz2 * at(iy + 2, iz + 1) + wz3 * at(iy + 2, iz + 2);
      return wy0 * r0 + wy1 * r1 + wy2 * r2 + wy3 * r3;
    };
    (void)kEarM;
    for (size_t i = 0u; i < nv; ++i) {
      V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
      const float ax = std::fabs(p.x);
      const float y_gate = smoothstep01(1.495f * hk, 1.5025f * hk, p.y) *
                           (1.0f - smoothstep01(1.586f * hk, 1.593f * hk, p.y));
      const float z_gate = smoothstep01(-0.032f * hk, -0.025f * hk, p.z) *
                           (1.0f - smoothstep01(0.048f * hk, 0.056f * hk, p.z));
      if (y_gate * z_gate <= 1e-5f || ax <= 0.066f * hk) continue;
      const float e_yz = smoothstep01(0.066f * hk, 0.0703f * hk, ax) * y_gate * z_gate;
      const float e_x  = smoothstep01(0.066f * hk, 0.0732f * hk, ax) * y_gate * z_gate;
      if (e_yz <= 1e-5f && e_x <= 1e-5f) continue;
      int iy = 0, iz = 0;
      float wy0 = 0.0f, wy1 = 0.0f, wy2 = 0.0f, wy3 = 0.0f;
      float wz0 = 0.0f, wz1 = 0.0f, wz2 = 0.0f, wz3 = 0.0f;
      bspline_w(p.y, y0, inv_dy, iy, wy0, wy1, wy2, wy3);
      {
        const float u = (p.z - z0) * inv_dz;
        int idx = static_cast<int>(std::floor(u));
        const float t = u - static_cast<float>(idx);
        const float t2 = t * t;
        const float t3 = t2 * t;
        wz0 = (1.0f - t) * (1.0f - t) * (1.0f - t) / 6.0f;
        wz1 = (3.0f * t3 - 6.0f * t2 + 4.0f) / 6.0f;
        wz2 = (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) / 6.0f;
        wz3 = t3 / 6.0f;
        iz = std::clamp(idx, 1, kEarNz - 3);
      }
      const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
      const float dx = sx * e_x * eval_grid_z(kHannahEarPatchDx, iy, iz, wy0, wy1, wy2, wy3, wz0, wz1, wz2, wz3) * hk;
      const float dy = e_yz * eval_grid_z(kHannahEarPatchDy, iy, iz, wy0, wy1, wy2, wy3, wz0, wz1, wz2, wz3) * hk;
      const float dz = e_yz * eval_grid_z(kHannahEarPatchDz, iy, iz, wy0, wy1, wy2, wy3, wz0, wz1, wz2, wz3) * hk;
      if (std::isfinite(dx) && std::isfinite(dy) && std::isfinite(dz)) {
        face_mesh.positions[i * 3u]      = p.x + dx;
        face_mesh.positions[i * 3u + 1u] = p.y + dy;
        face_mesh.positions[i * 3u + 2u] = p.z + dz;
        touched[i] = 1u;
      }
    }
    if (has_orig_n) {
      std::vector<uint8_t> nrm_dirty = touched;
      for (size_t t = 0u; t + 2u < face_mesh.indices.size(); t += 3u) {
        const uint32_t a = face_mesh.indices[t], b = face_mesh.indices[t + 1u], c = face_mesh.indices[t + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        if (touched[a] || touched[b] || touched[c]) {
          nrm_dirty[a] = 1u;
          nrm_dirty[b] = 1u;
          nrm_dirty[c] = 1u;
        }
      }
      std::vector<V3> n_acc(nv, {0.0f, 0.0f, 0.0f});
      for (size_t t = 0u; t + 2u < face_mesh.indices.size(); t += 3u) {
        const uint32_t a = face_mesh.indices[t], b = face_mesh.indices[t + 1u], c = face_mesh.indices[t + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        if (!nrm_dirty[a] && !nrm_dirty[b] && !nrm_dirty[c]) continue;
        const V3 pa{face_mesh.positions[a * 3u], face_mesh.positions[a * 3u + 1u], face_mesh.positions[a * 3u + 2u]};
        const V3 pb{face_mesh.positions[b * 3u], face_mesh.positions[b * 3u + 1u], face_mesh.positions[b * 3u + 2u]};
        const V3 pc{face_mesh.positions[c * 3u], face_mesh.positions[c * 3u + 1u], face_mesh.positions[c * 3u + 2u]};
        const V3 fn = cross3(pb - pa, pc - pa);
        n_acc[a] = n_acc[a] + fn;
        n_acc[b] = n_acc[b] + fn;
        n_acc[c] = n_acc[c] + fn;
      }
      for (size_t i = 0u; i < nv; ++i) {
        if (!nrm_dirty[i]) continue;
        if (len3(n_acc[i]) > 1e-10f) {
          const V3 nn = norm3(n_acc[i]);
          face_mesh.normals[i * 3u]      = nn.x;
          face_mesh.normals[i * 3u + 1u] = nn.y;
          face_mesh.normals[i * 3u + 2u] = nn.z;
        }
      }
    }
  }

  // Measure post-sculpt physical bilateral ear morphometry!
  EarBox aL{}, aR{};
  measure_ears(face_mesh, atlas, aL, aR, h_scale);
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
    measure_ears(*face, *atlas, bL, bR, h_scale);
  } else {
    // Fallback normative landmarks when operating on bare skull (`CraniumMandible`) without `Skin_HeadFace`
    bL.mn = { 0.072f * h_scale, 0.640f * h_scale, -0.032f * h_scale};
    bL.mx = { 0.090f * h_scale, 0.712f * h_scale, -0.008f * h_scale};
    bL.count = 100u;
    bR.mn = {-0.090f * h_scale, 0.640f * h_scale, -0.032f * h_scale};
    bR.mx = {-0.072f * h_scale, 0.712f * h_scale, -0.008f * h_scale};
    bR.count = 100u;
  }

  // 1. Optional `Auricle_ElasticCartilage` -- Complete Bilateral `Cartilago auriculae` (Helix, Antihelix Crura, Concha & Tragal Plate)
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
      const float ry    = 0.285f * (b.mx.y - b.mn.y);
      const float rz    = 0.315f * (b.mx.z - b.mn.z);
      const float dt_k  = clamp01(si == 0 ? params.darwin_tubercle_l_01 : params.darwin_tubercle_r_01);

      // 1A. Outer C-shaped Helical Cartilage Rim (`Helix` + `Crus helicis` + Darwin's tubercle, tucked strictly INSIDE ear skin!)
      std::vector<V3> hel_sp;
      std::vector<float> hel_rx, hel_ry;
      constexpr int kH = 22;
      for (int k = 0; k <= kH; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kH);
        const float ang = -0.35f * kPi + t * 1.48f * kPi;  // anterior crus -> superior arch -> posterior tail of helix
        const float dt_bump = dt_k * std::exp(-std::pow((t - 0.62f) / 0.08f, 2.0f));
        const float px = x_mid + sx * (-0.0020f + 0.00085f * std::sin(t * kPi) + 0.0010f * dt_bump) * h_scale;
        const float py = y_c + std::sin(ang) * ry * (1.0f + 0.14f * std::max(0.0f, params.upper_helix_shape) * std::max(0.0f, std::sin(ang)));
        const float pz = z_c + std::cos(ang) * rz - 0.0016f * dt_bump * h_scale;
        hel_sp.push_back({px, py, pz});
        const float thick = (0.00095f + 0.00038f * params.helix_roll_01 + 0.00065f * dt_bump) * h_scale;
        hel_rx.push_back(thick);
        hel_ry.push_back(thick * 1.18f);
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

  // 2. `Auricle_TragiAndCanal` -- Senior/Androgenic Tragus & Helix Terminal Hairs (`Tragi`)!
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
