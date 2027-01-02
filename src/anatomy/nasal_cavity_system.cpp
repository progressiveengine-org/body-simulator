// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/nasal_cavity_system.h"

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

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept { const float l = len3(a); return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 0.0f, 1.0f}; }
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::string lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) out.push_back((c == '-' || c == ' ') ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return out;
}
inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u;
  return x;
}
inline float rand01(uint32_t seed) noexcept { return static_cast<float>(hash_u32(seed) & 0x00FFFFFFu) / static_cast<float>(0x01000000u); }
inline float rand_signed(uint32_t seed) noexcept { return rand01(seed) * 2.0f - 1.0f; }

inline uint32_t push_nasal_v(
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
  const auto fo = encode_oct_fiber_i8(fiber_dir.x, fiber_dir.y, fiber_dir.z);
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
      push_nasal_v(dst, spine[i] + off, nrm, mat_u8, ao_base, tangs[i], t, static_cast<float>(s) / static_cast<float>(sides));
    }
  }
  for (size_t i = 0; i + 1u < ring_cnt; ++i) {
    const uint32_t ra = v0 + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t rb = v0 + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, ra + static_cast<uint32_t>(s), ra + sn, rb + sn);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + sn, rb + static_cast<uint32_t>(s));
    }
  }
  if (tip_point) {
    const uint32_t tip = push_nasal_v(dst, spine[n - 1u], tangs[n - 1u], mat_u8, ao_base, tangs[n - 1u], 1.0f, 0.5f);
    const uint32_t rl = v0 + static_cast<uint32_t>((ring_cnt - 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, rl + static_cast<uint32_t>(s), rl + sn, tip);
    }
  } else {
    const uint32_t c0 = push_nasal_v(dst, spine[0], tangs[0] * -1.0f, mat_u8, ao_base, tangs[0], 0.0f, 0.5f);
    const uint32_t c1 = push_nasal_v(dst, spine[n - 1u], tangs[n - 1u], mat_u8, ao_base, tangs[n - 1u], 1.0f, 0.5f);
    const uint32_t rl = v0 + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, c0, v0 + sn, v0 + static_cast<uint32_t>(s));
      push_tri(dst, c1, rl + static_cast<uint32_t>(s), rl + sn);
    }
  }
}

/// Emits a watertight organic sculpted ellipsoid/chamber (for paranasal sinuses, air cells, olfactory bulb & accessory cartilages).
inline void emit_organic_chamber(
    ProceduralBoneMesh& dst,
    const V3& ctr,
    const V3& rad,
    int nu,
    int nv,
    uint8_t mat_u8,
    uint8_t ao_u8,
    float scallop_amp,
    uint32_t seed,
    bool pyramid_taper = false) {
  if (nu < 6 || nv < 4) return;
  const uint32_t v0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  const float ph1 = rand01(seed + 1u) * 2.0f * kPi;
  const float ph2 = rand01(seed + 2u) * 2.0f * kPi;
  for (int iv = 0; iv <= nv; ++iv) {
    const float fv = static_cast<float>(iv) / static_cast<float>(nv);
    const float th = fv * kPi;
    const float sth = std::sin(th);
    const float cth = std::cos(th);
    for (int iu = 0; iu < nu; ++iu) {
      const float fu = static_cast<float>(iu) / static_cast<float>(nu);
      const float ph = fu * 2.0f * kPi;
      float dx = sth * std::cos(ph);
      float dy = cth;
      float dz = sth * std::sin(ph);
      // Maxillary antrum pyramidal taper (wider superomedially, tapering inferiorly toward alveolar recess)
      const float pyr = pyramid_taper ? (0.72f + 0.38f * smoothstep01(-0.8f, 0.7f, dy)) : 1.0f;
      const float sc = 1.0f + scallop_amp * (0.6f * std::sin(ph * 3.0f + ph1) * sth + 0.4f * std::cos(th * 2.5f + ph2));
      const V3 p = ctr + V3{dx * rad.x * pyr * sc, dy * rad.y * sc, dz * rad.z * pyr * sc};
      const V3 nrm = norm3({dx / std::max(1e-4f, rad.x), dy / std::max(1e-4f, rad.y), dz / std::max(1e-4f, rad.z)});
      push_nasal_v(dst, p, nrm, mat_u8, ao_u8, {0.0f, 1.0f, 0.0f}, fu, fv);
    }
  }
  for (int iv = 0; iv < nv; ++iv) {
    const uint32_t ra = v0 + static_cast<uint32_t>(iv * nu);
    const uint32_t rb = v0 + static_cast<uint32_t>((iv + 1) * nu);
    for (int iu = 0; iu < nu; ++iu) {
      const uint32_t inx = static_cast<uint32_t>((iu + 1) % nu);
      push_tri(dst, ra + static_cast<uint32_t>(iu), ra + inx, rb + inx);
      push_tri(dst, ra + static_cast<uint32_t>(iu), rb + inx, rb + static_cast<uint32_t>(iu));
    }
  }
}

/// Emits a watertight thick curved sheet/plate from a `(ny+1) x (nz+1)` surface grid with smooth rim bevel.
inline void emit_thick_sheet(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& grid_pts,
    const std::vector<V3>& grid_nrm,
    int nu,
    int nv,
    float half_thick_m,
    uint8_t mat_u8,
    uint8_t ao_u8) {
  const int cols = nu + 1;
  const int rows = nv + 1;
  if (static_cast<int>(grid_pts.size()) != cols * rows || static_cast<int>(grid_nrm.size()) != cols * rows) return;

  const uint32_t vf0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(nv);
    for (int c = 0; c < cols; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(nu);
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = norm3(grid_nrm[k]);
      push_nasal_v(dst, grid_pts[k] + n * half_thick_m, n, mat_u8, ao_u8, {0.0f, 1.0f, 0.0f}, fu, fv);
    }
  }
  const uint32_t vb0 = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(nv);
    for (int c = 0; c < cols; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(nu);
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = norm3(grid_nrm[k]);
      push_nasal_v(dst, grid_pts[k] - n * half_thick_m, n * -1.0f, mat_u8,
                   static_cast<uint8_t>(std::max(140, static_cast<int>(ao_u8) - 18)), {0.0f, 1.0f, 0.0f}, fu, fv);
    }
  }
  // Front & back faces
  for (int r = 0; r < nv; ++r) {
    for (int c = 0; c < nu; ++c) {
      const uint32_t k00 = static_cast<uint32_t>(r * cols + c);
      const uint32_t k10 = k00 + 1u;
      const uint32_t k01 = k00 + static_cast<uint32_t>(cols);
      const uint32_t k11 = k01 + 1u;
      push_tri(dst, vf0 + k00, vf0 + k10, vf0 + k11);
      push_tri(dst, vf0 + k00, vf0 + k11, vf0 + k01);
      push_tri(dst, vb0 + k00, vb0 + k11, vb0 + k10);
      push_tri(dst, vb0 + k00, vb0 + k01, vb0 + k11);
    }
  }
  // Watertight stitched perimeter edge walls
  auto stitch_edge = [&](uint32_t k0, uint32_t k1) {
    push_tri(dst, vf0 + k0, vb0 + k0, vb0 + k1);
    push_tri(dst, vf0 + k0, vb0 + k1, vf0 + k1);
  };
  for (int c = 0; c < nu; ++c) {
    stitch_edge(static_cast<uint32_t>(c + 1), static_cast<uint32_t>(c));
    const uint32_t b = static_cast<uint32_t>(nv * cols + c);
    stitch_edge(b, b + 1u);
  }
  for (int r = 0; r < nv; ++r) {
    const uint32_t l = static_cast<uint32_t>(r * cols);
    stitch_edge(l, l + static_cast<uint32_t>(cols));
    const uint32_t ri = static_cast<uint32_t>(r * cols + nu);
    stitch_edge(ri + static_cast<uint32_t>(cols), ri);
  }
}

inline void count_non_finite(const ProceduralBoneMesh& m, size_t& out_cnt) noexcept {
  for (float v : m.positions) if (!std::isfinite(v)) ++out_cnt;
  for (float v : m.normals) if (!std::isfinite(v)) ++out_cnt;
}

}  // namespace

bool parse_nasal_biodiversity_preset(std::string_view slug, NasalBiodiversityPreset& out_preset) noexcept {
  const std::string s = lower_slug(slug);
  if (s == "auto" || s == "character") { out_preset = NasalBiodiversityPreset::AutoFromCharacter; return true; }
  if (s == "canonical" || s == "balanced" || s == "normal") { out_preset = NasalBiodiversityPreset::CanonicalBalanced; return true; }
  if (s == "aquiline_hump" || s == "aquiline" || s == "hump" || s == "roman") { out_preset = NasalBiodiversityPreset::AquilineDorsalHump; return true; }
  if (s == "concave_upturned" || s == "concave" || s == "upturned" || s == "celestial") { out_preset = NasalBiodiversityPreset::ConcaveUpturned; return true; }
  if (s == "platyrrhine_broad" || s == "platyrrhine" || s == "broad") { out_preset = NasalBiodiversityPreset::PlatyrrhineBroad; return true; }
  if (s == "bifid_bulbous" || s == "bifid" || s == "bulbous") { out_preset = NasalBiodiversityPreset::BifidBulbousTip; return true; }
  if (s == "deviated_rhinitis" || s == "deviated" || s == "rhinitis" || s == "sinusitis") { out_preset = NasalBiodiversityPreset::DeviatedSeptumRhinitis; return true; }
  if (s == "geriatric_ptosis" || s == "geriatric" || s == "ptosis" || s == "senior") { out_preset = NasalBiodiversityPreset::GeriatricSeniorPtosis; return true; }
  return false;
}

NasalBiodiversityParams evaluate_nasal_biodiversity(
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    NasalBiodiversityPreset preset,
    const physiology::SystemicDiseaseStack* disease_stack,
    float crying_tear_intensity_01) noexcept {
  NasalBiodiversityParams p{};
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age_sen = smoothstep01(52.0f, 90.0f, age_f);

  // 1. Mechanistic GWAS coupling (Adhikari 2016: PAX3 nasion height, EDAR nasal base/tip, SLC24A5/ancestry, IRF4 gray)
  const float pax3 = static_cast<float>(std::clamp<uint8_t>(genotype.snps.rs4864809_pax3_a, 0u, 2u)) * 0.5f;  // 0..1
  const float edar = static_cast<float>(std::clamp<uint8_t>(genotype.snps.rs3827760_edar_g, 0u, 2u)) * 0.5f;  // 0..1
  const float irf4 = static_cast<float>(std::clamp<uint8_t>(genotype.snps.rs12203592_irf4_t, 0u, 2u)) * 0.5f;

  p.bridge_height = clampf((pax3 - 0.5f) * 0.55f - edar * 0.30f + (is_male ? 0.14f : -0.08f), -1.0f, 1.0f);
  p.radix_depth = clampf(0.15f * (is_male ? 1.0f : -0.5f) + edar * 0.25f, -1.0f, 1.0f);
  p.alar_width = clampf(edar * 0.28f + (is_male ? 0.16f : -0.14f), -1.0f, 1.0f);
  p.nasal_length = is_male ? 0.12f : -0.10f;
  p.tip_projection = is_male ? 0.08f : -0.05f;
  p.tip_rotation_deg = is_male ? -2.0f : 3.5f;

  // Ancestry-grounded baseline anthropometric nasal index prior (Farkas 1986; strictly continuous!)
  if (genotype.ancestry == AncestryCluster::SubSaharanAfrican) {
    p.alar_width = clampf(p.alar_width + 0.72f, -1.0f, 1.0f);
    p.alar_flare = 0.62f;
    p.bridge_height = clampf(p.bridge_height - 0.45f, -1.0f, 1.0f);
    p.bridge_width = 0.48f;
    p.tip_width_bulbous = 0.42f;
    p.tip_projection = -0.25f;
    p.columella_show = -0.18f;
  } else if (genotype.ancestry == AncestryCluster::EastAsian || genotype.ancestry == AncestryCluster::SoutheastAsian) {
    p.bridge_height = clampf(p.bridge_height - 0.34f, -1.0f, 1.0f);
    p.radix_depth = 0.32f;
    p.alar_width = clampf(p.alar_width + 0.22f, -1.0f, 1.0f);
    p.tip_width_bulbous = 0.20f;
  } else if (genotype.ancestry == AncestryCluster::NorthAfricanMiddleEastern ||
             genotype.ancestry == AncestryCluster::SouthernMediterranean) {
    p.bridge_height = clampf(p.bridge_height + 0.32f, -1.0f, 1.0f);
    p.dorsal_profile = 0.34f;
    p.tip_projection = 0.24f;
  }

  // Deterministic subtle individual septal & nostril micro-asymmetry + nasal cycle phase
  uint32_t h = 2166136261u;
  for (char c : genotype.preset_id) {
    h ^= static_cast<uint8_t>(c);
    h *= 16777619u;
  }
  p.septal_deviation_mm = rand_signed(h ^ 0x5E97u) * 1.15f;  // Natural 0..1.15 mm subtle deviation
  p.nostril_asymmetry_01 = rand_signed(h ^ 0xA1A5u) * 0.22f;
  p.nasal_cycle_phase_01 = rand01(h ^ 0xC1C1u);

  // 2. Curated distinctive nasal biodiversity across all 12 Baunatal characters & Fitzpatrick benchmarks!
  if (preset == NasalBiodiversityPreset::AutoFromCharacter) {
    CharacterGenotypePreset cp{};
    if (parse_character_genotype_preset(genotype.preset_id, cp)) {
      switch (cp) {
        case CharacterGenotypePreset::HannahMoeller:
          p.nasal_length = -0.16f;
          p.bridge_height = 0.14f;
          p.radix_depth = 0.08f;
          p.dorsal_profile = -0.18f;      // Graceful subtly concave straight-delicate bridge
          p.bridge_width = -0.26f;
          p.tip_projection = 0.12f;
          p.tip_rotation_deg = 5.5f;
          p.tip_width_bulbous = -0.28f;
          p.alar_width = -0.26f;
          p.alar_flare = -0.14f;
          p.columella_show = 0.10f;
          p.vibrissae_density_01 = 0.10f;
          break;
        case CharacterGenotypePreset::KemalKeller:
          p.nasal_length = 0.22f;
          p.bridge_height = 0.48f;
          p.radix_depth = -0.18f;
          p.dorsal_profile = 0.56f;       // Strong Anatolian/Mediterranean dorsal bridge & subtle hump
          p.bridge_width = 0.16f;
          p.tip_projection = 0.34f;
          p.tip_rotation_deg = -4.5f;
          p.tip_width_bulbous = 0.12f;
          p.alar_width = 0.18f;
          p.alar_flare = 0.22f;
          p.columella_show = 0.22f;
          p.septal_deviation_mm = 1.4f;
          p.vibrissae_density_01 = 0.38f;
          break;
        case CharacterGenotypePreset::HeinrichEngelhardt:
          p.nasal_length = 0.38f;
          p.bridge_height = 0.36f;
          p.radix_depth = 0.18f;
          p.dorsal_profile = 0.42f;       // Distinguished hawkish mature Germanic bridge
          p.bridge_width = -0.10f;
          p.tip_projection = 0.30f;
          p.tip_rotation_deg = -7.5f;     // Age 64 scroll-ligament tip descent
          p.columella_show = 0.35f;
          p.vibrissae_density_01 = 0.78f; // Prominent coarse silver senior male vibrissae!
          break;
        case CharacterGenotypePreset::AnnaHartmann:
          p.nasal_length = 0.10f;
          p.bridge_height = 0.08f;
          p.dorsal_profile = 0.06f;
          p.tip_width_bulbous = 0.18f;
          p.tip_rotation_deg = -3.2f;
          p.alar_width = 0.06f;
          p.vibrissae_density_01 = 0.18f;
          break;
        case CharacterGenotypePreset::TimurEckhardt:
          p.nasal_length = -0.08f;
          p.bridge_height = -0.24f;
          p.radix_depth = 0.26f;
          p.dorsal_profile = -0.06f;
          p.tip_width_bulbous = 0.20f;
          p.alar_width = 0.24f;
          p.alar_flare = 0.20f;
          p.tip_rotation_deg = 2.0f;
          break;
        case CharacterGenotypePreset::MaximWalter:
          p.nasal_length = 0.16f;
          p.bridge_height = 0.34f;
          p.dorsal_profile = 0.38f;       // Rugged outdoor ridge w/ slight healed lateral bump
          p.bridge_width = 0.18f;
          p.tip_bifidity_01 = 0.28f;
          p.septal_deviation_mm = -1.8f;  // Subtle historic outdoor nasal trauma asymmetry
          p.vibrissae_density_01 = 0.34f;
          break;
        case CharacterGenotypePreset::ArtjomReichert:
          p.bridge_width = 0.28f;
          p.tip_width_bulbous = 0.32f;
          p.alar_width = 0.24f;
          p.dorsal_profile = 0.14f;
          break;
        case CharacterGenotypePreset::LukasWeber:
          p.bridge_height = 0.24f;
          p.dorsal_profile = 0.04f;
          p.bridge_width = -0.14f;
          p.tip_projection = 0.16f;
          break;
        case CharacterGenotypePreset::NicoBecker:
          p.nasal_length = -0.06f;
          p.dorsal_profile = -0.12f;
          p.tip_rotation_deg = 4.0f;
          p.tip_bifidity_01 = 0.22f;
          break;
        case CharacterGenotypePreset::MarekSchaefer:
          p.tip_width_bulbous = 0.22f;
          p.alar_width = 0.14f;
          p.tip_rotation_deg = 1.5f;
          break;
        case CharacterGenotypePreset::JonasSchilling:
          p.bridge_height = 0.20f;
          p.bridge_width = -0.22f;
          p.alar_width = -0.20f;
          p.tip_width_bulbous = -0.18f;
          break;
        case CharacterGenotypePreset::LeonDietrich:
          p.nasal_length = 0.18f;
          p.bridge_height = 0.30f;
          p.bridge_width = -0.26f;
          p.dorsal_profile = 0.22f;
          p.tip_projection = 0.24f;
          p.alar_width = -0.22f;
          break;
        case CharacterGenotypePreset::KatjaLindemann:
          p.bridge_height = 0.12f;
          p.bridge_width = -0.18f;
          p.alar_width = -0.16f;
          p.tip_rotation_deg = 3.5f;
          break;
        case CharacterGenotypePreset::HannesVogt:
          p.bridge_width = 0.30f;
          p.tip_width_bulbous = 0.34f;
          p.alar_width = 0.28f;
          p.dorsal_profile = 0.16f;
          break;
        case CharacterGenotypePreset::MalikOeztuerk:
          p.nasal_length = 0.24f;
          p.bridge_height = 0.40f;
          p.dorsal_profile = 0.34f;  // Subtle Anatolian aquiline dorsal profile
          p.tip_projection = 0.26f;
          p.bridge_width = -0.12f;
          break;
        case CharacterGenotypePreset::OlafKramer:
          p.bridge_width = 0.48f;
          p.tip_width_bulbous = 0.38f;
          p.alar_width = 0.34f;
          p.dorsal_profile = 0.26f;
          p.septal_deviation_mm = 2.6f;  // Classic historic boxer broken-nose dorsal deviation!
          break;
        case CharacterGenotypePreset::SabineSova2:
          p.nasal_length = -0.10f;
          p.bridge_width = -0.26f;
          p.alar_width = -0.24f;
          p.tip_width_bulbous = -0.22f;
          p.tip_rotation_deg = 6.0f;
          break;
        case CharacterGenotypePreset::JensSova1:
          p.bridge_height = 0.22f;
          p.bridge_width = -0.18f;
          p.alar_width = -0.14f;
          break;
        case CharacterGenotypePreset::IngaRichter:
          p.bridge_height = 0.24f;
          p.bridge_width = -0.24f;
          p.alar_width = -0.20f;
          break;
        case CharacterGenotypePreset::ViktorKowalski:
          p.bridge_height = 0.14f;
          p.bridge_width = 0.34f;
          p.alar_width = 0.38f;
          p.tip_width_bulbous = 0.36f;
          break;
        case CharacterGenotypePreset::MartaVogel:
          p.bridge_height = 0.08f;
          p.tip_rotation_deg = 6.0f;
          p.alar_width = -0.06f;
          break;
        case CharacterGenotypePreset::DamirKovac:
          p.bridge_height = 0.44f;
          p.dorsal_profile = 0.34f;
          p.tip_projection = 0.22f;
          break;
        case CharacterGenotypePreset::MeiLinChen:
          p.bridge_height = -0.38f;
          p.bridge_width = 0.16f;
          p.alar_width = 0.18f;
          p.tip_projection = -0.18f;
          break;
        case CharacterGenotypePreset::KarlHeinzBrenner:
          p.bridge_height = 0.26f;
          p.dorsal_profile = 0.18f;
          p.tip_rotation_deg = -6.0f;
          break;
        case CharacterGenotypePreset::KlaraBergmann:
          p.bridge_height = 0.10f;
          p.bridge_width = -0.26f;
          p.alar_width = -0.24f;
          p.tip_rotation_deg = 7.0f;
          break;
        case CharacterGenotypePreset::FriedrichVonLichtenberg:
          p.bridge_height = 0.54f;
          p.dorsal_profile = 0.42f;
          p.bridge_width = -0.28f;
          p.alar_width = -0.22f;
          p.tip_projection = 0.30f;
          break;
        case CharacterGenotypePreset::LinaBerger:
          p.bridge_height = 0.08f;
          p.bridge_width = -0.18f;
          p.alar_width = -0.16f;
          p.tip_rotation_deg = 5.0f;
          break;
        case CharacterGenotypePreset::KiraNeumann:
          p.bridge_height = 0.04f;
          p.bridge_width = -0.22f;
          p.alar_width = -0.20f;
          p.tip_rotation_deg = 6.5f;
          break;
        case CharacterGenotypePreset::FitzpatrickTypeVI:
        case CharacterGenotypePreset::FitzpatrickTypeV:
          p.alar_width = 0.78f;
          p.alar_flare = 0.68f;
          p.bridge_height = -0.42f;
          p.bridge_width = 0.46f;
          p.tip_width_bulbous = 0.46f;
          p.tip_projection = -0.24f;
          p.columella_show = -0.16f;
          break;
        default:
          break;
      }
    }
  } else {
    switch (preset) {
      case NasalBiodiversityPreset::CanonicalBalanced:
        p = NasalBiodiversityParams{};
        p.nasal_cycle_phase_01 = 0.25f;
        break;
      case NasalBiodiversityPreset::AquilineDorsalHump:
        p.nasal_length = 0.34f;
        p.bridge_height = 0.62f;
        p.radix_depth = -0.24f;
        p.dorsal_profile = 0.92f;         // Classic prominent rhinion dorsal hump!
        p.bridge_width = -0.18f;
        p.tip_projection = 0.44f;
        p.tip_rotation_deg = -7.5f;
        p.tip_width_bulbous = -0.22f;
        p.alar_width = -0.22f;
        p.columella_show = 0.28f;
        break;
      case NasalBiodiversityPreset::ConcaveUpturned:
        p.nasal_length = -0.24f;
        p.bridge_height = -0.12f;
        p.radix_depth = 0.28f;
        p.dorsal_profile = -0.82f;        // Smooth concave ski-slope dorsum
        p.bridge_width = -0.28f;
        p.tip_projection = 0.24f;
        p.tip_rotation_deg = 11.5f;
        p.tip_width_bulbous = -0.32f;
        p.alar_width = -0.24f;
        p.columella_show = 0.16f;
        break;
      case NasalBiodiversityPreset::PlatyrrhineBroad:
        p.nasal_length = -0.18f;
        p.bridge_height = -0.52f;
        p.radix_depth = 0.34f;
        p.dorsal_profile = -0.15f;
        p.bridge_width = 0.62f;
        p.tip_projection = -0.34f;
        p.tip_rotation_deg = 1.5f;
        p.tip_width_bulbous = 0.62f;
        p.alar_width = 0.88f;             // Broad flared platyrrhine alae & wide nostrils!
        p.alar_flare = 0.76f;
        p.columella_show = -0.24f;
        break;
      case NasalBiodiversityPreset::BifidBulbousTip:
        p.tip_width_bulbous = 0.82f;
        p.tip_bifidity_01 = 0.92f;        // Crisp interdomal cleft between divergent alar domes!
        p.tip_projection = 0.22f;
        p.alar_width = 0.28f;
        p.alar_flare = 0.30f;
        break;
      case NasalBiodiversityPreset::DeviatedSeptumRhinitis:
        p.septal_deviation_mm = 3.85f;    // Clinical C-shaped septal deviation!
        p.dorsal_profile = 0.32f;
        p.nostril_asymmetry_01 = 0.58f;
        p.nasal_cycle_phase_01 = 0.08f;   // Markedly asymmetric engorgement
        p.rhinitis_congestion_01 = 0.88f; // Boggy allergic/hypertrophic turbinates!
        p.sinus_fluid_level_01 = 0.68f;   // Maxillary sinusitis air-fluid level!
        p.epistaxis_hyperemia_01 = 0.92f; // Engorged Kiesselbach's plexus!
        p.rhinorrhea_01 = 0.72f;
        break;
      case NasalBiodiversityPreset::GeriatricSeniorPtosis:
        p.nasal_length = 0.44f;
        p.bridge_height = 0.28f;
        p.dorsal_profile = 0.48f;         // Dorsal pseudo-hump from tip descent
        p.tip_rotation_deg = -13.5f;      // Pronounced scroll-ligament tip ptosis
        p.tip_width_bulbous = 0.34f;
        p.columella_show = 0.46f;
        p.vibrissae_density_01 = is_male ? 0.92f : 0.36f;
        p.vibrissae_gray_01 = 0.90f;
        break;
      default:
        break;
    }
  }

  // 3. Universal adult geriatric aging coupling (Edelstein 1996 / Rohrich 2004: 52-95y tip ptosis + vibrissae!)
  if (age_sen > 0.02f) {
    p.tip_rotation_deg = clampf(p.tip_rotation_deg - 9.5f * age_sen, -18.0f, 18.0f);
    p.nasal_length = clampf(p.nasal_length + 0.26f * age_sen, -1.0f, 1.0f);
    p.dorsal_profile = clampf(p.dorsal_profile + 0.18f * age_sen, -1.0f, 1.0f);
    p.columella_show = clampf(p.columella_show + 0.22f * age_sen, -1.0f, 1.0f);
    p.vibrissae_density_01 = clamp01(std::max(p.vibrissae_density_01, (is_male ? 0.86f : 0.26f) * age_sen));
  }
  const float gray_age = smoothstep01(40.0f - 5.0f * irf4, 72.0f - 6.0f * irf4, age_f);
  p.vibrissae_gray_01 = clamp01(std::max(p.vibrissae_gray_01, gray_age));

  // 4. Systemic Disease & Nasolacrimal Crying Coupling
  if (disease_stack != nullptr) {
    for (size_t i = 0; i < disease_stack->count && i < physiology::kMaxSystemicDiseases; ++i) {
      const auto kind = disease_stack->items[i].kind;
      const float sev = clamp01(disease_stack->items[i].severity_01);
      if (kind == physiology::SystemicDiseaseKind::Asthma) {
        // Unified airway hypothesis: allergic asthma tightly couples to boggy allergic rhinitis & sinus mucosal edema
        p.rhinitis_congestion_01 = clamp01(std::max(p.rhinitis_congestion_01, 0.78f * sev));
        p.sinus_fluid_level_01 = clamp01(std::max(p.sinus_fluid_level_01, 0.52f * sev));
        p.rhinorrhea_01 = clamp01(std::max(p.rhinorrhea_01, 0.65f * sev));
      } else if (kind == physiology::SystemicDiseaseKind::Copd) {
        p.rhinitis_congestion_01 = clamp01(std::max(p.rhinitis_congestion_01, 0.45f * sev));
        p.epistaxis_hyperemia_01 = clamp01(std::max(p.epistaxis_hyperemia_01, 0.48f * sev));
      } else if (kind == physiology::SystemicDiseaseKind::ArterialHypertension) {
        p.epistaxis_hyperemia_01 = clamp01(std::max(p.epistaxis_hyperemia_01, 0.84f * sev));
      } else if (kind == physiology::SystemicDiseaseKind::ObstructiveSleepApnea) {
        p.rhinitis_congestion_01 = clamp01(std::max(p.rhinitis_congestion_01, 0.58f * sev));
      }
    }
  }
  if (crying_tear_intensity_01 > 0.05f) {
    // Stage 4.10 Nasolacrimal drainage into inferior nasal meatus triggers reflex watery rhinorrhea!
    p.rhinorrhea_01 = clamp01(std::max(p.rhinorrhea_01, 0.85f * clamp01(crying_tear_intensity_01)));
    p.rhinitis_congestion_01 = clamp01(std::max(p.rhinitis_congestion_01, 0.42f * clamp01(crying_tear_intensity_01)));
  }

  return p;
}

NasalPhysiologyState evaluate_nasal_physiology(
    const BodyGenome& genome,
    const NasalBiodiversityParams& params) noexcept {
  NasalPhysiologyState st{};
  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const float vol_sc = h_scale * h_scale * h_scale * (genome.sex == BiologicalSex::Male ? 1.12f : 0.94f);

  // Eccles (1996/2021) alternating ultradian autonomic nasal cycle: reciprocal cosine wave between L and R!
  const float cyc = std::cos(clamp01(params.nasal_cycle_phase_01) * 2.0f * kPi);
  const float rh = clamp01(params.rhinitis_congestion_01);
  // Septal deviation narrows the deviated side slightly while inducing compensatory contralateral turbinate hypertrophy
  const float dev_n = clampf(params.septal_deviation_mm / 4.5f, -1.0f, 1.0f);
  st.turbinate_swelling_l_01 = clamp01(0.26f + 0.24f * cyc + 0.56f * rh - 0.14f * dev_n);
  st.turbinate_swelling_r_01 = clamp01(0.26f - 0.24f * cyc + 0.56f * rh + 0.14f * dev_n);

  // Poiseuille-like rhinomanometry resistance (normative unilateral ~0.18..0.38 Pa/(L/s), >0.85 congested!)
  const float r_l_gap = std::max(0.28f, 1.0f - 0.62f * st.turbinate_swelling_l_01 - 0.22f * std::max(0.0f, dev_n));
  const float r_r_gap = std::max(0.28f, 1.0f - 0.62f * st.turbinate_swelling_r_01 - 0.22f * std::max(0.0f, -dev_n));
  st.airway_resistance_l_pa_s_l = 0.20f / (r_l_gap * r_l_gap);
  st.airway_resistance_r_pa_s_l = 0.20f / (r_r_gap * r_r_gap);

  st.maxillary_sinus_vol_ml = 13.8f * vol_sc;
  st.frontal_sinus_vol_ml = 4.4f * vol_sc;
  st.sphenoid_sinus_vol_ml = 3.9f * vol_sc;
  const float age_olf = 1.0f - 0.26f * smoothstep01(55.0f, 92.0f, static_cast<float>(genome.age_years));
  st.olfactory_area_cm2 = 2.55f * (h_scale * h_scale) * age_olf;
  return st;
}

NasalMorphometryReport sculpt_nasal_biodiversity_on_face(
    ProceduralBoneMesh& face_mesh,
    const FaceAtlas& atlas,
    const BodyGenome& genome,
    const NasalBiodiversityParams& params,
    FaceAtlasLandmarks& live_landmarks) {
  NasalMorphometryReport rep{};
  rep.physio = evaluate_nasal_physiology(genome, params);
  rep.tip_rotation_deg = clampf(params.tip_rotation_deg, -18.0f, 18.0f);

  const size_t nv = std::min(face_mesh.positions.size() / 3u, static_cast<size_t>(atlas.num_verts_));
  if (nv < 100u) return rep;

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float ref_h = is_male ? atlas.ref_male_height_m : atlas.ref_female_height_m;
  const float h_scale = clampf(static_cast<float>(genome.height_m) / std::max(0.5f, ref_h), 0.78f, 1.30f);

  const V3 eye_l = to_v3(live_landmarks.eye_l);
  const V3 eye_r = to_v3(live_landmarks.eye_r);
  const V3 ntip0 = to_v3(live_landmarks.nose_tip);
  const V3 mctr = to_v3(live_landmarks.mouth_ctr);
  const float eye_y = 0.5f * (eye_l.y + eye_r.y);
  const float eye_z = 0.5f * (eye_l.z + eye_r.z);

  // Anatomical sub-landmarks relative to `ntip0` (calibrated 1:1 on BFAC0001 measured geometry!):
  //   Nasion/Radix: y ≈ eye_y + 1.5 mm, Rhinion (osteocartilaginous junction): y ≈ ntip0.y + 16.9 mm,
  //   Subnasale/Columella base: y ≈ ntip0.y - 10.7 mm, Alar lateral wings: |x| ≈ 16.0 mm, y ≈ ntip0.y - 5.5 mm.
  const float y_nasion = eye_y + 0.0015f * h_scale;
  const float y_rhinion = ntip0.y + 0.52f * (y_nasion - ntip0.y);
  const float y_subnas = ntip0.y - 0.0108f * h_scale;
  const float nose_span_y = std::max(0.022f * h_scale, y_nasion - y_subnas);

  const float p_len = clampf(params.nasal_length, -1.0f, 1.0f);
  const float p_brh = clampf(params.bridge_height, -1.0f, 1.0f);
  const float p_rad = clampf(params.radix_depth, -1.0f, 1.0f);
  const float p_dmp = clampf(params.dorsal_profile, -1.0f, 1.0f);
  const float p_brw = clampf(params.bridge_width, -1.0f, 1.0f);
  const float p_prj = clampf(params.tip_projection, -1.0f, 1.0f);
  const float p_rot = clampf(params.tip_rotation_deg, -18.0f, 18.0f) * kDeg2Rad;
  const float p_blb = clampf(params.tip_width_bulbous, -1.0f, 1.0f);
  const float p_bif = clamp01(params.tip_bifidity_01);
  const float p_alw = clampf(params.alar_width, -1.0f, 1.0f);
  const float p_alf = clampf(params.alar_flare, -1.0f, 1.0f);
  const float p_col = clampf(params.columella_show, -1.0f, 1.0f);
  const float p_dev = clampf(params.septal_deviation_mm, -4.5f, 4.5f) * 0.001f;
  const float p_asy = clampf(params.nostril_asymmetry_01, -1.0f, 1.0f);

  std::vector<uint8_t> touched(nv, 0u);
  const V3 tip_pivot{0.0f, ntip0.y - 0.003f * h_scale, ntip0.z - 0.017f * h_scale};

  for (size_t i = 0; i < nv; ++i) {
    V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    const float ax = std::fabs(p.x);
    const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;

    // Fast spatial envelope strictly enclosing external nasal pyramid, radix, alar creases & philtrum root
    if (ax > 0.030f * h_scale || p.y < mctr.y + 0.008f * h_scale ||
        p.y > eye_y + 0.020f * h_scale || p.z < eye_z + 0.004f * h_scale) {
      continue;
    }

    // Smooth anatomical masks with ZERO seam discontinuities into medial canthus, cheeks, or upper lip!
    const float z_ant = smoothstep01(eye_z + 0.008f * h_scale, ntip0.z - 0.024f * h_scale, p.z);
    const float y_env = smoothstep01(mctr.y + 0.010f * h_scale, y_subnas + 0.002f * h_scale, p.y) *
                        (1.0f - smoothstep01(y_nasion + 0.004f * h_scale, y_nasion + 0.018f * h_scale, p.y));
    const float x_env = 1.0f - smoothstep01(0.015f * h_scale, 0.0285f * h_scale, ax);
    const float nose_m = z_ant * y_env * x_env;
    if (nose_m < 0.005f) continue;

    touched[i] = 1u;
    ++rep.nose_vertices_sculpted;

    // Normalized vertical coordinate `v_n`: 0 = subnasale, ~0.25 = tip, ~0.62 = rhinion, 1.0 = nasion
    const float v_n = clamp01((p.y - y_subnas) / nose_span_y);

    // 1. Radix / Nasion depth (glabella-to-bridge root saddle between eyes)
    const float w_radix = std::exp(-std::pow((p.y - y_nasion) / (0.0085f * h_scale), 2.0f)) *
                          std::exp(-std::pow(ax / (0.0125f * h_scale), 2.0f)) * z_ant;
    p.z -= 0.0038f * p_rad * w_radix * h_scale;

    // 2. Overall osseocartilaginous bridge height (`PAX3`) & bridge breadth (`RUNX2`)
    const float w_bridge = std::exp(-std::pow((p.y - y_rhinion) / (0.0175f * h_scale), 2.0f)) *
                           std::exp(-std::pow(ax / (0.0145f * h_scale), 2.0f)) * z_ant *
                           smoothstep01(ntip0.y - 0.004f * h_scale, ntip0.y + 0.006f * h_scale, p.y);
    p.z += 0.0048f * p_brh * w_bridge * h_scale;
    p.x += sx * 0.0036f * p_brw * w_bridge * smoothstep01(0.0025f * h_scale, 0.0115f * h_scale, ax) * h_scale;

    // 3. Dorsal profile: Convex Aquiline Hump (+1) vs Concave Ski-Slope (-1) peaked sharply at Rhinion!
    const float w_hump = std::exp(-std::pow((p.y - y_rhinion) / (0.0092f * h_scale), 2.0f)) *
                         std::exp(-std::pow(ax / (0.0095f * h_scale), 2.0f)) * z_ant;
    p.z += (p_dmp >= 0.0f ? 0.0046f : 0.0036f) * p_dmp * w_hump * h_scale;

    // 4. Tip projection, lobule bulbosity, bifid interdomal cleft & nasolabial rotation (`DCHS2` + geriatric ptosis!)
    const float w_tip = std::exp(-std::pow((p.y - ntip0.y) / (0.0115f * h_scale), 2.0f)) *
                        std::exp(-std::pow(ax / (0.0135f * h_scale), 2.0f)) *
                        smoothstep01(ntip0.z - 0.022f * h_scale, ntip0.z - 0.004f * h_scale, p.z);
    if (w_tip > 0.005f) {
      p.z += 0.0058f * p_prj * w_tip * h_scale;
      // Bulbous tip widens lateral dome & adds anterior fullness; refined tip narrows dome crisply
      const float dome_lat = smoothstep01(0.0018f * h_scale, 0.0090f * h_scale, ax);
      p.x += sx * 0.0034f * p_blb * w_tip * dome_lat * h_scale;
      p.z += 0.0018f * p_blb * w_tip * h_scale;
      // Interdomal vertical cleft (`tip_bifidity_01`) between left & right `Cartilago alaris major` domes!
      if (p_bif > 0.02f) {
        const float cleft = std::exp(-std::pow(ax / (0.0024f * h_scale), 2.0f));
        const float domes = std::exp(-std::pow((ax - 0.0050f * h_scale) / (0.0032f * h_scale), 2.0f));
        p.z += (0.0014f * domes - 0.0022f * cleft) * p_bif * w_tip * h_scale;
      }
      // Physical rotational arc of nasal tip around internal scroll hinge (`+p_rot` = upturned, `-p_rot` = ptosis!)
      const float rot_a = p_rot * w_tip;
      const float dy_r = p.y - tip_pivot.y;
      const float dz_r = p.z - tip_pivot.z;
      const float cr = std::cos(rot_a), sr = std::sin(rot_a);
      p.y = tip_pivot.y + dy_r * cr + dz_r * sr;
      p.z = tip_pivot.z - dy_r * sr + dz_r * cr;
    }

    // 5. Vertical nasal length (nasion fixed, lower lobule/alae/subnasale descend smoothly)
    const float w_len = (1.0f - smoothstep01(0.18f, 0.92f, v_n)) * nose_m;
    p.y -= 0.0056f * p_len * w_len * h_scale;

    // 6. Alar width (`GLI3/PAX1`: leptorrhine vs platyrrhine), lateral alar flare & nostril arch shape
    const float w_ala = std::exp(-std::pow((p.y - (ntip0.y - 0.0050f * h_scale)) / (0.0110f * h_scale), 2.0f)) *
                        smoothstep01(0.0032f * h_scale, 0.0115f * h_scale, ax) *
                        (1.0f - smoothstep01(0.0180f * h_scale, 0.0285f * h_scale, ax)) * z_ant;
    if (w_ala > 0.005f) {
      const float asym_s = 1.0f + sx * 0.14f * p_asy;
      p.x += sx * 0.0054f * p_alw * w_ala * asym_s * h_scale;
      // Alar flare curves the lateral alar rim outward & slightly superiorly, revealing wider oval nostrils
      const float flare_rim = smoothstep01(ntip0.z - 0.022f * h_scale, ntip0.z - 0.008f * h_scale, p.z);
      p.x += sx * 0.0028f * p_alf * w_ala * flare_rim * h_scale;
      p.y += (0.0018f * p_alf + sx * 0.0012f * p_asy) * w_ala * flare_rim * h_scale;
      p.z += 0.0015f * p_alf * w_ala * flare_rim * h_scale;
    }

    // 7. Columella show (inferior midline strut between nostrils descending below alar rim)
    const float w_col = std::exp(-std::pow(ax / (0.0046f * h_scale), 2.0f)) *
                        std::exp(-std::pow((p.y - (ntip0.y - 0.0072f * h_scale)) / (0.0052f * h_scale), 2.0f)) *
                        smoothstep01(ntip0.z - 0.020f * h_scale, ntip0.z - 0.004f * h_scale, p.z);
    p.y -= 0.0032f * p_col * w_col * h_scale;
    p.z += 0.0012f * p_col * w_col * h_scale;

    // 8. C-shaped external septal & cartilaginous dorsum deviation (peaks at mid-dorsum & supratip!)
    if (std::fabs(p_dev) > 1e-5f) {
      const float w_dev = std::sin(clamp01(v_n) * kPi) * std::exp(-std::pow(ax / (0.014f * h_scale), 2.0f)) * z_ant;
      p.x += p_dev * 0.72f * w_dev;
    }

    if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
      face_mesh.positions[i * 3u] = p.x;
      face_mesh.positions[i * 3u + 1u] = p.y;
      face_mesh.positions[i * 3u + 2u] = p.z;
    }
  }

  // Recompute smooth normals on sculpted nasal triangles & refine nostril/alar-crease/interdomal AO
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

  // Pass 1: write smooth unit normals on sculpted nasal triangles & locate live landmarks
  float tip_max_z = -1e9f, nasion_z = -1e9f, rhinion_z = -1e9f, subnas_z = -1e9f;
  float alar_min_x = 1e9f, alar_max_x = -1e9f;
  V3 tip_live = ntip0;
  for (size_t i = 0; i < nv; ++i) {
    if (!touched[i]) continue;
    const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
    if (len3(n_acc[i]) > 1e-10f) {
      const V3 nn = norm3(n_acc[i]);
      face_mesh.normals[i * 3u] = nn.x;
      face_mesh.normals[i * 3u + 1u] = nn.y;
      face_mesh.normals[i * 3u + 2u] = nn.z;
    }
    const float ax = std::fabs(p.x);
    if (ax < 0.0045f * h_scale && p.y > y_subnas - 0.006f * h_scale && p.y < y_rhinion && p.z > tip_max_z) {
      tip_max_z = p.z; tip_live = p;
    }
    if (ax < 0.0040f * h_scale && std::fabs(p.y - y_nasion) < 0.0045f * h_scale && p.z > eye_z + 0.012f * h_scale) nasion_z = std::max(nasion_z, p.z);
    if (ax < 0.0040f * h_scale && std::fabs(p.y - y_rhinion) < 0.0045f * h_scale && p.z > eye_z + 0.014f * h_scale) rhinion_z = std::max(rhinion_z, p.z);
    if (ax < 0.0040f * h_scale && std::fabs(p.y - y_subnas) < 0.0040f * h_scale && p.z > eye_z + 0.012f * h_scale) subnas_z = std::max(subnas_z, p.z);
    if (p.y > y_subnas - 0.005f * h_scale && p.y < ntip0.y + 0.002f * h_scale && p.z > ntip0.z - 0.022f * h_scale) {
      alar_min_x = std::min(alar_min_x, p.x); alar_max_x = std::max(alar_max_x, p.x);
    }
  }
  // Pass 2: smooth C2 live-anchored elliptical nostril-vestibule AO (zero box-edge polygon banding!)
  if (face_mesh.vertex_ao.size() == nv) {
    const float alar_sc_live = 1.0f + 0.22f * p_alw;
    const float nx_c = 0.0082f * alar_sc_live * h_scale, nz_c = tip_live.z - 0.0124f * h_scale;
    const float ny_roof = tip_live.y - 0.0054f * h_scale;
    for (size_t i = 0; i < nv; ++i) {
      if (!touched[i] || len3(n_acc[i]) <= 1e-10f) continue;
      const V3 p{face_mesh.positions[i * 3u], face_mesh.positions[i * 3u + 1u], face_mesh.positions[i * 3u + 2u]};
      const V3 nn{face_mesh.normals[i * 3u], face_mesh.normals[i * 3u + 1u], face_mesh.normals[i * 3u + 2u]};
      const float ax = std::fabs(p.x - tip_live.x);
      const float ex = (ax - nx_c) / (0.0052f * alar_sc_live * h_scale);
      const float ez = (p.z - nz_c) / (0.0064f * h_scale);
      const float y_vest = 1.0f - smoothstep01(ny_roof + 0.0014f * h_scale, ny_roof + 0.0052f * h_scale, p.y);
      const float nost_in = std::exp(-0.72f * (ex * ex + ez * ez)) * y_vest *
                            smoothstep01(-0.10f, -0.78f, nn.y) * (0.72f + 0.28f * clamp01(-nn.z));
      const float bif_ao = p_bif * std::exp(-std::pow(ax / (0.0024f * h_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - tip_live.y) / (0.007f * h_scale), 2.0f));
      const float cur_ao = static_cast<float>(face_mesh.vertex_ao[i]) / 255.0f;
      const float new_ao = clampf(cur_ao - 0.28f * nost_in - 0.14f * bif_ao, 0.30f, 0.98f);
      face_mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(new_ao * 255.0f), 76L, 250L));
    }
  }

  if (nasion_z < -1e8f) nasion_z = ntip0.z - 0.018f * h_scale;
  if (rhinion_z < -1e8f) rhinion_z = ntip0.z - 0.010f * h_scale;
  if (subnas_z < -1e8f) subnas_z = ntip0.z - 0.011f * h_scale;
  live_landmarks.nose_tip = {tip_live.x, tip_live.y, tip_live.z};
  const float live_subnas_y = y_subnas - 0.0056f * p_len * h_scale;
  rep.nasal_length_mm = std::max(32.0f, (y_nasion - live_subnas_y) * 1000.0f);
  rep.alar_width_mm = (alar_max_x > alar_min_x) ? ((alar_max_x - alar_min_x) * 1000.0f) : (34.0f * h_scale);
  rep.tip_projection_mm = std::max(14.0f, (tip_live.z - subnas_z) * 1000.0f + 12.0f * h_scale);
  rep.nasal_index_pct = (rep.alar_width_mm / std::max(25.0f, rep.nasal_length_mm)) * 100.0f;
  // Measure dorsal profile deviation at rhinion relative to straight chord from nasion -> tip!
  const float chord_t = clamp01((y_rhinion - tip_live.y) / std::max(0.010f, y_nasion - tip_live.y));
  const float chord_z = tip_live.z + (nasion_z - tip_live.z) * chord_t;
  rep.dorsal_hump_mm = (rhinion_z - chord_z) * 1000.0f;

  count_non_finite(face_mesh, rep.non_finite_verts);
  rep.valid = (rep.nose_vertices_sculpted > 80u && rep.non_finite_verts == 0u);
  return rep;
}

NasalMorphometryReport attach_nasal_cavity_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const FaceAtlasLandmarks& live_landmarks,
    const NasalBiodiversityParams& params,
    const NasalBuildOptions& opt) {
  (void)genotype;
  NasalMorphometryReport rep{};
  rep.physio = evaluate_nasal_physiology(genome, params);
  rep.tip_rotation_deg = clampf(params.tip_rotation_deg, -18.0f, 18.0f);

  // Remove any previous Stage 4.14 `Nasal_*` layers cleanly before rebuilding
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Nasal_", 0) == 0;
  });

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);

  // Locate live facial landmarks OR derive directly from CT `Head` / `EthmoidBone` / `VomerBone` when standalone!
  V3 eye_l = to_v3(live_landmarks.eye_l);
  V3 eye_r = to_v3(live_landmarks.eye_r);
  V3 ntip = to_v3(live_landmarks.nose_tip);
  const ProceduralBoneMesh* head_mesh = nullptr;
  for (const auto& p : skel.parts) {
    if ((p.name == "Head" || p.name == "cranium_mandible" || p.name == "FrontalBone") && !p.positions.empty()) {
      head_mesh = &p;
      if (p.name == "Head" || p.name == "cranium_mandible") break;
    }
  }
  const bool has_valid_lm = (len3(ntip) > 0.10f && len3(eye_l - eye_r) > 0.03f);
  if (!has_valid_lm && head_mesh != nullptr) {
    V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
    for (size_t i = 0; i + 2u < head_mesh->positions.size(); i += 3u) {
      hmn.x = std::min(hmn.x, head_mesh->positions[i]);      hmx.x = std::max(hmx.x, head_mesh->positions[i]);
      hmn.y = std::min(hmn.y, head_mesh->positions[i + 1u]); hmx.y = std::max(hmx.y, head_mesh->positions[i + 1u]);
      hmn.z = std::min(hmn.z, head_mesh->positions[i + 2u]); hmx.z = std::max(hmx.z, head_mesh->positions[i + 2u]);
    }
    const V3 hc = (hmn + hmx) * 0.5f;
    eye_l = {hc.x + 0.031f * h_scale, hmn.y + 0.44f * (hmx.y - hmn.y), hmx.z - 0.032f * h_scale};
    eye_r = {hc.x - 0.031f * h_scale, eye_l.y, eye_l.z};
    ntip = {hc.x, eye_l.y - 0.031f * h_scale, hmx.z + 0.016f * h_scale};
  }

  const float eye_y = 0.5f * (eye_l.y + eye_r.y);
  const float eye_z = 0.5f * (eye_l.z + eye_r.z);
  const float mid_x = 0.5f * (eye_l.x + eye_r.x);
  const float y_nasion = eye_y + 0.0015f * h_scale;
  const float y_rhinion = ntip.y + 0.52f * (y_nasion - ntip.y);
  const float y_floor = ntip.y - 0.0115f * h_scale;
  const float dev_m = clampf(params.septal_deviation_mm, -4.5f, 4.5f) * 0.001f;
  const float alar_sc = 1.0f + 0.22f * clampf(params.alar_width, -1.0f, 1.0f);
  const float hump_m = 0.0038f * clampf(params.dorsal_profile, -1.0f, 1.0f) * h_scale;
  const float bif_m = 0.0022f * clamp01(params.tip_bifidity_01) * h_scale;
  const float tip_bulb_sc = 1.0f + 0.22f * clampf(params.tip_width_bulbous, -1.0f, 1.0f);

  const uint8_t m_cart = static_cast<uint8_t>(BoneMaterialKind::NasalHyalineCartilage);
  const uint8_t m_muco = static_cast<uint8_t>(BoneMaterialKind::NasalRespiratoryMucosa);
  const uint8_t m_olfa = static_cast<uint8_t>(BoneMaterialKind::NasalOlfactoryEpithelium);
  const uint8_t m_art  = static_cast<uint8_t>(BoneMaterialKind::SystemicArtery);
  const uint8_t m_nerv = static_cast<uint8_t>(BoneMaterialKind::NeuralCanal);
  const uint8_t m_air  = static_cast<uint8_t>(BoneMaterialKind::AirCellCavity);
  const uint8_t m_hair = static_cast<uint8_t>(BoneMaterialKind::HairStrand);
  const uint8_t m_gray = static_cast<uint8_t>(BoneMaterialKind::HairStrandGray);
  const uint8_t m_tear = static_cast<uint8_t>(BoneMaterialKind::TearDropletRefractive);

  // ============================================================================================
  // 1. `Nasal_HyalineCartilages` — Septal Plate, Upper Lateral, Major & Minor Alar Cartilages!
  // ============================================================================================
  if (opt.include_hyaline_cartilages) {
    ProceduralBoneMesh cart{};
    cart.fma_id = "FMA59503";
    cart.name = "Nasal_HyalineCartilages";
    cart.material = BoneMaterialKind::NasalHyalineCartilage;
    cart.hounsfield_units = 65.0f;

    // 1A. Quadrangular Septal Cartilage (`Cartilago septi nasi`, C/S-curved by `septal_deviation_mm`!)
    {
      constexpr int kU = 10;
      constexpr int kV = 10;
      std::vector<V3> gp((kU + 1) * (kV + 1)), gn((kU + 1) * (kV + 1));
      const V3 p_ant_bot{mid_x, y_floor + 0.001f * h_scale, ntip.z - 0.014f * h_scale};
      const V3 p_ant_top{mid_x, y_rhinion + 0.003f * h_scale, ntip.z - 0.0115f * h_scale + hump_m};
      const V3 p_pos_bot{mid_x, y_floor + 0.002f * h_scale, eye_z - 0.002f * h_scale};
      const V3 p_pos_top{mid_x, y_nasion - 0.004f * h_scale, eye_z + 0.014f * h_scale};
      for (int r = 0; r <= kV; ++r) {
        const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 = inferior floor, 1 = dorsal crest
        for (int c = 0; c <= kU; ++c) {
          const float fu = static_cast<float>(c) / static_cast<float>(kU);  // 0 = posterior ethmoid/vomer, 1 = caudal tip
          const V3 bot = p_pos_bot + (p_ant_bot - p_pos_bot) * fu;
          const V3 top = p_pos_top + (p_ant_top - p_pos_top) * fu;
          V3 pt = bot + (top - bot) * fv;
          // Smooth anterior-dorsal nose dome rounding + realistic C-shaped septal deviation peak at fu=0.55, fv=0.45!
          pt.z += std::sin(fv * kPi) * fu * 0.0055f * h_scale;
          const float dev_env = std::sin(fu * kPi) * std::sin(fv * kPi);
          pt.x += dev_m * dev_env;
          gp[static_cast<size_t>(r * (kU + 1) + c)] = pt;
          gn[static_cast<size_t>(r * (kU + 1) + c)] = {1.0f, 0.0f, 0.0f};
        }
      }
      emit_thick_sheet(cart, gp, gn, kU, kV, 0.0011f * h_scale, m_cart, 224u);
    }

    // 1B. Bilateral Upper Lateral Cartilages (`Cartilago nasi lateralis`) — triangular wings off dorsal septum!
    for (float sgn : {-1.0f, 1.0f}) {
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      constexpr int kU = 7;
      constexpr int kV = 7;
      std::vector<V3> gp((kU + 1) * (kV + 1)), gn((kU + 1) * (kV + 1));
      for (int r = 0; r <= kV; ++r) {
        const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 = caudal scroll, 1 = cephalic nasal bone
        for (int c = 0; c <= kU; ++c) {
          const float fu = static_cast<float>(c) / static_cast<float>(kU);  // 0 = dorsal midline, 1 = piriform aperture edge
          const float y = (ntip.y + 0.0055f * h_scale) + fv * (y_rhinion + 0.0045f * h_scale - (ntip.y + 0.0055f * h_scale));
          const float z_mid = (ntip.z - 0.0068f * h_scale) - fv * 0.0072f * h_scale + hump_m * std::sin(fv * kPi);
          const float w_wing = (0.0112f - 0.0022f * fv) * alar_sc * h_scale;
          const float x = mid_x + dev_m * 0.5f * (1.0f - fu) + sgn * (0.0012f * h_scale + fu * w_wing);
          const float z = z_mid - fu * fu * 0.0125f * h_scale - (1.0f - fv) * 0.0010f * h_scale;
          gp[static_cast<size_t>(r * (kU + 1) + c)] = {x, y, z};
          gn[static_cast<size_t>(r * (kU + 1) + c)] = norm3({sgn * 0.78f, 0.20f, 0.60f});
        }
      }
      emit_thick_sheet(cart, gp, gn, kU, kV, 0.00095f * h_scale, m_cart, 232u);
    }

    // 1C. Bilateral Horseshoe Major Alar Cartilages (`Cartilago alaris major`: medial crus -> dome -> lateral crus!)
    for (float sgn : {-1.0f, 1.0f}) {
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      std::vector<V3> alar_sp;
      std::vector<float> rx_v, ry_v;
      constexpr int kSeg = 18;
      for (int k = 0; k <= kSeg; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kSeg);
        V3 pt{};
        float rx = 0.0010f * h_scale;
        float ry = 0.0024f * h_scale;
        if (u < 0.35f) {
          // Medial crus rising smoothly up the columella from footplate toward tip dome
          const float tm = u / 0.35f;
          pt.x = mid_x + sgn * ((0.0022f - 0.0004f * tm) * h_scale + bif_m * tm);
          pt.y = (y_floor + 0.0015f * h_scale) + tm * (ntip.y - (y_floor + 0.0015f * h_scale));
          pt.z = (ntip.z - 0.0125f * h_scale) + tm * 0.0095f * h_scale;
          rx = 0.00085f * h_scale;
          ry = (0.0018f + 0.0008f * tm) * h_scale;
        } else {
          // Intermediate dome curving sharply into broad curved lateral crus framing the nostril wing!
          const float tl = (u - 0.35f) / 0.65f;
          const float arch = std::sin(tl * kPi);
          pt.x = mid_x + sgn * ((0.0018f * h_scale + bif_m) + tl * 0.0132f * alar_sc * tip_bulb_sc * h_scale);
          pt.y = ntip.y + arch * 0.0028f * h_scale - tl * 0.0038f * h_scale;
          pt.z = (ntip.z - 0.0030f * h_scale) - std::pow(tl, 1.35f) * 0.0175f * h_scale;
          rx = (0.00095f + 0.00035f * arch) * h_scale;
          ry = (0.0026f + 0.0024f * arch * tip_bulb_sc) * h_scale;
        }
        alar_sp.push_back(pt);
        rx_v.push_back(rx);
        ry_v.push_back(ry);
      }
      emit_tube(cart, alar_sp, rx_v, ry_v, 10, m_cart, 236u, false);

      // 1D. Two accessory Minor Alar Cartilages (`Cartilagines alares minores`) posterior to lateral crus
      for (int mi = 0; mi < 2; ++mi) {
        const V3 mc{
            mid_x + sgn * (0.0148f + 0.0014f * static_cast<float>(mi)) * alar_sc * h_scale,
            ntip.y - (0.0046f + 0.0022f * static_cast<float>(mi)) * h_scale,
            ntip.z - (0.0218f + 0.0032f * static_cast<float>(mi)) * h_scale,
        };
        emit_organic_chamber(cart, mc, {0.0011f * h_scale, 0.0018f * h_scale, 0.0022f * h_scale},
                             8, 6, m_cart, 226u, 0.08f, static_cast<uint32_t>(mi * 97 + (sgn > 0 ? 11 : 23)));
      }
    }

    rep.cartilage_triangles = cart.indices.size() / 3u;
    rep.has_cartilage_layer = (rep.cartilage_triangles > 0u);
    count_non_finite(cart, rep.non_finite_verts);
    skel.parts.push_back(std::move(cart));
  }

  // Helper: watertight bilateral arched vestibule mucosal canopy (`Vestibulum nasi` -> `Limen nasi`)
  // strictly tucked inside the alar walls & nostril dome (zero exterior skin poke-through; seals upward low-angle views!)
  auto emit_vestibule_mucosal_canopy = [&](ProceduralBoneMesh& dst, bool extend_to_turbinates) {
    constexpr int kU = 8, kV = 6;
    const float z_ant = ntip.z - 0.0094f * h_scale;
    const float z_post = ntip.z - (extend_to_turbinates ? 0.0235f : 0.0185f) * h_scale;
    for (float sgn : {1.0f, -1.0f}) {
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      std::vector<V3> gp((kU + 1) * (kV + 1)), gn((kU + 1) * (kV + 1));
      for (int r = 0; r <= kV; ++r) {
        const float fv = static_cast<float>(r) / static_cast<float>(kV);
        const float xc = mid_x + dev_m * 0.35f * fv + sgn * (0.0066f * alar_sc * h_scale);
        const float yc = (ntip.y - 0.0050f * h_scale) + fv * (extend_to_turbinates ? 0.0052f : 0.0036f) * h_scale;
        const float zc = z_ant + fv * (z_post - z_ant);
        const float rx = (0.0033f + 0.0008f * fv) * alar_sc * h_scale;
        const float ry = (0.0024f + (extend_to_turbinates ? 0.0028f : 0.0018f) * fv) * h_scale;
        for (int c = 0; c <= kU; ++c) {
          const float fu = static_cast<float>(c) / static_cast<float>(kU);
          const float ph = (0.08f + 0.84f * fu) * kPi;  // 0 = medial septum -> pi/2 = roof dome -> pi = lateral alar wall
          const float cp = std::cos(ph), sp = std::sin(ph);
          const size_t k = static_cast<size_t>(r * (kU + 1) + c);
          gp[k] = {xc - sgn * cp * rx, yc + sp * ry, zc};
          gn[k] = norm3({sgn * cp / rx, -sp / ry, 0.14f});
        }
      }
      emit_thick_sheet(dst, gp, gn, kU, kV, 0.00050f * h_scale, m_muco, 166u);
    }
  };

  // ============================================================================================
  // 2. `Nasal_MucosaAndTurbinates` — Erectile Conchae (Nasal Cycle!), Kiesselbach & Regio Olfactoria!
  // ============================================================================================
  if (opt.include_mucosa_turbinates) {
    ProceduralBoneMesh muco{};
    muco.fma_id = "FMA59516";
    muco.name = "Nasal_MucosaAndTurbinates";
    muco.material = BoneMaterialKind::NasalRespiratoryMucosa;
    muco.hounsfield_units = 38.0f;
    emit_vestibule_mucosal_canopy(muco, true);

    // 2A. Bilateral 3-Tier Erectile Turbinate Cavernous Mucosa (`Concha inferior`, `media`, `superior`)!
    //     Dynamically swells medially according to the 2-4 hr alternating nasal cycle & allergic rhinitis!
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      const float sw = (si == 0) ? rep.physio.turbinate_swelling_l_01 : rep.physio.turbinate_swelling_r_01;

      struct TurbSpec { float y_off, z_front, z_back, x_lat, rad_x, rad_y, swell_gain; };
      const std::array<TurbSpec, 3> specs{{
          // Inferior turbinate: largest erectile cavernous cushion (~40 mm AP, swells strongly!)
          {y_floor + 0.0068f * h_scale, ntip.z - 0.022f * h_scale, eye_z - 0.016f * h_scale,
           0.0112f * h_scale, 0.0030f * h_scale, 0.0046f * h_scale, 0.0032f * h_scale},
          // Middle turbinate: ethmoidal scroll guarding osteomeatal complex (~32 mm AP)
          {y_floor + 0.0185f * h_scale, ntip.z - 0.025f * h_scale, eye_z - 0.015f * h_scale,
           0.0102f * h_scale, 0.0024f * h_scale, 0.0038f * h_scale, 0.0018f * h_scale},
          // Superior turbinate: compact posterosuperior scroll bordering `Regio olfactoria` (~18 mm AP)
          {y_floor + 0.0290f * h_scale, eye_z + 0.010f * h_scale, eye_z - 0.012f * h_scale,
           0.0085f * h_scale, 0.0017f * h_scale, 0.0026f * h_scale, 0.0006f * h_scale},
      }};

      for (size_t ti = 0; ti < specs.size(); ++ti) {
        const auto& sp = specs[ti];
        std::vector<V3> spine;
        std::vector<float> rx_v, ry_v;
        constexpr int kSeg = 14;
        for (int k = 0; k <= kSeg; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kSeg);
          const float arch = std::sin(u * kPi);
          const float swell_x = sw * sp.swell_gain * (0.45f + 0.55f * arch);
          // Medial convex scroll bulging smoothly toward nasal septum as cavernous venous sinusoids engorge!
          const float x = mid_x + sgn * std::max(0.0028f * h_scale, sp.x_lat - swell_x * 0.55f - 0.0014f * arch * h_scale);
          const float y = sp.y_off + 0.0018f * arch * h_scale - 0.0015f * u * h_scale;
          const float z = sp.z_front + (sp.z_back - sp.z_front) * u;
          spine.push_back({x, y, z});
          const float prof = 0.42f + 0.58f * std::sqrt(std::max(0.02f, arch));
          rx_v.push_back((sp.rad_x + swell_x * 0.55f) * prof);
          ry_v.push_back((sp.rad_y + swell_x * 0.35f) * prof);
        }
        emit_tube(muco, spine, rx_v, ry_v, 12, m_muco, static_cast<uint8_t>(214u - ti * 8u), false);
      }
    }

    // 2B. Kiesselbach's Plexus (Little's Area — 5-Artery Anterior Septal Epistaxis Anastomosis!)
    //     Sits superficially on anteroinferior septal mucosa ~12 mm behind columella; expands with hypertension/rhinitis!
    {
      const float hyp = clamp01(params.epistaxis_hyperemia_01);
      const float r_vessel = (0.00038f + 0.00028f * hyp) * h_scale;
      const V3 little_hub{
          mid_x + dev_m * 0.55f + 0.0016f * h_scale,
          y_floor + 0.0085f * h_scale,
          ntip.z - 0.0210f * h_scale,
      };
      // 5 classical feeding arteries converging on Little's area on the exposed Left medial septal surface:
      //   1) Anterior ethmoidal, 2) Posterior ethmoidal, 3) Sphenopalatine, 4) Greater palatine, 5) Superior labial!
      const std::array<V3, 5> feeders{{
          {mid_x + 0.0016f * h_scale, y_nasion - 0.006f * h_scale, eye_z + 0.015f * h_scale},
          {mid_x + 0.0016f * h_scale, y_nasion - 0.008f * h_scale, eye_z + 0.002f * h_scale},
          {mid_x + 0.0016f * h_scale, y_floor + 0.016f * h_scale,  eye_z - 0.010f * h_scale},
          {mid_x + 0.0016f * h_scale, y_floor + 0.001f * h_scale,  ntip.z - 0.026f * h_scale},
          {mid_x + 0.0016f * h_scale, y_floor + 0.002f * h_scale,  ntip.z - 0.013f * h_scale},
      }};
      for (size_t fi = 0; fi < feeders.size(); ++fi) {
        const V3 p0 = feeders[fi];
        const V3 mid = (p0 + little_hub) * 0.5f +
                       V3{0.0003f * h_scale, rand_signed(static_cast<uint32_t>(fi * 71 + 9)) * 0.0022f * h_scale,
                          rand_signed(static_cast<uint32_t>(fi * 53 + 3)) * 0.0018f * h_scale};
        emit_tube(muco, {p0, mid, little_hub},
                  {r_vessel * 1.15f, r_vessel * 0.92f, r_vessel * 0.72f},
                  {r_vessel * 1.15f, r_vessel * 0.92f, r_vessel * 0.72f}, 6, m_art, 232u, false);
        ++rep.kiesselbach_branches_count;
        // Fine anastomotic secondary capillary twigs fanning around Little's area
        for (int bi = 0; bi < 2; ++bi) {
          const float ang = static_cast<float>(fi * 2u + static_cast<size_t>(bi)) * (2.0f * kPi / 10.0f);
          const V3 tip = little_hub + V3{0.00015f * h_scale, std::sin(ang) * 0.0052f * h_scale, std::cos(ang) * 0.0058f * h_scale};
          emit_tube(muco, {little_hub, (little_hub + tip) * 0.5f, tip},
                    {r_vessel * 0.68f, r_vessel * 0.52f, r_vessel * 0.34f},
                    {r_vessel * 0.68f, r_vessel * 0.52f, r_vessel * 0.34f}, 5, m_art, 224u, true);
          ++rep.kiesselbach_branches_count;
        }
      }
    }

    // 2C. `Regio olfactoria` (Golden-Ochre Olfactory Neuroepithelium) + 12 Pairs CN I `Fila olfactoria` + Olfactory Bulbs!
    for (float sgn : {-1.0f, 1.0f}) {
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      // Golden-ochre olfactory epithelial blanket lining superior nasal vault (~18 mm AP x 10 mm wide per side)
      const V3 olf_ctr{mid_x + sgn * 0.0050f * h_scale, y_nasion - 0.0018f * h_scale, eye_z + 0.004f * h_scale};
      emit_organic_chamber(muco, olf_ctr, {0.0036f * h_scale, 0.0018f * h_scale, 0.0098f * h_scale},
                           10, 8, m_olfa, 236u, 0.06f, (sgn > 0 ? 701u : 709u));

      // Teardrop Olfactory Bulb (`Bulbus olfactorius`) & Tract sitting directly ABOVE ethmoid `Lamina cribrosa`!
      const V3 bulb_front{mid_x + sgn * 0.0048f * h_scale, y_nasion + 0.0068f * h_scale, eye_z + 0.0115f * h_scale};
      const V3 bulb_mid  {mid_x + sgn * 0.0048f * h_scale, y_nasion + 0.0064f * h_scale, eye_z + 0.0045f * h_scale};
      const V3 tract_back{mid_x + sgn * 0.0056f * h_scale, y_nasion + 0.0052f * h_scale, eye_z - 0.0160f * h_scale};
      emit_tube(muco, {bulb_front, bulb_mid, (bulb_mid + tract_back) * 0.5f, tract_back},
                {0.0018f * h_scale, 0.0024f * h_scale, 0.0012f * h_scale, 0.0010f * h_scale},
                {0.0014f * h_scale, 0.0018f * h_scale, 0.0010f * h_scale, 0.0009f * h_scale},
                10, m_nerv, 238u, false);

      // 12 slender CN I `Fila olfactoria` rootlets piercing upward from olfactory mucosa into the olfactory bulb!
      for (int fi = 0; fi < 12; ++fi) {
        const float fu = static_cast<float>(fi) / 11.0f;
        const float zf = (eye_z + 0.0115f * h_scale) - fu * 0.0155f * h_scale;
        const float xf = mid_x + sgn * (0.0034f + 0.0026f * (fi % 2 == 0 ? 0.0f : 1.0f)) * h_scale;
        const V3 bot{xf, y_nasion - 0.0038f * h_scale, zf};
        const V3 top{mid_x + sgn * 0.0048f * h_scale, y_nasion + 0.0062f * h_scale, zf};
        emit_tube(muco, {bot, (bot + top) * 0.5f, top},
                  {0.00032f * h_scale, 0.00028f * h_scale, 0.00034f * h_scale},
                  {0.00032f * h_scale, 0.00028f * h_scale, 0.00034f * h_scale}, 5, m_nerv, 224u, false);
        ++rep.olfactory_filaments_count;
      }
    }

    rep.mucosa_turbinate_triangles = muco.indices.size() / 3u;
    rep.has_mucosa_layer = (rep.mucosa_turbinate_triangles > 0u);
    count_non_finite(muco, rep.non_finite_verts);
    skel.parts.push_back(std::move(muco));
  }

  // ============================================================================================
  // 3. `Nasal_ParanasalSinuses` — All 4 Bilateral Pairs (Frontal, Maxillary, Ethmoidal, Sphenoid)!
  // ============================================================================================
  if (opt.include_paranasal_sinuses) {
    ProceduralBoneMesh sinu{};
    sinu.fma_id = "FMA59110";
    sinu.name = "Nasal_ParanasalSinuses";
    sinu.material = BoneMaterialKind::AirCellCavity;
    sinu.hounsfield_units = -820.0f;

    const float fl_lvl = clamp01(params.sinus_fluid_level_01);
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      if (opt.sagittal_cutaway_mode && sgn < 0.0f) continue;
      // Natural mild Left-vs-Right asymmetry in frontal sinus pneumatization (normal in >85% of adults!)
      const float f_asym = (si == 0) ? 1.08f : 0.90f;

      // 3A. Frontal Sinus (`Sinus frontalis`) recessed strictly inside the supraorbital frontal diploe!
      const V3 fr_c{mid_x + sgn * 0.0115f * h_scale, y_nasion + 0.0215f * h_scale, eye_z + 0.0075f * h_scale};
      emit_organic_chamber(sinu, fr_c, {0.0090f * f_asym * h_scale, 0.0108f * f_asym * h_scale, 0.0040f * h_scale},
                           12, 10, m_air, 226u, 0.12f, static_cast<uint32_t>(811 + si * 19));
      // Frontonasal duct draining down into middle meatus
      emit_tube(sinu,
                {fr_c + V3{-sgn * 0.002f * h_scale, -0.009f * h_scale, -0.002f * h_scale},
                 {mid_x + sgn * 0.0085f * h_scale, y_nasion - 0.002f * h_scale, eye_z + 0.004f * h_scale},
                 {mid_x + sgn * 0.0095f * h_scale, y_floor + 0.019f * h_scale, eye_z + 0.002f * h_scale}},
                {0.0018f * h_scale, 0.0014f * h_scale, 0.0016f * h_scale},
                {0.0018f * h_scale, 0.0014f * h_scale, 0.0016f * h_scale}, 7, m_olfa, 210u, false);

      // 3B. Maxillary Sinus (`Sinus maxillaris` / Antrum of Highmore) recessed strictly inside the maxillary body
      //     behind the canine fossa & below the orbital floor (ZERO anterior cheek-bone protrusion!)
      const V3 mx_c{mid_x + sgn * 0.0252f * h_scale, y_floor + 0.0115f * h_scale, eye_z - 0.0115f * h_scale};
      emit_organic_chamber(sinu, mx_c, {0.0102f * h_scale, 0.0118f * h_scale, 0.0108f * h_scale},
                           14, 12, m_air, 220u, 0.07f, static_cast<uint32_t>(823 + si * 29), true);
      // High medial semilunar hiatus ostium (`Ostium maxillare`) draining into middle meatus
      emit_tube(sinu,
                {mx_c + V3{-sgn * 0.0085f * h_scale, 0.0068f * h_scale, 0.002f * h_scale},
                 {mid_x + sgn * 0.0105f * h_scale, y_floor + 0.0180f * h_scale, eye_z - 0.004f * h_scale}},
                {0.0022f * h_scale, 0.0018f * h_scale}, {0.0022f * h_scale, 0.0018f * h_scale}, 8, m_olfa, 216u, false);
      // Optional clinical maxillary sinusitis exudate air-fluid level pooling at antral floor!
      if (fl_lvl > 0.08f) {
        const float fh = 0.0032f + 0.0062f * fl_lvl;
        const V3 fl_c{mx_c.x, mx_c.y - 0.0090f * h_scale + fh * 0.52f * h_scale, mx_c.z};
        emit_organic_chamber(sinu, fl_c, {0.0088f * h_scale, fh * 0.60f * h_scale, 0.0092f * h_scale},
                             12, 8, m_olfa, 240u, 0.03f, static_cast<uint32_t>(853 + si * 7));
      }

      // 3C. Ethmoidal Air Cells (`Cellulae ethmoidales`: 6 anterior/middle/posterior honeycomb labyrinth cells per side!)
      for (int ei = 0; ei < 6; ++ei) {
        const float fe = static_cast<float>(ei) / 5.0f;
        const V3 ec{
            mid_x + sgn * (0.0114f + 0.0020f * ((ei % 2 == 0) ? -0.5f : 0.7f)) * h_scale,
            y_nasion - (0.0065f + 0.0045f * ((ei % 3 == 1) ? 1.0f : 0.0f)) * h_scale,
            (eye_z + 0.0045f * h_scale) - fe * 0.0240f * h_scale,
        };
        emit_organic_chamber(sinu, ec, {0.0034f * h_scale, 0.0038f * h_scale, 0.0040f * h_scale},
                             8, 6, m_air, 216u, 0.12f, static_cast<uint32_t>(877 + si * 31 + ei * 13));
      }

      // 3D. Sphenoidal Sinus (`Sinus sphenoidalis`) deep inside sphenoid body with off-center intersinus septum
      const V3 sp_c{mid_x + sgn * 0.0072f * h_scale, y_nasion - 0.0070f * h_scale, eye_z - 0.0225f * h_scale};
      emit_organic_chamber(sinu, sp_c, {0.0068f * h_scale, 0.0085f * h_scale, 0.0092f * h_scale},
                           10, 8, m_air, 212u, 0.10f, static_cast<uint32_t>(907 + si * 41));
    }

    // Engine-level Cranial Cortical Containment Guard:
    // Paranasal sinuses are hollow air chambers STRICTLY INSIDE the frontal, maxillary, ethmoid & sphenoid bones;
    // clamp every sinus vertex behind the live anterior cranial bone outer table (`z_bone - 2.4 mm`) so NO blue
    // sinus balloons ever protrude out of the forehead or cheekbones on intact-skull renders or WebGL2!
    if (!opt.sagittal_cutaway_mode) {
      constexpr int kGX = 48;
      constexpr int kGY = 48;
      const float x0 = mid_x - 0.068f * h_scale, x1 = mid_x + 0.068f * h_scale;
      const float y0 = y_floor - 0.025f * h_scale, y1 = y_nasion + 0.055f * h_scale;
      std::vector<float> z_bone(static_cast<size_t>(kGX * kGY), -1e9f);
      bool has_cran_bone = false;
      for (const auto& pt : skel.parts) {
        const bool is_cran = (pt.name == "Head" || pt.name == "cranium_mandible" ||
                              pt.name == "FrontalBone" || pt.name == "Frontal bone" ||
                              pt.name == "NasalBones" || pt.name == "Nasal_L" || pt.name == "Nasal_R" ||
                              pt.name.rfind("Maxilla", 0) == 0 || pt.name.rfind("Zygomatic", 0) == 0 ||
                              pt.name.rfind("Lacrimal", 0) == 0);
        if (!is_cran || pt.positions.empty()) continue;
        has_cran_bone = true;
        for (size_t i = 0; i + 2u < pt.positions.size(); i += 3u) {
          const float bx = pt.positions[i], by = pt.positions[i + 1u], bz = pt.positions[i + 2u];
          if (bx < x0 || bx > x1 || by < y0 || by > y1) continue;
          const int ix = std::clamp(static_cast<int>((bx - x0) / (x1 - x0) * static_cast<float>(kGX - 1)), 0, kGX - 1);
          const int iy = std::clamp(static_cast<int>((by - y0) / (y1 - y0) * static_cast<float>(kGY - 1)), 0, kGY - 1);
          float& cell = z_bone[static_cast<size_t>(iy * kGX + ix)];
          if (bz > cell) cell = bz;
        }
      }
      if (has_cran_bone) {
        // Fill narrow grid gaps conservatively from neighboring bone cortex samples
        for (int pass = 0; pass < 3; ++pass) {
          auto nxt = z_bone;
          for (int iy = 0; iy < kGY; ++iy) {
            for (int ix = 0; ix < kGX; ++ix) {
              const size_t ci = static_cast<size_t>(iy * kGX + ix);
              if (z_bone[ci] > -100.0f) continue;
              float best = -1e9f;
              for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                  const int nx = ix + dx, ny = iy + dy;
                  if (nx >= 0 && nx < kGX && ny >= 0 && ny < kGY) {
                    best = std::max(best, z_bone[static_cast<size_t>(ny * kGX + nx)]);
                  }
                }
              }
              if (best > -100.0f) nxt[ci] = best;
            }
          }
          z_bone.swap(nxt);
        }
        const float clr = 0.0024f * h_scale;
        for (size_t i = 0; i + 2u < sinu.positions.size(); i += 3u) {
          const float sx = sinu.positions[i], sy = sinu.positions[i + 1u];
          if (sx < x0 || sx > x1 || sy < y0 || sy > y1) continue;
          const int ix = std::clamp(static_cast<int>((sx - x0) / (x1 - x0) * static_cast<float>(kGX - 1)), 0, kGX - 1);
          const int iy = std::clamp(static_cast<int>((sy - y0) / (y1 - y0) * static_cast<float>(kGY - 1)), 0, kGY - 1);
          const float zb = z_bone[static_cast<size_t>(iy * kGX + ix)];
          if (zb > -100.0f && sinu.positions[i + 2u] > zb - clr) {
            sinu.positions[i + 2u] = zb - clr;
          }
        }
      }
    }

    rep.sinus_pairs_built = 4u;
    rep.sinus_triangles = sinu.indices.size() / 3u;
    rep.has_sinus_layer = (rep.sinus_triangles > 0u);
    count_non_finite(sinu, rep.non_finite_verts);
    skel.parts.push_back(std::move(sinu));
  }

  // 4. `Nasal_VestibuleVibrissae` -- Protective Nostril Hairs, Vestibule Mucosal Continuity & Rhinorrhea!
  //    Strictly rooted inside the bilateral anterior nasal vestibule lumen (ZERO exterior skin poke-through!).
  const float vib_d = clamp01(params.vibrissae_density_01);
  const float rhino = clamp01(params.rhinorrhea_01);
  if (opt.include_vibrissae && (vib_d > 0.04f || rhino > 0.18f || !opt.include_mucosa_turbinates)) {
    ProceduralBoneMesh vib{};
    vib.fma_id = "FMA70756";
    vib.name = "Nasal_VestibuleVibrissae";
    vib.material = BoneMaterialKind::HairStrand;
    vib.hounsfield_units = 65.0f;
    // Seal nostril-to-vestibule continuity in default portrait/macro renders (zero dark upward-looking leaks!)
    if (!opt.include_mucosa_turbinates) emit_vestibule_mucosal_canopy(vib, false);

    if (vib_d > 0.04f) {
      const int n_per_nostril = std::clamp(static_cast<int>(std::lround(6.0f + 22.0f * vib_d)), 6, 28);
      for (int si = 0; si < 2; ++si) {
        const float sgn = (si == 0) ? 1.0f : -1.0f;
        for (int vi = 0; vi < n_per_nostril; ++vi) {
          const uint32_t sd = 0x905Eu + static_cast<uint32_t>(si * 1009 + vi * 7919);
          // Strictly inside BFAC0001 nostril vestibule lumen; young adults stay deeply tucked inside cavity (ZERO nostril poke-out!)
          const float young_tuck = 1.0f - smoothstep01(32.0f, 62.0f, static_cast<float>(genome.age_years));
          const float u_arc = rand01(sd + 1u);
          const float x_loc = (0.0042f + 0.0048f * u_arc) * alar_sc * h_scale;
          const float y_loc = ntip.y - ((0.0052f - 0.0024f * young_tuck) + 0.0018f * rand01(sd + 2u)) * h_scale;
          const float z_loc = ntip.z - ((0.0098f + 0.0032f * young_tuck) + 0.0054f * rand01(sd + 3u)) * h_scale;
          const V3 r0{mid_x + sgn * x_loc, y_loc, z_loc};
          // Point inward & gently downward inside the nostril lumen; only senior high-density vibrissae reach near rim
          const float len_m = (0.0016f + 0.0034f * vib_d * (1.0f - 0.58f * young_tuck) * (0.5f + 0.5f * rand01(sd + 4u))) * h_scale;
          const V3 dir = norm3({-sgn * (0.48f + 0.30f * rand01(sd + 5u)),
                                (-0.80f + 0.45f * young_tuck) - 0.10f * rand01(sd + 6u),
                                -0.22f * young_tuck + 0.14f * rand_signed(sd + 7u)});
          const V3 p1 = r0 + dir * (len_m * 0.52f) + V3{-sgn * 0.0004f * h_scale, 0.0f, 0.0003f * h_scale};
          const V3 p2 = r0 + dir * len_m + V3{0.0f, -0.0004f * h_scale, 0.0002f * h_scale};
          const bool is_gray = (rand01(sd + 8u) < clamp01(params.vibrissae_gray_01));
          const float r_base = (0.00014f + 0.00009f * vib_d) * h_scale;
          emit_tube(vib, {r0, p1, p2},
                    {r_base, r_base * 0.68f, r_base * 0.16f},
                    {r_base, r_base * 0.68f, r_base * 0.16f},
                    4, is_gray ? m_gray : m_hair, 148u, true);
          ++rep.vibrissae_strands_emitted;
        }
      }
    }

    // Optional glistening watery rhinorrhea meniscus beads along inferior nostril margin (crying / rhinitis coupling!)
    if (rhino > 0.20f) {
      for (float sgn : {-1.0f, 1.0f}) {
        const V3 bead_c{mid_x + sgn * 0.0064f * alar_sc * h_scale, y_floor - 0.0006f * h_scale, ntip.z - 0.0112f * h_scale};
        const float rb = (0.0010f + 0.0011f * rhino) * h_scale;
        emit_organic_chamber(vib, bead_c, {rb * 1.15f, rb * 0.72f, rb * 0.85f},
                             8, 6, m_tear, 224u, 0.04f, (sgn > 0 ? 941u : 947u));
      }
    }

    rep.has_vibrissae_layer = !vib.indices.empty();
    count_non_finite(vib, rep.non_finite_verts);
    if (!vib.indices.empty()) {
      skel.parts.push_back(std::move(vib));
    }
  }

  rep.valid = (rep.non_finite_verts == 0u &&
               (!opt.include_hyaline_cartilages || rep.has_cartilage_layer) &&
               (!opt.include_mucosa_turbinates || rep.has_mucosa_layer) &&
               (!opt.include_paranasal_sinuses || rep.has_sinus_layer));
  return rep;
}

}  // namespace bs::anatomy
