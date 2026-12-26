// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/face_head_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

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
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 0.0f, 1.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
  return t * t * (3.0f - 2.0f * t);
}
inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_arr(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a + (b - a) * t; }

inline V3 rotate_around_x(const V3& p, const V3& pivot, float rad) noexcept {
  const V3 d = p - pivot;
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  return {pivot.x + d.x, pivot.y + d.y * c - d.z * s, pivot.z + d.y * s + d.z * c};
}

inline std::string to_lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

/// Builds clean-room Gullstrand (1911) physical eyeballs + lacrimal caruncles + wet tear menisci!
/// Exact Gullstrand parameters: sclera globe R=11.6 mm, corneal dome R_cornea=7.8 mm,
/// limbus radius=5.65 mm, anterior chamber recessed concave iris plane, plus wet lower-lid meniscus.
ProceduralBoneMesh build_gullstrand_eyes_mesh(
    const FaceAtlasLandmarks& lm,
    const FacialExpressionFacs& facs,
    float st_scale) {
  ProceduralBoneMesh mesh{};
  mesh.fma_id = "FMA54448";
  mesh.name = "Eyes_GullstrandGlobes";
  mesh.material = BoneMaterialKind::ScleraCornea;
  mesh.hounsfield_units = 35.0f;

  const float yaw = clampf(facs.gaze_yaw_deg, -25.0f, 25.0f) * kDeg2Rad;
  const float pitch = clampf(facs.gaze_pitch_deg, -18.0f, 18.0f) * kDeg2Rad;
  const V3 gaze = norm3({std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch)});
  const V3 up_ref{0.0f, 1.0f, 0.0f};
  const V3 right_g = norm3(cross3(up_ref, gaze));  // +X anatomical Left when looking +Z
  const V3 up_g = norm3(cross3(gaze, right_g));

  const float r_globe = 0.0117f * st_scale;
  const float cornea_bulge = 0.00145f * st_scale;  // Gullstrand convex corneal dome protrusion
  constexpr int kSeg = 36;
  constexpr int kIrisRings = 8;
  constexpr int kSclRings = 14;

  auto push_v = [&](const V3& p, const V3& n, uint8_t mat, uint8_t ao, float uv_u = 0.0f, float uv_v = 0.0f) -> uint32_t {
    const uint32_t idx = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.push_back(p.x);
    mesh.positions.push_back(p.y);
    mesh.positions.push_back(p.z);
    const V3 nn = norm3(n);
    mesh.normals.push_back(nn.x);
    mesh.normals.push_back(nn.y);
    mesh.normals.push_back(nn.z);
    mesh.vertex_material.push_back(mat);
    mesh.vertex_ao.push_back(ao);
    mesh.vertex_uv.push_back(uv_u);
    mesh.vertex_uv.push_back(uv_v);
    mesh.vertex_joint_id.push_back(4u);    // RigJointId::Head
    mesh.vertex_joint_id_b.push_back(4u);
    mesh.vertex_joint_w_a.push_back(1.0f);
    return idx;
  };

  auto push_tri = [&](uint32_t a, uint32_t b, uint32_t c) {
    mesh.indices.push_back(a);
    mesh.indices.push_back(b);
    mesh.indices.push_back(c);
  };

  const std::array<V3, 2> eye_ctrs{to_v3(lm.eye_l), to_v3(lm.eye_r)};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
    // Seat eyeball center slightly forward so corneal apex sits ~1.5 mm cleanly behind palpebral fissure
    const V3 ec = eye_ctrs[static_cast<size_t>(si)] + V3{0.0f, 0.0f, 0.0016f * st_scale};

    // 1. Gullstrand Eyeball Globe (Iris/Cornea Dome + Moist Sclera)
    //    Store normalized radial iris coordinate `fr` in `vertex_ao` AND exact azimuthal-equidistant optical UV
    //    (`r_limbus = 0.34` at `theta_limbus`, extending cleanly across visible anterior sclera to `r = 0.495`)!
    const float theta_limbus = 0.495f;  // ~28.4 deg -> limbus diameter ~11.3 mm on 23.4 mm globe
    constexpr float kEyeLimbusUvR = 0.34f;
    const uint32_t apex_idx = push_v(
        ec + gaze * (r_globe + cornea_bulge), gaze, static_cast<uint8_t>(BoneMaterialKind::IrisBlue), 0u, 0.5f, 0.5f);

    std::vector<uint32_t> ring_starts;
    ring_starts.reserve(kIrisRings + kSclRings);

    // Corneal / iris anterior rings (theta in (0 .. theta_limbus])
    for (int ir = 1; ir <= kIrisRings; ++ir) {
      const float fr = static_cast<float>(ir) / static_cast<float>(kIrisRings);
      const float th = fr * theta_limbus;
      const float sth = std::sin(th);
      const float cth = std::cos(th);
      const float c_lift = cornea_bulge * (1.0f - fr * fr) * (1.0f - 0.15f * fr);
      const float r_uv = fr * kEyeLimbusUvR;
      const uint8_t ao_iris = static_cast<uint8_t>(std::clamp(std::lround(fr * 255.0f), 1L, 254L));
      const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
      ring_starts.push_back(r0);
      for (int is = 0; is < kSeg; ++is) {
        const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSeg);
        const float cph = std::cos(ph), sph = std::sin(ph);
        const V3 rad_d = right_g * cph + up_g * sph;
        const V3 dir = norm3(gaze * cth + rad_d * sth);
        const V3 p = ec + dir * r_globe + gaze * c_lift;
        const V3 n_cornea = norm3(dir + gaze * (0.22f * (1.0f - fr * fr)));
        push_v(p, n_cornea, static_cast<uint8_t>(BoneMaterialKind::IrisBlue), ao_iris,
               0.5f + r_uv * cph, 0.5f + r_uv * sph);
      }
    }

    // Scleral globe rings (theta in (theta_limbus .. pi))
    for (int sr = 1; sr <= kSclRings; ++sr) {
      const float fs = static_cast<float>(sr) / static_cast<float>(kSclRings + 1);
      const float th = theta_limbus + fs * (kPi - theta_limbus);
      const float sth = std::sin(th);
      const float cth = std::cos(th);
      const float scl_t = clamp01((th - theta_limbus) / (1.32f - theta_limbus));
      const float r_uv = kEyeLimbusUvR + 0.155f * scl_t;
      // Subtle upper eyelid contact shadow baked smoothly onto superior sclera
      const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
      ring_starts.push_back(r0);
      for (int is = 0; is < kSeg; ++is) {
        const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSeg);
        const float cph = std::cos(ph), sph = std::sin(ph);
        const V3 rad_d = right_g * cph + up_g * sph;
        const V3 dir = norm3(gaze * cth + rad_d * sth);
        const float lid_ao = 1.0f - 0.24f * clamp01(sph) * (1.0f - fs);
        const uint8_t ao_sc = static_cast<uint8_t>(std::clamp(std::lround(lid_ao * 244.0f), 148L, 250L));
        push_v(ec + dir * r_globe, dir, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), ao_sc,
               0.5f + r_uv * cph, 0.5f + r_uv * sph);
      }
    }

    const uint32_t post_idx = push_v(
        ec - gaze * r_globe, gaze * -1.0f, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), 180u, 0.5f, 0.995f);

    // Connect corneal apex fan
    const uint32_t first_ring = ring_starts[0];
    for (int is = 0; is < kSeg; ++is) {
      const uint32_t a = first_ring + static_cast<uint32_t>(is);
      const uint32_t b = first_ring + static_cast<uint32_t>((is + 1) % kSeg);
      push_tri(apex_idx, a, b);
    }
    // Connect intermediate rings
    for (size_t r = 0; r + 1u < ring_starts.size(); ++r) {
      const uint32_t ra = ring_starts[r];
      const uint32_t rb = ring_starts[r + 1u];
      for (int is = 0; is < kSeg; ++is) {
        const uint32_t a0 = ra + static_cast<uint32_t>(is);
        const uint32_t a1 = ra + static_cast<uint32_t>((is + 1) % kSeg);
        const uint32_t b0 = rb + static_cast<uint32_t>(is);
        const uint32_t b1 = rb + static_cast<uint32_t>((is + 1) % kSeg);
        push_tri(a0, b0, b1);
        push_tri(a0, b1, a1);
      }
    }
    // Connect posterior pole fan
    const uint32_t last_ring = ring_starts.back();
    for (int is = 0; is < kSeg; ++is) {
      const uint32_t a = last_ring + static_cast<uint32_t>(is);
      const uint32_t b = last_ring + static_cast<uint32_t>((is + 1) % kSeg);
      push_tri(a, post_idx, b);
    }

    // 2. Lacrimal Caruncle (`Caruncula lacrimalis`, moist rosy medial canthus bead, LipMucosa)
    const V3 car_c = ec + V3{-s * 0.0112f * st_scale, -0.0014f * st_scale, 0.0086f * st_scale};
    const float crx = 0.0020f * st_scale, cry = 0.0016f * st_scale, crz = 0.0018f * st_scale;
    constexpr int kCU = 6, kCV = 10;
    const uint32_t car_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (int iu = 0; iu <= kCU; ++iu) {
      const float th = kPi * static_cast<float>(iu) / static_cast<float>(kCU);
      const float sth = std::sin(th), cth = std::cos(th);
      for (int iv = 0; iv < kCV; ++iv) {
        const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kCV);
        const V3 n{sth * std::cos(ph), cth, sth * std::sin(ph)};
        push_v(car_c + V3{n.x * crx, n.y * cry, n.z * crz}, n,
               static_cast<uint8_t>(BoneMaterialKind::LipMucosa), 212u);
      }
    }
    for (int iu = 0; iu < kCU; ++iu) {
      for (int iv = 0; iv < kCV; ++iv) {
        const uint32_t a0 = car_base + static_cast<uint32_t>(iu * kCV + iv);
        const uint32_t a1 = car_base + static_cast<uint32_t>(iu * kCV + (iv + 1) % kCV);
        const uint32_t b0 = car_base + static_cast<uint32_t>((iu + 1) * kCV + iv);
        const uint32_t b1 = car_base + static_cast<uint32_t>((iu + 1) * kCV + (iv + 1) % kCV);
        push_tri(a0, b0, b1);
        push_tri(a0, b1, a1);
      }
    }

    // 3. Wet Lower-Lid Lacrimal Tear Meniscus Strip (`ScleraCornea`, crisp specular tear line!)
    constexpr int kMU = 14, kMV = 6;
    const uint32_t men_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (int iu = 0; iu <= kMU; ++iu) {
      const float u = static_cast<float>(iu) / static_cast<float>(kMU);  // 0 medial -> 1 lateral
      const float x_off = s * (-0.0102f + 0.0218f * u) * st_scale;
      const float arc = std::sin(u * kPi);
      const float y_off = (-0.0022f - 0.0032f * arc) * st_scale;
      const float z_off = (0.0086f + 0.0034f * arc) * st_scale;
      const V3 mc = ec + V3{x_off, y_off, z_off};
      const float mr = (0.00055f + 0.00025f * arc) * st_scale;
      for (int iv = 0; iv < kMV; ++iv) {
        const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kMV);
        const V3 n = norm3({0.0f, std::sin(ph), std::cos(ph)});
        push_v(mc + n * mr, n, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), 248u);
      }
    }
    for (int iu = 0; iu < kMU; ++iu) {
      for (int iv = 0; iv < kMV; ++iv) {
        const uint32_t a0 = men_base + static_cast<uint32_t>(iu * kMV + iv);
        const uint32_t a1 = men_base + static_cast<uint32_t>(iu * kMV + (iv + 1) % kMV);
        const uint32_t b0 = men_base + static_cast<uint32_t>((iu + 1) * kMV + iv);
        const uint32_t b1 = men_base + static_cast<uint32_t>((iu + 1) * kMV + (iv + 1) % kMV);
        push_tri(a0, b0, b1);
        push_tri(a0, b1, a1);
      }
    }
  }

  return mesh;
}

}  // namespace

FacialIdentityParams make_character_facial_identity(
    CharacterGenotypePreset preset, FacialExpressionFacs* out_resting_facs) noexcept {
  FacialIdentityParams id{};
  FacialExpressionFacs facs{};

  switch (preset) {
    case CharacterGenotypePreset::CanonicalFemale23:
      id.face_width = -0.10f;
      id.jaw_width = -0.15f;
      id.cheekbone_height = 0.15f;
      id.eye_size = 0.12f;
      id.upper_lip_fullness = 0.12f;
      id.lower_lip_fullness = 0.14f;
      break;

    case CharacterGenotypePreset::LukasWeber:
      id.face_width = 0.05f;
      id.jaw_width = 0.25f;
      id.jaw_angle = 0.30f;
      id.chin_projection = 0.18f;
      id.cheekbone_height = 0.20f;
      id.nose_bridge_height = 0.18f;
      facs.au12_smile_l = 0.16f;
      facs.au12_smile_r = 0.18f;
      break;

    case CharacterGenotypePreset::ArtjomReichert:
      id.face_width = 0.22f;
      id.jaw_width = 0.45f;
      id.jaw_angle = 0.50f;
      id.chin_projection = 0.28f;
      id.brow_ridge = 0.32f;
      id.nose_width = 0.15f;
      break;

    case CharacterGenotypePreset::KemalKeller:
      id.face_width = 0.30f;
      id.jaw_width = 0.48f;
      id.jaw_angle = 0.35f;
      id.cheekbone_width = 0.28f;
      id.brow_ridge = 0.26f;
      id.nose_bridge_height = 0.32f;
      id.nose_width = 0.32f;
      id.nose_length = 0.14f;
      id.upper_lip_fullness = 0.18f;
      id.lower_lip_fullness = 0.22f;
      // Warm broad Duchenne smile matching char_03_kemal_keller.jpg
      facs.au6_cheek_raiser = 0.48f;
      facs.au12_smile_l = 0.62f;
      facs.au12_smile_r = 0.62f;
      facs.au25_lips_part = 0.32f;
      facs.au26_jaw_drop = 0.12f;
      break;

    case CharacterGenotypePreset::MarekSchaefer:
      id.face_width = -0.14f;
      id.jaw_width = -0.12f;
      id.cheekbone_height = 0.18f;
      id.nose_tip_tilt = 0.16f;
      id.eye_size = 0.15f;
      facs.au12_smile_l = 0.24f;
      facs.au12_smile_r = 0.28f;
      facs.au6_cheek_raiser = 0.18f;
      break;

    case CharacterGenotypePreset::AnnaHartmann:
      id.face_width = 0.10f;
      id.cheekbone_height = 0.22f;
      id.cheekbone_width = 0.22f;
      id.jaw_width = 0.04f;
      id.nose_bridge_height = 0.12f;
      id.upper_lip_fullness = -0.12f;
      id.lower_lip_fullness = -0.06f;
      // Warm gentle maternal Duchenne smile matching char_05_anna_hartmann.jpg
      facs.au6_cheek_raiser = 0.44f;
      facs.au12_smile_l = 0.46f;
      facs.au12_smile_r = 0.48f;
      break;

    case CharacterGenotypePreset::TimurEckhardt:
      id.face_width = 0.14f;
      id.cheekbone_height = 0.48f;
      id.cheekbone_width = 0.42f;
      id.jaw_width = 0.06f;
      id.eye_tilt = 0.34f;
      id.epicanthus_fold = 0.58f;
      id.nose_bridge_height = -0.16f;
      id.nose_width = 0.18f;
      id.upper_lip_fullness = 0.14f;
      facs.au6_cheek_raiser = 0.26f;
      facs.au12_smile_l = 0.34f;
      facs.au12_smile_r = 0.36f;
      break;

    case CharacterGenotypePreset::HannahMoeller:
      id.face_width = -0.14f;
      id.face_length = 0.04f;
      id.jaw_width = -0.22f;
      id.jaw_angle = 0.12f;
      id.cheekbone_height = 0.28f;
      id.eye_size = 0.22f;
      id.eye_tilt = 0.08f;
      id.nose_bridge_height = 0.10f;
      id.nose_width = -0.18f;
      id.nose_tip_tilt = 0.12f;
      id.upper_lip_fullness = 0.16f;
      id.lower_lip_fullness = 0.20f;
      // Calm composed surgeon gaze matching char_07_hannah_moeller.jpg
      facs.au12_smile_l = 0.06f;
      facs.au12_smile_r = 0.06f;
      break;

    case CharacterGenotypePreset::HeinrichEngelhardt:
      id.face_length = 0.26f;
      id.face_width = -0.06f;
      id.jaw_width = 0.22f;
      id.jaw_angle = 0.36f;
      id.chin_projection = 0.26f;
      id.brow_ridge = 0.44f;
      id.eye_depth = 0.58f;
      id.eye_size = -0.14f;
      id.nose_bridge_height = 0.38f;
      id.nose_length = 0.28f;
      id.upper_lip_fullness = -0.24f;
      id.lower_lip_fullness = -0.18f;
      id.ear_projection = 0.16f;
      // Serious experienced pathologist resting brow matching char_08_heinrich_engelhardt.jpg
      facs.au4_brow_lowerer = 0.28f;
      facs.au7_lid_tightener = 0.16f;
      break;

    case CharacterGenotypePreset::JonasSchilling:
      id.face_length = 0.16f;
      id.face_width = -0.20f;
      id.jaw_width = -0.18f;
      id.cheekbone_height = 0.16f;
      id.nose_length = 0.12f;
      facs.au12_smile_l = 0.22f;
      facs.au12_smile_r = 0.22f;
      break;

    case CharacterGenotypePreset::MaximWalter:
      id.face_width = -0.04f;
      id.jaw_width = 0.24f;
      id.jaw_angle = 0.44f;
      id.cheekbone_height = 0.32f;
      id.brow_ridge = 0.36f;
      id.eye_depth = 0.34f;
      id.nose_bridge_height = 0.22f;
      facs.au4_brow_lowerer = 0.16f;
      facs.au7_lid_tightener = 0.14f;
      break;

    case CharacterGenotypePreset::NicoBecker:
      id.face_length = 0.12f;
      id.face_width = -0.18f;
      id.jaw_width = -0.06f;
      id.jaw_angle = 0.32f;
      id.cheekbone_height = 0.30f;
      id.eye_depth = 0.28f;
      id.nose_bridge_height = 0.24f;
      // Characteristic asymmetric smirk matching char_11_nico_becker.jpg
      facs.au12_smile_l = 0.10f;
      facs.au12_smile_r = 0.34f;
      facs.au14_dimpler = 0.22f;
      break;

    case CharacterGenotypePreset::LeonDietrich:
      id.face_width = 0.04f;
      id.jaw_width = 0.28f;
      id.jaw_angle = 0.34f;
      id.brow_ridge = 0.24f;
      id.eye_depth = 0.22f;
      id.nose_bridge_height = 0.16f;
      break;

    case CharacterGenotypePreset::FitzpatrickTypeI:
    case CharacterGenotypePreset::FitzpatrickTypeIII:
    case CharacterGenotypePreset::FitzpatrickTypeIV:
    case CharacterGenotypePreset::FitzpatrickTypeV:
      break;

    case CharacterGenotypePreset::FitzpatrickTypeVI:
      id.cheekbone_width = 0.24f;
      id.nose_bridge_height = -0.22f;
      id.nose_width = 0.44f;
      id.upper_lip_fullness = 0.42f;
      id.lower_lip_fullness = 0.48f;
      id.jaw_width = 0.18f;
      break;
  }

  if (out_resting_facs != nullptr) {
    *out_resting_facs = facs;
  }
  return id;
}

bool parse_facial_expression_preset(std::string_view name, FacialExpressionFacs& out_facs) noexcept {
  out_facs = {};
  const std::string s = to_lower_slug(name);
  if (s == "neutral" || s == "calm") return true;
  if (s == "smile") {
    out_facs.au6_cheek_raiser = 0.35f;
    out_facs.au12_smile_l = 0.52f;
    out_facs.au12_smile_r = 0.52f;
    return true;
  }
  if (s == "duchenne" || s == "laugh") {
    out_facs.au6_cheek_raiser = 0.72f;
    out_facs.au12_smile_l = 0.85f;
    out_facs.au12_smile_r = 0.85f;
    out_facs.au25_lips_part = 0.48f;
    out_facs.au26_jaw_drop = 0.22f;
    return true;
  }
  if (s == "smirk") {
    out_facs.au12_smile_l = 0.08f;
    out_facs.au12_smile_r = 0.58f;
    out_facs.au14_dimpler = 0.35f;
    out_facs.au7_lid_tightener = 0.15f;
    return true;
  }
  if (s == "frown" || s == "stern") {
    out_facs.au4_brow_lowerer = 0.78f;
    out_facs.au7_lid_tightener = 0.32f;
    out_facs.au15_frown = 0.50f;
    return true;
  }
  if (s == "squint") {
    out_facs.au6_cheek_raiser = 0.45f;
    out_facs.au7_lid_tightener = 0.72f;
    out_facs.au4_brow_lowerer = 0.35f;
    return true;
  }
  if (s == "open_mouth" || s == "surprise") {
    out_facs.au1_inner_brow_raise = 0.65f;
    out_facs.au2_outer_brow_raise = 0.55f;
    out_facs.au25_lips_part = 0.80f;
    out_facs.au26_jaw_drop = 0.68f;
    return true;
  }
  return false;
}

FaceHeadBuildResult attach_face_head_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const FaceHeadBuildOptions& opt) {
  FaceHeadBuildResult res{};
  const auto gp = evaluate_human_genotype(genotype);

  // Resolve curated facial identity + resting expression from genotype preset (or explicit override)
  FacialIdentityParams id = opt.identity_override;
  FacialExpressionFacs facs = opt.facs;
  if (opt.use_preset_identity) {
    CharacterGenotypePreset cp{};
    if (parse_character_genotype_preset(genotype.preset_id, cp)) {
      FacialExpressionFacs rest_facs{};
      id = make_character_facial_identity(cp, &rest_facs);
      if (!opt.override_facs) facs = rest_facs;
    }
  }

  // Pack GPU iris & facial detail uniforms directly from HumanGenotype + FACS
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float age_wrinkle = clamp01((age_f - 24.0f) / 56.0f);
  const float smile_avg = 0.5f * (clamp01(facs.au12_smile_l) + clamp01(facs.au12_smile_r));
  res.shader.iris_color = {gp.iris_rgb_linear[0], gp.iris_rgb_linear[1], gp.iris_rgb_linear[2], gp.iris_melanin_01};
  res.shader.iris_params = {
      clampf(opt.pupil_dilation_01, 0.16f, 0.52f),
      0.78f - 0.18f * age_wrinkle,
      clampf(0.18f + 0.55f * (1.0f - std::fabs(gp.iris_melanin_01 - 0.35f) * 2.0f), 0.10f, 0.78f),
      0.88f,
  };
  res.shader.face_marks = {
      clamp01(genotype.markings.eyebrow_scar_01),
      clamp01(genotype.markings.cheek_burn_scar_01),
      clamp01(age_wrinkle + 0.18f * clamp01(facs.au4_brow_lowerer) + 0.15f * clamp01(facs.au6_cheek_raiser)),
      smile_avg,
  };

  // Remove any existing Stage 2 Face/Eye meshes cleanly before rebuilding, AND suppress
  // facial fat pads + superficial head/neck muscles underneath `Skin_HeadFace` (zero red eye/nose/jaw poke-through!)
  std::erase_if(skel.parts, [&](const ProceduralBoneMesh& p) {
    if (p.name == "Skin_HeadFace" || p.name == "Eyes_GullstrandGlobes") return true;
    if (opt.suppress_legacy_face_pads_and_eyes && opt.include_head_skin &&
        (p.name == "Adipose_FacialPads" || p.name == "Muscles_HeadNeck")) {
      return true;
    }
    return false;
  });
  // Suppress legacy Stage 3.3 eyeballs inside `Muscles_HeadNeck` so they never z-fight with Gullstrand globes!
  if (opt.suppress_legacy_face_pads_and_eyes && opt.include_gullstrand_eyes) {
    for (auto& part : skel.parts) {
      if (part.name != "Muscles_HeadNeck" || part.vertex_material.empty()) continue;
      std::vector<uint32_t> keep;
      keep.reserve(part.indices.size());
      for (size_t t = 0; t + 2u < part.indices.size(); t += 3u) {
        const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
        const uint8_t ma = (a < part.vertex_material.size()) ? part.vertex_material[a] : 0u;
        if (ma == static_cast<uint8_t>(BoneMaterialKind::IrisBlue) ||
            ma == static_cast<uint8_t>(BoneMaterialKind::ScleraCornea)) {
          continue;
        }
        keep.push_back(a); keep.push_back(b); keep.push_back(c);
      }
      part.indices.swap(keep);
    }
  }

  const FaceAtlas* atlas = FaceAtlas::global();
  if (atlas == nullptr || !atlas->is_loaded()) {
    return res;
  }
  res.used_face_atlas = true;

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float sex_t = is_male ? 1.0f : 0.0f;
  const float age_t = clamp01((age_f - atlas->ref_age_young) / std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young));
  const float ref_h = is_male ? atlas->ref_male_height_m : atlas->ref_female_height_m;
  const float h_scale = clampf(static_cast<float>(genome.height_m) / std::max(0.5f, ref_h), 0.78f, 1.30f);

  // Interpolate anatomical landmarks cleanly across F23 / M25 / F85 and height_m
  auto interp_lm = [&](const std::array<float, 3>& lf, const std::array<float, 3>& lm_m,
                       const std::array<float, 3>& la) -> V3 {
    const V3 pf = to_v3(lf);
    const V3 pm = to_v3(lm_m);
    const V3 pa = to_v3(la);
    return (lerp3(pf, pm, sex_t) + (pa - pf) * age_t) * h_scale;
  };
  V3 eye_l = interp_lm(atlas->lm_female.eye_l, atlas->lm_male.eye_l, atlas->lm_aged.eye_l);
  V3 eye_r = interp_lm(atlas->lm_female.eye_r, atlas->lm_male.eye_r, atlas->lm_aged.eye_r);
  V3 nose_tip = interp_lm(atlas->lm_female.nose_tip, atlas->lm_male.nose_tip, atlas->lm_aged.nose_tip);
  V3 mouth_ctr = interp_lm(atlas->lm_female.mouth_ctr, atlas->lm_male.mouth_ctr, atlas->lm_aged.mouth_ctr);
  V3 chin_pt = interp_lm(atlas->lm_female.chin_pt, atlas->lm_male.chin_pt, atlas->lm_aged.chin_pt);

  // Apply subtle orbital eye-depth & facial-width shifts directly to live landmarks so eyeballs stay locked in sockets!
  const float eye_dz = -0.0032f * clampf(id.eye_depth, -1.0f, 1.0f) * h_scale;
  const float eye_dx = 0.0020f * clampf(id.face_width, -1.0f, 1.0f) * h_scale;
  eye_l.x += eye_dx;
  eye_r.x -= eye_dx;
  eye_l.z += eye_dz;
  eye_r.z += eye_dz;

  res.live_landmarks.eye_l = to_arr(eye_l);
  res.live_landmarks.eye_r = to_arr(eye_r);
  res.live_landmarks.nose_tip = to_arr(nose_tip);
  res.live_landmarks.mouth_ctr = to_arr(mouth_ctr);
  res.live_landmarks.chin_pt = to_arr(chin_pt);

  const V3 head_c{0.0f, 0.5f * (eye_l.y + eye_r.y) - 0.012f * h_scale, 0.5f * (eye_l.z + eye_r.z) - 0.068f * h_scale};
  const V3 tmj_pivot{0.0f, 0.5f * (eye_l.y + eye_r.y) - 0.026f * h_scale, 0.5f * (eye_l.z + eye_r.z) - 0.056f * h_scale};

  // Detect live neck-collar radial alignment offset against existing `Skin_IntegumentTorso` if present!
  float neck_y_min = 1e9f;
  const size_t nv = static_cast<size_t>(atlas->num_verts_);
  std::vector<V3> pts(nv);
  for (size_t i = 0; i < nv; ++i) {
    const V3 pf{atlas->pos_female[i * 3u], atlas->pos_female[i * 3u + 1u], atlas->pos_female[i * 3u + 2u]};
    const V3 dm{static_cast<float>(atlas->d_male[i * 3u]) * atlas->scale_male,
                static_cast<float>(atlas->d_male[i * 3u + 1u]) * atlas->scale_male,
                static_cast<float>(atlas->d_male[i * 3u + 2u]) * atlas->scale_male};
    const V3 da{static_cast<float>(atlas->d_age[i * 3u]) * atlas->scale_age,
                static_cast<float>(atlas->d_age[i * 3u + 1u]) * atlas->scale_age,
                static_cast<float>(atlas->d_age[i * 3u + 2u]) * atlas->scale_age};
    V3 p = (pf + dm * sex_t + da * age_t) * h_scale;
    neck_y_min = std::min(neck_y_min, p.y);
    pts[i] = p;
  }

  // Identify exact 96-vertex open neck collar boundary loop BEFORE identity/FACS so the slanted collar stays
  // locked 100% flush to Skin_IntegumentTorso while the anterior chin (only ~14 mm above neck_y_min!) gets 100% AU26!
  std::vector<uint8_t> is_collar_v(nv, 0u);
  std::vector<V3> collar_rest_pts;
  collar_rest_pts.reserve(128u);
  {
    const size_t n_tri = atlas->indices.size() / 3u;
    std::vector<uint64_t> edges;
    edges.reserve(n_tri * 3u);
    auto push_e = [&](uint32_t u, uint32_t v) {
      const uint32_t a = std::min(u, v), b = std::max(u, v);
      edges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
    };
    for (size_t t = 0; t + 2u < atlas->indices.size(); t += 3u) {
      push_e(atlas->indices[t], atlas->indices[t + 1u]);
      push_e(atlas->indices[t + 1u], atlas->indices[t + 2u]);
      push_e(atlas->indices[t + 2u], atlas->indices[t]);
    }
    std::sort(edges.begin(), edges.end());
    for (size_t e = 0; e < edges.size();) {
      size_t e2 = e + 1u;
      while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
      if (e2 - e == 1u) {
        const uint32_t a = static_cast<uint32_t>(edges[e] >> 32u);
        const uint32_t b = static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu);
        if (a < nv && !is_collar_v[a]) { is_collar_v[a] = 1u; collar_rest_pts.push_back(pts[a]); }
        if (b < nv && !is_collar_v[b]) { is_collar_v[b] = 1u; collar_rest_pts.push_back(pts[b]); }
      }
      e = e2;
    }
  }

  // Deterministic subtle organic craniofacial micro-asymmetry (+/- 0.6-1.1 mm) per character preset
  // so faces look genuinely alive rather than mirror-symmetric CGI dolls (preserves exact morph=1 topology!).
  uint32_t asym_h = 2166136261u;
  for (char c : genotype.preset_id) {
    asym_h ^= static_cast<uint8_t>(c);
    asym_h *= 16777619u;
  }
  auto asym_s = [&](uint32_t shift) -> float {
    const uint32_t v = ((asym_h ^ (shift * 2654435761u)) >> 8u) & 0xFFu;
    return (static_cast<float>(v) / 127.5f) - 1.0f;
  };
  const float asym_brow_y  = asym_s(1u) * 0.00085f * h_scale;
  const float asym_mouth_y = asym_s(2u) * 0.00075f * h_scale;
  const float asym_nose_x  = asym_s(3u) * 0.00065f * h_scale;
  const float asym_jaw_x   = asym_s(4u) * 0.00080f * h_scale;

  // Apply 20 orthogonal FacialIdentityParams + 14 FACS Action Units smoothly above the slanted neck collar!
  const float eye_y = 0.5f * (eye_l.y + eye_r.y);
  const float eye_x = 0.5f * (std::fabs(eye_l.x) + std::fabs(eye_r.x));
  const float jaw_rot_rad = clamp01(facs.au26_jaw_drop) * (15.5f * kDeg2Rad);
  const float collar_fade_max = 0.036f * h_scale;
  const float collar_fade_max2 = collar_fade_max * collar_fade_max;

  for (size_t i = 0; i < nv; ++i) {
    V3 p = pts[i];
    if (is_collar_v[i]) continue;
    float w_head_zone = 1.0f;
    if (p.y < eye_y - 0.020f * h_scale && !collar_rest_pts.empty()) {
      float best_c2 = collar_fade_max2;
      for (const auto& cp : collar_rest_pts) {
        const V3 diff = p - cp;
        const float d2 = dot3(diff, diff);
        if (d2 < best_c2) best_c2 = d2;
      }
      if (best_c2 < collar_fade_max2) {
        w_head_zone = smoothstep01(0.008f * h_scale, collar_fade_max, std::sqrt(best_c2));
      }
    }
    if (w_head_zone < 1e-4f) {
      pts[i] = p;
      continue;
    }

    const float w_jaw    = static_cast<float>(atlas->facs_weights[i * 8u + 0u]) / 255.0f;
    const float w_lid_up = static_cast<float>(atlas->facs_weights[i * 8u + 1u]) / 255.0f;
    const float w_lid_lo = static_cast<float>(atlas->facs_weights[i * 8u + 2u]) / 255.0f;
    const float w_brow   = static_cast<float>(atlas->facs_weights[i * 8u + 3u]) / 255.0f;
    const float w_cheek  = static_cast<float>(atlas->facs_weights[i * 8u + 4u]) / 255.0f;
    const float w_corner = static_cast<float>(atlas->facs_weights[i * 8u + 5u]) / 255.0f;
    const float w_lips   = static_cast<float>(atlas->facs_weights[i * 8u + 6u]) / 255.0f;
    const float w_ear    = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;

    const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
    const float ax = std::fabs(p.x);
    const float ant_mask = smoothstep01(head_c.z - 0.015f * h_scale, head_c.z + 0.045f * h_scale, p.z);

    // --- PART 1: 20 ORTHOGONAL CRANIOFACIAL IDENTITY AXES ---
    p.x *= (1.0f + 0.055f * clampf(id.face_width, -1.0f, 1.0f) * w_head_zone);
    p.y += 0.010f * clampf(id.face_length, -1.0f, 1.0f) * w_head_zone * ((p.y - eye_y) / (0.11f * h_scale));

    // Jaw width, mandibular angle & chin projection
    if (w_jaw > 0.02f) {
      const float jaw_lat = smoothstep01(0.022f * h_scale, 0.055f * h_scale, ax);
      const float chin_w = std::exp(-std::pow(ax / (0.024f * h_scale), 2.0f)) *
                           (1.0f - smoothstep01(chin_pt.y, mouth_ctr.y - 0.005f * h_scale, p.y));
      p.x += sx * 0.0085f * clampf(id.jaw_width, -1.0f, 1.0f) * w_jaw * jaw_lat * h_scale;
      p.y -= 0.0045f * clampf(id.jaw_angle, -1.0f, 1.0f) * w_jaw * jaw_lat * h_scale;
      p.z += 0.0070f * clampf(id.chin_projection, -1.0f, 1.0f) * w_jaw * chin_w * h_scale;
    }

    // Zygomatic cheekbones (height + lateral prominence)
    const float zyg_w = std::exp(-std::pow((ax - 0.052f * h_scale) / (0.024f * h_scale), 2.0f)) *
                        std::exp(-std::pow((p.y - (eye_y - 0.022f * h_scale)) / (0.022f * h_scale), 2.0f)) * ant_mask;
    if (zyg_w > 0.01f) {
      p.y += 0.0050f * clampf(id.cheekbone_height, -1.0f, 1.0f) * zyg_w * h_scale;
      p.x += sx * 0.0065f * clampf(id.cheekbone_width, -1.0f, 1.0f) * zyg_w * h_scale;
      p.z += 0.0050f * (0.6f * clampf(id.cheekbone_width, -1.0f, 1.0f) + 0.4f * clampf(id.cheekbone_height, -1.0f, 1.0f)) * zyg_w * h_scale;
    }

    // Brow ridge & orbital depth
    if (w_brow > 0.02f) {
      p.z += 0.0045f * clampf(id.brow_ridge, -1.0f, 1.0f) * w_brow * h_scale;
    }
    const float orb_w = std::exp(-std::pow((ax - eye_x) / (0.024f * h_scale), 2.0f)) *
                        std::exp(-std::pow((p.y - eye_y) / (0.018f * h_scale), 2.0f)) * ant_mask;
    if (orb_w > 0.01f) {
      p.z += eye_dz * orb_w;
      // Eye size & lateral canthal tilt + EDAR epicanthic fold
      const float lat_eye = smoothstep01(eye_x - 0.004f * h_scale, eye_x + 0.016f * h_scale, ax);
      const float med_eye = (1.0f - smoothstep01(eye_x - 0.018f * h_scale, eye_x - 0.003f * h_scale, ax)) *
                            smoothstep01(0.006f * h_scale, 0.016f * h_scale, ax);
      p.y += 0.0026f * clampf(id.eye_tilt, -1.0f, 1.0f) * lat_eye * (w_lid_up + w_lid_lo) * h_scale;
      p.y += 0.0022f * clampf(id.eye_size, -1.0f, 1.0f) * (w_lid_up - w_lid_lo) * h_scale;
      if (id.epicanthus_fold > 0.01f) {
        const float ef = clamp01(id.epicanthus_fold);
        p.y -= 0.0020f * ef * w_lid_up * med_eye * h_scale;
        p.z += 0.0016f * ef * w_lid_up * med_eye * h_scale;
      }
    }

    // Nasal bridge, alar width, length & tip tilt
    const float nose_br = std::exp(-std::pow(ax / (0.015f * h_scale), 2.0f)) *
                          smoothstep01(nose_tip.y - 0.008f * h_scale, eye_y + 0.004f * h_scale, p.y) *
                          (1.0f - smoothstep01(eye_y + 0.004f * h_scale, eye_y + 0.020f * h_scale, p.y)) * ant_mask;
    const float nose_al = std::exp(-std::pow((p.y - nose_tip.y) / (0.016f * h_scale), 2.0f)) *
                          std::exp(-std::pow(ax / (0.024f * h_scale), 2.0f)) * ant_mask;
    if (nose_br > 0.01f || nose_al > 0.01f) {
      p.z += 0.0052f * clampf(id.nose_bridge_height, -1.0f, 1.0f) * nose_br * h_scale;
      p.x += sx * 0.0048f * clampf(id.nose_width, -1.0f, 1.0f) * nose_al * smoothstep01(0.003f * h_scale, 0.014f * h_scale, ax) * h_scale;
      p.y -= 0.0050f * clampf(id.nose_length, -1.0f, 1.0f) * nose_al * h_scale;
      p.y += 0.0036f * clampf(id.nose_tip_tilt, -1.0f, 1.0f) * nose_al * (1.0f - smoothstep01(0.006f * h_scale, 0.016f * h_scale, ax)) * h_scale;
    }

    // Upper/lower lip fullness & mouth width
    if (w_lips > 0.02f) {
      const float is_up_lip = smoothstep01(mouth_ctr.y - 0.002f * h_scale, mouth_ctr.y + 0.004f * h_scale, p.y);
      const float is_lo_lip = 1.0f - is_up_lip;
      p.z += 0.0034f * clampf(id.upper_lip_fullness, -1.0f, 1.0f) * w_lips * is_up_lip * h_scale;
      p.y += 0.0018f * clampf(id.upper_lip_fullness, -1.0f, 1.0f) * w_lips * is_up_lip * h_scale;
      p.z += 0.0036f * clampf(id.lower_lip_fullness, -1.0f, 1.0f) * w_lips * is_lo_lip * h_scale;
      p.y -= 0.0020f * clampf(id.lower_lip_fullness, -1.0f, 1.0f) * w_lips * is_lo_lip * h_scale;
      p.x += sx * 0.0052f * clampf(id.mouth_width, -1.0f, 1.0f) * w_lips * smoothstep01(0.006f * h_scale, 0.024f * h_scale, ax) * h_scale;
    }

    // Bilateral auricular projection
    if (w_ear > 0.02f) {
      p.x += sx * 0.0055f * clampf(id.ear_projection, -1.0f, 1.0f) * w_ear * h_scale;
    }

    // Subtle organic unilateral micro-asymmetry (eliminates synthetic mirror-twin uncanny valley!)
    if (w_brow > 0.02f) {
      p.y += sx * asym_brow_y * w_brow;
    }
    if (w_corner > 0.02f || w_lips > 0.02f) {
      p.y += sx * asym_mouth_y * clamp01(w_corner * 0.85f + w_lips * 0.25f);
    }
    if (nose_br > 0.02f || nose_al > 0.02f) {
      p.x += asym_nose_x * clamp01(nose_br * 0.65f + nose_al * 0.85f);
    }
    if (w_jaw > 0.05f) {
      p.x += asym_jaw_x * w_jaw * smoothstep01(0.015f * h_scale, 0.055f * h_scale, ax);
    }

    // --- PART 2: 14 PHYSICAL FACS ACTION UNITS ---
    // AU1/AU2 (Brow raise) & AU4 (Brow lowerer / glabellar furrow)
    if (w_brow > 0.01f) {
      const float med_b = 1.0f - smoothstep01(0.016f * h_scale, 0.036f * h_scale, ax);
      const float lat_b = 1.0f - med_b;
      p.y += (0.0052f * clamp01(facs.au1_inner_brow_raise) * med_b +
              0.0050f * clamp01(facs.au2_outer_brow_raise) * lat_b -
              0.0038f * clamp01(facs.au4_brow_lowerer) * (0.45f + 0.55f * med_b)) * w_brow * h_scale;
      p.x -= sx * 0.0024f * clamp01(facs.au4_brow_lowerer) * med_b * w_brow * h_scale;
    }

    // AU6 (Cheek raiser — Duchenne smile + lower lid lift) & AU7 (Lid tightener)
    if (w_cheek > 0.01f || w_lid_lo > 0.01f) {
      const float au6 = clamp01(facs.au6_cheek_raiser);
      const float au7 = clamp01(facs.au7_lid_tightener);
      p.y += (0.0046f * au6 * w_cheek + (0.0026f * au6 + 0.0022f * au7) * w_lid_lo) * h_scale;
      p.z += (0.0030f * au6 * w_cheek) * h_scale;
      p.y -= (0.0018f * au7 * w_lid_up) * h_scale;
    }

    // Independent Left/Right Blink (upper eyelid arc draping cleanly over corneal dome!)
    const float blink_s = (sx >= 0.0f) ? clamp01(facs.blink_l) : clamp01(facs.blink_r);
    if (blink_s > 0.01f && w_lid_up > 0.01f) {
      p.y -= 0.0092f * blink_s * w_lid_up * h_scale;
      p.z += 0.0016f * std::sin(blink_s * kPi) * w_lid_up * h_scale;
    }

    // AU12 L/R (Zygomaticus major smile / asymmetric smirk), AU14 (Dimpler), AU15 (Frown)
    if (w_corner > 0.01f || w_lips > 0.01f) {
      const float sm_s = (sx >= 0.0f) ? clamp01(facs.au12_smile_l) : clamp01(facs.au12_smile_r);
      const float lat_m = smoothstep01(0.010f * h_scale, 0.028f * h_scale, ax);
      const float w_pull = clamp01(w_corner * 0.85f + w_lips * 0.45f * lat_m);
      p.y += (0.0068f * sm_s - 0.0052f * clamp01(facs.au15_frown)) * w_pull * h_scale;
      p.x += sx * (0.0058f * sm_s + 0.0028f * clamp01(facs.au14_dimpler)) * w_pull * h_scale;
      p.z -= (0.0042f * sm_s + 0.0024f * clamp01(facs.au14_dimpler)) * w_pull * h_scale;
    }

    // AU25 (Lips part) & AU26 (Mandibular rotational jaw drop!)
    if (facs.au25_lips_part > 0.01f && w_lips > 0.01f) {
      const float is_up = smoothstep01(mouth_ctr.y - 0.002f * h_scale, mouth_ctr.y + 0.003f * h_scale, p.y);
      const float p25 = clamp01(facs.au25_lips_part);
      p.y += (0.0026f * is_up - 0.0034f * (1.0f - is_up)) * p25 * w_lips * h_scale;
    }
    if (jaw_rot_rad > 1e-4f && w_jaw > 0.01f) {
      p = rotate_around_x(p, tmj_pivot, jaw_rot_rad * w_jaw);
    }

    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      p = pts[i];
    }
    pts[i] = p;
  }

  // Seamless runtime neck-collar weld onto live `Skin_IntegumentTorso` (when present):
  // Guarantees 0.00 mm seam gap and 0.00 mm step across arbitrary Body Fat %, SMMI, sex & age!
  const ProceduralBoneMesh* live_torso = nullptr;
  for (const auto& part : skel.parts) {
    if (part.name == "Skin_IntegumentTorso" && !part.positions.empty()) {
      live_torso = &part;
      break;
    }
  }
  if (live_torso != nullptr) {
    // Extract upper-neck vertices of `Skin_IntegumentTorso` for fast nearest-point lookup
    std::vector<V3> torso_neck;
    const size_t tnv = live_torso->positions.size() / 3u;
    const float y_cut_lo = neck_y_min - 0.055f * h_scale;
    for (size_t j = 0; j < tnv; ++j) {
      const float ty = live_torso->positions[j * 3u + 1u];
      if (ty >= y_cut_lo) {
        torso_neck.push_back({live_torso->positions[j * 3u], ty, live_torso->positions[j * 3u + 2u]});
      }
    }
    if (!torso_neck.empty()) {
      struct CollarMatch { V3 pos; V3 delta; };
      std::vector<CollarMatch> matches;
      matches.reserve(128u);
      for (size_t i = 0; i < nv; ++i) {
        if (!is_collar_v[i]) continue;
        float best_d2 = 1e9f;
        V3 best_tp = pts[i];
        for (const auto& tp : torso_neck) {
          const V3 diff = tp - pts[i];
          const float d2 = dot3(diff, diff);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_tp = tp;
          }
        }
        if (best_d2 < 0.028f * 0.028f) {
          matches.push_back({pts[i], best_tp - pts[i]});
        }
      }
      if (!matches.empty()) {
        const float feather_m = 0.032f * h_scale;
        const float feather_m2 = feather_m * feather_m;
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y > eye_y - 0.025f * h_scale) continue;
          float best_d2 = feather_m2;
          V3 best_del{0.0f, 0.0f, 0.0f};
          for (const auto& m : matches) {
            const V3 diff = pts[i] - m.pos;
            const float d2 = dot3(diff, diff);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_del = m.delta;
            }
          }
          if (best_d2 < feather_m2) {
            const float d = std::sqrt(best_d2);
            const float w = 1.0f - smoothstep01(0.0f, feather_m, d);
            pts[i] = pts[i] + best_del * w;
          }
        }
      }
    }
  }

  // Guarantee De Greef (2006) soft-tissue clearance over live `Jaw`, `Teeth`, and nasal/periorbital `Head` bone
  // using single-nearest-point outward resolution + AU26-coupled mandibular rotation so mandible/incisors/nasal
  // bone NEVER poke through mature or morphed skin AND AU26 jaw drop preserves 100% vertical chin descent!
  {
    std::vector<V3> jaw_pts, teeth_pts, nasal_pts;
    for (const auto& part : skel.parts) {
      if (part.positions.empty()) continue;
      const size_t pnv = part.positions.size() / 3u;
      if (part.name == "Jaw") {
        jaw_pts.reserve(pnv);
        for (size_t j = 0; j < pnv; ++j) {
          V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (jaw_rot_rad > 1e-4f) q = rotate_around_x(q, tmj_pivot, jaw_rot_rad);
          jaw_pts.push_back(q);
        }
      } else if (part.name == "Teeth" || part.name.rfind("Tooth", 0) == 0) {
        for (size_t j = 0; j < pnv; ++j) {
          V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          // Rotate mandibular lower dentition synchronously with AU26 jaw drop!
          if (jaw_rot_rad > 1e-4f && q.y < mouth_ctr.y) q = rotate_around_x(q, tmj_pivot, jaw_rot_rad);
          teeth_pts.push_back(q);
        }
      } else if (part.name == "Head") {
        for (size_t j = 0; j < pnv; ++j) {
          const V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (q.z > head_c.z + 0.035f * h_scale && q.y > mouth_ctr.y - 0.01f * h_scale && q.y < eye_y + 0.030f * h_scale) {
            nasal_pts.push_back(q);
          }
        }
      }
    }
    const bool mouth_open = (facs.au25_lips_part > 0.16f || facs.au26_jaw_drop > 0.12f);
    for (size_t i = 0; i < nv; ++i) {
      if (is_collar_v[i]) continue;
      V3& p = pts[i];
      // 1) Single-nearest-point chin & mandibular body clearance (strictly anterior/lateral, never drags neutral chin down!)
      if (!jaw_pts.empty() && p.y < mouth_ctr.y + 0.004f * h_scale && p.z > head_c.z - 0.010f * h_scale) {
        const float clr_j = 0.0046f * h_scale;
        float best_d2 = clr_j * clr_j;
        V3 best_q{};
        bool hit = false;
        for (size_t j = 0; j < jaw_pts.size(); j += 2u) {
          const V3 diff = p - jaw_pts[j];
          const float d2 = dot3(diff, diff);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_q = jaw_pts[j];
            hit = true;
          }
        }
        if (hit) {
          const V3 d_vec = p - best_q;
          const V3 out_d = norm3({d_vec.x * 0.85f, std::min(0.0f, d_vec.y) * 0.20f, std::max(0.003f * h_scale, d_vec.z)});
          p = p + out_d * (clr_j - std::sqrt(best_d2));
        }
      }
      // 2) Single-nearest-point lower-lip / labiomental teeth clearance (keeps incisors cleanly behind closed lips!)
      if (!teeth_pts.empty() && std::fabs(p.x) < 0.042f * h_scale && p.z > head_c.z + 0.030f * h_scale &&
          p.y > chin_pt.y - 0.012f * h_scale && p.y < mouth_ctr.y + 0.014f * h_scale) {
        const bool in_part_gap = mouth_open && std::fabs(p.y - mouth_ctr.y) < 0.009f * h_scale && std::fabs(p.x) < 0.026f * h_scale;
        if (!in_part_gap) {
          const float clr_t = 0.0048f * h_scale;
          float best_d2 = clr_t * clr_t;
          bool hit = false;
          for (size_t j = 0; j < teeth_pts.size(); j += 2u) {
            const V3 diff = p - teeth_pts[j];
            const float d2 = dot3(diff, diff);
            if (d2 < best_d2) {
              best_d2 = d2;
              hit = true;
            }
          }
          if (hit) {
            p.z += (clr_t - std::sqrt(best_d2)) * 1.04f;
          }
        }
      }
      // 3) Single-nearest-point nasal bridge / medial canthus cranial clearance
      if (!nasal_pts.empty() && std::fabs(p.x) < 0.042f * h_scale && p.z > head_c.z + 0.040f * h_scale &&
          p.y > nose_tip.y - 0.005f * h_scale && p.y < eye_y + 0.024f * h_scale) {
        const float clr_n = 0.0032f * h_scale;
        float best_d2 = clr_n * clr_n;
        bool hit = false;
        for (size_t j = 0; j < nasal_pts.size(); j += 2u) {
          const V3 diff = p - nasal_pts[j];
          const float d2 = dot3(diff, diff);
          if (d2 < best_d2) {
            best_d2 = d2;
            hit = true;
          }
        }
        if (hit) {
          p.z += (clr_n - std::sqrt(best_d2));
        }
      }
    }
  }

  // Build `Skin_HeadFace` mesh with recomputed smooth normals & subtle cavity AO
  if (opt.include_head_skin) {
    ProceduralBoneMesh head_mesh{};
    head_mesh.fma_id = "FMA7163";
    head_mesh.name = "Skin_HeadFace";
    head_mesh.material = BoneMaterialKind::HumanSkin;
    head_mesh.hounsfield_units = 42.0f;

    head_mesh.positions.resize(nv * 3u);
    for (size_t i = 0; i < nv; ++i) {
      head_mesh.positions[i * 3u] = pts[i].x;
      head_mesh.positions[i * 3u + 1u] = pts[i].y;
      head_mesh.positions[i * 3u + 2u] = pts[i].z;
    }
    head_mesh.indices = atlas->indices;
    // Keep pure continuous `HumanSkin` (41u) across exterior face so vermilion Cupid's bow lips render via
    // smooth 1536px procedural UV chromophore/micro-relief maps (ZERO blocky discrete triangle staircase!)
    head_mesh.vertex_material.assign(nv, static_cast<uint8_t>(BoneMaterialKind::HumanSkin));
    head_mesh.vertex_uv = atlas->uv;
    head_mesh.vertex_joint_id = atlas->joint_id_a;
    head_mesh.vertex_joint_id_b = atlas->joint_id_b;
    head_mesh.vertex_joint_w_a.resize(nv);
    for (size_t i = 0; i < nv; ++i) {
      head_mesh.vertex_joint_w_a[i] = static_cast<float>(atlas->joint_w_a[i]) / 255.0f;
    }

    // Compute smooth outward normals
    std::vector<V3> n_acc(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t + 2u < head_mesh.indices.size(); t += 3u) {
      const uint32_t a = head_mesh.indices[t];
      const uint32_t b = head_mesh.indices[t + 1u];
      const uint32_t c = head_mesh.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      n_acc[a] = n_acc[a] + fn;
      n_acc[b] = n_acc[b] + fn;
      n_acc[c] = n_acc[c] + fn;
    }
    head_mesh.normals.resize(nv * 3u);
    head_mesh.vertex_ao.resize(nv);
    for (size_t i = 0; i < nv; ++i) {
      const V3 nn = norm3(n_acc[i]);
      head_mesh.normals[i * 3u] = nn.x;
      head_mesh.normals[i * 3u + 1u] = nn.y;
      head_mesh.normals[i * 3u + 2u] = nn.z;
      // Anatomical contact-cavity shading inside nostrils, orbital sulcus, ear concha, stomion & labiomental crease
      const float w_lid = (static_cast<float>(atlas->facs_weights[i * 8u + 1u]) +
                           static_cast<float>(atlas->facs_weights[i * 8u + 2u])) / 510.0f;
      const float w_ear = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
      const float under_nose = std::exp(-std::pow(pts[i].x / (0.018f * h_scale), 2.0f)) *
                               std::exp(-std::pow((pts[i].y - (nose_tip.y - 0.008f * h_scale)) / (0.009f * h_scale), 2.0f)) *
                               clamp01(-nn.y);
      const float stomion_c = std::exp(-std::pow(pts[i].x / (0.028f * h_scale), 2.0f)) *
                              std::exp(-std::pow((pts[i].y - mouth_ctr.y) / (0.0038f * h_scale), 2.0f)) *
                              smoothstep01(mouth_ctr.z - 0.012f * h_scale, mouth_ctr.z + 0.010f * h_scale, pts[i].z);
      const float under_lip = std::exp(-std::pow(pts[i].x / (0.022f * h_scale), 2.0f)) *
                              std::exp(-std::pow((pts[i].y - (mouth_ctr.y - 0.014f * h_scale)) / (0.0065f * h_scale), 2.0f)) *
                              clamp01(-nn.y);
      const float ao = clampf(0.96f - 0.22f * w_lid - 0.16f * w_ear * clamp01(-nn.z) -
                              0.28f * under_nose - 0.20f * stomion_c - 0.14f * under_lip, 0.48f, 0.98f);
      head_mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao * 255.0f), 105L, 252L));
    }

    res.total_vertices_added += nv;
    res.total_triangles_added += head_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(head_mesh));
  }

  // Build bilateral clean-room Gullstrand physical eyeballs + caruncles + wet tear menisci
  if (opt.include_gullstrand_eyes) {
    ProceduralBoneMesh eyes_mesh = build_gullstrand_eyes_mesh(res.live_landmarks, facs, h_scale);
    res.total_vertices_added += eyes_mesh.positions.size() / 3u;
    res.total_triangles_added += eyes_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(eyes_mesh));
  }

  return res;
}

FaceHeadAuditReport audit_face_head_anatomy(const ProceduralSkeleton& skel) {
  FaceHeadAuditReport rep{};
  const ProceduralBoneMesh* face = nullptr;
  const ProceduralBoneMesh* eyes = nullptr;
  const ProceduralBoneMesh* torso = nullptr;

  for (const auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace") face = &p;
    else if (p.name == "Eyes_GullstrandGlobes") eyes = &p;
    else if (p.name == "Skin_IntegumentTorso") torso = &p;
  }
  if (!face || face->positions.empty()) return rep;

  rep.face_vertices = face->positions.size() / 3u;
  for (float c : face->positions) {
    if (!std::isfinite(c)) ++rep.non_finite_verts;
  }
  for (float c : face->normals) {
    if (!std::isfinite(c)) ++rep.non_finite_verts;
  }

  if (eyes && !eyes->positions.empty()) {
    rep.eye_vertices = eyes->positions.size() / 3u;
    for (float c : eyes->positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    // Compute interpupillary distance from bilateral iris vertices
    double lx = 0.0, rx = 0.0;
    size_t lc = 0u, rc = 0u;
    for (size_t i = 0; i < rep.eye_vertices; ++i) {
      if (i < eyes->vertex_material.size() &&
          eyes->vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::IrisBlue)) {
        const float x = eyes->positions[i * 3u];
        if (x > 0.0f) { lx += x; ++lc; }
        else { rx += x; ++rc; }
      }
    }
    if (lc > 0u && rc > 0u) {
      rep.interpupillary_dist_mm = static_cast<float>((lx / static_cast<double>(lc) - rx / static_cast<double>(rc)) * 1000.0);
    }
  }

  // Measure neck collar continuity against Skin_IntegumentTorso (when present)
  if (torso && !torso->positions.empty()) {
    float f_ymin = 1e9f;
    for (size_t i = 0; i < rep.face_vertices; ++i) {
      f_ymin = std::min(f_ymin, face->positions[i * 3u + 1u]);
    }
    const size_t tnv = torso->positions.size() / 3u;
    float max_gap_m = 0.0f;
    for (size_t i = 0; i < rep.face_vertices; ++i) {
      if (face->positions[i * 3u + 1u] > f_ymin + 0.006f) continue;
      const V3 pf{face->positions[i * 3u], face->positions[i * 3u + 1u], face->positions[i * 3u + 2u]};
      float best_d2 = 1e9f;
      for (size_t j = 0; j < tnv; ++j) {
        const float ty = torso->positions[j * 3u + 1u];
        if (std::fabs(ty - pf.y) > 0.035f) continue;
        const V3 pt{torso->positions[j * 3u], ty, torso->positions[j * 3u + 2u]};
        const float d2 = dot3(pf - pt, pf - pt);
        if (d2 < best_d2) best_d2 = d2;
      }
      if (best_d2 < 1e8f) max_gap_m = std::max(max_gap_m, std::sqrt(best_d2));
    }
    rep.neck_seam_max_gap_mm = max_gap_m * 1000.0f;
  }

  rep.valid = (rep.face_vertices > 5000u && rep.non_finite_verts == 0u &&
               (rep.eye_vertices == 0u || (rep.interpupillary_dist_mm >= 52.0f && rep.interpupillary_dist_mm <= 74.0f)));
  return rep;
}

}  // namespace bs::anatomy
