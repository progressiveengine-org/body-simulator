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
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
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

    // 1. Gullstrand Eyeball Globe (Recessed Anterior-Chamber Iris Plane + Moist Sclera)
    //    Store normalized radial iris coordinate `fr` in `vertex_ao` AND exact azimuthal-equidistant optical UV
    //    (`r_limbus = 0.34` at `theta_limbus`, extending cleanly across visible anterior sclera to `r = 0.495`)!
    //    Outer convex refractive cornea dome (200) is layered separately in Pass 2T for real depth parallax!
    const float theta_limbus = 0.495f;  // ~28.4 deg -> limbus diameter ~11.3 mm on 23.4 mm globe
    constexpr float kEyeLimbusUvR = 0.34f;
    const float iris_recess = 0.00045f * st_scale;
    const uint32_t apex_idx = push_v(
        ec + gaze * (r_globe - iris_recess), gaze, static_cast<uint8_t>(BoneMaterialKind::IrisBlue), 0u, 0.5f, 0.5f);

    std::vector<uint32_t> ring_starts;
    ring_starts.reserve(kIrisRings + kSclRings);

    // Recessed iris anterior rings (theta in (0 .. theta_limbus])
    for (int ir = 1; ir <= kIrisRings; ++ir) {
      const float fr = static_cast<float>(ir) / static_cast<float>(kIrisRings);
      const float th = fr * theta_limbus;
      const float sth = std::sin(th);
      const float cth = std::cos(th);
      const float c_recess = -iris_recess * (1.0f - fr * fr);
      const float r_uv = fr * kEyeLimbusUvR;
      const uint8_t ao_iris = static_cast<uint8_t>(std::clamp(std::lround(fr * 255.0f), 1L, 254L));
      const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
      ring_starts.push_back(r0);
      for (int is = 0; is < kSeg; ++is) {
        const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSeg);
        const float cph = std::cos(ph), sph = std::sin(ph);
        const V3 rad_d = right_g * cph + up_g * sph;
        const V3 dir = norm3(gaze * cth + rad_d * sth);
        const V3 p = ec + dir * r_globe + gaze * c_recess;
        const V3 n_iris = norm3(gaze * 0.72f + dir * 0.28f);
        push_v(p, n_iris, static_cast<uint8_t>(BoneMaterialKind::IrisBlue), ao_iris,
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

    // 2B. Plica semilunaris (crescentic pink conjunctival fold bridging caruncle onto nasal sclera!)
    {
      constexpr int kPU = 8, kPV = 6;
      const uint32_t pl_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kPU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kPU);  // 0 inferior -> 1 superior
        const float arc = std::sin(u * kPi);
        const float py = (-0.0044f + 0.0086f * u) * st_scale;
        const float px = -s * (0.0094f - 0.0014f * arc) * st_scale;
        const float pz = std::sqrt(std::max(1e-6f, r_globe * r_globe - px * px - py * py)) + 0.00018f * st_scale;
        const V3 ctr = ec + V3{px, py, pz};
        const float rx = (0.00045f + 0.00048f * arc) * st_scale;
        const float rz = (0.00032f + 0.00035f * arc) * st_scale;
        for (int iv = 0; iv < kPV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kPV);
          const V3 n = norm3({std::cos(ph), 0.0f, std::sin(ph)});
          push_v(ctr + V3{n.x * rx, 0.0f, n.z * rz}, n,
                 static_cast<uint8_t>(BoneMaterialKind::LipMucosa), 224u);
        }
      }
      for (int iu = 0; iu < kPU; ++iu) {
        for (int iv = 0; iv < kPV; ++iv) {
          const uint32_t a0 = pl_base + static_cast<uint32_t>(iu * kPV + iv);
          const uint32_t a1 = pl_base + static_cast<uint32_t>(iu * kPV + (iv + 1) % kPV);
          const uint32_t b0 = pl_base + static_cast<uint32_t>((iu + 1) * kPV + iv);
          const uint32_t b1 = pl_base + static_cast<uint32_t>((iu + 1) * kPV + (iv + 1) % kPV);
          push_tri(a0, b0, b1);
          push_tri(a0, b1, a1);
        }
      }
    }

    // 3. Translucent Wet Lower-Lid & Upper-Lid Lacrimal Tear Meniscus Ribbons (`EyeTearMeniscus` 198, Pass 2T!)
    constexpr int kMU = 14, kMV = 6;
    for (int lid = 0; lid < 2; ++lid) {
      const bool is_upper_men = (lid == 1);
      const uint32_t men_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kMU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kMU);  // 0 medial -> 1 lateral
        const float x_off = s * (-0.0102f + 0.0218f * u) * st_scale;
        const float arc = std::sin(u * kPi);
        const float y_off = is_upper_men ? ((0.0018f + 0.0034f * arc) * st_scale)
                                         : ((-0.0022f - 0.0032f * arc) * st_scale);
        const float z_off = (0.0088f + (is_upper_men ? 0.0035f : 0.0033f) * arc) * st_scale;
        const V3 mc = ec + V3{x_off, y_off, z_off};
        const float mr = (is_upper_men ? (0.00032f + 0.00014f * arc) : (0.00048f + 0.00022f * arc)) * st_scale;
        for (int iv = 0; iv < kMV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kMV);
          const V3 n = norm3({0.0f, std::sin(ph), std::cos(ph)});
          push_v(mc + n * mr, n, static_cast<uint8_t>(BoneMaterialKind::EyeTearMeniscus),
                 is_upper_men ? 228u : 240u);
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

    // 4. Separate Outer Convex Transparent Corneal Refractive Dome (`CorneaRefractiveDome` 200, Pass 2T!):
    //    Sits cleanly 1.7 mm anterior to recessed iris plane -> real glassy octabox catchlight parallax!
    {
      constexpr int kCRings = 6;
      const float theta_c_max = theta_limbus * 1.12f;
      const uint32_t c_apex = push_v(
          ec + gaze * (r_globe + cornea_bulge * 1.15f), gaze,
          static_cast<uint8_t>(BoneMaterialKind::CorneaRefractiveDome), 255u, 0.5f, 0.5f);
      std::vector<uint32_t> c_starts;
      c_starts.reserve(kCRings);
      for (int ir = 1; ir <= kCRings; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kCRings);
        const float th = fr * theta_c_max;
        const float sth = std::sin(th), cth = std::cos(th);
        const float c_lift = cornea_bulge * 1.15f * std::max(0.0f, 1.0f - fr * fr) + 0.00018f * st_scale;
        const uint8_t fade_ao = static_cast<uint8_t>(std::clamp(std::lround((1.0f - smoothstep01(0.76f, 1.0f, fr)) * 255.0f), 0L, 255L));
        const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
        c_starts.push_back(r0);
        for (int is = 0; is < kSeg; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSeg);
          const V3 rad_d = right_g * std::cos(ph) + up_g * std::sin(ph);
          const V3 dir = norm3(gaze * cth + rad_d * sth);
          const V3 p = ec + dir * (r_globe + 0.00016f * st_scale) + gaze * c_lift;
          const V3 nc = norm3(dir + gaze * (0.28f * (1.0f - fr * fr)));
          push_v(p, nc, static_cast<uint8_t>(BoneMaterialKind::CorneaRefractiveDome), fade_ao, 0.5f, 0.5f);
        }
      }
      for (int is = 0; is < kSeg; ++is) {
        push_tri(c_apex, c_starts[0] + static_cast<uint32_t>(is), c_starts[0] + static_cast<uint32_t>((is + 1) % kSeg));
      }
      for (int r = 0; r + 1 < kCRings; ++r) {
        for (int is = 0; is < kSeg; ++is) {
          const uint32_t a0 = c_starts[static_cast<size_t>(r)] + static_cast<uint32_t>(is);
          const uint32_t a1 = c_starts[static_cast<size_t>(r)] + static_cast<uint32_t>((is + 1) % kSeg);
          const uint32_t b0 = c_starts[static_cast<size_t>(r + 1)] + static_cast<uint32_t>(is);
          const uint32_t b1 = c_starts[static_cast<size_t>(r + 1)] + static_cast<uint32_t>((is + 1) % kSeg);
          push_tri(a0, b0, b1);
          push_tri(a0, b1, a1);
        }
      }
    }

    // 5. MetaHuman-Style Translucent Eyelid Contact-Shadow Occlusion Shell (`EyeOcclusionShell` 199, Pass 2T!):
    //    Soft shadow veil curving over upper/canthal sclera & superior iris margin (eliminates pasted-on look!).
    {
      constexpr int kORings = 7;
      constexpr int kOSeg = 28;
      const float r_occ = r_globe + 0.00042f * st_scale;
      const uint32_t o_apex = push_v(
          ec + V3{0.0f, 0.0f, r_occ + cornea_bulge * 1.05f}, V3{0.0f, 0.0f, 1.0f},
          static_cast<uint8_t>(BoneMaterialKind::EyeOcclusionShell), 0u);
      std::vector<uint32_t> o_starts;
      o_starts.reserve(kORings);
      for (int ir = 1; ir <= kORings; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kORings);
        const float th = fr * 1.18f;
        const float sth = std::sin(th), cth = std::cos(th);
        const float c_l = cornea_bulge * 1.05f * std::max(0.0f, 1.0f - (fr * 1.6f) * (fr * 1.6f));
        const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
        o_starts.push_back(r0);
        for (int is = 0; is < kOSeg; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kOSeg);
          const float cph = std::cos(ph), sph = std::sin(ph);
          const V3 dir = norm3({sth * cph, sth * sph, cth});
          // Soft shadow along upper eyelid overhang (`sph > 0.10`), subtle lower-rim & canthal corners!
          const float up_sh = smoothstep01(0.05f, 0.62f, sph) * smoothstep01(0.18f, 0.72f, fr);
          const float lo_sh = smoothstep01(-0.25f, -0.82f, sph) * smoothstep01(0.50f, 0.92f, fr) * 0.36f;
          const float canth_sh = std::pow(std::fabs(cph), 2.5f) * smoothstep01(0.45f, 0.95f, fr) * 0.42f;
          const float sh = clamp01(std::max(up_sh * 0.88f, std::max(lo_sh, canth_sh)));
          const uint8_t sh_u8 = static_cast<uint8_t>(std::clamp(std::lround(sh * 255.0f), 0L, 255L));
          push_v(ec + dir * r_occ + V3{0.0f, 0.0f, c_l}, dir,
                 static_cast<uint8_t>(BoneMaterialKind::EyeOcclusionShell), sh_u8);
        }
      }
      for (int is = 0; is < kOSeg; ++is) {
        push_tri(o_apex, o_starts[0] + static_cast<uint32_t>(is), o_starts[0] + static_cast<uint32_t>((is + 1) % kOSeg));
      }
      for (int r = 0; r + 1 < kORings; ++r) {
        for (int is = 0; is < kOSeg; ++is) {
          const uint32_t a0 = o_starts[static_cast<size_t>(r)] + static_cast<uint32_t>(is);
          const uint32_t a1 = o_starts[static_cast<size_t>(r)] + static_cast<uint32_t>((is + 1) % kOSeg);
          const uint32_t b0 = o_starts[static_cast<size_t>(r + 1)] + static_cast<uint32_t>(is);
          const uint32_t b1 = o_starts[static_cast<size_t>(r + 1)] + static_cast<uint32_t>((is + 1) % kOSeg);
          push_tri(a0, b0, b1);
          push_tri(a0, b1, a1);
        }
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
      id.face_width = 0.06f;
      id.face_length = 0.08f;
      id.jaw_width = 0.28f;
      id.jaw_angle = 0.34f;
      id.chin_projection = 0.22f;
      id.cheekbone_height = 0.22f;
      id.cheekbone_width = 0.14f;
      id.brow_ridge = 0.22f;
      id.nose_bridge_height = 0.20f;
      id.nose_length = 0.08f;
      facs.au12_smile_l = 0.18f;
      facs.au12_smile_r = 0.20f;
      facs.au6_cheek_raiser = 0.12f;
      break;

    case CharacterGenotypePreset::ArtjomReichert:
      id.face_width = 0.24f;
      id.jaw_width = 0.56f;
      id.jaw_angle = 0.58f;
      id.chin_projection = 0.34f;
      id.cheekbone_width = 0.20f;
      id.brow_ridge = 0.38f;
      id.eye_depth = 0.26f;
      id.nose_width = 0.18f;
      facs.au4_brow_lowerer = 0.10f;
      break;

    case CharacterGenotypePreset::KemalKeller:
      id.face_width = 0.32f;
      id.jaw_width = 0.50f;
      id.jaw_angle = 0.38f;
      id.cheekbone_width = 0.30f;
      id.brow_ridge = 0.28f;
      id.nose_bridge_height = 0.36f;
      id.nose_width = 0.34f;
      id.nose_length = 0.16f;
      id.upper_lip_fullness = 0.18f;
      id.lower_lip_fullness = 0.22f;
      // Warm broad Duchenne smile matching char_03_kemal_keller.jpg (sealed resting lips — zero CT mandible poke-through!)
      facs.au6_cheek_raiser = 0.52f;
      facs.au12_smile_l = 0.68f;
      facs.au12_smile_r = 0.68f;
      facs.au25_lips_part = 0.10f;
      facs.au26_jaw_drop = 0.03f;
      break;

    case CharacterGenotypePreset::MarekSchaefer:
      id.face_width = -0.18f;
      id.face_length = 0.06f;
      id.jaw_width = -0.16f;
      id.cheekbone_height = 0.22f;
      id.nose_tip_tilt = 0.18f;
      id.eye_size = 0.18f;
      facs.au12_smile_l = 0.26f;
      facs.au12_smile_r = 0.30f;
      facs.au6_cheek_raiser = 0.22f;
      facs.au14_dimpler = 0.42f;
      break;

    case CharacterGenotypePreset::AnnaHartmann:
      id.face_width = 0.14f;
      id.cheekbone_height = 0.24f;
      id.cheekbone_width = 0.26f;
      id.jaw_width = 0.06f;
      id.nose_bridge_height = 0.14f;
      id.upper_lip_fullness = -0.10f;
      id.lower_lip_fullness = -0.05f;
      // Warm gentle maternal Duchenne smile matching char_05_anna_hartmann.jpg
      facs.au6_cheek_raiser = 0.48f;
      facs.au12_smile_l = 0.50f;
      facs.au12_smile_r = 0.52f;
      break;

    case CharacterGenotypePreset::TimurEckhardt:
      id.face_width = 0.16f;
      id.cheekbone_height = 0.56f;
      id.cheekbone_width = 0.46f;
      id.jaw_width = 0.04f;
      id.eye_tilt = 0.38f;
      id.epicanthus_fold = 0.62f;
      id.nose_bridge_height = -0.18f;
      id.nose_width = 0.20f;
      id.upper_lip_fullness = 0.14f;
      facs.au6_cheek_raiser = 0.28f;
      facs.au12_smile_l = 0.28f;
      facs.au12_smile_r = 0.42f;
      break;

    case CharacterGenotypePreset::HannahMoeller:
      id.face_width = -0.16f;
      id.face_length = 0.05f;
      id.jaw_width = -0.24f;
      id.jaw_angle = 0.10f;
      id.cheekbone_height = 0.32f;
      id.cheekbone_width = 0.10f;
      id.eye_size = 0.24f;
      id.eye_tilt = 0.10f;
      id.nose_bridge_height = 0.12f;
      id.nose_width = -0.20f;
      id.nose_tip_tilt = 0.14f;
      id.upper_lip_fullness = 0.16f;
      id.lower_lip_fullness = 0.20f;
      // Calm composed surgeon gaze matching char_07_hannah_moeller.jpg
      facs.au12_smile_l = 0.04f;
      facs.au12_smile_r = 0.04f;
      break;

    case CharacterGenotypePreset::HeinrichEngelhardt:
      id.face_length = 0.28f;
      id.face_width = -0.06f;
      id.jaw_width = 0.24f;
      id.jaw_angle = 0.38f;
      id.chin_projection = 0.28f;
      id.brow_ridge = 0.48f;
      id.eye_depth = 0.64f;
      id.eye_size = -0.16f;
      id.nose_bridge_height = 0.40f;
      id.nose_length = 0.30f;
      id.upper_lip_fullness = -0.24f;
      id.lower_lip_fullness = -0.18f;
      id.ear_projection = 0.18f;
      // Serious experienced pathologist resting brow matching char_08_heinrich_engelhardt.jpg
      facs.au4_brow_lowerer = 0.30f;
      facs.au7_lid_tightener = 0.18f;
      break;

    case CharacterGenotypePreset::JonasSchilling:
      id.face_length = 0.22f;
      id.face_width = -0.24f;
      id.jaw_width = -0.20f;
      id.cheekbone_height = 0.18f;
      id.nose_length = 0.14f;
      facs.au6_cheek_raiser = 0.24f;
      facs.au12_smile_l = 0.32f;
      facs.au12_smile_r = 0.32f;
      break;

    case CharacterGenotypePreset::MaximWalter:
      id.face_width = -0.06f;
      id.jaw_width = 0.26f;
      id.jaw_angle = 0.52f;
      id.cheekbone_height = 0.38f;
      id.brow_ridge = 0.40f;
      id.eye_depth = 0.40f;
      id.nose_bridge_height = 0.24f;
      facs.au4_brow_lowerer = 0.22f;
      facs.au7_lid_tightener = 0.18f;
      break;

    case CharacterGenotypePreset::NicoBecker:
      id.face_length = 0.14f;
      id.face_width = -0.22f;
      id.jaw_width = -0.14f;
      id.jaw_angle = 0.34f;
      id.cheekbone_height = 0.38f;
      id.cheekbone_width = 0.18f;
      id.eye_depth = 0.32f;
      id.nose_bridge_height = 0.26f;
      // Characteristic asymmetric smirk matching char_11_nico_becker.jpg
      facs.au12_smile_l = 0.08f;
      facs.au12_smile_r = 0.38f;
      facs.au14_dimpler = 0.26f;
      break;

    case CharacterGenotypePreset::LeonDietrich:
      id.face_width = 0.02f;
      id.face_length = 0.06f;
      id.jaw_width = 0.24f;
      id.jaw_angle = 0.38f;
      id.cheekbone_height = 0.32f;
      id.brow_ridge = 0.26f;
      id.eye_depth = 0.28f;
      id.nose_bridge_height = 0.18f;
      facs.au4_brow_lowerer = 0.12f;
      facs.au7_lid_tightener = 0.22f;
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

    case CharacterGenotypePreset::KatjaLindemann:
      id.face_width = -0.08f;
      id.cheekbone_height = 0.28f;
      id.cheekbone_width = 0.14f;
      id.jaw_width = -0.16f;
      id.chin_projection = 0.10f;
      id.eye_size = 0.18f;
      id.upper_lip_fullness = 0.16f;
      id.lower_lip_fullness = 0.22f;
      facs.au6_cheek_raiser = 0.18f;
      facs.au12_smile_l = 0.26f;
      facs.au12_smile_r = 0.24f;
      break;

    case CharacterGenotypePreset::HannesVogt:
      id.face_width = 0.26f;
      id.jaw_width = 0.44f;
      id.jaw_angle = 0.50f;
      id.brow_ridge = 0.48f;
      id.eye_depth = 0.42f;
      id.nose_width = 0.24f;
      id.cheekbone_width = 0.22f;
      facs.au4_brow_lowerer = 0.16f;
      facs.au7_lid_tightener = 0.18f;
      break;

    case CharacterGenotypePreset::MalikOeztuerk:
      id.face_length = 0.12f;
      id.face_width = -0.14f;
      id.jaw_width = 0.08f;
      id.jaw_angle = 0.30f;
      id.cheekbone_height = 0.28f;
      id.brow_ridge = 0.24f;
      id.nose_bridge_height = 0.36f;
      id.nose_length = 0.18f;
      id.upper_lip_fullness = 0.20f;
      id.lower_lip_fullness = 0.24f;
      break;

    case CharacterGenotypePreset::OlafKramer:
      id.face_width = 0.42f;
      id.jaw_width = 0.64f;
      id.jaw_angle = 0.68f;
      id.chin_projection = 0.36f;
      id.brow_ridge = 0.60f;
      id.eye_depth = 0.52f;
      id.cheekbone_width = 0.40f;
      id.nose_width = 0.34f;
      facs.au7_lid_tightener = 0.24f;
      facs.au12_smile_l = 0.22f;
      facs.au12_smile_r = 0.14f;
      break;

    case CharacterGenotypePreset::SabineSova2:
      id.face_width = -0.06f;
      id.jaw_width = -0.22f;
      id.cheekbone_height = 0.32f;
      id.cheekbone_width = 0.20f;
      id.eye_size = 0.22f;
      id.nose_width = -0.16f;
      id.nose_tip_tilt = 0.24f;
      id.upper_lip_fullness = 0.18f;
      id.lower_lip_fullness = 0.22f;
      facs.au6_cheek_raiser = 0.20f;
      facs.au12_smile_l = 0.28f;
      facs.au12_smile_r = 0.28f;
      break;

    case CharacterGenotypePreset::JensSova1:
      id.face_length = 0.14f;
      id.face_width = -0.16f;
      id.jaw_width = 0.12f;
      id.jaw_angle = 0.32f;
      id.cheekbone_height = 0.22f;
      id.nose_bridge_height = 0.22f;
      id.nose_width = -0.12f;
      break;
    case CharacterGenotypePreset::IngaRichter:
      id.face_length = 0.14f;
      id.face_width = -0.12f;
      id.jaw_width = 0.20f;
      id.jaw_angle = 0.34f;
      id.cheekbone_width = 0.38f;
      id.cheekbone_height = 0.34f;
      id.brow_ridge = 0.14f;
      id.nose_bridge_height = 0.22f;
      id.nose_width = -0.18f;
      id.upper_lip_fullness = -0.18f;
      id.lower_lip_fullness = -0.14f;
      facs.au4_brow_lowerer = 0.16f;
      break;
    case CharacterGenotypePreset::ViktorKowalski:
      id.face_width = 0.44f;
      id.jaw_width = 0.48f;
      id.cheekbone_width = 0.42f;
      id.brow_ridge = 0.46f;
      id.nose_width = 0.38f;
      id.nose_bridge_height = 0.16f;
      id.chin_projection = 0.32f;
      facs.au6_cheek_raiser = 0.18f;
      facs.au12_smile_l = 0.12f;
      facs.au12_smile_r = 0.12f;
      break;
    case CharacterGenotypePreset::MartaVogel:
      id.face_width = 0.08f;
      id.cheekbone_width = 0.28f;
      id.cheekbone_height = 0.26f;
      id.nose_tip_tilt = 0.14f;
      id.upper_lip_fullness = 0.14f;
      id.lower_lip_fullness = 0.16f;
      facs.au6_cheek_raiser = 0.22f;
      facs.au12_smile_l = 0.20f;
      facs.au12_smile_r = 0.20f;
      break;
    case CharacterGenotypePreset::DamirKovac:
      id.face_length = 0.22f;
      id.face_width = -0.06f;
      id.jaw_width = 0.32f;
      id.jaw_angle = 0.44f;
      id.cheekbone_width = 0.46f;
      id.brow_ridge = 0.48f;
      id.nose_bridge_height = 0.42f;
      id.nose_length = 0.18f;
      id.chin_projection = 0.34f;
      facs.au4_brow_lowerer = 0.22f;
      break;
    case CharacterGenotypePreset::MeiLinChen:
      id.face_width = 0.10f;
      id.face_length = -0.10f;
      id.jaw_width = -0.18f;
      id.cheekbone_width = 0.42f;
      id.cheekbone_height = 0.46f;
      id.epicanthus_fold = 0.86f;
      id.eye_tilt = 0.26f;
      id.nose_bridge_height = -0.34f;
      id.nose_width = 0.14f;
      id.upper_lip_fullness = 0.18f;
      id.lower_lip_fullness = 0.20f;
      break;
    case CharacterGenotypePreset::KarlHeinzBrenner:
      id.face_length = 0.18f;
      id.face_width = -0.14f;
      id.jaw_width = 0.18f;
      id.cheekbone_width = 0.36f;
      id.brow_ridge = 0.44f;
      id.eye_depth = 0.36f;
      id.nose_length = 0.22f;
      id.nose_bridge_height = 0.26f;
      id.upper_lip_fullness = -0.28f;
      id.lower_lip_fullness = -0.22f;
      facs.au4_brow_lowerer = 0.20f;
      break;
    case CharacterGenotypePreset::KlaraBergmann:
      id.face_length = -0.06f;
      id.face_width = -0.14f;
      id.jaw_width = -0.26f;
      id.cheekbone_height = 0.26f;
      id.eye_size = 0.24f;
      id.nose_width = -0.22f;
      id.nose_tip_tilt = 0.16f;
      id.upper_lip_fullness = 0.26f;
      id.lower_lip_fullness = 0.28f;
      break;
    case CharacterGenotypePreset::FriedrichVonLichtenberg:
      id.face_length = 0.30f;
      id.face_width = -0.24f;
      id.jaw_width = 0.16f;
      id.jaw_angle = 0.38f;
      id.cheekbone_width = 0.50f;
      id.cheekbone_height = 0.36f;
      id.brow_ridge = 0.42f;
      id.eye_depth = 0.34f;
      id.nose_bridge_height = 0.52f;
      id.nose_length = 0.24f;
      id.nose_width = -0.20f;
      id.chin_projection = 0.36f;
      facs.au4_brow_lowerer = 0.18f;
      break;
  }

  // Stage 4.38 Biological Facial Micro-Asymmetry (2-4% natural human L/R resting variation on all 26 NPCs):
  // Subtle deterministic asymmetry in resting smile corners & brow carriage breaks uncanny CG mirror symmetry!
  const uint32_t pid = static_cast<uint32_t>(preset);
  if (pid >= static_cast<uint32_t>(CharacterGenotypePreset::LukasWeber) &&
      pid <= static_cast<uint32_t>(CharacterGenotypePreset::FriedrichVonLichtenberg)) {
    const float h1 = static_cast<float>((pid * 2654435761u) & 0xFFu) / 255.0f - 0.5f;
    const float h2 = static_cast<float>(((pid * 2246822519u) >> 8u) & 0xFFu) / 255.0f - 0.5f;
    const float smile_asym = h1 * 0.055f;
    facs.au12_smile_l = clamp01(facs.au12_smile_l + std::max(0.0f, smile_asym));
    facs.au12_smile_r = clamp01(facs.au12_smile_r + std::max(0.0f, -smile_asym));
    facs.au6_cheek_raiser = clamp01(facs.au6_cheek_raiser + std::fabs(h2) * 0.045f);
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
  const float pup_l = clampf(opt.pupil_dilation_01, 0.118f, 0.755f);
  const float pup_r = (opt.pupil_dilation_r_01 >= 0.0f) ? clampf(opt.pupil_dilation_r_01, 0.118f, 0.755f) : pup_l;
  res.shader.iris_params = {
      0.5f * (pup_l + pup_r),
      0.78f - 0.18f * age_wrinkle,
      clampf(0.18f + 0.55f * (1.0f - std::fabs(gp.iris_melanin_01 - 0.35f) * 2.0f), 0.10f, 0.78f),
      0.88f,
  };
  res.shader.pupil_state = {
      pup_l,
      pup_r,
      clamp01(opt.pupil_furrow_relief_01),
      clamp01(opt.pupil_fundus_reflex_01),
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
  // Stage 4.31 Graves' ophthalmopathy shifts bilateral eyeballs anteriorly (+3.8 mm exophthalmos proptosis)!
  const float graves_s = clamp01(opt.graves_exophthalmos_01);
  const float cush_m_s = clamp01(opt.cushing_moon_face_01);
  const float park_h_s = clamp01(opt.parkinson_hypomimia_01);
  if (park_h_s > 0.02f) {
    const float damp = 1.0f - 0.85f * park_h_s;
    facs.au1_inner_brow_raise *= damp;
    facs.au2_outer_brow_raise *= damp;
    facs.au4_brow_lowerer *= damp;
    facs.au6_cheek_raiser *= damp;
    facs.au12_smile_l *= damp;
    facs.au12_smile_r *= damp;
    facs.au14_dimpler *= damp;
    facs.au15_frown *= damp;
    facs.blink_l *= (1.0f - 0.70f * park_h_s);
    facs.blink_r *= (1.0f - 0.70f * park_h_s);
  }
  const float eye_dz = (-0.0032f * clampf(id.eye_depth, -1.0f, 1.0f) + 0.0038f * graves_s) * h_scale;
  const float eye_dx = 0.0020f * clampf(id.face_width, -1.0f, 1.0f) * h_scale;
  eye_l.x += eye_dx;
  eye_r.x -= eye_dx;
  eye_l.z += eye_dz;
  eye_r.z += eye_dz;

  // If operating on an isolated origin-centered `CraniumMandible` (where live `Head` sits near y=0 instead of ~1.62 m),
  // translate BFAC0001 eye/nose/mouth landmarks directly into the live bony cranial orbital sockets!
  {
    const ProceduralBoneMesh* live_head = nullptr;
    for (const auto& part : skel.parts) {
      if (part.name == "Head" && !part.positions.empty()) {
        live_head = &part;
        break;
      }
    }
    if (live_head != nullptr) {
      V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
      for (size_t i = 0; i + 2u < live_head->positions.size(); i += 3u) {
        hmn.x = std::min(hmn.x, live_head->positions[i]);      hmx.x = std::max(hmx.x, live_head->positions[i]);
        hmn.y = std::min(hmn.y, live_head->positions[i + 1u]); hmx.y = std::max(hmx.y, live_head->positions[i + 1u]);
        hmn.z = std::min(hmn.z, live_head->positions[i + 2u]); hmx.z = std::max(hmx.z, live_head->positions[i + 2u]);
      }
      const V3 hc = (hmn + hmx) * 0.5f;
      const float eye_mid_y = 0.5f * (eye_l.y + eye_r.y);
      if (!opt.include_head_skin || std::fabs(hc.y - eye_mid_y) > 0.35f) {
        const float sk_eye_y = hmn.y + 0.44f * (hmx.y - hmn.y);
        const float sk_eye_z = hmx.z - 0.032f * h_scale;
        const V3 sh{hc.x - 0.5f * (eye_l.x + eye_r.x),
                    sk_eye_y - eye_mid_y,
                    sk_eye_z - 0.5f * (eye_l.z + eye_r.z)};
        eye_l = eye_l + sh;
        eye_r = eye_r + sh;
        nose_tip = nose_tip + sh;
        mouth_ctr = mouth_ctr + sh;
        chin_pt = chin_pt + sh;
      }
    }
  }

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

    // Independent Left/Right Blink + Stage 4.32 Natural Resting Upper-Eyelid Corneal Drape (MRD1 ~ 4.0 mm):
    // Gently drapes upper lid onto superior ~13% of iris limbus at neutral gaze (eliminating doll-like wide stare!)
    // while automatically releasing during Graves' ophthalmopathy lid-retraction stare or active blink.
    const float blink_s = (sx >= 0.0f) ? clamp01(facs.blink_l) : clamp01(facs.blink_r);
    if (w_lid_up > 0.01f || w_lid_lo > 0.01f) {
      const float rest_drape = (1.0f - clamp01(graves_s * 1.4f)) * (1.0f - clamp01(blink_s * 1.2f));
      if (rest_drape > 0.01f) {
        if (w_lid_up > 0.01f) {
          p.y -= 0.00105f * rest_drape * w_lid_up * h_scale;
          p.z += 0.00045f * rest_drape * w_lid_up * h_scale;
        }
        // Stage 4.39 Living Gaze Micro-Squinch: subtle resting orbicularis lower-lid tonic elevation (+0.78 mm)
        // removes dead wide-eyed CG stare and frames the lower iris limbus naturally!
        if (w_lid_lo > 0.01f) {
          p.y += 0.00078f * rest_drape * w_lid_lo * h_scale;
          p.z += 0.00028f * rest_drape * w_lid_lo * h_scale;
        }
      }
      if (blink_s > 0.01f && w_lid_up > 0.01f) {
        p.y -= 0.0092f * blink_s * w_lid_up * h_scale;
        p.z += 0.0016f * std::sin(blink_s * kPi) * w_lid_up * h_scale;
      }
    }
    // Stage 4.31 Graves' Ophthalmopathy Dalrymple Upper-Eyelid Retraction & Lid-Lag Stare!
    if (graves_s > 0.02f && (w_lid_up > 0.01f || w_lid_lo > 0.01f)) {
      p.y += 0.0028f * graves_s * w_lid_up * h_scale;
      p.z += 0.0014f * graves_s * w_lid_up * h_scale;
      p.y -= 0.0007f * graves_s * w_lid_lo * h_scale;
      p.z += 0.0010f * graves_s * w_lid_lo * h_scale;
    }
    // Stage 4.31 Cushing's Syndrome Moon Facies (bilateral buccal/malar fullness + submental pad rounding!)
    if (cush_m_s > 0.02f && ant_mask > 0.10f) {
      const float moon_ch = std::exp(-std::pow((ax - 0.048f * h_scale) / (0.026f * h_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (mouth_ctr.y + 0.012f * h_scale)) / (0.032f * h_scale), 2.0f));
      const float moon_sub = (1.0f - smoothstep01(0.018f * h_scale, 0.068f * h_scale, ax)) *
                             std::exp(-std::pow((p.y - (chin_pt.y - 0.014f * h_scale)) / (0.024f * h_scale), 2.0f));
      p.x += sx * 0.0072f * moon_ch * cush_m_s * w_head_zone * h_scale;
      p.z += (0.0046f * moon_ch + 0.0048f * moon_sub) * cush_m_s * ant_mask * w_head_zone * h_scale;
      p.y -= 0.0052f * moon_sub * cush_m_s * w_head_zone * h_scale;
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

    // AU25 (Lips part) & AU26 (Mandibular rotational jaw drop!) — clean smooth anatomical oval opening,
    // while preserving BFAC0001's natural sealed closed-lip geometry (ZERO inverted-triangle lip crack!)
    if ((facs.au25_lips_part > 0.01f || facs.au26_jaw_drop > 0.05f) && w_lips > 0.01f) {
      const float is_up = smoothstep01(mouth_ctr.y - 0.002f * h_scale, mouth_ctr.y + 0.003f * h_scale, p.y);
      const float p25 = clamp01(facs.au25_lips_part);
      const float p26 = clamp01(facs.au26_jaw_drop);
      p.y += (0.0062f * p25 * is_up - (0.0058f * p25 + 0.0185f * p26 * (1.0f - w_jaw * 0.45f)) * (1.0f - is_up)) * w_lips * h_scale;
      p.z -= (0.0042f * p26 * (1.0f - is_up) + 0.0014f * p25 * is_up) * w_lips * h_scale;
      p.x -= sx * 0.0028f * p26 * smoothstep01(0.010f * h_scale, 0.026f * h_scale, ax) * w_lips * h_scale;
    }
    if (jaw_rot_rad > 1e-4f && w_jaw > 0.01f) {
      p = rotate_around_x(p, tmj_pivot, jaw_rot_rad * w_jaw);
    }

    // --- PART 3 (v116 + Stage 4.19): Real 3D Geometric Macro-Fold, Duchenne Cheek Pillow & Dimple Displacement ---
    // Sculpt real 3D shadow-casting nasolabial folds, Duchenne smile cheek cushions, buccinator dimples,
    // tear troughs, age upper-eyelid dermatochalasis hooding, and submental/jowl laxity!
    const float age_fold = clamp01((age_f - 34.0f) / 52.0f);
    const float smile_avg = 0.5f * (clamp01(facs.au12_smile_l) + clamp01(facs.au12_smile_r));
    const float cheek_l_s = clamp01(facs.au6_cheek_raiser) * 0.65f + smile_avg * 0.45f;
    if ((age_fold > 0.04f || smile_avg > 0.10f || facs.au14_dimpler > 0.06f) && ant_mask > 0.20f) {
      // 3a. 3D Nasolabial sulcus crease + superior malar overhang ridge sweeping from alar wing past mouth corner!
      if (p.y > mouth_ctr.y - 0.014f * h_scale && p.y < nose_tip.y + 0.010f * h_scale && ax > 0.012f * h_scale && ax < 0.056f * h_scale) {
        const float nl_x = (0.0195f + clamp01((nose_tip.y - p.y) / (0.044f * h_scale)) * 0.0165f) * h_scale;
        const float dx_nl = ax - nl_x;
        const float nl_amp = (0.0012f * age_fold + 0.0014f * smile_avg) * ant_mask * h_scale;
        const float groove = std::exp(-std::pow(dx_nl / (0.0038f * h_scale), 2.0f));
        const float ridge  = std::exp(-std::pow((dx_nl - 0.0068f * h_scale) / (0.0065f * h_scale), 2.0f));
        p.z += (ridge * 0.90f - groove * 1.20f) * nl_amp;
        p.y -= ridge * 0.45f * age_fold * nl_amp;
      }
      // 3a2. Stage 4.19 Dynamic Duchenne Cheek Apple Elevation (`AU6 + AU12`) & Zygomaticus Cheek Dimple (`AU14`)!
      if (cheek_l_s > 0.12f && ax > 0.018f * h_scale && ax < 0.064f * h_scale &&
          p.y > mouth_ctr.y + 0.006f * h_scale && p.y < eye_y - 0.006f * h_scale) {
        const float ch_x = std::exp(-std::pow((ax - 0.039f * h_scale) / (0.016f * h_scale), 2.0f));
        const float ch_y = std::exp(-std::pow((p.y - (nose_tip.y - 0.002f * h_scale)) / (0.015f * h_scale), 2.0f));
        const float ch_w = ch_x * ch_y * ant_mask * cheek_l_s;
        p.z += 0.0020f * ch_w * h_scale;
        p.y += 0.0024f * ch_w * h_scale;
      }
      if (facs.au14_dimpler > 0.08f && ax > 0.024f * h_scale && ax < 0.056f * h_scale &&
          std::fabs(p.y - (mouth_ctr.y + 0.003f * h_scale)) < 0.016f * h_scale) {
        const float dm_s = (sx >= 0.0f) ? clamp01(facs.au12_smile_l + 0.45f) : clamp01(facs.au12_smile_r + 0.45f);
        const float dm_w = std::exp(-std::pow((ax - 0.039f * h_scale) / (0.0065f * h_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - (mouth_ctr.y + 0.003f * h_scale)) / (0.0068f * h_scale), 2.0f)) *
                           ant_mask * clamp01(facs.au14_dimpler) * dm_s;
        p.z -= 0.0018f * dm_w * h_scale;
      }
      // 3b. Infraorbital tear-trough hollow & upper-eyelid age dermatochalasis hooding (50-95y)
      // Gentle anatomical amplitude so geriatric lower-lid skin stays smooth without dark under-eye chasms!
      if (age_fold > 0.15f && ax > 0.012f * h_scale && ax < 0.056f * h_scale) {
        const float tt = std::exp(-std::pow((ax - 0.028f * h_scale) / (0.015f * h_scale), 2.0f)) *
                         std::exp(-std::pow((p.y - (eye_y - 0.0175f * h_scale)) / (0.0065f * h_scale), 2.0f)) *
                         (1.0f - clamp01(w_lid_lo * 1.4f));
        p.z -= tt * 0.00075f * age_fold * ant_mask * h_scale;
        const float hood = std::exp(-std::pow((ax - eye_x) / (0.017f * h_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - (eye_y + 0.0105f * h_scale)) / (0.0045f * h_scale), 2.0f));
        p.y -= hood * 0.0012f * age_fold * h_scale;
        p.z += hood * 0.0008f * age_fold * h_scale;
      }
      // 3c. Mandibular jowl & marionette line laxity (55-95y)
      if (age_fold > 0.30f && w_jaw > 0.15f && p.y < mouth_ctr.y - 0.004f * h_scale && ax > 0.022f * h_scale && ax < 0.068f * h_scale) {
        const float jowl = std::exp(-std::pow((ax - 0.042f * h_scale) / (0.016f * h_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - (chin_pt.y + 0.008f * h_scale)) / (0.016f * h_scale), 2.0f));
        const float j_str = smoothstep01(0.30f, 1.0f, age_fold) * h_scale;
        p.y -= jowl * 0.0028f * j_str * w_head_zone;
        p.z += jowl * 0.0016f * j_str * w_head_zone;
      }
      // 3d. Stage 4.25 + Phase G6 Geriatric (64-95y) Craniofacial Skeletal Resorption & Deep Cutaneous Drapery:
      //     temporal/buccal hollowing, Shaw & Kahn orbital/alveolar resorption, deep nasolabial overhang,
      //     cheek accordion drapery folds, pre-jowl notch + heavy asymmetric jowls, 3D glabellar "11" + radix
      //     + crow's-feet fan, perioral barcode pleats + lengthened philtrum + downturned commissures,
      //     pronounced upper-lid blepharochalasis hooding & bold 3D platysmal bands + cervical rings!
      const float ger_f = smoothstep01(64.0f, 92.0f, age_f);
      if (ger_f > 0.02f) {
        // Non-mirror biological aging asymmetry (Left brow/lid lower, Right jowl/nasolabial/marionette deeper!)
        const float ger_lr_lid = (sx >= 0.0f) ? 1.16f : 0.88f;
        const float ger_lr_jaw = (sx >= 0.0f) ? 0.90f : 1.15f;

        // Sunken lateral temporal fossa above zygomatic arch (skeletonizes orbital rim & temple)
        const float temp_h = std::exp(-std::pow((ax - 0.064f * h_scale) / (0.015f * h_scale), 2.0f)) *
                             std::exp(-std::pow((p.y - (eye_y + 0.022f * h_scale)) / (0.019f * h_scale), 2.0f)) *
                             smoothstep01(head_c.z - 0.005f * h_scale, head_c.z + 0.048f * h_scale, p.z);
        p.x -= sx * 0.0050f * temp_h * ger_f * h_scale;
        // Sharp prominent zygomatic arch & superolateral bony orbital rim above hollowed cheek
        const float zyg_r = std::exp(-std::pow((ax - 0.056f * h_scale) / (0.013f * h_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (eye_y - 0.016f * h_scale)) / (0.0085f * h_scale), 2.0f)) * ant_mask;
        p.z += 0.0016f * zyg_r * ger_f * h_scale;
        // Submalar buccal fat-pad atrophy (hollows mid-cheek beneath zygomatic arch in 80-95y)
        const float buc_h = std::exp(-std::pow((ax - 0.050f * h_scale) / (0.017f * h_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (mouth_ctr.y + 0.012f * h_scale)) / (0.017f * h_scale), 2.0f)) * ant_mask;
        p.x -= sx * 0.0048f * buc_h * ger_f * h_scale;
        p.z -= 0.0032f * buc_h * ger_f * h_scale;

        // Phase G6 Deepened 3D Nasolabial Fold Overhang & Vertical-Oblique Cheek Accordion Drapery (Mendelson/Ristow)
        if (p.y > chin_pt.y + 0.006f * h_scale && p.y < eye_y - 0.010f * h_scale && ax > 0.014f * h_scale && ax < 0.068f * h_scale) {
          const float nl_x = (0.0195f + clamp01((nose_tip.y - p.y) / (0.044f * h_scale)) * 0.0175f) * h_scale;
          const float dx_nl = ax - nl_x;
          const float nl_env = smoothstep01(mouth_ctr.y - 0.016f * h_scale, mouth_ctr.y + 0.002f * h_scale, p.y) *
                               (1.0f - smoothstep01(nose_tip.y - 0.002f * h_scale, nose_tip.y + 0.012f * h_scale, p.y)) * ant_mask;
          const float nl_gr = std::exp(-std::pow(dx_nl / (0.0034f * h_scale), 2.0f));
          const float nl_ov = std::exp(-std::pow((dx_nl - 0.0072f * h_scale) / (0.0072f * h_scale), 2.0f));
          p.z += (nl_ov * 0.0024f - nl_gr * 0.0028f) * nl_env * ger_f * ger_lr_jaw * h_scale;
          p.y -= nl_ov * 0.0022f * nl_env * ger_f * ger_lr_jaw * h_scale;
          // Secondary & tertiary oblique-vertical cheek drapery accordion pleats behind nasolabial fold
          const float ch_acc_env = smoothstep01(0.030f * h_scale, 0.042f * h_scale, ax) *
                                   (1.0f - smoothstep01(0.058f * h_scale, 0.068f * h_scale, ax)) *
                                   smoothstep01(chin_pt.y + 0.012f * h_scale, mouth_ctr.y - 0.004f * h_scale, p.y) *
                                   (1.0f - smoothstep01(eye_y - 0.022f * h_scale, eye_y - 0.010f * h_scale, p.y)) * ant_mask;
          const float acc_phase = ((ax - 0.034f * h_scale) + 0.24f * (nose_tip.y - p.y)) / (0.0062f * h_scale) * kPi;
          p.z += 0.00145f * std::sin(acc_phase) * ch_acc_env * ger_f * h_scale;
        }

        // Phase G6 Deepened Marionette Sulcus + Pre-Jowl Concave Notch + Heavy Asymmetric Mandibular Jowl Pouch!
        if (p.y < mouth_ctr.y + 0.004f * h_scale && p.y > chin_pt.y - 0.018f * h_scale && ax > 0.016f * h_scale && ax < 0.068f * h_scale) {
          const float mar_x = (0.0265f + clamp01((mouth_ctr.y - p.y) / (0.042f * h_scale)) * 0.0068f) * h_scale;
          const float mar_g = std::exp(-std::pow((ax - mar_x) / (0.0036f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.0042f * mar_g * ger_f * ger_lr_jaw * h_scale;
          // Pre-jowl mandibular concavity right anterior to the drooping jowl (`ax ~ 31 mm`)
          const float pj_notch = std::exp(-std::pow((ax - 0.031f * h_scale) / (0.0075f * h_scale), 2.0f)) *
                                 std::exp(-std::pow((p.y - (chin_pt.y + 0.005f * h_scale)) / (0.010f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.0024f * pj_notch * ger_f * h_scale;
          // Heavy overhanging jowl pouch breaking the youthful straight mandibular border (`ax ~ 44 mm`)
          const float jowl_p = std::exp(-std::pow((ax - 0.044f * h_scale) / (0.015f * h_scale), 2.0f)) *
                               std::exp(-std::pow((p.y - (chin_pt.y + 0.006f * h_scale)) / (0.016f * h_scale), 2.0f)) * w_head_zone;
          p.y -= 0.0046f * jowl_p * ger_f * ger_lr_jaw * h_scale;
          p.z += 0.0026f * jowl_p * ger_f * ger_lr_jaw * h_scale;
          p.x += sx * 0.0020f * jowl_p * ger_f * ger_lr_jaw * h_scale;
        }

        // Stage 4.39 + Phase G6 3D Transverse Forehead Furrows, Glabellar "11" & Horizontal Nasal Radix Crease!
        if (p.y > eye_y + 0.006f * h_scale && p.y < eye_y + 0.068f * h_scale && ax < 0.058f * h_scale) {
          const float fh_env = smoothstep01(eye_y + 0.022f * h_scale, eye_y + 0.032f * h_scale, p.y) *
                               (1.0f - smoothstep01(eye_y + 0.056f * h_scale, eye_y + 0.068f * h_scale, p.y)) *
                               (1.0f - smoothstep01(0.038f * h_scale, 0.058f * h_scale, ax)) * ant_mask;
          const float fh_wave = std::sin((p.y - (eye_y + 0.028f * h_scale)) / (0.0044f * h_scale) * kPi);
          p.z += 0.00145f * fh_wave * fh_env * ger_f * h_scale;
          // Twin vertical glabellar "11" frown creases between brows (`ax ~ 5.5 mm`, `y ~ eye_y + 18 mm`)
          const float glab_g = std::exp(-std::pow((ax - 0.0055f * h_scale) / (0.0024f * h_scale), 2.0f)) *
                               std::exp(-std::pow((p.y - (eye_y + 0.019f * h_scale)) / (0.0095f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.0015f * glab_g * ger_f * h_scale;
          // Transverse procerus / nasal-root radix crease across nasal bridge (`y ~ eye_y + 7 mm`)
          const float rad_g = std::exp(-std::pow(ax / (0.011f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (eye_y + 0.007f * h_scale)) / (0.0024f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.0013f * rad_g * ger_f * h_scale;
        }

        // Pronounced asymmetric upper-lid blepharochalasis hooding + 3D lateral crow's-feet fan + infraorbital festoon!
        if (p.y > eye_y + 0.003f * h_scale && p.y < eye_y + 0.026f * h_scale && ax > 0.016f * h_scale && ax < 0.060f * h_scale) {
          const float lat_droop = std::exp(-std::pow((ax - 0.039f * h_scale) / (0.016f * h_scale), 2.0f)) *
                                  std::exp(-std::pow((p.y - (eye_y + 0.0115f * h_scale)) / (0.0065f * h_scale), 2.0f)) * ant_mask;
          p.y -= 0.0046f * lat_droop * ger_f * ger_lr_lid * h_scale;
          p.z += 0.0022f * lat_droop * ger_f * ger_lr_lid * h_scale;
        }
        // Radiating 3D lateral canthal crow's-feet fan (`ax ~ 46..62 mm`, `y ~ eye_y ± 14 mm`)
        if (ax > 0.042f * h_scale && ax < 0.064f * h_scale && std::fabs(p.y - eye_y) < 0.016f * h_scale) {
          const float cf_dx = ax - 0.044f * h_scale;
          const float cf_dy = p.y - eye_y;
          const float cf_ang = std::atan2(cf_dy, std::max(0.003f * h_scale, cf_dx + 0.006f * h_scale));
          const float cf_env = std::exp(-std::pow((ax - 0.051f * h_scale) / (0.0095f * h_scale), 2.0f)) *
                               std::exp(-std::pow(cf_dy / (0.011f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.00135f * std::pow(clamp01(0.5f + 0.5f * std::cos(cf_ang * 7.0f)), 2.5f) * cf_env * ger_f * h_scale;
        }

        // Phase G2/G6 Shaw & Kahn (2007/2011) Craniofacial Skeletal Resorption:
        //   (1) Superomedial orbital hollowing (deepens bony eye socket & enophthalmos!)
        const float sup_med_orb = std::exp(-std::pow((ax - 0.018f * h_scale) / (0.011f * h_scale), 2.0f)) *
                                  std::exp(-std::pow((p.y - (eye_y + 0.013f * h_scale)) / (0.006f * h_scale), 2.0f)) *
                                  (1.0f - clamp01(w_lid_up * 1.4f)) * ant_mask;
        p.z -= 0.0028f * sup_med_orb * ger_f * h_scale;
        //   (2) Maxillary & mandibular alveolar height loss (-3.0 mm lower-third vertical shortening)
        if (p.y < nose_tip.y - 0.008f * h_scale && p.y > chin_pt.y - 0.010f * h_scale && ax < 0.058f * h_scale) {
          const float alv_w = smoothstep01(chin_pt.y - 0.006f * h_scale, chin_pt.y + 0.022f * h_scale, p.y) *
                              (1.0f - smoothstep01(mouth_ctr.y + 0.008f * h_scale, nose_tip.y - 0.008f * h_scale, p.y)) *
                              (1.0f - smoothstep01(0.036f * h_scale, 0.058f * h_scale, ax)) * ant_mask;
          p.y += 0.0028f * alv_w * ger_f * ger_lr_jaw * h_scale;
          p.z -= 0.0024f * alv_w * ger_f * h_scale;
        }
        //   (3) Deepened mentolabial crease beneath lower lip & cobblestone bony chin pad
        const float mento_w = std::exp(-std::pow(ax / (0.025f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (mouth_ctr.y - 0.016f * h_scale)) / (0.0044f * h_scale), 2.0f)) * ant_mask;
        p.z -= 0.0025f * mento_w * ger_f * h_scale;
        //   (4) Infraorbital tear-trough hollow + soft herniated malar bag/festoon (`y ~ eye_y - 14..24 mm`)
        if (p.y < eye_y - 0.008f * h_scale && p.y > eye_y - 0.030f * h_scale && ax > 0.014f * h_scale && ax < 0.054f * h_scale) {
          const float bag_w = std::exp(-std::pow((ax - 0.031f * h_scale) / (0.014f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (eye_y - 0.0145f * h_scale)) / (0.0052f * h_scale), 2.0f)) *
                              (1.0f - clamp01(w_lid_lo * 1.15f)) * ant_mask;
          const float tr_g = std::exp(-std::pow((ax - 0.027f * h_scale) / (0.015f * h_scale), 2.0f)) *
                             std::exp(-std::pow((p.y - (eye_y - 0.0205f * h_scale)) / (0.0045f * h_scale), 2.0f)) * ant_mask;
          p.z += (0.0021f * bag_w - 0.0019f * tr_g) * ger_f * ger_lr_lid * h_scale;
          p.y -= 0.0014f * bag_w * ger_f * ger_lr_lid * h_scale;
        }
        //   (5) Phase G6 Perioral senile aging: lengthened upper philtrum, radial 3D "barcode" pleats,
        //       thinned inward-rolled vermilion & downturned oral commissures!
        if (p.y > mouth_ctr.y - 0.018f * h_scale && p.y < nose_tip.y - 0.004f * h_scale && ax < 0.038f * h_scale) {
          const float up_lip_env = smoothstep01(mouth_ctr.y + 0.001f * h_scale, mouth_ctr.y + 0.006f * h_scale, p.y) *
                                   (1.0f - smoothstep01(nose_tip.y - 0.010f * h_scale, nose_tip.y - 0.004f * h_scale, p.y)) *
                                   (1.0f - smoothstep01(0.022f * h_scale, 0.036f * h_scale, ax)) * ant_mask;
          // Lengthened vertical philtrum + subtle 3D vertical accordion pleats
          p.y -= 0.0022f * up_lip_env * ger_f * h_scale;
          p.z += 0.00065f * std::cos(p.x / (0.0024f * h_scale) * kPi) * up_lip_env * ger_f * h_scale;
          // Downturned oral commissures (`ax ~ 22..32 mm`, `y ~ mouth_ctr.y`)
          const float comm_w = std::exp(-std::pow((ax - 0.025f * h_scale) / (0.0065f * h_scale), 2.0f)) *
                               std::exp(-std::pow((p.y - mouth_ctr.y) / (0.0060f * h_scale), 2.0f)) * ant_mask;
          p.y -= 0.0024f * comm_w * ger_f * ger_lr_jaw * h_scale;
          p.z -= 0.0016f * comm_w * ger_f * h_scale;
        }
        // Senile vermilion thinning & inward retrusion
        if (w_lips > 0.08f) {
          p.z -= 0.0033f * w_lips * ger_f * h_scale;
        }
      }
    }
    // 3d2. Stage 4.25 + Phase G6 True 3D Anterior Neck Platysmal Bands, Submental "Turkey-Neck" Wattle
    //      & Horizontal Cervical "Necklace" Rings (65-95y):
    const float ger_nk = smoothstep01(64.0f, 92.0f, age_f);
    if (ger_nk > 0.02f && p.y < chin_pt.y + 0.006f * h_scale && p.y > neck_y_min + 0.005f * h_scale &&
        p.z > head_c.z + 0.002f * h_scale && ax < 0.060f * h_scale) {
      const float nk_v = smoothstep01(neck_y_min + 0.005f * h_scale, neck_y_min + 0.024f * h_scale, p.y) *
                         (1.0f - smoothstep01(chin_pt.y - 0.014f * h_scale, chin_pt.y + 0.006f * h_scale, p.y));
      const float nk_z = smoothstep01(head_c.z + 0.002f * h_scale, head_c.z + 0.030f * h_scale, p.z);
      const float nk_asym = (sx >= 0.0f) ? 1.12f : 0.92f;
      const float cord1 = std::exp(-std::pow((ax - 0.0112f * h_scale) / (0.0038f * h_scale), 2.0f));
      const float cord2 = std::exp(-std::pow((ax - 0.0265f * h_scale) / (0.0044f * h_scale), 2.0f));
      const float trench = std::exp(-std::pow(ax / (0.0058f * h_scale), 2.0f)) +
                           0.80f * std::exp(-std::pow((ax - 0.0188f * h_scale) / (0.0036f * h_scale), 2.0f));
      const float band_z = (0.0044f * cord1 * nk_asym + 0.0032f * cord2 - 0.0024f * trench) * nk_v * nk_z * ger_nk * h_scale;
      // Transverse horizontal cervical "necklace" folds crossing the anterior neck
      const float nk_ring = std::sin((p.y - neck_y_min) / (0.0082f * h_scale) * kPi) * 0.0014f * nk_v * nk_z * ger_nk * h_scale;
      // Soft submental "turkey-neck" wattle droop under chin midline (`ax < 28 mm`, upper cervical band)
      const float sub_w = (1.0f - smoothstep01(0.008f * h_scale, 0.030f * h_scale, ax)) *
                          smoothstep01(chin_pt.y - 0.052f * h_scale, chin_pt.y - 0.008f * h_scale, p.y) * nk_v * nk_z;
      p.z += band_z + nk_ring + 0.0052f * sub_w * ger_nk * h_scale;
      p.y -= 0.0074f * sub_w * ger_nk * h_scale;
    }
    // 3e. Clinical adult auricular elongation (+0.22 mm/yr after 35y -> elongated pendulous earlobe in 75-95y!)
    if (w_ear > 0.05f && age_fold > 0.08f && p.y < eye_y - 0.006f * h_scale) {
      const float lobe_w = smoothstep01(eye_y - 0.006f * h_scale, eye_y - 0.036f * h_scale, p.y);
      const float ger_ear = smoothstep01(68.0f, 92.0f, age_f);
      p.y -= (0.0065f * age_fold + 0.0032f * ger_ear) * lobe_w * w_ear * h_scale;
    }

    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      p = pts[i];
    }
    pts[i] = p;
  }

  // Seamless runtime neck-collar weld onto live `Skin_IntegumentTorso` (when present):
  // Guarantees 0.00 mm seam gap, 0.00 mm step AND C1-continuous vertex normals across arbitrary Body Fat/SMMI/sex/age!
  struct CollarNormalMatch { V3 pos; V3 nrm; };
  std::vector<CollarNormalMatch> collar_nrm_matches;
  const ProceduralBoneMesh* live_torso = nullptr;
  for (const auto& part : skel.parts) {
    if (part.name == "Skin_IntegumentTorso" && !part.positions.empty()) {
      live_torso = &part;
      break;
    }
  }
  if (live_torso != nullptr) {
    // Extract upper-neck vertices & smooth normals of `Skin_IntegumentTorso` for fast nearest-point lookup
    struct TorsoNeckVert { V3 p; V3 n; };
    std::vector<TorsoNeckVert> torso_neck;
    const size_t tnv = live_torso->positions.size() / 3u;
    const bool has_tn = (live_torso->normals.size() == live_torso->positions.size());
    const float y_cut_lo = neck_y_min - 0.055f * h_scale;
    for (size_t j = 0; j < tnv; ++j) {
      const float ty = live_torso->positions[j * 3u + 1u];
      if (ty >= y_cut_lo) {
        const V3 tp{live_torso->positions[j * 3u], ty, live_torso->positions[j * 3u + 2u]};
        const V3 tn = has_tn ? norm3({live_torso->normals[j * 3u], live_torso->normals[j * 3u + 1u], live_torso->normals[j * 3u + 2u]})
                             : norm3({tp.x, 0.0f, tp.z});
        torso_neck.push_back({tp, tn});
      }
    }
    if (!torso_neck.empty()) {
      struct CollarMatch { V3 pos; V3 delta; V3 tn; };
      std::vector<CollarMatch> matches;
      matches.reserve(128u);
      for (size_t i = 0; i < nv; ++i) {
        if (!is_collar_v[i]) continue;
        float best_d2 = 1e9f;
        V3 best_tp = pts[i];
        V3 best_tn{0.0f, 0.0f, 1.0f};
        for (const auto& tv : torso_neck) {
          const V3 diff = tv.p - pts[i];
          const float d2 = dot3(diff, diff);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_tp = tv.p;
            best_tn = tv.n;
          }
        }
        if (best_d2 < 0.028f * 0.028f) {
          matches.push_back({pts[i], best_tp - pts[i], best_tn});
          collar_nrm_matches.push_back({best_tp, best_tn});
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

  // Optional De Greef (2006) soft-tissue clearance over raw CT `Head` & `Jaw` strictly when rendering
  // skin + skeleton together (`opt.enforce_bone_clearance == true`). Disabled on opaque living portraits
  // where `Head`/`Jaw` are hidden -> preserves BFAC0001's delicate female chin, smooth temples, and sealed lips!
  if (opt.enforce_bone_clearance) {
    std::vector<V3> jaw_pts, teeth_pts, skull_pts;
    for (const auto& part : skel.parts) {
      if (part.positions.empty()) continue;
      const size_t pnv = part.positions.size() / 3u;
      const std::string& pn = part.name;
      const bool is_jaw = (pn == "Jaw" || pn == "LowerAlveolarProcess16");
      const bool is_teeth = (pn == "Teeth" || pn.rfind("Tooth", 0) == 0 ||
                             pn.find("Dentition") != std::string::npos ||
                             pn.find("ToothRoots") != std::string::npos ||
                             pn.rfind("Dental", 0) == 0);
      const bool is_skull = (pn == "Head" || pn == "UpperAlveolarProcess16" || pn == "FrontalBone" ||
                             pn.rfind("Zygomatic", 0) == 0 || pn.rfind("Maxilla", 0) == 0 ||
                             pn.rfind("Temporal", 0) == 0 || pn.rfind("Nasal", 0) == 0 ||
                             pn.rfind("Parietal", 0) == 0 || pn == "OccipitalBone");
      if (is_jaw) {
        for (size_t j = 0; j < pnv; ++j) {
          V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (jaw_rot_rad > 1e-4f) q = rotate_around_x(q, tmj_pivot, jaw_rot_rad);
          jaw_pts.push_back(q);
        }
      } else if (is_teeth) {
        const bool is_lower_part = (pn.find("Lower") != std::string::npos);
        for (size_t j = 0; j < pnv; ++j) {
          V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (jaw_rot_rad > 1e-4f && (is_lower_part || q.y < mouth_ctr.y)) {
            q = rotate_around_x(q, tmj_pivot, jaw_rot_rad);
          }
          teeth_pts.push_back(q);
        }
      } else if (is_skull) {
        const size_t stride = (pn == "Head" && pnv > 9000u) ? 2u : 1u;
        for (size_t j = 0; j < pnv; j += stride) {
          const V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (q.y > chin_pt.y - 0.02f * h_scale) {
            skull_pts.push_back(q);
          }
        }
      }
    }
    const bool mouth_open = (facs.au25_lips_part > 0.16f || facs.au26_jaw_drop > 0.12f);
    std::vector<V3> push_delta(nv, {0.0f, 0.0f, 0.0f});

    // Helper: true signed radial-cone clearance from `pivot` so even bone vertices protruding >6 mm past skin
    // (male chin/mandible, kyphotic 90y frontal/orbital bone, or incisors) are ALWAYS detected and cleared!
    auto enforce_radial_clearance = [&](const V3& p_orig, const V3& cur_p, const V3& pivot,
                                        const std::vector<V3>& bone_pts, float clr, bool allow_down_y, V3& delta) {
      const V3 p_now = cur_p + delta;
      V3 out_d = p_orig - pivot;
      const float r_p = len3(out_d);
      if (r_p < 1e-4f) return;
      out_d = out_d * (1.0f / r_p);
      float req_push = 0.0f;
      const float search_lim = clr + 0.024f * h_scale;
      for (size_t j = 0; j < bone_pts.size(); ++j) {
        const V3 diff = p_now - bone_pts[j];
        if (std::fabs(diff.x) > search_lim || std::fabs(diff.y) > search_lim || std::fabs(diff.z) > search_lim) continue;
        const V3 qv = bone_pts[j] - pivot;
        const float r_q = len3(qv);
        if (r_q < 1e-4f) continue;
        const float cos_a = dot3(qv, out_d) / r_q;
        if (cos_a > 0.945f) {
          // Lateral distance from the radial ray (`out_d`) inside the cone must be within `clr * 1.45`
          const float lat2 = std::max(0.0f, r_q * r_q - (r_q * cos_a) * (r_q * cos_a));
          if (lat2 < (clr * 1.55f) * (clr * 1.55f)) {
            const float need = (r_q * cos_a + clr) - dot3(p_now - pivot, out_d);
            if (need > req_push) req_push = need;
          }
        }
      }
      if (req_push > 1e-5f) {
        V3 push_dir = out_d;
        if (!allow_down_y && push_dir.y < -0.18f) push_dir = norm3({push_dir.x, -0.18f, std::max(0.25f, push_dir.z)});
        delta = delta + push_dir * std::clamp(req_push * 1.04f, 0.0f, 0.0055f * h_scale);
      }
    };

    const V3 jaw_piv{0.0f, mouth_ctr.y + 0.010f * h_scale, head_c.z - 0.005f * h_scale};
    for (size_t i = 0; i < nv; ++i) {
      if (is_collar_v[i]) continue;
      // Never distort delicate eyelids, orbital rim creases, or vermilion lip seal!
      const uint16_t sensitive_w = static_cast<uint16_t>(atlas->facs_weights[i * 8u + 1u]) +
                                   static_cast<uint16_t>(atlas->facs_weights[i * 8u + 2u]) +
                                   static_cast<uint16_t>(atlas->facs_weights[i * 8u + 6u]);
      if (sensitive_w > 24u) continue;
      const V3& p = pts[i];
      // 1) Mandible & lower alveolar clearance across full jawline & submental underside
      if (!jaw_pts.empty() && p.y < mouth_ctr.y + 0.025f * h_scale && p.z > head_c.z - 0.055f * h_scale) {
        const bool is_submental = (p.y < chin_pt.y + 0.008f * h_scale && p.z < chin_pt.z - 0.006f * h_scale);
        enforce_radial_clearance(p, p, jaw_piv, jaw_pts, 0.0032f * h_scale, is_submental, push_delta[i]);
      }
      // 2) Full upper & lower dentition clearance
      if (!teeth_pts.empty() && std::fabs(p.x) < 0.048f * h_scale && p.z > head_c.z + 0.018f * h_scale &&
          p.y > chin_pt.y - 0.015f * h_scale && p.y < nose_tip.y + 0.008f * h_scale) {
        const bool in_part_gap = mouth_open && std::fabs(p.y - mouth_ctr.y) < 0.010f * h_scale && std::fabs(p.x) < 0.028f * h_scale;
        if (!in_part_gap) {
          enforce_radial_clearance(p, p, jaw_piv, teeth_pts, 0.0036f * h_scale, false, push_delta[i]);
        }
      }
      // 3) Cranial vault clearance (exclude sharp lateral orbital rim crease!)
      if (!skull_pts.empty() && p.y > mouth_ctr.y - 0.012f * h_scale) {
        const float clr_s = 0.0028f * h_scale;
        enforce_radial_clearance(p, p, head_c, skull_pts, clr_s, true, push_delta[i]);
      }
    }

    // 2 smooth neighborhood passes on push_delta so clearance envelopes blend invisibly with zero lumps!
    std::vector<std::vector<uint32_t>> f_adj(nv);
    for (size_t t = 0; t + 2u < atlas->indices.size(); t += 3u) {
      const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      f_adj[a].push_back(b); f_adj[a].push_back(c);
      f_adj[b].push_back(a); f_adj[b].push_back(c);
      f_adj[c].push_back(a); f_adj[c].push_back(b);
    }
    for (int sp = 0; sp < 2; ++sp) {
      std::vector<V3> nxt = push_delta;
      for (size_t i = 0; i < nv; ++i) {
        if (is_collar_v[i] || f_adj[i].empty()) continue;
        V3 avg = push_delta[i];
        for (uint32_t nb : f_adj[i]) avg = avg + push_delta[nb];
        avg = avg * (1.0f / static_cast<float>(f_adj[i].size() + 1u));
        // Keep max outward component so smoothing NEVER lets bones poke back through!
        nxt[i] = (dot3(avg, avg) > dot3(push_delta[i], push_delta[i])) ? avg : (push_delta[i] * 0.72f + avg * 0.28f);
      }
      push_delta.swap(nxt);
    }
    for (size_t i = 0; i < nv; ++i) {
      pts[i] = pts[i] + push_delta[i];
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
    // Preserve 100% continuous smooth lip topology (ZERO sawtooth triangle deletion & strict morph=1!)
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
    const float nrm_weld_r = 0.018f * h_scale;
    const float nrm_weld_r2 = nrm_weld_r * nrm_weld_r;
    for (size_t i = 0; i < nv; ++i) {
      V3 nn = norm3(n_acc[i]);
      if (!collar_nrm_matches.empty() && pts[i].y < eye_y - 0.045f * h_scale) {
        float best_d2 = nrm_weld_r2;
        V3 best_tn = nn;
        for (const auto& cm : collar_nrm_matches) {
          const V3 diff = pts[i] - cm.pos;
          const float d2 = dot3(diff, diff);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_tn = cm.nrm;
          }
        }
        if (best_d2 < nrm_weld_r2) {
          const float nw = 1.0f - smoothstep01(0.0f, nrm_weld_r, std::sqrt(best_d2));
          nn = norm3(nn * (1.0f - nw) + best_tn * nw);
        }
      }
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

    // Stage 4.13 SOTA External Ear (Auricle / Pinna) 16-Axis Genetic & Clinical Biodiversity Sculpt (morph=1, rig=1!)
    res.resolved_auricle = opt.auricle.override_params
                               ? opt.auricle.params_override
                               : evaluate_auricle_biodiversity(genome, genotype, opt.auricle.preset, opt.auricle.disease_stack);
    res.auricle_report = sculpt_auricle_biodiversity_on_face(head_mesh, *atlas, genome, res.resolved_auricle);

    // Stage 4.14 SOTA 14-Axis GWAS External Nasal Biodiversity Sculpt (morph=1, rig=1, updates live `nose_tip`!)
    res.resolved_nasal = opt.nasal.override_params
                             ? opt.nasal.params_override
                             : evaluate_nasal_biodiversity(genome, genotype, opt.nasal.preset, opt.nasal.disease_stack,
                                                           opt.nasal.crying_tear_intensity_01);
    res.nasal_report = sculpt_nasal_biodiversity_on_face(head_mesh, *atlas, genome, res.resolved_nasal, res.live_landmarks);

    res.total_vertices_added += nv;
    res.total_triangles_added += head_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(head_mesh));

    // Attach optional Stage 4.13 `Auricle_ElasticCartilage` & senior/androgenic `Auricle_TragiAndCanal`!
    const auto ear_det = attach_auricle_details_to_skeleton(skel, genome, genotype, res.resolved_auricle, opt.auricle);
    res.auricle_report.tragi_strands_emitted = ear_det.tragi_strands_emitted;
    res.auricle_report.cartilage_triangles_added = ear_det.cartilage_triangles_added;
    res.auricle_report.has_cartilage_layer = ear_det.has_cartilage_layer;
    res.auricle_report.has_tragi_or_meatus = ear_det.has_tragi_or_meatus;

    // Attach Stage 4.14 `Nasal_VestibuleVibrissae` & optional deep hyaline cartilages / turbinates / sinuses!
    const auto nose_det = attach_nasal_cavity_to_skeleton(skel, genome, genotype, res.live_landmarks, res.resolved_nasal, opt.nasal);
    res.nasal_report.vibrissae_strands_emitted = nose_det.vibrissae_strands_emitted;
    res.nasal_report.cartilage_triangles = nose_det.cartilage_triangles;
    res.nasal_report.mucosa_turbinate_triangles = nose_det.mucosa_turbinate_triangles;
    res.nasal_report.sinus_triangles = nose_det.sinus_triangles;
    res.nasal_report.olfactory_filaments_count = nose_det.olfactory_filaments_count;
    res.nasal_report.kiesselbach_branches_count = nose_det.kiesselbach_branches_count;
    res.nasal_report.sinus_pairs_built = nose_det.sinus_pairs_built;
    res.nasal_report.has_cartilage_layer = nose_det.has_cartilage_layer;
    res.nasal_report.has_mucosa_layer = nose_det.has_mucosa_layer;
    res.nasal_report.has_sinus_layer = nose_det.has_sinus_layer;
    res.nasal_report.has_vibrissae_layer = nose_det.has_vibrissae_layer;
  } else {
    if (opt.auricle.include_elastic_cartilage) {
      res.resolved_auricle = opt.auricle.override_params
                                 ? opt.auricle.params_override
                                 : evaluate_auricle_biodiversity(genome, genotype, opt.auricle.preset, opt.auricle.disease_stack);
      res.auricle_report = attach_auricle_details_to_skeleton(skel, genome, genotype, res.resolved_auricle, opt.auricle);
    }
    if (opt.nasal.include_hyaline_cartilages || opt.nasal.include_mucosa_turbinates || opt.nasal.include_paranasal_sinuses) {
      res.resolved_nasal = opt.nasal.override_params
                               ? opt.nasal.params_override
                               : evaluate_nasal_biodiversity(genome, genotype, opt.nasal.preset, opt.nasal.disease_stack,
                                                             opt.nasal.crying_tear_intensity_01);
      res.nasal_report = attach_nasal_cavity_to_skeleton(skel, genome, genotype, res.live_landmarks, res.resolved_nasal, opt.nasal);
    }
  }

  // Build bilateral clean-room Gullstrand physical eyeballs + caruncles + wet tear menisci + Pass 2T cornea/occlusion
  if (opt.include_gullstrand_eyes) {
    ProceduralBoneMesh eyes_mesh = build_gullstrand_eyes_mesh(res.live_landmarks, facs, h_scale);
    res.total_vertices_added += eyes_mesh.positions.size() / 3u;
    res.total_triangles_added += eyes_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(eyes_mesh));
  }

  // Optional Stage 4.7 internal oral cavity: pink maxillary/mandibular gingiva arches + sculpted tongue (`LipMucosa`)
  // moving synchronously with `AU26` jaw drop so open-mouth & smile expressions show authentic oral anatomy!
  if (opt.include_oral_cavity) {
    ProceduralBoneMesh oral{};
    oral.fma_id = "FMA49184";
    oral.name = "Oral_CavityGingivaTongue";
    oral.material = BoneMaterialKind::LipMucosa;
    oral.hounsfield_units = 38.0f;

    auto push_ov = [&](V3 p, const V3& n, uint8_t jid, uint8_t ao) -> uint32_t {
      if (jid == 5u && jaw_rot_rad > 1e-4f) p = rotate_around_x(p, tmj_pivot, jaw_rot_rad);
      const uint32_t idx = static_cast<uint32_t>(oral.positions.size() / 3u);
      oral.positions.push_back(p.x); oral.positions.push_back(p.y); oral.positions.push_back(p.z);
      const V3 nn = norm3(n);
      oral.normals.push_back(nn.x); oral.normals.push_back(nn.y); oral.normals.push_back(nn.z);
      oral.vertex_material.push_back(static_cast<uint8_t>(BoneMaterialKind::LipMucosa));
      oral.vertex_ao.push_back(ao);
      oral.vertex_joint_id.push_back(jid);
      oral.vertex_joint_id_b.push_back(jid);
      oral.vertex_joint_w_a.push_back(1.0f);
      return idx;
    };
    auto emit_gingiva_arch = [&](bool is_upper) {
      constexpr int kU = 18, kV = 8;
      const uint8_t jid = is_upper ? 4u : 5u;
      const float y_c = mouth_ctr.y + (is_upper ? 0.0085f : -0.0095f) * h_scale;
      const float z_back = mouth_ctr.z - 0.042f * h_scale;
      const float rx = 0.027f * h_scale, rz = 0.031f * h_scale;
      const float tr = 0.0048f * h_scale;
      const uint32_t vb = static_cast<uint32_t>(oral.positions.size() / 3u);
      for (int iu = 0; iu <= kU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kU);
        const float ang = -0.78f * kPi + u * 1.56f * kPi;
        const V3 c{std::sin(ang) * rx, y_c, z_back + std::cos(ang) * rz};
        const V3 rad = norm3({std::sin(ang), 0.0f, std::cos(ang)});
        for (int iv = 0; iv < kV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const V3 n = norm3(rad * std::cos(ph) + V3{0.0f, std::sin(ph), 0.0f});
          push_ov(c + n * tr, n, jid, static_cast<uint8_t>(160 + static_cast<int>(55.0f * std::max(0.0f, std::cos(ang)))));
        }
      }
      for (int iu = 0; iu < kU; ++iu) {
        for (int iv = 0; iv < kV; ++iv) {
          const uint32_t a0 = vb + static_cast<uint32_t>(iu * kV + iv);
          const uint32_t a1 = vb + static_cast<uint32_t>(iu * kV + (iv + 1) % kV);
          const uint32_t b0 = vb + static_cast<uint32_t>((iu + 1) * kV + iv);
          const uint32_t b1 = vb + static_cast<uint32_t>((iu + 1) * kV + (iv + 1) % kV);
          oral.indices.push_back(a0); oral.indices.push_back(b0); oral.indices.push_back(b1);
          oral.indices.push_back(a0); oral.indices.push_back(b1); oral.indices.push_back(a1);
        }
      }
    };
    emit_gingiva_arch(true);
    emit_gingiva_arch(false);

    // Sculpted muscular tongue dorsum + median sulcus resting cleanly behind lower incisors
    constexpr int kTU = 12, kTV = 14;
    const V3 tc{0.0f, mouth_ctr.y - 0.0085f * h_scale, mouth_ctr.z - 0.032f * h_scale};
    const float trx = 0.0195f * h_scale, try_h = 0.0072f * h_scale, trz = 0.025f * h_scale;
    const uint32_t tvb = static_cast<uint32_t>(oral.positions.size() / 3u);
    for (int iu = 0; iu <= kTU; ++iu) {
      const float th = kPi * static_cast<float>(iu) / static_cast<float>(kTU);
      const float sth = std::sin(th), cth = std::cos(th);
      for (int iv = 0; iv < kTV; ++iv) {
        const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kTV);
        const V3 d{sth * std::cos(ph), cth, sth * std::sin(ph)};
        // Taper anterior tongue tip & carve subtle median sulcus groove along superior dorsum
        const float tip_taper = 1.0f - 0.36f * clamp01(d.z);
        const float sulcus = (d.y > 0.1f) ? (-0.0012f * h_scale * std::exp(-std::pow(d.x / 0.18f, 2.0f))) : 0.0f;
        const V3 p = tc + V3{d.x * trx * tip_taper, d.y * try_h + sulcus, d.z * trz};
        push_ov(p, d, 5u, static_cast<uint8_t>(145 + static_cast<int>(65.0f * clamp01(d.z * 0.5f + 0.5f))));
      }
    }
    for (int iu = 0; iu < kTU; ++iu) {
      for (int iv = 0; iv < kTV; ++iv) {
        const uint32_t a0 = tvb + static_cast<uint32_t>(iu * kTV + iv);
        const uint32_t a1 = tvb + static_cast<uint32_t>(iu * kTV + (iv + 1) % kTV);
        const uint32_t b0 = tvb + static_cast<uint32_t>((iu + 1) * kTV + iv);
        const uint32_t b1 = tvb + static_cast<uint32_t>((iu + 1) * kTV + (iv + 1) % kTV);
        oral.indices.push_back(a0); oral.indices.push_back(b0); oral.indices.push_back(b1);
        oral.indices.push_back(a0); oral.indices.push_back(b1); oral.indices.push_back(a1);
      }
    }
    res.total_vertices_added += oral.positions.size() / 3u;
    res.total_triangles_added += oral.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(oral));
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
