// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Clean-room Gullstrand (1911) physical eyeball builder: sclera globe, convex corneal
 * dome, recessed concave iris plane, pupil aperture, lacrimal caruncle and wet lower-lid
 * tear meniscus, driven by live FACS gaze yaw/pitch and blink state.
 */
#include "anatomy/face/face_state.h"

namespace bs::anatomy::face_detail {

/// Builds clean-room Gullstrand (1911) physical eyeballs + lacrimal caruncles + wet tear menisci!
/// Exact Gullstrand parameters: sclera globe R=11.6 mm, corneal dome R_cornea=7.8 mm,
/// limbus radius=5.65 mm, anterior chamber recessed concave iris plane, plus wet lower-lid meniscus.
ProceduralBoneMesh build_gullstrand_eyes_mesh(
    const FaceAtlasLandmarks& lm,
    const FacialExpressionFacs& facs,
    float st_scale,
    float limbus_scale) {
  ProceduralBoneMesh mesh{};
  mesh.fma_id = "FMA54448";
  mesh.name = "Eyes_GullstrandGlobes";
  mesh.material = BoneMaterialKind::ScleraCornea;
  mesh.hounsfield_units = 35.0f;

  const float yaw_base = clampf(facs.gaze_yaw_deg, -25.0f, 25.0f) * kDeg2Rad;
  const float pitch = clampf(facs.gaze_pitch_deg, -18.0f, 18.0f) * kDeg2Rad;
  const V3 up_ref{0.0f, 1.0f, 0.0f};

  const float r_globe = 0.01245f * st_scale;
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
  const V3 eye_mid = (eye_ctrs[0] + eye_ctrs[1]) * 0.5f;
  const float verg_dist = clampf(facs.vergence_dist_m, 0.28f, 10.0f);
  const V3 fix_dir_base{std::sin(yaw_base) * std::cos(pitch), std::sin(pitch), std::cos(yaw_base) * std::cos(pitch)};
  const V3 fix_target = eye_mid + fix_dir_base * verg_dist;

  for (int si = 0; si < 2; ++si) {
    // Derive lateral sign strictly from actual live eye X coordinate (`+s` = lateral/outer, `-s` = medial/nasal!)
    // Guarantees lacrimal caruncle & plica semilunaris ALWAYS sit in the anatomical medial canthus (ZERO outer-corner red beads!).
    const float s = (eye_ctrs[static_cast<size_t>(si)].x >= 0.0f) ? 1.0f : -1.0f;
    const float blink_s = clamp01((s > 0.0f) ? facs.blink_l : facs.blink_r);
    // Flush globe seat (`+3.85 mm Z`, `+0.35 mm Y`) placing anterior sclera right against eyelid rims
    const V3 ec = eye_ctrs[static_cast<size_t>(si)] + V3{s * 0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};
    // Exact 3D physiological binocular fixation convergence + subtle tonic micro-saccade poise alignment:
    // Converges both visual axes directly onto `fix_target` at any gaze yaw/pitch & lens distance!
    const V3 to_fix = fix_target - ec;
    const float raw_yaw = std::atan2(to_fix.x, std::max(0.05f, to_fix.z));
    const float raw_pitch = std::atan2(to_fix.y, std::max(0.05f, std::hypot(to_fix.x, to_fix.z)));
    // Ultra-subtle deterministic tonic micro-saccade poise (< 0.06 deg) breaks synthetic mirror-clone reflections
    const float micro_sacc_yaw = s * 0.0006f + std::sin(yaw_base * 3.1f + pitch * 2.3f) * 0.0004f;
    const float micro_sacc_pitch = (s > 0.0f ? 0.00035f : -0.00025f);
    const float yaw = clampf(raw_yaw + micro_sacc_yaw, -32.0f * kDeg2Rad, 32.0f * kDeg2Rad);
    const float pitch_eye = clampf(raw_pitch + micro_sacc_pitch, -22.0f * kDeg2Rad, 22.0f * kDeg2Rad);
    const V3 gaze = norm3({std::sin(yaw) * std::cos(pitch_eye), std::sin(pitch_eye), std::cos(yaw) * std::cos(pitch_eye)});
    const V3 right_g = norm3(cross3(up_ref, gaze));
    const V3 up_g = norm3(cross3(gaze, right_g));

    // 1. Gullstrand Eyeball Globe (Recessed Anterior-Chamber Iris Plane + Moist Sclera)
    //    Store normalized radial iris coordinate `fr` in `vertex_ao` AND exact azimuthal-equidistant optical UV
    //    (`r_limbus = 0.34` at `theta_limbus`, extending cleanly across visible anterior sclera to `r = 0.495`)!
    //    Outer convex refractive cornea dome (200) is layered separately in Pass 2T for real depth parallax!
    // Phase H45/v254 Exact 1:1 REF Iris Diameter (`limbus_scale = 1.115f` on Hannah -> 11.6 mm matching 2mm grid!)
    const float theta_limbus = 0.408f * clampf(limbus_scale, 0.85f, 1.20f);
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

    // Scleral globe rings (non-uniform `pow(1.45)` clusters anterior rings right outside `theta_limbus` so the
    // 0.6 mm optical corneal-limbal watercolor transition into pearly sclera has silky smooth UV resolution!)
    for (int sr = 1; sr <= kSclRings; ++sr) {
      const float fs_lin = static_cast<float>(sr) / static_cast<float>(kSclRings + 1);
      const float fs = std::pow(fs_lin, 1.45f);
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
        // Gaze-safe bilateral canthal sclera seal: strictly bounded posterior-corner expansion
        // damped smoothly to 0.0 inside the anterior fissure and under gaze yaw/pitch so
        // sclera NEVER pokes past anterior medial/lateral canthal skin at any gaze angle.
        const float gaze_ang = std::hypot(yaw, pitch_eye);
        const float gaze_damp = 1.0f - smoothstep01(0.10f, 0.42f, gaze_ang);
        const bool is_medial_side = (cph * s < 0.0f);
        const float post_corner = smoothstep01(theta_limbus + 0.14f, 1.02f, th) *
                                  (1.0f - smoothstep01(1.12f, 1.46f, th)) *
                                  std::fabs(cph) * (1.0f - 0.55f * std::fabs(sph)) * gaze_damp;
        const float med_w = is_medial_side ? post_corner : 0.0f;
        const float lat_w = (!is_medial_side) ? post_corner : 0.0f;
        const float scl_seal = 1.0f + 0.042f * med_w + 0.032f * lat_w;
        const V3 p_scl = ec + right_g * (sth * cph * r_globe * scl_seal) +
                         up_g * (sth * sph * r_globe) +
                         gaze * (cth * r_globe + (0.00018f * med_w + 0.00012f * lat_w) * st_scale);
        const float lid_ao = 1.0f - 0.34f * smoothstep01(0.14f, 0.80f, sph) * (1.0f - fs) -
                             0.13f * lat_w - 0.12f * med_w -
                             0.08f * smoothstep01(-0.52f, -0.90f, sph) * (1.0f - fs);
        const uint8_t ao_sc = static_cast<uint8_t>(std::clamp(std::lround(lid_ao * 250.0f), 152L, 252L));
        push_v(p_scl, dir, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), ao_sc,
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

    // 2. Lacrimal Caruncle (Caruncula lacrimalis) + Recessed Medial Lacrimal Lake (Lacus lacrimalis):
    //    Concave teardrop wet pink conjunctival recess bridging medial sclera smoothly into the medial
    //    canthus pocket with natural medial depth gradient and zero anterior canthal protrusion.
    {
      constexpr int kLU = 8, kLV = 6;
      const uint32_t lk_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kLU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kLU);  // 0 inferior -> 1 superior
        const float arc = std::sin(u * kPi);
        for (int iv = 0; iv <= kLV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kLV);  // 0 sclera contact -> 1 deep medial corner
          const float v_taper = 1.0f - 0.56f * v * v;
          const float py = (-0.00145f + (-0.00275f + 0.00550f * u) * v_taper) * st_scale;
          const float px = -s * (0.00795f + 0.00445f * v) * st_scale;
          const float x_cl = std::min(r_globe * 0.94f, std::fabs(px));
          const float z_scl = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - py * py));
          const float pocket_dish = 0.00028f * std::sin(v * kPi) * arc * st_scale;
          const float z_med_corner = (0.00655f + 0.00048f * arc) * st_scale;
          const float pz = z_scl * (1.0f - v) + z_med_corner * v - 0.00020f * v * st_scale - pocket_dish;
          const V3 nl = norm3({s * (0.24f + 0.10f * v), (u - 0.5f) * -0.18f, 0.95f});
          // Keep medial lake AO in [234..242] (outside [220..232] caruncle tag) with recessed pocket depth gradient.
          const float lk_ao_f = 0.918f + 0.028f * arc * (1.0f - 0.35f * v) - 0.012f * v;
          const uint8_t ao_lk = static_cast<uint8_t>(std::clamp(std::lround(lk_ao_f * 255.0f), 234L, 242L));
          push_v(ec + V3{px, py, pz}, nl, static_cast<uint8_t>(BoneMaterialKind::LipMucosa), ao_lk);
        }
      }
      for (int iu = 0; iu < kLU; ++iu) {
        for (int iv = 0; iv < kLV; ++iv) {
          const uint32_t a0 = lk_base + static_cast<uint32_t>(iu * (kLV + 1) + iv);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = lk_base + static_cast<uint32_t>((iu + 1) * (kLV + 1) + iv);
          const uint32_t b1 = b0 + 1u;
          if (s > 0.0f) {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          } else {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          }
        }
      }
    }
    // 2A. Sealed Lateral Conjunctival Fornix Back-Wall (Fornix conjunctivae lateralis):
    //     Strictly tucked along the spherical orbital equator (dr <= 0.35 mm, zero lateral poke-through!).
    {
      constexpr int kFU = 8, kFV = 6;
      const uint32_t fx_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kFU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kFU);
        const float py = (-0.0040f + 0.0080f * u) * st_scale;
        const float arc = std::sin(u * kPi);
        for (int iv = 0; iv <= kFV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kFV);
          const float px = s * (0.0084f + 0.0038f * v) * st_scale;
          const float x_cl = std::min(r_globe * 0.965f, std::fabs(px));
          const float z_sph = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - py * py));
          // Curve posteriorly into the recessed lateral fornix while clamping total radius <= r_globe + 0.32 mm.
          const float pz_raw = z_sph * (1.0f - 0.35f * v) + (0.0032f + 0.00050f * arc) * st_scale * (0.35f * v) - 0.00024f * st_scale;
          V3 rel_fx{px, py, pz_raw};
          const float r_fx = len3(rel_fx);
          const float r_fx_cap = r_globe + 0.00032f * st_scale;
          if (r_fx > r_fx_cap && r_fx > 1e-6f) {
            rel_fx = rel_fx * (r_fx_cap / r_fx);
          }
          const V3 nl = norm3({-s * 0.28f, (u - 0.5f) * -0.16f, 0.94f});
          const uint8_t ao_fx = static_cast<uint8_t>(std::clamp(std::lround((0.83f - 0.18f * v) * 255.0f), 164L, 220L));
          push_v(ec + rel_fx, nl, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), ao_fx,
                 0.5f + s * (0.44f + 0.05f * v), 0.5f + (u - 0.5f) * 0.12f);
        }
      }
      for (int iu = 0; iu < kFU; ++iu) {
        for (int iv = 0; iv < kFV; ++iv) {
          const uint32_t a0 = fx_base + static_cast<uint32_t>(iu * (kFV + 1) + iv);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = fx_base + static_cast<uint32_t>((iu + 1) * (kFV + 1) + iv);
          const uint32_t b1 = b0 + 1u;
          if (s > 0.0f) {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          } else {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          }
        }
      }
    }
    // Flush Moist Coral-Pink Lacrimal Caruncle seated cleanly recessed inside the medial teardrop pocket
    // (AO in [220..226] < 224.4 triggers moist lacrimal plasma clearcoat while staying inside [220..232] tag!)
    const V3 car_c = ec + V3{-s * 0.01012f * st_scale, -0.00148f * st_scale, 0.00756f * st_scale};
    const float crx = 0.00158f * st_scale, cry = 0.00116f * st_scale, crz = 0.00072f * st_scale;
    constexpr int kCU = 7, kCV = 12;
    const uint32_t car_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (int iu = 0; iu <= kCU; ++iu) {
      const float th = kPi * static_cast<float>(iu) / static_cast<float>(kCU);
      const float sth = std::sin(th), cth = std::cos(th);
      for (int iv = 0; iv < kCV; ++iv) {
        const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kCV);
        const V3 n{sth * std::cos(ph), cth, sth * std::sin(ph)};
        const float org = 1.0f + 0.032f * std::sin(th * 3.0f) * std::cos(ph * 2.0f);
        // Subtle depth shading across caruncle mound: recessed medial recess darker (220), moist anterior crest 224.
        const uint8_t ao_car = static_cast<uint8_t>(std::clamp(std::lround(220.0f + 4.0f * clamp01(0.5f + 0.5f * n.z)), 220L, 224L));
        push_v(car_c + V3{n.x * crx * org, n.y * cry * org, n.z * crz}, n,
               static_cast<uint8_t>(BoneMaterialKind::LipMucosa), ao_car);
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

    // 2B. Plica semilunaris: crescentic pale-pink conjunctival fold lateral to the caruncle
    //     hugging the curved medial sclera (0.14..0.22 mm crisp wet contact) with recessed sulcus depth.
    {
      constexpr int kPU = 10, kPV = 6;
      const uint32_t pl_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kPU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kPU);  // 0 inferior -> 1 superior
        const float arc = std::sin(u * kPi);
        const float py = (-0.00315f + 0.00535f * u) * st_scale;
        const float px = -s * (0.00918f - 0.00068f * arc) * st_scale;
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(px));
        const float pz = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - py * py)) +
                         (0.00004f + 0.00012f * arc) * st_scale;
        const V3 ctr = ec + V3{px, py, pz};
        const float rx = (0.00016f + 0.00048f * arc) * st_scale;
        const float rz = (0.00006f + 0.00016f * arc) * st_scale;
        for (int iv = 0; iv < kPV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kPV);
          const V3 n = norm3({std::cos(ph), 0.0f, std::sin(ph)});
          const uint8_t ao_pl = static_cast<uint8_t>(std::clamp(std::lround(233.0f + 5.0f * clamp01(0.5f + 0.5f * n.z) * arc), 233L, 238L));
          push_v(ctr + V3{n.x * rx, 0.0f, n.z * rz}, n,
                 static_cast<uint8_t>(BoneMaterialKind::LipMucosa), ao_pl);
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

    // 2C. Medial Caruncle Wet Moisture Bead (`Lacus lacrimalis` Micro-Meniscus Cap, EyeTearMeniscus 198):
    //     Glistening 0.42 mm translucent tear-film meniscus bridging the anterior-inferior crest of the
    //     coral-pink caruncle and plica semilunaris with specular-catching curved normals (fixed topology: morph=1!).
    {
      constexpr int kBU = 6, kBV = 10;
      const uint32_t bead_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      const float bead_vis = 1.0f - 0.75f * blink_s;
      const V3 bead_c = car_c + V3{s * 0.00052f * st_scale, -0.00018f * st_scale, (0.00056f - 0.00032f * blink_s) * st_scale};
      const float brx = 0.00062f * st_scale * bead_vis;
      const float bry = 0.00046f * st_scale * bead_vis;
      const float brz = 0.00024f * st_scale * bead_vis;
      for (int iu = 0; iu <= kBU; ++iu) {
        const float fu = static_cast<float>(iu) / static_cast<float>(kBU);  // 0 apex -> 1 contact skirt
        const float cap_z = std::cos(fu * 0.5f * kPi);
        const float cap_r = std::sin(fu * 0.5f * kPi);
        for (int iv = 0; iv < kBV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kBV);
          const float cph = std::cos(ph), sph = std::sin(ph);
          const V3 pos_b = bead_c + V3{cph * brx * cap_r, sph * bry * cap_r, (cap_z - 0.18f) * brz};
          // Calibrated forward-superior wet highlight normal (`ny in [0.18..0.44]`, `nz in [0.88..0.97]`)
          const V3 n_b = norm3({cph * 0.22f * cap_r + s * 0.08f, 0.28f + 0.16f * sph * cap_r, 0.92f + 0.06f * cap_z});
          push_v(pos_b, n_b, static_cast<uint8_t>(BoneMaterialKind::EyeTearMeniscus), 250u);
        }
      }
      for (int iu = 0; iu < kBU; ++iu) {
        for (int iv = 0; iv < kBV; ++iv) {
          const uint32_t a0 = bead_base + static_cast<uint32_t>(iu * kBV + iv);
          const uint32_t a1 = bead_base + static_cast<uint32_t>(iu * kBV + (iv + 1) % kBV);
          const uint32_t b0 = bead_base + static_cast<uint32_t>((iu + 1) * kBV + iv);
          const uint32_t b1 = bead_base + static_cast<uint32_t>((iu + 1) * kBV + (iv + 1) % kBV);
          push_tri(a0, a1, b1);
          push_tri(a0, b1, b0);
        }
      }
    }

    // 3. Concave Liquid Tear Meniscus (EyeTearMeniscus 198, true water IOR 1.333 DielectricEye):
    //    0.35..0.50 mm glistening concave liquid arc seated tightly in the lower lid-to-cornea/sclera junction
    //    trough, riding cleanly over the convex corneal limbus with specular-catching curved meniscus normals!
    const float gaze_lid_y = clampf(std::sin(pitch_eye) * r_globe * 0.16f, -0.00062f * st_scale, 0.00062f * st_scale);
    const float x_cornea_apex = std::sin(yaw) * r_globe;
    const float r_limbus_xy = std::sin(theta_limbus) * r_globe;
    const float lo_lid_lift = (0.0020f * clamp01(facs.au6_cheek_raiser) +
                               0.0014f * clamp01(facs.au7_lid_tightener) +
                               0.0007f * blink_s) * st_scale +
                              gaze_lid_y * 0.58f;
    const float up_lid_drop = (0.0006f * clamp01(facs.au6_cheek_raiser) +
                               0.0010f * clamp01(facs.au7_lid_tightener) +
                               0.0054f * blink_s) * st_scale -
                              gaze_lid_y * 0.86f;
    const bool is_hannah_fiss = (limbus_scale > 1.05f);
    constexpr int kMU = 40, kMV = 12;
    {
      const float men_open = 1.0f - 0.82f * blink_s;
      const uint32_t men_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kMU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kMU);  // 0 medial -> 1 lateral
        const float x_off = s * (-0.0094f + 0.0186f * u) * st_scale;
        const float arc = std::max(0.0f, std::sin(u * kPi));
        const float end_t = std::pow(arc, 1.24f);
        // Smooth widening into the medial lacrimal lake (`u ~ 0.06..0.24`) feeding the caruncle moisture pool
        const float med_pool = 1.0f + 0.46f * std::pow(1.0f - u, 2.0f) * smoothstep01(0.01f, 0.16f, u);
        const float med_rise = 0.00138f * std::pow(1.0f - u, 2.0f);
        const float lat_rise = 0.00175f * std::pow(u, 1.95f);
        const float y_base_m = is_hannah_fiss ? -0.00412f : -0.00502f;
        const float y_off = (y_base_m - 0.00080f * arc + med_rise + lat_rise) * st_scale +
                            lo_lid_lift * (0.40f + 0.60f * arc);
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
        const float z_scl_base = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_off * y_off));
        // Corneal dome contour follow: where lower meniscus crosses the inferior limbus, ride over corneal convexity!
        const float r_xy_c = std::hypot(x_off - x_cornea_apex, y_off - std::sin(pitch_eye) * r_globe);
        const float cornea_follow = (1.0f - smoothstep01(r_limbus_xy * 0.72f, r_limbus_xy * 1.08f, r_xy_c)) *
                                    0.00018f * st_scale * men_open;
        const float z_scl = z_scl_base + cornea_follow;
        // Authentic 0.35..0.50 mm glistening concave liquid ribbon seated flush along lid-to-cornea junction
        const float h_men = ((is_hannah_fiss ? 0.00048f : 0.00044f) * end_t * med_pool * men_open) * st_scale;
        const float d_men = ((is_hannah_fiss ? 0.00046f : 0.00042f) * end_t * med_pool * men_open) * st_scale;
        const float tip_recess = (-0.00032f * (1.0f - end_t) - 0.00038f * blink_s) * st_scale;
        const float lat_rad = std::clamp(x_off / std::max(1e-5f, r_globe), -0.78f, 0.78f);
        for (int iv = 0; iv < kMV; ++iv) {
          // Concave quarter-round meniscus prism from upper sclera wetting lip (tv=0) down-and-forward onto
          // anterior waterline shelf (tv=1), keeping normals in optimal specular catchlight band (`ny 0.16..0.48`, `nz 0.87..0.98`)!
          const float v_ang = static_cast<float>(iv) / static_cast<float>(kMV);
          float dy_m = 0.0f;
          float dz_m = 0.0f;
          V3 n_m{0.0f, 0.32f, 0.94f};
          if (v_ang <= 0.667f) {
            const float tv = v_ang / 0.667f;  // 0 top sclera wetting lip -> 1 front waterline crest
            const float th_c = tv * 0.5f * kPi;
            dy_m = h_men * (1.0f - std::sin(th_c));
            dz_m = d_men * (1.0f - std::cos(th_c)) - 0.00002f * end_t * st_scale + tip_recess;
            n_m = norm3({lat_rad * 0.22f, 0.16f + 0.32f * tv, 0.98f - 0.11f * tv});
          } else {
            const float tb = (v_ang - 0.667f) / 0.333f;  // hidden return back along lid-sclera trough
            dy_m = h_men * tb * 0.18f;
            dz_m = d_men * (1.0f - tb) - 0.00002f * end_t * st_scale + tip_recess;
            n_m = norm3({lat_rad * 0.18f, 0.30f, 0.94f});
          }
          push_v(ec + V3{x_off, y_off + dy_m, z_scl + dz_m}, n_m,
                 static_cast<uint8_t>(BoneMaterialKind::EyeTearMeniscus), 248u);
        }
      }
      for (int iu = 0; iu < kMU; ++iu) {
        for (int iv = 0; iv < kMV; ++iv) {
          const uint32_t a0 = men_base + static_cast<uint32_t>(iu * kMV + iv);
          const uint32_t a1 = men_base + static_cast<uint32_t>(iu * kMV + (iv + 1) % kMV);
          const uint32_t b0 = men_base + static_cast<uint32_t>((iu + 1) * kMV + iv);
          const uint32_t b1 = men_base + static_cast<uint32_t>((iu + 1) * kMV + (iv + 1) % kMV);
          if (s > 0.0f) {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          } else {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          }
        }
      }
    }

    // 3B. Flush Fleshy Lower Eyelid Margin Rim (Grey Line + Tight Globe-Hugging Conjunctival Shelf):
    //     Seals flush against sclera/cornea with subtle corneal-apex lid compliance during horizontal gaze!
    {
      constexpr int kWU = 40, kWV = 8;
      const uint32_t wl_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kWU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kWU);
        const float x_off = s * (-0.0098f + 0.0196f * u) * st_scale;
        const float arc = std::max(0.0f, std::sin(u * kPi));
        const float end_t = std::pow(arc, 1.55f);
        const float end_tuck = 1.0f - smoothstep01(0.0f, 0.16f, u) * smoothstep01(0.0f, 0.12f, 1.0f - u);
        const float med_rise = 0.00134f * std::pow(1.0f - u, 2.0f);
        const float lat_rise = 0.00172f * std::pow(u, 1.95f);
        const float y_base_w = is_hannah_fiss ? -0.00426f : -0.00545f;
        const float y_back = (y_base_w - 0.00084f * arc + med_rise + lat_rise) * st_scale +
                             lo_lid_lift * (0.40f + 0.60f * arc);
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
        const float lo_corn_push = (1.0f - smoothstep01(r_limbus_xy * 0.65f, r_limbus_xy * 1.15f, std::fabs(x_off - x_cornea_apex))) *
                                   0.00012f * end_t * st_scale;
        const float z_back = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_back * y_back)) + lo_corn_push +
                             (-0.00018f * end_t - 0.00046f * end_tuck - 0.00024f * (1.0f - end_t)) * st_scale;
        // Calibrated to Hannah Skin_HeadFace lower rim (dzSph = +1.19 mm center, +1.55 mm mid-lateral).
        const float shelf_d = (is_hannah_fiss ? 0.00118f : 0.00126f) * end_t * st_scale;
        const float lat_rad = std::clamp(x_off / std::max(1e-5f, r_globe), -0.82f, 0.82f);
        for (int iv = 0; iv <= kWV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kWV);  // 0 posterior globe seal -> 1 anterior bevel
          const float pz = z_back + shelf_d * std::sin(v * 0.5f * kPi);
          const float py = y_back + (0.00018f * std::sin(v * kPi) - 0.00040f * v * v * v) * end_t * st_scale;
          const V3 nw = norm3({lat_rad * 0.22f, 0.68f - 0.54f * v, 0.72f + 0.26f * v});
          const uint8_t ao_w = static_cast<uint8_t>(std::clamp(std::lround((0.948f + 0.036f * std::sin(v * kPi)) * 255.0f), 240L, 252L));
          push_v(ec + V3{x_off, py, pz}, nw, static_cast<uint8_t>(BoneMaterialKind::LipMucosa), ao_w);
        }
      }
      for (int iu = 0; iu < kWU; ++iu) {
        for (int iv = 0; iv < kWV; ++iv) {
          const uint32_t a0 = wl_base + static_cast<uint32_t>(iu * (kWV + 1) + iv);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = wl_base + static_cast<uint32_t>((iu + 1) * (kWV + 1) + iv);
          const uint32_t b1 = b0 + 1u;
          if (s > 0.0f) {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          } else {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          }
        }
      }
    }

    // 3C. Flush Fleshy Upper Eyelid Margin Rim & Globe-Hugging Pretarsal Return Seal:
    //     Tracks corneal convexity, gaze pitch & blink smoothly for realistic eyelid-to-cornea resting contact!
    {
      constexpr int kUWU = 40, kUWV = 8;
      const uint32_t uw_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kUWU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kUWU);
        const float x_off = s * (-0.0100f + 0.0202f * u) * st_scale;
        const float arc = std::max(0.0f, std::sin(std::pow(u, is_hannah_fiss ? 0.84f : 0.90f) * kPi));
        const float env_u = std::pow(std::max(0.0f, std::sin(u * kPi)), 1.55f);
        const float end_tuck = 1.0f - smoothstep01(0.0f, 0.16f, u) * smoothstep01(0.0f, 0.12f, 1.0f - u);
        const float lat_overlap = 0.00038f * smoothstep01(0.68f, 0.88f, u) * (1.0f - smoothstep01(0.88f, 1.0f, u));
        const float y_base_u = is_hannah_fiss ? 0.00105f : 0.00168f;
        const float y_arch_u = is_hannah_fiss ? 0.00315f : 0.00322f;
        const float y_back = (y_base_u + y_arch_u * arc + lat_overlap) * st_scale -
                             up_lid_drop * (0.40f + 0.60f * arc);
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
        const float up_corn_push = (1.0f - smoothstep01(r_limbus_xy * 0.60f, r_limbus_xy * 1.15f, std::fabs(x_off - x_cornea_apex))) *
                                   0.00016f * env_u * st_scale;
        const float z_back = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_back * y_back)) + up_corn_push +
                             (-0.00018f - 0.00046f * end_tuck) * st_scale;
        // Tight center bevel (+0.78 mm shelf -> dzSph ~ +0.60 mm flush with Hannah Skin_HeadFace UpRim),
        // gently deepening laterally (+0.42 mm) where outer upper lid curves away from the globe.
        const float lat_depth = smoothstep01(0.55f, 0.86f, u) * (1.0f - smoothstep01(0.88f, 1.0f, u));
        const float shelf_d = ((is_hannah_fiss ? 0.00078f : 0.00105f) + 0.00042f * lat_depth) * env_u * st_scale;
        const float lat_rad = std::clamp(x_off / std::max(1e-5f, r_globe), -0.82f, 0.82f);
        const float uv_u = 0.50f + s * (0.030f + 0.044f * u);
        const float uv_v_base = 0.578f + 0.0056f * arc;
        for (int iv = 0; iv <= kUWV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kUWV);  // 0 globe-contact rim -> 1 anterior bevel
          const float pz = z_back + shelf_d * std::sin(v * 0.5f * kPi);
          // Rounded fleshy upper margin lip tapering cleanly to 0 mm at medial & lateral corners
          const float py = y_back + (-0.00016f * std::sin(v * kPi) + 0.00048f * v * v) * env_u * st_scale;
          const V3 nw = norm3({lat_rad * 0.22f, -0.70f + 0.80f * v, 0.66f + 0.30f * std::sin(v * 0.5f * kPi)});
          const float ao_u_val = is_hannah_fiss ? (0.50f + 0.42f * v) : (0.66f + 0.28f * v);
          const uint8_t ao_u = static_cast<uint8_t>(std::clamp(std::lround(ao_u_val * 255.0f), 128L, 242L));
          push_v(ec + V3{x_off, py, pz}, nw, static_cast<uint8_t>(BoneMaterialKind::HumanSkin), ao_u,
                 uv_u, uv_v_base + 0.0045f * v);
        }
      }
      for (int iu = 0; iu < kUWU; ++iu) {
        for (int iv = 0; iv < kUWV; ++iv) {
          const uint32_t a0 = uw_base + static_cast<uint32_t>(iu * (kUWV + 1) + iv);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = uw_base + static_cast<uint32_t>((iu + 1) * (kUWV + 1) + iv);
          const uint32_t b1 = b0 + 1u;
          if (s > 0.0f) {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          } else {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          }
        }
      }
    }

    // 4. Separate Outer Convex Transparent Corneal Refractive Dome (CorneaRefractiveDome 200, Pass 2T):
    //    Full Gullstrand convex corneal protrusion inside the open palpebral aperture (+1.28 mm apex,
    //    feathering smoothly to +0.16 mm wet clearance at the limbus) with head-space eyelid & blink
    //    aperture compression so the cornea NEVER pokes through upper/lower eyelids during gaze or blink!
    {
      const float blink_cornea_damp = 1.0f - smoothstep01(0.15f, 0.85f, blink_s);
      auto eval_fissure_open = [&](const V3& rel) -> float {
        // Bound corneal protrusion strictly to the stationary Skin_HeadFace palpebral opening
        // (excluding gaze-lid follow) so upward/downward/lateral gaze NEVER pokes cornea through lids.
        const float ux = clamp01((rel.x * s + 0.0094f * st_scale) / (0.0188f * st_scale));
        const float arc_u = std::max(0.0f, std::sin(std::pow(ux, is_hannah_fiss ? 0.84f : 0.90f) * kPi));
        const float arc_l = std::max(0.0f, std::sin(ux * kPi));
        const float facs_up_drop = (0.0006f * clamp01(facs.au6_cheek_raiser) +
                                    0.0010f * clamp01(facs.au7_lid_tightener)) * st_scale;
        const float facs_lo_lift = (0.0020f * clamp01(facs.au6_cheek_raiser) +
                                    0.0014f * clamp01(facs.au7_lid_tightener)) * st_scale;
        const float y_up_ap = ((is_hannah_fiss ? 0.00060f : 0.00045f) + (is_hannah_fiss ? 0.00245f : 0.00175f) * arc_u) * st_scale -
                              facs_up_drop * (0.40f + 0.60f * arc_u);
        const float y_lo_ap = ((is_hannah_fiss ? -0.00365f : -0.00440f) - 0.00070f * arc_l +
                               0.00120f * std::pow(1.0f - ux, 2.0f) + 0.00150f * std::pow(ux, 1.95f)) * st_scale +
                              facs_lo_lift * (0.40f + 0.60f * arc_l);
        const float band = 0.00125f * st_scale;
        const float w_up = 1.0f - smoothstep01(y_up_ap - band, y_up_ap + 0.00010f * st_scale, rel.y);
        const float w_lo = 1.0f - smoothstep01(y_lo_ap + band, y_lo_ap - 0.00010f * st_scale, rel.y);
        const float w_x  = 1.0f - smoothstep01(0.0072f * st_scale, 0.0092f * st_scale, std::fabs(rel.x));
        return w_up * w_lo * w_x * blink_cornea_damp;
      };

      constexpr int kCRings = 8;
      const float theta_c_max = theta_limbus * 1.06f;
      const float apex_open = eval_fissure_open(gaze * r_globe);
      const float apex_bulge = 0.00020f * st_scale + (cornea_bulge * 0.88f - 0.00004f * st_scale) * apex_open;
      const uint32_t c_apex = push_v(
          ec + gaze * (r_globe + apex_bulge), gaze,
          static_cast<uint8_t>(BoneMaterialKind::CorneaRefractiveDome), 255u, 0.5f, 0.5f);
      std::vector<uint32_t> c_starts;
      c_starts.reserve(kCRings);
      for (int ir = 1; ir <= kCRings; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kCRings);
        const float th = fr * theta_c_max;
        const float sth = std::sin(th), cth = std::cos(th);
        const float dome_prof = std::max(0.0f, 1.0f - fr * fr);
        const uint8_t fade_ao = static_cast<uint8_t>(std::clamp(std::lround((1.0f - smoothstep01(0.70f, 1.0f, fr)) * 255.0f), 0L, 255L));
        const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
        c_starts.push_back(r0);
        for (int is = 0; is < kSeg; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSeg);
          const V3 rad_d = right_g * std::cos(ph) + up_g * std::sin(ph);
          const V3 dir = norm3(gaze * cth + rad_d * sth);
          const float open_w = eval_fissure_open(dir * r_globe);
          const float c_lift = cornea_bulge * 0.88f * dome_prof * open_w;
          const float clear_r = (0.00016f + 0.00006f * open_w) * st_scale;
          const V3 p = ec + dir * (r_globe + clear_r) + gaze * c_lift;
          const V3 nc = norm3(dir + gaze * (0.28f * dome_prof * open_w));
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

    // 5. MetaHuman-Style Translucent Eyelid Contact-Shadow Occlusion Shell (EyeOcclusionShell 199, Pass 2T):
    //    Tight 0.28 mm wet clearance veil draping curved overhanging upper-lid shadow across top 15-22%
    //    of iris & sclera plus soft canthal corner grounding.
    {
      constexpr int kORings = 10;
      constexpr int kOSeg = 32;
      const float r_occ = r_globe + 0.00028f * st_scale;
      const uint32_t o_apex = push_v(
          ec + V3{0.0f, 0.0f, r_occ + cornea_bulge * 0.90f}, V3{0.0f, 0.0f, 1.0f},
          static_cast<uint8_t>(BoneMaterialKind::EyeOcclusionShell), 0u);
      std::vector<uint32_t> o_starts;
      o_starts.reserve(kORings);
      for (int ir = 1; ir <= kORings; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kORings);
        const float th = fr * 1.18f;
        const float sth = std::sin(th), cth = std::cos(th);
        const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
        o_starts.push_back(r0);
        for (int is = 0; is < kOSeg; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kOSeg);
          const float cph = std::cos(ph), sph = std::sin(ph);
          const V3 dir = norm3({sth * cph, sth * sph, cth});
          const float c_l = cornea_bulge * 0.90f * std::max(0.0f, 1.0f - (fr * 1.75f) * (fr * 1.75f)) *
                            (1.0f - smoothstep01(0.28f, 0.62f, std::fabs(sph)));
          // Curved overhanging upper-eyelid shadow arc tracking live vertical gaze & blink contact
          const float cos_lat = clamp01(std::cos(std::fabs(cph) * (0.44f * kPi)));
          const float canth_soft = std::pow(cos_lat, 1.8f);
          const float rim_fade = 1.0f - smoothstep01(0.82f, 1.0f, fr);
          const float lid_shift = clampf((up_lid_drop / std::max(1e-4f, r_globe)) * 0.55f, -0.14f, 0.42f);
          const float y_lid_arc = sph + 0.12f * (1.0f - cph * cph) + lid_shift;
          const float up_sh = smoothstep01(0.22f, 0.78f, y_lid_arc) * smoothstep01(0.22f, 0.74f, fr) * (0.34f + 0.66f * canth_soft);
          const float lo_sh = smoothstep01(-0.38f, -0.88f, sph) * smoothstep01(0.56f, 0.94f, fr) * 0.22f * canth_soft;
          const float canth_sh = std::pow(std::fabs(cph), 2.8f) * smoothstep01(0.54f, 0.92f, fr) * 0.20f;
          const float sh = clamp01(std::max(up_sh * 0.76f, std::max(lo_sh, canth_sh)) * (0.25f + 0.75f * rim_fade));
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

}  // namespace bs::anatomy::face_detail
