// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared tapered strand-prism emitter and curated adult scalp-style configuration
 * table used by every `src/anatomy/hair/` layer builder.
 */
#include "anatomy/hair/hair_build_state.h"

namespace bs::anatomy::hair_detail {

void emit_native_hair_curve(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float base_radius_m,
    uint8_t mat_u8,
    uint8_t joint_a,
    uint8_t joint_b,
    float joint_wa,
    float root_ao_01,
    float tip_ao_01,
    float strand_lum_jitter) {
  const size_t n = spine.size();
  if (n < 2u || base_radius_m <= 1e-6f) return;
  const float inv_nm1 = 1.0f / static_cast<float>(n - 1u);
  auto eval_rad_ao = [&](size_t idx, float& out_r, float& out_ao) noexcept {
    const float t = static_cast<float>(idx) * inv_nm1;
    const float root_t = smoothstep01(0.0f, 0.22f, t);
    const float taper = (t < 0.55f) ? ((0.22f + 0.78f * root_t) * (0.90f + 0.10f * std::sin(t / 0.55f * kPi)))
                                    : std::pow(std::max(0.08f, (1.0f - t) / 0.45f), 0.72f);
    out_r = std::max(1.8e-5f, base_radius_m * taper);
    out_ao = clampf(root_ao_01 + (tip_ao_01 - root_ao_01) * std::pow(t, 0.75f) + strand_lum_jitter, 0.09f, 0.99f);
  };
  float r_prev = 0.0f, ao_prev = 0.0f;
  eval_rad_ao(0u, r_prev, ao_prev);
  dst.hair_curves.reserve(dst.hair_curves.size() + (n - 1u));
  for (size_t i = 0u; i + 1u < n; ++i) {
    float r_next = 0.0f, ao_next = 0.0f;
    eval_rad_ao(i + 1u, r_next, ao_next);
    if (len3(spine[i + 1u] - spine[i]) > 1e-6f) {
      HairCurveSeg seg{};
      seg.p0 = {spine[i].x, spine[i].y, spine[i].z};
      seg.p1 = {spine[i + 1u].x, spine[i + 1u].y, spine[i + 1u].z};
      seg.r0 = r_prev;
      seg.r1 = r_next;
      seg.ao0 = ao_prev;
      seg.ao1 = ao_next;
      seg.mat_id = mat_u8;
      seg.joint_a = joint_a;
      seg.joint_b = joint_b;
      seg.joint_wa = joint_wa;
      dst.hair_curves.push_back(seg);
    }
    r_prev = r_next;
    ao_prev = ao_next;
  }
}

void emit_tapered_strand_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float base_radius_m,
    float width_aspect,  // 1.0 = circular tube, >1.0 = flat sculpted ribbon clump
    uint8_t mat_u8,
    uint8_t joint_a,
    uint8_t joint_b,
    float joint_wa,
    float root_ao_01,
    float tip_ao_01,
    float strand_lum_jitter,
    bool emit_curve) {
  const size_t n = spine.size();
  if (n < 2u || base_radius_m <= 1e-6f) return;
  if (emit_curve &&
      (mat_u8 == static_cast<uint8_t>(BoneMaterialKind::HairStrand) ||
       mat_u8 == static_cast<uint8_t>(BoneMaterialKind::HairStrandGray) ||
       mat_u8 == static_cast<uint8_t>(BoneMaterialKind::HairVellusPeachFuzz))) {
    const float cyl_r = base_radius_m * std::sqrt(std::max(1.0f, width_aspect)) * 0.88f;
    emit_native_hair_curve(dst, spine, cyl_r, mat_u8, joint_a, joint_b, joint_wa, root_ao_01, tip_ao_01, strand_lum_jitter);
  }

  constexpr int kSides = 3;
  std::vector<V3> tangs(n);
  for (size_t i = 0; i < n; ++i) {
    const V3 d = (i == 0u) ? (spine[1] - spine[0])
                           : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u]));
    tangs[i] = norm3(d);
  }

  // Initial orthogonal frame (Bishop parallel transport avoids twist kinks!)
  V3 ref_up = (std::fabs(tangs[0].y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tangs[0], ref_up));
  V3 e2 = norm3(cross3(tangs[0], e1));

  const uint32_t v_base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t ring_cnt = n - 1u;  // Final point `spine[n-1]` collapses cleanly to a crisp single tip vertex!

  auto push_v = [&](const V3& p, const V3& nrm, const V3& tang, float ao_01) {
    dst.positions.push_back(p.x);
    dst.positions.push_back(p.y);
    dst.positions.push_back(p.z);
    const V3 nn = norm3(nrm);
    dst.normals.push_back(nn.x);
    dst.normals.push_back(nn.y);
    dst.normals.push_back(nn.z);
    dst.vertex_material.push_back(mat_u8);
    dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_01 * 255.0f), 24L, 252L)));
    dst.vertex_joint_id.push_back(joint_a);
    dst.vertex_joint_id_b.push_back(joint_b);
    dst.vertex_joint_w_a.push_back(joint_wa);
    const auto fo = encode_oct_dir_i8(tang);
    dst.vertex_fiber_oct.push_back(fo[0]);
    dst.vertex_fiber_oct.push_back(fo[1]);
  };

  for (size_t i = 0; i < ring_cnt; ++i) {
    if (i > 0u) {
      // Parallel-transport e1 onto plane perpendicular to tangs[i]
      V3 e1_p = e1 - tangs[i] * dot3(e1, tangs[i]);
      if (len3(e1_p) > 1e-5f) {
        e1 = norm3(e1_p);
        e2 = norm3(cross3(tangs[i], e1));
      }
    }
    const float t = static_cast<float>(i) / static_cast<float>(n - 1u);
    // Smooth organic thickness profile: pinpoint follicular root emergence (zero blunt wood-chips!) -> full shaft -> crisp tip!
    const float root_t = smoothstep01(0.0f, 0.22f, t);
    const float taper = (t < 0.55f) ? ((0.18f + 0.82f * root_t) * (0.90f + 0.10f * std::sin(t / 0.55f * kPi)))
                                    : std::pow(std::max(0.04f, (1.0f - t) / 0.45f), 0.74f);
    const float rx = base_radius_m * taper * width_aspect;
    const float ry = base_radius_m * taper;
    const float ao = clampf(root_ao_01 + (tip_ao_01 - root_ao_01) * std::pow(t, 0.75f) + strand_lum_jitter, 0.09f, 0.99f);

    for (int s = 0; s < kSides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kSides);
      const float ca = std::cos(ang);
      const float sa = std::sin(ang);
      const V3 off = e1 * (ca * rx) + e2 * (sa * ry);
      const V3 nrm = norm3(e1 * (ca / std::max(0.25f, width_aspect)) + e2 * sa);
      push_v(spine[i] + off, nrm, tangs[i], ao);
    }
  }

  // Sharp crisp tip vertex
  const uint32_t tip_idx = static_cast<uint32_t>(dst.positions.size() / 3u);
  push_v(spine[n - 1u], tangs[n - 1u], tangs[n - 1u], clampf(tip_ao_01 + strand_lum_jitter, 0.12f, 0.99f));

  // Stitch rings
  for (size_t i = 0; i + 1u < ring_cnt; ++i) {
    const uint32_t r0 = v_base + static_cast<uint32_t>(i * kSides);
    const uint32_t r1 = v_base + static_cast<uint32_t>((i + 1u) * kSides);
    for (int s = 0; s < kSides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kSides);
      const uint32_t a0 = r0 + static_cast<uint32_t>(s);
      const uint32_t a1 = r0 + sn;
      const uint32_t b0 = r1 + static_cast<uint32_t>(s);
      const uint32_t b1 = r1 + sn;
      dst.indices.push_back(a0);
      dst.indices.push_back(b0);
      dst.indices.push_back(b1);
      dst.indices.push_back(a0);
      dst.indices.push_back(b1);
      dst.indices.push_back(a1);
    }
  }
  // Stitch final ring to tip
  const uint32_t r_last = v_base + static_cast<uint32_t>((ring_cnt - 1u) * kSides);
  for (int s = 0; s < kSides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % kSides);
    dst.indices.push_back(r_last + static_cast<uint32_t>(s));
    dst.indices.push_back(tip_idx);
    dst.indices.push_back(r_last + sn);
  }
}

ScalpStyleConfig make_scalp_style_config(HairStylePreset st) noexcept {
  ScalpStyleConfig c{};
  switch (st) {
    case HairStylePreset::CanonicalShoulderWaves:
    case HairStylePreset::AutoFromCharacter:
      c.len_top_m = 0.24f; c.len_side_m = 0.22f; c.len_back_m = 0.26f;
      c.part_x = 0.015f; c.sweep_back = 0.25f; c.sweep_side = 0.10f;
      c.gravity = 0.92f; c.lift_m = 0.012f; c.strand_rad_m = 0.0028f;
      c.curl_boost = 0.25f; c.base_clumps = 980u; c.segs_per_strand = 11;
      break;
    case HairStylePreset::LukasSideSweep:
      // Reference Photo 1: tall open forehead, relaxed soft side-swept European golden-blonde waves sweeping
      // gently across the forehead & tucking cleanly behind BOTH ears (ZERO stiff brushed-up wire bristles!)
      c.len_top_m = 0.118f; c.len_side_m = 0.094f; c.len_back_m = 0.052f;
      c.part_x = -0.026f; c.sweep_back = 0.56f; c.sweep_side = -1.28f;
      c.gravity = 0.44f; c.lift_m = 0.0125f; c.strand_rad_m = 0.00086f;
      c.curl_boost = 0.36f; c.recession_m = 0.0135f; c.flyaway_frac = 0.08f;
      c.base_clumps = 3050u; c.segs_per_strand = 11; c.ribbon_aspect = 1.52f;
      break;
    case HairStylePreset::ArtjomShortCrop:
      c.len_top_m = 0.038f; c.len_side_m = 0.018f; c.len_back_m = 0.024f;
      c.part_x = 0.0f; c.sweep_back = 0.30f; c.sweep_side = 0.12f;
      c.gravity = 0.22f; c.lift_m = 0.008f; c.strand_rad_m = 0.0020f;
      c.base_clumps = 980u; c.segs_per_strand = 6;
      break;
    case HairStylePreset::KemalShortWavy:
      c.len_top_m = 0.056f; c.len_side_m = 0.022f; c.len_back_m = 0.030f;
      c.part_x = 0.0f; c.sweep_back = 0.38f; c.sweep_side = 0.15f;
      c.gravity = 0.28f; c.lift_m = 0.014f; c.strand_rad_m = 0.0023f;
      c.curl_boost = 0.65f; c.base_clumps = 1020u; c.segs_per_strand = 8;
      break;
    case HairStylePreset::MarekMessyCurly:
      c.len_top_m = 0.095f; c.len_side_m = 0.060f; c.len_back_m = 0.070f;
      c.part_x = 0.0f; c.sweep_back = 0.15f; c.sweep_side = 0.18f;
      c.gravity = 0.50f; c.lift_m = 0.018f; c.strand_rad_m = 0.0026f;
      c.curl_boost = 0.92f; c.flyaway_frac = 0.14f; c.base_clumps = 1040u; c.segs_per_strand = 9;
      break;
    case HairStylePreset::AnnaLowBun:
      c.len_top_m = 0.16f; c.len_side_m = 0.14f; c.len_back_m = 0.12f;
      c.part_x = -0.018f; c.sweep_back = 0.85f; c.sweep_side = 0.0f;
      c.gravity = 0.35f; c.lift_m = 0.009f; c.strand_rad_m = 0.0026f;
      c.curl_boost = 0.20f; c.base_clumps = 880u; c.segs_per_strand = 9;
      c.gather = GatherKind::LowBun;
      break;
    case HairStylePreset::TimurBuzzedSides:
      c.len_top_m = 0.046f; c.len_side_m = 0.010f; c.len_back_m = 0.016f;
      c.part_x = 0.0f; c.sweep_back = 0.25f; c.sweep_side = 0.22f;
      c.gravity = 0.18f; c.lift_m = 0.011f; c.strand_rad_m = 0.0021f;
      c.base_clumps = 940u; c.segs_per_strand = 6;
      break;
    case HairStylePreset::HannahHighPonytail:
      // Phase H1 (8K Panel 6): ultra-fine silky overlapping brushed-back honey-ash blonde strands (`5800` clumps ->
      // `~7400` fine 0.58 mm strands instead of chunky 1.06 mm strips!) + delicate translucent flyaways!
      c.len_top_m = 0.16f; c.len_side_m = 0.15f; c.len_back_m = 0.12f;
      c.part_x = 0.0f; c.sweep_back = 0.96f; c.sweep_side = 0.0f;
      c.gravity = 0.24f; c.lift_m = 0.0028f; c.strand_rad_m = 0.00058f;
      c.flyaway_frac = 0.12f; c.base_clumps = 5800u; c.segs_per_strand = 10; c.ribbon_aspect = 1.48f;
      c.gather = GatherKind::HighPonytail;
      break;
    case HairStylePreset::DocTrimmedSilver:
      c.len_top_m = 0.058f; c.len_side_m = 0.026f; c.len_back_m = 0.034f;
      c.part_x = 0.036f; c.sweep_back = 0.78f; c.sweep_side = 0.26f;
      c.gravity = 0.36f; c.lift_m = 0.010f; c.strand_rad_m = 0.0022f;
      c.recession_m = 0.016f; c.base_clumps = 900u; c.segs_per_strand = 8;
      break;
    case HairStylePreset::JonasFloppyTousled:
      c.len_top_m = 0.115f; c.len_side_m = 0.068f; c.len_back_m = 0.075f;
      c.part_x = -0.022f; c.sweep_back = 0.14f; c.sweep_side = -0.35f;
      c.gravity = 0.72f; c.lift_m = 0.014f; c.strand_rad_m = 0.0024f;
      c.curl_boost = 0.30f; c.flyaway_frac = 0.12f; c.base_clumps = 980u; c.segs_per_strand = 9;
      break;
    case HairStylePreset::MaximCloseCropped:
      c.len_top_m = 0.022f; c.len_side_m = 0.011f; c.len_back_m = 0.014f;
      c.part_x = 0.0f; c.sweep_back = 0.20f; c.sweep_side = 0.08f;
      c.gravity = 0.14f; c.lift_m = 0.006f; c.strand_rad_m = 0.0019f;
      c.base_clumps = 980u; c.segs_per_strand = 5;
      break;
    case HairStylePreset::NicoWindSwept:
      c.len_top_m = 0.115f; c.len_side_m = 0.056f; c.len_back_m = 0.072f;
      c.part_x = 0.024f; c.sweep_back = 0.35f; c.sweep_side = 0.58f;
      c.gravity = 0.44f; c.lift_m = 0.020f; c.strand_rad_m = 0.0025f;
      c.curl_boost = 0.45f; c.flyaway_frac = 0.16f; c.base_clumps = 1020u; c.segs_per_strand = 9;
      break;
    case HairStylePreset::LeonBrushedBack:
      c.len_top_m = 0.072f; c.len_side_m = 0.024f; c.len_back_m = 0.036f;
      c.part_x = 0.0f; c.sweep_back = 0.88f; c.sweep_side = 0.08f;
      c.gravity = 0.34f; c.lift_m = 0.012f; c.strand_rad_m = 0.0022f;
      c.base_clumps = 940u; c.segs_per_strand = 8;
      break;
    case HairStylePreset::KatjaHighMessyBun:
      c.len_top_m = 0.16f; c.len_side_m = 0.15f; c.len_back_m = 0.13f;
      c.part_x = 0.0f; c.sweep_back = 0.88f; c.sweep_side = 0.0f;
      c.gravity = 0.25f; c.lift_m = 0.010f; c.strand_rad_m = 0.0025f;
      c.flyaway_frac = 0.14f; c.base_clumps = 900u; c.segs_per_strand = 9;
      c.gather = GatherKind::HighMessyBun;
      break;
    case HairStylePreset::OlafBaldShaved:
      c.len_top_m = 0.0f; c.len_side_m = 0.0f; c.len_back_m = 0.0f;
      c.is_bald = true;
      break;
    case HairStylePreset::SabineSideBraid:
      c.len_top_m = 0.19f; c.len_side_m = 0.17f; c.len_back_m = 0.18f;
      c.part_x = 0.0f; c.sweep_back = 0.78f; c.sweep_side = 0.14f;
      c.gravity = 0.74f; c.lift_m = 0.009f; c.strand_rad_m = 0.00145f;
      c.curl_boost = 0.06f; c.flyaway_frac = 0.07f; c.base_clumps = 1280u; c.segs_per_strand = 16;
      c.ribbon_aspect = 1.62f;
      c.gather = GatherKind::SideBraid;
      break;
    case HairStylePreset::HannesShortReceding:
      c.len_top_m = 0.026f; c.len_side_m = 0.012f; c.len_back_m = 0.016f;
      c.part_x = 0.0f; c.sweep_back = 0.28f; c.sweep_side = 0.10f;
      c.gravity = 0.16f; c.lift_m = 0.007f; c.strand_rad_m = 0.0020f;
      c.recession_m = 0.015f; c.base_clumps = 940u; c.segs_per_strand = 6;
      break;
    case HairStylePreset::MalikFadeCrop:
      c.len_top_m = 0.044f; c.len_side_m = 0.009f; c.len_back_m = 0.014f;
      c.part_x = 0.0f; c.sweep_back = 0.34f; c.sweep_side = 0.18f;
      c.gravity = 0.18f; c.lift_m = 0.012f; c.strand_rad_m = 0.0022f;
      c.curl_boost = 0.32f; c.base_clumps = 980u; c.segs_per_strand = 6;
      break;
    case HairStylePreset::JensPartedSwept:
      c.len_top_m = 0.088f; c.len_side_m = 0.036f; c.len_back_m = 0.048f;
      c.part_x = -0.026f; c.sweep_back = 0.44f; c.sweep_side = -0.52f;
      c.gravity = 0.48f; c.lift_m = 0.013f; c.strand_rad_m = 0.0023f;
      c.curl_boost = 0.22f; c.base_clumps = 960u; c.segs_per_strand = 9;
      break;
    case HairStylePreset::IngaBlondeBob:
      // Sleek chin-length side-parted Nordic ash-blonde bob swept cleanly off eyes & framing jawline!
      c.len_top_m = 0.195f; c.len_side_m = 0.175f; c.len_back_m = 0.155f;
      c.part_x = 0.032f; c.sweep_back = 0.52f; c.sweep_side = 0.34f;
      c.gravity = 0.88f; c.lift_m = 0.011f; c.strand_rad_m = 0.0024f;
      c.curl_boost = 0.08f; c.flyaway_frac = 0.05f; c.base_clumps = 1280u; c.segs_per_strand = 11;
      break;
    case HairStylePreset::ViktorRuggedTousled:
      c.len_top_m = 0.072f; c.len_side_m = 0.034f; c.len_back_m = 0.044f;
      c.part_x = 0.012f; c.sweep_back = 0.42f; c.sweep_side = 0.22f;
      c.gravity = 0.36f; c.lift_m = 0.015f; c.strand_rad_m = 0.0023f;
      c.curl_boost = 0.28f; c.recession_m = 0.014f; c.flyaway_frac = 0.14f; c.base_clumps = 920u; c.segs_per_strand = 8;
      break;
    case HairStylePreset::MartaHeadscarfBun:
      c.len_top_m = 0.125f; c.len_side_m = 0.095f; c.len_back_m = 0.115f;
      c.part_x = 0.0f; c.sweep_back = 0.92f; c.sweep_side = 0.04f;
      c.gravity = 0.45f; c.lift_m = 0.006f; c.strand_rad_m = 0.0022f;
      c.base_clumps = 900u; c.segs_per_strand = 9;
      c.gather = GatherKind::LowBun;
      break;
    case HairStylePreset::DamirSweptShoulder:
      // Shoulder-length swept-back dark Balkan/Mediterranean locks (clean sweep back, zero central bald split!)
      c.len_top_m = 0.210f; c.len_side_m = 0.185f; c.len_back_m = 0.220f;
      c.part_x = 0.022f; c.sweep_back = 0.92f; c.sweep_side = 0.12f;
      c.gravity = 0.80f; c.lift_m = 0.014f; c.strand_rad_m = 0.0026f;
      c.curl_boost = 0.26f; c.flyaway_frac = 0.11f; c.base_clumps = 1260u; c.segs_per_strand = 11;
      break;
    case HairStylePreset::MeiLinSurgeonPonytail:
      // Sleek straight thick black EDAR shoulder-framing bob / surgeon tie-back
      c.len_top_m = 0.185f; c.len_side_m = 0.165f; c.len_back_m = 0.175f;
      c.part_x = 0.018f; c.sweep_back = 0.72f; c.sweep_side = 0.16f;
      c.gravity = 0.82f; c.lift_m = 0.010f; c.strand_rad_m = 0.0025f;
      c.curl_boost = 0.02f; c.flyaway_frac = 0.04f; c.base_clumps = 1180u; c.segs_per_strand = 10;
      break;
    case HairStylePreset::KarlHeinzRecedingFringe:
      // Weathered 67y Norwood V-VI deep temporal/frontal recession with sparse silver-gray side/back fringe
      c.len_top_m = 0.036f; c.len_side_m = 0.026f; c.len_back_m = 0.034f;
      c.part_x = 0.0f; c.sweep_back = 0.65f; c.sweep_side = 0.18f;
      c.gravity = 0.55f; c.lift_m = 0.005f; c.strand_rad_m = 0.0019f;
      c.recession_m = 0.038f; c.flyaway_frac = 0.14f; c.base_clumps = 680u; c.segs_per_strand = 7;
      break;
    case HairStylePreset::KlaraEdwardianUpdo:
      // Classic 1910 Edwardian Gibson-girl soft voluminous crown updo bun
      c.len_top_m = 0.140f; c.len_side_m = 0.112f; c.len_back_m = 0.125f;
      c.part_x = 0.0f; c.sweep_back = 0.88f; c.sweep_side = 0.10f;
      c.gravity = 0.32f; c.lift_m = 0.016f; c.strand_rad_m = 0.0023f;
      c.curl_boost = 0.30f; c.flyaway_frac = 0.10f; c.base_clumps = 1120u; c.segs_per_strand = 10;
      c.gather = GatherKind::HighMessyBun;
      break;
    case HairStylePreset::FriedrichRegencyWaves:
      // 1810 Regency collar-length sculpted dark-brown waves swept back off the temples
      c.len_top_m = 0.145f; c.len_side_m = 0.135f; c.len_back_m = 0.165f;
      c.part_x = 0.018f; c.sweep_back = 0.72f; c.sweep_side = 0.24f;
      c.gravity = 0.68f; c.lift_m = 0.017f; c.strand_rad_m = 0.0025f;
      c.curl_boost = 0.42f; c.recession_m = 0.012f; c.flyaway_frac = 0.12f; c.base_clumps = 1180u; c.segs_per_strand = 10;
      break;
    case HairStylePreset::KiraWavyEspresso:
      // Phase K9/K19 (#29 Kira Neumann 1:1): lush chest-length 2B espresso waves (`0.50..0.52 m`) with natural
      // off-center viewer-left side-part (`part_x = -0.020`) & sweeping oval hairline (kills flat bar & helmet!)
      c.len_top_m = 0.50f; c.len_side_m = 0.48f; c.len_back_m = 0.52f;
      c.part_x = -0.020f; c.sweep_back = 0.24f; c.sweep_side = 0.34f;
      c.gravity = 0.94f; c.lift_m = 0.0115f; c.strand_rad_m = 0.00084f;
      c.curl_boost = 0.78f; c.recession_m = 0.0135f; c.flyaway_frac = 0.16f; c.base_clumps = 5400u; c.segs_per_strand = 18; c.ribbon_aspect = 1.54f;
      break;
  }
  return c;
}

}  // namespace bs::anatomy::hair_detail
