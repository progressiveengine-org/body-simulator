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
    // Continuous biological keratin shaft profile: smooth follicular emergence -> full mid-shaft -> fine tapered tip.
    const float root_t = smoothstep01(0.0f, 0.16f, t);
    const float body_t = (0.36f + 0.64f * root_t) * (0.94f + 0.06f * std::sin(std::min(1.0f, t / 0.52f) * kPi));
    const float tip_u = clamp01((1.0f - t) / 0.48f);
    const float taper = (t < 0.52f) ? body_t : (0.06f + 0.88f * std::pow(tip_u, 0.82f));
    out_r = std::max(1.5e-5f, base_radius_m * taper);
    out_ao = clampf(root_ao_01 + (tip_ao_01 - root_ao_01) * std::pow(t, 0.86f) + strand_lum_jitter, 0.09f, 0.99f);
  };
  float r_prev = 0.0f, ao_prev = 0.0f;
  eval_rad_ao(0u, r_prev, ao_prev);
  // Amortized O(1) geometric growth (avoid O(N^2) reserve(size() + n) per strand!).
  if (dst.hair_curves.capacity() < dst.hair_curves.size() + (n - 1u)) {
    dst.hair_curves.reserve(std::max<size_t>(dst.hair_curves.capacity() * 2u, dst.hair_curves.size() + (n - 1u)));
  }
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
    // Smooth organic thickness profile: clean follicular root emergence -> full shaft -> silky tapered tip.
    const float root_t = smoothstep01(0.0f, 0.18f, t);
    const float body_t = (0.28f + 0.72f * root_t) * (0.94f + 0.06f * std::sin(std::min(1.0f, t / 0.52f) * kPi));
    const float tip_u = clamp01((1.0f - t) / 0.48f);
    const float taper = (t < 0.52f) ? body_t : (0.04f + 0.90f * std::pow(tip_u, 0.80f));
    const float rx = base_radius_m * taper * width_aspect;
    const float ry = base_radius_m * taper;
    const float ao = clampf(root_ao_01 + (tip_ao_01 - root_ao_01) * std::pow(t, 0.86f) + strand_lum_jitter, 0.09f, 0.99f);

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
      // Photorealistic Layered HighPonytail: softly lifted brushed crown arch (`lift_m = 0.0110`),
      // plush overlapping sunlit golden-ash blonde strands + soft oval hairline & temple wisps!
      c.len_top_m = 0.16f; c.len_side_m = 0.15f; c.len_back_m = 0.12f;
      c.part_x = 0.0f; c.sweep_back = 0.96f; c.sweep_side = 0.0f;
      c.gravity = 0.24f; c.lift_m = 0.0110f; c.strand_rad_m = 0.00060f;
      c.flyaway_frac = 0.13f; c.base_clumps = 5800u; c.segs_per_strand = 10; c.ribbon_aspect = 1.52f;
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

V3 geodesic_slerp_dir(const V3& u0, const V3& u1, float t) noexcept {
  const float c = clampf(dot3(u0, u1), -1.0f, 1.0f);
  const float om = std::acos(c);
  const float som = std::sin(om);
  if (som > 1e-4f) {
    const float w0 = std::sin((1.0f - t) * om) / som;
    const float w1 = std::sin(t * om) / som;
    return norm3(u0 * w0 + u1 * w1);
  }
  return norm3(u0 * (1.0f - t) + u1 * t);
}

void smooth_hair_spine_c2(std::vector<V3>& spine, int passes) {
  if (spine.size() < 4u || passes <= 0) return;
  for (int pass = 0; pass < passes; ++pass) {
    std::vector<V3> sm = spine;
    for (size_t k = 1u; k + 1u < spine.size(); ++k) {
      sm[k] = spine[k - 1u] * 0.25f + spine[k] * 0.50f + spine[k + 1u] * 0.25f;
    }
    spine.swap(sm);
  }
}

void eval_ponytail_combed_ribbon(float phi_c, float& out_lock_frac, float& out_lock_crest) noexcept {
  // Synchronized organic multi-scale brushed scalp wave field (11 soft macro locks + 22 primary + 44 sub):
  // softens rigid periodic comb-tooth stripes into plush brushed-back Nordic blonde ribbons.
  const float phi_w = phi_c + 0.18f * std::sin(phi_c * 3.0f + 0.55f) + 0.08f * std::cos(phi_c * 7.0f - 0.90f);
  const float lp0 = phi_w * 11.0f / (2.0f * kPi);
  const float lf0 = (lp0 - std::floor(lp0)) - 0.5f;
  const float lp1 = phi_w * 22.0f / (2.0f * kPi);
  const float lf1 = (lp1 - std::floor(lp1)) - 0.5f;
  const float lp2 = (phi_w + 0.19f) * 44.0f / (2.0f * kPi);
  const float lf2 = (lp2 - std::floor(lp2)) - 0.5f;
  out_lock_frac = lf0 * 0.26f + lf1 * 0.50f + lf2 * 0.24f;
  // Smooth signed crest in [-1..+1]: +1 on raised sunlit brushed ridges, -1 in soft shadowed grooves.
  const float ridge0 = std::cos(lf0 * 2.0f * kPi);
  const float ridge1 = std::cos(lf1 * 2.0f * kPi);
  const float ridge2 = std::cos(lf2 * 2.0f * kPi);
  out_lock_crest = clampf(ridge0 * 0.26f + ridge1 * 0.50f + ridge2 * 0.24f, -1.0f, 1.0f);
}

V3 eval_hannah_hairline_arch(const V3& p, const V3& n, const V3& head_c, float h_scale) noexcept {
  // Higher, softly curved oval Nordic forehead-to-temple hairline arch shared across scalp layers
  // (replaces low horizontal comb-tooth forehead bar with an organic tall rounded oval arch).
  const float fz = smoothstep01(head_c.z + 0.012f * h_scale, head_c.z + 0.058f * h_scale, p.z);
  if (fz <= 0.001f) return {0.0f, 0.0f, 0.0f};
  const float ax = std::fabs(p.x) / h_scale;
  const float lat_fade = 1.0f - smoothstep01(0.064f, 0.088f, ax);
  const float ux = clamp01(ax / 0.064f);
  // Tall rounded central oval dome curving smoothly down toward gentle natural temporal bays.
  const float oval_dome = 0.0218f * std::pow(clamp01(1.0f - ux * ux), 1.20f);
  const float temp_bay = 0.0050f * smoothstep01(0.022f, 0.046f, ax) * (1.0f - smoothstep01(0.054f, 0.082f, ax));
  const float left_soft = -0.0012f * smoothstep01(-0.012f, -0.054f, p.x / h_scale) * lat_fade;
  // Pull any low forehead fringe root cleanly up onto the curved oval hairline floor (zero horizontal wall).
  const float hl_floor_y = head_c.y + (0.0770f - 0.0235f * smoothstep01(0.004f, 0.064f, ax)) * h_scale;
  const float floor_lift = (p.y < hl_floor_y)
                               ? std::min(0.014f, ((hl_floor_y - p.y) / h_scale) * 0.62f) * lat_fade
                               : 0.0f;
  const float oval_curve = (oval_dome + temp_bay + left_soft) * lat_fade + floor_lift;
  // Multi-scale organic hairline micro-undulation breaking up geometric uniformity.
  const float micro_wave = (0.0016f * std::sin(p.x * 56.0f + 0.65f) +
                            0.0010f * std::cos(p.x * 136.0f - 0.55f) +
                            0.0005f * std::sin(p.x * 270.0f + 1.15f)) * lat_fade;
  const float arch_m = (oval_curve + micro_wave) * fz * h_scale;
  const V3 up_back = norm3(V3{0.0f, 0.68f, -0.73f} - n * dot3(V3{0.0f, 0.68f, -0.73f}, n));
  return up_back * arch_m;
}

void clamp_scalp_outside_endocranium(ProceduralBoneMesh& scalp_mesh, const ProceduralSkeleton& skel) {
  for (const auto& sp : skel.parts) {
    if (sp.name != "Head" || sp.positions.empty()) continue;
    V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
    for (size_t i = 0; i + 2u < sp.positions.size(); i += 3u) {
      hmn.x = std::min(hmn.x, sp.positions[i]);      hmx.x = std::max(hmx.x, sp.positions[i]);
      hmn.y = std::min(hmn.y, sp.positions[i + 1u]); hmx.y = std::max(hmx.y, sp.positions[i + 1u]);
      hmn.z = std::min(hmn.z, sp.positions[i + 2u]); hmx.z = std::max(hmx.z, sp.positions[i + 2u]);
    }
    const V3 hc = (hmn + hmx) * 0.5f;
    const float rx = std::max(0.042f, 0.39f * (hmx.x - hmn.x));
    const float ry = std::max(0.042f, 0.39f * (hmx.y - hmn.y));
    const float rz = std::max(0.042f, 0.39f * (hmx.z - hmn.z));
    for (size_t i = 0; i + 2u < scalp_mesh.positions.size(); i += 3u) {
      const float dx = (scalp_mesh.positions[i] - hc.x) / rx;
      const float dy = (scalp_mesh.positions[i + 1u] - hc.y) / ry;
      const float dz = (scalp_mesh.positions[i + 2u] - hc.z) / rz;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < 1.0f) {
        const float inv = 1.02f / std::max(std::sqrt(d2), 1e-4f);
        scalp_mesh.positions[i]      = hc.x + dx * inv * rx;
        scalp_mesh.positions[i + 1u] = hc.y + dy * inv * ry;
        scalp_mesh.positions[i + 2u] = hc.z + dz * inv * rz;
      }
    }
    break;
  }
}

void apply_scalp_canopy_self_shadowing(ProceduralBoneMesh& scalp_mesh,
                                       const HeadSurfaceCollider& collider,
                                       float h_scale,
                                       GatherKind gather) {
  constexpr int kCPhi = HeadSurfaceCollider::kPhi;
  constexpr int kCTh = HeadSurfaceCollider::kTheta;
  std::array<float, kCPhi * kCTh> r_canopy{};
  r_canopy.fill(0.0f);
  const size_t snv = scalp_mesh.positions.size() / 3u;
  for (size_t i = 0; i < snv; ++i) {
    const V3 p{scalp_mesh.positions[i * 3u], scalp_mesh.positions[i * 3u + 1u], scalp_mesh.positions[i * 3u + 2u]};
    const V3 d = p - collider.center;
    const float r = len3(d);
    if (r < 1e-4f) continue;
    const float ph = std::atan2(d.x, d.z);
    const float th = std::acos(clampf(d.y / r, -1.0f, 1.0f));
    const int ip = std::clamp(static_cast<int>((ph + kPi) / (2.0f * kPi) * static_cast<float>(kCPhi)), 0, kCPhi - 1);
    const int it = std::clamp(static_cast<int>(th / kPi * static_cast<float>(kCTh)), 0, kCTh - 1);
    float& cell = r_canopy[static_cast<size_t>(it * kCPhi + ip)];
    if (r > cell) cell = r;
  }
  for (int spass = 0; spass < 2; ++spass) {
    auto sm = r_canopy;
    for (int it = 0; it < kCTh; ++it) {
      for (int ip = 0; ip < kCPhi; ++ip) {
        const float c0 = r_canopy[static_cast<size_t>(it * kCPhi + ip)];
        if (c0 <= 1e-5f) continue;
        float acc = c0 * 2.0f, w = 2.0f;
        const int ip_l = (ip + kCPhi - 1) % kCPhi;
        const int ip_r = (ip + 1) % kCPhi;
        const float cl = r_canopy[static_cast<size_t>(it * kCPhi + ip_l)];
        const float cr = r_canopy[static_cast<size_t>(it * kCPhi + ip_r)];
        if (cl > 1e-5f) { acc += cl; w += 1.0f; }
        if (cr > 1e-5f) { acc += cr; w += 1.0f; }
        if (it > 0) {
          const float cu = r_canopy[static_cast<size_t>((it - 1) * kCPhi + ip)];
          if (cu > 1e-5f) { acc += cu; w += 1.0f; }
        }
        if (it + 1 < kCTh) {
          const float cd = r_canopy[static_cast<size_t>((it + 1) * kCPhi + ip)];
          if (cd > 1e-5f) { acc += cd; w += 1.0f; }
        }
        sm[static_cast<size_t>(it * kCPhi + ip)] = acc / w;
      }
    }
    r_canopy = sm;
  }
  auto sample_canopy_bilinear = [&](float ph, float th) -> float {
    const float fp = ((ph + kPi) / (2.0f * kPi)) * static_cast<float>(kCPhi) - 0.5f;
    const float ft = (th / kPi) * static_cast<float>(kCTh) - 0.5f;
    const int ip0 = ((static_cast<int>(std::floor(fp)) % kCPhi) + kCPhi) % kCPhi;
    const int ip1 = (ip0 + 1) % kCPhi;
    const int it0 = std::clamp(static_cast<int>(std::floor(ft)), 0, kCTh - 1);
    const int it1 = std::min(kCTh - 1, it0 + 1);
    const float tx = fp - std::floor(fp);
    const float ty = std::clamp(ft - static_cast<float>(it0), 0.0f, 1.0f);
    const float c00 = r_canopy[static_cast<size_t>(it0 * kCPhi + ip0)];
    const float c10 = r_canopy[static_cast<size_t>(it0 * kCPhi + ip1)];
    const float c01 = r_canopy[static_cast<size_t>(it1 * kCPhi + ip0)];
    const float c11 = r_canopy[static_cast<size_t>(it1 * kCPhi + ip1)];
    return (c00 * (1.0f - tx) + c10 * tx) * (1.0f - ty) + (c01 * (1.0f - tx) + c11 * tx) * ty;
  };
  const bool is_hp = (gather == GatherKind::HighPonytail);
  const uint8_t kPigmentStrand = static_cast<uint8_t>(BoneMaterialKind::HairStrand);
  const uint8_t kGrayStrand = static_cast<uint8_t>(BoneMaterialKind::HairStrandGray);
  // Keep HighPonytail AO strictly >= 0.365 (above 0.340 brow band!) while lifting young pigmented
  // Scandinavian blonde crown & ponytail crests out of dark olive-brown shadow (`HairStrandGray` untouched!).
  auto shade_point_ao = [&](const V3& p, float ao_in, bool is_curve, uint8_t mat_id) -> float {
    const bool is_young_hp_blonde = is_hp && (mat_id == kPigmentStrand);
    const float ao_min = is_young_hp_blonde ? 0.395f : (is_hp ? 0.365f : 0.36f);
    const V3 d = p - collider.center;
    const float r = len3(d);
    if (r < 1e-4f) return clampf(ao_in, ao_min, 0.98f);
    const V3 dir = d * (1.0f / r);
    const float ph = std::atan2(dir.x, dir.z);
    const float th = std::acos(clampf(dir.y, -1.0f, 1.0f));
    const float r_out = sample_canopy_bilinear(ph, th);
    const float r_surf = collider.query_radius(dir);
    const float h_skull = std::max(0.0f, r - r_surf);
    const float free_tail = smoothstep01(0.036f * h_scale, 0.072f * h_scale, h_skull);
    const float depth_in = std::max(0.0f, r_out - r) * (1.0f - (is_hp ? 0.92f : 0.88f) * free_tail);
    const float canopy_vis = std::exp(-depth_in / std::max(0.004f, (is_hp ? 0.0095f : 0.0115f) * h_scale));
    if (is_young_hp_blonde) {
      const float skull_vis = (is_curve ? 0.84f : 0.80f) +
                              (is_curve ? 0.16f : 0.20f) * smoothstep01(0.0004f * h_scale, 0.0050f * h_scale, h_skull);
      const float nape_vis = 1.0f - 0.14f * (1.0f - free_tail) * smoothstep01(0.15f, -0.58f, dir.y);
      const float can_mix = 0.66f + 0.34f * canopy_vis;
      const float sun_crown = 0.085f * canopy_vis * smoothstep01(0.04f, 0.62f, dir.y) * (1.0f - free_tail);
      const float sun_tail = 0.065f * free_tail * canopy_vis;
      return clampf(ao_in * can_mix * skull_vis * nape_vis + sun_crown + sun_tail, ao_min, 0.95f);
    }
    const float skull_vis = is_hp
                                ? ((is_curve ? 0.76f : 0.72f) +
                                   (is_curve ? 0.24f : 0.28f) * smoothstep01(0.0004f * h_scale, 0.0055f * h_scale, h_skull))
                                : (0.64f + 0.36f * smoothstep01(0.0005f * h_scale, 0.0085f * h_scale, h_skull));
    const float nape_vis = 1.0f - (is_hp ? 0.17f : 0.30f) *
                                      (1.0f - free_tail) * smoothstep01(0.15f, -0.58f, dir.y);
    const float can_mix = is_hp ? (0.52f + 0.48f * canopy_vis) : (0.50f + 0.50f * canopy_vis);
    return clampf(ao_in * can_mix * skull_vis * nape_vis, ao_min, 0.98f);
  };
  for (size_t i = 0; i < snv && i < scalp_mesh.vertex_ao.size(); ++i) {
    const V3 p{scalp_mesh.positions[i * 3u], scalp_mesh.positions[i * 3u + 1u], scalp_mesh.positions[i * 3u + 2u]};
    const uint8_t vmat = (i < scalp_mesh.vertex_material.size()) ? scalp_mesh.vertex_material[i] : kPigmentStrand;
    const float ao_old = static_cast<float>(scalp_mesh.vertex_ao[i]) / 255.0f;
    const float ao_new = shade_point_ao(p, ao_old, false, vmat);
    scalp_mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao_new * 255.0f), 93L, 250L));
  }
  for (auto& seg : scalp_mesh.hair_curves) {
    if (seg.mat_id == kPigmentStrand || seg.mat_id == kGrayStrand) {
      seg.ao0 = shade_point_ao({seg.p0[0], seg.p0[1], seg.p0[2]}, seg.ao0, true, seg.mat_id);
      seg.ao1 = shade_point_ao({seg.p1[0], seg.p1[1], seg.p1[2]}, seg.ao1, true, seg.mat_id);
    }
  }
}

}  // namespace bs::anatomy::hair_detail
