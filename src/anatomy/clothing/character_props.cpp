// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Signature 3D character props mounted flush on live draped garments for all 26 adult NPCs.
 */
#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

// Refined Hannah scrunchie, sneaker micro-details & wrist accessories defined in `hero_props_lukas_hannah.cpp`.
void emit_hannah_ponytail_scrunchie(
    ProceduralBoneMesh& props,
    const ProceduralSkeleton& skel,
    float h_scale,
    ClothingBuildResult& res,
    uint8_t fabric_mat,
    float base_ao,
    float fullness_01);
void emit_hannah_sneaker_micro_details(
    ProceduralBoneMesh& props,
    const ProceduralSkeleton& skel,
    float h_scale,
    uint8_t upper_mat,
    uint8_t lace_mat,
    bool is_trail_height,
    ClothingBuildResult& res);
void emit_hannah_wrist_and_casual_accessories(
    ProceduralBoneMesh& props,
    const SkinSubstrate& sub,
    float h_scale,
    bool is_sonnenfest,
    ClothingBuildResult& res);

void emit_character_signature_props(
    ProceduralBoneMesh& props,
    CharacterOutfitPreset outfit,
    const ProceduralSkeleton& skel,
    const SkinSubstrate& sub,
    const NeckAnchor& na,
    const ProceduralBoneMesh& base_mesh,
    const ProceduralBoneMesh& low_mesh,
    const ProceduralBoneMesh& out_mesh,
    const ProceduralBoneMesh& live_chest_ref,
    const V3& eye_l,
    const V3& eye_r,
    float h_scale,
    ClothingBuildResult& res) {
  auto live_z = [&](float x_h, float y_h, float pad_m = 0.005f) -> float {
    return sample_garment_front_z(live_chest_ref, x_h * h_scale, y_h * h_scale, h_scale, 0.140f * h_scale) +
           pad_m * h_scale;
  };
  auto live_z_wide = [&](float x_h, float y_h, float pad_m = 0.008f) -> float {
    const float fb = 0.140f * h_scale;
    float z = fb;
    for (const ProceduralBoneMesh* ref : {&live_chest_ref, &out_mesh, &base_mesh}) {
      if (!ref || ref->positions.empty()) continue;
      for (float dx : {-0.016f, 0.0f, 0.016f}) {
        z = std::max(z, sample_garment_front_z(*ref, (x_h + dx) * h_scale, y_h * h_scale, h_scale, fb));
      }
    }
    return z + pad_m * h_scale;
  };
  auto emit_fitted_armband = [&](float side_sign, float y_hi_h, float y_lo_h, float pad_m,
                                 uint8_t mat, uint8_t joint_id, float ao) {
    auto gather_ring = [&](float y_target_h, V3& out_ctr, float& out_rx, float& out_rz) -> bool {
      const float y_w = y_target_h * h_scale;
      V3 sum{};
      std::vector<V3> pts;
      auto scan_mesh = [&](const ProceduralBoneMesh& m) {
        const size_t nv = m.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float px = m.positions[i * 3u];
          const float py = m.positions[i * 3u + 1u];
          const float pz = m.positions[i * 3u + 2u];
          if (side_sign * px < 0.140f * h_scale) continue;
          if (std::fabs(py - y_w) <= 0.022f * h_scale) {
            sum = sum + V3{px, py, pz};
            pts.push_back({px, py, pz});
          }
        }
      };
      if (!out_mesh.positions.empty()) scan_mesh(out_mesh);
      if (pts.size() < 8u && !base_mesh.positions.empty()) scan_mesh(base_mesh);
      if (pts.size() < 8u) {
        for (const V3& pp : sub.pos) {
          if (side_sign * pp.x < 0.140f * h_scale) continue;
          if (std::fabs(pp.y - y_w) <= 0.022f * h_scale) {
            sum = sum + pp;
            pts.push_back(pp);
          }
        }
      }
      if (pts.size() < 6u) return false;
      out_ctr = sum * (1.0f / static_cast<float>(pts.size()));
      float rx = 0.036f * h_scale;
      float rz = 0.036f * h_scale;
      for (const V3& p : pts) {
        rx = std::max(rx, std::fabs(p.x - out_ctr.x));
        rz = std::max(rz, std::fabs(p.z - out_ctr.z));
      }
      out_rx = std::clamp(rx, 0.036f * h_scale, 0.066f * h_scale) + pad_m * h_scale;
      out_rz = std::clamp(rz, 0.036f * h_scale, 0.066f * h_scale) + pad_m * h_scale;
      return true;
    };
    V3 c_hi{side_sign * 0.210f * h_scale, y_hi_h * h_scale, -0.004f * h_scale};
    V3 c_lo{side_sign * 0.214f * h_scale, y_lo_h * h_scale, -0.004f * h_scale};
    float rx_hi = 0.052f * h_scale, rz_hi = 0.052f * h_scale;
    float rx_lo = 0.050f * h_scale, rz_lo = 0.050f * h_scale;
    const bool ok_hi = gather_ring(y_hi_h, c_hi, rx_hi, rz_hi);
    const bool ok_lo = gather_ring(y_lo_h, c_lo, rx_lo, rz_lo);
    if (ok_hi && !ok_lo) { c_lo = c_hi - V3{0.0f, (y_hi_h - y_lo_h) * h_scale, 0.0f}; rx_lo = rx_hi * 0.96f; rz_lo = rz_hi * 0.96f; }
    else if (!ok_hi && ok_lo) { c_hi = c_lo + V3{0.0f, (y_hi_h - y_lo_h) * h_scale, 0.0f}; rx_hi = rx_lo * 1.04f; rz_hi = rz_lo * 1.04f; }
    constexpr int kU = 24;
    constexpr int kV = 2;
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float t = static_cast<float>(r) / static_cast<float>(kV);
      const V3 ctr = c_lo * (1.0f - t) + c_hi * t;
      const float rx = rx_lo * (1.0f - t) + rx_hi * t;
      const float rz = rz_lo * (1.0f - t) + rz_hi * t;
      for (int c = 0; c <= kU; ++c) {
        const float a = 2.0f * kPi * static_cast<float>(c % kU) / static_cast<float>(kU);
        const V3 dir{std::cos(a), 0.0f, std::sin(a)};
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {ctr.x + dir.x * rx, ctr.y, ctr.z + dir.z * rz};
        nrms[k] = norm3({dir.x / std::max(rx, 1e-4f), 0.0f, dir.z / std::max(rz, 1e-4f)});
      }
    }
    emit_thick_cloth_sheet(props, pts, nrms, kU, kV, 0.0028f * h_scale, mat, joint_id, ao, ao * 0.78f, true);
  };

    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat: {
        emit_lukas_hero_props(props, sub, base_mesh, low_mesh, out_mesh, h_scale, res);
        break;
      }

      case CharacterOutfitPreset::ArtjomMechanicVest: {
        // Clear safety goggles resting cleanly on forehead + elastic strap + steel vernier caliper & yellow Zollstock!
        const float gy = eye_l.y + 0.056f * h_scale;
        const float gz = eye_l.z + 0.046f * h_scale;
        for (float sx : {1.0f, -1.0f}) {
          emit_box(props, {sx * 0.032f * h_scale, gy, gz - 0.004f * h_scale},
                   {1, 0, -sx * 0.25f}, {0, 1, 0}, {sx * 0.25f, 0, 1},
                   {0.029f * h_scale, 0.016f * h_scale, 0.005f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.96f);
        }
        std::vector<V3> gstrap;
        for (int i = 0; i < 24; ++i) {
          const float a = 2.0f * kPi * static_cast<float>(i) / 24.0f;
          gstrap.push_back({std::sin(a) * 0.090f * h_scale, gy - 0.005f * h_scale,
                            (eye_l.z - 0.056f * h_scale) + std::cos(a) * 0.106f * h_scale});
        }
        emit_tube(props, gstrap, 0.0032f * h_scale, 0.0095f * h_scale, 8, true,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 4u, 0.78f);
        // Steel vernier caliper + yellow wooden Zollstock protruding crisply from left chest pocket!
        const float pz = live_z(0.102f, 1.335f, 0.008f);
        emit_box(props, {0.094f * h_scale, 1.345f * h_scale, pz},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.0065f * h_scale, 0.038f * h_scale, 0.0032f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.94f);
        emit_box(props, {0.114f * h_scale, 1.340f * h_scale, pz},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.0085f * h_scale, 0.032f * h_scale, 0.0048f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.92f);
        emit_waist_belt_over_garments(props, sub, &base_mesh, &low_mesh, h_scale, 1.00f, 0.005f, false, true);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::KemalGarageCoveralls: {
        // Thick outward-wound dark-graphite coverall sleeves wrapped & knotted cleanly around waist/hips
        // (NO floating belt buckle clipping through his olive T-shirt!) + red shop rag + steel wrench!
        const float y_k = 0.985f * h_scale;
        std::vector<V3> knot_wrap;
        constexpr int kKW = 36;
        for (int i = 0; i < kKW; ++i) {
          const float a = -kPi + static_cast<float>(i) / static_cast<float>(kKW) * 2.0f * kPi;
          const float sx_p = std::sin(a), cz_p = std::cos(a);
          const float r_ref = std::hypot(sx_p * 0.185f, cz_p * 0.148f) * h_scale;
          knot_wrap.push_back({sx_p * r_ref, y_k + 0.007f * std::sin(a * 3.0f) * h_scale,
                               0.015f * h_scale + cz_p * r_ref});
        }
        emit_tube(props, knot_wrap, 0.025f * h_scale, 0.030f * h_scale, 10, true,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy), 1u, 0.82f);
        const float kz = sample_garment_front_z(base_mesh, 0.0f, y_k, h_scale, 0.148f * h_scale) + 0.026f * h_scale;
        // Central thick sleeve knot + twin hanging cuffed sleeve tails!
        emit_box(props, {0.0f, y_k - 0.006f * h_scale, kz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.034f * h_scale, 0.028f * h_scale, 0.024f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy), 1u, 0.80f);
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{sx * 0.028f * h_scale, y_k - 0.012f * h_scale, kz},
                     {sx * 0.056f * h_scale, y_k - 0.095f * h_scale, kz - 0.006f * h_scale},
                     {sx * 0.068f * h_scale, y_k - 0.175f * h_scale, kz - 0.014f * h_scale}},
                    0.021f * h_scale, 0.015f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy), 1u, 0.78f, true);
        }
        emit_box(props, {-0.185f * h_scale, 0.89f * h_scale, 0.045f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.016f * h_scale, 0.068f * h_scale, 0.022f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.86f);
        emit_cylinder(props, {0.185f * h_scale, 0.86f * h_scale, 0.045f * h_scale},
                      {0.192f * h_scale, 1.02f * h_scale, 0.055f * h_scale},
                      0.007f * h_scale, 0.008f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::MarekWarehouseQuilted: {
        // Yellow carpenter's pencil tucked crisply behind right ear + belt & metallic warehouse keyring!
        const V3 ear_r{-0.082f * h_scale, eye_r.y + 0.012f * h_scale, eye_r.z - 0.065f * h_scale};
        emit_cylinder(props, ear_r + V3{-0.005f * h_scale, -0.022f * h_scale, -0.058f * h_scale},
                      ear_r + V3{-0.002f * h_scale, 0.024f * h_scale, 0.058f * h_scale},
                      0.0042f * h_scale, 0.0038f * h_scale, 6, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 4u, 0.94f);
        emit_waist_belt_over_garments(props, sub, &base_mesh, &low_mesh, h_scale, 1.00f, 0.005f, false, true);
        emit_cylinder(props, {-0.172f * h_scale, 0.96f * h_scale, 0.055f * h_scale},
                      {-0.172f * h_scale, 0.92f * h_scale, 0.055f * h_scale},
                      0.012f * h_scale, 0.010f * h_scale, 10, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 3u;
        break;
      }

      case CharacterOutfitPreset::AnnaTafelCardiganApron: {
        // Tafel canvas apron halter neck strap + central utility chest/hip pockets mounted flush on apron!
        std::vector<V3> neck_strap;
        for (int i = 0; i <= 18; ++i) {
          const float u = static_cast<float>(i) / 18.0f;
          const float ang = -0.32f * kPi + u * 1.64f * kPi;
          neck_strap.push_back({na.cx + std::sin(ang) * (na.rx + 0.018f * h_scale),
                                1.36f * h_scale + 0.112f * std::sin(u * kPi) * h_scale,
                                na.cz + std::cos(ang) * (na.rz + 0.022f * h_scale)});
        }
        emit_tube(props, neck_strap, 0.0040f * h_scale, 0.0115f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.84f, true);
        // Front slate canvas apron pockets (flush onto `base_mesh`, which contains the apron!)
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(props, base_mesh, sx * 0.058f, 0.97f, 0.044f, 0.052f, h_scale,
                            static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 0u);
        }
        // Wooden clothes pegs / notebook edge tucked neatly into right apron pocket!
        const float pz = sample_garment_front_z(base_mesh, -0.058f * h_scale, 1.025f * h_scale, h_scale, 0.145f * h_scale);
        emit_box(props, {-0.058f * h_scale, 1.032f * h_scale, pz + 0.009f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.024f * h_scale, 0.022f * h_scale, 0.004f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt), 1u, 0.90f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::TimurRadioHoodieRig: {
        // Studio boom-mic headphones resting visibly around neck (OUTSIDE hoodie collar!) +
        // Olive BaunaMesh tactical chest rig with angled shoulder harness straps, 3 flap pouches & dual SMA whips!
        const float hy = na.y_base + 0.024f * h_scale;
        std::vector<V3> hband;
        for (int i = 0; i <= 18; ++i) {
          const float u = static_cast<float>(i) / 18.0f;
          const float a = 0.24f * kPi + u * 1.52f * kPi;
          hband.push_back({na.cx + std::sin(a) * (na.rx + 0.036f * h_scale),
                           hy - 0.012f * std::cos(a) * h_scale,
                           na.cz + std::cos(a) * (na.rz + 0.040f * h_scale)});
        }
        emit_tube(props, hband, 0.0075f * h_scale, 0.0130f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 3u, 0.80f, true);
        for (float sx : {-1.0f, 1.0f}) {
          const V3 cup{na.cx + sx * (na.rx + 0.026f * h_scale), hy - 0.008f * h_scale, na.cz + na.rz + 0.032f * h_scale};
          emit_cylinder(props, cup - V3{sx * 0.018f * h_scale, 0, 0}, cup + V3{sx * 0.018f * h_scale, 0, 0},
                        0.036f * h_scale, 0.033f * h_scale, 18, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), 3u, 0.78f);
          // Angled olive-grey chest rig shoulder harness straps curving cleanly over shoulders!
          std::vector<V3> hstrap;
          for (int k = 0; k <= 12; ++k) {
            const float u = static_cast<float>(k) / 12.0f;
            const float over = smoothstep01(0.74f, 1.0f, u);
            const float xh = sx * (0.072f + 0.056f * std::min(1.0f, u * 1.25f));
            const float yh = 1.27f + 0.190f * std::min(1.0f, u * 1.20f) - 0.040f * over;
            const float zh_f = live_z(xh, yh, 0.006f);
            const float zh = zh_f * (1.0f - over) + (-0.065f * h_scale) * over;
            hstrap.push_back({xh * h_scale, yh * h_scale, zh});
          }
          emit_tube(props, hstrap, 0.0042f * h_scale, 0.0155f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.84f, true);
        }
        // Swivel boom mic projecting cleanly from left earcup
        emit_tube(props,
                  {{na.cx + (na.rx + 0.034f * h_scale), hy - 0.006f * h_scale, na.cz + na.rz + 0.050f * h_scale},
                   {na.cx + 0.072f * h_scale, hy + 0.026f * h_scale, na.cz + na.rz + 0.105f * h_scale}},
                  0.0028f * h_scale, 0.0028f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 3u, 0.86f, true);
        // Backing chest rig platform + 3 structured olive radio pouches w/ top flaps & dual SMA whip antennas!
        const float rig_z = live_z(0.0f, 1.22f, 0.008f);
        emit_box(props, {0.0f, 1.22f * h_scale, rig_z}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.108f * h_scale, 0.062f * h_scale, 0.008f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.76f);
        for (int pi = -1; pi <= 1; ++pi) {
          const float px = static_cast<float>(pi) * 0.064f * h_scale;
          const float pz_i = live_z(static_cast<float>(pi) * 0.064f, 1.22f, 0.022f);
          emit_box(props, {px, 1.22f * h_scale, pz_i},
                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.027f * h_scale, 0.054f * h_scale, 0.018f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.84f);
          emit_box(props, {px, 1.258f * h_scale, pz_i + 0.004f * h_scale},
                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.028f * h_scale, 0.018f * h_scale, 0.019f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.88f);
        }
        for (float sx : {0.072f, -0.072f}) {
          const float az = live_z(sx, 1.27f, 0.022f);
          emit_cylinder(props, {sx * h_scale, 1.27f * h_scale, az},
                        {sx * 1.08f * h_scale, 1.48f * h_scale, az - 0.006f * h_scale},
                        0.0026f * h_scale, 0.0018f * h_scale, 8, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.88f);
        }
        res.prop_primitives += 13u;
        break;
      }

      case CharacterOutfitPreset::HannahSurgeonScrubsVest: {
        emit_hannah_hero_props(props, sub, na, base_mesh, out_mesh, live_chest_ref, h_scale, res);
        emit_hannah_ponytail_scrunchie(
            props, skel, h_scale, res, static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0.64f, 0.92f);
        break;
      }

      case CharacterOutfitPreset::DocPhysicianCoatWaistcoat: {
        // Tortoiseshell eyeglasses w/ AR lenses (clean temples, no hanging cords) + 5 waistcoat brass buttons + wristwatch!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, true, false);
        for (int bi = 0; bi < 5; ++bi) {
          const float by = (1.24f - static_cast<float>(bi) * 0.048f) * h_scale;
          const float bz = sample_garment_front_z(base_mesh, 0.0f, by, h_scale, 0.138f * h_scale);
          emit_cylinder(props, {0.0f, by, bz + 0.002f * h_scale}, {0.0f, by, bz + 0.007f * h_scale},
                        0.0056f * h_scale, 0.0056f * h_scale, 10, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.94f);
        }
        const V3 wr_l{0.250f * h_scale, 0.855f * h_scale, 0.005f * h_scale};
        emit_cylinder(props, wr_l + V3{0.020f * h_scale, 0, 0}, wr_l + V3{0.028f * h_scale, 0, 0},
                      0.016f * h_scale, 0.016f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 10u, 0.96f);
        res.prop_primitives += 8u;
        break;
      }

      case CharacterOutfitPreset::JonasArcticParkaKnit: {
        // Thin metal wire-rimmed eyeglasses + surface-conformed diagonal canvas field satchel strap!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, false, false);
        std::vector<V3> strap;
        constexpr int kST = 16;
        for (int k = 0; k <= kST; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kST);
          const float xh = 0.118f - u * 0.305f;
          const float yh = 1.445f - u * 0.555f;
          const float zf = live_z(xh, yh, 0.008f);
          const float z_hip = 0.022f * h_scale;
          const float z = zf * (1.0f - smoothstep01(0.75f, 1.0f, u)) + z_hip * smoothstep01(0.75f, 1.0f, u);
          strap.push_back({xh * h_scale, yh * h_scale, z});
        }
        emit_tube(props, strap, 0.0048f * h_scale, 0.020f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.82f, true);
        emit_box(props, {-0.215f * h_scale, 0.845f * h_scale, 0.010f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.038f * h_scale, 0.095f * h_scale, 0.092f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.82f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::MaximHunterWaxedJacket: {
        // Chest binoculars hanging cleanly on a leather neck strap + brass cartridge belt OUTSIDE waxed jacket + rifle!
        const float bin_z = live_z(0.0f, 1.235f, 0.032f);
        const V3 bin_c{0.0f, 1.235f * h_scale, bin_z};
        // Visible leather binocular neck strap looping cleanly behind collar!
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> bstrap;
          for (int k = 0; k <= 10; ++k) {
            const float u = static_cast<float>(k) / 10.0f;
            const float xh = sx * (0.036f + 0.050f * u);
            const float yh = 1.275f + 0.175f * u;
            bstrap.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.009f)});
          }
          emit_tube(props, bstrap, 0.0032f * h_scale, 0.0068f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f, true);
          emit_cylinder(props, bin_c + V3{sx * 0.032f * h_scale, 0.048f * h_scale, 0.0f},
                        bin_c + V3{sx * 0.038f * h_scale, -0.056f * h_scale, 0.006f * h_scale},
                        0.018f * h_scale, 0.026f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f);
          emit_cylinder(props, bin_c + V3{sx * 0.038f * h_scale, -0.054f * h_scale, 0.006f * h_scale},
                        bin_c + V3{sx * 0.038f * h_scale, -0.059f * h_scale, 0.006f * h_scale},
                        0.022f * h_scale, 0.022f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        }
        emit_box(props, bin_c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.032f * h_scale, 0.016f * h_scale, 0.014f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
        // Leather cartridge belt + brass rounds wrapped strictly OUTSIDE the live olive hunting jacket!
        emit_waist_belt_over_garments(props, sub, &out_mesh, &low_mesh, h_scale, 0.99f, 0.006f, true, true);
        // Classic wood-stock bolt-action rifle slung diagonally behind back
        emit_cylinder(props, {-0.14f * h_scale, 0.96f * h_scale, -0.168f * h_scale},
                      {0.145f * h_scale, 1.66f * h_scale, -0.155f * h_scale},
                      0.010f * h_scale, 0.009f * h_scale, 10, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
        emit_box(props, {-0.08f * h_scale, 1.12f * h_scale, -0.168f * h_scale},
                 {0.93f, -0.37f, 0}, {0.37f, 0.93f, 0}, {0, 0, 1},
                 {0.022f * h_scale, 0.24f * h_scale, 0.018f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f);
        res.prop_primitives += 10u;
        break;
      }

      case CharacterOutfitPreset::NicoLinemanCopperJacket: {
        // Braided oxidized copper-bronze shoulder grounding patch plates & straps + round analog field meter
        // on visible lanyard + lineman tool belt OUTSIDE the live jacket!
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> cstrap;
          for (int k = 0; k <= 6; ++k) {
            const float u = static_cast<float>(k) / 6.0f;
            const float xh = sx * (0.095f + 0.088f * u);
            const float yh = 1.448f - 0.055f * u;
            const float z = live_z(xh, yh, 0.006f) * (1.0f - 0.55f * u);
            cstrap.push_back({xh * h_scale, yh * h_scale, z});
          }
          emit_tube(props, cstrap, 0.0055f * h_scale, 0.0175f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.92f, true);
        }
        const float mz = live_z(0.0f, 1.240f, 0.016f);
        const V3 mc{0.0f, 1.240f * h_scale, mz};
        // Visible thin lanyard up to collar
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{sx * 0.012f * h_scale, 1.275f * h_scale, mz},
                     {sx * 0.055f * h_scale, 1.425f * h_scale, live_z(sx * 0.055f, 1.425f, 0.006f)}},
                    0.0022f * h_scale, 0.0022f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        }
        emit_cylinder(props, mc - V3{0, 0, 0.012f * h_scale}, mc + V3{0, 0, 0.010f * h_scale},
                      0.028f * h_scale, 0.028f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.82f);
        emit_cylinder(props, mc + V3{0, 0, 0.009f * h_scale}, mc + V3{0, 0, 0.014f * h_scale},
                      0.022f * h_scale, 0.022f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        // Waist tool belt wrapped cleanly OUTSIDE the live rubberized lineman jacket!
        emit_waist_belt_over_garments(props, sub, &out_mesh, &low_mesh, h_scale, 1.00f, 0.006f, false, true);
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::LeonCharcoalAnorak: {
        // Worn fingerless dark leather gloves conformed directly onto live `Skin_Hands` + matte waist belt!
        for (const auto& p : skel.parts) {
          if (p.name != "Skin_Hands" || p.positions.empty()) continue;
          const size_t hnv = p.positions.size() / 3u;
          std::vector<int32_t> remap(hnv, -1);
          const uint32_t vb0 = static_cast<uint32_t>(props.positions.size() / 3u);
          for (size_t t = 0; t + 2u < p.indices.size(); t += 3u) {
            const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
            if (p.positions[a * 3u + 1u] < 0.725f * h_scale ||
                p.positions[b * 3u + 1u] < 0.725f * h_scale ||
                p.positions[c * 3u + 1u] < 0.725f * h_scale) {
              continue;
            }
            auto add_gv = [&](uint32_t hi) -> uint32_t {
              if (remap[hi] >= 0) return static_cast<uint32_t>(remap[hi]);
              const uint32_t ni = static_cast<uint32_t>(props.positions.size() / 3u) - vb0;
              remap[hi] = static_cast<int32_t>(ni);
              const V3 hp{p.positions[hi * 3u], p.positions[hi * 3u + 1u], p.positions[hi * 3u + 2u]};
              const V3 hn = norm3({p.normals[hi * 3u], p.normals[hi * 3u + 1u], p.normals[hi * 3u + 2u]});
              const uint8_t jid = (hi < p.vertex_joint_id.size()) ? p.vertex_joint_id[hi] : 12u;
              push_vert(props, hp + hn * (0.0020f * h_scale), hn,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), jid, 0.78f);
              return ni;
            };
            props.indices.push_back(vb0 + add_gv(a));
            props.indices.push_back(vb0 + add_gv(b));
            props.indices.push_back(vb0 + add_gv(c));
          }
          ++res.prop_primitives;
        }
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 1.01f, 0.005f, false, false);
        ++res.prop_primitives;
        break;
      }

      case CharacterOutfitPreset::KatjaTraumaScrubs: {
        // Utility belt + tucked pale-blue nitrile surgical glove on left hip + metallic trauma shears on right hip!
        emit_waist_belt_over_garments(props, sub, &base_mesh, &low_mesh, h_scale, 0.99f, 0.006f, false, true);
        const float gz = live_z(0.088f, 0.940f, 0.012f);
        for (int fi = 0; fi < 4; ++fi) {
          const float fx = (0.068f + static_cast<float>(fi) * 0.013f) * h_scale;
          emit_tube(props,
                    {{fx, 0.990f * h_scale, gz + 0.004f * h_scale},
                     {fx - 0.003f * h_scale, 0.930f * h_scale, gz + 0.008f * h_scale},
                     {fx - 0.004f * h_scale, 0.870f * h_scale, gz + 0.003f * h_scale}},
                    0.0082f * h_scale, 0.0065f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.92f, true);
        }
        // Stainless-steel trauma shears clipped on right waist (`x < 0`)
        const float sz = live_z(-0.088f, 0.955f, 0.012f);
        for (float sx : {-1.0f, 1.0f}) {
          emit_cylinder(props, {(-0.095f + sx * 0.012f) * h_scale, 0.985f * h_scale, sz + 0.005f * h_scale},
                        {(-0.085f - sx * 0.008f) * h_scale, 0.885f * h_scale, sz + 0.002f * h_scale},
                        0.0034f * h_scale, 0.0024f * h_scale, 8, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        }
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::HannesElectricianApron: {
        // Leather neck apron strap + waist tie + coiled copper cable on left shoulder + orange dielectric HV gloves!
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> astrap;
          for (int k = 0; k <= 8; ++k) {
            const float u = static_cast<float>(k) / 8.0f;
            const float xh = sx * (0.092f - 0.026f * u);
            const float yh = 1.36f + 0.105f * u;
            astrap.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.008f)});
          }
          emit_tube(props, astrap, 0.0038f * h_scale, 0.011f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        }
        // Coiled heavy copper power cable draped over left shoulder (`x > 0`)
        for (int ci = 0; ci < 3; ++ci) {
          std::vector<V3> coil;
          const float cr = (0.056f + static_cast<float>(ci) * 0.009f) * h_scale;
          for (int k = 0; k <= 16; ++k) {
            const float a = 2.0f * kPi * static_cast<float>(k) / 16.0f;
            coil.push_back({(0.145f + std::cos(a) * 0.018f) * h_scale,
                            1.365f * h_scale + std::sin(a) * cr * 1.45f,
                            std::cos(a) * cr * 1.15f});
          }
          emit_tube(props, coil, 0.0052f * h_scale, 0.0052f * h_scale, 6, true,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.84f);
        }
        // Safety-orange dielectric high-voltage lineman gloves hanging from left apron ring!
        const float hvz = live_z(0.135f, 0.86f, 0.022f);
        for (int gi = 0; gi < 2; ++gi) {
          const float gx = (0.125f + static_cast<float>(gi) * 0.032f) * h_scale;
          emit_cylinder(props, {gx, 0.96f * h_scale, hvz}, {gx + 0.008f * h_scale, 0.74f * h_scale, hvz + 0.008f * h_scale},
                        0.026f * h_scale, 0.022f * h_scale, 12, true,
                        static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.88f);
        }
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::MalikFpvTechVest: {
        // Contoured matte-black DJI-style FPV drone headset goggles with twin optical camera ports, foam gasket & antennas!
        const float ey = 0.5f * (eye_l.y + eye_r.y) + 0.062f * h_scale;
        const float ez = 0.5f * (eye_l.z + eye_r.z) + 0.036f * h_scale;
        std::vector<V3> visor_arc;
        for (int k = 0; k <= 10; ++k) {
          const float u = -1.0f + 2.0f * static_cast<float>(k) / 10.0f;
          visor_arc.push_back({u * 0.064f * h_scale, ey, ez + (1.0f - u * u) * 0.016f * h_scale});
        }
        emit_tube(props, visor_arc, 0.020f * h_scale, 0.024f * h_scale, 10, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 4u, 0.42f, true);
        // Twin vertical FPV omni antennas + glossy dark optical visor domes!
        for (float sx : {-1.0f, 1.0f}) {
          emit_cylinder(props, {sx * 0.052f * h_scale, ey + 0.020f * h_scale, ez},
                        {sx * 0.060f * h_scale, ey + 0.088f * h_scale, ez - 0.008f * h_scale},
                        0.0028f * h_scale, 0.0020f * h_scale, 8, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), 4u, 0.50f);
          emit_cylinder(props, {sx * 0.030f * h_scale, ey, ez + 0.024f * h_scale},
                        {sx * 0.030f * h_scale, ey, ez + 0.032f * h_scale},
                        0.015f * h_scale, 0.014f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.94f);
        }
        std::vector<V3> fstrap;
        for (int k = 0; k <= 14; ++k) {
          const float a = -0.58f * kPi + static_cast<float>(k) / 14.0f * 1.16f * kPi;
          fstrap.push_back({std::sin(a) * 0.084f * h_scale, ey - 0.006f * h_scale * (1.0f - std::cos(a)),
                            ez - 0.090f * h_scale - std::cos(a) * 0.096f * h_scale});
        }
        emit_tube(props, fstrap, 0.0036f * h_scale, 0.012f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 4u, 0.46f, true);
        // Compact silver fiber-optic spool reel clipped to right hip (`x < 0`)
        const V3 sp_c{-0.175f * h_scale, 0.89f * h_scale, live_z(-0.14f, 0.89f, 0.018f)};
        emit_cylinder(props, sp_c - V3{0.016f * h_scale, 0, 0}, sp_c + V3{0.016f * h_scale, 0, 0},
                      0.044f * h_scale, 0.044f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::OlafBrawlerLeatherVest: {
        // Brass pocket watch on black neck lanyard + athletic cotton wrist wrap on right wrist + belt keyring!
        const float wz = live_z(0.0f, 1.245f, 0.014f);
        const V3 wc{0.0f, 1.245f * h_scale, wz};
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{sx * 0.009f * h_scale, 1.275f * h_scale, wz},
                     {sx * 0.056f * h_scale, 1.435f * h_scale, live_z(sx * 0.056f, 1.435f, 0.006f)}},
                    0.0022f * h_scale, 0.0022f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f, true);
        }
        emit_cylinder(props, wc - V3{0, 0, 0.007f * h_scale}, wc + V3{0, 0, 0.009f * h_scale},
                      0.022f * h_scale, 0.022f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        // Wrapped off-white athletic cotton wrist bandage fitted strictly onto live right forearm/wrist geometry!
        V3 wr_top{}, wr_bot{};
        size_t wr_tc = 0u, wr_bc = 0u;
        for (size_t i = 0; i < sub.pos.size(); ++i) {
          const V3& pp = sub.pos[i];
          if (pp.x > -0.15f * h_scale) continue;
          const float yh = pp.y / h_scale;
          if (yh >= 0.865f && yh <= 0.905f) { wr_top = wr_top + pp; ++wr_tc; }
          else if (yh >= 0.810f && yh <= 0.845f) { wr_bot = wr_bot + pp; ++wr_bc; }
        }
        const V3 wp0 = (wr_tc >= 4u) ? (wr_top * (1.0f / static_cast<float>(wr_tc)))
                                     : V3{-0.250f * h_scale, 0.882f * h_scale, -0.025f * h_scale};
        const V3 wp1 = (wr_bc >= 4u) ? (wr_bot * (1.0f / static_cast<float>(wr_bc)))
                                     : V3{-0.258f * h_scale, 0.825f * h_scale, -0.020f * h_scale};
        float r_wr = 0.031f * h_scale;
        if (wr_tc >= 4u) {
          float rmax = 0.0f;
          for (size_t i = 0; i < sub.pos.size(); ++i) {
            const V3& pp = sub.pos[i];
            if (pp.x > -0.15f * h_scale) continue;
            if (std::fabs(pp.y - wp0.y) < 0.022f * h_scale) {
              rmax = std::max(rmax, std::hypot(pp.x - wp0.x, pp.z - wp0.z));
            }
          }
          if (rmax > 0.018f * h_scale && rmax < 0.055f * h_scale) r_wr = rmax + 0.0028f * h_scale;
        }
        emit_cylinder(props, wp0, wp1, r_wr, r_wr * 0.92f, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 11u, 0.90f);
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 1.00f, 0.006f, false, false);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::SabineLookoutParkaBraid: {
        // Compact olive-gunmetal roof-prism binoculars on wide matte-black woven neck strap + twin leather bail tabs
        // + mustard-ochre ribbed knit beanie tucked organically out of right hip parka pocket!
        // Tight +-1.5 cm local sweater-front Z sampler (`base_mesh` ONLY) so ZERO floating gap or parka poke-through!
        auto sweater_z = [&](float xh, float yh, float pad_m = 0.0045f) -> float {
          const float px = xh * h_scale, py = yh * h_scale;
          float best = -1e9f;
          const size_t nv = base_mesh.positions.size() / 3u;
          for (size_t i = 0; i < nv; ++i) {
            const float vx = base_mesh.positions[i * 3u], vy = base_mesh.positions[i * 3u + 1u], vz = base_mesh.positions[i * 3u + 2u];
            if (vz > 0.015f * h_scale && std::fabs(vx - px) <= 0.015f * h_scale && std::fabs(vy - py) <= 0.015f * h_scale) {
              best = std::max(best, vz);
            }
          }
          if (best < -1e8f) best = sample_garment_front_z(base_mesh, px, py, h_scale, 0.128f * h_scale);
          return best + pad_m * h_scale;
        };
        const uint8_t c_gun = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        const uint8_t c_blk = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
        const uint8_t c_len = static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens);
        const uint8_t c_bee = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
        const float bin_yh = 1.120f, bin_xh = 0.041f;
        const float bin_z = sweater_z(0.0f, bin_yh, 0.014f);
        const V3 bin_c{0.0f, bin_yh * h_scale, bin_z};
        for (float sx : {-1.0f, 1.0f}) {
          const float bx = sx * bin_xh * h_scale;
          const float bz = sweater_z(sx * bin_xh, bin_yh, 0.014f);
          const V3 bc{bx, bin_yh * h_scale, bz};
          // Main roof-prism olive-gunmetal barrel (ao 0.56f dark gunmetal)
          emit_cylinder(props, bc + V3{0, -0.044f * h_scale, 0}, bc + V3{0, 0.038f * h_scale, 0},
                        0.0172f * h_scale, 0.0175f * h_scale, 16, true, c_gun, 2u, 0.56f);
          // Black rubber eyecup collar & upper eyepiece rim (`y_h ~ 1.15..1.175`)
          emit_cylinder(props, bc + V3{0, 0.032f * h_scale, 0}, bc + V3{0, 0.054f * h_scale, 0},
                        0.0162f * h_scale, 0.0152f * h_scale, 16, true, c_blk, 2u, 0.48f);
          emit_cylinder(props, bc + V3{0, 0.052f * h_scale, 0}, bc + V3{0, 0.057f * h_scale, 0},
                        0.0132f * h_scale, 0.0128f * h_scale, 14, true, c_blk, 2u, 0.42f);
          // Black rubber objective collar & recessed crystal glass objective lens (`y_h ~ 1.06..1.08`)
          emit_cylinder(props, bc + V3{0, -0.050f * h_scale, 0}, bc + V3{0, -0.044f * h_scale, 0},
                        0.0185f * h_scale, 0.0188f * h_scale, 16, true, c_blk, 2u, 0.46f);
          emit_cylinder(props, bc + V3{0, -0.047f * h_scale, 0.003f * h_scale},
                        bc + V3{0, -0.053f * h_scale, 0.004f * h_scale},
                        0.0145f * h_scale, 0.0138f * h_scale, 16, true, c_len, 2u, 0.96f);
        }
        // Twin open-bridge arms + vertical central hinge & knurled focus wheel
        emit_box(props, bin_c + V3{0, 0.036f * h_scale, 0.003f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.026f * h_scale, 0.0065f * h_scale, 0.0105f * h_scale}, c_gun, 2u, 0.54f);
        emit_box(props, bin_c + V3{0, -0.022f * h_scale, 0.003f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.026f * h_scale, 0.0060f * h_scale, 0.0105f * h_scale}, c_gun, 2u, 0.54f);
        emit_cylinder(props, bin_c + V3{0, -0.034f * h_scale, 0.002f * h_scale},
                      bin_c + V3{0, 0.034f * h_scale, 0.002f * h_scale},
                      0.0095f * h_scale, 0.0095f * h_scale, 14, true, c_gun, 2u, 0.62f);
        emit_cylinder(props, bin_c + V3{0, -0.012f * h_scale, 0.003f * h_scale},
                      bin_c + V3{0, 0.018f * h_scale, 0.003f * h_scale},
                      0.0122f * h_scale, 0.0122f * h_scale, 16, true, c_gun, 2u, 0.74f);
        for (float sx : {-1.0f, 1.0f}) {
          // Wide matte-black woven neck strap looping from barrel lugs up around collar under hood!
          std::vector<V3> sp;
          std::vector<float> rx_s, ry_s;
          for (int k = 0; k <= 14; ++k) {
            const float u = static_cast<float>(k) / 14.0f;
            const float xh = sx * (0.044f + 0.024f * std::sin(u * 1.45f) + 0.020f * u * u);
            const float yh = 1.155f + u * 0.285f;
            const float z = (u < 0.78f) ? sweater_z(xh, yh, 0.0045f)
                                        : (sweater_z(sx * 0.072f, 1.415f, 0.0045f) * (1.0f - (u - 0.78f) / 0.22f * 0.45f) +
                                           (na.cz + na.rz * 0.92f) * ((u - 0.78f) / 0.22f * 0.45f));
            sp.push_back({xh * h_scale, yh * h_scale, z});
            rx_s.push_back(0.0042f * h_scale);
            ry_s.push_back((0.0135f + 0.0028f * u) * h_scale);
          }
          emit_tube_var(props, sp, rx_s, ry_s, 8, false, c_blk, 2u, 0.44f, true);
          // Metal lug link + triangular black leather buckle tab + short flared adjuster tail
          const float lz = sweater_z(sx * 0.045f, 1.165f, 0.006f);
          emit_cylinder(props, {sx * 0.043f * h_scale, 1.168f * h_scale, lz},
                        {sx * 0.048f * h_scale, 1.190f * h_scale, lz},
                        0.0032f * h_scale, 0.0032f * h_scale, 8, true, c_gun, 2u, 0.64f);
          emit_box(props, {sx * 0.051f * h_scale, 1.242f * h_scale, sweater_z(sx * 0.051f, 1.242f, 0.008f)},
                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                   {0.0115f * h_scale, 0.024f * h_scale, 0.0042f * h_scale}, c_blk, 2u, 0.52f);
          std::vector<V3> tail;
          for (int k = 0; k <= 4; ++k) {
            const float u = static_cast<float>(k) / 4.0f;
            const float xh = sx * (0.050f + 0.008f * std::sin(u * 2.2f) - 0.010f * u);
            const float yh = 1.215f - u * 0.048f;
            tail.push_back({xh * h_scale, yh * h_scale, sweater_z(xh, yh, 0.006f)});
          }
          emit_tube(props, tail, 0.0026f * h_scale, 0.0075f * h_scale, 6, false, c_blk, 2u, 0.44f, true);
          // Curved adjuster keeper loop
          emit_box(props, {sx * 0.052f * h_scale, 1.275f * h_scale, sweater_z(sx * 0.052f, 1.275f, 0.008f)},
                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                   {0.0072f * h_scale, 0.0042f * h_scale, 0.0032f * h_scale}, c_blk, 2u, 0.50f);
        }
        // Mustard-ochre chunky ribbed knit beanie protruding organically out of right hip parka pocket (`x < 0`)
        const float bee_xh = -0.180f, bee_yh = 0.942f;
        const float bee_pz = sample_garment_front_z(live_chest_ref, bee_xh * h_scale, 0.965f * h_scale, h_scale,
                                                    live_z(-0.17f, 0.96f, 0.014f));
        const V3 bee_c{bee_xh * h_scale, bee_yh * h_scale, bee_pz + 0.018f * h_scale};
        // Core folded dome body tucked down into pocket opening
        emit_cylinder(props, bee_c + V3{0.010f * h_scale, -0.056f * h_scale, -0.008f * h_scale},
                      bee_c + V3{-0.006f * h_scale, 0.056f * h_scale, 0.004f * h_scale},
                      0.029f * h_scale, 0.026f * h_scale, 16, true, c_bee, 1u, 0.88f);
        // Sculpted chunky ribbed knit cuff lobes & folded crown ridges (reads unmistakably as ribbed wool knit!)
        for (int ri = 0; ri < 5; ++ri) {
          const float t = static_cast<float>(ri) / 4.0f;
          const float rx_o = (ri - 2) * 0.0085f;
          const V3 p0 = bee_c + V3{rx_o * h_scale + 0.004f * h_scale, -0.042f * h_scale, -0.010f * h_scale};
          const V3 p1 = bee_c + V3{rx_o * 0.90f * h_scale - 0.004f * h_scale, (0.048f + 0.010f * std::sin(t * kPi)) * h_scale, 0.004f * h_scale};
          emit_tube(props, {p0, p1}, 0.0064f * h_scale, 0.0105f * h_scale, 8, false, c_bee, 1u, 0.86f + 0.06f * t, true);
        }
        // Folded cuff roll wrapping around upper crown rim
        std::vector<V3> cuff_beam;
        for (int k = 0; k <= 6; ++k) {
          const float a = -0.3f * kPi + static_cast<float>(k) / 6.0f * 1.15f * kPi;
          cuff_beam.push_back(bee_c + V3{std::cos(a) * 0.032f * h_scale + 0.003f * h_scale,
                                         0.036f * h_scale + std::sin(a) * 0.011f * h_scale,
                                         -0.014f * h_scale + std::sin(a) * 0.008f * h_scale});
        }
        emit_tube(props, cuff_beam, 0.0080f * h_scale, 0.0115f * h_scale, 8, false, c_bee, 1u, 0.90f, true);
        res.prop_primitives += 24u;
        break;
      }

      case CharacterOutfitPreset::JensWaxedFieldJacket: {
        // Rectangular tortoiseshell glasses + black DSLR camera resting cleanly on chest leather neck strap (ZERO floating hip block!)
        emit_eyeglasses(props, eye_l, eye_r, h_scale, true, false);
        const float cam_z = live_z(0.0f, 1.175f, 0.034f);
        const V3 cam{0.0f, 1.175f * h_scale, cam_z};
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> cstrap;
          for (int k = 0; k <= 10; ++k) {
            const float u = static_cast<float>(k) / 10.0f;
            const float xh = sx * (0.048f + 0.028f * u);
            const float yh = 1.205f + 0.235f * u;
            cstrap.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.008f)});
          }
          emit_tube(props, cstrap, 0.0028f * h_scale, 0.0065f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f, true);
        }
        emit_box(props, cam, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.056f * h_scale, 0.036f * h_scale, 0.028f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f);
        emit_cylinder(props, cam + V3{0, 0, 0.026f * h_scale}, cam + V3{0, 0, 0.068f * h_scale},
                      0.024f * h_scale, 0.022f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
        emit_cylinder(props, cam + V3{0, 0, 0.066f * h_scale}, cam + V3{0, 0, 0.072f * h_scale},
                      0.019f * h_scale, 0.019f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 1.00f, 0.006f, false, false);
        res.prop_primitives += 8u;
        break;
      }

      case CharacterOutfitPreset::IngaPoliceTactical: {
        // 3 tactical MOLLE chest pouches + bright yellow police command armband on left sleeve + duty belt!
        for (int pi = -1; pi <= 1; ++pi) {
          const float px = static_cast<float>(pi) * 0.058f;
          const float pz = live_z(px, 1.11f, 0.012f);
          emit_box(props, {px * h_scale, 1.11f * h_scale, pz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                   {0.024f * h_scale, 0.044f * h_scale, 0.016f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f);
        }
        // POLIZEI chest patch plate on upper-right vest chest
        const float chz = live_z(-0.072f, 1.295f, 0.008f);
        emit_box(props, {-0.072f * h_scale, 1.295f * h_scale, chz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.044f * h_scale, 0.016f * h_scale, 0.004f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.92f);
        // Yellow Polizei command armband wrapped snugly onto live left upper sleeve (`x > 0`)
        emit_fitted_armband(1.0f, 1.275f, 1.215f, 0.0028f,
                            static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 8u, 0.92f);
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 0.99f, 0.007f, false, true);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::ViktorArcticParka: {
        // Pair of hanging shearling fur mittens on chest cord + heavy leather tool belt w/ wrench & screwdriver!
        for (float sx : {-1.0f, 1.0f}) {
          const float mz = live_z(sx * 0.088f, 1.155f, 0.024f);
          emit_cylinder(props, {sx * 0.082f * h_scale, 1.245f * h_scale, mz},
                        {sx * 0.095f * h_scale, 1.085f * h_scale, mz + 0.010f * h_scale},
                        0.036f * h_scale, 0.042f * h_scale, 12, true,
                        static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.86f);
        }
        emit_waist_belt_over_garments(props, sub, &out_mesh, nullptr, h_scale, 0.97f, 0.008f, false, true);
        // Steel garage wrench hanging from left tool belt loop!
        const float wrz = live_z(0.115f, 0.90f, 0.022f);
        emit_cylinder(props, {0.115f * h_scale, 0.975f * h_scale, wrz},
                      {0.125f * h_scale, 0.785f * h_scale, wrz + 0.005f * h_scale},
                      0.0085f * h_scale, 0.0070f * h_scale, 10, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::MartaHunterFleece: {
        // Woven cloth headscarf wrapped cleanly across upper forehead & crown + leather belt w/ hip pouch & sheath!
        std::vector<V3> scarf;
        const float sy = 0.5f * (eye_l.y + eye_r.y) + 0.068f * h_scale;
        const float sz = 0.5f * (eye_l.z + eye_r.z) - 0.050f * h_scale;
        for (int k = 0; k < 28; ++k) {
          const float a = 2.0f * kPi * static_cast<float>(k) / 28.0f;
          scarf.push_back({std::sin(a) * 0.086f * h_scale, sy - 0.018f * h_scale * (1.0f - std::cos(a)),
                           sz + std::cos(a) * 0.104f * h_scale});
        }
        emit_tube(props, scarf, 0.0075f * h_scale, 0.024f * h_scale, 8, true,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 4u, 0.86f);
        emit_waist_belt_over_garments(props, sub, &out_mesh, &low_mesh, h_scale, 0.99f, 0.007f, false, true);
        const float knz = live_z(-0.085f, 0.94f, 0.020f);
        emit_box(props, {-0.085f * h_scale, 0.94f * h_scale, knz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.016f * h_scale, 0.056f * h_scale, 0.012f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 1u, 0.84f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::DamirOutcastLeather: {
        // Contoured 3-lame hammered steel shoulder pauldron fitted flush onto live right deltoid (`x < 0`)
        // + dense surface-hugging crossed leather chest harness!
        V3 sh_ctr{-0.185f * h_scale, 1.395f * h_scale, -0.006f * h_scale};
        float sh_rx = 0.058f * h_scale;
        float sh_rz = 0.056f * h_scale;
        {
          V3 sum{};
          std::vector<V3> pts;
          const ProceduralBoneMesh& ref_arm = !out_mesh.positions.empty() ? out_mesh : base_mesh;
          const size_t nv = ref_arm.positions.size() / 3u;
          for (size_t i = 0; i < nv; ++i) {
            const float px = ref_arm.positions[i * 3u];
            const float py = ref_arm.positions[i * 3u + 1u];
            const float pz = ref_arm.positions[i * 3u + 2u];
            if (px < -0.145f * h_scale && py >= 1.330f * h_scale && py <= 1.445f * h_scale) {
              sum = sum + V3{px, py, pz};
              pts.push_back({px, py, pz});
            }
          }
          if (pts.size() >= 8u) {
            sh_ctr = sum * (1.0f / static_cast<float>(pts.size()));
            float mx = 0.042f * h_scale, mz = 0.042f * h_scale;
            for (const V3& p : pts) {
              mx = std::max(mx, std::fabs(p.x - sh_ctr.x));
              mz = std::max(mz, std::fabs(p.z - sh_ctr.z));
            }
            sh_rx = std::clamp(mx, 0.044f * h_scale, 0.068f * h_scale);
            sh_rz = std::clamp(mz, 0.044f * h_scale, 0.066f * h_scale);
          }
        }
        // Emit 3 overlapping contoured deltoid lames descending smoothly over the lateral acromion/deltoid arc
        for (int li = 0; li < 3; ++li) {
          const float y_hi = (1.448f - static_cast<float>(li) * 0.034f) * h_scale;
          const float y_lo = (1.402f - static_cast<float>(li) * 0.034f) * h_scale;
          const float pad  = (0.0085f + static_cast<float>(li) * 0.0022f) * h_scale;
          const float phi_span = (1.12f - static_cast<float>(li) * 0.06f);
          constexpr int kU = 12;
          constexpr int kV = 3;
          std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
          std::vector<V3> nrms(pts.size());
          for (int r = 0; r <= kV; ++r) {
            const float tv = static_cast<float>(r) / static_cast<float>(kV);
            const float y  = y_lo * (1.0f - tv) + y_hi * tv;
            // Dome inward smoothly toward the acromioclavicular crown on the top lame
            const float dome_in = (li == 0) ? (0.34f * tv * tv) : (0.06f * tv);
            const float r_x_l = (sh_rx + pad) * (1.0f - dome_in);
            const float r_z_l = (sh_rz + pad) * (1.0f - 0.14f * dome_in);
            const float x_shift = (li == 0) ? (0.018f * h_scale * tv * tv) : 0.0f;
            for (int c = 0; c <= kU; ++c) {
              const float tu = -1.0f + 2.0f * static_cast<float>(c) / static_cast<float>(kU);
              const float phi = tu * phi_span;  // 0 = pure lateral (-X), + = anterior (+Z), - = posterior (-Z)
              const float nx_l = -std::cos(phi);
              const float nz_l = std::sin(phi);
              const float ny_l = (li == 0) ? (0.48f * tv) : (0.14f * tv);
              const size_t k = static_cast<size_t>(r * (kU + 1) + c);
              pts[k] = {sh_ctr.x + x_shift + nx_l * r_x_l,
                        y + 0.006f * h_scale * std::cos(phi * 1.2f) * (1.0f - tv),
                        sh_ctr.z + nz_l * r_z_l};
              nrms[k] = norm3({nx_l, ny_l, nz_l});
            }
          }
          emit_thick_cloth_sheet(props, pts, nrms, kU, kV, 0.0042f * h_scale,
                                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 9u,
                                 0.90f - 0.04f * static_cast<float>(li), 0.62f, false);
        }
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> hstrap;
          for (int k = 0; k <= 18; ++k) {
            const float u = static_cast<float>(k) / 18.0f;
            const float xh = sx * (0.140f - 0.280f * u);
            const float yh = 1.425f - 0.425f * u;
            hstrap.push_back({xh * h_scale, yh * h_scale, live_z_wide(xh, yh, 0.0115f)});
          }
          emit_tube(props, hstrap, 0.0040f * h_scale, 0.015f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        }
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 0.99f, 0.007f, false, true);
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::MeiLinUndergroundScrubs: {
        // Eyeglasses + curved surgical safety goggles pushed neatly onto crown + bright crimson armband on left sleeve!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, false, false);
        const float gy = 0.5f * (eye_l.y + eye_r.y) + 0.072f * h_scale;
        const float gz = 0.5f * (eye_l.z + eye_r.z) + 0.018f * h_scale;
        std::vector<V3> brow_bar;
        for (int k = 0; k <= 10; ++k) {
          const float u = -1.0f + 2.0f * static_cast<float>(k) / 10.0f;
          brow_bar.push_back({u * 0.056f * h_scale, gy + (1.0f - u * u) * 0.010f * h_scale,
                              gz + (1.0f - u * u) * 0.016f * h_scale});
        }
        emit_tube(props, brow_bar, 0.0038f * h_scale, 0.0044f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 4u, 0.45f, true);
        for (float sx : {-1.0f, 1.0f}) {
          emit_cylinder(props, {sx * 0.028f * h_scale, gy - 0.002f * h_scale, gz + 0.010f * h_scale},
                        {sx * 0.028f * h_scale, gy + 0.004f * h_scale, gz + 0.015f * h_scale},
                        0.016f * h_scale, 0.016f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.94f);
        }
        // Crimson underground surgeon armband wrapped snugly onto live left upper sleeve (`x > 0`)
        emit_fitted_armband(1.0f, 1.270f, 1.210f, 0.0028f,
                            static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 8u, 0.92f);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::KarlHeinzHazardCoat: {
        // Dual curved surface-hugging reflective firefighter hazard bands across upper chest & lower hem
        // + matching high-visibility sleeve cuffs + waist belt (ZERO flat floating boxes!)
        for (float by_h : {1.23f, 0.94f}) {
          for (float sx : {-1.0f, 1.0f}) {
            constexpr int kU = 12;
            constexpr int kV = 1;
            const float hh = 0.015f;
            std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
            std::vector<V3> nrms(pts.size());
            for (int r = 0; r <= kV; ++r) {
              const float yh = by_h + (r == 0 ? -hh : hh);
              for (int c = 0; c <= kU; ++c) {
                const float tu = static_cast<float>(c) / static_cast<float>(kU);
                // Keep CCW outer normal (+Z) on both left & right panels by sweeping left-to-right (`x` ascending)
                const float x0 = (sx > 0.0f) ? 0.044f : -0.166f;
                const float x1 = (sx > 0.0f) ? 0.166f : -0.044f;
                const float xh = x0 + (x1 - x0) * tu;
                const float pz = live_z_wide(xh, yh, 0.0052f);
                const size_t k = static_cast<size_t>(r * (kU + 1) + c);
                pts[k] = {xh * h_scale, yh * h_scale, pz};
                nrms[k] = norm3({xh * 1.4f, 0.0f, 1.0f});
              }
            }
            emit_thick_cloth_sheet(props, pts, nrms, kU, kV, 0.0028f * h_scale,
                                   static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u,
                                   0.94f, 0.72f, false);
          }
        }
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 0.99f, 0.007f, false, true);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::KlaraWatchmaker1910: {
        // Brass watchmaker's monocle loupe hanging on thin chest chain + waist leather tool-apron tie!
        const float lz = live_z(-0.024f, 1.225f, 0.010f);
        const V3 lc{-0.024f * h_scale, 1.225f * h_scale, lz};
        emit_cylinder(props, lc - V3{0, 0, 0.008f * h_scale}, lc + V3{0, 0, 0.008f * h_scale},
                      0.018f * h_scale, 0.018f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        emit_cylinder(props, lc + V3{0, 0, 0.007f * h_scale}, lc + V3{0, 0, 0.010f * h_scale},
                      0.014f * h_scale, 0.014f * h_scale, 14, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{lc.x, lc.y + 0.018f * h_scale, lz},
                     {sx * 0.048f * h_scale, 1.425f * h_scale, live_z(sx * 0.048f, 1.425f, 0.005f)}},
                    0.0018f * h_scale, 0.0018f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.92f, true);
        }
        emit_waist_belt_over_garments(props, sub, &out_mesh, nullptr, h_scale, 1.03f, 0.006f, false, false);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::FriedrichRegencyCoat1810: {
        // Contoured 20-segment surface-hugging 1810 leather chest bandolier (ZERO coat clipping!)
        // carrying 7 brass scientific measurement vials cleanly proud of the Regency coat!
        constexpr int kU = 20;
        constexpr int kV = 2;
        const float dx_dir = 0.290f;
        const float dy_dir = -0.410f;
        const float d_len = std::hypot(dx_dir, dy_dir);
        // Perpendicular ribbon-width vector in XY so outer surface `T_u x T_v` faces +Z
        const float px_w = (-dy_dir / d_len) * 0.019f;
        const float py_w = (dx_dir / d_len) * 0.019f;
        std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
        std::vector<V3> nrms(pts.size());
        for (int r = 0; r <= kV; ++r) {
          const float tv = -1.0f + 2.0f * static_cast<float>(r) / static_cast<float>(kV);
          for (int c = 0; c <= kU; ++c) {
            const float u = static_cast<float>(c) / static_cast<float>(kU);
            const float xh = -0.142f + dx_dir * u + px_w * tv;
            const float yh = 1.415f + dy_dir * u + py_w * tv;
            const float pz = live_z_wide(xh, yh, 0.0125f);
            const size_t k = static_cast<size_t>(r * (kU + 1) + c);
            pts[k] = {xh * h_scale, yh * h_scale, pz};
            nrms[k] = norm3({xh * 1.1f, 0.05f, 1.0f});
          }
        }
        emit_thick_cloth_sheet(props, pts, nrms, kU, kV, 0.0044f * h_scale,
                               static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.82f, 0.58f, false);
        for (int vi = 0; vi < 7; ++vi) {
          const float u = 0.16f + 0.68f * static_cast<float>(vi) / 6.0f;
          const float xh = -0.142f + dx_dir * u;
          const float yh = 1.415f + dy_dir * u;
          const float vz = live_z_wide(xh, yh, 0.0235f);
          emit_cylinder(props, {(xh - 0.008f) * h_scale, (yh + 0.020f) * h_scale, vz},
                        {(xh + 0.008f) * h_scale, (yh - 0.020f) * h_scale, vz},
                        0.0082f * h_scale, 0.0082f * h_scale, 12, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        }
        res.prop_primitives += 8u;
        break;
      }

      case CharacterOutfitPreset::LinaClimberHarness: {
        // Complete 3D climbing harness (waist belt + twin leg loops + 4 carabiners + lumbar chalk bag) + Meshtastic node!
        emit_climbing_harness(props, sub, &low_mesh, h_scale);
        const V3 mp{-0.148f * h_scale, 0.945f * h_scale, 0.045f * h_scale};
        emit_box(props, mp, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.018f * h_scale, 0.036f * h_scale, 0.028f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.90f);
        emit_cylinder(props, mp + V3{0.0f, 0.036f * h_scale, 0.0f}, mp + V3{0.0f, 0.118f * h_scale, 0.0f},
                      0.0028f * h_scale, 0.0022f * h_scale, 6, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0u, 0.78f);
        res.prop_primitives += 10u;
        break;
      }

      case CharacterOutfitPreset::KiraSkaterBlack:
      case CharacterOutfitPreset::KiraDenimHalter:
      case CharacterOutfitPreset::KiraCargoMiniSkirt: {
        // Tight local anterior-Z garment sampler: prevents `sample_garment_front_z`'s ±2.8 cm vertical window
        // from grabbing the protruding bust apex 3 cm below straps/bow-tie or the wider hip flare below the narrow waist!
        auto front_z_tight = [&](float x_h, float y_h, float tol_x_h, float tol_y_h, float fb_h, float pad_h) -> float {
          float z_found = -1e9f;
          const float xw = x_h * h_scale, yw = y_h * h_scale;
          const float tx = tol_x_h * h_scale, ty = tol_y_h * h_scale;
          for (const ProceduralBoneMesh* ref : {&live_chest_ref, &base_mesh}) {
            if (!ref || ref->positions.empty()) continue;
            const size_t nv = ref->positions.size() / 3u;
            for (size_t i = 0U; i < nv; ++i) {
              const float px = ref->positions[i * 3u];
              const float py = ref->positions[i * 3u + 1u];
              const float pz = ref->positions[i * 3u + 2u];
              if (pz > 0.01f * h_scale && std::fabs(px - xw) <= tx && std::fabs(py - yw) <= ty) {
                z_found = std::max(z_found, pz);
              }
            }
            if (z_found > 0.01f * h_scale) break;
          }
          if (z_found <= 0.01f * h_scale) {
            // Fall back to live skin substrate (upper chest / clavicle / anterior neck) before using a constant!
            const float tx_s = tx * 1.45f, ty_s = ty * 1.65f;
            for (const V3& sp : sub.pos) {
              if (sp.z > -0.02f * h_scale && std::fabs(sp.x - xw) <= tx_s && std::fabs(sp.y - yw) <= ty_s) {
                z_found = std::max(z_found, sp.z);
              }
            }
          }
          const float z = (z_found > -0.02f * h_scale) ? z_found : (fb_h * h_scale);
          return z + pad_h * h_scale;
        };
        // Exact-surface-first `low_z`: hugs Kira's narrow 24.1 cm athletic waist (`low_mesh` & skin) with ZERO floating gap!
        auto low_z = [&](float x_h, float y_h, float pad_m = 0.004f) -> float {
          const float fb = 0.092f * h_scale;
          float z_found = -1e9f;
          const float xw = x_h * h_scale, yw = y_h * h_scale;
          if (!low_mesh.positions.empty()) {
            const size_t nv = low_mesh.positions.size() / 3u;
            for (size_t i = 0U; i < nv; ++i) {
              const float px = low_mesh.positions[i * 3u];
              const float py = low_mesh.positions[i * 3u + 1u];
              const float pz = low_mesh.positions[i * 3u + 2u];
              if (pz > 0.02f * h_scale && std::fabs(px - xw) <= 0.015f * h_scale && std::fabs(py - yw) <= 0.011f * h_scale) {
                z_found = std::max(z_found, pz);
              }
            }
          }
          for (size_t i = 0U; i < sub.pos.size(); ++i) {
            if (sub.is_torso[i] == 0U) continue;
            const V3& sp = sub.pos[i];
            if (std::fabs(sp.y - yw) < 0.016f * h_scale &&
                std::fabs(sp.x - xw) < 0.018f * h_scale && sp.z > 0.02f * h_scale) {
              z_found = std::max(z_found, sp.z);
            }
          }
          const float z = (z_found > 0.02f * h_scale) ? z_found : fb;
          return z + pad_m * h_scale;
        };

        if (outfit == CharacterOutfitPreset::KiraCargoMiniSkirt) {
          // Phase K26 Rooftop Miniskirt Outfit (`kira_neumann_light_miniskirt_rooftop_2030` 1:1!):
          // Pale khaki woven canvas D-ring belt + 4 denim loops + front-right clipped matte-black radio pouch & whip antenna!
          emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 0.994f, 0.0016f, false, false, 0.96f);
          for (float lx_b : {-0.106f, -0.052f, 0.062f, 0.112f}) {
            const float lz_b = low_z(lx_b, 0.994f, 0.0044f);
            emit_box(props, {lx_b * h_scale, 0.994f * h_scale, lz_b}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                     {0.0052f * h_scale, 0.0185f * h_scale, 0.0026f * h_scale},
                     static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), 0u, 0.84f);
          }
          // Rectangular brushed-silver D-ring waist buckle at front-center
          {
            const float bz_bk = low_z(0.0f, 0.994f, 0.0052f);
            emit_box(props, {0.0f, 0.994f * h_scale, bz_bk}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                     {0.0155f * h_scale, 0.0125f * h_scale, 0.0028f * h_scale},
                     static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.90f);
          }
          // Compact matte-black handheld radio inside hang-pouch clipped to right-front belt (`x = -0.068, y = 0.928`, Ref Rooftop!)
          {
            const float rz_rad = low_z(-0.068f, 0.932f, 0.0115f);
            const V3 rp{-0.068f * h_scale, 0.930f * h_scale, rz_rad};
            emit_box(props, rp, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                     {0.0215f * h_scale, 0.036f * h_scale, 0.0145f * h_scale},
                     static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0u, 0.64f);
            emit_box(props, rp + V3{0.0f, 0.018f * h_scale, 0.0142f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                     {0.0145f * h_scale, 0.012f * h_scale, 0.0018f * h_scale},
                     static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.42f);
            // Antenna & top knob rising cleanly above waistband (`y = 0.966 -> 1.115`)
            emit_cylinder(props, rp + V3{-0.011f * h_scale, 0.036f * h_scale, 0.0f},
                          rp + V3{-0.012f * h_scale, 0.048f * h_scale, 0.0f},
                          0.0046f * h_scale, 0.0040f * h_scale, 8, true,
                          static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.86f);
            emit_cylinder(props, rp + V3{-0.012f * h_scale, 0.048f * h_scale, 0.0f},
                          rp + V3{-0.018f * h_scale, 0.188f * h_scale, -0.004f * h_scale},
                          0.0034f * h_scale, 0.0019f * h_scale, 6, true,
                          static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0u, 0.64f);
            emit_cylinder(props, rp + V3{0.008f * h_scale, 0.036f * h_scale, 0.0f},
                          rp + V3{0.008f * h_scale, 0.044f * h_scale, 0.0f},
                          0.0042f * h_scale, 0.0038f * h_scale, 8, true,
                          static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0u, 0.62f);
            // Canvas belt clip loop connecting pouch top to khaki waistband (`y = 0.966 -> 1.006`)
            const float clip_z = low_z(-0.068f, 0.994f, 0.0046f);
            emit_box(props, {rp.x, 0.994f * h_scale, clip_z}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                     {0.0145f * h_scale, 0.0165f * h_scale, 0.0032f * h_scale},
                     static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), 0u, 0.80f);
          }
          res.prop_primitives += 7u;
          break;
        }

        // Phase K14/K26 Authentic Matte-Black Handheld Walkie-Talkie & Flexible Rubber Whip Antenna clipped cleanly
        // flush outside right denim front-hip pocket (`x = -0.144`, `y = 0.946`) with real oval carabiner ring!
        const float kz_hip = low_z(-0.144f, 0.954f, 0.0075f);
        const V3 kp{-0.146f * h_scale, 0.946f * h_scale, kz_hip};
        emit_box(props, kp, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.0175f * h_scale, 0.044f * h_scale, 0.0185f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0u, 0.64f);
        // Radio speaker bezel + brushed silver fascia trim + top rotary channel knob + PTT side button!
        emit_box(props, kp + V3{0.0f, 0.010f * h_scale, 0.0188f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.0128f * h_scale, 0.0185f * h_scale, 0.0024f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.42f);
        emit_box(props, kp + V3{0.0180f * h_scale, 0.006f * h_scale, 0.0f}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.0026f * h_scale, 0.010f * h_scale, 0.0068f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0u, 0.70f);
        emit_cylinder(props, kp + V3{0.0065f * h_scale, 0.044f * h_scale, 0.0f},
                      kp + V3{0.0065f * h_scale, 0.056f * h_scale, 0.0f},
                      0.0048f * h_scale, 0.0044f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0u, 0.62f);
        // Tapered rubber whip antenna with metallic ferrule collar
        emit_cylinder(props, kp + V3{-0.0065f * h_scale, 0.044f * h_scale, 0.0f},
                      kp + V3{-0.0065f * h_scale, 0.056f * h_scale, 0.0f},
                      0.0050f * h_scale, 0.0042f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.86f);
        emit_cylinder(props, kp + V3{-0.0065f * h_scale, 0.056f * h_scale, 0.0f},
                      kp + V3{-0.0075f * h_scale, 0.176f * h_scale, 0.002f * h_scale},
                      0.0034f * h_scale, 0.0018f * h_scale, 6, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0u, 0.66f);
        res.prop_primitives += 6u;
        // Phase K1/K2/K7/K9/K26: Crisp ribbon-tie halter bow, snug khaki canvas D-ring belt, denim loops & rivets!
        if (outfit == CharacterOutfitPreset::KiraDenimHalter) {
          // Phase K9/K26 Flush Denim-Waistband Khaki Woven Canvas D-Ring Belt (`y = 0.996f`) + 4 front denim belt loops!
          emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 0.996f, 0.0016f, false, false, 0.96f);
          for (float lx_b : {-0.112f, -0.060f, 0.058f, 0.114f}) {
            const float lz_b = low_z(lx_b, 0.996f, 0.0046f);
            emit_box(props, {lx_b * h_scale, 0.996f * h_scale, lz_b}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                     {0.0052f * h_scale, 0.0190f * h_scale, 0.0028f * h_scale},
                     static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), 0u, 0.84f);
          }
          // Twin brushed-silver D-ring buckle loops + tucked horizontal khaki canvas belt tail along left waistband!
          {
            const float by_belt = 0.996f * h_scale;
            for (int dr = 0; dr < 2; ++dr) {
              const float dx_r = (0.014f + 0.0095f * static_cast<float>(dr)) * h_scale;
              const float bz_d = low_z(dx_r / h_scale, 0.996f, 0.0052f);
              std::vector<V3> dring;
              for (int k = 0; k < 12; ++k) {
                const float a = 2.0f * kPi * static_cast<float>(k) / 12.0f;
                dring.push_back({dx_r + std::cos(a) * 0.0066f * h_scale,
                                 by_belt + std::sin(a) * 0.0132f * h_scale,
                                 bz_d + 0.0018f * h_scale * std::sin(a)});
              }
              emit_tube(props, dring, 0.0021f * h_scale, 0.0021f * h_scale, 6, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.92f, false);
            }
            // Neatly tucked horizontal khaki canvas belt tail hugging the left waist curve flush!
            const std::vector<V3> tail_pts{
                {0.025f * h_scale, by_belt, low_z(0.025f, 0.996f, 0.0046f)},
                {0.058f * h_scale, by_belt - 0.001f * h_scale, low_z(0.058f, 0.995f, 0.0046f)},
                {0.090f * h_scale, by_belt - 0.002f * h_scale, low_z(0.090f, 0.994f, 0.0044f)},
                {0.116f * h_scale, by_belt - 0.004f * h_scale, low_z(0.116f, 0.992f, 0.0040f)},
            };
            emit_tube(props, tail_pts, 0.0026f * h_scale, 0.0118f * h_scale, 8, false,
                      static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0u, 0.96f, true);
          }
          const uint8_t tie_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
          // Phase K26/K27 Broad Ribbed White Halter Straps anchored at outer-top of C-cup (`xh = 0.082, yh = 1.338`)
          // sampling live cloth + clavicle/neck skin substrate with C1 endpoint lock into neck collar (ZERO throat zigzag!)
          {
            const float inv_h = 1.0f / std::max(0.1f, h_scale);
            const float ang_start = 0.28f * kPi;
            const float rx_end = (na.rx + 0.0035f * h_scale) * 1.03f;
            const float rz_end = na.rz + 0.0045f * h_scale;
            const float x_join_pos = (na.cx + std::sin(ang_start) * rx_end) * inv_h;
            const float x_join_neg = (na.cx - std::sin(ang_start) * rx_end) * inv_h;
            const float y_join = ((na.y_base + 0.018f * h_scale) - 0.026f * h_scale) * inv_h;
            const float z_join = na.cz + std::cos(ang_start) * rz_end + 0.004f * h_scale;
            auto strap_z = [&](float x_h, float y_h, float u_to_neck) -> float {
              const float zb = front_z_tight(x_h, y_h, 0.020f, 0.014f, z_join * inv_h, 0.0030f);
              const float zs = front_z_tight(x_h * 0.92f, y_h - 0.010f, 0.018f, 0.012f, z_join * inv_h, 0.0030f);
              const float z_surf = std::max(zb, zs);
              const float blend_neck = smoothstep01(0.62f, 1.0f, u_to_neck);
              return z_surf * (1.0f - blend_neck) + z_join * blend_neck;
            };
            std::vector<V3> h_neck;
            for (int s_i = 0; s_i < 8; ++s_i) {
              const float u = static_cast<float>(s_i) / 8.0f;
              const float xh = 0.082f + (x_join_pos - 0.082f) * std::pow(u, 0.92f);
              const float yh = 1.338f + (y_join - 1.338f) * u;
              h_neck.push_back({xh * h_scale, yh * h_scale, strap_z(xh, yh, u)});
            }
            constexpr int kHN = 20;
            for (int k = 0; k <= kHN; ++k) {
              const float u = static_cast<float>(k) / static_cast<float>(kHN);
              const float ang = ang_start + u * (2.0f * kPi - 2.0f * ang_start);
              const float end_t = std::pow(std::fabs(u - 0.5f) * 2.0f, 1.85f);
              const float r_x = (na.rx + 0.0035f * h_scale) * (1.0f + 0.03f * end_t);
              const float r_z = na.rz + 0.0045f * h_scale;
              const float px = na.cx + std::sin(ang) * r_x;
              const float py = (na.y_base + 0.018f * h_scale) - 0.026f * end_t * h_scale;
              const float pz = na.cz + std::cos(ang) * r_z + 0.004f * end_t * h_scale;
              h_neck.push_back({px, py, pz});
            }
            for (int s_i = 1; s_i <= 8; ++s_i) {
              const float u = static_cast<float>(s_i) / 8.0f;
              const float xh = x_join_neg + (-0.082f - x_join_neg) * std::pow(u, 1.08f);
              const float yh = y_join + (1.338f - y_join) * u;
              h_neck.push_back({xh * h_scale, yh * h_scale, strap_z(xh, yh, 1.0f - u)});
            }
            emit_tube(props, h_neck, 0.0030f * h_scale, 0.0148f * h_scale, 8, false, tie_mat, 2u, 0.84f, true);
          }
          // Phase K26 Sculpted Ribbed Cotton Keyhole Bow-Tie + Hanging Ribbon Tails (Ref 1 & portrait 2K 1:1!)
          {
            const float by = 1.256f * h_scale;
            const float bz = front_z_tight(0.0f, 1.256f, 0.022f, 0.014f, 0.115f, 0.0042f);
            // Compact pinched center knot
            emit_box(props, {0.0f, by, bz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                     {0.0058f * h_scale, 0.0052f * h_scale, 0.0040f * h_scale}, tie_mat, 2u, 0.88f);
            for (float sx_b : {-1.0f, 1.0f}) {
              // Soft folded ribbon bow ear angled gently down & outward, tightly draping over fuller C-cup cleavage curve
              std::vector<V3> loop_pts;
              for (int k = 0; k <= 10; ++k) {
                const float u = static_cast<float>(k) / 10.0f;
                const float a = u * kPi;
                const float xh = sx_b * (0.0045f + 0.0175f * std::sin(a) * (1.0f - 0.14f * u));
                const float yh = (by + (0.0032f - 0.0200f * std::pow(u, 1.1f)) * h_scale) / h_scale;
                const float z_bust = front_z_tight(xh, yh, 0.016f, 0.010f, 0.116f, 0.0036f);
                loop_pts.push_back({xh * h_scale, yh * h_scale, z_bust + 0.0022f * h_scale * std::sin(a)});
              }
              emit_tube(props, loop_pts, 0.0025f * h_scale, 0.0032f * h_scale, 6, false, tie_mat, 2u, 0.88f, true);
              // Twin softly waving hanging ribbon tails cascading down the keyhole toward upper midriff
              std::vector<V3> cord_pts;
              for (int c_i = 0; c_i <= 5; ++c_i) {
                const float ct = static_cast<float>(c_i) / 5.0f;
                const float xh = sx_b * (0.0025f + 0.0075f * ct + 0.0018f * std::sin(ct * kPi * 1.5f));
                const float yh = (by - (0.004f + 0.062f * ct) * h_scale) / h_scale;
                const float cz = front_z_tight(xh, yh, 0.016f, 0.012f, 0.112f, 0.0040f);
                cord_pts.push_back({xh * h_scale, yh * h_scale, cz});
              }
              emit_tube(props, cord_pts, 0.0023f * h_scale, 0.0019f * h_scale, 6, false, tie_mat, 2u, 0.86f, true);
            }
          }
          // Phase K26 Oval Silver Aluminum Carabiner Loop clipping matte-black hip radio flush to right denim belt!
          {
            const V3 clip_c{kp.x + 0.010f * h_scale, 0.996f * h_scale, kp.z - 0.012f * h_scale};
            std::vector<V3> carab;
            for (int k = 0; k < 12; ++k) {
              const float a = 2.0f * kPi * static_cast<float>(k) / 12.0f;
              carab.push_back({clip_c.x + std::cos(a) * 0.0095f * h_scale,
                               clip_c.y + std::sin(a) * 0.0195f * h_scale,
                               clip_c.z + 0.0022f * h_scale * std::sin(a)});
            }
            emit_tube(props, carab, 0.0026f * h_scale, 0.0026f * h_scale, 6, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.92f, false);
          }
          // Phase K17/K26 Flush Brushed Copper Denim Front-Pocket Rivets & Waist Fly Button!
          for (float rx_d : {-0.120f, -0.062f, 0.062f, 0.120f}) {
            const float rz_d = low_z(rx_d, 0.964f, 0.0034f);
            emit_cylinder(props, {rx_d * h_scale, 0.964f * h_scale, rz_d},
                          {rx_d * h_scale, 0.964f * h_scale, rz_d + 0.0026f * h_scale},
                          0.0034f * h_scale, 0.0030f * h_scale, 8, true,
                          static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.86f);
          }
          {
            const float bz_fly = low_z(0.0f, 0.982f, 0.0034f);
            emit_cylinder(props, {0.0f, 0.982f * h_scale, bz_fly},
                          {0.0f, 0.982f * h_scale, bz_fly + 0.0034f * h_scale},
                          0.0066f * h_scale, 0.0062f * h_scale, 10, true,
                          static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.88f);
          }
          // Phase K26 Twin woven skate bracelets measured live on Kira's right forearm/wrist (`jid == 11u`)!
          {
            V3 w_sum{};
            size_t w_cnt = 0u;
            float w_min_y = 1e9f;
            for (size_t i = 0U; i < sub.pos.size(); ++i) {
              if (sub.jid_a[i] != 11u) continue;
              const V3& sp = sub.pos[i];
              if (sp.x > 0.0f) continue;
              w_min_y = std::min(w_min_y, sp.y);
            }
            float w_rx = 0.024f * h_scale, w_rz = 0.024f * h_scale;
            if (w_min_y < 1e8f) {
              for (size_t i = 0U; i < sub.pos.size(); ++i) {
                if (sub.jid_a[i] != 11u) continue;
                const V3& sp = sub.pos[i];
                if (sp.x > 0.0f || sp.y > w_min_y + 0.036f * h_scale) continue;
                w_sum = w_sum + sp;
                ++w_cnt;
              }
            }
            if (w_cnt >= 8u) {
              const V3 w_ctr = w_sum * (1.0f / static_cast<float>(w_cnt));
              w_rx = 0.020f * h_scale;
              w_rz = 0.020f * h_scale;
              for (size_t i = 0U; i < sub.pos.size(); ++i) {
                if (sub.jid_a[i] != 11u) continue;
                const V3& sp = sub.pos[i];
                if (sp.x > 0.0f || sp.y > w_min_y + 0.036f * h_scale) continue;
                w_rx = std::max(w_rx, std::fabs(sp.x - w_ctr.x));
                w_rz = std::max(w_rz, std::fabs(sp.z - w_ctr.z));
              }
              w_rx = std::clamp(w_rx + 0.0036f * h_scale, 0.022f * h_scale, 0.036f * h_scale);
              w_rz = std::clamp(w_rz + 0.0036f * h_scale, 0.022f * h_scale, 0.036f * h_scale);
              for (int bi = 0; bi < 2; ++bi) {
                const float wy_b = w_ctr.y - (0.004f + 0.011f * static_cast<float>(bi)) * h_scale;
                std::vector<V3> b_ring;
                for (int k = 0; k < 14; ++k) {
                  const float a = 2.0f * kPi * static_cast<float>(k) / 14.0f;
                  b_ring.push_back({w_ctr.x + w_rx * std::cos(a), wy_b, w_ctr.z + w_rz * std::sin(a)});
                }
                emit_tube(props, b_ring, 0.0026f * h_scale, 0.0026f * h_scale, 6, true,
                          static_cast<uint8_t>(bi == 0 ? BoneMaterialKind::GearLeather : BoneMaterialKind::GearMetalHardware),
                          11u, 0.84f, false);
              }
            }
          }
          res.prop_primitives += 14u;
        }
        break;
      }

      case CharacterOutfitPreset::HannahAthleticLeggings:
      case CharacterOutfitPreset::HannahTrailRunner:
      case CharacterOutfitPreset::HannahPleatedSkirt:
      case CharacterOutfitPreset::HannahSonnenfestDenim: {
        const bool is_sonnenfest = (outfit == CharacterOutfitPreset::HannahSonnenfestDenim);
        const uint8_t sn_upper = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
        const uint8_t sn_lace = is_sonnenfest
                                    ? static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt)
                                    : static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
        emit_hannah_ponytail_scrunchie(
            props, skel, h_scale, res, static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0.64f,
            is_sonnenfest ? 1.00f : 0.92f);
        emit_hannah_sneaker_micro_details(props, skel, h_scale, sn_upper, sn_lace, true, res);
        emit_hannah_wrist_and_casual_accessories(props, sub, h_scale, is_sonnenfest, res);
        break;
      }

      case CharacterOutfitPreset::HannahWhiteSwimsuit:
      case CharacterOutfitPreset::HannahNavySwimsuit: {
        emit_hannah_ponytail_scrunchie(
            props, skel, h_scale, res, static_cast<uint8_t>(BoneMaterialKind::GearLeather), 0.62f, 0.62f);
        break;
      }

      case CharacterOutfitPreset::BanditBalaclavaRig: {
        // Crimson outcast armband on left upper arm + 3 matte-black chest rig mag pouches + tactical belt!
        const V3 ac{0.214f * h_scale, 1.245f * h_scale, 0.002f * h_scale};
        std::vector<V3> band;
        for (int s = 0; s < 20; ++s) {
          const float a = 2.0f * kPi * static_cast<float>(s) / 20.0f;
          band.push_back({ac.x + std::cos(a) * 0.056f * h_scale, ac.y, ac.z + std::sin(a) * 0.056f * h_scale});
        }
        emit_tube(props, band, 0.0038f * h_scale, 0.028f * h_scale, 8, true,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 8u, 0.88f);
        for (int pi = -1; pi <= 1; ++pi) {
          const float px = static_cast<float>(pi) * 0.062f;
          const float pz = live_z_wide(px, 1.135f, 0.014f);
          emit_box(props, {px * h_scale, 1.135f * h_scale, pz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                   {0.025f * h_scale, 0.056f * h_scale, 0.016f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f);
        }
        emit_waist_belt_over_garments(props, sub, &low_mesh, &out_mesh, h_scale, 0.99f, 0.007f, false, true);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::BanditHoodedDuster: {
        // Weathered tactical waist belt + crossbody rucksack strap (`#14` Bandit Stalker)
        emit_waist_belt_over_garments(props, sub, &low_mesh, &out_mesh, h_scale, 0.99f, 0.007f, false, true);
        std::vector<V3> sling;
        for (int k = 0; k <= 10; ++k) {
          const float u = static_cast<float>(k) / 10.0f;
          const float xh = -0.135f + 0.270f * u;
          const float yh = 1.410f - 0.380f * u;
          sling.push_back({xh * h_scale, yh * h_scale, live_z_wide(xh, yh, 0.008f)});
        }
        emit_tube(props, sling, 0.0036f * h_scale, 0.018f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        res.prop_primitives += 4u;
        break;
      }

      default:
        break;
    }

}

}  // namespace bs::anatomy::clothing_detail
