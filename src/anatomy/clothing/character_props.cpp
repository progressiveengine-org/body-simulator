// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Signature 3D character props mounted flush on live draped garments for all 26 adult NPCs.
 */
#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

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

    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat: {
        // Green-gold Union Council shield emblem with gold rim flush on left wool coat chest!
        const float bz = live_z(0.112f, 1.325f, 0.004f);
        emit_box(props, {0.112f * h_scale, 1.325f * h_scale, bz},
                 {0.98f, 0, -0.18f}, {0, 1, 0}, {0.18f, 0, 0.98f},
                 {0.017f * h_scale, 0.021f * h_scale, 0.0032f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.94f);
        emit_box(props, {0.112f * h_scale, 1.325f * h_scale, bz + 0.0022f * h_scale},
                 {0.98f, 0, -0.18f}, {0, 1, 0}, {0.18f, 0, 0.98f},
                 {0.012f * h_scale, 0.015f * h_scale, 0.0018f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        // Leather belt on trousers/sweater (inside open coat!) + BaunaMesh belt radio & whip antenna
        emit_waist_belt_over_garments(props, sub, &base_mesh, &low_mesh, h_scale, 1.01f, 0.005f, false, true);
        const float rz = sample_garment_front_z(low_mesh, -0.145f * h_scale, 0.99f * h_scale, h_scale, 0.085f * h_scale);
        emit_box(props, {-0.145f * h_scale, 0.99f * h_scale, rz + 0.018f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.020f * h_scale, 0.048f * h_scale, 0.015f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 1u, 0.80f);
        emit_cylinder(props, {-0.155f * h_scale, 1.035f * h_scale, rz + 0.018f * h_scale},
                      {-0.155f * h_scale, 1.185f * h_scale, rz + 0.018f * h_scale},
                      0.0025f * h_scale, 0.0018f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.90f);
        res.prop_primitives += 5u;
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
        // Iconic Dual-Head Medical Stethoscope draped naturally in parallel over clavicles/vest (ZERO chest X-cross!)
        std::vector<V3> steth;
        for (int i = 0; i <= 24; ++i) {
          const float u = static_cast<float>(i) / 24.0f;
          const float a = 0.24f * kPi + u * 1.52f * kPi;
          const float drop = (u < 0.24f || u > 0.76f)
                                 ? (0.135f * h_scale * (1.0f - std::min(u, 1.0f - u) / 0.24f))
                                 : 0.0f;
          const float x = na.cx + std::sin(a) * (na.rx + 0.026f * h_scale);
          const float y = na.y_base + 0.012f * h_scale - drop;
          float z = na.cz + std::cos(a) * (na.rz + 0.028f * h_scale);
          if (std::cos(a) > 0.2f && y < 1.42f * h_scale) {
            z = std::max(z, sample_garment_front_z(live_chest_ref, x, y, h_scale, z) + 0.007f * h_scale);
          }
          steth.push_back({x, y, z});
        }
        emit_tube(props, steth, 0.0046f * h_scale, 0.0046f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        // Dual-head stainless steel chestpiece flush on left trauma vest chest!
        const V3 cp{0.088f * h_scale, 1.310f * h_scale, live_z(0.088f, 1.310f, 0.010f)};
        emit_cylinder(props, cp - V3{0, 0, 0.004f * h_scale}, cp + V3{0, 0, 0.008f * h_scale},
                      0.021f * h_scale, 0.021f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        // Brushed steel binaurals resting on right chest
        const V3 bin{-0.088f * h_scale, 1.315f * h_scale, live_z(-0.088f, 1.315f, 0.010f)};
        emit_cylinder(props, bin, bin + V3{-0.012f * h_scale, -0.042f * h_scale, 0.004f * h_scale},
                      0.0032f * h_scale, 0.0032f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.95f);
        emit_cylinder(props, bin, bin + V3{0.014f * h_scale, -0.040f * h_scale, 0.004f * h_scale},
                      0.0032f * h_scale, 0.0032f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.95f);
        // Waist utility belt cleanly OUTSIDE live trauma vest & scrub!
        emit_waist_belt_over_garments(props, sub, &out_mesh, &base_mesh, h_scale, 1.00f, 0.006f, false, true);
        // Folded pale-blue nitrile surgical gloves draped cleanly over right belt (4 contoured finger folds!)
        const float gz = live_z(-0.082f, 0.945f, 0.012f);
        for (int fi = 0; fi < 4; ++fi) {
          const float fx = (-0.102f + static_cast<float>(fi) * 0.013f) * h_scale;
          emit_tube(props,
                    {{fx, 0.995f * h_scale, gz + 0.004f * h_scale},
                     {fx + 0.003f * h_scale, 0.935f * h_scale, gz + 0.008f * h_scale},
                     {fx + 0.005f * h_scale, 0.875f * h_scale, gz + 0.003f * h_scale}},
                    0.0085f * h_scale, 0.0068f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.92f, true);
        }
        res.prop_primitives += 9u;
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
        // Wrapped off-white athletic cotton wrist bandage around right forearm/wrist (`x < 0`)
        emit_cylinder(props, {-0.268f * h_scale, 0.880f * h_scale, 0.006f * h_scale},
                      {-0.278f * h_scale, 0.815f * h_scale, 0.008f * h_scale},
                      0.036f * h_scale, 0.032f * h_scale, 14, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 11u, 0.90f);
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 1.00f, 0.006f, false, false);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::SabineLookoutParkaBraid: {
        // Chest lookout binoculars on neck strap + folded yellow watch beanie tucked at right jacket pocket!
        const float bin_z = live_z(0.0f, 1.240f, 0.028f);
        const V3 bin_c{0.0f, 1.240f * h_scale, bin_z};
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> bstrap;
          for (int k = 0; k <= 10; ++k) {
            const float u = static_cast<float>(k) / 10.0f;
            const float xh = sx * (0.032f + 0.044f * u);
            const float yh = 1.280f + 0.165f * u;
            bstrap.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.008f)});
          }
          emit_tube(props, bstrap, 0.0028f * h_scale, 0.0060f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f, true);
          emit_cylinder(props, bin_c + V3{sx * 0.028f * h_scale, 0.044f * h_scale, 0.0f},
                        bin_c + V3{sx * 0.034f * h_scale, -0.052f * h_scale, 0.006f * h_scale},
                        0.016f * h_scale, 0.023f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f);
          emit_cylinder(props, bin_c + V3{sx * 0.034f * h_scale, -0.050f * h_scale, 0.006f * h_scale},
                        bin_c + V3{sx * 0.034f * h_scale, -0.055f * h_scale, 0.006f * h_scale},
                        0.020f * h_scale, 0.020f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        }
        emit_box(props, bin_c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.028f * h_scale, 0.014f * h_scale, 0.012f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
        // Mustard-yellow knit beanie peeking from right jacket pocket
        emit_cylinder(props, {-0.145f * h_scale, 0.945f * h_scale, live_z(-0.12f, 0.945f, 0.016f)},
                      {-0.160f * h_scale, 0.870f * h_scale, live_z(-0.12f, 0.870f, 0.022f)},
                      0.032f * h_scale, 0.026f * h_scale, 12, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.90f);
        res.prop_primitives += 8u;
        break;
      }

      case CharacterOutfitPreset::JensWaxedFieldJacket: {
        // Rectangular tortoiseshell glasses + black DSLR camera with lens carried on right hip strap!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, true, false);
        const V3 cam{-0.225f * h_scale, 0.865f * h_scale, 0.048f * h_scale};
        emit_box(props, cam, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.058f * h_scale, 0.040f * h_scale, 0.034f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 11u, 0.80f);
        emit_cylinder(props, cam + V3{0, 0, 0.032f * h_scale}, cam + V3{0, 0, 0.082f * h_scale},
                      0.026f * h_scale, 0.024f * h_scale, 14, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 11u, 0.86f);
        emit_cylinder(props, cam + V3{0, 0, 0.080f * h_scale}, cam + V3{0, 0, 0.086f * h_scale},
                      0.021f * h_scale, 0.021f * h_scale, 14, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 11u, 0.96f);
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 1.00f, 0.006f, false, false);
        res.prop_primitives += 6u;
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
        // Yellow Polizei command armband wrapped cleanly around left upper arm (`x > 0`)
        emit_cylinder(props, {0.215f * h_scale, 1.275f * h_scale, -0.004f * h_scale},
                      {0.220f * h_scale, 1.215f * h_scale, -0.004f * h_scale},
                      0.056f * h_scale, 0.054f * h_scale, 16, true,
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
        // Sculpted hammered steel shoulder pauldron on right shoulder (`x < 0`) + crossed chest leather harness!
        emit_cylinder(props, {-0.178f * h_scale, 1.430f * h_scale, 0.0f},
                      {-0.232f * h_scale, 1.320f * h_scale, 0.0f},
                      0.072f * h_scale, 0.068f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 7u, 0.90f);
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> hstrap;
          for (int k = 0; k <= 10; ++k) {
            const float u = static_cast<float>(k) / 10.0f;
            const float xh = sx * (0.145f - 0.290f * u);
            const float yh = 1.425f - 0.425f * u;
            hstrap.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.008f)});
          }
          emit_tube(props, hstrap, 0.0042f * h_scale, 0.016f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        }
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 0.99f, 0.007f, false, true);
        res.prop_primitives += 5u;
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
        // Crimson underground surgeon armband on left upper sleeve (`x > 0`)
        emit_cylinder(props, {0.205f * h_scale, 1.270f * h_scale, -0.004f * h_scale},
                      {0.210f * h_scale, 1.210f * h_scale, -0.004f * h_scale},
                      0.054f * h_scale, 0.052f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 8u, 0.92f);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::KarlHeinzHazardCoat: {
        // Dual horizontal reflective firefighter hazard bands across upper chest & lower hem + belt!
        for (float by_h : {1.23f, 0.94f}) {
          for (float sx : {-1.0f, 1.0f}) {
            const float hz = live_z(sx * 0.112f, by_h, 0.006f);
            emit_box(props, {sx * 0.112f * h_scale, by_h * h_scale, hz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                     {0.058f * h_scale, 0.016f * h_scale, 0.004f * h_scale},
                     static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.94f);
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
        // Diagonal 1810 leather chest bandolier carrying 7 brass scientific measurement vials!
        std::vector<V3> band;
        for (int k = 0; k <= 12; ++k) {
          const float u = static_cast<float>(k) / 12.0f;
          const float xh = -0.145f + 0.295f * u;
          const float yh = 1.415f - 0.415f * u;
          band.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.009f)});
        }
        emit_tube(props, band, 0.0052f * h_scale, 0.022f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        for (int vi = 0; vi < 7; ++vi) {
          const float u = 0.16f + 0.68f * static_cast<float>(vi) / 6.0f;
          const float xh = -0.145f + 0.295f * u;
          const float yh = 1.415f - 0.415f * u;
          const float vz = live_z(xh, yh, 0.020f);
          emit_cylinder(props, {(xh - 0.008f) * h_scale, (yh + 0.020f) * h_scale, vz},
                        {(xh + 0.008f) * h_scale, (yh - 0.020f) * h_scale, vz},
                        0.0082f * h_scale, 0.0082f * h_scale, 12, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        }
        res.prop_primitives += 8u;
        break;
      }

      default:
        break;
    }

}

}  // namespace bs::anatomy::clothing_detail
