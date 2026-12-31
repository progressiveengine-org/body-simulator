// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standalone unit and biomechanical verification suite for the Whole-Body Autonomic
 * Vasomotor, Mammary/Nipple Erectile Reflex, Thoracic Skin Flush & Pelvic/Vaginal
 * Hemodynamic Physiology Engine (`autonomic_arousal_physiology.h/.cpp`).
 *
 * Verifies BOTH editions (`BS_EDITION_FULL == 1` and `BS_EDITION_FULL == 0`):
 *   1. Cold (12 C) vs Tactile vs Sustained Arousal (0.9, 1800 s) nipple-areolar reflex,
 *      thoracic vasomotor flush, breast venous engorgement, and HR/BP elevation.
 *   2. Sustained duration kinetics (t = 0 s, 60 s, 900 s, 1800 s, 3600 s, 7200 s),
 *      continuous-time ODE integrator parity, post-stimulus detumescence decay,
 *      strict [18, 95] adult age clamping, and 22y -> 78y estrogen modulation.
 *   3. 3D mammary/nipple/areola/thoracic flush mesh morphs (unified envelope & split
 *      nipple/mammary parts) with finite unit normals, zero fold-over, and zero NaNs.
 *   4. FULL-edition pelvic & internal vaginal hemodynamics (tenting, orgasmic platform,
 *      perfusion surge, mucosal color shift, external perineal response, cross-module
 *      coupling, and single/double-wall `apply_internal_vaginal_tenting_to_mesh`).
 *   5. CENSORED (`BS_EDITION_FULL == 0`) strict disablement/zeroing of all pelvic and
 *      vaginal arousal models while preserving non-reproductive autonomic pathways.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "physiology/autonomic_arousal_physiology.h"

namespace {

int g_checks = 0;

void require(bool cond, const char* msg, int line) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "[FAIL] autonomic_arousal_physiology_test:%d: %s\n", line, msg);
    std::exit(EXIT_FAILURE);
  }
}

#define BS_REQUIRE(cond, msg) require((cond), (msg), __LINE__)

constexpr float kPi = 3.14159265358979323846f;

bool check_all_finite_unit_normals(const bs::anatomy::ProceduralBoneMesh& mesh) {
  const size_t nv = mesh.positions.size() / 3u;
  if (mesh.normals.size() != nv * 3u) return false;
  for (size_t i = 0u; i < nv; ++i) {
    const float px = mesh.positions[i * 3u + 0u];
    const float py = mesh.positions[i * 3u + 1u];
    const float pz = mesh.positions[i * 3u + 2u];
    const float nx = mesh.normals[i * 3u + 0u];
    const float ny = mesh.normals[i * 3u + 1u];
    const float nz = mesh.normals[i * 3u + 2u];
    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) return false;
    if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) return false;
    const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (std::fabs(nl - 1.0f) > 1e-3f) return false;
  }
  return true;
}

/// Builds a smooth, watertight anterior thoracic + bilateral breast + integrated areola/nipple
/// `Subcutaneous_Body_Envelope` mesh (plus optional `Adipose_MammaryCooper` and `Nipple_L/R` parts).
bs::anatomy::ProceduralSkeleton build_synthetic_thoracic_skeleton(bool separate_nipple_meshes) {
  using namespace bs::anatomy;
  ProceduralSkeleton skel{};
  skel.landmarks.height_scale = 1.0f;

  // 1. Anterior torso envelope grid spanning X in [-0.20, +0.20], Y in [1.05, 1.50] (standing meters)
  ProceduralBoneMesh env{};
  env.fma_id = "FMA7163";
  env.name = "Subcutaneous_Body_Envelope";
  env.material = BoneMaterialKind::HumanSkin;

  constexpr int kNx = 121;
  constexpr int kNy = 109;
  const float x_min = -0.20f, x_max = 0.20f;
  const float y_min = 1.05f, y_max = 1.50f;
  const float chest_z = 0.085f;
  const float br_x = 0.088f;
  const float br_y = 1.242f;
  const float br_r = 0.075f;
  const float br_h = 0.056f;
  const float nip_r = 0.006f;
  const float nip_h = 0.0045f;

  env.positions.reserve(static_cast<size_t>(kNx * kNy * 3));
  env.normals.reserve(static_cast<size_t>(kNx * kNy * 3));
  env.vertex_ao.reserve(static_cast<size_t>(kNx * kNy));

  for (int iy = 0; iy < kNy; ++iy) {
    const float vy = static_cast<float>(iy) / static_cast<float>(kNy - 1);
    const float y = y_min + vy * (y_max - y_min);
    for (int ix = 0; ix < kNx; ++ix) {
      const float vx = static_cast<float>(ix) / static_cast<float>(kNx - 1);
      const float x = x_min + vx * (x_max - x_min);

      // Gentle thoracic curvature + bilateral smooth breast mounds + integrated nipple papillae
      float z = chest_z - 0.018f * (x / 0.20f) * (x / 0.20f);
      for (int si = 0; si < 2; ++si) {
        const float cx = (si == 0) ? br_x : -br_x;
        const float dx = x - cx;
        const float dy = y - br_y;
        const float r = std::sqrt(dx * dx + dy * dy);
        if (r < br_r) {
          const float u = r / br_r;
          const float c = std::cos(u * 0.5f * kPi);
          z += br_h * c * c;
        }
        if (!separate_nipple_meshes && r < nip_r * 1.4f) {
          const float un = r / (nip_r * 1.4f);
          const float cn = std::cos(un * 0.5f * kPi);
          z += nip_h * cn * cn;
        }
      }
      env.positions.push_back(x);
      env.positions.push_back(y);
      env.positions.push_back(z);
      env.normals.push_back(0.0f);
      env.normals.push_back(0.0f);
      env.normals.push_back(1.0f);
      env.vertex_ao.push_back(235u);
    }
  }
  env.indices.reserve(static_cast<size_t>((kNx - 1) * (kNy - 1) * 6));
  for (int iy = 0; iy + 1 < kNy; ++iy) {
    for (int ix = 0; ix + 1 < kNx; ++ix) {
      const uint32_t a = static_cast<uint32_t>(iy * kNx + ix);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((iy + 1) * kNx + ix);
      const uint32_t d = c + 1u;
      env.indices.push_back(a);
      env.indices.push_back(b);
      env.indices.push_back(d);
      env.indices.push_back(a);
      env.indices.push_back(d);
      env.indices.push_back(c);
    }
  }
  skel.parts.push_back(std::move(env));

  // 2. Internal mammary parenchyma part (`Adipose_MammaryCooper`)
  ProceduralBoneMesh mam{};
  mam.fma_id = "FMA9601";
  mam.name = "Adipose_MammaryCooper";
  mam.material = BoneMaterialKind::MammaryParenchyma;
  for (int si = 0; si < 2; ++si) {
    const float cx = (si == 0) ? br_x : -br_x;
    const float cz = chest_z + 0.024f;
    const float rad = 0.028f;
    constexpr int kU = 10, kV = 16;
    const uint32_t base = static_cast<uint32_t>(mam.positions.size() / 3u);
    for (int iu = 0; iu <= kU; ++iu) {
      const float th = kPi * static_cast<float>(iu) / static_cast<float>(kU);
      const float st = std::sin(th), ct = std::cos(th);
      for (int iv = 0; iv < kV; ++iv) {
        const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
        const float nx = st * std::cos(ph), ny = ct, nz = st * std::sin(ph);
        mam.positions.push_back(cx + rad * nx);
        mam.positions.push_back(br_y + rad * ny);
        mam.positions.push_back(cz + 0.65f * rad * nz);
        mam.normals.push_back(nx);
        mam.normals.push_back(ny);
        mam.normals.push_back(nz);
      }
    }
    for (int iu = 0; iu < kU; ++iu) {
      for (int iv = 0; iv < kV; ++iv) {
        const uint32_t ivn = static_cast<uint32_t>((iv + 1) % kV);
        const uint32_t r0 = base + static_cast<uint32_t>(iu * kV);
        const uint32_t r1 = base + static_cast<uint32_t>((iu + 1) * kV);
        mam.indices.push_back(r0 + static_cast<uint32_t>(iv));
        mam.indices.push_back(r0 + ivn);
        mam.indices.push_back(r1 + ivn);
        mam.indices.push_back(r0 + static_cast<uint32_t>(iv));
        mam.indices.push_back(r1 + ivn);
        mam.indices.push_back(r1 + static_cast<uint32_t>(iv));
      }
    }
  }
  skel.parts.push_back(std::move(mam));

  // 3. Optional dedicated bilateral Nipple_L / Nipple_R domes
  if (separate_nipple_meshes) {
    const float base_z = chest_z - 0.018f * (br_x / 0.20f) * (br_x / 0.20f) + br_h;
    for (int si = 0; si < 2; ++si) {
      ProceduralBoneMesh nip{};
      nip.fma_id = (si == 0) ? "FMA67771L" : "FMA67771R";
      nip.name = (si == 0) ? "Nipple_L" : "Nipple_R";
      nip.material = BoneMaterialKind::HumanSkin;
      const float cx = (si == 0) ? br_x : -br_x;
      constexpr int kR = 8, kS = 16;
      for (int ir = 0; ir <= kR; ++ir) {
        const float u = static_cast<float>(ir) / static_cast<float>(kR);
        const float r = nip_r * (1.0f - 0.85f * u);
        const float z = base_z + nip_h * std::sin(0.5f * kPi * u);
        for (int is = 0; is < kS; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kS);
          nip.positions.push_back(cx + r * std::cos(ph));
          nip.positions.push_back(br_y + r * std::sin(ph));
          nip.positions.push_back(z);
          nip.normals.push_back(0.0f);
          nip.normals.push_back(0.0f);
          nip.normals.push_back(1.0f);
        }
      }
      for (int ir = 0; ir < kR; ++ir) {
        for (int is = 0; is < kS; ++is) {
          const uint32_t isn = static_cast<uint32_t>((is + 1) % kS);
          const uint32_t r0 = static_cast<uint32_t>(ir * kS);
          const uint32_t r1 = static_cast<uint32_t>((ir + 1) * kS);
          nip.indices.push_back(r0 + static_cast<uint32_t>(is));
          nip.indices.push_back(r0 + isn);
          nip.indices.push_back(r1 + isn);
          nip.indices.push_back(r0 + static_cast<uint32_t>(is));
          nip.indices.push_back(r1 + isn);
          nip.indices.push_back(r1 + static_cast<uint32_t>(is));
        }
      }
      skel.parts.push_back(std::move(nip));
    }
  }

  // 4. Facial cheek mesh (`Skin_HeadFace`) to verify cheek blush modulation
  ProceduralBoneMesh face{};
  face.fma_id = "FMA24728";
  face.name = "Skin_HeadFace";
  face.material = BoneMaterialKind::HumanSkin;
  for (int si = 0; si < 2; ++si) {
    const float sx = (si == 0) ? 0.048f : -0.048f;
    face.positions.push_back(sx);
    face.positions.push_back(br_y + 0.40f);
    face.positions.push_back(chest_z + 0.020f);
    face.normals.push_back(0.0f);
    face.normals.push_back(0.0f);
    face.normals.push_back(1.0f);
  }
  skel.parts.push_back(std::move(face));

  return skel;
}

/// Builds a synthetic anatomical vaginal canal mesh (single-walled or double-walled hollow tube)
/// angled superiorly-posteriorly from introitus (y = 0.80 m) to proximal fornix vault (y = 0.885 m).
bs::anatomy::ProceduralBoneMesh build_synthetic_vagina_mesh(bool double_wall, bool include_uterus) {
  using namespace bs::anatomy;
  ProceduralBoneMesh m{};
  m.fma_id = include_uterus ? "FMA17558" : "FMA19949";
  m.name = include_uterus ? "Organ_ReproductiveFemale" : "Organ_Vagina";
  m.material = BoneMaterialKind::ReproductiveMucosa;

  constexpr int kRings = 48;
  constexpr int kSegs = 32;
  const float y_bot = 0.800f;
  const float len_y = 0.085f;

  auto append_tube = [&](float rad_scale, bool inward_normals) {
    const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
    for (int ir = 0; ir < kRings; ++ir) {
      const float u = static_cast<float>(ir) / static_cast<float>(kRings - 1);
      const float cy = y_bot + len_y * u;
      // Realistic posterior sweep along pelvic axis (~22 mm posterior shift from introitus to fornix)
      const float cz = 0.020f - 0.022f * u;
      const float rx = (0.0125f + 0.0025f * u) * rad_scale;
      const float rz = (0.0095f + 0.0035f * u) * rad_scale;
      for (int is = 0; is < kSegs; ++is) {
        const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSegs);
        const float cp = std::cos(ph), sp = std::sin(ph);
        m.positions.push_back(rx * cp);
        m.positions.push_back(cy);
        m.positions.push_back(cz + rz * sp);
        const float sgn = inward_normals ? -1.0f : 1.0f;
        const float nl = std::sqrt(cp * cp + sp * sp);
        m.normals.push_back(sgn * cp / std::max(1e-6f, nl));
        m.normals.push_back(0.0f);
        m.normals.push_back(sgn * sp / std::max(1e-6f, nl));
      }
    }
    for (int ir = 0; ir + 1 < kRings; ++ir) {
      const uint32_t r0 = base + static_cast<uint32_t>(ir * kSegs);
      const uint32_t r1 = base + static_cast<uint32_t>((ir + 1) * kSegs);
      for (int is = 0; is < kSegs; ++is) {
        const uint32_t isn = static_cast<uint32_t>((is + 1) % kSegs);
        if (inward_normals) {
          m.indices.push_back(r0 + static_cast<uint32_t>(is));
          m.indices.push_back(r1 + isn);
          m.indices.push_back(r0 + isn);
          m.indices.push_back(r0 + static_cast<uint32_t>(is));
          m.indices.push_back(r1 + static_cast<uint32_t>(is));
          m.indices.push_back(r1 + isn);
        } else {
          m.indices.push_back(r0 + static_cast<uint32_t>(is));
          m.indices.push_back(r0 + isn);
          m.indices.push_back(r1 + isn);
          m.indices.push_back(r0 + static_cast<uint32_t>(is));
          m.indices.push_back(r1 + isn);
          m.indices.push_back(r1 + static_cast<uint32_t>(is));
        }
      }
    }
  };

  append_tube(1.0f, true);  // Inner mucosal lumen
  if (double_wall) {
    append_tube(1.30f, false);  // Outer fibromuscular wall (~3.3..4.0 mm wall thickness)
  }

  if (include_uterus) {
    // Append superior uterine corpus extending +78 mm above fornix vault
    const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
    constexpr int kUtR = 16;
    for (int ir = 0; ir < kUtR; ++ir) {
      const float u = static_cast<float>(ir) / static_cast<float>(kUtR - 1);
      const float cy = y_bot + len_y + 0.002f + 0.076f * u;
      const float cz = -0.002f + 0.024f * u;
      const float rad = 0.015f + 0.010f * std::sin(kPi * u);
      for (int is = 0; is < kSegs; ++is) {
        const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSegs);
        const float cp = std::cos(ph), sp = std::sin(ph);
        m.positions.push_back(rad * cp);
        m.positions.push_back(cy);
        m.positions.push_back(cz + 0.72f * rad * sp);
        m.normals.push_back(cp);
        m.normals.push_back(0.0f);
        m.normals.push_back(sp);
      }
    }
    for (int ir = 0; ir + 1 < kUtR; ++ir) {
      const uint32_t r0 = base + static_cast<uint32_t>(ir * kSegs);
      const uint32_t r1 = base + static_cast<uint32_t>((ir + 1) * kSegs);
      for (int is = 0; is < kSegs; ++is) {
        const uint32_t isn = static_cast<uint32_t>((is + 1) % kSegs);
        m.indices.push_back(r0 + static_cast<uint32_t>(is));
        m.indices.push_back(r0 + isn);
        m.indices.push_back(r1 + isn);
        m.indices.push_back(r0 + static_cast<uint32_t>(is));
        m.indices.push_back(r1 + isn);
        m.indices.push_back(r1 + static_cast<uint32_t>(is));
      }
    }
  }
  return m;
}

// ================================================================================================
// Test 1: Cold vs Tactile vs Arousal Nipple/Areola Reflex & Mammary/Vasomotor Differentiation
// ================================================================================================
void test_cold_vs_arousal_nipple_reflex() {
  using namespace bs::physiology;

  // 1A. Warm resting neutral baseline (22 C, 0 arousal, 0 tactile)
  AutonomicArousalInput rest_in{};
  rest_in.ambient_temp_c = 22.0f;
  rest_in.arousal_01 = 0.0f;
  rest_in.arousal_duration_s = 0.0f;
  rest_in.tactile_nipple_stimulus_01 = 0.0f;
  rest_in.age_years = 23.0f;
  const auto rest = evaluate_autonomic_arousal_physiology(rest_in);

  BS_REQUIRE(rest.mammary.nipple_erection_01 == 0.0f, "Resting neutral nipple erection must be 0");
  BS_REQUIRE(rest.mammary.nipple_projection_delta_mm == 0.0f, "Resting nipple projection delta must be 0");
  BS_REQUIRE(std::fabs(rest.mammary.areola_diameter_scale - 1.0f) < 1e-6f, "Resting areola scale must be 1.0");
  BS_REQUIRE(rest.mammary.breast_volume_gain_01 == 0.0f, "Resting breast volume gain must be 0");
  BS_REQUIRE(rest.vasomotor.chest_decolletage_flush_01 == 0.0f, "Resting thoracic flush must be 0");
  BS_REQUIRE(rest.vasomotor.hr_delta_bpm == 0.0f, "Resting HR delta must be 0");

  // 1B. Ambient Cold 12 C (0 arousal) -> nipple projection & areolar contraction ONLY (NO flush / NO breast engorgement!)
  AutonomicArousalInput cold_in = rest_in;
  cold_in.ambient_temp_c = 12.0f;
  const auto cold = evaluate_autonomic_arousal_physiology(cold_in);

  std::printf(
      "[autonomic_test] Cold 12C: pilo=%.2f nipErect=%.2f nipProj=+%.2fmm areolaSc=%.3f "
      "chestFlush=%.3f breastVol=+%.1f%% hrDelta=+%.1fbpm\n",
      cold.vasomotor.cold_piloerection_01, cold.mammary.nipple_erection_01,
      cold.mammary.nipple_projection_delta_mm, cold.mammary.areola_diameter_scale,
      cold.vasomotor.chest_decolletage_flush_01, cold.mammary.breast_volume_gain_01 * 100.0f,
      cold.vasomotor.hr_delta_bpm);

  BS_REQUIRE(cold.vasomotor.cold_piloerection_01 > 0.55f, "Cold 12 C must trigger piloerection reflex");
  BS_REQUIRE(cold.mammary.nipple_erection_01 > 0.55f, "Cold 12 C must trigger nipple smooth-muscle erection");
  BS_REQUIRE(cold.mammary.nipple_projection_delta_mm > 2.8f && cold.mammary.nipple_projection_delta_mm <= 5.5f,
             "Cold 12 C must project nipple > 2.8 mm");
  BS_REQUIRE(cold.mammary.areola_diameter_scale >= 0.85f && cold.mammary.areola_diameter_scale < 0.93f,
             "Cold 12 C must contract areola radially");
  BS_REQUIRE(cold.mammary.areola_corrugation_01 > 0.50f, "Cold 12 C must induce areolar corrugation");
  BS_REQUIRE(cold.mammary.nipple_stiffness_scale > 1.9f && cold.mammary.nipple_stiffness_scale <= 2.8f,
             "Cold 12 C must stiffen nipple smooth muscle");
  BS_REQUIRE(cold.vasomotor.chest_decolletage_flush_01 == 0.0f &&
                 cold.vasomotor.neck_flush_01 == 0.0f &&
                 cold.vasomotor.cheek_facial_flush_01 == 0.0f &&
                 cold.vasomotor.areola_hyperemia_01 == 0.0f,
             "Cold 12 C must NOT trigger thoracic/facial/areolar sexual vasomotor flush");
  BS_REQUIRE(cold.mammary.breast_volume_gain_01 == 0.0f &&
                 std::fabs(cold.mammary.breast_turgor_scale - 1.0f) < 1e-6f &&
                 cold.mammary.superficial_vein_visibility_01 == 0.0f,
             "Cold 12 C must NOT trigger mammary venous engorgement");

  // 1C. Tactile nipple stimulus (22 C, 0 sexual arousal) -> smooth-muscle erection without breast engorgement
  AutonomicArousalInput tact_in = rest_in;
  tact_in.tactile_nipple_stimulus_01 = 0.85f;
  const auto tact = evaluate_autonomic_arousal_physiology(tact_in);
  BS_REQUIRE(tact.mammary.nipple_projection_delta_mm > 3.5f, "Tactile stimulus must trigger nipple projection");
  BS_REQUIRE(tact.mammary.areola_diameter_scale < 0.91f, "Tactile stimulus must tighten areola");
  BS_REQUIRE(tact.mammary.breast_volume_gain_01 == 0.0f, "Pure tactile stimulus without arousal does not engorge breast");
  BS_REQUIRE(tact.vasomotor.chest_decolletage_flush_01 == 0.0f, "Pure tactile stimulus does not induce thoracic sex flush");

  // 1D. Sustained Arousal (0.9, 1800 s, 22 C, 23y Female) -> full autonomic + mammary + flush suite
  AutonomicArousalInput arous_in = rest_in;
  arous_in.arousal_01 = 0.90f;
  arous_in.arousal_duration_s = 1800.0f;
  arous_in.hydration_01 = 0.78f;
  const auto arous = evaluate_autonomic_arousal_physiology(arous_in);

  std::printf(
      "[autonomic_test] Arousal(0.9,1800s): hr=+%.1fbpm sbp=+%.1f dbp=+%.1f rr=+%.1f "
      "skinT=+%.2fC chestFlush=%.2f nipProj=+%.2fmm areolaSc=%.3f breastVol=+%.1f%% turgor=%.2fx\n",
      arous.vasomotor.hr_delta_bpm, arous.vasomotor.systolic_delta_mmhg,
      arous.vasomotor.diastolic_delta_mmhg, arous.vasomotor.respiratory_rate_delta_bpm,
      arous.vasomotor.skin_temp_delta_c, arous.vasomotor.chest_decolletage_flush_01,
      arous.mammary.nipple_projection_delta_mm, arous.mammary.areola_diameter_scale,
      arous.mammary.breast_volume_gain_01 * 100.0f, arous.mammary.breast_turgor_scale);

  BS_REQUIRE(arous.mammary.nipple_erection_01 > 0.75f, "Sustained arousal must drive strong nipple erection");
  BS_REQUIRE(arous.mammary.nipple_projection_delta_mm >= 3.5f && arous.mammary.nipple_projection_delta_mm <= 5.5f,
             "Sustained arousal nipple projection must be in 3.5..5.5 mm");
  BS_REQUIRE(arous.mammary.areola_diameter_scale >= 0.85f && arous.mammary.areola_diameter_scale <= 0.92f,
             "Sustained arousal must tighten areola diameter");
  BS_REQUIRE(arous.vasomotor.chest_decolletage_flush_01 > 0.45f,
             "Sustained arousal must trigger pronounced anterior thoracic flush (>0.45)");
  BS_REQUIRE(arous.vasomotor.neck_flush_01 > 0.35f && arous.vasomotor.cheek_facial_flush_01 > 0.30f &&
                 arous.vasomotor.areola_hyperemia_01 > 0.50f,
             "Sustained arousal must drive regional neck, facial, and areolar hyperemia");
  BS_REQUIRE(arous.mammary.breast_volume_gain_01 >= 0.10f && arous.mammary.breast_volume_gain_01 <= 0.18f,
             "Sustained arousal breast venous engorgement must be +10..18%");
  BS_REQUIRE(arous.mammary.breast_turgor_scale >= 1.25f && arous.mammary.breast_turgor_scale <= 1.45f,
             "Sustained arousal must raise breast turgor");
  BS_REQUIRE(arous.mammary.superficial_vein_visibility_01 > 0.50f,
             "Sustained arousal must elevate superficial mammary vein visibility");
  BS_REQUIRE(arous.vasomotor.hr_delta_bpm >= 30.0f && arous.vasomotor.hr_delta_bpm <= 55.0f,
             "Sustained arousal HR elevation must be +30..55 bpm");
  BS_REQUIRE(arous.vasomotor.systolic_delta_mmhg >= 22.0f && arous.vasomotor.systolic_delta_mmhg <= 40.0f,
             "Sustained arousal SBP elevation must be +22..40 mmHg");
  BS_REQUIRE(arous.vasomotor.diastolic_delta_mmhg >= 12.0f && arous.vasomotor.diastolic_delta_mmhg <= 22.0f,
             "Sustained arousal DBP elevation must be +12..22 mmHg");
  BS_REQUIRE(arous.vasomotor.respiratory_rate_delta_bpm >= 7.0f && arous.vasomotor.respiratory_rate_delta_bpm <= 14.0f,
             "Sustained arousal RR elevation must be +7..14 /min");
  BS_REQUIRE(arous.vasomotor.skin_temp_delta_c >= 0.45f && arous.vasomotor.skin_temp_delta_c <= 0.90f,
             "Sustained arousal skin warming must be +0.45..0.90 C");
  BS_REQUIRE(arous.vasomotor.eccrine_sweat_boost_01 > 0.35f, "Sustained arousal must boost eccrine sweating");
}

// ================================================================================================
// Test 2: Sustained Duration Kinetics, Detumescence Decay, Integrator Parity & Age/Estrogen
// ================================================================================================
void test_kinetics_detumescence_and_age_estrogen() {
  using namespace bs::physiology;

  AutonomicArousalInput base{};
  base.arousal_01 = 0.90f;
  base.ambient_temp_c = 22.0f;
  base.age_years = 22.0f;
  base.hydration_01 = 0.78f;

  auto eval_at = [&](float dur_s, float dec_s = 0.0f) {
    AutonomicArousalInput in = base;
    in.arousal_duration_s = dur_s;
    in.post_stimulus_decay_s = dec_s;
    return evaluate_autonomic_arousal_physiology(in);
  };

  const auto s0 = eval_at(0.0f);
  const auto s60 = eval_at(60.0f);
  const auto s900 = eval_at(900.0f);
  const auto s3600 = eval_at(3600.0f);
  const auto s7200 = eval_at(7200.0f);

  std::printf(
      "[autonomic_test] Kinetics(0/60/900/3600s): HR=%.1f/%.1f/%.1f/%.1f | "
      "Flush=%.2f/%.2f/%.2f/%.2f | BreastVol=%.1f%%/%.1f%%/%.1f%%/%.1f%%\n",
      s0.vasomotor.hr_delta_bpm, s60.vasomotor.hr_delta_bpm,
      s900.vasomotor.hr_delta_bpm, s3600.vasomotor.hr_delta_bpm,
      s0.vasomotor.chest_decolletage_flush_01, s60.vasomotor.chest_decolletage_flush_01,
      s900.vasomotor.chest_decolletage_flush_01, s3600.vasomotor.chest_decolletage_flush_01,
      s0.mammary.breast_volume_gain_01 * 100.0f, s60.mammary.breast_volume_gain_01 * 100.0f,
      s900.mammary.breast_volume_gain_01 * 100.0f, s3600.mammary.breast_volume_gain_01 * 100.0f);

  // Monotonic progression across t = 0 -> 60 -> 900 -> 3600 s with bounded asymptotic plateau
  BS_REQUIRE(s0.vasomotor.hr_delta_bpm < s60.vasomotor.hr_delta_bpm &&
                 s60.vasomotor.hr_delta_bpm < s900.vasomotor.hr_delta_bpm &&
                 s900.vasomotor.hr_delta_bpm < s3600.vasomotor.hr_delta_bpm,
             "HR delta must rise monotonically across 0 -> 60 -> 900 -> 3600 s");
  BS_REQUIRE(s0.vasomotor.chest_decolletage_flush_01 < s60.vasomotor.chest_decolletage_flush_01 &&
                 s60.vasomotor.chest_decolletage_flush_01 < s900.vasomotor.chest_decolletage_flush_01 &&
                 s900.vasomotor.chest_decolletage_flush_01 < s3600.vasomotor.chest_decolletage_flush_01,
             "Thoracic flush must rise monotonically across 0 -> 60 -> 900 -> 3600 s");
  BS_REQUIRE(s0.mammary.breast_volume_gain_01 < s60.mammary.breast_volume_gain_01 &&
                 s60.mammary.breast_volume_gain_01 < s900.mammary.breast_volume_gain_01 &&
                 s900.mammary.breast_volume_gain_01 < s3600.mammary.breast_volume_gain_01,
             "Breast venous engorgement must rise monotonically across 0 -> 60 -> 900 -> 3600 s");
  BS_REQUIRE(s7200.mammary.breast_volume_gain_01 <= 0.18f &&
                 s7200.vasomotor.hr_delta_bpm <= 55.0f &&
                 s7200.vasomotor.systolic_delta_mmhg <= 40.0f &&
                 s7200.vasomotor.skin_temp_delta_c <= 0.90f,
             "2-hour sustained plateau must remain strictly bounded with zero runaway instability");
  BS_REQUIRE(std::fabs(s7200.mammary.breast_volume_gain_01 - s3600.mammary.breast_volume_gain_01) < 0.005f,
             "Breast engorgement should plateau smoothly between 1h and 2h");

  // Post-stimulus detumescence / resolution decay
  const auto d180 = eval_at(1800.0f, 180.0f);
  const auto d600 = eval_at(1800.0f, 600.0f);
  const auto d2400 = eval_at(1800.0f, 2400.0f);
  BS_REQUIRE(s3600.vasomotor.hr_delta_bpm > d180.vasomotor.hr_delta_bpm &&
                 d180.vasomotor.hr_delta_bpm > d600.vasomotor.hr_delta_bpm &&
                 d600.vasomotor.hr_delta_bpm > d2400.vasomotor.hr_delta_bpm &&
                 d2400.vasomotor.hr_delta_bpm < 1.0f,
             "HR must decay smoothly back toward baseline during post-stimulus resolution");
  BS_REQUIRE(d180.mammary.breast_volume_gain_01 > d600.mammary.breast_volume_gain_01 &&
                 d600.mammary.breast_volume_gain_01 > d2400.mammary.breast_volume_gain_01 &&
                 d2400.mammary.breast_volume_gain_01 < 0.015f,
             "Breast venous engorgement must resolve smoothly during post-stimulus detumescence");

  // Stateful continuous-time ODE integrator exact parity with analytical trajectory
  AutonomicArousalPhysiology engine{};
  for (int i = 0; i < 90; ++i) {
    (void)engine.step(base, 10.0f);  // 900 s in 10 s substeps
  }
  const auto st900 = engine.state();
  BS_REQUIRE(std::fabs(st900.vasomotor.hr_delta_bpm - s900.vasomotor.hr_delta_bpm) < 0.05f,
             "Continuous ODE integrator HR must match exact analytical trajectory at 900 s");
  BS_REQUIRE(std::fabs(st900.vasomotor.chest_decolletage_flush_01 - s900.vasomotor.chest_decolletage_flush_01) < 1e-3f,
             "Continuous ODE integrator flush must match exact analytical trajectory at 900 s");
  BS_REQUIRE(std::fabs(st900.mammary.breast_volume_gain_01 - s900.mammary.breast_volume_gain_01) < 1e-3f,
             "Continuous ODE integrator breast volume gain must match exact analytical trajectory at 900 s");

  // Step resolution decay in stateful engine when arousal drops to 0
  AutonomicArousalInput off_in = base;
  off_in.arousal_01 = 0.0f;
  for (int i = 0; i < 60; ++i) {
    (void)engine.step(off_in, 10.0f);  // 600 s resolution
  }
  BS_REQUIRE(engine.state().vasomotor.hr_delta_bpm < st900.vasomotor.hr_delta_bpm * 0.25f &&
                 engine.state().mammary.breast_volume_gain_01 < st900.mammary.breast_volume_gain_01 * 0.50f,
             "Stateful engine must resolve smoothly when arousal drops to 0");

  // Strict adult age clamping [18..95]
  AutonomicArousalInput sub_age = base;
  sub_age.age_years = 7.0f;
  BS_REQUIRE(std::fabs(evaluate_autonomic_arousal_physiology(sub_age).evaluated_age_years - 18.0f) < 1e-6f,
             "Sub-adult input age must clamp strictly to 18.0 years");
  AutonomicArousalInput over_age = base;
  over_age.age_years = 130.0f;
  BS_REQUIRE(std::fabs(evaluate_autonomic_arousal_physiology(over_age).evaluated_age_years - 95.0f) < 1e-6f,
             "Excessive age must clamp strictly to 95.0 years");

  // Age 22y -> 78y menopausal estrogen modulation + exogenous HRT restoration check
  AutonomicArousalInput in22 = base;
  in22.age_years = 22.0f;
  in22.arousal_duration_s = 1800.0f;
  in22.estrogen_level_01 = -1.0f;
  const auto a22 = evaluate_autonomic_arousal_physiology(in22);

  AutonomicArousalInput in78 = in22;
  in78.age_years = 78.0f;
  const auto a78 = evaluate_autonomic_arousal_physiology(in78);

  AutonomicArousalInput in78_hrt = in78;
  in78_hrt.estrogen_level_01 = 0.85f;
  const auto a78_hrt = evaluate_autonomic_arousal_physiology(in78_hrt);

  std::printf(
      "[autonomic_test] Age 22y vs 78y vs 78y+E2: estro=%.2f/%.2f/%.2f | "
      "breastVol=%.1f%%/%.1f%%/%.1f%% | flush=%.2f/%.2f/%.2f\n",
      a22.resolved_estrogen_01, a78.resolved_estrogen_01, a78_hrt.resolved_estrogen_01,
      a22.mammary.breast_volume_gain_01 * 100.0f, a78.mammary.breast_volume_gain_01 * 100.0f,
      a78_hrt.mammary.breast_volume_gain_01 * 100.0f,
      a22.vasomotor.chest_decolletage_flush_01, a78.vasomotor.chest_decolletage_flush_01,
      a78_hrt.vasomotor.chest_decolletage_flush_01);

  BS_REQUIRE(a22.resolved_estrogen_01 > 0.75f && a78.resolved_estrogen_01 < 0.22f,
             "Auto-derived estrogen must drop sharply across menopause (22y -> 78y)");
  BS_REQUIRE(a22.menopausal_index_01 < 0.01f && a78.menopausal_index_01 > 0.99f,
             "Menopausal index must transition cleanly from 22y to 78y");
  BS_REQUIRE(a78.mammary.breast_volume_gain_01 < a22.mammary.breast_volume_gain_01 * 0.65f,
             "78y postmenopausal breast venous engorgement must attenuate vs 22y");
  BS_REQUIRE(a78_hrt.mammary.breast_volume_gain_01 > a78.mammary.breast_volume_gain_01 * 1.45f,
             "Exogenous estrogen override must restore mammary vascular responsiveness at 78y");

  // Systemic hemodynamics superposition conserves cardiac output
  bs::BodyGenome genome22{};
  genome22.age_years = 22.0;
  genome22.sex = bs::BiologicalSex::Female;
  SystemicVascularState vasc{};
  const float base_hr = vasc.heart_rate_bpm;
  const float base_sbp = vasc.systolic_bp_mmhg;
  apply_to_systemic_hemodynamics(a22, vasc);
  const float bed_sum = vasc.beds.cerebral_ml_min + vasc.beds.coronary_ml_min +
                        vasc.beds.splanchnic_hepatic_ml_min + vasc.beds.renal_ml_min +
                        vasc.beds.upper_limb_ml_min + vasc.beds.lower_limb_ml_min +
                        vasc.beds.pelvic_visceral_ml_min + vasc.beds.cutaneous_wall_ml_min;
  BS_REQUIRE(vasc.heart_rate_bpm > base_hr + 25.0f && vasc.systolic_bp_mmhg > base_sbp + 20.0f,
             "Systemic hemodynamics coupling must elevate HR and SBP");
  BS_REQUIRE(std::fabs(bed_sum - vasc.beds.total_flow_ml_min) < 1.0f,
             "Regional vascular bed flows must strictly conserve total cardiac output");
}

// ================================================================================================
// Test 3: 3D Mammary, Nipple, Areola & Thoracic Flush Mesh Morph Verification
// ================================================================================================
void test_mammary_and_flush_3d_mesh_morph() {
  using namespace bs::physiology;

  AutonomicArousalInput arous_in{};
  arous_in.arousal_01 = 0.90f;
  arous_in.arousal_duration_s = 1800.0f;
  arous_in.ambient_temp_c = 22.0f;
  arous_in.age_years = 23.0f;
  arous_in.hydration_01 = 0.78f;
  const auto snap_arous = evaluate_autonomic_arousal_physiology(arous_in);

  // 3A. Unified Subcutaneous_Body_Envelope (integrated nipple/areola) + Adipose_MammaryCooper + Skin_HeadFace
  auto skel = build_synthetic_thoracic_skeleton(/*separate_nipple_meshes=*/false);
  SkinFlushVertexField flush_field{};
  const auto rep = apply_mammary_and_flush_response_to_skeleton(skel, snap_arous, {}, &flush_field);

  std::printf(
      "[autonomic_test] 3D Morph(Unified): parts=%zu disp=%zu nipProj=+%.2fmm areolaSc=%.3f "
      "breastVolGain=+%.1f%% maxEry=%.2f meanThorFlush=%.2f nonFin=%zu\n",
      rep.parts_modified, rep.vertices_displaced, rep.measured_nipple_projection_mm,
      rep.measured_areola_radius_scale, rep.measured_breast_volume_gain_01 * 100.0f,
      rep.max_vertex_erythema_01, rep.mean_thoracic_flush_01, rep.non_finite_count);

  BS_REQUIRE(rep.applied && rep.parts_modified == 3u && rep.vertices_displaced > 500u,
             "Unified morph must modify Subcutaneous_Body_Envelope, Adipose_MammaryCooper, and Skin_HeadFace");
  BS_REQUIRE(rep.non_finite_count == 0u, "Zero NaN or non-finite values allowed after mammary morph");
  BS_REQUIRE(rep.measured_nipple_projection_mm >= 2.5f && rep.measured_nipple_projection_mm <= 5.5f,
             "3D nipple vertices must project outward by +2.5..5.5 mm");
  BS_REQUIRE(rep.measured_areola_radius_scale >= 0.85f && rep.measured_areola_radius_scale <= 0.94f,
             "3D areola vertices must contract radially within 0.85..0.94");
  BS_REQUIRE(rep.measured_breast_volume_gain_01 >= 0.08f && rep.measured_breast_volume_gain_01 <= 0.20f,
             "3D breast dome must show positive venous volume increase");
  BS_REQUIRE(rep.max_vertex_erythema_01 > 0.50f && rep.mean_thoracic_flush_01 > 0.25f,
             "3D thoracic/areolar vascular flush mask must be strongly populated");
  BS_REQUIRE(flush_field.parts.size() == 3u && !flush_field.parts[0].vertex_blush_rgb.empty(),
             "Flush vertex field must be exported 1:1 with modified parts");

  // Verify ALL vertex normals are finite unit vectors and ZERO anterior triangles inverted (nz > 0)
  for (const auto& pt : skel.parts) {
    BS_REQUIRE(check_all_finite_unit_normals(pt), "All morphed parts must keep finite unit normals");
  }
  const auto& env = skel.parts[0];
  size_t inverted_tris = 0u;
  for (size_t t = 0u; t + 2u < env.indices.size(); t += 3u) {
    const uint32_t i0 = env.indices[t + 0u];
    const uint32_t i1 = env.indices[t + 1u];
    const uint32_t i2 = env.indices[t + 2u];
    const float ax = env.positions[i1 * 3u + 0u] - env.positions[i0 * 3u + 0u];
    const float ay = env.positions[i1 * 3u + 1u] - env.positions[i0 * 3u + 1u];
    const float bx = env.positions[i2 * 3u + 0u] - env.positions[i0 * 3u + 0u];
    const float by = env.positions[i2 * 3u + 1u] - env.positions[i0 * 3u + 1u];
    const float fn_z = ax * by - ay * bx;
    if (fn_z <= 0.0f) ++inverted_tris;
  }
  BS_REQUIRE(inverted_tris == 0u, "Diffeomorphic mammary/areola morph must produce ZERO inverted triangles");

  // 3B. Split-mesh configuration with dedicated Nipple_L & Nipple_R parts
  auto skel_split = build_synthetic_thoracic_skeleton(/*separate_nipple_meshes=*/true);
  const auto rep_split = apply_mammary_and_flush_response_to_skeleton(skel_split, snap_arous);
  BS_REQUIRE(rep_split.applied && rep_split.parts_modified == 5u && rep_split.non_finite_count == 0u,
             "Split-mesh morph must cleanly process dedicated Nipple_L and Nipple_R parts");
  BS_REQUIRE(rep_split.measured_nipple_projection_mm >= 2.5f && rep_split.measured_nipple_projection_mm <= 5.5f,
             "Dedicated Nipple_L/R meshes must project outward +2.5..5.5 mm");
  BS_REQUIRE(rep_split.measured_areola_radius_scale >= 0.85f && rep_split.measured_areola_radius_scale <= 0.94f,
             "Split-mesh areola must still contract radially");
  for (const auto& pt : skel_split.parts) {
    BS_REQUIRE(check_all_finite_unit_normals(pt), "Split-mesh parts must preserve finite unit normals");
  }

  // 3C. Cold 12 C 3D morph -> projects nipple & contracts areola with ZERO breast swelling & ZERO flush
  AutonomicArousalInput cold_in{};
  cold_in.ambient_temp_c = 12.0f;
  cold_in.arousal_01 = 0.0f;
  const auto snap_cold = evaluate_autonomic_arousal_physiology(cold_in);
  auto skel_cold = build_synthetic_thoracic_skeleton(/*separate_nipple_meshes=*/false);
  const auto rep_cold = apply_mammary_and_flush_response_to_skeleton(skel_cold, snap_cold);
  BS_REQUIRE(rep_cold.measured_nipple_projection_mm >= 2.5f && rep_cold.measured_areola_radius_scale < 0.93f,
             "Cold 3D morph must project nipple and contract areola");
  BS_REQUIRE(std::fabs(rep_cold.measured_breast_volume_gain_01) < 0.005f &&
                 rep_cold.max_vertex_erythema_01 == 0.0f,
             "Cold 3D morph must produce zero breast volume engorgement and zero vascular flush");
}

// ================================================================================================
// Test 4 & 5: FULL-Edition Pelvic/Vaginal Response vs CENSORED Edition Guard Verification
// ================================================================================================
void test_pelvic_vaginal_and_edition_guard() {
  using namespace bs::physiology;

  AutonomicArousalInput high_in{};
  high_in.arousal_01 = 0.90f;
  high_in.arousal_duration_s = 1800.0f;
  high_in.ambient_temp_c = 22.0f;
  high_in.age_years = 22.0f;
  high_in.hydration_01 = 0.80f;
  high_in.sex = bs::BiologicalSex::Female;

  const auto high = evaluate_autonomic_arousal_physiology(high_in);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  BS_REQUIRE(is_pelvic_arousal_physiology_enabled(), "FULL edition must enable pelvic arousal physiology");
  BS_REQUIRE(high.pelvic_physiology_enabled && high.vaginal.active && high.perineal.active,
             "FULL edition adult female must activate vaginal & perineal hemodynamic states");

  // Resting baseline in FULL edition
  AutonomicArousalInput rest_in = high_in;
  rest_in.arousal_01 = 0.0f;
  rest_in.arousal_duration_s = 0.0f;
  const auto rest = evaluate_autonomic_arousal_physiology(rest_in);
  BS_REQUIRE(rest.vaginal.active && std::fabs(rest.vaginal.wall_perfusion_multiplier - 1.0f) < 1e-6f &&
                 rest.vaginal.canal_length_gain_01 == 0.0f && rest.vaginal.distal_wall_swelling_mm == 0.0f,
             "Resting FULL-edition vaginal state must sit at 1.0x baseline perfusion and 0 deltas");

  std::printf(
      "[autonomic_test][FULL] Vaginal: len=+%.1f%% fornixW=+%.1f%% cervixElev=+%.1fmm "
      "distSwell=+%.2fmm distConstr=%.1f%% perf=%.2fx temp=+%.2fC transud=%.2f | "
      "Perineal: majPart=+%.1fmm minThick=+%.1f%% clitTum=%.2f hoodRet=%.2f turgor=%.2fx\n",
      high.vaginal.canal_length_gain_01 * 100.0f,
      high.vaginal.proximal_fornix_width_gain_01 * 100.0f,
      high.vaginal.uterine_cervix_elevation_mm,
      high.vaginal.distal_wall_swelling_mm,
      high.vaginal.distal_lumen_constriction_01 * 100.0f,
      high.vaginal.wall_perfusion_multiplier,
      high.vaginal.mucosal_temp_delta_c,
      high.vaginal.capillary_transudate_drive_01,
      high.perineal.labia_majora_parting_mm,
      high.perineal.labia_minora_thickness_gain_01 * 100.0f,
      high.perineal.clitoral_glans_tumescence_01,
      high.perineal.clitoral_hood_retraction_01,
      high.perineal.perineal_turgor_multiplier);

  // Proximal tenting & distal orgasmic platform ranges
  BS_REQUIRE(high.vaginal.canal_length_gain_01 >= 0.15f && high.vaginal.canal_length_gain_01 <= 0.28f,
             "Proximal vaginal tenting length gain must be +15..28%");
  BS_REQUIRE(high.vaginal.proximal_fornix_width_gain_01 >= 0.20f &&
                 high.vaginal.proximal_fornix_width_gain_01 <= 0.35f,
             "Proximal fornix width gain must be +20..35%");
  BS_REQUIRE(high.vaginal.uterine_cervix_elevation_mm >= 12.0f &&
                 high.vaginal.uterine_cervix_elevation_mm <= 24.0f,
             "Uterine/cervical elevation must be +12..24 mm");
  BS_REQUIRE(high.vaginal.distal_wall_swelling_mm >= 3.0f && high.vaginal.distal_wall_swelling_mm <= 5.5f,
             "Distal orgasmic platform wall swelling must be +3.0..5.5 mm");
  BS_REQUIRE(high.vaginal.distal_lumen_constriction_01 >= 0.18f &&
                 high.vaginal.distal_lumen_constriction_01 <= 0.32f,
             "Distal 1/3 lumen constriction must be 18..32%");
  BS_REQUIRE(high.vaginal.rugae_engorgement_01 > 0.55f, "Mucosal rugae engorgement must be elevated");
  BS_REQUIRE(high.vaginal.wall_perfusion_multiplier > 3.0f && high.vaginal.wall_perfusion_multiplier <= 4.2f,
             "Vaginal wall perfusion surge must exceed 3.0x (up to 4.2x)");
  BS_REQUIRE(high.vaginal.mucosal_temp_delta_c >= 0.40f && high.vaginal.mucosal_temp_delta_c <= 0.70f,
             "Vaginal mucosal warming must be +0.40..0.70 C");
  BS_REQUIRE(high.vaginal.capillary_transudate_drive_01 > 0.55f,
             "Capillary transudate filtration drive must be strong in young premenopausal plateau");
  BS_REQUIRE(high.vaginal.pelvic_floor_rhythmic_tone_01 > 0.50f,
             "Pelvic floor rhythmic myotonic tone must rise in plateau");

  // Mucosal color shift: pale rose -> deep venous burgundy-crimson (darker luminance, higher R/G dominance)
  const float rest_lum = 0.30f * rest.vaginal.mucosal_color_rgb[0] +
                         0.59f * rest.vaginal.mucosal_color_rgb[1] +
                         0.11f * rest.vaginal.mucosal_color_rgb[2];
  const float high_lum = 0.30f * high.vaginal.mucosal_color_rgb[0] +
                         0.59f * high.vaginal.mucosal_color_rgb[1] +
                         0.11f * high.vaginal.mucosal_color_rgb[2];
  const float rest_rg = rest.vaginal.mucosal_color_rgb[0] / std::max(0.01f, rest.vaginal.mucosal_color_rgb[1]);
  const float high_rg = high.vaginal.mucosal_color_rgb[0] / std::max(0.01f, high.vaginal.mucosal_color_rgb[1]);
  BS_REQUIRE(high_lum < rest_lum - 0.25f && high_rg > rest_rg + 0.80f,
             "Vaginal mucosa must deepen from pale pink to venous burgundy-crimson");

  // External perineal arousal state
  BS_REQUIRE(high.perineal.labia_majora_parting_mm >= 4.5f && high.perineal.labia_majora_parting_mm <= 8.0f,
             "Labia majora parting must be +4.5..8.0 mm");
  BS_REQUIRE(high.perineal.labia_majora_flattening_01 > 0.55f, "Labia majora flattening must increase");
  BS_REQUIRE(high.perineal.labia_minora_thickness_gain_01 >= 0.40f &&
                 high.perineal.labia_minora_thickness_gain_01 <= 0.65f,
             "Labia minora vascular thickness gain must be +40..65%");
  BS_REQUIRE(high.perineal.clitoral_glans_tumescence_01 > 0.65f &&
                 high.perineal.clitoral_hood_retraction_01 > 0.60f &&
                 high.perineal.perineal_turgor_multiplier > 1.80f,
             "Clitoral tumescence, hood retraction, and perineal turgor must rise strongly");

  // Postmenopausal 78y attenuation vs 22y in FULL pelvic hemodynamics
  AutonomicArousalInput high78 = high_in;
  high78.age_years = 78.0f;
  const auto a78 = evaluate_autonomic_arousal_physiology(high78);
  BS_REQUIRE(a78.vaginal.capillary_transudate_drive_01 < high.vaginal.capillary_transudate_drive_01 * 0.45f &&
                 a78.vaginal.wall_perfusion_multiplier < high.vaginal.wall_perfusion_multiplier,
             "Postmenopausal 78y estrogen decline must attenuate vaginal transudate & perfusion surge");

  // Male sex in FULL edition keeps female vaginal/perineal fields inactive & zeroed
  AutonomicArousalInput male_in = high_in;
  male_in.sex = bs::BiologicalSex::Male;
  const auto male_snap = evaluate_autonomic_arousal_physiology(male_in);
  BS_REQUIRE(!male_snap.vaginal.active && !male_snap.perineal.active &&
                 male_snap.vaginal.canal_length_gain_01 == 0.0f &&
                 male_snap.perineal.labia_majora_parting_mm == 0.0f,
             "Male physiology must keep female vaginal & perineal fields cleanly inactive/zeroed");

  // Coupling helpers verification (BioFluid, FemalePerinealOptions, PerinealXPBD)
  const auto bf_in = couple_to_biofluid_input(high_in, high);
  BS_REQUIRE(bf_in.arousal_intensity_01 >= 0.85f && bf_in.arousal_duration_s >= 1799.0f,
             "BioFluid coupling must forward sustained arousal drive and duration");
  bs::anatomy::FemalePerinealOptions per_opt{};
  couple_to_perineal_options(high, per_opt);
  BS_REQUIRE(per_opt.arousal_01 > 0.70f, "Perineal anatomy options coupling must transfer arousal drive");
  const auto xpbd_hint = build_perineal_xpbd_coupling_hint(high);
  BS_REQUIRE(xpbd_hint.active && xpbd_hint.perineal_turgor_multiplier > 1.80f &&
                 xpbd_hint.mucosal_wetness_drive_01 > 0.55f,
             "Perineal XPBD coupling hint must provide active turgor and wetness drivers");

  // 3D Internal Vaginal Tenting Mesh Verification:
  // (a) Single-wall anatomical Organ_Vagina
  auto vag_single = build_synthetic_vagina_mesh(/*double_wall=*/false, /*include_uterus=*/false);
  const auto vrep1 = apply_internal_vaginal_tenting_to_mesh(vag_single, high.vaginal);
  std::printf(
      "[autonomic_test][FULL] VaginaMesh(1-wall): len=%.1f->%.1fmm (+%.1f%%) "
      "proxR=%.2f->%.2fmm (+%.1f%%) distLumenR=%.2f->%.2fmm (-%.1f%%) nonFin=%zu\n",
      vrep1.initial_length_mm, vrep1.deformed_length_mm, vrep1.measured_length_gain_01 * 100.0f,
      vrep1.initial_proximal_radius_mm, vrep1.deformed_proximal_radius_mm,
      vrep1.measured_proximal_width_gain_01 * 100.0f,
      vrep1.initial_distal_lumen_radius_mm, vrep1.deformed_distal_lumen_radius_mm,
      vrep1.measured_distal_lumen_constriction_01 * 100.0f, vrep1.non_finite_count);
  BS_REQUIRE(vrep1.applied && vrep1.non_finite_count == 0u && vrep1.vertices_modified > 500u,
             "Single-wall Organ_Vagina tenting must succeed with 0 NaNs");
  BS_REQUIRE(vrep1.measured_length_gain_01 >= 0.15f && vrep1.measured_length_gain_01 <= 0.30f,
             "Single-wall Organ_Vagina must elongate +15..30%");
  BS_REQUIRE(vrep1.measured_proximal_width_gain_01 >= 0.20f && vrep1.measured_proximal_width_gain_01 <= 0.38f,
             "Proximal 2/3 canal vertices must expand radially +20..38%");
  BS_REQUIRE(vrep1.measured_distal_lumen_constriction_01 >= 0.14f &&
                 vrep1.deformed_distal_lumen_radius_mm >= 4.0f,
             "Distal 1/3 lumen must narrow gently while staying cleanly open (>4 mm radius)");
  BS_REQUIRE(check_all_finite_unit_normals(vag_single), "Deformed Organ_Vagina must preserve finite unit normals");

  // (b) Double-wall hollow Organ_Vagina (verifies wall thickness increases while lumen narrows!)
  auto vag_dbl = build_synthetic_vagina_mesh(/*double_wall=*/true, /*include_uterus=*/false);
  const auto vrep2 = apply_internal_vaginal_tenting_to_mesh(vag_dbl, high.vaginal);
  BS_REQUIRE(vrep2.applied && vrep2.non_finite_count == 0u &&
                 vrep2.measured_proximal_width_gain_01 >= 0.20f &&
                 vrep2.measured_distal_lumen_constriction_01 >= 0.14f &&
                 vrep2.measured_distal_wall_swelling_mm >= 2.5f,
             "Double-wall Organ_Vagina must expand proximally, narrow distal lumen, and thicken distal wall");
  BS_REQUIRE(check_all_finite_unit_normals(vag_dbl), "Double-wall Organ_Vagina must preserve finite unit normals");

  // (c) Combined Organ_ReproductiveFemale (vagina + superior uterus elevation)
  auto repro_f = build_synthetic_vagina_mesh(/*double_wall=*/true, /*include_uterus=*/true);
  const auto vrep3 = apply_internal_vaginal_tenting_to_mesh(repro_f, high.vaginal);
  BS_REQUIRE(vrep3.applied && vrep3.non_finite_count == 0u &&
                 vrep3.measured_proximal_width_gain_01 >= 0.18f &&
                 vrep3.measured_distal_lumen_constriction_01 >= 0.14f,
             "Organ_ReproductiveFemale tenting must deform canal and elevate uterus cleanly");
  BS_REQUIRE(check_all_finite_unit_normals(repro_f), "Organ_ReproductiveFemale must preserve finite unit normals");

#else
  // CENSORED (`BS_EDITION_FULL == 0`): ALL pelvic/vaginal arousal outputs strictly disabled & zeroed!
  BS_REQUIRE(!is_pelvic_arousal_physiology_enabled(), "CENSORED edition must disable pelvic arousal physiology");
  BS_REQUIRE(!high.pelvic_physiology_enabled, "CENSORED snapshot must flag pelvic_physiology_enabled == false");
  BS_REQUIRE(!high.vaginal.active &&
                 high.vaginal.canal_length_gain_01 == 0.0f &&
                 high.vaginal.proximal_fornix_width_gain_01 == 0.0f &&
                 high.vaginal.uterine_cervix_elevation_mm == 0.0f &&
                 high.vaginal.distal_wall_swelling_mm == 0.0f &&
                 high.vaginal.distal_lumen_constriction_01 == 0.0f &&
                 high.vaginal.rugae_engorgement_01 == 0.0f &&
                 high.vaginal.wall_perfusion_multiplier == 0.0f &&
                 high.vaginal.mucosal_temp_delta_c == 0.0f &&
                 high.vaginal.mucosal_color_rgb[0] == 0.0f &&
                 high.vaginal.mucosal_color_rgb[1] == 0.0f &&
                 high.vaginal.mucosal_color_rgb[2] == 0.0f &&
                 high.vaginal.capillary_transudate_drive_01 == 0.0f &&
                 high.vaginal.pelvic_floor_rhythmic_tone_01 == 0.0f,
             "CENSORED edition must zero and disable all InternalVaginalArousalState fields");
  BS_REQUIRE(!high.perineal.active &&
                 high.perineal.labia_majora_parting_mm == 0.0f &&
                 high.perineal.labia_majora_flattening_01 == 0.0f &&
                 high.perineal.labia_minora_thickness_gain_01 == 0.0f &&
                 high.perineal.labia_minora_vascular_rgb[0] == 0.0f &&
                 high.perineal.labia_minora_vascular_rgb[1] == 0.0f &&
                 high.perineal.labia_minora_vascular_rgb[2] == 0.0f &&
                 high.perineal.clitoral_glans_tumescence_01 == 0.0f &&
                 high.perineal.clitoral_hood_retraction_01 == 0.0f &&
                 high.perineal.perineal_turgor_multiplier == 0.0f,
             "CENSORED edition must zero and disable all ExternalPerinealArousalState fields");

  const auto xpbd_hint = build_perineal_xpbd_coupling_hint(high);
  BS_REQUIRE(!xpbd_hint.active && xpbd_hint.effective_arousal_01 == 0.0f &&
                 xpbd_hint.perineal_turgor_multiplier == 0.0f,
             "CENSORED XPBD coupling hint must remain inactive and zeroed");

  bs::anatomy::FemalePerinealOptions per_opt{};
  per_opt.arousal_01 = 0.0f;
  couple_to_perineal_options(high, per_opt);
  BS_REQUIRE(per_opt.arousal_01 == 0.0f, "CENSORED couple_to_perineal_options must be a clean no-op");

  auto vag_mesh = build_synthetic_vagina_mesh(/*double_wall=*/false, /*include_uterus=*/false);
  const std::vector<float> orig_pos = vag_mesh.positions;
  const auto vrep = apply_internal_vaginal_tenting_to_mesh(vag_mesh, high.vaginal);
  BS_REQUIRE(!vrep.applied && vrep.vertices_modified == 0u && vag_mesh.positions == orig_pos,
             "CENSORED apply_internal_vaginal_tenting_to_mesh must be a strict bit-exact no-op");
  std::printf("[autonomic_test][CENSORED] Verified all pelvic/vaginal arousal outputs strictly disabled & zeroed.\n");
#endif
}

}  // namespace

int main() {
  test_cold_vs_arousal_nipple_reflex();
  test_kinetics_detumescence_and_age_estrogen();
  test_mammary_and_flush_3d_mesh_morph();
  test_pelvic_vaginal_and_edition_guard();

  std::printf("[PASS] autonomic_arousal_physiology_test (%s edition): %d checks passed.\n",
              bs::physiology::is_pelvic_arousal_physiology_enabled() ? "FULL" : "CENSORED",
              g_checks);
  return EXIT_SUCCESS;
}
