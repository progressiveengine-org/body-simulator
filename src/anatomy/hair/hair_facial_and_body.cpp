// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 3/4 `Hair_Eyebrows`, `Hair_Eyelashes`, `Hair_FacialBeard`, `Hair_FacialVellus`
 * and `Hair_PubicAxillary` follicle-anchored, FACS-driven strand layers.
 */
#include "anatomy/hair/hair_build_state.h"
#include "anatomy/hair/hair_body_parametric.h"
#include "anatomy/hair/hair_follicle_bulb_macro.h"

namespace bs::anatomy::hair_detail {

void HairBuildState::build_eyebrows_layer() {
  // ============================================================================================
  // 2. `Hair_Eyebrows` -- Bilateral Directional Superciliary Arches (Respects Maxim Eyebrow Scar!)
  // ============================================================================================
  if (opt.include_eyebrows) {
    const BodyHairGeometryParams body_p = resolve_body_hair_params(genome, genotype, gp);
    const EyebrowGeometryParams& bp = body_p.eyebrows;
    const float brow_dens_mul = opt.preserve_morph_topology ? 1.0f : clampf(bp.density_scale, 0.0f, 2.0f);
    if (!opt.preserve_morph_topology && brow_dens_mul <= 0.01f) return;
    const float brow_thick_mul = opt.preserve_morph_topology ? 1.0f : clampf(bp.thickness_scale, 0.35f, 2.0f);
    const float brow_arch_off = opt.preserve_morph_topology ? 0.0f : clampf(bp.arch_height_bias, -1.0f, 1.0f);
    const float brow_len_mul = opt.preserve_morph_topology ? 1.0f : clampf(bp.length_scale, 0.40f, 1.80f);
    const float brow_tail_bias = opt.preserve_morph_topology ? 0.0f : ((clamp01(bp.tail_extent_01) - 0.50f) * 2.0f);

    ProceduralBoneMesh brow_mesh{};
    brow_mesh.fma_id = "FMA54237";
    brow_mesh.name = "Hair_Eyebrows";
    brow_mesh.material = BoneMaterialKind::HairStrand;
    brow_mesh.hounsfield_units = 62.0f;

    // Stage 4.15 (v123) Continuous Barycentric 3-Zone Anatomical Eyebrows (ZERO vertex-clumping polka dots!)
    std::vector<uint32_t> brow_verts;
    brow_verts.reserve(512u);
    const float eye_y_ref = 0.5f * (live_eye_l.y + live_eye_r.y);
    const float eye_z_ref = 0.5f * (live_eye_l.z + live_eye_r.z);
    const float hs = live_head_scale;
    CharacterGenotypePreset brow_cp{};
    const bool parsed_brow_cp = parse_character_genotype_preset(genotype.preset_id, brow_cp);
    const bool is_hannah_brows = (parsed_brow_cp && brow_cp == CharacterGenotypePreset::HannahMoeller);
    const bool is_kira_brows   = (parsed_brow_cp && brow_cp == CharacterGenotypePreset::KiraNeumann);
    const bool is_lukas_brows  = (parsed_brow_cp && brow_cp == CharacterGenotypePreset::LukasWeber);
    const float han_young_brow = (!opt.preserve_morph_topology && is_hannah_brows)
                                     ? (1.0f - smoothstep01(48.0f, 72.0f, static_cast<float>(genome.age_years))) : 0.0f;
    // Phase H14 / K1 / L1 1:1 REF Eyebrow Arch (with parametric arch_height_bias hook)
    auto eval_brow_arch_y = [&](float tb, float sx_b) noexcept -> float {
      const float arch_delta = brow_arch_off * 0.0042f * std::sin(std::pow(tb, 1.15f) * kPi * 0.90f) * hs;
      if (is_lukas_brows) {
        const float flat_arch = 0.0014f * std::sin(std::pow(tb, 1.18f) * kPi * 0.88f) - 0.00045f * tb * tb;
        return eye_y_ref + (0.0146f + flat_arch) * hs + arch_delta;
      }
      if (is_male) {
        const float ac = 0.0020f * std::sin(std::pow(tb, 1.15f) * kPi * 0.90f) - 0.0014f * tb * tb -
                         0.0005f * (1.0f - tb) * (1.0f - tb);
        return eye_y_ref + (0.0116f + ac) * hs + arch_delta;
      }
      if (is_kira_brows) {
        // Phase K31 Exact 50% Pupil-Locked Kira Curved Arch (`Kira_Lukas_Sabine_v237_pupil_locked_overlay.png`!)
        const float k_base = (sx_b >= 0.0f) ? 0.0138f : 0.0134f;
        const float k_arch = ((sx_b >= 0.0f) ? 0.0066f : 0.0060f) *
                             std::sin(std::pow(tb, 1.18f) * kPi * 0.90f);
        const float k_tail = -0.0022f * smoothstep01(0.62f, 1.0f, tb);
        return eye_y_ref + (k_base + k_arch + k_tail) * hs + arch_delta;
      }
      if (is_hannah_brows) {
        // Phase H67/H73 Exact Pupil-Locked REF Eyebrow Arch (gentle +0.9 mm lift harmonizing Front 2K & Side 8K!)
        const float arch_peak = 0.0058f * std::sin(std::pow(tb, 1.19f) * kPi * 0.92f);
        const float tail_drop = -0.0011f * smoothstep01(0.67f, 1.0f, tb);
        const float asym = ((sx_b >= 0.0f) ? 0.00038f : -0.00028f) * std::sin(tb * kPi);
        return eye_y_ref + (0.0144f + arch_peak + tail_drop + asym) * hs + arch_delta;
      }
      const float peak_env = std::sin(std::pow(tb, 1.38f) * kPi * 0.94f);
      const float ac = 0.0060f * peak_env + 0.0014f * tb - 0.0010f * (1.0f - tb) * (1.0f - tb);
      return eye_y_ref + (0.0117f + ac) * hs + arch_delta;
    };
    TriSurfaceSampler brow_samp{};
    if (opt.preserve_morph_topology) {
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->follicles[i * 4u + 1u] < 118u) continue;
        const float ax = std::fabs(f_pos[i].x);
        const float t_b = clamp01((ax - 0.011f * hs) / (0.036f * hs));
        const float arch_y = eye_y_ref + (0.0165f + 0.0045f * std::sin(t_b * kPi * 0.82f) - 0.0022f * t_b * t_b) * hs;
        const float half_h = (is_male ? 0.0044f : 0.0033f) * (1.0f - 0.58f * t_b * t_b) * hs;
        if (std::fabs(f_pos[i].y - arch_y) <= half_h + 0.0020f * hs) {
          brow_verts.push_back(static_cast<uint32_t>(i));
        }
      }
      if (brow_verts.size() < 40u) {
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->follicles[i * 4u + 1u] >= 96u) brow_verts.push_back(static_cast<uint32_t>(i));
        }
      }
    } else {
      const size_t nt = face->indices.size() / 3u;
      for (size_t t = 0; t < nt; ++t) {
        const uint32_t a = face->indices[t * 3u], b = face->indices[t * 3u + 1u], c = face->indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        const float w_avg = (static_cast<float>(atlas->follicles[a * 4u + 1u]) +
                             static_cast<float>(atlas->follicles[b * 4u + 1u]) +
                             static_cast<float>(atlas->follicles[c * 4u + 1u])) / (3.0f * 255.0f);
        const V3 ctr = (f_pos[a] + f_pos[b] + f_pos[c]) * (1.0f / 3.0f);
        const float ax = std::fabs(ctr.x);
        if (ax < 0.0076f * hs || ax > 0.062f * hs || ctr.z < eye_z_ref - 0.018f * hs) continue;
        // Extend sampling cleanly onto the tapering lateral supraorbital tail (where legacy atlas mask tapers early!)
        const bool is_lat_tail = (ax > 0.028f * hs && ctr.z > eye_z_ref - 0.016f * hs);
        if (w_avg < (is_lat_tail ? 0.005f : 0.08f)) continue;
        const float t_b = clamp01((ax - 0.0092f * hs) / (0.0490f * hs));
        const float arch_y = eval_brow_arch_y(t_b, (ctr.x >= 0.0f) ? 1.0f : -1.0f);
        const float half_h = (is_male ? 0.0058f : 0.0054f) * (1.0f - (is_male ? 0.54f : 0.58f) * t_b * t_b) * brow_thick_mul * hs;
        if (std::fabs(ctr.y - arch_y) <= half_h + 0.0065f * hs) {
          brow_samp.add_tri(a, b, c, f_pos, 0.65f + w_avg);
        }
      }
      if (brow_samp.empty()) {
        for (size_t t = 0; t < nt; ++t) {
          const uint32_t a = face->indices[t * 3u], b = face->indices[t * 3u + 1u], c = face->indices[t * 3u + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          const float w_avg = (static_cast<float>(atlas->follicles[a * 4u + 1u]) +
                               static_cast<float>(atlas->follicles[b * 4u + 1u]) +
                               static_cast<float>(atlas->follicles[c * 4u + 1u])) / (3.0f * 255.0f);
          if (w_avg >= 0.36f) brow_samp.add_tri(a, b, c, f_pos, 0.5f + w_avg);
        }
      }
    }
    const float scar_lv = opt.preserve_morph_topology ? 0.0f : clamp01(genotype.markings.eyebrow_scar_01);
    // Delicate, finely feathered medium-ash-blonde Hannah brows (`6800` young -> airy layered fibers w/ skin peeking through!)
    const float brow_base_cnt = opt.preserve_morph_topology
                                    ? 480.0f
                                    : (is_lukas_brows ? 5800.0f
                                                      : (is_male ? 5200.0f : (is_hannah_brows ? (4900.0f + 1900.0f * han_young_brow) : (is_kira_brows ? 8600.0f : 7200.0f))));
    const size_t n_brows = static_cast<size_t>(std::clamp(
        brow_base_cnt * dens_sc * brow_dens_mul,
        opt.preserve_morph_topology ? 280.0f : 40.0f,
        14000.0f));
    if (!brow_verts.empty() || !brow_samp.empty()) {
      std::vector<V3> spine;
      for (size_t bi = 0; bi < n_brows; ++bi) {
        const uint32_t seed = 0xE7B0u + static_cast<uint32_t>(bi * 2246822519u);
        V3 r0{}, rn{};
        if (!brow_samp.empty()) {
          const auto smp = brow_samp.sample(seed, f_pos, f_nrm, atlas->follicles.data(), 1u);
          rn = smp.nrm;
          r0 = smp.pos + rn * (0.00009f * h_scale);
        } else {
          const uint32_t vi = brow_verts[(bi * 2654435761u) % brow_verts.size()];
          rn = f_nrm[vi];
          const V3 jit_u = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
          const V3 jit_v = norm3(cross3(rn, jit_u));
          r0 = f_pos[vi] + jit_u * (rand_signed(seed + 1u) * 0.0014f * h_scale) +
               jit_v * (rand_signed(seed + 2u) * 0.0011f * h_scale) + rn * (0.00014f * h_scale);
        }

        const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
        const float ax_r = std::fabs(r0.x);
        const float min_brow_x = (is_hannah_brows || is_kira_brows) ? 0.0078f : (is_male ? 0.0105f : 0.0085f);
        const float max_brow_x = is_hannah_brows ? 0.0585f : (is_kira_brows ? 0.0570f : 0.0555f);
        if (!opt.preserve_morph_topology && !is_male && (ax_r < min_brow_x * hs || ax_r > max_brow_x * hs)) continue;
        const float ax_01 = clamp01((ax_r - min_brow_x * hs) / ((is_male ? 0.0445f : (max_brow_x - min_brow_x)) * hs));
        const float arch_y = eval_brow_arch_y(ax_01, sx);
        const float half_h = (is_lukas_brows
                                  ? (0.0052f * (1.0f - 0.56f * ax_01 * ax_01) * hs)
                                  : ((is_male ? 0.0044f : (is_kira_brows ? 0.0044f : (is_hannah_brows ? (0.00435f + 0.00022f * han_young_brow) : 0.0040f))) *
                                     (0.90f + (0.14f + 0.04f * han_young_brow) * std::sin(ax_01 * kPi * 0.74f)) *
                                     (1.0f - (is_male ? 0.64f : (is_kira_brows ? 0.68f : (is_hannah_brows ? (0.72f - 0.07f * han_young_brow) : 0.72f))) * ax_01 * ax_01) * hs)) *
                             brow_thick_mul;
        const float dy_b = std::fabs(r0.y - arch_y);
        if (!opt.preserve_morph_topology) {
          const float v_norm = dy_b / std::max(0.0010f * h_scale, half_h * (is_hannah_brows ? 1.18f : 1.12f));
          const float han_v_pow = 1.88f - 0.14f * han_young_brow * (1.0f - 0.65f * smoothstep01(0.0f, 0.30f, ax_01));
          const float v_edge = (v_norm < (is_hannah_brows ? 1.24f : 1.18f))
                                   ? std::exp(-v_norm * v_norm * (is_lukas_brows ? 1.55f : (is_male ? 1.65f : (is_hannah_brows ? han_v_pow : 2.15f))))
                                   : 0.0f;
          // Delicate feathered medial brow head (`ax_01 < 0.25`) building smoothly into unbroken arch & airy tail
          const float med_fade = (is_lukas_brows ? 0.38f : (is_male ? 0.05f : (is_kira_brows ? 0.24f : (is_hannah_brows ? (0.11f + 0.11f * han_young_brow) : 0.22f)))) +
                                 (is_lukas_brows ? 0.78f : (is_male ? 0.95f : (is_kira_brows ? 0.76f : (is_hannah_brows ? (0.89f - 0.11f * han_young_brow) : 0.78f)))) *
                                     smoothstep01(is_hannah_brows ? (0.02f * (1.0f - han_young_brow)) : 0.0f,
                                                  is_lukas_brows ? 0.22f : (is_male ? 0.38f : (is_kira_brows ? 0.28f : (is_hannah_brows ? (0.35f + 0.03f * han_young_brow) : 0.30f))), ax_01);
          const float tail_fade_base = (1.0f - (is_lukas_brows ? 0.52f : (is_male ? 0.56f : (is_kira_brows ? 0.66f : (is_hannah_brows ? (0.72f - 0.06f * han_young_brow) : 0.74f)))) *
                                                    smoothstep01(is_lukas_brows ? 0.72f : (is_male ? 0.68f : (is_kira_brows ? 0.54f : (0.52f + 0.09f * han_young_brow))), 1.0f, ax_01)) *
                                       (1.0f - 0.78f * ger_thin * smoothstep01(0.44f, 0.90f, ax_01)) *
                                       (1.0f - 0.32f * ger_thin);
          const float tail_fade = (std::fabs(brow_tail_bias) > 1e-4f)
                                      ? clamp01(tail_fade_base * (1.0f + 0.45f * brow_tail_bias * smoothstep01(0.45f, 0.95f, ax_01)))
                                      : tail_fade_base;
          if (rand01(seed + 13u) > v_edge * med_fade * tail_fade * (is_lukas_brows ? 1.38f : (is_male ? 1.18f : (is_hannah_brows ? (0.96f - 0.04f * han_young_brow) : 1.05f)))) continue;
        }

        // Natural follicle gap across Maxim Walter's healed diagonal left eyebrow scar (`x ~ +0.030`)!
        if (scar_lv > 0.15f && r0.x > 0.024f * h_scale && r0.x < 0.035f * h_scale) {
          const float scar_d = std::fabs((r0.x - 0.0295f * h_scale) * 0.78f + (r0.y - (head_c.y + 0.022f * h_scale)) * 0.62f);
          if (scar_d < 0.0024f * scar_lv * h_scale) continue;
        }

        // Phase H19/K6 True Anatomical Curved Herringbone Eyebrow Flow (`eyebrow_original_crop_2k.png` & Kira `face 16:9`!):
        // Delicate upright feathered medial head -> smooth converging arch -> sleek fine airy tail!
        const float v_rel = clampf((r0.y - arch_y) / std::max(0.0012f * h_scale, half_h), -1.0f, 1.0f);
        float x_ang = sx * 0.92f;
        float y_ang = 0.0f;
        if (ax_01 < 0.25f) {
          const float u_m = ax_01 / 0.25f;
          x_ang = sx * ((is_male ? 0.44f : (is_hannah_brows ? (0.14f + 0.04f * han_young_brow) : 0.22f)) + (is_male ? 0.50f : (is_hannah_brows ? (0.78f - 0.04f * han_young_brow) : 0.70f)) * u_m);
          y_ang = (is_male ? 0.76f : (is_hannah_brows ? (1.04f - 0.06f * han_young_brow) : 0.96f)) - (is_male ? 0.52f : (is_hannah_brows ? (0.62f - 0.04f * han_young_brow) : 0.56f)) * u_m - 0.14f * v_rel;
        } else if (ax_01 < 0.68f) {
          const float u_b = (ax_01 - 0.25f) / 0.43f;
          y_ang = ((is_male ? 0.24f : (is_hannah_brows ? 0.36f : 0.34f)) - (is_hannah_brows ? 0.48f : 0.44f) * u_b) - (is_male ? 0.46f : (is_hannah_brows ? (0.64f - 0.10f * han_young_brow) : 0.58f)) * v_rel;
        } else {
          const float u_t = (ax_01 - 0.68f) / 0.32f;
          y_ang = (is_hannah_brows ? -0.14f : -0.20f) - (is_male ? 0.32f : (is_hannah_brows ? 0.34f : 0.42f)) * u_t - 0.18f * v_rel;
        }
        const float ger_brow_jit = (!opt.preserve_morph_topology && age_f >= 65.0f) ? (0.12f * ger_thin) : 0.0f;
        const float han_jit_x = (is_hannah_brows ? (0.17f - 0.06f * han_young_brow) : 0.14f) + ger_brow_jit;
        const float han_jit_y = (is_hannah_brows ? (0.24f - 0.09f * han_young_brow) : 0.24f) + ger_brow_jit;
        const V3 raw_dir{x_ang + rand_signed(seed + 19u) * han_jit_x, y_ang + rand_signed(seed + 3u) * han_jit_y, -0.22f * ax_01};
        const V3 tang_dir = norm3(raw_dir - rn * dot3(raw_dir, rn) + rn * (is_male ? 0.026f : 0.022f));
        const V3 curve_drop = norm3(V3{sx * 0.32f, -0.82f - 0.16f * v_rel, -0.18f});

        const float han_med_len = 1.0f - 0.28f * han_young_brow * (1.0f - smoothstep01(0.0f, 0.26f, ax_01));
        const float han_tail_len = 1.0f - (is_hannah_brows ? (0.34f + 0.06f * han_young_brow) : 0.28f) * smoothstep01(0.15f, 1.0f, ax_01);
        const float b_len = (is_lukas_brows ? 0.0078f : (is_male ? 0.0086f : (is_kira_brows ? 0.0098f : (is_hannah_brows ? (0.0094f - 0.0010f * han_young_brow) : 0.0092f)))) *
                            (0.76f + 0.38f * rand01(seed + 4u)) * han_med_len * han_tail_len * (1.0f - 0.24f * ger_thin) * brow_len_mul * h_scale;
        spine.clear();
        for (int k = 0; k <= 4; ++k) {
          const float u = static_cast<float>(k) / 4.0f;
          const float bend = (0.14f + 0.14f * smoothstep01(0.18f, 0.78f, ax_01)) * b_len * u * u;
          const V3 q = r0 + tang_dir * (b_len * u) + curve_drop * bend +
                       rn * ((is_male ? 0.00028f : 0.00034f) * std::sin(u * kPi) * h_scale);
          spine.push_back(q);
        }
        uint8_t b_mat = static_cast<uint8_t>(BoneMaterialKind::HairStrand);
        // 65..90y senile eyebrow achromotrichia: fully silver-white sparse brows at 90y
        // (strictly 0.0 for age < 65y so 22y Hannah stays bit-identical ash-blonde; explicit override always wins).
        const float ger_brow_silver = (!opt.preserve_morph_topology && age_f >= 65.0f)
                                          ? smoothstep01(65.0f, 88.0f, age_f)
                                          : 0.0f;
        if (!opt.preserve_morph_topology && bp.graying_override_01 >= 0.0f) {
          if (rand01(seed ^ 0x9E3779B9u) < clamp01(bp.graying_override_01)) {
            b_mat = static_cast<uint8_t>(BoneMaterialKind::HairStrandGray);
            ++res.gray_strands;
          }
        } else if (ger_brow_silver > 0.0f && rand01(seed ^ 0x7A3C91u) < clamp01(ger_brow_silver)) {
          b_mat = static_cast<uint8_t>(BoneMaterialKind::HairStrandGray);
          ++res.gray_strands;
        } else {
          b_mat = pick_strand_mat(seed, r0, false);
        }
        const float med_fine = (is_hannah_brows ? (0.74f - 0.08f * han_young_brow) : 0.82f) + (is_hannah_brows ? (0.26f + 0.08f * han_young_brow) : 0.18f) * smoothstep01(0.0f, 0.30f, ax_01);
        const float tail_fine = 1.0f - (is_hannah_brows ? (0.36f + 0.04f * han_young_brow) : (is_kira_brows ? 0.16f : 0.18f)) * smoothstep01(0.56f + 0.04f * han_young_brow, 1.0f, ax_01);
        const float r_brow = (is_lukas_brows ? 0.000102f : (is_male ? 0.000112f : (is_kira_brows ? 0.000084f : (is_hannah_brows ? (0.000046f + 0.000004f * han_young_brow) : 0.000078f)))) *
                             med_fine * tail_fine * (0.72f + 0.28f * brow_thick_mul) * shaft_scale * h_scale;
        // Keep Hannah brow AO strictly in [0.222..0.292] so BOTH pt_bvh (CPU/GPU PT, 1.0x -> is_brow [0.188..0.295])
        // AND implicit_hero_layers (0.84x -> [0.186..0.245]) shade 100% as silky medium-ash-blonde brows, while
        // encoding airy medial-head & tail lightness for pt_materials.cpp!
        const float han_feather_ao = (0.006f + 0.016f * han_young_brow) * (1.0f - smoothstep01(0.0f, 0.28f, ax_01)) +
                                     (0.012f * han_young_brow) * smoothstep01(0.64f, 1.0f, ax_01);
        const float han_r_ao = clampf(0.226f + han_feather_ao, 0.222f, 0.252f);
        const float han_t_ao = clampf(0.268f + han_feather_ao, 0.264f, 0.291f);
        emit_tapered_strand_tube(
            brow_mesh, spine, r_brow, is_hannah_brows ? 1.02f : 1.06f, b_mat, 4u, 4u, 1.0f,
            is_hannah_brows ? han_r_ao : 0.185f,
            is_hannah_brows ? han_t_ao : 0.285f,
            rand_signed(seed + 5u) * (is_hannah_brows ? 0.002f : 0.04f));
        ++res.eyebrow_strands;
      }
    }

    res.total_vertices_added += brow_mesh.positions.size() / 3u;
    res.total_triangles_added += brow_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(brow_mesh));
  }
}

void HairBuildState::build_eyelashes_layer() {
  // ============================================================================================
  // 3. `Hair_Eyelashes` -- Curved Upper & Lower Palpebral Margin Lashes (Zero Cornea Clip!)
  // ============================================================================================
  if (opt.include_eyelashes) {
    const BodyHairGeometryParams body_p = resolve_body_hair_params(genome, genotype, gp);
    const EyelashGeometryParams& lp = body_p.eyelashes;
    const float lash_dens_mul = opt.preserve_morph_topology ? 1.0f : clampf(lp.density_scale, 0.0f, 2.0f);
    if (!opt.preserve_morph_topology && lash_dens_mul <= 0.01f) return;
    const float lash_len_mul = opt.preserve_morph_topology ? 1.0f : clampf(lp.length_scale, 0.35f, 2.0f);
    const float lash_curl_mul = opt.preserve_morph_topology ? 1.0f : clampf(lp.curl_scale, 0.25f, 2.0f);
    const float lash_thick_mul = opt.preserve_morph_topology ? 1.0f : clampf(lp.thickness_scale, 0.40f, 2.0f);
    const float lower_lash_mul = opt.preserve_morph_topology ? 1.0f : clampf(lp.lower_lash_scale, 0.0f, 1.80f);

    ProceduralBoneMesh lash_mesh{};
    lash_mesh.fma_id = "FMA70752";
    lash_mesh.name = "Hair_Eyelashes";
    lash_mesh.material = BoneMaterialKind::HairStrand;
    lash_mesh.hounsfield_units = 60.0f;

    // Collect exact anterior palpebral eyelid margin vertices by choosing the lid-fissure closest vertex
    // per horizontal slice (eliminates stray lashes spawning below the lower lid rim!)
    std::vector<uint32_t> up_l, up_r, lo_l, lo_r;
    constexpr int kLashBins = 24;
    auto collect_margin = [&](bool is_upper, bool is_left, std::vector<uint32_t>& out_pool) {
      const float sx = is_left ? 1.0f : -1.0f;
      const float hs = live_head_scale;
      const float ex_ref = std::fabs(is_left ? live_eye_l.x : live_eye_r.x);
      const float ey_ref = is_left ? live_eye_l.y : live_eye_r.y;
      const float ez_ref = is_left ? live_eye_l.z : live_eye_r.z;
      const float x0 = ex_ref - 0.0132f * hs;
      const float x1 = ex_ref + 0.0136f * hs;
      const float bin_w = (x1 - x0) / static_cast<float>(kLashBins);
      for (int b = 0; b < kLashBins; ++b) {
        // Overlapping search window prevents sparse eyelid vertex columns from falling back to cheek/crease vertices
        const float bx0 = x0 + bin_w * static_cast<float>(b) - 0.45f * bin_w;
        const float bx1 = x0 + bin_w * static_cast<float>(b + 1) + 0.45f * bin_w;
        int32_t best_vi = -1;
        float best_score = 1e9f;
        for (size_t i = 0; i < nv; ++i) {
          const float fx = f_pos[i].x * sx;
          if (fx < bx0 || fx > bx1) continue;
          const uint8_t w_up = atlas->facs_weights[i * 8u + 1u];
          const uint8_t w_lo = atlas->facs_weights[i * 8u + 2u];
          if (is_upper) {
            // Strictly select anterior cutaneous upper lash margin (f_nrm.z >= 0.25, f_nrm.y <= 0.02):
            // excludes deep inner tarsal shelf AND supratarsal crease fold!
            if (atlas->follicles[i * 4u + 2u] < 65u || w_up < 130u || w_up <= w_lo) continue;
            if (f_nrm[i].z < 0.25f || f_nrm[i].y > 0.02f) continue;
            if (f_pos[i].y < ey_ref - 0.0025f * hs || f_pos[i].y > ey_ref + 0.0068f * hs) continue;
            const float dy_fiss = std::fabs(f_pos[i].y - (ey_ref + 0.0032f * hs));
            const float sc = dy_fiss * 0.65f - (f_pos[i].z - ez_ref) * 0.55f - f_nrm[i].z * 0.0020f * hs;
            if (sc < best_score) {
              best_score = sc;
              best_vi = static_cast<int32_t>(i);
            }
          } else {
            // Strictly select anterior cutaneous lower lash lip (just forward of the wet waterline shelf):
            // requires w_lo >= 140, forward-facing normal (n.z >= 0.35), never drops onto lower cheek!
            if (w_lo < 140u || w_lo <= w_up) continue;
            if (f_nrm[i].z < 0.35f || f_nrm[i].y < -0.28f) continue;
            if (f_pos[i].y > ey_ref + 0.0010f * hs || f_pos[i].y < ey_ref - 0.0110f * hs) continue;
            if (f_pos[i].z < ez_ref + 0.0040f * hs) continue;
            const float sc = (ey_ref - f_pos[i].y) - (f_pos[i].z - ez_ref) * 0.35f - f_nrm[i].z * 0.0015f * hs;
            if (sc < best_score) {
              best_score = sc;
              best_vi = static_cast<int32_t>(i);
            }
          }
        }
        if (best_vi >= 0) out_pool.push_back(static_cast<uint32_t>(best_vi));
      }
      if (out_pool.size() < 4u) {
        out_pool.clear();
        for (int b = 0; b < kLashBins; ++b) {
          const float bx0 = x0 + bin_w * static_cast<float>(b);
          const float bx1 = x0 + bin_w * static_cast<float>(b + 1);
          int32_t best_vi = -1;
          float best_score = 1e9f;
          for (size_t i = 0; i < nv; ++i) {
            if (atlas->follicles[i * 4u + 2u] < 58u) continue;
            const float fx = f_pos[i].x * sx;
            if (fx < bx0 || fx > bx1) continue;
            if (is_upper ? (atlas->facs_weights[i * 8u + 1u] < atlas->facs_weights[i * 8u + 2u])
                         : (atlas->facs_weights[i * 8u + 2u] <= atlas->facs_weights[i * 8u + 1u])) {
              continue;
            }
            const float sc = std::fabs(ey_ref - f_pos[i].y);
            if (sc < best_score) { best_score = sc; best_vi = static_cast<int32_t>(i); }
          }
          if (best_vi >= 0) out_pool.push_back(static_cast<uint32_t>(best_vi));
        }
      }
    };
    collect_margin(true, true, up_l);
    collect_margin(true, false, up_r);
    collect_margin(false, true, lo_l);
    collect_margin(false, false, lo_r);

    CharacterGenotypePreset lash_cp{};
    const bool has_lash_cp = parse_character_genotype_preset(genotype.preset_id, lash_cp);
    const bool is_kira_lashes = (has_lash_cp && lash_cp == CharacterGenotypePreset::KiraNeumann);
    const bool is_hannah_lashes = (has_lash_cp && lash_cp == CharacterGenotypePreset::HannahMoeller);
    auto emit_lid_row = [&](const std::vector<uint32_t>& pool, bool is_upper, bool is_left) {
      if (pool.size() < 2u) return;
      if (!is_upper && !opt.preserve_morph_topology && lower_lash_mul <= 0.01f) return;
      const float sx = is_left ? 1.0f : -1.0f;
      // Smooth 3-point curve along the sorted eyelid margin vertices so lashes flow in a silky continuous arc
      // (eliminates discrete vertex-to-vertex Y jumps that caused knotted upper lash clusters on Lukas!)
      std::vector<V3> sm_pts(pool.size());
      for (size_t k = 0; k < pool.size(); ++k) sm_pts[k] = f_pos[pool[k]];
      // 3-point median Y/Z despike prevents any single stray vertex from pulling follicles off the anterior lid lip
      if (sm_pts.size() >= 3u) {
        auto med3 = [](float a, float b, float c) noexcept -> float {
          return std::max(std::min(a, b), std::min(std::max(a, b), c));
        };
        std::vector<V3> desp = sm_pts;
        for (size_t k = 1u; k + 1u < sm_pts.size(); ++k) {
          desp[k].y = med3(sm_pts[k - 1u].y, sm_pts[k].y, sm_pts[k + 1u].y);
          desp[k].z = med3(sm_pts[k - 1u].z, sm_pts[k].z, sm_pts[k + 1u].z);
        }
        sm_pts.swap(desp);
      }
      for (int sp = 0; sp < 2; ++sp) {
        std::vector<V3> tmp = sm_pts;
        for (size_t k = 1u; k + 1u < sm_pts.size(); ++k) {
          tmp[k] = sm_pts[k - 1u] * 0.25f + sm_pts[k] * 0.50f + sm_pts[k + 1u] * 0.25f;
        }
        sm_pts.swap(tmp);
      }
      const float ger_lo_thin = (!opt.preserve_morph_topology && age_f >= 65.0f) ? (1.0f - 0.30f * ger_thin) : 1.0f;
      const float lash_row_mul = opt.preserve_morph_topology ? 1.0f : (lash_dens_mul * (is_upper ? 1.0f : (lower_lash_mul * ger_lo_thin)));
      const float lash_base_n = opt.preserve_morph_topology
                                    ? (is_upper ? 64.0f : 28.0f)
                                    : (is_upper ? (is_male ? 132.0f : (is_kira_lashes ? 204.0f : (is_hannah_lashes ? 240.0f : 174.0f)))
                                                : (is_male ? 36.0f : (is_kira_lashes ? 66.0f : (is_hannah_lashes ? 76.0f : 52.0f))));
      const size_t n_l = static_cast<size_t>(std::clamp(
          lash_base_n * dens_sc * lash_row_mul,
          opt.preserve_morph_topology ? 20.0f : 8.0f,
          360.0f));
      std::vector<V3> spine;
      for (size_t li = 0; li < n_l; ++li) {
        const uint32_t seed = 0xA1A5u + static_cast<uint32_t>((li + (is_upper ? 0u : 200u) + (is_left ? 0u : 400u)) * 3266489917u);
        const float u_jit = opt.preserve_morph_topology ? 0.0f : (rand_signed(seed + 11u) * 0.42f / static_cast<float>(n_l));
        const float u_pos = clamp01((static_cast<float>(li) + 0.5f) / static_cast<float>(n_l) + u_jit);
        // Natural lower lashes begin lateral to the medial punctum so inner caruncle stays cleanly open!
        if (!is_upper && !opt.preserve_morph_topology && u_pos < 0.16f) continue;
        const float f_idx = u_pos * static_cast<float>(sm_pts.size() - 1u);
        const size_t i0 = std::min(sm_pts.size() - 1u, static_cast<size_t>(f_idx));
        const size_t i1 = std::min(sm_pts.size() - 1u, i0 + 1u);
        const float frac = f_idx - static_cast<float>(i0);
        const V3 r_base = sm_pts[i0] * (1.0f - frac) + sm_pts[i1] * frac;
        // Flush anterior cutaneous follicle root seating right along the crisp upper & lower lid margins
        const float row_y = is_upper ? (((static_cast<float>(li % 3u) - 1.0f) * (is_hannah_lashes ? 0.00008f : 0.00014f) -
                                         0.00012f) * h_scale)
                                     : (((is_hannah_lashes ? -0.00020f : -0.00032f) - static_cast<float>(li % 2u) * 0.00008f) * h_scale);
        const V3 r0 = r_base + V3{0.0f, row_y, (is_upper ? (is_hannah_lashes ? 0.00008f : -0.00008f) : -0.00004f) * h_scale};
        const float lat_01 = u_pos;
        const float han_wing = 0.22f * smoothstep01(0.36f, 0.72f, lat_01) * (1.0f - 0.55f * smoothstep01(0.76f, 1.0f, lat_01));
        const float wing_boost = is_upper ? (1.0f + (is_kira_lashes ? (0.38f * smoothstep01(0.42f, 0.88f, lat_01)) : (is_hannah_lashes ? han_wing : (0.28f * smoothstep01(0.42f, 0.88f, lat_01))))) : 1.0f;
        // Natural curved bare Hannah upper lashes (~7.8 mm base, graceful arch with clean lateral taper) & fine sparse lower lashes
        const float len_env = (0.30f + 0.70f * std::sin(std::pow(lat_01, 0.82f) * kPi * 0.94f)) * wing_boost;
        const bool is_wispy_fill = ((li % 4u) == 1u || (li % 4u) == 3u);
        const float wisp_mul = is_wispy_fill ? (is_hannah_lashes ? 0.72f : 0.74f) : (is_hannah_lashes ? 1.04f : 1.10f);
        const float l_len = (is_upper ? (is_male ? 0.0046f : (is_kira_lashes ? 0.0098f : (is_hannah_lashes ? 0.0078f : 0.0098f)))
                                      : (is_male ? 0.0028f : (is_kira_lashes ? 0.0054f : (is_hannah_lashes ? 0.0046f : 0.0054f)))) *
                            len_env * wisp_mul * (0.76f + 0.40f * rand01(seed + 1u)) * (1.0f - 0.36f * ger_thin) * lash_len_mul * h_scale;
        const float han_outer_curl = is_hannah_lashes ? (1.0f + 0.14f * smoothstep01(0.38f, 0.82f, lat_01)) : 1.0f;
        const float ger_curl_relax = (!opt.preserve_morph_topology && age_f >= 65.0f) ? (1.0f - 0.22f * ger_thin) : 1.0f;
        const float curl_y = (is_upper ? (is_kira_lashes ? 0.86f : (is_male ? 0.54f : (is_hannah_lashes ? 0.44f : 0.78f)))
                                       : (is_hannah_lashes ? -0.44f : -0.64f)) *
                             han_outer_curl * ger_curl_relax *
                             ((is_kira_lashes ? 0.86f : 0.84f) + (is_kira_lashes ? 0.28f : 0.30f) * rand01(seed + 3u)) * lash_curl_mul;
        // Delicate wispy micro-grouping on Hannah (crisp individual dark-ash-brown lash fibers, zero blocky clumps!)
        const int cl_mod = is_hannah_lashes ? (is_upper ? 3 : 2) : (is_upper ? 4 : 3);
        const int cl_slot = static_cast<int>(li % static_cast<size_t>(cl_mod));
        const float cl_frac = (cl_mod == 4) ? ((static_cast<float>(cl_slot) - 1.5f) / 1.5f)
                                            : ((cl_mod == 3) ? ((static_cast<float>(cl_slot) - 1.0f) * 0.85f)
                                                             : ((static_cast<float>(cl_slot) - 0.5f) * 0.90f));
        const float cl_amp = is_hannah_lashes ? (is_upper ? -0.14f : -0.08f) : (is_upper ? -0.36f : -0.34f);
        const float clump_tip = (cl_frac * cl_amp + rand_signed(seed + 4u) * 0.05f) * sx;
        const float splay = is_upper
                                ? (sx * ((is_hannah_lashes ? -0.14f : -0.14f) + (is_hannah_lashes ? 0.84f : 0.72f) * lat_01 + rand_signed(seed + 2u) * 0.09f))
                                : (sx * ((is_hannah_lashes ? -0.04f : -0.04f) + (is_hannah_lashes ? 0.76f : 0.76f) * lat_01 + rand_signed(seed + 2u) * 0.10f));
        const float lat_z_taper = 1.0f - 0.20f * smoothstep01(0.55f, 1.0f, lat_01);
        spine.clear();
        for (int k = 0; k <= 4; ++k) {
          const float u = static_cast<float>(k) / 4.0f;
          const V3 step{
              (splay * u + clump_tip * u * u) * l_len,
              is_upper ? (curl_y * ((is_male ? 0.08f : (is_hannah_lashes ? -0.10f : 0.02f)) * u + (is_hannah_lashes ? 0.78f : 0.72f) * u * u) * l_len)
                       : (curl_y * ((is_hannah_lashes ? 0.22f : 0.28f) * u + (is_hannah_lashes ? 0.42f : 0.48f) * u * u) * l_len),
              (is_upper ? ((is_hannah_lashes ? 1.18f : 1.18f) * u - (is_hannah_lashes ? 0.26f : 0.26f) * u * u)
                        : (1.08f * u - 0.22f * u * u)) * lat_z_taper * l_len,
          };
          spine.push_back(r0 + step);
        }
        const float ger_lash_silver = (!opt.preserve_morph_topology && age_f >= 65.0f)
                                          ? smoothstep01(65.0f, 88.0f, age_f)
                                          : 0.0f;
        const float lash_gray_p = (!opt.preserve_morph_topology && lp.graying_override_01 >= 0.0f)
                                      ? clamp01(lp.graying_override_01)
                                      : ((ger_lash_silver > 0.01f) ? (0.92f * ger_lash_silver)
                                                                   : ((ger_thin > 0.20f) ? (0.72f * ger_thin) : 0.0f));
        const uint8_t lash_mat = (lash_gray_p > 0.0f && rand01(seed + 9u) < lash_gray_p)
                                     ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                                     : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
        if (lash_mat == static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)) ++res.gray_strands;
        // Crisp tapered dark-ash-brown Hannah eyelashes (cleanly resolved at macro & portrait distance, zero denoiser mist!)
        const float r_lash = (is_upper ? (is_male ? (is_wispy_fill ? 0.000060f : 0.000080f)
                                                  : (is_kira_lashes ? (is_wispy_fill ? 0.000066f : 0.000090f)
                                                                    : (is_hannah_lashes ? (is_wispy_fill ? 0.000056f : 0.000072f)
                                                                                        : (is_wispy_fill ? 0.000056f : 0.000076f))))
                                       : (is_kira_lashes ? (is_wispy_fill ? 0.000040f : 0.000054f)
                                                         : (is_hannah_lashes ? (is_wispy_fill ? 0.000035f : 0.000046f)
                                                                             : (is_wispy_fill ? 0.000038f : 0.000050f)))) *
                             (1.0f - 0.22f * ger_thin) * lash_thick_mul * h_scale;
        emit_tapered_strand_tube(
            lash_mesh, spine, r_lash, 1.0f,
            lash_mat, 4u, 4u, 1.0f,
            is_hannah_lashes ? (is_upper ? 0.032f : 0.050f) : 0.06f,
            is_hannah_lashes ? (is_upper ? 0.102f : 0.132f) : 0.145f, 0.0f);
        ++res.eyelash_strands;
      }
    };
    emit_lid_row(up_l, true, true);
    emit_lid_row(up_r, true, false);
    emit_lid_row(lo_l, false, true);
    emit_lid_row(lo_r, false, false);

    res.total_vertices_added += lash_mesh.positions.size() / 3u;
    res.total_triangles_added += lash_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(lash_mesh));
  }
}

void HairBuildState::build_beard_layer() {
  // ============================================================================================
  // 4. `Hair_FacialBeard` -- Adult Male Androgenic Stubble, Mustache & Trimmed Beard
  // ============================================================================================
  CharacterGenotypePreset beard_cp{};
  const bool is_lukas_beard = (parse_character_genotype_preset(genotype.preset_id, beard_cp) &&
                               beard_cp == CharacterGenotypePreset::LukasWeber);
  groom = (opt.beard_override_01 >= 0.0f) ? clamp01(opt.beard_override_01) : clamp01(genotype.beard_grooming_01);
  const float eff_groom = (is_lukas_beard && opt.beard_override_01 < 0.0f) ? 0.14f : groom;
  if (opt.include_beard && !opt.preserve_morph_topology && is_male && eff_groom > 0.08f) {
    ProceduralBoneMesh beard_mesh{};
    beard_mesh.fma_id = "FMA54240";
    beard_mesh.name = "Hair_FacialBeard";
    beard_mesh.material = BoneMaterialKind::HairStrand;
    beard_mesh.hounsfield_units = 62.0f;

    TriSurfaceSampler beard_samp{};
    const float mouth_y_ref = live_mouth_ctr.y;
    const float mouth_z_ref = live_mouth_ctr.z;
    const float hs_b = live_head_scale;
    {
      const size_t nt = face->indices.size() / 3u;
      for (size_t t = 0; t < nt; ++t) {
        const uint32_t a = face->indices[t * 3u], b = face->indices[t * 3u + 1u], c = face->indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        const float w_avg = (static_cast<float>(atlas->follicles[a * 4u + 3u]) +
                             static_cast<float>(atlas->follicles[b * 4u + 3u]) +
                             static_cast<float>(atlas->follicles[c * 4u + 3u])) / (3.0f * 255.0f);
        const V3 ctr = (f_pos[a] + f_pos[b] + f_pos[c]) * (1.0f / 3.0f);
        if (is_lukas_beard) {
          const float lx_l = ctr.x / (0.037f * hs_b);
          const float ly_l = (ctr.y - mouth_y_ref) / (0.0145f * hs_b);
          if (ctr.z > mouth_z_ref - 0.024f * hs_b && (lx_l * lx_l + ly_l * ly_l) < 1.08f) continue;
          const float dy_l = (mouth_y_ref - ctr.y) / hs_b;
          const float ax_n = std::fabs(ctr.x) / hs_b;
          const float w_must = (dy_l > -0.013f && dy_l < 0.001f && ax_n < 0.034f) ? 1.0f : 0.0f;
          const float w_chin = (dy_l > 0.017f && dy_l < 0.044f && ax_n < 0.031f) ? 1.0f : 0.0f;
          const float w_jaw = (dy_l > 0.002f && dy_l < 0.030f && ax_n > 0.026f && ax_n < 0.064f)
                                  ? smoothstep01(0.064f, 0.046f, ax_n) * 0.85f
                                  : 0.0f;
          const float reg_w = std::max(w_must, std::max(w_chin, w_jaw));
          if (reg_w < 0.15f || w_avg < 0.18f) continue;
          beard_samp.add_tri(a, b, c, f_pos, reg_w * (0.55f + 0.45f * w_avg));
          continue;
        }
        if (w_avg < 0.26f) continue;
        const float lx = ctr.x / (0.036f * hs_b);
        const float ly = (ctr.y - mouth_y_ref) / (0.0135f * hs_b);
        if (ctr.z > mouth_z_ref - 0.028f * hs_b && (lx * lx + ly * ly) < 1.0f) continue;
        beard_samp.add_tri(a, b, c, f_pos, 0.35f + w_avg);
      }
    }

    if (is_lukas_beard && !beard_samp.empty()) {
      const size_t n_luke_stub = static_cast<size_t>(std::max(1600.0f, 4400.0f * dens_sc));
      std::vector<V3> spine;
      for (size_t bi = 0; bi < n_luke_stub; ++bi) {
        const uint32_t seed = 0xBEA7u + static_cast<uint32_t>(bi * 374761393u);
        const auto smp = beard_samp.sample(seed, f_pos, f_nrm, atlas->follicles.data(), 3u);
        const V3 r0 = smp.pos;
        const V3 rn = smp.nrm;
        const float lx = r0.x / (0.036f * hs_b);
        const float ly = (r0.y - mouth_y_ref) / (0.0140f * hs_b);
        if (r0.z > mouth_z_ref - 0.026f * hs_b && (lx * lx + ly * ly) < 1.05f) continue;
        if (rand01(seed + 19u) > 0.68f) continue;
        const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
        const bool is_mustache = (r0.y > mouth_y_ref + 0.002f * h_scale && std::fabs(r0.x) < 0.034f * h_scale);
        const V3 raw_flow = is_mustache
                                ? V3{sx * (0.66f + 0.20f * rand01(seed + 4u)), -0.72f, 0.08f}
                                : V3{sx * 0.16f + rand_signed(seed + 4u) * 0.15f, -0.97f, -0.02f};
        const V3 grain = norm3(raw_flow - rn * (dot3(raw_flow, rn) * 0.94f) + rn * 0.055f);
        const float b_len = (0.00072f + 0.00088f * rand01(seed + 3u)) * (0.74f + 0.42f * smp.weight_01) * h_scale;
        spine.clear();
        spine.push_back(r0);
        spine.push_back(r0 + grain * (b_len * 0.55f) + rn * (0.00014f * h_scale));
        spine.push_back(r0 + grain * b_len + rn * (0.00006f * h_scale));
        const uint8_t b_mat = pick_strand_mat(seed, r0, true);
        const float r_b = (0.000044f + 0.000024f * rand01(seed + 6u)) * shaft_scale * h_scale;
        emit_native_hair_curve(beard_mesh, spine, r_b, b_mat, 4u, 4u, 1.0f,
                               0.34f, 0.58f, rand_signed(seed + 7u) * 0.07f);
        ++res.beard_strands;
      }
      res.total_vertices_added += beard_mesh.positions.size() / 3u;
      res.total_triangles_added += beard_mesh.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(beard_mesh));
      return;
    }

    const float beard_curl = (gp.hair_curl == HairCurlClass::Type1A) ? 0.08f
                           : (gp.hair_curl == HairCurlClass::Type1B) ? 0.18f
                           : (gp.hair_curl == HairCurlClass::Type2A) ? 0.34f
                           : (gp.hair_curl == HairCurlClass::Type2B) ? 0.52f
                           : (gp.hair_curl == HairCurlClass::Type2C) ? 0.72f : 0.90f;
    const bool is_trimmed_beard = (eff_groom >= 0.45f);
    const float full_beard_01 = smoothstep01(0.55f, 0.92f, eff_groom);
    const size_t n_stubble = static_cast<size_t>(std::max(1200.0f, (is_trimmed_beard ? 3600.0f : 6400.0f) * (0.68f + 0.32f * eff_groom) * dens_sc));
    const size_t n_outer   = is_trimmed_beard
                                 ? static_cast<size_t>(std::max(1000.0f, (4200.0f + 2600.0f * full_beard_01) * (0.65f + 0.35f * eff_groom) * dens_sc))
                                 : 0u;
    const size_t n_total   = n_stubble + n_outer;
    if (!beard_samp.empty()) {
      std::vector<V3> spine;
      for (size_t bi = 0; bi < n_total; ++bi) {
        const bool is_outer = (bi >= n_stubble);
        const uint32_t seed = 0xBEA7u + static_cast<uint32_t>(bi * 374761393u);
        const auto smp = beard_samp.sample(seed, f_pos, f_nrm, atlas->follicles.data(), 3u);
        const V3 r0 = smp.pos;
        const V3 rn = smp.nrm;
        const float lx = r0.x / (0.036f * hs_b);
        const float ly = (r0.y - mouth_y_ref) / (0.0138f * hs_b);
        if (r0.z > mouth_z_ref - 0.028f * hs_b && (lx * lx + ly * ly) < 1.0f) continue;

        const float f_mask = smp.weight_01;
        if (rand01(seed + 19u) > smoothstep01(0.24f, 0.72f, f_mask) * 1.15f) continue;

        const float chin_zone = smoothstep01(mouth_y_ref - 0.004f * h_scale, mouth_y_ref - 0.052f * h_scale, r0.y);
        const float full_len_boost = full_beard_01 * (0.0085f + 0.0175f * chin_zone);
        const float b_len = (is_outer ? (0.0052f + 0.0076f * eff_groom + full_len_boost)
                                      : (is_trimmed_beard ? (0.0018f + 0.0028f * eff_groom + 0.0022f * full_beard_01)
                                                          : (0.0012f + 0.0022f * eff_groom))) *
                            (0.62f + 0.50f * f_mask) * (0.72f + 0.48f * rand01(seed + 3u)) * h_scale;

        const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
        const bool is_mustache = (r0.y > mouth_y_ref + 0.003f * h_scale && std::fabs(r0.x) < 0.042f * h_scale);
        const V3 raw_flow = is_mustache
                                ? V3{sx * (0.58f + 0.22f * rand01(seed + 4u)), -0.78f, 0.08f}
                                : V3{sx * 0.14f + rand_signed(seed + 4u) * 0.14f, -0.97f, -0.04f + 0.14f * full_beard_01 * chin_zone};
        const float loft_n = is_outer ? (0.09f + 0.14f * full_beard_01 * (0.4f + 0.6f * chin_zone)) : 0.06f;
        const V3 grain = norm3(raw_flow - rn * (dot3(raw_flow, rn) * (0.94f - 0.14f * full_beard_01)) + rn * loft_n);
        const V3 curl_lat = norm3(cross3(grain, rn));
        const float c_ph = rand01(seed + 5u) * 2.0f * kPi;
        const float c_amp = (is_outer ? (0.00055f + 0.00085f * beard_curl + 0.0011f * full_beard_01) : 0.00010f) * h_scale;
        const int n_seg = is_outer ? 5 : 2;
        spine.clear();
        for (int k = 0; k <= n_seg; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(n_seg);
          V3 q = r0 + grain * (b_len * u) +
                 curl_lat * (std::sin(u * 2.4f * kPi + c_ph) * c_amp * u) +
                 V3{0.0f, -(0.0012f + 0.0032f * full_beard_01) * u * u * h_scale, 0.0f};
          spine.push_back(q);
        }

        const uint8_t b_mat = pick_strand_mat(seed, r0, true);
        const float r_b = (is_outer ? (0.000185f + 0.00046f * full_beard_01 * (0.75f + 0.35f * chin_zone))
                                    : ((is_trimmed_beard ? 0.000120f : 0.000078f) + 0.00018f * full_beard_01)) * shaft_scale * h_scale;
        emit_tapered_strand_tube(
            beard_mesh, spine, r_b, 1.15f + 0.25f * full_beard_01, b_mat, 4u, 4u, 1.0f,
            0.36f, is_outer ? 0.72f : 0.54f, rand_signed(seed + 6u) * 0.09f);
        ++res.beard_strands;
      }
    }

    res.total_vertices_added += beard_mesh.positions.size() / 3u;
    res.total_triangles_added += beard_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(beard_mesh));
  }
}

void HairBuildState::build_vellus_layer() {
  // ============================================================================================
  // 5. `Hair_FacialVellus` -- Stage 4.12 Translucent 20-35 um Facial Peach-Fuzz Downy Rim Halo!
  //    Anchored strictly to cheeks, mandibular border, lateral nose bridge, preauricular temples
  //    & auricular helix rim; rendered in Pass 2T with Chiang grazing-rim TT forward scattering!
  // ============================================================================================
  if (opt.include_vellus_peach_fuzz && !opt.preserve_morph_topology) {
    const BodyHairGeometryParams body_p = resolve_body_hair_params(genome, genotype, gp);
    const ScalpMacroHygieneParams hygiene_v = resolve_scalp_hygiene_params(genome, genotype, gp);
    const float vel_pilo = clamp01(std::max(hygiene_v.piloerection_01, body_p.vellus.piloerection_01));
    const float vel_dens_mul = clampf(body_p.vellus.facial_density_scale, 0.0f, 2.0f);
    if (vel_dens_mul <= 0.01f) return;
    const float vel_len_mul = clampf(body_p.vellus.facial_length_scale, 0.30f, 2.0f);

    ProceduralBoneMesh vellus{};
    vellus.fma_id = "FMA70752";
    vellus.name = "Hair_FacialVellus";
    vellus.material = BoneMaterialKind::HairVellusPeachFuzz;
    vellus.hounsfield_units = 25.0f;

    const V3 eye_l_r = live_eye_l;
    const V3 eye_r_r = live_eye_r;
    const V3 mouth_r = live_mouth_ctr;
    const V3 nose_r = live_nose_tip;

    // Precompute inner endocranial core of `Head` so ZERO vellus hairs ever spawn on mouth-bag, nostril-interior, or ear-canal vertices!
    bool has_skull_core = false;
    V3 sk_hc{};
    float sk_rx = 0.05f, sk_ry = 0.05f, sk_rz = 0.05f;
    for (const auto& sp : skel.parts) {
      if (sp.name != "Head" || sp.positions.empty()) continue;
      V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
      for (size_t i = 0; i + 2u < sp.positions.size(); i += 3u) {
        hmn.x = std::min(hmn.x, sp.positions[i]);      hmx.x = std::max(hmx.x, sp.positions[i]);
        hmn.y = std::min(hmn.y, sp.positions[i + 1u]); hmx.y = std::max(hmx.y, sp.positions[i + 1u]);
        hmn.z = std::min(hmn.z, sp.positions[i + 2u]); hmx.z = std::max(hmx.z, sp.positions[i + 2u]);
      }
      sk_hc = (hmn + hmx) * 0.5f;
      sk_rx = std::max(0.045f, 0.40f * (hmx.x - hmn.x));
      sk_ry = std::max(0.045f, 0.40f * (hmx.y - hmn.y));
      sk_rz = std::max(0.045f, 0.40f * (hmx.z - hmn.z));
      has_skull_core = true;
      break;
    }


    const bool young_fair_f = (!is_male && age_f < 48.0f && gp.effective_eumelanin_01 < 0.14f);

    std::vector<uint32_t> vellus_verts;
    vellus_verts.reserve(3200u);
    for (size_t i = 0; i < nv; ++i) {
      const V3& p = f_pos[i];
      // Strictly exterior outward-facing skin ONLY (excludes inner mouth bag, nostril lumen & ear canal!)
      if (dot3(f_nrm[i], norm3(p - head_c)) < 0.28f) continue;
      if (has_skull_core) {
        const float ex = (p.x - sk_hc.x) / sk_rx;
        const float ey = (p.y - sk_hc.y) / sk_ry;
        const float ez = (p.z - sk_hc.z) / sk_rz;
        if (ex * ex + ey * ey + ez * ez < 1.05f) continue;
      }
      // Exclude scalp, brows, lashes & heavy male beard zone
      if (atlas->follicles[i * 4u] > 115u || atlas->follicles[i * 4u + 1u] > 85u || atlas->follicles[i * 4u + 2u] > 60u) {
        continue;
      }
      if (is_male && groom > 0.30f && atlas->follicles[i * 4u + 3u] > 105u) continue;
      // Restrict 3D facial vellus strictly to outer lateral temple/cheek/jaw/ear & grazing lower-jawline rim
      // (strictly excludes front-facing medial cheek/nose skin via `f_nrm.z < 0.72` -> ZERO front dots, pure backlit glow!)
      if (p.y > eye_l_r.y + 0.036f * h_scale || p.y < mouth_r.y - 0.058f * h_scale) continue;
      if (p.z < head_c.z - 0.025f * h_scale) continue;
      // Keep central chin and inferior submental silhouette clean on young fair females (zero dark chin-edge overhang dots).
      if (young_fair_f && p.y < mouth_r.y - 0.015f * h_scale &&
          (std::fabs(p.x) < 0.046f * h_scale || f_nrm[i].y < -0.26f)) {
        continue;
      }
      const bool jaw_rim_v = (p.y < mouth_r.y - 0.018f * h_scale &&
                              std::fabs(p.x) > (young_fair_f ? 0.046f : 0.022f) * h_scale &&
                              f_nrm[i].z < 0.72f);
      // Smooth grazing cheekbone backlit rim fuzz (`ax > 38 mm`, normal angled away from front camera) without front dots!
      const bool cheek_rim_v = (p.y >= mouth_r.y - 0.014f * h_scale && p.y <= eye_l_r.y + 0.006f * h_scale &&
                                std::fabs(p.x) > 0.038f * h_scale && f_nrm[i].z < 0.68f);
      if (std::fabs(p.x) < 0.048f * h_scale && !jaw_rim_v && !cheek_rim_v) continue;
      // Strict orbital/eyelid exclusion (zero vellus poking near cornea or lids!)
      if (len3(p - eye_l_r) < 0.026f * h_scale || len3(p - eye_r_r) < 0.026f * h_scale) continue;
      // Strict vermilion lip & nostril exclusion
      const float mlx = p.x / (0.036f * h_scale);
      const float mly = (p.y - mouth_r.y) / (0.015f * h_scale);
      if (p.z > mouth_r.z - 0.022f * h_scale && (mlx * mlx + mly * mly) < 1.0f) continue;
      if (std::fabs(p.x) < 0.018f * h_scale && p.y < nose_r.y + 0.002f * h_scale && p.y > mouth_r.y + 0.008f * h_scale &&
          p.z > nose_r.z - 0.022f * h_scale) {
        continue;
      }
      // Keep anterior-facing central chin clean while permitting fine grazing peach fuzz on non-fair/male chin rims.
      if (std::fabs(p.x) < 0.036f * h_scale && p.y < mouth_r.y - 0.012f * h_scale &&
          f_nrm[i].y > -0.22f && f_nrm[i].z > 0.62f) {
        continue;
      }
      vellus_verts.push_back(static_cast<uint32_t>(i));
    }

    if (!vellus_verts.empty()) {
      const size_t n_vel = static_cast<size_t>(std::clamp(2400.0f * dens_sc * vel_dens_mul, 120.0f, 4200.0f));
      std::vector<V3> vspine;
      const uint8_t m_vel = static_cast<uint8_t>(BoneMaterialKind::HairVellusPeachFuzz);
      for (size_t vi_i = 0; vi_i < n_vel; ++vi_i) {
        const uint32_t vi = vellus_verts[(vi_i * 2654435761u) % vellus_verts.size()];
        const uint32_t seed = 0x7E11u + static_cast<uint32_t>(vi_i * 2246822519u);
        const V3 rn = f_nrm[vi];
        const V3 jit_u = norm3(cross3(rn, (std::fabs(rn.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f}));
        const V3 jit_v = norm3(cross3(rn, jit_u));
        const V3 r0 = f_pos[vi] + jit_u * (rand_signed(seed + 1u) * 0.0020f * h_scale) +
                      jit_v * (rand_signed(seed + 2u) * 0.0020f * h_scale) + rn * (0.00008f * h_scale);

        // Downy facial grain sweeps softly infero-posteriorly along cheeks/jaw & gently outward along ear rim!
        const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
        const bool is_ear = (std::fabs(r0.x) > 0.068f * h_scale && r0.z < head_c.z + 0.030f * h_scale);
        const bool is_jaw_low = (r0.y < mouth_r.y - 0.012f * h_scale && !is_ear);
        if (young_fair_f && is_jaw_low && (hash_u32(seed + 9u) & 3u) != 0u) continue;
        const bool fine_jaw = young_fair_f && is_jaw_low;
        const V3 flow_raw = is_ear
                                ? V3{sx * 0.45f, -0.55f, -0.40f}
                                : V3{sx * (0.28f + 0.16f * rand_signed(seed + 3u)), -0.82f, -0.35f};
        const float ger_vel_w = (age_f >= 65.0f) ? smoothstep01(65.0f, 90.0f, age_f) : 0.0f;
        const float cheek_rim_taper = smoothstep01(0.037f * h_scale, 0.056f * h_scale, std::fabs(r0.x));
        const float loft_k = (fine_jaw ? 0.08f : (is_ear ? 0.36f : (young_fair_f ? 0.16f : 0.24f))) + 0.22f * vel_pilo;
        const V3 tang = norm3(flow_raw - rn * (dot3(flow_raw, rn) * 0.72f) + rn * loft_k);
        const float len_sc = (fine_jaw ? 0.42f : (young_fair_f ? 0.78f : 1.0f)) * (0.72f + 0.28f * cheek_rim_taper);
        const float vlen = (0.00068f + 0.00065f * rand01(seed + 4u)) * (is_ear ? 1.15f : len_sc) * vel_len_mul * h_scale;
        const float lift_m = ((fine_jaw ? 0.00004f : 0.00010f) + 0.00018f * vel_pilo) * h_scale;
        const float droop_m = (fine_jaw ? 0.0f : 0.00010f * (1.0f - 0.65f * vel_pilo)) * h_scale;

        vspine.clear();
        vspine.push_back(r0);
        vspine.push_back(r0 + tang * (vlen * 0.52f) + rn * lift_m);
        vspine.push_back(r0 + tang * vlen + V3{0.0f, -droop_m, 0.0f});

        // Ultra-fine shaft AND overwrite vertex normals with parent skin outward normal `rn` so grazing
        // peach fuzz blooms softly on backlit rims without casting dark silhouette stubble dots.
        const float r_tube = (fine_jaw ? 0.000009f : (young_fair_f ? 0.000011f : 0.000015f)) * (0.85f + 0.15f * cheek_rim_taper) * h_scale;
        const float r_curv = (fine_jaw ? 0.000008f : (young_fair_f ? 0.000010f : 0.000014f)) * (0.85f + 0.15f * cheek_rim_taper) * h_scale;
        const float root_ao = clampf((young_fair_f ? (fine_jaw ? 0.72f : 0.60f) : 0.30f) + 0.24f * ger_vel_w, 0.30f, 0.84f);
        const size_t nv_before = vellus.normals.size();
        emit_tapered_strand_tube(
            vellus, vspine, r_tube, 1.05f, m_vel, 4u, 4u, 1.0f,
            root_ao, 0.98f, rand_signed(seed + 5u) * 0.04f);
        const int n_ex = fine_jaw ? 1 : 2;
        for (int vf = 0; vf < n_ex; ++vf) {
          const uint32_t vfs = seed ^ static_cast<uint32_t>((vf + 1) * 374761393u);
          const V3 r_ex = f_pos[vi] + jit_u * (rand_signed(vfs + 1u) * 0.0032f * h_scale) +
                          jit_v * (rand_signed(vfs + 2u) * 0.0032f * h_scale) + rn * (0.00006f * h_scale);
          const float vl_ex = (0.00060f + 0.00068f * rand01(vfs + 3u)) * (is_ear ? 1.0f : len_sc) * vel_len_mul * h_scale;
          std::vector<V3> ex_sp{
              r_ex,
              r_ex + tang * (vl_ex * 0.52f) + rn * lift_m,
              r_ex + tang * vl_ex + V3{0.0f, -droop_m, 0.0f},
          };
          emit_native_hair_curve(vellus, ex_sp, r_curv, m_vel, 4u, 4u, 1.0f,
                                 root_ao + 0.04f, 0.98f, rand_signed(vfs + 4u) * 0.04f);
        }
        for (size_t ni = nv_before; ni + 2u < vellus.normals.size(); ni += 3u) {
          vellus.normals[ni] = rn.x;
          vellus.normals[ni + 1u] = rn.y;
          vellus.normals[ni + 2u] = rn.z;
        }
        ++res.vellus_strands;
      }

      res.total_vertices_added += vellus.positions.size() / 3u;
      res.total_triangles_added += vellus.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(vellus));
    }
  }
}

void HairBuildState::build_pubic_axillary_layer() {
  // ============================================================================================
  // 6. Stage 4.25 Parametric Pubic, Axillary & Regional Body Hair (`Hair_PubicAxillary`,
  //    `Hair_BodyRegional`) with Live Skin Heightfield Non-Penetration & Age Involution.
  //    - Omitted strictly when `opt.preserve_morph_topology == true` (100% morph=1 safe).
  //    - ALL pubic hair synthesis is compiled strictly inside `BS_EDITION_FULL == 1` so
  //      `BS_EDITION_CENSORED` builds emit zero pubic hair vertices or curves.
  // ============================================================================================
  if (!opt.include_body_pubic_hair || opt.preserve_morph_topology) return;

  const BodyHairGeometryParams params = resolve_body_hair_params(genome, genotype, gp);
  const ScalpMacroHygieneParams hygiene = resolve_scalp_hygiene_params(genome, genotype, gp);
  const float pilo_eff = clamp01(std::max(hygiene.piloerection_01, params.vellus.piloerection_01));
  if (!params.enabled) return;

  auto find_skin_part = [&](const char* name) noexcept -> const ProceduralBoneMesh* {
    for (const auto& sp : skel.parts) {
      if (sp.name == name && !sp.positions.empty() && sp.normals.size() == sp.positions.size() && sp.indices.size() >= 3u) {
        return &sp;
      }
    }
    return nullptr;
  };
  const float hs = std::max(0.5f, h_scale);

  // --------------------------------------------------------------------------------------------
  // 6C. `Hair_ScalpMicroFlakes` (<= 0.40 mm keratin scales; clean/subtle on freshly washed Hannah)
  //     & optional histology `Skin_FollicleBulbsMacro` preview when enabled in `hygiene`.
  // --------------------------------------------------------------------------------------------
  if (atlas != nullptr && !f_pos.empty() && hygiene.emit_micro_flakes_layer) {
    const bool is_bald_style = (style == HairStylePreset::OlafBaldShaved);
    ProceduralBoneMesh flakes_mesh = follicle_macro::build_scalp_micro_flakes_mesh(
        f_pos, f_nrm, *atlas, collider, find_skin_part("Skin_IntegumentTorso"), head_c, hs, hygiene, is_bald_style, 0xDF1A2026u);
    if (!flakes_mesh.positions.empty() && !flakes_mesh.indices.empty()) {
      res.total_vertices_added += flakes_mesh.positions.size() / 3u;
      res.total_triangles_added += flakes_mesh.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(flakes_mesh));
    }
  }
  if (atlas != nullptr && !f_pos.empty() && hygiene.emit_follicle_bulb_preview) {
    std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) { return p.name == "Skin_FollicleBulbsMacro"; });
    ProceduralBoneMesh bulb_prev = follicle_macro::build_macro_follicle_bulbs_preview_mesh(
        f_pos, f_nrm, *atlas, head_c, hs, age_f, pilo_eff, hygiene.hours_since_wash);
    if (!bulb_prev.positions.empty() && !bulb_prev.indices.empty()) {
      skel.parts.push_back(std::move(bulb_prev));
    }
  }

  // Re-resolve live skin part pointers after any push_back/erase_if above (zero dangling pointers!).
  const ProceduralBoneMesh* torso_skin = find_skin_part("Skin_IntegumentTorso");
  const ProceduralBoneMesh* limbs_skin = find_skin_part("Skin_IntegumentLimbs");
  if (torso_skin == nullptr && limbs_skin == nullptr) return;
  const float inv_hs2 = 1.0f / (hs * hs);
  const float opt_dens = clampf(opt.density_scale, 0.35f, 1.50f);
  std::vector<V3> spine;
  spine.reserve(8u);

  // --------------------------------------------------------------------------------------------
  // 6A. `Hair_PubicAxillary` (FULL) / `Hair_Axillary` (CENSORED)
  // --------------------------------------------------------------------------------------------
  ProceduralBoneMesh body_hair{};
  body_hair.fma_id = "FMA70758";
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  body_hair.name = "Hair_PubicAxillary";
#else
  body_hair.name = "Hair_Axillary";
#endif
  body_hair.material = BoneMaterialKind::HairStrand;
  body_hair.hounsfield_units = 58.0f;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Pubic terminal hair synthesis: strictly FULL edition ONLY (0 vertices/curves in CENSORED).
  if (torso_skin != nullptr &&
      params.pubic.shape != PubicHairShapePreset::BareShaved &&
      params.pubic.density_01 > 0.005f &&
      params.pubic.length_mm > 0.35f) {
    const PubicFrame frame = extract_pubic_frame(*torso_skin, hs, is_male);
    PubicSkinHeightField hf{};
    hf.build(*torso_skin, frame);

    auto eval_pubic_pt = [&](const V3& p, const V3& n, float& u_out, float& v_out, PubicZoneEvaluation& prof_out) noexcept -> float {
      prof_out = PubicZoneEvaluation{};
      float cleft_keep = 1.0f;
      if (!compute_pubic_uv(frame, params.pubic, p, n, u_out, v_out, cleft_keep)) return 0.0f;
      prof_out = eval_pubic_zone_profile(params.pubic, u_out, v_out, is_male);
      prof_out.density_01 *= cleft_keep;
      prof_out.edge_feather_01 *= cleft_keep;
      return prof_out.density_01;
    };

    BodyTriSampler pubic_samp{};
    const size_t tnv = torso_skin->positions.size() / 3u;
    const size_t tnt = torso_skin->indices.size() / 3u;
    for (size_t t = 0u; t < tnt; ++t) {
      const uint32_t a = torso_skin->indices[t * 3u];
      const uint32_t b = torso_skin->indices[t * 3u + 1u];
      const uint32_t c = torso_skin->indices[t * 3u + 2u];
      if (a >= tnv || b >= tnv || c >= tnv) continue;
      const V3 pa{torso_skin->positions[a * 3u], torso_skin->positions[a * 3u + 1u], torso_skin->positions[a * 3u + 2u]};
      const V3 pb{torso_skin->positions[b * 3u], torso_skin->positions[b * 3u + 1u], torso_skin->positions[b * 3u + 2u]};
      const V3 pc{torso_skin->positions[c * 3u], torso_skin->positions[c * 3u + 1u], torso_skin->positions[c * 3u + 2u]};
      const V3 na{torso_skin->normals[a * 3u], torso_skin->normals[a * 3u + 1u], torso_skin->normals[a * 3u + 2u]};
      const V3 nb{torso_skin->normals[b * 3u], torso_skin->normals[b * 3u + 1u], torso_skin->normals[b * 3u + 2u]};
      const V3 nc{torso_skin->normals[c * 3u], torso_skin->normals[c * 3u + 1u], torso_skin->normals[c * 3u + 2u]};
      const V3 ctr = (pa + pb + pc) * (1.0f / 3.0f);
      const V3 ntr = norm3(na + nb + nc);
      float u_tmp = 0.0f;
      float v_tmp = 0.0f;
      PubicZoneEvaluation p_tmp{};
      const float wc = eval_pubic_pt(ctr, ntr, u_tmp, v_tmp, p_tmp);
      const float wa = eval_pubic_pt(pa, na, u_tmp, v_tmp, p_tmp);
      const float wb = eval_pubic_pt(pb, nb, u_tmp, v_tmp, p_tmp);
      const float wd = eval_pubic_pt(pc, nc, u_tmp, v_tmp, p_tmp);
      const float tri_w = std::max(wc, 0.55f * std::max(wa, std::max(wb, wd)));
      if (tri_w > 0.008f) {
        pubic_samp.add_tri(a, b, c, *torso_skin, tri_w);
      }
    }

    if (!pubic_samp.empty()) {
      constexpr float kPeakPubicStrandsPerM2 = 185000.0f;
      const float area_norm = pubic_samp.total_area * inv_hs2;
      const size_t target_primary = static_cast<size_t>(std::clamp(
          std::lround(area_norm * kPeakPubicStrandsPerM2 * opt_dens), 0L, 1080L));
      const size_t max_tries = std::max<size_t>(target_primary * 3u, target_primary + 64u);
      const float comp_prob = clamp01((params.pubic.abundance_01 - 0.38f) / 0.62f) * 0.55f;
      size_t emitted_primary = 0u;
      size_t pubic_curve_segs = 0u;
      std::vector<V3> comp_spine;
      comp_spine.reserve(8u);

      for (size_t attempt = 0u; attempt < max_tries && emitted_primary < target_primary; ++attempt) {
        const uint32_t seed = 0x5B01u + static_cast<uint32_t>(attempt * 2246822519u);
        const BodyTriSample smp = pubic_samp.sample(
            seed, *torso_skin, static_cast<uint8_t>(RigJointId::PelvisRoot));
        float u_lat = 0.0f;
        float v_vert = 0.0f;
        PubicZoneEvaluation zprof{};
        const float zone_d = eval_pubic_pt(smp.pos, smp.nrm, u_lat, v_vert, zprof);
        const float accept_p = clamp01(zone_d / std::max(0.01f, smp.tri_weight));
        if (zone_d <= 0.004f || rand01(seed + 31u) > accept_p) continue;

        const CoiledStrandOutput info = build_coiled_terminal_strand(
            smp, frame, hf, params.pubic, u_lat, v_vert, zone_d, seed + 41u, spine, zprof.edge_feather_01, pilo_eff);
        const size_t segs = (spine.size() >= 2u) ? (spine.size() - 1u) : 0u;
        if (segs == 0u || pubic_curve_segs + segs > kMaxPubicCurveSegments) break;

        emit_tapered_strand_tube(
            body_hair, spine, info.base_radius_m, info.width_aspect, info.mat_u8,
            smp.joint_a, smp.joint_b, smp.joint_wa,
            info.root_ao, info.tip_ao, rand_signed(seed + 53u) * 0.08f, true);
        pubic_curve_segs += segs;
        if (info.mat_u8 == static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)) {
          ++res.gray_strands;
        }
        ++emitted_primary;

        // Multi-hair follicular unit companion curl inside dense core (feathered perimeter stays single-hair fine!).
        if (zprof.edge_feather_01 > 0.32f && comp_prob > 0.02f && rand01(seed + 67u) < comp_prob &&
            pubic_curve_segs + segs <= kMaxPubicCurveSegments) {
          BodyTriSample smp_c = smp;
          const V3 c_ref = (std::fabs(smp.nrm.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
          const V3 c_u = norm3(cross3(smp.nrm, c_ref));
          const V3 c_v = norm3(cross3(smp.nrm, c_u));
          smp_c.pos = hf.project_outside(
              smp.pos + c_u * (rand_signed(seed + 71u) * 0.0011f * hs) +
              c_v * (rand_signed(seed + 73u) * 0.0011f * hs),
              smp.pos, smp.nrm, 0.00010f * hs, hs);
          const CoiledStrandOutput info_c = build_coiled_terminal_strand(
              smp_c, frame, hf, params.pubic, u_lat, v_vert, zone_d, seed + 79u, comp_spine,
              zprof.edge_feather_01, pilo_eff);
          const size_t c_segs = (comp_spine.size() >= 2u) ? (comp_spine.size() - 1u) : 0u;
          if (c_segs > 0u && pubic_curve_segs + c_segs <= kMaxPubicCurveSegments) {
            emit_native_hair_curve(
                body_hair, comp_spine, info_c.base_radius_m * 0.92f, info_c.mat_u8,
                smp.joint_a, smp.joint_b, smp.joint_wa,
                info_c.root_ao, info_c.tip_ao, rand_signed(seed + 83u) * 0.08f);
            pubic_curve_segs += c_segs;
            if (info_c.mat_u8 == static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)) {
              ++res.gray_strands;
            }
          }
        }
      }
    }
  }
#endif  // defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

  // Axillary hair synthesis (active in both FULL and CENSORED builds when axillary density > 0).
  if (torso_skin != nullptr && params.axillary.density_01 > 0.005f && params.axillary.length_mm > 0.5f) {
    BodyTriSampler ax_samp{};
    const size_t tnv = torso_skin->positions.size() / 3u;
    const size_t tnt = torso_skin->indices.size() / 3u;
    for (size_t t = 0u; t < tnt; ++t) {
      const uint32_t a = torso_skin->indices[t * 3u];
      const uint32_t b = torso_skin->indices[t * 3u + 1u];
      const uint32_t c = torso_skin->indices[t * 3u + 2u];
      if (a >= tnv || b >= tnv || c >= tnv) continue;
      const V3 pa{torso_skin->positions[a * 3u], torso_skin->positions[a * 3u + 1u], torso_skin->positions[a * 3u + 2u]};
      const V3 pb{torso_skin->positions[b * 3u], torso_skin->positions[b * 3u + 1u], torso_skin->positions[b * 3u + 2u]};
      const V3 pc{torso_skin->positions[c * 3u], torso_skin->positions[c * 3u + 1u], torso_skin->positions[c * 3u + 2u]};
      const V3 na{torso_skin->normals[a * 3u], torso_skin->normals[a * 3u + 1u], torso_skin->normals[a * 3u + 2u]};
      const V3 nb{torso_skin->normals[b * 3u], torso_skin->normals[b * 3u + 1u], torso_skin->normals[b * 3u + 2u]};
      const V3 nc{torso_skin->normals[c * 3u], torso_skin->normals[c * 3u + 1u], torso_skin->normals[c * 3u + 2u]};
      const float w = eval_axillary_density(params, (pa + pb + pc) * (1.0f / 3.0f), norm3(na + nb + nc), hs, is_male);
      if (w > 0.01f) ax_samp.add_tri(a, b, c, *torso_skin, w);
    }
    if (!ax_samp.empty()) {
      const float ax_area = ax_samp.total_area * inv_hs2;
      const size_t target_ax = static_cast<size_t>(std::clamp(std::lround(ax_area * 125000.0f * opt_dens), 0L, 360L));
      const size_t max_ax_tries = target_ax * 3u + 24u;
      size_t emitted_ax = 0u;
      size_t ax_curve_segs = 0u;
      for (size_t attempt = 0u; attempt < max_ax_tries && emitted_ax < target_ax; ++attempt) {
        const uint32_t seed = 0x5A11u + static_cast<uint32_t>(attempt * 3266489917u);
        const BodyTriSample smp = ax_samp.sample(seed, *torso_skin, static_cast<uint8_t>(RigJointId::Thorax));
        const float w_pos = eval_axillary_density(params, smp.pos, smp.nrm, hs, is_male);
        if (w_pos <= 0.005f || rand01(seed + 29u) > clamp01(w_pos / std::max(0.01f, smp.tri_weight))) continue;
        float ax_r = 0.0f;
        float ax_rao = 0.25f;
        float ax_tao = 0.54f;
        uint8_t ax_mat = static_cast<uint8_t>(BoneMaterialKind::HairStrand);
        build_axillary_tuft_strand(smp, params.axillary, hs, seed + 37u, spine, ax_r, ax_rao, ax_tao, ax_mat, pilo_eff);
        const size_t segs = (spine.size() >= 2u) ? (spine.size() - 1u) : 0u;
        if (segs == 0u || ax_curve_segs + segs > kMaxAxillaryCurveSegments) break;
        emit_tapered_strand_tube(
            body_hair, spine, ax_r, 1.15f, ax_mat,
            smp.joint_a, smp.joint_b, smp.joint_wa,
            ax_rao, ax_tao, rand_signed(seed + 43u) * 0.07f, true);
        ax_curve_segs += segs;
        if (ax_mat == static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)) ++res.gray_strands;
        ++emitted_ax;
      }
    }
  }

  if (!body_hair.positions.empty() || !body_hair.hair_curves.empty()) {
    res.total_vertices_added += body_hair.positions.size() / 3u;
    res.total_triangles_added += body_hair.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(body_hair));
  }

  // Re-resolve pointers cleanly after `skel.parts.push_back(body_hair)` reallocation safety.
  torso_skin = find_skin_part("Skin_IntegumentTorso");
  limbs_skin = find_skin_part("Skin_IntegumentLimbs");
  const ProceduralBoneMesh* hands_skin = find_skin_part("Skin_Hands");

  // --------------------------------------------------------------------------------------------
  // 6B. `Hair_BodyRegional` -- Parametric Chest/Abdomen, Back/Lumbar, Forearms/Hands,
  //     Lower Legs/Thighs & Optional Translucent Body Vellus Sheen (Non-Genital, Full & Censored)
  // --------------------------------------------------------------------------------------------
  ProceduralBoneMesh reg_hair{};
  reg_hair.fma_id = "FMA70752";
  reg_hair.name = "Hair_BodyRegional";
  reg_hair.material = BoneMaterialKind::HairStrand;
  reg_hair.hounsfield_units = 52.0f;
  size_t reg_curve_segs = 0u;

  auto emit_regional_zone = [&](const ProceduralBoneMesh* skin_src,
                                BodyHairRegion region,
                                const RegionalHairZoneParams& zp,
                                float peak_per_m2,
                                size_t max_zone_strands,
                                uint8_t fallback_joint,
                                uint32_t seed_salt) {
    if (skin_src == nullptr || zp.density_01 <= 0.005f || zp.length_mm <= 0.5f) return;
    if (reg_curve_segs >= kMaxRegionalCurveSegments) return;
    BodyTriSampler samp{};
    const size_t snv = skin_src->positions.size() / 3u;
    const size_t snt = skin_src->indices.size() / 3u;
    const bool has_j = (skin_src->vertex_joint_id.size() == snv);
    for (size_t t = 0u; t < snt; ++t) {
      const uint32_t a = skin_src->indices[t * 3u];
      const uint32_t b = skin_src->indices[t * 3u + 1u];
      const uint32_t c = skin_src->indices[t * 3u + 2u];
      if (a >= snv || b >= snv || c >= snv) continue;
      const V3 pa{skin_src->positions[a * 3u], skin_src->positions[a * 3u + 1u], skin_src->positions[a * 3u + 2u]};
      const V3 pb{skin_src->positions[b * 3u], skin_src->positions[b * 3u + 1u], skin_src->positions[b * 3u + 2u]};
      const V3 pc{skin_src->positions[c * 3u], skin_src->positions[c * 3u + 1u], skin_src->positions[c * 3u + 2u]};
      const V3 na{skin_src->normals[a * 3u], skin_src->normals[a * 3u + 1u], skin_src->normals[a * 3u + 2u]};
      const V3 nb{skin_src->normals[b * 3u], skin_src->normals[b * 3u + 1u], skin_src->normals[b * 3u + 2u]};
      const V3 nc{skin_src->normals[c * 3u], skin_src->normals[c * 3u + 1u], skin_src->normals[c * 3u + 2u]};
      const uint8_t jid = has_j ? skin_src->vertex_joint_id[a] : 0u;
      const float w = eval_regional_body_hair_scale(
          params, region, (pa + pb + pc) * (1.0f / 3.0f), norm3(na + nb + nc), jid, hs, is_male);
      if (w > 0.015f) samp.add_tri(a, b, c, *skin_src, w);
    }
    if (samp.empty()) return;
    const float area_norm = samp.total_area * inv_hs2;
    const size_t target_n = static_cast<size_t>(std::clamp(
        std::lround(area_norm * peak_per_m2 * opt_dens), 0L, static_cast<long>(max_zone_strands)));
    const size_t max_tries = target_n * 2u + 24u;
    size_t emitted = 0u;
    for (size_t attempt = 0u; attempt < max_tries && emitted < target_n; ++attempt) {
      const uint32_t seed = seed_salt + static_cast<uint32_t>(attempt * 2654435761u);
      const BodyTriSample smp = samp.sample(seed, *skin_src, fallback_joint);
      const uint8_t eval_j = has_j ? smp.joint_a : 0u;
      const float w_pos = eval_regional_body_hair_scale(params, region, smp.pos, smp.nrm, eval_j, hs, is_male);
      if (w_pos <= 0.01f || rand01(seed + 29u) > clamp01(w_pos / std::max(0.015f, smp.tri_weight))) continue;
      float rr = 0.0f;
      float rao = 0.28f;
      float tao = 0.56f;
      uint8_t rmat = static_cast<uint8_t>(BoneMaterialKind::HairStrand);
      build_regional_body_strand(smp, region, zp, hs, seed + 37u, spine, rr, rao, tao, rmat, pilo_eff);
      const size_t segs = (spine.size() >= 2u) ? (spine.size() - 1u) : 0u;
      if (segs == 0u || reg_curve_segs + segs > kMaxRegionalCurveSegments) break;
      emit_tapered_strand_tube(
          reg_hair, spine, rr, 1.08f, rmat,
          smp.joint_a, smp.joint_b, smp.joint_wa,
          rao, tao, rand_signed(seed + 41u) * 0.07f, true);
      reg_curve_segs += segs;
      if (rmat == static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)) ++res.gray_strands;
      ++emitted;
    }
  };

  emit_regional_zone(torso_skin, BodyHairRegion::ChestAbdomen, params.chest_abdomen, 14000.0f, 380u,
                     static_cast<uint8_t>(RigJointId::Thorax), 0x6101u);
  emit_regional_zone(torso_skin, BodyHairRegion::BackLumbar, params.back_lumbar, 12000.0f, 320u,
                     static_cast<uint8_t>(RigJointId::Thorax), 0x6201u);
  emit_regional_zone(limbs_skin, BodyHairRegion::ForearmsHands, params.forearms_hands, 18000.0f, 420u,
                     static_cast<uint8_t>(RigJointId::ForearmL), 0x6301u);
  emit_regional_zone(hands_skin, BodyHairRegion::ForearmsHands, params.forearms_hands, 12000.0f, 120u,
                     static_cast<uint8_t>(RigJointId::HandL), 0x6381u);
  emit_regional_zone(limbs_skin, BodyHairRegion::LowerLegsThighs, params.lower_legs_thighs, 14000.0f, 520u,
                     static_cast<uint8_t>(RigJointId::LowerLegL), 0x6401u);

  // Fine translucent body vellus peach-fuzz sheen on forearms, lower back, abdomen & shoulder rims
  // (pure native HairVellusPeachFuzz curves -> backlit sunlit glow with zero shadows & zero skin clutter!).
  if (params.vellus.body_vellus_density_01 > 0.01f) {
    const float bv_d = clamp01(params.vellus.body_vellus_density_01);
    const uint8_t m_bvel = static_cast<uint8_t>(BoneMaterialKind::HairVellusPeachFuzz);
    const float ger_bv = (age_f >= 65.0f) ? smoothstep01(65.0f, 90.0f, age_f) : 0.0f;
    const float bv_el_rad = (16.0f + 48.0f * pilo_eff) * (kPi / 180.0f);
    const float bv_cos = std::cos(bv_el_rad);
    const float bv_sin = std::sin(bv_el_rad);
    size_t bvel_segs = 0u;
    const ProceduralBoneMesh* sources[2] = {torso_skin, limbs_skin};
    for (int si = 0; si < 2; ++si) {
      const ProceduralBoneMesh* src = sources[si];
      if (src == nullptr || bvel_segs >= kMaxBodyVellusCurveSegments) continue;
      BodyTriSampler vsamp{};
      const size_t snv = src->positions.size() / 3u;
      const size_t snt = src->indices.size() / 3u;
      const bool has_j = (src->vertex_joint_id.size() == snv);
      for (size_t t = 0u; t < snt; ++t) {
        const uint32_t a = src->indices[t * 3u];
        const uint32_t b = src->indices[t * 3u + 1u];
        const uint32_t c = src->indices[t * 3u + 2u];
        if (a >= snv || b >= snv || c >= snv) continue;
        const V3 ctr{
            (src->positions[a * 3u] + src->positions[b * 3u] + src->positions[c * 3u]) * (1.0f / 3.0f),
            (src->positions[a * 3u + 1u] + src->positions[b * 3u + 1u] + src->positions[c * 3u + 1u]) * (1.0f / 3.0f),
            (src->positions[a * 3u + 2u] + src->positions[b * 3u + 2u] + src->positions[c * 3u + 2u]) * (1.0f / 3.0f),
        };
        const V3 ntr = norm3({
            src->normals[a * 3u] + src->normals[b * 3u] + src->normals[c * 3u],
            src->normals[a * 3u + 1u] + src->normals[b * 3u + 1u] + src->normals[c * 3u + 1u],
            src->normals[a * 3u + 2u] + src->normals[b * 3u + 2u] + src->normals[c * 3u + 2u],
        });
        const uint8_t jid = has_j ? src->vertex_joint_id[a] : 0u;
        V3 flow_tmp{};
        const float w_bv = eval_body_vellus_zone(params.vellus, ctr, ntr, jid, hs, flow_tmp);
        if (w_bv > 0.04f) vsamp.add_tri(a, b, c, *src, w_bv);
      }
      if (vsamp.empty()) continue;
      const size_t n_bv = static_cast<size_t>(std::clamp(std::lround(540.0f * bv_d * opt_dens), 0L, 560L));
      for (size_t vi_i = 0u; vi_i < n_bv && bvel_segs + 2u <= kMaxBodyVellusCurveSegments; ++vi_i) {
        const uint32_t seed = 0x6F01u + static_cast<uint32_t>((static_cast<size_t>(si) * 1024u + vi_i) * 2246822519u);
        const BodyTriSample smp = vsamp.sample(seed, *src, static_cast<uint8_t>(RigJointId::Thorax));
        const V3 rn = norm3(smp.nrm);
        V3 zflow{0.0f, -1.0f, 0.0f};
        const float w_pos = eval_body_vellus_zone(params.vellus, smp.pos, rn, has_j ? smp.joint_a : 0u, hs, zflow);
        if (w_pos <= 0.03f) continue;
        const V3 r0 = smp.pos + rn * (0.00007f * hs);
        V3 raw_tf = zflow + V3{rand_signed(seed + 1u) * 0.16f, rand_signed(seed + 2u) * 0.10f, rand_signed(seed + 5u) * 0.14f};
        V3 t_proj = raw_tf - rn * dot3(raw_tf, rn);
        if (len3(t_proj) < 1e-4f) t_proj = V3{0.0f, -1.0f, 0.0f};
        const V3 tf = norm3(t_proj);
        const float vl = (0.0015f + 0.0021f * rand01(seed + 3u)) * (0.75f + 0.25f * w_pos) * hs;
        spine.clear();
        spine.push_back(r0);
        spine.push_back(r0 + tf * (vl * bv_cos * 0.52f) + rn * (vl * bv_sin * 0.58f + 0.00010f * hs));
        spine.push_back(r0 + tf * (vl * bv_cos) + rn * (vl * bv_sin * (0.72f + 0.28f * pilo_eff) + 0.00005f * hs));
        const float bv_rad = (0.000011f + 0.000004f * rand01(seed + 6u)) * hs;
        const float bv_rao = clampf(0.62f + 0.16f * ger_bv, 0.56f, 0.86f);
        emit_native_hair_curve(
            reg_hair, spine, bv_rad, m_bvel,
            smp.joint_a, smp.joint_b, smp.joint_wa,
            bv_rao, 0.96f, rand_signed(seed + 4u) * 0.05f);
        bvel_segs += 2u;
      }
    }
  }

  if (!reg_hair.positions.empty() || !reg_hair.hair_curves.empty()) {
    res.total_vertices_added += reg_hair.positions.size() / 3u;
    res.total_triangles_added += reg_hair.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(reg_hair));
  }
}

}  // namespace bs::anatomy::hair_detail
