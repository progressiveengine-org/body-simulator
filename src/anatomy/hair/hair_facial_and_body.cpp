// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 3/4 `Hair_Eyebrows`, `Hair_Eyelashes`, `Hair_FacialBeard`, `Hair_FacialVellus`
 * and `Hair_PubicAxillary` follicle-anchored, FACS-driven strand layers.
 */
#include "anatomy/hair/hair_build_state.h"

namespace bs::anatomy::hair_detail {

void HairBuildState::build_eyebrows_layer() {
  // ============================================================================================
  // 2. `Hair_Eyebrows` — Bilateral Directional Superciliary Arches (Respects Maxim Eyebrow Scar!)
  // ============================================================================================
  if (opt.include_eyebrows) {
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
    // Phase H14 / K1 / L1 1:1 REF Eyebrow Arch
    auto eval_brow_arch_y = [&](float tb, float sx_b) noexcept -> float {
      if (is_lukas_brows) {
        const float flat_arch = 0.0014f * std::sin(std::pow(tb, 1.18f) * kPi * 0.88f) - 0.00045f * tb * tb;
        return eye_y_ref + (0.0146f + flat_arch) * hs;
      }
      if (is_male) {
        const float ac = 0.0020f * std::sin(std::pow(tb, 1.15f) * kPi * 0.90f) - 0.0014f * tb * tb -
                         0.0005f * (1.0f - tb) * (1.0f - tb);
        return eye_y_ref + (0.0116f + ac) * hs;
      }
      if (is_kira_brows) {
        // Phase K31 Exact 50% Pupil-Locked Kira Curved Arch (`Kira_Lukas_Sabine_v237_pupil_locked_overlay.png`!)
        const float k_base = (sx_b >= 0.0f) ? 0.0138f : 0.0134f;
        const float k_arch = ((sx_b >= 0.0f) ? 0.0066f : 0.0060f) *
                             std::sin(std::pow(tb, 1.18f) * kPi * 0.90f);
        const float k_tail = -0.0022f * smoothstep01(0.62f, 1.0f, tb);
        return eye_y_ref + (k_base + k_arch + k_tail) * hs;
      }
      if (is_hannah_brows) {
        // Phase H67/H73 Exact Pupil-Locked REF Eyebrow Arch (gentle +0.9 mm lift harmonizing Front 2K & Side 8K!)
        const float arch_peak = 0.0058f * std::sin(std::pow(tb, 1.19f) * kPi * 0.92f);
        const float tail_drop = -0.0011f * smoothstep01(0.67f, 1.0f, tb);
        const float asym = ((sx_b >= 0.0f) ? 0.00038f : -0.00028f) * std::sin(tb * kPi);
        return eye_y_ref + (0.0144f + arch_peak + tail_drop + asym) * hs;
      }
      const float peak_env = std::sin(std::pow(tb, 1.38f) * kPi * 0.94f);
      const float ac = 0.0060f * peak_env + 0.0014f * tb - 0.0010f * (1.0f - tb) * (1.0f - tb);
      return eye_y_ref + (0.0117f + ac) * hs;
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
        const float half_h = (is_male ? 0.0058f : 0.0054f) * (1.0f - (is_male ? 0.54f : 0.58f) * t_b * t_b) * hs;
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
    // Phase H56/K26 Natural Brows: Lush natural ash-blonde Hannah (`6200`) vs rich espresso Kira (`8600`)!
    const size_t n_brows = static_cast<size_t>(std::max(
        280.0f, (opt.preserve_morph_topology ? 480.0f
                                             : (is_lukas_brows ? 5800.0f
                                                               : (is_male ? 5200.0f : (is_hannah_brows ? 6600.0f : (is_kira_brows ? 8600.0f : 7200.0f))))) * dens_sc));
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
        const float half_h = is_lukas_brows
                                 ? (0.0052f * (1.0f - 0.56f * ax_01 * ax_01) * hs)
                                 : ((is_male ? 0.0044f : (is_kira_brows ? 0.0044f : (is_hannah_brows ? 0.0047f : 0.0040f))) *
                                    (0.92f + 0.12f * std::sin(ax_01 * kPi * 0.75f)) *
                                    (1.0f - (is_male ? 0.64f : (is_kira_brows ? 0.68f : (is_hannah_brows ? 0.66f : 0.72f))) * ax_01 * ax_01) * hs);
        const float dy_b = std::fabs(r0.y - arch_y);
        if (!opt.preserve_morph_topology) {
          const float v_norm = dy_b / std::max(0.0010f * h_scale, half_h * 1.12f);
          const float v_edge = (v_norm < 1.18f) ? std::exp(-v_norm * v_norm * (is_lukas_brows ? 1.55f : (is_male ? 1.65f : 2.15f))) : 0.0f;
          const float med_fade = (is_lukas_brows ? 0.38f : (is_male ? 0.05f : (is_kira_brows ? 0.24f : (is_hannah_brows ? 0.30f : 0.22f)))) +
                                 (is_lukas_brows ? 0.78f : (is_male ? 0.95f : (is_kira_brows ? 0.76f : (is_hannah_brows ? 0.70f : 0.78f)))) *
                                     smoothstep01(0.0f, is_lukas_brows ? 0.22f : (is_male ? 0.38f : (is_kira_brows ? 0.28f : 0.30f)), ax_01);
          const float tail_fade = (1.0f - (is_lukas_brows ? 0.52f : (is_male ? 0.56f : (is_kira_brows ? 0.66f : (is_hannah_brows ? 0.62f : 0.74f)))) *
                                              smoothstep01(is_lukas_brows ? 0.72f : (is_male ? 0.68f : (is_kira_brows ? 0.54f : 0.50f)), 1.0f, ax_01)) *
                                  (1.0f - 0.78f * ger_thin * smoothstep01(0.44f, 0.90f, ax_01)) *
                                  (1.0f - 0.32f * ger_thin);
          if (rand01(seed + 13u) > v_edge * med_fade * tail_fade * (is_lukas_brows ? 1.38f : (is_male ? 1.18f : 1.05f))) continue;
        }

        // Natural follicle gap across Maxim Walter's healed diagonal left eyebrow scar (`x ~ +0.030`)!
        if (scar_lv > 0.15f && r0.x > 0.024f * h_scale && r0.x < 0.035f * h_scale) {
          const float scar_d = std::fabs((r0.x - 0.0295f * h_scale) * 0.78f + (r0.y - (head_c.y + 0.022f * h_scale)) * 0.62f);
          if (scar_d < 0.0024f * scar_lv * h_scale) continue;
        }

        // Phase H19/K6 True Anatomical Curved Herringbone Eyebrow Flow (`eyebrow_original_crop_2k.png` & Kira `face 16:9`!):
        // Delicate upright feathered medial head -> converging upper/lower herringbone spine -> sleek tapered tail!
        const float v_rel = clampf((r0.y - arch_y) / std::max(0.0012f * h_scale, half_h), -1.0f, 1.0f);
        float x_ang = sx * 0.92f;
        float y_ang = 0.0f;
        if (ax_01 < 0.24f) {
          const float u_m = ax_01 / 0.24f;
          x_ang = sx * ((is_male ? 0.44f : 0.22f) + (is_male ? 0.50f : 0.70f) * u_m);
          y_ang = (is_male ? 0.76f : 0.96f) - (is_male ? 0.52f : 0.56f) * u_m - 0.14f * v_rel;
        } else if (ax_01 < 0.68f) {
          const float u_b = (ax_01 - 0.24f) / 0.44f;
          y_ang = ((is_male ? 0.24f : 0.34f) - 0.44f * u_b) - (is_male ? 0.46f : 0.58f) * v_rel;
        } else {
          const float u_t = (ax_01 - 0.68f) / 0.32f;
          y_ang = (is_hannah_brows ? -0.14f : -0.20f) - (is_male ? 0.32f : (is_hannah_brows ? 0.34f : 0.42f)) * u_t - 0.20f * v_rel;
        }
        const V3 raw_dir{x_ang + rand_signed(seed + 19u) * 0.14f, y_ang + rand_signed(seed + 3u) * 0.24f, -0.22f * ax_01};
        const V3 tang_dir = norm3(raw_dir - rn * dot3(raw_dir, rn) + rn * (is_male ? 0.026f : 0.022f));
        const V3 curve_drop = norm3(V3{sx * 0.32f, -0.82f - 0.16f * v_rel, -0.18f});

        const float b_len = (is_lukas_brows ? 0.0078f : (is_male ? 0.0086f : (is_kira_brows ? 0.0098f : (is_hannah_brows ? 0.0102f : 0.0092f)))) * (0.74f + 0.42f * rand01(seed + 4u)) *
                            (1.0f - 0.28f * ax_01) * (1.0f - 0.24f * ger_thin) * h_scale;
        spine.clear();
        for (int k = 0; k <= 4; ++k) {
          const float u = static_cast<float>(k) / 4.0f;
          const float bend = (0.14f + 0.14f * smoothstep01(0.18f, 0.78f, ax_01)) * b_len * u * u;
          const V3 q = r0 + tang_dir * (b_len * u) + curve_drop * bend +
                       rn * ((is_male ? 0.00028f : 0.00038f) * std::sin(u * kPi) * h_scale);
          spine.push_back(q);
        }
        const uint8_t b_mat = pick_strand_mat(seed, r0, false);
        const float med_fine = 0.82f + 0.18f * smoothstep01(0.0f, 0.28f, ax_01);
        const float tail_fine = 1.0f - (is_hannah_brows ? 0.26f : (is_kira_brows ? 0.16f : 0.18f)) * smoothstep01(0.55f, 1.0f, ax_01);
        const float r_brow = (is_lukas_brows ? 0.000102f : (is_male ? 0.000112f : (is_kira_brows ? 0.000084f : (is_hannah_brows ? 0.000056f : 0.000078f)))) * med_fine * tail_fine * shaft_scale * h_scale;
        emit_tapered_strand_tube(
            brow_mesh, spine, r_brow, 1.06f, b_mat, 4u, 4u, 1.0f,
            is_hannah_brows ? 0.345f : 0.185f, is_hannah_brows ? 0.495f : 0.285f, rand_signed(seed + 5u) * 0.04f);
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
  // 3. `Hair_Eyelashes` — Curved Upper & Lower Palpebral Margin Lashes (Zero Cornea Clip!)
  // ============================================================================================
  if (opt.include_eyelashes) {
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
      const size_t n_l = static_cast<size_t>(std::max(
          20.0f, (opt.preserve_morph_topology ? (is_upper ? 64.0f : 28.0f)
                                              : (is_upper ? (is_male ? 132.0f : (is_kira_lashes ? 204.0f : (is_hannah_lashes ? 124.0f : 174.0f)))
                                                          : (is_male ? 36.0f : (is_kira_lashes ? 66.0f : (is_hannah_lashes ? 46.0f : 52.0f))))) * dens_sc));
      std::vector<V3> spine;
      for (size_t li = 0; li < n_l; ++li) {
        const uint32_t seed = 0xA1A5u + static_cast<uint32_t>((li + (is_upper ? 0u : 200u) + (is_left ? 0u : 400u)) * 3266489917u);
        const float u_jit = opt.preserve_morph_topology ? 0.0f : (rand_signed(seed + 11u) * 0.42f / static_cast<float>(n_l));
        const float u_pos = clamp01((static_cast<float>(li) + 0.5f) / static_cast<float>(n_l) + u_jit);
        // Natural lower lashes begin ~18% lateral to the medial punctum so inner caruncle stays cleanly open (8K Panel 4!)
        if (!is_upper && !opt.preserve_morph_topology && u_pos < 0.16f) continue;
        const float f_idx = u_pos * static_cast<float>(sm_pts.size() - 1u);
        const size_t i0 = std::min(sm_pts.size() - 1u, static_cast<size_t>(f_idx));
        const size_t i1 = std::min(sm_pts.size() - 1u, i0 + 1u);
        const float frac = f_idx - static_cast<float>(i0);
        const V3 r_base = sm_pts[i0] * (1.0f - frac) + sm_pts[i1] * frac;
        // Flush anterior cutaneous follicle root seating: embeds roots 0.08 mm inside the anterior lid edge
        // just forward of the wet waterline shelf (zero hovering air gap, zero sclera clipping!)
        const float row_y = is_upper ? (((static_cast<float>(li % 3u) - 1.0f) * 0.00014f - 0.00012f) * h_scale)
                                     : ((-0.00032f - static_cast<float>(li % 2u) * 0.00012f) * h_scale);
        const V3 r0 = r_base + V3{0.0f, row_y, (is_upper ? -0.00008f : -0.00005f) * h_scale};
        const float lat_01 = u_pos;
        const float wing_boost = is_upper ? (1.0f + (is_kira_lashes ? 0.38f : (is_hannah_lashes ? 0.34f : 0.28f)) * smoothstep01(0.56f, 0.94f, lat_01)) : 1.0f;
        // Phase H18/v254 Delicate Natural Hannah Lashes (`6.4 mm`, gentle forward curl -> uncovers pretarsal lid & crease!)
        const float len_env = (0.24f + 0.76f * std::sin(std::pow(lat_01, 0.80f) * kPi * 0.93f)) * wing_boost;
        const bool is_wispy_fill = ((li % 4u) == 1u || (li % 4u) == 3u);
        const float wisp_mul = is_wispy_fill ? 0.74f : 1.10f;
        const float l_len = (is_upper ? (is_male ? 0.0046f : (is_kira_lashes ? 0.0098f : (is_hannah_lashes ? 0.0064f : 0.0098f)))
                                      : (is_male ? 0.0028f : (is_kira_lashes ? 0.0054f : (is_hannah_lashes ? 0.0044f : 0.0054f)))) *
                            len_env * wisp_mul * (0.68f + 0.52f * rand01(seed + 1u)) * (1.0f - 0.36f * ger_thin) * h_scale;
        const float curl_y = (is_upper ? (is_kira_lashes ? 0.86f : (is_male ? 0.54f : (is_hannah_lashes ? 0.44f : 0.78f))) : -0.64f) *
                             ((is_kira_lashes ? 0.86f : 0.84f) + (is_kira_lashes ? 0.28f : 0.32f) * rand01(seed + 3u));
        // Phase H21/H35/K22 Organic Lipid-Clumped J-Curved V-Tufts (4-hair upper tufts + 3-hair natural lower micro-tufts!)
        const int cl_mod = is_upper ? 4 : 3;
        const int cl_slot = static_cast<int>(li % static_cast<size_t>(cl_mod));
        const float cl_frac = is_upper ? ((static_cast<float>(cl_slot) - 1.5f) / 1.5f)
                                       : ((static_cast<float>(cl_slot) - 1.0f) * 0.85f);
        const float cl_amp = is_upper ? -0.36f : -0.34f;
        const float clump_tip = (cl_frac * cl_amp + rand_signed(seed + 4u) * 0.05f) * sx;
        const float splay = is_upper
                                ? (sx * (-0.14f + 0.72f * lat_01 + rand_signed(seed + 2u) * 0.11f))
                                : (sx * (-0.04f + 0.76f * lat_01 + rand_signed(seed + 2u) * 0.13f));
        const float lat_z_taper = 1.0f - 0.22f * smoothstep01(0.55f, 1.0f, lat_01);
        spine.clear();
        for (int k = 0; k <= 4; ++k) {
          const float u = static_cast<float>(k) / 4.0f;
          const V3 step{
              (splay * u + clump_tip * u * u) * l_len,
              is_upper ? (curl_y * ((is_male ? 0.08f : 0.02f) * u + 0.72f * u * u) * l_len)
                       : (curl_y * (0.28f * u + 0.48f * u * u) * l_len),
              (is_upper ? (1.22f * u - 0.28f * u * u) : (1.10f * u - 0.24f * u * u)) * lat_z_taper * l_len,
          };
          spine.push_back(r0 + step);
        }
        const uint8_t lash_mat = (ger_thin > 0.20f && rand01(seed + 9u) < 0.72f * ger_thin)
                                     ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                                     : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
        // Phase H33/H45/K20 Crisp Photographic Female Upper Lash Silhouette in Both Front & Side Profiles (`56-76 um`)!
        const float r_lash = (is_upper ? (is_male ? (is_wispy_fill ? 0.000060f : 0.000080f)
                                                  : (is_kira_lashes ? (is_wispy_fill ? 0.000066f : 0.000090f)
                                                                    : (is_hannah_lashes ? (is_wispy_fill ? 0.000038f : 0.000054f)
                                                                                        : (is_wispy_fill ? 0.000056f : 0.000076f))))
                                       : (is_kira_lashes ? (is_wispy_fill ? 0.000040f : 0.000054f)
                                                         : (is_hannah_lashes ? (is_wispy_fill ? 0.000034f : 0.000046f)
                                                                             : (is_wispy_fill ? 0.000038f : 0.000050f)))) *
                             (1.0f - 0.22f * ger_thin) * h_scale;
        emit_tapered_strand_tube(
            lash_mesh, spine, r_lash, 1.0f,
            lash_mat, 4u, 4u, 1.0f, 0.06f, 0.145f, 0.0f);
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
  // 5. `Hair_FacialVellus` — Stage 4.12 Translucent 20-35 um Facial Peach-Fuzz Downy Rim Halo!
  //    Anchored strictly to cheeks, mandibular border, lateral nose bridge, preauricular temples
  //    & auricular helix rim; rendered in Pass 2T with Chiang grazing-rim TT forward scattering!
  // ============================================================================================
  if (opt.include_vellus_peach_fuzz && !opt.preserve_morph_topology) {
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
      const bool jaw_rim_v = (p.y < mouth_r.y - 0.018f * h_scale && std::fabs(p.x) > 0.022f * h_scale && f_nrm[i].z < 0.72f);
      if (std::fabs(p.x) < 0.048f * h_scale && !jaw_rim_v) continue;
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
      // Phase H43 Backlit Lower-Chin & Submental Vellus Peach-Fuzz Rim (`Side_view_left_head-part_8K.png` Panel 3!):
      // Keep anterior-facing central chin clean while permitting ultra-fine 14-um grazing peach fuzz along the
      // lower chin silhouette (`f_nrm.y < -0.22 || f_nrm.z < 0.62`) for real photographic backlit rim glow!
      if (std::fabs(p.x) < 0.036f * h_scale && p.y < mouth_r.y - 0.012f * h_scale &&
          f_nrm[i].y > -0.22f && f_nrm[i].z > 0.62f) {
        continue;
      }
      vellus_verts.push_back(static_cast<uint32_t>(i));
    }

    if (!vellus_verts.empty()) {
      const size_t n_vel = static_cast<size_t>(std::max(420.0f, 2400.0f * dens_sc));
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
        const V3 flow_raw = is_ear
                                ? V3{sx * 0.45f, -0.55f, -0.40f}
                                : V3{sx * (0.28f + 0.16f * rand_signed(seed + 3u)), -0.82f, -0.35f};
        const V3 tang = norm3(flow_raw - rn * (dot3(flow_raw, rn) * 0.72f) + rn * (is_ear ? 0.36f : 0.24f));
        const float vlen = (0.00068f + 0.00065f * rand01(seed + 4u)) * (is_ear ? 1.15f : 1.0f) * h_scale;

        vspine.clear();
        vspine.push_back(r0);
        vspine.push_back(r0 + tang * (vlen * 0.52f) + rn * (0.00012f * h_scale));
        vspine.push_back(r0 + tang * vlen + V3{0.0f, -0.00012f * h_scale, 0.0f});

        // Ultra-fine 28 um shaft AND overwrite vertex normals with parent skin outward normal `rn` so Pass 2T
        // `pow(1 - |N.V|, 3.6)` is strictly ZERO front-on and blooms ONLY on backlit 3/4 grazing silhouette rims!
        const size_t nv_before = vellus.normals.size();
        emit_tapered_strand_tube(
            vellus, vspine, 0.000015f * h_scale, 1.05f, m_vel, 4u, 4u, 1.0f,
            0.30f, 0.96f, rand_signed(seed + 5u) * 0.06f);
        // Phase H3/K4 Extra Native BVH 14-um Whisper-Soft Peach-Fuzz Down (silky backlit halo, zero white stubble!)
        for (int vf = 0; vf < 2; ++vf) {
          const uint32_t vfs = seed ^ static_cast<uint32_t>((vf + 1) * 374761393u);
          const V3 r_ex = f_pos[vi] + jit_u * (rand_signed(vfs + 1u) * 0.0032f * h_scale) +
                          jit_v * (rand_signed(vfs + 2u) * 0.0032f * h_scale) + rn * (0.00006f * h_scale);
          const float vl_ex = (0.00060f + 0.00068f * rand01(vfs + 3u)) * h_scale;
          std::vector<V3> ex_sp{
              r_ex,
              r_ex + tang * (vl_ex * 0.52f) + rn * (0.00011f * h_scale),
              r_ex + tang * vl_ex + V3{0.0f, -0.00011f * h_scale, 0.0f},
          };
          emit_native_hair_curve(vellus, ex_sp, 0.000014f * h_scale, m_vel, 4u, 4u, 1.0f,
                                 0.34f, 0.97f, rand_signed(vfs + 4u) * 0.06f);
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
  // 6. Stage 4.25 `Hair_PubicAxillary` — Adult Pubic & Axillary Hair + Postmenopausal Involution
  //    Anchored directly onto live `Skin_IntegumentTorso` (omitted in `preserve_morph_topology`
  //    and whenever full-body torso skin is absent). Models classic adult inverted-triangle mons
  //    pubis + upper labial margin curls & subtle axillary tufts, undergoing clinical 70-85%
  //    estrogen-deficit silver-white sparse involution across ages 65 -> 95y!
  // ============================================================================================
  if (opt.include_body_pubic_hair && !opt.preserve_morph_topology) {
    const ProceduralBoneMesh* torso_skin = nullptr;
    for (const auto& sp : skel.parts) {
      if (sp.name == "Skin_IntegumentTorso" && !sp.positions.empty() && sp.normals.size() == sp.positions.size()) {
        torso_skin = &sp;
        break;
      }
    }
    if (torso_skin != nullptr) {
      const size_t tnv = torso_skin->positions.size() / 3u;
      std::vector<uint32_t> pubic_verts;
      std::vector<uint32_t> axilla_verts;
      pubic_verts.reserve(512u);
      axilla_verts.reserve(256u);
      for (size_t ti = 0; ti < tnv; ++ti) {
        const V3 tp{torso_skin->positions[ti * 3u], torso_skin->positions[ti * 3u + 1u], torso_skin->positions[ti * 3u + 2u]};
        const V3 tn{torso_skin->normals[ti * 3u], torso_skin->normals[ti * 3u + 1u], torso_skin->normals[ti * 3u + 2u]};
        const float yn = tp.y / std::max(0.5f, h_scale);
        const float axn = std::fabs(tp.x) / std::max(0.5f, h_scale);
        const float zn = tp.z / std::max(0.5f, h_scale);
        if (yn > 0.775f && yn < 0.905f && zn > 0.020f && tn.z > 0.25f) {
          const float u_tri = clamp01((yn - 0.775f) / 0.130f);
          const float max_x = (0.016f + 0.044f * std::pow(u_tri, 0.78f)) * (is_male ? 1.12f : 1.0f);
          if (axn < max_x) pubic_verts.push_back(static_cast<uint32_t>(ti));
        }
        if (yn > 1.235f && yn < 1.320f && axn > 0.115f && axn < 0.175f && std::fabs(zn) < 0.045f) {
          axilla_verts.push_back(static_cast<uint32_t>(ti));
        }
      }
      if (!pubic_verts.empty()) {
        ProceduralBoneMesh body_hair{};
        body_hair.fma_id = "FMA70758";
        body_hair.name = "Hair_PubicAxillary";
        body_hair.material = BoneMaterialKind::HairStrand;
        body_hair.hounsfield_units = 58.0f;

        const float ger_pub = smoothstep01(60.0f, 90.0f, age_f);
        const float pub_inv = 1.0f - (is_male ? 0.45f : 0.76f) * ger_pub;
        const size_t n_pub = static_cast<size_t>(std::max(45.0f, (is_male ? 520.0f : 380.0f) * pub_inv * clampf(opt.density_scale, 0.4f, 1.3f)));
        std::vector<V3> spine;
        for (size_t pi = 0; pi < n_pub; ++pi) {
          const uint32_t vi = pubic_verts[(pi * 2654435761u) % pubic_verts.size()];
          const uint32_t seed = 0x5B01u + static_cast<uint32_t>(pi * 2246822519u);
          const V3 p0{torso_skin->positions[vi * 3u], torso_skin->positions[vi * 3u + 1u], torso_skin->positions[vi * 3u + 2u]};
          const V3 rn = norm3({torso_skin->normals[vi * 3u], torso_skin->normals[vi * 3u + 1u], torso_skin->normals[vi * 3u + 2u]});
          const V3 tu = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
          const V3 tv = norm3(cross3(rn, tu));
          const V3 r0 = p0 + tu * (rand_signed(seed + 1u) * 0.0045f * h_scale) +
                        tv * (rand_signed(seed + 2u) * 0.0045f * h_scale) + rn * (0.00025f * h_scale);
          const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
          const float curl_ph = rand01(seed + 3u) * 2.0f * kPi;
          const float plen = (0.015f + 0.014f * rand01(seed + 4u)) * (1.0f - 0.22f * ger_pub) * h_scale;
          const V3 down_t = norm3(V3{-sx * 0.28f + rand_signed(seed + 5u) * 0.35f, -0.88f, 0.15f} - rn * 0.25f);
          spine.clear();
          for (int k = 0; k <= 4; ++k) {
            const float u = static_cast<float>(k) / 4.0f;
            const float ca = curl_ph + u * (3.8f + 2.2f * rand01(seed + 6u));
            const float c_amp = (0.0022f + 0.0014f * u) * h_scale;
            const V3 q = r0 + down_t * (plen * u) + rn * ((0.0014f * std::sin(u * kPi) + 0.0005f * u) * h_scale) +
                         tu * (std::cos(ca) * c_amp) + tv * (std::sin(ca) * c_amp * 0.65f);
            spine.push_back(q);
          }
          const float pub_gray = clamp01(std::max(gray_frac * 0.85f, 0.94f * ger_pub));
          const uint8_t pmat = (rand01(seed + 7u) < pub_gray)
                                   ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                                   : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
          const size_t nv_b = body_hair.positions.size() / 3u;
          emit_tapered_strand_tube(
              body_hair, spine, 0.000145f * (1.0f - 0.20f * ger_pub) * h_scale, 1.15f,
              pmat, 4u, 3u, 1.0f, 0.22f, 0.50f, rand_signed(seed + 8u) * 0.08f);
          const uint8_t j_pel = (!torso_skin->vertex_joint_id.empty()) ? torso_skin->vertex_joint_id[vi] : 0u;
          for (size_t qi = nv_b; qi < body_hair.vertex_joint_id.size(); ++qi) {
            body_hair.vertex_joint_id[qi] = j_pel;
            body_hair.vertex_joint_id_b[qi] = j_pel;
            body_hair.vertex_joint_w_a[qi] = 1.0f;
          }
        }
        const size_t n_ax = static_cast<size_t>((is_male ? 160.0f : 70.0f) * (1.0f - 0.88f * ger_pub));
        if (!axilla_verts.empty() && n_ax >= 8u) {
          for (size_t ai = 0; ai < n_ax; ++ai) {
            const uint32_t vi = axilla_verts[(ai * 2654435761u) % axilla_verts.size()];
            const uint32_t seed = 0x5A11u + static_cast<uint32_t>(ai * 3266489917u);
            const V3 p0{torso_skin->positions[vi * 3u], torso_skin->positions[vi * 3u + 1u], torso_skin->positions[vi * 3u + 2u]};
            const V3 rn = norm3({torso_skin->normals[vi * 3u], torso_skin->normals[vi * 3u + 1u], torso_skin->normals[vi * 3u + 2u]});
            const V3 r0 = p0 + rn * (0.0003f * h_scale);
            const float alen = (0.012f + 0.010f * rand01(seed + 1u)) * h_scale;
            spine.clear();
            for (int k = 0; k <= 3; ++k) {
              const float u = static_cast<float>(k) / 3.0f;
              spine.push_back(r0 + V3{rand_signed(seed + 2u) * 0.003f * u, -alen * u, rand_signed(seed + 3u) * 0.003f * u} + rn * (0.0012f * u));
            }
            const uint8_t amat = (rand01(seed + 4u) < clamp01(std::max(gray_frac * 0.85f, 0.94f * ger_pub)))
                                     ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                                     : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
            const size_t nv_b = body_hair.positions.size() / 3u;
            emit_tapered_strand_tube(body_hair, spine, 0.000125f * h_scale, 1.1f, amat, 4u, 3u, 1.0f, 0.25f, 0.55f, 0.0f);
            const uint8_t j_ax = (!torso_skin->vertex_joint_id.empty()) ? torso_skin->vertex_joint_id[vi] : 2u;
            for (size_t qi = nv_b; qi < body_hair.vertex_joint_id.size(); ++qi) {
              body_hair.vertex_joint_id[qi] = j_ax;
              body_hair.vertex_joint_id_b[qi] = j_ax;
              body_hair.vertex_joint_w_a[qi] = 1.0f;
            }
          }
        }
        res.total_vertices_added += body_hair.positions.size() / 3u;
        res.total_triangles_added += body_hair.indices.size() / 3u;
        ++res.layers_built;
        skel.parts.push_back(std::move(body_hair));
      }
    }
  }
}

}  // namespace bs::anatomy::hair_detail
