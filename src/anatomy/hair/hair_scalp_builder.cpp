// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 3 `Hair_Scalp` follicular under-base shell, area-weighted barycentric emitter
 * sampling, layered 3D curved clumps, hairline feathering, skull non-penetration
 * projection and the canopy self-shadowing occlusion pass.
 */
#include "anatomy/hair/hair_build_state.h"
#include "anatomy/hair/hair_full_length_profile.h"
#include "anatomy/hair/hannah_hairline_wisps.h"

namespace bs::anatomy::hair_detail {

// Shared hair math, ribbon clumping, hairline arch, and canopy occlusion helpers defined in `hair_primitives.cpp`.
V3 geodesic_slerp_dir(const V3& u0, const V3& u1, float t) noexcept;
void eval_ponytail_combed_ribbon(float phi_c, float& out_lock_frac, float& out_lock_crest) noexcept;
V3 eval_hannah_hairline_arch(const V3& p, const V3& n, const V3& head_c, float h_scale) noexcept;
void clamp_scalp_outside_endocranium(ProceduralBoneMesh& scalp_mesh, const ProceduralSkeleton& skel);
void apply_scalp_canopy_self_shadowing(ProceduralBoneMesh& scalp_mesh,
                                       const HeadSurfaceCollider& collider,
                                       float h_scale,
                                       GatherKind gather);
void build_geriatric_silver_nape_bun_and_wisps(HairBuildState& st,
                                               ProceduralBoneMesh& scalp_mesh,
                                               const V3& tie_pt,
                                               float ger_bun_w);

void HairBuildState::build_scalp_layer() {
  // ============================================================================================
  // 1. `Hair_Scalp` -- Follicular Under-Base + Layered 3D Curved Clumps, Ponytail/Bun & Flyaways
  // ============================================================================================
  if (opt.include_scalp && !make_scalp_style_config(style).is_bald) {
    ProceduralBoneMesh scalp_mesh{};
    scalp_mesh.fma_id = "FMA53667";
    scalp_mesh.name = "Hair_Scalp";
    scalp_mesh.material = BoneMaterialKind::HairStrand;
    scalp_mesh.hounsfield_units = 65.0f;

    const ScalpStyleConfig cfg = make_scalp_style_config(style);
    // Smooth geriatric ponytail softening (68..84y) -> 0.0f for age_years < 55 & morph=1!
    const float ger_bun_w =
        (!opt.preserve_morph_topology && age_f >= 55.0f && cfg.gather == GatherKind::HighPonytail)
            ? smoothstep01(68.0f, 84.0f, age_f)
            : 0.0f;
    const bool is_lukas_sweep = (style == HairStylePreset::LukasSideSweep);
    const float eff_part_x = is_lukas_sweep ? (0.024f * h_scale) : (cfg.part_x * h_scale);
    const float eff_sweep_side = is_lukas_sweep ? 1.22f : cfg.sweep_side;
    auto lukas_front_hairline_recess = [&](const V3& p) -> float {
      if (!is_lukas_sweep || p.z <= head_c.z + 0.012f * h_scale) return 1.0f;
      const float ax_p = std::fabs(p.x);
      const float sb = smoothstep01(0.050f * h_scale, 0.062f * h_scale, ax_p) * smoothstep01(ear_z_ant - 0.002f * h_scale, ear_z_ant + 0.010f * h_scale, p.z);
      const float tm = 0.008f * smoothstep01(0.020f * h_scale, 0.042f * h_scale, ax_p) * (1.0f - smoothstep01(0.052f * h_scale, 0.070f * h_scale, ax_p));
      const float ry = head_c.y + (0.0725f + 0.012f * smoothstep01(eff_part_x - 0.010f * h_scale, eff_part_x + 0.036f * h_scale, p.x) + tm) * h_scale;
      return 1.0f - clamp01(smoothstep01(head_c.z + 0.015f * h_scale, head_c.z + 0.042f * h_scale, p.z) * (1.0f - sb) * (1.0f - smoothstep01(ry - 0.010f * h_scale, ry + 0.008f * h_scale, p.y)));
    };
    const float gen_curl = (gp.hair_curl == HairCurlClass::Type1A) ? 0.04f
                         : (gp.hair_curl == HairCurlClass::Type1B) ? 0.14f
                         : (gp.hair_curl == HairCurlClass::Type2A) ? 0.30f
                         : (gp.hair_curl == HairCurlClass::Type2B) ? 0.48f
                         : (gp.hair_curl == HairCurlClass::Type2C) ? 0.68f
                                                                   : 0.88f;
    const float eff_curl = clampf(std::max(gen_curl, cfg.curl_boost), 0.02f, 1.0f);

    // Exact physical pinna exclusion (keeps morph=1 invariant; restores supra-auricular temple scalp y > 1.630 m!)
    auto is_in_auricle_exclusion = [&](uint32_t vi) -> bool {
      if (opt.preserve_morph_topology) {
        if (atlas->facs_weights[vi * 8u + 7u] > 16u) return true;
        const float rx = std::fabs(atlas->pos_female[vi * 3u]);
        const float ry = atlas->pos_female[vi * 3u + 1u];
        const float rz = atlas->pos_female[vi * 3u + 2u];
        return (rx > 0.070f && ry >= 1.570f && ry <= 1.656f && rz >= -0.042f && rz <= 0.002f);
      }
      if (atlas->facs_weights[vi * 8u + 7u] > 16u &&
          std::fabs(atlas->pos_female[vi * 3u]) > 0.0768f &&
          atlas->pos_female[vi * 3u + 1u] <= 1.630f) {
        return true;
      }
      const V3& p = f_pos[vi];
      // Tight anatomical oval pinna exclusion (excludes actual ear cartilage while preserving retro-auricular
      // upper-rear scalp follicles flush behind the curved upper helix rim -> ZERO bald pink triangle!).
      if (std::fabs(p.x) <= ear_x_root - 0.0055f * h_scale) return false;
      const float ey_c = 0.5f * (ear_min_y + ear_max_y);
      const float ez_c = 0.5f * (ear_z_post + ear_z_ant);
      const float ery = std::max(0.016f * h_scale, 0.5f * (ear_max_y - ear_min_y) + 0.0018f * h_scale);
      const float erz = std::max(0.012f * h_scale, 0.5f * (ear_z_ant - ear_z_post) + 0.0018f * h_scale);
      const float edy = (p.y - ey_c) / ery;
      const float edz = (p.z - ez_c) / erz;
      return (edy * edy + edz * edz < 1.0f);
    };

    // 1A. Continuous full-coverage scalp follicular base shell (backs crown/occiput/parting cleanly while
    //     staying safely tucked beneath skin along the frontal hairline & temples -> ZERO jagged polygon edge!)
    {
      std::vector<int32_t> remap(nv, -1);
      const uint8_t base_mat = (gray_frac > 0.72f)
                                   ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                                   : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
      const bool is_short_cut = (cfg.len_top_m < 0.065f);
      const float min_fw = (!opt.preserve_morph_topology && ger_thin > 0.35f) ? 0.72f : 0.62f;
      const size_t nt = face->indices.size() / 3u;
      for (size_t t = 0; t < nt; ++t) {
        const uint32_t a = face->indices[t * 3u], b = face->indices[t * 3u + 1u], c = face->indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        if (is_in_auricle_exclusion(a) || is_in_auricle_exclusion(b) || is_in_auricle_exclusion(c)) {
          continue;
        }
        const float wa = static_cast<float>(atlas->follicles[a * 4u]) / 255.0f;
        const float wb = static_cast<float>(atlas->follicles[b * 4u]) / 255.0f;
        const float wc = static_cast<float>(atlas->follicles[c * 4u]) / 255.0f;
        if (wa < min_fw || wb < min_fw || wc < min_fw) continue;
        auto get_v = [&](uint32_t vi) -> uint32_t {
          if (remap[vi] >= 0) return static_cast<uint32_t>(remap[vi]);
          const float fw = static_cast<float>(atlas->follicles[vi * 4u]) / 255.0f;
          const float edge_t = smoothstep01(min_fw, min_fw + 0.26f, fw);
          // Tuck solid follicular under-cap cleanly beneath skin along forehead & temples so ONLY
          // feathery 3D hair curves emerge along the hairline & temples (eliminates jagged wig edge!).
          const float front_z0 = (cfg.gather == GatherKind::HighPonytail) ? 0.022f : 0.016f;
          const float front_recess = smoothstep01(head_c.z + front_z0 * h_scale, head_c.z + 0.058f * h_scale, f_pos[vi].z);
          const float temp_recess = smoothstep01(ear_z_ant + 0.002f * h_scale, ear_z_ant + 0.026f * h_scale, f_pos[vi].z) *
                                    (1.0f - smoothstep01(head_c.y + 0.052f * h_scale, head_c.y + 0.090f * h_scale, f_pos[vi].y));
          float rec_tuck = 0.0f;
          if (!opt.preserve_morph_topology && cfg.recession_m > 0.001f) {
            const float ax_v = std::fabs(f_pos[vi].x);
            if (style == HairStylePreset::KiraWavyEspresso) {
              const float dx_kv = (f_pos[vi].x - cfg.part_x * h_scale) / (0.064f * h_scale);
              const float oval_kv = 0.0365f * std::pow(clamp01(1.0f - dx_kv * dx_kv), 1.35f);
              const float rec_y = head_c.y + (0.058f + oval_kv) * h_scale;
              rec_tuck = (1.0f - smoothstep01(rec_y - 0.012f * h_scale, rec_y + 0.018f * h_scale, f_pos[vi].y)) *
                         smoothstep01(head_c.z - 0.026f * h_scale, head_c.z + 0.012f * h_scale, f_pos[vi].z);
            } else {
              const float tw = smoothstep01(0.018f * h_scale, 0.058f * h_scale, ax_v) *
                               smoothstep01(head_c.z + 0.018f * h_scale, head_c.z + 0.064f * h_scale, f_pos[vi].z);
              const float rec_y = head_c.y + (0.052f + cfg.recession_m * 1.15f * tw) * h_scale;
              rec_tuck = (1.0f - smoothstep01(rec_y - 0.014f * h_scale, rec_y + 0.018f * h_scale, f_pos[vi].y)) *
                         smoothstep01(head_c.z + 0.012f * h_scale, head_c.z + 0.036f * h_scale, f_pos[vi].z);
            }
          }
          if (is_hannah_young_ponytail(*this, cfg)) {
            rec_tuck = std::max(rec_tuck, std::max(1.0f - hannah_oval_hairline_weight(*this, cfg, f_pos[vi] - V3{0.0f, 0.0052f * h_scale, 0.0f}), hannah_nape_tuck_weight(*this, f_pos[vi])));
          }
          // Bury solid follicular cap cleanly beneath skin around entire supra-auricular & retro-auricular border (0 sawtooth!)
          const float post_ear_tuck = (cfg.gather == GatherKind::HighPonytail) ? ((1.0f - smoothstep01(ear_max_y + 0.004f * h_scale, ear_max_y + 0.032f * h_scale, f_pos[vi].y)) * smoothstep01(ear_z_post - 0.040f * h_scale, ear_z_post - 0.008f * h_scale, f_pos[vi].z)) : 0.0f;
          const float edge_recess = clamp01(std::max(std::max(std::max(front_recess, temp_recess) * (1.0f - edge_t * 0.45f), rec_tuck), post_ear_tuck));
          const float crown_w = smoothstep01(0.22f, 0.80f, f_nrm[vi].y);
          const float loft = (is_short_cut ? (0.00045f + 0.00075f * crown_w) : 0.00028f);
          const float deep_crown = smoothstep01(0.68f, 0.86f, fw) * (1.0f - 0.98f * edge_recess);
          const float ponytail_fill = (cfg.gather == GatherKind::HighPonytail || style == HairStylePreset::KiraWavyEspresso) ? -0.00058f : 0.0f;
          // At 75..95y, recess the solid under-cap beneath skin so sparse silver strands reveal scalp subtly!
          const float ger_scalp_recess = (!opt.preserve_morph_topology && age_f >= 55.0f) ? (0.00145f * ger_thin) : 0.0f;
          const float lift = (!opt.preserve_morph_topology)
                                 ? (-0.0024f + (0.00285f + loft + ponytail_fill - ger_scalp_recess) * deep_crown) * h_scale
                                 : (-0.0024f + (0.0024f + loft) * edge_t * (1.0f - 0.95f * edge_recess)) * h_scale;
          const V3 vp = f_pos[vi] + f_nrm[vi] * lift;
          const V3 flow = norm3(V3{0.0f, -0.35f, -0.92f} - f_nrm[vi] * dot3(V3{0.0f, -0.35f, -0.92f}, f_nrm[vi]));
          const uint32_t ni = static_cast<uint32_t>(scalp_mesh.positions.size() / 3u);
          remap[vi] = static_cast<int32_t>(ni);
          scalp_mesh.positions.push_back(vp.x);
          scalp_mesh.positions.push_back(vp.y);
          scalp_mesh.positions.push_back(vp.z);
          scalp_mesh.normals.push_back(f_nrm[vi].x);
          scalp_mesh.normals.push_back(f_nrm[vi].y);
          scalp_mesh.normals.push_back(f_nrm[vi].z);
          scalp_mesh.vertex_material.push_back(base_mat);
          const int base_ao_lo = is_hannah_young_ponytail(*this, cfg) ? 140 : ((cfg.gather == GatherKind::HighPonytail) ? 98 : 106);
          scalp_mesh.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(static_cast<int>(base_ao_lo + fw * 44.0f), 96, 196)));
          scalp_mesh.vertex_joint_id.push_back(4u);
          scalp_mesh.vertex_joint_id_b.push_back(4u);
          scalp_mesh.vertex_joint_w_a.push_back(1.0f);
          const auto fo = encode_oct_dir_i8(flow);
          scalp_mesh.vertex_fiber_oct.push_back(fo[0]);
          scalp_mesh.vertex_fiber_oct.push_back(fo[1]);
          return ni;
        };
        scalp_mesh.indices.push_back(get_v(a));
        scalp_mesh.indices.push_back(get_v(b));
        scalp_mesh.indices.push_back(get_v(c));
      }
      // Preserve scalp follicular under-base cap triangles when Phase H3 native BVH hair curves replace coarse ribbons!
      scalp_mesh.hair_base_cap_tri_count = static_cast<uint32_t>(scalp_mesh.indices.size() / 3u);
    }

    // Collect valid scalp emitter vertices (deterministic order for morph=1!) AND area-weighted continuous
    // barycentric triangle sampler (eliminates ALL discrete vertex-grid polka dots & bald crown strips!).
    std::vector<uint32_t> scalp_verts;
    scalp_verts.reserve(4200u);
    for (size_t i = 0; i < nv; ++i) {
      if (atlas->follicles[i * 4u] < 110u || is_in_auricle_exclusion(static_cast<uint32_t>(i))) continue;
      if (cfg.recession_m > 0.001f) {
        const float temp_w = smoothstep01(0.022f * h_scale, 0.056f * h_scale, std::fabs(f_pos[i].x)) *
                             smoothstep01(head_c.z + 0.032f * h_scale, head_c.z + 0.068f * h_scale, f_pos[i].z);
        if (is_lukas_sweep) {
          if (lukas_front_hairline_recess(f_pos[i]) < 0.45f) continue;
        } else if (f_pos[i].y < head_c.y + (0.048f + cfg.recession_m * temp_w) * h_scale &&
                   f_pos[i].z > head_c.z + 0.025f * h_scale) {
          continue;
        }
      }
      scalp_verts.push_back(static_cast<uint32_t>(i));
    }
    TriSurfaceSampler scalp_samp{};
    TriSurfaceSampler hairline_samp{};
    TriSurfaceSampler parting_samp{};
    if (!opt.preserve_morph_topology) {
      const size_t nt = face->indices.size() / 3u;
      for (size_t t = 0; t < nt; ++t) {
        const uint32_t a = face->indices[t * 3u], b = face->indices[t * 3u + 1u], c = face->indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        if (is_in_auricle_exclusion(a) || is_in_auricle_exclusion(b) || is_in_auricle_exclusion(c)) {
          continue;
        }
        const float wa = static_cast<float>(atlas->follicles[a * 4u]) / 255.0f;
        const float wb = static_cast<float>(atlas->follicles[b * 4u]) / 255.0f;
        const float wc = static_cast<float>(atlas->follicles[c * 4u]) / 255.0f;
        const float w_avg = (wa + wb + wc) / 3.0f;
        const V3 ctr = (f_pos[a] + f_pos[b] + f_pos[c]) * (1.0f / 3.0f);
        const bool is_pt_temple = ((cfg.gather == GatherKind::HighPonytail || cfg.gather == GatherKind::SideBraid) &&
                                   std::fabs(ctr.x) > 0.040f * h_scale &&
                                   ctr.y >= ear_max_y - 0.006f * h_scale && ctr.y <= head_c.y + 0.070f * h_scale &&
                                   ctr.z >= ear_z_post - 0.010f * h_scale && ctr.z <= head_c.z + (cfg.gather == GatherKind::HighPonytail ? 0.026f : 0.052f) * h_scale);
        const bool is_yh_nape = (is_hannah_young_ponytail(*this, cfg) && ctr.z < ear_z_post - 0.006f * h_scale && ctr.y < ear_min_y + 0.018f * h_scale && ctr.y >= ear_min_y - 0.014f * h_scale);
        if (w_avg < (is_yh_nape ? 0.18f : (is_pt_temple ? (cfg.gather == GatherKind::HighPonytail ? 0.30f : 0.14f) : 0.44f))) continue;
        // Keep HighPonytail guides above pre-auricular cheek while admitting young Hannah's lower occipital nape!
        if (cfg.gather == GatherKind::HighPonytail) {
          if (ctr.z < ear_z_ant + 0.008f * h_scale && ctr.y < ear_min_y + (is_yh_nape ? -0.014f : 0.016f) * h_scale) continue;
          if (!is_hannah_young_ponytail(*this, cfg) && std::fabs(ctr.x) > 0.048f * h_scale && ctr.y < ear_max_y - 0.001f * h_scale &&
              ctr.z > ear_z_post - 0.004f * h_scale && ctr.z < ear_z_ant + 0.020f * h_scale) continue;
        }
        float rec_w = 1.0f;
        if (is_lukas_sweep) {
          rec_w = std::max(lukas_front_hairline_recess(ctr), smoothstep01(0.050f * h_scale, 0.062f * h_scale, std::fabs(ctr.x)) * smoothstep01(ear_z_ant - 0.002f * h_scale, ear_z_ant + 0.010f * h_scale, ctr.z) * (1.0f - smoothstep01(ear_max_y - 0.004f * h_scale, ear_max_y + 0.012f * h_scale, ctr.y)));
          if (rec_w < 0.06f) continue;
        } else if (cfg.recession_m > 0.001f) {
          const float ax_c = std::fabs(ctr.x);
          const float temp_w = smoothstep01(0.026f * h_scale, 0.060f * h_scale, ax_c) *
                               smoothstep01(head_c.z + 0.030f * h_scale, head_c.z + 0.068f * h_scale, ctr.z);
          const float dx_kp = (ctr.x - cfg.part_x * h_scale) / (0.064f * h_scale);
          const float open_fh_m = (cfg.part_x < -0.020f && cfg.recession_m >= 0.012f && style != HairStylePreset::KiraWavyEspresso)
                                      ? (0.0105f * (1.0f - smoothstep01(0.026f * h_scale, 0.062f * h_scale, ax_c)))
                                      : ((style == HairStylePreset::KiraWavyEspresso)
                                             ? (0.0365f * std::pow(clamp01(1.0f - dx_kp * dx_kp), 1.35f)) : 0.0f);
          const float eff_temp_rec = (style == HairStylePreset::KiraWavyEspresso) ? 0.0f : (cfg.recession_m * temp_w);
          const float rec_y = head_c.y + ((style == HairStylePreset::KiraWavyEspresso ? 0.044f : 0.048f) + open_fh_m + eff_temp_rec) * h_scale;
          const float z_gate = smoothstep01(head_c.z + 0.024f * h_scale, head_c.z + 0.048f * h_scale, ctr.z);
          rec_w = 1.0f - z_gate * (1.0f - smoothstep01(rec_y - 0.010f * h_scale, rec_y + 0.012f * h_scale, ctr.y));
          if (rec_w < 0.04f) continue;
        }
        rec_w *= hannah_oval_hairline_weight(*this, cfg, ctr) * hannah_nape_hairline_weight(*this, cfg, ctr);
        if (rec_w < 0.04f) continue;
        const float part_band = std::exp(-std::pow((ctr.x - eff_part_x) / (0.032f * h_scale), 2.0f)) *
                                smoothstep01(head_c.y + 0.036f * h_scale, head_c.y + 0.088f * h_scale, ctr.y);
        const float front_band = smoothstep01(head_c.z + 0.012f * h_scale, head_c.z + 0.065f * h_scale, ctr.z);
        const float kira_part_boost = (style == HairStylePreset::KiraWavyEspresso) ? 2.65f : (is_lukas_sweep ? 2.05f : 1.55f);
        const float front_boost = (cfg.gather == GatherKind::HighPonytail || cfg.gather == GatherKind::SideBraid) ? 2.35f : (is_lukas_sweep ? 1.35f : 0.95f);
        const float nape_peri_boost = ((cfg.gather == GatherKind::HighPonytail || cfg.gather == GatherKind::SideBraid) &&
                                       (is_pt_temple || (ctr.z < ear_z_ant + 0.026f * h_scale && ctr.y < ear_max_y + 0.036f * h_scale)))
                                          ? (is_pt_temple ? (cfg.gather == GatherKind::HighPonytail ? 1.65f : 3.20f) : 2.10f)
                                          : 0.0f;
        const float lukas_wide_boost = (is_lukas_sweep && ctr.x < eff_part_x) ? (1.0f + 0.45f * smoothstep01(eff_part_x, eff_part_x - 0.045f * h_scale, ctr.x)) : 1.0f;
        scalp_samp.add_tri(a, b, c, f_pos, (1.0f + kira_part_boost * part_band + front_boost * front_band + nape_peri_boost) * rec_w * lukas_wide_boost);
        const bool hannah_hl = is_hannah_young_ponytail(*this, cfg);
        const float hl_gate = is_lukas_sweep ? lukas_front_hairline_recess(ctr)
                                             : (hannah_hl ? hannah_hairline_margin_01(*this, cfg, ctr) : hannah_oval_hairline_weight(*this, cfg, ctr));
        if (hannah_hl ? (hl_gate > 0.16f) : (w_avg >= (is_lukas_sweep ? 0.50f : 0.48f) && w_avg <= 0.86f && ctr.z > head_c.z + 0.018f * h_scale && hl_gate > 0.35f)) {
          hairline_samp.add_tri(a, b, c, f_pos, hl_gate);
        }
        if (std::fabs(ctr.x - eff_part_x) < 0.024f * h_scale && ctr.y > head_c.y + 0.036f * h_scale) parting_samp.add_tri(a, b, c, f_pos, 1.0f + 0.85f * front_band);
      }
    }

    // High-occiput ponytail anchor seated snugly outside live skull collider (smoothly lowers to soft
    // nape/occiput bun anchor across 68..84y when `ger_bun_w > 0`; strictly bit-exact for age < 55!).
    const V3 tie_dir_h = (ger_bun_w > 1e-4f)
                             ? norm3(V3{0.004f - 0.001f * ger_bun_w,
                                        0.058f * (1.0f - ger_bun_w) - 0.036f * ger_bun_w,
                                        -0.086f * (1.0f - ger_bun_w) - 0.096f * ger_bun_w})
                             : norm3(V3{0.004f, 0.058f, -0.086f});
    const float tie_clr_h = (ger_bun_w > 1e-4f) ? (0.0078f * (1.0f - ger_bun_w) + 0.0052f * ger_bun_w) : 0.0078f;
    V3 tie_pt = (cfg.gather == GatherKind::HighPonytail)
                    ? (head_c + tie_dir_h * (collider.query_radius(tie_dir_h) + tie_clr_h * h_scale))
                    : ((cfg.gather == GatherKind::HighMessyBun)
                           ? (head_c + V3{0.0f, 0.106f * h_scale, -0.044f * h_scale})
                           : ((cfg.gather == GatherKind::SideBraid)
                                  ? (head_c + V3{-0.058f * h_scale, -0.066f * h_scale, -0.042f * h_scale})
                                  : (head_c + V3{0.0f, -0.042f * h_scale, -0.106f * h_scale})));
    adjust_hannah_ponytail_tie_pt(*this, cfg, tie_pt);

    // Snap a hairline root radially onto the curved skull surface so it NEVER floats off the forehead!
    auto snap_skull = [&](const V3& p, float clr_m) -> V3 {
      const V3 d = p - head_c;
      const float r = len3(d);
      if (r < 1e-4f) return p;
      const V3 u = d * (1.0f / r);
      return head_c + u * (collider.query_radius(u) + clr_m);
    };

    const size_t n_strands = static_cast<size_t>(std::max(320.0f, static_cast<float>(cfg.base_clumps) * 1.28f * dens_sc));
    if (!scalp_verts.empty()) {
      // Reusable geodesic cranial-surface tangent combing builder (ZERO porcupine spikes!)
      auto build_scalp_spine = [&](uint32_t vi, const V3& root_p, uint32_t seed, bool is_flyaway,
                                   float clr_scale, std::vector<V3>& out_spine) {
        const V3 root_n = f_nrm[vi];
        const float top_w = smoothstep01(0.28f, 0.82f, root_n.y);
        const float back_w = smoothstep01(0.15f, 0.72f, -root_n.z);
        const float side_w = clamp01(1.0f - top_w) * (1.0f - back_w);
        float len_m = (cfg.len_top_m * top_w + cfg.len_side_m * side_w + cfg.len_back_m * back_w) /
                      std::max(0.01f, top_w + side_w + back_w);
        if (cfg.gather == GatherKind::None && cfg.len_back_m < 0.045f) {
          if (root_p.y < ear_min_y + 0.032f * h_scale) {
            len_m *= 0.22f;  // Clean tapered European barber nape (ZERO hanging dark mullet spikes behind/below ears!)
          } else if (root_p.y < ear_max_y + 0.012f * h_scale && root_p.z < ear_z_ant + 0.006f * h_scale) {
            // Smooth post-auricular taper (keeps crown fullness above ears while eliminating dark tendrils behind earlobes!)
            const float ear_t = smoothstep01(ear_min_y + 0.025f * h_scale, ear_max_y + 0.012f * h_scale, root_p.y);
            len_m *= (0.28f + 0.42f * ear_t);
          }
        } else if (cfg.gather == GatherKind::None && cfg.len_back_m < 0.070f) {
          if (root_p.z > ear_z_ant - 0.008f * h_scale && root_p.y < head_c.y + 0.032f * h_scale && std::fabs(root_p.x) > 0.044f * h_scale) {
            // Trim pre-auricular anterior temple strands neatly so ZERO stray vertical locks dangle over Lukas's ears!
            len_m *= 0.32f;
          } else if (root_p.y < ear_min_y + 0.026f * h_scale && root_n.z < -0.15f) {
            // Cleanly taper lower nape & sub-auricular zone so ZERO stray dark whisker tendrils dangle below Lukas's earlobes!
            len_m *= 0.24f;
          }
        }
        len_m *= (0.84f + 0.32f * rand01(seed + 3u)) * h_scale;

        const int n_seg = std::max(5, cfg.segs_per_strand);
        out_spine.clear();
        out_spine.reserve(static_cast<size_t>(n_seg + 1));
        out_spine.push_back(root_p);

        const float curl_ph = rand01(seed + 5u) * 2.0f * kPi;
        // Silky gentle natural S-wave for straight/wavy European hair (eff_curl <= 0.35 -> 0.4 wave cycles, ZERO ramen crimps!),
        // while preserving authentic tight helical spirals for curly/coily genotypes (eff_curl > 0.55)!
        const float curl_fr = (2.4f + 12.0f * eff_curl * eff_curl) * (0.85f + 0.30f * rand01(seed + 6u));
        const float curl_am = (0.00045f + 0.0036f * eff_curl * eff_curl) * h_scale * (is_flyaway ? 1.35f : 1.0f);

        if (cfg.gather != GatherKind::None) {
          const V3 to_tie = tie_pt - root_p;
          const float lift = (cfg.lift_m * 0.65f + (is_flyaway ? 0.0030f : 0.0f)) * clr_scale * h_scale;
          // For `SideBraid` (Sabine), route ALL crown & left-side strands OVER the occipital back of the head first
          // via a posterior quadratic Bezier waypoint so ZERO hair ever cuts diagonally across the face or eyes!
            const V3 mid_occ = head_c + V3{
                (-0.018f + 0.036f * std::tanh(root_p.x / (0.032f * h_scale))) * h_scale,
                std::max(0.024f * h_scale, root_p.y - head_c.y - 0.022f * h_scale),
                -0.118f * h_scale,
            };
          if (cfg.gather == GatherKind::HighPonytail) {
            // Phase H54 Geodesic Skull-Hugging HighPonytail Combing:
            // Spherical slerp from forehead/side root to high occiput tie eliminates 100% of straight-line
            // skull-chord radial projection spikes (forehead toothpick wires & ear/nape V-kinks!).
            const V3 v0 = root_p - head_c;
            const V3 v1 = tie_pt - head_c;
            const float r0_len = std::max(0.02f, len3(v0));
            const float r1_len = std::max(0.02f, len3(v1));
            const V3 u0 = v0 * (1.0f / r0_len);
            const V3 u1 = v1 * (1.0f / r1_len);
            const float r_skull0 = collider.query_radius(u0);
            const float r_skull1 = collider.query_radius(u1);
            const float off0 = std::max(0.0f, r0_len - r_skull0);
            const float off1 = std::max(0.0f, r1_len - r_skull1);
            const float front_z_w = smoothstep01(head_c.z + 0.012f * h_scale, head_c.z + 0.068f * h_scale, root_p.z);
            const float root_calm = 1.0f - 0.78f * front_z_w;
            const V3 sv_raw = cross3(to_tie, V3{0.0f, 1.0f, 0.0f});
            const V3 side_v = (len3(sv_raw) > 1e-4f) ? norm3(sv_raw) : V3{1.0f, 0.0f, 0.0f};
            const float r_off = root_p.x + 0.011f * h_scale;
            const float r_sx = (r_off >= 0.0f) ? 1.0f : -1.0f;
            const float temple_lat = smoothstep01(0.024f * h_scale, 0.062f * h_scale, std::fabs(root_p.x)) * front_z_w;
            const float left_sweep_w = smoothstep01(-0.010f * h_scale, -0.054f * h_scale, root_p.x) * front_z_w;
            const float phi_c = std::atan2(root_p.x, root_p.z - head_c.z + 1e-4f);
            const float phi_w = phi_c + 0.15f * std::sin(phi_c * 4.0f + 0.55f) + 0.07f * std::cos(phi_c * 9.0f - 0.90f);
            float lock_frac = 0.0f;
            float lock_crest = 0.0f;
            eval_ponytail_combed_ribbon(phi_c, lock_frac, lock_crest);
            const bool is_cross_strand = ((seed % 10u) == 0u);
            const float cross_drift = is_cross_strand ? (rand_signed(seed + 23u) * 0.0042f * h_scale) : 0.0f;
            // Cohesive combed scalp ribbons converging into the elastic tie with crisp tension grooves
            // (softens into airy, loosely brushed silver strands as `ger_bun_w -> 1.0`).
            const bool is_yh_pt = is_hannah_young_ponytail(*this, cfg);
            const float nape_hug = is_yh_pt ? ((1.0f - smoothstep01(head_c.z - 0.038f * h_scale, head_c.z - 0.006f * h_scale, root_p.z)) * (1.0f - smoothstep01(ear_min_y + 0.004f * h_scale, ear_max_y + 0.024f * h_scale, root_p.y))) : 0.0f;
            const float clump_pull = (!is_flyaway && !is_cross_strand)
                                         ? (-lock_frac * 0.0052f * (1.0f - 0.72f * ger_bun_w) * (is_yh_pt ? (1.0f - 0.28f * front_z_w) : 1.0f) * h_scale)
                                         : 0.0f;
            const float weave_amp = (is_flyaway ? 0.0012f : 0.0007f) + 0.0013f * ger_bun_w;
            for (int k = 1; k <= n_seg; ++k) {
              const float t = static_cast<float>(k) / static_cast<float>(n_seg);
              const V3 dt = geodesic_slerp_dir(u0, u1, t);
              const float r_surf = collider.query_radius(dt);
              const float smooth_t = t * t * (3.0f - 2.0f * t);
              const float eff_sm_t = smooth_t * (1.0f - nape_hug + nape_hug * smooth_t);
              const float off_blend = off0 * (1.0f - eff_sm_t) + off1 * eff_sm_t;
              const float top_apex = smoothstep01(head_c.y + 0.060f * h_scale, head_c.y + 0.104f * h_scale, head_c.y + dt.y * r_surf);
              const float env_t = std::sin(t * kPi * 0.95f) * (1.0f - 0.56f * t) *
                                  (root_calm + (1.0f - root_calm) * smoothstep01(0.18f, 0.64f, t));
              const float diag_conv = (r_sx * 0.0048f * temple_lat - 0.0042f * left_sweep_w -
                                       r_sx * (0.0030f * front_z_w * smoothstep01(0.002f * h_scale, 0.044f * h_scale, std::fabs(r_off)) * (1.0f - 0.70f * temple_lat))) *
                                      std::sin(t * kPi * 0.85f);
              const float lock_wave = (std::sin(phi_c * 7.0f + 0.6f) * 0.0036f + std::cos(t * 2.2f * kPi + phi_w * 4.5f) * 0.0028f) * std::sin(t * kPi);
              const float weave = (std::sin(t * 2.2f * kPi + curl_ph) * weave_amp + rand_signed(seed + 19u) * 0.0008f) * std::sin(t * kPi);
              const float side_lat = smoothstep01(0.20f, 0.54f, std::fabs(dt.x));
              const float sleek_w = (1.0f - 0.90f * side_lat) * (1.0f - 0.45f * temple_lat);
              const float loft_t = smoothstep01(0.05f + 0.08f * front_z_w, 0.30f + 0.12f * front_z_w, t);
              const float ridge_relief = (lock_crest >= 0.0f) ? (lock_crest * (is_yh_pt ? 0.0017f : 0.0012f)) : (lock_crest * 0.0005f);
              const float lock_loft = is_flyaway
                                          ? (0.0008f + 0.0012f * rand01(seed + 31u)) * std::sin(t * kPi)
                                          : (is_yh_pt ? eval_hannah_crown_temple_loft_m(top_apex, side_lat, temple_lat, front_z_w, ridge_relief, is_cross_strand, nape_hug, loft_t, t) : (std::max(0.0002f, 0.0015f + 0.0016f * top_apex + 0.0014f * front_z_w + ridge_relief + (is_cross_strand ? 0.0005f : 0.0f)) * std::sin(t * kPi * 0.94f) * sleek_w * loft_t * (1.0f - 0.72f * nape_hug)));
              const float radial_off = off_blend +
                                       ((0.0004f + lift * (is_yh_pt ? 0.11f : 0.24f) * (1.0f - 0.65f * nape_hug) * smoothstep01(0.08f + 0.08f * front_z_w, 0.34f + 0.12f * front_z_w, t) * sleek_w + lock_loft) * env_t + (is_flyaway ? 0.0008f * std::sin(t * kPi) : 0.0f)) * clr_scale * h_scale;
              V3 q = head_c + dt * (r_surf + std::max(0.0f, radial_off));
              const float sway_w = (temple_lat * 0.008f + front_z_w * 0.010f) * std::sin(t * kPi * 0.85f) * h_scale;
              const float org_crown_lat = is_yh_pt ? (eval_hannah_crown_organic_lat_wave(*this, root_p, seed, t, front_z_w) * (1.0f - 0.45f * side_lat)) : 0.0f;
              q = q + side_v * (((diag_conv + lock_wave + clump_pull + cross_drift) * env_t) + weave * h_scale + org_crown_lat)
                    + V3{0.0f, -0.0022f * left_sweep_w * std::sin(t * kPi * 0.75f) * h_scale, 0.0f}
                    + dt * (sway_w * 0.15f);
              if (t < 0.90f) {
                q = deflect_around_auricles(q);
                const float ear_arch_clr = (std::fabs(q.x) > 0.044f * h_scale && q.z < ear_z_ant + 0.032f * h_scale) ? (0.0024f * smoothstep01(0.06f, 0.22f, t) * h_scale) : 0.0f;
                const float clr_safe = std::max(ear_arch_clr, std::max(0.00024f, (0.00028f * h_scale + 0.55f * std::max(0.0f, radial_off))) * clr_scale);
                q = collider.push_outside(q, clr_safe);
                q = deflect_around_auricles(q);
                // Chord-midpoint auricle clearance prevents any long segment from slicing across the ear helix!
                if (!out_spine.empty()) {
                  const V3 q_mid = (out_spine.back() + q) * 0.5f;
                  const V3 q_mid_def = deflect_around_auricles(q_mid);
                  const V3 d_mid = q_mid_def - q_mid;
                  if (len3(d_mid) > 0.0003f * h_scale) {
                    q = collider.push_outside(deflect_around_auricles(q + d_mid * 1.15f), clr_safe);
                  }
                }
              }
              out_spine.push_back(q);
            }
            if (out_spine.size() >= 4u) {
              const size_t ns = out_spine.size();
              for (int sp = 0; sp < 2; ++sp) {
                std::vector<V3> sm = out_spine;
                for (size_t k = 1u; k + 1u < ns; ++k) {
                  V3 avg = out_spine[k - 1u] * 0.25f + out_spine[k] * 0.50f + out_spine[k + 1u] * 0.25f;
                  const float tk = static_cast<float>(k) / static_cast<float>(ns - 1u);
                  if (tk < 0.92f) {
                    avg = deflect_around_auricles(avg);
                    const float ear_clr = (std::fabs(avg.x) > 0.044f * h_scale && avg.z < ear_z_ant + 0.032f * h_scale) ? (0.0024f * smoothstep01(0.06f, 0.22f, tk) * h_scale) : 0.0f;
                    avg = collider.push_outside(avg, std::max(ear_clr, 0.00022f * clr_scale * h_scale));
                    avg = deflect_around_auricles(avg);
                  }
                  sm[k] = avg;
                }
                out_spine.swap(sm);
              }
            }
            return;
          }
          for (int k = 1; k <= n_seg; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(n_seg);
            V3 q{};
            if (cfg.gather == GatherKind::SideBraid) {
              const float om = 1.0f - t;
              q = root_p * (om * om) + mid_occ * (2.0f * om * t) + tie_pt * (t * t) +
                  root_n * (lift * std::sin(t * kPi) * (1.0f - 0.50f * t));
            } else {
              q = root_p + to_tie * t + root_n * (lift * std::sin(t * kPi) * (1.0f - 0.62f * t));
            }
            const V3 side_v = norm3(cross3(to_tie, V3{0.0f, 1.0f, 0.0f}));
            const float r_off = root_p.x + 0.011f * h_scale;
            const float r_sx = (r_off >= 0.0f) ? 1.0f : -1.0f;
            const float front_z_w = smoothstep01(head_c.z + 0.005f * h_scale, head_c.z + 0.068f * h_scale, root_p.z);
            const float temple_lat = smoothstep01(0.024f * h_scale, 0.062f * h_scale, std::fabs(root_p.x)) * front_z_w;
            const float diag_conv = r_sx * (0.0055f * temple_lat -
                                            0.0034f * front_z_w * smoothstep01(0.002f * h_scale, 0.044f * h_scale, std::fabs(r_off)) *
                                                (1.0f - 0.70f * temple_lat)) *
                                    std::sin(t * kPi * 0.82f);
            const float phi_c = std::atan2(root_p.x, root_p.z - head_c.z + 1e-4f);
            const float phi_w = phi_c + 0.16f * std::sin(phi_c * 4.0f + 0.55f) + 0.08f * std::cos(phi_c * 9.0f - 0.9f);
            const float lock_wave = (std::sin(phi_c * 7.0f + 0.6f) * 0.0034f + std::cos(t * 2.2f * kPi + phi_w * 4.0f) * 0.0026f) *
                                    1.6f * h_scale * std::sin(t * kPi);
            const float diag_part = diag_conv + lock_wave +
                                    ((root_p.x >= cfg.part_x * h_scale) ? 1.0f : -1.0f) *
                                        smoothstep01(head_c.z + 0.010f * h_scale, head_c.z + 0.068f * h_scale, root_p.z) *
                                        (cfg.gather == GatherKind::SideBraid ? 0.0022f : 0.0085f) * h_scale * std::sin(t * kPi * 0.92f);
            const float weave = (std::sin(t * 2.2f * kPi + curl_ph) * 0.0034f + rand_signed(seed + 19u) * 0.0048f) *
                                h_scale * std::sin(t * kPi);
            q = q + V3{diag_part, 0.0f, 0.0f} + side_v * weave;
            const float clr = std::max(0.00028f,
                                       ((cfg.gather == GatherKind::SideBraid ? 0.0024f : 0.0012f) + 0.0038f * std::sin(t * kPi) + (is_flyaway ? 0.0012f : 0.0f)) * clr_scale * h_scale);
            if (t < 0.88f) {
              q = deflect_around_auricles(q);
              q = collider.push_outside(q, clr);
              q = deflect_around_auricles(q);
              // Phase H50 Chord-Midpoint Auricle Clearance: prevent straight segments from chord-slicing through the posterior helix!
              if (!out_spine.empty()) {
                const V3 q_mid = (out_spine.back() + q) * 0.5f;
                const V3 q_mid_def = deflect_around_auricles(q_mid);
                const V3 d_mid = q_mid_def - q_mid;
                if (len3(d_mid) > 0.0004f * h_scale) {
                  q = collider.push_outside(deflect_around_auricles(q + d_mid * 1.15f), clr);
                }
              }
            }
            out_spine.push_back(q);
          }
          // Phase H51 C2 Hair Spine Smoothing (`v220_hero09_hannah_right_profile.png` fix: eliminates 100% of sharp
          // polygonal 90-deg V-kinks above the ear and on the nape caused by single-point auricle deflection!)
          if (out_spine.size() >= 4u) {
            const size_t ns = out_spine.size();
            for (int sp = 0; sp < 2; ++sp) {
              std::vector<V3> sm = out_spine;
              for (size_t k = 1u; k + 1u < ns; ++k) {
                V3 avg = out_spine[k - 1u] * 0.25f + out_spine[k] * 0.50f + out_spine[k + 1u] * 0.25f;
                const float tk = static_cast<float>(k) / static_cast<float>(ns - 1u);
                if (tk < 0.88f) {
                  avg = deflect_around_auricles(avg);
                  avg = collider.push_outside(avg, (cfg.gather == GatherKind::SideBraid ? 0.0022f : 0.00032f) * clr_scale * h_scale);
                  avg = deflect_around_auricles(avg);
                }
                sm[k] = avg;
              }
              out_spine.swap(sm);
            }
          }
        } else {
          const float rel_part = root_p.x - eff_part_x;
          // Natural narrow 2-3 mm follicular parting seam: roots right beside `part_x` emerge gently upward/backward
          // before curving Left or Right (eliminates the 25 mm wide bald V-canyon on center-parted & wet hair!).
          const float part_dir = (rel_part >= 0.0f) ? 1.0f : -1.0f;
          const float abs_rp = std::fabs(rel_part);
          const float side_sign = part_dir * (0.28f + 0.72f * std::tanh(abs_rp / (0.014f * h_scale)));
          const float near_part = 1.0f - smoothstep01(0.002f * h_scale, 0.022f * h_scale, abs_rp);
          const bool short_crop_style = (cfg.len_top_m < 0.065f);
          const float front_root = smoothstep01(head_c.z + 0.025f * h_scale, head_c.z + 0.068f * h_scale, root_p.z);
          if (short_crop_style) {
            len_m *= (1.0f - 0.24f * front_root);
          }
          const float step_len = len_m / static_cast<float>(n_seg);
          V3 cur = root_p;
          const float ang_jitter = short_crop_style ? (0.065f * (1.0f - 0.50f * front_root)) : (is_lukas_sweep ? 0.16f : 0.12f);
          const float rand_x = rand_signed(seed + 13u) * ang_jitter;
          const float rand_z = rand_signed(seed + 17u) * ang_jitter;
          for (int k = 1; k <= n_seg; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(n_seg);
            const V3 surf_n = norm3(cur - head_c);
            const float cur_top = smoothstep01(0.25f, 0.82f, surf_n.y);
            const float is_front = smoothstep01(0.18f, 0.65f, surf_n.z);
            const float root_arch = (k <= ((style == HairStylePreset::KiraWavyEspresso) ? 3 : 2))
                                        ? (near_part * (1.0f - 0.32f * static_cast<float>(k - 1)))
                                        : 0.0f;

            // For swept-back side-parted male styles (Lukas Ref 1!), drape frontal locks smoothly ACROSS & BACK
            // in relaxed gravity-settled waves (eliminates vertical brushed-up pompadour crest!)
            const float sweep_up_front = smoothstep01(0.55f, 0.85f, cfg.sweep_back) *
                                         (1.0f - smoothstep01(0.46f, 0.64f, cfg.gravity)) * is_front;
            const float sweep_crown = smoothstep01(0.55f, 0.85f, cfg.sweep_back) *
                                      (1.0f - smoothstep01(0.46f, 0.64f, cfg.gravity)) * cur_top;
            const float sweep_side_mask = is_lukas_sweep ? smoothstep01(0.014f * h_scale, -0.014f * h_scale, rel_part) : ((cfg.part_x < -0.010f) ? smoothstep01(-0.012f * h_scale, 0.014f * h_scale, rel_part) : ((cfg.part_x > 0.010f) ? smoothstep01(-0.012f * h_scale, 0.014f * h_scale, -rel_part) : 1.0f));
            const float wide_tuck = is_lukas_sweep ? (sweep_side_mask * smoothstep01(0.60f, 0.96f, t)) : ((cfg.part_x < -0.010f) ? (sweep_side_mask * smoothstep01(0.50f, 0.95f, t)) : 0.0f);
            V3 flow{
                side_sign * (0.34f + 0.42f * (1.0f - cur_top) + 0.22f * is_front) * (1.0f - 0.55f * root_arch) * (1.0f - 0.72f * sweep_up_front * sweep_side_mask) -
                    eff_sweep_side * sweep_side_mask * (cur_top * 1.15f + sweep_up_front * 1.85f) * (1.0f - 0.45f * wide_tuck) + rand_x,
                -0.82f * (0.35f + 0.65f * cfg.gravity) * (1.0f - 0.65f * sweep_up_front) -
                    0.68f * (1.0f - cur_top) * (0.4f + 0.6f * t) * (1.0f - 0.35f * sweep_up_front) -
                    0.50f * wide_tuck +
                    0.18f * root_arch + 0.38f * sweep_up_front * (1.0f - 0.72f * t) + 0.02f * sweep_crown,
                -(0.56f + 0.96f * cfg.sweep_back) * (0.55f + 0.45f * cur_top) -
                    (0.90f + 0.58f * sweep_up_front + 0.50f * wide_tuck) * is_front - 0.35f * root_arch + rand_z,
            };
            const float along_n = dot3(flow, surf_n);
            V3 tang_dir = norm3(flow - surf_n * along_n);
            if (style == HairStylePreset::KiraWavyEspresso) {
              // Phase K12 True Chest-Length Free-Falling Gravity Cascade:
              // Release strands cleanly from spherical skull wrap once below brow/temple level (`cur.y < head_c.y + 15 mm`)
              // so all 5,400+ locks cascade 40-50 cm down over BOTH bare collarbones & upper halter bust instead of curling under chin!
              const float drop_w = 1.0f - smoothstep01(head_c.y - 0.045f * h_scale, head_c.y + 0.025f * h_scale, cur.y);
              if (drop_w > 0.01f) {
                const float is_ant_lock = smoothstep01(head_c.z - 0.045f * h_scale, head_c.z + 0.015f * h_scale, root_p.z);
                const float fwd_z = -0.16f + 0.34f * is_ant_lock;
                const V3 grav_d = norm3(V3{side_sign * (0.14f + 0.12f * is_ant_lock) + rand_x * 0.45f, -0.96f, fwd_z + rand_z * 0.35f});
                tang_dir = norm3(tang_dir * (1.0f - drop_w) + grav_d * drop_w);
              }
            } else if (cur.y < head_c.y - 0.015f * h_scale && cur.z < ear_z_ant - 0.004f * h_scale && t > 0.32f) {
              // Medium-long post-auricular locks flare gently outward at tips right behind earlobes (Lukas Ref 1!)
              const float nape_flick = (cfg.len_back_m >= 0.045f && cfg.len_back_m < 0.075f &&
                                        std::fabs(root_p.x) > 0.038f * h_scale && cur.y < ear_min_y + 0.025f * h_scale)
                                           ? (0.26f * t)
                                           : 0.0f;
              tang_dir = norm3(tang_dir * 0.45f + V3{side_sign * (0.08f + nape_flick), -0.96f, -0.14f} * 0.55f);
            }
            V3 nxt = cur + tang_dir * step_len;

            const V3 lat_c = norm3(cross3(tang_dir, surf_n));
            const float c_env = smoothstep01(0.15f, 0.65f, t);
            // Coherent multi-lock wave chunking on styled medium-swept European cuts (Lukas Ref 1 soft layered waves!)
            const float lock_chunk = (cfg.gravity <= 0.26f && cfg.len_top_m >= 0.09f)
                                         ? (std::sin(root_p.x * 78.0f + root_p.z * 42.0f) * 0.0045f * std::sin(t * kPi) * h_scale)
                                         : 0.0f;
            nxt = nxt + lat_c * (std::sin(t * curl_fr + curl_ph) * curl_am * c_env + lock_chunk);
            nxt = deflect_around_auricles(nxt);
            // Guarantee clean European barber neckline behind/below ears on tapered male cuts (ZERO dangling
            // dark curls below Lukas's earlobes even from longer upper-parietal strands sweeping backward!)
            if (cfg.len_back_m < 0.075f && nxt.z < ear_z_ant + 0.022f * h_scale) {
              const float min_nape_y = (cfg.len_back_m < 0.045f) ? (ear_min_y + 0.007f * h_scale) : (ear_min_y + 0.008f * h_scale);
              if (nxt.y < min_nape_y) nxt.y = min_nape_y;
            }

            // Full rounded layered lateral temple volume above BOTH ears for Lukas Ref 1 silhouette!
            const float lat_fluff = (cfg.gravity <= 0.24f && cfg.lift_m >= 0.016f &&
                                     std::fabs(surf_n.x) > 0.42f && cur.y > ear_max_y - 0.012f * h_scale)
                                        ? (0.0115f * std::sin(t * kPi) * h_scale)
                                        : 0.0f;
            const float lay_clr = (is_lukas_sweep ? ((root_p.x < eff_part_x ? 0.0024f : 0.0012f) + (root_p.x < eff_part_x ? 0.0175f : 0.0080f) * std::sin(std::min(1.0f, t * 1.15f) * kPi * 0.85f) + (root_p.x < eff_part_x ? 0.0135f : 0.0040f) * smoothstep01(0.35f, 0.88f, t) * std::sin(std::min(1.0f, t) * kPi * 0.92f)) : (0.0018f + cfg.lift_m * 0.72f * std::sin(std::min(1.0f, t * 1.15f) * kPi * 0.85f))) * clr_scale * h_scale + (is_flyaway ? (is_lukas_sweep ? 0.0014f : 0.0025f) * h_scale : 0.0f) + lat_fluff;
            if (style == HairStylePreset::KiraWavyEspresso) {
              // Phase K26 Voluminous Windswept 2B Espresso Blowout (`back_full_2k.png` + `portrait 2K` + Round 2 1:1 lock!):
              // - Left-swept crown wave arch (+36.5 mm) + soft top volume (+11.5 mm) matching off-center part `-0.020 m`
              // - Natural 2B S-wave waves down crown/shoulders (`15.5 rad` frequency, cohesive 14-ribbon clumping)
              // - Lush back-occiput wave swell behind shoulders (`z < head_c.z - 20 mm`), giving full 24-28 cm width in
              //   `back_full_2k.png` without right-side helmet bulge!
              const float left_arch = smoothstep01(0.036f * h_scale, -0.048f * h_scale, root_p.x) *
                                      smoothstep01(head_c.y + 0.014f * h_scale, head_c.y + 0.068f * h_scale, root_p.y);
              const float top_boost = smoothstep01(head_c.y + 0.056f * h_scale, head_c.y + 0.095f * h_scale, root_p.y) *
                                      (1.0f - smoothstep01(0.030f * h_scale, 0.068f * h_scale, std::fabs(root_p.x)));
              const float crown_loft = (0.0036f + 0.0365f * left_arch + 0.0115f * top_boost) *
                                       std::sin(std::min(1.0f, t * 1.65f) * kPi) * h_scale;
              const float inv_steps = 1.0f / static_cast<float>(std::max(1, n_seg));
              const float lock_grp = std::floor(std::atan2(root_p.x, root_p.z - head_c.z + 1e-4f) * 4.5f);
              const float grp_ph = lock_grp * 1.85f + curl_ph * 0.28f;
              const float wave_amp = smoothstep01(0.14f, 0.58f, t) * h_scale;
              const float s_wave_dx = std::cos(t * 15.5f + grp_ph) * 0.0125f * (15.5f * inv_steps) * wave_amp;
              const float s_wave_dz = -std::sin(t * 13.5f + grp_ph) * 0.0085f * (13.5f * inv_steps) * wave_amp;
              const float shoulder_flare = side_sign * (0.0055f + 0.0105f * left_arch) * inv_steps * smoothstep01(0.36f, 0.94f, t) * h_scale;
              const float back_w = smoothstep01(head_c.z - 0.020f * h_scale, head_c.z - 0.072f * h_scale, root_p.z);
              const float back_fan = side_sign * (0.018f * back_w) * inv_steps * smoothstep01(0.24f, 0.82f, t) * h_scale;
              nxt.x += shoulder_flare + back_fan + s_wave_dx;
              nxt.z += s_wave_dz +
                       0.022f * (1.0f - smoothstep01(-0.02f * h_scale, -0.07f * h_scale, root_p.z - head_c.z)) *
                           inv_steps * smoothstep01(0.28f, 0.88f, t) * h_scale;
              if (nxt.y > head_c.y - 0.135f * h_scale) {
                // Sleek viewer-RIGHT crown hug (`0.14f` for x > +6 mm) keeps off-center part silhouette crisp
                const float side_clr = (root_p.x > 0.006f * h_scale) ? 0.14f : 0.44f;
                const float right_tuck_x = (root_p.x > 0.010f * h_scale && nxt.x > 0.068f * h_scale)
                                               ? ((nxt.x - 0.068f * h_scale) * 0.32f * smoothstep01(0.05f, 0.55f, t))
                                               : 0.0f;
                // Natural 2B wave width on posterior occiput (`back_full_2k.png` +-14-16 cm)
                const float occipit_widen = (root_p.z < head_c.z - 0.030f * h_scale) ? 0.011f * back_w * smoothstep01(0.25f, 0.70f, t) : 0.0f;
                nxt.x -= right_tuck_x;
                nxt.x += (nxt.x >= 0.0f ? 1.0f : -1.0f) * occipit_widen;
                if (nxt.y < head_c.y + 0.028f * h_scale && nxt.z > head_c.z + 0.012f * h_scale && std::fabs(nxt.x) < 0.066f * h_scale) nxt.x = (nxt.x >= 0.0f ? 0.066f : -0.066f) * h_scale;
                nxt = collider.push_outside(nxt, lay_clr * side_clr + crown_loft);
              } else {
                // Smooth Shoulder & Clavicle Cascade Clearance (keeps bust drape forward & right deltoid arm clean!)
                const float below_ch = clamp01((head_c.y - 0.135f * h_scale - nxt.y) / (0.22f * h_scale));
                const float min_side_x = (0.068f + 0.028f * below_ch) * h_scale;
                if (std::fabs(nxt.x) < min_side_x && nxt.z > head_c.z - 0.04f * h_scale) {
                  nxt.x = ((nxt.x >= 0.0f) ? 1.0f : -1.0f) * min_side_x;
                }
                if (nxt.x > 0.074f * h_scale && nxt.z > head_c.z - 0.068f * h_scale) {
                  const float arm_w = smoothstep01(0.074f * h_scale, 0.115f * h_scale, nxt.x) *
                                      smoothstep01(head_c.y - 0.105f * h_scale, head_c.y - 0.165f * h_scale, nxt.y);
                  nxt.z += ((head_c.z - 0.070f * h_scale) - nxt.z) * (0.94f * arm_w);
                } else if (root_p.z > head_c.z - 0.035f * h_scale && nxt.z < head_c.z + 0.052f * h_scale) {
                  nxt.z = nxt.z + (head_c.z + 0.052f * h_scale - nxt.z) * (0.42f * below_ch);
                }
              }
            } else if (is_lukas_sweep) {
              const V3 d_nxt = nxt - head_c; const float r_nxt = len3(d_nxt);
              if (r_nxt > 1e-4f) {
                const V3 dn = d_nxt * (1.0f / r_nxt); const float r_surf = collider.query_radius(dn);
                const float wf = smoothstep01(eff_part_x + 0.008f * h_scale, eff_part_x - 0.038f * h_scale, root_p.x);
                const float of = smoothstep01(head_c.z - 0.014f * h_scale, head_c.z - 0.092f * h_scale, root_p.z) * smoothstep01(ear_min_y + 0.012f * h_scale, ear_min_y + 0.062f * h_scale, root_p.y) * (1.0f - smoothstep01(head_c.y + 0.030f * h_scale, head_c.y + 0.082f * h_scale, root_p.y));
                const float wv = 0.84f + 0.32f * std::sin(root_p.x * 68.0f + root_p.z * 44.0f + 0.6f) * wf + 0.18f * std::sin(root_p.z * 92.0f - root_p.x * 35.0f);
                const float r_max = r_surf + lay_clr + (0.0068f * wf + 0.0048f * of) * wv * std::sin(t * kPi) * h_scale;
                nxt = head_c + dn * std::clamp(r_nxt, r_surf + lay_clr, std::max(r_surf + lay_clr, r_max));
                nxt.x -= 0.0105f * wf * smoothstep01(head_c.z + 0.016f * h_scale, head_c.z + 0.068f * h_scale, root_p.z) * std::sin(t * kPi * 0.85f) * h_scale;
                const float nk = smoothstep01(head_c.z - 0.020f * h_scale, head_c.z - 0.088f * h_scale, root_p.z) * smoothstep01(ear_min_y + 0.010f * h_scale, ear_min_y + 0.055f * h_scale, root_p.y) * (1.0f - smoothstep01(ear_max_y + 0.028f * h_scale, ear_max_y + 0.062f * h_scale, root_p.y));
                nxt.z -= 0.0075f * nk * smoothstep01(0.40f, 0.95f, t) * h_scale;
              }
            } else if (nxt.y > head_c.y - 0.115f * h_scale) {
              const V3 d_nxt = nxt - head_c;
              const float r_nxt = len3(d_nxt);
              if (r_nxt > 1e-4f) {
                const V3 dn = d_nxt * (1.0f / r_nxt);
                const float r_surf = collider.query_radius(dn);
                const float r_min = r_surf + lay_clr;
                const float r_max = r_surf + lay_clr + (0.0045f + 0.012f * cfg.gravity * t * t) * h_scale;
                const float r_clamped = std::clamp(r_nxt, r_min, r_max);
                nxt = head_c + dn * r_clamped;
              }
            }
            cur = nxt;
            out_spine.push_back(cur);
          }
        }
        // 2-pass interior 1D spine fairing so ear-tuck & skull collisions produce silky C2 arcs (ZERO angular kinks!)
        if (out_spine.size() >= 4u) {
          for (int sp = 0; sp < 2; ++sp) {
            std::vector<V3> sm = out_spine;
            for (size_t k = 1u; k + 1u < out_spine.size(); ++k) {
              sm[k] = out_spine[k] * 0.56f + (out_spine[k - 1u] + out_spine[k + 1u]) * 0.22f;
            }
            out_spine.swap(sm);
          }
        }
      };

      std::vector<V3> spine;
      if (opt.preserve_morph_topology) {
        // Fast uniform fixed-topology path for 1:1 WebGL2 morph=1 export!
        for (size_t si = 0; si < n_strands; ++si) {
          const size_t pick_idx = (si * 2654435761u) % scalp_verts.size();
          const uint32_t vi = scalp_verts[pick_idx];
          const uint32_t seed = static_cast<uint32_t>(si * 747796405u + 2891336453u);
          const V3 root_n = f_nrm[vi];
          const V3 jitter_t = norm3(cross3(root_n, (std::fabs(root_n.y) < 0.85f) ? V3{0, 1, 0} : V3{1, 0, 0}));
          const V3 jitter_b = norm3(cross3(root_n, jitter_t));
          const V3 root_p = f_pos[vi] + jitter_t * (rand_signed(seed + 1u) * 0.0042f * h_scale) +
                            jitter_b * (rand_signed(seed + 2u) * 0.0042f * h_scale) -
                            root_n * (0.0012f * h_scale);
          build_scalp_spine(vi, root_p, seed, false, 1.0f, spine);
          const uint8_t s_mat = pick_strand_mat(seed, root_p, false);
          const float r_tube = cfg.strand_rad_m * 1.18f * shaft_scale * h_scale * (0.88f + 0.28f * rand01(seed + 9u));
          emit_tapered_strand_tube(
              scalp_mesh, spine, r_tube, cfg.ribbon_aspect * 1.22f, s_mat, 4u, 4u, 1.0f,
              0.34f, 0.78f, rand_signed(seed + 11u) * 0.08f);
          ++res.scalp_strands;
        }
      } else if (cfg.len_top_m < 0.065f) {
        // Stage 4.26 Ultra-Dense Groomed Short-Crop & Short-Wavy Hair (Maxim, Artjom, Timur, Kemal, Doc):
        // ~7200 overlapping lush tapered ribbons over continuous follicular base (ZERO sparse wire-worm gaps!)
        const size_t n_short = static_cast<size_t>(std::max(2400.0f, 7200.0f * dens_sc));
        for (size_t si = 0; si < n_short; ++si) {
          const uint32_t seed = 0x5407u + static_cast<uint32_t>(si * 747796405u);
          const auto smp = !scalp_samp.empty()
                               ? scalp_samp.sample(seed, f_pos, f_nrm, atlas->follicles.data(), 0u)
                               : SurfaceSample{f_pos[scalp_verts[si % scalp_verts.size()]], f_nrm[scalp_verts[si % scalp_verts.size()]], 1.0f, scalp_verts[si % scalp_verts.size()]};
          const V3 rp = smp.pos - smp.nrm * (0.00025f * h_scale);
          const bool is_fly = (rand01(seed + 4u) < cfg.flyaway_frac * 0.65f);
          build_scalp_spine(smp.ref_vi, rp, seed, is_fly, 0.44f + 0.22f * rand01(seed + 7u), spine);
          const uint8_t s_mat = pick_strand_mat(seed, rp, false);
          const float r_s = cfg.strand_rad_m * (0.48f + 0.24f * rand01(seed + 9u)) * shaft_scale * h_scale;
          emit_tapered_strand_tube(
              scalp_mesh, spine, r_s, 1.48f, s_mat, 4u, 4u, 1.0f,
              0.36f, 0.84f, rand_signed(seed + 11u) * 0.09f);
          ++res.scalp_strands;
        }
        // Feathered continuous barycentric micro-hairline wisps along frontal/temporal perimeter
        if (!hairline_samp.empty()) {
          const size_t n_shl = static_cast<size_t>(std::max(96.0f, 320.0f * dens_sc));
          for (size_t bi = 0; bi < n_shl; ++bi) {
            const uint32_t bseed = 0x5411u + static_cast<uint32_t>(bi * 3266489917u);
            const auto smp = hairline_samp.sample(bseed, f_pos, f_nrm, atlas->follicles.data(), 0u);
            const V3 fwd_lay = norm3(V3{0.0f, 0.20f, 0.98f} - smp.nrm * dot3(V3{0.0f, 0.20f, 0.98f}, smp.nrm));
            const float fwd_soft = (0.0012f + 0.0038f * rand01(bseed + 9u)) * h_scale;
            const V3 r0 = smp.pos + fwd_lay * fwd_soft - smp.nrm * (0.00018f * h_scale);
            const V3 flow_raw{rand_signed(bseed + 3u) * 0.25f - cfg.sweep_side * 0.35f,
                              0.22f, -0.88f - 0.22f * cfg.sweep_back};
            const V3 tang = norm3(flow_raw - smp.nrm * dot3(flow_raw, smp.nrm));
            const float blen = (0.0042f + 0.0048f * rand01(bseed + 4u)) * h_scale;
            spine.clear();
            for (int k = 0; k <= 3; ++k) {
              const float u = static_cast<float>(k) / 3.0f;
              V3 q = r0 + tang * (blen * u) + smp.nrm * (0.00042f * std::sin(u * kPi) * h_scale);
              q = collider.push_outside(q, 0.00022f * h_scale);
              spine.push_back(q);
            }
            const uint8_t b_mat = pick_strand_mat(bseed, r0, false);
            emit_tapered_strand_tube(
                scalp_mesh, spine, 0.00012f * shaft_scale * h_scale, 1.05f, b_mat, 4u, 4u, 1.0f,
                0.36f, 0.68f, rand_signed(bseed + 5u) * 0.07f);
            ++res.scalp_strands;
          }
        }
      } else {
        // Stage 4.15 (v123) Continuous Barycentric Multi-Scale Salon Groom (> NVIDIA HairWorks!):
        // Dense Crown Under-Volume + 460x11 Ultra-Fine Sub-Clumped Strands + Organic Rounded Female Hairline Arch!
        auto female_hairline_arch = [&](const V3& p, const V3& n) -> V3 {
          if (is_hannah_young_ponytail(*this, cfg)) return hannah_hairline_micro_arch(*this, cfg, p, n);
          if (cfg.gather == GatherKind::HighPonytail) {
            V3 arch = eval_hannah_hairline_arch(p, n, head_c, h_scale);
            if (ger_bun_w > 1e-4f) {
              const float fz_g = smoothstep01(head_c.z + 0.014f * h_scale, head_c.z + 0.058f * h_scale, p.z);
              const V3 up_b = norm3(V3{0.0f, 0.68f, -0.73f} - n * dot3(V3{0.0f, 0.68f, -0.73f}, n));
              arch = arch + up_b * (0.0045f * ger_bun_w * fz_g * h_scale);
            }
            return arch;
          }
          const bool is_kira_hl = (style == HairStylePreset::KiraWavyEspresso);
          const bool is_sab_hl = (cfg.gather == GatherKind::SideBraid);
          if (!is_kira_hl && !is_sab_hl) return {0.0f, 0.0f, 0.0f};
          const float fz = smoothstep01(head_c.z + 0.015f * h_scale, head_c.z + 0.064f * h_scale, p.z);
          if (fz <= 0.001f) return {0.0f, 0.0f, 0.0f};
          const float ax = std::fabs(p.x) / h_scale;
          const float lat_fade = 1.0f - smoothstep01(0.068f, 0.092f, ax);
          const float dx_khl = (p.x / h_scale) / 0.048f;
          const float oval_curve = (is_kira_hl ? (0.0095f * std::exp(-dx_khl * dx_khl * 1.25f))
                                               : (0.0105f * std::exp(-dx_khl * dx_khl * 1.10f))) * lat_fade;
          const float hl_floor_y = head_c.y + (0.064f - 0.026f * smoothstep01(0.010f, 0.072f, ax)) * h_scale;
          const float vtooth_trim = (!is_kira_hl && p.y < hl_floor_y) ? ((hl_floor_y - p.y) / h_scale * 0.44f * lat_fade) : 0.0f;
          const float arch_m = (oval_curve + vtooth_trim +
                                (0.0012f * std::sin(p.x * 62.0f + 0.7f) +
                                 0.0007f * std::cos(p.x * 155.0f - 0.5f) +
                                 0.0004f * std::sin(p.x * 340.0f + 1.2f)) * lat_fade) * fz * h_scale;
          const V3 up_back = norm3(V3{0.0f, 0.68f, -0.73f} - n * dot3(V3{0.0f, 0.68f, -0.73f}, n));
          return up_back * arch_m;
        };

        const bool is_ponytail_sleek_under = (cfg.gather == GatherKind::HighPonytail);
        const bool is_kira_waves = (style == HairStylePreset::KiraWavyEspresso);
        const bool is_native_fine_under = (is_ponytail_sleek_under || is_kira_waves || cfg.gather == GatherKind::SideBraid);
        // Phase H38/v243 Dense Seamless Crown Coverage (`1520-1680` x 5-6 silky root fibers -> closes scalp & hairline gaps!)
        const size_t n_under = static_cast<size_t>(std::max(440.0f, (is_ponytail_sleek_under ? 1680.0f : (cfg.gather == GatherKind::SideBraid ? 1520.0f : (is_kira_waves ? 1280.0f : 960.0f))) * dens_sc));
        for (size_t ui = 0; ui < n_under; ++ui) {
          const uint32_t seed = 0x104Du + static_cast<uint32_t>(ui * 747796405u);
          const auto smp = !scalp_samp.empty()
                               ? scalp_samp.sample(seed, f_pos, f_nrm, atlas->follicles.data(), 0u)
                               : SurfaceSample{f_pos[scalp_verts[ui % scalp_verts.size()]], f_nrm[scalp_verts[ui % scalp_verts.size()]], 1.0f, scalp_verts[ui % scalp_verts.size()]};
          const float fu_r = rand01(seed + 17u);
          const float front_set_u = (is_ponytail_sleek_under || cfg.gather == GatherKind::SideBraid)
                                        ? (std::max(smoothstep01(head_c.z + 0.018f * h_scale, head_c.z + 0.064f * h_scale, smp.pos.z), hannah_hairline_margin_01(*this, cfg, smp.pos)) *
                                           (is_hannah_young_ponytail(*this, cfg) ? eval_hannah_frontal_setback_m(seed, h_scale, false) : ((is_ponytail_sleek_under ? (0.0055f + 0.0115f * std::pow(fu_r, 0.85f)) : (0.0022f + 0.0220f * fu_r)) * h_scale)))
                                        : 0.0f;
          const V3 up_back_u = norm3(V3{0.0f, 0.42f, -0.90f} - smp.nrm * dot3(V3{0.0f, 0.42f, -0.90f}, smp.nrm));
          V3 rp = (cfg.gather != GatherKind::None || is_kira_waves)
                      ? (smp.pos + female_hairline_arch(smp.pos, smp.nrm) + up_back_u * front_set_u + smp.nrm * (0.00042f * h_scale))
                      : (smp.pos - smp.nrm * (0.00055f * h_scale));
          if (is_native_fine_under) rp = snap_skull(rp, (is_hannah_young_ponytail(*this, cfg) ? 0.00028f : (is_ponytail_sleek_under ? -0.00028f : 0.00045f)) * h_scale);
          build_scalp_spine(smp.ref_vi, rp, seed, false, is_ponytail_sleek_under ? 0.36f : 0.58f, spine);
          const uint8_t s_mat = pick_strand_mat(seed, rp, false);
          // Phase H12/H13/K1: Keep WebGL2 triangle coverage (`emit_curve = false` on hero fine styles!) and emit 5 lush
          // silky 95-155 um deep-canopy native fibers spread cleanly across the scalp (ZERO thick ropes, ZERO crown gaps!)
          emit_tapered_strand_tube(
              scalp_mesh, spine, cfg.strand_rad_m * (is_ponytail_sleek_under ? 1.15f : (cfg.gather != GatherKind::None ? 1.18f : 0.96f)) * shaft_scale * h_scale,
              cfg.ribbon_aspect * (is_ponytail_sleek_under ? 1.62f : (cfg.gather != GatherKind::None ? 1.52f : 1.24f)),
              s_mat, 4u, 4u, 1.0f, 0.50f, 0.78f, rand_signed(seed + 11u) * 0.07f, !is_native_fine_under);
          if (is_native_fine_under && spine.size() >= 3u) {
            std::vector<V3> u_sp(spine.size());
            const int n_uf = is_ponytail_sleek_under ? 6 : 5;
            float u_lf = 0.0f;
            float u_crest = 0.0f;
            if (is_ponytail_sleek_under) {
              eval_ponytail_combed_ribbon(std::atan2(rp.x, rp.z - head_c.z + 1e-4f), u_lf, u_crest);
            }
            for (int uf = 0; uf < n_uf; ++uf) {
              const uint32_t us = seed ^ static_cast<uint32_t>((uf + 1) * 2654435761u);
              const float u_ang = static_cast<float>(uf) * (2.0f * kPi / static_cast<float>(n_uf)) + rand01(us + 1u) * 1.1f;
              const float u_off = (is_ponytail_sleek_under ? (0.00125f + 0.00185f * rand01(us + 2u))
                                                           : (0.00115f + 0.00175f * rand01(us + 2u))) * h_scale;
              const float u_r = (is_ponytail_sleek_under ? (0.000066f + 0.000036f * rand01(us + 3u))
                                                         : (0.000095f + 0.000060f * rand01(us + 3u))) * shaft_scale * h_scale;
              for (size_t k = 0; k < spine.size(); ++k) {
                const V3 tg = norm3((k == 0u) ? (spine[1] - spine[0])
                                              : ((k + 1u == spine.size()) ? (spine[k] - spine[k - 1u])
                                                                          : (spine[k + 1u] - spine[k - 1u])));
                const V3 rn_u = norm3(spine[k] - head_c);
                const V3 bl_u = norm3(cross3(tg, rn_u));
                V3 q_u = spine[k] + bl_u * (std::cos(u_ang) * u_off) + rn_u * (std::sin(u_ang) * u_off * 0.18f);
                if (q_u.y > head_c.y - 0.130f * h_scale && (k > 0u || !is_ponytail_sleek_under)) {
                  q_u = collider.push_outside(q_u, (k == 0u ? 0.00026f : 0.00038f) * h_scale);
                }
                u_sp[k] = q_u;
              }
              // Rich multi-tonal Scandinavian honey-ash blonde root depth & sunlit crown crest contrast.
              const float u_ao0 = is_hannah_young_ponytail(*this, cfg) ? 0.53f : (is_ponytail_sleek_under ? 0.38f : 0.44f);
              const float u_ao1 = is_hannah_young_ponytail(*this, cfg) ? 0.74f : (is_ponytail_sleek_under ? 0.60f : 0.72f);
              const float u_lum = (is_ponytail_sleek_under ? ((is_hannah_young_ponytail(*this, cfg) ? 0.11f : 0.06f) * u_crest) : 0.0f) + rand_signed(us + 4u) * 0.08f;
              emit_native_hair_curve(scalp_mesh, u_sp, u_r, s_mat, 4u, 4u, 1.0f, u_ao0, u_ao1, u_lum);
            }
          }
          ++res.scalp_strands;
        }

        // Layer B: Coherent Barycentric Guide Locks each spawning ultra-fine child strands with secondary tip breakup!
        const FullLengthHairSpec fl_spec = make_full_length_hair_spec(style, gp, age_f);
        const FullLengthColliderInfo fl_coll = make_full_length_collider_info(collider, phys_rig, h_scale);
        const bool is_ponytail_sleek = (cfg.gather == GatherKind::HighPonytail);
        const bool is_swept_male = (cfg.gather == GatherKind::None && cfg.gravity <= 0.48f &&
                                    cfg.len_top_m >= 0.10f && cfg.len_top_m <= 0.14f);
        const size_t n_guides = static_cast<size_t>(std::max(
            200.0f, (is_ponytail_sleek ? 820.0f : (is_kira_waves ? 600.0f : (is_lukas_sweep ? 640.0f : (is_swept_male ? 520.0f : 460.0f)))) * dens_sc));
        const int children_per_guide = is_ponytail_sleek ? 22 : (is_kira_waves ? 16 : (is_lukas_sweep ? 15 : (is_swept_male ? 14 : 11)));
        std::vector<V3> guide_spine, child_spine;
        for (size_t gi = 0; gi < n_guides; ++gi) {
          const uint32_t gseed = 0xC10Du + static_cast<uint32_t>(gi * 2246822519u);
          const auto smp = !scalp_samp.empty()
                               ? scalp_samp.sample(gseed, f_pos, f_nrm, atlas->follicles.data(), 0u)
                               : SurfaceSample{f_pos[scalp_verts[(gi + n_under) % scalp_verts.size()]], f_nrm[scalp_verts[(gi + n_under) % scalp_verts.size()]], 1.0f, scalp_verts[(gi + n_under) % scalp_verts.size()]};
          const float front_edge = std::max(
              (1.0f - smoothstep01(0.46f, 0.82f, smp.weight_01)) *
                  smoothstep01(is_ponytail_sleek ? (ear_z_ant - 0.004f * h_scale) : (head_c.z + 0.014f * h_scale),
                               head_c.z + 0.048f * h_scale, smp.pos.z),
              hannah_hairline_margin_01(*this, cfg, smp.pos));
          const V3 back_dir = norm3(V3{0.0f, 0.22f, -0.97f} - smp.nrm * dot3(V3{0.0f, 0.22f, -0.97f}, smp.nrm));
          const float fg_r = rand01(gseed + 29u);
          // Tight positive-only hairline feathering on young Hannah (closes 20 mm bare forehead stipple band!).
          const float setback_m = front_edge * (is_hannah_young_ponytail(*this, cfg) ? eval_hannah_frontal_setback_m(gseed, h_scale, true) : ((is_ponytail_sleek ? (-0.0048f + 0.0168f * std::pow(fg_r, 0.88f)) : (0.0018f + 0.0042f * fg_r)) * h_scale));
          const float sink_m = (cfg.gather != GatherKind::None)
                                   ? ((0.00012f + 0.00018f * front_edge) * h_scale)
                                   : ((0.00075f + 0.00045f * front_edge) * h_scale);
          V3 g_root = smp.pos + female_hairline_arch(smp.pos, smp.nrm) + back_dir * setback_m - smp.nrm * sink_m;
          if (cfg.gather == GatherKind::HighPonytail) g_root = snap_skull(g_root, (is_hannah_young_ponytail(*this, cfg) ? 0.00028f : -0.00028f) * h_scale);
          build_scalp_spine(smp.ref_vi, g_root, gseed, false, 1.0f, guide_spine);
          if (guide_spine.size() < 3u) continue;
          // Preserve styled side-swept male coifs (`cfg.gravity <= 0.48`) from over-sagging XPBD gravity!
          if (cfg.gather == GatherKind::None && cfg.gravity > 0.48f) {
            apply_xpbd_to_spine(guide_spine, gseed, 0.85f + 0.35f * eff_curl);
            if (!opt.preserve_morph_topology && !is_kira_waves && guide_spine.size() >= 4u) {
              const float c2n = clamp01((head_c.y + 0.12f * h_scale - g_root.y) / (0.24f * h_scale));
              refine_strand_polyline_full_length(guide_spine, fl_coll, fl_spec, gseed, gseed, 0.30f, c2n, false);
            }
          }

          const size_t gn = guide_spine.size();
          // Fuller continuous silky lock ribbons on sleek brushed-back ponytails (`0.56x`, closes pink crown gaps!)
          const float gather_cohesion = is_ponytail_sleek ? 0.56f : 1.0f;
          const float clump_rad = (0.0038f + 0.0022f * rand01(gseed + 19u)) * gather_cohesion * (1.0f - 0.38f * hair_wet) *
                                  (1.0f - 0.36f * front_edge) * h_scale;
          const float lock_twist = rand_signed(gseed + 23u) * (0.65f + 1.45f * eff_curl);
          // Phase-locked macro combed-ribbon balayage: sunlit crests vs deeper cool-ash combed tension grooves.
          const float g_phi = std::atan2(g_root.x, g_root.z - head_c.z + 1e-4f);
          float g_lf = 0.0f;
          float g_crest = 0.0f;
          if (is_ponytail_sleek) {
            eval_ponytail_combed_ribbon(g_phi, g_lf, g_crest);
          }
          const float macro_balayage = is_ponytail_sleek
                                           ? ((is_hannah_young_ponytail(*this, cfg) ? (0.14f * g_crest + 0.05f * rand_signed(gseed + 41u)) : (0.13f * g_crest)) + 0.05f * std::sin(g_phi * 7.0f + 0.9f))
                                           : 0.0f;
          for (int ci = 0; ci < children_per_guide; ++ci) {
            const uint32_t cseed = gseed ^ static_cast<uint32_t>((ci + 1) * 374761393u);
            const bool is_fly = (ci >= children_per_guide - 2 && rand01(cseed + 4u) < cfg.flyaway_frac * 2.1f);
            const float ca0 = (static_cast<float>(ci) + rand01(cseed + 1u) * 0.85f) /
                              static_cast<float>(children_per_guide) * 2.0f * kPi;
            const float cr0 = clump_rad * (0.32f + 0.68f * std::sqrt(rand01(cseed + 2u)));
            const float len_frac = is_fly ? 1.0f : (0.84f + 0.16f * rand01(cseed + 3u));
            const float radial_depth_ao = is_ponytail_sleek ? (0.045f * std::sin(ca0)) : 0.0f;
            const float child_lum = macro_balayage + radial_depth_ao + rand_signed(cseed + 7u) * (is_ponytail_sleek ? 0.11f : 0.13f);
            // Subtle secondary sub-clump split near tips (feathers locks into fine salon wisps instead of blunt ends!)
            const float tip_splay = rand_signed(cseed + 13u) * 0.0016f * h_scale;
            // Phase H58: Feather posterior/nape roots cleanly (`root_feather = 0.42`) while keeping frontal
            // forehead hairline clumps broad & overlapping (`1.18`, zero dark comb-teeth sawtooth gaps!).
            const bool is_nape_root = (g_root.z < head_c.z + 0.022f * h_scale || std::fabs(g_root.x) > 0.044f * h_scale);
            const float root_stagger = is_ponytail_sleek
                                           ? (is_hannah_young_ponytail(*this, cfg) ? eval_hannah_child_root_stagger_m(cseed, front_edge, h_scale) : (rand_signed(cseed + 17u) * (is_nape_root ? 0.0054f : (0.0062f + 0.0052f * front_edge)) * h_scale))
                                           : 0.0f;

            child_spine.clear();
            child_spine.reserve(gn);
            for (size_t k = 0; k < gn; ++k) {
              const float t = static_cast<float>(k) / static_cast<float>(gn - 1u);
              const V3 tang = norm3((k == 0u) ? (guide_spine[1] - guide_spine[0])
                                              : ((k + 1u == gn) ? (guide_spine[gn - 1u] - guide_spine[gn - 2u])
                                                                : (guide_spine[k + 1u] - guide_spine[k - 1u])));
              const V3 rad_n = norm3(guide_spine[k] - head_c);
              const V3 b_lat = norm3(cross3(tang, rad_n));
              const V3 b_nrm = norm3(cross3(b_lat, tang));

              const float root_feather = is_ponytail_sleek
                                             ? (is_nape_root ? (0.48f + 0.52f * smoothstep01(0.0f, 0.22f, t))
                                                             : ((is_hannah_young_ponytail(*this, cfg) ? (1.52f + 0.28f * front_edge) : (1.36f + 0.22f * front_edge)) - (is_hannah_young_ponytail(*this, cfg) ? (0.52f + 0.28f * front_edge) : (0.36f + 0.22f * front_edge)) * smoothstep01(0.0f, 0.28f, t)))
                                             : 1.0f;
              const float clump_env = is_fly ? (0.85f + 0.72f * t) : (root_feather * (1.0f - 0.72f * std::pow(t, 0.84f)));
              const float ang = ca0 + lock_twist * t;
              const float r_lat = cr0 * clump_env * 1.15f;
              const float r_rad = cr0 * clump_env * 0.60f;
              const float splay_t = smoothstep01(0.60f, 1.0f, t);
              const float stag_w = 1.0f - smoothstep01(0.0f, 0.35f, t);
              V3 q = guide_spine[k] + tang * (root_stagger * stag_w) +
                     b_lat * (std::cos(ang) * r_lat + tip_splay * splay_t) +
                     b_nrm * ((std::sin(ang) * r_rad) + (is_fly ? (is_ponytail_sleek ? 0.0013f : 0.0028f) * std::sin(t * kPi) * h_scale : 0.0f));
              if (k > 0u && len_frac < 0.99f) {
                q = guide_spine[k - 1u] + (q - guide_spine[k - 1u]) * len_frac;
              }
              if (q.y > head_c.y - 0.130f * h_scale) {
                q = deflect_around_auricles(q);
                if (k > 0u || !is_ponytail_sleek) {
                  q = collider.push_outside(q, (is_ponytail_sleek ? 0.00110f : (k == 0u ? 0.00020f : 0.00140f)) * h_scale);
                }
              }
              // Keep tapered male child tips neatly trimmed above earlobes (ZERO dark tendrils below Lukas's ear!)
              if (cfg.gather == GatherKind::None && cfg.len_back_m < 0.075f &&
                  q.z < ear_z_ant + 0.022f * h_scale && std::fabs(q.x) > 0.032f * h_scale) {
                const float min_ch_y = ear_min_y + 0.007f * h_scale;
                if (q.y < min_ch_y) q.y = min_ch_y;
              }
              child_spine.push_back(q);
            }
            if (is_ponytail_sleek && child_spine.size() >= 4u) {
              for (size_t k = 1u; k + 1u < child_spine.size(); ++k) {
                const V3 q_mid = (child_spine[k - 1u] + child_spine[k]) * 0.5f;
                const V3 q_md = deflect_around_auricles(q_mid);
                const V3 dm = q_md - q_mid;
                if (len3(dm) > 0.0003f * h_scale) {
                  child_spine[k] = deflect_around_auricles(child_spine[k] + dm * 1.10f);
                }
              }
            }
            const uint8_t c_mat = pick_strand_mat(cseed, child_spine[0], false);
            const float r_child = cfg.strand_rad_m * (is_fly ? (is_ponytail_sleek ? 0.16f : 0.18f)
                                                             : ((is_ponytail_sleek ? (0.26f + 0.10f * rand01(cseed + 9u))
                                                                                   : ((is_swept_male ? 0.25f : 0.28f) + 0.09f * rand01(cseed + 9u))))) *
                                  (1.0f - (is_ponytail_sleek ? 0.44f : 0.26f) * front_edge) * shaft_scale * h_scale;
            emit_tapered_strand_tube(
                scalp_mesh, child_spine, r_child, is_fly ? 1.0f : 1.32f, c_mat, 4u, 4u, 1.0f,
                0.40f, is_fly ? 0.96f : 0.90f, child_lum, false);
            // Phase H3 Native BVH Hair Fibers: replace each coarse triangle child ribbon with 3 true cylindrical
            // 55-95 um micro-fibers (`~42,000+` native strands on Hannah's head -> ZERO polygon ribbon faceting!)
            if (is_fly) {
              emit_native_hair_curve(scalp_mesh, child_spine,
                                     is_hannah_young_ponytail(*this, cfg) ? std::clamp(r_child * 0.72f, 0.0000255f * shaft_scale * h_scale, 0.000038f * shaft_scale * h_scale) : (is_ponytail_sleek ? std::min(r_child * 0.68f, 0.000038f * shaft_scale * h_scale) : (r_child * 0.85f)),
                                     c_mat, 4u, 4u, 1.0f, is_hannah_young_ponytail(*this, cfg) ? 0.60f : 0.44f, is_hannah_young_ponytail(*this, cfg) ? 0.75f : (is_ponytail_sleek ? 0.84f : 0.97f), child_lum);
            } else {
              std::vector<V3> sub_sp;
              sub_sp.resize(child_spine.size());
              const float sub_r = std::clamp(r_child * (is_ponytail_sleek ? 0.50f : 0.56f),
                                             (is_ponytail_sleek ? 0.000042f : 0.000042f) * h_scale,
                                             (is_ponytail_sleek ? 0.000084f : 0.000105f) * h_scale);
              for (int sf = 0; sf < 3; ++sf) {
                const uint32_t sf_seed = cseed ^ static_cast<uint32_t>((sf + 1) * 2654435761u);
                const float sf_ang = static_cast<float>(sf) * (2.0f * kPi / 3.0f) + rand01(sf_seed + 1u) * 1.4f;
                const float sf_off = (0.00020f + 0.00034f * rand01(sf_seed + 2u)) * h_scale;
                const float sf_lum = clampf(child_lum + rand_signed(sf_seed + 3u) * 0.12f, -0.22f, 0.24f);
                const float sf_ph = rand01(sf_seed + 4u) * 2.0f * kPi;
                for (size_t k = 0; k < child_spine.size(); ++k) {
                  const float tk = static_cast<float>(k) / static_cast<float>(std::max<size_t>(1u, child_spine.size() - 1u));
                  const V3 tang_s = norm3((k == 0u) ? (child_spine[1] - child_spine[0])
                                                    : ((k + 1u == child_spine.size()) ? (child_spine[k] - child_spine[k - 1u])
                                                                                      : (child_spine[k + 1u] - child_spine[k - 1u])));
                  const V3 rn_s = norm3(child_spine[k] - head_c);
                  const V3 bl_s = norm3(cross3(tang_s, rn_s));
                  const V3 bn_s = norm3(cross3(bl_s, tang_s));
                  const float env_s = 0.45f + 0.75f * std::sin(tk * kPi);
                  const float wave_s = std::sin(tk * 2.6f * kPi + sf_ph) * 0.00016f * h_scale;
                  V3 qs = child_spine[k] + bl_s * (std::cos(sf_ang) * sf_off * env_s + wave_s) +
                          bn_s * (std::sin(sf_ang) * sf_off * 0.55f * env_s);
                  if (qs.y > head_c.y - 0.130f * h_scale && (k > 0u || !is_ponytail_sleek)) {
                    qs = collider.push_outside(qs, (k == 0u ? 0.00028f : 0.00095f) * h_scale);
                  }
                  sub_sp[k] = qs;
                }
                emit_native_hair_curve(scalp_mesh, sub_sp, sub_r, c_mat, 4u, 4u, 1.0f,
                                       is_hannah_young_ponytail(*this, cfg) ? (0.53f + 0.08f * front_edge) : (is_ponytail_sleek ? (0.40f + 0.11f * front_edge) : 0.40f), is_hannah_young_ponytail(*this, cfg) ? 0.76f : (is_ponytail_sleek ? 0.82f : 0.90f), sf_lum);
              }
            }
            ++res.scalp_strands;
          }
        }

        // Layer B2 (Stage 4.21 + 4.37 Narrow Natural Parting Seam): 540 crossing parting-zone root ribbons
        // Skip on pulled-back `HighPonytail` (a pulled-back ponytail has NO center part; previously Layer B2 bypassed
        // `female_hairline_arch` and created the sharp downward V-spike widow's peak on Hannah's center forehead!)
        if (!parting_samp.empty() && cfg.gather != GatherKind::HighPonytail && !is_lukas_sweep) {
          const bool seal_part = (is_kira_waves || cfg.gather == GatherKind::SideBraid);
          const size_t n_part = static_cast<size_t>(std::max(180.0f, (is_kira_waves ? 1800.0f : (seal_part ? 1400.0f : 540.0f)) * dens_sc));
          for (size_t pi = 0; pi < n_part; ++pi) {
            const uint32_t pseed = 0x9A87u + static_cast<uint32_t>(pi * 2654435761u);
            const auto smp = parting_samp.sample(pseed, f_pos, f_nrm, atlas->follicles.data(), 0u);
            const float pull_frac = seal_part ? 0.22f : 0.42f;
            const float pull_x = cfg.part_x * h_scale + (smp.pos.x - cfg.part_x * h_scale) * pull_frac +
                                 rand_signed(pseed + 9u) * (seal_part ? 0.0044f : 0.0028f) * h_scale;
            V3 rp{pull_x, smp.pos.y, smp.pos.z};
            if (is_kira_waves || cfg.gather == GatherKind::SideBraid) rp = rp + female_hairline_arch(smp.pos, smp.nrm);
            rp = collider.push_outside(rp, (seal_part ? 0.00060f : -0.00045f) * h_scale);
            build_scalp_spine(smp.ref_vi, rp, pseed, false, 0.38f + 0.22f * rand01(pseed + 3u), spine);
            const uint8_t p_mat = pick_strand_mat(pseed, rp, false);
            emit_tapered_strand_tube(
                scalp_mesh, spine, cfg.strand_rad_m * (is_kira_waves ? (0.76f + 0.24f * rand01(pseed + 5u))
                                                                     : (seal_part ? (0.50f + 0.16f * rand01(pseed + 5u)) : (0.56f + 0.18f * rand01(pseed + 5u)))) * shaft_scale * h_scale,
                1.72f, p_mat, 4u, 4u, 1.0f, 0.38f, 0.80f, rand_signed(pseed + 7u) * 0.08f, !seal_part);
            if (seal_part && spine.size() >= 3u) {
              for (int sub = 0; sub < 3; ++sub) {
                const uint32_t ss = pseed ^ static_cast<uint32_t>((sub + 1) * 2246822519u);
                std::vector<V3> sub_p = spine;
                const float ox = rand_signed(ss + 1u) * 0.0014f * h_scale;
                for (size_t k = 0; k < sub_p.size(); ++k) sub_p[k].x += ox;
                emit_native_hair_curve(
                    scalp_mesh, sub_p, (0.000095f + 0.000050f * rand01(ss + 9u)) * shaft_scale * h_scale,
                    p_mat, 4u, 4u, 1.0f, 0.38f, 0.82f, rand_signed(ss + 7u) * 0.12f);
              }
            }
            ++res.scalp_strands;
          }
        }

        // Layer B3 (Stage 4.33 + Phase F5 Ultra-Fine Silky Frontal Hairline Feather Band):
        // 1,600 overlapping fine root-feathered ribbons dissolve ALL choppy vertical barcode teeth on Hannah!
        if (!hairline_samp.empty()) {
          const bool yh_hl = is_hannah_young_ponytail(*this, cfg);
          const size_t n_front = static_cast<size_t>(std::max(260.0f, (yh_hl ? 1400.0f : (is_ponytail_sleek ? 1300.0f : (is_kira_waves ? 1900.0f : (is_lukas_sweep ? 920.0f : 1100.0f)))) * dens_sc));
          for (size_t fi = 0; fi < n_front; ++fi) {
            const uint32_t fseed = 0xF10Du + static_cast<uint32_t>(fi * 2246822519u);
            const auto smp = hairline_samp.sample(fseed, f_pos, f_nrm, atlas->follicles.data(), 0u);
            const V3 back_t = norm3(V3{0.0f, 0.24f, -0.97f} - smp.nrm * dot3(V3{0.0f, 0.24f, -0.97f}, smp.nrm));
            const float jb_max = is_lukas_sweep ? 0.0068f : (yh_hl ? 0.0155f : (is_ponytail_sleek ? 0.0170f : 0.0140f));
            const float jb_exp = is_lukas_sweep ? 0.85f : (yh_hl ? 0.82f : (is_ponytail_sleek ? 0.84f : 0.76f));
            const float jb_base = yh_hl ? -0.0010f : (is_ponytail_sleek ? -0.0065f : (is_lukas_sweep ? 0.0004f : 0.0005f));
            const float jitter_b = (jb_base + jb_max * std::pow(rand01(fseed + 13u), jb_exp)) * h_scale;
            V3 rp = smp.pos + female_hairline_arch(smp.pos, smp.nrm) + back_t * jitter_b - smp.nrm * (0.00055f * h_scale);
            if (cfg.gather == GatherKind::HighPonytail || is_kira_waves) rp = snap_skull(rp, (yh_hl ? 0.00050f : (is_ponytail_sleek ? -0.00025f : 0.00038f)) * h_scale);
            build_scalp_spine(smp.ref_vi, rp, fseed, false, 0.44f + 0.22f * rand01(fseed + 3u), spine);
            const uint8_t f_mat = pick_strand_mat(fseed, rp, false);
            const float f_rad = cfg.strand_rad_m * (is_ponytail_sleek ? (0.10f + 0.05f * rand01(fseed + 5u)) : (0.24f + 0.15f * rand01(fseed + 5u))) * shaft_scale * h_scale;
            emit_tapered_strand_tube(
                scalp_mesh, spine, f_rad, is_ponytail_sleek ? 1.35f : 1.55f, f_mat, 4u, 4u, 1.0f,
                yh_hl ? 0.58f : (is_ponytail_sleek ? 0.42f : 0.52f), yh_hl ? 0.76f : (is_ponytail_sleek ? 0.72f : 0.84f), rand_signed(fseed + 7u) * 0.06f, !is_native_fine_under);
            if (is_native_fine_under && spine.size() >= 3u) {
              emit_native_hair_curve(
                  scalp_mesh, spine, (yh_hl ? (0.000027f + 0.000012f * rand01(fseed + 9u)) : (is_ponytail_sleek ? (0.000026f + 0.000016f * rand01(fseed + 9u)) : (0.000034f + 0.000018f * rand01(fseed + 9u)))) * shaft_scale * h_scale,
                  f_mat, 4u, 4u, 1.0f, yh_hl ? 0.58f : (is_ponytail_sleek ? 0.42f : 0.50f), yh_hl ? 0.76f : (is_ponytail_sleek ? 0.72f : 0.82f), rand_signed(fseed + 7u) * 0.06f);
            }
            ++res.scalp_strands;
          }
        }

        // Layer C (Phase F2/F5 Geodesic Forehead Baby-Hairs): silky curved frontal baby hairs
        // sweeping smoothly laterally & backward along the oval hairline (ZERO sub-pixel forehead dots!).
        if (!hairline_samp.empty()) {
          const bool yh_c = is_hannah_young_ponytail(*this, cfg);
          const size_t n_baby = static_cast<size_t>(std::max(240.0f, (yh_c ? 360.0f : (is_ponytail_sleek ? 1100.0f : (is_lukas_sweep ? 260.0f : 960.0f))) * dens_sc));
          for (size_t bi = 0; bi < n_baby; ++bi) {
            const uint32_t bseed = 0xBABEu + static_cast<uint32_t>(bi * 3266489917u);
            const auto smp = hairline_samp.sample(bseed, f_pos, f_nrm, atlas->follicles.data(), 0u);
            const float wave_jit = std::sin(smp.pos.x * 115.0f) * 0.0014f * h_scale +
                                   rand_signed(bseed + 15u) * 0.0022f * h_scale;
            const V3 back_c = norm3(V3{0.0f, 0.35f, -0.94f} - smp.nrm * dot3(V3{0.0f, 0.35f, -0.94f}, smp.nrm));
            const float fwd_feather = yh_c ? (-0.0038f + 0.0155f * std::pow(rand01(bseed + 18u), 0.82f)) * h_scale : (is_ponytail_sleek ? (-0.0075f + 0.0165f * std::pow(rand01(bseed + 18u), 0.82f)) * h_scale : (0.0014f + 0.0028f * rand01(bseed + 12u)) * h_scale);
            V3 r0 = smp.pos + female_hairline_arch(smp.pos, smp.nrm) + back_c * fwd_feather +
                    V3{0.0f, wave_jit, 0.0f} - smp.nrm * (0.00020f * h_scale);
            if (cfg.gather == GatherKind::HighPonytail || is_kira_waves) r0 = snap_skull(r0, (yh_c ? 0.00050f : (is_ponytail_sleek ? -0.00022f : 0.00028f)) * h_scale);
            const float sx = std::tanh((r0.x - eff_part_x) / (0.014f * h_scale));
            const V3 slerp_tan = norm3(geodesic_slerp_dir(norm3(r0 - head_c), norm3(tie_pt - head_c), 0.05f) - norm3(r0 - head_c));
            const V3 flow_raw = (cfg.gather != GatherKind::None)
                                    ? norm3(slerp_tan * 0.62f + V3{sx * (yh_c ? 0.62f : 0.58f), yh_c ? 0.44f : 0.14f, yh_c ? -0.64f : -0.68f} * 0.38f)
                                    : V3{sx * 0.48f - eff_sweep_side * 0.42f + rand_signed(bseed + 3u) * 0.20f,
                                         0.18f - 0.12f * cfg.gravity + rand_signed(bseed + 8u) * 0.10f,
                                         -0.88f - 0.25f * cfg.sweep_back};
            const float blen = (yh_c ? (0.0260f + 0.0220f * rand01(bseed + 4u))
                                     : (is_ponytail_sleek ? (0.0155f + 0.0145f * rand01(bseed + 4u))
                                                          : ((is_lukas_sweep ? 0.0055f : 0.0080f) + 0.0095f * rand01(bseed + 4u)))) * h_scale;
            const float scurve = rand_signed(bseed + 6u) * 0.0018f * h_scale;
            spine.clear();
            spine.push_back(r0);
            V3 cur_b = r0;
            const float step_b = blen / 4.0f;
            for (int k = 1; k <= 4; ++k) {
              const float u = static_cast<float>(k) / 4.0f;
              const V3 sn = norm3(cur_b - collider.center);
              const V3 tang = norm3(flow_raw - sn * dot3(flow_raw, sn));
              const V3 lat_b = norm3(cross3(tang, sn));
              V3 q = cur_b + tang * step_b + lat_b * (scurve * std::sin(u * 1.45f * kPi) * 0.25f);
              const V3 qd = q - collider.center;
              const float qr = len3(qd);
              if (qr > 1e-4f) {
                const V3 qdir = qd * (1.0f / qr);
                q = collider.center + qdir * (collider.query_radius(qdir) + ((yh_c ? 0.00052f : 0.00022f) + 0.00048f * std::sin(u * kPi)) * h_scale);
              }
              spine.push_back(q);
              cur_b = q;
            }
            const uint8_t b_mat = pick_strand_mat(bseed, r0, false);
            const float b_rad = (is_ponytail_sleek ? (0.000028f + 0.000014f * rand01(bseed + 10u))
                                                   : (0.000062f + 0.000034f * rand01(bseed + 10u))) * shaft_scale * h_scale;
            // Soft ash-blonde root AO dissolves the hairline naturally without any pale fuzz band!
            emit_tapered_strand_tube(
                scalp_mesh, spine, b_rad, 1.05f, b_mat, 4u, 4u, 1.0f,
                yh_c ? 0.62f : (is_ponytail_sleek ? 0.43f : 0.52f), yh_c ? 0.75f : (is_ponytail_sleek ? 0.68f : 0.80f), rand_signed(bseed + 5u) * 0.05f, !is_native_fine_under);
            if (is_native_fine_under && spine.size() >= 3u) {
              emit_native_hair_curve(
                  scalp_mesh, spine, (yh_c ? (0.0000238f + 0.0000072f * rand01(bseed + 14u)) : (is_ponytail_sleek ? (0.000018f + 0.000011f * rand01(bseed + 14u)) : (0.000028f + 0.000016f * rand01(bseed + 14u)))) * shaft_scale * h_scale,
                  b_mat, 4u, 4u, 1.0f, yh_c ? 0.62f : (is_ponytail_sleek ? 0.52f : 0.54f), yh_c ? 0.75f : 0.84f, rand_signed(bseed + 5u) * 0.05f);
            }
            ++res.scalp_strands;
          }
        }

        // Layer C2 (Stage 4.35 + Phase H35/K22 Pre-Auricular Sideburn & Temple Baby-Hair Feather Sweep):
        // Smooth skull-hugging temple hair extending cleanly down to the upper ear helix on Hannah (100% fills the
        // pre-auricular bare notch!) AND delicate wispy espresso temple baby-hairs feathering Kira's sunlit temples!
        {
          std::vector<uint32_t> temp_verts;
          temp_verts.reserve(512u);
          const bool is_pt_temp = (cfg.gather == GatherKind::HighPonytail || cfg.gather == GatherKind::SideBraid);
          const bool is_kira_temp = (style == HairStylePreset::KiraWavyEspresso);
          for (size_t i = 0; i < nv; ++i) {
            if (is_in_auricle_exclusion(static_cast<uint32_t>(i))) continue;
            const V3& p = f_pos[i];
            if (is_kira_temp) {
              if (std::fabs(p.x) > 0.048f * h_scale &&
                  p.y >= ear_max_y - 0.010f * h_scale && p.y <= ear_max_y + 0.062f * h_scale &&
                  p.z >= ear_z_ant + 0.004f * h_scale && p.z <= ear_z_ant + 0.046f * h_scale &&
                  atlas->follicles[i * 4u] >= 4u) {
                temp_verts.push_back(static_cast<uint32_t>(i));
              }
            } else if (is_lukas_sweep) {
              // Lukas #01 short tapered masculine sideburn: clean pre-auricular strip above mid-ear!
              if (std::fabs(p.x) > 0.055f * h_scale &&
                  p.y >= ear_max_y - 0.006f * h_scale && p.y <= ear_max_y + 0.056f * h_scale &&
                  p.z >= ear_z_ant - 0.001f * h_scale && p.z <= ear_z_ant + 0.036f * h_scale &&
                  atlas->follicles[i * 4u] >= 32u) {
                temp_verts.push_back(static_cast<uint32_t>(i));
              }
            } else if (std::fabs(p.x) > (is_pt_temp ? 0.044f : 0.052f) * h_scale &&
                       p.y >= (is_hannah_young_ponytail(*this, cfg) ? (ear_max_y - 0.012f * h_scale)
                                                                    : (cfg.gather == GatherKind::HighPonytail ? (ear_max_y - 0.001f * h_scale) : (is_pt_temp ? (ear_max_y - 0.005f * h_scale) : (ear_min_y + 0.012f * h_scale)))) &&
                       p.y <= ear_max_y + 0.058f * h_scale &&
                       p.z >= ear_z_ant - (cfg.gather == GatherKind::HighPonytail ? 0.004f : (is_pt_temp ? 0.006f : -0.002f)) * h_scale &&
                       p.z <= (is_hannah_young_ponytail(*this, cfg) ? hannah_temple_front_z(*this, p.y) : (ear_z_ant + (is_pt_temp ? (0.012f + 0.020f * clamp01((p.y - ear_max_y) / (0.044f * h_scale))) : 0.046f) * h_scale)) &&
                       (is_hannah_young_ponytail(*this, cfg) || atlas->follicles[i * 4u] >= (is_pt_temp ? 48u : 24u))) {
              temp_verts.push_back(static_cast<uint32_t>(i));
            }
          }
          if (!temp_verts.empty()) {
            const size_t n_temp = static_cast<size_t>(
                std::max(40.0f, (is_pt_temp ? 780.0f : (is_kira_temp ? 320.0f : (is_lukas_sweep ? 160.0f : 280.0f))) * dens_sc));
            for (size_t ti = 0; ti < n_temp; ++ti) {
              const uint32_t tseed = 0x51DEu + static_cast<uint32_t>(ti * 2654435761u);
              const uint32_t vi = temp_verts[(ti * 374761393u) % temp_verts.size()];
              const V3 rn = f_nrm[vi];
              const V3 ju = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
              const V3 jv = norm3(cross3(rn, ju));
              const V3 r0 = f_pos[vi] + ju * (rand_signed(tseed + 1u) * 0.0026f * h_scale) +
                            jv * (rand_signed(tseed + 2u) * 0.0030f * h_scale) - rn * (0.00018f * h_scale);
              const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
              // Phase H54 Soft Pre-Auricular Temple & Sideburn Feathering (zero stiff vertical wire spikes!)
              const bool is_ear_wisp = (is_pt_temp && (ti % 5u == 0u) && r0.y < ear_max_y + 0.022f * h_scale);
              const V3 to_tie_g = norm3(tie_pt - r0);
              const V3 raw_dir = is_kira_temp
                                     ? norm3(V3{sx * 0.16f, -0.36f + rand_signed(tseed + 5u) * 0.16f, -0.88f})
                                     : (is_lukas_sweep
                                            ? norm3(V3{sx * 0.08f, -0.86f, -0.44f + rand_signed(tseed + 5u) * 0.12f})
                                            : (is_ear_wisp
                                                   ? norm3(to_tie_g * 0.82f + V3{-sx * 0.08f, 0.10f, -0.78f} * 0.18f)
                                                   : (is_pt_temp
                                                          ? norm3(to_tie_g * 0.88f + V3{-sx * 0.08f, 0.18f, -0.78f} * 0.12f)
                                                          : norm3(V3{sx * 0.05f, -0.95f, -0.18f}))));
              const float tlen = (is_kira_temp ? (0.016f + 0.020f * rand01(tseed + 3u))
                                               : (is_lukas_sweep ? (0.0052f + 0.0068f * rand01(tseed + 3u))
                                                                 : (is_ear_wisp ? (0.012f + 0.014f * rand01(tseed + 3u))
                                                                                : (cfg.gather == GatherKind::HighPonytail ? (0.028f + 0.026f * rand01(tseed + 3u))
                                                                                                                          : (is_pt_temp ? (0.018f + 0.026f * rand01(tseed + 3u))
                                                                                                                                        : (0.008f + 0.012f * rand01(tseed + 3u))))))) * h_scale;
              const float sway = rand_signed(tseed + 4u) * (cfg.gather == GatherKind::HighPonytail ? 0.0022f : 0.0012f) * h_scale;
              spine.clear();
              spine.push_back(r0);
              V3 cur_t = r0;
              constexpr int kTSeg = 6;
              const float step_t = tlen / static_cast<float>(kTSeg);
              for (int k = 1; k <= kTSeg; ++k) {
                const float u = static_cast<float>(k) / static_cast<float>(kTSeg);
                const V3 sn = norm3(cur_t - collider.center);
                const V3 tang = norm3(raw_dir - sn * dot3(raw_dir, sn));
                const V3 lat = norm3(cross3(tang, sn));
                V3 q = cur_t + tang * step_t + lat * (sway * std::sin(u * kPi) / static_cast<float>(kTSeg));
                if (!is_pt_temp && !is_kira_temp && q.z < ear_z_ant + 0.0035f * h_scale) {
                  q.z = ear_z_ant + 0.0035f * h_scale;
                }
                if (is_lukas_sweep) { const float sb_t = clamp01((q.z - ear_z_ant) / (0.018f * h_scale)); const float min_sb_y = ear_max_y + (-0.0085f + 0.0105f * sb_t) * h_scale; if (q.y < min_sb_y) q.y = min_sb_y; }
                q = deflect_around_auricles(q);
                const V3 qd = q - collider.center;
                const float qr = len3(qd);
                if (qr > 1e-4f) {
                  const V3 qdir = qd * (1.0f / qr);
                  const float r_lim = collider.query_radius(qdir) + ((is_pt_temp ? 0.0020f : 0.00045f) + 0.00145f * std::sin(u * kPi)) * h_scale;
                  q = collider.center + qdir * std::min(std::max(qr, r_lim), r_lim + 0.0015f * h_scale);
                }
                spine.push_back(q);
                cur_t = q;
              }
              if (cfg.gather == GatherKind::HighPonytail && spine.size() >= 4u) {
                for (int sm_t = 0; sm_t < 2; ++sm_t) {
                  auto sm = spine;
                  for (size_t k = 1u; k + 1u < spine.size(); ++k) {
                    sm[k] = deflect_around_auricles(spine[k - 1u] * 0.25f + spine[k] * 0.50f + spine[k + 1u] * 0.25f);
                  }
                  spine.swap(sm);
                }
              }
              const uint8_t t_mat = pick_strand_mat(tseed, r0, false);
              const bool is_fine_temp = (is_pt_temp || is_kira_temp);
              const float t_rad = (is_pt_temp ? (0.00032f + 0.00014f * rand01(tseed + 5u))
                                              : (0.00024f + 0.00011f * rand01(tseed + 5u))) * shaft_scale * h_scale;
              emit_tapered_strand_tube(
                  scalp_mesh, spine, t_rad, 1.35f, t_mat, 4u, 4u, 1.0f,
                  0.52f, 0.84f, rand_signed(tseed + 6u) * 0.08f, !is_fine_temp);
              if (is_fine_temp && spine.size() >= 3u) {
                // Phase H12/H35/K22: 2 fine 44-70 um native temple strands (silky Hannah ear-front & Kira temple wisps!)
                for (int tf = 0; tf < 2; ++tf) {
                  const uint32_t ts = tseed ^ static_cast<uint32_t>((tf + 1) * 747796405u);
                  std::vector<V3> tsp = spine;
                  const float tj = rand_signed(ts + 1u) * 0.00065f * h_scale;
                  for (size_t k = 1u; k < tsp.size(); ++k) {
                    tsp[k].y += tj * (static_cast<float>(k) / static_cast<float>(tsp.size() - 1u));
                    tsp[k] = deflect_around_auricles(tsp[k]);
                  }
                  emit_native_hair_curve(
                      scalp_mesh, tsp, (is_ponytail_sleek ? (0.000028f + 0.000014f * rand01(ts + 2u))
                                                          : (0.000044f + 0.000024f * rand01(ts + 2u))) * shaft_scale * h_scale,
                      t_mat, 4u, 4u, 1.0f, is_hannah_young_ponytail(*this, cfg) ? 0.57f : (is_ponytail_sleek ? 0.43f : 0.56f), is_hannah_young_ponytail(*this, cfg) ? 0.74f : (is_ponytail_sleek ? 0.74f : 0.88f), rand_signed(ts + 3u) * 0.07f);
                }
              }
              ++res.scalp_strands;
            }
          }
        }

        // Layer C2B (Phase H45/H47/H54 Geodesic Supra-Auricular & Retro-Auricular Ponytail Sweep):
        // Emits cohesive 50-74 um silky curves following the curved skull geodesic into `tie_pt` (ZERO straight
        // diagonal wires behind ear or triangular V-kinks along lower nape!).
        if (cfg.gather == GatherKind::HighPonytail) {
          const bool yh_r = is_hannah_young_ponytail(*this, cfg);
          std::vector<uint32_t> retro_v;
          retro_v.reserve(1280u);
          for (size_t i = 0; i < nv; ++i) {
            if (is_in_auricle_exclusion(static_cast<uint32_t>(i))) continue;
            const V3& p = f_pos[i];
            if (yh_r && p.z < ear_z_post - 0.004f * h_scale && hannah_nape_hairline_weight(*this, cfg, p) < 0.14f) continue;
            const bool above_ear = (p.y >= ear_max_y + (yh_r ? -0.0035f : 0.001f) * h_scale && p.y <= ear_max_y + 0.044f * h_scale && p.z <= ear_z_ant + 0.006f * h_scale && p.z >= ear_z_post - 0.024f * h_scale && std::fabs(p.x) > 0.042f * h_scale && atlas->follicles[i * 4u] >= (yh_r ? 24u : 64u));
            const bool behind_ear = (p.z <= ear_z_post + (yh_r ? 0.004f : 0.002f) * h_scale && p.y >= ear_min_y + (yh_r ? -0.012f : 0.004f) * h_scale && atlas->follicles[i * 4u] >= (yh_r ? 16u : 72u));
            if ((std::fabs(p.x) > 0.026f * h_scale || (yh_r && p.z <= ear_z_post - 0.010f * h_scale)) && p.y >= ear_min_y + (yh_r ? -0.012f : 0.002f) * h_scale && p.y <= ear_max_y + 0.072f * h_scale && p.z >= ear_z_post - (yh_r ? 0.092f : 0.068f) * h_scale && (above_ear || behind_ear)) {
              retro_v.push_back(static_cast<uint32_t>(i));
              if (above_ear || (behind_ear && (p.z >= ear_z_post - 0.022f * h_scale || (yh_r && p.y < ear_min_y + 0.014f * h_scale)))) retro_v.push_back(static_cast<uint32_t>(i));
            }
          }
          if (!retro_v.empty()) {
            const size_t n_retro = static_cast<size_t>(std::max(180.0f, 3000.0f * dens_sc));
            const V3 u1_r = norm3(tie_pt - head_c);
            for (size_t ri = 0; ri < n_retro; ++ri) {
              const uint32_t rseed = 0x7E70u + static_cast<uint32_t>(ri * 2654435761u);
              const uint32_t vi = retro_v[(ri * 747796405u) % retro_v.size()];
              const V3 rn = f_nrm[vi];
              const V3 ju = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
              const V3 jv = norm3(cross3(rn, ju));
              V3 r0 = f_pos[vi] + ju * (rand_signed(rseed + 1u) * 0.0028f * h_scale) +
                      jv * (rand_signed(rseed + 2u) * 0.0028f * h_scale) - rn * (0.00018f * h_scale);
              r0 = snap_skull(yh_r ? deflect_around_auricles(r0) : r0, (yh_r ? 0.00028f : -0.00025f) * h_scale);
              const V3 d0_r = r0 - head_c;
              const float r0_l = std::max(0.02f, len3(d0_r));
              const V3 u0_r = d0_r * (1.0f / r0_l);
              const float off0_r = std::max(0.0f, r0_l - collider.query_radius(u0_r));
              const float off1_r = std::max(0.0f, len3(tie_pt - head_c) - collider.query_radius(u1_r));
              const float r_phi_occ = std::atan2(r0.x, r0.y - head_c.y + 1e-4f);
              float r_lf = 0.0f;
              float r_crest = 0.0f;
              eval_ponytail_combed_ribbon(r_phi_occ, r_lf, r_crest);
              constexpr int kRS = 9;
              const float wave_ph_r = std::floor(r0.y * 85.0f) * 0.9f + rand_signed(rseed + 3u) * 0.45f;
              spine.clear();
              spine.reserve(kRS + 1);
              spine.push_back(r0);
              for (int k = 1; k <= kRS; ++k) {
                const float u = static_cast<float>(k) / static_cast<float>(kRS);
                const V3 du = geodesic_slerp_dir(u0_r, u1_r, u);
                const float rs_u = collider.query_radius(du);
                const float st_u = u * u * (3.0f - 2.0f * u);
                const float nape_r_hug = yh_r ? (1.0f - smoothstep01(ear_min_y + 0.006f * h_scale, ear_max_y + 0.016f * h_scale, r0.y)) : 0.0f;
                const float eff_st_u = st_u * (1.0f - nape_r_hug + nape_r_hug * st_u);
                const float ridge_r = (r_crest >= 0.0f) ? (r_crest * 0.00085f) : (r_crest * 0.00035f);
                const float loft_u = (0.00055f + (0.00140f + ridge_r) * std::sin(u * kPi)) * (1.0f - 0.65f * nape_r_hug) * smoothstep01(0.0f, 0.28f, u) * h_scale;
                V3 q = head_c + du * (rs_u + off0_r * (1.0f - eff_st_u) + off1_r * eff_st_u + loft_u);
                q = q + ju * ((-r_lf * 0.0034f + std::sin(u * 1.8f * kPi + wave_ph_r) * 0.0011f) * h_scale * std::sin(u * kPi));
                if (u < 0.90f) {
                  q = deflect_around_auricles(q);
                  q = collider.push_outside(q, (0.00032f + (0.00120f * (1.0f - 0.65f * nape_r_hug)) * smoothstep01(0.0f, 0.28f, u)) * h_scale);
                }
                spine.push_back(q);
              }
              for (int sm_i = 0; sm_i < 2 && spine.size() >= 4u; ++sm_i) {
                auto sm = spine;
                for (size_t k = 1u; k + 1u < spine.size(); ++k) {
                  sm[k] = deflect_around_auricles(spine[k - 1u] * 0.25f + spine[k] * 0.50f + spine[k + 1u] * 0.25f);
                }
                spine.swap(sm);
              }
              const uint8_t r_mat = pick_strand_mat(rseed, r0, false);
              if ((ri & 1u) == 0u) { emit_tapered_strand_tube(scalp_mesh, spine, 0.00036f * shaft_scale * h_scale, 1.35f, r_mat, 4u, 4u, 1.0f, yh_r ? 0.48f : 0.40f, yh_r ? 0.74f : 0.78f, 0.08f * r_crest, false); }
              for (int rf = 0; rf < 3; ++rf) {
                const uint32_t fs = rseed ^ static_cast<uint32_t>((rf + 1) * 374761393u);
                std::vector<V3> rsp = spine;
                const float jy = rand_signed(fs + 1u) * 0.00075f * h_scale;
                const float jz = rand_signed(fs + 4u) * 0.00060f * h_scale;
                for (size_t k = 1u; k + 1u < rsp.size(); ++k) {
                  const float sv = std::sin(static_cast<float>(k) / static_cast<float>(rsp.size() - 1u) * kPi);
                  rsp[k].y += jy * sv;
                  rsp[k].z += jz * sv;
                  rsp[k] = deflect_around_auricles(rsp[k]);
                }
                emit_native_hair_curve(
                    scalp_mesh, rsp, (0.000042f + 0.000022f * rand01(fs + 2u)) * shaft_scale * h_scale,
                    r_mat, 4u, 4u, 1.0f, yh_r ? 0.55f : 0.39f, yh_r ? 0.76f : 0.78f, (yh_r ? 0.09f : 0.10f) * r_crest + rand_signed(fs + 3u) * 0.06f);
              }
              ++res.scalp_strands;
            }
          }
        }

        // Layer C3 (Stage 4.40 + Phase H12/K3 Sunlit Backlit Crown & Wind-Tousled Silhouette Flyaway Halo):
        // Gossamer 38-58 um native cylindrical flyaways arching organically above crown, temples & Kira's wavy sides!
        if (!scalp_samp.empty()) {
          const bool is_native_halo = (cfg.gather == GatherKind::HighPonytail || is_kira_waves);
          const float halo_base = (cfg.gather == GatherKind::HighPonytail)
                                      ? 360.0f
                                      : (is_kira_waves ? 340.0f : ((cfg.gather != GatherKind::None) ? 180.0f : (is_lukas_sweep ? 44.0f : 72.0f)));
          const size_t n_halo = static_cast<size_t>(std::max(32.0f, halo_base * dens_sc * (1.0f - 0.55f * hair_wet)));
          for (size_t hi = 0; hi < n_halo; ++hi) {
            const uint32_t hseed = 0x4A10u + static_cast<uint32_t>(hi * 2246822519u);
            const auto smp = scalp_samp.sample(hseed, f_pos, f_nrm, atlas->follicles.data(), 0u);
            const V3 rp = snap_skull(smp.pos + female_hairline_arch(smp.pos, smp.nrm), ((cfg.gather == GatherKind::HighPonytail) ? -0.00022f : 0.00020f) * h_scale);
            build_scalp_spine(smp.ref_vi, rp, hseed, true, 1.04f + 0.14f * rand01(hseed + 7u), spine);
            if (spine.size() < 4u) continue;
            const float rp_front_w = smoothstep01(head_c.z + 0.010f * h_scale, head_c.z + 0.060f * h_scale, rp.z);
            const float bow = ((is_native_halo ? (cfg.gather == GatherKind::HighPonytail ? 0.0010f : 0.0026f) : 0.0008f) +
                               (is_kira_waves ? 0.0115f : (cfg.gather == GatherKind::HighPonytail ? 0.0028f : 0.0014f)) *
                                   std::pow(rand01(hseed + 11u), 1.45f)) * (1.0f - (cfg.gather == GatherKind::HighPonytail ? 0.85f * rp_front_w : 0.0f)) * h_scale;
            const float ph_f = rand01(hseed + 13u) * 2.0f * kPi;
            for (size_t k = 1u; k < spine.size(); ++k) {
              const float u = static_cast<float>(k) / static_cast<float>(spine.size() - 1u);
              const V3 rdir = norm3(spine[k] - head_c);
              const V3 lat = norm3(cross3(rdir, V3{0.0f, 1.0f, 0.0f}));
              const float env = is_kira_waves ? (0.30f + 0.85f * u) : (std::sin(u * kPi) * (0.45f + 0.55f * u));
              const float breeze_x = is_kira_waves ? (rand_signed(hseed + 19u) * 0.014f * u * u * h_scale) : 0.0f;
              spine[k] = spine[k] + rdir * (bow * env) + V3{breeze_x, 0.0f, 0.0f} +
                         lat * (std::sin(u * 4.5f + ph_f) * (is_native_halo ? 0.0032f : 0.0014f) * env * h_scale);
              if (cfg.gather == GatherKind::None && cfg.len_back_m < 0.075f &&
                  spine[k].z < ear_z_ant + 0.022f * h_scale && std::fabs(spine[k].x) > 0.032f * h_scale &&
                  spine[k].y < ear_min_y + 0.007f * h_scale) {
                spine[k].y = ear_min_y + 0.007f * h_scale;
              }
            }
            const uint8_t h_mat = pick_strand_mat(hseed, rp, false);
            if (is_native_halo) {
              const float halo_ao_lo = is_hannah_young_ponytail(*this, cfg) ? 0.61f : ((cfg.gather == GatherKind::HighPonytail) ? 0.46f : 0.68f);
              const float halo_ao_hi = is_hannah_young_ponytail(*this, cfg) ? 0.75f : ((cfg.gather == GatherKind::HighPonytail) ? 0.80f : 0.98f);
              const float halo_r = is_hannah_young_ponytail(*this, cfg)
                                       ? (0.0000255f + 0.0000080f * rand01(hseed + 15u))
                                       : ((cfg.gather == GatherKind::HighPonytail)
                                              ? (0.000022f + 0.000014f * rand01(hseed + 15u))
                                              : (0.000038f + 0.000022f * rand01(hseed + 15u)));
              emit_native_hair_curve(
                  scalp_mesh, spine, halo_r * shaft_scale * h_scale,
                  h_mat, 4u, 4u, 1.0f, halo_ao_lo, halo_ao_hi, rand_signed(hseed + 17u) * 0.12f);
            } else {
              const float h_rad = (0.00012f + 0.00007f * rand01(hseed + 15u)) * shaft_scale * h_scale;
              emit_tapered_strand_tube(
                  scalp_mesh, spine, h_rad, 1.0f, h_mat, 4u, 4u, 1.0f,
                  0.40f, 0.86f, rand_signed(hseed + 17u) * 0.10f);
            }
            ++res.scalp_strands;
          }
        }
      }
    }

    // 1B. Sculpted ponytail / buns / side braid plus 1C face-framing temple wisps
    //     (at 68..95y, softens tight youth ponytail into loose silver nape bun + wispy baby hairs).
    if (ger_bun_w >= 0.01f) {
      build_geriatric_silver_nape_bun_and_wisps(*this, scalp_mesh, tie_pt, ger_bun_w);
      // Feathery translucent frontal & temple silver baby hairs dissolving into wrinkled forehead.
      std::vector<uint32_t> fh_v;
      for (size_t i = 0u; i < nv; ++i) {
        const uint8_t fw = atlas->follicles[i * 4u];
        if (fw >= 56u && fw <= 200u && f_pos[i].z > head_c.z + 0.014f * h_scale &&
            f_pos[i].y > live_eye_l.y + 0.022f * h_scale) fh_v.push_back(static_cast<uint32_t>(i));
      }
      const size_t n_fh = fh_v.empty() ? 0u : static_cast<size_t>(std::max(60.0f, 320.0f * dens_sc));
      std::vector<V3> fh_sp;
      for (size_t fi = 0u; fi < n_fh; ++fi) {
        const uint32_t fs = 0x90F1u + static_cast<uint32_t>(fi * 2654435761u);
        const V3 r0 = snap_skull(f_pos[fh_v[(fi * 747796405u) % fh_v.size()]], 0.00022f * h_scale);
        const V3 dir_b = norm3(V3{(r0.x >= 0.0f ? 1.0f : -1.0f) * (0.48f + 0.30f * rand01(fs + 1u)),
                                  0.14f + 0.18f * rand01(fs + 2u), -0.82f});
        const float blen = (0.012f + 0.016f * rand01(fs + 3u)) * h_scale, ph = rand01(fs + 4u) * 2.0f * kPi;
        fh_sp.clear(); fh_sp.push_back(r0); V3 cur = r0;
        for (int k = 1; k <= 5; ++k) {
          const float u = static_cast<float>(k) * 0.2f;
          const V3 sn = norm3(cur - head_c), tang = norm3(dir_b - sn * dot3(dir_b, sn));
          cur = snap_skull(cur + tang * (blen * 0.20f) + V3{std::sin(u * 1.6f * kPi + ph) * 0.0009f * h_scale, 0.0f, 0.0f},
                           (0.00026f + 0.00085f * std::sin(u * kPi)) * h_scale);
          fh_sp.push_back(cur);
        }
        emit_native_hair_curve(scalp_mesh, fh_sp, (0.000018f + 0.000013f * rand01(fs + 5u)) * shaft_scale * h_scale,
                               pick_strand_mat(fs, r0, false), 4u, 4u, 1.0f, 0.54f, 0.88f, rand_signed(fs + 6u) * 0.10f);
        ++res.scalp_strands;
      }
    } else {
      build_scalp_gather_style(scalp_mesh, cfg, tie_pt);
      build_scalp_temple_wisps(scalp_mesh, cfg);
    }

    // Architectural guarantees: non-penetration outside endocranial core & volumetric canopy self-shadowing.
    clamp_scalp_outside_endocranium(scalp_mesh, skel);
    if (is_hannah_young_ponytail(*this, cfg)) apply_hannah_canopy_self_shadowing(*this, scalp_mesh);
    else apply_scalp_canopy_self_shadowing(scalp_mesh, collider, h_scale, cfg.gather);

    res.total_vertices_added += scalp_mesh.positions.size() / 3u;
    res.total_triangles_added += scalp_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(scalp_mesh));
  }
}

}  // namespace bs::anatomy::hair_detail
