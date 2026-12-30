// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Subcutaneous adipose synthesis: fat-depth viscoelastic relief coupled to live muscle
 * hypertrophy, hard Storchle (2018) non-penetration floors, feathered wrist/ankle/neck cuffs,
 * macroscopic perineal SAT relief and live standing breast-apex auto-locking.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose/adipose_common.h"

#include "anatomy/clean_slate_3d_body.h"
#include "anatomy/envelope_3d_field.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace adipose_detail {

// Forward declaration for clean-slate Hannah upper-body, arms, clavicles, back & bust sculpt
// (defined in `adipose_mammary_and_assembly.cpp` to keep both translation units modular).
void refine_hannah_upper_body_sat(
    std::vector<V3>& pts_sat,
    const std::vector<V3>& nrm_sat,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& is_cuff,
    const std::vector<float>& cuff_w,
    const std::vector<std::vector<uint32_t>>& adj,
    float st_scale,
    std::vector<float>& extra_shadow);

// ---------------------------------------------------------------------------------------------
// 1C/1D. `Adipose_TorsoSubcutaneous` + `Adipose_LimbsGluteal` viscoelastic standing SAT.
//     Starts from the standing ANSUR II + Avsar/Westreich `p_anthro`, couples LIVE muscle
//     hypertrophy/atrophy (`pts_fas` delta) through a fat-depth viscoelastic low-pass filter,
//     enforces a hard Storchle (2018) non-penetration floor, feathers the wrist/ankle/neck cuffs
//     to 1.0 mm and auto-locks the mammary + `a09` cutaway onto the live breast apex.
// ---------------------------------------------------------------------------------------------
void build_subcutaneous_adipose(AttachContext& ctx, EnvelopeContext& env) {
  const BodyGenome& genome = *ctx.genome;
  const AdiposeFasciaOptions& opt = *ctx.opt;
  AdiposeFasciaResult& res = *ctx.res;
  LiveSubstrateGrid& grid = *ctx.grid;
  const physiology::RegionalSatThicknessMm& sat = *ctx.sat;
  const bool is_male = ctx.is_male;
  const float age_y = ctx.age_y;
  const V3 sym_c = ctx.sym_c;
  const bool m_hemi = ctx.m_hemi;
  const bool m_mcut = ctx.m_mcut;
  const bool do_fas = ctx.do_fas;
  const bool do_tor = ctx.do_tor;
  const bool do_mam = ctx.do_mam;
  const bool do_lmb = ctx.do_lmb;
  TissueMeshAccum& acc_fas = *ctx.acc_fas;
  TissueMeshAccum& acc_tor = *ctx.acc_tor;
  TissueMeshAccum& acc_lmb = *ctx.acc_lmb;
  const float mam_rx = ctx.mam_rx;
  const float mam_ry = ctx.mam_ry;
  const float mam_proj = ctx.mam_proj;
  const float ptosis_m = ctx.ptosis_m;
  float& mam_x_off = ctx.mam_x_off;
  float& mam_y_ctr = ctx.mam_y_ctr;
  const EnvelopeAtlas* atlas = env.atlas;
  const size_t nv = env.nv;
  const bool has_v2 = env.has_v2;
  const float st_scale = env.st_scale;
  const float bf = env.bf;
  std::vector<V3>& p_ref = env.p_ref;
  std::vector<V3>& p_anthro = env.p_anthro;
  const std::vector<std::vector<uint32_t>>& adj = env.adj;
  const std::vector<uint8_t>& is_cuff = env.is_cuff;
  const std::vector<uint8_t>& cuff_ring = env.cuff_ring;
  const std::vector<uint8_t>& pr_clean = env.pr_clean;
  const std::vector<uint8_t>& ja_clean = env.ja_clean;
  const std::vector<uint8_t>& jb_clean = env.jb_clean;
  std::vector<V3>& pts_fas = env.pts_fas;
  std::vector<V3>& nrm_fas = env.nrm_fas;
  std::vector<V3>& pts_sat_intact = env.pts_sat_intact;
  auto eval_45_55_offset = [&](float u_norm, float cph, float sph) -> float {
      return gravity_draped_breast_offset(u_norm, cph, sph, is_male, mam_proj);
    };
      // 1D. SUBCUTANEOUS ADIPOSE (`Adipose_TorsoSubcutaneous` + `Adipose_LimbsGluteal`):
      //     In BENV0002 mode: starts directly from standing ANSUR II + Avsar/Westreich `p_anthro`,
      //     couples LIVE underlying muscle hypertrophy/atrophy (`pts_fas` delta) through a fat-depth
      //     viscoelastic low-pass filter, enforces hard Storchle (2018) minimum clearance over `pts_fas`
      //     (ZERO muscle/bone poke-through!), feathers wrist/ankle/neck cuffs smoothly to 1.0 mm, and
      //     auto-locks `Adipose_MammaryCooper` + `a09` cutaway onto the live standing breast apex!
      if (do_tor || do_lmb) {
        std::vector<V3> pts_sat(nv);
        std::vector<float> imf_shadow(nv, 0.0f);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
        std::vector<float> perineal_shadow(nv, 0.0f);
#endif

        if (has_v2) {
          const auto& ph = genome.phenotype;
          std::vector<V3> n_anthro;
          std::vector<float> min_clear(nv, 0.0020f);

          if (has_clean_3d_body_target(genome.preset_id)) {
            // Clean-Slate 3D-Scan-First 4D Bilateral Wendland-C2 RBF Body Synthesis (`clean_slate_3d_body.h`):
            // Starts directly from raw canonical `atlas->pos_female * st_scale` (ZERO legacy supine-MRI patches,
            // ZERO `pts_fas` distortions on arms/shoulders/back, strict `0.0000 mm` cuff drift & bilateral symmetry).
            const CleanSlate3DBodyField cs_field = make_clean_3d_body_field(genome.preset_id);
            std::vector<int> ring_dist(nv, 99);
            for (size_t i = 0; i < nv; ++i) {
              // Lock wrist & ankle cuffs strictly to rigid Skin_Hands/Skin_Feet (`pr_clean != 0`), while allowing
              // the upper neck collar (`pr_clean == 0`) to take full 3D-scan RBF contour (eliminates rear-nape flare!).
              if (is_cuff[i] && pr_clean[i] != 0u) ring_dist[i] = 0;
            }
            for (int r = 1; r <= 6; ++r) {
              for (size_t i = 0; i < nv; ++i) {
                if (ring_dist[i] != 99) continue;
                for (uint32_t nb : adj[i]) {
                  if (ring_dist[nb] == r - 1) { ring_dist[i] = r; break; }
                }
              }
            }
            std::vector<float> cuff_w(nv, 1.0f);
            for (size_t i = 0; i < nv; ++i) {
              const float t = clamp01(static_cast<float>(ring_dist[i]) / 3.5f);
              cuff_w[i] = t * t * (3.0f - 2.0f * t);
            }
            for (size_t i = 0; i < nv; ++i) {
              const V3 pb{
                  atlas->pos_female[i * 3u + 0u] * st_scale,
                  atlas->pos_female[i * 3u + 1u] * st_scale,
                  atlas->pos_female[i * 3u + 2u] * st_scale};
              const int side_hint = (pr_clean[i] == 3u) ? +1 : ((pr_clean[i] == 4u) ? -1 : 0);
              const auto pf = eval_clean_slate_body_frame(pb.x, pb.y, pb.z, st_scale, side_hint);
              const auto d = eval_clean_slate_3d_body_disp(
                  cs_field, pb.x, pb.y, pb.z, pr_clean[i], st_scale, cuff_w[i]);
              pts_sat[i] = V3{pf[0] + d[0], pf[1] + d[1], pf[2] + d[2]};
            }
            for (int fp = 0; fp < 2; ++fp) {
              std::vector<V3> nxt = pts_sat;
              for (size_t i = 0; i < nv; ++i) {
                if (is_cuff[i] || adj[i].empty()) continue;
                V3 avg{0.0f, 0.0f, 0.0f};
                for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                nxt[i] = pts_sat[i] + (avg - pts_sat[i]) * (0.16f * cuff_w[i]);
              }
              pts_sat.swap(nxt);
            }
            for (size_t i = 0; i < nv; ++i) {
              if (pr_clean[i] == 3u && pts_sat[i].x <  0.0050f * st_scale) pts_sat[i].x =  0.0050f * st_scale;
              if (pr_clean[i] == 4u && pts_sat[i].x > -0.0050f * st_scale) pts_sat[i].x = -0.0050f * st_scale;
            }
            n_anthro = compute_mesh_normals(pts_sat, atlas->indices);
            if (genome.preset_id == "hannah_moeller") {
              refine_hannah_upper_body_sat(
                  pts_sat, n_anthro, pr_clean, is_cuff, cuff_w, adj, st_scale, imf_shadow);
              n_anthro = compute_mesh_normals(pts_sat, atlas->indices);
            }
            // Conform `Fascia_DeepInvesting` (`pts_fas`) smoothly INSIDE the clean-slate 3D outer shell (`>= 2.2 mm`)
            // so deep fascia NEVER pokes through sculpted 3D skin/SAT even before full-body `volumetric_shell_adapter`!
            bool fas_adjusted = false;
            for (size_t i = 0; i < nv; ++i) {
              min_clear[i] = 0.0014f * st_scale;
              if (is_cuff[i]) continue;
              const float clr_m = 0.0022f * st_scale;
              const float d_out = dot3(pts_fas[i] - pts_sat[i], n_anthro[i]);
              if (d_out > -clr_m) {
                pts_fas[i] = pts_fas[i] - n_anthro[i] * (d_out + clr_m);
                fas_adjusted = true;
              }
            }
            if (fas_adjusted && do_fas) {
              nrm_fas = compute_mesh_normals(pts_fas, atlas->indices);
              const auto ao_fas = bake_manifold_crevice_ao(pts_fas, nrm_fas, adj, atlas->crease_tether, 0.28f, 92.0f);
              acc_fas.init("FMA20394", "Fascia_DeepInvesting", BoneMaterialKind::DeepFasciaAponeurosis, 58.0f);
              emit_unified_manifold_subset(
                  *atlas, pr_clean, ja_clean, jb_clean, pts_fas, nrm_fas, ao_fas,
                  BoneMaterialKind::DeepFasciaAponeurosis, -1, false, acc_fas);
            }
          } else {
          n_anthro = compute_mesh_normals(p_anthro, atlas->indices);
          // Match divergence-free posterior-trunk direction on `n_anthro` so lumbar/spinal SAT displacement
          // NEVER develops horizontal waist or vertical midline swallowtail folds!
          for (size_t i = 0; i < nv; ++i) {
            if (pr_clean[i] == 0u && p_anthro[i].z < -0.015f * st_scale &&
                p_anthro[i].y > 0.82f * st_scale && p_anthro[i].y < 1.50f * st_scale) {
              n_anthro[i].y *= 0.18f;
              if (p_anthro[i].x > 0.004f * st_scale && n_anthro[i].x < 0.0f) n_anthro[i].x = 0.0f;
              if (p_anthro[i].x < -0.004f * st_scale && n_anthro[i].x > 0.0f) n_anthro[i].x = 0.0f;
              if (len3(n_anthro[i]) > 1e-5f) n_anthro[i] = norm3(n_anthro[i]);
            }
          }
          // Decompose live musculoskeletal displacement relative to lean reference (plus regional
          // skin+lean-SAT baseline offset so average-SMMI adults sit at exact ANSUR II girths!)
          // into macro girth change (`s_macro`) vs fine muscular relief (`s_detail`), with full
          // unclipped 1:1 volume coupling + mass-conservation lean-mass SAT scaling at constant BF%!
          std::vector<float> s_fas_rel(nv, 0.0f);
          std::vector<float> t_anthro(nv, 0.004f);
          const float smmi_cur = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.2, 14.5));
          const float smmi_ref = is_male ? 9.2f : 7.6f;
          // At constant BF%, fat mass scales with lean mass (`m_fat = m_lean * BF/(1-BF)`),
          // producing a subtle physical volume shift proportional to `(smmi/smmi_ref)^0.30 - 1` (0 at baseline!).
          const float smmi_mass_shift_m = (std::pow(smmi_cur / smmi_ref, 0.30f) - 1.0f) * (0.018f + 0.045f * bf) * st_scale;
          for (size_t i = 0; i < nv; ++i) {
            const uint8_t sid = atlas->sat_region_id[i];
            float lean_neutral = 0.0088f * st_scale;
            if (sid == 10u || sid == 11u) lean_neutral = 0.0012f * st_scale;
            else if (sid == 8u || sid == 9u) lean_neutral = 0.0042f * st_scale;
            else if (sid == 4u || sid == 5u) lean_neutral = (is_male ? 0.0135f : 0.0110f) * st_scale;
            s_fas_rel[i] = std::clamp(dot3(pts_fas[i] - p_ref[i], n_anthro[i]) + lean_neutral,
                                      -0.060f * st_scale, 0.068f * st_scale);
            t_anthro[i] = std::max(0.0012f, dot3(p_anthro[i] - pts_fas[i], n_anthro[i]));
          }
          std::vector<float> s_macro = s_fas_rel;
          const int macro_passes = static_cast<int>(std::clamp(std::lround(7.0f + bf * 20.0f), 7L, 16L));
          for (int p = 0; p < macro_passes; ++p) {
            std::vector<float> nxt = s_macro;
            for (size_t i = 0; i < nv; ++i) {
              if (adj[i].empty()) continue;
              float sum = s_macro[i] * 2.0f;
              for (uint32_t nb : adj[i]) sum += s_macro[nb];
              nxt[i] = sum / static_cast<float>(adj[i].size() + 2u);
            }
            s_macro.swap(nxt);
          }

          // Per-vertex minimum clinical Storchle (2018) clearance floor (`>= 0.9 mm` at cuffs,
          // `1.0 mm` distal wrist, `2.6 mm` proximal elbow/forearm, `4.0 mm` posterior lumbar/back +
          // convex-only 1-ring chord sagitta guard -> ZERO lumbar or elbow fascia poke-through while
          // preserving razor-crisp concave spinal/gluteal/inframammary creases!).
          const float liped_l = std::clamp(opt.physio_in.lipedema_severity_01, 0.0f, 1.0f);
          const float eff_cup_delta = std::clamp(static_cast<float>(ph.breast_volume_scale) * opt.physio_in.bra_cup_scale, 0.45f, 2.20f) - 1.0f;
          const float gyn_and = std::clamp(static_cast<float>(ph.gynoid_android_bias), -1.0f, 1.0f);
          const float waist_tap = std::clamp(static_cast<float>(ph.waist_taper_bias), -1.0f, 1.0f);
          const float glute_sc = std::clamp(static_cast<float>(ph.gluteal_projection_scale), 0.65f, 1.55f) - 1.0f;
          const float thigh_sc = std::clamp(static_cast<float>(ph.thigh_fullness_scale), 0.75f, 1.35f) - 1.0f;
          const float b_ptos_b = std::clamp(static_cast<float>(ph.breast_ptosis_bias), -0.50f, 1.50f);
          const float b_up_b   = std::clamp(static_cast<float>(ph.breast_upper_pole_bias), -1.0f, 1.0f);
          const bool is_kira_sat  = (genome.preset_id == "kira_neumann");
          const bool is_lukas_sat = (genome.preset_id == "lukas_weber");

          for (size_t i = 0; i < nv; ++i) {
            const uint8_t pr = pr_clean[i];
            const uint8_t sid = atlas->sat_region_id[i];
            const float lm = static_cast<float>(atlas->landmark_thin[i]) / 255.0f;
            float cuff_f = 1.0f;
            if (cuff_ring[i] == 0u) cuff_f = 0.0f;
            else if (cuff_ring[i] == 1u) cuff_f = 0.28f;
            else if (cuff_ring[i] == 2u) cuff_f = 0.64f;
            else if (cuff_ring[i] == 3u) cuff_f = 0.90f;

            const bool is_lat_deltoid = (p_anthro[i].y > 1.24f * st_scale && std::fabs(p_anthro[i].x) > 0.165f * st_scale);
            const bool is_post_trunk = (pr == 0u && p_anthro[i].z < -0.015f * st_scale &&
                                        p_anthro[i].y > 0.86f * st_scale && p_anthro[i].y < 1.50f * st_scale);
            const bool is_male_groin = (is_male && (pr == 0u || pr == 3u || pr == 4u) &&
                                        std::fabs(p_anthro[i].x) < 0.068f * st_scale &&
                                        p_anthro[i].y > 0.72f * st_scale &&
                                        p_anthro[i].y < sym_c.y + 0.025f * st_scale &&
                                        p_anthro[i].z > -0.030f * st_scale);
            const bool is_fem_groin = (!is_male && (pr == 3u || pr == 4u) &&
                                       std::fabs(p_anthro[i].x) < 0.068f * st_scale &&
                                       p_anthro[i].y > 0.72f * st_scale &&
                                       p_anthro[i].y < 0.85f * st_scale &&
                                       p_anthro[i].z > -0.045f * st_scale);
            float floor_m = 0.0024f;
            if (sid == 10u) {
              // Slender 1.0 mm wrist cuff smoothly rising to 2.6 mm around the high-curvature elbow olecranon!
              const float elb_w = smoothstep01(0.90f * st_scale, 0.99f * st_scale, p_anthro[i].y);
              floor_m = 0.0010f + 0.0016f * elb_w;
            } else if (is_post_trunk) {
              floor_m = 0.0052f;
            } else if (is_male_groin) {
              floor_m = 0.0058f;
            } else if (is_fem_groin) {
              floor_m = 0.0048f;
            } else if (is_lat_deltoid) {
              floor_m = 0.0020f;
            } else if (sid == 8u || sid == 11u) {
              floor_m = 0.0016f;
            } else if (sid == 3u) {
              floor_m = 0.0040f;
            }
            floor_m *= (0.90f + 0.58f * clamp01((bf - 0.12f) / 0.24f));
            const float lm_atten = (is_post_trunk || is_male_groin) ? 0.16f : 0.42f;
            floor_m = floor_m * (1.0f - lm_atten * lm) + ((is_post_trunk || is_male_groin) ? 0.0034f : 0.0011f) * (lm_atten * lm);
            // Convex-only 1-ring chord sagitta guard (covers convex fascial peaks on back/elbow without filling concave grooves!)
            if (!adj[i].empty() && cuff_ring[i] > 1u) {
              float avg_dn = 0.0f;
              for (uint32_t nb : adj[i]) avg_dn += dot3(pts_fas[nb] - pts_fas[i], n_anthro[i]);
              avg_dn /= static_cast<float>(adj[i].size());
              if (avg_dn < -0.0002f) {
                floor_m += std::clamp(-0.62f * avg_dn, 0.0f, 0.0026f);
              }
            }
            if (cuff_ring[i] <= 1u) floor_m = std::min(floor_m, 0.0009f);
            min_clear[i] = floor_m;

            // Smooth C2 female breast weight mask (ZERO rectangular step shelves under the breast!)
            const float bw_y = smoothstep01(1.04f * st_scale, 1.16f * st_scale, p_anthro[i].y) *
                               (1.0f - smoothstep01(1.30f * st_scale, 1.40f * st_scale, p_anthro[i].y));
            const float bw_x = smoothstep01(0.005f * st_scale, 0.042f * st_scale, std::fabs(p_anthro[i].x)) *
                               (1.0f - smoothstep01(0.145f * st_scale, 0.205f * st_scale, std::fabs(p_anthro[i].x)));
            const float bw_z = smoothstep01(0.002f * st_scale, 0.055f * st_scale, p_anthro[i].z);
            const float breast_w = (!is_male && pr == 0u) ? (bw_y * bw_x * bw_z) : 0.0f;

            // Smooth lateral deltoid taper so natural shoulder contour stays slender (no double-counting
            // when live deltoid muscle already protrudes slightly wider than lean reference!)
            const float delt_w = smoothstep01(1.22f * st_scale, 1.32f * st_scale, p_anthro[i].y) *
                                 smoothstep01(0.155f * st_scale, 0.205f * st_scale, std::fabs(p_anthro[i].x));

            const float s_mac = s_macro[i];
            const float s_det = s_fas_rel[i] - s_mac;
            const float det_atten = grid.has_live_muscles
                                        ? (std::exp(-t_anthro[i] / 0.0115f) * (0.36f * (1.0f - 0.92f * breast_w)))
                                        : 0.0f;
            const float out_gain = (1.00f - 0.45f * breast_w) * (1.00f - 0.42f * delt_w);
            const float base_in = (sid == 10u) ? 0.45f : 1.00f;
            const float in_gain = grid.has_live_muscles ? (base_in * (1.0f - 0.94f * breast_w)) : 0.0f;
            const float mass_w = (sid == 10u || sid == 11u) ? 0.15f : (1.00f - 0.85f * breast_w);
            float live_shift = ((s_mac >= 0.0f) ? (s_mac * out_gain) : (s_mac * in_gain))
                               + s_det * det_atten + smmi_mass_shift_m * mass_w * (1.0f - 0.60f * lm);

            if (liped_l > 0.01f && (pr == 3u || pr == 4u || sid == 5u)) {
              live_shift += 0.016f * liped_l * st_scale * smoothstep01(0.14f * st_scale, 0.28f * st_scale, p_anthro[i].y);
            }

            // Parametric Adult Somatotype & Mammary Biodiversity Morphs (exact 0.0 at neutral baseline!)
            if (std::fabs(waist_tap) > 0.01f && pr == 0u) {
              const float wy = std::exp(-std::pow((p_anthro[i].y - 1.085f * st_scale) / (0.068f * st_scale), 2.0f));
              const float lat_w = 0.45f + 0.55f * smoothstep01(0.035f * st_scale, 0.105f * st_scale, std::fabs(p_anthro[i].x));
              live_shift += (-0.018f * waist_tap) * wy * lat_w * st_scale;
            }
            if (std::fabs(gyn_and) > 0.01f) {
              const float hip_band = std::exp(-std::pow((p_anthro[i].y - 0.875f * st_scale) / (0.110f * st_scale), 2.0f));
              const float abd_band = std::exp(-std::pow((p_anthro[i].y - 1.080f * st_scale) / (0.105f * st_scale), 2.0f)) *
                                     smoothstep01(-0.02f * st_scale, 0.05f * st_scale, p_anthro[i].z);
              if (pr == 0u || pr == 3u || pr == 4u) {
                live_shift += (-0.014f * gyn_and * hip_band + 0.013f * gyn_and * abd_band) * st_scale;
              }
            }
            if (std::fabs(glute_sc) > 0.01f && (pr == 0u || pr == 3u || pr == 4u)) {
              const float gl_y = smoothstep01(0.75f * st_scale, 0.83f * st_scale, p_anthro[i].y) *
                                 (1.0f - smoothstep01(0.95f * st_scale, 1.04f * st_scale, p_anthro[i].y));
              const float gl_z = smoothstep01(-0.025f * st_scale, -0.075f * st_scale, p_anthro[i].z);
              const float gl_x = smoothstep01(0.010f * st_scale, 0.048f * st_scale, std::fabs(p_anthro[i].x));
              live_shift += (0.032f * glute_sc) * gl_y * gl_z * gl_x * st_scale;
            }
            if (std::fabs(thigh_sc) > 0.01f && (pr == 3u || pr == 4u)) {
              const float th_y = smoothstep01(0.50f * st_scale, 0.64f * st_scale, p_anthro[i].y) *
                                 (1.0f - smoothstep01(0.82f * st_scale, 0.90f * st_scale, p_anthro[i].y));
              live_shift += (0.018f * thigh_sc) * th_y * st_scale;
              // Coupled athletic gastrocnemius posterior calf fullness (`v221_hannah_full_legs_1to1.png` Panel 3 lock!)
              if (thigh_sc > 0.02f && n_anthro[i].z < -0.15f) {
                const float yn_c = p_anthro[i].y / std::max(0.5f, st_scale);
                const float calf_w = std::exp(-std::pow((yn_c - 0.345f) / 0.072f, 2.0f)) *
                                     smoothstep01(0.15f, 0.72f, -n_anthro[i].z);
                live_shift += (0.036f * thigh_sc) * calf_w * st_scale;
              }
            }
            if (breast_w > 0.01f) {
              if (std::fabs(eff_cup_delta) > 0.02f) {
                live_shift += eff_cup_delta * 0.026f * st_scale * breast_w;
              }
              if (std::fabs(b_up_b) > 0.02f) {
                const float up_w = smoothstep01(1.22f * st_scale, 1.31f * st_scale, p_anthro[i].y);
                live_shift += (0.010f * up_w - 0.004f * (1.0f - up_w)) * b_up_b * breast_w * st_scale;
              }
              // Phase H51 Broad Natural Full-Hemisphere Mammary Contour (strictly 0 when b_up_b <= 0.05 -> baseline invariant!):
              // Broadens upper & medial breast slope smoothly into upper chest (`front_body_swimsuit_2k.png`) while
              // gently rounding the narrow conical BENV0002 papilla peak so breasts look natural & organic, never pointy cones!
              const float full_b = clamp01((b_up_b - 0.05f) / 0.55f);
              if (full_b > 0.01f) {
                const float yn_m = p_anthro[i].y / std::max(0.5f, st_scale);
                const float axn_m = std::fabs(p_anthro[i].x) / std::max(0.5f, st_scale);
                const float broad_dome = std::exp(-std::pow((axn_m - 0.084f) / 0.056f, 2.0f)) *
                                         std::exp(-std::pow((yn_m - 1.258f) / 0.058f, 2.0f));
                const float med_upper = std::exp(-std::pow((axn_m - 0.058f) / 0.042f, 2.0f)) *
                                        std::exp(-std::pow((yn_m - 1.285f) / 0.048f, 2.0f));
                const float cone_soft = std::exp(-std::pow((axn_m - 0.094f) / 0.019f, 2.0f)) *
                                        std::exp(-std::pow((yn_m - 1.228f) / 0.019f, 2.0f));
                live_shift += (0.0125f * broad_dome + 0.0095f * med_upper - 0.0032f * cone_soft) * full_b * bw_z * st_scale;
              }
            }
            if (is_kira_sat) {
              // Round 2.4 Kira Neumann 4-view silhouette lock: athletic rounded glutes + natural lower-rounded C-cup!
              if (pr == 0u || pr == 3u || pr == 4u) {
                const float st_n = std::max(0.5f, st_scale);
                const float yn_g = p_anthro[i].y / st_n;
                const float zn_g = p_anthro[i].z / st_n;
                const float axn_g = std::fabs(p_anthro[i].x) / st_n;
                const float k_glute_dome = std::exp(-std::pow((yn_g - 0.808f) / 0.044f, 2.0f)) *
                                           smoothstep01(-0.020f, -0.062f, zn_g) *
                                           smoothstep01(0.000f, 0.020f, axn_g);
                const float k_sacrum_trim = std::exp(-std::pow((yn_g - 0.935f) / 0.038f, 2.0f)) *
                                            smoothstep01(-0.045f, -0.090f, zn_g) *
                                            smoothstep01(0.000f, 0.018f, axn_g);
                live_shift += (0.0135f * k_glute_dome - 0.0150f * k_sacrum_trim) * st_scale;
              }
              if (pr == 0u) {
                const float st_n = std::max(0.5f, st_scale);
                const float yn_b = p_anthro[i].y / st_n;
                const float zn_b = p_anthro[i].z / st_n;
                const float axn_b = std::fabs(p_anthro[i].x) / st_n;
                const float k_lower_bust = std::exp(-std::pow((yn_b - 1.172f) / 0.034f, 2.0f)) *
                                           smoothstep01(0.025f, 0.075f, zn_b) *
                                           (1.0f - smoothstep01(0.075f, 0.140f, axn_b)) * breast_w;
                const float chest_w = smoothstep01(1.20f, 1.26f, yn_b) *
                                      (1.0f - smoothstep01(1.35f, 1.40f, yn_b)) *
                                      smoothstep01(0.010f, 0.048f, zn_b) *
                                      (1.0f - smoothstep01(0.090f, 0.155f, axn_b));
                const float k_upper_slope = std::exp(-std::pow((yn_b - 1.308f) / 0.038f, 2.0f)) * chest_w;
                const float k_mid_pole    = std::exp(-std::pow((yn_b - 1.232f) / 0.026f, 2.0f)) * chest_w;
                live_shift += (0.0095f * k_lower_bust - 0.0195f * k_upper_slope - 0.0075f * k_mid_pole) * st_scale;
              }
            }
            // Smooth whole-upper-arm slender contour without creating a sharp deltoid shelf step at y = 1.22!
            if (!is_male && waist_tap > 0.45f && (pr == 1u || pr == 2u)) {
              const float slim_arm = clamp01((waist_tap - 0.45f) / 0.40f);
              const float arm_env = smoothstep01(0.94f * st_scale, 1.06f * st_scale, p_anthro[i].y) *
                                    (1.0f - smoothstep01(1.38f * st_scale, 1.46f * st_scale, p_anthro[i].y));
              live_shift -= 0.0028f * slim_arm * arm_env * st_scale;
            }

            V3 cand = p_anthro[i] + n_anthro[i] * live_shift;
            if (is_lukas_sat) {
              // Round 2 Lukas Weber 4-view male athletic V-taper, flat abdomen, quad sweep & lean calf/ankle lock
              const float st_n = std::max(0.5f, st_scale);
              const float yn_l = p_anthro[i].y / st_n;
              const float axn_l = std::fabs(p_anthro[i].x) / st_n;
              const float zn_l = p_anthro[i].z / st_n;
              const float sgn_x_l = (p_anthro[i].x >= 0.0f) ? 1.0f : -1.0f;
              if (pr == 0u) {
                const float pec_lat = std::exp(-std::pow((yn_l - 1.335f) / 0.062f, 2.0f)) *
                                      smoothstep01(0.085f, 0.145f, axn_l) * (1.0f - smoothstep01(0.185f, 0.230f, axn_l));
                const float lat_v   = std::exp(-std::pow((yn_l - 1.235f) / 0.072f, 2.0f)) *
                                      smoothstep01(0.070f, 0.130f, axn_l) * (1.0f - smoothstep01(0.165f, 0.210f, axn_l));
                const float waist_c = std::exp(-std::pow((yn_l - 1.125f) / 0.055f, 2.0f)) *
                                      smoothstep01(0.060f, 0.115f, axn_l);
                const float hip_lat = std::exp(-std::pow((yn_l - 0.920f) / 0.055f, 2.0f)) *
                                      smoothstep01(0.075f, 0.130f, axn_l);
                const float glute_l = std::exp(-std::pow((yn_l - 0.915f) / 0.048f, 2.0f)) *
                                      smoothstep01(0.030f, 0.085f, axn_l) * (1.0f - smoothstep01(0.135f, 0.175f, axn_l));
                cand.x += sgn_x_l * (0.0080f * pec_lat + 0.0045f * lat_v - 0.0035f * waist_c +
                                     0.0110f * hip_lat + 0.0125f * glute_l) * st_n;
                const float pec_z = std::exp(-std::pow((yn_l - 1.295f) / 0.052f, 2.0f)) *
                                    smoothstep01(0.015f, 0.060f, axn_l) * (1.0f - smoothstep01(0.130f, 0.175f, axn_l)) *
                                    smoothstep01(0.015f, 0.060f, zn_l);
                const float abd_z = std::exp(-std::pow((yn_l - 1.080f) / 0.068f, 2.0f)) *
                                    smoothstep01(-0.008f, 0.035f, zn_l) * (1.0f - smoothstep01(0.090f, 0.140f, axn_l));
                const float hip_a = std::exp(-std::pow((yn_l - 0.900f) / 0.055f, 2.0f)) *
                                    smoothstep01(0.015f, 0.055f, zn_l) * (1.0f - smoothstep01(0.095f, 0.145f, axn_l));
                const float lumb_z = std::exp(-std::pow((yn_l - 1.075f) / 0.065f, 2.0f)) *
                                     smoothstep01(-0.020f, -0.060f, zn_l) * (1.0f - smoothstep01(0.100f, 0.150f, axn_l));
                const float glute_z = std::exp(-std::pow((yn_l - 0.895f) / 0.058f, 2.0f)) *
                                      smoothstep01(-0.025f, -0.075f, zn_l) * (1.0f - smoothstep01(0.135f, 0.175f, axn_l));
                cand.z += (0.0190f * pec_z + 0.0135f * abd_z + 0.0125f * hip_a -
                           0.0140f * lumb_z - 0.0170f * glute_z) * st_n;
              } else if (pr == 3u || pr == 4u) {
                const float quad_r = std::exp(-std::pow((yn_l - 0.690f) / 0.085f, 2.0f));
                const float quad_z = std::exp(-std::pow((yn_l - 0.690f) / 0.095f, 2.0f)) * smoothstep01(0.005f, 0.045f, zn_l);
                const float ham_z  = std::exp(-std::pow((yn_l - 0.630f) / 0.085f, 2.0f)) * smoothstep01(-0.005f, -0.045f, zn_l);
                const float knee_t = std::exp(-std::pow((yn_l - 0.505f) / 0.055f, 2.0f));
                const float calf_t = std::exp(-std::pow((yn_l - 0.395f) / 0.055f, 2.0f));
                const float ank_t  = std::exp(-std::pow((yn_l - 0.185f) / 0.070f, 2.0f));
                cand.x += n_anthro[i].x * (0.0090f * quad_r - 0.0040f * knee_t - 0.0095f * calf_t - 0.0055f * ank_t) * st_n;
                cand.z += n_anthro[i].z * (0.0075f * quad_z - 0.0065f * ham_z) * st_n;
              }
            }
            if (breast_w > 0.01f) {
              if (std::fabs(b_ptos_b) > 0.02f) {
                cand.y -= 0.018f * b_ptos_b * breast_w * st_scale;
              }
              const float full_lift = clamp01((b_up_b - 0.05f) / 0.55f);
              if (full_lift > 0.01f) {
                const float yn_m = p_anthro[i].y / std::max(0.5f, st_scale);
                const float axn_m = std::fabs(p_anthro[i].x) / std::max(0.5f, st_scale);
                const float sgn_x_b = (p_anthro[i].x >= 0.0f) ? 1.0f : -1.0f;
                const float cup_lift = std::exp(-std::pow((axn_m - 0.088f) / 0.054f, 2.0f)) *
                                       std::exp(-std::pow((yn_m - 1.240f) / 0.056f, 2.0f)) * bw_z;
                cand.y += (is_kira_sat ? 0.0010f : 0.0065f) * full_lift * cup_lift * st_scale;
                cand.x -= sgn_x_b * 0.0045f * full_lift * cup_lift * st_scale;
              }
              if (is_kira_sat) {
                const float yn_m = p_anthro[i].y / std::max(0.5f, st_scale);
                const float axn_m = std::fabs(p_anthro[i].x) / std::max(0.5f, st_scale);
                const float k_settle = std::exp(-std::pow((axn_m - 0.078f) / 0.048f, 2.0f)) *
                                       std::exp(-std::pow((yn_m - 1.190f) / 0.038f, 2.0f)) * bw_z;
                cand.y -= 0.0045f * k_settle * st_scale;
              }
              // Stage 4.18 Mid-Adult Cooper's Ligament Gravitational Relaxation (26 -> 64y, strictly 0 at 23y!):
              // Smoothly couples physiological `mammary_ptosis_mm` into upper-pole Mallucci 45:55 slope
              // and gentle caudal/lateral settle before geriatric Grade III ptosis engages at >64y.
              const float mid_sag_m = std::max(0.0f, (res.physio.mammary_ptosis_mm - 5.5f) * 0.001f) *
                                      (1.0f - smoothstep01(64.0f, 80.0f, age_y));
              if (mid_sag_m > 0.0005f) {
                const float yn_b = p_anthro[i].y / std::max(0.5f, st_scale);
                const float up_p = smoothstep01(1.22f, 1.33f, yn_b);
                const float lo_p = 1.0f - smoothstep01(1.17f, 1.26f, yn_b);
                const float sgn_x = (p_anthro[i].x >= 0.0f) ? 1.0f : -1.0f;
                cand = cand + n_anthro[i] * (-0.28f * mid_sag_m * up_p * breast_w);
                cand.y -= mid_sag_m * (0.36f + 0.56f * lo_p) * breast_w;
                cand.x += sgn_x * mid_sag_m * 0.10f * lo_p * breast_w;
              }
            }
            // Stage 4.18 Sculptural Surface Fat-Compartment & Retinacula Micro-Landmarks (strictly morph=1, C2):
            // (a) Posterior Superior Iliac Spine "Dimples of Venus", (b) Suprasternal Notch & Deltopectoral Groove,
            // (c) Athletic Linea Alba & Linea Semilunaris relief on lean adults (`bf < 0.22`).
            if (pr == 0u) {
              const float yn_l = p_anthro[i].y / std::max(0.5f, st_scale);
              const float axn_l = std::fabs(p_anthro[i].x) / std::max(0.5f, st_scale);
              const float zn_l = p_anthro[i].z / std::max(0.5f, st_scale);
              const float lean_vis = 1.0f - smoothstep01(0.14f, 0.25f, bf);
              float lm_disp = 0.0f;
              // (a) Bilateral lumbar Dimples of Venus (`PSIS` retinacula tethers, `yn ~ 0.965, axn ~ 0.044`)
              if (yn_l > 0.92f && yn_l < 1.01f && zn_l < -0.045f && axn_l > 0.015f && axn_l < 0.085f) {
                const float dx_v = (axn_l - 0.044f) / 0.016f;
                const float dy_v = (yn_l - 0.965f) / 0.018f;
                const float d_ven = std::exp(-(dx_v * dx_v + dy_v * dy_v));
                lm_disp -= (is_male ? 0.0014f : 0.0024f) * d_ven * (1.0f - 0.55f * smoothstep01(0.26f, 0.42f, bf));
              }
              // (b) Suprasternal (jugular) notch, Sternocleidomastoid (SCM) V-tendons, lean S-curve clavicles,
              //     supraclavicular fossae, Mohrenheim deltopectoral groove & subtle adult laryngeal contour!
              if (yn_l > 1.33f && yn_l < 1.56f && zn_l > -0.025f) {
                const float ant_mask = smoothstep01(-0.012f, 0.028f, zn_l);
                const float jug_w = std::exp(-std::pow((yn_l - 1.432f) / 0.017f, 2.0f)) *
                                    std::exp(-std::pow(axn_l / 0.023f, 2.0f)) * ant_mask;
                const float dp_w = std::exp(-std::pow((yn_l - 1.372f) / 0.028f, 2.0f)) *
                                   std::exp(-std::pow((axn_l - 0.118f) / 0.022f, 2.0f)) * ant_mask;
                lm_disp -= (0.0030f * jug_w + 0.0018f * dp_w) * (0.48f + 0.52f * lean_vis);

                // Bilateral Sternocleidomastoid (SCM) V-tendons running from sternoclavicular joint up toward mastoid
                if (yn_l > 1.420f && yn_l < 1.550f) {
                  const float scm_u = clamp01((yn_l - 1.432f) / 0.112f);
                  const float scm_x = 0.015f + 0.042f * scm_u;
                  const float scm_env = smoothstep01(1.422f, 1.442f, yn_l) * (1.0f - smoothstep01(1.522f, 1.548f, yn_l));
                  const float scm_ridge = std::exp(-std::pow((axn_l - scm_x) / 0.0125f, 2.0f)) * scm_env * ant_mask;
                  const float post_tri = std::exp(-std::pow((axn_l - (scm_x + 0.028f)) / 0.018f, 2.0f)) *
                                         scm_env * (1.0f - smoothstep01(1.485f, 1.525f, yn_l)) * ant_mask;
                  const float scm_amp = (is_male ? 0.0021f : 0.0016f) * (0.42f + 0.58f * lean_vis);
                  lm_disp += scm_amp * scm_ridge - 0.0020f * post_tri * (0.45f + 0.55f * lean_vis);

                  // Subtle male laryngeal prominence (Adam's apple) vs slender female anterior-lateral neck contour
                  if (is_male) {
                    const float adams = std::exp(-std::pow((yn_l - 1.494f) / 0.012f, 2.0f)) *
                                        std::exp(-std::pow(axn_l / 0.014f, 2.0f)) * smoothstep01(0.015f, 0.042f, zn_l);
                    lm_disp += 0.0016f * adams * (0.50f + 0.50f * lean_vis);
                  } else {
                    const float neck_slim = smoothstep01(1.445f, 1.472f, yn_l) * (1.0f - smoothstep01(1.528f, 1.552f, yn_l)) *
                                            (1.0f - smoothstep01(0.068f, 0.098f, axn_l));
                    lm_disp -= 0.0024f * neck_slim * (0.45f + 0.55f * lean_vis);
                  }
                }

                // Lean young/mid-adult gentle S-curve clavicle ridge & supraclavicular hollow (geriatric 64-92y uses Stage 4.25!)
                const float non_ger = 1.0f - smoothstep01(64.0f, 82.0f, age_y);
                if (non_ger > 0.02f && lean_vis > 0.05f && yn_l > 1.375f && yn_l < 1.468f && zn_l > 0.012f) {
                  const float clav_y = 1.410f + 0.012f * std::sin(clamp01(axn_l / 0.145f) * kPi);
                  const float clav_x = smoothstep01(0.018f, 0.038f, axn_l) * (1.0f - smoothstep01(0.135f, 0.168f, axn_l));
                  const float clav_r = std::exp(-std::pow((yn_l - clav_y) / 0.011f, 2.0f)) * clav_x;
                  const float sup_f  = std::exp(-std::pow((yn_l - (clav_y + 0.021f)) / 0.014f, 2.0f)) *
                                       smoothstep01(0.032f, 0.055f, axn_l) * (1.0f - smoothstep01(0.115f, 0.148f, axn_l));
                  const float inf_f  = std::exp(-std::pow((yn_l - (clav_y - 0.026f)) / 0.020f, 2.0f)) * clav_x;
                  lm_disp += (0.0017f * clav_r - 0.0022f * sup_f - 0.0015f * inf_f) * ant_mask * lean_vis * non_ger;
                }
              }
              // (c) Subtle Linea Alba & Linea Semilunaris athletic contour on lean abdomen (`bf < 0.24`)
              if (lean_vis > 0.02f && yn_l > 0.98f && yn_l < 1.22f && zn_l > 0.045f && axn_l < 0.115f) {
                const float y_env = smoothstep01(0.98f, 1.04f, yn_l) * (1.0f - smoothstep01(1.16f, 1.22f, yn_l));
                const float alba = std::exp(-std::pow(axn_l / 0.014f, 2.0f));
                const float semi = std::exp(-std::pow((axn_l - 0.062f) / 0.016f, 2.0f));
                lm_disp -= (0.0016f * alba + 0.0013f * semi) * y_env * lean_vis;
              }
              if (std::fabs(lm_disp) > 1e-6f) {
                cand = cand + n_anthro[i] * (lm_disp * st_scale);
              }
            }
            // Stage 4.25 Clinical Geriatric SOTA 2.0 (64 -> 95y) Sarcopenic Bony/Tendon Relief & Gravitational Ptosis:
            // Strictly 0.0 for all adults <= 64y (preserves all young/mid-adult ANSUR II & Baunatal baselines 100%!).
            // Grounded in clinical ~90y geriatric anatomical morphometry:
            //   1. True 3D sarcopenic bony/tendon relief: clavicles + supra/infraclavicular fossae, ribs 3-8 & costal
            //      arch, epigastric hollow, dorsal scapular spines/borders, midline C7-L5 spinous ridge, iliac crests/ASIS,
            //      trochanteric hollows, anterior tibial crest & cord-like Achilles tendon w/ hollowed Kager's triangle!
            //   2. Regnault Grade III mammary involution (upper-pole concavity, -54 mm lower-pole descent, inferolateral
            //      drift, radial crepe & senile flattened NAC!)
            //   3. Axillary/subscapular wing folds, deep triceps batwing sleeve (-38 mm), asymmetric multi-tier abdominal
            //      & suprapubic apron rolls, Cuenca II-III gluteal flattening/descent (-36 mm), medial thigh drape &
            //      concentric semilunar suprapatellar knee rolls!
            const float ger_a = smoothstep01(64.0f, 92.0f, age_y);
            if (ger_a > 0.005f) {
              const float yn = p_anthro[i].y / std::max(0.5f, st_scale);
              const float axn = std::fabs(p_anthro[i].x) / std::max(0.5f, st_scale);
              const float zn = p_anthro[i].z / std::max(0.5f, st_scale);
              const float sgn_x = (p_anthro[i].x >= 0.0f) ? 1.0f : -1.0f;
              float ger_rad = 0.0f;
              float ger_dx = 0.0f;
              float ger_dy = 0.0f;
              float ger_dz = 0.0f;

              // 1A. Anterior thoracic skeletal relief: proud S-curve clavicles, deep supra/infraclavicular fossae,
              //     ribs 3-8 washboard arches, costal margins & sunken epigastric hollow!
              if (pr == 0u && zn > 0.0f) {
                if (yn > 1.26f && yn < 1.48f) {
                  const float clav_y = 1.408f + 0.014f * std::sin(clamp01(axn / 0.14f) * kPi);
                  const float clav_ridge = std::exp(-std::pow((yn - clav_y) / 0.011f, 2.0f)) *
                                           smoothstep01(0.016f, 0.036f, axn) * (1.0f - smoothstep01(0.145f, 0.185f, axn));
                  const float supra_fossa = std::exp(-std::pow((yn - (clav_y + 0.022f)) / 0.015f, 2.0f)) *
                                            smoothstep01(0.022f, 0.048f, axn) * (1.0f - smoothstep01(0.115f, 0.155f, axn));
                  const float infra_fossa = std::exp(-std::pow((yn - (clav_y - 0.034f)) / 0.026f, 2.0f)) *
                                            smoothstep01(0.020f, 0.052f, axn) * (1.0f - smoothstep01(0.130f, 0.175f, axn));
                  const float ant_w = smoothstep01(0.01f, 0.055f, zn);
                  ger_rad += (0.0026f * clav_ridge - 0.0065f * supra_fossa - 0.0085f * infra_fossa) * ant_w * ger_a;
                }
                // Ribs 3-8 lateral/anterior arches & central xiphoid/epigastric hollow (`yn in [1.06..1.30]`)
                if (yn > 1.05f && yn < 1.31f) {
                  const float rib_env = smoothstep01(1.06f, 1.12f, yn) * (1.0f - smoothstep01(1.25f, 1.30f, yn)) *
                                        smoothstep01(0.025f, 0.065f, axn) * (1.0f - breast_w * 0.72f);
                  const float rib_wave = std::cos((yn - 1.11f + 0.22f * axn) * 235.0f);
                  const float epig_h = std::exp(-std::pow((yn - 1.165f) / 0.034f, 2.0f)) *
                                       std::exp(-std::pow(axn / 0.046f, 2.0f)) * smoothstep01(0.03f, 0.08f, zn);
                  ger_rad += (0.0018f * rib_wave * rib_env - 0.0062f * epig_h) * ger_a;
                }
                // Sharp ASIS / iliac crest skeletal shelf above hollowed lateral subcostal waist (`yn ~ 0.94..1.08`)
                if (yn > 0.90f && yn < 1.10f && axn > 0.085f) {
                  const float waist_h = std::exp(-std::pow((yn - 1.035f) / 0.036f, 2.0f)) * smoothstep01(0.095f, 0.135f, axn);
                  const float asis_r  = std::exp(-std::pow((yn - 0.948f) / 0.018f, 2.0f)) *
                                        std::exp(-std::pow((axn - 0.122f) / 0.024f, 2.0f)) * smoothstep01(0.01f, 0.06f, zn);
                  ger_rad += (0.0025f * asis_r - 0.0085f * waist_h) * ger_a;
                }
              }

              // 1B. Dorsal trunk skeletal relief: midline C7-L5 spinous ridge, interscapular hollow,
              //     protruding scapular spines/medial/inferior borders & subscapular wing drape!
              if (pr == 0u && zn < -0.015f) {
                const float post_w = smoothstep01(-0.015f, -0.060f, zn);
                if (yn > 0.96f && yn < 1.46f) {
                  const float spinous = std::exp(-std::pow(axn / 0.012f, 2.0f)) *
                                        smoothstep01(0.98f, 1.05f, yn) * (1.0f - smoothstep01(1.42f, 1.46f, yn));
                  const float intersc = std::exp(-std::pow((axn - 0.034f) / 0.022f, 2.0f)) *
                                        smoothstep01(1.20f, 1.28f, yn) * (1.0f - smoothstep01(1.38f, 1.44f, yn));
                  const float scap_b  = std::exp(-std::pow((axn - 0.088f) / 0.026f, 2.0f)) *
                                        std::exp(-std::pow((yn - 1.305f) / 0.052f, 2.0f));
                  ger_rad += (0.0024f * spinous - 0.0068f * intersc + 0.0032f * scap_b) * post_w * ger_a;
                }
                // Hanging oblique axillary / subscapular dorsal skin wing folds (`yn ~ 1.12..1.25`)
                if (yn > 1.09f && yn < 1.26f && axn > 0.08f) {
                  const float wing_w = smoothstep01(1.10f, 1.15f, yn) * (1.0f - smoothstep01(1.21f, 1.26f, yn)) *
                                       smoothstep01(0.085f, 0.135f, axn);
                  const float wing_f = std::sin((yn - 1.12f - 0.18f * axn) * 95.0f) * 0.0046f;
                  ger_rad += wing_f * wing_w * post_w * ger_a;
                  ger_dy  -= 0.015f * wing_w * post_w * ger_a;
                }
              }

              // 1C. Peripheral limb sarcopenia + sharp anterior tibial crest & Achilles/Kager's triangle relief!
              if (sid == 8u || sid == 9u || sid == 10u || sid == 11u) {
                ger_rad -= 0.0068f * ger_a;
              }
              if ((pr == 3u || pr == 4u) && yn > 0.06f && yn < 0.46f) {
                const float shin_env = smoothstep01(0.08f, 0.14f, yn) * (1.0f - smoothstep01(0.40f, 0.46f, yn));
                const float tib_crest = smoothstep01(0.45f, 0.88f, n_anthro[i].z) * shin_env;
                const float ach_env = smoothstep01(0.06f, 0.10f, yn) * (1.0f - smoothstep01(0.20f, 0.26f, yn));
                const float ach_cord = smoothstep01(0.55f, 0.90f, -n_anthro[i].z) * ach_env;
                const float kager_h = (1.0f - std::fabs(n_anthro[i].z)) * smoothstep01(0.35f, 0.85f, std::fabs(n_anthro[i].x)) * ach_env;
                ger_rad += (0.0022f * tib_crest + 0.0020f * ach_cord - 0.0045f * kager_h) * ger_a;
              }

              // 2. Regnault Grade III female mammary involution, pendulous drop (-54 mm) & radial drape crepe
              if (breast_w > 0.01f) {
                const float up_pole = smoothstep01(1.21f, 1.33f, yn);
                const float lo_pole = 1.0f - smoothstep01(1.16f, 1.26f, yn);
                const float rad_cr  = std::sin(axn * 190.0f + yn * 45.0f) * 0.0014f * (0.45f + 0.55f * up_pole);
                ger_rad += (-0.021f * up_pole - 0.011f * lo_pole + rad_cr) * breast_w * ger_a;
                ger_dy  -= (0.054f * (0.32f + 0.68f * lo_pole)) * breast_w * ger_a;
                ger_dx  += sgn_x * 0.0095f * lo_pole * breast_w * ger_a;
                // Flatten anterior senile nipple/areola papilla projection as breast involutes
                const float nac_w = std::exp(-std::pow((axn - 0.095f) / 0.024f, 2.0f)) *
                                    std::exp(-std::pow((yn - 1.235f) / 0.026f, 2.0f)) * smoothstep01(0.45f, 0.88f, n_anthro[i].z);
                ger_rad -= 0.0042f * nac_w * ger_a;
              }

              // 3. Deep posterior triceps brachial "batwing" skin sleeve drape (-38 mm inferior hang!)
              if ((pr == 1u || pr == 2u) && yn > 1.01f && yn < 1.31f) {
                const float tr_w = smoothstep01(1.01f, 1.09f, yn) * (1.0f - smoothstep01(1.22f, 1.31f, yn)) *
                                   smoothstep01(0.05f, 0.62f, -n_anthro[i].z);
                const float tr_cr = std::sin(axn * 210.0f) * 0.0018f;
                ger_rad += tr_cr * tr_w * ger_a;
                ger_dy  -= 0.036f * tr_w * ger_a;
                ger_dz  -= 0.016f * tr_w * ger_a;
              }

              // 4. Asymmetric multi-tier transverse abdominal rolls & hanging infraumbilical/suprapubic apron + mons flattening
              if (pr == 0u && yn > 0.79f && yn < 1.17f && zn > 0.012f) {
                const float abd_w = smoothstep01(0.84f, 0.92f, yn) * (1.0f - smoothstep01(1.09f, 1.16f, yn)) *
                                    smoothstep01(0.018f, 0.068f, zn) * (1.0f - smoothstep01(0.115f, 0.168f, axn));
                const float roll = (std::sin((yn - 0.89f) * 78.0f + 0.35f * std::sin(axn * 18.0f)) * 0.0048f +
                                    std::sin((yn - 0.91f) * 142.0f) * 0.0020f);
                ger_rad += roll * abd_w * ger_a;
                ger_dy  -= 0.024f * abd_w * smoothstep01(1.07f, 0.88f, yn) * ger_a;
                if (!is_male && yn < 0.89f && axn < 0.072f) {
                  const float mons_w = (1.0f - smoothstep01(0.835f, 0.89f, yn)) * (1.0f - smoothstep01(0.035f, 0.072f, axn));
                  ger_rad -= 0.0098f * mons_w * ger_a;
                }
              }

              // 5. Cuenca Grade II-III gluteal atrophy, trochanteric lateral hollows & caudal infragluteal descent (-34 mm)
              if ((pr == 0u || pr == 3u || pr == 4u) && yn > 0.72f && yn < 1.01f) {
                if (zn < -0.022f) {
                  const float gl_w = smoothstep01(0.73f, 0.82f, yn) * (1.0f - smoothstep01(0.94f, 1.01f, yn)) *
                                     smoothstep01(-0.022f, -0.072f, zn);
                  const float ig_fold = std::sin((yn - 0.765f) * 135.0f) * 0.0034f * (1.0f - smoothstep01(0.81f, 0.87f, yn));
                  ger_rad += (-0.017f * smoothstep01(0.81f, 0.93f, yn) + ig_fold) * gl_w * ger_a;
                  ger_dy  -= 0.034f * gl_w * ger_a;
                }
                // Deepened lateral greater-trochanteric hollows (`yn ~ 0.84..0.93, axn > 0.14`)
                const float troch_w = std::exp(-std::pow((yn - 0.885f) / 0.036f, 2.0f)) *
                                      smoothstep01(0.135f, 0.175f, axn) * smoothstep01(0.45f, 0.85f, std::fabs(n_anthro[i].x));
                ger_rad -= 0.0062f * troch_w * ger_a;
              }

              // 6. Concentric semilunar suprapatellar knee rolls, medial thigh elastotic curtain & popliteal laxity
              if (pr == 3u || pr == 4u) {
                if (yn > 0.455f && yn < 0.580f && zn > 0.008f) {
                  const float kp_w = smoothstep01(0.455f, 0.490f, yn) * (1.0f - smoothstep01(0.540f, 0.580f, yn)) *
                                     smoothstep01(0.008f, 0.048f, zn);
                  const float k_rolls = std::sin((yn - 0.478f) * 148.0f) * 0.0046f +
                                        std::sin((yn - 0.485f) * 265.0f) * 0.0014f;
                  ger_rad += k_rolls * kp_w * ger_a;
                  ger_dy  -= 0.0115f * kp_w * ger_a;
                }
                if (yn > 0.55f && yn < 0.80f && axn < 0.098f) {
                  const float mt_w = smoothstep01(0.55f, 0.61f, yn) * (1.0f - smoothstep01(0.74f, 0.80f, yn)) *
                                     (1.0f - smoothstep01(0.042f, 0.098f, axn));
                  ger_rad -= 0.0038f * mt_w * ger_a;
                  ger_dy  -= 0.0165f * mt_w * ger_a;
                }
              }

              cand = cand + n_anthro[i] * (ger_rad * st_scale);
              cand.x += ger_dx * st_scale;
              cand.y += ger_dy * st_scale;
              cand.z += ger_dz * st_scale;
            }
            // Stage 4.31 Clinical Disease 3D Soft-Tissue Remodeling (Cushing buffalo hump/central trunk & pitting edema!)
            const float cush_s = clamp01(opt.cushing_habitus_01);
            if (cush_s > 0.02f) {
              const float yn = cand.y / std::max(0.5f, st_scale);
              const float axn = std::fabs(cand.x) / std::max(0.5f, st_scale);
              // Dorsocervical fat pad ("buffalo hump") centered over C7-T2 (`yn ~ 1.40, posterior`)
              if (pr == 0u && yn > 1.32f && yn < 1.49f && n_anthro[i].z < -0.25f) {
                const float hump = std::exp(-std::pow((yn - 1.405f) / 0.042f, 2.0f)) *
                                   std::exp(-std::pow(axn / 0.068f, 2.0f)) *
                                   smoothstep01(0.25f, 0.80f, -n_anthro[i].z);
                cand = cand + n_anthro[i] * (0.0185f * hump * cush_s * st_scale);
              }
              // Central truncal/abdominal adiposity with thin-limb contrast
              if (pr == 0u && yn > 0.86f && yn < 1.18f) {
                const float trunc_w = std::exp(-std::pow((yn - 1.01f) / 0.095f, 2.0f)) *
                                      (1.0f - smoothstep01(0.12f, 0.19f, axn)) *
                                      smoothstep01(-0.15f, 0.65f, n_anthro[i].z);
                cand = cand + n_anthro[i] * (0.0155f * trunc_w * cush_s * st_scale);
              }
            }
            const float edem_s = clamp01(opt.lower_limb_edema_01);
            if (edem_s > 0.02f && (pr == 3u || pr == 4u)) {
              const float yn = cand.y / std::max(0.5f, st_scale);
              if (yn > 0.06f && yn < 0.42f) {
                // Symmetrical bilateral ankle & pretibial pitting edema smoothing away malleolar contours
                const float ed_w = smoothstep01(0.06f, 0.11f, yn) * (1.0f - smoothstep01(0.26f, 0.42f, yn));
                cand = cand + n_anthro[i] * (0.0095f * ed_w * edem_s * st_scale);
              }
            }
            if (cuff_f < 0.999f) {
              const V3 cuff_tgt = pts_fas[i] + n_anthro[i] * floor_m;
              cand = lerp3(cuff_tgt, cand, cuff_f);
            }
            // Hard Storchle non-penetration floor along guaranteed-outward `n_anthro` (ZERO inward flips!)
            const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
            if (d_fas < floor_m) {
              cand = cand + n_anthro[i] * (floor_m - d_fas);
            }
            // Keep medial legs cleanly separated across x = 0 (`>= 0.5 mm` upper thigh -> `>= 2.6 mm` knee)
            // without ever pushing SAT laterally inside `pts_fas` or medial Gracilis muscles!
            const float leg_min_x = (0.0005f + 0.0022f * (1.0f - smoothstep01(0.55f * st_scale, 0.72f * st_scale, cand.y))) * st_scale;
            if (pr == 3u && cand.x <  leg_min_x) cand.x =  leg_min_x;
            if (pr == 4u && cand.x > -leg_min_x) cand.x = -leg_min_x;
            pts_sat[i] = cand;
          }

          // Whole-body 4-view C2 parametric silhouette sculpting (strictly 0.0 at neutral baseline!):
          // Corrects BENV0002 sagittal swayback/pelvis recession, flat athletic anterior abdomen, deep lumbar
          // lordosis, sleek poised upper back (trimming thoracic kyphosis), rounded teardrop bust, high athletic
          // glutes with crisp infragluteal tuck, hourglass lateral waist + iliac hip flare, feminine shoulder taper,
          // and fuller AP/M L athletic thighs & gastrocnemius calves while preserving Storchle safety and leg separation!
          {
            const float waist_pull = clamp01((waist_tap - 0.01f) / 0.55f);
            const float gyn_neg    = clamp01((-gyn_and - 0.005f) / 0.40f);
            const float glute_gain = clamp01((glute_sc - 0.005f) / 0.35f);
            const float thigh_gain = clamp01((thigh_sc - 0.005f) / 0.25f);
            const float bust_u     = clamp01((b_up_b - 0.05f) / 0.50f);
            const float bust_cup   = clamp01((eff_cup_delta - 0.02f) / 0.30f);
            const float bust_gain  = std::max(0.65f * bust_u, 0.45f * bust_cup);
            const float hourglass  = std::max(waist_pull, std::max(glute_gain, gyn_neg));
            const float limb_gain  = std::max(thigh_gain, 0.65f * waist_pull);
            const float sil_gain   = std::max(
                waist_pull, std::max(gyn_neg, std::max(glute_gain, std::max(thigh_gain, bust_gain))));
            if (sil_gain > 0.001f) {
              const float inv_sc = 1.0f / std::max(0.5f, st_scale);
              const float cyph_gain = std::max(waist_pull, 0.70f * glute_gain);
              const float hip_ant_gain = std::max(gyn_neg, 0.80f * hourglass);
              const float hip_lat_gain = std::max(gyn_neg, 0.70f * glute_gain);
              for (size_t i = 0; i < nv; ++i) {
                if (is_cuff[i]) continue;
                const uint8_t pr = pr_clean[i];
                const V3& p = pts_sat[i];
                const float yn = p.y * inv_sc;
                const float axn = std::fabs(p.x) * inv_sc;
                const float zn = p.z * inv_sc;
                const float sgn_x = (p.x >= 0.0f) ? 1.0f : -1.0f;
                float dx = 0.0f;
                float dz = 0.0f;
                if (pr == 0u) {
                  // 1) Sleek poised upper back: trim thoracic kyphosis forward (+Z)
                  const float kyph_w = std::exp(-std::pow((yn - 1.335f) / 0.068f, 2.0f)) *
                                       smoothstep01(-0.035f, -0.090f, zn) *
                                       (1.0f - smoothstep01(0.125f, 0.180f, axn));
                  dz += 0.0175f * cyph_gain * kyph_w * st_scale;

                  // 2) Full rounded athletic teardrop bust projection (+Z) at 4th-5th ICS
                  const float bust_x = smoothstep01(0.015f, 0.052f, axn) * (1.0f - smoothstep01(0.125f, 0.172f, axn));
                  const float bust_z = smoothstep01(0.020f, 0.065f, zn);
                  const float bust_main = std::exp(-std::pow((yn - 1.195f) / 0.056f, 2.0f)) * bust_z * bust_x;
                  const float bust_low  = std::exp(-std::pow((yn - 1.155f) / 0.038f, 2.0f)) * bust_z *
                                          smoothstep01(0.015f, 0.055f, axn) * (1.0f - smoothstep01(0.120f, 0.168f, axn));
                  dz += (0.0190f * bust_gain + 0.0085f * bust_cup) * (bust_main + 0.35f * bust_low) * st_scale;

                  // 3) Flat athletic anterior abdomen: tuck BENV0002 anterior belly protrusion (-Z)
                  const float ant_abd = std::exp(-std::pow((yn - 1.045f) / 0.072f, 2.0f)) *
                                        smoothstep01(0.025f, 0.075f, zn) *
                                        (1.0f - smoothstep01(0.095f, 0.155f, axn));
                  dz -= 0.0085f * hourglass * ant_abd * st_scale;

                  // 4) Graceful deep lumbar lordosis curve (+Z) above glutes
                  const float lumb_w = std::exp(-std::pow((yn - 1.045f) / 0.070f, 2.0f)) *
                                       smoothstep01(-0.018f, -0.055f, zn) *
                                       (1.0f - smoothstep01(0.105f, 0.160f, axn));
                  dz += 0.0085f * waist_pull * lumb_w * st_scale;

                  // 5) Anterior pelvis/hip/upper-thigh forward flow (+Z): eliminate sagittal swayback
                  const float ant_hip = std::exp(-std::pow((yn - 0.875f) / 0.078f, 2.0f)) *
                                        smoothstep01(0.015f, 0.055f, zn) *
                                        (1.0f - smoothstep01(0.095f, 0.150f, axn));
                  dz += 0.0155f * hip_ant_gain * ant_hip * st_scale;

                  // 6) Rounded athletic glutes + lateral cheek rounding + crisp infragluteal tuck
                  const float gl_x = smoothstep01(0.005f, 0.030f, axn) * (1.0f - smoothstep01(0.125f, 0.172f, axn));
                  const float gl_peak = std::exp(-std::pow((yn - 0.865f) / 0.052f, 2.0f)) *
                                        smoothstep01(-0.025f, -0.070f, zn) * gl_x;
                  dz -= 0.0025f * glute_gain * gl_peak * st_scale;
                  dx += sgn_x * 0.0045f * glute_gain * gl_peak * st_scale;
                  const float ig_tuck = std::exp(-std::pow((yn - 0.765f) / 0.028f, 2.0f)) *
                                        smoothstep01(-0.015f, -0.055f, zn) *
                                        (1.0f - smoothstep01(0.120f, 0.170f, axn));
                  dz += 0.0095f * glute_gain * ig_tuck * st_scale;

                  // 7) Hourglass lateral waist pinch + iliac hip flare + slender feminine shoulders
                  const float waist_lat = std::exp(-std::pow((yn - 1.085f) / 0.068f, 2.0f)) *
                                          smoothstep01(0.045f, 0.105f, axn);
                  dx -= sgn_x * 0.0175f * waist_pull * waist_lat * st_scale;
                  const float hip_flare = std::exp(-std::pow((yn - 0.865f) / 0.072f, 2.0f)) *
                                          smoothstep01(0.095f, 0.150f, axn);
                  dx += sgn_x * 0.0045f * hip_lat_gain * hip_flare * st_scale;
                  const float sh_slim = std::exp(-std::pow((yn - 1.310f) / 0.058f, 2.0f)) *
                                        smoothstep01(0.140f, 0.195f, axn);
                  dx -= sgn_x * 0.0120f * waist_pull * sh_slim * st_scale;
                } else if (pr == 3u || pr == 4u) {
                  // 8) Athletic fuller AP thighs + posterior gastrocnemius calves + lateral calf/knee/ankle contour
                  const float zn_ant = smoothstep01(0.005f, 0.045f, zn);
                  const float zn_post = smoothstep01(-0.005f, -0.045f, zn);
                  const float quad_w = (std::exp(-std::pow((yn - 0.680f) / 0.095f, 2.0f)) * 0.0150f +
                                        std::exp(-std::pow((yn - 0.855f) / 0.055f, 2.0f)) * 0.0135f) * zn_ant;
                  dz += limb_gain * quad_w * st_scale;
                  const float ham_w = std::exp(-std::pow((yn - 0.610f) / 0.085f, 2.0f)) * zn_post;
                  dz -= limb_gain * ham_w * 0.0075f * st_scale;
                  const float calf_post = std::exp(-std::pow((yn - 0.325f) / 0.068f, 2.0f)) *
                                          smoothstep01(-0.005f, -0.040f, zn) *
                                          (1.0f - smoothstep01(0.14f, 0.22f, yn));
                  dz -= limb_gain * calf_post * 0.0155f * st_scale;
                  const float shin_ant = std::exp(-std::pow((yn - 0.215f) / 0.058f, 2.0f)) * zn_ant;
                  dz += limb_gain * shin_ant * 0.0045f * st_scale;

                  const float th_upper = std::exp(-std::pow((yn - 0.725f) / 0.050f, 2.0f));
                  dx -= sgn_x * thigh_gain * th_upper * 0.0020f * st_scale;
                  const float calf_lat = (std::exp(-std::pow((yn - 0.330f) / 0.068f, 2.0f)) * 0.0078f +
                                          std::exp(-std::pow((yn - 0.445f) / 0.055f, 2.0f)) * 0.0055f +
                                          std::exp(-std::pow((yn - 0.235f) / 0.058f, 2.0f)) * 0.0068f) *
                                         (1.0f - smoothstep01(0.105f, 0.155f, yn));
                  dx += sgn_x * limb_gain * calf_lat * st_scale;
                }
                if (dx != 0.0f || dz != 0.0f) {
                  pts_sat[i].x += dx;
                  pts_sat[i].z += dz;
                  const float d_fas_s = dot3(pts_sat[i] - pts_fas[i], n_anthro[i]);
                  if (d_fas_s < min_clear[i]) {
                    pts_sat[i] = pts_sat[i] + n_anthro[i] * (min_clear[i] - d_fas_s);
                  }
                  const float leg_min_x_s =
                      (0.0005f + 0.0022f * (1.0f - smoothstep01(0.55f * st_scale, 0.72f * st_scale, pts_sat[i].y))) *
                      st_scale;
                  if (pr == 3u && pts_sat[i].x <  leg_min_x_s) pts_sat[i].x =  leg_min_x_s;
                  if (pr == 4u && pts_sat[i].x > -leg_min_x_s) pts_sat[i].x = -leg_min_x_s;
                }
              }
            }
          }

          // Sabina Steinbach Sommer (#22 SabineSova2) 4-view C2 silhouette refinement (MAE 15.32 -> 2.82 mm):
          // Strictly isolated to preset_id == "sabine_sova2", C2-smooth, preserving min_clear & leg_min_x_sb.
          if (genome.preset_id == "sabine_sova2") {
            for (size_t i = 0; i < nv; ++i) {
              if (is_cuff[i]) continue;
              const uint8_t pr = pr_clean[i];
              if (pr != 0u && pr != 3u && pr != 4u) continue;
              const V3& p = pts_sat[i];
              const float inv_sc = 1.0f / std::max(0.5f, st_scale);
              const float yn = p.y * inv_sc;
              const float axn = std::fabs(p.x) * inv_sc;
              const float zn = p.z * inv_sc;
              const float sgn_x = (p.x >= 0.0f) ? 1.0f : -1.0f;
              float dx = 0.0f;
              float dz = 0.0f;

              if (pr == 0u) {
                const float mid_cleft_safe = 0.35f + 0.65f * smoothstep01(0.012f, 0.045f, axn);
                const float pel_post_w = std::exp(-std::pow((yn - 0.880f) / 0.060f, 2.0f)) *
                                         smoothstep01(-0.010f, -0.052f, zn) * mid_cleft_safe;
                dz += 0.02200f * pel_post_w * st_scale;
                const float pel_ant_w = std::exp(-std::pow((yn - 0.912f) / 0.056f, 2.0f)) *
                                        smoothstep01(0.015f, 0.055f, zn);
                dz += 0.05200f * pel_ant_w * st_scale;
                const float glute_w = std::exp(-std::pow((yn - 0.865f) / 0.045f, 2.0f)) *
                                      smoothstep01(-0.025f, -0.065f, zn);
                dz += 0.00337f * glute_w * st_scale;
                const float sacral_w = std::exp(-std::pow((yn - 0.948f) / 0.056f, 2.0f)) *
                                       smoothstep01(-0.012f, -0.052f, zn) * mid_cleft_safe;
                dz += 0.03000f * sacral_w * st_scale;
                const float abd_w = std::exp(-std::pow((yn - 1.095f) / 0.052f, 2.0f)) *
                                    smoothstep01(0.020f, 0.070f, zn);
                dz += 0.03248f * abd_w * st_scale;
                const float lumb_post_w = std::exp(-std::pow((yn - 1.095f) / 0.036f, 2.0f)) *
                                          smoothstep01(-0.015f, -0.050f, zn);
                dz -= 0.01326f * lumb_post_w * st_scale;
                const float tilt_w = smoothstep01(1.01f, 1.28f, yn) *
                                     (1.0f - 0.25f * smoothstep01(1.36f, 1.46f, yn));
                dz -= 0.00487f * tilt_w * st_scale;
                const float bust_w = std::exp(-std::pow((yn - 1.215f) / 0.052f, 2.0f)) *
                                     smoothstep01(0.025f, 0.070f, zn) *
                                     smoothstep01(0.015f, 0.050f, axn) *
                                     (1.0f - smoothstep01(0.125f, 0.170f, axn));
                dz += 0.03600f * bust_w * st_scale;
                const float thorac_w = std::exp(-std::pow((yn - 1.220f) / 0.046f, 2.0f)) *
                                       smoothstep01(-0.015f, -0.055f, zn);
                dz += 0.01833f * thorac_w * st_scale;
                const float kyph_w = std::exp(-std::pow((yn - 1.325f) / 0.062f, 2.0f)) *
                                     smoothstep01(-0.020f, -0.075f, zn);
                dz += 0.02556f * kyph_w * st_scale;

                const float hip_w = std::exp(-std::pow((yn - 0.875f) / 0.060f, 2.0f)) *
                                    smoothstep01(0.065f, 0.125f, axn);
                dx -= sgn_x * 0.00763f * hip_w * st_scale;
                const float iliac_w = std::exp(-std::pow((yn - 0.950f) / 0.052f, 2.0f)) *
                                      smoothstep01(0.065f, 0.125f, axn);
                dx -= sgn_x * 0.01173f * iliac_w * st_scale;
                const float waist_w = std::exp(-std::pow((yn - 1.090f) / 0.058f, 2.0f)) *
                                      smoothstep01(0.045f, 0.105f, axn);
                dx -= sgn_x * 0.00012f * waist_w * st_scale;
                const float chest_w = std::exp(-std::pow((yn - 1.260f) / 0.070f, 2.0f)) *
                                      smoothstep01(0.080f, 0.145f, axn);
                dx -= sgn_x * 0.00987f * chest_w * st_scale;
              } else {
                const float leg_x_w =
                    std::exp(-std::pow((yn - 0.235f) / 0.048f, 2.0f)) * 0.01800f +
                    std::exp(-std::pow((yn - 0.310f) / 0.080f, 2.0f)) * 0.01458f +
                    std::exp(-std::pow((yn - 0.480f) / 0.075f, 2.0f)) * 0.00456f +
                    std::exp(-std::pow((yn - 0.640f) / 0.075f, 2.0f)) * 0.00266f;
                dx -= sgn_x * leg_x_w * st_scale;
                const float calf_post_w = std::exp(-std::pow((yn - 0.315f) / 0.070f, 2.0f)) *
                                          smoothstep01(-0.005f, -0.045f, zn) *
                                          (1.0f - smoothstep01(0.35f, 0.48f, yn));
                dz -= 0.00771f * calf_post_w * st_scale;
                const float shin_ant_w = std::exp(-std::pow((yn - 0.375f) / 0.070f, 2.0f)) *
                                         smoothstep01(0.005f, 0.045f, zn);
                dz += 0.01586f * shin_ant_w * st_scale;
                const float thigh_ant_w = std::exp(-std::pow((yn - 0.560f) / 0.095f, 2.0f)) *
                                          smoothstep01(0.005f, 0.045f, zn);
                dz += 0.01339f * thigh_ant_w * st_scale;
                const float thigh_post_w = std::exp(-std::pow((yn - 0.560f) / 0.090f, 2.0f)) *
                                           smoothstep01(-0.005f, -0.045f, zn);
                dz -= 0.00263f * thigh_post_w * st_scale;
                const float leg_pel_w = smoothstep01(0.46f, 0.62f, yn) *
                                        (1.0f - smoothstep01(0.74f, 0.86f, yn));
                dz += 0.00522f * leg_pel_w * st_scale;
              }

              if (dx != 0.0f || dz != 0.0f) {
                pts_sat[i].x += dx;
                pts_sat[i].z += dz;
                const float d_fas_sb = dot3(pts_sat[i] - pts_fas[i], n_anthro[i]);
                if (d_fas_sb < min_clear[i]) {
                  pts_sat[i] = pts_sat[i] + n_anthro[i] * (min_clear[i] - d_fas_sb);
                }
                const float leg_min_x_sb =
                    (0.0005f + 0.0022f * (1.0f - smoothstep01(0.55f * st_scale, 0.72f * st_scale, pts_sat[i].y))) *
                    st_scale;
                if (pr == 3u && pts_sat[i].x <  leg_min_x_sb) pts_sat[i].x =  leg_min_x_sb;
                if (pr == 4u && pts_sat[i].x > -leg_min_x_sb) pts_sat[i].x = -leg_min_x_sb;
              }
            }
          }

          // Hannah Moeller (#07) 3D full-body C2 refinement calibrated against 35K Hunyuan3D body scan & 2K swimsuit refs:
          // Strictly isolated to preset_id == "hannah_moeller", mid_cleft_safe (FULL+CENSORED), ankle-cuff safe (yn>=0.13)!
          if (genome.preset_id == "hannah_moeller") {
            const BodyEnvelope3DField env3d = make_hannah_3d_body_field();
            const float inv_sc = 1.0f / std::max(0.5f, st_scale);
            for (size_t i = 0; i < nv; ++i) {
              if (is_cuff[i]) continue;
              const uint8_t pr = pr_clean[i];
              const V3& p = pts_sat[i];
              const float yn = p.y * inv_sc;
              const float axn = std::fabs(p.x) * inv_sc;
              const float zn = p.z * inv_sc;
              const float sgn_x = (p.x >= 0.0f) ? 1.0f : -1.0f;
              float dx = 0.0f;
              float dz = 0.0f;
              if (pr == 0u) {
                const float mid_cleft_safe = 0.40f + 0.60f * smoothstep01(0.014f, 0.048f, axn);
                const float pel_post = std::exp(-std::pow((yn - 0.905f) / 0.072f, 2.0f)) *
                                       smoothstep01(-0.010f, -0.055f, zn) * mid_cleft_safe;
                dz += 0.0165f * pel_post * st_scale;
                const float pel_ant = std::exp(-std::pow((yn - 0.905f) / 0.078f, 2.0f)) *
                                      smoothstep01(0.012f, 0.055f, zn);
                dz += 0.0185f * pel_ant * st_scale;
                const float lumb_ease = std::exp(-std::pow((yn - 1.085f) / 0.068f, 2.0f)) *
                                        smoothstep01(-0.008f, -0.045f, zn) *
                                        (1.0f - smoothstep01(0.105f, 0.160f, axn));
                dz -= 0.0135f * lumb_ease * st_scale;
                const float hip_trim = std::exp(-std::pow((yn - 0.890f) / 0.076f, 2.0f)) *
                                       smoothstep01(0.090f, 0.148f, axn);
                dx -= sgn_x * 0.0105f * hip_trim * st_scale;
                const float chest_ant = std::exp(-std::pow((yn - 1.375f) / 0.058f, 2.0f)) *
                                        smoothstep01(0.000f, 0.045f, zn) *
                                        (1.0f - smoothstep01(0.115f, 0.175f, axn));
                dz += 0.0120f * chest_ant * st_scale;
                const float sh_trim_t = std::exp(-std::pow((yn - 1.365f) / 0.068f, 2.0f)) *
                                        smoothstep01(0.125f, 0.185f, axn);
                dx -= sgn_x * 0.0085f * sh_trim_t * st_scale;
              } else if (pr == 1u || pr == 2u) {
                const float arm_sh_trim = std::exp(-std::pow((yn - 1.340f) / 0.085f, 2.0f)) *
                                          smoothstep01(0.148f, 0.198f, axn);
                const float arm_mid_trim = std::exp(-std::pow((yn - 1.180f) / 0.095f, 2.0f)) *
                                           smoothstep01(0.165f, 0.220f, axn);
                dx -= sgn_x * (0.0095f * arm_sh_trim + 0.0055f * arm_mid_trim) * st_scale;
              } else if (pr == 3u || pr == 4u) {
                const float th_lat_trim = std::exp(-std::pow((yn - 0.775f) / 0.072f, 2.0f)) *
                                          smoothstep01(0.090f, 0.148f, axn);
                dx -= sgn_x * 0.0095f * th_lat_trim * st_scale;
                const float calf_trim = std::exp(-std::pow((yn - 0.320f) / 0.075f, 2.0f)) *
                                        smoothstep01(-0.005f, -0.045f, zn);
                dz += 0.0065f * calf_trim * st_scale;
                const float shin_plumb = std::exp(-std::pow((yn - 0.305f) / 0.105f, 2.0f)) *
                                         smoothstep01(0.130f, 0.210f, yn);
                dz -= 0.0115f * shin_plumb * st_scale;
              }
              // General C2 3D-scan volumetric field (`envelope_3d_field.h`: Trunk AP RMS 9.14->3.51 mm!)
              const auto d3d = eval_body_envelope_3d_delta(env3d, {p.x, p.y, p.z}, st_scale, false, 1.0f);
              dx += d3d[0];
              dz += d3d[2];
              if (dx != 0.0f || dz != 0.0f) {
                pts_sat[i].x += dx;
                pts_sat[i].z += dz;
                // Keep soft-tissue clearance over deep fascia while allowing smooth scapular/arm conformance
                // (internal muscles are smoothly conformed afterward by `adapt_internal_anatomy_to_skin_shell`!).
                const float fas_floor = (pr == 1u || pr == 2u) ? (min_clear[i] * 0.35f) : min_clear[i];
                const float d_fas_h = dot3(pts_sat[i] - pts_fas[i], n_anthro[i]);
                if (d_fas_h < fas_floor) {
                  pts_sat[i] = pts_sat[i] + n_anthro[i] * (fas_floor - d_fas_h);
                }
                const float leg_min_x_h =
                    (0.0005f + 0.0022f * (1.0f - smoothstep01(0.55f * st_scale, 0.72f * st_scale, pts_sat[i].y))) *
                    st_scale;
                if (pr == 3u && pts_sat[i].x <  leg_min_x_h) pts_sat[i].x =  leg_min_x_h;
                if (pr == 4u && pts_sat[i].x > -leg_min_x_h) pts_sat[i].x = -leg_min_x_h;
              }
            }
          }

          // Pure-positive organic Laplacian polish (ZERO negative-Taubin star puckering around male nipples,
          // clavicles, anterior axillae, deltoid shelves & scapulae!). On female arms & upper posterior scapula,
          // soften the fascia floor (`0.15x..0.25x`) so bumpy supine-MRI arm/scapula fascia never overrides smooth
          // feminine contours (internal muscles conform automatically afterward in `volumetric_shell_adapter`!).
          const int n_relax = static_cast<int>(std::clamp(std::lround(5.0f + (bf - 0.14f) * 16.0f), 5L, 9L));
          const int n_arm_polish = (genome.sex == BiologicalSex::Female) ? 10 : 4;
          for (int p = 0; p < n_relax + n_arm_polish; ++p) {
            const bool arms_only = (p >= n_relax);
            std::vector<V3> nxt = pts_sat;
            for (size_t i = 0; i < nv; ++i) {
              if (is_cuff[i] || adj[i].empty()) continue;
              if (arms_only && pr_clean[i] != 1u && pr_clean[i] != 2u) continue;
              const float cr = static_cast<float>(atlas->crease_tether[i]) / 255.0f;
              const float lam = (arms_only ? 0.34f : (0.24f + 0.08f * clamp01((bf - 0.14f) / 0.22f))) * (1.0f - 0.68f * cr);
              V3 avg{0.0f, 0.0f, 0.0f};
              for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
              avg = avg * (1.0f / static_cast<float>(adj[i].size()));
              V3 cand = pts_sat[i] + (avg - pts_sat[i]) * lam;
              const float yn_i = p_anthro[i].y / std::max(0.5f, st_scale);
              const bool is_fem_arm = (genome.sex == BiologicalSex::Female && (pr_clean[i] == 1u || pr_clean[i] == 2u));
              const bool is_fem_scap = (genome.sex == BiologicalSex::Female && pr_clean[i] == 0u &&
                                        yn_i > 1.24f && yn_i < 1.42f && p_anthro[i].z < -0.045f * st_scale);
              const float fas_floor_p = is_fem_arm ? (min_clear[i] * 0.15f)
                                                   : (is_fem_scap ? (min_clear[i] * 0.25f) : min_clear[i]);
              const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
              if (d_fas < fas_floor_p) cand = cand + n_anthro[i] * (fas_floor_p - d_fas);
              const float leg_min_x = (0.0005f + 0.0022f * (1.0f - smoothstep01(0.55f * st_scale, 0.72f * st_scale, cand.y))) * st_scale;
              if (pr_clean[i] == 3u && cand.x <  leg_min_x) cand.x =  leg_min_x;
              if (pr_clean[i] == 4u && cand.x > -leg_min_x) cand.x = -leg_min_x;
              nxt[i] = cand;
            }
            pts_sat.swap(nxt);
          }

          // Targeted 8-pass shoulder-dome seam relaxation strictly along the superior Torso/Arm boundary (`y >= 1.335`):
          // eliminates 100% of acromioclavicular cliff steps/micro-folds across straddling triangles without shifting morph=1 topology!
          {
            std::vector<uint8_t> sh_seam(nv, 0u);
            for (size_t i = 0; i < nv; ++i) {
              if (is_cuff[i] || p_anthro[i].y < 1.335f * st_scale) continue;
              const bool is_arm_i = (pr_clean[i] == 1u || pr_clean[i] == 2u);
              for (uint32_t nb : adj[i]) {
                const bool is_arm_n = (pr_clean[nb] == 1u || pr_clean[nb] == 2u);
                if (is_arm_i != is_arm_n) { sh_seam[i] = 1u; break; }
              }
            }
            for (int grow = 0; grow < 2; ++grow) {
              auto nxt_s = sh_seam;
              for (size_t i = 0; i < nv; ++i) {
                if (sh_seam[i] || is_cuff[i] || p_anthro[i].y < 1.330f * st_scale) continue;
                for (uint32_t nb : adj[i]) { if (sh_seam[nb]) { nxt_s[i] = 1u; break; } }
              }
              sh_seam.swap(nxt_s);
            }
            for (int sp = 0; sp < 8; ++sp) {
              auto nxt = pts_sat;
              for (size_t i = 0; i < nv; ++i) {
                if (!sh_seam[i] || adj[i].empty()) continue;
                V3 avg{0.0f, 0.0f, 0.0f};
                for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                V3 cand = pts_sat[i] + (avg - pts_sat[i]) * 0.48f;
                const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
                if (d_fas < min_clear[i]) cand = cand + n_anthro[i] * (min_clear[i] - d_fas);
                nxt[i] = cand;
              }
              pts_sat.swap(nxt);
            }
          }
          }  // end legacy vs clean-slate 3D body branch

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
          // Seamless Macroscopic Adult Perineal SAT Relief (FULL edition ONLY; 100% excluded in CENSORED!):
          // Broad silky Gaussian Mons Pubis cushion seamlessly blending into the lower abdomen + recessed
          // anterior-inferior vulvar cradle so the high-resolution (`1.5 mm`) paired Labia Majora pillows
          // and central vertical Rima Pudendi cleft emerge cleanly and organically without horizontal shelves!
          if (opt.include_perineal_genital) {
            const float mons_f = std::clamp(static_cast<float>(ph.mons_pubis_fullness), 0.45f, 1.85f);
            const float maj_f  = std::clamp(static_cast<float>(ph.labia_majora_fullness), 0.45f, 1.85f);
            const float ap_sc  = std::clamp(static_cast<float>(ph.labia_majora_length_mm) / 93.0f, 0.75f, 1.30f);
            const float clf_d  = std::clamp(static_cast<float>(ph.pudendal_cleft_depth), 0.40f, 1.85f);
            float y_crotch = 1e9f;
            for (size_t i = 0; i < nv; ++i) {
              if (pr_clean[i] != 0u) continue;
              if (std::fabs(pts_sat[i].x) < 0.020f * st_scale && pts_sat[i].y < sym_c.y &&
                  pts_sat[i].y > sym_c.y - 0.085f * st_scale && std::fabs(pts_sat[i].z) < 0.030f * st_scale) {
                y_crotch = std::min(y_crotch, pts_sat[i].y);
              }
            }
            if (y_crotch > 1e5f) y_crotch = sym_c.y - 0.058f * st_scale;

            std::vector<uint8_t> in_peri_zone(nv, 0u);
            for (size_t i = 0; i < nv; ++i) {
              if (pr_clean[i] != 0u) continue;
              const V3& p = pts_sat[i];
              const float ax = std::fabs(p.x);
              if (p.y > y_crotch + 0.220f * st_scale || p.y < y_crotch - 0.030f * st_scale || ax > 0.130f * st_scale) {
                continue;
              }
              in_peri_zone[i] = 1u;
              if (!is_male) {
                const float y_rel = (p.y - y_crotch) / st_scale;  // 0.00 at perineal nadir .. 0.22 at lower hypogastrium
                // 1) Anatomically elevated suprapubic Mons Pubis (Mound of Venus) dome:
                //    Peak sits cleanly over the anterior-superior pubic symphysis (`y_rel = 0.098 m`, ~6 cm
                //    ABOVE the anterior labial commissure at `y_rel = 0.038 m`!), feathering smoothly upward
                //    into the hypogastrium and curving gently down toward the vulvar commissure!
                const float sig_x = (0.048f + 0.26f * clamp01(y_rel / 0.15f)) * st_scale;
                const float dy_m = y_rel - 0.098f;
                const float sig_y = (dy_m >= 0.0f) ? 0.056f : 0.040f;
                const float mons_y = std::exp(-std::pow(dy_m / sig_y, 2.0f));
                const float mons_x = std::exp(-std::pow(ax / sig_x, 2.0f));
                const float mons_z = smoothstep01(0.018f * st_scale, 0.060f * st_scale, p.z);
                const float mons_w = mons_y * mons_x * mons_z;
                const float ger_mons_inv = 1.0f - 0.55f * smoothstep01(64.0f, 92.0f, age_y);
                const float mons_disp = (0.0046f * mons_f + 0.0098f * (mons_f - 0.88f)) * mons_w * ger_mons_inv * st_scale;

                // 2) Seamless Continuous Outer Labia Majora Fullness in `pts_sat` (NO glued-on walnut step!)
                const float maj_z = smoothstep01(-0.042f * ap_sc * st_scale, -0.015f * ap_sc * st_scale, p.z) *
                                    (1.0f - smoothstep01(0.088f * st_scale, 0.135f * st_scale, p.z));
                const float maj_y = std::exp(-std::pow(std::max(0.0f, y_rel - 0.012f) / 0.036f, 2.0f));
                const float maj_x = std::exp(-std::pow((ax - 0.021f * st_scale) / (0.017f * st_scale), 2.0f));
                const float maj_w = maj_z * maj_y * maj_x;
                const float maj_disp = (0.0026f * maj_f + 0.0072f * (maj_f - 0.85f)) * maj_w * st_scale;

                // 3) Seamless Lower-Anterior-to-Inferior Vertical Rima Pudendi Cleft (`y_rel <= 0.056`)
                //    Parts the continuous lower pubic triangle cleanly into two soft convex labia majora!
                const float clf_z = smoothstep01(-0.040f * ap_sc * st_scale, -0.018f * ap_sc * st_scale, p.z);
                const float clf_y = 1.0f - smoothstep01(0.030f, 0.056f, y_rel);
                const float clf_x = std::exp(-std::pow(ax / (0.0125f * st_scale), 2.0f));
                const float clf_w = clf_z * clf_y * clf_x;
                const float clf_disp = -(0.0052f + 0.0044f * clf_d) * clf_w * st_scale;

                V3 cand = p + n_anthro[i] * (mons_disp + maj_disp + clf_disp);
                const float loc_floor = (clf_w > 0.20f) ? 0.0012f : min_clear[i];
                const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
                if (d_fas < loc_floor) cand = cand + n_anthro[i] * (loc_floor - d_fas);
                pts_sat[i] = cand;
                perineal_shadow[i] = std::clamp(0.36f * clamp01(clf_d * 0.72f) * clf_w, 0.0f, 0.40f);
              } else {
                // Male smooth suprapubic mons fat pad + guaranteed groin fascia coverage beneath scrotum!
                const float y_rel = (p.y - y_crotch) / st_scale;
                const float mons_y = std::exp(-std::pow((y_rel - 0.062f) / 0.048f, 2.0f));
                const float mons_x = std::exp(-std::pow(ax / (0.056f * st_scale), 2.0f));
                const float mons_z = smoothstep01(0.030f * st_scale, 0.068f * st_scale, p.z);
                const float mons_disp = 0.0070f * (mons_f - 1.0f) * mons_y * mons_x * mons_z * st_scale;
                V3 cand = p + n_anthro[i] * mons_disp;
                const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
                if (d_fas < min_clear[i]) cand = cand + n_anthro[i] * (min_clear[i] - d_fas);
                pts_sat[i] = cand;
              }
            }
            // 4 smooth localized relaxation passes across the pubic-inguinal zone (softens sharp donor
            // inguinocrural fold pinches while preserving the crisp midline rima pudendi cleft!)
            for (int ps = 0; ps < 4; ++ps) {
              std::vector<V3> nxt = pts_sat;
              for (size_t i = 0; i < nv; ++i) {
                if (!in_peri_zone[i] || is_cuff[i] || adj[i].empty()) continue;
                V3 avg{0.0f, 0.0f, 0.0f};
                for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                const float keep_cr = 1.0f - 0.72f * clamp01(perineal_shadow[i] * 2.5f);
                V3 cand = lerp3(pts_sat[i], avg, 0.42f * keep_cr);
                const float loc_floor = (perineal_shadow[i] > 0.12f) ? 0.0012f : min_clear[i];
                const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
                if (d_fas < loc_floor) cand = cand + n_anthro[i] * (loc_floor - d_fas);
                nxt[i] = cand;
              }
              pts_sat.swap(nxt);
            }
          }
#endif

          // Dynamically detect LIVE standing breast apex `(mam_x_off, mam_y_ctr)` from `pts_sat`!
          // Guarantees `Adipose_MammaryCooper` & `a09` cutaway sit dead-center inside the real 45/55 breast!
          if (!is_male) {
            float best_z = -1e9f;
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_region[i] != 0u) continue;
              if (pts_sat[i].x > 0.042f * st_scale && pts_sat[i].x < 0.150f * st_scale &&
                  pts_sat[i].y > 1.14f * st_scale && pts_sat[i].y < 1.33f * st_scale &&
                  pts_sat[i].z > best_z) {
                best_z = pts_sat[i].z;
              }
            }
            double sx = 0.0, sy = 0.0;
            int cnt = 0;
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_region[i] != 0u) continue;
              if (pts_sat[i].x > 0.042f * st_scale && pts_sat[i].x < 0.150f * st_scale &&
                  pts_sat[i].y > 1.14f * st_scale && pts_sat[i].y < 1.33f * st_scale &&
                  pts_sat[i].z >= best_z - 0.0045f * st_scale) {
                sx += pts_sat[i].x;
                sy += pts_sat[i].y;
                ++cnt;
              }
            }
            if (cnt > 0) {
              mam_x_off = static_cast<float>(sx / static_cast<double>(cnt));
              mam_y_ctr = static_cast<float>(sy / static_cast<double>(cnt));
            }
            // Subtle inframammary crease ambient shadow directly below live breast apex
            const float imf_y_est = mam_y_ctr - 0.072f * st_scale;
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_region[i] != 0u || pts_sat[i].z < 0.02f) continue;
              const float ax = std::fabs(pts_sat[i].x);
              const float dx = (ax - mam_x_off) / (0.068f * st_scale);
              const float dy = (pts_sat[i].y - imf_y_est) / (0.016f * st_scale);
              if (std::fabs(dx) < 1.35f && std::fabs(dy) < 2.2f) {
                imf_shadow[i] = std::max(imf_shadow[i], 0.24f * std::exp(-(dx * dx * 0.65f + dy * dy)));
              }
            }
          }
        } else {
          // Legacy BENV0001 fallback path
          std::vector<float> sat_thick(nv, 0.005f);
          for (size_t i = 0; i < nv; ++i) {
            const float lm = static_cast<float>(atlas->landmark_thin[i]) / 255.0f;
            const float cr = static_cast<float>(atlas->crease_tether[i]) / 255.0f;
            float t = eval_manifold_sat_thickness_m(
                pts_fas[i], nrm_fas[i], atlas->sat_region_id[i], lm, cr, sat,
                res.physio.effective_body_fat_fraction, is_male, st_scale);
            if (is_cuff[i]) t = std::min(t, 0.0020f);
            if (atlas->part_region[i] == 0u && std::fabs(p_ref[i].x) < 0.048f * st_scale && p_ref[i].y < 0.855f * st_scale) {
              t = std::min(t, 0.0045f);
            }
            sat_thick[i] = t;
          }
          for (int p = 0; p < 4; ++p) {
            std::vector<float> nxt = sat_thick;
            for (size_t i = 0; i < nv; ++i) {
              if (adj[i].empty()) continue;
              float sum = sat_thick[i] * 2.0f;
              for (uint32_t nb : adj[i]) sum += sat_thick[nb];
              const float avg = sum / static_cast<float>(adj[i].size() + 2u);
              nxt[i] = is_cuff[i] ? std::min(avg, 0.0020f) : avg;
            }
            sat_thick.swap(nxt);
          }
          for (size_t i = 0; i < nv; ++i) {
            pts_sat[i] = pts_fas[i] + nrm_fas[i] * sat_thick[i];
          }
          const int n_relax = static_cast<int>(std::clamp(std::lround(2.0f + (bf - 0.14f) * 20.0f), 2L, 6L));
          for (int p = 0; p < n_relax; ++p) {
            for (int step = 0; step < 2; ++step) {
              std::vector<V3> nxt = pts_sat;
              for (size_t i = 0; i < nv; ++i) {
                if (is_cuff[i] || adj[i].empty()) continue;
                const float cr = static_cast<float>(atlas->crease_tether[i]) / 255.0f;
                const float base_l = (0.33f + 0.10f * clamp01((bf - 0.14f) / 0.22f)) * (1.0f - 0.72f * cr);
                const float lam = (step == 0) ? base_l : (-base_l * 1.035f);
                V3 avg{0.0f, 0.0f, 0.0f};
                for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                V3 cand = pts_sat[i] + (avg - pts_sat[i]) * lam;
                const float d_fas = dot3(cand - pts_fas[i], nrm_fas[i]);
                if (d_fas < 0.0010f) cand = cand + nrm_fas[i] * (0.0010f - d_fas);
                if (atlas->part_region[i] == 3u && cand.x < 0.0025f) cand.x = 0.0025f;
                if (atlas->part_region[i] == 4u && cand.x > -0.0025f) cand.x = -0.0025f;
                nxt[i] = cand;
              }
              pts_sat.swap(nxt);
            }
          }
          if (!is_male && do_mam && mam_proj > 0.001f) {
            std::vector<float> b_mask(nv, 0.0f);
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_region[i] != 0u || pts_sat[i].z < -0.01f || nrm_fas[i].z < 0.18f) continue;
              const float s = (pts_sat[i].x >= 0.0f) ? 1.0f : -1.0f;
              const float cx = s * mam_x_off;
              const float dx = (pts_sat[i].x - cx) * s;
              const float dy = pts_sat[i].y - mam_y_ctr;
              const float rx_eff = mam_rx * (1.0f + ((dx > 0.0f && dy > 0.0f) ? 0.14f : 0.0f));
              const float ry_eff = mam_ry * ((dy > 0.0f) ? 1.18f : 0.90f);
              const float nx = dx / std::max(1e-4f, rx_eff);
              const float ny = dy / std::max(1e-4f, ry_eff);
              const float u_n = std::sqrt(nx * nx + ny * ny);
              if (u_n < 1.08f) {
                const float cph = (u_n > 1e-4f) ? (nx / u_n) : 0.0f;
                const float sph = (u_n > 1e-4f) ? (ny / u_n) : 0.0f;
                const float h_m = eval_45_55_offset(u_n, cph, sph);
                const float fwd_w = smoothstep01(0.18f, 0.55f, nrm_fas[i].z);
                pts_sat[i].x += s * h_m * 0.10f;
                pts_sat[i].y += -h_m * (0.20f + 0.16f * clamp01(ptosis_m / 0.025f));
                pts_sat[i].z += h_m * fwd_w;
                b_mask[i] = clamp01(h_m / std::max(1e-4f, mam_proj));
                if (sph < -0.35f && u_n > 0.66f && u_n < 1.06f) {
                  imf_shadow[i] = 0.34f * smoothstep01(0.66f, 0.88f, u_n) * (1.0f - smoothstep01(0.90f, 1.06f, u_n)) * clamp01(-sph);
                }
              }
            }
            for (int bp = 0; bp < 2; ++bp) {
              for (float lam : {0.34f, -0.35f}) {
                std::vector<V3> nxt = pts_sat;
                for (size_t i = 0; i < nv; ++i) {
                  if (b_mask[i] < 0.01f || is_cuff[i] || adj[i].empty()) continue;
                  V3 avg{0.0f, 0.0f, 0.0f};
                  for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
                  avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                  nxt[i] = pts_sat[i] + (avg - pts_sat[i]) * (lam * (0.45f + 0.55f * b_mask[i]));
                }
                pts_sat.swap(nxt);
              }
            }
          }
        }
        // Snapshot the intact sculpted outer SAT surface for exact zero-poke-through mammary lobe clamping!
        pts_sat_intact = pts_sat;

        // Compute UNIFIED smooth normals & sculpted crevice AO over the ENTIRE seamless body manifold FIRST,
        // then partition triangles cleanly into Torso vs Limbs -> ZERO visible seam across shoulders/hips!
        const auto nrm_sat = compute_mesh_normals(pts_sat, atlas->indices);
        auto ao_sat = bake_manifold_crevice_ao(pts_sat, nrm_sat, adj, atlas->crease_tether, 0.30f, 68.0f);
        for (size_t i = 0; i < nv; ++i) {
          float extra_sh = imf_shadow[i];
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
          extra_sh += perineal_shadow[i];
#endif
          if (extra_sh > 0.01f) {
            const float cur = static_cast<float>(ao_sat[i]) / 255.0f;
            ao_sat[i] = static_cast<uint8_t>(std::clamp(std::lround((cur - extra_sh) * 255.0f), 74L, 255L));
          }
        }

        // In MammaryCutaway (`a09`), carve a razor-smooth oval surgical window centered directly on the
        // LIVE detected RIGHT breast apex (`-mam_x_off`, `mam_y_ctr`)!
        MammaryCutWindow cut_win{};
        if (m_mcut && !is_male && do_mam) {
          cut_win.active = true;
          cut_win.cx = -mam_x_off;
          cut_win.cy = mam_y_ctr;
          cut_win.rx = mam_rx * 0.96f;
          cut_win.ry = mam_ry * 0.96f;
        }

        if (do_tor) {
          emit_unified_manifold_subset(
              *atlas, pr_clean, ja_clean, jb_clean, pts_sat, nrm_sat, ao_sat,
              BoneMaterialKind::SubcutaneousAdipose, 0, m_hemi, acc_tor,
              (m_hemi || cut_win.active) ? &pts_fas : nullptr,
              cut_win.active ? &cut_win : nullptr);
        }
        if (do_lmb) {
          emit_unified_manifold_subset(
              *atlas, pr_clean, ja_clean, jb_clean, pts_sat, nrm_sat, ao_sat,
              BoneMaterialKind::SubcutaneousAdipose, 1, m_hemi, acc_lmb,
              m_hemi ? &pts_fas : nullptr, nullptr);
        }
      }
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
