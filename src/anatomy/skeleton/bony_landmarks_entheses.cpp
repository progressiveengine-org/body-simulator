// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton/skeleton_comp_common.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace skel_comp_detail;

void sculpt_ct_bony_landmarks_and_entheses(ProceduralBoneMesh& bone, const BodyGenome& genome) {
  const size_t nv = bone.positions.size() / 3u;
  if (nv < 24u || bone.normals.size() != nv * 3u || bone.material != BoneMaterialKind::CorticalBone) return;
  if (bone.vertex_ao.size() != nv) bone.vertex_ao.assign(nv, 232u);

  const auto& n = bone.name;
  const bool is_femur   = (n == "Femur_L" || n == "Femur_R");
  const bool is_tibia   = (n == "Tibia_L" || n == "Tibia_R");
  const bool is_fibula  = (n == "Fibula_L" || n == "Fibula_R");
  const bool is_humerus = (n == "Humerus_L" || n == "Humerus_R");
  const bool is_radius  = (n == "Radius_L" || n == "Radius_R");
  const bool is_ulna    = (n == "Ulna_L" || n == "Ulna_R");
  const bool is_pelvis  = (n == "Pelvis_L" || n == "Pelvis_R");
  const bool is_clavicle = (n == "Clavicula_L" || n == "Clavicula_R");
  const bool is_sacrum  = (n == "Sacrum");
  const bool is_calcaneus = (n == "Cal_L" || n == "Cal_R");
  const bool is_talus   = (n == "Tal_L" || n == "Tal_R");
  const bool is_patella = (n == "Patella_L" || n == "Patella_R");
  const bool is_sternum = (n == "Sternum");
  const bool is_head    = (n == "Head");
  const bool is_jaw     = (n == "Jaw");
  const bool is_hand_dp = (n.rfind("HandDistP", 0) == 0);
  const bool is_foot_dp = (n.rfind("FootDistP", 0) == 0);
  const bool is_phalanx_pm = (n.rfind("HandProxP", 0) == 0 || n.rfind("HandMidP", 0) == 0 ||
                              n.rfind("FootProxP", 0) == 0 || n.rfind("FootMidP", 0) == 0);
  const bool is_triquetrum = (n == "HandTriquetrum_L" || n == "HandTriquetrum_R");
  const bool is_vertebra = ((n.size() == 2u || n.size() == 3u) &&
                            (n[0] == 'C' || n[0] == 'T' || n[0] == 'L') &&
                            (n[1] >= '1' && n[1] <= '9'));
  const bool is_rib_1_10 = (n.rfind("Rib", 0) == 0) &&
                           (n.rfind("Rib11_", 0) != 0) &&
                           (n.rfind("Rib12_", 0) != 0);
  if (!is_femur && !is_tibia && !is_fibula && !is_humerus && !is_radius && !is_ulna &&
      !is_pelvis && !is_clavicle && !is_sacrum && !is_calcaneus && !is_talus &&
      !is_patella && !is_sternum && !is_head && !is_jaw && !is_hand_dp &&
      !is_foot_dp && !is_phalanx_pm && !is_triquetrum && !is_vertebra && !is_rib_1_10) {
    return;
  }

  const float side = (n.size() >= 2u && n[n.size() - 2u] == '_' && n.back() == 'L') ? 1.0f : -1.0f;
  const auto st = compute_stats(bone);
  const float sx = std::max(st.bmax.x - st.bmin.x, 1e-4f);
  const float sy = std::max(st.bmax.y - st.bmin.y, 1e-4f);
  const float sz = std::max(st.bmax.z - st.bmin.z, 1e-4f);

  if (is_rib_1_10) {
    // Volume-preserving Taubin smoothing: 5 passes on CT Rib 1 (+ mid-arch polish), 2 gentle passes on Rib 3..10
    const bool is_rib1 = (n == "Rib1_L" || n == "Rib1_R");
    const bool is_rib2 = (n == "Rib2_L" || n == "Rib2_R");
    std::vector<std::vector<uint32_t>> adj(nv);
    for (size_t t = 0; t + 2 < bone.indices.size(); t += 3u) {
      const uint32_t a = bone.indices[t], b = bone.indices[t + 1u], c = bone.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      adj[a].push_back(b); adj[a].push_back(c);
      adj[b].push_back(a); adj[b].push_back(c);
      adj[c].push_back(a); adj[c].push_back(b);
    }
    std::vector<float> tmp(nv * 3u);
    auto taubin_pass = [&](float lam, const std::vector<float>* mask) {
      bs::parallel_for(
          0u, nv,
          [&](size_t i) {
            const float w = (mask != nullptr) ? (*mask)[i] : 1.0f;
            if (adj[i].empty() || w <= 1e-4f) {
              tmp[i * 3u + 0u] = bone.positions[i * 3u + 0u];
              tmp[i * 3u + 1u] = bone.positions[i * 3u + 1u];
              tmp[i * 3u + 2u] = bone.positions[i * 3u + 2u];
              return;
            }
            float sx_a = 0.0f, sy_a = 0.0f, sz_a = 0.0f;
            for (uint32_t j : adj[i]) {
              sx_a += bone.positions[j * 3u + 0u];
              sy_a += bone.positions[j * 3u + 1u];
              sz_a += bone.positions[j * 3u + 2u];
            }
            const float inv_n = 1.0f / static_cast<float>(adj[i].size());
            const float lw = lam * w;
            tmp[i * 3u + 0u] = bone.positions[i * 3u + 0u] + (sx_a * inv_n - bone.positions[i * 3u + 0u]) * lw;
            tmp[i * 3u + 1u] = bone.positions[i * 3u + 1u] + (sy_a * inv_n - bone.positions[i * 3u + 1u]) * lw;
            tmp[i * 3u + 2u] = bone.positions[i * 3u + 2u] + (sz_a * inv_n - bone.positions[i * 3u + 2u]) * lw;
          },
          2048u);
      bone.positions.swap(tmp);
    };
    const int n_passes = is_rib1 ? 6 : (is_rib2 ? 0 : 2);
    const float lam_pos = is_rib1 ? 0.44f : 0.30f;
    const float lam_neg = is_rib1 ? -0.455f : -0.31f;
    for (int pass = 0; pass < n_passes; ++pass) {
      taubin_pass(lam_pos, nullptr);
      taubin_pass(lam_neg, nullptr);
    }
    // Anatomical costal blade sharpening (Crista costae + Sulcus costae on mid-shaft of Ribs 3..10)
    // and concave periosteal costochondral cup collar flare (Fovea costochondralis) on Ribs 2..10.
    Vec3 post_seed{st.mean.x, st.bmax.y, st.bmin.z};
    float best_post = 1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float vx = bone.positions[i * 3u];
      const float vy = bone.positions[i * 3u + 1u];
      const float vz = bone.positions[i * 3u + 2u];
      const float score = side * vx * 1.4f + vz - vy * 0.25f;
      if (score < best_post) {
        best_post = score;
        post_seed = {vx, vy, vz};
      }
    }
    const ThoracicBarrel rib_barrel{post_seed.x - side * 0.015f, post_seed.z - 0.02f, side};
    const RibEndCap rcap = extract_rib_end_cap(bone, post_seed, rib_barrel, 5);
    if (rcap.valid) {
      const Vec3 rim_plane = rcap.c_tip + rcap.t_exit * 0.0003f;
      bs::parallel_for(
          0u, nv,
          [&](size_t i) {
        const Vec3 p{bone.positions[i * 3u], bone.positions[i * 3u + 1u], bone.positions[i * 3u + 2u]};
        const Vec3 vn{bone.normals[i * 3u], bone.normals[i * 3u + 1u], bone.normals[i * 3u + 2u]};
        const Vec3 dp = p - rim_plane;
        const float axial = dot(dp, rcap.t_exit);
        const float radial = length(dp - rcap.t_exit * axial);
        const float d_tip_euc = length(p - rcap.c_tip);
        const float d_post_euc = length(p - post_seed);

        // 1. Mid-shaft anatomical Sulcus costae (inner-inferior groove) & crisp Crista costae (outer-inferior crest)
        if (!is_rib1 && !is_rib2 && d_tip_euc > 0.018f && d_post_euc > 0.025f) {
          const float shaft_w = smoothstepf_local(0.018f, 0.036f, d_tip_euc) *
                                smoothstepf_local(0.025f, 0.045f, d_post_euc);
          const Vec3 out_rad = normalize({p.x - (post_seed.x - side * 0.015f), 0.0f, p.z - (post_seed.z + 0.04f)});
          const float out_dot = dot(vn, out_rad);
          if (vn.y < -0.32f) {
            const float inf_w = smoothstepf_local(-0.32f, -0.78f, vn.y) * shaft_w;
            if (out_dot < -0.10f) {
              // Inner-inferior concave Sulcus costae (intercostal neurovascular groove)
              const float sulc_w = inf_w * smoothstepf_local(-0.10f, -0.60f, out_dot);
              bone.positions[i * 3u + 0u] -= vn.x * (0.00050f * sulc_w);
              bone.positions[i * 3u + 1u] += 0.00035f * sulc_w;
              bone.positions[i * 3u + 2u] -= vn.z * (0.00050f * sulc_w);
              const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
              bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.16f * sulc_w), 70.0f, 250.0f));
            } else if (out_dot > 0.12f) {
              // Crisp outer-inferior costal crest (Crista costae)
              const float cr_w = inf_w * smoothstepf_local(0.12f, 0.65f, out_dot);
              bone.positions[i * 3u + 1u] -= 0.00038f * cr_w;
            }
          }
        }

        // 1b. Posterior Costotransverse Rib Tubercle (Tuberculum costae, d ~ 13..29 mm from rib head)
        //     & Posterior Rib Angle crest (Angulus costae, d ~ 42..64 mm — M. iliocostalis attachment)!
        if (!is_rib1 && d_post_euc > 0.008f && d_post_euc < 0.072f && vn.z < -0.24f) {
          const float post_f = smoothstepf_local(-0.24f, -0.68f, vn.z);
          // Crisp Rib Tubercle eminence + medial neck sulcus separating Collum costae from Tuberculum costae
          const float w_tub = std::exp(-std::pow((d_post_euc - 0.021f) / 0.0062f, 2.0f)) * post_f;
          const float w_neck = std::exp(-std::pow((d_post_euc - 0.012f) / 0.0042f, 2.0f)) * post_f;
          if (w_tub > 0.03f) {
            bone.positions[i * 3u + 2u] -= 0.00105f * w_tub;
            bone.positions[i * 3u + 1u] -= 0.00030f * w_tub;
            const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
            bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f + 0.05f * w_tub), 70.0f, 252.0f));
          }
          if (w_neck > 0.03f) {
            bone.positions[i * 3u + 2u] += 0.00042f * w_neck;
            const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
            bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.16f * w_neck), 70.0f, 250.0f));
          }
          // Crisp oblique Posterior Rib Angle ridge (Angulus costae on Ribs 3..10)
          if (!is_rib2) {
            const float w_ang = std::exp(-std::pow((d_post_euc - 0.052f) / 0.0075f, 2.0f)) * post_f;
            if (w_ang > 0.04f) {
              bone.positions[i * 3u + 2u] -= 0.00062f * w_ang;
              const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
              bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.12f * w_ang), 70.0f, 250.0f));
            }
          }
        }

        // 2. Concave periosteal costochondral cup collar flare (-5.5..-1.4mm) + smooth anterior rim bevel
        if (radial < 0.016f) {
          const float side_w = std::clamp(1.0f - std::fabs(dot(vn, rcap.t_exit)) / 0.45f, 0.0f, 1.0f);
          if (is_rib1) {
            if (axial > -0.0030f && axial < 0.0035f) {
              const float ax_w = smoothstepf_local(-0.0030f, 0.0005f, axial);
              const float bev = 0.00035f * side_w * ax_w;
              if (bev > 1e-6f) {
                bone.positions[i * 3u + 0u] -= vn.x * bev;
                bone.positions[i * 3u + 1u] -= vn.y * bev;
                bone.positions[i * 3u + 2u] -= vn.z * bev;
              }
              const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
              bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.14f * ax_w), 70.0f, 250.0f));
            }
          } else if (axial > -0.0058f && axial < -0.0012f) {
            const float flare_w = std::exp(-std::pow((axial + 0.0030f) / 0.0014f, 2.0f)) * side_w;
            const float fl = (is_rib2 ? 0.00018f : 0.00032f) * flare_w;
            bone.positions[i * 3u + 0u] += vn.x * fl;
            bone.positions[i * 3u + 1u] += vn.y * fl;
            bone.positions[i * 3u + 2u] += vn.z * fl;
          } else if (axial >= -0.0014f && axial < 0.0032f) {
            const float ax_w = smoothstepf_local(-0.0014f, 0.0008f, axial);
            const float bev = 0.00028f * side_w * ax_w;
            if (bev > 1e-6f) {
              bone.positions[i * 3u + 0u] -= vn.x * bev;
              bone.positions[i * 3u + 1u] -= vn.y * bev;
              bone.positions[i * 3u + 2u] -= vn.z * bev;
            }
            const float cur_ao = static_cast<float>(bone.vertex_ao[i]);
            bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao * (1.0f - 0.15f * ax_w), 70.0f, 250.0f));
          }
        }
          },
          1024u);
    }
    return;
  }

  // Local proximal & distal X/Z bounds for Femur & Tibia (immune to valgus Q-angle!)
  float px_min = st.bmin.x, px_max = st.bmax.x;
  float dx_min = st.bmin.x, dx_max = st.bmax.x;
  float dz_min = st.bmin.z, dz_max = st.bmax.z;
  if (is_femur || is_tibia) {
    px_min = 1e9f; px_max = -1e9f;
    dx_min = 1e9f; dx_max = -1e9f; dz_min = 1e9f; dz_max = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = bone.positions[i * 3u], y = bone.positions[i * 3u + 1u], z = bone.positions[i * 3u + 2u];
      const float uy = (y - st.bmin.y) / sy;
      if (uy > 0.84f) { px_min = std::min(px_min, x); px_max = std::max(px_max, x); }
      if (uy < 0.14f) {
        dx_min = std::min(dx_min, x); dx_max = std::max(dx_max, x);
        dz_min = std::min(dz_min, z); dz_max = std::max(dz_max, z);
      }
    }
  }
  const float spx = std::max(px_max - px_min, 1e-4f);
  const float sdx = std::max(dx_max - dx_min, 1e-4f);
  const float sdz = std::max(dz_max - dz_min, 1e-4f);

  // Wolff's Law enthesis ruggedness scales naturally with skeletal muscle mass & biological robustness!
  const float smmi_fac = static_cast<float>(std::clamp((genome.metabolic.skeletal_muscle_mass_index - 6.0) / 5.0, 0.55, 1.45));
  const float sex_fac = (genome.sex == BiologicalSex::Male) ? 1.15f : 0.92f;
  const float enthesis_amp = std::clamp(smmi_fac * sex_fac, 0.55f, 1.50f);
  const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  // Scheuer & Black / Webb & Suchey (1985, PMID:4037067) / Schmeling (2004, PMID:14635069) late adult epiphyseal closure:
  const float clav_epiph_open = smoothstepf_local(28.0f, 18.2f, age_y);   // Medial clavicle sternal epiphysis (18..28y)
  const float iliac_epiph_open = smoothstepf_local(24.5f, 18.0f, age_y);  // Iliac crest apophysis Risser 4->5 (18..24y)
  const float isch_epiph_open = smoothstepf_local(21.5f, 18.0f, age_y);   // Ischial tuberosity apophysis (18..21y)
  const float sac_s12_open = smoothstepf_local(29.0f, 18.0f, age_y);      // Sacral S1-S2 transverse line (Belcastro 2008)

  auto gauss = [](float x, float mu, float sig) {
    const float d = (x - mu) / sig;
    return std::exp(-0.5f * d * d);
  };
  auto darken_ao = [&](size_t i, float amt) {
    const float cur = static_cast<float>(bone.vertex_ao[i]);
    bone.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur * (1.0f - amt), 78.0f, 255.0f));
  };

  // Precompute sternum sagittal tilt plane & 49-station CT half-width profile once before parallel dispatch
  // (eliminates thread_local hazards and guarantees bit-exact 1T == 8T output).
  const auto& sternum_bp = active_thorax_blueprint_params();
  float st_z_slope = 0.0f;
  float st_l_st = 0.14f;
  std::array<float, 49> st_ct_hw{};
  if (is_sternum) {
    double syy = 0.0, syz = 0.0;
    float y_jug_loc = -1e9f;
    for (size_t k = 0; k < nv; ++k) {
      if (std::fabs(bone.positions[k * 3u + 0u] - st.mean.x) < 0.012f) {
        y_jug_loc = std::max(y_jug_loc, bone.positions[k * 3u + 1u]);
      }
    }
    if (y_jug_loc < st.bmin.y) y_jug_loc = st.bmax.y;
    st_l_st = std::max(0.08f, y_jug_loc - st.bmin.y);
    st_ct_hw.fill(0.0f);
    for (size_t k = 0; k < nv; ++k) {
      const float px = bone.positions[k * 3u + 0u];
      const float py = bone.positions[k * 3u + 1u];
      const float pz = bone.positions[k * 3u + 2u];
      const double dyk = static_cast<double>(py - st.mean.y);
      const double dzk = static_cast<double>(pz - st.mean.z);
      syy += dyk * dyk;
      syz += dyk * dzk;
      const int bin = std::clamp(static_cast<int>(std::lround(((py - st.bmin.y) / st_l_st) * 48.0f)), 0, 48);
      st_ct_hw[static_cast<size_t>(bin)] = std::max(st_ct_hw[static_cast<size_t>(bin)], std::fabs(px - st.mean.x));
    }
    st_z_slope = (syy > 1e-8) ? static_cast<float>(syz / syy) : 0.0f;
    // Fill any sparse bins & apply gentle 2-pass smoothing so blueprint projection ratio is C1 smooth
    for (int b = 1; b < 49; ++b) if (st_ct_hw[static_cast<size_t>(b)] < 0.002f) st_ct_hw[static_cast<size_t>(b)] = st_ct_hw[static_cast<size_t>(b - 1)];
    for (int b = 47; b >= 0; --b) if (st_ct_hw[static_cast<size_t>(b)] < 0.002f) st_ct_hw[static_cast<size_t>(b)] = st_ct_hw[static_cast<size_t>(b + 1)];
    for (int pass = 0; pass < 2; ++pass) {
      std::array<float, 49> sm = st_ct_hw;
      for (int b = 1; b < 48; ++b) {
        sm[static_cast<size_t>(b)] = 0.25f * st_ct_hw[static_cast<size_t>(b - 1)] +
                                     0.50f * st_ct_hw[static_cast<size_t>(b)] +
                                     0.25f * st_ct_hw[static_cast<size_t>(b + 1)];
      }
      st_ct_hw = sm;
    }
  }
  const char vert_reg = is_vertebra ? n[0] : '\0';
  const int vert_num = is_vertebra ? std::atoi(n.c_str() + 1) : 0;

  bs::parallel_for(
      0u, nv,
      [&](size_t i) {
    float& x = bone.positions[i * 3u + 0u];
    float& y = bone.positions[i * 3u + 1u];
    float& z = bone.positions[i * 3u + 2u];
    const float nx = bone.normals[i * 3u + 0u];
    const float ny = bone.normals[i * 3u + 1u];
    const float nz = bone.normals[i * 3u + 2u];
    const float ux = (x - st.bmin.x) / sx;
    const float uy = (y - st.bmin.y) / sy;
    const float uz = (z - st.bmin.z) / sz;
    const float umed = (side > 0.0f) ? (1.0f - ux) : ux;
    const float ux_p = (x - px_min) / spx;
    const float umed_p = (side > 0.0f) ? (1.0f - ux_p) : ux_p;
    const float ux_d = (x - dx_min) / sdx;
    const float umed_d = (side > 0.0f) ? (1.0f - ux_d) : ux_d;
    const float uz_d = (z - dz_min) / sdz;
    const float n_med = -side * nx;

    // Deterministic fine physical micro-roughness (Sharpey-fiber enthesis grain, zero color artifacts!)
    const float hf = std::sin(x * 480.0f + y * 390.0f) * std::cos(z * 440.0f - y * 310.0f);

    if (is_femur) {
      // 1. Sharp posterior Linea aspera (double-lipped crest for adductors, vasti & short head biceps femoris!)
      const float w_la = gauss(uy, 0.50f, 0.24f) * std::pow(std::max(0.0f, -nz), 2.8f);
      if (w_la > 0.04f) {
        const float disp = (0.0022f + 0.0005f * hf) * enthesis_amp * w_la;
        z -= disp;
        darken_ao(i, 0.14f * w_la);
      }
      // 2. Gluteal tuberosity (rough posterolateral ridge below greater trochanter)
      const float w_gt = gauss(uy, 0.78f, 0.06f) * std::max(0.0f, -nz) * std::max(0.0f, -n_med);
      if (w_gt > 0.04f) {
        const float disp = (0.0018f + 0.0005f * hf) * enthesis_amp * w_gt;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.16f * w_gt);
      }
      // 3. Crisp superomedial Adductor Tubercle (adductor magnus tendon) & Medial/Lateral Epicondyles (MCL/LCL!)
      const float w_at = gauss(uy, 0.106f, 0.015f) * std::pow(std::max(0.0f, n_med), 1.8f) * gauss(uz_d, 0.44f, 0.16f);
      if (w_at > 0.05f) {
        x += nx * (0.0020f + 0.0004f * hf) * enthesis_amp * w_at;
        y += 0.0010f * enthesis_amp * w_at;
        darken_ao(i, 0.12f * w_at);
      }
      const float w_epi = gauss(uy, 0.068f, 0.016f) * std::pow(std::fabs(n_med), 2.2f) * gauss(uz_d, 0.44f, 0.16f);
      if (w_epi > 0.05f) {
        x += nx * (0.0014f + 0.0004f * hf) * enthesis_amp * w_epi;
        darken_ao(i, 0.12f * w_epi);
      }
      // 4. Crisp oblique lateral Popliteal Groove (Sulcus popliteus) directly below/behind lateral epicondyle!
      const float w_pop = gauss(uy, 0.044f, 0.011f) * gauss(uz_d, 0.34f, 0.14f) * std::pow(std::max(0.0f, -n_med), 1.8f);
      if (w_pop > 0.06f) {
        x -= nx * 0.0015f * w_pop;
        darken_ao(i, 0.34f * w_pop);
      }
      // 5. Medial & Lateral Supracondylar Lines framing the flat posterior Popliteal Surface (Facies poplitea)
      const float w_sc = gauss(uy, 0.175f, 0.055f) * std::pow(std::max(0.0f, -nz), 1.6f) *
                         std::max(gauss(umed_d, 0.16f, 0.08f), gauss(umed_d, 0.84f, 0.08f));
      if (w_sc > 0.05f) {
        z -= (0.0010f + 0.0003f * hf) * enthesis_amp * w_sc;
        darken_ao(i, 0.12f * w_sc);
      }
      // 6. Darkened cortical Intercondylar Fossa (ACL/PCL attachment notch!)
      const float w_icf = gauss(uy, 0.042f, 0.024f) * gauss(umed_d, 0.50f, 0.11f) * std::max(0.0f, -nz - 0.12f);
      if (w_icf > 0.05f) {
        darken_ao(i, 0.36f * w_icf);
      }
      // 7. Primary Femoral Diaphyseal Nutrient Foramen (Foramen nutricium femoris, Kizilkanat 2007 PMID:17351742):
      //    posterior along Linea aspera at 43% from proximal (uy=0.57), obliquely directed proximally (away from knee!)
      const float w_nf = gauss(uy, 0.570f, 0.0085f) * gauss(umed, 0.50f, 0.065f) * std::pow(std::max(0.0f, -nz), 2.2f);
      const float w_ng = gauss(uy, 0.548f, 0.016f) * gauss(umed, 0.50f, 0.045f) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_nf > 0.06f || w_ng > 0.08f) {
        z += 0.00145f * w_nf + 0.00042f * w_ng;
        darken_ao(i, 0.62f * w_nf + 0.24f * w_ng);
      }
    } else if (is_tibia) {
      // 1. Sharp Anterior Tibial Crest (Crista anterior tibiae — iconic anterior shin ridge!)
      const float w_sh = gauss(uy, 0.48f, 0.28f) * std::pow(std::max(0.0f, nz), 3.4f);
      if (w_sh > 0.05f) {
        z += 0.0018f * enthesis_amp * w_sh;
      }
      // 2. Crisp Inverted-Teardrop Tibial Tuberosity (smooth upper pad + rugged inferior patellar tendon enthesis!)
      const float w_tt = gauss(uy, 0.862f, 0.028f) * gauss(umed_p, 0.46f, 0.16f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_tt > 0.04f) {
        const float rough_inf = (uy < 0.865f) ? (0.0006f * hf) : 0.0f;
        z += (0.0028f + rough_inf) * enthesis_amp * w_tt;
        darken_ao(i, 0.18f * w_tt);
      }
      // 3. Prominent Anterolateral Gerdy's Tubercle (iliotibial tract insertion between tuberosity & fibular head!)
      const float w_gerdy = gauss(uy, 0.916f, 0.022f) * gauss(umed_p, 0.20f, 0.11f) *
                            std::max(0.0f, nz * 0.65f - n_med * 0.75f);
      if (w_gerdy > 0.05f) {
        const float disp = (0.0022f + 0.0004f * hf) * enthesis_amp * w_gerdy;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.16f * w_gerdy);
      }
      // 4. Crisp Twin Intercondylar Tubercles / Tibial Spines (Eminentia intercondylaris, PMID:43085067!)
      const float w_sp_m = gauss(uy, 0.985f, 0.022f) * gauss(umed_p, 0.56f, 0.055f) * gauss(uz, 0.46f, 0.15f) * std::max(0.0f, ny);
      const float w_sp_l = gauss(uy, 0.982f, 0.022f) * gauss(umed_p, 0.44f, 0.055f) * gauss(uz, 0.44f, 0.15f) * std::max(0.0f, ny);
      if (w_sp_m > 0.05f || w_sp_l > 0.05f) {
        y += (0.0018f * w_sp_m + 0.0015f * w_sp_l);
      }
      // 5. Posterior oblique Soleal Line (Linea musculi solei) & rough anteromedial Pes Anserinus enthesis
      const float soleal_y = 0.72f + 0.14f * (1.0f - umed);
      const float w_sl = gauss(uy, soleal_y, 0.028f) * std::pow(std::max(0.0f, -nz), 2.0f);
      if (w_sl > 0.04f) {
        z -= (0.0015f + 0.0004f * hf) * enthesis_amp * w_sl;
        darken_ao(i, 0.13f * w_sl);
      }
      const float w_pes = gauss(uy, 0.840f, 0.032f) * gauss(umed_p, 0.80f, 0.12f) * std::max(0.0f, n_med * 0.7f + nz * 0.7f);
      if (w_pes > 0.05f) {
        const float disp = (0.0008f + 0.0003f * hf) * enthesis_amp * w_pes;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.12f * w_pes);
      }
      // 6. Primary Tibial Nutrient Foramen (LARGEST nutrient foramen in the human skeleton! Kizilkanat 2007):
      //    posterior surface just below Soleal Line at 32% from proximal (uy=0.68), directed distally (away from knee!)
      const float w_tnf = gauss(uy, 0.680f, 0.0105f) * gauss(umed, 0.44f, 0.075f) * std::pow(std::max(0.0f, -nz), 2.2f);
      const float w_tng = gauss(uy, 0.706f, 0.018f) * gauss(umed, 0.44f, 0.055f) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_tnf > 0.06f || w_tng > 0.08f) {
        z += 0.00175f * w_tnf + 0.00050f * w_tng;
        darken_ao(i, 0.66f * w_tnf + 0.25f * w_tng);
      }
      // 7. Distal Posterior Malleolar Groove (Sulcus malleolaris — M. tibialis posterior tendon, Gray's 42nd ed.)
      const float w_mal = gauss(uy, 0.082f, 0.034f) * gauss(umed_d, 0.80f, 0.095f) * std::pow(std::max(0.0f, -nz), 2.0f);
      if (w_mal > 0.06f) {
        z += 0.00125f * w_mal;
        darken_ao(i, 0.30f * w_mal);
      }
    } else if (is_fibula) {
      // 1. Authentic pointed-blunt posterolateral Fibular Styloid Process (Apex capitis fibulae — biceps femoris & LCL!)
      //    Rises cleanly +3.4 mm toward the posterolateral tibial overhang WITHOUT disturbing the distal ankle mortise!
      if (uy > 0.91f) {
        const float top_t = std::clamp((uy - 0.91f) / 0.09f, 0.0f, 1.0f);
        const float w_sty = std::pow(top_t, 2.0f) * std::max(0.0f, 0.38f - n_med * 0.62f - nz * 0.45f);
        y += (0.0018f * top_t * top_t + 0.0028f * w_sty);
        x -= side * (0.0009f * w_sty);
        z -= 0.0008f * w_sty;
        if (w_sty > 0.08f) darken_ao(i, 0.12f * w_sty);
      }
      // 2. Slender constricted Fibular Neck (Collum fibulae — common fibular nerve groove!)
      const float w_neck = gauss(uy, 0.912f, 0.022f);
      if (w_neck > 0.05f) {
        x = st.mean.x + (x - st.mean.x) * (1.0f - 0.08f * w_neck);
        z = st.mean.z + (z - st.mean.z) * (1.0f - 0.08f * w_neck);
      }
      // 3. Primary Fibular Nutrient Foramen (posterior crest at 45% from proximal, uy=0.55, directed distally)
      const float w_fnf = gauss(uy, 0.550f, 0.009f) * std::pow(std::max(0.0f, -nz), 2.4f);
      if (w_fnf > 0.06f) {
        z += 0.00110f * w_fnf;
        darken_ao(i, 0.58f * w_fnf);
      }
    } else if (is_humerus) {
      // 1. Deepened Intertubercular (Bicipital) Groove anteriorly between greater & lesser tubercles
      const float w_bg = gauss(uy, 0.875f, 0.055f) * gauss(umed, 0.48f, 0.10f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_bg > 0.04f) {
        z -= 0.0020f * w_bg;
        darken_ao(i, 0.22f * w_bg);
      }
      // 2. Rough V-shaped Deltoid Tuberosity on mid-lateral shaft
      const float w_dt = gauss(uy, 0.56f, 0.075f) * std::pow(std::max(0.0f, -n_med), 2.2f);
      if (w_dt > 0.04f) {
        const float disp = (0.0017f + 0.0005f * hf) * enthesis_amp * w_dt;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.15f * w_dt);
      }
      // 3. Oblique Posterior Radial / Spiral Groove (Sulcus nervi radialis — radial nerve & profunda brachii!)
      const float rad_y = 0.52f + 0.14f * (umed - 0.50f);
      const float w_rg = gauss(uy, rad_y, 0.032f) * smoothstepf_local(0.28f, 0.72f, uy) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_rg > 0.05f) {
        z += 0.00095f * w_rg;
        darken_ao(i, 0.18f * w_rg);
      }
      // 4. Primary Humeral Nutrient Foramen (anteromedial surface at 55% from proximal, uy=0.45, directed distally toward elbow!)
      const float w_hnf = gauss(uy, 0.450f, 0.010f) * std::pow(std::max(0.0f, n_med * 0.65f + nz * 0.76f), 2.4f);
      if (w_hnf > 0.06f) {
        x -= nx * 0.00125f * w_hnf;
        z -= nz * 0.00125f * w_hnf;
        darken_ao(i, 0.60f * w_hnf);
      }
    } else if (is_radius) {
      // 1. Prominent Radial Tuberosity (Biceps brachii supination torque enthesis!)
      const float w_rt = gauss(uy, 0.84f, 0.038f) * std::max(0.0f, n_med * 0.75f + nz * 0.66f);
      if (w_rt > 0.04f) {
        const float disp = (0.0020f + 0.0004f * hf) * enthesis_amp * w_rt;
        x += nx * disp; z += nz * disp;
        darken_ao(i, 0.14f * w_rt);
      }
      // 2. Primary Radial Nutrient Foramen (anterior surface at 36% from proximal, uy=0.64, directed proximally toward elbow!)
      const float w_rnf = gauss(uy, 0.640f, 0.010f) * std::pow(std::max(0.0f, nz), 2.4f);
      if (w_rnf > 0.06f) {
        z -= 0.00110f * w_rnf;
        darken_ao(i, 0.56f * w_rnf);
      }
      // 3. Distal Dorsal Lister's Tubercle (Tuberculum dorsale) flanked by EPL & ECRB/ECRL extensor tendon grooves (Gray's 42nd ed.)!
      if (uy < 0.14f && nz < -0.35f) {
        const float dors = std::pow(std::max(0.0f, -nz), 1.8f);
        const float w_lister = gauss(uy, 0.068f, 0.022f) * gauss(umed, 0.48f, 0.085f) * dors;
        const float w_epl    = gauss(uy, 0.068f, 0.028f) * gauss(umed, 0.64f, 0.075f) * dors;
        const float w_ecrb   = gauss(uy, 0.068f, 0.028f) * gauss(umed, 0.30f, 0.085f) * dors;
        z += (-0.00145f * w_lister + 0.00095f * w_epl + 0.00085f * w_ecrb);
        darken_ao(i, 0.28f * std::max(w_epl, w_ecrb));
      }
    } else if (is_ulna) {
      // 1. Sharp interosseous border & Ulnar tuberosity (Brachialis)
      const float w_ut = gauss(uy, 0.85f, 0.036f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_ut > 0.04f) {
        z += (0.0016f + 0.0004f * hf) * enthesis_amp * w_ut;
        darken_ao(i, 0.14f * w_ut);
      }
      // 2. Primary Ulnar Nutrient Foramen (anterior surface at 34% from proximal, uy=0.66, directed proximally toward elbow!)
      const float w_unf = gauss(uy, 0.660f, 0.010f) * std::pow(std::max(0.0f, nz), 2.4f);
      if (w_unf > 0.06f) {
        z -= 0.00110f * w_unf;
        darken_ao(i, 0.56f * w_unf);
      }
      // 3. Distal Dorsal ECU Tendon Groove (Sulcus tendinis m. extensoris carpi ulnaris, Gray's 42nd ed.)
      const float w_ecu = gauss(uy, 0.058f, 0.026f) * gauss(umed, 0.44f, 0.11f) * std::pow(std::max(0.0f, -nz), 2.0f);
      if (w_ecu > 0.06f) {
        z += 0.00105f * w_ecu;
        darken_ao(i, 0.28f * w_ecu);
      }
    } else if (is_pelvis) {
      // 1. Sharper posteromedial Ischial Spine (Spina ischiadica — sacrospinous ligament & pelvic floor!)
      const float w_is = gauss(uy, 0.30f, 0.045f) * gauss(uz, 0.25f, 0.08f) * std::max(0.0f, n_med * 0.7f - nz * 0.7f);
      if (w_is > 0.04f) {
        x -= side * 0.0028f * w_is;
        z -= 0.0018f * w_is;
      }
      // 2. Rough Ischial Tuberosity (hamstring & sacrotuberous enthesis) + 18-21y Ischial Apophysis fusion seam!
      const float w_it = gauss(uy, 0.10f, 0.065f) * gauss(uz, 0.32f, 0.14f) * std::max(0.0f, -ny * 0.6f - nz * 0.8f);
      if (w_it > 0.04f) {
        const float disp = (0.0012f + 0.0005f * hf) * enthesis_amp * w_it;
        x += nx * disp; y += ny * disp; z += nz * disp;
        darken_ao(i, 0.16f * w_it);
      }
      if (isch_epiph_open > 0.02f) {
        const float w_ie = gauss(uy, 0.158f, 0.011f) * gauss(uz, 0.31f, 0.13f) * std::max(0.0f, -nz - 0.20f) * isch_epiph_open;
        if (w_ie > 0.04f) {
          x -= nx * 0.00045f * w_ie; y -= ny * 0.00045f * w_ie; z -= nz * 0.00045f * w_ie;
          darken_ao(i, 0.36f * w_ie);
        }
      }
      // 3. Crisp Pubic Tubercle (inguinal ligament attachment)
      const float w_pt = gauss(uy, 0.22f, 0.032f) * gauss(umed, 0.86f, 0.07f) * std::pow(std::max(0.0f, nz), 2.0f);
      if (w_pt > 0.05f) {
        z += 0.0015f * enthesis_amp * w_pt;
      }
      // 4. Late-Fusing Iliac Crest Apophysis Fusion Line (Risser 4->5, Webb & Suchey 1985, ages 18-24y!)
      if (iliac_epiph_open > 0.02f && uy > 0.82f) {
        // Follows superior iliac crest contour ~10 mm below outer crest summit, smoothly obliterating by age 24!
        const float crest_y = 0.918f - 0.055f * std::pow(uz - 0.48f, 2.0f);
        const float w_ic = gauss(uy, crest_y, 0.0095f) * smoothstepf_local(0.10f, 0.22f, uz) *
                           smoothstepf_local(0.92f, 0.78f, uz) * std::max(0.0f, 1.0f - std::fabs(ny)) * iliac_epiph_open;
        if (w_ic > 0.04f) {
          const float billow = 0.00042f * w_ic * (0.85f + 0.15f * hf);
          x -= nx * billow; y -= ny * billow; z -= nz * billow;
          darken_ao(i, 0.42f * w_ic);
        }
      }
    } else if (is_clavicle) {
      // 1. Medial Clavicular Sternal Epiphysis (Epiphysis sternalis claviculae — VERY LAST epiphysis to fuse
      //    in the human skeleton! Webb & Suchey 1985 PMID:4037067, Schmeling Stages 2-5, ages 18..28y!)
      if (clav_epiph_open > 0.02f && umed > 0.80f) {
        const float w_ep = gauss(umed, 0.892f, 0.015f) * clav_epiph_open;
        const float w_lip = std::max(gauss(umed, 0.870f, 0.014f), gauss(umed, 0.914f, 0.014f)) * clav_epiph_open;
        if (w_ep > 0.04f) {
          const float d_ep = (0.00068f + 0.00018f * hf) * w_ep;
          x -= nx * d_ep; y -= ny * d_ep; z -= nz * d_ep;
          darken_ao(i, 0.48f * w_ep);
        } else if (w_lip > 0.05f) {
          const float d_lp = 0.00028f * w_lip;
          x += nx * d_lp; y += ny * d_lp; z += nz * d_lp;
        }
      }
      // 2. Inferior Conoid Tubercle (Tuberculum conoideum), Trapezoid Line & Subclavian Groove (White/Folkens 3rd ed.)!
      if (ny < -0.22f) {
        const float inf_n = smoothstepf_local(-0.22f, -0.68f, ny);
        const float w_con = gauss(umed, 0.25f, 0.048f) * std::max(0.0f, -nz * 0.65f - ny * 0.75f);
        const float w_trp = gauss(umed, 0.16f, 0.042f) * inf_n;
        const float w_sub = smoothstepf_local(0.32f, 0.42f, umed) * smoothstepf_local(0.72f, 0.60f, umed) * inf_n;
        if (w_con > 0.05f) {
          y -= 0.00185f * enthesis_amp * w_con;
          z -= 0.00110f * enthesis_amp * w_con;
          darken_ao(i, 0.18f * w_con);
        }
        if (w_trp > 0.05f) {
          y -= (0.00085f + 0.00030f * hf) * enthesis_amp * w_trp;
          darken_ao(i, 0.16f * w_trp);
        }
        if (w_sub > 0.05f) {
          y += 0.00085f * w_sub;  // Recessed subclavian groove
          darken_ao(i, 0.22f * w_sub);
        }
      }
    } else if (is_sacrum) {
      // 1. Anterior Sacral Transverse Lines (Lineae transversae) + Late S1-S2 Synostosis Cleft (18-29y, Belcastro 2008)!
      const float uabs = std::fabs(ux - 0.5f) * 2.0f;
      if (nz > 0.28f && uabs < 0.46f) {
        const float ant_w = smoothstepf_local(0.28f, 0.72f, nz) * smoothstepf_local(0.46f, 0.30f, uabs);
        const float w_s12 = gauss(uy, 0.725f, 0.015f) * ant_w;
        const float w_s23 = gauss(uy, 0.515f, 0.014f) * ant_w;
        const float w_s34 = gauss(uy, 0.335f, 0.014f) * ant_w;
        if (w_s12 > 0.04f) {
          // Open recessed anterior S1-S2 epiphyseal cleft at 18-26y -> fuses into subtle raised adult ridge at 30y+!
          z += (-0.00115f * sac_s12_open + 0.00055f * (1.0f - sac_s12_open)) * w_s12;
          darken_ao(i, (0.44f * sac_s12_open + 0.14f) * w_s12);
        }
        const float w_lo = std::max(w_s23, w_s34);
        if (w_lo > 0.05f) {
          z += 0.00060f * w_lo;
          darken_ao(i, 0.14f * w_lo);
        }
      }
      // 2. Crisp Dorsal Median Sacral Crest (Crista sacralis mediana — fused S1-S4 spinous tubercles!)
      if (nz < -0.40f && uabs < 0.12f && uy > 0.18f && uy < 0.88f) {
        const float w_mc = gauss(uabs, 0.0f, 0.055f) * std::pow(std::max(0.0f, -nz), 2.0f);
        const float tub = 0.65f + 0.35f * std::cos(uy * 26.0f);
        z -= 0.00145f * enthesis_amp * w_mc * tub;
        darken_ao(i, 0.14f * w_mc);
      }
    } else if (is_calcaneus) {
      // 1. Lateral Peroneal Trochlea (Trochlea fibularis) flanked by fibularis brevis (sup) & longus (inf) tendon grooves!
      if (-n_med > 0.38f) {
        const float lat_w = smoothstepf_local(0.38f, 0.78f, -n_med);
        const float w_troch = gauss(uy, 0.38f, 0.055f) * gauss(uz, 0.62f, 0.10f) * lat_w;
        const float w_pbr   = gauss(uy, 0.49f, 0.045f) * gauss(uz, 0.62f, 0.13f) * lat_w;
        const float w_plg   = gauss(uy, 0.27f, 0.045f) * gauss(uz, 0.60f, 0.13f) * lat_w;
        x += nx * (0.00145f * w_troch - 0.00075f * w_pbr - 0.00085f * w_plg);
        darken_ao(i, 0.26f * std::max(w_pbr, w_plg));
      }
      // 2. Medial Sustentaculum Tali Underside FHL Tendon Groove (Sulcus tendinis m. flexoris hallucis longi!)
      const float w_fhl = gauss(uy, 0.48f, 0.065f) * gauss(uz, 0.56f, 0.13f) * std::max(0.0f, n_med * 0.70f - ny * 0.70f);
      if (w_fhl > 0.05f) {
        x -= nx * 0.00110f * w_fhl;
        y += 0.00065f * w_fhl;
        darken_ao(i, 0.34f * w_fhl);
      }
      // 3. Rough Lower Posterior Achilles Enthesis (Tuber calcanei) vs Smooth Upper Retrocalcaneal Bursa Facet!
      const float w_ach = gauss(uy, 0.36f, 0.14f) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_ach > 0.05f) {
        z -= (0.00085f + 0.00040f * hf) * enthesis_amp * w_ach;
        darken_ao(i, 0.16f * w_ach);
      }
    } else if (is_talus) {
      // Posterior Talar Process FHL Tendon Groove flanked by Medial & Lateral Posterior Tubercles (Gray's 42nd ed.)!
      if (uz < 0.22f && nz < -0.35f) {
        const float post_w = smoothstepf_local(-0.35f, -0.75f, nz) * smoothstepf_local(0.22f, 0.06f, uz);
        const float w_fhl  = gauss(umed, 0.48f, 0.075f) * gauss(uy, 0.36f, 0.14f) * post_w;
        const float w_tlat = gauss(umed, 0.30f, 0.075f) * gauss(uy, 0.36f, 0.14f) * post_w;
        const float w_tmed = gauss(umed, 0.66f, 0.075f) * gauss(uy, 0.38f, 0.14f) * post_w;
        z += (0.00135f * w_fhl - 0.00110f * w_tlat - 0.00085f * w_tmed);
        darken_ao(i, 0.36f * w_fhl);
      }
    } else if (is_patella) {
      // Authentic broad rounded adult chestnut/shield Patella (PMID:43101480 meta-analysis, n=3438):
      //   - Broader rounded upper-mid contour (zero over-pinched teardrop beak!)
      //   - Fine vertical anterior quadriceps fibrous striations & vascular striae on Facies anterior
      //   - Wiberg Type II posterior anatomy: wider gently concave lateral facet (~60%), narrower medial facet (~40%),
      //     smooth vertical median ridge (Crista patellae at umed=0.58), and rough bare non-articular inferior apex!
      const float dx = x - st.mean.x;
      // Broaden upper-mid body subtly (+5%) and gently round the inferior apex into a smooth blunt triangle
      const float broad_w = 1.055f - 0.085f * std::pow(std::max(0.0f, 0.34f - uy) / 0.34f, 2.0f);
      x = st.mean.x + dx * broad_w;
      if (uy < 0.25f) {
        const float t = (0.25f - uy) / 0.25f;
        y -= 0.0008f * t * t * (1.0f - std::min(1.0f, std::fabs(dx) / (0.5f * sx)));
      }
      if (nz > 0.32f) {
        // Ultra-subtle organic anterior cortical vascular micro-grain (ZERO artificial periodic scallop stripes!)
        const float grain = 0.55f * std::sin(dx * 760.0f + y * 240.0f) * std::cos(y * 520.0f - dx * 410.0f)
                          + 0.45f * std::sin(dx * 1420.0f - y * 310.0f);
        const float env_a = std::sin(std::clamp(uy, 0.10f, 0.90f) * kPi) * std::max(0.0f, nz - 0.32f);
        z += grain * 0.00008f * env_a;
        darken_ao(i, std::max(0.0f, -grain) * 0.025f * env_a);
      } else if (nz < -0.25f && uy > 0.22f && uy < 0.93f) {
        // Wiberg Type II posterior vertical median ridge (Crista patellae at umed=0.58) & concave lateral/medial facets!
        const float ridge = gauss(umed, 0.58f, 0.10f);
        const float lat_cup = gauss(umed, 0.28f, 0.15f);
        const float med_cup = gauss(umed, 0.80f, 0.11f);
        const float env_p = std::sin(std::clamp((uy - 0.20f) / 0.75f, 0.0f, 1.0f) * kPi) * std::max(0.0f, -nz - 0.22f);
        z += (-0.0014f * ridge + 0.0008f * lat_cup + 0.0005f * med_cup) * env_p;
      }
    } else if (is_sternum) {
      // Uses hoisted sternal sagittal tilt plane & 49-station CT half-width profile (`st_z_slope`, `st_l_st`, `st_ct_hw`)
      const auto& bp = sternum_bp;
      const float z_plane = st.mean.z + st_z_slope * (y - st.mean.y);
      const float dz_loc = z - z_plane;
      // 0. Flatten puffy CT anterior pillow into a crisp anatomical shield/dagger blade (Gray's 112/115/117 & Wikipedia)
      const float z_flat = (uy > 0.695f) ? 0.80f : 0.72f;
      const float xiph_thin = (uy < 0.16f) ? (1.0f - 0.28f * std::pow((0.16f - uy) / 0.16f, 1.5f)) : 1.0f;
      z = z_plane + dz_loc * z_flat * xiph_thin;

      // Coronal silhouette: smoothly blends v28 parametric profile with exact 49-station digitized blueprint `kBlueprintSternumHalfW`!
      const float dx_st = x - st.mean.x;
      const float w_shld = gauss(uy, 0.865f, 0.072f);
      const float w_neck = gauss(uy, 0.695f, 0.052f);
      const float w_body = smoothstepf_local(0.68f, 0.56f, uy) * smoothstepf_local(0.08f, 0.20f, uy);
      const float w_midb = gauss(uy, 0.340f, 0.120f);
      const float x_prof_base = 1.0f + 0.105f * w_shld - 0.135f * w_neck - 0.085f * w_body + 0.055f * w_midb;
      float x_prof = x_prof_base;
      if (bp.sternum_profile_blend > 1e-4f) {
        const float uy_jug = (y - st.bmin.y) / st_l_st;
        const float fu = std::clamp(uy_jug, 0.0f, 1.0f) * 48.0f;
        const size_t b0 = static_cast<size_t>(std::floor(fu));
        const size_t b1 = std::min<size_t>(b0 + 1u, 48u);
        const float fa = fu - static_cast<float>(b0);
        const float cur_hw = std::max(0.005f, st_ct_hw[b0] * (1.0f - fa) + st_ct_hw[b1] * fa);
        const float tar_hw = sample_blueprint_sternum_half_w(std::clamp(uy_jug, 0.0f, 1.0f)) * st_l_st * bp.sternum_width_scale;
        const float x_prof_bp = std::clamp(tar_hw / cur_hw, 0.48f, 1.62f);
        x_prof = x_prof_base * (1.0f - bp.sternum_profile_blend) + x_prof_bp * bp.sternum_profile_blend;
      }
      x = st.mean.x + dx_st * x_prof;

      // 1. Crisp transverse Manubriosternal Synchondrosis (Angulus sterni at uy=0.695) + sternebrae ridges (3-5)
      const float w_ms = gauss(uy, 0.695f, 0.012f);
      const float w_ms_lip = std::max(gauss(uy, 0.715f, 0.014f), gauss(uy, 0.675f, 0.014f));
      const float w_st = std::max({gauss(uy, bp.notch_uy[2], 0.010f), gauss(uy, bp.notch_uy[3], 0.010f), gauss(uy, bp.notch_uy[4], 0.010f)}) * 0.72f;
      if (w_ms > 0.08f) {
        z -= 0.0015f * w_ms * std::max(0.0f, nz);
        darken_ao(i, 0.52f * w_ms);
      } else {
        if (w_ms_lip > 0.06f) z += 0.00045f * w_ms_lip * std::max(0.0f, nz);
        if (w_st > 0.06f) {
          z += 0.00055f * w_st * std::max(0.0f, nz);
          darken_ao(i, 0.22f * w_st);
        }
      }
      // 2. Deep sculpted Jugular (suprasternal) U-notch (-5.2 mm) & oblique clavicular notch concavities
      const float abs_dx_st = std::fabs(x - st.mean.x);
      if (uy > 0.88f && ny > 0.22f && abs_dx_st < 0.016f) {
        const float w_jug = smoothstepf_local(0.88f, 0.99f, uy) *
                            std::exp(-std::pow(abs_dx_st / 0.0102f, 2.0f)) *
                            std::clamp((ny - 0.18f) / 0.68f, 0.0f, 1.0f);
        y -= 0.0052f * w_jug;
        darken_ao(i, 0.28f * w_jug);
      } else if (uy > 0.88f && ny > 0.20f && abs_dx_st > 0.013f && abs_dx_st < 0.034f) {
        const float w_cl = smoothstepf_local(0.88f, 0.98f, uy) *
                           std::exp(-std::pow((abs_dx_st - 0.0225f) / 0.0072f, 2.0f)) *
                           std::clamp((ny - 0.18f) / 0.70f, 0.0f, 1.0f);
        x -= nx * 0.0020f * w_cl;
        y -= ny * 0.0020f * w_cl;
        darken_ao(i, 0.24f * w_cl);
      }
      // Crisp anatomical lower sternal-body V-taper toward narrow xiphisternal junction (suppressed when blueprint profile handles it!)
      if (uy < 0.20f) {
        const float q = (0.20f - uy) / 0.20f;
        const float v_amp = 0.42f * (1.0f - 0.85f * bp.sternum_profile_blend);
        x = st.mean.x + (x - st.mean.x) * (1.0f - v_amp * std::pow(q, 1.55f));
      }
      // 3. Scalloped bilateral lateral costal notch facets (Incisurae costales I..VII) + convex inter-notch ridges
      const float lat_w = std::pow(std::clamp(std::fabs(nx), 0.0f, 1.0f), 1.7f);
      if (lat_w > 0.14f && uy > 0.015f && uy < 0.90f) {
        float w_cn = 0.0f;
        for (float nu : bp.notch_uy) {
          w_cn = std::max(w_cn, gauss(uy, nu, 0.022f));
        }
        if (w_cn > 0.10f) {
          x -= nx * 0.0017f * lat_w * w_cn;
          darken_ao(i, 0.28f * lat_w * w_cn);
        } else if (uy > 0.12f && uy < 0.66f) {
          // Subtle convex intercostal scallop crests between notches II..VI (Gray's 115 / OpenStax 721a)
          x += nx * 0.00055f * lat_w * (1.0f - w_cn * 4.0f);
        }
      }
    } else if (is_head) {
      const float dx = x - st.mean.x;
      const float dy = y - st.mean.y;
      const float dz = z - st.mean.z;
      // 1. Subtle maxillary Canine Fossa (`Fossa canina`, lateral to canine root eminence) + upper Juga transition
      if (dz > 0.054f && dy < -0.042f && dy > -0.074f && std::fabs(dx) < 0.036f && nz > 0.30f) {
        const float w_fossa = gauss(std::fabs(dx), 0.0235f, 0.0052f) * gauss(dy, -0.052f, 0.0065f) * std::max(0.0f, nz);
        const float w_can_up = gauss(std::fabs(dx), 0.0155f, 0.0036f) * gauss(dy, -0.058f, 0.0075f) * std::max(0.0f, nz);
        z += (0.00095f * w_can_up - 0.00105f * w_fossa);
        darken_ao(i, 0.16f * w_fossa);
      }
      // 2. Bilateral Infraorbital Foramina (CN V2 exit below orbital rims!) & Supraorbital Notches
      const float w_iof = gauss(std::fabs(dx), 0.0265f, 0.0026f) * gauss(dy, -0.0345f, 0.0026f) * std::max(0.0f, nz);
      const float w_sof = gauss(std::fabs(dx), 0.0245f, 0.0024f) * gauss(dy,  0.0045f, 0.0022f) * std::max(0.0f, nz);
      const float w_for = std::max(w_iof, w_sof);
      if (w_for > 0.08f) {
        z -= 0.0018f * w_for;
        darken_ao(i, 0.62f * w_for);
      }
      // 3. External Occipital Protuberance (Inion) & Superior Nuchal Line (trapezius / nuchal ligament enthesis!)
      const float w_nuch = gauss(dy, -0.032f, 0.008f) * gauss(dx, 0.0f, 0.042f) * std::pow(std::max(0.0f, -nz), 2.2f);
      if (w_nuch > 0.05f) {
        z -= (0.0018f + 0.0004f * hf) * enthesis_amp * w_nuch;
        darken_ao(i, 0.18f * w_nuch);
      }
      // 4. Bilateral Parietal Emissary Foramina (Foramina parietalia — flanking posterior sagittal suture, White/Folkens 3rd ed.)
      const float w_pf = gauss(std::fabs(dx), 0.0115f, 0.0019f) * gauss(uy, 0.825f, 0.016f) * gauss(uz, 0.245f, 0.022f)
                       * std::max(0.0f, ny * 0.72f - nz * 0.68f);
      if (w_pf > 0.08f) {
        x -= nx * 0.00110f * w_pf; y -= ny * 0.00110f * w_pf; z -= nz * 0.00110f * w_pf;
        darken_ao(i, 0.56f * w_pf);
      }
    } else if (is_jaw) {
      const float dx = x - st.mean.x;
      // 1. Bilateral Mental Foramina (Foramina mentalia — CN V3 exit on lateral chin body!)
      const float w_mf = gauss(std::fabs(dx), 0.0245f, 0.0025f) * gauss(uy, 0.24f, 0.036f) * std::max(0.0f, nz * 0.7f + std::fabs(nx) * 0.7f);
      if (w_mf > 0.08f) {
        x -= nx * 0.0015f * w_mf;
        z -= nz * 0.0015f * w_mf;
        darken_ao(i, 0.60f * w_mf);
      }
      // 2. Posterior symphyseal Mental Spines / Genial Tubercles (Spinae mentales — genioglossus tongue anchor!)
      const float w_gs = gauss(dx, 0.0f, 0.0055f) * gauss(uy, 0.22f, 0.055f) * std::pow(std::max(0.0f, -nz), 2.0f) * (uz > 0.65f ? 1.0f : 0.0f);
      if (w_gs > 0.05f) {
        z -= 0.0024f * w_gs;
        darken_ao(i, 0.14f * w_gs);
      }
      // 3. Rough Masseteric Tuberosity on outer mandibular angle (gonion)
      const float w_mt = gauss(uy, 0.28f, 0.12f) * gauss(uz, 0.22f, 0.14f) * std::max(0.0f, std::fabs(nx) - 0.45f);
      if (w_mt > 0.05f) {
        x += nx * (0.0009f + 0.0004f * hf) * enthesis_amp * w_mt;
        darken_ao(i, 0.14f * w_mt);
      }
      // 4. Anatomical Mental Fossa (`Fossa mentalis`, concave hollow below lower incisor roots above chin)
      if (uz > 0.72f && nz > 0.35f) {
        const float w_fment = gauss(dx, 0.0f, 0.0115f) * gauss(uy, 0.25f, 0.052f) * std::max(0.0f, nz);
        if (w_fment > 0.05f) {
          z -= 0.00085f * w_fment;
          darken_ao(i, 0.12f * w_fment);
        }
      }
    } else if (is_hand_dp) {
      // ALL 10 FINGERTIPS (HandDistP1..5 L/R):
      // Authentic horseshoe-shaped roughened ungual tuberosity (Tuberositas phalangis distalis),
      // paired lateral ungual spines (Spinae unguiculares), flat dorsal nail-bed plate, and crisp
      // proximal dorsal extensor-tendon nail-matrix ridge! Calibrated gently on sub-mm hybrid scans (nv >= 750)
      // and fuller on coarse fallback templates (nv < 750), 100% fixed topology morph=1.
      const bool is_thumb = (n.rfind("HandDistP1", 0) == 0);
      const bool is_hires = (nv >= 750u);
      const float dx_m = x - st.mean.x;
      const float dz_m = z - st.mean.z;
      const float abs_ux = std::fabs(dx_m) / (0.5f * sx);
      if (uy < 0.38f) {
        const float t = (0.38f - uy) / 0.38f;
        const float tuft_amp = is_hires ? (is_thumb ? 0.12f : 0.17f) : (is_thumb ? 0.34f : 0.38f);
        const float flare = tuft_amp * std::sin(std::pow(t, 0.78f) * kPi * 0.90f);
        // Paired lateral ungual spines (Spinae unguiculares) at proximal corners of horseshoe tuft
        const float spine_w = gauss(uy, 0.25f, 0.052f) * smoothstepf_local(0.52f, 0.90f, abs_ux);
        x = st.mean.x + dx_m * (1.0f + flare + (is_hires ? 0.11f : 0.16f) * spine_w);
        // Dorsal nail-bed plate flattening (-Z) so the fingertip shows a crisp flat ungual shelf
        const float flat_amp = is_hires ? (nz < -0.15f ? 0.14f : 0.07f) : 0.22f;
        z = st.mean.z + dz_m * (1.0f - flat_amp * std::pow(t, 0.85f));
        // Horseshoe palmar fibrofatty septa crest (micro-rugose ridge around outer rim + central palmar fossa!)
        if (nz > 0.18f) {
          const float rim_w = std::clamp(smoothstepf_local(0.36f, 0.80f, abs_ux) + smoothstepf_local(0.22f, 0.05f, uy), 0.0f, 1.0f);
          const float ridge = rim_w * std::sin(t * kPi);
          const float rug = 0.82f + 0.18f * std::sin(ux * 36.0f) * std::cos(uy * 44.0f);
          z += (is_hires ? 0.00034f : 0.00042f) * nz * ridge * rug;
          // Recessed central palmar fossa inside horseshoe arc
          const float fossa = (1.0f - rim_w) * std::sin(t * kPi) * nz;
          z -= (is_hires ? 0.00018f : 0.00022f) * fossa;
          darken_ao(i, 0.22f * ridge + 0.18f * fossa);
        }
      } else if (uy < 0.70f) {
        const float w_waist = std::sin(((uy - 0.38f) / 0.32f) * kPi);
        x = st.mean.x + dx_m * (1.0f - (is_hires ? 0.06f : 0.15f) * w_waist);
        // Subtle transverse dorsal nail-matrix groove (Sulcus unguicularis) proximal to nail plate
        if (nz < -0.25f) {
          const float w_sulc = gauss(uy, 0.60f, 0.070f) * (-nz);
          z += (is_hires ? 0.00020f : 0.00028f) * w_sulc;
          darken_ao(i, 0.15f * w_sulc);
        }
      } else {
        const float q_b = (uy - 0.70f) / 0.30f;
        if (!is_hires) x = st.mean.x + dx_m * (1.0f + 0.11f * q_b);
        // Crisp dorsal extensor-tendon ridge (Crista extensoria — exact origin of nail matrix!) & palmar FDP crest
        const float w_ext = gauss(uy, 0.84f, 0.075f) * std::max(0.0f, -nz);
        const float w_flx = gauss(uy, 0.78f, 0.075f) * std::max(0.0f, nz);
        z -= (is_hires ? 0.00032f : 0.00048f) * w_ext;
        z += (is_hires ? 0.00028f : 0.00042f) * w_flx;
        darken_ao(i, 0.16f * std::max(w_ext, w_flx));
      }
    } else if (is_foot_dp) {
      // ALL 10 TOETIPS (FootDistP1..5 L/R):
      // Authentic horseshoe pedal ungual tuberosity (Tuberositas phalangis distalis pedis),
      // paired lateral ungual spines, flat dorsal toenail-bed plate, and proximal extensor ridge
      // (especially giving toes 2-5 distinct horseshoe tufts instead of rounded capsules!)
      const bool is_hallux = (n.rfind("FootDistP1", 0) == 0);
      const bool is_hires = (nv >= 750u);
      const float dx_m = x - st.mean.x;
      const float dy_m = y - st.mean.y;
      const float abs_ux = std::fabs(dx_m) / (0.5f * sx);
      if (uz > 0.62f) {
        const float t = (uz - 0.62f) / 0.38f;
        const float tuft_amp = is_hires ? (is_hallux ? 0.13f : 0.22f) : (is_hallux ? 0.36f : 0.32f);
        const float flare = tuft_amp * std::sin(std::pow(t, 0.78f) * kPi * 0.90f);
        const float spine_w = gauss(uz, 0.74f, 0.055f) * smoothstepf_local(0.50f, 0.88f, abs_ux);
        x = st.mean.x + dx_m * (1.0f + flare + (is_hires ? 0.12f : 0.15f) * spine_w);
        const float flat_amp = is_hires ? (ny > 0.15f ? 0.15f : 0.07f) : 0.20f;
        y = st.mean.y + dy_m * (1.0f - flat_amp * std::pow(t, 0.85f));
        if (ny < -0.18f) {
          const float rim_w = std::clamp(smoothstepf_local(0.36f, 0.80f, abs_ux) + smoothstepf_local(0.78f, 0.95f, uz), 0.0f, 1.0f);
          const float ridge = rim_w * std::sin(t * kPi);
          const float rug = 0.82f + 0.18f * std::sin(ux * 34.0f) * std::cos(uz * 42.0f);
          y -= (is_hires ? 0.00035f : 0.00042f) * (-ny) * ridge * rug;
          const float fossa = (1.0f - rim_w) * std::sin(t * kPi) * (-ny);
          y += (is_hires ? 0.00018f : 0.00022f) * fossa;
          darken_ao(i, 0.24f * ridge + 0.18f * fossa);
        }
      } else if (uz > 0.30f) {
        const float w_waist = std::sin(((uz - 0.30f) / 0.32f) * kPi);
        x = st.mean.x + dx_m * (1.0f - (is_hires ? 0.07f : 0.14f) * w_waist);
        if (ny > 0.25f) {
          const float w_sulc = gauss(uz, 0.40f, 0.072f) * ny;
          y -= (is_hires ? 0.00020f : 0.00026f) * w_sulc;
          darken_ao(i, 0.15f * w_sulc);
        }
      } else {
        const float q_b = (0.30f - uz) / 0.30f;
        if (!is_hires) x = st.mean.x + dx_m * (1.0f + 0.12f * q_b);
        const float w_ext = gauss(uz, 0.16f, 0.075f) * std::max(0.0f, ny);
        y += (is_hires ? 0.00034f : 0.00045f) * w_ext;
        darken_ao(i, 0.16f * w_ext);
      }
    } else if (is_phalanx_pm) {
      // Proximal & middle hand/foot phalanges: lateral flexor tendon sheath crests & distal bicondylar trochlear groove
      const bool is_foot_p = (n.rfind("Foot", 0) == 0);
      const float abs_ux = std::fabs(x - st.mean.x) / (0.5f * sx);
      if (!is_foot_p) {
        // Subtle lateral palmar flexor crests (uy 0.28..0.72) + crisp central trochlear condyle groove (uy < 0.14)
        const float w_fl = gauss(uy, 0.50f, 0.18f) * smoothstepf_local(0.65f, 0.95f, abs_ux) * std::max(0.0f, nz);
        z += 0.00030f * w_fl;
        const float w_gr = smoothstepf_local(0.16f, 0.03f, uy) * gauss(abs_ux, 0.0f, 0.22f) * std::max(0.0f, -ny * 0.7f + std::fabs(nz) * 0.5f);
        y += 0.00038f * w_gr;
        darken_ao(i, 0.16f * w_gr);
      } else {
        const float w_gr = smoothstepf_local(0.84f, 0.97f, uz) * gauss(abs_ux, 0.0f, 0.22f) * std::max(0.0f, nz);
        z -= 0.00032f * w_gr;
        darken_ao(i, 0.16f * w_gr);
      }
    } else if (is_triquetrum) {
      // Pyramidal / Triangular Carpal Bone (Os triquetrum, FMA:23721):
      // Preserve 100% authentic 0.33 mm BoneHub Visible Human CT scan geometry when nv >= 750!
      if (nv >= 750u) {
        const float w_dc = gauss(uy, 0.56f, 0.16f) * std::pow(std::max(0.0f, -nz), 2.2f);
        darken_ao(i, 0.14f * w_dc);
      } else {
        const float dx_t = x - st.mean.x;
        const float dy_t = y - st.mean.y;
        const float dz_t = z - st.mean.z;
        const float u_uln = (side > 0.0f) ? (1.0f - ux) : ux;
        const float pyr = 1.0f - 0.25f * smoothstepf_local(0.46f, 0.98f, u_uln) * smoothstepf_local(0.70f, 0.08f, uy);
        y = st.mean.y + dy_t * pyr;
        z = st.mean.z + dz_t * pyr;
        const float w_dc = gauss(uy, 0.56f, 0.14f) * std::pow(std::max(0.0f, -nz), 2.2f);
        z -= 0.00105f * w_dc;
        darken_ao(i, 0.30f * w_dc);
        const float w_pis = smoothstepf_local(0.42f, 0.76f, u_uln) * gauss(uy, 0.42f, 0.20f) * std::pow(std::max(0.0f, nz), 2.0f);
        z -= 0.00065f * w_pis;
        const float w_rim = gauss(u_uln, 0.44f, 0.07f) * gauss(uy, 0.42f, 0.24f) * std::max(0.0f, nz);
        z += 0.00038f * w_rim;
        darken_ao(i, 0.16f * w_rim);
        const float w_lun = smoothstepf_local(0.32f, 0.08f, u_uln) * smoothstepf_local(0.40f, 0.82f, uy);
        x = st.mean.x + dx_t * (1.0f - 0.05f * w_lun);
      }
    } else if (is_vertebra) {
      // Regional posterior & transverse process osteology across ALL 24 adult vertebrae (C1-C7, T1-T12, L1-L5):
      // eliminates chubby rounded cartoon transverse processes & adds authentic facets, keels, mammillary & bifid tips!
      const char reg = vert_reg;
      const int vnum = vert_num;
      const float dx_v = x - st.mean.x;
      const float abs_x = std::fabs(dx_v);
      const float abs_ux = abs_x / (0.5f * sx);
      const float sgn_x = (dx_v >= 0.0f) ? 1.0f : -1.0f;

      if (reg == 'T') {
        // THORACIC T1-T12:
        // 1. Crisp anatomical Processus transversi (tapered, slightly swept posterosuperiorly, flattened club tip
        //    with concave anterior-lateral costal facet Fovea costalis processus transversi on T1-T10!)
        if (abs_ux > 0.42f && uz < 0.54f) {
          const float w_tp = smoothstepf_local(0.42f, 0.76f, abs_ux) * smoothstepf_local(0.54f, 0.34f, uz);
          const bool is_lower_t = (vnum >= 11);
          // Slim vertical bloat of transverse peduncle so it reads crisp & bony (not a chubby sausage!)
          const float y_c_tp = st.bmin.y + 0.62f * sy;
          y = y_c_tp + (y - y_c_tp) * (1.0f - (is_lower_t ? 0.14f : 0.22f) * w_tp * smoothstepf_local(0.95f, 0.62f, abs_ux));
          // Slight anatomical posterosuperior sweep on T1-T10; compact lateral/superior/inferior tubercles on T11-T12
          if (!is_lower_t) {
            z -= 0.0014f * w_tp * smoothstepf_local(0.55f, 0.96f, abs_ux);
            y += 0.0009f * w_tp * smoothstepf_local(0.60f, 0.96f, abs_ux);
            // Concave anterolateral costal facet (Fovea costalis processus transversi) + crisp peri-articular rim!
            const float w_cf = smoothstepf_local(0.76f, 0.96f, abs_ux) * std::max(0.0f, nz * 0.72f + (sgn_x * nx) * 0.55f);
            z -= 0.00105f * w_cf;
            darken_ao(i, 0.28f * w_cf);
            const float w_cfrim = gauss(abs_ux, 0.76f, 0.055f) * std::max(0.0f, nz * 0.55f + (sgn_x * nx) * 0.65f);
            z += 0.00048f * w_cfrim;
            // Crisp posterior transverse ligament ridge (-Z)
            const float w_pr = smoothstepf_local(0.58f, 0.92f, abs_ux) * std::pow(std::max(0.0f, -nz), 2.2f);
            z -= 0.00062f * w_pr;
            darken_ao(i, 0.16f * w_pr);
          } else {
            // T11-T12 transitional short stubby tubercles
            x = st.mean.x + dx_v * (1.0f - 0.12f * w_tp);
          }
        }
        // 2. Narrowed keeled triangular Spinous Process blade (Processus spinosus) + crisp posterior ridge!
        if (abs_ux < 0.24f && uz < 0.34f) {
          const float w_sp = smoothstepf_local(0.34f, 0.12f, uz) * smoothstepf_local(0.24f, 0.06f, abs_ux);
          x = st.mean.x + dx_v * (1.0f - 0.24f * w_sp);
          // Sharp dorsal median spinous crest (-Z)
          const float w_keel = smoothstepf_local(0.30f, 0.06f, uz) * gauss(abs_ux, 0.0f, 0.07f) * std::max(0.0f, -nz);
          z -= 0.00115f * w_keel;
          darken_ao(i, 0.18f * w_sp);
        }
        // 3. Shingled Thoracic Laminae (Laminae arcus vertebrae) & Coronal Zygapophyseal Facet Margins!
        //    Creates authentic roof-tile imbrication & crisp facet-joint articular clefts across T1-T12!
        if (abs_ux > 0.10f && abs_ux < 0.46f && uz < 0.44f && nz < -0.22f) {
          const float post_n = smoothstepf_local(-0.22f, -0.68f, nz);
          const float lat_band = smoothstepf_local(0.10f, 0.20f, abs_ux) * smoothstepf_local(0.46f, 0.34f, abs_ux);
          // Overlapping inferior lamina shingle bevel (roof-tile edge at uy ~ 0.26..0.46 + shaded interlaminar notch below)
          const float w_shingle = gauss(uy, 0.34f, 0.11f) * lat_band * post_n * smoothstepf_local(0.40f, 0.22f, uz);
          const float w_notch   = gauss(uy, 0.15f, 0.065f) * lat_band * post_n * smoothstepf_local(0.40f, 0.22f, uz);
          z -= 0.00088f * w_shingle;
          z += 0.00052f * w_notch;
          darken_ao(i, 0.24f * w_notch);
          // Crisp coronal Superior Articular Process (Processus articularis superior) rim & facet cleft
          const float w_fac_rim = gauss(uy, 0.78f, 0.095f) * smoothstepf_local(0.18f, 0.30f, abs_ux) *
                                  smoothstepf_local(0.48f, 0.36f, abs_ux) * post_n;
          const float w_fac_grv = gauss(uy, 0.64f, 0.055f) * lat_band * post_n;
          z -= 0.00078f * w_fac_rim;
          z += 0.00045f * w_fac_grv;
          darken_ao(i, 0.22f * w_fac_grv);
        }
        // 4. Posterolateral vertebral body costovertebral demifacets (Foveae costales superior & inferior)
        if (uz > 0.44f && uz < 0.70f && abs_ux > 0.22f && abs_ux < 0.52f) {
          const float w_df = gauss(uz, 0.56f, 0.07f) *
                             std::max(gauss(uy, 0.84f, 0.10f), gauss(uy, 0.22f, 0.10f)) *
                             std::max(0.0f, sgn_x * nx);
          x -= sgn_x * 0.00065f * w_df;
          darken_ao(i, 0.24f * w_df);
        }
      } else if (reg == 'L') {
        // LUMBAR L1-L5:
        // 1. Sleek flattened costal transverse blades (Processus costiformes, thinner AP & crisp dorsal crest)
        if (abs_ux > 0.44f && uz < 0.52f) {
          const float w_tp = smoothstepf_local(0.44f, 0.78f, abs_ux) * smoothstepf_local(0.52f, 0.34f, uz);
          const float z_c_tp = st.bmin.z + 0.38f * sz;
          z = z_c_tp + (z - z_c_tp) * (1.0f - 0.18f * w_tp);
          const float w_acc = gauss(abs_ux, 0.48f, 0.08f) * gauss(uy, 0.36f, 0.12f) * std::max(0.0f, -nz);
          z -= 0.0011f * w_acc;  // Accessory process (Processus accessorius)
          darken_ao(i, 0.18f * w_acc);
        }
        // 2. Paired Mammillary Processes (Processus mammillares) on posterior rim of superior articular facets
        if (uy > 0.62f && uz < 0.44f && abs_ux > 0.20f && abs_ux < 0.48f) {
          const float w_mam = gauss(abs_ux, 0.34f, 0.09f) * gauss(uy, 0.78f, 0.12f) * std::pow(std::max(0.0f, -nz), 1.8f);
          z -= 0.0014f * w_mam;
          darken_ao(i, 0.18f * w_mam);
        }
        // 3. Broad, flat quadrilateral lumbar spinous blade (Processus spinosus)
        if (abs_ux < 0.22f && uz < 0.32f) {
          const float w_sp = smoothstepf_local(0.32f, 0.10f, uz) * smoothstepf_local(0.22f, 0.06f, abs_ux);
          x = st.mean.x + dx_v * (1.0f - 0.18f * w_sp);
        }
      } else if (reg == 'C' && vnum >= 2) {
        // CERVICAL C2-C7:
        // Authentic bifid notched spinous tips on C2-C6; prominent unsplit C7 vertebra prominens!
        if (vnum <= 6 && abs_ux < 0.24f && uz < 0.24f) {
          const float w_bif = smoothstepf_local(0.24f, 0.04f, uz) * gauss(abs_ux, 0.0f, 0.055f) * std::max(0.0f, -nz);
          const float w_tub = smoothstepf_local(0.24f, 0.05f, uz) * gauss(abs_ux, 0.12f, 0.055f) * std::max(0.0f, -nz);
          z += 0.0014f * w_bif;  // Central bifid notch indentation
          z -= 0.0009f * w_tub;  // Twin posterolateral bifid tubercles
          darken_ao(i, 0.34f * w_bif);
        } else if (vnum == 7 && abs_ux < 0.20f && uz < 0.26f) {
          const float w_prom = smoothstepf_local(0.26f, 0.04f, uz) * gauss(abs_ux, 0.0f, 0.10f) * std::max(0.0f, -nz);
          z -= 0.0018f * w_prom;
        }
      }
    }
      },
      1024u);
}

}  // namespace bs::anatomy
