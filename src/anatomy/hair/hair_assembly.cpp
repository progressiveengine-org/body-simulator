// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `HairBuildState` state resolution, shared strand-material / auricle-deflection /
 * Cosserat-XPBD helpers and the public `bs::anatomy::attach_hair_to_skeleton` entry
 * point that drives the six follicle-anchored `Hair_*` layers.
 */
#include "anatomy/hair/hair_build_state.h"

namespace bs::anatomy::hair_detail {

bool HairBuildState::prepare() {
  res.shader = evaluate_hair_shader_uniforms(genotype);
  gp = evaluate_human_genotype(genotype);

  // Remove any previously attached Stage 3 Hair_* layers cleanly
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Hair_", 0) == 0;
  });

  // Locate live `Skin_HeadFace` + `BFAC0001` atlas (follicles anchor 1:1 to live morphed & FACS face!)
  face = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace" && !p.positions.empty()) {
      face = &p;
      break;
    }

  }
  atlas = FaceAtlas::global();
  if (!face || !atlas || !atlas->is_loaded()) return false;

  nv = face->positions.size() / 3u;
  if (nv != static_cast<size_t>(atlas->num_verts_)) return false;

  // Resolve hairstyle preset
  style = opt.style;
  if (style == HairStylePreset::AutoFromCharacter) {
    CharacterGenotypePreset cp{};
    if (parse_character_genotype_preset(genotype.preset_id, cp)) {
      style = default_hairstyle_for_character(cp);
    } else {
      style = (genome.sex == BiologicalSex::Male) ? HairStylePreset::LukasSideSweep : HairStylePreset::CanonicalShoulderWaves;
    }
  }
  if (opt.preserve_morph_topology) {
    style = HairStylePreset::LukasSideSweep;  // Uniform fixed-topology classic cut for 1:1 WebGL2 morphing
  }
  res.resolved_style = style;

  h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  is_male = (genome.sex == BiologicalSex::Male);
  age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  // Strictly zero change for age_years < 55 (preserves 22y Hannah, Lukas, Kira, Sabine 100%!).
  // Across 65..90y: smooth 50% strand sparsening, 27% finer shaft radius & pearlescent silvering.
  ger_thin = (age_f >= 55.0f) ? smoothstep01(65.0f, 90.0f, age_f) : 0.0f;
  const float age_gray = (age_f >= 55.0f) ? (0.985f * smoothstep01(55.0f, 84.0f, age_f)) : 0.0f;
  gray_frac = clamp01(std::max(gp.hair_graying_fraction_01, std::max(age_gray, 0.985f * ger_thin)));
  shaft_scale = clampf(gp.hair_shaft_diameter_um / 72.0f, 0.80f, 1.32f) * (1.0f - 0.27f * ger_thin);
  dens_sc = (opt.preserve_morph_topology ? 0.55f : clampf(opt.density_scale, 0.35f, 1.50f)) *
            (opt.preserve_morph_topology ? 1.0f : (1.0f - 0.50f * ger_thin));
  if (age_f >= 55.0f) {
    const float silver_w = smoothstep01(68.0f, 88.0f, age_f);
    if (silver_w > 1e-4f) {
      res.shader.hair_color[0] = res.shader.hair_color[0] * (1.0f - silver_w) + 0.70f * silver_w;
      res.shader.hair_color[1] = res.shader.hair_color[1] * (1.0f - silver_w) + 0.71f * silver_w;
      res.shader.hair_color[2] = res.shader.hair_color[2] * (1.0f - silver_w) + 0.74f * silver_w;
      res.shader.hair_color[3] *= (1.0f - 0.92f * silver_w);
      res.shader.hair_params[0] *= (1.0f - 0.92f * silver_w);
      res.shader.hair_params[1] = std::max(res.shader.hair_params[1], gray_frac);
      res.shader.hair_params[2] = clampf(res.shader.hair_params[2] * (1.0f - 0.14f * silver_w) + 0.04f * silver_w, 0.18f, 0.34f);
    }
  }

  // Extract live face positions, normals, head center & live sculpted bilateral auricle bounds (Stage 4.21 ear-tuck collider!)
  f_pos.assign(nv, V3{});
  f_nrm.assign(nv, V3{});
  V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  ear_min_y = 1e9f;
  ear_max_y = -1e9f;
  ear_z_post = 1e9f;
  ear_z_ant = -1e9f;
  ear_x_root = 1e9f;
  size_t ear_v_cnt = 0u;
  for (size_t i = 0; i < nv; ++i) {
    f_pos[i] = {face->positions[i * 3u], face->positions[i * 3u + 1u], face->positions[i * 3u + 2u]};
    f_nrm[i] = norm3({face->normals[i * 3u], face->normals[i * 3u + 1u], face->normals[i * 3u + 2u]});
    bmin.x = std::min(bmin.x, f_pos[i].x); bmax.x = std::max(bmax.x, f_pos[i].x);
    bmin.y = std::min(bmin.y, f_pos[i].y); bmax.y = std::max(bmax.y, f_pos[i].y);
    bmin.z = std::min(bmin.z, f_pos[i].z); bmax.z = std::max(bmax.z, f_pos[i].z);
    if (atlas->facs_weights[i * 8u + 7u] >= 75u && std::fabs(atlas->pos_female[i * 3u]) > 0.0772f) {
      ear_min_y = std::min(ear_min_y, f_pos[i].y);
      ear_max_y = std::max(ear_max_y, f_pos[i].y);
      ear_z_post = std::min(ear_z_post, f_pos[i].z);
      ear_z_ant = std::max(ear_z_ant, f_pos[i].z);
      ear_x_root = std::min(ear_x_root, std::fabs(f_pos[i].x));
      ++ear_v_cnt;
    }
  }
  head_c = V3{0.0f, bmax.y - 0.118f * h_scale, 0.5f * (bmin.z + bmax.z) - 0.010f * h_scale};
  if (ear_v_cnt < 12u) {
    ear_min_y = head_c.y - 0.036f * h_scale;
    ear_max_y = head_c.y + 0.022f * h_scale;
    ear_z_post = head_c.z - 0.036f * h_scale;
    ear_z_ant = head_c.z + 0.018f * h_scale;
    ear_x_root = 0.068f * h_scale;
  }

  // Measure EXACT live scaled facial landmarks directly from live `Eyes_GullstrandGlobes` & `Skin_HeadFace`
  // so eyebrows, eyelashes, beard & vellus stay 100% locked under any craniofacial proportion scale (e.g. 1.095x)!
  {
    const auto& ref_lm = is_male ? atlas->lm_male : atlas->lm_female;
    V3 el_sum{}, er_sum{};
    size_t el_cnt = 0u, er_cnt = 0u;
    for (const auto& sp : skel.parts) {
      if (sp.name != "Eyes_GullstrandGlobes" || sp.positions.empty()) continue;
      const size_t env = sp.positions.size() / 3u;
      const bool has_m = (sp.vertex_material.size() == env);
      for (size_t i = 0u; i < env; ++i) {
        if (has_m && sp.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::ScleraCornea)) continue;
        const V3 ep{sp.positions[i * 3u], sp.positions[i * 3u + 1u], sp.positions[i * 3u + 2u]};
        if (ep.x >= 0.0f) { el_sum = el_sum + ep; ++el_cnt; }
        else { er_sum = er_sum + ep; ++er_cnt; }
      }
      break;
    }
    if (el_cnt < 8u || er_cnt < 8u) {
      el_sum = {}; er_sum = {}; el_cnt = 0u; er_cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas->follicles[i * 4u + 2u] < 110u) continue;
        if (f_pos[i].x >= 0.0f) { el_sum = el_sum + f_pos[i]; ++el_cnt; }
        else { er_sum = er_sum + f_pos[i]; ++er_cnt; }
      }
    }
    if (el_cnt >= 4u && er_cnt >= 4u) {
      live_eye_l = el_sum * (1.0f / static_cast<float>(el_cnt));
      live_eye_r = er_sum * (1.0f / static_cast<float>(er_cnt));
    } else {
      live_eye_l = {ref_lm.eye_l[0] * h_scale, ref_lm.eye_l[1] * h_scale, ref_lm.eye_l[2] * h_scale};
      live_eye_r = {ref_lm.eye_r[0] * h_scale, ref_lm.eye_r[1] * h_scale, ref_lm.eye_r[2] * h_scale};
    }
    const float atlas_ipd = std::max(0.030f, std::fabs(ref_lm.eye_l[0] - ref_lm.eye_r[0]));
    const float live_ipd = std::fabs(live_eye_l.x - live_eye_r.x);
    const float head_h_est = bmax.y - bmin.y;
    const float prop_floor = (head_h_est > 0.23f * h_scale) ? (h_scale * 1.090f) : (h_scale * 0.85f);
    live_head_scale = clampf(std::max(live_ipd / atlas_ipd, prop_floor), h_scale * 0.85f, h_scale * 1.25f);

    auto map_atlas_landmark = [&](const std::array<float, 3>& lm_a) -> V3 {
      const V3 target{lm_a[0], lm_a[1], lm_a[2]};
      float best_d2 = 1e9f;
      size_t best_i = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        const V3 ap{atlas->pos_female[i * 3u], atlas->pos_female[i * 3u + 1u], atlas->pos_female[i * 3u + 2u]};
        const V3 d = ap - target;
        const float d2 = dot3(d, d);
        if (d2 < best_d2) { best_d2 = d2; best_i = i; }
      }
      const V3 ap_b{atlas->pos_female[best_i * 3u], atlas->pos_female[best_i * 3u + 1u], atlas->pos_female[best_i * 3u + 2u]};
      return f_pos[best_i] + (target - ap_b) * live_head_scale;
    };
    live_mouth_ctr = map_atlas_landmark(ref_lm.mouth_ctr);
    live_nose_tip = map_atlas_landmark(ref_lm.nose_tip);
    // Align cranial center Y to the live scaled skull height (`1.095x` cranium -> exact ponytail/collider anchor!)
    head_c.y = bmax.y - 0.118f * live_head_scale;
  }

  // Smooth bilateral auricle ear-tuck deflection zone so scalp strands sweep cleanly over/around pinna

  collider.build(*face, head_c);

  // Stage 4.12: Build live multi-body anatomical collision rig (72x48 head shell + neck + shoulders + upper thorax)
  // and couple wet-hair optical darkening & sleeker longitudinal specular roughness into Chiang hair shader!
  hair_wet = clamp01(opt.physics.wetness_01);
  if (hair_wet > 0.01f) {
    const float dark_w = 1.0f - 0.34f * hair_wet;
    res.shader.hair_color[0] *= dark_w;
    res.shader.hair_color[1] *= dark_w;
    res.shader.hair_color[2] *= dark_w;
    res.shader.hair_params[2] = std::max(0.14f, res.shader.hair_params[2] * (1.0f - 0.36f * hair_wet));
  }
  phys_rig = physics::build_hair_collision_rig_from_skeleton(
      skel, genome, {head_c.x, head_c.y, head_c.z});
  phys_rig.head.n_phi = HeadSurfaceCollider::kPhi;
  phys_rig.head.n_theta = HeadSurfaceCollider::kTheta;
  phys_rig.head.r_grid = collider.r_max.data();

  const float wind_mag = std::sqrt(opt.physics.wind_mps[0] * opt.physics.wind_mps[0] +
                                   opt.physics.wind_mps[1] * opt.physics.wind_mps[1] +
                                   opt.physics.wind_mps[2] * opt.physics.wind_mps[2]);
  run_xpbd_physics = !opt.preserve_morph_topology && opt.physics.enable_physics &&
                      (wind_mag > 0.05f || hair_wet > 0.05f ||
                       std::fabs(opt.physics.gravity_mps2[0]) > 0.25f ||
                       std::fabs(opt.physics.gravity_mps2[2]) > 0.25f);

  return true;
}

/// Smooth C-infinity bilateral elliptical pinna ear-tuck deflection zone so scalp strands glide
/// cleanly OVER the curved upper-posterior helix rim or flush BEHIND the posterior rim without EVER
/// jumping across the ear concha or carving a rectangular bald wedge behind the upper ear!
V3 HairBuildState::deflect_around_auricles(V3 q) const {
  const float ax = std::fabs(q.x);
  // Activate strictly in the lateral pinna envelope (keep medial retro-auricular scalp follicles flush!).
  if (ax <= ear_x_root - 0.0085f * h_scale) return q;
  const float y_c = 0.5f * (ear_min_y + ear_max_y);
  const float z_c = 0.5f * (ear_z_post + ear_z_ant);
  const float ry = std::max(0.018f * h_scale, 0.5f * (ear_max_y - ear_min_y) + 0.0046f * h_scale);
  const float rz = std::max(0.014f * h_scale, 0.5f * (ear_z_ant - ear_z_post) + 0.0048f * h_scale);
  const float dy = (q.y - y_c) / ry;
  const float dz = (q.z - z_c) / rz;
  const float rho2 = dy * dy + dz * dz;
  constexpr float kRPad = 1.18f;
  if (rho2 >= kRPad * kRPad) return q;
  const float wx = smoothstep01(ear_x_root - 0.0085f * h_scale, ear_x_root + 0.0005f * h_scale, ax);
  const float wr = 1.0f - smoothstep01(0.95f, kRPad, std::sqrt(rho2));
  const float w = clamp01(wx * wr);
  if (w < 1e-4f) return q;

  // Single branch-free ray-ellipse projection from an off-center pole inside the lower-anterior concha
  // (`dy0 = -0.28, dz0 = +0.14`): upper/mid strands glide smoothly UP-AND-OVER the curved upper helix,
  // rear strands hug flush right behind the curved posterior rim (ZERO Z-jumps & ZERO bald ear triangle!).
  constexpr float kRTgt = 1.04f;
  if (rho2 < kRTgt * kRTgt) {
    const float vy = dy + 0.28f;
    const float vz = dz - 0.14f;
    const float vl = std::sqrt(vy * vy + vz * vz);
    const float uy = (vl > 1e-4f) ? (vy / vl) : 0.88f;
    const float uz = (vl > 1e-4f) ? (vz / vl) : -0.47f;
    const float b = dy * uy + dz * uz;
    const float c = rho2 - kRTgt * kRTgt;
    const float s = -b + std::sqrt(std::max(0.0f, b * b - c));
    const float ty = y_c + (dy + s * uy) * ry;
    const float tz = z_c + (dz + s * uz) * rz;
    q.y = q.y + (ty - q.y) * w;
    q.z = q.z + (tz - q.z) * w;
  }
  return q;
}

/// Pigmented (`HairStrand` 186) vs silver-white (`HairStrand` 187) strand material picker.
/// Temple-first IRF4 graying pattern for realistic 45y-95y salt-and-pepper & silver hair!
uint8_t HairBuildState::pick_strand_mat(uint32_t seed, const V3& root_p, bool is_beard) {
  if (gray_frac < 0.02f) return static_cast<uint8_t>(BoneMaterialKind::HairStrand);
  const float temple_w = smoothstep01(0.052f * h_scale, 0.078f * h_scale, std::fabs(root_p.x)) *
                         smoothstep01(head_c.z - 0.03f * h_scale, head_c.z + 0.04f * h_scale, root_p.z);
  // Above 85% graying (ages 78-95y), smoothly unify to full pearlescent silver-white with zero zebra stripes!
  const float senile_unify = smoothstep01(0.84f, 0.96f, gray_frac);
  const float base_mul = 0.88f + 0.16f * senile_unify;
  const float prob = clamp01(gray_frac * (is_beard ? 1.15f : (base_mul + 0.45f * temple_w * (1.0f - senile_unify))));
  if (rand01(seed ^ 0x9E3779B9u) < prob) {
    ++res.gray_strands;
    return static_cast<uint8_t>(BoneMaterialKind::HairStrandGray);
  }
  return static_cast<uint8_t>(BoneMaterialKind::HairStrand);
}

void HairBuildState::apply_xpbd_to_spine(std::vector<V3>& sp, uint32_t seed, float stiff_m) {
  if (!run_xpbd_physics || sp.size() < 3u) return;
  std::vector<std::array<float, 3>> arr(sp.size());
  for (size_t i = 0; i < sp.size(); ++i) arr[i] = {sp[i].x, sp[i].y, sp[i].z};
  const auto pr = physics::solve_single_hair_strand_xpbd(arr, phys_rig, opt.physics, seed, stiff_m);
  res.physics_report.strands_solved += pr.strands_solved;
  res.physics_report.total_nodes += pr.total_nodes;
  res.physics_report.collision_pushes += pr.collision_pushes;
  res.physics_report.non_finite_nodes += pr.non_finite_nodes;
  res.physics_report.max_length_strain_pct = std::max(res.physics_report.max_length_strain_pct, pr.max_length_strain_pct);
  res.physics_report.max_tip_displacement_mm = std::max(res.physics_report.max_tip_displacement_mm, pr.max_tip_displacement_mm);
  for (size_t i = 0; i < sp.size(); ++i) sp[i] = {arr[i][0], arr[i][1], arr[i][2]};
}

/// Geriatric (68..95y) soft loosely-gathered silver nape/occiput bun + airy wispy ear/neck/temple
/// and forehead silver baby hairs replacing the tight youthful high ponytail (0 change for age < 55).
void build_geriatric_silver_nape_bun_and_wisps(
    HairBuildState& st, ProceduralBoneMesh& scalp_mesh, const V3& tie_pt, float ger_bun_w) {
  const float hs = st.h_scale;
  const float bun_coil = smoothstep01(0.0f, 0.75f, ger_bun_w);
  const float tail_drop = (1.0f - bun_coil) * 0.085f * hs;
  const V3 bun_c = st.collider.push_outside(tie_pt + V3{0.002f * hs, -0.006f * hs, -0.015f * hs}, 0.012f * hs);
  std::vector<V3> sp, fsp;

  // A. Soft loosely-gathered silver nape/occiput chignon bun + escaping airy bun loops.
  const size_t n_bun = static_cast<size_t>(std::max(96.0f, 240.0f * st.dens_sc));
  for (size_t bi = 0u; bi < n_bun; ++bi) {
    const uint32_t seed = 0x90B1u + static_cast<uint32_t>(bi * 2654435761u);
    const bool loose = ((bi % 4u) == 0u);
    const float th0 = rand01(seed + 1u) * 2.0f * kPi;
    const float r_maj = (loose ? (0.018f + 0.016f * rand01(seed + 2u)) : (0.011f + 0.017f * std::sqrt(rand01(seed + 2u)))) * hs;
    const float z_lay = rand_signed(seed + 3u) * 0.009f * hs;
    const float arc = (1.05f + 1.35f * rand01(seed + 4u)) * kPi * (0.45f + 0.55f * bun_coil);
    sp.clear();
    for (int k = 0; k <= 10; ++k) {
      const float u = static_cast<float>(k) * 0.1f, a = th0 + u * arc, rm = r_maj * (0.78f + 0.30f * std::sin(u * kPi));
      V3 q = bun_c + V3{std::cos(a) * rm * 1.18f, std::sin(a) * rm * 0.88f - tail_drop * u * u - (loose ? 0.006f * u * hs : 0.0f),
                        z_lay - (loose ? 0.013f : 0.008f) * hs * std::sin(u * kPi)};
      sp.push_back(st.collider.push_outside(st.deflect_around_auricles(q), 0.0018f * hs));
    }
    const uint8_t mat = st.pick_strand_mat(seed, bun_c, false);
    emit_tapered_strand_tube(scalp_mesh, sp, (loose ? 0.00018f : 0.00028f) * st.shaft_scale * hs,
                             1.22f, mat, 4u, 3u, 0.80f, 0.50f, 0.88f, rand_signed(seed + 5u) * 0.08f, false);
    for (int sf = 0; sf < 3; ++sf) {
      const uint32_t ss = seed ^ (static_cast<uint32_t>(sf + 1) * 747796405u);
      fsp = sp;
      const float jx = rand_signed(ss + 1u) * 0.0018f * hs, jy = rand_signed(ss + 2u) * 0.0016f * hs;
      for (size_t k = 1u; k < fsp.size(); ++k) {
        const float uk = static_cast<float>(k) / static_cast<float>(fsp.size() - 1u);
        fsp[k] = st.collider.push_outside(fsp[k] + V3{jx * uk, jy * uk, 0.0f}, 0.0014f * hs);
      }
      emit_native_hair_curve(scalp_mesh, fsp, (0.000026f + 0.000018f * rand01(ss + 3u)) * st.shaft_scale * hs,
                             mat, 4u, 3u, 0.80f, 0.52f, 0.90f, rand_signed(ss + 4u) * 0.10f);
    }
    ++st.res.scalp_strands;
  }

  // B. Airy wispy silver ear-framing & retro-auricular neck tendrils.
  for (int side = 0; side < 2; ++side) {
    const float s = (side == 0) ? 1.0f : -1.0f;
    std::vector<uint32_t> side_v;
    for (size_t i = 0u; i < st.nv; ++i) {
      if (st.atlas->facs_weights[i * 8u + 7u] > 16u || st.atlas->follicles[i * 4u] < 24u) continue;
      const V3& p = st.f_pos[i];
      if (p.x * s > 0.042f * hs && p.y >= st.ear_min_y - 0.004f * hs && p.y <= st.ear_max_y + 0.042f * hs &&
          p.z >= st.ear_z_post - 0.036f * hs && p.z <= st.ear_z_ant + 0.024f * hs) side_v.push_back(static_cast<uint32_t>(i));
    }
    if (side_v.empty()) continue;
    const size_t n_w = static_cast<size_t>(std::max(14.0f, 44.0f * st.dens_sc));
    for (size_t wi = 0u; wi < n_w; ++wi) {
      const uint32_t ws = 0x90E1u + static_cast<uint32_t>((static_cast<size_t>(side) * 256u + wi) * 2246822519u);
      const uint32_t vi = side_v[(wi * 374761393u) % side_v.size()];
      const V3 r0 = st.f_pos[vi] - st.f_nrm[vi] * (0.00014f * hs);
      const float wlen = (0.032f + 0.042f * rand01(ws + 1u)) * hs, out_b = (0.0035f + 0.0065f * rand01(ws + 2u)) * hs, ph = rand01(ws + 3u) * 2.0f * kPi;
      sp.clear();
      for (int k = 0; k <= 10; ++k) {
        const float u = static_cast<float>(k) * 0.1f;
        V3 q = r0 + V3{s * (out_b * std::sin(u * kPi * 0.90f) - 0.006f * u * u * hs) + std::sin(u * 1.9f * kPi + ph) * 0.0028f * u * hs,
                       -wlen * std::pow(u, 1.06f), (-0.012f * u + 0.0026f * std::cos(u * 1.7f * kPi + ph) * u) * hs};
        if (u > 0.05f && u < 0.78f) q = st.deflect_around_auricles(q);
        const float cw = smoothstep01(st.head_c.y - 0.155f * hs, st.head_c.y - 0.095f * hs, q.y);
        if (cw > 1e-3f) q = q + (st.collider.push_outside(q, (0.0008f + 0.0020f * u) * hs) - q) * cw;
        sp.push_back(q);
      }
      const uint8_t mat = st.pick_strand_mat(ws, r0, false);
      for (int sf = 0; sf < 3; ++sf) {
        const uint32_t ss = ws ^ (static_cast<uint32_t>(sf + 1) * 3266489917u);
        fsp = sp;
        const float dx_j = rand_signed(ss + 1u) * 0.0014f * hs, dz_j = rand_signed(ss + 2u) * 0.0012f * hs;
        for (size_t k = 1u; k < fsp.size(); ++k) {
          const float uk = static_cast<float>(k) / static_cast<float>(fsp.size() - 1u);
          fsp[k] = st.deflect_around_auricles(fsp[k] + V3{dx_j * uk, 0.0f, dz_j * uk});
        }
        emit_native_hair_curve(scalp_mesh, fsp, (0.000022f + 0.000014f * rand01(ss + 3u)) * st.shaft_scale * hs,
                               mat, 4u, 3u, 0.82f, 0.56f, 0.92f, rand_signed(ss + 4u) * 0.11f);
      }
      ++st.res.scalp_strands;
    }
  }
}

}  // namespace bs::anatomy::hair_detail

namespace bs::anatomy {

/// Attaches Stage 3 (`Hair_Scalp`, `Hair_Eyebrows`, `Hair_Eyelashes`, `Hair_FacialBeard`) plus
/// the Stage 4.12/4.25 vellus and body-hair layers onto the live skeleton.
HairBuildResult attach_hair_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const HairBuildOptions& opt) {
  hair_detail::HairBuildState state(skel, genome, genotype, opt);
  if (!state.prepare()) return state.res;
  state.build_scalp_layer();
  state.build_eyebrows_layer();
  state.build_eyelashes_layer();
  state.build_beard_layer();
  state.build_vellus_layer();
  state.build_pubic_axillary_layer();
  return state.res;
}

}  // namespace bs::anatomy
