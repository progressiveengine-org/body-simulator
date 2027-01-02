// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `FaceHeadState` state resolution, `Skin_HeadFace` / auricle / nasal assembly, the
 * clean-room Gullstrand eyeball and oral cavity attachment stages, and the public
 * `bs::anatomy::attach_face_head_to_skeleton` entry point.
 */
#include "anatomy/clean_slate_3d_body_frame.h"
#include "anatomy/face/face_state.h"
#include "core/parallel_for.h"

#include <atomic>
#include <mutex>

namespace bs::anatomy::face_detail {

namespace {

/// Compact contiguous CSR adjacency list preserving exact ascending triangle-order neighbors.
struct FlatAdjacency {
  std::vector<uint32_t> off;
  std::vector<uint32_t> nbrs;

  inline bool empty_at(size_t i) const noexcept { return off[i] == off[i + 1u]; }
  inline uint32_t degree_at(size_t i) const noexcept { return off[i + 1u] - off[i]; }
};

inline FlatAdjacency build_masked_flat_adjacency(
    size_t nv,
    const std::vector<uint32_t>& indices,
    const std::vector<uint8_t>& tri_active) {
  FlatAdjacency g;
  g.off.assign(nv + 1u, 0u);
  const size_t n_tri = indices.size() / 3u;
  for (size_t t = 0u; t < n_tri; ++t) {
    if (!tri_active[t]) continue;
    const uint32_t a = indices[t * 3u];
    const uint32_t b = indices[t * 3u + 1u];
    const uint32_t c = indices[t * 3u + 2u];
    g.off[a + 1u] += 2u;
    g.off[b + 1u] += 2u;
    g.off[c + 1u] += 2u;
  }
  for (size_t i = 0u; i < nv; ++i) g.off[i + 1u] += g.off[i];
  g.nbrs.resize(g.off[nv]);
  std::vector<uint32_t> cur(g.off.begin(), g.off.begin() + static_cast<std::ptrdiff_t>(nv));
  for (size_t t = 0u; t < n_tri; ++t) {
    if (!tri_active[t]) continue;
    const uint32_t a = indices[t * 3u];
    const uint32_t b = indices[t * 3u + 1u];
    const uint32_t c = indices[t * 3u + 2u];
    g.nbrs[cur[a]++] = b; g.nbrs[cur[a]++] = c;
    g.nbrs[cur[b]++] = a; g.nbrs[cur[b]++] = c;
    g.nbrs[cur[c]++] = a; g.nbrs[cur[c]++] = b;
  }
  return g;
}

/// Recomputes area-weighted smooth normals strictly across vertices with non-empty adjacency,
/// evaluating triangle cross products in parallel and accumulating in ascending triangle order
/// for bit-exact 1T == 8T parity.
inline void recompute_region_normals(
    ProceduralBoneMesh& mesh,
    size_t nv,
    const FlatAdjacency& adj) {
  const size_t n_tri = mesh.indices.size() / 3u;
  std::vector<uint8_t> tri_hit(n_tri, 0u);
  std::vector<V3> tri_fn(n_tri, {0.0f, 0.0f, 0.0f});
  bs::parallel_for_range(0u, n_tri, [&](size_t beg, size_t end) {
    for (size_t t = beg; t < end; ++t) {
      const uint32_t a = mesh.indices[t * 3u];
      const uint32_t b = mesh.indices[t * 3u + 1u];
      const uint32_t c = mesh.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      if (adj.empty_at(a) && adj.empty_at(b) && adj.empty_at(c)) continue;
      const V3 pa{mesh.positions[a * 3u], mesh.positions[a * 3u + 1u], mesh.positions[a * 3u + 2u]};
      const V3 pb{mesh.positions[b * 3u], mesh.positions[b * 3u + 1u], mesh.positions[b * 3u + 2u]};
      const V3 pc{mesh.positions[c * 3u], mesh.positions[c * 3u + 1u], mesh.positions[c * 3u + 2u]};
      tri_fn[t] = cross3(pb - pa, pc - pa);
      tri_hit[t] = 1u;
    }
  }, 65536u);

  std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < n_tri; ++t) {
    if (!tri_hit[t]) continue;
    const uint32_t a = mesh.indices[t * 3u];
    const uint32_t b = mesh.indices[t * 3u + 1u];
    const uint32_t c = mesh.indices[t * 3u + 2u];
    const V3& fn = tri_fn[t];
    acc[a] = acc[a] + fn;
    acc[b] = acc[b] + fn;
    acc[c] = acc[c] + fn;
  }

  bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
    for (size_t i = beg; i < end; ++i) {
      if (adj.empty_at(i) || len3(acc[i]) <= 1e-10f) continue;
      const V3 nn = norm3(acc[i]);
      mesh.normals[i * 3u] = nn.x;
      mesh.normals[i * 3u + 1u] = nn.y;
      mesh.normals[i * 3u + 2u] = nn.z;
    }
  }, 32768u);
}

}  // namespace

bool FaceHeadState::prepare() {
  const auto gp = evaluate_human_genotype(genotype);

  // Resolve curated facial identity + resting expression from genotype preset (or explicit override)
  id = opt.identity_override;
  facs = opt.facs;
  if (opt.use_preset_identity) {
    CharacterGenotypePreset cp{};
    if (parse_character_genotype_preset(genotype.preset_id, cp)) {
      FacialExpressionFacs rest_facs{};
      id = make_character_facial_identity(cp, &rest_facs);
      if (!opt.override_facs) facs = rest_facs;
    }
  }

  // Pack GPU iris & facial detail uniforms directly from HumanGenotype + FACS
  age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float age_wrinkle = clamp01((age_f - 24.0f) / 56.0f);
  const float smile_avg = 0.5f * (clamp01(facs.au12_smile_l) + clamp01(facs.au12_smile_r));
  res.shader.iris_color = {gp.iris_rgb_linear[0], gp.iris_rgb_linear[1], gp.iris_rgb_linear[2], gp.iris_melanin_01};
  const float pup_l = clampf(opt.pupil_dilation_01, 0.118f, 0.755f);
  const float pup_r = (opt.pupil_dilation_r_01 >= 0.0f) ? clampf(opt.pupil_dilation_r_01, 0.118f, 0.755f) : pup_l;
  res.shader.iris_params = {
      0.5f * (pup_l + pup_r),
      0.78f - 0.18f * age_wrinkle,
      clampf(0.18f + 0.55f * (1.0f - std::fabs(gp.iris_melanin_01 - 0.35f) * 2.0f), 0.10f, 0.78f),
      0.88f,
  };
  res.shader.pupil_state = {
      pup_l,
      pup_r,
      clamp01(opt.pupil_furrow_relief_01),
      clamp01(opt.pupil_fundus_reflex_01),
  };
  res.shader.face_marks = {
      clamp01(genotype.markings.eyebrow_scar_01),
      clamp01(genotype.markings.cheek_burn_scar_01),
      clamp01(age_wrinkle + 0.18f * clamp01(facs.au4_brow_lowerer) + 0.15f * clamp01(facs.au6_cheek_raiser)),
      smile_avg,
  };

  // Remove any existing Stage 2 Face/Eye meshes cleanly before rebuilding, AND suppress
  // facial fat pads + superficial head/neck muscles underneath `Skin_HeadFace` (zero red eye/nose/jaw poke-through!)
  std::erase_if(skel.parts, [&](const ProceduralBoneMesh& p) {
    if (p.name == "Skin_HeadFace" || p.name == "Eyes_GullstrandGlobes") return true;
    if (opt.suppress_legacy_face_pads_and_eyes && opt.include_head_skin &&
        (p.name == "Adipose_FacialPads" || p.name == "Muscles_HeadNeck")) {
      return true;
    }
    return false;
  });
  // Suppress legacy Stage 3.3 eyeballs inside `Muscles_HeadNeck` so they never z-fight with Gullstrand globes!
  if (opt.suppress_legacy_face_pads_and_eyes && opt.include_gullstrand_eyes) {
    for (auto& part : skel.parts) {
      if (part.name != "Muscles_HeadNeck" || part.vertex_material.empty()) continue;
      std::vector<uint32_t> keep;
      keep.reserve(part.indices.size());
      for (size_t t = 0; t + 2u < part.indices.size(); t += 3u) {
        const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
        const uint8_t ma = (a < part.vertex_material.size()) ? part.vertex_material[a] : 0u;
        if (ma == static_cast<uint8_t>(BoneMaterialKind::IrisBlue) ||
            ma == static_cast<uint8_t>(BoneMaterialKind::ScleraCornea)) {
          continue;
        }
        keep.push_back(a); keep.push_back(b); keep.push_back(c);
      }
      part.indices.swap(keep);
    }
  }

  atlas = FaceAtlas::global();
  if (atlas == nullptr || !atlas->is_loaded()) {
    return false;
  }
  res.used_face_atlas = true;

  is_male = (genome.sex == BiologicalSex::Male);
  const float sex_t = is_male ? 1.0f : 0.0f;
  const float age_t = clamp01((age_f - atlas->ref_age_young) / std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young));
  const float ref_h = is_male ? atlas->ref_male_height_m : atlas->ref_female_height_m;
  h_scale = clampf(static_cast<float>(genome.height_m) / std::max(0.5f, ref_h), 0.78f, 1.30f);

  // Interpolate anatomical landmarks cleanly across F23 / M25 / F85 and height_m
  auto interp_lm = [&](const std::array<float, 3>& lf, const std::array<float, 3>& lm_m,
                       const std::array<float, 3>& la) -> V3 {
    const V3 pf = to_v3(lf);
    const V3 pm = to_v3(lm_m);
    const V3 pa = to_v3(la);
    return (lerp3(pf, pm, sex_t) + (pa - pf) * age_t) * h_scale;
  };
  eye_l = interp_lm(atlas->lm_female.eye_l, atlas->lm_male.eye_l, atlas->lm_aged.eye_l);
  eye_r = interp_lm(atlas->lm_female.eye_r, atlas->lm_male.eye_r, atlas->lm_aged.eye_r);
  nose_tip = interp_lm(atlas->lm_female.nose_tip, atlas->lm_male.nose_tip, atlas->lm_aged.nose_tip);
  mouth_ctr = interp_lm(atlas->lm_female.mouth_ctr, atlas->lm_male.mouth_ctr, atlas->lm_aged.mouth_ctr);
  chin_pt = interp_lm(atlas->lm_female.chin_pt, atlas->lm_male.chin_pt, atlas->lm_aged.chin_pt);

  // Apply subtle orbital eye-depth & facial-width shifts directly to live landmarks so eyeballs stay locked in sockets!
  // Stage 4.31 Graves' ophthalmopathy shifts bilateral eyeballs anteriorly (+3.8 mm exophthalmos proptosis)!
  graves_s = clamp01(opt.graves_exophthalmos_01);
  cush_m_s = clamp01(opt.cushing_moon_face_01);
  const float park_h_s = clamp01(opt.parkinson_hypomimia_01);
  if (park_h_s > 0.02f) {
    const float damp = 1.0f - 0.85f * park_h_s;
    facs.au1_inner_brow_raise *= damp;
    facs.au2_outer_brow_raise *= damp;
    facs.au4_brow_lowerer *= damp;
    facs.au6_cheek_raiser *= damp;
    facs.au12_smile_l *= damp;
    facs.au12_smile_r *= damp;
    facs.au14_dimpler *= damp;
    facs.au15_frown *= damp;
    facs.blink_l *= (1.0f - 0.70f * park_h_s);
    facs.blink_r *= (1.0f - 0.70f * park_h_s);
  }
  eye_dz = (-0.0032f * clampf(id.eye_depth, -1.0f, 1.0f) + 0.0038f * graves_s) * h_scale;
  const float eye_dx = 0.0020f * clampf(id.face_width, -1.0f, 1.0f) * h_scale;
  eye_l.x += eye_dx;
  eye_r.x -= eye_dx;
  eye_l.z += eye_dz;
  eye_r.z += eye_dz;

  // If operating on an isolated origin-centered `CraniumMandible` (where live `Head` sits near y=0 instead of ~1.62 m),
  // translate BFAC0001 eye/nose/mouth landmarks directly into the live bony cranial orbital sockets!
  {
    const ProceduralBoneMesh* live_head = nullptr;
    for (const auto& part : skel.parts) {
      if (part.name == "Head" && !part.positions.empty()) {
        live_head = &part;
        break;
      }
    }
    if (live_head != nullptr) {
      V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
      const size_t lnv = live_head->positions.size() / 3u;
      std::mutex bb_mtx;
      bs::parallel_for_range(0u, lnv, [&](size_t beg, size_t end) {
        V3 lmn{1e9f, 1e9f, 1e9f}, lmx{-1e9f, -1e9f, -1e9f};
        for (size_t vi = beg; vi < end; ++vi) {
          const float px = live_head->positions[vi * 3u];
          const float py = live_head->positions[vi * 3u + 1u];
          const float pz = live_head->positions[vi * 3u + 2u];
          lmn.x = std::min(lmn.x, px); lmx.x = std::max(lmx.x, px);
          lmn.y = std::min(lmn.y, py); lmx.y = std::max(lmx.y, py);
          lmn.z = std::min(lmn.z, pz); lmx.z = std::max(lmx.z, pz);
        }
        std::lock_guard<std::mutex> lk(bb_mtx);
        hmn.x = std::min(hmn.x, lmn.x); hmx.x = std::max(hmx.x, lmx.x);
        hmn.y = std::min(hmn.y, lmn.y); hmx.y = std::max(hmx.y, lmx.y);
        hmn.z = std::min(hmn.z, lmn.z); hmx.z = std::max(hmx.z, lmx.z);
      }, 32768u);
      const V3 hc = (hmn + hmx) * 0.5f;
      const float eye_mid_y = 0.5f * (eye_l.y + eye_r.y);
      if (!opt.include_head_skin || std::fabs(hc.y - eye_mid_y) > 0.35f) {
        const float sk_eye_y = hmn.y + 0.44f * (hmx.y - hmn.y);
        const float sk_eye_z = hmx.z - 0.032f * h_scale;
        const V3 sh{hc.x - 0.5f * (eye_l.x + eye_r.x),
                    sk_eye_y - eye_mid_y,
                    sk_eye_z - 0.5f * (eye_l.z + eye_r.z)};
        eye_l = eye_l + sh;
        eye_r = eye_r + sh;
        nose_tip = nose_tip + sh;
        mouth_ctr = mouth_ctr + sh;
        chin_pt = chin_pt + sh;
      }
    }
  }

  res.live_landmarks.eye_l = to_arr(eye_l);
  res.live_landmarks.eye_r = to_arr(eye_r);
  res.live_landmarks.nose_tip = to_arr(nose_tip);
  res.live_landmarks.mouth_ctr = to_arr(mouth_ctr);
  res.live_landmarks.chin_pt = to_arr(chin_pt);

  head_c = V3{0.0f, 0.5f * (eye_l.y + eye_r.y) - 0.012f * h_scale, 0.5f * (eye_l.z + eye_r.z) - 0.068f * h_scale};
  tmj_pivot = V3{0.0f, 0.5f * (eye_l.y + eye_r.y) - 0.026f * h_scale, 0.5f * (eye_l.z + eye_r.z) - 0.056f * h_scale};

  // Detect live neck-collar radial alignment offset against existing `Skin_IntegumentTorso` if present!
  nv = static_cast<size_t>(atlas->num_verts_);
  pts.assign(nv, V3{});
  const V3 da_eye_shift{
      atlas->lm_aged.eye_l[0] - atlas->lm_female.eye_l[0],
      atlas->lm_aged.eye_l[1] - atlas->lm_female.eye_l[1],
      atlas->lm_aged.eye_l[2] - atlas->lm_female.eye_l[2],
  };
  {
    std::atomic<float> min_y_a{1e9f};
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      float loc_min = 1e9f;
      for (size_t i = beg; i < end; ++i) {
        const V3 pf{atlas->pos_female[i * 3u], atlas->pos_female[i * 3u + 1u], atlas->pos_female[i * 3u + 2u]};
        const V3 dm{static_cast<float>(atlas->d_male[i * 3u]) * atlas->scale_male,
                    static_cast<float>(atlas->d_male[i * 3u + 1u]) * atlas->scale_male,
                    static_cast<float>(atlas->d_male[i * 3u + 2u]) * atlas->scale_male};
        V3 da{static_cast<float>(atlas->d_age[i * 3u]) * atlas->scale_age,
              static_cast<float>(atlas->d_age[i * 3u + 1u]) * atlas->scale_age,
              static_cast<float>(atlas->d_age[i * 3u + 2u]) * atlas->scale_age};
        // Damp BFAC0001 MakeHuman caricature excess strictly when `age_t > 0` (0.0000 mm change for 22y heroes!):
        // prevents -21 mm submental V-goatee beak and -13 mm triangular elf earlobe elongation at 85-95y!
        if (age_t > 1e-4f) {
          const float da_rel_y = da.y - da_eye_shift.y;
          if (da_rel_y < -0.002f) {
            const float ax_f = std::fabs(pf.x);
            const float w_chin_beak = (1.0f - smoothstep01(0.022f, 0.056f, ax_f)) *
                                      (1.0f - smoothstep01(atlas->lm_female.chin_pt[1] - 0.014f,
                                                           atlas->lm_female.chin_pt[1] + 0.018f, pf.y)) *
                                      smoothstep01(atlas->lm_female.chin_pt[2] - 0.080f,
                                                   atlas->lm_female.chin_pt[2] - 0.020f, pf.z);
            const float w_ear_f = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
            const float w_lobe = smoothstep01(0.20f, 0.65f, w_ear_f) *
                                 (1.0f - smoothstep01(atlas->lm_female.eye_l[1] - 0.052f,
                                                      atlas->lm_female.eye_l[1] - 0.022f, pf.y));
            const float damp_y = clamp01(std::max(w_chin_beak * 0.66f, w_lobe * 0.64f));
            if (damp_y > 1e-4f) {
              da.y = da_eye_shift.y + da_rel_y * (1.0f - damp_y);
            }
          }
        }
        V3 p = (pf + dm * sex_t + da * age_t) * h_scale;
        loc_min = std::min(loc_min, p.y);
        pts[i] = p;
      }
      float cur = min_y_a.load(std::memory_order_relaxed);
      while (loc_min < cur && !min_y_a.compare_exchange_weak(cur, loc_min, std::memory_order_relaxed)) {}
    }, 256u);
    neck_y_min = min_y_a.load(std::memory_order_relaxed);
  }

  // Phase L&H-8 Anatomical Head-to-Shoulder Craniofacial Proportion Alignment (1.095x above neck collar!):
  // BFAC0001 cranium sits ~10% compact relative to BodyParts3D torso shoulders; scaling smoothly above the open
  // neck collar keeps the neck weld 100% locked AND keeps IPD well inside normative adult bounds (56..68 mm)!
  {
    constexpr float kHeadPropScale = 1.095f;
    const V3 head_anchor{0.0f, neck_y_min, head_c.z};
    auto scale_head_pt = [&](V3 p) -> V3 {
      const float w_sc = smoothstep01(0.014f * h_scale, 0.068f * h_scale, p.y - neck_y_min);
      const float s = 1.0f + (kHeadPropScale - 1.0f) * w_sc;
      return head_anchor + (p - head_anchor) * s;
    };
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      for (size_t i = beg; i < end; ++i) pts[i] = scale_head_pt(pts[i]);
    }, 512u);
    eye_l = scale_head_pt(eye_l);
    eye_r = scale_head_pt(eye_r);
    nose_tip = scale_head_pt(nose_tip);
    mouth_ctr = scale_head_pt(mouth_ctr);
    chin_pt = scale_head_pt(chin_pt);
    head_c = V3{0.0f, 0.5f * (eye_l.y + eye_r.y) - 0.012f * h_scale, 0.5f * (eye_l.z + eye_r.z) - 0.068f * h_scale};
    tmj_pivot = V3{0.0f, 0.5f * (eye_l.y + eye_r.y) - 0.026f * h_scale, 0.5f * (eye_l.z + eye_r.z) - 0.056f * h_scale};
    res.live_landmarks.eye_l = to_arr(eye_l);
    res.live_landmarks.eye_r = to_arr(eye_r);
    res.live_landmarks.nose_tip = to_arr(nose_tip);
    res.live_landmarks.mouth_ctr = to_arr(mouth_ctr);
    res.live_landmarks.chin_pt = to_arr(chin_pt);

    // Phase H27+H28+K14+K15 Exact 1:1 Anatomical Female IPD Convergence (`67.9 -> 63.5 mm`, -2.2 mm/side)
    // + Paired Vertical Craniofacial Proportion Lock (`0.945x` around `eye_y` above neck collar fade -> brings
    // Hannah `eye->stom 70.5->64.8 mm` & Kira `nose/mouth/chin` to <1 mm RED-REF lock AND seats `UpperDentition16`!)
    {
      CharacterGenotypePreset ipd_cp{};
      if (opt.use_preset_identity && parse_character_genotype_preset(genotype.preset_id, ipd_cp) &&
          (ipd_cp == CharacterGenotypePreset::HannahMoeller || ipd_cp == CharacterGenotypePreset::KiraNeumann ||
           ipd_cp == CharacterGenotypePreset::SabineSova2)) {
        const float eye_x0 = 0.5f * (std::fabs(eye_l.x) + std::fabs(eye_r.x));
        const float eye_y0 = 0.5f * (eye_l.y + eye_r.y);
        const float ipd_shift = 0.0022f * h_scale;
        constexpr float kVertScale = 0.946f;
        bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
          for (size_t i = beg; i < end; ++i) {
            // Exact v203 vertical proportion lock (`0.018..0.068` above `neck_y_min`) keeps `mouth_ctr`, `is_upper_lip`
            // stomion split & `UpperDentition16` dental alignment 100% locked on both Hannah & Kira!
            const float w_vy = smoothstep01(0.018f * h_scale, 0.068f * h_scale, pts[i].y - neck_y_min);
            pts[i].y = eye_y0 + (pts[i].y - eye_y0) * (1.0f + (kVertScale - 1.0f) * w_vy);
            const float ax = std::fabs(pts[i].x);
            const float sx = (pts[i].x >= 0.0f) ? 1.0f : -1.0f;
            const float ant = smoothstep01(head_c.z - 0.008f * h_scale, head_c.z + 0.042f * h_scale, pts[i].z);
            const float mid_safe = smoothstep01(0.0085f * h_scale, 0.0175f * h_scale, ax);
            const float wx = std::exp(-std::pow((ax - eye_x0) / (0.0235f * h_scale), 2.0f));
            const float wy = std::exp(-std::pow((pts[i].y - eye_y0) / (0.0265f * h_scale), 2.0f));
            const float w_lid = clamp01((static_cast<float>(atlas->facs_weights[i * 8u + 1u]) +
                                         static_cast<float>(atlas->facs_weights[i * 8u + 2u])) / 180.0f);
            const float w_ipd = std::max(w_lid * ant * mid_safe, wx * wy * ant * mid_safe);
            pts[i].x -= sx * ipd_shift * w_ipd;
          }
        }, 256u);
        auto comp_y = [&](V3& lm) {
          const float w_vy = smoothstep01(0.018f * h_scale, 0.068f * h_scale, lm.y - neck_y_min);
          lm.y = eye_y0 + (lm.y - eye_y0) * (1.0f + (kVertScale - 1.0f) * w_vy);
        };
        comp_y(nose_tip);
        comp_y(mouth_ctr);
        comp_y(chin_pt);
        eye_l.x -= (eye_l.x >= 0.0f ? 1.0f : -1.0f) * ipd_shift;
        eye_r.x -= (eye_r.x >= 0.0f ? 1.0f : -1.0f) * ipd_shift;
        res.live_landmarks.eye_l = to_arr(eye_l);
        res.live_landmarks.eye_r = to_arr(eye_r);
        res.live_landmarks.nose_tip = to_arr(nose_tip);
        res.live_landmarks.mouth_ctr = to_arr(mouth_ctr);
        res.live_landmarks.chin_pt = to_arr(chin_pt);
      }
    }
  }

  // Clean-Slate 3D-Scan-First Rigid Head-Frame Registration (`T_frame`, 100% pure translation above neck):
  // Places the entire cranium, face, eyeballs, hair roots & teeth directly on the target 3D scan's upright
  // cervical plumb line & crown height (`0.0000 mm` facial distortion, `2.4 mm -> 0.0 mm` neck collar alignment!).
  if (has_clean_3d_body_frame(genotype.preset_id)) {
    auto warp_head_pt = [&](V3& v) {
      const auto q = eval_clean_slate_body_frame(v.x, v.y, v.z, h_scale, 0);
      v = {q[0], q[1], q[2]};
    };
    std::atomic<float> min_y_a{1e9f};
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      float loc_min = 1e9f;
      for (size_t i = beg; i < end; ++i) {
        warp_head_pt(pts[i]);
        loc_min = std::min(loc_min, pts[i].y);
      }
      float cur = min_y_a.load(std::memory_order_relaxed);
      while (loc_min < cur && !min_y_a.compare_exchange_weak(cur, loc_min, std::memory_order_relaxed)) {}
    }, 512u);
    neck_y_min = min_y_a.load(std::memory_order_relaxed);
    warp_head_pt(eye_l);
    warp_head_pt(eye_r);
    warp_head_pt(nose_tip);
    warp_head_pt(mouth_ctr);
    warp_head_pt(chin_pt);
    warp_head_pt(head_c);
    warp_head_pt(tmj_pivot);
    res.live_landmarks.eye_l = to_arr(eye_l);
    res.live_landmarks.eye_r = to_arr(eye_r);
    res.live_landmarks.nose_tip = to_arr(nose_tip);
    res.live_landmarks.mouth_ctr = to_arr(mouth_ctr);
    res.live_landmarks.chin_pt = to_arr(chin_pt);
  }

  // Identify exact 96-vertex open neck collar boundary loop BEFORE identity/FACS so the slanted collar stays
  // locked 100% flush to Skin_IntegumentTorso while the anterior chin (only ~14 mm above neck_y_min!) gets 100% AU26!
  is_collar_v.assign(nv, 0u);
  collar_rest_pts.clear();
  collar_rest_pts.reserve(128u);
  {
    const size_t n_tri = atlas->indices.size() / 3u;
    std::vector<uint64_t> edges(n_tri * 3u);
    auto pack_e = [](uint32_t u, uint32_t v) noexcept -> uint64_t {
      const uint32_t a = std::min(u, v), b = std::max(u, v);
      return (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
    };
    bs::parallel_for_range(0u, n_tri, [&](size_t beg, size_t end) {
      for (size_t ti = beg; ti < end; ++ti) {
        const uint32_t i0 = atlas->indices[ti * 3u];
        const uint32_t i1 = atlas->indices[ti * 3u + 1u];
        const uint32_t i2 = atlas->indices[ti * 3u + 2u];
        edges[ti * 3u] = pack_e(i0, i1);
        edges[ti * 3u + 1u] = pack_e(i1, i2);
        edges[ti * 3u + 2u] = pack_e(i2, i0);
      }
    }, 512u);
    std::sort(edges.begin(), edges.end());
    for (size_t e = 0; e < edges.size();) {
      size_t e2 = e + 1u;
      while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
      if (e2 - e == 1u) {
        const uint32_t a = static_cast<uint32_t>(edges[e] >> 32u);
        const uint32_t b = static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu);
        if (a < nv && !is_collar_v[a]) { is_collar_v[a] = 1u; collar_rest_pts.push_back(pts[a]); }
        if (b < nv && !is_collar_v[b]) { is_collar_v[b] = 1u; collar_rest_pts.push_back(pts[b]); }
      }
      e = e2;
    }
  }

  // Deterministic subtle organic craniofacial micro-asymmetry (+/- 0.6-1.1 mm) per character preset
  // so faces look genuinely alive rather than mirror-symmetric CGI dolls (preserves exact morph=1 topology!).
  uint32_t asym_h = 2166136261u;
  for (char c : genotype.preset_id) {
    asym_h ^= static_cast<uint8_t>(c);
    asym_h *= 16777619u;
  }
  auto asym_s = [&](uint32_t shift) -> float {
    const uint32_t v = ((asym_h ^ (shift * 2654435761u)) >> 8u) & 0xFFu;
    return (static_cast<float>(v) / 127.5f) - 1.0f;
  };
  asym_brow_y  = asym_s(1u) * 0.00085f * h_scale;
  asym_mouth_y = asym_s(2u) * 0.00075f * h_scale;
  asym_nose_x  = asym_s(3u) * 0.00065f * h_scale;
  asym_jaw_x   = asym_s(4u) * 0.00080f * h_scale;

  // Apply 20 orthogonal FacialIdentityParams + 14 FACS Action Units smoothly above the slanted neck collar!
  eye_y = 0.5f * (eye_l.y + eye_r.y);
  eye_x = 0.5f * (std::fabs(eye_l.x) + std::fabs(eye_r.x));
  jaw_rot_rad = clamp01(facs.au26_jaw_drop) * (15.5f * kDeg2Rad);
  collar_fade_max = 0.036f * h_scale;
  collar_fade_max2 = collar_fade_max * collar_fade_max;
  return true;
}

void FaceHeadState::build_head_skin_layer() {
  // Build `Skin_HeadFace` mesh with recomputed smooth normals & subtle cavity AO
  if (opt.include_head_skin) {
    ProceduralBoneMesh head_mesh{};
    head_mesh.fma_id = "FMA7163";
    head_mesh.name = "Skin_HeadFace";
    head_mesh.material = BoneMaterialKind::HumanSkin;
    head_mesh.hounsfield_units = 42.0f;

    head_mesh.positions.resize(nv * 3u);
    // Preserve 100% continuous smooth lip topology (ZERO sawtooth triangle deletion & strict morph=1!)
    head_mesh.indices = atlas->indices;
    // Keep pure continuous `HumanSkin` (41u) across exterior face so vermilion Cupid's bow lips render via
    // smooth 1536px procedural UV chromophore/micro-relief maps (ZERO blocky discrete triangle staircase!)
    head_mesh.vertex_material.assign(nv, static_cast<uint8_t>(BoneMaterialKind::HumanSkin));
    head_mesh.vertex_uv = atlas->uv;
    head_mesh.vertex_joint_id = atlas->joint_id_a;
    head_mesh.vertex_joint_id_b = atlas->joint_id_b;
    head_mesh.vertex_joint_w_a.resize(nv);
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      for (size_t i = beg; i < end; ++i) {
        head_mesh.positions[i * 3u] = pts[i].x;
        head_mesh.positions[i * 3u + 1u] = pts[i].y;
        head_mesh.positions[i * 3u + 2u] = pts[i].z;
        head_mesh.vertex_joint_w_a[i] = static_cast<float>(atlas->joint_w_a[i]) / 255.0f;
      }
    }, 32768u);

    // Compute smooth outward normals (parallel face cross products + deterministic
    // ascending-triangle accumulation for bit-exact 1T == 8T parity).
    const size_t n_tri = head_mesh.indices.size() / 3u;
    std::vector<V3> tri_fn(n_tri, {0.0f, 0.0f, 0.0f});
    bs::parallel_for_range(0u, n_tri, [&](size_t beg, size_t end) {
      for (size_t t = beg; t < end; ++t) {
        const uint32_t a = head_mesh.indices[t * 3u];
        const uint32_t b = head_mesh.indices[t * 3u + 1u];
        const uint32_t c = head_mesh.indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        tri_fn[t] = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      }
    }, 65536u);
    std::vector<V3> n_acc(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t < n_tri; ++t) {
      const uint32_t a = head_mesh.indices[t * 3u];
      const uint32_t b = head_mesh.indices[t * 3u + 1u];
      const uint32_t c = head_mesh.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      const V3& fn = tri_fn[t];
      n_acc[a] = n_acc[a] + fn;
      n_acc[b] = n_acc[b] + fn;
      n_acc[c] = n_acc[c] + fn;
    }
    head_mesh.normals.resize(nv * 3u);
    head_mesh.vertex_ao.resize(nv);
    const float nrm_weld_r = 0.048f * h_scale;
    const float nrm_weld_r2 = nrm_weld_r * nrm_weld_r;
    V3 cm_min{1e9f, 1e9f, 1e9f}, cm_max{-1e9f, -1e9f, -1e9f};
    for (const auto& cm : collar_nrm_matches) {
      cm_min.x = std::min(cm_min.x, cm.pos.x); cm_max.x = std::max(cm_max.x, cm.pos.x);
      cm_min.y = std::min(cm_min.y, cm.pos.y); cm_max.y = std::max(cm_max.y, cm.pos.y);
      cm_min.z = std::min(cm_min.z, cm.pos.z); cm_max.z = std::max(cm_max.z, cm.pos.z);
    }
    const float cm_pad = nrm_weld_r + 1e-4f;
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      for (size_t i = beg; i < end; ++i) {
        V3 nn = norm3(n_acc[i]);
        if (!collar_nrm_matches.empty() && pts[i].y < eye_y - 0.045f * h_scale &&
            pts[i].x >= cm_min.x - cm_pad && pts[i].x <= cm_max.x + cm_pad &&
            pts[i].y >= cm_min.y - cm_pad && pts[i].y <= cm_max.y + cm_pad &&
            pts[i].z >= cm_min.z - cm_pad && pts[i].z <= cm_max.z + cm_pad) {
          float best_d2 = nrm_weld_r2;
          const CollarNormalMatch* best_cm = nullptr;
          for (const auto& cm : collar_nrm_matches) {
            const V3 diff = pts[i] - cm.pos;
            const float d2 = dot3(diff, diff);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_cm = &cm;
            }
          }
          if (best_cm != nullptr) {
            const float d_cm = std::sqrt(best_d2);
            const float nw = 1.0f - smoothstep01(0.0f, nrm_weld_r, d_cm);
            nn = norm3(nn * (1.0f - nw) + best_cm->nrm * nw);
            // Phase K9/K19 Synchronized Lower-Neck Rig Skinning: match `Skin_IntegumentTorso` joint weights across the
            // lower neck (`d < 26 mm`) and smoothly feather BOTH direct and swapped `(jid_a, jid_b)` pairs up to `48 mm`
            // so head roll/yaw (`Kira -2.6 deg`) NEVER creates a skinning shear crease across the anterior neck!
            if (d_cm < 0.026f * h_scale) {
              head_mesh.vertex_joint_id[i] = best_cm->jid_a;
              head_mesh.vertex_joint_id_b[i] = best_cm->jid_b;
              head_mesh.vertex_joint_w_a[i] = best_cm->w_a;
            } else if (d_cm < nrm_weld_r) {
              const float jw = 1.0f - smoothstep01(0.026f * h_scale, nrm_weld_r, d_cm);
              if (head_mesh.vertex_joint_id[i] == best_cm->jid_a && head_mesh.vertex_joint_id_b[i] == best_cm->jid_b) {
                head_mesh.vertex_joint_w_a[i] = head_mesh.vertex_joint_w_a[i] * (1.0f - jw) + best_cm->w_a * jw;
              } else if (head_mesh.vertex_joint_id[i] == best_cm->jid_b && head_mesh.vertex_joint_id_b[i] == best_cm->jid_a) {
                head_mesh.vertex_joint_w_a[i] = head_mesh.vertex_joint_w_a[i] * (1.0f - jw) + (1.0f - best_cm->w_a) * jw;
              }
            }
          }
        }
        head_mesh.normals[i * 3u] = nn.x;
        head_mesh.normals[i * 3u + 1u] = nn.y;
        head_mesh.normals[i * 3u + 2u] = nn.z;
        // Anatomical contact-cavity shading inside nostrils, orbital sulcus, ear concha, stomion & labiomental crease
        const float w_lid = (static_cast<float>(atlas->facs_weights[i * 8u + 1u]) +
                             static_cast<float>(atlas->facs_weights[i * 8u + 2u])) / 510.0f;
        const float w_ear = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
        const float under_nose = std::exp(-std::pow(pts[i].x / (0.020f * h_scale), 2.0f)) *
                                 std::exp(-std::pow((pts[i].y - (nose_tip.y - 0.006f * h_scale)) / (0.0105f * h_scale), 2.0f)) *
                                 clamp01(-nn.y);
        const float stomion_c = std::exp(-std::pow(pts[i].x / (0.028f * h_scale), 2.0f)) *
                                std::exp(-std::pow((pts[i].y - mouth_ctr.y) / (0.0038f * h_scale), 2.0f)) *
                                smoothstep01(mouth_ctr.z - 0.012f * h_scale, mouth_ctr.z + 0.010f * h_scale, pts[i].z);
        const float under_lip = std::exp(-std::pow(pts[i].x / (0.022f * h_scale), 2.0f)) *
                                std::exp(-std::pow((pts[i].y - (mouth_ctr.y - 0.014f * h_scale)) / (0.0065f * h_scale), 2.0f)) *
                                clamp01(-nn.y);
        const float ao = clampf(0.96f - 0.20f * w_lid - 0.16f * w_ear * clamp01(-nn.z) -
                                0.36f * under_nose - 0.09f * stomion_c - 0.05f * under_lip, 0.46f, 0.98f);
        head_mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao * 255.0f), 105L, 252L));
      }
    }, 2048u);

    // Stage 4.13 SOTA External Ear (Auricle / Pinna) 16-Axis Genetic & Clinical Biodiversity Sculpt (morph=1, rig=1!)
    CharacterGenotypePreset skin_cp{};
    const bool is_hannah_skin = (opt.use_preset_identity &&
                                 parse_character_genotype_preset(genotype.preset_id, skin_cp) &&
                                 skin_cp == CharacterGenotypePreset::HannahMoeller);
    res.resolved_auricle = opt.auricle.override_params
                               ? opt.auricle.params_override
                               : evaluate_auricle_biodiversity(genome, genotype, opt.auricle.preset, opt.auricle.disease_stack);
    if (is_hannah_skin && !opt.auricle.override_params &&
        opt.auricle.preset == AuricleBiodiversityPreset::AutoFromCharacter) {
      // Lock Hannah's pinna relief directly to left_ear_less_hair_2k.png + HEAD_3D (ignoring BODY_3D melted ear):
      // compact 56 mm oval height, crisp smooth rolled helix, clear bifurcated antihelix, deep concha & soft lobule.
      res.resolved_auricle.ear_length_scale = 0.00f;
      res.resolved_auricle.ear_width_scale = 0.14f;
      res.resolved_auricle.protrusion_angle_deg = 13.6f;
      res.resolved_auricle.helix_roll_01 = 0.90f;
      res.resolved_auricle.antihelix_prominence = 0.82f;
      res.resolved_auricle.concha_depth = 0.84f;
      res.resolved_auricle.earlobe_attachment_01 = 0.30f;
      res.resolved_auricle.earlobe_size = 0.08f;
    }
    res.auricle_report = sculpt_auricle_biodiversity_on_face(head_mesh, *atlas, genome, res.resolved_auricle);

    // Strictly HannahMoeller rim-preserving C2 helix-edge fairing (dissolves any residual jagged outer helix
    // vertices while keeping antihelix, scapha, concha, tragus and lobule curvature crisp and smooth).
    if (is_hannah_skin && head_mesh.positions.size() == nv * 3u && head_mesh.normals.size() == nv * 3u) {
      const size_t n_head_tri = head_mesh.indices.size() / 3u;
      std::vector<uint8_t> ear_tri_active(n_head_tri, 0u);
      bs::parallel_for_range(0u, n_head_tri, [&](size_t beg, size_t end) {
        for (size_t t = beg; t < end; ++t) {
          const uint32_t a = head_mesh.indices[t * 3u];
          const uint32_t b = head_mesh.indices[t * 3u + 1u];
          const uint32_t c = head_mesh.indices[t * 3u + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          const float wa = static_cast<float>(atlas->facs_weights[a * 8u + 7u]) / 255.0f;
          const float wb = static_cast<float>(atlas->facs_weights[b * 8u + 7u]) / 255.0f;
          const float wc = static_cast<float>(atlas->facs_weights[c * 8u + 7u]) / 255.0f;
          if (wa >= 0.05f || wb >= 0.05f || wc >= 0.05f) ear_tri_active[t] = 1u;
        }
      }, 65536u);
      const FlatAdjacency ear_adj = build_masked_flat_adjacency(nv, head_mesh.indices, ear_tri_active);

      std::vector<uint32_t> ear_active;
      ear_active.reserve(2048u);
      for (size_t i = 0u; i < nv; ++i) {
        if (is_collar_v[i] || ear_adj.empty_at(i)) continue;
        const float we = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
        if (we >= 0.22f) ear_active.push_back(static_cast<uint32_t>(i));
      }

      std::vector<float> tmp_p = head_mesh.positions;
      constexpr float kRimTaubin[2] = {0.22f, -0.18f};
      for (int cyc = 0; cyc < 2; ++cyc) {
        for (float lam : kRimTaubin) {
          bs::parallel_for_range(0u, ear_active.size(), [&](size_t beg, size_t end) {
            for (size_t k_idx = beg; k_idx < end; ++k_idx) {
              const size_t i = ear_active[k_idx];
              const float we = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
              const float fw_rim = smoothstep01(0.22f, 0.72f, we);
              float sx_a = 0.0f, sy_a = 0.0f, sz_a = 0.0f;
              const uint32_t nb0 = ear_adj.off[i];
              const uint32_t nb1 = ear_adj.off[i + 1u];
              for (uint32_t e = nb0; e < nb1; ++e) {
                const uint32_t nb = ear_adj.nbrs[e];
                sx_a += head_mesh.positions[nb * 3u];
                sy_a += head_mesh.positions[nb * 3u + 1u];
                sz_a += head_mesh.positions[nb * 3u + 2u];
              }
              const float inv_n = 1.0f / static_cast<float>(nb1 - nb0);
              const float k = lam * fw_rim;
              tmp_p[i * 3u]      = head_mesh.positions[i * 3u]      + (sx_a * inv_n - head_mesh.positions[i * 3u])      * k;
              tmp_p[i * 3u + 1u] = head_mesh.positions[i * 3u + 1u] + (sy_a * inv_n - head_mesh.positions[i * 3u + 1u]) * k;
              tmp_p[i * 3u + 2u] = head_mesh.positions[i * 3u + 2u] + (sz_a * inv_n - head_mesh.positions[i * 3u + 2u]) * k;
            }
          }, 4096u);
          head_mesh.positions.swap(tmp_p);
        }
      }
      // Recompute smooth area-weighted normals strictly across faired ear vertices
      recompute_region_normals(head_mesh, nv, ear_adj);

      // Strictly HannahMoeller C2 sub-lateral-canthal malar transition fairing (dissolves any residual
      // vertical normal step directly below the outer canthus while keeping eyelid rim & globe clearance locked).
      const float st_sc = h_scale * 1.095f;
      const float r_globe_min = (0.01245f + 0.00148f) * st_sc;
      std::vector<float> canth_w(nv, 0.0f);
      std::vector<uint8_t> canth_hit(nv, 0u);
      bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
        for (size_t i = beg; i < end; ++i) {
          if (is_collar_v[i]) continue;
          const V3 p{head_mesh.positions[i * 3u], head_mesh.positions[i * 3u + 1u], head_mesh.positions[i * 3u + 2u]};
          const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
          const V3 eye_lm = (sx >= 0.0f) ? eye_l : eye_r;
          const V3 ec = eye_lm + V3{sx * 0.00035f * st_sc, 0.00035f * st_sc, 0.00385f * st_sc};
          const float dx_e = (p.x - ec.x) * sx;
          const float dy_e = p.y - ec.y;
          const float dz_e = p.z - ec.z;
          if (dx_e < 0.0085f * st_sc || dx_e > 0.0255f * st_sc ||
              dy_e < -0.0175f * st_sc || dy_e > 0.0025f * st_sc || dz_e < 0.0005f * st_sc) continue;
          const float w_lid = std::max(atlas->facs_weights[i * 8u + 1u], atlas->facs_weights[i * 8u + 2u]) / 255.0f;
          const float rim_safe = 1.0f - smoothstep01(0.66f, 0.84f, w_lid);
          const float wx = smoothstep01(0.0085f * st_sc, 0.0130f * st_sc, dx_e) *
                           (1.0f - smoothstep01(0.0185f * st_sc, 0.0255f * st_sc, dx_e));
          const float wy = smoothstep01(-0.0175f * st_sc, -0.0115f * st_sc, dy_e) *
                           (1.0f - smoothstep01(-0.0020f * st_sc, 0.0025f * st_sc, dy_e));
          const float wz = smoothstep01(0.0005f * st_sc, 0.0030f * st_sc, dz_e);
          const float fw = wx * wy * wz * rim_safe;
          if (fw > 1e-3f) {
            canth_w[i] = fw;
            canth_hit[i] = 1u;
          }
        }
      }, 32768u);
      std::vector<uint8_t> canth_tri_active(n_head_tri, 0u);
      bs::parallel_for_range(0u, n_head_tri, [&](size_t beg, size_t end) {
        for (size_t t = beg; t < end; ++t) {
          const uint32_t a = head_mesh.indices[t * 3u];
          const uint32_t b = head_mesh.indices[t * 3u + 1u];
          const uint32_t c = head_mesh.indices[t * 3u + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          if (canth_hit[a] || canth_hit[b] || canth_hit[c]) canth_tri_active[t] = 1u;
        }
      }, 65536u);
      const FlatAdjacency canth_adj = build_masked_flat_adjacency(nv, head_mesh.indices, canth_tri_active);

      std::vector<uint32_t> canth_active;
      canth_active.reserve(512u);
      for (size_t i = 0u; i < nv; ++i) {
        if (canth_w[i] > 1e-3f && !canth_adj.empty_at(i)) canth_active.push_back(static_cast<uint32_t>(i));
      }

      tmp_p = head_mesh.positions;
      constexpr float kCanthTaubin[2] = {0.34f, -0.28f};
      for (int cyc = 0; cyc < 3; ++cyc) {
        for (float lam : kCanthTaubin) {
          bs::parallel_for_range(0u, canth_active.size(), [&](size_t beg, size_t end) {
            for (size_t k_idx = beg; k_idx < end; ++k_idx) {
              const size_t i = canth_active[k_idx];
              float sx_a = 0.0f, sy_a = 0.0f, sz_a = 0.0f;
              const uint32_t nb0 = canth_adj.off[i];
              const uint32_t nb1 = canth_adj.off[i + 1u];
              for (uint32_t e = nb0; e < nb1; ++e) {
                const uint32_t nb = canth_adj.nbrs[e];
                sx_a += head_mesh.positions[nb * 3u];
                sy_a += head_mesh.positions[nb * 3u + 1u];
                sz_a += head_mesh.positions[nb * 3u + 2u];
              }
              const float inv_n = 1.0f / static_cast<float>(nb1 - nb0);
              const float k = lam * canth_w[i];
              V3 np{head_mesh.positions[i * 3u]      + (sx_a * inv_n - head_mesh.positions[i * 3u])      * k,
                    head_mesh.positions[i * 3u + 1u] + (sy_a * inv_n - head_mesh.positions[i * 3u + 1u]) * k,
                    head_mesh.positions[i * 3u + 2u] + (sz_a * inv_n - head_mesh.positions[i * 3u + 2u]) * k};
              // Preserve Gullstrand eyeball non-penetration clearance strictly
              const float sx = (np.x >= 0.0f) ? 1.0f : -1.0f;
              const V3 eye_lm = (sx >= 0.0f) ? eye_l : eye_r;
              const V3 ec = eye_lm + V3{sx * 0.00035f * st_sc, 0.00035f * st_sc, 0.00385f * st_sc};
              const V3 rel = np - ec;
              const float rn = len3(rel);
              if (rn > 1e-5f && rn < r_globe_min) {
                np = ec + rel * (r_globe_min / rn);
              }
              tmp_p[i * 3u] = np.x; tmp_p[i * 3u + 1u] = np.y; tmp_p[i * 3u + 2u] = np.z;
            }
          }, 4096u);
          head_mesh.positions.swap(tmp_p);
        }
      }
      recompute_region_normals(head_mesh, nv, canth_adj);
    }

    // Stage 4.14 SOTA 14-Axis GWAS External Nasal Biodiversity Sculpt (morph=1, rig=1, updates live `nose_tip`!)
    res.resolved_nasal = opt.nasal.override_params
                             ? opt.nasal.params_override
                             : evaluate_nasal_biodiversity(genome, genotype, opt.nasal.preset, opt.nasal.disease_stack,
                                                           opt.nasal.crying_tear_intensity_01);
    if (is_hannah_skin && !opt.nasal.override_params &&
        opt.nasal.preset == NasalBiodiversityPreset::AutoFromCharacter) {
      // Lock Hannah's nasal pyramid to Side_right_head-part_best_skin_8k.png + HEAD_3D:
      // straighter slender dorsal bridge, delicate refined non-drooping tip & crisp subtle alar crease.
      res.resolved_nasal.nasal_length = -0.02f;
      res.resolved_nasal.bridge_height = 0.02f;
      res.resolved_nasal.radix_depth = 0.06f;
      res.resolved_nasal.dorsal_profile = -0.10f;
      res.resolved_nasal.bridge_width = -0.30f;
      res.resolved_nasal.tip_projection = -0.02f;
      res.resolved_nasal.tip_rotation_deg = 3.2f;
      res.resolved_nasal.tip_width_bulbous = -0.34f;
      res.resolved_nasal.alar_width = -0.14f;
      res.resolved_nasal.alar_flare = -0.10f;
      res.resolved_nasal.columella_show = 0.08f;
    }
    res.nasal_report = sculpt_nasal_biodiversity_on_face(head_mesh, *atlas, genome, res.resolved_nasal, res.live_landmarks);

    res.total_vertices_added += nv;
    res.total_triangles_added += head_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(head_mesh));

    // Attach optional Stage 4.13 `Auricle_ElasticCartilage` & senior/androgenic `Auricle_TragiAndCanal`!
    const auto ear_det = attach_auricle_details_to_skeleton(skel, genome, genotype, res.resolved_auricle, opt.auricle);
    res.auricle_report.tragi_strands_emitted = ear_det.tragi_strands_emitted;
    res.auricle_report.cartilage_triangles_added = ear_det.cartilage_triangles_added;
    res.auricle_report.has_cartilage_layer = ear_det.has_cartilage_layer;
    res.auricle_report.has_tragi_or_meatus = ear_det.has_tragi_or_meatus;

    // Attach Stage 4.14 `Nasal_VestibuleVibrissae` & optional deep hyaline cartilages / turbinates / sinuses!
    const auto nose_det = attach_nasal_cavity_to_skeleton(skel, genome, genotype, res.live_landmarks, res.resolved_nasal, opt.nasal);
    res.nasal_report.vibrissae_strands_emitted = nose_det.vibrissae_strands_emitted;
    res.nasal_report.cartilage_triangles = nose_det.cartilage_triangles;
    res.nasal_report.mucosa_turbinate_triangles = nose_det.mucosa_turbinate_triangles;
    res.nasal_report.sinus_triangles = nose_det.sinus_triangles;
    res.nasal_report.olfactory_filaments_count = nose_det.olfactory_filaments_count;
    res.nasal_report.kiesselbach_branches_count = nose_det.kiesselbach_branches_count;
    res.nasal_report.sinus_pairs_built = nose_det.sinus_pairs_built;
    res.nasal_report.has_cartilage_layer = nose_det.has_cartilage_layer;
    res.nasal_report.has_mucosa_layer = nose_det.has_mucosa_layer;
    res.nasal_report.has_sinus_layer = nose_det.has_sinus_layer;
    res.nasal_report.has_vibrissae_layer = nose_det.has_vibrissae_layer;
  } else {
    if (opt.auricle.include_elastic_cartilage) {
      res.resolved_auricle = opt.auricle.override_params
                                 ? opt.auricle.params_override
                                 : evaluate_auricle_biodiversity(genome, genotype, opt.auricle.preset, opt.auricle.disease_stack);
      res.auricle_report = attach_auricle_details_to_skeleton(skel, genome, genotype, res.resolved_auricle, opt.auricle);
    }
    if (opt.nasal.include_hyaline_cartilages || opt.nasal.include_mucosa_turbinates || opt.nasal.include_paranasal_sinuses) {
      res.resolved_nasal = opt.nasal.override_params
                               ? opt.nasal.params_override
                               : evaluate_nasal_biodiversity(genome, genotype, opt.nasal.preset, opt.nasal.disease_stack,
                                                             opt.nasal.crying_tear_intensity_01);
      res.nasal_report = attach_nasal_cavity_to_skeleton(skel, genome, genotype, res.live_landmarks, res.resolved_nasal, opt.nasal);
    }
  }
}

void FaceHeadState::build_gullstrand_eyes_layer() {
  // Build bilateral clean-room Gullstrand physical eyeballs + caruncles + wet tear menisci + Pass 2T cornea/occlusion
  // Scale eyeballs synchronously with `kHeadPropScale = 1.095f` cranium sockets so iris & globe diameter match 1:1!
  if (opt.include_gullstrand_eyes) {
    CharacterGenotypePreset eye_cp{};
    const bool is_hannah_eye = (opt.use_preset_identity &&
                                parse_character_genotype_preset(genotype.preset_id, eye_cp) &&
                                eye_cp == CharacterGenotypePreset::HannahMoeller);
    ProceduralBoneMesh eyes_mesh = build_gullstrand_eyes_mesh(
        res.live_landmarks, facs, h_scale * 1.095f, is_hannah_eye ? 1.115f : 1.0f);
    res.total_vertices_added += eyes_mesh.positions.size() / 3u;
    res.total_triangles_added += eyes_mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(eyes_mesh));
  }
}

void FaceHeadState::build_oral_cavity_layer() {
  // Optional Stage 4.7 internal oral cavity: pink maxillary/mandibular gingiva arches + sculpted tongue (`LipMucosa`)
  // moving synchronously with `AU26` jaw drop so open-mouth & smile expressions show authentic oral anatomy!
  if (opt.include_oral_cavity) {
    // Phase K24 Radiant 10-Tooth Duchenne Smile Arch (strictly for Kira Neumann when preset identity is enabled):
    // Gently widens `UpperDentition16` & `LowerDentition16` laterally (+5.2%) and advances premolars +1.0 mm so
    // gleaming 1st/2nd premolars fill her wide 60 mm smile corners instead of disappearing behind canines!
    CharacterGenotypePreset oral_cp{};
    const bool is_kira_smile = (opt.use_preset_identity &&
                                parse_character_genotype_preset(genotype.preset_id, oral_cp) &&
                                oral_cp == CharacterGenotypePreset::KiraNeumann);
    if (is_kira_smile) {
      for (auto& part : skel.parts) {
        if (part.name != "UpperDentition16" && part.name != "LowerDentition16") continue;
        const size_t pnv = part.positions.size() / 3u;
        bs::parallel_for_range(0u, pnv, [&](size_t beg, size_t end) {
          for (size_t i = beg; i < end; ++i) {
            const float px = part.positions[i * 3u];
            const float ax_d = std::fabs(px);
            const float premolar_w = smoothstep01(0.014f * h_scale, 0.028f * h_scale, ax_d) *
                                     (1.0f - smoothstep01(0.032f * h_scale, 0.042f * h_scale, ax_d));
            part.positions[i * 3u] = px * 1.052f;
            part.positions[i * 3u + 2u] += 0.0010f * premolar_w * h_scale;
          }
        }, 256u);
      }
    }
    ProceduralBoneMesh oral{};
    oral.fma_id = "FMA49184";
    oral.name = "Oral_CavityGingivaTongue";
    oral.material = BoneMaterialKind::LipMucosa;
    oral.hounsfield_units = 38.0f;

    auto push_ov_mat = [&](V3 p, const V3& n, uint8_t jid, uint8_t ao, BoneMaterialKind mat) -> uint32_t {
      if (jid == 5u && jaw_rot_rad > 1e-4f) p = rotate_around_x(p, tmj_pivot, jaw_rot_rad);
      const uint32_t idx = static_cast<uint32_t>(oral.positions.size() / 3u);
      oral.positions.push_back(p.x); oral.positions.push_back(p.y); oral.positions.push_back(p.z);
      const V3 nn = norm3(n);
      oral.normals.push_back(nn.x); oral.normals.push_back(nn.y); oral.normals.push_back(nn.z);
      oral.vertex_material.push_back(static_cast<uint8_t>(mat));
      oral.vertex_ao.push_back(ao);
      oral.vertex_joint_id.push_back(jid);
      oral.vertex_joint_id_b.push_back(jid);
      oral.vertex_joint_w_a.push_back(1.0f);
      return idx;
    };
    auto push_ov = [&](V3 p, const V3& n, uint8_t jid, uint8_t ao) -> uint32_t {
      return push_ov_mat(p, n, jid, ao, BoneMaterialKind::LipMucosa);
    };
    auto emit_gingiva_arch = [&](bool is_upper) {
      constexpr int kU = 18, kV = 8;
      const uint8_t jid = is_upper ? 4u : 5u;
      const float y_c = mouth_ctr.y + (is_upper ? 0.0075f : -0.0075f) * h_scale;
      const float z_back = mouth_ctr.z - 0.0455f * h_scale;
      const float rx = (is_male ? 0.0265f : 0.0235f) * h_scale, rz = 0.0295f * h_scale;
      const float tr = 0.0042f * h_scale;
      const uint32_t vb = static_cast<uint32_t>(oral.positions.size() / 3u);
      for (int iu = 0; iu <= kU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kU);
        const float ang = -0.78f * kPi + u * 1.56f * kPi;
        const V3 c{std::sin(ang) * rx, y_c, z_back + std::cos(ang) * rz};
        const V3 rad = norm3({std::sin(ang), 0.0f, std::cos(ang)});
        for (int iv = 0; iv < kV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const V3 n = norm3(rad * std::cos(ph) + V3{0.0f, std::sin(ph), 0.0f});
          push_ov(c + n * tr, n, jid, static_cast<uint8_t>(160 + static_cast<int>(55.0f * std::max(0.0f, std::cos(ang)))));
        }
      }
      for (int iu = 0; iu < kU; ++iu) {
        for (int iv = 0; iv < kV; ++iv) {
          const uint32_t a0 = vb + static_cast<uint32_t>(iu * kV + iv);
          const uint32_t a1 = vb + static_cast<uint32_t>(iu * kV + (iv + 1) % kV);
          const uint32_t b0 = vb + static_cast<uint32_t>((iu + 1) * kV + iv);
          const uint32_t b1 = vb + static_cast<uint32_t>((iu + 1) * kV + (iv + 1) % kV);
          oral.indices.push_back(a0); oral.indices.push_back(b0); oral.indices.push_back(b1);
          oral.indices.push_back(a0); oral.indices.push_back(b1); oral.indices.push_back(a1);
        }
      }
    };
    emit_gingiva_arch(true);
    emit_gingiva_arch(false);

    // Sculpted muscular tongue dorsum + median sulcus resting cleanly behind lower incisors
    constexpr int kTU = 12, kTV = 14;
    const V3 tc{0.0f, mouth_ctr.y - 0.0085f * h_scale, mouth_ctr.z - 0.032f * h_scale};
    const float trx = 0.0195f * h_scale, try_h = 0.0072f * h_scale, trz = 0.025f * h_scale;
    const uint32_t tvb = static_cast<uint32_t>(oral.positions.size() / 3u);
    for (int iu = 0; iu <= kTU; ++iu) {
      const float th = kPi * static_cast<float>(iu) / static_cast<float>(kTU);
      const float sth = std::sin(th), cth = std::cos(th);
      for (int iv = 0; iv < kTV; ++iv) {
        const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kTV);
        const V3 d{sth * std::cos(ph), cth, sth * std::sin(ph)};
        // Taper anterior tongue tip & carve subtle median sulcus groove along superior dorsum
        const float tip_taper = 1.0f - 0.36f * clamp01(d.z);
        const float sulcus = (d.y > 0.1f) ? (-0.0012f * h_scale * std::exp(-std::pow(d.x / 0.18f, 2.0f))) : 0.0f;
        const V3 p = tc + V3{d.x * trx * tip_taper, d.y * try_h + sulcus, d.z * trz};
        push_ov(p, d, 5u, static_cast<uint8_t>(145 + static_cast<int>(65.0f * clamp01(d.z * 0.5f + 0.5f))));
      }
    }
    for (int iu = 0; iu < kTU; ++iu) {
      for (int iv = 0; iv < kTV; ++iv) {
        const uint32_t a0 = tvb + static_cast<uint32_t>(iu * kTV + iv);
        const uint32_t a1 = tvb + static_cast<uint32_t>(iu * kTV + (iv + 1) % kTV);
        const uint32_t b0 = tvb + static_cast<uint32_t>((iu + 1) * kTV + iv);
        const uint32_t b1 = tvb + static_cast<uint32_t>((iu + 1) * kTV + (iv + 1) % kTV);
        oral.indices.push_back(a0); oral.indices.push_back(b0); oral.indices.push_back(b1);
        oral.indices.push_back(a0); oral.indices.push_back(b1); oral.indices.push_back(a1);
      }
    }

    // Phase K24 Curved Moist Buccal-Corridor & Retromolar Mucosa Back-Wall (`OralPalateGingiva`):
    // Closes the dark oral corner void behind wide Duchenne smiles (e.g., Kira's 60 mm smile) with warm shadowed
    // living dark-burgundy cheek mucosa instead of pitch-black empty corner triangles!
    {
      constexpr int kBU = 16, kBV = 6;
      const float brx = (is_male ? 0.0365f : 0.0345f) * h_scale;
      const float brz = 0.0255f * h_scale;
      const float bz_ctr = mouth_ctr.z - 0.0245f * h_scale;
      const float by_lo = mouth_ctr.y - 0.0175f * h_scale;
      const float by_hi = mouth_ctr.y + 0.0165f * h_scale;
      const uint32_t bvb = static_cast<uint32_t>(oral.positions.size() / 3u);
      for (int iu = 0; iu <= kBU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kBU);
        // Sweep across posterior pharynx (-pi) around both lateral buccal cheek walls (+-0.58*pi -> x=+-33 mm)!
        const float ang = -0.58f * kPi + u * 1.16f * kPi;
        const float cx = std::sin(ang) * brx;
        const float cz = bz_ctr - std::cos(ang) * brz;
        const V3 in_n = norm3(V3{-std::sin(ang), 0.0f, std::cos(ang)});
        const float corner_vis = smoothstep01(0.15f, 0.92f, std::fabs(std::sin(ang)));
        const uint8_t b_ao = static_cast<uint8_t>(std::clamp(static_cast<int>(48.0f + 62.0f * corner_vis), 42, 118));
        for (int iv = 0; iv <= kBV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kBV);
          const float cy = by_lo + (by_hi - by_lo) * v;
          const float tuck = 1.0f - 0.16f * std::pow(2.0f * v - 1.0f, 2.0f);
          push_ov_mat(V3{cx * tuck, cy, cz}, in_n, 4u, b_ao, BoneMaterialKind::OralPalateGingiva);
        }
      }
      const int stride_v = kBV + 1;
      for (int iu = 0; iu < kBU; ++iu) {
        for (int iv = 0; iv < kBV; ++iv) {
          const uint32_t a0 = bvb + static_cast<uint32_t>(iu * stride_v + iv);
          const uint32_t a1 = bvb + static_cast<uint32_t>(iu * stride_v + iv + 1);
          const uint32_t b0 = bvb + static_cast<uint32_t>((iu + 1) * stride_v + iv);
          const uint32_t b1 = bvb + static_cast<uint32_t>((iu + 1) * stride_v + iv + 1);
          oral.indices.push_back(a0); oral.indices.push_back(a1); oral.indices.push_back(b1);
          oral.indices.push_back(a0); oral.indices.push_back(b1); oral.indices.push_back(b0);
        }
      }
    }
    res.total_vertices_added += oral.positions.size() / 3u;
    res.total_triangles_added += oral.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(oral));
  }
}

}  // namespace bs::anatomy::face_detail

namespace bs::anatomy {

/// Attaches Stage 2 `Skin_HeadFace` plus the clean-room `Eyes_GullstrandGlobes` layer
/// and optional oral cavity / auricle / nasal detail layers onto the live skeleton.
FaceHeadBuildResult attach_face_head_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const FaceHeadBuildOptions& opt) {
  face_detail::FaceHeadState state(skel, genome, genotype, opt);
  if (!state.prepare()) return state.res;
  state.apply_identity_and_facs_morph();
  state.weld_neck_collar();
  state.enforce_bone_clearance();
  state.build_head_skin_layer();
  state.build_gullstrand_eyes_layer();
  state.build_oral_cavity_layer();
  return state.res;
}

}  // namespace bs::anatomy
