// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Tongue body, intrinsic/extrinsic musculature and palate/gingiva/uvula attachment.
 *
 * Verbatim slice of `src/anatomy/oral_tongue_system.cpp` (tongue body, intrinsic and extrinsic muscles, palate/gingiva/uvula layers, audit).
 */
#include "anatomy/oral_tongue/oral_tongue_common.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "anatomy/oral_tongue_system.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

using namespace oral_detail;

OralTongueBuildResult attach_oral_tongue_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const OralTongueBuildOptions& opt) {
  OralTongueBuildResult res{};

  // Remove any previous `Oral_*` layers cleanly before rebuilding
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Oral_", 0) == 0;
  });

  const TongueClinicalState clin = evaluate_tongue_clinical_state(genome, opt.clinical, opt.disease_stack);
  res.shader = evaluate_oral_tongue_shader_uniforms(clin);
  res.landmarks = extract_oral_cavity_landmarks(skel, genome, opt);
  const auto& lm = res.landmarks;

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const float sex_scale = (genome.sex == BiologicalSex::Male) ? 1.045f : 0.965f;
  const float macro_scale = 1.0f + 0.14f * clamp01(clin.macroglossia_01);
  const float jaw_rot = (opt.jaw_rot_rad_ref > 1e-4f)
                            ? opt.jaw_rot_rad_ref
                            : (clamp01(opt.articulation.jaw_open_01) * (15.5f * kPi / 180.0f));

  // Exact Kier & Smith (1985) constant-volume hydrostat scaling factors: lambda_s * lambda_x * lambda_y == 1.0!
  const float prot = clampf(opt.articulation.protrusion_01, -0.35f, 1.0f);
  const float d_arch = clampf(opt.articulation.dorsum_arch_01, -1.0f, 1.0f);
  const float lambda_s = std::clamp(1.0f + 0.34f * std::max(0.0f, prot) + 0.16f * std::min(0.0f, prot), 0.84f, 1.38f);
  const float lambda_x = (1.0f / std::sqrt(lambda_s)) * (1.0f - 0.08f * d_arch);
  const float lambda_y = 1.0f / std::max(0.25f, lambda_s * lambda_x);

  // Position oral tongue resting origin cleanly inside the live mandibular dental arch!
  const float z_lo_front = lm.lower_arch_ctr[2] + lm.lower_arch_rz;
  const V3 tongue_origin{
      lm.lower_arch_ctr[0],
      lm.lower_arch_ctr[1] + 0.0025f * h_scale,
      z_lo_front - 0.0325f * h_scale * sex_scale,
  };

  HydrostatTongueField field{};
  field.root_origin = tongue_origin;
  field.tmj_pivot = to_v3(lm.tmj_pivot);
  field.h_scale = h_scale;
  field.sex_scale = sex_scale;
  field.macro_scale = macro_scale;
  field.jaw_rot_rad = jaw_rot;
  field.lambda_s = lambda_s;
  field.lambda_x = lambda_x;
  field.lambda_y = lambda_y;
  field.art = opt.articulation;
  field.clin = clin;

  // Measure anatomical length & max width for clinical audit telemetry
  {
    float arc_m = 0.0f;
    float max_w = 0.0f;
    V3 prev = field.eval_frame(0.0f).ctr;
    for (int k = 1; k <= 32; ++k) {
      const float s = static_cast<float>(k) / 32.0f;
      const auto fr = field.eval_frame(s);
      arc_m += len3(fr.ctr - prev);
      max_w = std::max(max_w, fr.rx * 2.0f);
      prev = fr.ctr;
    }
    res.tongue_length_mm = arc_m * 1000.0f;
    res.tongue_max_width_mm = max_w * 1000.0f;
  }

  const uint8_t j_cran = static_cast<uint8_t>(RigJointId::Cranium);
  const uint8_t j_mand = static_cast<uint8_t>(RigJointId::Mandible);
  const uint8_t j_cerv = static_cast<uint8_t>(RigJointId::Cervical);
  const uint8_t m_dors = static_cast<uint8_t>(BoneMaterialKind::TongueDorsumMucosa);
  const uint8_t m_vent = static_cast<uint8_t>(BoneMaterialKind::TongueVentralMucosa);
  const uint8_t m_pal  = static_cast<uint8_t>(BoneMaterialKind::OralPalateGingiva);
  const uint8_t m_sal  = static_cast<uint8_t>(BoneMaterialKind::SalivaryGlandParenchyma);
  const uint8_t m_mus  = static_cast<uint8_t>(BoneMaterialKind::SkeletalMuscleBelly);
  const uint8_t m_tend = static_cast<uint8_t>(BoneMaterialKind::DenseTendon);

  // ============================================================================================
  // 1. `Oral_TongueBody` — 48x64 Sculpted Tongue, 3D Papillae, Frenulum & Plicae Fimbriatae
  // ============================================================================================
  if (opt.include_tongue_body) {
    ProceduralBoneMesh tongue{};
    tongue.fma_id = "FMA54640";
    tongue.name = "Oral_TongueBody";
    tongue.material = BoneMaterialKind::TongueDorsumMucosa;
    tongue.hounsfield_units = 45.0f;

    constexpr int kS = 48;    // Longitudinal rings (apex -> pharyngeal root)
    constexpr int kPhi = 64;  // Circumferential samples around dorsum & ventral blade
    const uint32_t body_v0 = 0u;
    const size_t body_i0 = 0u;

    const auto fr_apex = field.eval_frame_with_basis(0.0f);
    const uint32_t apex_idx = push_oral_vert(
        tongue, fr_apex.ctr - fr_apex.tang * (0.0018f * h_scale), fr_apex.tang * -1.0f,
        m_dors, 232u, j_mand, j_cerv, 1.0f, fr_apex.tang, 0.5f, 0.0f);

    std::vector<uint32_t> ring_v0;
    ring_v0.reserve(kS);
    for (int is = 1; is <= kS; ++is) {
      const float s = static_cast<float>(is) / static_cast<float>(kS + 1);
      const auto fr = field.eval_frame_with_basis(s);
      const uint32_t r0 = static_cast<uint32_t>(tongue.positions.size() / 3u);
      ring_v0.push_back(r0);
      for (int ip = 0; ip < kPhi; ++ip) {
        const float phi = 2.0f * kPi * static_cast<float>(ip) / static_cast<float>(kPhi);
        const float cph = std::cos(phi);
        const float sph = std::sin(phi);
        float rel_m = 0.0f;
        const V3 p = field.eval_surface_point(s, phi, &rel_m);
        const V3 n_approx = norm3(fr.lat * cph + fr.up * sph);
        // Ventral anterior mucosa exposes thin glistening epithelium + blue deep lingual veins!
        const bool is_ventral = (sph < -0.18f && s < 0.62f);
        const uint8_t vmat = is_ventral ? m_vent : m_dors;
        // Subtle crevice AO along median sulcus, sulcus terminalis, and deep posterior root
        float ao_f = 0.88f - 0.16f * smoothstep01(0.68f, 1.0f, s) + clampf(rel_m / (0.0035f * h_scale), -0.34f, 0.06f);
        if (is_ventral) ao_f *= 0.90f;
        const uint8_t ao_u8 = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), 96L, 248L));
        const float u_uv = 0.5f + 0.5f * cph;
        push_oral_vert(tongue, p, n_approx, vmat, ao_u8, j_mand, j_cerv, fr.jaw_w, fr.tang, u_uv, s);
      }
    }

    const auto fr_root = field.eval_frame_with_basis(1.0f);
    const uint32_t root_idx = push_oral_vert(
        tongue, fr_root.ctr + fr_root.tang * (0.0020f * h_scale), fr_root.tang,
        m_dors, 148u, j_mand, j_cerv, fr_root.jaw_w, fr_root.tang, 0.5f, 1.0f);

    // Connect apex fan -> intermediate rings -> pharyngeal root fan (outward CCW winding!)
    for (int ip = 0; ip < kPhi; ++ip) {
      const uint32_t ipn = static_cast<uint32_t>((ip + 1) % kPhi);
      push_tri(tongue, apex_idx, ring_v0[0] + static_cast<uint32_t>(ip), ring_v0[0] + ipn);
    }
    for (int is = 0; is + 1 < kS; ++is) {
      const uint32_t ra = ring_v0[static_cast<size_t>(is)];
      const uint32_t rb = ring_v0[static_cast<size_t>(is + 1)];
      for (int ip = 0; ip < kPhi; ++ip) {
        const uint32_t ipn = static_cast<uint32_t>((ip + 1) % kPhi);
        push_tri(tongue, ra + static_cast<uint32_t>(ip), rb + static_cast<uint32_t>(ip), rb + ipn);
        push_tri(tongue, ra + static_cast<uint32_t>(ip), rb + ipn, ra + ipn);
      }
    }
    const uint32_t r_last = ring_v0.back();
    for (int ip = 0; ip < kPhi; ++ip) {
      const uint32_t ipn = static_cast<uint32_t>((ip + 1) % kPhi);
      push_tri(tongue, r_last + static_cast<uint32_t>(ip), root_idx, r_last + ipn);
    }

    // Measure exact closed muscular-hydrostat tongue body volume BEFORE adding surface papillae or cutaway!
    const size_t body_i_end = tongue.indices.size();
    res.tongue_volume_cm3 = compute_mesh_volume_cm3(tongue, body_i0, body_i_end);
    recompute_smooth_normals(tongue, body_v0, body_i0);

    // Optional sagittal cutaway mode: cleanly slice Right half (`x < -0.001 m`) of the outer tongue mucosa
    // to reveal the internal 3D intrinsic/extrinsic hydrostat fibers & fibrous septum!
    if (opt.sagittal_cutaway_mode) {
      std::vector<uint32_t> keep;
      keep.reserve(tongue.indices.size() / 2u);
      for (size_t ti = 0; ti + 2u < tongue.indices.size(); ti += 3u) {
        const uint32_t a = tongue.indices[ti], b = tongue.indices[ti + 1u], c = tongue.indices[ti + 2u];
        const float xc = (tongue.positions[a * 3u] + tongue.positions[b * 3u] + tongue.positions[c * 3u]) / 3.0f;
        if (xc >= -0.0008f * h_scale) {
          keep.push_back(a); keep.push_back(b); keep.push_back(c);
        }
      }
      tongue.indices.swap(keep);
    }

    // Helper: evaluate exact local surface normal on tongue dorsum/border by finite differences
    auto eval_surf_nrm = [&](float s, float phi) -> V3 {
      const V3 p0 = field.eval_surface_point(s, phi);
      const V3 ps = field.eval_surface_point(std::min(0.99f, s + 0.006f), phi);
      const V3 pp = field.eval_surface_point(s, phi + 0.03f);
      return norm3(cross3(pp - p0, ps - p0));
    };

    const float pap_atrophy = 1.0f - 0.82f * clamp01(clin.atrophic_glossitis_01);

    // 1A. 9 Sculpted 3D `Papillae vallatae` (Circumvallate Papillae w/ Circular Vallum Moats in V-Chevron!)
    for (int k = -4; k <= 4; ++k) {
      const float fk = static_cast<float>(k) / 4.0f;  // [-1..+1]
      const float ak = std::fabs(fk);
      const float s_v = 0.618f - 0.088f * ak;
      const float phi_v = 0.5f * kPi - fk * 0.96f;  // Spread across dorsum chevron
      const V3 bp = field.eval_surface_point(s_v, phi_v);
      if (opt.sagittal_cutaway_mode && bp.x < -0.0005f * h_scale) continue;
      const V3 sn = eval_surf_nrm(s_v, phi_v);
      const auto fr = field.eval_frame_with_basis(s_v);
      const float rad = (0.00105f - 0.00014f * ak) * h_scale;
      const float ht  = (0.00062f + 0.00012f * (1.0f - ak)) * h_scale * (0.45f + 0.55f * pap_atrophy);
      emit_papilla_dome(
          tongue, bp - sn * (0.00018f * h_scale), sn, fr.tang, rad, ht, true,
          m_dors, 224u, j_mand, j_cerv, fr.jaw_w, 0.5f + 0.5f * std::cos(phi_v), s_v);
      ++res.papillae_vallatae_count;
    }

    // 1B. 48 Sculpted 3D Anterior `Papillae fungiformes` (Vascular Mushroom Domes on Apex & Lateral Margins!)
    constexpr int kFungiCount = 48;
    for (int fi = 0; fi < kFungiCount; ++fi) {
      const uint32_t seed = 0xF061u + static_cast<uint32_t>(fi * 2654435761u);
      // Concentrated preferentially near apex (`s = 0.04..0.44`) & anterolateral borders!
      const float u_s = rand01(seed + 1u);
      const float s_f = 0.035f + 0.44f * std::pow(u_s, 1.25f);
      const float side = (fi & 1) ? 1.0f : -1.0f;
      const float lat_bias = 0.16f + 0.82f * std::pow(rand01(seed + 2u), 0.72f);
      const float phi_f = 0.5f * kPi - side * lat_bias * 1.18f;
      const V3 bp = field.eval_surface_point(s_f, phi_f);
      if (opt.sagittal_cutaway_mode && bp.x < -0.0005f * h_scale) continue;
      const V3 sn = eval_surf_nrm(s_f, phi_f);
      const auto fr = field.eval_frame_with_basis(s_f);
      const float rad = (0.00036f + 0.00014f * rand01(seed + 3u)) * h_scale;
      const float ht  = (0.00026f + 0.00010f * rand01(seed + 4u)) * h_scale * pap_atrophy;
      emit_papilla_dome(
          tongue, bp - sn * (0.00008f * h_scale), sn, fr.tang, rad, std::max(0.00005f * h_scale, ht), false,
          m_dors, 240u, j_mand, j_cerv, fr.jaw_w, 0.5f + 0.5f * std::cos(phi_f), s_f);
      ++res.papillae_fungiformes_count;
    }

    // 1C. 12 Bilateral Vertical `Papillae foliatae` Ridges (6 Left + 6 Right along Posterolateral Margin!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      if (opt.sagittal_cutaway_mode && side < 0.0f) continue;
      for (int ri = 0; ri < 6; ++ri) {
        const float s_r = 0.535f + static_cast<float>(ri) * 0.019f;
        const auto fr = field.eval_frame_with_basis(s_r);
        std::vector<V3> ridge_pts;
        ridge_pts.reserve(6u);
        for (int k = 0; k < 6; ++k) {
          const float fk = static_cast<float>(k) / 5.0f;
          const float phi_r = (side > 0.0f) ? (-0.28f + fk * 0.72f) : (kPi + 0.28f - fk * 0.72f);
          const V3 sp = field.eval_surface_point(s_r, phi_r);
          const V3 sn = eval_surf_nrm(s_r, phi_r);
          ridge_pts.push_back(sp + sn * (0.00028f * h_scale * std::sin(fk * kPi)));
        }
        emit_muscle_fascicle_tube(
            tongue, ridge_pts, 0.00048f * h_scale, 0.00038f * h_scale, 6,
            m_dors, j_mand, j_cerv, fr.jaw_w, 0.25f, false);
        ++res.papillae_foliatae_ridges;
      }
    }

    // 1D. 20 Pharyngeal `Folliculi linguales` (Cobblestone Lingual Tonsil Nodules on Posterior 1/3!)
    for (int li = 0; li < 20; ++li) {
      const uint32_t seed = 0x7051u + static_cast<uint32_t>(li * 374761393u);
      const float s_l = 0.695f + 0.215f * rand01(seed + 1u);
      const float phi_l = 0.5f * kPi + (rand01(seed + 2u) * 2.0f - 1.0f) * 0.95f;
      const V3 bp = field.eval_surface_point(s_l, phi_l);
      if (opt.sagittal_cutaway_mode && bp.x < -0.0005f * h_scale) continue;
      const V3 sn = eval_surf_nrm(s_l, phi_l);
      const auto fr = field.eval_frame_with_basis(s_l);
      const float rad = (0.00145f + 0.00055f * rand01(seed + 3u)) * h_scale;
      const float ht  = (0.00075f + 0.00030f * rand01(seed + 4u)) * h_scale;
      emit_papilla_dome(
          tongue, bp - sn * (0.00022f * h_scale), sn, fr.tang, rad, ht, false,
          static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt), 205u, j_mand, j_cerv, fr.jaw_w,
          0.5f + 0.5f * std::cos(phi_l), s_l);
    }

    // 1E. Sculpted 3D `Frenulum linguae` (Dynamic Ventral Midline Web Tethering Tongue to Oral Floor!)
    {
      constexpr int kFU = 12, kFV = 6;
      const uint32_t fr_v0 = static_cast<uint32_t>(tongue.positions.size() / 3u);
      const size_t fr_i0 = tongue.indices.size();
      V3 floor_anchor{lm.lower_arch_ctr[0], lm.lower_arch_ctr[1] - 0.0085f * h_scale, z_lo_front - 0.0085f * h_scale};
      if (jaw_rot > 1e-4f) floor_anchor = rotate_around_x(floor_anchor, to_v3(lm.tmj_pivot), jaw_rot);

      for (int iu = 0; iu <= kFU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kFU);  // 0 anterior free margin -> 1 posterior floor base
        const float s_top = 0.14f + 0.30f * u;
        const V3 p_top = field.eval_surface_point(s_top, 1.5f * kPi);
        const V3 p_bot = floor_anchor + V3{0.0f, -0.0012f * u * h_scale, -0.0175f * u * h_scale};
        // Slight crescentic anterior concavity along the free leading edge of the frenulum!
        for (int iv = 0; iv <= kFV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kFV);  // 0 tongue ventral -> 1 oral floor
          const float bow_z = -0.0024f * (1.0f - u) * std::sin(v * kPi) * h_scale;
          const V3 mid = p_top * (1.0f - v) + p_bot * v + V3{0.0f, 0.0f, bow_z};
          const float half_th = (0.00055f + 0.00075f * u + 0.00060f * v) * h_scale;
          // Emit thin bilateral ridge wall (L & R faces)
          push_oral_vert(tongue, mid + V3{half_th, 0.0f, 0.0f}, V3{1.0f, 0.0f, 0.0f},
                         m_vent, 206u, j_mand, j_cerv, 1.0f, V3{0.0f, 1.0f, 0.0f}, 0.52f, 0.15f + 0.30f * u);
          push_oral_vert(tongue, mid - V3{half_th, 0.0f, 0.0f}, V3{-1.0f, 0.0f, 0.0f},
                         m_vent, 206u, j_mand, j_cerv, 1.0f, V3{0.0f, 1.0f, 0.0f}, 0.48f, 0.15f + 0.30f * u);
        }
      }
      const int stride = (kFV + 1) * 2;
      for (int iu = 0; iu < kFU; ++iu) {
        for (int iv = 0; iv < kFV; ++iv) {
          const uint32_t r00 = fr_v0 + static_cast<uint32_t>(iu * stride + iv * 2);
          const uint32_t r01 = fr_v0 + static_cast<uint32_t>(iu * stride + (iv + 1) * 2);
          const uint32_t r10 = fr_v0 + static_cast<uint32_t>((iu + 1) * stride + iv * 2);
          const uint32_t r11 = fr_v0 + static_cast<uint32_t>((iu + 1) * stride + (iv + 1) * 2);
          // Left (+X) face
          push_tri(tongue, r00, r10, r11);
          push_tri(tongue, r00, r11, r01);
          // Right (-X) face
          push_tri(tongue, r00 + 1u, r11 + 1u, r10 + 1u);
          push_tri(tongue, r00 + 1u, r01 + 1u, r11 + 1u);
        }
      }
      // Stitch smooth rounded leading anterior crest (`iu == 0`)!
      for (int iv = 0; iv < kFV; ++iv) {
        const uint32_t aL = fr_v0 + static_cast<uint32_t>(iv * 2);
        const uint32_t bL = fr_v0 + static_cast<uint32_t>((iv + 1) * 2);
        push_tri(tongue, aL, bL, bL + 1u);
        push_tri(tongue, aL, bL + 1u, aL + 1u);
      }
      recompute_smooth_normals(tongue, fr_v0, fr_i0);
    }

    // 1F. Bilateral `Plicae fimbriatae` (Fringed Ventral Mucosal Folds Flanking the Frenulum!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      if (opt.sagittal_cutaway_mode && side < 0.0f) continue;
      std::vector<V3> fimb_pts;
      fimb_pts.reserve(10u);
      for (int k = 0; k < 10; ++k) {
        const float fk = static_cast<float>(k) / 9.0f;
        const float s_f = 0.10f + 0.34f * fk;
        const float phi_f = 1.5f * kPi + side * (0.24f + 0.28f * fk);
        const V3 sp = field.eval_surface_point(s_f, phi_f);
        const auto fr = field.eval_frame_with_basis(s_f);
        // Delicate serrated fringe undulations along the ventral plica!
        const float frill = (0.00055f + 0.00028f * std::sin(fk * 5.0f * kPi)) * h_scale;
        fimb_pts.push_back(sp - fr.up * frill);
      }
      emit_muscle_fascicle_tube(
          tongue, fimb_pts, 0.00062f * h_scale, 0.00042f * h_scale, 6,
          m_vent, j_mand, j_cerv, 1.0f, 0.28f, false);
    }

    res.total_vertices_added += tongue.positions.size() / 3u;
    res.total_triangles_added += tongue.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(tongue));
  }

  // ============================================================================================
  // 2. `Oral_TongueIntrinsicMuscles` — 4 Paired Muscular-Hydrostat Intrinsic Muscles + Septum!
  // ============================================================================================
  if (opt.include_intrinsic_muscles) {
    ProceduralBoneMesh intr{};
    intr.fma_id = "FMA46690";
    intr.name = "Oral_TongueIntrinsicMuscles";
    intr.material = BoneMaterialKind::SkeletalMuscleBelly;
    intr.hounsfield_units = 52.0f;

    // 2A. M. longitudinalis superior (5 parallel dorsal submucosal ribbons curling apex upward)
    for (int lane = -2; lane <= 2; ++lane) {
      const float fl = static_cast<float>(lane) / 2.4f;
      std::vector<V3> sp;
      sp.reserve(14u);
      for (int k = 0; k <= 13; ++k) {
        const float s = 0.04f + 0.84f * (static_cast<float>(k) / 13.0f);
        const auto fr = field.eval_frame_with_basis(s);
        sp.push_back(fr.ctr + fr.lat * (fl * fr.rx * 0.62f) + fr.up * (fr.ry_top * 0.68f));
      }
      emit_muscle_fascicle_tube(intr, sp, 0.0021f * h_scale, 0.0012f * h_scale, 6, m_mus, j_mand, j_cerv, 0.85f, 0.35f, false);
    }
    ++res.muscles_built;

    // 2B. M. longitudinalis inferior (bilateral paired ventral cylindrical bundles)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      std::vector<V3> sp;
      sp.reserve(12u);
      for (int k = 0; k <= 11; ++k) {
        const float s = 0.08f + 0.72f * (static_cast<float>(k) / 11.0f);
        const auto fr = field.eval_frame_with_basis(s);
        sp.push_back(fr.ctr + fr.lat * (side * fr.rx * 0.42f) - fr.up * (fr.ry_bot * 0.46f));
      }
      emit_muscle_fascicle_tube(intr, sp, 0.0026f * h_scale, 0.0021f * h_scale, 8, m_mus, j_mand, j_cerv, 0.90f, 0.35f, false);
    }
    ++res.muscles_built;

    // 2C. M. transversus linguae (10 paired L/R transverse bands radiating horizontally from midline Septum linguae!)
    for (int ti = 0; ti < 10; ++ti) {
      const float s = 0.12f + 0.62f * (static_cast<float>(ti) / 9.0f);
      const auto fr = field.eval_frame_with_basis(s);
      for (int si = 0; si < 2; ++si) {
        const float side = (si == 0) ? 1.0f : -1.0f;
        std::vector<V3> sp;
        for (int k = 0; k <= 5; ++k) {
          const float u = static_cast<float>(k) / 5.0f;
          sp.push_back(fr.ctr + fr.lat * (side * fr.rx * (0.04f + 0.74f * u)) + fr.up * (fr.ry_top * 0.14f));
        }
        emit_muscle_fascicle_tube(intr, sp, 0.0014f * h_scale, 0.0011f * h_scale, 6, m_mus, j_mand, j_cerv, fr.jaw_w, 0.40f, false);
      }
    }
    ++res.muscles_built;

    // 2D. M. verticalis linguae (8 paired L/R vertical muscular pillars flattening/widening anterior tongue!)
    for (int vi = 0; vi < 8; ++vi) {
      const float s = 0.14f + 0.48f * (static_cast<float>(vi) / 7.0f);
      const auto fr = field.eval_frame_with_basis(s);
      for (int si = 0; si < 2; ++si) {
        const float side = (si == 0) ? 1.0f : -1.0f;
        std::vector<V3> sp;
        for (int k = 0; k <= 4; ++k) {
          const float u = static_cast<float>(k) / 4.0f;
          const float y_off = -fr.ry_bot * 0.64f + (fr.ry_bot * 0.64f + fr.ry_top * 0.64f) * u;
          sp.push_back(fr.ctr + fr.lat * (side * fr.rx * 0.56f) + fr.up * y_off);
        }
        emit_muscle_fascicle_tube(intr, sp, 0.0012f * h_scale, 0.0012f * h_scale, 6, m_mus, j_mand, j_cerv, fr.jaw_w, 0.45f, false);
      }
    }
    ++res.muscles_built;

    // 2E. Central Fibrous `Septum linguae` (midline sagittal aponeurotic sheet separating L/R halves!)
    {
      constexpr int kSU = 16, kSV = 5;
      const uint32_t sv0 = static_cast<uint32_t>(intr.positions.size() / 3u);
      const size_t si0 = intr.indices.size();
      for (int iu = 0; iu <= kSU; ++iu) {
        const float s = 0.08f + 0.78f * (static_cast<float>(iu) / static_cast<float>(kSU));
        const auto fr = field.eval_frame_with_basis(s);
        for (int iv = 0; iv <= kSV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kSV);
          const float yo = -fr.ry_bot * 0.66f + (fr.ry_bot * 0.66f + fr.ry_top * 0.68f) * v;
          const V3 p = fr.ctr + fr.up * yo;
          const float half_th = 0.00055f * h_scale;
          push_oral_vert(intr, p + fr.lat * half_th, fr.lat, m_tend, 226u, j_mand, j_cerv, fr.jaw_w, fr.tang, v, s);
          push_oral_vert(intr, p - fr.lat * half_th, fr.lat * -1.0f, m_tend, 226u, j_mand, j_cerv, fr.jaw_w, fr.tang, v, s);
        }
      }
      const int stride = (kSV + 1) * 2;
      for (int iu = 0; iu < kSU; ++iu) {
        for (int iv = 0; iv < kSV; ++iv) {
          const uint32_t r00 = sv0 + static_cast<uint32_t>(iu * stride + iv * 2);
          const uint32_t r01 = sv0 + static_cast<uint32_t>(iu * stride + (iv + 1) * 2);
          const uint32_t r10 = sv0 + static_cast<uint32_t>((iu + 1) * stride + iv * 2);
          const uint32_t r11 = sv0 + static_cast<uint32_t>((iu + 1) * stride + (iv + 1) * 2);
          push_tri(intr, r00, r10, r11); push_tri(intr, r00, r11, r01);
          push_tri(intr, r00 + 1u, r11 + 1u, r10 + 1u); push_tri(intr, r00 + 1u, r01 + 1u, r11 + 1u);
        }
      }
      recompute_smooth_normals(intr, sv0, si0);
    }

    res.total_vertices_added += intr.positions.size() / 3u;
    res.total_triangles_added += intr.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(intr));
  }

  // ============================================================================================
  // 3. `Oral_TongueExtrinsicMuscles` — 4 Extrinsic Tongue Muscles + Geniohyoid & Mylohyoid Sling
  //    (Anchored 1:1 to Live CT Mental Spines, Live Hyoid Bone, and Temporal Styloid Processes!)
  // ============================================================================================
  if (opt.include_extrinsic_muscles) {
    ProceduralBoneMesh extr{};
    extr.fma_id = "FMA46689";
    extr.name = "Oral_TongueExtrinsicMuscles";
    extr.material = BoneMaterialKind::SkeletalMuscleBelly;
    extr.hounsfield_units = 54.0f;

    V3 gt_live = to_v3(lm.genial_tubercle);
    if (jaw_rot > 1e-4f) gt_live = rotate_around_x(gt_live, to_v3(lm.tmj_pivot), jaw_rot);
    const V3 hy_body = to_v3(lm.hyoid_body);
    const V3 hy_l = to_v3(lm.hyoid_cornu_l);
    const V3 hy_r = to_v3(lm.hyoid_cornu_r);
    const V3 sty_l = to_v3(lm.styloid_l);
    const V3 sty_r = to_v3(lm.styloid_r);

    // 3A. M. genioglossus (L & R, iconic 7-ray fan radiating from live mandibular mental spines -> tongue & hyoid!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 orig = gt_live + V3{side * 0.0022f * h_scale, 0.0018f * h_scale, -0.0005f * h_scale};
      if (si == 0) res.genioglossus_anchor_err_mm = len3(orig - gt_live) * 1000.0f;
      for (int ray = 0; ray < 7; ++ray) {
        const float fr_ray = static_cast<float>(ray) / 6.0f;
        const float s_dst = 0.16f + 0.78f * fr_ray;
        const auto tf = field.eval_frame_with_basis(s_dst);
        const V3 dst = (ray == 6)
                           ? (hy_body + V3{side * 0.0040f * h_scale, 0.0032f * h_scale, 0.0015f * h_scale})
                           : (tf.ctr + tf.lat * (side * tf.rx * 0.24f) + tf.up * (tf.ry_top * 0.35f));
        std::vector<V3> sp;
        sp.reserve(7u);
        for (int k = 0; k <= 6; ++k) {
          const float u = static_cast<float>(k) / 6.0f;
          const V3 p = orig * (1.0f - u) + dst * u + V3{0.0f, 0.0032f * std::sin(u * kPi) * (1.0f - fr_ray) * h_scale, 0.0f};
          sp.push_back(p);
        }
        emit_muscle_fascicle_tube(
            extr, sp, 0.0022f * h_scale, 0.0016f * h_scale, 6,
            m_mus, j_mand, j_cerv, 1.0f - 0.55f * fr_ray, 0.42f, true);
      }
    }
    ++res.muscles_built;

    // 3B. M. hyoglossus (L & R, 4-strip quadrilateral sheet ascending from live Hyoid greater cornu -> lateral tongue!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 cornu = (si == 0) ? hy_l : hy_r;
      for (int bi = 0; bi < 4; ++bi) {
        const float fb = static_cast<float>(bi) / 3.0f;
        const V3 orig = hy_body * (1.0f - fb) + cornu * fb + V3{side * 0.0045f * (1.0f - fb) * h_scale, 0.002f * h_scale, 0.0f};
        if (si == 0 && bi == 0) res.hyoglossus_anchor_err_mm = len3(orig - hy_body) * 1000.0f;
        const float s_dst = 0.36f + 0.38f * fb;
        const auto tf = field.eval_frame_with_basis(s_dst);
        const V3 dst = tf.ctr + tf.lat * (side * tf.rx * 0.72f) - tf.up * (tf.ry_bot * 0.15f);
        std::vector<V3> sp;
        for (int k = 0; k <= 5; ++k) {
          const float u = static_cast<float>(k) / 5.0f;
          sp.push_back(orig * (1.0f - u) + dst * u + V3{side * 0.0020f * std::sin(u * kPi) * h_scale, 0.0f, 0.0f});
        }
        emit_muscle_fascicle_tube(
            extr, sp, 0.0020f * h_scale, 0.0013f * h_scale, 6,
            m_mus, j_cerv, j_mand, 0.55f, 0.45f, true);
      }
    }
    ++res.muscles_built;

    // 3C. M. styloglossus (L & R, graceful curved retractor/elevator from temporal styloid process -> lateral tongue!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 orig = (si == 0) ? sty_l : sty_r;
      const auto tf_mid = field.eval_frame_with_basis(0.56f);
      const auto tf_ant = field.eval_frame_with_basis(0.28f);
      const V3 p1 = tf_mid.ctr + tf_mid.lat * (side * tf_mid.rx * 0.85f) + tf_mid.up * (tf_mid.ry_top * 0.10f);
      const V3 p2 = tf_ant.ctr + tf_ant.lat * (side * tf_ant.rx * 0.76f) - tf_ant.up * (tf_ant.ry_bot * 0.10f);
      std::vector<V3> sp;
      for (int k = 0; k <= 8; ++k) {
        const float u = static_cast<float>(k) / 8.0f;
        const float om = 1.0f - u;
        sp.push_back(orig * (om * om) + p1 * (2.0f * om * u) + p2 * (u * u));
      }
      emit_muscle_fascicle_tube(
          extr, sp, 0.0024f * h_scale, 0.0017f * h_scale, 8,
          m_mus, j_cran, j_mand, 0.55f, 0.36f, true);
    }
    ++res.muscles_built;

    // 3D. M. palatoglossus (L & R, anterior faucial pillar muscular arch descending from soft palate -> posterolateral tongue!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 pal_top{side * 0.011f * h_scale, lm.hard_palate_y - 0.004f * h_scale, lm.upper_arch_ctr[2] - 0.015f * h_scale};
      const auto tf_pg = field.eval_frame_with_basis(0.62f);
      const V3 dst = tf_pg.ctr + tf_pg.lat * (side * tf_pg.rx * 0.84f);
      const V3 ctrl{side * 0.025f * h_scale, 0.5f * (pal_top.y + dst.y) + 0.003f * h_scale, 0.5f * (pal_top.z + dst.z)};
      std::vector<V3> sp;
      for (int k = 0; k <= 7; ++k) {
        const float u = static_cast<float>(k) / 7.0f;
        const float om = 1.0f - u;
        sp.push_back(pal_top * (om * om) + ctrl * (2.0f * om * u) + dst * (u * u));
      }
      emit_muscle_fascicle_tube(
          extr, sp, 0.0018f * h_scale, 0.0014f * h_scale, 6,
          m_mus, j_cran, j_mand, 0.65f, 0.42f, false);
    }
    ++res.muscles_built;

    // 3E. M. geniohyoideus (paired midline floor rope: inferior mental spine -> live Hyoid body!)
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      const V3 orig = gt_live + V3{side * 0.0034f * h_scale, -0.0032f * h_scale, -0.0010f * h_scale};
      const V3 dst  = hy_body + V3{side * 0.0046f * h_scale, -0.0012f * h_scale,  0.0015f * h_scale};
      std::vector<V3> sp;
      for (int k = 0; k <= 5; ++k) {
        const float u = static_cast<float>(k) / 5.0f;
        sp.push_back(orig * (1.0f - u) + dst * u);
      }
      emit_muscle_fascicle_tube(
          extr, sp, 0.0034f * h_scale, 0.0024f * h_scale, 8,
          m_mus, j_mand, j_cerv, 0.60f, 0.55f, true);
    }
    ++res.muscles_built;

    // 3F. M. mylohyoideus (Oral Diaphragm Hammock spanning L/R mandibular mylohyoid lines to midline raphe & hyoid!)
    for (int mi = 0; mi < 6; ++mi) {
      const float fm = static_cast<float>(mi) / 5.0f;
      const V3 mid_pt = (gt_live + V3{0.0f, -0.0065f * h_scale, -0.004f * h_scale}) * (1.0f - fm) +
                        (hy_body + V3{0.0f, -0.0030f * h_scale,  0.001f * h_scale}) * fm;
      for (int si = 0; si < 2; ++si) {
        const float side = (si == 0) ? 1.0f : -1.0f;
        V3 mand_rim{
            side * (0.014f + 0.024f * fm) * h_scale,
            lm.lower_arch_ctr[1] - (0.018f + 0.004f * fm) * h_scale,
            lm.lower_arch_ctr[2] + lm.lower_arch_rz * (0.68f - 1.18f * fm),
        };
        if (jaw_rot > 1e-4f) mand_rim = rotate_around_x(mand_rim, to_v3(lm.tmj_pivot), jaw_rot);
        std::vector<V3> sp;
        for (int k = 0; k <= 4; ++k) {
          const float u = static_cast<float>(k) / 4.0f;
          sp.push_back(mid_pt * (1.0f - u) + mand_rim * u + V3{0.0f, -0.0022f * std::sin(u * kPi) * h_scale, 0.0f});
        }
        emit_muscle_fascicle_tube(
            extr, sp, 0.0028f * h_scale, 0.0013f * h_scale, 6,
            m_mus, j_mand, j_cerv, 0.65f, 0.55f, false);
      }
    }
    ++res.muscles_built;

    res.total_vertices_added += extr.positions.size() / 3u;
    res.total_triangles_added += extr.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(extr));
  }

  // ============================================================================================
  // 4. `Oral_PalateGingivaUvula` — Scalloped Gingiva, Hard Palate w/ 3D Rugae, Soft Palate,
  //    Uvula, Tonsillar Arches, Sublingual Floor & Lobulated Sublingual Salivary Glands!
  // ============================================================================================
  if (opt.include_palate_gingiva_uvula) {
    ProceduralBoneMesh pal{};
    pal.fma_id = "FMA54549";
    pal.name = "Oral_PalateGingivaUvula";
    pal.material = BoneMaterialKind::OralPalateGingiva;
    pal.hounsfield_units = 44.0f;

    // 4A. Maxillary & Mandibular Attached Gingiva Collars w/ Scalloped Interdental Papillae (32 teeth!)
    auto emit_gingiva_collar = [&](bool is_upper) {
      constexpr int kU = 36, kV = 10;
      const uint8_t jid = is_upper ? j_cran : j_mand;
      const V3 ac = is_upper ? to_v3(lm.upper_arch_ctr) : to_v3(lm.lower_arch_ctr);
      const float rx = is_upper ? lm.upper_arch_rx : lm.lower_arch_rx;
      const float rz = is_upper ? lm.upper_arch_rz : lm.lower_arch_rz;
      const float tube_r = (is_upper ? 0.0052f : 0.0046f) * h_scale;
      const uint32_t vb = static_cast<uint32_t>(pal.positions.size() / 3u);
      const size_t ib = pal.indices.size();

      for (int iu = 0; iu <= kU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kU);
        const float ang = -0.74f * kPi + u * 1.48f * kPi;
        const float sa = std::sin(ang), ca = std::cos(ang);
        // 16 scalloped interdental gingival festoons along the dental arch!
        const float scallop = std::sin(u * 16.0f * 2.0f * kPi) * 0.00085f * h_scale;
        V3 c{ac.x + sa * rx, ac.y + (is_upper ? (0.0022f * h_scale - scallop) : (-0.0020f * h_scale + scallop)), ac.z + ca * rz};
        const V3 rad = norm3({sa, 0.0f, ca});
        const V3 tang = norm3({ca, 0.0f, -sa});
        for (int iv = 0; iv < kV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const V3 n = norm3(rad * std::cos(ph) + V3{0.0f, std::sin(ph), 0.0f});
          V3 p = c + n * tube_r;
          if (!is_upper && jaw_rot > 1e-4f) p = rotate_around_x(p, to_v3(lm.tmj_pivot), jaw_rot);
          const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(172 + 52.0f * std::max(0.0f, ca)), 130, 232));
          push_oral_vert(pal, p, n, m_pal, ao, jid, jid, 1.0f, tang, u, static_cast<float>(iv) / static_cast<float>(kV));
        }
      }
      for (int iu = 0; iu < kU; ++iu) {
        for (int iv = 0; iv < kV; ++iv) {
          const uint32_t a0 = vb + static_cast<uint32_t>(iu * kV + iv);
          const uint32_t a1 = vb + static_cast<uint32_t>(iu * kV + (iv + 1) % kV);
          const uint32_t b0 = vb + static_cast<uint32_t>((iu + 1) * kV + iv);
          const uint32_t b1 = vb + static_cast<uint32_t>((iu + 1) * kV + (iv + 1) % kV);
          push_tri(pal, a0, b0, b1); push_tri(pal, a0, b1, a1);
        }
      }
      recompute_smooth_normals(pal, vb, ib);
    };
    emit_gingiva_collar(true);
    emit_gingiva_collar(false);

    // 4B. Vaulted Hard Palate (`Palatum durum`) w/ 5 Pairs of 3D `Rugae palatinae` + Soft Palate (`Velum palatinum`)!
    {
      constexpr int kPX = 24, kPZ = 26;
      const uint32_t pv0 = static_cast<uint32_t>(pal.positions.size() / 3u);
      const size_t pi0 = pal.indices.size();
      const V3 ac = to_v3(lm.upper_arch_ctr);
      const float z_front = ac.z + lm.upper_arch_rz - 0.002f * h_scale;
      const float z_back  = ac.z - 0.030f * h_scale;  // Posterior soft-palate edge above uvula!
      res.palatine_rugae_pairs = 5u;

      for (int iz = 0; iz <= kPZ; ++iz) {
        const float vz = static_cast<float>(iz) / static_cast<float>(kPZ);  // 0 anterior behind incisors -> 1 posterior soft palate
        const float pz = z_front + (z_back - z_front) * vz;
        // Parabolic maxillary width profile tapering toward anterior incisive papilla
        const float w_half = lm.upper_arch_rx * (0.28f + 0.72f * std::sin(std::pow(std::min(1.0f, vz * 1.25f), 0.70f) * 0.5f * kPi));
        // Soft palate curves gently downward posteriorly (`vz > 0.65`)
        const float soft_drop = smoothstep01(0.62f, 1.0f, vz) * 0.0155f * h_scale;
        for (int ix = 0; ix <= kPX; ++ix) {
          const float ux = static_cast<float>(ix) / static_cast<float>(kPX) * 2.0f - 1.0f;  // [-1..+1]
          const float px = ac.x + ux * w_half;
          const float vault = (1.0f - ux * ux) * 0.0125f * h_scale;
          float py = ac.y + 0.002f * h_scale + vault - soft_drop;

          // Sculpt 5 pairs of authentic curved transverse `Rugae palatinae` + central palatine raphe on anterior hard palate!
          if (vz > 0.07f && vz < 0.50f) {
            const float ruga_env = smoothstep01(0.07f, 0.14f, vz) * (1.0f - smoothstep01(0.42f, 0.50f, vz)) *
                                   smoothstep01(0.08f, 0.25f, std::fabs(ux)) * (1.0f - smoothstep01(0.75f, 0.94f, std::fabs(ux)));
            const float ruga_ph = (vz - 0.07f) / 0.43f * 5.0f * 2.0f * kPi - std::fabs(ux) * 1.15f;
            py -= (0.5f + 0.5f * std::sin(ruga_ph)) * 0.00095f * ruga_env * h_scale;
          }
          // Anterior median incisive papilla bead (`vz ~ 0.08, ux ~ 0`) + median palatine raphe ridge
          const float inc_pap = std::exp(-std::pow((vz - 0.09f) / 0.045f, 2.0f)) * std::exp(-std::pow(ux / 0.14f, 2.0f));
          const float raphe   = std::exp(-std::pow(ux / 0.06f, 2.0f)) * (1.0f - smoothstep01(0.55f, 0.72f, vz));
          py -= (0.0011f * inc_pap + 0.00045f * raphe) * h_scale;

          const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(192 - 48.0f * vz), 125, 224));
          // Normals point INFERIORLY into the oral cavity (-Y)!
          push_oral_vert(pal, {px, py, pz}, {0.0f, -1.0f, 0.0f}, m_pal, ao, j_cran, j_cran, 1.0f,
                         {0.0f, 0.0f, -1.0f}, 0.5f + 0.5f * ux, vz);
        }
      }
      const int row = kPX + 1;
      for (int iz = 0; iz < kPZ; ++iz) {
        for (int ix = 0; ix < kPX; ++ix) {
          const uint32_t a0 = pv0 + static_cast<uint32_t>(iz * row + ix);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = a0 + static_cast<uint32_t>(row);
          const uint32_t b1 = b0 + 1u;
          // Downward-facing cavity ceiling winding
          push_tri(pal, a0, a1, b1); push_tri(pal, a0, b1, b0);
        }
      }
      recompute_smooth_normals(pal, pv0, pi0);

      // 4C. Sculpted Teardrop `Uvula palatina` hanging cleanly from the posterior soft palate midline!
      const V3 uv_top{ac.x, ac.y + 0.0145f * h_scale - 0.0155f * h_scale, z_back};
      const V3 uv_tip{ac.x, uv_top.y - 0.0115f * h_scale, z_back - 0.0022f * h_scale};
      std::vector<V3> uv_sp;
      for (int k = 0; k <= 7; ++k) {
        const float u = static_cast<float>(k) / 7.0f;
        uv_sp.push_back(uv_top * (1.0f - u) + uv_tip * u + V3{0.0f, 0.0f, 0.0014f * std::sin(u * kPi) * h_scale});
      }
      emit_muscle_fascicle_tube(pal, uv_sp, 0.0034f * h_scale, 0.0030f * h_scale, 10, m_pal, j_cran, j_cran, 1.0f, 0.52f, false);

      // 4D. Bilateral Faucial Tonsillar Pillar Arches (`Arcus palatoglossus` & `Arcus palatopharyngeus`)!
      for (int si = 0; si < 2; ++si) {
        const float side = (si == 0) ? 1.0f : -1.0f;
        for (int arch = 0; arch < 2; ++arch) {
          const float z_off = (arch == 0) ? 0.0025f : -0.0055f;
          std::vector<V3> arc_sp;
          for (int k = 0; k <= 8; ++k) {
            const float u = static_cast<float>(k) / 8.0f;
            const float ax = side * (0.0032f + 0.0185f * std::sin(u * 0.5f * kPi)) * h_scale;
            const float ay = uv_top.y + (0.0015f - 0.032f * std::pow(u, 1.25f)) * h_scale;
            const float az = z_back + (z_off + (arch == 0 ? 0.0045f * u : -0.0035f * u)) * h_scale;
            arc_sp.push_back({ac.x + ax, ay, az});
          }
          emit_muscle_fascicle_tube(pal, arc_sp, 0.0026f * h_scale, 0.0021f * h_scale, 8, m_pal, j_cran, j_cerv, 0.72f, 0.45f, false);
        }
      }
    }

    // 4E. Sublingual Oral Floor, `Carunculae sublinguales` (Wharton Duct Openings) & Lobulated Sublingual Salivary Glands!
    for (int si = 0; si < 2; ++si) {
      const float side = (si == 0) ? 1.0f : -1.0f;
      // Sublingual caruncle bead flanking lingual frenulum base
      V3 car_p{side * 0.0036f * h_scale, lm.lower_arch_ctr[1] - 0.0082f * h_scale, z_lo_front - 0.0095f * h_scale};
      if (jaw_rot > 1e-4f) car_p = rotate_around_x(car_p, to_v3(lm.tmj_pivot), jaw_rot);
      emit_papilla_dome(pal, car_p, {0.0f, 1.0f, 0.2f}, {0.0f, 0.0f, -1.0f},
                        0.0015f * h_scale, 0.0011f * h_scale, false, m_vent, 228u, j_mand, j_mand, 1.0f, 0.5f, 0.12f);

      // Almond-shaped lobulated Sublingual Salivary Gland (`Glandula sublingualis`, SalivaryGlandParenchyma 204!)
      std::vector<V3> gl_sp;
      for (int k = 0; k <= 6; ++k) {
        const float u = static_cast<float>(k) / 6.0f;
        V3 gp{
            side * (0.0075f + 0.0115f * u) * h_scale,
            lm.lower_arch_ctr[1] - (0.0125f + 0.0025f * u) * h_scale,
            z_lo_front - (0.011f + 0.024f * u) * h_scale,
        };
        if (jaw_rot > 1e-4f) gp = rotate_around_x(gp, to_v3(lm.tmj_pivot), jaw_rot);
        gl_sp.push_back(gp);
      }
      emit_muscle_fascicle_tube(pal, gl_sp, 0.0044f * h_scale, 0.0032f * h_scale, 8, m_sal, j_mand, j_mand, 1.0f, 0.35f, false);
    }

    res.total_vertices_added += pal.positions.size() / 3u;
    res.total_triangles_added += pal.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(pal));
  }

  return res;
}

OralTongueAuditReport audit_oral_tongue_anatomy(const ProceduralSkeleton& skel) {
  OralTongueAuditReport rep{};
  const ProceduralBoneMesh* tongue = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name.rfind("Oral_", 0) != 0 || p.positions.empty()) continue;
    ++rep.oral_layer_count;
    rep.total_vertices += p.positions.size() / 3u;
    rep.total_triangles += p.indices.size() / 3u;
    for (float c : p.positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (float c : p.normals) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    if (p.name == "Oral_TongueBody") {
      tongue = &p;
      // Check presence of dorsal + ventral mucosa materials (frenulum + plicae) & elevated papilla count
      bool has_dors = false, has_vent = false;
      for (uint8_t m : p.vertex_material) {
        if (m == static_cast<uint8_t>(BoneMaterialKind::TongueDorsumMucosa)) has_dors = true;
        if (m == static_cast<uint8_t>(BoneMaterialKind::TongueVentralMucosa)) has_vent = true;
      }
      rep.has_papillae_relief = has_dors && (p.indices.size() / 3u > 6500u);
      rep.has_frenulum = has_vent;
    } else if (p.name == "Oral_TongueIntrinsicMuscles") {
      rep.has_intrinsic_muscles = (p.indices.size() / 3u > 1200u);
    } else if (p.name == "Oral_TongueExtrinsicMuscles") {
      rep.has_extrinsic_muscles = (p.indices.size() / 3u > 1200u);
    } else if (p.name == "Oral_PalateGingivaUvula") {
      rep.has_uvula = (p.indices.size() / 3u > 1200u);
    }
  }
  if (tongue && tongue->indices.size() >= 3u) {
    // Compute signed volume of the closed 48x64 body shell (first 6144 tris = 48*64*2 + 64 + 64 = 6144)
    const size_t body_idx_cnt = std::min(tongue->indices.size(), static_cast<size_t>((48 * 64 * 2) * 3));
    rep.tongue_volume_cm3 = compute_mesh_volume_cm3(*tongue, 0u, body_idx_cnt);
  }
  rep.valid = (rep.oral_layer_count >= 1u && rep.total_vertices > 2000u &&
               rep.total_triangles > 3000u && rep.non_finite_verts == 0u &&
               rep.has_papillae_relief && rep.has_frenulum);
  return rep;
}

}  // namespace bs::anatomy
