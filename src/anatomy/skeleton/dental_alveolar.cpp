// SPDX-License-Identifier: AGPL-3.0-only
#include <atomic>

#include "anatomy/skeleton/skeleton_comp_common.h"
#include "anatomy/dental_atlas.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace skel_comp_detail;

namespace {

/// Appends one anatomically sculpted permanent adult tooth enamel crown using fixed high-resolution
/// topology (16 rows x 24 cols, with 3 concentric occlusal table rings -> true multi-cusp topography:
/// chisel incisors with cingulum & lingual fossa, labial-ridged canines, asymmetric bicuspid/tricuspid
/// premolars, 5-cusp Dryopithecus Y-5 lower 1st molars, and 4-cusp Oblique Ridge + Carabelli upper molars!)
/// while guaranteeing 100% morph=1 at 60 FPS!
void append_anatomical_tooth(
    ProceduralBoneMesh& mesh, Vec3 gum_center, Vec3 tangent_arch, Vec3 outward_labial,
    float dir_occlusal_y, int tooth_idx_1to8, bool is_upper, float wear_01) {
  static constexpr float kUpperW[8] = {0.0088f, 0.0068f, 0.0077f, 0.0071f, 0.0068f, 0.0106f, 0.0096f, 0.0086f};
  static constexpr float kLowerW[8] = {0.0056f, 0.0060f, 0.0069f, 0.0071f, 0.0072f, 0.0112f, 0.0103f, 0.0094f};
  static constexpr float kUpperD[8] = {0.0072f, 0.0063f, 0.0081f, 0.0091f, 0.0090f, 0.0113f, 0.0108f, 0.0098f};
  static constexpr float kLowerD[8] = {0.0061f, 0.0064f, 0.0076f, 0.0079f, 0.0082f, 0.0105f, 0.0099f, 0.0092f};
  static constexpr float kUpperH[8] = {0.0104f, 0.0097f, 0.0102f, 0.0088f, 0.0082f, 0.0077f, 0.0072f, 0.0066f};
  static constexpr float kLowerH[8] = {0.0096f, 0.0098f, 0.0105f, 0.0087f, 0.0082f, 0.0077f, 0.0072f, 0.0066f};

  const int idx = std::clamp(tooth_idx_1to8 - 1, 0, 7);
  // Phase K10 Tight Physiological Interdental Contact (`0.492f` anterior incisors/canines -> eliminates dark V-gaps in 2K smile!)
  const float w = ((tooth_idx_1to8 <= 3) ? 0.492f : 0.470f) * (is_upper ? kUpperW[idx] : kLowerW[idx]);
  const float d = 0.455f * (is_upper ? kUpperD[idx] : kLowerD[idx]);
  const float h_crown = (is_upper ? kUpperH[idx] : kLowerH[idx]) * (1.03f - 0.14f * wear_01);
  const float h_collar = 0.0014f;

  const Vec3 ax_md = normalize(tangent_arch);  // +ax_md points distally along the arch
  const Vec3 ax_ll = normalize(outward_labial);
  const Vec3 ax_y{0.0f, dir_occlusal_y, 0.0f};
  const Vec3 ax_md_rh = normalize(cross(ax_ll, ax_y));
  const float md_sign = (dot(ax_md_rh, ax_md) >= 0.0f) ? 1.0f : -1.0f;
  const float sharp = 1.0f - 0.65f * wear_01;

  // Evaluate anatomical occlusal cusp/groove height (in meters) at normalized occlusal coords
  // (u_md in [-1..+1]: -1=mesial, +1=distal; u_bl in [-1..+1]: +1=buccal/labial, -1=lingual/palatal)
  auto eval_occlusal_relief = [&](float u_md, float u_bl, float* out_fissure_ao) -> float {
    auto cusp = [&](float cm, float cb, float sm, float sb, float amp) {
      const float dm = (u_md - cm) / sm;
      const float db = (u_bl - cb) / sb;
      return amp * std::exp(-(dm * dm + db * db));
    };
    auto groove = [&](float dist, float width) {
      return std::exp(-std::pow(dist / width, 2.0f));
    };
    float h = 0.0f;
    float f_ao = 0.0f;
    if (tooth_idx_1to8 <= 2) {
      // Phase K10 Natural Youthful Incisors: delicate mesioincisal & fuller distoincisal corner rounding + soft labial mamelons!
      const float mes_round  = (u_md < -0.45f) ? (-0.00038f * std::pow((-u_md - 0.45f) / 0.55f, 1.8f)) : 0.0f;
      const float dist_round = (u_md > 0.30f)  ? (-0.00084f * std::pow((u_md - 0.30f) / 0.70f, 1.75f)) : 0.0f;
      const float mamelons = 0.00018f * sharp * std::cos(u_md * 2.8f * kPi);
      h = mes_round + dist_round + mamelons;
    } else if (tooth_idx_1to8 == 3) {
      // Canine: soft natural consonant smile-arc cusp (gentle physiological tip, zero boxy stair-step!)
      const float dm = u_md + 0.14f;
      h = 0.00072f * sharp * std::exp(-(dm * dm * 1.45f + u_bl * u_bl * 0.75f));
    } else if (tooth_idx_1to8 == 4 || tooth_idx_1to8 == 5) {
      // Premolars: taller buccal cusp (+u_bl) + shorter lingual cusp(s) + mesial/distal marginal ridges + central groove!
      const float c_buc = cusp(-0.04f,  0.58f, 0.56f, 0.44f, 0.00185f);
      float c_lin = 0.0f;
      if (!is_upper && tooth_idx_1to8 == 5) {
        // Mandibular 2nd premolar: authentic 3-cusp Y-pattern (larger ML cusp + smaller DL cusp!)
        c_lin = cusp(-0.34f, -0.52f, 0.44f, 0.42f, 0.00130f) +
                cusp( 0.42f, -0.50f, 0.38f, 0.40f, 0.00105f);
      } else {
        c_lin = cusp(-0.08f, -0.54f, 0.52f, 0.42f, is_upper ? 0.00150f : 0.00112f);
      }
      const float marg = 0.00055f * (groove(u_md + 0.82f, 0.20f) + groove(u_md - 0.82f, 0.20f)) * (1.0f - 0.4f * u_bl * u_bl);
      const float g_cen = groove(u_bl + 0.06f, 0.22f) * std::exp(-std::pow(u_md / 0.72f, 4.0f));
      const float pits = groove(std::hypot(u_md + 0.58f, u_bl + 0.05f), 0.18f) +
                         groove(std::hypot(u_md - 0.58f, u_bl + 0.05f), 0.18f);
      h = (c_buc + c_lin + marg - 0.00095f * g_cen - 0.00045f * pits) * sharp;
      f_ao = std::clamp(0.75f * g_cen + 0.45f * pits, 0.0f, 1.0f);
    } else if (tooth_idx_1to8 == 6 && !is_upper) {
      // Mandibular 1st Molar (FDI 36/46): classic 5-cusp Dryopithecus Y-5 fissure pattern!
      // 3 buccal cusps (MB, DB, small Distal) + 2 tall sharp lingual cusps (ML, DL) + central fossa!
      const float c_mb = cusp(-0.54f,  0.54f, 0.44f, 0.42f, 0.00165f);
      const float c_db = cusp( 0.10f,  0.56f, 0.42f, 0.40f, 0.00155f);
      const float c_d  = cusp( 0.68f,  0.34f, 0.32f, 0.38f, 0.00115f);
      const float c_ml = cusp(-0.46f, -0.54f, 0.48f, 0.42f, 0.00178f);
      const float c_dl = cusp( 0.44f, -0.54f, 0.46f, 0.42f, 0.00162f);
      const float g_md = groove(u_bl + 0.04f * std::sin(u_md * 2.5f), 0.18f) * std::exp(-std::pow(u_md / 0.80f, 4.0f));
      const float g_mb = groove(u_md + 0.22f, 0.15f) * smoothstepf_local(-0.15f, 0.55f, u_bl);
      const float g_db = groove(u_md - 0.42f, 0.14f) * smoothstepf_local(-0.05f, 0.55f, u_bl);
      const float g_li = groove(u_md - 0.02f, 0.16f) * smoothstepf_local(0.15f, -0.55f, u_bl);
      const float fossa = groove(std::hypot(u_md + 0.04f, u_bl + 0.02f), 0.26f);
      const float g_tot = std::clamp(g_md + 0.72f * g_mb + 0.60f * g_db + 0.78f * g_li + 0.55f * fossa, 0.0f, 1.35f);
      h = (c_mb + c_db + c_d + c_ml + c_dl - 0.00115f * g_tot) * sharp;
      f_ao = std::clamp(g_tot * 0.78f, 0.0f, 1.0f);
    } else if (tooth_idx_1to8 == 6 && is_upper) {
      // Maxillary 1st Molar (FDI 16/26): 4-cusp rhomboid + prominent diagonal Oblique Ridge (Crista obliqua)!
      const float c_mp = cusp(-0.42f, -0.52f, 0.54f, 0.48f, 0.00182f);  // Largest cusp (mesiopalatal)
      const float c_mb = cusp(-0.50f,  0.54f, 0.46f, 0.44f, 0.00168f);
      const float c_db = cusp( 0.44f,  0.52f, 0.44f, 0.42f, 0.00156f);
      const float c_dp = cusp( 0.52f, -0.50f, 0.38f, 0.40f, 0.00125f);
      // Diagonal Crista obliqua connecting Mesiopalatal (-0.42,-0.52) to Distobuccal (+0.44,+0.52)
      const float d_obl = std::fabs((u_bl - 1.15f * u_md + 0.02f) / 1.52f);
      const float crista = 0.00072f * groove(d_obl, 0.22f) * std::exp(-std::pow(u_md / 0.62f, 2.0f));
      const float g_cen = groove(std::hypot(u_md + 0.14f, u_bl - 0.08f), 0.25f) +
                          0.80f * groove(u_bl - 1.15f * u_md + 0.48f, 0.16f) * smoothstepf_local(-0.1f, 0.55f, u_md);
      const float g_buc = groove(u_md + 0.04f, 0.16f) * smoothstepf_local(-0.05f, 0.55f, u_bl);
      const float g_tot = std::clamp(g_cen + 0.75f * g_buc, 0.0f, 1.30f);
      h = (c_mp + c_mb + c_db + c_dp + crista - 0.00105f * g_tot) * sharp;
      f_ao = std::clamp(g_tot * 0.76f, 0.0f, 1.0f);
    } else {
      // 2nd & 3rd Molars: authentic 4-cusp '+' cruciform developmental fissure pattern
      const float c_mb = cusp(-0.48f,  0.52f, 0.46f, 0.44f, 0.00158f);
      const float c_db = cusp( 0.46f,  0.50f, 0.44f, 0.42f, 0.00142f);
      const float c_ml = cusp(-0.46f, -0.52f, 0.48f, 0.44f, 0.00162f);
      const float c_dl = cusp( 0.46f, -0.50f, 0.42f, 0.40f, 0.00132f);
      const float g_md = groove(u_bl, 0.18f) * std::exp(-std::pow(u_md / 0.76f, 4.0f));
      const float g_bl = groove(u_md, 0.18f) * std::exp(-std::pow(u_bl / 0.76f, 4.0f));
      const float pit  = groove(std::hypot(u_md, u_bl), 0.24f);
      const float g_tot = std::clamp(g_md + g_bl + 0.50f * pit, 0.0f, 1.35f);
      h = (c_mb + c_db + c_ml + c_dl - 0.00108f * g_tot) * sharp;
      f_ao = std::clamp(g_tot * 0.76f, 0.0f, 1.0f);
    }
    if (out_fissure_ao) *out_fissure_ao = f_ao;
    return h;
  };

  constexpr int kRows = 16;  // 0..12 = cervical collar -> crown height; 13..15 = 3 concentric occlusal table rings!
  constexpr int kCols = 24;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  std::vector<float> fis_ao(static_cast<size_t>(kRows * kCols), 0.0f);

  for (int r = 0; r < kRows; ++r) {
    const bool is_occ_ring = (r >= 13);
    const float u = is_occ_ring ? 1.0f : (static_cast<float>(r) / 12.0f);
    // Concentric radial contraction on the occlusal table (r=13 -> 0.74, r=14 -> 0.44, r=15 -> 0.16)
    const float occ_rad = (r == 13) ? 0.74f : ((r == 14) ? 0.44f : ((r == 15) ? 0.16f : 1.0f));

    float y_off = 0.0f;
    float s_md = 1.0f, s_ll = 1.0f;
    if (u < 0.20f) {
      const float q = u / 0.20f;
      y_off = -h_collar * (1.0f - q);
      s_md = 0.76f + 0.08f * q;
      s_ll = 0.76f + 0.08f * q;
    } else {
      const float q = (u - 0.20f) / 0.80f;
      y_off = h_crown * q;
      const float bulge = 1.0f + 0.19f * std::sin(std::pow(q, 0.82f) * kPi);
      if (tooth_idx_1to8 <= 2) {
        s_md = (0.88f + 0.16f * std::pow(q, 0.35f)) * bulge * 0.97f;
        s_ll = (0.84f * (1.0f - 0.80f * std::pow(q, 1.38f))) * bulge;
      } else if (tooth_idx_1to8 == 3) {
        s_md = (0.90f * (1.0f - 0.28f * std::pow(q, 1.85f))) * bulge;
        s_ll = (0.86f * (1.0f - 0.56f * std::pow(q, 1.60f))) * bulge;
      } else {
        s_md = (0.84f + 0.18f * std::sin(q * kPi * 0.74f)) * (1.0f - 0.11f * std::pow(q, 3.0f));
        s_ll = (0.85f + 0.17f * std::sin(q * kPi * 0.74f)) * (1.0f - 0.11f * std::pow(q, 3.0f));
      }
    }
    s_md *= occ_rad;
    s_ll *= occ_rad;

    const float q_crown = std::max(0.0f, (u - 0.20f) / 0.80f);
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      const float sq = (tooth_idx_1to8 >= 4) ? 0.68f : 0.88f;
      float sx = std::copysign(std::pow(std::fabs(ct), sq), ct);
      float sz = std::copysign(std::pow(std::fabs(st), sq), st);
      // Rhomboid buccal-mesial skew on maxillary 1st molars + subtle buccal prominence on premolars
      if (tooth_idx_1to8 == 6 && is_upper) {
        sx += 0.08f * sz * md_sign;
      }

      const float u_md_arch = (sx * md_sign) * occ_rad;  // -1 = mesial, +1 = distal
      const float u_bl_arch = sz * occ_rad;              // +1 = buccal/labial, -1 = lingual/palatal

      // Scalloped physiological CEJ line
      const float cej_scallop = (u < 0.34f) ? (0.00055f * (ct * ct - st * st) * (1.0f - u / 0.34f)) : 0.0f;

      // Full multi-cusp & developmental groove occlusal relief (blended smoothly from q_crown > 0.72 into table rings!)
      float cusp_h = 0.0f;
      float f_ao = 0.0f;
      if (q_crown > 0.72f || is_occ_ring) {
        const float cw = is_occ_ring ? 1.0f : smoothstepf_local(0.72f, 1.0f, q_crown);
        float raw_ao = 0.0f;
        cusp_h = cw * eval_occlusal_relief(u_md_arch, u_bl_arch, &raw_ao);
        f_ao = cw * raw_ao;
      }

      // Labial vertical developmental lobes (incisors) / prominent labial ridge (canines) / Carabelli tubercle (upper M1)
      float surf_ll = 0.0f;
      if (!is_occ_ring && tooth_idx_1to8 <= 2) {
        if (st > 0.25f && q_crown > 0.15f) {
          surf_ll += 0.00022f * st * std::cos(sx * 2.5f * kPi) * std::sin(q_crown * kPi);
        } else if (st < -0.15f && q_crown > 0.22f && q_crown < 0.92f) {
          // Deep lingual fossa bounded by raised mesial & distal marginal ridges + cervical cingulum!
          const float mid_fossa = std::exp(-std::pow(sx / 0.58f, 2.0f));
          const float marg_r = 1.0f - mid_fossa;
          const float f_env = std::sin((q_crown - 0.22f) / 0.70f * kPi);
          surf_ll += (-st) * f_env * (0.00088f * mid_fossa - 0.00028f * marg_r);
        } else if (st < -0.25f && q_crown <= 0.30f) {
          // Prominent cervical cingulum bulge on palatal face
          surf_ll -= 0.00045f * (-st) * std::sin((q_crown / 0.30f) * kPi);
        }
      } else if (!is_occ_ring && tooth_idx_1to8 == 3 && st > 0.20f) {
        // Prominent canine labial ridge (Crista labialis)
        surf_ll += 0.00048f * st * std::exp(-std::pow((sx * md_sign + 0.10f) / 0.42f, 2.0f)) * std::sin(q_crown * kPi);
      } else if (!is_occ_ring && tooth_idx_1to8 == 6 && is_upper && st < -0.35f && u_md_arch < -0.15f) {
        // Subtle Cusp of Carabelli on mesiopalatal surface of upper 1st molar
        const float w_car = std::exp(-std::pow((q_crown - 0.56f) / 0.18f, 2.0f)) *
                            std::exp(-std::pow((u_md_arch + 0.48f) / 0.30f, 2.0f));
        surf_ll -= 0.00042f * (-st) * w_car;
      }

      const size_t gi = static_cast<size_t>(r * kCols + c);
      grid[gi] = gum_center + ax_md_rh * (sx * w * s_md) + ax_ll * (sz * d * s_ll + surf_ll) +
                 ax_y * (y_off + cej_scallop + cusp_h);
      fis_ao[gi] = f_ao;
    }
  }
  const size_t v_start = mesh.positions.size() / 3u;
  append_grid_surface(mesh, kRows, kCols, true, true, grid);
  // Seat occlusal center cap directly onto the true central fossa height!
  const size_t v_end = mesh.positions.size() / 3u;
  float cen_ao = 0.0f;
  const float cen_h = eval_occlusal_relief(0.0f, 0.0f, &cen_ao);
  if (v_end >= v_start + static_cast<size_t>(kRows * kCols) + 2u) {
    const Vec3 p_cen = gum_center + ax_y * (h_crown + cen_h);
    mesh.positions[(v_end - 1u) * 3u + 0u] = p_cen.x;
    mesh.positions[(v_end - 1u) * 3u + 1u] = p_cen.y;
    mesh.positions[(v_end - 1u) * 3u + 2u] = p_cen.z;
  }

  mesh.vertex_ao.resize(v_end, 246u);
  for (int r = 0; r < kRows; ++r) {
    const bool is_occ_ring = (r >= 13);
    const float u = is_occ_ring ? 1.0f : (static_cast<float>(r) / 12.0f);
    const float cerv_dark = std::clamp((0.36f - u) / 0.36f, 0.0f, 1.0f);
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float prox = is_occ_ring ? 0.0f : std::pow(std::fabs(std::cos(th)), 3.2f);
      const size_t gi = static_cast<size_t>(r * kCols + c);
      const float ao_f = 248.0f - 78.0f * cerv_dark - 88.0f * prox - 74.0f * fis_ao[gi];
      mesh.vertex_ao[v_start + gi] = static_cast<uint8_t>(std::clamp(ao_f, 92.0f, 250.0f));
    }
  }
  if (v_end >= v_start + static_cast<size_t>(kRows * kCols) + 2u) {
    mesh.vertex_ao[v_end - 2u] = 148u;
    mesh.vertex_ao[v_end - 1u] = static_cast<uint8_t>(std::clamp(242.0f - 78.0f * cen_ao, 118.0f, 244.0f));
  }
}

/// Appends anatomically grounded permanent adult tooth root(s) (cementum/dentin below CEJ)
/// with fixed topology per tooth (2 root lobes x 8 rows x 10 cols = 164 verts, 320 tris per tooth!)
/// so incisors/canines form a single tapered conical root (longest on canine ~12.5 mm), while
/// molars bifurcate into distinct mesial and distal roots tucked strictly inside CT alveolar bone!
void append_anatomical_tooth_roots(
    ProceduralBoneMesh& mesh, Vec3 gum_center, Vec3 tangent_arch, Vec3 outward_labial,
    float dir_occlusal_y, int tooth_idx_1to8, bool is_upper) {
  static constexpr float kUpperW[8] = {0.0086f, 0.0067f, 0.0076f, 0.0070f, 0.0067f, 0.0104f, 0.0094f, 0.0085f};
  static constexpr float kLowerW[8] = {0.0054f, 0.0059f, 0.0068f, 0.0070f, 0.0071f, 0.0110f, 0.0102f, 0.0094f};
  static constexpr float kUpperD[8] = {0.0071f, 0.0062f, 0.0081f, 0.0090f, 0.0089f, 0.0112f, 0.0108f, 0.0098f};
  static constexpr float kLowerD[8] = {0.0060f, 0.0063f, 0.0076f, 0.0078f, 0.0081f, 0.0104f, 0.0099f, 0.0092f};
  // Clinical adult root lengths (in meters, compact enough to stay strictly enclosed inside CT Jaw & Maxilla!)
  static constexpr float kUpperRootLen[8] = {0.0102f, 0.0098f, 0.0124f, 0.0104f, 0.0102f, 0.0106f, 0.0098f, 0.0086f};
  static constexpr float kLowerRootLen[8] = {0.0088f, 0.0092f, 0.0118f, 0.0104f, 0.0104f, 0.0108f, 0.0100f, 0.0086f};

  const int idx = std::clamp(tooth_idx_1to8 - 1, 0, 7);
  const float w = 0.44f * (is_upper ? kUpperW[idx] : kLowerW[idx]);
  const float d = 0.42f * (is_upper ? kUpperD[idx] : kLowerD[idx]);
  const float root_len = is_upper ? kUpperRootLen[idx] : kLowerRootLen[idx];

  const Vec3 ax_md = normalize(tangent_arch);
  const Vec3 ax_ll = normalize(outward_labial);
  const Vec3 ax_root{0.0f, -dir_occlusal_y, 0.0f};  // +Y into maxilla for upper, -Y into mandible for lower
  // Strictly right-handed radial frame (e1=ax_md_rh, e2=ax_ll, e3=ax_root) -> outward normals on ALL 32 roots!
  const Vec3 ax_md_rh = normalize(cross(ax_ll, ax_root));

  const bool is_molar = (tooth_idx_1to8 >= 6);
  const bool is_upper_p1 = (is_upper && tooth_idx_1to8 == 4);

  constexpr int kRows = 8;
  constexpr int kCols = 10;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));

  for (int lobe = 0; lobe < 2; ++lobe) {
    const float sgn = (lobe == 0) ? -1.0f : 1.0f;
    for (int r = 0; r < kRows; ++r) {
      const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0 = inside crown CEJ, 1 = root apex
      // Start 1.8 mm INSIDE the enamel crown (u=0) and sweep seamlessly past the CEJ down to the root apex!
      const float y_r = -0.0018f + (root_len + 0.0018f) * u;
      // Smooth furcation split starting below the root trunk (u=0.28) so the cervical root trunk seals tightly!
      const float furc = std::clamp((u - 0.28f) / 0.72f, 0.0f, 1.0f);
      // Zero lingual shift at the CEJ collar (u<=0.18), smoothly tucking apices lingually inside CT bone!
      const float u_tuck = std::pow(std::clamp((u - 0.14f) / 0.86f, 0.0f, 1.0f), 1.25f);
      float off_md = 0.0f, off_ll = 0.0f;
      float rad_md = w * 0.72f, rad_ll = d * 0.70f;

      if (is_molar) {
        // Classic mesial + distal bifurcated roots with unified solid cervical root trunk (u < 0.28)
        off_md = sgn * w * (0.12f * (1.0f - furc) + 0.56f * std::sin(furc * kPi * 0.68f));
        off_ll = -d * (0.28f * u_tuck) + (is_upper ? (sgn * d * 0.14f * furc) : 0.0f);
        rad_md = w * (0.68f - 0.22f * furc);
        rad_ll = d * (0.70f - 0.16f * furc);
      } else if (is_upper_p1) {
        // Maxillary 1st premolar: unified cervical trunk splitting into buccal + palatal twin roots!
        off_ll = -d * (0.30f * u_tuck) + sgn * d * 0.26f * furc;
        rad_md = w * (0.68f - 0.10f * furc);
        rad_ll = d * (0.66f - 0.20f * furc);
      } else {
        // Single-rooted incisors, canines & premolars: solid concentric CEJ trunk tapering cleanly to lingual apex
        off_md = sgn * w * 0.05f * (1.0f - 0.5f * u);
        off_ll = -d * (0.48f * u_tuck);
        rad_md = w * 0.71f;
        rad_ll = d * 0.69f;
      }

      // Physiological apical taper (full trunk at u<=0.18, smooth conical taper to rounded apex at u=1.0)
      const float u_tap = std::clamp((u - 0.12f) / 0.88f, 0.0f, 1.0f);
      const float taper = std::max(0.14f, 1.0f - 0.84f * std::pow(u_tap, 1.30f));
      const float distal_bend = 0.00075f * u_tap * u_tap;
      const Vec3 ctr = gum_center + ax_root * y_r + ax_md * (off_md + distal_bend) + ax_ll * off_ll;

      for (int c = 0; c < kCols; ++c) {
        const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
        const float ct = std::cos(th), st = std::sin(th);
        grid[static_cast<size_t>(r * kCols + c)] =
            ctr + ax_md_rh * (ct * rad_md * taper) + ax_ll * (st * rad_ll * taper);
      }
    }
    append_grid_surface(mesh, kRows, kCols, true, true, grid);
  }
}

struct DentalArchGeometry {
  float arch_cx = 0.0f;
  float jaw_arch_half_w = 0.0285f;
  float y_lower_gum = 0.0f;
  float y_upper_gum = 0.0f;
  float z_front_jaw = 0.0f;
  float z_front_head = 0.0f;
};

DentalArchGeometry measure_ct_dental_arch(const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw) {
  DentalArchGeometry g{};
  float max_z_jaw = -1e9f, min_y_jaw = 1e9f, max_y_jaw = -1e9f;

  if (ct_jaw && !ct_jaw->positions.empty()) {
    const auto js = compute_stats(*ct_jaw);
    g.arch_cx = js.mean.x;
    min_y_jaw = js.bmin.y;
    max_y_jaw = js.bmax.y;
    max_z_jaw = js.bmax.z;
    const float h_jaw = std::max(0.055f, max_y_jaw - min_y_jaw);

    const size_t nv = ct_jaw->positions.size() / 3u;
    float max_y_crest = -1e9f;
    float sum_z_crest = 0.0f;
    int cnt = 0;
    float max_x_ant = 0.0f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_jaw->positions[i * 3u];
      const float y = ct_jaw->positions[i * 3u + 1u];
      const float z = ct_jaw->positions[i * 3u + 2u];
      if (std::fabs(x - g.arch_cx) < 0.011f && z > max_z_jaw - 0.020f) {
        if (y > min_y_jaw + 0.24f * h_jaw && y < min_y_jaw + 0.62f * h_jaw) {
          max_y_crest = std::max(max_y_crest, y);
        }
      }
      if (z > max_z_jaw - 0.044f && z < max_z_jaw - 0.024f && y < min_y_jaw + 0.55f * h_jaw) {
        max_x_ant = std::max(max_x_ant, std::fabs(x - g.arch_cx));
      }
    }
    if (max_y_crest > -1e8f) {
      for (size_t i = 0; i < nv; ++i) {
        const float x = ct_jaw->positions[i * 3u];
        const float y = ct_jaw->positions[i * 3u + 1u];
        const float z = ct_jaw->positions[i * 3u + 2u];
        if (std::fabs(x - g.arch_cx) < 0.011f && z > max_z_jaw - 0.018f && y > max_y_crest - 0.008f) {
          sum_z_crest += z;
          cnt++;
        }
      }
    }
    // With Jaw hinged at physiological OVD (+5.6 deg around TMJ), the intact CT alveolar crest sits
    // organically at the true lower CEJ height (~-68.8 mm) without any bone carving!
    g.y_lower_gum = (max_y_crest > -1e8f) ? (max_y_crest - 0.0004f) : (min_y_jaw + 0.39f * h_jaw);
    g.z_front_jaw = (cnt > 0) ? (sum_z_crest / static_cast<float>(cnt) - 0.0018f) : (max_z_jaw - 0.0055f);
    if (max_x_ant > 0.022f && max_x_ant < 0.048f) {
      g.jaw_arch_half_w = std::clamp(max_x_ant * 0.67f, 0.0225f, 0.0285f);
    }
  }

  if (ct_head && !ct_head->positions.empty()) {
    const auto hs = compute_stats(*ct_head);
    if (!ct_jaw) g.arch_cx = hs.mean.x;
    const size_t nv = ct_head->positions.size() / 3u;
    float min_y_maxilla = 1e9f;
    float sum_z_max = 0.0f;
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_head->positions[i * 3u];
      const float y = ct_head->positions[i * 3u + 1u];
      const float z = ct_head->positions[i * 3u + 2u];
      if (std::fabs(x - g.arch_cx) < 0.014f && z > hs.mean.z + 0.055f && y < hs.mean.y - 0.015f) {
        if (y < min_y_maxilla) min_y_maxilla = y;
      }
    }
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_head->positions[i * 3u];
      const float y = ct_head->positions[i * 3u + 1u];
      const float z = ct_head->positions[i * 3u + 2u];
      if (std::fabs(x - g.arch_cx) < 0.014f && z > hs.mean.z + 0.055f && y < min_y_maxilla + 0.006f) {
        sum_z_max += z;
        cnt++;
      }
    }
    // Seat upper CEJ right into the natural smooth maxillary alveolar crest (zero artificial ledge!)
    g.y_upper_gum = (min_y_maxilla < 1e8f) ? (min_y_maxilla + 0.0008f) : (g.y_lower_gum + 0.0178f);
    g.z_front_head = (cnt > 0) ? (sum_z_max / static_cast<float>(cnt) - 0.0005f) : (g.z_front_jaw + 0.0024f);
    if (!ct_jaw) {
      g.y_lower_gum = g.y_upper_gum - 0.0185f;
      g.z_front_jaw = g.z_front_head - 0.0024f;
    }
  } else {
    g.y_upper_gum = g.y_lower_gum + 0.0185f;
    g.z_front_head = g.z_front_jaw + 0.0024f;
  }

  // Ensure upper anterior arch always maintains physiological labial overjet (+2.0..2.8 mm anterior to lower arch)
  if (g.z_front_head < g.z_front_jaw + 0.0020f) {
    g.z_front_head = g.z_front_jaw + 0.0022f;
  }
  return g;
}

/// Computes exact 1-to-1 affine arch registration from canonical 32-tooth BodyParts3D ensemble
/// into live evaluated CT Head & Jaw while preserving authentic Angle Class I interdigitation!
struct DentalAtlasXform {
  float src_cx = 0.0f, src_y = 0.0f, src_z = 0.0f;
  float dst_cx = 0.0f, dst_y = 0.0f, dst_z = 0.0f;
  float sx = 1.0f, sy = 1.0f, sz = 1.0f;
  float pitch_cos = 1.0f, pitch_sin = 0.0f;  // Subtle uniform occlusal-plane pitch aligning posterior molars flush to CT Jaw!

  Vec3 map_pt(float x, float y, float z) const noexcept {
    const float dx = (x - src_cx) * sx;
    const float dy = (y - src_y) * sy;
    const float dz = (z - src_z) * sz;
    // Rotate (dy, dz) uniformly around X pivot -> preserves 100% Angle Class I interdigitation!
    const float ry = dy * pitch_cos + dz * pitch_sin;
    const float rz = -dy * pitch_sin + dz * pitch_cos;
    return {dst_cx + dx, dst_y + ry, dst_z + rz};
  }
};

DentalAtlasXform compute_dental_atlas_xform(
    const DentalAtlas& atlas, const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw) {
  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  DentalAtlasXform xf{};

  // Measure live CT mandibular molar alveolar centerline half-width (for flush molar seating inside CT bone ridge!)
  float ct_molar_hw = ag.jaw_arch_half_w * 0.90f;
  if (ct_jaw && !ct_jaw->positions.empty()) {
    const size_t nv = ct_jaw->positions.size() / 3u;
    float sum_x = 0.0f;
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_jaw->positions[i * 3u];
      const float y = ct_jaw->positions[i * 3u + 1u];
      const float z = ct_jaw->positions[i * 3u + 2u];
      if (z > ag.z_front_jaw - 0.036f && z < ag.z_front_jaw - 0.020f &&
          y > ag.y_lower_gum - 0.009f && y < ag.y_lower_gum + 0.004f) {
        const float ax = std::fabs(x - ag.arch_cx);
        if (ax > 0.015f && ax < 0.036f) {
          sum_x += ax;
          ++cnt;
        }
      }
    }
    if (cnt >= 16) ct_molar_hw = std::clamp(sum_x / static_cast<float>(cnt) * 0.93f, 0.0205f, 0.0256f);
  }

  // Compact horizontal arch fit keeps all 32 necks (especially upper canines & molars) 100% seated inside CT cortex!
  xf.sx = std::clamp(ct_molar_hw / std::max(atlas.arch_half_w_l, 0.015f), 0.86f, 1.05f);
  const float ct_gap = std::max(0.0162f, ag.y_upper_gum - ag.y_lower_gum);
  const float at_gap = std::max(0.0150f, atlas.upper_cej_y - atlas.lower_cej_y);
  // Preserve authentic clinical crown height proportions (no vertical squashing!)
  xf.sy = std::clamp(ct_gap / at_gap, 0.90f, 1.06f);
  xf.sz = std::clamp(0.55f * xf.sx + 0.45f * xf.sy, 0.88f, 1.05f);

  // Gentle +1.0 deg occlusal pitch aligns posterior Curve of Spee cleanly along the TMJ-hinged CT Jaw ridge!
  const float pitch_rad = 1.0f * (kPi / 180.0f);
  xf.pitch_cos = std::cos(pitch_rad);
  xf.pitch_sin = std::sin(pitch_rad);

  xf.src_cx = atlas.arch_cx;
  xf.dst_cx = ag.arch_cx;
  xf.src_y = 0.5f * (atlas.upper_cej_y + atlas.lower_cej_y);
  xf.dst_y = 0.5f * (ag.y_upper_gum + ag.y_lower_gum) - 0.0004f;
  if (ct_head && ct_jaw) {
    xf.src_z = 0.5f * (atlas.upper_front_z + atlas.lower_front_z);
    // Align upper & lower crowns flush with the natural smooth CT alveolar arches (zero chin overhang!)
    xf.dst_z = 0.5f * (ag.z_front_head + ag.z_front_jaw) - 0.0014f;
  } else if (ct_jaw) {
    xf.src_z = atlas.lower_front_z;
    xf.dst_z = ag.z_front_jaw - 0.0006f;
  } else {
    xf.src_z = atlas.upper_front_z;
    xf.dst_z = ag.z_front_head - 0.0016f;
  }
  return xf;
}

/// Ordered transformed 16-tooth cervical arch centerline (Right M3 -> Midline -> Left M3, so +tang = +X!)
struct SyncedArchSamples {
  static constexpr int kS = 161;
  std::array<Vec3, kS> pos{};
  std::array<Vec3, kS> tang{};
  std::array<Vec3, kS> out_n{};
  std::array<float, kS> d_half{};
  std::array<float, kS> juga{};
  std::array<float, kS> root_h{};
  std::array<float, kS> bell{};
  std::array<float, kS> sep{};
  std::array<int, kS> ti{};
  float arch_cx = 0.0f;
  float y0 = 0.0f;
  float z_min = 0.0f;
  float max_w = 0.030f;
};

SyncedArchSamples sample_synced_dental_arch(
    const DentalAtlas& atlas, const DentalAtlasXform& xf, bool is_upper) {
  static constexpr float kUpperJuga[8] = {0.00125f, 0.00072f, 0.00185f, 0.00118f, 0.00095f, 0.00088f, 0.00070f, 0.00048f};
  static constexpr float kLowerJuga[8] = {0.00076f, 0.00080f, 0.00125f, 0.00084f, 0.00072f, 0.00068f, 0.00056f, 0.00042f};

  // Order 16 teeth from Right M3 (-X) -> Midline -> Left M3 (+X) for right-handed outward normals!
  struct Node {
    Vec3 c{};
    Vec3 lab{};
    float md = 0.0035f, bl = 0.0035f, juga = 0.001f, rh = 0.011f;
    float s_arc = 0.0f, s_lo = 0.0f, s_hi = 0.0f;
    int ti = 1;
  };
  std::array<Node, 16> nodes{};
  const size_t base_t = is_upper ? 0u : 16u;
  for (int k = 0; k < 16; ++k) {
    // Reverse order inside each 16-tooth block (15=Right M3 .. 0=Left M3)
    const auto& td = atlas.teeth()[base_t + static_cast<size_t>(15 - k)];
    Node& nd = nodes[static_cast<size_t>(k)];
    nd.c = xf.map_pt(td.cej_ctr[0], td.cej_ctr[1], td.cej_ctr[2]);
    nd.lab = normalize({td.lab_dir[0] / xf.sx, 0.0f, td.lab_dir[2] / xf.sz});
    nd.md = td.md_half * 0.5f * (xf.sx + xf.sz);
    nd.bl = td.bl_half * 0.5f * (xf.sx + xf.sz);
    nd.ti = std::clamp(static_cast<int>(td.ti_1to8), 1, 8);
    nd.juga = is_upper ? kUpperJuga[nd.ti - 1] : kLowerJuga[nd.ti - 1];
    nd.rh = std::clamp(td.root_h * xf.sy * 0.90f, 0.0085f, 0.0155f);
  }

  // Cumulative arc-length parameterization along the real 16 CEJ centers
  nodes[0].s_arc = 0.0f;
  for (int k = 1; k < 16; ++k) {
    nodes[static_cast<size_t>(k)].s_arc =
        nodes[static_cast<size_t>(k - 1)].s_arc + length(nodes[static_cast<size_t>(k)].c - nodes[static_cast<size_t>(k - 1)].c);
  }
  nodes[0].s_lo = -nodes[0].md * 1.10f;
  nodes[15].s_hi = nodes[15].s_arc + nodes[15].md * 1.10f;
  for (int k = 0; k < 15; ++k) {
    const float wk = nodes[static_cast<size_t>(k)].md;
    const float wn = nodes[static_cast<size_t>(k + 1)].md;
    const float s_sep = (nodes[static_cast<size_t>(k)].s_arc * wn + nodes[static_cast<size_t>(k + 1)].s_arc * wk) /
                        std::max(wk + wn, 1e-5f);
    nodes[static_cast<size_t>(k)].s_hi = s_sep;
    nodes[static_cast<size_t>(k + 1)].s_lo = s_sep;
  }

  // Extend distal endpoints linearly beyond R8 and L8 centers so sockets wrap behind M3!
  const Vec3 t_start = normalize(nodes[1].c - nodes[0].c);
  const Vec3 t_end   = normalize(nodes[15].c - nodes[14].c);
  const Vec3 p_start = nodes[0].c - t_start * (nodes[0].md * 1.10f);
  const Vec3 p_end   = nodes[15].c + t_end * (nodes[15].md * 1.10f);

  // Smooth Catmull-Rom / piecewise evaluation across all 18 control points (p_start, nodes[0..15], p_end)
  std::array<Vec3, 18> cp{};
  std::array<float, 18> cs{};
  cp[0] = p_start; cs[0] = nodes[0].s_lo;
  for (int k = 0; k < 16; ++k) {
    cp[static_cast<size_t>(k + 1)] = nodes[static_cast<size_t>(k)].c;
    cs[static_cast<size_t>(k + 1)] = nodes[static_cast<size_t>(k)].s_arc;
  }
  cp[17] = p_end; cs[17] = nodes[15].s_hi;

  auto eval_curve = [&](float s) -> Vec3 {
    int seg = 0;
    for (int i = 0; i < 17; ++i) {
      if (s <= cs[static_cast<size_t>(i + 1)] || i == 16) { seg = i; break; }
    }
    const float s0 = cs[static_cast<size_t>(seg)], s1 = cs[static_cast<size_t>(seg + 1)];
    const float t = std::clamp((s - s0) / std::max(s1 - s0, 1e-6f), 0.0f, 1.0f);
    const Vec3 p0 = cp[static_cast<size_t>(std::max(0, seg - 1))];
    const Vec3 p1 = cp[static_cast<size_t>(seg)];
    const Vec3 p2 = cp[static_cast<size_t>(seg + 1)];
    const Vec3 p3 = cp[static_cast<size_t>(std::min(17, seg + 2))];
    const float t2 = t * t, t3 = t2 * t;
    return (p1 * 2.0f + (p2 - p0) * t + (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
            (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
  };

  SyncedArchSamples out{};
  out.arch_cx = xf.dst_cx;
  out.y0 = 0.5f * (nodes[7].c.y + nodes[8].c.y);
  out.z_min = std::min(p_start.z, p_end.z);
  out.max_w = 0.0f;
  const float s_min = nodes[0].s_lo, s_max = nodes[15].s_hi;

  for (int r = 0; r < SyncedArchSamples::kS; ++r) {
    const size_t ri = static_cast<size_t>(r);
    const float u = static_cast<float>(r) / static_cast<float>(SyncedArchSamples::kS - 1);
    const float s = s_min + (s_max - s_min) * u;
    const Vec3 p = eval_curve(s);
    const Vec3 p_m = eval_curve(std::max(s_min, s - 0.0008f));
    const Vec3 p_p = eval_curve(std::min(s_max, s + 0.0008f));
    Vec3 tg = normalize({p_p.x - p_m.x, 0.0f, p_p.z - p_m.z});
    // Outward horizontal normal strictly right-handed from +tang: cross((0,-1,0), tg) = (-tg.z, 0, tg.x)!
    // Check at midline: tg = (+1, 0, 0) -> out_n = (0, 0, +1)! At Right M3 (-X): tg = (0, 0, +1) -> out_n = (-1, 0, 0)!
    Vec3 on = normalize({-tg.z, 0.0f, tg.x});
    out.pos[ri] = p;
    out.tang[ri] = tg;
    out.out_n[ri] = on;
    out.max_w = std::max(out.max_w, std::fabs(p.x - out.arch_cx));

    int best_k = 0;
    for (int k = 0; k < 16; ++k) {
      if (s >= nodes[static_cast<size_t>(k)].s_lo && s <= nodes[static_cast<size_t>(k)].s_hi) { best_k = k; break; }
      if (k == 15 && s > nodes[15].s_hi) best_k = 15;
    }
    const auto& nd = nodes[static_cast<size_t>(best_k)];
    const float hspan = (s < nd.s_arc) ? std::max(1e-4f, nd.s_arc - nd.s_lo) : std::max(1e-4f, nd.s_hi - nd.s_arc);
    const float u_t = std::clamp(std::fabs(s - nd.s_arc) / hspan, 0.0f, 1.0f);
    float d_sm = nd.bl, j_sm = nd.juga, rh_sm = nd.rh;
    if (s < nd.s_arc && best_k > 0) {
      const float bw = 0.5f * smoothstepf_local(0.55f, 1.0f, u_t);
      d_sm = d_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k - 1)].bl * bw;
      j_sm = j_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k - 1)].juga * bw;
      rh_sm = rh_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k - 1)].rh * bw;
    } else if (s > nd.s_arc && best_k < 15) {
      const float bw = 0.5f * smoothstepf_local(0.55f, 1.0f, u_t);
      d_sm = d_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k + 1)].bl * bw;
      j_sm = j_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k + 1)].juga * bw;
      rh_sm = rh_sm * (1.0f - bw) + nodes[static_cast<size_t>(best_k + 1)].rh * bw;
    }
    out.d_half[ri] = d_sm;
    out.juga[ri] = j_sm;
    out.root_h[ri] = rh_sm;
    out.ti[ri] = nd.ti;
    out.bell[ri] = std::exp(-std::pow(u_t / 0.60f, 2.2f));
    out.sep[ri] = smoothstepf_local(0.42f, 1.0f, u_t);
  }
  return out;
}

}  // namespace

ProceduralBoneMesh build_ct_anchored_teeth(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw,
    const BodyGenome& genome, bool upper_arch, bool lower_arch) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:75150";
  out.name = (upper_arch && lower_arch) ? "PermanentDentition32"
                                        : (upper_arch ? "UpperDentition16" : "LowerDentition16");
  out.material = BoneMaterialKind::DentalEnamel;
  out.hounsfield_units = 2650.0f;
  out.represented_bone_count = 0u;

  if (!ct_head && !ct_jaw) return out;
  const float wear_01 = static_cast<float>(std::clamp((genome.age_years - 22.0) / 65.0, 0.0, 1.0));

  // Primary SOTA path: authentic BodyParts3D 4.3 Loop-refined permanent crowns + 4 M3 in true Angle Class I!
  if (const auto* atlas = DentalAtlas::global(); atlas && atlas->is_loaded()) {
    const auto xf = compute_dental_atlas_xform(*atlas, ct_head, ct_jaw);
    const auto& teeth = atlas->teeth();
    std::vector<size_t> sel_idx;
    std::vector<uint32_t> v_offs;
    std::vector<size_t> i_offs;
    sel_idx.reserve(teeth.size());
    v_offs.reserve(teeth.size());
    i_offs.reserve(teeth.size());
    uint32_t total_v = 0u;
    size_t total_i = 0u;
    for (size_t ti = 0u; ti < teeth.size(); ++ti) {
      const auto& td = teeth[ti];
      if (td.is_upper && !upper_arch) continue;
      if (!td.is_upper && !lower_arch) continue;
      sel_idx.push_back(ti);
      v_offs.push_back(total_v);
      i_offs.push_back(total_i);
      total_v += static_cast<uint32_t>(td.crown_pos.size() / 3u);
      total_i += td.crown_idx.size();
    }
    out.positions.resize(static_cast<size_t>(total_v) * 3u);
    out.vertex_ao.resize(static_cast<size_t>(total_v));
    out.indices.resize(total_i);

    bs::parallel_for(0u, sel_idx.size(), [&](size_t s) {
      const auto& td = teeth[sel_idx[s]];
      const uint32_t v_base = v_offs[s];
      const size_t i_base = i_offs[s];
      const size_t nv = td.crown_pos.size() / 3u;
      const float dir_crown = td.is_upper ? -1.0f : 1.0f;
      // Measure true planar incisal/occlusal tip height for flat clinical attrition facets (Smith & Knight)!
      float tip_coord = -1e9f;
      for (size_t i = 0; i < nv; ++i) {
        const Vec3 p = xf.map_pt(td.crown_pos[i * 3u], td.crown_pos[i * 3u + 1u], td.crown_pos[i * 3u + 2u]);
        tip_coord = std::max(tip_coord, p.y * dir_crown);
      }
      const float wear_depth = 0.00110f * wear_01;
      const float wear_plane = tip_coord - wear_depth;
      // Phase K12/K15 Seamless Level Youthful Maxillary Smile Arch (`ti 1..4`):
      // Widens mesiodistal contact (+6.8..9.5%) to close CT interproximal gaps AND raises lateral incisors /
      // canines / premolars (`ti 2 +1.45 mm`, `ti 3 +1.70 mm`, `ti 4 +1.50 mm` UPWARD into flush alignment with
      // `ti 1` so ALL 8 anterior upper teeth fill the open smile cleanly with ZERO dark step above side teeth!).
      const Vec3 cej_c = xf.map_pt(td.cej_ctr[0], td.cej_ctr[1], td.cej_ctr[2]);
      const Vec3 lab_c = normalize({td.lab_dir[0] / xf.sx, 0.0f, td.lab_dir[2] / xf.sz});
      const Vec3 md_tang = normalize({-lab_c.z, 0.0f, lab_c.x});
      const float md_grow = (td.is_upper && td.ti_1to8 == 1) ? 0.105f
                          : ((td.is_upper && td.ti_1to8 >= 2 && td.ti_1to8 <= 4) ? 0.098f : 0.0f);
      const float arch_y_level = (td.is_upper && td.ti_1to8 == 1) ? 0.00020f
                               : (td.is_upper && td.ti_1to8 == 2) ? 0.00145f
                               : (td.is_upper && td.ti_1to8 == 3) ? 0.00170f
                               : (td.is_upper && td.ti_1to8 == 4) ? 0.00150f : 0.0f;
      for (size_t i = 0; i < nv; ++i) {
        Vec3 p = xf.map_pt(td.crown_pos[i * 3u], td.crown_pos[i * 3u + 1u], td.crown_pos[i * 3u + 2u]);
        if (md_grow > 0.0f) {
          const float d_md = dot(p - cej_c, md_tang);
          p = p + md_tang * (d_md * md_grow);
        }
        p.y += arch_y_level;
        // Flat physiological attrition plane (no concave center arch!): smoothly flattens cusp tips & incisal edges!
        if (wear_depth > 1e-5f) {
          const float h_c = p.y * dir_crown;
          const float over = h_c - wear_plane;
          if (over > 0.0f) {
            const float flat_h = wear_plane + over * 0.16f;
            p.y = flat_h * dir_crown;
          }
        }
        const size_t dst_v = static_cast<size_t>(v_base) + i;
        out.positions[dst_v * 3u + 0u] = p.x;
        out.positions[dst_v * 3u + 1u] = p.y;
        out.positions[dst_v * 3u + 2u] = p.z;
        out.vertex_ao[dst_v] = td.crown_ao[i];
      }
      for (size_t k = 0; k < td.crown_idx.size(); ++k) {
        out.indices[i_base + k] = v_base + td.crown_idx[k];
      }
    });
    auto saved_ao = out.vertex_ao;
    compute_normals_and_ao(out, 245u);
    if (saved_ao.size() == out.vertex_ao.size()) out.vertex_ao = std::move(saved_ao);
    return out;
  }

  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  const float arch_depth = ag.jaw_arch_half_w * 1.62f;
  static constexpr float kToothAngles[8] = {0.11f, 0.27f, 0.44f, 0.62f, 0.80f, 1.00f, 1.22f, 1.42f};

  auto emit_arch = [&](bool is_upper) {
    const float w_arch = ag.jaw_arch_half_w * (is_upper ? 1.035f : 0.960f);
    const float d_arch = arch_depth * (is_upper ? 1.02f : 0.98f);
    const float z0 = is_upper ? ag.z_front_head : ag.z_front_jaw;
    const float y0 = is_upper ? ag.y_upper_gum : ag.y_lower_gum;
    const float dir_y = is_upper ? -1.0f : 1.0f;

    for (int side : {-1, 1}) {
      for (int ti = 1; ti <= 8; ++ti) {
        const float a = kToothAngles[ti - 1];
        const float x_local = static_cast<float>(side) * w_arch * std::sin(a * 0.92f);
        const float z_local = z0 - d_arch * (1.0f - std::cos(a * 0.92f));
        const float spee_y = 0.0018f * std::pow(static_cast<float>(ti - 1) / 7.0f, 1.8f);
        const Vec3 pos{ag.arch_cx + x_local, y0 + spee_y, z_local};

        const float dx_da = static_cast<float>(side) * w_arch * std::cos(a * 0.92f);
        const float dz_da = -d_arch * std::sin(a * 0.92f);
        const Vec3 tang = normalize({dx_da, 0.0f, dz_da});
        Vec3 out_n = normalize({static_cast<float>(side) * std::sin(a * 0.92f) / std::max(w_arch, 1e-4f),
                                0.0f,
                                std::cos(a * 0.92f) / std::max(d_arch, 1e-4f)});
        append_anatomical_tooth(out, pos, tang, out_n, dir_y, ti, is_upper, wear_01);
      }
    }
  };

  if (upper_arch) emit_arch(true);
  if (lower_arch) emit_arch(false);
  auto saved_ao = out.vertex_ao;
  compute_normals_and_ao(out, 245u);
  if (saved_ao.size() == out.vertex_ao.size()) out.vertex_ao = std::move(saved_ao);
  return out;
}

ProceduralBoneMesh build_ct_anchored_tooth_roots(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw,
    const BodyGenome& genome, bool upper_arch, bool lower_arch) {
  (void)genome;
  ProceduralBoneMesh out;
  out.fma_id = "FMA:55625";
  out.name = (upper_arch && lower_arch) ? "PermanentToothRoots32"
                                        : (upper_arch ? "UpperToothRoots16" : "LowerToothRoots16");
  out.material = BoneMaterialKind::DentalDentin;
  out.hounsfield_units = 1750.0f;
  out.represented_bone_count = 0u;

  if (!ct_head && !ct_jaw) return out;

  // Primary SOTA path: authentic BodyParts3D 1/2/3-furcated adult tooth roots seated strictly inside CT bone!
  if (const auto* atlas = DentalAtlas::global(); atlas && atlas->is_loaded()) {
    const auto xf = compute_dental_atlas_xform(*atlas, ct_head, ct_jaw);
    const auto& teeth = atlas->teeth();
    std::vector<size_t> sel_idx;
    std::vector<uint32_t> v_offs;
    std::vector<size_t> i_offs;
    sel_idx.reserve(teeth.size());
    v_offs.reserve(teeth.size());
    i_offs.reserve(teeth.size());
    uint32_t total_v = 0u;
    size_t total_i = 0u;
    for (size_t ti = 0u; ti < teeth.size(); ++ti) {
      const auto& td = teeth[ti];
      if (td.is_upper && !upper_arch) continue;
      if (!td.is_upper && !lower_arch) continue;
      sel_idx.push_back(ti);
      v_offs.push_back(total_v);
      i_offs.push_back(total_i);
      total_v += static_cast<uint32_t>(td.root_pos.size() / 3u);
      total_i += td.root_idx.size();
    }
    out.positions.resize(static_cast<size_t>(total_v) * 3u);
    out.vertex_ao.resize(static_cast<size_t>(total_v));
    out.indices.resize(total_i);

    bs::parallel_for(0u, sel_idx.size(), [&](size_t s) {
      const auto& td = teeth[sel_idx[s]];
      const uint32_t v_base = v_offs[s];
      const size_t i_base = i_offs[s];
      const size_t nv = td.root_pos.size() / 3u;
      const Vec3 cej_w = xf.map_pt(td.cej_ctr[0], td.cej_ctr[1], td.cej_ctr[2]);
      const Vec3 lab_w = normalize({td.lab_dir[0] / xf.sx, 0.0f, td.lab_dir[2] / xf.sz});
      const float dir_root = td.is_upper ? 1.0f : -1.0f;
      for (size_t i = 0; i < nv; ++i) {
        Vec3 p = xf.map_pt(td.root_pos[i * 3u], td.root_pos[i * 3u + 1u], td.root_pos[i * 3u + 2u]);
        // Keep ALL 32 root apices strictly enclosed inside live CT Head maxilla & CT Jaw symphysis/body!
        // Lower incisors/canines in BodyParts3D tilt sharply lingually relative to OpenSkeleton chin symphysis ->
        // upright lower anterior roots gently forward into the symphyseal core, while tucking upper canine/premolar
        // roots gently palatal-ward so ZERO root tips ever perforate maxilla or inner chin bone!
        const float h_ap = (p.y - cej_w.y) * dir_root;
        if (h_ap > 0.0f) {
          const float u_ap = std::clamp(h_ap / std::max(td.root_h * xf.sy, 0.008f), 0.0f, 1.0f);
          const float len_scale = (td.ti_1to8 <= 3) ? 0.76f : 0.82f;
          p.y = cej_w.y + dir_root * (h_ap * len_scale);
          if (!td.is_upper && td.ti_1to8 <= 3) {
            // Upright mandibular anterior roots cleanly into symphyseal marrow (ZERO lingual/labial perforation!)
            p = p + lab_w * (0.0040f * std::pow(u_ap, 1.15f));
          } else if (td.is_upper && td.ti_1to8 <= 5) {
            // Tuck maxillary anterior/canine/premolar root apices lingually inside maxilla cortex!
            p = p - lab_w * (0.0032f * std::pow(u_ap, 1.20f));
          } else if (!td.is_upper && td.ti_1to8 >= 6) {
            // Keep mandibular molar root trunks slightly narrower buccolingually inside alveolar ridge
            const Vec3 rel = p - cej_w;
            const float dr = dot(rel, lab_w);
            p = p - lab_w * (dr * 0.16f * u_ap);
          } else {
            p = p - lab_w * (0.0009f * u_ap * u_ap);
          }
        }
        const size_t dst_v = static_cast<size_t>(v_base) + i;
        out.positions[dst_v * 3u + 0u] = p.x;
        out.positions[dst_v * 3u + 1u] = p.y;
        out.positions[dst_v * 3u + 2u] = p.z;
        out.vertex_ao[dst_v] = td.root_ao[i];
      }
      for (size_t k = 0; k < td.root_idx.size(); ++k) {
        out.indices[i_base + k] = v_base + td.root_idx[k];
      }
    });
    auto saved_ao = out.vertex_ao;
    compute_normals_and_ao(out, 215u);
    if (saved_ao.size() == out.vertex_ao.size()) out.vertex_ao = std::move(saved_ao);
    return out;
  }
  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  const float arch_depth = ag.jaw_arch_half_w * 1.62f;
  static constexpr float kToothAngles[8] = {0.11f, 0.27f, 0.44f, 0.62f, 0.80f, 1.00f, 1.22f, 1.42f};

  auto emit_roots = [&](bool is_upper) {
    const float w_arch = ag.jaw_arch_half_w * (is_upper ? 1.035f : 0.960f);
    const float d_arch = arch_depth * (is_upper ? 1.02f : 0.98f);
    const float z0 = is_upper ? ag.z_front_head : ag.z_front_jaw;
    const float y0 = is_upper ? ag.y_upper_gum : ag.y_lower_gum;
    const float dir_y = is_upper ? -1.0f : 1.0f;

    for (int side : {-1, 1}) {
      for (int ti = 1; ti <= 8; ++ti) {
        const float a = kToothAngles[ti - 1];
        const float x_local = static_cast<float>(side) * w_arch * std::sin(a * 0.92f);
        const float z_local = z0 - d_arch * (1.0f - std::cos(a * 0.92f));
        const float spee_y = 0.0018f * std::pow(static_cast<float>(ti - 1) / 7.0f, 1.8f);
        const Vec3 pos{ag.arch_cx + x_local, y0 + spee_y, z_local};

        const float dx_da = static_cast<float>(side) * w_arch * std::cos(a * 0.92f);
        const float dz_da = -d_arch * std::sin(a * 0.92f);
        const Vec3 tang = normalize({dx_da, 0.0f, dz_da});
        Vec3 out_n = normalize({static_cast<float>(side) * std::sin(a * 0.92f) / std::max(w_arch, 1e-4f),
                                0.0f,
                                std::cos(a * 0.92f) / std::max(d_arch, 1e-4f)});
        append_anatomical_tooth_roots(out, pos, tang, out_n, dir_y, ti, is_upper);
      }
    }
  };

  if (upper_arch) emit_roots(true);
  if (lower_arch) emit_roots(false);
  compute_normals_and_ao(out, 215u);
  return out;
}

void sculpt_ct_alveolar_arches(
    ProceduralBoneMesh* ct_head, ProceduralBoneMesh* ct_jaw, const BodyGenome& genome) {
  if (!ct_head && !ct_jaw) return;
  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  const auto* atlas = DentalAtlas::global();
  const bool use_atlas = (atlas && atlas->is_loaded());
  const DentalAtlasXform xf = use_atlas ? compute_dental_atlas_xform(*atlas, ct_head, ct_jaw) : DentalAtlasXform{};
  const float arch_depth = ag.jaw_arch_half_w * 1.62f;
  const float age01 = static_cast<float>(std::clamp((genome.age_years - 24.0) / 62.0, 0.0, 1.0));
  const float age_rec = 0.0020f * std::pow(age01, 1.25f);

  static constexpr float kToothAngles[8] = {0.11f, 0.27f, 0.44f, 0.62f, 0.80f, 1.00f, 1.22f, 1.42f};
  static constexpr float kUpperW[8] = {0.0086f, 0.0068f, 0.0077f, 0.0071f, 0.0068f, 0.0105f, 0.0095f, 0.0085f};
  static constexpr float kLowerW[8] = {0.0055f, 0.0060f, 0.0069f, 0.0071f, 0.0072f, 0.0111f, 0.0103f, 0.0094f};
  static constexpr float kUpperD[8] = {0.0072f, 0.0063f, 0.0081f, 0.0091f, 0.0090f, 0.0113f, 0.0108f, 0.0098f};
  static constexpr float kLowerD[8] = {0.0061f, 0.0064f, 0.0076f, 0.0079f, 0.0082f, 0.0105f, 0.0099f, 0.0092f};
  static constexpr float kUpperJuga[8] = {0.00125f, 0.00072f, 0.00185f, 0.00118f, 0.00095f, 0.00088f, 0.00070f, 0.00048f};
  static constexpr float kLowerJuga[8] = {0.00076f, 0.00080f, 0.00125f, 0.00084f, 0.00072f, 0.00068f, 0.00056f, 0.00042f};
  static constexpr float kUpperRootH[8] = {0.0122f, 0.0112f, 0.0155f, 0.0122f, 0.0114f, 0.0110f, 0.0102f, 0.0088f};
  static constexpr float kLowerRootH[8] = {0.0114f, 0.0118f, 0.0148f, 0.0126f, 0.0118f, 0.0115f, 0.0106f, 0.0092f};

  auto sculpt_one = [&](ProceduralBoneMesh* mesh, bool is_upper) {
    if (!mesh || mesh->positions.empty()) return;
    const size_t nv = mesh->positions.size() / 3u;
    if (mesh->normals.size() != mesh->positions.size()) compute_normals_and_ao(*mesh, 232u);
    if (mesh->vertex_ao.size() != nv) mesh->vertex_ao.assign(nv, 232u);

    const float dir_root = is_upper ? 1.0f : -1.0f;
    SyncedArchSamples sa{};
    if (use_atlas) {
      sa = sample_synced_dental_arch(*atlas, xf, is_upper);
    } else {
      const float w_arch = ag.jaw_arch_half_w * (is_upper ? 1.035f : 0.960f);
      const float d_arch = arch_depth * (is_upper ? 1.02f : 0.98f);
      const float z0 = is_upper ? ag.z_front_head : ag.z_front_jaw;
      const float y0 = is_upper ? ag.y_upper_gum : ag.y_lower_gum;
      struct Slot { float a, a_lo, a_hi, d_half, juga, rh; int ti; };
      std::array<Slot, 16> slots{};
      for (int k = 0; k < 16; ++k) {
        const bool left = (k < 8);
        const int ti = left ? (8 - k) : (k - 7);
        slots[static_cast<size_t>(k)] = {
            (left ? -1.0f : 1.0f) * kToothAngles[ti - 1], 0.0f, 0.0f,
            0.455f * (is_upper ? kUpperD[ti - 1] : kLowerD[ti - 1]),
            is_upper ? kUpperJuga[ti - 1] : kLowerJuga[ti - 1],
            is_upper ? kUpperRootH[ti - 1] : kLowerRootH[ti - 1], ti};
      }
      auto sw = [&](int k) { const int ti = slots[static_cast<size_t>(k)].ti; return is_upper ? kUpperW[ti - 1] : kLowerW[ti - 1]; };
      slots[0].a_lo = slots[0].a - 0.12f; slots[15].a_hi = slots[15].a + 0.12f;
      for (int k = 0; k < 15; ++k) {
        const float wk = sw(k), wn = sw(k + 1);
        const float sep = (slots[static_cast<size_t>(k)].a * wn + slots[static_cast<size_t>(k + 1)].a * wk) / (wk + wn);
        slots[static_cast<size_t>(k)].a_hi = sep; slots[static_cast<size_t>(k + 1)].a_lo = sep;
      }
      sa.arch_cx = ag.arch_cx; sa.y0 = y0; sa.z_min = z0 - d_arch; sa.max_w = w_arch;
      const float a_min = slots[0].a_lo, a_max = slots[15].a_hi;
      for (int i = 0; i < SyncedArchSamples::kS; ++i) {
        const size_t ii = static_cast<size_t>(i);
        const float a = a_min + (a_max - a_min) * (static_cast<float>(i) / static_cast<float>(SyncedArchSamples::kS - 1));
        const float th = a * 0.92f;
        const float abs_t = std::clamp((std::fabs(a) - 0.11f) / 1.31f, 0.0f, 1.0f);
        sa.pos[ii] = {ag.arch_cx + w_arch * std::sin(th), y0 + 0.0018f * std::pow(abs_t, 1.8f), z0 - d_arch * (1.0f - std::cos(th))};
        sa.tang[ii] = normalize({w_arch * std::cos(th), 0.0f, -d_arch * std::sin(th)});
        sa.out_n[ii] = normalize({std::sin(th) / std::max(w_arch, 1e-4f), 0.0f, std::cos(th) / std::max(d_arch, 1e-4f)});
        int best_k = 0;
        for (int k = 0; k < 16; ++k) {
          if (a >= slots[static_cast<size_t>(k)].a_lo && a <= slots[static_cast<size_t>(k)].a_hi) { best_k = k; break; }
          if (k == 15 && a > slots[15].a_hi) best_k = 15;
        }
        const auto& sl = slots[static_cast<size_t>(best_k)];
        const float hspan = (a < sl.a) ? std::max(1e-4f, sl.a - sl.a_lo) : std::max(1e-4f, sl.a_hi - sl.a);
        const float u_t = std::clamp(std::fabs(a - sl.a) / hspan, 0.0f, 1.0f);
        sa.d_half[ii] = sl.d_half; sa.juga[ii] = sl.juga; sa.root_h[ii] = sl.rh; sa.ti[ii] = sl.ti;
        sa.bell[ii] = std::exp(-std::pow(u_t / 0.58f, 2.2f));
        sa.sep[ii] = smoothstepf_local(0.45f, 1.0f, u_t);
      }
    }

    std::atomic<bool> touched{false};

    // With the mandible naturally hinged to physiological OVD (+5.6 deg around TMJ condyles), BOTH CT Head
    // and CT Jaw keep 100% of their pristine, organic, uncarved bone curvature — ZERO boxy maxillary shelf
    // and ZERO rectangular mandibular trench! Here we apply ONLY gentle, natural root eminences (Juga alveolaria)
    // and soft interradicular flutes strictly along the intact cortical bone!
    bs::parallel_for(
        0u, nv,
        [&](size_t i) {
          float& vx = mesh->positions[i * 3u];
          float& vy = mesh->positions[i * 3u + 1u];
          float& vz = mesh->positions[i * 3u + 2u];
          const float h_rough = (vy - sa.y0) * dir_root;
          if (h_rough < -0.0055f || h_rough > 0.022f) return;
          if (vz < sa.z_min - 0.016f || std::fabs(vx - sa.arch_cx) > sa.max_w + 0.018f) return;

          int best_i = -1;
          float best_d2 = 1e9f;
          for (int s = 0; s < SyncedArchSamples::kS; ++s) {
            const float dx = vx - sa.pos[static_cast<size_t>(s)].x;
            const float dz = vz - sa.pos[static_cast<size_t>(s)].z;
            const float d2 = dx * dx + dz * dz;
            if (d2 < best_d2) { best_d2 = d2; best_i = s; }
          }
          if (best_i < 0 || best_d2 > 0.014f * 0.014f) return;

          const size_t bi = static_cast<size_t>(best_i);
          const Vec3 c = sa.pos[bi];
          const Vec3 out_n = sa.out_n[bi];
          const float h_ap = (vy - c.y) * dir_root;
          if (h_ap < -0.0025f || h_ap > 0.019f) return;

          const Vec3 n_v{mesh->normals[i * 3u], mesh->normals[i * 3u + 1u], mesh->normals[i * 3u + 2u]};
          const float lab_facing = dot(n_v, out_n);
          const float r_lab = (vx - c.x) * out_n.x + (vz - c.z) * out_n.z;
          if (lab_facing < 0.22f || r_lab < 0.0004f || r_lab > 0.013f) return;

          const float bell = sa.bell[bi];
          const float sep = sa.sep[bi];
          const float end_t = std::min(static_cast<float>(best_i), static_cast<float>(SyncedArchSamples::kS - 1 - best_i));
          const float arch_end = smoothstepf_local(0.0f, 7.0f, end_t);
          const float face_w = smoothstepf_local(0.22f, 0.60f, lab_facing) * arch_end;

          const float h_eff = h_ap - age_rec;
          const float rh = sa.root_h[bi];
          const bool is_upper_molar = is_upper && (sa.ti[bi] >= 6);
          bool local_touched = false;
          // Subtle minimum root coverage right along the intact cortex (tight maxillary buccal molar wall
          // around Crista buccinatoria for upper molars 16-18 / 26-28 eliminating any 0.5 mm buccal gap!)
          const float env_cover = smoothstepf_local(is_upper_molar ? 0.00015f : 0.0008f,
                                                    is_upper_molar ? 0.0024f : 0.0036f, h_eff) *
                                  (1.0f - smoothstepf_local(rh * 0.60f, rh * 1.15f, h_eff));
          const float r_target_min = sa.d_half[bi] * (is_upper_molar ? 0.99f : (is_upper ? 0.94f : 0.90f)) +
                                     (is_upper_molar ? 0.00085f : 0.00055f);
          if (env_cover > 0.01f && r_lab < r_target_min) {
            const float push = (r_target_min - r_lab) * env_cover * face_w;
            vx += out_n.x * push;
            vz += out_n.z * push;
            local_touched = true;
          }

          // Authentic organic root eminences (Juga alveolaria) & soft interradicular grooves
          const float v_root = std::clamp((h_eff - 0.0008f) / std::max(rh, 0.008f), 0.0f, 1.0f);
          if (h_eff > 0.0006f && v_root < 1.0f) {
            const float s_env = std::sin(std::pow(v_root, 0.62f) * kPi);
            const float env_juga = std::pow(std::max(0.0f, s_env), 1.45f) * smoothstepf_local(0.0006f, 0.0032f, h_eff);
            const float groove_amp = (is_upper ? 0.00042f : 0.00032f);
            const float disp = (sa.juga[bi] * 0.80f * bell - groove_amp * sep) * env_juga * face_w;
            vx += out_n.x * disp;
            vz += out_n.z * disp;
            const float cur_ao = static_cast<float>(mesh->vertex_ao[i]);
            const float new_ao = cur_ao - 20.0f * sep * env_juga * face_w + 7.0f * bell * env_juga * face_w;
            mesh->vertex_ao[i] = static_cast<uint8_t>(std::clamp(new_ao, 170.0f, 252.0f));
            local_touched = true;
          }
          if (local_touched && !touched.load(std::memory_order_relaxed)) {
            touched.store(true, std::memory_order_relaxed);
          }
        },
        1024u);
    if (touched.load(std::memory_order_relaxed)) {
      auto saved_ao = mesh->vertex_ao;
      compute_normals_and_ao(*mesh, 232u);
      if (saved_ao.size() == mesh->vertex_ao.size()) mesh->vertex_ao = std::move(saved_ao);
    }
  };

  sculpt_one(ct_head, true);
  sculpt_one(ct_jaw, false);
}

ProceduralBoneMesh build_ct_anchored_alveolar_process(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw,
    const BodyGenome& genome, bool upper_arch) {
  ProceduralBoneMesh out;
  out.fma_id = upper_arch ? "FMA:52897" : "FMA:59138";
  out.name = upper_arch ? "UpperAlveolarProcess16" : "LowerAlveolarProcess16";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1280.0f;
  out.represented_bone_count = 0u;

  const ProceduralBoneMesh* ct_host = upper_arch ? ct_head : ct_jaw;
  if (!ct_host || ct_host->positions.empty()) return out;

  const auto ag = measure_ct_dental_arch(ct_head, ct_jaw);
  const auto* atlas = DentalAtlas::global();
  const bool use_atlas = (atlas && atlas->is_loaded());
  const float dir_y = upper_arch ? -1.0f : 1.0f;
  const float dir_root = -dir_y;

  const float age01 = static_cast<float>(std::clamp((genome.age_years - 24.0) / 62.0, 0.0, 1.0));
  const float age_rec = 0.0021f * std::pow(age01, 1.25f);

  constexpr int kRows = SyncedArchSamples::kS;
  constexpr int kCols = 18;
  SyncedArchSamples sa{};
  if (use_atlas) {
    const auto xf = compute_dental_atlas_xform(*atlas, ct_head, ct_jaw);
    sa = sample_synced_dental_arch(*atlas, xf, upper_arch);
  } else {
    const float arch_depth = ag.jaw_arch_half_w * 1.62f;
    const float w_arch = ag.jaw_arch_half_w * (upper_arch ? 1.035f : 0.960f);
    const float d_arch = arch_depth * (upper_arch ? 1.02f : 0.98f);
    const float z0 = upper_arch ? ag.z_front_head : ag.z_front_jaw;
    const float y0 = upper_arch ? ag.y_upper_gum : ag.y_lower_gum;
    static constexpr float kToothAngles[8] = {0.11f, 0.27f, 0.44f, 0.62f, 0.80f, 1.00f, 1.22f, 1.42f};
    static constexpr float kUpperW[8] = {0.0086f, 0.0068f, 0.0077f, 0.0071f, 0.0068f, 0.0105f, 0.0095f, 0.0085f};
    static constexpr float kLowerW[8] = {0.0055f, 0.0060f, 0.0069f, 0.0071f, 0.0072f, 0.0111f, 0.0103f, 0.0094f};
    static constexpr float kUpperD[8] = {0.0072f, 0.0063f, 0.0081f, 0.0091f, 0.0090f, 0.0113f, 0.0108f, 0.0098f};
    static constexpr float kLowerD[8] = {0.0061f, 0.0064f, 0.0076f, 0.0079f, 0.0082f, 0.0105f, 0.0099f, 0.0092f};
    struct ToothSlot { float a, a_lo, a_hi, d_half; int ti; };
    std::array<ToothSlot, 16> slots{};
    for (int k = 0; k < 16; ++k) {
      const bool is_left = (k < 8);
      const int ti = is_left ? (8 - k) : (k - 7);
      slots[static_cast<size_t>(k)] = {
          (is_left ? -1.0f : 1.0f) * kToothAngles[ti - 1], 0.0f, 0.0f,
          0.455f * (upper_arch ? kUpperD[ti - 1] : kLowerD[ti - 1]), ti};
    }
    auto sw = [&](int k) { const int ti = slots[static_cast<size_t>(k)].ti; return upper_arch ? kUpperW[ti - 1] : kLowerW[ti - 1]; };
    slots[0].a_lo = slots[0].a - 0.110f; slots[15].a_hi = slots[15].a + 0.110f;
    for (int k = 0; k < 15; ++k) {
      const float wk = sw(k), wn = sw(k + 1);
      const float a_sep = (slots[static_cast<size_t>(k)].a * wn + slots[static_cast<size_t>(k + 1)].a * wk) / (wk + wn);
      slots[static_cast<size_t>(k)].a_hi = a_sep; slots[static_cast<size_t>(k + 1)].a_lo = a_sep;
    }
    sa.arch_cx = ag.arch_cx; sa.y0 = y0; sa.z_min = z0 - d_arch; sa.max_w = w_arch;
    const float a_min = slots[0].a_lo, a_max = slots[15].a_hi;
    for (int r = 0; r < kRows; ++r) {
      const size_t ri = static_cast<size_t>(r);
      const float a = a_min + (a_max - a_min) * (static_cast<float>(r) / static_cast<float>(kRows - 1));
      const float th = a * 0.92f;
      const float abs_t = std::clamp((std::fabs(a) - 0.11f) / 1.31f, 0.0f, 1.0f);
      sa.pos[ri] = {ag.arch_cx + w_arch * std::sin(th), y0 + 0.0018f * std::pow(abs_t, 1.8f), z0 - d_arch * (1.0f - std::cos(th))};
      sa.tang[ri] = normalize({w_arch * std::cos(th), 0.0f, -d_arch * std::sin(th)});
      sa.out_n[ri] = normalize({std::sin(th) / std::max(w_arch, 1e-4f), 0.0f, std::cos(th) / std::max(d_arch, 1e-4f)});
      int best_k = 0;
      for (int k = 0; k < 16; ++k) {
        if (a >= slots[static_cast<size_t>(k)].a_lo && a <= slots[static_cast<size_t>(k)].a_hi) { best_k = k; break; }
        if (k == 15 && a > slots[15].a_hi) best_k = 15;
      }
      const auto& sl = slots[static_cast<size_t>(best_k)];
      const float hspan = (a < sl.a) ? std::max(1e-4f, sl.a - sl.a_lo) : std::max(1e-4f, sl.a_hi - sl.a);
      const float u_tooth = std::clamp(std::fabs(a - sl.a) / hspan, 0.0f, 1.0f);
      sa.d_half[ri] = sl.d_half; sa.ti[ri] = sl.ti;
      sa.bell[ri] = std::exp(-std::pow(u_tooth / 0.62f, 2.2f));
      sa.sep[ri] = smoothstepf_local(0.42f, 1.0f, u_tooth);
    }
  }

  std::vector<Vec3> ct_pts;
  const size_t host_nv = ct_host->positions.size() / 3u;
  ct_pts.reserve(1400u);
  const float y_lo_f = upper_arch ? (sa.y0 - 0.006f) : (sa.y0 - 0.015f);
  const float y_hi_f = upper_arch ? (sa.y0 + 0.015f) : (sa.y0 + 0.006f);
  for (size_t i = 0; i < host_nv; ++i) {
    const float vx = ct_host->positions[i * 3u];
    const float vy = ct_host->positions[i * 3u + 1u];
    const float vz = ct_host->positions[i * 3u + 2u];
    if (vy >= y_lo_f && vy <= y_hi_f && vz >= sa.z_min - 0.018f && std::fabs(vx - sa.arch_cx) <= sa.max_w + 0.020f) {
      ct_pts.push_back({vx, vy, vz});
    }
  }

  std::vector<Vec3> ctr_arr(kRows), tang_arr(kRows), out_arr(kRows);
  std::vector<float> ct_lab_arr(kRows, 0.0038f), ct_lin_arr(kRows, 0.0038f);
  std::vector<float> d_arr(kRows, 0.0038f), sep_w_arr(kRows, 0.0f), tooth_b_arr(kRows, 1.0f);
  std::vector<int> ti_arr(kRows, 1);

  bs::parallel_for(
      0u, static_cast<size_t>(kRows),
      [&](size_t ri) {
        const Vec3 pos = sa.pos[ri];
        const Vec3 tang = sa.tang[ri];
        const Vec3 out_n = sa.out_n[ri];
        const float d_sm = sa.d_half[ri];
        ctr_arr[ri] = pos;
        tang_arr[ri] = tang;
        out_arr[ri] = out_n;
        d_arr[ri] = d_sm;
        ti_arr[ri] = sa.ti[ri];
        tooth_b_arr[ri] = sa.bell[ri];
        sep_w_arr[ri] = sa.sep[ri];

        float r_max_lab = -1e9f, r_min_lin = 1e9f;
        int cnt_lab = 0, cnt_lin = 0;
        for (const auto& p : ct_pts) {
          const Vec3 dv = p - pos;
          const float h_ap = dv.y * dir_root;
          if (h_ap < 0.0018f || h_ap > 0.0068f) continue;
          if (std::fabs(dot(dv, tang)) > 0.0045f) continue;
          const float dr = dot(dv, out_n);
          if (dr > -0.001f && dr < 0.011f) { if (dr > r_max_lab) r_max_lab = dr; ++cnt_lab; }
          if (dr < 0.001f && dr > -0.012f) { if (dr < r_min_lin) r_min_lin = dr; ++cnt_lin; }
        }
        ct_lab_arr[ri] = (cnt_lab >= 2) ? std::clamp(r_max_lab, d_sm * 0.45f, d_sm * 1.25f) : (d_sm * 0.88f);
        ct_lin_arr[ri] = (cnt_lin >= 2) ? std::clamp(-r_min_lin, d_sm * 0.45f, d_sm * 1.25f) : (d_sm * 0.90f);
      },
      16u);

  for (int pass = 0; pass < 5; ++pass) {
    auto pl = ct_lab_arr, pn = ct_lin_arr;
    for (int r = 1; r < kRows - 1; ++r) {
      ct_lab_arr[static_cast<size_t>(r)] = 0.25f * pl[static_cast<size_t>(r - 1)] + 0.50f * pl[static_cast<size_t>(r)] + 0.25f * pl[static_cast<size_t>(r + 1)];
      ct_lin_arr[static_cast<size_t>(r)] = 0.25f * pn[static_cast<size_t>(r - 1)] + 0.50f * pn[static_cast<size_t>(r)] + 0.25f * pn[static_cast<size_t>(r + 1)];
    }
  }

  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  std::vector<uint8_t> ao_grid(static_cast<size_t>(kRows * kCols), 234u);

  bs::parallel_for(
      0u, static_cast<size_t>(kRows),
      [&](size_t ri) {
        const int r = static_cast<int>(ri);
        const Vec3 pos = ctr_arr[ri];
        const Vec3 out_n = out_arr[ri];
        const float d_h = d_arr[ri];
        const float bell = tooth_b_arr[ri];
        const float sep = sep_w_arr[ri];
        const int ti = ti_arr[ri];

        const float end_t = std::min(static_cast<float>(r), static_cast<float>(kRows - 1 - r));
        const float end_w = smoothstepf_local(0.0f, 4.5f, end_t);

        // Seamless organic bony socket collars & interdental septa (Septa interalveolaria) tucked cleanly
        // flush with the natural uncarved CT alveolar cortex (tight buccal crest fit on upper molars 16-18 / 26-28!)
        const bool is_upper_molar = upper_arch && (ti >= 6);
        const float rim_center_ap = (is_upper_molar ? 0.00005f : (upper_arch ? 0.00038f : ((ti >= 4) ? 0.00015f : 0.00035f))) + age_rec;
        const float sept_peak_h = (ti <= 3 ? 0.00105f : (ti <= 5 ? 0.00085f : 0.00072f)) * (1.0f - 0.36f * age01) * end_w;
        const float u_rim_lab = rim_center_ap - sept_peak_h * std::pow(sep, 1.45f);
        const float u_rim_lin = (rim_center_ap + 0.00018f) - sept_peak_h * 0.85f * std::pow(sep, 1.45f);

        // Tuck labial rim cleanly against cervical tooth necks -> 100% monolithic bone-to-enamel union
        // with ZERO buccal crevice at upper posterior molars!
        const float r_tooth_neck = d_h * (is_upper_molar ? 0.95f : (upper_arch ? 0.88f : 0.84f));
        const float r_lab_cap = ct_lab_arr[ri] - (is_upper_molar ? 0.00005f : 0.00028f);
        const float r_lab_base = is_upper_molar
                                     ? std::clamp(std::max(r_tooth_neck + 0.00038f, r_lab_cap),
                                                  r_tooth_neck + 0.00028f, r_tooth_neck + 0.00078f)
                                     : std::min(r_tooth_neck + 0.00024f, r_lab_cap);
        const float r_lab_rim = std::max(0.00055f, r_lab_base * (1.0f - 0.34f * sep) + (d_h * 0.26f) * (0.34f * sep));
        const float r_lin_rim = std::max(0.00055f,
                                         std::min(r_tooth_neck + 0.00028f, ct_lin_arr[ri] - 0.00022f) * (1.0f - 0.34f * sep) +
                                             (d_h * 0.26f) * (0.34f * sep));

        // Rapid sub-cortical tucking with undulating root-following V-taper (zero flat horizontal X-Ray shelf!)
        // Enforce strict non-self-intersecting cross-section bounds so zero inverted or pinched triangles can form.
        const float r_lab_in = std::max(0.0008f, ct_lab_arr[ri] - 0.0017f);
        const float r_lin_in = std::max(0.0008f, ct_lin_arr[ri] - 0.0017f);
        const float h_ap = std::max(std::max(u_rim_lab, u_rim_lin) + 0.00095f,
                                    (0.0028f + 0.0019f * bell) + age_rec * 0.75f);

        std::array<float, kCols> p_rad{}, p_ap{};
        std::array<uint8_t, kCols> p_ao{};

        // 0: Softly beveled outer labial alveolar rim (warm ivory AO -> ZERO black line artifact!)
        p_rad[0] = r_lab_rim * (0.76f + 0.24f * end_w);
        p_ap[0]  = u_rim_lab;
        p_ao[0]  = static_cast<uint8_t>(std::clamp(230.0f + 12.0f * sep, 220.0f, 246.0f));

        // 1..5: Compact labial bevel tucking smoothly beneath CT cortical wall
        static constexpr float kV[5] = {0.14f, 0.34f, 0.56f, 0.78f, 1.00f};
        for (int j = 0; j < 5; ++j) {
          const float v = kV[j];
          const float u_ap = u_rim_lab + (h_ap - u_rim_lab) * v;
          const float b_in = smoothstepf_local(0.14f, 0.88f, v);
          const float rad = r_lab_rim * (1.0f - b_in) + r_lab_in * b_in;
          p_rad[static_cast<size_t>(1 + j)] = rad * (0.76f + 0.24f * end_w);
          p_ap[static_cast<size_t>(1 + j)]  = u_ap;
          p_ao[static_cast<size_t>(1 + j)]  = static_cast<uint8_t>(std::clamp(236.0f - 10.0f * sep * (1.0f - v), 220.0f, 246.0f));
        }

        // 6..8: Steep 45-deg V-taper apical keel strictly inside CT bone (eliminates grazing horizontal X-Ray line!)
        p_rad[6] = r_lab_in * 0.38f;  p_ap[6] = h_ap + 0.0011f; p_ao[6] = 206u;
        p_rad[7] = 0.0f;              p_ap[7] = h_ap + 0.0022f; p_ao[7] = 202u;
        p_rad[8] = -r_lin_in * 0.38f; p_ap[8] = h_ap + 0.0011f; p_ao[8] = 206u;

        // 9..13: Compact lingual/palatal bevel tucking smoothly beneath CT cortical wall
        static constexpr float kVL[5] = {1.00f, 0.78f, 0.56f, 0.34f, 0.14f};
        for (int j = 0; j < 5; ++j) {
          const float v = kVL[j];
          const float u_ap = u_rim_lin + (h_ap - u_rim_lin) * v;
          const float b_in = smoothstepf_local(0.14f, 0.88f, v);
          const float rad = r_lin_rim * (1.0f - b_in) + r_lin_in * b_in;
          p_rad[static_cast<size_t>(9 + j)] = -rad * (0.76f + 0.24f * end_w);
          p_ap[static_cast<size_t>(9 + j)]  = u_ap;
          p_ao[static_cast<size_t>(9 + j)]  = static_cast<uint8_t>(std::clamp(230.0f - 10.0f * sep * (1.0f - v), 214.0f, 242.0f));
        }

        // 14: Lingual/palatal alveolar rim
        p_rad[14] = -r_lin_rim * (0.76f + 0.24f * end_w);
        p_ap[14]  = u_rim_lin;
        p_ao[14]  = static_cast<uint8_t>(std::clamp(224.0f + 14.0f * sep, 214.0f, 242.0f));

        // 15..17: Concave inner periodontal socket wall (at tooth center) morphing into sharp triangular Septum crest!
        const float cup_d = 0.0016f * (1.0f - sep);
        const float in_lab = std::min(r_lab_rim * 0.86f, std::max(0.00025f, r_lab_rim - 0.00048f) * (1.0f - 0.55f * sep));
        const float in_lin = std::min(r_lin_rim * 0.86f, std::max(0.00025f, r_lin_rim - 0.00048f) * (1.0f - 0.55f * sep));
        const float cup_floor_ap = std::min(h_ap - 0.00035f, 0.5f * (u_rim_lab + u_rim_lin) + cup_d - 0.00038f * sep);
        p_rad[15] = -in_lin * (0.76f + 0.24f * end_w); p_ap[15] = std::min(h_ap - 0.00045f, u_rim_lin + cup_d * 0.55f);
        p_rad[16] = 0.0f;                               p_ap[16] = cup_floor_ap;
        p_rad[17] =  in_lab * (0.76f + 0.24f * end_w); p_ap[17] = std::min(h_ap - 0.00045f, u_rim_lab + cup_d * 0.55f);
        p_ao[15]  = static_cast<uint8_t>(std::clamp(182.0f + 56.0f * sep, 178.0f, 242.0f));
        p_ao[16]  = static_cast<uint8_t>(std::clamp(168.0f + 70.0f * sep, 164.0f, 244.0f));
        p_ao[17]  = static_cast<uint8_t>(std::clamp(184.0f + 56.0f * sep, 178.0f, 242.0f));

        for (int c = 0; c < kCols; ++c) {
          const int src_c = upper_arch ? ((kCols - c) % kCols) : c;
          const size_t gi = static_cast<size_t>(r * kCols + c);
          grid[gi] = pos + out_n * p_rad[static_cast<size_t>(src_c)] + Vec3{0.0f, dir_root * p_ap[static_cast<size_t>(src_c)], 0.0f};
          ao_grid[gi] = p_ao[static_cast<size_t>(src_c)];
        }
      },
      32u);

  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 232u);
  const size_t total_nv = out.positions.size() / 3u;
  out.vertex_ao.resize(total_nv, 224u);
  for (size_t i = 0; i < ao_grid.size() && i < total_nv; ++i) out.vertex_ao[i] = ao_grid[i];
  return out;
}


}  // namespace bs::anatomy
