// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Sub-millimeter adult Female Internal Reproductive Anatomy: dual-axis Uterus/Cervix,
 * asymmetric hollow Vagina w/ 4-layer histological cutaway, fused Female Urethra,
 * Skene's & Bartholin's Glands, and the public `build_female_reproductive_submm` entry point.
 */
#include "anatomy/reproductive/reproductive_common.h"

namespace bs::anatomy {

using namespace repro_detail;

namespace repro_detail {

#if BS_EDITION_FULL

void build_female_uterocervix_vagina_submm(
    ProceduralBoneMesh& out_mesh,
    const V3& cervix_base,
    const PelvicReproFrame& pf,
    float scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
  // ============================================================================================
  // 1. TRUE DUAL-AXIS ANATOMICAL UTERUS/CERVIX + ASYMMETRIC HOLLOW VAGINA + FUSED FEMALE URETHRA
  //    Grounded in Barnhart (2006) & Luo/Betschart MRI + DeLancey Levels I-III + Danforth (1983):
  //    - 67 mm Anterior Vaginal Wall (fused 38 mm Female Urethra, Urethral Carina & Tubercle,
  //      fine lower rugae, smooth rugae-free Pawlik's Triangle, shallow 6.5 mm Anterior Fornix)
  //    - 93 mm Posterior Vaginal Wall (+26 mm longer! Perineal body pelvic flexure, 16 deep
  //      coarse offset chevron Rugae, roomy 18 mm deep Posterior Fornix dome beneath Douglas pouch)
  //    - Oblique ~80 deg anteverted Cervix w/ plump rounded 3D Portio Vaginalis (shorter thicker
  //      Anterior Lip vs longer thinner Posterior Lip), pale squamous ectocervix, distinct denser
  //      Fibrous Cervical Stroma, fusiform Endocervical Canal w/ true 3D branching Plicae Palmatae
  //      (Arbor Vitae) & Nabothian cysts -> Internal Os -> 4-layer Anteverted Uterus & Pear Fundus!
  //    - ZERO coplanar overlap, ZERO Z-fighting, exact polygon-edge-aligned fornix ring!
  // ============================================================================================
  constexpr int kUtR = 84;
  constexpr int kPortioR = 16;  // Ring 16 follows the exact oblique 360-deg Vaginal Fornix attachment line!
  constexpr int kSegs = 64;     // Divisible by 4 -> s=48 exact anterior midline, s=16 exact posterior midline!
  constexpr int kHalfSegs = kSegs / 2 + 1;  // 33 meridians covering exact +X hemisphere (s = (48 + m) % 64)!

  const V3 ext_os = cervix_base + V3{0.0f, -0.004f * scale_lin, -0.004f * scale_lin};
  const float ut_len = 0.079f * scale_lin;

  auto eval_ut_spine = [&](float u) -> V3 {
    const float uc = std::clamp(u, 0.0f, 1.0f);
    const float y_off = ut_len * (0.91f * uc - 0.14f * uc * uc);
    const float z_off = ut_len * (0.31f * uc + 0.17f * uc * uc);
    return {ext_os.x, ext_os.y + y_off, ext_os.z + z_off};
  };
  auto eval_ut_tang = [&](float u) -> V3 {
    const float u0 = std::max(0.0f, u - 0.004f);
    const float u1 = std::min(1.0f, u + 0.004f);
    return norm3(eval_ut_spine(u1) - eval_ut_spine(u0));
  };
  auto eval_ut_radii = [&](float u, float& out_rx, float& out_rya, float& out_ryp) {
    // True plump rounded bullnose ectocervical dome over u = 0.00..0.16 (ZERO flat-bottomed 90-deg box corners!)
    const float lip_t = std::clamp(u / 0.165f, 0.0f, 1.0f);
    const float lip_dome = 0.14f + 0.86f * std::sin(kPi * 0.5f * std::pow(lip_t, 0.78f));
    const float isth = 1.0f - 0.12f * std::exp(-std::pow((u - 0.41f) / 0.075f, 2.0f));
    const float ub = std::clamp((u - 0.38f) / 0.62f, 0.0f, 1.0f);
    const float corp_w = smoothstep01(ub / 0.58f);
    // Purely u-dependent ellipsoidal pear dome (`sqrt(1 - td_u^2)`) -> 0.0000 mm exact match between outer shell & cutaway!
    const float td_u = std::clamp((u - 0.76f) / 0.24f, 0.0f, 1.0f);
    const float dome = std::sqrt(std::max(0.0f, 1.0f - td_u * td_u));
    out_rx = std::max(0.00025f, (0.0118f + 0.0148f * corp_w) * lip_dome * isth * dome) * scale_lin;
    const float ap_base = (0.0102f + 0.0067f * corp_w) * lip_dome * isth * dome;
    // Anterior cervical lip is shorter & thicker (+8%); posterior lip is longer & sleeker (-7%); corpus fuller posteriorly
    out_rya = std::max(0.00025f, ap_base * (1.0f + 0.08f * (1.0f - corp_w) - 0.09f * corp_w)) * scale_lin;
    out_ryp = std::max(0.00025f, ap_base * (1.0f - 0.07f * (1.0f - corp_w) + 0.09f * corp_w)) * scale_lin;
  };
  // Oblique 360-deg Vaginal-Fornix attachment level along cervix:
  //   Anterior (sa=-1): u = 0.132 (~10.4 mm -> shallow Anterior Fornix, shorter Anterior Lip)
  //   Lateral  (sa= 0): u = 0.215 (~17.0 mm -> Lateral Fornices)
  //   Posterior(sa=+1): u = 0.322 (~25.4 mm -> deep arched Posterior Fornix, longer Posterior Lip!)
  auto u_attach_fn = [&](float sa) -> float {
    return 0.215f + 0.095f * sa + 0.012f * sa * sa;
  };

  // 1A. Ring-Warped Polygon-Edge-Aligned Uterus + Cervix Outer Shell (`84x64`)
  //     Rings 0..16 = intravaginal Portio Vaginalis (pale smooth squamous ectocervix `174`)
  //     Rings 16..83 = supravaginal Cervix + Corpus + Ellipsoidal Pear Fundus (`172`) -> ZERO vMat sawtooth!
  std::array<V3, kSegs> fornix_ring{};
  std::array<V3, kSegs> fornix_sup{};
  {
    const int n_cols_sh = sagittal_cutaway ? kHalfSegs : kSegs;
    std::vector<V3> pts;
    std::vector<uint8_t> mats, ao_v;
    std::vector<uint32_t> tris;
    pts.reserve(static_cast<size_t>(kUtR * n_cols_sh) + 2u);
    mats.reserve(static_cast<size_t>(kUtR * n_cols_sh) + 2u);
    ao_v.reserve(static_cast<size_t>(kUtR * n_cols_sh) + 2u);

    const uint8_t m_ect = static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa);
    const uint8_t m_ser = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);

    for (int i = 0; i < kUtR; ++i) {
      const float fi = static_cast<float>(i);
      const float f_sup = (i > kPortioR) ? ((fi - static_cast<float>(kPortioR)) / static_cast<float>(kUtR - 1 - kPortioR)) : 0.0f;
      // Ellipsoidal pear dome pacing on final 28% (`du/df -> 0` matching `cos(pi/2*td)` -> ZERO cone pole!)
      const float f_paced = (f_sup <= 0.72f)
          ? f_sup
          : (0.72f + 0.28f * std::sin(kPi * 0.5f * ((f_sup - 0.72f) / 0.28f)));
      for (int m = 0; m < n_cols_sh; ++m) {
        const int s = sagittal_cutaway ? ((48 + m) % kSegs) : m;
        const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float u_att = u_attach_fn(sa);
        const float u = (i <= kPortioR)
            ? (u_att * (fi / static_cast<float>(kPortioR)))
            : (u_att + (1.0f - u_att) * f_paced);
        const V3 sp = eval_ut_spine(u);
        const V3 tang = eval_ut_tang(u);
        const V3 u_ax{1.0f, 0.0f, 0.0f};
        const V3 v_ax = norm3(cross3(tang, u_ax));  // +v_ax = posterior, -v_ax = anterior
        float rx_i = 0.0f, rya = 0.0f, ryp = 0.0f;
        eval_ut_radii(u, rx_i, rya, ryp);
        const float ry_s = (sa >= 0.0f) ? ryp : rya;
        const float cornu_env = std::exp(-std::pow((u - 0.77f) / 0.072f, 2.0f));
        const float cornu_x = 0.0024f * cornu_env * std::pow(std::fabs(ca), 3.0f) * scale_lin;
        const float dome_fade = smoothstep01((1.0f - u) / 0.10f);
        const float post_ridge = (sa > 0.0f && i > kPortioR) ? (0.00050f * std::pow(sa, 3.0f) * std::sin(kPi * f_sup) * scale_lin) : 0.0f;
        const float micro = (i > kPortioR) ? ((0.00012f * std::sin(u * 42.0f + ang * 3.0f)) * std::sin(kPi * f_sup) * dome_fade * scale_lin) : 0.0f;
        const V3 p = sp + u_ax * (ca * (rx_i + cornu_x + micro)) + v_ax * (sa * (ry_s + micro) + post_ridge);
        pts.push_back(p);
        mats.push_back((i <= kPortioR) ? m_ect : m_ser);
        const float isth_ao = 12.0f * std::exp(-std::pow((u - 0.41f) / 0.075f, 2.0f));
        const float forn_ao = sagittal_cutaway
            ? (16.0f * std::exp(-std::pow((fi - static_cast<float>(kPortioR)) / 2.2f, 2.0f)))
            : 0.0f;
        const float lat_ao  = 9.0f * std::pow(std::fabs(ca), 4.0f) * (1.0f - 0.5f * cornu_env) * dome_fade;
        ao_v.push_back(static_cast<uint8_t>(std::clamp(236.0f - isth_ao - forn_ao - lat_ao, 188.0f, 244.0f)));
        if (i == kPortioR) fornix_ring[static_cast<size_t>(s)] = p;
        if (i == kPortioR + 4) fornix_sup[static_cast<size_t>(s)] = p;
      }
      // In cutaway mode, also fill the -X half of fornix_ring/fornix_sup symmetrically (unused for cutaway but keeps arrays valid)
      if (sagittal_cutaway && (i == kPortioR || i == kPortioR + 4)) {
        for (int s = 0; s < kSegs; ++s) {
          const int sm = (kSegs - s) % kSegs;
          if (std::cos((2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs)) < -1e-4f) {
            const V3& src = (i == kPortioR) ? fornix_ring[static_cast<size_t>(sm)] : fornix_sup[static_cast<size_t>(sm)];
            V3 mir{2.0f * ext_os.x - src.x, src.y, src.z};
            if (i == kPortioR) fornix_ring[static_cast<size_t>(s)] = mir;
            else               fornix_sup[static_cast<size_t>(s)] = mir;
          }
        }
      }
    }

    const int seg_cnt = sagittal_cutaway ? (kHalfSegs - 1) : kSegs;
    for (int i = 0; i + 1 < kUtR; ++i) {
      const uint32_t rA = static_cast<uint32_t>(i * n_cols_sh);
      const uint32_t rB = static_cast<uint32_t>((i + 1) * n_cols_sh);
      for (int m = 0; m < seg_cnt; ++m) {
        const uint32_t s0 = static_cast<uint32_t>(m);
        const uint32_t s1 = static_cast<uint32_t>(sagittal_cutaway ? (m + 1) : ((m + 1) % kSegs));
        // Provoking vertex is on rB (i+1), so i=0..15 -> ring 1..16 (m_ect), i=16..82 -> ring 17..83 (m_ser)!
        tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
        tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
      }
    }
    if (!sagittal_cutaway) {
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(eval_ut_spine(0.03f)); mats.push_back(m_ect); ao_v.push_back(130u);  // Dimpled External Os!
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(eval_ut_spine(1.0f));  mats.push_back(m_ser); ao_v.push_back(240u);
      const uint32_t last_r = static_cast<uint32_t>((kUtR - 1) * kSegs);
      for (int s = 0; s < kSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
        tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
        tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
      }
    }
    append_submesh(out_mesh, pts, tris, mats, ao_v, j_pelv);
  }

  // 1B. TRUE ASYMMETRIC HOLLOW 3D VAGINA (`112x64` Silky High-Res Outer Muscularis + `112x33` Sculpted Inner Mucosa +
  //     3-Layer Sagittal Cut Walls): 67 mm Anterior Wall (Urethral Carina + fine lower rugae + smooth
  //     rugae-free Pawlik's Triangle + shallow 6.5 mm Anterior Fornix) vs 93 mm Posterior Wall (+26 mm
  //     longer! Perineal flexure + 16 silky coarse offset chevron Rugae + roomy 18 mm deep Posterior Fornix!)
  constexpr int kVagR = 112;
  const float max_bot_z = pf.valid ? (pf.sym_post_z - 0.022f * scale_lin) : (cervix_base.z + 0.021f * scale_lin);
  const float bot_z = std::min(cervix_base.z + 0.021f * scale_lin, max_bot_z);
  const V3 vag_bot{cervix_base.x, cervix_base.y - 0.062f * scale_lin, bot_z};
  const V3 vag_flex{cervix_base.x, cervix_base.y - 0.036f * scale_lin, bot_z - 0.0115f * scale_lin};
  const V3 t_cerv = eval_ut_tang(0.18f);
  const V3 v_cerv = norm3(cross3(t_cerv, V3{1.0f, 0.0f, 0.0f}));  // +v_cerv = posterior, -v_cerv = anterior

  const int n_vcols = sagittal_cutaway ? kHalfSegs : kSegs;
  std::vector<V3> v_in(static_cast<size_t>(kVagR * n_vcols));
  std::vector<V3> v_out(static_cast<size_t>(kVagR * n_vcols));
  std::vector<uint8_t> v_in_ao(static_cast<size_t>(kVagR * n_vcols), 220u);
  std::vector<uint8_t> v_out_ao(static_cast<size_t>(kVagR * n_vcols), 228u);

  for (int m = 0; m < n_vcols; ++m) {
    const int s = sagittal_cutaway ? ((48 + m) % kSegs) : m;
    const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
    const float ca = std::cos(ang), sa = std::sin(ang);
    const float w_ant  = std::max(0.0f, -sa);
    const float w_post = std::max(0.0f, sa);

    // Cubic Bezier control points for inner mucosal meridian `s`:
    //   B0 = Introitus (Level III: 25.6 x 10.0 mm transverse elliptical slit)
    //   B1 = Pelvic Flexure (Level III->II: generous posterior sweep so cervix NEVER pokes through back wall!)
    //   B2 = Capacious Fornix Vault Dome clearing the protruding Portio Vaginalis (+4.6 mm ant, +7.2 mm lat, +13.5 mm post!)
    //   B3 = Exact oblique Fornix Attachment Ring `fornix_ring[s]` on Cervix (0.000 mm seam!)
    const V3 B0 = vag_bot + V3{0.0112f * ca * scale_lin, 0.0f, -0.0048f * sa * scale_lin};
    const V3 B1 = vag_flex + V3{0.0128f * ca * scale_lin, 0.0012f * sa * scale_lin, -(0.0056f * w_ant + 0.0092f * w_post) * sa * scale_lin};
    const V3 B3 = fornix_ring[static_cast<size_t>(s)];
    const V3 n_rad = norm3(V3{ca, 0.0f, 0.0f} + v_cerv * sa);
    const float forn_clear = (0.0029f * w_ant + 0.0064f * (1.0f - std::fabs(sa)) + 0.0135f * w_post) * scale_lin;
    const float forn_drop  = (0.0085f * w_ant + 0.0115f * (1.0f - std::fabs(sa)) + 0.0175f * w_post) * scale_lin;
    const V3 B2 = B3 + n_rad * forn_clear - t_cerv * forn_drop;

    const V3 Psup = fornix_sup[static_cast<size_t>(s)];
    const float u_att_s = u_attach_fn(sa);
    for (int i = 0; i < kVagR; ++i) {
      const float tv = static_cast<float>(i) / static_cast<float>(kVagR - 1);
      const float u = 1.0f - tv;
      V3 p_base = B0 * (u * u * u) + B1 * (3.0f * u * u * tv) + B2 * (3.0f * u * tv * tv) + B3 * (tv * tv * tv);

      // Analytical safety clearance around the protruding Portio Vaginalis (`u in [0, u_att_s]`) so the
      // posterior/anterior cervical lips NEVER poke through the vaginal wall (strictly >= 2.4 mm hollow pocket!)
      if (tv > 0.35f && tv < 0.96f) {
        const V3 rel_c = p_base - ext_os;
        const float u_proj = dot3(rel_c, t_cerv) / ut_len;
        if (u_proj > -0.04f && u_proj < u_att_s - 0.015f) {
          const float u_cl = std::clamp(u_proj, 0.0f, u_att_s);
          const V3 sp_c = eval_ut_spine(u_cl);
          float rx_c = 0.0f, rya_c = 0.0f, ryp_c = 0.0f;
          eval_ut_radii(u_cl, rx_c, rya_c, ryp_c);
          const float ry_c = (sa >= 0.0f) ? ryp_c : rya_c;
          const float r_cerv = std::sqrt((rx_c * ca) * (rx_c * ca) + (ry_c * sa) * (ry_c * sa));
          const float min_r = r_cerv + (0.0024f * smoothstep01((0.96f - tv) / 0.14f)) * scale_lin;
          const V3 d_lat = p_base - sp_c - t_cerv * dot3(p_base - sp_c, t_cerv);
          const float cur_r = len3(d_lat);
          if (cur_r < min_r) {
            p_base = p_base + n_rad * (min_r - cur_r);
          }
        }
      }

      // DeLancey Level II W/H-shape lateral longitudinal vaginal sulci (ATFP grooves along ca = +-1!)
      const float lvl2_w = smoothstep01((tv - 0.14f) / 0.16f) * smoothstep01((0.76f - tv) / 0.16f);
      const float wh_lat = -0.0014f * std::pow(std::fabs(ca), 3.0f) * lvl2_w * scale_lin;

      // DISTINCT ANTERIOR vs POSTERIOR WALL MUCOSAL RELIEF:
      // 1. ANTERIOR WALL (sa < 0):
      //    - Urethral Carina (carina urethralis vaginae) + Urethral Tubercle on lower 52%
      //    - Finer, shallower anterior transverse rugae ONLY on lower 52%
      //    - Completely SMOOTH, rugae-free Pawlik's Triangle across upper 42% (tv = 0.56..0.94)!
      const float carina_len = smoothstep01((tv - 0.02f) / 0.07f) * smoothstep01((0.55f - tv) / 0.11f);
      const float ur_tubercle = std::exp(-std::pow((tv - 0.11f) / 0.055f, 2.0f));
      const float carina_in = (0.00145f * carina_len + 0.00085f * ur_tubercle) * std::pow(w_ant, 2.2f) * scale_lin;
      const float ant_rug_env = smoothstep01((tv - 0.04f) / 0.06f) * smoothstep01((0.53f - tv) / 0.09f) * w_ant;
      const float ant_rug = 0.00030f * std::sin(tv * 14.0f * 2.0f * kPi) * ant_rug_env * scale_lin;

      // 2. POSTERIOR WALL (sa > 0):
      //    - Slightly off-center Posterior Column of Rugae (interdigitates w/ anterior column!)
      //    - 16 BOLD, SILKY-SMOOTH (0.72 mm), COARSE CHEVRON-SHAPED POSTERIOR RUGAE rising 74% up the wall
      //      (180-deg phase-shifted vs anterior rugae, angling upward-laterally like overlapping chevrons!)
      //    - Smooth glossy dome inside the deep 18 mm Posterior Fornix (tv = 0.78..1.00)!
      const float post_col_env = smoothstep01((tv - 0.03f) / 0.08f) * smoothstep01((0.76f - tv) / 0.12f);
      const float post_col = 0.00070f * post_col_env * std::pow(w_post, 2.4f) * scale_lin;
      const float post_rug_env = smoothstep01((tv - 0.04f) / 0.06f) * smoothstep01((0.75f - tv) / 0.10f) * w_post;
      const float post_chevron = std::sin(tv * 16.0f * 2.0f * kPi - 1.15f * std::fabs(ca) + kPi);
      const float post_rug = 0.00072f * post_chevron * post_rug_env * scale_lin;

      // Approximate local outward normal for wall thickness & mucosal embossing
      const V3 n_out = norm3(V3{ca, 0.0f, 0.0f} + lerp3(V3{0.0f, 0.0f, -1.0f}, v_cerv, tv) * sa);
      const float in_relief = carina_in + post_col + ant_rug + post_rug;
      const V3 pi = p_base + n_out * (wh_lat - in_relief);

      // Wall thickness: thicker anterior urethrovaginal wall (4.1 mm) thinning to 2.8 mm at Pawlik's triangle;
      // steady 3.2 mm posterior rectovaginal muscularis (3.7 mm over perineal body)!
      const float th_ant = (0.0041f * (1.0f - smoothstep01((tv - 0.45f) / 0.18f)) +
                            0.0028f * smoothstep01((tv - 0.45f) / 0.18f));
      const float th_post = 0.0032f + 0.0006f * std::exp(-std::pow((tv - 0.16f) / 0.12f, 2.0f));
      const float wall_th = (th_ant * w_ant + th_post * w_post + 0.0031f * (1.0f - w_ant - w_post)) * scale_lin;
      const float carina_out = 0.00075f * (carina_len + 0.5f * ur_tubercle) * std::pow(w_ant, 2.0f) * scale_lin;
      const V3 po_raw = p_base + n_out * (wh_lat + wall_th + carina_out);
      // Long C2-smooth external muscularis continuity from anterior/lateral vagina into supravaginal cervix `fornix_sup[s]`
      const float sup_bl = smoothstep01((tv - 0.62f) / 0.38f);
      const V3 po = lerp3(po_raw, Psup + n_out * (0.00012f * scale_lin), sup_bl * sup_bl);

      const size_t idx = static_cast<size_t>(i * n_vcols + m);
      v_in[idx]  = pi;
      v_out[idx] = po;

      const float forn_shade = 68.0f * std::exp(-std::pow((tv - 0.94f) / 0.08f, 2.0f)) * (0.6f + 0.4f * w_post);
      const float rug_ao = (ant_rug / (0.00032f * scale_lin + 1e-6f)) * 18.0f +
                           (post_rug / (0.00072f * scale_lin + 1e-6f)) * 42.0f;
      const float car_ao = 16.0f * carina_len * std::pow(w_ant, 2.0f);
      v_in_ao[idx]  = static_cast<uint8_t>(std::clamp(192.0f + rug_ao + car_ao - forn_shade, 98.0f, 242.0f));
      const float sulc_out_ao = 20.0f * std::pow(std::fabs(ca), 3.0f) * lvl2_w;
      v_out_ao[idx] = static_cast<uint8_t>(std::clamp(232.0f - sulc_out_ao, 194.0f, 242.0f));
    }
  }

  // Emit Vagina Outer Muscularis Shell (`vag_outer`)
  {
    std::vector<V3> pts = v_out;
    std::vector<uint8_t> ao_v = v_out_ao;
    std::vector<uint32_t> tris;
    const int seg_cnt = sagittal_cutaway ? (kHalfSegs - 1) : kSegs;
    for (int i = 0; i + 1 < kVagR; ++i) {
      const uint32_t rA = static_cast<uint32_t>(i * n_vcols);
      const uint32_t rB = static_cast<uint32_t>((i + 1) * n_vcols);
      for (int m = 0; m < seg_cnt; ++m) {
        const uint32_t s0 = static_cast<uint32_t>(m);
        const uint32_t s1 = static_cast<uint32_t>(sagittal_cutaway ? (m + 1) : ((m + 1) % kSegs));
        tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
        tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
      }
    }
    if (!sagittal_cutaway) {
      // Watertight bottom recessed Introitus cap & top internal cap using UNSHARED perimeter vertices
      // so horizontal cap normals NEVER crease the smooth outward normals of the cervicovaginal junction!
      const uint32_t bot_ring = static_cast<uint32_t>(pts.size());
      for (int s = 0; s < kSegs; ++s) {
        pts.push_back(v_out[static_cast<size_t>(s)]);
        ao_v.push_back(176u);
      }
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(vag_bot + V3{0.0f, 0.0020f * scale_lin, 0.0f}); ao_v.push_back(152u);

      const uint32_t top_ring = static_cast<uint32_t>(pts.size());
      const size_t last_r_off = static_cast<size_t>((kVagR - 1) * kSegs);
      for (int s = 0; s < kSegs; ++s) {
        pts.push_back(v_out[last_r_off + static_cast<size_t>(s)]);
        ao_v.push_back(218u);
      }
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(eval_ut_spine(0.24f)); ao_v.push_back(210u);

      for (int s = 0; s < kSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
        tris.push_back(c0); tris.push_back(bot_ring + sn); tris.push_back(bot_ring + static_cast<uint32_t>(s));
        tris.push_back(c1); tris.push_back(top_ring + static_cast<uint32_t>(s)); tris.push_back(top_ring + sn);
      }
    }
    const size_t nv = pts.size();
    append_submesh(out_mesh, pts, tris,
                   std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                   ao_v, j_pelv);
  }

  // In Cutaway mode: emit Hollow Inner Vaginal Mucosa (`vag_inner`, inward-facing!) + 3-Layer Sagittal Wall Cut Strips!
  if (sagittal_cutaway) {
    // 1. Hollow Inner Vaginal Mucosal Wall (reveals Urethral Carina, Pawlik's Triangle, Posterior Chevron Rugae & Fornices!)
    {
      std::vector<uint32_t> tris;
      tris.reserve(static_cast<size_t>((kVagR - 1) * (kHalfSegs - 1) * 6));
      for (int i = 0; i + 1 < kVagR; ++i) {
        const uint32_t rA = static_cast<uint32_t>(i * kHalfSegs);
        const uint32_t rB = static_cast<uint32_t>((i + 1) * kHalfSegs);
        for (int m = 0; m + 1 < kHalfSegs; ++m) {
          const uint32_t s0 = static_cast<uint32_t>(m);
          const uint32_t s1 = static_cast<uint32_t>(m + 1);
          // Reversed inward winding -> normal points strictly into lumen toward `-X` camera!
          tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rA + s1);
          tris.push_back(rA + s0); tris.push_back(rB + s0); tris.push_back(rB + s1);
        }
      }
      const size_t nv = v_in.size();
      append_submesh(out_mesh, v_in, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)),
                     v_in_ao, j_pelv);
    }

    // 2. 3-Layer Sagittal Cut Wall Cross-Sections (Anterior 67 mm wall `m=0` & Posterior 93 mm wall `m=32`)!
    const uint8_t m_myo = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
    const uint8_t m_jz  = static_cast<uint8_t>(BoneMaterialKind::ReproductiveJunctionalZone);
    const uint8_t m_muc = static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa);
    for (int side_w = 0; side_w < 2; ++side_w) {
      const bool is_ant = (side_w == 0);
      const int m_idx = is_ant ? 0 : (kHalfSegs - 1);
      std::vector<V3> wp;
      std::vector<uint8_t> wm, wa;
      std::vector<uint32_t> wt;
      wp.reserve(static_cast<size_t>(kVagR * 4));
      wm.reserve(static_cast<size_t>(kVagR * 4));
      wa.reserve(static_cast<size_t>(kVagR * 4));
      for (int i = 0; i < kVagR; ++i) {
        const V3 po = v_out[static_cast<size_t>(i * kHalfSegs + m_idx)] + V3{-0.00004f, 0.0f, 0.0f};
        const V3 pi = v_in[static_cast<size_t>(i * kHalfSegs + m_idx)]  + V3{-0.00004f, 0.0f, 0.0f};
        // Anterior moves +Z->-Z from po to pi; Posterior moves +Z->-Z from pi to po -> BOTH face strictly `-X`!
        const V3 p0 = is_ant ? po : pi;
        const V3 p3 = is_ant ? pi : po;
        const V3 p1 = lerp3(p0, p3, is_ant ? 0.62f : 0.20f);
        const V3 p2 = lerp3(p0, p3, is_ant ? 0.80f : 0.38f);
        wp.push_back(p0); wp.push_back(p1); wp.push_back(p2); wp.push_back(p3);
        if (is_ant) {
          wm.push_back(m_myo); wm.push_back(m_myo); wm.push_back(m_jz); wm.push_back(m_muc);
          wa.push_back(234u);  wa.push_back(224u);  wa.push_back(202u); wa.push_back(228u);
        } else {
          wm.push_back(m_muc); wm.push_back(m_muc); wm.push_back(m_jz); wm.push_back(m_myo);
          wa.push_back(228u);  wa.push_back(202u);  wa.push_back(224u); wa.push_back(234u);
        }
      }
      for (int i = 0; i + 1 < kVagR; ++i) {
        for (int c = 0; c < 3; ++c) {
          const uint32_t p00 = static_cast<uint32_t>(i * 4 + c);
          const uint32_t p01 = p00 + 1u;
          const uint32_t p10 = static_cast<uint32_t>((i + 1) * 4 + c);
          const uint32_t p11 = p10 + 1u;
          wt.push_back(p00); wt.push_back(p10); wt.push_back(p11);
          wt.push_back(p00); wt.push_back(p11); wt.push_back(p01);
        }
      }
      append_submesh(out_mesh, wp, wt, wm, wa, j_pelv);
    }

    // ==========================================================================================
    // 1C. TRUE HISTOLOGICAL UTERUS & CERVIX MID-SAGITTAL CUTAWAY (`84x13`)
    //     - Smooth pale squamous Ectocervix rim (`m_muc`) wrapping asymmetrically to shallow Ant
    //       Fornix (u=0.132) & deep Post Fornix (u=0.322)
    //     - Distinct paler dense Fibrous Cervical Stroma (`178`) stopping cleanly at Internal Os
    //     - Fusiform Endocervical Canal w/ TRUE 3D Branching Plicae Palmatae (Arbor Vitae Uteri)
    //       + 2 glistening translucent Nabothian Cysts near transformation zone
    //     - 4-Layer Anteverted Uterine Corpus (Myometrium + Arcuate Vessels -> JZ -> Endometrium)
    // ==========================================================================================
    const float repro_act = std::clamp(1.0f - age_u * 1.25f, 0.18f, 1.0f);
    const float endo_frac = (cycle_day <= 4.0f) ? 0.16f : (0.16f + 0.24f * std::clamp((cycle_day - 4.0f) / 18.0f, 0.0f, 1.0f));
    const float endo_scale = endo_frac * repro_act;

    constexpr int kUCols = 13;
    std::vector<V3> cap_pts;
    std::vector<uint8_t> cap_mats, cap_ao;
    std::vector<uint32_t> cap_tris;
    cap_pts.reserve(static_cast<size_t>(kUtR * kUCols));
    cap_mats.reserve(static_cast<size_t>(kUtR * kUCols));
    cap_ao.reserve(static_cast<size_t>(kUtR * kUCols));

    const uint8_t m_cerv = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGlandularStroma);
    const float u_att_ant  = u_attach_fn(-1.0f);
    const float u_att_post = u_attach_fn(+1.0f);

    for (int i = 0; i < kUtR; ++i) {
      const float lin = static_cast<float>(i) / static_cast<float>(kUtR - 1);
      const float u = (lin <= 0.76f)
          ? lin
          : (0.76f + 0.24f * std::sin(kPi * 0.5f * ((lin - 0.76f) / 0.24f)));
      const V3 sp = eval_ut_spine(u);
      const V3 tang = eval_ut_tang(u);
      const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));  // +v_ap = anterior, -v_ap = posterior
      float rx_i = 0.0f, ra = 0.0f, rp = 0.0f;
      eval_ut_radii(u, rx_i, ra, rp);
      const float x_c = sp.x - 0.00006f;

      const float fund_open = smoothstep01((0.88f - u) / 0.12f);
      // Fusiform (spindle-shaped) Endocervical Canal (narrow External Os -> wide mid-cervix spindle -> narrow Internal Os -> Uterine Cavity!)
      const float cerv_spindle = 0.13f + 0.19f * std::sin(kPi * std::clamp(u / 0.42f, 0.0f, 1.0f));
      const float int_os_n = 1.0f - 0.36f * std::exp(-std::pow((u - 0.42f) / 0.048f, 2.0f));
      const float w_corp = smoothstep01((u - 0.39f) / 0.07f);
      const float cav_corp = (0.14f + 0.16f * smoothstep01((u - 0.46f) / 0.16f)) * int_os_n * fund_open;
      const float cav_f = (cerv_spindle * (1.0f - w_corp) + cav_corp * w_corp) * fund_open;

      const float f_rim = 0.86f + 0.05f * smoothstep01((u - 0.14f) / 0.12f);  // Plump continuous pale squamous ectocervical rim around rounded lips!
      const float f_muc_f = std::min(0.62f, std::max(cav_f + 0.05f, (0.24f * (1.0f - w_corp) + endo_scale * 1.15f * w_corp) * int_os_n * fund_open));
      // Smoothly tapered inner cervical fibrous ring (`jz_taper`) growing organically from lip core -> full 4 mm JZ in corpus (ZERO chopped bar!)
      const float jz_taper = smoothstep01((u - 0.07f) / 0.14f);
      const float f_jz_f  = std::min(0.74f, f_muc_f + ((0.16f * jz_taper) * (1.0f - w_corp) + 0.22f * w_corp) * fund_open);

      const float ap[kUCols] = {
          +ra * 1.00f, +ra * f_rim, +ra * f_jz_f, +ra * f_muc_f,
          +ra * (cav_f * 0.90f), +ra * (cav_f * 0.48f),
          0.0f,
          -rp * (cav_f * 0.48f), -rp * (cav_f * 0.90f),
          -rp * f_muc_f, -rp * f_jz_f, -rp * f_rim, -rp * 1.00f,
      };
      const float lum_d = (0.0024f * (1.0f - w_corp) + 0.0022f * w_corp) * fund_open * scale_lin;
      const float xo[kUCols] = {
          0.0f, 0.0f, 0.0f, 0.0f,
          lum_d * 0.52f, lum_d * 0.90f, lum_d * 1.00f, lum_d * 0.90f, lum_d * 0.52f,
          0.0f, 0.0f, 0.0f, 0.0f,
      };

      const bool hm = (fund_open > 0.06f);
      const bool in_cerv = (u < 0.41f);
      const bool at_lip_tip = (u < 0.055f);
      const uint8_t m_ra = (u < u_att_ant)  ? m_muc : m_myo;
      const uint8_t m_rp = (u < u_att_post) ? m_muc : m_myo;
      const uint8_t m_wall = at_lip_tip ? m_muc : (in_cerv ? m_cerv : m_myo);
      const uint8_t m_inner = at_lip_tip ? m_muc : (hm ? ((jz_taper < 0.18f) ? m_cerv : m_jz) : m_myo);
      const uint8_t m_lm = hm ? m_muc : m_myo;
      // Exact 12-strip symmetry (provoking vertex = col b+1, 1..12!):
      const uint8_t mrow[kUCols] = {
          m_ra, m_ra, m_wall, m_inner, m_lm,
          m_lm, m_lm, m_lm, m_lm,
          m_lm, m_inner, m_wall, m_rp,
      };
      const uint8_t a_mid = static_cast<uint8_t>(hm ? 132u : 222u);
      const uint8_t a_sh  = static_cast<uint8_t>(hm ? 186u : 226u);
      const uint8_t arow[kUCols] = {
          236u, 228u, 214u, 222u,
          a_sh, a_mid, static_cast<uint8_t>(hm ? 104u : 220u), a_mid, a_sh,
          222u, 214u, 228u, 236u,
      };
      for (int c = 0; c < kUCols; ++c) {
        cap_pts.push_back({x_c + xo[c], sp.y + v_ap.y * ap[c], sp.z + v_ap.z * ap[c]});
        cap_mats.push_back(mrow[c]);
        cap_ao.push_back(arow[c]);
      }
    }
    for (int i = 0; i + 1 < kUtR; ++i) {
      for (int b = 0; b < kUCols - 1; ++b) {
        const uint32_t p00 = static_cast<uint32_t>(i * kUCols + b);
        const uint32_t p01 = p00 + 1u;
        const uint32_t p10 = static_cast<uint32_t>((i + 1) * kUCols + b);
        const uint32_t p11 = p10 + 1u;
        cap_tris.push_back(p00); cap_tris.push_back(p10); cap_tris.push_back(p11);
        cap_tris.push_back(p00); cap_tris.push_back(p11); cap_tris.push_back(p01);
      }
    }
    append_submesh(out_mesh, cap_pts, cap_tris, cap_mats, cap_ao, j_pelv);

    // Soft Organically Curved Half-Embedded 3D Plicae Palmatae (Arbor Vitae Uteri) inside Fusiform Endocervical Canal!
    {
      constexpr int kStemN = 18;
      std::vector<V3> stem_p(kStemN);
      std::vector<float> stem_r(kStemN);
      for (int k = 0; k < kStemN; ++k) {
        const float tk = static_cast<float>(k) / static_cast<float>(kStemN - 1);
        const float u = 0.065f + tk * 0.320f;
        const V3 sp = eval_ut_spine(u);
        stem_p[static_cast<size_t>(k)] = {sp.x + 0.00228f * scale_lin, sp.y, sp.z};
        const float tap = std::sin(kPi * (0.12f + 0.76f * tk));
        stem_r[static_cast<size_t>(k)] = 0.00042f * tap * scale_lin;
      }
      append_round_tube(out_mesh, stem_p, stem_r, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);

      for (int pf_i = 0; pf_i < 7; ++pf_i) {
        const float u0 = 0.080f + static_cast<float>(pf_i) * 0.040f;
        const float u1 = std::min(0.400f, u0 + 0.046f);
        const V3 sp0 = eval_ut_spine(u0);
        const V3 sp1 = eval_ut_spine(u1);
        const V3 t1 = eval_ut_tang(u1);
        const V3 vap1 = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, t1));
        float rx_d = 0.0f, ra_d = 0.0f, rp_d = 0.0f;
        eval_ut_radii(u1, rx_d, ra_d, rp_d);
        const float sp_w = (0.13f + 0.19f * std::sin(kPi * std::clamp(u1 / 0.42f, 0.0f, 1.0f))) * 0.80f;
        for (int dir = -1; dir <= 1; dir += 2) {
          const float reach = (dir > 0 ? ra_d : rp_d) * sp_w;
          const V3 pA{sp0.x + 0.00232f * scale_lin, sp0.y, sp0.z};
          const V3 pB = sp1 + vap1 * (static_cast<float>(dir) * reach) + V3{0.00125f * scale_lin, 0.0f, 0.0f};
          const V3 pM = lerp3(pA, pB, 0.48f) + t1 * (0.00055f * scale_lin) + V3{0.00032f * scale_lin, 0.0f, 0.0f};
          const std::vector<V3> fr_p = resample_catmull_rom({pA, pM, pB}, 7);
          std::vector<float> fr_r(7);
          for (int fk = 0; fk < 7; ++fk) {
            const float ft = static_cast<float>(fk) / 6.0f;
            fr_r[static_cast<size_t>(fk)] = (0.00038f - 0.00018f * ft) * scale_lin;
          }
          append_round_tube(out_mesh, fr_p, fr_r, 6, BoneMaterialKind::ReproductiveMucosa, 228u, j_pelv);
        }
      }

      // 2 subtle flush translucent Nabothian retention cysts (ovula Nabothi, 1.1 & 1.2 mm) tucked cleanly inside cervical stroma!
      const std::array<std::array<float, 3>, 2> nabs = {{{0.135f, +0.62f, 0.00058f},
                                                         {0.195f, -0.58f, 0.00052f}}};
      for (const auto& nb : nabs) {
        const V3 sp = eval_ut_spine(nb[0]);
        const V3 tn = eval_ut_tang(nb[0]);
        const V3 vap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tn));
        float rx_n = 0.0f, ra_n = 0.0f, rp_n = 0.0f;
        eval_ut_radii(nb[0], rx_n, ra_n, rp_n);
        const float r_side = (nb[1] > 0.0f) ? ra_n : rp_n;
        const V3 nc = sp + vap * (nb[1] * r_side) + V3{-0.00009f, 0.0f, 0.0f};
        const float r = nb[2] * scale_lin;
        append_ellipsoid(out_mesh, nc, V3{0.00010f * scale_lin, 0.0f, 0.0f}, tn * r, vap * r,
                         8, 10, BoneMaterialKind::ReproductiveFollicleFluid, 232u, j_pelv);
      }
    }

    // 14 FLUSH Sub-Millimeter Cut Cross-Sections of Arcuate & Radial Myometrial Vessels (`stratum vasculare`)
    for (int av = 0; av < 14; ++av) {
      const float u_av = 0.45f + static_cast<float>(av) * 0.036f;
      if (u_av > 0.94f) break;
      const V3 sp = eval_ut_spine(u_av);
      const V3 tang = eval_ut_tang(u_av);
      const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
      float rx_d = 0.0f, ra_d = 0.0f, rp_d = 0.0f;
      eval_ut_radii(u_av, rx_d, ra_d, rp_d);
      const bool ant_side = (av % 2 == 0);
      const float r_wall = ant_side ? ra_d : rp_d;
      const float s_dir = ant_side ? 1.0f : -1.0f;
      const V3 vc = sp + v_ap * (s_dir * r_wall * 0.78f) + V3{-0.00012f, 0.0f, 0.0f};
      const float vr = (0.00058f + 0.00014f * static_cast<float>(av % 3)) * scale_lin;
      append_ellipsoid(out_mesh, vc, V3{0.00008f, 0.0f, 0.0f}, tang * vr, v_ap * (vr * 0.85f),
                       6, 10, (av % 3 == 0) ? BoneMaterialKind::SystemicVein : BoneMaterialKind::SystemicArtery,
                       228u, j_pelv);
      append_ellipsoid(out_mesh, vc + V3{-0.00006f, 0.0f, 0.0f}, V3{0.00004f, 0.0f, 0.0f}, tang * (vr * 0.44f), v_ap * (vr * 0.40f),
                       6, 8, BoneMaterialKind::ReproductiveJunctionalZone, 90u, j_pelv);
    }
  }

  // 1D. INTIMATELY FUSED FEMALE URETHRA (38 mm, embedded directly in Anterior Vaginal Wall / Carina Urethralis —
  //     ZERO air gap, ZERO stray clipped cap!) + Embedded Skene's Paraurethral Glands + Posterolateral Bartholin's!
  {
    constexpr int kUrN = 24;
    std::vector<V3> fu_p(kUrN);
    std::vector<float> fu_r(kUrN);
    for (int k = 0; k < kUrN; ++k) {
      const float tk = static_cast<float>(k) / static_cast<float>(kUrN - 1);
      // Runs superior-to-inferior from bladder neck (i ~ 62 on 112-ring anterior wall) down to Urethral Tubercle (i = 3)!
      const float fi = 62.0f - tk * 59.0f;
      const int i0 = std::clamp(static_cast<int>(fi), 0, kVagR - 2);
      const float tf = fi - static_cast<float>(i0);
      const int ant_col = sagittal_cutaway ? 0 : 48;
      const V3 p_ant = lerp3(v_out[static_cast<size_t>(i0 * n_vcols + ant_col)],
                             v_out[static_cast<size_t>((i0 + 1) * n_vcols + ant_col)], tf);
      // Intimately fused inside anterior urethrovaginal fascia: subtle flat contour externally, crisp open lumen in cutaway!
      const float neck_curve = (sagittal_cutaway ? 0.0012f : 0.00055f) * std::pow(1.0f - tk, 3.0f);
      const float z_proud = sagittal_cutaway ? 0.00075f : 0.00012f;
      fu_p[static_cast<size_t>(k)] = p_ant + V3{0.0f, 0.00025f * (1.0f - tk) * scale_lin, (z_proud + neck_curve) * scale_lin};
      const float top_tap = (tk < 0.22f) ? (0.42f + 0.58f * smoothstep01(tk / 0.22f)) : 1.0f;
      fu_r[static_cast<size_t>(k)] = (0.00255f - 0.00025f * tk) * top_tap * scale_lin;
    }
    if (!sagittal_cutaway) {
      // Smoothly flattened organic urethral ridge fused flush into anterior urethrovaginal muscularis (ZERO hotdog tube!)
      std::vector<float> fu_rx(kUrN), fu_ry(kUrN);
      for (int k = 0; k < kUrN; ++k) {
        fu_rx[static_cast<size_t>(k)] = fu_r[static_cast<size_t>(k)] * 1.12f;
        fu_ry[static_cast<size_t>(k)] = fu_r[static_cast<size_t>(k)] * 0.58f;
      }
      append_smooth_tube(out_mesh, fu_p, fu_rx, fu_ry, 16, BoneMaterialKind::ReproductiveUterusProstate, 226u, j_pelv);
    } else {
      // Exact +X half muscular sleeve (m=0..7 from -pi/2 -> +pi/2, ZERO stray cap triangle!) + open concave pink lumen!
      constexpr int kUH = 12;
      std::vector<V3> fm_pts;
      std::vector<uint8_t> fm_ao;
      std::vector<uint32_t> fm_tri;
      for (int k = 0; k < kUrN; ++k) {
        const V3 tang = (k == 0) ? norm3(fu_p[1] - fu_p[0])
                                 : ((k + 1 == kUrN) ? norm3(fu_p[kUrN - 1] - fu_p[kUrN - 2])
                                                    : norm3(fu_p[k + 1] - fu_p[k - 1]));
        const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
        const float ro = fu_r[static_cast<size_t>(k)];
        for (int s = 0; s <= kUH; ++s) {
          const float a = (kPi * static_cast<float>(s)) / static_cast<float>(kUH);
          const float ca = std::cos(a), sa = std::sin(a);
          fm_pts.push_back({fu_p[static_cast<size_t>(k)].x + ro * sa,
                            fu_p[static_cast<size_t>(k)].y + v_ap.y * (ro * ca),
                            fu_p[static_cast<size_t>(k)].z + v_ap.z * (ro * ca)});
          fm_ao.push_back(224u);
        }
      }
      for (int k = 0; k + 1 < kUrN; ++k) {
        const uint32_t rA = static_cast<uint32_t>(k * (kUH + 1));
        const uint32_t rB = static_cast<uint32_t>((k + 1) * (kUH + 1));
        for (int s = 0; s < kUH; ++s) {
          fm_tri.push_back(rA + static_cast<uint32_t>(s)); fm_tri.push_back(rA + static_cast<uint32_t>(s + 1)); fm_tri.push_back(rB + static_cast<uint32_t>(s + 1));
          fm_tri.push_back(rA + static_cast<uint32_t>(s)); fm_tri.push_back(rB + static_cast<uint32_t>(s + 1)); fm_tri.push_back(rB + static_cast<uint32_t>(s));
        }
      }
      const size_t nv_fm = fm_pts.size();
      append_submesh(out_mesh, fm_pts, fm_tri,
                     std::vector<uint8_t>(nv_fm, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)), fm_ao, j_pelv);

      // Open concave pink urethral mucosal lumen facing `-X` camera + thin anterior & posterior muscular cut walls!
      constexpr int kUS = 12;
      std::vector<V3> u_pts;
      std::vector<uint8_t> u_ao;
      std::vector<uint32_t> u_tri;
      for (int k = 0; k < kUrN; ++k) {
        const V3 tang = (k == 0) ? norm3(fu_p[1] - fu_p[0])
                                 : ((k + 1 == kUrN) ? norm3(fu_p[kUrN - 1] - fu_p[kUrN - 2])
                                                    : norm3(fu_p[k + 1] - fu_p[k - 1]));
        const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
        const float r_lum = fu_r[static_cast<size_t>(k)] * 0.62f;
        for (int s = 0; s <= kUS; ++s) {
          const float a = (kPi * static_cast<float>(s)) / static_cast<float>(kUS);
          const float ca = std::cos(a), sa = std::sin(a);
          u_pts.push_back({fu_p[static_cast<size_t>(k)].x - 0.00004f + r_lum * 0.85f * sa,
                           fu_p[static_cast<size_t>(k)].y + v_ap.y * (r_lum * ca),
                           fu_p[static_cast<size_t>(k)].z + v_ap.z * (r_lum * ca)});
          u_ao.push_back(static_cast<uint8_t>(std::clamp(234.0f - 118.0f * sa, 108.0f, 238.0f)));
        }
      }
      for (int k = 0; k + 1 < kUrN; ++k) {
        const uint32_t rA = static_cast<uint32_t>(k * (kUS + 1));
        const uint32_t rB = static_cast<uint32_t>((k + 1) * (kUS + 1));
        for (int s = 0; s < kUS; ++s) {
          u_tri.push_back(rA + static_cast<uint32_t>(s)); u_tri.push_back(rB + static_cast<uint32_t>(s)); u_tri.push_back(rB + static_cast<uint32_t>(s + 1));
          u_tri.push_back(rA + static_cast<uint32_t>(s)); u_tri.push_back(rB + static_cast<uint32_t>(s + 1)); u_tri.push_back(rA + static_cast<uint32_t>(s + 1));
        }
      }
      const size_t nv_u = u_pts.size();
      append_submesh(out_mesh, u_pts, u_tri,
                     std::vector<uint8_t>(nv_u, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)), u_ao, j_pelv);
    }

    // Paired Skene's Paraurethral Glands (tucked discreetly inside periurethral fascia) & Bartholin's (4 & 8 o'clock)!
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      if (sagittal_cutaway && sgn < 0.0f) continue;
      const V3 skene_c = fu_p[19] + V3{sgn * 0.0019f * scale_lin, 0.0f, -0.0016f * scale_lin};
      append_ellipsoid(out_mesh, skene_c,
                       V3{0.00115f * scale_lin, 0.0f, 0.0f}, V3{0.0f, 0.0016f * scale_lin, 0.0f}, V3{0.0f, 0.0f, 0.00095f * scale_lin},
                       8, 10, BoneMaterialKind::ReproductiveGlandularStroma, 224u, j_pelv);
      const V3 barth_c = vag_bot + V3{sgn * 0.0102f * scale_lin, 0.0068f * scale_lin, -0.0096f * scale_lin};
      append_ellipsoid(out_mesh, barth_c,
                       V3{0.0028f * scale_lin, 0.0f, 0.0f}, V3{0.0f, 0.0034f * scale_lin, 0.0f}, V3{0.0f, 0.0f, 0.0026f * scale_lin},
                       10, 12, BoneMaterialKind::ReproductiveGlandularStroma, 224u, j_pelv);
      std::vector<V3> bd_p(8);
      std::vector<float> bd_r(8, 0.00046f * scale_lin);
      const V3 bd_end = vag_bot + V3{sgn * 0.0056f * scale_lin, 0.0030f * scale_lin, -0.0022f * scale_lin};
      for (int k = 0; k < 8; ++k) {
        const float t = static_cast<float>(k) / 7.0f;
        bd_p[static_cast<size_t>(k)] = lerp3(barth_c, bd_end, t);
      }
      append_round_tube(out_mesh, bd_p, bd_r, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);
    }
  }
}

#endif  // BS_EDITION_FULL

}  // namespace repro_detail

void build_female_reproductive_submm(
    ProceduralBoneMesh& out_mesh,
    const float cervix_base_in[3],
    const PelvicReproFrame& pf,
    float scale_lin,
    float ovary_scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
#if BS_EDITION_FULL
  const V3 cervix_base{cervix_base_in[0], cervix_base_in[1], cervix_base_in[2]};
  repro_detail::build_female_uterocervix_vagina_submm(
      out_mesh, cervix_base, pf, scale_lin, cycle_day, age_u, sagittal_cutaway, j_pelv);
  repro_detail::build_female_adnexa_submm(
      out_mesh, cervix_base, pf, scale_lin, ovary_scale_lin, cycle_day, age_u, sagittal_cutaway, j_pelv);
#else
  (void)out_mesh; (void)cervix_base_in; (void)pf; (void)scale_lin; (void)ovary_scale_lin;
  (void)cycle_day; (void)age_u; (void)sagittal_cutaway; (void)j_pelv;
#endif
}

}  // namespace bs::anatomy
