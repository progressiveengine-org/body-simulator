// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Sub-millimeter adult Female Bilateral Adnexa: 4-zone Fallopian Tubes + fimbriae,
 * follicular Ovaries + cutaway, translucent Broad Ligament, round/uterosacral/cardinal folds,
 * and corkscrew Uterine & Ovarian vascular pedicles.
 */
#include "anatomy/reproductive/reproductive_common.h"

namespace bs::anatomy::repro_detail {

#if BS_EDITION_FULL

void build_female_adnexa_submm(
    ProceduralBoneMesh& out_mesh,
    const V3& cervix_base,
    const PelvicReproFrame& pf,
    float scale_lin,
    float ovary_scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
  const V3 ext_os = cervix_base + V3{0.0f, -0.004f * scale_lin, -0.004f * scale_lin};
  const float ut_len = 0.079f * scale_lin;

  auto eval_ut_spine = [&](float u) -> V3 {
    const float uc = std::clamp(u, 0.0f, 1.0f);
    const float y_off = ut_len * (0.91f * uc - 0.14f * uc * uc);
    const float z_off = ut_len * (0.31f * uc + 0.17f * uc * uc);
    return {ext_os.x, ext_os.y + y_off, ext_os.z + z_off};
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
  // ============================================================================================
  // 2. Bilateral Adnexa: 110 mm 4-Zone Fallopian Tubes + Velvet Leaf-Petal Infundibulum +
  //    Follicular Ovaries + Unobstructed Ovary Cutaway + Contained Ligaments & Pelvic Vessels!
  // ============================================================================================
  auto sample_ut_spine = [&](float f_idx) -> V3 {
    return eval_ut_spine(std::clamp(f_idx / 71.0f, 0.0f, 1.0f));
  };
  auto sample_ut_rx = [&](float f_idx) -> float {
    const float u = std::clamp(f_idx / 71.0f, 0.0f, 1.0f);
    float rx = 0.0f, rya = 0.0f, ryp = 0.0f;
    eval_ut_radii(u, rx, rya, ryp);
    return rx;
  };

  const V3 cornu_mid   = sample_ut_spine(54.5f);  // u ~ 0.77 uterine cornu peak
  const V3 isth_mid    = sample_ut_spine(29.0f);  // u ~ 0.41 isthmus
  const V3 cervix_post = sample_ut_spine(22.0f);  // u ~ 0.31 posterior supravaginal cervix above Posterior Fornix!

  for (int side_i = 0; side_i < 2; ++side_i) {
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    if (sagittal_cutaway && sgn < 0.0f) continue;

    const V3 cornu = cornu_mid + V3{sgn * 0.020f * scale_lin, 0.001f * scale_lin, 0.0f};
    const V3 ovary_ctr{
        cervix_base.x + sgn * 0.0415f * scale_lin,
        cervix_base.y + 0.0415f * scale_lin,
        cervix_base.z + 0.0035f * scale_lin,
    };

    // 2A. 4-Zone Serpentine Fallopian Tube (`56x48`, 110 mm) w/ Continuous Scalloped Floral Infundibulum
    //     shifted cleanly +5.5 mm clear of Ovary (ZERO ovary-funnel collision, ZERO seam ring!)
    constexpr int kTubePts = 56;
    constexpr int kTubeSegs = 48;
    std::vector<V3> t_path(kTubePts);
    std::vector<float> t_rad(kTubePts);
    const V3 t_c0 = cornu;
    const V3 t_c1 = cornu + V3{sgn * 0.017f * scale_lin, +0.0105f * scale_lin, -0.002f * scale_lin};
    const V3 t_c2 = ovary_ctr + V3{sgn * 0.014f * scale_lin, +0.0215f * scale_lin, -0.005f * scale_lin};
    const V3 t_c3 = ovary_ctr + V3{sgn * 0.0135f * scale_lin, +0.0140f * scale_lin, -0.0145f * scale_lin};
    for (int k = 0; k < kTubePts; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(kTubePts - 1);
      const float u = 1.0f - t;
      const float amp_env = std::sin(kPi * std::clamp((t - 0.16f) / 0.72f, 0.0f, 1.0f));
      const V3 wiggle{
          sgn * 0.0014f * std::sin(kPi * 4.5f * t) * amp_env * scale_lin,
          0.0020f * std::sin(kPi * 5.0f * t) * amp_env * scale_lin,
          0.0016f * std::cos(kPi * 4.0f * t) * amp_env * scale_lin,
      };
      t_path[static_cast<size_t>(k)] =
          t_c0 * (u * u * u) + t_c1 * (3.0f * u * u * t) + t_c2 * (3.0f * u * t * t) + t_c3 * (t * t * t) + wiggle;
      const float sac = 1.0f + 0.050f * std::sin(kPi * 12.0f * t) * amp_env;
      t_rad[static_cast<size_t>(k)] =
          (0.0019f + 0.0021f * std::pow(t, 1.35f) +
           0.0024f * std::pow(std::max(0.0f, t - 0.70f) / 0.30f, 1.65f)) * sac * scale_lin;
    }
    V3 inf_u{0.0f, 1.0f, 0.0f}, inf_v{1.0f, 0.0f, 0.0f}, inf_t{0.0f, 0.0f, -1.0f};
    {
      std::vector<V3> pts;
      std::vector<uint8_t> ao_t;
      std::vector<uint32_t> tris;
      pts.reserve(static_cast<size_t>((kTubePts + 8) * kTubeSegs) + 2u);
      ao_t.reserve(static_cast<size_t>((kTubePts + 8) * kTubeSegs) + 2u);
      V3 prev_u{0.0f, 1.0f, 0.0f};
      for (int k = 0; k < kTubePts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kTubePts - 1);
        const V3 tang = (k == 0) ? norm3(t_path[1] - t_path[0])
                                 : ((k + 1 == kTubePts) ? norm3(t_path[kTubePts - 1] - t_path[kTubePts - 2])
                                                        : norm3(t_path[k + 1] - t_path[k - 1]));
        V3 u_ax = prev_u - tang * dot3(prev_u, tang);
        if (len3(u_ax) < 0.15f) u_ax = cross3(V3{0.0f, 0.0f, 1.0f}, tang);
        u_ax = norm3(u_ax);
        prev_u = u_ax;
        const V3 v_ax = norm3(cross3(tang, u_ax));
        if (k + 1 == kTubePts) { inf_u = u_ax; inf_v = v_ax; inf_t = tang; }
        const float flute_w = smoothstep01((t - 0.42f) / 0.58f);
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          const float flute = 1.0f + 0.075f * flute_w * std::cos(12.0f * ang);
          const float rr = t_rad[static_cast<size_t>(k)] * flute;
          pts.push_back(t_path[static_cast<size_t>(k)] + u_ax * (rr * std::cos(ang)) + v_ax * (rr * 0.94f * std::sin(ang)));
          ao_t.push_back(static_cast<uint8_t>(std::clamp(228.0f + 10.0f * (flute - 1.0f) * 14.0f, 190.0f, 242.0f)));
        }
      }
      // Smooth velvety floral bell turning softly into recessed dark Abdominal Ostium (ZERO lampshade pleats!)
      const float r_mouth = t_rad.back();
      for (int fk = 1; fk <= 8; ++fk) {
        const float lip_z = (fk <= 3)
            ? (0.0014f * std::sin(kPi * 0.5f * (static_cast<float>(fk) / 3.0f)))
            : (0.0014f - 0.0072f * ((static_cast<float>(fk - 3)) / 5.0f));
        const float rf = (fk <= 3)
            ? (r_mouth * (1.0f + 0.14f * std::sin(kPi * 0.5f * (static_cast<float>(fk) / 3.0f))))
            : (r_mouth * (1.14f - 0.90f * ((static_cast<float>(fk - 3)) / 5.0f)));
        const V3 ctr_f = t_path.back() + inf_t * (lip_z * scale_lin);
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          const float plica = 1.0f + (fk <= 3 ? 0.018f : 0.025f) * std::cos(14.0f * ang);
          pts.push_back(ctr_f + inf_u * (rf * plica * std::cos(ang)) + inf_v * (rf * plica * 0.94f * std::sin(ang)));
          const float ao_f = (fk <= 3) ? 228.0f : (214.0f - 114.0f * (static_cast<float>(fk - 3) / 5.0f));
          ao_t.push_back(static_cast<uint8_t>(std::clamp(ao_f + 5.0f * std::cos(14.0f * ang), 98.0f, 234.0f)));
        }
      }
      const int total_rings = kTubePts + 8;
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(t_path.front()); ao_t.push_back(210u);
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(t_path.back() - inf_t * (0.0064f * scale_lin)); ao_t.push_back(94u);
      for (int k = 0; k + 1 < total_rings; ++k) {
        const uint32_t rA = static_cast<uint32_t>(k * kTubeSegs);
        const uint32_t rB = static_cast<uint32_t>((k + 1) * kTubeSegs);
        for (int s = 0; s < kTubeSegs; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kTubeSegs);
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
        }
      }
      const uint32_t last_r = static_cast<uint32_t>((total_rings - 1) * kTubeSegs);
      for (int s = 0; s < kTubeSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kTubeSegs);
        tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
        tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
      }
      const size_t nv = pts.size();
      append_submesh(out_mesh, pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)), ao_t, j_pelv);
    }

    // 2B. 20 Organically Varied Ruffled Mucosal Fimbrial Fronds around the Infundibulum (authentic laparoscopic
    //     irregularity: varied lengths 5.2..11.8 mm, widths, undulating curls & ovarian-facing length bias!)
    const V3 infund = t_path.back() + inf_t * (0.0002f * scale_lin);
    const float r_rim = t_rad.back() * 0.90f;
    const V3 fimb_dir = norm3(ovary_ctr - infund);
    for (int f = 0; f < 20; ++f) {
      const float ff = static_cast<float>(f);
      const float ang = (2.0f * kPi * ff) / 20.0f + 0.11f * std::sin(ff * 2.3f + 0.4f) + 0.06f * std::cos(ff * 3.7f);
      const V3 rad = norm3(inf_u * std::cos(ang) + inf_v * (0.94f * std::sin(ang)));
      const V3 tan_f = norm3(inf_u * (-std::sin(ang)) + inf_v * std::cos(ang));
      const V3 root_p = infund + rad * r_rim;
      const float ov_bias = std::max(0.0f, dot3(rad, fimb_dir));
      const float len_var = (0.0056f + 0.0036f * ov_bias + 0.0018f * std::sin(ff * 1.93f + 0.6f) +
                             0.0011f * std::cos(ff * 3.17f)) * scale_lin;
      const float curl_k = 0.50f + 0.42f * (0.5f + 0.5f * std::sin(ff * 2.71f + 1.1f));
      const float flare_a = (0.0009f + 0.0015f * (0.5f + 0.5f * std::cos(ff * 2.13f))) * scale_lin;
      const float wave_a  = (0.00050f + 0.00065f * std::sin(ff * 3.41f)) * scale_lin;
      const float w_var   = 0.72f + 0.44f * (0.5f + 0.5f * std::sin(ff * 1.73f + 0.8f));
      const float twist_a = 0.42f * std::sin(ff * 2.53f + 0.3f);
      constexpr int kFP = 12, kFS = 10;
      std::vector<V3> pts_f;
      std::vector<uint8_t> ao_f;
      std::vector<uint32_t> tri_f;
      std::vector<V3> ctr_f(kFP);
      for (int j = 0; j < kFP; ++j) {
        const float tfm = static_cast<float>(j) / static_cast<float>(kFP - 1);
        const float flare = flare_a * std::sin(kPi * 0.72f * tfm) + 0.00045f * tfm * scale_lin;
        const float wave  = wave_a * std::sin(kPi * 1.85f * tfm + ff * 1.4f) * tfm;
        const V3 dir_bl = norm3(lerp3(inf_t, fimb_dir, smoothstep01(tfm / 0.76f) * curl_k));
        ctr_f[static_cast<size_t>(j)] = root_p + dir_bl * (len_var * tfm) + rad * flare + tan_f * wave;
      }
      for (int j = 0; j < kFP; ++j) {
        const float tfm = static_cast<float>(j) / static_cast<float>(kFP - 1);
        const V3 tg = (j == 0) ? norm3(ctr_f[1] - ctr_f[0])
                               : ((j + 1 == kFP) ? norm3(ctr_f[kFP - 1] - ctr_f[kFP - 2]) : norm3(ctr_f[j + 1] - ctr_f[j - 1]));
        const V3 u_raw = norm3(tan_f - tg * dot3(tan_f, tg));
        const V3 v_raw = norm3(cross3(tg, u_raw));
        const float tw = twist_a * tfm;
        const V3 u_leaf = u_raw * std::cos(tw) + v_raw * std::sin(tw);
        const V3 v_leaf = v_raw * std::cos(tw) - u_raw * std::sin(tw);
        const float tip_r = (tfm > 0.70f) ? std::sqrt(std::max(0.14f, 1.0f - std::pow((tfm - 0.70f) / 0.30f, 2.0f))) : 1.0f;
        const float ruff = 1.0f + 0.14f * std::sin(kPi * 2.5f * tfm + ff);
        const float w_leaf = (0.00084f * w_var * ruff * (0.68f + 0.38f * std::sin(kPi * tfm))) * tip_r * scale_lin;
        const float h_leaf = 0.00026f * tip_r * scale_lin;
        for (int s = 0; s < kFS; ++s) {
          const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kFS);
          pts_f.push_back(ctr_f[static_cast<size_t>(j)] + u_leaf * (w_leaf * std::cos(a)) + v_leaf * (h_leaf * std::sin(a)));
          ao_f.push_back(static_cast<uint8_t>(std::clamp(218.0f + 12.0f * std::sin(a), 196.0f, 232.0f)));
        }
      }
      const V3 t_end = norm3(ctr_f[kFP - 1] - ctr_f[kFP - 2]);
      const uint32_t c0 = static_cast<uint32_t>(pts_f.size());
      pts_f.push_back(ctr_f.front()); ao_f.push_back(200u);
      const uint32_t c1 = static_cast<uint32_t>(pts_f.size());
      pts_f.push_back(ctr_f.back() + t_end * (0.00022f * scale_lin)); ao_f.push_back(224u);
      for (int j = 0; j + 1 < kFP; ++j) {
        const uint32_t rA = static_cast<uint32_t>(j * kFS);
        const uint32_t rB = static_cast<uint32_t>((j + 1) * kFS);
        for (int s = 0; s < kFS; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kFS);
          tri_f.push_back(rA + static_cast<uint32_t>(s)); tri_f.push_back(rA + sn); tri_f.push_back(rB + sn);
          tri_f.push_back(rA + static_cast<uint32_t>(s)); tri_f.push_back(rB + sn); tri_f.push_back(rB + static_cast<uint32_t>(s));
        }
      }
      const uint32_t last_r = static_cast<uint32_t>((kFP - 1) * kFS);
      for (int s = 0; s < kFS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kFS);
        tri_f.push_back(c0); tri_f.push_back(sn); tri_f.push_back(static_cast<uint32_t>(s));
        tri_f.push_back(c1); tri_f.push_back(last_r + static_cast<uint32_t>(s)); tri_f.push_back(last_r + sn);
      }
      const size_t nvf = pts_f.size();
      append_submesh(out_mesh, pts_f, tri_f,
                     std::vector<uint8_t>(nvf, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)), ao_f, j_pelv);
    }

    const V3 ox = norm3(V3{sgn * 0.55f, -0.62f, -0.56f}) * (0.0172f * ovary_scale_lin);  // 34.4 mm length
    const V3 oy = norm3(V3{sgn * 0.45f,  0.78f, -0.43f}) * (0.0094f * ovary_scale_lin);  // 18.8 mm width
    {
      // Broad ruffled rim-anchored Fimbria Ovarica draping seamlessly from the ovarian-facing infundibular rim onto the ovary!
      const V3 rim_ov = norm3(fimb_dir - inf_t * dot3(fimb_dir, inf_t));
      const V3 fo0 = infund + rim_ov * r_rim;
      const V3 fo2 = ovary_ctr + ox * 0.34f + oy * 0.88f;
      const V3 fo1 = lerp3(fo0, fo2, 0.48f) + rim_ov * (0.0018f * scale_lin) + V3{0.0f, 0.0018f * scale_lin, -0.0012f * scale_lin};
      const std::vector<V3> fo_p = resample_catmull_rom({fo0, fo1, fo2}, 16);
      std::vector<float> fo_rx(16), fo_ry(16);
      for (int k = 0; k < 16; ++k) {
        const float t = static_cast<float>(k) / 15.0f;
        const float ruff = 1.0f + 0.16f * std::sin(kPi * 3.0f * t);
        const float tap = (1.0f - 0.42f * t) * ((t > 0.74f) ? std::sqrt(std::max(0.16f, 1.0f - std::pow((t - 0.74f) / 0.26f, 2.0f))) : 1.0f);
        fo_rx[static_cast<size_t>(k)] = 0.00095f * ruff * tap * scale_lin;
        fo_ry[static_cast<size_t>(k)] = 0.00032f * tap * scale_lin;
      }
      append_smooth_tube(out_mesh, fo_p, fo_rx, fo_ry, 10, BoneMaterialKind::ReproductiveMucosa, 226u, j_pelv);
    }

    // 2C. Sub-Millimeter Follicular Ovary (36x48) + Hemisected Ovarian Histology Cutaway in Cutaway mode!
    // Orient right-handed basis (ex_ov = 34.4 mm length, ez_ov = 18.8 mm width, ey_ov = 12.8 mm thickness)
    // so longitudinal hemisection exposes the broad 34.4 x 18.8 mm cortex/medulla/follicle face cleanly!
    const V3 ey_ov = norm3(cross3(oy, ox)) * (0.0064f * ovary_scale_lin);
    append_follicular_ovary(out_mesh, ovary_ctr, ox, ey_ov, oy, cycle_day, age_u, sgn, sagittal_cutaway, j_pelv);

    // 2D. Silky Translucent Organic Peritoneal Broad Ligament (`180` Mesometrium + Mesosalpinx + Mesovarium)
    //     anchored strictly behind the mesovarian hilum so BOTH intact f03 & cutaway f07 stay 100% unobstructed!
    {
      constexpr int kBmU = 24, kBmV = 16;
      std::vector<V3> bm_grid(static_cast<size_t>(kBmU * kBmV));
      const float lat_reach = sagittal_cutaway ? 0.028f : 0.039f;
      for (int iu = 0; iu < kBmU; ++iu) {
        const float tu = static_cast<float>(iu) / static_cast<float>(kBmU - 1);
        const float f_idx = 18.0f + tu * 36.0f;
        const V3 sp_u = sample_ut_spine(f_idx);
        const float rx_u = sample_ut_rx(f_idx);
        const V3 med_pt = sp_u + V3{sgn * (rx_u * 0.86f), 0.0f, -0.0032f * scale_lin};
        const float curve_w = 0.84f + 0.18f * std::sin(kPi * tu) - 0.06f * (1.0f - tu);
        const V3 lat_pt{
            cervix_base.x + sgn * (lat_reach * curve_w) * scale_lin,
            sp_u.y - (0.004f * (1.0f - tu)) * scale_lin,
            sp_u.z - (0.012f * (0.45f + 0.55f * tu)) * scale_lin,
        };
        for (int iv = 0; iv < kBmV; ++iv) {
          const float tv = static_cast<float>(iv) / static_cast<float>(kBmV - 1);
          const float drape_y = -0.0030f * std::sin(kPi * tv) * (1.0f - 0.35f * tu) * scale_lin;
          const float drape_z = -0.0022f * std::sin(kPi * tv) * std::sin(kPi * tu) * scale_lin;
          bm_grid[static_cast<size_t>(iu * kBmV + iv)] = lerp3(med_pt, lat_pt, tv) + V3{0.0f, drape_y, drape_z};
        }
      }
      append_bilaminar_peritoneal_sheet(out_mesh, bm_grid, kBmU, kBmV, 0.00042f * scale_lin,
                                        BoneMaterialKind::ReproductivePeritonealFold, 232u, j_pelv);

      // Mesosalpinx: delicate 0.26 mm peritoneal veil anchored strictly behind the mesovarian hilum (`+ey_ov`
      // is posterior to the `-ey_ov` cutaway face -> ZERO sheet crossing over the ovary cutaway in f07!)
      constexpr int kMsU = 20, kMsV = 10;
      std::vector<V3> ms_grid(static_cast<size_t>(kMsU * kMsV));
      const V3 hilum_back = ey_ov * (sagittal_cutaway ? 1.25f : 0.80f);
      const V3 ov_med_h = ovary_ctr - ox * 0.65f - oy * 0.38f + hilum_back;
      const V3 ov_lat_h = ovary_ctr + ox * 0.34f - oy * 0.32f + hilum_back;
      const int tube_stop = sagittal_cutaway ? (kTubePts - 18) : (kTubePts - 14);
      for (int iu = 0; iu < kMsU; ++iu) {
        const float tu = static_cast<float>(iu) / static_cast<float>(kMsU - 1);
        const float fk = tu * static_cast<float>(tube_stop);
        const int k0 = std::clamp(static_cast<int>(fk), 0, kTubePts - 2);
        const V3 top_p = lerp3(t_path[static_cast<size_t>(k0)], t_path[static_cast<size_t>(k0 + 1)], fk - static_cast<float>(k0))
                       + V3{0.0f, -t_rad[static_cast<size_t>(k0)] * 0.65f, 0.0f}
                       + (sagittal_cutaway ? (ey_ov * (0.65f * tu)) : V3{0.0f, 0.0f, 0.0f});
        const V3 bot_p = (tu < 0.38f)
            ? lerp3(cornu + V3{0.0f, -0.0045f * scale_lin, -0.0035f * scale_lin}, ov_med_h, tu / 0.38f)
            : lerp3(ov_med_h, ov_lat_h, (tu - 0.38f) / 0.62f);
        for (int iv = 0; iv < kMsV; ++iv) {
          const float tv = static_cast<float>(iv) / static_cast<float>(kMsV - 1);
          ms_grid[static_cast<size_t>(iu * kMsV + iv)] =
              lerp3(top_p, bot_p, tv) + V3{0.0f, 0.0f, -0.0012f * std::sin(kPi * tv) * scale_lin};
        }
      }
      append_bilaminar_peritoneal_sheet(out_mesh, ms_grid, kMsU, kMsV, 0.00026f * scale_lin,
                                        BoneMaterialKind::ReproductivePeritonealFold, 236u, j_pelv);

      // Epoophoron (Organ of Rosenmuller): longitudinal Gartner duct + 7 transverse mesonephric tubules (0.35 mm)!
      std::vector<V3> gart_p(8);
      std::vector<float> gart_r(8, 0.00034f * scale_lin);
      for (int e = 0; e < 8; ++e) {
        const int iu = 6 + e;
        const V3 mp = ms_grid[static_cast<size_t>(iu * kMsV + 3)] + V3{0.0f, 0.0f, -0.00030f * scale_lin};
        gart_p[static_cast<size_t>(e)] = mp;
        if (e < 7) {
          const V3 tp = ms_grid[static_cast<size_t>(iu * kMsV + 8)] + V3{0.0f, 0.0f, -0.00030f * scale_lin};
          append_round_tube(out_mesh, {mp, lerp3(mp, tp, 0.5f), tp},
                            {0.00028f * scale_lin, 0.00026f * scale_lin, 0.00022f * scale_lin},
                            6, BoneMaterialKind::ReproductivePeritonealFold, 240u, j_pelv);
        }
      }
      append_round_tube(out_mesh, gart_p, gart_r, 6, BoneMaterialKind::ReproductivePeritonealFold, 242u, j_pelv);
    }

    // 2E. Proper Ovarian Ligament + Subtle Integrated Cardinal Band + Soft Flattened Round & Uterosacral Folds!
    const V3 ov_med = ovary_ctr - ox * 0.78f;
    {
      std::vector<V3> ovl_p(14);
      std::vector<float> ovl_r(14, 0.00135f * scale_lin);
      const V3 ovl0 = cornu + V3{-sgn * 0.003f * scale_lin, -0.004f * scale_lin, -0.004f * scale_lin};
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        ovl_p[static_cast<size_t>(k)] = lerp3(ovl0, ov_med, t) +
            V3{0.0f, -0.0024f * std::sin(kPi * t) * scale_lin, -0.0024f * std::sin(kPi * t) * scale_lin};
      }
      append_round_tube(out_mesh, ovl_p, ovl_r, 10, BoneMaterialKind::ReproductivePeritonealFold, 226u, j_pelv);
    }
    // Subtle Cardinal (Mackenrodt) Ligament thickening tucked strictly INSIDE Broad Ligament base (ZERO lateral stub!)
    {
      std::vector<V3> cp(18);
      std::vector<float> crx(18), cry(18);
      const V3 c_orig = isth_mid + V3{sgn * 0.009f * scale_lin, -0.0046f * scale_lin, -0.0042f * scale_lin};
      const V3 c_ins{cervix_base.x + sgn * (sagittal_cutaway ? 0.023f : 0.030f) * scale_lin,
                     c_orig.y - 0.0022f * scale_lin, c_orig.z - 0.0058f * scale_lin};
      for (int k = 0; k < 18; ++k) {
        const float t = static_cast<float>(k) / 17.0f;
        cp[static_cast<size_t>(k)] = lerp3(c_orig, c_ins, t) + V3{0.0f, -0.0012f * std::sin(kPi * t) * scale_lin, 0.0f};
        const float tip_s = std::sqrt(std::max(0.06f, 1.0f - std::pow(t, 2.5f)));
        crx[static_cast<size_t>(k)] = 0.0018f * tip_s * scale_lin;
        cry[static_cast<size_t>(k)] = 0.00070f * tip_s * scale_lin;
      }
      append_smooth_tube(out_mesh, cp, crx, cry, 12, BoneMaterialKind::ReproductivePeritonealFold, 218u, j_pelv);
    }
    // Slender organically draped Round Ligament & Posterior Peritoneal Uterosacral Folds (ZERO stiff tusks/horns!)
    if (!sagittal_cutaway) {
      std::vector<V3> rdl_p(26);
      std::vector<float> rdl_rx(26), rdl_ry(26);
      const V3 rdl0 = cornu + V3{-sgn * 0.003f * scale_lin, -0.002f * scale_lin, +0.003f * scale_lin};
      const V3 rdl_c1 = cornu + V3{sgn * 0.015f * scale_lin, +0.002f * scale_lin, +0.006f * scale_lin};
      const V3 rdl_c2{cervix_base.x + sgn * 0.036f * scale_lin,
                      pf.valid ? (pf.sym_top_y + 0.049f * scale_lin) : (cervix_base.y + 0.045f * scale_lin),
                      pf.valid ? (pf.sym_post_z - 0.013f * scale_lin) : (cornu.z + 0.010f * scale_lin)};
      const V3 rdl_end{cervix_base.x + sgn * 0.040f * scale_lin,
                       pf.valid ? (pf.sym_top_y + 0.041f * scale_lin) : (cervix_base.y + 0.037f * scale_lin),
                       pf.valid ? (pf.sym_post_z - 0.009f * scale_lin) : (cornu.z + 0.012f * scale_lin)};
      for (int k = 0; k < 26; ++k) {
        const float t = static_cast<float>(k) / 25.0f;
        const float u = 1.0f - t;
        rdl_p[static_cast<size_t>(k)] =
            rdl0 * (u * u * u) + rdl_c1 * (3.0f * u * u * t) + rdl_c2 * (3.0f * u * t * t) + rdl_end * (t * t * t);
        const float tap = (1.0f - 0.30f * t * t) * std::sqrt(std::max(0.28f, 1.0f - std::pow(t, 4.0f)));
        rdl_rx[static_cast<size_t>(k)] = 0.00115f * tap * scale_lin;
        rdl_ry[static_cast<size_t>(k)] = 0.00055f * tap * scale_lin;
      }
      append_smooth_tube(out_mesh, rdl_p, rdl_rx, rdl_ry, 12, BoneMaterialKind::ReproductivePeritonealFold, 226u, j_pelv);

      std::vector<V3> usl_p(26);
      std::vector<float> usl_rx(26), usl_ry(26);
      const V3 usl0 = cervix_post + V3{sgn * 0.0090f * scale_lin, 0.001f * scale_lin, -0.0055f * scale_lin};
      const V3 usl_end{cervix_base.x + sgn * 0.017f * scale_lin, cervix_base.y + 0.032f * scale_lin,
                       pf.valid ? (pf.sac_hollow_z + 0.015f * scale_lin) : (cervix_base.z - 0.030f * scale_lin)};
      for (int k = 0; k < 26; ++k) {
        const float t = static_cast<float>(k) / 25.0f;
        usl_p[static_cast<size_t>(k)] = lerp3(usl0, usl_end, t) +
            V3{sgn * 0.010f * std::sin(kPi * t) * scale_lin, -0.0015f * std::sin(kPi * t) * scale_lin, 0.0f};
        const float flare = (1.0f + 0.18f * std::exp(-t * 4.5f) - 0.34f * t * t) *
                            std::sqrt(std::max(0.28f, 1.0f - std::pow(t, 4.0f)));
        usl_rx[static_cast<size_t>(k)] = 0.00068f * flare * scale_lin;
        usl_ry[static_cast<size_t>(k)] = 0.00150f * flare * scale_lin;
      }
      append_smooth_tube(out_mesh, usl_p, usl_rx, usl_ry, 12, BoneMaterialKind::ReproductivePeritonealFold, 222u, j_pelv);
    }

    // 2F. 8-Coil Corkscrew Uterine Artery + Uterovaginal Venous Plexus (tucked strictly inside Broad Ligament!)
    //     + Ovarian Artery & 4-Vein Pampiniform Plexus + Posterior-Hilum Tubo-Ovarian Arcade!
    {
      constexpr int kUaPts = 64;
      std::vector<V3> ua_p(kUaPts), uv_p(kUaPts);
      std::vector<float> ua_r(kUaPts), uv_r(kUaPts);
      const V3 ua_lat{cervix_base.x + sgn * (sagittal_cutaway ? 0.024f : 0.031f) * scale_lin,
                      isth_mid.y - 0.0028f * scale_lin, isth_mid.z - 0.0020f * scale_lin};
      for (int k = 0; k < kUaPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kUaPts - 1);
        const float root_tap = std::sqrt(std::max(0.18f, smoothstep01(t / 0.10f)));
        if (t < 0.26f) {
          const float tt = t / 0.26f;
          const V3 bp = lerp3(ua_lat, isth_mid + V3{sgn * 0.0125f * scale_lin, 0.0f, +0.0010f * scale_lin}, tt);
          ua_p[static_cast<size_t>(k)] = bp + V3{0.0f, 0.0008f * std::sin(kPi * 3.0f * tt) * scale_lin, +0.0009f * scale_lin};
          uv_p[static_cast<size_t>(k)] = bp + V3{0.0f, -0.0016f * scale_lin, -0.0004f * scale_lin};
        } else {
          const float ta = (t - 0.26f) / 0.74f;
          const float f_idx = 27.0f + ta * 28.0f;
          const V3 sp = sample_ut_spine(f_idx);
          const float rx_u = sample_ut_rx(f_idx);
          const float helix = ta * kPi * 16.0f;
          const float h_r = 0.00130f * scale_lin;
          ua_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0015f * scale_lin + std::cos(helix) * h_r * 0.65f),
              std::sin(helix) * h_r * 0.45f,
              +0.0020f * scale_lin + std::sin(helix) * h_r * 0.50f,
          };
          uv_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0029f * scale_lin),
              -0.0007f * scale_lin,
              +0.0003f * scale_lin + std::cos(helix * 0.5f) * 0.0008f * scale_lin,
          };
        }
        ua_r[static_cast<size_t>(k)] = (0.00100f - 0.00022f * t) * root_tap * scale_lin;
        uv_r[static_cast<size_t>(k)] = (0.00116f - 0.00018f * t) * root_tap * scale_lin;
      }
      append_round_tube(out_mesh, ua_p, ua_r, 8, BoneMaterialKind::SystemicArtery, 232u, j_pelv);
      append_round_tube(out_mesh, uv_p, uv_r, 8, BoneMaterialKind::SystemicVein,   224u, j_pelv);

      // Ovarian Artery + 4-Strand Ovarian Pampiniform Venous Plexus cleanly entering posterior mesovarian hilum!
      constexpr int kOvN = 24;
      const V3 hilum = ovary_ctr + V3{sgn * 0.003f * scale_lin, 0.004f * scale_lin, 0.001f * scale_lin} +
                       (sagittal_cutaway ? (ey_ov * 1.15f) : V3{0.0f, 0.0f, 0.0f});
      const V3 brim_top{cervix_base.x + sgn * 0.049f * scale_lin, cervix_base.y + 0.077f * scale_lin, cervix_base.z - 0.012f * scale_lin};
      std::vector<V3> oa_p(kOvN);
      std::vector<float> oa_r(kOvN);
      for (int k = 0; k < kOvN; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kOvN - 1);
        const float top_t = std::sqrt(std::max(0.24f, smoothstep01((1.0f - t) / 0.14f)));
        const V3 cp = lerp3(hilum, brim_top, t) + V3{sgn * 0.004f * std::sin(kPi * t) * scale_lin, 0.0f, -0.004f * std::sin(kPi * t) * scale_lin};
        oa_p[static_cast<size_t>(k)] = cp + V3{std::sin(t * kPi * 7.0f) * 0.00085f * (1.0f - 0.7f * t) * scale_lin, 0.0f,
                                               std::cos(t * kPi * 7.0f) * 0.00085f * (1.0f - 0.7f * t) * scale_lin};
        oa_r[static_cast<size_t>(k)] = 0.00080f * top_t * scale_lin;
      }
      append_round_tube(out_mesh, oa_p, oa_r, 8, BoneMaterialKind::SystemicArtery, 230u, j_pelv);
      for (int pv = 0; pv < 4; ++pv) {
        const float ph = (0.5f * kPi) * static_cast<float>(pv);
        std::vector<V3> ov_p(kOvN);
        std::vector<float> ov_r(kOvN);
        for (int k = 0; k < kOvN; ++k) {
          const float t = static_cast<float>(k) / static_cast<float>(kOvN - 1);
          const float top_t = std::sqrt(std::max(0.55f, smoothstep01((1.0f - t) / 0.12f)));
          const V3 cp = lerp3(hilum, brim_top, t) + V3{sgn * 0.004f * std::sin(kPi * t) * scale_lin, 0.0f, -0.004f * std::sin(kPi * t) * scale_lin};
          const float tw_env = 1.0f - smoothstep01((t - 0.65f) / 0.35f);
          const float sp_r = (0.00145f - 0.00055f * t) * scale_lin;
          ov_p[static_cast<size_t>(k)] = cp + V3{std::cos(ph + t * kPi * 2.4f * tw_env) * sp_r, 0.0008f * scale_lin,
                                                 -0.0012f * scale_lin + std::sin(ph + t * kPi * 2.4f * tw_env) * sp_r};
          ov_r[static_cast<size_t>(k)] = 0.00056f * top_t * scale_lin;
        }
        append_round_tube(out_mesh, ov_p, ov_r, 8, BoneMaterialKind::SystemicVein, 222u, j_pelv);
      }

      // Tubo-Ovarian Anastomotic Arterial Arcade routed cleanly behind mesovarian hilum (ZERO front V-elbow in f07!)
      std::vector<V3> anast_p(14);
      std::vector<float> anast_r(14, 0.00060f * scale_lin);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        anast_p[static_cast<size_t>(k)] = lerp3(ua_p.back(), hilum, t) +
            V3{0.0f, 0.0032f * std::sin(kPi * t) * scale_lin, -0.0022f * std::sin(kPi * t) * scale_lin};
      }
      append_round_tube(out_mesh, anast_p, anast_r, 6, BoneMaterialKind::SystemicArtery, 228u, j_pelv);
    }
  }
}

#endif  // BS_EDITION_FULL

}  // namespace bs::anatomy::repro_detail
