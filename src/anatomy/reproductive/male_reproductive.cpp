// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Sub-millimeter adult Male Reproductive Anatomy: Myers/McNeal sculpted Chestnut Prostate
 * w/ 4-zone McNeal cutaway, coiled-tubule Seminal Vesicles, Vas Deferens + Ampullae,
 * Walsh NVBs, Cowper's Glands, Bilateral Testes/Epididymides & Pampiniform Venous Plexus.
 */
#include "anatomy/reproductive/reproductive_common.h"

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
#include "core/parallel_for.h"
#endif

namespace bs::anatomy {

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
using namespace repro_detail;

namespace {

void merge_bone_mesh_male(ProceduralBoneMesh& dst, const ProceduralBoneMesh& src) {
  if (src.positions.empty() || src.indices.empty()) return;
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  dst.positions.insert(dst.positions.end(), src.positions.begin(), src.positions.end());
  dst.normals.insert(dst.normals.end(), src.normals.begin(), src.normals.end());
  dst.vertex_ao.insert(dst.vertex_ao.end(), src.vertex_ao.begin(), src.vertex_ao.end());
  dst.vertex_material.insert(dst.vertex_material.end(), src.vertex_material.begin(), src.vertex_material.end());
  dst.vertex_joint_id.insert(dst.vertex_joint_id.end(), src.vertex_joint_id.begin(), src.vertex_joint_id.end());
  dst.vertex_joint_id_b.insert(dst.vertex_joint_id_b.end(), src.vertex_joint_id_b.begin(), src.vertex_joint_id_b.end());
  dst.vertex_joint_w_a.insert(dst.vertex_joint_w_a.end(), src.vertex_joint_w_a.begin(), src.vertex_joint_w_a.end());
  dst.indices.reserve(dst.indices.size() + src.indices.size());
  for (uint32_t idx : src.indices) dst.indices.push_back(base + idx);
}

}  // namespace
#endif

void build_male_reproductive_submm(
    ProceduralBoneMesh& out_mesh,
    const float prost_ctr_in[3],
    const PelvicReproFrame& pf,
    float bph_s,
    float h_scale,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const V3 prost_ctr{prost_ctr_in[0], prost_ctr_in[1], prost_ctr_in[2]};

  // ============================================================================================
  // 1. High-Resolution Myers/McNeal Sculpted Chestnut Prostate (`56x68` = ~7,500 tris!)
  //    Anterior commissural facet, superoposterior ejaculatory base indentation, deep Posterior
  //    Median Sulcus, Myers' anterior apical notch & Berry BPH (25y -> 85y)!
  //    Intact mode uses single South/North poles (open_edges == 0, deg == 0, inv == 0).
  // ============================================================================================
  constexpr int kLat = 56;
  constexpr int kLonFull = 68;
  const int kLonUse = sagittal_cutaway ? (kLonFull / 2 + 1) : kLonFull;

  const float rx_base = 0.0198f * bph_s * h_scale;
  const float ry_base = 0.0158f * bph_s * h_scale;
  const float rz_base = 0.0144f * bph_s * h_scale;

  auto eval_prostate_pt = [&](float phi, float theta, uint8_t& out_ao) -> V3 {
    const float cp = std::cos(phi), sp = std::sin(phi);
    const float ct = std::cos(theta), st = std::sin(theta);
    const float u_up = std::clamp(0.5f * (sp + 1.0f), 0.0f, 1.0f);

    const float cone = 0.72f + 0.42f * std::pow(u_up, 0.85f) - 0.14f * std::pow(u_up, 3.2f);
    // C2-smooth superior base flattening + superoposterior ejaculatory base notch + Berry BPH median lobe!
    const float sf_w = smoothstep01((sp - 0.35f) / 0.65f);
    float y_mod = sp - 0.075f * sf_w * (sp - 0.35f);
    const float post_w = std::max(0.0f, -ct);
    const float ant_w  = std::max(0.0f, ct);
    // Superoposterior ejaculatory duct entry dimple at base (tapers smoothly to 0 at North Pole cp == 0!)
    const float ej_notch = std::pow(post_w, 2.5f) * std::exp(-(st * st) / 0.14f) * sf_w * smoothstep01(cp / 0.18f);
    y_mod -= 0.07f * ej_notch;
    if (age_u > 0.12f) {
      const float med_lobe = std::exp(-(st * st) / 0.24f) * std::max(0.0f, -ct * 0.85f + 0.15f) * cp;
      y_mod += 0.15f * age_u * med_lobe * sf_w;
    }

    // Distinct Posterior Median Sulcus + Smooth Anterior Commissural Flattening (NO sharp anterior notch!)
    const float sulcus = std::pow(post_w, 2.2f) * std::exp(-(st * st) / 0.055f) * cp;
    const float ant_flat = 0.07f * std::pow(ant_w, 2.6f) * cp;
    const float apical_notch = 0.025f * std::pow(ant_w, 3.0f) * smoothstep01((-sp - 0.44f) / 0.50f) * cp;
    const float lat_lobe = std::pow(std::fabs(st), 1.4f) * (0.068f + 0.068f * age_u) * cp;
    const float lob = (0.010f + 0.014f * age_u) *
                      (std::sin(theta * 5.0f + phi * 4.0f) * 0.55f + std::cos(theta * 8.0f - phi * 6.0f) * 0.45f) * cp;

    const float px = (st * cp) * rx_base * cone * (1.0f + lat_lobe + lob);
    const float py = y_mod * ry_base * (1.0f + 0.32f * lob);
    const float pz = (ct * cp) * rz_base * cone * (1.0f - 0.22f * sulcus - ant_flat - apical_notch + lob);

    const float ao_f = std::clamp(232.0f - 50.0f * sulcus - 22.0f * ej_notch + lob * 180.0f - 16.0f * std::max(0.0f, -sp), 165.0f, 244.0f);
    out_ao = static_cast<uint8_t>(ao_f);
    return prost_ctr + V3{px, py, pz};
  };

  auto build_prostate_unit = [&](ProceduralBoneMesh& dst) {
    if (!sagittal_cutaway) {
      // Intact watertight single-pole UV chestnut prostate (open_edges == 0, deg == 0, inv == 0).
      const int n_int = kLat - 1;
      const size_t nv = static_cast<size_t>(n_int * kLonFull + 2);
      std::vector<V3> pts(nv);
      std::vector<uint8_t> ao_p(nv, 230u);
      const uint32_t p_south = 0u;
      const uint32_t p_north = static_cast<uint32_t>(nv - 1u);
      pts[p_south] = eval_prostate_pt(-0.5f * kPi, 0.0f, ao_p[p_south]);
      pts[p_north] = eval_prostate_pt(+0.5f * kPi, 0.0f, ao_p[p_north]);

      bs::parallel_for_range(0u, static_cast<size_t>(n_int), [&](size_t b, size_t e) {
        for (size_t ri = b; ri < e; ++ri) {
          const int ir = static_cast<int>(ri) + 1;
          const float phi = -0.5f * kPi + kPi * (static_cast<float>(ir) / static_cast<float>(kLat));
          const size_t row_off = 1u + ri * static_cast<size_t>(kLonFull);
          for (int is = 0; is < kLonFull; ++is) {
            const float theta = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kLonFull);
            uint8_t av = 230u;
            pts[row_off + static_cast<size_t>(is)] = eval_prostate_pt(phi, theta, av);
            ao_p[row_off + static_cast<size_t>(is)] = av;
          }
        }
      }, 4u);

      std::vector<uint32_t> tris;
      tris.reserve(static_cast<size_t>((n_int - 1) * kLonFull * 6 + kLonFull * 6));
      const uint32_t r0 = 1u;
      for (int is = 0; is < kLonFull; ++is) {
        const uint32_t s0 = static_cast<uint32_t>(is);
        const uint32_t s1 = static_cast<uint32_t>((is + 1) % kLonFull);
        tris.push_back(p_south); tris.push_back(r0 + s1); tris.push_back(r0 + s0);
      }
      for (int ir = 0; ir + 1 < n_int; ++ir) {
        const uint32_t rA = 1u + static_cast<uint32_t>(ir * kLonFull);
        const uint32_t rB = 1u + static_cast<uint32_t>((ir + 1) * kLonFull);
        for (int is = 0; is < kLonFull; ++is) {
          const uint32_t s0 = static_cast<uint32_t>(is);
          const uint32_t s1 = static_cast<uint32_t>((is + 1) % kLonFull);
          tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
          tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
        }
      }
      const uint32_t r_last = 1u + static_cast<uint32_t>((n_int - 1) * kLonFull);
      for (int is = 0; is < kLonFull; ++is) {
        const uint32_t s0 = static_cast<uint32_t>(is);
        const uint32_t s1 = static_cast<uint32_t>((is + 1) % kLonFull);
        tris.push_back(p_north); tris.push_back(r_last + s0); tris.push_back(r_last + s1);
      }
      append_submesh(dst, pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                     ao_p, j_pelv);

      // Intact Mode: Continuous Membranous Urethra + Seamless Barrel-Shaped External Striated Rhabdosphincter!
      std::vector<V3> mu_p(16);
      std::vector<float> mu_r(16);
      const V3 mu_top = prost_ctr + V3{0.0f, -0.82f * ry_base, +0.0010f * h_scale};
      const V3 mu_bot = prost_ctr + V3{0.0f, -ry_base - 0.0190f * h_scale, +0.0034f * h_scale};
      for (int k = 0; k < 16; ++k) {
        const float t = static_cast<float>(k) / 15.0f;
        mu_p[static_cast<size_t>(k)] = lerp3(mu_top, mu_bot, t) + V3{0.0f, 0.0f, -0.0010f * std::sin(kPi * t) * h_scale};
        mu_r[static_cast<size_t>(k)] = (0.0027f - 0.0003f * t) * h_scale;
      }
      append_round_tube(dst, mu_p, mu_r, 14, BoneMaterialKind::ReproductiveMucosa, 226u, j_pelv);

      std::vector<V3> slv_p(14);
      std::vector<float> slv_r(14);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        slv_p[static_cast<size_t>(k)] = lerp3(mu_top, lerp3(mu_top, mu_bot, 0.62f), t);
        const float barrel = std::sin(kPi * std::clamp(t * 0.88f + 0.06f, 0.0f, 1.0f));
        slv_r[static_cast<size_t>(k)] = (0.0029f + 0.0025f * std::pow(std::max(0.0f, barrel), 0.75f)) * h_scale;
      }
      append_round_tube(dst, slv_p, slv_r, 18, BoneMaterialKind::ReproductiveUterusProstate, 218u, j_pelv);
      return;
    }

    // Sagittal Cutaway Prostate shell (slight pole clamp prevents zero-area meridian triangles).
    const size_t nv = static_cast<size_t>((kLat + 1) * kLonUse);
    std::vector<V3> pts(nv);
    std::vector<uint8_t> ao_p(nv, 230u);
    bs::parallel_for_range(0u, static_cast<size_t>(kLat + 1), [&](size_t b, size_t e) {
      for (size_t ri = b; ri < e; ++ri) {
        const float phi = -0.494f * kPi + 0.988f * kPi * (static_cast<float>(ri) / static_cast<float>(kLat));
        const size_t row_off = ri * static_cast<size_t>(kLonUse);
        for (int is = 0; is < kLonUse; ++is) {
          const float theta = kPi * static_cast<float>(is) / static_cast<float>(kLonUse - 1);
          uint8_t av = 230u;
          pts[row_off + static_cast<size_t>(is)] = eval_prostate_pt(phi, theta, av);
          ao_p[row_off + static_cast<size_t>(is)] = av;
        }
      }
    }, 4u);

    std::vector<uint32_t> tris;
    const int segs = kLonUse - 1;
    tris.reserve(static_cast<size_t>(kLat * segs * 6));
    for (int ir = 0; ir < kLat; ++ir) {
      const uint32_t rA = static_cast<uint32_t>(ir * kLonUse);
      const uint32_t rB = static_cast<uint32_t>((ir + 1) * kLonUse);
      for (int is = 0; is < segs; ++is) {
        const uint32_t s0 = static_cast<uint32_t>(is);
        const uint32_t s1 = static_cast<uint32_t>(is + 1);
        tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
        tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
      }
    }
    append_submesh(dst, pts, tris,
                   std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                   ao_p, j_pelv);

    // True Boundary-Aligned Vector-Crisp 4-Zone McNeal Mid-Sagittal Prostate Cutaway:
    {
      const uint8_t m_afms = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
      const uint8_t m_tzpz = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGlandularStroma);
      const uint8_t m_czsc = static_cast<uint8_t>(BoneMaterialKind::ReproductiveJunctionalZone);
      const uint8_t m_caps = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad);
      const uint8_t m_muc  = static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa);

      // 1. Base Boundary-Aligned Cut Plane (`56x5`: Capsule -> AFMS -> PZ Stroma -> Posterior Capsule)
      {
        constexpr int kBCols = 5;
        std::vector<V3> bp;
        std::vector<uint8_t> bm, ba;
        std::vector<uint32_t> bt;
        const uint8_t brow[kBCols] = {m_caps, m_caps, m_afms, m_tzpz, m_caps};
        const uint8_t arow[kBCols] = {240u, 234u, 222u, 228u, 236u};
        for (int ir = 0; ir <= kLat; ++ir) {
          const float v = static_cast<float>(ir) / static_cast<float>(kLat);
          const V3 p_ant = pts[static_cast<size_t>(ir * kLonUse)];
          const V3 p_post = pts[static_cast<size_t>(ir * kLonUse + (kLonUse - 1))];
          const float f_af = 0.16f + 0.06f * (1.0f - v);
          const float fr[kBCols] = {0.0f, 0.045f, f_af, 0.955f, 1.0f};
          for (int c = 0; c < kBCols; ++c) {
            bp.push_back(lerp3(p_ant, p_post, fr[c]));
            bm.push_back(brow[c]);
            ba.push_back(arow[c]);
          }
        }
        for (int ir = 0; ir < kLat; ++ir) {
          for (int b = 0; b < kBCols - 1; ++b) {
            const uint32_t a = static_cast<uint32_t>(ir * kBCols + b);
            const uint32_t bb = a + 1u;
            const uint32_t c = static_cast<uint32_t>((ir + 1) * kBCols + b);
            const uint32_t d = c + 1u;
            bt.push_back(a); bt.push_back(c); bt.push_back(d);
            bt.push_back(a); bt.push_back(d); bt.push_back(bb);
          }
        }
        append_submesh(dst, bp, bt, bm, ba, j_pelv);
      }

      auto sample_sag = [&](float v, float f) -> V3 {
        const float vc = std::clamp(v, 0.04f, 0.96f) * static_cast<float>(kLat);
        const int i0 = std::min(kLat - 1, static_cast<int>(vc));
        const float tf = vc - static_cast<float>(i0);
        const V3 a0 = pts[static_cast<size_t>(i0 * kLonUse)];
        const V3 a1 = pts[static_cast<size_t>((i0 + 1) * kLonUse)];
        const V3 p0 = pts[static_cast<size_t>(i0 * kLonUse + (kLonUse - 1))];
        const V3 p1 = pts[static_cast<size_t>((i0 + 1) * kLonUse + (kLonUse - 1))];
        return lerp3(lerp3(a0, a1, tf), lerp3(p0, p1, tf), std::clamp(f, 0.05f, 0.95f));
      };

      // 2. Boundary-Aligned Concentric Oval Transition Zone (`178`) + Crisp Curved Dark Surgical Capsule (`177`)!
      {
        constexpr int kSeg = 48;
        const float vc = 0.66f, fc = 0.34f + 0.04f * age_u;
        const float rv_in = 0.17f + 0.055f * age_u, rf_in = 0.11f + 0.075f * age_u;
        const float rv_out = rv_in + 0.032f, rf_out = rf_in + 0.028f;
        std::vector<V3> op;
        std::vector<uint8_t> om, oa;
        std::vector<uint32_t> ot;
        const V3 ctr_tz = sample_sag(vc, fc) + V3{-0.00013f, 0.0f, 0.0f};
        op.push_back(ctr_tz); om.push_back(m_tzpz); oa.push_back(238u);
        for (int s = 0; s < kSeg; ++s) {
          const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSeg);
          const float ca = std::cos(a), sa = std::sin(a);
          const float w = 1.0f + 0.06f * age_u * std::sin(a * 4.0f + 0.5f);
          op.push_back(sample_sag(vc + rv_in * w * sa, fc + rf_in * w * ca) + V3{-0.00013f, 0.0f, 0.0f});
          om.push_back(m_tzpz); oa.push_back(232u);
        }
        for (int s = 0; s < kSeg; ++s) {
          const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSeg);
          const float ca = std::cos(a), sa = std::sin(a);
          const float w = 1.0f + 0.06f * age_u * std::sin(a * 4.0f + 0.5f);
          op.push_back(sample_sag(vc + rv_out * w * sa, fc + rf_out * w * ca) + V3{-0.00010f, 0.0f, 0.0f});
          om.push_back(m_czsc); oa.push_back(186u);
        }
        for (int s = 0; s < kSeg; ++s) {
          const uint32_t s0 = static_cast<uint32_t>(1 + s);
          const uint32_t s1 = static_cast<uint32_t>(1 + ((s + 1) % kSeg));
          const uint32_t o0 = static_cast<uint32_t>(1 + kSeg + s);
          const uint32_t o1 = static_cast<uint32_t>(1 + kSeg + ((s + 1) % kSeg));
          ot.push_back(0u); ot.push_back(s1); ot.push_back(s0);
          ot.push_back(s0); ot.push_back(s1); ot.push_back(o1);
          ot.push_back(s0); ot.push_back(o1); ot.push_back(o0);
        }
        append_submesh(dst, op, ot, om, oa, j_pelv);

        if (age_u > 0.25f) {
          const std::array<std::array<float, 4>, 5> nods = {{{0.73f, fc - 0.04f, 0.0024f, 0.3f},
                                                             {0.62f, fc + 0.05f, 0.0027f, 1.4f},
                                                             {0.57f, fc - 0.05f, 0.0021f, 2.5f},
                                                             {0.76f, fc + 0.04f, 0.0020f, 3.8f},
                                                             {0.67f, fc - 0.01f, 0.0018f, 4.9f}}};
          for (const auto& nd : nods) {
            constexpr int kNS = 24;
            const V3 nc = sample_sag(nd[0], nd[1]) + V3{-0.00014f, 0.0f, 0.0f};
            const float r = nd[2] * h_scale;
            std::vector<V3> np;
            std::vector<uint8_t> na;
            std::vector<uint32_t> nt;
            np.push_back(nc + V3{-0.00009f * h_scale, 0.0f, 0.0f}); na.push_back(238u);
            for (int s = 0; s < kNS; ++s) {
              const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kNS);
              const float org = 1.0f + 0.14f * std::sin(a * 3.0f + nd[3]) + 0.07f * std::cos(a * 5.0f - nd[3]);
              np.push_back(nc + V3{-0.00002f * h_scale, r * 1.06f * org * std::sin(a), -r * 0.88f * org * std::cos(a)});
              na.push_back(214u);
            }
            for (int s = 0; s < kNS; ++s) {
              const uint32_t s0 = static_cast<uint32_t>(1 + s);
              const uint32_t s1 = static_cast<uint32_t>(1 + ((s + 1) % kNS));
              nt.push_back(0u); nt.push_back(s1); nt.push_back(s0);
            }
            const size_t nv_n = np.size();
            append_submesh(dst, np, nt, std::vector<uint8_t>(nv_n, m_tzpz), na, j_pelv);
          }
        }
      }

      // 3. Boundary-Aligned Smooth Conical Central Zone Wedge (`177`) wrapping oblique Ejaculatory Duct!
      {
        constexpr int kCzR = 16;
        std::vector<V3> cp;
        std::vector<uint8_t> cm, ca;
        std::vector<uint32_t> ct;
        for (int i = 0; i <= kCzR; ++i) {
          const float t = static_cast<float>(i) / static_cast<float>(kCzR);
          const float v = 0.46f + t * 0.48f;
          const float f_ant = 0.50f - 0.04f * t;
          const float f_post = 0.52f + 0.30f * std::pow(t, 0.85f);
          cp.push_back(sample_sag(v, f_ant)  + V3{-0.00006f, 0.0f, 0.0f}); cm.push_back(m_czsc); ca.push_back(202u);
          cp.push_back(sample_sag(v, f_post) + V3{-0.00006f, 0.0f, 0.0f}); cm.push_back(m_czsc); ca.push_back(196u);
        }
        for (int i = 0; i < kCzR; ++i) {
          const uint32_t a = static_cast<uint32_t>(i * 2), b = a + 1u;
          const uint32_t c = a + 2u, d = a + 3u;
          ct.push_back(a); ct.push_back(c); ct.push_back(d);
          ct.push_back(a); ct.push_back(d); ct.push_back(b);
        }
        append_submesh(dst, cp, ct, cm, ca, j_pelv);
      }

      // 4. Boundary-Aligned Smooth 35-deg Open Concave Prostatic Urethral Channel + Verumontanum + Utricle + Ejaculatory Duct
      auto emit_concave_channel = [&](const std::vector<V3>& path, const std::vector<float>& rad,
                                      uint8_t mat_c, float x_base, float x_crest, float x_floor) {
        const int nr = static_cast<int>(path.size());
        if (nr < 2) return;
        constexpr int kS = 16;
        std::vector<V3> pts_c;
        std::vector<uint8_t> ao_c;
        std::vector<uint32_t> tri_c;
        pts_c.reserve(static_cast<size_t>(nr * (kS + 1)));
        ao_c.reserve(static_cast<size_t>(nr * (kS + 1)));
        for (int i = 0; i < nr; ++i) {
          const V3 tang = (i == 0) ? norm3(path[1] - path[0])
                                   : ((i + 1 == nr) ? norm3(path[static_cast<size_t>(nr - 1)] - path[static_cast<size_t>(nr - 2)])
                                                    : norm3(path[static_cast<size_t>(i + 1)] - path[static_cast<size_t>(i - 1)]));
          const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));
          const float r = rad[static_cast<size_t>(i)];
          for (int s = 0; s <= kS; ++s) {
            const float us = static_cast<float>(s) / static_cast<float>(kS);
            const float a = kPi * us;
            const float ca = std::cos(a);
            const float sa = std::max(0.0f, std::sin(a));
            const float edge_t = smoothstep01(std::min(us, 1.0f - us) / 0.16f);
            const float x_in = x_crest + (x_floor - x_crest) * std::pow(sa, 1.6f);
            const float x_off = x_base * (1.0f - edge_t) + x_in * edge_t;
            pts_c.push_back({path[static_cast<size_t>(i)].x + x_off,
                             path[static_cast<size_t>(i)].y + v_ap.y * (r * ca),
                             path[static_cast<size_t>(i)].z + v_ap.z * (r * ca)});
            ao_c.push_back(static_cast<uint8_t>(std::clamp(236.0f - 126.0f * std::pow(sa, 1.4f), 100.0f, 240.0f)));
          }
        }
        for (int i = 0; i + 1 < nr; ++i) {
          const uint32_t rA = static_cast<uint32_t>(i * (kS + 1));
          const uint32_t rB = static_cast<uint32_t>((i + 1) * (kS + 1));
          for (int s = 0; s < kS; ++s) {
            tri_c.push_back(rA + static_cast<uint32_t>(s));
            tri_c.push_back(rB + static_cast<uint32_t>(s));
            tri_c.push_back(rB + static_cast<uint32_t>(s + 1));
            tri_c.push_back(rA + static_cast<uint32_t>(s));
            tri_c.push_back(rB + static_cast<uint32_t>(s + 1));
            tri_c.push_back(rA + static_cast<uint32_t>(s + 1));
          }
        }
        const size_t nv_c = pts_c.size();
        append_submesh(dst, pts_c, tri_c, std::vector<uint8_t>(nv_c, mat_c), ao_c, j_pelv);
      };

      std::vector<V3> ur_p(32);
      std::vector<float> ur_r(32);
      const float y_ur_top = +0.90f * ry_base;
      const float y_ur_bot = -ry_base - 0.0195f * h_scale;
      for (int k = 0; k < 32; ++k) {
        const float t = static_cast<float>(k) / 31.0f;
        const float y_u = y_ur_top + (y_ur_bot - y_ur_top) * t;
        float z_u = 0.0f;
        if (t < 0.35f) {
          const float tt = t / 0.35f;
          z_u = (0.18f - 0.34f * tt) * rz_base;
        } else if (t < 0.64f) {
          const float tt = (t - 0.35f) / 0.29f;
          z_u = (-0.16f + 0.28f * tt) * rz_base;
        } else {
          const float tt = (t - 0.64f) / 0.36f;
          z_u = 0.12f * rz_base + 0.0020f * tt * h_scale;
        }
        ur_p[static_cast<size_t>(k)] = prost_ctr + V3{0.0f, y_u, z_u};
        const float veru = 1.0f + 0.34f * std::exp(-std::pow((t - 0.35f) / 0.075f, 2.0f));
        const float memb = (t > 0.64f) ? 0.88f : 1.0f;
        ur_r[static_cast<size_t>(k)] = (0.00190f * veru * memb) * h_scale;
      }
      emit_concave_channel(ur_p, ur_r, m_muc, -0.00018f, -0.00060f, -0.00034f);

      const V3 veru_c = ur_p[11] + V3{-0.00038f, 0.0f, -0.0007f * h_scale};
      append_ellipsoid(dst, veru_c,
                       V3{0.00024f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.0036f * h_scale, 0.0f}, V3{0.0f, 0.0f, 0.00090f * h_scale},
                       10, 12, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);
      append_ellipsoid(dst, veru_c + V3{-0.00020f * h_scale, 0.0f, 0.00012f * h_scale},
                       V3{0.00012f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.00095f * h_scale, 0.0f}, V3{0.0f, 0.0f, 0.00034f * h_scale},
                       8, 10, BoneMaterialKind::ReproductiveJunctionalZone, 108u, j_pelv);

      uint8_t dummy_ao_ej = 220u;
      const V3 post_base = eval_prostate_pt(+0.62f, kPi, dummy_ao_ej);
      const V3 ej0{prost_ctr.x, post_base.y + 0.0002f * h_scale, post_base.z + 0.0004f * h_scale};
      const V3 ej1 = veru_c + V3{0.00038f, -0.0002f * h_scale, -0.0001f * h_scale};
      std::vector<V3> ej_p(16);
      std::vector<float> ej_r(16);
      for (int k = 0; k < 16; ++k) {
        const float t = static_cast<float>(k) / 15.0f;
        ej_p[static_cast<size_t>(k)] = lerp3(ej0, ej1, t) + V3{0.0f, 0.0009f * std::sin(kPi * t) * h_scale, 0.0f};
        const float entry_flare = 1.0f + 0.28f * std::exp(-t * 8.0f);
        ej_r[static_cast<size_t>(k)] = (0.00088f - 0.00030f * t) * entry_flare * h_scale;
      }
      emit_concave_channel(ej_p, ej_r, m_caps, -0.00016f, -0.00044f, -0.00030f);

      std::vector<V3> mu_p(12);
      std::vector<float> mu_r(12);
      for (int k = 0; k < 12; ++k) {
        const float t = static_cast<float>(k) / 11.0f;
        const int uk = std::min(31, 20 + k);
        mu_p[static_cast<size_t>(k)] = ur_p[static_cast<size_t>(uk)] + V3{0.0002f, 0.0f, 0.0f};
        mu_r[static_cast<size_t>(k)] = (0.00180f - 0.00018f * t) * h_scale;
      }
      append_round_tube(dst, mu_p, mu_r, 12, BoneMaterialKind::ReproductiveMucosa, 224u,
                        j_pelv, true, prost_ctr.x + 0.0002f);

      std::vector<V3> rhab_p(10);
      std::vector<float> rhab_r(10);
      for (int k = 0; k < 10; ++k) {
        const float t = static_cast<float>(k) / 9.0f;
        rhab_p[static_cast<size_t>(k)] = lerp3(mu_p.front(), mu_p[7], t);
        rhab_r[static_cast<size_t>(k)] = (0.0035f * std::sin(kPi * (0.15f + 0.70f * t))) * h_scale;
      }
      append_round_tube(dst, rhab_p, rhab_r, 12, BoneMaterialKind::ReproductiveUterusProstate, 216u,
                        j_pelv, true, prost_ctr.x + 0.0002f);
    }
  };

  // ============================================================================================
  // 2. Bilateral Seminal Vesicles + Testes/Epididymides/Cord + Vas Deferens + Walsh NVBs +
  //    Cowper's Glands + Puboprostatic Sheets + Santorini Dorsal Venous Complex!
  //    Built in parallel across deterministic per-organ slots (1T == 8T bit-exact).
  // ============================================================================================
  const float sym_bot_y  = pf.valid ? pf.sym_bot_y  : (prost_ctr.y - 0.005f * h_scale);
  const float sym_top_y  = pf.valid ? pf.sym_top_y  : (prost_ctr.y + 0.036f * h_scale);
  const float sym_ant_z  = pf.valid ? pf.sym_ant_z  : (prost_ctr.z + 0.044f * h_scale);

  auto build_side_sv = [&](ProceduralBoneMesh& dst, float sgn) {
    const V3 sv_base = prost_ctr + V3{sgn * 0.0054f * h_scale, +0.62f * ry_base, -0.58f * rz_base};
    const V3 sv_tip  = prost_ctr + V3{sgn * 0.0285f * h_scale, +0.0365f * h_scale, -0.0205f * h_scale};
    append_coiled_seminal_vesicle(dst, sv_base, sv_tip, sgn, h_scale, sagittal_cutaway, j_pelv);
  };

  auto build_side_testis_vas = [&](ProceduralBoneMesh& dst, float sgn) {
    const float left_drop = (sgn > 0.0f) ? -0.0075f : 0.0f;
    const V3 testis_ctr{
        prost_ctr.x + sgn * 0.0165f * h_scale,
        sym_bot_y + (-0.056f + left_drop) * h_scale,
        sym_ant_z + 0.018f * h_scale,
    };
    const V3 sup_ing_ring{
        prost_ctr.x + sgn * 0.033f * h_scale,
        sym_top_y + 0.016f * h_scale,
        sym_ant_z + 0.016f * h_scale,
    };
    const CaudaExit cauda_ex =
        append_testis_epididymis_cord(dst, testis_ctr, sup_ing_ring, sgn, h_scale, sagittal_cutaway, j_pelv);
    const V3 cauda_end = cauda_ex.pos;

    const V3 cauda_tan_pt = cauda_end + cauda_ex.tang * (0.0075f * h_scale);
    const V3 cord_up   = lerp3(cauda_tan_pt, sup_ing_ring, 0.55f) + V3{sgn * 0.003f * h_scale, 0.0f, -0.002f * h_scale};
    const V3 deep_ing{
        prost_ctr.x + sgn * 0.048f * h_scale,
        sym_top_y + 0.040f * h_scale,
        pf.valid ? (pf.sym_post_z - 0.010f * h_scale) : (prost_ctr.z + 0.018f * h_scale),
    };
    const V3 pelv_arch{prost_ctr.x + sgn * 0.028f * h_scale, prost_ctr.y + 0.045f * h_scale, prost_ctr.z - 0.002f * h_scale};
    const V3 amp_mid{prost_ctr.x + sgn * 0.0115f * h_scale, prost_ctr.y + 0.031f * h_scale, prost_ctr.z - 0.0145f * h_scale};
    const V3 amp_end = prost_ctr + V3{sgn * 0.0038f * h_scale, +0.62f * ry_base, -0.58f * rz_base};

    const std::vector<V3> vd_ctrl = {cauda_end, cauda_tan_pt, cord_up, sup_ing_ring, deep_ing, pelv_arch, amp_mid, amp_end};
    constexpr int kVdN = 76;
    std::vector<V3> vd_pts = resample_catmull_rom(vd_ctrl, kVdN);
    std::vector<V3> va_pts(kVdN);
    std::vector<float> vd_r(kVdN), va_r(kVdN, 0.00062f * h_scale);
    for (int k = 0; k < kVdN; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(kVdN - 1);
      const float amp_env = std::exp(-0.5f * std::pow((t - 0.85f) / 0.075f, 2.0f));
      const float sac = 0.5f + 0.5f * std::sin(t * kPi * 36.0f);
      vd_pts[static_cast<size_t>(k)] = vd_pts[static_cast<size_t>(k)] + V3{
          sgn * 0.00065f * std::sin(t * kPi * 24.0f) * amp_env * h_scale,
          0.00050f * std::cos(t * kPi * 24.0f) * amp_env * h_scale,
          -0.00055f * std::sin(t * kPi * 20.0f) * amp_env * h_scale,
      };
      vd_r[static_cast<size_t>(k)] = (0.00145f + (0.00110f + 0.00045f * sac) * amp_env) * h_scale;
      const float va_tap = std::sqrt(std::max(0.10f, smoothstep01(t / 0.08f)));
      va_pts[static_cast<size_t>(k)] = vd_pts[static_cast<size_t>(k)] +
                                       V3{-sgn * 0.0015f * va_tap * h_scale, -0.0007f * va_tap * h_scale, 0.0009f * va_tap * h_scale};
      va_r[static_cast<size_t>(k)] = 0.00058f * va_tap * h_scale;
    }
    append_round_tube(dst, vd_pts, vd_r, 12, BoneMaterialKind::ReproductiveGonad, 232u, j_pelv);
    append_round_tube(dst, va_pts, va_r, 6,  BoneMaterialKind::SystemicArtery,   228u, j_pelv);
  };

  auto build_side_nvb_cowper = [&](ProceduralBoneMesh& dst, float sgn) {
    // 2D. Capsule-Hugging Neurovascular Bundle of Walsh
    {
      constexpr int kNvPts = 24;
      std::vector<V3> nvb_a(kNvPts), nvb_v(kNvPts), nvb_n(kNvPts);
      std::vector<float> r_a(kNvPts), r_v(kNvPts), r_n(kNvPts);
      const float th_walsh = (sgn > 0.0f) ? (0.68f * kPi) : (1.32f * kPi);
      for (int k = 0; k < kNvPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kNvPts - 1);
        const float phi = 0.68f - 1.34f * t;
        const float weave = 0.00038f * std::sin(t * kPi * 4.0f) * h_scale;
        uint8_t dummy_ao = 220u;
        const V3 surf_p = eval_prostate_pt(phi, th_walsh, dummy_ao);
        const V3 out_n = norm3(surf_p - prost_ctr);
        const V3 tang_lat = norm3(cross3(V3{0.0f, 1.0f, 0.0f}, out_n));
        const float hug = std::sin(kPi * t);
        const V3 base_c = surf_p + out_n * ((0.00018f + 0.00056f * hug) * h_scale);
        nvb_a[static_cast<size_t>(k)] = base_c + tang_lat * weave;
        nvb_v[static_cast<size_t>(k)] = base_c + tang_lat * (sgn * 0.00110f * hug * h_scale - weave * 0.6f) + out_n * (0.00016f * h_scale);
        nvb_n[static_cast<size_t>(k)] = base_c - tang_lat * (sgn * 0.00105f * hug * h_scale + weave * 0.5f);
        const float end_t = std::pow(std::max(0.08f, hug), 0.55f);
        r_a[static_cast<size_t>(k)] = 0.00060f * end_t * h_scale;
        r_v[static_cast<size_t>(k)] = 0.00076f * end_t * h_scale;
        r_n[static_cast<size_t>(k)] = 0.00050f * end_t * h_scale;
      }
      append_round_tube(dst, nvb_a, r_a, 8, BoneMaterialKind::SystemicArtery,  228u, j_pelv);
      append_round_tube(dst, nvb_v, r_v, 8, BoneMaterialKind::SystemicVein,    220u, j_pelv);
      append_round_tube(dst, nvb_n, r_n, 8, BoneMaterialKind::PeripheralNerve, 232u, j_pelv);
    }

    // 2E. Paired Compound Multi-Lobular Mulberry-Shaped Bulbourethral (Cowper's) Gland
    {
      const V3 cowper_ctr = prost_ctr + V3{sgn * 0.0054f * h_scale, -ry_base - 0.0072f * h_scale, -0.0020f * h_scale};
      const std::array<std::array<float, 4>, 4> clobs = {{{ 0.0000f,  0.0000f,  0.0000f, 0.0022f},
                                                          { 0.0010f, +0.0008f, -0.0004f, 0.0017f},
                                                          {-0.0007f, +0.0007f, -0.0006f, 0.0016f},
                                                          { 0.0004f, -0.0009f, -0.0004f, 0.0016f}}};
      for (const auto& cl : clobs) {
        const float r = cl[3] * h_scale;
        append_ellipsoid(dst, cowper_ctr + V3{sgn * cl[0] * h_scale, cl[1] * h_scale, cl[2] * h_scale},
                         V3{r, 0.0f, 0.0f}, V3{0.0f, r * 0.96f, 0.0f}, V3{0.0f, 0.0f, r * 0.92f},
                         9, 12, BoneMaterialKind::ReproductiveGlandularStroma, 224u, j_pelv);
      }
      std::vector<V3> cd_p(12);
      std::vector<float> cd_r(12, 0.00050f * h_scale);
      const V3 cd_end = prost_ctr + V3{sgn * 0.0012f * h_scale, -ry_base - 0.0170f * h_scale, +0.0026f * h_scale};
      for (int k = 0; k < 12; ++k) {
        const float t = static_cast<float>(k) / 11.0f;
        cd_p[static_cast<size_t>(k)] = lerp3(cowper_ctr, cd_end, t) +
            V3{sgn * 0.0008f * std::sin(kPi * t) * h_scale, 0.0f, 0.0009f * std::sin(kPi * t) * h_scale};
      }
      append_round_tube(dst, cd_p, cd_r, 8, BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv);
    }

    // 2F. Paired Slender Anterior Puboprostatic Fascial Sheets
    if (!sagittal_cutaway) {
      uint8_t dummy_ao = 220u;
      const float th_pp = (sgn > 0.0f) ? 0.66f : (2.0f * kPi - 0.66f);
      const V3 pp0 = eval_prostate_pt(-0.46f, th_pp, dummy_ao);
      const V3 pp1 = pp0 + V3{sgn * 0.0018f * h_scale, -0.0010f * h_scale, +0.0022f * h_scale};
      append_smooth_tube(dst, {pp0, lerp3(pp0, pp1, 0.5f), pp1},
                         {0.0010f * h_scale, 0.00085f * h_scale, 0.00038f * h_scale},
                         {0.00028f * h_scale, 0.00024f * h_scale, 0.00014f * h_scale},
                         8, BoneMaterialKind::ReproductivePeritonealFold, 218u, j_pelv);
    }
  };

  auto build_santorini = [&](ProceduralBoneMesh& dst) {
    constexpr int n_sv = 40;
    std::vector<V3> sant_p(static_cast<size_t>(n_sv));
    std::vector<float> sant_r(static_cast<size_t>(n_sv));
    for (int k = 0; k < n_sv; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(n_sv - 1);
      const float th = -1.18f + 2.36f * t;
      const float sth = std::sin(th);
      const float phi = -0.50f + 0.46f * (sth * sth);
      uint8_t dummy_ao = 220u;
      const V3 sp = eval_prostate_pt(phi, (th < 0.0f) ? (2.0f * kPi + th) : th, dummy_ao);
      const V3 out_n = norm3(sp - prost_ctr);
      sant_p[static_cast<size_t>(k)] = sp + out_n * (0.00080f * h_scale);
      const float tap = std::sqrt(std::max(0.20f, std::sin(kPi * (0.05f + 0.90f * t))));
      sant_r[static_cast<size_t>(k)] = 0.00090f * tap * h_scale;
    }
    append_round_tube(dst, sant_p, sant_r, 8, BoneMaterialKind::SystemicVein, 218u, j_pelv);
    for (int side = 0; side < 2; ++side) {
      const float s_th = (side == 0) ? 1.0f : -1.0f;
      std::vector<V3> trib_p(14);
      std::vector<float> trib_r(14);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        const float th = s_th * (0.18f + 0.48f * t);
        const float phi = -0.46f + 0.62f * t + 0.06f * std::sin(kPi * t);
        uint8_t dummy_ao = 220u;
        const V3 sp = eval_prostate_pt(phi, (th < 0.0f) ? (2.0f * kPi + th) : th, dummy_ao);
        trib_p[static_cast<size_t>(k)] = sp + norm3(sp - prost_ctr) * (0.00055f * h_scale);
        trib_r[static_cast<size_t>(k)] = (0.00054f * (1.0f - 0.55f * t)) * h_scale;
      }
      append_round_tube(dst, trib_p, trib_r, 7, BoneMaterialKind::SystemicVein, 220u, j_pelv);
    }
  };

  if (!sagittal_cutaway) {
    // 8 independent anatomical units dispatched in parallel and merged in fixed canonical order (1T == 8T bit-exact).
    std::array<ProceduralBoneMesh, 8> slots{};
    bs::parallel_for(0u, 8u, [&](size_t task_id) {
      switch (task_id) {
        case 0u: build_prostate_unit(slots[0]); break;
        case 1u: build_side_sv(slots[1], +1.0f); break;
        case 2u: build_side_sv(slots[2], -1.0f); break;
        case 3u: build_side_testis_vas(slots[3], +1.0f); break;
        case 4u: build_side_testis_vas(slots[4], -1.0f); break;
        case 5u: build_side_nvb_cowper(slots[5], +1.0f); break;
        case 6u: build_side_nvb_cowper(slots[6], -1.0f); break;
        case 7u: build_santorini(slots[7]); break;
        default: break;
      }
    }, 1u);
    for (size_t i = 0u; i < 8u; ++i) {
      merge_bone_mesh_male(out_mesh, slots[i]);
    }
  } else {
    // Cutaway mode: run prostate cutaway, left SV, and left NVB/Cowper in parallel, then run
    // left testis/epididymis/cord cutaway at top level so its 22 convoluted tubules + 7 veins
    // fan out across all worker threads via `bs::parallel_for`.
    std::array<ProceduralBoneMesh, 3> slots{};
    bs::parallel_for(0u, 3u, [&](size_t task_id) {
      if (task_id == 0u) build_prostate_unit(slots[0]);
      else if (task_id == 1u) build_side_sv(slots[1], +1.0f);
      else build_side_nvb_cowper(slots[2], +1.0f);
    }, 1u);
    ProceduralBoneMesh testis_vas_slot{};
    build_side_testis_vas(testis_vas_slot, +1.0f);

    merge_bone_mesh_male(out_mesh, slots[0]);
    merge_bone_mesh_male(out_mesh, slots[1]);
    merge_bone_mesh_male(out_mesh, testis_vas_slot);
    merge_bone_mesh_male(out_mesh, slots[2]);
  }
#else
  (void)out_mesh; (void)prost_ctr_in; (void)pf; (void)bph_s; (void)h_scale;
  (void)age_u; (void)sagittal_cutaway; (void)j_pelv;
#endif
}

}  // namespace bs::anatomy
