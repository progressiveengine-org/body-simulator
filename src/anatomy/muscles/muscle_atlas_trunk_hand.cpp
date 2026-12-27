// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `COMPLEMENT 2` and `COMPLEMENT 2B` of the clinical myology atlas (`BMYO0001`) path.
 *
 *   - TrunkCore: organically rounded broad fan Latissimus Dorsi, seamless diamond Thoracolumbar
 *     Fascia, and the sculpted six-pack Rectus Abdominis + Pyramidalis.
 *   - UpperLimb: palmar aponeurosis fan, ten dorsal digital extensor expansion hoods, and ten
 *     palmar flexor tendon sheaths with A1..A5 annular pulleys.
 *
 * Every numeric expression is preserved verbatim from the monolithic `muscle_system.cpp`.
 */
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/muscles/muscle_common.h"

namespace bs::anatomy::muscle_detail {

void MuscleBuildContext::build_atlas_trunk_core() {
  // COMPLEMENT 2 (TrunkCore): Organically Rounded Broad Fan Latissimus Dorsi + Seamless Diamond
  // Thoracolumbar Fascia + Sculpted 6-Pack Rectus Abdominis & Pyramidalis!
  if (has_muscle_region(opts.regions, MuscleRegionMask::TrunkCore)) {
    auto& tm = rmeshes[1];
    const BoneIndex* st = get_b("Sternum");
    const BoneIndex* t7 = get_b("T7");
    const BoneIndex* t10 = get_b("T10");
    const BoneIndex* l3 = get_b("L3");
    const BoneIndex* sac = get_b("Sacrum");
    const BoneIndex* pl_l = get_b("Pelvis_L");
    const BoneIndex* pl_r = get_b("Pelvis_R");
    const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
    const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
    const uint8_t j_pv = static_cast<uint8_t>(RigJointId::PelvisRoot);

    // Sample live posterior Z envelope of deep BP3D back muscles (Erector spinae, Serratus posterior inferior)
    // EXCLUDING ascending Trapezius (which sits SUPERFICIAL to upper Latissimus at T6..T11!)
    const size_t bp3d_trunk_nv = tm.positions.size() / 3u;
    auto sample_back_env_z = [&](float qx, float qy, float fallback_z) -> float {
      float min_z = fallback_z;
      for (size_t i = 0; i < bp3d_trunk_nv; ++i) {
        const float px = tm.positions[i * 3u + 0u];
        const float py = tm.positions[i * 3u + 1u];
        const float pz = tm.positions[i * 3u + 2u];
        if (pz < -0.045f && std::fabs(px - qx) < 0.024f && std::fabs(py - qy) < 0.024f) {
          // Only push behind deep paraspinal erectors (not behind superficial ascending trapezius at upper back!)
          if (py < 1.24f * h_scale || std::fabs(px) > 0.068f * h_scale) {
            min_z = std::min(min_z, pz);
          }
        }
      }
      return min_z;
    };

    // 2a. Silky-Smooth Diamond Thoracolumbar Aponeurosis draped flush over lumbar Erector Spinae (T11..Sacrum)
    if (opts.include_fasciae && t10 && sac && pl_l && pl_r) {
      constexpr int kU = 18, kV = 14;
      std::vector<Vec3> fp(kU * kV), fn(kU * kV);
      std::vector<float> ft(kU * kV, 0.0014f);
      // Pearly-ivory aponeurotic tendon tone (96u) matches medial LatissimusDorsi aponeurosis seamlessly!
      std::vector<uint8_t> fm(kU * kV, 96u);
      std::vector<uint8_t> fj(kU * kV, j_lu), fjb(kU * kV, j_lu);
      std::vector<float> fwa(kU * kV, 1.0f);
      const AnchorPoint top_c = resolve_bone_anchor(t10, 0.50f, 0.15f, 0.08f, {0.0f, 0.0f, -1.0f}, -1.5f);
      const AnchorPoint bot_c = resolve_bone_anchor(sac, 0.50f, 0.25f, 0.08f, {0.0f, 0.0f, -1.0f}, -1.5f);
      const AnchorPoint ic_l = resolve_bone_anchor(pl_l, 0.45f, 0.88f, 0.22f, {0.30f, 0.15f, -0.92f}, -1.5f);
      const AnchorPoint ic_r = resolve_bone_anchor(pl_r, 0.45f, 0.88f, 0.22f, {-0.30f, 0.15f, -0.92f}, -1.5f);
      for (int iu = 0; iu < kU; ++iu) {
        const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0=T11 .. 1=Sacrum
        const Vec3 mid_p = lerp3(top_c.pos, bot_c.pos, fu);
        const float half_w = (0.006f + 0.044f * std::pow(sin_pi01(std::pow(fu, 0.88f)), 1.15f)) * h_scale;
        for (int iv = 0; iv < kV; ++iv) {
          const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
          const float lat = (fv - 0.5f) * 2.0f;
          const Vec3 ic_side = (lat >= 0.0f) ? ic_l.pos : ic_r.pos;
          Vec3 p = {mid_p.x + lat * half_w, mid_p.y, mid_p.z + 0.020f * (lat * lat)};
          if (fu > 0.55f && std::fabs(lat) > 0.42f) {
            p = lerp3(p, ic_side, 0.28f * ((fu - 0.55f) / 0.45f) * std::sin(kPi * fv));
          }
          const float env_z = sample_back_env_z(p.x, p.y, p.z);
          p.z = std::min(p.z, env_z - 0.0014f);
          const size_t k = static_cast<size_t>(iu * kV + iv);
          fp[k] = p;
          fn[k] = normalize({lat * 0.28f, 0.0f, -0.96f});
          if (fu < 0.40f) {
            fj[k] = j_th; fjb[k] = j_lu; fwa[k] = std::clamp((0.40f - fu) / 0.40f, 0.0f, 1.0f);
          } else {
            fj[k] = j_lu; fjb[k] = j_pv; fwa[k] = std::clamp((1.0f - fu) / 0.60f, 0.0f, 1.0f);
          }
        }
      }
      for (int pass = 0; pass < 2; ++pass) {
        for (int iu = 1; iu + 1 < kU; ++iu) {
          for (int iv = 1; iv + 1 < kV; ++iv) {
            const size_t k = static_cast<size_t>(iu * kV + iv);
            fp[k].z = 0.50f * fp[k].z + 0.125f * (fp[(iu-1)*kV + iv].z + fp[(iu+1)*kV + iv].z +
                                                  fp[iu*kV + (iv-1)].z + fp[iu*kV + (iv+1)].z);
          }
        }
      }
      append_curved_sheet(tm, kU, kV, fp, fn, ft, fm, fj, 0.18f, &fjb, &fwa);
      record_sheet_state("ThoracolumbarFascia", "TA2:2391", "Fascia thoracolumbalis",
                         MuscleRegionMask::TrunkCore, true, 240.0f, 8.0f, 0.0f);
    }

    // 2a2. Upper-Back Trapezius Speculum Rhomboideum Aponeurosis & Nuchal Raphe (C2..T8 midline):
    // Bridges BP3D's transverse/ascending Trapezius diamond recess seamlessly and covers C2/C3 bifid spinous tips!
    const BoneIndex* c2 = get_b("C2");
    const BoneIndex* c7 = get_b("C7");
    const BoneIndex* t8_sp = get_b("T8");
    if (opts.include_fasciae && c7 && (t8_sp || t7)) {
      constexpr int kTU = 22, kTV = 13;
      std::vector<Vec3> sp(kTU * kTV), sn(kTU * kTV);
      std::vector<float> st_a(kTU * kTV, 0.0010f);
      std::vector<uint8_t> sm(kTU * kTV, 95u), sj(kTU * kTV, j_th), sjb(kTU * kTV, j_th);
      std::vector<float> swa(kTU * kTV, 1.0f);
      const uint8_t j_nk = static_cast<uint8_t>(RigJointId::Cervical);
      const AnchorPoint p_top = resolve_bone_anchor(c2 ? c2 : c7, 0.50f, 0.72f, 0.08f, {0.0f, 0.0f, -1.0f}, -0.8f);
      const AnchorPoint p_c7  = resolve_bone_anchor(c7, 0.50f, 0.50f, 0.06f, {0.0f, 0.0f, -1.0f}, -3.2f);
      const AnchorPoint p_bot = resolve_bone_anchor(t8_sp ? t8_sp : t7, 0.50f, 0.15f, 0.06f, {0.0f, 0.0f, -1.0f}, -0.9f);
      for (int iu = 0; iu < kTU; ++iu) {
        const float fu = static_cast<float>(iu) / static_cast<float>(kTU - 1);  // 0=C2 nuchal .. 0.36=C7 .. 1.0=T8
        const Vec3 mid_p = (fu < 0.36f) ? lerp3(p_top.pos, p_c7.pos, fu / 0.36f)
                                        : lerp3(p_c7.pos, p_bot.pos, (fu - 0.36f) / 0.64f);
        // Slim anatomical nuchal raphe over C2..C6 flaring modestly into speculum rhomboideum across C7..T6!
        const float diam = std::exp(-std::pow((fu - 0.56f) / 0.25f, 2.0f));
        const float end_pin = sin_pi01(fu);
        const float half_w = (0.0045f + 0.026f * diam) * (0.35f + 0.65f * std::pow(end_pin, 0.35f)) * h_scale;
        for (int iv = 0; iv < kTV; ++iv) {
          const float fv = static_cast<float>(iv) / static_cast<float>(kTV - 1);
          const float lat = (fv - 0.5f) * 2.0f;
          Vec3 q = {mid_p.x + lat * half_w, mid_p.y, mid_p.z + 0.008f * (lat * lat) * end_pin * h_scale};
          if (iu > 0 && iu + 1 < kTU) {
            float min_z = q.z;
            for (size_t i = 0; i < bp3d_trunk_nv; ++i) {
              const float px = tm.positions[i * 3u + 0u];
              const float py = tm.positions[i * 3u + 1u];
              const float pz = tm.positions[i * 3u + 2u];
              if (pz < -0.055f && std::fabs(px - q.x) < 0.026f && std::fabs(py - q.y) < 0.026f) {
                min_z = std::min(min_z, pz);
              }
            }
            const float t5_boost = std::exp(-std::pow((fu - 0.72f) / 0.14f, 2.0f));
            const float z_tgt = std::min(q.z, min_z - (0.0012f + 0.0022f * t5_boost) * (1.0f - 0.45f * lat * lat));
            q.z = std::lerp(q.z, z_tgt, std::pow(end_pin, 0.40f));
          }
          const size_t k = static_cast<size_t>(iu * kTV + iv);
          sp[k] = q;
          sn[k] = normalize({lat * 0.24f, 0.0f, -0.97f});
          st_a[k] = (0.00060f + 0.00065f * std::sin(kPi * fv) * (0.45f + 0.55f * diam)) * h_scale;
          // Realistic slender pearly central speculum feathering smoothly into crimson Trapezius muscle!
          const float red_edge = std::clamp((std::fabs(lat) - 0.34f) / 0.44f, 0.0f, 1.0f);
          const float low_red = std::clamp((fu - 0.62f) / 0.24f, 0.0f, 1.0f);
          const float w_red = std::max(red_edge, low_red * 0.92f);
          sm[k] = static_cast<uint8_t>(94 - static_cast<int>(std::lround(w_red * 43.0f)));
          sj[k] = (fu < 0.36f) ? j_nk : j_th;
          sjb[k] = j_th;
          swa[k] = (fu < 0.36f) ? std::clamp((0.36f - fu) / 0.28f, 0.0f, 1.0f) : 1.0f;
        }
      }
      for (int pass = 0; pass < 2; ++pass) {
        for (int iu = 1; iu + 1 < kTU; ++iu) {
          for (int iv = 1; iv + 1 < kTV; ++iv) {
            const size_t k = static_cast<size_t>(iu * kTV + iv);
            sp[k].z = 0.50f * sp[k].z + 0.125f * (sp[(iu - 1) * kTV + iv].z + sp[(iu + 1) * kTV + iv].z +
                                                  sp[iu * kTV + (iv - 1)].z + sp[iu * kTV + (iv + 1)].z);
          }
        }
      }
      append_curved_sheet(tm, kTU, kTV, sp, sn, st_a, sm, sj, 0.16f, &sjb, &swa);
      record_sheet_state("TrapeziusSpeculumAponeurosis", "TA2:2256", "Aponeurosis musculi trapezii (speculum rhomboideum)",
                         MuscleRegionMask::TrunkCore, true, 165.0f, 4.2f, 0.0f);
    }

    // 2b. Bilateral Organically Rounded Sweeping Fan Latissimus Dorsi + Sculpted 6-Pack Rectus Abdominis!
    const BoneIndex* t6 = get_b("T6");
    const BoneIndex* t12 = get_b("T12");
    const BoneIndex* l4 = get_b("L4");
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const BoneIndex* pelv = get_b(std::string("Pelvis") + suf);
      const BoneIndex* hum = get_b(std::string("Humerus") + suf);
      const BoneIndex* scap = get_b(std::string("Scapula") + suf);
      const BoneIndex* r6 = get_b(std::string("Rib6") + suf);
      const BoneIndex* r8 = get_b(std::string("Rib8") + suf);
      const BoneIndex* r10 = get_b(std::string("Rib10") + suf);
      const uint8_t j_arm = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);

      // Organically Rounded Broad Fan Latissimus Dorsi (24 x 20 grid, parabolic corner rounding -> ZERO 90-deg corners!)
      if ((t6 || t7) && l3 && pelv && hum) {
        constexpr int kU = 24, kV = 20;
        std::vector<Vec3> lp(kU * kV), ln(kU * kV);
        std::vector<float> lt(kU * kV);
        std::vector<uint8_t> lm(kU * kV), lj(kU * kV, j_th), lj_b(kU * kV, j_arm);
        std::vector<float> lw_a(kU * kV, 1.0f);
        const AnchorPoint o_top = resolve_bone_anchor(t6 ? t6 : t7, 0.50f, 0.42f, 0.06f, {s * 0.15f, 0.0f, -0.98f}, -3.0f);
        const AnchorPoint o_t12 = resolve_bone_anchor(t12 ? t12 : t10, 0.50f, 0.50f, 0.06f, {s * 0.18f, 0.0f, -0.98f}, -3.6f);
        const AnchorPoint o_l4  = resolve_bone_anchor(l4 ? l4 : l3, 0.50f, 0.45f, 0.06f, {s * 0.22f, 0.0f, -0.97f}, -3.6f);
        const AnchorPoint o_ic  = resolve_bone_anchor(pelv, 0.56f, 0.78f, 0.28f, {s * 0.48f, 0.12f, -0.86f}, -2.4f);
        const AnchorPoint h_ins = resolve_bone_anchor(hum, 0.26f, 0.84f, 0.55f, {-s * 0.50f, 0.0f, 0.85f}, 1.0f);
        const Vec3 ax_via = scap ? bone_hug_via(scap, 0.62f, 0.14f, 0.12f, {s * 0.36f, -0.04f, -0.93f}, 14.0f)
                                 : lerp3(o_top.pos, h_ins.pos, 0.55f);
        const Vec3 mid_rib = r8 ? bone_hug_via(r8, 0.90f, 0.46f, 0.34f, {s * 0.72f, 0.0f, -0.68f}, 13.0f)
                                : lerp3(o_t12.pos, h_ins.pos, 0.52f);
        const Vec3 low_rib = r10 ? bone_hug_via(r10, 0.88f, 0.42f, 0.38f, {s * 0.78f, -0.05f, -0.60f}, 11.0f)
                                 : lerp3(o_ic.pos, h_ins.pos, 0.48f);

        for (int iu = 0; iu < kU; ++iu) {
          const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0=Medial/Iliac origin .. 1=Humerus insertion
          for (int iv = 0; iv < kV; ++iv) {
            const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);  // 0=Superior (T6) .. 1=Inferior (Iliac crest)
            Vec3 orig_v{};
            if (fv < 0.36f) orig_v = lerp3(o_top.pos, o_t12.pos, fv / 0.36f);
            else if (fv < 0.72f) orig_v = lerp3(o_t12.pos, o_l4.pos, (fv - 0.36f) / 0.36f);
            else orig_v = lerp3(o_l4.pos, o_ic.pos, (fv - 0.72f) / 0.28f);

            // Smooth anatomical rounding while sweeping cleanly OVER the inferior angle of the scapula!
            const float sup_round = std::pow(1.0f - fv, 2.4f);
            const float inf_round = std::pow(fv, 3.0f);
            orig_v.x += s * (0.010f * sup_round + 0.004f);
            orig_v.y -= (0.006f * sup_round - 0.010f * inf_round) * (1.0f - fu);

            // Parabolic smooth blend across vertical control rail (ax_via -> mid_rib -> low_rib)
            const float omv = 1.0f - fv;
            const Vec3 ctrl_v = ax_via * (omv * omv) + mid_rib * (2.0f * omv * fv) + low_rib * (fv * fv);
            const float fu_eff = std::clamp(fu + (0.07f * sup_round + 0.08f * inf_round) * (1.0f - fu) * (1.0f - fu), 0.0f, 1.0f);
            const float om = 1.0f - fu_eff;
            Vec3 p = orig_v * (om * om) + ctrl_v * (2.0f * om * fu_eff) + h_ins.pos * (fu_eff * fu_eff);
            for (const BoneIndex* rb : {r6, r8, r10}) {
              if (rb) p = deflect_from_bone(p, rb, 0.0080f);
            }
            if (scap) p = deflect_from_bone(p, scap, 0.0105f);
            if (fu < 0.68f) {
              const float drape_w = std::clamp((0.68f - fu) / 0.25f, 0.0f, 1.0f);
              const float env_z = sample_back_env_z(p.x, p.y, p.z);
              // Keep only medial spine strip tucked gently beneath ascending Trapezius (NEVER over lateral scapula tip!)
              const float trap_tuck = (fv < 0.28f && fu < 0.28f) ? (0.0022f * (1.0f - fv / 0.28f) * (1.0f - fu / 0.28f)) : 0.0f;
              const float target_z = std::min(p.z, env_z - 0.0032f * drape_w) + trap_tuck;
              p.z = lerp3(p, {p.x, p.y, target_z}, drape_w).z;
            }
            const Vec3 n_out = normalize({s * (0.24f + 0.66f * fu), -0.08f * fv, -(0.94f - 0.55f * fu)});
            const size_t k = static_cast<size_t>(iu * kV + iv);
            lp[k] = p;
            ln[k] = n_out;
            const float border_taper = std::pow(sin_pi01(fu) * (0.35f + 0.65f * sin_pi01(fv)), 0.70f);
            lt[k] = (0.0014f + 0.0056f * border_taper) * global_rad_scale;
            // Silky curved thoracolumbar aponeurosis feathering (matches diamond ThoracolumbarFascia seamlessly!)
            const float apo_med = 0.05f + 0.26f * std::pow(sin_pi01((fv - 0.22f) / 0.78f), 1.25f);
            const float tw = std::max(std::clamp((apo_med - fu) / 0.14f, 0.0f, 1.0f),
                                      std::clamp((fu - 0.80f) / 0.16f, 0.0f, 1.0f));
            lm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 46.0f)));
            lj[k] = (fu < 0.35f && fv > 0.45f) ? j_lu : j_th;
            lj_b[k] = j_arm;
            const float arm_t = std::clamp((fu - 0.70f) / 0.28f, 0.0f, 1.0f);
            lw_a[k] = 1.0f - (arm_t * arm_t * (3.0f - 2.0f * arm_t));
          }
        }
        // 2-pass spatial smooth across Latissimus surface (silky-smooth contour, ZERO jagged edges!)
        for (int pass = 0; pass < 2; ++pass) {
          std::vector<Vec3> nxt = lp;
          for (int iu = 1; iu + 1 < kU; ++iu) {
            for (int iv = 0; iv < kV; ++iv) {
              const size_t k = static_cast<size_t>(iu * kV + iv);
              Vec3 sum = lp[k] * 4.0f + lp[(iu - 1) * kV + iv] + lp[(iu + 1) * kV + iv];
              float w = 6.0f;
              if (iv > 0)      { sum = sum + lp[iu * kV + (iv - 1)]; w += 1.0f; }
              if (iv + 1 < kV) { sum = sum + lp[iu * kV + (iv + 1)]; w += 1.0f; }
              nxt[k] = sum * (1.0f / w);
            }
          }
          lp = std::move(nxt);
        }
        append_curved_sheet(tm, kU, kV, lp, ln, lt, lm, lj, 0.18f, &lj_b, &lw_a);
        record_sheet_state(std::string("LatissimusDorsi") + suf, "TA2:2342", "Musculus latissimus dorsi",
                           MuscleRegionMask::TrunkCore, false, 340.0f, 18.5f, 12.0f);
      }

      // Crisp Sculpted 6-Pack Rectus Abdominis (proud inside tucked Linea Semilunaris rectus window — ZERO slits!)
      if (st && pelv) {
        constexpr int kU = 24, kV = 10;
        std::vector<Vec3> rp(kU * kV), rn(kU * kV);
        std::vector<float> rt(kU * kV);
        std::vector<uint8_t> rm(kU * kV), rj(kU * kV, j_lu), rjb(kU * kV, j_lu);
        std::vector<float> rwa(kU * kV, 1.0f);
        const AnchorPoint top_m = resolve_bone_anchor(st, 0.50f + s * 0.24f, 0.22f, 0.86f, {s * 0.12f, 0.0f, 0.99f}, -3.6f);
        const AnchorPoint bot_m = resolve_bone_anchor(pelv, 0.10f, 0.14f, 0.89f, {s * 0.08f, 0.10f, 0.98f}, -2.8f);
        const Vec3 top_med{s * 0.0065f * h_scale, top_m.pos.y - 0.006f * h_scale, top_m.pos.z + 0.0012f};
        const Vec3 bot_med{s * 0.0048f * h_scale, bot_m.pos.y, bot_m.pos.z + 0.0095f};
        const Vec3 top_lat = top_med + Vec3{s * 0.072f * h_scale, 0.014f * h_scale, -0.014f * h_scale};
        const Vec3 bot_lat = bot_med + Vec3{s * 0.034f * h_scale, 0.002f * h_scale, -0.004f * h_scale};
        for (int iu = 0; iu < kU; ++iu) {
          const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
          // Smooth physiological anterior abdominal wall contour (tucks softly beneath inferior Pectoralis border at top!)
          const float ant_bow = (0.034f * sin_pi01(std::pow(fu, 0.82f)) + 0.0065f * sin_pi01(fu * fu)) * h_scale;
          const float top_tuck = (fu < 0.14f) ? (-0.0042f * (1.0f - fu / 0.14f)) : 0.0f;
          const float pub_taper = (fu > 0.82f) ? (1.0f - 0.38f * std::pow((fu - 0.82f) / 0.18f, 1.5f)) : 1.0f;
          const float width_curve = (1.0f + 0.14f * sin_pi01(fu)) * pub_taper;
          for (int iv = 0; iv < kV; ++iv) {
            const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);  // 0=Linea Alba .. 1=Linea Semilunaris
            const Vec3 p_med = lerp3(top_med, bot_med, fu);
            const Vec3 p_lat_raw = lerp3(top_lat, bot_lat, fu);
            const Vec3 p_lat = p_med + (p_lat_raw - p_med) * width_curve;
            Vec3 p = lerp3(p_med, p_lat, fv);
            // Sculpted 6-pack pillow convexity + crisp transverse inscription dimples!
            float insc = 0.0f;
            for (float ui : {0.20f, 0.43f, 0.65f}) {
              const float du = (fu - ui) / 0.026f;
              insc = std::max(insc, std::exp(-du * du));
            }
            p.z += ant_bow * (1.0f - 0.44f * fv * fv) + (0.0052f - 0.0036f * insc) * sin_pi01(fv) + top_tuck;
            const size_t k = static_cast<size_t>(iu * kV + iv);
            rp[k] = p;
            rn[k] = normalize({s * (0.28f * fv - 0.06f * (1.0f - fv)), 0.0f, 0.96f});
            const float lat_env = std::pow(sin_pi01(fv), 0.50f);
            rt[k] = (0.0034f + 0.0082f * sin_pi01(fu) * lat_env * (1.0f - 0.55f * insc)) * global_rad_scale;
            const float tw = std::max({insc * 0.85f,
                                       std::clamp((0.08f - fu) / 0.08f, 0.0f, 1.0f),
                                       std::clamp((fu - 0.88f) / 0.12f, 0.0f, 1.0f),
                                       0.62f * std::clamp((fv - 0.88f) / 0.12f, 0.0f, 1.0f)});
            rm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 46.0f)));
            if (fu < 0.42f) {
              rj[k] = j_th; rjb[k] = j_lu; rwa[k] = std::clamp((0.42f - fu) / 0.34f, 0.0f, 1.0f);
            } else {
              rj[k] = j_lu; rjb[k] = j_pv; rwa[k] = std::clamp((0.96f - fu) / 0.34f, 0.0f, 1.0f);
            }
          }
        }
        append_curved_sheet(tm, kU, kV, rp, rn, rt, rm, rj, 0.28f, &rjb, &rwa);
        record_sheet_state(std::string("RectusAbdominis") + suf, "TA2:2435", "Musculus rectus abdominis",
                           MuscleRegionMask::TrunkCore, false, 310.0f, 12.0f, 0.0f);
      }
    }
  }
}

void MuscleBuildContext::build_atlas_hand_digits() {
  // COMPLEMENT 2B (UpperLimb — Hand & 10 Digits):
  //   1) Sculpted Palmar Aponeurosis fan bridging flexor retinaculum to MCP heads 2..5
  //   2) 10 Articulated Dorsal Digital Extensor Expansion Hoods (EDC/EPL + MCP sagittal bands)
  //   3) 10 Articulated Palmar Digital Flexor Tendon Sheaths (FDS/FDP/FPL + A1..A5 annular pulleys)
  //   Subdivided densely along every single phalanx (`kU = 25`) so DriveSim finger curling bends
  //   silky-smoothly around steering wheels, levers, and gear knobs with ZERO stretched cobwebs!
  if (has_muscle_region(opts.regions, MuscleRegionMask::UpperLimb)) {
    auto& um = rmeshes[2];
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const uint8_t j_hd = static_cast<uint8_t>((si == 0) ? RigJointId::HandL : RigJointId::HandR);

      // Exact neutral CT anatomical hand basis (matches `drivesim_cockpit_ik.cpp::hand_rest_basis`)
      const Vec3 h_prox = normalize({s * -0.115f, 0.990f, -0.080f});
      const Vec3 h_palm = normalize(Vec3{0.0f, 0.0f, 1.0f} - h_prox * dot({0.0f, 0.0f, 1.0f}, h_prox));

      auto bone_end_along = [](const BoneIndex* bi, const Vec3& dir) -> Vec3 {
        if (!bi || !bi->mesh || bi->mesh->positions.empty()) return {};
        const auto& pos = bi->mesh->positions;
        const size_t nv = pos.size() / 3u;
        float best_d = -1e9f;
        for (size_t i = 0; i < nv; ++i) {
          const float d = pos[i * 3u] * dir.x + pos[i * 3u + 1u] * dir.y + pos[i * 3u + 2u] * dir.z;
          if (d > best_d) best_d = d;
        }
        Vec3 sum{};
        int cnt = 0;
        for (size_t i = 0; i < nv; ++i) {
          const Vec3 p{pos[i * 3u], pos[i * 3u + 1u], pos[i * 3u + 2u]};
          if (dot(p, dir) >= best_d - 0.0022f) { sum = sum + p; ++cnt; }
        }
        return (cnt > 0) ? (sum * (1.0f / static_cast<float>(cnt))) : bi->center;
      };

      auto bone_surface_pt = [](const BoneIndex* bi, const Vec3& c_pt, const Vec3& out_dir, float lift_m) -> Vec3 {
        if (!bi || !bi->mesh || bi->mesh->positions.empty()) return c_pt + out_dir * lift_m;
        const auto& pos = bi->mesh->positions;
        const size_t nv = pos.size() / 3u;
        float max_proj = -1e9f;
        bool found = false;
        for (size_t i = 0; i < nv; ++i) {
          const Vec3 p{pos[i * 3u], pos[i * 3u + 1u], pos[i * 3u + 2u]};
          const Vec3 d = p - c_pt;
          const float ax_off = length(d - out_dir * dot(d, out_dir));
          if (ax_off < 0.0075f) {
            const float pr = dot(d, out_dir);
            if (pr > max_proj) { max_proj = pr; found = true; }
          }
        }
        return c_pt + out_dir * ((found ? max_proj : 0.0042f) + lift_m);
      };

      // 1. Sculpted Palmar Aponeurosis fan (`HandCapitatum` -> MCP 2..5 palmar heads)
      const BoneIndex* cap = get_b(std::string("HandCapitatum") + suf);
      const BoneIndex* m2  = get_b(std::string("HandMeta2") + suf);
      const BoneIndex* m3  = get_b(std::string("HandMeta3") + suf);
      const BoneIndex* m4  = get_b(std::string("HandMeta4") + suf);
      const BoneIndex* m5  = get_b(std::string("HandMeta5") + suf);
      if (opts.include_fasciae && cap && m2 && m3 && m4 && m5) {
        const Vec3 dist_dir = h_prox * -1.0f;
        const Vec3 p_apex = bone_surface_pt(cap, cap->center, h_palm, 0.0024f * h_scale);
        const std::array<Vec3, 4> mcp_p = {
            bone_surface_pt(m2, bone_end_along(m2, dist_dir), h_palm, 0.0018f * h_scale),
            bone_surface_pt(m3, bone_end_along(m3, dist_dir), h_palm, 0.0020f * h_scale),
            bone_surface_pt(m4, bone_end_along(m4, dist_dir), h_palm, 0.0020f * h_scale),
            bone_surface_pt(m5, bone_end_along(m5, dist_dir), h_palm, 0.0018f * h_scale),
        };
        constexpr int kPU = 11, kPV = 13;
        std::vector<Vec3> pp(kPU * kPV), pn(kPU * kPV);
        std::vector<float> pt(kPU * kPV, 0.0012f * h_scale);
        std::vector<uint8_t> pm(kPU * kPV, static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis));
        std::vector<uint8_t> pj(kPU * kPV, j_hd);
        const Vec3 fan_lat = normalize(mcp_p[0] - mcp_p[3]);
        for (int iu = 0; iu < kPU; ++iu) {
          const float fu = static_cast<float>(iu) / static_cast<float>(kPU - 1);
          for (int iv = 0; iv < kPV; ++iv) {
            const float fv = static_cast<float>(iv) / static_cast<float>(kPV - 1);
            const float s_idx = fv * 3.0f;
            const int i0 = std::clamp(static_cast<int>(std::floor(s_idx)), 0, 2);
            const float f0 = s_idx - static_cast<float>(i0);
            const Vec3 p_dst = lerp3(mcp_p[static_cast<size_t>(i0)], mcp_p[static_cast<size_t>(i0 + 1)], f0);
            const Vec3 p_src = p_apex + fan_lat * ((0.5f - fv) * 0.012f * h_scale);
            Vec3 q = lerp3(p_src, p_dst, fu) + h_palm * (0.0018f * std::sin(kPi * fu) * std::sin(kPi * fv) * h_scale);
            const size_t k = static_cast<size_t>(iu * kPV + iv);
            pp[k] = q;
            pn[k] = normalize(h_palm + fan_lat * ((0.5f - fv) * 0.18f));
            pt[k] = (0.00075f + 0.00085f * std::sin(kPi * fu) * (0.45f + 0.55f * std::sin(kPi * fv))) * h_scale;
          }
        }
        append_curved_sheet(um, kPU, kPV, pp, pn, pt, pm, pj, 0.25f);
        record_sheet_state(std::string("PalmarAponeurosis") + suf, "TA2:2598", "Aponeurosis palmaris",
                           MuscleRegionMask::UpperLimb, true, 54.0f, 1.4f, 0.0f);
      }

      // 1B. Separate High-Res Bone-Conformal Hand Intrinsics (Replaces coarse merged BP3D FJ1509/1510/1511!)
      //     - 4 Dorsal Interossei (TA2:2589): bipennate fleshy cushions tucked strictly BETWEEN metacarpal shafts
      //       (recessed cleanly below dorsal bone crests -> ZERO protrusion through bone, ZERO 90-deg tearing!)
      //     - 3 Palmar Interossei (TA2:2590) + 4 Lumbricals (TA2:2588): clean palmar intermetacarpal slips!
      const BoneIndex* m1 = get_b(std::string("HandMeta1") + suf);
      const std::array<const BoneIndex*, 5> metas = {m1, m2, m3, m4, m5};
      {
        const Vec3 dist_dir = h_prox * -1.0f;
        const Vec3 h_dors = h_palm * -1.0f;
        auto emit_hand_intrinsic = [&](const std::string& nm, const char* ta2, const char* latin,
                                       const Vec3& p0, const Vec3& p1, const Vec3& out_n,
                                       float w_mid_m, float thick_m, float pcsa_cm2) {
          constexpr int kU = 13, kV = 7;
          std::vector<Vec3> sp(kU * kV), sn(kU * kV);
          std::vector<float> st(kU * kV);
          std::vector<uint8_t> sm(kU * kV, 51u), sj(kU * kV, j_hd);
          const Vec3 tang = normalize(p1 - p0);
          const Vec3 n_u = normalize(out_n - tang * dot(out_n, tang));
          const Vec3 lat = normalize(cross(tang, n_u));
          for (int iu = 0; iu < kU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
            const Vec3 c_u = lerp3(p0, p1, fu);
            const float w_u = w_mid_m * (0.28f + 0.72f * std::pow(sin_pi01(fu), 0.55f));
            for (int iv = 0; iv < kV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
              const float lf = (fv - 0.5f) * 2.0f;
              const size_t k = static_cast<size_t>(iu * kV + iv);
              sp[k] = c_u + lat * (lf * 0.5f * w_u) + n_u * (0.0005f * (1.0f - lf * lf) * sin_pi01(fu));
              sn[k] = normalize(n_u + lat * (0.35f * lf));
              const float env = std::pow(sin_pi01(fu), 0.50f) * std::sqrt(std::max(0.0f, 1.0f - lf * lf));
              st[k] = std::max(0.00045f, thick_m * (0.20f + 0.80f * env));
              const float tw = std::max(0.60f * std::clamp((0.12f - fu) / 0.12f, 0.0f, 1.0f),
                                        0.65f * std::clamp((fu - 0.86f) / 0.14f, 0.0f, 1.0f));
              sm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 42.0f)));
            }
          }
          append_curved_sheet(um, kU, kV, sp, sn, st, sm, sj, 0.48f);
          record_sheet_state(nm, ta2, latin, MuscleRegionMask::UpperLimb, false,
                             length(p1 - p0) * 1000.0f, pcsa_cm2, 0.0f);
        };

        // 4 Dorsal Interossei nestled cleanly in intermetacarpal spaces M1-M2, M2-M3, M3-M4, M4-M5!
        // Origin anchored flush at proximal intermetacarpal base (`f0 = 0.08`, biased toward M2 on DI1) -> <2 mm gap!
        for (int di = 0; di < 4; ++di) {
          const BoneIndex* ba = metas[static_cast<size_t>(di)];
          const BoneIndex* bb = metas[static_cast<size_t>(di + 1)];
          if (!ba || !bb) continue;
          const Vec3 a0 = bone_end_along(ba, h_prox);
          const Vec3 a1 = bone_end_along(ba, dist_dir);
          const Vec3 b0 = bone_end_along(bb, h_prox);
          const Vec3 b1 = bone_end_along(bb, dist_dir);
          const float f0 = (di == 0) ? 0.08f : 0.12f;
          const float f1 = (di == 0) ? 0.78f : 0.82f;
          const float wb0 = (di == 0) ? 0.68f : 0.50f;
          const float wb1 = (di == 0) ? 0.72f : 0.50f;
          const Vec3 p0 = lerp3(lerp3(a0, a1, f0), lerp3(b0, b1, f0), wb0) + h_dors * (0.0002f * h_scale);
          const Vec3 p1 = lerp3(lerp3(a0, a1, f1), lerp3(b0, b1, f1), wb1) + h_dors * (0.0002f * h_scale);
          const float gap_w = std::clamp(length(lerp3(a0, a1, 0.5f) - lerp3(b0, b1, 0.5f)) - 0.0068f * h_scale,
                                         0.0044f * h_scale, (di == 0 ? 0.0110f : 0.0074f) * h_scale);
          emit_hand_intrinsic("DorsalInterosseous" + std::to_string(di + 1) + suf, "TA2:2589",
                              "Musculus interosseus dorsalis manus",
                              p0, p1, h_dors, gap_w, (di == 0 ? 0.0034f : 0.0024f) * global_rad_scale,
                              (di == 0 ? 1.8f : 1.0f));
        }

        // 3 Palmar Interossei (M2, M4, M5 palmar intermetacarpal valleys) + 4 Lumbricals (radial palmar M2..M5)
        const std::array<int, 3> pi_idx = {1, 3, 4};
        for (int k = 0; k < 3; ++k) {
          const BoneIndex* bm = metas[static_cast<size_t>(pi_idx[static_cast<size_t>(k)])];
          if (!bm || !m3) continue;
          const Vec3 m_base = bone_end_along(bm, h_prox);
          const Vec3 m_head = bone_end_along(bm, dist_dir);
          const Vec3 to_m3 = normalize(m3->center - bm->center);
          const Vec3 p0 = lerp3(m_base, m_head, 0.14f) + h_palm * (0.0020f * h_scale) + to_m3 * (0.0020f * h_scale);
          const Vec3 p1 = lerp3(m_base, m_head, 0.82f) + h_palm * (0.0018f * h_scale) + to_m3 * (0.0016f * h_scale);
          emit_hand_intrinsic("PalmarInterosseous" + std::to_string(k + 1) + suf, "TA2:2590",
                              "Musculus interosseus palmaris",
                              p0, p1, h_palm, 0.0052f * h_scale, 0.0020f * global_rad_scale, 0.70f);
        }
        for (int li = 0; li < 4; ++li) {
          const BoneIndex* bm = metas[static_cast<size_t>(li + 1)];
          if (!bm) continue;
          const Vec3 m_base = bone_end_along(bm, h_prox);
          const Vec3 m_head = bone_end_along(bm, dist_dir);
          const Vec3 rad_dir = (m2 && m5) ? normalize(m2->center - m5->center) : Vec3{s, 0.0f, 0.0f};
          const Vec3 p0 = lerp3(m_base, m_head, 0.18f) + h_palm * (0.0030f * h_scale) + rad_dir * (0.0018f * h_scale);
          const Vec3 p1 = lerp3(m_base, m_head, 0.88f) + h_palm * (0.0026f * h_scale) + rad_dir * (0.0022f * h_scale);
          emit_hand_intrinsic("Lumbrical" + std::to_string(li + 1) + suf, "TA2:2588",
                              "Musculus lumbricalis manus",
                              p0, p1, h_palm, 0.0038f * h_scale, 0.0016f * global_rad_scale, 0.45f);
        }
      }

      // 2 & 3. Articulated Per-Digit Dorsal Extensor Expansion Hoods (flush across dorsal metacarpal -> DistP!)
      //        + Palmar Flexor Tendon Sheaths & A1-A5 Pulleys (Digits 1..5!)
      for (int dig = 1; dig <= 5; ++dig) {
        const std::string ds = std::to_string(dig);
        const BoneIndex* bm = get_b("HandMeta"  + ds + suf);
        const BoneIndex* bp = get_b("HandProxP" + ds + suf);
        const BoneIndex* bd = get_b("HandDistP" + ds + suf);
        const BoneIndex* bmid = (dig >= 2) ? get_b("HandMidP" + ds + suf) : nullptr;
        if (!bm || !bp || !bd) continue;

        const Vec3 dist_dir = normalize(bd->center - bm->center);
        Vec3 d_palm = h_palm;
        if (dig == 1) {
          const Vec3 to_palm = m3 ? normalize(m3->center - bm->center) : h_palm;
          d_palm = normalize(h_palm * 0.65f + to_palm * 0.55f);
        }
        d_palm = normalize(d_palm - dist_dir * dot(d_palm, dist_dir));
        const Vec3 d_dors = d_palm * -1.0f;

        std::vector<Vec3> dors_nodes, palm_nodes;
        std::vector<float> dors_w, palm_w;
        const float dig_scale = (dig == 1) ? 1.10f : ((dig == 5) ? 0.80f : ((dig == 3) ? 1.00f : 0.92f));
        const Vec3 meta_base = bone_end_along(bm, dist_dir * -1.0f);
        const Vec3 meta_mid  = bm->center;
        const Vec3 meta_head = bone_end_along(bm, dist_dir);
        const Vec3 prox_base = bone_end_along(bp, dist_dir * -1.0f);
        const Vec3 prox_mid  = bp->center;
        const Vec3 prox_head = bone_end_along(bp, dist_dir);
        const Vec3 dist_base = bone_end_along(bd, dist_dir * -1.0f);
        const Vec3 dist_mid  = lerp3(dist_base, bd->center, 0.55f);

        // Each dorsal extensor tendon fans smoothly from its own carpometacarpal base (NO single-point tent-pole!)
        if (dig >= 2 && cap) {
          const Vec3 wrist_entry = lerp3(bone_surface_pt(bm, meta_base, d_dors, 0.0008f * h_scale) - dist_dir * (0.011f * h_scale),
                                         bone_surface_pt(cap, cap->center, d_dors, 0.0008f * h_scale), 0.35f);
          dors_nodes.push_back(wrist_entry); dors_w.push_back(0.0028f * dig_scale * h_scale);
        }
        dors_nodes.push_back(bone_surface_pt(bm, meta_base, d_dors, 0.0007f * h_scale)); dors_w.push_back(0.0030f * dig_scale * h_scale);
        dors_nodes.push_back(bone_surface_pt(bm, meta_mid,  d_dors, 0.0006f * h_scale)); dors_w.push_back(0.0034f * dig_scale * h_scale);
        dors_nodes.push_back(bone_surface_pt(bm, meta_head, d_dors, 0.0009f * h_scale)); dors_w.push_back(0.0064f * dig_scale * h_scale);
        dors_nodes.push_back(bone_surface_pt(bp, prox_base, d_dors, 0.0009f * h_scale)); dors_w.push_back(0.0060f * dig_scale * h_scale);
        dors_nodes.push_back(bone_surface_pt(bp, prox_mid,  d_dors, 0.0007f * h_scale)); dors_w.push_back(0.0046f * dig_scale * h_scale);
        dors_nodes.push_back(bone_surface_pt(bp, prox_head, d_dors, 0.0008f * h_scale)); dors_w.push_back(0.0044f * dig_scale * h_scale);

        palm_nodes.push_back(bone_surface_pt(bm, meta_head, d_palm, 0.0009f * h_scale)); palm_w.push_back(0.0052f * dig_scale * h_scale);
        palm_nodes.push_back(bone_surface_pt(bp, prox_base, d_palm, 0.0009f * h_scale)); palm_w.push_back(0.0054f * dig_scale * h_scale);
        palm_nodes.push_back(bone_surface_pt(bp, prox_mid,  d_palm, 0.0008f * h_scale)); palm_w.push_back(0.0048f * dig_scale * h_scale);
        palm_nodes.push_back(bone_surface_pt(bp, prox_head, d_palm, 0.0008f * h_scale)); palm_w.push_back(0.0044f * dig_scale * h_scale);

        if (bmid) {
          const Vec3 mid_base = bone_end_along(bmid, dist_dir * -1.0f);
          const Vec3 mid_ctr  = bmid->center;
          const Vec3 mid_head = bone_end_along(bmid, dist_dir);
          dors_nodes.push_back(bone_surface_pt(bmid, mid_base, d_dors, 0.0008f * h_scale)); dors_w.push_back(0.0042f * dig_scale * h_scale);
          dors_nodes.push_back(bone_surface_pt(bmid, mid_ctr,  d_dors, 0.0006f * h_scale)); dors_w.push_back(0.0036f * dig_scale * h_scale);
          dors_nodes.push_back(bone_surface_pt(bmid, mid_head, d_dors, 0.0007f * h_scale)); dors_w.push_back(0.0034f * dig_scale * h_scale);

          palm_nodes.push_back(bone_surface_pt(bmid, mid_base, d_palm, 0.0008f * h_scale)); palm_w.push_back(0.0042f * dig_scale * h_scale);
          palm_nodes.push_back(bone_surface_pt(bmid, mid_ctr,  d_palm, 0.0008f * h_scale)); palm_w.push_back(0.0040f * dig_scale * h_scale);
          palm_nodes.push_back(bone_surface_pt(bmid, mid_head, d_palm, 0.0007f * h_scale)); palm_w.push_back(0.0035f * dig_scale * h_scale);
        }
        dors_nodes.push_back(bone_surface_pt(bd, dist_base, d_dors, 0.0006f * h_scale)); dors_w.push_back(0.0030f * dig_scale * h_scale);
        dors_nodes.push_back(bone_surface_pt(bd, dist_mid,  d_dors, 0.0004f * h_scale)); dors_w.push_back(0.0022f * dig_scale * h_scale);

        palm_nodes.push_back(bone_surface_pt(bd, dist_base, d_palm, 0.0006f * h_scale)); palm_w.push_back(0.0030f * dig_scale * h_scale);
        palm_nodes.push_back(bone_surface_pt(bd, dist_mid,  d_palm, 0.0005f * h_scale)); palm_w.push_back(0.0022f * dig_scale * h_scale);

        auto emit_digit_tendon_sheet = [&](const std::string& nm, const char* ta2, const char* latin,
                                           const std::vector<Vec3>& nodes, const std::vector<float>& widths,
                                           const Vec3& out_n, float base_thick_m, bool add_pulleys) {
          constexpr int kU = 65, kV = 9;
          std::vector<Vec3> sp(kU * kV), sn(kU * kV);
          std::vector<float> st(kU * kV);
          std::vector<uint8_t> sm(kU * kV, 96u), sj(kU * kV, j_hd);
          const size_t n_seg = nodes.size() - 1u;
          for (int iu = 0; iu < kU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
            const float fseg = fu * static_cast<float>(n_seg);
            const size_t s0 = std::min(n_seg - 1u, static_cast<size_t>(std::floor(fseg)));
            const float fl = std::clamp(fseg - static_cast<float>(s0), 0.0f, 1.0f);
            const Vec3 c_u = lerp3(nodes[s0], nodes[s0 + 1u], fl);
            const float w_u = widths[s0] * (1.0f - fl) + widths[s0 + 1u] * fl;
            const Vec3 tang = normalize(nodes[s0 + 1u] - nodes[s0]);
            const Vec3 n_u = normalize(out_n - tang * dot(out_n, tang));
            const Vec3 lat = normalize(cross(tang, n_u));
            float pulley_boost = 0.0f;
            if (add_pulleys) {
              for (float up : {0.10f, 0.34f, 0.56f, 0.74f, 0.88f}) {
                const float du = (fu - up) / 0.042f;
                pulley_boost = std::max(pulley_boost, std::exp(-du * du));
              }
            }
            for (int iv = 0; iv < kV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
              const float lf = (fv - 0.5f) * 2.0f;
              const size_t k = static_cast<size_t>(iu * kV + iv);
              const float wrap_in = (0.0008f * dig_scale * h_scale) * lf * lf;
              sp[k] = c_u + lat * (lf * 0.5f * w_u) - n_u * wrap_in;
              sn[k] = normalize(n_u + lat * (0.42f * lf));
              const float v_env = 0.30f + 0.70f * std::sqrt(std::max(0.0f, 1.0f - lf * lf));
              const float u_env = 0.42f + 0.58f * std::pow(sin_pi01(fu), 0.25f);
              st[k] = std::max(0.00038f, base_thick_m * (1.0f + 0.28f * pulley_boost) * u_env * v_env);
              sm[k] = (add_pulleys && pulley_boost > 0.55f)
                          ? static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis)
                          : 96u;
            }
          }
          // Smooth 4-pass longitudinal fairing so carpal-to-knuckle and thumb MCP flow is silky continuous!
          for (int pass = 0; pass < 4; ++pass) {
            std::vector<Vec3> nxt = sp;
            for (int iu = 1; iu + 1 < kU; ++iu) {
              for (int iv = 0; iv < kV; ++iv) {
                const size_t k = static_cast<size_t>(iu * kV + iv);
                nxt[k] = (sp[static_cast<size_t>((iu - 1) * kV + iv)] + sp[k] * 2.0f +
                          sp[static_cast<size_t>((iu + 1) * kV + iv)]) * 0.25f;
              }
            }
            sp = std::move(nxt);
          }
          append_curved_sheet(um, kU, kV, sp, sn, st, sm, sj, 0.28f);
          record_sheet_state(nm, ta2, latin, MuscleRegionMask::UpperLimb, true,
                             length(nodes.back() - nodes.front()) * 1000.0f, 0.35f, 0.0f);
        };

        emit_digit_tendon_sheet("ExtensorHood_D" + ds + suf, "TA2:2595", "Aponeurosis dorsalis digiti",
                                dors_nodes, dors_w, d_dors, 0.00062f * h_scale, false);
        emit_digit_tendon_sheet("FlexorSheath_D" + ds + suf, "TA2:2596", "Vagina fibrosa digiti manus (A1-A5)",
                                palm_nodes, palm_w, d_palm, 0.00095f * h_scale, true);
      }
    }
  }
}

}  // namespace bs::anatomy::muscle_detail
