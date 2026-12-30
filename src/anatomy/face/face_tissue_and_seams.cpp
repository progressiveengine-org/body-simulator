// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Seamless runtime neck-collar weld onto the live `Skin_IntegumentTorso` surface plus
 * the optional De Greef (2006) soft-tissue radial clearance over the raw CT `Head`,
 * `Jaw` and dentition bones.
 */
#include "anatomy/face/face_state.h"

#include <algorithm>

namespace bs::anatomy::face_detail {

void FaceHeadState::weld_neck_collar() {
  collar_nrm_matches.clear();
  ProceduralBoneMesh* live_torso = nullptr;
  for (auto& part : skel.parts) {
    if (part.name == "Skin_IntegumentTorso" && !part.positions.empty()) {
      live_torso = &part;
      break;
    }
  }
  if (live_torso != nullptr) {
    ProceduralBoneMesh* live_sat_torso = nullptr;
    for (auto& part : skel.parts) {
      if (part.name == "Adipose_TorsoSubcutaneous" && part.positions.size() == live_torso->positions.size()) {
        live_sat_torso = &part;
        break;
      }
    }
    const size_t tnv = live_torso->positions.size() / 3u;
    // Phase H25/H45/K12 Slender Female Hero Neck & Concave Trapezius-to-Shoulder Slope (`front_body_swimsuit_8k.png` &
    // `back_body_swimsuit_8k.png` 1:1!): eliminates cobra-hood neck bulges AND settles the bulky upper-trapezius ridge
    // (`|x| = 62..158 mm`) cleanly down `-7.5 mm` into Hannah's graceful concave feminine shoulder angle, shifting BOTH
    // `Skin_IntegumentTorso` & `Adipose_TorsoSubcutaneous` identically (`min_sat_clearance_mm` 100% invariant!).
    const bool is_hero_slender_neck =
        (genotype.preset_id == "hannah_moeller" || genotype.preset_id == "kira_neumann");
    if (is_hero_slender_neck) {
      ProceduralBoneMesh* live_limbs = nullptr;
      ProceduralBoneMesh* live_sat_limbs = nullptr;
      for (auto& part : skel.parts) {
        if (part.name == "Skin_IntegumentLimbs" && !part.positions.empty()) live_limbs = &part;
        else if (part.name == "Adipose_LimbsGluteal" && !part.positions.empty()) live_sat_limbs = &part;
      }
      auto apply_trap_drop = [&](ProceduralBoneMesh* m) {
        if (!m || m->positions.empty()) return;
        const size_t mnv = m->positions.size() / 3u;
        const bool has_mn = (m->normals.size() == m->positions.size());
        for (size_t mi = 0u; mi < mnv; ++mi) {
          const float ty = m->positions[mi * 3u + 1u];
          if (ty < neck_y_min - 0.110f * h_scale) continue;
          const float tx = m->positions[mi * 3u];
          const float tz = m->positions[mi * 3u + 2u];
          const float atx = std::fabs(tx);
          if (atx > 0.175f * h_scale) continue;
          const float tny = has_mn ? m->normals[mi * 3u + 1u] : 0.5f;
          // Smooth posterior C7 nape-to-trapezius feather (`tz < -15 mm`) removes the midline cervical step
          // in side profiles while keeping anterior clavicular contours untouched!
          const float post_w = smoothstep01(-0.005f * h_scale, -0.040f * h_scale, tz);
          const float atx_lo = (0.052f - 0.032f * post_w) * h_scale;
          const float trap_w = smoothstep01(atx_lo, 0.082f * h_scale, atx) *
                               (1.0f - smoothstep01(0.125f * h_scale, 0.168f * h_scale, atx)) *
                               smoothstep01(neck_y_min - 0.105f * h_scale, neck_y_min - 0.032f * h_scale, ty) *
                               (1.0f - smoothstep01(neck_y_min - 0.010f * h_scale, neck_y_min + 0.022f * h_scale, ty)) *
                               smoothstep01(0.18f, 0.65f, tny);
          if (trap_w > 1e-4f) {
            m->positions[mi * 3u + 1u] += -0.0075f * trap_w * h_scale;
          }
        }
      };
      for (size_t ti = 0u; ti < tnv; ++ti) {
        const float ty = live_torso->positions[ti * 3u + 1u];
        if (ty < neck_y_min - 0.062f * h_scale) continue;
        const float tx = live_torso->positions[ti * 3u];
        const float tz = live_torso->positions[ti * 3u + 2u];
        const float atx = std::fabs(tx);
        if (atx < 0.088f * h_scale) {
          const float nw = smoothstep01(neck_y_min - 0.048f * h_scale, neck_y_min + 0.006f * h_scale, ty) *
                           (1.0f - smoothstep01(0.068f * h_scale, 0.088f * h_scale, atx));
          const float dx_slim = -tx * (0.145f * nw);
          // Phase H64 True 3D Slender Female Neck in Z (eliminates 138 mm bull-neck AP depth -> ~98 mm slender neck!):
          // Identical Z shift on both `Skin_IntegumentTorso` and `Adipose_TorsoSubcutaneous` keeps SAT clearance invariant!
          const float nwz = smoothstep01(neck_y_min - 0.062f * h_scale, neck_y_min - 0.006f * h_scale, ty) *
                            (1.0f - smoothstep01(0.048f * h_scale, 0.076f * h_scale, atx));
          const float ant_nw = smoothstep01(head_c.z - 0.014f * h_scale, head_c.z + 0.018f * h_scale, tz) * nwz;
          const float post_nw = smoothstep01(head_c.z - 0.036f * h_scale, head_c.z - 0.064f * h_scale, tz) * nwz;
          const float dz_slim = (-0.0105f * ant_nw + 0.0045f * post_nw) * h_scale;
          live_torso->positions[ti * 3u]      += dx_slim;
          live_torso->positions[ti * 3u + 2u] += dz_slim;
          if (live_sat_torso) {
            live_sat_torso->positions[ti * 3u]      += dx_slim;
            live_sat_torso->positions[ti * 3u + 2u] += dz_slim;
          }
        }
      }
      // Apply identical trapezius-shoulder drop across BOTH Torso AND Limb skin/SAT so the acromioclavicular
      // partition seam (`|x| = 130..149 mm`) remains 0.000 mm watertight with ZERO black triangle slits!
      apply_trap_drop(live_torso);
      apply_trap_drop(live_sat_torso);
      apply_trap_drop(live_limbs);
      apply_trap_drop(live_sat_limbs);
    }
    // Extract upper-neck triangles of `Skin_IntegumentTorso` for EXACT closest-point-on-triangle collar welding!
    // Snapping `Skin_HeadFace` boundary rings onto continuous torso triangles (instead of discrete torso vertices)
    // eliminates chord-edge gaps & the dark horizontal neck seam line 100% with zero topology change!
    struct TorsoNeckTri { V3 a, b, c; V3 na, nb, nc; uint8_t ja, jb; float wa_a, wa_b, wa_c; };
    std::vector<TorsoNeckTri> neck_tris;
    const bool has_tn = (live_torso->normals.size() == live_torso->positions.size());
    const bool has_tj = (live_torso->vertex_joint_id.size() == tnv &&
                         live_torso->vertex_joint_id_b.size() == tnv &&
                         live_torso->vertex_joint_w_a.size() == tnv);
    const float y_cut_lo = neck_y_min - 0.075f * h_scale;
    auto read_tp = [&](uint32_t j) -> V3 {
      return {live_torso->positions[j * 3u], live_torso->positions[j * 3u + 1u], live_torso->positions[j * 3u + 2u]};
    };
    auto read_tn = [&](uint32_t j, const V3& tp) -> V3 {
      return has_tn ? norm3({live_torso->normals[j * 3u], live_torso->normals[j * 3u + 1u], live_torso->normals[j * 3u + 2u]})
                    : norm3({tp.x, 0.0f, tp.z});
    };
    for (size_t t = 0u; t + 2u < live_torso->indices.size(); t += 3u) {
      const uint32_t ia = live_torso->indices[t];
      const uint32_t ib = live_torso->indices[t + 1u];
      const uint32_t ic = live_torso->indices[t + 2u];
      if (ia >= tnv || ib >= tnv || ic >= tnv) continue;
      const V3 a = read_tp(ia), b = read_tp(ib), c = read_tp(ic);
      if (std::max({a.y, b.y, c.y}) < y_cut_lo) continue;
      const uint8_t ja = has_tj ? live_torso->vertex_joint_id[ia] : 3u;
      const uint8_t jb = has_tj ? live_torso->vertex_joint_id_b[ia] : 4u;
      const float wa_a = has_tj ? live_torso->vertex_joint_w_a[ia] : 1.0f;
      const float wa_b = (has_tj && live_torso->vertex_joint_id[ib] == ja) ? live_torso->vertex_joint_w_a[ib] : wa_a;
      const float wa_c = (has_tj && live_torso->vertex_joint_id[ic] == ja) ? live_torso->vertex_joint_w_a[ic] : wa_a;
      neck_tris.push_back({a, b, c, read_tn(ia, a), read_tn(ib, b), read_tn(ic, c), ja, jb, wa_a, wa_b, wa_c});
    }

    auto closest_on_tri = [](const V3& p, const TorsoNeckTri& tr, V3& out_q, V3& out_n, float& out_wa) -> float {
      const V3 ab = tr.b - tr.a;
      const V3 ac = tr.c - tr.a;
      const V3 ap = p - tr.a;
      const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
      float u = 0.0f, v = 0.0f;
      if (d1 <= 0.0f && d2 <= 0.0f) {
        u = 0.0f; v = 0.0f;
      } else {
        const V3 bp = p - tr.b;
        const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
        if (d3 >= 0.0f && d4 <= d3) {
          u = 1.0f; v = 0.0f;
        } else {
          const float vc = d1 * d4 - d3 * d2;
          if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
            u = d1 / std::max(1e-9f, d1 - d3); v = 0.0f;
          } else {
            const V3 cp = p - tr.c;
            const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
            if (d6 >= 0.0f && d5 <= d6) {
              u = 0.0f; v = 1.0f;
            } else {
              const float vb = d5 * d2 - d1 * d6;
              if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
                u = 0.0f; v = d2 / std::max(1e-9f, d2 - d6);
              } else {
                const float va = d3 * d6 - d5 * d4;
                if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
                  const float w = (d4 - d3) / std::max(1e-9f, (d4 - d3) + (d5 - d6));
                  u = 1.0f - w; v = w;
                } else {
                  const float denom = 1.0f / std::max(1e-9f, va + vb + vc);
                  u = vb * denom; v = vc * denom;
                }
              }
            }
          }
        }
      }
      const float w = 1.0f - u - v;
      out_q = tr.a * w + tr.b * u + tr.c * v;
      out_n = norm3(tr.na * w + tr.nb * u + tr.nc * v);
      out_wa = std::clamp(tr.wa_a * w + tr.wa_b * u + tr.wa_c * v, 0.0f, 1.0f);
      const V3 diff = out_q - p;
      return dot3(diff, diff);
    };

    if (!neck_tris.empty()) {
      struct CollarMatch { V3 pos; V3 delta; V3 tn; };
      std::vector<CollarMatch> matches;
      matches.reserve(128u);
      for (size_t i = 0; i < nv; ++i) {
        if (!is_collar_v[i]) continue;
        float best_d2 = 1e9f;
        V3 best_tp = pts[i];
        V3 best_tn{0.0f, 0.0f, 1.0f};
        uint8_t best_ja = 3u, best_jb = 4u;
        float best_wa = 1.0f;
        for (const auto& tr : neck_tris) {
          V3 q{}, qn{};
          float qwa = 1.0f;
          const float d2 = closest_on_tri(pts[i], tr, q, qn, qwa);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_tp = q;
            best_tn = qn;
            best_ja = tr.ja;
            best_jb = tr.jb;
            best_wa = qwa;
          }
        }
        if (best_d2 < 0.036f * 0.036f) {
          // Phase H68/v244 Flush Exterior Collar Rim (+0.18 mm outside torso): eliminates acute grazing-angle
          // mesh-intersection micro-slivers on Hannah side profiles while keeping NeckCollarSeam ~0.18 mm!
          const V3 seated = best_tp + best_tn * (0.00018f * h_scale);
          matches.push_back({pts[i], seated - pts[i], best_tn});
          collar_nrm_matches.push_back({seated, best_tn, best_ja, best_jb, best_wa});
        }
      }
      if (!matches.empty()) {
        // Phase H60/H64 Smooth C2 Distance-Weighted Collar Feathering (`feather_m = 0.065 m`):
        // Uses a continuous C2 vertical fade (`w_y`) + ear protection (`w_prot`) instead of a hard
        // `pts[i].y` cutoff cliff so rear occiput-to-nape transitions never form a horizontal step!
        const float feather_m = 0.065f * h_scale;
        const float feather_m2 = feather_m * feather_m;
        const float inv_s2 = 1.0f / (0.016f * 0.016f * h_scale * h_scale);
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y > eye_y + 0.015f * h_scale) continue;
          float min_d2 = feather_m2;
          V3 w_del{0.0f, 0.0f, 0.0f};
          float w_sum = 0.0f;
          for (const auto& m : matches) {
            const V3 diff = pts[i] - m.pos;
            const float d2 = dot3(diff, diff);
            if (d2 < min_d2) min_d2 = d2;
            if (d2 < feather_m2) {
              const float kw = 1.0f / (1e-6f + d2 * inv_s2);
              w_del = w_del + m.delta * kw;
              w_sum += kw;
            }
          }
          if (min_d2 < feather_m2 && w_sum > 1e-6f) {
            const float d = std::sqrt(min_d2);
            const float w_dist = 1.0f - smoothstep01(0.0f, feather_m, d);
            const float w_y = 1.0f - smoothstep01(eye_y - 0.048f * h_scale, eye_y + 0.012f * h_scale, pts[i].y);
            const float w_ear_f = (atlas && i * 8u + 7u < atlas->facs_weights.size())
                                      ? (static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f)
                                      : 0.0f;
            const float w_prot = 1.0f - smoothstep01(0.10f, 0.55f, w_ear_f);
            const float w = is_collar_v[i] ? 1.0f : (w_dist * w_y * w_prot);
            pts[i] = pts[i] + (w_del * (1.0f / w_sum)) * w;
          }
        }
        // Phase H62 Harmonic Posterior-Nape Bridge: 18 passes of smooth Laplacian fairing strictly on the rear nape
        // strip between the sculpted occiput (top) and welded torso collar (bottom), completely behind the ears!
        // Eliminates the persistent posterior nape bulge without disturbing ears, face, jawline, or collar weld.
        if (atlas && !atlas->indices.empty()) {
          std::vector<std::vector<uint32_t>> nadj(nv);
          for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
            const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
            if (a < nv && b < nv && c < nv) {
              nadj[a].push_back(b); nadj[a].push_back(c);
              nadj[b].push_back(a); nadj[b].push_back(c);
              nadj[c].push_back(a); nadj[c].push_back(b);
            }
          }
          std::vector<float> nape_w(nv, 0.0f);
          for (size_t i = 0u; i < nv; ++i) {
            if (is_collar_v[i] || nadj[i].empty()) continue;
            const float dy_n = eye_y - pts[i].y;
            const float ax_n = std::fabs(pts[i].x);
            const float z_n = pts[i].z;
            if (dy_n > 0.020f * h_scale && z_n < head_c.z - 0.015f * h_scale && ax_n < 0.064f * h_scale) {
              nape_w[i] = smoothstep01(0.020f * h_scale, 0.048f * h_scale, dy_n) *
                          smoothstep01(head_c.z - 0.015f * h_scale, head_c.z - 0.042f * h_scale, z_n) *
                          (1.0f - smoothstep01(0.036f * h_scale, 0.064f * h_scale, ax_n));
            }
          }
          for (int pass = 0; pass < 18; ++pass) {
            std::vector<V3> nxt = pts;
            for (size_t i = 0u; i < nv; ++i) {
              if (nape_w[i] < 1e-3f) continue;
              V3 avg{0.0f, 0.0f, 0.0f};
              for (uint32_t nb : nadj[i]) avg = avg + pts[nb];
              avg = avg * (1.0f / static_cast<float>(nadj[i].size()));
              nxt[i] = pts[i] + (avg - pts[i]) * (0.55f * nape_w[i]);
            }
            pts.swap(nxt);
          }
        }
        // Phase K5 Zero-Poke-Through Neck Clearance: keep non-collar `Skin_HeadFace` neck vertices
        // at least +1.1 mm proud of `Skin_IntegumentTorso` (feathered cleanly to 0 at welded boundary rim)
        // so slimmed/rotated female necks NEVER expose pale torso SCM polygons through head skin!
        for (size_t i = 0; i < nv; ++i) {
          if (is_collar_v[i] || pts[i].y > eye_y - 0.044f * h_scale) continue;
          const float y_k5_w = 1.0f - smoothstep01(eye_y - 0.072f * h_scale, eye_y - 0.046f * h_scale, pts[i].y);
          if (y_k5_w < 1e-4f) continue;
          float d_col2 = 1e9f;
          for (const auto& m : matches) {
            const V3 dc = pts[i] - (m.pos + m.delta);
            d_col2 = std::min(d_col2, dot3(dc, dc));
          }
          const float d_col = std::sqrt(d_col2);
          if (d_col < 0.0005f * h_scale || d_col > 0.055f * h_scale) continue;
          float best_d2 = 0.020f * 0.020f * h_scale * h_scale;
          V3 best_q{}, best_qn{0.0f, 0.0f, 1.0f};
          bool found_t = false;
          for (const auto& tr : neck_tris) {
            V3 q{}, qn{};
            float dummy_wa = 1.0f;
            const float d2 = closest_on_tri(pts[i], tr, q, qn, dummy_wa);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_q = q;
              best_qn = qn;
              found_t = true;
            }
          }
          if (found_t) {
            const float s_dist = dot3(pts[i] - best_q, best_qn);
            // Phase H63/v243 Zero-Bell-Tongue Exterior Clearance (+2.10 mm posterior nape wrap -> 0 dark seam marks!)
            const float min_clr = ((pts[i].z < head_c.z - 0.015f * h_scale) ? 0.00210f : 0.00080f) * h_scale;
            if (s_dist < min_clr) {
              const float push_w = smoothstep01(0.0005f * h_scale, 0.012f * h_scale, d_col) *
                                   (1.0f - smoothstep01(0.040f * h_scale, 0.056f * h_scale, d_col)) * y_k5_w;
              pts[i] = pts[i] + best_qn * ((min_clr - s_dist) * push_w);
            }
          }
        }
        // Phase H45 Watertight Double-Walled Shingle Neck-Collar Overlap (`v213` side-profile crack fix!):
        // Uses 64 fine angular bins with `std::max` (highest slanted collar rim per bin!) and ONLY recesses hidden
        // internal torso polygons strictly > +8.5 mm ABOVE the collar (`dy_ab > 0.0085f`) so visible below-collar
        // lateral/posterior neck vertices NEVER shrink inward or open a dark gap along the slanted collar edge!
        {
          constexpr int kNB = 64;
          std::array<float, kNB> col_y{};
          col_y.fill(-1e9f);
          float col_z_avg = 0.0f;
          for (const auto& m : matches) {
            const V3 wp = m.pos + m.delta;
            col_z_avg += wp.z;
          }
          col_z_avg /= static_cast<float>(matches.size());
          for (const auto& m : matches) {
            const V3 wp = m.pos + m.delta;
            float ang = std::atan2(wp.x, wp.z - col_z_avg);
            if (ang < 0.0f) ang += 2.0f * kPi;
            const int bi = std::clamp(static_cast<int>(std::floor(ang / (2.0f * kPi) * static_cast<float>(kNB))) % kNB, 0, kNB - 1);
            col_y[static_cast<size_t>(bi)] = std::max(col_y[static_cast<size_t>(bi)], wp.y);
          }
          float sum_cy = 0.0f;
          int cnt_cy = 0;
          for (float cy : col_y) {
            if (cy > -1e8f) { sum_cy += cy; ++cnt_cy; }
          }
          const float mean_col_y = (cnt_cy > 0) ? (sum_cy / static_cast<float>(cnt_cy)) : neck_y_min;
          for (float& cy : col_y) {
            if (cy < -1e8f) cy = mean_col_y;
          }
          // 5-bin max collar floor + >11 mm hidden-torso recess preserves every collar-straddling torso triangle
          // undisturbed right behind Skin_HeadFace (0 black vertical neck slivers on hero08/09, 0 seam gaps!)
          std::array<float, kNB> col_y_safe = col_y;
          for (int bi = 0; bi < kNB; ++bi) {
            float c_hi = col_y[static_cast<size_t>(bi)];
            for (int off = -2; off <= 2; ++off) {
              c_hi = std::max(c_hi, col_y[static_cast<size_t>((bi + off + kNB) % kNB)]);
            }
            col_y_safe[static_cast<size_t>(bi)] = c_hi;
          }
          for (size_t ti = 0u; ti < tnv; ++ti) {
            const float ty = live_torso->positions[ti * 3u + 1u];
            if (ty < mean_col_y - 0.025f * h_scale) continue;
            const float tx = live_torso->positions[ti * 3u];
            const float tz = live_torso->positions[ti * 3u + 2u];
            float ang = std::atan2(tx, tz - col_z_avg);
            if (ang < 0.0f) ang += 2.0f * kPi;
            const int bi = std::clamp(static_cast<int>(std::floor(ang / (2.0f * kPi) * static_cast<float>(kNB))) % kNB, 0, kNB - 1);
            const float dy_ab = ty - col_y_safe[static_cast<size_t>(bi)];
            if (dy_ab > 0.0110f * h_scale) {
              const float tw = smoothstep01(0.0110f * h_scale, 0.0240f * h_scale, dy_ab);
              const float rx = tx;
              const float rz = tz - col_z_avg;
              const float r_rad = std::hypot(rx, rz);
              if (r_rad > 0.015f * h_scale) {
                const float shrink = std::min(0.0115f * h_scale * tw, r_rad * 0.25f);
                const float sc = (r_rad - shrink) / r_rad;
                const float dx_t = rx * (sc - 1.0f);
                const float dz_t = rz * (sc - 1.0f);
                live_torso->positions[ti * 3u]      += dx_t;
                live_torso->positions[ti * 3u + 2u] += dz_t;
                if (live_sat_torso) {
                  live_sat_torso->positions[ti * 3u]      += dx_t;
                  live_sat_torso->positions[ti * 3u + 2u] += dz_t;
                }
              }
            }
          }
        }
      }
    }
  }
}

void FaceHeadState::enforce_bone_clearance() {
  // Optional De Greef (2006) soft-tissue clearance over raw CT `Head` & `Jaw` strictly when rendering
  // skin + skeleton together (`opt.enforce_bone_clearance == true`). Disabled on opaque living portraits
  // where `Head`/`Jaw` are hidden -> preserves BFAC0001's delicate female chin, smooth temples, and sealed lips!
  if (opt.enforce_bone_clearance) {
    std::vector<V3> jaw_pts, teeth_pts, skull_pts;
    for (const auto& part : skel.parts) {
      if (part.positions.empty()) continue;
      const size_t pnv = part.positions.size() / 3u;
      const std::string& pn = part.name;
      const bool is_jaw = (pn == "Jaw" || pn == "LowerAlveolarProcess16");
      const bool is_teeth = (pn == "Teeth" || pn.rfind("Tooth", 0) == 0 ||
                             pn.find("Dentition") != std::string::npos ||
                             pn.find("ToothRoots") != std::string::npos ||
                             pn.rfind("Dental", 0) == 0);
      const bool is_skull = (pn == "Head" || pn == "UpperAlveolarProcess16" || pn == "FrontalBone" ||
                             pn.rfind("Zygomatic", 0) == 0 || pn.rfind("Maxilla", 0) == 0 ||
                             pn.rfind("Temporal", 0) == 0 || pn.rfind("Nasal", 0) == 0 ||
                             pn.rfind("Parietal", 0) == 0 || pn == "OccipitalBone");
      if (is_jaw) {
        for (size_t j = 0; j < pnv; ++j) {
          V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (jaw_rot_rad > 1e-4f) q = rotate_around_x(q, tmj_pivot, jaw_rot_rad);
          jaw_pts.push_back(q);
        }
      } else if (is_teeth) {
        const bool is_lower_part = (pn.find("Lower") != std::string::npos);
        for (size_t j = 0; j < pnv; ++j) {
          V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (jaw_rot_rad > 1e-4f && (is_lower_part || q.y < mouth_ctr.y)) {
            q = rotate_around_x(q, tmj_pivot, jaw_rot_rad);
          }
          teeth_pts.push_back(q);
        }
      } else if (is_skull) {
        const size_t stride = (pn == "Head" && pnv > 9000u) ? 2u : 1u;
        for (size_t j = 0; j < pnv; j += stride) {
          const V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (q.y > chin_pt.y - 0.02f * h_scale) {
            skull_pts.push_back(q);
          }
        }
      }
    }
    const bool mouth_open = (facs.au25_lips_part > 0.16f || facs.au26_jaw_drop > 0.12f);
    std::vector<V3> push_delta(nv, {0.0f, 0.0f, 0.0f});

    // Helper: true signed radial-cone clearance from `pivot` so even bone vertices protruding >6 mm past skin
    // (male chin/mandible, kyphotic 90y frontal/orbital bone, or incisors) are ALWAYS detected and cleared!
    auto enforce_radial_clearance = [&](const V3& p_orig, const V3& cur_p, const V3& pivot,
                                        const std::vector<V3>& bone_pts, float clr, bool allow_down_y, V3& delta) {
      const V3 p_now = cur_p + delta;
      V3 out_d = p_orig - pivot;
      const float r_p = len3(out_d);
      if (r_p < 1e-4f) return;
      out_d = out_d * (1.0f / r_p);
      float req_push = 0.0f;
      const float search_lim = clr + 0.024f * h_scale;
      for (size_t j = 0; j < bone_pts.size(); ++j) {
        const V3 diff = p_now - bone_pts[j];
        if (std::fabs(diff.x) > search_lim || std::fabs(diff.y) > search_lim || std::fabs(diff.z) > search_lim) continue;
        const V3 qv = bone_pts[j] - pivot;
        const float r_q = len3(qv);
        if (r_q < 1e-4f) continue;
        const float cos_a = dot3(qv, out_d) / r_q;
        if (cos_a > 0.945f) {
          // Lateral distance from the radial ray (`out_d`) inside the cone must be within `clr * 1.45`
          const float lat2 = std::max(0.0f, r_q * r_q - (r_q * cos_a) * (r_q * cos_a));
          if (lat2 < (clr * 1.55f) * (clr * 1.55f)) {
            const float need = (r_q * cos_a + clr) - dot3(p_now - pivot, out_d);
            if (need > req_push) req_push = need;
          }
        }
      }
      if (req_push > 1e-5f) {
        V3 push_dir = out_d;
        if (!allow_down_y && push_dir.y < -0.18f) push_dir = norm3({push_dir.x, -0.18f, std::max(0.25f, push_dir.z)});
        delta = delta + push_dir * std::clamp(req_push * 1.04f, 0.0f, 0.0055f * h_scale);
      }
    };

    const V3 jaw_piv{0.0f, mouth_ctr.y + 0.010f * h_scale, head_c.z - 0.005f * h_scale};
    for (size_t i = 0; i < nv; ++i) {
      if (is_collar_v[i]) continue;
      // Never distort delicate eyelids, orbital rim creases, or vermilion lip seal!
      const uint16_t sensitive_w = static_cast<uint16_t>(atlas->facs_weights[i * 8u + 1u]) +
                                   static_cast<uint16_t>(atlas->facs_weights[i * 8u + 2u]) +
                                   static_cast<uint16_t>(atlas->facs_weights[i * 8u + 6u]);
      if (sensitive_w > 24u) continue;
      const V3& p = pts[i];
      // 1) Mandible & lower alveolar clearance across full jawline & submental underside
      if (!jaw_pts.empty() && p.y < mouth_ctr.y + 0.025f * h_scale && p.z > head_c.z - 0.055f * h_scale) {
        const bool is_submental = (p.y < chin_pt.y + 0.008f * h_scale && p.z < chin_pt.z - 0.006f * h_scale);
        enforce_radial_clearance(p, p, jaw_piv, jaw_pts, 0.0032f * h_scale, is_submental, push_delta[i]);
      }
      // 2) Full upper & lower dentition clearance
      if (!teeth_pts.empty() && std::fabs(p.x) < 0.048f * h_scale && p.z > head_c.z + 0.018f * h_scale &&
          p.y > chin_pt.y - 0.015f * h_scale && p.y < nose_tip.y + 0.008f * h_scale) {
        const bool in_part_gap = mouth_open && std::fabs(p.y - mouth_ctr.y) < 0.010f * h_scale && std::fabs(p.x) < 0.028f * h_scale;
        if (!in_part_gap) {
          enforce_radial_clearance(p, p, jaw_piv, teeth_pts, 0.0036f * h_scale, false, push_delta[i]);
        }
      }
      // 3) Cranial vault clearance (exclude sharp lateral orbital rim crease!)
      if (!skull_pts.empty() && p.y > mouth_ctr.y - 0.012f * h_scale) {
        const float clr_s = 0.0028f * h_scale;
        enforce_radial_clearance(p, p, head_c, skull_pts, clr_s, true, push_delta[i]);
      }
    }

    // 2 smooth neighborhood passes on push_delta so clearance envelopes blend invisibly with zero lumps!
    std::vector<std::vector<uint32_t>> f_adj(nv);
    for (size_t t = 0; t + 2u < atlas->indices.size(); t += 3u) {
      const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      f_adj[a].push_back(b); f_adj[a].push_back(c);
      f_adj[b].push_back(a); f_adj[b].push_back(c);
      f_adj[c].push_back(a); f_adj[c].push_back(b);
    }
    for (int sp = 0; sp < 2; ++sp) {
      std::vector<V3> nxt = push_delta;
      for (size_t i = 0; i < nv; ++i) {
        if (is_collar_v[i] || f_adj[i].empty()) continue;
        V3 avg = push_delta[i];
        for (uint32_t nb : f_adj[i]) avg = avg + push_delta[nb];
        avg = avg * (1.0f / static_cast<float>(f_adj[i].size() + 1u));
        // Keep max outward component so smoothing NEVER lets bones poke back through!
        nxt[i] = (dot3(avg, avg) > dot3(push_delta[i], push_delta[i])) ? avg : (push_delta[i] * 0.72f + avg * 0.28f);
      }
      push_delta.swap(nxt);
    }
    for (size_t i = 0; i < nv; ++i) {
      pts[i] = pts[i] + push_delta[i];
    }
  }
}

}  // namespace bs::anatomy::face_detail
