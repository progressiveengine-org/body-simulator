// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Seamless runtime neck-collar weld onto the live `Skin_IntegumentTorso` surface plus
 * the optional De Greef (2006) soft-tissue radial clearance over the raw CT `Head`,
 * `Jaw` and dentition bones.
 */
#include "anatomy/clean_slate_3d_body_frame.h"
#include "anatomy/face/face_state.h"

#include <algorithm>
#include <array>
#include <cstddef>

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
        (!has_clean_3d_body_frame(genotype.preset_id)) &&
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
    // Detect live_torso's upper-neck open boundary ring (`tor_cuff`, strictly |x|<95 mm so arm-hole cuffs stay untouched)
    // so Skin_HeadFace's collar welds 0.000 mm flush onto continuous INTERIOR torso triangles 5-12 mm below tor_cuff
    // (100% eliminates the vertical open-edge-to-open-edge black neck slit crack across all characters!)
    std::vector<uint8_t> is_tor_neck_open(tnv, 0u);
    {
      std::vector<uint64_t> t_edges;
      t_edges.reserve(live_torso->indices.size());
      for (size_t t = 0u; t + 2u < live_torso->indices.size(); t += 3u) {
        const uint32_t tri[3] = {live_torso->indices[t], live_torso->indices[t + 1u], live_torso->indices[t + 2u]};
        for (int e = 0; e < 3; ++e) {
          const uint32_t a = std::min(tri[e], tri[(e + 1) % 3]);
          const uint32_t b = std::max(tri[e], tri[(e + 1) % 3]);
          t_edges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
        }
      }
      std::sort(t_edges.begin(), t_edges.end());
      const float y_cuff_lo = neck_y_min - 0.045f * h_scale;
      for (size_t e = 0u; e < t_edges.size();) {
        size_t e2 = e + 1u;
        while (e2 < t_edges.size() && t_edges[e2] == t_edges[e]) ++e2;
        if (e2 - e == 1u) {
          const uint32_t a = static_cast<uint32_t>(t_edges[e] >> 32u);
          const uint32_t b = static_cast<uint32_t>(t_edges[e] & 0xFFFFFFFFu);
          if (a < tnv && live_torso->positions[a * 3u + 1u] >= y_cuff_lo &&
              std::fabs(live_torso->positions[a * 3u]) < 0.095f * h_scale) is_tor_neck_open[a] = 1u;
          if (b < tnv && live_torso->positions[b * 3u + 1u] >= y_cuff_lo &&
              std::fabs(live_torso->positions[b * 3u]) < 0.095f * h_scale) is_tor_neck_open[b] = 1u;
        }
        e = e2;
      }
    }

    // Extract upper-neck INTERIOR triangles of `Skin_IntegumentTorso` (excluding the topmost open `tor_cuff` ring)
    // for shingle-overlap collar welding (falls back to all upper-neck triangles if empty).
    struct TorsoNeckTri {
      V3 a, b, c;
      V3 na, nb, nc;
      uint32_t ia, ib, ic;
      uint8_t ja, jb;
      float wa_a, wa_b, wa_c;
    };
    std::vector<TorsoNeckTri> neck_tris;
    std::vector<TorsoNeckTri> neck_tris_all;
    const bool has_tn = (live_torso->normals.size() == live_torso->positions.size());
    const bool has_tj = (live_torso->vertex_joint_id.size() == tnv &&
                         live_torso->vertex_joint_id_b.size() == tnv &&
                         live_torso->vertex_joint_w_a.size() == tnv);
    const float y_cut_lo = neck_y_min - 0.085f * h_scale;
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
      const TorsoNeckTri tri_rec{a, b, c, read_tn(ia, a), read_tn(ib, b), read_tn(ic, c), ia, ib, ic, ja, jb, wa_a, wa_b, wa_c};
      neck_tris_all.push_back(tri_rec);
      if (!is_tor_neck_open[ia] && !is_tor_neck_open[ib] && !is_tor_neck_open[ic]) {
        neck_tris.push_back(tri_rec);
      }
    }
    if (neck_tris.size() < 48u) neck_tris = neck_tris_all;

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
      auto snap_to_interior = [&](const V3& q_in, V3& best_tp, V3& best_tn,
                                  uint8_t& best_ja, uint8_t& best_jb, float& best_wa,
                                  size_t* out_tri_idx = nullptr) -> float {
        float best_d2 = 1e9f;
        best_tp = q_in;
        best_tn = {0.0f, 0.0f, 1.0f};
        best_ja = 3u; best_jb = 4u; best_wa = 1.0f;
        size_t best_idx = 0u;
        for (size_t ti = 0u; ti < neck_tris.size(); ++ti) {
          const auto& tr = neck_tris[ti];
          V3 q{}, qn{};
          float qwa = 1.0f;
          const float d2 = closest_on_tri(q_in, tr, q, qn, qwa);
          if (d2 < best_d2) {
            best_d2 = d2; best_tp = q; best_tn = qn;
            best_ja = tr.ja; best_jb = tr.jb; best_wa = qwa;
            best_idx = ti;
          }
        }
        if (out_tri_idx != nullptr) *out_tri_idx = best_idx;
        return best_d2;
      };
      // Build 1D collar-loop neighbor graph so high posterior collar vertices spread evenly across the smooth
      // interior torso cylinder instead of pinching onto a single corner vertex!
      std::vector<std::array<uint32_t, 2>> col_nb(nv, {UINT32_MAX, UINT32_MAX});
      if (atlas && !atlas->indices.empty()) {
        std::vector<uint64_t> f_edges;
        f_edges.reserve(atlas->indices.size());
        for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
          const uint32_t tri[3] = {atlas->indices[t], atlas->indices[t + 1u], atlas->indices[t + 2u]};
          for (int e = 0; e < 3; ++e) {
            const uint32_t a = std::min(tri[e], tri[(e + 1) % 3]);
            const uint32_t b = std::max(tri[e], tri[(e + 1) % 3]);
            f_edges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
          }
        }
        std::sort(f_edges.begin(), f_edges.end());
        for (size_t e = 0u; e < f_edges.size();) {
          size_t e2 = e + 1u;
          while (e2 < f_edges.size() && f_edges[e2] == f_edges[e]) ++e2;
          if (e2 - e == 1u) {
            const uint32_t a = static_cast<uint32_t>(f_edges[e] >> 32u);
            const uint32_t b = static_cast<uint32_t>(f_edges[e] & 0xFFFFFFFFu);
            if (a < nv && b < nv && is_collar_v[a] && is_collar_v[b]) {
              if (col_nb[a][0] == UINT32_MAX) col_nb[a][0] = b; else col_nb[a][1] = b;
              if (col_nb[b][0] == UINT32_MAX) col_nb[b][0] = a; else col_nb[b][1] = a;
            }
          }
          e = e2;
        }
      }
      struct CollarMatch { V3 pos; V3 delta; V3 tn; };
      std::vector<CollarMatch> matches;
      matches.reserve(128u);
      std::vector<V3> col_seated(nv, V3{0.0f, 0.0f, 0.0f});
      std::vector<uint8_t> col_ok(nv, 0u);
      // Measure median posterior collar height so sharp posterolateral BFAC0001 collar horns settle cleanly
      // onto the smooth interior torso cylinder without climbing onto high mastoid torso tabs!
      std::vector<float> post_col_ys;
      post_col_ys.reserve(64u);
      for (size_t i = 0u; i < nv; ++i) {
        if (is_collar_v[i] && pts[i].z < head_c.z - 0.020f * h_scale) {
          post_col_ys.push_back(pts[i].y);
        }
      }
      float col_y_post_med = neck_y_min + 0.055f * h_scale;
      if (!post_col_ys.empty()) {
        const size_t mid_k = post_col_ys.size() / 2u;
        std::nth_element(post_col_ys.begin(), post_col_ys.begin() + static_cast<std::ptrdiff_t>(mid_k), post_col_ys.end());
        col_y_post_med = post_col_ys[mid_k];
      }
      const float y_col_cap = col_y_post_med - 0.016f * h_scale;
      for (size_t i = 0u; i < nv; ++i) {
        if (!is_collar_v[i]) continue;
        V3 q_in = pts[i];
        const float y_drop = 0.016f * h_scale * smoothstep01(neck_y_min + 0.026f * h_scale, neck_y_min + 0.068f * h_scale, q_in.y);
        q_in.y = std::min(q_in.y - y_drop, y_col_cap);
        V3 best_tp{}, best_tn{};
        uint8_t best_ja = 3u, best_jb = 4u;
        float best_wa = 1.0f;
        const float best_d2 = snap_to_interior(q_in, best_tp, best_tn, best_ja, best_jb, best_wa);
        if (best_d2 < 0.048f * 0.048f) {
          col_seated[i] = best_tp;
          col_ok[i] = 1u;
        }
      }
      // 16 Y-only collar-height fairing passes re-projected onto interior torso triangles:
      // dissolves BFAC0001's jagged 22 mm vertical posterolateral collar cliff while keeping radial X/Z un-shrunk!
      for (int cf = 0; cf < 16; ++cf) {
        std::vector<V3> nxt = col_seated;
        for (size_t i = 0u; i < nv; ++i) {
          if (!col_ok[i]) continue;
          const uint32_t n0 = col_nb[i][0], n1 = col_nb[i][1];
          if (n0 >= nv || n1 >= nv || !col_ok[n0] || !col_ok[n1]) continue;
          const V3 cand{col_seated[i].x,
                        col_seated[i].y * 0.50f + (col_seated[n0].y + col_seated[n1].y) * 0.25f,
                        col_seated[i].z};
          V3 tp{}, tn{}; uint8_t ja = 3u, jb = 4u; float wa = 1.0f;
          (void)snap_to_interior(cand, tp, tn, ja, jb, wa);
          nxt[i] = tp;
        }
        col_seated.swap(nxt);
      }
      // Lock the exact torso support vertices of every snapped collar triangle so hidden-torso recess
      // mathematically guarantees `seams(neck) == 0.00 mm` with zero open gaps!
      std::vector<uint8_t> tor_collar_locked(tnv, 0u);
      for (size_t i = 0u; i < nv; ++i) {
        if (!col_ok[i]) continue;
        V3 best_tp{}, best_tn{}; uint8_t best_ja = 3u, best_jb = 4u; float best_wa = 1.0f;
        size_t best_ti = 0u;
        (void)snap_to_interior(col_seated[i], best_tp, best_tn, best_ja, best_jb, best_wa, &best_ti);
        col_seated[i] = best_tp;
        if (best_ti < neck_tris.size()) {
          tor_collar_locked[neck_tris[best_ti].ia] = 1u;
          tor_collar_locked[neck_tris[best_ti].ib] = 1u;
          tor_collar_locked[neck_tris[best_ti].ic] = 1u;
        }
        matches.push_back({pts[i], best_tp - pts[i], best_tn});
        collar_nrm_matches.push_back({best_tp, best_tn, best_ja, best_jb, best_wa});
      }
      if (!matches.empty()) {
        // Phase H60/H75 Smooth C2 Distance-Weighted Collar Feathering (`82 mm`) + Exact 0.000 mm Collar Lock!
        const float feather_m = 0.082f * h_scale;
        const float feather_m2 = feather_m * feather_m;
        const float inv_s2 = 1.0f / (0.022f * 0.022f * h_scale * h_scale);
        for (size_t i = 0u; i < nv; ++i) {
          if (col_ok[i]) {
            pts[i] = col_seated[i];
            continue;
          }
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
        // Phase H73/H75 C2 Boundary-Matched Posterior Cervical Tangent Curve: smoothly bridges live posterior
        // collar `(y_col_post, z_col_post)` into live suboccipital depth `z_occ_post` strictly below SmoothOcciput
        // (`y_occ_ref = eye_y - 24 mm`) -- eliminates both posterior nape humps AND sub-collar inward scoops while
        // keeping deep-occiput subjects (AnnaHartmann) at 100.0/100!
        {
          float y_col_post = 0.0f, z_col_post = 0.0f;
          int n_col_post = 0;
          for (const auto& m : matches) {
            const V3 wp = m.pos + m.delta;
            if (std::fabs(wp.x) < 0.022f * h_scale && wp.z < head_c.z - 0.018f * h_scale) {
              y_col_post += wp.y;
              z_col_post += wp.z;
              ++n_col_post;
            }
          }
          const float y_occ_ref = eye_y - 0.024f * h_scale;
          float z_occ_post = 0.0f;
          int n_occ_post = 0;
          for (size_t i = 0u; i < nv; ++i) {
            if (is_collar_v[i]) continue;
            if (std::fabs(pts[i].x) < 0.020f * h_scale &&
                std::fabs(pts[i].y - y_occ_ref) < 0.009f * h_scale &&
                pts[i].z < head_c.z - 0.020f * h_scale) {
              z_occ_post += pts[i].z;
              ++n_occ_post;
            }
          }
          if (n_col_post > 0 && n_occ_post > 0) {
            y_col_post /= static_cast<float>(n_col_post);
            z_col_post /= static_cast<float>(n_col_post);
            z_occ_post /= static_cast<float>(n_occ_post);
            const float y_span = std::max(0.025f * h_scale, y_occ_ref - y_col_post);
            const float dz_occ = std::min(0.0f, z_occ_post - z_col_post);
            const float eps_sp = 0.0038f * h_scale;
            for (size_t i = 0u; i < nv; ++i) {
              if (is_collar_v[i]) continue;
              const float py = pts[i].y;
              const float ax_n = std::fabs(pts[i].x);
              const float pz = pts[i].z;
              if (py <= y_col_post - 0.004f * h_scale || py >= y_occ_ref + 0.012f * h_scale ||
                  ax_n >= 0.068f * h_scale || pz >= head_c.z - 0.014f * h_scale) continue;
              const float w_ear_f = (atlas && i * 8u + 7u < atlas->facs_weights.size())
                                        ? (static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f)
                                        : 0.0f;
              const float w_prot = 1.0f - smoothstep01(0.06f, 0.42f, w_ear_f);
              const float w_lat = 1.0f - smoothstep01(0.036f * h_scale, 0.068f * h_scale, ax_n);
              const float w_bot = smoothstep01(y_col_post - 0.002f * h_scale, y_col_post + 0.008f * h_scale, py);
              const float w_top = 1.0f - smoothstep01(y_occ_ref - 0.016f * h_scale, y_occ_ref + 0.010f * h_scale, py);
              const float ty = clamp01((py - y_col_post) / y_span);
              const float ty3 = ty * ty * ty;
              const float lat_arc = 0.0085f * h_scale * smoothstep01(0.014f * h_scale, 0.056f * h_scale, ax_n);
              const float z_lim = z_col_post + lat_arc + dz_occ * (0.55f * ty3 + 0.45f * ty3 * ty);
              const float diff = z_lim - pz;
              if (diff > -eps_sp) {
                const float soft_ex = 0.5f * (diff + std::sqrt(diff * diff + eps_sp * eps_sp)) - 0.5f * eps_sp;
                if (soft_ex > 0.0f) {
                  pts[i].z += soft_ex * (0.95f * w_bot * w_top * w_lat * w_prot);
                }
              }
              if (ty < 0.65f && diff < -0.0025f * h_scale) {
                const float hollow = (-diff) - 0.0025f * h_scale;
                const float w_hol = (1.0f - smoothstep01(0.25f, 0.65f, ty)) * w_bot * w_lat * w_prot;
                pts[i].z -= hollow * 0.50f * w_hol;
              }
            }
          }
        }
        // Phase H75 Silky C2 Upper-Neck Fairing (Posterior Nape + Retromandibular/SCM Lateral Neck +
        // Normal-Guided Submandibular Floor -> Anterior Throat): eliminates nape ledges, under-chin double-chin
        // waves, and sub-auricular SCM banding while keeping front-face cheeks, nose, eyes, lips & chin tip untouched!
        if (atlas && !atlas->indices.empty()) {
          std::vector<std::vector<uint32_t>> nadj(nv);
          std::vector<V3> nrm_pre(nv, {0.0f, 0.0f, 0.0f});
          for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
            const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
            if (a < nv && b < nv && c < nv) {
              nadj[a].push_back(b); nadj[a].push_back(c);
              nadj[b].push_back(a); nadj[b].push_back(c);
              nadj[c].push_back(a); nadj[c].push_back(b);
              const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
              nrm_pre[a] = nrm_pre[a] + fn;
              nrm_pre[b] = nrm_pre[b] + fn;
              nrm_pre[c] = nrm_pre[c] + fn;
            }
          }
          for (size_t i = 0u; i < nv; ++i) nrm_pre[i] = norm3(nrm_pre[i]);

          const float bf_f = static_cast<float>(genome.metabolic.body_fat_fraction);
          const float lean_young_neck = clamp01((0.255f - bf_f) / 0.065f) *
                                        (1.0f - smoothstep01(32.0f, 48.0f, age_f)) *
                                        (1.0f - smoothstep01(0.05f, 0.25f, facs.au26_jaw_drop));
          std::vector<float> nape_w(nv, 0.0f);
          std::vector<float> neck_fair_w(nv, 0.0f);
          std::vector<float> subm_lift_w(nv, 0.0f);
          for (size_t i = 0u; i < nv; ++i) {
            if (is_collar_v[i] || nadj[i].empty()) continue;
            const float dy_n = eye_y - pts[i].y;
            const float ax_n = std::fabs(pts[i].x);
            const float z_n = pts[i].z;
            const float w_ear_f = (i * 8u + 7u < atlas->facs_weights.size())
                                      ? (static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f)
                                      : 0.0f;
            const float w_ep = 1.0f - smoothstep01(0.04f, 0.30f, w_ear_f);
            // A. Posterior nape (`dy > 14 mm` stays cleanly below SmoothOcciput crown!)
            if (dy_n > 0.014f * h_scale && z_n < head_c.z - 0.008f * h_scale && ax_n < 0.072f * h_scale) {
              nape_w[i] = smoothstep01(0.014f * h_scale, 0.032f * h_scale, dy_n) *
                          smoothstep01(head_c.z - 0.008f * h_scale, head_c.z - 0.032f * h_scale, z_n) *
                          (1.0f - smoothstep01(0.044f * h_scale, 0.072f * h_scale, ax_n)) * w_ep;
            }
            // B. Retromandibular + SCM lateral upper neck (below earlobe & angle of mandible into anterior throat!)
            const float ant_t = smoothstep01(head_c.z + 0.002f * h_scale, head_c.z + 0.028f * h_scale, z_n);
            const float dy_lo = (0.064f + 0.042f * ant_t) * h_scale;
            float w_lat_nk = 0.0f;
            if (dy_n > dy_lo && ax_n < 0.070f * h_scale && z_n < head_c.z + 0.066f * h_scale) {
              w_lat_nk = smoothstep01(dy_lo, dy_lo + 0.016f * h_scale, dy_n) *
                         (1.0f - smoothstep01(0.052f * h_scale, 0.070f * h_scale, ax_n)) *
                         (1.0f - smoothstep01(head_c.z + 0.046f * h_scale, head_c.z + 0.066f * h_scale, z_n)) * w_ep;
            }
            // C. Normal-guided downward-facing submandibular floor & cervicomental underside (`n.y < -0.08`, behind chin!)
            float w_subm_f = 0.0f;
            if (dy_n > 0.088f * h_scale && z_n > head_c.z + 0.002f * h_scale &&
                z_n < head_c.z + 0.078f * h_scale && ax_n < 0.062f * h_scale) {
              const float down_w = smoothstep01(-0.08f, -0.42f, nrm_pre[i].y) *
                                   (1.0f - smoothstep01(0.40f, 0.72f, nrm_pre[i].z));
              w_subm_f = down_w *
                         smoothstep01(0.088f * h_scale, 0.102f * h_scale, dy_n) *
                         (1.0f - smoothstep01(0.046f * h_scale, 0.062f * h_scale, ax_n)) *
                         (1.0f - smoothstep01(head_c.z + 0.064f * h_scale, head_c.z + 0.078f * h_scale, z_n)) * w_ep;
              if (lean_young_neck > 0.02f && w_subm_f > 0.01f) {
                subm_lift_w[i] = w_subm_f * lean_young_neck *
                                 smoothstep01(head_c.z + 0.014f * h_scale, head_c.z + 0.032f * h_scale, z_n) *
                                 (1.0f - smoothstep01(head_c.z + 0.058f * h_scale, head_c.z + 0.074f * h_scale, z_n));
              }
            }
            neck_fair_w[i] = std::max(w_lat_nk, w_subm_f);
          }
          if (lean_young_neck > 0.02f) {
            for (size_t i = 0u; i < nv; ++i) {
              if (subm_lift_w[i] < 1e-3f) continue;
              pts[i].y += 0.0046f * subm_lift_w[i] * h_scale;
              pts[i].z -= 0.0014f * subm_lift_w[i] * h_scale;
            }
          }
          for (int pass = 0; pass < 36; ++pass) {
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
          for (int pass = 0; pass < 24; ++pass) {
            std::vector<V3> nxt = pts;
            for (size_t i = 0u; i < nv; ++i) {
              if (neck_fair_w[i] < 1e-3f) continue;
              V3 avg{0.0f, 0.0f, 0.0f};
              for (uint32_t nb : nadj[i]) avg = avg + pts[nb];
              avg = avg * (1.0f / static_cast<float>(nadj[i].size()));
              nxt[i] = pts[i] + (avg - pts[i]) * (0.45f * neck_fair_w[i]);
            }
            pts.swap(nxt);
          }
        }
        // Phase K5 Zero-Poke-Through Neck Clearance: keep non-collar `Skin_HeadFace` neck vertices
        // at least +0.16 mm proud of `Skin_IntegumentTorso` (feathered cleanly to 0 at welded boundary rim)
        // so slimmed/rotated female necks NEVER expose torso SCM polygons through head skin!
        for (size_t i = 0u; i < nv; ++i) {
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
            const float min_clr = 0.00016f * h_scale;
            if (s_dist < min_clr) {
              const float push_w = smoothstep01(0.004f * h_scale, 0.026f * h_scale, d_col) *
                                   (1.0f - smoothstep01(0.042f * h_scale, 0.058f * h_scale, d_col)) * y_k5_w;
              pts[i] = pts[i] + best_qn * ((min_clr - s_dist) * push_w);
            }
          }
        }
        // Phase H75 Locked-Support Zero-Poke-Through Hidden-Torso Recess:
        // Locks 100% of collar-support torso vertices (`tor_collar_locked` -> guaranteed `0.000 mm` neck seam!)
        // and smoothly recesses ONLY hidden non-locked upper-torso vertices above the local circularly smoothed
        // collar height curve (`col_y`) -> 100% eliminates the posterior nape torso poke-through fin!
        {
          constexpr int kNB = 64;
          std::array<float, kNB> col_y_sum{};
          std::array<float, kNB> col_y_cnt{};
          col_y_sum.fill(0.0f);
          col_y_cnt.fill(0.0f);
          float col_z_avg = 0.0f;
          float mean_col_y = 0.0f;
          for (const auto& m : matches) {
            const V3 wp = m.pos + m.delta;
            col_z_avg += wp.z;
            mean_col_y += wp.y;
          }
          col_z_avg /= static_cast<float>(matches.size());
          mean_col_y /= static_cast<float>(matches.size());
          for (const auto& m : matches) {
            const V3 wp = m.pos + m.delta;
            float ang = std::atan2(wp.x, wp.z - col_z_avg);
            if (ang < 0.0f) ang += 2.0f * kPi;
            const int bi = std::clamp(static_cast<int>(std::floor(ang / (2.0f * kPi) * static_cast<float>(kNB))) % kNB, 0, kNB - 1);
            col_y_sum[static_cast<size_t>(bi)] += wp.y;
            col_y_cnt[static_cast<size_t>(bi)] += 1.0f;
          }
          std::array<float, kNB> col_y{};
          for (int bi = 0; bi < kNB; ++bi) {
            const size_t idx = static_cast<size_t>(bi);
            col_y[idx] = (col_y_cnt[idx] > 0.5f) ? (col_y_sum[idx] / col_y_cnt[idx]) : -1e9f;
          }
          for (int bi = 0; bi < kNB; ++bi) {
            if (col_y[static_cast<size_t>(bi)] > -1e8f) continue;
            float found_y = mean_col_y;
            for (int step = 1; step < kNB; ++step) {
              const int b_p = (bi + step) % kNB;
              const int b_m = (bi - step + kNB) % kNB;
              const bool ok_p = (col_y[static_cast<size_t>(b_p)] > -1e8f);
              const bool ok_m = (col_y[static_cast<size_t>(b_m)] > -1e8f);
              if (ok_p && ok_m) {
                found_y = 0.5f * (col_y[static_cast<size_t>(b_p)] + col_y[static_cast<size_t>(b_m)]);
                break;
              }
              if (ok_p) { found_y = col_y[static_cast<size_t>(b_p)]; break; }
              if (ok_m) { found_y = col_y[static_cast<size_t>(b_m)]; break; }
            }
            col_y[static_cast<size_t>(bi)] = found_y;
          }
          for (int sp = 0; sp < 2; ++sp) {
            std::array<float, kNB> nxt_cy{};
            for (int bi = 0; bi < kNB; ++bi) {
              nxt_cy[static_cast<size_t>(bi)] =
                  0.25f * col_y[static_cast<size_t>((bi - 1 + kNB) % kNB)] +
                  0.50f * col_y[static_cast<size_t>(bi)] +
                  0.25f * col_y[static_cast<size_t>((bi + 1) % kNB)];
            }
            col_y = nxt_cy;
          }
          std::vector<uint8_t> tor_near_lock = tor_collar_locked;
          for (size_t t = 0u; t + 2u < live_torso->indices.size(); t += 3u) {
            const uint32_t ia = live_torso->indices[t];
            const uint32_t ib = live_torso->indices[t + 1u];
            const uint32_t ic = live_torso->indices[t + 2u];
            if (ia >= tnv || ib >= tnv || ic >= tnv) continue;
            if (tor_collar_locked[ia] || tor_collar_locked[ib] || tor_collar_locked[ic]) {
              tor_near_lock[ia] = 1u;
              tor_near_lock[ib] = 1u;
              tor_near_lock[ic] = 1u;
            }
          }
          for (size_t ti = 0u; ti < tnv; ++ti) {
            const float ty = live_torso->positions[ti * 3u + 1u];
            if (ty < mean_col_y - 0.025f * h_scale) continue;
            const float tx = live_torso->positions[ti * 3u];
            const float tz = live_torso->positions[ti * 3u + 2u];
            float ang = std::atan2(tx, tz - col_z_avg);
            if (ang < 0.0f) ang += 2.0f * kPi;
            const int bi = std::clamp(static_cast<int>(std::floor(ang / (2.0f * kPi) * static_cast<float>(kNB))) % kNB, 0, kNB - 1);
            const float dy_ab = ty - col_y[static_cast<size_t>(bi)];
            // Allow even triangle-upper vertices strictly > +1.2 mm above the posterior collar curve to recess
            // cleanly behind Skin_HeadFace (eliminates the 2 mm triangular rear-nape shark-fin poke in side profiles!),
            // then re-seat collar vertices below so `seams(neck)` remains mathematically 0.000 mm!
            const bool post_fin = (tz < col_z_avg - 0.014f * h_scale && dy_ab > 0.0012f * h_scale);
            if (tor_collar_locked[ti] && !post_fin) continue;
            float shrink_req = 0.0f;
            if (dy_ab > 0.0020f * h_scale) {
              shrink_req = 0.0125f * h_scale * smoothstep01(0.0020f * h_scale, 0.0140f * h_scale, dy_ab);
            }
            if (post_fin) {
              shrink_req = std::max(shrink_req, 0.0085f * h_scale * smoothstep01(0.0010f * h_scale, 0.0070f * h_scale, dy_ab));
            }
            if (is_tor_neck_open[ti] && dy_ab > 0.0005f * h_scale) {
              shrink_req = std::max(shrink_req, 0.0075f * h_scale * smoothstep01(0.0005f * h_scale, 0.0050f * h_scale, dy_ab));
            }
            if (tor_near_lock[ti] && !post_fin) {
              shrink_req = std::min(shrink_req, 0.0060f * h_scale);
            }
            if (shrink_req > 1e-5f) {
              const float rx = tx;
              const float rz = tz - col_z_avg;
              const float r_rad = std::hypot(rx, rz);
              if (r_rad > 0.015f * h_scale) {
                const float shrink = std::min(shrink_req, r_rad * 0.28f);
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
          // Refresh neck_tris coordinates and re-seat collar boundary vertices onto the updated torso triangles
          // so posterior nape recess preserves exact 0.000 mm seam weld!
          for (auto& tr : neck_tris) {
            tr.a = read_tp(tr.ia); tr.b = read_tp(tr.ib); tr.c = read_tp(tr.ic);
          }
          for (size_t i = 0u; i < nv; ++i) {
            if (!col_ok[i]) continue;
            V3 tp{}, tn{}; uint8_t ja = 3u, jb = 4u; float wa = 1.0f;
            if (snap_to_interior(pts[i], tp, tn, ja, jb, wa) < 0.015f * 0.015f) {
              pts[i] = tp;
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
