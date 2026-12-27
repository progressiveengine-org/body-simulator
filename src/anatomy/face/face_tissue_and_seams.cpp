// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Seamless runtime neck-collar weld onto the live `Skin_IntegumentTorso` surface plus
 * the optional De Greef (2006) soft-tissue radial clearance over the raw CT `Head`,
 * `Jaw` and dentition bones.
 */
#include "anatomy/face/face_state.h"

namespace bs::anatomy::face_detail {

void FaceHeadState::weld_neck_collar() {
  collar_nrm_matches.clear();
  const ProceduralBoneMesh* live_torso = nullptr;
  for (const auto& part : skel.parts) {
    if (part.name == "Skin_IntegumentTorso" && !part.positions.empty()) {
      live_torso = &part;
      break;
    }
  }
  if (live_torso != nullptr) {
    // Extract upper-neck vertices & smooth normals of `Skin_IntegumentTorso` for fast nearest-point lookup
    struct TorsoNeckVert { V3 p; V3 n; };
    std::vector<TorsoNeckVert> torso_neck;
    const size_t tnv = live_torso->positions.size() / 3u;
    const bool has_tn = (live_torso->normals.size() == live_torso->positions.size());
    const float y_cut_lo = neck_y_min - 0.055f * h_scale;
    for (size_t j = 0; j < tnv; ++j) {
      const float ty = live_torso->positions[j * 3u + 1u];
      if (ty >= y_cut_lo) {
        const V3 tp{live_torso->positions[j * 3u], ty, live_torso->positions[j * 3u + 2u]};
        const V3 tn = has_tn ? norm3({live_torso->normals[j * 3u], live_torso->normals[j * 3u + 1u], live_torso->normals[j * 3u + 2u]})
                             : norm3({tp.x, 0.0f, tp.z});
        torso_neck.push_back({tp, tn});
      }
    }
    if (!torso_neck.empty()) {
      struct CollarMatch { V3 pos; V3 delta; V3 tn; };
      std::vector<CollarMatch> matches;
      matches.reserve(128u);
      for (size_t i = 0; i < nv; ++i) {
        if (!is_collar_v[i]) continue;
        float best_d2 = 1e9f;
        V3 best_tp = pts[i];
        V3 best_tn{0.0f, 0.0f, 1.0f};
        for (const auto& tv : torso_neck) {
          const V3 diff = tv.p - pts[i];
          const float d2 = dot3(diff, diff);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_tp = tv.p;
            best_tn = tv.n;
          }
        }
        if (best_d2 < 0.028f * 0.028f) {
          matches.push_back({pts[i], best_tp - pts[i], best_tn});
          collar_nrm_matches.push_back({best_tp, best_tn});
        }
      }
      if (!matches.empty()) {
        const float feather_m = 0.032f * h_scale;
        const float feather_m2 = feather_m * feather_m;
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y > eye_y - 0.025f * h_scale) continue;
          float best_d2 = feather_m2;
          V3 best_del{0.0f, 0.0f, 0.0f};
          for (const auto& m : matches) {
            const V3 diff = pts[i] - m.pos;
            const float d2 = dot3(diff, diff);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_del = m.delta;
            }
          }
          if (best_d2 < feather_m2) {
            const float d = std::sqrt(best_d2);
            const float w = 1.0f - smoothstep01(0.0f, feather_m, d);
            pts[i] = pts[i] + best_del * w;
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
