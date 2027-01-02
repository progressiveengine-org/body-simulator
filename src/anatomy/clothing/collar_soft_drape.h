// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Soft Collar & Neckline Rim Substrate-Flush Drape Fairing (`bs_anatomy`, C++26).
 *
 * Smoothly lays open upper-garment crew-neck, scoop-neck, V-neck, athletic tank, and hoodie
 * necklines flush onto the underlying clavicles, upper trapezius slope, and posterior C7
 * spinous process with natural micro-pleat compliance, layer-aware outer-garment clearance,
 * deterministic `bs::parallel_for_range` Jacobi fairing, and strict non-penetration (`inv == 0`).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/clothing/clothing_common.h"
#include "core/parallel_for.h"

namespace bs::anatomy::clothing_detail {

inline void sanitize_skin_substrate_parallel(
    SkinSubstrate& sub,
    const std::vector<std::vector<uint32_t>>& s_adj,
    float h_est) {
  const size_t snv = sub.pos.size();
  const size_t nt = sub.tris.size() / 3u;
  if (snv < 24u || nt < 12u) return;

  // 1. Unfold localized upper-body/axilla skin-substrate geometric crease foldovers strictly on
  //    interior vertices above the pelvic/perineal region (`y >= 0.90 * h_est`, never mutating crotch/gluteal cuffs!).
  std::vector<V3> fn(nt);
  std::vector<uint8_t> v_fold(snv, 0u);
  std::vector<V3> nxt_p(snv);
  for (int pass = 0; pass < 6; ++pass) {
    bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) {
        const uint32_t a = sub.tris[t * 3u], bi = sub.tris[t * 3u + 1u], c = sub.tris[t * 3u + 2u];
        const V3 cr = cross3(sub.pos[bi] - sub.pos[a], sub.pos[c] - sub.pos[a]);
        fn[t] = (len3(cr) > 1e-10f) ? norm3(cr) : V3{0.0f, 0.0f, 0.0f};
      }
    }, 256u);
    std::vector<V3> n_acc(snv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = sub.tris[t * 3u], bi = sub.tris[t * 3u + 1u], c = sub.tris[t * 3u + 2u];
      const V3 f = fn[t];
      n_acc[a] = n_acc[a] + f; n_acc[bi] = n_acc[bi] + f; n_acc[c] = n_acc[c] + f;
    }
    v_fold.assign(snv, 0u);
    size_t fold_cnt = 0u;
    const float y_pelv_guard = 0.90f * h_est;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = sub.tris[t * 3u], bi = sub.tris[t * 3u + 1u], c = sub.tris[t * 3u + 2u];
      if (sub.pos[a].y < y_pelv_guard || sub.pos[bi].y < y_pelv_guard || sub.pos[c].y < y_pelv_guard) continue;
      const V3 vn = norm3(n_acc[a] + n_acc[bi] + n_acc[c]);
      if (len3(fn[t]) < 1e-6f || dot3(fn[t], vn) < 0.05f) {
        v_fold[a] = 1u; v_fold[bi] = 1u; v_fold[c] = 1u;
        ++fold_cnt;
      }
    }
    if (fold_cnt == 0u) break;
    nxt_p = sub.pos;
    bs::parallel_for_range(0u, snv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (!v_fold[i] || s_adj[i].size() < 4u || sub.pos[i].y < y_pelv_guard) continue;
        V3 avg{};
        for (uint32_t nb : s_adj[i]) avg = avg + sub.pos[nb];
        avg = avg * (1.0f / static_cast<float>(s_adj[i].size()));
        nxt_p[i] = sub.pos[i] * 0.25f + avg * 0.75f;
      }
    }, 256u);
    sub.pos.swap(nxt_p);
  }

  // 2. Recompute substrate vertex normals deterministically in parallel.
  bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      const uint32_t a = sub.tris[t * 3u], bi = sub.tris[t * 3u + 1u], c = sub.tris[t * 3u + 2u];
      fn[t] = cross3(sub.pos[bi] - sub.pos[a], sub.pos[c] - sub.pos[a]);
    }
  }, 256u);
  std::vector<V3> n_acc(snv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = sub.tris[t * 3u], bi = sub.tris[t * 3u + 1u], c = sub.tris[t * 3u + 2u];
    const V3 f = fn[t];
    n_acc[a] = n_acc[a] + f; n_acc[bi] = n_acc[bi] + f; n_acc[c] = n_acc[c] + f;
  }
  bs::parallel_for_range(0u, snv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (len3(n_acc[i]) > 1e-7f) sub.nrm[i] = norm3(n_acc[i]);
    }
  }, 256u);

  // 3. Sanitize inverted inward normals on torso & limb-socket crevices (axilla, gluteal cleft,
  //    posterior shoulder, inguinal/perineal fold) so cloth offsets NEVER shove vertices into the body!
  const float h_scale_est = std::max(0.5f, h_est / 1.74f);
  std::vector<V3> nxt_n(snv);
  for (int pass = 0; pass < 4; ++pass) {
    nxt_n = sub.nrm;
    bs::parallel_for_range(0u, snv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const V3& p = sub.pos[i];
        const float yh = p.y / h_scale_est;
        const float axh = std::fabs(p.x) / h_scale_est;
        const float zh = p.z / h_scale_est;
        const V3 n = sub.nrm[i];
        bool bad = false;
        V3 fallback_out = n;

        // 3b. Shoulder & axilla crease zone (BOTH torso AND Skin_IntegumentLimbs shoulder-socket walls):
        //     prevents inner armpit walls (`z < -0.02` with `n.z > +0.15`, or medial socket pointing into ribcage)
        //     from folding sleeved shirts, scrubs, hoodies & coats 13 mm backward into the armpit hollow!
        //     (Pelvic/perineal substrate normals are preserved untouched for fitted underwear/swimwear C2 solvers.)
        if (yh > 1.20f && yh < 1.48f && axh < 0.215f) {
          const bool post_in = (zh < -0.022f && n.z > 0.15f);
          const bool ant_in = (zh > 0.022f && n.z < -0.15f);
          const bool med_socket = (sub.is_torso[i] == 0u && axh < 0.175f && yh > 1.21f &&
                                   (p.x * n.x) < -0.25f * std::fabs(p.x));
          if (post_in || ant_in || med_socket) {
            bad = true;
            const float fz = post_in ? std::min(zh * 4.0f, -0.65f)
                                     : (ant_in ? std::max(zh * 4.0f, 0.65f) : (zh * 2.0f));
            fallback_out = norm3({p.x * 3.5f, std::max(0.08f, n.y * 0.45f), fz});
          }
        }
        // 3c. General upper-torso radial outward check (strictly above waist/pelvis `yh > 0.96` so pelvic/perineal
        //     & gluteal-cleft normals keep true downward -Y curvature; allows upward +Y on trapezius `yh > 1.37`).
        if (!bad && sub.is_torso[i] != 0u && yh > 0.96f && yh < 1.50f) {
          const float rr = std::hypot(p.x, p.z);
          if (rr > 0.032f * h_scale_est && !(yh > 1.37f && n.y > 0.50f)) {
            const V3 rad_out = norm3({p.x, 0.0f, p.z});
            if (dot3(n, rad_out) < 0.12f) {
              bad = true;
              fallback_out = rad_out;
            }
          }
        }
        if (yh > 0.96f && !s_adj[i].empty()) {
          V3 nb_sum{};
          int nb_ok = 0;
          for (uint32_t nb : s_adj[i]) {
            if (bad && dot3(sub.nrm[nb], fallback_out) < 0.15f) continue;
            nb_sum = nb_sum + sub.nrm[nb];
            ++nb_ok;
          }
          if (nb_ok > 0 && len3(nb_sum) > 1e-6f) {
            const V3 nb_n = norm3(nb_sum);
            if (bad || dot3(n, nb_n) < 0.15f) {
              nxt_n[i] = bad ? norm3(nb_n * 0.55f + fallback_out * 0.45f) : nb_n;
              continue;
            }
          }
        }
        if (bad) nxt_n[i] = fallback_out;
      }
    }, 256u);
    sub.nrm.swap(nxt_n);
  }

  // 4. Smoothly windowed outward-only concave-crevice bridging on the upper-body axilla hollow
  //    (ONLY moves vertices strictly OUTWARD along `+sub.nrm[i]`; never inflates pelvic/crotch underwear zone!).
  for (int pass = 0; pass < 3; ++pass) {
    nxt_p = sub.pos;
    bs::parallel_for_range(0u, snv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (s_adj[i].size() < 3u) continue;
        const float yh = sub.pos[i].y / h_scale_est;
        const float axh = std::fabs(sub.pos[i].x) / h_scale_est;
        const float w_zone = smoothstep01(1.20f, 1.24f, yh) * (1.0f - smoothstep01(1.31f, 1.36f, yh)) *
                             smoothstep01(0.110f, 0.140f, axh) * (1.0f - smoothstep01(0.185f, 0.215f, axh));
        if (w_zone < 1e-3f) continue;
        V3 avg{};
        for (uint32_t nb : s_adj[i]) avg = avg + sub.pos[nb];
        avg = avg * (1.0f / static_cast<float>(s_adj[i].size()));
        const float out_gap = dot3(avg - sub.pos[i], sub.nrm[i]);
        if (out_gap > 0.0010f * h_scale_est) {
          const float lift = std::min(out_gap * 0.45f * w_zone, 0.0020f * h_scale_est);
          nxt_p[i] = sub.pos[i] + sub.nrm[i] * lift;
        }
      }
    }, 256u);
    sub.pos.swap(nxt_p);
  }
}

inline void apply_collar_soft_drape(
    std::vector<V3>& cur_p,
    const std::vector<V3>& base_p,
    const std::vector<V3>& base_n,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<std::vector<uint32_t>>& b_adj,
    const std::vector<uint8_t>& is_open_edge,
    const NeckAnchor& na,
    const GarmentSpec& gs,
    float h_scale) {
  const size_t lnv = cur_p.size();
  if (gs.is_lower_garment || gs.arm_only_sleeves || gs.apron_bib_cut || gs.halter_crop ||
      lnv < 24u || base_p.size() != lnv || base_n.size() != lnv ||
      adj.size() != lnv || b_adj.size() != lnv || is_open_edge.size() != lnv) {
    return;
  }

  const float inv_h = 1.0f / std::max(0.5f, h_scale);
  const float neck_rx = std::max(0.058f, na.rx * inv_h + 0.005f);
  const float neck_rz = std::max(0.058f, na.rz * inv_h + 0.007f);
  const bool is_hoodie = (gs.collar_style == CollarStyle::DrapedHoodieHood);
  const bool is_crew = (gs.collar_style == CollarStyle::RibbedCrewNeck);
  const bool is_outer = (gs.open_front || gs.offset_m >= 0.014f);
  const bool is_sleeveless = (gs.sleeve_min_y_h >= 1.9f);
  const bool is_tank = gs.racerback_tank;

  // Layer-aware collar rim & minimum skin clearance so outer hoodies/jackets never collapse inside
  // inner shirts/sweaters while base tees, scrubs, crew-necks & scoop tanks hug the anatomy cleanly.
  float rim_clr_m = 0.0024f * h_scale;
  float min_safe_m = 0.0022f * h_scale;
  if (is_hoodie) {
    rim_clr_m = std::clamp(gs.offset_m * 0.56f, 0.0052f, 0.0112f) * h_scale;
    min_safe_m = std::max(0.0032f * h_scale, rim_clr_m - 0.0014f * h_scale);
  } else if (is_outer) {
    rim_clr_m = std::clamp(gs.offset_m * 0.44f, 0.0034f, 0.0092f) * h_scale;
    min_safe_m = std::max(0.0026f * h_scale, rim_clr_m - 0.0010f * h_scale);
  } else if (is_crew) {
    rim_clr_m = std::clamp(gs.offset_m * 0.38f, 0.0024f, 0.0034f) * h_scale;
    min_safe_m = 0.0022f * h_scale;
  } else if (is_tank) {
    rim_clr_m = 0.0026f * h_scale;
    min_safe_m = 0.0022f * h_scale;
  }

  // 1. Seed ring_dist == 0 strictly on open neckline & upper collar-corner boundary vertices
  //    (excluding lateral armhole scyes, racerback arm straps, and lower vertical placket edges).
  std::vector<int> ring_dist(lnv, 99);
  size_t seed_cnt = 0u;
  for (size_t li = 0u; li < lnv; ++li) {
    if (!is_open_edge[li]) continue;
    const V3& bp = base_p[li];
    const float yhb = bp.y * inv_h;
    const float axhb = std::fabs(bp.x) * inv_h;
    const float zhb = bp.z * inv_h;
    if (is_tank) {
      if (yhb <= 1.320f) continue;
      if (zhb >= 0.0f && axhb >= 0.112f) continue;
      if (zhb < 0.0f && axhb >= 0.088f) continue;
    } else {
      if (yhb <= 1.355f || axhb >= 0.155f) continue;
      if (is_sleeveless && yhb < 1.430f && axhb > 0.125f) continue;
      if (gs.open_front && zhb > 0.015f && yhb < 1.380f) continue;
    }
    const float r_nk = std::hypot(
        (bp.x - na.cx) / (neck_rx * h_scale),
        (bp.z - na.cz) / (neck_rz * h_scale));
    const float r_cap = is_tank ? 1.55f : 1.95f;
    if (r_nk < r_cap) {
      ring_dist[li] = 0;
      ++seed_cnt;
    }
  }
  if (seed_cnt == 0u) return;

  // 2. Multi-ring BFS inward across 5 topological rings (smoothly blends collar rim into torso loft).
  constexpr int kMaxRing = 5;
  for (int hop = 1; hop <= kMaxRing; ++hop) {
    for (size_t li = 0u; li < lnv; ++li) {
      if (ring_dist[li] != 99) continue;
      const V3& bp = base_p[li];
      const float ax_lim = is_tank ? 0.140f : 0.195f;
      if (bp.y * inv_h <= 1.300f || std::fabs(bp.x) * inv_h >= ax_lim) continue;
      for (uint32_t nb : adj[li]) {
        if (nb < lnv && ring_dist[nb] == hop - 1) {
          ring_dist[li] = hop;
          break;
        }
      }
    }
  }

  // Anatomical clavicle, suprasternal notch, trapezius slope & C7 spinous process contour evaluator.
  struct CollarZone {
    float extra_clr = 0.0f;
    float y_damp = 0.92f;
    float micro_pleat = 0.0f;
  };
  auto eval_collar_zone = [&](size_t li) -> CollarZone {
    CollarZone cz{};
    const V3& bp = base_p[li];
    const float axhb = std::fabs(bp.x) * inv_h;
    const float dx = (bp.x - na.cx) / (neck_rx * h_scale);
    const float dz = (bp.z - na.cz) / (neck_rz * h_scale);
    const float r_len = std::max(1e-4f, std::hypot(dx, dz));
    const float sa = dx / r_len;
    const float ca = dz / r_len;

    // Suprasternal / jugular notch soft bridge (prevents awkward anterior sternal pit vacuum-denting)
    const float notch_w = smoothstep01(0.55f, 0.94f, ca) * (1.0f - smoothstep01(0.022f, 0.056f, axhb));
    // Bilateral clavicle shafts (extra downward seating compliance over collarbones)
    const float clav_w = smoothstep01(0.10f, 0.65f, ca) * smoothstep01(0.032f, 0.068f, axhb) *
                         (1.0f - smoothstep01(0.105f, 0.145f, axhb));
    // Lateral upper trapezius slope (organic downward slope seating toward acromion)
    const float trap_w = smoothstep01(0.52f, 0.92f, std::fabs(sa)) *
                         (1.0f - smoothstep01(0.45f, 0.85f, std::fabs(ca)));
    // Posterior C7 spinous process prominence (guaranteed clearance & smooth C2 drape over nape!)
    const float c7_w = smoothstep01(0.42f, 0.90f, -ca) * (1.0f - smoothstep01(0.024f, 0.068f, axhb));

    const float notch_lift = (is_hoodie ? 0.0014f : (is_tank ? 0.0003f : 0.0007f)) * h_scale;
    const float c7_lift = (is_hoodie || is_outer ? 0.0016f : 0.00085f) * h_scale;
    const float trap_pad = (is_hoodie ? 0.0008f : 0.00035f) * h_scale;
    cz.extra_clr = notch_lift * notch_w + c7_lift * c7_w + trap_pad * trap_w;
    cz.y_damp = std::clamp(0.90f + 0.06f * clav_w + 0.04f * trap_w - 0.10f * c7_w, 0.78f, 0.97f);

    // Subtle organic micro-pleat compliance strictly on transition rings `1..4` (zero on edge & boundary)
    const float rd = static_cast<float>(ring_dist[li]);
    const float ring_env = smoothstep01(0.0f, 1.35f, rd) * (1.0f - smoothstep01(2.2f, static_cast<float>(kMaxRing), rd));
    if (ring_env > 1e-4f) {
      const float ang = std::atan2(dx, dz);
      const float wave = 0.50f + 0.34f * std::sin(ang * 11.0f + 0.6f) + 0.16f * std::cos(ang * 19.0f - 0.9f);
      const float amp = (is_hoodie ? 0.00070f : (is_tank ? 0.00028f : 0.00046f)) * h_scale;
      cz.micro_pleat = amp * ring_env * wave * (0.45f + 0.55f * std::min(1.0f, clav_w + trap_w + 0.60f * c7_w));
    }
    return cz;
  };

  // 3. Deterministic parallel flush-seat onto clavicle/trapezius/C7 skin substrate.
  bs::parallel_for_range(
      0u, lnv,
      [&](size_t b, size_t e) {
        for (size_t li = b; li < e; ++li) {
          if (ring_dist[li] > kMaxRing) continue;
          const float w_rim =
              1.0f - smoothstep01(0.0f, static_cast<float>(kMaxRing), static_cast<float>(ring_dist[li]));
          const CollarZone cz = eval_collar_zone(li);
          const V3 d = cur_p[li] - base_p[li];
          const float h_cur = dot3(d, base_n[li]);
          V3 tang = d - base_n[li] * h_cur;
          if (tang.y > 0.0f) {
            tang.y *= (1.0f - cz.y_damp * w_rim);
          }
          tang = tang * (1.0f - 0.78f * w_rim);
          const float local_rim = rim_clr_m + cz.extra_clr;
          const float h_tgt =
              local_rim * w_rim + std::max(local_rim, h_cur) * (1.0f - w_rim) + cz.micro_pleat;
          cur_p[li] = base_p[li] + tang + base_n[li] * h_tgt;
        }
      },
      256u);

  // 4. 8 deterministic parallel passes of surface-conformal tangential fairing across the collar rim
  //    & transition rings with strict clavicle/C7 clearance bounds (zero poke-through, inv == 0).
  const float base_loft_m = std::max(gs.offset_m, 0.008f) * h_scale;
  std::vector<V3> nxt(lnv);
  for (int pass = 0; pass < 8; ++pass) {
    nxt = cur_p;
    bs::parallel_for_range(
        0u, lnv,
        [&](size_t b, size_t e) {
          for (size_t li = b; li < e; ++li) {
            if (ring_dist[li] > kMaxRing) continue;
            const bool use_b = (is_open_edge[li] != 0u && b_adj[li].size() >= 2u);
            const auto& nbs = use_b ? b_adj[li] : adj[li];
            if (nbs.empty()) continue;

            const float w_rim =
                1.0f - smoothstep01(0.0f, static_cast<float>(kMaxRing), static_cast<float>(ring_dist[li]));
            const CollarZone cz = eval_collar_zone(li);
            const float local_min = min_safe_m + cz.extra_clr * 0.72f;
            const float local_rim = rim_clr_m + cz.extra_clr;

            V3 avg{};
            for (uint32_t nb : nbs) avg = avg + cur_p[nb];
            avg = avg * (1.0f / static_cast<float>(nbs.size()));
            const float alpha = (pass == 7 ? 0.24f : 0.42f) * w_rim;
            V3 p = cur_p[li] * (1.0f - alpha) + avg * alpha;

            const float h_now = dot3(p - base_p[li], base_n[li]);
            const float max_h = local_rim + cz.micro_pleat + (0.0007f * h_scale + (1.0f - w_rim) * base_loft_m);
            if (h_now < local_min) {
              p = p + base_n[li] * (local_min - h_now);
            } else if (h_now > max_h) {
              p = p - base_n[li] * (h_now - max_h);
            }

            // Softly clamp upward collar horn spikes without hard shear flattening (preserves inv == 0)
            const float max_y = base_p[li].y + (local_rim + 0.0012f * h_scale) * w_rim +
                                (base_loft_m * 1.15f) * (1.0f - w_rim);
            if (p.y > max_y) {
              p.y = max_y + (p.y - max_y) * 0.15f;
              const float h_chk = dot3(p - base_p[li], base_n[li]);
              if (h_chk < local_min) {
                p = p + base_n[li] * (local_min - h_chk);
              }
            }
            nxt[li] = p;
          }
        },
        256u);
    cur_p.swap(nxt);
  }
}

/// Deterministic parallel post-drape manifold hygiene & anti-inversion untangler.
/// Eliminates concave-crevice cross-overs (gluteal cleft, crotch fork, axilla, shoulder seam),
/// inverted shell triangles (`inv == 0`), extreme dihedral fins, and single-vertex tent spikes
/// while strictly preserving macro drapery folds and non-penetration over skin (`1T == 8T`).
inline void polish_draped_shell_manifold_parallel(
    std::vector<V3>& cur_p,
    const std::vector<V3>& base_p,
    const std::vector<V3>& base_n,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<std::vector<uint32_t>>& b_adj,
    const std::vector<uint8_t>& is_open_edge,
    const std::vector<uint32_t>& local_tris,
    float min_clr,
    float h_scale) {
  const size_t lnv = cur_p.size();
  const size_t nt = local_tris.size() / 3u;
  if (lnv < 24u || nt < 12u) return;

  // 1. Precompute smoothed 1-ring substrate normals so concave crevices (cleft/axilla/crotch)
  //    enforce outward envelope clearance instead of pushing opposing crease walls across each other.
  std::vector<V3> smooth_bn(lnv);
  bs::parallel_for_range(
      0u, lnv,
      [&](size_t b, size_t e) {
        for (size_t li = b; li < e; ++li) {
          V3 acc = base_n[li] * 2.0f;
          for (uint32_t nb : adj[li]) acc = acc + base_n[nb];
          smooth_bn[li] = (len3(acc) > 1e-6f) ? norm3(acc) : base_n[li];
        }
      },
      256u);

  // 2. Build deterministic manifold interior edge table & per-triangle adjacency once.
  struct HalfE {
    uint64_t ek;
    uint32_t tri;
  };
  struct ManE {
    uint32_t t0, t1, u, v;
  };
  std::vector<HalfE> he(nt * 3u);
  bs::parallel_for_range(
      0u, nt,
      [&](size_t b, size_t e) {
        for (size_t t = b; t < e; ++t) {
          const uint32_t a = local_tris[t * 3u], bi = local_tris[t * 3u + 1u], c = local_tris[t * 3u + 2u];
          const uint32_t t32 = static_cast<uint32_t>(t);
          auto ek = [](uint32_t u, uint32_t v) -> uint64_t {
            return (static_cast<uint64_t>(std::min(u, v)) << 32u) | static_cast<uint64_t>(std::max(u, v));
          };
          he[t * 3u + 0u] = {ek(a, bi), t32};
          he[t * 3u + 1u] = {ek(bi, c), t32};
          he[t * 3u + 2u] = {ek(c, a), t32};
        }
      },
      256u);
  std::sort(he.begin(), he.end(), [](const HalfE& x, const HalfE& y) {
    return (x.ek != y.ek) ? (x.ek < y.ek) : (x.tri < y.tri);
  });

  std::vector<ManE> medges;
  medges.reserve(nt * 3u / 2u);
  std::vector<std::array<uint32_t, 3>> tri_nbs(nt, {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu});
  std::vector<uint8_t> tri_nb_cnt(nt, 0u);
  for (size_t i = 0u; i < he.size();) {
    size_t j = i + 1u;
    while (j < he.size() && he[j].ek == he[i].ek) ++j;
    if (j - i == 2u) {
      const uint32_t t0 = he[i].tri, t1 = he[i + 1u].tri;
      const uint32_t u = static_cast<uint32_t>(he[i].ek >> 32u);
      const uint32_t v = static_cast<uint32_t>(he[i].ek & 0xFFFFFFFFu);
      medges.push_back({t0, t1, u, v});
      if (tri_nb_cnt[t0] < 3u) tri_nbs[t0][tri_nb_cnt[t0]++] = t1;
      if (tri_nb_cnt[t1] < 3u) tri_nbs[t1][tri_nb_cnt[t1]++] = t0;
    }
    i = j;
  }

  // 3. Iterative deterministic parallel untangling of inverted triangles, >66 deg creases & >3.1 mm spikes.
  //    Uses bidirectional drape: concave pits lift toward 1-ring avg, while pinned convex peaks (acromion/crotch/axilla)
  //    gently lift their surrounding 1-ring outward over the prominence with guaranteed zero skin penetration.
  const size_t nme = medges.size();
  const float spike_cap_m = 0.0031f * h_scale;
  const float min_skin_m = std::max(0.0022f * h_scale, min_clr * 0.72f);
  const float max_lift_m = min_clr + 0.022f * h_scale;
  std::vector<V3> tri_n(nt);
  std::vector<uint8_t> tri_inv(nt, 0u);
  std::vector<uint8_t> edge_sharp(nme, 0u);
  std::vector<uint8_t> bad_v(lnv, 0u);
  std::vector<uint8_t> bad_v_exp(lnv, 0u);
  std::vector<V3> v_avg(lnv);
  std::vector<V3> peak_dir(lnv);
  std::vector<float> peak_ex(lnv, 0.0f);
  std::vector<uint8_t> v_is_spike(lnv, 0u);
  std::vector<V3> nxt(lnv);

  for (int pass = 0; pass < 26; ++pass) {
    bs::parallel_for_range(
        0u, nt,
        [&](size_t b, size_t e) {
          for (size_t t = b; t < e; ++t) {
            const uint32_t a = local_tris[t * 3u], bi = local_tris[t * 3u + 1u], c = local_tris[t * 3u + 2u];
            const V3 fn = cross3(cur_p[bi] - cur_p[a], cur_p[c] - cur_p[a]);
            tri_n[t] = (len3(fn) > 1e-10f) ? norm3(fn) : V3{0.0f, 0.0f, 0.0f};
          }
        },
        256u);

    bs::parallel_for_range(
        0u, nt,
        [&](size_t b, size_t e) {
          for (size_t t = b; t < e; ++t) {
            const uint32_t a = local_tris[t * 3u], bi = local_tris[t * 3u + 1u], c = local_tris[t * 3u + 2u];
            const V3 t_bn = norm3(smooth_bn[a] + smooth_bn[bi] + smooth_bn[c]);
            if (len3(tri_n[t]) < 1e-6f || dot3(tri_n[t], t_bn) < -0.05f) {
              tri_inv[t] = 1u;
              continue;
            }
            if (tri_nb_cnt[t] < 1u) {
              tri_inv[t] = 0u;
              continue;
            }
            V3 acc{};
            for (uint8_t k = 0u; k < tri_nb_cnt[t]; ++k) acc = acc + tri_n[tri_nbs[t][k]];
            const float al = len3(acc);
            if (al < 1e-6f) {
              tri_inv[t] = 1u;
            } else {
              const float thr = (tri_nb_cnt[t] == 1u) ? 0.0f : 0.25f;
              tri_inv[t] = (dot3(tri_n[t], acc * (1.0f / al)) < thr) ? 1u : 0u;
            }
          }
        },
        256u);

    bs::parallel_for_range(
        0u, nme,
        [&](size_t b, size_t e) {
          for (size_t ei = b; ei < e; ++ei) {
            const auto& me = medges[ei];
            const float d = dot3(tri_n[me.t0], tri_n[me.t1]);
            edge_sharp[ei] = (d < 0.42f) ? 1u : 0u;  // > ~65.2 deg interior dihedral
          }
        },
        256u);

    bad_v.assign(lnv, 0u);
    size_t inv_cnt = 0u;
    size_t sharp_cnt = 0u;
    for (size_t t = 0u; t < nt; ++t) {
      if (!tri_inv[t]) continue;
      ++inv_cnt;
      bad_v[local_tris[t * 3u]] = 2u;
      bad_v[local_tris[t * 3u + 1u]] = 2u;
      bad_v[local_tris[t * 3u + 2u]] = 2u;
    }
    for (size_t ei = 0u; ei < nme; ++ei) {
      if (!edge_sharp[ei]) continue;
      ++sharp_cnt;
      const auto& me = medges[ei];
      if (bad_v[me.u] < 1u) bad_v[me.u] = 1u;
      if (bad_v[me.v] < 1u) bad_v[me.v] = 1u;
    }

    // Expand `bad_v == 2` one ring so inverted triangles have a clean surrounding stencil to unfold.
    bad_v_exp = bad_v;
    bs::parallel_for_range(
        0u, lnv,
        [&](size_t b, size_t e) {
          for (size_t li = b; li < e; ++li) {
            if (bad_v[li] >= 2u) continue;
            for (uint32_t nb : adj[li]) {
              if (bad_v[nb] == 2u) {
                bad_v_exp[li] = 1u;
                break;
              }
            }
          }
        },
        256u);

    // Precompute 1-ring averages & detect convex peaks pinned against the skin substrate (pure parallel).
    bs::parallel_for_range(
        0u, lnv,
        [&](size_t b, size_t e) {
          for (size_t li = b; li < e; ++li) {
            peak_ex[li] = 0.0f;
            v_is_spike[li] = 0u;
            const auto& nbs = adj[li];
            if (nbs.empty()) {
              v_avg[li] = cur_p[li];
              continue;
            }
            V3 avg{};
            for (uint32_t nb : nbs) avg = avg + cur_p[nb];
            avg = avg * (1.0f / static_cast<float>(nbs.size()));
            v_avg[li] = avg;
            if (!is_open_edge[li] && nbs.size() >= 3u) {
              const V3 dv = cur_p[li] - avg;
              const float d_len = len3(dv);
              if (d_len > spike_cap_m) {
                v_is_spike[li] = 1u;
                const float out_p = dot3(dv, smooth_bn[li]);
                if (out_p > 0.20f * d_len) {
                  peak_ex[li] = std::min(d_len - spike_cap_m, 0.010f * h_scale);
                  peak_dir[li] = dv * (1.0f / d_len);
                }
              }
            }
          }
        },
        256u);
    size_t spike_cnt = 0u;
    for (size_t li = 0u; li < lnv; ++li) spike_cnt += v_is_spike[li];

    nxt = cur_p;
    bs::parallel_for_range(
        0u, lnv,
        [&](size_t b, size_t e) {
          for (size_t li = b; li < e; ++li) {
            if (is_open_edge[li]) {
              if (bad_v_exp[li] >= 1u && b_adj[li].size() >= 2u) {
                V3 bavg{};
                for (uint32_t nb : b_adj[li]) bavg = bavg + cur_p[nb];
                bavg = bavg * (1.0f / static_cast<float>(b_adj[li].size()));
                V3 tgt = bavg;
                if (bad_v_exp[li] >= 2u && !adj[li].empty()) {
                  tgt = bavg * 0.68f + v_avg[li] * 0.32f;
                }
                const float w = (bad_v_exp[li] >= 2u) ? 0.68f : 0.35f;
                V3 p = cur_p[li] * (1.0f - w) + tgt * w;
                const V3 gn = (dot3(base_n[li], smooth_bn[li]) > 0.55f) ? base_n[li] : smooth_bn[li];
                const float proj = dot3(p - base_p[li], gn);
                if (proj < min_skin_m) p = p + gn * (min_skin_m - proj);
                nxt[li] = p;
              }
              continue;
            }
            const auto& nbs = adj[li];
            if (nbs.empty()) continue;
            const V3 avg = v_avg[li];
            const V3 dv = cur_p[li] - avg;
            const float d_len = len3(dv);
            const bool is_spike = (v_is_spike[li] != 0u);
            const uint8_t bv = bad_v_exp[li];

            // Gather outward drape lift from adjacent pinned convex peaks (zero race, strictly outward!)
            float max_nb_ex = 0.0f;
            V3 best_pdir{};
            for (uint32_t nb : nbs) {
              if (peak_ex[nb] > max_nb_ex) {
                max_nb_ex = peak_ex[nb];
                best_pdir = peak_dir[nb];
              }
            }
            if (bv == 0u && !is_spike && max_nb_ex <= 1e-6f) continue;

            V3 p = cur_p[li];
            if (bv == 2u) {
              p = cur_p[li] * 0.14f + avg * 0.86f;
            } else if (bv == 1u) {
              p = cur_p[li] * 0.44f + avg * 0.56f;
            }
            if (is_spike) {
              const V3 clamped = avg + dv * (spike_cap_m / std::max(1e-7f, d_len));
              p = (bv == 0u) ? (p * 0.18f + clamped * 0.82f) : (p * 0.42f + clamped * 0.58f);
            }
            const bool concave_crevice = (dot3(base_n[li], smooth_bn[li]) <= 0.55f);
            const V3 gn = concave_crevice ? smooth_bn[li] : base_n[li];
            if (max_nb_ex > 1e-6f && peak_ex[li] <= 1e-6f) {
              const float out_l = dot3(best_pdir * max_nb_ex, smooth_bn[li]);
              const float cur_h = dot3(p - base_p[li], gn);
              if (out_l > 0.0f && cur_h < max_lift_m) {
                const float step = std::min({out_l * 0.52f, 0.0048f * h_scale, max_lift_m - cur_h});
                if (step > 0.0f) p = p + smooth_bn[li] * step;
              }
            }
            const float local_clr = (bv == 2u || concave_crevice) ? min_skin_m : min_clr;
            const float proj = dot3(p - base_p[li], gn);
            if (proj < local_clr) p = p + gn * (local_clr - proj);
            nxt[li] = p;
          }
        },
        256u);
    cur_p.swap(nxt);
    if (inv_cnt == 0u && sharp_cnt == 0u && spike_cnt == 0u && pass >= 2) break;
  }
}

}  // namespace bs::anatomy::clothing_detail
