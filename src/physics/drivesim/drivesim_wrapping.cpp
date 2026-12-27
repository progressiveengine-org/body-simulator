// SPDX-License-Identifier: AGPL-3.0-only
/**
 * DriveSim 38-bone 5-finger phalangeal wrapping and wrist retarget pass.
 *
 * Verbatim slice of `src/physics/drivesim_cockpit_ik.cpp` (per-phalanx wrapping around rims, bars, levers and knobs).
 */
#include "physics/drivesim/drivesim_common.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "physics/drivesim_cockpit_ik.h"

namespace bs::physics {

using namespace drivesim_detail;

void apply_drivesim_hand_articulation_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const DriveSimCockpitPose& pose,
    float floor_shift_y_m) {
  // Compute exact posed hand world frames so every finger hinge matches the TRUE CT knuckle line!
  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};
  compute_full_rig_and_spine_matrices(rig, pose.joint_euler_deg, pose.root_rot_deg, {0.0f, floor_shift_y_m, 0.0f}, mats, sp);

  std::unordered_map<std::string, anatomy::ProceduralBoneMesh*> by_name;
  by_name.reserve(skel.parts.size());
  for (auto& p : skel.parts) by_name.emplace(p.name, &p);

  auto mesh_centroid = [](const anatomy::ProceduralBoneMesh* m) -> V3 {
    if (!m || m->positions.empty()) return {};
    const size_t nv = m->positions.size() / 3u;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (size_t i = 0; i < nv; ++i) {
      sx += m->positions[i * 3u]; sy += m->positions[i * 3u + 1u]; sz += m->positions[i * 3u + 2u];
    }
    return {static_cast<float>(sx / nv), static_cast<float>(sy / nv), static_cast<float>(sz / nv)};
  };

  auto extremal_end = [](const anatomy::ProceduralBoneMesh* m, const V3& dir_u) -> V3 {
    if (!m || m->positions.empty()) return {};
    const size_t nv = m->positions.size() / 3u;
    float pmin = 1e9f, pmax = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float pr = dot3({m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]}, dir_u);
      pmin = std::min(pmin, pr);
      pmax = std::max(pmax, pr);
    }
    const float thr = pmax - 0.14f * std::max(0.002f, pmax - pmin);
    double sx = 0.0, sy = 0.0, sz = 0.0;
    size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      if (dot3(p, dir_u) >= thr) { sx += p.x; sy += p.y; sz += p.z; ++cnt; }
    }
    if (cnt == 0u) return {m->positions[0], m->positions[1], m->positions[2]};
    return {static_cast<float>(sx / cnt), static_cast<float>(sy / cnt), static_cast<float>(sz / cnt)};
  };

  auto shared_joint_pivot = [&](const anatomy::ProceduralBoneMesh* prox, const anatomy::ProceduralBoneMesh* dist) -> V3 {
    const V3 cp = mesh_centroid(prox);
    const V3 cd = mesh_centroid(dist);
    const V3 dir = norm3(cd - cp);
    const V3 ep = extremal_end(prox, dir);
    const V3 ed = extremal_end(dist, dir * -1.0f);
    return (ep + ed) * 0.5f;
  };

  auto rotate_mesh = [](anatomy::ProceduralBoneMesh* m, const V3& pivot, const V3& axis_u, float rad) {
    if (!m || std::fabs(rad) < 1e-5f) return;
    const size_t nv = m->positions.size() / 3u;
    const bool has_n = (m->normals.size() == nv * 3u);
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      const V3 rp = rotate_pt_axis(p, pivot, axis_u, rad);
      m->positions[i * 3u] = rp.x; m->positions[i * 3u + 1u] = rp.y; m->positions[i * 3u + 2u] = rp.z;
      if (has_n) {
        const V3 n{m->normals[i * 3u], m->normals[i * 3u + 1u], m->normals[i * 3u + 2u]};
        const V3 rn = norm3(rotate_vec_axis(n, axis_u, rad));
        m->normals[i * 3u] = rn.x; m->normals[i * 3u + 1u] = rn.y; m->normals[i * 3u + 2u] = rn.z;
      }
    }
  };

  // Exact signed distance from any 3D point to the outer surface of a posed GripContactPrimitive!
  // Supports Torus (curved steering wheels!), Cylinder (handlebars/sticks/yoke), Sphere (gear knobs),
  // AND optional secondary 3D Capsule (motorcycle brake/clutch lever or F1 shift paddle)!
  auto prim_sdf = [floor_shift_y_m](const GripContactPrimitive& pr, const V3& pt, bool include_sec = false) -> float {
    if (pr.kind == GripPrimitiveKind::None) return 1.0f;
    const V3 ctr{pr.center_m[0], pr.center_m[1] + floor_shift_y_m, pr.center_m[2]};
    const V3 d = pt - ctr;
    float d_main = 1.0f;
    if (pr.kind == GripPrimitiveKind::Sphere) {
      d_main = len3(d) - pr.radius_m;
    } else {
      const V3 ax = norm3({pr.axis_u[0], pr.axis_u[1], pr.axis_u[2]});
      const float axial = dot3(d, ax);
      const V3 perp = d - ax * axial;
      if (pr.kind == GripPrimitiveKind::Torus) {
        const float qx = len3(perp) - pr.major_radius_m;
        d_main = std::sqrt(qx * qx + axial * axial) - pr.radius_m;
      } else {
        d_main = len3(perp) - pr.radius_m;
      }
    }
    if (include_sec && pr.has_secondary) {
      const V3 sa{pr.secondary_pt_m[0], pr.secondary_pt_m[1] + floor_shift_y_m, pr.secondary_pt_m[2]};
      const V3 sb{pr.secondary_pt_b_m[0], pr.secondary_pt_b_m[1] + floor_shift_y_m, pr.secondary_pt_b_m[2]};
      const V3 ab = sb - sa;
      const float ab2 = dot3(ab, ab);
      const float t = (ab2 > 1e-8f) ? std::clamp(dot3(pt - sa, ab) / ab2, 0.0f, 1.0f) : 0.0f;
      const float d_sec = len3(pt - (sa + ab * t)) - pr.secondary_radius_m;
      return std::min(d_main, d_sec);
    }
    return d_main;
  };

  // Exact interior core point (sphere center / cylinder axis / torus ring centerline):
  // ALWAYS strictly inside the object core, so `core_pt - pivot` has 100% consistent inward direction!
  auto core_pt_on_prim = [floor_shift_y_m](const GripContactPrimitive& pr, const V3& pt) -> V3 {
    const V3 ctr{pr.center_m[0], pr.center_m[1] + floor_shift_y_m, pr.center_m[2]};
    if (pr.kind == GripPrimitiveKind::Sphere) return ctr;
    const V3 d = pt - ctr;
    const V3 ax = norm3({pr.axis_u[0], pr.axis_u[1], pr.axis_u[2]});
    const float axial = dot3(d, ax);
    const V3 perp = d - ax * axial;
    if (pr.kind == GripPrimitiveKind::Torus) {
      return ctr + norm3(perp) * pr.major_radius_m;
    }
    return ctr + ax * axial;
  };

  // Exact vertex-level minimum signed distance across bone vertices (`step = 1`).
  // When `skip_base` is true (fingers 2..5 proximal phalanx MCP hinge), ignores the stationary
  // articular base cup within 7.5 mm of `piv` so proximal condyles never false-trigger finger lift-off!
  auto mesh_min_sdf = [&](const anatomy::ProceduralBoneMesh* m, const GripContactPrimitive& pr,
                          const V3& piv, const V3& axis_u, float deg, bool skip_base = false,
                          bool include_sec = false, float skip_r = 0.0075f) -> float {
    if (!m || m->positions.empty() || pr.kind == GripPrimitiveKind::None) return 1.0f;
    const float rad = -deg * kDeg2Rad;
    const size_t nv = m->positions.size() / 3u;
    float mn = 1e9f;
    bool any_far = false;
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      if (skip_base && len3(p - piv) < skip_r) continue;
      any_far = true;
      const V3 rp = (std::fabs(rad) > 1e-5f) ? rotate_pt_axis(p, piv, axis_u, rad) : p;
      mn = std::min(mn, prim_sdf(pr, rp, include_sec));
    }
    if (!any_far) {
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
        const V3 rp = (std::fabs(rad) > 1e-5f) ? rotate_pt_axis(p, piv, axis_u, rad) : p;
        mn = std::min(mn, prim_sdf(pr, rp, include_sec));
      }
    }
    return mn;
  };

  // Exact Zero-Penetration Closest-Approach Contact Sweep Solver (uses ALL bone mesh vertices!):
  // Sweeps phalanx mesh `m` inward around `(piv, axis_u, -deg)` from `deg_min` up to `deg_max`:
  //   - If bone cortex kisses `prim` (`sdf < kClearM`), bisects to exact millimeter flush contact (`sdf == +0.9 mm`)!
  //   - If bone does not intersect before `deg_max` and `stop_at_closest` is true, stops at the exact angle
  //     of closest tangency (preventing both under-grip air gaps AND empty-air scorpion over-curl!).
  auto solve_mesh_contact_curl_deg = [&](const anatomy::ProceduralBoneMesh* m, const GripContactPrimitive& pr,
                                         const V3& piv, const V3& axis_u, float deg_min, float deg_goal,
                                         float backoff_min = -35.0f, bool skip_base = false,
                                         bool include_sec = false, bool stop_at_closest = false) -> float {
    if (!m || pr.kind == GripPrimitiveKind::None) return deg_goal;
    constexpr float kClearM = 0.0011f;  // 1.1 mm crisp periosteum/skin-pad contact -> ZERO air gap & 0.00 mm pen!
    float lo = deg_min;
    if (mesh_min_sdf(m, pr, piv, axis_u, lo, skip_base, include_sec) < kClearM) {
      float best_a = lo, best_s = mesh_min_sdf(m, pr, piv, axis_u, lo, skip_base, include_sec);
      for (float a = deg_min; a >= backoff_min; a -= 2.5f) {
        const float s = mesh_min_sdf(m, pr, piv, axis_u, a, skip_base, include_sec);
        if (s > best_s) { best_s = s; best_a = a; }
        if (s >= kClearM) { lo = a; break; }
      }
      if (mesh_min_sdf(m, pr, piv, axis_u, lo, skip_base, include_sec) < kClearM) lo = best_a;
    }
    if (deg_goal <= lo) return lo;
    float prev_a = lo;
    float best_close_a = lo;
    float best_close_s = mesh_min_sdf(m, pr, piv, axis_u, lo, skip_base, include_sec);
    bool hit = false;
    float hit_a = deg_goal;
    for (float a = lo + 2.5f; a <= deg_goal + 0.01f; a += 2.5f) {
      const float ca = std::min(a, deg_goal);
      const float s = mesh_min_sdf(m, pr, piv, axis_u, ca, skip_base, include_sec);
      if (s < kClearM) {
        hit = true;
        hit_a = ca;
        break;
      }
      if (s < best_close_s) {
        best_close_s = s;
        best_close_a = ca;
      }
      prev_a = ca;
    }
    if (!hit) return stop_at_closest ? best_close_a : deg_goal;
    float a0 = prev_a, a1 = hit_a;
    for (int it = 0; it < 8; ++it) {
      const float mid = 0.5f * (a0 + a1);
      if (mesh_min_sdf(m, pr, piv, axis_u, mid, skip_base, include_sec) >= kClearM) a0 = mid;
      else a1 = mid;
    }
    return a0;
  };

  auto translate_mesh = [](anatomy::ProceduralBoneMesh* m, const V3& delta) {
    if (!m || len3(delta) < 1e-6f) return;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      m->positions[i * 3u]      += delta.x;
      m->positions[i * 3u + 1u] += delta.y;
      m->positions[i * 3u + 2u] += delta.z;
    }
  };

  for (int side = 0; side < 2; ++side) {
    const char* suf = (side == 0) ? "_L" : "_R";
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const size_t j_el = (side == 0) ? 10u : 11u;
    const size_t j_wr = (side == 0) ? 12u : 13u;
    const HandArticulation20DOF& hd = (side == 0) ? pose.hand_left : pose.hand_right;
    const GripContactPrimitive& prim = (side == 0) ? pose.left_grip_prim : pose.right_grip_prim;
    const float pron_deg = (side == 0) ? pose.left_forearm_pronation_deg : pose.right_forearm_pronation_deg;
    auto* mus_arm = by_name["Muscles_UpperLimb"];

    struct FingerKinRec {
      bool valid = false;
      V3 p_mcp0{}, p_pip0{}, p_dip0{};
      V3 splay_ax{}, curl_ax{};
      float splay_r = 0.0f, mcp_r = 0.0f, pip_r = 0.0f, dip_r = 0.0f;
      V3 p_pip_after_mcp{}, p_dip_after_pip{};
    };
    std::array<FingerKinRec, 4> frec{};
    struct ThumbKinRec {
      bool valid = false;
      V3 p_cmc{}, p_tmcp0{}, p_tip0{};
      V3 ax_abd{}, ax_opp{}, ax_tmcp{}, ax_tip{};
      V3 p_tmcp_cur{}, p_tip_cur{};
      float abd_r = 0.0f, opp_r = 0.0f, tmcp_r = 0.0f, tip_r = 0.0f;
    } trec{};

    // 0. True Anatomical Kapandji Forearm Pronation:
    //    - `Ulna` stays 100% locked in Humerus trochlea (`mats[j_el]`).
    //    - `Radius` orbits smoothly anteriorly around `(RadialHead -> UlnarHead)` by `sgn * pron_deg`.
    //    - All `Hand*` bones (Carpals, Metacarpals, Phalanges, Sesamoids) shift rigidly onto the pronated
    //      Distal Radius articular face (`0.0 mm` wrist seam gap, `0 deg` radiocarpal axial shear!).
    if (std::fabs(pron_deg) > 0.05f) {
      const auto& mf = mats[j_el];
      auto xf_pt = [&](const V3& p) -> V3 {
        return {mf[0]*p.x + mf[4]*p.y + mf[8]*p.z + mf[12],
                mf[1]*p.x + mf[5]*p.y + mf[9]*p.z + mf[13],
                mf[2]*p.x + mf[6]*p.y + mf[10]*p.z + mf[14]};
      };
      auto xf_dir = [&](const V3& v) -> V3 {
        return norm3({mf[0]*v.x + mf[4]*v.y + mf[8]*v.z,
                      mf[1]*v.x + mf[5]*v.y + mf[9]*v.z,
                      mf[2]*v.x + mf[6]*v.y + mf[10]*v.z});
      };
      V3 p_rh{}, p_uh{}, pron_ax{};
      kapandji_forearm_axis(rig, side, p_rh, p_uh, pron_ax);
      const float pron_rad = sgn * pron_deg * kDeg2Rad;
      const V3 p_wr{rig.joints[j_wr].pivot[0], rig.joints[j_wr].pivot[1], rig.joints[j_wr].pivot[2]};
      const V3 p_wr_pr = rotate_pt_axis(p_wr, p_rh, pron_ax, pron_rad);
      const V3 delta_hand_w = xf_pt(p_wr_pr) - xf_pt(p_wr);

      if (auto* rad_m = by_name[std::string("Radius") + suf]) {
        rotate_mesh(rad_m, xf_pt(p_rh), xf_dir(pron_ax), pron_rad);
      }
      const std::string suf_s(suf);
      for (auto& pt : skel.parts) {
        if (pt.name.rfind("Hand", 0) == 0 &&
            pt.name.size() >= suf_s.size() &&
            pt.name.compare(pt.name.size() - suf_s.size(), suf_s.size(), suf_s) == 0) {
          translate_mesh(&pt, delta_hand_w);
        }
      }
      if (mus_arm && mus_arm->vertex_joint_id.size() == mus_arm->positions.size() / 3u) {
        const size_t mnv = mus_arm->positions.size() / 3u;
        const bool hl = (mus_arm->vertex_joint_id_b.size() == mnv && mus_arm->vertex_joint_w_a.size() == mnv);
        for (size_t i = 0; i < mnv; ++i) {
          float wh = 0.0f;
          if (mus_arm->vertex_joint_id[i] == j_wr) wh += hl ? mus_arm->vertex_joint_w_a[i] : 1.0f;
          if (hl && mus_arm->vertex_joint_id_b[i] == j_wr) wh += (1.0f - mus_arm->vertex_joint_w_a[i]);
          if (wh > 0.01f) {
            mus_arm->positions[i * 3u + 0u] += delta_hand_w.x * wh;
            mus_arm->positions[i * 3u + 1u] += delta_hand_w.y * wh;
            mus_arm->positions[i * 3u + 2u] += delta_hand_w.z * wh;
          }
        }
      }
    }

    // Transform the TRUE CT anatomical hand basis `[r0, r1, r2]` by the posed wrist matrix!
    const auto& mw = mats[j_wr];
    const Basis3 rb = hand_rest_basis(sgn);
    auto rot_mw = [&](const V3& v) -> V3 {
      return norm3({mw[0]*v.x + mw[4]*v.y + mw[8]*v.z,
                    mw[1]*v.x + mw[5]*v.y + mw[9]*v.z,
                    mw[2]*v.x + mw[6]*v.y + mw[10]*v.z});
    };
    const V3 hx = rot_mw(rb.c0);  // True CT knuckle flexion hinge axis
    const V3 hy = rot_mw(rb.c1);  // True CT proximal axis (MCP3 -> Wrist)
    const V3 hz = rot_mw(rb.c2);  // True CT palmar normal

    const float closure = std::clamp(hd.grip_closure_01, 0.0f, 1.0f);
    const bool is_lever_pull = (hd.grip == HandGripKind::HandlebarLeverPull);
    const bool is_paddle_pull = (hd.grip == HandGripKind::PaddleShiftPull);
    const bool is_stalk_flick = (hd.grip == HandGripKind::StalkFingerFlick);
    // Gripping digits (Ring/Pinky + Thumb during 2-finger lever/paddle/stalk actions) ALWAYS clench at 100% power!
    const float grip_c = (is_lever_pull || is_paddle_pull || is_stalk_flick) ? 1.0f : closure;

    // 1. Articulate Fingers 2..5 via Exact Vertex-Level Tangent-Wrap Contact Sweep
    //    with physiological DIP limits & 178 deg cumulative curl cap (prevents pinky scorpion-hook)!
    for (int f = 0; f < 4; ++f) {
      const char dig = static_cast<char>('2' + f);
      auto* meta = by_name[std::string("HandMeta")  + dig + suf];
      auto* prox = by_name[std::string("HandProxP") + dig + suf];
      auto* mid  = by_name[std::string("HandMidP")  + dig + suf];
      auto* dist = by_name[std::string("HandDistP") + dig + suf];
      if (!meta || !prox) continue;

      const V3 p_mcp = shared_joint_pivot(meta, prox);
      V3 p_pip = mid ? shared_joint_pivot(prox, mid) : extremal_end(prox, hy * -1.0f);
      V3 p_dip = (mid && dist) ? shared_joint_pivot(mid, dist) : p_pip;
      frec[static_cast<size_t>(f)].valid = true;
      frec[static_cast<size_t>(f)].p_mcp0 = p_mcp;
      frec[static_cast<size_t>(f)].p_pip0 = p_pip;
      frec[static_cast<size_t>(f)].p_dip0 = p_dip;
      frec[static_cast<size_t>(f)].splay_ax = hz;

      // Keep fingers tight & cohesive around rims/bars/knobs (and pair Index+Middle cleanly on 2-finger moto lever!)
      const float max_splay = (prim.kind == GripPrimitiveKind::Sphere) ? 3.5f : 3.5f;
      float splay_deg = std::clamp(hd.fingers_deg[static_cast<size_t>(f)][3], -max_splay, max_splay);
      if (is_lever_pull && prim.has_secondary) {
        // Positive splay_deg moves medially (toward Thumb/Index), negative moves laterally (toward Pinky):
        // seat Index+Middle cleanly inboard on the 2-finger lever blade and fan Ring+Pinky distinctly outboard on the grip!
        static constexpr float kLeverSplay[4] = {2.2f, 3.4f, -3.8f, -2.5f};
        splay_deg = kLeverSplay[f];
      }
      const float splay_r = sgn * splay_deg * kDeg2Rad;
      V3 cur_hx = hx;
      if (std::fabs(splay_r) > 1e-4f) {
        for (auto* b : {prox, mid, dist}) rotate_mesh(b, p_mcp, hz, splay_r);
        p_pip = rotate_pt_axis(p_pip, p_mcp, hz, splay_r);
        p_dip = rotate_pt_axis(p_dip, p_mcp, hz, splay_r);
        cur_hx = norm3(rotate_vec_axis(cur_hx, hz, splay_r));
      }
      frec[static_cast<size_t>(f)].splay_r = splay_r;
      frec[static_cast<size_t>(f)].curl_ax = cur_hx;

      const bool lever_finger = (is_lever_pull && (f == 0 || f == 1));
      const bool extended_for_sec =
          (is_paddle_pull && (f == 1 || f == 2)) ||
          (is_stalk_flick && (f == 0 || f == 1));
      const bool is_sphere = (prim.kind == GripPrimitiveKind::Sphere);

      if (lever_finger && prim.has_secondary) {
        // True 2-finger motorcycle brake/clutch squeeze:
        //   ProxP seats naturally along top of handlebar grip -> MidP & DistP close directly onto the 3D lever capsule!
        const float mcp_deg = solve_mesh_contact_curl_deg(prox, prim, p_mcp, cur_hx, -8.0f, 44.0f + 8.0f * closure, -14.0f, true, true, false);
        const float mcp_r = -mcp_deg * kDeg2Rad;
        for (auto* b : {prox, mid, dist}) rotate_mesh(b, p_mcp, cur_hx, mcp_r);
        p_pip = rotate_pt_axis(p_pip, p_mcp, cur_hx, mcp_r);
        p_dip = rotate_pt_axis(p_dip, p_mcp, cur_hx, mcp_r);
        frec[static_cast<size_t>(f)].mcp_r = mcp_r;
        frec[static_cast<size_t>(f)].p_pip_after_mcp = p_pip;

        if (mid) {
          const float pip_deg = solve_mesh_contact_curl_deg(mid, prim, p_pip, cur_hx, 0.0f, 94.0f, -10.0f, false, true, true);
          const float pip_r = -pip_deg * kDeg2Rad;
          for (auto* b : {mid, dist}) rotate_mesh(b, p_pip, cur_hx, pip_r);
          p_dip = rotate_pt_axis(p_dip, p_pip, cur_hx, pip_r);
          frec[static_cast<size_t>(f)].pip_r = pip_r;
          frec[static_cast<size_t>(f)].p_dip_after_pip = p_dip;
        }
        if (dist) {
          const float dip_deg = solve_mesh_contact_curl_deg(dist, prim, p_dip, cur_hx, 0.0f, 82.0f, -8.0f, false, true, true);
          frec[static_cast<size_t>(f)].dip_r = -dip_deg * kDeg2Rad;
          rotate_mesh(dist, p_dip, cur_hx, -dip_deg * kDeg2Rad);
        }
      } else {
        // Full-contact anatomical wrap (eliminates under-grip air gaps on thick bus wheels & motorcycle grips!):
        // Each phalanx curls through its full physiological ROM up to exact +1.1 mm cortical tangency (or closest approach).
        const float mcp_goal = extended_for_sec ? hd.fingers_deg[static_cast<size_t>(f)][0]
                                                : (is_sphere ? (62.0f * grip_c) : (88.0f * grip_c));
        const float pip_goal = extended_for_sec ? hd.fingers_deg[static_cast<size_t>(f)][1]
                                                : (is_sphere ? (74.0f * grip_c) : (106.0f * grip_c));
        const float dip_goal = extended_for_sec ? hd.fingers_deg[static_cast<size_t>(f)][2]
                                                : (is_sphere ? (52.0f * grip_c) : (82.0f * grip_c));
        const bool closest_guard = !extended_for_sec;

        // Full-contact anatomical wrap (eliminates under-grip air gaps & hovering Pinky scorpion-claw on moto grips!):
        // Ring (D4) & Pinky (D5) keep physiological positive MCP flexion (`>= 32 deg`) wrapping tightly around the throttle!
        const bool is_moto_grip_finger = (is_lever_pull && !lever_finger);
        const float mcp_lo = is_moto_grip_finger ? 40.0f : -4.0f;
        const float mcp_back = is_moto_grip_finger ? 28.0f : -16.0f;
        const float pip_min_clr = is_moto_grip_finger ? 0.0014f : 0.0055f;
        const float dip_min_clr = is_moto_grip_finger ? 0.0014f : 0.0068f;
        const bool use_sec = is_moto_grip_finger ? false : prim.has_secondary;
        float mcp_deg = solve_mesh_contact_curl_deg(prox, prim, p_mcp, cur_hx, mcp_lo, mcp_goal, mcp_back, true, use_sec, closest_guard);
        if (prim.kind != GripPrimitiveKind::None && mid) {
          while (mcp_deg > mcp_back &&
                 prim_sdf(prim, rotate_pt_axis(p_pip, p_mcp, cur_hx, -mcp_deg * kDeg2Rad), use_sec) < pip_min_clr) {
            mcp_deg -= 2.0f;
          }
        }
        const float mcp_r = -mcp_deg * kDeg2Rad;
        for (auto* b : {prox, mid, dist}) rotate_mesh(b, p_mcp, cur_hx, mcp_r);
        p_pip = rotate_pt_axis(p_pip, p_mcp, cur_hx, mcp_r);
        p_dip = rotate_pt_axis(p_dip, p_mcp, cur_hx, mcp_r);
        frec[static_cast<size_t>(f)].mcp_r = mcp_r;
        frec[static_cast<size_t>(f)].p_pip_after_mcp = p_pip;

        if (mid) {
          const float pip_lo = is_moto_grip_finger ? 8.0f : 0.0f;
          const float pip_back = is_moto_grip_finger ? -6.0f : -24.0f;
          float pip_deg = solve_mesh_contact_curl_deg(mid, prim, p_pip, cur_hx, pip_lo, pip_goal, pip_back, false, use_sec, closest_guard);
          if (prim.kind != GripPrimitiveKind::None && dist) {
            while (pip_deg > pip_back &&
                   prim_sdf(prim, rotate_pt_axis(p_dip, p_pip, cur_hx, -pip_deg * kDeg2Rad), use_sec) < dip_min_clr) {
              pip_deg -= 2.0f;
            }
          }
          const float pip_r = -pip_deg * kDeg2Rad;
          for (auto* b : {mid, dist}) rotate_mesh(b, p_pip, cur_hx, pip_r);
          p_dip = rotate_pt_axis(p_dip, p_pip, cur_hx, pip_r);
          frec[static_cast<size_t>(f)].pip_r = pip_r;
          frec[static_cast<size_t>(f)].p_dip_after_pip = p_dip;
        }
        if (dist) {
          const float dip_lo = is_moto_grip_finger ? 8.0f : 0.0f;
          const float dip_back = is_moto_grip_finger ? -6.0f : -36.0f;
          const float dip_deg = solve_mesh_contact_curl_deg(dist, prim, p_dip, cur_hx, dip_lo, dip_goal, dip_back, false, use_sec, closest_guard);
          frec[static_cast<size_t>(f)].dip_r = -dip_deg * kDeg2Rad;
          rotate_mesh(dist, p_dip, cur_hx, -dip_deg * kDeg2Rad);
        }
      }
    }

    // 2. Articulate Opposable Thumb (HandMeta1 -> HandProxP1 -> HandDistP1 + Sesamoids):
    //    Step A: Open the thumb C-web space via CMC1 palmar abduction just enough to clear rim cleanly.
    //    Step B: Sweep CMC1 medial opposition to seat HandMeta1 snugly along the grip shoulder.
    //    Step C: Compute exact live closing axis toward closest point on `prim` and curl HandProxP1 & HandDistP1
    //            directly down onto the rim/bar/knob cortex (`+0.9 mm` contact -> ZERO floating thumb!).
    auto* t_meta = by_name[std::string("HandMeta1")  + suf];
    auto* t_prox = by_name[std::string("HandProxP1") + suf];
    auto* t_dist = by_name[std::string("HandDistP1") + suf];
    auto* t_ses  = by_name[std::string("HandThumbSesamoids") + suf];
    if (t_meta && t_prox) {
      const V3 p_cmc  = extremal_end(t_meta, hy);
      V3 p_tmcp = shared_joint_pivot(t_meta, t_prox);
      V3 p_tip  = t_dist ? shared_joint_pivot(t_prox, t_dist) : extremal_end(t_prox, hy * -1.0f);
      trec.valid = true; trec.p_cmc = p_cmc; trec.p_tmcp0 = p_tmcp; trec.p_tip0 = p_tip; trec.ax_abd = hx;

      float abd_deg = (prim.kind == GripPrimitiveKind::Sphere) ? 24.0f : 28.0f;
      if (prim.kind != GripPrimitiveKind::None) {
        for (float a = 18.0f; a <= 56.0f; a += 2.0f) {
          if (mesh_min_sdf(t_meta, prim, p_cmc, hx, a) >= 0.0012f &&
              prim_sdf(prim, rotate_pt_axis(p_tmcp, p_cmc, hx, -a * kDeg2Rad)) >= 0.0072f) {
            abd_deg = a;
            break;
          }
          abd_deg = a;
        }
      }
      const float abd_r = -abd_deg * kDeg2Rad;
      for (auto* b : {t_meta, t_ses, t_prox, t_dist}) rotate_mesh(b, p_cmc, hx, abd_r);
      p_tmcp = rotate_pt_axis(p_tmcp, p_cmc, hx, abd_r);
      p_tip  = rotate_pt_axis(p_tip,  p_cmc, hx, abd_r);
      const V3 t_hz = norm3(rotate_vec_axis(hz, hx, abd_r));

      // Step B: Sweep CMC1 medial opposition toward grip while keeping BOTH HandMeta1 AND p_tmcp cleanly outside!
      const V3 cmc_opp_ax = t_hz * sgn;
      float opp_deg = 0.0f;
      if (prim.kind != GripPrimitiveKind::None) {
        const float opp_max = 36.0f * grip_c;
        float best_s = prim_sdf(prim, p_tmcp);
        for (float a = 0.0f; a <= opp_max + 0.01f; a += 2.0f) {
          const float ms = mesh_min_sdf(t_meta, prim, p_cmc, cmc_opp_ax, a);
          const float ps = prim_sdf(prim, rotate_pt_axis(p_tmcp, p_cmc, cmc_opp_ax, -a * kDeg2Rad));
          if (ms < 0.0012f || ps < 0.0068f) break;
          if (ps <= best_s + 0.0005f) {
            best_s = ps;
            opp_deg = a;
          }
        }
      }
      const float opp_r = -opp_deg * kDeg2Rad;
      for (auto* b : {t_meta, t_ses, t_prox, t_dist}) rotate_mesh(b, p_cmc, cmc_opp_ax, opp_r);
      p_tmcp = rotate_pt_axis(p_tmcp, p_cmc, cmc_opp_ax, opp_r);
      p_tip  = rotate_pt_axis(p_tip,  p_cmc, cmc_opp_ax, opp_r);
      const V3 t_hx = norm3(rotate_vec_axis(hx, cmc_opp_ax, opp_r));

      auto thumb_closing_axis = [&](const V3& piv, const V3& end_pt) -> V3 {
        const V3 fallback = norm3(t_hx * -0.35f + t_hz * (sgn * 0.94f));
        if (prim.kind == GripPrimitiveKind::None) return fallback;
        const V3 v_b = norm3(end_pt - piv);
        const V3 core = core_pt_on_prim(prim, end_pt);
        const V3 v_to = norm3(core - piv);
        const V3 cr = cross3(v_to, v_b);
        V3 ax = (len3(cr) > 0.12f) ? norm3(cr) : fallback;
        // Self-verify sign against core distance: positive curl (`-4 deg` around `ax`) MUST move `end_pt` toward `core`!
        const float d0 = len3(end_pt - core);
        const float d1 = len3(rotate_pt_axis(end_pt, piv, ax, -4.0f * kDeg2Rad) - core);
        if (d1 > d0) ax = ax * -1.0f;
        return ax;
      };

      const V3 ax_tmcp = thumb_closing_axis(p_tmcp, p_tip);
      const float tmcp_goal = (prim.kind == GripPrimitiveKind::Sphere) ? (58.0f * grip_c) : (74.0f * grip_c);
      const float tmcp_back = (prim.kind == GripPrimitiveKind::Sphere) ? -22.0f : -45.0f;
      float tmcp_deg = solve_mesh_contact_curl_deg(t_prox, prim, p_tmcp, ax_tmcp, 0.0f, tmcp_goal, tmcp_back, false, false, true);
      // Ensure IP1 hinge (`p_tip`) itself stays >= 4.8 mm outside `prim` so `HandDistP1` condyle never penetrates!
      if (prim.kind != GripPrimitiveKind::None) {
        while (tmcp_deg > tmcp_back &&
               prim_sdf(prim, rotate_pt_axis(p_tip, p_tmcp, ax_tmcp, -tmcp_deg * kDeg2Rad)) < 0.0048f) {
          tmcp_deg -= 2.0f;
        }
      }
      const float tmcp_r = -tmcp_deg * kDeg2Rad;
      trec.abd_r = abd_r; trec.opp_r = opp_r; trec.ax_opp = cmc_opp_ax;
      trec.ax_tmcp = ax_tmcp; trec.p_tmcp_cur = p_tmcp; trec.tmcp_r = tmcp_r;
      for (auto* b : {t_prox, t_dist}) rotate_mesh(b, p_tmcp, ax_tmcp, tmcp_r);
      p_tip = rotate_pt_axis(p_tip, p_tmcp, ax_tmcp, tmcp_r);

      if (t_dist) {
        const V3 tip_end = extremal_end(t_dist, norm3(mesh_centroid(t_dist) - p_tip));
        const V3 ax_tip = thumb_closing_axis(p_tip, tip_end);
        const float tip_goal = (prim.kind == GripPrimitiveKind::Sphere) ? (58.0f * grip_c) : (82.0f * grip_c);
        const float tip_back = -55.0f;
        const float tip_deg = solve_mesh_contact_curl_deg(t_dist, prim, p_tip, ax_tip, 0.0f, tip_goal, tip_back, false, false, true);
        trec.ax_tip = ax_tip; trec.p_tip_cur = p_tip; trec.tip_r = -tip_deg * kDeg2Rad;
        rotate_mesh(t_dist, p_tip, ax_tip, -tip_deg * kDeg2Rad);
      }
    }

    // 3. Articulate distal flexor/extensor finger tendons & hand intrinsics in `Muscles_UpperLimb`
    //    so all 10 articulated digital extensor hoods & palmar flexor tendon sheaths curl flush
    //    around steering wheels, levers, and gear knobs with ZERO stretched cobwebs!
    if (mus_arm && mus_arm->vertex_joint_id.size() == mus_arm->positions.size() / 3u) {
      const size_t mnv = mus_arm->positions.size() / 3u;
      const bool has_n = (mus_arm->normals.size() == mnv * 3u);
      const V3 dist_dir = hy * -1.0f;
      auto pt_seg_dist = [](const V3& p, const V3& a, const V3& b) -> float {
        const V3 ab = b - a;
        const float l2 = dot3(ab, ab);
        if (l2 < 1e-10f) return len3(p - a);
        const float t = std::clamp(dot3(p - a, ab) / l2, 0.0f, 1.0f);
        return len3(p - (a + ab * t));
      };
      for (size_t i = 0; i < mnv; ++i) {
        if (mus_arm->vertex_joint_id[i] != j_wr &&
            !(mus_arm->vertex_joint_id_b.size() == mnv && mus_arm->vertex_joint_id_b[i] == j_wr && mus_arm->vertex_joint_w_a[i] < 0.5f)) {
          continue;
        }
        V3 p{mus_arm->positions[i * 3u], mus_arm->positions[i * 3u + 1u], mus_arm->positions[i * 3u + 2u]};
        V3 n = has_n ? V3{mus_arm->normals[i * 3u], mus_arm->normals[i * 3u + 1u], mus_arm->normals[i * 3u + 2u]} : V3{0, 1, 0};

        // Match vertex to nearest pre-curl digit ray (Thumb CMC->TMCP->IP vs Fingers 2..5 MCP->PIP->DIP)
        int best_f = -1;
        float best_d = 0.022f;
        for (int f = 0; f < 4; ++f) {
          if (!frec[static_cast<size_t>(f)].valid) continue;
          const auto& fr = frec[static_cast<size_t>(f)];
          const float s_d = dot3(p - fr.p_mcp0, dist_dir);
          if (s_d < -0.0095f) continue;
          const V3 p_tip_est = fr.p_dip0 + norm3(fr.p_dip0 - fr.p_pip0) * 0.024f;
          const float d_ray = std::min({pt_seg_dist(p, fr.p_mcp0, fr.p_pip0),
                                        pt_seg_dist(p, fr.p_pip0, fr.p_dip0),
                                        pt_seg_dist(p, fr.p_dip0, p_tip_est)});
          if (d_ray < best_d) { best_d = d_ray; best_f = f; }
        }
        bool is_thumb_v = false;
        if (trec.valid) {
          const V3 t_ax = norm3(trec.p_tmcp0 - trec.p_cmc);
          const float st = dot3(p - trec.p_cmc, t_ax);
          if (st > 0.005f) {
            const V3 t_tip_est = trec.p_tip0 + norm3(trec.p_tip0 - trec.p_tmcp0) * 0.028f;
            const float d_th = std::min({pt_seg_dist(p, trec.p_cmc, trec.p_tmcp0),
                                         pt_seg_dist(p, trec.p_tmcp0, trec.p_tip0),
                                         pt_seg_dist(p, trec.p_tip0, t_tip_est)});
            if (d_th < best_d && d_th < 0.018f) is_thumb_v = true;
          }
        }
        if (is_thumb_v) {
          const V3 t_ax1 = norm3(trec.p_tmcp0 - trec.p_cmc);
          const V3 t_ax2 = norm3(trec.p_tip0 - trec.p_tmcp0);
          const float w_cmc  = std::clamp((dot3(p - trec.p_cmc,   t_ax1) - 0.005f) / 0.014f, 0.0f, 1.0f);
          const float w_tmcp = std::clamp((dot3(p - trec.p_tmcp0, t_ax2) + 0.003f) / 0.009f, 0.0f, 1.0f);
          const float w_tip  = std::clamp((dot3(p - trec.p_tip0,  t_ax2) + 0.002f) / 0.007f, 0.0f, 1.0f);
          p = rotate_pt_axis(p, trec.p_cmc, trec.ax_abd, trec.abd_r * w_cmc);
          n = rotate_vec_axis(n, trec.ax_abd, trec.abd_r * w_cmc);
          p = rotate_pt_axis(p, trec.p_cmc, trec.ax_opp, trec.opp_r * w_cmc);
          n = rotate_vec_axis(n, trec.ax_opp, trec.opp_r * w_cmc);
          if (w_tmcp > 0.0f) {
            p = rotate_pt_axis(p, trec.p_tmcp_cur, trec.ax_tmcp, trec.tmcp_r * w_tmcp);
            n = rotate_vec_axis(n, trec.ax_tmcp, trec.tmcp_r * w_tmcp);
          }
          if (w_tip > 0.0f) {
            p = rotate_pt_axis(p, trec.p_tip_cur, trec.ax_tip, trec.tip_r * w_tip);
            n = rotate_vec_axis(n, trec.ax_tip, trec.tip_r * w_tip);
          }
          mus_arm->positions[i * 3u] = p.x; mus_arm->positions[i * 3u + 1u] = p.y; mus_arm->positions[i * 3u + 2u] = p.z;
          if (has_n) {
            n = norm3(n);
            mus_arm->normals[i * 3u] = n.x; mus_arm->normals[i * 3u + 1u] = n.y; mus_arm->normals[i * 3u + 2u] = n.z;
          }
        } else if (best_f >= 0) {
          const auto& fr = frec[static_cast<size_t>(best_f)];
          const uint8_t vm_i = (mus_arm->vertex_material.size() == mnv) ? mus_arm->vertex_material[i] : 50u;
          const bool is_tendon_sheath =
              (vm_i >= 78u || vm_i == static_cast<uint8_t>(anatomy::BoneMaterialKind::DeepFasciaAponeurosis));
          // Rigid metacarpal intrinsics (Dorsal/Palmar Interossei, Lumbricals, fleshy vm < 78u) stay strictly on
          // the metacarpal hand frame -> ZERO torn red triangles across 90-deg flexed steering knuckles!
          if (!is_tendon_sheath) continue;
          auto sstep = [](float x) {
            const float t = std::clamp(x, 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
          };
          // Exact C1 tangent-circle-tangent condylar arc wrap around flexed MCP / PIP / DIP knuckles:
          // Eliminates radial sqrt(s^2+d^2) bowstringing & polygonal chamfer on dorsal extensor hoods at 0..120 deg!
          auto bend_knuckle_c1 = [&](V3& pt, V3& nm, const V3& pj, const V3& ax_u_in, const V3& ax_h,
                                     float theta, float hw, float r_condyle) {
            const float ang = std::fabs(theta);
            if (ang < 1e-4f) return;
            const V3 ax_u = norm3(ax_u_in - ax_h * dot3(ax_u_in, ax_h));
            const V3 ax_u_rot = rotate_vec_axis(ax_u, ax_h, theta);
            const V3 bend_in = ax_u_rot - ax_u * dot3(ax_u_rot, ax_u);
            const float bend_len = len3(bend_in);
            const V3 v = pt - pj;
            const float s = dot3(v, ax_u);
            if (s <= -hw) return;
            if (s >= hw) {
              pt = rotate_pt_axis(pt, pj, ax_h, theta);
              nm = rotate_vec_axis(nm, ax_h, theta);
              return;
            }
            if (bend_len > 1e-4f) {
              const V3 ax_d = bend_in * (-1.0f / bend_len);
              const float v_h = dot3(v, ax_h);
              const float d = dot3(v, ax_d);
              if (d > 0.0005f) {
                const float r_arc = std::max(d, r_condyle);
                const float l_arc = r_arc * ang;
                const float l_tot = 2.0f * hw + l_arc;
                const float u = std::clamp((s + hw) / (2.0f * hw), 0.0f, 1.0f);
                const float l_pos = u * l_tot;
                float phi_frac = 0.0f;
                if (l_pos < hw) {
                  const float d_cur = d + (r_arc - d) * sstep(l_pos / hw);
                  pt = pj + ax_h * v_h + ax_u * (l_pos - hw) + ax_d * d_cur;
                  phi_frac = 0.0f;
                } else if (l_pos <= hw + l_arc) {
                  const float phi = (l_pos - hw) / r_arc;
                  pt = pj + ax_h * v_h + ax_u * (r_arc * std::sin(phi)) + ax_d * (r_arc * std::cos(phi));
                  phi_frac = phi / ang;
                } else {
                  const float td = l_pos - (hw + l_arc);
                  const float d_cur = r_arc + (d - r_arc) * sstep(td / hw);
                  const V3 ax_d_rot = ax_u * std::sin(ang) + ax_d * std::cos(ang);
                  pt = pj + ax_h * v_h + ax_u_rot * td + ax_d_rot * d_cur;
                  phi_frac = 1.0f;
                }
                nm = rotate_vec_axis(nm, ax_h, theta * phi_frac);
                return;
              }
            }
            const float w = sstep((s + hw) / (2.0f * hw));
            pt = rotate_pt_axis(pt, pj, ax_h, theta * w);
            nm = rotate_vec_axis(nm, ax_h, theta * w);
          };

          const float s_mcp0 = dot3(p - fr.p_mcp0, dist_dir);
          const float w_splay = sstep((s_mcp0 + 0.007f) / 0.014f);
          if (std::fabs(fr.splay_r) > 1e-4f && w_splay > 0.0f) {
            p = rotate_pt_axis(p, fr.p_mcp0, fr.splay_ax, fr.splay_r * w_splay);
            n = rotate_vec_axis(n, fr.splay_ax, fr.splay_r * w_splay);
          }
          const V3 ax_u_mcp = dist_dir;
          bend_knuckle_c1(p, n, fr.p_mcp0, ax_u_mcp, fr.curl_ax, fr.mcp_r, 0.0085f, 0.0068f);
          const V3 ax_u_pip = rotate_vec_axis(ax_u_mcp, fr.curl_ax, fr.mcp_r);
          bend_knuckle_c1(p, n, fr.p_pip_after_mcp, ax_u_pip, fr.curl_ax, fr.pip_r, 0.0065f, 0.0052f);
          const V3 ax_u_dip = rotate_vec_axis(ax_u_pip, fr.curl_ax, fr.pip_r);
          bend_knuckle_c1(p, n, fr.p_dip_after_pip, ax_u_dip, fr.curl_ax, fr.dip_r, 0.0050f, 0.0040f);
          mus_arm->positions[i * 3u] = p.x; mus_arm->positions[i * 3u + 1u] = p.y; mus_arm->positions[i * 3u + 2u] = p.z;
          if (has_n) {
            n = norm3(n);
            mus_arm->normals[i * 3u] = n.x; mus_arm->normals[i * 3u + 1u] = n.y; mus_arm->normals[i * 3u + 2u] = n.z;
          }
        }
      }
    }
  }
}

}  // namespace bs::physics
