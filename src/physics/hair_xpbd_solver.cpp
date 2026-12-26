// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/hair_xpbd_solver.h"

#include <algorithm>
#include <cmath>

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, -1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

/// Smooth divergence-free-like turbulent gust velocity field so neighboring hair locks flutter organically!
inline V3 eval_turbulent_wind(
    const V3& p,
    const V3& base_wind,
    float turb_01,
    float t_s,
    uint32_t seed) noexcept {
  const float w_speed = len3(base_wind);
  if (w_speed < 1e-4f && turb_01 < 1e-4f) return {0.0f, 0.0f, 0.0f};
  const float ph = static_cast<float>(seed & 0xFFFFu) * 0.00037f;
  const float amp = (0.35f + 0.42f * w_speed) * clamp01(turb_01);
  const float gx = std::sin(p.y * 14.0f + p.z * 9.0f + t_s * 3.1f + ph) *
                   std::cos(p.x * 11.0f - t_s * 1.9f);
  const float gy = std::sin(p.x * 13.0f - p.z * 10.0f + t_s * 2.4f + ph * 1.3f) * 0.55f;
  const float gz = std::cos(p.y * 12.0f + p.x * 10.0f - t_s * 2.8f + ph * 0.7f);
  // Subtle pulsing gust envelope
  const float gust = 0.85f + 0.30f * std::sin(t_s * 1.7f + p.x * 4.5f + p.z * 3.5f);
  return base_wind * gust + V3{gx, gy, gz} * amp;
}

inline float query_head_shell_radius(const HairHeadSphereShell& hs, const V3& dir_unit) noexcept {
  if (!hs.r_grid || hs.n_phi <= 2 || hs.n_theta <= 2) return hs.min_radius_m;
  const float ph = std::atan2(dir_unit.x, dir_unit.z);
  const float th = std::acos(clampf(dir_unit.y, -1.0f, 1.0f));
  const float fp = (ph + kPi) / (2.0f * kPi) * static_cast<float>(hs.n_phi) - 0.5f;
  const float ft = th / kPi * static_cast<float>(hs.n_theta) - 0.5f;
  const int ip0 = (static_cast<int>(std::floor(fp)) % hs.n_phi + hs.n_phi) % hs.n_phi;
  const int ip1 = (ip0 + 1) % hs.n_phi;
  const int it0 = std::clamp(static_cast<int>(std::floor(ft)), 0, hs.n_theta - 1);
  const int it1 = std::clamp(it0 + 1, 0, hs.n_theta - 1);
  const float u = fp - std::floor(fp);
  const float v = clamp01(ft - std::floor(ft));
  const float r00 = hs.r_grid[static_cast<size_t>(it0 * hs.n_phi + ip0)];
  const float r10 = hs.r_grid[static_cast<size_t>(it0 * hs.n_phi + ip1)];
  const float r01 = hs.r_grid[static_cast<size_t>(it1 * hs.n_phi + ip0)];
  const float r11 = hs.r_grid[static_cast<size_t>(it1 * hs.n_phi + ip1)];
  const float r0 = r00 + (r10 - r00) * u;
  const float r1 = r01 + (r11 - r01) * u;
  return r0 + (r1 - r0) * v;
}

/// Projects a strand node cleanly outside the head surface & all neck/shoulder/chest capsules with Coulomb friction!
inline bool resolve_node_collisions(
    V3& p,
    V3& vel,
    const HairCollisionRig& rig,
    float clearance_m) noexcept {
  bool pushed = false;

  // 1. Live Cranium / Face / Ear spherical-heightfield collider (above neck junction)
  const V3 hc = to_v3(rig.head.center);
  if (p.y > hc.y - 0.135f) {
    const V3 d = p - hc;
    const float r = len3(d);
    if (r > 1e-5f) {
      const V3 dir = d * (1.0f / r);
      const float r_lim = query_head_shell_radius(rig.head, dir) + clearance_m;
      if (r < r_lim) {
        p = hc + dir * r_lim;
        const float vn = dot3(vel, dir);
        if (vn < 0.0f) vel = vel - dir * vn;
        vel = vel * 0.78f;  // Scalp/cheek skin friction
        pushed = true;
      }
    }
  }

  // 2. Anatomical Neck, Bilateral Shoulder/Clavicle & Upper-Thorax Capsules
  for (const auto& cap : rig.capsules) {
    const V3 a = to_v3(cap.a);
    const V3 b = to_v3(cap.b);
    const V3 ab = b - a;
    const float ab2 = dot3(ab, ab);
    const float t = (ab2 > 1e-8f) ? clamp01(dot3(p - a, ab) / ab2) : 0.0f;
    const V3 cl = a + ab * t;
    const V3 d = p - cl;
    const float dist = len3(d);
    const float r_lim = cap.radius_m + clearance_m;
    if (dist < r_lim) {
      const V3 n = (dist > 1e-6f) ? (d * (1.0f / dist)) : V3{0.0f, 1.0f, 0.0f};
      p = cl + n * r_lim;
      const float vn = dot3(vel, n);
      if (vn < 0.0f) vel = vel - n * vn;
      vel = vel * (1.0f - clamp01(cap.friction_01));
      pushed = true;
    }
  }
  return pushed;
}

}  // namespace

HairCollisionRig build_hair_collision_rig_from_skeleton(
    const anatomy::ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const std::array<float, 3>& head_center) {
  HairCollisionRig rig{};
  rig.head.center = head_center;
  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  rig.head.min_radius_m = (is_male ? 0.088f : 0.082f) * h_scale;

  // Measure live neck/shoulder landmarks from `Skin_IntegumentTorso` or `Clavicle` / `Cervical` if present!
  float shoulder_half_w = (is_male ? 0.195f : 0.168f) * h_scale;
  float shoulder_y = head_center[1] - 0.245f * h_scale;
  float torso_z = head_center[2] - 0.018f * h_scale;
  for (const auto& part : skel.parts) {
    if (part.positions.empty()) continue;
    if (part.name == "ClavicleL" || part.name == "Clavicle_L" || part.name == "LeftClavicle") {
      float mx = -1e9f, sy = 0.0f, sz = 0.0f;
      size_t cnt = 0u;
      for (size_t i = 0; i + 2u < part.positions.size(); i += 3u) {
        mx = std::max(mx, part.positions[i]);
        sy += part.positions[i + 1u];
        sz += part.positions[i + 2u];
        ++cnt;
      }
      if (cnt > 4u) {
        shoulder_half_w = clampf(mx + 0.025f * h_scale, 0.135f * h_scale, 0.245f * h_scale);
        shoulder_y = sy / static_cast<float>(cnt) - 0.015f * h_scale;
        torso_z = sz / static_cast<float>(cnt) - 0.015f * h_scale;
      }
      break;
    }
  }

  // 1. Cervical Neck Capsule (base of skull -> suprasternal notch)
  rig.capsules.push_back({
      {head_center[0], head_center[1] - 0.105f * h_scale, head_center[2] - 0.014f * h_scale},
      {head_center[0], shoulder_y + 0.010f * h_scale, torso_z - 0.005f * h_scale},
      (is_male ? 0.062f : 0.053f) * h_scale,
      0.24f,
  });

  // 2. Bilateral Shoulder / Trapezius / Deltoid Sloped Capsules (so long waves drape OVER collarbones & shoulders!)
  for (float sx : {1.0f, -1.0f}) {
    rig.capsules.push_back({
        {head_center[0] + sx * 0.055f * h_scale, shoulder_y + 0.020f * h_scale, torso_z - 0.004f * h_scale},
        {head_center[0] + sx * shoulder_half_w, shoulder_y - 0.032f * h_scale, torso_z - 0.014f * h_scale},
        (is_male ? 0.068f : 0.058f) * h_scale,
        0.34f,
    });
  }

  // 3. Upper Thorax / Clavicular Chest-Back Capsule (prevents long ponytail or shoulder locks clipping into back/chest!)
  rig.capsules.push_back({
      {head_center[0] - 0.090f * h_scale, shoulder_y - 0.095f * h_scale, torso_z - 0.006f * h_scale},
      {head_center[0] + 0.090f * h_scale, shoulder_y - 0.095f * h_scale, torso_z - 0.006f * h_scale},
      (is_male ? 0.112f : 0.102f) * h_scale,
      0.32f,
  });

  return rig;
}

HairStrandState init_hair_strand_state(
    const std::vector<std::array<float, 3>>& rest_spine,
    uint32_t seed,
    float stiffness_mult,
    bool pin_second_node) {
  HairStrandState st{};
  st.rest_pos = rest_spine;
  st.pos = rest_spine;
  st.vel.assign(rest_spine.size(), {0.0f, 0.0f, 0.0f});
  st.seg_len.resize(rest_spine.size() > 1u ? (rest_spine.size() - 1u) : 0u, 0.0f);
  for (size_t i = 0; i + 1u < rest_spine.size(); ++i) {
    st.seg_len[i] = std::max(1e-5f, len3(to_v3(rest_spine[i + 1u]) - to_v3(rest_spine[i])));
  }
  st.seed = seed;
  st.stiffness_mult = clampf(stiffness_mult, 0.15f, 3.0f);
  st.pin_second_node = pin_second_node;
  return st;
}

HairPhysicsReport solve_hair_strands_xpbd(
    std::vector<HairStrandState>& strands,
    const HairCollisionRig& rig,
    const HairPhysicsParams& params) {
  HairPhysicsReport rep{};
  if (strands.empty()) return rep;

  const int steps = params.enable_physics ? std::clamp(params.substeps, 1, 64) : 0;
  const float dt = clampf(params.dt_s, 0.002f, 0.040f);
  const float wet = clamp01(params.wetness_01);
  // Wet hair gains +45% effective gravitational weight while softening curl springiness!
  const V3 grav = to_v3(params.gravity_mps2) * (1.0f + 0.45f * wet);
  const V3 wind_base = to_v3(params.wind_mps);
  const float damp = 1.0f - clampf(params.damping_01 + 0.10f * wet, 0.0f, 0.88f);
  const float base_stiff = clampf(params.stiffness_01 * (1.0f - 0.48f * wet), 0.04f, 0.98f);
  const float curl_mem = clamp01(params.curl_retention_01 * (1.0f - 0.55f * wet));

  double tip_disp_sum = 0.0;

  for (auto& st : strands) {
    const size_t n = st.pos.size();
    if (n < 2u || st.rest_pos.size() != n || st.seg_len.size() + 1u != n) continue;
    ++rep.strands_solved;
    rep.total_nodes += n;

    // Precompute rest relative segment vectors (Cosserat local tangent + bend curvature targets!)
    std::vector<V3> rest_seg(n - 1u);
    for (size_t i = 0; i + 1u < n; ++i) {
      rest_seg[i] = to_v3(st.rest_pos[i + 1u]) - to_v3(st.rest_pos[i]);
    }
    std::vector<V3> prev_p(n);

    for (int sub = 0; sub < steps; ++sub) {
      const float t_sub = params.wind_time_s + static_cast<float>(sub) * dt;
      for (size_t i = 0; i < n; ++i) prev_p[i] = to_v3(st.pos[i]);

      // 1. Symplectic Prediction: Gravity + Anisotropic Aerodynamic Wind Drag + Cosserat Curl/Bend Memory
      for (size_t i = 1u; i < n; ++i) {
        if (st.pin_second_node && i == 1u) continue;
        const float u = static_cast<float>(i) / static_cast<float>(n - 1u);
        V3 p = to_v3(st.pos[i]);
        V3 v = to_v3(st.vel[i]);

        // Anisotropic aerodynamic drag: air pushes perpendicular to strand tangent more strongly than along tangent!
        const V3 seg_t = norm3(p - to_v3(st.pos[i - 1u]));
        const V3 w_loc = eval_turbulent_wind(p, wind_base, params.turbulence_01, t_sub, st.seed);
        const V3 v_rel = w_loc - v;
        const V3 v_perp = v_rel - seg_t * dot3(v_rel, seg_t);
        // Drag coefficient scales with exposed tip mobility (wet hair is heavier & resists wind slightly more!)
        const float drag_k = (2.6f - 0.8f * wet) * (0.35f + 0.65f * u);
        const V3 a_wind = v_perp * drag_k + v_rel * (0.28f * drag_k);

        // Gravity scales cleanly along free strand length (soft follicular emergence near scalp)
        const float grav_w = 0.22f + 0.78f * std::pow(u, 0.65f);
        v = (v + (grav * grav_w + a_wind) * dt) * damp;
        p = p + v * dt;

        // Cosserat root-to-tip bend & biological curl memory (stiffer near follicle, fluid near tips!)
        const float local_stiff = clampf((base_stiff + params.root_stiffness_boost * (1.0f - u) * (1.0f - u)) *
                                         st.stiffness_mult * (0.25f + 0.75f * curl_mem), 0.02f, 0.92f);
        const V3 cosserat_tgt = to_v3(st.pos[i - 1u]) + rest_seg[i - 1u];
        // Blend softly toward Cosserat local rest tangent + global rest anchor at root
        const float k_blend = clampf(local_stiff * 0.28f, 0.01f, 0.55f);
        p = p + (cosserat_tgt - p) * k_blend;
        if (i == 1u) {
          p = p + (to_v3(st.rest_pos[1]) - p) * clampf(local_stiff * 0.45f, 0.05f, 0.72f);
        }

        // Optional elastic hairband / ponytail tie ring constraint!
        if (rig.has_tie_ring && rig.tie_pin_node > 0u && i == rig.tie_pin_node) {
          const V3 tc = to_v3(rig.tie_center);
          const V3 dtie = p - tc;
          const float rtie = len3(dtie);
          if (rtie > rig.tie_radius_m && rtie > 1e-6f) {
            p = tc + dtie * (rig.tie_radius_m / rtie);
          }
        }

        st.pos[i] = to_a3(p);
        st.vel[i] = to_a3(v);
      }

      // 2. Follow-the-Leader (FTL) Exact Inextensible Distance Projection + Multi-Body Anatomical Collisions!
      //    Root node 0 stays pinned at scalp follicle; each child node projects onto exact rest `seg_len[i-1]`.
      for (int iter = 0; iter < 2; ++iter) {
        st.pos[0] = st.rest_pos[0];
        if (st.pin_second_node && n > 1u) st.pos[1] = st.rest_pos[1];
        for (size_t i = 1u; i < n; ++i) {
          V3 p_prev = to_v3(st.pos[i - 1u]);
          V3 p_cur  = to_v3(st.pos[i]);
          V3 v_cur  = to_v3(st.vel[i]);
          const V3 diff = p_cur - p_prev;
          const float d = len3(diff);
          const float L0 = st.seg_len[i - 1u];
          if (d > 1e-7f) {
            p_cur = p_prev + diff * (L0 / d);
          } else {
            p_cur = p_prev + rest_seg[i - 1u];
          }
          // Resolve collisions against head surface, neck, clavicles, shoulders & upper thorax!
          if (resolve_node_collisions(p_cur, v_cur, rig, params.strand_clearance_m)) {
            ++rep.collision_pushes;
            // Re-enforce inextensibility after collision push so strands slide smoothly rather than stretch!
            const V3 diff2 = p_cur - p_prev;
            const float d2 = len3(diff2);
            if (d2 > 1e-7f) p_cur = p_prev + diff2 * (L0 / d2);
          }
          st.pos[i] = to_a3(p_cur);
          st.vel[i] = to_a3(v_cur);
        }
      }

      // 3. XPBD velocity update with Follow-the-Leader stability damping (`s_damping = 0.72` prevents tip whip!)
      const float inv_dt = 1.0f / dt;
      for (size_t i = 1u; i < n; ++i) {
        const V3 p_cur = to_v3(st.pos[i]);
        V3 v_new = (p_cur - prev_p[i]) * (inv_dt * 0.72f);
        // Clamp runaway velocities for unconditional numerical stability
        const float vm = len3(v_new);
        if (vm > 8.0f) v_new = v_new * (8.0f / vm);
        st.vel[i] = to_a3(v_new);
      }
    }

    // Audit exact inextensibility strain, tip displacement & finiteness!
    for (size_t i = 0; i < n; ++i) {
      if (!std::isfinite(st.pos[i][0]) || !std::isfinite(st.pos[i][1]) || !std::isfinite(st.pos[i][2])) {
        ++rep.non_finite_nodes;
        st.pos[i] = st.rest_pos[i];
      }
      if (i + 1u < n) {
        const float d = len3(to_v3(st.pos[i + 1u]) - to_v3(st.pos[i]));
        const float strain_pct = std::fabs(d - st.seg_len[i]) / std::max(1e-5f, st.seg_len[i]) * 100.0f;
        rep.max_length_strain_pct = std::max(rep.max_length_strain_pct, strain_pct);
      }
    }
    const float tip_d_mm = len3(to_v3(st.pos.back()) - to_v3(st.rest_pos.back())) * 1000.0f;
    tip_disp_sum += static_cast<double>(tip_d_mm);
    rep.max_tip_displacement_mm = std::max(rep.max_tip_displacement_mm, tip_d_mm);
  }

  if (rep.strands_solved > 0u) {
    rep.mean_tip_displacement_mm = static_cast<float>(tip_disp_sum / static_cast<double>(rep.strands_solved));
  }
  return rep;
}

HairPhysicsReport solve_single_hair_strand_xpbd(
    std::vector<std::array<float, 3>>& in_out_spine,
    const HairCollisionRig& rig,
    const HairPhysicsParams& params,
    uint32_t seed,
    float stiffness_mult) {
  if (in_out_spine.size() < 2u || !params.enable_physics) return {};
  std::vector<HairStrandState> batch;
  batch.push_back(init_hair_strand_state(in_out_spine, seed, stiffness_mult, false));
  const HairPhysicsReport rep = solve_hair_strands_xpbd(batch, rig, params);
  in_out_spine = std::move(batch[0].pos);
  return rep;
}

}  // namespace bs::physics
