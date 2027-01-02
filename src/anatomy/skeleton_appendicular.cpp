// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_sdf_math.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace bs::anatomy::detail {

namespace {

struct FastAABB {
  Vec3 mn{1e9f, 1e9f, 1e9f};
  Vec3 mx{-1e9f, -1e9f, -1e9f};

  void expand(Vec3 p, float pad) noexcept {
    mn.x = std::min(mn.x, p.x - pad); mx.x = std::max(mx.x, p.x + pad);
    mn.y = std::min(mn.y, p.y - pad); mx.y = std::max(mx.y, p.y + pad);
    mn.z = std::min(mn.z, p.z - pad); mx.z = std::max(mx.z, p.z + pad);
  }
  void expand_seg(Vec3 a, Vec3 b, float pad) noexcept {
    expand(a, pad);
    expand(b, pad);
  }
};

inline float aabb_outside_dist_sq(Vec3 p, const FastAABB& b) noexcept {
  const float dx = std::max({b.mn.x - p.x, 0.0f, p.x - b.mx.x});
  const float dy = std::max({b.mn.y - p.y, 0.0f, p.y - b.mx.y});
  const float dz = std::max({b.mn.z - p.z, 0.0f, p.z - b.mx.z});
  return dx * dx + dy * dy + dz * dz;
}

inline bool aabb_can_skip_scaled(
    Vec3 p, const FastAABB& b, float cur_d, float min_aspect = 1.0f) noexcept {
  const float d2 = aabb_outside_dist_sq(p, b);
  if (cur_d <= 0.0f) return d2 > 0.0f;
  return (d2 * (min_aspect * min_aspect)) >= (cur_d * cur_d);
}

struct FastFlatSeg {
  Vec3 a, ba, t_ax, n_ax, w_ax;
  float inv_ba2, inv_rt, inv_rw, min_r;
};

inline FastFlatSeg make_fast_flat(Vec3 a, Vec3 b, Vec3 normal_dir, float r_width, float r_thick) noexcept {
  FastFlatSeg s{};
  s.a = a;
  s.ba = b - a;
  s.inv_ba2 = 1.0f / std::max(dot3(s.ba, s.ba), 1e-10f);
  s.t_ax = norm3(s.ba);
  s.n_ax = norm3(normal_dir - s.t_ax * dot3(normal_dir, s.t_ax));
  s.w_ax = cross3(s.t_ax, s.n_ax);
  s.inv_rt = 1.0f / std::max(r_thick, 1e-5f);
  s.inv_rw = 1.0f / std::max(r_width, 1e-5f);
  s.min_r = std::min(r_thick, r_width);
  return s;
}

inline float eval_fast_flat(Vec3 p, const FastFlatSeg& s) noexcept {
  const Vec3 pa = p - s.a;
  const float h = std::clamp(dot3(pa, s.ba) * s.inv_ba2, 0.0f, 1.0f);
  const Vec3 d = pa - s.ba * h;
  const float dn = dot3(d, s.n_ax) * s.inv_rt;
  const float dw = dot3(d, s.w_ax) * s.inv_rw;
  const float dt = dot3(d, s.t_ax) * s.inv_rt;
  return (std::sqrt(dn * dn + dw * dw + dt * dt) - 1.0f) * s.min_r;
}

struct FastTri {
  Vec3 a, b, c, ba, cb, ac, nor, e0, e1, e2;
  float inv_ba2, inv_cb2, inv_ac2, inv_n2;
};

inline FastTri make_fast_tri(Vec3 a, Vec3 b, Vec3 c) noexcept {
  FastTri t{};
  t.a = a; t.b = b; t.c = c;
  t.ba = b - a; t.cb = c - b; t.ac = a - c;
  t.inv_ba2 = 1.0f / std::max(dot3(t.ba, t.ba), 1e-10f);
  t.inv_cb2 = 1.0f / std::max(dot3(t.cb, t.cb), 1e-10f);
  t.inv_ac2 = 1.0f / std::max(dot3(t.ac, t.ac), 1e-10f);
  t.nor = cross3(t.ba, t.ac);
  t.inv_n2 = 1.0f / std::max(dot3(t.nor, t.nor), 1e-10f);
  t.e0 = cross3(t.ba, t.nor);
  t.e1 = cross3(t.cb, t.nor);
  t.e2 = cross3(t.ac, t.nor);
  return t;
}

inline float eval_fast_tri(Vec3 p, const FastTri& t) noexcept {
  const Vec3 pa = p - t.a, pb = p - t.b, pc = p - t.c;
  const float s = signf(dot3(t.e0, pa)) + signf(dot3(t.e1, pb)) + signf(dot3(t.e2, pc));
  if (s < 2.0f) {
    const float t0 = std::clamp(dot3(t.ba, pa) * t.inv_ba2, 0.0f, 1.0f);
    const Vec3 d0 = t.ba * t0 - pa;
    const float t1 = std::clamp(dot3(t.cb, pb) * t.inv_cb2, 0.0f, 1.0f);
    const Vec3 d1 = t.cb * t1 - pb;
    const float t2 = std::clamp(dot3(t.ac, pc) * t.inv_ac2, 0.0f, 1.0f);
    const Vec3 d2 = t.ac * t2 - pc;
    return std::sqrt(std::min({dot3(d0, d0), dot3(d1, d1), dot3(d2, d2)}));
  }
  const float dp = dot3(t.nor, pa);
  return std::sqrt((dp * dp) * t.inv_n2);
}

struct FastWaistedSeg {
  Vec3 a, ba;
  float inv_ba2, r0, dr, r_mid;
};

inline FastWaistedSeg make_fast_waisted(Vec3 a, Vec3 b, float r0, float r_mid, float r1) noexcept {
  const Vec3 ba = b - a;
  return {a, ba, 1.0f / std::max(dot3(ba, ba), 1e-10f), r0, r1 - r0, r_mid};
}

inline float eval_fast_waisted(Vec3 p, const FastWaistedSeg& s) noexcept {
  const Vec3 pa = p - s.a;
  const float h = std::clamp(dot3(pa, s.ba) * s.inv_ba2, 0.0f, 1.0f);
  const float r_lin = s.r0 + s.dr * h;
  const float waist_w = 4.0f * h * (1.0f - h);
  const float r = r_lin * (1.0f - waist_w) + s.r_mid * waist_w;
  return len3(pa - s.ba * h) - r;
}

inline bool vec3_eq(Vec3 a, Vec3 b) noexcept {
  return a.x == b.x && a.y == b.y && a.z == b.z;
}

struct ScapulaCache {
  bool valid = false;
  float hs = 0.0f;
  Vec3 glen{}, acr{}, t2{}, t7{};
  Vec3 sup_ang{}, med_spine{}, inf_ang{}, neck{}, cor_elbow{}, cor_tip{};
  std::array<FastTri, 6> tris{};
  FastFlatSeg sp0{}, sp1{}, sp2{};
};

const ScapulaCache& get_scapula_cache(const SkeletalLayout& L) noexcept {
  thread_local ScapulaCache c{};
  const Vec3 t2 = L.spine[15].center;
  const Vec3 t7 = L.spine[10].center;
  if (c.valid && c.hs == L.h_scale && vec3_eq(c.glen, L.glenoid_r) &&
      vec3_eq(c.acr, L.acromion_r) && vec3_eq(c.t2, t2) && vec3_eq(c.t7, t7)) {
    return c;
  }
  c = ScapulaCache{};
  c.valid = true;
  const float hs = L.h_scale;
  c.hs = hs; c.glen = L.glenoid_r; c.acr = L.acromion_r; c.t2 = t2; c.t7 = t7;
  const float rib_back_z = t2.z - 0.044f * hs;
  c.sup_ang = {0.062f * hs, t2.y + 0.014f * hs, rib_back_z - 0.004f * hs};
  c.med_spine = {0.056f * hs, t2.y - 0.022f * hs, rib_back_z - 0.014f * hs};
  c.inf_ang = {0.068f * hs, t7.y - 0.012f * hs, t7.z - 0.046f * hs};
  const Vec3 lat_mid{c.glen.x - 0.018f * hs, 0.5f * (c.glen.y + c.inf_ang.y),
                     0.5f * (c.glen.z + c.inf_ang.z) - 0.012f * hs};
  c.neck = {c.glen.x - 0.014f * hs, c.glen.y, c.glen.z - 0.008f * hs};
  const Vec3 blade_ctr{0.5f * (c.med_spine.x + c.neck.x), 0.5f * (c.med_spine.y + lat_mid.y),
                       0.5f * (c.med_spine.z + lat_mid.z) - 0.008f * hs};
  c.tris[0] = make_fast_tri(c.sup_ang, c.med_spine, blade_ctr);
  c.tris[1] = make_fast_tri(c.sup_ang, blade_ctr, c.neck);
  c.tris[2] = make_fast_tri(c.med_spine, c.inf_ang, blade_ctr);
  c.tris[3] = make_fast_tri(blade_ctr, c.inf_ang, lat_mid);
  c.tris[4] = make_fast_tri(blade_ctr, lat_mid, c.neck);
  c.tris[5] = make_fast_tri(c.sup_ang, c.neck, c.med_spine);

  const Vec3 sp_mid{0.55f * c.med_spine.x + 0.45f * c.acr.x, 0.45f * c.med_spine.y + 0.55f * c.acr.y,
                    c.med_spine.z - 0.018f * hs};
  const Vec3 acr_post{c.acr.x + 0.004f * hs, c.acr.y - 0.002f * hs, c.acr.z - 0.022f * hs};
  c.sp0 = make_fast_flat(c.med_spine, sp_mid, {0.0f, 0.92f, 0.38f}, 0.011f * hs, 0.0042f * hs);
  c.sp1 = make_fast_flat(sp_mid, acr_post, {0.0f, 0.92f, 0.38f}, 0.012f * hs, 0.0045f * hs);
  c.sp2 = make_fast_flat(acr_post, c.acr + Vec3{0.006f * hs, 0.0f, 0.012f * hs},
                         {0.0f, 1.0f, 0.0f}, 0.011f * hs, 0.0044f * hs);
  c.cor_elbow = {c.neck.x - 0.006f * hs, c.neck.y + 0.018f * hs, c.neck.z + 0.014f * hs};
  c.cor_tip = {c.neck.x + 0.006f * hs, c.neck.y + 0.014f * hs, c.neck.z + 0.032f * hs};
  return c;
}

struct ClavicleCache {
  bool valid = false;
  float hs = 0.0f;
  Vec3 p0{}, acr{};
  Vec3 p1{}, p2{}, p3{};
  FastFlatSeg lat_seg{};
};

const ClavicleCache& get_clavicle_cache(const SkeletalLayout& L) noexcept {
  thread_local ClavicleCache c{};
  if (c.valid && c.hs == L.h_scale && vec3_eq(c.p0, L.sternoclavicular_r) && vec3_eq(c.acr, L.acromion_r)) {
    return c;
  }
  c = ClavicleCache{};
  c.valid = true;
  const float hs = L.h_scale;
  c.hs = hs; c.p0 = L.sternoclavicular_r; c.acr = L.acromion_r;
  const Vec3 p4 = c.acr + Vec3{-0.004f * hs, 0.003f * hs, 0.008f * hs};
  c.p1 = lerp3(c.p0, p4, 0.28f) + Vec3{0.0f, 0.005f * hs, 0.018f * hs};
  c.p2 = lerp3(c.p0, p4, 0.56f) + Vec3{0.0f, 0.008f * hs, 0.012f * hs};
  c.p3 = lerp3(c.p0, p4, 0.80f) + Vec3{0.0f, 0.006f * hs, -0.008f * hs};
  c.lat_seg = make_fast_flat(c.p3, p4, {0.0f, 1.0f, 0.0f}, 0.0092f * hs, 0.0048f * hs);
  return c;
}

struct ForearmCache {
  bool valid = false;
  float hs = 0.0f;
  Vec3 elbow{}, wrist{};
  Vec3 olecranon{}, ulna_neck{}, ulna_cor{}, ulna_mid{}, ulna_dist{}, ulna_styl{};
  Vec3 rad_head{}, rad_tub{}, rad_mid{}, rad_dist{}, rad_styl{};
  FastFlatSeg rad_flare{};
  FastAABB rad_box{};
  float rad_aspect = 0.5f;
};

const ForearmCache& get_forearm_cache(const SkeletalLayout& L) noexcept {
  thread_local ForearmCache c{};
  if (c.valid && c.hs == L.h_scale && vec3_eq(c.elbow, L.elbow_r) && vec3_eq(c.wrist, L.wrist_r)) {
    return c;
  }
  c = ForearmCache{};
  c.valid = true;
  const float hs = L.h_scale;
  c.hs = hs; c.elbow = L.elbow_r; c.wrist = L.wrist_r;
  const Vec3 down = norm3(c.wrist - c.elbow);
  const Vec3 lat{1.0f, 0.0f, 0.0f};
  const Vec3 ant{0.0f, 0.0f, 1.0f};

  c.olecranon = c.elbow - lat * (0.007f * hs) - down * (0.009f * hs) - ant * (0.013f * hs);
  c.ulna_neck = c.elbow - lat * (0.009f * hs) + down * (0.024f * hs) - ant * (0.003f * hs);
  c.ulna_cor = c.elbow - lat * (0.007f * hs) + down * (0.014f * hs) + ant * (0.010f * hs);
  c.ulna_mid = lerp3(c.ulna_neck, c.wrist, 0.50f) - lat * (0.011f * hs) - ant * (0.004f * hs);
  c.ulna_dist = c.wrist - lat * (0.014f * hs) - down * (0.004f * hs) - ant * (0.002f * hs);
  c.ulna_styl = c.ulna_dist - lat * (0.004f * hs) + down * (0.008f * hs);

  c.rad_head = c.elbow + lat * (0.011f * hs) + down * (0.015f * hs) + ant * (0.004f * hs);
  c.rad_tub = c.rad_head + down * (0.022f * hs) - lat * (0.002f * hs) + ant * (0.003f * hs);
  c.rad_mid = lerp3(c.rad_tub, c.wrist, 0.50f) + lat * (0.017f * hs) + ant * (0.003f * hs);
  c.rad_dist = c.wrist + lat * (0.008f * hs) + ant * (0.001f * hs);
  c.rad_styl = c.rad_dist + lat * (0.012f * hs) + down * (0.009f * hs);
  c.rad_flare = make_fast_flat(c.rad_dist - lat * (0.006f * hs), c.rad_dist + lat * (0.011f * hs),
                               ant, 0.0082f * hs, 0.0062f * hs);
  c.rad_box.expand(c.rad_head, 0.0095f * hs);
  c.rad_box.expand(c.rad_tub, 0.0080f * hs);
  c.rad_box.expand(c.rad_mid, 0.0070f * hs);
  c.rad_box.expand_seg(c.rad_dist - lat * (0.006f * hs), c.rad_dist + lat * (0.011f * hs), 0.010f * hs);
  c.rad_box.expand(c.rad_styl, 0.006f * hs);
  c.rad_aspect = 0.0045f / 0.0088f;
  return c;
}

struct HandCache {
  bool valid = false;
  float hs = 0.0f;
  Vec3 w{}, hand_center{};
  Vec3 x_rad{}, y_dist{}, z_ortho{};
  std::array<Vec3, 8> carp_c{}, carp_r{};
  std::array<FastWaistedSeg, 3> thumb{};
  FastAABB thumb_box{};
  std::array<std::array<FastWaistedSeg, 4>, 4> fingers{};
  std::array<FastAABB, 4> finger_box{};
};

const HandCache& get_hand_cache(const SkeletalLayout& L) noexcept {
  thread_local HandCache c{};
  if (c.valid && c.hs == L.h_scale && vec3_eq(c.w, L.wrist_r) && vec3_eq(c.hand_center, L.hand_center_r)) {
    return c;
  }
  c = HandCache{};
  c.valid = true;
  const float hs = L.h_scale;
  c.hs = hs; c.w = L.wrist_r; c.hand_center = L.hand_center_r;
  c.y_dist = norm3(c.hand_center - c.w);
  const Vec3 z_palm = norm3({-0.38f, 0.0f, 0.925f});
  c.x_rad = norm3(cross3(z_palm, c.y_dist));
  c.z_ortho = norm3(cross3(c.y_dist, c.x_rad));

  struct CarpalDef { float x, y, z, rx, ry, rz; };
  constexpr CarpalDef kCarpals[8] = {
      { 0.0155f, 0.012f,  0.0010f, 0.0056f, 0.0064f, 0.0046f},
      { 0.0035f, 0.011f, -0.0015f, 0.0054f, 0.0054f, 0.0046f},
      {-0.0085f, 0.012f, -0.0010f, 0.0052f, 0.0052f, 0.0045f},
      {-0.0130f, 0.014f,  0.0062f, 0.0038f, 0.0042f, 0.0042f},
      { 0.0205f, 0.024f,  0.0045f, 0.0056f, 0.0058f, 0.0050f},
      { 0.0100f, 0.024f, -0.0005f, 0.0048f, 0.0050f, 0.0046f},
      { 0.0000f, 0.025f, -0.0015f, 0.0058f, 0.0072f, 0.0054f},
      {-0.0115f, 0.024f,  0.0020f, 0.0056f, 0.0062f, 0.0054f},
  };
  for (int i = 0; i < 8; ++i) {
    c.carp_c[static_cast<size_t>(i)] = {kCarpals[i].x * hs, kCarpals[i].y * hs, kCarpals[i].z * hs};
    c.carp_r[static_cast<size_t>(i)] = {kCarpals[i].rx * hs, kCarpals[i].ry * hs, kCarpals[i].rz * hs};
  }

  auto make_jointed = [&](Vec3 j0, Vec3 j1, float r_base, float r_mid, float r_head, FastAABB& box) {
    const Vec3 dir = norm3(j1 - j0);
    const float len = len3(j1 - j0);
    const float inset0 = std::min(len * 0.35f, r_base + 0.5f * 0.0014f * hs);
    const float inset1 = std::min(len * 0.35f, r_head + 0.5f * 0.0014f * hs);
    const Vec3 a = j0 + dir * inset0;
    const Vec3 b = j1 - dir * inset1;
    box.expand_seg(a, b, std::max({r_base, r_mid, r_head}));
    return make_fast_waisted(a, b, r_base, r_mid, r_head);
  };

  const Vec3 j_cmc{0.0225f * hs, 0.029f * hs, 0.0065f * hs};
  const Vec3 j_mcp{0.0475f * hs, 0.072f * hs, 0.0190f * hs};
  const Vec3 j_ip  = j_mcp + Vec3{0.0140f * hs, 0.0320f * hs, 0.0060f * hs};
  const Vec3 j_tip = j_ip  + Vec3{0.0075f * hs, 0.0245f * hs, 0.0055f * hs};
  c.thumb[0] = make_jointed(j_cmc, j_mcp, 0.0056f * hs, 0.0040f * hs, 0.0054f * hs, c.thumb_box);
  c.thumb[1] = make_jointed(j_mcp, j_ip,  0.0049f * hs, 0.0034f * hs, 0.0044f * hs, c.thumb_box);
  c.thumb[2] = make_jointed(j_ip,  j_tip, 0.0040f * hs, 0.0029f * hs, 0.0036f * hs, c.thumb_box);

  struct FingerSpec {
    float x_base, x_knuckle, mc_len, p_len, m_len, d_len, r_scale, flex_z;
  };
  constexpr FingerSpec kFingers[4] = {
      { 0.0115f,  0.0205f, 0.068f, 0.042f, 0.026f, 0.019f, 0.96f, 0.0045f},
      { 0.0005f,  0.0050f, 0.070f, 0.047f, 0.030f, 0.020f, 1.00f, 0.0055f},
      {-0.0095f, -0.0108f, 0.064f, 0.044f, 0.028f, 0.019f, 0.94f, 0.0065f},
      {-0.0185f, -0.0255f, 0.056f, 0.035f, 0.022f, 0.017f, 0.84f, 0.0075f},
  };
  for (int f = 0; f < 4; ++f) {
    const auto& fs = kFingers[f];
    const float rs = fs.r_scale * hs;
    const float z_arch = (f == 0 || f == 3) ? 0.0025f * hs : 0.0f;
    const Vec3 f_cmc{fs.x_base * hs, 0.031f * hs, z_arch};
    const Vec3 f_mcp{fs.x_knuckle * hs, (0.031f + fs.mc_len) * hs, z_arch + 0.001f * hs};
    const float fan_x = (fs.x_knuckle - fs.x_base) * 0.28f;
    const Vec3 f_pip = f_mcp + Vec3{fan_x * 0.6f * hs, fs.p_len * hs, fs.flex_z * hs};
    const Vec3 f_dip = f_pip + Vec3{fan_x * 0.3f * hs, fs.m_len * hs, fs.flex_z * 1.4f * hs};
    const Vec3 f_tip = f_dip + Vec3{fan_x * 0.1f * hs, fs.d_len * hs, fs.flex_z * 1.1f * hs};
    auto& fb = c.finger_box[static_cast<size_t>(f)];
    auto& fg = c.fingers[static_cast<size_t>(f)];
    fg[0] = make_jointed(f_cmc, f_mcp, 0.0044f * rs, 0.0031f * rs, 0.0050f * rs, fb);
    fg[1] = make_jointed(f_mcp, f_pip, 0.0043f * rs, 0.0030f * rs, 0.0039f * rs, fb);
    fg[2] = make_jointed(f_pip, f_dip, 0.0036f * rs, 0.0025f * rs, 0.0033f * rs, fb);
    fg[3] = make_jointed(f_dip, f_tip, 0.0030f * rs, 0.0021f * rs, 0.0027f * rs, fb);
  }
  return c;
}

struct LowerLegCache {
  bool valid = false;
  float hs = 0.0f;
  Vec3 tib_top{}, ankle{};
  Vec3 fib_head{}, fib_dist{}, lat_mall{};
  FastWaistedSeg tib_shaft{}, fib_shaft{};
  FastAABB fib_box{};
  float fib_aspect = 0.78f;
};

const LowerLegCache& get_lower_leg_cache(const SkeletalLayout& L) noexcept {
  thread_local LowerLegCache c{};
  if (c.valid && c.hs == L.h_scale && vec3_eq(c.tib_top, L.tibia_top_r) && vec3_eq(c.ankle, L.ankle_r)) {
    return c;
  }
  c = LowerLegCache{};
  c.valid = true;
  const float hs = L.h_scale;
  c.hs = hs; c.tib_top = L.tibia_top_r; c.ankle = L.ankle_r;
  const Vec3 tib_neck = c.tib_top + Vec3{0.0f, -0.048f * hs, 0.002f * hs};
  const Vec3 tib_dist = c.ankle + Vec3{-0.002f * hs, 0.008f * hs, 0.001f * hs};
  c.tib_shaft = make_fast_waisted(tib_neck, tib_dist, 0.0132f * hs, 0.0108f * hs, 0.0155f * hs);

  c.fib_head = c.tib_top + Vec3{0.026f * hs, -0.020f * hs, -0.013f * hs};
  c.fib_dist = c.ankle + Vec3{0.0215f * hs, 0.006f * hs, -0.007f * hs};
  c.lat_mall = c.ankle + Vec3{0.0210f * hs, -0.0135f * hs, -0.008f * hs};
  c.fib_shaft = make_fast_waisted(c.fib_head + Vec3{0.0f, -0.006f * hs, 0.0f}, c.fib_dist,
                                  0.0072f * hs, 0.0049f * hs, 0.0068f * hs);
  c.fib_box.expand(c.fib_head, 0.0120f * hs);
  c.fib_box.expand(c.fib_dist, 0.0080f * hs);
  c.fib_box.expand(c.lat_mall, 0.0075f * hs);
  c.fib_aspect = 0.0092f / 0.0115f;
  return c;
}

struct FootCache {
  bool valid = false;
  float hs = 0.0f;
  double arch_drop_mm = 0.0, ray1_deg = 0.0;
  float arch_h = 0.0f;
  Vec3 talus_dome{}, talus_head{}, calc_heel{}, calc_ant{}, nav_c{}, cub_c{}, cun_m{}, cun_i{}, cun_l{};
  FastAABB tarsal_box{};
  float tarsal_aspect = 0.58f;
  std::array<FastWaistedSeg, 3> hallux{};
  FastAABB hallux_box{};
  std::array<std::array<FastWaistedSeg, 4>, 4> toes{};
  std::array<FastAABB, 4> toe_box{};
  Vec3 mt5_styloid{};
};

const FootCache& get_foot_cache(const SkeletalLayout& L) noexcept {
  thread_local FootCache c{};
  if (c.valid && c.hs == L.h_scale && c.arch_drop_mm == L.m.foot.arch_height_drop_mm &&
      c.ray1_deg == L.m.foot.first_ray_angle_deg) {
    return c;
  }
  c = FootCache{};
  c.valid = true;
  const float hs = L.h_scale;
  c.hs = hs;
  c.arch_drop_mm = L.m.foot.arch_height_drop_mm;
  c.ray1_deg = L.m.foot.first_ray_angle_deg;
  const float arch_drop_m = static_cast<float>(c.arch_drop_mm * 1e-3);
  c.arch_h = std::max(0.005f * hs, 0.023f * hs - arch_drop_m * 0.65f);
  const float ray1_rad = static_cast<float>(c.ray1_deg * (kPi / 180.0));
  const float ray1_medial_dx = -std::sin(ray1_rad) * 0.060f * hs;

  c.talus_dome = {0.0f, 0.056f * hs, 0.002f * hs};
  c.talus_head = {-0.011f * hs, 0.026f * hs + c.arch_h * 0.65f, 0.036f * hs};
  c.calc_heel = {0.002f * hs, 0.020f * hs, -0.044f * hs};
  c.calc_ant = {0.006f * hs, 0.027f * hs + c.arch_h * 0.25f, 0.024f * hs};
  c.nav_c = {-0.013f * hs, 0.022f * hs + c.arch_h * 0.72f, 0.052f * hs};
  c.cub_c = {0.019f * hs, 0.018f * hs + c.arch_h * 0.22f, 0.049f * hs};
  c.cun_m = {-0.021f * hs, 0.019f * hs + c.arch_h * 0.65f, 0.068f * hs};
  c.cun_i = {-0.007f * hs, 0.022f * hs + c.arch_h * 0.70f, 0.067f * hs};
  c.cun_l = { 0.005f * hs, 0.020f * hs + c.arch_h * 0.52f, 0.066f * hs};
  c.tarsal_box.expand(c.talus_dome, 0.0190f * hs);
  c.tarsal_box.expand(c.talus_head, 0.0125f * hs);
  c.tarsal_box.expand(c.calc_heel + Vec3{0.0f, -0.002f * hs, -0.006f * hs}, 0.0190f * hs);
  c.tarsal_box.expand(c.calc_ant, 0.0155f * hs);
  c.tarsal_box.expand(c.nav_c, 0.0140f * hs);
  c.tarsal_box.expand(c.cub_c, 0.0135f * hs);
  c.tarsal_box.expand(c.cun_m, 0.0110f * hs);
  c.tarsal_box.expand(c.cun_i, 0.0100f * hs);
  c.tarsal_box.expand(c.cun_l, 0.0100f * hs);
  c.tarsal_aspect = 0.0080f / 0.0135f;

  auto make_pedal = [&](Vec3 j0, Vec3 j1, float r0, float rm, float r1, FastAABB& box) {
    const Vec3 dir = norm3(j1 - j0);
    const float len = len3(j1 - j0);
    const float inset0 = std::min(len * 0.35f, r0 + 0.5f * 0.0014f * hs);
    const float inset1 = std::min(len * 0.35f, r1 + 0.5f * 0.0014f * hs);
    const Vec3 a = j0 + dir * inset0;
    const Vec3 b = j1 - dir * inset1;
    box.expand_seg(a, b, std::max({r0, rm, r1}));
    return make_fast_waisted(a, b, r0, rm, r1);
  };

  const Vec3 h_tmt{-0.022f * hs, 0.018f * hs + c.arch_h * 0.55f, 0.075f * hs};
  const Vec3 h_mtp{-0.022f * hs + ray1_medial_dx, 0.0115f * hs, 0.141f * hs};
  const Vec3 h_ip  = h_mtp + Vec3{0.0010f * hs, -0.0010f * hs, 0.031f * hs};
  const Vec3 h_tip = h_ip  + Vec3{0.0005f * hs, -0.0015f * hs, 0.023f * hs};
  c.hallux[0] = make_pedal(h_tmt, h_mtp, 0.0078f * hs, 0.0056f * hs, 0.0082f * hs, c.hallux_box);
  c.hallux[1] = make_pedal(h_mtp, h_ip,  0.0064f * hs, 0.0046f * hs, 0.0056f * hs, c.hallux_box);
  c.hallux[2] = make_pedal(h_ip,  h_tip, 0.0048f * hs, 0.0036f * hs, 0.0044f * hs, c.hallux_box);

  struct ToeSpec {
    float x_base, x_head, z_base, z_head, arch_w, p_len, m_len, d_len, r_scale;
  };
  constexpr ToeSpec kToes[4] = {
      {-0.007f, -0.008f, 0.073f, 0.146f, 0.62f, 0.026f, 0.015f, 0.011f, 1.00f},
      { 0.005f,  0.007f, 0.072f, 0.141f, 0.45f, 0.024f, 0.014f, 0.010f, 0.94f},
      { 0.016f,  0.021f, 0.069f, 0.134f, 0.28f, 0.021f, 0.012f, 0.010f, 0.88f},
      { 0.026f,  0.034f, 0.063f, 0.124f, 0.14f, 0.019f, 0.011f, 0.009f, 0.84f},
  };
  for (int t = 0; t < 4; ++t) {
    const auto& ts = kToes[t];
    const float rs = ts.r_scale * hs;
    const Vec3 j_tmt{ts.x_base * hs, 0.014f * hs + c.arch_h * ts.arch_w, ts.z_base * hs};
    const Vec3 j_mtp{ts.x_head * hs, 0.0090f * hs, ts.z_head * hs};
    const Vec3 j_pip = j_mtp + Vec3{0.001f * hs, 0.0012f * hs, ts.p_len * hs};
    const Vec3 j_dip = j_pip + Vec3{0.0f, -0.0010f * hs, ts.m_len * hs};
    const Vec3 j_tip = j_dip + Vec3{0.0f, -0.0018f * hs, ts.d_len * hs};
    auto& tb = c.toe_box[static_cast<size_t>(t)];
    auto& tg = c.toes[static_cast<size_t>(t)];
    tg[0] = make_pedal(j_tmt, j_mtp, 0.0050f * rs, 0.0033f * rs, 0.0052f * rs, tb);
    if (t == 3) {
      c.mt5_styloid = j_tmt + Vec3{0.006f * hs, -0.002f * hs, -0.006f * hs};
      tb.expand(c.mt5_styloid, 0.0058f * hs);
    }
    tg[1] = make_pedal(j_mtp, j_pip, 0.0040f * rs, 0.0027f * rs, 0.0035f * rs, tb);
    tg[2] = make_pedal(j_pip, j_dip, 0.0032f * rs, 0.0023f * rs, 0.0028f * rs, tb);
    tg[3] = make_pedal(j_dip, j_tip, 0.0026f * rs, 0.0019f * rs, 0.0024f * rs, tb);
  }
  return c;
}

}  // namespace

// ============================================================================
// 1. Pectoral Girdle: Right Scapula (watertight blade + spine/acromion/coracoid/glenoid)
//    & Right S-Curved Clavicle (left side mirrored cleanly in skeleton_mesh.cpp)
// ============================================================================

float eval_scapula_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const auto& sc = get_scapula_cache(L);

  // Watertight 6-triangle concave scapular blade (subscapular fossa — ZERO spurious holes!)
  float d_blade = eval_fast_tri(p, sc.tris[0]);
  d_blade = std::min(d_blade, eval_fast_tri(p, sc.tris[1]));
  d_blade = std::min(d_blade, eval_fast_tri(p, sc.tris[2]));
  d_blade = std::min(d_blade, eval_fast_tri(p, sc.tris[3]));
  d_blade = std::min(d_blade, eval_fast_tri(p, sc.tris[4]));
  d_blade = std::min(d_blade, eval_fast_tri(p, sc.tris[5]));
  float d = d_blade - 0.0036f * hs;

  // Thickened medial & lateral borders + inferior angle
  d = smin(d, sd_tapered_capsule(p, sc.sup_ang, sc.med_spine, 0.0045f * hs, 0.0048f * hs), 0.004f);
  d = smin(d, sd_tapered_capsule(p, sc.med_spine, sc.inf_ang, 0.0048f * hs, 0.0055f * hs), 0.004f);
  d = smin(d, sd_tapered_capsule(p, sc.inf_ang, sc.neck, 0.0058f * hs, 0.0110f * hs), 0.006f);

  // Prominent Scapular Spine rising posteriorly from medial border up & out into overhanging Acromion!
  d = smin(d, eval_fast_flat(p, sc.sp0), 0.005f);
  d = smin(d, eval_fast_flat(p, sc.sp1), 0.005f);
  d = smin(d, eval_fast_flat(p, sc.sp2), 0.004f);

  // Anterior Coracoid Process hooking forward medial to humeral head
  d = smin(d, sd_tapered_capsule(p, sc.neck, sc.cor_elbow, 0.0065f * hs, 0.0055f * hs), 0.003f);
  d = smin(d, sd_tapered_capsule(p, sc.cor_elbow, sc.cor_tip, 0.0055f * hs, 0.0042f * hs), 0.0025f);

  // Pear-shaped Glenoid Cavity socket facing laterally toward humeral head
  d = smin(d, sd_ellipsoid(p, sc.glen, {0.009f * hs, 0.016f * hs, 0.012f * hs}), 0.005f);
  d = smax(d, -sd_sphere(p, L.humerus_head_r, 0.0225f * hs), 0.002f);

  return d;
}

float eval_clavicle_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const auto& cc = get_clavicle_cache(L);
  float d = sd_tapered_capsule(p, cc.p0, cc.p1, 0.0082f * hs, 0.0062f * hs);
  d = smin(d, sd_capsule(p, cc.p1, cc.p2, 0.0058f * hs), 0.004f);
  d = smin(d, sd_capsule(p, cc.p2, cc.p3, 0.0058f * hs), 0.004f);
  d = smin(d, eval_fast_flat(p, cc.lat_seg), 0.004f);
  return d;
}

// ============================================================================
// 2. Right Upper Limb: Humerus, Ulna & Radius (Forearm), and 27-Bone Hand
// ============================================================================

float eval_humerus_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 head = L.humerus_head_r;
  const Vec3 elbow = L.elbow_r;
  const Vec3 shaft_top = head + Vec3{0.011f * hs, -0.018f * hs, 0.0f};
  const Vec3 shaft_mid = lerp3(shaft_top, elbow, 0.45f) + Vec3{0.004f * hs, 0.0f, -0.002f * hs};
  const Vec3 distal_top = lerp3(shaft_top, elbow, 0.88f);

  // Spherical humeral head + greater/lesser tubercles
  float d = sd_sphere(p, head, 0.0215f * hs);
  d = smin(d, sd_sphere(p, head + Vec3{0.014f * hs, 0.003f * hs, -0.002f * hs}, 0.0125f * hs), 0.005f);  // Greater tubercle
  d = smin(d, sd_sphere(p, head + Vec3{0.005f * hs, -0.002f * hs, 0.013f * hs}, 0.0095f * hs), 0.004f);  // Lesser tubercle

  // Waisted diaphysis + sleek anatomical deltoid tuberosity ridge (not an exaggerated bump!)
  d = smin(d, sd_waisted_bone(p, shaft_top, distal_top, 0.0135f * hs, 0.0095f * hs, 0.0120f * hs), 0.006f);
  d = smin(d, sd_tapered_capsule(p, lerp3(shaft_top, elbow, 0.34f) + Vec3{0.0055f * hs, 0.0f, 0.001f * hs},
                                 shaft_mid + Vec3{0.0045f * hs, -0.012f * hs, 0.002f * hs},
                                 0.0058f * hs, 0.0042f * hs), 0.007f);

  // Flared distal humerus: medial & lateral epicondyles, trochlea (medial) & capitulum (lateral)
  const Vec3 med_epi = elbow + Vec3{-0.024f * hs, 0.008f * hs, -0.002f * hs};
  const Vec3 lat_epi = elbow + Vec3{0.022f * hs, 0.009f * hs, -0.001f * hs};
  const Vec3 trochlea = elbow + Vec3{-0.007f * hs, -0.003f * hs, 0.003f * hs};
  const Vec3 capitulum = elbow + Vec3{0.011f * hs, -0.003f * hs, 0.004f * hs};

  d = smin(d, sd_tapered_capsule(p, distal_top, med_epi, 0.010f * hs, 0.0075f * hs), 0.005f);
  d = smin(d, sd_tapered_capsule(p, distal_top, lat_epi, 0.010f * hs, 0.0072f * hs), 0.005f);
  d = smin(d, sd_capsule(p, trochlea + Vec3{-0.006f * hs, 0.0f, 0.0f}, capitulum + Vec3{0.003f * hs, 0.0f, 0.0f},
                         0.0092f * hs), 0.004f);
  d = smin(d, sd_sphere(p, capitulum, 0.0098f * hs), 0.003f);

  // Carve shallow anatomical Olecranon Fossa & Coronoid Fossa (preserving intact supratrochlear bone wall!)
  d = smax(d, -sd_sphere(p, elbow + Vec3{-0.003f * hs, 0.014f * hs, -0.0155f * hs}, 0.0090f * hs), 0.0025f);
  d = smax(d, -sd_sphere(p, elbow + Vec3{-0.003f * hs, 0.013f * hs,  0.0155f * hs}, 0.0072f * hs), 0.0025f);
  return d;
}

float eval_forearm_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const auto& fc = get_forearm_cache(L);
  const Vec3 elbow = fc.elbow;

  // --- 1. ULNA (Medial bone: hooked olecranon wrapping behind trochlea, tapering to distal styloid) ---
  float d_ulna = sd_tapered_capsule(p, fc.olecranon, fc.ulna_neck, 0.0092f * hs, 0.0082f * hs);
  d_ulna = smin(d_ulna, sd_tapered_capsule(p, fc.ulna_neck, fc.ulna_cor, 0.0075f * hs, 0.0055f * hs), 0.003f);
  // Carve concave trochlear notch on anterior face of olecranon
  d_ulna = smax(d_ulna, -sd_sphere(p, elbow + Vec3{-0.007f * hs, 0.0f, 0.003f * hs}, 0.0102f * hs), 0.002f);
  d_ulna = smin(d_ulna, sd_tapered_capsule(p, fc.ulna_neck, fc.ulna_mid, 0.0072f * hs, 0.0056f * hs), 0.004f);
  d_ulna = smin(d_ulna, sd_tapered_capsule(p, fc.ulna_mid, fc.ulna_dist, 0.0056f * hs, 0.0062f * hs), 0.004f);
  d_ulna = smin(d_ulna, sd_tapered_capsule(p, fc.ulna_dist, fc.ulna_styl, 0.0042f * hs, 0.0024f * hs), 0.002f);

  if (aabb_can_skip_scaled(p, fc.rad_box, d_ulna, fc.rad_aspect)) {
    return d_ulna;
  }

  // --- 2. RADIUS (Lateral bone: disc radial head below capitulum, bowed shaft, broad distal wrist flare) ---
  float d_rad = sd_elliptic_cyl_y(p, fc.rad_head, 0.0088f * hs, 0.0088f * hs, 0.0045f * hs);
  d_rad = smin(d_rad, sd_tapered_capsule(p, fc.rad_head, fc.rad_tub, 0.0058f * hs, 0.0072f * hs), 0.003f);
  d_rad = smin(d_rad, sd_tapered_capsule(p, fc.rad_tub, fc.rad_mid, 0.0064f * hs, 0.0060f * hs), 0.004f);
  d_rad = smin(d_rad, sd_tapered_capsule(p, fc.rad_mid, fc.rad_dist, 0.0062f * hs, 0.0092f * hs), 0.005f);
  d_rad = smin(d_rad, eval_fast_flat(p, fc.rad_flare), 0.004f);
  d_rad = smin(d_rad, sd_tapered_capsule(p, fc.rad_dist + Vec3{0.008f * hs, 0.0f, 0.0f}, fc.rad_styl,
                                         0.0055f * hs, 0.0026f * hs), 0.002f);

  return std::min(d_ulna, d_rad);
}

/// Complete 27-Bone Articulated Right Hand (8 Carpals + 5 Metacarpals + 14 Phalanges!).
float eval_hand_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const auto& hc = get_hand_cache(L);

  // Transform world point `p` into hand-local coordinates (origin = wrist joint center)
  const Vec3 dp = p - hc.w;
  const Vec3 q{dot3(dp, hc.x_rad), dot3(dp, hc.y_dist), dot3(dp, hc.z_ortho)};

  // Fast bounding-box guard
  if (q.y < -0.01f * hs || q.y > 0.21f * hs || std::fabs(q.x) > 0.075f * hs || std::fabs(q.z) > 0.060f * hs) {
    return 0.06f;
  }

  float d = 1e9f;

  // 1. EIGHT DISTINCT CARPAL BONES arranged in Proximal & Distal arched rows around the Carpal Tunnel!
  if (q.y < 0.042f * hs) {
    for (size_t i = 0u; i < 8u; ++i) {
      d = std::min(d, sd_ellipsoid(q, hc.carp_c[i], hc.carp_r[i]));
    }
  }

  // 2. DIGIT 1: THUMB (conservative per-digit AABB skip -> bit-exact!)
  if (d >= 1e8f || !aabb_can_skip_scaled(q, hc.thumb_box, d, 1.0f)) {
    for (size_t k = 0u; k < 3u; ++k) {
      d = std::min(d, eval_fast_waisted(q, hc.thumb[k]));
    }
  }

  // 3. DIGITS 2-5: INDEX, MIDDLE, RING, PINKY (conservative per-finger AABB skip -> bit-exact!)
  for (size_t f = 0u; f < 4u; ++f) {
    if (d < 1e8f && aabb_can_skip_scaled(q, hc.finger_box[f], d, 1.0f)) continue;
    const auto& fg = hc.fingers[f];
    for (size_t k = 0u; k < 4u; ++k) {
      d = std::min(d, eval_fast_waisted(q, fg[k]));
    }
  }

  return d;
}

// ============================================================================
// 3. Right Lower Limb: Complete Femur, Patella, Tibia & Fibula, and 26-Bone Foot
// ============================================================================

float eval_femur_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 head = L.acetabulum_r;
  const Vec3 troch_maj = L.femur_troch_maj_r;
  const Vec3 neck_base = L.femur_neck_base_r;
  const Vec3 troch_min = neck_base + Vec3{-0.013f * hs, -0.022f * hs, -0.014f * hs};
  const Vec3 knee = L.knee_r;

  // Subtly anteriorly bowed diaphysis (physiological anterior femoral bow!)
  const Vec3 shaft_mid = lerp3(neck_base, knee, 0.50f) + Vec3{0.0f, 0.0f, 0.012f * hs};
  const Vec3 dist_top = lerp3(neck_base, knee, 0.88f) + Vec3{0.0f, 0.0f, 0.005f * hs};

  // 1. Proximal Femur: spherical head seated in acetabulum, neck, greater/lesser trochanters, intertrochanteric crest
  float d = sd_sphere(p, head, 0.0235f * hs);
  d = smin(d, sd_tapered_capsule(p, head, neck_base, 0.0145f * hs, 0.0170f * hs), 0.005f);
  d = smin(d, sd_tapered_capsule(p, neck_base, troch_maj, 0.0165f * hs, 0.0145f * hs), 0.006f);
  d = smin(d, sd_sphere(p, troch_min, 0.0110f * hs), 0.005f);
  d = smin(d, sd_capsule(p, troch_maj + Vec3{0.0f, -0.005f * hs, -0.010f * hs}, troch_min, 0.0085f * hs), 0.004f);

  // 2. Curved Waisted Femoral Shaft
  d = smin(d, sd_waisted_bone(p, neck_base, shaft_mid, 0.0165f * hs, 0.0138f * hs, 0.0132f * hs), 0.008f);
  d = smin(d, sd_waisted_bone(p, shaft_mid, dist_top, 0.0132f * hs, 0.0135f * hs, 0.0175f * hs), 0.008f);

  // 3. Distal Femur: broad Medial & Lateral Condyles + deep posterior Intercondylar Fossa + anterior Patellar Groove!
  const Vec3 med_cond = knee + Vec3{-0.0185f * hs, 0.002f * hs, -0.004f * hs};
  const Vec3 lat_cond = knee + Vec3{0.0195f * hs, 0.003f * hs, -0.003f * hs};
  d = smin(d, sd_tapered_capsule(p, dist_top, med_cond + Vec3{0.0f, 0.008f * hs, 0.0f}, 0.0145f * hs, 0.0165f * hs), 0.007f);
  d = smin(d, sd_tapered_capsule(p, dist_top, lat_cond + Vec3{0.0f, 0.008f * hs, 0.0f}, 0.0145f * hs, 0.0165f * hs), 0.007f);
  d = smin(d, sd_ellipsoid(p, med_cond, {0.0165f * hs, 0.0195f * hs, 0.0255f * hs}), 0.005f);
  d = smin(d, sd_ellipsoid(p, lat_cond, {0.0160f * hs, 0.0190f * hs, 0.0250f * hs}), 0.005f);
  // Carve posterior intercondylar notch between medial & lateral condyles
  d = smax(d, -sd_elliptic_cyl_z(p, knee + Vec3{0.0f, -0.004f * hs, -0.020f * hs}, 0.0085f * hs, 0.016f * hs, 0.018f * hs), 0.003f);
  // Gentle anterior patellar trochlear groove
  d = smax(d, -sd_sphere(p, knee + Vec3{0.0f, 0.010f * hs, 0.028f * hs}, 0.012f * hs), 0.003f);

  return d;
}

float eval_patella_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 c = L.patella_r;
  // Rounded triangular sesamoid kneecap (wider superiorly, tapered apex inferiorly)
  float d = sd_ellipsoid(p, c + Vec3{0.0f, 0.003f * hs, 0.0f}, {0.0195f * hs, 0.0175f * hs, 0.0092f * hs});
  d = smin(d, sd_tapered_capsule(p, c + Vec3{0.0f, 0.006f * hs, 0.0f}, c + Vec3{0.0f, -0.017f * hs, -0.001f * hs},
                                 0.0135f * hs, 0.0055f * hs), 0.005f);
  return d;
}

float eval_lower_leg_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const auto& lc = get_lower_leg_cache(L);
  const Vec3 tib_top = lc.tib_top;
  const Vec3 ankle = lc.ankle;

  // --- 1. TIBIA (Broad flattened tibial plateau, tibial tuberosity, triangular shin shaft, medial malleolus) ---
  const Vec3 plat_med = tib_top + Vec3{-0.017f * hs, -0.003f * hs, -0.001f * hs};
  const Vec3 plat_lat = tib_top + Vec3{0.018f * hs, -0.003f * hs, -0.001f * hs};
  const Vec3 tib_tub = tib_top + Vec3{0.0f, -0.036f * hs, 0.016f * hs};
  const Vec3 tib_neck = tib_top + Vec3{0.0f, -0.048f * hs, 0.002f * hs};
  const Vec3 tib_dist = ankle + Vec3{-0.002f * hs, 0.008f * hs, 0.001f * hs};
  const Vec3 med_mall = ankle + Vec3{-0.0195f * hs, -0.007f * hs, 0.003f * hs};

  float d_tib = sd_ellipsoid(p, plat_med, {0.0185f * hs, 0.0135f * hs, 0.0220f * hs});
  d_tib = smin(d_tib, sd_ellipsoid(p, plat_lat, {0.0185f * hs, 0.0135f * hs, 0.0215f * hs}), 0.008f);
  d_tib = smax(d_tib, p.y - (tib_top.y + 0.007f * hs), 0.0025f);
  d_tib = smin(d_tib, sd_tapered_capsule(p, tib_top + Vec3{0.0f, -0.006f * hs, 0.0f}, tib_neck,
                                         0.0205f * hs, 0.0135f * hs), 0.007f);
  d_tib = smin(d_tib, sd_sphere(p, tib_tub, 0.0105f * hs), 0.005f);
  d_tib = smin(d_tib, eval_fast_waisted(p, lc.tib_shaft), 0.006f);
  d_tib = smin(d_tib, sd_tapered_capsule(p, tib_tub, tib_dist + Vec3{0.0f, 0.025f * hs, 0.007f * hs},
                                         0.0072f * hs, 0.0050f * hs), 0.004f);
  d_tib = smin(d_tib, sd_ellipsoid(p, tib_dist, {0.0185f * hs, 0.0135f * hs, 0.0165f * hs}), 0.005f);
  d_tib = smin(d_tib, sd_tapered_capsule(p, tib_dist + Vec3{-0.014f * hs, 0.006f * hs, 0.002f * hs},
                                         med_mall, 0.0085f * hs, 0.0062f * hs), 0.003f);
  d_tib = smax(d_tib, -sd_ellipsoid(p, ankle + Vec3{0.0f, -0.011f * hs, 0.002f * hs},
                                    {0.0145f * hs, 0.0125f * hs, 0.018f * hs}), 0.002f);

  if (aabb_can_skip_scaled(p, lc.fib_box, d_tib, lc.fib_aspect)) {
    return d_tib;
  }

  // --- 2. FIBULA (Slender posterolateral bone: seamless head -> neck -> shaft -> lateral malleolus!) ---
  float d_fib = sd_ellipsoid(p, lc.fib_head, {0.0092f * hs, 0.0115f * hs, 0.0100f * hs});
  d_fib = smin(d_fib, eval_fast_waisted(p, lc.fib_shaft), 0.0045f);
  d_fib = smin(d_fib, sd_tapered_capsule(p, lc.fib_dist, lc.lat_mall, 0.0072f * hs, 0.0058f * hs), 0.0035f);

  return std::min(d_tib, d_fib);
}

/// Complete 26-Bone Articulated Right Foot (7 Tarsals + 5 Metatarsals + 14 Phalanges)
/// calibrated directly to curated Wave 2 `PedalRaySpec` (`first_ray_angle_deg`, `arch_height_drop_mm`)!
float eval_foot_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 ank = L.ankle_r;
  const float fy = L.floor_y;

  // Foot-local coordinates: origin at (ankle.x, floor_y, ankle.z); +X = lateral, +Y = up, +Z = anterior (toes!)
  const Vec3 q{p.x - ank.x, p.y - fy, p.z - ank.z};
  if (q.y < -0.012f * hs || q.y > 0.095f * hs || q.x < -0.065f * hs || q.x > 0.075f * hs ||
      q.z < -0.080f * hs || q.z > 0.220f * hs) {
    return 0.07f;
  }

  const auto& fc = get_foot_cache(L);
  float d = 1e9f;

  // --- 1. SEVEN DISTINCT TARSAL BONES (Hindfoot + Midfoot Longitudinal & Transverse Arch) ---
  if (d >= 1e8f || !aabb_can_skip_scaled(q, fc.tarsal_box, d, fc.tarsal_aspect)) {
    float d_tal = sd_ellipsoid(q, fc.talus_dome, {0.0145f * hs, 0.0135f * hs, 0.0185f * hs});
    d_tal = smin(d_tal, sd_tapered_capsule(q, fc.talus_dome + Vec3{0.0f, -0.006f * hs, 0.006f * hs},
                                           fc.talus_head, 0.0120f * hs, 0.0108f * hs), 0.004f);
    d = std::min(d, d_tal);

    float d_calc = sd_tapered_capsule(q, fc.calc_heel, fc.calc_ant, 0.0175f * hs, 0.0145f * hs);
    d_calc = smin(d_calc, sd_ellipsoid(q, fc.calc_heel + Vec3{0.0f, -0.002f * hs, -0.006f * hs},
                                       {0.0155f * hs, 0.0185f * hs, 0.0165f * hs}), 0.004f);
    d_calc = smin(d_calc, sd_sphere(q, {-0.012f * hs, 0.034f * hs, 0.002f * hs}, 0.0082f * hs), 0.003f);
    d = std::min(d, d_calc);

    d = std::min(d, sd_ellipsoid(q, fc.nav_c, {0.0135f * hs, 0.0105f * hs, 0.0080f * hs}));
    d = std::min(d, sd_ellipsoid(q, fc.cub_c, {0.0115f * hs, 0.0098f * hs, 0.0130f * hs}));
    d = std::min(d, sd_ellipsoid(q, fc.cun_m, {0.0078f * hs, 0.0098f * hs, 0.0102f * hs}));
    d = std::min(d, sd_ellipsoid(q, fc.cun_i, {0.0066f * hs, 0.0088f * hs, 0.0092f * hs}));
    d = std::min(d, sd_ellipsoid(q, fc.cun_l, {0.0070f * hs, 0.0088f * hs, 0.0096f * hs}));
  }

  // --- 2. RAY 1: HALLUX (conservative AABB skip -> bit-exact!) ---
  if (d >= 1e8f || !aabb_can_skip_scaled(q, fc.hallux_box, d, 1.0f)) {
    for (size_t k = 0u; k < 3u; ++k) {
      d = std::min(d, eval_fast_waisted(q, fc.hallux[k]));
    }
  }

  // --- 3. RAYS 2-5: LESSER TOES (conservative per-ray AABB skip -> bit-exact!) ---
  for (size_t t = 0u; t < 4u; ++t) {
    if (d < 1e8f && aabb_can_skip_scaled(q, fc.toe_box[t], d, 1.0f)) continue;
    const auto& tg = fc.toes[t];
    d = std::min(d, eval_fast_waisted(q, tg[0]));
    if (t == 3u) d = std::min(d, sd_sphere(q, fc.mt5_styloid, 0.0058f * hs));
    d = std::min(d, eval_fast_waisted(q, tg[1]));
    d = std::min(d, eval_fast_waisted(q, tg[2]));
    d = std::min(d, eval_fast_waisted(q, tg[3]));
  }

  return d;
}

}  // namespace bs::anatomy::detail
