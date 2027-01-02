// SPDX-License-Identifier: AGPL-3.0-only
// GLSL ES 3.20 living body skin micro-realism (multi-scale dermal pores, Langer skin-clines,
// organic chromophore mottling, delicate translucent subcutaneous veins, soft dewy/matte sheen),
// 90y geriatric parchment crepiness & photoaged lentigines, body-atlas fallback sampling for
// unmapped body vertices, and organic multi-lobe feathered female NAC + 12 Montgomery tubercles.
// Matches CPU `hannah_body_skin_micro.h`, `hannah_skin_detail.h`, and `pt_materials.cpp` 1:1.
// Included directly by `pt_gpu_compute.cpp` prior to `pt_gpu_apartment.inl`.
constexpr const char* kGlslBodySkin = R"GLSL(
uint bsm_hash_u32(uint x) {
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x;
}
float bsm_hash31(ivec3 i, uint seed) {
  uint h = bsm_hash_u32((uint(i.x) * 374761393u) ^ (uint(i.y) * 668265263u) ^ (uint(i.z) * 2147483647u) ^ seed);
  return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}
float bsm_vnoise3(vec3 p, uint seed) {
  vec3 fl = floor(p); ivec3 ip = ivec3(fl); vec3 f = p - fl;
  vec3 u = f * f * (3.0 - 2.0 * f);
  float n00 = mix(bsm_hash31(ip + ivec3(0, 0, 0), seed), bsm_hash31(ip + ivec3(1, 0, 0), seed), u.x);
  float n10 = mix(bsm_hash31(ip + ivec3(0, 1, 0), seed), bsm_hash31(ip + ivec3(1, 1, 0), seed), u.x);
  float n01 = mix(bsm_hash31(ip + ivec3(0, 0, 1), seed), bsm_hash31(ip + ivec3(1, 0, 1), seed), u.x);
  float n11 = mix(bsm_hash31(ip + ivec3(0, 1, 1), seed), bsm_hash31(ip + ivec3(1, 1, 1), seed), u.x);
  return mix(mix(n00, n10, u.y), mix(n01, n11, u.y), u.z);
}
float bsm_fbm3_2(vec3 p, uint seed) {
  float n0 = bsm_vnoise3(p, seed);
  float n1 = bsm_vnoise3(p * 2.04 + vec3(3.17, -2.41, 1.93), seed + 1013u);
  return n0 * 0.67567568 + n1 * 0.32432432;
}
float bsm_nac_vnoise3(vec3 p) { return bsm_vnoise3(p, 0x51A79AC3u); }
float bsm_nac_fbm3(vec3 p) {
  return 0.56 * bsm_nac_vnoise3(p) +
         0.28 * bsm_nac_vnoise3(p * 2.03 + vec3(3.1, 5.7, 1.9)) +
         0.16 * bsm_nac_vnoise3(p * 4.11 + vec3(7.3, 2.4, 6.1));
}
float eval_gpu_fair_north_w(float is_male, float mel, float freck_g, float ger) {
  vec3 h_ref = clamp(uHairColor.xyz, vec3(0.015), vec3(0.85));
  float bl01 = ss01(0.09, 0.24, luma3(h_ref));
  float red01 = ss01(0.45, 0.78, uHairParams.x);
  return (1.0 - clamp01(is_male)) * ss01(0.62, 0.90, bl01) * (1.0 - ss01(0.28, 0.55, red01)) *
         (1.0 - ss01(0.05, 0.25, ger)) * (1.0 - ss01(0.078, 0.115, mel)) * ss01(0.15, 0.35, freck_g);
}
bool is_gpu_body_tile(vec2 uv) {
  return ((uv.y >= 0.666 && uv.y <= 0.820 && (uv.x <= 0.220 || uv.x >= 0.780)) ||
          (uv.x <= 0.220 && uv.y <= 0.220));
}
float eval_gpu_body_ger_uv_exp(vec2 uv) {
  if (uv.x <= 0.220 && uv.y <= 0.743) {
    if (uv.y <= 0.220) return 0.0;
    float tv = clamp01((uv.y - 0.672) / 0.064);
    float tu = ((uv.x - 0.024) / 0.176 - 0.5) * kTwoPi;
    return ss01(0.62, 0.96, tv) * clamp01(0.35 + ss01(-0.10, 0.55, cos(tu)) * 0.45 + ss01(0.30, 0.80, abs(sin(tu))) * 0.20) * 0.52;
  }
  if (uv.x <= 0.220) return (1.0 - ss01(0.08, 0.36, clamp01((uv.y - 0.750) / 0.064))) * 0.16;
  if (uv.y <= 0.743) {
    float tv = clamp01((uv.y - 0.672) / 0.064);
    float tu = ((uv.x - 0.800) / 0.176 - 0.5) * kTwoPi;
    return (1.0 - ss01(0.14, 0.58, tv)) * clamp01(0.40 + 0.60 * clamp01(cos(tu) * 0.55 + sin(tu) * 0.55 + 0.25)) * 0.55;
  }
  if (uv.x <= 0.889) return 0.14 + 0.52 * ss01(-0.10, 0.50, cos(((uv.x - 0.793) / 0.084 - 0.5) * kTwoPi));
  return 0.08 + 0.20 * ss01(-0.10, 0.50, cos(((uv.x - 0.901) / 0.082 - 0.5) * kTwoPi));
}
float bsm_micro_h(vec3 p, float lw, float pore_cav) {
  float v1 = bsm_vnoise3(p * 410.0 + vec3(1.3, -2.7, 0.8), 0x7A1B2C73u);
  float v2 = bsm_vnoise3(p * 630.0 + vec3(-3.1, 1.9, -2.2), 0x7A1B2C89u);
  float cl1 = sin((p.x * 0.62 + p.y * 0.58 + p.z * 0.52 + lw * 0.08) * 260.0);
  float cl2 = sin((p.x * 0.48 - p.y * 0.58 + p.z * 0.66 - lw * 0.07) * 340.0);
  return (0.44 * v1 + 0.34 * v2 + 0.22 * cl1 * cl2) * (1.0 - 0.24 * pore_cav);
}
void apply_gpu_body_pt_micro(HitInfo hit, float fair_w, bool is_body_tile, inout SurfProps sp) {
  if (fair_w <= 1e-4) return;
  if (!is_body_tile && (hit.uv.x + hit.uv.y) > 0.002 && hit.uv.x < 1.99) return;
  float u_uv = hit.uv.x, v_uv = hit.uv.y;
  bool tile0 = is_body_tile && u_uv <= 0.220 && v_uv >= 0.666 && v_uv <= 0.743;
  bool tile2 = is_body_tile && u_uv >= 0.780 && v_uv >= 0.666 && v_uv <= 0.743;
  bool tile1 = is_body_tile && u_uv <= 0.220 && v_uv >= 0.750;
  bool nac_tile = is_body_tile && u_uv <= 0.220 && v_uv <= 0.220;
  float back_w = 0.30 + 0.70 * ss01(-0.15, 0.65, -hit.n_shade.z), inner_arm = 0.0, forearm_vein = 0.0, deltoid_up = 0.0;
  float upper_chest = 0.0, shoulder_cap = 0.0, sternum_dew = 0.0, rib_abd = 0.0, flank_cool = 0.0, decol_vein = 0.0, breast_vein = 0.0;
  if (nac_tile) {
    float rm = length(((hit.uv - vec2(0.110)) / 0.092) * 32.0);
    fair_w *= ss01(22.0, 29.5, rm);
    if (fair_w <= 1e-4) return;
    upper_chest = 0.68; shoulder_cap = 0.13; sternum_dew = 0.90; decol_vein = 0.40; breast_vein = 0.40; back_w = 0.0;
  } else if (tile0 || tile2 || tile1) {
    float v_n = clamp01((v_uv - (tile1 ? 0.750 : 0.672)) / 0.064);
    float th = (clamp01((u_uv - (tile2 ? 0.800 : 0.024)) / 0.176) - 0.5) * kTwoPi;
    float cth = cos(th), sth = sin(th), abs_sth = abs(sth);
    if (tile0) {
      float fw = ss01(-0.08, 0.55, cth), lat_w = ss01(0.28, 0.84, abs_sth);
      back_w = ss01(-0.08, 0.55, -cth);
      upper_chest = ss01(0.56, 0.82, v_n) * (1.0 - ss01(0.82, 0.94, v_n)) * fw;
      shoulder_cap = ss01(0.64, 0.86, v_n) * (1.0 - ss01(0.92, 0.99, v_n)) * clamp01(fw * 0.42 + lat_w * 0.92);
      sternum_dew = exp(-sq(abs_sth / 0.26)) * ss01(0.38, 0.70, v_n) * (1.0 - ss01(0.84, 0.95, v_n)) * fw;
      rib_abd = (1.0 - ss01(0.42, 0.56, v_n)) * fw;
      flank_cool = clamp01((1.0 - ss01(0.46, 0.68, v_n)) * (lat_w * 0.88 + back_w * 0.60) + lat_w * (1.0 - ss01(0.66, 0.86, v_n)) * 0.45);
      decol_vein = ss01(0.66, 0.78, v_n) * (1.0 - ss01(0.86, 0.95, v_n)) * fw;
      breast_vein = ss01(0.42, 0.56, v_n) * (1.0 - ss01(0.70, 0.80, v_n)) * clamp01(fw * 0.55 + lat_w * 0.95);
    } else if (tile2) {
      inner_arm = clamp01(ss01(0.10, 0.78, -cth) * 0.85 + ss01(-0.10, 0.72, -sth) * 0.65);
      forearm_vein = (1.0 - ss01(0.06, 0.46, v_n)) * inner_arm;
      deltoid_up = ss01(0.68, 0.88, v_n) * clamp01(ss01(-0.15, 0.72, sth) + ss01(0.10, 0.78, cth) * 0.55);
      back_w *= 0.4;
    } else {
      flank_cool = ss01(-0.10, 0.72, -sth) * (1.0 - ss01(0.45, 0.68, v_n)) * 0.55;
      back_w *= 0.4;
    }
  } else {
    float py_rel = hit.pos.y - uCamLensFloor.y;
    float hn = clamp01((py_rel - 0.86) / 0.56), fw = ss01(-0.15, 0.65, hit.n_shade.z);
    fair_w *= (1.0 - ss01(1.38, 1.42, py_rel));
    if (fair_w <= 1e-4) return;
    upper_chest = ss01(0.20, 0.88, hn) * (1.0 - ss01(0.88, 0.98, hn)) * fw;
    shoulder_cap = ss01(0.72, 0.96, hn) * (1.0 - ss01(1.00, 1.05, hn)) * fw;
    sternum_dew = exp(-sq(abs(hit.pos.x) / 0.11)) * ss01(0.18, 0.82, hn) * fw * (1.0 - ss01(0.90, 1.00, hn));
    rib_abd = (1.0 - ss01(0.25, 0.74, hn)) * fw;
    flank_cool = clamp01((1.0 - ss01(0.20, 0.78, hn)) * 0.55 + back_w * 0.45);
    decol_vein = ss01(0.70, 0.96, hn) * (1.0 - ss01(0.96, 1.04, hn)) * fw;
    breast_vein = ss01(0.28, 0.66, hn) * (1.0 - ss01(0.84, 0.96, hn)) * fw * 0.85;
    inner_arm = (abs(hit.pos.x) > 0.17 && abs(hit.pos.x) < 0.34) ? 0.60 : 0.0;
    forearm_vein = inner_arm * 0.75;
  }
  vec3 p = hit.pos;
  float mac_n = bsm_fbm3_2(vec3(p.x * 4.2 + 3.1, p.y * 4.6 - 1.7, p.z * 4.2 + 2.3), 0x7A1B2C31u) - 0.5;
  float med_n = bsm_fbm3_2(vec3(p.x * 13.5 - 1.9, p.y * 15.0 + 4.2, p.z * 13.5 + 2.7), 0x7A1B2C47u) - 0.5;
  float mic_n = bsm_vnoise3(vec3(p.x * 34.0 + 5.2, p.y * 38.0 - 2.1, p.z * 34.0 + 1.4), 0x7A1B2C5Du) - 0.5;
  float p_n1 = bsm_vnoise3(p * 390.0 + vec3(1.3, -2.7, 0.8), 0x7A1B2C73u);
  float p_n2 = bsm_vnoise3(p * 610.0 + vec3(-3.1, 1.9, -2.2), 0x7A1B2C89u);
  float pore_cav = ss01(0.56, 0.88, 1.0 - 0.62 * p_n1 - 0.38 * p_n2);
  vec3 ns = hit.n_shade;
  float tl0 = length(vec2(ns.z, ns.x));
  vec3 t_v = (tl0 > 1e-3) ? vec3(ns.z / tl0, 0.0, -ns.x / tl0) : vec3(1.0, 0.0, 0.0);
  vec3 b_v = vec3(ns.y * t_v.z, ns.z * t_v.x - ns.x * t_v.z, -ns.y * t_v.x);
  float lw = med_n * 2.6 + mac_n * 3.8;
  float d_eps = 0.00075, h0 = bsm_micro_h(p, lw, pore_cav), m_scale = 0.48 * fair_w;
  float dh_t = (bsm_micro_h(p + t_v * d_eps, lw, pore_cav) - h0) * m_scale;
  float dh_b = (bsm_micro_h(p + b_v * d_eps, lw, pore_cav) - h0) * m_scale;
  sp.bump_n = safe_norm(sp.bump_n - t_v * dh_t - b_v * dh_b);

  float rosy_env = clamp01(upper_chest * 0.88 + shoulder_cap * 0.95 + deltoid_up * 0.78 + decol_vein * 0.65);
  float cool_env = clamp01(flank_cool * 0.90 + rib_abd * 0.58 + inner_arm * 0.85 + back_w * 0.45);
  float rose_b = clamp01(0.5 + 1.25 * (mac_n * 0.55 + med_n * 0.65 + mic_n * 0.35)) * rosy_env * fair_w;
  float cool_b = clamp01(0.5 + 1.15 * (-mac_n * 0.58 + med_n * 0.55 - mic_n * 0.32)) * cool_env * fair_w;
  float gen_m = (mac_n * 0.46 + med_n * 0.48 + mic_n * 0.28) * fair_w;
  vec3 mul = vec3(1.0) + vec3(0.036, 0.008, -0.014) * rose_b + vec3(-0.030, -0.020, 0.019) * cool_b + vec3(0.032, 0.015, -0.012) * gen_m;
  float cav_d = 0.068 * fair_w * pore_cav, ridge_l = 0.016 * fair_w * (0.5 - pore_cav);
  mul *= (vec3(1.0) - vec3(0.86, 1.04, 1.14) * cav_d + vec3(1.0, 0.85, 0.70) * ridge_l);

  float vwx = bsm_fbm3_2(vec3(p.x * 8.8 + 1.1, p.y * 10.6 - 2.4, p.z * 8.8 + 0.7), 0x7A1B2CA1u) - 0.5;
  float vwy = bsm_fbm3_2(vec3(p.x * 8.8 - 3.2, p.y * 10.6 + 2.6, p.z * 8.8 + 1.8), 0x7A1B2CB7u) - 0.5;
  float vf1 = bsm_fbm3_2(vec3(p.x * 10.8 + vwx * 0.72, p.y * 13.4 + vwy * 0.58, p.z * 10.8 + (vwx - vwy) * 0.45), 0x7A1B2CCDu);
  float vf2 = bsm_fbm3_2(vec3(p.x * 15.8 - vwy * 0.70 + 2.1, p.y * 18.6 + vwx * 0.60 - 1.7, p.z * 15.8 + vwy * 0.42 + 1.3), 0x7A1B2CE3u);
  float vein_raw = clamp01(max(1.0 - ss01(0.020, 0.072, abs(vf1 - 0.50)), (1.0 - ss01(0.016, 0.056, abs(vf2 - 0.50))) * 0.62));
  float vein_env = clamp01(decol_vein * 0.90 + breast_vein * 0.64 + forearm_vein * 0.82 + inner_arm * 0.32);
  float vein_w = vein_raw * vein_env * (0.46 + 0.54 * ss01(0.26, 0.76, 0.50 + 0.85 * mac_n)) * fair_w * 0.45;
  mul *= (vec3(1.0) + vec3(-0.105, -0.012, 0.046) * vein_w);
  sp.albedo = clamp(sp.albedo * mul, vec3(0.004), vec3(0.95));

  float dew_z = clamp01(sternum_dew * 0.95 + shoulder_cap * 0.80 + deltoid_up * 0.62) * fair_w;
  float mat_z = clamp01(rib_abd * 0.78 + back_w * 0.80 + flank_cool * 0.52) * fair_w;
  float seb_var = clamp01(0.5 + 1.10 * (med_n * 0.58 + mac_n * 0.42));
  float dew = dew_z * (0.54 + 0.46 * seb_var), mat = mat_z * (0.54 + 0.46 * (1.0 - seb_var));
  sp.roughness = clamp(sp.roughness - 0.088 * dew + 0.062 * mat + 0.036 * pore_cav * fair_w, 0.26, 0.72);
  sp.spec_weight = clamp(sp.spec_weight + 0.105 * dew - 0.032 * mat - 0.045 * pore_cav * fair_w, 0.14, 0.68);
  sp.cc_weight = clamp01(sp.cc_weight + 0.175 * dew * (1.0 - 0.72 * pore_cav));
  float cc_r_tgt = 0.238 + 0.068 * mat + 0.045 * pore_cav;
  sp.cc_rough = clamp(mix(sp.cc_rough, cc_r_tgt, clamp01(dew + mat * 0.75 + pore_cav * 0.45)), 0.21, 0.37);
}
void apply_gpu_body_general_micro(HitInfo hit, float fair_north_w, float mel, float ger, float uv_exp, bool is_body_tile, inout SurfProps sp) {
  float other_w = clamp01(1.0 - fair_north_w);
  if (other_w <= 1e-4) return;
  if (!is_body_tile && (hit.uv.x + hit.uv.y) > 0.002 && hit.uv.x < 1.99) return;
  if (is_body_tile && hit.uv.x <= 0.220 && hit.uv.y <= 0.220) {
    float rm = length(((hit.uv - vec2(0.110)) / 0.092) * 32.0);
    other_w *= ss01(22.0, 29.5, rm);
    if (other_w <= 1e-4) return;
  }
  vec3 p = hit.pos, ns = hit.n_shade;
  float mac_n = bsm_fbm3_2(p * 4.4 + vec3(2.9, -1.5, 2.1), 0x7A1B2C31u) - 0.5;
  float med_n = bsm_fbm3_2(p * 14.2 + vec3(-1.7, 3.8, 2.4), 0x7A1B2C47u) - 0.5;
  float p_n1 = bsm_vnoise3(p * 390.0 + vec3(1.3, -2.7, 0.8), 0x7A1B2C73u);
  float p_n2 = bsm_vnoise3(p * 610.0 + vec3(-3.1, 1.9, -2.2), 0x7A1B2C89u);
  float pore_cav = ss01(0.56, 0.88, 1.0 - 0.62 * p_n1 - 0.38 * p_n2);
  float tl0 = length(vec2(ns.z, ns.x));
  vec3 t_v = (tl0 > 1e-3) ? vec3(ns.z / tl0, 0.0, -ns.x / tl0) : vec3(1.0, 0.0, 0.0);
  vec3 b_v = vec3(ns.y * t_v.z, ns.z * t_v.x - ns.x * t_v.z, -ns.y * t_v.x);
  float lw = med_n * 2.6 + mac_n * 3.8, d_eps = 0.00075;
  float h0 = bsm_micro_h(p, lw, pore_cav);
  float m_s = 0.34 * other_w * (1.0 - 0.35 * ger);
  float dh_t = (bsm_micro_h(p + t_v * d_eps, lw, pore_cav) - h0) * m_s;
  float dh_b = (bsm_micro_h(p + b_v * d_eps, lw, pore_cav) - h0) * m_s;
  vec3 bn = sp.bump_n - t_v * dh_t - b_v * dh_b;
  float cav_d = 0.044 * other_w * (1.0 - 0.30 * ger) * pore_cav;
  vec3 mul = vec3(1.0) - vec3(0.88, 1.02, 1.12) * cav_d;
  if (ger > 0.005) {
    // 90y geriatric world-space parchment micro-crepiness & photoaged lentigines (macro-crisp even past atlas res!)
    float fair_v = clamp(1.08 - mel * 2.4, 0.16, 1.0);
    float cw1 = pow(max(1e-6, 1.0 - abs(sin((p.y * 165.0 + p.x * 65.0) + med_n * 2.8))), 2.8);
    float cw2 = pow(max(1e-6, 1.0 - abs(sin((p.x * 185.0 - p.y * 95.0 + p.z * 110.0) + mac_n * 2.5))), 3.0);
    float crp = (cw1 * 0.56 + cw2 * 0.44) * (0.58 + 0.42 * p_n1);
    float cr_dt = (pow(max(1e-6, 1.0 - abs(sin(((p.y + t_v.y * 0.0012) * 165.0 + (p.x + t_v.x * 0.0012) * 65.0) + med_n * 2.8))), 2.8) - cw1) * 0.20 * ger * other_w;
    float cr_db = (pow(max(1e-6, 1.0 - abs(sin(((p.x + b_v.x * 0.0012) * 185.0 - (p.y + b_v.y * 0.0012) * 95.0 + (p.z + b_v.z * 0.0012) * 110.0) + mac_n * 2.5))), 3.0) - cw2) * 0.20 * ger * other_w;
    bn = bn - t_v * cr_dt - b_v * cr_db;
    mul *= (1.0 - 0.068 * crp * ger * other_w);
    float l1 = bsm_vnoise3(p * 68.0 + vec3(3.2, 1.8, -4.1), 0x7A1B2D11u);
    float l2 = bsm_vnoise3(p * 136.0 + vec3(-5.1, 6.3, 2.4), 0x7A1B2D27u);
    float lent = clamp01(ss01(0.75, 0.92, l1 + med_n * 0.16) * 0.72 + ss01(0.80, 0.95, l2) * 0.40) * fair_v * ger * other_w * (0.18 + 0.82 * clamp01(uv_exp));
    float igh = ss01(0.87, 0.96, bsm_vnoise3(p * 125.0 + vec3(7.2, -3.4, 5.1), 0x7A1B2D3Du)) * fair_v * ger * other_w;
    mul *= mix(vec3(1.0), vec3(0.82, 0.69, 0.56), clamp01(lent * 0.55));
    mul *= mix(vec3(1.0), vec3(1.05, 1.045, 1.035), igh * 0.35);
    sp.roughness = clamp(sp.roughness + 0.032 * crp * ger * other_w, 0.30, 0.76);
  }
  sp.bump_n = safe_norm(bn);
  sp.albedo = clamp(sp.albedo * mul, vec3(0.004), vec3(0.95));
  sp.roughness = clamp(sp.roughness + 0.028 * pore_cav * other_w * (1.0 - 0.5 * ger), 0.26, 0.76);
  sp.spec_weight = clamp(sp.spec_weight - 0.035 * pore_cav * other_w * (1.0 - 0.5 * ger), 0.10, 0.68);
}
void eval_gpu_unmapped_body_skin(
    HitInfo hit, vec3 north_dermis, float mel, float pheo, float hb, float sebum, float freck_g,
    float is_male, float flush_s, float age_el, float ger, float fair_north_w, float mmac, float mhb, float mmel,
    inout SurfProps sp, out vec3 out_sc, out float out_rough, out float out_ger_uv) {
  float fair_vis = clamp(1.08 - mel * 2.4, 0.15, 1.0);
  float y_rel = hit.pos.y - uCamLensFloor.y;
  float md = 0.0, hbm = 0.5, cav = 1.0, mseb = 0.22, ps = 0.0, gx_t = 0.0, gy_t = 0.0;
  bool has_atlas = ((uFlagsSeed.w & 4u) != 0u);
  if (has_atlas) {
    float th_b = (abs(hit.n_shade.x) + abs(hit.n_shade.z) > 1e-4) ? atan(hit.n_shade.x, hit.n_shade.z) : 0.0;
    float tu_b = clamp01(0.5 + th_b / kTwoPi);
    bool leg_z = (y_rel < 0.80);
    float vn_b = leg_z ? clamp01((y_rel - 0.08) / 0.72) : clamp01((y_rel - 0.80) / 0.64);
    vec2 buv = vec2(clamp(0.024 + tu_b * 0.176, 0.028, 0.196),
                    clamp((leg_z ? 0.750 : 0.672) + vn_b * 0.064, leg_z ? 0.753 : 0.675, leg_z ? 0.811 : 0.733));
    vec2 fuv = texel_uv(buv, uTexInfo.x, uTexInfo.z);
    vec4 ch = textureLod(uFaceChromo, fuv, 0.0), mi = textureLod(uFaceMicro, fuv, 0.0);
    md = (ch.x - 0.5) * 2.0; hbm = ch.y;
    gx_t = (mi.x - 0.5) * 2.0; gy_t = (mi.y - 0.5) * 2.0;
    cav = clamp(mi.z, 0.16, 1.0); mseb = mi.w;
    ps = ((uFlagsSeed.w & 16u) != 0u) ? ((textureLod(uFacePheo, fuv, 0.0).x - 0.5) * 2.0) : 0.0;
  }
  float body_freck = 0.0;
  if (freck_g > 0.15 && fair_vis > 0.25) {
    float f_hi = vnoise3(hit.pos * 195.0 + vec3(3.1, 6.7, 1.4));
    float f_lo = vnoise3(hit.pos * 46.0 + vec3(1.9, 2.3, 8.1));
    body_freck = ss01(0.76, 0.92, f_hi) * ss01(0.38, 0.78, f_lo) * freck_g * fair_vis * 0.055;
  }
  float vein_n = 1.0 - abs(fbm3(hit.pos * 54.0 + vec3(11.2, 3.8, 5.1)) - 0.5) * 2.0;
  float vein_w = pow(max(1e-6, clamp01(vein_n)), 8.0) * fair_vis * (1.0 - 0.50 * ger);
  float hand_flush = (1.0 - ss01(0.28, 0.44, hit.pos.y)) * ss01(-0.36, -0.14, hit.pos.y) * fair_vis * (1.0 - 0.45 * ger);
  float hand_tan = hand_flush * (0.014 + 0.008 * is_male);
  float knuck_warm = ss01(0.42, 0.86, vnoise3(hit.pos * 62.0 + vec3(4.4, 1.8, 9.2))) * hand_flush;
  float lmel = clamp(mel * (1.0 + md * 0.45) + max(0.0, md) * 0.16 * clamp(1.10 - mel * 2.4, 0.18, 1.0) + min(0.0, md) * 0.05 + mmel * 0.024 + body_freck + hand_tan, 0.008, 0.52);
  float lph = clamp(pheo * (1.0 + max(0.0, md) * 0.36) + max(0.0, ps) * 0.18 + body_freck * 0.45 + hand_tan * 0.50, 0.004, 0.36);
  float hbe = clamp(hb * (has_atlas ? (0.58 + 0.88 * min(hbm, 0.52)) : 0.95) + max(0.0, hbm - 0.50) * 0.65 + hb * (0.28 * mhb + 0.34 * hand_flush + 0.30 * knuck_warm) + 0.20 * flush_s, 0.08, 1.55);
  float hb_ger = hbe * (1.0 - 0.24 * ger * (1.0 - ss01(0.10, 0.35, max(0.0, hbm - 0.50))));
  vec3 dermis_ref = mix(north_dermis, vec3(0.82, 0.76, 0.68), ger * 0.75);
  vec3 sc = dermis_ref * exp(vec3(-3.45, -5.15, -6.95) * lmel + vec3(-0.55, -1.45, -2.65) * lph) * exp(vec3(-0.062, -0.49, -0.49) * hb_ger);
  float ven_tex = clamp01(-ps);
  sc = mix(sc, sc * vec3(0.87, 0.94, 0.99), vein_w * 0.24);
  if (has_atlas) {
    sc *= vec3(0.94 + 0.06 * cav, 0.89 + 0.11 * cav, 0.87 + 0.13 * cav);
    if (fair_north_w > 0.01 && ven_tex > 0.01) sc = mix(sc, sc * vec3(0.83, 0.93, 1.02), clamp01(ven_tex * 0.34 * fair_north_w * fair_vis));
  }
  vec3 ot, ob; build_onb(hit.n_shade, ot, ob);
  vec3 p260 = hit.pos * 260.0, p540 = hit.pos * 540.0, p920 = hit.pos * 920.0;
  float neck_zone = ss01(0.42, 0.50, hit.pos.y) * (1.0 - ss01(0.62, 0.70, hit.pos.y)) * ss01(-0.02, 0.04, hit.n_shade.z);
  float vphase = hit.pos.y * 235.0 + vnoise3(hit.pos * 18.0) * 1.4;
  float venus_grad = cos(vphase) * pow(max(1e-6, clamp01(0.5 - 0.5 * sin(vphase))), 2.2) * neck_zone * (0.04 + 0.72 * age_el);
  float g1 = (vnoise3(p260 + ot * 0.18) - vnoise3(p260 - ot * 0.18)) * 1.45 +
             (vnoise3(p540 + ot * 0.18) - vnoise3(p540 - ot * 0.18)) * 0.80 +
             (vnoise3(p920 + ot * 0.16) - vnoise3(p920 - ot * 0.16)) * 0.42;
  float g2 = (vnoise3(p260 + ob * 0.18) - vnoise3(p260 - ob * 0.18)) * 1.45 +
             (vnoise3(p540 + ob * 0.18) - vnoise3(p540 - ob * 0.18)) * 0.80 +
             (vnoise3(p920 + ob * 0.16) - vnoise3(p920 - ob * 0.16)) * 0.42;
  float pore_amp = 0.088 + 0.145 * ger, tex_amp = has_atlas ? (0.095 + 0.090 * ger) : 0.0;
  vec3 tu = cross(vec3(0.0, 1.0, 0.0), hit.n_shade);
  vec3 tuv = (dot(tu, tu) > 1e-6) ? safe_norm(tu) : ot, buv_n = (dot(tu, tu) > 1e-6) ? safe_norm(cross(hit.n_shade, tuv)) : ob;
  sp.bump_n = safe_norm(hit.n_shade - ot * (g1 * pore_amp) - ob * (g2 * pore_amp) - tuv * (gx_t * tex_amp) - buv_n * (gy_t * tex_amp) - vec3(0.0, venus_grad * 0.18, 0.0));
  float body_oil = clamp01(sebum * (has_atlas ? (0.28 + 0.52 * mseb) : (0.38 + 0.24 * (mmac + 0.5))) * (1.0 - 0.55 * ger));
  float rough = clamp(0.55 - 0.10 * body_oil + 0.05 * (1.0 - cav) + 0.09 * ger + 0.03 * mmac, 0.34, 0.72);
  sp.spec_weight = 0.30; sp.cc_weight = clamp01(body_oil * 0.12); sp.cc_rough = clamp(0.285 - 0.05 * body_oil, 0.22, 0.34);
  out_ger_uv = 0.0;
  if (ger > 0.005) {
    float ax_p = abs(hit.pos.x);
    float pos_uv = clamp01(ss01(0.18, 0.27, ax_p) * ss01(0.56, 1.06, y_rel) * (1.0 - ss01(1.10, 1.22, y_rel)) * 0.90 +
                           ss01(1.37, 1.47, y_rel) * ss01(0.01, 0.08, hit.pos.z) * 0.85);
    out_ger_uv = pos_uv;
    sc *= mix(vec3(1.0), mix(vec3(1.02, 1.00, 1.00), vec3(0.97, 0.91, 0.84), pos_uv), ger * 0.65);
    float g_vein = pow(max(1e-6, clamp01(vein_n)), 5.0) * fair_vis * ger;
    sc = mix(sc, sc * vec3(0.66, 0.82, 0.96), clamp01(g_vein * 0.44 + ven_tex * 0.48 * ger * fair_vis));
    if (has_atlas) sc *= (0.95 + 0.08 * ss01(-0.32, 0.32, mmac) * ger) * (0.89 + 0.11 * cav);
    rough = mix(rough, clamp(0.53 + 0.04 * mmac + 0.04 * (1.0 - cav), 0.48, 0.58), ger);
    sp.spec_weight *= (1.0 - 0.36 * ger);
    sp.cc_weight *= (1.0 - 0.72 * ger);
    sp.cc_rough = mix(sp.cc_rough, 0.44, 0.65 * ger);
  }
  out_sc = sc; out_rough = rough;
}
)GLSL"
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
R"GLSL(
float gpu_nac_areola_radius_mm(float ang, float age_years) {
  float leg = 18.0 * (1.0 + 0.028 * sin(ang * 3.0 + 0.7) + 0.018 * cos(ang * 5.0 - 1.3) + 0.010 * sin(ang * 9.0 + 2.0));
  float yg = 1.0 - ss01(34.0, 48.0, age_years);
  if (yg <= 1e-4) return leg;
  float lobe2 = pow(max(1e-6, 0.5 + 0.5 * sin(ang * 2.0 + 0.35)), 1.55);
  float lobe3 = pow(max(1e-6, 0.5 + 0.5 * cos(ang * 3.0 - 1.15)), 1.75);
  float org = 16.8 * (1.0 + 0.064 * sin(ang * 3.0 + 0.9) + 0.042 * cos(ang * 5.0 - 1.1) +
                      0.024 * sin(ang * 7.0 + 2.3) + 0.014 * cos(ang * 11.0 + 0.5) +
                      0.068 * (lobe2 + 0.65 * lobe3 - 0.85));
  return mix(leg, clamp(org, 12.6, 20.0), yg);
}
void apply_gpu_nac_shading(HitInfo hit, float fair_north_w, inout SurfProps sp) {
  if (hit.uv.x < 0.006 || hit.uv.x > 0.214 || hit.uv.y < 0.006 || hit.uv.y > 0.214) return;
  bool sa = (uSkinFlags.w >= 0.5);
  float mel = sa ? clamp(uSkinPigment.x, 0.014, 0.46) : 0.056;
  float is_male = sa ? clamp01(uSkinFlags.x) : 0.0;
  float age_years = uCamLensFloor.w;
  float age_el = sa ? clamp(uSkinSurface.w, 0.0, 1.0) : clamp01((age_years - 28.0) / 54.0) * 0.72;
  float ger_el = max(ss01(0.50, 1.0, age_el), ss01(55.0, 90.0, age_years));
  float rim_fw = (fair_north_w > 0.0) ? clamp01(fair_north_w) : 0.0;
  if (ger_el <= 0.005 && rim_fw > 1e-4) {
    float fair_v = clamp(1.05 - mel * 2.2, 0.22, 1.0) * 0.64 * rim_fw;
    sp.albedo = clamp(sp.albedo * mix(vec3(1.0), vec3(1.008, 0.990, 0.956), fair_v), vec3(0.004), vec3(0.95));
  }
  if (is_male > 0.5) return;
  vec2 p_mm = ((hit.uv - vec2(0.110)) / 0.092) * 32.0;
  float r_mm = length(p_mm);
  if (r_mm > 29.0) return;
  float ang = (r_mm > 1e-4) ? atan(p_mm.y, p_mm.x) : 0.0;

  float n_edge = bsm_nac_fbm3(hit.pos * 120.0 + vec3(1.3, 2.7, -0.9));
  float n_stip = bsm_nac_vnoise3(hit.pos * 420.0 + vec3(-2.1, 4.3, 1.7));
  float n_fine = bsm_nac_vnoise3(hit.pos * 960.0 + vec3(5.2, -1.4, 3.8));
  float n_crepe = bsm_vnoise3(hit.pos * 1850.0 + vec3(-1.7, 2.9, -3.4), 0x51A7CA11u);
  float yg_auto = (1.0 - ss01(0.06, 0.32, ger_el)) * (1.0 - ss01(34.0, 48.0, age_years));
  float yf_w = max(ss01(0.25, 0.85, fair_north_w), yg_auto);
  float mel_t = ss01(0.055, 0.28, mel);
  float age_c = clamp(age_years, 18.0, 95.0);
  float age_m = ss01(32.0, 82.0, age_c);
  float age_90 = ss01(55.0, 92.0, age_c);

  float r_n = 5.10 * (1.0 + 0.022 * sin(ang * 3.0 - 0.5) + 0.015 * cos(ang * 5.0 + 1.2));
  float np_m = 1.0 - ss01(r_n * mix(0.72, 0.70, yf_w), r_n * mix(1.32, 1.34, yf_w), r_mm);
  float sulc_m = exp(-sq((r_mm - r_n * mix(1.18, 1.16, yf_w)) / 1.10));
  float tip_dimp = exp(-sq((r_mm / max(1.0, r_n)) / 0.26)) * yf_w;
  float lob_cr = pow(max(1e-6, 0.5 + 0.5 * cos(ang * 5.0 + 0.6 + (r_mm / r_n) * 1.4 + (n_edge - 0.5) * 2.2)), 1.8) *
                 ss01(mix(0.5, 1.1, yf_w), mix(1.8, 2.0, yf_w), r_mm) * (1.0 - ss01(2.8, 4.1, r_mm));

  float r_leg = 18.0 * (1.0 + 0.028 * sin(ang * 3.0 + 0.7) + 0.018 * cos(ang * 5.0 - 1.3) + 0.010 * sin(ang * 9.0 + 2.0)) + (n_edge - 0.5) * 1.4;
  float r_edge = mix(r_leg, gpu_nac_areola_radius_mm(ang, age_years) + (n_edge - 0.5) * 3.4 + (n_stip - 0.5) * 1.6, yf_w);
  float ar_core = 1.0 - ss01(r_edge - mix(5.2, 4.4, yf_w), r_edge + mix(3.8, 4.6, yf_w), r_mm);
  float ar_dense = 1.0 - ss01(0.28, 1.12, clamp01(r_mm / max(4.0, r_edge)));
  float halo_b = (1.0 - ss01(r_edge - 2.6, r_edge + mix(4.8, 5.8, yf_w), r_mm)) * ss01(r_edge - 5.8, r_edge - 1.0, r_mm);
  float stip = ss01(0.34 - 0.06 * yf_w, 0.78, n_edge * 0.55 + n_stip * 0.45) * halo_b * mix(0.22, 0.30, yf_w);
  float ar_m = clamp01(ar_core * mix(1.0, 0.52 + 0.48 * ar_dense, yf_w) + stip) * (1.0 - ss01(23.5 - 2.0 * yf_w, 28.5 - 1.3 * yf_w, r_mm));

  const vec3 kTb[12] = vec3[12](
    vec3(0.18, 11.4, 1.45), vec3(0.74, 14.3, 1.35), vec3(1.26, 10.6, 1.55), vec3(1.79, 15.0, 1.40),
    vec3(2.34, 11.8, 1.60), vec3(2.91, 14.1, 1.32), vec3(3.49, 11.0, 1.48), vec3(3.96, 15.3, 1.42),
    vec3(4.50, 12.2, 1.52), vec3(5.08, 10.5, 1.38), vec3(5.61, 14.5, 1.50), vec3(6.04, 12.4, 1.36)
  );
  float mont_w = 0.0, mont_ring = 0.0; vec2 dm = vec2(0.0);
  float d2_cut = mix(5.5, 7.5, yf_w), g_exp = mix(1.25, 1.55, yf_w);
  for (int i = 0; i < 12; ++i) {
    vec2 dp = p_mm - vec2(cos(kTb[i].x), sin(kTb[i].x)) * kTb[i].y;
    float ir2 = 1.0 / (kTb[i].z * kTb[i].z);
    float d2 = dot(dp, dp) * ir2;
    if (d2 < d2_cut) {
      float g = exp(-d2 * g_exp);
      float ring = exp(-sq((sqrt(max(0.0, d2)) - 1.18) / 0.34)) * (1.0 - 0.72 * g) * yf_w;
      mont_w = max(mont_w, g);
      mont_ring = max(mont_ring, ring);
      float sl = g * 2.9 - ring * 2.4;
      dm += dp * (ir2 * sl);
    }
  }
  float nac_w = clamp01(max(ar_m, np_m));
  if (nac_w <= 1e-4) return;

  float inner_k = ss01(0.36, 0.96, ar_dense) * (1.0 - 0.45 * np_m);
  float ar_s = mix(1.0, 0.95, age_m * 0.55), np_s = mix(1.0, 0.98, age_m * 0.55);
  vec3 ar_col = vec3(
    mix(mix(0.77, 0.50, mel_t), mix(mix(0.83, 0.56, mel_t), mix(0.73, 0.48, mel_t), inner_k), yf_w) * ar_s,
    mix(mix(0.50, 0.36, mel_t), mix(mix(0.62, 0.43, mel_t), mix(0.50, 0.34, mel_t), inner_k), yf_w) * np_s,
    mix(mix(0.52, 0.33, mel_t), mix(mix(0.59, 0.40, mel_t), mix(0.49, 0.32, mel_t), inner_k), yf_w)
  );
  vec3 np_col = vec3(
    mix(mix(0.66, 0.41, mel_t), mix(0.70, 0.44, mel_t), yf_w) * ar_s,
    mix(mix(0.38, 0.28, mel_t), mix(0.46, 0.30, mel_t), yf_w) * np_s,
    mix(mix(0.40, 0.26, mel_t), mix(0.45, 0.28, mel_t), yf_w)
  );
  vec3 mc = mix(ar_col, np_col, np_m);
  mc = mix(mc, vec3(0.86, 0.72, 0.69), vec3(0.30, 0.40, 0.36) * age_90);
  float nac_w_eff = nac_w * (1.0 - 0.24 * age_90);
  float rad_wave = (0.5 + 0.5 * sin(ang * 17.0 + n_edge * 4.2 + r_mm * 1.15)) * yf_w;
  float ar_tex = 1.0 + (n_edge - 0.5) * (0.07 + 0.05 * yf_w) + (n_fine - 0.5) * (0.04 + 0.015 * yf_w) +
                 (n_stip - 0.5) * (0.08 * yf_w) + (rad_wave - 0.25 * yf_w) * 0.065 * ar_m * (1.0 - 0.65 * np_m);
  vec3 leg_tb = mix(vec3(1.0), ar_col, 0.72);
  float tb_w = clamp01(mont_w * (0.20 + 0.34 * yf_w));
  mc = mix(mc, mix(leg_tb, vec3(0.96, 0.85, 0.77), yf_w), tb_w) * ar_tex;
  float shadow_k = 1.0 - yf_w * (0.12 * mont_ring + 0.085 * tip_dimp + 0.12 * sulc_m + 0.038 * lob_cr) -
                   (1.0 - yf_w) * (0.045 * sulc_m + 0.055 * lob_cr);
  mc *= vec3(shadow_k, shadow_k * (1.0 + 0.008 * yf_w * tip_dimp), shadow_k * (1.0 + 0.018 * yf_w * tip_dimp));
  sp.albedo = clamp(sp.albedo * mix(vec3(1.0), mc, nac_w_eff), vec3(0.004), vec3(0.95));

  sp.roughness = clamp(sp.roughness + 0.062 * ar_m + 0.028 * np_m - 0.022 * mont_w + yf_w * (0.010 * ar_m + 0.050 * mont_ring + 0.055 * sulc_m), 0.24, 0.78);
  sp.spec_weight = clamp(sp.spec_weight * (1.0 - 0.12 * ar_m + 0.06 * mont_w + yf_w * (-0.02 * ar_m + 0.14 * mont_w - 0.15 * mont_ring - 0.12 * sulc_m)), 0.10, 0.88);
  sp.cc_weight = clamp(sp.cc_weight * (1.0 - 0.22 * ar_m + yf_w * (-0.04 * ar_m + 0.30 * mont_w)), 0.0, 0.85);
  sp.sss_mfp *= mix(vec3(1.0), vec3(0.94, mix(0.80, 0.78, yf_w), mix(0.80, 0.78, yf_w)), nac_w);

  vec3 ns = hit.n_shade;
  float tl = length(vec2(ns.z, ns.x));
  vec3 t_v = (tl > 1e-3) ? vec3(ns.z / tl, 0.0, -ns.x / tl) : vec3(1.0, 0.0, 0.0);
  vec3 b_v = cross(ns, t_v);
  float rug_w = (n_edge - 0.5) * 4.2;
  float rug_g = cos(r_mm * 6.2 + rug_w * 7.0 + 0.95 * sin(ang * 5.0 + r_mm * 1.9)) *
                ar_m * (1.0 - 0.65 * np_m) * mix(0.045, 0.038, yf_w);
  float crepe_r = ((n_crepe - 0.5) * 0.095 + (n_fine - 0.5) * 0.065 + (n_stip - 0.5) * 0.060 * ar_m) *
                  ar_m * (1.0 - 0.55 * np_m) * yf_w;
  float sulc_g = (r_mm - r_n * 1.16) / 1.15 * sulc_m * 0.16 * yf_w;
  float gx = dm.x * mix(0.08, 0.16, yf_w) + cos(ang) * (rug_g + sulc_g) + crepe_r + (1.0 - yf_w) * (n_fine - 0.5) * 0.036 * ar_m;
  float gy = dm.y * mix(0.08, 0.16, yf_w) + sin(ang) * (rug_g + sulc_g) + crepe_r * 0.85 + (1.0 - yf_w) * (n_stip - 0.5) * 0.036 * ar_m;
  sp.bump_n = safe_norm(sp.bump_n + t_v * gx + b_v * gy);
}
)GLSL"
#else
R"GLSL(
void apply_gpu_nac_shading(HitInfo hit, float fair_north_w, inout SurfProps sp) {}
)GLSL"
#endif
;
