// SPDX-License-Identifier: AGPL-3.0-only
// GLSL ES 3.20 apartment architectural material suite (IDs 240..254) + clear glass & silvered mirror scatter.
// Included directly by `pt_gpu_compute.cpp` to maintain CPU/GPU path tracer parity on Mesa Intel Iris Xe.
constexpr const char* kGlslApartment = R"GLSL(
uint apt_hash_u32(uint x) {
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x;
}
float apt_hash_i2(int ix, int iy, uint salt) {
  uint h = apt_hash_u32(uint(ix) * 374761393u + uint(iy) * 668265263u + salt * 2246822519u + 0x9e3779b9u);
  return float(h >> 8u) * (1.0 / 16777216.0);
}
float apt_hash_i3(int ix, int iy, int iz, uint salt) {
  uint h = apt_hash_u32(uint(ix) * 374761393u + uint(iy) * 668265263u + uint(iz) * 2147483647u + salt * 2246822519u + 0x85ebca6bu);
  return float(h >> 8u) * (1.0 / 16777216.0);
}
float apt_quintic(float t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
float apt_vnoise2(float x, float y, uint salt) {
  float fx0 = floor(x), fy0 = floor(y); int ix = int(fx0), iy = int(fy0);
  float tx = apt_quintic(x - fx0), ty = apt_quintic(y - fy0);
  return mix(mix(apt_hash_i2(ix, iy, salt), apt_hash_i2(ix + 1, iy, salt), tx),
             mix(apt_hash_i2(ix, iy + 1, salt), apt_hash_i2(ix + 1, iy + 1, salt), tx), ty);
}
float apt_vnoise3(vec3 p, uint salt) {
  vec3 fp = floor(p); ivec3 ip = ivec3(fp);
  float tx = apt_quintic(p.x - fp.x), ty = apt_quintic(p.y - fp.y), tz = apt_quintic(p.z - fp.z);
  float x00 = mix(apt_hash_i3(ip.x, ip.y, ip.z, salt), apt_hash_i3(ip.x + 1, ip.y, ip.z, salt), tx);
  float x10 = mix(apt_hash_i3(ip.x, ip.y + 1, ip.z, salt), apt_hash_i3(ip.x + 1, ip.y + 1, ip.z, salt), tx);
  float x01 = mix(apt_hash_i3(ip.x, ip.y, ip.z + 1, salt), apt_hash_i3(ip.x + 1, ip.y, ip.z + 1, salt), tx);
  float x11 = mix(apt_hash_i3(ip.x, ip.y + 1, ip.z + 1, salt), apt_hash_i3(ip.x + 1, ip.y + 1, ip.z + 1, salt), tx);
  return mix(mix(x00, x10, ty), mix(x01, x11, ty), tz);
}
float apt_fbm2(float x, float y, uint salt) {
  float s = 0.56 * apt_vnoise2(x, y, salt);
  float x1 = x * 1.62 - y * 1.24 + 3.17, y1 = x * 1.24 + y * 1.62 + 5.71;
  s += 0.29 * apt_vnoise2(x1, y1, salt + 11u);
  return s + 0.15 * apt_vnoise2(x1 * 1.66 - y1 * 1.18 + 7.43, x1 * 1.18 + y1 * 1.66 + 2.89, salt + 29u);
}
float apt_fbm3(vec3 p, uint salt) {
  return 0.55 * apt_vnoise3(p, salt) + 0.30 * apt_vnoise3(p * 2.04 + vec3(3.1, 5.7, 1.9), salt + 17u) +
         0.15 * apt_vnoise3(p * 4.13 + vec3(7.3, 2.4, 6.1), salt + 43u);
}
void apt_frame(vec3 pos, vec3 n, out vec3 t, out vec3 b, out float u, out float v) {
  vec3 a = abs(n);
  if (a.y >= a.x && a.y >= a.z) {
    t = safe_norm(vec3(1.0, 0.0, 0.0) - n * n.x); b = safe_norm(cross(n, t)); u = pos.x; v = pos.z;
  } else if (a.x >= a.z) {
    float sx = (n.x >= 0.0) ? 1.0 : -1.0;
    t = safe_norm(vec3(0.0, 0.0, sx) - n * (sx * n.z)); b = safe_norm(vec3(0.0, 1.0, 0.0) - n * n.y); u = pos.z; v = pos.y;
  } else {
    float sz = (n.z >= 0.0) ? 1.0 : -1.0;
    t = safe_norm(vec3(sz, 0.0, 0.0) - n * (sz * n.x)); b = safe_norm(vec3(0.0, 1.0, 0.0) - n * n.y); u = pos.x; v = pos.y;
  }
}
vec3 apt_bump(vec3 n, vec3 t, vec3 b, float gx, float gy) {
  vec3 pn = safe_norm(n + t * clamp(gx, -0.42, 0.42) + b * clamp(gy, -0.42, 0.42));
  return (dot(pn, n) > 0.25) ? pn : n;
}
void eval_apartment_mat(HitInfo hit, vec3 wo, inout SurfProps sp) {
  vec3 n = safe_norm(hit.n_shade); float ao = clamp01(hit.ao), u_uv = hit.uv.x, v_uv = hit.uv.y;
  sp.cls = 0; sp.albedo = vec3(0.5); sp.emissive = vec3(0.0); sp.sss_mfp = vec3(0.001); sp.sheen_tint = vec3(1.0);
  sp.scatter_tint = vec3(1.0); sp.roughness = 0.70; sp.ior = 1.48; sp.spec_weight = 0.25;
  sp.sheen_weight = 0.0; sp.cc_weight = 0.0; sp.cc_rough = 0.12; sp.turbidity = 0.0; sp.g_hg = 0.0; sp.bump_n = n;
  vec3 st, sb; float su, sv; apt_frame(hit.pos, n, st, sb, su, sv); uint m = hit.mat_id;
  if (m == 240u) {
    float pw = 0.18, pl = 1.50, rf = floor(sv / pw); int ri = int(rf), rm3 = ((ri % 3) + 3) % 3;
    float rsh = (float(rm3) * (1.0 / 3.0) + 0.17 + (apt_hash_i2(ri, 17, 101u) - 0.5) * 0.22) * pl;
    float us = su + rsh, cf = floor(us / pl); int ci = int(cf);
    float um = us - cf * pl, vm = sv - rf * pw;
    float dve = min(vm, pw - vm), due = min(um, pl - um);
    float grv = max(1.0 - ss01(0.0008, 0.0020, dve), 1.0 - ss01(0.0007, 0.0018, due));
    float bv = (1.0 - ss01(0.0010, 0.0046, dve)) * ((vm < pw - vm) ? -1.0 : 1.0);
    float bu = (1.0 - ss01(0.0010, 0.0040, due)) * ((um < pl - um) ? -1.0 : 1.0);
    float h_t = apt_hash_i2(ci, ri, 211u), h_w = apt_hash_i2(ci, ri, 307u), h_ox = apt_hash_i2(ci, ri, 409u) * 37.0;
    float h_oz = apt_hash_i2(ci, ri, 521u) * 29.0, h_fr = 0.88 + 0.28 * apt_hash_i2(ci, ri, 613u), h_rg = apt_hash_i2(ci, ri, 733u);
    float kb = 0.0, kc = 0.0;
    if (apt_hash_i2(ci, ri, 857u) > 0.70) {
      float dxk = (um - (0.18 + 0.64 * apt_hash_i2(ci, ri, 919u)) * pl) * 3.8;
      float dzk = (vm - (0.24 + 0.52 * apt_hash_i2(ci, ri, 977u)) * pw) * 18.0;
      float r2 = dxk * dxk + dzk * dzk; kb = exp(-r2 * 1.35) * 1.45; kc = exp(-r2 * 11.5);
    }
    float gx = um * 0.62 + h_ox, gz = vm * 14.0 * h_fr + h_oz;
    float rc = gz * 2.55 + (apt_fbm2(gx * 1.15, gz * 0.34, 1103u) - 0.5) * 2.62 + 0.22 * sin(um * (2.0 + 0.9 * h_t) + h_ox) + kb;
    float lw = pow(max(1e-6, 0.5 + 0.5 * sin(rc * kTwoPi)), 2.35);
    float fm = apt_vnoise2(um * 14.0 + h_ox * 1.7, vm * 240.0 + h_oz * 2.3, 1217u);
    float fh = apt_vnoise2(um * 38.0 + h_ox * 2.9, vm * 520.0 + h_oz * 3.1, 1301u);
    float op = ss01(0.74, 0.94, fm) * 0.72 + ss01(0.70, 0.92, fh) * 0.28;
    float mr = ss01(0.72, 0.90, apt_vnoise2(um * 46.0 + h_ox, vm * 26.0 + h_oz, 1409u)) * 0.06;
    vec3 col = mix(mix(vec3(0.58, 0.445, 0.275), vec3(0.51, 0.375, 0.220), h_w),
                   mix(vec3(0.41, 0.285, 0.155), vec3(0.35, 0.235, 0.125), h_w), clamp01(lw * 0.68 + (fm - 0.5) * 0.20)) * (0.90 + 0.20 * h_t);
    col = mix(col, vec3(0.26, 0.175, 0.095), op * 0.30) + vec3(0.08, 0.065, 0.045) * mr;
    col = mix(mix(col, vec3(0.17, 0.100, 0.052), kc * 0.74), vec3(0.12, 0.078, 0.044), grv * 0.86) * (1.0 - 0.14 * max(abs(bv), abs(bu)));
    sp.albedo = clamp(col * (0.74 + 0.26 * ao), vec3(0.03), vec3(0.84));
    float hdu = (apt_vnoise2((um + 0.0018) * 38.0 + h_ox * 2.9, vm * 480.0 + h_oz * 3.1, 1301u) - fh) * 0.022;
    float hdv = (apt_vnoise2(um * 38.0 + h_ox * 2.9, (vm + 0.0009) * 480.0 + h_oz * 3.1, 1301u) - fh) * 0.048 + cos(rc * kTwoPi) * 0.016;
    sp.bump_n = apt_bump(n, st, sb, bu * 0.28 + hdu * (1.0 - grv), bv * 0.28 + hdv * (1.0 - grv));
    sp.roughness = mix(clamp(0.245 + 0.045 * h_rg + 0.055 * op + 0.020 * (1.0 - lw), 0.24, 0.36), 0.78, grv);
    sp.ior = 1.50; sp.spec_weight = mix(0.56, 0.14, grv); sp.cc_weight = 0.42 * (1.0 - grv); sp.cc_rough = 0.16 + 0.06 * h_rg;
  } else if (m == 241u) {
    float cl = apt_fbm3(hit.pos * 0.85, 2111u) - 0.5;
    float stp = apt_vnoise3(hit.pos * 145.0, 2203u) * 0.62 + apt_vnoise3(hit.pos * 310.0 + vec3(2.3, 4.1, 1.7), 2311u) * 0.38;
    vec3 bc = mix(vec3(0.78, 0.75, 0.70), vec3(0.795, 0.755, 0.690), (1.0 - ss01(0.05, 1.35, hit.pos.y)) * 0.45);
    bc = mix(bc, vec3(0.835, 0.820, 0.785), ss01(-0.55, -0.88, n.y) * 0.65) * (1.0 + cl * 0.032 + (stp - 0.5) * 0.016);
    sp.albedo = clamp(bc * (0.72 + 0.28 * ao), vec3(0.12), vec3(0.90));
    float gx = (apt_vnoise3((hit.pos + st * 0.0022) * 180.0, 2203u) - apt_vnoise3((hit.pos - st * 0.0022) * 180.0, 2203u)) * 0.032;
    float gy = (apt_vnoise3((hit.pos + sb * 0.0022) * 180.0, 2203u) - apt_vnoise3((hit.pos - sb * 0.0022) * 180.0, 2203u)) * 0.032;
    sp.bump_n = apt_bump(n, st, sb, gx, gy); sp.roughness = clamp(0.74 + (stp - 0.5) * 0.05, 0.70, 0.78); sp.ior = 1.46; sp.spec_weight = 0.24;
  } else if (m == 242u) {
    float ts = 0.60, fi = floor(su / ts), fj = floor(sv / ts); int ti = int(fi), tj = int(fj);
    float lu = su - fi * ts, lv = sv - fj * ts, du = min(lu, ts - lu), dv = min(lv, ts - lv);
    float gr = max(1.0 - ss01(0.0007, 0.0018, du), 1.0 - ss01(0.0007, 0.0018, dv));
    float bu = (1.0 - ss01(0.0010, 0.0044, du)) * ((lu < ts - lu) ? -1.0 : 1.0);
    float bv = (1.0 - ss01(0.0010, 0.0044, dv)) * ((lv < ts - lv) ? -1.0 : 1.0);
    float ht = apt_hash_i2(ti, tj, 3109u), ang = apt_hash_i2(ti, tj, 3203u) * kTwoPi;
    float ox = apt_hash_i2(ti, tj, 3307u) * 19.0, oy = apt_hash_i2(ti, tj, 3407u) * 19.0, hrg = apt_hash_i2(ti, tj, 3511u);
    float ca = cos(ang), sa = sin(ang), ru = (lu * ca - lv * sa) * 4.2 + ox, rv = (lu * sa + lv * ca) * 4.2 + oy;
    float sw = apt_fbm2(ru * 1.4, rv * 0.65, 3607u), bn = apt_fbm2(ru * 0.85 + sw * 1.15, rv * 2.6 - sw * 0.55, 3701u);
    float vn = pow(max(1e-6, clamp01(1.0 - abs(apt_fbm2(ru * 2.2 + bn * 1.4, rv * 1.5, 3803u) * 2.0 - 1.0))), 5.5);
    float spk = apt_vnoise2(lu * 64.0 + ox, lv * 64.0 + oy, 3907u) - 0.5;
    vec3 stc = mix(vec3(0.40, 0.39, 0.37), vec3(0.53, 0.515, 0.485), clamp01(bn * 0.68 + sw * 0.32)) * (0.94 + 0.12 * ht);
    stc = mix(stc, vec3(0.64, 0.625, 0.59), vn * 0.34) * (1.0 + spk * 0.055);
    sp.albedo = clamp(mix(stc, vec3(0.25, 0.245, 0.235), gr) * (0.74 + 0.26 * ao), vec3(0.06), vec3(0.82));
    float gx = (apt_vnoise2((lu + 0.004) * 58.0 + ox, lv * 58.0 + oy, 3907u) - apt_vnoise2((lu - 0.004) * 58.0 + ox, lv * 58.0 + oy, 3907u)) * 0.028;
    float gy = (apt_vnoise2(lu * 58.0 + ox, (lv + 0.004) * 58.0 + oy, 3907u) - apt_vnoise2(lu * 58.0 + ox, (lv - 0.004) * 58.0 + oy, 3907u)) * 0.028;
    sp.bump_n = apt_bump(n, st, sb, bu * 0.30 + gx * (1.0 - gr), bv * 0.30 + gy * (1.0 - gr));
    sp.roughness = mix(clamp(0.31 + 0.08 * (1.0 - bn) + 0.06 * hrg - 0.03 * vn, 0.30, 0.46), 0.88, gr);
    sp.ior = 1.54; sp.spec_weight = mix(0.54, 0.12, gr); sp.cc_weight = 0.16 * (1.0 - gr); sp.cc_rough = 0.24;
  } else if (m == 243u) {
    float tw = 0.220, th = 0.075, rf = floor(sv / th); int ri = int(rf);
    float uo = ((ri & 1) != 0) ? (0.5 * tw) : 0.0, cf = floor((su + uo) / tw); int ci = int(cf);
    float lu = (su + uo) - cf * tw, lv = sv - rf * th, du = min(lu, tw - lu), dv = min(lv, th - lv);
    float gr = max(1.0 - ss01(0.0006, 0.0015, du), 1.0 - ss01(0.0006, 0.0015, dv));
    float cu = (1.0 - ss01(0.0010, 0.0065, du)) * ((lu < tw - lu) ? -1.0 : 1.0);
    float cv = (1.0 - ss01(0.0010, 0.0055, dv)) * ((lv < th - lv) ? -1.0 : 1.0);
    float ht = apt_hash_i2(ci, ri, 4111u), hg = apt_hash_i2(ci, ri, 4217u);
    sp.bump_n = apt_bump(n, st, sb, cu * 0.24 + cos(lu * 38.0 + hg * kTwoPi) * 0.011 * (1.0 - gr),
                         cv * 0.24 + cos(lv * 54.0 + ht * kTwoPi) * 0.011 * (1.0 - gr));
    vec3 tc = mix(vec3(0.835, 0.822, 0.792), vec3(0.875, 0.862, 0.835), ht);
    sp.albedo = clamp(mix(tc, vec3(0.46, 0.46, 0.45), gr) * (0.76 + 0.24 * ao), vec3(0.12), vec3(0.92));
    sp.roughness = mix(0.11 + (hg - 0.5) * 0.02, 0.88, gr); sp.ior = 1.54; sp.spec_weight = mix(0.74, 0.10, gr);
    sp.cc_weight = 0.72 * (1.0 - gr); sp.cc_rough = 0.052;
  } else if (m == 244u) {
    sp.cls = 2; sp.albedo = vec3(0.96, 0.99, 0.97); sp.ior = 1.52; sp.roughness = 0.025; sp.spec_weight = 1.0;
  } else if (m == 245u) {
    sp.cls = 5; sp.albedo = vec3(0.93, 0.95, 0.94); sp.roughness = 0.014; sp.ior = 1.52; sp.spec_weight = 1.0;
  } else if (m == 246u) {
    sp.cls = 4; vec3 bc = vec3(0.73, 0.69, 0.62);
    if (u_uv < 0.36) bc = mix(vec3(0.58, 0.54, 0.48), bc, ss01(0.16, 0.36, u_uv));
    else if (u_uv < 0.68) bc = mix(bc, vec3(0.76, 0.55, 0.53), ss01(0.56, 0.65, u_uv));
    else bc = mix(vec3(0.76, 0.55, 0.53), vec3(0.85, 0.83, 0.79), ss01(0.72, 0.82, u_uv));
    float wu = su * 1150.0, wv = sv * 1150.0;
    float slu = apt_vnoise2(su * 14.0, sv * 145.0, 5101u) - 0.5, slv = apt_vnoise2(su * 145.0, sv * 14.0, 5209u) - 0.5;
    float yc = apt_vnoise2(su * 290.0, sv * 290.0, 5261u) - 0.5, bcl = apt_vnoise3(hit.pos * 185.0, 5303u) - 0.5;
    float tm = 1.0 + 0.016 * sin(wu) + 0.016 * sin(wv) + yc * 0.055 + (slu + slv) * 0.075 + bcl * 0.055 + (apt_fbm3(hit.pos * 3.8, 5407u) - 0.5) * 0.055;
    sp.albedo = clamp(bc * tm * (0.58 + 0.42 * ao), vec3(0.06), vec3(0.92));
    sp.bump_n = apt_bump(n, st, sb, cos(wu) * 0.055 + slu * 0.060 + yc * 0.040, cos(wv) * 0.055 + slv * 0.060 - yc * 0.040);
    sp.roughness = clamp(0.84 + bcl * 0.06, 0.78, 0.90); sp.ior = 1.48; sp.spec_weight = 0.14;
    sp.sheen_weight = 0.54; sp.sheen_tint = mix(bc, vec3(0.96, 0.94, 0.90), 0.55);
  } else if (m == 247u) {
    sp.cls = 4;
    if (abs(n.y) < 0.62 || u_uv > 0.72) {
      vec3 tb = (u_uv > 0.84) ? vec3(0.82, 0.79, 0.74) : ((u_uv < 0.35) ? vec3(0.58, 0.63, 0.60) : vec3(0.77, 0.74, 0.69));
      float rph = su * 290.0, lp = apt_vnoise3(hit.pos * 460.0, 6101u) - 0.5, flp = apt_vnoise3(hit.pos * 920.0, 6203u) - 0.5;
      sp.albedo = clamp(tb * (0.98 + 0.05 * sin(rph) + 0.10 * lp) * (0.56 + 0.44 * ao), vec3(0.08), vec3(0.90));
      sp.bump_n = apt_bump(n, st, sb, cos(rph) * 0.12 + lp * 0.08, flp * 0.10);
      sp.sheen_tint = mix(tb, vec3(0.96, 0.95, 0.92), 0.50);
    } else {
      float bs = ((int(floor(sv * 72.0)) & 1) != 0) ? 1.0 : -1.0;
      float bph = su * 145.0 + bs * sv * 210.0, rph = sv * 72.0 * kTwoPi;
      float brd = 0.5 + 0.5 * sin(bph), wp = apt_vnoise2(su * 240.0, sv * 240.0, 6301u) - 0.5;
      float jf = ss01(0.72, 0.92, apt_vnoise2(su * 38.0, sv * 110.0, 6421u));
      vec3 rg = mix(vec3(0.66, 0.61, 0.53), vec3(0.46, 0.39, 0.295), clamp01(0.28 * (1.0 - brd) + 0.38 * jf));
      sp.albedo = clamp(rg * (0.98 + 0.07 * sin(rph) + 0.08 * wp) * (0.58 + 0.42 * ao), vec3(0.08), vec3(0.85));
      sp.bump_n = apt_bump(n, st, sb, cos(bph) * 0.11 + wp * 0.07, cos(rph) * 0.13 + bs * cos(bph) * 0.06);
      sp.sheen_tint = mix(vec3(0.66, 0.61, 0.53), vec3(0.94, 0.91, 0.85), 0.45);
    }
    sp.roughness = 0.91; sp.ior = 1.46; sp.spec_weight = 0.08; sp.sheen_weight = 0.62;
  } else if (m == 248u) {
    float gr = (apt_vnoise3(hit.pos * 18.0, 7103u) - 0.5) * 0.008;
    sp.albedo = clamp(vec3(0.88, 0.89, 0.88) * (0.78 + 0.22 * ao) * (1.0 + gr), vec3(0.20), vec3(0.94));
    sp.bump_n = apt_bump(n, st, sb, gr * 0.5, gr * 0.5); sp.roughness = 0.10; sp.ior = 1.54;
    sp.spec_weight = 0.82; sp.cc_weight = 0.80; sp.cc_rough = 0.075;
  } else if (m == 249u) {
    sp.cls = 5; float br = apt_vnoise2(su * 22.0, sv * 460.0, 8101u) * 0.65 + apt_vnoise2(su * 48.0, sv * 980.0, 8209u) * 0.35;
    vec3 mc = (u_uv < 0.35) ? vec3(0.86, 0.69, 0.36) : ((u_uv >= 0.72) ? vec3(0.88, 0.90, 0.92) : vec3(0.78, 0.80, 0.82));
    float brg = (u_uv < 0.35) ? 0.205 : ((u_uv >= 0.72) ? 0.155 : 0.195);
    sp.albedo = clamp(mc * (0.96 + 0.08 * (br - 0.5)) * (0.84 + 0.16 * ao), vec3(0.25), vec3(0.96));
    sp.roughness = clamp(brg + (br - 0.5) * 0.065, 0.15, 0.24); sp.ior = 2.20; sp.spec_weight = 1.0;
    sp.bump_n = apt_bump(n, st, sb, 0.0, (br - 0.5) * ((u_uv >= 0.72) ? 0.008 : 0.022));
  } else if (m == 250u) {
    if (u_uv >= 0.78) {
      sp.albedo = vec3(0.035, 0.038, 0.042); sp.roughness = 0.16; sp.ior = 1.78; sp.spec_weight = 0.85; sp.cc_weight = 0.45; sp.cc_rough = 0.16;
    } else {
      float gn = apt_vnoise3(hit.pos * 340.0, 9103u) - 0.5, mc = apt_fbm3(hit.pos * 6.5, 9209u) - 0.5;
      sp.albedo = clamp(vec3(0.044, 0.046, 0.050) * (1.0 + mc * 0.10 + gn * 0.08) * (0.78 + 0.22 * ao), vec3(0.015), vec3(0.14));
      sp.roughness = clamp(0.295 + gn * 0.075 + mc * 0.04, 0.20, 0.35); sp.ior = 1.95; sp.spec_weight = 0.82; sp.cc_weight = 0.20; sp.cc_rough = 0.24;
      float gx = (apt_vnoise3((hit.pos + st * 0.0015) * 340.0, 9103u) - apt_vnoise3((hit.pos - st * 0.0015) * 340.0, 9103u)) * 0.024;
      float gy = (apt_vnoise3((hit.pos + sb * 0.0015) * 340.0, 9103u) - apt_vnoise3((hit.pos - sb * 0.0015) * 340.0, 9103u)) * 0.024;
      sp.bump_n = apt_bump(n, st, sb, gx, gy);
    }
  } else if (m == 251u) {
    float wv = (apt_vnoise2(su * 260.0, sv * 260.0, 10103u) - 0.5) * 0.05;
    sp.albedo = clamp(vec3(0.92, 0.87, 0.78) * (1.0 + wv), vec3(0.75), vec3(0.96)); sp.roughness = 0.65; sp.ior = 1.45; sp.spec_weight = 0.18;
    float bh = 0.88 + 0.24 * exp(-sq((clamp01(v_uv) - 0.48) / 0.34));
    sp.emissive = (u_uv > 0.82) ? vec3(6.56, 4.72, 2.85) : (vec3(6.08, 4.08, 2.32) * bh * (1.0 + wv * 0.45));
  } else if (m == 252u) {
    vec3 ga = st;
    if (dot(hit.fiber, hit.fiber) > 0.25) { vec3 pr = hit.fiber - n * dot(hit.fiber, n); if (dot(pr, pr) > 0.0625) ga = safe_norm(pr); }
    vec3 ca = safe_norm(cross(n, ga)); float al = dot(hit.pos, ga), ac = dot(hit.pos, ca), dp = dot(hit.pos, n);
    float wp = (apt_fbm3(hit.pos * 2.8, 11113u) - 0.5) * 0.042;
    float rr = length(vec2(ac + wp, dp * 0.85 + wp * 0.7)) * 44.0 + apt_fbm3(vec3(al * 1.1, ac * 5.2, dp * 5.2), 11213u) * 1.15;
    float rg = pow(max(1e-6, 0.5 + 0.5 * sin(rr * kTwoPi)), 2.35);
    float fa = apt_vnoise3(vec3(al * 18.0, ac * 260.0, dp * 260.0), 11311u), fb = apt_vnoise3(vec3(al * 48.0, ac * 520.0, dp * 520.0), 11411u);
    float pr = ss01(0.72, 0.93, fa) * 0.68 + (fb - 0.5) * 0.24;
    vec3 ew = (u_uv > 0.68) ? vec3(0.58, 0.44, 0.275) : ((u_uv < 0.30) ? vec3(0.38, 0.255, 0.140) : vec3(0.50, 0.355, 0.200));
    vec3 lw = (u_uv > 0.68) ? vec3(0.43, 0.305, 0.172) : ((u_uv < 0.30) ? vec3(0.24, 0.155, 0.080) : vec3(0.35, 0.230, 0.122));
    vec3 wd = mix(mix(ew, lw, clamp01(rg * 0.58 + (fa - 0.5) * 0.24)), lw * 0.72, clamp01(pr) * 0.28);
    sp.albedo = clamp(wd * (0.72 + 0.28 * ao), vec3(0.04), vec3(0.78));
    float gx = (apt_vnoise3(vec3((al + 0.002) * 42.0, ac * 440.0, dp * 440.0), 11411u) - fb) * 0.014;
    float gy = (apt_vnoise3(vec3(al * 42.0, (ac + 0.001) * 440.0, dp * 440.0), 11411u) - fb) * 0.036 + cos(rr * kTwoPi) * 0.012;
    sp.bump_n = apt_bump(n, ga, ca, gx, gy); sp.roughness = clamp(0.32 + pr * 0.05 - rg * 0.02, 0.28, 0.38);
    sp.ior = 1.50; sp.spec_weight = 0.50; sp.cc_weight = 0.26; sp.cc_rough = 0.20;
  } else if (m == 253u) {
    sp.cls = 4; float pt = apt_fbm3(hit.pos * 6.5, 12101u), fc = apt_vnoise3(hit.pos * 180.0, 12203u) - 0.5;
    float rd = abs(fract(abs(su) * 5.5 + 0.5) - 0.5 + (pt - 0.5) * 0.08);
    float lph = (rd * 8.5 - sv * 5.5 * 3.8 + (pt - 0.5) * 0.45) * kTwoPi;
    float vm = clamp01(max(exp(-rd * rd * 520.0) * 0.90, pow(max(1e-6, 0.5 + 0.5 * cos(lph)), 6.0) * (1.0 - ss01(0.36, 0.50, rd)) * 0.70));
    vec3 lf = mix(vec3(0.044, 0.155, 0.040), vec3(0.078, 0.228, 0.060), clamp01(0.35 * pt + 0.35 * clamp01(u_uv)));
    lf = mix(lf, vec3(0.115, 0.275, 0.072), vm * 0.32) * (1.0 + fc * 0.06);
    lf += vec3(0.045, 0.085, 0.012) * (pow(max(1e-6, 1.0 - clamp01(dot(n, wo))), 2.2) * 0.35);
    sp.albedo = clamp(lf * (0.68 + 0.32 * ao), vec3(0.018), vec3(0.42));
    sp.bump_n = apt_bump(n, st, sb, sin(lph) * 0.055 + fc * 0.018, -sin(lph) * 0.040 + fc * 0.018);
    sp.roughness = clamp(0.32 + vm * 0.04 - fc * 0.02, 0.28, 0.38); sp.ior = 1.48; sp.spec_weight = 0.58;
    sp.cc_weight = 0.44; sp.cc_rough = 0.17; sp.sheen_weight = 0.48; sp.sheen_tint = vec3(0.22, 0.46, 0.085);
  } else if (m == 254u) {
    vec3 bc = (u_uv >= 0.58) ? vec3(0.74, 0.365, 0.405) : ((u_uv >= 0.26 && u_uv <= 0.44) ? vec3(0.23, 0.255, 0.285) : vec3(0.20, 0.34, 0.47));
    float pb = sqrt(clamp01(apt_vnoise3(hit.pos * 340.0, 13103u) * 0.72 + apt_vnoise3(hit.pos * 680.0 + vec3(3.7, 1.9, 5.3), 13217u) * 0.28));
    float gx = (apt_vnoise3((hit.pos + st * 0.0011) * 340.0, 13103u) - apt_vnoise3((hit.pos - st * 0.0011) * 340.0, 13103u)) * 0.095;
    float gy = (apt_vnoise3((hit.pos + sb * 0.0011) * 340.0, 13103u) - apt_vnoise3((hit.pos - sb * 0.0011) * 340.0, 13103u)) * 0.095;
    sp.bump_n = apt_bump(n, st, sb, gx, gy); sp.albedo = clamp(bc * (0.94 + 0.11 * pb) * (0.68 + 0.32 * ao), vec3(0.04), vec3(0.88));
    sp.roughness = clamp(0.44 + (0.65 - pb) * 0.07, 0.40, 0.50); sp.ior = 1.49; sp.spec_weight = 0.46; sp.cc_weight = 0.10; sp.cc_rough = 0.34;
  }
}
vec3 eval_arch_glass_direct(SurfProps sp, HitInfo hit, vec3 wo, vec3 wi) {
  if (!hit.front_face) return vec3(0.0);
  vec3 n = (dot(sp.bump_n, wo) >= 0.0) ? sp.bump_n : -sp.bump_n;
  float ndl = dot(n, wi); if (ndl <= 0.0) return vec3(0.0);
  float ndv = max(1e-4, dot(n, wo)); vec3 h = safe_norm(wo + wi);
  float m = clamp01(1.0 - max(0.0, dot(wo, h))), m2 = m * m;
  float f_thin = min(0.68, 0.04 + 0.96 * (m2 * m2 * m));
  float re = max(0.025, sp.roughness), a = max(0.002, re * re);
  return vec3(f_thin * min(14.0, ggx_d(max(0.0, dot(n, h)), a) * smith_g(ndv, ndl, a)) * ndl);
}
bool sample_arch_glass_scatter(SurfProps sp, HitInfo hit, vec3 wo, inout uint rng, out vec3 out_wi, out vec3 out_w, out bool out_spec) {
  if (!hit.front_face) { out_wi = -wo; out_w = vec3(1.0); out_spec = true; return true; }
  vec3 n = (dot(sp.bump_n, wo) >= 0.0) ? sp.bump_n : -sp.bump_n;
  vec3 ng = (dot(hit.n_geom, wo) >= 0.0) ? hit.n_geom : -hit.n_geom;
  float ndv = clamp01(abs(dot(n, wo))), m = 1.0 - ndv, m2 = m * m;
  float f_thin = min(0.68, 0.04 + 0.96 * (m2 * m2 * m));
  if (rng_f(rng) < f_thin) {
    vec3 rd = safe_norm(reflect(-wo, n)), rt, rb; build_onb(rd, rt, rb);
    float ang = kTwoPi * rng_f(rng), rad = max(0.025, sp.roughness) * 0.45 * sqrt(rng_f(rng));
    out_wi = safe_norm(rd + rt * (rad * cos(ang)) + rb * (rad * sin(ang)));
    if (dot(out_wi, ng) <= 0.01) out_wi = (dot(rd, ng) > 0.01) ? rd : ng;
    out_w = vec3(1.0); out_spec = true;
  } else {
    out_wi = -wo; out_w = sp.albedo; out_spec = true;
  }
  return true;
}
bool sample_mirror_scatter(SurfProps sp, HitInfo hit, vec3 wo, inout uint rng, out vec3 out_wi, out vec3 out_w) {
  vec3 n = (dot(sp.bump_n, wo) >= 0.0) ? sp.bump_n : -sp.bump_n;
  vec3 ng = (dot(hit.n_geom, wo) >= 0.0) ? hit.n_geom : -hit.n_geom;
  float ndv = max(1e-4, dot(n, wo)), m = clamp01(1.0 - ndv), m5 = m * m * m * m * m;
  vec3 rd = safe_norm(reflect(-wo, n)), rt, rb; build_onb(rd, rt, rb);
  float ang = kTwoPi * rng_f(rng), rad = sp.roughness * sp.roughness * 2.0 * sqrt(rng_f(rng));
  out_wi = safe_norm(rd + rt * (rad * cos(ang)) + rb * (rad * sin(ang)));
  if (dot(out_wi, ng) <= 0.01) out_wi = (dot(rd, ng) > 0.01) ? rd : ng;
  out_w = sp.albedo + (vec3(1.0) - sp.albedo) * m5;
  return true;
}
vec3 apt_soft_clamp(vec3 c, float knee, float cap) {
  float l = luma3(c);
  if (l <= knee) return c;
  float ex = l - knee, sp = max(1e-4, cap - knee);
  float l_out = knee + sp * (ex / (ex + sp));
  return c * (l_out / max(1e-5, l));
}
vec3 g_apt_wt = vec3(0.0, 0.0, 0.75);
vec3 apt_room_radiosity(HitInfo hit, float light_yaw_deg) {
  float aos = clamp01(hit.ao), aok = 0.14 + 0.86 * aos * aos, dk = 0.16 + 0.84 * ss01(0.04, 0.55, hit.t);
  vec3 wk = safe_norm(rot_yaw(safe_norm(vec3(0.46, 0.62, 0.63)), light_yaw_deg));
  float wf = max(0.0, dot(hit.n_shade, wk)), hw = (0.45 + 0.55 * max(0.0, hit.n_shade.y)) * (0.86 + 0.24 * wf);
  vec3 cn = mix(vec3(0.51, 0.57, 0.67), vec3(0.54, 0.55, 0.58), wf * 0.65);
  vec3 base_rad = mix(cn, vec3(0.48, 0.41, 0.32), ss01(0.0, 0.75, -hit.n_shade.y) * 0.55) * (aok * dk * hw);
  float wg = g_apt_wt.x;
  g_apt_wt.x = 0.0;
  if (wg > 0.001) {
    float indoor_k = (0.35 + 0.65 * dk) * (1.0 - ss01(4.2, 6.2, hit.t));
    vec3 w_fill = vec3(0.84, 1.00, 1.20) * (wg * indoor_k * 0.78 / max(0.32, g_apt_wt.z));
    base_rad += apt_soft_clamp(w_fill, 0.58, 0.94);
  }
  return base_rad;
}
vec3 apt_skin_indoor_fill(vec3 exn, float ao, float light_yaw_deg) {
  vec3 wk = safe_norm(rot_yaw(safe_norm(vec3(0.46, 0.62, 0.63)), light_yaw_deg));
  float kw = ss01(-0.45, 0.85, dot(exn, wk)), aos = clamp01(ao);
  float up_w = 0.68 + 0.32 * clamp01(exn.y * 0.5 + 0.5), ao_m = 0.28 + 0.72 * aos;
  return mix(vec3(0.30, 0.42, 0.45), vec3(0.62, 0.75, 0.78), kw) * (up_w * ao_m);
}
vec3 apt_hair_indoor_fill(SurfProps sp, HitInfo hit, vec3 wo, float light_yaw_deg) {
  vec3 wk = safe_norm(rot_yaw(safe_norm(vec3(0.46, 0.62, 0.63)), light_yaw_deg));
  float hw = ss01(-0.35, 0.85, dot(hit.n_shade, wk));
  float scalp_g = ss01(0.32, 0.42, hit.ao), hl = luma3(sp.albedo), bl_s = ss01(0.030, 0.160, hl);
  vec3 ms_alb = mix(sp.albedo, sqrt(max(vec3(0.008), sp.albedo)) * vec3(0.96, 0.85, 0.64), bl_s * scalp_g * 0.78);
  float graz = sq(clamp01(1.0 - abs(dot(wo, hit.fiber)))) * (0.40 + 0.60 * hw);
  vec3 fill_i = mix(vec3(0.20, 0.21, 0.22), vec3(0.56, 0.52, 0.44), hw) * (0.42 + 0.58 * clamp01(hit.ao));
  return ms_alb * fill_i + vec3(0.16, 0.13, 0.08) * (bl_s * scalp_g * graz);
}
SurfProps apt_eval_surface_props(HitInfo hit, vec3 wo) {
  SurfProps sp = eval_surface_props(hit, wo);
  if (uFlagsSeed.z == 4u || uFlagsSeed.y == 8u) {
    if (hit.mat_id != 244u && hit.mat_id != 245u) {
      g_apt_wt.x = g_apt_wt.y;
      g_apt_wt.y = 0.0;
      g_apt_wt.z = clamp(luma3(sp.albedo), 0.32, 0.92);
      if (hit.mat_id >= 188u && hit.mat_id <= 193u && sp.cls == 4) {
        float cmin = min(sp.albedo.x, min(sp.albedo.y, sp.albedo.z));
        float cmax = max(sp.albedo.x, max(sp.albedo.y, sp.albedo.z));
        float ww = ss01(0.46, 0.72, cmin) * (1.0 - ss01(0.14, 0.28, cmax - cmin));
        if (ww > 0.001) {
          sp.albedo = clamp(sp.albedo, vec3(0.008), vec3(0.94));
          vec3 wk = safe_norm(rot_yaw(safe_norm(vec3(0.46, 0.62, 0.63)), uCamLensFloor.z));
          float ww_k = ss01(-0.45, 0.85, dot(hit.n_shade, wk));
          float ww_up = 0.78 + 0.22 * clamp01(hit.n_shade.y * 0.5 + 0.5);
          float ww_ao = 0.36 + 0.64 * clamp01(hit.ao);
          g_apt_wt.y = ww * (0.34 + 0.17 * ww_k) * ww_up * ww_ao;
        }
      }
    }
  } else {
    g_apt_wt.xy = vec2(0.0);
  }
  return sp;
}
#define eval_surface_props(h, w) apt_eval_surface_props((h), (w))
)GLSL";
