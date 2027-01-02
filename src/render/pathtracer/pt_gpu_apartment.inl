// SPDX-License-Identifier: AGPL-3.0-only
// GLSL ES 3.20 apartment architectural material suite (IDs 240..254), Baunatal exterior PBR parity (IDs 220..236),
// clear/tempered/smoked glass scatter, silvered mirror scatter, and harmonized indoor light-field.
// Included directly by `pt_gpu_compute.cpp` to maintain strict 1:1 CPU/GPU path tracer parity on Mesa Intel Iris Xe.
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
    float grv = max(1.0 - ss01(0.0009, 0.0024, dve), 1.0 - ss01(0.0008, 0.0022, due));
    float bv = (1.0 - ss01(0.0011, 0.0054, dve)) * ((vm < pw - vm) ? -1.0 : 1.0);
    float bu = (1.0 - ss01(0.0010, 0.0046, due)) * ((um < pl - um) ? -1.0 : 1.0);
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
    float lw = pow(max(1e-6, 0.5 + 0.5 * sin(rc * kTwoPi)), 2.15);
    float fm = apt_vnoise2(um * 14.0 + h_ox * 1.7, vm * 240.0 + h_oz * 2.3, 1217u);
    float fh = apt_vnoise2(um * 38.0 + h_ox * 2.9, vm * 520.0 + h_oz * 3.1, 1301u);
    float op = ss01(0.72, 0.93, fm) * 0.72 + ss01(0.68, 0.91, fh) * 0.28;
    float mr = ss01(0.71, 0.89, apt_vnoise2(um * 46.0 + h_ox, vm * 26.0 + h_oz, 1409u)) * 0.075;
    vec3 col = mix(mix(vec3(0.490, 0.348, 0.194), vec3(0.388, 0.258, 0.130), h_w),
                   mix(vec3(0.292, 0.184, 0.088), vec3(0.210, 0.125, 0.056), h_w), clamp01(lw * 0.76 + (fm - 0.5) * 0.24)) * (0.83 + 0.32 * h_t);
    col = mix(col, vec3(0.148, 0.090, 0.044), op * 0.38) + vec3(0.072, 0.058, 0.038) * mr;
    col = mix(mix(col, vec3(0.105, 0.058, 0.028), kc * 0.80), vec3(0.036, 0.022, 0.011), grv * 0.94) * (1.0 - 0.24 * max(abs(bv), abs(bu)));
    sp.albedo = clamp(col * (0.60 + 0.40 * ao), vec3(0.015), vec3(0.74));
    float hdu = (apt_vnoise2((um + 0.0018) * 38.0 + h_ox * 2.9, vm * 480.0 + h_oz * 3.1, 1301u) - fh) * 0.030;
    float hdv = (apt_vnoise2(um * 38.0 + h_ox * 2.9, (vm + 0.0009) * 480.0 + h_oz * 3.1, 1301u) - fh) * 0.068 + cos(rc * kTwoPi) * 0.026;
    sp.bump_n = apt_bump(n, st, sb, bu * 0.40 + hdu * (1.0 - grv), bv * 0.40 + hdv * (1.0 - grv));
    sp.roughness = mix(clamp(0.200 + 0.095 * h_rg + 0.115 * op + 0.045 * (1.0 - lw), 0.20, 0.44), 0.86, grv);
    sp.ior = 1.50; sp.spec_weight = mix(0.72, 0.10, grv); sp.cc_weight = 0.56 * (1.0 - grv); sp.cc_rough = 0.095 + 0.085 * h_rg;
  } else if (m == 241u) {
    if (u_uv >= 2.0) {
      float pt = clamp01(u_uv - 2.0);
      vec3 sc = vec3(0.75, 0.71, 0.62);
      if (pt < 0.24) sc = mix(vec3(0.76, 0.72, 0.63), vec3(0.73, 0.63, 0.48), ss01(0.14, 0.24, pt));
      else if (pt < 0.48) sc = mix(vec3(0.73, 0.63, 0.48), vec3(0.64, 0.61, 0.56), ss01(0.36, 0.48, pt));
      else if (pt < 0.78) sc = mix(vec3(0.64, 0.61, 0.56), vec3(0.71, 0.58, 0.50), ss01(0.62, 0.76, pt));
      else sc = mix(vec3(0.71, 0.58, 0.50), vec3(0.82, 0.80, 0.75), ss01(0.78, 0.88, pt));
      float wc = apt_fbm3(hit.pos * 0.72, 2111u) - 0.5;
      float rs = apt_vnoise3(vec3(hit.pos.x * 4.5, hit.pos.y * 0.65, hit.pos.z * 4.5), 2153u) - 0.5;
      float grt = apt_vnoise3(hit.pos * 44.0, 2203u) * 0.60 + apt_vnoise3(hit.pos * 115.0, 2311u) * 0.40;
      sp.albedo = clamp(sc * (1.0 + wc * 0.095 - max(0.0, rs) * 0.088 + (grt - 0.5) * 0.068) * (0.66 + 0.34 * ao), vec3(0.12), vec3(0.90));
      float gx = (apt_vnoise3((hit.pos + st * 0.008) * 44.0, 2203u) - apt_vnoise3((hit.pos - st * 0.008) * 44.0, 2203u)) * 0.092;
      float gy = (apt_vnoise3((hit.pos + sb * 0.008) * 44.0, 2203u) - apt_vnoise3((hit.pos - sb * 0.008) * 44.0, 2203u)) * 0.092;
      sp.bump_n = apt_bump(n, st, sb, gx, gy); sp.roughness = clamp(0.88 + (grt - 0.5) * 0.06, 0.82, 0.94); sp.ior = 1.46; sp.spec_weight = 0.13;
    } else {
      float cl = apt_fbm3(hit.pos * 0.92, 2111u) - 0.5;
      float tw = apt_fbm3(hit.pos * 2.45 + vec3(1.7, 3.3, 2.1), 2141u) - 0.5;
      float stp = apt_vnoise3(hit.pos * 96.0, 2203u) * 0.56 + apt_vnoise3(hit.pos * 235.0 + vec3(2.3, 4.1, 1.7), 2311u) * 0.44;
      vec3 bc = mix(vec3(0.758, 0.724, 0.672), vec3(0.774, 0.728, 0.656), (1.0 - ss01(0.04, 1.25, hit.pos.y)) * 0.45);
      bc = mix(bc, vec3(0.794, 0.774, 0.736), ss01(1.85, 2.70, hit.pos.y) * 0.30);
      bc = mix(bc, vec3(0.834, 0.818, 0.784), ss01(-0.55, -0.88, n.y) * 0.65) * (1.0 + cl * 0.056 + tw * 0.036 + (stp - 0.5) * 0.044);
      float aok = 0.54 + 0.46 * ao * (0.72 + 0.28 * ao);
      sp.albedo = clamp(bc * aok, vec3(0.10), vec3(0.90));
      float gx = (apt_vnoise3((hit.pos + st * 0.0032) * 120.0, 2203u) - apt_vnoise3((hit.pos - st * 0.0032) * 120.0, 2203u)) * 0.072 +
                 (apt_vnoise3((hit.pos + st * 0.045) * 3.6, 2141u) - apt_vnoise3((hit.pos - st * 0.045) * 3.6, 2141u)) * 0.048;
      float gy = (apt_vnoise3((hit.pos + sb * 0.0032) * 120.0, 2203u) - apt_vnoise3((hit.pos - sb * 0.0032) * 120.0, 2203u)) * 0.072 +
                 (apt_vnoise3((hit.pos + sb * 0.045) * 3.6, 2141u) - apt_vnoise3((hit.pos - sb * 0.045) * 3.6, 2141u)) * 0.048;
      sp.bump_n = apt_bump(n, st, sb, gx, gy); sp.roughness = clamp(0.86 + (stp - 0.5) * 0.07 - tw * 0.04, 0.80, 0.93); sp.ior = 1.46; sp.spec_weight = 0.18;
    }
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
    vec3 stc = mix(vec3(0.38, 0.37, 0.35), vec3(0.53, 0.515, 0.485), clamp01(bn * 0.68 + sw * 0.32)) * (0.93 + 0.14 * ht);
    stc = mix(stc, vec3(0.64, 0.625, 0.59), vn * 0.36) * (1.0 + spk * 0.060);
    sp.albedo = clamp(mix(stc, vec3(0.21, 0.205, 0.195), gr) * (0.72 + 0.28 * ao), vec3(0.06), vec3(0.82));
    float gx = (apt_vnoise2((lu + 0.004) * 58.0 + ox, lv * 58.0 + oy, 3907u) - apt_vnoise2((lu - 0.004) * 58.0 + ox, lv * 58.0 + oy, 3907u)) * 0.032;
    float gy = (apt_vnoise2(lu * 58.0 + ox, (lv + 0.004) * 58.0 + oy, 3907u) - apt_vnoise2(lu * 58.0 + ox, (lv - 0.004) * 58.0 + oy, 3907u)) * 0.032;
    sp.bump_n = apt_bump(n, st, sb, bu * 0.32 + gx * (1.0 - gr), bv * 0.32 + gy * (1.0 - gr));
    sp.roughness = mix(clamp(0.27 + 0.085 * (1.0 - bn) + 0.065 * hrg - 0.03 * vn, 0.26, 0.42), 0.90, gr);
    sp.ior = 1.54; sp.spec_weight = mix(0.58, 0.10, gr); sp.cc_weight = 0.24 * (1.0 - gr); sp.cc_rough = 0.20;
  } else if (m == 243u) {
    float tw = 0.220, th = 0.075, rf = floor(sv / th); int ri = int(rf);
    float uo = ((ri & 1) != 0) ? (0.5 * tw) : 0.0, cf = floor((su + uo) / tw); int ci = int(cf);
    float lu = (su + uo) - cf * tw, lv = sv - rf * th, du = min(lu, tw - lu), dv = min(lv, th - lv);
    float gr = max(1.0 - ss01(0.0007, 0.0017, du), 1.0 - ss01(0.0007, 0.0017, dv));
    float cu = (1.0 - ss01(0.0010, 0.0070, du)) * ((lu < tw - lu) ? -1.0 : 1.0);
    float cv = (1.0 - ss01(0.0010, 0.0060, dv)) * ((lv < th - lv) ? -1.0 : 1.0);
    float ht = apt_hash_i2(ci, ri, 4111u), hg = apt_hash_i2(ci, ri, 4217u);
    sp.bump_n = apt_bump(n, st, sb, cu * 0.34 + cos(lu * 38.0 + hg * kTwoPi) * 0.018 * (1.0 - gr),
                         cv * 0.34 + cos(lv * 54.0 + ht * kTwoPi) * 0.018 * (1.0 - gr));
    vec3 tc = mix(vec3(0.820, 0.806, 0.774), vec3(0.878, 0.865, 0.835), ht);
    sp.albedo = clamp(mix(tc, vec3(0.28, 0.275, 0.265), gr) * (0.66 + 0.34 * ao), vec3(0.08), vec3(0.92));
    sp.roughness = mix(0.105 + (hg - 0.5) * 0.025, 0.90, gr); sp.ior = 1.54; sp.spec_weight = mix(0.82, 0.08, gr);
    sp.cc_weight = 0.86 * (1.0 - gr); sp.cc_rough = 0.042;
  } else if (m == 244u) {
    vec3 p = hit.pos;
    if (p.x > 9.18 && p.x < 9.24 && p.y > 0.20 && p.y < 0.66 && p.z > 1.80 && p.z < 2.36) {
      float rv = ss01(0.55, 1.05, length(vec2((p.y - 0.42) / 0.18, (p.z - 2.08) / 0.23)));
      sp.cls = 0; sp.albedo = mix(vec3(0.020, 0.022, 0.025), vec3(0.012, 0.013, 0.015), rv);
      sp.ior = 1.54; sp.roughness = 0.14; sp.spec_weight = 0.66; sp.cc_weight = 0.44; sp.cc_rough = 0.075;
    } else {
      bool sh_pane = (p.x > 8.68 && p.x < 8.85 && p.z > 6.28 && p.z < 7.38 && p.y < 2.20);
      bool sh_shelf = (p.x > 9.50 && p.x < 9.86 && p.z > 7.06 && p.z < 7.38 && p.y > 1.22 && p.y < 1.32);
      if (sh_pane || sh_shelf) {
        bool cut_edge = (sh_pane && abs(n.x) < 0.55) || (sh_shelf && abs(n.y) < 0.55);
        if (cut_edge) {
          sp.cls = 0; sp.albedo = vec3(0.14, 0.40, 0.31); sp.ior = 1.52; sp.roughness = 0.055;
          sp.spec_weight = 0.94; sp.cc_weight = 0.86; sp.cc_rough = 0.032;
        } else {
          float bev = sh_pane ? max(1.0 - ss01(0.002, 0.020, abs(p.z - 6.360)), 1.0 - ss01(0.002, 0.020, abs(2.120 - p.y))) : 0.0;
          sp.cls = 2; sp.albedo = mix(vec3(0.885, 0.955, 0.925), vec3(0.42, 0.72, 0.60), bev * 0.65);
          sp.ior = 1.52; sp.roughness = 0.018; sp.spec_weight = 1.0; sp.cc_weight = 1.0;
        }
      } else {
        sp.cls = 2; sp.albedo = vec3(0.96, 0.99, 0.98); sp.ior = 1.52; sp.roughness = 0.022; sp.spec_weight = 1.0; sp.cc_weight = 0.0;
      }
    }
  } else if (m == 245u) {
    sp.cls = 5; sp.albedo = vec3(0.93, 0.95, 0.94); sp.roughness = 0.014; sp.ior = 1.52; sp.spec_weight = 1.0;
  } else if (m == 246u) {
    sp.cls = 4; vec3 bc = vec3(0.70, 0.66, 0.585);
    if (u_uv < 0.36) bc = mix(vec3(0.54, 0.50, 0.44), bc, ss01(0.16, 0.36, u_uv));
    else if (u_uv < 0.68) bc = mix(bc, vec3(0.74, 0.53, 0.51), ss01(0.56, 0.65, u_uv));
    else bc = mix(vec3(0.74, 0.53, 0.51), vec3(0.85, 0.83, 0.79), ss01(0.72, 0.82, u_uv));
    bool near_w = (hit.pos.x < 0.42 || hit.pos.z < 0.42 || (hit.pos.x > 9.52 && hit.pos.x < 10.10) || hit.pos.x > 16.75);
    bool sheer_c = (u_uv >= 0.82 && u_uv <= 0.875 && abs(n.y) < 0.50 && near_w);
    float wu = su * 1150.0, wv = sv * 1150.0;
    float slu = apt_vnoise2(su * 14.0, sv * 145.0, 5101u) - 0.5, slv = apt_vnoise2(su * 145.0, sv * 14.0, 5209u) - 0.5;
    float yc = apt_vnoise2(su * 290.0, sv * 290.0, 5261u) - 0.5, bcl = apt_vnoise3(hit.pos * 185.0, 5303u) - 0.5;
    float tm = 1.0 + 0.026 * sin(wu) + 0.026 * sin(wv) + yc * 0.082 + (slu + slv) * 0.115 + bcl * 0.074 + (apt_fbm3(hit.pos * 3.8, 5407u) - 0.5) * 0.068;
    if (sheer_c) {
      float rim = pow(max(1e-6, 1.0 - clamp01(abs(dot(n, wo)))), 1.85);
      sp.albedo = clamp((vec3(0.900, 0.878, 0.826) * tm + vec3(0.085, 0.078, 0.062) * rim) * (0.68 + 0.32 * ao), vec3(0.14), vec3(0.94));
      sp.roughness = clamp(0.80 + bcl * 0.05, 0.74, 0.86); sp.sheen_weight = 0.88; sp.sheen_tint = vec3(1.00, 0.97, 0.90);
    } else {
      sp.albedo = clamp(bc * tm * (0.52 + 0.48 * ao), vec3(0.05), vec3(0.92));
      sp.roughness = clamp(0.85 + bcl * 0.06, 0.79, 0.92); sp.sheen_weight = 0.62; sp.sheen_tint = mix(bc, vec3(0.96, 0.94, 0.90), 0.56);
    }
    sp.bump_n = apt_bump(n, st, sb, cos(wu) * 0.095 + slu * 0.095 + yc * 0.065, cos(wv) * 0.095 + slv * 0.095 - yc * 0.065);
    sp.ior = 1.48; sp.spec_weight = 0.14;
  } else if (m == 247u) {
    sp.cls = 4;
    if (abs(n.y) < 0.62 || u_uv > 0.72) {
      vec3 tb = (u_uv > 0.84) ? vec3(0.82, 0.79, 0.74) : ((u_uv < 0.35) ? vec3(0.56, 0.62, 0.58) : vec3(0.77, 0.74, 0.69));
      float rph = su * 290.0, lp = apt_vnoise3(hit.pos * 460.0, 6101u) - 0.5, flp = apt_vnoise3(hit.pos * 920.0, 6203u) - 0.5;
      sp.albedo = clamp(tb * (0.98 + 0.05 * sin(rph) + 0.10 * lp) * (0.52 + 0.48 * ao), vec3(0.07), vec3(0.90));
      sp.bump_n = apt_bump(n, st, sb, cos(rph) * 0.13 + lp * 0.085, flp * 0.11);
      sp.sheen_tint = mix(tb, vec3(0.96, 0.95, 0.92), 0.50);
    } else {
      float bs = ((int(floor(sv * 72.0)) & 1) != 0) ? 1.0 : -1.0;
      float bph = su * 145.0 + bs * sv * 210.0, rph = sv * 72.0 * kTwoPi;
      float brd = 0.5 + 0.5 * sin(bph), wp = apt_vnoise2(su * 240.0, sv * 240.0, 6301u) - 0.5;
      float jf = ss01(0.72, 0.92, apt_vnoise2(su * 38.0, sv * 110.0, 6421u));
      vec3 rg = mix(vec3(0.63, 0.58, 0.50), vec3(0.40, 0.335, 0.248), clamp01(0.34 * (1.0 - brd) + 0.44 * jf));
      sp.albedo = clamp(rg * (0.98 + 0.09 * sin(rph) + 0.11 * wp) * (0.50 + 0.50 * ao), vec3(0.06), vec3(0.84));
      sp.bump_n = apt_bump(n, st, sb, cos(bph) * 0.155 + wp * 0.095, cos(rph) * 0.170 + bs * cos(bph) * 0.085);
      sp.sheen_tint = mix(vec3(0.63, 0.58, 0.50), vec3(0.94, 0.91, 0.85), 0.45);
    }
    sp.roughness = 0.91; sp.ior = 1.46; sp.spec_weight = 0.08; sp.sheen_weight = 0.66;
  } else if (m == 248u) {
    float gr = (apt_vnoise3(hit.pos * 18.0, 7103u) - 0.5) * 0.008;
    sp.albedo = clamp(vec3(0.88, 0.89, 0.88) * (0.78 + 0.22 * ao) * (1.0 + gr), vec3(0.20), vec3(0.94));
    sp.bump_n = apt_bump(n, st, sb, gr * 0.5, gr * 0.5); sp.roughness = 0.10; sp.ior = 1.54;
    sp.spec_weight = 0.82; sp.cc_weight = 0.80; sp.cc_rough = 0.075;
  } else if (m == 249u) {
    sp.cls = 5;
    float ba = apt_vnoise2(su * 16.0, sv * 540.0, 8101u), br = ba * 0.62 + apt_vnoise2(su * 36.0, sv * 1180.0, 8209u) * 0.38;
    float rb = sin(sv * 18.0 + ba * 1.4) * 0.028;
    vec3 mc = (u_uv < 0.35) ? vec3(0.85, 0.66, 0.31) : ((u_uv >= 0.72) ? vec3(0.88, 0.90, 0.92) : vec3(0.72, 0.745, 0.77));
    float brg = (u_uv < 0.35) ? 0.210 : ((u_uv >= 0.72) ? 0.145 : 0.205);
    sp.albedo = clamp(mc * (0.95 + 0.10 * (br - 0.5) + rb) * (0.76 + 0.24 * ao), vec3(0.20), vec3(0.96));
    sp.roughness = clamp(brg + (br - 0.5) * 0.055, 0.13, 0.28); sp.ior = 2.25; sp.spec_weight = 1.0;
    sp.bump_n = apt_bump(n, st, sb, rb * 0.18, (br - 0.5) * ((u_uv >= 0.72) ? 0.008 : 0.022));
  } else if (m == 250u) {
    if (u_uv >= 0.78) {
      sp.albedo = vec3(0.032, 0.035, 0.039); sp.roughness = 0.18; sp.ior = 1.56; sp.spec_weight = 0.68; sp.cc_weight = 0.34; sp.cc_rough = 0.14;
    } else {
      float gn = apt_vnoise3(hit.pos * 85.0, 9103u) - 0.5, mc = apt_fbm3(hit.pos * 5.5, 9209u) - 0.5;
      sp.albedo = clamp(vec3(0.044, 0.046, 0.050) * (1.0 + mc * 0.08 + gn * 0.04) * (0.78 + 0.22 * ao), vec3(0.015), vec3(0.14));
      sp.roughness = clamp(0.36 + gn * 0.035 + mc * 0.025, 0.32, 0.42); sp.ior = 1.56; sp.spec_weight = 0.48; sp.cc_weight = 0.08; sp.cc_rough = 0.28;
      float gx = (apt_vnoise3((hit.pos + st * 0.004) * 85.0, 9103u) - apt_vnoise3((hit.pos - st * 0.004) * 85.0, 9103u)) * 0.006;
      float gy = (apt_vnoise3((hit.pos + sb * 0.004) * 85.0, 9103u) - apt_vnoise3((hit.pos - sb * 0.004) * 85.0, 9103u)) * 0.006;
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
    bool is_soil = (u_uv < 0.12);
    vec3 ew = (u_uv > 0.68) ? vec3(0.565, 0.425, 0.262) : (is_soil ? vec3(0.105, 0.072, 0.048) : ((u_uv < 0.30) ? vec3(0.365, 0.240, 0.128) : vec3(0.485, 0.340, 0.186)));
    vec3 lw = (u_uv > 0.68) ? vec3(0.405, 0.282, 0.156) : (is_soil ? vec3(0.055, 0.038, 0.024) : ((u_uv < 0.30) ? vec3(0.215, 0.135, 0.068) : vec3(0.312, 0.200, 0.102)));
    vec3 wd = mix(mix(ew, lw, clamp01(rg * 0.64 + (fa - 0.5) * 0.26)), lw * 0.68, clamp01(pr) * 0.34);
    sp.albedo = clamp(wd * (0.62 + 0.38 * ao), vec3(0.025), vec3(0.78));
    float gx = (apt_vnoise3(vec3((al + 0.002) * 42.0, ac * 440.0, dp * 440.0), 11411u) - fb) * 0.018;
    float gy = (apt_vnoise3(vec3(al * 42.0, (ac + 0.001) * 440.0, dp * 440.0), 11411u) - fb) * 0.046 + cos(rr * kTwoPi) * 0.016;
    sp.bump_n = apt_bump(n, ga, ca, gx, gy); sp.roughness = is_soil ? 0.92 : clamp(0.30 + pr * 0.06 - rg * 0.02, 0.26, 0.38);
    sp.ior = 1.50; sp.spec_weight = is_soil ? 0.08 : 0.54; sp.cc_weight = is_soil ? 0.0 : 0.32; sp.cc_rough = 0.17;
  } else if (m == 253u) {
    sp.cls = 4;
    if (u_uv >= 2.0) {
      float gt = clamp01(u_uv - 2.0), pn = apt_vnoise3(hit.pos * 48.0, 12101u) - 0.5;
      vec3 pet = (gt < 0.55) ? mix(vec3(0.56, 0.042, 0.062), vec3(0.78, 0.115, 0.125), gt / 0.55)
                             : mix(vec3(0.78, 0.115, 0.125), vec3(0.88, 0.58, 0.62), (gt - 0.55) / 0.45);
      sp.albedo = clamp(pet * (0.94 + 0.14 * pn) * (0.72 + 0.28 * ao), vec3(0.03), vec3(0.90));
      sp.roughness = 0.58; sp.ior = 1.46; sp.spec_weight = 0.26; sp.sheen_weight = 0.58; sp.sheen_tint = mix(pet, vec3(1.00, 0.84, 0.86), 0.45);
    } else {
      float pt = apt_fbm3(hit.pos * 6.5, 12101u), fc = apt_vnoise3(hit.pos * 180.0, 12203u) - 0.5;
      float rd = abs(fract(abs(su) * 5.5 + 0.5) - 0.5 + (pt - 0.5) * 0.08);
      float lph = (rd * 8.5 - sv * 5.5 * 3.8 + (pt - 0.5) * 0.45) * kTwoPi;
      float vm = clamp01(max(exp(-rd * rd * 520.0) * 0.90, pow(max(1e-6, 0.5 + 0.5 * cos(lph)), 6.0) * (1.0 - ss01(0.36, 0.50, rd)) * 0.70));
      vec3 de = (u_uv < 0.25) ? vec3(0.022, 0.088, 0.022) : vec3(0.038, 0.145, 0.036);
      vec3 lf = mix(de, vec3(0.082, 0.235, 0.056), clamp01(0.34 * pt + 0.54 * clamp01(u_uv)));
      lf = mix(lf, vec3(0.135, 0.295, 0.068), vm * 0.36) * (1.0 + fc * 0.07);
      float rim_t = pow(max(1e-6, 1.0 - clamp01(abs(dot(n, wo)))), 1.9);
      float dap_s = ss01(0.35, 0.85, pt) * clamp01(n.y * 0.5 + 0.5);
      lf += vec3(0.062, 0.115, 0.016) * (rim_t * 0.44 + dap_s * 0.22 * clamp01(u_uv));
      sp.albedo = clamp(lf * (0.62 + 0.38 * ao), vec3(0.014), vec3(0.46));
      sp.bump_n = apt_bump(n, st, sb, sin(lph) * 0.068 + fc * 0.020, -sin(lph) * 0.048 + fc * 0.020);
      sp.roughness = clamp(0.28 + vm * 0.05 - fc * 0.02, 0.24, 0.36); sp.ior = 1.49; sp.spec_weight = 0.64;
      sp.cc_weight = 0.56; sp.cc_rough = 0.14; sp.sheen_weight = 0.56; sp.sheen_tint = vec3(0.28, 0.54, 0.095);
    }
  } else if (m == 254u) {
    vec3 bc = (u_uv >= 0.58) ? vec3(0.74, 0.365, 0.405) : ((u_uv >= 0.26 && u_uv <= 0.44) ? vec3(0.23, 0.255, 0.285) : vec3(0.20, 0.34, 0.47));
    float pb = sqrt(clamp01(apt_vnoise3(hit.pos * 340.0, 13103u) * 0.72 + apt_vnoise3(hit.pos * 680.0 + vec3(3.7, 1.9, 5.3), 13217u) * 0.28));
    float gx = (apt_vnoise3((hit.pos + st * 0.0011) * 340.0, 13103u) - apt_vnoise3((hit.pos - st * 0.0011) * 340.0, 13103u)) * 0.095;
    float gy = (apt_vnoise3((hit.pos + sb * 0.0011) * 340.0, 13103u) - apt_vnoise3((hit.pos - sb * 0.0011) * 340.0, 13103u)) * 0.095;
    sp.bump_n = apt_bump(n, st, sb, gx, gy); sp.albedo = clamp(bc * (0.94 + 0.11 * pb) * (0.68 + 0.32 * ao), vec3(0.04), vec3(0.88));
    sp.roughness = clamp(0.44 + (0.65 - pb) * 0.07, 0.40, 0.50); sp.ior = 1.49; sp.spec_weight = 0.46; sp.cc_weight = 0.10; sp.cc_rough = 0.34;
  }
}
void eval_apt_env_mat_gpu(HitInfo hit, inout SurfProps sp) {
  uint m = hit.mat_id;
  vec3 n = safe_norm(hit.n_shade);
  float ao = clamp01(hit.ao), u_uv = hit.uv.x;
  float n1 = apt_fbm3(hit.pos * 1.4, 14107u), n2 = apt_vnoise3(hit.pos * 14.0, 14207u);
  if (m == 236u) {
    if (u_uv >= 1.5) {
      vec3 su_raw = vec3(0.0, 1.0, 0.0) - n * n.y;
      vec3 slope_up = (dot(su_raw, su_raw) > 0.0025) ? safe_norm(su_raw) : vec3(0.0, 0.0, 1.0);
      vec3 along_r = safe_norm(cross(slope_up, n));
      float ur = dot(hit.pos, along_r), vr = dot(hit.pos, slope_up);
      float cf = floor(ur / 0.26), rf = floor(vr / 0.34);
      int ci = int(cf), ri = int(rf);
      float ul = (ur / 0.26) - cf, vl = (vr / 0.34) - rf;
      float th = apt_hash_i2(ci, ri, 15101u), tw = apt_hash_i2(ci + 13, ri * 2, 15217u);
      float pan_ph = ul * kTwoPi, pan_c = 0.5 + 0.5 * cos(pan_ph);
      float step_ao = 0.42 + 0.58 * ss01(0.0, 0.16, vl), step_lip = 1.0 - ss01(0.02, 0.14, vl);
      float moss = ss01(0.56, 0.86, apt_fbm3(hit.pos * 1.65, 15307u)) * (1.0 - pan_c * 0.65);
      bool anth = (u_uv >= 4.5);
      vec3 clay = anth ? mix(vec3(0.072, 0.078, 0.088), vec3(0.148, 0.155, 0.168), th * 0.62 + n1 * 0.38)
                       : mix(vec3(0.30, 0.108, 0.062), vec3(0.53, 0.205, 0.108), th * 0.58 + n1 * 0.42);
      clay = clay * (0.86 + 0.22 * pan_c) * (0.90 + 0.18 * tw) * step_ao;
      clay = mix(clay, anth ? vec3(0.12, 0.135, 0.10) : vec3(0.18, 0.195, 0.12), moss * 0.48);
      sp.albedo = clamp(clay * (0.76 + 0.24 * ao), vec3(0.02), vec3(0.85));
      sp.bump_n = apt_bump(n, along_r, slope_up, sin(pan_ph) * 0.34 + (n2 - 0.5) * 0.04, -step_lip * 0.28 + (n2 - 0.5) * 0.04);
      sp.roughness = clamp((anth ? 0.56 : 0.66) + moss * 0.22 + (1.0 - pan_c) * 0.08, 0.52, 0.88);
      sp.ior = 1.50; sp.spec_weight = anth ? 0.36 : 0.26;
    } else if (u_uv < 0.46) {
      float by = hit.pos.y * 12.5, ri = floor(by), stag = ((int(ri) & 1) != 0) ? 0.5 : 0.0;
      float bx = (hit.pos.x + hit.pos.z) * 4.4 + stag, fx = fract(bx), fy = fract(by);
      float mrt = max(1.0 - ss01(0.03, 0.08, min(fx, 1.0 - fx)), 1.0 - ss01(0.06, 0.14, min(fy, 1.0 - fy)));
      float bh = apt_hash_i2(int(floor(bx)), int(ri), 15401u);
      vec3 brk = mix(vec3(0.26, 0.095, 0.065), vec3(0.42, 0.175, 0.115), bh * 0.65 + n1 * 0.35);
      sp.albedo = mix(brk, vec3(0.44, 0.42, 0.38), mrt * 0.85) * (0.76 + 0.24 * ao);
      sp.roughness = 0.84; sp.spec_weight = 0.14;
    } else {
      sp.albedo = mix(vec3(0.36, 0.145, 0.082), vec3(0.54, 0.230, 0.128), n1 * 0.6 + n2 * 0.4) * (0.76 + 0.24 * ao);
      sp.roughness = 0.78; sp.spec_weight = 0.18;
    }
  } else if (m == 223u && u_uv > 1.5) {
    float ws = fract(u_uv);
    float hc = (abs(n.x) > abs(n.z)) ? hit.pos.z : hit.pos.x;
    float pu = abs(fract(abs(hc) * 1.12 + ws * 3.7) - 0.5) * 2.0;
    float ce = 0.58 + 0.28 * ws, cf = 0.5 + 0.5 * sin(hc * 46.0 + ws * 12.0);
    float cm = ss01(ce - 0.16, ce + 0.12, pu) * (0.68 + 0.32 * cf);
    vec3 rd = mix(vec3(0.018, 0.022, 0.028), vec3(0.052, 0.048, 0.042), ws * 0.65 + ss01(0.25, 2.25, hit.pos.y) * 0.35);
    vec3 sc = mix(vec3(0.46, 0.44, 0.40), vec3(0.62, 0.60, 0.55), cf * 0.6 + n1 * 0.4);
    sp.albedo = mix(rd, sc, cm * (0.35 + 0.45 * (1.0 - ws * 0.5)));
    vec3 ot, ob; build_onb(n, ot, ob);
    sp.bump_n = apt_bump(n, ot, ob, sin(hc * 3.6 + ws * kTwoPi) * 0.010, sin(hit.pos.y * 2.8 + ws * 4.1) * 0.010);
    sp.roughness = 0.042; sp.ior = 1.52; sp.spec_weight = 0.96; sp.cc_weight = 0.92; sp.cc_rough = 0.024;
  } else if (m == 224u) {
    float lt = ss01(0.62, 0.83, apt_vnoise3(vec3(hit.pos.x * 5.0, hit.pos.y * 42.0, hit.pos.z * 5.0), 16103u));
    float pl = apt_vnoise3(vec3(hit.pos.x * 8.0, hit.pos.y * 22.0, hit.pos.z * 8.0), 16207u) - 0.5;
    float fbase = 1.0 - ss01(-2.4, -1.2, hit.pos.y);
    vec3 birch = mix(vec3(0.80, 0.78, 0.73), vec3(0.085, 0.078, 0.070), clamp01(lt * 0.88 + fbase * 0.55));
    sp.albedo = birch * (0.92 + 0.16 * pl) * (0.65 + 0.35 * ao);
    vec3 ot, ob; build_onb(n, ot, ob); sp.bump_n = apt_bump(n, ot, ob, fbase * pl * 0.12, lt * 0.12 + pl * 0.05);
    sp.roughness = 0.80 + 0.08 * fbase; sp.spec_weight = 0.14;
  } else if (m == 225u) {
    sp.cls = 4; float h = clamp01(u_uv);
    if (ao < 0.72) {
      float cn = apt_fbm3(hit.pos * 0.42, 16301u);
      sp.albedo = mix(vec3(0.032, 0.074, 0.022), vec3(0.135, 0.228, 0.050), clamp01(cn * 0.62 + h * 0.38)) * (0.86 + 0.24 * n2);
      sp.roughness = 0.86; sp.spec_weight = 0.10; sp.sheen_weight = 0.20; sp.sheen_tint = vec3(0.16, 0.26, 0.07);
    } else {
      float dap = apt_fbm3(hit.pos * 2.4, 16361u);
      float backlit = clamp01(0.42 + 0.58 * h) * ss01(0.28, 0.82, dap);
      vec3 base_lf = mix(vec3(0.078, 0.195, 0.036), vec3(0.32, 0.46, 0.095), h) * (0.85 + 0.28 * n2);
      sp.albedo = clamp(base_lf + vec3(0.11, 0.16, 0.020) * backlit * 0.55, vec3(0.02), vec3(0.68));
      sp.roughness = 0.42; sp.spec_weight = 0.38; sp.cc_weight = 0.26; sp.cc_rough = 0.22;
      sp.sheen_weight = 0.68; sp.sheen_tint = vec3(0.62, 0.76, 0.16);
    }
  } else if (m == 229u) {
    // Crisp German matte silk-lacquer ivory kitchen cabinetry with subtle micro-grain & sharp reveal AO.
    float lg = (apt_vnoise3(hit.pos * 140.0, 16451u) - 0.5) * 0.014;
    sp.albedo = clamp(vec3(0.84, 0.825, 0.795) * (1.0 + lg) * (0.60 + 0.40 * ao), vec3(0.18), vec3(0.92));
    sp.roughness = 0.26; sp.ior = 1.50; sp.spec_weight = 0.48; sp.cc_weight = 0.26; sp.cc_rough = 0.18;
  } else if (m == 235u && (hit.pos.x < -0.5 || hit.pos.z < -0.5 || hit.pos.x > 17.5)) {
    // Exterior dark fissured oak/linden/birch bark & shaded timber rafters (never bright flat tan sticks!).
    float fis = apt_vnoise3(vec3(hit.pos.x * 26.0, hit.pos.y * 6.5, hit.pos.z * 26.0), 16481u);
    float bgr = apt_vnoise3(hit.pos * 48.0, 16493u) - 0.5;
    sp.albedo = clamp(mix(vec3(0.095, 0.072, 0.052), vec3(0.225, 0.172, 0.122), fis * 0.7 + n1 * 0.3) * (0.90 + 0.20 * bgr) * (0.58 + 0.42 * ao), vec3(0.025), vec3(0.40));
    vec3 ot, ob; build_onb(n, ot, ob); sp.bump_n = apt_bump(n, ot, ob, (fis - 0.5) * 0.18, bgr * 0.08);
    sp.roughness = 0.88; sp.spec_weight = 0.12;
  } else if (m == 232u) {
    float br = apt_vnoise3(vec3(hit.pos.x * 16.0, hit.pos.y * 180.0, hit.pos.z * 16.0), 16411u) - 0.5;
    sp.cls = 5; sp.albedo = vec3(0.74, 0.76, 0.78) * (1.0 + br * 0.04);
    sp.roughness = clamp(0.24 + br * 0.03, 0.20, 0.28);
  } else if (m == 220u) {
    float tz = hit.pos.z * 6.4, bz = floor(tz), rs = ((int(bz) & 1) != 0) ? 0.5 : 0.0;
    float tx = hit.pos.x * 3.2 + rs, bx = floor(tx), fx = tx - bx, fz = tz - bz;
    float th = apt_hash_i2(int(bx), int(bz), 16507u);
    float jn = max(1.0 - ss01(0.018, 0.052, min(fx, 1.0 - fx)), 1.0 - ss01(0.032, 0.085, min(fz, 1.0 - fz)));
    sp.albedo = mix(vec3(0.28, 0.28, 0.27), vec3(0.44, 0.42, 0.39), th * 0.48 + n1 * 0.32 + n2 * 0.20) * (1.0 - 0.40 * jn) * ao;
    sp.roughness = 0.84; sp.spec_weight = 0.14;
  } else if (m == 221u) {
    float gr = apt_vnoise3(hit.pos * 36.0, 16603u) - 0.5;
    vec3 bc = mix(vec3(0.26, 0.25, 0.24), vec3(0.76, 0.73, 0.66), clamp01(u_uv * 0.84 + n1 * 0.16));
    sp.albedo = bc * (0.92 + 0.16 * gr) * ao; sp.roughness = 0.86; sp.spec_weight = 0.12;
  }
}
vec3 eval_arch_glass_direct(SurfProps sp, HitInfo hit, vec3 wo, vec3 wi) {
  if (!hit.front_face) return vec3(0.0);
  vec3 n = (dot(sp.bump_n, wo) >= 0.0) ? sp.bump_n : -sp.bump_n;
  float ndl = dot(n, wi); if (ndl <= 0.0) return vec3(0.0);
  float ndv = max(1e-4, dot(n, wo)); vec3 h = safe_norm(wo + wi);
  float m = clamp01(1.0 - max(0.0, dot(wo, h))), m2 = m * m;
  float f0 = (sp.cc_weight > 0.5) ? 0.082 : 0.042, fmax = (sp.cc_weight > 0.5) ? 0.78 : 0.66;
  float f_thin = min(fmax, f0 + (1.0 - f0) * (m2 * m2 * m));
  float re = max(0.018, sp.roughness), a = max(0.002, re * re);
  return vec3(f_thin * min(14.0, ggx_d(max(0.0, dot(n, h)), a) * smith_g(ndv, ndl, a)) * ndl);
}
bool sample_arch_glass_scatter(SurfProps sp, HitInfo hit, vec3 wo, inout uint rng, out vec3 out_wi, out vec3 out_w, out bool out_spec) {
  if (!hit.front_face) { out_wi = -wo; out_w = vec3(1.0); out_spec = true; return true; }
  vec3 n = (dot(sp.bump_n, wo) >= 0.0) ? sp.bump_n : -sp.bump_n;
  vec3 ng = (dot(hit.n_geom, wo) >= 0.0) ? hit.n_geom : -hit.n_geom;
  float ndv = clamp01(abs(dot(n, wo))), m = 1.0 - ndv, m2 = m * m;
  float f0 = (sp.cc_weight > 0.5) ? 0.082 : 0.042, fmax = (sp.cc_weight > 0.5) ? 0.78 : 0.66;
  float f_thin = min(fmax, f0 + (1.0 - f0) * (m2 * m2 * m));
  if (rng_f(rng) < f_thin) {
    vec3 rd = safe_norm(reflect(-wo, n)), rt, rb; build_onb(rd, rt, rb);
    float ang = kTwoPi * rng_f(rng), rad = max(0.018, sp.roughness) * 0.45 * sqrt(rng_f(rng));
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
vec2 g_apt_sb = vec2(0.0);
vec3 g_apt_skin_pos = vec3(3.5, 1.2, 2.0);
vec3 g_apt_skin_wo = vec3(0.0, 0.0, 1.0);
float apt_interior_mask(vec3 p) {
  float mx = ss01(-0.35, 0.02, p.x) * (1.0 - ss01(17.30, 17.75, p.x));
  float mz = ss01(-0.35, 0.02, p.z) * (1.0 - ss01(7.55, 7.95, p.z));
  float my = ss01(-0.18, 0.00, p.y) * (1.0 - ss01(2.82, 3.15, p.y));
  return mx * mz * my;
}
void apt_window_field(vec3 p, out vec3 out_dir, out float out_prox) {
  // Compact 3-portal analytic daylight estimator covering both Primary (0..10m) & East Twin Wing (10..17.2m).
  vec3 q_n = vec3(clamp(p.x, 1.80, 15.80), 1.65, 0.06) - p;
  float d2_n = dot(q_n, q_n); float id_n = inversesqrt(max(0.0025, d2_n)); float w_n = 1.6 / (0.65 + d2_n);
  vec3 q_w = vec3(0.06, 1.63, clamp(p.z, 1.00, 6.70)) - p;
  float d2_w = dot(q_w, q_w); float id_w = inversesqrt(max(0.0025, d2_w)); float w_w = 1.25 / (0.65 + d2_w);
  float ex = (p.x < 10.10) ? 9.94 : 17.14;
  vec3 q_e = vec3(ex, (p.x < 10.10) ? 2.07 : 1.64, clamp(p.z, (p.x < 10.10) ? 5.40 : 1.20, 6.60)) - p;
  float d2_e = dot(q_e, q_e); float id_e = inversesqrt(max(0.0025, d2_e));
  float w_e = (p.x > 10.0 || p.z > 4.4) ? (1.05 / (0.75 + d2_e)) : 0.0;
  vec3 acc = q_n * (id_n * w_n) + q_w * (id_w * w_w) + q_e * (id_e * w_e);
  float wsum = w_n + w_w + w_e;
  out_dir = (wsum > 1e-4) ? safe_norm(acc) : vec3(0.0, 0.65, -0.76);
  float min_d2 = min(d2_n, min(d2_w, (w_e > 0.0) ? d2_e : 1e6));
  out_prox = 1.0 - ss01(0.36, 25.0, min_d2);
}
vec3 apt_room_radiosity(HitInfo hit, float light_yaw_deg) {
  float in_apt = apt_interior_mask(hit.pos);
  float wg = g_apt_wt.x, from_sk = g_apt_sb.x;
  g_apt_wt.x = 0.0; g_apt_sb.x = 0.0;
  if (in_apt <= 0.001 && wg <= 0.001) return vec3(0.0);
  float aos = clamp01(hit.ao);
  float aok = (from_sk > 0.5) ? (0.12 + 0.88 * aos * aos) : (0.07 + 0.93 * aos * aos * aos);
  float dk = (from_sk > 0.5) ? (0.16 + 0.84 * ss01(0.04, 0.55, hit.t)) : (0.07 + 0.93 * ss01(0.06, 0.72, hit.t));
  vec3 wk_s = safe_norm(rot_yaw(safe_norm(vec3(0.46, 0.62, 0.63)), light_yaw_deg));
  vec3 win_d; float win_p; apt_window_field(hit.pos, win_d, win_p);
  vec3 wk = safe_norm(wk_s * 0.68 + win_d * 0.32);
  float wf = max(0.0, dot(hit.n_shade, wk));
  float hw = (from_sk > 0.5)
      ? ((0.42 + 0.58 * max(0.0, hit.n_shade.y)) * (0.82 + 0.28 * wf) * (0.84 + 0.26 * win_p))
      : ((0.38 + 0.62 * max(0.0, hit.n_shade.y)) * (0.76 + 0.32 * wf) * (0.74 + 0.34 * win_p) * 0.84);
  vec3 cn = mix(vec3(0.44, 0.52, 0.63), vec3(0.53, 0.56, 0.60), wf * 0.68);
  vec3 base_rad = mix(cn, vec3(0.45, 0.39, 0.31), ss01(0.0, 0.75, -hit.n_shade.y) * 0.55) * (aok * dk * hw * in_apt);
  if (from_sk > 0.5) {
    // Counteract warm oak parquet & cream plaster bounce cast on indoor skin while leaving room surfaces unchanged.
    base_rad = mix(base_rad, vec3(luma3(base_rad)) * vec3(0.93, 1.02, 1.09), 0.34);
  }
  if (wg > 0.001) {
    float dk_w = 0.16 + 0.84 * ss01(0.04, 0.55, hit.t);
    float indoor_k = (0.35 + 0.65 * dk_w) * (1.0 - ss01(4.2, 6.2, hit.t));
    vec3 w_fill = vec3(0.84, 1.00, 1.20) * (wg * indoor_k * 0.76 / max(0.32, g_apt_wt.z));
    base_rad += apt_soft_clamp(w_fill, 0.56, 0.92);
  }
  return base_rad;
}
vec3 apt_skin_indoor_fill(vec3 exn, float ao, float light_yaw_deg) {
  vec3 wk_s = safe_norm(rot_yaw(safe_norm(vec3(0.46, 0.62, 0.63)), light_yaw_deg));
  vec3 win_d; float win_p; apt_window_field(g_apt_skin_pos, win_d, win_p);
  vec3 wk = safe_norm(wk_s * 0.72 + win_d * 0.28);
  float kw = ss01(-0.28, 0.86, dot(exn, wk));
  float aos = clamp01(ao);
  float up_w = 0.50 + 0.50 * clamp01(exn.y * 0.5 + 0.5);
  float ao_m = 0.18 + 0.82 * aos * (0.62 + 0.38 * aos);
  float prox_k = 0.90 + 0.20 * win_p;
  vec3 cool_sh = vec3(0.118, 0.192, 0.238);
  vec3 neut_key = vec3(0.365, 0.478, 0.532);
  float ndv = clamp01(dot(exn, g_apt_skin_wo));
  float catch_rim = pow(max(1e-6, 1.0 - ndv), 3.2) * kw * (0.55 + 0.45 * win_p) * 0.052;
  return mix(cool_sh, neut_key, kw) * (up_w * ao_m * prox_k) + vec3(0.94, 0.98, 1.04) * (catch_rim * ao_m);
}
vec3 apt_hair_indoor_fill(SurfProps sp, HitInfo hit, vec3 wo, float light_yaw_deg) {
  vec3 wk_s = safe_norm(rot_yaw(safe_norm(vec3(0.46, 0.62, 0.63)), light_yaw_deg));
  vec3 win_d; float win_p; apt_window_field(hit.pos, win_d, win_p);
  vec3 wk = safe_norm(wk_s * 0.72 + win_d * 0.28);
  float hw = ss01(-0.24, 0.86, dot(hit.n_shade, wk));
  float scalp_g = ss01(0.32, 0.42, hit.ao), hl = luma3(sp.albedo), bl_s = ss01(0.030, 0.160, hl);
  vec3 ms_alb = mix(sp.albedo, sqrt(max(vec3(0.008), sp.albedo)) * vec3(0.95, 0.86, 0.68), bl_s * scalp_g * 0.74);
  float graz = sq(clamp01(1.0 - abs(dot(wo, hit.fiber)))) * (0.35 + 0.65 * hw) * (0.85 + 0.25 * win_p);
  vec3 fill_i = mix(vec3(0.14, 0.16, 0.19), vec3(0.49, 0.46, 0.40), hw) * (0.38 + 0.62 * clamp01(hit.ao));
  return ms_alb * fill_i + vec3(0.15, 0.14, 0.11) * (bl_s * scalp_g * graz);
}
float apt_skin_fresnel(float c, float f0, float rough) {
  float m = clamp01(1.0 - c), m2 = m * m, m5 = m2 * m2 * m;
  return f0 + (1.0 - f0) * pow(clamp01(1.0 - rough), 1.5) * m5;
}
void eval_skin_mat_gpu(HitInfo hit, vec3 wo, inout SurfProps sp) {
  sp.cls = 1; bool sa = (uSkinFlags.w >= 0.5);
  float mel = sa ? clamp(uSkinPigment.x, 0.014, 0.46) : 0.056, pheo = sa ? clamp(uSkinPigment.y, 0.010, 0.22) : 0.042;
  float hb = sa ? clamp(uSkinPigment.z, 0.100, 1.00) : 0.420, jaund = sa ? clamp(uSkinPigment.w, 0.0, 1.0) : 0.0;
  float freck_g = sa ? clamp01(uSkinSurface.x) : 0.0, sebum = sa ? clamp(uSkinSurface.y, 0.08, 1.0) : 0.48;
  float cyano = sa ? clamp(uSkinSurface.z, 0.0, 1.0) : 0.0;
  float age_el = sa ? clamp(uSkinSurface.w, 0.0, 1.0) : clamp01((uCamLensFloor.w - 28.0) / 54.0) * 0.72;
  float is_male = sa ? clamp01(uSkinFlags.x) : 0.0, flush_s = sa ? clamp01(uSkinFlags.z) : 0.0;
  float ger = max(ss01(0.50, 1.0, age_el), ss01(55.0, 90.0, uCamLensFloor.w));
  float fair_north_w = eval_gpu_fair_north_w(is_male, mel, freck_g, ger);
  vec3 north_dermis = mix(vec3(0.999, 0.562, 0.556), vec3(0.976, 0.626, 0.594), fair_north_w);
  float mmac = fbm3(hit.pos * 19.0 + vec3(4.7, 1.3, 8.2)) - 0.5;
  float mhb = (fbm3(hit.pos * 64.0 + vec3(2.3, 4.1, 1.7)) - 0.5) * 0.72 + mmac * 0.48;
  float mmel = (fbm3(hit.pos * 42.0 + vec3(7.1, 1.9, 5.4)) - 0.5) * 0.68 + mmac * 0.42;
  vec3 sc; float rough = 0.46, lip_m = 0.0, ger_uv_exp = 0.0;
  bool is_body_tile = false;
  if (((uFlagsSeed.w & 4u) != 0u) && ((hit.uv.x + hit.uv.y) > 0.002) && (hit.uv.x < 1.99)) {
    vec2 fuv = texel_uv(hit.uv, uTexInfo.x, uTexInfo.z);
    vec4 ch = textureLod(uFaceChromo, fuv, 0.0), mi = textureLod(uFaceMicro, fuv, 0.0);
    float md = (ch.x - 0.5) * 2.0, hbm = ch.y, fao = ch.z; lip_m = ch.w;
    float gx = (mi.x - 0.5) * 2.0, gy = (mi.y - 0.5) * 2.0, cav = clamp(mi.z, 0.16, 1.0), mseb = mi.w;
    float ps = ((uFlagsSeed.w & 16u) != 0u) ? ((textureLod(uFacePheo, fuv, 0.0).x - 0.5) * 2.0) : 0.0;
    float adu = abs(hit.uv.x - 0.50), fair = clamp(1.05 - mel * 2.2, 0.22, 1.0);
    float ear_clean = ss01(0.205, 0.242, adu) * ss01(0.38, 0.45, hit.uv.y) * (1.0 - ss01(0.60, 0.66, hit.uv.y));
    float md_eff = md * (1.0 - 0.85 * ear_clean);
    float lmel = clamp(mel * (1.0 + md_eff * 0.52) + max(0.0, md_eff) * 0.205 * clamp(1.10 - mel * 2.4, 0.18, 1.0) + min(0.0, md_eff) * 0.055 + mmel * 0.022 * (1.0 - lip_m), 0.006, 0.54);
    float lph = clamp(pheo * (1.0 + max(0.0, md) * 0.42) + max(0.0, ps) * 0.23, 0.004, 0.36);
    float l_eryth = max(0.0, hbm - 0.50);
    float hbe = clamp(hb * (0.56 + 0.96 * min(hbm, 0.52)) + l_eryth * 0.78 + 0.22 * flush_s + mhb * 0.16 * (1.0 - lip_m), 0.10, 1.55);
    float hb_ger = hbe * (1.0 - 0.24 * ger * (1.0 - ss01(0.10, 0.35, l_eryth)));
    is_body_tile = is_gpu_body_tile(hit.uv);
    float uv_exp = is_body_tile ? ((ger > 0.005) ? eval_gpu_body_ger_uv_exp(hit.uv) : 0.0)
                                : clamp01(ss01(0.18, 0.32, hit.uv.y) * (1.0 - ss01(0.17, 0.23, adu)) * (1.0 - ear_clean));
    ger_uv_exp = uv_exp;
    vec3 ger_ref = mix(vec3(0.95, 0.86, 0.82), vec3(0.91, 0.78, 0.68), clamp01(uv_exp * 0.78 + (mmel + 0.5) * 0.10));
    sc = mix(north_dermis, ger_ref, ger * 0.78) * exp(vec3(-3.45, -5.15, -6.95) * lmel + vec3(-0.55, -1.45, -2.65) * lph) * exp(vec3(-0.062, -0.49, -0.49) * hb_ger);
    float collar_v = 0.144 + 0.30 * max(0.0, adu - 0.08) + 0.65 * max(0.0, adu - 0.17);
    float neck_fade = is_body_tile ? 1.0 : ss01(collar_v, collar_v + 0.095, hit.uv.y);
    float z_up = ss01(0.61, 0.70, hit.uv.y) * (1.0 - ss01(0.80, 0.88, hit.uv.y));
    float z_up_w = (ger > 0.005 && is_body_tile) ? 0.0 : (z_up * 0.64 * fair);
    sc *= mix(vec3(1.0), vec3(1.008, 0.990, 0.956), z_up_w);
    sc *= mix(vec3(1.0), vec3(1.036, 0.948, 0.942), exp(-sq((hit.uv.y - 0.485) / 0.074)) * (1.0 - ss01(0.10, 0.20, adu)) * (1.0 - lip_m) * (0.76 - 0.28 * ger) * (1.0 - 0.28 * fair_north_w) * fair);
    float ven_extra = clamp01(-ps) * (1.0 - lip_m);
    float z_tt = exp(-sq((adu - 0.044) / 0.021)) * exp(-sq((hit.uv.y - 0.528) / 0.015)) * (1.0 - lip_m);
    sc *= mix(vec3(1.0), vec3(0.88, 0.80, 0.87), clamp01(z_tt * (0.28 + 0.16 * fair_north_w + 0.24 * age_el) + ven_extra * (0.28 * (1.0 - 0.45 * fair_north_w))) * fair);
    if (fair_north_w > 0.01 && ven_extra > 0.01) {
      sc = mix(sc, sc * vec3(0.83, 0.93, 1.02), clamp01(ven_extra * (is_body_tile ? 0.36 : 0.24) * fair_north_w * fair));
    }
    sc *= mix(vec3(1.0), vec3(0.94 + 0.06 * cav, 0.89 + 0.11 * cav, 0.87 + 0.13 * cav), (1.0 - lip_m) * neck_fade);
    if (ger > 0.005) {
      if (is_body_tile) {
        sc = mix(sc, sc * vec3(0.72, 0.84, 0.96), clamp01(ven_extra * 0.48 * ger * fair));
        sc *= (0.95 + 0.08 * ss01(-0.32, 0.32, mmac) * ger) * (0.89 + 0.11 * cav);
      } else {
        float orb_h = exp(-sq((adu - 0.056) / 0.032)) * exp(-sq((hit.uv.y - 0.560) / 0.028)) * (1.0 - lip_m);
        sc *= (1.0 - orb_h * 0.12 * ger) * mix(vec3(1.0), vec3(0.89 + 0.11 * cav, 0.87 + 0.13 * cav, 0.85 + 0.15 * cav), ger * (1.0 - lip_m) * neck_fade);
      }
    }
    float bl01 = ss01(0.09, 0.24, luma3(clamp(uHairColor.xyz, 0.015, 0.85)));
    if (!is_body_tile) {
      sc = mix(sc, mix(sc * mix(vec3(0.18, 0.14, 0.12), vec3(0.38, 0.30, 0.27), bl01), sc * vec3(0.28, 0.14, 0.14), clamp01(lip_m * 1.4)), clamp(fao * (0.76 - 0.32 * bl01) * neck_fade, 0.0, 0.86));
      if (lip_m > 0.005) {
        sc = mix(sc, sc * mix(mix(vec3(0.80, 0.39, 0.60), vec3(0.70, 0.44, 0.55), bl01), vec3(0.58, 0.28, 0.34), is_male) * (0.86 + 0.16 * cav), lip_m * (0.74 - 0.18 * ger));
        sp.cc_weight = 0.28 * lip_m * (0.5 + 0.5 * cav); sp.cc_rough = 0.15 + 0.09 * (1.0 - cav);
      }
    }
    vec3 ot, ob; build_onb(hit.n_shade, ot, ob); vec3 tu = cross(vec3(0.0, 1.0, 0.0), hit.n_shade);
    vec3 tuv = (dot(tu, tu) > 1e-6) ? safe_norm(tu) : ot, buv = (dot(tu, tu) > 1e-6) ? safe_norm(cross(hit.n_shade, tuv)) : ob;
    float bamp = (is_body_tile ? 0.148 : (0.145 * (1.0 + 0.40 * lip_m))) + 0.11 * ger;
    float oil = clamp01(mseb * sebum * (1.0 - 0.58 * ger)), crista_pk = ss01(0.66, 0.96, cav);
    float tan_vel = ss01(0.055, 0.145, mel) * (1.0 - bl01);
    sp.bump_n = safe_norm(hit.n_shade - tuv * (gx * bamp) - buv * (gy * bamp));
    rough = clamp(0.48 - 0.10 * oil - 0.14 * lip_m + 0.05 * (1.0 - cav) + 0.10 * ger + 0.085 * tan_vel, 0.22, 0.68);
    sp.spec_weight = (is_body_tile ? 0.52 : 0.58) * (0.68 + 0.32 * cav) * (1.0 - 0.34 * tan_vel);
    float cc_zm = is_body_tile ? 0.50 : (0.50 + 0.62 * clamp01(exp(-sq(adu / 0.050)) * ss01(0.435, 0.505, hit.uv.y)));
    float occ = clamp01((oil * 0.42 + (0.10 + 0.05 * bl01) * crista_pk) * cc_zm * (0.66 + 0.34 * cav)) * (1.0 - lip_m) * (1.0 - 0.62 * tan_vel);
    if (occ > sp.cc_weight) {
      sp.cc_weight = occ;
      float toks = clamp((gx * gx + gy * gy) * 0.042, 0.0, 0.065);
      sp.cc_rough = clamp(0.285 - 0.055 * oil - 0.022 * crista_pk + 0.06 * (1.0 - cav) + toks + 0.065 * tan_vel, 0.240 + 0.065 * tan_vel, 0.39);
    }
    if (ger > 0.005) {
      float ger_r_tgt = is_body_tile ? clamp(0.51 + 0.06 * (1.0 - cav) + 0.02 * mmac, 0.48, 0.58)
                                     : clamp(0.50 + 0.08 * (1.0 - cav) - 0.02 * uv_exp - 0.02 * lip_m, 0.48, 0.58);
      rough = mix(rough, ger_r_tgt, ger);
      sp.spec_weight *= (1.0 - 0.38 * ger);
      sp.cc_weight *= (1.0 - 0.74 * ger);
      sp.cc_rough = mix(sp.cc_rough, 0.44, 0.65 * ger);
    }
  } else {
    eval_gpu_unmapped_body_skin(hit, north_dermis, mel, pheo, hb, sebum, freck_g, is_male, flush_s, age_el, ger, fair_north_w, mmac, mhb, mmel, sp, sc, rough, ger_uv_exp);
  }
  if (jaund > 0.01) sc = mix(sc, sc * vec3(1.05, 0.94, 0.42), jaund * 0.65);
  if (cyano > 0.01) sc = mix(sc, sc * vec3(0.76, 0.80, 1.12), cyano * 0.50);
  sc *= mix(vec3(1.0), vec3(1.045, 0.985, 0.962), ss01(0.58, 0.14, max(0.0, dot(sp.bump_n, wo))) * 0.52);
  float afl = 0.84 - 0.12 * ger, msc = clamp(1.10 - mel * 1.55, 0.45, 1.12);
  sp.albedo = clamp(sc * (afl + (1.0 - afl) * hit.ao), vec3(0.004), vec3(0.95));
  vec3 skin_mfp = vec3(0.00238, 0.00106, 0.00058) * msc;
  if (ger > 0.005) skin_mfp *= mix(vec3(1.0), mix(vec3(0.72, 0.86, 1.04), vec3(0.66, 0.72, 0.78), clamp01(ger_uv_exp)), ger);
  sp.sss_mfp = mix(skin_mfp, vec3(0.00320, 0.00095, 0.00085), lip_m);
  sp.roughness = rough;
  apply_gpu_nac_shading(hit, fair_north_w, sp);
  apply_gpu_body_pt_micro(hit, fair_north_w, is_body_tile, sp);
  apply_gpu_body_general_micro(hit, fair_north_w, mel, ger, ger_uv_exp, is_body_tile, sp);
  sp.ior = 1.40; sp.sheen_weight = 0.20 * (1.0 - lip_m) * (1.0 - 0.5 * ger); sp.sheen_tint = mix(sp.albedo, vec3(0.99, 0.92, 0.83), 0.76);
  float sw_g = sa ? clamp01(uSkinFlags.y) : 0.0;
  if (hit.uv.x >= 2.0) {
    float vcov = clamp01(hit.uv.x - 2.0), sss_w = 1.0;
    BioFluidOptics wf = (hit.uv.y >= 0.5) ? make_bf_preset(10, 0.80) : make_bf_preset(0, 0.0);
    applyWetFilmToSkinFull(wf, vcov, -1.0, 0.78, sp.albedo, sp.roughness, sp.cc_weight, sp.cc_rough, sp.ior, sss_w);
    sp.sss_mfp *= mix(0.35, 1.0, sss_w); sp.sheen_weight *= (1.0 - 0.85 * vcov);
  } else if (sw_g > 0.01) {
    float lsw = clamp01(sw_g * ss01(0.62 - 0.28 * sw_g, 0.84 - 0.14 * sw_g, fbm3(vec3(hit.pos.x * 95.0, hit.pos.y * 36.0, hit.pos.z * 95.0))));
    if (lsw > 0.01) {
      float sss_w = 1.0;
      applyWetFilmToSkinFull(make_bf_preset(2, 0.22), lsw, -1.0, 0.75, sp.albedo, sp.roughness, sp.cc_weight, sp.cc_rough, sp.ior, sss_w);
      sp.sss_mfp *= mix(0.35, 1.0, sss_w); sp.sheen_weight *= (1.0 - 0.75 * lsw);
    }
  }
}
float sss_salb(float a) { float c = clamp(a, 0.002, 0.995); return clamp(1.0 - exp(-5.09406 * c + 2.61188 * c * c - 4.31805 * c * c * c), 0.01, 0.992); }
bool trace_rw_sss(HitInfo entry, SurfProps sp, inout uint rng, out HitInfo exit_h, out vec3 out_th, inout uint rays) {
  if (!entry.front_face) { exit_h = entry; out_th = sp.albedo * vec3(0.28, 0.22, 0.20); return true; }
  vec3 alb = clamp(sp.albedo, vec3(0.002), vec3(0.995)), ar = vec3(sss_salb(alb.x), sss_salb(alb.y), sss_salb(alb.z));
  float g = 0.52, sim_s = (1.0 - g) / (1.0 - 0.15);
  vec3 alpha = clamp(ar / max(vec3(1e-4), vec3(1.0) - g * (vec3(1.0) - ar)), vec3(0.001), vec3(0.999));
  vec3 sig = vec3(1.0) / max(vec3(0.00015), sp.sss_mfp * (((rng_f(rng) < 0.32) ? 0.30 : 1.24) * sim_s));
  vec3 pos = entry.pos - entry.n_geom * 0.00025, dir = sample_cosine_hemi(-entry.n_geom, rng_f(rng), rng_f(rng)), beta = vec3(1.0);
  bool apt_m = (uFlagsSeed.z == 4u || uFlagsSeed.y == 8u);
  for (int step = 0; step < 18; ++step) {
    // Per-step throughput-weighted hero channel MIS prevents exponential red/blue beta runaway!
    vec3 wch = max(vec3(1e-4), beta * alb);
    vec3 pch = wch / max(1e-5, wch.x + wch.y + wch.z);
    float uc = rng_f(rng), hsig = (uc < pch.x) ? sig.x : ((uc < pch.x + pch.y) ? sig.y : sig.z);
    float ds = -log(max(1e-5, 1.0 - rng_f(rng))) / hsig; HitInfo probe;
    if (intersect_bvh(make_ray(pos, dir, 1e-4, ds), entry.mat_id, probe, rays)) {
      if (step == 0 && probe.t < 0.0028) { exit_h = entry; out_th = sp.albedo; return true; }
      vec3 tr = exp(-sig * probe.t), ew = tr / max(1e-5, dot(pch, tr)); if (step == 0) ew *= alb;
      exit_h = probe; if (dot(exit_h.n_geom, dir) < 0.0) { exit_h.n_geom = -exit_h.n_geom; exit_h.n_shade = -exit_h.n_shade; }
      vec3 raw_th = beta * ew;
      if (apt_m) {
        float graz_k = ss01(0.08, 0.36, max(0.0, dot(entry.n_geom, g_apt_skin_wo)));
        float mul_hi = mix(1.60, 2.05, graz_k);
        vec3 cap_hi = min(vec3(1.38), max(alb * mul_hi + vec3(0.05), vec3(0.24)));
        raw_th = min(raw_th, cap_hi);
      }
      out_th = clamp(raw_th, vec3(0.0), vec3(2.2)); return true;
    }
    vec3 tr = exp(-sig * ds);
    beta = clamp(beta * (alpha * sig * tr / max(1e-5, dot(pch, sig * tr))), vec3(0.0), vec3(apt_m ? 1.80 : 2.60));
    pos += dir * ds; dir = sample_hg(dir, g, rng_f(rng), rng_f(rng));
    if (step >= 5) { float q = clamp(max(beta.x, max(beta.y, beta.z)), 0.15, 0.94); if (rng_f(rng) > q) return false; beta /= q; }
  }
  exit_h = entry; out_th = sp.albedo; return true;
}
SurfProps apt_eval_surface_props(HitInfo hit, vec3 wo) {
  SurfProps sp;
  if (hit.mat_id == 240u) {
    eval_apartment_mat(hit, wo, sp);
  } else {
    sp = eval_surface_props(hit, wo);
  }
  if (uFlagsSeed.z == 4u || uFlagsSeed.y == 8u) {
    if (hit.mat_id >= 220u && hit.mat_id <= 239u) {
      eval_apt_env_mat_gpu(hit, sp);
    }
    if (sp.cls == 1) {
      g_apt_skin_pos = hit.pos;
      g_apt_skin_wo = wo;
      // Indoor porcelain-wheat balance for non-Hannah fair skin (young Hannah already has exact north_dermis parity!).
      bool sa_a = (uSkinFlags.w >= 0.5);
      float mel_a = sa_a ? clamp(uSkinPigment.x, 0.014, 0.46) : 0.056;
      float age_a = sa_a ? clamp(uSkinSurface.w, 0.0, 1.0) : clamp01((uCamLensFloor.w - 28.0) / 54.0) * 0.72;
      float ger_a = max(ss01(0.50, 1.0, age_a), ss01(55.0, 90.0, uCamLensFloor.w));
      float fn_a = eval_gpu_fair_north_w(sa_a ? clamp01(uSkinFlags.x) : 0.0, mel_a, sa_a ? clamp01(uSkinSurface.x) : 0.0, ger_a);
      float fair_apt = (1.0 - ss01(0.068, 0.125, mel_a)) * (1.0 - ss01(0.45, 0.85, age_a)) * (1.0 - fn_a);
      sp.albedo = clamp(sp.albedo * mix(vec3(1.0), vec3(1.010, 1.105, 1.065), fair_apt), vec3(0.004), vec3(0.95));
      // Distance-adaptive Toksvig normal AA + indoor skin specular regularization
      // preserves crisp close-up dermal pores, 90y crepe, and Montgomery tubercles while eliminating far aliasing.
      bool is_nac_pt = (hit.uv.x >= 0.006 && hit.uv.x <= 0.214 && hit.uv.y >= 0.006 && hit.uv.y <= 0.214);
      float dist_aa = ss01(0.65, 2.60, hit.t);
      float bump_keep = is_nac_pt ? mix(0.96, 0.68, dist_aa) : mix(0.86, 0.28, dist_aa);
      sp.bump_n = safe_norm(mix(hit.n_shade, sp.bump_n, bump_keep));
      sp.roughness = max(mix(0.32, 0.46, dist_aa), sp.roughness);
      sp.cc_rough = max(mix(0.24, 0.34, dist_aa), sp.cc_rough);
      sp.spec_weight = min(sp.spec_weight, mix(0.48, 0.34, dist_aa));
      sp.cc_weight = min(sp.cc_weight, mix(0.24, 0.14, dist_aa));
    }
    if (hit.mat_id != 244u && hit.mat_id != 245u) {
      g_apt_wt.x = g_apt_wt.y;
      g_apt_wt.y = 0.0;
      g_apt_sb.x = g_apt_sb.y;
      g_apt_sb.y = (sp.cls == 1) ? 1.0 : 0.0;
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
    g_apt_wt.xy = vec2(0.0); g_apt_sb = vec2(0.0);
  }
  return sp;
}
#define eval_surface_props(h, w) apt_eval_surface_props((h), (w))
)GLSL";
