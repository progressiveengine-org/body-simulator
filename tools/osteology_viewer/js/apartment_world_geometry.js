// SPDX-License-Identifier: AGPL-3.0-only
// Photorealistic Scandinavian 1:1 Metric Twin-Apartment Shaders & 3D Geometry Builders
// Floorplan: Primary 10.0 m x 7.5 m (x in [-5, +5], z in [-3.75, +3.75]) merged via East
// Wanddurchbruch archway (x = +5.0, 1.60 m x 2.20 m) with adjoining Baunatal Twin Wing
// (x in [+5.0, +12.2], z in [-3.75, +3.75], Twin Study/Workshop + Lichthof + Twin Suite).
// Warm honey-blonde wide-plank oak parquet, honed limestone & subway tile,
// curved multi-leaf Monstera, sofa-facing OLED TV & media console, beveled 3-panel crash mat,
// frameless clear shower glass, backlit bathroom & full-length gym mirrors, pleated curtains,
// warm 2700K bedside lamps, kitchen under-cabinet LED bar, and sunlit Scandinavian West balcony,
// European silver birch & linden trees, and distant warm-cream courtyard roofline window vistas.
(function () {
  "use strict";

  const DEG2RAD = Math.PI / 180.0;
  const APT_WALL_H = 2.80;
  const APT_WALL_T = 0.12;

  const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
  const lerp = (a, b, t) => a + (b - a) * t;

  // ============================================================================
  // 1. WebGL2 Apartment Vertex & Fragment Shaders (Zero-Loop Procedural PBR)
  // ============================================================================
  const APT_VS = `#version 300 es
  layout(location=0) in vec3 aPos;
  layout(location=1) in vec3 aNorm;
  layout(location=2) in vec4 aCol;
  layout(location=3) in vec2 aMat;
  uniform mat4 uVP;
  uniform float uFloorY;
  out vec3 vWorldPos, vLocalPos, vNorm;
  out vec4 vCol;
  out vec2 vMat;
  void main() {
    vLocalPos = aPos;
    vWorldPos = vec3(aPos.x, aPos.y + uFloorY, aPos.z);
    vNorm = aNorm;
    vCol = aCol;
    vMat = aMat;
    gl_Position = uVP * vec4(vWorldPos, 1.0);
  }`;

  const APT_FS = `#version 300 es
  precision highp float;
  in vec3 vWorldPos, vLocalPos, vNorm;
  in vec4 vCol;
  in vec2 vMat;
  uniform mat4 uView;
  uniform vec3 uCamPos;
  uniform float uTime, uExposure, uHdrEncode, uBowlRipple, uFlushSwirl;
  uniform int uDirectOut;
  layout(location=0) out vec4 fragColor;
  layout(location=1) out vec4 fragNorm;

  float aptHash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  float aptNoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = aptHash21(i);
    float b = aptHash21(i + vec2(1.0, 0.0));
    float c = aptHash21(i + vec2(0.0, 1.0));
    float d = aptHash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float aptFbm2(vec2 p) {
    return aptNoise2(p) * 0.65 + aptNoise2(p * 2.13 + vec2(11.7, 5.3)) * 0.35;
  }

  vec3 aptAgxQuick(vec3 c) {
    return pow(clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0), vec3(1.0 / 2.2));
  }

  vec3 aptPointLight(vec3 p, vec3 n, vec3 lPos, vec3 lCol, float radius) {
    vec3 d = lPos - p;
    float dist = length(d);
    float att = clamp(1.0 - dist / radius, 0.0, 1.0);
    att = att * att / (1.0 + 0.85 * dist * dist);
    float ndl = max(dot(n, d / max(dist, 0.001)), 0.0);
    return lCol * (att * (0.28 + 0.72 * ndl));
  }

  void main() {
    vec3 n = normalize(vNorm);
    vec3 base = vCol.rgb;
    float alpha = vCol.a;
    float rough = clamp(vMat.x, 0.05, 0.98);
    float mk = vMat.y;

    // 1. Floors: Honey-blonde Scandinavian oak parquet & honed limestone tiles (strictly interior!)
    bool inLichthof = (vLocalPos.x > 5.02 && vLocalPos.x < 7.58 && vLocalPos.z < -0.77);
    if (mk < 0.12 && vLocalPos.y < 0.022 && n.y > 0.85 &&
        vLocalPos.x >= -5.02 && vLocalPos.x <= 12.22 && abs(vLocalPos.z) <= 3.77 && !inLichthof) {
      if (vLocalPos.x >= 0.50 && vLocalPos.x <= 5.02 && vLocalPos.z >= 0.25) {
        // Bathroom 60x60 cm honed warm dove-grey limestone floor
        vec2 uv = vLocalPos.xz / 0.60;
        vec2 g = fract(uv);
        vec2 tid = floor(uv);
        vec2 fw = max(vec2(0.014), fwidth(uv) * 1.35);
        float gx = smoothstep(0.0, fw.x, min(g.x, 1.0 - g.x));
        float gy = smoothstep(0.0, fw.y, min(g.y, 1.0 - g.y));
        float tileMask = gx * gy;
        float tv = aptHash21(tid);
        float vein = aptFbm2(vLocalPos.xz * 3.4 + vec2(tv * 7.0, tv * 3.0));
        vec3 stone = mix(vec3(0.79, 0.78, 0.75), vec3(0.87, 0.86, 0.83), vein * 0.7 + tv * 0.3);
        vec3 grout = vec3(0.60, 0.60, 0.58);
        base = mix(grout, stone, tileMask);
        bool inShower = (vLocalPos.x >= 3.66 && vLocalPos.z <= 1.66);
        rough = mix(0.72, inShower ? 0.22 : 0.34, tileMask);
      } else if (vLocalPos.x < 0.50 && vLocalPos.z < -0.60) {
        // Kitchenette 60x60 cm pale warm Nordic limestone
        vec2 uv = vLocalPos.xz / 0.60;
        vec2 g = fract(uv);
        vec2 tid = floor(uv);
        vec2 fw = max(vec2(0.014), fwidth(uv) * 1.35);
        float gx = smoothstep(0.0, fw.x, min(g.x, 1.0 - g.x));
        float gy = smoothstep(0.0, fw.y, min(g.y, 1.0 - g.y));
        float tileMask = gx * gy;
        float tv = aptHash21(tid + vec2(17.0, 9.0));
        float mottle = aptFbm2(vLocalPos.xz * 2.8 + tv * 5.0);
        vec3 stone = mix(vec3(0.81, 0.79, 0.75), vec3(0.89, 0.87, 0.83), mottle * 0.65 + tv * 0.35);
        base = mix(vec3(0.62, 0.60, 0.56), stone, tileMask);
        rough = mix(0.74, 0.36, tileMask);
      } else {
        // Living & Bedroom: Warm honey-blonde wide-plank oak parquet (0.18 m x 1.50 m, 3-row stagger)
        float ux = vLocalPos.x / 0.18;
        float row = floor(ux);
        float px = fract(ux);
        float uz = (vLocalPos.z + mod(row, 3.0) * 0.50) / 1.50;
        float colIdx = floor(uz);
        float pz = fract(uz);
        vec2 pid = vec2(row, colIdx);
        float h1 = aptHash21(pid);
        float h2 = aptHash21(pid + vec2(37.1, 19.4));

        float bwX = max(0.018, fwidth(ux) * 1.50);
        float bwZ = max(0.0045, fwidth(uz) * 1.50);
        float seamX = smoothstep(0.0, bwX, min(px, 1.0 - px));
        float seamZ = smoothstep(0.0, bwZ, min(pz, 1.0 - pz));
        float plankMask = seamX * seamZ;

        // Cathedral wood grain + longitudinal oak fibers
        float warp = aptFbm2(vec2(px * 2.6 + h1 * 11.0, pz * 5.2 + h2 * 7.0));
        float rings = 0.5 + 0.5 * sin((px * 5.4 + warp * 2.3 + h2 * 4.0) * 3.14159);
        float fibers = aptNoise2(vec2(px * 28.0 + h1 * 5.0, pz * 12.0));
        float grain = clamp(rings * 0.58 + fibers * 0.42, 0.0, 1.0);

        vec3 oakLight = vec3(0.84, 0.69, 0.47);
        vec3 oakMid   = vec3(0.75, 0.58, 0.37);
        vec3 oakDeep  = vec3(0.62, 0.45, 0.27);
        vec3 plankBase = mix(oakDeep, oakLight, 0.22 + 0.58 * h1 + 0.20 * h2);
        vec3 oakCol = mix(plankBase * 0.85, mix(oakMid, oakLight, grain), 0.62);
        vec3 grooveCol = vec3(0.30, 0.20, 0.11);

        base = mix(grooveCol, oakCol, plankMask);
        rough = mix(0.72, 0.29 + 0.10 * (1.0 - grain) + 0.04 * h2, plankMask);
      }

      // Warm daylight sun bounce pools near North, West & Twin-Wing courtyard windows
      float sunKitchen = smoothstep(1.9, 0.0, length((vLocalPos.xz - vec2(-2.60, -2.15)) * vec2(0.75, 0.95)));
      float sunBedroom = smoothstep(2.0, 0.0, length((vLocalPos.xz - vec2(3.25, -2.15)) * vec2(0.75, 0.95)));
      float sunLiving  = smoothstep(2.3, 0.0, length((vLocalPos.xz - vec2(-3.10, 1.40)) * vec2(0.85, 0.72)));
      float sunTwinS   = smoothstep(2.4, 0.0, length((vLocalPos.xz - vec2(9.20, 1.75)) * vec2(0.70, 0.78)));
      float sunTwinN   = smoothstep(2.0, 0.0, length((vLocalPos.xz - vec2(9.80, -2.15)) * vec2(0.75, 0.92)));
      base += vec3(0.11, 0.095, 0.065) * (sunKitchen * 0.85 + sunBedroom * 0.85 + sunLiving * 0.75 + sunTwinS * 0.78 + sunTwinN * 0.80);
    }

    // 2. Furniture oak fine satin grain (mk ~ 0.20)
    if (mk > 0.14 && mk < 0.28) {
      vec2 gUv = (abs(n.y) > 0.5) ? vLocalPos.xz : ((abs(n.x) > 0.5) ? vLocalPos.zy : vLocalPos.xy);
      float gr = aptNoise2(vec2(gUv.x * 24.0, gUv.y * 5.0)) * 0.5 + aptNoise2(vec2(gUv.x * 9.0, gUv.y * 2.2)) * 0.5;
      base *= (0.91 + 0.16 * gr);
      rough = clamp(rough + (0.5 - gr) * 0.06, 0.22, 0.68);
    }

    // 3. Woven linen / upholstery / rug micro-weave (mk ~ 0.35)
    if (mk > 0.30 && mk < 0.42) {
      vec2 tUv = (abs(n.y) > 0.5) ? vLocalPos.xz : ((abs(n.x) > 0.5) ? vLocalPos.zy : vLocalPos.xy);
      float w1 = sin(tUv.x * 160.0) * sin(tUv.y * 160.0);
      float w2 = aptNoise2(tUv * 26.0);
      base *= (0.95 + 0.05 * w1 + 0.05 * (w2 - 0.5));
    }

    // 4. Pebbled crash-mat vinyl micro-grain (mk ~ 0.62)
    if (mk > 0.56 && mk < 0.68) {
      float peb = aptNoise2(vLocalPos.xz * 85.0);
      base *= (0.95 + 0.08 * peb);
      rough = clamp(rough + (peb - 0.5) * 0.08, 0.32, 0.72);
    }

    // 5. Glossy staggered subway tile for kitchen backsplash & shower splash walls (mk ~ 0.75)
    if (mk > 0.69 && mk < 0.84) {
      float uAxis = (abs(n.x) > 0.5) ? vLocalPos.z : vLocalPos.x;
      float vy = vLocalPos.y / 0.075;
      float rIdx = floor(vy);
      float vx = (uAxis + mod(rIdx, 2.0) * 0.11) / 0.22;
      vec2 f = vec2(fract(vx), fract(vy));
      vec2 fw = max(vec2(0.025, 0.055), vec2(fwidth(vx), fwidth(vy)) * 1.4);
      float mX = smoothstep(0.0, fw.x, min(f.x, 1.0 - f.x));
      float mY = smoothstep(0.0, fw.y, min(f.y, 1.0 - f.y));
      float mask = mX * mY;
      float tv = aptHash21(vec2(floor(vx), rIdx));
      base = mix(vec3(0.76, 0.77, 0.76), base * (0.97 + 0.05 * tv), mask);
      rough = mix(0.68, 0.14, mask);
    }

    // 5B. European silver birch bark with dark horizontal lenticels & basal fissures (mk ~ 0.45)
    if (mk > 0.43 && mk < 0.48) {
      float angB = atan(vLocalPos.z, vLocalPos.x);
      float barkN = aptNoise2(vec2(angB * 3.5, vLocalPos.y * 18.0));
      float lenticel = smoothstep(0.66, 0.86, sin(vLocalPos.y * 62.0 + barkN * 6.5) * 0.5 + 0.5)
                     * smoothstep(0.42, 0.82, aptNoise2(vec2((vLocalPos.x + vLocalPos.z) * 16.0, vLocalPos.y * 28.0)));
      float baseDark = (1.0 - smoothstep(0.0, 0.55, vLocalPos.y)) * smoothstep(0.32, 0.72, barkN);
      base = mix(base * (0.94 + 0.10 * barkN), vec3(0.18, 0.16, 0.14), clamp(lenticel * 0.62 + baseDark * 0.65, 0.0, 0.82));
      rough = clamp(0.76 + lenticel * 0.14, 0.68, 0.94);
    }

    // 5C. Sunlit Scandinavian birch/linden foliage, herb fronds & courtyard lawn (mk ~ 0.52)
    if (mk > 0.49 && mk < 0.55) {
      float dap = aptFbm2(vLocalPos.xz * 2.3 + vec2(vLocalPos.y * 1.7, vLocalPos.x * 1.1));
      float microL = aptNoise2(vLocalPos.xz * 14.0 + vec2(vLocalPos.y * 11.0, 2.7));
      base = mix(base * 0.84, base * vec3(1.18, 1.14, 0.88), clamp(dap * 0.72 + microL * 0.28, 0.0, 1.0));
      rough = clamp(rough + (0.5 - microL) * 0.12, 0.44, 0.86);
    }

    // 5D. Nordic exterior warm lime-plaster, terracotta & courtyard stone paving (mk ~ 0.86)
    if (mk > 0.84 && mk < 0.88) {
      vec2 pUv = (abs(n.y) > 0.5) ? vLocalPos.xz : ((abs(n.x) > 0.5) ? vLocalPos.zy : vLocalPos.xy);
      float st = aptFbm2(pUv * 4.5);
      base *= (0.93 + 0.13 * st);
      rough = clamp(rough + (0.5 - st) * 0.08, 0.54, 0.92);
    }

    // 6. Animated toilet bowl water ripple & flush vortex (mk ~ 3.0)
    if (mk > 2.75 && mk < 3.4) {
      vec2 rel = vLocalPos.xz - vec2(2.48, 0.74);
      float rad = length(rel);
      float ang = atan(rel.y, rel.x);
      float wv = sin(rad * 72.0 - uTime * 9.5) * uBowlRipple * 0.18;
      float sw = sin(ang * 3.0 + rad * 45.0 - uTime * 15.0) * uFlushSwirl * 0.28;
      n = normalize(n + vec3(cos(ang) * (wv + sw), 0.0, sin(ang) * (wv + sw)));
      base += vec3(0.14, 0.18, 0.22) * (0.5 + 0.5 * sw) * uFlushSwirl;
    }

    // 7. Emissive practical lights (mk ~ 2.0) & soft Nordic daylight sky vista gradient (mk ~ 2.15)
    if (mk > 2.10 && mk < 2.25) {
      float skyT = clamp((vLocalPos.y - 0.65) / 4.20, 0.0, 1.0);
      float wisp = aptFbm2(vec2((vLocalPos.x + vLocalPos.z) * 0.26, vLocalPos.y * 0.55));
      vec3 skyCol = mix(vec3(0.95, 0.93, 0.88), vec3(0.58, 0.77, 0.94), smoothstep(0.0, 0.88, skyT));
      skyCol = mix(skyCol, vec3(0.97, 0.97, 0.95), smoothstep(0.56, 0.82, wisp) * 0.28 * smoothstep(0.18, 0.80, skyT));
      vec3 emSky = skyCol * 1.18 * uExposure;
      fragColor = (uDirectOut == 1) ? vec4(aptAgxQuick(emSky), alpha) : vec4(emSky * uHdrEncode, alpha);
      fragNorm = vec4(0.5, 0.5, 1.0, 0.0);
      return;
    }
    if (mk > 1.75 && mk < 2.08) {
      vec3 em = base * 1.42 * uExposure;
      fragColor = (uDirectOut == 1) ? vec4(aptAgxQuick(em), alpha) : vec4(em * uHdrEncode, alpha);
      fragNorm = vec4(0.5, 0.5, 1.0, 0.0);
      return;
    }

    vec3 v = normalize(uCamPos - vWorldPos);
    vec3 lSun = normalize(vec3(-0.34, 0.82, 0.46));
    vec3 lSky = normalize(vec3(0.52, 0.70, -0.49));
    bool isOutdoor = (vLocalPos.x < -5.05 || vLocalPos.z < -3.80 || vLocalPos.x > 12.26 ||
                      (vLocalPos.x > 5.04 && vLocalPos.x < 7.56 && vLocalPos.z < -0.79));
    float ao = mix(0.80, 1.0, smoothstep(0.0, 0.24, vLocalPos.y));
    vec3 hemiIn  = mix(vec3(0.24, 0.20, 0.16), vec3(0.45, 0.46, 0.48), 0.5 + 0.5 * n.y) * ao;
    vec3 hemiOut = mix(vec3(0.32, 0.31, 0.26), vec3(0.54, 0.62, 0.72), 0.5 + 0.5 * n.y) * mix(0.86, 1.0, smoothstep(-0.14, 0.45, vLocalPos.y));
    vec3 hemi = isOutdoor ? hemiOut : hemiIn;
    vec3 keyLit = vec3(1.00, 0.94, 0.85) * max(dot(n, lSun), 0.0) * (isOutdoor ? 1.06 : 0.78);
    vec3 fillLit = vec3(0.48, 0.54, 0.62) * max(dot(n, lSky), 0.0) * (isOutdoor ? 0.38 : 0.30);

    // Warm 2700K practical interior bounce lights (interior only)
    vec3 prac = vec3(0.0);
    if (!isOutdoor) {
      vec3 warmCol = vec3(1.0, 0.82, 0.58);
      prac = aptPointLight(vLocalPos, n, vec3(4.62, 0.82, -3.19), warmCol * 0.48, 2.5)
           + aptPointLight(vLocalPos, n, vec3(4.62, 0.82, -0.91), warmCol * 0.48, 2.5)
           + aptPointLight(vLocalPos, n, vec3(-4.18, 1.44, -3.38), warmCol * 0.58, 2.2)
           + aptPointLight(vLocalPos, n, vec3(1.25, 1.38, 0.44), warmCol * 0.46, 2.0)
           + aptPointLight(vLocalPos, n, vec3(-4.58, 1.56, -0.08), warmCol * 0.42, 2.4)
           + aptPointLight(vLocalPos, n, vec3(8.55, 1.24, 1.85), warmCol * 0.54, 2.8)
           + aptPointLight(vLocalPos, n, vec3(11.35, 1.56, 3.12), warmCol * 0.48, 2.6);
    }
    vec3 leafTrans = (mk > 0.49 && mk < 0.55)
                   ? (base * vec3(1.15, 1.08, 0.65) * (0.14 + 0.22 * pow(max(dot(-v, lSun), 0.0), 2.2)))
                   : vec3(0.0);

    vec3 col = base * (hemi + keyLit + fillLit + prac) + leafTrans;

    float ndv = max(dot(n, v), 0.0);
    float fres = pow(1.0 - ndv, 4.0);
    float specPow = mix(112.0, 10.0, rough);
    float spec1 = pow(max(dot(n, normalize(lSun + v)), 0.0), specPow);
    float spec2 = pow(max(dot(n, normalize(lSky + v)), 0.0), specPow * 0.6) * 0.35;
    float isMetal = (mk > 0.88 && mk < 1.25) ? 1.0 : 0.0;
    float isMirror = (mk > 1.32 && mk < 1.70) ? 1.0 : 0.0;
    float isGlass = (mk > 2.35 && mk < 2.72) ? 1.0 : 0.0;
    float sw = isMirror > 0.5 ? 0.92 : (isGlass > 0.5 ? 0.82 : (isMetal > 0.5 ? 0.88 : ((mk > 0.44 && mk < 0.84) ? 0.42 : 0.18)));
    vec3 specTint = mix(vec3(1.0, 0.98, 0.94), base, isMetal * 0.62);
    col += specTint * ((spec1 + spec2) * sw + fres * sw * 0.34);

    // 8. Silvered mirror reflection (backlit bathroom mirror & full-length gym mirror)
    if (isMirror > 0.5) {
      vec3 rv = reflect(-v, n);
      float ry = clamp(rv.y * 0.5 + 0.5, 0.0, 1.0);
      vec3 refFloor = vec3(0.68, 0.56, 0.40);
      vec3 refWall  = vec3(0.86, 0.84, 0.80);
      vec3 refSky   = vec3(0.95, 0.96, 0.98);
      vec3 refEnv = mix(refFloor, refWall, smoothstep(0.24, 0.54, ry));
      refEnv = mix(refEnv, refSky, smoothstep(0.62, 0.92, ry));
      float winGlint = pow(max(dot(rv, normalize(vec3(-0.4, 0.35, -0.85))), 0.0), 14.0);
      refEnv += vec3(0.26, 0.25, 0.22) * winGlint;
      col = mix(col * 0.30, refEnv, 0.78 + 0.16 * fres);
    }

    // 9. Clean semi-transparent frameless shower glass & clear architectural window glazing
    if (isGlass > 0.5 && mk < 2.56) {
      vec3 rv = reflect(-v, n);
      vec3 glassRef = mix(vec3(0.76, 0.84, 0.88), vec3(0.96, 0.98, 1.0), clamp(rv.y * 0.5 + 0.5, 0.0, 1.0));
      col = mix(col, glassRef, 0.36 + 0.42 * fres);
      alpha = clamp(vCol.a + 0.28 * fres, 0.07, 0.48);
    }

    col *= uExposure;
    fragColor = (uDirectOut == 1) ? vec4(aptAgxQuick(col), alpha) : vec4(col * uHdrEncode, alpha);
    vec3 nV = normalize(mat3(uView) * n);
    fragNorm = (alpha > 0.92) ? vec4(nV * 0.5 + 0.5, 0.72) : vec4(0.5, 0.5, 1.0, 0.0);
  }`;

  // ============================================================================
  // 2. Procedural Mesh Builder Primitives
  // ============================================================================
  function makeMeshBuilder() {
    const verts = [], indices = [];
    let vc = 0;
    const pv = (x, y, z, nx, ny, nz, c, r, m) => {
      verts.push(x, y, z, nx, ny, nz, c[0], c[1], c[2], c.length > 3 ? c[3] : 1.0, r, m);
      return vc++;
    };
    const tri = (p0, p1, p2, n, c, r, m) => {
      const i0 = pv(p0[0], p0[1], p0[2], n[0], n[1], n[2], c, r, m);
      const i1 = pv(p1[0], p1[1], p1[2], n[0], n[1], n[2], c, r, m);
      const i2 = pv(p2[0], p2[1], p2[2], n[0], n[1], n[2], c, r, m);
      indices.push(i0, i1, i2);
    };
    const quad = (p0, p1, p2, p3, n, c, r, m) => {
      const i0 = pv(p0[0], p0[1], p0[2], n[0], n[1], n[2], c, r, m);
      const i1 = pv(p1[0], p1[1], p1[2], n[0], n[1], n[2], c, r, m);
      const i2 = pv(p2[0], p2[1], p2[2], n[0], n[1], n[2], c, r, m);
      const i3 = pv(p3[0], p3[1], p3[2], n[0], n[1], n[2], c, r, m);
      indices.push(i0, i1, i2, i0, i2, i3);
    };
    const addBox = (cx, cy, cz, sx, sy, sz, c, r, m) => {
      const x0 = cx - sx * 0.5, x1 = cx + sx * 0.5;
      const y0 = cy - sy * 0.5, y1 = cy + sy * 0.5;
      const z0 = cz - sz * 0.5, z1 = cz + sz * 0.5;
      quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1], c, r, m);
      quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1], c, r, m);
      quad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1, 0, 0], c, r, m);
      quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0], c, r, m);
      quad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0, 1, 0], c, r, m);
      quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0], c, r, m);
    };
    const box = (x0, x1, y0, y1, z0, z1, c, r, m) =>
      addBox(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1), Math.abs(x1 - x0), Math.abs(y1 - y0), Math.abs(z1 - z0), c, r, m);

    // Beveled top-edge slab (ideal for stitched crash mat panels & cushions)
    const beveledSlab = (x0, x1, y0, y1, z0, z1, bev, c, r, m) => {
      const h = y1 - y0;
      const b = Math.min(bev, 0.45 * Math.min(x1 - x0, z1 - z0), 0.48 * h);
      const ym = y1 - b;
      box(x0, x1, y0, ym, z0, z1, c, r, m);
      const ix0 = x0 + b, ix1 = x1 - b, iz0 = z0 + b, iz1 = z1 - b;
      quad([ix0, y1, iz1], [ix1, y1, iz1], [ix1, y1, iz0], [ix0, y1, iz0], [0, 1, 0], c, r, m);
      const s = 0.7071;
      quad([x0, ym, z1], [x1, ym, z1], [ix1, y1, iz1], [ix0, y1, iz1], [0, s, s], c, r, m);
      quad([x1, ym, z0], [x0, ym, z0], [ix0, y1, iz0], [ix1, y1, iz0], [0, s, -s], c, r, m);
      quad([x1, ym, z1], [x1, ym, z0], [ix1, y1, iz0], [ix1, y1, iz1], [s, s, 0], c, r, m);
      quad([x0, ym, z0], [x0, ym, z1], [ix0, y1, iz1], [ix0, y1, iz0], [-s, s, 0], c, r, m);
    };

    const cyl = (cx, y0, cz, rb, rt, h, segs, c, r, m, cap, tx, tz) => {
      const n = Math.max(6, segs || 12), rx = (tx || 0) * DEG2RAD, rz = (tz || 0) * DEG2RAD;
      const crx = Math.cos(rx), srx = Math.sin(rx), crz = Math.cos(rz), srz = Math.sin(rz);
      const xf = (lx, ly, lz) => {
        const y1 = ly * crx - lz * srx;
        return [cx + lx * crz - y1 * srz, y0 + lx * srz + y1 * crz, cz + ly * srx + lz * crx];
      };
      const xfn = (nx, ny, nz) => {
        const y1 = ny * crx - nz * srx;
        return [nx * crz - y1 * srz, nx * srz + y1 * crz, ny * srx + nz * crx];
      };
      for (let i = 0; i < n; ++i) {
        const a0 = (i / n) * 6.2831853, a1 = ((i + 1) / n) * 6.2831853;
        const p0 = xf(Math.cos(a0) * rb, 0, Math.sin(a0) * rb);
        const p1 = xf(Math.cos(a1) * rb, 0, Math.sin(a1) * rb);
        const p2 = xf(Math.cos(a1) * rt, h, Math.sin(a1) * rt);
        const p3 = xf(Math.cos(a0) * rt, h, Math.sin(a0) * rt);
        const sn = xfn(Math.cos(0.5 * (a0 + a1)), 0, Math.sin(0.5 * (a0 + a1)));
        quad(p0, p1, p2, p3, sn, c, r, m);
        if (cap !== false) {
          const tc = xf(0, h, 0);
          const tn = xfn(0, 1, 0);
          indices.push(
            pv(tc[0], tc[1], tc[2], tn[0], tn[1], tn[2], c, r, m),
            pv(p2[0], p2[1], p2[2], tn[0], tn[1], tn[2], c, r, m),
            pv(p3[0], p3[1], p3[2], tn[0], tn[1], tn[2], c, r, m)
          );
        }
      }
    };

    const ring = (cx, y0, cz, rxO, rzO, rxI, rzI, h, segs, c, r, m) => {
      const n = Math.max(10, segs || 16);
      for (let i = 0; i < n; ++i) {
        const a0 = (i / n) * 6.2831853, a1 = ((i + 1) / n) * 6.2831853;
        const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1);
        const nm = [Math.cos(0.5 * (a0 + a1)), 0, Math.sin(0.5 * (a0 + a1))];
        const o0 = [cx + c0 * rxO, y0, cz + s0 * rzO], o1 = [cx + c1 * rxO, y0, cz + s1 * rzO];
        const o2 = [cx + c1 * rxO, y0 + h, cz + s1 * rzO], o3 = [cx + c0 * rxO, y0 + h, cz + s0 * rzO];
        const i0 = [cx + c0 * rxI, y0, cz + s0 * rzI], i1 = [cx + c1 * rxI, y0, cz + s1 * rzI];
        const i2 = [cx + c1 * rxI, y0 + h, cz + s1 * rzI], i3 = [cx + c0 * rxI, y0 + h, cz + s0 * rzI];
        quad(o0, o1, o2, o3, nm, c, r, m);
        quad(i1, i0, i3, i2, [-nm[0], 0, -nm[2]], c, r, m);
        quad(o3, o2, i2, i3, [0, 1, 0], c, r, m);
      }
    };

    const ellip = (cx, cy, cz, rx, ry, rz, c, r, m, yaw) => {
      const stN = 7, slN = 12, cyw = Math.cos(yaw || 0), syw = Math.sin(yaw || 0), bv = vc;
      for (let st = 0; st <= stN; ++st) {
        const ph = (st / stN) * Math.PI, sp = Math.sin(ph), cp = Math.cos(ph);
        for (let sl = 0; sl <= slN; ++sl) {
          const th = (sl / slN) * 6.2831853, ct = Math.cos(th), st2 = Math.sin(th);
          const lx = sp * ct * rx, lz = sp * st2 * rz;
          pv(
            cx + lx * cyw - lz * syw, cy + cp * ry, cz + lx * syw + lz * cyw,
            sp * ct * cyw - sp * st2 * syw, cp, sp * ct * syw + sp * st2 * cyw,
            c, r, m
          );
        }
      }
      for (let st = 0; st < stN; ++st) {
        for (let sl = 0; sl < slN; ++sl) {
          const a = bv + st * (slN + 1) + sl, b = a + slN + 1;
          indices.push(a, b, a + 1, b, b + 1, a + 1);
        }
      }
    };

    // Pleated linen drapery panel along X (axis='x', normal +Z) or Z (axis='z', normal +X)
    const pleatedCurtain = (axis, fixedCoord, u0, u1, y0, y1, folds, amp, c) => {
      const segsU = Math.max(8, folds * 4);
      const segsY = 4;
      const bv = vc;
      const signN = (axis === "x") ? 1.0 : 1.0;
      for (let iy = 0; iy <= segsY; ++iy) {
        const ty = iy / segsY;
        const y = lerp(y0, y1, ty);
        const flare = 1.0 + 0.22 * (1.0 - ty);
        for (let iu = 0; iu <= segsU; ++iu) {
          const tu = iu / segsU;
          const u = lerp(u0, u1, tu);
          const phase = tu * folds * Math.PI * 2.0;
          const wave = Math.sin(phase) * amp * flare;
          const dw = Math.cos(phase) * amp * flare * (folds * Math.PI * 2.0) / Math.max(0.05, Math.abs(u1 - u0));
          const nl = Math.hypot(dw, 1.0);
          if (axis === "x") {
            pv(u, y, fixedCoord + wave, -dw / nl, 0.0, signN / nl, c, 0.88, 0.35);
          } else {
            pv(fixedCoord + wave, y, u, signN / nl, 0.0, -dw / nl, c, 0.88, 0.35);
          }
        }
      }
      for (let iy = 0; iy < segsY; ++iy) {
        for (let iu = 0; iu < segsU; ++iu) {
          const a = bv + iy * (segsU + 1) + iu, b = a + (segsU + 1);
          indices.push(a, a + 1, b, a + 1, b + 1, b);
        }
      }
    };

    // Curved arched botanical Monstera leaf with central rib, tapered lobe & natural droop
    const monsteraLeaf = (bx, by, bz, yawRad, stemLen, leafLen, leafWid, elevRad, droopRad, leafCol, stemCol) => {
      const ca = Math.cos(yawRad), sa = Math.sin(yawRad);
      const tx = ca, tz = sa;
      const sx = -sa, sz = ca;
      // Arched petiole stem (3 segments)
      let px = bx, py = by, pz = bz;
      const sSteps = 3;
      for (let k = 1; k <= sSteps; ++k) {
        const f0 = (k - 1) / sSteps, f1 = k / sSteps;
        const p0x = bx + tx * (stemLen * f0 * Math.cos(elevRad));
        const p0y = by + stemLen * (f0 * Math.sin(elevRad) + 0.06 * Math.sin(f0 * Math.PI));
        const p0z = bz + tz * (stemLen * f0 * Math.cos(elevRad));
        const p1x = bx + tx * (stemLen * f1 * Math.cos(elevRad));
        const p1y = by + stemLen * (f1 * Math.sin(elevRad) + 0.06 * Math.sin(f1 * Math.PI));
        const p1z = bz + tz * (stemLen * f1 * Math.cos(elevRad));
        const w = 0.0085 * (1.0 - 0.3 * f0);
        quad(
          [p0x - sx * w, p0y, p0z - sz * w], [p0x + sx * w, p0y, p0z + sz * w],
          [p1x + sx * w * 0.85, p1y, p1z + sz * w * 0.85], [p1x - sx * w * 0.85, p1y, p1z - sz * w * 0.85],
          [0, 1, 0], stemCol, 0.56, 0.0
        );
        px = p1x; py = p1y; pz = p1z;
      }
      // Curved fenestrated-feel heart-shaped leaf blade (5 longitudinal stations)
      const segs = 5;
      const widths = [0.02, 0.88, 1.00, 0.72, 0.34, 0.0];
      const vCurl = [0.0, 0.022, 0.028, 0.018, 0.008, 0.0];
      const spine = [];
      for (let i = 0; i <= segs; ++i) {
        const t = i / segs;
        const pitch = elevRad * 0.35 - droopRad * (t * t);
        const reach = leafLen * t;
        const lx = px + tx * (reach * Math.cos(pitch));
        const ly = py + reach * Math.sin(pitch);
        const lz = pz + tz * (reach * Math.cos(pitch));
        const hw = leafWid * 0.5 * widths[i];
        const lift = vCurl[i];
        spine.push({
          c: [lx, ly, lz],
          l: [lx - sx * hw, ly + lift, lz - sz * hw],
          r: [lx + sx * hw, ly + lift, lz + sz * hw],
          n: [-tx * Math.sin(pitch) * 0.45, Math.max(0.45, Math.cos(pitch)), -tz * Math.sin(pitch) * 0.45],
        });
      }
      for (let i = 0; i < segs; ++i) {
        const a = spine[i], b = spine[i + 1];
        const nLen = Math.hypot(a.n[0], a.n[1], a.n[2]) || 1.0;
        const nm = [a.n[0] / nLen, a.n[1] / nLen, a.n[2] / nLen];
        if (i < segs - 1) {
          quad(a.c, a.l, b.l, b.c, nm, leafCol, 0.42, 0.0);
          quad(a.c, b.c, b.r, a.r, nm, leafCol, 0.42, 0.0);
        } else {
          tri(a.c, a.l, b.c, nm, leafCol, 0.42, 0.0);
          tri(a.c, b.c, a.r, nm, leafCol, 0.42, 0.0);
        }
      }
    };

    const pottedMonstera = (cx, y0, cz, scale) => {
      const s = scale || 1.0;
      const oakS = [0.68, 0.52, 0.34, 1.0];
      const potC = [0.89, 0.85, 0.79, 1.0];
      const soil = [0.24, 0.17, 0.12, 1.0];
      // 3-legged turned oak stand
      const standH = 0.22 * s;
      for (let k = 0; k < 3; ++k) {
        const ang = k * 2.0944 + 0.4;
        const lx = cx + Math.cos(ang) * 0.15 * s;
        const lz = cz + Math.sin(ang) * 0.15 * s;
        cyl(lx, y0, lz, 0.015 * s, 0.018 * s, standH + 0.14 * s, 8, oakS, 0.46, 0.20);
      }
      ring(cx, y0 + standH - 0.02 * s, cz, 0.165 * s, 0.165 * s, 0.142 * s, 0.142 * s, 0.03 * s, 14, oakS, 0.46, 0.20);
      // Matte Nordic stoneware ceramic planter + soil
      cyl(cx, y0 + standH, cz, 0.135 * s, 0.175 * s, 0.30 * s, 16, potC, 0.52, 0.50);
      cyl(cx, y0 + standH + 0.27 * s, cz, 0.155 * s, 0.155 * s, 0.025 * s, 12, soil, 0.92, 0.0);
      // 11 multi-height curved Monstera fronds (ZERO spheres!)
      const leafSpecs = [
        [0.15, 0.34, 0.28, 0.22, 0.98, 0.65, [0.16, 0.42, 0.20, 1]],
        [0.85, 0.44, 0.32, 0.24, 1.08, 0.72, [0.19, 0.47, 0.23, 1]],
        [1.52, 0.38, 0.29, 0.22, 0.88, 0.78, [0.14, 0.38, 0.18, 1]],
        [2.20, 0.48, 0.33, 0.25, 1.14, 0.68, [0.21, 0.50, 0.24, 1]],
        [2.92, 0.36, 0.27, 0.21, 0.82, 0.82, [0.17, 0.43, 0.21, 1]],
        [3.65, 0.46, 0.31, 0.24, 1.04, 0.74, [0.15, 0.40, 0.19, 1]],
        [4.38, 0.39, 0.28, 0.22, 0.90, 0.76, [0.22, 0.52, 0.25, 1]],
        [5.12, 0.45, 0.30, 0.23, 1.02, 0.70, [0.18, 0.45, 0.22, 1]],
        [5.80, 0.32, 0.25, 0.19, 0.72, 0.86, [0.20, 0.48, 0.23, 1]],
        [0.52, 0.52, 0.26, 0.20, 1.24, 0.52, [0.26, 0.58, 0.28, 1]],
        [3.28, 0.50, 0.25, 0.19, 1.22, 0.56, [0.25, 0.56, 0.27, 1]],
      ];
      const stemCol = [0.20, 0.44, 0.21, 1.0];
      const baseY = y0 + standH + 0.28 * s;
      for (const ls of leafSpecs) {
        monsteraLeaf(cx, baseY, cz, ls[0], ls[1] * s, ls[2] * s, ls[3] * s, ls[4], ls[5], ls[6], stemCol);
      }
    };

    // Lightweight faceted 20-triangle icosahedral foliage cluster (airy sunlit European birch/linden tufts)
    const ICO_PHI = 1.61803398875;
    const ICO_N = Math.hypot(1.0, ICO_PHI);
    const ICO_A = 1.0 / ICO_N, ICO_B = ICO_PHI / ICO_N;
    const ICO_V = [
      [-ICO_A, ICO_B, 0], [ICO_A, ICO_B, 0], [-ICO_A, -ICO_B, 0], [ICO_A, -ICO_B, 0],
      [0, -ICO_A, ICO_B], [0, ICO_A, ICO_B], [0, -ICO_A, -ICO_B], [0, ICO_A, -ICO_B],
      [ICO_B, 0, -ICO_A], [ICO_B, 0, ICO_A], [-ICO_B, 0, -ICO_A], [-ICO_B, 0, ICO_A],
    ];
    const ICO_F = [
      [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
      [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
      [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    const leafCluster = (cx, cy, cz, rx, ry, rz, yaw, c) => {
      const cyw = Math.cos(yaw || 0), syw = Math.sin(yaw || 0);
      const pts = ICO_V.map((v) => {
        const lx = v[0] * rx, ly = v[1] * ry, lz = v[2] * rz;
        return [cx + lx * cyw - lz * syw, cy + ly, cz + lx * syw + lz * cyw];
      });
      for (const f of ICO_F) {
        const p0 = pts[f[0]], p1 = pts[f[1]], p2 = pts[f[2]];
        const ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
        const vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
        let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const nl = Math.hypot(nx, ny, nz) || 1.0;
        nx /= nl; ny /= nl; nz /= nl;
        // Blend facet normal slightly toward outward radial vector for crisp sunlit faceted leaf readability
        const mx = (p0[0] + p1[0] + p2[0]) / 3 - cx, my = (p0[1] + p1[1] + p2[1]) / 3 - cy, mz = (p0[2] + p1[2] + p2[2]) / 3 - cz;
        const ml = Math.hypot(mx, my, mz) || 1.0;
        let fnx = nx * 0.65 + (mx / ml) * 0.35, fny = ny * 0.65 + (my / ml) * 0.35, fnz = nz * 0.65 + (mz / ml) * 0.35;
        const fl = Math.hypot(fnx, fny, fnz) || 1.0;
        tri(p0, p1, p2, [fnx / fl, fny / fl, fnz / fl], c, 0.66, 0.52);
      }
    };

    // Lightweight arching balcony herb/fern frond (5 triangles per frond)
    const herbFrond = (bx, by, bz, yawRad, len, archH, wid, c) => {
      const ca = Math.cos(yawRad), sa = Math.sin(yawRad);
      const sx = -sa, sz = ca;
      const st = [
        [0.0, 0.0, 0.35],
        [0.36, 0.72, 1.00],
        [0.74, 1.00, 0.74],
        [1.00, 0.78, 0.00],
      ];
      const ringPts = st.map(([t, yk, wk]) => {
        const px = bx + ca * (len * t), py = by + archH * yk, pz = bz + sa * (len * t);
        const hw = wid * 0.5 * wk;
        return { l: [px - sx * hw, py, pz - sz * hw], r: [px + sx * hw, py, pz + sz * hw], c: [px, py, pz] };
      });
      quad(ringPts[0].l, ringPts[0].r, ringPts[1].r, ringPts[1].l, [ca * 0.25, 0.94, sa * 0.25], c, 0.58, 0.52);
      quad(ringPts[1].l, ringPts[1].r, ringPts[2].r, ringPts[2].l, [ca * 0.10, 0.98, sa * 0.10], c, 0.58, 0.52);
      tri(ringPts[2].l, ringPts[2].r, ringPts[3].c, [-ca * 0.25, 0.94, -sa * 0.25], c, 0.58, 0.52);
    };

    // Slender sunlit European silver birch or linden tree (~242 tris total)
    const birchTree = (cx, y0, cz, height, yaw, isLinden) => {
      const barkCol = isLinden ? [0.64, 0.61, 0.56, 1.0] : [0.89, 0.87, 0.83, 1.0];
      const h1 = height * 0.48, h2 = height * 0.38;
      const leanX = Math.cos(yaw) * 0.08, leanZ = Math.sin(yaw) * 0.08;
      const rBase = isLinden ? 0.115 : 0.088;
      // Two-segment gently tapered trunk
      cyl(cx, y0, cz, rBase, rBase * 0.66, h1, 7, barkCol, 0.78, 0.45, false, Math.sin(yaw) * 3.0, -Math.cos(yaw) * 3.0);
      const midX = cx + leanX, midY = y0 + h1 - 0.05, midZ = cz + leanZ;
      cyl(midX, midY, midZ, rBase * 0.66, rBase * 0.26, h2, 6, barkCol, 0.78, 0.45, false, -Math.sin(yaw) * 2.5, Math.cos(yaw) * 2.5);
      // 4 slender forked upper branches
      const brSpecs = [
        [0.44, 0.0 + yaw, 0.95, 28],
        [0.52, 1.65 + yaw, 0.90, 32],
        [0.60, 3.25 + yaw, 0.85, 26],
        [0.68, 4.75 + yaw, 0.80, 30],
      ];
      for (const [hf, ang, blen, tilt] of brSpecs) {
        const by = y0 + height * hf;
        const bx = lerp(cx, midX, clamp(hf * 1.4, 0, 1));
        const bz = lerp(cz, midZ, clamp(hf * 1.4, 0, 1));
        cyl(bx, by, bz, rBase * 0.28, rBase * 0.09, blen, 5, barkCol, 0.78, 0.45, false, Math.sin(ang) * tilt, -Math.cos(ang) * tilt);
      }
      // 8 airy layered faceted sunlit leaf clusters
      const pal = isLinden
        ? [[0.24, 0.46, 0.19, 1], [0.34, 0.56, 0.22, 1], [0.42, 0.62, 0.25, 1], [0.29, 0.50, 0.20, 1]]
        : [[0.30, 0.52, 0.21, 1], [0.42, 0.63, 0.25, 1], [0.50, 0.69, 0.28, 1], [0.23, 0.43, 0.18, 1]];
      const tufts = [
        [0.05, 0.84, 0.02, 0.82, 0.60, 0.78, 0.2, pal[2]],
        [0.56, 0.64, 0.24, 0.68, 0.52, 0.62, 1.1, pal[1]],
        [-0.58, 0.62, 0.30, 0.70, 0.50, 0.64, 2.3, pal[0]],
        [0.34, 0.58, -0.52, 0.66, 0.48, 0.62, 0.7, pal[1]],
        [-0.42, 0.56, -0.46, 0.64, 0.46, 0.58, 3.1, pal[3]],
        [0.64, 0.48, -0.10, 0.56, 0.42, 0.54, 1.8, pal[0]],
        [-0.22, 0.76, -0.34, 0.62, 0.48, 0.58, 2.6, pal[2]],
        [0.12, 0.50, 0.58, 0.58, 0.44, 0.54, 0.4, pal[3]],
      ];
      const sc = height / 4.5;
      const cyw = Math.cos(yaw), syw = Math.sin(yaw);
      for (const [ox, hy, oz, rx, ry, rz, tyaw, col] of tufts) {
        const wx = midX + (ox * cyw - oz * syw) * sc;
        const wz = midZ + (ox * syw + oz * cyw) * sc;
        leafCluster(wx, y0 + height * hy, wz, rx * sc, ry * sc, rz * sc, tyaw + yaw, col);
      }
    };

    // Simple architectural pitched gable roof (6 triangles total)
    const pitchedRoof = (x0, x1, z0, z1, yEave, ridgeH, ridgeAlongX, c) => {
      const yTop = yEave + ridgeH;
      if (ridgeAlongX) {
        const zm = 0.5 * (z0 + z1);
        const nl = Math.hypot(ridgeH, 0.5 * (z1 - z0)) || 1.0;
        const ny = (0.5 * (z1 - z0)) / nl, nz = ridgeH / nl;
        quad([x0, yEave, z1], [x1, yEave, z1], [x1, yTop, zm], [x0, yTop, zm], [0, ny, nz], c, 0.76, 0.86);
        quad([x1, yEave, z0], [x0, yEave, z0], [x0, yTop, zm], [x1, yTop, zm], [0, ny, -nz], c, 0.76, 0.86);
        tri([x0, yEave, z0], [x0, yEave, z1], [x0, yTop, zm], [-1, 0, 0], c, 0.76, 0.86);
        tri([x1, yEave, z1], [x1, yEave, z0], [x1, yTop, zm], [1, 0, 0], c, 0.76, 0.86);
      } else {
        const xm = 0.5 * (x0 + x1);
        const nl = Math.hypot(ridgeH, 0.5 * (x1 - x0)) || 1.0;
        const ny = (0.5 * (x1 - x0)) / nl, nx = ridgeH / nl;
        quad([x1, yEave, z0], [x1, yEave, z1], [xm, yTop, z1], [xm, yTop, z0], [nx, ny, 0], c, 0.76, 0.86);
        quad([x0, yEave, z1], [x0, yEave, z0], [xm, yTop, z0], [xm, yTop, z1], [-nx, ny, 0], c, 0.76, 0.86);
        tri([x0, yEave, z1], [x1, yEave, z1], [xm, yTop, z1], [0, 0, 1], c, 0.76, 0.86);
        tri([x1, yEave, z0], [x0, yEave, z0], [xm, yTop, z0], [0, 0, -1], c, 0.76, 0.86);
      }
    };

    return {
      quad, addBox, box, beveledSlab, cyl, ring, ellip, pleatedCurtain, monsteraLeaf, pottedMonstera,
      leafCluster, herbFrond, birchTree, pitchedRoof,
      finish: () => ({ verts: new Float32Array(verts), indices: new Uint32Array(indices), numIndices: indices.length }),
    };
  }

  // ============================================================================
  // 3. Photorealistic Scandinavian Apartment Static & Dynamic Geometry Builders
  // ============================================================================
  function buildStaticApartmentMeshes(cutaway) {
    const op = makeMeshBuilder();
    const tr = makeMeshBuilder();
    const H = APT_WALL_H;
    const T = APT_WALL_T * 0.5;
    const fH = cutaway ? 0.22 : H;
    const mH = cutaway ? 1.44 : H;

    // Scandinavian gallery palette
    const wallPlaster = [0.93, 0.91, 0.88, 1.0];
    const bathWall    = [0.87, 0.87, 0.85, 1.0];
    const subTile     = [0.94, 0.94, 0.92, 1.0];
    const trimWhite   = [0.96, 0.95, 0.93, 1.0];
    const cabWhite    = [0.94, 0.93, 0.90, 1.0];
    const oakLight    = [0.76, 0.60, 0.40, 1.0];
    const oakWarm     = [0.68, 0.51, 0.33, 1.0];
    const oakDeep     = [0.49, 0.34, 0.20, 1.0];
    const linenCream  = [0.91, 0.88, 0.82, 1.0];
    const linenOat    = [0.82, 0.78, 0.72, 1.0];
    const rugJute     = [0.84, 0.79, 0.71, 1.0];
    const duvetWhite  = [0.95, 0.94, 0.91, 1.0];
    const slateThrow  = [0.46, 0.54, 0.62, 1.0];
    const blushPillow = [0.82, 0.64, 0.58, 1.0];
    const cerWhite    = [0.96, 0.97, 0.98, 1.0];
    const limestone   = [0.85, 0.84, 0.81, 1.0];
    const chrome      = [0.82, 0.85, 0.89, 1.0];
    const brass       = [0.78, 0.64, 0.36, 1.0];
    const matteBlack  = [0.14, 0.15, 0.17, 1.0];
    const stainless   = [0.78, 0.80, 0.83, 1.0];
    const mirrorFace  = [0.84, 0.88, 0.91, 1.0];
    const warmLed     = [1.00, 0.87, 0.66, 1.0];
    const dayGlow     = [0.99, 0.97, 0.90, 1.0];
    const showerGlass = [0.84, 0.93, 0.96, 0.18];
    const windowGlass = [0.88, 0.94, 0.99, 0.08];

    // -------------------------------------------------------------------------
    // A. Architectural Floors, Plaster Walls, Baseboards, Thresholds & Windows
    // -------------------------------------------------------------------------
    // Floors (shader renders oak parquet in Living/Bedroom, honed 60x60 limestone in Kitchen/Bath)
    op.box(-5.0, 0.50, -0.04, 0.0, -0.60, 3.75, [0.75, 0.58, 0.37, 1], 0.34, 0.0);
    op.box(0.50, 5.00, -0.04, 0.0, -3.75, 0.25, [0.75, 0.58, 0.37, 1], 0.34, 0.0);
    op.box(-5.0, 0.50, -0.04, 0.0, -3.75, -0.60, [0.85, 0.83, 0.79, 1], 0.36, 0.0);
    op.box(0.50, 5.00, -0.04, 0.0, 0.25, 3.75, [0.82, 0.81, 0.78, 1], 0.32, 0.0);
    // Brushed-brass transition threshold strips between rooms
    op.box(0.47, 0.53, 0.0, 0.006, 1.80, 2.95, brass, 0.24, 1.0);
    op.box(0.47, 0.53, 0.0, 0.006, -1.90, -0.65, brass, 0.24, 1.0);
    op.box(-4.92, 0.44, 0.0, 0.004, -0.615, -0.585, brass, 0.26, 1.0);

    // West outer wall with sunlit Living terrace window opening (z = 0.52..2.28, y = 0.96..2.42)
    op.box(-5.0 - T, -5.0 + T, 0.0, H, -3.75, 0.52, wallPlaster, 0.86, 0.0);
    op.box(-5.0 - T, -5.0 + T, 0.0, H, 2.28, 3.75, wallPlaster, 0.86, 0.0);
    op.box(-5.0 - T, -5.0 + T, 0.0, 0.96, 0.52, 2.28, wallPlaster, 0.86, 0.0);
    op.box(-5.0 - T, -5.0 + T, 2.42, H, 0.52, 2.28, wallPlaster, 0.86, 0.0);
    // West window oak sill, matte-black frame/mullions & clear low-iron architectural glazing (reveals balcony & birches!)
    op.box(-5.06, -4.90, 0.93, 0.98, 0.48, 2.32, oakLight, 0.40, 0.20);
    op.box(-5.03, -4.96, 0.96, 2.42, 0.52, 0.56, matteBlack, 0.36, 1.0);
    op.box(-5.03, -4.96, 0.96, 2.42, 2.24, 2.28, matteBlack, 0.36, 1.0);
    op.box(-5.03, -4.96, 2.38, 2.42, 0.52, 2.28, matteBlack, 0.36, 1.0);
    op.box(-5.03, -4.96, 0.96, 2.42, 1.38, 1.42, matteBlack, 0.36, 1.0);
    tr.box(-5.025, -5.012, 0.98, 2.38, 0.56, 2.24, windowGlass, 0.05, 2.50);
    // West pleated floor-to-ceiling curtains & matte-black rod with brass finials
    op.cyl(-4.895, 2.52, 0.06, 0.011, 0.011, 2.68, 8, matteBlack, 0.32, 1.0, true, 90, 0);
    op.ellip(-4.895, 2.52, 0.05, 0.018, 0.018, 0.018, brass, 0.24, 1.0, 0);
    op.ellip(-4.895, 2.52, 2.75, 0.018, 0.018, 0.018, brass, 0.24, 1.0, 0);
    op.pleatedCurtain("z", -4.895, 0.14, 0.56, 0.02, 2.52, 4, 0.020, linenCream);
    op.pleatedCurtain("z", -4.895, 2.24, 2.68, 0.02, 2.52, 4, 0.020, linenCream);

    // East party wall with framed Wanddurchbruch structural archway (x = +5.0, 1.60 m wide x 2.20 m tall)
    // opening directly into the merged adjoining Baunatal Twin Wing (x = +5.0..+12.2 m).
    // Positioned at z = 1.80..3.40 m (clear of Bedroom headboard/nightstands & Walk-in Shower z <= 1.65 m).
    op.box(5.0 - T, 5.0 + T, 0.0, H, -3.75, 1.80, wallPlaster, 0.86, 0.0);
    op.box(5.0 - T, 5.0 + T, 0.0, fH, 3.40, 3.75, wallPlaster, 0.86, 0.0);
    if (!cutaway) op.box(5.0 - T, 5.0 + T, 2.20, H, 1.80, 3.40, wallPlaster, 0.86, 0.0);
    // Turned Scandinavian oak Wanddurchbruch archway casing jambs, structural header lintel & brass threshold
    const archH = cutaway ? mH : 2.20;
    op.box(5.0 - T - 0.025, 5.0 + T + 0.025, 0.0, archH, 1.74, 1.82, oakWarm, 0.40, 0.20);
    op.box(5.0 - T - 0.025, 5.0 + T + 0.025, 0.0, archH, 3.38, 3.46, oakWarm, 0.40, 0.20);
    if (!cutaway) {
      op.box(5.0 - T - 0.030, 5.0 + T + 0.030, 2.18, 2.28, 1.73, 3.47, oakWarm, 0.38, 0.20);
      op.box(5.0 - T - 0.015, 5.0 + T + 0.015, 2.16, 2.20, 1.80, 3.40, oakLight, 0.36, 0.20);
    }
    op.box(4.93, 5.07, 0.0, 0.006, 1.80, 3.40, brass, 0.24, 1.0);
    // South & North outer walls + North windows (Kitchenette & Bedroom)
    op.box(-5.0, 5.0, 0.0, fH, 3.75 - T, 3.75 + T, wallPlaster, 0.86, 0.0);
    op.box(-5.0, -3.50, 0.0, H, -3.75 - T, -3.75 + T, wallPlaster, 0.86, 0.0);
    op.box(-1.70, 2.35, 0.0, H, -3.75 - T, -3.75 + T, wallPlaster, 0.86, 0.0);
    op.box(4.15, 5.00, 0.0, H, -3.75 - T, -3.75 + T, wallPlaster, 0.86, 0.0);
    for (const wx of [[-3.50, -1.70], [2.35, 4.15]]) {
      op.box(wx[0], wx[1], 0.0, 1.04, -3.75 - T, -3.75 + T, wallPlaster, 0.86, 0.0);
      op.box(wx[0], wx[1], 2.36, H, -3.75 - T, -3.75 + T, wallPlaster, 0.86, 0.0);
      op.box(wx[0] - 0.04, wx[1] + 0.04, 1.01, 1.06, -3.81, -3.62, oakLight, 0.40, 0.20);
      op.box(wx[0], wx[0] + 0.04, 1.04, 2.36, -3.78, -3.71, matteBlack, 0.36, 1.0);
      op.box(wx[1] - 0.04, wx[1], 1.04, 2.36, -3.78, -3.71, matteBlack, 0.36, 1.0);
      op.box(wx[0], wx[1], 2.32, 2.36, -3.78, -3.71, matteBlack, 0.36, 1.0);
      const midX = 0.5 * (wx[0] + wx[1]);
      op.box(midX - 0.02, midX + 0.02, 1.04, 2.36, -3.78, -3.71, matteBlack, 0.36, 1.0);
      tr.box(wx[0] + 0.04, wx[1] - 0.04, 1.06, 2.32, -3.758, -3.745, windowGlass, 0.05, 2.50);
    }
    // Bedroom North pleated floor-to-ceiling curtains (clear of wardrobe maxX=2.05 and nightstand minX=4.38)
    op.box(2.08, 4.36, 2.49, 2.515, -3.64, -3.615, matteBlack, 0.32, 1.0);
    op.ellip(2.07, 2.502, -3.628, 0.018, 0.018, 0.018, brass, 0.24, 1.0, 0);
    op.ellip(4.37, 2.502, -3.628, 0.018, 0.018, 0.018, brass, 0.24, 1.0, 0);
    op.pleatedCurtain("x", -3.62, 2.10, 2.46, 0.02, 2.50, 4, 0.026, linenCream);
    op.pleatedCurtain("x", -3.62, 4.02, 4.34, 0.02, 2.50, 4, 0.026, linenCream);
    // Kitchenette North sheer pleated cafe drapery (above counter)
    op.box(-3.54, -1.66, 2.46, 2.482, -3.65, -3.628, matteBlack, 0.32, 1.0);
    op.pleatedCurtain("x", -3.63, -3.52, -3.26, 1.06, 2.46, 3, 0.018, linenCream);
    op.pleatedCurtain("x", -3.63, -1.94, -1.68, 1.06, 2.46, 3, 0.018, linenCream);

    // Interior spine walls, bedroom/bath partition, door casings & baseboards
    op.box(0.44, 0.56, 0.0, H, -3.75, -1.90, wallPlaster, 0.86, 0.0);
    op.box(0.44, 0.56, 0.0, H, -0.65, 1.80, wallPlaster, 0.86, 0.0);
    op.box(0.44, 0.56, 0.0, fH, 2.95, 3.75, wallPlaster, 0.86, 0.0);
    op.box(0.44, 0.56, 2.18, H, -1.90, -0.65, wallPlaster, 0.86, 0.0);
    if (!cutaway) op.box(0.44, 0.56, 2.18, H, 1.80, 2.95, wallPlaster, 0.86, 0.0);
    // Bedroom / Bathroom partition wall
    op.box(0.50, 5.00, 0.0, mH, 0.19, 0.31, bathWall, 0.72, 0.0);
    // Crisp white baseboards
    op.box(-4.94, 4.94, 0.0, 0.10, -3.69, -3.665, trimWhite, 0.52, 0.0);
    op.box(-4.94, -4.915, 0.0, 0.10, -3.69, 3.69, trimWhite, 0.52, 0.0);
    op.box(4.915, 4.94, 0.0, 0.10, -3.69, 1.74, trimWhite, 0.52, 0.0);
    op.box(4.915, 4.94, 0.0, 0.10, 3.46, 3.69, trimWhite, 0.52, 0.0);
    op.box(0.415, 0.44, 0.0, 0.10, -0.65, 1.80, trimWhite, 0.52, 0.0);
    // Ceiling recessed LED downlights when full walls enabled
    if (!cutaway) {
      op.box(-5.0, 5.0, H, H + 0.04, -3.75, 3.75, [0.95, 0.94, 0.92, 1], 0.90, 0.0);
      for (const lp of [[-2.6, 1.4], [-2.6, -2.0], [2.8, -1.8], [2.4, 2.0]]) {
        op.cyl(lp[0], H - 0.015, lp[1], 0.09, 0.09, 0.015, 12, trimWhite, 0.4, 0.0);
        op.cyl(lp[0], H - 0.018, lp[1], 0.068, 0.068, 0.008, 12, warmLed, 0.2, 2.0);
      }
    }

    // -------------------------------------------------------------------------
    // B. Living & Gymnastics Studio
    // -------------------------------------------------------------------------
    // Textured woven Scandinavian jute/cream area rug under sofa + coffee table + media console
    op.box(-4.68, -1.78, 0.0, 0.012, 0.18, 2.62, rugJute, 0.94, 0.35);
    op.box(-4.64, -1.82, 0.012, 0.014, 0.22, 2.58, [0.89, 0.85, 0.78, 1], 0.94, 0.35);

    // 3-seat Scandinavian oatmeal-linen sofa along West wall (facing +X toward TV)
    for (const lx of [-4.76, -3.96]) for (const lz of [0.46, 2.34]) op.cyl(lx, 0.0, lz, 0.022, 0.028, 0.14, 8, oakWarm, 0.42, 0.20);
    op.box(-4.86, -3.86, 0.14, 0.24, 0.36, 2.44, oakWarm, 0.44, 0.20);
    op.box(-4.86, -4.56, 0.24, 0.86, 0.36, 2.44, linenOat, 0.90, 0.35);
    op.box(-4.86, -3.86, 0.24, 0.64, 0.35, 0.52, linenOat, 0.90, 0.35);
    op.box(-4.86, -3.86, 0.24, 0.64, 2.28, 2.45, linenOat, 0.90, 0.35);
    // 3 plump individual beveled seat cushions & backrest cushions
    for (let ci = 0; ci < 3; ++ci) {
      const cz0 = 0.53 + ci * 0.585, cz1 = cz0 + 0.565;
      op.beveledSlab(-4.58, -3.86, 0.24, 0.44, cz0, cz1, 0.04, linenCream, 0.90, 0.35);
      op.beveledSlab(-4.72, -4.44, 0.44, 0.84, cz0 + 0.01, cz1 - 0.01, 0.045, linenCream, 0.90, 0.35);
    }
    // Accent throw pillows & folded slate blanket
    op.ellip(-4.36, 0.58, 0.72, 0.10, 0.17, 0.19, blushPillow, 0.92, 0.35, 0.18);
    op.ellip(-4.36, 0.58, 2.08, 0.10, 0.17, 0.19, slateThrow, 0.92, 0.35, -0.18);
    op.beveledSlab(-4.40, -3.84, 0.44, 0.48, 2.04, 2.34, 0.018, slateThrow, 0.92, 0.35);

    // Scandinavian warm floor lamp beside sofa (-4.58, -0.08)
    op.cyl(-4.58, 0.0, -0.08, 0.14, 0.12, 0.025, 14, brass, 0.26, 1.0);
    op.cyl(-4.58, 0.025, -0.08, 0.012, 0.012, 1.46, 8, matteBlack, 0.34, 1.0);
    op.cyl(-4.58, 1.44, -0.08, 0.17, 0.14, 0.26, 16, warmLed, 0.65, 2.0, false);

    // Scandinavian oak coffee table (x = -3.26..-2.68, z = 0.86..1.94)
    op.beveledSlab(-3.26, -2.68, 0.37, 0.415, 0.86, 1.94, 0.016, oakLight, 0.38, 0.20);
    op.box(-3.20, -2.74, 0.16, 0.185, 0.94, 1.86, oakWarm, 0.42, 0.20);
    for (const lx of [-3.18, -2.76]) for (const lz of [0.94, 1.86]) op.cyl(lx, 0.0, lz, 0.018, 0.024, 0.375, 8, oakWarm, 0.42, 0.20);
    // Coffee-table art book stack & ceramic vessel
    op.box(-3.08, -2.84, 0.415, 0.445, 1.12, 1.44, [0.92, 0.90, 0.86, 1], 0.72, 0.0);
    op.box(-3.06, -2.86, 0.445, 0.470, 1.15, 1.41, slateThrow, 0.70, 0.0);
    op.cyl(-2.96, 0.415, 1.66, 0.042, 0.056, 0.14, 12, cerWhite, 0.30, 0.50);

    // Scandinavian Slatted Oak Media Console + 55" OLED TV facing -X directly toward Sofa
    // Positioned at x = -2.16..-1.86, z = 0.78..2.02 (2.34 m clear of Bathroom doorway!)
    for (const lx of [-2.10, -1.92]) for (const lz of [0.86, 1.94]) op.cyl(lx, 0.0, lz, 0.016, 0.022, 0.15, 8, oakDeep, 0.44, 0.20);
    op.box(-2.16, -1.86, 0.15, 0.51, 0.78, 2.02, oakWarm, 0.40, 0.20);
    op.beveledSlab(-2.17, -1.85, 0.50, 0.53, 0.77, 2.03, 0.01, oakLight, 0.36, 0.20);
    // Slatted oak acoustic doors on both sofa-facing (-X) and studio-facing (+X) sides
    for (let si = 0; si < 11; ++si) {
      const sz = 0.84 + si * 0.108;
      op.box(-2.172, -2.155, 0.18, 0.48, sz, sz + 0.036, oakDeep, 0.44, 0.20);
      op.box(-1.865, -1.848, 0.18, 0.48, sz, sz + 0.036, oakDeep, 0.44, 0.20);
    }
    // Acoustic matte-black soundbar facing -X toward sofa
    op.box(-2.15, -2.05, 0.53, 0.59, 1.04, 1.76, matteBlack, 0.48, 0.0);
    // Slim brushed-aluminum TV pedestal & 55" OLED panel facing -X toward sofa
    op.box(-2.05, -1.94, 0.53, 0.55, 1.24, 1.56, matteBlack, 0.32, 1.0);
    op.box(-2.01, -1.96, 0.55, 0.65, 1.35, 1.45, matteBlack, 0.32, 1.0);
    op.box(-2.00, -1.965, 0.63, 1.34, 0.80, 2.00, matteBlack, 0.26, 1.0); // Rear housing & bezel
    op.box(-2.008, -2.000, 0.65, 1.32, 0.82, 1.98, [0.06, 0.08, 0.11, 1.0], 0.09, 0.50); // Glossy OLED screen facing -X
    op.box(-2.011, -2.008, 0.655, 0.665, 1.36, 1.44, [0.38, 0.78, 0.96, 1.0], 0.20, 2.0); // Subtle standby bar

    // Slender Scandinavian oak desk + aluminum laptop + warm desk lamp + ergonomic chair
    op.beveledSlab(-4.88, -4.08, 0.71, 0.75, -1.74, -0.46, 0.012, oakLight, 0.38, 0.20);
    for (const lx of [-4.80, -4.16]) for (const lz of [-1.66, -0.54]) op.cyl(lx, 0.0, lz, 0.018, 0.024, 0.715, 8, oakWarm, 0.42, 0.20);
    op.box(-4.62, -4.34, 0.75, 0.768, -1.28, -0.92, stainless, 0.26, 1.0);
    op.box(-4.66, -4.62, 0.768, 1.00, -1.27, -0.93, stainless, 0.26, 1.0);
    op.box(-4.618, -4.610, 0.785, 0.985, -1.25, -0.95, [0.66, 0.84, 0.98, 1.0], 0.20, 2.0);
    // Warm architectural desk lamp
    op.cyl(-4.66, 0.75, -1.56, 0.065, 0.060, 0.018, 12, matteBlack, 0.34, 1.0);
    op.cyl(-4.66, 0.768, -1.56, 0.008, 0.008, 0.34, 8, brass, 0.26, 1.0);
    op.cyl(-4.58, 1.06, -1.52, 0.075, 0.032, 0.09, 12, warmLed, 0.45, 2.0);
    // Desk chair
    op.cyl(-3.72, 0.0, -1.10, 0.24, 0.04, 0.045, 10, matteBlack, 0.35, 1.0);
    op.cyl(-3.72, 0.045, -1.10, 0.024, 0.024, 0.39, 8, chrome, 0.20, 1.0);
    op.beveledSlab(-3.94, -3.50, 0.43, 0.49, -1.32, -0.88, 0.02, linenOat, 0.88, 0.35);
    op.beveledSlab(-3.56, -3.49, 0.49, 0.91, -1.30, -0.90, 0.02, linenOat, 0.88, 0.35);

    // Full-length oak-framed gym studio mirror & European beech ballet barre (spine wall x = 0.44)
    op.box(0.40, 0.44, 0.16, 2.18, 0.18, 1.60, oakWarm, 0.38, 0.20);
    op.box(0.390, 0.400, 0.22, 2.12, 0.24, 1.54, mirrorFace, 0.05, 1.50);
    op.box(0.24, 0.44, 1.01, 1.04, 0.32, 0.36, matteBlack, 0.30, 1.0);
    op.box(0.24, 0.44, 1.01, 1.04, 1.40, 1.44, matteBlack, 0.30, 1.0);
    op.cyl(0.235, 1.04, 0.18, 0.022, 0.022, 1.40, 10, oakLight, 0.36, 0.20, true, 90, 0);

    // Beveled stitched 3-panel dusty slate-blue folding crash mat (x = -0.85..+0.15, z = 0.95..2.75)
    const matBlue = [0.36, 0.46, 0.56, 1.0];
    const matSeam = [0.23, 0.30, 0.38, 1.0];
    const matPipe = [0.68, 0.74, 0.80, 1.0];
    op.beveledSlab(-0.85, 0.15, 0.0, 0.052, 0.95, 1.535, 0.018, matBlue, 0.54, 0.62);
    op.beveledSlab(-0.85, 0.15, 0.0, 0.052, 1.555, 2.145, 0.018, matBlue, 0.54, 0.62);
    op.beveledSlab(-0.85, 0.15, 0.0, 0.052, 2.165, 2.75, 0.018, matBlue, 0.54, 0.62);
    // Recessed hinge folds & stitched trim piping + carry handles
    op.box(-0.84, 0.14, 0.0, 0.030, 1.535, 1.555, matSeam, 0.72, 0.0);
    op.box(-0.84, 0.14, 0.0, 0.030, 2.145, 2.165, matSeam, 0.72, 0.0);
    op.box(-0.855, -0.842, 0.018, 0.032, 0.96, 2.74, matPipe, 0.65, 0.0);
    op.box(0.142, 0.155, 0.018, 0.032, 0.96, 2.74, matPipe, 0.65, 0.0);
    op.box(-0.46, -0.24, 0.015, 0.034, 2.75, 2.78, matteBlack, 0.72, 0.0);

    // Matte-black steel pull-up rack (x = -2.40..-1.20, z = 3.20)
    op.box(-2.40, -2.32, 0.0, 2.24, 3.16, 3.24, matteBlack, 0.34, 1.0);
    op.box(-1.28, -1.20, 0.0, 2.24, 3.16, 3.24, matteBlack, 0.34, 1.0);
    op.box(-2.44, -2.28, 0.0, 0.045, 2.86, 3.54, matteBlack, 0.34, 1.0);
    op.box(-1.32, -1.16, 0.0, 0.045, 2.86, 3.54, matteBlack, 0.34, 1.0);
    op.cyl(-2.36, 2.18, 3.20, 0.018, 0.018, 1.12, 10, chrome, 0.18, 1.0, true, 0, -90);

    // Single 65 cm anti-burst gym ball at (-1.32, 0.325, 1.55) - ZERO duplicates!
    op.ellip(-1.32, 0.325, 1.55, 0.325, 0.325, 0.325, [0.76, 0.56, 0.52, 1.0], 0.34, 0.50, 0.0);

    // Multi-leaf curved Monstera plant on 3-legged oak stand (-4.55, 3.25) - ZERO sphere canopy!
    op.pottedMonstera(-4.55, 0.0, 3.25, 1.05);

    // Framed Scandinavian botanical art on West wall north of window
    op.box(-4.94, -4.91, 1.32, 2.02, -0.42, 0.08, oakWarm, 0.42, 0.20);
    op.box(-4.915, -4.902, 1.37, 1.97, -0.37, 0.03, [0.95, 0.94, 0.91, 1], 0.85, 0.0);
    op.box(-4.905, -4.898, 1.48, 1.86, -0.28, -0.06, [0.74, 0.65, 0.56, 1], 0.82, 0.0);

    // -------------------------------------------------------------------------
    // C. Scandinavian Handleless Kitchenette + Upper Cabinets & Under-Cabinet LED
    // -------------------------------------------------------------------------
    // Lower handleless white cabinets with dark recessed shadow-line channel & toe kick
    op.box(-4.88, -1.44, 0.0, 0.10, -3.66, -3.02, matteBlack, 0.60, 0.0);
    op.box(-4.88, -1.44, 0.10, 0.83, -3.66, -2.96, cabWhite, 0.46, 0.0);
    op.box(-4.88, -1.44, 0.83, 0.86, -3.66, -2.99, matteBlack, 0.52, 0.0);
    // Solid honey-oak butcher-block countertop (y = 0.86..0.90)
    op.beveledSlab(-4.90, -1.42, 0.86, 0.902, -3.68, -2.93, 0.008, oakLight, 0.34, 0.20);
    // Glossy staggered subway tile backsplash along North & West kitchen walls
    op.box(-4.93, -3.50, 0.90, 1.54, -3.69, -3.665, subTile, 0.16, 0.75);
    op.box(-1.70, -1.40, 0.90, 1.54, -3.69, -3.665, subTile, 0.16, 0.75);
    op.box(-3.50, -1.70, 0.90, 1.03, -3.69, -3.665, subTile, 0.16, 0.75);
    op.box(-4.93, -4.905, 0.90, 1.54, -3.68, -2.93, subTile, 0.16, 0.75);
    // Upper handleless matte-white cabinets flanking North window + warm 2700K under-cabinet LED bar!
    op.box(-4.88, -3.54, 1.52, 2.34, -3.68, -3.32, cabWhite, 0.44, 0.0);
    op.box(-1.68, -1.36, 1.52, 2.34, -3.68, -3.32, cabWhite, 0.44, 0.0);
    op.box(-4.84, -3.58, 1.50, 1.52, -3.54, -3.48, warmLed, 0.20, 2.0); // Left under-cabinet LED bar
    op.box(-1.65, -1.39, 1.50, 1.52, -3.54, -3.48, warmLed, 0.20, 2.0); // Right under-cabinet LED bar
    // 4-zone black glass induction cooktop + stainless built-in oven below
    op.box(-4.66, -4.02, 0.902, 0.912, -3.54, -3.06, matteBlack, 0.10, 0.50);
    op.box(-4.62, -4.06, 0.20, 0.74, -2.96, -2.94, matteBlack, 0.16, 0.50);
    op.box(-4.56, -4.12, 0.67, 0.70, -2.94, -2.91, stainless, 0.22, 1.0);
    // Undermount stainless sink & tall curved gooseneck chrome faucet
    op.box(-3.66, -3.02, 0.87, 0.906, -3.52, -3.10, stainless, 0.22, 1.0);
    op.cyl(-3.34, 0.90, -3.58, 0.015, 0.013, 0.26, 10, chrome, 0.15, 1.0);
    op.box(-3.355, -3.325, 1.15, 1.175, -3.58, -3.40, chrome, 0.15, 1.0);
    op.cyl(-3.34, 1.09, -3.41, 0.011, 0.013, 0.07, 8, chrome, 0.15, 1.0);
    // Espresso machine, ceramic mug, oak cutting board & meal plate
    op.box(-2.34, -2.14, 0.902, 1.16, -3.58, -3.36, matteBlack, 0.28, 1.0);
    op.box(-2.32, -2.16, 1.06, 1.15, -3.36, -3.33, stainless, 0.20, 1.0);
    op.box(-2.90, -2.58, 0.902, 0.922, -3.52, -3.28, oakWarm, 0.44, 0.20);
    op.cyl(-2.55, 0.902, -3.14, 0.115, 0.138, 0.022, 16, cerWhite, 0.20, 0.50);
    op.ellip(-2.59, 0.93, -3.16, 0.055, 0.018, 0.045, [0.24, 0.56, 0.28, 1], 0.72, 0.0, 0.2);
    op.ellip(-2.49, 0.93, -3.12, 0.048, 0.016, 0.038, [0.84, 0.50, 0.34, 1], 0.64, 0.0, -0.3);
    // Brushed-stainless tall refrigerator
    op.box(-1.26, -0.42, 0.0, 1.98, -3.66, -2.90, stainless, 0.26, 1.0);
    op.box(-1.25, -0.43, 0.66, 0.68, -2.905, -2.89, matteBlack, 0.40, 0.0);
    op.box(-1.21, -1.18, 0.88, 1.48, -2.90, -2.86, chrome, 0.16, 1.0);
    op.box(-1.21, -1.18, 0.24, 0.58, -2.90, -2.86, chrome, 0.16, 1.0);

    // -------------------------------------------------------------------------
    // D. Scandinavian Bedroom (Queen Bed, Twin Nightstands + Warm Lamps, Wardrobe)
    // -------------------------------------------------------------------------
    // Woven cream bedroom area rug
    op.box(2.15, 4.86, 0.0, 0.012, -3.18, -0.92, rugJute, 0.94, 0.35);
    // Fluted honey-oak queen bed (2.0 x 1.6 m, x = 2.86..4.88, z = -2.85..-1.25)
    for (const lx of [2.94, 4.78]) for (const lz of [-2.78, -1.32]) op.cyl(lx, 0.0, lz, 0.024, 0.028, 0.12, 8, oakDeep, 0.44, 0.20);
    op.box(2.86, 4.86, 0.12, 0.34, -2.85, -1.25, oakWarm, 0.42, 0.20);
    op.box(4.76, 4.88, 0.12, 1.18, -2.88, -1.22, oakWarm, 0.42, 0.20);
    for (let hi = 0; hi < 12; ++hi) {
      const hz = -2.82 + hi * 0.135;
      op.box(4.745, 4.762, 0.48, 1.14, hz, hz + 0.055, oakLight, 0.38, 0.20);
    }
    // Plump mattress, crisp white duvet with folded cuff, slate foot throw & layered pillows
    op.beveledSlab(2.90, 4.76, 0.34, 0.52, -2.81, -1.29, 0.03, duvetWhite, 0.90, 0.35);
    op.beveledSlab(2.86, 4.18, 0.47, 0.58, -2.84, -1.26, 0.045, duvetWhite, 0.90, 0.35);
    op.beveledSlab(4.12, 4.30, 0.48, 0.585, -2.84, -1.26, 0.035, linenCream, 0.90, 0.35);
    op.beveledSlab(2.85, 3.36, 0.50, 0.60, -2.85, -1.25, 0.03, slateThrow, 0.92, 0.35);
    op.ellip(4.52, 0.61, -2.44, 0.20, 0.10, 0.31, duvetWhite, 0.90, 0.35, 0.0);
    op.ellip(4.52, 0.61, -1.66, 0.20, 0.10, 0.31, duvetWhite, 0.90, 0.35, 0.0);
    op.ellip(4.32, 0.60, -2.42, 0.11, 0.13, 0.20, blushPillow, 0.92, 0.35, 0.10);
    op.ellip(4.32, 0.60, -1.68, 0.11, 0.13, 0.20, slateThrow, 0.92, 0.35, -0.10);

    // Twin oak nightstands (North & South of bed) with warm glowing 2700K ceramic bedside lamps
    for (const nzc of [-3.19, -0.91]) {
      const z0 = nzc - 0.25, z1 = nzc + 0.25;
      for (const lx of [4.44, 4.80]) for (const lz of [z0 + 0.05, z1 - 0.05]) op.cyl(lx, 0.0, lz, 0.014, 0.018, 0.16, 8, oakDeep, 0.44, 0.20);
      op.box(4.38, 4.86, 0.16, 0.48, z0, z1, oakWarm, 0.40, 0.20);
      op.beveledSlab(4.37, 4.87, 0.48, 0.505, z0 - 0.01, z1 + 0.01, 0.008, oakLight, 0.38, 0.20);
      op.box(4.37, 4.382, 0.28, 0.44, z0 + 0.03, z1 - 0.03, oakLight, 0.40, 0.20);
      op.box(4.355, 4.372, 0.35, 0.37, nzc - 0.06, nzc + 0.06, brass, 0.24, 1.0);
      // Warm glowing 2700K bedside lamp (ceramic base + brass neck + glowing pleated shade)
      op.cyl(4.62, 0.505, nzc, 0.070, 0.048, 0.17, 12, cerWhite, 0.42, 0.50);
      op.cyl(4.62, 0.675, nzc, 0.010, 0.010, 0.05, 8, brass, 0.24, 1.0);
      op.cyl(4.62, 0.69, nzc, 0.125, 0.105, 0.21, 16, warmLed, 0.60, 2.0, false);
    }

    // Open Scandinavian oak wardrobe with brass handles + woven hamper
    op.box(0.68, 2.05, 0.0, 2.26, -3.66, -2.98, oakLight, 0.42, 0.20);
    op.box(1.35, 1.37, 0.08, 2.20, -2.985, -2.97, oakDeep, 0.50, 0.20);
    op.box(1.30, 1.32, 0.92, 1.34, -2.98, -2.95, brass, 0.22, 1.0);
    op.box(1.40, 1.42, 0.92, 1.34, -2.98, -2.95, brass, 0.22, 1.0);
    op.cyl(1.08, 0.0, -0.22, 0.20, 0.23, 0.54, 14, rugJute, 0.90, 0.35);
    op.ring(1.08, 0.52, -0.22, 0.235, 0.235, 0.20, 0.20, 0.03, 14, oakWarm, 0.42, 0.20);
    // Framed Nordic artwork above headboard on East wall
    op.box(4.91, 4.94, 1.34, 2.04, -2.42, -1.68, oakWarm, 0.42, 0.20);
    op.box(4.902, 4.912, 1.39, 1.99, -2.37, -1.73, [0.95, 0.94, 0.91, 1], 0.85, 0.0);
    op.box(4.896, 4.904, 1.50, 1.88, -2.26, -1.84, [0.56, 0.64, 0.66, 1], 0.82, 0.0);

    // -------------------------------------------------------------------------
    // E. Scandinavian Spa Bathroom (Floating Vanity, Backlit Mirror, Toilet/Bidet, Frameless Shower)
    // -------------------------------------------------------------------------
    // Floating fluted oak vanity cabinet (x = 0.75..1.75, z = 0.34..0.86)
    op.box(0.75, 1.75, 0.22, 0.80, 0.34, 0.86, oakWarm, 0.40, 0.20);
    for (let vi = 0; vi < 10; ++vi) {
      const vx = 0.79 + vi * 0.095;
      op.box(vx, vx + 0.035, 0.25, 0.77, 0.855, 0.872, oakLight, 0.38, 0.20);
    }
    op.beveledSlab(0.73, 1.77, 0.80, 0.85, 0.32, 0.88, 0.008, limestone, 0.24, 0.50);
    // Sculpted oval white porcelain vessel basin + curved chrome gooseneck faucet + accessories
    op.ring(1.16, 0.85, 0.58, 0.25, 0.19, 0.20, 0.14, 0.095, 18, cerWhite, 0.14, 0.50);
    op.cyl(1.16, 0.85, 0.58, 0.21, 0.21, 0.018, 16, cerWhite, 0.16, 0.50);
    op.cyl(1.16, 0.85, 0.39, 0.014, 0.012, 0.22, 8, chrome, 0.14, 1.0);
    op.box(1.148, 1.172, 1.05, 1.072, 0.39, 0.52, chrome, 0.14, 1.0);
    op.cyl(1.58, 0.85, 0.56, 0.032, 0.036, 0.095, 10, [0.76, 0.86, 0.88, 1], 0.24, 0.50);
    op.cyl(1.59, 0.89, 0.56, 0.006, 0.006, 0.14, 6, [0.22, 0.76, 0.68, 1], 0.35, 0.0);
    op.cyl(0.86, 0.85, 0.52, 0.030, 0.026, 0.12, 10, cerWhite, 0.26, 0.50);

    // Backlit Bathroom Silvered Mirror with warm 2700K LED halo (visible in both cutaway & full mode!)
    const mirY0 = cutaway ? 0.96 : 1.02;
    const mirY1 = cutaway ? 1.40 : 1.86;
    op.box(0.77, 1.73, mirY0 - 0.025, mirY1 + 0.025, 0.312, 0.330, warmLed, 0.20, 2.0); // Warm 2700K backlit halo
    op.box(0.80, 1.70, mirY0, mirY1, 0.330, 0.348, brass, 0.24, 1.0);                  // Slim brushed-brass frame
    op.box(0.815, 1.685, mirY0 + 0.015, mirY1 - 0.015, 0.348, 0.356, mirrorFace, 0.05, 1.50); // Bright silvered glass

    // Contoured porcelain toilet, cistern, dual flush plate, TP roll & handheld chrome bidet
    op.box(2.26, 2.70, 0.42, 0.85, 0.34, 0.54, cerWhite, 0.16, 0.50);
    op.box(2.41, 2.55, 0.85, 0.865, 0.41, 0.47, chrome, 0.15, 1.0);
    op.box(2.32, 2.64, 0.44, 0.80, 0.55, 0.575, [0.98, 0.98, 0.99, 1], 0.20, 0.50);
    op.cyl(2.48, 0.0, 0.70, 0.14, 0.17, 0.30, 16, cerWhite, 0.16, 0.50);
    op.ring(2.48, 0.22, 0.74, 0.195, 0.235, 0.145, 0.180, 0.20, 18, cerWhite, 0.14, 0.50);
    op.ring(2.48, 0.42, 0.74, 0.188, 0.228, 0.132, 0.168, 0.022, 18, [0.98, 0.98, 0.99, 1], 0.20, 0.50);
    op.box(2.90, 2.98, 0.58, 0.66, 0.32, 0.38, chrome, 0.15, 1.0);
    op.cyl(2.94, 0.48, 0.40, 0.014, 0.018, 0.16, 8, chrome, 0.15, 1.0, true, 16, 0);
    op.cyl(2.94, 0.26, 0.40, 0.008, 0.008, 0.24, 6, stainless, 0.25, 1.0);

    // Heated chrome ladder towel rail & plush terracotta/sand bath towels + woven bath mat
    op.box(0.56, 0.61, 0.76, 1.56, 0.98, 1.005, chrome, 0.16, 1.0);
    op.box(0.56, 0.61, 0.76, 1.56, 1.48, 1.505, chrome, 0.16, 1.0);
    for (const ty of [0.84, 1.02, 1.20, 1.38, 1.50]) op.box(0.57, 0.60, ty, ty + 0.022, 0.98, 1.50, chrome, 0.16, 1.0);
    op.beveledSlab(0.58, 0.645, 0.88, 1.42, 1.03, 1.45, 0.014, blushPillow, 0.92, 0.35);
    op.beveledSlab(0.86, 1.66, 0.0, 0.018, 0.96, 1.44, 0.008, linenCream, 0.94, 0.35);

    // Walk-in Spa Shower: Glossy subway tile splash walls, honed tray, linear drain, chrome rain head & CLEAN frameless glass!
    op.box(3.68, 4.90, 0.0, 0.042, 0.32, 1.64, limestone, 0.22, 0.50);
    op.box(3.66, 3.72, 0.0, 0.062, 0.32, 1.64, limestone, 0.22, 0.50);
    op.box(4.28, 4.90, 0.0, 0.062, 1.59, 1.65, limestone, 0.22, 0.50);
    // Subway tile splash liners on shower East & North walls
    op.box(4.892, 4.912, 0.04, H - 0.12, 0.32, 1.64, subTile, 0.16, 0.75);
    op.box(3.68, 4.912, 0.04, mH, 0.312, 0.335, subTile, 0.16, 0.75);
    // Linear stainless slot drain + chrome thermostatic mixer + riser + rain showerhead
    op.box(4.74, 4.82, 0.042, 0.048, 0.48, 1.48, stainless, 0.22, 1.0);
    op.cyl(4.85, 1.04, 0.98, 0.014, 0.014, 1.18, 8, chrome, 0.14, 1.0);
    op.box(4.82, 4.89, 1.02, 1.07, 0.86, 1.10, chrome, 0.14, 1.0);
    op.box(4.28, 4.86, 2.21, 2.235, 0.968, 0.992, chrome, 0.14, 1.0);
    op.cyl(4.28, 2.16, 0.98, 0.145, 0.125, 0.042, 16, chrome, 0.14, 1.0);
    // Discrete chrome frameless glass U-clamps & overhead stabilizer bar (ZERO clunky dark box frame!)
    for (const cy of [0.32, 1.88]) {
      op.box(3.67, 3.72, cy, cy + 0.05, 0.32, 0.36, chrome, 0.16, 1.0);
      op.box(4.86, 4.90, cy, cy + 0.05, 1.59, 1.65, chrome, 0.16, 1.0);
    }
    op.box(3.685, 4.89, 2.14, 2.165, 1.61, 1.63, chrome, 0.16, 1.0);

    // Clean single-sheet 8 mm semi-transparent frameless tempered shower glass (in tr ONLY!)
    tr.box(3.694, 3.704, 0.062, 2.15, 0.34, 1.61, showerGlass, 0.06, 2.50);
    tr.box(4.30, 4.88, 0.062, 2.15, 1.615, 1.625, showerGlass, 0.06, 2.50);

    // -------------------------------------------------------------------------
    // E2. Adjoining Twin Baunatal Apartment Wing (x = +5.0..+12.2, z = -3.75..+3.75)
    //     Sunlit Study & Medical-Archive Workshop (7.2 m x 4.5 m), European Lichthof
    //     Courtyard Setback (2.6 m x 3.0 m open sky), and Twin Adjoining Suite (4.6 m x 3.0 m)
    // -------------------------------------------------------------------------
    // Twin Wing honey-oak parquet floor slabs (Study/Workshop + Twin North Suite; Lichthof stays open!)
    op.box(5.00, 12.20, -0.04, 0.0, -0.75, 3.75, [0.75, 0.58, 0.37, 1], 0.34, 0.0);
    op.box(7.60, 12.20, -0.04, 0.0, -3.75, -0.75, [0.75, 0.58, 0.37, 1], 0.34, 0.0);
    // Twin Wing East exterior wall (x = 12.2) with large daylight window (z = 0.65..2.75, y = 0.96..2.42)
    op.box(12.20 - T, 12.20 + T, 0.0, H, -3.75, 0.65, wallPlaster, 0.86, 0.0);
    op.box(12.20 - T, 12.20 + T, 0.0, H, 2.75, 3.75, wallPlaster, 0.86, 0.0);
    op.box(12.20 - T, 12.20 + T, 0.0, 0.96, 0.65, 2.75, wallPlaster, 0.86, 0.0);
    op.box(12.20 - T, 12.20 + T, 2.42, H, 0.65, 2.75, wallPlaster, 0.86, 0.0);
    op.box(12.10, 12.26, 0.93, 0.98, 0.61, 2.79, oakLight, 0.40, 0.20);
    op.box(12.16, 12.23, 0.96, 2.42, 0.65, 0.69, matteBlack, 0.36, 1.0);
    op.box(12.16, 12.23, 0.96, 2.42, 2.71, 2.75, matteBlack, 0.36, 1.0);
    op.box(12.16, 12.23, 2.38, 2.42, 0.65, 2.75, matteBlack, 0.36, 1.0);
    op.box(12.16, 12.23, 0.96, 2.42, 1.68, 1.72, matteBlack, 0.36, 1.0);
    tr.box(12.212, 12.225, 0.98, 2.38, 0.69, 2.71, windowGlass, 0.05, 2.50);
    op.pleatedCurtain("z", 12.08, 0.32, 0.70, 0.02, 2.50, 3, 0.018, linenCream);
    op.pleatedCurtain("z", 12.08, 2.70, 3.08, 0.02, 2.50, 3, 0.018, linenCream);

    // Twin Wing South exterior wall (z = +3.75) with Study daylight window (x = 7.20..9.80)
    if (cutaway) {
      op.box(5.00, 12.20, 0.0, fH, 3.75 - T, 3.75 + T, wallPlaster, 0.86, 0.0);
    } else {
      op.box(5.00, 7.20, 0.0, H, 3.75 - T, 3.75 + T, wallPlaster, 0.86, 0.0);
      op.box(9.80, 12.20, 0.0, H, 3.75 - T, 3.75 + T, wallPlaster, 0.86, 0.0);
      op.box(7.20, 9.80, 0.0, 0.96, 3.75 - T, 3.75 + T, wallPlaster, 0.86, 0.0);
      op.box(7.20, 9.80, 2.42, H, 3.75 - T, 3.75 + T, wallPlaster, 0.86, 0.0);
      op.box(7.16, 9.84, 0.93, 0.98, 3.63, 3.81, oakLight, 0.40, 0.20);
      op.box(7.20, 7.24, 0.96, 2.42, 3.71, 3.78, matteBlack, 0.36, 1.0);
      op.box(9.76, 9.80, 0.96, 2.42, 3.71, 3.78, matteBlack, 0.36, 1.0);
      op.box(7.20, 9.80, 2.38, 2.42, 3.71, 3.78, matteBlack, 0.36, 1.0);
      op.box(8.48, 8.52, 0.96, 2.42, 3.71, 3.78, matteBlack, 0.36, 1.0);
      tr.box(7.24, 9.76, 0.98, 2.38, 3.745, 3.758, windowGlass, 0.05, 2.50);
    }

    // Twin Study North wall facing European Lichthof courtyard (x = 5.0..7.6, z = -0.75) with daylight window
    op.box(5.00, 5.45, 0.0, H, -0.75 - T, -0.75 + T, wallPlaster, 0.86, 0.0);
    op.box(7.15, 7.60, 0.0, H, -0.75 - T, -0.75 + T, wallPlaster, 0.86, 0.0);
    op.box(5.45, 7.15, 0.0, 0.96, -0.75 - T, -0.75 + T, wallPlaster, 0.86, 0.0);
    op.box(5.45, 7.15, 2.40, H, -0.75 - T, -0.75 + T, wallPlaster, 0.86, 0.0);
    op.box(5.41, 7.19, 0.93, 0.98, -0.81, -0.62, oakLight, 0.40, 0.20);
    op.box(5.45, 5.49, 0.96, 2.40, -0.78, -0.71, matteBlack, 0.36, 1.0);
    op.box(7.11, 7.15, 0.96, 2.40, -0.78, -0.71, matteBlack, 0.36, 1.0);
    op.box(5.45, 7.15, 2.36, 2.40, -0.78, -0.71, matteBlack, 0.36, 1.0);
    op.box(6.28, 6.32, 0.96, 2.40, -0.78, -0.71, matteBlack, 0.36, 1.0);
    tr.box(5.49, 7.11, 0.98, 2.36, -0.758, -0.745, windowGlass, 0.05, 2.50);

    // Twin Study / Twin Suite interior partition (z = -0.75, x = 7.60..12.20) with 0.95 m doorway (x = 7.90..8.85)
    op.box(7.60, 7.90, 0.0, mH, -0.75 - T, -0.75 + T, wallPlaster, 0.86, 0.0);
    op.box(8.85, 12.20, 0.0, mH, -0.75 - T, -0.75 + T, wallPlaster, 0.86, 0.0);
    if (!cutaway) op.box(7.90, 8.85, 2.14, H, -0.75 - T, -0.75 + T, wallPlaster, 0.86, 0.0);
    op.box(7.86, 7.91, 0.0, cutaway ? mH : 2.16, -0.83, -0.67, oakWarm, 0.40, 0.20);
    op.box(8.84, 8.89, 0.0, cutaway ? mH : 2.16, -0.83, -0.67, oakWarm, 0.40, 0.20);
    if (!cutaway) op.box(7.86, 8.89, 2.13, 2.19, -0.83, -0.67, oakWarm, 0.40, 0.20);
    op.box(7.90, 8.85, 0.0, 0.005, -0.78, -0.72, brass, 0.24, 1.0);

    // Twin Suite West wall facing Lichthof (x = 7.60, z = -3.75..-0.75) + daylight Lichthof window
    op.box(7.60 - T, 7.60 + T, 0.0, H, -3.75, -2.95, wallPlaster, 0.86, 0.0);
    op.box(7.60 - T, 7.60 + T, 0.0, H, -1.55, -0.75, wallPlaster, 0.86, 0.0);
    op.box(7.60 - T, 7.60 + T, 0.0, 0.98, -2.95, -1.55, wallPlaster, 0.86, 0.0);
    op.box(7.60 - T, 7.60 + T, 2.38, H, -2.95, -1.55, wallPlaster, 0.86, 0.0);
    op.box(7.54, 7.70, 0.95, 1.00, -2.99, -1.51, oakLight, 0.40, 0.20);
    op.box(7.57, 7.64, 0.98, 2.38, -2.95, -2.91, matteBlack, 0.36, 1.0);
    op.box(7.57, 7.64, 0.98, 2.38, -1.59, -1.55, matteBlack, 0.36, 1.0);
    op.box(7.57, 7.64, 2.34, 2.38, -2.95, -1.55, matteBlack, 0.36, 1.0);
    tr.box(7.588, 7.600, 1.00, 2.34, -2.91, -1.59, windowGlass, 0.05, 2.50);

    // Twin Suite North exterior wall (z = -3.75, x = 7.60..12.20) with North courtyard window (x = 9.00..10.80)
    op.box(7.60, 9.00, 0.0, H, -3.75 - T, -3.75 + T, wallPlaster, 0.86, 0.0);
    op.box(10.80, 12.20, 0.0, H, -3.75 - T, -3.75 + T, wallPlaster, 0.86, 0.0);
    op.box(9.00, 10.80, 0.0, 1.04, -3.75 - T, -3.75 + T, wallPlaster, 0.86, 0.0);
    op.box(9.00, 10.80, 2.36, H, -3.75 - T, -3.75 + T, wallPlaster, 0.86, 0.0);
    op.box(8.96, 10.84, 1.01, 1.06, -3.81, -3.62, oakLight, 0.40, 0.20);
    op.box(9.00, 9.04, 1.04, 2.36, -3.78, -3.71, matteBlack, 0.36, 1.0);
    op.box(10.76, 10.80, 1.04, 2.36, -3.78, -3.71, matteBlack, 0.36, 1.0);
    op.box(9.00, 10.80, 2.32, 2.36, -3.78, -3.71, matteBlack, 0.36, 1.0);
    op.box(9.88, 9.92, 1.04, 2.36, -3.78, -3.71, matteBlack, 0.36, 1.0);
    tr.box(9.04, 10.76, 1.06, 2.32, -3.758, -3.745, windowGlass, 0.05, 2.50);
    op.pleatedCurtain("x", -3.62, 8.76, 9.10, 0.02, 2.50, 3, 0.022, linenCream);
    op.pleatedCurtain("x", -3.62, 10.70, 11.04, 0.02, 2.50, 3, 0.022, linenCream);

    // Twin Wing baseboards & ceiling with recessed LED downlights (Lichthof stays open to sky!)
    op.box(5.06, 5.085, 0.0, 0.10, -0.69, 1.74, trimWhite, 0.52, 0.0);
    op.box(12.115, 12.14, 0.0, 0.10, -3.69, 3.69, trimWhite, 0.52, 0.0);
    op.box(7.66, 12.14, 0.0, 0.10, -3.69, -3.665, trimWhite, 0.52, 0.0);
    if (!cutaway) {
      op.box(5.00, 12.20, H, H + 0.04, -0.75, 3.75, [0.95, 0.94, 0.92, 1], 0.90, 0.0);
      op.box(7.60, 12.20, H, H + 0.04, -3.75, -0.75, [0.95, 0.94, 0.92, 1], 0.90, 0.0);
      for (const lp of [[6.80, 1.60], [10.10, 1.60], [9.80, -2.20]]) {
        op.cyl(lp[0], H - 0.015, lp[1], 0.09, 0.09, 0.015, 12, trimWhite, 0.4, 0.0);
        op.cyl(lp[0], H - 0.018, lp[1], 0.068, 0.068, 0.008, 12, warmLed, 0.2, 2.0);
      }
    }

    // Twin Study/Workshop Furnishings: Woven Rug, Oak Workbench/Desk, Bookshelves, Reading Chair & Lamp
    op.box(6.25, 10.25, 0.0, 0.012, 0.55, 3.05, rugJute, 0.94, 0.35);
    // Solid Scandinavian oak medical-archive workbench / study desk (x = 7.40..9.60, z = 1.55..2.35)
    op.beveledSlab(7.40, 9.60, 0.72, 0.76, 1.55, 2.35, 0.012, oakLight, 0.38, 0.20);
    op.box(7.52, 9.48, 0.65, 0.72, 1.63, 2.27, oakWarm, 0.42, 0.20);
    for (const lx of [7.52, 9.48]) for (const lz of [1.63, 2.27]) {
      op.cyl(lx, 0.0, lz, 0.020, 0.026, 0.725, 8, oakWarm, 0.42, 0.20);
    }
    // Workstation monitor, archival anatomical folios & warm 2700K brass architect desk lamp
    op.box(7.76, 8.24, 0.76, 0.78, 1.72, 1.98, matteBlack, 0.30, 1.0);
    op.box(7.96, 8.04, 0.78, 0.94, 1.78, 1.84, stainless, 0.24, 1.0);
    op.box(7.66, 8.34, 0.92, 1.32, 1.77, 1.81, matteBlack, 0.26, 1.0);
    op.box(7.68, 8.32, 0.94, 1.30, 1.81, 1.816, [0.70, 0.84, 0.96, 1.0], 0.16, 2.0);
    op.box(8.84, 9.26, 0.76, 0.79, 1.74, 2.08, [0.92, 0.90, 0.86, 1], 0.74, 0.0);
    op.box(8.87, 9.23, 0.79, 0.82, 1.77, 2.05, slateThrow, 0.70, 0.0);
    op.cyl(8.56, 0.76, 1.72, 0.072, 0.064, 0.020, 12, matteBlack, 0.34, 1.0);
    op.cyl(8.56, 0.78, 1.72, 0.009, 0.009, 0.40, 8, brass, 0.24, 1.0);
    op.cyl(8.56, 1.14, 1.80, 0.088, 0.040, 0.11, 12, warmLed, 0.45, 2.0);
    // Ergonomic studio desk chair facing workbench
    op.cyl(8.50, 0.0, 2.74, 0.24, 0.04, 0.045, 10, matteBlack, 0.35, 1.0);
    op.cyl(8.50, 0.045, 2.74, 0.024, 0.024, 0.39, 8, chrome, 0.20, 1.0);
    op.beveledSlab(8.26, 8.74, 0.43, 0.49, 2.52, 2.96, 0.02, linenOat, 0.88, 0.35);
    op.beveledSlab(8.28, 8.72, 0.49, 0.92, 2.89, 2.96, 0.02, linenOat, 0.88, 0.35);

    // Full-height Scandinavian oak medical-archive bookshelves along Twin Study North wall (x = 9.40..11.75)
    op.box(9.40, 11.75, 0.0, 2.24, -0.66, -0.62, oakDeep, 0.46, 0.20);
    for (const sx of [9.40, 10.18, 10.96, 11.71]) {
      op.box(sx, sx + 0.04, 0.0, 2.24, -0.64, -0.24, oakWarm, 0.40, 0.20);
    }
    const bookPal = [[0.78, 0.72, 0.64, 1], [0.44, 0.52, 0.60, 1], [0.76, 0.58, 0.48, 1], [0.88, 0.86, 0.82, 1]];
    for (let sh = 0; sh < 6; ++sh) {
      const sy = 0.06 + sh * 0.42;
      op.box(9.42, 11.73, sy, sy + 0.032, -0.64, -0.24, oakLight, 0.38, 0.20);
      if (sh < 5) {
        for (let bi = 0; bi < 6; ++bi) {
          const bx0 = 9.50 + bi * 0.35;
          const bh = 0.22 + ((sh * 3 + bi) % 3) * 0.045;
          op.box(bx0, bx0 + 0.26, sy + 0.032, sy + 0.032 + bh, -0.58, -0.32, bookPal[(sh + bi) % 4], 0.74, 0.0);
        }
      }
    }

    // Sunlit reading armchair, side table, warm brass floor lamp & potted Monstera in Twin Study East corner
    for (const lx of [10.68, 11.42]) for (const lz of [2.56, 3.24]) {
      op.cyl(lx, 0.0, lz, 0.018, 0.024, 0.16, 8, oakWarm, 0.42, 0.20);
    }
    op.box(10.62, 11.48, 0.16, 0.26, 2.50, 3.30, oakWarm, 0.42, 0.20);
    op.beveledSlab(10.66, 11.44, 0.26, 0.46, 2.54, 3.26, 0.04, linenCream, 0.90, 0.35);
    op.beveledSlab(11.18, 11.48, 0.46, 0.88, 2.54, 3.26, 0.045, linenOat, 0.90, 0.35);
    op.ellip(11.06, 0.58, 2.88, 0.10, 0.15, 0.19, blushPillow, 0.92, 0.35, 0.20);
    op.cyl(11.35, 0.0, 3.48, 0.13, 0.11, 0.025, 12, brass, 0.26, 1.0);
    op.cyl(11.35, 0.025, 3.48, 0.012, 0.012, 1.48, 8, matteBlack, 0.34, 1.0);
    op.cyl(11.35, 1.46, 3.48, 0.16, 0.13, 0.25, 14, warmLed, 0.65, 2.0, false);
    op.pottedMonstera(11.48, 0.0, 0.28, 0.95);

    // Twin Adjoining North Suite (x = 7.60..12.20, z = -3.75..-0.75): Oak Daybed, Rug & Warm Side Lamp
    op.box(8.35, 11.75, 0.0, 0.012, -3.28, -1.22, rugJute, 0.94, 0.35);
    op.box(10.65, 11.96, 0.12, 0.34, -3.38, -1.46, oakWarm, 0.42, 0.20);
    op.beveledSlab(10.69, 11.92, 0.34, 0.52, -3.34, -1.50, 0.035, duvetWhite, 0.90, 0.35);
    op.beveledSlab(10.69, 11.32, 0.50, 0.57, -3.34, -1.50, 0.025, slateThrow, 0.92, 0.35);
    op.ellip(11.68, 0.60, -2.42, 0.18, 0.10, 0.34, linenCream, 0.90, 0.35, 0.0);
    op.box(8.20, 8.95, 0.18, 0.52, -3.56, -3.02, oakWarm, 0.40, 0.20);
    op.cyl(8.58, 0.52, -3.28, 0.068, 0.048, 0.17, 12, cerWhite, 0.42, 0.50);
    op.cyl(8.58, 0.69, -3.28, 0.12, 0.10, 0.20, 14, warmLed, 0.60, 2.0, false);

    // -------------------------------------------------------------------------
    // F. Sunlit Scandinavian West Balcony, European Lichthof, Birch Trees & Courtyard Vistas
    // -------------------------------------------------------------------------
    const slabStone  = [0.80, 0.78, 0.74, 1.0];
    const terraClay  = [0.74, 0.41, 0.27, 1.0];
    const terraDeep  = [0.62, 0.32, 0.20, 1.0];
    const soilDark   = [0.24, 0.17, 0.12, 1.0];
    const courtCream = [0.92, 0.87, 0.78, 1.0];
    const courtSage  = [0.84, 0.86, 0.80, 1.0];
    const courtTrim  = [0.95, 0.93, 0.88, 1.0];
    const roofClay   = [0.55, 0.35, 0.27, 1.0];
    const roofSlate  = [0.38, 0.41, 0.45, 1.0];
    const winSkyPane = [0.65, 0.78, 0.89, 1.0];
    const lawnGreen  = [0.36, 0.50, 0.25, 1.0];
    const skyBase    = [0.78, 0.88, 0.96, 1.0];

    // 1. West Scandinavian Cantilevered Balcony (x = -6.72..-5.06, z = -0.10..+2.90)
    op.box(-6.74, -5.06, -0.14, -0.02, -0.12, 2.92, slabStone, 0.68, 0.86);
    op.box(-6.76, -6.72, -0.15, 0.02, -0.13, 2.93, matteBlack, 0.36, 1.0);
    // 10 warm slatted oak deck planks with crisp architectural shadow gaps
    for (let pi = 0; pi < 10; ++pi) {
      const px0 = -6.68 + pi * 0.160;
      const pCol = (pi % 2 === 0) ? oakLight : oakWarm;
      op.box(px0, px0 + 0.136, -0.02, 0.014, -0.06, 2.86, pCol, 0.44, 0.20);
    }
    // Slim matte-black steel balcony railing (top/bottom rails, corner/mid posts & vertical pickets)
    op.box(-6.67, -6.62, 1.02, 1.056, -0.08, 2.88, matteBlack, 0.32, 1.0);
    op.box(-6.66, -6.63, 0.09, 0.116, -0.08, 2.88, matteBlack, 0.34, 1.0);
    op.box(-6.67, -5.06, 1.02, 1.056, -0.08, -0.04, matteBlack, 0.32, 1.0);
    op.box(-6.67, -5.06, 0.09, 0.116, -0.075, -0.045, matteBlack, 0.34, 1.0);
    op.box(-6.67, -5.06, 1.02, 1.056, 2.84, 2.88, matteBlack, 0.32, 1.0);
    op.box(-6.67, -5.06, 0.09, 0.116, 2.845, 2.875, matteBlack, 0.34, 1.0);
    for (const [px, pz] of [[-6.645, -0.06], [-6.645, 0.92], [-6.645, 1.90], [-6.645, 2.86], [-5.10, -0.06], [-5.10, 2.86]]) {
      op.box(px - 0.020, px + 0.020, 0.014, 1.04, pz - 0.020, pz + 0.020, matteBlack, 0.34, 1.0);
    }
    for (let bi = 0; bi < 15; ++bi) {
      const bz = 0.12 + bi * 0.183;
      if (Math.abs(bz - 0.92) < 0.06 || Math.abs(bz - 1.90) < 0.06) continue;
      op.box(-6.652, -6.638, 0.11, 1.02, bz - 0.007, bz + 0.007, matteBlack, 0.36, 1.0);
    }
    for (let si = 0; si < 5; ++si) {
      const sx = -6.40 + si * 0.28;
      op.box(sx - 0.007, sx + 0.007, 0.11, 1.02, -0.067, -0.053, matteBlack, 0.36, 1.0);
      op.box(sx - 0.007, sx + 0.007, 0.11, 1.02, 2.853, 2.867, matteBlack, 0.36, 1.0);
    }

    // Terracotta herb planter trough + flanking ceramic herb pots + arching sunlit green fronds
    op.box(-6.44, -6.04, 0.014, 0.42, 1.56, 2.48, terraClay, 0.72, 0.86);
    op.box(-6.47, -6.01, 0.40, 0.455, 1.53, 2.51, terraDeep, 0.70, 0.86);
    op.box(-6.41, -6.07, 0.41, 0.44, 1.59, 2.45, soilDark, 0.92, 0.0);
    op.cyl(-6.22, 0.014, 1.24, 0.11, 0.145, 0.28, 10, terraClay, 0.70, 0.86);
    op.cyl(-6.22, 0.275, 1.24, 0.125, 0.125, 0.02, 8, soilDark, 0.92, 0.0);
    const herbPal = [[0.24, 0.50, 0.21, 1], [0.34, 0.58, 0.24, 1], [0.19, 0.44, 0.18, 1], [0.42, 0.64, 0.27, 1]];
    const troughFronds = [
      [-6.26, 1.72, 0.2, 0.42, 0.52, 0.13, 0], [-6.20, 1.84, 1.4, 0.46, 0.58, 0.14, 1],
      [-6.28, 1.98, 2.7, 0.44, 0.55, 0.13, 2], [-6.18, 2.12, 0.8, 0.48, 0.62, 0.14, 3],
      [-6.26, 2.26, 3.8, 0.45, 0.56, 0.13, 0], [-6.20, 2.38, 5.2, 0.40, 0.48, 0.12, 1],
      [-6.24, 1.66, 4.4, 0.38, 0.46, 0.12, 3], [-6.24, 2.04, 5.6, 0.50, 0.66, 0.15, 1],
      [-6.16, 1.90, 2.1, 0.36, 0.44, 0.11, 2], [-6.30, 2.18, 4.9, 0.42, 0.50, 0.12, 3],
    ];
    for (const [fx, fz, fyaw, flen, fh, fwid, ci] of troughFronds) {
      op.herbFrond(fx, 0.43, fz, fyaw, flen, fh, fwid, herbPal[ci]);
    }
    for (let hi = 0; hi < 5; ++hi) {
      op.herbFrond(-6.22, 0.29, 1.24, hi * 1.25 + 0.3, 0.26, 0.34, 0.09, herbPal[hi % 4]);
    }
    // Minimal oak & matte-black Scandinavian balcony cafe side table + stoneware mug
    op.cyl(-5.80, 0.50, 0.56, 0.25, 0.25, 0.028, 12, oakLight, 0.40, 0.20);
    for (let li = 0; li < 3; ++li) {
      const ang = li * 2.0944 + 0.45;
      op.cyl(-5.80 + Math.cos(ang) * 0.16, 0.014, 0.56 + Math.sin(ang) * 0.16, 0.012, 0.012, 0.49, 6, matteBlack, 0.34, 1.0);
    }
    op.cyl(-5.74, 0.528, 0.60, 0.036, 0.040, 0.088, 8, cerWhite, 0.32, 0.50);

    // 1B. European Lichthof Open-Sky Courtyard Setback (x = 5.06..7.54, z = -3.75..-0.81)
    op.box(5.06, 7.54, -0.14, -0.02, -3.75, -0.81, slabStone, 0.70, 0.86);
    op.box(5.32, 6.08, -0.02, 0.36, -1.42, -1.04, terraClay, 0.72, 0.86);
    op.box(5.36, 6.04, 0.35, 0.38, -1.38, -1.08, soilDark, 0.92, 0.0);
    for (let li = 0; li < 4; ++li) {
      op.herbFrond(5.48 + li * 0.15, 0.37, -1.23, li * 1.45 + 0.5, 0.34, 0.42, 0.11, herbPal[li % 4]);
    }
    op.birchTree(6.35, -0.02, -2.42, 4.10, 1.20, false);

    // 2. Sunlit Nordic Courtyard Ground Terrace & Garden Flagstone Path (y = -0.18..-0.14)
    op.box(-10.4, -5.06, -0.18, -0.14, -8.60, 3.90, lawnGreen, 0.84, 0.52);
    op.box(-5.06, 12.80, -0.18, -0.14, -8.60, -3.81, lawnGreen, 0.84, 0.52);
    op.box(-6.90, 12.60, -0.14, -0.125, -5.15, -4.10, slabStone, 0.72, 0.86);

    // 3. Five Lightweight Sunlit European Birch & Linden Trees outside West & North Windows
    op.birchTree(-7.85, -0.14, 0.90, 4.40, 0.40, false);   // West Living balcony & window birch
    op.birchTree(-7.45, -0.14, -2.55, 4.70, 1.85, false);  // NW garden corner silver birch
    op.birchTree(-2.65, -0.14, -5.85, 4.45, 2.95, true);   // North Kitchenette window linden
    op.birchTree(3.25, -0.14, -5.75, 4.60, 0.95, false);   // North Bedroom window silver birch
    op.birchTree(9.95, -0.14, -5.85, 4.55, 2.15, true);    // North Twin-Wing courtyard linden

    // 4. Distant Warm-Cream Scandinavian Courtyard Facades, Pitched Rooflines & Daylight Sky Horizon
    // North courtyard facade: warm cream wing (-9.6..-0.4), sage-cream wing (-0.4..+5.8) & East twin wing (+5.8..+12.8)
    op.box(-9.60, -0.40, -0.14, 3.40, -9.25, -8.55, courtCream, 0.82, 0.86);
    op.box(-9.65, -0.38, 3.36, 3.46, -9.30, -8.48, courtTrim, 0.72, 0.86);
    op.pitchedRoof(-9.65, -0.38, -9.32, -8.46, 3.46, 0.92, true, roofClay);
    for (const cwx of [-8.0, -5.6, -3.2, -1.4]) {
      op.box(cwx - 0.50, cwx + 0.50, 1.45, 2.65, -8.55, -8.49, courtTrim, 0.58, 0.0);
      op.box(cwx - 0.44, cwx + 0.44, 1.51, 2.59, -8.50, -8.47, winSkyPane, 0.14, 0.50);
    }
    op.box(-0.40, 5.80, -0.14, 3.22, -9.15, -8.50, courtSage, 0.82, 0.86);
    op.box(-0.42, 5.84, 3.18, 3.28, -9.20, -8.44, courtTrim, 0.72, 0.86);
    op.pitchedRoof(-0.42, 5.84, -9.22, -8.42, 3.28, 0.86, true, roofSlate);
    op.box(1.15, 1.55, 3.65, 4.48, -9.02, -8.68, courtCream, 0.82, 0.86);
    for (const cwx of [0.85, 2.85, 4.65]) {
      op.box(cwx - 0.48, cwx + 0.48, 1.38, 2.55, -8.50, -8.44, courtTrim, 0.58, 0.0);
      op.box(cwx - 0.42, cwx + 0.42, 1.44, 2.49, -8.45, -8.42, winSkyPane, 0.14, 0.50);
    }
    op.box(5.80, 12.80, -0.14, 3.36, -9.22, -8.52, courtCream, 0.82, 0.86);
    op.box(5.78, 12.84, 3.32, 3.42, -9.28, -8.46, courtTrim, 0.72, 0.86);
    op.pitchedRoof(5.78, 12.84, -9.30, -8.44, 3.42, 0.90, true, roofClay);
    for (const cwx of [7.20, 9.40, 11.40]) {
      op.box(cwx - 0.48, cwx + 0.48, 1.42, 2.60, -8.52, -8.46, courtTrim, 0.58, 0.0);
      op.box(cwx - 0.42, cwx + 0.42, 1.48, 2.54, -8.47, -8.44, winSkyPane, 0.14, 0.50);
    }
    // West courtyard facade: warm cream wing with pitched terracotta roof & recessed windows
    op.box(-10.85, -10.15, -0.14, 3.32, -8.55, 4.10, courtCream, 0.82, 0.86);
    op.box(-10.90, -10.08, 3.28, 3.38, -8.60, 4.15, courtTrim, 0.72, 0.86);
    op.pitchedRoof(-10.92, -10.06, -8.60, 4.15, 3.38, 0.88, false, roofClay);
    for (const cwz of [-5.8, -2.8, 0.2, 2.6]) {
      op.box(-10.15, -10.09, 1.42, 2.60, cwz - 0.50, cwz + 0.50, courtTrim, 0.58, 0.0);
      op.box(-10.10, -10.07, 1.48, 2.54, cwz - 0.44, cwz + 0.44, winSkyPane, 0.14, 0.50);
    }
    // Soft Nordic daylight sky horizon panels cleanly tucked behind distant courtyard rooflines (4 tris)
    op.quad([-11.05, 0.35, -9.45], [13.10, 0.35, -9.45], [13.10, 4.95, -9.45], [-11.05, 4.95, -9.45], [0, 0, 1], skyBase, 0.90, 2.15);
    op.quad([-11.05, 0.35, 4.25], [-11.05, 0.35, -9.45], [-11.05, 4.95, -9.45], [-11.05, 4.95, 4.25], [1, 0, 0], skyBase, 0.90, 2.15);

    return { opaque: op.finish(), trans: tr.finish() };
  }

  function buildDynamicApartmentMeshes(apt, getNearestObject) {
    const op = makeMeshBuilder();
    const tr = makeMeshBuilder();
    let gx = -1.95, gy = 0.902, gz = -3.14, tiltX = 0;
    if (apt.activeAction === "drinking" && apt.drinkProgress > 0) {
      const lift = Math.sin(clamp(apt.drinkProgress, 0, 1) * Math.PI);
      const sip = Math.sin(clamp((apt.drinkProgress - 0.18) / 0.64, 0, 1) * Math.PI);
      gx = lerp(-1.95, apt.charX + 0.06, lift);
      gy = lerp(0.902, 1.44, lift);
      gz = lerp(-3.14, apt.charZ - 0.16, lift);
      tiltX = -68 * sip;
    }
    const f01 = clamp(apt.glassWaterMl / apt.glassMaxMl, 0, 1);
    if (f01 > 0.01) {
      tr.cyl(gx, gy + 0.008, gz, 0.030, 0.034, 0.012 + f01 * 0.105, 12, [0.55, 0.86, 0.98, 0.72], 0.10, 2.6, true, tiltX, 0);
    }
    tr.cyl(gx, gy, gz, 0.034, 0.039, 0.13, 12, [0.88, 0.95, 0.99, 0.24], 0.07, 2.5, false, tiltX, 0);

    const bowl = apt.toiletBowlState;
    const wy = 0.19 + bowl.waterLevel01 * 0.06;
    tr.cyl(2.48, wy, 0.74, 0.132, 0.140, 0.012, 16, bowl.tintRgba, 0.08, 3.0, true, 0, 0);
    for (const s of bowl.stoolPieces) op.ellip(s.x, wy + 0.004, s.z, s.rx, s.ry, s.rz, s.color, 0.62, 0.0, s.yaw);
    for (const p of apt.urineParticles) tr.addBox(p.x, p.y, p.z, p.r * 1.6, p.r * 3.4, p.r * 1.6, p.col, 0.10, 2.6);
    for (const p of apt.bidetParticles) tr.addBox(p.x, p.y, p.z, 0.010, 0.010, 0.022, [0.76, 0.94, 1.0, 0.68], 0.08, 2.6);
    for (const d of apt.showerParticles) tr.addBox(d.x, d.y, d.z, 0.007, 0.088, 0.007, [0.78, 0.92, 1.0, 0.56], 0.08, 2.6);

    const near = typeof getNearestObject === "function" ? getNearestObject(apt.charX, apt.charZ) : null;
    if (near && near.inRange) {
      const pu = 0.5 + 0.5 * Math.sin(apt.simTime * 5.0);
      tr.ring(
        near.x, 0.018, near.z, 0.34, 0.34, 0.28, 0.28, 0.008, 18,
        apt.seatedObject === near.id ? [0.28, 0.88, 0.54, 0.42 + 0.2 * pu] : [0.32, 0.74, 1.0, 0.36 + 0.24 * pu],
        0.2, 2.0
      );
    }
    return { opaque: op.finish(), trans: tr.finish() };
  }

  const geoApi = { APT_VS, APT_FS, makeMeshBuilder, buildStaticApartmentMeshes, buildDynamicApartmentMeshes };
  if (typeof window !== "undefined") window.bsApartmentGeometry = geoApi;
  if (typeof module !== "undefined" && module.exports) module.exports = geoApi;
})();
