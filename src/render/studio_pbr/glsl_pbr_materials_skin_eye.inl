// SPDX-License-Identifier: AGPL-3.0-only
// Studio PBR fragment shader part 4/6: surface material branches 41..47+ (modesty apparel, Gullstrand/Wyatt iris & pupil, sclera, 11-layer biophysical HumanSkin PBR).
R"GLSL(  } else if (vMat > 46.5) {
    // Phase 3.4 CENSORED-Edition Technical Athletic Modesty Apparel: fine micro-ribbed charcoal jersey fabric
    float rib = 0.5 + 0.5 * sin(vRestPos.x * 2600.0 + noise3(vRestPos * 180.0) * 1.4)
                    * sin(vRestPos.y * 2600.0);
    float weave = fbm3(vRestPos * 520.0);
    baseCol = mix(vec3(0.11, 0.13, 0.17), vec3(0.19, 0.22, 0.28), weave * 0.65 + rib * 0.35);
    rough = mix(0.84, 0.68, rib); sss = 0.04; coat = 0.04; coatRough = 0.50; f0Scalar = 0.025;
  } else if (vMat > 45.5) {
    // Phase 3.5 Myelinated Peripheral Nerve Trunk / Plexus (~32 HU): glistening champagne-gold Schwann fascicles
    float stria = 0.5 + 0.5 * sin((vRestPos.x * 1950.0 + vRestPos.z * 1950.0) + fbm3(vRestPos * 240.0) * 2.6);
    float fib = fbm3(vec3(vRestPos.x * 480.0, vRestPos.y * 120.0, vRestPos.z * 480.0));
    baseCol = mix(vec3(0.76, 0.64, 0.24), vec3(0.96, 0.88, 0.52), fib * 0.52 + stria * 0.48);
    rough = mix(0.32, 0.18, stria); sss = 0.54; coat = 0.62; coatRough = 0.11; sssTint = vec3(0.98, 0.86, 0.38);
  } else if (vMat > 44.5) {
    // Phase 3.4 Translucent Hard Alpha-Keratin Fingernail / Toenail Plate (~120 HU)
    float ridg = 0.5 + 0.5 * sin(vRestPos.x * 2200.0 + vRestPos.z * 1200.0);
    float m = fbm3(vRestPos * 420.0);
    baseCol = mix(vec3(0.86, 0.68, 0.64), vec3(0.95, 0.86, 0.82), m * 0.55 + ridg * 0.45);
    rough = 0.14; sss = 0.58; coat = 0.80; coatRough = 0.06; f0Scalar = 0.046; sssTint = vec3(0.98, 0.54, 0.48);
  } else if (vMat > 43.5) {
    // Stage 2 (v111) Genotype-Calibrated Vermilion Lip Mucosa (~40 HU):
    // Melanin-adaptive lip tone (coral-rose in Fitz I-II -> warm plum-mahogany in Fitz V-VI),
    // cyanosis hypoxemia tint, subtle vertical labial micro-lines & moist satin specular!
    float skinActL = step(0.5, uSkinFlags.w);
    float melL  = mix(0.056, clamp(uSkinPigment.x, 0.014, 0.46), skinActL);
    float cyanL = mix(0.000, clamp(uSkinSurface.z, 0.000, 1.00), skinActL);
    float ageL  = mix(ageOss * 0.65, clamp(uSkinSurface.w, 0.0, 1.0), skinActL);
    float crease = 0.5 + 0.5 * sin(vRestPos.x * 2350.0 + fbm3(vRestPos * 380.0) * 3.4);
    float m = fbm3(vRestPos * 290.0);
    vec3 fairLip = mix(vec3(0.54, 0.19, 0.21), vec3(0.72, 0.33, 0.32), m * 0.58 + crease * 0.42);
    vec3 deepLip = mix(vec3(0.24, 0.11, 0.10), vec3(0.38, 0.18, 0.16), m * 0.58 + crease * 0.42);
    baseCol = mix(fairLip, deepLip, smoothstep(0.04, 0.34, melL));
    baseCol = mix(baseCol, baseCol * vec3(0.68, 0.72, 1.06) + vec3(0.0, 0.006, 0.035), cyanL * 0.72);
    n = normalize(n + vec3(cos(vRestPos.x * 2350.0) * (0.011 + 0.008 * ageL) * uRelief, 0.0, 0.0));
    rough = mix(0.32, 0.18, crease) + 0.06 * ageL;
    sss = mix(0.80, 0.52, smoothstep(0.05, 0.35, melL));
    coat = mix(0.56, 0.36, ageL); coatRough = 0.11; f0Scalar = 0.036;
    sssTint = mix(vec3(0.98, 0.22, 0.20), vec3(0.68, 0.20, 0.14), smoothstep(0.05, 0.35, melL));
  } else if (vMat > 42.5) {
    // Stage 4.11 (v119) SOTA Gullstrand (1911) + Wyatt (2000) Incompressible Elastic Iris & Bilateral Pupil Optics:
    //   - Independent Left vs Right pupil aperture (`vRestPos.x >= 0` -> L, `< 0` -> R) spanning 1.35..8.60 mm!
    //   - Constant-area radial iris stroma deformation: `uArea = (r^2 - r_p^2)/(1 - r_p^2)` -> `rRest = sqrt(0.0784 + 0.9216*uArea)`
    //     so collarette, 22 Fuchs crypts & collagen trabeculae accordion-compress toward the limbus in mydriasis and
    //     stretch smoothly in pinpoint miosis without losing stromal features!
    //   - Dynamic Schwalbe concentric contraction furrows scaling with radial compression ratio, scalloped crenated
    //     pigmented pupillary ruff (`ectropion uveae`), Gullstrand corneal caustics & coaxial choroidal fundus reflex!
    float irisAct   = step(0.01, uIrisColor.x + uIrisColor.y + uIrisColor.z);
    vec3 stromaTarget = mix(vec3(0.16, 0.42, 0.68), clamp(uIrisColor.rgb, vec3(0.03), vec3(0.95)), irisAct);
    float irisMel   = mix(0.08, clamp(uIrisColor.a, 0.02, 0.98), irisAct);
    float pStateAct = step(0.05, uPupilState.x);
    float eyePupR   = (vRestPos.x >= 0.0) ? uPupilState.x : uPupilState.y;
    float pupilR    = clamp(mix(mix(0.28, clamp(uIrisParams.x, 0.118, 0.755), irisAct), eyePupR, pStateAct), 0.118, 0.755);
    float limbDark  = mix(0.80, clamp(uIrisParams.y, 0.35, 0.96), irisAct);
    float collAmp   = mix(0.42, clamp(uIrisParams.z, 0.08, 0.80), irisAct);
    float furrowAmp = mix(0.55, clamp(uPupilState.z, 0.0, 1.0), pStateAct);
    float fundusAmt = clamp(uPupilState.w, 0.0, 1.0) * pStateAct;

    float compRatio = 0.72 / max(1.0 - pupilR, 0.18);
    float comp01    = clamp((compRatio - 0.90) / 1.45, 0.0, 1.0);
    float stretch01 = clamp((1.05 - compRatio) / 0.28, 0.0, 1.0);
    float ruffVis   = clamp(1.12 - 0.85 * smoothstep(0.22, 0.72, pupilR), 0.25, 1.0);

    vec3 vRefr = refract(-v, nGeo, 1.0 / 1.376);
    if (uHasProcSkinMaps == 1 && (vUv.x + vUv.y) > 0.002) {
      vec2 relUv  = vUv - vec2(0.5);
      float rBase = clamp(length(relUv) / 0.34, 0.0, 1.15);
      // Physical Snell anterior-chamber refraction parallax shifts iris plane inward behind convex cornea!
      vec2 eyeUv  = vUv + vRefr.xy * (0.056 * clamp(1.0 - rBase * 0.50, 0.0, 1.0));
      vec2 rRel   = eyeUv - vec2(0.5);
      float rNorm = clamp(length(rRel) / 0.34, 0.0, 1.15);
      vec2 dirUv  = (length(rRel) > 1e-4) ? normalize(rRel) : vec2(1.0, 0.0);
      float ang   = atan(dirUv.y, dirUv.x);

      // Wyatt (2000) incompressible constant-area radial iris warp: live [pupilR..1] <-> canonical [0.28..1]
      float uArea = clamp((rNorm * rNorm - pupilR * pupilR) / max(1.0 - pupilR * pupilR, 0.08), 0.0, 1.0);
      float rRest = sqrt(0.0784 + 0.9216 * uArea);
      float rSamp = mix(rRest, rNorm, smoothstep(0.95, 1.02, rNorm));
      vec2 warpUv = vec2(0.5) + dirUv * (rSamp * 0.34);
      vec4 eyeTex = texture(uEyeTex, clamp(warpUv, vec2(0.002), vec2(0.998)));
      vec3 stroma = eyeTex.rgb;

      // Dynamic Schwalbe concentric contraction furrows (deep accordion rings in mydriasis, flat in miosis!)
      float furAng = sin(ang * 3.0 + 0.7) * 0.35 + sin(ang * 7.0 - 1.1) * 0.18;
      float furWave = pow(0.5 + 0.5 * sin(uArea * 26.0 + furAng), 4.0);
      float furZone = smoothstep(0.18, 0.42, uArea) * (1.0 - smoothstep(0.76, 0.95, uArea));
      float furDepth = furWave * furZone * (0.08 + 0.54 * comp01 * furrowAmp);
      stroma *= (1.0 - furDepth);
      // Radial collagen bundle straightening micro-sheen during tight sphincter miosis!
      float radStr = 0.5 + 0.5 * sin(ang * 64.0 + sin(uArea * 6.0) * 0.9);
      stroma *= mix(1.0, 0.91 + 0.18 * radStr, stretch01 * (1.0 - smoothstep(0.60, 0.95, uArea)));

      // Stage 4.28 Enhanced Optical Corneal Refractive Caustic: key light focuses through convex cornea onto opposite iris crescent!
      vec2 keyXY = normalize(uKeyDir.xy + vec2(1e-4, 0.0));
      float caustIn = smoothstep(pupilR + 0.020, min(0.88, pupilR + 0.22), rNorm);
      float causticArc = pow(smoothstep(-0.18, 0.92, dot(dirUv, -keyXY)), 1.45) * caustIn * (1.0 - smoothstep(0.72, 0.97, rNorm));
      stroma += (stroma * 0.58 + stromaTarget * 0.36) * (causticArc * (0.58 - 0.18 * irisMel));

      // Scalloped crenated dark pigmented pupillary ruff (`ectropion uveae`) locked dynamically to live `pupilR`!
      float crenate = 0.72 + 0.28 * sin(ang * 44.0);
      float ruffW = mix(0.022, 0.011, smoothstep(0.20, 0.72, pupilR));
      float ruff = exp(-pow((rNorm - (pupilR + ruffW * 0.78)) / max(ruffW * 0.58, 0.006), 2.0)) * crenate * ruffVis;
      stroma = mix(stroma, vec3(0.032, 0.018, 0.012), clamp(ruff * 0.72, 0.0, 0.80));

      // Stage 4.28 + 4.39 Physical Upper-Eyelid Overhang AO + Directional Eyelash Comb Micro-Shadowing + Senior Arcus Senilis!
      float lidArcI = (vUv.y - 0.5) - 0.045 * (1.0 - clamp(abs(vUv.x - 0.5) * 3.8, 0.0, 1.0));
      float lashPhaseI = (vUv.x - 0.5 - uKeyDir.x * 0.035) * 145.0;
      float lashCombI = 0.5 + 0.5 * sin(lashPhaseI + sin(lashPhaseI * 0.37) * 0.8);
      float lashBandI = smoothstep(0.04, 0.14, lidArcI) * (1.0 - smoothstep(0.22, 0.36, lidArcI));
      float lidOverI = smoothstep(0.03, 0.30, lidArcI);
      float lidShade = eyeTex.a * (1.0 - 0.52 * max(lidOverI, smoothstep(0.14, 0.78, nGeo.y))) * (1.0 - lashBandI * lashCombI * 0.32);
      stroma *= mix(vec3(0.40, 0.33, 0.32), vec3(1.0), clamp(lidShade, 0.12, 1.0));

      // Clinical Arcus Senilis (peripheral corneal lipid-deposition milky-slate halo in ages 65-95y with Vogt lucid interval!)
      float arcAge = smoothstep(0.62, 0.96, uFaceMarks.z);
      if (arcAge > 0.02) {
        float arcBand = smoothstep(0.76, 0.86, rNorm) * (1.0 - smoothstep(0.93, 0.985, rNorm));
        // Superior & inferior crescents appear earlier and denser than horizontal nasal/temporal arcs
        float arcVert = 0.58 + 0.42 * abs(dirUv.y);
        stroma = mix(stroma, vec3(0.56, 0.58, 0.60), clamp(arcBand * arcVert * arcAge * 0.52, 0.0, 0.56));
      }

      // Velvety posterior-chamber pupil aperture + subtle coaxial choroidal fundus ("red-eye") retroreflection!
      float pupilMask = 1.0 - smoothstep(pupilR - 0.015, pupilR + 0.015, rNorm);
      float coaxAlign = pow(max(0.0, dot(v, normalize(uKeyDir))), 14.0);
      float fundusW   = clamp((fundusAmt + coaxAlign * 0.35 * smoothstep(0.42, 0.72, pupilR)), 0.0, 1.0);
      float radGlow   = exp(-pow(rNorm / max(pupilR * 0.78, 0.08), 2.0));
      vec3 fundusCol  = mix(vec3(0.32, 0.032, 0.016), vec3(0.12, 0.014, 0.008), irisMel) * fundusW * radGlow;
      // Whisper-subtle senile nuclear lens scatter on 75y+ adults inside deep pupil core
      float senileLens = smoothstep(0.84, 1.00, uFaceMarks.z) * 0.018 * radGlow;
      vec3 pupilCol = vec3(0.004, 0.005, 0.008) + fundusCol + vec3(0.18, 0.17, 0.13) * senileLens;

      baseCol = mix(stroma, pupilCol, pupilMask);
      bakedAo = 1.0;
      rough = 0.020; sss = mix(0.32, 0.0, pupilMask); coat = 1.00; coatRough = 0.010; f0Scalar = 0.028;
      sssTint = stromaTarget * 1.25;
    } else {
      float rIris = clamp(vAo, 0.0, 1.0);
      vec2 radDir = (length(nGeo.xy) > 1e-4) ? normalize(nGeo.xy) : vec2(1.0, 0.0);
      vec2 irisUV = radDir * rIris + vRefr.xy * (0.22 * (1.0 - 0.35 * rIris));
      float rRefr = clamp(length(irisUV), 0.0, 1.05);
      float ang   = atan(irisUV.y, irisUV.x);
      vec2 csA    = vec2(cos(ang), sin(ang));

      // Wyatt (2000) constant-area elastic stroma mapping in pure procedural fallback too!
      float uArea = clamp((rRefr * rRefr - pupilR * pupilR) / max(1.0 - pupilR * pupilR, 0.08), 0.0, 1.0);
      float rRest = sqrt(0.0784 + 0.9216 * uArea);
      float w1 = fbm3(vec3(csA * 4.2, rRest * 4.5));
      float w2 = fbm3(vec3(csA * 9.5 + w1 * 1.4, rRest * 7.2));
      float fibW = clamp(w1 * 0.45 + w2 * 0.55, 0.0, 1.0);
      vec3 deepCrypt = stromaTarget * vec3(0.32, 0.36, 0.44);
      vec3 brightFib = min(vec3(0.95), stromaTarget * vec3(1.52, 1.48, 1.38) + vec3(0.06, 0.08, 0.08) * (1.0 - irisMel));
      vec3 stroma = mix(deepCrypt, brightFib, smoothstep(0.18, 0.84, fibW));
      float collarette = exp(-pow((rRest - (0.43 + (w1 - 0.5) * 0.12)) / 0.085, 2.0));
      vec3 collCol = mix(vec3(0.64, 0.56, 0.30), vec3(0.42, 0.24, 0.08), irisMel);
      stroma = mix(stroma, collCol, collarette * collAmp * 0.58);
      float furWave = pow(0.5 + 0.5 * sin(uArea * 26.0 + w1 * 1.8), 4.0) * smoothstep(0.18, 0.42, uArea) * (1.0 - smoothstep(0.78, 0.95, uArea));
      stroma *= (1.0 - furWave * (0.08 + 0.52 * comp01 * furrowAmp));
      float limbal = smoothstep(0.76, 0.99, rRefr);
      stroma = mix(stroma, stromaTarget * vec3(0.18, 0.22, 0.28), limbal * limbDark);
      vec2 keyXY = normalize(uKeyDir.xy + vec2(1e-4, 0.0));
      float causticArc = smoothstep(-0.10, 0.85, dot(normalize(irisUV + vec2(1e-4)), -keyXY))
                       * smoothstep(pupilR + 0.025, min(0.90, pupilR + 0.24), rRefr) * (1.0 - smoothstep(0.76, 0.98, rRefr));
      stroma += stromaTarget * (causticArc * (0.38 - 0.16 * irisMel));
      float lidShade = 1.0 - 0.38 * smoothstep(0.12, 0.85, nGeo.y);
      stroma *= lidShade;
      float ruffW = mix(0.022, 0.011, smoothstep(0.20, 0.72, pupilR));
      float ruff = exp(-pow((rRefr - (pupilR + ruffW * 0.78)) / max(ruffW * 0.58, 0.006), 2.0)) * ruffVis;
      stroma = mix(stroma, vec3(0.032, 0.018, 0.012), clamp(ruff * 0.68, 0.0, 0.78));
      float pupilMask = 1.0 - smoothstep(pupilR - 0.016, pupilR + 0.016, rRefr);
      float coaxAlign = pow(max(0.0, dot(v, normalize(uKeyDir))), 14.0);
      float fundusW   = clamp((fundusAmt + coaxAlign * 0.35 * smoothstep(0.42, 0.72, pupilR)), 0.0, 1.0);
      float radGlow   = exp(-pow(rRefr / max(pupilR * 0.78, 0.08), 2.0));
      vec3 pupilCol = vec3(0.004, 0.005, 0.008) + mix(vec3(0.32, 0.032, 0.016), vec3(0.12, 0.014, 0.008), irisMel) * fundusW * radGlow;
      baseCol = mix(stroma, pupilCol, pupilMask);
      bakedAo = 1.0;
      rough = 0.025; sss = mix(0.28, 0.0, pupilMask); coat = 1.00; coatRough = 0.012; f0Scalar = 0.026;
      sssTint = stromaTarget * 1.25;
    }
  } else if (vMat > 41.5) {
    // Stage 4.5 (v114) Moist Glossy Sclera & Corneal Tear Film (~35 HU):
    // Samples 512x512 branched episcleral capillary sclera + physical upper-lid shadow when UV mapped!
    float skinActS = step(0.5, uSkinFlags.w);
    float jaundS = mix(0.000, clamp(uSkinPigment.w, 0.000, 1.00), skinActS);
    if (uHasProcSkinMaps == 1 && (vUv.x + vUv.y) > 0.002) {
      vec4 sclTex = texture(uEyeTex, clamp(vUv, vec2(0.002), vec2(0.998)));
      // Stage 4.38 Eye Photorealism 3.0: warm moist conjunctival canthus falloff + lower-lid tear meniscus shadow!
      float lidArcS = (vUv.y - 0.5) - 0.040 * (1.0 - clamp(abs(vUv.x - 0.5) * 3.4, 0.0, 1.0));
      float lashPhaseS = (vUv.x - 0.5 - uKeyDir.x * 0.035) * 145.0;
      float lashCombS = 0.5 + 0.5 * sin(lashPhaseS + sin(lashPhaseS * 0.37) * 0.8);
      float lashBandS = smoothstep(0.05, 0.16, lidArcS) * (1.0 - smoothstep(0.26, 0.40, lidArcS));
      float cornerD = length(vUv - vec2(0.5));
      float canthusMask = smoothstep(0.28, 0.48, cornerD);
      float limbalTenon = exp(-pow((cornerD - 0.355) / 0.032, 2.0));
      float loLidShadow = 1.0 - 0.26 * smoothstep(0.08, 0.34, -(vUv.y - 0.5));
      float lidOverS = smoothstep(0.04, 0.32, lidArcS);
      float canthusAo = 1.0 - 0.50 * canthusMask;
      float sclSh = sclTex.a * (1.0 - 0.50 * max(lidOverS, smoothstep(0.14, 0.80, nGeo.y))) * (1.0 - lashBandS * lashCombS * 0.34) * canthusAo * loLidShadow;
      vec3 moistConj = sclTex.rgb * vec3(0.91, 0.90, 0.88);
      moistConj = mix(moistConj, moistConj * vec3(0.92, 0.95, 1.00), limbalTenon * 0.32);
      moistConj = mix(moistConj, moistConj * vec3(1.00, 0.72, 0.70), canthusMask * 0.62);
      // Age-related subtle conjunctival elastosis / nasal-temporal pinguecula warmth in ages 65-95y
      float sclAge = smoothstep(0.60, 0.96, uFaceMarks.z);
      if (sclAge > 0.02) {
        float pingW = smoothstep(0.24, 0.44, abs(vUv.x - 0.5)) * (1.0 - smoothstep(0.10, 0.26, abs(vUv.y - 0.5)));
        moistConj = mix(moistConj, moistConj * vec3(1.01, 0.96, 0.82), sclAge * (0.20 + 0.36 * pingW));
      }
      baseCol = moistConj * mix(vec3(0.42, 0.34, 0.35), vec3(1.0), clamp(sclSh, 0.12, 1.0));
      // Physical concave lower-eyelid tear meniscus prism (catches razor-sharp living specular catchlight line!)
      float menisY = exp(-pow((vUv.y - 0.385) / 0.022, 2.0)) * (1.0 - smoothstep(0.18, 0.42, abs(vUv.x - 0.5)));
      if (menisY > 0.02) {
        n = normalize(n + vec3(0.0, 0.34 * menisY, 0.08 * menisY));
      }
      rough = mix(0.034, 0.012, menisY); sss = 0.68; coat = 1.00; coatRough = mix(0.009, 0.005, menisY); f0Scalar = 0.028;
      sssTint = mix(vec3(0.96, 0.62, 0.54), vec3(0.94, 0.78, 0.24), jaundS * 0.65);
    } else {
      float m = fbm3(vRestPos * 420.0);
      float episcl = smoothstep(0.38, 0.86, 1.0 - abs(nGeo.z));
      float capNet = smoothstep(0.76, 0.93, sin(vRestPos.y * 1350.0 + m * 6.5) * 0.5 + 0.5) * episcl;
      vec3 sclCol = mix(vec3(0.89, 0.87, 0.84), vec3(0.97, 0.95, 0.92), m);
      sclCol = mix(sclCol, vec3(0.94, 0.84, 0.32), jaundS * 0.72);
      baseCol = mix(sclCol, vec3(0.86, 0.56, 0.55), capNet * 0.30 + episcl * 0.14);
      rough = 0.045; sss = 0.58; coat = 1.00; coatRough = 0.016; f0Scalar = 0.028;
      sssTint = mix(vec3(0.96, 0.62, 0.54), vec3(0.94, 0.78, 0.24), jaundS * 0.65);
    }
  } else if (vMat > 40.5) {
    // Stage 4.5 (v114) SIGGRAPH-Grade 11-Layer Biophysical Procedural Human Skin PBR:
    //   Path A (`useFaceMap` on `Skin_HeadFace`): 1536x1536 mipmapped procedural chromophore + micro-relief maps
    //     locked 1:1 to BFAC0001 rest-pose UVs: Langer-line Cristae Cutis & Sulci Cutis, zonal sebaceous pores,
    //     recursive Murray's-Law alar/cheek capillaries, irregular MC1R/IRF4 freckles, natural nevi, 1536px
    //     Cupid's-bow lip + raised white-roll + radial fissures + wet-line, male 5-o'clock beard follicles,
    //     supratarsal eyelid crease, baby-hair hairline, age/FACS wrinkles, clinical scars, and micro-cavity SO!
    //   Path B (Body/Limbs/Hands/Feet): upgraded analytical convex Cristae Cutis domes, sharp Sulci Cutis furrows,
    //     micro-cavity specular occlusion, dorsal hand/forearm subdermal venous marbling, and height-invariant areola!
    //   Both paths share Penner-Borshukov Pre-Integrated RGB Skin SSS + Jimenez Dual-Lobe Specular + Vellus Peach-Fuzz!
    float skinActive = step(0.5, uSkinFlags.w);
    float mel     = mix(0.056, clamp(uSkinPigment.x, 0.014, 0.46), skinActive);
    float pheo    = mix(0.042, clamp(uSkinPigment.y, 0.010, 0.22), skinActive);
    float hbLvl   = mix(0.420, clamp(uSkinPigment.z, 0.100, 1.00), skinActive);
    float jaund   = mix(0.000, clamp(uSkinPigment.w, 0.000, 1.00), skinActive);
    float freck   = mix(0.100, clamp(uSkinSurface.x, 0.000, 1.00), skinActive);
    float sebum   = mix(0.480, clamp(uSkinSurface.y, 0.080, 1.00), skinActive);
    float cyano   = mix(0.000, clamp(uSkinSurface.z, 0.000, 1.00), skinActive);
    float ageEl   = mix(clamp(uAgeMorph, 0.0, 1.0) * 0.72, clamp(uSkinSurface.w, 0.0, 1.0), skinActive);
    float isMaleS = mix(0.0, clamp(uSkinFlags.x, 0.0, 1.0), skinActive);
    float sweatS  = mix(0.0, clamp(uSkinFlags.y, 0.0, 1.0), skinActive);
    float flushS  = mix(0.0, clamp(uSkinFlags.z, 0.0, 1.0), skinActive);

    bool useFaceMap = (uHasProcSkinMaps == 1 && (vUv.x + vUv.y) > 0.002);
    if (useFaceMap) {
      vec4 chM = texture(uFaceChromoTex, vUv);
      vec4 miM = texture(uFaceMicroTex, vUv);
      float melDelta = (chM.r - 0.5) * 2.0;    // [-1..+1]: <0 pale scar/white-roll, >0 freckles/nevi/sun-tan
      float hbMap    = chM.g;                  // [0..1]: papillary blush, nasal tip, alar capillaries, lip vascularity
      float follAo   = chM.b;                  // [0..1]: 5-o'clock beard follicles, brow bed, hairline, tear trough, pores
      float lipMask  = chM.a;                  // [0..1]: smooth anti-aliased 1536px Cupid's-bow vermilion lip mask
      vec2  gradUv   = (miM.rg - 0.5) * 2.0;   // Sobel tangent-space micro-relief slope
      float cavOcc   = clamp(miM.b, 0.14, 1.0);// Micro-cavity specular occlusion inside pores, sulci & wrinkles!
      float mapSeb   = miM.a;                  // Zonal T-zone oiliness + wet inner lip line + fibrotic scar sheen

      // Stage 4.34 + Realism Pass: Multi-scale living dermal mottling (2-15 mm hemoglobin/melanin blotchiness kills airbrushed CG wax!)
      float mottleMac = fbm3(vRestPos * 19.0 + vec3(4.7, 1.3, 8.2)) - 0.5;
      float mottleHb  = (fbm3(vRestPos * 64.0 + vec3(2.3, 4.1, 1.7)) - 0.5) * 0.72 + mottleMac * 0.48;
      float mottleMel = (fbm3(vRestPos * 42.0 + vec3(7.1, 1.9, 5.4)) - 0.5) * 0.68 + mottleMac * 0.42;

      // Physically based Beer-Lambert spectral reflectance driven by localized 3K chromophore maps!
      float localMel = clamp(mel * (1.0 + melDelta * 0.52) + max(0.0, melDelta) * 0.15 * clamp(1.10 - mel * 2.4, 0.18, 1.0)
                             + min(0.0, melDelta) * 0.055 + mottleMel * 0.024 * (1.0 - lipMask), 0.006, 0.54);
      float localPheo = clamp(pheo * (1.0 + max(0.0, melDelta) * 0.95), 0.004, 0.30);
      // Stage 4.37 Localized inflammatory erythema (`hbMap > 0.48`, e.g., SLE butterfly malar rash & Cushing plethora)
      // stays clinically vivid even when systemic anemia reduces baseline dermal hemoglobin (`hbLvl`)!
      float localEryth = max(0.0, hbMap - 0.48);
      float hbEff = clamp(hbLvl * (0.48 + 1.15 * min(hbMap, 0.52)) + localEryth * 1.85 + 0.24 * flushS +
                          mottleHb * 0.22 * (1.0 - lipMask), 0.08, 1.95);
      // Phase G6 + G7 Photo-Calibrated 90y Facial Photoaging Optics (ZERO effect on young/mid adults <= 64y!):
      // Distinct weathered olive-ochre-brown UV-exposed face vs pale cartilaginous ears & sheltered neck collar!
      float gerElF = smoothstep(0.50, 1.0, ageEl);
      float aduExpF = abs(vUv.x - 0.50);
      float earPaleF = smoothstep(0.205, 0.242, aduExpF) * smoothstep(0.38, 0.45, vUv.y) * (1.0 - smoothstep(0.60, 0.66, vUv.y));
      float uvFaceExp = clamp(smoothstep(0.18, 0.32, vUv.y) * (1.0 - smoothstep(0.17, 0.23, aduExpF)) * (1.0 - earPaleF), 0.0, 1.0);
      vec3 gerPaleRef = vec3(0.86, 0.81, 0.75);  // Pale sheltered collar & cartilaginous ear parchment
      vec3 gerUvRef   = vec3(0.71, 0.59, 0.41);  // 90y outdoor solar-elastotic weathered olive-ochre face!
      vec3 gerFaceRef = mix(gerPaleRef, gerUvRef, clamp(uvFaceExp * 0.82 + (mottleMel + 0.5) * 0.18, 0.0, 1.0));
      vec3 dermisRef = mix(vec3(0.89, 0.75, 0.67), gerFaceRef, gerElF * 0.86);
      vec3 melAtten  = exp(-vec3(3.45, 5.15, 6.95) * localMel - vec3(0.55, 1.45, 2.65) * localPheo);
      float hbGer    = hbEff * (1.0 - 0.24 * gerElF * (1.0 - smoothstep(0.10, 0.35, localEryth)));
      vec3 hbAtten   = exp(-vec3(0.075, 0.36, 0.46) * hbGer);
      vec3 skinCol   = dermisRef * melAtten * hbAtten;
      if (gerElF > 0.04) {
        float retMotF = smoothstep(0.20, 0.82, fbm3(vRestPos * 36.0 + vec3(3.7, 9.1, 4.4)));
        skinCol *= mix(0.86, 1.07, retMotF * gerElF);
        // Deep sunken bony orbital socket shadow (severe 90y enophthalmos!)
        float orbHol = exp(-pow((aduExpF - 0.056) / 0.032, 2.0)) * exp(-pow((vUv.y - 0.562) / 0.028, 2.0)) * (1.0 - lipMask);
        skinCol *= (1.0 - orbHol * 0.34 * gerElF);
        // Thin-dermis temporal & periorbital bluish-violet subdermal venule show-through at 78-95y!
        float tmpZone = smoothstep(0.09, 0.16, aduExpF) * (1.0 - smoothstep(0.20, 0.25, aduExpF))
                      * smoothstep(0.48, 0.56, vUv.y) * (1.0 - smoothstep(0.68, 0.75, vUv.y));
        float vfFace  = 1.0 - smoothstep(0.008, 0.036, abs(fbm3(vRestPos * 58.0 + vec3(1.4, 3.8, 2.2)) - 0.50));
        skinCol = mix(skinCol, skinCol * vec3(0.74, 0.82, 0.95), vfFace * tmpZone * gerElF * 0.40 * clamp(1.10 - mel * 2.6, 0.0, 1.0));
        // Phase G8 Asymmetric Favre-Racouchot solar-elastotic yellowish-ochre nodular malar plaque (left cheek, 80-95y!)
        float frDist = length(vec2((vUv.x - 0.585) / 0.030, (vUv.y - 0.455) / 0.022));
        float frNod  = smoothstep(0.35, 0.85, fbm3(vRestPos * 240.0 + vec3(5.2, 8.1, 3.3)));
        float frPlaq = (1.0 - smoothstep(0.35, 1.05, frDist + (frNod - 0.5) * 0.35)) * smoothstep(0.25, 0.92, gerElF) * (1.0 - lipMask);
        skinCol = mix(skinCol, vec3(0.62, 0.51, 0.29) * (0.86 + 0.26 * frNod), frPlaq * 0.52);
      }
      // Superficial capillary telangiectatic blush boost on intense inflammatory lesions (SLE butterfly rash!)
      if (localEryth > 0.10 && lipMask < 0.15) {
        float rashW = smoothstep(0.10, 0.38, localEryth) * (1.0 - lipMask);
        skinCol = mix(skinCol, skinCol * vec3(1.08, 0.50, 0.50), rashW * 0.82);
      }

      // Stage 4.37 Skin Realism 3.0 — Anatomical Three-Zone Facial Subdermal Chromophore Theory:
      //   1. Upper third (forehead/temples): warm golden-carotene tint over thin frontal periosteum
      //   2. Periorbital tear-trough (`0.5 mm` thin eyelid skin): cool violet-blue-umber venous muscle undertone
      //   3. Lower third (perioral/jaw/chin): subtle cool olive-ivory stratum corneum shift (breaks mannequin peach!)
      float aduF = abs(vUv.x - 0.50);
      float zUpper   = smoothstep(0.61, 0.70, vUv.y) * (1.0 - smoothstep(0.80, 0.88, vUv.y));
      float zMidface = exp(-pow((vUv.y - 0.485) / 0.072, 2.0)) * (1.0 - smoothstep(0.10, 0.19, aduF)) * (1.0 - lipMask);
      float zLower   = (1.0 - smoothstep(0.32, 0.42, vUv.y)) * (1.0 - lipMask);
      float zTearT   = exp(-pow((aduF - 0.048) / 0.026, 2.0)) * exp(-pow((vUv.y - 0.526) / 0.017, 2.0)) * (1.0 - lipMask);
      float fairVis  = clamp(1.05 - mel * 2.2, 0.22, 1.0);
      skinCol *= mix(vec3(1.0), vec3(1.022, 1.008, 0.962), zUpper * 0.76 * fairVis);
      skinCol *= mix(vec3(1.0), vec3(1.032, 0.958, 0.942), zMidface * (0.62 - 0.26 * gerElF) * fairVis);
      skinCol *= mix(vec3(1.0), vec3(0.962, 0.986, 0.982), zLower * (0.62 + 0.30 * isMaleS) * fairVis);
      skinCol *= mix(vec3(1.0), vec3(0.85, 0.83, 0.92), zTearT * (0.30 + 0.26 * ageEl) * fairVis);

      // Subtle follicular root tint: dark sepia on eyelash tightline, cool-slate on beard bed, hair-matched on scalp hairline!
      float scalpZone = smoothstep(0.68, 0.78, vUv.y);
      float domeRoot  = smoothstep(0.730, 0.810, vUv.y);
      float lashZoneF = exp(-pow((aduF - 0.060) / 0.036, 2.0)) * exp(-pow((vUv.y - 0.585) / 0.026, 2.0));
      float hairActS  = step(0.005, uHairColor.x + uHairColor.y + uHairColor.z);
      vec3 hairRootCol = mix(vec3(0.18, 0.14, 0.11), clamp(uHairColor.rgb, vec3(0.015), vec3(0.85)), hairActS);
      hairRootCol = mix(hairRootCol, vec3(0.52, 0.51, 0.50), clamp(uHairParams.y, 0.0, 1.0) * hairActS * 0.78);
      vec3 follTint = mix(vec3(0.50, 0.42, 0.40), vec3(0.34, 0.36, 0.42), isMaleS * 0.65);
      follTint = mix(follTint, vec3(0.24, 0.19, 0.17), lashZoneF * (1.0 - 0.45 * gerElF));
      vec3 scalpRootTarget = mix(skinCol * 0.58, hairRootCol * 0.68, 0.78);
      vec3 follTarget = mix(skinCol * follTint, scalpRootTarget, scalpZone);
      // Sparse translucent silver-white 90y hair reveals pale scalp softly rather than dark wig base!
      float silverSparse = smoothstep(0.76, 0.96, clamp(uHairParams.y, 0.0, 1.0)) * gerElF;
      float effFollW = max(follAo * mix(0.72, 0.90, scalpZone), domeRoot * hairActS * mix(0.78, 0.34, silverSparse));
      skinCol = mix(skinCol, follTarget, clamp(effFollW, 0.0, 0.92));

      // Stage 4.37 + Phase G6 + Realism Pass: Natural Living Rose-Coral Dry Vermilion vs Moist Klein's Line (+ pale senile lip!)
      // Eliminates both glossy lip-gloss AND dead beige-lip wash; outer 75% stays soft living vascular satin-matte!
      float lipWet = lipMask * smoothstep(0.50, 0.88, mapSeb) * (1.0 - 0.62 * gerElF);
      float lipDry = lipMask * (1.0 - lipWet);
      if (lipMask > 0.005) {
        vec3 fairLip = skinCol * vec3(1.04, 0.56, 0.56) + vec3(0.018, 0.002, 0.004);
        vec3 deepLip = skinCol * vec3(0.88, 0.56, 0.53);
        vec3 vermCol = mix(fairLip, deepLip, smoothstep(0.04, 0.32, mel));
        // Senile lip hypoperfusion & dry cool mauve-ivory desaturation (75-95y)
        vec3 senileLip = skinCol * vec3(0.97, 0.82, 0.82);
        vermCol = mix(vermCol, senileLip, gerElF * 0.72);
        // Inner wet stomion mucosa has slightly richer subepithelial capillary depth
        vermCol = mix(vermCol, vermCol * vec3(0.95, 0.79, 0.82), lipWet * 0.55);
        vermCol = mix(vermCol, vermCol * vec3(0.60, 0.66, 1.14), cyano * 0.70);
        skinCol = mix(skinCol, vermCol, lipMask * (0.78 - 0.18 * isMaleS - 0.24 * gerElF));
      }

      // Clinical cutaneous hyperbilirubinemia (jaundice) & arterial hypoxemia (cyanosis)
      skinCol = mix(skinCol, skinCol * vec3(1.06, 0.94, 0.44) + vec3(0.03, 0.02, 0.0), jaund * 0.78);
      skinCol = mix(skinCol, skinCol * vec3(0.72, 0.78, 1.04) + vec3(0.0, 0.008, 0.032), cyano * 0.65);

      // Subtle micro-cavity diffuse darkening inside deep pores & sulci (+ deep dark solar-elastosis furrow contrast at 90y!)
      baseCol = skinCol * mix(mix(0.84, 0.58, gerElF), 1.03, cavOcc);

      // Exact screen-space cotangent TBN micro-normal perturbation (zero UV swimming, mipmap anti-aliased!)
      // Crisp micro-normals shine cleanly in the unblurred Jimenez SSSSS specular channel while diffuse skin scatters smoothly!
      float normStr = (0.68 + 0.18 * ageEl + 0.56 * gerElF + 0.18 * lipMask) * uRelief;
      n = perturbNormalUv(n, vWorldPos, vUv, gradUv, normStr);

      // Stage 4.34 + 4.40 Zonal Anisotropic Langer-Line Micro-Pore Specular Relief (finer cheeks, larger T-zone pores,
      // and rhomboidal cross-hatched solar-elastosis micro-ridges on 70-95y faces!)
      float pxF = length(fwidth(vRestPos));
      float fadePoreF = (1.0 - smoothstep(0.00028, 0.0018, pxF)) * (1.0 - lipMask * 0.90);
      if (fadePoreF > 0.02) {
        float ePf = 0.00062;
        float tZoneP = exp(-pow(aduF / 0.044, 2.0)) * smoothstep(0.42, 0.52, vUv.y) * (1.0 - smoothstep(0.68, 0.78, vUv.y));
        vec3 pFreq = mix(vec3(1080.0, 1220.0, 1080.0), vec3(790.0, 680.0, 790.0), tZoneP);
        pFreq = mix(pFreq, vec3(740.0, 920.0, 740.0), gerElF * 0.55);
        float pf0 = sqrt(clamp(voronoiEdge3(vRestPos * pFreq) * 1.45, 0.0, 1.0));
        float pfx = sqrt(clamp(voronoiEdge3((vRestPos + vec3(ePf, 0.0, 0.0)) * pFreq) * 1.45, 0.0, 1.0));
        float pfy = sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, ePf, 0.0)) * pFreq) * 1.45, 0.0, 1.0));
        float pfz = sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, ePf)) * pFreq) * 1.45, 0.0, 1.0));
        float pAmp = (0.25 + 0.14 * tZoneP + 0.16 * gerElF) * fadePoreF * uRelief;
        vec3 gPf = vec3(pfx - pf0, pfy - pf0, pfz - pf0) * pAmp;
        gPf -= n * dot(gPf, n);
        n = normalize(n - gPf);
        cavOcc = clamp(cavOcc * (0.83 + 0.21 * pf0), 0.14, 1.0);
      }

      // Moist tarsal eyelid-margin tear-film strip & pink medial-canthus lacrimal caruncle transition!
      float tarsalWet = exp(-pow((aduF - 0.058) / 0.028, 2.0)) * exp(-pow((vUv.y - 0.556) / 0.0075, 2.0)) * (1.0 - lipMask);
      float caruncleM = exp(-pow((aduF - 0.026) / 0.0085, 2.0)) * exp(-pow((vUv.y - 0.562) / 0.0080, 2.0)) * (1.0 - lipMask);
      float lidWetAmt = clamp(tarsalWet * 0.72 + caruncleM * 0.90, 0.0, 1.0);
      if (caruncleM > 0.03) {
        baseCol = mix(baseCol, baseCol * vec3(1.10, 0.62, 0.64) + vec3(0.022, 0.004, 0.006), caruncleM * 0.58);
      }

      // Thin auricular & nasal-ala translucent SSS boost via BFAC0001 UV region!
      float earThinUv = smoothstep(0.21, 0.25, aduF) * smoothstep(0.40, 0.46, vUv.y) * (1.0 - smoothstep(0.58, 0.64, vUv.y));
      float noseAlaUv = exp(-pow(aduF / 0.038, 2.0)) * exp(-pow((vUv.y - 0.470) / 0.035, 2.0));

      // Stage 4.37 + Phase G6 Cristae-vs-Sulci Specular Contrast + Geriatric Xerotic Matte-Crepe vs Bony Parchment!
      // Raised epidermal cristae domes catch crisp oily glints while microscopic sulci grooves & outer lips stay matte!
      float poreRoughBoost = (1.0 - cavOcc) * (1.0 - lipWet * 0.85);
      float cristaSharp = smoothstep(0.72, 0.96, cavOcc) * (1.0 - lipDry * 0.90);
      float gerBonyFace = clamp(zUpper * 0.85 + noseAlaUv * 0.65, 0.0, 1.0);
      float gerMatteAdd = gerElF * mix(0.15, 0.03, gerBonyFace) * (1.0 - lipWet);
      skinSpecOcc    = mix(cavOcc, 1.0, lidWetAmt * 0.85);
      skinDualMix    = mix(0.72, 0.58, gerElF);
      // Velvety-satin physiological skin roughness (0.30-0.46 cheeks/forehead -> kills silicone/porcelain forehead shine!)
      rough          = clamp(mix(0.46, 0.29, mapSeb) + 0.16 * poreRoughBoost + gerMatteAdd - 0.03 * cristaSharp - 0.10 * sweatS + 0.10 * lipDry - 0.16 * lipWet - 0.24 * lidWetAmt, 0.06, 0.74);
      skinDualRough2 = clamp(mix(0.74, 0.56, mapSeb) + 0.06 * ageEl + 0.10 * gerElF + 0.09 * poreRoughBoost + 0.04 * lipDry - 0.24 * lipWet - 0.28 * lidWetAmt, 0.18, 0.90);
      coat           = max(coat, lidWetAmt * 0.78);
      coatRough      = mix(coatRough, 0.032, lidWetAmt);
      sss            = clamp(mix(0.90, 0.48, clamp(mel * 2.1, 0.0, 1.0)) * (1.0 - 0.18 * ageEl - 0.12 * gerElF) +
                             0.18 * earThinUv + 0.14 * noseAlaUv + 0.09 * lipMask, 0.28, 0.98);
      coat           = clamp(0.014 + 0.068 * mapSeb * (1.0 - 0.58 * gerElF) + 0.06 * lipDry + 0.66 * lipWet + 0.34 * sweatS, 0.010, 0.78) * cavOcc;
      coatRough      = clamp(mix(0.36, 0.19, mapSeb) + 0.12 * poreRoughBoost + 0.10 * gerElF + 0.06 * lipDry - 0.16 * lipWet - 0.09 * sweatS, 0.055, 0.60);
      f0Scalar       = 0.028;
      skinPeachFuzz  = mix(0.24, 0.11, isMaleS * 0.42 + sweatS * 0.58) * (1.0 - lipMask * 0.92);
      skinPeachCol   = mix(vec3(1.00, 0.91, 0.85), vec3(0.76, 0.58, 0.48), clamp(mel * 2.1, 0.0, 1.0));
      epimysSheen    = 0.0;
      sssTint        = mix(vec3(0.99, 0.26, 0.14), vec3(0.74, 0.24, 0.10), clamp(mel * 2.2, 0.0, 1.0));
      sssTint        = mix(sssTint, vec3(0.99, 0.18, 0.16), lipMask * 0.55);
      sssTint        = mix(sssTint, vec3(0.88, 0.64, 0.18), jaund * 0.45);
      sssTint        = mix(sssTint, vec3(0.45, 0.36, 0.62), cyano * 0.45);
    } else {
      // Path B: Upgraded Analytical 3D Body / Limb / Hand / Foot Skin PBR
      // Convex Voronoi `Cristae Cutis` micro-domes + sharp `Sulci Cutis` grooves + Micro-Cavity Specular Occlusion
      // + dorsal hand/forearm subdermal venous marbling + height-invariant areola + Jimenez Dual-Lobe Specular!
      float pxS      = length(fwidth(vRestPos));
      float fadePore = 1.0 - smoothstep(0.00035, 0.0022, pxS);
      float fadeLine = 1.0 - smoothstep(0.00075, 0.0040, pxS);

      float macS  = fbm3(vRestPos * 14.0 + vec3(2.1, 4.7, 1.3));
      float mesoS = fbm3(vRestPos * 58.0 + vec3(6.3, 1.9, 5.1));
      float fineS = fbm3(vRestPos * 195.0 + vec3(1.7, 8.2, 3.4));
      vec3 wSk = vec3(macS, mesoS, fineS) - 0.5;

      // Primary epidermal rhomboid cristae cutis domes & sharp sulci cutis (~1.2 mm) + fine secondary pores (~0.45 mm)
      float cellPri = voronoiEdge3(vRestPos * 420.0 + wSk * 0.55);
      float cellPor = voronoiEdge3(vRestPos * 1120.0 + wSk * 0.42);
      float sulcus  = (1.0 - smoothstep(0.015, 0.16, cellPri)) * fadeLine;
      float porePit = (1.0 - smoothstep(0.015, 0.13, cellPor)) * fadePore;
      float cristaDome = sqrt(clamp(cellPri * 1.45, 0.0, 1.0)) * fadeLine;
      float crepe = sin(vRestPos.y * 440.0 + vRestPos.x * 160.0 + macS * 7.5) * 0.5 + 0.5;
      // Geriatric 75-95y dermatoporosis: cross-hatched parchment crepe-paper micro-network (lambda ~ 1.8-4.0 mm)
      float gerEl = smoothstep(0.50, 1.0, ageEl);
      float crepeCross = sin(vRestPos.x * 620.0 - vRestPos.y * 290.0 + mesoS * 6.2) * 0.5 + 0.5;
      float crepeNet = (1.0 - abs(crepe * 2.0 - 1.0)) * 0.55 + (1.0 - abs(crepeCross * 2.0 - 1.0)) * 0.45;
      float cavOcc = clamp(1.0 - sulcus * (0.36 + 0.22 * ageEl) - porePit * 0.42 - crepeNet * (0.28 * gerEl) * fadeLine, 0.22, 1.0);

      // Regional anatomical pigmentation, dorsal hand/forearm/leg subdermal veins, bony parchment sheen & areola!
      float axS = abs(vRestPos.x);
      float sunZone = clamp(smoothstep(0.95, 1.38, vRestPos.y) * smoothstep(-0.04, 0.14, vRestPos.z + 0.06)
                          + smoothstep(0.17, 0.28, axS) * smoothstep(0.84, 1.25, vRestPos.y), 0.0, 1.0);
      float kneeW  = exp(-pow((vRestPos.y - 0.48) / 0.065, 2.0)) * smoothstep(0.02, 0.08, vRestPos.z);
      float elbowW = exp(-pow((vRestPos.y - 1.04) / 0.060, 2.0)) * smoothstep(0.18, 0.27, axS);
      float bonyTension = clamp(kneeW + elbowW + exp(-pow((vRestPos.y - 1.41) / 0.032, 2.0)) * smoothstep(0.03, 0.10, vRestPos.z)
                              + smoothstep(0.12, 0.46, vRestPos.y) * (1.0 - smoothstep(0.46, 0.52, vRestPos.y)) * smoothstep(0.03, 0.09, vRestPos.z) * 0.75, 0.0, 1.0);
      // Stage 4.25 Anatomically Localized Tortuous Branching Subdermal Veins (forearms, dorsal hands, upper chest,
      // thighs, popliteal fossae, calves & dorsal feet — sharpened under thinned dermatoporotic dermis!)
      float vField1 = abs(fbm3(vRestPos * 34.0 + wSk * 2.4 + vec3(1.4, 3.8, 2.2)) - 0.50);
      float vField2 = abs(fbm3(vRestPos * 76.0 - wSk * 1.8 + vec3(7.1, 1.9, 5.6)) - 0.50);
      float veinTrunk = 1.0 - smoothstep(0.008, 0.036 + 0.014 * gerEl, vField1);
      float veinTwig  = (1.0 - smoothstep(0.006, 0.024, vField2)) * (0.45 + 0.55 * gerEl);
      float armHandZ  = smoothstep(0.19, 0.30, axS) * smoothstep(0.62, 1.02, vRestPos.y) * (1.0 - smoothstep(1.10, 1.24, vRestPos.y));
      float legFootZ  = (1.0 - smoothstep(0.76, 0.90, vRestPos.y)) * (0.55 + 0.45 * smoothstep(0.40, 0.58, vRestPos.y));
      float chestZ    = smoothstep(1.14, 1.32, vRestPos.y) * smoothstep(0.04, 0.14, vRestPos.z) * 0.40;
      float veinZone  = clamp(armHandZ + chestZ + legFootZ * (0.22 + 0.78 * gerEl), 0.0, 1.0);
      float subVein   = clamp(veinTrunk * 0.85 + veinTwig * 0.45, 0.0, 1.0) * smoothstep(0.32, 0.78, mesoS) * veinZone * clamp(1.12 - mel * 3.2, 0.0, 1.0);

      float regionalMel = mel * (0.94 + 0.12 * macS + 0.08 * sunZone + 0.10 * (kneeW + elbowW));
      float fNoise1 = noise3(vRestPos * 235.0 + vec3(4.2, 9.1, 2.7));
      float fNoise2 = noise3(vRestPos * 510.0 + vec3(8.5, 1.3, 6.4));
      float fClust  = fbm3(vRestPos * 36.0 + vec3(1.9, 6.2, 3.8));
      float freckMask = smoothstep(0.60 - 0.14 * freck, 0.80 - 0.08 * freck, fNoise1 * 0.56 + fNoise2 * 0.44)
                      * smoothstep(0.30, 0.72, fClust) * freck * (0.34 + 0.66 * sunZone) * clamp(1.12 - mel * 3.8, 0.0, 1.0);

      float hRefY = (uHasCraniumSutures >= 1 && uHeadCenter.y > 1.25) ? uHeadCenter.y : 1.64;
      float arX = mix(0.0702 + 0.0055 * gerEl, 0.0619, isMaleS) * hRefY;
      float arY = (mix(0.7596, 0.7767, isMaleS) - (1.0 - isMaleS) * (0.014 * ageEl + 0.036 * gerEl)) * hRefY;
      float arR = mix(0.020 + 0.004 * gerEl, 0.011, isMaleS);
      float arDist = length(vec2((axS - arX) / arR, (vRestPos.y - arY) / arR));
      float areolaMask = (1.0 - smoothstep(0.64, 1.12, arDist)) * smoothstep(0.060, 0.120, vRestPos.z) * smoothstep(0.25, 0.72, nGeo.z);

      // Stage 4.38 Seamless Neck-to-Face Chromophore & 2-8 mm Dermal Mottling Continuity (kills chin-to-neck seam!)
      float mottleHbB  = fbm3(vRestPos * 64.0 + vec3(2.3, 4.1, 1.7)) - 0.5;
      float mottleMelB = fbm3(vRestPos * 42.0 + vec3(7.1, 1.9, 5.4)) - 0.5;
      float neckZone   = smoothstep(1.36, 1.46, vRestPos.y);
      float fairVisB   = clamp(1.05 - mel * 2.2, 0.22, 1.0);
      float hbEff = clamp(hbLvl * (0.88 + 0.24 * mesoS + 0.28 * flushS + 0.14 * smoothstep(1.18, 1.48, vRestPos.y)) * (1.0 - 0.22 * gerEl) + mottleHbB * 0.14, 0.08, 1.18);
      // Phase G7 Photo-Calibrated Two-Zone UV Exposure Collar Contrast (sheltered torso/breasts/thighs = stark cool milky-ivory
      // vs chronically sun-exposed forearms/hands, anterior neck V-zone & lower shins/ankles = weathered olive-ochre-brown!)
      float uvForearmHand = smoothstep(0.18, 0.27, axS) * smoothstep(0.58, 1.12, vRestPos.y) * (1.0 - smoothstep(1.14, 1.24, vRestPos.y));
      float uvNeckV = smoothstep(1.37, 1.46, vRestPos.y) * smoothstep(0.01, 0.08, vRestPos.z) * (1.0 - smoothstep(0.06, 0.11, axS));
      float uvLowerShin = smoothstep(0.04, 0.12, vRestPos.y) * (1.0 - smoothstep(0.32, 0.44, vRestPos.y));
      float uvBodyExp = clamp(uvForearmHand * 0.92 + uvNeckV * 0.85 + uvLowerShin * 0.65, 0.0, 1.0);
      vec3 paleIvory  = vec3(0.89, 0.84, 0.79);  // Stark cool milky-ivory parchment on sheltered chest/belly/thighs!
      vec3 solarOchre = vec3(0.73, 0.61, 0.44);  // Weathered olive-ochre-brown on sun-exposed forearms/hands/neck/shins!
      vec3 gerRef     = mix(paleIvory, solarOchre, clamp(uvBodyExp * 0.84 + macS * 0.16, 0.0, 1.0));
      vec3 dermisRef  = mix(vec3(0.89, 0.75, 0.67), gerRef, gerEl * 0.86);
      vec3 melAtten   = exp(-vec3(3.45, 5.15, 6.95) * max(0.006, regionalMel + mottleMelB * 0.015) - vec3(0.55, 1.45, 2.65) * pheo);
      vec3 hbAtten    = exp(-vec3(0.075, 0.36, 0.46) * hbEff);
      vec3 skinCol    = dermisRef * melAtten * hbAtten;
      // Match Path A lower-face subtle olive-ivory undertone across upper neck so jaw-to-neck transition is invisible!
      skinCol *= mix(vec3(1.0), vec3(0.968, 0.988, 0.982), neckZone * (0.55 + 0.25 * isMaleS) * fairVisB);
      // Retiform cutis-marmorata-like spatial mottling + reddish-knobby bony patellar blush + shin venous stasis (90y!)
      if (gerEl > 0.05) {
        float retMot = smoothstep(0.22, 0.80, fbm3(vRestPos * 32.0 + vec3(3.7, 9.1, 4.4)));
        skinCol *= mix(0.89, 1.07, retMot * gerEl);
        // Subtle reddish-pink bony patellar prominence blush contrasting against pale mottled legs
        skinCol = mix(skinCol, skinCol * vec3(1.07, 0.93, 0.91), kneeW * gerEl * 0.42);
        // Chronic lower-shin/ankle venous stasis mottling & dark reticular venules in 85-95y!
        float gerShinV = (1.0 - smoothstep(0.006, 0.034, vField2)) * uvLowerShin * gerEl;
        skinCol = mix(skinCol, vec3(0.24, 0.20, 0.26), clamp(gerShinV * 0.46, 0.0, 0.46));
        skinCol = mix(skinCol, skinCol * vec3(0.86, 0.78, 0.70), uvLowerShin * smoothstep(0.45, 0.85, macS) * gerEl * 0.36);
      }
      // Anterior neck vertical platysmal cords (3-6 mm raised cords, 15-30 mm spacing) in geriatric 75-95y subjects!
      float platCord = 0.0;
      if (gerEl > 0.08 && vRestPos.y > 1.38 && vRestPos.y < 1.54 && vRestPos.z > 0.01 && axS < 0.055) {
        float neckW = smoothstep(1.38, 1.42, vRestPos.y) * (1.0 - smoothstep(1.50, 1.54, vRestPos.y))
                    * (1.0 - smoothstep(0.025, 0.055, axS));
        platCord = (exp(-pow((axS - 0.012) / 0.0042, 2.0)) + exp(-pow((axS - 0.027) / 0.0048, 2.0))) * neckW * gerEl;
        skinCol *= (1.0 - 0.10 * platCord);
      }

      vec3 blushTint = skinCol * vec3(1.06, 0.87, 0.84);
      skinCol = mix(skinCol, blushTint, smoothstep(0.44, 0.82, macS * 0.55 + mesoS * 0.45) * (0.22 + 0.26 * flushS) * clamp(1.0 - mel * 1.8, 0.15, 1.0));
      skinCol = mix(skinCol, mix(skinCol * vec3(0.84, 0.94, 0.98), vec3(0.14, 0.24, 0.28), gerEl * 0.38), subVein * (0.22 + 0.30 * gerEl));
      vec3 freckCol  = skinCol * vec3(0.76, 0.54, 0.38);
      skinCol = mix(skinCol, freckCol, freckMask * 0.68);
      vec3 areolaCol = skinCol * mix(mix(vec3(0.76, 0.55, 0.52), vec3(0.86, 0.76, 0.70), gerEl * 0.65),
                                     vec3(0.58, 0.46, 0.40), clamp(mel * 2.5, 0.0, 1.0));
      skinCol = mix(skinCol, areolaCol, areolaMask * (0.58 - 0.16 * gerEl));
      skinCol = mix(skinCol, skinCol * vec3(1.06, 0.94, 0.44) + vec3(0.03, 0.02, 0.0), jaund * 0.78);
      skinCol = mix(skinCol, skinCol * vec3(0.72, 0.78, 1.04) + vec3(0.0, 0.008, 0.032), cyano * 0.65);

      // Stage 4.31 Living-Body 55-Disease Cutaneous Phenotypes (Psoriasis plaques, Cushing striae, Addison bronze, Stasis/Edema!)
      float disPso  = clamp(uDiseaseSkin.x, 0.0, 1.0);
      float disStr  = clamp(uDiseaseSkin.y, 0.0, 1.0);
      float disAdd  = clamp(uDiseaseSkin.z, 0.0, 1.0);
      float disEdm  = clamp(uDiseaseSkin.w, 0.0, 1.0);
      float psoMaskOut = 0.0;
      float edmShineOut = 0.0;
      if (disPso > 0.02) {
        // Well-demarcated raised salmon-red plaques topped with silvery-white micaceous scale on extensor elbows/knees/shins/forearms
        float extZone = clamp(elbowW * 1.35 + kneeW * 1.35
                            + smoothstep(0.18, 0.26, axS) * smoothstep(0.82, 1.18, vRestPos.y) * 0.58
                            + smoothstep(0.12, 0.46, vRestPos.y) * (1.0 - smoothstep(0.46, 0.54, vRestPos.y)) * 0.65, 0.0, 1.0);
        float pBlob   = smoothstep(0.56 - 0.10 * disPso, 0.64 - 0.08 * disPso, fbm3(vRestPos * 26.0 + vec3(4.1, 7.2, 2.8)));
        float pScale  = smoothstep(0.42, 0.76, fbm3(vRestPos * 125.0 + vec3(9.3, 1.7, 5.4)));
        float pM      = pBlob * extZone * disPso;
        vec3 pBase    = mix(vec3(0.52, 0.14, 0.14), vec3(0.86, 0.85, 0.84), pScale * 0.78);
        skinCol       = mix(skinCol, pBase, clamp(pM * 0.92, 0.0, 0.92));
        psoMaskOut    = pM;
      }
      if (disStr > 0.02) {
        // Cushing violaceous vertical/oblique abdominal & flank striae rubrae (`y in [0.84..1.14], z > 0.01, ax < 0.18`)
        float strZone = smoothstep(0.84, 0.91, vRestPos.y) * (1.0 - smoothstep(1.08, 1.15, vRestPos.y))
                      * (1.0 - smoothstep(0.11, 0.18, axS)) * smoothstep(0.01, 0.06, vRestPos.z);
        float strWave = pow(max(0.0, sin(vRestPos.x * 215.0 + macS * 4.5 + vRestPos.y * 18.0)), 6.0);
        float strEnv  = smoothstep(0.32, 0.72, fbm3(vRestPos * 18.0 + vec3(2.2, 8.8, 1.4)));
        float strM    = strWave * strEnv * strZone * disStr;
        skinCol       = mix(skinCol, mix(skinCol * vec3(0.70, 0.34, 0.46), vec3(0.38, 0.11, 0.22), 0.58), clamp(strM * 0.78, 0.0, 0.78));
      }
      if (disAdd > 0.02) {
        // Addison diffuse bronze hyperpigmentation accentuated on joints, knuckles & neck creases
        float addAcc = 1.0 + 0.55 * clamp(kneeW + elbowW + smoothstep(1.38, 1.50, vRestPos.y) * 0.65, 0.0, 1.0);
        skinCol *= exp(-vec3(0.45, 0.78, 1.18) * (disAdd * 0.42 * addAcc));
      }
      if (disEdm > 0.02) {
        // Lower-limb venous stasis hemosiderin-ochre discoloration + dilated ankle/shin varicosities + tense shiny edema!
        float gaiterZ = smoothstep(0.06, 0.12, vRestPos.y) * (1.0 - smoothstep(0.30, 0.42, vRestPos.y));
        float stasis  = gaiterZ * (0.45 + 0.55 * macS) * disEdm;
        float varic   = (1.0 - smoothstep(0.008, 0.042, vField1)) * gaiterZ * disEdm;
        skinCol = mix(skinCol, skinCol * vec3(0.76, 0.56, 0.46), clamp(stasis * 0.65, 0.0, 0.65));
        skinCol = mix(skinCol, vec3(0.16, 0.14, 0.28), clamp(varic * 0.58, 0.0, 0.58));
        edmShineOut = gaiterZ * disEdm;
      }
      // Stage 4.25 + Phase G4 3D Geriatric Dermatoporosis Dyschromia & Lesion Field:
      //   - 3-tone ragged-border solar lentigines (pale ochre, caramel, deep sepia)
      //   - Raised "stuck-on" waxy seborrheic keratoses (trunk, back, upper chest, temples/forearms)
      //   - Valved nodular 3D tortuous subdermal veins + Kaya-Saurat stellate pseudoscars + Bateman purpura + cherry angiomas!
      float lentWarp = (mesoS - 0.5) * 0.24 + (fineS - 0.5) * 0.14;
      float ageSpotA = smoothstep(0.75 - 0.08 * gerEl, 0.90, fNoise1 * 0.62 + macS * 0.38 + lentWarp) * ageEl * (0.35 * gerEl + sunZone);
      float ageSpotB = smoothstep(0.82 - 0.06 * gerEl, 0.94, fNoise2 * 0.58 + mesoS * 0.42 - lentWarp) * gerEl * (0.30 + 0.70 * sunZone);
      skinCol = mix(skinCol, skinCol * vec3(0.76, 0.60, 0.43), ageSpotA * (0.30 + 0.24 * gerEl));
      skinCol = mix(skinCol, skinCol * vec3(0.56, 0.40, 0.26), ageSpotB * 0.44);
      float sebKMask = 0.0;
      float veinElev = 0.0;
      if (gerEl > 0.05) {
        float ighSpot = smoothstep(0.84, 0.94, noise3(vRestPos * 195.0 + vec3(11.4, 3.7, 8.2))) * gerEl;
        skinCol = mix(skinCol, min(vec3(0.92), skinCol * 1.18 + vec3(0.06)), ighSpot * 0.48);
        // Phase G4 Raised 3D Seborrheic Keratoses (rare waxy "stuck-on" plaques w/ pseudo-comedo pits, 70-95y!)
        float skZone = smoothstep(0.86, 1.44, vRestPos.y) * (0.55 + 0.45 * smoothstep(0.02, 0.08, -vRestPos.z));
        float skField = noise3(vRestPos * 74.0 + vec3(5.3, 13.7, 2.9));
        float skCore = smoothstep(0.905, 0.955, skField + (fineS - 0.5) * 0.06) * skZone * smoothstep(0.20, 0.95, gerEl);
        float skPit = smoothstep(0.68, 0.88, noise3(vRestPos * 580.0 + vec3(1.1, 7.3, 4.9)));
        sebKMask = skCore;
        vec3 skCol = mix(vec3(0.36, 0.24, 0.14), vec3(0.18, 0.12, 0.075), skPit * 0.65);
        skinCol = mix(skinCol, skCol, clamp(skCore * 0.82, 0.0, 0.82));
        // Phase G4 Valved Nodular 3D Tortuous Subdermal Veins on forearms, dorsal hands, shins & dorsal feet!
        float vValve = 1.0 + 0.52 * pow(max(0.0, sin(vRestPos.y * 195.0 + vRestPos.x * 165.0 + mesoS * 4.2)), 4.0);
        veinElev = subVein * vValve * gerEl * (0.65 + 0.35 * armHandZ);
        // Stellate porcelain-white pseudoscars on sun-damaged geriatric forearms & dorsal hands
        float fragZone = clamp(armHandZ + smoothstep(0.10, 0.44, vRestPos.y) * (1.0 - smoothstep(0.44, 0.52, vRestPos.y)) * smoothstep(0.02, 0.08, vRestPos.z), 0.0, 1.0);
        float starA = 1.0 - smoothstep(0.0, 0.045, abs(sin((vRestPos.y + vRestPos.x * 1.1) * 185.0 + mesoS * 4.5)));
        float starB = 1.0 - smoothstep(0.0, 0.045, abs(sin((vRestPos.y - vRestPos.x * 1.2) * 195.0 - mesoS * 4.0)));
        float stellate = (starA * starB) * smoothstep(0.78, 0.92, noise3(vRestPos * 68.0 + vec3(4.2, 12.1, 3.3))) * fragZone * gerEl;
        skinCol = mix(skinCol, vec3(0.93, 0.90, 0.87), stellate * 0.62);
        // Bateman senile purpura (violaceous-hemosiderin ecchymoses strictly on fragile forearms/hands/shins)
        float purpN = fbm3(vRestPos * 38.0 + vec3(8.3, 2.7, 11.9));
        float purpCore = smoothstep(0.79, 0.88, purpN) * fragZone * gerEl;
        float purpHalo = smoothstep(0.72, 0.81, purpN) * (1.0 - purpCore) * fragZone * gerEl;
        skinCol = mix(skinCol, mix(skinCol * vec3(0.76, 0.66, 0.42), vec3(0.28, 0.12, 0.18), 0.65), purpCore * 0.52);
        skinCol = mix(skinCol, skinCol * vec3(0.88, 0.78, 0.54), purpHalo * 0.28);
        float angioma = smoothstep(0.945, 0.985, noise3(vRestPos * 290.0 + vec3(2.9, 14.1, 6.3))) * gerEl * smoothstep(0.75, 1.42, vRestPos.y);
        skinCol = mix(skinCol, vec3(0.36, 0.025, 0.035), angioma * 0.75);
      }

      // Warm ochre-umber dermal deepening inside physical geriatric XPBD fold troughs (`bakedAo < 0.72`)!
      float foldPocket = (1.0 - smoothstep(0.42, 0.78, bakedAo)) * gerEl;
      skinCol *= mix(vec3(1.0), vec3(0.88, 0.80, 0.74), foldPocket * 0.45);

      // Phase G7 + G8 Photo-Calibrated 90y Regional Micro-Crease & Stasis Atlas (calibrated across all 22 clinical views!):
      //   - Longitudinal arm crepe curtains + stacked horizontal abdominal pleats
      //   - 15-20 crisp curved suprapatellar micro-pleats (~2.8 mm) directly above bony patella
      //   - Anterior ankle horizontal talar accordion creases + posterior elbow olecranon radial rings
      //   - Oblique gluteal-to-posterior-thigh fan creases + vertical medial-thigh crepe curtain
      //   - Dorsal finger PIP/DIP concentric knuckle-fold rings + purplish-gray dorsal foot stasis + chalky heel rim!
      float armCrepeZ = smoothstep(0.17, 0.23, axS) * smoothstep(0.68, 1.32, vRestPos.y) * gerEl;
      float abdPleatZ = smoothstep(0.84, 0.92, vRestPos.y) * (1.0 - smoothstep(1.14, 1.24, vRestPos.y))
                      * (1.0 - smoothstep(0.10, 0.16, axS)) * smoothstep(0.02, 0.08, vRestPos.z) * gerEl;
      float supPatZ   = smoothstep(0.492, 0.512, vRestPos.y) * (1.0 - smoothstep(0.556, 0.585, vRestPos.y))
                      * smoothstep(0.015, 0.062, vRestPos.z) * smoothstep(0.025, 0.065, axS) * gerEl;
      float ankleZ    = smoothstep(0.055, 0.078, vRestPos.y) * (1.0 - smoothstep(0.135, 0.165, vRestPos.y))
                      * smoothstep(0.005, 0.045, vRestPos.z) * gerEl;
      float elbRingZ  = exp(-pow((vRestPos.y - 1.035) / 0.036, 2.0)) * smoothstep(0.18, 0.25, axS)
                      * smoothstep(0.005, 0.045, -vRestPos.z) * gerEl;
      float glutFanZ  = smoothstep(0.68, 0.74, vRestPos.y) * (1.0 - smoothstep(0.82, 0.88, vRestPos.y))
                      * smoothstep(0.020, 0.065, -vRestPos.z) * (1.0 - smoothstep(0.13, 0.19, axS)) * gerEl;
      float medThZ    = smoothstep(0.54, 0.60, vRestPos.y) * (1.0 - smoothstep(0.74, 0.80, vRestPos.y))
                      * (1.0 - smoothstep(0.055, 0.095, axS)) * gerEl;
      float knuckZ    = smoothstep(0.24, 0.30, axS) * smoothstep(0.60, 0.66, vRestPos.y)
                      * (1.0 - smoothstep(0.76, 0.82, vRestPos.y)) * gerEl;
      float footStasZ = (1.0 - smoothstep(0.095, 0.155, vRestPos.y)) * smoothstep(0.012, 0.032, vRestPos.y) * gerEl;
      float heelKerZ  = (1.0 - smoothstep(0.040, 0.072, vRestPos.y)) * smoothstep(0.028, 0.062, -vRestPos.z) * gerEl;

      float longArmFold = (1.0 - abs(sin(vRestPos.x * 380.0 + vRestPos.z * 260.0 + macS * 5.0))) * armCrepeZ;
      float horzAbdFold = (1.0 - abs(sin(vRestPos.y * 235.0 + macS * 4.2))) * abdPleatZ;
      float supPatFold  = (1.0 - abs(sin((vRestPos.y + 0.06 * axS * axS) * 1950.0 + macS * 3.2))) * supPatZ;
      float ankleFold   = (1.0 - abs(sin(vRestPos.y * 1280.0 + mesoS * 3.4))) * ankleZ;
      float elbRingFold = (1.0 - abs(sin(length(vec2(vRestPos.y - 1.035, vRestPos.z + 0.04)) * 1050.0 + macS * 2.5))) * elbRingZ;
      float glutFanFold = (1.0 - abs(sin((vRestPos.y + 0.28 * axS) * 420.0 + macS * 3.8))) * glutFanZ;
      float medThFold   = (1.0 - abs(sin(vRestPos.z * 540.0 + vRestPos.x * 460.0 + macS * 4.0))) * medThZ;
      float knuckFold   = (1.0 - abs(sin(vRestPos.y * 1450.0 + mesoS * 3.0))) * knuckZ;
      float g8FoldDark  = clamp(longArmFold * 0.16 + horzAbdFold * 0.18 + supPatFold * 0.17 + ankleFold * 0.18
                              + elbRingFold * 0.16 + glutFanFold * 0.16 + medThFold * 0.14 + knuckFold * 0.17, 0.0, 0.30);
      skinCol *= (1.0 - g8FoldDark);
      // Darker purplish-gray stasis tint on dorsal feet/ankles + dry chalky-ivory hyperkeratotic heel rim!
      skinCol = mix(skinCol, skinCol * vec3(0.76, 0.70, 0.74), footStasZ * (0.48 + 0.24 * macS));
      skinCol = mix(skinCol, vec3(0.84, 0.81, 0.74), heelKerZ * (0.42 + 0.36 * fineS));
      baseCol = skinCol * mix(0.92, 1.02, cavOcc);

      // Analytical 3D convex cristae + concave pore + geriatric cross-crepe + platysmal cords + Phase G8 creases + valved veins & keratoses!
      float eSp = 0.0009;
      float g8ReliefH0 = supPatFold * 0.30 + ankleFold * 0.30 + elbRingFold * 0.28 + glutFanFold * 0.30 + medThFold * 0.24 + knuckFold * 0.28;
      float h0 = cristaDome * 0.24 - sulcus * 0.38 - porePit * 0.44 + crepe * (0.14 * ageEl) + crepeNet * (0.34 * gerEl * fadeLine) + longArmFold * 0.38 + horzAbdFold * 0.36 + g8ReliefH0 + platCord * 0.36 + veinElev * 0.38 + sebKMask * 0.44;
      float hx = sqrt(clamp(voronoiEdge3((vRestPos + vec3(eSp, 0.0, 0.0)) * 420.0 + wSk * 0.55) * 1.45, 0.0, 1.0)) * 0.24 * fadeLine
               - (1.0 - smoothstep(0.015, 0.13, voronoiEdge3((vRestPos + vec3(eSp, 0.0, 0.0)) * 1120.0 + wSk * 0.42))) * 0.44 * fadePore
               + (1.0 - abs(sin((vRestPos.x + eSp) * 620.0 - vRestPos.y * 290.0 + mesoS * 6.2))) * (0.17 * gerEl * fadeLine)
               + (1.0 - abs(sin((vRestPos.x + eSp) * 380.0 + vRestPos.z * 260.0 + macS * 5.0))) * (0.38 * armCrepeZ)
               + (1.0 - abs(sin(vRestPos.z * 540.0 + (vRestPos.x + eSp) * 460.0 + macS * 4.0))) * (0.24 * medThZ)
               + (1.0 - smoothstep(0.008, 0.036 + 0.014 * gerEl, abs(fbm3((vRestPos + vec3(eSp, 0.0, 0.0)) * 34.0 + wSk * 2.4 + vec3(1.4, 3.8, 2.2)) - 0.50))) * (0.30 * veinZone * gerEl);
      float hy = sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eSp, 0.0)) * 420.0 + wSk * 0.55) * 1.45, 0.0, 1.0)) * 0.24 * fadeLine
               - (1.0 - smoothstep(0.015, 0.13, voronoiEdge3((vRestPos + vec3(0.0, eSp, 0.0)) * 1120.0 + wSk * 0.42))) * 0.44 * fadePore
               + (sin((vRestPos.y + eSp) * 440.0 + vRestPos.x * 160.0 + macS * 7.5) * 0.5 + 0.5) * (0.14 * ageEl + 0.22 * gerEl * fadeLine)
               + (1.0 - abs(sin((vRestPos.y + eSp) * 235.0 + macS * 4.2))) * (0.36 * abdPleatZ)
               + (1.0 - abs(sin(((vRestPos.y + eSp) + 0.06 * axS * axS) * 1950.0 + macS * 3.2))) * (0.30 * supPatZ)
               + (1.0 - abs(sin((vRestPos.y + eSp) * 1280.0 + mesoS * 3.4))) * (0.30 * ankleZ)
               + (1.0 - abs(sin(((vRestPos.y + eSp) + 0.28 * axS) * 420.0 + macS * 3.8))) * (0.30 * glutFanZ)
               + (1.0 - abs(sin((vRestPos.y + eSp) * 1450.0 + mesoS * 3.0))) * (0.28 * knuckZ)
               + (1.0 - smoothstep(0.008, 0.036 + 0.014 * gerEl, abs(fbm3((vRestPos + vec3(0.0, eSp, 0.0)) * 34.0 + wSk * 2.4 + vec3(1.4, 3.8, 2.2)) - 0.50))) * (0.30 * veinZone * gerEl);
      float hz = sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eSp)) * 420.0 + wSk * 0.55) * 1.45, 0.0, 1.0)) * 0.24 * fadeLine
               - (1.0 - smoothstep(0.015, 0.13, voronoiEdge3((vRestPos + vec3(0.0, 0.0, eSp)) * 1120.0 + wSk * 0.42))) * 0.44 * fadePore
               + (1.0 - abs(sin(vRestPos.x * 380.0 + (vRestPos.z + eSp) * 260.0 + macS * 5.0))) * (0.38 * armCrepeZ)
               + (1.0 - abs(sin(length(vec2(vRestPos.y - 1.035, (vRestPos.z + eSp) + 0.04)) * 1050.0 + macS * 2.5))) * (0.28 * elbRingZ)
               + (1.0 - abs(sin((vRestPos.z + eSp) * 540.0 + vRestPos.x * 460.0 + macS * 4.0))) * (0.24 * medThZ)
               + (1.0 - smoothstep(0.008, 0.036 + 0.014 * gerEl, abs(fbm3((vRestPos + vec3(0.0, 0.0, eSp)) * 34.0 + wSk * 2.4 + vec3(1.4, 3.8, 2.2)) - 0.50))) * (0.30 * veinZone * gerEl);
      vec3 gSkin = vec3(hx - h0, hy - h0, hz - h0) * (0.14 + 0.09 * ageEl + 0.20 * gerEl);
      gSkin -= n * dot(gSkin, n);
      n = normalize(n - gSkin * uRelief);

      skinSpecOcc    = cavOcc;
      skinDualMix    = 0.62;
      // Phase G4 Cigarette-Paper Bimodal Specular Split: taut translucent parchment over bone (0.27) vs dry xerotic matte in fold troughs (0.74)!
      float dryBaseR = mix(mix(0.42, 0.28, sebum), mix(0.73, 0.27, clamp(bonyTension + veinElev * 0.35, 0.0, 1.0)), gerEl);
      dryBaseR = mix(dryBaseR, 0.78, foldPocket * 0.65);
      dryBaseR = mix(dryBaseR, 0.48, sebKMask * 0.75);
      dryBaseR = mix(dryBaseR, 0.90, heelKerZ * 0.85);
      rough          = clamp(dryBaseR - 0.12 * sweatS + 0.26 * psoMaskOut - 0.14 * edmShineOut, 0.16, 0.94);
      skinDualRough2 = clamp(mix(0.70, 0.54, mesoS) + 0.07 * ageEl + 0.08 * gerEl - 0.12 * sweatS, 0.42, 0.86);
      sss            = clamp(mix(0.86, 0.46, clamp(mel * 2.1, 0.0, 1.0)) * (1.0 - 0.18 * ageEl - 0.28 * gerEl), 0.22, 0.94);
      coat           = clamp(0.025 + 0.055 * sebum * (1.0 - 0.68 * gerEl) + 0.14 * bonyTension * gerEl + 0.36 * sweatS, 0.015, 0.58) * cavOcc;
      coatRough      = clamp(mix(0.38, 0.22, sebum) + 0.08 * gerEl - 0.10 * sweatS, 0.10, 0.48);
      f0Scalar       = 0.028;
      skinPeachFuzz  = mix(0.18, 0.08, sweatS) + 0.08 * gerEl;
      skinPeachCol   = mix(vec3(0.98, 0.88, 0.82), vec3(0.74, 0.56, 0.46), clamp(mel * 2.2, 0.0, 1.0));
      epimysSheen    = 0.0;
      sssTint        = mix(vec3(0.99, 0.28, 0.15), vec3(0.72, 0.24, 0.11), clamp(mel * 2.2, 0.0, 1.0));
      sssTint        = mix(sssTint, vec3(0.88, 0.72, 0.56), gerEl * 0.42);
      sssTint        = mix(sssTint, vec3(0.88, 0.64, 0.18), jaund * 0.45);
      sssTint        = mix(sssTint, vec3(0.45, 0.36, 0.62), cyano * 0.45);
    }
)GLSL"
