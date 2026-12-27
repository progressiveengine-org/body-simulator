// SPDX-License-Identifier: AGPL-3.0-only
// Studio PBR fragment shader part 6/6: cavity AO tinting, studio presets, Penner-Borshukov skin SSS, Lagarde specular micro-occlusion, Chiang/Zinke hair BRDF & Jimenez SSSSS MRT output.
R"GLSL(  // Living muscle intermuscular clefts saturate toward deep burgundy; adipose toward honey-ochre;
  // skin uses direct gentle neutral-warm cavity attenuation (NEVER baseCol^2 * orange!) so eyelids & alae stay lifelike!
  vec3 musAoTint  = mix(vec3(0.38, 0.06, 0.08), vec3(0.48, 0.36, 0.36), isTendonLike);
  vec3 aoTint = mix(mix(boneAoTint, musAoTint, isMuscleMat), vec3(0.42, 0.17, 0.045), isAdiposeMat);
  float aoCurve = (isMuscleMat > 0.5 || isAdiposeMat > 0.5) ? pow(smoothstep(0.20, 0.98, bakedAo), 1.25) : smoothstep(0.18, 0.96, bakedAo);
  vec3 bakedAoCol = (isSkinMat > 0.5)
                        ? mix(vec3(0.48, 0.37, 0.33), vec3(1.0), aoCurve)
                        : mix(baseCol * aoTint, vec3(1.0), aoCurve);
  baseCol *= mix(vec3(1.0), bakedAoCol, aoStrengthMat);

  vec3 lKey  = normalize(uKeyDir);
  vec3 lFill = normalize(vec3(-lKey.z * 0.88 - lKey.x * 0.35, 0.24, lKey.x * 0.88 - lKey.z * 0.35));
  vec3 lRim  = normalize(vec3(-lKey.x * 0.78, 0.56, -lKey.z * 0.78));
  vec3 keyIrr, fillIrr, rimIrr;
  if (uLightPreset == 1) {
    keyIrr = vec3(3.10, 2.38, 1.56); fillIrr = vec3(0.36, 0.44, 0.58); rimIrr = vec3(1.35, 1.04, 0.68);
  } else if (uLightPreset == 2) {
    keyIrr = vec3(2.65, 2.82, 3.04); fillIrr = vec3(0.58, 0.70, 0.86); rimIrr = vec3(0.95, 1.15, 1.42);
  } else if (uLightPreset == 3) {
    keyIrr = vec3(2.45, 2.35, 2.20); fillIrr = vec3(0.74, 0.82, 0.94); rimIrr = vec3(1.05, 1.10, 1.18);
  } else if (uLightPreset == 4) {
    // Stage 4.38 35mm Kodak Portra Overcast Window Daylight: 6:1 directional modeling (warm key + cool sky shadow fill!)
    keyIrr = vec3(3.12, 3.02, 2.92); fillIrr = vec3(0.50, 0.60, 0.76); rimIrr = vec3(1.16, 1.24, 1.38);
  } else if (uLightPreset == 5) {
    keyIrr = vec3(3.45, 2.40, 1.46); fillIrr = vec3(0.56, 0.72, 1.04); rimIrr = vec3(1.75, 1.24, 0.70);
  } else if (uLightPreset == 6) {
    keyIrr = vec3(2.88, 2.76, 2.60); fillIrr = vec3(0.72, 0.58, 0.44); rimIrr = vec3(0.96, 1.10, 1.32);
  } else {
    keyIrr = vec3(3.04, 2.66, 2.20); fillIrr = vec3(0.42, 0.54, 0.74); rimIrr = vec3(1.12, 1.30, 1.62);
  }

  float rawNdv = dot(n, v);
  if (rawNdv < 0.05) n = normalize(n + v * (0.05 - rawNdv));
  float rawGeoNdv = dot(nGeo, v);
  vec3 nGeoSafe = (rawGeoNdv < 0.06) ? normalize(nGeo + v * (0.06 - rawGeoNdv)) : nGeo;

  vec2 shThick = evalShadowAndThickness(vWorldPos, nGeoSafe, lKey);
  float shadow = shThick.x;
  float thinness = pow(1.0 - shThick.y, 2.2);
  float ndlKey  = max(0.0, dot(n, lKey));
  float ndlFill = max(0.0, dot(n, lFill));
  float ndlRim  = max(0.0, dot(n, lRim));
  float ndv     = max(0.001, dot(n, v));

  float wrapKey = max(0.0, (dot(n, lKey) + sss * 0.85) / (1.0 + sss * 0.85));
  float termBand = max(0.0, wrapKey - ndlKey) * (0.28 + 0.72 * shadow);
  float backScatter = pow(clamp(dot(v, -lKey + n * 0.38), 0.0, 1.0), 3.0) * thinness * sss * (1.0 - shadow * 0.55);
  vec3 sssContrib = sssTint * (termBand * 0.48 * sss + backScatter * 0.58) * keyIrr;
  // Penner & Borshukov (2011) Pre-Integrated RGB Skin Subsurface Scattering (v117 AO-modulated):
  // Balanced RGB wrap coupled with Jimenez SSSSS & cavity `bakedAo` attenuation so deep concave eyelid sockets
  // and nostril alae NEVER glow salmon-orange while lit cheek/ear terminators stay warm and lifelike!
  if (vMat > 40.5 && vMat < 41.5) {
    float ndlRaw = dot(nGeoSafe, lKey);  // Geometric normal drives macro dermal scatter (blurs micro-pores in red!)
    float ndlMic = dot(n, lKey);
    float aoSss  = 0.16 + 0.84 * smoothstep(0.18, 0.92, bakedAo);
    vec3 wrapRgb = vec3(
        max(0.0, (ndlRaw + 0.40 * sss) / (1.0 + 0.40 * sss)),
        max(0.0, (mix(ndlRaw, ndlMic, 0.45) + 0.24 * sss) / (1.0 + 0.24 * sss)),
        max(0.0, (ndlMic + 0.13 * sss) / (1.0 + 0.13 * sss)));
    float termPeak = exp(-pow((ndlRaw - 0.06) / 0.34, 2.0)) * sss * (0.25 + 0.75 * shadow);
    // Warm subdermal hemoglobin transmittance along cast-shadow penumbra borders (eliminates dead gray shadow edges!)
    float penumBlood = 4.0 * shadow * (1.0 - shadow) * smoothstep(-0.10, 0.55, ndlRaw) * sss;
    vec3 bandRgb = max(vec3(0.0), wrapRgb - vec3(ndlKey)) * (0.28 + 0.72 * shadow);
    float fillWrap = max(0.0, (dot(nGeoSafe, lFill) + 0.34 * sss) / (1.0 + 0.34 * sss)) - ndlFill;
    vec3 softSssTint = mix(vec3(0.88, 0.56, 0.44), sssTint, 0.55);
    // Stage 4.37 Skin Realism 3.0 Thin-Cartilage Backlit SSS Translucency (Ear Helix + Nasal Alae + Tip -> warm crimson glow!)
    float earAdu = abs(vUv.x - 0.5);
    float hasFaceUvS = (uHasProcSkinMaps == 1 && (vUv.x + vUv.y) > 0.002) ? 1.0 : 0.0;
    float earThin = hasFaceUvS * smoothstep(0.220, 0.232, earAdu) * smoothstep(0.405, 0.450, vUv.y) * (1.0 - smoothstep(0.640, 0.685, vUv.y));
    float alaThin = hasFaceUvS * exp(-pow((earAdu - 0.022) / 0.022, 2.0)) * exp(-pow((vUv.y - 0.470) / 0.026, 2.0)) * 0.55;
    float thinZone = clamp(earThin + alaThin, 0.0, 1.0);
    float earTransKey = pow(clamp(dot(v, -lKey + nGeoSafe * 0.42), 0.0, 1.0), 2.2) * thinZone;
    float earTransRim = pow(clamp(dot(v, -lRim + nGeoSafe * 0.42), 0.0, 1.0), 2.0) * thinZone;
    vec3 earRubyCol   = mix(vec3(0.96, 0.22, 0.08), vec3(0.42, 0.10, 0.04), clamp(uSkinPigment.x * 2.2, 0.0, 1.0));
    sssContrib = ((bandRgb * mix(vec3(1.0), softSssTint, 0.44) * 0.44
                + softSssTint * (termPeak * 0.08 + penumBlood * 0.14 + backScatter * 0.48)) * keyIrr
                + softSssTint * max(0.0, fillWrap) * 0.16 * fillIrr
                + earRubyCol * (earTransKey * keyIrr * 0.58 + earTransRim * rimIrr * 0.76)) * aoSss;
  }

  vec3 f0 = mix(vec3(f0Scalar), baseCol, metallic);
  // Stage 4.32 (v133) Physical Cavity-Gated Fill, Grazing-Gated Rim & Lagarde (2014) Specular Micro-Occlusion:
  // Eliminates flat fill/rim wash and milky IBL reflection bleed inside nostrils, eyelids, lips, ears & hair roots!
  float fillVis = 0.30 + 0.70 * bakedAo;
  float rimVis  = (0.22 + 0.78 * bakedAo * bakedAo) * (0.38 + 0.62 * pow(1.0 - ndv, 1.30));
  vec3 specKey, specFill, specRim;
  if (anisoActive > 0.5) {
    // Re-orthogonalize fiber tangent after normal-map perturbation for exact energy-conserving Anisotropic GGX!
    vec3 tAp = anisoT - n * dot(anisoT, n);
    vec3 tA = (dot(tAp, tAp) > 1e-5) ? normalize(tAp) : normalize(anisoT);
    vec3 bA = normalize(cross(n, tA));
    specKey  = evalAnisoGGX(n, v, lKey,  tA, bA, anisoRoughT, anisoRoughB, f0) * keyIrr * shadow;
    specFill = evalAnisoGGX(n, v, lFill, tA, bA, anisoRoughT, anisoRoughB, f0) * fillIrr * (0.78 * fillVis);
    specRim  = evalAnisoGGX(n, v, lRim,  tA, bA, anisoRoughT, anisoRoughB, f0) * rimIrr  * rimVis;
  } else if (skinDualMix > 0.01) {
    // Jimenez (2015) Energy-Conserving Dual-Lobe Skin Specular (sharp oily sebum + broad velvety keratin)
    // modulated by physical micro-cavity specular occlusion (`skinSpecOcc`) so pores & sulci NEVER shine!
    vec3 kL1 = evalGGX(n, v, lKey, rough, f0);
    vec3 kL2 = evalGGX(n, v, lKey, skinDualRough2, f0);
    vec3 fL1 = evalGGX(n, v, lFill, rough, f0);
    vec3 fL2 = evalGGX(n, v, lFill, skinDualRough2, f0);
    vec3 rL1 = evalGGX(n, v, lRim, rough, f0);
    vec3 rL2 = evalGGX(n, v, lRim, skinDualRough2, f0);
    specKey  = mix(kL1, kL2, skinDualMix) * keyIrr * shadow * skinSpecOcc;
    specFill = mix(fL1, fL2, skinDualMix) * fillIrr * (0.75 * fillVis) * skinSpecOcc;
    specRim  = mix(rL1, rL2, skinDualMix) * rimIrr * rimVis * skinSpecOcc;
  } else {
    specKey  = evalGGX(n, v, lKey,  rough, f0) * keyIrr * shadow;
    specFill = evalGGX(n, v, lFill, rough, f0) * fillIrr * (0.75 * fillVis);
    specRim  = evalGGX(n, v, lRim,  rough, f0) * rimIrr  * rimVis;
  }
  vec3 coatSpec = (evalGGX(n, v, lKey, coatRough, vec3(0.04)) * keyIrr * shadow
                 + evalGGX(n, v, lFill, coatRough, vec3(0.04)) * fillIrr * (0.65 * fillVis)
                 + evalGGX(n, v, lRim, coatRough, vec3(0.04)) * rimIrr * (0.65 * rimVis)) * coat;

  vec3 nRefl = (anisoActive > 0.5) ? normalize(n - anisoB * (dot(anisoB, v) * 0.24)) : n;
  vec3 reflDir = reflect(-v, nRefl);
  vec3 iblDiff = evalStudioIBL(n, 0.96, lKey, uLightPreset);
  vec3 iblSpec = evalStudioIBL(reflDir, rough, lKey, uLightPreset);
  vec3 iblCoat = evalStudioIBL(reflect(-v, n), coatRough, lKey, uLightPreset);
  vec3 fresIbl = f0 + (max(vec3(1.0 - rough), f0) - f0) * pow(1.0 - ndv, 5.0);
  float fresCoat = (0.04 + 0.96 * pow(1.0 - ndv, 5.0)) * coat;
  float specOccIbl = clamp(pow(ndv + bakedAo, exp2(-16.0 * rough - 1.0)) - 1.0 + bakedAo, 0.0, 1.0);
  float coatOccIbl = clamp(pow(ndv + bakedAo, exp2(-16.0 * coatRough - 1.0)) - 1.0 + bakedAo, 0.0, 1.0);

  vec3 kDiff = (1.0 - fresIbl) * (1.0 - fresCoat * 0.40) * (1.0 - metallic);
  // Translucent pearlescent epimysial velvet sheen on soft tissue + Estevez-Kulla (2017) Charlie Microfiber Sheen on woven textiles!
  float isSoftTissue = step(35.5, vMat) * (1.0 - step(41.5, vMat));
  float isWovenCloth = step(187.5, vMat) * (1.0 - step(194.5, vMat));
  float sheenAmt = max(epimysSheen, 0.12 * isSoftTissue);
  vec3 sheenTint = (epimysSheen > 0.01) ? epimysCol : mix(vec3(0.94, 0.82, 0.78), sssTint, 0.35);
  vec3 sheenCol;
  if (isWovenCloth > 0.5 && sheenAmt > 0.01) {
    float clothSheenR = clamp(mix(0.54, 0.76, rough), 0.42, 0.86);
    float chKey  = evalCharlieSheen(n, v, lKey,  clothSheenR);
    float chFill = evalCharlieSheen(n, v, lFill, clothSheenR);
    float chRim  = evalCharlieSheen(n, v, lRim,  clothSheenR);
    float fuzzAo = 0.34 + 0.66 * bakedAo;
    sheenCol = sheenTint * sheenAmt * fuzzAo *
               (keyIrr * (chKey * (0.26 + 0.74 * shadow) * 0.44)
              + fillIrr * (chFill * 0.34 * fillVis)
              + rimIrr  * (chRim  * 0.68 * rimVis));
  } else {
    sheenCol = sheenTint * pow(1.0 - ndv, 3.1) * sheenAmt *
               (keyIrr * (0.30 + 0.70 * shadow) * 0.42 + rimIrr * 0.52 + fillIrr * 0.28) * (0.42 + 0.58 * bakedAo);
  }
  vec3 directDiff = (baseCol / PI) * (keyIrr * ndlKey * shadow + fillIrr * ndlFill * (0.78 * fillVis) + rimIrr * ndlRim * (0.44 * rimVis) + sssContrib);
  // Sculptural photographic key-hemisphere IBL occlusion & richer shadow depth (kills flat ambient clay look!)
  float iblShDiff = 0.72 + 0.28 * shadow;
  float iblShSpec = 0.58 + 0.42 * shadow;
  vec3 envDiff    = baseCol * iblDiff * (0.19 * bakedAo + 0.038) * iblShDiff;
  vec3 envSpec    = (iblSpec * fresIbl * specOccIbl + iblCoat * fresCoat * (0.42 * coatOccIbl)) * skinSpecOcc * iblShSpec;
  // Vellus Peach-Fuzz micro-hair Charlie retro-reflective grazing halo along cheeks, jawline & nasal ridge!
  if (skinPeachFuzz > 0.005) {
    float chFuzzKey = evalCharlieSheen(nGeoSafe, v, lKey, 0.62);
    float chFuzzRim = evalCharlieSheen(nGeoSafe, v, lRim, 0.56);
    float fuzzRim = pow(1.0 - ndv, 3.4) * skinPeachFuzz * (0.40 + 0.60 * bakedAo);
    float lightWrapF = clamp(dot(nGeoSafe, lKey) * 0.55 + 0.45, 0.15, 1.0);
    sheenCol += skinPeachCol * (
        fuzzRim * (keyIrr * lightWrapF * (0.24 + 0.76 * shadow) * 0.26 + rimIrr * 0.42 + fillIrr * 0.20)
      + (skinPeachFuzz * (0.45 + 0.55 * bakedAo)) * (keyIrr * chFuzzKey * (0.28 + 0.72 * shadow) * 0.14 + rimIrr * chFuzzRim * 0.24));
  }

  // Stage 4.8 (v117) Full Chiang (2016) R/TT/TRT + Zinke (2008) Dual Scattering Multi-Bounce Hair BRDF (> HairWorks!):
  // Evaluates longitudinal cuticle-shifted Gaussians M_p(theta_h), azimuthal Fresnel/transmission/caustic N_p(phi),
  // Beer-Lambert cortex absorption, and warm multi-bounce Dual Scattering across ALL 3 studio lights (Key, Fill, Rim)!
  vec3 hairSpecExtra = vec3(0.0);
  if (vMat > 185.5 && vMat < 187.5) {
    // Suppress isotropic GGX + flat Lambertian diffuse so physical fiber scattering governs energy cleanly
    specKey *= 0.06; specFill *= 0.05; specRim *= 0.05; envSpec *= 0.18; sheenCol *= 0.12;
    directDiff *= 0.24; envDiff *= 0.72;
    bool isGrayH = (vMat > 186.5);
    vec3 tH = normalize(anisoT);
    float hairBeta = clamp(mix(0.28, uHairParams.z, step(0.005, uHairColor.x + uHairColor.y + uHairColor.z)), 0.16, 0.48);
    float alphaRad = radians(clamp(mix(3.6, uHairParams.w, step(0.005, uHairColor.x + uHairColor.y + uHairColor.z)), 2.0, 6.0));
    float sinThO = clamp(dot(tH, v), -0.995, 0.995);
    float thO    = asin(sinThO);
    vec3 vPerp   = v - tH * sinThO;
    float vPerpL = max(1e-4, length(vPerp));
    vec3 hairAlb = isGrayH ? vec3(0.77, 0.75, 0.72) : clamp(baseCol * 1.55 + vec3(0.014), vec3(0.020), vec3(0.94));
    // Stage 4.35 + 4.37 Albedo-Aware Zinke (2008) Dual Scattering Deep Canopy Volume Optical Depth:
    // High-albedo platinum blonde, copper-ginger & silver strands preserve rich luminous multi-bounce glow in shadow
    // while dark brunette/black roots maintain deep velvet separation (eliminates dark-mud hair crush!).
    float hairVis = clamp(bakedAo, 0.0, 1.0);
    float albLuma = dot(hairAlb, vec3(0.2126, 0.7152, 0.0722));
    // Stage 4.39 Deeper Volumetric Canopy Self-Shadowing: richer root-to-crown sculptural separation + luminous backlit TT!
    float nDepth = mix(mix(2.65, 1.48, smoothstep(0.08, 0.52, albLuma)), 0.10, hairVis);
    vec3 aF      = clamp(sqrt(hairAlb) * 0.88 + vec3(0.05), vec3(0.05), vec3(0.95));
    vec3 tGlobal = pow(aF, vec3(nDepth * 0.62));
    float singleGate = smoothstep(0.10, 0.86, hairVis) * (0.16 + 0.84 * hairVis);
    float dualFloor  = mix(0.24, 0.56, smoothstep(0.08, 0.50, albLuma));
    float dualGate   = mix(dualFloor, 1.0, hairVis);
    // Toksvig-inspired pixel-footprint roughness floor eliminates blinding white specular fireflies on dark thin hair strands!
    float hairPxAa = clamp(length(fwidth(vWorldPos)) * 18.0, 0.0, 0.14);
    float effBeta  = clamp(hairBeta + hairPxAa, 0.22, 0.56);
    float vR     = max(0.026, effBeta * effBeta * 0.36);
    float vTT    = max(0.016, effBeta * effBeta * 0.24);
    float vTRT   = max(0.038, effBeta * effBeta * 1.25);

    vec3 lDirs[3]; lDirs[0] = lKey; lDirs[1] = lFill; lDirs[2] = lRim;
    vec3 lIrrs[3]; lIrrs[0] = keyIrr * (0.28 + 0.72 * shadow); lIrrs[1] = fillIrr * 0.76; lIrrs[2] = rimIrr * 0.92;
    for (int li = 0; li < 3; ++li) {
      vec3 lD = lDirs[li];
      float sinThI = clamp(dot(tH, lD), -0.995, 0.995);
      float thI    = asin(sinThI);
      float thH    = 0.5 * (thI + thO);
      float thD    = 0.5 * (thO - thI);
      float cosThD = max(0.10, cos(thD));
      vec3 lPerp   = lD - tH * sinThI;
      float cosPhi = clamp(dot(lPerp, vPerp) / max(1e-4, length(lPerp) * vPerpL), -1.0, 1.0);
      float cosHPhi = sqrt(clamp(0.5 + 0.5 * cosPhi, 0.0, 1.0));
      float fR      = 0.0465 + 0.9535 * pow(1.0 - clamp(cosThD * cosHPhi, 0.0, 1.0), 5.0);
      // Anti-aliased Marschner/Chiang longitudinal Gaussians (clamped peak prevents 1px dark-hair sparkles!)
      float mR   = min(2.35, exp(-((thH - alphaRad) * (thH - alphaRad)) / (2.0 * vR)) / max(0.32, sqrt(6.283185 * vR)));
      float mTT  = min(2.80, exp(-((thH + 0.5 * alphaRad) * (thH + 0.5 * alphaRad)) / (2.0 * vTT)) / max(0.26, sqrt(6.283185 * vTT)));
      float mTRT = min(2.20, exp(-((thH + 1.5 * alphaRad) * (thH + 1.5 * alphaRad)) / (2.0 * vTRT)) / max(0.32, sqrt(6.283185 * vTRT)));
      // Azimuthal scattering + Marschner caustic glint peak near phi ~ 50 deg
      float nR   = 0.25 * cosHPhi;
      float nTT  = exp(-3.65 * cosPhi - 3.98) * 1.55;
      float nTRT = 0.14 + 0.28 * exp(-6.5 * (cosPhi - 0.62) * (cosPhi - 0.62));
      // Beer-Lambert cortex transmission
      vec3 attTT  = pow(hairAlb, vec3(0.74 / cosThD));
      vec3 attTRT = attTT * attTT;
      // Single-scattering fiber lobes (R refined cuticle specular + luminous TT silk halo + TRT tinted caustic)
      vec3 fSingle = vec3(0.96, 0.97, 0.99) * (fR * mR * nR * 0.28)
                   + attTT  * ((1.0 - fR) * (1.0 - fR) * mTT * nTT * 0.92)
                   + attTRT * ((1.0 - fR) * (1.0 - fR) * fR * mTRT * nTRT * 2.85);
      // Zinke (2008) Dual Scattering multi-bounce local scatter (keeps blonde/auburn/silver luminous & rich!)
      float wrapL = clamp(dot(n, lD) * 0.55 + 0.45, 0.10, 1.0);
      vec3 fDual  = (hairAlb * tGlobal * wrapL * 0.68) / PI;
      hairSpecExtra += (fSingle * singleGate + fDual * dualGate) * lIrrs[li];
    }
  }

  vec3 diffHdr = kDiff * (directDiff + envDiff) * uExposure;
  vec3 specHdr = (specKey + specFill + specRim + coatSpec + envSpec + sheenCol + hairSpecExtra) * uExposure;
  vec3 hdrCol = diffHdr + specHdr;
  // Encode Jimenez (2015) SSSSS diffusion strength in fragColor.a strictly for HumanSkin, LipMucosa & Oral/Tongue Mucosa
  // so eyes, hair, lashes, fabrics & hardware stay 100% razor-sharp!
  float sssMask = (vMat > 40.5 && vMat < 41.5) ? clamp(sss, 0.22, 1.0)
                : ((vMat > 43.5 && vMat < 44.5) ? 0.85
                : ((vMat > 200.5 && vMat < 204.5) ? 0.88 : 0.0));
  if (uDirectOut == 1) {
    fragColor = vec4(agxToneMap(hdrCol), 1.0);
    fragSpec  = vec4(0.0, 0.0, 0.0, 1.0);
  } else if (uSplitSss == 1) {
    fragColor = vec4(clamp(diffHdr * uHdrEncode, 0.0, 65000.0), sssMask);
    fragSpec  = vec4(clamp(specHdr * uHdrEncode, 0.0, 65000.0), 1.0);
  } else {
    fragColor = vec4(clamp(hdrCol * uHdrEncode, 0.0, 65000.0), 0.0);
    fragSpec  = vec4(0.0, 0.0, 0.0, 1.0);
  }
  vec3 nView = normalize(mat3(uView) * nGeoSafe);
  if (nView.z < 0.14) nView = normalize(vec3(nView.xy, 0.14));
  fragNorm = vec4(nView * 0.5 + 0.5, 1.0);
}
)GLSL"
