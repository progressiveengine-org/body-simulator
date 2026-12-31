// SPDX-License-Identifier: AGPL-3.0-only
// Compact exterior-human Studio PBR fragment shader prologue (replaces 115 internal-organ branches so
// Mesa Intel Iris Xe compiles cleanly at full SIMD16/SIMD32 hardware speed with zero register spills!).
R"GLSL(
float bfFresnelFast(float cosI, float ior) {
  float ci = clamp(cosI, 0.0, 1.0);
  float et = max(1.0, ior);
  float sin2T = (1.0 - ci * ci) / (et * et);
  float ct = sqrt(max(0.0, 1.0 - min(1.0, sin2T)));
  float rs = (ci - et * ct) / max(1e-6, ci + et * ct);
  float rp = (et * ci - ct) / max(1e-6, et * ci + ct);
  return clamp(mix(0.5 * (rs * rs + rp * rp), 1.0, step(1.0, sin2T)), 0.0, 1.0);
}
vec3 bfBeerLambertFast(vec3 sigmaT, float pathM) {
  return exp(-min(vec3(80.0), max(vec3(0.0), sigmaT) * max(0.0, pathM)));
}
float bfHgPhaseFast(float cosT, float g) {
  float gc = clamp(g, -0.95, 0.95);
  float d = max(1e-4, 1.0 + gc * gc - 2.0 * gc * clamp(cosT, -1.0, 1.0));
  return 0.07957747 * (1.0 - gc * gc) / (d * sqrt(d));
}
void bfApplyWetFilmFast(
    vec3 sigmaA, vec3 sigmaS, vec3 scTint, float fRough, float fDark, float thickMm, float cov,
    inout vec3 col, inout float rough, inout float coat, inout float coatRough, inout float sss) {
  float c = clamp(cov, 0.0, 1.0);
  vec3 sT = max(vec3(0.0), sigmaA) + max(vec3(0.0), sigmaS);
  vec3 tRt = bfBeerLambertFast(sT, thickMm * 0.0023);
  vec3 om = max(vec3(0.0), sigmaS) / max(vec3(1e-6), sT);
  float darkS = mix(1.0, clamp(1.0 - fDark, 0.72, 0.88), c);
  vec3 coated = col * darkS * tRt + (vec3(1.0) - tRt) * om * scTint;
  col = clamp(mix(col, coated, c), vec3(0.0), vec3(1.0));
  rough = clamp(mix(rough, fRough, c), 0.008, 1.0);
  coat = clamp(max(coat, c * 0.96), 0.0, 1.0);
  coatRough = clamp(mix(coatRough, fRough, c), 0.008, 1.0);
  sss = clamp(sss * (1.0 - c * (1.0 - (tRt.r + tRt.g + tRt.b) * 0.33333)), 0.0, 1.0);
}

void main() {
  vec3 nGeo = normalize(vNorm);
  vec3 n = nGeo;
  vec3 v = normalize(uCamPos - vWorldPos);
  if (!gl_FrontFacing) { n = -n; nGeo = -nGeo; }

  vec3 baseCol = vec3(0.76, 0.72, 0.66);
  vec3 sssTint = vec3(0.96, 0.48, 0.22);
  float rough = 0.36, sss = 0.40, coat = 0.24, coatRough = 0.18, f0Scalar = 0.042, metallic = 0.0;
  float anisoActive = 0.0, anisoRoughT = 0.32, anisoRoughB = 0.60;
  vec3 anisoT = vec3(0.0, 1.0, 0.0), anisoB = vec3(1.0, 0.0, 0.0);
  float epimysSheen = 0.0;
  vec3 epimysCol = vec3(0.92, 0.84, 0.86);
  float skinSpecOcc = 1.0;
  float skinDualRough2 = 0.64;
  float skinDualMix = 0.0;
  float skinPeachFuzz = 0.0;
  vec3  skinPeachCol = vec3(0.98, 0.88, 0.82);
  float ageOss = clamp(uAgeMorph, 0.0, 1.0);
  float bakedAo = clamp(vAo, 0.22, 1.0);

  if (vMat > 185.5) {
    float nMac = fbm3(vRestPos * 52.0 + vec3(3.1, 1.9, 6.7));
    float nMid = fbm3(vRestPos * 215.0 + vec3(5.3, 2.7, 1.4));
    if (vMat > 205.5) {
      baseCol = vec3(0.84, 0.74, 0.62);
      rough = 0.36; sss = 0.78; coat = 0.35; coatRough = 0.22; f0Scalar = 0.036;
    } else if (vMat > 204.5 || (vMat > 197.5 && vMat < 200.5)) {
      // 205 TearDropletRefractive / 198 EyeTearMeniscus / 200 CorneaRefractiveDome:
      // Pure dielectric biofluid (IOR 1.333..1.376) + exact Fresnel + Beer-Lambert + analytic droplet caustic crescent!
      float bfIsCorn = step(199.5, vMat) * (1.0 - step(200.5, vMat));
      float bfIsDrop = step(204.5, vMat) * (((vUv.x + vUv.y) <= 0.002 || vUv.x > 1.5) ? 1.0 : max(0.45, smoothstep(0.28, 0.80, vUv.y)));
      float bfIor = mix(1.337, 1.376, bfIsCorn);
      float bfNdv = max(0.0, dot(n, v));
      vec3 bfL = normalize(uKeyDir);
      float bfNdl = dot(n, bfL);
      float bfF = bfFresnelFast(bfNdv, bfIor);
      vec3 bfT = bfBeerLambertFast(vec3(0.55, 0.22, 0.22), 0.00020 * (0.5 + 1.2 * bakedAo));
      // Water-skin index-matching darkening perimeter + opposite-from-light curved dome refractive caustic crescent!
      float bfRimDark = mix(1.0, 0.70, pow(max(0.0, 1.0 - bfNdv), 1.75) * bfIsDrop);
      float bfCaust = smoothstep(0.32, -0.55, bfNdl) * smoothstep(0.05, 0.56, bfNdv)
                    * (0.35 + 0.65 * pow(max(0.0, 1.0 - bfNdv), 1.30)) * (1.0 - bfF) * bfIsDrop;
      float bfHg = bfHgPhaseFast(-dot(v, bfL), 0.35);
      baseCol = clamp(vec3(0.76, 0.60, 0.50) * bfT * bfRimDark + vec3(0.94, 0.70, 0.54) * (bfCaust * 0.72 + bfHg * 0.06), vec3(0.04), vec3(0.98));
      rough = mix(0.011, 0.014, bfIsCorn); coat = 1.0; coatRough = 0.009;
      f0Scalar = mix(0.021, 0.025, bfIsCorn); sss = 0.30 * bfIsDrop; sssTint = vec3(0.96, 0.64, 0.48);
      epimysSheen = 0.24 * bfIsDrop + 0.35 * bfCaust; epimysCol = mix(vec3(0.96, 0.98, 1.0), vec3(1.0, 0.84, 0.68), bfCaust);
    } else if (vMat > 200.5) {
      // Oral mucosa / tongue / gingiva with localized salivary wet-film clearcoat coupling
      baseCol = mix(vec3(0.50, 0.16, 0.19), vec3(0.70, 0.29, 0.31), nMac * 0.55 + nMid * 0.45);
      rough = 0.26; sss = 0.86; coat = 0.78; coatRough = 0.06; f0Scalar = 0.030;
      sssTint = vec3(0.98, 0.22, 0.22);
      bfApplyWetFilmFast(vec3(1.2, 1.0, 1.4), vec3(6.0, 7.5, 10.0), vec3(0.96, 0.97, 0.98), 0.016, 0.20, 0.22, 0.55,
                         baseCol, rough, coat, coatRough, sss);
    } else if (vMat > 196.5) {
      // 197 NailKeratinPlate
      float nailT = clamp(vUv.y, 0.0, 1.0);
      float gerN = smoothstep(0.45, 1.0, ageOss);
      vec3 bedY = mix(vec3(0.68, 0.44, 0.41), vec3(0.80, 0.58, 0.54), nMid * 0.5 + 0.25);
      vec3 bedO = mix(vec3(0.61, 0.56, 0.49), vec3(0.74, 0.69, 0.61), nMid * 0.5 + 0.25);
      baseCol = mix(mix(bedY, bedO, gerN * 0.86), vec3(0.88, 0.84, 0.78), smoothstep(0.76, 0.90, nailT) * 0.72);
      rough = mix(0.18, 0.54, gerN); sss = mix(0.48, 0.20, gerN); coat = mix(0.68, 0.16, gerN); coatRough = 0.08;
      f0Scalar = 0.046; sssTint = vec3(0.94, 0.48, 0.42);
    } else if (vMat > 194.5) {
      // 195 GearMetalHardware / 196 GearOpticalLens
      baseCol = (vMat > 195.5) ? vec3(0.06, 0.11, 0.14) : vec3(0.66, 0.68, 0.72) * (0.88 + 0.20 * nMid);
      metallic = (vMat > 195.5) ? 0.0 : 0.85;
      rough = (vMat > 195.5) ? 0.045 : 0.26;
      coat = (vMat > 195.5) ? 0.96 : 0.18; coatRough = 0.08; f0Scalar = (vMat > 195.5) ? 0.058 : 0.84; sss = 0.0;
    } else if (vMat > 193.5) {
      // 194 GearLeather (hair tie / belts / boots)
      vec3 lDark = mix(vec3(0.032, 0.028, 0.026), vec3(0.118, 0.062, 0.028), clamp(uClothColor3.a, 0.0, 1.0));
      baseCol = mix(lDark * 0.70, lDark * 1.38, nMac * 0.55 + nMid * 0.45);
      rough = 0.44; coat = 0.24; coatRough = 0.18; f0Scalar = 0.044; sss = 0.04;
    } else if (vMat > 187.5) {
      // 188..193 Physical Woven Textiles
      vec3 cAct = (vMat > 192.5) ? uClothColor3.rgb :
                  (vMat > 191.5) ? uClothColor2.rgb :
                  (vMat > 189.5) ? uClothColor1.rgb : uClothColor0.rgb;
      float cHas = step(0.004, cAct.r + cAct.g + cAct.b);
      vec3 fabCol = mix(vec3(0.16, 0.18, 0.22), clamp(cAct, vec3(0.012), vec3(0.92)), cHas);
      float weave = 0.5 + 0.5 * sin(vRestPos.x * 1450.0) * sin(vRestPos.y * 1450.0);
      baseCol = fabCol * (0.86 + 0.20 * weave) * (0.90 + 0.18 * nMac);
      rough = 0.82; coat = 0.0; f0Scalar = 0.036; sss = 0.04;
      float fabLum = dot(baseCol, vec3(0.2126, 0.7152, 0.0722));
      epimysSheen = 0.34;
      epimysCol = min(vec3(0.96), mix(baseCol, vec3(fabLum), 0.48) * 1.45 + vec3(0.16));
    } else {
      // 186=HairStrand / 187=HairStrandGray (Marschner/Chiang anisotropic alpha-keratin!)
      bool isGrayStrand = (vMat > 186.5);
      float hairAct = step(0.005, uHairColor.x + uHairColor.y + uHairColor.z);
      vec3 pigCol = mix(vec3(0.28, 0.20, 0.10), clamp(uHairColor.rgb, vec3(0.010), vec3(0.90)), hairAct);
      float hairRough = mix(0.28, clamp(uHairParams.z, 0.16, 0.50), hairAct);
      vec3 fRawH = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(0.0, -1.0, 0.0);
      vec3 tProjH = fRawH - n * dot(fRawH, n);
      vec3 tHair = (dot(tProjH, tProjH) > 1e-4) ? normalize(tProjH) : normalize(cross(n, vec3(1.0, 0.0, 0.0)));
      vec3 bHair = normalize(cross(n, tHair));
      anisoT = tHair; anisoB = bHair; anisoActive = 1.0;

      vec2 fibH = evalFiberField(vRestPos, tHair, bHair, 0.016, 6200.0, 0.14);
      float rootTip = clamp(bakedAo, 0.12, 1.0);
      float strandMel = (fibH.x - 0.5) * 0.24 + (nMid - 0.5) * 0.16;
      vec3 pigVaried = clamp(pigCol * vec3(1.0 + strandMel * 1.05, 1.0 + strandMel * 0.88, 1.0 + strandMel * 0.65),
                             vec3(0.008), vec3(0.92));
      float ashSalt = smoothstep(0.28, 0.82, nMac * 0.55 + nMid * 0.45);
      vec3 silverCol = mix(vec3(0.36, 0.35, 0.34), vec3(0.80, 0.79, 0.76), clamp(fibH.x * 0.44 + ashSalt * 0.56, 0.0, 1.0));
      vec3 strandCol = isGrayStrand ? silverCol : (pigVaried * (0.84 + 0.38 * fibH.x) * (0.88 + 0.24 * nMac));
      float hairLuma = dot(isGrayStrand ? silverCol : pigCol, vec3(0.2126, 0.7152, 0.0722));
      float rootFloor = mix(0.36, 0.68, smoothstep(0.06, 0.48, hairLuma));
      baseCol = strandCol * mix(rootFloor, 1.08, smoothstep(0.14, 0.88, rootTip));
      n = normalize(n + bHair * (fibH.y * 0.10 * uRelief));
      rough = clamp(hairRough + (1.0 - fibH.x) * 0.10, 0.24, 0.62);
      anisoRoughT = clamp(hairRough * 0.65, 0.14, 0.34);
      anisoRoughB = clamp(hairRough * 1.95, 0.45, 0.80);
      sss = isGrayStrand ? 0.34 : 0.22;
      coat = 0.0; coatRough = 0.28; f0Scalar = 0.040;
      epimysSheen = isGrayStrand ? 0.14 : 0.06;
      epimysCol = isGrayStrand ? vec3(0.84, 0.82, 0.78) : min(vec3(0.85), baseCol * 1.85);
      sssTint = isGrayStrand ? vec3(0.80, 0.78, 0.74) : min(vec3(0.95), baseCol * 2.10 + vec3(0.012, 0.005, 0.002));
    }
  } else if (vMat > 99.5) {
    // Branchless table-driven BioFluid cavities & fresh Blood (100..185) -- Mesa Iris Xe zero-spill safe!
    float bfArt = step(100.5, vMat) * (1.0 - step(101.5, vMat));
    float bfVen = step(101.5, vMat) * (1.0 - step(102.5, vMat));
    float bfBil = step(138.5, vMat) * (1.0 - step(139.5, vMat));
    float bfCsf = step(163.5, vMat) * (1.0 - step(164.5, vMat));
    float bfUrn = step(178.5, vMat) * (1.0 - step(179.5, vMat));
    float bfChy = step(182.5, vMat) * (1.0 - step(183.5, vMat));
    float bfVat = step(183.5, vMat);
    vec3 bfCol = vec3(0.42, 0.055, 0.055);
    float bfR = 0.042, bfIor = 1.385, bfSss = 0.55, bfG = 0.72;
    bfCol = mix(bfCol, vec3(0.62, 0.024, 0.018), bfArt); bfR = mix(bfR, 0.032, bfArt); bfIor = mix(bfIor, 1.390, bfArt);
    bfCol = mix(bfCol, vec3(0.22, 0.020, 0.032), bfVen); bfR = mix(bfR, 0.045, bfVen); bfIor = mix(bfIor, 1.390, bfVen);
    bfCol = mix(bfCol, vec3(0.62, 0.50, 0.10), bfBil);   bfR = mix(bfR, 0.024, bfBil); bfIor = mix(bfIor, 1.358, bfBil);
    bfCol = mix(bfCol, vec3(0.76, 0.90, 0.95), bfCsf);   bfR = mix(bfR, 0.010, bfCsf); bfIor = mix(bfIor, 1.335, bfCsf);
    bfCol = mix(bfCol, vec3(0.92, 0.82, 0.44), bfUrn);   bfR = mix(bfR, 0.012, bfUrn); bfIor = mix(bfIor, 1.337, bfUrn);
    bfCol = mix(bfCol, vec3(0.94, 0.95, 0.91), bfChy);   bfR = mix(bfR, 0.035, bfChy); bfIor = mix(bfIor, 1.378, bfChy);
    bfCol = mix(bfCol, vec3(0.88, 0.64, 0.16), bfVat);   bfR = mix(bfR, 0.220, bfVat); bfSss = mix(bfSss, 0.88, bfVat);
)GLSL"
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
R"GLSL(    float bfSem = bfUrn * step(0.48, vUv.y);
    bfCol = mix(bfCol, vec3(0.95, 0.95, 0.94), bfSem); bfR = mix(bfR, 0.022, bfSem); bfIor = mix(bfIor, 1.358, bfSem);
    float bfMen = (1.0 - step(100.5, vMat)) * step(0.92, bakedAo);
    bfCol = mix(bfCol, vec3(0.28, 0.020, 0.028), bfMen); bfR = mix(bfR, 0.030, bfMen); bfIor = mix(bfIor, 1.392, bfMen);
)GLSL"
#endif
R"GLSL(    float bfHgB = bfHgPhaseFast(-dot(v, normalize(uKeyDir)), bfG);
    float bfF0 = pow((1.0 - bfIor) / (1.0 + bfIor), 2.0);
    baseCol = clamp(bfCol * (0.90 + 0.22 * bfHgB), vec3(0.012), vec3(0.96));
    rough = bfR; sss = bfSss; coat = mix(0.96, 0.72, bfVat); coatRough = max(0.010, bfR * 0.75);
    f0Scalar = bfF0; sssTint = mix(vec3(0.94, 0.14, 0.10), vec3(0.98, 0.74, 0.34), clamp(bfBil + bfUrn + bfChy + bfVat, 0.0, 1.0));
  } else if (vMat > 25.5 && vMat < 40.5) {
    // Layered Soft-Tissue Incision Strata & Hemostasis Coagulum/Scab (1 branch + loop-free cellular for Mesa Iris Xe!)
    float bfMac = noise3(vRestPos * 58.0 + vec3(2.3, 4.1, 1.7));
    if (vMat > 39.5) {
      // 40 SubcutaneousAdipose: glistening golden-yellow cobblestone fat lobules + rose-ivory septa + warm amber SSS!
      vec3 bfP = vRestPos * 155.0 + vec3(bfMac * 0.72);
      float bfC1 = 1.0 - abs(noise3(bfP) * 2.0 - 1.0);
      float bfC2 = 1.0 - abs(noise3(bfP * 1.85 + vec3(3.7, 1.9, 5.3)) * 2.0 - 1.0);
      float bfCell = clamp(bfC1 * 0.68 + bfC2 * 0.32, 0.0, 1.0);
      float bfSept = smoothstep(0.68, 0.94, bfCell);
      float bfDome = clamp((1.0 - bfCell * 0.72) * (1.0 - bfSept * 0.38), 0.0, 1.0);
      vec3 bfLob = mix(vec3(0.62, 0.36, 0.065), vec3(0.93, 0.72, 0.20), bfDome * 0.66 + bfMac * 0.34);
      baseCol = mix(bfLob, vec3(0.84, 0.65, 0.52), bfSept * 0.44);
      rough = mix(0.44, 0.18, bfDome * (1.0 - bfSept)); sss = mix(0.55, 0.92, bfDome);
      coat = 0.82 * bfDome * (1.0 - bfSept * 0.65); coatRough = 0.044; f0Scalar = 0.033;
      sssTint = vec3(1.00, 0.52, 0.08); epimysSheen = 0.14; epimysCol = vec3(1.0, 0.90, 0.68);
    } else {
      // 100% branchless: 36/39 Muscle, 37/38 DeepFascia/Tendon, 35 Blood->Fibrin->Scab, 33 ReticularDermis, 32 SupFascia, 26 Pus
      float bfIsMus  = step(35.5, vMat) * (1.0 - step(36.5, vMat) * (1.0 - step(38.5, vMat)));
      float bfIsFas  = step(36.5, vMat) * (1.0 - step(38.5, vMat));
      float bfIsClot = step(34.5, vMat) * (1.0 - step(35.5, vMat));
      float bfIsRet  = step(32.5, vMat) * (1.0 - step(34.5, vMat));
      float bfIsPus  = 1.0 - step(26.5, vMat);
      float bfStr = 0.5 + 0.5 * sin(dot(vRestPos, normalize(vFiberDir + vec3(1e-4))) * 1850.0 + bfMac * 3.2);
      float bfDry = mix(0.38, clamp(vUv.x, 0.0, 1.0), step(0.002, vUv.x));
      float bfDryLo = clamp(bfDry * 2.0, 0.0, 1.0), bfDryHi = clamp((bfDry - 0.5) * 2.0, 0.0, 1.0);
      vec3 bfClotC = mix(mix(vec3(0.46, 0.024, 0.022), vec3(0.18, 0.022, 0.024), bfDryLo),
                         vec3(0.082, 0.022, 0.018) * (0.84 + 0.32 * bfMac), bfDryHi);
      float bfClotR = mix(mix(0.045, 0.21, bfDryLo), 0.62, bfDryHi);
      baseCol = mix(vec3(0.81, 0.77, 0.72), vec3(0.91, 0.88, 0.83), bfMac);
      baseCol = mix(baseCol, mix(vec3(0.83, 0.64, 0.59), vec3(0.93, 0.78, 0.72), bfMac), bfIsRet);
      baseCol = mix(baseCol, bfClotC, bfIsClot);
      baseCol = mix(baseCol, mix(vec3(0.26, 0.036, 0.038), vec3(0.56, 0.115, 0.115), bfStr * 0.65 + bfMac * 0.35), bfIsMus);
      baseCol = mix(baseCol, mix(vec3(0.82, 0.83, 0.87), vec3(0.94, 0.94, 0.96), bfStr * 0.55 + bfMac * 0.45), bfIsFas);
      baseCol = mix(baseCol, mix(vec3(0.74, 0.72, 0.22), vec3(0.88, 0.85, 0.38), bfMac), bfIsPus);
      rough = mix(0.22, 0.26, bfIsRet);
      rough = mix(rough, bfClotR, bfIsClot);
      rough = mix(rough, 0.24 - 0.05 * bfStr, bfIsMus);
      rough = mix(rough, 0.19, bfIsFas);
      rough = mix(rough, 0.16, bfIsPus);
      coat = mix(0.74, clamp(0.95 * (1.0 - bfDry) * (1.0 - 0.35 * bfDry), 0.04, 0.96), bfIsClot);
      coat = mix(coat, 0.85, clamp(bfIsMus + bfIsFas + bfIsPus, 0.0, 1.0));
      coatRough = mix(mix(0.044, 0.038, clamp(bfIsMus + bfIsFas, 0.0, 1.0)), 0.022 + 0.42 * bfDry * bfDry, bfIsClot);
      sss = mix(mix(0.64, 0.80, clamp(bfIsRet + bfIsMus, 0.0, 1.0)), 0.55 * (1.0 - bfDry), bfIsClot);
      f0Scalar = 0.037;
      sssTint = mix(vec3(0.96, 0.58, 0.50), vec3(0.94, 0.14, 0.10), clamp(bfIsMus + bfIsClot, 0.0, 1.0));
      epimysSheen = mix(0.0, mix(0.16, 0.28, bfIsFas), clamp(bfIsMus + bfIsFas, 0.0, 1.0));
      epimysCol = mix(vec3(0.95, 0.74, 0.72), vec3(0.96, 0.95, 0.99), bfIsFas);
    }
)GLSL"
