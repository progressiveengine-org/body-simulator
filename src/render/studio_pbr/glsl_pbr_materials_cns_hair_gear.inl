// SPDX-License-Identifier: AGPL-3.0-only
// Studio PBR fragment shader part 2/6: main() setup and material branches 159..214 (CNS, endocrine/repro, lymph, hair, facial micro-structures, clothing, gear, histology).
R"GLSL(void main() {
  vec3 nGeo = normalize(vNorm);
  vec3 n = nGeo;
  vec3 v = normalize(uCamPos - vWorldPos);
  if (!gl_FrontFacing) { n = -n; nGeo = -nGeo; }

  vec3 baseCol;
  vec3 sssTint = vec3(0.96, 0.48, 0.22);
  float rough = 0.36, sss = 0.40, coat = 0.24, coatRough = 0.18, f0Scalar = 0.042, metallic = 0.0;
  float anisoActive = 0.0, anisoRoughT = 0.32, anisoRoughB = 0.60;
  vec3 anisoT = vec3(0.0, 1.0, 0.0), anisoB = vec3(1.0, 0.0, 0.0);
  float epimysSheen = 0.0;
  vec3 epimysCol = vec3(0.92, 0.84, 0.86);
  // Stage 4.5 (v114) Biophysical Skin Micro-Cavity & Dual-Lobe PBR state
  float skinSpecOcc = 1.0;
  float skinDualRough2 = 0.64;
  float skinDualMix = 0.0;
  float skinPeachFuzz = 0.0;
  vec3  skinPeachCol = vec3(0.98, 0.88, 0.82);
  float ageOss = clamp(uAgeMorph, 0.0, 1.0);
  float bakedAo = clamp(vAo, 0.22, 1.0);

  if (vMat > 158.5) {
    // Phase 4.6 CNS (159..166), Cutaway Histology (167..169), Wave 7 Endocrine/Repro (170..174, 177..180),
    // Wave 8 / Phase 5C Lymphatic & MALT/Chyle (175..176, 182..183) & Phase 5B Autonomic Ganglia (181)!
    float nCnsMac = fbm3(vRestPos * 52.0 + vec3(3.1, 1.9, 6.7));
    float nCnsMid = fbm3(vRestPos * 215.0 + vec3(5.3, 2.7, 1.4));
    float nCnsFin = noise3(vRestPos * 520.0);
    if (vMat > 209.5) {
      // 210 NasalOlfactoryEpithelium (+30 HU): warm golden-ochre `Regio olfactoria` mucosa & sinus exudate!
      float olfN = fbm3(vRestPos * 260.0 + vec3(nCnsMac * 0.45));
      baseCol = mix(vec3(0.74, 0.54, 0.20), vec3(0.90, 0.72, 0.34), olfN * 0.65 + nCnsFin * 0.35);
      rough = 0.19; sss = 0.76; coat = 0.80; coatRough = 0.055; f0Scalar = 0.036;
      sssTint = vec3(0.98, 0.72, 0.28);
    } else if (vMat > 208.5) {
      // 209 NasalRespiratoryMucosa (+38 HU): glossy wet vascular erectile turbinate & septal respiratory mucosa!
      float capV = smoothstep(0.60, 0.88, fbm3(vRestPos * 195.0 + vec3(nCnsMac * 0.90)));
      float mucG = fbm3(vRestPos * 340.0);
      baseCol = mix(vec3(0.56, 0.14, 0.17), vec3(0.76, 0.28, 0.30), mucG * 0.62 + nCnsFin * 0.38);
      baseCol = mix(baseCol, vec3(0.38, 0.07, 0.11), capV * 0.42);
      rough = 0.14; sss = 0.88; coat = 0.94; coatRough = 0.034; f0Scalar = 0.038;
      sssTint = vec3(0.98, 0.18, 0.18);
    } else if (vMat > 207.5) {
      // 208 NasalHyalineCartilage (+65 HU): opalescent translucent blue-ivory nasal septal/lateral/alar hyaline cartilage!
      float hyN = fbm3(vRestPos * 190.0 + vec3(nCnsMac * 0.40));
      baseCol = mix(vec3(0.72, 0.82, 0.88), vec3(0.88, 0.93, 0.96), hyN * 0.68 + nCnsFin * 0.32);
      rough = 0.24; sss = 0.86; coat = 0.52; coatRough = 0.12; f0Scalar = 0.038;
      sssTint = vec3(0.74, 0.88, 0.98);
    } else if (vMat > 206.5) {
      // 207 AuricularElasticCartilage (+58 HU): warm pale-amber elastic fibrocartilage (`Cartilago auriculae`)!
      float fibE = fbm3(vRestPos * 185.0 + vec3(nCnsMac * 0.45));
      baseCol = mix(vec3(0.84, 0.74, 0.54), vec3(0.95, 0.87, 0.70), fibE * 0.65 + nCnsFin * 0.35);
      rough = 0.28; sss = 0.84; coat = 0.42; coatRough = 0.16; f0Scalar = 0.036;
      sssTint = vec3(0.96, 0.68, 0.36);
    } else if (vMat > 205.5) {
      // 206 HairVellusPeachFuzz: pale translucent 20-35 um facial downy peach-fuzz (normally Pass 2T!)
      baseCol = vec3(0.84, 0.74, 0.62);
      rough = 0.36; sss = 0.78; coat = 0.35; coatRough = 0.22; f0Scalar = 0.036;
    } else if (vMat > 204.5) {
      // 205 TearDropletRefractive: crystal-clear saline tear film & droplets (fallback opaque; normally Pass 2T!)
      baseCol = vec3(0.92, 0.95, 0.98);
      rough = 0.015; sss = 0.25; coat = 1.0; coatRough = 0.010; f0Scalar = 0.021;
    } else if (vMat > 203.5) {
      // 204 SalivaryGlandParenchyma (+34 HU): pale warm amber-rose lobulated sublingual/submandibular salivary acini!
      float lob = voronoiEdge3(vRestPos * 310.0 + vec3(nCnsMac * 0.55));
      float septa = 1.0 - smoothstep(0.04, 0.20, lob);
      float acin = smoothstep(0.14, 0.84, lob * 0.72 + nCnsMid * 0.28);
      baseCol = mix(vec3(0.68, 0.43, 0.36), vec3(0.84, 0.64, 0.54), acin);
      baseCol = mix(baseCol, vec3(0.88, 0.79, 0.72), septa * 0.36);
      n = normalize(n + vec3((acin - 0.5) * 0.042 * uRelief, (nCnsFin - 0.5) * 0.025 * uRelief, 0.0));
      rough = mix(0.32, 0.18, acin); sss = 0.78; coat = 0.62; coatRough = 0.12; f0Scalar = 0.036;
      sssTint = vec3(0.96, 0.46, 0.32);
    } else if (vMat > 202.5) {
      // 203 OralPalateGingiva (+44 HU): stippled coral-pink keratinized gingiva & palatal rugae -> velvety vascular soft palate/uvula!
      float oralAct = step(0.5, uOralParams2.w);
      float oralHyd = mix(0.86, clamp(uOralParams.w, 0.0, 1.0), oralAct);
      float oralCyan = clamp(uOralParams2.y, 0.0, 1.0) * oralAct;
      float postSoft = smoothstep(0.58, 0.84, vUv.y);
      // Orange-peel stippling on firm keratinized attached gingiva & anterior hard palate
      float stipple = noise3(vRestPos * 1450.0 + vec3(nCnsMid * 1.4));
      float capil = smoothstep(0.62, 0.86, abs(sin(vRestPos.x * 480.0 + nCnsMac * 6.5) * cos(vRestPos.z * 420.0 + nCnsMid * 4.0)));
      vec3 gingCol = mix(vec3(0.58, 0.22, 0.24), vec3(0.76, 0.38, 0.38), stipple * 0.45 + nCnsMac * 0.35 + 0.15);
      vec3 softCol = mix(vec3(0.46, 0.11, 0.14), vec3(0.62, 0.19, 0.22), nCnsMid * 0.55 + 0.25);
      baseCol = mix(gingCol, softCol, postSoft);
      baseCol = mix(baseCol, vec3(0.48, 0.09, 0.12), capil * (0.14 + 0.22 * postSoft));
      baseCol = mix(baseCol, baseCol * vec3(0.68, 0.72, 1.08), oralCyan * 0.52);
      n = normalize(n + vec3((stipple - 0.5) * (1.0 - 0.72 * postSoft) * 0.048 * uRelief, (nCnsFin - 0.5) * 0.022 * uRelief, 0.0));
      rough = mix(mix(0.36, 0.22, oralHyd), mix(0.24, 0.14, oralHyd), postSoft);
      sss = 0.82; coat = mix(0.42, 0.88, oralHyd); coatRough = mix(0.16, 0.042, oralHyd); f0Scalar = 0.032;
      sssTint = vec3(0.98, 0.24, 0.22);
    } else if (vMat > 201.5) {
      // 202 TongueVentralMucosa (+42 HU): thin translucent non-keratinized ventral mucosa, frenulum & blue-violet deep lingual veins!
      float oralAct = step(0.5, uOralParams2.w);
      float oralHyd = mix(0.86, clamp(uOralParams.w, 0.0, 1.0), oralAct);
      float oralCyan = clamp(uOralParams2.y, 0.0, 1.0) * oralAct;
      float latU = abs(vUv.x - 0.5) * 2.0;  // 0 midline frenulum -> 1 lateral border
      // Bilateral tortuous deep lingual veins (`v. profunda linguae`) shining through thin ventral epithelium!
      float veinCenter = 0.34 + 0.055 * sin(vUv.y * 26.0 + nCnsMac * 4.5);
      float veinDist = abs(latU - veinCenter);
      float veinMask = (1.0 - smoothstep(0.022, 0.088, veinDist)) * smoothstep(0.08, 0.20, vUv.y) * (1.0 - smoothstep(0.54, 0.66, vUv.y));
      float veinBranch = (1.0 - smoothstep(0.014, 0.055, abs(latU - (veinCenter + 0.14 * sin(vUv.y * 44.0 + 1.2))))) *
                         smoothstep(0.14, 0.28, vUv.y) * (1.0 - smoothstep(0.50, 0.62, vUv.y)) * 0.55;
      float vTot = clamp(veinMask + veinBranch, 0.0, 1.0);
      vec3 ventPink = mix(vec3(0.52, 0.14, 0.18), vec3(0.70, 0.28, 0.31), nCnsMac * 0.52 + nCnsMid * 0.48);
      vec3 veinCol  = mix(vec3(0.14, 0.11, 0.26), vec3(0.10, 0.12, 0.34), oralCyan);
      baseCol = mix(ventPink, veinCol, vTot * (0.58 + 0.28 * oralCyan));
      baseCol = mix(baseCol, baseCol * vec3(0.64, 0.68, 1.14), oralCyan * 0.55);
      n = normalize(n + vec3((vTot - 0.2) * 0.035 * uRelief, (nCnsFin - 0.5) * 0.018 * uRelief, 0.0));
      rough = mix(0.24, 0.12, oralHyd); sss = 0.88; coat = mix(0.58, 0.96, oralHyd); coatRough = mix(0.12, 0.028, oralHyd); f0Scalar = 0.028;
      sssTint = vec3(0.96, 0.22, 0.26);
    } else if (vMat > 200.5) {
      // 201 TongueDorsumMucosa (+45 HU): Stage 4.9 SOTA specialized papillary dorsal tongue mucosa!
      // Renders micro-velvet filiform papilla carpet, scattered ruby fungiform papillae, physiologic/dehydrated keratin coating,
      // geographic tongue serpentine rings, atrophic beefy-red glossitis & pooled salivary clearcoat glisten!
      float oralAct  = step(0.5, uOralParams2.w);
      float oralCoat = mix(0.14, clamp(uOralParams.x, 0.0, 1.0), oralAct);
      float oralGeo  = clamp(uOralParams.y, 0.0, 1.0) * oralAct;
      float oralAtro = clamp(uOralParams.z, 0.0, 1.0) * oralAct;
      float oralHyd  = mix(0.86, clamp(uOralParams.w, 0.0, 1.0), oralAct);
      float oralCyan = clamp(uOralParams2.y, 0.0, 1.0) * oralAct;
      float latU = abs(vUv.x - 0.5) * 2.0;  // 0 midline -> 1 lateral border
      float dorsZone = smoothstep(0.04, 0.18, vUv.y) * (1.0 - smoothstep(0.60, 0.72, vUv.y)) * (1.0 - smoothstep(0.66, 0.92, latU));

      // Micro-scale filiform papilla velvet (`~0.35 mm` keratinized bristle cells!)
      float filiCell = voronoiEdge3(vRestPos * 1280.0 + vec3(nCnsMid * 0.55));
      float filiFine = noise3(vRestPos * 2450.0);
      float filiTuft = smoothstep(0.08, 0.62, filiCell) * (0.65 + 0.35 * filiFine) * (1.0 - 0.86 * oralAtro);

      // Scattered ruby-coral fungiform papilla dots concentrated near anterior apex & lateral margins
      float fungiCell = voronoiEdge3(vRestPos * 460.0 + vec3(1.7, 3.1, 2.3));
      float fungiZone = (1.0 - smoothstep(0.32, 0.62, vUv.y)) * (0.45 + 0.55 * smoothstep(0.35, 0.85, latU));
      float fungiDot  = (1.0 - smoothstep(0.06, 0.22, fungiCell)) * fungiZone * (1.0 - 0.80 * oralAtro);

      // Geographic tongue (`benign migratory glossitis`): smooth erythematous islands bordered by crisp pale serpentine rims!
      float geoField = fbm3(vRestPos * 68.0 + vec3(2.4, 1.1, 4.7));
      float geoPatch = smoothstep(0.54, 0.60, geoField) * dorsZone * oralGeo;
      float geoRim   = smoothstep(0.49, 0.54, geoField) * (1.0 - smoothstep(0.55, 0.61, geoField)) * dorsZone * oralGeo;

      // Base healthy rosy-coral muscular dorsum modulated by capillary richness & keratin coating
      vec3 basePink  = mix(vec3(0.48, 0.13, 0.16), vec3(0.66, 0.25, 0.27), nCnsMac * 0.55 + nCnsMid * 0.45);
      vec3 tipRed    = vec3(0.56, 0.12, 0.16);
      vec3 coatCol   = mix(vec3(0.76, 0.65, 0.62), vec3(0.84, 0.78, 0.64), smoothstep(0.35, 0.88, oralCoat));
      vec3 beefyRed  = vec3(0.46, 0.065, 0.095);

      vec3 tCol = mix(tipRed, basePink, smoothstep(0.02, 0.16, vUv.y));
      // Physiologic / dehydrated keratin coating on central-posterior filiform tips
      float coatMask = clamp(dorsZone * (0.12 + 0.88 * oralCoat) * (0.38 + 0.62 * filiTuft) * (1.0 - geoPatch) * (1.0 - 0.90 * oralAtro), 0.0, 0.92);
      tCol = mix(tCol, coatCol, coatMask);
      // Vascular fungiform papilla spots
      tCol = mix(tCol, vec3(0.54, 0.095, 0.125), fungiDot * 0.62);
      // Geographic tongue erythematous depapillated centers + hyperkeratotic ivory rims
      tCol = mix(tCol, beefyRed, geoPatch * 0.78);
      tCol = mix(tCol, vec3(0.86, 0.82, 0.78), geoRim * 0.85);
      // Iron/B12 atrophic glossitis smooth beefy-red sheen
      tCol = mix(tCol, beefyRed * 1.12, oralAtro * 0.68);
      // Central hypoxemic cyanosis cast along borders & ventral transition
      tCol = mix(tCol, tCol * vec3(0.66, 0.68, 1.12), oralCyan * (0.38 + 0.42 * latU));

      baseCol = tCol;
      float bumpAmp = (0.092 * (1.0 - 0.82 * max(oralAtro, geoPatch)) + 0.045 * geoRim) * uRelief;
      n = normalize(n + vec3((filiTuft - 0.45) * bumpAmp, (filiFine - 0.5) * bumpAmp * 0.75, (fungiDot - 0.2) * 0.04 * uRelief));
      rough = mix(mix(0.56, 0.36, oralHyd), 0.18, max(oralAtro, geoPatch));
      sss = 0.88;
      // Wet pooled salivary clearcoat glistening on papilla tips & inside the median lingual sulcus!
      float salivaPool = clamp(oralHyd * (0.72 + 0.28 * (1.0 - smoothstep(0.0, 0.22, latU))), 0.18, 0.98);
      coat = mix(0.28, 0.94, salivaPool);
      coatRough = mix(0.20, 0.036, salivaPool);
      f0Scalar = 0.028;
      epimysSheen = (1.0 - 0.75 * oralAtro) * (0.14 + 0.18 * coatMask);
      epimysCol = mix(vec3(0.92, 0.76, 0.74), vec3(0.95, 0.90, 0.86), coatMask);
      sssTint = vec3(0.98, 0.18, 0.18);
    } else if (vMat > 196.5) {
      // 197 NailKeratinPlate (+120 HU): translucent biological alpha-keratin nail plate with pale basal lunula,
      // rosy vascular nail bed, ivory distal free edge, glossy cuticle coat + Stage 4.25 geriatric divergence:
      // brittle ridged fingernails (onychorrhexis) vs thickened opaque yellow-amber toenails (senile onychauxis)!
      float nailT = clamp(vUv.y, 0.0, 1.0);
      float nailX = abs(vUv.x - 0.5) * 2.0;
      float hasNailUv = step(0.002, vUv.x + vUv.y);
      float gerN = smoothstep(0.45, 1.0, ageOss);
      float isToe = 1.0 - smoothstep(0.28, 0.42, vRestPos.y);
      float gerToe = gerN * isToe;
      float ridgeFreq = mix(2800.0, mix(1850.0, 1150.0, isToe), gerN);
      float ridge = 0.5 + 0.5 * sin((vRestPos.y + vRestPos.x) * ridgeFreq + nCnsFin * 2.2);
      float transRidge = 0.5 + 0.5 * sin(nailT * 38.0 + nCnsMid * 2.8);
      float lunulaArc = (1.0 - smoothstep(0.14, 0.29, nailT + 0.10 * nailX * nailX)) * (1.0 - 0.68 * gerN - 0.30 * gerToe) * hasNailUv;
      float freeEdge = smoothstep(0.76, 0.90, nailT) * hasNailUv;
      float cuticleShadow = (1.0 - smoothstep(0.0, 0.09, nailT)) * hasNailUv;
      vec3 nailBedYoung = mix(vec3(0.68, 0.44, 0.41), vec3(0.80, 0.58, 0.54), ridge * 0.35 + nCnsMid * 0.35);
      // Phase G8 Photo-Calibrated 90y Nails: flat dull matte pale-taupe ridged fingernails (zero pink gloss!) & thick darkened toenails!
      vec3 nailBedOldF  = mix(vec3(0.61, 0.56, 0.49), vec3(0.74, 0.69, 0.61), ridge * 0.58 + nCnsMid * 0.26);
      vec3 nailBedOldT  = mix(vec3(0.48, 0.39, 0.25), vec3(0.65, 0.55, 0.37), ridge * 0.42 + transRidge * 0.36 + nCnsMid * 0.22);
      vec3 nailCol = mix(nailBedYoung, mix(nailBedOldF, nailBedOldT, isToe), gerN * (0.86 + 0.12 * isToe));
      // Stage 4.31 Acral nail-bed clinical perfusion: cyanosis (blue-violet nailbed) & anemia pallor (blanched bed)!
      float nailAct = step(0.5, uSkinFlags.w);
      float nailCy  = mix(0.0, clamp(uSkinSurface.z, 0.0, 1.0), nailAct);
      float nailPal = mix(0.0, clamp((0.36 - uSkinPigment.z) / 0.24, 0.0, 1.0), nailAct);
      nailCol = mix(nailCol, mix(nailCol * vec3(0.58, 0.62, 1.08), vec3(0.24, 0.25, 0.44), 0.45), nailCy * 0.78);
      nailCol = mix(nailCol, vec3(0.76, 0.68, 0.64), nailPal * 0.52);
      nailCol = mix(nailCol, vec3(0.88, 0.83, 0.78), clamp(lunulaArc, 0.0, 1.0) * 0.62);
      nailCol = mix(nailCol, mix(vec3(0.90, 0.86, 0.78), mix(vec3(0.76, 0.71, 0.61), vec3(0.58, 0.47, 0.28), isToe), gerN), freeEdge * 0.76);
      nailCol *= (1.0 - cuticleShadow * 0.22);
      baseCol = nailCol;
      n = normalize(n + vec3(cos((vRestPos.y + vRestPos.x) * ridgeFreq) * (0.012 + 0.056 * gerN) * uRelief,
                             cos(nailT * 38.0) * 0.028 * gerToe * uRelief, 0.0));
      rough = mix(0.18, mix(0.56, 0.64, isToe), gerN * 0.84 + freeEdge * 0.16);
      sss = mix(0.48, mix(0.20, 0.10, isToe), gerN);
      coat = mix(0.68, mix(0.15, 0.10, isToe), gerN);
      coatRough = mix(0.065, mix(0.26, 0.34, isToe), gerN);
      f0Scalar = 0.046;
      sssTint = mix(vec3(0.95, 0.48, 0.42), mix(vec3(0.78, 0.68, 0.54), vec3(0.68, 0.54, 0.30), isToe), gerN);
    } else if (vMat > 195.5) {
      // 196 GearOpticalLens: crystal anti-reflective dielectric glass/polycarbonate eyeglass & goggle lenses
      baseCol = vec3(0.06, 0.11, 0.14);
      rough = 0.045; sss = 0.0; coat = 0.96; coatRough = 0.025; f0Scalar = 0.058;
      epimysSheen = 0.36; epimysCol = vec3(0.45, 0.92, 0.85);
    } else if (vMat > 194.5) {
      // 195 GearMetalHardware: anisotropic brushed steel / brass / oxidized braided copper hardware & stethoscope
      float brush = 0.5 + 0.5 * sin(vRestPos.y * 1800.0 + nCnsMid * 4.0);
      float isCopper = smoothstep(0.82, 0.88, uClothPattern.w);
      vec3 steelBrass = mix(vec3(0.64, 0.67, 0.71), vec3(0.76, 0.58, 0.34), clamp(uClothPattern.w * 0.55, 0.0, 0.65));
      float braid = 0.5 + 0.5 * sin((vRestPos.x + vRestPos.y) * 950.0) * cos((vRestPos.x - vRestPos.y) * 950.0);
      vec3 copperCol = vec3(0.74, 0.40, 0.20) * (0.78 + 0.38 * braid);
      vec3 metCol = mix(steelBrass, copperCol, isCopper);
      baseCol = metCol * (0.86 + 0.22 * brush);
      metallic = mix(0.86, 0.78, isCopper); rough = mix(0.20, 0.38, nCnsMid * 0.6 + isCopper * 0.4); f0Scalar = 0.84; sss = 0.0; coat = 0.18; coatRough = 0.12;
    } else if (vMat > 193.5) {
      // 194 GearLeather: Stage 4.38 distressed pull-up saddle/charcoal leather (boots, belts, vests, coats, aprons!)
      float peb = voronoiEdge3(vRestPos * 540.0 + vec3(nCnsMac * 0.85));
      float lCrease = sin(vRestPos.y * 46.0 + vRestPos.x * 28.0 + nCnsMac * 6.0) * 0.55
                    + cos(vRestPos.y * 92.0 - vRestPos.z * 38.0 + nCnsMid * 4.2) * 0.45;
      float pullUp = smoothstep(0.28, 0.88, lCrease * 0.5 + 0.5) * smoothstep(0.35, 0.92, bakedAo);
      float worn = smoothstep(0.30, 0.84, nCnsMac * 0.55 + nCnsMid * 0.45);
      vec3 lDark = mix(vec3(0.030, 0.026, 0.024), vec3(0.118, 0.062, 0.028), clamp(uClothColor3.a, 0.0, 1.0));
      vec3 lPull = mix(lDark * 1.45 + vec3(0.022, 0.018, 0.014), lDark * vec3(1.85, 1.55, 1.18) + vec3(0.030, 0.018, 0.008), clamp(uClothColor3.a, 0.0, 1.0));
      baseCol = mix(lDark * 0.66, lDark * 1.48, worn * 0.58 + smoothstep(0.08, 0.36, peb) * 0.42);
      baseCol = mix(baseCol, lPull, pullUp * 0.42);
      baseCol *= (0.78 + 0.28 * clamp(lCrease * 0.5 + 0.5, 0.0, 1.0));
      n = normalize(n + vec3((peb - 0.35) * 0.095 * uRelief + lCrease * 0.055 * uRelief, (nCnsFin - 0.5) * 0.048 * uRelief, 0.0));
      rough = clamp(mix(0.60, 0.24, worn * 0.65 + pullUp * 0.35), 0.20, 0.68);
      coat = 0.24 + 0.16 * pullUp; coatRough = mix(0.22, 0.11, pullUp); f0Scalar = 0.044; sss = 0.04;
      epimysSheen = 0.16; epimysCol = vec3(0.68, 0.58, 0.48);
    } else if (vMat > 187.5) {
      // 188..193 Stage 4.17 Physical Woven Textiles (outer knit/hoodie cotton, heavy wool/waxed/quilted, plaid flannel, rib knit, denim/cargo, accents)
      vec3 cAct = (vMat > 192.5) ? uClothColor3.rgb :
                  (vMat > 191.5) ? uClothColor2.rgb :
                  (vMat > 189.5) ? uClothColor1.rgb : uClothColor0.rgb;
      float cHas = step(0.004, cAct.r + cAct.g + cAct.b);
      vec3 fabCol = mix(vec3(0.14, 0.16, 0.19), clamp(cAct, vec3(0.012), vec3(0.92)), cHas);

      // Stage 4.28 Analytical fwidth Gaussian MIP Band-Limiting for Procedural Textiles:
      // Keeps macro fabric weaves razor-sharp while eliminating 100% of full-body Nyquist wood-grain Moire!
      float pxCloth = max(length(dFdx(vRestPos)), length(dFdy(vRestPos)));
      float fWeave  = exp(-0.5 * pow(1650.0 * pxCloth * 0.52, 2.0));
      float fRib    = exp(-0.5 * pow(740.0  * pxCloth * 0.52, 2.0));
      float fYarn   = exp(-0.5 * pow(1420.0 * pxCloth * 0.52, 2.0));
      float fTwill  = exp(-0.5 * pow(1850.0 * pxCloth * 0.52, 2.0));
      float fHb     = exp(-0.5 * pow(1400.0 * pxCloth * 0.52, 2.0));

      float rawWeave = 0.5 + 0.25 * (sin(vRestPos.x * 1650.0) * cos(vRestPos.y * 1650.0) + sin(vRestPos.z * 1650.0));
      float weave = mix(0.5, rawWeave, fWeave);
      float clothBump = 0.0;
      float clothBumpScale = 0.020;
      // Stage 4.38 Clothing 4.0 Multi-Scale Photographic Drapery, Joint Tension Creases & Armhole Scye Seams:
      // Combines macro vertical gravity folds (~6 cm), joint-localized elbow/axilla/waist tension pleats, and fine ripple!
      float cMacro = sin(vRestPos.x * 38.0 + vRestPos.z * 26.0 + nCnsMac * 5.8) * 0.55
                   + cos(vRestPos.y * 34.0 + vRestPos.x * 24.0 + nCnsMac * 4.4) * 0.45;
      float jointBand = (1.0 - smoothstep(0.0, 0.08, abs(vRestPos.y - 1.15)))   // Elbow / mid-torso crease band
                      + (1.0 - smoothstep(0.0, 0.09, abs(vRestPos.y - 1.36)))   // Axilla / deltoid tension rays
                      + (1.0 - smoothstep(0.0, 0.09, abs(vRestPos.y - 0.99)));  // Waist / belt gathering band
      float cJoint = sin(vRestPos.y * 86.0 - abs(vRestPos.x) * 48.0 + nCnsMid * 4.6) * clamp(jointBand, 0.25, 1.25);
      float cFine  = cos(vRestPos.y * 145.0 + vRestPos.z * 52.0 + nCnsMid * 4.0) * 0.35;
      float cFold  = clamp(cMacro * 0.52 + cJoint * 0.36 + cFine * 0.22, -1.0, 1.0);
      // Stitched armhole scye seam separating shoulder cap from torso (breaks smooth one-piece neoprene illusion!)
      float scyeBand = (1.0 - smoothstep(0.0025, 0.011, abs(abs(vRestPos.x) - 0.162))) *
                       smoothstep(1.24, 1.31, vRestPos.y) * (1.0 - smoothstep(1.44, 1.49, vRestPos.y));
      // Subtle tailored double-needle outseam topstitching along lateral trouser & sleeve seams!
      float outseamLine = smoothstep(0.82, 0.98, abs(nGeo.x)) * (1.0 - smoothstep(0.0022, 0.0068, abs(vRestPos.z + 0.004)));
      float stitchDash  = 0.5 + 0.5 * sin(vRestPos.y * 1150.0);
      float topstitch   = max(outseamLine, scyeBand * 0.85) * mix(0.5, stitchDash, fYarn) * 0.38;

      if (vMat < 188.5) {
        // 188 ClothLayer0Cotton: outer chunky ribbed knit cardigan (uClothColor0.a > 0.55) OR soft brushed cotton hoodie!
        float isKnit = smoothstep(0.50, 0.62, uClothColor0.a);
        float rib = mix(0.5, 0.5 + 0.5 * cos(vRestPos.x * 680.0 + vRestPos.z * 680.0 + nCnsMac * 2.2), fRib);
        float cable = mix(0.5, 0.5 + 0.5 * sin(vRestPos.y * 1280.0 + rib * 3.14), fYarn);
        vec3 knitCol = fabCol * (0.70 + 0.44 * rib) * (0.86 + 0.24 * cable);
        vec3 cotCol = fabCol * (0.86 + 0.22 * weave) * (0.90 + 0.18 * nCnsMac);
        fabCol = mix(cotCol, knitCol, isKnit);
        clothBump = mix(weave * 0.42 + cFold * 0.58, rib * 0.80 + cable * 0.28 + cFold * 0.30, isKnit);
        clothBumpScale = mix(0.042, 0.064, isKnit);
        rough = mix(0.84, 0.90, isKnit); epimysSheen = mix(0.46, 0.68, isKnit);
      } else if (vMat > 190.5 && vMat < 191.5) {
        // 191 ClothLayer1Knit: chunky vertical ribbed wool knit sweater/gaiter (`uClothColor1.rgb`)!
        float rib = mix(0.5, 0.5 + 0.5 * cos(vRestPos.x * 740.0 + vRestPos.z * 740.0 + nCnsMac * 2.0), fRib);
        float yarn = mix(0.5, 0.5 + 0.5 * sin(vRestPos.y * 1420.0 + rib * 3.14), fYarn);
        fabCol *= (0.72 + 0.42 * rib) * (0.86 + 0.24 * yarn);
        clothBump = rib * 0.78 + yarn * 0.28 + cFold * 0.28;
        clothBumpScale = 0.060;
        rough = 0.89; epimysSheen = 0.66;
      } else if (vMat > 191.5 && vMat < 192.5) {
        // 192 ClothLayer2Trousers: band-limited indigo denim / rugged cargo twill / thermal knit weave + outseam topstitch!
        float twill = mix(0.5, 0.5 + 0.5 * sin((vRestPos.x + vRestPos.y + vRestPos.z) * 1850.0), fTwill);
        fabCol *= (0.84 + 0.26 * twill) * (0.89 + 0.20 * nCnsMac);
        fabCol = mix(fabCol, min(vec3(0.85), fabCol * 1.48 + vec3(0.06, 0.05, 0.03)), topstitch);
        clothBump = twill * 0.52 + cFold * 0.52 + outseamLine * 0.24;
        clothBumpScale = 0.042;
        rough = 0.83; epimysSheen = 0.36;
      } else if (vMat > 189.5 && vMat < 190.5) {
        // 190 ClothLayer1Shirt: crisp medical scrub / blouse OR orthogonal triplanar tartan plaid flannel!
        if (uClothPattern.x > 0.20) {
          // True orthogonal triplanar plaid (`x` on front/back, `z` on flanks/sleeves -> ZERO melted contour rings!)
          float sideBlend = smoothstep(0.38, 0.72, abs(nGeo.x));
          float ux = mix(vRestPos.x, vRestPos.z, sideBlend) * 42.0;
          float uy = vRestPos.y * 42.0;
          float bx = smoothstep(0.56, 0.70, abs(sin(ux * 3.14159)));
          float by = smoothstep(0.56, 0.70, abs(sin(uy * 3.14159)));
          float thinX = smoothstep(0.92, 0.98, abs(cos(ux * 3.14159))) * fRib;
          float thinY = smoothstep(0.92, 0.98, abs(cos(uy * 3.14159))) * fRib;
          vec3 darkCheck = vec3(0.045, 0.052, 0.042);
          vec3 rustAccent = vec3(0.32, 0.14, 0.06);
          vec3 creamLine = vec3(0.52, 0.44, 0.32);
          fabCol = mix(fabCol, darkCheck, clamp((bx + by) * 0.48 * uClothPattern.x, 0.0, 0.78));
          fabCol = mix(fabCol, rustAccent, bx * by * 0.62 * uClothPattern.x);
          fabCol = mix(fabCol, creamLine, clamp((thinX + thinY) * 0.48 * uClothPattern.x, 0.0, 0.60));
        }
        fabCol *= (0.89 + 0.18 * weave);
        clothBump = weave * 0.46 + cFold * 0.54;
        clothBumpScale = 0.038;
        rough = 0.79; epimysSheen = 0.32;
      } else {
        // 189/193 Outer coat/jacket/vest/apron/fleece (quilted diamond pillow relief, herringbone tweed, waxed sheen!)
        float puff = 0.0;
        if (vMat < 189.5 && uClothPattern.y > 0.20) {
          float q1 = abs(fract((vRestPos.x + vRestPos.y + vRestPos.z) * 16.5) - 0.5);
          float q2 = abs(fract((vRestPos.x - vRestPos.y + vRestPos.z) * 16.5) - 0.5);
          float qMin = min(q1, q2);
          float stitch = 1.0 - smoothstep(0.018, 0.068, qMin);
          puff = smoothstep(0.018, 0.34, qMin) * uClothPattern.y;
          fabCol *= (1.0 - 0.46 * stitch * uClothPattern.y) * (0.90 + 0.18 * puff);
        }
        if (uClothPattern.w > 0.20 && uClothPattern.w < 0.84 && vMat > 192.5) {
          float hb = mix(0.5, 0.5 + 0.5 * sin((vRestPos.x * 1400.0 + abs(fract(vRestPos.y * 85.0) - 0.5) * 40.0)), fHb);
          fabCol *= (0.76 + 0.42 * hb);
          puff += hb * 0.42;
        }
        fabCol *= (0.84 + 0.24 * weave) * (0.88 + 0.22 * nCnsMac);
        fabCol = mix(fabCol, min(vec3(0.88), fabCol * 1.38 + vec3(0.04)), topstitch * 0.72);
        clothBump = weave * 0.42 + cFold * 0.52 + puff * 0.80 + outseamLine * 0.22;
        clothBumpScale = (puff > 0.05) ? 0.058 : 0.042;
        float wax = (vMat < 189.5) ? clamp(uClothColor0.a, 0.0, 1.0) : 0.25;
        rough = mix(0.86, 0.50, wax * 0.68);
        epimysSheen = mix(0.58, 0.28, wax);
      }
      // Stage 4.38 + Tactile Weave 2.0: Woven yarn slub variation, crisp fold troughs, armhole seam AO & Charlie micro-fuzz!
      float yarnSlub  = fbm3(vec3(vRestPos.x * 340.0, vRestPos.y * 82.0, vRestPos.z * 340.0)) * 0.52
                      + fbm3(vec3(vRestPos.x * 82.0, vRestPos.y * 340.0, vRestPos.z * 82.0)) * 0.48;
      float slubMod   = mix(1.0, 0.84 + 0.32 * yarnSlub, clamp(fRib * 0.85 + 0.25, 0.0, 1.0));
      float fold01    = clamp(cFold * 0.5 + 0.5, 0.0, 1.0);
      float foldPeak  = smoothstep(0.60, 0.96, fold01) * smoothstep(0.45, 0.92, bakedAo);
      float foldTrough = 1.0 - smoothstep(0.05, 0.48, fold01);
      fabCol *= (0.72 + 0.36 * fold01) * (1.0 - 0.30 * scyeBand) * slubMod;
      fabCol = mix(fabCol, min(vec3(0.92), fabCol * 1.22 + vec3(0.022, 0.020, 0.018)), foldPeak * 0.34);
      fabCol = mix(fabCol, fabCol * 0.64, foldTrough * 0.44);
      clothBump += cFold * 0.48 + (yarnSlub - 0.5) * 0.36 - scyeBand * 0.42;
      clothBumpScale *= 1.85;
      // Screen-space tangent normal perturbation for authentic woven textile thread & crisp 3D fold shading!
      {
        vec3 dPdxC = dFdx(vWorldPos), dPdyC = dFdy(vWorldPos);
        vec3 r1C = cross(dPdyC, n), r2C = cross(n, dPdxC);
        float detC = dot(dPdxC, r1C);
        if (abs(detC) > 1e-8) {
          n = normalize(n - (r1C * dFdx(clothBump) + r2C * dFdy(clothBump)) * (sign(detC) * clothBumpScale * uRelief / max(abs(detC), 1e-4)));
        }
      }
      // Authentic workshop oil grime patina (Kemal, Artjom, Nico!)
      if (uClothPattern.z > 0.10) {
        float grime = smoothstep(0.45, 0.88, nCnsMac * 0.70 + nCnsMid * 0.30) * uClothPattern.z;
        fabCol = mix(fabCol, fabCol * 0.42 + vec3(0.015, 0.014, 0.012), grime * 0.62);
        rough = mix(rough, 0.48, grime * 0.45);
      }
      baseCol = fabCol;
      coat = 0.0; f0Scalar = 0.036; sss = 0.04;
      // Desaturated bright cotton/wool Charlie velvet rim fuzz (replaces shiny clay edge highlight!)
      float fabLum = dot(fabCol, vec3(0.2126, 0.7152, 0.0722));
      epimysCol = min(vec3(0.96), mix(fabCol, vec3(fabLum), 0.48) * 1.45 + vec3(0.18));
    } else if (vMat > 185.5) {
      // Stage 3 (v112) Marschner (2003) / Chiang (2016) Physical Alpha-Keratin Hair Strands (186=Pigmented, 187=Silver-Gray):
      // Uses exact 3D strand tangent in `vFiberDir`, longitudinal micro-striations, and dual-lobe cuticle anisotropy!
      bool isGrayStrand = (vMat > 186.5);
      float hairAct = step(0.005, uHairColor.x + uHairColor.y + uHairColor.z);
      vec3 pigCol = mix(vec3(0.28, 0.20, 0.10), clamp(uHairColor.rgb, vec3(0.010), vec3(0.90)), hairAct);
      float hairRough = mix(0.28, clamp(uHairParams.z, 0.16, 0.50), hairAct);
      vec3 fRawH = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(0.0, -1.0, 0.0);
      vec3 tProjH = fRawH - n * dot(fRawH, n);
      vec3 tHair = (dot(tProjH, tProjH) > 1e-4) ? normalize(tProjH) : normalize(cross(n, vec3(1.0, 0.0, 0.0)));
      vec3 bHair = normalize(cross(n, tHair));
      anisoT = tHair; anisoB = bHair; anisoActive = 1.0;

      // Micro-fiber sub-strand grooves perpendicular to strand tangent (`bHair`) + natural per-strand melanin jitter!
      vec2 fibH = evalFiberField(vRestPos, tHair, bHair, 0.016, 6200.0, 0.14);
      float rootTip = clamp(bakedAo, 0.12, 1.0);
      // Natural per-strand sun-bleach / melanin shift across neighboring strands (no uniform painted wig color!)
      float strandMel = (fibH.x - 0.5) * 0.24 + (nCnsMid - 0.5) * 0.16;
      vec3 pigVaried = clamp(pigCol * vec3(1.0 + strandMel * 1.05, 1.0 + strandMel * 0.88, 1.0 + strandMel * 0.65),
                             vec3(0.008), vec3(0.92));
      // Warm organic ivory-silver & peppered ash variation (eliminates cold chalky blue-gray plastic beards/hair!)
      float ashSalt = smoothstep(0.28, 0.82, nCnsMac * 0.55 + nCnsMid * 0.45);
      vec3 silverCol = mix(vec3(0.36, 0.35, 0.34), vec3(0.80, 0.79, 0.76), clamp(fibH.x * 0.44 + ashSalt * 0.56, 0.0, 1.0));
      vec3 strandCol = isGrayStrand ? silverCol : (pigVaried * (0.84 + 0.38 * fibH.x) * (0.88 + 0.24 * nCnsMac));
      // Albedo-dependent multiple-scattering root floor with natural depth under beard & scalp canopy!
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
    } else if (vMat > 184.5) {
      // 185 MammaryParenchyma (+28 HU): soft blush-ivory compound tubuloalveolar mammary acini & fibrous septa
      vec3 wMp = vec3(nCnsMac, fbm3(vRestPos * 58.0 + vec3(4.1, 2.3, 1.7)), nCnsMid);
      float vAc = voronoiEdge3(vRestPos * 235.0 + wMp * 0.72);
      float septa = 1.0 - smoothstep(0.03, 0.18, vAc);
      float acin = smoothstep(0.12, 0.84, vAc * 0.72 + nCnsMid * 0.28);
      baseCol = mix(vec3(0.74, 0.49, 0.51), vec3(0.94, 0.82, 0.78), acin);
      baseCol = mix(baseCol, vec3(0.91, 0.87, 0.84), septa * 0.34);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.044 * uRelief, (acin - 0.5) * 0.042 * uRelief, (nCnsFin - 0.5) * 0.020 * uRelief));
      rough = mix(0.40, 0.24, acin); sss = 0.80; coat = 0.30; coatRough = 0.20; f0Scalar = 0.042;
      epimysSheen = 0.22; epimysCol = vec3(1.00, 0.94, 0.92);
      sssTint = vec3(0.98, 0.54, 0.48);
    } else if (vMat > 183.5) {
      // 184 VisceralAdipose (-88 HU; Bashkatov 2005 / Salomatina 2006 biological carotenoid optics):
      // Rich saffron-amber 3D convex omental/perirenal/epicardial/Hoffa fat lobules framed by
      // matte rose-ivory collagen septa & microvascular threads, zero broad vinyl clearcoat!
      vec3 wVa = vec3(nCnsMac, fbm3(vRestPos * 38.0 + vec3(2.9, 6.1, 3.4)), nCnsMid) - 0.5;
      float vMac = voronoiEdge3(vRestPos * 62.0 + wVa * 0.85);
      float vLob = voronoiEdge3(vRestPos * 165.0 + wVa * 0.92);
      float septMac = 1.0 - smoothstep(0.015, 0.21, vMac);
      float septLob = 1.0 - smoothstep(0.015, 0.17, vLob);
      float sept = clamp(septMac * 0.72 + septLob * 0.44, 0.0, 1.0);
      float hMac = sqrt(clamp(vMac * 1.35, 0.0, 1.0));
      float hLob = sqrt(clamp(vLob * 1.35, 0.0, 1.0));
      float dome = clamp(hLob * 0.56 + hMac * 0.44, 0.0, 1.0) * (1.0 - sept * 0.48);
      float cap = smoothstep(0.68, 0.92, nCnsMid * 0.55 + nCnsFin * 0.45) * sept;
      vec3 deepAmber = vec3(0.40, 0.19, 0.025);
      vec3 brightSaffron = vec3(0.80, 0.48, 0.082);
      baseCol = mix(deepAmber, brightSaffron, dome * 0.68 + nCnsMac * 0.24 + nCnsMid * 0.08);
      baseCol = mix(baseCol, vec3(0.76, 0.56, 0.44), sept * 0.30);
      baseCol = mix(baseCol, vec3(0.54, 0.12, 0.11), cap * 0.48);
      baseCol *= mix(1.0, 0.68, sept);
      float pxV = length(fwidth(vRestPos));
      float fadeMacV = 1.0 - smoothstep(0.0028, 0.0110, pxV);
      float fadeLobV = 1.0 - smoothstep(0.0010, 0.0046, pxV);
      float eVm = 0.0032;
      vec3 gVm = vec3(
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(eVm, 0.0, 0.0)) * 62.0 + wVa * 0.85) * 1.35, 0.0, 1.0)) - hMac,
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eVm, 0.0)) * 62.0 + wVa * 0.85) * 1.35, 0.0, 1.0)) - hMac,
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eVm)) * 62.0 + wVa * 0.85) * 1.35, 0.0, 1.0)) - hMac);
      float eVl = 0.0015;
      vec3 gVl = vec3(
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(eVl, 0.0, 0.0)) * 165.0 + wVa * 0.92) * 1.35, 0.0, 1.0)) - hLob,
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eVl, 0.0)) * 165.0 + wVa * 0.92) * 1.35, 0.0, 1.0)) - hLob,
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eVl)) * 165.0 + wVa * 0.92) * 1.35, 0.0, 1.0)) - hLob);
      vec3 gTotV = gVm * (0.20 * fadeMacV) + gVl * (0.14 * fadeLobV);
      gTotV -= n * dot(gTotV, n);
      n = normalize(n - gTotV * uRelief);
      rough = mix(0.66, 0.34, dome * (1.0 - sept));
      sss = mix(0.48, 0.92, dome * (1.0 - sept));
      coat = 0.36 * pow(dome, 2.8) * (1.0 - sept);
      coatRough = 0.11; f0Scalar = 0.033;
      epimysSheen = 0.12; epimysCol = vec3(1.00, 0.88, 0.62);
      sssTint = vec3(1.00, 0.46, 0.06);
    } else if (vMat > 182.5) {
      // 183 ChyleLacteal (~+12 HU): luminous opalescent milky-ivory-celadon Cisterna Chyli & mesenteric lacteals
      float bead = 0.5 + 0.5 * sin(vRestPos.y * 360.0 + nCnsMac * 3.5);
      float milk = smoothstep(0.16, 0.86, bead * 0.48 + nCnsMid * 0.52);
      baseCol = mix(vec3(0.66, 0.84, 0.72), vec3(0.92, 0.96, 0.86), milk);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.024 * uRelief, (nCnsFin - 0.5) * 0.020 * uRelief, 0.0));
      rough = mix(0.18, 0.09, milk); sss = 0.84; coat = 0.80; coatRough = 0.065; f0Scalar = 0.048;
      epimysSheen = 0.28; epimysCol = vec3(0.94, 1.00, 0.94);
      sssTint = vec3(0.76, 0.98, 0.78);
    } else if (vMat > 181.5) {
      // 182 LymphoidMalt (~+36 HU): crypt-textured warm rose-coral Waldeyer tonsils & Peyer/appendiceal MALT
      float crypt = smoothstep(0.18, 0.84, nCnsMac * 0.36 + nCnsMid * 0.42 + nCnsFin * 0.22);
      float foll  = smoothstep(0.28, 0.78, noise3(vRestPos * 760.0));
      baseCol = mix(vec3(0.58, 0.24, 0.30), vec3(0.84, 0.46, 0.48), crypt * 0.65 + foll * 0.35);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.060 * uRelief, (foll - 0.5) * 0.052 * uRelief, (nCnsFin - 0.5) * 0.032 * uRelief));
      rough = mix(0.28, 0.16, crypt); sss = 0.74; coat = 0.64; coatRough = 0.095; f0Scalar = 0.047;
      epimysSheen = 0.22; epimysCol = vec3(1.00, 0.82, 0.84);
      sssTint = vec3(0.98, 0.34, 0.38);
    } else if (vMat > 180.5) {
      // 181 AutonomicGanglion (~35 HU): rich warm amber-copper sympathetic, prevertebral & dorsal root ganglion capsule
      float gang = smoothstep(0.18, 0.84, nCnsMac * 0.45 + nCnsMid * 0.40 + nCnsFin * 0.15);
      baseCol = mix(vec3(0.56, 0.25, 0.06), vec3(0.86, 0.50, 0.12), gang);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.032 * uRelief, (nCnsFin - 0.5) * 0.028 * uRelief, 0.0));
      rough = mix(0.26, 0.16, gang); sss = 0.62; coat = 0.66; coatRough = 0.095; f0Scalar = 0.046;
      epimysSheen = 0.26; epimysCol = vec3(1.00, 0.82, 0.42);
      sssTint = vec3(1.00, 0.56, 0.14);
    } else if (vMat > 179.5) {
      // 180 ReproductivePeritonealFold (~28 HU): ultra-delicate silky translucent blush-ivory mesometrium/mesosalpinx
      float silk = smoothstep(0.16, 0.86, nCnsMac * 0.45 + nCnsMid * 0.40 + nCnsFin * 0.15);
      float capB = smoothstep(0.72, 0.94, nCnsMid * 0.60 + nCnsFin * 0.40);
      baseCol = mix(vec3(0.84, 0.72, 0.69), vec3(0.95, 0.87, 0.84), silk);
      baseCol = mix(baseCol, vec3(0.74, 0.36, 0.38), capB * 0.22);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.025 * uRelief, (nCnsFin - 0.5) * 0.020 * uRelief, 0.0));
      rough = mix(0.38, 0.24, silk); sss = 0.78; coat = 0.38; coatRough = 0.16; f0Scalar = 0.044;
      epimysSheen = 0.28; epimysCol = vec3(1.00, 0.94, 0.92);
      sssTint = vec3(0.98, 0.64, 0.58);
    } else if (vMat > 178.5) {
      // 179 ReproductiveFollicleFluid (~12 HU): luminous opalescent amber-pearl antral/Graafian follicle & SV chamber
      float glow = smoothstep(0.18, 0.86, nCnsMac * 0.52 + nCnsMid * 0.48);
      baseCol = mix(vec3(0.82, 0.68, 0.52), vec3(0.97, 0.90, 0.76), glow);
      rough = mix(0.14, 0.07, glow); sss = 0.86; coat = 0.86; coatRough = 0.055; f0Scalar = 0.048;
      epimysSheen = 0.26; epimysCol = vec3(1.00, 0.98, 0.90);
      sssTint = vec3(1.00, 0.82, 0.46);
    } else if (vMat > 177.5) {
      // 178 ReproductiveGlandularStroma (~38 HU): warm salmon-amber prostatic PZ/TZ acini & testicular seminiferous tubules
      float acin = smoothstep(0.16, 0.84, nCnsMid * 0.48 + nCnsFin * 0.52);
      float tub  = smoothstep(0.24, 0.78, noise3(vRestPos * 920.0));
      baseCol = mix(vec3(0.68, 0.40, 0.30), vec3(0.88, 0.64, 0.50), acin * 0.65 + tub * 0.35);
      n = normalize(n + vec3((nCnsFin - 0.5) * 0.065 * uRelief, (tub - 0.5) * 0.055 * uRelief, (nCnsMid - 0.5) * 0.035 * uRelief));
      rough = mix(0.36, 0.22, acin); sss = 0.68; coat = 0.46; coatRough = 0.13; f0Scalar = 0.046;
      epimysSheen = 0.18; epimysCol = vec3(0.98, 0.86, 0.78);
      sssTint = vec3(0.98, 0.48, 0.30);
    } else if (vMat > 176.5) {
      // 177 ReproductiveJunctionalZone (~44 HU): dense dark burgundy-plum uterine archimetra & prostatic central zone/capsule
      float jz = smoothstep(0.18, 0.84, nCnsMac * 0.45 + nCnsMid * 0.38 + nCnsFin * 0.17);
      baseCol = mix(vec3(0.24, 0.072, 0.098), vec3(0.42, 0.155, 0.185), jz);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.045 * uRelief, (nCnsFin - 0.5) * 0.038 * uRelief, 0.0));
      rough = mix(0.32, 0.19, jz); sss = 0.62; coat = 0.54; coatRough = 0.115; f0Scalar = 0.047;
      epimysSheen = 0.16; epimysCol = vec3(0.88, 0.64, 0.68);
      sssTint = vec3(0.92, 0.20, 0.22);
    } else if (vMat > 175.5) {
      // 176 LymphNode (+32 HU): encapsulated smooth jade-emerald/sage kidney-bean regional lymph node
      float caps = smoothstep(0.18, 0.84, nCnsMid * 0.60 + nCnsFin * 0.40);
      baseCol = mix(vec3(0.16, 0.42, 0.25), vec3(0.32, 0.62, 0.39), caps);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.04 * uRelief, (nCnsFin - 0.5) * 0.03 * uRelief, 0.0));
      rough = mix(0.24, 0.14, caps); sss = 0.68; coat = 0.66; coatRough = 0.095; f0Scalar = 0.047;
      epimysSheen = 0.22; epimysCol = vec3(0.76, 0.96, 0.80);
      sssTint = vec3(0.42, 0.88, 0.52);
    } else if (vMat > 174.5) {
      // 175 LymphaticVessel (+15 HU): luminous pearlescent celadon-jade beaded collecting ducts & Cisterna Chyli
      float bead = 0.5 + 0.5 * sin(vRestPos.y * 420.0 + nCnsMac * 4.0);
      float chyle = smoothstep(0.18, 0.84, bead * 0.52 + nCnsMid * 0.48);
      baseCol = mix(vec3(0.36, 0.68, 0.46), vec3(0.66, 0.88, 0.68), chyle);
      rough = mix(0.20, 0.11, chyle); sss = 0.76; coat = 0.72; coatRough = 0.08; f0Scalar = 0.048;
      epimysSheen = 0.24; epimysCol = vec3(0.84, 0.99, 0.86);
      sssTint = vec3(0.56, 0.94, 0.64);
    } else if (vMat > 173.5) {
      // 174 ReproductiveMucosa (~34 HU): lush velvety crimson-coral endometrium, tubal fimbriae, arbor vitae & vaginal rugae
      float fold = smoothstep(0.14, 0.86, nCnsMac * 0.30 + nCnsMid * 0.44 + nCnsFin * 0.26);
      float capV = smoothstep(0.74, 0.94, nCnsMid * 0.60 + nCnsFin * 0.40);
      baseCol = mix(vec3(0.58, 0.14, 0.18), vec3(0.88, 0.40, 0.40), fold);
      baseCol = mix(baseCol, vec3(0.44, 0.08, 0.11), capV * 0.26);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.052 * uRelief, (nCnsFin - 0.5) * 0.046 * uRelief, (nCnsMac - 0.5) * 0.032 * uRelief));
      rough = mix(0.26, 0.14, fold); sss = 0.80; coat = 0.74; coatRough = 0.085; f0Scalar = 0.047;
      epimysSheen = 0.24; epimysCol = vec3(1.00, 0.78, 0.80);
      sssTint = vec3(0.99, 0.26, 0.26);
    } else if (vMat > 172.5) {
      // 173 ReproductiveGonad (~35 HU): glistening pearly alabaster-ivory tunica albuginea (ovary/testis) & SV/epididymis capsule
      float boss = smoothstep(0.16, 0.86, nCnsMac * 0.48 + nCnsMid * 0.36 + nCnsFin * 0.16);
      float sulc = 1.0 - smoothstep(0.18, 0.50, nCnsMac * 0.62 + nCnsMid * 0.38);
      baseCol = mix(vec3(0.76, 0.64, 0.58), vec3(0.94, 0.88, 0.83), boss);
      baseCol = mix(baseCol, vec3(0.62, 0.46, 0.44), sulc * 0.22);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.048 * uRelief, (nCnsFin - 0.5) * 0.038 * uRelief, (nCnsMac - 0.5) * 0.025 * uRelief));
      rough = mix(0.32, 0.18, boss); sss = 0.72; coat = 0.56; coatRough = 0.12; f0Scalar = 0.046;
      epimysSheen = 0.24; epimysCol = vec3(1.00, 0.95, 0.92);
      sssTint = vec3(0.96, 0.54, 0.46);
    } else if (vMat > 171.5) {
      // 172 ReproductiveUterusProstate (~40 HU): silk-smooth glistening serosal myometrium / prostatic pseudocapsule (ZERO mud-crack tiles!)
      float mott = smoothstep(0.16, 0.86, nCnsMac * 0.48 + nCnsMid * 0.36 + nCnsFin * 0.16);
      float fasc = smoothstep(0.22, 0.82, noise3(vRestPos * 680.0 + vec3(nCnsMac * 3.5)));
      float capB = pow(clamp(nCnsMid * 0.60 + nCnsFin * 0.40, 0.0, 1.0), 3.6);
      baseCol = mix(vec3(0.49, 0.21, 0.23), vec3(0.74, 0.41, 0.41), mott * 0.72 + fasc * 0.28);
      baseCol = mix(baseCol, vec3(0.38, 0.12, 0.16), capB * 0.22);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.036 * uRelief, (fasc - 0.5) * 0.032 * uRelief, (nCnsFin - 0.5) * 0.024 * uRelief));
      rough = mix(0.34, 0.21, mott); sss = 0.70; coat = 0.52; coatRough = 0.125; f0Scalar = 0.046;
      epimysSheen = 0.22; epimysCol = vec3(0.97, 0.80, 0.81);
      sssTint = vec3(0.96, 0.29, 0.26);
    } else if (vMat > 170.5) {
      // 171 EndocrineThymus (+10 -> -55 HU): pinkish-peach lymphoid thymus -> golden adipose involution w/ uAgeMorph!
      float lob = smoothstep(0.22, 0.78, nCnsMid * 0.65 + nCnsFin * 0.35);
      vec3 youngCol = mix(vec3(0.68, 0.45, 0.41), vec3(0.84, 0.65, 0.56), lob);
      vec3 agedFat  = mix(vec3(0.76, 0.58, 0.24), vec3(0.91, 0.78, 0.40), lob);
      baseCol = mix(youngCol, agedFat, clamp(ageOss * 0.92, 0.0, 0.92));
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.05 * uRelief, (nCnsFin - 0.5) * 0.04 * uRelief, 0.0));
      rough = mix(0.30, 0.20, lob); sss = 0.68; coat = 0.50; coatRough = 0.13; f0Scalar = 0.045;
      epimysSheen = 0.16; epimysCol = vec3(0.96, 0.86, 0.72);
      sssTint = mix(vec3(0.96, 0.46, 0.38), vec3(0.98, 0.74, 0.26), ageOss);
    } else if (vMat > 169.5) {
      // 170 EndocrineThyroid (+85 HU): vascular iodine-rich reddish-plum finely lobulated thyroid parenchyma
      float lob = smoothstep(0.18, 0.82, nCnsMid * 0.60 + nCnsFin * 0.40);
      float cap = smoothstep(0.74, 0.92, nCnsMac * 0.55 + nCnsMid * 0.45);
      baseCol = mix(vec3(0.42, 0.11, 0.13), vec3(0.66, 0.23, 0.24), lob);
      baseCol = mix(baseCol, vec3(0.54, 0.10, 0.12), cap * 0.32);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.055 * uRelief, (nCnsFin - 0.5) * 0.045 * uRelief, 0.0));
      rough = mix(0.24, 0.14, lob); sss = 0.66; coat = 0.68; coatRough = 0.09; f0Scalar = 0.048;
      epimysSheen = 0.20; epimysCol = vec3(0.96, 0.72, 0.74);
      sssTint = vec3(0.98, 0.24, 0.20);
    } else if (vMat > 168.5) {
      // 169 HeartEndocardiumWall (~46 HU): beveled thick myocardial cut rim + glistening trabeculae carneae ridges!
      float trab = 0.5 + 0.5 * sin(vRestPos.x * 480.0 + vRestPos.y * 340.0 + nCnsMac * 6.0)
                       * cos(vRestPos.y * 420.0 - vRestPos.z * 360.0 + nCnsMid * 3.5);
      float mott = smoothstep(0.14, 0.86, trab * 0.58 + nCnsMid * 0.42);
      baseCol = mix(vec3(0.30, 0.048, 0.055), vec3(0.62, 0.175, 0.170), mott);
      n = normalize(n + vec3(0.0, (trab - 0.5) * 0.055 * uRelief, 0.0));
      rough = mix(0.26, 0.14, mott); sss = 0.68; coat = 0.66; coatRough = 0.095; f0Scalar = 0.048;
      epimysSheen = 0.20; epimysCol = vec3(0.96, 0.72, 0.74);
      sssTint = vec3(0.98, 0.22, 0.18);
    } else if (vMat > 167.5) {
      // 168 LiverCutParenchyma (~58 HU): rich mahogany classic hexagonal lobular ("nutmeg") cut hepatic parenchyma!
      float lobA = abs(sin(vRestPos.x * 520.0 + nCnsMac * 5.0) * cos(vRestPos.y * 520.0 + nCnsMid * 3.2));
      float lobB = smoothstep(0.18, 0.78, nCnsFin * 0.55 + lobA * 0.45);
      float portalDot = smoothstep(0.76, 0.92, nCnsMid * 0.6 + nCnsFin * 0.4);
      vec3 sinCol = mix(vec3(0.17, 0.030, 0.025), vec3(0.38, 0.085, 0.068), lobB);
      baseCol = mix(sinCol, vec3(0.56, 0.30, 0.24), portalDot * 0.36);
      rough = mix(0.24, 0.13, lobB); sss = 0.58; coat = 0.68; coatRough = 0.09; f0Scalar = 0.048;
      epimysSheen = 0.16; epimysCol = vec3(0.90, 0.62, 0.60);
      sssTint = vec3(0.92, 0.18, 0.14);
    } else if (vMat > 166.5) {
      // 167 LungCutParenchyma (~-760 HU): spongy porous alveolar honeycombing cut lung face w/ septal micro-vessels!
      float alv1 = smoothstep(0.22, 0.74, nCnsFin * 0.56 + (0.5 + 0.5 * sin(vRestPos.x * 680.0 + nCnsMid * 5.0) * sin(vRestPos.y * 680.0 - nCnsMac * 4.0)) * 0.44);
      float alvPore = 1.0 - smoothstep(0.18, 0.46, nCnsFin);
      float anthrac = smoothstep(0.68, 0.88, nCnsMac * 0.55 + nCnsMid * 0.45) * (0.20 + 0.55 * ageOss);
      vec3 septCol = mix(vec3(0.78, 0.46, 0.48), vec3(0.92, 0.66, 0.66), alv1);
      vec3 poreCol = vec3(0.24, 0.075, 0.095);
      baseCol = mix(septCol, poreCol, alvPore * 0.64);
      baseCol = mix(baseCol, vec3(0.16, 0.16, 0.20), anthrac * 0.42);
      n = normalize(n + vec3((nCnsFin - 0.5) * 0.07 * uRelief, (nCnsMid - 0.5) * 0.07 * uRelief, 0.0));
      rough = mix(0.32, 0.64, alvPore); sss = 0.64; coat = mix(0.42, 0.14, alvPore); coatRough = 0.16; f0Scalar = 0.045;
      epimysSheen = 0.14; epimysCol = vec3(0.96, 0.82, 0.84);
      sssTint = vec3(0.98, 0.36, 0.34);
    } else if (vMat > 165.5) {
      // 166 MeningesDura (~38 HU): fibrous pearlescent silvery-ivory tentorium cerebelli, falx & dura mater
      float weave = 0.5 + 0.25 * (sin(vRestPos.x * 360.0 + vRestPos.z * 320.0 + nCnsMac * 3.0) +
                                  sin(vRestPos.x * 320.0 - vRestPos.z * 360.0 + nCnsMac * 3.0));
      baseCol = mix(vec3(0.74, 0.72, 0.69), vec3(0.90, 0.88, 0.85), weave * 0.52 + nCnsMid * 0.48);
      rough = mix(0.32, 0.20, weave); sss = 0.46; coat = 0.46; coatRough = 0.14; f0Scalar = 0.045;
      epimysSheen = 0.22; epimysCol = vec3(0.96, 0.96, 0.98);
      sssTint = vec3(0.92, 0.82, 0.74);
    } else if (vMat > 164.5) {
      // 165 ChoroidPlexus, Pituitary & Pineal (~42 HU): velvety vascular crimson-coral frond tissue
      float frond = smoothstep(0.18, 0.86, nCnsMid * 0.58 + nCnsFin * 0.42);
      baseCol = mix(vec3(0.46, 0.095, 0.125), vec3(0.82, 0.255, 0.275), frond);
      rough = mix(0.26, 0.14, frond); sss = 0.72; coat = 0.62; coatRough = 0.10; f0Scalar = 0.047;
      epimysSheen = 0.18; epimysCol = vec3(0.98, 0.74, 0.76);
      sssTint = vec3(0.99, 0.24, 0.22);
    } else if (vMat > 163.5) {
      // 164 VentricularCsf (~8 HU): crystalline translucent aqua-cerulean CSF ventricular cast
      float fres = pow(1.0 - max(0.0, dot(n, v)), 2.2);
      baseCol = mix(vec3(0.24, 0.58, 0.78), vec3(0.62, 0.86, 0.96), clamp(fres * 0.62 + nCnsMac * 0.38, 0.0, 1.0));
      rough = mix(0.12, 0.06, fres); sss = 0.80; coat = 0.82; coatRough = 0.06; f0Scalar = 0.052;
      epimysSheen = 0.22; epimysCol = vec3(0.84, 0.96, 1.00);
      sssTint = vec3(0.42, 0.82, 1.00);
    } else if (vMat > 162.5) {
      // 163 BrainstemSpinalCord (~32 HU): pearlescent warm cream-ivory midbrain, pons, medulla & spinal cord
      float trFib = 0.5 + 0.5 * sin(vRestPos.y * 540.0 + nCnsMac * 2.8);
      float mott = smoothstep(0.16, 0.86, nCnsMac * 0.55 + trFib * 0.45);
      baseCol = mix(vec3(0.76, 0.68, 0.61), vec3(0.93, 0.86, 0.79), mott);
      rough = mix(0.26, 0.16, mott); sss = 0.66; coat = 0.56; coatRough = 0.11; f0Scalar = 0.046;
      epimysSheen = 0.16; epimysCol = vec3(0.98, 0.94, 0.90);
      sssTint = vec3(0.98, 0.72, 0.56);
    } else if (vMat > 161.5) {
      // 162 CerebellumFolia (~36 HU): finely horizontally foliated rosy-tan cerebellar cortex!
      float folia = 0.5 + 0.5 * sin(vRestPos.y * 1380.0 + vRestPos.z * 260.0 + nCnsMac * 5.2);
      float folia2 = 0.5 + 0.5 * sin(vRestPos.y * 2760.0 + nCnsMid * 3.4);
      float groove = smoothstep(0.15, 0.88, folia * 0.72 + folia2 * 0.28);
      vec3 fCrown = mix(vec3(0.76, 0.54, 0.48), vec3(0.88, 0.67, 0.60), nCnsMac);
      vec3 fSulc  = vec3(0.42, 0.21, 0.20);
      baseCol = mix(fSulc, fCrown, 0.34 + 0.66 * groove);
      n = normalize(n + vec3(0.0, (folia - 0.5) * 0.085 * uRelief, 0.0));
      rough = mix(0.32, 0.17, groove); sss = 0.68; coat = 0.58; coatRough = 0.11; f0Scalar = 0.046;
      epimysSheen = 0.16; epimysCol = vec3(0.96, 0.84, 0.82);
      sssTint = vec3(0.98, 0.46, 0.38);
    } else if (vMat > 160.5) {
      // 161 DeepGrayNuclei (~37 HU): warm rosy-taupe thalamus, caudate, putamen, globus pallidus & limbic
      float mott = smoothstep(0.16, 0.86, nCnsMac * 0.56 + nCnsMid * 0.44);
      baseCol = mix(vec3(0.58, 0.37, 0.36), vec3(0.80, 0.58, 0.55), mott);
      rough = mix(0.28, 0.17, mott); sss = 0.66; coat = 0.56; coatRough = 0.11; f0Scalar = 0.046;
      epimysSheen = 0.15; epimysCol = vec3(0.96, 0.84, 0.84);
      sssTint = vec3(0.98, 0.44, 0.38);
    } else if (vMat > 159.5) {
      // 160 CerebralWhiteMatter (~30 HU): luminous pearly-ivory corpus callosum, internal capsule & arbor vitae
      float tract = 0.5 + 0.5 * sin(vRestPos.x * 620.0 + vRestPos.z * 280.0 + nCnsMac * 3.0);
      baseCol = mix(vec3(0.84, 0.79, 0.73), vec3(0.96, 0.93, 0.88), tract * 0.42 + nCnsMid * 0.58);
      rough = mix(0.24, 0.14, tract); sss = 0.62; coat = 0.58; coatRough = 0.10; f0Scalar = 0.046;
      epimysSheen = 0.18; epimysCol = vec3(1.00, 0.97, 0.94);
      sssTint = vec3(0.99, 0.82, 0.68);
    } else {
      // 159 CerebralCortex (~36 HU): warm living coral-ivory cortical gyri w/ deep crimson-plum sulcal pial micro-vessels!
      float sulc = 1.0 - smoothstep(0.36, 0.84, bakedAo);
      float piaV = smoothstep(0.66, 0.88, nCnsMid) * (0.30 + 0.70 * sulc);
      vec3 gyrCol = mix(vec3(0.83, 0.61, 0.56), vec3(0.93, 0.75, 0.68), smoothstep(0.18, 0.84, nCnsMac * 0.62 + nCnsFin * 0.38));
      vec3 sulcCol = vec3(0.48, 0.17, 0.19);
      baseCol = mix(gyrCol, sulcCol, sulc * 0.54);
      baseCol = mix(baseCol, vec3(0.58, 0.11, 0.14), piaV * 0.46);
      rough = mix(0.33, 0.20, 1.0 - sulc * 0.35); sss = 0.74; coat = 0.44; coatRough = 0.155; f0Scalar = 0.045;
      epimysSheen = 0.16; epimysCol = vec3(0.98, 0.88, 0.86);
      sssTint = vec3(0.99, 0.42, 0.34);
    }
)GLSL"
