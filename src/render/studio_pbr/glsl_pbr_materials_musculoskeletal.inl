// SPDX-License-Identifier: AGPL-3.0-only
// Studio PBR fragment shader part 5/6: musculoskeletal material branches 0..40 (adipose, anisotropic striated muscle/tendon/fascia, ligaments, cartilage, teeth, cortical/trabecular bone).
R"GLSL(  } else if (vMat > 39.5) {
    // Phase 6A Living Subcutaneous Adipose Hypodermis (Camper's + Scarpa's Fascia, ~-95 HU):
    // Grounded in Bashkatov (2005) & Salomatina (2006) human adipose optics (beta-carotene
    // 450-480 nm absorption, n=1.44 -> F0=0.033, Mie scattering mu_s'~13 cm^-1, delta~2.5 mm)
    // and Storchle (2018) ~14% fibrous collagen retinacula cutis septa fraction!
    // True two-scale 3D convex lobules (~18 mm macro clusters + ~6 mm adipocyte pearls) visible
    // cleanly at BOTH full-body and macro ranges, matte rose-ivory septa, warm amber Mie SSS,
    // and localized wet lipid glints strictly on convex lobule crests (ZERO vinyl plastic sheen!).
    float macA = fbm3(vRestPos * 20.0 + vec3(1.7, 5.2, 2.8));
    float midA = fbm3(vRestPos * 92.0 + vec3(3.3, 1.1, 6.4));
    float finA = noise3(vRestPos * 320.0);
    vec3 wAd = vec3(macA, fbm3(vRestPos * 24.0 + vec3(7.1, 2.3, 4.9)), midA) - 0.5;
    float vMac = voronoiEdge3(vRestPos * 78.0 + wAd * 0.88);
    float vPrl = voronoiEdge3(vRestPos * 185.0 + wAd * 0.94);
    float pxA = length(fwidth(vRestPos));
    float fadeMac = 1.0 - smoothstep(0.0024, 0.0095, pxA);
    float fadePrl = 1.0 - smoothstep(0.0009, 0.0042, pxA);
    float septMac = (1.0 - smoothstep(0.015, 0.17, vMac)) * (0.34 + 0.66 * fadePrl);
    float septPrl = (1.0 - smoothstep(0.015, 0.15, vPrl)) * fadePrl;
    float sept = clamp(septMac * 0.68 + septPrl * 0.44, 0.0, 1.0);
    float hMac = sqrt(clamp(vMac * 1.35, 0.0, 1.0));
    float hPrl = sqrt(clamp(vPrl * 1.35, 0.0, 1.0));
    float dome = clamp(hPrl * 0.52 + hMac * 0.48, 0.0, 1.0) * (1.0 - sept * 0.32);
    // Warm natural linear carotenoid butter-amber (rich living fat under ACES, zero dark giraffe grid!)
    vec3 shadowOchre = vec3(0.54, 0.30, 0.055);
    vec3 carotenoidGold = vec3(0.84, 0.54, 0.115);
    vec3 lobCol = mix(shadowOchre, carotenoidGold, dome * 0.58 + macA * 0.28 + midA * 0.14);
    // Matte pale-rose-ivory collagen retinacula septa + delicate septal micro-capillaries
    float capA = smoothstep(0.66, 0.91, midA * 0.56 + finA * 0.44) * sept;
    baseCol = mix(lobCol, vec3(0.82, 0.66, 0.54), sept * 0.36);
    baseCol = mix(baseCol, vec3(0.60, 0.16, 0.14), capA * 0.34);
    baseCol *= mix(1.0, 0.88, sept);
    float eAm = 0.0026;
    vec3 gAm = vec3(
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(eAm, 0.0, 0.0)) * 78.0 + wAd * 0.88) * 1.35, 0.0, 1.0)) - hMac,
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eAm, 0.0)) * 78.0 + wAd * 0.88) * 1.35, 0.0, 1.0)) - hMac,
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eAm)) * 78.0 + wAd * 0.88) * 1.35, 0.0, 1.0)) - hMac);
    float eAp = 0.0013;
    vec3 gAp = vec3(
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(eAp, 0.0, 0.0)) * 185.0 + wAd * 0.94) * 1.35, 0.0, 1.0)) - hPrl,
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eAp, 0.0)) * 185.0 + wAd * 0.94) * 1.35, 0.0, 1.0)) - hPrl,
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eAp)) * 185.0 + wAd * 0.94) * 1.35, 0.0, 1.0)) - hPrl);
    vec3 gTotA = gAm * (0.14 * fadeMac) + gAp * (0.14 * fadePrl);
    gTotA -= n * dot(gTotA, n);
    n = normalize(n - gTotA * uRelief);
    // Matte fibrous septa (rough=0.72, coat=0) vs velvety translucent lipid domes with localized crest glints!
    rough = mix(0.72, 0.39, dome * (1.0 - sept));
    sss = mix(0.50, 0.94, dome * (1.0 - sept));
    coat = 0.28 * pow(dome, 3.0) * (1.0 - sept);
    coatRough = 0.13; f0Scalar = 0.033;
    epimysSheen = 0.11; epimysCol = vec3(1.00, 0.90, 0.68);
    sssTint = vec3(1.00, 0.50, 0.08);
  } else if (vMat > 35.5 && vMat < 39.5) {
    // Phase 3.3 SOTA Anisotropic Striated Skeletal Muscle, Dense Tendon & Deep Fascia (v65 Pass 2):
    // True baked 3D per-vertex anatomical fiber direction (vFiberDir -> fan/oblique/bipennate/concentric!)
    // + Variance-Preserving 3D Local-Frame Anisotropic Gabor Fascicle Field (ZERO swirl, analytical normals!)
    // + screen-space fwidth anti-aliasing + deep oxblood-ruby myoglobin + Burley Anisotropic GGX satin!
    vec3 fRaw = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(0.0, 1.0, 0.0);
    vec3 tProj = fRaw - n * dot(fRaw, n);
    vec3 tFib = (dot(tProj, tProj) > 1e-4)
                    ? normalize(tProj)
                    : normalize(((abs(n.y) < 0.88) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)) - n * ((abs(n.y) < 0.88) ? n.y : n.x));
    vec3 bFib = normalize(cross(n, tFib));
    anisoT = tFib; anisoB = bFib; anisoActive = 1.0;

    float macroN = fbm3(vRestPos * 16.0 + vec3(4.1, 1.9, 6.3));
    float pxScale = length(fwidth(vRestPos));
    float fineFade  = 1.0 - smoothstep(0.00055, 0.0020, pxScale);
    float macroFade = 1.0 - smoothstep(0.0018, 0.0062, pxScale);
    float grazFade  = smoothstep(0.06, 0.30, abs(dot(nGeo, v)));

    if (vMat > 37.5 && vMat < 38.5) {
      // Deep Fascia & Aponeurosis Sheet (IT band, Rectus sheath, Thoracolumbar fascia, Galea):
      // Dominantly longitudinal tension-aligned pearlescent silk collagen sheet (ZERO burlap checkerboard!)
      vec2 gLong = evalFiberField(vRestPos, tFib, bFib, 0.052, 2450.0, 0.16);
      vec3 tCross = normalize(tFib * 0.866 + bFib * 0.500);
      vec3 bCross = normalize(cross(n, tCross));
      vec2 gX = evalFiberField(vRestPos + vec3(0.017, 0.009, 0.013), tCross, bCross, 0.040, 2900.0, 0.18);
      float weave = 0.80 * gLong.x + 0.20 * gX.x;
      n = normalize(n + (bFib * gLong.y * 0.048 + bCross * gX.y * 0.016) * (uRelief * macroFade * grazFade));
      vec3 pearl = mix(vec3(0.76, 0.73, 0.70), vec3(0.94, 0.92, 0.89), smoothstep(0.14, 0.88, weave));
      // Semi-translucent opalescent investing fascia: warm underlying myoglobin subtly shows through thin zones!
      float thinT = clamp(smoothstep(0.22, 0.84, 1.0 - macroN * 0.62) * 0.20 + (1.0 - bakedAo) * 0.26, 0.0, 0.38);
      baseCol = mix(pearl, vec3(0.56, 0.24, 0.23), thinT);
      rough = mix(0.34, 0.20, weave);
      anisoRoughT = mix(0.20, 0.13, weave);
      anisoRoughB = mix(0.46, 0.32, weave);
      sss = 0.62; coat = 0.28; coatRough = 0.20; f0Scalar = 0.048;
      epimysSheen = 0.24; epimysCol = vec3(0.95, 0.94, 0.98);
      sssTint = vec3(0.92, 0.64, 0.56);
    } else if (vMat > 36.5 && vMat < 37.5) {
      // Dense Type-I Collagen Tendon (~72 HU): shimmering champagne-ivory braided collagen cords!
      vec2 gT0 = evalFiberField(vRestPos, tFib, bFib, 0.046, 2500.0, 0.15);
      vec2 gT1 = evalFiberField(vRestPos + vec3(0.011, 0.007, 0.013), tFib, bFib, 0.022, 4800.0, 0.12);
      float silk = gT0.x * 0.66 + gT1.x * 0.34;
      n = normalize(n + bFib * ((gT0.y * 0.14 * macroFade + gT1.y * 0.065 * fineFade) * uRelief * grazFade));
      baseCol = mix(vec3(0.74, 0.69, 0.61), vec3(0.93, 0.90, 0.83), smoothstep(0.14, 0.86, silk));
      rough = mix(0.28, 0.16, silk);
      anisoRoughT = mix(0.15, 0.10, silk);
      anisoRoughB = mix(0.54, 0.36, silk);
      sss = 0.52; coat = 0.30; coatRough = 0.18; f0Scalar = 0.050;
      epimysSheen = 0.16; epimysCol = vec3(0.98, 0.94, 0.89);
      sssTint = vec3(0.98, 0.78, 0.60);
    } else {
      // Striated Skeletal Muscle Belly (36) or Hyperemic Strained Muscle (39):
      // True 3D local-frame Anisotropic Gabor fascicles: primary ~3.2mm sculpted bundles + secondary ~1.4mm myofibrils!
      vec2 fibMacro = evalFiberField(vRestPos, tFib, bFib, 0.056, 1920.0, 0.30);
      vec2 fibFine  = evalFiberField(vRestPos + vec3(0.019, 0.013, 0.023), tFib, bFib, 0.024, 4400.0, 0.20);
      // Organic fascicle bundle prominence variation so living muscle never looks machine-ribbed!
      float orgMod = 0.78 + 0.38 * fbm3(vRestPos * 52.0 + vec3(7.3, 2.9, 5.1));
      float ridgeMacro = pow(clamp(fibMacro.x, 0.0, 1.0), 0.82);
      float h0 = clamp(mix(0.50, ridgeMacro * 0.64 + fibFine.x * 0.36, clamp(orgMod, 0.68, 1.12)), 0.0, 1.0);
      float slopeCross = (fibMacro.y * 0.22 * macroFade + fibFine.y * 0.10 * fineFade) * clamp(orgMod, 0.72, 1.08);
      n = normalize(n + bFib * (slopeCross * uRelief * grazFade));

      // Delicate silvery-rose perimysial collagen filaments nestled tightly in macro fascicle valleys!
      float valleyMask = pow((1.0 - smoothstep(0.03, 0.30, fibMacro.x)), 1.65);
      float perimys = valleyMask * smoothstep(0.38, 0.80, macroN) * macroFade;
      float fascCavity = mix(0.76, 1.04, smoothstep(0.08, 0.78, h0));

      bool isHyper = (vMat > 38.5);
      vec3 deepOx = isHyper ? vec3(0.11, 0.009, 0.012) : vec3(0.17, 0.020, 0.019);
      vec3 midRub = isHyper ? vec3(0.30, 0.030, 0.028) : vec3(0.39, 0.056, 0.047);
      vec3 litFib = isHyper ? vec3(0.43, 0.055, 0.048) : vec3(0.51, 0.098, 0.080);
      vec3 bellyCol = mix(deepOx, midRub, smoothstep(0.06, 0.56, h0));
      bellyCol = mix(bellyCol, litFib, smoothstep(0.50, 0.92, h0) * (0.68 + 0.32 * macroN));
      bellyCol *= mix(0.87, 1.09, macroN) * fascCavity;
      bellyCol = mix(bellyCol, vec3(0.78, 0.58, 0.54), perimys * 0.16);

      baseCol = bellyCol;
      rough = mix(0.48, 0.31, h0);
      anisoRoughT = mix(0.24, 0.16, h0);
      anisoRoughB = mix(0.64, 0.44, h0);
      sss = 0.66; f0Scalar = 0.048;
      // Sleek moist living epimysium sheen on convex fascicle crowns (zero plastic gloss, zero corduroy!)
      coat = mix(0.18, 0.28, h0) * (1.0 - valleyMask * 0.65);
      coatRough = mix(0.30, 0.21, h0);
      epimysSheen = 0.14;
      epimysCol = vec3(0.95, 0.74, 0.72);
      sssTint = vec3(0.96, 0.13, 0.09);

      if (!isHyper && vCartBlend > 0.005) {
        // Feathered comb-interdigitated Myotendinous Junction (MTJ):
        // crimson fascicle tongues spear along fiber direction directly into warm champagne-ivory collagen cords!
        float feather = (fibMacro.x - 0.5) * 0.52 + (fibFine.x - 0.5) * 0.18 + (macroN - 0.5) * 0.14;
        float mtjW = smoothstep(0.12, 0.90, vCartBlend + feather);
        float tCord = fibMacro.x * 0.52 + fibFine.x * 0.48;
        vec3 tendCol = mix(vec3(0.74, 0.68, 0.60), vec3(0.92, 0.88, 0.81), smoothstep(0.14, 0.86, tCord));
        float apronBand = 4.0 * mtjW * (1.0 - mtjW);
        baseCol = mix(baseCol, tendCol, mtjW);
        baseCol = mix(baseCol, vec3(0.68, 0.34, 0.32), apronBand * 0.30);
        rough = mix(rough, mix(0.28, 0.16, tCord), mtjW);
        anisoRoughT = mix(anisoRoughT, mix(0.15, 0.10, tCord), mtjW);
        anisoRoughB = mix(anisoRoughB, mix(0.54, 0.36, tCord), mtjW);
        sss = mix(sss, 0.52, mtjW);
        coat = mix(coat, 0.30, mtjW);
        coatRough = mix(coatRough, 0.18, mtjW);
        epimysCol = mix(epimysCol, vec3(0.98, 0.94, 0.89), mtjW);
        sssTint = mix(sssTint, vec3(0.98, 0.78, 0.60), mtjW);
      }
    }
  } else if (vMat > 34.5) {
    // Phase 3.1 Acute Hemorrhagic Ligament Sprain / Tear (~48 HU): bruised venous-crimson frayed collagen fibers
    float fib = fbm3(vec3(vRestPos.x * 520.0, vRestPos.y * 160.0, vRestPos.z * 520.0));
    baseCol = mix(vec3(0.32, 0.032, 0.045), vec3(0.68, 0.12, 0.11), fib);
    rough = mix(0.50, 0.28, fib); sss = 0.65; coat = 0.56; coatRough = 0.12; sssTint = vec3(0.95, 0.18, 0.14);
  } else if (vMat > 33.5) {
    // Phase 3.1 Interosseous / Obturator Aponeurotic Membrane (~55 HU): silvery-ivory crisscrossed collagen sheet
    float weave = 0.5 + 0.5 * sin((vRestPos.x + vRestPos.y * 0.7) * 1450.0) * sin((vRestPos.z - vRestPos.y * 0.7) * 1450.0);
    float fib = fbm3(vec3(vRestPos.x * 380.0 + vRestPos.y * 240.0, vRestPos.y * 180.0, vRestPos.z * 380.0));
    baseCol = mix(vec3(0.76, 0.73, 0.64), vec3(0.90, 0.87, 0.79), fib * 0.65 + weave * 0.35);
    rough = mix(0.42, 0.28, weave); sss = 0.58; coat = 0.40; coatRough = 0.16; sssTint = vec3(0.95, 0.78, 0.62);
  } else if (vMat > 32.5) {
    // Phase 3.1 Fibrous Synovial Joint Capsule / Elastin Ligament (~60 HU): warm creamy-apricot woven collagen cuff
    float fib = fbm3(vRestPos * 340.0);
    baseCol = mix(vec3(0.80, 0.73, 0.58), vec3(0.92, 0.86, 0.72), fib);
    rough = mix(0.42, 0.28, fib); sss = 0.56; coat = 0.46; coatRough = 0.14; sssTint = vec3(0.96, 0.72, 0.52);
  } else if (vMat > 31.5) {
    // Phase 3.1 Dense Type-I Collagen Fibrous Ligament (~75 HU): warm pearly-ivory silk parallel fascicle bundles!
    float stria = 0.5 + 0.5 * sin((vRestPos.x * 1850.0 + vRestPos.z * 1850.0) + fbm3(vRestPos * 280.0) * 3.5);
    float fib = fbm3(vec3(vRestPos.x * 540.0, vRestPos.y * 120.0, vRestPos.z * 540.0));
    baseCol = mix(vec3(0.82, 0.79, 0.70), vec3(0.96, 0.94, 0.86), fib * 0.58 + stria * 0.42);
    rough = mix(0.32, 0.18, stria); sss = 0.50; coat = 0.64; coatRough = 0.10; sssTint = vec3(0.97, 0.80, 0.62);
  } else if (vMat > 30.5) {
    // Radiopaque BaSO4-loaded PMMA Orthopedic Bone Cement (~1600 HU): smooth cool satin ivory-slate acrylic mantle
    float m = fbm3(vRestPos * 260.0);
    baseCol = mix(vec3(0.81, 0.83, 0.84), vec3(0.90, 0.91, 0.90), m);
    rough = 0.28; sss = 0.28; coat = 0.42; coatRough = 0.14; sssTint = vec3(0.86, 0.88, 0.90);
  } else if (vMat > 29.5) {
    // Medical PEEK Polymer Spinal Interbody Cage (~110 HU, radiolucent!): warm machined beige-tan engineering polymer
    float m = fbm3(vRestPos * 320.0);
    baseCol = mix(vec3(0.68, 0.59, 0.42), vec3(0.79, 0.71, 0.54), m);
    rough = 0.36; sss = 0.16; coat = 0.22; coatRough = 0.18; sssTint = vec3(0.82, 0.72, 0.48);
  } else if (vMat > 28.5) {
    // Type-II Anodized Royal-Blue Grade-5 Titanium Orthopedic Plate / Pedicle Tulip (~4800 HU): satin bead-blasted metal
    float micro = fbm3(vRestPos * 680.0) * 0.65 + noise3(vRestPos * 1450.0) * 0.35;
    baseCol = mix(vec3(0.18, 0.39, 0.74), vec3(0.29, 0.53, 0.86), micro);
    metallic = 0.90; rough = mix(0.21, 0.29, micro); sss = 0.0; coat = 0.0;
  } else if (vMat > 27.5) {
    // Mirror-Polished Surgical Cobalt-Chrome Alloy (CoCrMo, ~10500 HU): spinal fusion rods & femoral arthroplasty head
    float m = fbm3(vRestPos * 520.0);
    baseCol = mix(vec3(0.78, 0.81, 0.85), vec3(0.92, 0.94, 0.97), m * 0.45 + 0.35);
    metallic = 0.96; rough = mix(0.08, 0.14, m); sss = 0.0; coat = 0.0;
  } else if (vMat > 26.5) {
    // Endodontic Gutta-Percha root canal obturation cone (~2600 HU): warm salmon-pink elastomeric cone
    float m = fbm3(vRestPos * 280.0);
    baseCol = mix(vec3(0.78, 0.32, 0.28), vec3(0.92, 0.48, 0.42), m);
    rough = 0.44; sss = 0.36; coat = 0.24; coatRough = 0.22; sssTint = vec3(0.98, 0.46, 0.38);
  } else if (vMat > 25.5) {
    // Purulent Abscess Pus (~22 HU): viscous wet creamy yellow-green exudate inside pulp/periapical pocket
    float m = fbm3(vRestPos * 320.0);
    baseCol = mix(vec3(0.76, 0.74, 0.22), vec3(0.92, 0.89, 0.44), m);
    rough = 0.22; sss = 0.56; coat = 0.82; coatRough = 0.08; sssTint = vec3(0.95, 0.88, 0.30);
  } else if (vMat > 24.5) {
    // Grade-5 Titanium (Ti-6Al-4V) orthopedic & dental implant (~4800 HU): silky bead-blasted satin metal!
    float micro = fbm3(vRestPos * 720.0) * 0.65 + noise3(vRestPos * 1550.0) * 0.35;
    baseCol = mix(vec3(0.58, 0.61, 0.65), vec3(0.75, 0.78, 0.82), micro);
    metallic = 0.89; rough = mix(0.24, 0.33, micro); sss = 0.0; coat = 0.0;
  } else if (vMat > 23.5) {
    // Monolithic Zirconia / Porcelain Ceramic Crown (~3200 HU): pristine opalescent bleached Vita BL1 glaze
    float m = fbm3(vRestPos * 300.0);
    baseCol = mix(vec3(0.95, 0.945, 0.925), vec3(0.99, 0.985, 0.975), m);
    f0Scalar = 0.064; rough = 0.08; sss = 0.48; coat = 0.84; coatRough = 0.04; sssTint = vec3(0.96, 0.94, 0.90);
  } else if (vMat > 22.5) {
    // High-Noble 18k-22k Dental Gold Alloy Crown/Inlay (~14000 HU): rich warm polished yellow dental gold!
    float m = fbm3(vRestPos * 420.0);
    baseCol = mix(vec3(0.96, 0.62, 0.12), vec3(1.00, 0.80, 0.26), m);
    metallic = 0.92; rough = mix(0.15, 0.24, m); sss = 0.0; coat = 0.0;
  } else if (vMat > 21.5) {
    // Nanoceramic Tooth-Colored Composite Resin Filling (~1450 HU): smooth slightly matte resin vs perikymata
    float m = fbm3(vRestPos * 360.0);
    baseCol = mix(vec3(0.88, 0.83, 0.72), vec3(0.94, 0.90, 0.81), m);
    f0Scalar = 0.048; rough = 0.17; sss = 0.42; coat = 0.56; coatRough = 0.09; sssTint = vec3(0.96, 0.84, 0.62);
  } else if (vMat > 20.5) {
    // Silver-Mercury Dental Amalgam Filling (~8500 HU): burnished metallic grey-silver alloy!
    float m = fbm3(vRestPos * 460.0);
    baseCol = mix(vec3(0.52, 0.54, 0.58), vec3(0.76, 0.78, 0.81), m);
    metallic = 0.88; rough = mix(0.20, 0.34, m); sss = 0.0; coat = 0.0;
  } else if (vMat > 19.5) {
    // Mineralized supragingival/subgingival Dental Calculus (Tartar): chalky ochre-amber/brownish granular crust
    float m = fbm3(vRestPos * 310.0);
    float gran = noise3(vRestPos * 680.0);
    baseCol = mix(vec3(0.46, 0.34, 0.14), vec3(0.76, 0.65, 0.34), m * 0.72 + gran * 0.28);
    rough = mix(0.64, 0.84, gran); sss = 0.14; coat = 0.06; coatRough = 0.36; sssTint = vec3(0.78, 0.56, 0.22);
  } else if (vMat > 18.5) {
    // Soft bacterial Dental Plaque biofilm: matte creamy-yellow mucopolysaccharide pellicle
    float m = fbm3(vRestPos * 260.0);
    baseCol = mix(vec3(0.80, 0.75, 0.44), vec3(0.92, 0.88, 0.62), m);
    rough = 0.76; sss = 0.36; coat = 0.14; coatRough = 0.28; sssTint = vec3(0.96, 0.86, 0.48);
  } else if (vMat > 16.5) {
    float m = fbm3(vRestPos * 120.0);
    baseCol = mix(vec3(0.56, 0.43, 0.25), vec3(0.79, 0.69, 0.50), m);
    rough = mix(0.56, 0.38, m); sss = 0.42; coat = 0.20;
  } else if (vMat > 15.5) {
    float m = fbm3(vRestPos * 380.0);
    baseCol = mix(vec3(0.022, 0.008, 0.004), vec3(0.13, 0.048, 0.016), m);
    rough = 0.86; sss = 0.06; coat = 0.10;
  } else if (vMat > 14.5) {
    baseCol = vec3(0.62, 0.072, 0.105); rough = 0.24; sss = 0.62; coat = 0.72; coatRough = 0.10; sssTint = vec3(1.0, 0.20, 0.24);
  } else if (vMat > 13.5) {
    float m = fbm3(vRestPos * 240.0);
    baseCol = mix(vec3(0.60, 0.48, 0.24), vec3(0.78, 0.67, 0.39), m);
    rough = 0.34; sss = 0.44; coat = 0.26; coatRough = 0.18;
  } else if (vMat > 12.5) {
    baseCol = vec3(0.08, 0.17, 0.24); rough = 0.60; sss = 0.22; coat = 0.14;
  } else if (vMat > 11.5) {
    baseCol = vec3(0.08, 0.58, 0.64); rough = 0.22; sss = 0.52; coat = 0.68; coatRough = 0.10;
  } else if (vMat > 10.5) {
    baseCol = vec3(0.055, 0.18, 0.62); rough = 0.28; sss = 0.40; coat = 0.58; coatRough = 0.12;
  } else if (vMat > 9.5) {
    baseCol = vec3(0.62, 0.048, 0.055); rough = 0.25; sss = 0.48; coat = 0.64; coatRough = 0.11;
  } else if (vMat > 8.5) {
    baseCol = vec3(0.78, 0.54, 0.085); rough = 0.30; sss = 0.46; coat = 0.45; coatRough = 0.15;
  } else if (vMat > 7.5) {
    float m = fbm3(vRestPos * 90.0);
    baseCol = mix(vec3(0.52, 0.46, 0.36), vec3(0.74, 0.66, 0.52), m);
    rough = 0.64; sss = 0.24; coat = 0.10;
  } else if (vMat > 6.5) {
    float m = fbm3(vRestPos * 160.0);
    baseCol = mix(vec3(0.18, 0.04, 0.03), vec3(0.36, 0.10, 0.07), m);
    rough = 0.76; sss = 0.18; coat = 0.12;
  } else if (vMat > 5.5) {
    float m = fbm3(vRestPos * 140.0);
    baseCol = mix(vec3(0.68, 0.52, 0.38), vec3(0.86, 0.72, 0.56), m);
    rough = 0.58; sss = 0.32; coat = 0.16;
  } else if (vMat > 4.5) {
    // Rich dark-crimson hematopoietic red marrow & spongy cancellous matrix (EndostealMarrow)
    float m = fbm3(vRestPos * 260.0);
    float pore = noise3(vRestPos * 520.0);
    baseCol = mix(vec3(0.22, 0.038, 0.032), vec3(0.42, 0.095, 0.072), m * 0.68 + pore * 0.32);
    rough = mix(0.68, 0.46, pore); sss = 0.48; coat = 0.22; coatRough = 0.22; sssTint = vec3(0.88, 0.16, 0.14);
  } else if (vMat > 3.5 && vMat < 4.5) {
    // Anatomical Pubic Symphysis fibrocartilage (Discus interpubicus): warm pearl-ivory crisscrossing collagen fibers -> age synostosis
    float syn = smoothstep(0.18, 0.92, ageOss);
    float fibA = sin((vRestPos.x * 920.0 + vRestPos.y * 540.0) + noise3(vRestPos * 220.0) * 2.4) * 0.5 + 0.5;
    float fibB = sin((vRestPos.x * 920.0 - vRestPos.y * 540.0) + noise3(vRestPos * 240.0) * 2.4) * 0.5 + 0.5;
    float weave = 0.5 * (fibA + fibB);
    float patchN = fbm3(vRestPos * 110.0);
    float ossMask = smoothstep(0.30, 0.78, syn * 1.18 + (patchN - 0.5) * 0.42);
    vec3 fibroCol = mix(vec3(0.68, 0.67, 0.64), vec3(0.83, 0.81, 0.77), weave * 0.62 + patchN * 0.38);
    vec3 boneCol  = vec3(0.72, 0.63, 0.48);
    baseCol = mix(fibroCol, boneCol, ossMask);
    n = normalize(n + vec3(0.0, (fibA - fibB) * 0.028 * uRelief, 0.0));
    rough = mix(0.34, 0.46, ossMask); sss = mix(0.52, 0.34, ossMask);
    coat = mix(0.36, 0.18, ossMask); coatRough = 0.16; sssTint = vec3(0.86, 0.76, 0.64);
  } else if (vMat > 2.5 && vMat < 3.5) {
    // Stage 4.19 Vita Classical Adult Dental Enamel 2.0 (Hydroxyapatite IOR 1.62 + Saliva Pellicle):
    // 3-zone optical gradient (warm cervical dentin -> natural arch shade [incisor A1 -> canine A3] ->
    // translucent opalescent blue-amber incisal halo), horizontal perikymata & hydrated saliva clearcoat!
    float pkAmp = mix(1.0, 0.25, ageOss);
    float perikymata = sin(vRestPos.y * 1850.0 + noise3(vRestPos * 280.0) * 2.6) * 0.5 + 0.5;
    float microEn = fbm3(vRestPos * 340.0);
    float cervicalWarmth = (1.0 - smoothstep(0.34, 0.86, bakedAo));
    float incisalZone = smoothstep(0.82, 0.98, bakedAo) * (1.0 - 0.50 * ageOss);
    // Prosthodontic arch shade progression: canines (`|x| ~ 18-26 mm`) carry slightly higher dentin chroma than central incisors!
    float toothAx = abs(vRestPos.x);
    float canineChroma = exp(-pow((toothAx - 0.021) / 0.0075, 2.0));
    float latIncSoft = exp(-pow((toothAx - 0.012) / 0.0045, 2.0));
    vec3 enamelBody = mix(vec3(0.96, 0.935, 0.875), vec3(0.87, 0.79, 0.63), smoothstep(0.10, 1.0, ageOss) * 0.78);
    enamelBody *= mix(vec3(1.0), vec3(0.98, 0.955, 0.91), latIncSoft * 0.35);
    enamelBody = mix(enamelBody, enamelBody * vec3(0.97, 0.91, 0.79), canineChroma * 0.42);
    vec3 enamelCerv = mix(vec3(0.81, 0.70, 0.50), vec3(0.68, 0.54, 0.34), ageOss);
    baseCol = mix(enamelBody, enamelCerv, cervicalWarmth * (0.48 + 0.16 * ageOss)) * (0.97 + 0.03 * microEn);
    // Opalescent incisal halo: cool blue backscatter at grazing angles + subtle warm amber dentin mamelon scatter!
    float ndvT = max(0.0, dot(n, v));
    float fresOp = pow(1.0 - ndvT, 2.6);
    vec3 opHalo = mix(vec3(0.80, 0.89, 0.98), vec3(0.98, 0.88, 0.72), smoothstep(0.35, 0.85, ndvT) * 0.45);
    baseCol = mix(baseCol, opHalo, clamp(incisalZone * 0.18 + fresOp * 0.10 * (1.0 - 0.45 * ageOss), 0.0, 0.26));
    float pkSlope = cos(vRestPos.y * 1850.0 + noise3(vRestPos * 280.0) * 2.6) * (0.0055 * pkAmp * uRelief);
    n = normalize(n + vec3(0.0, pkSlope, 0.0));
    f0Scalar = 0.056;
    rough = mix(0.10, 0.08, ageOss) + 0.032 * perikymata * pkAmp + cervicalWarmth * 0.045;
    coat = mix(0.82, 0.68, ageOss);
    coatRough = mix(0.040, 0.068, ageOss);
    sss = mix(0.72, 0.54, ageOss);
    sssTint = mix(vec3(1.00, 0.87, 0.64), vec3(0.95, 0.76, 0.44), ageOss);
  } else if (vMat > 1.5 && vMat < 2.5) {
    // Realistic fibrous satin opalescent hyaline Costal Cartilage + organic CCJ periosteal collar blend
    vec3 lp = vRestPos;
    float calcN = fbm3(lp * 58.0);
    float fiber = noise3(vec3(lp.x * 110.0, lp.y * 280.0, lp.z * 110.0));
    float microPerich = fbm3(lp * 210.0);
    float calcMask = smoothstep(0.45, 0.82, ageOss * 0.95 + (calcN - 0.45) * 0.55) * smoothstep(0.20, 0.85, ageOss);
    vec3 hyalCol = mix(vec3(0.76, 0.81, 0.84), vec3(0.87, 0.90, 0.91), calcN * 0.62 + fiber * 0.38);
    baseCol = mix(hyalCol, vec3(0.70, 0.62, 0.48), calcMask);
    rough = mix(0.45, 0.56, calcMask) + (fiber - 0.5) * 0.05 + (microPerich - 0.5) * 0.04;
    sss = mix(0.56, 0.34, calcMask); coat = mix(0.15, 0.08, calcMask); coatRough = 0.26;
    sssTint = mix(vec3(0.70, 0.85, 0.94), vec3(0.96, 0.48, 0.22), calcMask);
    // Subtle perichondrial collagen micro-bump (tactile satin perichondrium, never glossy PVC!)
    float pe = 0.0008;
    vec3 pg = vec3(
      fbm3((lp + vec3(pe, 0.0, 0.0)) * 185.0) - microPerich,
      fbm3((lp + vec3(0.0, pe, 0.0)) * 185.0) - microPerich,
      fbm3((lp + vec3(0.0, 0.0, pe)) * 185.0) - microPerich
    ) / pe;
    n = normalize(n - (pg - n * dot(pg, n)) * (0.00009 * uRelief));
    // Seamless organic CCJ periosteal-perichondrial collar transition (vCartBlend from aMat 201..255)
    if (vCartBlend > 0.005) {
      float edgeN = (fbm3(lp * 165.0) - 0.5) * 0.22;
      float ccjW = smoothstep(0.08, 0.92, vCartBlend + edgeN);
      float bh = boneHeight(lp);
      vec3 ccjBone = mix(vec3(0.66, 0.56, 0.42), vec3(0.80, 0.72, 0.58), clamp(calcN * 0.65 + 0.25, 0.0, 1.0));
      ccjBone *= (1.0 - clamp((-bh + 0.06) * 0.22 * uRelief, 0.0, 0.25));
      baseCol = mix(baseCol, ccjBone, ccjW * 0.88);
      rough = mix(rough, 0.54, ccjW * 0.85);
      coat = mix(coat, 0.11, ccjW * 0.85);
      coatRough = mix(coatRough, 0.28, ccjW * 0.85);
      sss = mix(sss, 0.38, ccjW * 0.80);
      sssTint = mix(sssTint, vec3(0.96, 0.48, 0.22), ccjW * 0.75);
    }
  } else if (vMat > 0.5 && vMat < 1.5) {
    // Organic concentric fibrocartilage Annulus fibrosus (warm pearlescent pale-ivory lamellar collagen!)
    float lam = sin(vRestPos.y * 540.0 + noise3(vRestPos * 160.0) * 3.6) * 0.5 + 0.5;
    float fib = fbm3(vRestPos * 190.0);
    baseCol = mix(vec3(0.58, 0.60, 0.62), vec3(0.76, 0.77, 0.76), lam * 0.55 + fib * 0.45);
    rough = 0.40; sss = 0.52; coat = 0.22; coatRough = 0.22; sssTint = vec3(0.82, 0.86, 0.90);
  } else {
    vec3 lp = vRestPos;
    float macroVar = fbm3(lp * 12.0 + vec3(2.4, 5.1, 1.8));
    float midVar   = fbm3(lp * 38.0 + vec3(11.3, 7.1, 3.7));
    float fineVar  = noise3(lp * 145.0 + vec3(3.7, 9.2, 6.4));
    float toneT = clamp(macroVar * 0.62 + midVar * 0.38, 0.0, 1.0);
    baseCol = mix(vec3(0.62, 0.51, 0.37), vec3(0.82, 0.74, 0.60), smoothstep(0.20, 0.84, toneT));
    baseCol = mix(baseCol, vec3(0.70, 0.53, 0.41), smoothstep(0.54, 0.86, fineVar) * 0.14);

    float h0 = boneHeight(lp);
    float eps = 0.00065;
    vec3 g = vec3(
      boneHeight(lp + vec3(eps, 0.0, 0.0)) - h0,
      boneHeight(lp + vec3(0.0, eps, 0.0)) - h0,
      boneHeight(lp + vec3(0.0, 0.0, eps)) - h0
    ) / eps;
    n = normalize(n - (g - n * dot(g, n)) * (0.00024 * uRelief));

    if (uHasCraniumSutures >= 1) {
      vec3 hc = (uHasCraniumSutures >= 2 && length(lp - uHeadCenter2) < length(lp - uHeadCenter))
                    ? uHeadCenter2 : uHeadCenter;
      float sut0 = cranialSutureGroove(lp, hc, ageOss);
      if (sut0 > 0.01) {
        float se = 0.00022;
        vec3 sg = vec3(
          cranialSutureGroove(lp + vec3(se, 0.0, 0.0), hc, ageOss) - sut0,
          cranialSutureGroove(lp + vec3(0.0, se, 0.0), hc, ageOss) - sut0,
          cranialSutureGroove(lp + vec3(0.0, 0.0, se), hc, ageOss) - sut0
        ) / se;
        n = normalize(n + (sg - n * dot(sg, n)) * (0.00026 * uRelief));
        baseCol = mix(baseCol, vec3(0.19, 0.12, 0.07), sut0 * 0.72);
        rough = mix(rough, 0.80, sut0);
        coat *= (1.0 - sut0 * 0.88);
      }
    }

    float poreCav = clamp((-h0 + 0.06) * 0.28 * uRelief, 0.0, 0.42);
    float crevMask = (1.0 - smoothstep(0.32, 0.84, bakedAo));
    baseCol = mix(baseCol, vec3(0.28, 0.19, 0.11), crevMask * 0.56);
    baseCol *= (1.0 - poreCav * 0.22);
    rough = clamp(0.50 + (1.0 - toneT) * 0.16 + poreCav * 0.18 + crevMask * 0.18, 0.42, 0.86);
    coat = mix(0.11, 0.02, clamp(crevMask * 0.85 + poreCav * 0.65, 0.0, 1.0));
    coatRough = 0.26 + 0.10 * (1.0 - toneT);
    sss = 0.36;

    // Smooth sub-pixel hyaline Articular Cartilage blend (ZERO sawtooth triangles, organic anatomical margin!)
    if (vCartBlend > 0.005) {
      float edgeN = (fbm3(lp * 165.0) - 0.5) * 0.10;
      float cW = smoothstep(0.18, 0.82, vCartBlend + edgeN);
      float microC = fbm3(lp * 140.0);
      vec3 youngCart = mix(vec3(0.70, 0.77, 0.85), vec3(0.87, 0.91, 0.95), microC);
      vec3 oldCart   = mix(vec3(0.74, 0.68, 0.54), vec3(0.84, 0.78, 0.64), microC);
      vec3 cartCol = mix(youngCart, oldCart, smoothstep(0.15, 1.0, ageOss) * 0.65);
      float cartRough = mix(0.13, 0.27, ageOss);
      float cartCoat = mix(0.78, 0.40, ageOss);
      if (uPathoKind == 7 && uPathoSev > 0.02) {
        float fib = fbm3(lp * 260.0);
        float eburn = smoothstep(0.55 - 0.30 * uPathoSev, 0.78, fib);
        cartCol = mix(cartCol, vec3(0.68, 0.55, 0.38), eburn * uPathoSev);
        cartRough = mix(cartRough, 0.58, eburn * uPathoSev);
        cartCoat *= (1.0 - 0.72 * eburn * uPathoSev);
      }
      baseCol = mix(baseCol, cartCol, cW);
      rough = mix(rough, cartRough, cW);
      coat = mix(coat, cartCoat, cW);
      coatRough = mix(coatRough, 0.06, cW);
      sss = mix(sss, 0.68, cW);
      sssTint = mix(sssTint, vec3(0.76, 0.88, 0.95), cW);
      n = normalize(mix(n, nGeo, cW * 0.88));
    }
  }

  float isCostalCart = (vMat > 1.5 && vMat < 2.5) ? 1.0 : 0.0;
  float isMuscleMat  = (vMat > 35.5 && vMat < 39.5) ? 1.0 : 0.0;
  float isAdiposeMat = ((vMat > 39.5 && vMat < 40.5) || (vMat > 183.5 && vMat < 184.5)) ? 1.0 : 0.0;
  float isSkinMat    = (vMat > 40.5 && vMat < 41.5) ? 1.0 : 0.0;
  float isTendonLike = (vMat > 36.5 && vMat < 38.5) ? 1.0 : clamp(vCartBlend, 0.0, 1.0);
  float aoStrengthMat = (vMat > 2.5 && vMat < 3.5) ? 0.30
                        : ((isSkinMat > 0.5) ? 0.44
                        : ((isAdiposeMat > 0.5) ? 0.80
                        : ((isMuscleMat > 0.5) ? mix(0.84, 0.76, isTendonLike)
                        : ((isCostalCart > 0.5) ? 0.52 : mix(0.62, 0.32, clamp(vCartBlend, 0.0, 1.0))))));
  vec3 boneAoTint = mix(vec3(0.58, 0.40, 0.24), vec3(0.54, 0.52, 0.50), isCostalCart * (1.0 - vCartBlend));
)GLSL"
