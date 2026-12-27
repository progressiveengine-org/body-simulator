// SPDX-License-Identifier: AGPL-3.0-only
// Studio PBR fragment shader part 3/6: visceral organ material branches 100..158 (GI, renal, hepatobiliary, spleen, respiratory/pleura, cardiac).
R"GLSL(  } else if (vMat > 143.5) {
    // Shared multi-scale 3D tissue noise for Phase 4.4 GI & Phase 4.5 Renal/Urinary (keeps Mesa NIR compact & fast!)
    float nVisMac = fbm3(vRestPos * 40.0 + vec3(2.9, 5.1, 1.8));
    float nVisMid = fbm3(vRestPos * 195.0 + vec3(4.1, 1.7, 6.3));
    float nVisFin = noise3(vRestPos * 420.0);
    if (vMat > 151.5) {
      // Phase 4.5 Renal, Urinary & Adrenal System (152..158)
      if (vMat > 157.5) {
        // Phase 4.5 Dimorphic Muscular Urethra Mucosa (~32 HU): soft moist coral-rose urethral conduit
        float mott = smoothstep(0.18, 0.84, nVisMac * 0.58 + nVisMid * 0.42);
        baseCol = mix(vec3(0.56, 0.24, 0.26), vec3(0.80, 0.44, 0.44), mott);
        rough = mix(0.28, 0.18, mott); sss = 0.68; coat = 0.54; coatRough = 0.12; f0Scalar = 0.046;
        epimysSheen = 0.15; epimysCol = vec3(0.96, 0.78, 0.78);
        sssTint = vec3(0.98, 0.30, 0.26);
      } else if (vMat > 156.5) {
        // Phase 4.5 Urinary Bladder Detrusor Wall (~20 HU): smooth rosy-apricot muscular bladder dome w/ subtle detrusor weave
        float weave = 0.5 + 0.25 * (sin(vRestPos.x * 280.0 + vRestPos.y * 220.0 + nVisMac * 3.0) +
                                    sin(vRestPos.x * 240.0 - vRestPos.y * 260.0 + nVisMac * 3.0));
        float vasc = smoothstep(0.70, 0.88, nVisMid);
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.55 + weave * 0.45);
        vec3 bCol = mix(vec3(0.68, 0.38, 0.34), vec3(0.90, 0.60, 0.52), mott);
        baseCol = mix(bCol, vec3(0.58, 0.18, 0.19), vasc * 0.24);
        rough = mix(0.26, 0.15, mott); sss = 0.72; coat = 0.58; coatRough = 0.10; f0Scalar = 0.047;
        epimysSheen = 0.16; epimysCol = vec3(0.98, 0.84, 0.80);
        sssTint = vec3(0.99, 0.40, 0.30);
      } else if (vMat > 155.5) {
        // Phase 4.5 Suprarenal Adrenal Gland (~22 HU): unmistakable saffron/ochre-gold lipid-dense adrenal cortex
        float lob = smoothstep(0.22, 0.82, nVisMid * 0.62 + nVisFin * 0.38);
        float cleft = 1.0 - smoothstep(0.14, 0.36, nVisMid);
        vec3 aCol = mix(vec3(0.76, 0.54, 0.14), vec3(0.96, 0.78, 0.30), nVisMac * 0.55 + lob * 0.45);
        baseCol = mix(aCol, vec3(0.58, 0.36, 0.10), cleft * 0.24);
        rough = mix(0.32, 0.20, lob); sss = 0.66; coat = 0.48; coatRough = 0.13; f0Scalar = 0.046;
        epimysSheen = 0.14; epimysCol = vec3(0.98, 0.90, 0.66);
        sssTint = vec3(1.00, 0.72, 0.22);
      } else if (vMat > 154.5) {
        // Phase 4.5 Renal Calyces, Renal Pelvis & Ureters (~30 HU): pearlescent cream-ivory smooth muscular urinary conduit
        float mott = smoothstep(0.18, 0.84, nVisMac * 0.55 + nVisMid * 0.45);
        baseCol = mix(vec3(0.78, 0.72, 0.61), vec3(0.94, 0.89, 0.78), mott);
        rough = mix(0.30, 0.18, mott); sss = 0.64; coat = 0.48; coatRough = 0.13; f0Scalar = 0.046;
        epimysSheen = 0.16; epimysCol = vec3(0.98, 0.94, 0.88);
        sssTint = vec3(0.98, 0.78, 0.56);
      } else if (vMat > 153.5) {
        // Phase 4.5 Renal Medullary Pyramids of Malpighi (~42 HU): deep dusky striated crimson-plum collecting-duct pyramids!
        float radStr = 0.5 + 0.5 * sin(atan(vRestPos.y - 0.18, max(0.004, abs(vRestPos.x) - 0.025)) * 140.0 + nVisMid * 3.0);
        float mott = smoothstep(0.14, 0.86, radStr * 0.58 + nVisFin * 0.42);
        baseCol = mix(vec3(0.24, 0.038, 0.055), vec3(0.50, 0.105, 0.135), mott);
        rough = mix(0.28, 0.17, mott); sss = 0.62; coat = 0.54; coatRough = 0.11; f0Scalar = 0.048;
        epimysSheen = 0.16; epimysCol = vec3(0.90, 0.68, 0.72);
        sssTint = vec3(0.94, 0.18, 0.20);
      } else if (vMat > 152.5) {
        // Phase 4.5 Renal Cortex & Columns of Bertin (~45 HU): warm granular reddish-tan glomerular cortex
        float mott = smoothstep(0.16, 0.86, nVisFin * 0.54 + nVisMac * 0.46);
        baseCol = mix(vec3(0.56, 0.24, 0.19), vec3(0.78, 0.42, 0.33), mott);
        rough = mix(0.34, 0.22, mott); sss = 0.66; coat = 0.46; coatRough = 0.14; f0Scalar = 0.046;
        epimysSheen = 0.14; epimysCol = vec3(0.95, 0.78, 0.72);
        sssTint = vec3(0.96, 0.32, 0.22);
      } else {
        // Phase 4.5 Renal Fibrous Capsule (~48 HU): glossy reddish-mahogany/russet glistening kidney capsule
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.60 + nVisMid * 0.40);
        baseCol = mix(vec3(0.32, 0.088, 0.078), vec3(0.54, 0.175, 0.145), mott);
        rough = mix(0.24, 0.14, mott); sss = 0.62; coat = 0.64; coatRough = 0.10; f0Scalar = 0.048;
        epimysSheen = 0.16; epimysCol = vec3(0.92, 0.72, 0.70);
        sssTint = vec3(0.94, 0.22, 0.18);
      }
    } else {
      // Phase 4.4 Gastrointestinal Tract (144..151)
      if (vMat > 150.5) {
        // Phase 4.4 Internal Gastric & Duodenal Rugae Mucosa (~40 HU): deep velvet-crimson moist corrugated folds
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.56 + nVisMid * 0.44);
        baseCol = mix(vec3(0.32, 0.042, 0.058), vec3(0.64, 0.145, 0.165), mott);
        rough = mix(0.22, 0.12, mott); sss = 0.70; coat = 0.68; coatRough = 0.09; f0Scalar = 0.048;
        epimysSheen = 0.18; epimysCol = vec3(0.96, 0.68, 0.72);
        sssTint = vec3(0.98, 0.18, 0.18);
      } else if (vMat > 149.5) {
        // Phase 4.4 Mesentery & Transverse Mesocolon Adipose (~-75 HU): golden-amber lobular visceral fat w/ peritoneal glaze
        float dome = smoothstep(0.20, 0.82, nVisMid * 0.62 + nVisFin * 0.38);
        float cleft = 1.0 - smoothstep(0.14, 0.36, nVisMid);
        vec3 fatCol = mix(vec3(0.84, 0.66, 0.28), vec3(0.96, 0.82, 0.46), nVisMac * 0.55 + dome * 0.45);
        baseCol = mix(fatCol, vec3(0.70, 0.48, 0.28), cleft * 0.22);
        rough = mix(0.36, 0.20, dome); sss = 0.72; coat = 0.48; coatRough = 0.13; f0Scalar = 0.045;
        sssTint = vec3(1.00, 0.76, 0.28);
      } else if (vMat > 148.5) {
        // Phase 4.4 Taeniae Coli (Libera, Mesocolica, Omentalis, ~45 HU): pearlescent ivory-blush longitudinal smooth-muscle band
        baseCol = mix(vec3(0.79, 0.73, 0.69), vec3(0.94, 0.89, 0.84), nVisMid);
        rough = mix(0.32, 0.20, nVisMid); sss = 0.62; coat = 0.44; coatRough = 0.15; f0Scalar = 0.046;
        epimysSheen = 0.18; epimysCol = vec3(0.96, 0.92, 0.90);
        sssTint = vec3(0.98, 0.72, 0.62);
      } else if (vMat > 147.5) {
        // Phase 4.4 Presacral Rectum Muscularis (~36 HU): deeper dusky rose-plum smooth visceral wall
        float mott = smoothstep(0.18, 0.84, nVisMac * 0.60 + nVisMid * 0.40);
        baseCol = mix(vec3(0.46, 0.20, 0.21), vec3(0.68, 0.34, 0.33), mott);
        rough = mix(0.30, 0.19, mott); sss = 0.66; coat = 0.52; coatRough = 0.12; f0Scalar = 0.046;
        epimysSheen = 0.14; epimysCol = vec3(0.94, 0.74, 0.74);
        sssTint = vec3(0.96, 0.26, 0.22);
      } else if (vMat > 146.5) {
        // Phase 4.4 Haustrated Colon, Cecum & Vermiform Appendix (~15 HU): distinctive cool dusty rose-tan serosa
        float mott = smoothstep(0.16, 0.85, nVisMac * 0.60 + nVisMid * 0.40);
        baseCol = mix(vec3(0.58, 0.38, 0.35), vec3(0.80, 0.60, 0.54), mott);
        rough = mix(0.32, 0.19, mott); sss = 0.68; coat = 0.52; coatRough = 0.12; f0Scalar = 0.046;
        epimysSheen = 0.15; epimysCol = vec3(0.96, 0.84, 0.80);
        sssTint = vec3(0.98, 0.44, 0.34);
      } else if (vMat > 145.5) {
        // Phase 4.4 Small Intestine (Duodenum, Jejunum & Ileum, ~25 HU): warm vascular coral-pink serosal coils w/ subtle plicae ripple
        float plic = 0.5 + 0.5 * sin((vRestPos.x * 260.0 + vRestPos.y * 310.0) + nVisMac * 4.5);
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.50 + nVisMid * 0.32 + plic * 0.18);
        baseCol = mix(vec3(0.64, 0.31, 0.29), vec3(0.88, 0.54, 0.49), mott);
        rough = mix(0.28, 0.16, mott); sss = 0.72; coat = 0.56; coatRough = 0.11; f0Scalar = 0.046;
        epimysSheen = 0.16; epimysCol = vec3(0.98, 0.82, 0.80);
        sssTint = vec3(0.99, 0.34, 0.26);
      } else if (vMat > 144.5) {
        // Phase 4.4 Stomach Serosa & Muscularis (~32 HU): rich rosy-salmon visceral wall w/ subserosal vascular mottling & wet glaze
        float vasc = smoothstep(0.68, 0.86, nVisMid);
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.58 + nVisMid * 0.42);
        vec3 stCol = mix(vec3(0.62, 0.26, 0.24), vec3(0.87, 0.48, 0.43), mott);
        baseCol = mix(stCol, vec3(0.54, 0.14, 0.16), vasc * 0.28);
        rough = mix(0.26, 0.15, mott); sss = 0.72; coat = 0.58; coatRough = 0.10; f0Scalar = 0.047;
        epimysSheen = 0.16; epimysCol = vec3(0.98, 0.80, 0.78);
        sssTint = vec3(0.98, 0.30, 0.22);
      } else {
        // Phase 4.4 Esophagus Longitudinal Muscularis (~38 HU): warm terracotta-coral vertical muscular tube
        baseCol = mix(vec3(0.56, 0.22, 0.21), vec3(0.80, 0.42, 0.38), nVisMid * 0.55 + nVisMac * 0.45);
        rough = mix(0.34, 0.22, nVisMid); sss = 0.68; coat = 0.44; coatRough = 0.14; f0Scalar = 0.046;
        epimysSheen = 0.15; epimysCol = vec3(0.96, 0.76, 0.74);
        sssTint = vec3(0.98, 0.28, 0.22);
      }
    }
  } else if (vMat > 135.5) {
    // Phase 4.3 Hepatobiliary, Pancreas & Spleen (136..143)
    if (vMat > 142.5) {
    // Phase 4.3 Spleen Parenchyma & Fibrous Capsule (~52 HU): deep royal plum-burgundy glossy glistening visceral organ
    float mac = fbm3(vRestPos * 42.0 + vec3(4.1, 2.7, 6.3));
    float mic = fbm3(vRestPos * 260.0);
    float mott = smoothstep(0.18, 0.84, mac * 0.58 + mic * 0.42);
    baseCol = mix(vec3(0.22, 0.036, 0.072), vec3(0.42, 0.088, 0.145), mott);
    rough = mix(0.26, 0.16, mott); sss = 0.62; coat = 0.60; coatRough = 0.11; f0Scalar = 0.048;
    epimysSheen = 0.16; epimysCol = vec3(0.84, 0.66, 0.74);
    sssTint = vec3(0.92, 0.16, 0.24);
  } else if (vMat > 141.5) {
    // Phase 4.3 Main Pancreatic Duct of Wirsung & Santorini (~30 HU): luminous pale ivory-cream ductal wall
    float fib = fbm3(vRestPos * 240.0);
    baseCol = mix(vec3(0.80, 0.76, 0.64), vec3(0.95, 0.92, 0.82), fib);
    rough = mix(0.32, 0.22, fib); sss = 0.60; coat = 0.40; coatRough = 0.16;
    sssTint = vec3(0.98, 0.86, 0.58);
  } else if (vMat > 140.5) {
    // Phase 4.3 Retroperitoneal Pancreas Parenchyma (~45 HU): warm golden-tan lobulated exocrine acinar clusters!
    vec3 wP = vec3(fbm3(vRestPos * 55.0 + vec3(2.1, 6.4, 3.7)),
                   fbm3(vRestPos * 55.0 + vec3(7.9, 1.5, 4.2)),
                   fbm3(vRestPos * 55.0 + vec3(3.3, 8.2, 1.9))) - 0.5;
    vec3 pAc = vRestPos * 165.0 + wP * 0.95;
    float vAc = voronoiEdge3(pAc);
    float cleft = 1.0 - smoothstep(0.02, 0.19, vAc);
    float dome = smoothstep(0.0, 0.36, vAc);
    float eP = 0.0008;
    vec3 gAc = vec3(
      voronoiEdge3((vRestPos + vec3(eP, 0.0, 0.0)) * 165.0 + wP * 0.95) - vAc,
      voronoiEdge3((vRestPos + vec3(0.0, eP, 0.0)) * 165.0 + wP * 0.95) - vAc,
      voronoiEdge3((vRestPos + vec3(0.0, 0.0, eP)) * 165.0 + wP * 0.95) - vAc
    );
    n = normalize(n - (gAc - n * dot(gAc, n)) * (0.28 * uRelief));
    float mac = fbm3(vRestPos * 38.0);
    vec3 acTop = mix(vec3(0.84, 0.64, 0.44), vec3(0.94, 0.78, 0.56), mac * 0.6 + dome * 0.4);
    vec3 acCleft = vec3(0.56, 0.34, 0.24);
    baseCol = mix(acTop, acCleft, cleft * 0.56);
    rough = mix(0.46, 0.28, dome); sss = 0.66; coat = 0.34 * (1.0 - cleft * 0.35); coatRough = 0.18;
    sssTint = vec3(0.98, 0.66, 0.34);
  } else if (vMat > 139.5) {
    // Phase 4.3 Hepatic Portal Venous System (~42 HU): distinctive royal plum-indigo / violet-blue venous tree
    float mac = fbm3(vRestPos * 64.0 + vec3(1.4, 5.2, 3.8));
    baseCol = mix(vec3(0.24, 0.14, 0.46), vec3(0.40, 0.25, 0.64), mac);
    rough = mix(0.30, 0.20, mac); sss = 0.46; coat = 0.50; coatRough = 0.14; f0Scalar = 0.044;
    sssTint = vec3(0.56, 0.30, 0.88);
  } else if (vMat > 138.5) {
    // Phase 4.3 Extra- & Intrahepatic Biliary Tree (~28 HU): translucent warm amber-olive bile ducts
    float mac = fbm3(vRestPos * 120.0);
    baseCol = mix(vec3(0.32, 0.46, 0.16), vec3(0.58, 0.66, 0.24), mac);
    rough = mix(0.30, 0.19, mac); sss = 0.64; coat = 0.48; coatRough = 0.14;
    sssTint = vec3(0.76, 0.88, 0.26);
  } else if (vMat > 137.5) {
    // Phase 4.3 Gallbladder Wall (~22 HU): rich olive-emerald fibromuscular pear-shaped sac w/ moist serosal glaze
    float mac = fbm3(vRestPos * 52.0 + vec3(2.9, 1.3, 5.4));
    float mic = fbm3(vRestPos * 230.0);
    float mott = smoothstep(0.18, 0.84, mac * 0.60 + mic * 0.40);
    baseCol = mix(vec3(0.10, 0.28, 0.14), vec3(0.24, 0.48, 0.24), mott);
    rough = mix(0.26, 0.15, mott); sss = 0.62; coat = 0.58; coatRough = 0.11; f0Scalar = 0.046;
    epimysSheen = 0.16; epimysCol = vec3(0.70, 0.86, 0.72);
    sssTint = vec3(0.34, 0.84, 0.36);
  } else if (vMat > 136.5) {
    // Phase 4.3 Hepatic Falciform Ligament & Ligamentum Teres (~30 HU): glistening pearlescent peritoneal fold
    float fib = fbm3(vRestPos * 180.0);
    baseCol = mix(vec3(0.80, 0.76, 0.72), vec3(0.95, 0.92, 0.88), fib);
    rough = mix(0.28, 0.18, fib); sss = 0.68; coat = 0.46; coatRough = 0.14;
    sssTint = vec3(0.98, 0.76, 0.68);
  } else if (vMat > 135.5) {
    // Phase 4.3 Liver Parenchyma & Glisson's Capsule (~60 HU): deep glossy mahogany-burgundy solid organ
    // with subtle micro-polygonal classic hepatic lobule reticulation & age-progressive steatosis modulation!
    float mac = fbm3(vRestPos * 28.0 + vec3(1.8, 4.3, 6.1));
    float mic = fbm3(vRestPos * 240.0);
    float lob = voronoiEdge3(vRestPos * 320.0);
    float lobSept = 1.0 - smoothstep(0.02, 0.14, lob);
    vec3 youngDark = vec3(0.24, 0.048, 0.042);
    vec3 youngLit  = vec3(0.45, 0.108, 0.088);
    // Subtle authentic elder steatotic/fibrotic warm bronze-brown shift (23y -> 85y)
    vec3 oldDark   = vec3(0.30, 0.095, 0.064);
    vec3 oldLit    = vec3(0.54, 0.195, 0.125);
    vec3 livCol = mix(mix(youngDark, oldDark, ageOss * 0.65),
                      mix(youngLit, oldLit, ageOss * 0.65),
                      smoothstep(0.16, 0.86, mac * 0.62 + mic * 0.38));
    baseCol = mix(livCol, livCol * 0.76 + vec3(0.04, 0.02, 0.02), lobSept * 0.24);
    rough = mix(0.24, 0.14, mac * 0.55 + mic * 0.45);
    sss = 0.58; coat = 0.64; coatRough = 0.10; f0Scalar = 0.048;
    epimysSheen = 0.16; epimysCol = vec3(0.88, 0.72, 0.72);
    sssTint = vec3(0.94, 0.18, 0.12);
    }
  } else if (vMat > 106.5) {
    // Phase 4.2 Respiratory System (107..135)
    if (vMat > 112.5) {
    // Phase 4.2 Parietal Pleura (~20 HU): gossamer glistening serous pleural membrane
    float ser = fbm3(vRestPos * 260.0);
    baseCol = mix(vec3(0.82, 0.78, 0.80), vec3(0.94, 0.91, 0.92), ser);
    rough = mix(0.28, 0.18, ser); sss = 0.70; coat = 0.48; coatRough = 0.14;
    sssTint = vec3(0.96, 0.74, 0.76);
  } else if (vMat > 111.5) {
    // Phase 4.2 Thoracic Diaphragm Trefoil Central Tendon (~70 HU): mother-of-pearl collagen aponeurosis
    vec3 fRaw = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(1.0, 0.0, 0.0);
    vec3 tProj = fRaw - n * dot(fRaw, n);
    vec3 tFib = (dot(tProj, tProj) > 1e-4) ? normalize(tProj) : normalize(vec3(1.0, 0.0, 0.0) - n * n.x);
    vec3 bFib = normalize(cross(n, tFib));
    anisoT = tFib; anisoB = bFib; anisoActive = 1.0;
    vec2 gT = evalFiberField(vRestPos, tFib, bFib, 0.044, 2400.0, 0.18);
    n = normalize(n + bFib * (gT.y * 0.055 * uRelief));
    baseCol = mix(vec3(0.78, 0.75, 0.70), vec3(0.95, 0.93, 0.88), smoothstep(0.14, 0.86, gT.x));
    rough = mix(0.32, 0.18, gT.x); anisoRoughT = 0.16; anisoRoughB = 0.44;
    sss = 0.56; coat = 0.34; coatRough = 0.18; f0Scalar = 0.050;
    epimysSheen = 0.20; epimysCol = vec3(0.96, 0.94, 0.96);
    sssTint = vec3(0.96, 0.80, 0.68);
  } else if (vMat > 110.5) {
    // Phase 4.2 Thoracic Diaphragm Muscular Dome & Feathered Trefoil Central Tendon MTJ (~50-70 HU)!
    vec3 fRaw = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(1.0, 0.0, 0.0);
    vec3 tProj = fRaw - n * dot(fRaw, n);
    vec3 tFib = (dot(tProj, tProj) > 1e-4) ? normalize(tProj) : normalize(vec3(1.0, 0.0, 0.0) - n * n.x);
    vec3 bFib = normalize(cross(n, tFib));
    anisoT = tFib; anisoB = bFib; anisoActive = 1.0;
    vec2 fm = evalFiberField(vRestPos, tFib, bFib, 0.048, 1950.0, 0.26);
    vec2 ff = evalFiberField(vRestPos + vec3(0.015, 0.011, 0.017), tFib, bFib, 0.022, 4200.0, 0.18);
    float h0 = pow(clamp(fm.x, 0.0, 1.0), 0.82) * 0.65 + ff.x * 0.35;
    float tendW = smoothstep(0.14, 0.88, vCartBlend + (fm.x - 0.5) * 0.42 + (ff.x - 0.5) * 0.14);
    n = normalize(n + bFib * ((fm.y * mix(0.20, 0.06, tendW) + ff.y * mix(0.09, 0.03, tendW)) * uRelief));
    vec3 musCol = mix(vec3(0.18, 0.024, 0.022), vec3(0.46, 0.088, 0.074), smoothstep(0.10, 0.85, h0));
    vec3 tenCol = mix(vec3(0.79, 0.76, 0.71), vec3(0.95, 0.93, 0.88), smoothstep(0.14, 0.86, h0));
    baseCol = mix(musCol, tenCol, tendW);
    baseCol = mix(baseCol, vec3(0.68, 0.36, 0.34), 4.0 * tendW * (1.0 - tendW) * 0.28);
    rough = mix(mix(0.46, 0.30, h0), mix(0.30, 0.18, h0), tendW);
    anisoRoughT = mix(mix(0.24, 0.16, h0), 0.15, tendW);
    anisoRoughB = mix(mix(0.60, 0.42, h0), 0.44, tendW);
    sss = mix(0.66, 0.56, tendW); coat = mix(mix(0.20, 0.30, h0), 0.34, tendW); coatRough = mix(0.22, 0.18, tendW); f0Scalar = 0.048;
    epimysSheen = mix(0.15, 0.20, tendW); epimysCol = mix(vec3(0.95, 0.76, 0.74), vec3(0.96, 0.94, 0.96), tendW);
    sssTint = mix(vec3(0.96, 0.15, 0.11), vec3(0.96, 0.80, 0.68), tendW);
  } else if (vMat > 109.5) {
    // Phase 4.2 Laryngeal Cartilages (Thyroid, Cricoid, Epiglottis, Arytenoids, ~95 HU): opalescent hyaline w/ adult ossification
    float cn = fbm3(vRestPos * 95.0);
    float oss = smoothstep(0.32, 0.82, ageOss * 0.92 + (cn - 0.5) * 0.35) * smoothstep(0.18, 0.88, ageOss);
    vec3 hyal = mix(vec3(0.73, 0.79, 0.84), vec3(0.88, 0.91, 0.93), cn);
    baseCol = mix(hyal, vec3(0.76, 0.68, 0.54), oss * 0.68);
    rough = mix(0.34, 0.46, oss); sss = mix(0.60, 0.38, oss); coat = mix(0.34, 0.18, oss); coatRough = 0.18;
    sssTint = mix(vec3(0.74, 0.88, 0.96), vec3(0.96, 0.58, 0.32), oss);
  } else if (vMat > 108.5) {
    // Phase 4.2 Bronchial Tree & Tracheal Annular Ligaments (~35 HU): warm rose-ivory fibrocartilaginous airway wall
    float fib = fbm3(vRestPos * 310.0);
    float ring = 0.5 + 0.5 * sin(vRestPos.y * 860.0 + fib * 3.0);
    baseCol = mix(vec3(0.70, 0.50, 0.48), vec3(0.88, 0.72, 0.67), fib * 0.62 + ring * 0.38);
    rough = mix(0.42, 0.28, fib); sss = 0.64; coat = 0.32; coatRough = 0.20;
    sssTint = vec3(0.98, 0.44, 0.36);
  } else if (vMat > 107.5) {
    // Phase 4.2 Tracheal C-Shaped Hyaline Cartilage Rings (~70 HU): pearlescent cool ivory-blue rings
    float cn = fbm3(vRestPos * 140.0);
    vec3 hyal = mix(vec3(0.76, 0.81, 0.85), vec3(0.91, 0.93, 0.94), cn);
    baseCol = mix(hyal, vec3(0.84, 0.80, 0.70), ageOss * 0.38);
    rough = mix(0.34, 0.24, cn); sss = 0.58; coat = 0.34; coatRough = 0.18;
    sssTint = vec3(0.76, 0.89, 0.96);
  } else if (vMat > 106.5) {
    // Phase 4.2 Aerated Lung Parenchyma & Visceral Pleura (~-780 HU):
    // Living spongy coral-rose lobules outlined by Voronoi polygonal secondary interlobular septa
    // + authentic adult age-progressive urban anthracotic lymphatic reticulation + moist visceral pleura sheen!
    float mac = fbm3(vRestPos * 26.0 + vec3(2.3, 5.7, 1.9));
    float spg = fbm3(vRestPos * 195.0);
    float fineSp = noise3(vRestPos * 620.0);
    // ~13 mm organic irregular polygonal secondary pulmonary lobules (27-cell Voronoi F2-F1 + smooth domain warp!)
    vec3 wLob = vec3(fbm3(vRestPos * 38.0 + vec3(1.7, 4.1, 2.9)),
                     fbm3(vRestPos * 38.0 + vec3(6.3, 1.2, 8.4)),
                     fbm3(vRestPos * 38.0 + vec3(3.9, 7.6, 5.2))) - 0.5;
    vec3 pLob = vRestPos * 74.0 + wLob * 1.15;
    float vEdge = voronoiEdge3(pLob);
    float septa = 1.0 - smoothstep(0.015, 0.135, vEdge);
    float lobDome = smoothstep(0.0, 0.32, vEdge);
    // Subtle velvety pillowy visceral pleura micro-relief (never cobbled!)
    float eS = 0.0014;
    vec3 lobGrad = vec3(
      voronoiEdge3((vRestPos + vec3(eS, 0.0, 0.0)) * 74.0 + wLob * 1.15) - vEdge,
      voronoiEdge3((vRestPos + vec3(0.0, eS, 0.0)) * 74.0 + wLob * 1.15) - vEdge,
      voronoiEdge3((vRestPos + vec3(0.0, 0.0, eS)) * 74.0 + wLob * 1.15) - vEdge
    );
    n = normalize(n - (lobGrad - n * dot(lobGrad, n)) * (0.10 * uRelief));
    // Youthful oxygenated spongy coral-rose (23y) -> slightly muted dusty mauve + anthracotic septa (85y)!
    vec3 youngDark = vec3(0.62, 0.27, 0.29);
    vec3 youngLit  = vec3(0.86, 0.50, 0.50);
    vec3 oldDark   = vec3(0.40, 0.22, 0.25);
    vec3 oldLit    = vec3(0.66, 0.41, 0.42);
    vec3 lungCol = mix(mix(youngDark, oldDark, ageOss), mix(youngLit, oldLit, ageOss),
                       smoothstep(0.16, 0.86, mac * 0.52 + spg * 0.32 + fineSp * 0.16) * (0.82 + 0.18 * lobDome));
    // Interlobular septa: delicate dusky rose-violet in youth -> authentic charcoal-slate anthracosis with age!
    float anthAmp = mix(0.14, 0.58, ageOss) * (0.45 + 0.55 * smoothstep(0.28, 0.80, mac));
    vec3 septCol = mix(vec3(0.46, 0.25, 0.30), vec3(0.16, 0.17, 0.21), clamp(ageOss * 1.15 + 0.18, 0.0, 1.0));
    baseCol = mix(lungCol, septCol, septa * (0.26 + 0.44 * anthAmp));
    // Subtle dark anthracotic carbon specks clustered at septal triple junctions
    float speck = smoothstep(0.72, 0.92, fbm3(vRestPos * 165.0)) * septa * anthAmp;
    baseCol = mix(baseCol, vec3(0.10, 0.11, 0.14), speck * 0.58);
    rough = mix(0.40, 0.24, lobDome * 0.6 + spg * 0.4);
    sss = 0.74; coat = 0.44 * (1.0 - septa * 0.25); coatRough = 0.14; f0Scalar = 0.044;
    epimysSheen = 0.14; epimysCol = vec3(0.96, 0.82, 0.84);
    sssTint = vec3(0.98, 0.28, 0.26);
    }
  } else if (vMat > 99.5) {
    // Phase 4.1 Cardiac & Great Vessels (100..106)
    if (vMat > 105.5) {
    // Phase 4.1 Cardiac Conduction System (SA/AV nodes, Bundle of His & Purkinje fibers): luminous warm golden-ivory
    float fib = fbm3(vRestPos * 420.0);
    float pulse = 0.5 + 0.5 * sin(vRestPos.y * 920.0 + fib * 3.0);
    baseCol = mix(vec3(0.92, 0.78, 0.24), vec3(1.00, 0.94, 0.58), fib * 0.55 + pulse * 0.45);
    rough = 0.22; sss = 0.74; coat = 0.62; coatRough = 0.12; sssTint = vec3(1.00, 0.88, 0.34);
  } else if (vMat > 104.5) {
    // Phase 4.1 Fibrous & Serous Pericardial Sac (~36 HU): silky matte-satin pale ivory-blush fibrous collagen membrane
    float weave = fbm3(vRestPos * 340.0);
    float capil = smoothstep(0.66, 0.88, fbm3(vRestPos * 165.0));
    baseCol = mix(vec3(0.84, 0.76, 0.72), vec3(0.94, 0.88, 0.84), weave);
    baseCol = mix(baseCol, vec3(0.74, 0.42, 0.40), capil * 0.24);
    rough = mix(0.46, 0.34, weave); sss = 0.66; coat = 0.20; coatRough = 0.28; sssTint = vec3(0.98, 0.66, 0.58);
  } else if (vMat > 103.5) {
    // Phase 4.1 Cardiac Valve Leaflets, Semilunar Cusps & Chordae Tendineae (~58 HU): pearlescent fibrous endocardium
    float silk = fbm3(vRestPos * 520.0);
    baseCol = mix(vec3(0.84, 0.78, 0.74), vec3(0.96, 0.92, 0.88), silk);
    rough = mix(0.32, 0.22, silk); sss = 0.62; coat = 0.40; coatRough = 0.18; sssTint = vec3(0.98, 0.74, 0.66);
  } else if (vMat > 102.5) {
    // Phase 4.1 Pulmonary Trunk & Pulmonary Arteries (~40 HU, deoxygenated): satin dusky violet-slate arterial wall
    float ring = 0.5 + 0.5 * sin(vRestPos.y * 820.0 + fbm3(vRestPos * 220.0) * 3.2);
    float adv = fbm3(vRestPos * 310.0);
    baseCol = mix(vec3(0.24, 0.20, 0.44), vec3(0.38, 0.31, 0.62), adv * 0.65 + ring * 0.35);
    rough = mix(0.44, 0.32, adv); sss = 0.54; coat = 0.24; coatRough = 0.26; sssTint = vec3(0.46, 0.34, 0.76);
  } else if (vMat > 101.5) {
    // Phase 4.1 Systemic Veins, Venae Cavae & Coronary Sinus (~38 HU, deoxygenated): deep venous indigo-plum
    float adv = fbm3(vRestPos * 280.0);
    float fine = noise3(vRestPos * 680.0);
    baseCol = mix(vec3(0.13, 0.22, 0.46), vec3(0.24, 0.36, 0.64), adv * 0.65 + fine * 0.35);
    rough = mix(0.44, 0.32, adv); sss = 0.56; coat = 0.26; coatRough = 0.25; sssTint = vec3(0.30, 0.44, 0.78);
  } else if (vMat > 100.5) {
    // Phase 4.1 Systemic Arteries, Aorta, Pulmonary Veins & Coronary Arteries (~42 HU, oxygenated): arterial crimson-coral
    float ring = 0.5 + 0.5 * sin(vRestPos.y * 920.0 + fbm3(vRestPos * 240.0) * 3.0);
    float adv = fbm3(vRestPos * 320.0);
    baseCol = mix(vec3(0.56, 0.080, 0.080), vec3(0.82, 0.17, 0.14), adv * 0.62 + ring * 0.38);
    rough = mix(0.42, 0.30, adv); sss = 0.64; coat = 0.28; coatRough = 0.24; sssTint = vec3(0.99, 0.24, 0.18);
  } else if (vMat > 99.5) {
    // Phase 4.1 Cardiac Myocardium (~45 HU): helical striated cardiac myofibers + moist epicardial satin sheen
    vec3 refAxis = normalize(vec3(0.52, -0.68, 0.51));
    vec3 tFib = normalize(refAxis - n * dot(refAxis, n));
    vec3 bFib = normalize(cross(n, tFib));
    float uL = dot(vRestPos, tFib), uC = dot(vRestPos, bFib), uN = dot(vRestPos, n);
    float fasc = fbm3(vec3(uC * 540.0, uL * 82.0, uN * 160.0)) * 0.58 +
                 noise3(vec3(uC * 1280.0, uL * 145.0, uN * 280.0)) * 0.42;
    float epicard = fbm3(vRestPos * 140.0);
    baseCol = mix(vec3(0.36, 0.078, 0.074), vec3(0.60, 0.160, 0.142), fasc);
    float sulcus = (1.0 - smoothstep(0.42, 0.76, bakedAo));
    baseCol = mix(baseCol, vec3(0.76, 0.60, 0.36), sulcus * 0.18 * epicard);
    float dF = noise3(vec3((uC + 0.0005) * 1280.0, uL * 145.0, uN * 280.0)) - fasc;
    n = normalize(n + bFib * (dF * 0.036 * uRelief));
    rough = mix(0.46, 0.33, fasc); sss = 0.68; coat = 0.24; coatRough = 0.26; sssTint = vec3(0.96, 0.16, 0.12);
    }
)GLSL"
