// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Beer-Lambert radiographic X-ray accumulation & film post-processing shaders.
 */
#include "render/studio_pbr/studio_pbr_internal.h"

namespace bs::render::detail {

namespace {

constexpr const char* kXrayAccVs = R"GLSL(#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in float aMat;
layout(location=3) in float aAo;
uniform mat4 uMvp;
uniform mat4 uModel;
uniform mat4 uView;
out vec3 vViewPos;
out vec3 vViewNorm;
out vec3 vRestPos;
out float vMat;
out float vCartBlend;
void main() {
  vRestPos = aPos;
  if (aMat > 232.5) {
    vMat = 2.0;
    vCartBlend = clamp((aMat - 232.0) / 23.0, 0.0, 1.0);
  } else if (aMat > 210.5) {
    vMat = 0.0;
    vCartBlend = clamp((aMat - 210.0) / 22.0, 0.0, 1.0);
  } else if (aMat >= 113.5 && aMat <= 134.5) {
    vMat = 111.0;
    vCartBlend = clamp((aMat - 114.0) / 20.0, 0.0, 1.0);
  } else if (aMat >= 99.5) {
    vMat = aMat;
    vCartBlend = 0.0;
  } else if (aMat >= 49.5) {
    vMat = 36.0;
    vCartBlend = clamp((aMat - 50.0) / 48.0, 0.0, 1.0);
  } else {
    vMat = aMat;
    vCartBlend = 0.0;
  }
  vec4 wp = uModel * vec4(aPos, 1.0);
  vec4 vp = uView * wp;
  vViewPos = vp.xyz;
  vViewNorm = normalize(mat3(uView) * normalize(aNorm));
  gl_Position = uMvp * wp;
}
)GLSL";

constexpr const char* kXrayAccFs = R"GLSL(#version 300 es
precision highp float;
in vec3 vViewPos;
in vec3 vViewNorm;
in vec3 vRestPos;
in float vMat;
in float vCartBlend;
uniform float uAgeMorph;
uniform float uInvModelScale;
out vec4 fragAcc;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float noise3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3(1,0,0)), f.x), mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x), mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
    f.z);
}
float fbm3(vec3 p) {
  return noise3(p) * 0.62 + noise3(p * 2.13 + vec3(5.2, 1.7, 3.1)) * 0.38;
}

void main() {
  vec3 vDir = normalize(-vViewPos);
  vec3 nV = normalize(vViewNorm);
  float ndv = abs(dot(nV, vDir));
  float ageOss = clamp(uAgeMorph, 0.0, 1.0);
  // Multi-scale anisotropic cancellous trabecular architecture (vertical compressive + oblique tensile webbing!)
  float trabV = noise3(vec3(vRestPos.x * 430.0, vRestPos.y * 210.0, vRestPos.z * 430.0));
  float trabO = noise3(vec3(vRestPos.x * 265.0 + vRestPos.y * 175.0, vRestPos.y * 440.0, vRestPos.z * 310.0));
  float trabF = noise3(vRestPos * 740.0 + vec3(3.1, 7.4, 1.9));
  float trabTex = smoothstep(0.24, 0.80, trabV * 0.44 + trabO * 0.34 + trabF * 0.22);

  // Physically calibrated relative X-ray linear attenuation (radiolucent medullary core vs dense cortical shell)
  float muBulk = 0.115;
  float muCort = 1.18;
  float wallM  = 0.0023;

  if (vMat > 158.5) {
    // Phase 4.6 CNS, Phase 4 Internal Cutaway, Wave 7 Endocrine/Repro & Phase 5-6 Lymph/Adipose attenuation
    if (vMat > 209.5) {
      muBulk = 0.044; muCort = 0.040; wallM = 0.0005;   // 210 NasalOlfactoryEpithelium / sinus exudate (+30 HU)
    } else if (vMat > 208.5) {
      muBulk = 0.052; muCort = 0.046; wallM = 0.0006;   // 209 NasalRespiratoryMucosa erectile turbinate (+38 HU)
    } else if (vMat > 207.5) {
      muBulk = 0.068; muCort = 0.062; wallM = 0.0006;   // 208 NasalHyalineCartilage septal/alar (+65 HU)
    } else if (vMat > 206.5) {
      muBulk = 0.062; muCort = 0.056; wallM = 0.0005;   // 207 AuricularElasticCartilage (+58 HU elastic pinna cartilage)
    } else if (vMat > 205.5) {
      muBulk = 0.018; muCort = 0.014; wallM = 0.0001;   // 206 HairVellusPeachFuzz (~+25 HU downy keratin)
    } else if (vMat > 204.5) {
      muBulk = 0.014; muCort = 0.012; wallM = 0.0002;   // 205 TearDropletRefractive saline tear film (~+10 HU)
    } else if (vMat > 200.5) {
      muBulk = 0.054; muCort = 0.048; wallM = 0.0006;   // Stage 4.9 Tongue & Oral Mucosa / Salivary Gland (+34..45 HU)
    } else if (vMat > 197.5) {
      muBulk = 0.015; muCort = 0.012; wallM = 0.0002;   // EyeTearMeniscus / EyeOcclusionShell / CorneaRefractiveDome (~+15..35 HU)
    } else if (vMat > 196.5) {
      muBulk = 0.095; muCort = 0.090; wallM = 0.0006;   // NailKeratinPlate (+120 HU)
    } else if (vMat > 194.5) {
      muBulk = 2.60; muCort = 2.40; wallM = 0.0018;     // GearMetalHardware / OpticalLens radiopaque hardware!
    } else if (vMat > 187.5) {
      muBulk = 0.014; muCort = 0.012; wallM = 0.0005;   // Clothing / Leather radiolucent (-400 HU)
    } else if (vMat > 185.5) {
      muBulk = 0.055; muCort = 0.050; wallM = 0.0004;   // HairStrand soft alpha-keratin (+65 HU, radiolucent!)
    } else if (vMat > 184.5) {
      muBulk = 0.13; muCort = 0.12; wallM = 0.0009;     // MammaryParenchyma dense fibroglandular (+28 HU)
    } else if (vMat > 183.5) {
      muBulk = 0.022; muCort = 0.020; wallM = 0.0004;  // VisceralAdipose radiolucent fat (-88 HU)
    } else if (vMat > 182.5) {
      muBulk = 0.085; muCort = 0.080; wallM = 0.0007;  // ChyleLacteal Cisterna Chyli & lacteals (+12 HU)
    } else if (vMat > 181.5) {
      muBulk = 0.15; muCort = 0.14; wallM = 0.0010;    // LymphoidMalt Waldeyer tonsils & Peyer GALT (+36 HU)
    } else if (vMat > 176.5) {
      muBulk = 0.16; muCort = 0.15; wallM = 0.0010;    // Sub-mm reproductive JZ / stroma / follicles / peritoneal folds (+12..+44 HU)
    } else if (vMat > 174.5) {
      muBulk = 0.10; muCort = 0.095; wallM = 0.0008;  // Lymphatic vessels (+15 HU) & nodes (+32 HU)
    } else if (vMat > 170.5 && vMat < 171.5) {
      muBulk = 0.065; muCort = 0.060; wallM = 0.0006;  // Thymus (+10 -> -55 HU fatty involution)
    } else if (vMat > 169.5 && vMat < 170.5) {
      muBulk = 0.34; muCort = 0.32; wallM = 0.0014;    // Iodine-rich Thyroid (+85 HU, subtly denser!)
    } else if (vMat > 171.5) {
      muBulk = 0.18; muCort = 0.16; wallM = 0.0011;    // Reproductive fibromuscular / gonads (+34..+40 HU)
    } else if (vMat > 166.5 && vMat < 167.5) {
      muBulk = 0.018; muCort = 0.016; wallM = 0.00035; // Spongy cut Lung parenchyma (-760 HU)
    } else if (vMat > 167.5) {
      muBulk = 0.26; muCort = 0.24; wallM = 0.0014;    // Solid cut Liver (+58 HU) & Heart endocardium (+46 HU)
    } else if (vMat > 163.5 && vMat < 164.5) {
      muBulk = 0.036; muCort = 0.032; wallM = 0.0005;  // CSF Ventricles (+8 HU, subtly radiolucent)
    } else {
      muBulk = 0.16; muCort = 0.15; wallM = 0.0010;    // Brain parenchyma, cerebellum, brainstem, spinal cord (+30..+38 HU)
    }
  } else if (vMat > 151.5) {
    // Phase 4.5 Renal, Urinary & Adrenal radiographic attenuation (clinical KUB / IVP silhouettes):
    //   152..154 Kidneys (+48 HU): bilateral retroperitoneal soft-tissue outlines flanking T12-L3
    //   155 Ureters & Renal Pelvis (+30 HU): delicate faint retroperitoneal outline
    //   156 Adrenal Glands (+22 HU): faint suprarenal soft-tissue cap
    //   157..158 Urinary Bladder & Urethra (+20..+32 HU): retropubic fluid-filled dome shadow
    if (vMat < 154.5) {
      muBulk = 0.24; muCort = 0.22; wallM = 0.0014;
    } else if (vMat < 156.5) {
      muBulk = 0.085; muCort = 0.078; wallM = 0.0007;
    } else {
      muBulk = 0.13; muCort = 0.12; wallM = 0.0009;
    }
  } else if (vMat > 143.5) {
    // Phase 4.4 Gastrointestinal Tract radiographic attenuation:
    // Authentic clinical abdominal X-ray (KUB): hollow gas-containing Stomach & Haustrated Colon show
    // faint mottled gas/fluid silhouettes (+15..+32 HU) without washing out the lumbar spine or pelvis!
    float gasN = smoothstep(0.28, 0.78, fbm3(vRestPos * 38.0));
    if (vMat > 149.5 && vMat < 150.5) {
      muBulk = 0.024; muCort = 0.022; wallM = 0.0004;  // Mesenteric adipose (-75 HU, radiolucent fat plane)
    } else if (vMat > 146.5 && vMat < 147.5) {
      muBulk = mix(0.022, 0.072, gasN); muCort = 0.068; wallM = 0.0008;  // Haustrated colon (mixed gas/soft tissue)
    } else if (vMat > 144.5 && vMat < 145.5) {
      muBulk = mix(0.026, 0.092, gasN); muCort = 0.082; wallM = 0.0009;  // Stomach w/ upright fundus air bubble (Magenblase)
    } else {
      muBulk = 0.078; muCort = 0.084; wallM = 0.0009;  // Esophagus, small bowel, rectum & taeniae (+25..+45 HU)
    }
  } else if (vMat > 135.5) {
    // Phase 4.3 Hepatobiliary, Pancreas & Spleen radiographic attenuation:
    // Solid right-upper-quadrant Liver (+60 HU) & left-upper-quadrant Spleen (+52 HU) produce authentic
    // radiopaque sub-diaphragmatic shadows beneath both hemidiaphragms on clinical Chest/Abdominal X-Rays!
    if (vMat > 136.5 && vMat < 139.5) {
      muBulk = 0.12; muCort = 0.11; wallM = 0.0008;  // Gallbladder/biliary/falciform (+22..+30 HU)
    } else if (vMat > 140.5 && vMat < 142.5) {
      muBulk = 0.20; muCort = 0.18; wallM = 0.0012;  // Pancreas (+45 HU)
    } else {
      muBulk = 0.30; muCort = 0.28; wallM = 0.0018;  // Solid Liver (+60 HU) & Spleen (+52 HU)
    }
  } else if (vMat > 106.5) {
    // Phase 4.2 Respiratory System radiographic attenuation:
    //   107 LungParenchyma (-780 HU): RADIOLUCENT aerated lung fields (delicate faint vascular/alveolar haze!)
    //   108/110 Tracheal/Laryngeal Cartilage (+70..+95 HU): subtle midline airway cartilage silhouette
    //   109 BronchialWall (+35 HU): faint hilar bronchovascular markings
    //   111/112 Diaphragm (+52..+70 HU): crisp dense hemidiaphragm dome silhouette!
    //   113 ParietalPleura (+20 HU): ultra-faint pleural line
    if (vMat < 107.5) {
      muBulk = 0.015; muCort = 0.012; wallM = 0.00030;
    } else if (vMat > 110.5 && vMat < 135.0) {
      muBulk = 0.28; muCort = 0.26; wallM = 0.0016;
    } else if (vMat > 112.5) {
      muBulk = 0.014; muCort = 0.014; wallM = 0.0002;
    } else {
      muBulk = 0.056; muCort = 0.068; wallM = 0.0006;
    }
  } else if (vMat > 99.5) {
    // Phase 4.1 Heart, Pericardium & Great Vessels (~45 HU solid 10-cm blood-filled mediastinal mass -> authentic PA Chest X-Ray CTR!)
    float isPericard = (vMat > 104.5 && vMat < 105.5) ? 1.0 : 0.0;
    float isValve    = (vMat > 103.5 && vMat < 104.5) ? 1.0 : 0.0;
    muBulk = mix(0.29, 0.032, isPericard) * (1.0 - 0.45 * isValve);
    muCort = mix(0.24, 0.030, isPericard) * (1.0 - 0.45 * isValve);
    wallM  = mix(0.0017, 0.0003, isPericard);
  } else if (vMat > 35.5) {
    // Phase 3.3 Volumetric Skeletal Muscle Bellies, Tendons & Fasciae (~50-72 HU): authentic clinical soft-tissue radiographic shadow!
    float isTendon = (vMat > 36.5 && vMat < 38.5) ? 1.0 : 0.0;
    muBulk = mix(0.044, 0.052, isTendon);
    muCort = mix(0.050, 0.064, isTendon);
    wallM  = 0.0005;
  } else if (vMat > 31.5) {
    // Phase 3.1 Dense Fibrous Ligaments / Capsules / Membranes (~50-75 HU): subtle soft-tissue radiographic shadow!
    muBulk = 0.042; muCort = 0.055; wallM = 0.0005;
  } else if (vMat > 30.5) {
    // Radiopaque BaSO4-loaded PMMA Bone Cement (~1600 HU): distinct moderately bright acrylic mantle around prosthesis stems
    muBulk = 0.88; muCort = 1.28; wallM = 0.0020;
  } else if (vMat > 29.5) {
    // Medical PEEK Polymer Interbody Cage (~110 HU): clinically radiolucent polymer body (tracked via Ti marker pins!)
    muBulk = 0.055; muCort = 0.070; wallM = 0.0006;
  } else if (vMat > 28.5) {
    // Type-II Anodized Grade-5 Titanium Plates & Polyaxial Tulips (~4800 HU): crisp blazing-white radiographic plates!
    muBulk = 3.00; muCort = 3.90; wallM = 0.0032;
  } else if (vMat > 27.5) {
    // Surgical Cobalt-Chrome Alloy CoCrMo (~10500 HU): peak orthopedic radiopacity (spinal rods, hip femoral head/stem)
    muBulk = 3.60; muCort = 4.45; wallM = 0.0036;
  } else if (vMat > 26.5) {
    // Gutta-Percha Root Canal Obturation (~2600 HU): crisp white endodontic cones inside tooth roots!
    muBulk = 1.85; muCort = 2.45; wallM = 0.0022;
  } else if (vMat > 25.5) {
    // Purulent Abscess Pus (~22 HU): dark radiolucent fluid-filled periapical/coronal abscess void
    muBulk = 0.02; muCort = 0.02; wallM = 0.0002;
  } else if (vMat > 24.5) {
    // Grade-5 Titanium Threaded Dental Implant (~4800 HU): blazing-white machined screw inside jawbone!
    muBulk = 2.95; muCort = 3.85; wallM = 0.0032;
  } else if (vMat > 23.5) {
    // Monolithic Zirconia Ceramic Crown (~3200 HU): bright radiopaque prosthetic crown shell!
    muBulk = 2.15; muCort = 2.85; wallM = 0.0026;
  } else if (vMat > 22.5) {
    // High-Noble Dental Gold Alloy Crown (~14000 HU): peak metallic X-Ray attenuation!
    muBulk = 3.85; muCort = 4.65; wallM = 0.0036;
  } else if (vMat > 21.5) {
    // Nanoceramic Composite Resin Filling (~1450 HU): moderate radiopacity distinct from enamel & metal
    muBulk = 0.92; muCort = 1.24; wallM = 0.0018;
  } else if (vMat > 20.5) {
    // Silver-Mercury Dental Amalgam Filling (~8500 HU): classic brilliant-white metallic restoration!
    muBulk = 3.30; muCort = 4.10; wallM = 0.0034;
  } else if (vMat > 19.5) {
    // Mineralized Dental Calculus (~960 HU): visibly radiopaque tartar spurs along gingival/interproximal necks!
    muBulk = 0.42; muCort = 0.86; wallM = 0.0014;
  } else if (vMat > 18.5) {
    // Soft Dental Plaque biofilm (~18 HU): radiolucent organic film
    muBulk = 0.02; muCort = 0.02; wallM = 0.0002;
  } else if (vMat > 16.5) {
    // Open-cell load-bearing trabecular bone struts (Substantia spongiosa): crisp delicate arches without blowout
    muBulk = 0.20; muCort = 0.46; wallM = 0.0010;
  } else if (vMat > 15.5) {
    // Dental caries (demineralized radiolucent cavity)
    muBulk = 0.04; muCort = 0.03; wallM = 0.0004;
  } else if (vMat > 14.5) {
    // Dental pulp chamber (radiolucent soft neurovascular core)
    muBulk = 0.03; muCort = 0.03; wallM = 0.0003;
  } else if (vMat > 13.5) {
    // Dental dentin / tooth roots (~1750 HU): solid radiopaque roots clearly legible inside alveolar bone
    muBulk = 0.62; muCort = 0.88; wallM = 0.0018;
  } else if (vMat > 12.5) {
    // Air-filled paranasal sinuses / acoustic cavities (radiolucent)
    muBulk = 0.01; muCort = 0.01; wallM = 0.0002;
  } else if (vMat > 8.5) {
    // Neural canals & micro-vasculature (radiolucent soft tissue)
    muBulk = 0.05; muCort = 0.08; wallM = 0.0005;
  } else if (vMat > 7.5) {
    // Osteophyte / syndesmophyte sclerotic bone spur
    muBulk = 0.42; muCort = 1.15; wallM = 0.0022;
  } else if (vMat > 6.5) {
    // Osteolytic marrow lesion (punched-out radiolucent defect)
    muBulk = 0.03; muCort = 0.02; wallM = 0.0003;
  } else if (vMat > 5.5) {
    // Osteosarcoma mineralizing sunburst spicules
    muBulk = 0.56; muCort = 1.24; wallM = 0.0026;
  } else if (vMat > 4.5) {
    // Knee menisci fibrocartilage (radiolucent -> crisp dark knee joint space!)
    muBulk = 0.05; muCort = 0.04; wallM = 0.0004;
  } else if (vMat > 3.5) {
    // Pubic symphysis: radiolucent cleft in young adults -> progressive senescent chondral ossification
    float syn = smoothstep(0.22, 0.92, ageOss);
    muBulk = mix(0.05, 0.28, syn); muCort = mix(0.05, 0.65, syn); wallM = mix(0.0006, 0.0014, syn);
  } else if (vMat > 2.5) {
    // Dental enamel (~2650 HU): densest biological tissue -> crisp bright tooth crowns
    muBulk = 1.48; muCort = 1.98; wallM = 0.0025;
  } else if (vMat > 1.5) {
    // Hyaline costal cartilage: radiolucent in young adults! Suppress attenuation inside the 6-8 mm
    // endosteal rib-cup overlap (`vCartBlend`) to eliminate false radiopaque CCJ overlap blobs, and
    // synthesize realistic fine granular/marginal senescent costal calcification for older adults (45-85y).
    float overlapFade = 1.0 - smoothstep(0.04, 0.55, vCartBlend);
    float fineGran = smoothstep(0.46, 0.84, fbm3(vRestPos * 155.0)) *
                     smoothstep(0.38, 0.82, noise3(vRestPos * 290.0 + vec3(2.1, 4.7, 1.3)));
    float margCalc = pow(1.0 - clamp(ndv, 0.0, 1.0), 1.65) * smoothstep(0.36, 0.78, fbm3(vRestPos * 115.0));
    float calc = smoothstep(0.32, 0.96, ageOss) * clamp(fineGran * 0.85 + margCalc * 0.55, 0.0, 1.0);
    muBulk = mix(0.038, 0.16, calc) * overlapFade;
    muCort = mix(0.045, 0.42, calc) * overlapFade;
    wallM  = mix(0.00042, 0.0012, calc) * overlapFade;
  } else if (vMat > 0.5) {
    // Intervertebral fibrocartilage discs (radiolucent -> clean vertebral endplate separation!)
    muBulk = 0.052; muCort = 0.045; wallM = 0.00048;
  } else {
    // Cortical bone with hollow radiolucent fatty medullary canal & age-dependent osteopenic cortical thinning
    float ageScale = mix(1.0, 0.70, ageOss);
    muBulk = 0.105 * ageScale * mix(1.0, 0.72, vCartBlend * 0.35);
    muCort = 1.24 * ageScale * mix(1.0, 0.84, vCartBlend * 0.25);
    wallM  = mix(0.0024, 0.0015, ageOss);
  }

  float depthMeters = max(0.0, -vViewPos.z) * uInvModelScale;
  float signedBulk  = (gl_FrontFacing ? -1.0 : 1.0) * depthMeters * muBulk;
  // Physical hollow-tube grazing chord amplification: razor-crisp bright parallel cortical rails
  // enclosing a visibly darker radiolucent medullary canal + crisp cancellous trabecular webbing!
  // Soft-tissue visceral organs (vMat > 99.5) cast velvety homogeneous water-density shadows without hollow bone rails or trabecular grain!
  float isOrganTissue = step(99.5, vMat);
  float invCos      = 1.0 / clamp(ndv, mix(0.15, 0.55, isOrganTissue), 1.0);
  float rimBand     = pow(1.0 - clamp(ndv, 0.0, 1.0), 1.85) * (1.0 - isOrganTissue * 0.85);
  float cortPath    = muCort * wallM * (0.44 + 0.56 * invCos + 1.38 * rimBand);
  float trabSignal  = muCort * wallM * (0.18 + 0.82 * trabTex) * 0.56 * (0.55 + 0.45 * ndv) * (1.0 - isOrganTissue);

  fragAcc = vec4(signedBulk, cortPath, trabSignal, 1.0);
}
)GLSL";

constexpr const char* kXrayPostFs = R"GLSL(#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uAccTex;
uniform vec2 uInvRes;
uniform float uKvp;
uniform float uDose;
uniform float uScaleComp;
out vec4 fragColor;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float evalTau(vec2 uv) {
  vec4 acc = texture(uAccTex, uv);
  if (acc.a < 0.5) return 0.0;
  float bulk = max(0.0, acc.r);
  float cort = max(0.0, acc.g);
  float trab = max(0.0, acc.b);
  // Hollow-core attenuation saturation: thin solid bone scales linearly, while thick hollow cavities
  // (145 mm cranial cavity, long-bone medullary canals, vertebral marrow) softly saturate bulk density
  // so cranial vault diploe, sinuses, pedicles, individual tarsals, and dental roots stay legible!
  float effBulk = 0.0135 * log(1.0 + bulk / 0.0135);
  float kvpFactor = pow(75.0 / clamp(uKvp, 35.0, 140.0), 1.18);
  return (effBulk * 21.0 + cort * 50.0 + trab * 28.0) * kvpFactor * uDose * uScaleComp;
}

void main() {
  float tauC = evalTau(vUv);
  if (tauC < 1e-4) {
    float mottleBg = (hash12(gl_FragCoord.xy * 0.73) - 0.5) * 0.007;
    vec2 vigBg = vUv - 0.5;
    float colliBg = clamp(1.0 - dot(vigBg, vigBg) * 0.28, 0.76, 1.0);
    fragColor = vec4(clamp(vec3(0.010, 0.013, 0.018) * colliBg + vec3(mottleBg), 0.0, 1.0), 1.0);
    return;
  }

  // Hospital DR log-optical-density domain (MUSICA / UNIQUE multi-scale detail processing):
  float dC = log(1.0 + tauC * 1.40);

  // Fine scale (1.4 px): sharpens cortical walls, trabecular arches, sutures, joint margins & dental roots
  float dF1 = log(1.0 + evalTau(vUv + vec2( uInvRes.x * 1.4, 0.0)) * 1.40);
  float dF2 = log(1.0 + evalTau(vUv + vec2(-uInvRes.x * 1.4, 0.0)) * 1.40);
  float dF3 = log(1.0 + evalTau(vUv + vec2(0.0,  uInvRes.y * 1.4)) * 1.40);
  float dF4 = log(1.0 + evalTau(vUv + vec2(0.0, -uInvRes.y * 1.4)) * 1.40);
  float dFine = 0.25 * (dF1 + dF2 + dF3 + dF4);

  // Broad scale (5.5 px, foreground-masked local contrast): separates overlapping bones (spine through
  // sternum, tarsals, skull base/sinuses) without dark/bright ringing halos along external silhouettes!
  float bSum = 0.0;
  float bW = 0.0;
  vec2 offsets[8] = vec2[8](
    vec2( 5.5,  0.0), vec2(-5.5,  0.0), vec2( 0.0,  5.5), vec2( 0.0, -5.5),
    vec2( 3.9,  3.9), vec2(-3.9,  3.9), vec2( 3.9, -3.9), vec2(-3.9, -3.9)
  );
  for (int i = 0; i < 8; ++i) {
    float ts = evalTau(vUv + offsets[i] * uInvRes);
    if (ts > 0.02) {
      bSum += log(1.0 + ts * 1.40);
      bW += 1.0;
    }
  }
  float dBroad = (bW > 0.5) ? (bSum / bW) : dC;
  float interiorMask = clamp((bW - 2.0) / 6.0, 0.0, 1.0);

  float hf = dC - dFine;
  float mf = (dC - dBroad) * interiorMask;
  float dEnh = max(0.0, dC + 0.46 * hf + 0.36 * mf);

  // Dual-regime Beer-Lambert + Wide-Latitude DICOM GSDF film response:
  // Exact Beer-Lambert transmittance (`1 - exp(-tau)`) at low/mid density, transitioning smoothly into
  // a wide-dynamic-range logarithmic shoulder so dense overlaps NEVER blow out to flat #FFFFFF!
  float tau = max(0.0, (exp(dEnh) - 1.0) / 1.40);
  float att = 1.0 - exp(-tau);
  float logLat = dEnh / log(1.0 + 7.2 * 1.40);
  float hiBlend = smoothstep(0.45, 2.60, tau);
  float film = mix(att * 0.86, clamp(logLat * 1.02, 0.0, 0.985), hiBlend);
  film = clamp(pow(clamp(film, 0.0, 1.0), 0.94), 0.0, 0.99);

  // Clinical PACS neutral silver-halide DR monochrome palette (subtle 2% phosphor cool cast)
  vec3 bgAir   = vec3(0.010, 0.012, 0.015);
  vec3 lowBone = vec3(0.28, 0.31, 0.35);
  vec3 midTone = vec3(0.69, 0.73, 0.77);
  vec3 hiBone  = vec3(0.96, 0.97, 0.99);
  vec3 col = mix(bgAir, lowBone, smoothstep(0.0, 0.30, film));
  col = mix(col, midTone, smoothstep(0.24, 0.68, film));
  col = mix(col, hiBone,  smoothstep(0.62, 0.98, film));

  // Subtle realistic radiographic quantum mottle + collimator edge falloff
  float mottle = (hash12(gl_FragCoord.xy * 0.73) - 0.5) * (0.008 + 0.010 * film);
  vec2 vig = vUv - 0.5;
  float colli = clamp(1.0 - dot(vig, vig) * 0.28, 0.76, 1.0);
  col = clamp(col * colli + vec3(mottle), 0.0, 1.0);
  fragColor = vec4(col, 1.0);
}
)GLSL";

}  // namespace

const char* xray_acc_vs_source() noexcept { return kXrayAccVs; }
const char* xray_acc_fs_source() noexcept { return kXrayAccFs; }
const char* xray_post_fs_source() noexcept { return kXrayPostFs; }

}  // namespace bs::render::detail
