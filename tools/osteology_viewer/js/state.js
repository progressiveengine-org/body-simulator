// SPDX-License-Identifier: AGPL-3.0-only
// Core constants, anatomical pose presets, WebGL2 context & global simulator state
"use strict";


const NUM_JOINTS = 20;
const DEG2RAD = Math.PI / 180.0;

// Curated interactive joint sliders driving the 20-joint C++26 CT rig
// Euler convention: [flexX (+ = forward/down), rotY (+ = left), abdZ (+ = tilt right/out)]
const POSE_PRESETS = {
  standing: {
    name: "Standing", sub: "Anatomical neutral", rootRot: [0, 0, 0], rootY: 0,
    j: {}, anim: "idle",
  },
  geriatric_standing: {
    name: "90y Kyphosis", sub: "Photo-calibrated 90y stance", rootRot: [-10.5, 0, 0], rootY: 0,
    j: {
      1: [9.5, 0.5, 1.2], 2: [34.5, 1.5, -2.5], 3: [14.5, -1.0, 1.2], 4: [-40.0, 0.5, 0.8],
      6: [10.0, 0, -5.0], 7: [10.5, 0, 5.5],
      8: [18.0, -5.0, -3.5], 9: [21.0, 5.5, 4.0],
      10: [-16.0, 0, 0], 11: [-20.0, 0, 0],
      14: [-9.0, 5.5, 3.8], 15: [-9.5, -6.0, -4.2],
      16: [14.5, 0, 0], 17: [15.5, 0, 0],
      18: [-6.0, 0, 0], 19: [-6.5, 0, 0],
    }, anim: "idle",
  },
  walking: {
    name: "Walking Gait", sub: "Live 60 FPS stride", rootRot: [0, 0, 0], rootY: 0,
    j: {}, anim: "walk",
  },
  sitting: {
    name: "Sitting (90°)", sub: "Chair posture", rootRot: [-6, 0, 0], rootY: 0.0,
    j: {
      1: [10, 0, 0], 2: [6, 0, 0], 3: [-4, 0, 0],
      8: [-26, -24, 6], 9: [-26, 24, -6], 10: [-64, 0, 0], 11: [-64, 0, 0],
      14: [-88, 6, 7], 15: [-88, -6, -7], 16: [86, 0, 0], 17: [86, 0, 0], 18: [4, 0, 0], 19: [4, 0, 0],
    }, anim: "idle",
  },
  supine: {
    name: "Lying Supine", sub: "Exam table (back)", rootRot: [-90, 0, 0], rootY: 0.0,
    j: {
      8: [-4, -10, 8], 9: [-4, 10, -8], 10: [-10, 0, 0], 11: [-10, 0, 0],
      14: [3, 12, 5], 15: [3, -12, -5], 16: [6, 0, 0], 17: [6, 0, 0], 18: [18, 0, 0], 19: [18, 0, 0],
    }, anim: "idle",
  },
  prone: {
    name: "Lying Prone", sub: "Flat face-down, head turned", rootRot: [90, 0, 0], rootY: 0.0,
    j: {
      1: [-4, 0, 0], 2: [-3, 0, 0],
      3: [-6, 32, -5], 4: [-3, 36, -3],
      6: [0, 0, -5], 7: [0, 0, 5],
      8: [6, -12, 18], 9: [6, 12, -18], 10: [-18, 0, 0], 11: [-18, 0, 0],
      14: [1, -4, 4], 15: [1, 4, -4], 16: [3, 0, 0], 17: [3, 0, 0], 18: [28, 0, 0], 19: [28, 0, 0],
    }, anim: "idle",
  },
  lithotomy: {
    name: "Lithotomy", sub: "Obstetric / pelvic exam", rootRot: [-94, 0, 0], rootY: 0.0,
    j: {
      1: [6, 0, 0], 2: [6, 0, 0], 3: [12, 0, 0],
      8: [-10, -14, 12], 9: [-10, 14, -12], 10: [-20, 0, 0], 11: [-20, 0, 0],
      14: [-100, 34, 14], 15: [-100, -34, -14], 16: [94, 0, 0], 17: [94, 0, 0], 18: [12, 0, 0], 19: [12, 0, 0],
    }, anim: "idle",
  },
  microgravity: {
    name: "0-G Microgravity", sub: "NASA neutral float", rootRot: [-10, 0, 0], rootY: 0.16,
    j: {
      1: [12, 0, 0], 2: [10, 0, 0], 3: [6, 0, 0],
      6: [0, 0, 8], 7: [0, 0, -8],
      8: [-38, -18, 18], 9: [-38, 18, -18], 10: [-46, 0, 0], 11: [-46, 0, 0],
      14: [-36, 8, 8], 15: [-36, -8, -8], 16: [44, 0, 0], 17: [44, 0, 0], 18: [22, 0, 0], 19: [22, 0, 0],
    }, anim: "float0g",
  },
  squat: {
    name: "Ergonomic Squat", sub: "Lifting / disc load", rootRot: [18, 0, 0], rootY: 0.0,
    j: {
      1: [18, 0, 0], 2: [12, 0, 0], 3: [-15, 0, 0], 4: [-10, 0, 0],
      8: [-54, -10, 18], 9: [-54, 10, -18], 10: [-48, 0, 0], 11: [-48, 0, 0],
      14: [-94, 18, 22], 15: [-94, -18, -22], 16: [100, 0, 0], 17: [100, 0, 0], 18: [-22, 0, 0], 19: [-22, 0, 0],
    }, anim: "idle",
  },
  overhead: {
    name: "Overhead Reach", sub: "2:1 scapular + cranium guard", rootRot: [0, 0, 0], rootY: 0.0,
    j: {
      6: [-18, 0, 24], 7: [-18, 0, -24],
      8: [-136, 12, 8], 9: [-136, -12, -8],
      10: [-12, 0, 0], 11: [-12, 0, 0],
    }, anim: "idle",
  },
  bicep_curl: {
    name: "Bicep Flex", sub: "Concentric upper-limb pump", rootRot: [0, 0, 0], rootY: 0.0,
    j: {
      1: [-3, 0, 0], 2: [-4, 0, 0],
      6: [0, 0, 16], 7: [0, 0, -16],
      8: [-18, -12, 58], 9: [-18, 12, -58],
      10: [-104, 0, 0], 11: [-104, 0, 0],
      14: [-6, 8, 6], 15: [-6, -8, -6], 16: [10, 0, 0], 17: [10, 0, 0],
    }, anim: "idle",
  },
  lunge: {
    name: "Split Lunge", sub: "Asymmetric hip flex/ext", rootRot: [10, 0, 0], rootY: 0.0,
    j: {
      1: [-4, 0, 0], 2: [-4, 0, 0],
      8: [-34, -8, 14], 9: [24, 8, -14], 10: [-68, 0, 0], 11: [-56, 0, 0],
      14: [-84, 6, 6], 15: [26, -4, -6], 16: [88, 0, 0], 17: [54, 0, 0], 18: [-10, 0, 0], 19: [28, 0, 0],
    }, anim: "idle",
  },
  bridge: {
    name: "Glute Bridge", sub: "Supine posterior chain", rootRot: [-70, 0, 0], rootY: 0.0,
    j: {
      1: [-12, 0, 0], 2: [-12, 0, 0], 3: [14, 0, 0],
      8: [18, 8, 16], 9: [18, -8, -16], 10: [-14, 0, 0], 11: [-14, 0, 0],
      14: [-12, 8, 12], 15: [-12, -8, -12], 16: [96, 0, 0], 17: [96, 0, 0], 18: [-18, 0, 0], 19: [-18, 0, 0],
    }, anim: "idle",
  },
  trail_run: {
    name: "Trail Run", sub: "Dynamic athletic propulsion", rootRot: [10, -6, 0], rootY: 0.0,
    j: {
      1: [6, -8, 2], 2: [6, -12, 2], 3: [-8, 8, 0], 4: [-4, 6, 0],
      8: [-48, -10, 10], 9: [38, 8, -12], 10: [-86, 0, 0], 11: [-74, 0, 0],
      14: [24, 0, 4], 15: [-56, 0, -4], 16: [52, 0, 0], 17: [62, 0, 0], 18: [26, 0, 0], 19: [-12, 0, 0],
    }, anim: "idle",
  },
  parkour_leap: {
    name: "Parkour Leap", sub: "Airborne rooftop stride", rootRot: [16, -8, 3], rootY: 0.14,
    j: {
      1: [10, -6, 2], 2: [8, -10, 2], 3: [-12, 8, -2], 4: [-6, 8, -2],
      8: [-68, -14, 22], 9: [32, 16, -28], 10: [-74, 0, 0], 11: [-52, 0, 0],
      14: [-76, 6, 8], 15: [24, -4, -6], 16: [88, 0, 0], 17: [104, 0, 0], 18: [18, 0, 0], 19: [28, 0, 0],
    }, anim: "idle",
  },
  skate_carve: {
    name: "Skate Carve", sub: "Deep bowl crouch & balance", rootRot: [14, 22, -6], rootY: 0.0,
    j: {
      1: [12, 8, 3], 2: [10, 12, 4], 3: [-10, -18, 0], 4: [-6, -20, 0],
      8: [-36, -18, 44], 9: [14, 18, -38], 10: [-38, 0, 0], 11: [-44, 0, 0],
      14: [-62, 16, 18], 15: [-56, -18, -16], 16: [74, 0, 0], 17: [68, 0, 0], 18: [-18, 0, 0], 19: [-16, 0, 0],
    }, anim: "idle",
  },
  sup_paddle: {
    name: "SUP Paddle", sub: "Stand-up paddleboard stance", rootRot: [4, 8, 0], rootY: 0.0,
    j: {
      1: [3, 6, 0], 2: [4, 10, 0], 3: [-4, -8, 0],
      8: [-64, -18, 16], 9: [-28, 16, -10], 10: [-42, 0, 0], 11: [-34, 0, 0],
      14: [-12, 8, 10], 15: [-12, -8, -10], 16: [16, 0, 0], 17: [16, 0, 0],
    }, anim: "idle",
  },
  climb_reach: {
    name: "Climb Reach", sub: "Alpine rock-face high step", rootRot: [12, -14, 4], rootY: 0.0,
    j: {
      1: [6, -6, -2], 2: [4, -8, -2], 3: [-8, 12, 0],
      8: [-112, -14, 18], 9: [-52, 18, -16], 10: [-32, 0, 0], 11: [-78, 0, 0],
      14: [-68, 22, 22], 15: [-16, -12, -10], 16: [86, 0, 0], 17: [24, 0, 0],
    }, anim: "idle",
  },
  sofa_lounge: {
    name: "Sofa Lounge", sub: "Asymmetric relaxed seated", rootRot: [-16, 6, -3], rootY: 0.0,
    j: {
      1: [8, -4, 2], 2: [6, -4, 2], 3: [-4, 4, -2],
      8: [-18, -16, 18], 9: [-24, 18, -14], 10: [-44, 0, 0], 11: [-58, 0, 0],
      14: [-96, 18, 22], 15: [-68, -10, -12], 16: [112, 0, 0], 17: [62, 0, 0],
    }, anim: "idle",
  },
  drive_compact: {
    name: "Drive: Compact Car", sub: "350mm wheel, H-shift, 3 ped", rootRot: [-7, 0, 0], rootY: 0.0,
    j: {}, anim: "drivesim", vehicle: "compact",
  },
  drive_bus: {
    name: "Drive: City Bus", sub: "450mm flat 56° + tall lever", rootRot: [-3, 0, 0], rootY: 0.0,
    j: {}, anim: "drivesim", vehicle: "bus",
  },
  drive_moto: {
    name: "Ride: Motorcycle", sub: "Bars, 2-finger brake, pegs", rootRot: [13, 0, 0], rootY: 0.0,
    j: {}, anim: "drivesim", vehicle: "motorcycle",
  },
  drive_formula: {
    name: "Drive: Formula / GT", sub: "290mm yoke, paddles, 2 ped", rootRot: [-13, 0, 0], rootY: 0.0,
    j: {}, anim: "drivesim", vehicle: "formula",
  },
  drive_rally: {
    name: "Drive: Rally Seq", sub: "330mm wheel + seq stick", rootRot: [-5, 0, 0], rootY: 0.0,
    j: {}, anim: "drivesim", vehicle: "rally",
  },
};

function createDefaultAppearanceControls() {
  const urlEdition = (typeof window !== "undefined" && window.location && window.location.search)
    ? new URLSearchParams(window.location.search).get("edition")
    : null;
  const editionMode = (urlEdition && urlEdition.toLowerCase() === "censored") ? "CENSORED" : "FULL";
  return {
    schemaVersion: "1.0",
    editionMode,
    activeZone: "pubic",
    liveShaderSync: true,
    presetId: "neutral",
    modified: false,
    pubicHair: {
      shapePreset: "NaturalTriangle",
      density01: 0.72,
      abundance01: 0.68,
      coarsenessUm: 92.0,
      curlTightness01: 0.68,
      lengthMm: 34.0,
      superiorExtent01: 0.55,
      lateralWidth01: 0.55,
      labialInferiorExtent01: 0.60,
      centerOffsetXMm: 0.0,
      verticalOffsetMm: 0.0,
      graying01: -1.0,
      melaninShift: 0.0,
      customMask: new Uint8Array(256),
      customMaskActive: false,
    },
    regionalBodyHair: {
      axillary: { density01: 0.55, lengthMm: 22.0, coarsenessUm: 82.0, coverage01: 0.65, shaved01: 0.0, trimLengthMm: -1.0 },
      forearmsHands: { density01: 0.25, lengthMm: 9.0, coarsenessUm: 52.0, coverage01: 0.55 },
      lowerLegsThighs: { density01: 0.30, lengthMm: 11.0, coarsenessUm: 58.0, coverage01: 0.60 },
      chestAbdomen: { density01: 0.05, lengthMm: 4.0, coarsenessUm: 40.0, coverage01: 0.15 },
      backLumbar: { density01: 0.04, lengthMm: 4.0, coarsenessUm: 38.0, coverage01: 0.15 },
      eyebrows: { thickness01: 0.50, archHeight01: 0.50, density01: 0.72, glabellaFill01: 0.12, tailLength01: 0.65 },
      eyelashes: { upperLengthMm: 9.5, lowerLengthMm: 5.2, curl01: 0.55, density01: 0.72 },
      facialVellus01: 0.35,
    },
    scalpHair: {
      lengthCm: 32.0,
      density01: 0.75,
      coarsenessUm: 72.0,
      curlClass: "Type1B",
      waveAmplitude01: 0.25,
      volumeLoft01: 0.50,
      partPosition: 0.0,
      hairlineHeightMm: 0.0,
      hairlineShape: "Oval",
      frizzFlyaways01: 0.18,
      tipSunBleach01: 0.12,
      dyeBlend01: 0.0,
      dyeRgb: [0.25, 0.16, 0.10],
    },
    skinDetails: {
      freckleDensity01: 0.12,
      freckleSpreadBody01: 0.10,
      moleNevusDensity01: 0.15,
      veinVisibility01: 0.22,
      skinOilinessSheen01: 0.28,
      stretchMarks01: 0.05,
      cellulite01: 0.12,
      tanIntensity01: 0.12,
      wrinkleDepthScale: 1.0,
      poreSizeScale: 1.0,
      scarIntensity01: 0.0,
    },
    nails: {
      fingernailLengthMm: 2.0,
      toenailLengthMm: 1.0,
      nailShape: "Natural",
      polishOpacity01: 0.0,
      polishRgb: [0.78, 0.22, 0.28],
    },
    mammaryDetails: {
      areolaDiameterMm: 38.0,
      areolaPigment01: 0.35,
      nippleDiameterMm: 11.0,
      nippleProjectionMm: 6.5,
      montgomeryTubercles01: 0.30,
    },
    faceMicro: {
      canthalTiltDeg: 2.0,
      eyelidCreaseDepth01: 0.55,
      upperLipFullness: 0.50,
      lowerLipFullness: 0.55,
      earSizeScale: 1.0,
      earProtrusionDeg: 0.0,
      earlobeAttached01: 0.30,
      cheekboneProminence: 0.50,
      jawWidthScale: 1.0,
      chinProjectionMm: 0.0,
      dimpleDepth01: 0.0,
      clavicleDefinition01: 0.45,
      navelDepth01: 0.55,
    },
  };
}

const state = {
  atlas: null,
  meshIndex: null,
  meshBin: null,
  meshBins: new Map(),
  bundlePromises: new Map(),
  meshCache: new Map(),
  sexMode: "quartet",
  sexMorph: 0.0,
  ageYears: 23.0,
  heightM: 1.74,
  eyeColor: "blue",
  ancestry: "north_eu",
  renderMode: 0,
  // External Load & Ergonomic Optimizer state
  loadPreset: "none",     // "none" | "r_bag" | "l_bag" | "box2h" | "backpack" | "r_strap"
  loadMassKg: 15.0,
  autoHoldPose: true,     // Automatically poses skeleton into anatomical carrying posture on Loads tab (configurable!)
  showHeatmap: true,
  showForceVectors: true,
  lastLoadReport: null,
  lastOptSummary: "",
  jointStressArr: new Float32Array(20),
  // Adult Skeletal Pathology & Congenital Anomaly state (mirrors C++26 bs::SkeletalPathologySpec + 8-layer stack)
  pathoKind: 0,           // Currently inspected condition id (0..23)
  pathoSeverity: 0.85,
  pathoCobbDeg: 38.0,
  pathoBilateral: false,
  pathoFdiTooth: 46,
  pathoRestMat: "auto",   // "auto" | "amalgam" | "composite" | "ceramic" | "gold"
  pathoBridge: false,
  pathoEndo: true,
  pathoCat: "all",        // "all" | "tumor" | "dental" | "spine" | "cong"
  activePathos: new Map(),// Multi-layer composable map: kindId -> { sev, cobb, fdi, bilateral, rmat, bridge, endo }
  pathoMaskArr: new Float32Array(32),
  hideToothPt: [0, 0, 0, 0],
  pathoCheckKind: 14,     // Smart Anatomical Site Plausibility Validator selected condition
  pathoCheckSite: 8,      // Smart Anatomical Site Plausibility Validator selected site (0..13)
  tumorOverlayCache: new Map(),
  activeLesionRest: [0, 0, 0],
  activeLesionWorld: [0, 0, 0],
  activeCallouts: [],
  // Canonical TA2 Musculoskeletal Enthesis Atlas state (734 muscle/ligament attachment sites)
  enthesisAtlas: null,
  showEnthesisPins: false,
  enthesisRegion: -1,     // -1 = All regions, 0..11 = specific region
  enthesisKind: -1,       // -1 = All kinds, 0..5 = Origin/Insertion/Ligament/Aponeurosis/Capsule/Groove
  enthesisSearch: "",
  selectedEnthesisId: -1,
  lastEnthesisScreenPts: [],
  lastRigData: null,
  lastCamPos: [0, 0, 2.8],
  lDownX: 0, lDownY: 0,
  // Watertight 3D Bone Fracture Engine state (10 AO/OTA & Tile-C pelvic shatter patterns!)
  fracPattern: 0,         // 0 = Intact, 1..10 = canonical fracture pattern
  fracDisp: 0.72,         // [0..1] live 60 FPS displacement slider (0=hairline, 1=displaced shatter)
  fracComm: 0.70,         // [0..1] cleavage jaggedness & shard density
  fracLevel: 0.50,        // [0.20..0.80] diaphyseal fracture level
  fracSeed: 42,
  fracClosed: true,       // Closed soft-tissue periosteal/fascial envelope vs open
  fractureCache: null,    // Active GPU VAO + fragment metadata cache
  // Bone Surgery & Orthopedic Hardware Engine state (11 ORIF, resection, arthroplasty & amputation procedures!)
  surgProc: 0,            // 0 = Native, 1..11 = canonical surgical / ORIF procedure
  surgHardware: true,     // Toggle metallic/PEEK/PMMA hardware vs bare bone resection / stump
  surgPairFrac: true,     // Pair ORIF hardware with hairline-reduced Stage 2 fracture
  surgGap: 0.07,          // [0..0.35] residual hairline fracture gap under ORIF fixation
  surgRight: true,        // Right vs Left unilateral targeting
  surgeryCache: null,     // Active surgical resection + orthopedic hardware GPU VAO cache
  activeTab: "pose",
  selectedBoneId: "os_pubis",
  currentMeshKey: "FullSkeleton206",
  regionFilter: "All",
  searchText: "",
  sliceAxis: 1,
  sliceNorm: 1.05,
  sliceFlip: 1.0,
  reliefStrength: 1.0,
  // Posing & Animation state
  poseName: "standing",
  playing: true,
  breathing: true,
  selfCollisionGuard: true,
  lastCollisionLabel: "Clear (0 mm clip)",
  animSpeed: 1.0,
  simTime: 0.0,
  symmetricJoints: true,
  jointEuler: Array.from({ length: NUM_JOINTS }, () => [0, 0, 0]),
  rootRot: [0, 0, 0],
  rootY: 0.0,
  // DriveSim.org Parametric Multi-Vehicle Ergonomics & 38-Bone Articulated Grip state
  driveVehicle: "compact",
  driveSpec: null,          // Populated lazily via makeDriveCockpitPresetJs()
  driveAutoAnim: true,      // True = live driving animation loop; false = manual steer/shift/pedal sliders
  driveShowProps: true,     // Render live 3D steering wheel/yoke/bars, shifter & 2/3-pedal bank
  driveManual: { steerDeg: -22, shift01: 0.0, gear: 3, seqPull: 0, clutch01: 0.0, brake01: 0.0, throttle01: 0.35, signal: 0, leanDeg: 0 },
  driveLiveInfo: { steerDeg: 0, gear: 3, shift01: 0, clutch01: 0, brake01: 0, throttle01: 0, palmErrL: 0, palmErrR: 0, xover: false, gripL: "Rim", gripR: "Rim" },
  lastFingerMats: null,
  lastDriveMeta: null,
  // Camera Director state
  camMode: "orbit",     // "orbit" | "fly" | "track"
  projMode: "persp",    // "persp" | "ortho"
  fovDeg: 38.0,
  trackJointId: 0,
  showFloorGrid: true,
  // Studio Photorealism & Lighting state
  lightPreset: 0,       // 0=Photo Studio, 1=Museum Warm, 2=Surgical OR, 3=Lab Bright
  gfxQuality: "ultra",  // "ultra" (2048px Shadows+SSAO+Bloom+FXAA) | "balanced" (1024px+SSAO) | "fast" (Direct PBR)
  lightYawDeg: 0.0,     // Orbit studio key softbox around subject (-180..+180 deg)
  exposure: 1.08,       // Photographic EV exposure multiplier
  ssaoStrength: 1.05,   // Dual-scale SSAO cavity intensity
  bloomStrength: 0.22,  // Optical lens specular bloom intensity
  showStudioFloor: true,
  // Orbit / damped target state
  yaw: 0.24, pitch: 0.08, dist: 2.85,
  targetYaw: 0.24, targetPitch: 0.08, targetDist: 2.85,
  panX: 0, panY: 0, panZ: 0,
  targetPanX: 0, targetPanY: 0, targetPanZ: 0,
  // Free-Fly 6-DoF camera state
  flyPos: [0.35, 0.25, 2.35],
  flyYaw: 0.0, flyPitch: -0.05,
  flySpeed: 1.4,
  keysDown: new Set(),
  // Mouse, Right-Click Dissection Context Menu & Ruler state
  dragging: false, panning: false, lastX: 0, lastY: 0, rDownX: 0, rDownY: 0,
  hiddenParts: new Set(),
  showLigaments: true,
  showMuscles: true,
  showFascia: false,
  showAdipose: false,
  showSkin: false,
  showHair: false,
  showClothing: false,
  showNerves: true,
  showOrgans: true,
  showLungs: true,
  showHepatobiliary: true,
  showGI: true,
  showRenal: true,
  showCns: true,
  showEndocrine: true,
  showLymph: true,
  showVessels: true,
  // Phase 3.5 Physiology, Neuro-Sensory & Thermoregulation Lab state
  physAmbC: 22.0,
  physMets: 1.2,
  physClo: 0.65,
  physBloodLossMl: 0,
  physCare: "urban",
  physHour: 9.0,
  physStress: 0.15,
  physAffection: 0.35,
  physToxin: "none",
  physToxinDose: 0.55,
  physStrokeCms: 3.2,
  physContactC: 35.0,
  physPressKpa: 4.0,
  physBodyFat: 0.21,
  rulerMode: false,
  rulerPts: [],         // Up to 2 world-space points { local:[x,y,z], world:[x,y,z] }
  activeMesh: null,
  lastMvp: null,
  lastModel: null,
  lastJointMats: null,
  lastFrameMs: performance.now(),
  fpsSmoothed: 60.0,
  fastGpuMode: (new URLSearchParams(window.location.search).get("fast") === "1" ||
                (typeof localStorage !== "undefined" && localStorage.getItem("bs_fast_gpu") === "1")),
  // Canonical Adult Appearance & Hair Studio Controls (mirrors bs::AppearanceControlsSpec 1:1)
  appearanceControls: createDefaultAppearanceControls(),
};

const canvas = document.getElementById("glcanvas");
const overlay = document.getElementById("overlay-2d");
const ctx2d = overlay.getContext("2d");
const gl = canvas.getContext("webgl2", {
  antialias: true,
  alpha: false,
  powerPreference: "default",
  failIfMajorPerformanceCaveat: false,
});
if (!gl) {
  document.getElementById("hud-info").textContent = "WebGL2 is required.";
  throw new Error("WebGL2 is required.");
}
const hasFloatFbo = !!(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float"));
const HDR_INTERNAL = hasFloatFbo ? gl.RGBA16F : gl.RGBA8;
const HDR_TYPE = hasFloatFbo ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
const HDR_ENCODE = hasFloatFbo ? 1.0 : 0.25;
const HDR_DECODE = hasFloatFbo ? 1.0 : 4.0;

