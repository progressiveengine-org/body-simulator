// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unified BioFluid Optical BRDF/BSDF & Wet-Skin Clearcoat Shader Evaluator implementation.
 */
#include "render/biofluid_optics.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace bs::render {

static_assert(std::is_trivially_copyable_v<BioFluidOpticalParams>,
              "BioFluidOpticalParams must remain trivially copyable POD");
static_assert(std::is_standard_layout_v<BioFluidOpticalParams>,
              "BioFluidOpticalParams must remain standard-layout POD");

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvFourPi = 1.0f / (4.0f * kPi);

inline float sanitize_finite(float v, float fallback) noexcept {
  return std::isfinite(v) ? v : fallback;
}

inline float clamp01(float v) noexcept {
  const float f = sanitize_finite(v, 0.0f);
  return std::clamp(f, 0.0f, 1.0f);
}

inline float mix_f(float a, float b, float t) noexcept {
  return a + (b - a) * t;
}

inline std::array<float, 3> mix_rgb(
    const std::array<float, 3>& a,
    const std::array<float, 3>& b,
    float t) noexcept {
  return {
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t,
  };
}

inline float dot3_arr(
    const std::array<float, 3>& a,
    const std::array<float, 3>& b) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline std::array<float, 3> norm3_arr(
    const std::array<float, 3>& v,
    const std::array<float, 3>& fallback) noexcept {
  const float x = sanitize_finite(v[0], 0.0f);
  const float y = sanitize_finite(v[1], 0.0f);
  const float z = sanitize_finite(v[2], 0.0f);
  const float len2 = x * x + y * y + z * z;
  if (len2 <= 1e-12f) {
    return fallback;
  }
  const float inv = 1.0f / std::sqrt(len2);
  return {x * inv, y * inv, z * inv};
}

inline std::array<float, 3> sanitize_nonneg_rgb(const std::array<float, 3>& c) noexcept {
  return {
      std::max(0.0f, sanitize_finite(c[0], 0.0f)),
      std::max(0.0f, sanitize_finite(c[1], 0.0f)),
      std::max(0.0f, sanitize_finite(c[2], 0.0f)),
  };
}

inline float ggx_ndf(float ndh, float alpha) noexcept {
  const float a2 = alpha * alpha;
  const float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
  return a2 / std::max(1e-7f, kPi * denom * denom);
}

inline float smith_ggx_vis(float ndv, float ndl, float alpha) noexcept {
  const float a2 = alpha * alpha;
  const float gv = ndl * std::sqrt(a2 + (1.0f - a2) * ndv * ndv);
  const float gl = ndv * std::sqrt(a2 + (1.0f - a2) * ndl * ndl);
  return 0.5f / std::max(1e-6f, gv + gl);
}

constexpr BioFluidOpticalKind kAllKinds[] = {
    BioFluidOpticalKind::Water,
    BioFluidOpticalKind::Tears,
    BioFluidOpticalKind::Sweat,
    BioFluidOpticalKind::Urine,
    BioFluidOpticalKind::Csf,
    BioFluidOpticalKind::SynovialFluid,
    BioFluidOpticalKind::SerousFluid,
    BioFluidOpticalKind::Saliva,
    BioFluidOpticalKind::NasalMucus,
    BioFluidOpticalKind::BronchialMucus,
    BioFluidOpticalKind::Blood,
    BioFluidOpticalKind::Plasma,
    BioFluidOpticalKind::LymphChyle,
    BioFluidOpticalKind::Bile,
    BioFluidOpticalKind::GastricJuice,
    BioFluidOpticalKind::Sebum,
    BioFluidOpticalKind::GiContent,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    BioFluidOpticalKind::CervicalMucus,
    BioFluidOpticalKind::VestibularLubrication,
    BioFluidOpticalKind::PreEjaculate,
    BioFluidOpticalKind::SeminalFluid,
    BioFluidOpticalKind::MenstrualFluid,
#endif
};

constexpr const char* kBioFluidGlslSnippet = R"GLSL(
// ---------------------------------------------------------------------------
// Unified BioFluid Optical BRDF/BSDF & Wet-Skin Clearcoat Evaluator (GLES 3.20)
// ---------------------------------------------------------------------------
struct BioFluidOptics {
  float ior;
  float roughness;
  vec3 sigmaA;
  vec3 sigmaS;
  float gHg;
  float turbidity;
  float wetDarkening;
  float filmThicknessMm;
  vec3 scatterTint;
  float clearcoatBoost;
};

const float kBioFluidPi = 3.14159265359;
const float kBioFluidInvFourPi = 0.07957747155;

float evalBioFluidFresnelInterface(float cosThetaI, float etaI, float etaT) {
  float ei = max(1.0, etaI);
  float et = max(1.0, etaT);
  if (abs(et - ei) < 1e-6) {
    return 0.0;
  }
  float ci = clamp(cosThetaI, 0.0, 1.0);
  float sin2I = max(0.0, 1.0 - ci * ci);
  float ratio = ei / et;
  float sin2T = ratio * ratio * sin2I;
  if (sin2T >= 1.0) {
    return 1.0;
  }
  float ct = sqrt(max(0.0, 1.0 - sin2T));
  float rsDen = max(1e-7, ei * ci + et * ct);
  float rpDen = max(1e-7, et * ci + ei * ct);
  float rs = (ei * ci - et * ct) / rsDen;
  float rp = (et * ci - ei * ct) / rpDen;
  return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

float evalBioFluidFresnel(float cosThetaI, float ior) {
  return evalBioFluidFresnelInterface(cosThetaI, 1.0, ior);
}

vec3 evalBioFluidTransmittance(vec3 sigmaA, vec3 sigmaS, float pathLengthM) {
  float d = max(0.0, pathLengthM);
  vec3 sigmaT = max(vec3(0.0), sigmaA) + max(vec3(0.0), sigmaS);
  vec3 tau = min(vec3(80.0), sigmaT * d);
  return exp(-tau);
}

vec3 evalBioFluidTransmittance(BioFluidOptics p, float pathLengthM) {
  return evalBioFluidTransmittance(p.sigmaA, p.sigmaS, pathLengthM);
}

float evalBioFluidHenyeyGreenstein(float cosTheta, float g) {
  float gc = clamp(g, -0.95, 0.95);
  float ct = clamp(cosTheta, -1.0, 1.0);
  float denom = max(1e-4, 1.0 + gc * gc - 2.0 * gc * ct);
  return kBioFluidInvFourPi * (1.0 - gc * gc) / (denom * sqrt(denom));
}

float bfGgxNdf(float ndh, float alpha) {
  float a2 = alpha * alpha;
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(1e-7, kBioFluidPi * denom * denom);
}

float bfSmithGgxVis(float ndv, float ndl, float alpha) {
  float a2 = alpha * alpha;
  float gv = ndl * sqrt(a2 + (1.0 - a2) * ndv * ndv);
  float gl = ndv * sqrt(a2 + (1.0 - a2) * ndl * ndl);
  return 0.5 / max(1e-6, gv + gl);
}

void evalBioFluidSurfaceBsdf(
    BioFluidOptics p,
    vec3 n,
    vec3 v,
    vec3 l,
    float pathLengthM,
    vec3 envReflRad,
    vec3 bgRad,
    vec3 lightRad,
    out vec3 outSpec,
    out vec3 outTrans,
    out vec3 outScatter,
    out float outFresnel) {
  vec3 nn = (dot(n, n) > 1e-12) ? normalize(n) : vec3(0.0, 1.0, 0.0);
  vec3 vv = (dot(v, v) > 1e-12) ? normalize(v) : nn;
  vec3 ll = (dot(l, l) > 1e-12) ? normalize(l) : nn;

  float ndv = clamp(dot(nn, vv), 0.0, 1.0);
  float ndl = clamp(dot(nn, ll), 0.0, 1.0);
  float iorSafe = max(1.0, p.ior);

  float fresnel = evalBioFluidFresnel(ndv, iorSafe);
  outFresnel = fresnel;

  float invIor = 1.0 / iorSafe;
  float sin2T = invIor * invIor * max(0.0, 1.0 - ndv * ndv);
  float cosT = sqrt(max(0.01, 1.0 - min(0.99, sin2T)));
  float d = (pathLengthM >= 0.0) ? pathLengthM : (max(0.0, p.filmThicknessMm) * 1e-3 / cosT);

  vec3 sA = max(vec3(0.0), p.sigmaA);
  vec3 sS = max(vec3(0.0), p.sigmaS);
  vec3 sT = sA + sS;
  vec3 blTrans = evalBioFluidTransmittance(sA, sS, d);
  vec3 omega = sS / max(vec3(1e-8), sT);

  float cosScatter = clamp(-dot(vv, ll), -1.0, 1.0);
  float hg = evalBioFluidHenyeyGreenstein(cosScatter, p.gHg);
  float fourPiHg = 4.0 * kBioFluidPi * hg;
  float hgNorm = fourPiHg / (1.0 + fourPiHg);
  float diffuseAng = 0.25 + 0.75 * ndl;
  float gAbs = abs(clamp(p.gHg, -0.95, 0.95));
  vec3 wMs = vec3(1.0) - exp(-min(vec3(80.0), sS * d * (1.0 - gAbs)));
  vec3 phaseW = mix(vec3(hgNorm), vec3(diffuseAng), wMs);

  float refractEntry = 1.0 - fresnel;
  vec3 tBallistic = vec3(refractEntry) * blTrans;
  vec3 sMax = vec3(refractEntry) * (vec3(1.0) - blTrans) * omega;
  vec3 sEff = sMax * phaseW * clamp(p.scatterTint, vec3(0.0), vec3(1.0));

  outSpec = vec3(fresnel) * max(vec3(0.0), envReflRad);
  outTrans = tBallistic * max(vec3(0.0), bgRad);
  outScatter = sEff * max(vec3(0.0), lightRad);
}

void applyWetFilmToSkinFull(
    BioFluidOptics fluid,
    float coverage,
    float filmThicknessMm,
    float porosity,
    inout vec3 albedo,
    inout float roughness,
    inout float clearcoat,
    inout float coatRoughness,
    inout float ior,
    inout float sssWeight) {
  float cov = clamp(coverage, 0.0, 1.0);
  if (cov <= 1e-6) {
    return;
  }
  float por = clamp(porosity, 0.0, 1.0);
  float refThickMm = max(0.04, fluid.filmThicknessMm);
  float thickMm = (filmThicknessMm >= 0.0) ? filmThicknessMm : max(0.0, fluid.filmThicknessMm);
  float filmRatio = clamp(thickMm / refThickMm, 0.0, 1.0);

  float darkDepth = clamp(fluid.wetDarkening * (0.55 + 0.45 * por), 0.0, 1.0);
  float darkTarget = clamp(1.0 - darkDepth, 0.72, 0.88);
  float darkScale = mix(1.0, darkTarget, filmRatio);

  float roundTripM = thickMm * 1e-3 * 2.30;
  vec3 sA = max(vec3(0.0), fluid.sigmaA);
  vec3 sS = max(vec3(0.0), fluid.sigmaS);
  vec3 sT = sA + sS;
  vec3 tRt = evalBioFluidTransmittance(sA, sS, roundTripM);
  vec3 omega = sS / max(vec3(1e-8), sT);

  vec3 dryAlb = clamp(albedo, vec3(0.0), vec3(1.0));
  vec3 skinUnder = dryAlb * darkScale;
  vec3 filmScatter = (vec3(1.0) - tRt) * omega * clamp(fluid.scatterTint, vec3(0.0), vec3(1.0));
  vec3 coatedAlb = skinUnder * tRt + filmScatter;

  albedo = clamp(mix(dryAlb, coatedAlb, cov), vec3(0.0), vec3(1.0));
  float fRough = clamp(fluid.roughness, 0.005, 0.50);
  roughness = clamp(mix(roughness, fRough, cov), 0.005, 1.0);
  float coatTarget = max(0.96, clamp(fluid.clearcoatBoost, 0.0, 1.0));
  clearcoat = clamp(max(clearcoat, cov * coatTarget), 0.0, 1.0);
  coatRoughness = clamp(mix(coatRoughness, fRough, cov), 0.005, 1.0);
  ior = mix(ior, max(1.0, fluid.ior), cov);

  float avgT = (tRt.r + tRt.g + tRt.b) * 0.33333333;
  sssWeight = clamp(sssWeight * (1.0 - cov * (1.0 - avgT)), 0.0, 1.0);
}

void applyWetFilmToSkin(
    BioFluidOptics fluid,
    float coverage,
    float porosity,
    inout vec3 albedo,
    inout float roughness,
    inout float clearcoat,
    inout float coatRoughness) {
  float tmpIor = 1.40;
  float tmpSss = 1.0;
  applyWetFilmToSkinFull(
      fluid, coverage, -1.0, porosity, albedo, roughness, clearcoat, coatRoughness, tmpIor, tmpSss);
}

void evalWetWhiteCottonOptics(
    vec3 dryClothAlbedo,
    vec3 skinUnderlayAlbedo,
    float saturation,
    float fiberIor,
    float liquidIor,
    float clothThicknessMm,
    float drySigmaS,
    out vec3 outAlbedo,
    out float outTranslucency,
    out float outRoughness,
    out float outClearcoat) {
  float sat = clamp(saturation, 0.0, 1.0);
  vec3 dryAlb = clamp(dryClothAlbedo, vec3(0.02), vec3(0.98));
  float nF = clamp(fiberIor, 1.25, 1.80);
  float nL = clamp(liquidIor, 1.15, nF - 0.02);
  float num = nF - nL;
  float den = max(0.05, nF - 1.0);
  float sRatio = clamp((num * num) / (den * den), 0.02, 1.0);

  float ssDry = max(100.0, drySigmaS);
  float ssWet = ssDry * (1.0 - sat * (1.0 - sRatio));
  float yDry = clamp(dot(dryAlb, vec3(0.2126, 0.7152, 0.0722)), 0.04, 0.98);
  float sigK = ssDry * (((1.0 - yDry) * (1.0 - yDry)) / max(0.08, 2.0 * yDry));
  float dM = max(5.0e-5, clothThicknessMm * 1e-3);

  float aD = 1.0 + sigK / ssDry;
  float bD = sqrt(max(1e-6, aD * aD - 1.0));
  float eD = exp(-min(40.0, 2.0 * bD * ssDry * dM));
  float rDry = clamp((1.0 - eD) / max(1e-5, (aD + bD) - (aD - bD) * eD), 0.0, 0.99);

  float aW = 1.0 + sigK / max(1.0, ssWet);
  float bW = sqrt(max(1e-6, aW * aW - 1.0));
  float eW = exp(-min(40.0, 2.0 * bW * max(1.0, ssWet) * dM));
  float denW = max(1e-5, (aW + bW) - (aW - bW) * eW);
  float rWet = clamp((1.0 - eW) / denW, 0.0, 0.99);
  float tWet = clamp((2.0 * bW * exp(-min(40.0, bW * max(1.0, ssWet) * dM))) / denW, 0.0, 0.98);

  float rInt = sat * clamp(1.0 - 1.0 / (nL * nL), 0.0, 0.65);
  float rTw = ((1.0 - 0.04 * sat) * (1.0 - rInt) * rWet) / max(0.15, 1.0 - rInt * rWet);
  float whiteW = smoothstep(0.76, 0.90, yDry);
  float rawScale = clamp(rTw / max(0.05, rDry), 0.42, 1.0);
  float wetScale = mix(1.0, clamp(mix(0.60, rawScale, 0.55) + 0.10 * whiteW, 0.54, 0.86), pow(max(1e-5, sat), 0.76));
  vec3 pearlWet = dryAlb * wetScale * mix(vec3(1.0), vec3(0.97, 0.98, 1.00), sat * whiteW * 0.40);

  outTranslucency = clamp(tWet * mix(0.08, 1.12, pow(max(1e-5, sat), 1.15)), 0.0, 0.68);
  float skinBlend = clamp(outTranslucency * (0.48 + 0.24 * whiteW) * smoothstep(0.06, 0.92, sat), 0.0, 0.52);
  outAlbedo = clamp(mix(pearlWet, clamp(skinUnderlayAlbedo, vec3(0.04), vec3(0.95)), skinBlend), vec3(0.02), vec3(0.96));
  outRoughness = mix(0.74, 0.16, smoothstep(0.14, 0.92, sat));
  outClearcoat = clamp(0.62 * smoothstep(0.28, 0.96, sat), 0.0, 0.85);
}
)GLSL";

}  // namespace

BioFluidOpticalParams make_biofluid_optical_params(
    BioFluidOpticalKind kind,
    float clinical_mod_01) noexcept {
  const float m = clamp01(clinical_mod_01);
  BioFluidOpticalParams p{};

  switch (kind) {
    case BioFluidOpticalKind::Water: {
      p.ior = 1.333f;
      p.roughness = 0.008f;
      p.sigma_a_rgb = {0.35f, 0.06f, 0.015f};
      p.sigma_s_rgb = {0.001f, 0.002f, 0.004f};
      p.g_hg = 0.05f;
      p.turbidity_01 = 0.0f;
      p.meniscus_wet_darkening_01 = 0.24f;
      p.film_thickness_mm = 0.15f;
      p.scatter_tint_rgb = {0.94f, 0.98f, 1.00f};
      p.clearcoat_boost_01 = 0.98f;
      return p;
    }

    case BioFluidOpticalKind::Tears: {
      p.ior = 1.337f;
      p.roughness = 0.008f;
      p.sigma_a_rgb = {0.45f, 0.12f, 0.08f};
      p.sigma_s_rgb = {0.08f, 0.10f, 0.14f};
      p.g_hg = 0.35f;
      p.turbidity_01 = 0.01f;
      p.meniscus_wet_darkening_01 = 0.22f;
      p.film_thickness_mm = 0.08f;
      p.scatter_tint_rgb = {0.96f, 0.98f, 1.00f};
      p.clearcoat_boost_01 = 0.98f;
      return p;
    }

    case BioFluidOpticalKind::Sweat: {
      p.ior = mix_f(1.334f, 1.339f, m);
      p.roughness = mix_f(0.010f, 0.016f, m);
      p.sigma_a_rgb = mix_rgb({0.50f, 0.22f, 0.25f}, {1.30f, 0.87f, 1.35f}, m);
      p.sigma_s_rgb = mix_rgb({0.15f, 0.18f, 0.24f}, {1.55f, 1.78f, 2.24f}, m);
      p.g_hg = mix_f(0.30f, 0.50f, m);
      p.turbidity_01 = mix_f(0.01f, 0.06f, m);
      p.meniscus_wet_darkening_01 = 0.24f;
      p.film_thickness_mm = mix_f(0.10f, 0.22f, m);
      p.scatter_tint_rgb = mix_rgb({0.96f, 0.97f, 0.98f}, {0.95f, 0.93f, 0.88f}, m);
      p.clearcoat_boost_01 = 0.97f;
      return p;
    }

    case BioFluidOpticalKind::Urine: {
      // 0.0: crystal-clear watery pale straw (100 mOsm/kg) -> 1.0: deep concentrated amber (1200 mOsm/kg)
      p.ior = mix_f(1.335f, 1.341f, m);
      p.roughness = mix_f(0.005f, 0.010f, m);
      p.sigma_a_rgb = mix_rgb({0.65f, 1.95f, 10.5f}, {16.5f, 112.0f, 415.0f}, m);
      p.sigma_s_rgb = mix_rgb({0.05f, 0.06f, 0.09f}, {1.60f, 2.20f, 3.20f}, m);
      p.g_hg = 0.35f;
      p.turbidity_01 = mix_f(0.003f, 0.055f, m);
      p.meniscus_wet_darkening_01 = 0.15f;
      p.film_thickness_mm = 0.18f;
      p.scatter_tint_rgb = mix_rgb({1.00f, 0.98f, 0.86f}, {0.94f, 0.60f, 0.10f}, m);
      p.clearcoat_boost_01 = 0.99f;
      return p;
    }

    case BioFluidOpticalKind::Csf: {
      p.ior = mix_f(1.335f, 1.339f, m);
      p.roughness = mix_f(0.008f, 0.018f, m);
      p.sigma_a_rgb = mix_rgb({0.40f, 0.15f, 0.20f}, {8.0f, 28.0f, 85.0f}, m);
      p.sigma_s_rgb = mix_rgb({0.05f, 0.06f, 0.08f}, {35.0f, 42.0f, 52.0f}, m);
      p.g_hg = mix_f(0.20f, 0.62f, m);
      p.turbidity_01 = mix_f(0.005f, 0.32f, m);
      p.meniscus_wet_darkening_01 = 0.23f;
      p.film_thickness_mm = 0.18f;
      p.scatter_tint_rgb = mix_rgb({0.96f, 0.98f, 0.99f}, {0.94f, 0.84f, 0.52f}, m);
      p.clearcoat_boost_01 = 0.97f;
      return p;
    }

    case BioFluidOpticalKind::SynovialFluid: {
      p.ior = mix_f(1.342f, 1.348f, m);
      p.roughness = mix_f(0.016f, 0.032f, m);
      p.sigma_a_rgb = mix_rgb({2.0f, 6.0f, 22.0f}, {12.0f, 32.0f, 110.0f}, m);
      p.sigma_s_rgb = mix_rgb({1.2f, 1.5f, 2.0f}, {140.0f, 155.0f, 180.0f}, m);
      p.g_hg = mix_f(0.55f, 0.70f, m);
      p.turbidity_01 = mix_f(0.04f, 0.52f, m);
      p.meniscus_wet_darkening_01 = 0.22f;
      p.film_thickness_mm = 0.32f;
      p.scatter_tint_rgb = mix_rgb({0.96f, 0.93f, 0.76f}, {0.90f, 0.82f, 0.44f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::SerousFluid: {
      p.ior = mix_f(1.337f, 1.344f, m);
      p.roughness = mix_f(0.012f, 0.026f, m);
      p.sigma_a_rgb = mix_rgb({1.8f, 5.0f, 18.0f}, {11.8f, 30.0f, 98.0f}, m);
      p.sigma_s_rgb = mix_rgb({0.8f, 1.0f, 1.4f}, {80.8f, 91.0f, 106.4f}, m);
      p.g_hg = mix_f(0.45f, 0.68f, m);
      p.turbidity_01 = mix_f(0.03f, 0.44f, m);
      p.meniscus_wet_darkening_01 = 0.23f;
      p.film_thickness_mm = 0.20f;
      p.scatter_tint_rgb = mix_rgb({0.97f, 0.94f, 0.80f}, {0.90f, 0.84f, 0.56f}, m);
      p.clearcoat_boost_01 = 0.97f;
      return p;
    }

    case BioFluidOpticalKind::Saliva: {
      p.ior = mix_f(1.340f, 1.345f, m);
      p.roughness = mix_f(0.010f, 0.022f, m);
      p.sigma_a_rgb = mix_rgb({0.95f, 0.85f, 1.20f}, {3.0f, 3.0f, 4.4f}, m);
      p.sigma_s_rgb = mix_rgb({4.5f, 5.8f, 8.0f}, {52.0f, 60.0f, 72.0f}, m);
      p.g_hg = mix_f(0.64f, 0.72f, m);
      p.turbidity_01 = mix_f(0.03f, 0.26f, m);
      p.meniscus_wet_darkening_01 = 0.18f;
      p.film_thickness_mm = 0.30f;
      p.scatter_tint_rgb = {0.97f, 0.98f, 0.99f};
      p.clearcoat_boost_01 = 0.98f;
      return p;
    }

    case BioFluidOpticalKind::NasalMucus: {
      // 0.0: crystal-clear watery rhinorrhea -> 1.0: turbid yellow-green mucopurulent
      p.ior = mix_f(1.343f, 1.358f, m);
      p.roughness = mix_f(0.018f, 0.056f, m);
      p.sigma_a_rgb = mix_rgb({1.8f, 1.6f, 2.4f}, {160.0f, 95.0f, 480.0f}, m);
      p.sigma_s_rgb = mix_rgb({8.0f, 9.5f, 12.0f}, {620.0f, 720.0f, 480.0f}, m);
      p.g_hg = mix_f(0.52f, 0.74f, m);
      p.turbidity_01 = mix_f(0.05f, 0.83f, m);
      p.meniscus_wet_darkening_01 = 0.22f;
      p.film_thickness_mm = mix_f(0.24f, 0.55f, m);
      p.scatter_tint_rgb = mix_rgb({0.94f, 0.96f, 0.97f}, {0.74f, 0.78f, 0.26f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::BronchialMucus: {
      p.ior = mix_f(1.346f, 1.362f, m);
      p.roughness = mix_f(0.026f, 0.068f, m);
      p.sigma_a_rgb = mix_rgb({3.2f, 3.0f, 4.5f}, {190.0f, 115.0f, 540.0f}, m);
      p.sigma_s_rgb = mix_rgb({28.0f, 32.0f, 38.0f}, {740.0f, 840.0f, 560.0f}, m);
      p.g_hg = mix_f(0.58f, 0.76f, m);
      p.turbidity_01 = mix_f(0.14f, 0.88f, m);
      p.meniscus_wet_darkening_01 = 0.21f;
      p.film_thickness_mm = mix_f(0.35f, 0.75f, m);
      p.scatter_tint_rgb = mix_rgb({0.93f, 0.94f, 0.92f}, {0.72f, 0.76f, 0.24f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::Blood: {
      // 0.0: dark burgundy deoxygenated venous (SpO2 70%) -> 1.0: bright crimson arterial (SpO2 99%)
      p.ior = 1.390f;
      p.roughness = 0.018f;
      p.sigma_a_rgb = mix_rgb({1950.0f, 6400.0f, 8200.0f}, {480.0f, 8200.0f, 10500.0f}, m);
      p.sigma_s_rgb = mix_rgb({520.0f, 680.0f, 840.0f}, {780.0f, 860.0f, 980.0f}, m);
      p.g_hg = 0.92f;
      p.turbidity_01 = 0.94f;
      p.meniscus_wet_darkening_01 = 0.28f;
      p.film_thickness_mm = 0.35f;
      p.scatter_tint_rgb = mix_rgb({0.28f, 0.025f, 0.042f}, {0.76f, 0.022f, 0.014f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::Plasma: {
      p.ior = mix_f(1.350f, 1.358f, m);
      p.roughness = mix_f(0.014f, 0.028f, m);
      p.sigma_a_rgb = mix_rgb({3.0f, 12.0f, 42.0f}, {22.0f, 95.0f, 320.0f}, m);
      p.sigma_s_rgb = mix_rgb({2.5f, 3.0f, 4.0f}, {180.0f, 210.0f, 250.0f}, m);
      p.g_hg = mix_f(0.48f, 0.70f, m);
      p.turbidity_01 = mix_f(0.06f, 0.60f, m);
      p.meniscus_wet_darkening_01 = 0.23f;
      p.film_thickness_mm = 0.24f;
      p.scatter_tint_rgb = mix_rgb({0.96f, 0.90f, 0.66f}, {0.92f, 0.78f, 0.34f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::LymphChyle: {
      // 0.0: clear pale amber fasting lymph -> 1.0: opaque milky-white postprandial chyle
      p.ior = mix_f(1.344f, 1.392f, m);
      p.roughness = mix_f(0.015f, 0.045f, m);
      p.sigma_a_rgb = mix_rgb({2.0f, 5.5f, 16.0f}, {8.0f, 10.0f, 16.0f}, m);
      p.sigma_s_rgb = mix_rgb({2.5f, 3.2f, 4.5f}, {2400.0f, 2650.0f, 3000.0f}, m);
      p.g_hg = mix_f(0.50f, 0.74f, m);
      p.turbidity_01 = mix_f(0.04f, 0.92f, m);
      p.meniscus_wet_darkening_01 = 0.22f;
      p.film_thickness_mm = mix_f(0.22f, 0.38f, m);
      p.scatter_tint_rgb = mix_rgb({0.96f, 0.92f, 0.78f}, {0.98f, 0.97f, 0.92f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::Bile: {
      p.ior = mix_f(1.352f, 1.368f, m);
      p.roughness = mix_f(0.018f, 0.036f, m);
      p.sigma_a_rgb = mix_rgb({35.0f, 85.0f, 480.0f}, {420.0f, 260.0f, 1200.0f}, m);
      p.sigma_s_rgb = mix_rgb({18.0f, 22.0f, 28.0f}, {90.0f, 110.0f, 85.0f}, m);
      p.g_hg = 0.60f;
      p.turbidity_01 = mix_f(0.22f, 0.68f, m);
      p.meniscus_wet_darkening_01 = 0.24f;
      p.film_thickness_mm = 0.30f;
      p.scatter_tint_rgb = mix_rgb({0.84f, 0.62f, 0.10f}, {0.22f, 0.34f, 0.08f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::GastricJuice: {
      p.ior = mix_f(1.340f, 1.352f, m);
      p.roughness = mix_f(0.014f, 0.038f, m);
      p.sigma_a_rgb = mix_rgb({4.0f, 7.0f, 18.0f}, {65.0f, 58.0f, 260.0f}, m);
      p.sigma_s_rgb = mix_rgb({12.0f, 15.0f, 20.0f}, {160.0f, 185.0f, 160.0f}, m);
      p.g_hg = mix_f(0.50f, 0.66f, m);
      p.turbidity_01 = mix_f(0.08f, 0.56f, m);
      p.meniscus_wet_darkening_01 = 0.23f;
      p.film_thickness_mm = 0.28f;
      p.scatter_tint_rgb = mix_rgb({0.92f, 0.93f, 0.85f}, {0.66f, 0.68f, 0.26f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::Sebum: {
      p.ior = 1.410f;
      p.roughness = mix_f(0.055f, 0.110f, m);
      p.sigma_a_rgb = mix_rgb({12.0f, 22.0f, 55.0f}, {30.0f, 56.0f, 135.0f}, m);
      p.sigma_s_rgb = mix_rgb({45.0f, 55.0f, 70.0f}, {120.0f, 140.0f, 170.0f}, m);
      p.g_hg = 0.62f;
      p.turbidity_01 = mix_f(0.16f, 0.36f, m);
      p.meniscus_wet_darkening_01 = 0.18f;
      p.film_thickness_mm = 0.06f;
      p.scatter_tint_rgb = {0.92f, 0.85f, 0.68f};
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::GiContent: {
      // 0.0: watery pale-brown Bristol 7 diarrhea -> 1.0: dense dark-brown Bristol 1-4 slurry
      p.ior = mix_f(1.358f, 1.412f, m);
      p.roughness = mix_f(0.045f, 0.185f, m);
      p.sigma_a_rgb = mix_rgb({260.0f, 420.0f, 880.0f}, {2200.0f, 3400.0f, 6200.0f}, m);
      p.sigma_s_rgb = mix_rgb({320.0f, 240.0f, 140.0f}, {480.0f, 290.0f, 140.0f}, m);
      p.g_hg = mix_f(0.55f, 0.40f, m);
      p.turbidity_01 = mix_f(0.65f, 0.98f, m);
      p.meniscus_wet_darkening_01 = 0.22f;
      p.film_thickness_mm = mix_f(0.60f, 1.80f, m);
      p.scatter_tint_rgb = mix_rgb({0.48f, 0.34f, 0.16f}, {0.18f, 0.10f, 0.04f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case BioFluidOpticalKind::CervicalMucus: {
      // 0.0: crystal-clear opalescent egg-white hydrogel (IOR 1.348) -> 1.0: creamy-white luteal mucin
      p.ior = mix_f(1.348f, 1.354f, m);
      p.roughness = mix_f(0.011f, 0.036f, m);
      p.sigma_a_rgb = mix_rgb({0.95f, 1.05f, 1.65f}, {7.5f, 9.5f, 17.0f}, m);
      p.sigma_s_rgb = mix_rgb({11.0f, 13.5f, 18.0f}, {520.0f, 580.0f, 660.0f}, m);
      p.g_hg = 0.72f;
      p.turbidity_01 = mix_f(0.04f, 0.64f, m);
      p.meniscus_wet_darkening_01 = 0.18f;
      p.film_thickness_mm = 0.38f;
      p.scatter_tint_rgb = {0.98f, 0.985f, 0.995f};
      p.clearcoat_boost_01 = 0.99f;
      return p;
    }

    case BioFluidOpticalKind::VestibularLubrication: {
      // Crystal-clear silky refractive hydrogel (IOR 1.342, roughness 0.012) + crisp dielectric caustics
      p.ior = mix_f(1.342f, 1.345f, m);
      p.roughness = mix_f(0.012f, 0.016f, m);
      p.sigma_a_rgb = mix_rgb({0.65f, 0.75f, 1.15f}, {1.5f, 1.7f, 2.6f}, m);
      p.sigma_s_rgb = mix_rgb({4.2f, 5.4f, 7.6f}, {20.0f, 24.0f, 32.0f}, m);
      p.g_hg = 0.66f;
      p.turbidity_01 = mix_f(0.015f, 0.075f, m);
      p.meniscus_wet_darkening_01 = 0.18f;
      p.film_thickness_mm = 0.22f;
      p.scatter_tint_rgb = {0.985f, 0.99f, 1.00f};
      p.clearcoat_boost_01 = 0.99f;
      return p;
    }

    case BioFluidOpticalKind::PreEjaculate: {
      // Crystal-clear silky bulbourethral mucoid secretion
      p.ior = mix_f(1.344f, 1.346f, m);
      p.roughness = mix_f(0.013f, 0.018f, m);
      p.sigma_a_rgb = mix_rgb({0.9f, 1.0f, 1.6f}, {1.8f, 2.1f, 3.2f}, m);
      p.sigma_s_rgb = mix_rgb({8.0f, 9.5f, 13.0f}, {26.0f, 31.0f, 40.0f}, m);
      p.g_hg = 0.65f;
      p.turbidity_01 = mix_f(0.03f, 0.09f, m);
      p.meniscus_wet_darkening_01 = 0.23f;
      p.film_thickness_mm = 0.25f;
      p.scatter_tint_rgb = {0.98f, 0.98f, 0.99f};
      p.clearcoat_boost_01 = 0.97f;
      return p;
    }

    case BioFluidOpticalKind::SeminalFluid: {
      // Opalescent pearl-white translucent Mie scattering (g = 0.72)
      p.ior = mix_f(1.362f, 1.354f, m);
      p.roughness = mix_f(0.026f, 0.018f, m);
      p.sigma_a_rgb = mix_rgb({4.5f, 5.2f, 8.5f}, {2.8f, 3.4f, 5.6f}, m);
      p.sigma_s_rgb = mix_rgb({680.0f, 740.0f, 860.0f}, {260.0f, 295.0f, 355.0f}, m);
      p.g_hg = 0.72f;
      p.turbidity_01 = mix_f(0.68f, 0.38f, m);
      p.meniscus_wet_darkening_01 = 0.20f;
      p.film_thickness_mm = 0.50f;
      p.scatter_tint_rgb = mix_rgb({0.96f, 0.96f, 0.95f}, {0.95f, 0.96f, 0.97f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }

    case BioFluidOpticalKind::MenstrualFluid: {
      // Deep crimson-burgundy viscous blood + endometrial mucin
      p.ior = 1.392f;
      p.roughness = mix_f(0.026f, 0.038f, m);
      p.sigma_a_rgb = mix_rgb({2400.0f, 7200.0f, 9400.0f}, {820.0f, 7800.0f, 10200.0f}, m);
      p.sigma_s_rgb = mix_rgb({460.0f, 560.0f, 680.0f}, {680.0f, 740.0f, 860.0f}, m);
      p.g_hg = 0.88f;
      p.turbidity_01 = 0.95f;
      p.meniscus_wet_darkening_01 = 0.27f;
      p.film_thickness_mm = 0.45f;
      p.scatter_tint_rgb = mix_rgb({0.24f, 0.022f, 0.032f}, {0.58f, 0.020f, 0.022f}, m);
      p.clearcoat_boost_01 = 0.96f;
      return p;
    }
#endif
  }

  return p;
}

const char* biofluid_optical_kind_name(BioFluidOpticalKind kind) noexcept {
  switch (kind) {
    case BioFluidOpticalKind::Water: return "water";
    case BioFluidOpticalKind::Tears: return "tears";
    case BioFluidOpticalKind::Sweat: return "sweat";
    case BioFluidOpticalKind::Urine: return "urine";
    case BioFluidOpticalKind::Csf: return "csf";
    case BioFluidOpticalKind::SynovialFluid: return "synovial_fluid";
    case BioFluidOpticalKind::SerousFluid: return "serous_fluid";
    case BioFluidOpticalKind::Saliva: return "saliva";
    case BioFluidOpticalKind::NasalMucus: return "nasal_mucus";
    case BioFluidOpticalKind::BronchialMucus: return "bronchial_mucus";
    case BioFluidOpticalKind::Blood: return "blood";
    case BioFluidOpticalKind::Plasma: return "plasma";
    case BioFluidOpticalKind::LymphChyle: return "lymph_chyle";
    case BioFluidOpticalKind::Bile: return "bile";
    case BioFluidOpticalKind::GastricJuice: return "gastric_juice";
    case BioFluidOpticalKind::Sebum: return "sebum";
    case BioFluidOpticalKind::GiContent: return "gi_content";
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case BioFluidOpticalKind::CervicalMucus: return "cervical_mucus";
    case BioFluidOpticalKind::VestibularLubrication: return "vestibular_lubrication";
    case BioFluidOpticalKind::PreEjaculate: return "pre_ejaculate";
    case BioFluidOpticalKind::SeminalFluid: return "seminal_fluid";
    case BioFluidOpticalKind::MenstrualFluid: return "menstrual_fluid";
#endif
  }
  return "unknown_biofluid";
}

size_t biofluid_optical_kind_list(const BioFluidOpticalKind*& out_kinds) noexcept {
  out_kinds = kAllKinds;
  return sizeof(kAllKinds) / sizeof(kAllKinds[0]);
}

float evaluate_biofluid_fresnel_interface(
    float cos_theta_i,
    float eta_i,
    float eta_t) noexcept {
  const float ei = std::max(1.0f, sanitize_finite(eta_i, 1.0f));
  const float et = std::max(1.0f, sanitize_finite(eta_t, 1.0f));
  if (std::fabs(et - ei) < 1e-6f) {
    return 0.0f;
  }
  const float ci = clamp01(cos_theta_i);
  const float sin2_i = std::max(0.0f, 1.0f - ci * ci);
  const float ratio = ei / et;
  const float sin2_t = ratio * ratio * sin2_i;
  if (sin2_t >= 1.0f) {
    return 1.0f;
  }
  const float ct = std::sqrt(std::max(0.0f, 1.0f - sin2_t));
  const float rs_den = std::max(1e-7f, ei * ci + et * ct);
  const float rp_den = std::max(1e-7f, et * ci + ei * ct);
  const float rs = (ei * ci - et * ct) / rs_den;
  const float rp = (et * ci - ei * ct) / rp_den;
  return std::clamp(0.5f * (rs * rs + rp * rp), 0.0f, 1.0f);
}

float evaluate_biofluid_fresnel(float cos_theta_i, float ior) noexcept {
  return evaluate_biofluid_fresnel_interface(cos_theta_i, 1.0f, ior);
}

std::array<float, 3> evaluate_beer_lambert_transmittance(
    const BioFluidOpticalParams& p,
    float path_length_m) noexcept {
  const float d = std::max(0.0f, sanitize_finite(path_length_m, 0.0f));
  const auto sa = sanitize_nonneg_rgb(p.sigma_a_rgb);
  const auto ss = sanitize_nonneg_rgb(p.sigma_s_rgb);
  std::array<float, 3> out{1.0f, 1.0f, 1.0f};
  for (size_t c = 0u; c < 3u; ++c) {
    const float tau = std::min(80.0f, (sa[c] + ss[c]) * d);
    out[c] = (tau >= 80.0f) ? 0.0f : std::exp(-tau);
  }
  return out;
}

float evaluate_henyey_greenstein_phase(float cos_theta, float g) noexcept {
  const float gc = std::clamp(sanitize_finite(g, 0.0f), -0.95f, 0.95f);
  const float ct = std::clamp(sanitize_finite(cos_theta, 0.0f), -1.0f, 1.0f);
  const float denom = std::max(1e-4f, 1.0f + gc * gc - 2.0f * gc * ct);
  return kInvFourPi * (1.0f - gc * gc) / (denom * std::sqrt(denom));
}

BioFluidSurfaceEval evaluate_biofluid_surface_bsdf(
    const BioFluidOpticalParams& params,
    const BioFluidBsdfInput& in) noexcept {
  BioFluidSurfaceEval out{};

  const std::array<float, 3> kUp{0.0f, 1.0f, 0.0f};
  const auto n = norm3_arr(in.normal, kUp);
  const auto v = norm3_arr(in.view_dir, n);
  const auto l = norm3_arr(in.light_dir, n);

  const float ndv = clamp01(dot3_arr(n, v));
  const float ndl = clamp01(dot3_arr(n, l));
  const std::array<float, 3> h_sum{v[0] + l[0], v[1] + l[1], v[2] + l[2]};
  const auto h = norm3_arr(h_sum, n);
  const float ndh = clamp01(dot3_arr(n, h));
  const float vdh = clamp01(dot3_arr(v, h));

  const float ior_safe = std::max(1.0f, sanitize_finite(params.ior, 1.333f));
  const float rough_safe = std::clamp(sanitize_finite(params.roughness, 0.012f), 0.005f, 0.50f);
  const float alpha = std::max(0.005f, rough_safe * rough_safe);

  const float f_view = evaluate_biofluid_fresnel(ndv, ior_safe);
  const float f_micro = evaluate_biofluid_fresnel(vdh, ior_safe);
  out.fresnel_r = f_view;

  if (ndv > 1e-5f && ndl > 1e-5f) {
    out.ggx_brdf_scalar = ggx_ndf(ndh, alpha) * smith_ggx_vis(ndv, ndl, alpha) * f_micro;
  }

  const float inv_ior = 1.0f / ior_safe;
  const float sin2_t = inv_ior * inv_ior * std::max(0.0f, 1.0f - ndv * ndv);
  const float cos_t = std::sqrt(std::max(0.01f, 1.0f - std::min(0.99f, sin2_t)));
  const float d = (std::isfinite(in.path_length_m) && in.path_length_m >= 0.0f)
                      ? in.path_length_m
                      : (std::max(0.0f, sanitize_finite(params.film_thickness_mm, 0.15f)) * 1e-3f / cos_t);

  const auto sa = sanitize_nonneg_rgb(params.sigma_a_rgb);
  const auto ss = sanitize_nonneg_rgb(params.sigma_s_rgb);
  const auto bl_trans = evaluate_beer_lambert_transmittance(params, d);

  const float cos_scatter = std::clamp(-(v[0] * l[0] + v[1] * l[1] + v[2] * l[2]), -1.0f, 1.0f);
  const float g_safe = std::clamp(sanitize_finite(params.g_hg, 0.0f), -0.95f, 0.95f);
  out.hg_phase = evaluate_henyey_greenstein_phase(cos_scatter, g_safe);

  const float four_pi_hg = 4.0f * kPi * out.hg_phase;
  const float hg_norm = four_pi_hg / (1.0f + four_pi_hg);
  const float diffuse_ang = 0.25f + 0.75f * ndl;
  const float one_minus_g = 1.0f - std::fabs(g_safe);
  const float refract_entry = 1.0f - f_view;

  const auto env_rad = sanitize_nonneg_rgb(in.env_reflect_radiance);
  const auto bg_rad = sanitize_nonneg_rgb(in.background_radiance);
  const auto light_rad = sanitize_nonneg_rgb(in.light_radiance);

  for (size_t c = 0u; c < 3u; ++c) {
    const float st = sa[c] + ss[c];
    const float omega = (st > 1e-8f) ? std::clamp(ss[c] / st, 0.0f, 1.0f) : 0.0f;
    const float tau_s_red = std::min(80.0f, ss[c] * d * one_minus_g);
    const float w_ms = 1.0f - ((tau_s_red >= 80.0f) ? 0.0f : std::exp(-tau_s_red));
    const float phase_w = mix_f(hg_norm, diffuse_ang, w_ms);
    const float tint_c = clamp01(params.scatter_tint_rgb[c]);

    const float t_ballistic = refract_entry * bl_trans[c];
    const float s_max = refract_entry * (1.0f - bl_trans[c]) * omega;
    const float s_eff = s_max * phase_w * tint_c;

    out.specular_reflectance[c] = f_view * env_rad[c];
    out.direct_specular_rgb[c] = out.ggx_brdf_scalar * ndl * light_rad[c];
    out.transmitted_rgb[c] = t_ballistic * bg_rad[c];
    out.mie_scatter_rgb[c] = s_eff * light_rad[c];
    out.total_radiance[c] =
        out.specular_reflectance[c] + out.transmitted_rgb[c] + out.mie_scatter_rgb[c];
    out.total_energy_rgb[c] = f_view + t_ballistic + s_eff;
  }

  return out;
}

WetSkinMaterialState apply_wet_film_to_skin_material(
    const WetSkinMaterialState& dry_skin,
    const BioFluidOpticalParams& fluid,
    float coverage_01,
    float film_thickness_mm,
    float skin_porosity_01) noexcept {
  WetSkinMaterialState out = dry_skin;
  const float cov = clamp01(coverage_01);
  if (cov <= 1e-6f) {
    return out;
  }

  const float por = clamp01(skin_porosity_01);
  const float fluid_thick_mm = std::max(0.0f, sanitize_finite(fluid.film_thickness_mm, 0.15f));
  const float ref_thick_mm = std::max(0.04f, fluid_thick_mm);
  const float thick_mm = (std::isfinite(film_thickness_mm) && film_thickness_mm >= 0.0f)
                             ? film_thickness_mm
                             : fluid_thick_mm;
  const float film_ratio = clamp01(thick_mm / ref_thick_mm);

  // Lekner-Dorf porous internal-reflection darkening bounded in [0.72..0.88] at full film.
  const float dark_depth = clamp01(sanitize_finite(fluid.meniscus_wet_darkening_01, 0.22f) *
                                   (0.55f + 0.45f * por));
  const float dark_target = std::clamp(1.0f - dark_depth, 0.72f, 0.88f);
  const float dark_scale = mix_f(1.0f, dark_target, film_ratio);

  // Two-pass oblique Beer-Lambert attenuation + Mie coating scatter for colored/turbid fluids.
  const float round_trip_m = thick_mm * 1e-3f * 2.30f;
  const auto sa = sanitize_nonneg_rgb(fluid.sigma_a_rgb);
  const auto ss = sanitize_nonneg_rgb(fluid.sigma_s_rgb);
  const auto t_rt = evaluate_beer_lambert_transmittance(fluid, round_trip_m);

  for (size_t c = 0u; c < 3u; ++c) {
    const float dry_c = clamp01(dry_skin.albedo_linear[c]);
    const float st = sa[c] + ss[c];
    const float omega = (st > 1e-8f) ? std::clamp(ss[c] / st, 0.0f, 1.0f) : 0.0f;
    const float tint_c = clamp01(fluid.scatter_tint_rgb[c]);

    const float skin_under = dry_c * dark_scale;
    const float film_scatter = (1.0f - t_rt[c]) * omega * tint_c;
    const float coated = skin_under * t_rt[c] + film_scatter;
    out.albedo_linear[c] = clamp01(mix_f(dry_c, coated, cov));
  }

  const float dry_rough = std::clamp(sanitize_finite(dry_skin.roughness, 0.42f), 0.005f, 1.0f);
  const float fluid_rough = std::clamp(sanitize_finite(fluid.roughness, 0.012f), 0.005f, 0.50f);
  out.roughness = std::clamp(mix_f(dry_rough, fluid_rough, cov), 0.005f, 1.0f);

  const float dry_coat = clamp01(dry_skin.clearcoat_weight);
  const float coat_target = std::max(0.96f, clamp01(fluid.clearcoat_boost_01));
  out.clearcoat_weight = clamp01(std::max(dry_coat, cov * coat_target));

  const float dry_coat_rough =
      std::clamp(sanitize_finite(dry_skin.clearcoat_roughness, 0.24f), 0.005f, 1.0f);
  out.clearcoat_roughness = std::clamp(mix_f(dry_coat_rough, fluid_rough, cov), 0.005f, 1.0f);

  const float dry_ior = std::max(1.0f, sanitize_finite(dry_skin.ior, 1.40f));
  const float fluid_ior = std::max(1.0f, sanitize_finite(fluid.ior, 1.333f));
  out.ior = mix_f(dry_ior, fluid_ior, cov);

  const float avg_t = (t_rt[0] + t_rt[1] + t_rt[2]) * (1.0f / 3.0f);
  const float dry_sss = clamp01(dry_skin.subsurface_weight);
  out.subsurface_weight = clamp01(dry_sss * (1.0f - cov * (1.0f - avg_t)));

  return out;
}

const char* biofluid_glsl_eval_snippet() noexcept {
  return kBioFluidGlslSnippet;
}

}  // namespace bs::render
