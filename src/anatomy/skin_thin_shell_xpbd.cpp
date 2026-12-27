// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skin_thin_shell_xpbd.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline int64_t seam_key(const V3& p) noexcept {
  const int64_t ix = static_cast<int64_t>(std::llround(p.x * 4000.0f)) + 100000;
  const int64_t iy = static_cast<int64_t>(std::llround(p.y * 4000.0f)) + 100000;
  const int64_t iz = static_cast<int64_t>(std::llround(p.z * 4000.0f)) + 100000;
  return ((ix & 0x1FFFFFLL) << 42) | ((iy & 0x1FFFFFLL) << 21) | (iz & 0x1FFFFFLL);
}

inline int64_t grid_cell_key(int ix, int iy, int iz) noexcept {
  const int64_t kx = static_cast<int64_t>(ix + 100000);
  const int64_t ky = static_cast<int64_t>(iy + 100000);
  const int64_t kz = static_cast<int64_t>(iz + 100000);
  return ((kx & 0x1FFFFFLL) << 42) | ((ky & 0x1FFFFFLL) << 21) | (kz & 0x1FFFFFLL);
}

inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
  const uint32_t lo = std::min(a, b);
  const uint32_t hi = std::max(a, b);
  return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

/// Deterministic smooth spatial asymmetry field breaking unnatural L/R mirror symmetry in aged bodies.
float eval_asym_wave(const V3& pn, uint32_t seed) noexcept {
  const float ph1 = static_cast<float>(seed & 0xFFu) * 0.0245f;
  const float ph2 = static_cast<float>((seed >> 8u) & 0xFFu) * 0.0245f;
  const float a = std::sin(pn.x * 7.3f + pn.y * 11.4f + pn.z * 5.9f + ph1);
  const float b = std::cos(pn.x * 13.7f - pn.y * 19.2f + pn.z * 9.1f + ph2);
  return 0.62f * a + 0.38f * b;  // [-1..+1]
}

struct CutaneousCompartment {
  float pin_stiffness = 0.70f;  // [0.05..0.98]: high = retaining ligament / periosteum; low = free draping pocket
  float excess_area = 0.0f;     // [0..0.24]: redundant cutaneous surface rest-length expansion factor
  float grav_weight = 0.40f;    // [0..1.35]: local gravitational load weight
  float bend_softness = 0.50f;  // [0..1]: thin parchment zones buckle sharper than thick dorsal dermis
};

/// Peer-reviewed anatomical cutaneous retaining-ligament & gravitational draping compartment map.
CutaneousCompartment eval_cutaneous_compartment(
    const V3& p,
    const V3& n,
    float st_scale,
    bool is_male,
    float elast_01,
    float asym_str,
    uint32_t asym_seed) noexcept {
  CutaneousCompartment out{};
  const float inv_s = 1.0f / std::max(0.55f, st_scale);
  const float xn = p.x * inv_s;
  const float yn = p.y * inv_s;
  const float zn = p.z * inv_s;
  const float axn = std::fabs(xn);
  const float sgn_x = (xn >= 0.0f) ? 1.0f : -1.0f;
  const float asym = eval_asym_wave({xn, yn, zn}, asym_seed) * asym_str;

  // Non-mirror unilateral bias: Left (+X) breast & shoulder naturally sit slightly lower/asymmetric in 80-95y!
  const float left_bias = (sgn_x > 0.0f) ? (1.0f + 0.12f * asym_str) : (1.0f - 0.09f * asym_str);

  // 1. High-stiffness anatomical retaining-ligament & bony-periosteal anchor zones (skin stays pinned!)
  float pin = 0.24f;
  // Neck, wrist & ankle cuffs MUST remain locked so skin shells match HeadFace/Hands/Feet seamlessly!
  const float neck_cuff = smoothstep01(1.445f, 1.505f, yn);
  const float ankle_cuff = 1.0f - smoothstep01(0.095f, 0.165f, yn);
  const float wrist_cuff = smoothstep01(0.22f, 0.28f, axn) * (1.0f - smoothstep01(0.79f, 0.87f, yn)) * smoothstep01(0.60f, 0.72f, yn);
  pin = std::max(pin, std::max({neck_cuff, ankle_cuff, wrist_cuff}) * 0.98f);

  // Clavicular periosteum & sternal midline retaining fascia
  const float clav_y = 1.408f + 0.012f * sgn_x * asym_str * 0.008f;
  const float clav_pin = std::exp(-std::pow((yn - clav_y) / 0.020f, 2.0f)) * smoothstep01(0.01f, 0.06f, zn) *
                         (1.0f - smoothstep01(0.15f, 0.20f, axn));
  const float stern_pin = std::exp(-std::pow(axn / 0.022f, 2.0f)) * smoothstep01(1.16f, 1.24f, yn) *
                          (1.0f - smoothstep01(1.40f, 1.45f, yn)) * smoothstep01(0.02f, 0.07f, zn);
  pin = std::max(pin, std::max(clav_pin * 0.88f, stern_pin * 0.84f));

  // Inframammary crease ligament (IMF — sharp fibrous dermis-to-pectoral-fascia anchor creating true overhang!)
  const float imf_y = (is_male ? 1.215f : (1.132f - 0.009f * sgn_x * asym_str));
  const float imf_pin = std::exp(-std::pow((yn - imf_y) / 0.014f, 2.0f)) * smoothstep01(0.028f, 0.060f, axn) *
                        (1.0f - smoothstep01(0.145f, 0.185f, axn)) * smoothstep01(0.025f, 0.075f, zn);
  pin = std::max(pin, imf_pin * (is_male ? 0.62f : 0.90f));

  // Iliac crest / ASIS & Scarpa's inguinal retaining crease + linea alba midline
  const float asis_pin = std::exp(-std::pow((yn - 0.946f) / 0.020f, 2.0f)) * smoothstep01(0.105f, 0.145f, axn);
  const float ing_y = 0.835f + 0.55f * std::max(0.0f, axn - 0.035f);
  const float ing_pin = std::exp(-std::pow((yn - ing_y) / 0.016f, 2.0f)) * smoothstep01(0.02f, 0.07f, zn) *
                        (1.0f - smoothstep01(0.125f, 0.165f, axn));
  const float spine_pin = std::exp(-std::pow(axn / 0.018f, 2.0f)) * smoothstep01(0.96f, 1.04f, yn) *
                          (1.0f - smoothstep01(1.42f, 1.48f, yn)) * smoothstep01(-0.02f, -0.06f, zn);
  const float pat_pin = std::exp(-std::pow((yn - 0.472f) / 0.022f, 2.0f)) * smoothstep01(0.015f, 0.065f, zn) *
                        smoothstep01(0.035f, 0.085f, axn) * (1.0f - smoothstep01(0.145f, 0.185f, axn));
  const float shin_pin = smoothstep01(0.12f, 0.18f, yn) * (1.0f - smoothstep01(0.41f, 0.46f, yn)) *
                         smoothstep01(0.45f, 0.88f, n.z);
  pin = std::max(pin, std::max({asis_pin * 0.78f, ing_pin * 0.82f, spine_pin * 0.86f, pat_pin * 0.90f, shin_pin * 0.82f}));

  // 2. Gravitational mobile draping compartments & redundant surface area expansion (`excess_area`)
  float excess = 0.0f;
  float grav = 0.35f;
  float bend_soft = 0.45f;

  // 2A. Female Mammary Envelope (Cooper's ligament laxity -> Regnault Grade IV pendulous stalk & bulb overhang!)
  if (!is_male && yn > imf_y + 0.005f && yn < 1.36f && zn > 0.020f && axn > 0.022f && axn < 0.178f) {
    const float w_m = smoothstep01(imf_y + 0.005f, imf_y + 0.036f, yn) *
                      (1.0f - smoothstep01(1.29f, 1.36f, yn)) *
                      smoothstep01(0.022f, 0.050f, axn) * (1.0f - smoothstep01(0.145f, 0.178f, axn)) *
                      smoothstep01(0.020f, 0.068f, zn);
    if (w_m > 0.01f) {
      pin = std::min(pin, 0.03f + 0.14f * (1.0f - w_m));
      excess = std::max(excess, 0.340f * w_m * left_bias);
      grav = std::max(grav, 2.15f * w_m * left_bias);
      bend_soft = std::max(bend_soft, 0.98f * w_m);
    }
  }

  // 2B. Medial & Posterior Upper-Arm Sarcopenic Longitudinal Sheet Drape ("Batwing" & vertical sleeve pleats!)
  if (axn > 0.170f && yn > 0.96f && yn < 1.33f && (n.z < 0.15f || std::fabs(n.x) > 0.30f)) {
    const float w_tr = smoothstep01(0.96f, 1.05f, yn) * (1.0f - smoothstep01(1.24f, 1.33f, yn)) *
                       smoothstep01(-0.15f, 0.55f, -n.z * 0.75f + std::fabs(n.x) * 0.45f) *
                       smoothstep01(0.170f, 0.210f, axn);
    if (w_tr > 0.01f) {
      pin = std::min(pin, 0.05f + 0.18f * (1.0f - w_tr));
      excess = std::max(excess, 0.255f * w_tr * (1.0f + 0.14f * asym));
      grav = std::max(grav, 1.65f * w_tr);
      bend_soft = std::max(bend_soft, 0.95f * w_tr);
    }
  }

  // 2C. Posterior Subscapular / Axillary Flank Wing Folds (asymmetric oblique cascades!)
  if (yn > 1.04f && yn < 1.31f && axn > 0.058f && axn < 0.190f && zn < -0.015f) {
    const float w_sc = smoothstep01(1.04f, 1.11f, yn) * (1.0f - smoothstep01(1.24f, 1.31f, yn)) *
                       smoothstep01(0.058f, 0.100f, axn) * (1.0f - smoothstep01(0.158f, 0.190f, axn)) *
                       smoothstep01(-0.015f, -0.060f, zn);
    if (w_sc > 0.01f) {
      pin = std::min(pin, 0.09f + 0.18f * (1.0f - w_sc));
      excess = std::max(excess, 0.195f * w_sc * (1.0f + 0.18f * asym));
      grav = std::max(grav, 1.24f * w_sc);
      bend_soft = std::max(bend_soft, 0.90f * w_sc);
    }
  }

  // 2D. Lower Abdominal & Suprapubic Apron (piles up above anchored inguinal crease!)
  if (yn > 0.845f && yn < 1.14f && axn < 0.170f && zn > 0.020f) {
    const float w_ab = smoothstep01(0.845f, 0.905f, yn) * (1.0f - smoothstep01(1.07f, 1.14f, yn)) *
                       (1.0f - smoothstep01(0.115f, 0.170f, axn)) * smoothstep01(0.020f, 0.070f, zn);
    if (w_ab > 0.01f) {
      pin = std::min(pin, 0.08f + 0.18f * (1.0f - w_ab));
      excess = std::max(excess, 0.205f * w_ab * (1.0f + 0.16f * asym));
      grav = std::max(grav, 1.35f * w_ab);
      bend_soft = std::max(bend_soft, 0.94f * w_ab);
    }
  }

  // 2E. Gluteal & Infragluteal Descent + Medial Thigh Curtain
  if (yn > 0.56f && yn < 0.96f && axn < 0.185f) {
    const float w_gl = smoothstep01(0.73f, 0.81f, yn) * (1.0f - smoothstep01(0.90f, 0.96f, yn)) *
                       smoothstep01(-0.025f, -0.075f, zn);
    const float w_mt = smoothstep01(0.56f, 0.63f, yn) * (1.0f - smoothstep01(0.74f, 0.81f, yn)) *
                       (1.0f - smoothstep01(0.045f, 0.105f, axn));
    const float w_low = std::max(w_gl, w_mt);
    if (w_low > 0.01f) {
      pin = std::min(pin, 0.09f + 0.20f * (1.0f - w_low));
      excess = std::max(excess, 0.185f * w_low * (1.0f + 0.14f * asym));
      grav = std::max(grav, 1.30f * w_low);
      bend_soft = std::max(bend_soft, 0.90f * w_low);
    }
  }

  // 2F. Suprapatellar Overhang (redundant anterior thigh skin piling directly above anchored patellar retinaculum!)
  if (yn > 0.488f && yn < 0.620f && zn > 0.010f && axn > 0.028f && axn < 0.178f) {
    const float w_kp = smoothstep01(0.488f, 0.520f, yn) * (1.0f - smoothstep01(0.580f, 0.620f, yn)) *
                       smoothstep01(0.010f, 0.052f, zn);
    if (w_kp > 0.01f) {
      pin = std::min(pin, 0.09f + 0.20f * (1.0f - w_kp));
      excess = std::max(excess, 0.175f * w_kp * (1.0f + 0.16f * asym));
      grav = std::max(grav, 1.24f * w_kp);
      bend_soft = std::max(bend_soft, 0.95f * w_kp);
    }
  }

  // 2G. Phase G6 Anterior Supraclavicular & Upper-Chest Décolletage Crepe Drapery (below clavicular periosteum pin!)
  if (yn > 1.32f && yn < 1.40f && zn > 0.020f && axn > 0.018f && axn < 0.145f) {
    const float w_dc = smoothstep01(1.32f, 1.35f, yn) * (1.0f - smoothstep01(1.385f, 1.40f, yn)) *
                       smoothstep01(0.020f, 0.055f, zn);
    if (w_dc > 0.01f) {
      pin = std::min(pin, 0.18f + 0.24f * (1.0f - w_dc));
      excess = std::max(excess, 0.095f * w_dc * (1.0f + 0.15f * asym));
      grav = std::max(grav, 0.78f * w_dc);
      bend_soft = std::max(bend_soft, 0.92f * w_dc);
    }
  }

  // Scale elastosis smoothly: young skin (`elast_01 == 0`) stays taut with zero excess area!
  out.pin_stiffness = clamp01(pin + (1.0f - elast_01) * (0.94f - pin));
  out.excess_area = excess * elast_01;
  out.grav_weight = grav * elast_01;
  out.bend_softness = clamp01(bend_soft * elast_01);
  return out;
}

struct EdgeConstraint {
  uint32_t i = 0u;
  uint32_t j = 0u;
  float rest_len = 0.0f;
};

struct HingeConstraint {
  uint32_t a = 0u;  // Shared edge vertex 0
  uint32_t b = 0u;  // Shared edge vertex 1
  uint32_t c = 0u;  // Opposite vertex tri 0
  uint32_t d = 0u;  // Opposite vertex tri 1
  float rest_dihedral = 0.0f;
  float bend_compliance = 0.01f;
};

float compute_dihedral_angle(const V3& pa, const V3& pb, const V3& pc, const V3& pd) noexcept {
  const V3 e = pb - pa;
  const float el = len3(e);
  if (el < 1e-7f) return 0.0f;
  const V3 n1 = cross3(pb - pa, pc - pa);
  const V3 n2 = cross3(pd - pa, pb - pa);
  const float l1 = len3(n1);
  const float l2 = len3(n2);
  if (l1 < 1e-10f || l2 < 1e-10f) return 0.0f;
  const V3 u1 = n1 * (1.0f / l1);
  const V3 u2 = n2 * (1.0f / l2);
  const float cos_t = std::clamp(dot3(u1, u2), -1.0f, 1.0f);
  const float sin_t = dot3(cross3(u1, u2), e * (1.0f / el));
  return std::atan2(sin_t, cos_t);  // [-pi..+pi], <0 concave crease, >0 convex ridge
}

void recompute_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u || m.indices.size() < 3u) return;
  std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t];
    const uint32_t i1 = m.indices[t + 1u];
    const uint32_t i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 p0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const V3 p1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const V3 p2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const V3 fn = cross3(p1 - p0, p2 - p0);
    acc[i0] = acc[i0] + fn;
    acc[i1] = acc[i1] + fn;
    acc[i2] = acc[i2] + fn;
  }
  m.normals.resize(nv * 3u);
  for (size_t i = 0u; i < nv; ++i) {
    const V3 nn = norm3(acc[i]);
    m.normals[i * 3u] = nn.x;
    m.normals[i * 3u + 1u] = nn.y;
    m.normals[i * 3u + 2u] = nn.z;
  }
}

/// Phase G7B Photo-Calibrated 90y Body/Limb 3D Geriatric Morphology Pass (strictly 0.00 mm for age <= 66y!).
/// Calibrated directly to clinical ~90y reference views:
///   - Torso/Limbs: flat bony upper chest, Regnault Grade IV pendulous breast stalk w/ 3D vertical tension pleats
///     & asymmetric lower bulb drop, stacked horizontal midline abdominal pleats + compressed umbilical slit,
///     longitudinal medial/posterior arm crepe folds, asymmetric knobby osteoarthritic knees + overhanging
///     suprapatellar skin pockets, and vertically flattened gluteal shelf.
void apply_geriatric_photo_calibrated_sculpt(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    float st_scale,
    bool is_male,
    float asym_str) {
  const float ger_90 = smoothstep01(68.0f, 92.0f, static_cast<float>(genome.age_years));
  if (ger_90 < 0.01f) return;

  // Torso & Limb Photo-Calibrated 90y Drapery Geometry (Regnault IV breast stalk + pleats, flat chest,
  // stacked midline abdominal accordion, longitudinal arm crepe folds, asymmetric knobby knees & flat glutes!)
  const float inv_s = 1.0f / std::max(0.55f, st_scale);
  for (auto& pt : skel.parts) {
    const bool is_tor = (pt.name == "Skin_IntegumentTorso");
    const bool is_lmb = (pt.name == "Skin_IntegumentLimbs");
    if ((!is_tor && !is_lmb) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    const bool has_n = (pt.normals.size() == nv * 3u);
    for (size_t i = 0u; i < nv; ++i) {
      V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const V3 n = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                         : V3{0.0f, 0.0f, 1.0f};
      const float xn = p.x * inv_s;
      const float yn = p.y * inv_s;
      const float zn = p.z * inv_s;
      const float axn = std::fabs(xn);
      const float sx = (xn >= 0.0f) ? 1.0f : -1.0f;
      // Preserve cuff rings (neck/wrists/ankles) 100% locked!
      const float cuff_guard = (1.0f - smoothstep01(1.44f, 1.49f, yn)) *
                               smoothstep01(0.10f, 0.16f, yn) *
                               (1.0f - smoothstep01(0.22f, 0.27f, axn) * (1.0f - smoothstep01(0.78f, 0.86f, yn)) * smoothstep01(0.60f, 0.72f, yn));
      if (cuff_guard < 0.02f) continue;

      V3 dp{0.0f, 0.0f, 0.0f};
      // Continuous 3D spatial fields (identical across Torso & Limbs -> 0.000 mm seam gap at axilla/hips!)
      // (a) Flat/concave bony upper chest & deep supraclavicular caves (`yn in [1.28..1.44]`)
      if (zn > 0.015f && yn > 1.26f && yn < 1.45f && axn < 0.175f) {
        const float up_ch = smoothstep01(1.26f, 1.32f, yn) * (1.0f - smoothstep01(1.40f, 1.45f, yn)) *
                            smoothstep01(0.015f, 0.055f, zn) * (1.0f - smoothstep01(0.135f, 0.175f, axn));
        dp.z -= 0.0105f * up_ch * ger_90 * st_scale;
      }
      // (b) Female Regnault Grade IV pendulous breast stalk w/ 3D vertical tension pleats + asymmetric dependent bulb!
      if (!is_male && zn > 0.025f && yn > 1.04f && yn < 1.34f && axn > 0.024f && axn < 0.175f) {
        const float b_env = smoothstep01(1.04f, 1.11f, yn) * (1.0f - smoothstep01(1.27f, 1.34f, yn)) *
                            smoothstep01(0.024f, 0.052f, axn) * (1.0f - smoothstep01(0.142f, 0.175f, axn)) *
                            smoothstep01(0.025f, 0.070f, zn);
        if (b_env > 0.01f) {
          const float left_ex = (sx > 0.0f) ? (1.0f + 0.18f * asym_str) : (1.0f - 0.10f * asym_str);
          const float stalk_w = smoothstep01(1.18f, 1.29f, yn);
          const float bulb_w = 1.0f - smoothstep01(1.13f, 1.23f, yn);
          // Empty upper stalk narrows laterally & folds into vertical radiating tension pleats
          const float v_pleat = std::sin((axn - 0.090f) * 265.0f + yn * 22.0f) * 0.0024f * stalk_w;
          dp.z += (-0.014f * stalk_w + 0.006f * bulb_w + v_pleat) * b_env * ger_90 * st_scale;
          dp.y -= (0.044f * (0.35f + 0.65f * bulb_w)) * b_env * left_ex * ger_90 * st_scale;
          dp.x += sx * (-0.006f * stalk_w + 0.009f * bulb_w * left_ex) * b_env * ger_90 * st_scale;
        }
      }
      // (c) Stacked horizontal midline abdominal accordion pleats & flattened/slit umbilical zone (`yn in [0.85..1.14]`)
      if (zn > 0.020f && yn > 0.85f && yn < 1.15f && axn < 0.145f) {
        const float ab_env = smoothstep01(0.85f, 0.91f, yn) * (1.0f - smoothstep01(1.09f, 1.15f, yn)) *
                             (1.0f - smoothstep01(0.095f, 0.145f, axn)) * smoothstep01(0.020f, 0.065f, zn);
        const float h_pleat = std::sin((yn - 0.90f) * 195.0f + 0.4f * std::sin(xn * 22.0f)) * 0.0026f;
        // Mild natural lower-abdominal asymmetry (breaks geometric cylinder!)
        const float lo_asym = std::exp(-std::pow((yn - 0.91f) / 0.045f, 2.0f)) * std::sin(xn * 26.0f + 0.8f) * 0.0038f * asym_str;
        dp.z += (h_pleat + lo_asym) * ab_env * ger_90 * st_scale;
      }
      // (d) Longitudinal vertical crepe sheet-folds draping along medial/posterior upper arms & forearms!
      if (axn > 0.175f && yn > 0.84f && yn < 1.32f) {
        const float arm_env = smoothstep01(0.84f, 0.92f, yn) * (1.0f - smoothstep01(1.24f, 1.32f, yn)) *
                              smoothstep01(0.175f, 0.215f, axn);
        const float v_sheet = std::sin(xn * 290.0f + zn * 240.0f) * 0.0022f;
        dp = dp + n * (v_sheet * arm_env * ger_90 * st_scale);
      }
      // (e) Asymmetric knobby osteoarthritic bony knees + thick overhanging suprapatellar skin pockets!
      if (yn > 0.43f && yn < 0.59f && axn > 0.025f && axn < 0.185f) {
        const float knee_asym = (sx > 0.0f) ? (1.0f + 0.16f * asym_str) : (1.0f - 0.10f * asym_str);
        const float pat_knob = std::exp(-std::pow((yn - 0.478f) / 0.028f, 2.0f)) * smoothstep01(0.015f, 0.060f, zn);
        const float med_ost = std::exp(-std::pow((yn - 0.482f) / 0.026f, 2.0f)) * smoothstep01(0.20f, 0.78f, -n.x * sx);
        const float sup_pouch = std::exp(-std::pow((yn - 0.525f) / 0.024f, 2.0f)) * smoothstep01(0.015f, 0.055f, zn);
        dp.z += (0.0036f * pat_knob + 0.0044f * sup_pouch) * knee_asym * ger_90 * st_scale;
        dp.y -= 0.0110f * sup_pouch * knee_asym * ger_90 * st_scale;
        dp.x -= sx * 0.0034f * med_ost * knee_asym * ger_90 * st_scale;
      }
      // (f) Vertically flattened gluteal profile w/ oblique inferior crescent crease (`yn in [0.74..0.94], zn < -0.025`)
      if (zn < -0.025f && yn > 0.74f && yn < 0.96f && axn < 0.18f) {
        const float gl_env = smoothstep01(0.75f, 0.83f, yn) * (1.0f - smoothstep01(0.90f, 0.96f, yn)) *
                             smoothstep01(-0.025f, -0.070f, zn);
        dp.z += 0.0115f * gl_env * ger_90 * st_scale;  // Pulls posterior gluteal dome forward (flattens!)
        const float ob_cr = std::sin((yn - 0.77f + 0.18f * axn) * 185.0f) * 0.0024f * (1.0f - smoothstep01(0.81f, 0.87f, yn));
        dp.z += ob_cr * gl_env * ger_90 * st_scale;
      }
      // (g) Phase G8 Dorsal thoracolumbar scoliotic S-curve spinous bead ridge + subtle right-thoracic rib hump!
      if (zn < -0.025f && yn > 0.96f && yn < 1.42f && axn < 0.155f) {
        const float bk_env = smoothstep01(0.96f, 1.03f, yn) * (1.0f - smoothstep01(1.36f, 1.42f, yn)) *
                             smoothstep01(-0.025f, -0.065f, zn);
        const float sc_x = 0.0095f * std::sin((yn - 1.04f) * (2.0f * kPi / 0.36f)) * asym_str;
        const float sp_bead = std::exp(-std::pow((xn - sc_x) / 0.011f, 2.0f)) *
                              (0.60f + 0.40f * std::pow(0.5f + 0.5f * std::sin(yn * 265.0f), 2.0f));
        const float parasp_h = std::exp(-std::pow((std::fabs(xn - sc_x) - 0.024f) / 0.012f, 2.0f));
        const float rib_hump = std::exp(-std::pow((xn + 0.065f) / 0.042f, 2.0f)) *
                               std::exp(-std::pow((yn - 1.24f) / 0.075f, 2.0f)) * asym_str;
        dp.z += (-0.0036f * sp_bead + 0.0022f * parasp_h - 0.0032f * rib_hump) * bk_env * ger_90 * st_scale;
      }
      // (h) Phase G8 Sharp posterior elbow olecranon point + taut Achilles tendon cord w/ bilateral Kager's hollows!
      if (zn < -0.015f && yn > 0.99f && yn < 1.09f && axn > 0.18f) {
        const float ol_w = std::exp(-std::pow((yn - 1.035f) / 0.022f, 2.0f)) * smoothstep01(0.18f, 0.24f, axn) *
                           smoothstep01(-0.015f, -0.048f, zn);
        dp.z -= 0.0038f * ol_w * ger_90 * st_scale;
      }
      if (zn < -0.012f && yn > 0.11f && yn < 0.27f && axn > 0.025f && axn < 0.165f) {
        const float ach_y = smoothstep01(0.11f, 0.145f, yn) * (1.0f - smoothstep01(0.22f, 0.27f, yn)) *
                            smoothstep01(-0.012f, -0.040f, zn);
        const float leg_cx = 0.088f;
        const float ach_c = std::exp(-std::pow((axn - leg_cx) / 0.0085f, 2.0f));
        const float kager = std::exp(-std::pow((std::fabs(axn - leg_cx) - 0.017f) / 0.0085f, 2.0f));
        dp.z += (-0.0026f * ach_c + 0.0024f * kager) * ach_y * ger_90 * st_scale;
      }

      p = p + dp * cuff_guard;
      if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
        pt.positions[i * 3u] = p.x;
        pt.positions[i * 3u + 1u] = p.y;
        pt.positions[i * 3u + 2u] = p.z;
      }
    }
    recompute_normals(pt);
  }
}

}  // namespace

void subdivide_skin_mesh_4x(ProceduralBoneMesh& mesh) {
  const size_t nv_orig = mesh.positions.size() / 3u;
  const size_t ni_orig = mesh.indices.size();
  if (nv_orig < 3u || ni_orig < 3u) return;

  const bool has_n = (mesh.normals.size() == nv_orig * 3u);
  const bool has_vm = (mesh.vertex_material.size() == nv_orig);
  const bool has_ao = (mesh.vertex_ao.size() == nv_orig);
  const bool has_j1 = (mesh.vertex_joint_id.size() == nv_orig);
  const bool has_j2 = (mesh.vertex_joint_id_b.size() == nv_orig);
  const bool has_jw = (mesh.vertex_joint_w_a.size() == nv_orig);
  const bool has_fb = (mesh.vertex_fiber_oct.size() == nv_orig * 2u);
  const bool has_uv = (mesh.vertex_uv.size() == nv_orig * 2u);

  std::unordered_map<uint64_t, uint32_t> mid_map;
  mid_map.reserve(ni_orig);

  auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
    const uint64_t k = edge_key(a, b);
    const auto it = mid_map.find(k);
    if (it != mid_map.end()) return it->second;

    const uint32_t nid = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.push_back(0.5f * (mesh.positions[a * 3u] + mesh.positions[b * 3u]));
    mesh.positions.push_back(0.5f * (mesh.positions[a * 3u + 1u] + mesh.positions[b * 3u + 1u]));
    mesh.positions.push_back(0.5f * (mesh.positions[a * 3u + 2u] + mesh.positions[b * 3u + 2u]));
    if (has_n) {
      const V3 nn = norm3({
          mesh.normals[a * 3u] + mesh.normals[b * 3u],
          mesh.normals[a * 3u + 1u] + mesh.normals[b * 3u + 1u],
          mesh.normals[a * 3u + 2u] + mesh.normals[b * 3u + 2u],
      });
      mesh.normals.push_back(nn.x);
      mesh.normals.push_back(nn.y);
      mesh.normals.push_back(nn.z);
    }
    if (has_vm) mesh.vertex_material.push_back(mesh.vertex_material[a]);
    if (has_ao) {
      const int ao_avg = (static_cast<int>(mesh.vertex_ao[a]) + static_cast<int>(mesh.vertex_ao[b])) / 2;
      mesh.vertex_ao.push_back(static_cast<uint8_t>(ao_avg));
    }
    if (has_j1) mesh.vertex_joint_id.push_back(mesh.vertex_joint_id[a]);
    if (has_j2) mesh.vertex_joint_id_b.push_back(mesh.vertex_joint_id_b[a]);
    if (has_jw) mesh.vertex_joint_w_a.push_back(0.5f * (mesh.vertex_joint_w_a[a] + mesh.vertex_joint_w_a[b]));
    if (has_fb) {
      const auto fa = decode_oct_fiber_i8(mesh.vertex_fiber_oct[a * 2u], mesh.vertex_fiber_oct[a * 2u + 1u]);
      const auto fb = decode_oct_fiber_i8(mesh.vertex_fiber_oct[b * 2u], mesh.vertex_fiber_oct[b * 2u + 1u]);
      const auto oct = encode_oct_fiber_i8(fa[0] + fb[0], fa[1] + fb[1], fa[2] + fb[2]);
      mesh.vertex_fiber_oct.push_back(oct[0]);
      mesh.vertex_fiber_oct.push_back(oct[1]);
    }
    if (has_uv) {
      mesh.vertex_uv.push_back(0.5f * (mesh.vertex_uv[a * 2u] + mesh.vertex_uv[b * 2u]));
      mesh.vertex_uv.push_back(0.5f * (mesh.vertex_uv[a * 2u + 1u] + mesh.vertex_uv[b * 2u + 1u]));
    }
    mid_map.emplace(k, nid);
    return nid;
  };

  std::vector<uint32_t> new_idx;
  new_idx.reserve(ni_orig * 4u);
  for (size_t t = 0u; t + 2u < ni_orig; t += 3u) {
    const uint32_t a = mesh.indices[t];
    const uint32_t b = mesh.indices[t + 1u];
    const uint32_t c = mesh.indices[t + 2u];
    if (a >= nv_orig || b >= nv_orig || c >= nv_orig) continue;
    const uint32_t mab = get_mid(a, b);
    const uint32_t mbc = get_mid(b, c);
    const uint32_t mca = get_mid(c, a);
    new_idx.push_back(a);   new_idx.push_back(mab); new_idx.push_back(mca);
    new_idx.push_back(mab); new_idx.push_back(b);   new_idx.push_back(mbc);
    new_idx.push_back(mca); new_idx.push_back(mbc); new_idx.push_back(c);
    new_idx.push_back(mab); new_idx.push_back(mbc); new_idx.push_back(mca);
  }
  mesh.indices.swap(new_idx);
}

SkinThinShellReport simulate_skin_thin_shell_xpbd(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SkinThinShellOptions& opt) {
  SkinThinShellReport rep{};
  if (!opt.enable_gravity_draping) return rep;

  // Combine chronological elastosis (60..92y) with genetic/ECM elastin degradation (e.g. cutis laxa / EDS)
  const float age_elast = smoothstep01(60.0f, 92.0f, static_cast<float>(genome.age_years));
  const float ecm_elast = clamp01(1.0f - static_cast<float>(genome.ecm.elastin_factor));
  const float elast_01 = clamp01(std::max(age_elast, ecm_elast * 0.85f));
  rep.effective_elastosis_01 = elast_01;
  if (elast_01 < 0.015f) {
    return rep;  // Zero overhead & 0.00 mm shift for healthy young/mid adults!
  }

  ProceduralBoneMesh* skin_tor = nullptr;
  ProceduralBoneMesh* skin_lmb = nullptr;
  for (auto& pt : skel.parts) {
    if (pt.name == "Skin_IntegumentTorso" && !pt.positions.empty() && pt.indices.size() >= 3u) skin_tor = &pt;
    else if (pt.name == "Skin_IntegumentLimbs" && !pt.positions.empty() && pt.indices.size() >= 3u) skin_lmb = &pt;
  }
  std::vector<ProceduralBoneMesh*> targets;
  if (skin_tor) targets.push_back(skin_tor);
  if (skin_lmb) targets.push_back(skin_lmb);
  if (targets.empty()) return rep;

  if (opt.subdivide_4x) {
    for (auto* m : targets) subdivide_skin_mesh_4x(*m);
    rep.subdivided = true;
  }

  const float st_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.78, 1.30));
  const bool is_male = (genome.sex == BiologicalSex::Male);
  // Apply Phase G7B photo-calibrated 90y craniofacial + torso/limb morphological sculpt BEFORE XPBD draping
  // (runs directly on the 4x subdivided dense mesh when `subdivide_4x` is active, 0.00 mm for adults <= 66y!).
  apply_geriatric_photo_calibrated_sculpt(skel, genome, st_scale, is_male, opt.asymmetry_strength_01);

  // Identify shared torso/limb seam vertices so BOTH shells remain bit-exact pinned along the seam!
  std::unordered_map<int64_t, uint8_t> seam_mask;
  if (skin_tor && skin_lmb) {
    auto mark_part = [&](const ProceduralBoneMesh& m, uint8_t bit) {
      const size_t nv = m.positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        seam_mask[seam_key({m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]})] |= bit;
      }
    };
    mark_part(*skin_tor, 1u);
    mark_part(*skin_lmb, 2u);
  }

  const float max_disp_m = std::max(0.005f, opt.max_drape_displacement_mm * 0.001f) * st_scale;
  const V3 grav_u = norm3({opt.gravity_dir[0], opt.gravity_dir[1], opt.gravity_dir[2]});
  const int substeps = std::clamp(opt.substeps, 4, 48);
  const float dt = std::clamp(opt.dt_s, 0.004f, 0.025f);
  const float dt2 = dt * dt;

  double sum_disp_m = 0.0;
  size_t cnt_disp = 0u;
  double left_dy_sum = 0.0, right_dy_sum = 0.0;
  size_t left_cnt = 0u, right_cnt = 0u;

  for (auto* m : targets) {
    const size_t nv = m->positions.size() / 3u;
    const size_t nt = m->indices.size() / 3u;
    if (nv < 4u || nt < 2u) continue;
    ++rep.parts_simulated;
    rep.total_vertices += nv;
    rep.total_triangles += nt;

    const bool has_n = (m->normals.size() == nv * 3u);
    std::vector<V3> p_rest(nv), n_rest(nv), p(nv), v(nv, {0.0f, 0.0f, 0.0f});
    std::vector<CutaneousCompartment> comp(nv);
    std::vector<float> inv_m(nv, 1.0f);
    std::vector<uint8_t> is_seam(nv, 0u);

    for (size_t i = 0u; i < nv; ++i) {
      p_rest[i] = {m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      n_rest[i] = has_n ? norm3({m->normals[i * 3u], m->normals[i * 3u + 1u], m->normals[i * 3u + 2u]})
                        : V3{0.0f, 0.0f, 1.0f};
      p[i] = p_rest[i];
      const auto sit = seam_mask.find(seam_key(p_rest[i]));
      if (sit != seam_mask.end() && sit->second == 3u) is_seam[i] = 1u;

      comp[i] = eval_cutaneous_compartment(
          p_rest[i], n_rest[i], st_scale, is_male, elast_01, opt.asymmetry_strength_01, opt.asymmetry_seed);
      if (is_seam[i]) {
        comp[i].pin_stiffness = 1.0f;
        comp[i].excess_area = 0.0f;
        comp[i].grav_weight = 0.0f;
      }
      inv_m[i] = (comp[i].pin_stiffness >= 0.96f) ? 0.0f : (1.0f - 0.65f * comp[i].pin_stiffness);
    }

    // Build unique edges & adjacent-triangle dihedral hinges + 1-ring adjacency for self-collision exclusion
    struct EdgeAdj {
      uint32_t c = 0u;
      uint32_t d = 0u;
      uint8_t count = 0u;
    };
    std::unordered_map<uint64_t, EdgeAdj> edge_map;
    edge_map.reserve(nt * 2u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = m->indices[t * 3u];
      const uint32_t i1 = m->indices[t * 3u + 1u];
      const uint32_t i2 = m->indices[t * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const uint32_t tri_e[3][3] = {{i0, i1, i2}, {i1, i2, i0}, {i2, i0, i1}};
      for (int e = 0; e < 3; ++e) {
        const uint64_t k = edge_key(tri_e[e][0], tri_e[e][1]);
        auto& adj = edge_map[k];
        if (adj.count == 0u) {
          adj.c = tri_e[e][2];
          adj.count = 1u;
        } else if (adj.count == 1u && tri_e[e][2] != adj.c) {
          adj.d = tri_e[e][2];
          adj.count = 2u;
        }
      }
    }

    std::vector<EdgeConstraint> edges;
    std::vector<HingeConstraint> hinges;
    edges.reserve(edge_map.size());
    hinges.reserve(edge_map.size());
    for (const auto& [k, adj] : edge_map) {
      const uint32_t a = static_cast<uint32_t>(k >> 32);
      const uint32_t b = static_cast<uint32_t>(k & 0xFFFFFFFFu);
      const float l0 = len3(p_rest[b] - p_rest[a]);
      if (l0 < 1e-6f) continue;
      const float ex = 0.5f * (comp[a].excess_area + comp[b].excess_area);
      edges.push_back({a, b, l0 * (1.0f + ex)});
      if (adj.count == 2u) {
        const float th0 = compute_dihedral_angle(p_rest[a], p_rest[b], p_rest[adj.c], p_rest[adj.d]);
        const float soft = 0.5f * (comp[a].bend_softness + comp[b].bend_softness);
        // Dermal bending stiffness scales with thickness^3 -> thin dermatoporotic parchment bends 10x easier!
        const float bend_comp = 0.0025f + 0.035f * soft;
        hinges.push_back({a, b, adj.c, adj.d, th0, bend_comp});
      }
    }
    rep.total_edges += edges.size();
    rep.total_hinges += hinges.size();

    // XPBD Relaxation Substeps (Gravity + Redundant-Area Stretch/Buckling + Dihedral Bending + Retaining Pins + Self-Collision)
    const float alpha_stretch = 1.8e-5f / std::max(1e-6f, dt2);
    const float alpha_compress = 1.6e-4f / std::max(1e-6f, dt2);
    std::unordered_map<int64_t, std::vector<uint32_t>> sc_grid;

    for (int step = 0; step < substeps; ++step) {
      // 1. Predict under gravity + subtle asymmetric out-of-plane buckling seed
      for (size_t i = 0u; i < nv; ++i) {
        if (inv_m[i] <= 0.0f) continue;
        const float gw = comp[i].grav_weight;
        if (gw > 1e-4f) {
          v[i] = v[i] + grav_u * (opt.gravity_m_s2 * gw * 0.68f * dt);
          // Outward gravitational crease nucleation in redundant zones above retaining ligaments
          const float buck = comp[i].excess_area * (0.58f + 0.42f * eval_asym_wave(p_rest[i] * (1.0f / st_scale), opt.asymmetry_seed + 37u));
          v[i] = v[i] + n_rest[i] * (buck * 1.55f * dt);
        }
        v[i] = v[i] * 0.78f;  // Quasi-static visceral/dermal damping for clean equilibrium folds
        p[i] = p[i] + v[i] * dt;
      }

      // 2. XPBD Edge-Length Constraints (stiff collagen tension, softer compression -> physical buckling!)
      for (const auto& ec : edges) {
        const float w1 = inv_m[ec.i];
        const float w2 = inv_m[ec.j];
        const float wsum = w1 + w2;
        if (wsum <= 0.0f) continue;
        const V3 diff = p[ec.j] - p[ec.i];
        const float d = len3(diff);
        if (d < 1e-7f) continue;
        const float C = d - ec.rest_len;
        const float alpha = (C > 0.0f) ? alpha_stretch : alpha_compress;
        const float dl = -C / (wsum + alpha);
        const V3 corr = diff * (dl / d);
        p[ec.i] = p[ec.i] - corr * w1;
        p[ec.j] = p[ec.j] + corr * w2;
      }

      // 3. XPBD Dihedral Bending Constraints (preserves crisp parchment creases without spiky numerical noise!)
      for (const auto& hc : hinges) {
        const float wc = inv_m[hc.c];
        const float wd = inv_m[hc.d];
        const float wsum = wc + wd;
        if (wsum <= 0.0f) continue;
        const float th = compute_dihedral_angle(p[hc.a], p[hc.b], p[hc.c], p[hc.d]);
        float dth = th - hc.rest_dihedral;
        if (dth > kPi) dth -= 2.0f * kPi;
        if (dth < -kPi) dth += 2.0f * kPi;
        if (std::fabs(dth) < 1e-4f) continue;
        const V3 n1 = norm3(cross3(p[hc.b] - p[hc.a], p[hc.c] - p[hc.a]));
        const V3 n2 = norm3(cross3(p[hc.d] - p[hc.a], p[hc.b] - p[hc.a]));
        const float edge_l = std::max(0.002f, len3(p[hc.b] - p[hc.a]));
        const float corr_mag = std::clamp(-dth * 0.12f * edge_l / (wsum + hc.bend_compliance / std::max(1e-6f, dt2)),
                                          -0.0018f, 0.0018f);
        p[hc.c] = p[hc.c] + n1 * (corr_mag * wc);
        p[hc.d] = p[hc.d] + n2 * (corr_mag * wd);
      }

      // 4. Retaining-Ligament Elastic Anchors + Unilateral Inner-Substrate Non-Penetration + Displacement Cap
      for (size_t i = 0u; i < nv; ++i) {
        if (inv_m[i] <= 0.0f) {
          p[i] = p_rest[i];
          continue;
        }
        const float pin_k = comp[i].pin_stiffness;
        const V3 disp = p[i] - p_rest[i];
        // Elastic dermal/ligament tether back toward anatomical substrate (softer in mobile draping pockets)
        p[i] = p[i] - disp * (pin_k * 0.25f);

        // Unilateral inner-substrate guard: draped skin NEVER collapses inward into bones/muscles!
        const V3 d_now = p[i] - p_rest[i];
        const float n_proj = dot3(d_now, n_rest[i]);
        const float min_in = -0.0012f * st_scale;
        if (n_proj < min_in) {
          p[i] = p[i] + n_rest[i] * (min_in - n_proj);
        }

        // Prevent medial thigh interpenetration across x = 0 midline
        if (p_rest[i].y < 0.82f * st_scale && std::fabs(p_rest[i].x) < 0.025f * st_scale) {
          const float min_x = 0.0004f * st_scale;
          if (p_rest[i].x > 0.0f && p[i].x < min_x) p[i].x = min_x;
          if (p_rest[i].x < 0.0f && p[i].x > -min_x) p[i].x = -min_x;
        }

        // Hard physical stability cap
        const V3 d_cap = p[i] - p_rest[i];
        const float dl = len3(d_cap);
        if (dl > max_disp_m) {
          p[i] = p_rest[i] + d_cap * (max_disp_m / dl);
        }
      }

      // 5. 3D Spatial-Hash Fold Self-Collision Repulsion (every 2 substeps on mobile fold vertices!)
      if (opt.enable_self_collision && (step & 1) == 1) {
        sc_grid.clear();
        const float cell_h = 0.0085f * st_scale;
        const float min_sep = 0.0026f * st_scale;
        const float min_sep2 = min_sep * min_sep;
        const float inv_h = 1.0f / cell_h;
        for (size_t i = 0u; i < nv; ++i) {
          if (inv_m[i] <= 0.0f || comp[i].excess_area < 0.02f) continue;
          const int ix = static_cast<int>(std::floor(p[i].x * inv_h));
          const int iy = static_cast<int>(std::floor(p[i].y * inv_h));
          const int iz = static_cast<int>(std::floor(p[i].z * inv_h));
          sc_grid[grid_cell_key(ix, iy, iz)].push_back(static_cast<uint32_t>(i));
        }
        for (const auto& [ck, bucket] : sc_grid) {
          (void)ck;
          const size_t nb = std::min<size_t>(bucket.size(), 16u);
          for (size_t a_idx = 0u; a_idx < nb; ++a_idx) {
            const uint32_t ia = bucket[a_idx];
            for (size_t b_idx = a_idx + 1u; b_idx < nb; ++b_idx) {
              const uint32_t ib = bucket[b_idx];
              if (edge_map.count(edge_key(ia, ib)) > 0u) continue;
              // Skip topologically close neighbors (rest distance < 10 mm) so we only repel distinct fold walls!
              if (len2_3(p_rest[ib] - p_rest[ia]) < 0.00010f) continue;
              const V3 d = p[ib] - p[ia];
              const float d2 = len2_3(d);
              if (d2 < min_sep2 && d2 > 1e-10f) {
                const float dist = std::sqrt(d2);
                const float push = 0.42f * (min_sep - dist);
                const V3 dir = d * (1.0f / dist);
                p[ia] = p[ia] - dir * push;
                p[ib] = p[ib] + dir * push;
                ++rep.self_collisions_resolved;
              }
            }
          }
        }
      }

      // 6. Update velocity from position delta
      for (size_t i = 0u; i < nv; ++i) {
        if (inv_m[i] <= 0.0f) continue;
        const V3 prev{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
        v[i] = (p[i] - prev) * (1.0f / dt);
        if (std::isfinite(p[i].x) && std::isfinite(p[i].y) && std::isfinite(p[i].z)) {
          m->positions[i * 3u] = p[i].x;
          m->positions[i * 3u + 1u] = p[i].y;
          m->positions[i * 3u + 2u] = p[i].z;
        } else {
          p[i] = p_rest[i];
          v[i] = {0.0f, 0.0f, 0.0f};
          ++rep.non_finite_verts;
        }
      }
    }

    // Recompute crisp normals & physical dihedral-crease cavity AO (`vertex_ao`)
    recompute_normals(*m);
    if (opt.update_fold_cavity_ao) {
      if (m->vertex_ao.size() != nv) m->vertex_ao.assign(nv, 232u);
      std::vector<float> crease_occ(nv, 0.0f);
      for (const auto& hc : hinges) {
        const float th_now = compute_dihedral_angle(p[hc.a], p[hc.b], p[hc.c], p[hc.d]);
        float dth = th_now - hc.rest_dihedral;
        if (dth > kPi) dth -= 2.0f * kPi;
        if (dth < -kPi) dth += 2.0f * kPi;
        // Concave inward fold pinch (`dth < 0`) casts deep dermal cavity ambient occlusion!
        if (dth < -0.04f) {
          const float occ = clamp01((-dth - 0.04f) * 0.85f);
          crease_occ[hc.a] = std::max(crease_occ[hc.a], occ);
          crease_occ[hc.b] = std::max(crease_occ[hc.b], occ);
        }
      }
      for (size_t i = 0u; i < nv; ++i) {
        if (crease_occ[i] > 0.01f) {
          const float ao0 = static_cast<float>(m->vertex_ao[i]) / 255.0f;
          const float ao1 = ao0 * (1.0f - 0.56f * crease_occ[i]);
          m->vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao1 * 255.0f), 64L, 255L));
        }
      }
    }

    // Collect draping & biological L/R asymmetry metrics
    for (size_t i = 0u; i < nv; ++i) {
      const V3 disp = p[i] - p_rest[i];
      const float dl = len3(disp);
      sum_disp_m += dl;
      ++cnt_disp;
      rep.max_drape_mm = std::max(rep.max_drape_mm, dl * 1000.0f);
      if (comp[i].grav_weight > 0.45f) {
        if (p_rest[i].x > 0.03f * st_scale) { left_dy_sum += disp.y; ++left_cnt; }
        else if (p_rest[i].x < -0.03f * st_scale) { right_dy_sum += disp.y; ++right_cnt; }
      }
    }
  }

  // Re-unify torso/limb seam normals cleanly after draping!
  if (skin_tor && skin_lmb) {
    std::unordered_map<int64_t, V3> sn;
    auto push_n = [&](const ProceduralBoneMesh& m) {
      const size_t nv = m.positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const V3 pp{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
        const V3 nn{m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]};
        auto& acc = sn[seam_key(pp)];
        acc = acc + nn;
      }
    };
    push_n(*skin_tor);
    push_n(*skin_lmb);
    for (auto& kv : sn) kv.second = norm3(kv.second);
    auto apply_n = [&](ProceduralBoneMesh& m) {
      const size_t nv = m.positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const V3 pp{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
        const auto it = sn.find(seam_key(pp));
        if (it != sn.end()) {
          m.normals[i * 3u] = it->second.x;
          m.normals[i * 3u + 1u] = it->second.y;
          m.normals[i * 3u + 2u] = it->second.z;
        }
      }
    };
    apply_n(*skin_tor);
    apply_n(*skin_lmb);
  }

  if (cnt_disp > 0u) rep.mean_drape_mm = static_cast<float>((sum_disp_m / static_cast<double>(cnt_disp)) * 1000.0);
  if (left_cnt > 0u && right_cnt > 0u) {
    const double ly = left_dy_sum / static_cast<double>(left_cnt);
    const double ry = right_dy_sum / static_cast<double>(right_cnt);
    rep.lr_asymmetry_mm = static_cast<float>(std::fabs(ly - ry) * 1000.0);
  }
  rep.executed = (rep.parts_simulated > 0u);
  return rep;
}

void apply_geriatric_head_face_sculpt(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    float asymmetry_strength_01) {
  const float ger_90 = smoothstep01(68.0f, 92.0f, static_cast<float>(genome.age_years));
  if (ger_90 < 0.01f) return;
  const float st_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.78, 1.30));

  for (auto& pt : skel.parts) {
    if (pt.name != "Skin_HeadFace" || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
    for (size_t i = 0u; i < nv; ++i) {
      bmin.x = std::min(bmin.x, pt.positions[i * 3u]); bmax.x = std::max(bmax.x, pt.positions[i * 3u]);
      bmin.y = std::min(bmin.y, pt.positions[i * 3u + 1u]); bmax.y = std::max(bmax.y, pt.positions[i * 3u + 1u]);
      bmin.z = std::min(bmin.z, pt.positions[i * 3u + 2u]); bmax.z = std::max(bmax.z, pt.positions[i * 3u + 2u]);
    }
    const float head_h = std::max(0.16f, bmax.y - bmin.y);
    const float head_cz = 0.5f * (bmin.z + bmax.z);
    const float eye_y = bmax.y - 0.435f * head_h;
    const float mouth_y = bmax.y - 0.675f * head_h;
    const float chin_y = bmax.y - 0.785f * head_h;

    for (size_t i = 0u; i < nv; ++i) {
      V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
      const float ax = std::fabs(p.x);
      const float ant = smoothstep01(head_cz + 0.008f * st_scale, head_cz + 0.055f * st_scale, p.z);
      const float lr_as = (sx >= 0.0f) ? (1.0f + 0.08f * asymmetry_strength_01) : (1.0f - 0.08f * asymmetry_strength_01);

      // (a) Protruding bony supraorbital torus over deeply hollowed enophthalmic eye sockets
      const float brow_r = std::exp(-std::pow((ax - 0.032f * st_scale) / (0.022f * st_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - (eye_y + 0.018f * st_scale)) / (0.0075f * st_scale), 2.0f)) * ant;
      const float orb_cav = std::exp(-std::pow((ax - 0.030f * st_scale) / (0.017f * st_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (eye_y + 0.002f * st_scale)) / (0.011f * st_scale), 2.0f)) * ant;
      p.z += (0.0021f * brow_r - 0.0032f * orb_cav) * ger_90 * st_scale;

      // (b) Edentulous alveolar lip collapse (-3.2 mm Z) + forward-upturned squared bony chin (+4.4 mm Z, +2.2 mm Y)!
      const float lip_col = std::exp(-std::pow(ax / (0.034f * st_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - mouth_y) / (0.014f * st_scale), 2.0f)) * ant;
      const float chin_pr = std::exp(-std::pow(ax / (0.030f * st_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - chin_y) / (0.015f * st_scale), 2.0f)) * ant;
      p.z += (-0.0032f * lip_col + 0.0044f * chin_pr) * ger_90 * st_scale;
      p.y += (0.0022f * chin_pr) * ger_90 * st_scale;

      // (c) Prominent cartilaginous ear flare (`ax > 74 mm`)
      const float ear_w = smoothstep01(0.072f * st_scale, 0.086f * st_scale, ax) *
                          smoothstep01(chin_y + 0.010f * st_scale, eye_y - 0.015f * st_scale, p.y) *
                          (1.0f - smoothstep01(eye_y + 0.010f * st_scale, eye_y + 0.035f * st_scale, p.y));
      p.x += sx * 0.0026f * ear_w * ger_90 * st_scale;

      // (d) Four taut anterior cervical bowstring cords (twin medial platysma + bilateral SCM) & deep suprasternal cave
      //     (strictly locked above bottom neck collar `bmin.y + 16 mm` to keep neck-to-torso weld bit-exact!)
      if (p.y < chin_y - 0.006f * st_scale && p.y > bmin.y + 0.016f * st_scale && p.z > head_cz) {
        const float nk_v = smoothstep01(bmin.y + 0.016f * st_scale, bmin.y + 0.034f * st_scale, p.y) *
                           (1.0f - smoothstep01(chin_y - 0.020f * st_scale, chin_y - 0.006f * st_scale, p.y));
        const float plat_c = std::exp(-std::pow((ax - 0.011f * st_scale) / (0.0036f * st_scale), 2.0f));
        const float scm_c = std::exp(-std::pow((ax - 0.030f * st_scale) / (0.0055f * st_scale), 2.0f));
        const float mid_pit = std::exp(-std::pow(ax / (0.0070f * st_scale), 2.0f)) +
                              0.85f * std::exp(-std::pow((ax - 0.020f * st_scale) / (0.0045f * st_scale), 2.0f));
        p.z += (0.0032f * plat_c * lr_as + 0.0036f * scm_c - 0.0034f * mid_pit) * nk_v * ant * ger_90 * st_scale;
      }

      if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
        pt.positions[i * 3u] = p.x;
        pt.positions[i * 3u + 1u] = p.y;
        pt.positions[i * 3u + 2u] = p.z;
      }
    }
    recompute_normals(pt);
  }
}

}  // namespace bs::anatomy
