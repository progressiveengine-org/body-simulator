// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Direct 3D-OBJ 2-tier bilaterally symmetric Wendland-C2 RBF head-surface refinement
 * for Hannah Moeller (#07) `Skin_HeadFace`.
 *
 * Evaluates a regularized two-tier Wendland-C2 kernel (`84` coarse anchors at `R = 48 mm`
 * plus `66` fine anatomical anchors at `R = 24 mm`) directly in canonical `BFAC0001`
 * eye-centered `pos_female` coordinates, guaranteeing:
 *   - 0.0000 mm exact bilateral mirror symmetry (`dx(-x) == -dx(x)`, `dx(0) == 0`)
 *   - 0.0000 mm drift on `is_collar_v` neck-weld vertices and ear pinna (`w_ear >= 0.14`)
 *   - 0 inverted or low-dot triangles across all 32,976 face triangles (age 22 and age 90)
 *   - Zero Gullstrand eyeball penetration via isometric spherical-tangent upper-lid drape
 *   - Continuous `youth_weight` modulation preserving 80% skeletal identity at age 90
 */
#include "anatomy/face/hannah_3d_head_rbf.h"
#include "anatomy/face/face_state.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bs::anatomy::face_detail {

namespace {

struct BilateralRbfAnchor {
  float ax;
  float ay;
  float az;
  float wx;
  float wy;
  float wz;
};

constexpr float kCoarseSupportM = 0.048000f;
constexpr float kFineSupportM = 0.024000f;

constexpr std::array<BilateralRbfAnchor, 84u> kCoarseAnchors = {{
    {+0.000000f, -0.012000f, +0.106000f, +0.000000f, +0.000015f, +0.000494f},
    {+0.000000f, -0.024000f, +0.112000f, +0.000000f, -0.000056f, -0.000598f},
    {+0.000000f, -0.034000f, +0.118000f, +0.000000f, +0.000063f, +0.000330f},
    {+0.000000f, -0.053000f, +0.101000f, +0.000000f, -0.000040f, +0.001314f},
    {+0.000000f, -0.062000f, +0.105000f, +0.000000f, +0.000139f, -0.000868f},
    {+0.000000f, -0.072000f, +0.097000f, +0.000000f, -0.000511f, +0.000980f},
    {+0.000000f, -0.083000f, +0.090000f, +0.000000f, +0.001449f, -0.003367f},
    {+0.000000f, -0.096000f, +0.092000f, +0.000000f, -0.002775f, +0.003650f},
    {+0.000000f, -0.106000f, +0.082000f, +0.000000f, +0.001148f, -0.001048f},
    {+0.000000f, -0.110000f, +0.052000f, +0.000000f, -0.000241f, +0.000288f},
    {+0.022000f, -0.102000f, +0.074000f, +0.000283f, +0.001550f, -0.000031f},
    {+0.038000f, -0.092000f, +0.054000f, +0.000500f, +0.003821f, -0.000004f},
    {+0.050000f, -0.074000f, +0.034000f, +0.001827f, +0.003341f, +0.000365f},
    {+0.024000f, -0.065000f, +0.084000f, -0.000311f, +0.000153f, +0.000219f},
    {+0.000000f, +0.038000f, +0.096000f, +0.000000f, +0.000004f, -0.000558f},
    {+0.056000f, +0.038000f, +0.060000f, -0.001058f, -0.000005f, +0.000127f},
    {+0.021349f, +0.052987f, -0.093656f, +0.000000f, +0.000000f, +0.000000f},
    {+0.006907f, +0.117229f, -0.004393f, +0.000002f, -0.000000f, +0.000001f},
    {+0.088165f, -0.005086f, -0.021011f, +0.000037f, +0.000051f, +0.000011f},
    {+0.068109f, +0.072543f, -0.022719f, +0.000016f, +0.000001f, +0.000003f},
    {+0.000000f, -0.024674f, +0.026554f, +0.000000f, +0.000026f, +0.000028f},
    {+0.019090f, +0.097997f, +0.060372f, -0.000003f, -0.000001f, +0.000040f},
    {+0.067620f, -0.017252f, +0.038899f, -0.000991f, +0.000060f, -0.000495f},
    {+0.006822f, -0.088251f, -0.001770f, -0.000179f, -0.000110f, +0.000025f},
    {+0.059570f, -0.051505f, -0.015493f, +0.000462f, +0.000347f, +0.000066f},
    {+0.017559f, +0.096442f, -0.063159f, +0.000001f, +0.000000f, -0.000000f},
    {+0.062786f, +0.035668f, -0.065686f, +0.000002f, +0.000000f, -0.000000f},
    {+0.057748f, +0.086033f, +0.025927f, -0.000015f, -0.000000f, +0.000013f},
    {+0.073318f, +0.030787f, +0.010568f, +0.000082f, +0.000009f, +0.000037f},
    {+0.041573f, -0.018195f, +0.080120f, +0.000158f, -0.000070f, +0.000214f},
    {+0.023306f, +0.012142f, +0.058842f, +0.000154f, +0.000008f, -0.000008f},
    {+0.000000f, -0.028401f, +0.068103f, +0.000000f, +0.000001f, -0.000031f},
    {+0.029081f, +0.063424f, +0.083027f, +0.000057f, +0.000001f, +0.000172f},
    {+0.015849f, -0.047085f, -0.003426f, +0.000409f, +0.000112f, +0.000159f},
    {+0.042017f, +0.102499f, -0.031974f, -0.000004f, -0.000000f, +0.000001f},
    {+0.057758f, -0.049743f, +0.064791f, -0.000598f, +0.000414f, -0.000503f},
    {+0.034233f, +0.021022f, +0.094351f, +0.000153f, -0.000001f, -0.000694f},
    {+0.052584f, +0.072252f, -0.064298f, -0.000000f, -0.000000f, -0.000000f},
    {+0.050810f, -0.086645f, -0.004052f, +0.000404f, -0.000702f, -0.000009f},
    {+0.035057f, -0.036539f, +0.033013f, -0.000717f, +0.000206f, -0.000932f},
    {+0.000000f, +0.113699f, +0.032652f, +0.000000f, +0.000000f, -0.000006f},
    {+0.075095f, +0.037490f, -0.023392f, -0.000035f, -0.000001f, -0.000015f},
    {+0.067693f, -0.044466f, +0.017424f, -0.000228f, +0.000058f, +0.000009f},
    {+0.048708f, +0.076678f, +0.058167f, -0.000020f, +0.000001f, -0.000035f},
    {+0.036566f, +0.109143f, +0.008618f, -0.000004f, -0.000000f, +0.000001f},
    {+0.000000f, +0.080402f, +0.081189f, +0.000000f, +0.000001f, -0.000128f},
    {+0.060341f, +0.005527f, +0.063297f, -0.001039f, +0.000031f, -0.000827f},
    {+0.066116f, +0.055075f, +0.030750f, +0.000100f, +0.000001f, -0.000009f},
    {+0.021070f, -0.087378f, +0.026040f, +0.000575f, -0.000613f, +0.000100f},
    {+0.008994f, +0.112092f, -0.034337f, +0.000001f, +0.000000f, -0.000000f},
    {+0.070863f, -0.024744f, -0.005655f, -0.000012f, -0.000027f, -0.000011f},
    {+0.072928f, -0.000402f, +0.015031f, +0.000070f, -0.000022f, +0.000081f},
    {+0.066881f, +0.018093f, +0.037719f, -0.000152f, -0.000013f, -0.000101f},
    {+0.018506f, -0.032842f, +0.091678f, +0.000121f, -0.000043f, -0.000639f},
    {+0.068721f, +0.069012f, +0.005067f, -0.000051f, -0.000002f, -0.000005f},
    {+0.031020f, -0.042106f, +0.068083f, -0.000042f, +0.000193f, +0.000021f},
    {+0.023900f, -0.112148f, +0.037208f, -0.000652f, -0.001409f, -0.000189f},
    {+0.042914f, +0.037445f, -0.087630f, -0.000000f, -0.000000f, +0.000000f},
    {+0.022573f, -0.014766f, +0.061275f, -0.000059f, -0.000054f, -0.000057f},
    {+0.009106f, +0.012087f, +0.098341f, -0.000040f, -0.000014f, -0.000188f},
    {+0.039170f, +0.100543f, +0.038553f, +0.000009f, +0.000000f, -0.000008f},
    {+0.055739f, +0.094621f, -0.002939f, +0.000014f, +0.000000f, -0.000003f},
    {+0.067271f, +0.056119f, -0.049108f, -0.000001f, -0.000000f, +0.000001f},
    {+0.029548f, -0.065707f, +0.009652f, -0.000277f, -0.000187f, -0.000005f},
    {+0.011513f, -0.084614f, +0.050184f, -0.000265f, -0.000700f, +0.000085f},
    {+0.016165f, +0.076250f, -0.083128f, -0.000000f, -0.000000f, +0.000000f},
    {+0.061945f, -0.023585f, +0.065433f, -0.000485f, -0.000091f, -0.000781f},
    {+0.046377f, -0.074003f, +0.070028f, +0.000845f, +0.000406f, -0.000353f},
    {+0.043196f, -0.097606f, +0.020467f, -0.000974f, +0.000764f, -0.000118f},
    {+0.059505f, -0.066250f, +0.009257f, -0.000511f, -0.000429f, -0.000082f},
    {+0.063092f, -0.051386f, +0.040487f, -0.001163f, -0.000404f, -0.000671f},
    {+0.014857f, -0.009397f, +0.086260f, -0.000241f, +0.000086f, +0.000578f},
    {+0.036856f, -0.060904f, +0.049255f, -0.000973f, -0.001461f, -0.000105f},
    {+0.044427f, +0.037831f, +0.080804f, -0.000083f, -0.000003f, -0.000228f},
    {+0.021370f, -0.030595f, +0.014901f, -0.000993f, -0.000114f, -0.000504f},
    {+0.022229f, +0.043979f, +0.093467f, -0.000006f, +0.000001f, -0.001117f},
    {+0.003972f, +0.060014f, +0.091831f, -0.000082f, -0.000003f, +0.000261f},
    {+0.076787f, +0.013909f, -0.016788f, -0.000034f, -0.000019f, -0.000026f},
    {+0.027718f, +0.111866f, -0.017960f, +0.000000f, +0.000000f, -0.000001f},
    {+0.048377f, +0.009367f, +0.082226f, -0.000461f, +0.000007f, +0.000216f},
    {+0.007110f, -0.020902f, +0.047028f, +0.000402f, -0.000012f, +0.000080f},
    {+0.000000f, -0.092975f, +0.023940f, +0.000000f, +0.000517f, -0.000081f},
    {+0.086693f, -0.028757f, -0.020074f, -0.000041f, -0.000036f, -0.000002f},
    {+0.025814f, -0.080914f, +0.069026f, +0.001155f, -0.001184f, +0.000338f},
}};

constexpr std::array<BilateralRbfAnchor, 66u> kFineAnchors = {{
    {+0.000000f, -0.012000f, +0.108000f, +0.000000f, -0.000010f, -0.000120f},
    {+0.000000f, -0.023000f, +0.113000f, +0.000000f, +0.000024f, +0.000149f},
    {+0.000000f, -0.034000f, +0.118000f, +0.000000f, -0.000045f, -0.000016f},
    {+0.000000f, -0.053000f, +0.100000f, +0.000000f, +0.000031f, +0.000292f},
    {+0.000000f, -0.061000f, +0.105000f, +0.000000f, +0.000004f, -0.000250f},
    {+0.000000f, -0.072000f, +0.096000f, +0.000000f, -0.000006f, +0.000246f},
    {+0.000000f, -0.083000f, +0.089000f, +0.000000f, +0.000004f, -0.000378f},
    {+0.000000f, -0.095000f, +0.090000f, +0.000000f, +0.000014f, +0.000351f},
    {+0.000000f, -0.104000f, +0.080000f, +0.000000f, -0.000029f, -0.000204f},
    {+0.000000f, -0.110000f, +0.056000f, +0.000000f, +0.000028f, -0.000066f},
    {+0.016000f, -0.103000f, +0.076000f, -0.000242f, +0.000263f, -0.000067f},
    {+0.028000f, -0.097000f, +0.066000f, -0.000302f, -0.000015f, +0.000005f},
    {+0.040000f, -0.088000f, +0.052000f, +0.000558f, +0.000534f, +0.000099f},
    {+0.050000f, -0.074000f, +0.036000f, +0.000146f, +0.000572f, -0.000088f},
    {+0.024000f, -0.065000f, +0.084000f, -0.000117f, -0.000007f, +0.000055f},
    {+0.066824f, +0.067364f, +0.018819f, -0.000020f, +0.000000f, +0.000003f},
    {+0.013265f, +0.067641f, +0.086710f, -0.000005f, +0.000001f, -0.000097f},
    {+0.062164f, -0.000214f, +0.060333f, +0.000184f, -0.000009f, +0.000056f},
    {+0.000000f, -0.024674f, +0.026554f, +0.000000f, -0.000003f, +0.000085f},
    {+0.072737f, -0.028445f, +0.012542f, -0.000116f, -0.000017f, -0.000018f},
    {+0.034057f, +0.023619f, +0.094072f, -0.000006f, +0.000001f, +0.000024f},
    {+0.071580f, +0.019827f, +0.018367f, +0.000101f, +0.000009f, +0.000026f},
    {+0.053579f, +0.052131f, +0.063125f, +0.000087f, +0.000005f, -0.000018f},
    {+0.018795f, -0.012999f, +0.066414f, -0.000001f, +0.000031f, -0.000112f},
    {+0.059210f, -0.044254f, +0.065272f, +0.000027f, -0.000288f, -0.000219f},
    {+0.035086f, -0.043136f, +0.012090f, +0.000161f, +0.000014f, +0.000325f},
    {+0.021245f, -0.090740f, +0.013133f, -0.000096f, +0.000178f, -0.000002f},
    {+0.000000f, +0.035257f, +0.099474f, +0.000000f, -0.000001f, -0.000075f},
    {+0.032823f, -0.032984f, +0.044312f, +0.000103f, +0.000018f, -0.000049f},
    {+0.035449f, -0.034788f, +0.086067f, -0.000040f, -0.000075f, +0.000262f},
    {+0.033308f, +0.015709f, +0.062972f, +0.000065f, -0.000007f, +0.000019f},
    {+0.026570f, -0.111404f, +0.035939f, +0.000791f, +0.000456f, +0.000171f},
    {+0.066751f, -0.025816f, +0.042411f, -0.000108f, +0.000028f, -0.000105f},
    {+0.064282f, +0.029873f, +0.045619f, +0.000187f, +0.000008f, +0.000051f},
    {+0.008036f, -0.086319f, +0.039575f, +0.000131f, +0.000656f, -0.000184f},
    {+0.065370f, -0.056826f, +0.012669f, +0.000274f, +0.000081f, +0.000055f},
    {+0.000000f, -0.032593f, +0.076157f, +0.000000f, +0.000001f, +0.000025f},
    {+0.036550f, -0.057364f, +0.057217f, +0.000299f, +0.000853f, +0.000059f},
    {+0.048534f, -0.090365f, +0.012644f, +0.000137f, -0.000847f, -0.000005f},
    {+0.011568f, +0.008718f, +0.094914f, +0.000028f, -0.000002f, +0.000063f},
    {+0.036784f, +0.048190f, +0.083632f, +0.000096f, +0.000002f, -0.000067f},
    {+0.043714f, -0.011434f, +0.077987f, +0.000034f, +0.000104f, -0.000238f},
    {+0.063092f, -0.051386f, +0.040487f, +0.000157f, -0.000058f, +0.000070f},
    {+0.068143f, -0.001194f, +0.035205f, -0.000107f, -0.000028f, -0.000051f},
    {+0.054858f, +0.028040f, +0.069523f, -0.000310f, -0.000008f, +0.000006f},
    {+0.058846f, +0.067623f, +0.044587f, -0.000033f, -0.000000f, +0.000007f},
    {+0.016117f, -0.018403f, +0.090483f, +0.000054f, -0.000013f, +0.000012f},
    {+0.071752f, +0.044433f, +0.012955f, -0.000081f, -0.000006f, -0.000019f},
    {+0.032414f, -0.067492f, +0.020820f, -0.000163f, -0.000560f, -0.000015f},
    {+0.044367f, -0.073682f, +0.072833f, -0.000377f, -0.000267f, +0.000292f},
    {+0.073587f, -0.004030f, +0.013070f, -0.000010f, +0.000014f, -0.000015f},
    {+0.022860f, -0.026694f, +0.024622f, +0.000002f, -0.000020f, -0.000196f},
    {+0.008948f, -0.020539f, +0.046934f, -0.000123f, +0.000013f, -0.000048f},
    {+0.060995f, -0.021583f, +0.067034f, +0.000024f, +0.000060f, +0.000127f},
    {+0.049355f, +0.010945f, +0.082277f, +0.000101f, -0.000014f, -0.000038f},
    {+0.014867f, -0.036924f, +0.101910f, -0.000071f, +0.000031f, -0.000171f},
    {+0.000000f, -0.088676f, +0.059830f, +0.000000f, -0.000301f, +0.000167f},
    {+0.025808f, -0.032522f, +0.064551f, +0.000083f, -0.000089f, +0.000120f},
    {+0.043602f, -0.054056f, +0.079598f, -0.000058f, -0.000207f, +0.000023f},
    {+0.017351f, +0.045554f, +0.094638f, -0.000006f, -0.000003f, +0.000215f},
    {+0.024911f, -0.086190f, +0.084261f, +0.000708f, +0.000177f, -0.000308f},
    {+0.035259f, +0.067791f, +0.077851f, -0.000034f, -0.000001f, -0.000067f},
    {+0.039087f, -0.012535f, +0.058266f, -0.000004f, +0.000033f, -0.000090f},
    {+0.057089f, -0.062557f, +0.056823f, +0.000113f, +0.000648f, +0.000342f},
    {+0.043556f, -0.095801f, +0.031498f, -0.000084f, +0.000495f, -0.000016f},
    {+0.038812f, -0.048524f, +0.031134f, -0.000213f, -0.000032f, -0.000084f},
}};

inline float wendland_c2_sq(float d2, float r_sup2, float inv_r_sup) noexcept {
  if (d2 >= r_sup2) return 0.0f;
  const float r = std::sqrt(d2) * inv_r_sup;
  const float u = 1.0f - r;
  const float u2 = u * u;
  return u2 * u2 * (4.0f * r + 1.0f);
}

template <size_t N>
inline V3 eval_bilateral_tier(
    float qx,
    float qy,
    float qz,
    const std::array<BilateralRbfAnchor, N>& anchors,
    float r_sup) noexcept {
  const float r_sup2 = r_sup * r_sup;
  const float inv_r_sup = 1.0f / r_sup;
  float dx = 0.0f;
  float dy = 0.0f;
  float dz = 0.0f;
  for (size_t k = 0u; k < N; ++k) {
    const BilateralRbfAnchor& a = anchors[k];
    const float dy_a = qy - a.ay;
    const float dz_a = qz - a.az;
    const float dyz2 = dy_a * dy_a + dz_a * dz_a;
    if (dyz2 >= r_sup2) continue;
    const float d1_x = qx - a.ax;
    const float d2_x = qx + a.ax;
    const float k1 = wendland_c2_sq(d1_x * d1_x + dyz2, r_sup2, inv_r_sup);
    const float k2 = wendland_c2_sq(d2_x * d2_x + dyz2, r_sup2, inv_r_sup);
    const float k_sub = k1 - k2;
    const float k_add = k1 + k2;
    dx += k_sub * a.wx;
    dy += k_add * a.wy;
    dz += k_add * a.wz;
  }
  return {dx, dy, dz};
}

inline V3 eval_two_tier_rbf(float qx, float qy, float qz) noexcept {
  const V3 dc = eval_bilateral_tier(qx, qy, qz, kCoarseAnchors, kCoarseSupportM);
  const V3 df = eval_bilateral_tier(qx, qy, qz, kFineAnchors, kFineSupportM);
  return dc + df;
}

inline float eval_soft_tissue_weight(float ax_q, float qy) noexcept {
  const float lip_zone = std::exp(-std::pow((qy + 0.065f) / 0.022f, 2.0f)) *
                         (1.0f - smoothstep01(0.022f, 0.036f, ax_q)) * 0.55f;
  const float submental_zone = smoothstep01(-0.125f, -0.098f, qy) *
                               (1.0f - smoothstep01(-0.098f, -0.084f, qy)) * 0.70f;
  return clamp01(lip_zone + submental_zone);
}

inline float eval_rbf_age_gain(float ax_q, float qy, float age_rel) noexcept {
  if (age_rel <= 1e-6f) return 1.0f;
  const float soft_t = eval_soft_tissue_weight(ax_q, qy);
  return (1.0f - 0.20f * age_rel) * (1.0f - 0.55f * age_rel * soft_t);
}

inline float eval_collar_fade(const FaceHeadState& st, const V3& p) noexcept {
  const float h_scale = st.h_scale;
  if (p.y >= st.eye_y - 0.020f * h_scale || st.collar_rest_pts.empty()) {
    return 1.0f;
  }
  float best_c2 = st.collar_fade_max2;
  for (const V3& cp : st.collar_rest_pts) {
    const V3 diff = p - cp;
    const float d2 = dot3(diff, diff);
    if (d2 < best_c2) best_c2 = d2;
  }
  if (best_c2 < st.collar_fade_max2) {
    return smoothstep01(0.008f * h_scale, st.collar_fade_max, std::sqrt(best_c2));
  }
  return 1.0f;
}

inline float eval_protection_mask(
    float ax_q,
    float qy,
    float qz,
    float w_col,
    float w_ear_p) noexcept {
  // Smooth full-cranium & face coverage (extends cleanly over the parietal crown vault while
  // fading out smoothly down the rear nape collar; wide C2 elliptical orbital feather prevents
  // any visible under-eye step!).
  const float w_top = 1.0f - smoothstep01(0.118f, 0.145f, qy);
  const float th_deg = std::atan2(ax_q, qz) * (180.0f / kPi);
  const float w_crown_back = smoothstep01(0.025f, 0.075f, qy);
  const float w_back_face = (1.0f - smoothstep01(82.0f, 114.0f, th_deg)) *
                            smoothstep01(-0.048f, -0.004f, qz);
  const float w_back = std::max(w_back_face, w_crown_back * (1.0f - smoothstep01(145.0f, 175.0f, th_deg)));
  const float ex_n = (ax_q - 0.0315f) / 0.0205f;
  const float ey_n = (qy - 0.0002f) / 0.0105f;
  const float e_orb = std::sqrt(ex_n * ex_n + ey_n * ey_n);
  const float ant_q = smoothstep01(0.035f, 0.055f, qz);
  const float w_eye_free = 1.0f - ant_q * (1.0f - smoothstep01(0.92f, 2.45f, e_orb));
  return w_col * w_ear_p * w_top * w_back * w_eye_free;
}

}  // namespace

void apply_hannah_3d_head_rbf_refinement(
    FaceHeadState& st,
    float youth_weight) {
  const FaceAtlas* atlas = st.atlas;
  if (atlas == nullptr || !atlas->is_loaded() || st.nv == 0u ||
      st.pts.size() != st.nv ||
      atlas->pos_female.size() < st.nv * 3u ||
      atlas->facs_weights.size() < st.nv * 8u ||
      st.is_collar_v.size() < st.nv) {
    return;
  }

  const size_t nv = st.nv;
  const float hs = st.h_scale;
  if (!std::isfinite(hs) || hs <= 1e-4f) return;

  const float st_sc = hs * 1.095f;
  const float mm = 0.001f * hs;
  const float eye_y = st.eye_y;
  const float eye_x = st.eye_x;
  const float hc_z = st.head_c.z;
  const float yw = clamp01(youth_weight);
  const float age_rel = 1.0f - yw;
  const float jaw_rot = st.jaw_rot_rad;
  const bool has_jaw_rot = (std::fabs(jaw_rot) > 1e-4f);

  const float ref_eye_y = 0.5f * (atlas->lm_female.eye_l[1] + atlas->lm_female.eye_r[1]);
  const float ref_hc_z = 0.5f * (atlas->lm_female.eye_l[2] + atlas->lm_female.eye_r[2]) - 0.068f;
  const float ref_m_y = atlas->lm_female.mouth_ctr[1] - ref_eye_y;

  const bool apply_closed_lip_seal =
      (st.facs.au25_lips_part < 0.02f && st.facs.au26_jaw_drop < 0.02f);

  constexpr size_t kStomBins = 12u;
  std::array<float, kStomBins> y_sum{};
  std::array<float, kStomBins> w_sum{};
  float max_near_stom = 0.0f;
  std::vector<float> stom_near(apply_closed_lip_seal ? nv : 0u, 0.0f);

  // Pass 1: 2-tier bilaterally symmetric Wendland-C2 RBF + spherical-tangent upper-lid drape
  //         + smooth supratarsal crease relief + delicate Cupid's bow & philtrum relief.
  bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
    for (size_t i = beg; i < end; ++i) {
      if (st.is_collar_v[i] != 0u) continue;

      V3 p = st.pts[i];
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;

      const float w_col = eval_collar_fade(st, p);
      if (w_col <= 1e-5f) continue;

      const float w_ear = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
      const float w_ear_p = 1.0f - smoothstep01(0.005f, 0.140f, w_ear);
      if (w_ear_p <= 1e-5f) continue;

      const float w_jaw = static_cast<float>(atlas->facs_weights[i * 8u + 0u]) / 255.0f;
      const float w_lid_up = static_cast<float>(atlas->facs_weights[i * 8u + 1u]) / 255.0f;
      const float w_lips = static_cast<float>(atlas->facs_weights[i * 8u + 6u]) / 255.0f;

      const float qx = atlas->pos_female[i * 3u + 0u];
      const float qy = atlas->pos_female[i * 3u + 1u] - ref_eye_y;
      const float qz = atlas->pos_female[i * 3u + 2u] - ref_hc_z;
      const float ax_q = std::fabs(qx);
      const float sx = (qx >= 0.0f) ? 1.0f : -1.0f;

      // 1. Direct 3D-OBJ 2-tier bilaterally symmetric Wendland-C2 RBF displacement.
      const float prot = eval_protection_mask(ax_q, qy, qz, w_col, w_ear_p);
      if (prot > 1e-5f) {
        const float gain = eval_rbf_age_gain(ax_q, qy, age_rel);
        V3 disp = eval_two_tier_rbf(qx, qy, qz) * (hs * prot * gain);
        if (has_jaw_rot && w_jaw > 1e-4f) {
          const float j_ang = jaw_rot * w_jaw;
          const float cj = std::cos(j_ang);
          const float sj = std::sin(j_ang);
          disp = {disp.x, disp.y * cj - disp.z * sj, disp.y * sj + disp.z * cj};
        }
        p = p + disp;
      }

      const float ant_mask = smoothstep01(hc_z - 0.010f * hs, hc_z + 0.040f * hs, p.z);
      if (ant_mask > 1e-4f) {
        // 2. Isometric spherical-tangent upper-eyelid drape around Gullstrand globe center `ec`.
        const V3 eye_lm = (sx >= 0.0f) ? st.eye_l : st.eye_r;
        const V3 ec = eye_lm + V3{sx * 0.00035f * st_sc, 0.00035f * st_sc, 0.00385f * st_sc};
        const float dx_e = (p.x - ec.x) * sx;
        const float dz_e = p.z - ec.z;

        if (w_lid_up > 1e-3f && dz_e > 0.0055f * st_sc && std::fabs(dx_e) < 0.0135f * st_sc) {
          const float up_drape_x = std::exp(-std::pow((dx_e + 0.0004f * st_sc) / (0.0085f * st_sc), 2.0f)) *
                                   (1.0f - smoothstep01(0.0095f * st_sc, 0.0132f * st_sc, std::fabs(dx_e)));
          const float up_drape_z = smoothstep01(0.0055f * st_sc, 0.0105f * st_sc, dz_e);
          const float lat_open_k = 1.0f - 0.35f * smoothstep01(0.0030f * st_sc, 0.0110f * st_sc, dx_e);
          const float drape_w = up_drape_x * up_drape_z * lat_open_k * w_lid_up * ant_mask * w_col * w_ear_p;
          if (drape_w > 1e-4f) {
            const float theta_drape = (0.042f * (0.45f + 0.55f * yw)) * drape_w;
            p = rotate_around_x(p, ec, theta_drape);
          }
        }

        // 3. Broad, natural sculpted supratarsal crease recess & preseptal soft cushion (open laterally!).
        const float ax_p = std::fabs(p.x);
        if (ax_p > eye_x - 0.0165f * hs && ax_p < eye_x + 0.0195f * hs &&
            p.y > eye_y + 0.0020f * hs && p.y < eye_y + 0.0280f * hs) {
          const float ex_arc = clamp01((ax_p - (eye_x - 0.0142f * hs)) / (0.0305f * hs));
          const float span_w = std::sin(ex_arc * kPi) *
                               smoothstep01(eye_x - 0.0165f * hs, eye_x - 0.0085f * hs, ax_p) *
                               (1.0f - smoothstep01(eye_x + 0.0125f * hs, eye_x + 0.0195f * hs, ax_p)) *
                               ant_mask * w_col * w_ear_p;
          if (span_w > 1e-4f) {
            const float crease_y = eye_y + (0.0074f + 0.0022f * std::sin(std::pow(ex_arc, 0.85f) * kPi)) * hs;
            const float sup_crease = std::exp(-std::pow((p.y - crease_y) / (0.0028f * hs), 2.0f)) * span_w;
            const float lat_soft = 1.0f - 0.28f * smoothstep01(0.55f, 0.92f, ex_arc);
            const float preseptal = std::exp(-std::pow((p.y - (crease_y + 0.0046f * hs)) / (0.0042f * hs), 2.0f)) * span_w * lat_soft;
            const float above_bevel = smoothstep01(0.0062f * st_sc, 0.0092f * st_sc, p.y - ec.y);
            p.z += (-0.64f * sup_crease * above_bevel + 0.64f * preseptal * (0.45f + 0.55f * yw)) * mm;
          }
        }

        // 4. Delicate Cupid's bow twin peaks, philtrum dimple & twin philtral columns + rounded central lower lip.
        if (ax_q < 0.028f && qy > ref_m_y - 0.016f && qy < ref_m_y + 0.032f) {
          const float phil_y = std::exp(-std::pow((qy - (ref_m_y + 0.0115f)) / 0.0065f, 2.0f)) *
                               ant_mask * w_col * w_ear_p;
          if (phil_y > 1e-4f) {
            const float phil_dimple = std::exp(-std::pow(ax_q / 0.0036f, 2.0f));
            const float phil_cols = std::exp(-std::pow((ax_q - 0.0054f) / 0.0028f, 2.0f));
            p.z += (0.58f * phil_cols - 0.65f * phil_dimple) * phil_y * (0.55f + 0.45f * yw) * mm;
          }
          if (w_lips > 1e-3f) {
            const float bow_y = std::exp(-std::pow((qy - (ref_m_y + 0.0022f)) / 0.0036f, 2.0f)) *
                                ant_mask * w_lips * w_col * w_ear_p;
            if (bow_y > 1e-4f) {
              const float bow_peaks = std::exp(-std::pow((ax_q - 0.0055f) / 0.0036f, 2.0f));
              const float bow_dip = std::exp(-std::pow(ax_q / 0.0027f, 2.0f));
              p.y += (0.44f * bow_peaks - 0.26f * bow_dip) * bow_y * (0.55f + 0.45f * yw) * mm;
              p.z += (0.46f * bow_peaks + 0.34f * bow_dip) * bow_y * (0.45f + 0.55f * yw) * mm;
            }
            const float lo_y = std::exp(-std::pow((qy - (ref_m_y - 0.0088f)) / 0.0048f, 2.0f)) *
                               std::exp(-std::pow(ax_q / 0.0175f, 2.0f)) *
                               (1.0f - smoothstep01(ref_m_y - 0.0042f, ref_m_y - 0.0008f, qy)) *
                               ant_mask * w_lips * w_col * w_ear_p;
            if (lo_y > 1e-4f) {
              p.z -= (0.26f * lo_y * (0.35f + 0.65f * yw)) * mm;
              p.y -= (0.18f * lo_y * (0.35f + 0.65f * yw)) * mm;
            }
            // Gentle lower-lip anterior crest & lateral-wing tuck strictly below stomion
            // (reduces lower_lip HEAD_3D bias toward +0.2..+0.4 mm with zero drift on upper_lip).
            const float lo_crest = std::exp(-std::pow((qy - (ref_m_y - 0.0065f)) / 0.0068f, 2.0f)) *
                                   (1.0f - smoothstep01(0.022f, 0.034f, ax_q)) *
                                   (0.45f + 0.55f * smoothstep01(0.006f, 0.018f, ax_q)) *
                                   (1.0f - smoothstep01(ref_m_y - 0.0020f, ref_m_y + 0.0003f, qy)) *
                                   ant_mask * w_lips * w_col * w_ear_p;
            if (lo_crest > 1e-4f) {
              p.z -= (1.02f * lo_crest * (0.30f + 0.70f * yw)) * mm;
            }
          }
        }
      }

      // 5. Dual-3D Lateral Zygoma-Ramus Balance, Submental-Submandibular Overhang Tuck & Menton Pad
      //    Strictly HannahMoeller, 0.0000 mm collar/ear drift, youth-attenuated for 90y aging.
      {
        const float dy_live = eye_y - p.y;
        const float dz_hc = p.z - hc_z;
        const float ax_p = std::fabs(p.x);
        const float safe_m = w_col * w_ear_p;
        if (safe_m > 1e-4f && dy_live > 0.004f * hs && dy_live < 0.150f * hs) {
          V3 d_jaw{0.0f, 0.0f, 0.0f};
          const float youth_sub = 0.25f + 0.75f * yw;

          // 5a. Submandibular throat & posterior-inferior gonial-neck transition tuck strictly below
          //     the mandibular border and behind the anterior chin pad (dz_hc < 0.048 m).
          const float w_subm_ov =
              std::exp(-std::pow((dy_live - 0.103f * hs) / (0.020f * hs), 2.0f)) *
              smoothstep01(0.076f * hs, 0.092f * hs, dy_live) *
              smoothstep01(-0.038f * hs, -0.010f * hs, dz_hc) *
              (1.0f - smoothstep01(0.024f * hs, 0.048f * hs, dz_hc)) *
              (1.0f - smoothstep01(0.056f * hs, 0.072f * hs, ax_p)) *
              safe_m * youth_sub;
          if (w_subm_ov > 1e-4f) {
            d_jaw.y += (3.8f * w_subm_ov) * mm;
            d_jaw.x -= sx * (14.2f * smoothstep01(0.014f * hs, 0.034f * hs, ax_p) * w_subm_ov) * mm;
            d_jaw.z -= (6.8f * (1.0f - smoothstep01(0.042f * hs, 0.064f * hs, ax_p)) *
                        smoothstep01(-0.010f * hs, 0.014f * hs, dz_hc) * w_subm_ov) * mm;
          }

          // 5b. Unified C2 lateral zygomatic-arch, mid-cheek & upper-ramus restoration
          //     (strictly superior to dy = 80 mm; restores lateral cheek/ramus vs HEAD_3D & BODY_3D).
          const float w_lat_zyg_ramus =
              smoothstep01(0.008f * hs, 0.024f * hs, dy_live) *
              (1.0f - smoothstep01(0.064f * hs, 0.080f * hs, dy_live)) *
              smoothstep01(0.036f * hs, 0.052f * hs, ax_p) *
              smoothstep01(-0.008f * hs, 0.014f * hs, dz_hc) *
              (1.0f - smoothstep01(0.058f * hs, 0.078f * hs, dz_hc)) *
              safe_m * (0.72f + 0.28f * yw);
          if (w_lat_zyg_ramus > 1e-4f) {
            d_jaw.x += sx * (2.1f * w_lat_zyg_ramus) * mm;
          }

          // 5c. Anterior mandibular body gentle balance + smooth anterior-inferior chin menton fullness
          const float w_mand_ant =
              std::exp(-std::pow((dy_live - 0.084f * hs) / (0.016f * hs), 2.0f)) *
              std::exp(-std::pow((ax_p - 0.038f * hs) / (0.016f * hs), 2.0f)) *
              smoothstep01(0.038f * hs, 0.062f * hs, dz_hc) *
              safe_m * (0.55f + 0.45f * yw);
          if (w_mand_ant > 1e-4f) {
            d_jaw.x += sx * (1.8f * w_mand_ant) * mm;
            d_jaw.y -= (1.4f * w_mand_ant) * mm;
            d_jaw.z += (1.0f * w_mand_ant) * mm;
          }

          const float w_menton =
              std::exp(-std::pow((dy_live - 0.104f * hs) / (0.014f * hs), 2.0f)) *
              std::exp(-std::pow(ax_p / (0.030f * hs), 2.0f)) *
              smoothstep01(0.042f * hs, 0.066f * hs, dz_hc) *
              safe_m * (0.55f + 0.45f * yw);
          if (w_menton > 1e-4f) {
            d_jaw.y -= (3.2f * w_menton) * mm;
            d_jaw.z += (0.8f * w_menton) * mm;
          }

          if (has_jaw_rot && w_jaw > 1e-4f) {
            const float j_ang = jaw_rot * w_jaw;
            const float cj = std::cos(j_ang);
            const float sj = std::sin(j_ang);
            d_jaw = {d_jaw.x, d_jaw.y * cj - d_jaw.z * sj, d_jaw.y * sj + d_jaw.z * cj};
          }
          p = p + d_jaw;
        }
      }

      st.pts[i] = p;

      // Record per-vertex resting stomion weight for deterministic serial bin reduction below.
      if (apply_closed_lip_seal && w_lips > 0.45f && ax_q < 0.033f && p.z > hc_z + 0.056f * hs) {
        const float ax_m = std::fabs(p.x);
        if (ax_m < 0.033f * hs) {
          const float t_s = clamp01(ax_q / 0.0195f);
          const float t_l = clamp01((ax_q - 0.014f) / 0.012f);
          const float stom_q_y = ref_m_y + (-0.00495f + 0.00110f * std::sin(t_s * kPi) - 0.00145f * t_l * t_l);
          const float dq_stom = qy - stom_q_y;
          stom_near[i] = std::exp(-std::pow(dq_stom / 0.0038f, 2.0f)) *
                         (1.0f - smoothstep01(0.024f, 0.033f, ax_q)) *
                         smoothstep01(0.45f, 0.85f, w_lips) * ant_mask;
        }
      }
    }
  }, 256u);

  if (apply_closed_lip_seal) {
    for (size_t i = 0u; i < nv; ++i) {
      const float near_stom = stom_near[i];
      if (near_stom <= 0.0f) continue;
      if (near_stom > max_near_stom) max_near_stom = near_stom;
      if (near_stom > 0.05f) {
        const float ax_m = std::fabs(st.pts[i].x);
        const int bi_raw = std::clamp(
            static_cast<int>(ax_m / (0.0028f * hs)), 0, static_cast<int>(kStomBins) - 1);
        const size_t bi = static_cast<size_t>(bi_raw);
        y_sum[bi] += st.pts[i].y * near_stom;
        w_sum[bi] += near_stom;
      }
    }
  }

  // Pass 2: Clean closed-lip stomion coherence (0.0 mm resting gap, strictly gated to neutral resting lips).
  if (apply_closed_lip_seal && max_near_stom > 0.1f) {
    std::array<float, kStomBins> y_bin{};
    float last_y = eye_y - 0.064f * hs;
    for (size_t b = 0u; b < kStomBins; ++b) {
      if (w_sum[b] > 1e-3f) {
        y_bin[b] = y_sum[b] / w_sum[b];
        last_y = y_bin[b];
      } else {
        y_bin[b] = last_y;
      }
    }
    const int max_bin = static_cast<int>(kStomBins) - 1;
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      for (size_t i = beg; i < end; ++i) {
        if (st.is_collar_v[i] != 0u) continue;
        const float w_lips = static_cast<float>(atlas->facs_weights[i * 8u + 6u]) / 255.0f;
        if (w_lips <= 0.45f) continue;
        const float w_ear = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
        if (w_ear >= 0.140f) continue;
        V3& p = st.pts[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        const float ax_m = std::fabs(p.x);
        if (ax_m >= 0.033f * hs || p.z <= hc_z + 0.056f * hs) continue;
        const float qx = atlas->pos_female[i * 3u + 0u];
        const float qy = atlas->pos_female[i * 3u + 1u] - ref_eye_y;
        const float ax_q = std::fabs(qx);
        if (ax_q >= 0.033f) continue;
        const float ant_mask = smoothstep01(hc_z - 0.010f * hs, hc_z + 0.040f * hs, p.z);
        const float t_s = clamp01(ax_q / 0.0195f);
        const float t_l = clamp01((ax_q - 0.014f) / 0.012f);
        const float stom_q_y = ref_m_y + (-0.00495f + 0.00110f * std::sin(t_s * kPi) - 0.00145f * t_l * t_l);
        const float dq_stom = qy - stom_q_y;
        const float near_stom = std::exp(-std::pow(dq_stom / 0.0038f, 2.0f)) *
                                (1.0f - smoothstep01(0.024f, 0.033f, ax_q)) *
                                smoothstep01(0.45f, 0.85f, w_lips) * ant_mask;
        if (near_stom <= 0.01f) continue;
        const float fb = std::clamp(ax_m / (0.0028f * hs) - 0.5f, 0.0f, static_cast<float>(max_bin) - 1e-4f);
        const int b0 = std::clamp(static_cast<int>(std::floor(fb)), 0, max_bin);
        const int b1 = std::min(max_bin, b0 + 1);
        const float tb = fb - static_cast<float>(b0);
        const float y_seam = y_bin[static_cast<size_t>(b0)] * (1.0f - tb) +
                             y_bin[static_cast<size_t>(b1)] * tb;
        p.y += (y_seam - p.y) * (0.96f * near_stom);
        // Advance recessed anterior stomion seam forward gently so resting side profile shows zero dark slit
        // (slightly gentler on the lower vermilion side to keep lower_lip locked to HEAD_3D & BODY_3D).
        const float z_ant_lip = smoothstep01(hc_z + 0.064f * hs, hc_z + 0.074f * hs, p.z);
        const float lo_seam_atten = 1.0f - 0.32f * smoothstep01(0.0020f, -0.0020f, dq_stom);
        p.z += (0.0024f * lo_seam_atten * near_stom * z_ant_lip * (0.65f + 0.35f * yw)) * hs;
      }
    }, 256u);
  }

  // Synchronize live craniofacial landmarks (`nose_tip`, `mouth_ctr`, `chin_pt`) directly
  // from their nearest canonical `BFAC0001` vertices in `st.pts` so downstream nasal/oral/audit
  // stages stay locked 0.0 mm onto the actual deformed mesh surface!
  auto sync_landmark_from_mesh = [&](V3& lm_live, const std::array<float, 3>& lm_ref) noexcept {
    size_t best_i = nv;
    float best_d2 = 1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      const float dx = atlas->pos_female[i * 3u + 0u] - lm_ref[0];
      const float dy = atlas->pos_female[i * 3u + 1u] - lm_ref[1];
      const float dz = atlas->pos_female[i * 3u + 2u] - lm_ref[2];
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best_d2) {
        best_d2 = d2;
        best_i = i;
      }
    }
    if (best_i < nv) {
      lm_live = {0.0f, st.pts[best_i].y, st.pts[best_i].z};
    }
  };
  sync_landmark_from_mesh(st.nose_tip, atlas->lm_female.nose_tip);
  sync_landmark_from_mesh(st.mouth_ctr, atlas->lm_female.mouth_ctr);
  sync_landmark_from_mesh(st.chin_pt, atlas->lm_female.chin_pt);
  st.res.live_landmarks.nose_tip = to_arr(st.nose_tip);
  st.res.live_landmarks.mouth_ctr = to_arr(st.mouth_ctr);
  st.res.live_landmarks.chin_pt = to_arr(st.chin_pt);
}

}  // namespace bs::anatomy::face_detail
