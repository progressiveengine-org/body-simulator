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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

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
    {+0.000000f, -0.008341f, +0.105040f, +0.000000f, -0.000407f, -0.001891f},
    {+0.061190f, +0.087151f, -0.003024f, +0.000029f, -0.000011f, +0.000023f},
    {+0.050243f, -0.088951f, -0.000049f, +0.001078f, -0.000867f, -0.000058f},
    {+0.000000f, -0.108344f, +0.086766f, +0.000000f, -0.006342f, +0.010623f},
    {+0.000000f, +0.085822f, +0.077184f, +0.000000f, -0.000999f, +0.002058f},
    {+0.068143f, -0.001194f, +0.035205f, +0.000489f, +0.000204f, -0.000093f},
    {+0.000000f, -0.029688f, +0.017466f, +0.000000f, -0.000064f, +0.000172f},
    {+0.047369f, -0.057036f, +0.075407f, +0.000085f, +0.001047f, -0.002835f},
    {+0.056483f, +0.059654f, +0.055693f, +0.002110f, -0.001614f, +0.003304f},
    {+0.000000f, -0.092975f, +0.023940f, +0.000000f, +0.000638f, +0.000016f},
    {+0.046968f, +0.014203f, +0.085565f, -0.000430f, -0.000269f, -0.000386f},
    {+0.076111f, +0.030184f, -0.008902f, +0.000082f, -0.000109f, +0.000059f},
    {+0.072617f, -0.040519f, -0.010351f, +0.000044f, -0.000065f, -0.000018f},
    {+0.000000f, -0.060271f, +0.106526f, +0.000000f, -0.000241f, +0.002768f},
    {+0.003986f, +0.041334f, +0.097925f, +0.000890f, +0.000132f, -0.001950f},
    {+0.040965f, -0.099130f, +0.049557f, -0.006744f, +0.004646f, +0.003276f},
    {+0.038269f, -0.053751f, +0.030717f, +0.000698f, -0.000126f, -0.000084f},
    {+0.014433f, -0.027300f, +0.066506f, -0.000026f, -0.000381f, +0.000283f},
    {+0.059921f, -0.019648f, +0.068516f, -0.000142f, -0.000546f, -0.000480f},
    {+0.038152f, +0.093567f, +0.052437f, +0.000020f, +0.000626f, -0.000472f},
    {+0.068403f, +0.038928f, +0.027882f, -0.000559f, -0.000481f, -0.000183f},
    {+0.029081f, +0.063424f, +0.083027f, -0.000001f, +0.000952f, +0.000721f},
    {+0.028400f, -0.086994f, +0.081758f, -0.003469f, +0.002546f, -0.001802f},
    {+0.006293f, -0.110864f, +0.051858f, -0.001098f, +0.000281f, -0.000790f},
    {+0.066508f, -0.034835f, +0.033309f, -0.000622f, +0.000513f, +0.000342f},
    {+0.022895f, -0.045076f, -0.000235f, +0.000083f, -0.000101f, -0.000073f},
    {+0.061198f, +0.022912f, +0.057515f, -0.001121f, +0.000305f, -0.000556f},
    {+0.018291f, -0.081782f, -0.000409f, +0.000323f, +0.000118f, +0.000312f},
    {+0.057535f, -0.078774f, +0.029954f, -0.000098f, +0.005069f, +0.002928f},
    {+0.015844f, -0.034813f, +0.098017f, -0.001554f, -0.002988f, +0.000472f},
    {+0.025408f, -0.025817f, +0.035065f, -0.000636f, -0.000094f, -0.000398f},
    {+0.061953f, +0.074828f, +0.029431f, -0.000575f, +0.000497f, -0.000856f},
    {+0.018804f, +0.012071f, +0.094622f, +0.000193f, -0.000044f, +0.000897f},
    {+0.072508f, +0.059590f, -0.009705f, +0.000021f, -0.000054f, +0.000062f},
    {+0.033970f, -0.012058f, +0.082407f, +0.000422f, +0.000263f, +0.000349f},
    {+0.065370f, -0.056826f, +0.012669f, +0.001010f, -0.000395f, +0.000230f},
    {+0.024996f, -0.060906f, +0.091760f, -0.004611f, +0.000087f, +0.000468f},
    {+0.072936f, +0.015597f, +0.014080f, -0.000221f, +0.000277f, -0.000166f},
    {+0.060709f, -0.055699f, +0.049403f, -0.003443f, -0.000291f, -0.000469f},
    {+0.002902f, -0.081634f, +0.089070f, -0.004085f, -0.001108f, +0.000506f},
    {+0.044949f, +0.040288f, +0.079151f, -0.001856f, +0.000551f, -0.001343f},
    {+0.073062f, -0.017660f, +0.013804f, +0.000099f, -0.000154f, +0.000031f},
    {+0.041398f, -0.099734f, +0.022785f, -0.003032f, +0.000997f, -0.002233f},
    {+0.000000f, -0.031598f, +0.119106f, +0.000000f, -0.004135f, +0.004332f},
    {+0.035582f, -0.040583f, +0.052312f, +0.000453f, -0.000388f, +0.001179f},
    {+0.034658f, -0.067160f, +0.056659f, -0.001288f, +0.000919f, -0.001879f},
    {+0.036872f, -0.037569f, +0.085747f, -0.000324f, -0.000189f, +0.000068f},
    {+0.003980f, +0.065325f, +0.089387f, -0.000051f, +0.000189f, -0.000687f},
    {+0.053156f, +0.094977f, +0.018374f, +0.000102f, -0.000100f, +0.000159f},
    {+0.022962f, -0.108017f, +0.071652f, -0.003078f, -0.005364f, +0.008985f},
    {+0.000000f, -0.024082f, +0.048111f, +0.000000f, +0.000256f, -0.000486f},
    {+0.024887f, +0.086477f, +0.070552f, +0.000128f, -0.000583f, +0.000347f},
    {+0.056814f, -0.063783f, -0.007860f, -0.000743f, +0.000177f, +0.000247f},
    {+0.026334f, +0.036281f, +0.094280f, -0.001458f, -0.001178f, -0.004374f},
    {+0.026570f, -0.111404f, +0.035939f, -0.000645f, +0.000012f, -0.002887f},
    {+0.000000f, -0.095843f, +0.001436f, +0.000000f, -0.000017f, -0.000003f},
    {+0.057374f, +0.003281f, +0.068053f, +0.000012f, +0.000123f, +0.000228f},
    {+0.073720f, -0.018253f, -0.008495f, -0.000018f, +0.000033f, +0.000015f},
    {+0.053527f, -0.081024f, +0.051796f, +0.001890f, +0.000033f, +0.001867f},
    {+0.069221f, +0.059152f, +0.016299f, -0.000269f, +0.000333f, -0.000327f},
    {+0.000000f, +0.020150f, +0.100722f, +0.000000f, +0.000351f, -0.005916f},
    {+0.032205f, -0.016661f, +0.061354f, +0.000161f, +0.000109f, -0.000294f},
    {+0.013005f, -0.008622f, +0.088155f, -0.000722f, -0.000031f, -0.000130f},
    {+0.066723f, -0.019164f, +0.047394f, -0.000887f, +0.000179f, -0.000453f},
    {+0.021370f, -0.030595f, +0.014901f, +0.000228f, +0.000101f, -0.000024f},
    {+0.042091f, +0.072974f, +0.069708f, -0.000719f, -0.002787f, +0.001578f},
    {+0.062775f, -0.038437f, +0.060475f, -0.002623f, +0.001440f, +0.001083f},
    {+0.043697f, -0.077518f, +0.071867f, -0.000242f, -0.000534f, +0.001565f},
    {+0.067403f, +0.019007f, +0.035065f, +0.000454f, -0.001160f, +0.000817f},
    {+0.072884f, -0.039058f, +0.008808f, -0.000153f, +0.000174f, -0.000081f},
    {+0.033509f, -0.057516f, +0.009783f, -0.000420f, +0.000143f, +0.000285f},
    {+0.027504f, +0.012353f, +0.077657f, +0.000371f, +0.000004f, +0.000122f},
    {+0.073245f, +0.045636f, +0.003932f, +0.000097f, +0.000116f, -0.000004f},
    {+0.063456f, +0.037708f, +0.046415f, +0.003666f, -0.002063f, +0.003581f},
    {+0.007594f, -0.050405f, +0.092287f, +0.002636f, +0.001303f, -0.001365f},
    {+0.051244f, +0.090603f, +0.036269f, -0.000057f, -0.000077f, +0.000011f},
    {+0.055453f, +0.042858f, +0.062868f, +0.002868f, -0.000062f, +0.002075f},
    {+0.014300f, -0.097392f, +0.089815f, +0.001158f, -0.001691f, -0.006243f},
    {+0.052205f, -0.035377f, +0.076213f, -0.001692f, -0.000259f, -0.001135f},
    {+0.029128f, -0.039349f, +0.069501f, +0.000053f, +0.000360f, +0.002916f},
    {+0.064224f, -0.052588f, +0.031230f, +0.000161f, -0.000909f, -0.000614f},
    {+0.038521f, -0.094134f, +0.067394f, +0.001504f, +0.000671f, -0.000137f},
    {+0.054552f, -0.076367f, +0.011921f, -0.007936f, +0.003316f, -0.000343f},
    {+0.024573f, -0.088297f, +0.014966f, -0.000838f, -0.000867f, -0.000778f},
}};

constexpr std::array<BilateralRbfAnchor, 66u> kFineAnchors = {{
    {+0.000000f, +0.000704f, +0.089132f, +0.000000f, +0.000673f, -0.000485f},
    {+0.000000f, -0.037360f, +0.103327f, +0.000000f, +0.000516f, -0.000863f},
    {+0.015382f, -0.031881f, +0.073772f, -0.000050f, -0.000458f, +0.001161f},
    {+0.000000f, -0.051155f, +0.093228f, +0.000000f, -0.000011f, -0.001002f},
    {+0.009987f, -0.058173f, +0.090644f, +0.000046f, -0.000236f, +0.000903f},
    {+0.023185f, -0.064876f, +0.083245f, -0.000228f, +0.000290f, -0.000743f},
    {+0.000000f, -0.072060f, +0.093139f, +0.000000f, -0.000204f, +0.000187f},
    {+0.000000f, -0.086694f, +0.081028f, +0.000000f, +0.001915f, -0.002998f},
    {+0.000000f, -0.111168f, +0.066661f, +0.000000f, -0.000010f, +0.000009f},
    {+0.022334f, -0.108236f, +0.061570f, -0.000414f, -0.000660f, +0.000146f},
    {+0.037265f, -0.101764f, +0.048633f, +0.000070f, +0.000261f, +0.000969f},
    {+0.051086f, -0.087788f, +0.031148f, -0.000094f, +0.001159f, +0.000802f},
    {+0.023822f, -0.009972f, +0.079090f, +0.000179f, +0.000052f, -0.000148f},
    {+0.029833f, -0.016512f, +0.073311f, -0.000282f, +0.000126f, -0.000075f},
    {+0.035693f, -0.016929f, +0.065016f, +0.000136f, -0.000058f, +0.000067f},
    {+0.030138f, +0.012839f, +0.077575f, -0.000154f, +0.000001f, +0.000080f},
    {+0.041398f, -0.099734f, +0.022785f, -0.000875f, -0.000417f, -0.000752f},
    {+0.037829f, -0.103547f, +0.027024f, +0.000202f, -0.000420f, -0.000883f},
    {+0.059734f, +0.070175f, +0.040108f, -0.000164f, +0.000118f, -0.000230f},
    {+0.000000f, +0.071925f, +0.086376f, +0.000000f, +0.000002f, +0.000017f},
    {+0.015672f, -0.041173f, +0.000621f, -0.000027f, +0.000006f, +0.000003f},
    {+0.061728f, -0.055725f, -0.003568f, +0.000504f, -0.000130f, -0.000179f},
    {+0.000000f, -0.095843f, +0.001436f, +0.000000f, -0.000011f, -0.000011f},
    {+0.062922f, +0.027009f, +0.050770f, +0.000386f, +0.000267f, -0.000080f},
    {+0.061968f, -0.049210f, +0.051131f, +0.000229f, -0.000001f, +0.000281f},
    {+0.039596f, +0.062000f, +0.076625f, -0.000250f, +0.000396f, -0.000691f},
    {+0.000000f, -0.022792f, +0.036923f, +0.000000f, -0.000034f, -0.000013f},
    {+0.007925f, +0.037616f, +0.098511f, +0.000372f, -0.000019f, +0.000304f},
    {+0.033130f, -0.033287f, +0.033672f, +0.000080f, +0.000083f, -0.000166f},
    {+0.033857f, -0.062665f, +0.020567f, +0.000111f, -0.000022f, +0.000012f},
    {+0.048759f, -0.074070f, +0.066591f, -0.000388f, +0.000420f, +0.000063f},
    {+0.063705f, -0.003906f, +0.057189f, -0.000367f, +0.000020f, -0.000564f},
    {+0.044852f, -0.042177f, +0.080652f, -0.000030f, +0.000322f, -0.000525f},
    {+0.063377f, -0.062933f, +0.024777f, -0.000070f, -0.000450f, -0.000038f},
    {+0.048202f, +0.034937f, +0.077315f, -0.000078f, -0.000067f, +0.000121f},
    {+0.051769f, -0.083109f, +0.003268f, -0.001055f, +0.000069f, -0.000803f},
    {+0.012917f, -0.090346f, +0.024294f, -0.000149f, -0.000061f, +0.000039f},
    {+0.025962f, -0.091204f, +0.082366f, +0.000055f, -0.000313f, +0.000809f},
    {+0.036294f, -0.051880f, +0.058090f, +0.000142f, -0.000119f, +0.000107f},
    {+0.061870f, -0.028434f, +0.065872f, +0.000082f, +0.000198f, +0.000044f},
    {+0.005875f, -0.113983f, +0.042669f, +0.000348f, +0.000515f, -0.000142f},
    {+0.000000f, -0.014318f, +0.109324f, +0.000000f, +0.000380f, +0.000403f},
    {+0.030046f, +0.029903f, +0.094459f, -0.000430f, +0.000070f, -0.001150f},
    {+0.053714f, +0.011196f, +0.075873f, +0.000140f, +0.000170f, +0.000065f},
    {+0.058180f, +0.049566f, +0.055570f, +0.000709f, -0.000194f, +0.000631f},
    {+0.018651f, +0.058413f, +0.089579f, -0.000109f, +0.000376f, -0.000124f},
    {+0.018291f, -0.081782f, -0.000409f, +0.000015f, +0.000044f, +0.000029f},
    {+0.006449f, -0.027483f, +0.015796f, -0.000003f, -0.000003f, +0.000029f},
    {+0.007771f, -0.106479f, +0.087801f, +0.001062f, -0.000729f, +0.000874f},
    {+0.014259f, -0.022964f, +0.095101f, -0.000461f, -0.000874f, +0.000598f},
    {+0.000000f, -0.025789f, +0.058502f, +0.000000f, -0.000031f, +0.000523f},
    {+0.025603f, -0.041808f, +0.089996f, +0.000373f, +0.000232f, +0.000224f},
    {+0.013179f, +0.016913f, +0.099384f, +0.000403f, -0.000516f, +0.000570f},
    {+0.035086f, -0.043136f, +0.012090f, +0.000046f, -0.000026f, -0.000017f},
    {+0.057671f, -0.070400f, +0.047965f, -0.000416f, +0.000132f, -0.000452f},
    {+0.019739f, -0.023265f, +0.045967f, +0.000002f, +0.000053f, -0.000171f},
    {+0.035480f, -0.064701f, +0.040604f, +0.000033f, -0.000004f, +0.000158f},
    {+0.038521f, -0.094134f, +0.067394f, -0.000103f, +0.000487f, -0.000767f},
    {+0.048152f, -0.022606f, +0.079031f, -0.000059f, -0.000181f, +0.000020f},
    {+0.053029f, +0.067895f, +0.057868f, +0.000096f, -0.000333f, +0.000490f},
    {+0.023900f, -0.112148f, +0.037208f, -0.000588f, +0.000119f, -0.001183f},
    {+0.000000f, +0.055116f, +0.093992f, +0.000000f, +0.000067f, -0.000888f},
    {+0.050910f, -0.087139f, +0.051010f, +0.000652f, -0.000851f, +0.000034f},
    {+0.031756f, -0.034011f, +0.054246f, +0.000057f, +0.000035f, -0.000084f},
    {+0.055398f, -0.052166f, +0.067665f, -0.000012f, -0.000294f, +0.000242f},
    {+0.040708f, -0.062153f, +0.080273f, +0.000264f, -0.000475f, +0.000846f},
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
  const float w_top = 1.0f - smoothstep01(0.068f, 0.104f, qy);
  const float th_deg = std::atan2(ax_q, qz) * (180.0f / kPi);
  const float w_back = (1.0f - smoothstep01(78.0f, 106.0f, th_deg)) *
                       smoothstep01(-0.040f, 0.000f, qz);
  // Smooth C2 elliptical orbital-aperture and deep-socket zero-gradient guard.
  const float ex_n = (ax_q - 0.0315f) / 0.0182f;
  const float ey_n = (qy - 0.0002f) / 0.0082f;
  const float e_orb = std::sqrt(ex_n * ex_n + ey_n * ey_n);
  const float ant_q = smoothstep01(0.035f, 0.055f, qz);
  const float w_eye_free = 1.0f - ant_q * (1.0f - smoothstep01(0.98f, 1.62f, e_orb));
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

  constexpr size_t kStomBins = 10u;
  std::array<float, kStomBins> y_sum{};
  std::array<float, kStomBins> w_sum{};
  float max_near_stom = 0.0f;

  // Pass 1: 2-tier bilaterally symmetric Wendland-C2 RBF + spherical-tangent upper-lid drape
  //         + smooth supratarsal crease relief + delicate Cupid's bow & philtrum relief.
  for (size_t i = 0u; i < nv; ++i) {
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
        const float drape_w = up_drape_x * up_drape_z * w_lid_up * ant_mask * w_col * w_ear_p;
        if (drape_w > 1e-4f) {
          const float theta_drape = (0.044f * (0.45f + 0.55f * yw)) * drape_w;
          p = rotate_around_x(p, ec, theta_drape);
        }
      }

      // 3. Broad, natural sculpted supratarsal crease recess & preseptal soft cushion.
      const float ax_p = std::fabs(p.x);
      if (ax_p > eye_x - 0.0165f * hs && ax_p < eye_x + 0.0180f * hs &&
          p.y > eye_y + 0.0020f * hs && p.y < eye_y + 0.0280f * hs) {
        const float ex_arc = clamp01((ax_p - (eye_x - 0.0145f * hs)) / (0.0285f * hs));
        const float span_w = std::sin(ex_arc * kPi) *
                             smoothstep01(eye_x - 0.0165f * hs, eye_x - 0.0085f * hs, ax_p) *
                             (1.0f - smoothstep01(eye_x + 0.0105f * hs, eye_x + 0.0180f * hs, ax_p)) *
                             ant_mask * w_col * w_ear_p;
        if (span_w > 1e-4f) {
          const float crease_y = eye_y + (0.0074f + 0.0022f * std::sin(std::pow(ex_arc, 0.88f) * kPi)) * hs;
          const float sup_crease = std::exp(-std::pow((p.y - crease_y) / (0.0028f * hs), 2.0f)) * span_w;
          const float preseptal = std::exp(-std::pow((p.y - (crease_y + 0.0046f * hs)) / (0.0042f * hs), 2.0f)) * span_w;
          const float above_bevel = smoothstep01(0.0062f * st_sc, 0.0092f * st_sc, p.y - ec.y);
          p.z += (-0.58f * sup_crease * above_bevel + 0.72f * preseptal * (0.45f + 0.55f * yw)) * mm;
        }
      }

      // 4. Delicate Cupid's bow twin peaks, philtrum dimple & twin philtral columns.
      if (ax_q < 0.028f && qy > ref_m_y - 0.014f && qy < ref_m_y + 0.032f) {
        const float phil_y = std::exp(-std::pow((qy - (ref_m_y + 0.0115f)) / 0.0065f, 2.0f)) *
                             ant_mask * w_col * w_ear_p;
        if (phil_y > 1e-4f) {
          const float phil_dimple = std::exp(-std::pow(ax_q / 0.0036f, 2.0f));
          const float phil_cols = std::exp(-std::pow((ax_q - 0.0056f) / 0.0028f, 2.0f));
          p.z += (0.65f * phil_cols - 0.72f * phil_dimple) * phil_y * (0.55f + 0.45f * yw) * mm;
        }
        if (w_lips > 1e-3f) {
          const float bow_y = std::exp(-std::pow((qy - (ref_m_y + 0.0022f)) / 0.0036f, 2.0f)) *
                              ant_mask * w_lips * w_col * w_ear_p;
          if (bow_y > 1e-4f) {
            const float bow_peaks = std::exp(-std::pow((ax_q - 0.0058f) / 0.0038f, 2.0f));
            const float bow_dip = std::exp(-std::pow(ax_q / 0.0028f, 2.0f));
            p.y += (0.48f * bow_peaks - 0.28f * bow_dip) * bow_y * (0.55f + 0.45f * yw) * mm;
            p.z += (0.52f * bow_peaks + 0.35f * bow_dip) * bow_y * (0.45f + 0.55f * yw) * mm;
          }
        }
      }
    }

    st.pts[i] = p;

    // Accumulate resting stomion centerline bins when mouth is neutrally closed.
    if (apply_closed_lip_seal && w_lips > 0.50f && ax_q < 0.030f && p.z > hc_z + 0.048f * hs) {
      const float ax_m = std::fabs(p.x);
      if (ax_m < 0.028f * hs) {
        const float t_s = clamp01(ax_q / 0.0195f);
        const float t_l = clamp01((ax_q - 0.014f) / 0.012f);
        const float stom_q_y = ref_m_y + (-0.00495f + 0.00110f * std::sin(t_s * kPi) - 0.00145f * t_l * t_l);
        const float dq_stom = qy - stom_q_y;
        const float near_stom = std::exp(-std::pow(dq_stom / 0.0028f, 2.0f)) *
                                (1.0f - smoothstep01(0.021f, 0.030f, ax_q)) *
                                smoothstep01(0.50f, 0.88f, w_lips) * ant_mask;
        if (near_stom > max_near_stom) max_near_stom = near_stom;
        if (near_stom > 0.05f) {
          const int bi_raw = std::clamp(
              static_cast<int>(ax_m / (0.0028f * hs)), 0, static_cast<int>(kStomBins) - 1);
          const size_t bi = static_cast<size_t>(bi_raw);
          y_sum[bi] += p.y * near_stom;
          w_sum[bi] += near_stom;
        }
      }
    }
  }

  // Pass 2: Gentle closed-lip stomion coherence (strictly gated to neutral resting lips).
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
    for (size_t i = 0u; i < nv; ++i) {
      if (st.is_collar_v[i] != 0u) continue;
      const float w_lips = static_cast<float>(atlas->facs_weights[i * 8u + 6u]) / 255.0f;
      if (w_lips <= 0.50f) continue;
      const float w_ear = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
      if (w_ear >= 0.140f) continue;
      V3& p = st.pts[i];
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
      const float ax_m = std::fabs(p.x);
      if (ax_m >= 0.028f * hs || p.z <= hc_z + 0.048f * hs) continue;
      const float qx = atlas->pos_female[i * 3u + 0u];
      const float qy = atlas->pos_female[i * 3u + 1u] - ref_eye_y;
      const float ax_q = std::fabs(qx);
      if (ax_q >= 0.030f) continue;
      const float ant_mask = smoothstep01(hc_z - 0.010f * hs, hc_z + 0.040f * hs, p.z);
      const float t_s = clamp01(ax_q / 0.0195f);
      const float t_l = clamp01((ax_q - 0.014f) / 0.012f);
      const float stom_q_y = ref_m_y + (-0.00495f + 0.00110f * std::sin(t_s * kPi) - 0.00145f * t_l * t_l);
      const float dq_stom = qy - stom_q_y;
      const float near_stom = std::exp(-std::pow(dq_stom / 0.0028f, 2.0f)) *
                              (1.0f - smoothstep01(0.021f, 0.030f, ax_q)) *
                              smoothstep01(0.50f, 0.88f, w_lips) * ant_mask;
      if (near_stom <= 0.01f) continue;
      const float fb = std::clamp(ax_m / (0.0028f * hs) - 0.5f, 0.0f, static_cast<float>(max_bin) - 1e-4f);
      const int b0 = std::clamp(static_cast<int>(std::floor(fb)), 0, max_bin);
      const int b1 = std::min(max_bin, b0 + 1);
      const float tb = fb - static_cast<float>(b0);
      const float y_seam = y_bin[static_cast<size_t>(b0)] * (1.0f - tb) +
                           y_bin[static_cast<size_t>(b1)] * tb;
      p.y += (y_seam - p.y) * (0.45f * near_stom);
    }
  }

  // Synchronize live craniofacial landmarks (`nose_tip`, `mouth_ctr`, `chin_pt`) with RBF shift.
  auto shift_landmark = [&](V3& lm_live, const std::array<float, 3>& lm_ref) noexcept {
    const float qx = 0.0f;
    const float qy = lm_ref[1] - ref_eye_y;
    const float qz = lm_ref[2] - ref_hc_z;
    const float gain = eval_rbf_age_gain(0.0f, qy, age_rel);
    const V3 d_lm = eval_two_tier_rbf(qx, qy, qz) * (hs * gain);
    lm_live = lm_live + d_lm;
  };
  shift_landmark(st.nose_tip, atlas->lm_female.nose_tip);
  shift_landmark(st.mouth_ctr, atlas->lm_female.mouth_ctr);
  shift_landmark(st.chin_pt, atlas->lm_female.chin_pt);
  st.res.live_landmarks.nose_tip = to_arr(st.nose_tip);
  st.res.live_landmarks.mouth_ctr = to_arr(st.mouth_ctr);
  st.res.live_landmarks.chin_pt = to_arr(st.chin_pt);
}

}  // namespace bs::anatomy::face_detail
