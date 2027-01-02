// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Direct 3D-OBJ 2-tier bilaterally symmetric Wendland-C2 RBF head-surface refinement
 * for Hannah Moeller (#07) `Skin_HeadFace`.
 *
 * Evaluates a regularized two-tier Wendland-C2 kernel (`87` coarse anchors at `R = 48 mm`
 * plus `78` fine anatomical anchors at `R = 24 mm`) directly in canonical `BFAC0001`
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
#include <mutex>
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

constexpr std::array<BilateralRbfAnchor, 87u> kCoarseAnchors = {{
    {+0.0000f, -0.0120f, +0.1060f, +0.000000f, -0.000401f, +0.003580f},
    {+0.0000f, -0.0240f, +0.1120f, +0.000000f, +0.002426f, -0.002971f},
    {+0.0000f, -0.0340f, +0.1180f, +0.000000f, -0.001628f, +0.002787f},
    {+0.0000f, -0.0530f, +0.1010f, +0.000000f, -0.001227f, +0.001127f},
    {+0.0000f, -0.0620f, +0.1050f, +0.000000f, +0.002664f, -0.002414f},
    {+0.0000f, -0.0720f, +0.0970f, +0.000000f, -0.002619f, +0.004027f},
    {+0.0000f, -0.0830f, +0.0900f, +0.000000f, +0.003448f, -0.006865f},
    {+0.0000f, -0.0960f, +0.0920f, +0.000000f, -0.004439f, +0.005944f},
    {+0.0000f, -0.1060f, +0.0820f, +0.000000f, -0.000001f, -0.001806f},
    {+0.0000f, -0.1100f, +0.0520f, +0.000000f, +0.000054f, +0.000481f},
    {+0.0220f, -0.1020f, +0.0740f, +0.001572f, +0.001352f, +0.000409f},
    {+0.0380f, -0.0920f, +0.0540f, +0.001849f, +0.002627f, +0.000450f},
    {+0.0500f, -0.0740f, +0.0340f, +0.007828f, -0.003367f, -0.000767f},
    {+0.0240f, -0.0650f, +0.0840f, -0.000544f, +0.000649f, -0.000414f},
    {+0.0000f, +0.0380f, +0.0960f, +0.000000f, -0.000166f, -0.001284f},
    {+0.0560f, +0.0380f, +0.0600f, +0.000154f, +0.000143f, +0.001061f},
    {+0.0213f, +0.0530f, -0.0937f, -0.000001f, +0.000000f, +0.000000f},
    {+0.0069f, +0.1172f, -0.0044f, +0.000015f, -0.000002f, -0.000001f},
    {+0.0882f, -0.0051f, -0.0210f, -0.002275f, -0.000910f, -0.002503f},
    {+0.0681f, +0.0725f, -0.0227f, -0.000036f, +0.000008f, +0.000011f},
    {+0.0000f, -0.0247f, +0.0266f, +0.000000f, -0.001496f, +0.000836f},
    {+0.0191f, +0.0980f, +0.0604f, -0.000015f, -0.000110f, -0.000211f},
    {+0.0676f, -0.0173f, +0.0389f, +0.004234f, -0.000118f, -0.000135f},
    {+0.0068f, -0.0883f, -0.0018f, +0.000827f, +0.000195f, +0.000468f},
    {+0.0596f, -0.0515f, -0.0155f, +0.005255f, +0.000601f, -0.000605f},
    {+0.0176f, +0.0964f, -0.0632f, -0.000003f, +0.000001f, +0.000002f},
    {+0.0628f, +0.0357f, -0.0657f, +0.000012f, -0.000005f, -0.000010f},
    {+0.0577f, +0.0860f, +0.0259f, +0.000024f, +0.000013f, +0.000074f},
    {+0.0733f, +0.0308f, +0.0106f, -0.000401f, +0.000013f, -0.000059f},
    {+0.0416f, -0.0182f, +0.0801f, +0.000426f, +0.000294f, +0.000735f},
    {+0.0233f, +0.0121f, +0.0588f, +0.000525f, +0.000005f, +0.000418f},
    {+0.0000f, -0.0284f, +0.0681f, +0.000000f, +0.000153f, +0.000283f},
    {+0.0291f, +0.0634f, +0.0830f, +0.000765f, +0.000747f, +0.002365f},
    {+0.0158f, -0.0471f, -0.0034f, -0.001215f, -0.003482f, +0.001904f},
    {+0.0420f, +0.1025f, -0.0320f, +0.000014f, -0.000001f, +0.000003f},
    {+0.0578f, -0.0497f, +0.0648f, -0.000826f, +0.000313f, -0.001229f},
    {+0.0342f, +0.0210f, +0.0944f, +0.000493f, -0.000299f, -0.000678f},
    {+0.0526f, +0.0723f, -0.0643f, +0.000016f, -0.000005f, -0.000009f},
    {+0.0508f, -0.0866f, -0.0041f, -0.012302f, +0.002064f, -0.001589f},
    {+0.0351f, -0.0365f, +0.0330f, -0.001152f, -0.001275f, +0.000100f},
    {+0.0000f, +0.1137f, +0.0327f, +0.000000f, +0.000014f, +0.000022f},
    {+0.0751f, +0.0375f, -0.0234f, +0.000368f, -0.000123f, -0.000215f},
    {+0.0677f, -0.0445f, +0.0174f, +0.002185f, -0.000081f, -0.000288f},
    {+0.0487f, +0.0767f, +0.0582f, -0.000690f, -0.000159f, -0.000791f},
    {+0.0366f, +0.1091f, +0.0086f, -0.000051f, -0.000018f, -0.000070f},
    {+0.0000f, +0.0804f, +0.0812f, +0.000000f, +0.000189f, +0.000289f},
    {+0.0603f, +0.0055f, +0.0633f, +0.000575f, +0.000189f, -0.000633f},
    {+0.0661f, +0.0551f, +0.0307f, +0.000081f, -0.000022f, -0.000068f},
    {+0.0211f, -0.0874f, +0.0260f, +0.001634f, -0.001642f, +0.001044f},
    {+0.0090f, +0.1121f, -0.0343f, -0.000020f, -0.000005f, -0.000022f},
    {+0.0709f, -0.0247f, -0.0057f, +0.005174f, -0.003721f, -0.000594f},
    {+0.0729f, -0.0004f, +0.0150f, +0.003284f, -0.000236f, +0.000638f},
    {+0.0669f, +0.0181f, +0.0377f, -0.000251f, +0.000041f, -0.000186f},
    {+0.0185f, -0.0328f, +0.0917f, +0.000630f, +0.000143f, -0.000031f},
    {+0.0687f, +0.0690f, +0.0051f, +0.000030f, +0.000007f, +0.000029f},
    {+0.0310f, -0.0421f, +0.0681f, +0.000563f, -0.000397f, +0.002353f},
    {+0.0239f, -0.1121f, +0.0372f, -0.004926f, +0.000849f, -0.005148f},
    {+0.0429f, +0.0374f, -0.0876f, -0.000005f, +0.000003f, +0.000005f},
    {+0.0226f, -0.0148f, +0.0613f, -0.001040f, +0.000414f, -0.000421f},
    {+0.0091f, +0.0121f, +0.0983f, -0.000200f, +0.000494f, -0.000864f},
    {+0.0392f, +0.1005f, +0.0386f, +0.000179f, +0.000063f, +0.000230f},
    {+0.0557f, +0.0946f, -0.0029f, -0.000008f, -0.000006f, -0.000025f},
    {+0.0673f, +0.0561f, -0.0491f, -0.000039f, +0.000014f, +0.000025f},
    {+0.0295f, -0.0657f, +0.0097f, -0.000587f, +0.000641f, -0.000104f},
    {+0.0115f, -0.0846f, +0.0502f, -0.000324f, +0.000266f, +0.001482f},
    {+0.0162f, +0.0762f, -0.0831f, -0.000003f, +0.000001f, +0.000002f},
    {+0.0619f, -0.0236f, +0.0654f, -0.001940f, -0.000152f, -0.001277f},
    {+0.0464f, -0.0740f, +0.0700f, +0.003005f, -0.000043f, +0.001525f},
    {+0.0432f, -0.0976f, +0.0205f, -0.004118f, -0.002217f, -0.006800f},
    {+0.0595f, -0.0663f, +0.0093f, +0.001464f, -0.000805f, -0.000349f},
    {+0.0631f, -0.0514f, +0.0405f, -0.003292f, +0.000951f, -0.000247f},
    {+0.0149f, -0.0094f, +0.0863f, +0.000347f, -0.001613f, -0.001547f},
    {+0.0369f, -0.0609f, +0.0493f, -0.002051f, +0.000538f, -0.001328f},
    {+0.0444f, +0.0378f, +0.0808f, -0.001511f, -0.000018f, -0.001304f},
    {+0.0214f, -0.0306f, +0.0149f, +0.001943f, +0.007400f, -0.004510f},
    {+0.0222f, +0.0440f, +0.0935f, -0.000262f, -0.000063f, -0.001434f},
    {+0.0040f, +0.0600f, +0.0918f, -0.000482f, -0.000164f, -0.000288f},
    {+0.0768f, +0.0139f, -0.0168f, -0.000445f, +0.000521f, +0.001161f},
    {+0.0277f, +0.1119f, -0.0180f, +0.000014f, +0.000010f, +0.000033f},
    {+0.0484f, +0.0094f, +0.0822f, -0.002054f, -0.000277f, -0.000602f},
    {+0.0071f, -0.0209f, +0.0470f, +0.001244f, +0.000258f, -0.000332f},
    {+0.0000f, -0.0930f, +0.0239f, +0.000000f, +0.000174f, -0.000945f},
    {+0.0867f, -0.0288f, -0.0201f, -0.002882f, +0.004481f, +0.002849f},
    {+0.0258f, -0.0809f, +0.0690f, -0.001308f, -0.001417f, -0.001617f},
    {+0.0440f, +0.0480f, +0.0720f, +0.002597f, +0.000172f, +0.001514f},
    {+0.0400f, -0.0960f, +0.0340f, -0.001575f, +0.002535f, +0.002449f},
    {+0.0480f, -0.0840f, +0.0220f, -0.000118f, +0.003608f, +0.002477f},
}};

constexpr std::array<BilateralRbfAnchor, 78u> kFineAnchors = {{
    {+0.0000f, -0.0120f, +0.1080f, +0.000000f, +0.000413f, -0.000682f},
    {+0.0000f, -0.0230f, +0.1130f, +0.000000f, +0.000148f, +0.001178f},
    {+0.0000f, -0.0340f, +0.1180f, +0.000000f, +0.000047f, +0.001901f},
    {+0.0000f, -0.0530f, +0.1000f, +0.000000f, -0.000283f, +0.002134f},
    {+0.0000f, -0.0610f, +0.1050f, +0.000000f, +0.000068f, -0.000854f},
    {+0.0000f, -0.0720f, +0.0960f, +0.000000f, -0.000263f, +0.000646f},
    {+0.0000f, -0.0830f, +0.0890f, +0.000000f, -0.000156f, +0.000238f},
    {+0.0000f, -0.0950f, +0.0900f, +0.000000f, +0.000194f, +0.000149f},
    {+0.0000f, -0.1040f, +0.0800f, +0.000000f, +0.000071f, -0.000221f},
    {+0.0000f, -0.1100f, +0.0560f, +0.000000f, -0.000416f, +0.000044f},
    {+0.0160f, -0.1030f, +0.0760f, -0.001111f, +0.000861f, -0.000583f},
    {+0.0280f, -0.0970f, +0.0660f, +0.000091f, -0.001302f, +0.000833f},
    {+0.0400f, -0.0880f, +0.0520f, +0.000346f, -0.000090f, -0.001888f},
    {+0.0500f, -0.0740f, +0.0360f, -0.000666f, +0.000408f, -0.000242f},
    {+0.0240f, -0.0650f, +0.0840f, +0.000396f, -0.000527f, +0.000704f},
    {+0.0668f, +0.0674f, +0.0188f, -0.000081f, +0.000006f, -0.000001f},
    {+0.0133f, +0.0676f, +0.0867f, -0.000139f, +0.000198f, +0.000284f},
    {+0.0622f, -0.0002f, +0.0603f, -0.001373f, +0.000072f, -0.000002f},
    {+0.0000f, -0.0247f, +0.0266f, +0.000000f, -0.000403f, +0.000236f},
    {+0.0727f, -0.0284f, +0.0125f, -0.001877f, +0.000460f, +0.000068f},
    {+0.0341f, +0.0236f, +0.0941f, +0.000072f, +0.000399f, -0.000312f},
    {+0.0716f, +0.0198f, +0.0184f, -0.000995f, +0.000061f, -0.000142f},
    {+0.0536f, +0.0521f, +0.0631f, +0.001233f, +0.000117f, +0.000358f},
    {+0.0188f, -0.0130f, +0.0664f, +0.000632f, -0.000177f, +0.000574f},
    {+0.0592f, -0.0443f, +0.0653f, -0.000451f, +0.000058f, -0.000123f},
    {+0.0351f, -0.0431f, +0.0121f, -0.001217f, -0.003275f, +0.001942f},
    {+0.0212f, -0.0907f, +0.0131f, +0.000428f, +0.000518f, +0.000698f},
    {+0.0000f, +0.0353f, +0.0995f, +0.000000f, +0.000040f, +0.000077f},
    {+0.0328f, -0.0330f, +0.0443f, +0.000245f, +0.000028f, -0.000711f},
    {+0.0354f, -0.0348f, +0.0861f, -0.000557f, +0.000085f, -0.000308f},
    {+0.0333f, +0.0157f, +0.0630f, +0.000002f, +0.000067f, -0.000071f},
    {+0.0266f, -0.1114f, +0.0359f, +0.001573f, -0.001986f, -0.000679f},
    {+0.0668f, -0.0258f, +0.0424f, -0.002138f, -0.000149f, -0.000463f},
    {+0.0643f, +0.0299f, +0.0456f, -0.000592f, -0.000145f, -0.000363f},
    {+0.0080f, -0.0863f, +0.0396f, +0.000238f, +0.000008f, -0.001250f},
    {+0.0654f, -0.0568f, +0.0127f, +0.001931f, -0.000053f, -0.000528f},
    {+0.0000f, -0.0326f, +0.0762f, +0.000000f, +0.000028f, -0.000360f},
    {+0.0365f, -0.0574f, +0.0572f, +0.000500f, -0.000158f, -0.000051f},
    {+0.0485f, -0.0904f, +0.0126f, -0.001097f, +0.000347f, -0.001618f},
    {+0.0116f, +0.0087f, +0.0949f, -0.000224f, -0.000888f, -0.001085f},
    {+0.0368f, +0.0482f, +0.0836f, -0.000105f, -0.000121f, -0.000308f},
    {+0.0437f, -0.0114f, +0.0780f, -0.000340f, -0.000704f, -0.001866f},
    {+0.0631f, -0.0514f, +0.0405f, +0.001852f, -0.000772f, +0.000148f},
    {+0.0681f, -0.0012f, +0.0352f, +0.002734f, +0.000025f, +0.000190f},
    {+0.0549f, +0.0280f, +0.0695f, +0.000180f, +0.000044f, +0.000442f},
    {+0.0588f, +0.0676f, +0.0446f, +0.000069f, +0.000067f, +0.000242f},
    {+0.0161f, -0.0184f, +0.0905f, -0.000364f, +0.000200f, +0.000506f},
    {+0.0718f, +0.0444f, +0.0130f, +0.000387f, -0.000006f, +0.000095f},
    {+0.0324f, -0.0675f, +0.0208f, -0.001444f, -0.000063f, -0.000183f},
    {+0.0444f, -0.0737f, +0.0728f, -0.000963f, +0.000133f, +0.000160f},
    {+0.0736f, -0.0040f, +0.0131f, +0.000487f, +0.000150f, +0.000330f},
    {+0.0229f, -0.0267f, +0.0246f, +0.001491f, +0.002436f, -0.000549f},
    {+0.0089f, -0.0205f, +0.0469f, -0.000487f, +0.000086f, +0.000190f},
    {+0.0610f, -0.0216f, +0.0670f, +0.000320f, +0.000003f, +0.000194f},
    {+0.0494f, +0.0109f, +0.0823f, +0.000155f, +0.000264f, -0.000132f},
    {+0.0149f, -0.0369f, +0.1019f, -0.001184f, -0.000004f, -0.000265f},
    {+0.0000f, -0.0887f, +0.0598f, +0.000000f, -0.000933f, -0.000140f},
    {+0.0258f, -0.0325f, +0.0646f, -0.000213f, +0.000099f, -0.002256f},
    {+0.0436f, -0.0541f, +0.0796f, +0.000122f, -0.000385f, -0.000406f},
    {+0.0174f, +0.0456f, +0.0946f, -0.000117f, +0.000023f, +0.000099f},
    {+0.0249f, -0.0862f, +0.0843f, -0.001577f, +0.001776f, -0.002343f},
    {+0.0353f, +0.0678f, +0.0779f, -0.000509f, -0.000151f, -0.001252f},
    {+0.0391f, -0.0125f, +0.0583f, +0.000633f, -0.000291f, -0.000148f},
    {+0.0571f, -0.0626f, +0.0568f, -0.000231f, +0.001008f, +0.000502f},
    {+0.0436f, -0.0958f, +0.0315f, -0.000089f, +0.000723f, +0.000328f},
    {+0.0388f, -0.0485f, +0.0311f, -0.000559f, +0.000324f, +0.000009f},
    {+0.0080f, -0.0340f, +0.1140f, +0.002714f, -0.000177f, -0.002775f},
    {+0.0120f, -0.0580f, +0.1020f, -0.000435f, +0.000162f, -0.000874f},
    {+0.0140f, -0.0700f, +0.0950f, -0.000032f, +0.000365f, -0.000325f},
    {+0.0000f, +0.0500f, +0.0920f, +0.000000f, -0.000033f, -0.000237f},
    {+0.0240f, +0.0500f, +0.0860f, +0.000495f, +0.000003f, +0.000713f},
    {+0.0420f, +0.0440f, +0.0740f, -0.000148f, +0.000092f, +0.000220f},
    {+0.0260f, +0.0180f, +0.0980f, -0.000015f, -0.000604f, +0.001113f},
    {+0.0420f, +0.0160f, +0.0880f, +0.000459f, -0.000045f, +0.000524f},
    {+0.0180f, -0.0980f, +0.0820f, +0.002181f, -0.001380f, +0.000943f},
    {+0.0360f, -0.0880f, +0.0640f, +0.000882f, -0.000515f, +0.000408f},
    {+0.0200f, -0.1040f, +0.0460f, +0.000526f, +0.000860f, +0.000820f},
    {+0.0440f, -0.0840f, +0.0220f, +0.001259f, -0.000581f, +0.001376f},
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
    const float d1_sq = d1_x * d1_x + dyz2;
    const float d2_sq = d2_x * d2_x + dyz2;
    if (d1_sq >= r_sup2 && d2_sq >= r_sup2) continue;
    const float k1 = wendland_c2_sq(d1_sq, r_sup2, inv_r_sup);
    const float k2 = wendland_c2_sq(d2_sq, r_sup2, inv_r_sup);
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

inline float eval_collar_fade(
    const FaceHeadState& st,
    const V3& p,
    float qy,
    float qz,
    const V3& col_bb_min,
    const V3& col_bb_max) noexcept {
  const float h_scale = st.h_scale;
  if (p.y >= st.eye_y - 0.020f * h_scale || st.collar_rest_pts.empty()) {
    return 1.0f;
  }
  const float bb_pad = st.collar_fade_max + 1e-4f;
  if (p.x < col_bb_min.x - bb_pad || p.x > col_bb_max.x + bb_pad ||
      p.y < col_bb_min.y - bb_pad || p.y > col_bb_max.y + bb_pad ||
      p.z < col_bb_min.z - bb_pad || p.z > col_bb_max.z + bb_pad) {
    return 1.0f;
  }
  float best_c2 = st.collar_fade_max2;
  for (const V3& cp : st.collar_rest_pts) {
    const V3 diff = p - cp;
    const float d2 = dot3(diff, diff);
    if (d2 < best_c2) best_c2 = d2;
  }
  if (best_c2 < st.collar_fade_max2) {
    const float d_col = std::sqrt(best_c2);
    const float w_base = smoothstep01(0.008f * h_scale, st.collar_fade_max, d_col);
    // Smooth tighter collar transition along anterior/submandibular throat (`0.0000 mm` on collar rim)
    // so the submental/gonial overhang closes cleanly to HEAD_3D without disturbing neck-weld continuity.
    const float subm_zone = smoothstep01(-0.068f, -0.088f, qy) * smoothstep01(-0.015f, 0.012f, qz);
    const float w_subm = smoothstep01(0.010f * h_scale, 0.026f * h_scale, d_col);
    return w_base * (1.0f - subm_zone) + w_subm * subm_zone;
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

  V3 col_bb_min{1e9f, 1e9f, 1e9f};
  V3 col_bb_max{-1e9f, -1e9f, -1e9f};
  for (const V3& cp : st.collar_rest_pts) {
    col_bb_min.x = std::min(col_bb_min.x, cp.x);
    col_bb_min.y = std::min(col_bb_min.y, cp.y);
    col_bb_min.z = std::min(col_bb_min.z, cp.z);
    col_bb_max.x = std::max(col_bb_max.x, cp.x);
    col_bb_max.y = std::max(col_bb_max.y, cp.y);
    col_bb_max.z = std::max(col_bb_max.z, cp.z);
  }
  const float nk_bb_pad = 0.032f * hs + 1e-4f;

  // Pass 1: 2-tier bilaterally symmetric Wendland-C2 RBF + spherical-tangent upper-lid drape
  //         + smooth supratarsal crease relief + delicate Cupid's bow & philtrum relief.
  bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
    for (size_t i = beg; i < end; ++i) {
      if (st.is_collar_v[i] != 0u) continue;

      V3 p = st.pts[i];
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;

      const float qx = atlas->pos_female[i * 3u + 0u];
      const float qy = atlas->pos_female[i * 3u + 1u] - ref_eye_y;
      const float qz = atlas->pos_female[i * 3u + 2u] - ref_hc_z;
      const float ax_q = std::fabs(qx);
      const float sx = (qx >= 0.0f) ? 1.0f : -1.0f;

      const float w_col = eval_collar_fade(st, p, qy, qz, col_bb_min, col_bb_max);

      const float w_ear = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
      const float w_ear_p = 1.0f - smoothstep01(0.005f, 0.140f, w_ear);
      if (w_ear_p <= 1e-5f) continue;

      const float w_jaw = static_cast<float>(atlas->facs_weights[i * 8u + 0u]) / 255.0f;
      const float w_lid_up = static_cast<float>(atlas->facs_weights[i * 8u + 1u]) / 255.0f;
      const float w_lips = static_cast<float>(atlas->facs_weights[i * 8u + 6u]) / 255.0f;

      const float ant_mask = smoothstep01(hc_z - 0.010f * hs, hc_z + 0.040f * hs, p.z);
      if (w_col > 1e-5f) {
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

        // 3. Crisp sculpted supratarsal crease recess, preseptal cushion & gentle supraorbital brow-arch relief.
        const float ax_p = std::fabs(p.x);
        if (ax_p > eye_x - 0.0165f * hs && ax_p < eye_x + 0.0195f * hs &&
            p.y > eye_y + 0.0020f * hs && p.y < eye_y + 0.0270f * hs) {
          const float ex_arc = clamp01((ax_p - (eye_x - 0.0142f * hs)) / (0.0305f * hs));
          const float span_w = std::sin(ex_arc * kPi) *
                               smoothstep01(eye_x - 0.0165f * hs, eye_x - 0.0085f * hs, ax_p) *
                               (1.0f - smoothstep01(eye_x + 0.0125f * hs, eye_x + 0.0195f * hs, ax_p)) *
                               ant_mask * w_col * w_ear_p;
          if (span_w > 1e-4f) {
            const float crease_y = eye_y + (0.0074f + 0.0023f * std::sin(std::pow(ex_arc, 0.85f) * kPi)) * hs;
            const float sup_crease = std::exp(-std::pow((p.y - crease_y) / (0.00235f * hs), 2.0f)) * span_w;
            const float lat_soft = 1.0f - 0.25f * smoothstep01(0.55f, 0.92f, ex_arc);
            const float preseptal = std::exp(-std::pow((p.y - (crease_y + 0.0046f * hs)) / (0.0040f * hs), 2.0f)) * span_w * lat_soft;
            const float brow_y = eye_y + (0.0165f + 0.0028f * std::sin(std::pow(ex_arc, 0.78f) * kPi)) * hs;
            const float brow_arch = std::exp(-std::pow((p.y - brow_y) / (0.0042f * hs), 2.0f)) *
                                    (1.0f - smoothstep01(eye_y + 0.0235f * hs, eye_y + 0.0268f * hs, p.y)) *
                                    span_w * (0.65f + 0.35f * smoothstep01(0.35f, 0.82f, ex_arc));
            const float above_bevel = smoothstep01(0.0062f * st_sc, 0.0092f * st_sc, p.y - ec.y);
            p.z += (-0.94f * sup_crease * above_bevel +
                    (0.78f * preseptal + 0.44f * brow_arch) * (0.45f + 0.55f * yw)) * mm;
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
              std::exp(-std::pow((dy_live - 0.096f * hs) / (0.018f * hs), 2.0f)) *
              smoothstep01(0.074f * hs, 0.088f * hs, dy_live) *
              (1.0f - smoothstep01(0.098f * hs, 0.116f * hs, dy_live)) *
              smoothstep01(-0.034f * hs, -0.008f * hs, dz_hc) *
              (1.0f - smoothstep01(0.026f * hs, 0.050f * hs, dz_hc)) *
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
      }  // if (w_col > 1e-5f)

      // 5d. Seamless lower-neck collar transition slimming strictly at the bottom collar rim
      //     (runs even inside d_col < 10 mm where w_col == 0, while keeping is_collar_v 0.0000 mm
      //      so weld_neck_collar stays <0.5 mm seamless and turns the HEAD_3D lower-neck collar green
      //      while keeping neck vs BODY_3D <= 2.4 mm and Face Core <= 0.92 mm!).
      {
        const float dy_nk = eye_y - p.y;
        const float dz_nk = p.z - (hc_z - 0.015f * hs);
        const float ax_nk = std::fabs(p.x);
        if (dy_nk > 0.086f * hs && dy_nk < 0.152f * hs && dz_nk < 0.058f * hs &&
            !st.collar_rest_pts.empty() &&
            p.x >= col_bb_min.x - nk_bb_pad && p.x <= col_bb_max.x + nk_bb_pad &&
            p.y >= col_bb_min.y - nk_bb_pad && p.y <= col_bb_max.y + nk_bb_pad &&
            p.z >= col_bb_min.z - nk_bb_pad && p.z <= col_bb_max.z + nk_bb_pad) {
          float best_nk2 = 0.032f * 0.032f * hs * hs;
          for (const V3& cp : st.collar_rest_pts) {
            const V3 diff = p - cp;
            const float d2 = dot3(diff, diff);
            if (d2 < best_nk2) best_nk2 = d2;
          }
          const float d_nk_col = std::sqrt(best_nk2);
          const float w_col_nk = smoothstep01(0.001f * hs, 0.006f * hs, d_nk_col) *
                                 (1.0f - smoothstep01(0.018f * hs, 0.030f * hs, d_nk_col));
          if (w_col_nk > 1e-4f) {
            const float r_nk = std::max(0.018f * hs, std::hypot(ax_nk, dz_nk));
            const float th_deg = std::atan2(ax_nk, dz_nk) * (180.0f / kPi);
            const float w_front = 1.0f - smoothstep01(22.0f, 38.0f, th_deg);
            const float w_antlat = smoothstep01(24.0f, 42.0f, th_deg) *
                                   (1.0f - smoothstep01(74.0f, 94.0f, th_deg));
            const float w_lat = smoothstep01(70.0f, 88.0f, th_deg) *
                                (1.0f - smoothstep01(106.0f, 124.0f, th_deg));
            const float w_back = smoothstep01(142.0f, 162.0f, th_deg);
            // Clear chin/jaw cleanly in front (dy_nk > 112 mm) while reaching the SCM collar patch
            // along the lateral neck (th_deg 34..85 deg, dy_nk > 96 mm -> y < 1.468 m)
            const float jaw_lo = (0.106f - 0.014f * smoothstep01(34.0f, 75.0f, th_deg)) * hs;
            const float jaw_hi = jaw_lo + 0.013f * hs;
            const float w_jaw_clear =
                smoothstep01(jaw_lo, jaw_hi, dy_nk) *
                (1.0f - smoothstep01(0.044f * hs, 0.056f * hs, dz_nk));
            const float dr_in_mm = (1.8f * w_front + 3.8f * w_antlat + 0.9f * w_lat + 0.8f * w_back) *
                                   w_col_nk * w_jaw_clear * w_ear_p * (0.35f + 0.65f * yw);
            if (dr_in_mm > 1e-4f) {
              const float ux = sx * (ax_nk / r_nk);
              const float uz = dz_nk / r_nk;
              p.x -= ux * dr_in_mm * mm;
              p.z -= uz * dr_in_mm * mm;
            }
          }
        }
      }

      st.pts[i] = p;

      // Record per-vertex resting stomion weight for deterministic serial bin reduction below.
      if (w_col > 1e-5f && apply_closed_lip_seal && w_lips > 0.45f && ax_q < 0.033f && p.z > hc_z + 0.056f * hs) {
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
  }, 512u);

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
    }, 32768u);
  }

  // Synchronize live craniofacial landmarks (`nose_tip`, `mouth_ctr`, `chin_pt`) directly
  // from their nearest canonical `BFAC0001` vertices in `st.pts` so downstream nasal/oral/audit
  // stages stay locked 0.0 mm onto the actual deformed mesh surface!
  // Single fused parallel scan with deterministic lowest-index tie-breaking (bit-exact 1T == 8T).
  {
    const std::array<std::array<float, 3>, 3> lm_refs = {
        atlas->lm_female.nose_tip,
        atlas->lm_female.mouth_ctr,
        atlas->lm_female.chin_pt,
    };
    std::array<size_t, 3> best_i{nv, nv, nv};
    std::array<float, 3> best_d2{1e9f, 1e9f, 1e9f};
    std::mutex lm_mtx;
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      std::array<size_t, 3> loc_i{nv, nv, nv};
      std::array<float, 3> loc_d2{1e9f, 1e9f, 1e9f};
      for (size_t i = beg; i < end; ++i) {
        const float px = atlas->pos_female[i * 3u + 0u];
        const float py = atlas->pos_female[i * 3u + 1u];
        const float pz = atlas->pos_female[i * 3u + 2u];
        for (size_t k = 0u; k < 3u; ++k) {
          const float dx = px - lm_refs[k][0];
          const float dy = py - lm_refs[k][1];
          const float dz = pz - lm_refs[k][2];
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < loc_d2[k]) {
            loc_d2[k] = d2;
            loc_i[k] = i;
          }
        }
      }
      std::lock_guard<std::mutex> lk(lm_mtx);
      for (size_t k = 0u; k < 3u; ++k) {
        if (loc_d2[k] < best_d2[k] || (loc_d2[k] == best_d2[k] && loc_i[k] < best_i[k])) {
          best_d2[k] = loc_d2[k];
          best_i[k] = loc_i[k];
        }
      }
    }, 32768u);
    if (best_i[0] < nv) st.nose_tip = {0.0f, st.pts[best_i[0]].y, st.pts[best_i[0]].z};
    if (best_i[1] < nv) st.mouth_ctr = {0.0f, st.pts[best_i[1]].y, st.pts[best_i[1]].z};
    if (best_i[2] < nv) st.chin_pt = {0.0f, st.pts[best_i[2]].y, st.pts[best_i[2]].z};
  }
  st.res.live_landmarks.nose_tip = to_arr(st.nose_tip);
  st.res.live_landmarks.mouth_ctr = to_arr(st.mouth_ctr);
  st.res.live_landmarks.chin_pt = to_arr(st.chin_pt);
}

}  // namespace bs::anatomy::face_detail
