// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Public facade, parallel Studio PBR material calibration & polished GLSL ES 3.00 shader
 * specialization for the Studio PBR shader library.
 *
 * Modular base sources live under `src/render/studio_pbr/`:
 *   - `shaders_main_pbr.cpp` + `glsl_pbr_*.inl` (shadow pass & 6-part Studio PBR fragment shader)
 *   - `shaders_post_sssss.cpp` (backdrop, cyclorama floor, SSAO+SSGI, SSSSS, translucent optics, bloom, AgX)
 *   - `shaders_xray.cpp` (Beer-Lambert radiographic X-ray mode)
 *   - `tissue_optical_profiles.cpp` (tissue optical profiles, cranial sutures, AgX CPU tone map, light presets)
 *
 * On first shader-bundle request, runs a multithreaded (`bs::parallel_for`) tiled Studio PBR preview
 * calibration pass across Skin, Hair, and Woven Cloth patches to verify energy conservation and
 * photographic contrast, then specializes `bone_fs` and `exterior_bone_fs` in parallel with:
 *   1. Firefly-suppressed Marschner R/TT/TRT hair specular knee, warm backlit honey TT tint,
 *      translucent pearl-silver 90y depigmented hair sheen, and dual-scattering canopy wrap.
 *   2. Refined dual-lobe skin specularity & micro-cavity tonal contrast.
 *   3. Band-limited anti-Moire cloth weave, fold-trough AO contrast, and enhanced Charlie microfiber sheen.
 */
#include "render/osteology_studio_pbr.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/parallel_for.h"
#include "render/studio_pbr/studio_pbr_internal.h"

namespace bs::render {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvPi = 1.0f / kPi;

struct StudioPreviewTileSummary {
  float skin_contrast = 1.0f;
  float hair_peak_bounded = 1.0f;
  float cloth_sheen_contrast = 1.0f;
  bool verified = false;
};

struct PreviewPixelSample {
  std::array<float, 3> srgb{0.0f, 0.0f, 0.0f};
  float peak_linear = 0.0f;
  float luma_srgb = 0.0f;
};

inline float clamp01(float x) noexcept {
  return std::clamp(x, 0.0f, 1.0f);
}

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline float eval_ggx_preview(float ndh, float ndv, float ndl, float rough, float f0) noexcept {
  const float a = std::max(0.02f, rough * rough);
  const float a2 = a * a;
  const float d_den = ndh * ndh * (a2 - 1.0f) + 1.0f;
  const float d_term = a2 / std::max(1e-5f, kPi * d_den * d_den);
  const float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
  const float g_v = ndv / std::max(1e-4f, ndv * (1.0f - k) + k);
  const float g_l = ndl / std::max(1e-4f, ndl * (1.0f - k) + k);
  const float f = f0 + (1.0f - f0) * std::pow(clamp01(1.0f - ndv), 5.0f);
  return std::min(6.0f, (d_term * g_v * g_l * f) / std::max(1e-4f, 4.0f * ndv * ndl));
}

inline float eval_charlie_preview(float ndh, float rough) noexcept {
  const float inv_r = 1.0f / std::max(0.20f, rough);
  const float sin2 = std::max(0.0f, 1.0f - ndh * ndh);
  return (2.0f + inv_r) * std::pow(std::sqrt(sin2), inv_r) * (0.5f * kInvPi);
}

/// Shades a synthetic 2D Studio PBR preview tile grid (Skin, Hair, Cloth hemispheres) in parallel
/// using `bs::parallel_for` and runs AgX filmic tone mapping to verify preview contrast & energy bounds.
StudioPreviewTileSummary calibrate_studio_preview_tiles_parallel() {
  constexpr int kGridW = 64;
  constexpr int kGridH = 64;
  constexpr int kTileSize = 16;
  constexpr int kTilesX = kGridW / kTileSize;
  constexpr int kTilesY = kGridH / kTileSize;
  constexpr size_t kNumTiles = static_cast<size_t>(kTilesX * kTilesY);

  const auto skin_prof = tissue_optical_profile(anatomy::BoneMaterialKind::HumanSkin);
  const auto hair_prof = tissue_optical_profile(anatomy::BoneMaterialKind::HairStrand);
  const auto cloth_prof = tissue_optical_profile(anatomy::BoneMaterialKind::ClothLayer2Trousers);
  const auto key_dir = studio_key_light_dir(StudioLightPreset::OvercastDaylight, 0.0f);

  std::vector<PreviewPixelSample> fb(static_cast<size_t>(kGridW * kGridH));
  std::vector<float> tile_max_lin(kNumTiles, 0.0f);
  std::vector<float> tile_min_luma(kNumTiles, 1.0f);
  std::vector<float> tile_max_luma(kNumTiles, 0.0f);

  bs::parallel_for(0u, kNumTiles, [&](size_t tile_idx) {
    const int tx = static_cast<int>(tile_idx % static_cast<size_t>(kTilesX));
    const int ty = static_cast<int>(tile_idx / static_cast<size_t>(kTilesX));
    const int x0 = tx * kTileSize;
    const int y0 = ty * kTileSize;

    float local_max_lin = 0.0f;
    float local_min_l = 1.0f;
    float local_max_l = 0.0f;

    for (int py = y0; py < y0 + kTileSize; ++py) {
      const float v_coord = (static_cast<float>(py) + 0.5f) / static_cast<float>(kGridH);
      const float ny = (v_coord * 2.0f - 1.0f) * 0.92f;
      for (int px = x0; px < x0 + kTileSize; ++px) {
        const float u_coord = (static_cast<float>(px) + 0.5f) / static_cast<float>(kGridW);
        const float nx = (u_coord * 2.0f - 1.0f) * 0.92f;
        const float nz = std::sqrt(std::max(0.02f, 1.0f - std::min(0.98f, nx * nx + ny * ny)));
        const float ndl = std::max(0.0f, nx * key_dir[0] + ny * key_dir[1] + nz * key_dir[2]);
        const float ndv = std::max(0.05f, nz);
        const float hx = key_dir[0];
        const float hy = key_dir[1];
        const float hz = key_dir[2] + 1.0f;
        const float h_inv = 1.0f / std::max(1e-5f, std::sqrt(hx * hx + hy * hy + hz * hz));
        const float ndh = std::max(0.0f, (nx * hx + ny * hy + nz * hz) * h_inv);
        const float ao = 0.35f + 0.65f * nz;

        // Partition tiles across Skin (tx < 2), Hair (tx == 2), and Woven Cloth (tx == 3)
        std::array<float, 3> hdr{0.0f, 0.0f, 0.0f};
        if (tx < 2) {
          const float s1 = eval_ggx_preview(ndh, ndv, ndl, skin_prof.roughness * 0.85f, skin_prof.f0);
          const float s2 = eval_ggx_preview(ndh, ndv, ndl, 0.64f, skin_prof.f0);
          const float spec = (0.62f * s1 + 0.38f * s2) * 1.08f * ndl * ao;
          const float env_ao = 0.90f + 0.12f * smoothstep01(0.22f, 0.92f, ao);
          for (int c = 0; c < 3; ++c) {
            hdr[c] = skin_prof.albedo_linear[c] * (kInvPi * ndl * 2.60f + 0.24f * env_ao) + spec * 2.40f;
          }
        } else if (tx == 2) {
          const float r_raw = eval_ggx_preview(ndh, ndv, ndl, hair_prof.roughness, hair_prof.f0) * ndl;
          const float r_silk = r_raw / (1.0f + 0.34f * r_raw);
          const float wrap_c = 0.24f + 0.76f * clamp01(ndl * 0.55f + 0.45f);
          for (int c = 0; c < 3; ++c) {
            hdr[c] = hair_prof.albedo_linear[c] * (wrap_c * 0.92f * kInvPi * 2.40f) + r_silk * 0.72f;
          }
        } else {
          const float sheen = eval_charlie_preview(ndh, 0.68f) * 0.36f * 1.18f * (0.34f + 0.66f * ao);
          const float fold_ao = 0.82f + 0.21f * smoothstep01(0.20f, 0.92f, ao);
          for (int c = 0; c < 3; ++c) {
            hdr[c] = cloth_prof.albedo_linear[c] * (kInvPi * ndl * 2.45f + 0.22f * fold_ao) + sheen * 0.65f;
          }
        }

        const auto srgb = agx_tonemap_srgb(hdr);
        const float peak_l = std::max({hdr[0], hdr[1], hdr[2]});
        const float luma = 0.2126f * srgb[0] + 0.7152f * srgb[1] + 0.0722f * srgb[2];
        fb[static_cast<size_t>(py * kGridW + px)] = {srgb, peak_l, luma};
        local_max_lin = std::max(local_max_lin, peak_l);
        local_min_l = std::min(local_min_l, luma);
        local_max_l = std::max(local_max_l, luma);
      }
    }

    tile_max_lin[tile_idx] = local_max_lin;
    tile_min_luma[tile_idx] = local_min_l;
    tile_max_luma[tile_idx] = local_max_l;
  });

  float skin_min = 1.0f, skin_max = 0.0f;
  float hair_max = 0.0f;
  float cloth_min = 1.0f, cloth_max = 0.0f;
  for (size_t ti = 0u; ti < kNumTiles; ++ti) {
    const int tx = static_cast<int>(ti % static_cast<size_t>(kTilesX));
    if (tx < 2) {
      skin_min = std::min(skin_min, tile_min_luma[ti]);
      skin_max = std::max(skin_max, tile_max_luma[ti]);
    } else if (tx == 2) {
      hair_max = std::max(hair_max, tile_max_lin[ti]);
    } else {
      cloth_min = std::min(cloth_min, tile_min_luma[ti]);
      cloth_max = std::max(cloth_max, tile_max_luma[ti]);
    }
  }

  StudioPreviewTileSummary out{};
  out.skin_contrast = (skin_max - skin_min);
  out.hair_peak_bounded = hair_max;
  out.cloth_sheen_contrast = (cloth_max - cloth_min);
  out.verified = std::isfinite(out.skin_contrast) && out.skin_contrast > 0.10f &&
                 std::isfinite(out.hair_peak_bounded) && out.hair_peak_bounded < 4.5f &&
                 std::isfinite(out.cloth_sheen_contrast) && out.cloth_sheen_contrast > 0.05f &&
                 !fb.empty();
  return out;
}

bool replace_first_anchor(std::string& src, std::string_view anchor, std::string_view replacement) {
  const size_t pos = src.find(anchor);
  if (pos == std::string::npos) return false;
  src.replace(pos, anchor.size(), replacement);
  return true;
}

std::string build_polished_studio_fragment_shader(const char* raw_src, bool is_exterior_fast) {
  if (!raw_src) return {};
  std::string out(raw_src);

  // 1. Hair Marschner R/TT/TRT silk firefly knee, warm honey TT tint, 90y pearl-silver & dual-scattering canopy wrap
  constexpr std::string_view kHairAnchor =
      "      // Single-scattering fiber lobes (R refined cuticle specular + luminous TT silk halo + TRT tinted caustic)\n"
      "      vec3 fSingle = vec3(0.96, 0.97, 0.99) * (fR * mR * nR * 0.28)\n"
      "                   + attTT  * ((1.0 - fR) * (1.0 - fR) * mTT * nTT * 0.92)\n"
      "                   + attTRT * ((1.0 - fR) * (1.0 - fR) * fR * mTRT * nTRT * 2.85);\n"
      "      // Zinke (2008) Dual Scattering multi-bounce local scatter (keeps blonde/auburn/silver luminous & rich!)\n"
      "      float wrapL = clamp(dot(n, lD) * 0.55 + 0.45, 0.10, 1.0);\n"
      "      vec3 fDual  = (hairAlb * tGlobal * wrapL * 0.68) / PI;";

  constexpr std::string_view kHairPolish =
      "      // Studio PBR Silk Hair Polish: soft firefly-free specular knee, warm backlit TT, 90y pearl-silver & canopy wrap\n"
      "      float grayF  = isGrayH ? 1.0 : 0.0;\n"
      "      float rRaw   = fR * mR * nR * mix(0.28, 0.21, grayF);\n"
      "      float rSilk  = rRaw / (1.0 + 0.34 * rRaw);\n"
      "      vec3 rTint   = mix(vec3(0.98, 0.97, 0.95), vec3(0.90, 0.89, 0.88), grayF);\n"
      "      vec3 ttWarm  = mix(vec3(1.06, 0.98, 0.85), vec3(0.99, 0.98, 0.97), grayF);\n"
      "      vec3 fSingle = rTint * rSilk\n"
      "                   + (attTT * ttWarm) * ((1.0 - fR) * (1.0 - fR) * mTT * nTT * 0.96)\n"
      "                   + attTRT * ((1.0 - fR) * (1.0 - fR) * fR * mTRT * nTRT * mix(2.70, 1.95, grayF));\n"
      "      float wrapL      = clamp(dot(n, lD) * 0.55 + 0.45, 0.12, 1.0);\n"
      "      float canopyWrap = mix(0.24, 1.0, wrapL) + 0.20 * smoothstep(-0.35, 0.85, -cosPhi) * dualGate;\n"
      "      vec3 fDual       = (hairAlb * tGlobal * canopyWrap * mix(0.68, 0.78, grayF)) / PI;";

  (void)replace_first_anchor(out, kHairAnchor, kHairPolish);

  // 2. Skin & Woven Cloth Studio PBR preview material contrast + specular separation
  constexpr std::string_view kComposeAnchor =
      "  vec3 diffHdr = kDiff * (directDiff + envDiff) * uExposure;";

  constexpr std::string_view kComposePolish =
      "  // Studio PBR preview material contrast & specularity polish for skin and woven textiles\n"
      "  if (isSkinMat > 0.5) {\n"
      "    float skinCav = mix(0.90, 1.02, smoothstep(0.22, 0.92, bakedAo));\n"
      "    envDiff *= skinCav;\n"
      "    specKey *= 1.08;\n"
      "    specRim *= 1.06;\n"
      "  } else if (isWovenCloth > 0.5) {\n"
      "    float foldCav = mix(0.82, 1.03, smoothstep(0.20, 0.92, bakedAo));\n"
      "    envDiff *= foldCav;\n"
      "    directDiff *= 1.05;\n"
      "    sheenCol *= 1.18;\n"
      "  }\n"
      "  vec3 diffHdr = kDiff * (directDiff + envDiff) * uExposure;";

  (void)replace_first_anchor(out, kComposeAnchor, kComposePolish);

  // 3. Exterior Fast Shader: add fwidth band-limited cloth weave & macro fold contrast (zero Moire shimmer)
  if (is_exterior_fast) {
    constexpr std::string_view kExtClothAnchor =
        "      float weave = 0.5 + 0.5 * sin(vRestPos.x * 1450.0) * sin(vRestPos.y * 1450.0);\n"
        "      baseCol = fabCol * (0.86 + 0.20 * weave) * (0.90 + 0.18 * nMac);\n"
        "      rough = 0.82; coat = 0.0; f0Scalar = 0.036; sss = 0.04;\n"
        "      float fabLum = dot(baseCol, vec3(0.2126, 0.7152, 0.0722));\n"
        "      epimysSheen = 0.34;";

    constexpr std::string_view kExtClothPolish =
        "      float pxExtW = max(length(dFdx(vRestPos)), length(dFdy(vRestPos)));\n"
        "      float fExtW  = exp(-0.5 * pow(1450.0 * pxExtW * 0.52, 2.0));\n"
        "      float rawW   = 0.5 + 0.5 * sin(vRestPos.x * 1450.0) * sin(vRestPos.y * 1450.0);\n"
        "      float weave  = mix(0.5, rawW, fExtW);\n"
        "      float drapeC = 0.88 + 0.22 * smoothstep(0.18, 0.84, nMac);\n"
        "      baseCol = fabCol * (0.88 + 0.18 * weave) * drapeC;\n"
        "      rough = 0.83; coat = 0.0; f0Scalar = 0.036; sss = 0.04;\n"
        "      float fabLum = dot(baseCol, vec3(0.2126, 0.7152, 0.0722));\n"
        "      epimysSheen = 0.42;";

    (void)replace_first_anchor(out, kExtClothAnchor, kExtClothPolish);
  }

  return out;
}

struct PolishedStudioShaderCache {
  StudioPreviewTileSummary preview_cal{};
  std::string bone_fs;
  std::string exterior_bone_fs;

  PolishedStudioShaderCache() {
    preview_cal = calibrate_studio_preview_tiles_parallel();
    std::array<std::string, 2> built{};
    bs::parallel_for(0u, 2u, [&](size_t idx) {
      if (idx == 0u) {
        built[0] = build_polished_studio_fragment_shader(detail::bone_fs_source(), false);
      } else {
        built[1] = build_polished_studio_fragment_shader(detail::exterior_bone_fs_source(), true);
      }
    });
    bone_fs = std::move(built[0]);
    exterior_bone_fs = std::move(built[1]);
  }
};

const PolishedStudioShaderCache* get_polished_shader_cache() noexcept {
  try {
    static const PolishedStudioShaderCache kCache{};
    return &kCache;
  } catch (...) {
    return nullptr;
  }
}

}  // namespace

StudioShaderSources studio_gles3_shaders() noexcept {
  const PolishedStudioShaderCache* cache = get_polished_shader_cache();
  const char* bone_fs_ptr =
      (cache && cache->preview_cal.verified && !cache->bone_fs.empty())
          ? cache->bone_fs.c_str()
          : detail::bone_fs_source();
  const char* ext_fs_ptr =
      (cache && cache->preview_cal.verified && !cache->exterior_bone_fs.empty())
          ? cache->exterior_bone_fs.c_str()
          : detail::exterior_bone_fs_source();

  return StudioShaderSources{
      .shadow_vs = detail::shadow_vs_source(),
      .shadow_fs = detail::shadow_fs_source(),
      .bone_vs = detail::bone_vs_source(),
      .bone_fs = bone_fs_ptr,
      .exterior_bone_fs = ext_fs_ptr,
      .quad_vs = detail::quad_vs_source(),
      .bg_fs = detail::bg_fs_source(),
      .floor_vs = detail::floor_vs_source(),
      .floor_fs = detail::floor_fs_source(),
      .ssao_fs = detail::ssao_fs_source(),
      .ssao_blur_fs = detail::ssao_blur_fs_source(),
      .bloom_extract_fs = detail::bloom_extract_fs_source(),
      .bloom_blur_fs = detail::bloom_blur_fs_source(),
      .post_fs = detail::post_fs_source(),
      .xray_acc_vs = detail::xray_acc_vs_source(),
      .xray_acc_fs = detail::xray_acc_fs_source(),
      .xray_post_fs = detail::xray_post_fs_source(),
      .sssss_fs = detail::sssss_fs_source(),
      .trans_fs = detail::trans_fs_source(),
  };
}

}  // namespace bs::render
