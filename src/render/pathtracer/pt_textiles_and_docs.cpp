// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase L&H-3: Physically Based Textiles, High-Resolution 2D Procedural Printed Clipboard Documents,
 * Boiled Wool / Ripstop Tactical Vest / Waffle Thermal / Heather Marl Sweater / Denim / Cotton Scrubs,
 * Birch Plywood, Matte Black Tactical Nylon/Rubber & Brushed Steel Hardware for CPU Path Tracer.
 */
#include "render/pathtracer/pt_math_bvh.h"

namespace bs::render::pt_detail {

namespace {

inline float tx_hash31(const V3& p) noexcept {
  const float h = std::sin(p.x * 127.1f + p.y * 311.7f + p.z * 74.7f) * 43758.5453f;
  return h - std::floor(h);
}

inline float tx_vnoise3(const V3& p) noexcept {
  const V3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
  V3 f{p.x - i.x, p.y - i.y, p.z - i.z};
  f = {f.x * f.x * (3.0f - 2.0f * f.x), f.y * f.y * (3.0f - 2.0f * f.y), f.z * f.z * (3.0f - 2.0f * f.z)};
  auto h = [&](float dx, float dy, float dz) { return tx_hash31({i.x + dx, i.y + dy, i.z + dz}); };
  const float n00 = h(0, 0, 0) * (1.0f - f.x) + h(1, 0, 0) * f.x;
  const float n10 = h(0, 1, 0) * (1.0f - f.x) + h(1, 1, 0) * f.x;
  const float n01 = h(0, 0, 1) * (1.0f - f.x) + h(1, 0, 1) * f.x;
  const float n11 = h(0, 1, 1) * (1.0f - f.x) + h(1, 1, 1) * f.x;
  return (n00 * (1.0f - f.y) + n10 * f.y) * (1.0f - f.z) + (n01 * (1.0f - f.y) + n11 * f.y) * f.z;
}

/// Evaluates high-resolution 2D procedural A4 printed document sheet on `Clothing_HeroClipboard`.
void eval_printed_clipboard_paper(const HitInfo& hit, SurfaceProps& sp) noexcept {
  sp.cls = BsdfClass::DiffuseOpaque;
  const float paper_grain = (tx_vnoise3(hit.pos * 180.0f) - 0.5f) * 0.03f;
  V3 paper{0.84f + paper_grain, 0.83f + paper_grain, 0.80f + paper_grain};
  const float v = clamp01((hit.v_uv - 0.02f) / 0.96f);  // 0 bottom -> 1 top

  if (hit.u_uv < 0.50f) {
    // Lukas Weber Reference Photo 1: Upper-half printed council roster table + Lower-half pastel European street map!
    const float u = clamp01((hit.u_uv - 0.02f) / 0.46f);
    const bool in_margin = (u < 0.06f || u > 0.94f || v < 0.05f || v > 0.93f);
    if (!in_margin && v < 0.60f) {
      const float mu = (u - 0.06f) / 0.88f;
      const float mv = (v - 0.05f) / 0.55f;
      paper = {0.86f, 0.84f, 0.77f};
      const float park_n = tx_vnoise3({mu * 4.2f + 1.2f, mv * 4.2f + 2.7f, 0.5f});
      if (park_n > 0.54f) paper = {0.56f, 0.75f, 0.49f};
      const float block_n = tx_vnoise3({mu * 7.5f + 5.1f, mv * 7.5f + 1.4f, 0.8f});
      if (park_n <= 0.54f && block_n > 0.58f) paper = {0.87f, 0.76f, 0.66f};
      const float river_y = 0.26f + 0.14f * std::sin(mu * 4.8f + 0.6f);
      if (std::fabs(mv - river_y) < 0.030f) paper = {0.48f, 0.68f, 0.85f};
      const float gx = std::fabs(std::sin((mu * 5.8f + mv * 0.7f) * kPi));
      const float gy = std::fabs(std::sin((mv * 5.2f - mu * 0.5f) * kPi));
      if (gx < 0.072f || gy < 0.080f) paper = {0.46f, 0.44f, 0.40f};
      const float main_y = 0.48f + 0.22f * mu;
      if (std::fabs(mv - main_y) < 0.028f) paper = {0.92f, 0.73f, 0.34f};
      const float art_y = 0.68f - 0.42f * mu;
      if (std::fabs(mv - art_y) < 0.018f) paper = {0.88f, 0.40f, 0.32f};
      const float sec_r = std::hypot(mu - 0.52f, mv - 0.46f);
      if (std::fabs(sec_r - 0.28f) < 0.013f) paper = {0.26f, 0.44f, 0.72f};
      if (mu < 0.016f || mu > 0.984f || mv < 0.020f || mv > 0.980f) paper = {0.20f, 0.21f, 0.24f};
    } else if (!in_margin) {
      const float tu = (u - 0.06f) / 0.88f;
      const float tv = (v - 0.61f) / 0.32f;
      const float row_f = tv * 11.0f;
      const float row_fr = row_f - std::floor(row_f);
      if (row_fr < 0.09f || tv > 0.96f || tu < 0.015f || tu > 0.985f ||
          std::fabs(tu - 0.30f) < 0.009f || std::fabs(tu - 0.66f) < 0.009f) {
        paper = {0.24f, 0.26f, 0.30f};
      } else if (row_fr > 0.35f && row_fr < 0.68f && tu > 0.04f && tu < 0.92f) {
        const float word_n = tx_vnoise3({tu * 36.0f, std::floor(row_f) * 3.7f, 1.3f});
        if (word_n > 0.42f) paper = {0.28f, 0.30f, 0.34f};
      }
    }
  } else {
    // Hannah Moeller Reference Photo 2: German Clinical Triage & Intake Chart w/ Table & Blue Ink Notes!
    const float u = clamp01((hit.u_uv - 0.52f) / 0.46f);
    const bool in_margin = (u < 0.07f || u > 0.93f || v < 0.06f || v > 0.91f);
    if (!in_margin) {
      const float tu = (u - 0.07f) / 0.86f;
      const float tv = (v - 0.06f) / 0.85f;
      if (tv > 0.91f && tv < 0.965f) {
        paper = (tu < 0.68f) ? V3{0.18f, 0.22f, 0.28f} : V3{0.68f, 0.72f, 0.76f};
      } else if (tv < 0.88f) {
        const float row_f = tv * 18.0f;
        const float row_fr = row_f - std::floor(row_f);
        const int row_i = static_cast<int>(std::floor(row_f));
        if (row_fr < 0.065f || tu < 0.012f || tu > 0.988f || std::fabs(tu - 0.38f) < 0.008f ||
            std::fabs(tu - 0.72f) < 0.007f) {
          paper = {0.24f, 0.26f, 0.30f};
        } else if (tu > 0.03f && tu < 0.07f && row_fr > 0.25f && row_fr < 0.75f) {
          // Crisp printed triage checkbox square on left margin of clinical intake rows
          const bool box_edge = (tu < 0.038f || tu > 0.062f || row_fr < 0.33f || row_fr > 0.67f);
          if (box_edge) paper = {0.26f, 0.28f, 0.32f};
          else if ((row_i % 4) == 2) paper = {0.14f, 0.26f, 0.56f};
        } else if (row_fr > 0.32f && row_fr < 0.68f && tu > 0.09f && tu < 0.94f) {
          const float wn = tx_vnoise3({tu * 42.0f, static_cast<float>(row_i) * 4.1f, 2.9f});
          if (tu < 0.35f && wn > 0.38f) {
            paper = {0.22f, 0.24f, 0.27f};
          } else if (tu > 0.41f && tu < 0.92f && wn > 0.48f) {
            paper = ((row_i % 3) == 1) ? V3{0.14f, 0.26f, 0.56f} : V3{0.25f, 0.27f, 0.31f};
          }
        }
      }
    }
  }
  const float paper_luma = 0.2126f * paper.x + 0.7152f * paper.y + 0.0722f * paper.z;
  sp.albedo = clamp_v3(paper, 0.05f, 0.94f);
  // Subtle physical contact shadow beneath the steel spring-clip edge + subtle fanned paper-curl shading!
  const float clip_edge_s = smoothstep01(0.84f, 0.98f, v) * std::exp(-std::pow((hit.u_uv - (hit.u_uv < 0.50f ? 0.25f : 0.75f)) / 0.14f, 2.0f));
  sp.albedo = sp.albedo * (1.0f - 0.20f * clip_edge_s);
  // Printed ink lines vs matte cotton rag paper optical response + gentle paper wave & clip-curl micro-bump!
  const bool is_printed_ink = (paper_luma < 0.50f);
  const float paper_fiber = tx_vnoise3(hit.pos * 340.0f) - 0.5f;
  const float paper_wave = std::sin(v * 3.14159f) * 0.0022f * std::sin(hit.u_uv * 18.0f + 1.1f) +
                           clip_edge_s * 0.0038f;
  const Onb ob_p = Onb::from_normal(hit.n_shade);
  sp.bump_n = norm3(hit.n_shade + ob_p.t * (paper_fiber * 0.035f) + ob_p.b * (paper_wave * 0.28f));
  sp.roughness = is_printed_ink ? 0.89f : 0.84f;
  sp.spec_weight = is_printed_ink ? 0.08f : 0.18f;
  sp.ior = 1.44f;
}

}  // namespace

bool eval_pt_textile_or_gear_material(
    const HitInfo& hit,
    const PtRenderOptions& opt,
    SurfaceProps& sp) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  const M m = static_cast<M>(hit.mat_id);

  // 1. Woven & Knit Textiles (`188..193u` + `ModestyGarment`)
  if (m == M::ClothLayer0Cotton || m == M::ClothLayer0Heavy || m == M::ClothLayer1Shirt ||
      m == M::ClothLayer1Knit || m == M::ClothLayer2Trousers || m == M::ClothLayer3Accent ||
      m == M::ModestyGarment) {
    sp.cls = BsdfClass::ClothCharlie;
    std::array<float, 4> c{0.15f, 0.17f, 0.22f, 0.25f};
    if (m == M::ClothLayer0Cotton || m == M::ClothLayer0Heavy) c = opt.cloth.cloth_color0;
    else if (m == M::ClothLayer1Shirt || m == M::ClothLayer1Knit) c = opt.cloth.cloth_color1;
    else if (m == M::ClothLayer2Trousers) c = opt.cloth.cloth_color2;
    else if (m == M::ClothLayer3Accent) c = opt.cloth.cloth_color3;

    if (m == M::ClothLayer1Shirt && hit.u_uv > 0.01f && hit.v_uv > 0.01f) {
      eval_printed_clipboard_paper(hit, sp);
      return true;
    }

    V3 base_c{c[0], c[1], c[2]};
    const float macro_wear = tx_vnoise3(hit.pos * 14.0f) - 0.5f;
    const float base_luma = luminance3(base_c);
    float wv_u = std::sin(hit.pos.x * 380.0f) * std::sin(hit.pos.y * 380.0f);
    float wv_v = macro_wear;
    float custom_rough = -1.0f;
    float custom_sheen = -1.0f;
    bool is_lukas_wool_coat = false;

    if ((m == M::ClothLayer1Shirt || m == M::ClothLayer3Accent) && c[3] > 0.01f && c[3] < 0.12f) {
      // SOTA Matte-Satin 4-Way Stretch Polyamide/Elastane Athletic Swimwear Tricot (`HannahWhiteSwimsuit` &
      // `HannahNavySwimsuit`, calibrated 1:1 to `front_body_swimsuit_2k.png` & `back_body_swimsuit_2k.png`!):
      const bool is_binding_trim = (m == M::ClothLayer3Accent);
      const bool is_dark_swim = (base_luma < 0.25f);
      const float warp_k = std::sin(hit.pos.x * 2850.0f + hit.pos.z * 2150.0f);
      const float course_k = std::sin(hit.pos.y * 3400.0f);
      const float soft_tension = (tx_vnoise3(hit.pos * 28.0f) - 0.5f);
      // Twin-needle coverstitch micro-dashes along inner edge of the 8.5 mm folded elastic binding band
      const float cov_band = is_binding_trim ? (1.0f - smoothstep01(0.76f, 0.86f, hit.ao)) : 0.0f;
      const float cov_stitch = cov_band * smoothstep01(0.25f, 0.75f, std::sin((hit.pos.x + hit.pos.y + hit.pos.z) * 1400.0f));
      V3 t_sw{}, b_sw{};
      if (std::fabs(hit.n_shade.y) < 0.92f) {
        t_sw = norm3(cross3({0.0f, 1.0f, 0.0f}, hit.n_shade));
        b_sw = norm3(cross3(hit.n_shade, t_sw));
      } else {
        const Onb ob = Onb::from_normal(hit.n_shade);
        t_sw = ob.t;
        b_sw = ob.b;
      }
      const float bu = warp_k * 0.015f + soft_tension * 0.014f + cov_stitch * 0.048f;
      const float bv = course_k * 0.012f + soft_tension * 0.012f;
      sp.cls = BsdfClass::ClothCharlie;
      sp.bump_n = norm3(hit.n_shade + t_sw * bu + b_sw * bv);
      sp.tangent = b_sw;
      sp.anisotropy = is_binding_trim ? 0.14f : 0.24f;
      const float ao_k = 0.86f + 0.14f * hit.ao;
      sp.albedo = clamp_v3(base_c * ao_k * (0.985f + 0.025f * soft_tension - 0.055f * cov_stitch), 0.008f, 0.92f);
      sp.roughness = is_binding_trim ? 0.52f : (is_dark_swim ? 0.44f : 0.46f);
      sp.spec_weight = is_binding_trim ? 0.24f : (is_dark_swim ? 0.34f : 0.30f);
      sp.ior = 1.48f;
      sp.sheen_weight = is_binding_trim ? 0.20f : 0.24f;
      sp.sheen_tint = is_dark_swim ? lerp3(sp.albedo, {0.14f, 0.22f, 0.42f}, 0.52f) : V3{0.95f, 0.965f, 1.00f};
      return true;
    }

    if (m == M::ClothLayer1Shirt && base_luma > 0.56f && c[3] > 0.55f) {
      // Phase K2 Crisp Sunlit White 2x2 Vertical Ribbed-Knit Cotton Halter (`kira_port_grid.png` 1:1!):
      // Fine ~3.8 mm cylindrical rib wales wrapping smoothly around the chest + soft interlock cotton micro-loops!
      const float rib_coord = std::atan2(hit.pos.x, std::max(0.04f, hit.pos.z + 0.04f)) * 96.0f + hit.pos.x * 165.0f;
      const float rib_s = std::sin(rib_coord);
      const float rib_c = std::cos(rib_coord);
      const float rib_val = 0.5f + 0.5f * rib_c;
      const float knit_loop = std::sin(hit.pos.y * 1250.0f + rib_s * 1.4f);
      const float soft_fold = (tx_vnoise3(hit.pos * 18.0f) - 0.5f) * 2.2f;
      wv_u = rib_s * 2.65f + soft_fold * 0.45f;
      wv_v = knit_loop * 0.42f + soft_fold * 0.35f;
      base_c = base_c * (0.91f + 0.11f * rib_val + 0.03f * macro_wear);
      custom_rough = 0.84f;
      custom_sheen = 0.36f;
    } else if (m == M::ClothLayer1Shirt && base_luma > 0.56f) {
      // Phase H4/H34 Crisp matte white surgical cotton scrub poplin w/ natural diagonal waist-cinch gravity drape folds!
      const float poplin_x = std::sin(hit.pos.x * 860.0f + hit.pos.z * 420.0f);
      const float poplin_y = std::sin(hit.pos.y * 860.0f);
      const float weft_xy = poplin_x * poplin_y;
      const float wrk_base = tx_vnoise3(hit.pos * 19.0f);
      const float belt_fold = std::sin((hit.pos.y * 24.0f + std::fabs(hit.pos.x) * 18.0f) + wrk_base * 3.2f) *
                              smoothstep01(0.05f, 0.35f, std::fabs(hit.n_shade.z));
      const float wrk_x = (tx_vnoise3(hit.pos * 19.0f + V3{0.4f, 0.0f, 0.0f}) - wrk_base) * 7.2f +
                          (tx_vnoise3(hit.pos * 48.0f + V3{0.3f, 0.0f, 0.0f}) - tx_vnoise3(hit.pos * 48.0f)) * 3.2f + belt_fold * 1.45f;
      const float wrk_y = (tx_vnoise3(hit.pos * 19.0f + V3{0.0f, 0.4f, 0.0f}) - wrk_base) * 7.2f +
                          (tx_vnoise3(hit.pos * 48.0f + V3{0.0f, 0.3f, 0.0f}) - tx_vnoise3(hit.pos * 48.0f)) * 3.2f + belt_fold * 2.10f;
      const float stitch_band = smoothstep01(0.84f, 0.94f, hit.ao) * (1.0f - smoothstep01(0.95f, 0.99f, hit.ao));
      const float stitch_dash = stitch_band * smoothstep01(0.15f, 0.72f, std::sin((hit.pos.x + hit.pos.y) * 540.0f));
      wv_u = poplin_x * 0.85f + wrk_x + stitch_dash * 0.65f;
      wv_v = poplin_y * 0.85f + wrk_y + stitch_band * std::sin(hit.pos.x * 180.0f) * 0.35f;
      base_c = base_c * (0.92f + 0.12f * wrk_base + 0.022f * weft_xy - 0.045f * stitch_dash) * V3{0.98f, 0.99f, 1.00f};
      custom_rough = 0.82f;
      custom_sheen = 0.30f;
    } else if (m == M::ClothLayer2Trousers) {
      if (base_luma > 0.58f) {
        const float wrk_x = (tx_vnoise3(hit.pos * 20.0f + V3{0.4f, 0.0f, 0.0f}) - tx_vnoise3(hit.pos * 20.0f)) * 3.6f;
        const float wrk_y = (tx_vnoise3(hit.pos * 20.0f + V3{0.0f, 0.4f, 0.0f}) - tx_vnoise3(hit.pos * 20.0f)) * 3.6f;
        wv_u = std::sin(hit.pos.x * 460.0f) * 0.70f + wrk_x;
        wv_v = std::sin(hit.pos.y * 460.0f) * 0.70f + wrk_y;
        custom_rough = 0.80f;
        custom_sheen = 0.30f;
      } else if (base_c.y > base_c.z * 1.15f && base_luma < 0.28f) {
        // Olive-drab waffle-knit thermal jersey (Hannah Ref 2 & 3!): fine horizontal ribs + subtle vertical waffle grid!
        const float hrib = std::sin(hit.pos.y * 1950.0f + tx_vnoise3(hit.pos * 38.0f) * 2.2f);
        const float wale = std::sin(hit.pos.x * 1150.0f + hit.pos.z * 850.0f);
        const float waffle = 0.72f + 0.28f * wale * hrib;
        const float rib_crest = smoothstep01(-0.42f, 0.52f, hrib);
        wv_u = wale * 0.88f + hrib * 0.45f;
        wv_v = hrib * 1.55f;
        base_c = base_c * (0.78f + 0.30f * rib_crest) * waffle;
        custom_rough = 0.90f;
        custom_sheen = 0.42f;
      } else {
      // Fine 1.5 mm 45-deg diagonal 14oz indigo denim twill + authentic washed thigh fade + hip whiskering + stitched J-fly seam (Lukas Ref 1!)
      // Floor-relative pelvis height (`y_pelv = 0` at hip/fly, `+0.08` at waistband, `-0.20` at mid-thigh!)
      const float y_pelv = (hit.pos.y - opt.floor_y_m) - 0.94f;
      const float diag = std::sin((hit.pos.x + hit.pos.y) * 3200.0f + hit.pos.z * 2100.0f);
      const float weave_m = tx_vnoise3(hit.pos * 220.0f) - 0.5f;
      const float slub = tx_vnoise3({hit.pos.x * 54.0f, hit.pos.y * 9.5f, hit.pos.z * 54.0f}) - 0.5f;
      const float thigh_fade = smoothstep01(0.02f, -0.18f, y_pelv) * (1.0f - smoothstep01(-0.46f, -0.70f, y_pelv)) *
                               smoothstep01(0.025f, 0.105f, std::fabs(hit.pos.x)) * (1.0f - smoothstep01(0.145f, 0.21f, std::fabs(hit.pos.x))) *
                               clamp01(hit.n_shade.z);
      const float whisk_env = std::exp(-std::pow((y_pelv - 0.01f) / 0.10f, 2.0f)) *
                              smoothstep01(0.022f, 0.165f, std::fabs(hit.pos.x)) * clamp01(hit.n_shade.z);
      const float whisk = smoothstep01(0.40f, 0.92f, std::sin(y_pelv * 124.0f + std::fabs(hit.pos.x) * 32.0f)) * whisk_env;
      const float fly_seam = std::exp(-std::pow((hit.pos.x + 0.012f) / 0.0052f, 2.0f)) *
                             smoothstep01(-0.14f, -0.04f, y_pelv) * (1.0f - smoothstep01(0.05f, 0.11f, y_pelv)) *
                             clamp01(hit.n_shade.z);
      const float fly_stitch = fly_seam * smoothstep01(0.20f, 0.68f, std::sin(hit.pos.y * 620.0f));
      // Classic curved front scoop hip pockets + crisp twin ochre denim topstitching (Lukas Ref 1 jeans!)
      const float ax_j = std::fabs(hit.pos.x);
      const float pocket_curve = std::hypot((ax_j - 0.138f) / 0.058f, (y_pelv - 0.075f) / 0.068f);
      const float pocket_seam = std::exp(-std::pow((pocket_curve - 1.0f) / 0.085f, 2.0f)) *
                                (1.0f - smoothstep01(0.205f, 0.235f, ax_j)) * clamp01(hit.n_shade.z);
      const float pocket_stitch = pocket_seam * smoothstep01(0.10f, 0.62f, std::sin((ax_j * 1.15f + hit.pos.y) * 680.0f));
      const float belt_loop = (ax_j > 0.056f && ax_j < 0.074f && y_pelv > 0.00f && y_pelv < 0.085f)
                                  ? std::exp(-std::pow((y_pelv - 0.042f) / 0.042f, 4.0f)) * clamp01(hit.n_shade.z)
                                  : 0.0f;
      wv_u = diag * 0.78f + weave_m * 0.95f + fly_seam * 2.10f + pocket_seam * 1.45f + belt_loop * 1.20f;
      wv_v = std::sin((hit.pos.x - hit.pos.y) * 1650.0f) * 0.32f + whisk * 1.15f;
      // Phase K24 Authentic Vintage Stonewashed Light-Blue Cotton Denim (white faded cotton weft slubs + high-contrast
      // dark-indigo whisker valleys & pocket/fly shadow seams -> kills flat baby-blue plastic shorts on Kira!)
      const float seam_wear = smoothstep01(0.80f, 0.95f, hit.ao) * 0.22f;
      const bool is_light_summer_denim = (base_luma > 0.11f && base_c.z > base_c.x * 1.40f);
      const float fade_w = is_light_summer_denim ? 0.44f : 0.42f;
      const float whisk_w = is_light_summer_denim ? 0.50f : 0.34f;
      const float slub_w = is_light_summer_denim ? 0.28f : 0.14f;
      if (is_light_summer_denim) {
        // Dark indigo valley troughs between hip whiskers & along pocket/fly stitch channels
        const float whisk_valley = (1.0f - smoothstep01(-0.20f, 0.45f, std::sin(y_pelv * 124.0f + std::fabs(hit.pos.x) * 32.0f))) * whisk_env;
        const float indigo_grain = clamp01(0.5f - 0.5f * diag) * 0.14f + std::max(0.0f, -slub) * 0.22f;
        base_c = base_c * (1.0f - 0.26f * whisk_valley - 0.24f * pocket_seam - 0.20f * fly_seam - indigo_grain);
      }
      const V3 denim_fade_col = is_light_summer_denim
                                    ? V3{0.58f, 0.62f, 0.67f}
                                    : (base_c * 1.55f + V3{0.026f, 0.032f, 0.044f});
      base_c = lerp3(base_c, denim_fade_col,
                     clamp01(0.5f + 0.5f * diag) * (is_light_summer_denim ? 0.14f : 0.08f) +
                         std::max(0.0f, weave_m) * (is_light_summer_denim ? 0.16f : 0.10f) +
                         thigh_fade * fade_w + whisk * whisk_w + pocket_seam * 0.26f + belt_loop * 0.22f +
                         std::max(0.0f, slub) * slub_w + seam_wear + fly_seam * 0.28f);
      base_c = lerp3(base_c, V3{0.34f, 0.23f, 0.10f}, clamp01(fly_stitch * 0.66f + pocket_stitch * 0.58f));  // Classic ochre denim topstitch!
      }
    } else if (m == M::ClothLayer1Knit) {
      const bool is_olive_thermal = (base_c.y > base_c.z * 1.18f && base_luma < 0.28f);
      const bool is_heather_marl = (std::fabs(base_c.x - base_c.z) < 0.06f && base_luma > 0.03f && base_luma < 0.58f);
      if (is_olive_thermal) {
        const float hrib = std::sin(hit.pos.y * 1950.0f + tx_vnoise3(hit.pos * 38.0f) * 2.2f);
        const float wale = std::sin(hit.pos.x * 1150.0f + hit.pos.z * 850.0f) * 0.28f;
        const float rib_crest = smoothstep01(-0.42f, 0.52f, hrib);
        wv_u = wale;
        wv_v = hrib * 1.85f;
        base_c = base_c * (0.80f + 0.28f * rib_crest);
        custom_rough = 0.90f;
        custom_sheen = 0.44f;
      } else if (is_heather_marl) {
        // Salt-and-pepper heather marl wool sweater (Lukas!): rich 2-ply twisted charcoal & oatmeal flecks + true
        // interlocking stockinette V-knit wales, plus bold 2x2 radial ribbing on crewneck & hem (`ao in [0.705..0.755]`)!
        const bool is_rib_band = (hit.ao > 0.705f && hit.ao < 0.755f);
        const float fleck_a = tx_vnoise3(hit.pos * 240.0f);
        const float fleck_b = tx_vnoise3(hit.pos * 510.0f + V3{4.2f, 1.9f, 7.1f});
        const float fleck_c = tx_vnoise3(hit.pos * 98.0f + V3{1.1f, 6.4f, 3.2f});
        const float marl = (fleck_a * 0.50f + fleck_b * 0.34f + fleck_c * 0.16f) - 0.5f;
        if (is_rib_band) {
          const float r_ang = std::atan2(hit.pos.x, hit.pos.z + 1e-4f);
          const float rib2x2 = std::sin(r_ang * 78.0f);
          const float rib_c = smoothstep01(-0.40f, 0.55f, rib2x2);
          wv_u = rib2x2 * 3.10f;
          wv_v = std::sin(hit.pos.y * 540.0f) * 1.10f;
          base_c = base_c * (0.64f + 0.48f * marl + 0.24f * rib_c);
        } else {
          // Procedural interlocking downward-pointing stockinette V-stitch loops (~4.3 mm gauge)!
          const float wale_u = hit.pos.x * 230.0f + hit.pos.z * 175.0f;
          const float wale_fr = wale_u - std::floor(wale_u);
          const float v_side = std::fabs(wale_fr - 0.5f) * 2.0f;
          const float course_v = hit.pos.y * 310.0f + v_side * 0.58f;
          const float v_loop = std::sin(course_v * 2.0f * kPi) * (0.35f + 0.65f * std::sin(wale_fr * kPi));
          const float stitch_cleft = smoothstep01(0.06f, 0.24f, v_side);
          wv_u = std::sin(wale_fr * 2.0f * kPi) * 2.45f;
          wv_v = v_loop * 1.90f;
          base_c = lerp3(base_c, base_c * V3{0.80f, 0.81f, 0.83f}, 0.58f) *
                   std::clamp(0.72f + 0.64f * marl + 0.22f * stitch_cleft * (0.5f + 0.5f * v_loop), 0.52f, 1.12f);
        }
        custom_rough = 0.91f;
        custom_sheen = 0.44f;
      } else {
        const float rib = std::sin(hit.pos.x * 240.0f + hit.pos.z * 180.0f);
        const float purl = std::sin(hit.pos.y * 460.0f);
        wv_u = rib * 1.65f;
        wv_v = purl * 1.15f;
        base_c = base_c * (0.90f + 0.16f * (0.5f + 0.5f * rib));
      }
    } else if (m == M::ClothLayer0Heavy) {
      // Robustly differentiate Hannah's dark-navy ripstop trauma vest (over bright white scrubs) vs
      // Lukas's boiled-wool Melton navy work coat (over cool heather-grey sweater)!
      const bool is_ripstop_vest = (opt.cloth.cloth_color0[2] > opt.cloth.cloth_color0[0] * 2.1f &&
                                    opt.cloth.cloth_color1[0] > 0.55f);
      is_lukas_wool_coat = (!is_ripstop_vest && opt.cloth.cloth_color0[2] > opt.cloth.cloth_color0[0] * 1.3f &&
                            opt.cloth.cloth_color0[0] < 0.07f && opt.cloth.cloth_color1[0] < 0.22f);
      const float nap = tx_vnoise3(hit.pos * 210.0f) - 0.5f;
      const float fine = tx_vnoise3(hit.pos * 490.0f) - 0.5f;
      const float wool_speck = smoothstep01(0.72f, 0.94f, tx_vnoise3(hit.pos * 640.0f + V3{2.1f, 5.3f, 1.7f}));
      const float drape_base = tx_vnoise3(hit.pos * 16.0f);
      const float drape_x = (tx_vnoise3(hit.pos * 16.0f + V3{0.38f, 0.0f, 0.0f}) - drape_base) * (is_ripstop_vest ? 3.4f : 3.6f);
      const float drape_y = (tx_vnoise3(hit.pos * 16.0f + V3{0.0f, 0.38f, 0.0f}) - drape_base) * (is_ripstop_vest ? 2.6f : 2.8f);
      float rip = 0.0f;
      float wool_twill = 0.0f;
      if (is_ripstop_vest) {
        const float rip_x = smoothstep01(0.91f, 0.985f, std::fabs(std::sin(hit.pos.x * 580.0f + hit.pos.z * 420.0f)));
        const float rip_y = smoothstep01(0.91f, 0.985f, std::fabs(std::sin(hit.pos.y * 580.0f)));
        rip = std::max(rip_x, rip_y) * 0.46f;
      } else if (is_lukas_wool_coat) {
        // Authentic brushed 2/2 diagonal twill boiled Melton wool weave (Lukas Ref 1!)
        const float tw_ph = (hit.pos.x + hit.pos.y * 0.85f + hit.pos.z * 0.35f) * 340.0f + tx_vnoise3(hit.pos * 24.0f) * 2.8f;
        wool_twill = std::sin(tw_ph) * 0.5f + 0.5f;
      }
      const float edge_patina = smoothstep01(0.86f, 0.96f, hit.ao) * (is_ripstop_vest ? 0.04f : 0.08f);
      wv_u = nap * (is_ripstop_vest ? 1.15f : 2.20f) + drape_x + rip * 0.35f + (wool_twill - 0.5f) * 1.05f;
      wv_v = fine * (is_ripstop_vest ? 1.00f : 1.85f) + drape_y + rip * 0.35f - (wool_twill - 0.5f) * 0.90f;
      if (is_ripstop_vest) {
        base_c = base_c * (0.94f + 0.14f * nap + 0.06f * (drape_base - 0.5f) + 0.20f * rip + edge_patina);
      } else {
        base_c = base_c * ((0.82f + 0.28f * nap + 0.16f * (drape_base - 0.5f) + 0.14f * (wool_twill - 0.5f) + edge_patina) *
                           (is_lukas_wool_coat ? 0.78f : 1.0f)) +
                 V3{0.010f, 0.012f, 0.018f} * wool_speck;
      }
      custom_rough = is_ripstop_vest ? 0.82f : 0.92f;
      custom_sheen = is_ripstop_vest ? 0.28f : 0.66f;
    } else if (m == M::ClothLayer3Accent && base_c.z > base_c.x * 1.35f && base_luma > 0.18f) {
      // Sky-cobalt matte-satin nitrile medical exam gloves (Hannah!): thin limp elastomer crease folds + latex sheen!
      sp.cls = BsdfClass::DiffuseOpaque;
      const float g_base = tx_vnoise3(hit.pos * 44.0f);
      const float gx_g = (tx_vnoise3(hit.pos * 44.0f + V3{0.35f, 0.0f, 0.0f}) - g_base) * 3.4f;
      const float gy_g = (tx_vnoise3(hit.pos * 44.0f + V3{0.0f, 0.35f, 0.0f}) - g_base) * 2.8f;
      const Onb ob_g = Onb::from_normal(hit.n_shade);
      // Phase H27 Soft Pastel Sky-Blue Matte-Satin Nitrile Medical Exam Gloves (Ref 2 & 3!):
      sp.albedo = clamp_v3(base_c * V3{0.92f, 0.98f, 1.04f} * (0.84f + 0.16f * hit.ao) * (0.94f + 0.12f * g_base), 0.02f, 0.92f);
      sp.roughness = 0.34f;
      sp.spec_weight = 0.46f;
      sp.clearcoat_weight = 0.24f;
      sp.clearcoat_rough = 0.28f;
      sp.ior = 1.46f;
      sp.bump_n = norm3(hit.n_shade + ob_g.t * (gx_g * 0.135f) + ob_g.b * (gy_g * 0.135f));
      return true;
    }

    if (m == M::ClothLayer1Shirt && opt.cloth.cloth_pattern[0] > 0.3f) {
      const float px = std::fabs(std::sin(hit.pos.x * 78.0f));
      const float py = std::fabs(std::sin(hit.pos.y * 78.0f));
      const float stripe = smoothstep01(0.76f, 0.94f, std::max(px, py));
      base_c = lerp3(base_c, base_c * 0.28f, stripe * opt.cloth.cloth_pattern[0] * 0.72f);
    }
    if (opt.cloth.cloth_pattern[2] > 0.1f) {
      const float grime = smoothstep01(0.35f, 0.85f, tx_vnoise3(hit.pos * 9.5f)) * opt.cloth.cloth_pattern[2];
      base_c = base_c * (1.0f - 0.32f * grime);
    }

    // Align textile micro-bump tangent frame cleanly to world vertical (`+Y`) so horizontal thermal ribs,
    // vertical knit V-wales, denim twill & cotton laundry creases catch crisp directional raking light!
    V3 t_tx{}, b_tx{};
    if (std::fabs(hit.n_shade.y) < 0.92f) {
      t_tx = norm3(cross3({0.0f, 1.0f, 0.0f}, hit.n_shade));
      b_tx = norm3(cross3(hit.n_shade, t_tx));
    } else {
      const Onb ob = Onb::from_normal(hit.n_shade);
      t_tx = ob.t;
      b_tx = ob.b;
    }
    sp.bump_n = norm3(hit.n_shade + t_tx * (wv_u * 0.078f) + b_tx * (wv_v * 0.064f));
    sp.albedo = clamp_v3(base_c * (0.84f + 0.16f * hit.ao) * (1.0f + 0.08f * macro_wear), 0.005f, 0.95f);
    sp.roughness = (custom_rough > 0.0f) ? custom_rough : ((m == M::ClothLayer1Knit) ? 0.86f : ((m == M::ClothLayer0Heavy) ? 0.78f : 0.70f));
    // Preserve deep rich navy wool chroma under warm sunlight while catching authentic boiled-wool nap sheen!
    if (is_lukas_wool_coat) {
      sp.sheen_weight = 0.34f;
      sp.sheen_tint = lerp3(sp.albedo, {0.10f, 0.14f, 0.26f}, 0.48f);
    } else if (base_luma < 0.055f && base_c.z > base_c.x * 1.35f) {
      sp.sheen_weight = 0.40f;
      sp.sheen_tint = lerp3(sp.albedo, {0.14f, 0.20f, 0.36f}, 0.52f);
    } else {
      sp.sheen_weight = (custom_sheen > 0.0f) ? custom_sheen : ((m == M::ClothLayer1Knit) ? 0.62f : 0.36f);
      sp.sheen_tint = lerp3(sp.albedo, {0.95f, 0.95f, 0.96f}, 0.55f);
    }
    return true;
  }

  // 2. Saddle Leather / Matte Black Tactical Nylon & Rubber / Pale Khaki Canvas Belt / Natural Birch Wood (`194u`) & Brushed Metal (`195u`)
  if (m == M::GearLeather) {
    sp.cls = BsdfClass::DiffuseOpaque;
    if (hit.ao > 0.945f) {
      // Phase K7 Pale Khaki-Sand Woven Cotton Canvas D-Ring Belt Webbing (`KiraDenimHalter` Main Concept!)
      sp.cls = BsdfClass::ClothCharlie;
      const float warp = std::sin(hit.pos.x * 1350.0f + hit.pos.z * 1350.0f);
      const float weft = std::sin(hit.pos.y * 1550.0f + warp * 0.8f);
      const float twill = 0.5f + 0.5f * std::sin((hit.pos.x + hit.pos.y * 1.4f + hit.pos.z) * 1150.0f);
      const float slub_c = tx_vnoise3(hit.pos * 120.0f) - 0.5f;
      const Onb ob_c = Onb::from_normal(hit.n_shade);
      sp.bump_n = norm3(hit.n_shade + ob_c.t * (warp * 0.055f) + ob_c.b * (weft * 0.055f));
      sp.albedo = clamp_v3(V3{0.66f, 0.59f, 0.45f} * (0.90f + 0.14f * twill + 0.10f * slub_c), 0.18f, 0.88f);
      sp.roughness = 0.84f;
      sp.spec_weight = 0.16f;
      sp.sheen_weight = 0.28f;
      sp.sheen_tint = {0.86f, 0.82f, 0.72f};
      sp.ior = 1.44f;
    } else if (hit.ao > 0.895f) {
      // Warm European pale silver-birch plywood clipboard (Lukas Ref 1!) with crisp laminated grain & specular wood sheen!
      const float ring = std::sin(hit.pos.x * 165.0f + tx_vnoise3(hit.pos * 18.0f) * 3.8f) * 0.5f + 0.5f;
      const float wg = (tx_vnoise3({hit.pos.x * 22.0f, hit.pos.y * 140.0f, hit.pos.z * 22.0f}) - 0.5f) * 0.72f +
                       (ring - 0.5f) * 0.36f;
      const Onb ob_w = Onb::from_normal(hit.n_shade);
      sp.bump_n = norm3(hit.n_shade + ob_w.t * (wg * 0.075f));
      sp.albedo = clamp_v3(V3{0.67f, 0.52f, 0.35f} * (0.88f + 0.24f * wg), 0.14f, 0.86f);
      sp.roughness = std::clamp(0.48f + 0.08f * wg, 0.34f, 0.68f);
      sp.spec_weight = 0.34f;
      sp.ior = 1.48f;
    } else if (hit.ao < 0.755f) {
      // Matte black tactical nylon webbing (fine horizontal weave ribs!), stethoscope tubing, Motorola radio & trauma shears!
      const float grain = tx_vnoise3(hit.pos * 180.0f) - 0.5f;
      const float web_rib = std::sin(hit.pos.y * 1450.0f + hit.pos.x * 420.0f) * 0.5f + 0.5f;
      const Onb ob_g = Onb::from_normal(hit.n_shade);
      sp.bump_n = norm3(hit.n_shade + ob_g.b * ((web_rib - 0.5f) * 0.055f) + ob_g.t * (grain * 0.04f));
      sp.albedo = clamp_v3(V3{0.036f, 0.038f, 0.042f} * (0.88f + 0.16f * grain + 0.10f * web_rib), 0.012f, 0.12f);
      sp.roughness = std::clamp(0.46f + 0.08f * grain - 0.04f * web_rib, 0.30f, 0.66f);
      sp.spec_weight = 0.44f;
      sp.ior = 1.49f;
    } else if (hit.ao < 0.795f) {
      // Muted medical crimson triage marker / tourniquet tab peeking beside white gauze (Hannah Ref 2/3!)
      sp.albedo = {0.42f, 0.075f, 0.068f};
      sp.roughness = 0.44f;
      sp.spec_weight = 0.36f;
      sp.ior = 1.47f;
    } else if (hit.ao > 0.858f && hit.ao <= 0.895f) {
      // Phase K4 Warm Caramel Vulcanized Gum-Rubber Skate Sneaker Foxing Sole (Kira Main Concept!)
      const float rub = tx_vnoise3(hit.pos * 190.0f) - 0.5f;
      sp.albedo = clamp_v3(V3{0.34f, 0.21f, 0.11f} * (0.90f + 0.18f * rub), 0.08f, 0.58f);
      sp.roughness = std::clamp(0.58f + 0.08f * rub, 0.44f, 0.72f);
      sp.spec_weight = 0.28f;
      sp.ior = 1.46f;
    } else {
      const float grain = tx_vnoise3(hit.pos * 140.0f) - 0.5f;
      sp.albedo = clamp_v3(V3{0.14f, 0.075f, 0.042f} * (0.85f + 0.25f * grain) * (0.75f + 0.25f * hit.ao), 0.01f, 0.45f);
      sp.roughness = std::clamp(0.42f + 0.10f * grain, 0.25f, 0.62f);
      sp.spec_weight = 0.52f;
      sp.ior = 1.48f;
    }
    return true;
  }
  if (m == M::GearMetalHardware) {
    sp.cls = BsdfClass::MetalHardware;
    // Differentiate metallic hardware by vertex AO sentinel:
    //   ao > 0.975 -> Warm woven gold embroidery trim & chevrons (Lukas union shield patch!)
    //   ao < 0.64  -> Matte dark gunmetal anodized zippers (Hannah vest tracks & hip pockets!)
    //   else       -> Brushed aluminum/stainless clipboards, trauma shears, stethoscope chestpiece & buckles!
    const float brush = (tx_vnoise3({hit.pos.x * 185.0f, hit.pos.y * 36.0f, hit.pos.z * 185.0f}) - 0.5f) * 0.09f;
    const float micro_s = (tx_vnoise3({hit.pos.x * 520.0f, hit.pos.y * 90.0f, hit.pos.z * 520.0f}) - 0.5f) * 0.045f;
    if (hit.ao > 0.975f) {
      sp.albedo = clamp_v3(V3{0.80f + brush * 0.4f, 0.62f + brush * 0.3f, 0.22f}, 0.15f, 0.92f);
      sp.metallic = 0.62f;
      sp.roughness = 0.36f;
    } else if (hit.ao >= 0.635f && hit.ao < 0.745f) {
      // Satin bead-blasted brushed aluminum clipboard & casing (Ref 3 wide aluminum slab!)
      const Onb ob_a = Onb::from_normal(hit.n_shade);
      sp.bump_n = norm3(hit.n_shade + ob_a.t * (brush * 0.34f + micro_s * 0.20f));
      sp.albedo = clamp_v3(V3{0.56f + brush, 0.58f + brush, 0.62f + brush}, 0.42f, 0.80f);
      sp.metallic = 0.84f;
      sp.roughness = std::clamp(0.30f + brush * 0.45f + micro_s * 0.28f, 0.22f, 0.46f);
    } else if (hit.ao < 0.635f) {
      sp.albedo = clamp_v3(V3{0.14f + brush * 0.25f, 0.15f + brush * 0.25f, 0.18f + brush * 0.25f}, 0.06f, 0.32f);
      sp.metallic = 0.78f;
      sp.roughness = 0.42f;
    } else {
      const Onb ob_m = Onb::from_normal(hit.n_shade);
      sp.bump_n = norm3(hit.n_shade + ob_m.t * (brush * 0.28f + micro_s * 0.22f));
      sp.albedo = clamp_v3(V3{0.76f + brush, 0.78f + brush, 0.81f + brush}, 0.50f, 0.92f);
      sp.metallic = 0.80f;
      sp.roughness = std::clamp(0.24f + brush * 0.55f + micro_s * 0.35f, 0.16f, 0.38f);
    }
    return true;
  }

  return false;
}

}  // namespace bs::render::pt_detail
