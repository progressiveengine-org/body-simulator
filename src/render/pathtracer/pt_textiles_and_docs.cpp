// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase L&H-3: Physically Based Textiles, High-Resolution 2D Procedural Printed Clipboard Documents,
 * Boiled Wool / Ripstop Tactical Vest / Waffle Thermal / Heather Marl Sweater / Denim / Cotton Scrubs,
 * Birch Plywood, Matte Black Tactical Nylon/Rubber & Brushed Steel Hardware for CPU Path Tracer.
 */
#include "render/pathtracer/pt_cloth_microyarn.h"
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
  const float paper_grain = (tx_vnoise3(hit.pos * 220.0f) - 0.5f) * 0.025f +
                            (tx_vnoise3(hit.pos * 540.0f + V3{1.7f, 4.1f, 2.3f}) - 0.5f) * 0.015f;
  V3 paper{0.84f + paper_grain, 0.83f + paper_grain, 0.80f + paper_grain};
  const float v = clamp01((hit.v_uv - 0.02f) / 0.96f);  // 0 bottom -> 1 top

  if (hit.u_uv < 0.50f) {
    // SOTA #01 Lukas Weber Ref 1 / 8K Municipal Document Sheet:
    //   - Upper half (`v in 0.57..0.94`): Crisp German council / municipal zoning table w/ ruled columns & dark printed glyph lines
    //   - Lower half (`v in 0.05..0.57`): Detailed Baunatal technical street map (Bauna river, sage parks, peach blocks,
    //     charcoal local road grid, golden secondary arterial, vermilion highway, cobalt municipal ring road & compass!)
    const float u = clamp01((hit.u_uv - 0.02f) / 0.46f);
    const bool in_margin = (u < 0.045f || u > 0.955f || v < 0.045f || v > 0.945f);
    paper = {0.87f, 0.84f, 0.77f};
    if (!in_margin) {
      // Crisp double municipal sheet neatline border around the printed panel
      if (u < 0.056f || u > 0.944f || v < 0.056f || v > 0.934f) {
        paper = {0.19f, 0.20f, 0.23f};
      } else if (u < 0.062f || u > 0.938f || v < 0.062f || v > 0.928f) {
        paper = {0.82f, 0.80f, 0.74f};
      } else if (v < 0.57f) {
        // ---- BAUNATAL TECHNICAL STREET MAP (Lower Panel) ----
        const float mu = (u - 0.062f) / 0.876f;
        const float mv = (v - 0.062f) / 0.508f;
        paper = {0.85f, 0.82f, 0.74f};
        // Subtle pale-blue coordinate survey grid
        const float gfx = std::fabs(std::sin(mu * 14.0f * kPi));
        const float gfy = std::fabs(std::sin(mv * 8.0f * kPi));
        if (gfx < 0.025f || gfy < 0.025f) paper = {0.76f, 0.79f, 0.81f};
        // Sage-green public park & woodland blocks
        const float park_n = tx_vnoise3({mu * 4.8f + 1.4f, mv * 4.2f + 2.3f, 0.7f});
        if (park_n > 0.56f) paper = {0.56f, 0.73f, 0.49f};
        // Warm buff/terracotta urban residential blocks
        const float block_n = tx_vnoise3({mu * 8.6f + 4.7f, mv * 7.6f + 1.1f, 2.2f});
        if (park_n <= 0.56f && block_n > 0.54f && block_n < 0.68f) paper = {0.88f, 0.74f, 0.61f};
        // Winding pale-cerulean Bauna river channel w/ darker shoreline rim
        const float river_y = 0.24f + 0.13f * std::sin(mu * 5.2f + 0.5f);
        const float r_d = std::fabs(mv - river_y);
        if (r_d < 0.026f) paper = {0.46f, 0.68f, 0.86f};
        else if (r_d < 0.036f) paper = {0.32f, 0.48f, 0.62f};
        // Dark charcoal municipal street grid + secondary diagonals
        const float gx = std::fabs(std::sin((mu * 6.4f + mv * 0.55f) * kPi));
        const float gy = std::fabs(std::sin((mv * 5.6f - mu * 0.45f) * kPi));
        if (gx < 0.068f || gy < 0.074f) paper = {0.23f, 0.24f, 0.27f};
        // Secondary cross-avenues & cul-de-sacs
        if (std::fabs(mu * 0.85f + mv * 0.55f - 0.56f) < 0.022f || std::fabs(mv - (0.42f + 0.24f * std::cos(mu * 4.2f))) < 0.024f) {
          paper = {0.28f, 0.29f, 0.32f};
        }
        // Major golden-amber arterial road (Bundesstrasse)
        if (std::fabs(mv - (0.46f + 0.24f * mu)) < 0.030f) paper = {0.90f, 0.70f, 0.28f};
        if (std::fabs(mv - (0.46f + 0.24f * mu)) < 0.007f) paper = {0.92f, 0.82f, 0.52f};
        // Vermilion-red diagonal expressway / rail corridor
        if (std::fabs(mv - (0.68f - 0.44f * mu)) < 0.019f) paper = {0.80f, 0.30f, 0.24f};
        // Cobalt-blue municipal ring road / roundabout
        const float sec_r = std::hypot(mu - 0.48f, mv - 0.45f);
        if (std::fabs(sec_r - 0.27f) < 0.015f) paper = {0.20f, 0.42f, 0.74f};
        // Tiny red-dot center mark & crosshair coordinates
        if (std::hypot(mu - 0.48f, mv - 0.45f) < 0.026f) paper = {0.82f, 0.20f, 0.16f};
      } else {
        // ---- MUNICIPAL COUNCIL ROSTER / TABLE (Upper Panel) ----
        const float tu = (u - 0.062f) / 0.876f;
        const float tv = (v - 0.570f) / 0.358f;
        paper = {0.88f, 0.86f, 0.80f};
        // Bold dark-blue header bar
        if (tv > 0.90f) {
          paper = (tu < 0.72f) ? V3{0.19f, 0.25f, 0.36f} : V3{0.64f, 0.68f, 0.73f};
        } else {
          const float row_f = (tv / 0.90f) * 13.0f;
          const float row_fr = row_f - std::floor(row_f);
          const int row_i = static_cast<int>(std::floor(row_f));
          // Horizontal row rules & 3 crisp vertical column dividers
          if (row_fr < 0.12f || std::fabs(tu - 0.28f) < 0.012f || std::fabs(tu - 0.66f) < 0.012f) {
            paper = {0.20f, 0.22f, 0.26f};
          } else if (row_fr > 0.30f && row_fr < 0.74f) {
            // Deterministic crisp printed word/symbol cells (replaces mushy blobs with legible ink lines)
            const float col_u = (tu < 0.27f) ? (tu / 0.27f) : ((tu < 0.65f) ? ((tu - 0.29f) / 0.36f) : ((tu - 0.67f) / 0.32f));
            const float cell_f = col_u * 13.0f;
            const float cell_fr = cell_f - std::floor(cell_f);
            const int cell_i = static_cast<int>(std::floor(cell_f));
            const float glyph_h = tx_vnoise3({static_cast<float>(cell_i) * 3.1f, static_cast<float>(row_i) * 5.7f, static_cast<float>(col_u > 1.0f ? 2 : 0)});
            const float glyph_v = tx_vnoise3({static_cast<float>(cell_i) * 7.3f + 1.2f, row_fr * 8.0f, static_cast<float>(row_i) * 2.3f});
            if (cell_fr > 0.18f && cell_fr < 0.82f && glyph_h > 0.22f && glyph_v > 0.44f) {
              paper = {0.21f, 0.23f, 0.27f};
            }
          }
        }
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
  const bool is_sabine_outfit =
      (opt.cloth.cloth_color3[0] > 0.30f && opt.cloth.cloth_color3[1] > 0.14f &&
       opt.cloth.cloth_color3[1] < 0.26f && opt.cloth.cloth_color3[2] < 0.06f &&
       opt.cloth.cloth_color0[0] > 0.20f && opt.cloth.cloth_color0[0] < 0.32f &&
       opt.cloth.cloth_color0[2] > 0.14f && opt.cloth.cloth_color0[2] < 0.22f);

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
      // SOTA Thin 4-Way Stretch Polyamide/Elastane Athletic Swimwear Tricot (`HannahWhiteSwimsuit`,
      // `HannahNavySwimsuit` & stretch cotton-elastane underwear trim):
      //   - Physical-meter 2-bar warp-knit tricot micro-weave (`SwimwearLycraTricot`) w/ Nyquist LOD
      //   - Subtle anisotropic satin Lycra micro-luster & grazing Fresnel sheen (IOR 1.54 nylon/elastane)
      //   - Delicate twin-needle flat-lock coverstitch micro-bump along strap & neckline borders
      //   - Subtle warm skin-backscatter tinting at grazing stretch points & open knit pores so thin
      //     white fabric reads unmistakably woven and translucent-over-skin rather than matte clay!
      const bool is_binding_trim = (m == M::ClothLayer3Accent);
      const bool is_dark_swim = (base_luma < 0.25f);
      // Unify strap/binding base hue with main swimsuit cloth_color1 when both are swimwear tricot
      // (eliminates any luminance seam where thin shoulder straps meet upper bust!).
      const V3 suit_base_c = (is_binding_trim && opt.cloth.cloth_color1[3] > 0.01f && opt.cloth.cloth_color1[3] < 0.12f)
                                 ? V3{opt.cloth.cloth_color1[0], opt.cloth.cloth_color1[1], opt.cloth.cloth_color1[2]}
                                 : base_c;

      // Continuous orthonormal warp/weft frame across BOTH torso and over-shoulder clavicle/trapezius arch!
      const float sh_top_w = smoothstep01(0.62f, 0.88f, hit.n_shade.y);
      V3 t_tor{};
      if (std::fabs(hit.n_shade.y) < 0.94f) {
        t_tor = norm3(cross3({0.0f, 1.0f, 0.0f}, hit.n_shade));
      } else {
        t_tor = norm3(V3{1.0f, 0.0f, 0.0f} - hit.n_shade * hit.n_shade.x);
      }
      V3 t_sh = V3{1.0f, 0.0f, 0.0f} - hit.n_shade * hit.n_shade.x;
      if (len3(t_sh) < 1e-4f) t_sh = t_tor;
      else t_sh = norm3(t_sh);
      if (dot3(t_sh, t_tor) < 0.0f) t_sh = t_sh * -1.0f;
      const V3 t_sw = norm3(lerp3(t_tor, t_sh, sh_top_w));
      const V3 b_sw = norm3(cross3(hit.n_shade, t_sw));

      // Seamless physical-meter garment coordinates (cylindrical torso blending smoothly over shoulder arch)
      const float ref_r_sw = std::max(0.06f, std::hypot(hit.pos.x, hit.pos.z));
      float u_cyl = 0.0f, v_cyl = 0.0f;
      bs::render::pt::cloth_microyarn_uv_cylindrical(hit.pos, ref_r_sw, 0.0f, u_cyl, v_cyl);
      const float u_sh = hit.pos.x;
      const float v_sh = hit.pos.y + hit.pos.z * ((hit.pos.z >= 0.0f) ? 0.85f : -0.85f);
      const float u_sw = u_cyl + (u_sh - u_cyl) * sh_top_w;
      const float v_sw = v_cyl + (v_sh - v_cyl) * sh_top_w;
      const float fp_sw = bs::render::pt::cloth_microyarn_pixel_footprint(hit, opt);

      bs::render::pt::ClothMicroYarnParams mp_sw{};
      mp_sw.topology = bs::render::pt::ClothWeaveTopology::SwimwearLycraTricot;
      mp_sw.base_color = suit_base_c;
      mp_sw.warp_color = clamp_v3(suit_base_c * V3{1.018f, 1.014f, 1.006f}, 0.004f, 0.96f);
      mp_sw.weft_color = clamp_v3(suit_base_c * V3{0.942f, 0.940f, 0.938f}, 0.004f, 0.96f);
      mp_sw.n_geom = hit.n_shade;
      mp_sw.t_u = t_sw;
      mp_sw.t_v = b_sw;
      mp_sw.u_m = u_sw;
      mp_sw.v_m = v_sw;
      mp_sw.pixel_footprint_m = fp_sw;
      mp_sw.weight_scale = is_binding_trim ? 1.05f : 1.00f;
      mp_sw.twist_scale = 1.0f;
      mp_sw.fuzz_scale = 1.0f;
      const bs::render::pt::ClothMicroYarnEval ce_sw = bs::render::pt::eval_cloth_microyarn(mp_sw);

      // Subtle macro-tension drape ripple + twin-needle flat-lock coverstitch border micro-relief
      const float soft_tension = tx_vnoise3(hit.pos * 32.0f) - 0.5f;
      const float stretch_u = tx_vnoise3({hit.pos.x * 20.0f, hit.pos.y * 56.0f, hit.pos.z * 20.0f}) - 0.5f;
      const float stitch_band = smoothstep01(0.892f, 0.916f, hit.ao) * (1.0f - smoothstep01(0.942f, 0.962f, hit.ao));
      const float cov_band = is_binding_trim ? std::max(stitch_band, (1.0f - smoothstep01(0.922f, 0.958f, hit.ao)) * smoothstep01(0.880f, 0.908f, hit.ao)) : (0.65f * stitch_band);
      const bs::render::pt::SwimwearCoverstitchEval cs_sw =
          bs::render::pt::eval_swimwear_flatlock_coverstitch(u_sw, v_sw, cov_band, fp_sw);

      // Grazing shadow-terminator guard: damp micro-bump cleanly when n_shade diverges from n_geom
      const float ng_ns = clamp01(dot3(hit.n_shade, hit.n_geom));
      const float bump_fade = hit.front_face ? smoothstep01(0.28f, 0.80f, ng_ns) : 0.0f;
      const V3 yarn_dn = (ce_sw.bump_n - hit.n_shade) * (1.18f * bump_fade);
      const float bu_ex = (soft_tension * 0.016f + cs_sw.grad_u * 0.95f) * bump_fade;
      const float bv_ex = (stretch_u * 0.024f + soft_tension * 0.011f + cs_sw.grad_v * 0.95f) * bump_fade;
      sp.cls = BsdfClass::ClothCharlie;
      V3 bn_sw = hit.front_face ? norm3(hit.n_shade + yarn_dn + t_sw * bu_ex + b_sw * bv_ex) : hit.n_geom;
      if (dot3(bn_sw, hit.n_geom) < 0.34f) {
        bn_sw = norm3(lerp3(bn_sw, hit.n_geom, 0.65f));
      }
      sp.bump_n = bn_sw;
      sp.tangent = ce_sw.t_yarn;
      sp.anisotropy = std::clamp(ce_sw.anisotropy + 0.08f + 0.04f * cs_sw.stitch_mask, 0.28f, 0.56f);

      // Contact micro-shadow groove right at thin skin-fabric junction (`hit.ao ~ 0.82..0.89` on binding lip)
      const float contact_groove = is_binding_trim ? (1.0f - smoothstep01(0.818f, 0.898f, hit.ao)) : 0.0f;
      const float eff_ao = is_dark_swim ? hit.ao : std::max(hit.ao, is_binding_trim ? 0.835f : 0.890f);
      const float crease_t = (!hit.front_face && !is_dark_swim) ? 0.0f : clamp01((0.950f - eff_ao) / 0.16f);
      const float graze_rim = (!is_dark_swim) ? (1.0f - smoothstep01(0.32f, 0.86f, ng_ns)) : 0.0f;
      const float y_rel_sw = hit.pos.y - opt.floor_y_m;
      const float strap_thin_w = smoothstep01(1.26f, 1.38f, y_rel_sw);
      const float pore_open = clamp01(1.0f - ce_sw.micro_height_norm);

      if (is_dark_swim) {
        const float ao_k = 0.78f + 0.22f * hit.ao;
        sp.albedo = clamp_v3(ce_sw.albedo * 1.07f * ao_k * cs_sw.groove_ao * (1.0f + 0.014f * soft_tension), 0.006f, 0.90f);
      } else if (!hit.front_face) {
        // Warm translucent two-sided bounce on inner/backfacing thin white swimwear
        sp.albedo = clamp_v3(suit_base_c * V3{1.03f, 1.00f, 0.97f}, 0.008f, 0.93f);
      } else {
        // Keep diffuse white tricot crisp luminous white (~0.80..0.87 linear, below 0.945 clip ceiling!)
        // so anisotropic satin Lycra highlights + grazing Fresnel sheen sparkle over woven micro-relief!
        const V3 white_cal{1.042f, 1.048f, 1.060f};
        const float att_k = is_binding_trim ? 0.16f : 0.22f;
        const V3 crease_atten{1.0f - att_k * crease_t, 1.0f - (att_k * 0.96f) * crease_t, 1.0f - (att_k * 0.88f) * crease_t};
        V3 tricot_c = ce_sw.albedo * white_cal * crease_atten * cs_sw.groove_ao *
                      (1.0f + 0.014f * soft_tension + 0.022f * cs_sw.stitch_mask);

        // Subtle warm skin-backscatter tinting at stretched thin zones, open knit pores & skin-contact groove:
        // adapts gently to live skin melanin so white Lycra reads as thin stretched fabric over living skin!
        const float mel_sw = (opt.skin.flags[3] >= 0.5f) ? std::clamp(opt.skin.pigment[0], 0.014f, 0.46f) : 0.048f;
        const float fair_k = 1.0f - smoothstep01(0.03f, 0.30f, mel_sw);
        const V3 skin_warm = lerp3(V3{0.84f, 0.68f, 0.58f}, V3{0.992f, 0.885f, 0.812f}, fair_k);
        const float bleed_w = clamp01(0.038f + 0.052f * pore_open + 0.072f * graze_rim +
                                      0.034f * strap_thin_w + 0.085f * contact_groove);
        tricot_c = lerp3(tricot_c, tricot_c * skin_warm, bleed_w * 0.72f);
        // Crisp soft skin-contact micro-shadow right at thin folded edge lip (`s=0..1`, ~12% subtle groove!)
        tricot_c = tricot_c * (1.0f - 0.085f * contact_groove);
        sp.albedo = clamp_v3(tricot_c, 0.008f, 0.925f);
      }

      // Nylon-6,6 / elastane IOR 1.54 anisotropic satin-matte tricot + grazing Fresnel micro-luster
      sp.ior = 1.54f;
      sp.roughness = (!hit.front_face && !is_dark_swim)
                         ? 0.48f
                         : std::clamp(ce_sw.roughness - 0.04f + 0.07f * crease_t - 0.055f * cs_sw.stitch_mask +
                                      0.035f * contact_groove, 0.24f, 0.54f);
      sp.spec_weight = (!hit.front_face && !is_dark_swim)
                           ? 0.24f
                           : std::clamp((ce_sw.spec_weight * (1.0f - 0.26f * crease_t) +
                                         0.08f * graze_rim + cs_sw.sheen_boost) * (1.0f - 0.35f * contact_groove),
                                        0.16f, 0.66f);
      sp.clearcoat_weight = (!hit.front_face && !is_dark_swim)
                                ? 0.0f
                                : std::clamp(((is_dark_swim ? 0.16f : (0.15f + 0.07f * graze_rim + 0.03f * strap_thin_w)) *
                                              (1.0f - 0.55f * crease_t) + 0.06f * cs_sw.stitch_mask) *
                                                 (1.0f - 0.55f * contact_groove),
                                             0.0f, 0.28f);
      sp.clearcoat_rough = std::clamp(0.24f + 0.04f * crease_t - 0.03f * cs_sw.stitch_mask, 0.20f, 0.34f);
      sp.sheen_weight = (!hit.front_face && !is_dark_swim)
                            ? 0.44f
                            : std::clamp(ce_sw.fuzz_weight + 0.12f + 0.18f * graze_rim + 0.05f * strap_thin_w, 0.22f, 0.62f);
      sp.sheen_tint = is_dark_swim
                          ? lerp3(sp.albedo, {0.14f, 0.22f, 0.42f}, 0.52f)
                          : ((!hit.front_face)
                                 ? V3{0.98f, 0.96f, 0.94f}
                                 : lerp3(V3{0.97f, 0.98f, 1.00f}, V3{0.99f, 0.95f, 0.91f}, 0.28f * graze_rim + 0.22f * contact_groove));
      return true;
    }

    if (is_sabine_outfit && m == M::ClothLayer0Heavy) {
      // Sabine stone-taupe/greige matte technical hooded shell parka (outer) + cool medium slate-grey
      // inner lining & lapel facing (strictly gated to lapel strip |x|<9.5cm or hood y_rel>1.38m so
      // deep XPBD cloth-fold AO on sleeves/torso NEVER paints dark grey splotches onto the outer shell!).
      const float y_rel_p = hit.pos.y - opt.floor_y_m;
      const bool is_slate_lining = (hit.ao < 0.545f && (std::fabs(hit.pos.x) < 0.095f || y_rel_p > 1.38f));
      const float rip_x = smoothstep01(0.92f, 0.99f, std::fabs(std::sin(hit.pos.x * 640.0f + hit.pos.z * 480.0f)));
      const float rip_y = smoothstep01(0.92f, 0.99f, std::fabs(std::sin(hit.pos.y * 640.0f)));
      const float tech_rip = std::max(rip_x, rip_y) * 0.14f;
      const float micro_nap = tx_vnoise3(hit.pos * 260.0f) - 0.5f;
      if (is_slate_lining) {
        base_c = V3{0.139f, 0.139f, 0.154f} * (0.94f + 0.12f * micro_nap + 0.06f * tech_rip);
        custom_rough = 0.72f;
        custom_sheen = 0.20f;
      } else {
        base_c = base_c * (0.95f + 0.10f * micro_nap + 0.08f * (tx_vnoise3(hit.pos * 22.0f) - 0.5f) + 0.06f * tech_rip);
        custom_rough = 0.68f;
        custom_sheen = 0.22f;
      }
      const float drape_n = tx_vnoise3(hit.pos * 17.0f);
      wv_u = micro_nap * 1.10f + tech_rip * 0.40f + (tx_vnoise3(hit.pos * 17.0f + V3{0.35f, 0.0f, 0.0f}) - drape_n) * 3.0f;
      wv_v = micro_nap * 0.90f + tech_rip * 0.40f + (tx_vnoise3(hit.pos * 17.0f + V3{0.0f, 0.35f, 0.0f}) - drape_n) * 2.4f;
    } else if (is_sabine_outfit && m == M::ClothLayer1Knit) {
      // Warm oatmeal-marl chunky vertical 2x2 ribbed wool crew-neck sweater + ribbed collar/hem bands (ao ~ 0.73)
      const bool is_rib_band = (hit.ao > 0.70f && hit.ao < 0.76f);
      const float f_a = tx_vnoise3(hit.pos * 280.0f);
      const float f_b = tx_vnoise3(V3{hit.pos.x * 430.0f, hit.pos.y * 120.0f, hit.pos.z * 430.0f} + V3{3.7f, 1.4f, 5.9f});
      const float marl = (f_a * 0.55f + f_b * 0.45f) - 0.5f;
      if (is_rib_band) {
        const float ang = std::atan2(hit.pos.x, hit.pos.z + 1e-4f);
        const float rib2 = std::sin(ang * 84.0f);
        wv_u = rib2 * 3.1f;
        wv_v = std::sin(hit.pos.y * 540.0f) * 1.1f;
        base_c = base_c * (0.72f + 0.44f * marl + 0.20f * smoothstep01(-0.35f, 0.55f, rib2));
      } else {
        const float wale_ang = std::atan2(hit.pos.x, hit.pos.z + 0.02f);
        const float vertical_rib = std::sin(wale_ang * 68.0f + hit.pos.x * 140.0f);
        const float course = hit.pos.y * 390.0f + std::fabs(vertical_rib) * 0.55f;
        wv_u = vertical_rib * 2.5f;
        wv_v = std::sin(course * 2.0f * kPi) * 1.6f;
        base_c = base_c * std::clamp(0.82f + 0.42f * marl + 0.16f * vertical_rib, 0.60f, 1.16f);
      }
      custom_rough = 0.91f;
      custom_sheen = 0.42f;
    } else if (is_sabine_outfit && m == M::ClothLayer2Trousers) {
      // Matte dark charcoal-slate technical outdoor trekking trousers (no indigo denim whiskers!)
      const float twill = 0.5f + 0.5f * std::sin((hit.pos.x + hit.pos.y * 1.15f + hit.pos.z) * 1850.0f);
      const float micro = tx_vnoise3(hit.pos * 210.0f) - 0.5f;
      const float fold_n = tx_vnoise3(hit.pos * 21.0f) - 0.5f;
      wv_u = (twill - 0.5f) * 0.75f + micro * 0.90f + fold_n * 2.4f;
      wv_v = micro * 0.70f + fold_n * 1.9f;
      base_c = base_c * (0.90f + 0.16f * twill + 0.12f * micro + 0.14f * fold_n);
      custom_rough = 0.82f;
      custom_sheen = 0.24f;
    } else if (is_sabine_outfit && m == M::ClothLayer3Accent) {
      // Rich mustard-ochre chunky vertical ribbed wool beanie tucked in right hip pocket
      const float rib = std::sin((hit.pos.x * 0.75f + hit.pos.z) * 520.0f + hit.pos.y * 90.0f);
      const float yarn = std::sin(hit.pos.y * 680.0f + rib * 1.8f);
      const float nap = tx_vnoise3(hit.pos * 190.0f) - 0.5f;
      wv_u = rib * 2.35f;
      wv_v = yarn * 1.15f;
      base_c = base_c * (0.80f + 0.28f * smoothstep01(-0.45f, 0.55f, rib) + 0.08f * yarn + 0.10f * nap);
      custom_rough = 0.89f;
      custom_sheen = 0.44f;
    } else if (m == M::ClothLayer1Shirt && base_luma > 0.56f && c[3] > 0.55f) {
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
      const float thigh_fade = smoothstep01(0.02f, -0.16f, y_pelv) * (1.0f - smoothstep01(-0.48f, -0.72f, y_pelv)) *
                               smoothstep01(0.025f, 0.105f, std::fabs(hit.pos.x)) * (1.0f - smoothstep01(0.145f, 0.21f, std::fabs(hit.pos.x))) *
                               clamp01(hit.n_shade.z);
      const float whisk_env = std::exp(-std::pow((y_pelv - 0.02f) / 0.11f, 2.0f)) *
                              smoothstep01(0.022f, 0.165f, std::fabs(hit.pos.x)) * clamp01(hit.n_shade.z);
      const float whisk = smoothstep01(0.40f, 0.92f, std::sin(y_pelv * 124.0f + std::fabs(hit.pos.x) * 32.0f)) * whisk_env;
      const float fly_seam = std::exp(-std::pow((hit.pos.x + 0.012f) / 0.0052f, 2.0f)) *
                             smoothstep01(-0.18f, -0.05f, y_pelv) * (1.0f - smoothstep01(0.04f, 0.10f, y_pelv)) *
                             clamp01(hit.n_shade.z);
      const float fly_stitch = fly_seam * smoothstep01(0.30f, 0.78f, std::sin(hit.pos.y * 520.0f));
      // Classic curved front scoop hip pockets + crisp subtle tonal/copper denim topstitching (Lukas Ref 1 jeans!)
      const float ax_j = std::fabs(hit.pos.x);
      const float pocket_curve = std::hypot((ax_j - 0.138f) / 0.058f, (y_pelv - 0.065f) / 0.068f);
      const float pocket_seam = std::exp(-std::pow((pocket_curve - 1.0f) / 0.085f, 2.0f)) *
                                (1.0f - smoothstep01(0.205f, 0.235f, ax_j)) * clamp01(hit.n_shade.z);
      const float pocket_stitch = pocket_seam * smoothstep01(0.10f, 0.62f, std::sin((ax_j * 1.15f + hit.pos.y) * 680.0f));
      const float belt_loop = (ax_j > 0.056f && ax_j < 0.074f && y_pelv > 0.00f && y_pelv < 0.085f)
                                  ? std::exp(-std::pow((y_pelv - 0.042f) / 0.042f, 4.0f)) * clamp01(hit.n_shade.z)
                                  : 0.0f;
      // SOTA Back-View 5-Pocket Rear Denim Pockets, Tonal Arcuate Stitch, Center Back Seam & Knee-Back Honeycomb Fade
      // (calibrated 1:1 to 8K back reference; strictly gated by posterior-facing `n_back` so front view stays intact!)
      const bool is_light_summer_denim = (base_luma > 0.11f && base_c.z > base_c.x * 1.40f);
      const float n_back = smoothstep01(-0.20f, -0.58f, hit.n_shade.z);
      const float rear_act = (!is_light_summer_denim) ? n_back : 0.0f;
      const float rp_dx = ax_j - 0.092f;
      const float rp_dy = y_pelv - 0.012f;
      // Classic 5-sided pentagonal rear patch pocket contour (top edge y=+0.048, bottom shield point y=-0.046)
      const float rp_bot_f = smoothstep01(-0.005f, -0.032f, rp_dy);
      const float rp_hw = 0.062f - 0.025f * rp_bot_f;
      const float rp_in = smoothstep01(rp_hw + 0.003f, rp_hw - 0.002f, std::fabs(rp_dx)) *
                          smoothstep01(0.052f, 0.046f, rp_dy) *
                          smoothstep01(-0.053f, -0.045f, rp_dy + 0.012f * rp_bot_f);
      const float rp_edge = smoothstep01(rp_hw + 0.004f, rp_hw, std::fabs(rp_dx)) *
                            (1.0f - smoothstep01(rp_hw - 0.003f, rp_hw - 0.008f, std::fabs(rp_dx))) *
                            smoothstep01(0.055f, 0.049f, rp_dy) *
                            smoothstep01(-0.056f, -0.048f, rp_dy + 0.012f * rp_bot_f);
      const float rp_top_stitch = std::exp(-std::pow((rp_dy - 0.044f) / 0.0032f, 2.0f)) *
                                  smoothstep01(rp_hw + 0.002f, rp_hw - 0.003f, std::fabs(rp_dx)) * rear_act;
      // Tonal arcuate double-curve stitch inside each rear pocket (Lukas 8K back jeans!)
      const float arc_curve1 = rp_dy - (0.006f - 0.026f * std::sin(clamp01((rp_dx + 0.044f) / 0.088f) * kPi));
      const float arc_curve2 = rp_dy - (-0.011f - 0.021f * std::sin(clamp01((rp_dx + 0.036f) / 0.072f) * kPi));
      const float rp_arc = (std::exp(-std::pow(arc_curve1 / 0.0034f, 2.0f)) +
                            0.85f * std::exp(-std::pow(arc_curve2 / 0.0030f, 2.0f))) *
                           smoothstep01(0.046f, 0.036f, std::fabs(rp_dx)) * rear_act;
      const float rp_stitch = (rp_edge + rp_top_stitch * 0.85f + rp_arc * 0.90f) *
                              smoothstep01(0.08f, 0.62f, std::sin((ax_j * 1.4f + hit.pos.y) * 760.0f));
      // Center back seat seam & rear horizontal yoke seam (strictly posterior)
      const float back_seam = (std::exp(-std::pow(hit.pos.x / 0.0055f, 2.0f)) *
                               smoothstep01(-0.25f, -0.15f, y_pelv) * (1.0f - smoothstep01(0.075f, 0.10f, y_pelv)) +
                               0.70f * std::exp(-std::pow((y_pelv - 0.072f) / 0.0042f, 2.0f)) *
                               (1.0f - smoothstep01(0.135f, 0.165f, ax_j))) * rear_act;
      // Knee-back honeycomb wear/fade & oblique crease network (`y_pelv ~ -0.32..-0.64`)
      const float knee_back_env = std::exp(-std::pow((y_pelv + 0.47f) / 0.135f, 2.0f)) * rear_act;
      const float honey_a = std::sin(hit.pos.x * 92.0f + hit.pos.y * 118.0f);
      const float honey_b = std::sin(hit.pos.x * 92.0f - hit.pos.y * 118.0f);
      const float knee_honey = smoothstep01(0.18f, 0.82f, honey_a * honey_b) * knee_back_env;
      const float rear_knee_crease = smoothstep01(0.35f, 0.90f, std::sin(y_pelv * 86.0f + ax_j * 28.0f)) * knee_back_env;
      wv_u = diag * 1.05f + weave_m * 1.15f + fly_seam * 2.40f + pocket_seam * 1.65f + belt_loop * 1.25f +
             (rp_in * 1.55f + rp_edge * 1.35f + rp_arc * 1.85f + back_seam * 1.90f + knee_honey * 1.15f) * rear_act;
      wv_v = std::sin((hit.pos.x - hit.pos.y) * 1850.0f) * 0.42f + whisk * 1.05f + rear_knee_crease * 0.85f;
      // Phase K24 Authentic Vintage Stonewashed Light-Blue Cotton Denim (white faded cotton weft slubs + high-contrast
      // dark-indigo whisker valleys & pocket/fly shadow seams -> kills flat baby-blue plastic shorts on Kira!)
      const float seam_wear = smoothstep01(0.80f, 0.95f, hit.ao) * 0.22f;
      const float rear_wear = (rp_in * 0.12f + knee_honey * 0.20f + rear_knee_crease * 0.14f) * rear_act;
      const float fade_w = is_light_summer_denim ? 0.44f : 0.44f;
      const float whisk_w = is_light_summer_denim ? 0.50f : 0.28f;
      const float slub_w = is_light_summer_denim ? 0.28f : 0.16f;
      if (is_light_summer_denim) {
        // Dark indigo valley troughs between hip whiskers & along pocket/fly stitch channels
        const float whisk_valley = (1.0f - smoothstep01(-0.20f, 0.45f, std::sin(y_pelv * 124.0f + std::fabs(hit.pos.x) * 32.0f))) * whisk_env;
        const float indigo_grain = clamp01(0.5f - 0.5f * diag) * 0.14f + std::max(0.0f, -slub) * 0.22f;
        base_c = base_c * (1.0f - 0.26f * whisk_valley - 0.24f * pocket_seam - 0.20f * fly_seam - indigo_grain);
      } else {
        // Subtle dark-indigo dry-milled crease valleys, fly seam & rear pocket/yoke/seat seam shadows on Lukas's dark jeans
        const float indigo_twill = clamp01(0.5f - 0.5f * diag) * 0.12f + std::max(0.0f, -slub) * 0.14f;
        base_c = base_c * (1.0f - 0.14f * pocket_seam - 0.16f * fly_seam - indigo_twill -
                          rear_act * (0.16f * rp_edge + 0.14f * rp_in + 0.20f * back_seam));
      }
      const V3 denim_fade_col = is_light_summer_denim
                                    ? V3{0.58f, 0.62f, 0.67f}
                                    : (base_c * 1.65f + V3{0.032f, 0.042f, 0.058f});
      base_c = lerp3(base_c, denim_fade_col,
                     clamp01(0.5f + 0.5f * diag) * (is_light_summer_denim ? 0.14f : 0.12f) +
                         std::max(0.0f, weave_m) * (is_light_summer_denim ? 0.16f : 0.14f) +
                         thigh_fade * fade_w + whisk * whisk_w + pocket_seam * (is_light_summer_denim ? 0.26f : 0.14f) +
                         belt_loop * 0.18f + std::max(0.0f, slub) * slub_w + seam_wear + fly_seam * 0.24f + rear_wear);
      base_c = lerp3(base_c, is_light_summer_denim ? V3{0.34f, 0.23f, 0.10f} : V3{0.26f, 0.20f, 0.12f},
                     clamp01(fly_stitch * (is_light_summer_denim ? 0.66f : 0.38f) +
                             pocket_stitch * (is_light_summer_denim ? 0.58f : 0.34f) +
                             rp_stitch * 0.52f + back_seam * (is_light_summer_denim ? 0.32f : 0.22f)));  // Ochre/tonal denim stitch!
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
        // Salt-and-pepper heather marl wool sweater (Lukas!): rich 2-ply twisted charcoal & oatmeal flecks,
        // crisp interlocking stockinette V-knit wales, directional wool fiber streaks (no macro blotches!), and
        // bold 2x2 radial ribbing on crewneck & hem (`ao in [0.705..0.755]`)!
        const bool is_rib_band = (hit.ao > 0.705f && hit.ao < 0.755f);
        const float fleck_a = tx_vnoise3(hit.pos * 290.0f);
        const float fleck_b = tx_vnoise3(V3{hit.pos.x * 440.0f, hit.pos.y * 130.0f, hit.pos.z * 440.0f} + V3{4.2f, 1.9f, 7.1f});
        const float fleck_c = tx_vnoise3(V3{hit.pos.x * 180.0f, hit.pos.y * 52.0f, hit.pos.z * 180.0f} + V3{1.1f, 6.4f, 3.2f});
        const float marl = (fleck_a * 0.42f + fleck_b * 0.40f + fleck_c * 0.18f) - 0.5f;
        if (is_rib_band) {
          const float r_ang = std::atan2(hit.pos.x, hit.pos.z + 1e-4f);
          const float rib2x2 = std::sin(r_ang * 96.0f);
          const float rib_c = smoothstep01(-0.40f, 0.55f, rib2x2);
          wv_u = rib2x2 * 3.25f;
          wv_v = std::sin(hit.pos.y * 580.0f) * 1.15f;
          base_c = base_c * (0.66f + 0.54f * marl + 0.22f * rib_c);
        } else {
          // Procedural interlocking downward-pointing stockinette V-stitch loops (~3.8 mm gauge)!
          const float wale_u = hit.pos.x * 270.0f + hit.pos.z * 205.0f;
          const float wale_fr = wale_u - std::floor(wale_u);
          const float v_side = std::fabs(wale_fr - 0.5f) * 2.0f;
          const float course_v = hit.pos.y * 350.0f + v_side * 0.62f;
          const float v_loop = std::sin(course_v * 2.0f * kPi) * (0.35f + 0.65f * std::sin(wale_fr * kPi));
          const float stitch_cleft = smoothstep01(0.06f, 0.24f, v_side);
          wv_u = std::sin(wale_fr * 2.0f * kPi) * 2.70f;
          wv_v = v_loop * 2.05f;
          base_c = lerp3(base_c, base_c * V3{0.86f, 0.86f, 0.88f}, 0.56f) *
                   std::clamp(0.74f + 0.68f * marl + 0.20f * stitch_cleft * (0.5f + 0.5f * v_loop), 0.54f, 1.14f);
        }
        custom_rough = 0.91f;
        custom_sheen = 0.46f;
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
      const bool is_ripstop_vest = (opt.cloth.cloth_color0[2] > opt.cloth.cloth_color0[0] * 1.55f &&
                                    opt.cloth.cloth_color1[0] > 0.55f);
      is_lukas_wool_coat = (!is_ripstop_vest && opt.cloth.cloth_color0[2] > opt.cloth.cloth_color0[0] * 1.3f &&
                            opt.cloth.cloth_color0[0] < 0.07f && opt.cloth.cloth_color1[0] < 0.22f);
      const float nap = tx_vnoise3(hit.pos * 210.0f) - 0.5f;
      const float fine = tx_vnoise3(hit.pos * 490.0f) - 0.5f;
      const float wool_speck = smoothstep01(0.72f, 0.94f, tx_vnoise3(hit.pos * 640.0f + V3{2.1f, 5.3f, 1.7f}));
      const float drape_base = tx_vnoise3(hit.pos * 16.0f);
      const float drape_x = (tx_vnoise3(hit.pos * 16.0f + V3{0.38f, 0.0f, 0.0f}) - drape_base) * (is_ripstop_vest ? 1.1f : 3.6f);
      const float drape_y = (tx_vnoise3(hit.pos * 16.0f + V3{0.0f, 0.38f, 0.0f}) - drape_base) * (is_ripstop_vest ? 0.9f : 2.8f);
      float rip = 0.0f;
      float wool_twill = 0.0f;
      if (is_ripstop_vest) {
        const float rip_x = smoothstep01(0.89f, 0.985f, std::fabs(std::sin(hit.pos.x * 580.0f + hit.pos.z * 420.0f)));
        const float rip_y = smoothstep01(0.89f, 0.985f, std::fabs(std::sin(hit.pos.y * 580.0f)));
        rip = std::max(rip_x, rip_y) * 0.44f;
      } else if (is_lukas_wool_coat) {
        // Authentic brushed 2/2 diagonal twill boiled Melton wool weave (Lukas Ref 1 & 8K!):
        // fine diagonal ribbed twill + cross-over warp micro-weave + rich brushed wool fiber nap!
        const float tw_ph = (hit.pos.x + hit.pos.y * 0.85f + hit.pos.z * 0.35f) * 440.0f + tx_vnoise3(hit.pos * 24.0f) * 2.4f;
        const float cross_w = std::sin((hit.pos.x - hit.pos.y * 0.72f + hit.pos.z * 0.45f) * 520.0f);
        wool_twill = std::sin(tw_ph) * 0.62f + cross_w * 0.38f * 0.5f + 0.5f;
      }
      const float edge_patina = smoothstep01(0.84f, 0.95f, hit.ao) * (is_ripstop_vest ? 0.02f : 0.10f);
      wv_u = nap * (is_ripstop_vest ? 0.22f : 2.45f) + drape_x + rip * 0.30f + (wool_twill - 0.5f) * 1.35f;
      wv_v = fine * (is_ripstop_vest ? 0.24f : 2.10f) + drape_y + rip * 0.30f - (wool_twill - 0.5f) * 1.15f;
      if (is_ripstop_vest) {
        // Crisp woven technical dark slate-navy ripstop nylon with tactile reinforcement grid & subtle twill sheen!
        base_c = base_c * (0.94f + 0.024f * nap + 0.030f * (drape_base - 0.5f) + 0.16f * rip + edge_patina);
      } else {
        base_c = base_c * ((0.86f + 0.28f * nap + 0.16f * (drape_base - 0.5f) + 0.18f * (wool_twill - 0.5f) + edge_patina) *
                           (is_lukas_wool_coat ? 0.94f : 1.0f)) +
                 V3{0.011f, 0.013f, 0.020f} * wool_speck;
      }
      custom_rough = is_ripstop_vest ? 0.68f : 0.90f;
      custom_sheen = is_ripstop_vest ? 0.28f : 0.62f;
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

    // Align textile micro-bump tangent frame cleanly to world vertical (`+Y`) and layer analytical
    // physical-meter Micro-Yarn, 3-Ply Twist, Knit-Loop & Charlie Fuzz BSDF (`pt_cloth_microyarn.h`)
    // seamlessly with macro drape folds, denim wear/stitching & heather marl!
    V3 t_tx{}, b_tx{};
    if (std::fabs(hit.n_shade.y) < 0.92f) {
      t_tx = norm3(cross3({0.0f, 1.0f, 0.0f}, hit.n_shade));
      b_tx = norm3(cross3(hit.n_shade, t_tx));
    } else {
      const Onb ob = Onb::from_normal(hit.n_shade);
      t_tx = ob.t;
      b_tx = ob.b;
    }
    const bool is_ripstop_my = (m == M::ClothLayer0Heavy &&
                                (is_sabine_outfit ||
                                 (opt.cloth.cloth_color0[2] > opt.cloth.cloth_color0[0] * 1.55f &&
                                  opt.cloth.cloth_color1[0] > 0.55f)));
    const bool is_olive_my = (m == M::ClothLayer1Knit && base_c.y > base_c.z * 1.18f && base_luma < 0.28f);
    const bool is_denim_my = (!is_sabine_outfit && m == M::ClothLayer2Trousers && base_luma <= 0.58f &&
                              !(base_c.y > base_c.z * 1.15f && base_luma < 0.28f));
    const bool is_light_denim_my = (is_denim_my && base_luma > 0.11f && base_c.z > base_c.x * 1.40f);
    bs::render::pt::ClothMicroYarnParams mp{};
    mp.topology = (m == M::ClothLayer0Heavy)
                      ? (is_ripstop_my ? bs::render::pt::ClothWeaveTopology::TechnicalRipstopShell
                                       : bs::render::pt::ClothWeaveTopology::BoiledWoolMelton)
                  : (m == M::ClothLayer1Knit) ? bs::render::pt::ClothWeaveTopology::ChunkyRibKnit2x2
                  : is_denim_my ? bs::render::pt::ClothWeaveTopology::TwillDenim2x2
                  : (m == M::ClothLayer1Shirt && base_luma > 0.56f) ? bs::render::pt::ClothWeaveTopology::PlainWeave1x1
                  : bs::render::pt::ClothWeaveTopology::FineJerseyKnit;
    mp.base_color = base_c;
    mp.n_geom = hit.n_shade;
    mp.t_u = t_tx;
    mp.t_v = b_tx;
    const float ref_r_my = std::max(0.06f, std::hypot(hit.pos.x, hit.pos.z));
    bs::render::pt::cloth_microyarn_uv_cylindrical(hit.pos, ref_r_my, 0.0f, mp.u_m, mp.v_m);
    mp.pixel_footprint_m = bs::render::pt::cloth_microyarn_pixel_footprint(hit, opt);
    mp.heather_marl_01 = (m == M::ClothLayer1Knit && !is_olive_my) ? 0.55f : 0.0f;
    if (is_denim_my) {
      mp.warp_color = base_c;
      mp.weft_color = is_light_denim_my ? V3{0.62f, 0.65f, 0.70f} : V3{0.42f, 0.43f, 0.45f};
    }
    const bs::render::pt::ClothMicroYarnEval ce = bs::render::pt::eval_cloth_microyarn(mp);
    sp.tangent = ce.t_yarn;
    sp.anisotropy = ce.anisotropy;
    sp.spec_weight = ce.spec_weight;
    sp.bump_n = norm3(ce.bump_n + t_tx * (wv_u * 0.052f) + b_tx * (wv_v * 0.044f));
    sp.albedo = clamp_v3(lerp3(base_c, ce.albedo, 0.55f) * (0.84f + 0.16f * hit.ao) * (1.0f + 0.08f * macro_wear), 0.005f, 0.95f);
    const float base_r = (custom_rough > 0.0f) ? custom_rough : ((m == M::ClothLayer1Knit) ? 0.86f : ((m == M::ClothLayer0Heavy) ? 0.78f : 0.70f));
    sp.roughness = std::clamp(0.55f * base_r + 0.45f * ce.roughness, 0.28f, 0.96f);
    // Preserve deep rich navy wool chroma under warm sunlight while catching authentic boiled-wool nap sheen!
    if (is_lukas_wool_coat) {
      sp.sheen_weight = std::max(0.48f, ce.fuzz_weight * 0.85f);
      sp.sheen_tint = lerp3(sp.albedo, {0.14f, 0.18f, 0.34f}, 0.54f);
    } else if (is_ripstop_my) {
      sp.sheen_weight = std::max(0.16f, ce.fuzz_weight * 0.55f);
      sp.sheen_tint = lerp3(sp.albedo, {0.12f, 0.16f, 0.24f}, 0.35f);
    } else if (base_luma < 0.055f && base_c.z > base_c.x * 1.35f) {
      sp.sheen_weight = std::max(0.40f, ce.fuzz_weight * 0.80f);
      sp.sheen_tint = lerp3(sp.albedo, {0.14f, 0.20f, 0.36f}, 0.52f);
    } else {
      const float base_sh = (custom_sheen > 0.0f) ? custom_sheen : ((m == M::ClothLayer1Knit) ? 0.62f : 0.36f);
      sp.sheen_weight = std::clamp(0.50f * base_sh + 0.50f * ce.fuzz_weight, 0.15f, 0.88f);
      sp.sheen_tint = lerp3(ce.fuzz_tint, {0.95f, 0.95f, 0.96f}, 0.35f);
    }
    return true;
  }

  // 2. Saddle Leather / Matte Black Tactical Nylon & Rubber / Pale Khaki Canvas Belt / Natural Birch Wood (`194u`) & Brushed Metal (`195u`)
  const bool is_lukas_outfit =
      (opt.cloth.cloth_color0[2] > opt.cloth.cloth_color0[0] * 1.3f && opt.cloth.cloth_color0[0] < 0.07f &&
       opt.cloth.cloth_color1[0] < 0.22f && opt.cloth.cloth_color2[0] < 0.04f &&
       opt.cloth.cloth_color2[2] > opt.cloth.cloth_color2[0] * 1.5f &&
       opt.cloth.cloth_color3[1] > opt.cloth.cloth_color3[2] * 1.5f &&
       opt.cloth.cloth_color3[1] > opt.cloth.cloth_color3[0] * 1.4f);
  const float y_rel_floor = hit.pos.y - opt.floor_y_m;
  if (m == M::GearLeather) {
    sp.cls = BsdfClass::DiffuseOpaque;
    if (is_sabine_outfit) {
      const Onb ob_s = Onb::from_normal(hit.n_shade);
      if (hit.ao < 0.56f) {
        // Black rubber lugged outsole, toe bumper, heel counter, eyecups & objective collars
        const float rn = tx_vnoise3(hit.pos * 210.0f) - 0.5f;
        const float lug = 0.5f + 0.5f * std::sin(std::atan2(hit.pos.x, hit.pos.z) * 32.0f + hit.pos.y * 460.0f);
        sp.bump_n = norm3(hit.n_shade + ob_s.b * ((lug - 0.5f) * 0.05f) + ob_s.t * (rn * 0.04f));
        sp.albedo = clamp_v3(V3{0.036f, 0.036f, 0.034f} * (0.90f + 0.16f * rn + 0.06f * lug), 0.012f, 0.10f);
        sp.roughness = 0.66f;
        sp.spec_weight = 0.28f;
        sp.ior = 1.46f;
        return true;
      }
      if (hit.ao >= 0.74f && y_rel_floor < 0.22f) {
        // Rugged muted taupe-brown suede/mesh hiking boot upper
        const float suede = tx_vnoise3(hit.pos * 290.0f) - 0.5f;
        const float mesh_g = std::sin(hit.pos.x * 520.0f) * std::sin(hit.pos.y * 520.0f);
        const float crease = std::sin(hit.pos.y * 190.0f + hit.pos.z * 140.0f + suede * 2.4f);
        sp.bump_n = norm3(hit.n_shade + ob_s.t * (suede * 0.08f + crease * 0.04f) + ob_s.b * (mesh_g * 0.035f));
        sp.albedo = clamp_v3(V3{0.090f, 0.068f, 0.052f} * (0.86f + 0.22f * suede + 0.10f * crease), 0.035f, 0.22f);
        sp.roughness = 0.84f;
        sp.spec_weight = 0.20f;
        sp.sheen_weight = 0.26f;
        sp.sheen_tint = {0.72f, 0.64f, 0.56f};
        sp.ior = 1.45f;
        return true;
      }
      // Matte black woven nylon binocular neck strap, pouch tabs, adjuster tails & boot laces
      const float grain = tx_vnoise3(hit.pos * 190.0f) - 0.5f;
      const float weave_rib = 0.5f + 0.5f * std::sin((hit.pos.x + hit.pos.z) * 1400.0f + hit.pos.y * 840.0f);
      sp.bump_n = norm3(hit.n_shade + ob_s.b * ((weave_rib - 0.5f) * 0.055f) + ob_s.t * (grain * 0.04f));
      sp.albedo = clamp_v3(V3{0.024f, 0.026f, 0.028f} * (0.88f + 0.16f * grain + 0.10f * weave_rib), 0.008f, 0.09f);
      sp.roughness = 0.58f;
      sp.spec_weight = 0.38f;
      sp.ior = 1.48f;
      return true;
    }
    if (is_lukas_outfit && y_rel_floor < 0.215f) {
      // SOTA Lukas Weber Weathered Chestnut Goodyear-Welt Work Boots (8K front/back refs 1:1!):
      //   - y_rel < 0.023 m: matte dark-brown/espresso vulcanized rubber heel block & lugged outsole
      //   - 0.023..0.034 m: warm chestnut-tan Goodyear welt rim w/ crisp contrast light-tan slant stitch
      //   - y_rel >= 0.034 m & ao < 0.705: dark espresso waxed cotton boot laces
      //   - y_rel >= 0.034 m leather upper: weathered chestnut patina w/ worn toe/heel highlights & grain bump!
      const Onb ob_b = Onb::from_normal(hit.n_shade);
      if (y_rel_floor < 0.023f) {
        const float lug = 0.5f + 0.5f * std::sin(std::atan2(hit.pos.x, hit.pos.z) * 28.0f + y_rel_floor * 480.0f);
        const float rub_n = tx_vnoise3(hit.pos * 180.0f) - 0.5f;
        sp.bump_n = norm3(hit.n_shade + ob_b.b * ((lug - 0.5f) * 0.065f) + ob_b.t * (rub_n * 0.04f));
        sp.albedo = clamp_v3(V3{0.044f, 0.033f, 0.025f} * (0.88f + 0.18f * rub_n + 0.08f * lug), 0.015f, 0.12f);
        sp.roughness = std::clamp(0.66f + 0.08f * rub_n, 0.52f, 0.80f);
        sp.spec_weight = 0.24f;
        sp.ior = 1.46f;
      } else if (y_rel_floor < 0.034f) {
        const float st_dash = smoothstep01(0.20f, 0.72f, std::sin((hit.pos.x + hit.pos.z) * 920.0f + hit.pos.y * 620.0f));
        sp.bump_n = norm3(hit.n_shade + ob_b.t * (st_dash * 0.07f));
        sp.albedo = clamp_v3(lerp3(V3{0.24f, 0.125f, 0.062f}, V3{0.56f, 0.41f, 0.24f}, st_dash * 0.78f), 0.04f, 0.72f);
        sp.roughness = 0.48f;
        sp.spec_weight = 0.34f;
        sp.ior = 1.47f;
      } else if (hit.ao < 0.705f) {
        const float twist = std::sin((hit.pos.x + hit.pos.y + hit.pos.z) * 1400.0f);
        sp.bump_n = norm3(hit.n_shade + ob_b.b * (twist * 0.08f));
        sp.albedo = clamp_v3(V3{0.032f, 0.019f, 0.012f} * (0.90f + 0.15f * twist), 0.008f, 0.08f);
        sp.roughness = 0.58f;
        sp.spec_weight = 0.32f;
        sp.ior = 1.46f;
      } else {
        const float grain_m = tx_vnoise3(hit.pos * 165.0f) - 0.5f;
        const float crease_a = std::sin(hit.pos.y * 240.0f + tx_vnoise3(hit.pos * 42.0f) * 4.2f);
        const float wear_n = tx_vnoise3(hit.pos * 19.0f + V3{2.3f, 1.1f, 4.7f});
        const float heel_toe = smoothstep01(0.022f, 0.055f, y_rel_floor) *
                               (1.0f - smoothstep01(0.095f, 0.145f, y_rel_floor));
        const float patina = clamp01(0.26f + 0.34f * heel_toe + 0.30f * (wear_n - 0.35f) +
                                     (smoothstep01(0.02f, 0.10f, std::fabs(hit.n_shade.z)) * 0.24f));
        const V3 dark_chestnut{0.155f, 0.074f, 0.038f};
        const V3 worn_cognac{0.335f, 0.185f, 0.102f};
        const V3 leather_c = lerp3(dark_chestnut, worn_cognac, patina) * (0.90f + 0.16f * grain_m);
        sp.bump_n = norm3(hit.n_shade + ob_b.t * (grain_m * 0.095f + crease_a * 0.045f) +
                          ob_b.b * (crease_a * 0.065f));
        const float seam_ao = 1.0f - 0.32f * std::exp(-std::pow((y_rel_floor - 0.035f) / 0.007f, 2.0f));
        sp.albedo = clamp_v3(leather_c * seam_ao, 0.018f, 0.56f);
        sp.roughness = std::clamp(0.44f + 0.14f * grain_m - 0.07f * patina, 0.30f, 0.62f);
        sp.spec_weight = 0.46f;
        sp.ior = 1.48f;
      }
      return true;
    }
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
      // Warm European pale silver-birch plywood clipboard (Lukas Ref 1!) with crisp laminated grain & warm varnish sheen!
      const float ring = std::sin(hit.pos.x * 190.0f + hit.pos.y * 40.0f + tx_vnoise3(hit.pos * 18.0f) * 3.8f) * 0.5f + 0.5f;
      const float ply_stripe = std::sin(hit.pos.y * 115.0f + hit.pos.x * 30.0f) * 0.5f + 0.5f;
      const float wg = (tx_vnoise3({hit.pos.x * 24.0f, hit.pos.y * 155.0f, hit.pos.z * 24.0f}) - 0.5f) * 0.72f +
                       (ring - 0.5f) * 0.34f + (ply_stripe - 0.5f) * 0.20f;
      const Onb ob_w = Onb::from_normal(hit.n_shade);
      sp.bump_n = norm3(hit.n_shade + ob_w.t * (wg * 0.085f));
      sp.albedo = clamp_v3(V3{0.52f, 0.38f, 0.22f} * (0.86f + 0.28f * wg), 0.10f, 0.78f);
      sp.roughness = std::clamp(0.44f + 0.08f * wg, 0.32f, 0.64f);
      sp.spec_weight = 0.38f;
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
    if (is_sabine_outfit) {
      const float brush = (tx_vnoise3({hit.pos.x * 185.0f, hit.pos.y * 36.0f, hit.pos.z * 185.0f}) - 0.5f) * 0.08f;
      const float knurl = 0.5f + 0.5f * std::sin(hit.pos.y * 1800.0f + hit.pos.x * 1200.0f);
      if (hit.ao < 0.635f) {
        // Olive-gunmetal binocular barrels, bridge, focus wheel & boot speed hooks
        sp.albedo = clamp_v3(V3{0.088f + brush * 0.25f, 0.092f + brush * 0.25f, 0.078f + brush * 0.20f}, 0.04f, 0.24f);
        sp.metallic = 0.74f;
        sp.roughness = 0.42f;
      } else if (hit.ao < 0.745f) {
        // Satin silver-grey parka zipper tracks, bottom slider & hanging pull tab
        sp.albedo = clamp_v3(V3{0.58f + brush, 0.60f + brush, 0.64f + brush}, 0.42f, 0.82f);
        sp.metallic = 0.84f;
        sp.roughness = std::clamp(0.30f + brush * 0.35f, 0.22f, 0.44f);
      } else {
        sp.albedo = clamp_v3(V3{0.60f + brush, 0.63f + brush, 0.68f + brush}, 0.42f, 0.84f);
        sp.metallic = 0.80f;
        sp.roughness = std::clamp(0.30f + 0.04f * knurl, 0.24f, 0.40f);
      }
      return true;
    }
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
