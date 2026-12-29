// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase C1 Cloth XPBD Connected-Component Classification, Physical Textile Material Profiles,
 * and Watertight 1-Level Loop-Smoothed 4x Cloth Shell Subdivision (`bs_anatomy`, C++26).
 */
#include "anatomy/clothing/cloth_xpbd_internal.h"

#include <numeric>

namespace bs::anatomy {

using namespace cloth_xpbd_detail;

namespace cloth_xpbd_detail {

namespace {

struct Dsu {
  std::vector<uint32_t> parent;
  explicit Dsu(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
  uint32_t find(uint32_t x) noexcept {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void unite(uint32_t a, uint32_t b) noexcept {
    a = find(a);
    b = find(b);
    if (a != b) parent[b] = a;
  }
};

}  // namespace

MeshComponentPartition classify_cloth_components(const ProceduralBoneMesh& mesh, float h_scale) {
  MeshComponentPartition out{};
  const size_t nv = mesh.positions.size() / 3u;
  const size_t nt = mesh.indices.size() / 3u;
  if (nv == 0u || nt == 0u) return out;

  Dsu dsu(nv);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u];
    const uint32_t b = mesh.indices[t * 3u + 1u];
    const uint32_t c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    dsu.unite(a, b);
    dsu.unite(b, c);
  }

  std::unordered_map<uint32_t, uint32_t> root_to_cid;
  root_to_cid.reserve(128u);
  out.vert_comp_idx.resize(nv, 0u);
  const bool has_vm = (mesh.vertex_material.size() == nv);
  const uint8_t def_m = static_cast<uint8_t>(mesh.material);

  for (size_t i = 0u; i < nv; ++i) {
    const uint32_t r = dsu.find(static_cast<uint32_t>(i));
    auto [it, ins] = root_to_cid.emplace(r, static_cast<uint32_t>(out.comps.size()));
    if (ins) {
      ComponentInfo ci{};
      ci.root = r;
      out.comps.push_back(ci);
    }
    const uint32_t cid = it->second;
    out.vert_comp_idx[i] = cid;
    auto& ci = out.comps[cid];
    ++ci.vert_count;
    const uint8_t vm = has_vm ? mesh.vertex_material[i] : def_m;
    if (is_cloth_material(vm)) ++ci.cloth_mat_verts;
    const V3 vp{mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
    ci.bmin.x = std::min(ci.bmin.x, vp.x); ci.bmax.x = std::max(ci.bmax.x, vp.x);
    ci.bmin.y = std::min(ci.bmin.y, vp.y); ci.bmax.y = std::max(ci.bmax.y, vp.y);
    ci.bmin.z = std::min(ci.bmin.z, vp.z); ci.bmax.z = std::max(ci.bmax.z, vp.z);
  }

  // Count triangles & open boundary edges per component (distinguishes single-sheet garment shells
  // cleanly from watertight double-walled collars, pockets, buttons, zippers, lapels & cuffs!)
  std::unordered_map<uint64_t, uint32_t> e_counts;
  e_counts.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u];
    const uint32_t b = mesh.indices[t * 3u + 1u];
    const uint32_t c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    ++out.comps[out.vert_comp_idx[a]].tri_count;
    ++e_counts[edge_key(a, b)];
    ++e_counts[edge_key(b, c)];
    ++e_counts[edge_key(c, a)];
  }
  for (const auto& [ek, cnt] : e_counts) {
    if (cnt == 1u) {
      const uint32_t a = static_cast<uint32_t>(ek >> 32);
      ++out.comps[out.vert_comp_idx[a]].boundary_edges;
    }
  }

  for (auto& ci : out.comps) {
    const float y_span = ci.bmax.y - ci.bmin.y;
    const float diag = len3(ci.bmax - ci.bmin);
    const bool cloth_ok = (ci.cloth_mat_verts * 5u >= ci.vert_count * 4u);
    ci.is_cloth_shell = (ci.tri_count >= 50u && cloth_ok && ci.boundary_edges >= 6u && y_span >= 0.145f * h_scale);
    ci.is_rigid_trim = (!ci.is_cloth_shell && ci.tri_count >= 8u && ci.tri_count <= 260u && diag <= 0.145f * h_scale);
  }

  out.vert_is_shell.assign(nv, 0u);
  for (size_t i = 0u; i < nv; ++i) {
    if (out.comps[out.vert_comp_idx[i]].is_cloth_shell) out.vert_is_shell[i] = 1u;
  }
  return out;
}

}  // namespace cloth_xpbd_detail

FabricPhysicsProfile evaluate_fabric_physics_profile(
    BoneMaterialKind mat,
    CharacterOutfitPreset outfit,
    bool is_lower_garment,
    bool is_outer_layer) noexcept {
  FabricPhysicsProfile p{};

  const bool is_swimwear_or_lycra =
      (outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
       outfit == CharacterOutfitPreset::HannahNavySwimsuit ||
       outfit == CharacterOutfitPreset::KiraSupSwimBarefoot ||
       (outfit == CharacterOutfitPreset::HannahAthleticLeggings && is_lower_garment));

  // 4-way stretch elastane swimwear / athletic compression Lycra
  if (is_swimwear_or_lycra) {
    // 210 g/m^2 4-way stretch polyamide/elastane athletic swimwear tricot / compression Lycra: isotropic recovery, soft bend!
    p.weave_class = FabricWeaveClass::StretchLycraSwim;
    p.areal_density_kg_m2 = 0.210f;
    p.thickness_m = 0.0008f;
    p.compliance_warp = 1.6e-6f;
    p.compliance_weft = 1.8e-6f;
    p.compliance_bias = 3.0e-6f;
    p.compliance_bend = 0.0190f;
    p.friction_mu = 0.74f;
    p.cuff_rib_scale = 0.995f;
    p.seam_stiffness_scale = 0.30f;
    p.crease_plasticity_01 = 0.02f;
    p.plastic_yield_rad = 0.45f;
    p.compliance_warp_bend = 0.0185f;
    p.compliance_weft_bend = 0.0195f;
    p.shear_softening_01 = 0.04f;
    p.rayleigh_damping = 0.35f;
    p.strain_limit_01 = 0.24f;
    p.seam_pucker_scale = 0.011f;
    p.loft_m = 0.0008f;
    p.static_friction_boost = 1.55f;
    return p;
  }

  // Waffle-knit thermal torso inside HannahSurgeonScrubsVest (material tag ClothLayer2Trousers on upper torso!)
  if (!is_lower_garment && !is_outer_layer && mat == BoneMaterialKind::ClothLayer2Trousers &&
      outfit == CharacterOutfitPreset::HannahSurgeonScrubsVest) {
    p.weave_class = FabricWeaveClass::ChunkyRibbedKnit;
    p.areal_density_kg_m2 = 0.270f;
    p.thickness_m = 0.0016f;
    p.compliance_warp = 4.5e-6f;
    p.compliance_weft = 7.8e-6f;
    p.compliance_bias = 1.4e-5f;
    p.compliance_bend = 0.0125f;
    p.friction_mu = 0.68f;
    p.cuff_rib_scale = 0.88f;
    p.seam_stiffness_scale = 0.34f;
    p.crease_plasticity_01 = 0.06f;
    p.plastic_yield_rad = 0.36f;
    p.compliance_warp_bend = 0.0115f;
    p.compliance_weft_bend = 0.0145f;
    p.shear_softening_01 = 0.10f;
    p.rayleigh_damping = 0.32f;
    p.strain_limit_01 = 0.20f;
    p.seam_pucker_scale = 0.014f;
    p.loft_m = 0.0010f;
    p.static_friction_boost = 1.50f;
    return p;
  }

  // Cotton/linen lower garments (e.g., Hannah white surgical scrub trousers or athletic running shorts)
  // keep true woven twill/cotton physics unless flagged as Lycra swimwear/leggings!
  if (is_lower_garment || mat == BoneMaterialKind::ClothLayer2Trousers) {
    if (is_lower_garment && mat == BoneMaterialKind::ClothLayer1Shirt) {
      // Lightweight woven cotton scrub trousers / linen shorts: crisp bias shear, soft drape, moderate crease memory
      p.weave_class = FabricWeaveClass::LightCottonScrub;
      p.areal_density_kg_m2 = 0.195f;
      p.thickness_m = 0.0012f;
      p.compliance_warp = 2.0e-6f;
      p.compliance_weft = 4.2e-6f;
      p.compliance_bias = 1.55e-5f;
      p.compliance_bend = 0.0145f;
      p.friction_mu = 0.58f;
      p.cuff_rib_scale = 0.92f;
      p.seam_stiffness_scale = 0.28f;
      p.crease_plasticity_01 = 0.18f;
      p.plastic_yield_rad = 0.25f;
      p.compliance_warp_bend = 0.0120f;
      p.compliance_weft_bend = 0.0155f;
      p.shear_softening_01 = 0.14f;
      p.rayleigh_damping = 0.27f;
      p.strain_limit_01 = 0.14f;
      p.seam_pucker_scale = 0.021f;
      p.loft_m = 0.0012f;
      p.static_friction_boost = 1.36f;
      return p;
    }
    if (is_lower_garment && outfit == CharacterOutfitPreset::HannahTrailRunner) {
      // 185 g/m^2 lightweight ripstop nylon running shorts
      p.weave_class = FabricWeaveClass::TechnicalShell;
      p.areal_density_kg_m2 = 0.175f;
      p.thickness_m = 0.0009f;
      p.compliance_warp = 1.0e-6f;
      p.compliance_weft = 2.0e-6f;
      p.compliance_bias = 6.0e-6f;
      p.compliance_bend = 0.0075f;
      p.friction_mu = 0.45f;
      p.cuff_rib_scale = 0.96f;
      p.seam_stiffness_scale = 0.22f;
      p.crease_plasticity_01 = 0.08f;
      p.plastic_yield_rad = 0.28f;
      p.compliance_warp_bend = 0.0065f;
      p.compliance_weft_bend = 0.0085f;
      p.shear_softening_01 = 0.14f;
      p.rayleigh_damping = 0.24f;
      p.strain_limit_01 = 0.11f;
      p.seam_pucker_scale = 0.014f;
      p.loft_m = 0.0010f;
      p.static_friction_boost = 1.25f;
      return p;
    }
    // 410 g/m^2 raw denim / cargo twill: stiff warp, diagonal twill bias shear, strong knee & ankle crease plasticity!
    p.weave_class = FabricWeaveClass::RawDenimTwill;
    p.areal_density_kg_m2 = 0.410f;
    p.thickness_m = 0.0016f;
    p.compliance_warp = 1.35e-6f;
    p.compliance_weft = 3.1e-6f;
    p.compliance_bias = 1.20e-5f;
    p.compliance_bend = 0.0052f;
    p.friction_mu = 0.63f;
    p.cuff_rib_scale = 0.95f;
    p.seam_stiffness_scale = 0.24f;
    p.crease_plasticity_01 = 0.42f;
    p.plastic_yield_rad = 0.21f;
    p.compliance_warp_bend = 0.0048f;
    p.compliance_weft_bend = 0.0082f;
    p.shear_softening_01 = 0.18f;
    p.rayleigh_damping = 0.28f;
    p.strain_limit_01 = 0.085f;
    p.seam_pucker_scale = 0.022f;
    p.loft_m = 0.0014f;
    p.static_friction_boost = 1.48f;
    return p;
  }

  if (mat == BoneMaterialKind::ClothLayer1Knit) {
    // 360 g/m^2 chunky 2x2 ribbed wool knit sweater/cardigan: directional rib bend, strong ribbing cuffs/hem -> blousing!
    p.weave_class = FabricWeaveClass::ChunkyRibbedKnit;
    p.areal_density_kg_m2 = 0.360f;
    p.thickness_m = 0.0024f;
    p.compliance_warp = 6.2e-6f;
    p.compliance_weft = 1.05e-5f;
    p.compliance_bias = 1.75e-5f;
    p.compliance_bend = 0.0148f;
    p.friction_mu = 0.70f;
    p.cuff_rib_scale = 0.80f;
    p.seam_stiffness_scale = 0.38f;
    p.crease_plasticity_01 = 0.06f;
    p.plastic_yield_rad = 0.34f;
    p.compliance_warp_bend = 0.0140f;
    p.compliance_weft_bend = 0.0185f;
    p.shear_softening_01 = 0.12f;
    p.rayleigh_damping = 0.30f;
    p.strain_limit_01 = 0.20f;
    p.seam_pucker_scale = 0.015f;
    p.loft_m = 0.0020f;
    p.static_friction_boost = 1.50f;
    return p;
  }

  if (mat == BoneMaterialKind::ClothLayer1Shirt) {
    // 155 g/m^2 cotton poplin / surgical scrub / plaid flannel: soft drape, crisp 7x bias shear!
    p.weave_class = FabricWeaveClass::LightCottonScrub;
    p.areal_density_kg_m2 = 0.155f;
    p.thickness_m = 0.0010f;
    p.compliance_warp = 2.1e-6f;
    p.compliance_weft = 4.4e-6f;
    p.compliance_bias = 1.60e-5f;
    p.compliance_bend = 0.0155f;
    p.friction_mu = 0.54f;
    p.cuff_rib_scale = 0.89f;
    p.seam_stiffness_scale = 0.28f;
    p.crease_plasticity_01 = 0.16f;
    p.plastic_yield_rad = 0.25f;
    p.compliance_warp_bend = 0.0135f;
    p.compliance_weft_bend = 0.0165f;
    p.shear_softening_01 = 0.14f;
    p.rayleigh_damping = 0.26f;
    p.strain_limit_01 = 0.15f;
    p.seam_pucker_scale = 0.020f;
    p.loft_m = 0.0010f;
    p.static_friction_boost = 1.35f;
    return p;
  }

  // Heavy outerwear overrides for leather & canvas aprons / vests
  if (outfit == CharacterOutfitPreset::DamirOutcastLeather ||
      outfit == CharacterOutfitPreset::OlafBrawlerLeatherVest ||
      outfit == CharacterOutfitPreset::HannesElectricianApron) {
    p.weave_class = FabricWeaveClass::DistressedLeather;
    p.areal_density_kg_m2 = 0.780f;
    p.thickness_m = 0.0026f;
    p.compliance_warp = 7.8e-7f;
    p.compliance_weft = 1.1e-6f;
    p.compliance_bias = 3.0e-6f;
    p.compliance_bend = 0.0018f;
    p.friction_mu = 0.55f;
    p.cuff_rib_scale = 0.94f;
    p.seam_stiffness_scale = 0.22f;
    p.crease_plasticity_01 = 0.56f;
    p.plastic_yield_rad = 0.18f;
    p.compliance_warp_bend = 0.0016f;
    p.compliance_weft_bend = 0.0020f;
    p.shear_softening_01 = 0.03f;
    p.rayleigh_damping = 0.22f;
    p.strain_limit_01 = 0.07f;
    p.seam_pucker_scale = 0.016f;
    p.loft_m = 0.0018f;
    p.static_friction_boost = 1.45f;
    return p;
  }

  if (outfit == CharacterOutfitPreset::LeonCharcoalAnorak ||
      outfit == CharacterOutfitPreset::NicoLinemanCopperJacket) {
    // 185 g/m^2 technical windproof ripstop shell: crisp creases, low bias stretch, taut drape!
    p.weave_class = FabricWeaveClass::TechnicalShell;
    p.areal_density_kg_m2 = 0.185f;
    p.thickness_m = 0.0011f;
    p.compliance_warp = 1.1e-6f;
    p.compliance_weft = 2.2e-6f;
    p.compliance_bias = 6.5e-6f;
    p.compliance_bend = 0.0024f;
    p.friction_mu = 0.48f;
    p.cuff_rib_scale = 0.93f;
    p.seam_stiffness_scale = 0.22f;
    p.crease_plasticity_01 = 0.15f;
    p.plastic_yield_rad = 0.22f;
    p.compliance_warp_bend = 0.0020f;
    p.compliance_weft_bend = 0.0028f;
    p.shear_softening_01 = 0.16f;
    p.rayleigh_damping = 0.22f;
    p.strain_limit_01 = 0.09f;
    p.seam_pucker_scale = 0.012f;
    p.loft_m = 0.0014f;
    p.static_friction_boost = 1.28f;
    return p;
  }

  if (mat == BoneMaterialKind::ClothLayer3Accent ||
      outfit == CharacterOutfitPreset::IngaPoliceTactical ||
      outfit == CharacterOutfitPreset::HannahSurgeonScrubsVest) {
    // Structured woven ripstop / Cordura utility vest or canvas apron: crisp tailored drape,
    // high bending resistance & low crease plasticity so outer vests NEVER buckle into origami fins!
    p.weave_class = FabricWeaveClass::CanvasApron;
    p.areal_density_kg_m2 = 0.420f;
    p.thickness_m = 0.0018f;
    p.compliance_warp = 1.05e-6f;
    p.compliance_weft = 1.75e-6f;
    p.compliance_bias = 6.2e-6f;
    p.compliance_bend = 0.0015f;
    p.friction_mu = 0.56f;
    p.cuff_rib_scale = 0.96f;
    p.seam_stiffness_scale = 0.24f;
    p.crease_plasticity_01 = 0.05f;
    p.plastic_yield_rad = 0.58f;
    p.compliance_warp_bend = 0.0013f;
    p.compliance_weft_bend = 0.0018f;
    p.shear_softening_01 = 0.08f;
    p.rayleigh_damping = 0.28f;
    p.strain_limit_01 = 0.09f;
    p.seam_pucker_scale = 0.008f;
    p.loft_m = 0.0014f;
    p.static_friction_boost = 1.32f;
    return p;
  }

  if (mat == BoneMaterialKind::ClothLayer0Cotton) {
    // Hoodie fleece / chunky cardigan (`Anna`, `Timur`): soft knit-fleece with strong ribbing cuffs!
    p.weave_class = FabricWeaveClass::ChunkyRibbedKnit;
    p.areal_density_kg_m2 = 0.390f;
    p.thickness_m = 0.0022f;
    p.compliance_warp = 4.2e-6f;
    p.compliance_weft = 7.6e-6f;
    p.compliance_bias = 1.6e-5f;
    p.compliance_bend = 0.0110f;
    p.friction_mu = 0.66f;
    p.cuff_rib_scale = 0.83f;
    p.seam_stiffness_scale = 0.32f;
    p.crease_plasticity_01 = 0.12f;
    p.plastic_yield_rad = 0.28f;
    p.compliance_warp_bend = 0.0098f;
    p.compliance_weft_bend = 0.0135f;
    p.shear_softening_01 = 0.10f;
    p.rayleigh_damping = 0.29f;
    p.strain_limit_01 = 0.18f;
    p.seam_pucker_scale = 0.018f;
    p.loft_m = 0.0018f;
    p.static_friction_boost = 1.46f;
    return p;
  }

  // Default: Heavy Boiled Wool Coat / Waxed Field Jacket / Parka (`ClothLayer0Heavy`, 520 g/m^2)
  p.weave_class = FabricWeaveClass::HeavyWoolCoat;
  p.areal_density_kg_m2 = 0.520f;
  p.thickness_m = 0.0022f;
  p.compliance_warp = 1.25e-6f;
  p.compliance_weft = 2.5e-6f;
  p.compliance_bias = 9.5e-6f;
  p.compliance_bend = 0.0044f;
  p.friction_mu = 0.66f;
  p.cuff_rib_scale = 0.90f;
  p.seam_stiffness_scale = 0.24f;
  p.crease_plasticity_01 = 0.20f;
  p.plastic_yield_rad = 0.24f;
  p.compliance_warp_bend = 0.0036f;
  p.compliance_weft_bend = 0.0054f;
  p.shear_softening_01 = 0.08f;
  p.rayleigh_damping = 0.26f;
  p.strain_limit_01 = 0.11f;
  p.seam_pucker_scale = 0.015f;
  p.loft_m = 0.0016f;
  p.static_friction_boost = 1.42f;
  return p;
}

size_t subdivide_cloth_shell_4x(ProceduralBoneMesh& mesh, float h_scale) {
  const size_t nv_orig = mesh.positions.size() / 3u;
  const size_t ni_orig = mesh.indices.size();
  if (nv_orig < 12u || ni_orig < 36u) return 0u;

  const MeshComponentPartition part = classify_cloth_components(mesh, h_scale);
  size_t shell_tris = 0u;
  for (size_t t = 0u; t + 2u < ni_orig; t += 3u) {
    const uint32_t a = mesh.indices[t];
    if (a < nv_orig && part.vert_is_shell[a]) ++shell_tris;
  }
  if (shell_tris == 0u) return 0u;

  // Build opposite-vertex map for Loop-Butterworth midpoint fairing on interior shell edges!
  struct OppVerts {
    uint32_t c = 0u;
    uint32_t d = 0u;
    uint8_t cnt = 0u;
  };
  std::unordered_map<uint64_t, OppVerts> opp_map;
  opp_map.reserve(shell_tris * 2u);
  for (size_t t = 0u; t + 2u < ni_orig; t += 3u) {
    const uint32_t a = mesh.indices[t];
    const uint32_t b = mesh.indices[t + 1u];
    const uint32_t c = mesh.indices[t + 2u];
    if (a >= nv_orig || b >= nv_orig || c >= nv_orig) continue;
    if (!part.vert_is_shell[a] || !part.vert_is_shell[b] || !part.vert_is_shell[c]) continue;
    const uint32_t te[3][3] = {{a, b, c}, {b, c, a}, {c, a, b}};
    for (int e = 0; e < 3; ++e) {
      auto& ov = opp_map[edge_key(te[e][0], te[e][1])];
      if (ov.cnt == 0u) {
        ov.c = te[e][2];
        ov.cnt = 1u;
      } else if (ov.cnt == 1u && te[e][2] != ov.c) {
        ov.d = te[e][2];
        ov.cnt = 2u;
      }
    }
  }

  const bool has_n = (mesh.normals.size() == nv_orig * 3u);
  const bool has_ao = (mesh.vertex_ao.size() == nv_orig);
  const bool has_jid = (mesh.vertex_joint_id.size() == nv_orig);
  const bool has_jid_b = (mesh.vertex_joint_id_b.size() == nv_orig);
  const bool has_jw = (mesh.vertex_joint_w_a.size() == nv_orig);
  const bool has_vm = (mesh.vertex_material.size() == nv_orig);
  const bool has_fib = (mesh.vertex_fiber_oct.size() == nv_orig * 2u);
  const bool has_uv = (mesh.vertex_uv.size() == nv_orig * 2u);

  std::unordered_map<uint64_t, uint32_t> mid_map;
  mid_map.reserve(shell_tris * 2u);

  auto get_pos = [&](uint32_t idx) -> V3 {
    return {mesh.positions[idx * 3u], mesh.positions[idx * 3u + 1u], mesh.positions[idx * 3u + 2u]};
  };

  auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
    const uint64_t k = edge_key(a, b);
    const auto it = mid_map.find(k);
    if (it != mid_map.end()) return it->second;

    const uint32_t nid = static_cast<uint32_t>(mesh.positions.size() / 3u);
    V3 pm = (get_pos(a) + get_pos(b)) * 0.5f;
    const auto oit = opp_map.find(k);
    if (oit != opp_map.end() && oit->second.cnt == 2u) {
      // Gentle Loop fairing removes faceted polygon silhouettes while preserving sharp folds!
      const V3 pc = get_pos(oit->second.c);
      const V3 pd = get_pos(oit->second.d);
      pm = (get_pos(a) + get_pos(b)) * 0.44f + (pc + pd) * 0.06f;
    }
    mesh.positions.push_back(pm.x);
    mesh.positions.push_back(pm.y);
    mesh.positions.push_back(pm.z);

    if (has_n) {
      const V3 nm = norm3({mesh.normals[a * 3u] + mesh.normals[b * 3u],
                           mesh.normals[a * 3u + 1u] + mesh.normals[b * 3u + 1u],
                           mesh.normals[a * 3u + 2u] + mesh.normals[b * 3u + 2u]});
      mesh.normals.push_back(nm.x);
      mesh.normals.push_back(nm.y);
      mesh.normals.push_back(nm.z);
    }
    if (has_ao) {
      mesh.vertex_ao.push_back(static_cast<uint8_t>((static_cast<uint32_t>(mesh.vertex_ao[a]) +
                                                     static_cast<uint32_t>(mesh.vertex_ao[b])) >> 1u));
    }
    if (has_jid) {
      const uint8_t ja = mesh.vertex_joint_id[a];
      const uint8_t jb = mesh.vertex_joint_id[b];
      if (ja == jb) {
        mesh.vertex_joint_id.push_back(ja);
        if (has_jid_b) mesh.vertex_joint_id_b.push_back(mesh.vertex_joint_id_b[a]);
        if (has_jw) mesh.vertex_joint_w_a.push_back(0.5f * (mesh.vertex_joint_w_a[a] + mesh.vertex_joint_w_a[b]));
      } else {
        // Cross-joint boundary edge: smooth 50/50 2-bone LBS blend between parent & child joint!
        mesh.vertex_joint_id.push_back(ja);
        if (has_jid_b) mesh.vertex_joint_id_b.push_back(jb);
        if (has_jw) mesh.vertex_joint_w_a.push_back(0.5f);
      }
    }
    if (has_vm) {
      mesh.vertex_material.push_back(mesh.vertex_material[a]);
    }
    if (has_fib) {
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
  new_idx.reserve(ni_orig + shell_tris * 9u);
  for (size_t t = 0u; t + 2u < ni_orig; t += 3u) {
    const uint32_t a = mesh.indices[t];
    const uint32_t b = mesh.indices[t + 1u];
    const uint32_t c = mesh.indices[t + 2u];
    if (a >= nv_orig || b >= nv_orig || c >= nv_orig) continue;
    if (part.vert_is_shell[a] && part.vert_is_shell[b] && part.vert_is_shell[c]) {
      const uint32_t mab = get_mid(a, b);
      const uint32_t mbc = get_mid(b, c);
      const uint32_t mca = get_mid(c, a);
      new_idx.push_back(a);   new_idx.push_back(mab); new_idx.push_back(mca);
      new_idx.push_back(mab); new_idx.push_back(b);   new_idx.push_back(mbc);
      new_idx.push_back(mca); new_idx.push_back(mbc); new_idx.push_back(c);
      new_idx.push_back(mab); new_idx.push_back(mbc); new_idx.push_back(mca);
    } else {
      new_idx.push_back(a);
      new_idx.push_back(b);
      new_idx.push_back(c);
    }
  }
  mesh.indices.swap(new_idx);
  return shell_tris;
}

}  // namespace bs::anatomy
