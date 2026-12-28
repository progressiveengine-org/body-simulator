// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase C1: SOTA Anisotropic Multi-Layer XPBD Cloth Physics Engine (`bs_anatomy`, C++26).
 *
 * Implements:
 *   - Physical textile profiles (areal density kg/m^2, warp/weft/45-deg bias compliance,
 *     dihedral bending, Coulomb friction, ribbing contraction, seam stiffness, crease plasticity)
 *   - Watertight 1-level Loop-smoothed 4x subdivision strictly on open cloth shell components
 *   - Live per-joint anatomical grain frame (warp/weft/bias orthotropic stretch)
 *   - Hierarchical multi-layer contact (`Skin -> Inner -> Mid -> Outer`) with auto tucked/untucked
 *     ordering, waist-belt/strap compression, live boot-top trouser stacking & 3D self-collision
 *   - Locked trim/flange/button/pocket/lapel/collar attachment transfer + crease cavity AO baking
 */
#include "anatomy/clothing/cloth_xpbd_internal.h"

namespace bs::anatomy {

using namespace cloth_xpbd_detail;

namespace {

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
  return std::atan2(sin_t, cos_t);
}

void recompute_shell_normals(ProceduralBoneMesh& mesh, const std::vector<uint8_t>& vert_is_shell) {
  const size_t nv = mesh.positions.size() / 3u;
  const size_t nt = mesh.indices.size() / 3u;
  if (nv == 0u || nt == 0u) return;
  if (mesh.normals.size() != nv * 3u) mesh.normals.assign(nv * 3u, 0.0f);

  std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u];
    const uint32_t b = mesh.indices[t * 3u + 1u];
    const uint32_t c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!vert_is_shell[a] && !vert_is_shell[b] && !vert_is_shell[c]) continue;
    const V3 pa{mesh.positions[a * 3u], mesh.positions[a * 3u + 1u], mesh.positions[a * 3u + 2u]};
    const V3 pb{mesh.positions[b * 3u], mesh.positions[b * 3u + 1u], mesh.positions[b * 3u + 2u]};
    const V3 pc{mesh.positions[c * 3u], mesh.positions[c * 3u + 1u], mesh.positions[c * 3u + 2u]};
    const V3 fn = cross3(pb - pa, pc - pa);
    acc[a] = acc[a] + fn;
    acc[b] = acc[b] + fn;
    acc[c] = acc[c] + fn;
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!vert_is_shell[i]) continue;
    if (len2_3(acc[i]) > 1e-12f) {
      const V3 nn = norm3(acc[i]);
      mesh.normals[i * 3u] = nn.x;
      mesh.normals[i * 3u + 1u] = nn.y;
      mesh.normals[i * 3u + 2u] = nn.z;
    }
  }
}

/// Computes live world-space anatomical grain (warp) axes for each of the 20 CT rig joints from live skin!
std::array<V3, 20> compute_live_joint_warp_axes(const ProceduralSkeleton& skel) {
  std::array<V3, 20> axes{};
  for (auto& a : axes) a = {0.0f, 1.0f, 0.0f};

  std::array<V3, 20> jsum{};
  std::array<size_t, 20> jcnt{};
  for (const auto& p : skel.parts) {
    if (p.name != "Skin_IntegumentTorso" && p.name != "Skin_IntegumentLimbs" &&
        p.name != "Skin_Hands" && p.name != "Skin_Feet") {
      continue;
    }
    const size_t nv = p.positions.size() / 3u;
    if (p.vertex_joint_id.size() != nv) continue;
    for (size_t i = 0u; i < nv; ++i) {
      const uint8_t j = p.vertex_joint_id[i];
      if (j < 20u) {
        jsum[j] = jsum[j] + V3{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
        ++jcnt[j];
      }
    }
  }

  std::array<V3, 20> jc{};
  std::array<bool, 20> valid{};
  for (size_t j = 0u; j < 20u; ++j) {
    if (jcnt[j] >= 4u) {
      jc[j] = jsum[j] * (1.0f / static_cast<float>(jcnt[j]));
      valid[j] = true;
    }
  }
  auto set_axis = [&](size_t dst, size_t hi, size_t lo) {
    if (valid[hi] && valid[lo]) {
      const V3 d = jc[hi] - jc[lo];
      if (len3(d) > 0.04f) axes[dst] = norm3(d);
    }
  };
  // Torso spine grain (pelvis -> thorax/neck)
  const size_t tor_hi = valid[3] ? 3u : (valid[2] ? 2u : 1u);
  const size_t tor_lo = valid[0] ? 0u : 1u;
  if (tor_hi != tor_lo) {
    set_axis(0u, tor_hi, tor_lo);
    set_axis(1u, tor_hi, tor_lo);
    set_axis(2u, tor_hi, tor_lo);
    set_axis(3u, tor_hi, tor_lo);
    set_axis(4u, tor_hi, tor_lo);
    set_axis(6u, tor_hi, tor_lo);
    set_axis(7u, tor_hi, tor_lo);
  }
  // Upper & lower limbs: warp runs longitudinally along each live bone segment!
  set_axis(8u, 8u, 10u);
  set_axis(9u, 9u, 11u);
  set_axis(10u, 8u, 10u);
  set_axis(11u, 9u, 11u);
  if (valid[12]) set_axis(10u, 10u, 12u);
  if (valid[13]) set_axis(11u, 11u, 13u);
  set_axis(14u, 14u, 16u);
  set_axis(15u, 15u, 17u);
  set_axis(16u, 16u, 18u);
  set_axis(17u, 17u, 19u);
  return axes;
}

/// Estimates mean waist radial distance of a garment layer (`y` in `[0.92..1.05]*h_scale`) to auto-detect
/// whether `Clothing_BaseLayer` is worn TUCKED inside `Clothing_LowerLayer` or UNTUCKED over it!
float measure_waist_mean_radius(const ProceduralBoneMesh& mesh, float waist_y, float h_scale) {
  const size_t nv = mesh.positions.size() / 3u;
  if (nv == 0u) return 0.0f;
  double r_sum = 0.0;
  size_t cnt = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    const float py = mesh.positions[i * 3u + 1u];
    if (std::fabs(py - waist_y) > 0.055f * h_scale) continue;
    const float px = mesh.positions[i * 3u];
    const float pz = mesh.positions[i * 3u + 2u];
    const float r = std::hypot(px, pz);
    if (r > 0.05f * h_scale && r < 0.34f * h_scale) {
      r_sum += static_cast<double>(r);
      ++cnt;
    }
  }
  return (cnt >= 16u) ? static_cast<float>(r_sum / static_cast<double>(cnt)) : 0.0f;
}

struct TrimAttachment {
  uint32_t vert_idx = 0u;
  uint32_t shell_idx = 0u;
  float weight = 0.0f;
};

struct ClothEdgeConstraint {
  uint32_t a = 0u;
  uint32_t b = 0u;
  float rest_len = 0.0f;
  float compliance_stretch = 2.0e-6f;
  float compliance_compress = 6.0e-6f;
};

struct ClothHingeConstraint {
  uint32_t a = 0u;
  uint32_t b = 0u;
  uint32_t c = 0u;
  uint32_t d = 0u;
  float rest_dihedral = 0.0f;
  float bend_compliance = 0.01f;
  bool is_interfaced_seam = false;
};

struct LayerSimParams {
  bool is_lower = false;
  bool is_outer = false;
  float min_substrate_clearance_m = 0.0028f;
  FabricPhysicsProfile prof{};
};

void simulate_single_garment_layer(
    ProceduralBoneMesh& mesh,
    const ClothContactGrid& collider,
    const BeltStrapField& belts,
    const BootCollarSpec& boots,
    const std::array<V3, 20>& joint_warp_axes,
    const LayerSimParams& lp,
    const ClothXpbdOptions& opt,
    float h_scale,
    ClothXpbdReport& rep,
    double& sum_disp_m,
    size_t& cnt_disp) {
  const size_t nv = mesh.positions.size() / 3u;
  const size_t nt = mesh.indices.size() / 3u;
  if (nv < 12u || nt < 12u) return;

  const MeshComponentPartition part = classify_cloth_components(mesh, h_scale);
  size_t shell_vert_cnt = 0u;
  for (uint8_t fl : part.vert_is_shell) {
    if (fl) ++shell_vert_cnt;
  }
  if (shell_vert_cnt < 24u) return;

  ++rep.layers_simulated;
  rep.total_vertices += nv;
  rep.total_triangles += nt;

  const bool has_n = (mesh.normals.size() == nv * 3u);
  const bool has_j = (mesh.vertex_joint_id.size() == nv);
  const bool has_jb = (mesh.vertex_joint_id_b.size() == nv && mesh.vertex_joint_w_a.size() == nv);
  const bool has_vm = (mesh.vertex_material.size() == nv);

  std::vector<V3> p_init(nv), n_init(nv), p(nv), p_prev(nv), v(nv, {0.0f, 0.0f, 0.0f});
  const V3 spine_up = joint_warp_axes[2u];  // Live torso anatomical up axis (pose-invariant in seated/bent/supine!)
  float s_shell_min = 1e9f, s_shell_max = -1e9f;
  float y_shell_min = 1e9f, y_shell_max = -1e9f;
  float s_arm_min_l = 1e9f, s_arm_min_r = 1e9f;
  for (size_t i = 0u; i < nv; ++i) {
    p_init[i] = {mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
    n_init[i] = has_n ? norm3({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]})
                      : V3{0.0f, 0.0f, 1.0f};
    p[i] = p_init[i];
    p_prev[i] = p_init[i];
    if (part.vert_is_shell[i]) {
      const float sp = dot3(p_init[i], spine_up);
      s_shell_min = std::min(s_shell_min, sp);
      s_shell_max = std::max(s_shell_max, sp);
      y_shell_min = std::min(y_shell_min, p_init[i].y);
      y_shell_max = std::max(y_shell_max, p_init[i].y);
      const uint8_t jid = has_j ? mesh.vertex_joint_id[i] : 2u;
      if (jid == 8u || jid == 10u) s_arm_min_l = std::min(s_arm_min_l, dot3(p_init[i], joint_warp_axes[10u]));
      if (jid == 9u || jid == 11u) s_arm_min_r = std::min(s_arm_min_r, dot3(p_init[i], joint_warp_axes[11u]));
    }
  }

  // Bind every non-shell trim/hardware/flange/pocket/collar vertex to its closest shell vertex BEFORE XPBD!
  std::vector<TrimAttachment> trim_binds;
  {
    const float cell_h = 0.028f * h_scale;
    const float inv_h = 1.0f / cell_h;
    std::unordered_map<int64_t, std::vector<uint32_t>> shell_hash;
    shell_hash.reserve(shell_vert_cnt / 2u);
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i]) continue;
      const int ix = static_cast<int>(std::floor(p_init[i].x * inv_h));
      const int iy = static_cast<int>(std::floor(p_init[i].y * inv_h));
      const int iz = static_cast<int>(std::floor(p_init[i].z * inv_h));
      shell_hash[grid_cell_key(ix, iy, iz)].push_back(static_cast<uint32_t>(i));
    }
    const float max_bind_r = 0.042f * h_scale;
    const float max_bind_r2 = max_bind_r * max_bind_r;
    for (size_t i = 0u; i < nv; ++i) {
      if (part.vert_is_shell[i]) continue;
      const int cx = static_cast<int>(std::floor(p_init[i].x * inv_h));
      const int cy = static_cast<int>(std::floor(p_init[i].y * inv_h));
      const int cz = static_cast<int>(std::floor(p_init[i].z * inv_h));
      float best_d2 = max_bind_r2;
      uint32_t best_s = 0u;
      bool found = false;
      for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            const auto it = shell_hash.find(grid_cell_key(cx + dx, cy + dy, cz + dz));
            if (it == shell_hash.end()) continue;
            for (uint32_t si : it->second) {
              const float d2 = len2_3(p_init[si] - p_init[i]);
              if (d2 < best_d2) {
                best_d2 = d2;
                best_s = si;
                found = true;
              }
            }
          }
        }
      }
      if (found) {
        const float w = 1.0f - smoothstep01(0.012f * h_scale, max_bind_r, std::sqrt(best_d2));
        trim_binds.push_back({static_cast<uint32_t>(i), best_s, std::max(0.25f, w)});
      }
    }
  }

  // Build shell topology (unique edges, boundary flags, dihedral hinges & areal vertex masses!)
  struct EdgeAdj {
    uint32_t c = 0u;
    uint32_t d = 0u;
    uint8_t count = 0u;
  };
  std::unordered_map<uint64_t, EdgeAdj> edge_map;
  edge_map.reserve(nt * 2u);
  std::vector<float> vert_area(nv, 0.0f);

  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u];
    const uint32_t i1 = mesh.indices[t * 3u + 1u];
    const uint32_t i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    if (!part.vert_is_shell[i0] || !part.vert_is_shell[i1] || !part.vert_is_shell[i2]) continue;

    const float area = 0.5f * len3(cross3(p_init[i1] - p_init[i0], p_init[i2] - p_init[i0]));
    vert_area[i0] += area / 3.0f;
    vert_area[i1] += area / 3.0f;
    vert_area[i2] += area / 3.0f;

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

  std::vector<uint8_t> is_boundary(nv, 0u);
  std::unordered_map<uint64_t, uint32_t> edge_lookup;
  edge_lookup.reserve(edge_map.size());
  for (const auto& [k, adj] : edge_map) {
    edge_lookup.emplace(k, 1u);
    if (adj.count == 1u) {
      const uint32_t a = static_cast<uint32_t>(k >> 32);
      const uint32_t b = static_cast<uint32_t>(k & 0xFFFFFFFFu);
      is_boundary[a] = 1u;
      is_boundary[b] = 1u;
    }
  }

  // Detect whether this upper garment has an open-front lapel split
  bool has_open_front = false;
  if (!lp.is_lower) {
    size_t front_bndry = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_boundary[i]) continue;
      if (p_init[i].z > 0.03f * h_scale && std::fabs(p_init[i].x) > 0.014f * h_scale &&
          std::fabs(p_init[i].x) < 0.135f * h_scale &&
          p_init[i].y > y_shell_min + 0.05f * h_scale && p_init[i].y < y_shell_max - 0.07f * h_scale) {
        ++front_bndry;
      }
    }
    has_open_front = (front_bndry >= 8u);
  }

  // Compute physical areal vertex masses & anatomical support pinning (`pin_tether`, `inv_m`)
  double area_sum = 0.0;
  for (size_t i = 0u; i < nv; ++i) {
    if (part.vert_is_shell[i]) area_sum += static_cast<double>(vert_area[i]);
  }
  const float mean_area = std::max(1e-6f, static_cast<float>(area_sum / static_cast<double>(shell_vert_cnt)));
  const float rho_ratio = std::clamp(lp.prof.areal_density_kg_m2 / 0.25f, 0.45f, 3.40f);

  std::vector<float> inv_m(nv, 0.0f);
  std::vector<float> pin_tether(nv, 0.0f);
  std::vector<uint8_t> is_arm_v(nv, 0u);
  std::vector<uint8_t> is_joint_flex_zone(nv, 0u);

  const float live_relax_scale = opt.post_pose_live_mode ? 0.48f : 1.0f;

  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i]) continue;
    const uint8_t jid = has_j ? mesh.vertex_joint_id[i] : 2u;
    const bool is_arm = (jid == 8u || jid == 9u || jid == 10u || jid == 11u);
    is_arm_v[i] = is_arm ? 1u : 0u;
    if (has_jb && mesh.vertex_joint_id_b[i] != jid &&
        mesh.vertex_joint_w_a[i] > 0.06f && mesh.vertex_joint_w_a[i] < 0.94f) {
      is_joint_flex_zone[i] = 1u;
    }

    const float rel_y = (dot3(p_init[i], spine_up) - s_shell_min) / std::max(0.05f, s_shell_max - s_shell_min);
    float tether = 0.04f;

    if (lp.is_lower) {
      // Trousers hang from the waistband (`rel_y > 0.91` or pelvis joint) with free draping over knees & ankle stacks!
      const float wb_pin = (jid == 0u || jid == 1u) ? smoothstep01(0.86f, 0.98f, rel_y) : smoothstep01(0.92f, 0.99f, rel_y);
      const float hip_guide = smoothstep01(0.72f, 0.91f, rel_y) * 0.24f * live_relax_scale;
      const float leg_guide = 0.055f * live_relax_scale;
      tether = std::max({wb_pin * 0.88f, hip_guide, leg_guide});
    } else if (is_arm) {
      // Elastic waffle-knit thermal forearm sleeves (`ClothLayer2Trousers` inside `Clothing_BaseLayer`, e.g. Hannah!)
      // cling snugly around flexed elbows & forearms instead of sagging downward like loose curtains under gravity!
      const bool is_elastic_knit_sleeve =
          (!lp.is_outer && has_vm &&
           mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers));
      const float cap_pin = smoothstep01(0.78f, 0.95f, rel_y) * 0.62f;
      const float sleeve_guide = is_elastic_knit_sleeve
                                     ? 0.44f
                                     : ((is_joint_flex_zone[i] ? 0.04f : 0.10f) * live_relax_scale);
      tether = std::max(cap_pin, sleeve_guide);
    } else if (opt.outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
               opt.outfit == CharacterOutfitPreset::HannahNavySwimsuit) {
      // Biaxial stretch-elastane athletic one-piece hugs torso, bust, waist, hips & crotch tightly without gravity sag!
      // Pin continuous 8.5 mm elastic binding bands (`ClothLayer3Accent`) & clipped edges cleanly onto the live contour
      // so self-collision NEVER repels the overlapping folded binding trim away from the swimsuit body!
      const bool is_elastic_trim =
          (has_vm && mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent));
      tether = (is_elastic_trim || is_boundary[i]) ? 0.96f : 0.88f;
    } else {
      // Upper garments hang physically from shoulder ridge & neckline; lower coat skirts hang FREE under gravity!
      const float top_band = smoothstep01(0.84f, 0.98f, rel_y);
      const float sh_ridge = top_band * smoothstep01(0.25f, 0.72f, dot3(n_init[i], spine_up));
      const float neck_ring = (is_boundary[i] && rel_y > 0.78f) ? 0.84f : 0.0f;
      const float upper_chest = smoothstep01(0.50f, 0.86f, rel_y) * 0.16f * live_relax_scale;
      // Below waist (`rel_y < 0.45`): structured sleeveless vests keep a tailored silhouette while coats drape free!
      const bool is_hannah_vest = (lp.is_outer && opt.outfit == CharacterOutfitPreset::HannahSurgeonScrubsVest);
      const float skirt_free = (is_hannah_vest ? 0.36f : (lp.is_outer ? 0.015f : 0.030f)) * live_relax_scale;
      tether = std::max({sh_ridge * 0.88f, neck_ring, top_band * 0.56f, upper_chest, skirt_free});
    }

    pin_tether[i] = clamp01(tether);
    const float mass_norm = std::clamp(vert_area[i] / mean_area, 0.30f, 2.60f) * rho_ratio;
    inv_m[i] = (pin_tether[i] >= 0.95f) ? 0.0f : (1.0f / std::max(0.20f, mass_norm));
  }

  // Build anisotropic orthotropic Warp / Weft / 45-deg Bias stretch edges, pattern seams, ribbing & hinges!
  std::vector<ClothEdgeConstraint> edges;
  std::vector<ClothHingeConstraint> hinges;
  edges.reserve(edge_map.size());
  hinges.reserve(edge_map.size());

  const bool is_knit_mat = (lp.prof.weave_class == FabricWeaveClass::ChunkyRibbedKnit) ||
                           (has_vm && mesh.material == BoneMaterialKind::ClothLayer1Knit);

  // Phase C1.5 Live Joint Flexion Buckling Kinematics (post-pose elbow & knee compression creases!):
  // Computes exact live hinge flexion angle & concave inward crook bisector directly from posed bone axes!
  struct FlexJointInfo {
    uint8_t j_prox = 0u;
    uint8_t j_dist = 0u;
    float flex_01 = 0.0f;
    V3 inward_dir{0.0f, 0.0f, 1.0f};
  };
  auto make_flex = [&](uint8_t jp, uint8_t jd) -> FlexJointInfo {
    const V3 ap = joint_warp_axes[jp];
    const V3 ad = joint_warp_axes[jd];
    const float ang = std::acos(std::clamp(dot3(ap, ad), -1.0f, 1.0f));
    const float f01 = opt.post_pose_live_mode ? smoothstep01(0.24f, 1.45f, ang) : 0.0f;
    const V3 diff = ap - ad;
    const V3 in_d = (len3(diff) > 1e-4f) ? norm3(diff) : V3{0.0f, 0.0f, 1.0f};
    return {jp, jd, f01, in_d};
  };
  const std::array<FlexJointInfo, 4> flex_joints{{
      make_flex(8u, 10u),   // Left elbow
      make_flex(9u, 11u),   // Right elbow
      make_flex(14u, 16u),  // Left knee
      make_flex(15u, 17u),  // Right knee
  }};
  auto eval_flex_concave = [&](size_t vi, uint8_t jid, const V3& n_v) -> float {
    if (!opt.post_pose_live_mode || !is_joint_flex_zone[vi]) return 0.0f;
    for (const auto& fj : flex_joints) {
      if (fj.flex_01 <= 0.01f) continue;
      if (jid == fj.j_prox || jid == fj.j_dist) {
        return fj.flex_01 * smoothstep01(0.08f, 0.72f, dot3(n_v, fj.inward_dir));
      }
    }
    return 0.0f;
  };

  for (const auto& [k, adj] : edge_map) {
    const uint32_t a = static_cast<uint32_t>(k >> 32);
    const uint32_t b = static_cast<uint32_t>(k & 0xFFFFFFFFu);
    const V3 ev = p_init[b] - p_init[a];
    const float l0 = len3(ev);
    if (l0 < 1e-6f) continue;

    const V3 e_hat = ev * (1.0f / l0);
    const V3 nm = norm3(n_init[a] + n_init[b]);
    const uint8_t ja = has_j ? mesh.vertex_joint_id[a] : 2u;
    const uint8_t jb = has_j ? mesh.vertex_joint_id[b] : 2u;
    const V3 seg_ax = (ja < 20u) ? joint_warp_axes[ja] : V3{0.0f, 1.0f, 0.0f};
    const V3 warp_proj = seg_ax - nm * dot3(seg_ax, nm);
    const V3 t_warp = (len3(warp_proj) > 1e-5f) ? norm3(warp_proj) : V3{0.0f, 1.0f, 0.0f};
    const V3 t_weft = norm3(cross3(nm, t_warp));

    const float c_warp = std::fabs(dot3(e_hat, t_warp));
    const float c_weft = std::fabs(dot3(e_hat, t_weft));
    const float w2 = c_warp * c_warp;
    const float f2 = c_weft * c_weft;
    const float bias_w = clamp01(4.0f * w2 * f2);

    if (bias_w >= 0.55f) ++rep.bias_edges;
    else if (w2 >= f2) ++rep.warp_edges;
    else ++rep.weft_edges;

    float comp_s = (1.0f - bias_w) * (w2 * lp.prof.compliance_warp + f2 * lp.prof.compliance_weft) +
                   bias_w * lp.prof.compliance_bias;
    float rest_l = l0;

    // Pattern Seam Interfacing, Armhole Scye, Shoulder Seam, Lateral Outseam & Front Placket!
    const V3 pm = (p_init[a] + p_init[b]) * 0.5f;
    const float rel_ym = (dot3(pm, spine_up) - s_shell_min) / std::max(0.05f, s_shell_max - s_shell_min);
    bool is_seam_edge = false;
    bool is_placket_seam = false;
    if (opt.enable_seam_interfacing) {
      const bool armhole_scye = (is_arm_v[a] != is_arm_v[b]) || (ja != jb && (ja == 8u || ja == 9u || jb == 8u || jb == 9u));
      const bool shoulder_seam = (!lp.is_lower && rel_ym > 0.86f && dot3(nm, spine_up) > 0.52f && c_weft > 0.55f);
      const bool side_outseam = (std::fabs(nm.x) > 0.84f && c_warp > 0.62f);
      const bool open_placket = (!lp.is_lower && has_open_front && (is_boundary[a] || is_boundary[b]) &&
                                 pm.z > 0.02f * h_scale && rel_ym > 0.08f && rel_ym < 0.90f && c_warp > 0.55f);
      if (armhole_scye || shoulder_seam || side_outseam || open_placket) {
        is_seam_edge = true;
        is_placket_seam = open_placket;
        comp_s *= lp.prof.seam_stiffness_scale;
        // Subtle felled-seam thread tension puckering along side outseams & armhole scyes
        if (side_outseam || armhole_scye) rest_l *= 0.992f;
        ++rep.seam_edges;
      }

      // Elastic Ribbing Contraction ONLY on forearm/wrist cuffs (`ja == 10u / 11u`) & knit waistbands —
      // NEVER cinch open woven upper-arm short sleeves (`8u/9u`, e.g. Hannah's white cotton scrub sleeves!)
      const bool near_cuff_l = (is_arm_v[a] && is_arm_v[b] && ja == 10u && jb == 10u &&
                                s_arm_min_l < 1e8f && (dot3(pm, joint_warp_axes[10u]) - s_arm_min_l) < 0.036f * h_scale);
      const bool near_cuff_r = (is_arm_v[a] && is_arm_v[b] && ja == 11u && jb == 11u &&
                                s_arm_min_r < 1e8f && (dot3(pm, joint_warp_axes[11u]) - s_arm_min_r) < 0.036f * h_scale);
      const bool near_knit_hem = (!lp.is_lower && !is_arm_v[a] && !is_arm_v[b] && !has_open_front &&
                                  opt.outfit != CharacterOutfitPreset::HannahWhiteSwimsuit &&
                                  opt.outfit != CharacterOutfitPreset::HannahNavySwimsuit &&
                                  (is_knit_mat || lp.prof.cuff_rib_scale <= 0.89f) &&
                                  (dot3(pm, spine_up) - s_shell_min) < 0.042f * h_scale);
      if ((near_cuff_l || near_cuff_r || near_knit_hem) && c_weft > 0.52f) {
        rest_l *= lp.prof.cuff_rib_scale;
        ++rep.ribbing_edges;
      }

      // Closed-Front Button Tension Bands ONLY on woven button-down shirts (NEVER on crewneck knits,
      // waffle thermals, swimsuits, or pullover medical V-neck scrubs which have zero front buttons!)
      const bool is_button_front_shirt =
          !is_knit_mat &&
          (lp.prof.weave_class == FabricWeaveClass::LightCottonScrub) &&
          opt.outfit != CharacterOutfitPreset::HannahSurgeonScrubsVest &&
          opt.outfit != CharacterOutfitPreset::HannahWhiteSwimsuit &&
          opt.outfit != CharacterOutfitPreset::HannahNavySwimsuit &&
          opt.outfit != CharacterOutfitPreset::KatjaTraumaScrubs &&
          opt.outfit != CharacterOutfitPreset::MeiLinUndergroundScrubs &&
          opt.outfit != CharacterOutfitPreset::LukasCouncilCoat;
      if (is_button_front_shirt && !lp.is_lower && !has_open_front && !is_arm_v[a] && !is_arm_v[b] &&
          pm.z > 0.035f * h_scale && std::fabs(pm.x) < 0.085f * h_scale && c_weft > 0.60f &&
          rel_ym > 0.16f && rel_ym < 0.78f) {
        const float btn_wave = std::fabs(std::sin(rel_ym * 4.0f * kPi));
        if (btn_wave < 0.24f) {
          rest_l *= 0.984f;
        }
      }
    }

    // Restore un-shortened cloth warp length inside concave bent elbow/knee crooks so XPBD physically
    // buckles compressed inner-crook sleeves & trousers into realistic asymmetric compression creases!
    if (opt.post_pose_live_mode && (is_joint_flex_zone[a] || is_joint_flex_zone[b]) && c_warp > 0.45f) {
      const float conc_ab = std::max(eval_flex_concave(a, ja, n_init[a]), eval_flex_concave(b, jb, n_init[b]));
      if (conc_ab > 0.02f) {
        rest_l *= (1.0f + 0.085f * conc_ab * w2);
      }
    }

    // In compression (bent elbows/knees/boot stacks), cloth buckles out-of-plane easily (`3.2x` softer!)
    const float comp_c = comp_s * 3.2f;
    edges.push_back({a, b, rest_l, comp_s, comp_c});

    if (adj.count == 2u) {
      const float th0 = compute_dihedral_angle(p_init[a], p_init[b], p_init[adj.c], p_init[adj.d]);
      // Softly relax high-frequency polygonal faceting in the rest dihedral while retaining cylindrical wrap
      const float th_rest = th0 * 0.94f;
      float b_comp = lp.prof.compliance_bend;
      if (is_placket_seam) b_comp *= 0.30f;
      else if (is_seam_edge) b_comp *= 0.45f;
      hinges.push_back({a, b, adj.c, adj.d, th_rest, b_comp, is_seam_edge});
    }
  }
  rep.total_edges += edges.size();
  rep.total_hinges += hinges.size();

  // XPBD Integration & Multi-Constraint Solver Loop
  const int substeps = std::clamp(opt.substeps, 4, 48);
  const int iters = std::clamp(opt.constraint_iters, 1, 4);
  const float dt = std::clamp(opt.dt_s, 0.004f, 0.022f);
  const float dt2 = dt * dt;
  const float inv_dt2 = 1.0f / std::max(1e-7f, dt2);
  const V3 grav_u = norm3({opt.gravity_dir[0], opt.gravity_dir[1], opt.gravity_dir[2]});
  const float max_disp_m = std::max(0.008f, opt.max_displacement_mm * 0.001f) * h_scale;
  const float sc_sep_m = std::max(0.0020f, lp.prof.thickness_m * 1.45f) * h_scale;

  for (int step = 0; step < substeps; ++step) {
    // 1. Predict under world gravity + subtle non-symmetric buckling seed inside joint flex zones
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i] || inv_m[i] <= 0.0f) continue;
      p_prev[i] = p[i];
      // Heavier fabrics (higher rho_ratio) carry stronger gravitational drape pull;
      // snug elastic knit thermal sleeves hug forearms instead of sagging below flexed elbows!
      const bool is_elastic_sleeve_i =
          (!lp.is_outer && is_arm_v[i] && has_vm &&
           mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers));
      const float g_scale = (0.62f + 0.28f * std::min(2.2f, rho_ratio)) * (is_elastic_sleeve_i ? 0.22f : 1.0f);
      v[i] = v[i] + grav_u * (opt.gravity_m_s2 * g_scale * dt);

      if (step == 0 && is_joint_flex_zone[i]) {
        const uint8_t jid = has_j ? mesh.vertex_joint_id[i] : 2u;
        const float conc_i = eval_flex_concave(i, jid, n_init[i]);
        // Deterministic multi-harmonic out-of-plane seed so compressed elbow/knee cloth buckles cleanly into 3D creases
        const float wave = 0.65f * std::sin(p_init[i].y * 74.0f + p_init[i].x * 29.0f) *
                               std::cos(p_init[i].z * 43.0f - p_init[i].y * 31.0f) +
                           0.35f * std::sin(p_init[i].y * 128.0f - p_init[i].z * 62.0f);
        p[i] = p[i] + n_init[i] * ((0.00035f + 0.00095f * conc_i) * h_scale * wave);
      }

      v[i] = v[i] * 0.76f;  // Quasi-static aerodynamic & fiber internal damping for crisp equilibrium folds
      p[i] = p[i] + v[i] * dt;
    }

    // 2. Gauss-Seidel XPBD Constraint Projection (Anisotropic Stretch + Momentum-Conserving Dihedral Bend)
    for (int it = 0; it < iters; ++it) {
      for (const auto& ec : edges) {
        const float wa = inv_m[ec.a];
        const float wb = inv_m[ec.b];
        const float wsum = wa + wb;
        if (wsum <= 0.0f) continue;
        const V3 diff = p[ec.b] - p[ec.a];
        const float d = len3(diff);
        if (d < 1e-7f) continue;
        const float C = d - ec.rest_len;
        const float alpha = ((C > 0.0f) ? ec.compliance_stretch : ec.compliance_compress) * inv_dt2;
        const float dl = -C / (wsum + alpha);
        const V3 corr = diff * (dl / d);
        p[ec.a] = p[ec.a] - corr * wa;
        p[ec.b] = p[ec.b] + corr * wb;
      }

      for (auto& hc : hinges) {
        const float wc = inv_m[hc.c];
        const float wd = inv_m[hc.d];
        const float wsum = wc + wd;
        if (wsum <= 0.0f) continue;
        const float th = compute_dihedral_angle(p[hc.a], p[hc.b], p[hc.c], p[hc.d]);
        float dth = th - hc.rest_dihedral;
        if (dth > kPi) dth -= 2.0f * kPi;
        if (dth < -kPi) dth += 2.0f * kPi;
        if (std::fabs(dth) < 1e-4f) continue;

        // Dihedral Crease Plasticity: bends exceeding elastic yield permanently emboss denim/leather/linen!
        if (opt.enable_crease_plasticity && it == iters - 1 && lp.prof.crease_plasticity_01 > 0.02f &&
            std::fabs(dth) > lp.prof.plastic_yield_rad) {
          const float sgn = (dth >= 0.0f) ? 1.0f : -1.0f;
          const float excess = std::fabs(dth) - lp.prof.plastic_yield_rad;
          hc.rest_dihedral = std::clamp(hc.rest_dihedral + sgn * excess * lp.prof.crease_plasticity_01 * 0.14f,
                                        -1.45f, 1.45f);
          if (step == substeps - 1) ++rep.plastic_creases_formed;
        }

        const V3 n1 = norm3(cross3(p[hc.b] - p[hc.a], p[hc.c] - p[hc.a]));
        const V3 n2 = norm3(cross3(p[hc.d] - p[hc.a], p[hc.b] - p[hc.a]));
        const float edge_l = std::max(0.002f, len3(p[hc.b] - p[hc.a]));
        const float mag = std::clamp(-dth * 0.13f * edge_l / (wsum + hc.bend_compliance * inv_dt2),
                                     -0.0042f, 0.0042f);
        const V3 dc = n1 * (mag * wc);
        const V3 dd = n2 * (mag * wd);
        p[hc.c] = p[hc.c] + dc;
        p[hc.d] = p[hc.d] + dd;
        // Momentum-conserving equal-opposite reaction distributed onto shared hinge edge (a, b)
        const V3 react = (dc + dd) * -0.5f;
        const float wa = inv_m[hc.a];
        const float wb = inv_m[hc.b];
        const float wab = wa + wb;
        if (wab > 1e-7f) {
          p[hc.a] = p[hc.a] + react * (wa / wab);
          p[hc.b] = p[hc.b] + react * (wb / wab);
        }
      }
    }

    // 3. Tailoring Pin Tether + Belt/Strap Compression + Boot-Top Stacking + Multi-Layer Contact + Caps!
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i]) continue;
      if (inv_m[i] <= 0.0f) {
        p[i] = p_init[i];
        continue;
      }

      float extra_pin = 0.0f;
      if (opt.enable_belt_strap_compression) {
        if (belts.apply_to_vertex(p[i], n_init[i], h_scale, lp.is_lower, extra_pin)) {
          if (step == substeps - 1) ++rep.belt_compressions_applied;
        }
      }

      if (lp.is_lower && opt.enable_boot_top_stacking) {
        const uint8_t jid = has_j ? mesh.vertex_joint_id[i] : 16u;
        if (boots.apply_trouser_stacking(p[i], jid, h_scale)) {
          if (step == substeps - 1) ++rep.boot_stacks_resolved;
        }
      }

      // Soft tailoring tether (strong on shoulders/waistband/cinched belts; near-zero on free hanging coat skirts!)
      const float eff_pin = std::max(pin_tether[i], extra_pin);
      if (eff_pin > 1e-4f) {
        p[i] = p[i] - (p[i] - p_init[i]) * (eff_pin * 0.24f);
      }

      // Exact closest-point-on-triangle unilateral barrier + Coulomb friction against Skin + Inner Garments!
      float pen_m = 0.0f;
      if (collider.resolve_vertex_contact(
              p[i], p_prev[i], n_init[i], lp.min_substrate_clearance_m, lp.prof.friction_mu, pen_m)) {
        ++rep.substrate_contacts_resolved;
      }

      // Hard stability displacement cap (guarantees zero explosions even in extreme poses!)
      const V3 d_cap = p[i] - p_init[i];
      const float dl = len3(d_cap);
      if (dl > max_disp_m) {
        p[i] = p_init[i] + d_cap * (max_disp_m / dl);
      }
    }

    // 4. 3D Spatial-Hash Cloth Self-Collision (every 2 substeps)
    if (opt.enable_self_collision && (step & 1) == 1) {
      rep.self_collisions_resolved += resolve_cloth_self_collision(
          p, p_init, inv_m, part.vert_is_shell, edge_lookup, sc_sep_m, std::max(0.0075f * h_scale, sc_sep_m * 2.5f));
      // Re-project substrate barrier right after self-collision so cloth never gets pushed inside skin/inner layer!
      for (size_t i = 0u; i < nv; ++i) {
        if (!part.vert_is_shell[i] || inv_m[i] <= 0.0f) continue;
        float pen_m = 0.0f;
        (void)collider.resolve_vertex_contact(
            p[i], p_prev[i], n_init[i], lp.min_substrate_clearance_m, 0.0f, pen_m);
      }
    }

    // 5. Velocity update + finiteness guard
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i] || inv_m[i] <= 0.0f) continue;
      if (std::isfinite(p[i].x) && std::isfinite(p[i].y) && std::isfinite(p[i].z)) {
        v[i] = (p[i] - p_prev[i]) * (1.0f / dt);
      } else {
        p[i] = p_init[i];
        v[i] = {0.0f, 0.0f, 0.0f};
        ++rep.non_finite_verts;
      }
    }
  }

  // Write solved shell vertex positions + measure post-solve displacement & residual interlayer penetration
  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i]) continue;
    mesh.positions[i * 3u] = p[i].x;
    mesh.positions[i * 3u + 1u] = p[i].y;
    mesh.positions[i * 3u + 2u] = p[i].z;
    const float dm = len3(p[i] - p_init[i]);
    sum_disp_m += static_cast<double>(dm);
    ++cnt_disp;
    rep.max_displacement_mm = std::max(rep.max_displacement_mm, dm * 1000.0f);
    const float res_pen = collider.measure_penetration_m(p[i], n_init[i], lp.min_substrate_clearance_m * 0.65f);
    rep.max_interlayer_penetration_after_mm = std::max(rep.max_interlayer_penetration_after_mm, res_pen * 1000.0f);
  }

  // Transfer smooth shell displacement onto bound trims (hem flanges, lapels, cuffs, pockets, buttons, waistbands!)
  if (!trim_binds.empty()) {
    // Accumulate coherent rigid offset for small rigid trim components (buttons, clasps, pockets)
    std::vector<V3> comp_disp(part.comps.size(), {0.0f, 0.0f, 0.0f});
    std::vector<float> comp_wsum(part.comps.size(), 0.0f);
    for (const auto& tb : trim_binds) {
      const uint32_t cid = part.vert_comp_idx[tb.vert_idx];
      if (part.comps[cid].is_rigid_trim) {
        comp_disp[cid] = comp_disp[cid] + (p[tb.shell_idx] - p_init[tb.shell_idx]) * tb.weight;
        comp_wsum[cid] += tb.weight;
      }
    }
    for (size_t c = 0u; c < part.comps.size(); ++c) {
      if (part.comps[c].is_rigid_trim && comp_wsum[c] > 1e-5f) {
        comp_disp[c] = comp_disp[c] * (1.0f / comp_wsum[c]);
      }
    }
    // Apply rigid offset to rigid components, vertex-level offset to flexible trims (flanges/lapels/waistbands/cuffs!)
    std::vector<uint8_t> rigid_applied(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      if (part.vert_is_shell[i]) continue;
      const uint32_t cid = part.vert_comp_idx[i];
      if (part.comps[cid].is_rigid_trim && comp_wsum[cid] > 1e-5f) {
        mesh.positions[i * 3u] += comp_disp[cid].x;
        mesh.positions[i * 3u + 1u] += comp_disp[cid].y;
        mesh.positions[i * 3u + 2u] += comp_disp[cid].z;
        rigid_applied[i] = 1u;
      }
    }
    for (const auto& tb : trim_binds) {
      if (rigid_applied[tb.vert_idx]) continue;
      const V3 d = (p[tb.shell_idx] - p_init[tb.shell_idx]) * tb.weight;
      mesh.positions[tb.vert_idx * 3u] += d.x;
      mesh.positions[tb.vert_idx * 3u + 1u] += d.y;
      mesh.positions[tb.vert_idx * 3u + 2u] += d.z;
    }
  }

  // Recompute smooth area-weighted normals & physically baked concave fold cavity AO!
  recompute_shell_normals(mesh, part.vert_is_shell);
  if (opt.update_crease_ao) {
    if (mesh.vertex_ao.size() != nv) mesh.vertex_ao.assign(nv, 224u);
    std::vector<float> crease_occ(nv, 0.0f);
    for (const auto& hc : hinges) {
      const float th_now = compute_dihedral_angle(p[hc.a], p[hc.b], p[hc.c], p[hc.d]);
      float dth = th_now - hc.rest_dihedral;
      if (dth > kPi) dth -= 2.0f * kPi;
      if (dth < -kPi) dth += 2.0f * kPi;
      if (dth < -0.045f) {
        const float occ = clamp01((-dth - 0.045f) * 0.90f);
        crease_occ[hc.a] = std::max(crease_occ[hc.a], occ);
        crease_occ[hc.b] = std::max(crease_occ[hc.b], occ);
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (part.vert_is_shell[i] && crease_occ[i] > 0.01f) {
        const float ao0 = static_cast<float>(mesh.vertex_ao[i]) / 255.0f;
        const float ao1 = ao0 * (1.0f - 0.42f * crease_occ[i]);
        mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao1 * 255.0f), 76L, 250L));
      }
    }
  }
}

}  // namespace

ClothXpbdReport simulate_outfit_cloth_xpbd(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const ClothXpbdOptions& opt) {
  ClothXpbdReport rep{};
  if (!opt.enable_xpbd_draping) return rep;

  ProceduralBoneMesh* base_layer = nullptr;
  ProceduralBoneMesh* lower_layer = nullptr;
  ProceduralBoneMesh* outer_layer = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == "Clothing_BaseLayer" && !p.positions.empty()) base_layer = &p;
    else if (p.name == "Clothing_LowerLayer" && !p.positions.empty()) lower_layer = &p;
    else if (p.name == "Clothing_OuterLayer" && !p.positions.empty()) outer_layer = &p;
  }
  if (!base_layer && !lower_layer && !outer_layer) return rep;

  const float h_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.78, 1.30));

  // Optional watertight 1-level Loop-smoothed 4x subdivision strictly on open cloth shell components!
  if (opt.subdivide_cloth_4x) {
    size_t sub_tris = 0u;
    if (base_layer) sub_tris += subdivide_cloth_shell_4x(*base_layer, h_scale);
    if (lower_layer) sub_tris += subdivide_cloth_shell_4x(*lower_layer, h_scale);
    if (outer_layer) sub_tris += subdivide_cloth_shell_4x(*outer_layer, h_scale);
    rep.subdivided = (sub_tris > 0u);
  }

  // Build hierarchical 3D triangle contact grid seeded with LIVE POSED skin!
  ClothContactGrid collider;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentTorso" || p.name == "Skin_IntegumentLimbs" ||
        p.name == "Skin_Hands" || p.name == "Skin_Feet") {
      collider.append_mesh(p, 0u);
    }
  }
  if (collider.tris.empty()) return rep;
  collider.finalize_grid(0.032f * h_scale, 0.020f * h_scale);

  // Extract live waist belts / chest straps & live Left/Right boot top collars!
  BeltStrapField belts;
  if (opt.enable_belt_strap_compression) belts.extract_from_skeleton(skel, h_scale);
  BootCollarSpec boots;
  if (opt.enable_boot_top_stacking) boots.extract_from_skeleton(skel, h_scale);

  const std::array<V3, 20> joint_warp_axes = compute_live_joint_warp_axes(skel);

  // Auto-detect TUCKED vs UNTUCKED waist layering (`BaseLayer` vs `LowerLayer`) from live radial order!
  // Untucked surgical scrubs (Hannah, Katja, MeiLin) & Anna's apron drape OUTSIDE trousers!
  bool base_over_lower = false;
  if (base_layer && lower_layer) {
    const float waist_y = belts.has_waist_belt ? belts.belt_center.y : (0.985f * h_scale);
    const float r_base = measure_waist_mean_radius(*base_layer, waist_y, h_scale);
    const float r_low = measure_waist_mean_radius(*lower_layer, waist_y, h_scale);
    if (r_base > 0.0f && r_low > 0.0f && r_base > r_low + 0.0012f * h_scale) {
      base_over_lower = true;
    }
  }

  double sum_disp_m = 0.0;
  size_t cnt_disp = 0u;

  auto run_layer = [&](ProceduralBoneMesh* m, bool is_lower, bool is_outer, float clearance_m, uint8_t layer_tag) {
    if (!m) return;
    LayerSimParams lp{};
    lp.is_lower = is_lower;
    lp.is_outer = is_outer;
    lp.min_substrate_clearance_m = clearance_m * h_scale;
    lp.prof = evaluate_fabric_physics_profile(m->material, opt.outfit, is_lower);

    simulate_single_garment_layer(
        *m, collider, belts, boots, joint_warp_axes, lp, opt, h_scale, rep, sum_disp_m, cnt_disp);

    // Append finalized inner layer into the hierarchical collider so outer layers NEVER interpenetrate it!
    if (!is_outer) {
      collider.append_mesh(*m, layer_tag);
      collider.finalize_grid(0.032f * h_scale, 0.020f * h_scale);
    }
  };

  if (base_over_lower) {
    run_layer(lower_layer, true, false, 0.0032f, 2u);
    run_layer(base_layer, false, false, 0.0032f, 1u);
  } else {
    run_layer(base_layer, false, false, 0.0028f, 1u);
    run_layer(lower_layer, true, false, 0.0034f, 2u);
  }
  run_layer(outer_layer, false, true, 0.0040f, 3u);

  rep.executed = (rep.layers_simulated > 0u);
  if (cnt_disp > 0u) {
    rep.mean_displacement_mm = static_cast<float>((sum_disp_m / static_cast<double>(cnt_disp)) * 1000.0);
  }
  return rep;
}

}  // namespace bs::anatomy
