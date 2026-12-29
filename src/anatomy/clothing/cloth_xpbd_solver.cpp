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
  float warp_weight = 0.0f;
  float bias_weight = 0.0f;
  bool is_seam_pucker = false;
};

struct ClothHingeConstraint {
  uint32_t a = 0u;
  uint32_t b = 0u;
  uint32_t c = 0u;
  uint32_t d = 0u;
  float rest_dihedral = 0.0f;
  float bend_compliance = 0.01f;
  bool is_interfaced_seam = false;
  bool is_fold_flex_zone = false;
};

struct LayerSimParams {
  bool is_lower = false;
  bool is_outer = false;
  float min_substrate_clearance_m = 0.0028f;
  std::array<float, 4> layer_lofts{0.0f, 0.0f, 0.0f, 0.0f};
  FabricPhysicsProfile prof{};
};

/// Computes orthotropic anisotropic dihedral bending compliance along edge warp/weft grain:
/// woven wool & denim resist warp-grain bending strongly while Lycra/knit bend isotropically & softly.
inline float anisotropic_bending_compliance(
    const FabricPhysicsProfile& prof,
    float c_warp,
    float c_weft,
    float bias_w) noexcept {
  const float w2 = c_warp * c_warp;
  const float f2 = c_weft * c_weft;
  const float base_bend = clamp01(1.0f - bias_w) * (w2 * prof.compliance_warp_bend + f2 * prof.compliance_weft_bend) +
                          bias_w * (0.55f * (prof.compliance_warp_bend + prof.compliance_weft_bend));
  // Ensure fallback to compliance_bend if callers construct custom profiles with default equality
  if (std::fabs(base_bend) < 1e-9f) return prof.compliance_bend;
  return 0.55f * prof.compliance_bend + 0.45f * base_bend;
}

/// Curvature- & strain-guided anisotropic fairing that damps numerical mesh spikes while strictly
/// preserving genuine physical fold valleys, elbow creases, waist gathers, and knee honeycombs!
void apply_curvature_guided_fairing(
    ProceduralBoneMesh& mesh,
    const std::vector<uint8_t>& vert_is_shell,
    const std::vector<uint8_t>& v_region,
    const std::vector<float>& inv_m,
    const std::vector<V3>& p_init,
    const std::vector<V3>& n_init,
    const ClothContactGrid& collider,
    const LayerSimParams& lp,
    float max_disp_m,
    float h_scale,
    ClothXpbdReport& rep) {
  const size_t nv = mesh.positions.size() / 3u;
  const size_t nt = mesh.indices.size() / 3u;
  if (nv < 16u || nt < 16u) return;

  std::vector<V3> p_now(nv);
  for (size_t i = 0u; i < nv; ++i) {
    p_now[i] = {mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
  }

  // Build 1-ring manifold adjacency + shell edge adjacency for origami crumple & normal-inversion detection!
  std::vector<std::vector<uint32_t>> adj(nv);
  std::vector<uint8_t> v_deg(nv, 0u);
  struct ShellEdgePair {
    uint32_t t0 = 0xFFFFFFFFu;
    uint32_t t1 = 0xFFFFFFFFu;
    uint32_t u = 0u;
    uint32_t v = 0u;
    uint8_t cnt = 0u;
  };
  std::unordered_map<uint64_t, ShellEdgePair> sedges;
  sedges.reserve(nt * 2u);
  std::vector<std::array<uint32_t, 3>> shell_tris;
  shell_tris.reserve(nt);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u];
    const uint32_t i1 = mesh.indices[t * 3u + 1u];
    const uint32_t i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    if (!vert_is_shell[i0] || !vert_is_shell[i1] || !vert_is_shell[i2]) continue;
    const uint32_t st_idx = static_cast<uint32_t>(shell_tris.size());
    shell_tris.push_back({i0, i1, i2});
    adj[i0].push_back(i1); adj[i0].push_back(i2);
    adj[i1].push_back(i0); adj[i1].push_back(i2);
    adj[i2].push_back(i0); adj[i2].push_back(i1);
    ++v_deg[i0]; ++v_deg[i1]; ++v_deg[i2];
    const uint32_t tri_v[3] = {i0, i1, i2};
    for (int e = 0; e < 3; ++e) {
      const uint32_t a = tri_v[e], b = tri_v[(e + 1) % 3];
      const uint64_t ek = (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
      auto& sp = sedges[ek];
      if (sp.cnt == 0u) { sp.t0 = st_idx; sp.u = a; sp.v = b; sp.cnt = 1u; }
      else if (sp.cnt == 1u) { sp.t1 = st_idx; sp.cnt = 2u; }
      else { sp.cnt = 3u; }
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (adj[i].empty()) continue;
    std::sort(adj[i].begin(), adj[i].end());
    adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
  }
  std::vector<std::vector<uint32_t>> bnd_adj(nv);
  std::vector<uint8_t> is_bnd_shell(nv, 0u);
  for (const auto& [ek, sp] : sedges) {
    (void)ek;
    if (sp.cnt == 1u) {
      is_bnd_shell[sp.u] = 1u;
      is_bnd_shell[sp.v] = 1u;
      bnd_adj[sp.u].push_back(sp.v);
      bnd_adj[sp.v].push_back(sp.u);
    }
  }

  // SOTA Multi-Pass Anti-Crumple, Spike & Normal-Inversion Guard:
  // Detects folded/inverted triangles (opposite adjacent face normals OR opposite `n_init`),
  // extreme sharp dihedral origami fins (`> 42 deg`), AND single-vertex spikes (`> 7 mm`) across
  // the entire draped cloth shell, relaxing ONLY defective patches while keeping genuine folds crisp!
  const size_t nst = shell_tris.size();
  std::vector<V3> tri_n(nst, {0.0f, 1.0f, 0.0f});
  std::vector<V3> tri_nb_n(nst, {0.0f, 0.0f, 0.0f});
  std::vector<uint8_t> tri_nb_cnt(nst, 0u);
  std::vector<V3> v_n_acc(nv, {0.0f, 0.0f, 0.0f});
  std::vector<float> max_v_dih(nv, 0.0f);
  std::vector<uint8_t> crumple_mask(nv, 0u);

  for (int cpass = 0; cpass < 14; ++cpass) {
    std::fill(v_n_acc.begin(), v_n_acc.end(), V3{0.0f, 0.0f, 0.0f});
    std::fill(tri_nb_n.begin(), tri_nb_n.end(), V3{0.0f, 0.0f, 0.0f});
    std::fill(tri_nb_cnt.begin(), tri_nb_cnt.end(), 0u);
    std::fill(max_v_dih.begin(), max_v_dih.end(), 0.0f);
    std::fill(crumple_mask.begin(), crumple_mask.end(), 0u);

    for (size_t st = 0u; st < nst; ++st) {
      const auto& tr = shell_tris[st];
      const V3 fn = cross3(p_now[tr[1]] - p_now[tr[0]], p_now[tr[2]] - p_now[tr[0]]);
      const float fl = len3(fn);
      tri_n[st] = (fl > 1e-10f) ? (fn * (1.0f / fl)) : V3{0.0f, 1.0f, 0.0f};
      v_n_acc[tr[0]] = v_n_acc[tr[0]] + fn;
      v_n_acc[tr[1]] = v_n_acc[tr[1]] + fn;
      v_n_acc[tr[2]] = v_n_acc[tr[2]] + fn;
    }
    for (const auto& [ek, sp] : sedges) {
      (void)ek;
      if (sp.cnt != 2u) continue;
      tri_nb_n[sp.t0] = tri_nb_n[sp.t0] + tri_n[sp.t1]; ++tri_nb_cnt[sp.t0];
      tri_nb_n[sp.t1] = tri_nb_n[sp.t1] + tri_n[sp.t0]; ++tri_nb_cnt[sp.t1];
      const float d = std::clamp(dot3(tri_n[sp.t0], tri_n[sp.t1]), -1.0f, 1.0f);
      const float dih = std::acos(d);
      if (dih > max_v_dih[sp.u]) max_v_dih[sp.u] = dih;
      if (dih > max_v_dih[sp.v]) max_v_dih[sp.v] = dih;
    }
    for (size_t st = 0u; st < nst; ++st) {
      if (tri_nb_cnt[st] < 2u) continue;
      const float nl = len3(tri_nb_n[st]);
      if (nl > 1e-6f && dot3(tri_n[st], tri_nb_n[st] * (1.0f / nl)) < -0.15f) {
        const auto& tr = shell_tris[st];
        crumple_mask[tr[0]] = 2u; crumple_mask[tr[1]] = 2u; crumple_mask[tr[2]] = 2u;
      }
    }

    size_t n_crumpled = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (!vert_is_shell[i] || adj[i].empty()) continue;
      const V3 vn = norm3(v_n_acc[i]);
      const bool inverted = (dot3(vn, n_init[i]) < 0.35f);
      V3 avg{};
      for (uint32_t nb : adj[i]) avg = avg + p_now[nb];
      avg = avg * (1.0f / static_cast<float>(adj[i].size()));
      const bool is_spike = (!is_bnd_shell[i] && len3(p_now[i] - avg) > 0.0065f * h_scale);
      if (crumple_mask[i] == 2u || inverted || max_v_dih[i] > 0.72f || is_spike) {
        crumple_mask[i] = 2u;
        ++n_crumpled;
      }
    }
    if (n_crumpled == 0u) break;

    for (size_t i = 0u; i < nv; ++i) {
      if (crumple_mask[i] == 2u) {
        for (uint32_t nb : adj[i]) {
          if (crumple_mask[nb] == 0u) crumple_mask[nb] = 1u;
        }
      }
    }

    auto p_next = p_now;
    const float max_step_c = 0.016f * h_scale;
    for (size_t i = 0u; i < nv; ++i) {
      if (crumple_mask[i] == 0u || adj[i].empty()) continue;
      V3 avg{};
      if (is_bnd_shell[i] && bnd_adj[i].size() == 2u) {
        avg = (p_now[bnd_adj[i][0]] + p_now[bnd_adj[i][1]]) * 0.5f;
      } else {
        for (uint32_t nb : adj[i]) avg = avg + p_now[nb];
        avg = avg * (1.0f / static_cast<float>(adj[i].size()));
      }
      const float lam = (crumple_mask[i] == 2u) ? 0.62f : 0.28f;
      V3 corr = (avg - p_now[i]) * lam;
      const float cl = len3(corr);
      if (cl > max_step_c) corr = corr * (max_step_c / cl);
      p_next[i] = p_now[i] + corr;
    }
    p_now.swap(p_next);

    // Re-project relaxed vertices smoothly outside live skin (`layer 0`) on most passes and multi-layer
    // only on pass 4/8 so final anti-crumple passes NEVER re-create binary multi-layer spike steps!
    const float half_t = 0.5f * lp.prof.thickness_m * h_scale;
    for (size_t i = 0u; i < nv; ++i) {
      if (crumple_mask[i] == 0u || inv_m[i] <= 0.0f) continue;
      float pen_m = 0.0f;
      if (cpass == 4 || cpass == 8) {
        (void)collider.resolve_multilayer_contact(
            p_now[i], p_now[i], n_init[i], lp.min_substrate_clearance_m, half_t, lp.layer_lofts,
            0.0f, 1.0f, pen_m, nullptr, v_region[i], h_scale);
      } else {
        (void)collider.resolve_vertex_contact(
            p_now[i], p_now[i], n_init[i], lp.min_substrate_clearance_m, 0.0f, pen_m, 1.0f, v_region[i], h_scale);
      }
      const V3 dc = p_now[i] - p_init[i];
      const float dcl = len3(dc);
      if (dcl > max_disp_m) p_now[i] = p_init[i] + dc * (max_disp_m / dcl);
    }
  }

  // Smooth sharp boundary chain kinks (angle > 30 deg along open neckline/armhole/hem loops!)
  for (int bpass = 0; bpass < 4; ++bpass) {
    auto p_next = p_now;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_bnd_shell[i] || inv_m[i] <= 0.0f || bnd_adj[i].size() != 2u) continue;
      const V3 e0 = norm3(p_now[i] - p_now[bnd_adj[i][0]]);
      const V3 e1 = norm3(p_now[bnd_adj[i][1]] - p_now[i]);
      if (dot3(e0, e1) < 0.86f) {
        const V3 mid = (p_now[bnd_adj[i][0]] + p_now[bnd_adj[i][1]]) * 0.5f;
        p_next[i] = p_now[i] * 0.62f + mid * 0.38f;
      }
    }
    p_now.swap(p_next);
  }

  // Measure per-vertex geometric fold coherence: physical folds show coherent curvature along
  // crease valleys/ridges with low high-frequency zigzag, whereas numerical spikes have opposite
  // Laplacian normals against neighbors and no local axial strain.
  std::vector<float> fold_protect(nv, 0.0f);
  std::vector<float> laplacian_mag(nv, 0.0f);
  std::vector<V3> laplacian_vec(nv, {0.0f, 0.0f, 0.0f});

  for (size_t i = 0u; i < nv; ++i) {
    if (!vert_is_shell[i] || v_deg[i] < 2u || adj[i].empty()) continue;
    V3 avg{};
    for (uint32_t nb : adj[i]) avg = avg + p_now[nb];
    avg = avg * (1.0f / static_cast<float>(adj[i].size()));
    laplacian_vec[i] = avg - p_now[i];
    laplacian_mag[i] = len3(laplacian_vec[i]);

    // Strain / bend energy proxy: compare current edge span to rest span (compression/buckling valley)
    float comp_sum = 0.0f;
    float stretch_sum = 0.0f;
    for (uint32_t nb : adj[i]) {
      const float l_rest = len3(p_init[nb] - p_init[i]);
      if (l_rest < 1e-6f) continue;
      const float l_now = len3(p_now[nb] - p_now[i]);
      const float ratio = l_now / l_rest;
      if (ratio < 0.985f) comp_sum += (0.985f - ratio);
      if (ratio > 1.015f) stretch_sum += (ratio - 1.015f);
    }
    const float strain_sig = smoothstep01(0.004f, 0.035f, comp_sum + 0.7f * stretch_sum);

    // Curvature coherence: physical folds concentrate Laplacian curvature along the surface normal,
    // whereas unphysical high-frequency zigzag spikes oscillate tangentially across triangles.
    const V3 n0 = n_init[i];
    const float curve_amp = laplacian_mag[i] / std::max(1e-5f, h_scale);
    const float normal_coherence =
        (laplacian_mag[i] > 1e-7f) ? (std::fabs(dot3(laplacian_vec[i], n0)) / laplacian_mag[i]) : 0.0f;
    const float fold_wave = smoothstep01(0.0022f, 0.0110f, curve_amp) * smoothstep01(0.18f, 0.65f, normal_coherence);
    const float aniso = clamp01(0.45f + 0.35f * (1.0f - lp.prof.compliance_bend * 40.0f));
    fold_protect[i] = clamp01(0.82f * aniso * std::max(fold_wave, strain_sig) + 0.55f * strain_sig);

    // Suppress unphysical spikes OR residual sharp dihedral creases (`> 42 deg`)
    if ((curve_amp > 0.0085f && strain_sig < 0.12f) || max_v_dih[i] > 0.72f) {
      fold_protect[i] = 0.05f;
    }
    if (fold_protect[i] > 0.35f) ++rep.fairing_vertices_preserved;
  }

  // Apply gentle anisotropic fairing only where fold_protect is low (kills numerical zigzags, keeps real folds!)
  const float base_lambda = 0.10f;
  for (size_t i = 0u; i < nv; ++i) {
    if (!vert_is_shell[i] || inv_m[i] <= 0.0f || v_deg[i] < 2u || adj[i].empty()) continue;
    const float keep = fold_protect[i];
    const float lambda = base_lambda * (1.0f - 0.90f * keep);
    if (lambda < 1e-4f) continue;
    // Cap fairing correction to sub-millimeter scale so overall drape silhouette stays faithful
    V3 corr = laplacian_vec[i] * lambda;
    const float cl = len3(corr);
    const float max_fair = 0.00065f * h_scale;
    if (cl > max_fair) corr = corr * (max_fair / cl);
    p_now[i] = p_now[i] + corr;
  }

  // Re-project faired vertices cleanly against live skin (`layer 0`, region-filtered!)
  for (size_t i = 0u; i < nv; ++i) {
    if (!vert_is_shell[i] || inv_m[i] <= 0.0f) continue;
    const float dm = len3(p_now[i] - p_init[i]);
    if (dm > max_disp_m) p_now[i] = p_init[i] + (p_now[i] - p_init[i]) * (max_disp_m / dm);
    float pen_m = 0.0f;
    (void)collider.resolve_vertex_contact(
        p_now[i], p_now[i], n_init[i], lp.min_substrate_clearance_m, 0.0f, pen_m, 1.0f, v_region[i], h_scale);
    const V3 d_post = p_now[i] - p_init[i];
    const float dm_post = len3(d_post);
    const float post_cap = std::min(max_disp_m * 1.12f, 0.078f);
    if (dm_post > post_cap) p_now[i] = p_init[i] + d_post * (post_cap / dm_post);
  }

  // Final strictly local single-vertex tent-spike & torn-edge clamp (guarantees zero >8 mm spikes survive!)
  for (int spass = 0; spass < 6; ++spass) {
    auto p_next = p_now;
    bool any_sp = false;
    for (size_t i = 0u; i < nv; ++i) {
      if (!vert_is_shell[i] || is_bnd_shell[i] || adj[i].size() < 4u) continue;
      V3 avg{};
      for (uint32_t nb : adj[i]) avg = avg + p_now[nb];
      avg = avg * (1.0f / static_cast<float>(adj[i].size()));
      const float spk = len3(p_now[i] - avg);
      if (spk > 0.0068f * h_scale) {
        p_next[i] = p_now[i] + (avg - p_now[i]) * 0.72f;
        any_sp = true;
      }
    }
    if (!any_sp) break;
    p_now.swap(p_next);
  }

  for (size_t i = 0u; i < nv; ++i) {
    if (!vert_is_shell[i]) continue;
    mesh.positions[i * 3u] = p_now[i].x;
    mesh.positions[i * 3u + 1u] = p_now[i].y;
    mesh.positions[i * 3u + 2u] = p_now[i].z;
  }
}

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
  std::vector<uint8_t> v_region(nv, 0u);
  std::vector<uint8_t> is_joint_flex_zone(nv, 0u);

  const float live_relax_scale = opt.post_pose_live_mode ? 0.48f : 1.0f;

  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i]) continue;
    const uint8_t jid = has_j ? mesh.vertex_joint_id[i] : 2u;
    const bool is_arm = (jid == 8u || jid == 9u || jid == 10u || jid == 11u);
    is_arm_v[i] = is_arm ? 1u : 0u;
    uint8_t reg_i = body_region_from_joint(jid);
    if (lp.is_lower && reg_i == 0u && p_init[i].y < 0.86f * h_scale) {
      reg_i = (p_init[i].x >= 0.0f) ? 3u : 4u;
    }
    v_region[i] = reg_i;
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
      const float vest_armhole_pin = (is_hannah_vest && is_boundary[i] && rel_y > 0.30f) ? 0.54f : 0.0f;
      const float skirt_free = (is_hannah_vest ? 0.42f : (lp.is_outer ? 0.015f : 0.030f)) * live_relax_scale;
      tether = std::max({sh_ridge * 0.88f, neck_ring, vest_armhole_pin, top_band * 0.56f, upper_chest, skirt_free});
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
    const float raw_bias = 4.0f * w2 * f2;
    const float bias_w = clamp01(raw_bias);

    if (bias_w >= 0.55f) ++rep.bias_edges;
    else if (w2 >= f2) ++rep.warp_edges;
    else ++rep.weft_edges;

    // Restrict pure diagonal remeshing fiber to valid triangle-diagonal quadrature (raw_bias <= 1);
    // coarse triangles have raw_bias in (1, 2] and naturally blend back to warp/weft axes.
    const float bias_remesh_excess = std::max(0.0f, raw_bias - 1.0f);
    const float w_eff = w2 * (1.0f - bias_remesh_excess);
    const float f_eff = f2 * (1.0f - bias_remesh_excess);
    const float d_eff = 2.0f * raw_bias;
    const float sum_wd = w_eff + f_eff + d_eff;
    const float mix_w = (sum_wd > 1e-6f) ? (w_eff / sum_wd) : 0.0f;
    const float mix_f = (sum_wd > 1e-6f) ? (f_eff / sum_wd) : 0.0f;
    const float mix_d = (sum_wd > 1e-6f) ? (d_eff / sum_wd) : 1.0f;
    float comp_s = mix_w * lp.prof.compliance_warp + mix_f * lp.prof.compliance_weft + mix_d * lp.prof.compliance_bias;
    float rest_l = l0;

    // Pattern Seam Interfacing, Armhole Scye, Shoulder Seam, Lateral Outseam & Front Placket!
    const V3 pm = (p_init[a] + p_init[b]) * 0.5f;
    const float rel_ym = (dot3(pm, spine_up) - s_shell_min) / std::max(0.05f, s_shell_max - s_shell_min);
    bool is_seam_edge = false;
    bool is_placket_seam = false;
    bool is_pucker_edge = false;
    bool is_rib_zone = false;
    if (opt.enable_seam_interfacing) {
      const bool armhole_scye = (is_arm_v[a] != is_arm_v[b]) || (ja != jb && (ja == 8u || ja == 9u || jb == 8u || jb == 9u));
      const bool shoulder_seam = (!lp.is_lower && rel_ym > 0.86f && dot3(nm, spine_up) > 0.52f && c_weft > 0.55f);
      const bool side_outseam = (std::fabs(nm.x) > 0.84f && c_warp > 0.62f);
      const bool open_placket = (!lp.is_lower && has_open_front && (is_boundary[a] || is_boundary[b]) &&
                                 pm.z > 0.02f * h_scale && rel_ym > 0.08f && rel_ym < 0.90f && c_warp > 0.55f);

      // Elastic Ribbing Contraction ONLY on forearm/wrist cuffs (`ja == 10u / 11u`) & knit waistbands -
      // NEVER cinch open woven upper-arm short sleeves (`8u/9u`, e.g. Hannah's white cotton scrub sleeves!)
      const bool near_cuff_l = (is_arm_v[a] && is_arm_v[b] && ja == 10u && jb == 10u &&
                                s_arm_min_l < 1e8f && (dot3(pm, joint_warp_axes[10u]) - s_arm_min_l) < 0.036f * h_scale);
      const bool near_cuff_r = (is_arm_v[a] && is_arm_v[b] && ja == 11u && jb == 11u &&
                                s_arm_min_r < 1e8f && (dot3(pm, joint_warp_axes[11u]) - s_arm_min_r) < 0.036f * h_scale);
      const bool near_knit_hem = (!lp.is_lower && !is_arm_v[a] && !is_arm_v[b] && !has_open_front &&
                                  opt.outfit != CharacterOutfitPreset::HannahWhiteSwimsuit &&
                                  opt.outfit != CharacterOutfitPreset::HannahNavySwimsuit &&
                                  opt.outfit != CharacterOutfitPreset::KiraSupSwimBarefoot &&
                                  (is_knit_mat || lp.prof.cuff_rib_scale <= 0.89f) &&
                                  (dot3(pm, spine_up) - s_shell_min) < 0.042f * h_scale);
      is_rib_zone = (near_cuff_l || near_cuff_r || near_knit_hem);

      if (armhole_scye || shoulder_seam || side_outseam || open_placket) {
        is_seam_edge = true;
        is_placket_seam = open_placket;
        comp_s *= lp.prof.seam_stiffness_scale;
        const float pucker_amp = std::clamp(lp.prof.seam_pucker_scale, 0.006f, 0.032f);
        if (side_outseam || armhole_scye || open_placket) {
          const float wave_ph = std::sin(p_init[a].y * 115.0f / std::max(0.5f, h_scale) +
                                         p_init[a].x * 83.0f / std::max(0.5f, h_scale));
          rest_l *= (1.0f - pucker_amp * (0.65f + 0.35f * wave_ph));
          is_pucker_edge = true;
        } else {
          rest_l *= (1.0f - 0.45f * pucker_amp);
        }
        ++rep.seam_edges;
      }

      // Lower hem-edge thread-tension micro-puckering (~1.2-2.0% strictly along bottom hems; NEVER shrink
      // upper necklines or sleeveless vest armholes into ruffled lettuce edges!)
      if (!is_seam_edge && !is_rib_zone && (is_boundary[a] || is_boundary[b])) {
        const float hem_y_rel = dot3(pm, spine_up) - s_shell_min;
        if (hem_y_rel < 0.065f * h_scale) {
          const float hem_pucker_w = !lp.is_lower ? 0.85f : 0.50f;
          const float pucker_amp = std::clamp(lp.prof.seam_pucker_scale, 0.005f, 0.024f) * hem_pucker_w;
          const float wave_ph = std::sin(p_init[a].x * 96.0f / std::max(0.5f, h_scale) +
                                         p_init[a].z * 72.0f / std::max(0.5f, h_scale));
          rest_l *= (1.0f - pucker_amp * (0.65f + 0.35f * wave_ph));
          is_pucker_edge = true;
        }
      }
      if (is_pucker_edge) ++rep.puckering_edges;

      if (is_rib_zone && c_weft > 0.52f) {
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
    const bool in_flex_edge = (is_joint_flex_zone[a] || is_joint_flex_zone[b]);
    if (opt.post_pose_live_mode && in_flex_edge && c_warp > 0.45f) {
      const float conc_ab = std::max(eval_flex_concave(a, ja, n_init[a]), eval_flex_concave(b, jb, n_init[b]));
      if (conc_ab > 0.02f) {
        rest_l *= (1.0f + 0.085f * conc_ab * w2);
      }
    }

    // In compression (bent elbows/knees/boot stacks), cloth buckles out-of-plane easily (`3.2x` softer!)
    // Diagonal bias loops shear-soften slightly further under axial compression (`shear_softening_01`).
    float comp_c = comp_s * 3.2f;
    if (mix_d > 0.35f && lp.prof.shear_softening_01 > 0.0f) {
      comp_c *= (1.0f + lp.prof.shear_softening_01 * mix_d);
      ++rep.compression_edges;
    }
    edges.push_back({a, b, rest_l, comp_s, comp_c, w2, bias_w, is_pucker_edge});

    if (adj.count == 2u) {
      const float th0 = compute_dihedral_angle(p_init[a], p_init[b], p_init[adj.c], p_init[adj.d]);
      // Softly relax high-frequency polygonal faceting in the rest dihedral while retaining cylindrical wrap
      const float th_rest = th0 * 0.94f;
      float b_comp = anisotropic_bending_compliance(lp.prof, c_warp, c_weft, bias_w);
      if (is_placket_seam) b_comp *= 0.30f;
      else if (is_seam_edge) b_comp *= 0.45f;
      hinges.push_back({a, b, adj.c, adj.d, th_rest, b_comp, is_seam_edge, in_flex_edge});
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
  const float cloth_half_t = 0.5f * lp.prof.thickness_m * h_scale;
  const float vel_damp = std::clamp(1.0f - lp.prof.rayleigh_damping, 0.52f, 0.92f);
  const float strain_lim_s = std::clamp(lp.prof.strain_limit_01, 0.04f, 0.32f);
  const float strain_lim_c = std::clamp(lp.prof.strain_limit_01 * 2.2f + 0.20f, 0.24f, 0.55f);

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

      v[i] = v[i] * vel_damp;  // Fabric-calibrated aerodynamic & fiber internal damping
      p[i] = p[i] + v[i] * dt;
    }

    // 2. Gauss-Seidel XPBD Constraint Projection (Orthotropic Stretch + Strain-Limited Yarn Lock + Anisotropic Dihedral Bend)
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
        float comp = (C > 0.0f) ? ec.compliance_stretch : ec.compliance_compress;

        // Yarn-lock strain-limiting clamp: prevents runaway under-relaxed tensile elongation & total collapse
        const float d_max = ec.rest_len * (1.0f + strain_lim_s) + 0.0008f * h_scale;
        const float d_min = ec.rest_len * (1.0f - strain_lim_c);
        if (d > d_max) {
          comp *= 0.05f;
        } else if (d < d_min) {
          comp *= 0.12f;
        }

        const float alpha = comp * inv_dt2;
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
                                        -0.52f, 0.52f);
          if (step == substeps - 1) ++rep.plastic_creases_formed;
        }

        const V3 n1 = norm3(cross3(p[hc.b] - p[hc.a], p[hc.c] - p[hc.a]));
        const V3 n2 = norm3(cross3(p[hc.d] - p[hc.a], p[hc.b] - p[hc.a]));
        const float edge_l = std::max(0.002f, len3(p[hc.b] - p[hc.a]));
        const float flex_comp_mod = hc.is_fold_flex_zone ? 1.12f : 1.0f;
        // Positive `+dth` restores `th -> rest_dihedral` (`sin_t = dot(n1 x n2, e)` is negative when c,d bend into +n!).
        const float mag = std::clamp(dth * 0.13f * edge_l / (wsum + hc.bend_compliance * flex_comp_mod * inv_dt2),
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

      // Multi-layer inner-to-outer thickness-offset barrier + smooth Coulomb friction
      // (`Skin -> BaseLayer -> LowerLayer -> OuterLayer`): zero skin OR inner-garment poke-through!
      float pen_m = 0.0f;
      uint8_t hit_layers = 0u;
      if (collider.resolve_multilayer_contact(
              p[i], p_prev[i], n_init[i], lp.min_substrate_clearance_m, cloth_half_t,
              lp.layer_lofts, lp.prof.friction_mu, lp.prof.static_friction_boost, pen_m, &hit_layers,
              v_region[i], h_scale)) {
        if ((hit_layers & 0x01u) != 0u) ++rep.substrate_contacts_resolved;
        if ((hit_layers & 0x0Eu) != 0u) ++rep.interlayer_rest_contacts;
      }

      // Hard stability displacement cap (guarantees zero explosions even in extreme poses!)
      const V3 d_cap = p[i] - p_init[i];
      const float dl = len3(d_cap);
      if (dl > max_disp_m) {
        p[i] = p_init[i] + d_cap * (max_disp_m / dl);
      }
    }

    // 3b. Post-contact hard yarn-lock edge-strain clamp (prevents contact ejection from tearing any edge > 1.38x!)
    for (const auto& ec : edges) {
      const float wa = inv_m[ec.a];
      const float wb = inv_m[ec.b];
      const float wsum = wa + wb;
      if (wsum <= 0.0f) continue;
      const V3 diff = p[ec.b] - p[ec.a];
      const float d = len3(diff);
      const float d_lim = ec.rest_len * 1.38f + 0.0012f * h_scale;
      if (d > d_lim) {
        const float pull = (d - d_lim) / (d * wsum);
        p[ec.a] = p[ec.a] + diff * (pull * wa);
        p[ec.b] = p[ec.b] - diff * (pull * wb);
      }
    }

    // 4. 3D Spatial-Hash Cloth Self-Collision (every 2 substeps)
    if (opt.enable_self_collision && (step & 1) == 1) {
      rep.self_collisions_resolved += resolve_cloth_self_collision(
          p, p_init, inv_m, part.vert_is_shell, edge_lookup, sc_sep_m, std::max(0.0075f * h_scale, sc_sep_m * 2.5f));
      // Re-project multi-layer substrate barrier right after self-collision so cloth never gets pushed inside skin/inner layer!
      for (size_t i = 0u; i < nv; ++i) {
        if (!part.vert_is_shell[i] || inv_m[i] <= 0.0f) continue;
        float pen_m = 0.0f;
        (void)collider.resolve_multilayer_contact(
            p[i], p_prev[i], n_init[i], lp.min_substrate_clearance_m, cloth_half_t,
            lp.layer_lofts, 0.0f, 1.0f, pen_m, nullptr, v_region[i], h_scale);
        const V3 d_sc = p[i] - p_init[i];
        const float dl_sc = len3(d_sc);
        if (dl_sc > max_disp_m) p[i] = p_init[i] + d_sc * (max_disp_m / dl_sc);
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

  // Write solved shell vertex positions
  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i]) continue;
    mesh.positions[i * 3u] = p[i].x;
    mesh.positions[i * 3u + 1u] = p[i].y;
    mesh.positions[i * 3u + 2u] = p[i].z;
  }

  // Curvature- & strain-guided anisotropic fairing: removes numerical zigzag spikes while
  // preserving physical tension folds, elbow creases, waist gathers & knee honeycombs!
  apply_curvature_guided_fairing(mesh, part.vert_is_shell, v_region, inv_m, p_init, n_init, collider, lp, max_disp_m, h_scale, rep);

  // Sync fairing positions back to `p` and measure post-solve displacement & residual multi-layer penetration
  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i]) continue;
    p[i] = {mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
    const float dm = len3(p[i] - p_init[i]);
    sum_disp_m += static_cast<double>(dm);
    ++cnt_disp;
    rep.max_displacement_mm = std::max(rep.max_displacement_mm, dm * 1000.0f);
    const float res_pen = collider.measure_multilayer_penetration_m(
        p[i], n_init[i], lp.min_substrate_clearance_m * 0.65f, cloth_half_t, lp.layer_lofts,
        v_region[i], h_scale);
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
  const float grid_cell_m = 0.032f * h_scale;
  const float grid_margin_m = 0.030f * h_scale;
  collider.finalize_grid(grid_cell_m, grid_margin_m);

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

  // Detect all-lower fabric context: e.g. Hannah's white cotton scrub trousers (`ClothLayer1Shirt`) worn
  // over her tucked olive waffle-knit torso (`ClothLayer2Trousers`). This avoids misclassifying the upper
  // waffle torso as raw denim while keeping full denim physics on every actual trousers/shorts/skirt.
  double sum_disp_m = 0.0;
  size_t cnt_disp = 0u;

  auto run_layer = [&](ProceduralBoneMesh* m, bool is_lower, bool is_outer, float clearance_m, uint8_t layer_tag) {
    if (!m) return;
    LayerSimParams lp{};
    lp.is_lower = is_lower;
    lp.is_outer = is_outer;
    lp.min_substrate_clearance_m = clearance_m * h_scale;
    lp.prof = evaluate_fabric_physics_profile(m->material, opt.outfit, is_lower, is_outer);

    // Multi-layer thickness-offset air-loft (`Skin -> Inner -> Mid -> Outer`):
    // Outerwear accounting for inner garment thickness & knit loft rests naturally ON TOP of inner layers!
    lp.layer_lofts = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!is_outer) {
      lp.layer_lofts[0] = 0.0f;
    } else {
      // Outer jacket/coat/vest clearance over live skin + inner base/lower garment + tailored air loft
      const float base_loft = (base_layer ? (lp.prof.loft_m * 1.35f + 0.0010f) : 0.0f) * h_scale;
      const float lower_loft = (lower_layer ? (lp.prof.loft_m * 0.90f) : 0.0f) * h_scale;
      if (base_over_lower) {
        // LowerLayer is physically inside BaseLayer at waist; assign strict inner->outer tags!
        lp.layer_lofts[1] = lower_loft;
        lp.layer_lofts[2] = base_loft;
      } else {
        lp.layer_lofts[1] = base_loft;
        lp.layer_lofts[2] = lower_loft;
      }
      // Extra tailored air-loft for heavy overcoats/parkas/wool jackets over knitwear
      if (lp.prof.weave_class == FabricWeaveClass::HeavyWoolCoat ||
          lp.prof.weave_class == FabricWeaveClass::DistressedLeather ||
          lp.prof.weave_class == FabricWeaveClass::CanvasApron) {
        const float outer_loft_extra = 0.0012f * h_scale;
        lp.layer_lofts[1] += outer_loft_extra;
        lp.layer_lofts[2] += outer_loft_extra;
      }
    }

    simulate_single_garment_layer(
        *m, collider, belts, boots, joint_warp_axes, lp, opt, h_scale, rep, sum_disp_m, cnt_disp);

    // Append finalized inner layer into the hierarchical collider so outer layers NEVER interpenetrate it!
    // Assign strict inner-to-outer layer indices: if base_over_lower, LowerLayer is inner(1), BaseLayer is outer(2).
    if (!is_outer) {
      const uint8_t phys_tag = base_over_lower ? (is_lower ? 1u : 2u) : layer_tag;
      collider.append_mesh(*m, phys_tag);
      collider.finalize_grid(grid_cell_m, grid_margin_m);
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
