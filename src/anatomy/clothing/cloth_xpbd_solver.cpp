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
#include "core/parallel_for.h"

#include <atomic>

namespace bs::anatomy {

using namespace cloth_xpbd_detail;

namespace {

float compute_dihedral_angle(const V3& pa, const V3& pb, const V3& pc, const V3& pd) noexcept {
  const V3 e = pb - pa;
  const float el = len3(e);
  if (el < 1e-7f) return 0.0f;
  const V3 n1 = cross3(pb - pa, pc - pa), n2 = cross3(pd - pa, pb - pa);
  const float l1 = len3(n1), l2 = len3(n2);
  if (l1 < 1e-10f || l2 < 1e-10f) return 0.0f;
  const V3 u1 = n1 * (1.0f / l1), u2 = n2 * (1.0f / l2);
  return std::atan2(dot3(cross3(u1, u2), e * (1.0f / el)), std::clamp(dot3(u1, u2), -1.0f, 1.0f));
}

void recompute_shell_normals(ProceduralBoneMesh& mesh, const std::vector<uint8_t>& vert_is_shell) {
  const size_t nv = mesh.positions.size() / 3u, nt = mesh.indices.size() / 3u;
  if (nv == 0u || nt == 0u) return;
  if (mesh.normals.size() != nv * 3u) mesh.normals.assign(nv * 3u, 0.0f);
  std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv || (!vert_is_shell[a] && !vert_is_shell[b] && !vert_is_shell[c])) continue;
    const V3 pa{mesh.positions[a * 3u], mesh.positions[a * 3u + 1u], mesh.positions[a * 3u + 2u]};
    const V3 pb{mesh.positions[b * 3u], mesh.positions[b * 3u + 1u], mesh.positions[b * 3u + 2u]};
    const V3 pc{mesh.positions[c * 3u], mesh.positions[c * 3u + 1u], mesh.positions[c * 3u + 2u]};
    const V3 fn = cross3(pb - pa, pc - pa);
    acc[a] = acc[a] + fn; acc[b] = acc[b] + fn; acc[c] = acc[c] + fn;
  }
  bs::parallel_for(0u, nv, [&](size_t i) {
    if (!vert_is_shell[i] || len2_3(acc[i]) <= 1e-12f) return;
    const V3 nn = norm3(acc[i]);
    mesh.normals[i * 3u] = nn.x; mesh.normals[i * 3u + 1u] = nn.y; mesh.normals[i * 3u + 2u] = nn.z;
  }, 512u);
}

/// Computes live world-space anatomical grain (warp) axes for each of the 20 CT rig joints from live skin!
std::array<V3, 20> compute_live_joint_warp_axes(const ProceduralSkeleton& skel) {
  std::array<V3, 20> axes{};
  for (auto& a : axes) a = {0.0f, 1.0f, 0.0f};
  std::array<V3, 20> jsum{}, jc{};
  std::array<size_t, 20> jcnt{};
  std::array<bool, 20> valid{};
  for (const auto& p : skel.parts) {
    if (p.name != "Skin_IntegumentTorso" && p.name != "Skin_IntegumentLimbs" &&
        p.name != "Skin_Hands" && p.name != "Skin_Feet") continue;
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
  for (size_t j = 0u; j < 20u; ++j) {
    if (jcnt[j] >= 4u) { jc[j] = jsum[j] * (1.0f / static_cast<float>(jcnt[j])); valid[j] = true; }
  }
  auto set_axis = [&](size_t dst, size_t hi, size_t lo) {
    if (valid[hi] && valid[lo] && len3(jc[hi] - jc[lo]) > 0.04f) axes[dst] = norm3(jc[hi] - jc[lo]);
  };
  const size_t tor_hi = valid[3] ? 3u : (valid[2] ? 2u : 1u), tor_lo = valid[0] ? 0u : 1u;
  if (tor_hi != tor_lo) {
    for (size_t j : {0u, 1u, 2u, 3u, 4u, 6u, 7u}) set_axis(j, tor_hi, tor_lo);
  }
  set_axis(8u, 8u, 10u); set_axis(9u, 9u, 11u); set_axis(10u, 8u, 10u); set_axis(11u, 9u, 11u);
  if (valid[12]) set_axis(10u, 10u, 12u);
  if (valid[13]) set_axis(11u, 11u, 13u);
  set_axis(14u, 14u, 16u); set_axis(15u, 15u, 17u); set_axis(16u, 16u, 18u); set_axis(17u, 17u, 19u);
  return axes;
}

/// Estimates mean waist radial distance of a garment layer (`y` in `[0.92..1.05]*h_scale`) to auto-detect
/// whether `Clothing_BaseLayer` is worn TUCKED inside `Clothing_LowerLayer` or UNTUCKED over it!
float measure_waist_mean_radius(const ProceduralBoneMesh& mesh, float waist_y, float h_scale) {
  const size_t nv = mesh.positions.size() / 3u;
  if (nv == 0u) return 0.0f;
  double r_sum = 0.0; size_t cnt = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    if (std::fabs(mesh.positions[i * 3u + 1u] - waist_y) > 0.055f * h_scale) continue;
    const float r = std::hypot(mesh.positions[i * 3u], mesh.positions[i * 3u + 2u]);
    if (r > 0.05f * h_scale && r < 0.34f * h_scale) { r_sum += static_cast<double>(r); ++cnt; }
  }
  return (cnt >= 16u) ? static_cast<float>(r_sum / static_cast<double>(cnt)) : 0.0f;
}

inline V3 closest_pt_tri_s(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return a;
  const V3 bp = p - b; const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return b;
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / std::max(1e-12f, d1 - d3));
  const V3 cp = p - c; const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return c;
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / std::max(1e-12f, d2 - d6));
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    return b + (c - b) * ((d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6)));
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc);
  return a + ab * (vb * inv) + ac * (vc * inv);
}

// Symmetric Baerentzen-Aanaes pseudonormal skin contact strictly for one-piece swimwear:
// eliminates triangle-order tie-breaking ejections on sharp convex anatomical ridges (e.g. breast areola).
bool resolve_swim_skin_pseudonormal(
    const ClothContactGrid& col, V3& p, const V3& p_prev, const V3& n_hint,
    float clear_m, float friction_mu, float static_ratio, float& out_pen_m, float h_scale) noexcept {
  out_pen_m = 0.0f;
  if (col.tris.empty() || col.nx <= 0 || col.ny <= 0 || col.nz <= 0) return false;
  const int ix = static_cast<int>(std::floor((p.x - col.bmin.x) * col.inv_cell));
  const int iy = static_cast<int>(std::floor((p.y - col.bmin.y) * col.inv_cell));
  const int iz = static_cast<int>(std::floor((p.z - col.bmin.z) * col.inv_cell));
  if (ix < 0 || ix >= col.nx || iy < 0 || iy >= col.ny || iz < 0 || iz >= col.nz) return false;
  const size_t ci = (static_cast<size_t>(iz) * col.ny + iy) * col.nx + ix;
  const uint32_t beg = col.cell_offsets[ci], end = col.cell_offsets[ci + 1u];
  if (beg >= end) return false;
  float best_d2 = col.query_margin * col.query_margin; V3 best_q{}, best_n{}; bool found = false;
  for (uint32_t k = beg; k < end; ++k) {
    const auto& tr = col.tris[col.cell_tris[k]];
    if (tr.layer != 0u || tr.region == 1u || tr.region == 2u || dot3(n_hint, tr.n) < 0.08f) continue;
    if (len2_3(p - tr.ctr) > 2.05f * (best_d2 + tr.aabb_r2)) continue;
    const V3 q = closest_pt_tri_s(p, tr.a, tr.b, tr.c); const float d2 = len2_3(p - q);
    if (d2 < best_d2) { best_d2 = d2; best_q = q; best_n = tr.n; found = true; }
  }
  if (!found) return false;
  const float tie_r = std::sqrt(best_d2) + 0.00035f * h_scale, tie_d2 = tie_r * tie_r;
  V3 pseudo_n{};
  for (uint32_t k = beg; k < end; ++k) {
    const auto& tr = col.tris[col.cell_tris[k]];
    if (tr.layer != 0u || tr.region == 1u || tr.region == 2u || dot3(n_hint, tr.n) < 0.08f) continue;
    if (len2_3(p - tr.ctr) > 2.05f * (tie_d2 + tr.aabb_r2)) continue;
    if (len2_3(p - closest_pt_tri_s(p, tr.a, tr.b, tr.c)) <= tie_d2) pseudo_n = pseudo_n + tr.n;
  }
  const V3 n_eff = (len2_3(pseudo_n) > 1e-8f) ? norm3(pseudo_n) : best_n;
  const float signed_h = dot3(p - best_q, n_eff);
  if (signed_h >= clear_m || (signed_h > 0.0f && best_d2 >= clear_m * clear_m)) return false;
  const float pen = clear_m - signed_h;
  if (pen > col.query_margin * 1.25f) return false;
  out_pen_m = pen;
  const float push = std::min(pen, 0.0095f);
  const V3 push_dir = norm3(n_eff * 0.72f + n_hint * 0.28f);
  p = p + push_dir * push;
  if (friction_mu > 0.0f) {
    const V3 step = p - p_prev, step_tan = step - push_dir * dot3(step, push_dir);
    const float tl = len3(step_tan);
    if (tl > 1e-7f) {
      const float st = friction_mu * std::clamp(static_ratio, 1.0f, 2.0f) * push;
      const float damp = (tl <= st) ? 0.88f : std::min(0.78f, std::min(friction_mu * push * 1.25f, (tl - st) * 0.55f + st * 0.25f) / tl);
      p = p - step_tan * damp;
    }
  }
  return true;
}

struct TrimAttachment { uint32_t vert_idx = 0u, shell_idx = 0u; float weight = 0.0f; };

struct ClothEdgeConstraint {
  uint32_t a = 0u, b = 0u;
  float rest_len = 0.0f, compliance_stretch = 2.0e-6f, compliance_compress = 6.0e-6f;
  float warp_weight = 0.0f, bias_weight = 0.0f;
  bool is_seam_pucker = false;
};

struct ClothHingeConstraint {
  uint32_t a = 0u, b = 0u, c = 0u, d = 0u;
  float rest_dihedral = 0.0f, bend_compliance = 0.01f;
  bool is_interfaced_seam = false, is_fold_flex_zone = false;
};

struct LayerSimParams {
  bool is_lower = false, is_outer = false;
  float min_substrate_clearance_m = 0.0028f;
  std::array<float, 4> layer_lofts{0.0f, 0.0f, 0.0f, 0.0f};
  FabricPhysicsProfile prof{};
};

/// Computes orthotropic anisotropic dihedral bending compliance along edge warp/weft grain.
inline float anisotropic_bending_compliance(
    const FabricPhysicsProfile& prof, float c_warp, float c_weft, float bias_w) noexcept {
  const float w2 = c_warp * c_warp, f2 = c_weft * c_weft;
  const float base_bend = clamp01(1.0f - bias_w) * (w2 * prof.compliance_warp_bend + f2 * prof.compliance_weft_bend) +
                          bias_w * (0.55f * (prof.compliance_warp_bend + prof.compliance_weft_bend));
  return (std::fabs(base_bend) < 1e-9f) ? prof.compliance_bend : (0.55f * prof.compliance_bend + 0.45f * base_bend);
}

/// Curvature- & strain-guided anisotropic fairing that damps numerical mesh spikes while strictly
/// preserving genuine physical fold valleys, elbow creases, waist gathers, and knee honeycombs!
void apply_curvature_guided_fairing(
    ProceduralBoneMesh& mesh, const std::vector<uint8_t>& vert_is_shell, const std::vector<uint8_t>& v_region,
    const std::vector<float>& inv_m, const std::vector<V3>& p_init, const std::vector<V3>& n_init,
    const ClothContactGrid& collider, const LayerSimParams& lp, float max_disp_m, float h_scale,
    ClothXpbdReport& rep, bool is_onepiece_swim = false) {
  const size_t nv = mesh.positions.size() / 3u, nt = mesh.indices.size() / 3u;
  if (nv < 16u || nt < 16u) return;
  std::vector<V3> p_now(nv);
  for (size_t i = 0u; i < nv; ++i) p_now[i] = {mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};

  // Build 1-ring manifold adjacency + shell edge adjacency for origami crumple & normal-inversion detection!
  std::vector<std::vector<uint32_t>> adj(nv);
  std::vector<uint8_t> v_deg(nv, 0u);
  struct ShellEdgePair { uint32_t t0 = 0xFFFFFFFFu, t1 = 0xFFFFFFFFu, u = 0u, v = 0u; uint8_t cnt = 0u; };
  std::unordered_map<uint64_t, ShellEdgePair> sedges; sedges.reserve(nt * 2u);
  std::vector<std::array<uint32_t, 3>> shell_tris; shell_tris.reserve(nt);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv || !vert_is_shell[i0] || !vert_is_shell[i1] || !vert_is_shell[i2]) continue;
    const uint32_t st_idx = static_cast<uint32_t>(shell_tris.size());
    shell_tris.push_back({i0, i1, i2});
    adj[i0].insert(adj[i0].end(), {i1, i2}); adj[i1].insert(adj[i1].end(), {i0, i2}); adj[i2].insert(adj[i2].end(), {i0, i1});
    ++v_deg[i0]; ++v_deg[i1]; ++v_deg[i2];
    const uint32_t tri_v[3] = {i0, i1, i2};
    for (int e = 0; e < 3; ++e) {
      const uint32_t a = tri_v[e], b = tri_v[(e + 1) % 3];
      auto& sp = sedges[(static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b))];
      if (sp.cnt == 0u) { sp.t0 = st_idx; sp.u = a; sp.v = b; sp.cnt = 1u; }
      else if (sp.cnt == 1u) { sp.t1 = st_idx; sp.cnt = 2u; }
      else { sp.cnt = 3u; }
    }
  }
  bs::parallel_for(0u, nv, [&](size_t i) {
    if (adj[i].empty()) return;
    std::sort(adj[i].begin(), adj[i].end());
    adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
  }, 256u);
  std::vector<std::vector<uint32_t>> bnd_adj(nv);
  std::vector<uint8_t> is_bnd_shell(nv, 0u);
  for (const auto& [ek, sp] : sedges) {
    (void)ek;
    if (sp.cnt == 1u) { is_bnd_shell[sp.u] = is_bnd_shell[sp.v] = 1u; bnd_adj[sp.u].push_back(sp.v); bnd_adj[sp.v].push_back(sp.u); }
  }

  // SOTA Multi-Pass Anti-Crumple, Spike & Normal-Inversion Guard:
  const size_t nst = shell_tris.size();
  std::vector<V3> tri_n(nst, {0.0f, 1.0f, 0.0f}), tri_nb_n(nst, {0.0f, 0.0f, 0.0f}), v_n_acc(nv, {0.0f, 0.0f, 0.0f});
  std::vector<uint8_t> tri_nb_cnt(nst, 0u), crumple_mask(nv, 0u);
  std::vector<float> max_v_dih(nv, 0.0f);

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
      v_n_acc[tr[0]] = v_n_acc[tr[0]] + fn; v_n_acc[tr[1]] = v_n_acc[tr[1]] + fn; v_n_acc[tr[2]] = v_n_acc[tr[2]] + fn;
    }
    for (const auto& [ek, sp] : sedges) {
      (void)ek;
      if (sp.cnt != 2u) continue;
      tri_nb_n[sp.t0] = tri_nb_n[sp.t0] + tri_n[sp.t1]; ++tri_nb_cnt[sp.t0];
      tri_nb_n[sp.t1] = tri_nb_n[sp.t1] + tri_n[sp.t0]; ++tri_nb_cnt[sp.t1];
      const float dih = std::acos(std::clamp(dot3(tri_n[sp.t0], tri_n[sp.t1]), -1.0f, 1.0f));
      max_v_dih[sp.u] = std::max(max_v_dih[sp.u], dih); max_v_dih[sp.v] = std::max(max_v_dih[sp.v], dih);
    }
    for (size_t st = 0u; st < nst; ++st) {
      if (tri_nb_cnt[st] < 2u) continue;
      const float nl = len3(tri_nb_n[st]);
      if (nl > 1e-6f && dot3(tri_n[st], tri_nb_n[st] * (1.0f / nl)) < -0.15f) {
        const auto& tr = shell_tris[st];
        crumple_mask[tr[0]] = crumple_mask[tr[1]] = crumple_mask[tr[2]] = 2u;
      }
    }

    std::atomic<size_t> n_crumpled{0u};
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      size_t loc_c = 0u;
      for (size_t i = b; i < e; ++i) {
        if (!vert_is_shell[i] || adj[i].empty()) continue;
        const bool inverted = (dot3(norm3(v_n_acc[i]), n_init[i]) < 0.35f);
        V3 avg{}; for (uint32_t nb : adj[i]) avg = avg + p_now[nb];
        avg = avg * (1.0f / static_cast<float>(adj[i].size()));
        const bool is_spike = (!is_bnd_shell[i] && len3(p_now[i] - avg) > 0.0065f * h_scale);
        if (crumple_mask[i] == 2u || inverted || max_v_dih[i] > 0.72f || is_spike) { crumple_mask[i] = 2u; ++loc_c; }
      }
      if (loc_c > 0u) n_crumpled.fetch_add(loc_c, std::memory_order_relaxed);
    }, 256u);
    if (n_crumpled.load(std::memory_order_relaxed) == 0u) break;
    for (size_t i = 0u; i < nv; ++i) if (crumple_mask[i] == 2u) for (uint32_t nb : adj[i]) if (crumple_mask[nb] == 0u) crumple_mask[nb] = 1u;

    auto p_next = p_now;
    const float max_step_c = 0.016f * h_scale;
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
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
    }, 256u);
    p_now.swap(p_next);

    const float half_t = 0.5f * lp.prof.thickness_m * h_scale;
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (crumple_mask[i] == 0u || inv_m[i] <= 0.0f) continue;
        float pen_m = 0.0f;
        if (is_onepiece_swim) {
          (void)resolve_swim_skin_pseudonormal(collider, p_now[i], p_now[i], n_init[i], lp.min_substrate_clearance_m, 0.0f, 1.0f, pen_m, h_scale);
        } else if (cpass == 4 || cpass == 8) {
          (void)collider.resolve_multilayer_contact(p_now[i], p_now[i], n_init[i], lp.min_substrate_clearance_m, half_t, lp.layer_lofts, 0.0f, 1.0f, pen_m, nullptr, v_region[i], h_scale);
        } else {
          (void)collider.resolve_vertex_contact(p_now[i], p_now[i], n_init[i], lp.min_substrate_clearance_m, 0.0f, pen_m, 1.0f, v_region[i], h_scale);
        }
        const V3 dc = p_now[i] - p_init[i]; const float dcl = len3(dc);
        if (dcl > max_disp_m) p_now[i] = p_init[i] + dc * (max_disp_m / dcl);
      }
    }, 64u);
  }

  // Smooth sharp boundary chain kinks (angle > 30 deg along open neckline/armhole/hem loops!)
  for (int bpass = 0; bpass < 4; ++bpass) {
    auto p_next = p_now;
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (!is_bnd_shell[i] || inv_m[i] <= 0.0f || bnd_adj[i].size() != 2u) continue;
        const V3 e0 = norm3(p_now[i] - p_now[bnd_adj[i][0]]);
        const V3 e1 = norm3(p_now[bnd_adj[i][1]] - p_now[i]);
        if (dot3(e0, e1) < 0.86f) {
          const V3 mid = (p_now[bnd_adj[i][0]] + p_now[bnd_adj[i][1]]) * 0.5f;
          p_next[i] = p_now[i] * 0.62f + mid * 0.38f;
        }
      }
    }, 512u);
    p_now.swap(p_next);
  }

  // Measure per-vertex geometric fold coherence: physical folds show coherent curvature along
  // crease valleys/ridges with low high-frequency zigzag, whereas numerical spikes have opposite
  // Laplacian normals against neighbors and no local axial strain.
  std::vector<float> fold_protect(nv, 0.0f);
  std::vector<float> laplacian_mag(nv, 0.0f);
  std::vector<V3> laplacian_vec(nv, {0.0f, 0.0f, 0.0f});

  std::atomic<size_t> fairing_preserved{0u};
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    size_t loc_pres = 0u;
    for (size_t i = b; i < e; ++i) {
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
      if (fold_protect[i] > 0.35f) ++loc_pres;
    }
    if (loc_pres > 0u) fairing_preserved.fetch_add(loc_pres, std::memory_order_relaxed);
  }, 256u);
  rep.fairing_vertices_preserved += fairing_preserved.load(std::memory_order_relaxed);

  // Apply gentle anisotropic fairing only where fold_protect is low (kills numerical zigzags, keeps real folds!)
  const float base_lambda = 0.10f;
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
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
  }, 256u);

  // Re-project faired vertices cleanly against live skin (`layer 0`, region-filtered!)
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (!vert_is_shell[i] || inv_m[i] <= 0.0f) continue;
      const float dm = len3(p_now[i] - p_init[i]);
      if (dm > max_disp_m) p_now[i] = p_init[i] + (p_now[i] - p_init[i]) * (max_disp_m / dm);
      float pen_m = 0.0f;
      if (is_onepiece_swim) (void)resolve_swim_skin_pseudonormal(collider, p_now[i], p_now[i], n_init[i], lp.min_substrate_clearance_m, 0.0f, 1.0f, pen_m, h_scale);
      else (void)collider.resolve_vertex_contact(p_now[i], p_now[i], n_init[i], lp.min_substrate_clearance_m, 0.0f, pen_m, 1.0f, v_region[i], h_scale);
      const V3 d_post = p_now[i] - p_init[i]; const float dm_post = len3(d_post), post_cap = std::min(max_disp_m * 1.12f, 0.078f);
      if (dm_post > post_cap) p_now[i] = p_init[i] + d_post * (post_cap / dm_post);
    }
  }, 64u);

  // Final strictly local single-vertex tent-spike & torn-edge clamp (guarantees zero >8 mm spikes survive!)
  for (int spass = 0; spass < 6; ++spass) {
    auto p_next = p_now; std::atomic<bool> any_sp{false};
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      bool loc_sp = false;
      for (size_t i = b; i < e; ++i) {
        if (!vert_is_shell[i] || is_bnd_shell[i] || inv_m[i] <= 0.0f || adj[i].size() < 4u) continue;
        V3 avg{}; for (uint32_t nb : adj[i]) avg = avg + p_now[nb];
        avg = avg * (1.0f / static_cast<float>(adj[i].size()));
        if (len3(p_now[i] - avg) > 0.0068f * h_scale) {
          V3 cand = p_now[i] + (avg - p_now[i]) * 0.72f;
          const V3 dc = cand - p_init[i]; const float dcl = len3(dc), sp_cap = std::min(max_disp_m * 1.12f, 0.078f);
          if (dcl > sp_cap) cand = p_init[i] + dc * (sp_cap / dcl);
          p_next[i] = cand; loc_sp = true;
        }
      }
      if (loc_sp) any_sp.store(true, std::memory_order_relaxed);
    }, 256u);
    if (!any_sp.load(std::memory_order_relaxed)) break;
    p_now.swap(p_next);
  }
  for (size_t i = 0u; i < nv; ++i) if (vert_is_shell[i]) { mesh.positions[i * 3u] = p_now[i].x; mesh.positions[i * 3u + 1u] = p_now[i].y; mesh.positions[i * 3u + 2u] = p_now[i].z; }
}

void simulate_single_garment_layer(
    ProceduralBoneMesh& mesh, const ClothContactGrid& collider, const BeltStrapField& belts, const BootCollarSpec& boots,
    const std::array<V3, 20>& joint_warp_axes, const LayerSimParams& lp, const ClothXpbdOptions& opt,
    float h_scale, ClothXpbdReport& rep, double& sum_disp_m, size_t& cnt_disp) {
  const size_t nv = mesh.positions.size() / 3u, nt = mesh.indices.size() / 3u;
  if (nv < 12u || nt < 12u) return;

  MeshComponentPartition part = classify_cloth_components(mesh, h_scale);
  const V3 spine_up = joint_warp_axes[2u];  // Live torso anatomical up axis (pose-invariant in seated/bent/supine!)
  const bool has_n = (mesh.normals.size() == nv * 3u);
  const bool has_j = (mesh.vertex_joint_id.size() == nv);
  const bool has_jb = (mesh.vertex_joint_id_b.size() == nv && mesh.vertex_joint_w_a.size() == nv);
  const bool has_vm = (mesh.vertex_material.size() == nv);
  const bool is_onepiece_swim =
      (opt.outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
       opt.outfit == CharacterOutfitPreset::HannahNavySwimsuit);
  const float deep_fold_swim_w =
      (opt.post_pose_live_mode && is_onepiece_swim) ? smoothstep01(0.75f, 0.40f, spine_up.y) : 0.0f;
  std::vector<uint8_t> is_swim_trim(nv, 0u);
  if (deep_fold_swim_w > 0.01f && has_vm) {
    // Keep folded elastic binding ribbons strictly bound to their parent shell boundary during deep splits!
    const uint8_t trim_m = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
    for (size_t i = 0u; i < nv; ++i) {
      if (mesh.vertex_material[i] == trim_m) {
        is_swim_trim[i] = 1u;
        part.vert_is_shell[i] = 0u;
        part.comps[part.vert_comp_idx[i]].is_rigid_trim = false;
      }
    }
  }
  size_t shell_vert_cnt = 0u;
  for (uint8_t fl : part.vert_is_shell) if (fl) ++shell_vert_cnt;
  if (shell_vert_cnt < 24u) return;

  ++rep.layers_simulated;
  rep.total_vertices += nv;
  rep.total_triangles += nt;

  std::vector<V3> p_init(nv), n_init(nv), p(nv), p_prev(nv), v(nv, {0.0f, 0.0f, 0.0f});
  float s_shell_min = 1e9f, s_shell_max = -1e9f, y_shell_min = 1e9f, y_shell_max = -1e9f;
  float s_arm_min_l = 1e9f, s_arm_min_r = 1e9f;
  for (size_t i = 0u; i < nv; ++i) {
    p_init[i] = {mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
    n_init[i] = has_n ? norm3({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]}) : V3{0.0f, 0.0f, 1.0f};
    p[i] = p_prev[i] = p_init[i];
    if (part.vert_is_shell[i]) {
      const float sp = dot3(p_init[i], spine_up);
      s_shell_min = std::min(s_shell_min, sp); s_shell_max = std::max(s_shell_max, sp);
      y_shell_min = std::min(y_shell_min, p_init[i].y); y_shell_max = std::max(y_shell_max, p_init[i].y);
      const uint8_t jid = has_j ? mesh.vertex_joint_id[i] : 2u;
      if (jid == 8u || jid == 10u) s_arm_min_l = std::min(s_arm_min_l, dot3(p_init[i], joint_warp_axes[10u]));
      if (jid == 9u || jid == 11u) s_arm_min_r = std::min(s_arm_min_r, dot3(p_init[i], joint_warp_axes[11u]));
    }
  }

  // Bind every non-shell trim/hardware/flange/pocket/collar vertex to its closest shell vertex BEFORE XPBD!
  std::vector<TrimAttachment> trim_binds;
  {
    const float cell_h = 0.028f * h_scale, inv_h = 1.0f / cell_h;
    std::unordered_map<int64_t, std::vector<uint32_t>> shell_hash;
    shell_hash.reserve(shell_vert_cnt / 2u);
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i]) continue;
      shell_hash[grid_cell_key(static_cast<int>(std::floor(p_init[i].x * inv_h)),
                               static_cast<int>(std::floor(p_init[i].y * inv_h)),
                               static_cast<int>(std::floor(p_init[i].z * inv_h)))].push_back(static_cast<uint32_t>(i));
    }
    const float max_bind_r = 0.042f * h_scale, max_bind_r2 = max_bind_r * max_bind_r;
    for (size_t i = 0u; i < nv; ++i) {
      if (part.vert_is_shell[i]) continue;
      const int cx = static_cast<int>(std::floor(p_init[i].x * inv_h));
      const int cy = static_cast<int>(std::floor(p_init[i].y * inv_h));
      const int cz = static_cast<int>(std::floor(p_init[i].z * inv_h));
      float best_d2 = max_bind_r2; uint32_t best_s = 0u; bool found = false;
      for (int dz = -1; dz <= 1; ++dz) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        const auto it = shell_hash.find(grid_cell_key(cx + dx, cy + dy, cz + dz));
        if (it == shell_hash.end()) continue;
        for (uint32_t si : it->second) {
          const float d2 = len2_3(p_init[si] - p_init[i]);
          if (d2 < best_d2) { best_d2 = d2; best_s = si; found = true; }
        }
      }
      if (found) {
        const float w = (deep_fold_swim_w > 0.01f && is_swim_trim[i])
                            ? 1.0f
                            : std::max(0.25f, 1.0f - smoothstep01(0.012f * h_scale, max_bind_r, std::sqrt(best_d2)));
        trim_binds.push_back({static_cast<uint32_t>(i), best_s, w});
      }
    }
  }

  // Build shell topology (unique edges, boundary flags, dihedral hinges & areal vertex masses!)
  struct EdgeAdj { uint32_t c = 0u, d = 0u; uint8_t count = 0u; };
  std::unordered_map<uint64_t, EdgeAdj> edge_map; edge_map.reserve(nt * 2u);
  std::vector<float> vert_area(nv, 0.0f);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv || !part.vert_is_shell[i0] || !part.vert_is_shell[i1] || !part.vert_is_shell[i2]) continue;
    const float a3 = (0.5f / 3.0f) * len3(cross3(p_init[i1] - p_init[i0], p_init[i2] - p_init[i0]));
    vert_area[i0] += a3; vert_area[i1] += a3; vert_area[i2] += a3;
    const uint32_t tri_e[3][3] = {{i0, i1, i2}, {i1, i2, i0}, {i2, i0, i1}};
    for (int e = 0; e < 3; ++e) {
      auto& adj = edge_map[edge_key(tri_e[e][0], tri_e[e][1])];
      if (adj.count == 0u) { adj.c = tri_e[e][2]; adj.count = 1u; }
      else if (adj.count == 1u && tri_e[e][2] != adj.c) { adj.d = tri_e[e][2]; adj.count = 2u; }
    }
  }
  std::vector<uint8_t> is_boundary(nv, 0u);
  std::unordered_map<uint64_t, uint32_t> edge_lookup; edge_lookup.reserve(edge_map.size());
  for (const auto& [k, adj] : edge_map) {
    edge_lookup.emplace(k, 1u);
    if (adj.count == 1u) { is_boundary[static_cast<uint32_t>(k >> 32)] = 1u; is_boundary[static_cast<uint32_t>(k & 0xFFFFFFFFu)] = 1u; }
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

  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
  for (size_t i = b; i < e; ++i) {
    if (!part.vert_is_shell[i]) continue;
    const uint8_t jid = has_j ? mesh.vertex_joint_id[i] : 2u;
    const bool is_arm = (jid == 8u || jid == 9u || jid == 10u || jid == 11u);
    is_arm_v[i] = is_arm ? 1u : 0u;
    uint8_t reg_i = is_onepiece_swim ? 0u : body_region_from_joint(jid);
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
    } else if (is_onepiece_swim) {
      // Biaxial stretch-elastane athletic one-piece hugs torso, bust, waist, hips & glutes tightly without sag!
      const bool is_elastic_trim =
          (has_vm && mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent));
      if (deep_fold_swim_w > 0.01f) {
        tether = (is_elastic_trim || is_boundary[i]) ? 0.90f : 0.86f;
      } else if (opt.post_pose_live_mode) {
        tether = (is_elastic_trim || is_boundary[i]) ? 0.84f : 0.78f;
      } else {
        tether = (is_elastic_trim || is_boundary[i]) ? 0.96f : 0.88f;
      }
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
  }, 256u);

  // Build anisotropic orthotropic Warp / Weft / 45-deg Bias stretch edges, pattern seams, ribbing & hinges!
  std::vector<ClothEdgeConstraint> edges;
  std::vector<ClothHingeConstraint> hinges;
  edges.reserve(edge_map.size());
  hinges.reserve(edge_map.size());

  const bool is_knit_mat = (lp.prof.weave_class == FabricWeaveClass::ChunkyRibbedKnit) ||
                           (has_vm && mesh.material == BoneMaterialKind::ClothLayer1Knit);

  // Phase C1.5 Live Joint Flexion Buckling Kinematics (post-pose elbow & knee compression creases!):
  struct FlexJointInfo { uint8_t j_prox = 0u, j_dist = 0u; float flex_01 = 0.0f; V3 inward_dir{0.0f, 0.0f, 1.0f}; };
  auto make_flex = [&](uint8_t jp, uint8_t jd) -> FlexJointInfo {
    const V3 ap = joint_warp_axes[jp], ad = joint_warp_axes[jd], diff = ap - ad;
    const float ang = std::acos(std::clamp(dot3(ap, ad), -1.0f, 1.0f));
    return {jp, jd, opt.post_pose_live_mode ? smoothstep01(0.24f, 1.45f, ang) : 0.0f,
            (len3(diff) > 1e-4f) ? norm3(diff) : V3{0.0f, 0.0f, 1.0f}};
  };
  const std::array<FlexJointInfo, 4> flex_joints{{make_flex(8u, 10u), make_flex(9u, 11u), make_flex(14u, 16u), make_flex(15u, 17u)}};
  auto eval_flex_concave = [&](size_t vi, uint8_t jid, const V3& n_v) -> float {
    if (!opt.post_pose_live_mode || !is_joint_flex_zone[vi]) return 0.0f;
    for (const auto& fj : flex_joints) {
      if (fj.flex_01 > 0.01f && (jid == fj.j_prox || jid == fj.j_dist))
        return fj.flex_01 * smoothstep01(0.08f, 0.72f, dot3(n_v, fj.inward_dir));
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

      const bool is_button_front_shirt = !is_knit_mat && (lp.prof.weave_class == FabricWeaveClass::LightCottonScrub) &&
          opt.outfit != CharacterOutfitPreset::HannahSurgeonScrubsVest && opt.outfit != CharacterOutfitPreset::HannahWhiteSwimsuit &&
          opt.outfit != CharacterOutfitPreset::HannahNavySwimsuit && opt.outfit != CharacterOutfitPreset::KatjaTraumaScrubs &&
          opt.outfit != CharacterOutfitPreset::MeiLinUndergroundScrubs && opt.outfit != CharacterOutfitPreset::LukasCouncilCoat;
      if (is_button_front_shirt && !lp.is_lower && !has_open_front && !is_arm_v[a] && !is_arm_v[b] &&
          pm.z > 0.035f * h_scale && std::fabs(pm.x) < 0.085f * h_scale && c_weft > 0.60f && rel_ym > 0.16f && rel_ym < 0.78f) {
        if (std::fabs(std::sin(rel_ym * 4.0f * kPi)) < 0.24f) rest_l *= 0.984f;
      }
    }
    const bool in_flex_edge = (is_joint_flex_zone[a] || is_joint_flex_zone[b]);
    if (opt.post_pose_live_mode && is_onepiece_swim) rest_l *= 0.985f;
    else if (opt.post_pose_live_mode && in_flex_edge && c_warp > 0.45f) {
      const float conc_ab = std::max(eval_flex_concave(a, ja, n_init[a]), eval_flex_concave(b, jb, n_init[b]));
      if (conc_ab > 0.02f) rest_l *= (1.0f + 0.085f * conc_ab * w2);
    }
    float comp_c = comp_s * 3.2f;
    if (mix_d > 0.35f && lp.prof.shear_softening_01 > 0.0f) { comp_c *= (1.0f + lp.prof.shear_softening_01 * mix_d); ++rep.compression_edges; }
    edges.push_back({a, b, rest_l, comp_s, comp_c, w2, bias_w, is_pucker_edge});
    if (adj.count == 2u) {
      const float th_rest = compute_dihedral_angle(p_init[a], p_init[b], p_init[adj.c], p_init[adj.d]) * 0.94f;
      float b_comp = anisotropic_bending_compliance(lp.prof, c_warp, c_weft, bias_w);
      if (is_placket_seam) b_comp *= 0.30f; else if (is_seam_edge) b_comp *= 0.45f;
      hinges.push_back({a, b, adj.c, adj.d, th_rest, b_comp, is_seam_edge, in_flex_edge});
    }
  }
  rep.total_edges += edges.size(); rep.total_hinges += hinges.size();

  const int substeps = std::clamp(opt.substeps, 4, 48), iters = std::clamp(opt.constraint_iters, 1, 4);
  const float dt = std::clamp(opt.dt_s, 0.004f, 0.022f), inv_dt2 = 1.0f / std::max(1e-7f, dt * dt);
  const V3 grav_u = norm3({opt.gravity_dir[0], opt.gravity_dir[1], opt.gravity_dir[2]});
  const float max_disp_m = std::max(0.008f, opt.max_displacement_mm * 0.001f) * h_scale;
  const float step_disp_cap = (deep_fold_swim_w > 0.01f) ? std::min(max_disp_m, 0.016f * h_scale) : max_disp_m;
  const float sc_sep_m = std::max(0.0020f, lp.prof.thickness_m * 1.45f) * h_scale, cloth_half_t = 0.5f * lp.prof.thickness_m * h_scale;
  const float vel_damp = std::clamp(1.0f - lp.prof.rayleigh_damping, 0.52f, 0.92f);
  const float strain_lim_s = std::clamp(lp.prof.strain_limit_01, 0.04f, 0.32f);
  const float strain_lim_c = std::clamp(lp.prof.strain_limit_01 * 2.2f + 0.20f, 0.24f, 0.55f);

  std::atomic<size_t> a_belt{0u}, a_boot{0u}, a_sub_c{0u}, a_int_c{0u}, a_nonfin{0u};
  for (int step = 0; step < substeps; ++step) {
    // 1. Predict under world gravity + subtle non-symmetric buckling seed inside joint flex zones
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (!part.vert_is_shell[i] || inv_m[i] <= 0.0f) continue;
        p_prev[i] = p[i];
        const bool is_elastic_sleeve_i =
            (!lp.is_outer && is_arm_v[i] && has_vm &&
             mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers));
        const float swim_g = (deep_fold_swim_w > 0.01f) ? 0.015f : 0.10f;
        const float g_scale = (0.62f + 0.28f * std::min(2.2f, rho_ratio)) *
                              (is_onepiece_swim ? swim_g : (is_elastic_sleeve_i ? 0.22f : 1.0f));
        v[i] = v[i] + grav_u * (opt.gravity_m_s2 * g_scale * dt);

        if (step == 0 && is_joint_flex_zone[i] && !is_onepiece_swim) {
          const uint8_t jid = has_j ? mesh.vertex_joint_id[i] : 2u;
          const float conc_i = eval_flex_concave(i, jid, n_init[i]);
          const float wave = 0.65f * std::sin(p_init[i].y * 74.0f + p_init[i].x * 29.0f) *
                                 std::cos(p_init[i].z * 43.0f - p_init[i].y * 31.0f) +
                             0.35f * std::sin(p_init[i].y * 128.0f - p_init[i].z * 62.0f);
          p[i] = p[i] + n_init[i] * ((0.00035f + 0.00095f * conc_i) * h_scale * wave);
        }
        v[i] = v[i] * vel_damp;
        p[i] = p[i] + v[i] * dt;
      }
    }, 256u);

    // 2. Gauss-Seidel XPBD Constraint Projection (Orthotropic Stretch + Yarn Lock + Anisotropic Dihedral Bend)
    for (int it = 0; it < iters; ++it) {
      for (const auto& ec : edges) {
        const float wa = inv_m[ec.a], wb = inv_m[ec.b], wsum = wa + wb;
        if (wsum <= 0.0f) continue;
        const V3 diff = p[ec.b] - p[ec.a]; const float d = len3(diff);
        if (d < 1e-7f) continue;
        const float C = d - ec.rest_len;
        float comp = (C > 0.0f) ? ec.compliance_stretch : ec.compliance_compress;
        if (d > ec.rest_len * (1.0f + strain_lim_s) + 0.0008f * h_scale) comp *= 0.05f;
        else if (d < ec.rest_len * (1.0f - strain_lim_c)) comp *= 0.12f;
        const V3 corr = diff * ((-C / (wsum + comp * inv_dt2)) / d);
        p[ec.a] = p[ec.a] - corr * wa; p[ec.b] = p[ec.b] + corr * wb;
      }
      for (auto& hc : hinges) {
        const float wc = inv_m[hc.c], wd = inv_m[hc.d], wsum = wc + wd;
        if (wsum <= 0.0f) continue;
        float dth = compute_dihedral_angle(p[hc.a], p[hc.b], p[hc.c], p[hc.d]) - hc.rest_dihedral;
        if (dth > kPi) dth -= 2.0f * kPi; else if (dth < -kPi) dth += 2.0f * kPi;
        if (std::fabs(dth) < 1e-4f) continue;
        if (opt.enable_crease_plasticity && it == iters - 1 && lp.prof.crease_plasticity_01 > 0.02f &&
            std::fabs(dth) > lp.prof.plastic_yield_rad) {
          const float sgn = (dth >= 0.0f) ? 1.0f : -1.0f;
          hc.rest_dihedral = std::clamp(hc.rest_dihedral + sgn * (std::fabs(dth) - lp.prof.plastic_yield_rad) *
                                            lp.prof.crease_plasticity_01 * 0.14f, -0.52f, 0.52f);
          if (step == substeps - 1) ++rep.plastic_creases_formed;
        }
        const V3 n1 = norm3(cross3(p[hc.b] - p[hc.a], p[hc.c] - p[hc.a]));
        const V3 n2 = norm3(cross3(p[hc.d] - p[hc.a], p[hc.b] - p[hc.a]));
        const float raw_el = len3(p[hc.b] - p[hc.a]);
        const float edge_l = is_onepiece_swim ? std::max(0.0003f, raw_el) : std::max(0.002f, raw_el);
        float mag = std::clamp(dth * 0.13f * edge_l / (wsum + hc.bend_compliance * (hc.is_fold_flex_zone ? 1.12f : 1.0f) * inv_dt2),
                               -0.0042f, 0.0042f);
        if (is_onepiece_swim) {
          // Guard sub-millimeter subdivided anatomical patches (e.g. breast areola rings) from Gauss-Seidel hinge blowup.
          const float stab = 0.14f * raw_el / std::max(1e-4f, std::max(wc, wd));
          mag = std::clamp(mag, -stab, stab);
        }
        const V3 dc = n1 * (mag * wc), dd = n2 * (mag * wd);
        p[hc.c] = p[hc.c] + dc; p[hc.d] = p[hc.d] + dd;
        const float wa = inv_m[hc.a], wb = inv_m[hc.b], wab = wa + wb;
        if (wab > 1e-7f) { const V3 react = (dc + dd) * -0.5f; p[hc.a] = p[hc.a] + react * (wa / wab); p[hc.b] = p[hc.b] + react * (wb / wab); }
      }
    }

    // 3. Tailoring Pin Tether + Belt/Strap Compression + Boot-Top Stacking + Multi-Layer Contact + Caps!
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      size_t lbelt = 0u, lboot = 0u, lsub = 0u, lint = 0u;
      for (size_t i = b; i < e; ++i) {
        if (!part.vert_is_shell[i]) continue;
        if (inv_m[i] <= 0.0f) { p[i] = p_init[i]; continue; }
        float extra_pin = 0.0f;
        if (opt.enable_belt_strap_compression && belts.apply_to_vertex(p[i], n_init[i], h_scale, lp.is_lower, extra_pin) && step == substeps - 1) ++lbelt;
        if (lp.is_lower && opt.enable_boot_top_stacking && boots.apply_trouser_stacking(p[i], has_j ? mesh.vertex_joint_id[i] : 16u, h_scale) && step == substeps - 1) ++lboot;
        const float eff_pin = std::max(pin_tether[i], extra_pin);
        if (eff_pin > 1e-4f) p[i] = p[i] - (p[i] - p_init[i]) * (eff_pin * 0.24f);
        float pen_m = 0.0f; uint8_t hit_layers = 0u;
        if (is_onepiece_swim) {
          if (resolve_swim_skin_pseudonormal(collider, p[i], p_prev[i], n_init[i], lp.min_substrate_clearance_m + cloth_half_t, lp.prof.friction_mu, lp.prof.static_friction_boost, pen_m, h_scale)) ++lsub;
        } else if (collider.resolve_multilayer_contact(
                p[i], p_prev[i], n_init[i], lp.min_substrate_clearance_m, cloth_half_t,
                lp.layer_lofts, lp.prof.friction_mu, lp.prof.static_friction_boost, pen_m, &hit_layers, v_region[i], h_scale)) {
          if ((hit_layers & 0x01u) != 0u) ++lsub;
          if ((hit_layers & 0x0Eu) != 0u) ++lint;
        }
        const V3 d_cap = p[i] - p_init[i]; const float dl = len3(d_cap);
        if (dl > step_disp_cap) p[i] = p_init[i] + d_cap * (step_disp_cap / dl);
      }
      if (lbelt) a_belt.fetch_add(lbelt, std::memory_order_relaxed);
      if (lboot) a_boot.fetch_add(lboot, std::memory_order_relaxed);
      if (lsub) a_sub_c.fetch_add(lsub, std::memory_order_relaxed);
      if (lint) a_int_c.fetch_add(lint, std::memory_order_relaxed);
    }, 64u);

    // 3b. Post-contact hard yarn-lock edge-strain clamp (prevents contact ejection from tearing any edge > 1.38x!)
    for (const auto& ec : edges) {
      const float wa = inv_m[ec.a], wb = inv_m[ec.b], wsum = wa + wb;
      if (wsum <= 0.0f) continue;
      const V3 diff = p[ec.b] - p[ec.a]; const float d = len3(diff), d_lim = ec.rest_len * 1.38f + 0.0012f * h_scale;
      if (d > d_lim) { const float pull = (d - d_lim) / (d * wsum); p[ec.a] = p[ec.a] + diff * (pull * wa); p[ec.b] = p[ec.b] - diff * (pull * wb); }
    }

    // 4. 3D Spatial-Hash Cloth Self-Collision (every 2 substeps; skip one-piece swimwear folded binding ribbons!)
    if (opt.enable_self_collision && !is_onepiece_swim && (step & 1) == 1) {
      rep.self_collisions_resolved += resolve_cloth_self_collision(
          p, p_init, inv_m, part.vert_is_shell, edge_lookup, sc_sep_m, std::max(0.0075f * h_scale, sc_sep_m * 2.5f));
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (!part.vert_is_shell[i] || inv_m[i] <= 0.0f) continue;
          float pen_m = 0.0f;
          (void)collider.resolve_multilayer_contact(p[i], p_prev[i], n_init[i], lp.min_substrate_clearance_m, cloth_half_t, lp.layer_lofts, 0.0f, 1.0f, pen_m, nullptr, v_region[i], h_scale);
          const V3 d_sc = p[i] - p_init[i]; const float dl_sc = len3(d_sc);
          if (dl_sc > max_disp_m) p[i] = p_init[i] + d_sc * (max_disp_m / dl_sc);
        }
      }, 64u);
    }

    // 5. Velocity update + finiteness guard
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      size_t lnf = 0u;
      for (size_t i = b; i < e; ++i) {
        if (!part.vert_is_shell[i] || inv_m[i] <= 0.0f) continue;
        if (std::isfinite(p[i].x) && std::isfinite(p[i].y) && std::isfinite(p[i].z)) v[i] = (p[i] - p_prev[i]) * (1.0f / dt);
        else { p[i] = p_init[i]; v[i] = {0.0f, 0.0f, 0.0f}; ++lnf; }
      }
      if (lnf) a_nonfin.fetch_add(lnf, std::memory_order_relaxed);
    }, 256u);
  }
  rep.belt_compressions_applied += a_belt.load(std::memory_order_relaxed);
  rep.boot_stacks_resolved += a_boot.load(std::memory_order_relaxed);
  rep.substrate_contacts_resolved += a_sub_c.load(std::memory_order_relaxed);
  rep.interlayer_rest_contacts += a_int_c.load(std::memory_order_relaxed);
  rep.non_finite_verts += a_nonfin.load(std::memory_order_relaxed);
  for (size_t i = 0u; i < nv; ++i) if (part.vert_is_shell[i]) { mesh.positions[i * 3u] = p[i].x; mesh.positions[i * 3u + 1u] = p[i].y; mesh.positions[i * 3u + 2u] = p[i].z; }
  apply_curvature_guided_fairing(mesh, part.vert_is_shell, v_region, inv_m, p_init, n_init, collider, lp, step_disp_cap, h_scale, rep, is_onepiece_swim);

  // Sync fairing positions back to `p` and measure post-solve displacement & residual multi-layer penetration
  {
    constexpr size_t kAuditBlk = 256u;
    const size_t n_blk = (nv + kAuditBlk - 1u) / kAuditBlk;
    struct AuditBlk { double sum_d = 0.0; size_t cnt = 0u; float max_d = 0.0f; float max_p = 0.0f; };
    std::vector<AuditBlk> bstats(n_blk);
    bs::parallel_for(0u, n_blk, [&](size_t bi) {
      const size_t i0 = bi * kAuditBlk, i1 = std::min(nv, i0 + kAuditBlk);
      AuditBlk ab{};
      for (size_t i = i0; i < i1; ++i) {
        if (!part.vert_is_shell[i]) continue;
        p[i] = {mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
        const float dm = len3(p[i] - p_init[i]);
        ab.sum_d += static_cast<double>(dm); ++ab.cnt; ab.max_d = std::max(ab.max_d, dm * 1000.0f);
        const float res_pen = collider.measure_multilayer_penetration_m(
            p[i], n_init[i], lp.min_substrate_clearance_m * 0.65f, cloth_half_t, lp.layer_lofts, v_region[i], h_scale);
        ab.max_p = std::max(ab.max_p, res_pen * 1000.0f);
      }
      bstats[bi] = ab;
    }, 1u);
    for (const auto& ab : bstats) {
      sum_disp_m += ab.sum_d; cnt_disp += ab.cnt;
      rep.max_displacement_mm = std::max(rep.max_displacement_mm, ab.max_d);
      rep.max_interlayer_penetration_after_mm = std::max(rep.max_interlayer_penetration_after_mm, ab.max_p);
    }
  }

  // Transfer smooth shell displacement onto bound trims (hem flanges, lapels, cuffs, pockets, buttons, waistbands!)
  if (!trim_binds.empty()) {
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
      if (part.comps[c].is_rigid_trim && comp_wsum[c] > 1e-5f) comp_disp[c] = comp_disp[c] * (1.0f / comp_wsum[c]);
    }
    std::vector<uint8_t> rigid_applied(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      if (part.vert_is_shell[i]) continue;
      const uint32_t cid = part.vert_comp_idx[i];
      if (part.comps[cid].is_rigid_trim && comp_wsum[cid] > 1e-5f) {
        mesh.positions[i * 3u] += comp_disp[cid].x; mesh.positions[i * 3u + 1u] += comp_disp[cid].y;
        mesh.positions[i * 3u + 2u] += comp_disp[cid].z; rigid_applied[i] = 1u;
      }
    }
    for (const auto& tb : trim_binds) {
      if (rigid_applied[tb.vert_idx]) continue;
      const V3 d = (p[tb.shell_idx] - p_init[tb.shell_idx]) * tb.weight;
      mesh.positions[tb.vert_idx * 3u] += d.x; mesh.positions[tb.vert_idx * 3u + 1u] += d.y;
      mesh.positions[tb.vert_idx * 3u + 2u] += d.z;
    }
  }

  // Post-trim outward skin-clearance & smooth-rim pass for tight elastic swimwear in dynamic poses:
  // guarantees zero detached gluteal/chest fins or jagged leg-cutout spikes with 0.000 mm standing drift!
  if (opt.post_pose_live_mode && lp.prof.weave_class == FabricWeaveClass::StretchLycraSwim && !lp.is_lower) {
    std::vector<uint8_t> all_verts(nv, 1u);
    recompute_shell_normals(mesh, all_verts);
    std::vector<std::vector<uint32_t>> sw_adj(nv);
    std::vector<V3> sw_p(nv), sw_n(nv);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      sw_adj[a].insert(sw_adj[a].end(), {b, c}); sw_adj[b].insert(sw_adj[b].end(), {a, c}); sw_adj[c].insert(sw_adj[c].end(), {a, b});
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (!sw_adj[i].empty()) { std::sort(sw_adj[i].begin(), sw_adj[i].end()); sw_adj[i].erase(std::unique(sw_adj[i].begin(), sw_adj[i].end()), sw_adj[i].end()); }
      sw_p[i] = {mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
      sw_n[i] = (mesh.normals.size() == nv * 3u)
                    ? norm3({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]}) : n_init[i];
    }
    for (const auto& tb : trim_binds) sw_n[tb.vert_idx] = norm3(sw_n[tb.vert_idx] * 0.25f + sw_n[tb.shell_idx] * 0.75f);
    for (int np = 0; np < 2; ++np) {
      auto nn = sw_n;
      for (size_t i = 0u; i < nv; ++i) {
        if (sw_adj[i].empty()) continue;
        V3 s = sw_n[i] * 2.0f; for (uint32_t nb : sw_adj[i]) s = s + sw_n[nb];
        nn[i] = norm3(s);
      }
      sw_n.swap(nn);
    }
    const float deep_seat_w = is_onepiece_swim ? deep_fold_swim_w : 0.0f;
    if (deep_seat_w > 0.01f && collider.nx > 0 && collider.ny > 0 && collider.nz > 0) {
      // Exact two-tier closest-point-on-triangle second-skin Lycra projection (0.000 mm no-op in upright poses!).
      // Normal-aligned Tier 1 accepts all non-arm skin (regions 0/3/4) seamlessly across the hip/glute seam
      // while rejecting opposite-facing colliding thigh triangles across the belly-thigh pinch!
      auto query_skin = [&](const V3& qp, const V3& nh, const V3& n0, int max_rad, float max_r, V3& oq, V3& on, float& od) -> bool {
        const int ix = static_cast<int>(std::floor((qp.x - collider.bmin.x) * collider.inv_cell));
        const int iy = static_cast<int>(std::floor((qp.y - collider.bmin.y) * collider.inv_cell));
        const int iz = static_cast<int>(std::floor((qp.z - collider.bmin.z) * collider.inv_cell));
        const float r2_max = max_r * max_r;
        const float fast_ok2 = (0.022f * h_scale) * (0.022f * h_scale);
        const float mid_ok2 = (0.048f * h_scale) * (0.048f * h_scale);
        float bd1 = r2_max, bd2 = std::min(r2_max, (0.032f * h_scale) * (0.032f * h_scale));
        V3 q1{}, n1{}, q2{}, n2{}; bool ok1 = false, ok2 = false;
        for (int rad = 0; rad <= max_rad; ++rad) {
          for (int dz = -rad; dz <= rad; ++dz) for (int dy = -rad; dy <= rad; ++dy) for (int dx = -rad; dx <= rad; ++dx) {
            if (rad > 0 && std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != rad) continue;
            const int cx = ix + dx, cy = iy + dy, cz = iz + dz;
            if (cx < 0 || cx >= collider.nx || cy < 0 || cy >= collider.ny || cz < 0 || cz >= collider.nz) continue;
            const size_t ci = (static_cast<size_t>(cz) * collider.ny + cy) * collider.nx + cx;
            for (uint32_t k = collider.cell_offsets[ci]; k < collider.cell_offsets[ci + 1u]; ++k) {
              const auto& tr = collider.tris[collider.cell_tris[k]];
              if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
              const float lim2 = std::max(bd1, bd2);
              if (len2_3(qp - tr.ctr) > 2.05f * (lim2 + tr.aabb_r2)) continue;
              const V3 q = closest_pt_tri_s(qp, tr.a, tr.b, tr.c);
              const float d2 = len2_3(qp - q);
              if (dot3(nh, tr.n) >= 0.16f && dot3(n0, tr.n) >= 0.10f) {
                if (d2 < bd1) { bd1 = d2; q1 = q; n1 = tr.n; ok1 = true; }
              } else if (d2 < bd2 && dot3(qp - q, tr.n) > -0.014f * h_scale) {
                bd2 = d2; q2 = q; n2 = tr.n; ok2 = true;
              }
            }
          }
          if (rad == 0 && ok1 && bd1 <= fast_ok2) break;
          if (rad == 1 && (ok1 || ok2) && std::min(bd1, bd2) <= mid_ok2) break;
        }
        if (ok1 && (!ok2 || bd1 <= (0.036f * h_scale) * (0.036f * h_scale) || bd1 <= bd2 * 2.5f)) {
          oq = q1; on = n1; od = std::sqrt(bd1); return true;
        }
        if (ok2) { oq = q2; on = n2; od = std::sqrt(bd2); return true; }
        return false;
      };
      const float seat_h = 0.0026f * h_scale, max_lift = 0.135f * h_scale, max_anchor = 0.048f * h_scale;
      auto clamp_anchor = [&](const V3& cand, size_t idx, float lim) -> V3 {
        const V3 da = cand - p_init[idx]; const float l = len3(da);
        return (l > lim) ? (p_init[idx] + da * (lim / l)) : cand;
      };
      // Unilateral any-skin overlap barrier: pushes outer swimsuit vertices strictly along skin normal (never sideways!).
      auto push_out_skin = [&](V3& qp, float req_h, float blend) {
        const int ix = static_cast<int>(std::floor((qp.x - collider.bmin.x) * collider.inv_cell));
        const int iy = static_cast<int>(std::floor((qp.y - collider.bmin.y) * collider.inv_cell));
        const int iz = static_cast<int>(std::floor((qp.z - collider.bmin.z) * collider.inv_cell));
        if (ix < 0 || ix >= collider.nx || iy < 0 || iy >= collider.ny || iz < 0 || iz >= collider.nz) return;
        const size_t ci = (static_cast<size_t>(iz) * collider.ny + iy) * collider.nx + ix;
        float bd2 = (0.009f * h_scale) * (0.009f * h_scale);
        V3 bq{}, bn{}; bool ok = false;
        for (uint32_t k = collider.cell_offsets[ci]; k < collider.cell_offsets[ci + 1u]; ++k) {
          const auto& tr = collider.tris[collider.cell_tris[k]];
          if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
          if (len2_3(qp - tr.ctr) > 2.05f * (bd2 + tr.aabb_r2)) continue;
          const V3 q = closest_pt_tri_s(qp, tr.a, tr.b, tr.c); const float d2 = len2_3(qp - q);
          if (d2 < bd2) { bd2 = d2; bq = q; bn = tr.n; ok = true; }
        }
        if (!ok) return;
        const float sh = dot3(qp - bq, bn);
        if (sh < req_h && sh > -0.007f * h_scale) qp = qp + bn * (std::min(req_h - sh, 0.007f * h_scale) * blend);
      };
      for (int sit = 0; sit < 4; ++sit) {
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            if (!part.vert_is_shell[i]) continue;
            V3 bq{}, bn{}; float bd = 0.0f;
            if (!query_skin(sw_p[i], sw_n[i], n_init[i], (sit < 2) ? 2 : 1, max_lift, bq, bn, bd)) continue;
            const float bh = dot3(sw_p[i] - bq, bn);
            const V3 tgt = clamp_anchor(bq + bn * seat_h, i, max_anchor);
            const float w = (bh < seat_h) ? deep_seat_w : ((sit == 3 ? 0.94f : 0.82f) * deep_seat_w);
            sw_p[i] = sw_p[i] * (1.0f - w) + tgt * w;
          }
        }, 64u);
        for (int fp = 0; fp < ((sit == 3) ? 6 : 2); ++fp) {
          auto nxt = sw_p;
          for (size_t i = 0u; i < nv; ++i) {
            if (!part.vert_is_shell[i] || sw_adj[i].empty()) continue;
            if (is_boundary[i]) {
              V3 bavg{}; int bc = 0;
              for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb] && is_boundary[nb]) { bavg = bavg + sw_p[nb]; ++bc; }
              if (bc >= 2) nxt[i] = sw_p[i] * 0.50f + bavg * (0.50f / static_cast<float>(bc));
            } else {
              V3 avg{}; int ac = 0;
              for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) { avg = avg + sw_p[nb]; ++ac; }
              if (ac >= 3) {
                avg = avg * (1.0f / static_cast<float>(ac));
                const float wl = (len3(sw_p[i] - avg) > 0.0036f * h_scale) ? 0.72f : (0.40f * deep_seat_w);
                nxt[i] = sw_p[i] * (1.0f - wl) + avg * wl;
              }
            }
          }
          sw_p.swap(nxt);
          bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              if (!part.vert_is_shell[i]) continue;
              V3 bq{}, bn{}; float bd = 0.0f;
              if (query_skin(sw_p[i], sw_n[i], n_init[i], 0, 0.042f * h_scale, bq, bn, bd)) {
                const float bh = dot3(sw_p[i] - bq, bn);
                if (bh < seat_h) sw_p[i] = clamp_anchor(bq + bn * seat_h, i, max_anchor);
                else if (bd > seat_h + 0.0014f * h_scale) sw_p[i] = clamp_anchor(sw_p[i] * 0.28f + (bq + bn * seat_h) * 0.72f, i, max_anchor);
              }
              push_out_skin(sw_p[i], 0.0018f * h_scale, 0.85f);
            }
          }, 64u);
        }
      }
      // Transfer seated shell displacement onto bound ribbons & gusset; fair ribbons gently without flattening cross-section.
      for (const auto& tb : trim_binds) sw_p[tb.vert_idx] = p_init[tb.vert_idx] + (sw_p[tb.shell_idx] - p_init[tb.shell_idx]) * tb.weight;
      for (int tp = 0; tp < 5; ++tp) {
        auto nxt = sw_p;
        for (size_t i = 0u; i < nv; ++i) {
          if (!is_swim_trim[i] || sw_adj[i].empty()) continue;
          V3 avg{}; int ac = 0;
          for (uint32_t nb : sw_adj[i]) if (is_swim_trim[nb]) { avg = avg + sw_p[nb]; ++ac; }
          if (ac >= 2) nxt[i] = sw_p[i] * 0.68f + avg * (0.32f / static_cast<float>(ac));
        }
        sw_p.swap(nxt);
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            if (!is_swim_trim[i]) continue;
            V3 bq{}, bn{}; float bd = 0.0f;
            if (query_skin(sw_p[i], sw_n[i], n_init[i], 0, 0.042f * h_scale, bq, bn, bd)) {
              const float bh = dot3(sw_p[i] - bq, bn);
              if (bh < 0.0018f * h_scale) sw_p[i] = clamp_anchor(bq + bn * (0.0019f * h_scale), i, max_anchor);
              else if (bd > 0.0046f * h_scale) sw_p[i] = clamp_anchor(sw_p[i] * 0.35f + (bq + bn * (0.0032f * h_scale)) * 0.65f, i, max_anchor);
            }
            push_out_skin(sw_p[i], 0.0015f * h_scale, 0.80f);
          }
        }, 64u);
      }
      // Final 16-pass anti-crumple, anti-inversion, anti-spike & standoff-cap polish on shell & outer binding ribbons!
      std::vector<std::array<uint32_t, 3>> sw_tris; sw_tris.reserve(nt);
      std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> sw_emap; sw_emap.reserve(nt * 2u);
      for (size_t t = 0u; t < nt; ++t) {
        const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        if (!((part.vert_is_shell[a] && part.vert_is_shell[b] && part.vert_is_shell[c]) ||
              (is_swim_trim[a] && is_swim_trim[b] && is_swim_trim[c]))) continue;
        const uint32_t ti = static_cast<uint32_t>(sw_tris.size()); sw_tris.push_back({a, b, c});
        const uint32_t tv[3] = {a, b, c};
        for (int e = 0; e < 3; ++e) {
          const uint64_t ek = edge_key(tv[e], tv[(e + 1) % 3]);
          auto it = sw_emap.find(ek);
          if (it == sw_emap.end()) sw_emap.emplace(ek, std::pair{ti, 0xFFFFFFFFu});
          else if (it->second.second == 0xFFFFFFFFu) it->second.second = ti;
        }
      }
      std::vector<V3> st_n(sw_tris.size()), st_nb(sw_tris.size());
      std::vector<uint8_t> st_cnt(sw_tris.size()), bad_v(nv);
      for (int gp = 0; gp < 16; ++gp) {
        std::fill(st_nb.begin(), st_nb.end(), V3{0.0f, 0.0f, 0.0f});
        std::fill(st_cnt.begin(), st_cnt.end(), 0u); std::fill(bad_v.begin(), bad_v.end(), 0u);
        for (size_t ti = 0u; ti < sw_tris.size(); ++ti) {
          const auto& tr = sw_tris[ti]; st_n[ti] = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
        }
        for (const auto& [ek, pr] : sw_emap) {
          if (pr.second == 0xFFFFFFFFu) continue;
          st_nb[pr.first] = st_nb[pr.first] + st_n[pr.second]; ++st_cnt[pr.first];
          st_nb[pr.second] = st_nb[pr.second] + st_n[pr.first]; ++st_cnt[pr.second];
          if (dot3(st_n[pr.first], st_n[pr.second]) < 0.45f) bad_v[static_cast<uint32_t>(ek >> 32)] = bad_v[static_cast<uint32_t>(ek & 0xFFFFFFFFu)] = 2u;
        }
        for (size_t ti = 0u; ti < sw_tris.size(); ++ti) {
          if (st_cnt[ti] >= 2u && dot3(st_n[ti], norm3(st_nb[ti])) < 0.15f)
            bad_v[sw_tris[ti][0]] = bad_v[sw_tris[ti][1]] = bad_v[sw_tris[ti][2]] = 2u;
        }
        for (size_t i = 0u; i < nv; ++i) {
          if ((!part.vert_is_shell[i] && !is_swim_trim[i]) || sw_adj[i].empty()) continue;
          V3 avg{}; int ac = 0;
          for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb] == part.vert_is_shell[i] && is_swim_trim[nb] == is_swim_trim[i]) { avg = avg + sw_p[nb]; ++ac; }
          if (ac >= 2 && len3(sw_p[i] - avg * (1.0f / static_cast<float>(ac))) > 0.0028f * h_scale) bad_v[i] = 2u;
        }
        for (size_t i = 0u; i < nv; ++i) if (bad_v[i] == 2u) for (uint32_t nb : sw_adj[i]) if (bad_v[nb] == 0u && part.vert_is_shell[nb] == part.vert_is_shell[i] && is_swim_trim[nb] == is_swim_trim[i]) bad_v[nb] = 1u;
        auto nxt = sw_p; bool any_bad = false;
        for (size_t i = 0u; i < nv; ++i) {
          if (bad_v[i] == 0u || (!part.vert_is_shell[i] && !is_swim_trim[i]) || sw_adj[i].empty()) continue;
          V3 avg{}; int ac = 0;
          if (part.vert_is_shell[i] && is_boundary[i]) {
            for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb] && is_boundary[nb]) { avg = avg + sw_p[nb]; ++ac; }
          }
          if (ac < 2) {
            avg = {}; ac = 0;
            for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb] == part.vert_is_shell[i] && is_swim_trim[nb] == is_swim_trim[i]) { avg = avg + sw_p[nb]; ++ac; }
          }
          if (ac < 2) continue;
          const float lam = (bad_v[i] == 2u) ? 0.68f : 0.28f;
          nxt[i] = sw_p[i] * (1.0f - lam) + avg * (lam / static_cast<float>(ac));
          any_bad = true;
        }
        sw_p.swap(nxt);
        if (!any_bad) break;
        if (gp < 14) {
          bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              if (!part.vert_is_shell[i] && !is_swim_trim[i]) continue;
              const float req = is_swim_trim[i] ? (0.0020f * h_scale) : seat_h;
              V3 bq{}, bn{}; float bd = 0.0f;
              if (query_skin(sw_p[i], sw_n[i], n_init[i], 0, 0.036f * h_scale, bq, bn, bd)) {
                const float bh = dot3(sw_p[i] - bq, bn);
                V3 step{0.0f, 0.0f, 0.0f};
                if (gp < 9 && bh < req) step = (bq + bn * req - sw_p[i]) * 0.70f;
                else if (bd > (gp < 9 ? 0.0044f : 0.0048f) * h_scale) step = (bq + bn * req - sw_p[i]) * (gp < 9 ? 0.65f : 0.45f);
                const float sl = len3(step), sl_cap = (gp < 9 ? 0.0045f : 0.0022f) * h_scale;
                if (sl > sl_cap) step = step * (sl_cap / sl);
                sw_p[i] = sw_p[i] + step;
              }
              if (gp < 8) push_out_skin(sw_p[i], 0.0014f * h_scale, 0.65f);
            }
          }, 64u);
        }
      }
    } else {
      // Standard upright dynamic swimwear smooth-rim + unilateral skin clearance (0.000 mm unchanged!)
      for (int bp = 0; bp < 3; ++bp) {
        auto nxt = sw_p;
        for (size_t i = 0u; i < nv; ++i) {
          if (!is_boundary[i] || sw_adj[i].empty()) continue;
          V3 bavg{}; int bcnt = 0;
          for (uint32_t nb : sw_adj[i]) if (is_boundary[nb]) { bavg = bavg + sw_p[nb]; ++bcnt; }
          if (bcnt >= 2) nxt[i] = sw_p[i] * 0.62f + bavg * (0.38f / static_cast<float>(bcnt));
        }
        sw_p.swap(nxt);
      }
      std::vector<uint8_t> sw_pushed(nv, 0u);
      for (int pass = 0; pass < 4; ++pass) {
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            const bool is_trim = has_vm && mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
            const float req_clr = is_trim ? (0.0020f * h_scale) : std::max(lp.min_substrate_clearance_m, 0.0028f * h_scale);
            float pen_m = 0.0f;
            const bool hit = is_onepiece_swim
                                 ? resolve_swim_skin_pseudonormal(collider, sw_p[i], sw_p[i], sw_n[i], req_clr, 0.0f, 1.0f, pen_m, h_scale)
                                 : collider.resolve_vertex_contact(sw_p[i], sw_p[i], sw_n[i], req_clr, 0.0f, pen_m, 1.0f, 0u, h_scale);
            if (hit) sw_pushed[i] = 1u;
          }
        }, 64u);
        if (pass < 3) {
          auto sw_next = sw_p;
          for (size_t i = 0u; i < nv; ++i) {
            if (!sw_pushed[i] || sw_adj[i].empty()) continue;
            V3 avg{}; for (uint32_t nb : sw_adj[i]) avg = avg + sw_p[nb];
            sw_next[i] = sw_p[i] * 0.64f + avg * (0.36f / static_cast<float>(sw_adj[i].size()));
          }
          sw_p.swap(sw_next);
        }
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      mesh.positions[i * 3u] = sw_p[i].x; mesh.positions[i * 3u + 1u] = sw_p[i].y; mesh.positions[i * 3u + 2u] = sw_p[i].z;
      p[i] = sw_p[i];
    }
    recompute_shell_normals(mesh, all_verts);
    if (deep_seat_w > 0.01f && mesh.normals.size() == nv * 3u) {
      for (size_t i = 0u; i < nv; ++i) sw_n[i] = norm3({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]});
      for (int np = 0; np < 2; ++np) {
        auto nxt_n = sw_n;
        for (size_t i = 0u; i < nv; ++i) {
          if (sw_adj[i].empty()) continue;
          V3 s = sw_n[i] * 2.0f; for (uint32_t nb : sw_adj[i]) s = s + sw_n[nb];
          nxt_n[i] = norm3(s);
        }
        sw_n.swap(nxt_n);
      }
      for (size_t i = 0u; i < nv; ++i) { mesh.normals[i * 3u] = sw_n[i].x; mesh.normals[i * 3u + 1u] = sw_n[i].y; mesh.normals[i * 3u + 2u] = sw_n[i].z; }
    }
  } else {
    recompute_shell_normals(mesh, part.vert_is_shell);
  }
  if (opt.update_crease_ao && !(is_onepiece_swim && deep_fold_swim_w > 0.01f)) {
    if (mesh.vertex_ao.size() != nv) mesh.vertex_ao.assign(nv, 224u);
    std::vector<float> crease_occ(nv, 0.0f);
    for (const auto& hc : hinges) {
      float dth = compute_dihedral_angle(p[hc.a], p[hc.b], p[hc.c], p[hc.d]) - hc.rest_dihedral;
      if (dth > kPi) dth -= 2.0f * kPi; else if (dth < -kPi) dth += 2.0f * kPi;
      if (dth < -0.045f) {
        const float occ = clamp01((-dth - 0.045f) * 0.90f);
        crease_occ[hc.a] = std::max(crease_occ[hc.a], occ); crease_occ[hc.b] = std::max(crease_occ[hc.b], occ);
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (part.vert_is_shell[i] && crease_occ[i] > 0.01f) {
        const float ao1 = (static_cast<float>(mesh.vertex_ao[i]) / 255.0f) * (1.0f - 0.42f * crease_occ[i]);
        mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao1 * 255.0f), 76L, 250L));
      }
    }
  }
}

}  // namespace

ClothXpbdReport simulate_outfit_cloth_xpbd(
    ProceduralSkeleton& skel, const BodyGenome& genome, const ClothXpbdOptions& opt) {
  ClothXpbdReport rep{};
  if (!opt.enable_xpbd_draping) return rep;
  ProceduralBoneMesh *base_layer = nullptr, *lower_layer = nullptr, *outer_layer = nullptr;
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

  const std::array<V3, 20> joint_warp_axes = compute_live_joint_warp_axes(skel);
  const bool deep_fold_pose = opt.post_pose_live_mode && (joint_warp_axes[2u].y < 0.78f);

  // Build hierarchical 3D triangle contact grid seeded with LIVE POSED skin!
  ClothContactGrid collider;
  for (auto& p : skel.parts) {
    if (p.name != "Skin_IntegumentTorso" && p.name != "Skin_IntegumentLimbs" &&
        p.name != "Skin_Hands" && p.name != "Skin_Feet") continue;
    const size_t nv_p = p.positions.size() / 3u;
    if (deep_fold_pose && p.name == "Skin_IntegumentLimbs" && p.vertex_joint_id.size() == nv_p &&
        p.vertex_joint_id_b.size() == nv_p && p.vertex_joint_w_a.size() == nv_p) {
      std::vector<uint8_t> dom_j(nv_p);
      for (size_t i = 0u; i < nv_p; ++i) {
        const uint8_t ja = p.vertex_joint_id[i], jb = p.vertex_joint_id_b[i];
        const float wa = p.vertex_joint_w_a[i];
        const bool a_arm = (ja >= 8u && ja <= 13u), b_arm = (jb >= 8u && jb <= 13u);
        dom_j[i] = (b_arm && wa <= 0.72f) ? jb : ((a_arm && wa >= 0.28f) ? ja : ((wa < 0.5f) ? jb : ja));
      }
      p.vertex_joint_id.swap(dom_j); collider.append_mesh(p, 0u); p.vertex_joint_id.swap(dom_j);
    } else {
      collider.append_mesh(p, 0u);
    }
  }
  if (collider.tris.empty()) return rep;
  const float grid_cell_m = 0.032f * h_scale, grid_margin_m = 0.030f * h_scale;
  collider.finalize_grid(grid_cell_m, grid_margin_m);

  // Extract live waist belts / chest straps & live Left/Right boot top collars!
  BeltStrapField belts;
  if (opt.enable_belt_strap_compression) belts.extract_from_skeleton(skel, h_scale);
  BootCollarSpec boots;
  if (opt.enable_boot_top_stacking) boots.extract_from_skeleton(skel, h_scale);

  // Auto-detect TUCKED vs UNTUCKED waist layering (`BaseLayer` vs `LowerLayer`) from live radial order!
  bool base_over_lower = false;
  if (base_layer && lower_layer) {
    const float waist_y = belts.has_waist_belt ? belts.belt_center.y : (0.985f * h_scale);
    const float r_base = measure_waist_mean_radius(*base_layer, waist_y, h_scale);
    const float r_low = measure_waist_mean_radius(*lower_layer, waist_y, h_scale);
    if (r_base > 0.0f && r_low > 0.0f && r_base > r_low + 0.0012f * h_scale) base_over_lower = true;
  }
  double sum_disp_m = 0.0; size_t cnt_disp = 0u;
  auto run_layer = [&](ProceduralBoneMesh* m, bool is_lower, bool is_outer, float clearance_m, uint8_t layer_tag) {
    if (!m) return;
    LayerSimParams lp{};
    lp.is_lower = is_lower; lp.is_outer = is_outer;
    lp.min_substrate_clearance_m = clearance_m * h_scale;
    lp.prof = evaluate_fabric_physics_profile(m->material, opt.outfit, is_lower, is_outer);
    lp.layer_lofts = {0.0f, 0.0f, 0.0f, 0.0f};
    if (is_outer) {
      const float base_loft = (base_layer ? (lp.prof.loft_m * 1.35f + 0.0010f) : 0.0f) * h_scale;
      const float lower_loft = (lower_layer ? (lp.prof.loft_m * 0.90f) : 0.0f) * h_scale;
      lp.layer_lofts[1] = base_over_lower ? lower_loft : base_loft;
      lp.layer_lofts[2] = base_over_lower ? base_loft : lower_loft;
      if (lp.prof.weave_class == FabricWeaveClass::HeavyWoolCoat ||
          lp.prof.weave_class == FabricWeaveClass::DistressedLeather ||
          lp.prof.weave_class == FabricWeaveClass::CanvasApron) {
        const float outer_loft_extra = 0.0012f * h_scale;
        lp.layer_lofts[1] += outer_loft_extra; lp.layer_lofts[2] += outer_loft_extra;
      }
    }
    simulate_single_garment_layer(
        *m, collider, belts, boots, joint_warp_axes, lp, opt, h_scale, rep, sum_disp_m, cnt_disp);
    if (!is_outer) {
      collider.append_mesh(*m, base_over_lower ? (is_lower ? 1u : 2u) : layer_tag);
      collider.finalize_grid(grid_cell_m, grid_margin_m);
    }
  };
  if (base_over_lower) {
    run_layer(lower_layer, true, false, 0.0032f, 2u); run_layer(base_layer, false, false, 0.0032f, 1u);
  } else {
    run_layer(base_layer, false, false, 0.0028f, 1u); run_layer(lower_layer, true, false, 0.0034f, 2u);
  }
  run_layer(outer_layer, false, true, 0.0040f, 3u);
  rep.executed = (rep.layers_simulated > 0u);
  if (cnt_disp > 0u) rep.mean_displacement_mm = static_cast<float>((sum_disp_m / static_cast<double>(cnt_disp)) * 1000.0);
  return rep;
}

}  // namespace bs::anatomy
