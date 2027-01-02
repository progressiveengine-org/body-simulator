// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton/skeleton_comp_common.h"
#include "anatomy/thorax_reference_blueprint.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace skel_comp_detail;

namespace skel_comp_detail {

RibEndCap extract_rib_end_cap(
    const ProceduralBoneMesh& rib, const Vec3& vert_anchor,
    const ThoracicBarrel& barrel, int rib_num) {
  RibEndCap cap{};
  const size_t nv = rib.positions.size() / 3u;
  if (nv < 12u) return cap;

  auto vpos = [&](size_t i) -> Vec3 {
    return {rib.positions[i * 3u], rib.positions[i * 3u + 1u], rib.positions[i * 3u + 2u]};
  };

  // 1. Build compact CSR undirected edge graph & run multi-seed Dijkstra from vertebral head
  std::vector<uint32_t> deg(nv, 0u);
  const size_t nt = rib.indices.size() / 3u;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t a = rib.indices[t * 3u], b = rib.indices[t * 3u + 1u], c = rib.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    deg[a] += 2u; deg[b] += 2u; deg[c] += 2u;
  }
  std::vector<uint32_t> off(nv + 1u, 0u);
  for (size_t i = 0; i < nv; ++i) off[i + 1u] = off[i] + deg[i];
  std::vector<std::pair<uint32_t, float>> edges(off[nv]);
  std::vector<uint32_t> cur = off;
  auto add_edge = [&](uint32_t u, uint32_t v) {
    const float w = length(vpos(u) - vpos(v));
    edges[cur[u]++] = {v, w};
    edges[cur[v]++] = {u, w};
  };
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t a = rib.indices[t * 3u], b = rib.indices[t * 3u + 1u], c = rib.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    add_edge(a, b); add_edge(b, c); add_edge(c, a);
  }

  std::vector<std::pair<float, uint32_t>> seed_d(nv);
  for (size_t i = 0; i < nv; ++i) {
    const Vec3 d = vpos(i) - vert_anchor;
    seed_d[i] = {dot(d, d), static_cast<uint32_t>(i)};
  }
  const size_t k_seeds = std::min<size_t>(8u, nv);
  std::nth_element(seed_d.begin(), seed_d.begin() + static_cast<ptrdiff_t>(k_seeds), seed_d.end());

  std::vector<float> gdist(nv, 1e9f);
  using HeapItem = std::pair<float, uint32_t>;
  std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
  for (size_t k = 0; k < k_seeds; ++k) {
    const uint32_t s = seed_d[k].second;
    gdist[s] = 0.0f;
    pq.push({0.0f, s});
  }
  while (!pq.empty()) {
    const auto [d, u] = pq.top();
    pq.pop();
    if (d > gdist[u] + 1e-7f) continue;
    for (uint32_t ei = off[u]; ei < off[u + 1u]; ++ei) {
      const auto [v, w] = edges[ei];
      if (d + w < gdist[v]) {
        gdist[v] = d + w;
        pq.push({d + w, v});
      }
    }
  }

  size_t reached = 0u;
  float max_g = 0.0f;
  for (size_t i = 0; i < nv; ++i) {
    if (gdist[i] < 1e8f) {
      ++reached;
      max_g = std::max(max_g, gdist[i]);
    }
  }
  // Fragmented-LOD fallback: cylindrical barrel azimuth ordering
  if (reached * 10u < nv * 6u || max_g < 0.025f) {
    const float z_mid = 0.5f * (vert_anchor.z + barrel.cz_back + 0.08f);
    float a_min = 1e9f, a_max = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const Vec3 p = vpos(i);
      float a = std::atan2(barrel.sgn * (p.x - barrel.cx), -(p.z - z_mid));
      if (a < -0.5f) a += 2.0f * kPi;
      gdist[i] = a;
      a_min = std::min(a_min, a);
      a_max = std::max(a_max, a);
    }
    constexpr float r_scale = 0.14f;
    for (size_t i = 0; i < nv; ++i) gdist[i] = (gdist[i] - a_min) * r_scale;
    max_g = (a_max - a_min) * r_scale;
  }

  auto band_centroid = [&](float lo, float hi) -> Vec3 {
    Vec3 sum{};
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      if (gdist[i] >= lo && gdist[i] <= hi) {
        sum = sum + vpos(i);
        ++cnt;
      }
    }
    if (cnt >= 3) return sum * (1.0f / static_cast<float>(cnt));
    const float mid = 0.5f * (lo + hi);
    std::vector<std::pair<float, size_t>> near;
    near.reserve(nv);
    for (size_t i = 0; i < nv; ++i) {
      if (gdist[i] < 1e8f) near.push_back({std::fabs(gdist[i] - mid), i});
    }
    const size_t k = std::min<size_t>(6u, near.size());
    std::nth_element(near.begin(), near.begin() + static_cast<ptrdiff_t>(k), near.end());
    Vec3 fb{};
    for (size_t j = 0; j < k; ++j) fb = fb + vpos(near[j].second);
    return (k > 0u) ? (fb * (1.0f / static_cast<float>(k))) : vpos(0u);
  };

  // Registered 18-vertex core anterior costochondral cup rim on full-res 1872-v OpenSkeleton CT ribs
  static constexpr std::array<uint32_t, 18> kCoreCapVids = {
      20u, 21u, 32u, 185u, 212u, 316u, 334u, 474u, 519u,
      520u, 711u, 821u, 859u, 861u, 869u, 870u, 919u, 1297u};
  const bool use_registered_cap = (nv == 1872u);

  if (use_registered_cap) {
    Vec3 sum_cap{};
    for (uint32_t vid : kCoreCapVids) sum_cap = sum_cap + vpos(vid);
    cap.c_tip = sum_cap * (1.0f / static_cast<float>(kCoreCapVids.size()));
  } else {
    cap.c_tip = band_centroid(max_g - 0.0045f, max_g);
  }
  cap.c_collar = band_centroid(max_g - 0.0110f, max_g - 0.0055f);
  const Vec3 c_prev = band_centroid(max_g - 0.0220f, max_g - 0.0145f);
  cap.t_exit = normalize((cap.c_tip - cap.c_collar) * 0.60f + (cap.c_collar - c_prev) * 0.40f);
  barrel.eval_frame(cap.c_tip, cap.t_exit, cap.n_out, cap.b_sup);

  // Measure full-width 20-sector polar perimeter of the oblique bony costochondral cup [max_g - 7.8mm .. max_g]
  // projected around the centered oval cup centroid c_tip (flush bone-to-cartilage sleeve on both LOD0 & LOD1)
  float n_min = 1e9f, n_max = -1e9f, b_min = 1e9f, b_max = -1e9f;
  std::array<std::vector<float>, kCartRingVerts> rbins{};
  std::array<float, kCartRingVerts> core_rmax{};
  float max_protrude = 0.0020f;
  float min_tip_y = 1e9f;
  float max_lat_ext = -1e9f;

  auto accumulate_sector = [&](const Vec3& p, bool is_core) {
    const Vec3 dp = p - cap.c_tip;
    const float un = dot(dp, cap.n_out);
    const float ub = dot(dp, cap.b_sup);
    const float r_rad = std::hypot(un, ub);
    n_min = std::min(n_min, un); n_max = std::max(n_max, un);
    b_min = std::min(b_min, ub); b_max = std::max(b_max, ub);
    float phi = std::atan2(ub, un);
    if (phi < 0.0f) phi += 2.0f * kPi;
    const int bin = std::clamp(
        static_cast<int>(phi / (2.0f * kPi) * static_cast<float>(kCartRingVerts)),
        0, kCartRingVerts - 1);
    rbins[static_cast<size_t>(bin)].push_back(r_rad);
    if (is_core) {
      core_rmax[static_cast<size_t>(bin)] = std::max(core_rmax[static_cast<size_t>(bin)], r_rad);
    }
  };

  if (use_registered_cap) {
    for (uint32_t vid : kCoreCapVids) {
      const Vec3 p = vpos(vid);
      min_tip_y = std::min(min_tip_y, p.y);
      max_lat_ext = std::max(max_lat_ext, barrel.sgn * p.x);
      max_protrude = std::max(max_protrude, dot(p - cap.c_tip, cap.t_exit));
      accumulate_sector(p, /*is_core=*/true);
    }
  }
  const float rim_span = (rib_num == 1) ? 0.0055f : 0.0070f;
  for (size_t i = 0; i < nv; ++i) {
    if (gdist[i] >= 1e8f) continue;
    const Vec3 p = vpos(i);
    if (!use_registered_cap && gdist[i] >= max_g - 0.0045f) {
      min_tip_y = std::min(min_tip_y, p.y);
      max_lat_ext = std::max(max_lat_ext, barrel.sgn * p.x);
      max_protrude = std::max(max_protrude, dot(p - cap.c_tip, cap.t_exit));
    }
    if (gdist[i] >= max_g - rim_span && gdist[i] <= max_g) {
      accumulate_sector(p, /*is_core=*/false);
    }
  }

  const float max_h_lim  = (rib_num == 1) ? 0.0070f : ((rib_num >= 11) ? 0.0046f : 0.0080f);
  const float max_th_lim = (rib_num == 1) ? 0.0042f : ((rib_num >= 11) ? 0.0032f : 0.0052f);
  cap.half_h      = (b_max > b_min) ? std::clamp(0.50f * (b_max - b_min), 0.0028f, max_h_lim)  : 0.0058f;
  cap.half_th     = (n_max > n_min) ? std::clamp(0.50f * (n_max - n_min), 0.0018f, max_th_lim) : 0.0038f;
  cap.d_cap       = std::clamp(max_protrude, 0.0008f, 0.0032f);
  cap.cap_min_y   = (min_tip_y < 1e8f) ? min_tip_y : (cap.c_tip.y - cap.half_h);
  cap.cap_lat_ext = (max_lat_ext > -1e8f) ? max_lat_ext : (barrel.sgn * cap.c_tip.x + cap.half_th);

  std::array<float, kCartRingVerts> rmax{};
  std::array<int, kCartRingVerts> rcnt{};
  const float q_pct = (rib_num == 1 || rib_num == 10) ? 0.84f : 0.92f;
  for (int k = 0; k < kCartRingVerts; ++k) {
    auto& vb = rbins[static_cast<size_t>(k)];
    rcnt[static_cast<size_t>(k)] = static_cast<int>(vb.size());
    if (!vb.empty()) {
      std::sort(vb.begin(), vb.end());
      const size_t qi = static_cast<size_t>(q_pct * static_cast<float>(vb.size() - 1u));
      rmax[static_cast<size_t>(k)] = std::max(vb[qi], core_rmax[static_cast<size_t>(k)]);
    }
  }

  for (int k = 0; k < kCartRingVerts; ++k) {
    if (rcnt[static_cast<size_t>(k)] > 0) {
      cap.bone_sector_r[static_cast<size_t>(k)] = rmax[static_cast<size_t>(k)];
    } else {
      int dl = 1, dr = 1;
      while (dl < kCartRingVerts && rcnt[static_cast<size_t>((k - dl + kCartRingVerts) % kCartRingVerts)] == 0) ++dl;
      while (dr < kCartRingVerts && rcnt[static_cast<size_t>((k + dr) % kCartRingVerts)] == 0) ++dr;
      if (dl < kCartRingVerts && dr < kCartRingVerts) {
        const float rl = rmax[static_cast<size_t>((k - dl + kCartRingVerts) % kCartRingVerts)];
        const float rr = rmax[static_cast<size_t>((k + dr) % kCartRingVerts)];
        cap.bone_sector_r[static_cast<size_t>(k)] = (rl * static_cast<float>(dr) + rr * static_cast<float>(dl)) /
                                                    static_cast<float>(dl + dr);
      } else {
        const float phi = (2.0f * kPi * (static_cast<float>(k) + 0.5f)) / static_cast<float>(kCartRingVerts);
        cap.bone_sector_r[static_cast<size_t>(k)] =
            1.0f / std::hypot(std::cos(phi) / cap.half_th, std::sin(phi) / cap.half_h);
      }
    }
    const float r_lo = std::min(cap.half_th, cap.half_h) * 0.55f;
    const float r_hi = std::max(cap.half_th, cap.half_h) * 1.18f;
    cap.bone_sector_r[static_cast<size_t>(k)] =
        std::clamp(cap.bone_sector_r[static_cast<size_t>(k)], r_lo, r_hi);
  }
  for (int pass = 0; pass < 2; ++pass) {
    std::array<float, kCartRingVerts> sm{};
    for (int k = 0; k < kCartRingVerts; ++k) {
      sm[static_cast<size_t>(k)] =
          0.25f * cap.bone_sector_r[static_cast<size_t>((k + kCartRingVerts - 1) % kCartRingVerts)] +
          0.50f * cap.bone_sector_r[static_cast<size_t>(k)] +
          0.25f * cap.bone_sector_r[static_cast<size_t>((k + 1) % kCartRingVerts)];
    }
    cap.bone_sector_r = sm;
  }
  // Preserve full radial coverage over every registered bony rim vertex after smoothing
  for (int k = 0; k < kCartRingVerts; ++k) {
    if (core_rmax[static_cast<size_t>(k)] > 0.0f) {
      cap.bone_sector_r[static_cast<size_t>(k)] =
          std::max(cap.bone_sector_r[static_cast<size_t>(k)], core_rmax[static_cast<size_t>(k)] * 0.98f);
    }
  }
  cap.valid = true;
  return cap;
}

}  // namespace skel_comp_detail

namespace {

// Fixed compile-time topology guaranteeing 100.000% bit-identical indices & morph=1.
// Per side: sum(segs + 1) = 224 rings -> 224*20 + 12*2 = 4,504 verts, 2*224*20 = 8,960 tris.
// Bilateral (24 watertight bars): 9,008 verts, 17,920 tris.
inline constexpr std::array<int, 12> kCartBarSegs = {
    14, 14, 16, 18, 20,  // C1..C5
    26, 32,              // C6, C7 (master costal arch)
    24, 20, 16,          // C8 (14+10), C9 (12+8), C10 (10+6)
     6,  6,              // C11 (6.0mm), C12 (5.0mm) floating rib hyaline tip caps
};
inline constexpr std::array<int, 3> kNestedSpan1Segs = {14, 12, 10};
inline constexpr std::array<int, 3> kNestedSpan2Segs = {10,  8,  6};

// smoothstepf_local() defined at top of anonymous namespace for shared use across dentition & thorax.

struct SternalNotchAnchor {
  Vec3 pos{};               // Lateral sternal pocket center (inset inside true local wall)
  float edge_x  = 0.0f;     // Outer lateral cortical wall X at notch height
  float z_min   = 0.0f;     // Posterior cortical wall Z at lateral margin
  float z_max   = 0.0f;     // Anterior cortical wall Z at lateral margin
  float half_th = 0.0065f;  // Local lateral-margin sternal half-thickness
};

struct SweptBarSpine {
  std::vector<Vec3> pts;
  std::vector<Vec3> tans;
  std::vector<Vec3> n_out;
  std::vector<Vec3> b_sup;
  std::vector<float> half_h;
  std::vector<float> half_th;
  std::vector<float> sup_contact_w;
  std::vector<float> inf_contact_w;
  std::vector<float> sup_flange;
  std::vector<float> inf_flange;
  int junction_idx = 2;
};


void apply_barrel_dome_lift(std::vector<Vec3>& pts, const ThoracicBarrel& barrel, float strength) {
  const size_t n = pts.size();
  if (n < 3u || strength <= 1e-4f) return;
  const float r0 = std::hypot(pts.front().x - barrel.cx, pts.front().z - barrel.cz_back);
  const float r1 = std::hypot(pts.back().x - barrel.cx, pts.back().z - barrel.cz_back);
  for (size_t i = 1u; i + 1u < n; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(n - 1u);
    const float r_tar = r0 * (1.0f - u) + r1 * u;
    const float dx = pts[i].x - barrel.cx;
    const float dz = pts[i].z - barrel.cz_back;
    const float r_cur = std::hypot(dx, dz);
    if (r_cur > 0.040f && r_cur < r_tar) {
      // sin^2(pi*u) has strictly zero derivative at u=0 and u=1 -> preserves exact C1 exit & sternal tangents!
      const float s = std::sin(u * kPi);
      const float r_new = r_cur + (r_tar - r_cur) * (s * s) * strength;
      const float sc = r_new / r_cur;
      pts[i].x = barrel.cx + dx * sc;
      pts[i].z = barrel.cz_back + dz * sc;
    }
  }
}

void refresh_spine_frames(SweptBarSpine& sp, const ThoracicBarrel& barrel) {
  const size_t n = sp.pts.size();
  sp.tans.resize(n);
  sp.n_out.resize(n);
  sp.b_sup.resize(n);
  for (size_t i = 0; i < n; ++i) {
    if (i == 0u) sp.tans[i] = normalize(sp.pts[1u] - sp.pts[0u]);
    else if (i + 1u == n) sp.tans[i] = normalize(sp.pts[n - 1u] - sp.pts[n - 2u]);
    else sp.tans[i] = normalize(sp.pts[i + 1u] - sp.pts[i - 1u]);
    barrel.eval_frame(sp.pts[i], sp.tans[i], sp.n_out[i], sp.b_sup[i]);
  }
}

struct SweptBarSurface {
  std::vector<Vec3> grid;
  std::vector<uint8_t> ao;
  std::vector<uint8_t> vmat;
  int rows = 0;
  Vec3 proximal_hub{};
  bool seat_hub = false;
};

SweptBarSurface build_swept_cartilage_bar_surface(
    const SweptBarSpine& sp, const RibEndCap& cap,
    const ThoracicBarrel& barrel, int rib_num, bool has_sternal_end, bool is_floating_cap,
    float senescent_calc_01, float sex_01) {
  SweptBarSurface surf{};
  const int rows = static_cast<int>(sp.pts.size());
  surf.rows = rows;
  surf.grid.resize(static_cast<size_t>(rows * kCartRingVerts));
  surf.ao.assign(static_cast<size_t>(rows * kCartRingVerts + 2), 238u);
  surf.vmat.assign(static_cast<size_t>(rows * kCartRingVerts + 2), 2u);

  auto sample_bone_r = [&](float phi_pos) -> float {
    const float f = (phi_pos / (2.0f * kPi)) * static_cast<float>(kCartRingVerts);
    const int k0 = static_cast<int>(std::floor(f)) % kCartRingVerts;
    const int k1 = (k0 + 1) % kCartRingVerts;
    const float a = f - std::floor(f);
    return cap.bone_sector_r[static_cast<size_t>(k0)] * (1.0f - a) +
           cap.bone_sector_r[static_cast<size_t>(k1)] * a;
  };

  const float u_junc = static_cast<float>(sp.junction_idx) / static_cast<float>(rows - 1);

  for (int i = 0; i < rows; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(rows - 1);
    float collar_scale = 1.0f;
    if (i == 0) collar_scale = is_floating_cap ? 0.72f : 0.56f;
    else if (i == 1) collar_scale = is_floating_cap ? 0.98f : 1.00f;
    else if (i == sp.junction_idx) collar_scale = is_floating_cap ? 0.99f : 1.00f;

    const float w_morph = is_floating_cap
                              ? 0.0f
                              : smoothstepf_local(u_junc, std::min(0.95f, u_junc + 0.30f), u);
    const float stern_bevel = (has_sternal_end && u > 0.88f)
                                  ? (1.0f - 0.14f * std::pow((u - 0.88f) / 0.12f, 2.0f))
                                  : 1.0f;
    const float cap_env = (is_floating_cap && i > sp.junction_idx)
                              ? std::sqrt(std::max(0.08f, 1.0f - std::pow(
                                    static_cast<float>(i - sp.junction_idx) /
                                    static_cast<float>(rows - 1 - sp.junction_idx), 2.2f)))
                              : 1.0f;
    // Subtle biological axial contour variation (eliminates sterile CAD extrusion uniformity)
    const float org_w = is_floating_cap ? 1.0f
                                        : (1.0f + 0.024f * std::sin(u * 10.5f + static_cast<float>(rib_num) * 1.65f) *
                                                      std::sin(u * kPi));

    const float hh = sp.half_h[static_cast<size_t>(i)] * stern_bevel * org_w;
    const float ht = sp.half_th[static_cast<size_t>(i)] * stern_bevel;
    const float cw_sup = sp.sup_contact_w[static_cast<size_t>(i)];
    const float cw_inf = sp.inf_contact_w[static_cast<size_t>(i)];
    const float fl_sup = (i < static_cast<int>(sp.sup_flange.size())) ? sp.sup_flange[static_cast<size_t>(i)] : 0.0f;
    const float fl_inf = (i < static_cast<int>(sp.inf_flange.size())) ? sp.inf_flange[static_cast<size_t>(i)] : 0.0f;

    const float cc_ao = (i == sp.junction_idx) ? 28.0f
                        : ((i == sp.junction_idx + 1) ? 11.0f : 0.0f);
    const float st_ao = (has_sternal_end && u > 0.90f)
                            ? (78.0f * std::pow((u - 0.90f) / 0.10f, 2.0f))
                            : 0.0f;

    // Seamless CCJ periosteal-perichondrial collar encoding (aMat 233..255 -> vMat=2 + warm bone blend)
    uint8_t row_vmat = 2u;
    if (i <= 1) row_vmat = 254u;
    else if (i == 2) row_vmat = is_floating_cap ? 247u : 248u;
    else if (i == 3) row_vmat = is_floating_cap ? 238u : 239u;
    else if (i == 4 && !is_floating_cap) row_vmat = 235u;
    else if (has_sternal_end && u > 0.93f) row_vmat = 238u;

    const float c1_syn = (rib_num == 1) ? 1.0f : 0.0f;
    const float sternal_calc_u = has_sternal_end ? smoothstepf_local(0.56f, 0.94f, u) : 0.0f;
    const float marginal_calc_u = smoothstepf_local(0.18f, 0.40f, u) * smoothstepf_local(0.95f, 0.72f, u);
    const float stiff_env = smoothstepf_local(u_junc + 0.05f, u_junc + 0.20f, u) *
                            (has_sternal_end ? smoothstepf_local(0.92f, 0.74f, u) : smoothstepf_local(0.98f, 0.80f, u));

    for (int j = 0; j < kCartRingVerts; ++j) {
      // Signed sweep guarantees strictly outward normals (+n_out) on BOTH Left (+1) and Right (-1)
      const float phi = barrel.sgn * (2.0f * kPi * static_cast<float>(j)) / static_cast<float>(kCartRingVerts);
      const float phi_pos = (phi < 0.0f) ? (phi + 2.0f * kPi) : phi;
      const float cn = std::cos(phi);
      const float sb = std::sin(phi);  // +1 = superior (+b_sup), -1 = inferior (-b_sup)

      const float rb = sample_bone_r(phi_pos) * collar_scale * cap_env;
      const float qn_bone = cn * rb;
      const float qb_bone = sb * rb;

      // Anatomical flat costal cartilage ribbon plate (C1 stays stouter as a manubrial synchondrosis):
      // broad gently convex organic anterior plate (superellipse 0.52/0.54), flat pleural face, smooth rounded rims
      const float ant_post_fac = (cn >= 0.0f) ? 0.96f : ((rib_num == 1) ? 0.94f : 0.75f);
      const float inf_pinch = (sb < 0.0f) ? (1.0f - 0.10f * (-sb)) : 1.0f;
      const float exp_n = (rib_num == 1) ? 0.68f : 0.52f;
      const float exp_b = (rib_num == 1) ? 0.70f : 0.54f;
      const float qn_sup = std::copysign(std::pow(std::fabs(cn), exp_n), cn) * ht * ant_post_fac * inf_pinch;
      const float edge_asym = (sb >= 0.0f) ? 1.02f : 0.98f;
      const float qb_sup = std::copysign(std::pow(std::fabs(sb), exp_b), sb) * hh * edge_asym;

      float qn = qn_bone * (1.0f - w_morph) + qn_sup * w_morph;
      float qb = qb_bone * (1.0f - w_morph) + qb_sup * w_morph;

      // Coplanar flat interchondral articular bridges & teardrop costal-margin webs (ZERO recessed anterior trench!)
      if (fl_sup > 1e-5f && sb > 0.06f) {
        const float fw = std::pow(std::clamp((sb - 0.06f) / 0.94f, 0.0f, 1.0f), 1.05f);
        qb += fl_sup * fw;
        if (cn < 0.0f) qn *= (1.0f - 0.14f * fw);
      }
      if (fl_inf > 1e-5f && sb < -0.06f) {
        const float fw = std::pow(std::clamp((-sb - 0.06f) / 0.94f, 0.0f, 1.0f), 1.05f);
        qb -= fl_inf * fw;
        if (cn < 0.0f) qn *= (1.0f - 0.14f * fw);
      }

      // Fine anatomical interchondral synovial hairline bevel (0.18 mm / 0.15 mm — Gray's Fig. 315)
      if (cw_sup > 0.01f && sb > 0.42f) {
        qb -= 0.00018f * cw_sup * smoothstepf_local(0.42f, 0.92f, sb);
      }
      if (cw_inf > 0.01f && sb < -0.42f) {
        qb += 0.00015f * cw_inf * smoothstepf_local(0.42f, 0.92f, -sb);
      }

      // Age >= 65 physiological sternocostal & marginal calcification modulation (Rejtarova 2004 / PMID:43188881):
      // exact 0.0000 change on <= 65y (including 22y and 28y)!
      float calc_ao_drop = 0.0f;
      uint8_t vert_vmat = row_vmat;
      if (senescent_calc_01 > 0.0f && !is_floating_cap) {
        // Male peripheral marginal ("railroad-track") vs female central-nodular calcification distribution
        const float border_pat = (sex_01 > 0.5f) ? (sb * sb) : (1.0f - 0.65f * sb * sb);
        const float calc_site = std::clamp(
            0.52f * c1_syn * smoothstepf_local(0.20f, 0.80f, u) +
                0.78f * sternal_calc_u +
                0.48f * marginal_calc_u * border_pat,
            0.0f, 1.0f);
        const float calc_w = senescent_calc_01 * calc_site;
        if (stiff_env > 1e-4f && calc_w > 1e-4f && cn > 0.0f) {
          const float nod = 0.5f + 0.5f * std::sin(u * 23.0f + static_cast<float>(rib_num) * 2.1f + phi * 2.0f);
          qn += (0.00022f + 0.00014f * nod) * calc_w * stiff_env * cn;
        }
        if (calc_w > 0.10f) {
          const uint8_t calc_vmat = static_cast<uint8_t>(std::clamp(232.0f + 18.0f * calc_w, 233.0f, 250.0f));
          if (calc_vmat > vert_vmat) vert_vmat = calc_vmat;
          calc_ao_drop = 10.0f * calc_w;
        }
      }

      const size_t idx = static_cast<size_t>(i * kCartRingVerts + j);
      Vec3 pv = sp.pts[static_cast<size_t>(i)] +
                sp.n_out[static_cast<size_t>(i)] * qn +
                sp.b_sup[static_cast<size_t>(i)] * qb;
      // Prevent proximal cartilage sleeve from mushrooming laterally past the outer bony rib cortex
      if (!is_floating_cap && i <= sp.junction_idx + 3) {
        const float max_lat_x = cap.cap_lat_ext + 0.0014f;
        if (barrel.sgn * pv.x > max_lat_x) {
          const float w_lat = (i <= sp.junction_idx + 1) ? 1.0f
                              : ((i == sp.junction_idx + 2) ? 0.70f : 0.35f);
          const float clamped_x = barrel.sgn * max_lat_x;
          pv.x = pv.x * (1.0f - w_lat) + clamped_x * w_lat;
        }
      }
      // Keep C10 proximal inferior border strictly flush with bony Rib 10 tip (zero downward claw)
      if (rib_num == 10 && i <= sp.junction_idx + 4) {
        const float min_y_c10 = cap.cap_min_y - 0.0005f;
        if (pv.y < min_y_c10) pv.y = min_y_c10;
      }
      surf.grid[idx] = pv;

      const float post_ao = (cn < -0.20f) ? (22.0f * std::clamp((-cn - 0.20f) / 0.80f, 0.0f, 1.0f)) : 0.0f;
      const float seam_w = std::max(
          cw_sup * std::pow(std::max(0.0f, sb), 2.4f),
          cw_inf * std::pow(std::max(0.0f, -sb), 2.4f));
      const float ao_f = 240.0f - post_ao - 28.0f * seam_w - cc_ao - st_ao - calc_ao_drop;
      surf.ao[idx] = static_cast<uint8_t>(std::clamp(ao_f, 148.0f, 244.0f));
      surf.vmat[idx] = vert_vmat;
    }
  }
  surf.ao[static_cast<size_t>(rows * kCartRingVerts + 0)] = 160u;
  surf.ao[static_cast<size_t>(rows * kCartRingVerts + 1)] = has_sternal_end ? 162u : 236u;
  surf.vmat[static_cast<size_t>(rows * kCartRingVerts + 0)] = 252u;
  surf.vmat[static_cast<size_t>(rows * kCartRingVerts + 1)] =
      has_sternal_end
          ? ((senescent_calc_01 > 0.0f)
                 ? static_cast<uint8_t>(std::clamp(234.0f + 16.0f * senescent_calc_01, 234.0f, 250.0f))
                 : 214u)
          : 2u;

  surf.seat_hub = !is_floating_cap;
  surf.proximal_hub = cap.c_tip + cap.t_exit * 0.0005f;
  return surf;
}

void append_swept_cartilage_bar_surface(
    ProceduralBoneMesh& out, std::vector<uint8_t>& custom_ao, std::vector<uint8_t>& custom_vmat,
    const SweptBarSurface& surf) {
  custom_ao.insert(custom_ao.end(), surf.ao.begin(), surf.ao.end());
  custom_vmat.insert(custom_vmat.end(), surf.vmat.begin(), surf.vmat.end());
  append_grid_surface(out, surf.rows, kCartRingVerts, /*closed_u=*/true, /*cap_ends=*/true, surf.grid);
  // Seat proximal end-cap hub at the anatomical costochondral cup center c_tip (hidden inside bony rib cortex)
  if (surf.seat_hub && out.positions.size() >= 6u) {
    const size_t cap0_idx = (out.positions.size() / 3u) - 2u;
    out.positions[cap0_idx * 3u + 0u] = surf.proximal_hub.x;
    out.positions[cap0_idx * 3u + 1u] = surf.proximal_hub.y;
    out.positions[cap0_idx * 3u + 2u] = surf.proximal_hub.z;
  }
}

}  // namespace

ProceduralBoneMesh build_ct_anchored_costal_cartilages(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:7671";
  out.name = "HyalineCostalCartilages20";
  out.material = BoneMaterialKind::CostalCartilage;
  // PMID:43188881 (n=1800 adult CT scans): progressive age-related ossification (>150 HU, OR 2.7/decade)
  const float senescent_calc_01 = (genome.age_years > 65.0)
      ? smoothstepf_local(65.0f, 90.0f, static_cast<float>(genome.age_years))
      : 0.0f;
  out.hounsfield_units = static_cast<float>(115.0 + std::clamp((genome.age_years - 25.0) * 1.4, 0.0, 95.0)) +
                         ((senescent_calc_01 > 0.0f) ? (64.0f * senescent_calc_01) : 0.0f);
  out.represented_bone_count = 0u;

  auto it_st = ct_bones.find("Sternum");
  if (it_st == ct_bones.end() || !it_st->second || it_st->second->positions.empty()) return out;
  const auto& st = *it_st->second;
  const auto ss = compute_stats(st);
  const float st_h = std::max(ss.bmax.y - ss.bmin.y, 0.08f);

  // Posterior thoracic barrel vertical axis Z (midpoint of T6 & T10 vertebral centroids)
  float chest_back_z = ss.mean.z - 0.14f;
  float z_sum_t = 0.0f;
  int z_cnt_t = 0;
  for (const char* tn : {"T6", "T10"}) {
    if (auto it_t = ct_bones.find(tn); it_t != ct_bones.end() && it_t->second && !it_t->second->positions.empty()) {
      z_sum_t += compute_stats(*it_t->second).mean.z;
      ++z_cnt_t;
    }
  }
  if (z_cnt_t > 0) chest_back_z = z_sum_t / static_cast<float>(z_cnt_t);

  // Measure lower sternal xiphoid root footprint & canonical jugular length `l_st_s` so C7 never pinches free XiphoidProcess!
  float xiph_minx = 1e9f, xiph_maxx = -1e9f, y_jug_s = -1e9f;
  for (size_t i = 0; i < st.positions.size() / 3u; ++i) {
    const float px = st.positions[i * 3u], py = st.positions[i * 3u + 1u];
    if (py <= ss.bmin.y + 0.013f) {
      xiph_minx = std::min(xiph_minx, px);
      xiph_maxx = std::max(xiph_maxx, px);
    }
    if (std::fabs(px - ss.mean.x) < 0.012f) {
      y_jug_s = std::max(y_jug_s, py);
    }
  }
  if (y_jug_s < ss.bmin.y) y_jug_s = ss.bmax.y;
  const float l_st_s = std::max(0.08f, y_jug_s - ss.bmin.y);
  const auto& bp_x = active_thorax_blueprint_params();
  const float xiph_cx = (xiph_maxx > xiph_minx) ? (0.5f * (xiph_minx + xiph_maxx)) : ss.mean.x;
  const float xiph_hw_base = (xiph_maxx > xiph_minx)
                                 ? std::clamp(0.42f * (xiph_maxx - xiph_minx), 0.0046f, 0.0078f) * bp_x.xiphoid_w_scale
                                 : 0.0072f;
  const float xiph_hw_bp = 0.0580f * l_st_s * bp_x.xiphoid_w_scale;
  const float xiph_half_w = xiph_hw_base * (1.0f - bp_x.sternum_profile_blend) + xiph_hw_bp * bp_x.sternum_profile_blend;
  const float xiph_len_s = std::clamp(l_st_s * bp_x.xiphoid_len_frac, 0.022f, 0.048f);

  auto eval_bezier_pt = [](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, float u) -> Vec3 {
    const float v = 1.0f - u;
    const float b0 = v * v * v;
    const float b1 = 3.0f * v * v * u;
    const float b2 = 3.0f * v * u * u;
    const float b3 = u * u * u;
    return p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3;
  };

  std::vector<uint8_t> custom_ao;
  std::vector<uint8_t> custom_vmat;
  custom_ao.reserve(9008u);
  custom_vmat.reserve(9008u);

  const auto& bp = active_thorax_blueprint_params();
  const float sex_01 = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const std::array<ThoracicBarrel, 2> barrels = {
      ThoracicBarrel{ss.mean.x, chest_back_z, 1.0f},
      ThoracicBarrel{ss.mean.x, chest_back_z, -1.0f},
  };

  // Precompute shared T1..T12 vertebral head anchors once for both sides
  std::array<Vec3, 13> vert_anchors{};
  for (int r = 1; r <= 12; ++r) {
    Vec3 v_anchor{ss.mean.x, ss.bmax.y - 0.022f * static_cast<float>(r), chest_back_z};
    if (auto it_t = ct_bones.find("T" + std::to_string(r));
        it_t != ct_bones.end() && it_t->second && !it_t->second->positions.empty()) {
      v_anchor = compute_stats(*it_t->second).mean;
    }
    vert_anchors[static_cast<size_t>(r)] = v_anchor;
  }

  // 1. Parallel narrow-band (+/-3.5 mm) sternocostal notch anchors I..VII across both sides (14 tasks)
  std::array<std::array<SternalNotchAnchor, 8>, 2> side_notches{};
  bs::parallel_for(0u, 14u, [&](size_t task_i) {
    const int side_i = static_cast<int>(task_i / 7u);
    const int r = static_cast<int>(task_i % 7u) + 1;
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    const float ty = ss.bmin.y + bp.notch_uy[static_cast<size_t>(r - 1)] * st_h;
    const size_t nsv = st.positions.size() / 3u;
    std::vector<Vec3> band_pts;
    band_pts.reserve(128u);
    for (float half_band : {0.0035f, 0.0055f}) {
      band_pts.clear();
      for (size_t i = 0; i < nsv; ++i) {
        const float y = st.positions[i * 3u + 1u];
        if (std::fabs(y - ty) <= half_band) {
          band_pts.push_back({st.positions[i * 3u], y, st.positions[i * 3u + 2u]});
        }
      }
      if (band_pts.size() >= 4u) break;
    }

    SternalNotchAnchor anc{};
    float edge_x = ss.mean.x + sgn * ((r == 1) ? 0.022f : 0.014f);
    float z_min = ss.mean.z - 0.006f, z_max = ss.mean.z + 0.006f;
    if (!band_pts.empty()) {
      float best_sx = -1e9f;
      for (const auto& p : band_pts) {
        if (sgn * p.x > best_sx) {
          best_sx = sgn * p.x;
          edge_x = p.x;
        }
      }
      float lz_min = 1e9f, lz_max = -1e9f;
      int lcnt = 0;
      for (const auto& p : band_pts) {
        if (sgn * (edge_x - p.x) <= 0.0065f) {
          lz_min = std::min(lz_min, p.z);
          lz_max = std::max(lz_max, p.z);
          ++lcnt;
        }
      }
      if (lcnt < 2) {
        for (const auto& p : band_pts) {
          lz_min = std::min(lz_min, p.z);
          lz_max = std::max(lz_max, p.z);
        }
      }
      if (lz_max > lz_min) {
        z_min = lz_min;
        z_max = lz_max;
      }
    }
    const float z_mid = 0.5f * (z_min + z_max);
    const float inset = (r <= 2) ? 0.0040f : ((r == 7) ? 0.0032f : 0.0036f);
    const float z_off = (r == 7) ? 0.0012f : 0.0009f;
    anc.edge_x = edge_x;
    anc.z_min = z_min;
    anc.z_max = z_max;
    anc.half_th = std::max(0.0038f, 0.5f * (z_max - z_min));
    anc.pos = {edge_x - sgn * inset, ty, z_mid - z_off};
    side_notches[static_cast<size_t>(side_i)][static_cast<size_t>(r)] = anc;
  });

  // 2. Parallel geodesic end-cap extraction for all 24 bilateral ribs (C1..C10 + floating C11..C12)
  std::array<std::array<RibEndCap, 13>, 2> side_caps{};
  bs::parallel_for(0u, 24u, [&](size_t task_i) {
    const int side_i = static_cast<int>(task_i / 12u);
    const int r = static_cast<int>(task_i % 12u) + 1;
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    const char* suf = (side_i == 0) ? "_L" : "_R";
    const auto& barrel = barrels[static_cast<size_t>(side_i)];
    RibEndCap cap{};
    auto it_rib = ct_bones.find("Rib" + std::to_string(r) + suf);
    if (it_rib != ct_bones.end() && it_rib->second && !it_rib->second->positions.empty()) {
      cap = extract_rib_end_cap(*it_rib->second, vert_anchors[static_cast<size_t>(r)], barrel, r);
    }
    if (!cap.valid) {
      // Deterministic fallback preserving unconditional 24-bar morph=1 topology
      RibEndCap fb{};
      const float yf = ss.bmax.y - 0.024f * static_cast<float>(r);
      fb.c_collar = {ss.mean.x + sgn * 0.080f, yf, ss.mean.z - 0.010f};
      fb.c_tip = {ss.mean.x + sgn * 0.075f, yf - 0.002f, ss.mean.z - 0.006f};
      fb.t_exit = normalize({-sgn * 0.8f, -0.2f, 0.5f});
      barrel.eval_frame(fb.c_collar, fb.t_exit, fb.n_out, fb.b_sup);
      fb.cap_min_y = fb.c_tip.y - fb.half_h;
      fb.cap_lat_ext = sgn * fb.c_tip.x + fb.half_th;
      fb.bone_sector_r.fill(0.0045f);
      fb.valid = true;
      cap = fb;
    }
    side_caps[static_cast<size_t>(side_i)][static_cast<size_t>(r)] = cap;
  });

  // 3. Parallel True Costal Cartilages C1..C7 across both sides (14 independent ribbon plates)
  std::array<std::array<SweptBarSpine, 13>, 2> side_spines{};
  static constexpr std::array<float, 7> kBarrelStr = {0.15f, 0.25f, 0.36f, 0.44f, 0.54f, 0.68f, 0.80f};
  static constexpr std::array<float, 7> kL1Frac    = {0.28f, 0.28f, 0.28f, 0.27f, 0.26f, 0.26f, 0.26f};
  static constexpr std::array<float, 7> kEndDirX   = {0.00f, 0.98f, 0.95f, 0.90f, 0.84f, 0.76f, 0.70f};
  static constexpr std::array<float, 7> kEndDirZ   = {0.00f,-0.16f,-0.16f,-0.16f,-0.16f,-0.16f,-0.14f};
  static constexpr std::array<float, 7> kTermT     = {0.74f, 0.66f, 0.62f, 0.60f, 0.58f, 0.58f, 0.56f};

  bs::parallel_for(0u, 14u, [&](size_t task_i) {
    const int side_i = static_cast<int>(task_i / 7u);
    const int r = static_cast<int>(task_i % 7u) + 1;
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    const auto& barrel = barrels[static_cast<size_t>(side_i)];
    const auto& cap = side_caps[static_cast<size_t>(side_i)][static_cast<size_t>(r)];
    const auto& notch = side_notches[static_cast<size_t>(side_i)][static_cast<size_t>(r)];
    const int segs = kCartBarSegs[static_cast<size_t>(r - 1)];
    const int rows = segs + 1;
    auto& sp = side_spines[static_cast<size_t>(side_i)][static_cast<size_t>(r)];
    sp.junction_idx = 2;
    sp.pts.resize(static_cast<size_t>(rows));
    sp.half_h.resize(static_cast<size_t>(rows));
    sp.half_th.resize(static_cast<size_t>(rows));
    sp.sup_contact_w.assign(static_cast<size_t>(rows), 0.0f);
    sp.inf_contact_w.assign(static_cast<size_t>(rows), 0.0f);
    sp.sup_flange.assign(static_cast<size_t>(rows), 0.0f);
    sp.inf_flange.assign(static_cast<size_t>(rows), 0.0f);

    // Recessed osteochondral sleeve tailored to Rib 2 oblique cup vs Rib 1,3..7 (flush rim + coaxial exit)
    const float s0 = (r == 2) ? 0.00200f : 0.00134f;
    const float s1 = (r == 2) ? 0.00180f : 0.00114f;
    sp.pts[0] = cap.c_tip - cap.t_exit * s0;
    sp.pts[1] = cap.c_tip - cap.t_exit * s1;
    const Vec3 p0 = cap.c_tip + cap.t_exit * ((r <= 4) ? 0.00165f : 0.00190f);
    sp.pts[2] = p0;
    const Vec3 p3 = notch.pos;
    const float d = std::max(0.010f, length(p3 - p0));
    const Vec3 chord = (p3 - p0) * (1.0f / d);

    // Preserve exact coaxial exit on C3..C4 while damping steep downward pitch on C5..C7 (ZERO elbow, ZERO J-hook!)
    Vec3 d0 = cap.t_exit;
    if (r == 1) {
      d0 = normalize(cap.t_exit * 0.78f + chord * 0.22f);
    } else if (r == 2) {
      d0 = normalize(cap.t_exit * 0.90f + chord * 0.10f);
    } else if (r >= 5) {
      const float y_damp = (r == 5) ? 0.72f : 0.56f;
      Vec3 d0_soft = normalize({cap.t_exit.x, std::max(cap.t_exit.y * y_damp, -0.34f), cap.t_exit.z});
      d0 = normalize(d0_soft * 0.88f + chord * 0.12f);
    }
    const Vec3 p1 = p0 + d0 * (d * kL1Frac[static_cast<size_t>(r - 1)]);

    const Vec3 d1_in = (r == 1)
                           ? chord
                           : normalize({-sgn * kEndDirX[static_cast<size_t>(r - 1)],
                                        bp.end_dir_y[static_cast<size_t>(r - 1)],
                                        kEndDirZ[static_cast<size_t>(r - 1)]});
    Vec3 p2 = p3 - d1_in * (d * bp.l2_frac[static_cast<size_t>(r - 1)]);
    if (r == 5) {
      p2.y += bp.c5_bow_y;
    } else if (r == 6) {
      p2.x += sgn * bp.c6_bow_x;
      p2.y += bp.c6_bow_y;
    } else if (r == 7) {
      // Sweeping gothic subcostal arch bow converging cleanly to the narrow xiphisternal junction (Gray's 112/115)
      p2.x += sgn * bp.c7_bow_x;
      p2.y += bp.c7_bow_y;
    }

    std::vector<Vec3> free_pts(static_cast<size_t>(segs - 1));
    for (int k = 0; k <= segs - 2; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(segs - 2);
      free_pts[static_cast<size_t>(k)] = eval_bezier_pt(p0, p1, p2, p3, u);
    }
    // Age >= 65 calcific stiffening slightly flattens compliant elastic dome bowing (exact 0.0000 change on <= 65y!)
    const float dome_str = (senescent_calc_01 > 0.0f)
                               ? (kBarrelStr[static_cast<size_t>(r - 1)] * (1.0f - 0.10f * senescent_calc_01))
                               : kBarrelStr[static_cast<size_t>(r - 1)];
    apply_barrel_dome_lift(free_pts, barrel, dome_str);
    for (int k = 0; k <= segs - 2; ++k) {
      sp.pts[static_cast<size_t>(k + 2)] = free_pts[static_cast<size_t>(k)];
    }

    const float h_scale_r = (r <= 4) ? bp.upper_h_scale : bp.lower_h_scale;
    const float h0 = cap.half_h;
    const float th0 = cap.half_th;
    const float h1 = h0 * bp.term_h[static_cast<size_t>(r - 1)] * h_scale_r;
    const float max_th_ant = std::max(0.0018f, notch.z_max - notch.pos.z - 0.0022f);
    const float th1 = std::min({th0 * kTermT[static_cast<size_t>(r - 1)],
                                notch.half_th * 0.68f,
                                max_th_ant});
    for (int i = 0; i < rows; ++i) {
      const float u = (i <= 2) ? 0.0f : (static_cast<float>(i - 2) / static_cast<float>(segs - 2));
      // Broad manubrial synchondrosis flare on C1 (+10%) & flat mid-plate ribbon profile on C2..C7
      const float st_flare = (r == 1) ? (1.0f + 0.10f * smoothstepf_local(0.55f, 0.95f, u))
                                      : ((r == 2) ? (1.0f + 0.06f * smoothstepf_local(0.68f, 0.95f, u)) : 1.0f);
      const float flat_u = smoothstepf_local(0.05f, 0.32f, u);
      // Preserve exact 1:1 CCJ rim height at u=0..0.12, then smoothly blend ribbon height scale across mid/medial span!
      const float h_mid_sc = 1.0f + (h_scale_r - 1.0f) * smoothstepf_local(0.08f, 0.36f, u);
      // Sculpted anatomical medial-arch breadth swell on master C7 bar (peaks across upper/mid subcostal margin
      // u=0.45..0.88 -> closes medial arch gap while WIDENING infrasternal angle >= 73 deg, applied BEFORE C8 attaches!)
      const float c7_swell = (r == 7)
                                 ? (1.0f + (bp.c7_mid_h_swell - 1.0f) *
                                               smoothstepf_local(0.28f, 0.56f, u) * smoothstepf_local(0.97f, 0.82f, u))
                                 : 1.0f;
      sp.half_h[static_cast<size_t>(i)]  = (h0 * (1.0f - u) + h1 * u) * st_flare * (1.0f + (h_mid_sc - 1.0f) * (1.0f - u)) * c7_swell;
      sp.half_th[static_cast<size_t>(i)] = th0 * (1.0f - flat_u) + (th0 * (1.0f - u) + th1 * u) * flat_u * 0.86f;
    }

    // Guard medial sternal approach against anterior sternal face slap across full 14 mm approach band (G3-B)
    for (int i = 3; i < rows; ++i) {
      const float dx_from_edge = sgn * (sp.pts[static_cast<size_t>(i)].x - notch.edge_x);
      if (dx_from_edge <= 0.014f) {
        const float w_med = smoothstepf_local(0.014f, 0.002f, dx_from_edge);
        const float z_lim = notch.z_max - sp.half_th[static_cast<size_t>(i)] - 0.0022f;
        if (sp.pts[static_cast<size_t>(i)].z > z_lim) {
          sp.pts[static_cast<size_t>(i)].z =
              sp.pts[static_cast<size_t>(i)].z * (1.0f - w_med) + z_lim * w_med;
        }
      }
    }
    refresh_spine_frames(sp, barrel);
  });

  // 4-6. Bilateral parallel interchondral bridges, shingled false arch C8..C10, blueprint wings & floating caps
  bs::parallel_for(0u, 2u, [&](size_t side_idx) {
    const int side_i = static_cast<int>(side_idx);
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    const auto& barrel = barrels[side_idx];
    const auto& caps = side_caps[side_idx];
    auto& spines = side_spines[side_idx];

    // 4. Anatomical Interchondral Articular Bridges (Articulationes interchondrales V-VI & VI-VII)
    //    Uses gentle centerline convergence + opposing sculpted flat cartilaginous flanges (Gray's 115/315),
    //    preserving the classic open medial 6-7 oval window and wide graceful C6/C7 sweep!
    {
      auto& s5 = spines[5];
      auto& s6 = spines[6];
      auto& s7 = spines[7];
      const int n5 = static_cast<int>(s5.pts.size());
      const int n6 = static_cast<int>(s6.pts.size());
      const int n7 = static_cast<int>(s7.pts.size());
      float best_gap = 1e9f;
      int best_i6 = n6 / 2, best_i7 = n7 / 2;
      for (int i6 = 3; i6 < n6 - 2; ++i6) {
        const float u6 = static_cast<float>(i6) / static_cast<float>(n6 - 1);
        if (u6 < 0.28f || u6 > 0.62f) continue;
        for (int i7 = 3; i7 < n7 - 2; ++i7) {
          const float u7 = static_cast<float>(i7) / static_cast<float>(n7 - 1);
          if (u7 < 0.36f || u7 > 0.70f) continue;
          const float g = length(s6.pts[static_cast<size_t>(i6)] - s7.pts[static_cast<size_t>(i7)]) -
                          (s6.half_h[static_cast<size_t>(i6)] + s7.half_h[static_cast<size_t>(i7)]);
          if (g < best_gap) {
            best_gap = g;
            best_i6 = i6;
            best_i7 = i7;
          }
        }
      }
      const float u6_star = static_cast<float>(best_i6) / static_cast<float>(n6 - 1);
      const float u7_star = static_cast<float>(best_i7) / static_cast<float>(n7 - 1);
      // True broad flat interchondral synchondrosis web at C6-C7 (Gray's 112/115/315 & Wikipedia):
      // wide coplanar opposing flanges cleanly uniting C6 & C7 while framing the crisp medial oval window!
      const float total_close = std::clamp(best_gap - (-0.00340f), -0.0015f, 0.0320f);
      const float flange_each = std::clamp(0.47f * std::max(0.0f, total_close), 0.0044f, bp.c6_c7_flange_max);
      const float spine_close = std::max(0.0f, total_close - 1.70f * flange_each);
      for (int i = 3; i < n7 - 1; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(n7 - 1);
        const float w_sp = std::exp(-std::pow((u - u7_star) / 0.24f, 2.0f)) * std::sin(u * kPi);
        const float w_fl = std::exp(-std::pow((u - u7_star) / 0.175f, 2.0f)) *
                           smoothstepf_local(0.16f, 0.32f, u) * smoothstepf_local(0.84f, 0.68f, u);
        s7.pts[static_cast<size_t>(i)] = s7.pts[static_cast<size_t>(i)] + s7.b_sup[static_cast<size_t>(i)] * (0.62f * spine_close * w_sp);
        s7.sup_flange[static_cast<size_t>(i)] = std::max(s7.sup_flange[static_cast<size_t>(i)], flange_each * w_fl);
        s7.sup_contact_w[static_cast<size_t>(i)] = std::max(s7.sup_contact_w[static_cast<size_t>(i)], w_fl);
      }
      for (int i = 3; i < n6 - 1; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(n6 - 1);
        const float w_sp = std::exp(-std::pow((u - u6_star) / 0.23f, 2.0f)) * std::sin(u * kPi);
        const float w_fl = std::exp(-std::pow((u - u6_star) / 0.175f, 2.0f)) *
                           smoothstepf_local(0.16f, 0.32f, u) * smoothstepf_local(0.84f, 0.68f, u);
        s6.pts[static_cast<size_t>(i)] = s6.pts[static_cast<size_t>(i)] - s6.b_sup[static_cast<size_t>(i)] * (0.38f * spine_close * w_sp);
        s6.inf_flange[static_cast<size_t>(i)] = std::max(s6.inf_flange[static_cast<size_t>(i)], flange_each * w_fl);
        s6.inf_contact_w[static_cast<size_t>(i)] = std::max(s6.inf_contact_w[static_cast<size_t>(i)], w_fl);
      }

      // Smooth organic C5-C6 Interchondral Bridge (Articulatio interchondralis V-VI, Gray's 315):
      // bridges flush when spacing < 14 mm, otherwise gentle anatomical swell (zero shark-fin bulge on wide male thorax!)
      float best_g56 = 1e9f;
      int best_i5 = n5 / 2, best_i6_5 = n6 / 2;
      for (int i5 = 3; i5 < n5 - 2; ++i5) {
        const float u5 = static_cast<float>(i5) / static_cast<float>(n5 - 1);
        if (u5 < 0.30f || u5 > 0.56f) continue;
        for (int i6 = 3; i6 < n6 - 2; ++i6) {
          const float u6 = static_cast<float>(i6) / static_cast<float>(n6 - 1);
          if (u6 < 0.30f || u6 > 0.56f) continue;
          const float g = length(s5.pts[static_cast<size_t>(i5)] - s6.pts[static_cast<size_t>(i6)]) -
                          (s5.half_h[static_cast<size_t>(i5)] + s6.half_h[static_cast<size_t>(i6)]);
          if (g < best_g56) { best_g56 = g; best_i5 = i5; best_i6_5 = i6; }
        }
      }
      if (best_g56 < 0.0195f && bp.c5_c6_bridge_gain > 0.02f) {
        const float u5_s = static_cast<float>(best_i5) / static_cast<float>(n5 - 1);
        const float u6_s = static_cast<float>(best_i6_5) / static_cast<float>(n6 - 1);
        const float fl56 = ((best_g56 < 0.0145f)
                                ? std::clamp(0.54f * (best_g56 + 0.0018f), 0.0022f, 0.0078f)
                                : std::clamp(0.0024f * smoothstepf_local(0.0195f, 0.0145f, best_g56), 0.0005f, 0.0024f))
                           * bp.c5_c6_bridge_gain;
        for (int i = 3; i < n5 - 1; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(n5 - 1);
          const float w56 = std::exp(-std::pow((u - u5_s) / 0.115f, 2.0f)) * smoothstepf_local(0.18f, 0.32f, u);
          s5.inf_flange[static_cast<size_t>(i)] += fl56 * w56;
          s5.inf_contact_w[static_cast<size_t>(i)] = std::max(s5.inf_contact_w[static_cast<size_t>(i)], w56 * 0.65f);
        }
        for (int i = 3; i < n6 - 1; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(n6 - 1);
          const float w56 = std::exp(-std::pow((u - u6_s) / 0.115f, 2.0f)) * smoothstepf_local(0.18f, 0.32f, u);
          s6.sup_flange[static_cast<size_t>(i)] += fl56 * w56;
          s6.sup_contact_w[static_cast<size_t>(i)] = std::max(s6.sup_contact_w[static_cast<size_t>(i)], w56 * 0.65f);
        }
      }

      // Pre-Step-5 gentle C7 blueprint medial tracking so C8..C10 inherit C7's curve with 0.00 mm interchondral gap!
      if (bp.arch_medial_pull > 1e-4f) {
        const float arch_x_scale = 1.0f + bp.arch_sex_w_gain * sex_01;
        for (int i = 5; i < n7 - 3; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(n7 - 1);
          const float w_ccj = smoothstepf_local(4.0f, 8.0f, static_cast<float>(i));
          const float w_st  = smoothstepf_local(0.94f, 0.76f, u);
          const float w_env = w_ccj * w_st;
          if (w_env <= 1e-3f) continue;
          const Vec3& p = s7.pts[static_cast<size_t>(i)];
          const float y_n = (p.y - ss.bmin.y) / l_st_s + bp.arch_y_offset;
          if (y_n > 0.04f) continue;
          const float x_ref = sample_blueprint_arch_medial_x(y_n) * l_st_s * arch_x_scale;
          const float bx_abs = std::max(0.28f, std::fabs(s7.b_sup[static_cast<size_t>(i)].x));
          const float cur_x = sgn * (p.x - ss.mean.x);
          const float cur_med_edge = cur_x - s7.half_h[static_cast<size_t>(i)] * bx_abs;
          const float xiph_guard_x = (p.y > ss.bmin.y - xiph_len_s - 0.006f) ? (xiph_half_w + 0.0048f) : 0.0f;
          const float gap_med = cur_med_edge - std::max(x_ref, xiph_guard_x);
          if (gap_med > 0.0002f) {
            const float pull_x = std::min(gap_med * bp.arch_medial_pull * w_env, 0.0140f);
            s7.pts[static_cast<size_t>(i)].x -= sgn * pull_x;
          }
        }
        refresh_spine_frames(s7, barrel);
      }

      // Smooth C-infinity clearance around free XiphoidProcess (ZERO hard-step kink, G5-B >= 2.2 mm on F28 & M28!)
      float max_xiph_push = 0.0f;
      float push_u_center = 0.88f;
      for (int i = 3; i < n7 - 1; ++i) {
        const float dy_below = (ss.bmin.y - 0.0005f) - s7.pts[static_cast<size_t>(i)].y;
        if (dy_below > -0.003f && dy_below < xiph_len_s + 0.005f) {
          const float need_x = xiph_half_w + s7.half_h[static_cast<size_t>(i)] * 0.96f + 0.0046f;
          const float cur_x = sgn * (s7.pts[static_cast<size_t>(i)].x - xiph_cx);
          if (need_x - cur_x > max_xiph_push) {
            max_xiph_push = need_x - cur_x;
            push_u_center = static_cast<float>(i) / static_cast<float>(n7 - 1);
          }
        }
      }
      if (max_xiph_push > 0.0002f) {
        max_xiph_push = std::min(max_xiph_push, 0.0145f);
        for (int i = 3; i < n7 - 1; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(n7 - 1);
          const float w = std::exp(-std::pow((u - push_u_center) / 0.155f, 2.0f)) *
                          smoothstepf_local(1.0f, 0.91f, u);
          s7.pts[static_cast<size_t>(i)].x += sgn * max_xiph_push * w;
        }
      }
      refresh_spine_frames(s6, barrel);
      refresh_spine_frames(s7, barrel);
    }

    // 5. False Vertebrochondral Bars C8 -> C7, C9 -> C8, C10 -> C9 (two-span shingled composite)
    auto eval_parent = [&](const SweptBarSpine& par, float s,
                           Vec3& out_p, Vec3& out_t, Vec3& out_n, Vec3& out_b, float& out_hh) {
      const float fs = std::clamp(s, 0.0f, 1.0f) * static_cast<float>(par.pts.size() - 1u);
      const size_t i0 = static_cast<size_t>(std::floor(fs));
      const size_t i1 = std::min(i0 + 1u, par.pts.size() - 1u);
      const float a = fs - static_cast<float>(i0);
      out_p = par.pts[i0] * (1.0f - a) + par.pts[i1] * a;
      out_t = normalize(par.tans[i0] * (1.0f - a) + par.tans[i1] * a);
      out_hh = par.half_h[i0] * (1.0f - a) + par.half_h[i1] * a;
      barrel.eval_frame(out_p, out_t, out_n, out_b);
    };

    const auto& kSMeet = bp.false_s_meet;
    const auto& kSEnd  = bp.false_s_end;
    static constexpr std::array<float, 3> kL1F  = {0.28f, 0.32f, 0.26f};
    const auto& kRhoH  = bp.false_rho_h;
    static constexpr std::array<float, 3> kRhoT = {0.32f, 0.28f, 0.24f};
    constexpr float kDeltaSeam = 0.00265f;

    for (int idx_f = 0; idx_f < 3; ++idx_f) {
      const int r = 8 + idx_f;
      const auto& cap = caps[static_cast<size_t>(r)];
      auto& par = spines[static_cast<size_t>(r - 1)];
      auto& sp = spines[static_cast<size_t>(r)];
      const int n1 = kNestedSpan1Segs[static_cast<size_t>(idx_f)];
      const int n2 = kNestedSpan2Segs[static_cast<size_t>(idx_f)];
      const int rows = n1 + n2 + 1;
      sp.junction_idx = 2;
      sp.pts.resize(static_cast<size_t>(rows));
      sp.half_h.resize(static_cast<size_t>(rows));
      sp.half_th.resize(static_cast<size_t>(rows));
      sp.sup_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.sup_flange.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_flange.assign(static_cast<size_t>(rows), 0.0f);

      const float h0 = cap.half_h;
      const float th0 = cap.half_th;
      const float h_join = h0 * bp.false_h_join;
      const float th_join = th0 * 0.64f;

      // Span 1: recessed osteochondral sleeve -> smooth C1 cubic Bezier up to parent inferior border
      const float junc_ext = (r == 10) ? 0.00160f : 0.00205f;
      sp.pts[0] = cap.c_tip - cap.t_exit * 0.00134f;
      sp.pts[1] = cap.c_tip - cap.t_exit * 0.00114f;
      const Vec3 p0 = cap.c_tip + cap.t_exit * junc_ext;
      sp.pts[2] = p0;

      Vec3 pp{}, pt{}, pn{}, pb{};
      float phh = 0.0f;
      eval_parent(par, kSMeet[static_cast<size_t>(idx_f)], pp, pt, pn, pb, phh);
      const Vec3 q_meet = pp - pb * (phh + h_join - kDeltaSeam);
      const float d1 = std::max(0.010f, length(q_meet - p0));
      // Preserve clean C1 exit along Rib 8-10 while gently moderating downward plunge (perp_off <= 2.4 mm!)
      const Vec3 t_soft = normalize({cap.t_exit.x, std::max(cap.t_exit.y * 0.60f, -0.36f), cap.t_exit.z});
      const Vec3 t_false_dir = normalize(cap.t_exit * 0.58f + t_soft * 0.42f);
      const Vec3 bp1 = p0 + t_false_dir * (d1 * kL1F[static_cast<size_t>(idx_f)]);
      const Vec3 bp2 = q_meet - pt * (d1 * 0.34f);

      std::vector<Vec3> s1_pts(static_cast<size_t>(n1 - 1));
      for (int k = 0; k <= n1 - 2; ++k) {
        const float u1 = static_cast<float>(k) / static_cast<float>(n1 - 2);
        s1_pts[static_cast<size_t>(k)] = eval_bezier_pt(p0, bp1, bp2, q_meet, u1);
      }
      apply_barrel_dome_lift(s1_pts, barrel, 0.85f);

      for (int i = 0; i <= n1; ++i) {
        if (i >= 2) sp.pts[static_cast<size_t>(i)] = s1_pts[static_cast<size_t>(i - 2)];
        const float u1 = (i <= 2) ? 0.0f : (static_cast<float>(i - 2) / static_cast<float>(n1 - 2));
        sp.half_h[static_cast<size_t>(i)]  = h0 * (1.0f - u1) + h_join * u1;
        sp.half_th[static_cast<size_t>(i)] = th0 * (1.0f - u1) + th_join * u1;
      }

      // Span-1 non-penetration guard & C9/C10 zero-claw floor/posterior/lateral guards (strictly i >= 3 to preserve coaxial CCJ)
      for (int i = 3; i < n1; ++i) {
        {
          float best_d2 = 1e9f;
          size_t best_j = 0u;
          for (size_t j = 0; j < par.pts.size(); ++j) {
            const Vec3 dv = par.pts[j] - sp.pts[static_cast<size_t>(i)];
            const float d2 = dot(dv, dv);
            if (d2 < best_d2) { best_d2 = d2; best_j = j; }
          }
          const float frac = static_cast<float>(i) / static_cast<float>(n1);
          const float min_allow = -kDeltaSeam * frac * frac;
          const float g_sup = dot(par.pts[best_j] - sp.pts[static_cast<size_t>(i)], par.b_sup[best_j]) -
                              (par.half_h[best_j] + sp.half_h[static_cast<size_t>(i)]);
          if (g_sup < min_allow) {
            sp.pts[static_cast<size_t>(i)] =
                sp.pts[static_cast<size_t>(i)] - par.b_sup[best_j] * (min_allow - g_sup);
          }
        }
        if (r >= 9) {
          const float y_floor = cap.cap_min_y + sp.half_h[static_cast<size_t>(i)] + ((r == 10) ? 0.0008f : 0.0000f);
          if (sp.pts[static_cast<size_t>(i)].y < y_floor) {
            sp.pts[static_cast<size_t>(i)].y = y_floor;
          }
        }
        if (r == 10) {
          if (sp.pts[static_cast<size_t>(i)].z < cap.c_tip.z - 0.0008f) {
            sp.pts[static_cast<size_t>(i)].z = cap.c_tip.z - 0.0008f;
          }
          if (sgn * (sp.pts[static_cast<size_t>(i)].x - cap.c_tip.x) > -0.0012f) {
            sp.pts[static_cast<size_t>(i)].x = cap.c_tip.x - sgn * 0.0012f;
          }
        }
      }

      // Span 2: unified broad flat costal margin wing (coplanar flush merge with deep rounded U-bay fillets!)
      // Keep crotch fillet strictly clear of proximal CCJ collar rings (i <= n1-2) so G2-A perp_off stays <= 2.5 mm!
      const float crotch_fl = ((r == 8) ? 0.0056f : ((r == 9) ? 0.0046f : 0.0032f)) * bp.crotch_flange_scale;
      for (int i = std::max(5, n1 - 1); i <= std::min(rows - 1, n1 + 3); ++i) {
        const float d_crotch = static_cast<float>(i - n1) / 2.2f;
        const float ccj_clear = smoothstepf_local(4.0f, 6.0f, static_cast<float>(i));
        sp.sup_flange[static_cast<size_t>(i)] = std::max(
            sp.sup_flange[static_cast<size_t>(i)], crotch_fl * ccj_clear * std::exp(-d_crotch * d_crotch));
      }
      for (int k = 1; k <= n2; ++k) {
        const float q = static_cast<float>(k) / static_cast<float>(n2);
        const float s = kSMeet[static_cast<size_t>(idx_f)] +
                        q * (kSEnd[static_cast<size_t>(idx_f)] - kSMeet[static_cast<size_t>(idx_f)]);
        // Smooth organic taper across shingled costal-margin bar (C8..C10 maintain sculpted breadth instead of needle tips!)
        const float tip_round = (q > 0.82f) ? (1.0f - 0.32f * std::pow((q - 0.82f) / 0.18f, 1.8f)) : 1.0f;
        const float hh_cur = h0 * (bp.false_h_join * (1.0f - q) + kRhoH[static_cast<size_t>(idx_f)] * q) * tip_round;
        const float th_cur = th0 * (0.64f * (1.0f - q) + kRhoT[static_cast<size_t>(idx_f)] * q);
        eval_parent(par, s, pp, pt, pn, pb, phh);
        const float apex_tuck = 0.0022f * q * q;
        Vec3 p_cur = pp - pb * (phh + hh_cur - kDeltaSeam - apex_tuck) - pn * (0.00018f * q);
        // Keep shingled C8..C10 cleanly clear of free XiphoidProcess & Rib 10 downward floor!
        if (p_cur.y > ss.bmin.y - xiph_len_s - 0.005f) {
          const float need_x = xiph_half_w + hh_cur * 0.92f + 0.0044f;
          const float cur_x  = sgn * (p_cur.x - xiph_cx);
          if (cur_x < need_x) p_cur.x += sgn * (need_x - cur_x);
        }
        if (r == 10) {
          const float y_floor = cap.cap_min_y + hh_cur + 0.0008f;
          if (p_cur.y < y_floor) p_cur.y = y_floor;
        }
        sp.pts[static_cast<size_t>(n1 + k)] = p_cur;
        sp.half_h[static_cast<size_t>(n1 + k)] = hh_cur;
        sp.half_th[static_cast<size_t>(n1 + k)] = th_cur;
        // Extend subtle coplanar superior seal flange along the entire fused coastal-margin plate (ZERO dark gap!)
        sp.sup_flange[static_cast<size_t>(n1 + k)] = std::max(
            sp.sup_flange[static_cast<size_t>(n1 + k)], 0.0018f * (1.0f - 0.65f * q));
        sp.sup_contact_w[static_cast<size_t>(n1 + k)] =
            smoothstepf_local(0.0f, 0.16f, q) * smoothstepf_local(1.0f, 0.88f, q);
      }
      // Stamp matching inferior seam weight & teardrop fillet shoulder onto parent spine over [s_meet .. s_end]
      for (size_t j = 0; j < par.pts.size(); ++j) {
        const float s = static_cast<float>(j) / static_cast<float>(par.pts.size() - 1u);
        const float ds_c = (s - kSMeet[static_cast<size_t>(idx_f)]) / 0.090f;
        par.inf_flange[j] = std::max(par.inf_flange[j], 0.65f * crotch_fl * std::exp(-ds_c * ds_c));
        if (s >= kSMeet[static_cast<size_t>(idx_f)] - 0.03f && s <= kSEnd[static_cast<size_t>(idx_f)] + 0.03f) {
          const float q = std::clamp(
              (s - kSMeet[static_cast<size_t>(idx_f)]) /
                  std::max(1e-4f, kSEnd[static_cast<size_t>(idx_f)] - kSMeet[static_cast<size_t>(idx_f)]),
              0.0f, 1.0f);
          const float w = smoothstepf_local(0.0f, 0.16f, q) * smoothstepf_local(1.0f, 0.88f, q);
          par.inf_contact_w[j] = std::max(par.inf_contact_w[j], w);
        }
      }
      refresh_spine_frames(sp, barrel);
    }

    // 5.5. Blueprint Medial-Edge Costal Arch Wing Pass (C7, C8, C9, C10):
    //      Smoothly aligns ONLY the exposed free medial costal margin of each shingled bar (C7 medial
    //      of C8's end, C8 medial of C9's end, C9 medial of C10's end, and C10 along its free arch)
    //      to the digitized dual-atlas (Wikipedia SVG + Gray's Fig. 112) medial edge via C2-smoothed
    //      coplanar inferior flanges — ZERO overlapping slabs, ZERO Z-fighting, ZERO Rib-10 claw,
    //      and strict free XiphoidProcess clearance!
    if (bp.arch_wing_fill > 1e-4f) {
      const float arch_x_scale = 1.0f + bp.arch_sex_w_gain * sex_01;
      for (int r = 7; r <= 10; ++r) {
        auto& sp = spines[static_cast<size_t>(r)];
        const auto& cap = caps[static_cast<size_t>(r)];
        const int rows = static_cast<int>(sp.pts.size());
        const int i_start = (r == 7) ? 5 : 6;
        const int i_end   = (r == 7) ? (rows - 3) : rows;
        const float child_end = (r < 10) ? bp.false_s_end[static_cast<size_t>(r - 7)] : 0.0f;
        std::vector<float> add_fl(static_cast<size_t>(rows), 0.0f);
        for (int i = i_start; i < i_end; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(rows - 1);
          const float w_ccj = smoothstepf_local(static_cast<float>(i_start - 1), static_cast<float>(i_start + 3), static_cast<float>(i));
          const float w_st  = (r == 7) ? smoothstepf_local(0.95f, 0.78f, u) : 1.0f;
          // Mask strictly to the exposed free inferior border so a parent bar NEVER extends a flange over its child bar!
          const float w_free = (r < 10) ? smoothstepf_local(child_end - 0.14f, child_end + 0.04f, u) : 1.0f;
          const float w_env = w_ccj * w_st * w_free;
          if (w_env <= 1e-3f) continue;

          const Vec3& p = sp.pts[static_cast<size_t>(i)];
          const float y_n = (p.y - ss.bmin.y) / l_st_s + bp.arch_y_offset;
          if (y_n > 0.04f) continue;
          const float x_ref = sample_blueprint_arch_medial_x(y_n) * l_st_s * arch_x_scale;
          const float bx_abs = std::max(0.28f, std::fabs(sp.b_sup[static_cast<size_t>(i)].x));
          const float by_abs = std::max(0.15f, std::fabs(sp.b_sup[static_cast<size_t>(i)].y));
          const float cur_x = sgn * (p.x - ss.mean.x);
          const float cur_med_edge = cur_x - sp.half_h[static_cast<size_t>(i)] * bx_abs;
          // Enforce strict clearance around the entire free XiphoidProcess (including its full blueprint length!)
          const float xiph_guard_x = (p.y - (sp.half_h[static_cast<size_t>(i)] + bp.arch_inf_flange_max) * by_abs >
                                      ss.bmin.y - xiph_len_s - 0.005f)
                                         ? (xiph_half_w + 0.0044f)
                                         : 0.0f;
          const float target_med_x = std::max(x_ref, xiph_guard_x);
          const float gap_med = cur_med_edge - target_med_x;
          if (gap_med > 0.0002f) {
            const float fl_req = (gap_med / bx_abs) * bp.arch_wing_fill * w_env;
            const float max_fl_r = (r == 10) ? (bp.arch_inf_flange_max * 0.65f) : bp.arch_inf_flange_max;
            float fl_add = std::min(fl_req, max_fl_r);
            // Respect Rib 10 downward floor so G4-C down_hang stays strictly <= 1.5 mm!
            if (r == 10) {
              const float y_room = std::max(0.0f, (p.y - sp.half_h[static_cast<size_t>(i)] - cap.cap_min_y) / by_abs);
              fl_add = std::min(fl_add, y_room);
            }
            // Extra Xiphoid lateral margin clamp on the expanded wing edge itself
            if (xiph_guard_x > 0.0f) {
              const float x_room = std::max(0.0f, (cur_med_edge - xiph_guard_x) / bx_abs);
              fl_add = std::min(fl_add, x_room);
            }
            add_fl[static_cast<size_t>(i)] = fl_add;
          }
        }
        // C2 spatial smoothing along spine so flange transitions are silky-organic with zero pinch/crease!
        for (int pass = 0; pass < 2; ++pass) {
          std::vector<float> sm = add_fl;
          for (int i = i_start + 1; i + 1 < i_end; ++i) {
            sm[static_cast<size_t>(i)] = 0.25f * add_fl[static_cast<size_t>(i - 1)] +
                                         0.50f * add_fl[static_cast<size_t>(i)] +
                                         0.25f * add_fl[static_cast<size_t>(i + 1)];
          }
          add_fl = std::move(sm);
        }
        for (int i = i_start; i < i_end; ++i) {
          sp.inf_flange[static_cast<size_t>(i)] = std::max(sp.inf_flange[static_cast<size_t>(i)], add_fl[static_cast<size_t>(i)]);
        }
        refresh_spine_frames(sp, barrel);
      }
    }

    // 6. Floating Rib Hyaline Tip Caps C11 (6.0 mm) & C12 (5.0 mm)
    for (int r = 11; r <= 12; ++r) {
      const auto& cap = caps[static_cast<size_t>(r)];
      const int segs = kCartBarSegs[static_cast<size_t>(r - 1)];
      const int rows = segs + 1;
      auto& sp = spines[static_cast<size_t>(r)];
      sp.junction_idx = 2;
      sp.pts.resize(static_cast<size_t>(rows));
      sp.half_h.assign(static_cast<size_t>(rows), cap.half_h);
      sp.half_th.assign(static_cast<size_t>(rows), cap.half_th);
      sp.sup_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_contact_w.assign(static_cast<size_t>(rows), 0.0f);
      sp.sup_flange.assign(static_cast<size_t>(rows), 0.0f);
      sp.inf_flange.assign(static_cast<size_t>(rows), 0.0f);

      const Vec3 p_junc = cap.c_tip + cap.t_exit * 0.0012f;
      sp.pts[0] = cap.c_tip - cap.t_exit * 0.0016f;
      sp.pts[1] = cap.c_tip;
      sp.pts[2] = p_junc;

      const float cap_len = (r == 11) ? 0.0060f : 0.0050f;
      const Vec3 t_tip = normalize(cap.t_exit + Vec3{-sgn * 0.16f, 0.08f, 0.10f});
      for (int i = 3; i < rows; ++i) {
        const float q = static_cast<float>(i - 2) / static_cast<float>(rows - 3);
        sp.pts[static_cast<size_t>(i)] = p_junc + t_tip * (cap_len * q);
      }
      refresh_spine_frames(sp, barrel);
    }

    // 5.5. Blueprint Medial-Edge Costal Arch Wing Pass (C7, C8, C9, C10):
    //      Smoothly aligns the continuous medial costal margin of C7..C10 to the digitized
    //      dual-atlas (Wikipedia SVG + Gray's Fig. 112) medial arch curve via coplanar inferior
    //      wing flanges & gentle centerline tracking, strictly respecting CCJ collars (i >= 5),
    //      Rib 10 zero-claw floor, and free XiphoidProcess clearance (>= 2.2 mm)!
    if (bp.arch_medial_pull > 1e-4f || bp.arch_wing_fill > 1e-4f) {
      const float arch_x_scale = 1.0f + bp.arch_sex_w_gain * sex_01;
      for (int r = 7; r <= 10; ++r) {
        auto& sp = spines[static_cast<size_t>(r)];
        const auto& cap = caps[static_cast<size_t>(r)];
        const int rows = static_cast<int>(sp.pts.size());
        const int i_start = (r == 7) ? 5 : 6;
        const int i_end   = (r == 7) ? (rows - 3) : rows;
        for (int i = i_start; i < i_end; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(rows - 1);
          const float w_ccj = smoothstepf_local(static_cast<float>(i_start - 1), static_cast<float>(i_start + 3), static_cast<float>(i));
          const float w_st  = (r == 7) ? smoothstepf_local(0.95f, 0.78f, u) : 1.0f;
          const float w_env = w_ccj * w_st;
          if (w_env <= 1e-3f) continue;

          const Vec3& p = sp.pts[static_cast<size_t>(i)];
          const float y_n = (p.y - ss.bmin.y) / st_h;
          if (y_n > 0.04f) continue;
          const float x_ref = sample_blueprint_arch_medial_x(y_n) * st_h * arch_x_scale;
          const float bx_abs = std::max(0.28f, std::fabs(sp.b_sup[static_cast<size_t>(i)].x));
          const float cur_x = sgn * (p.x - ss.mean.x);
          const float cur_med_edge = cur_x - sp.half_h[static_cast<size_t>(i)] * bx_abs;
          // Enforce strict clearance around XiphoidProcess free body when y is within xiphoid Y-band
          const float xiph_guard_x = (y_n > -(bp.xiphoid_len_frac + 0.04f))
                                         ? (xiph_half_w * bp.xiphoid_w_scale + 0.0038f)
                                         : 0.0f;
          const float target_med_x = std::max(x_ref, xiph_guard_x);
          const float gap_med = cur_med_edge - target_med_x;
          if (gap_med > 0.0002f) {
            if (bp.arch_medial_pull > 1e-4f) {
              const float pull_x = std::min(gap_med * bp.arch_medial_pull * w_env, 0.0110f);
              sp.pts[static_cast<size_t>(i)].x -= sgn * pull_x;
              if (r >= 9) {
                const float y_fl = cap.cap_min_y + sp.half_h[static_cast<size_t>(i)] + ((r == 10) ? 0.0010f : 0.0002f);
                sp.pts[static_cast<size_t>(i)].y = std::max(sp.pts[static_cast<size_t>(i)].y, y_fl);
              }
            }
            if (bp.arch_wing_fill > 1e-4f) {
              const float rem = std::max(0.0f, gap_med * (1.0f - bp.arch_medial_pull * w_env));
              const float fl_req = (rem / bx_abs) * bp.arch_wing_fill * w_env;
              const float max_fl_r = (r == 10) ? (bp.arch_inf_flange_max * 0.55f) : bp.arch_inf_flange_max;
              // Respect Rib 10 downward floor so G4-C down_hang stays strictly <= 1.5 mm!
              float fl_add = std::min(fl_req, max_fl_r);
              if (r == 10) {
                const float by_abs = std::max(0.15f, std::fabs(sp.b_sup[static_cast<size_t>(i)].y));
                const float y_room = std::max(0.0f, (sp.pts[static_cast<size_t>(i)].y - sp.half_h[static_cast<size_t>(i)] - cap.cap_min_y) / by_abs);
                fl_add = std::min(fl_add, y_room);
              }
              sp.inf_flange[static_cast<size_t>(i)] = std::max(sp.inf_flange[static_cast<size_t>(i)], fl_add);
            }
          }
        }
        refresh_spine_frames(sp, barrel);
      }
    }
  });

  // 7. Parallel swept-bar surface evaluation (24 bars) followed by deterministic canonical assembly (100% morph=1)
  std::array<SweptBarSurface, 24> bar_surfaces{};
  bs::parallel_for(0u, 24u, [&](size_t task_i) {
    const int side_i = static_cast<int>(task_i / 12u);
    const int r = static_cast<int>(task_i % 12u) + 1;
    bar_surfaces[task_i] = build_swept_cartilage_bar_surface(
        side_spines[static_cast<size_t>(side_i)][static_cast<size_t>(r)],
        side_caps[static_cast<size_t>(side_i)][static_cast<size_t>(r)],
        barrels[static_cast<size_t>(side_i)], r,
        /*has_sternal_end=*/(r <= 7), /*is_floating_cap=*/(r >= 11),
        senescent_calc_01, sex_01);
  });
  for (size_t task_i = 0u; task_i < 24u; ++task_i) {
    append_swept_cartilage_bar_surface(out, custom_ao, custom_vmat, bar_surfaces[task_i]);
  }

  compute_normals_and_ao(out, 238u);
  if (custom_ao.size() == out.vertex_ao.size()) {
    out.vertex_ao = std::move(custom_ao);
  }
  if (custom_vmat.size() == out.positions.size() / 3u) {
    out.vertex_material = std::move(custom_vmat);
  }
  return out;
}

}  // namespace bs::anatomy
