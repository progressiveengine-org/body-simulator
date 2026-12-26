// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton/skeleton_comp_common.h"

namespace bs::anatomy {

using namespace skel_comp_detail;

ProceduralBoneMesh build_ct_anchored_intervertebral_discs(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:10446";
  out.name = "IntervertebralDiscs23";
  out.material = BoneMaterialKind::IntervertebralDisc;
  out.hounsfield_units = 90.0f;
  out.represented_bone_count = 0u;

  static const char* kChain[24] = {
      "C2", "C3", "C4", "C5", "C6", "C7",
      "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12",
      "L1", "L2", "L3", "L4", "L5", "Sacrum",
  };

  // Age-related disc hydration/height compression factor (20y -> 1.0, 85y -> 0.84)
  const float age_h_fac = static_cast<float>(1.0 - 0.16 * std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  constexpr int kRows = 5;
  constexpr int kCols = 16;

  struct EndplateProfile {
    Vec3 ctr{};
    float slope_z = 0.0f;  // Exact sagittal kyphosis/lordosis endplate tilt dy/dz!
    std::array<float, kCols> rad{};
    bool valid = false;
  };

  auto measure_endplate = [](const ProceduralBoneMesh& v, bool top_endplate, int chain_idx) -> EndplateProfile {
    EndplateProfile ep{};
    const auto st = compute_stats(v);
    const size_t nv = v.positions.size() / 3u;
    if (nv < 24u) return ep;

    const bool is_sacrum = (chain_idx == 23);
    const bool is_cerv = (chain_idx <= 5);
    const bool is_lumbar = (chain_idx >= 18);
    const float z_span = std::max(0.012f, st.bmax.z - st.bmin.z);
    // Isolate strictly the anterior vertebral body (excluding pedicles, transverse & spinous processes!)
    const float z_cut = is_sacrum ? (st.bmax.z - 0.34f * z_span)
                                  : (st.bmin.z + (is_cerv ? 0.56f : 0.62f) * z_span);
    const float x_lim = is_cerv ? 0.0145f : (is_lumbar ? 0.0255f : 0.0205f);

    // Collect vertebral body vertices & determine strict vertical span of the body itself
    std::vector<Vec3> body_pts;
    body_pts.reserve(nv / 3u);
    float b_miny = 1e9f, b_maxy = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = v.positions[i * 3u], y = v.positions[i * 3u + 1u], z = v.positions[i * 3u + 2u];
      if (z >= z_cut && std::fabs(x - st.mean.x) <= x_lim) {
        if (is_sacrum && y < st.bmax.y - 0.036f) continue;  // Strictly S1 sacral promontory endplate!
        body_pts.push_back({x, y, z});
        b_miny = std::min(b_miny, y);
        b_maxy = std::max(b_maxy, y);
      }
    }
    if (body_pts.size() < 12u) return ep;

    // Select the endplate band (bottom 26% for inferior endplate of upper vertebra; top 26% for superior endplate of lower)
    const float body_h = std::max(0.008f, b_maxy - b_miny);
    const float band = std::clamp(body_h * 0.26f, 0.0032f, 0.0075f);
    std::vector<Vec3> ep_pts;
    Vec3 sum{};
    for (const auto& p : body_pts) {
      const bool in_band = top_endplate ? (p.y >= b_maxy - band) : (p.y <= b_miny + band);
      if (in_band) {
        ep_pts.push_back(p);
        sum = sum + p;
      }
    }
    if (ep_pts.size() < 8u) return ep;
    ep.ctr = sum * (1.0f / static_cast<float>(ep_pts.size()));

    // Fit exact sagittal endplate tilt plane y(z) = ctr.y + slope_z * (z - ctr.z) so discs follow spinal curvature!
    double s_zz = 0.0, s_zy = 0.0;
    for (const auto& p : ep_pts) {
      const double dz = static_cast<double>(p.z - ep.ctr.z);
      const double dy = static_cast<double>(p.y - ep.ctr.y);
      s_zz += dz * dz;
      s_zy += dz * dy;
    }
    if (s_zz > 1e-8) {
      ep.slope_z = std::clamp(static_cast<float>(s_zy / s_zz), -0.62f, 0.62f);
    }

    // Refine endplate plane center height strictly onto the facing surface (avoiding deep inside bone!)
    double y_surf_sum = 0.0;
    int y_surf_n = 0;
    for (const auto& p : ep_pts) {
      const float r_xz = std::hypot(p.x - ep.ctr.x, p.z - ep.ctr.z);
      if (r_xz < (is_cerv ? 0.008f : 0.013f)) {
        const float y_detilt = p.y - ep.slope_z * (p.z - ep.ctr.z);
        y_surf_sum += static_cast<double>(y_detilt);
        ++y_surf_n;
      }
    }
    if (y_surf_n >= 4) {
      ep.ctr.y = static_cast<float>(y_surf_sum / static_cast<double>(y_surf_n));
    }

    // Measure exact per-sector vertebral body perimeter radius around ep.ctr (shrunk inside cortex -> ZERO bleed!)
    std::array<float, kCols> max_r{};
    std::array<int, kCols> cnt_r{};
    for (const auto& p : ep_pts) {
      const float dx = p.x - ep.ctr.x;
      const float dz = p.z - ep.ctr.z;
      const float r = std::hypot(dx, dz);
      float ang = std::atan2(dz, dx);
      if (ang < 0.0f) ang += 2.0f * kPi;
      const int c = std::clamp(static_cast<int>(ang / (2.0f * kPi) * static_cast<float>(kCols)), 0, kCols - 1);
      max_r[static_cast<size_t>(c)] = std::max(max_r[static_cast<size_t>(c)], r);
      cnt_r[static_cast<size_t>(c)] += 1;
    }
    const float fallback_r = is_cerv ? 0.0075f : (is_lumbar ? 0.0155f : 0.0115f);
    const float max_cap = is_cerv ? 0.0115f : (is_lumbar ? 0.0220f : 0.0168f);
    float sum_r = 0.0f;
    int valid_c = 0;
    for (int c = 0; c < kCols; ++c) {
      if (cnt_r[static_cast<size_t>(c)] > 0) {
        sum_r += max_r[static_cast<size_t>(c)];
        ++valid_c;
      }
    }
    const float avg_r = (valid_c > 0) ? (sum_r / static_cast<float>(valid_c)) : fallback_r;
    for (int c = 0; c < kCols; ++c) {
      const float raw_r = (cnt_r[static_cast<size_t>(c)] > 0) ? max_r[static_cast<size_t>(c)] : avg_r;
      ep.rad[static_cast<size_t>(c)] = std::clamp(raw_r, 0.0052f, max_cap);
    }
    // Smooth perimeter across neighboring sectors twice for clean organic kidney/oval annulus contour
    for (int pass = 0; pass < 2; ++pass) {
      std::array<float, kCols> sm{};
      for (int c = 0; c < kCols; ++c) {
        const size_t cp = static_cast<size_t>((c + kCols - 1) % kCols);
        const size_t cc = static_cast<size_t>(c);
        const size_t cn = static_cast<size_t>((c + 1) % kCols);
        sm[cc] = 0.25f * ep.rad[cp] + 0.50f * ep.rad[cc] + 0.25f * ep.rad[cn];
      }
      ep.rad = sm;
    }
    ep.valid = true;
    return ep;
  };

  for (int i = 0; i < 23; ++i) {
    auto it_u = ct_bones.find(kChain[i]);
    auto it_d = ct_bones.find(kChain[i + 1]);
    if (it_u == ct_bones.end() || it_d == ct_bones.end() || !it_u->second || !it_d->second) continue;

    const auto ep_u = measure_endplate(*it_u->second, false, i);
    const auto ep_d = measure_endplate(*it_d->second, true, i + 1);
    if (!ep_u.valid || !ep_d.valid) continue;

    // Midpoint & strict inter-endplate gap without any overshoot into bone!
    const Vec3 mid = (ep_u.ctr + ep_d.ctr) * 0.5f;
    const float gap_center = std::max(0.0018f, ep_u.ctr.y - ep_d.ctr.y);
    const float max_gap = (i <= 5) ? 0.0052f : ((i >= 18) ? 0.0115f : 0.0068f);
    const float half_gap = std::clamp(gap_center * 0.48f, 0.0010f, max_gap * 0.5f) * age_h_fac;
    const float y_top_c = mid.y + half_gap;
    const float y_bot_c = mid.y - half_gap;

    // Use the average sagittal tilt on each endplate (clamped gently so front & back edges NEVER cross!)
    const float sl_top = ep_u.slope_z * 0.85f;
    const float sl_bot = ep_d.slope_z * 0.85f;

    std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
    for (int r = 0; r < kRows; ++r) {
      const float v = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0=bottom .. 1=top
      // Tuck top/bottom endplate edges slightly inward (0.85x) & swell softly (0.91x) at mid-gap -> ZERO bone clipping!
      const float radial_env = 0.85f + 0.06f * std::sin(v * kPi);
      for (int c = 0; c < kCols; ++c) {
        const float th = (2.0f * kPi * (static_cast<float>(c) + 0.5f)) / static_cast<float>(kCols);
        const float ct = std::cos(th), st = std::sin(th);
        // Take the tighter (smaller) radius of the two adjacent vertebral bodies so the disc never overhangs!
        const float r_lim = std::min(ep_u.rad[static_cast<size_t>(c)], ep_d.rad[static_cast<size_t>(c)]);
        // Subtle posterior kidney concavity facing the open spinal canal (-Z)
        const float kidney = (st < 0.0f) ? (1.0f - 0.12f * (-st) * (1.0f - ct * ct)) : 1.0f;
        const float rad = r_lim * radial_env * kidney;
        const float cx_cur = ep_d.ctr.x * (1.0f - v) + ep_u.ctr.x * v;
        const float cz_cur = ep_d.ctr.z * (1.0f - v) + ep_u.ctr.z * v;
        const float px = cx_cur + ct * rad;
        const float pz = cz_cur + st * rad;
        const float dz_b = pz - ep_d.ctr.z;
        const float dz_t = pz - ep_u.ctr.z;
        float yb = y_bot_c + sl_bot * dz_b;
        float yt = y_top_c + sl_top * dz_t;
        if (yt < yb + 0.0012f) {
          const float ym = 0.5f * (yb + yt);
          yb = ym - 0.0006f;
          yt = ym + 0.0006f;
        }
        grid[static_cast<size_t>(r * kCols + c)] = {px, yb * (1.0f - v) + yt * v, pz};
      }
    }
    append_grid_surface(out, kRows, kCols, true, true, grid);
  }

  compute_normals_and_ao(out, 230u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_pubic_symphysis(
    const ProceduralBoneMesh& ct_pelvis_l, const ProceduralBoneMesh& ct_pelvis_r,
    const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:16950";
  out.name = "PubicSymphysisFibrocartilage";
  out.material = BoneMaterialKind::PubicSymphysis;
  // Suchey-Brooks / CT symphyseal aging: fibrocartilage (85 HU at 20y) progressively narrows,
  // mineralizes, and undergoes partial-to-complete bony bridging synostosis (>850 HU at 85y)!
  const float age_oss_01 = static_cast<float>(std::clamp((genome.age_years - 35.0) / 50.0, 0.0, 1.0));
  out.hounsfield_units = 85.0f + age_oss_01 * 920.0f;

  // 1. Locate exact opposing medial symphyseal surfaces (Facies symphysialis) on Pelvis_L & Pelvis_R
  //    independently of any global X translation, by finding each bone's true medialmost anterior edge!
  auto collect_symphyseal_face = [](const ProceduralBoneMesh& p, bool is_left) {
    std::vector<Vec3> pts;
    const size_t nv = p.positions.size() / 3u;
    if (nv < 16u) return std::pair<float, std::vector<Vec3>>{0.0f, pts};
    const auto st = compute_stats(p);
    const float y_mid = 0.5f * (st.bmin.y + st.bmax.y);
    float edge_x = is_left ? 1e9f : -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      if (z > st.bmax.z - 0.042f && y < y_mid + 0.015f) {
        edge_x = is_left ? std::min(edge_x, x) : std::max(edge_x, x);
      }
    }
    if (std::fabs(edge_x) > 1e8f) return std::pair<float, std::vector<Vec3>>{0.0f, pts};
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      const bool near_medial = is_left ? (x <= edge_x + 0.0080f) : (x >= edge_x - 0.0080f);
      if (near_medial && z > st.bmax.z - 0.036f && y < y_mid + 0.015f) {
        pts.push_back({x, y, z});
      }
    }
    return std::pair<float, std::vector<Vec3>>{edge_x, pts};
  };

  const auto [x_l_edge, pts_l] = collect_symphyseal_face(ct_pelvis_l, true);
  const auto [x_r_edge, pts_r] = collect_symphyseal_face(ct_pelvis_r, false);
  if (pts_l.size() < 8u || pts_r.size() < 8u) return out;

  // 2. Compute true centroid & anatomical oblique tilt axis (typically ~42-52 deg anterosuperiorly in sagittal YZ!)
  Vec3 c_l{}, c_r{};
  for (const auto& q : pts_l) c_l = c_l + q;
  for (const auto& q : pts_r) c_r = c_r + q;
  c_l = c_l * (1.0f / static_cast<float>(pts_l.size()));
  c_r = c_r * (1.0f / static_cast<float>(pts_r.size()));
  const float mid_x = 0.5f * (x_l_edge + x_r_edge);
  const Vec3 mid{mid_x, 0.5f * (c_l.y + c_r.y), 0.5f * (c_l.z + c_r.z)};

  double syy = 0.0, szz = 0.0, syz = 0.0;
  auto accum_cov = [&](const std::vector<Vec3>& pts, const Vec3& c) {
    for (const auto& q : pts) {
      const double dy = static_cast<double>(q.y - c.y);
      const double dz = static_cast<double>(q.z - c.z);
      syy += dy * dy; szz += dz * dz; syz += dy * dz;
    }
  };
  accum_cov(pts_l, c_l);
  accum_cov(pts_r, c_r);

  // Principal long axis of the oval Facies symphysialis in sagittal YZ plane
  const double ang = 0.5 * std::atan2(2.0 * syz, syy - szz);
  Vec3 e_long{0.0f, static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang))};
  if (e_long.y < 0.0f) e_long = e_long * -1.0f;
  e_long = normalize(e_long);
  // Perpendicular anteroposterior thickness axis (+Z anterior) & right-handed medial-lateral axis (+X left):
  // Ensure cross(e_thick, e_long) points along +X so det(e_long, e_thick, +X) = -1 or check exact right-handed basis!
  // Let e1 = e_thick (0, -e_long.z, e_long.y), e2 = e_long (0, e_long.y, e_long.z), e3 = +X (1, 0, 0):
  // cross(e2, e3) = cross((0, ly, lz), (1, 0, 0)) = (0, lz, -ly) = -e1, so use e1 = (0, e_long.z, -e_long.y) -> cross(e2, e3) = +e1!
  Vec3 e_thick{0.0f, e_long.z, -e_long.y};  // cross(e_long, +X) = (0, e_long.z, -e_long.y) => det(e_thick, e_long, +X) = +1!
  const float ant_sign = (e_thick.z >= 0.0f) ? 1.0f : -1.0f;  // +1 if +e_thick faces anteriorly (+Z)

  // 3. Measure exact 24-sector anatomical perimeter contour from BOTH Left & Right CT pubic faces!
  constexpr int kRows = 13;
  constexpr int kCols = 24;
  auto measure_contour = [&](const std::vector<Vec3>& pts, const Vec3& c) {
    std::array<float, kCols> rmax{};
    std::array<int, kCols> rcnt{};
    for (const auto& q : pts) {
      const Vec3 d = q - c;
      const float u_th = dot(d, e_thick);
      const float u_lg = dot(d, e_long);
      const float r = std::hypot(u_th, u_lg);
      float th = std::atan2(u_lg, u_th);
      if (th < 0.0f) th += 2.0f * kPi;
      const int b = std::clamp(static_cast<int>(th / (2.0f * kPi) * static_cast<float>(kCols)), 0, kCols - 1);
      rmax[static_cast<size_t>(b)] = std::max(rmax[static_cast<size_t>(b)], r);
      rcnt[static_cast<size_t>(b)] += 1;
    }
    // Fill any sparse angular bin from elliptical anatomical default (15 mm long x 6.5 mm thick)
    for (int b = 0; b < kCols; ++b) {
      if (rcnt[static_cast<size_t>(b)] == 0) {
        const float th = (2.0f * kPi * (static_cast<float>(b) + 0.5f)) / static_cast<float>(kCols);
        rmax[static_cast<size_t>(b)] = 1.0f / std::hypot(std::cos(th) / 0.0062f, std::sin(th) / 0.0150f);
      }
      rmax[static_cast<size_t>(b)] = std::clamp(rmax[static_cast<size_t>(b)], 0.0040f, 0.0185f);
    }
    return rmax;
  };
  const auto rl = measure_contour(pts_l, c_l);
  const auto rr = measure_contour(pts_r, c_r);
  std::array<float, kCols> rad{};
  for (int b = 0; b < kCols; ++b) {
    // Sit neatly recessed inside the opposing pubic symphyseal cortical rims (0.90x) so the fibrocartilage
    // blends seamlessly into the bone margin instead of protruding like a boxy plastic block!
    rad[static_cast<size_t>(b)] = std::min(rl[static_cast<size_t>(b)], rr[static_cast<size_t>(b)]) * 0.90f;
  }
  for (int pass = 0; pass < 3; ++pass) {
    std::array<float, kCols> sm{};
    for (int b = 0; b < kCols; ++b) {
      const size_t bp = static_cast<size_t>((b + kCols - 1) % kCols);
      const size_t bc = static_cast<size_t>(b);
      const size_t bn = static_cast<size_t>((b + 1) % kCols);
      sm[bc] = 0.25f * rad[bp] + 0.50f * rad[bc] + 0.25f * rad[bn];
    }
    rad = sm;
  }

  // 4. Sculpt anatomical wedge-shaped Discus interpubicus (physiological 4-5 mm adult cleft,
  //    softly beveled into bone margins & gracefully arched inferiorly along Arcus pubis!)
  const float raw_gap = std::max(x_l_edge - x_r_edge, 0.0018f);
  const float age_narrow = 1.0f - 0.36f * age_oss_01;
  const float preg_widen = static_cast<float>(std::clamp(genome.physiology.pregnancy_weeks / 40.0, 0.0, 1.0) * 0.0022);
  // Seat 1.1 mm inside each opposing pubic cortex for seamless fibrocartilage union without bulky lip!
  const float half_w_base = std::clamp(0.5f * raw_gap * age_narrow + 0.00115f + preg_widen, 0.0022f, 0.0054f);

  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0 = Right face (-X) .. 1 = Left face (+X)
    const float s = (u - 0.5f) * 2.0f;  // -1 .. +1
    const float s_mid = std::sin(u * kPi);  // 0 at bony faces, 1 at exact sagittal midline
    // Subtle anatomical waist recession (-5%) at midline in youth -> slight anterior osteophyte bridging by 85y
    const float waist = 1.0f + (-0.055f * (1.0f - age_oss_01) + 0.035f * age_oss_01) * s_mid;
    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * (static_cast<float>(c) + 0.5f)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      const float ant_fac = ct * ant_sign;  // +1 = anterior (+Z), -1 = posterior (-Z)
      // Real interpubic disc is a physiological wedge: slightly wider anteriorly (+16%), sleeker posteriorly (-14%)
      const float wedge_hw = half_w_base * (1.0f + 0.16f * ant_fac);
      // Gracefully arch inferior margin (Ligamentum arcuatum pubis, st < 0) into a smooth continuous Arcus pubis!
      const float inf_taper = (st < 0.0f) ? (1.0f - 0.22f * (-st) * s_mid) : (1.0f - 0.05f * st * s_mid);
      // Soft anatomical bevel where fibrocartilage enters opposing symphyseal faces
      const float edge_seat = 0.92f + 0.08f * s_mid;
      const float r_eff = rad[static_cast<size_t>(c)] * waist * inf_taper * edge_seat;
      const float ant_flush = (ant_fac > 0.25f) ? (0.00020f * ant_fac * s_mid) : 0.0f;
      const float ant_osteophyte = (ant_fac > 0.35f) ? (0.0011f * age_oss_01 * ant_fac * s_mid) : 0.0f;
      const float x_pos = mid_x + s * wedge_hw;
      const Vec3 yz_off = e_thick * (ct * r_eff + (ant_flush + ant_osteophyte) * ant_sign) + e_long * (st * r_eff);
      grid[static_cast<size_t>(r * kCols + c)] = {x_pos, mid.y + yz_off.y, mid.z + yz_off.z};
    }
  }
  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 214u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_coccyx(const ProceduralBoneMesh& ct_sacrum, const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:20225";
  out.name = "CoccyxCo1ToCo4";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1150.0f;
  out.represented_bone_count = 1u;

  const size_t nv = ct_sacrum.positions.size() / 3u;
  if (nv == 0u) return out;
  float min_y = 1e9f;
  for (size_t i = 0; i < nv; ++i) min_y = std::min(min_y, ct_sacrum.positions[i * 3u + 1u]);
  Vec3 apex{};
  int cnt = 0;
  for (size_t i = 0; i < nv; ++i) {
    if (ct_sacrum.positions[i * 3u + 1u] <= min_y + 0.006f) {
      apex.x += ct_sacrum.positions[i * 3u];
      apex.y += ct_sacrum.positions[i * 3u + 1u];
      apex.z += ct_sacrum.positions[i * 3u + 2u];
      cnt++;
    }
  }
  if (cnt == 0) return out;
  apex = apex * (1.0f / static_cast<float>(cnt));

  // Woon et al. (PMID:23192732) & PMID:27904724: unified adult coccyx (Co1..Co4) with fused/synchondrotic
  // segments, smooth anterior pelvic curve (Female straighter ~147 deg & ~35 mm vs Male ~138 deg & ~39 mm),
  // subtle transverse fusion grooves (Lineae transversae), and broad dorsal Cornua coccygea meeting sacral cornua!
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float len_scale = is_male ? 1.09f : 1.00f;
  const float curve_scale = is_male ? 1.24f : 0.84f;
  const float age_fuse = static_cast<float>(std::clamp((genome.age_years - 25.0) / 55.0, 0.0, 1.0));

  // Seat Co1 superior articular facet strictly flush into Apex ossis sacri (ZERO exposed rod gap!)
  const Vec3 co1_top{apex.x, min_y + 0.0036f, apex.z + 0.0003f};

  // Broad, organic bilateral Cornua coccygea hugging the lower sacral hiatus seamlessly!
  for (float sgn : {-1.0f, 1.0f}) {
    append_hermite_tube(out,
        co1_top + Vec3{sgn * 0.0046f, -0.0028f, -0.0020f}, Vec3{sgn * 0.0002f, 0.0052f, -0.0014f},
        co1_top + Vec3{sgn * 0.0044f,  0.0056f, -0.0034f}, Vec3{-sgn * 0.0004f, 0.0028f, -0.0004f},
        0.0023f, 0.0019f, 0.0014f, 0.0011f, 6, 10);
  }

  // Unified continuous anatomical Co1..Co4 bone ribbon (kRows = 37, kCols = 20) — eliminates floating discs/screw!
  // Segment boundaries along u in [0..1]: Co1=[0.00..0.34], Co2=[0.34..0.60], Co3=[0.60..0.82], Co4=[0.82..1.00]
  const float total_len = 0.0325f * len_scale;
  constexpr int kRows = 37;
  constexpr int kCols = 20;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  std::vector<uint8_t> ao_grid(static_cast<size_t>(kRows * kCols), 228u);

  auto eval_spine = [&](float u) -> Vec3 {
    // Smooth quadratic-cubic anterior sacral-to-coccygeal continuation curve
    const float y = co1_top.y - total_len * (u * (0.94f + 0.06f * (1.0f - u)));
    const float z = co1_top.z + (0.0028f * u + 0.0112f * u * u * (0.65f + 0.35f * u)) * curve_scale * len_scale;
    return {co1_top.x, y, z};
  };

  static constexpr float kGrooves[3] = {0.34f, 0.60f, 0.82f};
  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);
    const Vec3 p = eval_spine(u);
    const Vec3 pm = eval_spine(std::max(0.0f, u - 0.02f));
    const Vec3 pp = eval_spine(std::min(1.0f, u + 0.02f));
    const Vec3 dir = normalize(pp - pm);
    const Vec3 side{1.0f, 0.0f, 0.0f};
    const Vec3 ant = normalize(cross(dir, side));  // Right-handed outward normal + true +Z anterior orientation!

    // Organic triangular taper from broad Co1 (~17.6 mm with soft lateral shoulders) down to blunt Co4 apex (~3.8 mm)
    const float rx_base = (0.0078f * std::pow(1.0f - 0.78f * u, 1.05f) + 0.0005f) * len_scale;
    const float rz_base = (0.0044f * std::pow(1.0f - 0.64f * u, 0.95f) + 0.0006f) * len_scale;

    // Subtle blunt rudimentary transverse shoulders on upper Co1 (keeps total Co1 width ~17.5-18.8 mm!)
    const float co1_trans = 0.22f * std::exp(-std::pow((u - 0.14f) / 0.10f, 2.0f));
    // Gentle anatomical transverse fusion grooves (Lineae transversae) — shallower with senescent fusion!
    float groove = 0.0f;
    for (int g = 0; g < 3; ++g) {
      const float amp = (g == 0 ? 0.16f : (g == 1 ? 0.13f : 0.10f)) * (1.0f - 0.45f * age_fuse);
      const float wid = (g == 0) ? 0.036f : 0.030f;
      groove += amp * std::exp(-std::pow((u - kGrooves[g]) / wid, 2.0f));
    }
    // Softly rounded superior articulation rim (u -> 0) and smooth rounded Co4 inferior tip (u -> 1)
    const float cap_top = smoothstepf_local(0.0f, 0.055f, u) * 0.14f + 0.86f;
    const float cap_bot = std::pow(std::clamp(1.0f - smoothstepf_local(0.88f, 1.0f, u) * 0.72f, 0.28f, 1.0f), 0.75f);
    const float env = (1.0f - groove) * cap_top * cap_bot;

    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st = std::sin(th);
      const float sh_mod = 1.0f + co1_trans * (ct * ct);
      const float x_loc = ct * rx_base * env * sh_mod;
      // Gently concave/flat anterior pelvic surface (+st) & convex dorsal surface with subtle median ridge (-st)
      const float dors_crest = (st < -0.3f) ? (1.0f + 0.10f * (-st - 0.3f) * (1.0f - u)) : 1.0f;
      const float z_loc = st * rz_base * env * ((st > 0.0f) ? 0.86f : 1.06f) * dors_crest;
      grid[static_cast<size_t>(r * kCols + c)] = p + side * x_loc + ant * z_loc;
      const float ao_val = 232.0f - 36.0f * groove - 10.0f * (1.0f - u) * (st > 0.0f ? 0.4f : 0.0f);
      ao_grid[static_cast<size_t>(r * kCols + c)] = static_cast<uint8_t>(std::clamp(ao_val, 182.0f, 244.0f));
    }
  }
  const size_t v0 = out.positions.size() / 3u;
  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 224u);
  for (size_t i = 0; i < ao_grid.size() && (v0 + i) < out.vertex_ao.size(); ++i) {
    out.vertex_ao[v0 + i] = ao_grid[i];
  }
  return out;
}

ProceduralBoneMesh build_ct_anchored_hyoid(
    const ProceduralBoneMesh& ct_c3, const ProceduralBoneMesh& ct_c4, const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:52749";
  out.name = "HyoidBone";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1280.0f;
  out.represented_bone_count = 1u;

  const auto s3 = compute_stats(ct_c3);
  const auto s4 = compute_stats(ct_c4);
  const Vec3 neck_c = (s3.mean + s4.mean) * 0.5f;
  // PMID:25835334 3D CT Hyoid morphometry: greater cornu span ~41.1 mm Female vs ~46.8 mm Male!
  const float is_male = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float half_span = (0.02055f * (1.0f - is_male) + 0.02340f * is_male);
  const float ap_depth = (0.0315f * (1.0f - is_male) + 0.0375f * is_male);
  const float body_scale = 0.96f + 0.14f * is_male;
  const Vec3 hy_front = neck_c + Vec3{0.0f, 0.004f, 0.056f * body_scale};

  // U-shaped Hyoid body + bilateral Greater Cornua sweeping posterosuperiorly
  const Vec3 p_l = hy_front + Vec3{ half_span, 0.0085f * body_scale, -ap_depth};
  const Vec3 p_r = hy_front + Vec3{-half_span, 0.0085f * body_scale, -ap_depth};
  append_hermite_tube(out, p_r, Vec3{0.007f, -0.004f, ap_depth * 1.05f}, hy_front, Vec3{half_span * 1.15f, 0.0f, 0.004f},
                      0.0020f * body_scale, 0.0024f * body_scale, 0.0032f * body_scale, 0.0048f * body_scale, 12, 12);
  append_hermite_tube(out, hy_front, Vec3{half_span * 1.15f, 0.0f, -0.004f}, p_l, Vec3{0.007f, 0.004f, -ap_depth * 1.05f},
                      0.0032f * body_scale, 0.0048f * body_scale, 0.0020f * body_scale, 0.0024f * body_scale, 12, 12);

  // Bilateral Lesser Cornua (cornua minora) projecting posterosuperiorly from body-greater horn junctions!
  for (float sgn : {-1.0f, 1.0f}) {
    const Vec3 junc = hy_front + Vec3{sgn * 0.0105f * body_scale, 0.0025f * body_scale, -0.0045f * body_scale};
    const Vec3 tip = junc + Vec3{sgn * 0.0024f * body_scale, 0.0068f * body_scale, -0.0042f * body_scale};
    append_hermite_tube(out, junc, (tip - junc) * 1.1f, tip, (tip - junc) * 0.8f,
                        0.0017f * body_scale, 0.0016f * body_scale, 0.0008f * body_scale, 0.0008f * body_scale, 5, 8);
  }
  compute_normals_and_ao(out, 230u);
  return out;
}

namespace {

/// Computes directional & axial Ruff (2008) / Seeman (2003) endosteal-to-periosteal radius ratio
/// at diaphyseal fraction `v_shaft` (0=distal 20%, 0.5=midshaft 50%, 1=proximal 80%) and angle `th`
/// (`cos(th)=+X`, `sin(th)=+Z` anterior). Captures thick mid-diaphyseal cortex, thinner metaphyses,
/// Wolff's Law posterior femoral pilaster / anterior tibial crest buttressing, and accelerated
/// post-menopausal female & osteoporotic endosteal resorption!
float ruff_endosteal_ratio(
    const std::string& bone_name, const BodyGenome& genome, float v_shaft, float th) noexcept {
  const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_lin = std::clamp((age_y - 25.0f) / 60.0f, 0.0f, 1.0f);
  // Seeman (2003) / Ruff & Hayes (1988): accelerated female post-menopausal endosteal expansion after age 50!
  const float post_meno = (genome.sex == BiologicalSex::Female)
                              ? std::clamp((age_y - 50.0f) / 30.0f, 0.0f, 1.0f)
                              : 0.0f;
  const float osteo_sev = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
                              ? static_cast<float>(genome.skeletal_pathology.severity_01)
                              : 0.0f;
  // Base mid-diaphyseal endosteal ratio (~0.51 in young adult femur/tibia -> ~0.71 elderly/osteoporotic)
  const bool is_fem = (bone_name.rfind("Femur", 0) == 0);
  const bool is_tib = (bone_name.rfind("Tibia", 0) == 0);
  const bool is_hum = (bone_name.rfind("Humerus", 0) == 0);
  float base_mid = is_fem ? 0.515f : (is_tib ? 0.525f : (is_hum ? 0.560f : 0.545f));
  if (genome.sex == BiologicalSex::Female) base_mid += 0.018f;
  const float age_exp = 0.115f * age_lin + 0.075f * post_meno + 0.095f * osteo_sev;

  // Axial cortical profile (Ruff 2008): thickest cortex at mid-diaphysis (v=0.48), thinner toward metaphyses!
  const float dv = (v_shaft - 0.48f) / 0.52f;
  const float meta_flare = 0.11f * dv * dv;

  // Directional cortical buttressing (thicker posterior femoral pilaster & anterior tibial shin crest!)
  const float sin_t = std::sin(th);  // +1 = anterior (+Z), -1 = posterior (-Z)
  const float cos_t = std::cos(th);  // +-1 = mediolateral (+-X)
  float dir_mod = 0.0f;
  if (is_fem) {
    // Thicker posterior Linea aspera pilaster (-Z) & anterolateral tension wall -> smaller r_endo there!
    const float side = (bone_name.size() >= 2u && bone_name.back() == 'L') ? 1.0f : -1.0f;
    dir_mod = 0.045f * sin_t - 0.025f * (side * cos_t);
  } else if (is_tib) {
    // Thicker anterior shin crest (+Z) & posterior weight-bearing wall -> smaller r_endo at +-Z!
    dir_mod = -0.055f * std::max(0.0f, sin_t) + 0.025f * std::fabs(cos_t);
  }
  return std::clamp(base_mid + age_exp + meta_flare + dir_mod, 0.42f, 0.80f);
}

}  // namespace

LongBoneCorticalSection compute_long_bone_cortical_section(
    const ProceduralBoneMesh& long_bone, const BodyGenome& genome, float level_01) {
  LongBoneCorticalSection sec{};
  sec.level_01 = std::clamp(level_01, 0.18f, 0.82f);
  const size_t nv = long_bone.positions.size() / 3u;
  if (nv < 48u) return sec;
  const auto st = compute_stats(long_bone);
  const float span_y = st.bmax.y - st.bmin.y;
  if (span_y < 0.12f) return sec;

  const float y_cur = st.bmin.y + sec.level_01 * span_y;
  const float band = 0.032f * span_y;
  Vec3 c{0.0f, y_cur, 0.0f};
  int cnt = 0;
  float min_x = 1e9f, max_x = -1e9f, min_z = 1e9f, max_z = -1e9f;
  for (size_t i = 0; i < nv; ++i) {
    if (std::fabs(long_bone.positions[i * 3u + 1u] - y_cur) <= band) {
      const float x = long_bone.positions[i * 3u + 0u];
      const float z = long_bone.positions[i * 3u + 2u];
      c.x += x; c.z += z; ++cnt;
      min_x = std::min(min_x, x); max_x = std::max(max_x, x);
      min_z = std::min(min_z, z); max_z = std::max(max_z, z);
    }
  }
  if (cnt < 8) return sec;
  c.x /= static_cast<float>(cnt);
  c.z /= static_cast<float>(cnt);

  constexpr int kSec = 32;
  std::array<float, kSec> sec_r{};
  std::array<int, kSec> sec_n{};
  for (size_t i = 0; i < nv; ++i) {
    if (std::fabs(long_bone.positions[i * 3u + 1u] - y_cur) <= band) {
      const float dx = long_bone.positions[i * 3u + 0u] - c.x;
      const float dz = long_bone.positions[i * 3u + 2u] - c.z;
      const float rad = std::hypot(dx, dz);
      float ang = std::atan2(dz, dx);
      if (ang < 0.0f) ang += 2.0f * kPi;
      const int bin = std::clamp(static_cast<int>(ang / (2.0f * kPi) * static_cast<float>(kSec)), 0, kSec - 1);
      sec_r[static_cast<size_t>(bin)] += rad;
      sec_n[static_cast<size_t>(bin)] += 1;
    }
  }
  float avg_r = 0.012f, sum_r = 0.0f;
  int sum_n = 0;
  for (int k = 0; k < kSec; ++k) { sum_r += sec_r[static_cast<size_t>(k)]; sum_n += sec_n[static_cast<size_t>(k)]; }
  if (sum_n > 0) avg_r = std::clamp(sum_r / static_cast<float>(sum_n), 0.003f, 0.026f);

  const float v_shaft = std::clamp((sec.level_01 - 0.20f) / 0.60f, 0.0f, 1.0f);
  const float dth = (2.0f * kPi) / static_cast<float>(kSec);
  double ta = 0.0, ma = 0.0, ix = 0.0, iy = 0.0;
  double sum_r_endo = 0.0, sum_thick = 0.0;
  float max_r_mm = 0.0f, max_z_mm = 0.0f;

  for (int k = 0; k < kSec; ++k) {
    const float th = (2.0f * kPi * (static_cast<float>(k) + 0.5f)) / static_cast<float>(kSec);
    const float r_peri_m = (sec_n[static_cast<size_t>(k)] > 0)
                               ? (sec_r[static_cast<size_t>(k)] / static_cast<float>(sec_n[static_cast<size_t>(k)]))
                               : avg_r;
    const float er = ruff_endosteal_ratio(long_bone.name, genome, v_shaft, th);
    const float r_peri_mm = r_peri_m * 1000.0f;
    const float r_endo_mm = r_peri_mm * er;
    const double R = static_cast<double>(r_peri_mm);
    const double r = static_cast<double>(r_endo_mm);
    const double R4 = R * R * R * R;
    const double r4 = r * r * r * r;
    const double st_v = std::sin(static_cast<double>(th));
    const double ct_v = std::cos(static_cast<double>(th));
    ta += 0.5 * R * R * static_cast<double>(dth);
    ma += 0.5 * r * r * static_cast<double>(dth);
    ix += 0.25 * (R4 - r4) * st_v * st_v * static_cast<double>(dth);
    iy += 0.25 * (R4 - r4) * ct_v * ct_v * static_cast<double>(dth);
    sum_r_endo += r;
    sum_thick += (R - r);
    max_r_mm = std::max(max_r_mm, r_peri_mm);
    max_z_mm = std::max(max_z_mm, r_peri_mm * std::fabs(std::sin(th)));
  }

  const double ca = std::max(0.0, ta - ma);
  const double j_pol = ix + iy;
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float osteo_sev = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
                              ? static_cast<float>(genome.skeletal_pathology.severity_01)
                              : 0.0f;
  // Currey (2002) adult cortical tensile/bending yield strength (~138 MPa young adult -> degrades with age/osteoporosis)
  const float sigma_yield_mpa = 138.0f * (1.0f - 0.16f * age_01) * (1.0f - 0.30f * osteo_sev);
  const float zx_mm3 = (max_z_mm > 1.0f) ? static_cast<float>(ix / static_cast<double>(max_z_mm)) : 0.0f;

  sec.periosteal_diameter_ap_mm = (max_z - min_z) * 1000.0f;
  sec.periosteal_diameter_ml_mm = (max_x - min_x) * 1000.0f;
  sec.medullary_diameter_mm = static_cast<float>((sum_r_endo / static_cast<double>(kSec)) * 2.0);
  sec.mean_cortical_thickness_mm = static_cast<float>(sum_thick / static_cast<double>(kSec));
  sec.total_area_ta_mm2 = static_cast<float>(ta);
  sec.cortical_area_ca_mm2 = static_cast<float>(ca);
  sec.percent_cortical_area = (ta > 1e-4) ? static_cast<float>((ca / ta) * 100.0) : 0.0f;
  sec.second_moment_ix_mm4 = static_cast<float>(ix);
  sec.second_moment_iy_mm4 = static_cast<float>(iy);
  sec.polar_moment_j_mm4 = static_cast<float>(j_pol);
  sec.section_modulus_zp_mm3 = (max_r_mm > 1.0f) ? static_cast<float>(j_pol / static_cast<double>(max_r_mm)) : 0.0f;
  // M_fail (N*m) = sigma (N/mm^2) * Z (mm^3) * 1e-3 (m/mm)
  sec.estimated_bending_failure_nm = sigma_yield_mpa * zx_mm3 * 0.001f;
  return sec;
}

ProceduralBoneMesh build_long_bone_medullary_liner(
    const ProceduralBoneMesh& long_bone, const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:9915";
  out.name = long_bone.name + "_MedullaryCanal";
  out.material = BoneMaterialKind::EndostealMarrow;
  out.hounsfield_units = -45.0f;  // Yellow fatty bone marrow HU inside adult diaphyseal medullary canal
  out.represented_bone_count = 0u;

  const size_t nv = long_bone.positions.size() / 3u;
  if (nv < 60u) return out;
  const auto st = compute_stats(long_bone);
  const float span_y = st.bmax.y - st.bmin.y;
  if (span_y < 0.14f) return out;

  constexpr int kRows = 16;
  constexpr int kCols = 16;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));

  for (int r = 0; r < kRows; ++r) {
    const float v = static_cast<float>(r) / static_cast<float>(kRows - 1);
    const float y_cur = st.bmin.y + (0.20f + 0.60f * v) * span_y;
    const float band = 0.032f * span_y;

    Vec3 c{0.0f, y_cur, 0.0f};
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      if (std::fabs(long_bone.positions[i * 3u + 1u] - y_cur) <= band) {
        c.x += long_bone.positions[i * 3u + 0u];
        c.z += long_bone.positions[i * 3u + 2u];
        ++cnt;
      }
    }
    if (cnt > 0) {
      c.x /= static_cast<float>(cnt);
      c.z /= static_cast<float>(cnt);
    } else {
      c.x = st.mean.x;
      c.z = st.mean.z;
    }

    // Measure angular periosteal radius in kCols sectors so the endosteal canal hugs exact CT cross-section!
    float sec_r[kCols];
    int sec_n[kCols];
    for (int k = 0; k < kCols; ++k) { sec_r[k] = 0.0f; sec_n[k] = 0; }
    for (size_t i = 0; i < nv; ++i) {
      if (std::fabs(long_bone.positions[i * 3u + 1u] - y_cur) <= band) {
        const float dx = long_bone.positions[i * 3u + 0u] - c.x;
        const float dz = long_bone.positions[i * 3u + 2u] - c.z;
        const float rad = std::hypot(dx, dz);
        float ang = std::atan2(dz, dx);
        if (ang < 0.0f) ang += 2.0f * kPi;
        const int bin = std::clamp(static_cast<int>(ang / (2.0f * kPi) * static_cast<float>(kCols)), 0, kCols - 1);
        sec_r[bin] += rad;
        sec_n[bin] += 1;
      }
    }
    float avg_r = 0.011f;
    float sum_r = 0.0f;
    int sum_n = 0;
    for (int k = 0; k < kCols; ++k) { sum_r += sec_r[k]; sum_n += sec_n[k]; }
    if (sum_n > 0) avg_r = std::clamp(sum_r / static_cast<float>(sum_n), 0.004f, 0.022f);

    // Smooth metaphyseal pinch at the top & bottom caps while applying Ruff axial/directional cortical profile!
    const float end_taper = (r == 0 || r == kRows - 1) ? 0.36f : ((r == 1 || r == kRows - 2) ? 0.78f : 1.0f);
    for (int k = 0; k < kCols; ++k) {
      const float th = (2.0f * kPi * (static_cast<float>(k) + 0.5f)) / static_cast<float>(kCols);
      const float r_peri = (sec_n[k] > 0) ? (sec_r[k] / static_cast<float>(sec_n[k])) : avg_r;
      const float er = ruff_endosteal_ratio(long_bone.name, genome, v, th);
      const float r_endo = std::clamp(r_peri * er * end_taper, 0.0016f, r_peri * 0.82f);
      // Reverse column order so triangle normals point INWARD into the hollow medullary lumen!
      const int col_inv = (kCols - 1 - k);
      grid[static_cast<size_t>(r * kCols + col_inv)] = {
          c.x + std::cos(th) * r_endo,
          y_cur,
          c.z + std::sin(th) * r_endo,
      };
    }
  }
  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 170u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_xiphoid(
    const ProceduralBoneMesh& ct_sternum, const BodyGenome& genome) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:7487";
  out.name = "XiphoidProcess";
  // Grounded in adult MDCT morphometry: Akin et al. (PMID:20721551, n=500: 62.6% single ending,
  // 65.4% gentle ventral curve, 50.8% full ossification, 42.8% sternoxiphoidal fusion) & Xie et al.
  // (PMID:23839070, n=902: 41.0% oval blunt-tongue profile). Keeping CorticalBone with smooth distal
  // fibro-chondral vertex_material blend preserves seamless sternal ivory continuity & morph=1 across age!
  const float age_oss = static_cast<float>(std::clamp((genome.age_years - 22.0) / 48.0, 0.0, 1.0));
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 260.0f + age_oss * 860.0f;
  out.represented_bone_count = 0u;  // Part of Sternum bone count

  const size_t nv = ct_sternum.positions.size() / 3u;
  if (nv < 24u) return out;
  const auto st = compute_stats(ct_sternum);

  // Locate exact inferior xiphisternal junction center on bottom 12 mm of CT Sternum
  Vec3 base_c{};
  float base_minx = 1e9f, base_maxx = -1e9f;
  float base_minz = 1e9f, base_maxz = -1e9f;
  int cnt = 0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = ct_sternum.positions[i * 3u];
    const float y = ct_sternum.positions[i * 3u + 1u];
    const float z = ct_sternum.positions[i * 3u + 2u];
    if (y <= st.bmin.y + 0.013f) {
      base_c = base_c + Vec3{x, y, z};
      base_minx = std::min(base_minx, x);
      base_maxx = std::max(base_maxx, x);
      base_minz = std::min(base_minz, z);
      base_maxz = std::max(base_maxz, z);
      ++cnt;
    }
  }
  if (cnt < 4) return out;
  base_c = base_c * (1.0f / static_cast<float>(cnt));
  const float x_mid = 0.5f * (base_minx + base_maxx);
  const float z_mid = 0.5f * (base_minz + base_maxz);

  const auto& bp = active_thorax_blueprint_params();
  float y_jug_x = -1e9f;
  for (size_t i = 0; i < nv; ++i) {
    if (std::fabs(ct_sternum.positions[i * 3u] - st.mean.x) < 0.012f) {
      y_jug_x = std::max(y_jug_x, ct_sternum.positions[i * 3u + 1u]);
    }
  }
  if (y_jug_x < st.bmin.y) y_jug_x = st.bmax.y;
  const float l_st_x = std::max(0.08f, y_jug_x - st.bmin.y);
  const float half_w_base = std::clamp(0.42f * (base_maxx - base_minx), 0.0046f, 0.0078f) * bp.xiphoid_w_scale;
  const float len = std::clamp(l_st_x * bp.xiphoid_len_frac, 0.022f, 0.048f);

  // Classic anatomical adult sword-tip / tapered-oval Processus xiphoideus (Akin et al. PMID:20721551):
  //   - Narrowed root buried 6.5 mm up inside inferior Corpus sterni (ZERO protruding top corners!)
  //   - Flat slender profile flush with lower sternum, gently curving ventrally and tapering to a rounded apex!
  constexpr int kRows = 14;
  constexpr int kCols = 18;
  std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
  std::vector<uint8_t> vmat(static_cast<size_t>(kRows * kCols + 2), 0u);
  std::vector<uint8_t> vao(static_cast<size_t>(kRows * kCols + 2), 234u);

  for (int r = 0; r < kRows; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRows - 1);  // 0 = buried root .. 1 = tapered sword tip
    const float y_cur = st.bmin.y + 0.0065f - (len + 0.0065f) * u;
    const float z_cur = (z_mid - 0.0005f) + 0.0006f * smoothstepf_local(0.08f, 0.35f, u) + 0.0012f * u * u;

    // Buried narrow root (u < 0.24) blended smoothly with digitized blueprint Xiphoid silhouette (`kBlueprintXiphoidHalfW`)!
    float w_prof = 1.0f;
    if (u < 0.24f) {
      const float q = u / 0.24f;
      w_prof = 0.68f + 0.30f * smoothstepf_local(0.0f, 1.0f, q);
    } else if (u < 0.80f) {
      const float q = (u - 0.24f) / 0.56f;
      w_prof = 0.98f * (1.0f - 0.36f * std::pow(q, 1.25f));
    } else {
      const float q = std::clamp((u - 0.80f) / 0.20f, 0.0f, 0.990f);
      w_prof = 0.62f * std::sqrt(std::max(0.05f, 1.0f - q * q));
    }
    const float u_free_tip_to_root = 1.0f - std::clamp((st.bmin.y - y_cur) / len, 0.0f, 1.0f);
    const float root_tuck = (y_cur > st.bmin.y) ? (0.72f + 0.28f * std::clamp(1.0f - (y_cur - st.bmin.y) / 0.0065f, 0.0f, 1.0f)) : 1.0f;
    const float bp_rx = sample_blueprint_xiphoid_half_w(u_free_tip_to_root) * l_st_x * bp.xiphoid_w_scale * root_tuck;
    const float rx_base = half_w_base * w_prof;
    const float rx = rx_base * (1.0f - bp.sternum_profile_blend) + bp_rx * bp.sternum_profile_blend;
    // Clinical MDCT adult sagittal thickness of Processus xiphoideus (Akin et al. n=500: mean 7.3 mm;
    // Xie et al. n=943: mean 8.25 mm; smoothly seated into lower Corpus sterni ~6.6-7.6 mm tapering to ~3.0-3.5 mm tip!)
    const float is_male_x = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
    const float st_base_rz = std::clamp(0.46f * (base_maxz - base_minz), 0.0027f, 0.0044f);
    const float rz_prox = std::max(st_base_rz, 0.0033f + 0.0005f * is_male_x);
    const float rz_dist = 0.00155f + 0.00025f * is_male_x;
    const float rz_env = (u > 0.80f) ? std::sqrt(std::max(0.14f, 1.0f - std::pow((u - 0.80f) / 0.20f, 2.0f))) : 1.0f;
    const float rz_root = (u < 0.18f) ? (0.76f + 0.24f * (u / 0.18f)) : 1.0f;
    const float rz = std::clamp((rz_prox * (1.0f - u) + rz_dist * u) * rz_env * rz_root, 0.0011f, 0.0044f);

    // Subtle age-dependent perichondrial hyaline tip sheen (young 23y: 0.52 cartilaginous spatulate tip; elderly 82y: ossified bone)
    const float tip_cart = (1.0f - age_oss) * 0.52f * std::clamp((u - 0.30f) / 0.62f, 0.0f, 1.0f);
    const uint8_t vm_row = (tip_cart > 0.015f)
                               ? static_cast<uint8_t>(std::clamp(100 + static_cast<int>(std::lround(tip_cart * 100.0f)), 101, 200))
                               : 0u;
    // Subtle anatomical xiphisternal synchondrosis crease AO right around u=0.19 (fades with age synostosis!)
    const float xiph_crease = (1.0f - 0.75f * age_oss) * std::exp(-std::pow((u - 0.19f) / 0.065f, 2.0f));
    const float fovea_u = std::exp(-std::pow((u - 0.56f) / 0.13f, 2.0f));

    for (int c = 0; c < kCols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
      const float ct = std::cos(th), st_a = std::sin(th);
      const float ex = std::copysign(std::pow(std::fabs(ct), 0.82f), ct);
      const float ez = std::copysign(std::pow(std::fabs(st_a), 0.86f), st_a);
      // Subtle anatomical anterior midline xiphoid fovea/dimple (OpenStax 721a / Gray's 115) + fine cortical wave
      const float mid_w = std::exp(-std::pow(ex / 0.34f, 2.0f)) * std::max(0.0f, st_a);
      const float fovea_dz = -0.00055f * fovea_u * mid_w;
      const float org_dz = 0.00014f * std::sin(u * 19.0f + ex * 4.5f) * std::sin(u * kPi);
      const size_t idx = static_cast<size_t>(r * kCols + c);
      grid[idx] = {x_mid + ex * rx, y_cur, z_cur + ez * rz + fovea_dz + org_dz};
      vmat[idx] = vm_row;
      const float ao_v = 236.0f - 28.0f * xiph_crease - 16.0f * fovea_u * mid_w;
      vao[idx] = static_cast<uint8_t>(std::clamp(ao_v, 192.0f, 240.0f));
    }
  }
  // Cap center vertices inherit proximal & distal ring material/AO
  vmat[static_cast<size_t>(kRows * kCols)] = 0u;
  vmat[static_cast<size_t>(kRows * kCols + 1)] = vmat[static_cast<size_t>((kRows - 1) * kCols)];
  vao[static_cast<size_t>(kRows * kCols)] = 232u;
  vao[static_cast<size_t>(kRows * kCols + 1)] = 236u;

  append_grid_surface(out, kRows, kCols, true, true, grid);
  compute_normals_and_ao(out, 234u);
  out.vertex_material = std::move(vmat);
  out.vertex_ao = std::move(vao);
  return out;
}

ProceduralBoneMesh build_ct_anchored_styloid_processes(
    const ProceduralBoneMesh& ct_head, const BodyGenome& genome, bool right_only) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:52869";
  out.name = right_only ? "StyloidProcess_R" : "StyloidProcesses_LR";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1380.0f;
  out.represented_bone_count = 0u;  // Process of Temporal bone

  const size_t nv = ct_head.positions.size() / 3u;
  if (nv < 120u) return out;
  const auto hs = compute_stats(ct_head);
  const float is_male = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float len = 0.0255f + 0.0035f * is_male;  // Clinical adult styloid process: 25.5-29.0 mm

  for (float sgn : {-1.0f, 1.0f}) {
    if (right_only && sgn > 0.0f) continue;
    // Anchor under the petrous temporal tympanic plate (anteromedial to mastoid apex!)
    Vec3 base{
        hs.mean.x + sgn * 0.0445f,
        hs.mean.y - 0.0435f,
        hs.mean.z - 0.0155f,
    };
    // Refine anchor directly onto the nearest inferior cranial base vertices in the tympanic-mastoid zone
    Vec3 sum{};
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_head.positions[i * 3u];
      const float y = ct_head.positions[i * 3u + 1u];
      const float z = ct_head.positions[i * 3u + 2u];
      if (std::fabs(x - base.x) < 0.014f && std::fabs(z - base.z) < 0.014f &&
          y < hs.mean.y - 0.026f && y > hs.bmin.y + 0.008f) {
        sum = sum + Vec3{x, y, z};
        ++cnt;
      }
    }
    if (cnt >= 6) {
      base = sum * (1.0f / static_cast<float>(cnt));
      base.y += 0.0035f;  // Root embedded cleanly into tympanic vaginal process!
    }
    // Projects downward, slightly forward (+Z) and medially (-sgn*X) toward hyoid lesser cornu
    const Vec3 dir = normalize({-sgn * 0.24f, -0.92f, 0.31f});
    const Vec3 tip = base + dir * len;
    append_hermite_tube(out, base, dir * (len * 0.9f), tip, dir * (len * 0.7f),
                        0.0022f, 0.0020f, 0.00055f, 0.00055f, 8, 10);
  }
  compute_normals_and_ao(out, 218u);
  return out;
}


}  // namespace bs::anatomy
