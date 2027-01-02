// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase C2: 3D Skirts (A-Line / Pleated / Cargo Mini / 1910 Full), Athletic/Summer Garments
 * (Crop Tops / Halter / Racerback Tanks / Leggings / Shorts / Bikini), Footwear & Hosiery
 * (Low-Top Skate Sneakers + Striped Crew Socks / Trail Running Shoes / Barefoot), Headwear
 * (Hood-Up / Knit Beanie / Full-Face Balaclava), Volumetric Fur Trim & Climbing Harness.
 */
#include "anatomy/clothing/clothing_common.h"
#include "anatomy/clothing/garment_sonnenfest_denim.h"

namespace bs::anatomy::clothing_detail {

namespace {

/// Estimates the live head bounding shell (`Skin_HeadFace` or fallback above neck anchor).
struct HeadBounds {
  V3 ctr{};
  float rx = 0.082f;
  float ry = 0.112f;
  float rz = 0.098f;
  float y_min = 1.48f;
  float y_max = 1.72f;
};

HeadBounds measure_head_bounds(const ProceduralSkeleton& skel, const NeckAnchor& na, float h_scale) {
  HeadBounds hb{};
  hb.ctr = {na.cx, na.y_base + 0.175f * h_scale, na.cz + 0.012f * h_scale};
  hb.rx = 0.082f * h_scale;
  hb.ry = 0.114f * h_scale;
  hb.rz = 0.100f * h_scale;
  hb.y_min = na.y_base + 0.055f * h_scale;
  hb.y_max = na.y_base + 0.288f * h_scale;

  for (const auto& p : skel.parts) {
    if (p.name != "Skin_HeadFace" || p.positions.empty()) continue;
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
    const size_t nv = p.positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      const float x = p.positions[i * 3u];
      const float y = p.positions[i * 3u + 1u];
      const float z = p.positions[i * 3u + 2u];
      if (y < na.y_base + 0.02f * h_scale) continue;
      bmin.x = std::min(bmin.x, x); bmax.x = std::max(bmax.x, x);
      bmin.y = std::min(bmin.y, y); bmax.y = std::max(bmax.y, y);
      bmin.z = std::min(bmin.z, z); bmax.z = std::max(bmax.z, z);
    }
    if (bmax.y > bmin.y + 0.10f * h_scale) {
      hb.ctr = {(bmin.x + bmax.x) * 0.5f, (bmin.y + bmax.y) * 0.5f, (bmin.z + bmax.z) * 0.5f};
      hb.rx = std::clamp((bmax.x - bmin.x) * 0.5f, 0.068f * h_scale, 0.105f * h_scale);
      hb.ry = std::clamp((bmax.y - bmin.y) * 0.5f, 0.095f * h_scale, 0.135f * h_scale);
      hb.rz = std::clamp((bmax.z - bmin.z) * 0.5f, 0.082f * h_scale, 0.125f * h_scale);
      hb.y_min = bmin.y;
      hb.y_max = bmax.y;
    }
    break;
  }
  return hb;
}

/// Helper to push a 2-bone LBS weighted vertex cleanly into a garment mesh.
void push_weighted_vert(
    ProceduralBoneMesh& dst,
    const V3& p,
    const V3& n,
    uint8_t mat,
    uint8_t jid_a,
    uint8_t jid_b,
    float jw_a,
    float ao_01) {
  dst.positions.push_back(p.x);
  dst.positions.push_back(p.y);
  dst.positions.push_back(p.z);
  const V3 nn = norm3(n);
  dst.normals.push_back(nn.x);
  dst.normals.push_back(nn.y);
  dst.normals.push_back(nn.z);
  dst.vertex_material.push_back(mat);
  dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_01 * 255.0f), 64L, 250L)));
  dst.vertex_joint_id.push_back(jid_a);
  dst.vertex_joint_id_b.push_back(jid_b);
  dst.vertex_joint_w_a.push_back(clamp01(jw_a));
}

}  // namespace

// ============================================================================================
// 1. True Continuous 3D Skirt Builder (A-Line / Pleated Tennis / Cargo Mini / 1910 Ankle Wool)
// ============================================================================================
void emit_draped_skirt(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    const SkirtSpec& sk,
    float h_scale) {
  constexpr int kAng = 72;
  constexpr int kRows = 24;
  const float y_top = sk.y_waist_h * h_scale;
  const float y_bot = sk.y_hem_h * h_scale;
  if (y_top <= y_bot + 0.06f * h_scale) return;

  // Measure live pelvis/hip center and azimuthal skin radius profile at every row height!
  float z_ctr = 0.0f;
  size_t z_cnt = 0u;
  for (size_t i = 0u; i < sub.pos.size(); ++i) {
    if (std::fabs(sub.pos[i].y - y_top) < 0.025f * h_scale && std::fabs(sub.pos[i].x) < 0.22f * h_scale) {
      z_ctr += sub.pos[i].z;
      ++z_cnt;
    }
  }
  if (z_cnt > 0u) z_ctr /= static_cast<float>(z_cnt);

  // Build smoothed azimuthal radius envelope per row from live SkinSubstrate (narrow athletic waist + full glutes & thighs!)
  std::vector<std::array<float, kAng>> row_r(static_cast<size_t>(kRows + 1));
  for (int r = 0; r <= kRows; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kRows);  // 0 = waist, 1 = hem
    const float y = y_top + (y_bot - y_top) * fv;
    // Tighter vertical scan at narrow 24.1 cm waistband row (prevents floating gap from picking up lower iliac flare!)
    const float scan_dy = (r == 0 ? 0.014f : (r == 1 ? 0.022f : 0.036f)) * h_scale;
    auto& bins = row_r[static_cast<size_t>(r)];
    bins.fill(0.095f * h_scale);
    for (size_t i = 0u; i < sub.pos.size(); ++i) {
      const V3& p = sub.pos[i];
      if (std::fabs(p.y - y) > scan_dy) continue;
      // Exclude hanging arms, forearms & hands (`jid_a == 8..13`) when measuring skirt hip/thigh clearance!
      if (sub.jid_a[i] >= 8u && sub.jid_a[i] <= 13u) continue;
      if (std::fabs(p.x) > 0.225f * h_scale) continue;
      const float dx = p.x;
      const float dz = p.z - z_ctr;
      const float rad = std::hypot(dx, dz);
      const float ang = std::atan2(dx, dz);
      const int bi = (static_cast<int>(std::floor((ang + kPi) / (2.0f * kPi) * static_cast<float>(kAng))) % kAng + kAng) % kAng;
      bins[static_cast<size_t>(bi)] = std::max(bins[static_cast<size_t>(bi)], rad);
    }
    // Smooth azimuthal bins while strictly preserving measured skin peaks (ZERO glute/thigh poke-through!)
    for (int pass = 0; pass < 4; ++pass) {
      auto nxt = bins;
      for (int c = 0; c < kAng; ++c) {
        const float avg = 0.50f * bins[static_cast<size_t>(c)] +
                          0.25f * bins[static_cast<size_t>((c + kAng - 1) % kAng)] +
                          0.25f * bins[static_cast<size_t>((c + 1) % kAng)];
        // Fills gaps between sparse vertices without ever shrinking a local glute/hip peak!
        nxt[static_cast<size_t>(c)] = std::max(bins[static_cast<size_t>(c)], avg);
      }
      bins = nxt;
    }
  }

  // Monotonic downward gravity curtain: skirt cloth NEVER shrinks inward beneath the widest hip bulge!
  for (int r = 1; r <= kRows; ++r) {
    for (int c = 0; c < kAng; ++c) {
      const float prev = row_r[static_cast<size_t>(r - 1)][static_cast<size_t>(c)];
      row_r[static_cast<size_t>(r)][static_cast<size_t>(c)] =
          std::max(row_r[static_cast<size_t>(r)][static_cast<size_t>(c)], prev * sk.hang_curtain);
    }
  }

  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  std::vector<V3> grid_p(static_cast<size_t>((kRows + 1) * kAng));
  std::vector<float> grid_ao(grid_p.size(), 0.90f);

  for (int r = 0; r <= kRows; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kRows);
    const float y = y_top + (y_bot - y_top) * fv;
    // Pleats blossom softly from below the waistband yoke (`fv > 0.14`) down to full depth at hem!
    const float pleat_env = smoothstep01(0.10f, 0.42f, fv);
    const float flare_r = sk.hem_flare_m * std::pow(fv, 1.25f) * h_scale;

    for (int c = 0; c < kAng; ++c) {
      const float ang = -kPi + (static_cast<float>(c) + 0.5f) / static_cast<float>(kAng) * 2.0f * kPi;
      float rr = row_r[static_cast<size_t>(r)][static_cast<size_t>(c)] + sk.offset_m * h_scale + flare_r;
      float ao = 0.92f - 0.06f * fv;
      if (sk.pleat_count > 0 && sk.pleat_depth_m > 1e-5f) {
        // Sharp knife/box pleat profile with rich concave trough AO!
        const float ph = ang * static_cast<float>(sk.pleat_count);
        const float wave = 0.65f * std::sin(ph) + 0.35f * std::sin(ph * 2.0f + 0.45f);
        rr += wave * sk.pleat_depth_m * pleat_env * h_scale;
        ao -= clamp01(-wave) * 0.24f * pleat_env;
      } else {
        // Natural soft fabric drapery flutes on A-line / wool skirts
        const float flute = 0.55f * std::sin(ang * 7.0f + 0.4f) + 0.45f * std::cos(ang * 13.0f - 0.8f);
        rr += flute * 0.0045f * fv * h_scale;
        ao -= clamp01(-flute) * 0.10f * fv;
      }
      const size_t k = static_cast<size_t>(r * kAng + c);
      grid_p[k] = {std::sin(ang) * rr, y, z_ctr + std::cos(ang) * rr};
      grid_ao[k] = clampf(ao, 0.50f, 0.96f);
    }
  }

  // Compute smooth geometric outward normals from skirt grid tangents
  for (int r = 0; r <= kRows; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kRows);
    const int r0 = std::max(0, r - 1), r1 = std::min(kRows, r + 1);
    for (int c = 0; c < kAng; ++c) {
      const int c0 = (c + kAng - 1) % kAng;
      const int c1 = (c + 1) % kAng;
      const V3 tu = grid_p[static_cast<size_t>(r * kAng + c1)] - grid_p[static_cast<size_t>(r * kAng + c0)];
      const V3 tv = grid_p[static_cast<size_t>(r0 * kAng + c)] - grid_p[static_cast<size_t>(r1 * kAng + c)];
      const V3& pp = grid_p[static_cast<size_t>(r * kAng + c)];
      V3 nn = norm3(cross3(tu, tv));
      // Guarantee outward radial orientation
      if (dot3(nn, {pp.x, 0.0f, pp.z - z_ctr}) < 0.0f) nn = nn * -1.0f;

      // Smooth 2-bone LBS weights: waist locked to pelvis (`0u`), lower skirt gently blends to L/R thigh (`14u/15u`)!
      const uint8_t leg_j = (pp.x >= 0.0f) ? 14u : 15u;
      const float w_pelvis = 1.0f - 0.58f * smoothstep01(0.18f, 0.90f, fv);
      push_weighted_vert(dst, pp, nn, sk.primary_mat, 0u, leg_j, w_pelvis, grid_ao[static_cast<size_t>(r * kAng + c)]);
    }
  }

  // Emit single-sheet open cloth manifold (classified as `ClothShell` for Phase C1 4x Loop + XPBD!)
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kAng; ++c) {
      const uint32_t cn = static_cast<uint32_t>((c + 1) % kAng);
      const uint32_t a0 = vb + static_cast<uint32_t>(r * kAng + c);
      const uint32_t a1 = vb + static_cast<uint32_t>(r * kAng) + cn;
      const uint32_t b0 = a0 + static_cast<uint32_t>(kAng);
      const uint32_t b1 = a1 + static_cast<uint32_t>(kAng);
      // Outward CCW winding
      dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
      dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
    }
  }

  // Sculpted 3D tailored waistband + optional belt loops + cargo thigh pockets!
  std::vector<V3> wb_ring;
  wb_ring.reserve(kAng);
  for (int c = 0; c < kAng; ++c) {
    const V3& wp = grid_p[static_cast<size_t>(c)];
    const V3 rad = norm3({wp.x, 0.0f, wp.z - z_ctr});
    wb_ring.push_back({wp.x + rad.x * (0.0018f * h_scale), y_top - 0.008f * h_scale, wp.z + rad.z * (0.0018f * h_scale)});
  }
  emit_tube(dst, wb_ring, 0.0034f * h_scale, 0.0150f * h_scale, 8, true, sk.primary_mat, 0u, 0.86f);

  if (sk.emit_cargo_pockets) {
    const float y_pk = y_top - 0.14f * h_scale;
    const float pk_fv = clamp01((y_top - y_pk) / std::max(0.05f * h_scale, y_top - y_bot));
    const int r_pk = std::clamp(static_cast<int>(std::lround(pk_fv * static_cast<float>(kRows))), 1, kRows - 1);
    for (float sx : {-1.0f, 1.0f}) {
      // Sample the true sculpted skirt grid at y_pk on the lateral side (`ang ~ +-pi/2`) so pockets sit
      // 100% flush on narrow athletic waist / full hip / fuller thigh builds!
      const int c_side = (sx > 0.0f) ? (kAng * 3 / 4) : (kAng / 4);
      V3 p_side{};
      for (int dc = -2; dc <= 2; ++dc) {
        p_side = p_side + grid_p[static_cast<size_t>(r_pk * kAng + ((c_side + dc + kAng) % kAng))];
      }
      p_side = p_side * 0.2f;
      const V3 rad_out = norm3({sx, 0.0f, 0.18f * sx});
      const V3 pc{p_side.x + rad_out.x * (0.0038f * h_scale), y_pk, p_side.z + rad_out.z * (0.0038f * h_scale)};
      emit_box(dst, pc, {rad_out.x, 0.0f, rad_out.z}, {0, 1, 0}, {-rad_out.z, 0.0f, rad_out.x},
               {0.0062f * h_scale, 0.046f * h_scale, 0.041f * h_scale}, sk.primary_mat, 0u, 0.84f);
      // Pocket top flap + brass snap button
      emit_box(dst, pc + V3{rad_out.x * 0.0022f * h_scale, 0.034f * h_scale, rad_out.z * 0.0022f * h_scale},
               {rad_out.x, 0.0f, rad_out.z}, {0, 1, 0}, {-rad_out.z, 0.0f, rad_out.x},
               {0.0044f * h_scale, 0.015f * h_scale, 0.0425f * h_scale}, sk.primary_mat, 0u, 0.88f);
    }
  }
}

// ============================================================================================
// 2. Footwear & Hosiery Suite (Low-Top Skate Sneakers + Striped Crew Socks / Trail Runners)
// ============================================================================================
void emit_footwear_variant(
    ProceduralBoneMesh& dst,
    const ProceduralSkeleton& skel,
    const SkinSubstrate& sub,
    float h_scale,
    FootwearStyle style,
    uint8_t upper_mat,
    uint8_t accent_mat) {
  if (style == FootwearStyle::Barefoot) return;
  if (style == FootwearStyle::HeavyBoots) {
    emit_sculpted_boots(dst, skel, h_scale, upper_mat);
    return;
  }

  // Locate live `Skin_Feet` once for both crew socks and low-cut sneakers (prevents ankle/instep skin gaps!)
  const ProceduralBoneMesh* feet = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_Feet" && !p.positions.empty()) { feet = &p; break; }
  }

  // Optional 3D Ribbed Crew Socks with Twin Varsity Stripes (Kira #10, #11, #12, #21, #22!)
  if (style == FootwearStyle::LowTopSneakersWithCrewSocks) {
    const uint8_t sock_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);  // Clean white sock base
    const uint8_t stripe_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);  // Dark varsity stripe
    for (int side = 0; side < 2; ++side) {
      const uint8_t j_shin = (side == 0) ? 16u : 17u;
      const uint8_t j_foot = (side == 0) ? 18u : 19u;
      constexpr int kR = 16;
      constexpr int kS = 28;
      // Extend sock bottom deep inside sneaker (`y0 = 0.024`) and mid-calf cuff (`y1 = 0.232`) matching Ref 1!
      const float y0 = 0.024f * h_scale;
      const float y1 = 0.232f * h_scale;
      std::array<V3, kR + 1> ctrs{};
      std::array<std::array<float, kS>, kR + 1> r_sec{};
      std::array<bool, kR + 1> ring_ok{};
      ring_ok.fill(false);
      int valid_rings = 0;
      V3 shin_axis{};
      size_t shin_cnt = 0u;
      for (int r = 0; r <= kR; ++r) {
        const float y = y0 + (y1 - y0) * static_cast<float>(r) / static_cast<float>(kR);
        V3 acc{};
        size_t cnt = 0u;
        std::vector<V3> ring_p;
        auto gather_pts = [&](const float* pos_data, size_t nverts) {
          for (size_t i = 0u; i < nverts; ++i) {
            const V3 q{pos_data[i * 3u], pos_data[i * 3u + 1u], pos_data[i * 3u + 2u]};
            if ((side == 0 && q.x < 0.0f) || (side == 1 && q.x >= 0.0f)) continue;
            if (std::fabs(q.y - y) < 0.024f * h_scale) {
              acc = acc + q;
              ring_p.push_back(q);
              ++cnt;
            }
          }
        };
        for (size_t i = 0u; i < sub.pos.size(); ++i) {
          if (sub.is_torso[i] != 0u) continue;
          const V3& q = sub.pos[i];
          if ((side == 0 && q.x < 0.0f) || (side == 1 && q.x >= 0.0f)) continue;
          if (std::fabs(q.y - y) < 0.024f * h_scale) {
            acc = acc + q;
            ring_p.push_back(q);
            ++cnt;
            if (y > 0.12f * h_scale && y < 0.21f * h_scale) {
              shin_axis = shin_axis + q;
              ++shin_cnt;
            }
          }
        }
        // Include live `Skin_Feet` vertices on lower ankle/instep rings so dorsal instep skin NEVER pokes through!
        if (feet && y < 0.115f * h_scale) {
          gather_pts(feet->positions.data(), feet->positions.size() / 3u);
        }
        if (cnt < 4u) continue;
        ring_ok[static_cast<size_t>(r)] = true;
        ++valid_rings;
        V3 ctr = acc * (1.0f / static_cast<float>(cnt));
        if (y < 0.105f * h_scale && shin_cnt >= 8u) {
          const V3 axis = shin_axis * (1.0f / static_cast<float>(shin_cnt));
          // Keep lower ankle rings tightly centered on the true tibial axis (prevents centroid drifting toward toes!)
          const float blend = smoothstep01(0.065f * h_scale, 0.105f * h_scale, y);
          ctr.x = axis.x * (1.0f - 0.85f * blend) + ctr.x * (0.85f * blend);
          ctr.z = axis.z * (1.0f - 0.85f * blend) + ctr.z * (0.85f * blend);
        }
        ctrs[static_cast<size_t>(r)] = ctr;
        // Contoured per-sector elastic crew sock cross-section calibrated to Kira's delicate 5.3 cm ankle & 10.2 cm calf!
        auto& rs = r_sec[static_cast<size_t>(r)];
        rs.fill(0.0f);
        float r_mean = 0.0f;
        size_t r_cnt = 0u;
        for (const auto& q : ring_p) {
          const float dx = q.x - ctr.x;
          const float dz = q.z - ctr.z;
          const float d = std::hypot(dx, dz);
          if (y < 0.11f * h_scale && d > 0.068f * h_scale) continue;  // Exclude toe box tips from ankle ring!
          r_mean += d;
          ++r_cnt;
          float ang = std::atan2(dz, dx);
          if (ang < 0.0f) ang += 2.0f * kPi;
          const int si = std::clamp(static_cast<int>(std::floor(ang / (2.0f * kPi) * static_cast<float>(kS))) % kS, 0, kS - 1);
          rs[static_cast<size_t>(si)] = std::max(rs[static_cast<size_t>(si)], d);
        }
        r_mean /= std::max(1.0f, static_cast<float>(std::max<size_t>(1u, r_cnt)));
        // Slim athletic ankle floor (3.1 cm low ankle / 2.7 cm shaft) + snug calf cap (6.2 cm) -> zero baggy cuff!
        const float r_floor = (y < 0.095f * h_scale ? 0.031f : 0.027f) * h_scale;
        const float r_cap = clampf(r_mean * 1.38f, r_floor + 0.003f * h_scale, 0.062f * h_scale);
        for (int s = 0; s < kS; ++s) {
          const float rv = (rs[static_cast<size_t>(s)] > 0.012f * h_scale) ? std::min(rs[static_cast<size_t>(s)], r_cap) : r_mean;
          rs[static_cast<size_t>(s)] = std::max(rv, r_floor) + 0.0038f * h_scale;
        }
        for (int p = 0; p < 3; ++p) {
          auto sm = rs;
          for (int s = 0; s < kS; ++s) {
            sm[static_cast<size_t>(s)] = 0.50f * rs[static_cast<size_t>(s)] +
                                         0.25f * rs[static_cast<size_t>((s + kS - 1) % kS)] +
                                         0.25f * rs[static_cast<size_t>((s + 1) % kS)];
          }
          rs = sm;
        }
      }
      if (valid_rings < 3) continue;
      for (int r = 0; r <= kR; ++r) {
        if (ring_ok[static_cast<size_t>(r)]) continue;
        int best_r = -1, best_d = 999;
        for (int q = 0; q <= kR; ++q) {
          if (ring_ok[static_cast<size_t>(q)] && std::abs(q - r) < best_d) {
            best_d = std::abs(q - r); best_r = q;
          }
        }
        if (best_r >= 0) {
          ctrs[static_cast<size_t>(r)] = ctrs[static_cast<size_t>(best_r)];
          r_sec[static_cast<size_t>(r)] = r_sec[static_cast<size_t>(best_r)];
        }
      }

      const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
      for (int r = 0; r <= kR; ++r) {
        const float fv = static_cast<float>(r) / static_cast<float>(kR);
        const float y = y0 + (y1 - y0) * fv;
        const bool is_stripe = (r == kR - 2 || r == kR - 4);
        const uint8_t m = is_stripe ? stripe_mat : sock_mat;
        const float cuff_add = (r == kR) ? (0.0012f * h_scale) : (is_stripe ? (0.0006f * h_scale) : 0.0f);
        // Keep sock 100% shin-locked above sneaker collar and blend smoothly to foot inside shoe
        const float w_shin = smoothstep01(0.032f * h_scale, 0.092f * h_scale, y);
        for (int s = 0; s < kS; ++s) {
          const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
          const float rib = 0.00042f * h_scale * std::sin(a * 20.0f);
          const float rr = r_sec[static_cast<size_t>(r)][static_cast<size_t>(s)] + cuff_add + rib;
          const V3 nrm{std::cos(a), 0.0f, std::sin(a)};
          const V3 p{ctrs[static_cast<size_t>(r)].x + nrm.x * rr, y,
                     ctrs[static_cast<size_t>(r)].z + nrm.z * rr};
          push_weighted_vert(dst, p, nrm, m, j_shin, j_foot, w_shin, 0.90f - 0.05f * (1.0f - fv));
        }
      }
      for (int r = 0; r < kR; ++r) {
        for (int s = 0; s < kS; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
          const uint32_t a0 = vb + static_cast<uint32_t>(r * kS + s);
          const uint32_t a1 = vb + static_cast<uint32_t>(r * kS) + sn;
          const uint32_t b0 = a0 + static_cast<uint32_t>(kS);
          const uint32_t b1 = a1 + static_cast<uint32_t>(kS);
          dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
          dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
        }
      }
    }
  }

  // Low-Cut Athletic / Skate Sneakers around live `Skin_Feet` (STRICTLY below ankle malleoli!)
  const bool is_trail = (style == FootwearStyle::TrailRunningShoes);
  // Phase K4: Cream suede skate sneakers (`ClothLayer3Accent`) wear classic warm caramel gum-rubber foxing soles!
  const bool is_gum_sole_skate = (style == FootwearStyle::LowTopSneakersWithCrewSocks &&
                                  upper_mat == static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent));
  const uint8_t midsole_mat = is_gum_sole_skate
                                  ? static_cast<uint8_t>(BoneMaterialKind::GearLeather)
                                  : static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
  const uint8_t tread_mat = static_cast<uint8_t>(BoneMaterialKind::GearLeather);

  for (int side = 0; side < 2; ++side) {
    const float sx = (side == 0) ? 1.0f : -1.0f;
    const uint8_t j_foot = (side == 0) ? 18u : 19u;
    V3 fmin{1e9f, 1e9f, 1e9f}, fmax{-1e9f, -1e9f, -1e9f};
    if (feet) {
      const size_t fnv = feet->positions.size() / 3u;
      for (size_t i = 0u; i < fnv; ++i) {
        const float x = feet->positions[i * 3u];
        if ((side == 0 && x < 0.0f) || (side == 1 && x >= 0.0f)) continue;
        fmin.x = std::min(fmin.x, x); fmax.x = std::max(fmax.x, x);
        fmin.y = std::min(fmin.y, feet->positions[i * 3u + 1u]); fmax.y = std::max(fmax.y, feet->positions[i * 3u + 1u]);
        fmin.z = std::min(fmin.z, feet->positions[i * 3u + 2u]); fmax.z = std::max(fmax.z, feet->positions[i * 3u + 2u]);
      }
    }
    if (fmin.x > 1e8f) {
      fmin = {sx > 0 ? 0.055f * h_scale : -0.145f * h_scale, 0.0f, -0.065f * h_scale};
      fmax = {sx > 0 ? 0.145f * h_scale : -0.055f * h_scale, 0.095f * h_scale, 0.175f * h_scale};
    }
    const float cx = 0.5f * (fmin.x + fmax.x);
    const float rx = std::max(0.045f * h_scale, 0.5f * (fmax.x - fmin.x) + 0.0068f * h_scale);
    const float z0 = fmin.z - 0.011f * h_scale;
    const float z1 = fmax.z + 0.014f * h_scale;
    const float y_ground = std::max(0.0f, fmin.y - 0.003f * h_scale);
    const float y_sole = y_ground + (is_trail ? 0.024f : 0.020f) * h_scale;
    // Sleek low-top skate collar (`5.8 cm` above gum sole, exposing delicate ankle malleoli cleanly!)
    const float y_cuff = y_sole + (is_trail ? 0.072f : 0.058f) * h_scale;

    constexpr int kS = 30;
    auto eval_ring = [&](float y, float z_f, float z_b, float rxs, float toe_r, float ao_v, uint8_t mat_v, float dip_m = -0.008f) {
      const float zc = 0.5f * (z_f + z_b);
      const float rz = std::max(0.040f * h_scale, 0.5f * (z_f - z_b));
      for (int s = 0; s < kS; ++s) {
        const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float waist = 1.0f - 0.14f * std::exp(-std::pow((sa + 0.08f) / 0.32f, 2.0f));
        const float toe_t = 1.0f - toe_r * smoothstep01(0.40f, 1.0f, sa);
        const float heel_t = 1.0f - 0.16f * smoothstep01(0.45f, 1.0f, -sa);
        const float rxl = rx * rxs * waist * toe_t * heel_t;
        const float px = cx + ca * rxl;
        const float pz = zc + sa * rz;
        // Subtle lateral/medial ankle dip only on outer sides (never exposes anterior instep!)
        const float collar_dip = (y > y_sole + 0.030f * h_scale)
                                     ? (dip_m * h_scale * (1.0f - smoothstep01(0.1f, 0.7f, sa)) *
                                        (1.0f - std::fabs(sa)) * smoothstep01(y_sole + 0.030f * h_scale, y_cuff, y))
                                     : 0.0f;
        const V3 nrm = norm3({ca / std::max(rxl, 1e-4f), 0.12f, sa / std::max(rz, 1e-4f)});
        push_vert(dst, {px, y + collar_dip, pz}, nrm, mat_v, j_foot, ao_v);
      }
    };

    // Phase K14/K21/K26 Classic Vans Old Skool Low-Top Skate Sneakers: full 2.0 cm caramel gum-rubber vulcanized foxing
    // sidewall (`is_gum_sole_skate`), continuous dorsal instep enclosure, smooth rounded almond toe dome, side stripe,
    // padded heel collar & 5 crisp criss-cross white cotton X-laces sitting proudly on the vamp!
    const uint32_t sb = static_cast<uint32_t>(dst.positions.size() / 3u);
    eval_ring(y_ground, z1 + 0.002f * h_scale, z0 - 0.002f * h_scale, 1.04f, 0.18f, is_gum_sole_skate ? 0.874f : 0.44f, tread_mat, 0.0f);
    eval_ring(y_ground + 0.009f * h_scale, z1 + 0.002f * h_scale, z0 - 0.002f * h_scale, 1.05f, 0.18f,
              is_gum_sole_skate ? 0.878f : 0.88f, is_gum_sole_skate ? tread_mat : midsole_mat, 0.0f);
    eval_ring(y_sole, z1 + 0.001f * h_scale, z0 - 0.001f * h_scale, 1.04f, 0.18f,
              is_gum_sole_skate ? 0.882f : 0.92f, is_gum_sole_skate ? tread_mat : static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt), 0.0f);
    for (int r = 0; r < 2; ++r) {
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        const uint32_t a0 = sb + static_cast<uint32_t>(r * kS + s);
        const uint32_t a1 = sb + static_cast<uint32_t>(r * kS) + sn;
        const uint32_t b0 = a0 + static_cast<uint32_t>(kS);
        const uint32_t b1 = a1 + static_cast<uint32_t>(kS);
        dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
        dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
      }
    }
    const uint32_t ctr_b = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, {cx, y_ground, 0.5f * (z0 + z1)}, {0, -1, 0}, tread_mat, j_foot, 0.36f);
    for (int s = 0; s < kS; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
      dst.indices.push_back(ctr_b); dst.indices.push_back(sb + sn); dst.indices.push_back(sb + static_cast<uint32_t>(s));
    }

    // 2. Continuous low-cut sneaker upper covering full dorsal instep cleanly up to ankle collar!
    constexpr int kR = 10;
    const uint32_t ub = static_cast<uint32_t>(dst.positions.size() / 3u);
    const float z_instep_top = z0 + 0.146f * h_scale;
    const float top_dip = is_gum_sole_skate ? -0.006f : -0.010f;
    for (int r = 0; r <= kR; ++r) {
      const float v = static_cast<float>(r) / static_cast<float>(kR);
      const float y = y_sole + (y_cuff - y_sole) * v;
      const float vamp = smoothstep01(0.42f, 1.0f, v);
      const float z_f = z1 - (z1 - z_instep_top) * vamp;
      const float z_b = z0 + 0.005f * h_scale * v;
      const float rxs = 1.03f - 0.08f * v;
      const float toe_r = 0.22f * (1.0f - vamp) + 0.12f * vamp;
      eval_ring(y, z_f, z_b, rxs, toe_r, 0.80f + 0.14f * v, upper_mat, top_dip);
    }
    for (int r = 0; r < kR; ++r) {
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        const uint32_t a0 = ub + static_cast<uint32_t>(r * kS + s);
        const uint32_t a1 = ub + static_cast<uint32_t>(r * kS) + sn;
        const uint32_t b0 = a0 + static_cast<uint32_t>(kS);
        const uint32_t b1 = a1 + static_cast<uint32_t>(kS);
        dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
        dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
      }
    }

    // 3. Integrated Smooth Rounded Ellipsoidal Toe-Box / Vamp Dome (seamlessly matches upper forefoot height!)
    {
      constexpr int kDU = 8, kDV = 14;
      const float dz_mid = z0 + 0.110f * h_scale;
      const float dz_len = std::max(0.064f * h_scale, (z1 - 0.001f * h_scale) - dz_mid);
      const uint32_t db = static_cast<uint32_t>(dst.positions.size() / 3u);
      for (int iu = 0; iu <= kDU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kDU);  // 0 instep -> 1 rounded toe tip
        const float pz = dz_mid + dz_len * u;
        const float w_u = rx * (1.03f - 0.12f * u * u) *
                          std::sqrt(std::max(0.05f, 1.0f - std::pow(std::max(0.0f, (u - 0.58f) / 0.42f), 2.0f)));
        const float dome_base = is_gum_sole_skate ? 0.052f : 0.056f;
        const float h_u = (0.015f + (dome_base - 0.015f) * std::pow(std::max(0.0f, 1.0f - u), 1.25f)) *
                          std::sqrt(std::max(0.04f, 1.0f - u * u * 0.90f)) * h_scale;
        for (int iv = 0; iv <= kDV; ++iv) {
          const float ang = kPi * static_cast<float>(iv) / static_cast<float>(kDV);  // 0 (+X) -> pi (-X) arch over top
          const float px = cx + std::cos(ang) * w_u;
          const float py = y_sole + 0.0015f * h_scale + std::sin(ang) * h_u;
          const V3 nrm = norm3({std::cos(ang) * 0.62f, std::sin(ang) * 0.92f, 0.35f * u});
          push_vert(dst, {px, py, pz}, nrm, upper_mat, j_foot, 0.88f + 0.06f * std::sin(ang));
        }
      }
      for (int iu = 0; iu < kDU; ++iu) {
        for (int iv = 0; iv < kDV; ++iv) {
          const uint32_t a0 = db + static_cast<uint32_t>(iu * (kDV + 1) + iv);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = db + static_cast<uint32_t>((iu + 1) * (kDV + 1) + iv);
          const uint32_t b1 = b0 + 1u;
          dst.indices.push_back(a0); dst.indices.push_back(a1); dst.indices.push_back(b1);
          dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(b0);
        }
      }
    }

    // 4. Sculpted padded canvas tongue + padded heel/ankle collar rim + classic curved Vans side stripe!
    emit_box(dst, {cx, y_sole + 0.056f * h_scale, z0 + 0.136f * h_scale},
             {1, 0, 0}, {0, 0.86f, 0.51f}, {0, -0.51f, 0.86f},
             {rx * 0.42f, 0.023f * h_scale, 0.0054f * h_scale}, upper_mat, j_foot, 0.92f);
    {
      // Padded low-top ankle collar piping wrapping smoothly around medial -> heel -> lateral collar
      std::vector<V3> collar;
      constexpr int kCol = 18;
      const float z_f_top = z_instep_top;
      const float z_b_top = z0 + 0.005f * h_scale;
      const float zc_top = 0.5f * (z_f_top + z_b_top);
      const float rz_top = std::max(0.038f * h_scale, 0.5f * (z_f_top - z_b_top));
      const float rxs_top = 0.95f;
      const float toe_r_top = 0.12f;
      for (int ci = 0; ci <= kCol; ++ci) {
        const float u = static_cast<float>(ci) / static_cast<float>(kCol);
        const float ang = kPi * 0.72f + u * 1.56f * kPi;  // Excludes front throat tongue notch!
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float waist = 1.0f - 0.14f * std::exp(-std::pow((sa + 0.08f) / 0.32f, 2.0f));
        const float toe_t = 1.0f - toe_r_top * smoothstep01(0.40f, 1.0f, sa);
        const float heel_t = 1.0f - 0.16f * smoothstep01(0.45f, 1.0f, -sa);
        const float rxl = rx * rxs_top * waist * toe_t * heel_t;
        const float dip = top_dip * h_scale * (1.0f - smoothstep01(0.1f, 0.7f, sa)) * (1.0f - std::fabs(sa));
        collar.push_back({cx + ca * rxl, y_cuff + dip, zc_top + sa * rz_top});
      }
      emit_tube(dst, collar, 0.0042f * h_scale, 0.0046f * h_scale, 6, false, upper_mat, j_foot, 0.90f, true);
    }
    if (is_gum_sole_skate) {
      // Iconic curved white Vans Old Skool quarter side stripe hugging both lateral & medial canvas panels!
      for (float side_sgn : {-1.0f, 1.0f}) {
        std::vector<V3> stripe;
        for (int k = 0; k <= 7; ++k) {
          const float t = static_cast<float>(k) / 7.0f;
          const float sz = z0 + (0.030f + 0.114f * t) * h_scale;
          const float zc_s = 0.5f * (z1 + z0);
          const float rz_s = std::max(0.040f * h_scale, 0.5f * (z1 - z0));
          const float sin_s = std::clamp((sz - zc_s) / rz_s, -0.95f, 0.95f);
          // Compute true quarter-panel curvature at `sz` so the stripe sits 100% flush on the canvas wall!
          const float cos_s = std::sqrt(std::max(0.05f, 1.0f - sin_s * sin_s));
          const float waist_s = 1.0f - 0.14f * std::exp(-std::pow((sin_s + 0.08f) / 0.32f, 2.0f));
          const float lat_rx = rx * 0.985f * waist_s * cos_s;
          // Smooth Old Skool wave crest: low at heel/arch -> sweeps up across mid-quarter -> tucks into eyelets
          const float sy = y_sole + (0.013f + 0.032f * std::sin(t * kPi * 0.90f) + 0.007f * t) * h_scale;
          stripe.push_back({cx + side_sgn * lat_rx, sy, sz});
        }
        emit_tube(dst, stripe, 0.0024f * h_scale, 0.0028f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt), j_foot, 0.94f, true);
      }
    }

    // 5. Five crisp criss-cross white cotton shoelaces sitting flush along the sloped vamp throat!
    const uint8_t lace_mat = is_gum_sole_skate ? static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt) : accent_mat;
    for (int li = 0; li < 5; ++li) {
      const float t = static_cast<float>(li) / 4.0f;
      const float ly = y_sole + (0.034f + 0.023f * t) * h_scale;
      const float lz = z0 + (0.156f - 0.036f * t) * h_scale;
      const float lw = rx * (0.43f - 0.05f * t);
      emit_cylinder(dst, {cx - lw, ly, lz}, {cx + lw, ly + 0.004f * h_scale, lz - 0.004f * h_scale},
                    0.0026f * h_scale, 0.0026f * h_scale, 6, true, lace_mat, j_foot, 0.96f);
      emit_cylinder(dst, {cx + lw, ly, lz}, {cx - lw, ly + 0.004f * h_scale, lz - 0.004f * h_scale},
                    0.0026f * h_scale, 0.0026f * h_scale, 6, true, lace_mat, j_foot, 0.96f);
    }
  }
}

// ============================================================================================
// 3. Headwear Suite (Pulled-Up Hood / Ribbed Knit Beanie / Full-Face Ocular-Slit Balaclava)
// ============================================================================================
void emit_headwear(
    ProceduralBoneMesh& dst,
    const ProceduralSkeleton& skel,
    const NeckAnchor& na,
    float h_scale,
    HeadwearStyle style,
    uint8_t mat) {
  if (style == HeadwearStyle::None) return;
  const HeadBounds hb = measure_head_bounds(skel, na, h_scale);

  if (style == HeadwearStyle::KnitBeanie) {
    // Snug ribbed knit watch cap (`#14` Bandit Scout) hugging crown down to brow & upper ears + folded brim cuff!
    constexpr int kU = 36;
    constexpr int kV = 12;
    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    const float rx = hb.rx + 0.0115f * h_scale;
    const float ry = hb.ry + 0.0125f * h_scale;
    const float rz = hb.rz + 0.0115f * h_scale;
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 = crown apex, 1 = lower brow cuff
      const float phi = 0.05f + fv * (0.58f * kPi);
      const float sp = std::sin(phi), cp = std::cos(phi);
      for (int c = 0; c < kU; ++c) {
        const float th = 2.0f * kPi * static_cast<float>(c) / static_cast<float>(kU);
        const float ct = std::cos(th), st = std::sin(th);
        // Slightly lower in back over occiput than over forehead!
        const float back_drop = std::max(0.0f, -ct) * 0.022f * h_scale * fv;
        const float rib = 0.0012f * h_scale * std::sin(th * 24.0f) * smoothstep01(0.15f, 0.55f, fv);
        const float cuff_bump = smoothstep01(0.76f, 0.94f, fv) * 0.0042f * h_scale;
        const V3 p{hb.ctr.x + st * sp * (rx + rib + cuff_bump),
                   hb.ctr.y + 0.012f * h_scale + cp * ry - back_drop,
                   hb.ctr.z + ct * sp * (rz + rib + cuff_bump)};
        const V3 n = norm3({st * sp, cp, ct * sp});
        push_vert(dst, p, n, mat, 4u, 0.88f - 0.12f * (1.0f - fv));
      }
    }
    for (int r = 0; r < kV; ++r) {
      for (int c = 0; c < kU; ++c) {
        const uint32_t cn = static_cast<uint32_t>((c + 1) % kU);
        const uint32_t a0 = vb + static_cast<uint32_t>(r * kU + c);
        const uint32_t a1 = vb + static_cast<uint32_t>(r * kU) + cn;
        const uint32_t b0 = a0 + static_cast<uint32_t>(kU);
        const uint32_t b1 = a1 + static_cast<uint32_t>(kU);
        dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
        dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
      }
    }
    return;
  }

  if (style == HeadwearStyle::FullBalaclava) {
    // Anatomical knitted full-face balaclava (`#14` Bandit Enforcer) with clean oval ocular eye-slit opening!
    constexpr int kU = 40;
    constexpr int kV = 22;
    const float rx = hb.rx + 0.0085f * h_scale;
    const float ry = hb.ry + 0.0095f * h_scale;
    const float rz = hb.rz + 0.0085f * h_scale;
    const float eye_y = hb.ctr.y + 0.014f * h_scale;
    std::vector<V3> pts(static_cast<size_t>((kV + 1) * kU));
    std::vector<uint8_t> is_eye_hole(pts.size(), 0u);

    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 = crown, 0.72 = chin, 1.0 = neck collar!
      for (int c = 0; c < kU; ++c) {
        const float th = 2.0f * kPi * static_cast<float>(c) / static_cast<float>(kU);
        const float ct = std::cos(th), st = std::sin(th);
        V3 p{};
        if (fv <= 0.74f) {
          const float phi = 0.04f + (fv / 0.74f) * (0.86f * kPi);
          const float sp = std::sin(phi), cp = std::cos(phi);
          // Subtle anatomical jaw & nose projection taper
          const float jaw_t = 1.0f - 0.16f * smoothstep01(0.55f, 0.90f, fv / 0.74f);
          p = {hb.ctr.x + st * sp * rx * jaw_t,
               hb.ctr.y + cp * ry,
               hb.ctr.z + ct * sp * rz * jaw_t};
        } else {
          const float tn = (fv - 0.74f) / 0.26f;
          const float nr_x = (na.rx + 0.012f * h_scale) * (1.0f + 0.16f * tn);
          const float nr_z = (na.rz + 0.012f * h_scale) * (1.0f + 0.16f * tn);
          const float y_n = (hb.y_min + 0.005f * h_scale) * (1.0f - tn) + (na.y_base - 0.012f * h_scale) * tn;
          p = {na.cx + st * nr_x, y_n, na.cz + ct * nr_z};
        }
        const size_t k = static_cast<size_t>(r * kU + c);
        pts[k] = p;
        // Ocular slit cutout across front eyes (`z > 0`, `|x| < 5.6 cm`, `|y - eye_y| < 2.2 cm`)!
        if (ct > 0.55f) {
          const float ex = (p.x - hb.ctr.x) / (0.056f * h_scale);
          const float ey = (p.y - eye_y) / (0.022f * h_scale);
          if (ex * ex + ey * ey < 1.0f) is_eye_hole[k] = 1u;
        }
      }
    }

    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);
      for (int c = 0; c < kU; ++c) {
        const size_t k = static_cast<size_t>(r * kU + c);
        const V3 n = norm3(pts[k] - hb.ctr);
        const uint8_t jid = (fv > 0.78f) ? 3u : 4u;
        push_vert(dst, pts[k], n, mat, jid, 0.82f);
      }
    }
    for (int r = 0; r < kV; ++r) {
      for (int c = 0; c < kU; ++c) {
        const uint32_t cn = static_cast<uint32_t>((c + 1) % kU);
        const size_t k00 = static_cast<size_t>(r * kU + c);
        const size_t k01 = static_cast<size_t>(r * kU) + cn;
        const size_t k10 = static_cast<size_t>((r + 1) * kU + c);
        const size_t k11 = static_cast<size_t>((r + 1) * kU) + cn;
        if (is_eye_hole[k00] || is_eye_hole[k01] || is_eye_hole[k10] || is_eye_hole[k11]) continue;
        dst.indices.push_back(vb + static_cast<uint32_t>(k00));
        dst.indices.push_back(vb + static_cast<uint32_t>(k10));
        dst.indices.push_back(vb + static_cast<uint32_t>(k11));
        dst.indices.push_back(vb + static_cast<uint32_t>(k00));
        dst.indices.push_back(vb + static_cast<uint32_t>(k11));
        dst.indices.push_back(vb + static_cast<uint32_t>(k01));
      }
    }
    return;
  }

  if (style == HeadwearStyle::HoodPulledUp) {
    // Spacious double-walled draped cloth hood pulled UP over the head (`#14` Bandit Hooded Coat)!
    constexpr int kU = 34;  // Around face opening arch (right jaw -> forehead -> left jaw)
    constexpr int kV = 14;  // Front brim -> crown -> occiput -> nape collar
    const float rx = hb.rx + 0.028f * h_scale;
    const float ry = hb.ry + 0.028f * h_scale;
    const float rz = hb.rz + 0.032f * h_scale;
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 = front face brim, 1 = back nape
      const float z_arch = (hb.ctr.z + rz * 0.72f) * (1.0f - fv) + (hb.ctr.z - rz * 1.05f) * fv;
      const float back_pinch = 1.0f - 0.14f * fv;
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = -0.78f * kPi + fu * (1.56f * kPi);  // 0 = top crown apex, +-0.78pi = left/right neck
        const float sa = std::sin(ang), ca = std::cos(ang);
        // Gentle organic gravity drape fold along lateral hood cheek walls
        const float drape = 0.0045f * h_scale * std::sin(fv * 9.0f + ang * 3.0f) * (1.0f - 0.5f * std::max(0.0f, ca));
        const float y_val = hb.ctr.y + 0.015f * h_scale + ca * ry * (1.0f - 0.12f * fv) - 0.018f * h_scale * fv * (1.0f - std::max(0.0f, ca));
        const float x_val = hb.ctr.x + sa * (rx * back_pinch + drape);
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {x_val, std::max(na.y_base - 0.012f * h_scale, y_val), z_arch - std::fabs(sa) * 0.018f * h_scale * (1.0f - fv)};
        nrms[k] = norm3({sa, ca, -0.35f * fv});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0055f * h_scale, mat, 4u, 0.88f, 0.36f, false);
  }
}

// ============================================================================================
// 4. Volumetric 3D Parka Fur / Shearling Hood Collar Trim (`#02` Viktor Kowalski & Jonas!)
// ============================================================================================
void emit_volumetric_fur_trim(
    ProceduralBoneMesh& dst,
    const NeckAnchor& na,
    float h_scale,
    float collar_clearance_m,
    float collar_height_m,
    uint8_t fur_mat) {
  constexpr int kTufts = 96;
  const float rx = na.rx + (collar_clearance_m + 0.012f) * h_scale;
  const float rz = na.rz + (collar_clearance_m + 0.014f) * h_scale;
  const float y_base = na.y_base + (collar_height_m * 0.52f) * h_scale;

  for (int i = 0; i < kTufts; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(kTufts);
    const float ang = (0.14f + u * 1.72f) * kPi;  // Wraps around left lapel -> back nape -> right lapel
    // Deterministic pseudo-random organic tuft jitter
    const uint32_t h1 = static_cast<uint32_t>(i * 2654435761u);
    const float j1 = static_cast<float>((h1 >> 8u) & 0xFFu) / 255.0f - 0.5f;
    const float j2 = static_cast<float>((h1 >> 16u) & 0xFFu) / 255.0f - 0.5f;
    const float sa = std::sin(ang), ca = std::cos(ang);
    const float back_loft = 1.0f + 0.35f * std::max(0.0f, -ca);

    const V3 root{na.cx + sa * (rx + j1 * 0.006f * h_scale),
                  y_base + (0.016f * std::max(0.0f, -ca) + j2 * 0.014f) * h_scale,
                  na.cz + ca * (rz + j1 * 0.006f * h_scale)};
    const V3 out_dir = norm3({sa + j2 * 0.28f, 0.36f + j1 * 0.30f, ca + j1 * 0.25f});
    const float tuft_len = (0.032f + 0.016f * std::fabs(j2)) * back_loft * h_scale;
    const V3 mid = root + out_dir * (tuft_len * 0.55f) + V3{0.0f, 0.004f * h_scale, 0.0f};
    const V3 tip = root + out_dir * tuft_len + V3{0.0f, -0.006f * h_scale, 0.0f};

    const std::vector<V3> sp{root, mid, tip};
    const std::vector<float> rx_v{0.0085f * h_scale, 0.0065f * h_scale, 0.0014f * h_scale};
    const std::vector<float> ry_v{0.0055f * h_scale, 0.0042f * h_scale, 0.0010f * h_scale};
    emit_tube_var(dst, sp, rx_v, ry_v, 5, false, fur_mat, 3u, 0.84f + 0.10f * std::fabs(j1), true);
  }
}

// ============================================================================================
// 5. Complete 3D Climbing Harness, Leg Loops, Carabiners, Chalk Bag & Rope (`#09/#16` Lina!)
// ============================================================================================
void emit_climbing_harness(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    const ProceduralBoneMesh* ref_lower,
    float h_scale) {
  const uint8_t web_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  const uint8_t metal_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const uint8_t rope_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);

  // 1. Padded waist swami belt slightly above iliac crest (`y = 0.99 * h_scale`)
  emit_waist_belt_over_garments(dst, sub, ref_lower, nullptr, h_scale, 0.992f, 0.0095f, false, true);

  // 2. Twin contoured padded upper-thigh leg loops (`y = 0.77 * h_scale`) + front belay loop!
  const float y_leg = 0.770f * h_scale;
  V3 front_belay_l{}, front_belay_r{};
  for (int side = 0; side < 2; ++side) {
    const float sx = (side == 0) ? 1.0f : -1.0f;
    const uint8_t j_th = (side == 0) ? 14u : 15u;
    V3 ctr{};
    std::vector<V3> pts;
    const ProceduralBoneMesh* src = (ref_lower && !ref_lower->positions.empty()) ? ref_lower : nullptr;
    if (src) {
      const size_t nv = src->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const float px = src->positions[i * 3u];
        const float py = src->positions[i * 3u + 1u];
        const float pz = src->positions[i * 3u + 2u];
        if ((side == 0 && px < 0.005f) || (side == 1 && px > -0.005f)) continue;
        if (std::fabs(py - y_leg) < 0.024f * h_scale) {
          ctr = ctr + V3{px, py, pz};
          pts.push_back({px, py, pz});
        }
      }
    }
    if (pts.size() < 8u) {
      ctr = {sx * 0.092f * h_scale, y_leg, 0.0f};
    } else {
      ctr = ctr * (1.0f / static_cast<float>(pts.size()));
    }
    float rx_t = 0.078f * h_scale, rz_t = 0.082f * h_scale;
    for (const auto& q : pts) {
      rx_t = std::max(rx_t, std::fabs(q.x - ctr.x));
      rz_t = std::max(rz_t, std::fabs(q.z - ctr.z));
    }
    rx_t = std::clamp(rx_t + 0.0065f * h_scale, 0.072f * h_scale, 0.125f * h_scale);
    rz_t = std::clamp(rz_t + 0.0065f * h_scale, 0.076f * h_scale, 0.130f * h_scale);

    std::vector<V3> loop;
    constexpr int kS = 24;
    for (int s = 0; s < kS; ++s) {
      const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
      loop.push_back({ctr.x + std::sin(a) * rx_t, y_leg + 0.006f * h_scale * std::cos(a), ctr.z + std::cos(a) * rz_t});
    }
    emit_tube(dst, loop, 0.0045f * h_scale, 0.0175f * h_scale, 8, true, web_mat, j_th, 0.84f);

    const V3 rise_bot{ctr.x - sx * 0.030f * h_scale, y_leg + 0.014f * h_scale, ctr.z + rz_t + 0.004f * h_scale};
    const V3 rise_top{sx * 0.016f * h_scale, 0.975f * h_scale, ctr.z + rz_t + 0.014f * h_scale};
    emit_tube(dst, {rise_bot, rise_top}, 0.0042f * h_scale, 0.0088f * h_scale, 6, false, web_mat, 0u, 0.86f, true);
    if (side == 0) front_belay_l = rise_top;
    else front_belay_r = rise_top;

    // 2 lateral gear loops + 2 clipped anodized aluminum climbing carabiners per hip!
    for (int g = 0; g < 2; ++g) {
      const float ga = (g == 0) ? 0.35f : -0.45f;
      const V3 g0{sx * (0.145f + 0.012f) * h_scale, 0.985f * h_scale, (0.045f + ga * 0.09f) * h_scale};
      const V3 g1{sx * (0.168f + 0.012f) * h_scale, 0.945f * h_scale, (0.010f + ga * 0.09f) * h_scale};
      const V3 g2{sx * (0.145f + 0.012f) * h_scale, 0.985f * h_scale, (-0.035f + ga * 0.09f) * h_scale};
      emit_tube(dst, {g0, g1, g2}, 0.0032f * h_scale, 0.0032f * h_scale, 6, false, web_mat, 0u, 0.82f, true);
      // Clipped oval D-carabiner hanging from gear loop
      std::vector<V3> biner;
      for (int k = 0; k < 12; ++k) {
        const float ka = 2.0f * kPi * static_cast<float>(k) / 12.0f;
        biner.push_back({g1.x + sx * 0.004f * h_scale,
                         g1.y - 0.032f * h_scale + std::cos(ka) * 0.034f * h_scale,
                         g1.z + std::sin(ka) * 0.018f * h_scale});
      }
      emit_tube(dst, biner, 0.0036f * h_scale, 0.0036f * h_scale, 6, true, metal_mat, 0u, 0.94f);
    }
  }

  // Front vertical belay loop connecting waist & leg risers
  const V3 bc = (front_belay_l + front_belay_r) * 0.5f;
  std::vector<V3> belay;
  for (int k = 0; k < 14; ++k) {
    const float ka = 2.0f * kPi * static_cast<float>(k) / 14.0f;
    belay.push_back({bc.x + std::sin(ka) * 0.012f * h_scale,
                     bc.y - 0.034f * h_scale + std::cos(ka) * 0.044f * h_scale,
                     bc.z + 0.012f * h_scale});
  }
  emit_tube(dst, belay, 0.0042f * h_scale, 0.0075f * h_scale, 6, true, metal_mat, 0u, 0.90f);

  // Rear cylindrical climbing chalk bag clipped at lower lumbar spine (`z < -0.11`) + hip rope coil!
  const V3 bag_top{0.015f * h_scale, 0.955f * h_scale, -0.148f * h_scale};
  const V3 bag_bot{0.015f * h_scale, 0.835f * h_scale, -0.156f * h_scale};
  emit_cylinder(dst, bag_top, bag_bot, 0.044f * h_scale, 0.038f * h_scale, 14, true, web_mat, 0u, 0.82f);
  // White magnesium chalk powder rim inside chalk bag mouth
  emit_cylinder(dst, bag_top + V3{0, 0.003f * h_scale, 0}, bag_top - V3{0, 0.005f * h_scale, 0},
                0.040f * h_scale, 0.040f * h_scale, 14, true, rope_mat, 0u, 0.95f);
}

// ============================================================================================
// 6. Authentic Fitted 5-Pocket Indigo Denim Mini-Skirt (`HannahSonnenfestDenim`)
// ============================================================================================
void emit_sonnenfest_denim_skirt(ProceduralBoneMesh& dst, const SkinSubstrate& sub, float hs) {
  constexpr int kAng = 144, kRows = 42;
  constexpr float kYTopH = 0.990f, kYBotH = 0.720f, kYWaistBotH = 0.952f;  // 38 mm structured waistband!
  const float y_top = kYTopH * hs, y_bot = kYBotH * hs;
  if (sub.pos.size() < 64u || y_top <= y_bot + 0.08f * hs) return;

  SonnenfestSkinProjector sk_proj{};
  sk_proj.build(sub, hs, kYBotH - 0.05f, kYTopH + 0.05f, false);

  // Measure smooth per-row pelvis/glute/thigh center Z strictly excluding hanging arms & hands (jid 8..13)
  std::array<float, kRows + 1> row_zctr{};
  for (int r = 0; r <= kRows; ++r) {
    const float y = y_top + (y_bot - y_top) * (static_cast<float>(r) / static_cast<float>(kRows));
    float fz = -1e9f, bz = 1e9f;
    for (size_t i = 0u; i < sub.pos.size(); ++i) {
      if (sonnenfest_is_arm_vert(sub, i, hs)) continue;
      const V3& p = sub.pos[i];
      if (std::fabs(p.y - y) > 0.018f * hs || std::fabs(p.x) > 0.215f * hs) continue;
      fz = std::max(fz, p.z); bz = std::min(bz, p.z);
    }
    row_zctr[static_cast<size_t>(r)] = (fz > -1e8f && bz < 1e8f) ? (0.5f * (fz + bz)) : 0.008f * hs;
  }
  for (int sp = 0; sp < 8; ++sp) {
    auto sm = row_zctr;
    for (int r = 1; r < kRows; ++r)
      sm[static_cast<size_t>(r)] = 0.50f * row_zctr[static_cast<size_t>(r)] +
                                   0.25f * (row_zctr[static_cast<size_t>(r - 1)] + row_zctr[static_cast<size_t>(r + 1)]);
    row_zctr = sm;
  }

  // Azimuthal skin radius envelope per row + smooth intergluteal & anterior-thigh bridging
  std::vector<std::array<float, kAng>> row_r(static_cast<size_t>(kRows + 1));
  for (int r = 0; r <= kRows; ++r) {
    const float y = y_top + (y_bot - y_top) * (static_cast<float>(r) / static_cast<float>(kRows));
    const float zc = row_zctr[static_cast<size_t>(r)], scan_dy = (r <= 4 ? 0.012f : 0.020f) * hs;
    auto& bins = row_r[static_cast<size_t>(r)];
    bins.fill(0.085f * hs);
    for (size_t i = 0u; i < sub.pos.size(); ++i) {
      if (sonnenfest_is_arm_vert(sub, i, hs)) continue;
      const V3& p = sub.pos[i];
      if (std::fabs(p.y - y) > scan_dy || std::fabs(p.x) > 0.215f * hs) continue;
      const float ang = std::atan2(p.x, p.z - zc);
      const int bi = (static_cast<int>(std::floor((ang + kPi) / (2.0f * kPi) * static_cast<float>(kAng))) % kAng + kAng) % kAng;
      bins[static_cast<size_t>(bi)] = std::max(bins[static_cast<size_t>(bi)], std::hypot(p.x, p.z - zc));
    }
    for (int p = 0; p < 2; ++p) {
      auto nxt = bins;
      for (int c = 0; c < kAng; ++c) {
        const float avg = 0.50f * bins[static_cast<size_t>(c)] +
                          0.25f * (bins[static_cast<size_t>((c + kAng - 1) % kAng)] + bins[static_cast<size_t>((c + 1) % kAng)]);
        nxt[static_cast<size_t>(c)] = std::max(bins[static_cast<size_t>(c)], avg);
      }
      bins = nxt;
    }
    float back_pk = 0.0f, front_pk = 0.0f;
    const int cf = kAng / 2;
    for (int dc = 5; dc <= 16; ++dc) {
      back_pk = std::max({back_pk, bins[static_cast<size_t>(dc)], bins[static_cast<size_t>(kAng - 1 - dc)]});
      front_pk = std::max({front_pk, bins[static_cast<size_t>(cf + dc)], bins[static_cast<size_t>(cf - dc)]});
    }
    for (int dc = 0; dc <= 12; ++dc) {
      const float wb = 1.0f - smoothstep01(4.0f, 12.0f, static_cast<float>(dc));
      const size_t i0 = static_cast<size_t>(dc), i1 = static_cast<size_t>((kAng - dc) % kAng);
      if (bins[i0] < back_pk * 0.985f) bins[i0] += (back_pk * 0.985f - bins[i0]) * (0.92f * wb);
      if (bins[i1] < back_pk * 0.985f) bins[i1] += (back_pk * 0.985f - bins[i1]) * (0.92f * wb);
    }
    for (int dc = -12; dc <= 12; ++dc) {
      const float wf = 1.0f - smoothstep01(3.0f, 12.0f, std::fabs(static_cast<float>(dc)));
      const size_t idx = static_cast<size_t>(cf + dc);
      if (bins[idx] < front_pk * 0.988f) bins[idx] += (front_pk * 0.988f - bins[idx]) * (0.94f * wf);
    }
    for (int p = 0; p < 5; ++p) {
      auto nxt = bins;
      for (int c = 0; c < kAng; ++c) {
        const float avg = 0.50f * bins[static_cast<size_t>(c)] +
                          0.25f * (bins[static_cast<size_t>((c + kAng - 1) % kAng)] + bins[static_cast<size_t>((c + 1) % kAng)]);
        nxt[static_cast<size_t>(c)] = 0.55f * avg + 0.45f * std::max(bins[static_cast<size_t>(c)], avg);
      }
      bins = nxt;
    }
  }

  // Tailored fitted hip-hugging / straight A-line drape (ZERO rigid bell-cone protrusion!)
  for (int r = 1; r <= kRows; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kRows);
    for (int c = 0; c < kAng; ++c) {
      const float ang = -kPi + (static_cast<float>(c) + 0.5f) / static_cast<float>(kAng) * (2.0f * kPi);
      const float is_back = smoothstep01(-0.15f, -0.75f, std::cos(ang));
      const float is_side = smoothstep01(0.35f, 0.85f, std::fabs(std::sin(ang)));
      const float keep_k = (fv < 0.48f) ? 0.960f : (0.991f - 0.006f * is_back + 0.002f * is_side);
      row_r[static_cast<size_t>(r)][static_cast<size_t>(c)] =
          std::max(row_r[static_cast<size_t>(r)][static_cast<size_t>(c)],
                   row_r[static_cast<size_t>(r - 1)][static_cast<size_t>(c)] * keep_k);
    }
  }
  for (int vp = 0; vp < 4; ++vp) {
    auto sm = row_r;
    for (int r = 1; r < kRows; ++r) for (int c = 0; c < kAng; ++c) {
      const float avg = 0.50f * row_r[static_cast<size_t>(r)][static_cast<size_t>(c)] +
                        0.25f * (row_r[static_cast<size_t>(r - 1)][static_cast<size_t>(c)] +
                                 row_r[static_cast<size_t>(r + 1)][static_cast<size_t>(c)]);
      sm[static_cast<size_t>(r)][static_cast<size_t>(c)] =
          0.55f * avg + 0.45f * std::max(row_r[static_cast<size_t>(r)][static_cast<size_t>(c)], avg);
    }
    row_r.swap(sm);
  }

  std::vector<V3> grid_p(static_cast<size_t>((kRows + 1) * kAng));
  std::vector<float> grid_ao(grid_p.size(), 0.92f);
  for (int r = 0; r <= kRows; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kRows);
    const float yh = kYTopH + (kYBotH - kYTopH) * fv, zc = row_zctr[static_cast<size_t>(r)];
    const float ease_m = (0.0056f + 0.0018f * smoothstep01(0.10f, 0.55f, fv) +
                          0.0034f * std::pow(smoothstep01(0.42f, 1.00f, fv), 1.35f)) * hs;
    const float hem_w = smoothstep01(0.45f, 1.00f, fv);
    const float hem_cuff = (yh <= kYBotH + 0.015f)
                               ? (0.00075f * hs * (1.0f - smoothstep01(kYBotH + 0.011f, kYBotH + 0.015f, yh))) : 0.0f;
    for (int c = 0; c < kAng; ++c) {
      const float ang = -kPi + (static_cast<float>(c) + 0.5f) / static_cast<float>(kAng) * (2.0f * kPi);
      const float sa = std::sin(ang), ca = std::cos(ang);
      const float flute = (0.58f * std::sin(ang * 9.0f + 0.35f) + 0.42f * std::cos(ang * 15.0f - 0.70f)) *
                          0.0021f * hs * hem_w;
      const float hem_wave_y = 0.0013f * hs * std::sin(ang * 9.0f + 0.35f) * std::pow(fv, 3.0f);
      const float rr = row_r[static_cast<size_t>(r)][static_cast<size_t>(c)] + ease_m + flute + hem_cuff;
      V3 p{sa * rr, yh * hs + hem_wave_y, zc + ca * rr};
      sk_proj.enforce_clearance(p, norm3({sa, 0.0f, ca}), hs, 0.0054f * hs);

      float ao = 0.925f - 0.060f * std::max(0.0f, -flute / std::max(1e-5f, 0.0021f * hs));
      ao -= 0.13f * std::exp(-std::pow((yh - (kYWaistBotH - 0.003f)) / 0.0065f, 2.0f));
      const float thigh_hi = smoothstep01(0.30f, 0.90f, ca) * smoothstep01(0.75f, 0.85f, yh) *
                             (1.0f - smoothstep01(0.89f, 0.94f, yh)) * (1.0f - smoothstep01(0.09f, 0.16f, std::fabs(p.x / hs)));
      const float whisk = smoothstep01(0.45f, 0.92f, ca) * smoothstep01(0.84f, 0.93f, yh) *
                          (1.0f - smoothstep01(0.93f, 0.955f, yh)) *
                          std::sin((yh - 0.84f) * 140.0f + std::fabs(p.x / hs) * 28.0f);
      ao += 0.055f * thigh_hi + 0.025f * whisk;
      ao -= 0.055f * std::exp(-std::pow(ca / 0.045f, 2.0f));
      ao -= 0.065f * std::exp(-std::pow((yh - (kYBotH + 0.013f)) / 0.0022f, 2.0f));
      const size_t k = static_cast<size_t>(r * kAng + c);
      grid_p[k] = p; grid_ao[k] = clampf(ao, 0.68f, 0.985f);
    }
  }
  for (int sp = 0; sp < 2; ++sp) {
    auto nxt = grid_p;
    for (int r = 1; r < kRows; ++r) for (int c = 0; c < kAng; ++c) {
      const size_t k = static_cast<size_t>(r * kAng + c);
      V3 avg = (grid_p[static_cast<size_t>(r * kAng + (c + kAng - 1) % kAng)] +
                grid_p[static_cast<size_t>(r * kAng + (c + 1) % kAng)] +
                grid_p[static_cast<size_t>((r - 1) * kAng + c)] + grid_p[static_cast<size_t>((r + 1) * kAng + c)]) * 0.25f;
      V3 cand = grid_p[k] * 0.62f + avg * 0.38f;
      sk_proj.enforce_clearance(cand, norm3({cand.x, 0.0f, cand.z - row_zctr[static_cast<size_t>(r)]}), hs, 0.0054f * hs);
      nxt[k] = cand;
    }
    grid_p.swap(nxt);
  }

  std::vector<V3> grid_n(grid_p.size(), {0.0f, 0.0f, 1.0f});
  for (int r = 0; r <= kRows; ++r) {
    const int r0 = std::max(0, r - 1), r1 = std::min(kRows, r + 1);
    const float zc = row_zctr[static_cast<size_t>(r)];
    for (int c = 0; c < kAng; ++c) {
      const V3 tu = grid_p[static_cast<size_t>(r * kAng + (c + 1) % kAng)] -
                    grid_p[static_cast<size_t>(r * kAng + (c + kAng - 1) % kAng)];
      const V3 tv = grid_p[static_cast<size_t>(r0 * kAng + c)] - grid_p[static_cast<size_t>(r1 * kAng + c)];
      const size_t k = static_cast<size_t>(r * kAng + c);
      V3 nn = norm3(cross3(tu, tv));
      if (dot3(nn, {grid_p[k].x, 0.0f, grid_p[k].z - zc}) < 0.0f) nn = nn * -1.0f;
      grid_n[k] = nn;
    }
  }

  auto eval_lbs = [&](const V3& p, uint8_t& ja, uint8_t& jb, float& jw) noexcept {
    const float fv = clamp01((kYTopH - p.y / hs) / (kYTopH - kYBotH));
    ja = 0u; jb = (p.x >= 0.0f) ? 14u : 15u;
    jw = 1.0f - 0.52f * smoothstep01(0.26f, 0.96f, fv) * smoothstep01(0.015f, 0.055f, std::fabs(p.x / hs));
  };

  const uint8_t m_denim = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
  const uint8_t m_stitch = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  const uint8_t m_brass = static_cast<uint8_t>(BoneMaterialKind::DentalGoldAlloy);
  const uint8_t m_leather = static_cast<uint8_t>(BoneMaterialKind::GearLeather);

  // Emit continuous open denim shell (`ClothShell` for XPBD & realism auditor)
  const uint32_t vb_s = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r <= kRows; ++r) for (int c = 0; c < kAng; ++c) {
    const size_t k = static_cast<size_t>(r * kAng + c);
    uint8_t ja = 0u, jb = 0u; float jw = 1.0f; eval_lbs(grid_p[k], ja, jb, jw);
    (void)sonnenfest_push_v(dst, grid_p[k], grid_n[k], m_denim, grid_ao[k], ja, jb, jw);
  }
  for (int r = 0; r < kRows; ++r) for (int c = 0; c < kAng; ++c) {
    const uint32_t a0 = vb_s + static_cast<uint32_t>(r * kAng + c);
    const uint32_t a1 = vb_s + static_cast<uint32_t>(r * kAng + (c + 1) % kAng);
    const uint32_t b0 = a0 + static_cast<uint32_t>(kAng), b1 = a1 + static_cast<uint32_t>(kAng);
    dst.indices.insert(dst.indices.end(), {a0, b0, b1, a0, b1, a1});
  }

  auto eval_surf = [&](float yh, float ang_in, V3& out_n) noexcept -> V3 {
    float ang = std::fmod(ang_in + kPi, 2.0f * kPi); if (ang < 0.0f) ang += 2.0f * kPi;
    const float fr = clampf((kYTopH - yh) / (kYTopH - kYBotH) * static_cast<float>(kRows), 0.0f, static_cast<float>(kRows));
    const int r0 = std::min(kRows - 1, static_cast<int>(std::floor(fr))), r1 = r0 + 1;
    const float tr = clamp01(fr - static_cast<float>(r0));
    const float fc = ang / (2.0f * kPi) * static_cast<float>(kAng) - 0.5f;
    int c0 = static_cast<int>(std::floor(fc)); const float tc = clamp01(fc - static_cast<float>(c0));
    c0 = (c0 % kAng + kAng) % kAng; const int c1 = (c0 + 1) % kAng;
    const size_t k00 = static_cast<size_t>(r0 * kAng + c0), k10 = static_cast<size_t>(r0 * kAng + c1);
    const size_t k01 = static_cast<size_t>(r1 * kAng + c0), k11 = static_cast<size_t>(r1 * kAng + c1);
    out_n = norm3((grid_n[k00] * (1.0f - tc) + grid_n[k10] * tc) * (1.0f - tr) +
                  (grid_n[k01] * (1.0f - tc) + grid_n[k11] * tc) * tr);
    return (grid_p[k00] * (1.0f - tc) + grid_p[k10] * tc) * (1.0f - tr) +
           (grid_p[k01] * (1.0f - tc) + grid_p[k11] * tc) * tr;
  };
  auto emit_st = [&](const std::vector<std::pair<float, float>>& ya, float lift_m, float rs, float ro,
                     bool closed, uint8_t mat_l, float ao_l) {
    const size_t np = ya.size();
    std::vector<V3> sp(np), nm(np); std::vector<uint8_t> jav(np), jbv(np); std::vector<float> jwv(np);
    for (size_t i = 0u; i < np; ++i) {
      V3 n{}; const V3 bp = eval_surf(ya[i].first, ya[i].second, n);
      sp[i] = bp + n * lift_m; nm[i] = n; eval_lbs(bp, jav[i], jbv[i], jwv[i]);
    }
    sonnenfest_emit_weighted_tube(dst, sp, nm, jav, jbv, jwv, rs, ro, 6, closed, mat_l, ao_l);
  };

  // 6A. Structured 38 mm Denim Waistband (`yh = 0.952..0.990`) + Twin Amber-Gold Topstitching
  {
    constexpr int kWU = 96, kWV = 4;
    std::vector<V3> wp(static_cast<size_t>((kWU + 1) * (kWV + 1))), wn(wp.size());
    for (int iv = 0; iv <= kWV; ++iv) {
      const float yh = kYWaistBotH + (kYTopH - kYWaistBotH) * (static_cast<float>(iv) / static_cast<float>(kWV));
      const float bev = (iv == 0 || iv == kWV) ? -0.00045f * hs : 0.0f;
      for (int iu = 0; iu <= kWU; ++iu) {
        const float ang = -kPi + (static_cast<float>(iu % kWU) / static_cast<float>(kWU)) * (2.0f * kPi);
        V3 n{}; const V3 bp = eval_surf(yh, ang, n);
        const float lap = smoothstep01(-0.02f, 0.02f, ang) * (1.0f - smoothstep01(0.08f, 0.14f, ang)) * 0.0008f * hs;
        const size_t k = static_cast<size_t>(iv * (kWU + 1) + iu);
        wp[k] = bp + n * (0.0003f * hs + bev + lap); wn[k] = n;
      }
    }
    sonnenfest_emit_curved_patch(dst, wp, wn, kWU, kWV, 0.0024f * hs, m_denim, 0u, 0u, 1.0f, 0.91f, 0.72f, true);
    for (float sy : {kYTopH - 0.0042f, kYWaistBotH + 0.0042f}) {
      std::vector<std::pair<float, float>> ring; ring.reserve(80u);
      for (int i = 0; i < 80; ++i) ring.emplace_back(sy, -kPi + (static_cast<float>(i) / 80.0f) * (2.0f * kPi));
      emit_st(ring, 0.00285f * hs, 0.00095f * hs, 0.00072f * hs, true, m_stitch, 0.95f);
    }
  }

  // 6B. Five Sculpted 3D Denim Belt Loops + Amber-Gold Bar-Tacks
  for (float la : std::array<float, 5>{{0.64f, -0.64f, 2.22f, -2.22f, kPi}}) {
    constexpr int kLU = 3, kLV = 6;
    std::vector<V3> lp(static_cast<size_t>((kLU + 1) * (kLV + 1))), ln(lp.size());
    for (int iv = 0; iv <= kLV; ++iv) {
      const float fv = static_cast<float>(iv) / static_cast<float>(kLV);
      const float yh = (kYWaistBotH - 0.0025f) + (kYTopH - kYWaistBotH + 0.0050f) * fv;
      const float arch = (0.0023f + 0.0019f * std::sin(fv * kPi)) * hs;
      for (int iu = 0; iu <= kLU; ++iu) {
        const float ang = la + (static_cast<float>(iu) / static_cast<float>(kLU) - 0.5f) * 0.072f;
        V3 n{}; const V3 bp = eval_surf(yh, ang, n);
        const size_t k = static_cast<size_t>(iv * (kLU + 1) + iu);
        lp[k] = bp + n * arch; ln[k] = n;
      }
    }
    sonnenfest_emit_curved_patch(dst, lp, ln, kLU, kLV, 0.0019f * hs, m_denim, 0u, 0u, 1.0f, 0.93f, 0.70f, false);
    for (float by : {kYTopH - 0.0028f, kYWaistBotH + 0.0028f})
      emit_st({{by, la - 0.032f}, {by, la}, {by, la + 0.032f}}, 0.0046f * hs, 0.00095f * hs, 0.00075f * hs, false, m_stitch, 0.95f);
  }

  // 6C. Central Brass Shank Top Button, Keyhole Buttonhole & Sculpted Stitched J-Fly Placket
  {
    V3 bn{}; const V3 bp = eval_surf(0.5f * (kYTopH + kYWaistBotH), 0.015f, bn);
    sonnenfest_emit_metal_stud(dst, bp + bn * (0.0028f * hs), bn, 0.0080f * hs, 0.0032f * hs, true, m_brass, 0u, 0.97f);
    emit_st({{0.971f, 0.088f}, {0.971f, 0.125f}, {0.971f, 0.162f}}, 0.0031f * hs, 0.00125f * hs, 0.00075f * hs, false, m_stitch, 0.92f);

    constexpr int kFU = 4, kFV = 10;
    std::vector<V3> fp(static_cast<size_t>((kFU + 1) * (kFV + 1))), fn(fp.size());
    for (int iv = 0; iv <= kFV; ++iv) {
      const float fv = static_cast<float>(iv) / static_cast<float>(kFV);
      const float yh = 0.856f + (kYWaistBotH - 0.856f) * fv;
      const float jw = 0.165f * std::sqrt(std::max(0.02f, smoothstep01(0.0f, 0.34f, fv)));
      for (int iu = 0; iu <= kFU; ++iu) {
        V3 n{}; const V3 q = eval_surf(yh, -0.012f + (static_cast<float>(iu) / static_cast<float>(kFU)) * jw, n);
        const size_t k = static_cast<size_t>(iv * (kFU + 1) + iu);
        fp[k] = q + n * (0.00025f * hs); fn[k] = n;
      }
    }
    sonnenfest_emit_curved_patch(dst, fp, fn, kFU, kFV, 0.0015f * hs, m_denim, 0u, 0u, 1.0f, 0.92f, 0.68f, false);

    std::vector<std::pair<float, float>> cfs, jo, ji;
    for (int k = 0; k <= 14; ++k) {
      const float t = static_cast<float>(k) / 14.0f;
      cfs.emplace_back(kYBotH + 0.010f + (kYWaistBotH - kYBotH - 0.010f) * t, -0.010f);
      const float yh = kYWaistBotH - 0.003f - 0.094f * t, cv = smoothstep01(0.68f, 1.00f, t);
      jo.emplace_back(yh, 0.155f * (1.0f - cv * cv) - 0.008f * cv);
      ji.emplace_back(yh + 0.003f * cv, 0.130f * (1.0f - cv * cv) - 0.008f * cv);
    }
    emit_st(cfs, 0.00075f * hs, 0.0013f * hs, 0.00065f * hs, false, m_denim, 0.64f);
    emit_st(jo,  0.0019f * hs, 0.00095f * hs, 0.00072f * hs, false, m_stitch, 0.96f);
    emit_st(ji,  0.0019f * hs, 0.00085f * hs, 0.00068f * hs, false, m_stitch, 0.94f);
    emit_st({{0.859f, -0.025f}, {0.859f, 0.005f}, {0.859f, 0.035f}}, 0.0020f * hs, 0.00105f * hs, 0.00078f * hs, false, m_stitch, 0.95f);
  }

  // 6D. Front Curved Scoop Pockets + Cleanly Nested Right Watch Pocket + 6 Copper/Brass Rivets
  for (float sx : {-1.0f, 1.0f}) {
    std::vector<std::pair<float, float>> pm, ps, s1, s2;
    for (int k = 0; k <= 12; ++k) {
      const float u = static_cast<float>(k) / 12.0f, ang = sx * (0.43f + 1.04f * u);
      const float yh = kYWaistBotH - 0.004f - 0.080f * std::pow(u, 1.48f);
      pm.emplace_back(yh, ang);
      ps.emplace_back(yh + 0.0045f, ang - sx * 0.015f);
      s1.emplace_back(yh - 0.0032f, ang + sx * 0.008f);
      s2.emplace_back(yh - 0.0068f, ang + sx * 0.016f);
    }
    emit_st(ps, 0.00075f * hs, 0.0025f * hs, 0.00080f * hs, false, m_denim, 0.48f);
    emit_st(pm, 0.00160f * hs, 0.0032f * hs, 0.00135f * hs, false, m_denim, 0.92f);
    emit_st(s1, 0.00195f * hs, 0.00090f * hs, 0.00068f * hs, false, m_stitch, 0.96f);
    emit_st(s2, 0.00165f * hs, 0.00082f * hs, 0.00065f * hs, false, m_stitch, 0.94f);
    for (const auto& [ryh, rang] : std::array<std::pair<float, float>, 2>{
             {{kYWaistBotH - 0.008f, sx * 0.45f}, {kYWaistBotH - 0.083f, sx * 1.43f}}}) {
      V3 rn{}; const V3 rp = eval_surf(ryh, rang, rn);
      sonnenfest_emit_metal_stud(dst, rp + rn * (0.0019f * hs), rn, 0.0025f * hs, 0.0016f * hs, false, m_brass, 0u, 0.96f);
    }
  }
  {
    // Right-hip watch/coin pocket nested cleanly ABOVE the right scoop pocket lip (`ang in [-1.14, -0.78]`)!
    constexpr int kCU = 4, kCV = 4;
    std::vector<V3> cp(static_cast<size_t>((kCU + 1) * (kCV + 1))), cn(cp.size());
    for (int iv = 0; iv <= kCV; ++iv) {
      const float yh = 0.916f + (0.946f - 0.916f) * (static_cast<float>(iv) / static_cast<float>(kCV));
      for (int iu = 0; iu <= kCU; ++iu) {
        V3 n{}; const V3 q = eval_surf(yh, -1.14f + 0.36f * (static_cast<float>(iu) / static_cast<float>(kCU)), n);
        const size_t k = static_cast<size_t>(iv * (kCU + 1) + iu); cp[k] = q + n * (0.0004f * hs); cn[k] = n;
      }
    }
    sonnenfest_emit_curved_patch(dst, cp, cn, kCU, kCV, 0.0017f * hs, m_denim, 0u, 0u, 1.0f, 0.93f, 0.70f, false);
    emit_st({{0.943f, -1.13f}, {0.943f, -0.96f}, {0.943f, -0.79f}}, 0.0023f * hs, 0.00085f * hs, 0.00065f * hs, false, m_stitch, 0.96f);
    emit_st({{0.939f, -1.13f}, {0.939f, -0.96f}, {0.939f, -0.79f}}, 0.0023f * hs, 0.00080f * hs, 0.00062f * hs, false, m_stitch, 0.94f);
    emit_st({{0.944f, -1.125f}, {0.918f, -1.125f}, {0.918f, -0.96f}, {0.918f, -0.795f}, {0.944f, -0.795f}},
            0.0022f * hs, 0.00082f * hs, 0.00064f * hs, false, m_stitch, 0.95f);
    for (float ra : {-1.12f, -0.80f}) {
      V3 rn{}; const V3 rp = eval_surf(0.943f, ra, rn);
      sonnenfest_emit_metal_stud(dst, rp + rn * (0.0023f * hs), rn, 0.0022f * hs, 0.0015f * hs, false, m_brass, 0u, 0.96f);
    }
  }

  // 6E. Side Outseams, Rear V-Yoke, Center-Back Seam, Leather Brand Patch, Twin Rear Patch Pockets & Hem Stitch
  for (float sx : {-1.0f, 1.0f}) {
    std::vector<std::pair<float, float>> sp, st;
    for (int k = 0; k <= 14; ++k) {
      const float yh = kYBotH + 0.012f + (kYWaistBotH - kYBotH - 0.012f) * (static_cast<float>(k) / 14.0f);
      sp.emplace_back(yh, sx * (0.5f * kPi)); st.emplace_back(yh, sx * (0.5f * kPi - 0.022f));
    }
    emit_st(sp, 0.0010f * hs, 0.0022f * hs, 0.00095f * hs, false, m_denim, 0.84f);
    emit_st(st, 0.0013f * hs, 0.00085f * hs, 0.00065f * hs, false, m_stitch, 0.94f);
  }
  {
    std::vector<std::pair<float, float>> y1, y2, cb1, cb2;
    for (int k = 0; k <= 24; ++k) {
      const float da = -0.5f * kPi + (static_cast<float>(k) / 24.0f) * kPi;
      const float yh = 0.930f - 0.026f * std::pow(1.0f - std::fabs(da) / (0.5f * kPi), 1.35f);
      y1.emplace_back(yh, kPi + da); y2.emplace_back(yh - 0.0040f, kPi + da);
    }
    emit_st(y1, 0.00125f * hs, 0.00090f * hs, 0.00068f * hs, false, m_stitch, 0.95f);
    emit_st(y2, 0.00115f * hs, 0.00085f * hs, 0.00065f * hs, false, m_stitch, 0.93f);
    for (int k = 0; k <= 12; ++k) {
      const float yh = kYBotH + 0.012f + (0.904f - kYBotH - 0.012f) * (static_cast<float>(k) / 12.0f);
      cb1.emplace_back(yh, kPi - 0.012f); cb2.emplace_back(yh, kPi + 0.012f);
    }
    emit_st(cb1, 0.00120f * hs, 0.00088f * hs, 0.00066f * hs, false, m_stitch, 0.94f);
    emit_st(cb2, 0.00120f * hs, 0.00088f * hs, 0.00066f * hs, false, m_stitch, 0.94f);
  }
  {
    constexpr int kPU = 5, kPV = 3;
    std::vector<V3> pp(static_cast<size_t>((kPU + 1) * (kPV + 1))), pn(pp.size());
    for (int iv = 0; iv <= kPV; ++iv) {
      const float yh = (kYWaistBotH + 0.0045f) + (kYTopH - kYWaistBotH - 0.0090f) * (static_cast<float>(iv) / static_cast<float>(kPV));
      for (int iu = 0; iu <= kPU; ++iu) {
        V3 n{}; const V3 q = eval_surf(yh, -2.84f + 0.40f * (static_cast<float>(iu) / static_cast<float>(kPU)), n);
        const size_t k = static_cast<size_t>(iv * (kPU + 1) + iu); pp[k] = q + n * (0.0025f * hs); pn[k] = n;
      }
    }
    sonnenfest_emit_curved_patch(dst, pp, pn, kPU, kPV, 0.0016f * hs, m_leather, 0u, 0u, 1.0f, 0.88f, 0.70f, false);
    emit_st({{kYWaistBotH + 0.006f, -2.83f}, {kYWaistBotH + 0.006f, -2.45f},
             {kYTopH - 0.006f, -2.45f}, {kYTopH - 0.006f, -2.83f}},
            0.0043f * hs, 0.00075f * hs, 0.00060f * hs, true, m_stitch, 0.94f);
  }
  for (float sx : {-1.0f, 1.0f}) {
    constexpr int kRU = 8, kRV = 8;
    const float ac = kPi + sx * 0.47f, ahw = 0.31f, y_hi = 0.896f, y_mid = 0.810f, y_tip = 0.784f;
    std::vector<V3> rp(static_cast<size_t>((kRU + 1) * (kRV + 1))), rn(rp.size());
    for (int iv = 0; iv <= kRV; ++iv) {
      const float fv = static_cast<float>(iv) / static_cast<float>(kRV);
      for (int iu = 0; iu <= kRU; ++iu) {
        const float fu = static_cast<float>(iu) / static_cast<float>(kRU) * 2.0f - 1.0f;
        const float yh = (y_tip + (y_mid - y_tip) * std::fabs(fu)) + (y_hi - (y_tip + (y_mid - y_tip) * std::fabs(fu))) * fv;
        V3 n{}; const V3 q = eval_surf(yh, ac + fu * ahw * (0.94f + 0.06f * fv), n);
        const size_t k = static_cast<size_t>(iv * (kRU + 1) + iu); rp[k] = q + n * (0.00045f * hs); rn[k] = n;
      }
    }
    sonnenfest_emit_curved_patch(dst, rp, rn, kRU, kRV, 0.0020f * hs, m_denim, 0u, (sx > 0.0f) ? 14u : 15u, 0.86f, 0.92f, 0.68f, false);
    emit_st({{y_hi + 0.0025f, ac - ahw * 0.98f}, {y_hi + 0.0025f, ac}, {y_hi + 0.0025f, ac + ahw * 0.98f}},
            0.0012f * hs, 0.0022f * hs, 0.00075f * hs, false, m_denim, 0.54f);
    emit_st({{y_hi - 0.003f, ac - ahw * 0.96f}, {y_mid, ac - ahw * 0.90f}, {y_tip + 0.003f, ac},
             {y_mid, ac + ahw * 0.90f}, {y_hi - 0.003f, ac + ahw * 0.96f}},
            0.00265f * hs, 0.00090f * hs, 0.00070f * hs, false, m_stitch, 0.96f);
    emit_st({{y_hi - 0.003f, ac - ahw * 0.96f}, {y_hi - 0.003f, ac}, {y_hi - 0.003f, ac + ahw * 0.96f}},
            0.00265f * hs, 0.00090f * hs, 0.00070f * hs, false, m_stitch, 0.96f);
    emit_st({{y_hi - 0.008f, ac - ahw * 0.96f}, {y_hi - 0.008f, ac}, {y_hi - 0.008f, ac + ahw * 0.96f}},
            0.00265f * hs, 0.00085f * hs, 0.00066f * hs, false, m_stitch, 0.94f);
    std::vector<std::pair<float, float>> a1, a2;
    for (int k = 0; k <= 10; ++k) {
      const float fu = static_cast<float>(k) / 10.0f * 2.0f - 1.0f;
      const float ya = 0.844f + 0.015f * std::sin(std::fabs(fu) * kPi * 0.85f) - 0.018f * (1.0f - std::fabs(fu));
      a1.emplace_back(ya, ac + fu * ahw * 0.88f); a2.emplace_back(ya - 0.0055f, ac + fu * ahw * 0.85f);
    }
    emit_st(a1, 0.00270f * hs, 0.00082f * hs, 0.00064f * hs, false, m_stitch, 0.96f);
    emit_st(a2, 0.00270f * hs, 0.00078f * hs, 0.00062f * hs, false, m_stitch, 0.94f);
  }
  {
    std::vector<std::pair<float, float>> hem_st; hem_st.reserve(96u);
    for (int i = 0; i < 96; ++i) hem_st.emplace_back(kYBotH + 0.013f, -kPi + (static_cast<float>(i) / 96.0f) * (2.0f * kPi));
    emit_st(hem_st, 0.00120f * hs, 0.00095f * hs, 0.00070f * hs, true, m_stitch, 0.95f);
  }
}

}  // namespace bs::anatomy::clothing_detail
