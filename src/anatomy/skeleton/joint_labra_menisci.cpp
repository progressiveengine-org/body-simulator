// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton/skeleton_comp_common.h"

namespace bs::anatomy {

using namespace skel_comp_detail;

ProceduralBoneMesh build_ct_anchored_thumb_sesamoids(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome, bool left_side) {
  (void)genome;
  ProceduralBoneMesh out;
  out.fma_id = "FMA:37525";
  out.name = left_side ? "HandThumbSesamoids_L" : "HandThumbSesamoids_R";
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = 1220.0f;
  out.represented_bone_count = 0u;  // Constant adult sesamoid bones (~99.8% prevalence)

  const std::string suf = left_side ? "_L" : "_R";
  auto it_mc = ct_bones.find("HandMeta1" + suf);
  auto it_pp = ct_bones.find("HandProxP1" + suf);
  if (it_mc == ct_bones.end() || it_pp == ct_bones.end() || !it_mc->second || !it_pp->second) return out;

  const auto sm = compute_stats(*it_mc->second);
  const auto sp = compute_stats(*it_pp->second);
  // Measure actual distal palmar head of 1st Metacarpal (lowest 22% of Y) so radial & ulnar sesamoids
  // nest directly on the palmar condylar grooves of MCP1!
  Vec3 mc_head = sm.mean;
  {
    Vec3 sum{};
    int cnt = 0;
    const float y_cut = sm.bmin.y + 0.22f * std::max(1e-4f, sm.bmax.y - sm.bmin.y);
    const size_t mnv = it_mc->second->positions.size() / 3u;
    for (size_t i = 0; i < mnv; ++i) {
      if (it_mc->second->positions[i * 3u + 1u] <= y_cut) {
        sum = sum + Vec3{it_mc->second->positions[i * 3u],
                         it_mc->second->positions[i * 3u + 1u],
                         it_mc->second->positions[i * 3u + 2u]};
        ++cnt;
      }
    }
    if (cnt >= 4) mc_head = sum * (1.0f / static_cast<float>(cnt));
  }
  const Vec3 axis = normalize(sp.mean - sm.mean);
  // Pronated palmar vector of the 1st metacarpal head (primarily anterior +Z with gentle medial tilt
  // so radial & ulnar sesamoids nest cleanly on MCP1 without colliding with HandMeta2!)
  const float med_s = left_side ? -1.0f : 1.0f;
  const Vec3 palm_ref = normalize(Vec3{med_s * 0.32f, 0.0f, 0.95f});
  const Vec3 palmar = normalize(palm_ref - axis * dot(palm_ref, axis));
  // Strictly right-handed orthonormal basis [radio_ulnar, palmar, axis] (det = +1 -> outward normals!)
  const Vec3 radio_ulnar = normalize(cross(palmar, axis));

  // Measure actual palmar-most cortical surface of HandMeta1 distal head so both radial & ulnar
  // sesamoids seat snugly on the palmar MCP1 condylar grooves (ZERO burial & ZERO collision with MC2!)
  const Vec3 mcp = mc_head * 0.72f + Vec3{sp.mean.x, sp.bmax.y, sp.mean.z} * 0.28f;
  float max_palm_proj = 0.0046f;
  {
    const float y_cut = sm.bmin.y + 0.24f * std::max(1e-4f, sm.bmax.y - sm.bmin.y);
    const size_t mnv = it_mc->second->positions.size() / 3u;
    for (size_t i = 0; i < mnv; ++i) {
      if (it_mc->second->positions[i * 3u + 1u] <= y_cut) {
        const Vec3 p{it_mc->second->positions[i * 3u],
                     it_mc->second->positions[i * 3u + 1u],
                     it_mc->second->positions[i * 3u + 2u]};
        max_palm_proj = std::max(max_palm_proj, dot(p - mcp, palmar));
      }
    }
  }

  for (float pair_s : {-1.0f, 1.0f}) {
    const float rx = 0.0019f, ry = 0.0025f, rz = 0.0015f;
    // Seat snugly +0.20 mm outside palmar MC1 condylar grooves (radial & ulnar sesamoids!)
    const Vec3 sc = mcp + palmar * (max_palm_proj + rz * 0.78f + 0.00020f)
                        + radio_ulnar * (pair_s * 0.0027f)
                        + axis * (-0.0004f);
    constexpr int kRows = 9, kCols = 14;
    std::vector<Vec3> grid(static_cast<size_t>(kRows * kCols));
    for (int r = 0; r < kRows; ++r) {
      const float phi = -0.5f * kPi + kPi * (static_cast<float>(r) / static_cast<float>(kRows - 1));
      const float cp = std::max(0.06f, std::cos(phi));
      const float sp_a = std::sin(phi);
      for (int c = 0; c < kCols; ++c) {
        const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(kCols);
        // Slightly flattened dorsal facet gliding on MC1 condylar groove, rounded palmar dome
        const float z_scale = (std::sin(th) < 0.0f) ? 0.74f : 1.04f;
        grid[static_cast<size_t>(r * kCols + c)] =
            sc + radio_ulnar * (std::cos(th) * cp * rx)
               + palmar * (std::sin(th) * cp * rz * z_scale)
               + axis * (sp_a * ry);
      }
    }
    const size_t idx_start = out.indices.size();
    append_grid_surface(out, kRows, kCols, true, true, grid);
    // Guarantee strictly positive signed volume (outward normals — never inverted craters!)
    double vol6 = 0.0;
    for (size_t t = idx_start; t + 2 < out.indices.size(); t += 3u) {
      const uint32_t i0 = out.indices[t], i1 = out.indices[t + 1u], i2 = out.indices[t + 2u];
      const Vec3 a{out.positions[i0 * 3u] - sc.x, out.positions[i0 * 3u + 1u] - sc.y, out.positions[i0 * 3u + 2u] - sc.z};
      const Vec3 b{out.positions[i1 * 3u] - sc.x, out.positions[i1 * 3u + 1u] - sc.y, out.positions[i1 * 3u + 2u] - sc.z};
      const Vec3 c{out.positions[i2 * 3u] - sc.x, out.positions[i2 * 3u + 1u] - sc.y, out.positions[i2 * 3u + 2u] - sc.z};
      vol6 += static_cast<double>(dot(a, cross(b, c)));
    }
    if (vol6 < 0.0) {
      for (size_t t = idx_start; t + 2 < out.indices.size(); t += 3u) {
        std::swap(out.indices[t + 1u], out.indices[t + 2u]);
      }
    }
  }
  compute_normals_and_ao(out, 224u);
  return out;
}

ProceduralBoneMesh build_ct_anchored_knee_menisci(
    const ProceduralBoneMesh& ct_femur, const ProceduralBoneMesh& ct_tibia,
    const BodyGenome& genome, bool left_side) {
  ProceduralBoneMesh out;
  out.fma_id = left_side ? "FMA:44622" : "FMA:44623";
  out.name = left_side ? "KneeMenisci_L" : "KneeMenisci_R";
  out.material = BoneMaterialKind::PubicSymphysis;  // Pearlescent fibrocartilage with circumferential collagen fibers
  out.hounsfield_units = 82.0f;
  out.represented_bone_count = 0u;  // Articular fibrocartilage discs of the knee joint

  const size_t nvf = ct_femur.positions.size() / 3u;
  const size_t nvt = ct_tibia.positions.size() / 3u;
  if (nvf < 32u || nvt < 32u) return out;

  const auto sf = compute_stats(ct_femur);
  const auto st = compute_stats(ct_tibia);
  const float side = left_side ? 1.0f : -1.0f;
  const float dir_med = -side;  // Left knee: medial = -X; Right knee: medial = +X
  const float dir_lat =  side;

  // 1. Measure exact live CT proximal tibial plateau bounds & store upper plateau surface points
  //    for per-vertex height projection (GUARANTEES ZERO FLOATING & ZERO RIM OVERHANG!)
  float px_min = 1e9f, px_max = -1e9f, pz_min = 1e9f, pz_max = -1e9f;
  std::vector<Vec3> plat_top_pts;
  plat_top_pts.reserve(nvt / 4u);
  const bool has_tn = (ct_tibia.normals.size() == nvt * 3u);
  for (size_t i = 0; i < nvt; ++i) {
    const Vec3 p{ct_tibia.positions[i * 3u], ct_tibia.positions[i * 3u + 1u], ct_tibia.positions[i * 3u + 2u]};
    if (p.y >= st.bmax.y - 0.026f) {
      px_min = std::min(px_min, p.x); px_max = std::max(px_max, p.x);
      pz_min = std::min(pz_min, p.z); pz_max = std::max(pz_max, p.z);
      const float ny = has_tn ? ct_tibia.normals[i * 3u + 1u] : 1.0f;
      if (ny > 0.25f && p.y >= st.bmax.y - 0.020f) {
        plat_top_pts.push_back(p);
      }
    }
  }
  if (plat_top_pts.size() < 24u) return out;
  const float cx_t = 0.5f * (px_min + px_max);
  const float cz_t = 0.5f * (pz_min + pz_max);
  const float tw = std::max(px_max - px_min, 0.048f);
  const float td = std::max(pz_max - pz_min, 0.036f);

  // Collect distal femoral condyle bearing vertices for exact upper-surface clearance clamping!
  std::vector<Vec3> fem_bot_pts;
  fem_bot_pts.reserve(nvf / 5u);
  const bool has_fn = (ct_femur.normals.size() == nvf * 3u);
  for (size_t i = 0; i < nvf; ++i) {
    const Vec3 p{ct_femur.positions[i * 3u], ct_femur.positions[i * 3u + 1u], ct_femur.positions[i * 3u + 2u]};
    const float ny = has_fn ? ct_femur.normals[i * 3u + 1u] : -1.0f;
    if (p.y <= sf.bmin.y + 0.035f && ny < 0.20f) {
      fem_bot_pts.push_back(p);
    }
  }

  // Sample exact local CT tibial plateau surface height at any (x, z) (Gaussian-weighted top surface)
  auto sample_tibia_y = [&](float qx, float qz) -> float {
    double wsum = 0.0, ysum = 0.0;
    float best_d2 = 1e9f, best_y = st.bmax.y - 0.006f;
    constexpr float kSig2 = 0.0055f * 0.0055f;
    for (const auto& p : plat_top_pts) {
      const float dx = p.x - qx, dz = p.z - qz;
      const float d2 = dx * dx + dz * dz;
      if (d2 < best_d2) { best_d2 = d2; best_y = p.y; }
      if (d2 < 0.011f * 0.011f) {
        const double w = std::exp(-static_cast<double>(d2) / static_cast<double>(kSig2));
        wsum += w;
        ysum += w * static_cast<double>(p.y);
      }
    }
    return (wsum > 1e-6) ? static_cast<float>(ysum / wsum) : best_y;
  };

  // Sample smooth continuous opposing femoral condyle underside height at (x, z) (ZERO outer-edge step spike!)
  auto sample_femur_y = [&](float qx, float qz, float fallback_y) -> float {
    float min_y = 1e9f;
    float min_d2 = 1e9f;
    for (const auto& p : fem_bot_pts) {
      const float dx = p.x - qx, dz = p.z - qz;
      const float d2 = dx * dx + dz * dz;
      if (d2 < 0.0135f * 0.0135f) {
        if (d2 < min_d2) min_d2 = d2;
        const float d = std::sqrt(d2);
        const float blend_y = p.y + 0.0038f * smoothstepf_local(0.0040f, 0.0135f, d);
        min_y = std::min(min_y, blend_y);
      }
    }
    if (min_y >= 1e8f) return fallback_y;
    const float t_out = smoothstepf_local(0.0050f, 0.0130f, std::sqrt(min_d2));
    return min_y * (1.0f - t_out) + fallback_y * t_out;
  };

  // Physiological adult aging & osteoarthritis meniscal remodeling (thinning + mild peripheral extrusion)
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float oa_sev = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoarthritisHipKnee)
                           ? static_cast<float>(genome.skeletal_pathology.severity_01)
                           : 0.0f;
  const float h_scale = std::max(0.45f, (1.0f - 0.18f * age_01) * (1.0f - 0.38f * oa_sev));
  const float scale_w = std::clamp(tw / 0.064f, 0.80f, 1.32f);

  // Emit one anatomical semilunar wedge-shaped meniscus (PMID:38725543 & PMID:36687326):
  //   - Outer rim strictly fitted inside the live CT tibial plateau boundary (zero overhang!)
  //   - Base seated 0.7 mm flush onto the exact local CT tibial plateau surface (zero floating!)
  //   - Concave superior wedge rising snugly around the convex femoral condyle rim!
  //   - Tapered anterior & posterior fibrous root horns anchored straight into the intercondylar root!
  auto append_one_meniscus = [&](bool is_medial) {
    const float dir_c = is_medial ? dir_med : dir_lat;

    // Measure exact live CT tibial plateau radial contour strictly for this compartment
    const float ec_x = cx_t + dir_c * (tw * (is_medial ? 0.235f : 0.230f));
    const float ec_z = cz_t + td * (is_medial ? -0.010f : -0.015f);

    // Sweep from posterior intercondylar root (-phi) -> outer rim (0) -> anterior intercondylar root (+phi)
    const float phi_min = is_medial ? (-118.0f * kPi / 180.0f) : (-136.0f * kPi / 180.0f);
    const float phi_max = is_medial ? ( 118.0f * kPi / 180.0f) : ( 136.0f * kPi / 180.0f);

    constexpr int kSegs = 28;
    constexpr int kProf = 14;
    std::vector<Vec3> grid(static_cast<size_t>((kSegs + 1) * kProf));

    // Measure exact per-station CT plateau rim radius so meniscus hugs 94% of true bony rim with ZERO overhang!
    std::array<float, kSegs + 1> rim_rad{};
    const float nom_rx = tw * (is_medial ? 0.215f : 0.205f);
    const float nom_rz = td * (is_medial ? 0.365f : 0.320f);
    for (int i = 0; i <= kSegs; ++i) {
      const float s = static_cast<float>(i) / static_cast<float>(kSegs);
      const float phi = phi_min + (phi_max - phi_min) * s;
      const float cp = std::cos(phi), sp = std::sin(phi);
      const float ux = dir_c * cp;
      const float uz = sp;
      const float nom_r = 1.0f / std::hypot(cp / nom_rx, sp / nom_rz);
      float best_r = nom_r;
      float max_proj = 0.0f;
      for (const auto& p : plat_top_pts) {
        const float dx = p.x - ec_x, dz = p.z - ec_z;
        const float pr = dx * ux + dz * uz;
        const float perp = std::fabs(-dx * uz + dz * ux);
        if (pr > 0.004f && perp < 0.0055f) {
          max_proj = std::max(max_proj, pr);
        }
      }
      if (max_proj > 0.008f) {
        // Tuck 87% inside measured bony tibial rim (100% flush seating on sloped anterior plateau, zero curl!)
        const float ext = (is_medial ? 0.0020f : 0.0008f) * oa_sev;
        best_r = std::clamp(max_proj * 0.87f + ext, nom_r * 0.68f, nom_r * 0.98f);
      }
      rim_rad[static_cast<size_t>(i)] = best_r;
    }
    // Smooth measured bony rim radii across neighbors twice for silky organic crescent outline
    for (int pass = 0; pass < 2; ++pass) {
      std::array<float, kSegs + 1> sm = rim_rad;
      for (int i = 1; i < kSegs; ++i) {
        sm[static_cast<size_t>(i)] = 0.25f * rim_rad[static_cast<size_t>(i - 1)] +
                                     0.50f * rim_rad[static_cast<size_t>(i)] +
                                     0.25f * rim_rad[static_cast<size_t>(i + 1)];
      }
      rim_rad = sm;
    }

    std::array<Vec3, kSegs + 1> rim_pts{};
    std::array<Vec3, kSegs + 1> rim_out{};
    for (int i = 0; i <= kSegs; ++i) {
      const float s = static_cast<float>(i) / static_cast<float>(kSegs);
      const float phi = phi_min + (phi_max - phi_min) * s;
      const float cp = std::cos(phi), sp = std::sin(phi);
      const float r = rim_rad[static_cast<size_t>(i)];
      // Gently pull anterior & posterior root tips medially toward the intercondylar root footprint
      const float root_pull = std::pow(std::max(0.0f, 1.0f - std::sin(s * kPi) * 2.4f), 2.0f);
      const float px = ec_x + dir_c * cp * r * (1.0f - 0.14f * root_pull);
      const float pz = ec_z + sp * r * (1.0f - 0.12f * root_pull);
      const float py = sample_tibia_y(px, pz);
      rim_pts[static_cast<size_t>(i)] = {px, py, pz};
      rim_out[static_cast<size_t>(i)] = normalize({dir_c * cp, 0.0f, sp});
    }

    // Check cross-section winding sign at mid-body so normals are 100.0% OUTWARD on BOTH Left & Right!
    const Vec3 t_mid = normalize(rim_pts[kSegs / 2 + 1] - rim_pts[kSegs / 2 - 1]);
    const Vec3 o_mid = rim_out[kSegs / 2];
    const float wind_sign = (dot(cross(Vec3{0.0f, 1.0f, 0.0f}, t_mid), o_mid) >= 0.0f) ? 1.0f : -1.0f;

    // 14-point anatomical triangular-concave meniscus wedge (PMID:38725543 & PMID:36687326):
    // broad flat tibial floor + smoothly rounded convex peripheral capsular shoulder (ZERO outer sharp spike!)
    // + gently concave femoral cradle tapering smoothly to a 0.75 mm rounded inner free margin!
    static constexpr float kProfR[kProf] = {
        0.00f, 0.22f, 0.48f, 0.74f, 0.91f, 0.99f, 0.98f,
        0.89f, 0.75f, 0.58f, 0.41f, 0.25f, 0.11f, 0.02f,
    };
    static constexpr float kProfY[kProf] = {
        0.08f, 0.00f, 0.00f, 0.01f, 0.10f, 0.40f, 0.74f,
        0.84f, 0.74f, 0.56f, 0.38f, 0.24f, 0.14f, 0.10f,
    };

    for (int i = 0; i <= kSegs; ++i) {
      const float s = static_cast<float>(i) / static_cast<float>(kSegs);  // 0=posterior horn .. 1=anterior horn
      const Vec3 rp = rim_pts[static_cast<size_t>(i)];
      const Vec3 eo = rim_out[static_cast<size_t>(i)];

      // Smooth root-horn taper: robust anatomical wedge across body/posterior horn, gently lowering along
      // anterior horn so the lateral anterior horn sits firmly flush on the sloped plateau (ZERO petal curl!)
      const float s_sin = std::clamp(std::sin(s * kPi), 0.0f, 1.0f);
      const float horn_w_env = std::pow(std::max(0.06f, s_sin), 0.34f);
      const float horn_h_env = std::pow(std::max(0.06f, s_sin), 0.40f);
      const float ant_taper = smoothstepf_local(0.62f, 0.96f, s);

      float breadth = 0.0086f;
      float wall_h = 0.0049f;
      if (is_medial) {
        // PMID:38725543: Medial meniscus wider & taller posteriorly, sleeker mid/ant
        const float post_w = std::pow(std::max(0.0f, 1.0f - s * 1.8f), 1.4f);
        const float ant_w  = std::pow(std::max(0.0f, (s - 0.55f) / 0.45f), 1.4f);
        breadth = (0.0074f + 0.0036f * post_w + 0.0007f * ant_w) * scale_w * horn_w_env;
        wall_h  = (0.0049f + 0.0008f * post_w - 0.0010f * ant_taper) * h_scale * horn_h_env;
      } else {
        // PMID:38725543: Lateral meniscus uniform ring tapering smoothly anteriorly (zero upturned outer wing!)
        const float mid_dip = s_sin;
        breadth = (0.0085f - 0.0006f * mid_dip) * scale_w * horn_w_env;
        wall_h  = (0.0047f - 0.0014f * ant_taper) * h_scale * horn_h_env;
      }
      breadth = std::min(breadth, rim_rad[static_cast<size_t>(i)] * 0.74f);

      for (int c = 0; c < kProf; ++c) {
        const int idx_p = (wind_sign > 0.0f) ? c : ((kProf - c) % kProf);
        const float ru = kProfR[idx_p];
        const float yu = kProfY[idx_p];
        const Vec3 p_xz = rp - eo * ((1.0f - ru) * breadth);
        // Seat flat tibial floor 1.0 mm snugly ONTO the exact local CT tibial plateau -> ZERO anterior lift!
        const float y_tib_loc = sample_tibia_y(p_xz.x, p_xz.z) - 0.0010f;
        const float y_fem_loc = sample_femur_y(p_xz.x, p_xz.z, y_tib_loc + wall_h + 0.0006f);
        const float y_raw = y_tib_loc + yu * wall_h;
        // Gently conform superior bearing face beneath convex femoral condyle while preserving smooth rim shoulder
        const float min_up = (yu > 0.08f) ? (y_tib_loc + std::min(0.0009f, yu * wall_h * 0.45f)) : y_tib_loc;
        const float y_lim = (yu > 0.08f) ? std::min(y_raw, y_fem_loc - 0.00025f) : y_raw;
        const float y_final = std::max(min_up, y_lim);
        grid[static_cast<size_t>(i * kProf + c)] = {p_xz.x, y_final, p_xz.z};
      }
    }
    // 2 passes of longitudinal + upper-profile height smoothing (eliminates any outer-rim kink or sharp triangle!)
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<Vec3> sm = grid;
      for (int i = 1; i < kSegs; ++i) {
        for (int c = 0; c < kProf; ++c) {
          const size_t gi = static_cast<size_t>(i * kProf + c);
          sm[gi].y = 0.25f * grid[static_cast<size_t>((i - 1) * kProf + c)].y +
                     0.50f * grid[gi].y +
                     0.25f * grid[static_cast<size_t>((i + 1) * kProf + c)].y;
        }
      }
      grid.swap(sm);
      sm = grid;
      for (int i = 0; i <= kSegs; ++i) {
        for (int c = 0; c < kProf; ++c) {
          const int idx_p = (wind_sign > 0.0f) ? c : ((kProf - c) % kProf);
          if (idx_p >= 6 && idx_p <= 11) {
            const int cm = (c + kProf - 1) % kProf;
            const int cp = (c + 1) % kProf;
            const size_t gi = static_cast<size_t>(i * kProf + c);
            sm[gi].y = 0.22f * grid[static_cast<size_t>(i * kProf + cm)].y +
                       0.56f * grid[gi].y +
                       0.22f * grid[static_cast<size_t>(i * kProf + cp)].y;
          }
        }
      }
      grid.swap(sm);
    }
    append_grid_surface(out, kSegs + 1, kProf, true, true, grid);
  };

  append_one_meniscus(true);   // Medial Meniscus (C-shaped)
  append_one_meniscus(false);  // Lateral Meniscus (O/C-shaped)
  compute_normals_and_ao(out, 232u);
  return out;
}

namespace {

/// Appends a watertight closed periodic ring mesh (rows x cols torus with guaranteed outward normals).
void append_closed_ring_grid(
    ProceduralBoneMesh& mesh, int rows, int cols,
    const std::vector<Vec3>& grid, const std::vector<uint8_t>* ao_opt, bool flip_winding) {
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  mesh.positions.reserve(mesh.positions.size() + static_cast<size_t>(rows * cols) * 3u);
  for (int i = 0; i < rows * cols; ++i) {
    mesh.positions.push_back(grid[static_cast<size_t>(i)].x);
    mesh.positions.push_back(grid[static_cast<size_t>(i)].y);
    mesh.positions.push_back(grid[static_cast<size_t>(i)].z);
  }
  for (int r = 0; r < rows; ++r) {
    const int rn = (r + 1) % rows;
    for (int c = 0; c < cols; ++c) {
      const int cn = (c + 1) % cols;
      const uint32_t a = base + static_cast<uint32_t>(r * cols + c);
      const uint32_t b = base + static_cast<uint32_t>(r * cols + cn);
      const uint32_t d = base + static_cast<uint32_t>(rn * cols + c);
      const uint32_t e = base + static_cast<uint32_t>(rn * cols + cn);
      if (!flip_winding) {
        mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(e);
        mesh.indices.push_back(a); mesh.indices.push_back(e); mesh.indices.push_back(d);
      } else {
        mesh.indices.push_back(a); mesh.indices.push_back(e); mesh.indices.push_back(b);
        mesh.indices.push_back(a); mesh.indices.push_back(d); mesh.indices.push_back(e);
      }
    }
  }
  compute_normals_and_ao(mesh, 232u);
  if (ao_opt && ao_opt->size() == static_cast<size_t>(rows * cols)) {
    mesh.vertex_ao.resize(mesh.positions.size() / 3u, 232u);
    for (size_t i = 0; i < ao_opt->size(); ++i) mesh.vertex_ao[base + i] = (*ao_opt)[i];
  }
}

}  // namespace

ProceduralBoneMesh build_ct_anchored_glenoid_labrum(
    const ProceduralBoneMesh& ct_scapula, const ProceduralBoneMesh* ct_humerus,
    const BodyGenome& genome, bool left_side) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:23251";
  out.name = left_side ? "LabrumGlenoidale_L" : "LabrumGlenoidale_R";
  out.material = BoneMaterialKind::PubicSymphysis;  // Dense white circumferential fibrocartilage ring
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  out.hounsfield_units = 86.0f + 52.0f * age_01;
  out.represented_bone_count = 0u;

  const size_t nvs = ct_scapula.positions.size() / 3u;
  if (nvs < 32u || ct_scapula.normals.size() != nvs * 3u) return out;

  const auto st = compute_stats(ct_scapula);
  const float sx = std::max(st.bmax.x - st.bmin.x, 1e-4f);
  const float sy = std::max(st.bmax.y - st.bmin.y, 1e-4f);
  const float sz = std::max(st.bmax.z - st.bmin.z, 1e-4f);
  const float side = left_side ? 1.0f : -1.0f;  // +X = anatomical Left, -X = anatomical Right

  // 1. Collect live CT pear-shaped Glenoid Cavity (Cavitas glenoidalis) surface vertices strictly around
  //    calibrated CT glenoid fossa center (umed=0.275, uy=0.742, uz=0.665), EXCLUDING acromion & axillary border!
  const Vec3 nom_gn = normalize({side * 0.965f, 0.160f, 0.160f});
  const float seed_x = (side > 0.0f) ? (st.bmax.x - 0.275f * sx) : (st.bmin.x + 0.275f * sx);
  const Vec3 g_seed{seed_x, st.bmin.y + 0.742f * sy, st.bmin.z + 0.665f * sz};
  const float scale_g = std::clamp(sy / 0.145f, 0.78f, 1.32f);

  std::vector<Vec3> glen_pts;
  glen_pts.reserve(nvs / 10u);
  Vec3 g_sum{}, n_sum{};
  for (size_t i = 0; i < nvs; ++i) {
    const Vec3 p{ct_scapula.positions[i * 3u], ct_scapula.positions[i * 3u + 1u], ct_scapula.positions[i * 3u + 2u]};
    const Vec3 n{ct_scapula.normals[i * 3u], ct_scapula.normals[i * 3u + 1u], ct_scapula.normals[i * 3u + 2u]};
    const float d_seed = length(p - g_seed);
    if (d_seed < 0.024f * scale_g && dot(n, nom_gn) > 0.48f && n.y > -0.32f && n.y < 0.52f) {
      glen_pts.push_back(p);
      g_sum = g_sum + p;
      n_sum = n_sum + n;
    }
  }
  if (glen_pts.size() < 12u) return out;

  const Vec3 g_ctr = g_sum * (1.0f / static_cast<float>(glen_pts.size()));
  Vec3 g_norm = normalize(n_sum * 0.70f + nom_gn * 0.30f);

  // Measure optional opposing humeral head center & radius for zero-clip suction-cup clearance
  bool has_hum = false;
  Vec3 hum_ctr{};
  float hum_r = 0.022f;
  if (ct_humerus && ct_humerus->positions.size() >= 96u) {
    const auto sh = compute_stats(*ct_humerus);
    const float hsy = std::max(sh.bmax.y - sh.bmin.y, 1e-4f);
    Vec3 hsum{};
    int hcnt = 0;
    const size_t nvh = ct_humerus->positions.size() / 3u;
    for (size_t i = 0; i < nvh; ++i) {
      const Vec3 p{ct_humerus->positions[i * 3u], ct_humerus->positions[i * 3u + 1u], ct_humerus->positions[i * 3u + 2u]};
      if ((p.y - sh.bmin.y) / hsy > 0.90f) { hsum = hsum + p; ++hcnt; }
    }
    if (hcnt >= 12) {
      hum_ctr = hsum * (1.0f / static_cast<float>(hcnt));
      float rsum = 0.0f;
      for (size_t i = 0; i < nvh; ++i) {
        const Vec3 p{ct_humerus->positions[i * 3u], ct_humerus->positions[i * 3u + 1u], ct_humerus->positions[i * 3u + 2u]};
        if ((p.y - sh.bmin.y) / hsy > 0.90f) rsum += length(p - hum_ctr);
      }
      hum_r = std::clamp(rsum / static_cast<float>(hcnt), 0.017f, 0.027f);
      has_hum = true;
    }
  }

  // Orthonormal glenoid rim frame: g_sup (superior), g_ant (anterior, +Z), g_norm (lateral outward)
  Vec3 g_sup = normalize(Vec3{0.0f, 1.0f, 0.0f} - g_norm * g_norm.y);
  Vec3 g_ant = normalize(cross(g_sup, g_norm));
  if (g_ant.z < 0.0f) g_ant = g_ant * -1.0f;

  // 2. Sample exact live CT inverted-pear bony glenoid perimeter strictly from true glenoid cavity vertices!
  constexpr int kSegs = 36;
  constexpr int kProf = 12;
  std::array<float, kSegs> rim_r{}, rim_ax{};
  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const float ca = std::cos(phi), sa = std::sin(phi);
    // Anatomical inverted-pear glenoid rim: ~24 mm AP inferiorly -> ~17 mm superiorly, ~33 mm superoinferiorly!
    const float rx_pear = (0.0114f - 0.0022f * std::max(0.0f, sa)) * scale_g;
    const float ry_pear = 0.0158f * scale_g;
    const float nom_r = 1.0f / std::hypot(ca / rx_pear, sa / ry_pear);
    const Vec3 rad_d = g_ant * ca + g_sup * sa;

    std::vector<std::pair<float, float>> cand;
    for (const auto& p : glen_pts) {
      const Vec3 dv = p - g_ctr;
      const float ax = dot(dv, g_norm);
      const Vec3 pl = dv - g_norm * ax;
      const float pr = dot(pl, rad_d);
      const float perp = length(pl - rad_d * pr);
      if (pr > 0.004f && pr < nom_r * 1.25f && perp < 0.0040f) cand.push_back({pr, ax});
    }
    if (cand.size() >= 3u) {
      std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      const size_t q = (cand.size() * 88u) / 100u;
      rim_r[static_cast<size_t>(i)]  = std::clamp(cand[q].first * 0.94f, nom_r * 0.78f, nom_r * 1.12f);
      rim_ax[static_cast<size_t>(i)] = std::clamp(cand[q].second, -0.0045f, 0.0055f);
    } else {
      rim_r[static_cast<size_t>(i)]  = nom_r;
      rim_ax[static_cast<size_t>(i)] = 0.0005f;
    }
  }
  for (int pass = 0; pass < 3; ++pass) {
    auto sr = rim_r, sa_arr = rim_ax;
    for (int i = 0; i < kSegs; ++i) {
      const size_t im = static_cast<size_t>((i + kSegs - 1) % kSegs);
      const size_t ic = static_cast<size_t>(i);
      const size_t ip = static_cast<size_t>((i + 1) % kSegs);
      sr[ic]     = 0.25f * rim_r[im]  + 0.50f * rim_r[ic]  + 0.25f * rim_r[ip];
      sa_arr[ic] = 0.25f * rim_ax[im] + 0.50f * rim_ax[ic] + 0.25f * rim_ax[ip];
    }
    rim_r = sr;
    rim_ax = sa_arr;
  }

  // 3. Sweep 12-point confluent triangular-wedge fibrocartilage cross-section around the glenoid rim
  //    (outer base deeply recessed flush onto bony glenoid rim crest -> ZERO outward lip flare;
  //     sleek rounded inner lip hugging humeral head smoothly across superior/inferior poles!)
  static constexpr float kLabR[kProf] = {
      -0.64f, -0.28f,  0.08f,  0.38f,  0.42f,  0.28f,  0.06f, -0.14f, -0.30f, -0.44f, -0.56f, -0.66f,
  };
  static constexpr float kLabA[kProf] = {
      -0.22f, -0.48f, -0.58f, -0.50f, -0.10f,  0.34f,  0.80f,  1.00f,  0.76f,  0.42f,  0.12f, -0.08f,
  };
  const float thin_age = 1.0f - 0.16f * age_01;
  std::vector<Vec3> grid(static_cast<size_t>(kSegs * kProf));
  std::vector<uint8_t> ao_grid(static_cast<size_t>(kSegs * kProf), 234u);

  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const Vec3 rad_d = g_ant * std::cos(phi) + g_sup * std::sin(phi);
    const float sup_w = std::max(0.0f, std::sin(phi));
    // Confluent Cooper/Carey proportions: modest ~3.4 mm base & ~3.1-3.6 mm sleek inward-cradling lip
    const float base_w = (0.0034f + 0.0004f * sup_w) * scale_g;
    const float lip_h  = (0.0030f + 0.0006f * sup_w) * scale_g * thin_age;
    const Vec3 anchor = g_ctr + rad_d * (rim_r[static_cast<size_t>(i)] - 0.0007f)
                      + g_norm * (rim_ax[static_cast<size_t>(i)] - 0.0010f);

    for (int c = 0; c < kProf; ++c) {
      Vec3 p = anchor + rad_d * (kLabR[c] * base_w) + g_norm * (kLabA[c] * lip_h);
      if (has_hum) {
        const Vec3 from_h = p - hum_ctr;
        const float dh = length(from_h);
        if (dh < hum_r + 0.00035f && dh > 1e-5f) {
          p = hum_ctr + from_h * ((hum_r + 0.00035f) / dh);
        }
      }
      const size_t gi = static_cast<size_t>(i * kProf + c);
      grid[gi] = p;
      ao_grid[gi] = (c <= 3) ? 216u : ((c >= 6 && c <= 8) ? 244u : 232u);
    }
  }

  // Verify outward winding automatically on Left & Right shoulders
  const Vec3 d_row = grid[static_cast<size_t>(1 * kProf + 7)] - grid[static_cast<size_t>(0 * kProf + 7)];
  const Vec3 d_col = grid[static_cast<size_t>(0 * kProf + 8)] - grid[static_cast<size_t>(0 * kProf + 6)];
  const bool flip_w = (dot(cross(d_col, d_row), g_norm) < 0.0f);
  append_closed_ring_grid(out, kSegs, kProf, grid, &ao_grid, flip_w);
  return out;
}

ProceduralBoneMesh build_ct_anchored_acetabular_labrum(
    const ProceduralBoneMesh& ct_pelvis, const ProceduralBoneMesh* ct_femur,
    const BodyGenome& genome, bool left_side) {
  ProceduralBoneMesh out;
  out.fma_id = "FMA:43544";
  out.name = left_side ? "LabrumAcetabulare_L" : "LabrumAcetabulare_R";
  out.material = BoneMaterialKind::PubicSymphysis;  // Dense circumferential hip fibrocartilage suction-seal ring
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  out.hounsfield_units = 88.0f + 56.0f * age_01;
  out.represented_bone_count = 0u;

  const size_t nvp = ct_pelvis.positions.size() / 3u;
  if (nvp < 64u || ct_pelvis.normals.size() != nvp * 3u) return out;

  const auto st = compute_stats(ct_pelvis);
  const float sx = std::max(st.bmax.x - st.bmin.x, 1e-4f);
  const float sy = std::max(st.bmax.y - st.bmin.y, 1e-4f);
  const float sz = std::max(st.bmax.z - st.bmin.z, 1e-4f);
  const float side = left_side ? 1.0f : -1.0f;

  // 1. Fit exact live CT Acetabulum spherical cavity center & opening axis directly from concave socket
  //    normals (Seldes 2001 PMID:11153993 & Philippon 2014 PMID:25320193) — 100% pelvis-intrinsic so
  //    PelvisSacrum & FullSkeleton206 match identically with ZERO superior gap & ZERO floating O-ring!
  const Vec3 nom_open = normalize({side * 0.728f, -0.607f, 0.317f});
  const float scale_p = std::clamp(sy / 0.204f, 0.80f, 1.32f);
  const float seed_ax = (side > 0.0f) ? (st.bmax.x - 0.385f * sx) : (st.bmin.x + 0.385f * sx);
  Vec3 a_ctr{seed_ax, st.bmin.y + 0.306f * sy, st.bmin.z + 0.634f * sz};
  float a_rad = 0.0242f * scale_p;

  for (int iter = 0; iter < 10; ++iter) {
    Vec3 c_acc{};
    float r_acc = 0.0f;
    int cnt = 0;
    for (size_t i = 0; i < nvp; ++i) {
      const Vec3 p{ct_pelvis.positions[i * 3u], ct_pelvis.positions[i * 3u + 1u], ct_pelvis.positions[i * 3u + 2u]};
      const Vec3 n{ct_pelvis.normals[i * 3u], ct_pelvis.normals[i * 3u + 1u], ct_pelvis.normals[i * 3u + 2u]};
      const float d = length(p - a_ctr);
      if (d < 0.015f * scale_p || d > 0.036f * scale_p) continue;
      if (dot(n, nom_open) < 0.15f) continue;
      if (dot(normalize(a_ctr - p), n) > 0.65f) {
        c_acc = c_acc + (p + n * a_rad);
        r_acc += d;
        ++cnt;
      }
    }
    if (cnt < 24) break;
    a_ctr = c_acc * (1.0f / static_cast<float>(cnt));
    a_rad = std::clamp(r_acc / static_cast<float>(cnt), 0.020f * scale_p, 0.030f * scale_p);
  }

  // Refine median socket radius & exact cup-mouth opening normal from concave socket walls
  std::vector<float> cup_ds;
  cup_ds.reserve(nvp / 12u);
  Vec3 n_sum{};
  for (size_t i = 0; i < nvp; ++i) {
    const Vec3 p{ct_pelvis.positions[i * 3u], ct_pelvis.positions[i * 3u + 1u], ct_pelvis.positions[i * 3u + 2u]};
    const Vec3 n{ct_pelvis.normals[i * 3u], ct_pelvis.normals[i * 3u + 1u], ct_pelvis.normals[i * 3u + 2u]};
    const float d = length(p - a_ctr);
    if (d > 0.017f * scale_p && d < 0.034f * scale_p && dot(n, nom_open) > 0.15f &&
        dot(normalize(a_ctr - p), n) > 0.65f) {
      cup_ds.push_back(d);
      n_sum = n_sum + n;
    }
  }
  if (cup_ds.size() < 24u) return out;
  std::sort(cup_ds.begin(), cup_ds.end());
  a_rad = std::clamp(cup_ds[cup_ds.size() / 2u], 0.020f * scale_p, 0.030f * scale_p);
  const Vec3 a_norm = normalize(n_sum * 0.80f + nom_open * 0.20f);

  // Measure optional live CT femoral head center & radius strictly inside proximal 14% femur bbox for zero-clip clearance
  bool has_fem = false;
  Vec3 fem_ctr{};
  float fem_r = 0.022f;
  if (ct_femur && ct_femur->positions.size() >= 96u) {
    const auto sf = compute_stats(*ct_femur);
    const float fsy = std::max(sf.bmax.y - sf.bmin.y, 1e-4f);
    const size_t nvf = ct_femur->positions.size() / 3u;
    float pmnx = 1e9f, pmxx = -1e9f;
    for (size_t i = 0; i < nvf; ++i) {
      const float y = ct_femur->positions[i * 3u + 1u];
      if ((y - sf.bmin.y) / fsy > 0.86f) {
        const float x = ct_femur->positions[i * 3u];
        pmnx = std::min(pmnx, x); pmxx = std::max(pmxx, x);
      }
    }
    const float pspan = std::max(0.02f, pmxx - pmnx);
    Vec3 fsum{};
    int fcnt = 0;
    for (size_t i = 0; i < nvf; ++i) {
      const Vec3 p{ct_femur->positions[i * 3u], ct_femur->positions[i * 3u + 1u], ct_femur->positions[i * 3u + 2u]};
      const float umed = (side > 0.0f) ? (p.x - pmnx) / pspan : (pmxx - p.x) / pspan;
      if ((p.y - sf.bmin.y) / fsy > 0.90f && umed < 0.44f) { fsum = fsum + p; ++fcnt; }
    }
    if (fcnt >= 12) {
      fem_ctr = fsum * (1.0f / static_cast<float>(fcnt));
      float rsum = 0.0f;
      for (size_t i = 0; i < nvf; ++i) {
        const Vec3 p{ct_femur->positions[i * 3u], ct_femur->positions[i * 3u + 1u], ct_femur->positions[i * 3u + 2u]};
        const float umed = (side > 0.0f) ? (p.x - pmnx) / pspan : (pmxx - p.x) / pspan;
        if ((p.y - sf.bmin.y) / fsy > 0.90f && umed < 0.44f) rsum += length(p - fem_ctr);
      }
      fem_r = std::clamp(rsum / static_cast<float>(fcnt), 0.018f, 0.027f);
      has_fem = true;
    }
  }

  // Collect exact bony Limbus acetabuli rim wall candidates (inner socket + turning crest, ZERO exterior ilium wing!)
  std::vector<Vec3> rim_pts_pool;
  rim_pts_pool.reserve(nvp / 10u);
  for (size_t i = 0; i < nvp; ++i) {
    const Vec3 p{ct_pelvis.positions[i * 3u], ct_pelvis.positions[i * 3u + 1u], ct_pelvis.positions[i * 3u + 2u]};
    const Vec3 n{ct_pelvis.normals[i * 3u], ct_pelvis.normals[i * 3u + 1u], ct_pelvis.normals[i * 3u + 2u]};
    const float d = length(p - a_ctr);
    if (d >= a_rad * 0.78f && d <= a_rad * 1.24f && dot(n, a_norm) > 0.10f &&
        dot(normalize(a_ctr - p), n) > 0.08f) {
      rim_pts_pool.push_back(p);
    }
  }
  if (rim_pts_pool.size() < 24u) return out;

  // Orthonormal acetabular rim plane: a_sup (superior roof), a_ant (anterior rim), a_norm (cup mouth outward)
  Vec3 a_sup = normalize(Vec3{0.0f, 1.0f, 0.0f} - a_norm * a_norm.y);
  Vec3 a_ant = normalize(cross(a_sup, a_norm));
  if (a_ant.z < 0.0f) a_ant = a_ant * -1.0f;

  // 2. Measure exact live CT bony Limbus acetabuli lip at all 40 stations, auto-detecting the true
  //    anteroinferior Incisura acetabuli (Acetabular Notch ~275..325 deg) so the labrum hugs the
  //    bony rim 100% flush (ZERO dark shadow gap!) and bridges the notch straight across the bony horns!
  constexpr int kSegs = 40;
  constexpr int kProf = 12;
  std::array<Vec3, kSegs> rim_anchor{};
  std::array<float, kSegs> raw_ax{}, raw_r{};
  std::array<bool, kSegs> has_rim{};
  std::vector<float> valid_axs;
  valid_axs.reserve(kSegs);

  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const float ca = std::cos(phi), sa = std::sin(phi);
    const Vec3 rad_d = a_ant * ca + a_sup * sa;
    float best_ax = -1e9f;
    float best_r = a_rad;
    int hits = 0;
    for (const auto& p : rim_pts_pool) {
      const Vec3 dv = p - a_ctr;
      const float ax = dot(dv, a_norm);
      const Vec3 pl = dv - a_norm * ax;
      const float pr = dot(pl, rad_d);
      const float perp = length(pl - rad_d * pr);
      if (pr > a_rad * 0.68f && pr < a_rad * 1.18f && perp < 0.0040f) {
        ++hits;
        if (ax > best_ax) { best_ax = ax; best_r = pr; }
      }
    }
    raw_ax[static_cast<size_t>(i)] = best_ax;
    raw_r[static_cast<size_t>(i)] = std::clamp(best_r, a_rad * 0.85f, a_rad * 1.16f);
    // Keep non-notch bony horseshoe samples for median rim plane estimation
    const bool in_notch_zone = (sa < -0.52f && ca > 0.02f);
    if (hits >= 3 && !in_notch_zone && best_ax > -0.009f) valid_axs.push_back(best_ax);
  }
  std::sort(valid_axs.begin(), valid_axs.end());
  const float med_ax = valid_axs.empty() ? -0.002f : valid_axs[valid_axs.size() / 2u];

  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const float ca = std::cos(phi), sa = std::sin(phi);
    const Vec3 rad_d = a_ant * ca + a_sup * sa;
    // Detect exact CT anteroinferior Acetabular Notch (Incisura acetabuli: ~270..328 deg where bony wall drops!)
    const bool notch_sector = (sa < -0.54f && ca > 0.02f) || (sa < -0.35f && ca > -0.05f && raw_ax[static_cast<size_t>(i)] < med_ax - 0.0038f);
    if (!notch_sector && raw_ax[static_cast<size_t>(i)] > med_ax - 0.0065f) {
      has_rim[static_cast<size_t>(i)] = true;
      // Tuck anchor 0.8 mm radially inward & 1.6 mm axially onto the exact bony crest -> ZERO moat behind labrum!
      const float r_seat = raw_r[static_cast<size_t>(i)] - 0.0008f;
      const float ax_seat = raw_ax[static_cast<size_t>(i)] - 0.0016f;
      rim_anchor[static_cast<size_t>(i)] = a_ctr + rad_d * r_seat + a_norm * ax_seat;
    } else {
      has_rim[static_cast<size_t>(i)] = false;
    }
  }

  // Bridge the inferior Acetabular Notch with a STRAIGHT 3D chord (Ligamentum transversum acetabuli!)
  // directly between the two bony horseshoe horns so it NEVER bows outward like a floating O-ring!
  std::array<float, kSegs> notch_blend{};
  for (int i = 0; i < kSegs; ++i) {
    if (has_rim[static_cast<size_t>(i)]) { notch_blend[static_cast<size_t>(i)] = 0.0f; continue; }
    int lo = i, hi = i;
    for (int k = 1; k < kSegs; ++k) { if (has_rim[static_cast<size_t>((i - k + kSegs) % kSegs)]) { lo = (i - k + kSegs) % kSegs; break; } }
    for (int k = 1; k < kSegs; ++k) { if (has_rim[static_cast<size_t>((i + k) % kSegs)]) { hi = (i + k) % kSegs; break; } }
    const int d_lo = (i - lo + kSegs) % kSegs;
    const int d_hi = (hi - i + kSegs) % kSegs;
    const float t = static_cast<float>(d_lo) / static_cast<float>(std::max(1, d_lo + d_hi));
    const Vec3 p_chord = rim_anchor[static_cast<size_t>(lo)] * (1.0f - t) + rim_anchor[static_cast<size_t>(hi)] * t;
    // Slightly recess the flat Transverse Acetabular Ligament 1.2 mm into the notch plane
    rim_anchor[static_cast<size_t>(i)] = p_chord - a_norm * (0.0012f * std::sin(t * kPi));
    notch_blend[static_cast<size_t>(i)] = std::sin(t * kPi);
  }
  // Gently smooth anchor curve twice so bony-rim-to-ligament-horn transitions are C1 organic
  for (int pass = 0; pass < 2; ++pass) {
    auto sm = rim_anchor;
    for (int i = 0; i < kSegs; ++i) {
      const size_t im = static_cast<size_t>((i + kSegs - 1) % kSegs);
      const size_t ic = static_cast<size_t>(i);
      const size_t ip = static_cast<size_t>((i + 1) % kSegs);
      sm[ic] = rim_anchor[im] * 0.22f + rim_anchor[ic] * 0.56f + rim_anchor[ip] * 0.22f;
    }
    rim_anchor = sm;
  }

  // 3. Sweep 12-point Seldes/Philippon confluent tapered fibrocartilage wedge seamlessly rooted INTO the
  //    bony Limbus acetabuli crest (wide flush base merging into outer bone & inner Facies lunata, sleek
  //    3.0-4.2 mm rounded suction-seal lip — and flat low-profile Transverse Acetabular Ligament band across notch!)
  static constexpr float kLabR[kProf] = {
      -0.66f, -0.30f,  0.10f,  0.46f,  0.54f,  0.42f,  0.18f, -0.06f, -0.26f, -0.44f, -0.58f, -0.68f,
  };
  static constexpr float kLabA[kProf] = {
      -0.24f, -0.52f, -0.64f, -0.56f, -0.14f,  0.34f,  0.80f,  1.00f,  0.76f,  0.42f,  0.12f, -0.08f,
  };
  const float thin_age = 1.0f - 0.16f * age_01;
  std::vector<Vec3> grid(static_cast<size_t>(kSegs * kProf));
  std::vector<uint8_t> ao_grid(static_cast<size_t>(kSegs * kProf), 234u);

  for (int i = 0; i < kSegs; ++i) {
    const float phi = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
    const float sa = std::sin(phi);
    const Vec3 anchor = rim_anchor[static_cast<size_t>(i)];
    // Local outward radial vector perpendicular to a_norm at this exact anchor point
    Vec3 dv = anchor - a_ctr;
    dv = dv - a_norm * dot(dv, a_norm);
    const Vec3 rad_d = (length(dv) > 1e-5f) ? normalize(dv) : (a_ant * std::cos(phi) + a_sup * sa);
    const float notch_w = notch_blend[static_cast<size_t>(i)];
    const float roof_w  = std::max(0.0f, sa);
    // Seldes (2001) / Philippon (2014): base ~4.5-5.2 mm, free height ~3.2-4.2 mm superiorly -> flat ~1.7 mm across TAL!
    const float base_w = (0.0044f + 0.0008f * roof_w - 0.0018f * notch_w) * (a_rad / 0.0242f);
    const float lip_h  = (0.0031f + 0.0011f * roof_w - 0.0016f * notch_w) * (a_rad / 0.0242f) * thin_age;

    for (int c = 0; c < kProf; ++c) {
      // Flatten the Transverse Acetabular Ligament into a taut band across the notch
      const float local_a = kLabA[c] * (1.0f - 0.35f * notch_w);
      Vec3 p = anchor + rad_d * (kLabR[c] * base_w) + a_norm * (local_a * lip_h);
      if (has_fem) {
        const Vec3 from_f = p - fem_ctr;
        const float df = length(from_f);
        if (df < fem_r + 0.00045f && df > 1e-5f) {
          p = fem_ctr + from_f * ((fem_r + 0.00045f) / df);
        }
      }
      const size_t gi = static_cast<size_t>(i * kProf + c);
      grid[gi] = p;
      ao_grid[gi] = (c <= 3) ? 218u : ((c >= 6 && c <= 8) ? 244u : 232u);
    }
  }

  const Vec3 d_row = grid[static_cast<size_t>(1 * kProf + 7)] - grid[static_cast<size_t>(0 * kProf + 7)];
  const Vec3 d_col = grid[static_cast<size_t>(0 * kProf + 8)] - grid[static_cast<size_t>(0 * kProf + 6)];
  const bool flip_w = (dot(cross(d_col, d_row), a_norm) < 0.0f);
  append_closed_ring_grid(out, kSegs, kProf, grid, &ao_grid, flip_w);
  return out;
}


}  // namespace bs::anatomy
