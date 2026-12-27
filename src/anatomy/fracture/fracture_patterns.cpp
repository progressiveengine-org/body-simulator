// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Per-pattern fracture application and the shared watertight osteotomy helpers.
 *
 * Verbatim slice of `src/anatomy/skeleton_fracture.cpp` (fracture pattern catalogue, CLI keys, watertight osteotomy / resection).
 */
#include "anatomy/fracture/fracture_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_fracture.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

using namespace fracture_detail;

FractureReport apply_bone_fracture(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneFractureSpec& spec) {
  FractureReport rep;
  rep.pattern = spec.pattern;
  if (spec.pattern == BoneFracturePattern::None || skel.parts.empty()) return rep;

  const float disp = std::clamp(spec.displacement_01, 0.0f, 1.0f);
  const float comm = std::clamp(spec.comminution_01, 0.0f, 1.0f);
  const float lvl = std::clamp(spec.level_01, 0.18f, 0.82f);
  const float env_cap = spec.closed_envelope ? 1.0f : 1.55f;
  const std::string side_suf = spec.right_side ? "_R" : "_L";
  const float sgn_lat = spec.right_side ? -1.0f : 1.0f;  // -X = Right lateral, +X = Left lateral

  // Helper to remove obsolete internal medullary liner when a long bone is fractured
  auto should_drop_part = [&](const ProceduralBoneMesh& p) -> bool {
    if (p.material == BoneMaterialKind::EndostealMarrow) {
      if (spec.pattern >= BoneFracturePattern::FemurMidshaftTransverse &&
          spec.pattern <= BoneFracturePattern::FemurComminutedShatter &&
          p.name.find("Femur") != std::string::npos) return true;
      if (spec.pattern == BoneFracturePattern::TibiaFibulaShaftOblique &&
          (p.name.find("Tibia") != std::string::npos || p.name.find("Fibula") != std::string::npos)) return true;
      if (spec.pattern == BoneFracturePattern::HumerusMidshaftSpiral &&
          p.name.find("Humerus") != std::string::npos) return true;
    }
    return false;
  };

  std::vector<ProceduralBoneMesh> next_parts;
  next_parts.reserve(skel.parts.size() + 32u);

  for (const auto& p : skel.parts) {
    if (should_drop_part(p)) continue;

    bool handled = false;
    const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(p.name));
    const BBox3 bb = compute_mesh_bbox(p.positions);

    switch (spec.pattern) {
      case BoneFracturePattern::FemurMidshaftTransverse: {
        if (p.name == ("Femur" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + lvl * bb.span.y;
          const float rough = (0.0014f + 0.0018f * comm);
          const uint32_t ph = hash_u32(spec.seed ^ 0x32A3u);
          auto field = [y_cut, ph, rough](Vec3f v) noexcept {
            return (v.y - y_cut) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, {0.0f, 1.0f, 0.0f}, false, 2.4f);
          plans[0].role = "Proximal Femoral Shaft (Iliopsoas/Gluteus Medius Pull)";
          plans[0].translation = {sgn_lat * 0.0035f * disp * env_cap, 0.0015f * disp, 0.0055f * disp * env_cap};
          plans[0].rotation = {0.11f * disp, 0.0f, -sgn_lat * 0.08f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, {0.0f, 1.0f, 0.0f}, true, 2.4f);
          plans[1].role = "Distal Femoral Shaft (Adductor Medial Shift & Shortening)";
          plans[1].translation = {-sgn_lat * 0.0085f * disp * env_cap, 0.0095f * disp * env_cap, -0.0040f * disp};
          plans[1].rotation = {-0.07f * disp, 0.0f, sgn_lat * 0.06f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::FemurMidshaftSpiral: {
        if (p.name == ("Femur" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + lvl * bb.span.y;
          const float rough = (0.0012f + 0.0014f * comm);
          const uint32_t ph = hash_u32(spec.seed ^ 0x32A1u);
          // Steep dramatic 3D helicoidal torsional cleavage surface (~85 mm spiral spike wrapping shaft!)
          const Vec3f ctr = bb.ctr;
          const Vec3f approx_n = norm3({sgn_lat * 0.65f, 0.58f, 0.48f});
          auto field = [y_cut, ctr, sgn_lat, ph, rough](Vec3f v) noexcept {
            const float dx = v.x - ctr.x, dz = v.z - ctr.z;
            const float ang = std::atan2(dz, sgn_lat * dx);
            const float spiral_y = 0.044f * std::sin(ang) + 0.014f * std::sin(2.0f * ang + 0.70f);
            return (v.y - (y_cut + spiral_y)) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, approx_n, false, 2.4f);
          plans[0].role = "Proximal Spiral Beak Fragment";
          plans[0].translation = {sgn_lat * 0.0052f * disp * env_cap, 0.0045f * disp, 0.0042f * disp * env_cap};
          plans[0].rotation = {0.06f * disp, sgn_lat * 0.14f * disp, -sgn_lat * 0.06f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, approx_n, true, 2.4f);
          plans[1].role = "Distal Torsional Spiral Fragment";
          plans[1].translation = {-sgn_lat * 0.0065f * disp * env_cap, -0.0038f * disp * env_cap, -0.0035f * disp};
          plans[1].rotation = {-0.05f * disp, -sgn_lat * 0.12f * disp, sgn_lat * 0.05f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::FemurButterflyWedge: {
        if (p.name == ("Femur" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + lvl * bb.span.y;
          const float rough = (0.0012f + 0.0015f * comm);
          const uint32_t ph1 = hash_u32(spec.seed ^ 0x32B21u);
          const uint32_t ph2 = hash_u32(spec.seed ^ 0x32B22u);
          // Two converging oblique planes meeting on lateral tension wall -> large ~55 mm medial triangular Butterfly Wedge!
          // For medial vertices `(v.x - apex.x)*sgn_lat < 0`: BOTH `f_up < 0` and `f_dn < 0` -> isolates medial wedge!
          const Vec3f apex{bb.ctr.x + sgn_lat * 0.013f, y_cut, bb.ctr.z};
          const Vec3f n_up = norm3({sgn_lat * 0.56f, 0.82f, 0.08f});
          const Vec3f n_dn = norm3({sgn_lat * 0.56f, -0.82f, -0.08f});
          auto f_up = [apex, n_up, ph1, rough](Vec3f v) noexcept {
            return dot3(v - apex, n_up) + cleavage_roughness(v, ph1, rough);
          };
          auto f_dn = [apex, n_dn, ph2, rough](Vec3f v) noexcept {
            return dot3(v - apex, n_dn) + cleavage_roughness(v, ph2, rough);
          };
          const SolidFragment prox = clip_solid_by_field(base, f_up, n_up, false, 2.4f);
          const SolidFragment below_up = clip_solid_by_field(base, f_up, n_up, true, 2.4f);
          const SolidFragment wedge = clip_solid_by_field(below_up, f_dn, n_dn, true, 2.4f);
          const SolidFragment dist = clip_solid_by_field(below_up, f_dn, n_dn, false, 2.4f);

          std::vector<FragmentPlan> plans(3);
          plans[0].rest_solid = prox;
          plans[0].role = "Proximal Femoral Shaft";
          plans[0].translation = {sgn_lat * 0.0042f * disp * env_cap, 0.0042f * disp, 0.0035f * disp};
          plans[0].rotation = {0.07f * disp, 0.0f, -sgn_lat * 0.06f * disp};
          plans[0].local_adj = {1u, 2u};

          plans[1].rest_solid = dist;
          plans[1].role = "Distal Femoral Shaft";
          plans[1].translation = {sgn_lat * 0.0020f * disp * env_cap, -0.0038f * disp * env_cap, -0.0028f * disp};
          plans[1].rotation = {-0.05f * disp, 0.0f, sgn_lat * 0.05f * disp};
          plans[1].local_adj = {0u, 2u};

          plans[2].rest_solid = wedge;
          plans[2].role = "Medial Compression Butterfly Wedge";
          plans[2].translation = {-sgn_lat * 0.0125f * disp * env_cap, -0.0010f * disp, 0.0055f * disp * env_cap};
          plans[2].rotation = {0.10f * disp, sgn_lat * 0.14f * disp, -sgn_lat * 0.18f * disp};
          plans[2].local_adj = {0u, 1u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::FemurComminutedShatter: {
        if (p.name == ("Femur" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + lvl * bb.span.y;
          const Vec3f c0{bb.ctr.x, y_cut, bb.ctr.z};
          const int n_shards = (comm > 0.55f) ? 6 : 4;
          std::vector<Vec3f> seeds;
          seeds.reserve(static_cast<size_t>(n_shards + 2));
          seeds.push_back(c0 + Vec3f{0.0f, +0.062f, 0.0f});  // 0: Proximal shaft
          seeds.push_back(c0 + Vec3f{0.0f, -0.062f, 0.0f});  // 1: Distal shaft
          for (int si = 0; si < n_shards; ++si) {
            const float ang = static_cast<float>(si) * (6.283185f / static_cast<float>(n_shards)) + 0.35f;
            const float dy = ((si % 2 == 0) ? 0.017f : -0.017f) +
                             ((hash_u32(spec.seed + static_cast<uint32_t>(si) * 19u) & 255u) / 255.0f - 0.5f) * 0.014f;
            seeds.push_back(c0 + Vec3f{std::cos(ang) * 0.013f, dy, std::sin(ang) * 0.013f});
          }
          std::vector<std::vector<uint32_t>> adj;
          auto cells = voronoi_shatter_solid(base, seeds, spec.seed ^ 0x32C3u, 0.0014f + 0.0012f * comm, 2.2f, adj);
          std::vector<FragmentPlan> plans(cells.size());
          for (size_t i = 0; i < cells.size(); ++i) {
            plans[i].rest_solid = std::move(cells[i]);
            plans[i].local_adj = std::move(adj[i]);
            if (i == 0u) {
              plans[i].role = "Proximal Femoral Shaft";
              plans[i].translation = {sgn_lat * 0.0035f * disp, 0.0030f * disp, 0.0040f * disp};
              plans[i].rotation = {0.07f * disp, 0.0f, -sgn_lat * 0.06f * disp};
            } else if (i == 1u) {
              plans[i].role = "Distal Femoral Shaft";
              plans[i].translation = {-sgn_lat * 0.0045f * disp, 0.0085f * disp * env_cap, -0.0030f * disp};
              plans[i].rotation = {-0.05f * disp, 0.0f, sgn_lat * 0.05f * disp};
            } else {
              plans[i].role = "Comminuted Diaphyseal Shard #" + std::to_string(i - 1u);
              const Vec3f out_dir = norm3({seeds[i].x - c0.x, (seeds[i].y - c0.y) * 0.25f, seeds[i].z - c0.z});
              const float jitter = 0.72f + 0.56f * ((hash_u32(spec.seed + static_cast<uint32_t>(i) * 97u) & 255u) / 255.0f);
              plans[i].translation = out_dir * (0.0085f * disp * env_cap * jitter);
              plans[i].rotation = {
                  ((i % 2 == 0) ? 1.0f : -1.0f) * 0.14f * disp * jitter,
                  ((i % 3 == 0) ? 1.0f : -1.0f) * 0.12f * disp,
                  ((i % 2 == 1) ? 1.0f : -1.0f) * 0.16f * disp * jitter,
              };
            }
          }
          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::PelvisWatermelonTileC: {
        // High-Energy Closed Pelvic Ring Shatter (AO 61-C3 / Tile C3 / Young-Burgess VS+LC3 — "Watermelon Drop")!
        if (p.name == "Pelvis_R" || p.name == "Pelvis_L") {
          handled = true;
          const bool primary = (p.name == "Pelvis_R");
          const float psgn = primary ? -1.0f : 1.0f;  // +1 = Left lateral (+X), -1 = Right lateral (-X)
          const float d_scale = primary ? 1.0f : 0.68f;
          const SolidFragment base = from_bone_mesh(p, jid);
          auto pt_u = [&](float ux_m2l, float uy, float uz) -> Vec3f {
            const float x = (psgn > 0.0f) ? (bb.mn.x + ux_m2l * bb.span.x) : (bb.mx.x - ux_m2l * bb.span.x);
            return {x, bb.mn.y + uy * bb.span.y, bb.mn.z + uz * bb.span.z};
          };
          std::vector<Vec3f> seeds;
          std::vector<std::string> roles;
          if (primary) {
            // 7-shard primary impact hemipelvis: iliac crest, posterior SI crescent, ASIS anterior column,
            // acetabular roof, ischial posterior column, superior pubic ramus, inferior pubic ramus!
            seeds = {
                pt_u(0.76f, 0.86f, 0.56f),  // 0: Superior Iliac Crest Wing
                pt_u(0.40f, 0.72f, 0.16f),  // 1: Posterior Iliac / SI Crescent
                pt_u(0.86f, 0.68f, 0.82f),  // 2: Anterior Column / ASIS-AIIS
                pt_u(0.66f, 0.44f, 0.58f),  // 3: Acetabular Dome / Central Column
                pt_u(0.46f, 0.14f, 0.34f),  // 4: Posterior Column / Ischial Tuberosity
                pt_u(0.28f, 0.32f, 0.84f),  // 5: Superior Pubic Ramus
                pt_u(0.14f, 0.14f, 0.86f),  // 6: Pubic Body & Inferior Ramus
            };
            roles = {
                "Right Iliac Crest Burst Fragment",
                "Right Posterior SI Crescent Fragment",
                "Right Anterior Column / ASIS Fragment",
                "Right Acetabular Dome Fragment",
                "Right Ischial Tuberosity Fragment",
                "Right Superior Pubic Ramus Shard",
                "Right Pubic Symphysis / Inferior Ramus Shard",
            };
          } else {
            // 5-shard contralateral counter-impact hemipelvis (oblique LC3 iliac wing fracture + straddle pubic rami!)
            seeds = {
                pt_u(0.84f, 0.80f, 0.74f),  // 0: Left Anterior Iliac Wing / ASIS
                pt_u(0.46f, 0.74f, 0.20f),  // 1: Left Posterior Iliac / SI Crescent
                pt_u(0.64f, 0.40f, 0.54f),  // 2: Left Acetabular Column
                pt_u(0.44f, 0.14f, 0.36f),  // 3: Left Ischial Pillar
                pt_u(0.20f, 0.22f, 0.84f),  // 4: Left Pubic Rami Straddle Fragment
            };
            roles = {
                "Left Anterior Iliac Wing Oblique Fragment",
                "Left Posterior Iliac SI Fragment",
                "Left Acetabular Column Fragment",
                "Left Ischial Pillar Fragment",
                "Left Pubic Straddle Fragment",
            };
          }
          std::vector<std::vector<uint32_t>> adj;
          auto cells = voronoi_shatter_solid(base, seeds, spec.seed ^ (primary ? 0x61C31u : 0x61C32u),
                                             0.0022f + 0.0018f * comm, 1.45f, adj);
          std::vector<FragmentPlan> plans(cells.size());
          for (size_t i = 0; i < cells.size(); ++i) {
            plans[i].rest_solid = std::move(cells[i]);
            plans[i].role = roles[i];
            plans[i].local_adj = std::move(adj[i]);
            // Closed soft-tissue "watermelon" burst excursions: cranial vertical shear + subtle outward clefts
            const Vec3f rad = norm3(seeds[i] - bb.ctr, {psgn, 0.2f, 0.2f});
            const float vs_up = (primary && i <= 3u) ? (0.0095f * disp * env_cap) : (0.0030f * disp * d_scale);
            const float burst_r = (0.0048f + 0.0022f * ((i % 3u) * 0.5f)) * disp * env_cap * d_scale;
            Vec3f tr = rad * burst_r + Vec3f{psgn * 0.0032f * disp * d_scale, vs_up, 0.0f};
            // Pubic rami diastasis / anterior ring opening
            if ((primary && i >= 5u) || (!primary && i == 4u)) {
              tr.x += psgn * 0.0055f * disp * env_cap;
              tr.z += 0.0045f * disp * env_cap;
              tr.y -= 0.0035f * disp * d_scale;
            }
            plans[i].translation = tr;
            const float rj = ((i % 2u == 0u) ? 1.0f : -1.0f) * disp * d_scale;
            plans[i].rotation = {0.09f * rj, psgn * 0.11f * disp * d_scale, -psgn * 0.08f * rj};
          }
          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.55f, plans, next_parts, rep);
        } else if (p.name == "Sacrum") {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          // Denis Zone II vertical transforaminal sacral fracture (right ala) + S3 transverse U-fracture!
          const float x_split = bb.ctr.x - 0.24f * bb.span.x;  // Right sacral foraminal vertical plane
          const float y_trans = bb.mn.y + 0.44f * bb.span.y;   // S3 transverse line
          const uint32_t ph1 = hash_u32(spec.seed ^ 0x5AC1u);
          const uint32_t ph2 = hash_u32(spec.seed ^ 0x5AC2u);
          const float rough = 0.0014f + 0.0012f * comm;
          auto f_vert = [x_split, ph1, rough](Vec3f v) noexcept {
            return (v.x - x_split) + cleavage_roughness(v, ph1, rough);
          };
          auto f_hor = [y_trans, ph2, rough](Vec3f v) noexcept {
            return (v.y - y_trans) + cleavage_roughness(v, ph2, rough);
          };
          const SolidFragment r_ala = clip_solid_by_field(base, f_vert, {1.0f, 0.0f, 0.0f}, true, 1.4f);
          const SolidFragment body_l = clip_solid_by_field(base, f_vert, {1.0f, 0.0f, 0.0f}, false, 1.4f);
          const SolidFragment body_sup = clip_solid_by_field(body_l, f_hor, {0.0f, 1.0f, 0.0f}, false, 1.4f);
          const SolidFragment body_inf = clip_solid_by_field(body_l, f_hor, {0.0f, 1.0f, 0.0f}, true, 1.4f);

          std::vector<FragmentPlan> plans(3);
          plans[0].rest_solid = r_ala;
          plans[0].role = "Right Sacral Ala (Denis Zone II Vertical Shear)";
          plans[0].translation = {-0.0055f * disp * env_cap, 0.0085f * disp * env_cap, -0.0032f * disp};
          plans[0].rotation = {0.05f * disp, -0.08f * disp, 0.07f * disp};
          plans[0].local_adj = {1u, 2u};

          plans[1].rest_solid = body_sup;
          plans[1].role = "Central Sacral Body S1-S2 (Spino-Pelvic Keystone)";
          plans[1].translation = {0.0012f * disp, -0.0020f * disp, 0.0018f * disp};
          plans[1].rotation = {0.04f * disp, 0.0f, 0.0f};
          plans[1].local_adj = {0u, 2u};

          plans[2].rest_solid = body_inf;
          plans[2].role = "Distal Sacrum S3-S5 (Transverse U-Fracture)";
          plans[2].translation = {0.0005f * disp, -0.0045f * disp, 0.0055f * disp * env_cap};
          plans[2].rotation = {-0.14f * disp, 0.0f, 0.0f};
          plans[2].local_adj = {0u, 1u};

          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.45f, plans, next_parts, rep);
        } else if (p.name == "PubicSymphysisFibrocartilage" && disp > 0.15f) {
          // Ruptured pubic symphysis fibrocartilage split into left/right torn halves during Tile C diastasis!
          handled = true;
          const SolidFragment sbase = from_bone_mesh(p, jid);
          const float sx_mid = bb.ctr.x;
          const uint32_t ph_s = hash_u32(spec.seed ^ 0x57AFu);
          auto f_sym = [sx_mid, ph_s](Vec3f v) noexcept {
            return (v.x - sx_mid) + cleavage_roughness(v, ph_s, 0.0008f);
          };
          SolidFragment sym_r = clip_solid_by_field(sbase, f_sym, {1.0f, 0.0f, 0.0f}, true, 0.8f);
          SolidFragment sym_l = clip_solid_by_field(sbase, f_sym, {1.0f, 0.0f, 0.0f}, false, 0.8f);
          transform_solid_fragment(sym_r, bb.ctr, {-0.0065f * disp * env_cap, 0.0030f * disp, 0.0040f * disp}, {0, 0, 0});
          transform_solid_fragment(sym_l, bb.ctr, {+0.0055f * disp * env_cap, -0.0018f * disp, 0.0032f * disp}, {0, 0, 0});
          auto emit_sym = [&](const SolidFragment& sf, const char* suf) {
            if (sf.idx.empty()) return;
            ProceduralBoneMesh m;
            m.fma_id = p.fma_id; m.name = p.name + suf;
            m.material = BoneMaterialKind::PubicSymphysis;
            m.hounsfield_units = p.hounsfield_units;
            m.positions = sf.pos; m.vertex_ao = sf.ao; m.vertex_joint_id = sf.jid; m.indices = sf.idx;
            recompute_mesh_normals(m);
            next_parts.push_back(std::move(m));
          };
          emit_sym(sym_r, "_R");
          emit_sym(sym_l, "_L");
        }
        break;
      }
      case BoneFracturePattern::TibiaFibulaShaftOblique: {
        if (p.name == ("Tibia" + side_suf) || p.name == ("Fibula" + side_suf)) {
          handled = true;
          const bool is_tib = (p.name.rfind("Tibia", 0) == 0);
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + (is_tib ? lvl : std::min(0.84f, lvl + 0.14f)) * bb.span.y;
          const Vec3f n_cut = norm3({sgn_lat * 0.56f, 0.72f, 0.40f});
          const Vec3f c0{bb.ctr.x, y_cut, bb.ctr.z};
          const uint32_t ph = hash_u32(spec.seed ^ (is_tib ? 0x42A21u : 0x42A22u));
          const float rough = (is_tib ? 0.0014f : 0.0008f) * (0.7f + 0.6f * comm);
          auto field = [c0, n_cut, ph, rough](Vec3f v) noexcept {
            return dot3(v - c0, n_cut) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, n_cut, false, is_tib ? 2.2f : 1.1f);
          plans[0].role = is_tib ? "Proximal Tibial Shaft" : "Proximal Fibular Shaft";
          plans[0].translation = {-sgn_lat * 0.0030f * disp, 0.0012f * disp, 0.0042f * disp * env_cap};
          plans[0].rotation = {0.06f * disp, 0.0f, sgn_lat * 0.05f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, n_cut, true, is_tib ? 2.2f : 1.1f);
          plans[1].role = is_tib ? "Distal Tibial Shaft (Posterior-Lateral Override)" : "Distal Fibular Shaft";
          plans[1].translation = {sgn_lat * 0.0055f * disp * env_cap, 0.0068f * disp * env_cap, -0.0040f * disp};
          plans[1].rotation = {-0.07f * disp, 0.0f, -sgn_lat * 0.06f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::HumerusMidshaftSpiral: {
        if (p.name == ("Humerus" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + std::clamp(lvl - 0.12f, 0.24f, 0.68f) * bb.span.y;  // Holstein-Lewis distal-third
          const Vec3f ctr = bb.ctr;
          const uint32_t ph = hash_u32(spec.seed ^ 0x12A1u);
          const float rough = 0.0010f + 0.0010f * comm;
          const Vec3f approx_n = norm3({sgn_lat * 0.60f, 0.65f, 0.46f});
          auto field = [y_cut, ctr, sgn_lat, ph, rough](Vec3f v) noexcept {
            const float ang = std::atan2(v.z - ctr.z, sgn_lat * (v.x - ctr.x));
            const float sy = 0.022f * std::sin(ang) + 0.008f * std::sin(2.0f * ang + 0.5f);
            return (v.y - (y_cut + sy)) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, approx_n, false, 1.9f);
          plans[0].role = "Proximal Humeral Shaft (Deltoid Abduction)";
          plans[0].translation = {sgn_lat * 0.0045f * disp * env_cap, 0.0018f * disp, 0.0032f * disp};
          plans[0].rotation = {0.06f * disp, sgn_lat * 0.12f * disp, -sgn_lat * 0.09f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, approx_n, true, 1.9f);
          plans[1].role = "Distal Humeral Spiral Beak (Radial Nerve Risk Zone)";
          plans[1].translation = {-sgn_lat * 0.0052f * disp * env_cap, 0.0062f * disp * env_cap, -0.0028f * disp};
          plans[1].rotation = {-0.05f * disp, -sgn_lat * 0.10f * disp, sgn_lat * 0.07f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.80f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::ClavicleMidshaftDisplaced: {
        if (p.name == ("Clavicula" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float x_cut = (sgn_lat > 0.0f) ? (bb.mn.x + 0.52f * bb.span.x) : (bb.mx.x - 0.52f * bb.span.x);
          const Vec3f c0{x_cut, bb.ctr.y, bb.ctr.z};
          const Vec3f n_cut = norm3({sgn_lat * 0.80f, 0.48f, 0.35f});
          const uint32_t ph = hash_u32(spec.seed ^ 0x152Au);
          const float rough = 0.0009f + 0.0008f * comm;
          auto field = [c0, n_cut, ph, rough](Vec3f v) noexcept {
            return dot3(v - c0, n_cut) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, n_cut, true, 1.4f);
          plans[0].role = "Medial Clavicle Fragment (SCM Superior-Posterior Tenting)";
          plans[0].translation = {0.0f, 0.0095f * disp * env_cap, -0.0032f * disp};
          plans[0].rotation = {-0.08f * disp, 0.0f, -sgn_lat * 0.14f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, n_cut, false, 1.4f);
          plans[1].role = "Lateral Clavicle Fragment (Arm-Weight Droop & Pec Major Override)";
          plans[1].translation = {-sgn_lat * 0.0075f * disp * env_cap, -0.0082f * disp * env_cap, 0.0038f * disp};
          plans[1].rotation = {0.06f * disp, 0.0f, sgn_lat * 0.10f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.75f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::VertebraL1BurstCompression: {
        // Target L1 on full spine, or L4 when inspecting isolated LumbarVertebraL4!
        const bool is_target = (p.name == "L1") ||
                               (p.name == "L4" &&
                                std::none_of(skel.parts.begin(), skel.parts.end(),
                                             [](const auto& q) { return q.name == "L1"; }));
        if (is_target) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          auto pt_u = [&](float ux, float uy, float uz) -> Vec3f {
            return {bb.mn.x + ux * bb.span.x, bb.mn.y + uy * bb.span.y, bb.mn.z + uz * bb.span.z};
          };
          // 5-seed AO Spine A4 complete burst: anterior superior wedge, anterior inferior body,
          // left/right lateral burst walls, and retropulsed posterior wall + intact posterior arch!
          std::vector<Vec3f> seeds = {
              pt_u(0.50f, 0.72f, 0.84f),  // 0: Anterior-Superior Collapsed Wedge
              pt_u(0.50f, 0.30f, 0.80f),  // 1: Anterior-Inferior Vertebral Body
              pt_u(0.72f, 0.52f, 0.72f),  // 2: Left Lateral Burst Cheek
              pt_u(0.28f, 0.52f, 0.72f),  // 3: Right Lateral Burst Cheek
              pt_u(0.50f, 0.54f, 0.24f),  // 4: Retropulsed Posterior Wall & Neural Arch
          };
          std::vector<std::string> roles = {
              p.name + " Anterior-Superior Wedge Fragment",
              p.name + " Inferior Body Fragment",
              p.name + " Left Lateral Burst Fragment",
              p.name + " Right Lateral Burst Fragment",
              p.name + " Posterior Retropulsed Wall & Arch",
          };
          std::vector<std::vector<uint32_t>> adj;
          auto cells = voronoi_shatter_solid(base, seeds, spec.seed ^ 0x52A4u, 0.0010f + 0.0008f * comm, 1.2f, adj);
          std::vector<FragmentPlan> plans(cells.size());
          for (size_t i = 0; i < cells.size(); ++i) {
            plans[i].rest_solid = std::move(cells[i]);
            plans[i].role = roles[i];
            plans[i].local_adj = std::move(adj[i]);
            if (i == 0u) {
              plans[i].translation = {0.0f, -0.0068f * disp * env_cap, 0.0045f * disp};
              plans[i].rotation = {0.18f * disp, 0.0f, 0.0f};
            } else if (i == 1u) {
              plans[i].translation = {0.0f, -0.0015f * disp, 0.0022f * disp};
            } else if (i == 2u) {
              plans[i].translation = {0.0048f * disp * env_cap, -0.0032f * disp, 0.0018f * disp};
              plans[i].rotation = {0.05f * disp, 0.0f, -0.10f * disp};
            } else if (i == 3u) {
              plans[i].translation = {-0.0048f * disp * env_cap, -0.0032f * disp, 0.0018f * disp};
              plans[i].rotation = {0.05f * disp, 0.0f, 0.10f * disp};
            } else {
              plans[i].translation = {0.0f, 0.0008f * disp, -0.0042f * disp * env_cap};  // Canal retropulsion!
            }
          }
          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.35f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::CraniumParietalDepressed: {
        if (p.name == "Head" || p.name == "Parietal_R" || p.name == "Parietal_L") {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          // Localized right/left parietal boss depressed comminuted skull fracture (~44 mm impact crater)
          const Vec3f impact_ctr{
              (p.name == "Head") ? (bb.ctr.x + sgn_lat * 0.38f * bb.span.x) : bb.ctr.x,
              bb.mn.y + 0.72f * bb.span.y,
              bb.mn.z + 0.44f * bb.span.z,
          };
          const Vec3f inward = norm3({-sgn_lat * 0.78f, -0.58f, 0.22f});
          const float crater_r = 0.025f + 0.007f * comm;
          const uint32_t ph_r = hash_u32(spec.seed ^ 0x91C0u);
          auto f_ring = [impact_ctr, crater_r, ph_r](Vec3f v) noexcept {
            return len3(v - impact_ctr) - crater_r + cleavage_roughness(v, ph_r, 0.0016f);
          };
          const SolidFragment intact_vault = clip_solid_by_field(base, f_ring, inward * -1.0f, false, 1.3f, true);
          const SolidFragment depressed_plug = clip_solid_by_field(base, f_ring, inward * -1.0f, true, 1.3f, true);

          // Split the depressed crater plug into 4 interlocking radial pie-wedge fragments!
          const Vec3f t1 = norm3(cross3(inward, {0.0f, 0.0f, 1.0f}));
          const Vec3f t2 = norm3(cross3(inward, t1));
          std::vector<Vec3f> w_seeds;
          for (int k = 0; k < 4; ++k) {
            const float a = static_cast<float>(k) * 1.570796f + 0.45f;
            w_seeds.push_back(impact_ctr + (t1 * std::cos(a) + t2 * std::sin(a)) * 0.011f);
          }
          std::vector<std::vector<uint32_t>> adj;
          auto wedges = voronoi_shatter_solid(depressed_plug, w_seeds, spec.seed ^ 0x91C1u, 0.0010f, 1.2f, adj);

          std::vector<FragmentPlan> plans;
          plans.reserve(1u + wedges.size());
          FragmentPlan main_p;
          main_p.rest_solid = intact_vault;
          main_p.role = "Intact Cranial Vault";
          for (size_t k = 0; k < wedges.size(); ++k) main_p.local_adj.push_back(static_cast<uint32_t>(1u + k));
          plans.push_back(std::move(main_p));

          for (size_t k = 0; k < wedges.size(); ++k) {
            FragmentPlan wp;
            wp.rest_solid = std::move(wedges[k]);
            wp.role = "Depressed Parietal Vault Wedge #" + std::to_string(k + 1u);
            const float depth = (0.0065f + 0.0022f * ((k % 2u) ? 1.0f : 0.4f)) * disp * env_cap;
            wp.translation = inward * depth;
            const float a = static_cast<float>(k) * 1.570796f + 0.45f;
            wp.rotation = {std::sin(a) * 0.16f * disp, 0.0f, std::cos(a) * 0.16f * disp};
            wp.local_adj.push_back(0u);
            for (uint32_t nb : adj[k]) wp.local_adj.push_back(1u + nb);
            plans.push_back(std::move(wp));
          }
          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.75f, plans, next_parts, rep);
        }
        break;
      }
      default:
        break;
    }

    if (!handled) {
      next_parts.push_back(p);
    }
  }

  skel.parts = std::move(next_parts);
  rep.fragment_count = static_cast<uint32_t>(rep.fragments.size());

  // Clinical orthopedic classification, hemorrhage estimate, AIS severity & Stage-3 ORIF roadmap
  switch (spec.pattern) {
    case BoneFracturePattern::FemurMidshaftTransverse:
      rep.ao_ota_code = "AO/OTA 32-A3";
      rep.classification_name = "Femoral Diaphyseal Transverse Bending Fracture";
      rep.recommended_fixation = "Antegrade Intramedullary (IM) Nail + proximal/distal interlocking screws";
      rep.estimated_blood_loss_ml = 850.0f + 450.0f * disp;
      rep.ais_severity = 3;
      break;
    case BoneFracturePattern::FemurMidshaftSpiral:
      rep.ao_ota_code = "AO/OTA 32-A1";
      rep.classification_name = "Femoral Diaphyseal Helicoidal Spiral Fracture";
      rep.recommended_fixation = "Closed reduction + Antegrade IM Nail (optional cerclage wire)";
      rep.estimated_blood_loss_ml = 900.0f + 500.0f * disp;
      rep.ais_severity = 3;
      break;
    case BoneFracturePattern::FemurButterflyWedge:
      rep.ao_ota_code = "AO/OTA 32-B2";
      rep.classification_name = "Femoral Shaft Wedge (Butterfly) Bending Fracture";
      rep.recommended_fixation = "Locked Antegrade IM Nail or Broad 4.5 mm LCP Bridging Plate";
      rep.estimated_blood_loss_ml = 1050.0f + 550.0f * disp;
      rep.ais_severity = 3;
      break;
    case BoneFracturePattern::FemurComminutedShatter:
      rep.ao_ota_code = "AO/OTA 32-C3";
      rep.classification_name = "High-Energy Comminuted Femoral Shaft Shatter";
      rep.recommended_fixation = "Static Locked Intramedullary Nail (length/rotation bridge fixation)";
      rep.estimated_blood_loss_ml = 1350.0f + 700.0f * disp;
      rep.ais_severity = 4;
      break;
    case BoneFracturePattern::PelvisWatermelonTileC:
      rep.ao_ota_code = "AO/OTA 61-C3 (Tile C / Young-Burgess VS+LC3)";
      rep.classification_name = "Closed High-Energy Pelvic Ring Shatter (Vertical Shear + Bilateral Rami)";
      rep.recommended_fixation = "Anterior symphyseal & iliopectineal recon plates + bilateral percutaneous SI screws";
      rep.estimated_blood_loss_ml = 1950.0f + 1550.0f * disp;
      rep.ais_severity = 5;
      break;
    case BoneFracturePattern::TibiaFibulaShaftOblique:
      rep.ao_ota_code = "AO/OTA 42-A2";
      rep.classification_name = "Coupled Oblique Tibial & Fibular Diaphyseal Fracture";
      rep.recommended_fixation = "Suprapatellar Tibial IM Nail + distal locking bolts";
      rep.estimated_blood_loss_ml = 420.0f + 280.0f * disp;
      rep.ais_severity = 3;
      break;
    case BoneFracturePattern::HumerusMidshaftSpiral:
      rep.ao_ota_code = "AO/OTA 12-A1 (Holstein-Lewis)";
      rep.classification_name = "Distal-Third Humeral Spiral Fracture (Radial Nerve Groove)";
      rep.recommended_fixation = "Posterior/Anterolateral 4.5 mm LCP Locking Plate + radial nerve exploration";
      rep.estimated_blood_loss_ml = 320.0f + 220.0f * disp;
      rep.ais_severity = 2;
      break;
    case BoneFracturePattern::ClavicleMidshaftDisplaced:
      rep.ao_ota_code = "AO/OTA 15-2A";
      rep.classification_name = "Displaced Midshaft Clavicular Fracture";
      rep.recommended_fixation = "Pre-contoured Superior 3.5 mm Anatomical Clavicle LCP Plate";
      rep.estimated_blood_loss_ml = 140.0f + 110.0f * disp;
      rep.ais_severity = 2;
      break;
    case BoneFracturePattern::VertebraL1BurstCompression:
      rep.ao_ota_code = "AO Spine A4";
      rep.classification_name = "Complete Vertebral Burst Fracture with Posterior Wall Retropulsion";
      rep.recommended_fixation = "Posterior T12-L2 Pedicle Screws + Dual Ti Rods + Anterior/Lateral Cage";
      rep.estimated_blood_loss_ml = 480.0f + 340.0f * disp;
      rep.ais_severity = 4;
      break;
    case BoneFracturePattern::CraniumParietalDepressed:
      rep.ao_ota_code = "ICD-11 NA02.0";
      rep.classification_name = "Comminuted Depressed Parietal Cranial Vault Fracture";
      rep.recommended_fixation = "Craniotomy Elevation + Titanium Mesh / Microplate Cranioplasty";
      rep.estimated_blood_loss_ml = 260.0f + 240.0f * disp;
      rep.ais_severity = 4;
      break;
    case BoneFracturePattern::None:
      break;
  }
  return rep;
}

const char* fracture_pattern_name(BoneFracturePattern p) noexcept {
  switch (p) {
    case BoneFracturePattern::None: return "Intact Skeleton";
    case BoneFracturePattern::FemurMidshaftTransverse: return "Femur Transverse (AO 32-A3)";
    case BoneFracturePattern::FemurMidshaftSpiral: return "Femur Spiral (AO 32-A1)";
    case BoneFracturePattern::FemurButterflyWedge: return "Femur Butterfly Wedge (AO 32-B2)";
    case BoneFracturePattern::FemurComminutedShatter: return "Femur Comminuted Shatter (AO 32-C3)";
    case BoneFracturePattern::PelvisWatermelonTileC: return "Pelvis Closed Shatter (Tile C3 / Watermelon)";
    case BoneFracturePattern::TibiaFibulaShaftOblique: return "Tibia & Fibula Oblique (AO 42-A2)";
    case BoneFracturePattern::HumerusMidshaftSpiral: return "Humerus Spiral (Holstein-Lewis)";
    case BoneFracturePattern::ClavicleMidshaftDisplaced: return "Clavicle Midshaft Displaced (AO 15-2A)";
    case BoneFracturePattern::VertebraL1BurstCompression: return "Vertebra L1 Burst (AO Spine A4)";
    case BoneFracturePattern::CraniumParietalDepressed: return "Parietal Skull Depressed Fracture";
  }
  return "Unknown";
}

const char* fracture_pattern_cli_key(BoneFracturePattern p) noexcept {
  switch (p) {
    case BoneFracturePattern::None: return "none";
    case BoneFracturePattern::FemurMidshaftTransverse: return "femur_transverse";
    case BoneFracturePattern::FemurMidshaftSpiral: return "femur_spiral";
    case BoneFracturePattern::FemurButterflyWedge: return "femur_butterfly";
    case BoneFracturePattern::FemurComminutedShatter: return "femur_comminuted";
    case BoneFracturePattern::PelvisWatermelonTileC: return "pelvis_tile_c";
    case BoneFracturePattern::TibiaFibulaShaftOblique: return "tibia_fibula_oblique";
    case BoneFracturePattern::HumerusMidshaftSpiral: return "humerus_spiral";
    case BoneFracturePattern::ClavicleMidshaftDisplaced: return "clavicle_midshaft";
    case BoneFracturePattern::VertebraL1BurstCompression: return "vertebra_burst";
    case BoneFracturePattern::CraniumParietalDepressed: return "skull_depressed";
  }
  return "none";
}

bool parse_fracture_pattern(const std::string& key, BoneFracturePattern& out) noexcept {
  if (key == "none") { out = BoneFracturePattern::None; return true; }
  if (key == "femur_transverse" || key == "transverse") { out = BoneFracturePattern::FemurMidshaftTransverse; return true; }
  if (key == "femur_spiral" || key == "spiral") { out = BoneFracturePattern::FemurMidshaftSpiral; return true; }
  if (key == "femur_butterfly" || key == "butterfly") { out = BoneFracturePattern::FemurButterflyWedge; return true; }
  if (key == "femur_comminuted" || key == "comminuted") { out = BoneFracturePattern::FemurComminutedShatter; return true; }
  if (key == "pelvis_tile_c" || key == "pelvis_watermelon" || key == "watermelon") {
    out = BoneFracturePattern::PelvisWatermelonTileC; return true;
  }
  if (key == "tibia_fibula_oblique" || key == "tibia_oblique") { out = BoneFracturePattern::TibiaFibulaShaftOblique; return true; }
  if (key == "humerus_spiral") { out = BoneFracturePattern::HumerusMidshaftSpiral; return true; }
  if (key == "clavicle_midshaft" || key == "clavicle") { out = BoneFracturePattern::ClavicleMidshaftDisplaced; return true; }
  if (key == "vertebra_burst" || key == "l1_burst" || key == "burst") { out = BoneFracturePattern::VertebraL1BurstCompression; return true; }
  if (key == "skull_depressed" || key == "depressed") { out = BoneFracturePattern::CraniumParietalDepressed; return true; }
  return false;
}

float compute_bone_mesh_volume_cm3(const ProceduralBoneMesh& src) noexcept {
  const size_t nv = src.positions.size() / 3u;
  const size_t nt = src.indices.size() / 3u;
  double vol6 = 0.0;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = src.indices[t * 3u + 0u];
    const uint32_t i1 = src.indices[t * 3u + 1u];
    const uint32_t i2 = src.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3f p0{src.positions[i0 * 3u], src.positions[i0 * 3u + 1u], src.positions[i0 * 3u + 2u]};
    const Vec3f p1{src.positions[i1 * 3u], src.positions[i1 * 3u + 1u], src.positions[i1 * 3u + 2u]};
    const Vec3f p2{src.positions[i2 * 3u], src.positions[i2 * 3u + 1u], src.positions[i2 * 3u + 2u]};
    vol6 += static_cast<double>(dot3(p0, cross3(p1, p2)));
  }
  return static_cast<float>((std::fabs(vol6) / 6.0) * 1e6);
}

void clip_bone_mesh_by_field(
    const ProceduralBoneMesh& src,
    const std::function<float(std::array<float, 3>)>& field,
    std::array<float, 3> approx_grad_dir,
    bool keep_neg,
    BoneMaterialKind core_material,
    const std::string& name_suffix,
    std::vector<ProceduralBoneMesh>& out_parts,
    float cortical_wall_mm,
    bool bridge_thin_shell_loops,
    float* kept_volume_cm3_out,
    float* cut_area_mm2_out) {
  const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(src.name));
  const SolidFragment base = from_bone_mesh(src, jid);
  auto f_vec3 = [&field](Vec3f p) -> float { return field({p.x, p.y, p.z}); };
  const SolidFragment clipped = clip_solid_by_field(
      base, f_vec3, {approx_grad_dir[0], approx_grad_dir[1], approx_grad_dir[2]},
      keep_neg, cortical_wall_mm, bridge_thin_shell_loops);
  float vol_cm3 = 0.0f, cap_mm2 = 0.0f;
  Vec3f ctr{};
  compute_solid_volume_and_centroid(clipped, vol_cm3, ctr, cap_mm2);
  if (kept_volume_cm3_out) *kept_volume_cm3_out = vol_cm3;
  if (cut_area_mm2_out) *cut_area_mm2_out = cap_mm2;
  if (clipped.idx.empty()) return;

  const size_t nv = clipped.pos.size() / 3u;
  const size_t nt = clipped.idx.size() / 3u;
  auto emit_sub = [&](bool want_core, const std::string& suf, BoneMaterialKind mat, float hu) {
    ProceduralBoneMesh m;
    m.fma_id = src.fma_id;
    m.name = src.name + name_suffix + suf;
    m.material = mat;
    m.hounsfield_units = hu;
    m.represented_bone_count = want_core ? 0u : src.represented_bone_count;
    std::vector<int32_t> remap(nv, -1);
    for (size_t t = 0; t < nt; ++t) {
      const bool is_core = (t < clipped.tri_tag.size() && clipped.tri_tag[t] == 2u);
      if (is_core != want_core) continue;
      const uint32_t a = clipped.idx[t * 3u + 0u];
      const uint32_t b = clipped.idx[t * 3u + 1u];
      const uint32_t c = clipped.idx[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      for (uint32_t k : {a, b, c}) {
        if (remap[k] < 0) {
          remap[k] = static_cast<int32_t>(m.positions.size() / 3u);
          m.positions.push_back(clipped.pos[k * 3u + 0u]);
          m.positions.push_back(clipped.pos[k * 3u + 1u]);
          m.positions.push_back(clipped.pos[k * 3u + 2u]);
          m.vertex_ao.push_back(clipped.ao[k]);
          m.vertex_joint_id.push_back(clipped.jid[k]);
        }
        m.indices.push_back(static_cast<uint32_t>(remap[k]));
      }
    }
    if (!m.indices.empty()) {
      recompute_mesh_normals(m);
      out_parts.push_back(std::move(m));
    }
  };
  emit_sub(false, "", src.material, src.hounsfield_units);
  const float core_hu = (core_material == BoneMaterialKind::EndostealMarrow) ? 45.0f : 380.0f;
  emit_sub(true, "_OstCore", core_material, core_hu);
}

}  // namespace bs::anatomy
