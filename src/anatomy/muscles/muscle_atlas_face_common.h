// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Skull-conformal facial scaffold shared by `muscle_atlas_head_eye_nose.cpp` and
 * `muscle_atlas_facial_mimetic.cpp` (`COMPLEMENT 1` of the clinical `BMYO0001` HeadNeck path).
 *
 * `FacialScaffold` owns the full-resolution 5.5 mm ectocranial voxel hash, the live nasal-bridge
 * and bilateral orbital frame measurements, the shared grid fairing kernel, the skull-conformal
 * strap synthesizer, and the symmetric bilateral anchor sampler. Keeping the scaffold in one
 * header lets both halves of the facial complement stay well under 850 lines each while
 * preserving every numeric expression byte for byte.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/muscles/muscle_common.h"
#include "anatomy/muscles/muscle_atlas_face_common.h"

namespace bs::anatomy::muscle_detail {

/// Full-resolution 5.5 mm voxel hash of ALL ectocranial & mandibular vertices (zero subsampling!)
  struct SkullVoxelGrid {
    float cell = 0.0055f;
    struct Vtx { Vec3 pos; Vec3 norm; bool is_jaw; };
    std::vector<Vtx> verts;
    std::unordered_map<int64_t, std::vector<uint32_t>> grid;

    static int64_t key(int ix, int iy, int iz) noexcept {
      return (static_cast<int64_t>(ix) * 73856093LL) ^
             (static_cast<int64_t>(iy) * 19349663LL) ^
             (static_cast<int64_t>(iz) * 83492791LL);
    }

    void add_sample(const Vec3& p, const Vec3& n, bool is_jaw) {
      const uint32_t id = static_cast<uint32_t>(verts.size());
      verts.push_back({p, normalize(n), is_jaw});
      const int ix = static_cast<int>(std::floor(p.x / cell));
      const int iy = static_cast<int>(std::floor(p.y / cell));
      const int iz = static_cast<int>(std::floor(p.z / cell));
      grid[key(ix, iy, iz)].push_back(id);
    }

    void add_bone(const BoneIndex* bi, bool is_jaw) {
      if (!bi || !bi->mesh) return;
      const auto& m = *bi->mesh;
      const size_t nv = m.positions.size() / 3u;
      if (nv == 0u || m.normals.size() != nv * 3u) return;
      verts.reserve(verts.size() + nv);
      for (size_t i = 0; i < nv; ++i) {
        add_sample({m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]},
                   {m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}, is_jaw);
      }
    }

    // Snap to nearest outer bone/cartilage surface whose normal agrees with `pref_n` (prevents inner-orbit traps!).
    bool snap_outer(const Vec3& q, const Vec3& pref_n, float max_r, float min_dot,
                    Vec3& out_pos, Vec3& out_norm, int filter = 0) const {
      const Vec3 pn = normalize(pref_n);
      const int cx = static_cast<int>(std::floor(q.x / cell));
      const int cy = static_cast<int>(std::floor(q.y / cell));
      const int cz = static_cast<int>(std::floor(q.z / cell));
      const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
      float best_sc = max_r * 1.45f;
      uint32_t best_id = 0xFFFFFFFFu;
      for (int dx = -rad; dx <= rad; ++dx)
        for (int dy = -rad; dy <= rad; ++dy)
          for (int dz = -rad; dz <= rad; ++dz) {
            auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
            if (it == grid.end()) continue;
            for (uint32_t id : it->second) {
              const auto& v = verts[id];
              if (filter == 1 && v.is_jaw) continue;
              if (filter == 2 && !v.is_jaw) continue;
              const float nd = dot(v.norm, pn);
              if (nd < min_dot) continue;
              const float d = length(v.pos - q);
              if (d > max_r) continue;
              const float sc = d + (1.0f - nd) * 0.0045f;
              if (sc < best_sc) { best_sc = sc; best_id = id; }
            }
          }
      if (best_id == 0xFFFFFFFFu) return false;
      out_pos = verts[best_id].pos;
      out_norm = verts[best_id].norm;
      return true;
    }
  };

/// Bone-conformal scaffold for the facial mimetic, nasal cartilage and masticatory complements.
struct FacialScaffold {
  explicit FacialScaffold(MuscleBuildContext& build_ctx);

  MuscleBuildContext& ctx;
  ProceduralBoneMesh& hm;
  const BoneIndex* hd = nullptr;
  const BoneIndex* jaw = nullptr;
  uint8_t j_cr = 0u;
  uint8_t j_jaw = 0u;
  SkullVoxelGrid sk_grid;

  // Measured live facial midline and symmetrized craniofacial anchor frame.
  float face_mid_x = 0.0f;
  float u_mid_x = 0.5f;
  AnchorPoint ref_sup_l{}, ref_sup_r{}, ref_inf_l{}, ref_inf_r{};
  AnchorPoint ref_med_l{}, ref_med_r{}, ref_lat_l{}, ref_lat_r{};
  Vec3 nasal_bridge_pt{};
  Vec3 nasal_tip_pt{};
  Vec3 nasal_base_pt{};
  std::array<Vec3, 2> nasal_ala_pt{};
  std::array<Vec3, 3> frontalis_brow_pts{};  // [0]=L mid-brow, [1]=R mid-brow, [2]=glabella midline

  // Symmetrized orbital rim landmarks, globe centres and orbital floor envelope.
  std::array<Vec3, 2> orb_inf_rim{}, orb_med_rim{}, orb_sup_rim{};
  float orb_dx_sym = 0.0f;
  float orb_y_sym = 0.0f;
  float orb_z_sym = 0.0f;
  float z_floor_rim_sym = 0.0f;

  // Perioral hub centre and bilateral modiolus corners produced by `build_perioral_mimetic`.
  Vec3 mouth_c{};
  std::array<Vec3, 2> modiolus{};

  static void smooth_grid(std::vector<Vec3>& pts, int nu, int nv, int passes, bool lock_u_ends = true,
                        bool lock_v_edges = false) {
    for (int p = 0; p < passes; ++p) {
      std::vector<Vec3> nxt = pts;
      for (int iu = 0; iu < nu; ++iu) {
        for (int iv = 0; iv < nv; ++iv) {
          if (lock_u_ends && (iu == 0 || iu == nu - 1)) continue;
          if (lock_v_edges && (iv == 0 || iv == nv - 1)) continue;
          Vec3 sum = pts[static_cast<size_t>(iu * nv + iv)] * 4.0f;
          float w = 4.0f;
          if (iu > 0)      { sum = sum + pts[static_cast<size_t>((iu - 1) * nv + iv)]; w += 1.0f; }
          if (iu + 1 < nu) { sum = sum + pts[static_cast<size_t>((iu + 1) * nv + iv)]; w += 1.0f; }
          if (iv > 0)      { sum = sum + pts[static_cast<size_t>(iu * nv + (iv - 1))]; w += 1.0f; }
          if (iv + 1 < nv) { sum = sum + pts[static_cast<size_t>(iu * nv + (iv + 1))]; w += 1.0f; }
          nxt[static_cast<size_t>(iu * nv + iv)] = sum * (1.0f / w);
        }
      }
      pts = std::move(nxt);
    }
  };

  // Exact skull-conformal facial muscle synthesizer:
  //   - `fu = 0`: anchored 0.0-0.5 mm flush on live bone periosteum (ZERO floating end lift!)
  //   - interior: smoothly hugs live outer skull/jaw/nasal cartilage via `sk_grid` without clipping bone
  //   - `fu = 1`: flows cleanly into bony insertion OR interdigitates directly INTO Orbicularis/Modiolus/Frontalis!
  void emit_conformal_facial(const std::string& name, const char* ta2, const char* latin,
                             const Vec3& p_orig, const Vec3& p_ins, const Vec3& out_n,
                             float w0_m, float w_mid_m, float w1_m, float thick_m,
                             float layer_lift_mm, float conform_w, int bone_filter,
                             bool snap_orig_bone, bool snap_ins_bone,
                             uint8_t j_a, uint8_t j_b, float pcsa_cm2) {
    constexpr int kU = 19, kV = 11;
    std::vector<Vec3> sp(kU * kV), sn(kU * kV);
    std::vector<float> st(kU * kV);
    std::vector<uint8_t> sm(kU * kV, 51u), sj(kU * kV, j_a), sjb(kU * kV, j_b);
    std::vector<float> swa(kU * kV, 1.0f);

    const float lift_m = std::clamp(layer_lift_mm, 0.35f, 3.0f) * 0.001f;
    const float span_len = std::max(0.010f, length(p_ins - p_orig));
    const Vec3 tang = normalize(p_ins - p_orig);
    const Vec3 n0 = normalize(out_n - tang * dot(out_n, tang));
    const Vec3 lat = normalize(cross(tang, n0));
    // Gentle organic rounded end-caps eliminate 90-deg corners WITHOUT turning broad muscles into pointy petals!
    const float cap_len = std::clamp(0.22f * w_mid_m / span_len, 0.04f, 0.11f);

    for (int iu = 0; iu < kU; ++iu) {
      const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
      // Smooth natural anatomical strap rounding at BOTH ends (broad rounded origins/insertions, zero 90-deg corners!)
      const float end_round_w = 0.54f + 0.46f * std::pow(sin_pi01(fu), 0.30f);
      const float w_u = ((fu < 0.5f) ? (w0_m + (w_mid_m - w0_m) * std::sin(kPi * fu))
                                     : (w1_m + (w_mid_m - w1_m) * std::sin(kPi * fu))) * end_round_w;
      const float wa_u = 1.0f - (fu * fu * (3.0f - 2.0f * fu));
      for (int iv = 0; iv < kV; ++iv) {
        const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
        const float lf = (fv - 0.5f) * 2.0f;
        // Superelliptical semicircular end-cap rounding: lateral fibers tuck cleanly inward along `tang`!
        const float cap_r = 1.0f - std::sqrt(std::max(0.0f, 1.0f - lf * lf));
        const float fu_eff = std::clamp(
            fu + cap_len * cap_r * (1.0f - 2.0f * fu) * (1.0f - 0.55f * std::sin(kPi * fu)),
            0.0f, 1.0f);
        const Vec3 c_lin = lerp3(p_orig, p_ins, fu_eff);
        const Vec3 n_est = normalize(n0 + lat * (0.28f * lf));
        Vec3 q = c_lin + lat * (lf * 0.5f * w_u);

        Vec3 bp{}, bn{};
        const bool at_orig = (iu == 0 && snap_orig_bone);
        const bool at_ins  = (iu == kU - 1 && snap_ins_bone);
        const float search_r = (at_orig || at_ins) ? 0.018f : 0.016f;
        if (sk_grid.snap_outer(q, n_est, search_r, 0.18f, bp, bn, bone_filter)) {
          const float sd = dot(q - bp, bn);
          const float target_lift = (at_orig || at_ins) ? std::min(lift_m, 0.00040f) : lift_m;
          const Vec3 q_proj = bp + bn * target_lift;
          if (at_orig || at_ins) {
            const Vec3 q_norm_proj = q + bn * (target_lift - sd);
            Vec3 q_bl = lerp3(q_norm_proj, q_proj, 0.35f);
            q_bl.y = std::clamp(q_bl.y, q.y - 0.0018f, q.y + 0.0018f);
            q = q_bl;
          } else if (sd < target_lift) {
            q = q + bn * (target_lift - sd);
          } else if (conform_w > 0.01f && sd < 0.011f) {
            const float end_taper = snap_ins_bone ? 1.0f : (1.0f - 0.85f * fu * fu);
            const float pull = std::clamp(conform_w * end_taper, 0.0f, 0.92f);
            Vec3 q_bl = lerp3(q, q_proj, pull);
            q_bl.y = std::clamp(q_bl.y, q.y - 0.0022f, q.y + 0.0022f);
            q = q_bl;
          }
          sn[static_cast<size_t>(iu * kV + iv)] = normalize(lerp3(n_est, bn, 0.55f));
        } else {
          sn[static_cast<size_t>(iu * kV + iv)] = n_est;
        }
        // Smooth perimeter feathering so edges melt naturally into bone / OrbicularisOris / Modiolus!
        const float edge_tuck = (1.0f - std::sin(kPi * fu) * std::sqrt(std::max(0.0f, 1.0f - lf * lf)));
        if (!snap_ins_bone && fu > 0.68f) {
          const float t_in = (fu - 0.68f) / 0.32f;
          q = q - n_est * (0.00058f * t_in * t_in);
        } else if (edge_tuck > 0.35f) {
          q = q - n_est * (0.00028f * (edge_tuck - 0.35f));
        }
        const size_t k = static_cast<size_t>(iu * kV + iv);
        sp[k] = q;
        const float u_env = std::pow(sin_pi01(fu), 0.72f);
        const float v_env = std::pow(std::max(0.0f, 1.0f - lf * lf), 0.72f);
        st[k] = std::max(0.00007f, thick_m * (0.06f + 0.94f * u_env * v_env));
        sm[k] = 51u;
        swa[k] = (j_a == j_b) ? 1.0f : wa_u;
      }
    }
    smooth_grid(sp, kU, kV, 3, true, false);
    // Final interior bone-clearance clamp so smoothing never dips into maxilla/zygoma/mandible
    for (int iu = 1; iu + 1 < kU; ++iu) {
      for (int iv = 0; iv < kV; ++iv) {
        const size_t k = static_cast<size_t>(iu * kV + iv);
        Vec3 bp{}, bn{};
        if (sk_grid.snap_outer(sp[k], sn[k], 0.012f, 0.18f, bp, bn, bone_filter)) {
          const float sd = dot(sp[k] - bp, bn);
          const float min_clear = std::max(0.00050f, lift_m * 0.72f);
          if (sd < min_clear) sp[k] = sp[k] + bn * (min_clear - sd);
        }
      }
    }
    append_curved_sheet(hm, kU, kV, sp, sn, st, sm, sj, 0.14f, &sjb, &swa, false);
    ctx.record_sheet_state(name, ta2, latin, MuscleRegionMask::HeadNeck, false,
                       length(p_ins - p_orig) * 1000.0f, pcsa_cm2, 0.0f);
  }

  // Strictly symmetric bilateral facial anchor sampler around `face_mid_x`:
  // samples BOTH Left & Right sides on the live CT skull/jaw and mirrors (|dx|, y, z) symmetrically!
  std::array<Vec3, 2> sym_face_anchor(const BoneIndex* bi, float ux_abs, float uy, float uz,
                                    float nx_abs, float ny, float nz) {
    const float bi_umid = std::clamp((face_mid_x - bi->bmin.x) / std::max(0.06f, bi->span.x), 0.40f, 0.60f);
    const AnchorPoint al = resolve_bone_anchor(bi, bi_umid + ux_abs, uy, uz, { nx_abs, ny, nz}, 0.0f);
    const AnchorPoint ar = resolve_bone_anchor(bi, bi_umid - ux_abs, uy, uz, {-nx_abs, ny, nz}, 0.0f);
    if (al.valid && ar.valid) {
      const float dx = 0.5f * (std::fabs(al.pos.x - face_mid_x) + std::fabs(ar.pos.x - face_mid_x));
      const float py = 0.5f * (al.pos.y + ar.pos.y);
      // Prefer anterior cortical margin when one side dips into an open orbital/piriform fossa
      const float pz = 0.35f * std::min(al.pos.z, ar.pos.z) + 0.65f * std::max(al.pos.z, ar.pos.z);
      return {Vec3{face_mid_x + dx, py, pz}, Vec3{face_mid_x - dx, py, pz}};
    }
    const Vec3 p = al.valid ? al.pos : ar.pos;
    const float dx = std::fabs(p.x - face_mid_x);
    return {Vec3{face_mid_x + dx, p.y, p.z}, Vec3{face_mid_x - dx, p.y, p.z}};
  }

  /// Epicranial galea + frontalis, 5-part nasal hyaline cartilages, globes and Orbicularis Oculi.
  void build_epicranial_nasal_orbital();

  /// Perioral Orbicularis Oris hub and the bilateral 4-layer mimetic / masticatory sheets.
  void build_perioral_mimetic();
};

}  // namespace bs::anatomy::muscle_detail
