// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Craniofacial mesh audit: finiteness, interpupillary distance, eyelid-to-cornea
 * clearance and neck collar seam continuity.
 */
#include "anatomy/face/face_state.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>

namespace bs::anatomy {

using namespace face_detail;

namespace {

inline size_t count_non_finite_parallel(const std::vector<float>& buf) {
  std::atomic<size_t> nf{0u};
  bs::parallel_for_range(0u, buf.size(), [&](size_t beg, size_t end) {
    size_t loc = 0u;
    for (size_t i = beg; i < end; ++i) {
      if (!std::isfinite(buf[i])) ++loc;
    }
    if (loc > 0u) nf.fetch_add(loc, std::memory_order_relaxed);
  }, 65536u);
  return nf.load(std::memory_order_relaxed);
}

}  // namespace

FaceHeadAuditReport audit_face_head_anatomy(const ProceduralSkeleton& skel) {
  FaceHeadAuditReport rep{};
  const ProceduralBoneMesh* face = nullptr;
  const ProceduralBoneMesh* eyes = nullptr;
  const ProceduralBoneMesh* torso = nullptr;

  for (const auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace") face = &p;
    else if (p.name == "Eyes_GullstrandGlobes") eyes = &p;
    else if (p.name == "Skin_IntegumentTorso") torso = &p;
  }
  if (!face || face->positions.empty()) return rep;

  rep.face_vertices = face->positions.size() / 3u;
  rep.non_finite_verts += count_non_finite_parallel(face->positions);
  rep.non_finite_verts += count_non_finite_parallel(face->normals);

  if (eyes && !eyes->positions.empty()) {
    rep.eye_vertices = eyes->positions.size() / 3u;
    rep.non_finite_verts += count_non_finite_parallel(eyes->positions);
    // Compute interpupillary distance from bilateral iris vertices in strict ascending
    // index order so floating-point summation is bit-exact across 1T and 8T.
    double lx = 0.0, rx = 0.0;
    size_t lc = 0u, rc = 0u;
    const size_t eye_mat_n = std::min(rep.eye_vertices, eyes->vertex_material.size());
    for (size_t i = 0; i < eye_mat_n; ++i) {
      if (eyes->vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::IrisBlue)) {
        const float x = eyes->positions[i * 3u];
        if (x > 0.0f) { lx += x; ++lc; }
        else { rx += x; ++rc; }
      }
    }
    if (lc > 0u && rc > 0u) {
      rep.interpupillary_dist_mm = static_cast<float>((lx / static_cast<double>(lc) - rx / static_cast<double>(rc)) * 1000.0);
    }
  }

  // Measure neck collar continuity against Skin_IntegumentTorso (when present).
  // Min/max reductions over finite distances are associative and commutative (bit-exact 1T == 8T).
  if (torso && !torso->positions.empty()) {
    std::atomic<float> f_ymin_a{1e9f};
    bs::parallel_for_range(0u, rep.face_vertices, [&](size_t beg, size_t end) {
      float loc_min = 1e9f;
      for (size_t i = beg; i < end; ++i) {
        loc_min = std::min(loc_min, face->positions[i * 3u + 1u]);
      }
      float cur = f_ymin_a.load(std::memory_order_relaxed);
      while (loc_min < cur && !f_ymin_a.compare_exchange_weak(cur, loc_min, std::memory_order_relaxed)) {}
    }, 32768u);
    const float f_ymin = f_ymin_a.load(std::memory_order_relaxed);

    const float collar_y_hi = f_ymin + 0.006f;
    std::vector<V3> collar_face_pts;
    collar_face_pts.reserve(256u);
    for (size_t i = 0u; i < rep.face_vertices; ++i) {
      const float fy = face->positions[i * 3u + 1u];
      if (fy <= collar_y_hi) {
        collar_face_pts.push_back({face->positions[i * 3u], fy, face->positions[i * 3u + 2u]});
      }
    }

    const size_t tnv = torso->positions.size() / 3u;
    const float band_lo = f_ymin - 0.035f - 1e-4f;
    const float band_hi = collar_y_hi + 0.035f + 1e-4f;
    std::vector<uint8_t> tor_in_band(tnv, 0u);
    bs::parallel_for_range(0u, tnv, [&](size_t beg, size_t end) {
      for (size_t j = beg; j < end; ++j) {
        const float ty = torso->positions[j * 3u + 1u];
        if (ty >= band_lo && ty <= band_hi) tor_in_band[j] = 1u;
      }
    }, 65536u);
    std::vector<V3> torso_band_pts;
    torso_band_pts.reserve(1024u);
    for (size_t j = 0u; j < tnv; ++j) {
      if (tor_in_band[j]) {
        torso_band_pts.push_back({torso->positions[j * 3u], torso->positions[j * 3u + 1u], torso->positions[j * 3u + 2u]});
      }
    }

    const size_t work_est = collar_face_pts.size() * torso_band_pts.size();
    const size_t collar_min_chunk = (work_est >= 500000u) ? 16u : (collar_face_pts.size() + 1u);
    std::atomic<float> max_gap_a{0.0f};
    bs::parallel_for_range(0u, collar_face_pts.size(), [&](size_t beg, size_t end) {
      float loc_max = 0.0f;
      for (size_t ci = beg; ci < end; ++ci) {
        const V3& pf = collar_face_pts[ci];
        float best_d2 = 1e9f;
        for (const V3& pt : torso_band_pts) {
          if (std::fabs(pt.y - pf.y) > 0.035f) continue;
          const float d2 = dot3(pf - pt, pf - pt);
          if (d2 < best_d2) best_d2 = d2;
        }
        if (best_d2 < 1e8f) loc_max = std::max(loc_max, std::sqrt(best_d2));
      }
      float cur = max_gap_a.load(std::memory_order_relaxed);
      while (loc_max > cur && !max_gap_a.compare_exchange_weak(cur, loc_max, std::memory_order_relaxed)) {}
    }, collar_min_chunk);
    rep.neck_seam_max_gap_mm = max_gap_a.load(std::memory_order_relaxed) * 1000.0f;
  }

  rep.valid = (rep.face_vertices > 5000u && rep.non_finite_verts == 0u &&
               (rep.eye_vertices == 0u || (rep.interpupillary_dist_mm >= 52.0f && rep.interpupillary_dist_mm <= 74.0f)));
  return rep;
}

}  // namespace bs::anatomy
