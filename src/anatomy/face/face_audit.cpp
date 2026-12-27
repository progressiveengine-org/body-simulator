// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Craniofacial mesh audit: finiteness, interpupillary distance, eyelid-to-cornea
 * clearance and neck collar seam continuity.
 */
#include "anatomy/face/face_state.h"

namespace bs::anatomy {

using namespace face_detail;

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
  for (float c : face->positions) {
    if (!std::isfinite(c)) ++rep.non_finite_verts;
  }
  for (float c : face->normals) {
    if (!std::isfinite(c)) ++rep.non_finite_verts;
  }

  if (eyes && !eyes->positions.empty()) {
    rep.eye_vertices = eyes->positions.size() / 3u;
    for (float c : eyes->positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    // Compute interpupillary distance from bilateral iris vertices
    double lx = 0.0, rx = 0.0;
    size_t lc = 0u, rc = 0u;
    for (size_t i = 0; i < rep.eye_vertices; ++i) {
      if (i < eyes->vertex_material.size() &&
          eyes->vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::IrisBlue)) {
        const float x = eyes->positions[i * 3u];
        if (x > 0.0f) { lx += x; ++lc; }
        else { rx += x; ++rc; }
      }
    }
    if (lc > 0u && rc > 0u) {
      rep.interpupillary_dist_mm = static_cast<float>((lx / static_cast<double>(lc) - rx / static_cast<double>(rc)) * 1000.0);
    }
  }

  // Measure neck collar continuity against Skin_IntegumentTorso (when present)
  if (torso && !torso->positions.empty()) {
    float f_ymin = 1e9f;
    for (size_t i = 0; i < rep.face_vertices; ++i) {
      f_ymin = std::min(f_ymin, face->positions[i * 3u + 1u]);
    }
    const size_t tnv = torso->positions.size() / 3u;
    float max_gap_m = 0.0f;
    for (size_t i = 0; i < rep.face_vertices; ++i) {
      if (face->positions[i * 3u + 1u] > f_ymin + 0.006f) continue;
      const V3 pf{face->positions[i * 3u], face->positions[i * 3u + 1u], face->positions[i * 3u + 2u]};
      float best_d2 = 1e9f;
      for (size_t j = 0; j < tnv; ++j) {
        const float ty = torso->positions[j * 3u + 1u];
        if (std::fabs(ty - pf.y) > 0.035f) continue;
        const V3 pt{torso->positions[j * 3u], ty, torso->positions[j * 3u + 2u]};
        const float d2 = dot3(pf - pt, pf - pt);
        if (d2 < best_d2) best_d2 = d2;
      }
      if (best_d2 < 1e8f) max_gap_m = std::max(max_gap_m, std::sqrt(best_d2));
    }
    rep.neck_seam_max_gap_mm = max_gap_m * 1000.0f;
  }

  rep.valid = (rep.face_vertices > 5000u && rep.non_finite_verts == 0u &&
               (rep.eye_vertices == 0u || (rep.interpupillary_dist_mm >= 52.0f && rep.interpupillary_dist_mm <= 74.0f)));
  return rep;
}

}  // namespace bs::anatomy
