// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Global cross-muscle intermuscular contact ambient occlusion bake
 * (`bs_myology_builder`).
 */

#include "myology_builder_common.h"

namespace bs::myology_builder_detail {

/// Bakes global cross-muscle contact AO so intermuscular clefts read as
/// sculpted anatomical furrows instead of flat mesh boundaries.
void Builder::bake_cross_muscle_ao() {
  // 5B. Global Cross-Muscle Intermuscular Contact Ambient Occlusion Pass (sculpted anatomical furrows!)
  // Darkens deep intermuscular clefts (deltopectoral sulcus, bicipital groove, linea semilunaris,
  // thigh/calf septa, dorsal grooves) while keeping proud convex muscle bellies crisp & bright!
  {
    struct MusSample { float x, y, z, nx, ny, nz; uint16_t sidx; };
    std::vector<MusSample> ms;
    ms.reserve(360000u);
    constexpr double kCell = 0.014;
    auto ckey = [](int ix, int iy, int iz) -> int64_t {
      return (static_cast<int64_t>(ix) * 73856093LL) ^
             (static_cast<int64_t>(iy) * 19349663LL) ^
             (static_cast<int64_t>(iz) * 83492791LL);
    };
    std::unordered_map<int64_t, std::vector<uint32_t>> mgrid;
    mgrid.reserve(65536u);
    std::vector<std::vector<D3>> all_nrms(built.size());
    for (size_t si = 0; si < built.size(); ++si) {
      const auto& s = built[si];
      const size_t nv_s = s.pos_f.size() / 3u;
      std::vector<D3> pts_s(nv_s);
      for (size_t i = 0; i < nv_s; ++i) {
        pts_s[i] = {s.pos_f[i * 3u], s.pos_f[i * 3u + 1u], s.pos_f[i * 3u + 2u]};
      }
      std::vector<std::array<uint32_t, 3>> tris_s(s.indices.size() / 3u);
      for (size_t t = 0; t < tris_s.size(); ++t) {
        tris_s[t] = {s.indices[t * 3u], s.indices[t * 3u + 1u], s.indices[t * 3u + 2u]};
      }
      all_nrms[si] = compute_vertex_normals(pts_s, tris_s);
      const size_t stride = (nv_s > 2500u) ? 2u : 1u;
      for (size_t i = 0; i < nv_s; i += stride) {
        const uint32_t sid = static_cast<uint32_t>(ms.size());
        ms.push_back({s.pos_f[i * 3u], s.pos_f[i * 3u + 1u], s.pos_f[i * 3u + 2u],
                      static_cast<float>(all_nrms[si][i].x), static_cast<float>(all_nrms[si][i].y),
                      static_cast<float>(all_nrms[si][i].z), static_cast<uint16_t>(si)});
        mgrid[ckey(static_cast<int>(std::floor(s.pos_f[i * 3u] / kCell)),
                   static_cast<int>(std::floor(s.pos_f[i * 3u + 1u] / kCell)),
                   static_cast<int>(std::floor(s.pos_f[i * 3u + 2u] / kCell)))].push_back(sid);
      }
    }
    size_t cleft_verts = 0u;
    for (size_t si = 0; si < built.size(); ++si) {
      auto& s = built[si];
      const size_t nv_s = s.pos_f.size() / 3u;
      std::vector<float> ao_f(nv_s);
      for (size_t i = 0; i < nv_s; ++i) {
        const double px = s.pos_f[i * 3u], py = s.pos_f[i * 3u + 1u], pz = s.pos_f[i * 3u + 2u];
        const D3 n = all_nrms[si][i];
        const int cx = static_cast<int>(std::floor(px / kCell));
        const int cy = static_cast<int>(std::floor(py / kCell));
        const int cz = static_cast<int>(std::floor(pz / kCell));
        double occ_other = 0.0;
        double occ_self = 0.0;
        for (int dx = -1; dx <= 1; ++dx)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz) {
              auto it = mgrid.find(ckey(cx + dx, cy + dy, cz + dz));
              if (it == mgrid.end()) continue;
              const auto& bin = it->second;
              const size_t step = std::max<size_t>(1u, bin.size() / 24u);
              for (size_t k = 0; k < bin.size(); k += step) {
                const auto& o = ms[bin[k]];
                const double vx = static_cast<double>(o.x) - px;
                const double vy = static_cast<double>(o.y) - py;
                const double vz = static_cast<double>(o.z) - pz;
                const double d2 = vx * vx + vy * vy + vz * vz;
                if (d2 < 1.5e-6 || d2 > 0.022 * 0.022) continue;
                const double d = std::sqrt(d2);
                const double cos_t = (vx * n.x + vy * n.y + vz * n.z) / d;
                const double fall = 1.0 - d / 0.022;
                if (o.sidx != static_cast<uint16_t>(si)) {
                  // Neighboring muscle wall in cleft or tucked directly overhead!
                  if (cos_t > -0.10) {
                    const double w = std::clamp((cos_t + 0.10) / 1.10, 0.0, 1.0) * fall * fall;
                    occ_other += w;
                  }
                } else if (cos_t > 0.22) {
                  occ_self += (cos_t - 0.22) * fall;
                }
              }
            }
        const double cleft_dark = std::clamp(1.0 - std::min(0.68, occ_other * 0.145) - std::min(0.24, occ_self * 0.065), 0.26, 1.0);
        if (cleft_dark < 0.72) ++cleft_verts;
        const double base_ao = static_cast<double>(s.ao[i]) / 255.0;
        // Expand dynamic range cleanly: convex peaks shine at 0.96-1.00, intermuscular clefts sink to 0.28-0.46!
        ao_f[i] = static_cast<float>(std::clamp(base_ao * cleft_dark * 1.06, 0.24, 1.0));
      }
      // 1-pass topological Laplacian AO smoothing so clefts shade like velvety airbrushed anatomy!
      std::vector<std::vector<uint32_t>> aadj(nv_s);
      for (size_t t = 0; t + 2u < s.indices.size(); t += 3u) {
        const uint32_t a = s.indices[t], b = s.indices[t + 1u], c = s.indices[t + 2u];
        if (a < nv_s && b < nv_s && c < nv_s) {
          aadj[a].push_back(b); aadj[a].push_back(c);
          aadj[b].push_back(a); aadj[b].push_back(c);
          aadj[c].push_back(a); aadj[c].push_back(b);
        }
      }
      std::vector<float> ao_sm = ao_f;
      for (size_t i = 0; i < nv_s; ++i) {
        if (aadj[i].empty()) continue;
        float sum = ao_f[i] * 2.0f;
        for (uint32_t nb : aadj[i]) sum += ao_f[nb];
        ao_sm[i] = sum / static_cast<float>(aadj[i].size() + 2u);
        s.ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao_sm[i] * 255.0f), 58L, 255L));
      }
    }
    std::printf("[myology_builder] Baked global cross-muscle contact AO: %zu sculpted intermuscular cleft vertices\n",
                cleft_verts);
  }
}

}  // namespace bs::myology_builder_detail
