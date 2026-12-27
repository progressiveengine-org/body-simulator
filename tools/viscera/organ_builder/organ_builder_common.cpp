// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Spatial bone-clearance hashing, ambient occlusion baking, binary serialization helpers,
 * shared quantization/skinning/diaphragm-seating helpers, and abdominopelvic GI clearance.
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

// ================================================================================================
// Spatial Hash for Cortical Bone Clearance & Epicardial Adhesion
// ================================================================================================
int64_t SurfaceGrid::key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
}
void SurfaceGrid::add(const D3& p, const D3& n) {
    const uint32_t id = static_cast<uint32_t>(samples.size());
    samples.push_back({p, norm3(n)});
    bins[key(static_cast<int>(std::floor(p.x / cell)),
             static_cast<int>(std::floor(p.y / cell)),
             static_cast<int>(std::floor(p.z / cell)))].push_back(id);
}
bool SurfaceGrid::nearest(const D3& q, double max_r, D3& out_p, D3& out_n, double& out_d) const {
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    double best = max_r;
    uint32_t bid = UINT32_MAX;
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = bins.find(key(cx + dx, cy + dy, cz + dz));
          if (it == bins.end()) continue;
          for (uint32_t id : it->second) {
            const double d = len3(samples[id].pos - q);
            if (d < best) { best = d; bid = id; }
          }
        }
    if (bid == UINT32_MAX) return false;
    out_p = samples[bid].pos;
    out_n = samples[bid].norm;
    out_d = best;
    return true;
}

SurfaceGrid build_thorax_bone_grid(const bs::anatomy::ProceduralSkeleton& sk) {
  SurfaceGrid g;
  g.cell = 0.008;
  for (const auto& pt : sk.parts) {
    const bool is_thorax_bone =
        pt.name == "Sternum" || pt.name.rfind("CostalCartilage", 0) == 0 ||
        pt.name.rfind("Rib", 0) == 0 || pt.name.rfind("Clavicula_", 0) == 0 ||
        (pt.name.size() >= 2u && (pt.name[0] == 'T' || pt.name[0] == 'L' || pt.name[0] == 'C') &&
         std::isdigit(static_cast<unsigned char>(pt.name[1])));
    if (!is_thorax_bone) continue;
    const size_t nv = pt.positions.size() / 3u;
    const size_t step = (nv > 4000u) ? 2u : 1u;
    for (size_t i = 0; i < nv; i += step) {
      D3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      D3 n = (pt.normals.size() == nv * 3u)
                 ? D3{pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]}
                 : D3{0.0, 0.0, 1.0};
      g.add(p, n);
    }
  }
  return g;
}

/// Pushes any intruding visceral/vessel vertex smoothly clear of thoracic bones.
/// On hollow great vessels, diffuses the clearance shift across mesh neighbors so the ENTIRE cylindrical
/// cross-section glides smoothly clear of vertebrae/ribs with ZERO dented walls or pinched beaded ribbons!
size_t enforce_thoracic_bone_clearance(
    std::vector<D3>& verts,
    const std::vector<std::array<uint32_t, 3>>& tris,
    const SurfaceGrid& bone_grid,
    const D3& mediastinum_ctr,
    double min_clr_m,
    bool use_surface_normal_only) {
  const size_t nv = verts.size();
  size_t pushed = 0u;
  if (use_surface_normal_only && !tris.empty()) {
    std::vector<std::vector<uint32_t>> adj(nv);
    for (const auto& t : tris) {
      for (int k = 0; k < 3; ++k) {
        const uint32_t a = t[k], b = t[(k + 1) % 3];
        adj[a].push_back(b); adj[b].push_back(a);
      }
    }
    for (int outer = 0; outer < 3; ++outer) {
      std::vector<D3> shift(nv, {0.0, 0.0, 0.0});
      size_t hits = 0u;
      for (size_t i = 0; i < nv; ++i) {
        D3 bp{}, bn{};
        double bd = 0.0;
        if (bone_grid.nearest(verts[i], 0.022, bp, bn, bd) && bd < 0.014) {
          const double sd_n = dot3(verts[i] - bp, bn);
          if (sd_n < min_clr_m) {
            shift[i] = bn * std::min(0.014, min_clr_m - sd_n);
            ++hits;
          }
        }
      }
      if (hits == 0u) break;
      pushed += hits;
      // Diffuse clearance shift across vessel tube ring so front & back walls glide together intact!
      std::vector<D3> tmp(nv);
      for (int pass = 0; pass < 8; ++pass) {
        for (size_t i = 0; i < nv; ++i) {
          D3 best = shift[i];
          double bl = len3(best);
          D3 sum = best * 2.0;
          double wt = 2.0;
          for (uint32_t nb : adj[i]) {
            sum = sum + shift[nb]; wt += 1.0;
            if (len3(shift[nb]) > bl) { bl = len3(shift[nb]); best = shift[nb]; }
          }
          const D3 avg = sum * (1.0 / wt);
          tmp[i] = (len3(best) > len3(avg)) ? (avg * 0.60 + best * 0.40) : avg;
        }
        shift.swap(tmp);
      }
      for (size_t i = 0; i < nv; ++i) verts[i] = verts[i] + shift[i];
    }
    return pushed;
  }
  for (auto& v : verts) {
    D3 bp{}, bn{};
    double bd = 0.0;
    if (bone_grid.nearest(v, min_clr_m + 0.009, bp, bn, bd)) {
      const D3 to_med = norm3(mediastinum_ctr - bp);
      const double signed_inward = dot3(v - bp, to_med);
      if (signed_inward < min_clr_m) {
        v = v + to_med * std::min(0.014, min_clr_m - signed_inward);
        ++pushed;
      }
    }
  }
  return pushed;
}

std::vector<uint8_t> bake_organ_ao(const TriMesh& m, const std::vector<D3>& nrm) {
  const size_t nv = m.verts.size();
  std::vector<uint8_t> ao(nv, 215u);
  if (nv < 4u) return ao;
  SurfaceGrid g;
  g.cell = 0.010;
  for (size_t i = 0; i < nv; ++i) g.add(m.verts[i], nrm[i]);

  for (size_t i = 0; i < nv; ++i) {
    const D3& p = m.verts[i];
    const D3& n = nrm[i];
    const int cx = static_cast<int>(std::floor(p.x / g.cell));
    const int cy = static_cast<int>(std::floor(p.y / g.cell));
    const int cz = static_cast<int>(std::floor(p.z / g.cell));
    double occ = 0.0;
    int hits = 0;
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
          auto it = g.bins.find(SurfaceGrid::key(cx + dx, cy + dy, cz + dz));
          if (it == g.bins.end()) continue;
          const auto& bin = it->second;
          const size_t stride = std::max<size_t>(1u, bin.size() / 16u);
          for (size_t k = 0; k < bin.size(); k += stride) {
            const uint32_t j = bin[k];
            if (j == i) continue;
            const D3 diff = m.verts[j] - p;
            const double d = len3(diff);
            if (d < 0.0012 || d > 0.018) continue;
            const double cos_t = dot3(diff, n) / d;
            if (cos_t > 0.18) {
              occ += cos_t * (1.0 - d / 0.018);
              ++hits;
            }
          }
        }
    const double val = std::clamp(1.0 - std::min(0.52, occ * 0.085), 0.42, 1.0);
    ao[i] = static_cast<uint8_t>(std::lround(val * 255.0));
  }
  return ao;
}

void write_str(std::ofstream& out, const std::string& s) {
  const uint16_t len = static_cast<uint16_t>(std::min<size_t>(65535u, s.size()));
  write_pod(out, len);
  if (len > 0u) out.write(s.data(), len);
}

void quantize_vec3(const std::vector<D3>& base, const std::vector<D3>& tgt, bool is_delta,
                   float& out_scale, std::vector<int16_t>& out_q) {
  double mx = 1e-6;
  for (size_t i = 0; i < base.size(); ++i) {
    const D3 d = is_delta ? tgt[i] : (tgt[i] - base[i]);
    mx = std::max({mx, std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)});
  }
  out_scale = static_cast<float>(mx / 32760.0);
  const double inv_s = 1.0 / std::max(1e-9, static_cast<double>(out_scale));
  out_q.resize(base.size() * 3u);
  for (size_t i = 0; i < base.size(); ++i) {
    const D3 d = is_delta ? tgt[i] : (tgt[i] - base[i]);
    out_q[i * 3u + 0u] = static_cast<int16_t>(std::clamp(std::llround(d.x * inv_s), -32767LL, 32767LL));
    out_q[i * 3u + 1u] = static_cast<int16_t>(std::clamp(std::llround(d.y * inv_s), -32767LL, 32767LL));
    out_q[i * 3u + 2u] = static_cast<int16_t>(std::clamp(std::llround(d.z * inv_s), -32767LL, 32767LL));
  }
}

std::unordered_map<std::string, std::vector<D3>> collect_os_bones(const bs::anatomy::ProceduralSkeleton& sk) {
  std::unordered_map<std::string, std::vector<D3>> out;
  for (const auto& pt : sk.parts) {
    const size_t nv = pt.positions.size() / 3u;
    auto& dst = out[pt.name];
    dst.reserve(nv);
    for (size_t i = 0; i < nv; ++i) {
      dst.push_back({pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]});
    }
  }
  return out;
}

double bone_y_impl(const std::unordered_map<std::string, std::vector<D3>>& os_f23,
                   const std::string& nm, double fallback) {
  auto it = os_f23.find(nm);
  if (it == os_f23.end() || it->second.empty()) return fallback;
  double s = 0.0;
  for (const auto& p : it->second) s += p.y;
  return s / static_cast<double>(it->second.size());
}

std::vector<std::string> get_fma_fjs_impl(
    const std::unordered_map<std::string, std::vector<std::string>>& fma_to_els,
    const std::filesystem::path& obj_dir,
    const std::string& fma,
    const std::unordered_set<std::string>& excl) {
  std::vector<std::string> res;
  std::unordered_set<std::string> seen;
  auto it = fma_to_els.find(fma);
  if (it == fma_to_els.end()) return res;
  for (const auto& fj : it->second) {
    if (excl.count(fj) || !seen.insert(fj).second) continue;
    if (std::filesystem::exists(obj_dir / (fj + ".obj"))) res.push_back(fj);
  }
  std::sort(res.begin(), res.end());
  return res;
}

void assign_spine_skin_impl(const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s,
                            double y_l3, double y_t11, double y_t1, double y_c5) {
  const size_t nv = pf.size();
  s.joint_id.resize(nv);
  s.joint_id_b.resize(nv);
  s.joint_w_a.resize(nv);
  constexpr uint8_t jLumbar = static_cast<uint8_t>(bs::anatomy::RigJointId::Lumbar);
  constexpr uint8_t jThorax = static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax);
  constexpr uint8_t jCerv   = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);
  for (size_t i = 0; i < nv; ++i) {
    const double y = pf[i].y;
    uint8_t ja = jThorax, jb = jThorax;
    double wa = 1.0;
    if (y <= y_l3) {
      ja = jLumbar; jb = jLumbar; wa = 1.0;
    } else if (y < y_t11) {
      const double t = std::clamp((y - y_l3) / std::max(0.02, y_t11 - y_l3), 0.0, 1.0);
      ja = jLumbar; jb = jThorax; wa = 1.0 - t;
    } else if (y < y_t1) {
      ja = jThorax; jb = jThorax; wa = 1.0;
    } else if (y < y_c5) {
      const double t = std::clamp((y - y_t1) / std::max(0.02, y_c5 - y_t1), 0.0, 1.0);
      ja = jThorax; jb = jCerv; wa = 1.0 - t;
    } else {
      ja = jCerv; jb = jCerv; wa = 1.0;
    }
    s.joint_id[i] = ja;
    s.joint_id_b[i] = jb;
    s.joint_w_a[i] = static_cast<uint8_t>(std::clamp(std::lround(wa * 255.0), 0L, 255L));
  }
}

void assign_abdominopelvic_skin_impl(const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s,
                                     double y_l5_f23, double y_l3, double y_t11,
                                     double y_t1, double y_c5) {
  const size_t nv = pf.size();
  s.joint_id.resize(nv); s.joint_id_b.resize(nv); s.joint_w_a.resize(nv);
  constexpr uint8_t jPelv   = static_cast<uint8_t>(bs::anatomy::RigJointId::PelvisRoot);
  constexpr uint8_t jLumbar = static_cast<uint8_t>(bs::anatomy::RigJointId::Lumbar);
  constexpr uint8_t jThorax = static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax);
  constexpr uint8_t jCerv   = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);
  for (size_t i = 0; i < nv; ++i) {
    const double y = pf[i].y;
    uint8_t ja = jLumbar, jb = jLumbar;
    double wa = 1.0;
    if (y <= y_l5_f23) {
      ja = jPelv; jb = jPelv; wa = 1.0;
    } else if (y < y_l3) {
      const double t = std::clamp((y - y_l5_f23) / std::max(0.02, y_l3 - y_l5_f23), 0.0, 1.0);
      ja = jPelv; jb = jLumbar; wa = 1.0 - t;
    } else if (y < y_t11) {
      const double t = std::clamp((y - y_l3) / std::max(0.02, y_t11 - y_l3), 0.0, 1.0);
      ja = jLumbar; jb = jThorax; wa = 1.0 - t;
    } else if (y < y_t1) {
      ja = jThorax; jb = jThorax; wa = 1.0;
    } else if (y < y_c5) {
      const double t = std::clamp((y - y_t1) / std::max(0.02, y_c5 - y_t1), 0.0, 1.0);
      ja = jThorax; jb = jCerv; wa = 1.0 - t;
    } else {
      ja = jCerv; jb = jCerv; wa = 1.0;
    }
    s.joint_id[i] = ja; s.joint_id_b[i] = jb;
    s.joint_w_a[i] = static_cast<uint8_t>(std::clamp(std::lround(wa * 255.0), 0L, 255L));
  }
}

void DiaphUndersideField::build(const std::vector<D3>& dpts) {
    if (dpts.empty()) return;
    double cz = 0.0;
    for (const auto& p : dpts) cz += p.z;
    cz /= static_cast<double>(dpts.size());
    z_mn = cz - 0.155; z_mx = cz + 0.155;
    // Track the UPPER dome vault (`std::max`) minus 4.5 mm diaphragm muscle thickness -- NEVER `std::min`,
    // which catches the low descending costal curtain wrapping around the outside of Liver & Spleen!
    hm.assign(kN, std::vector<double>(kN, -1e9));
    for (const auto& p : dpts) {
      const int ix = std::clamp(static_cast<int>(std::floor((p.x - x_mn) / (x_mx - x_mn) * (kN - 1))), 0, kN - 1);
      const int iz = std::clamp(static_cast<int>(std::floor((p.z - z_mn) / (z_mx - z_mn) * (kN - 1))), 0, kN - 1);
      hm[ix][iz] = std::max(hm[ix][iz], p.y - 0.0045);
    }
    // Fill empty perimeter cells from nearest valid cells
    for (int pass = 0; pass < 14; ++pass) {
      auto nxt = hm;
      for (int ix = 0; ix < kN; ++ix)
        for (int iz = 0; iz < kN; ++iz) {
          if (hm[ix][iz] > -100.0) continue;
          double s = 0.0; int c = 0;
          for (int ox = -1; ox <= 1; ++ox)
            for (int oz = -1; oz <= 1; ++oz) {
              const int x2 = ix + ox, z2 = iz + oz;
              if (x2 >= 0 && x2 < kN && z2 >= 0 && z2 < kN && hm[x2][z2] > -100.0) { s += hm[x2][z2]; ++c; }
            }
          if (c > 0) nxt[ix][iz] = s / static_cast<double>(c);
        }
      hm.swap(nxt);
    }
    for (int pass = 0; pass < 4; ++pass) {
      auto nxt = hm;
      for (int ix = 1; ix < kN - 1; ++ix)
        for (int iz = 1; iz < kN - 1; ++iz)
          nxt[ix][iz] = (hm[ix][iz] * 4.0 + hm[ix-1][iz] + hm[ix+1][iz] + hm[ix][iz-1] + hm[ix][iz+1]) / 8.0;
      hm.swap(nxt);
    }
    valid = true;
}
double DiaphUndersideField::eval(double x, double z) const {
    if (!valid) return 10.0;
    const double fx = std::clamp((x - x_mn) / (x_mx - x_mn), 0.0, 1.0) * (kN - 1);
    const double fz = std::clamp((z - z_mn) / (z_mx - z_mn), 0.0, 1.0) * (kN - 1);
    const int x0 = std::min(kN - 2, static_cast<int>(std::floor(fx)));
    const int z0 = std::min(kN - 2, static_cast<int>(std::floor(fz)));
    const double tx = fx - x0, tz = fz - z0;
    const double a = hm[x0][z0] * (1.0 - tx) + hm[x0 + 1][z0] * tx;
    const double b = hm[x0][z0 + 1] * (1.0 - tx) + hm[x0 + 1][z0 + 1] * tx;
    return a * (1.0 - tz) + b * tz;
  }

void seat_below_diaphragm(std::vector<D3>& pts, const std::vector<std::array<uint32_t, 3>>& tris,
                          const DiaphUndersideField& duf, double margin_m) {
  if (!duf.valid || pts.empty()) return;
  const size_t nv = pts.size();
  std::vector<double> dy(nv, 0.0);
  size_t hits = 0u;
  for (size_t i = 0; i < nv; ++i) {
    const double y_lim = duf.eval(pts[i].x, pts[i].z) - margin_m;
    if (pts[i].y > y_lim) {
      dy[i] = y_lim - pts[i].y;
      ++hits;
    }
  }
  if (hits == 0u) return;
  // Smoothly diffuse downward sub-diaphragmatic dome contour across neighbors so liver/spleen stay glossy & convex!
  std::vector<std::vector<uint32_t>> adj(nv);
  for (const auto& t : tris) {
    if (t[0] < nv && t[1] < nv && t[2] < nv) {
      adj[t[0]].push_back(t[1]); adj[t[1]].push_back(t[0]);
      adj[t[1]].push_back(t[2]); adj[t[2]].push_back(t[1]);
      adj[t[2]].push_back(t[0]); adj[t[0]].push_back(t[2]);
    }
  }
  std::vector<double> tmp(nv);
  for (int sm = 0; sm < 6; ++sm) {
    for (size_t i = 0; i < nv; ++i) {
      double acc = dy[i] * 2.0, wt = 2.0;
      for (uint32_t nb : adj[i]) { acc += dy[nb]; wt += 1.0; }
      const double avg = acc / wt;
      tmp[i] = std::min(dy[i], avg);  // Keep full needed downward clearance while feathering smoothly outward!
    }
    dy.swap(tmp);
  }
  for (size_t i = 0; i < nv; ++i) pts[i].y += dy[i];
}

void GiBoneGrid::build(const bs::anatomy::ProceduralSkeleton& sk) {
    samples.clear(); bins.clear();
    D3 sac_c{}, pub_c{}; size_t ns = 0u, np = 0u;
    for (const auto& pt : sk.parts) {
      const bool is_spine =
          (pt.name.size() >= 2u && (pt.name[0] == 'T' || pt.name[0] == 'L' || pt.name[0] == 'C') &&
           std::isdigit(static_cast<unsigned char>(pt.name[1]))) ||
          pt.name == "Sacrum" || pt.name == "CoccyxCo1ToCo4";
      const bool is_cage_pelv =
          pt.name == "Sternum" || pt.name.rfind("CostalCartilage", 0) == 0 ||
          pt.name.rfind("Rib", 0) == 0 || pt.name.rfind("Clavicula_", 0) == 0 ||
          pt.name == "Pelvis_L" || pt.name == "Pelvis_R" || pt.name == "PubicSymphysisFibrocartilage";
      if (!is_spine && !is_cage_pelv) continue;
      const size_t nv_p = pt.positions.size() / 3u;
      const size_t step = (nv_p > 5000u) ? 2u : 1u;
      for (size_t i = 0; i < nv_p; i += step) {
        const D3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        const D3 n = (pt.normals.size() == nv_p * 3u)
                         ? norm3(D3{pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                         : D3{0.0, 0.0, 1.0};
        const uint32_t id = static_cast<uint32_t>(samples.size());
        samples.push_back({p, n, static_cast<uint8_t>(is_spine ? 1u : 0u)});
        bins[SurfaceGrid::key(static_cast<int>(std::floor(p.x / cell)),
                              static_cast<int>(std::floor(p.y / cell)),
                              static_cast<int>(std::floor(p.z / cell)))].push_back(id);
        if (pt.name == "Sacrum") { sac_c = sac_c + p; ++ns; }
        else if (pt.name == "PubicSymphysisFibrocartilage") { pub_c = pub_c + p; ++np; }
      }
    }
    if (ns > 0u && np > 0u) pelv_ctr = (sac_c * (1.0 / static_cast<double>(ns)) + pub_c * (1.0 / static_cast<double>(np))) * 0.5;
}
bool GiBoneGrid::nearest(const D3& q, double max_r, Sample& out_s, double& out_d) const {
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    double best = max_r;
    uint32_t bid = UINT32_MAX;
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = bins.find(SurfaceGrid::key(cx + dx, cy + dy, cz + dz));
          if (it == bins.end()) continue;
          for (uint32_t id : it->second) {
            const double d = len3(samples[id].pos - q);
            if (d < best) { best = d; bid = id; }
          }
        }
    if (bid == UINT32_MAX) return false;
    out_s = samples[bid]; out_d = best;
    return true;
}

D3 eval_gi_tps_impl(const D3& v, const Tps3D& t_upper, const Tps3D& t_lower, const GiTpsData& gi) {
  const bool has_gi_tps = gi.has_gi_tps;
  const double y_l1_bp = gi.y_l1_bp;
  const double y_l3_bp = gi.y_l3_bp;
  if (!has_gi_tps) return t_upper.eval(v);
  const double u = std::clamp((y_l1_bp - v.y) / std::max(0.03, y_l1_bp - y_l3_bp), 0.0, 1.0);
  const double w = u * u * (3.0 - 2.0 * u);
  if (w <= 1e-6) return t_upper.eval(v);
  if (w >= 1.0 - 1e-6) return t_lower.eval(v);
  return t_upper.eval(v) * (1.0 - w) + t_lower.eval(v) * w;
}

size_t enforce_gi_bone_clearance(std::vector<D3>& pts,
                                 const std::vector<std::array<uint32_t, 3>>& tris,
                                 const GiBoneGrid& gb, const D3& abd_c,
                                 double clr_m, bool is_tube) {
  const size_t nv = pts.size();
  if (nv == 0u || gb.samples.empty()) return 0u;
  std::vector<std::vector<uint32_t>> adj;
  if (!tris.empty()) {
    adj.resize(nv);
    for (const auto& t : tris) {
      if (t[0] < nv && t[1] < nv && t[2] < nv) {
        adj[t[0]].push_back(t[1]); adj[t[1]].push_back(t[0]);
        adj[t[1]].push_back(t[2]); adj[t[2]].push_back(t[1]);
        adj[t[2]].push_back(t[0]); adj[t[0]].push_back(t[2]);
      }
    }
  }
  size_t pushed = 0u;
  const std::vector<D3> orig = pts;
  for (int pass = 0; pass < 10; ++pass) {
    size_t hits = 0u;
    for (size_t i = 0; i < nv; ++i) {
      GiBoneGrid::Sample bs{}; double bd = 0.0;
      if (gb.nearest(pts[i], 0.024, bs, bd) && bd < 0.016) {
        const double t_pelv = std::clamp((abd_c.y - bs.pos.y) / std::max(0.08, abd_c.y - gb.pelv_ctr.y), 0.0, 1.0);
        const double cav_z = abd_c.z * (1.0 - t_pelv) + gb.pelv_ctr.z * t_pelv;
        const D3 cav_tgt{0.0, bs.pos.y, cav_z};
        const D3 pdir = (bs.is_axial || is_tube) ? bs.norm : norm3(cav_tgt - bs.pos);
        const double sd = dot3(pts[i] - bs.pos, pdir);
        if (sd < clr_m) {
          pts[i] = pts[i] + pdir * std::min(0.015, clr_m - sd);
          ++hits;
        }
      }
    }
    pushed += hits;
    if (hits == 0u) break;
  }
  if (pushed > 0u && !adj.empty()) {
    std::vector<D3> disp(nv), tmp(nv);
    for (size_t i = 0; i < nv; ++i) disp[i] = pts[i] - orig[i];
    for (int sm = 0; sm < 5; ++sm) {
      for (size_t i = 0; i < nv; ++i) {
        D3 acc = disp[i] * 2.0; double wt = 2.0;
        for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0; }
        const D3 avg = acc * (1.0 / wt);
        tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.80 + avg * 0.20) : avg;
      }
      disp.swap(tmp);
    }
    for (size_t i = 0; i < nv; ++i) pts[i] = orig[i] + disp[i];
    for (int pass = 0; pass < 8; ++pass) {
      size_t hits = 0u;
      for (size_t i = 0; i < nv; ++i) {
        GiBoneGrid::Sample bs{}; double bd = 0.0;
        if (gb.nearest(pts[i], 0.024, bs, bd) && bd < 0.016) {
          const double t_pelv = std::clamp((abd_c.y - bs.pos.y) / std::max(0.08, abd_c.y - gb.pelv_ctr.y), 0.0, 1.0);
          const double cav_z = abd_c.z * (1.0 - t_pelv) + gb.pelv_ctr.z * t_pelv;
          const D3 cav_tgt{0.0, bs.pos.y, cav_z};
          const D3 pdir = (bs.is_axial || is_tube) ? bs.norm : norm3(cav_tgt - bs.pos);
          const double sd = dot3(pts[i] - bs.pos, pdir);
          if (sd < clr_m) {
            pts[i] = pts[i] + pdir * std::min(0.014, clr_m - sd);
            ++hits;
          }
        }
      }
      if (hits == 0u) break;
    }
  }
  return pushed;
}

}  // namespace bs::organ_builder_detail
