// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 6: Cerebrum, Deep Brain & Ventricles, Cerebellum, Brainstem, Circle of Willis, Meninges & Spinal Cord.
 */
#include "anatomy/visceral_organ_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <vector>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/viscera/viscera_common.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace viscera_detail;

// ================================================================================================
// Phase 4 Wave 6: Central Nervous System (Brain, Ventricles, Deep Nuclei, Cerebellum w/ Arbor
//                 Vitae, Brainstem, Circle of Willis, Tentorium, & Live C1-L2 Spinal Cord)
// ================================================================================================

namespace {

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : std::clamp((x - e0) / d, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

struct PreparedCnsSubmesh {
  std::vector<V3> pts, nrm;
  std::vector<uint32_t> tris;
  std::vector<uint8_t> mat, ao, ja, jb;
  std::vector<float> wa;
  int dst_group = -1;  // 0=cerebrum, 1=deep, 2=cbl_bstm, 3=vessels, 4=dura, 5=spinal
  bool active = false;
};

/// Computes deterministic area-weighted smooth vertex normals (1T vs 8T bit-for-bit identical!).
std::vector<V3> compute_smooth_normals_cns(const std::vector<V3>& pts, const std::vector<uint32_t>& tris) {
  const size_t nv = pts.size(), nt = tris.size() / 3u;
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  if (nv < 3u || nt == 0u) return nrm;
  if (nt >= 1200u) {
    std::vector<V3> fcr(nt);
    bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) {
        const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
        if (a < nv && bb < nv && c < nv) fcr[t] = cross3(pts[bb] - pts[a], pts[c] - pts[a]);
      }
    }, 128u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || bb >= nv || c >= nv) continue;
      nrm[a] = nrm[a] + fcr[t]; nrm[bb] = nrm[bb] + fcr[t]; nrm[c] = nrm[c] + fcr[t];
    }
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) nrm[i] = norm3(nrm[i]);
    }, 256u);
  } else {
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || bb >= nv || c >= nv) continue;
      const V3 cr = cross3(pts[bb] - pts[a], pts[c] - pts[a]);
      nrm[a] = nrm[a] + cr; nrm[bb] = nrm[bb] + cr; nrm[c] = nrm[c] + cr;
    }
    for (size_t i = 0u; i < nv; ++i) nrm[i] = norm3(nrm[i]);
  }
  return nrm;
}

void append_prepared_cns(MeshAccum& dst, const PreparedCnsSubmesh& sub) {
  const size_t nv = sub.pts.size();
  if (nv < 3u || sub.tris.size() < 3u) return;
  auto& m = dst.mesh;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.reserve(m.positions.size() + nv * 3u);
  m.normals.reserve(m.normals.size() + nv * 3u);
  m.vertex_ao.reserve(m.vertex_ao.size() + nv);
  m.vertex_material.reserve(m.vertex_material.size() + nv);
  m.vertex_joint_id.reserve(m.vertex_joint_id.size() + nv);
  m.vertex_joint_id_b.reserve(m.vertex_joint_id_b.size() + nv);
  m.vertex_joint_w_a.reserve(m.vertex_joint_w_a.size() + nv);
  for (size_t i = 0u; i < nv; ++i) {
    const V3& p = sub.pts[i];
    const V3& n = (i < sub.nrm.size()) ? sub.nrm[i] : V3{0.0f, 1.0f, 0.0f};
    m.positions.insert(m.positions.end(), {p.x, p.y, p.z});
    m.normals.insert(m.normals.end(), {n.x, n.y, n.z});
    m.vertex_ao.push_back((i < sub.ao.size()) ? sub.ao[i] : 220u);
    m.vertex_material.push_back((i < sub.mat.size()) ? sub.mat[i] : static_cast<uint8_t>(m.material));
    m.vertex_joint_id.push_back((i < sub.ja.size()) ? sub.ja[i] : static_cast<uint8_t>(RigJointId::Cranium));
    m.vertex_joint_id_b.push_back((i < sub.jb.size()) ? sub.jb[i] : static_cast<uint8_t>(RigJointId::Cervical));
    m.vertex_joint_w_a.push_back((i < sub.wa.size()) ? sub.wa[i] : 1.0f);
  }
  m.indices.reserve(m.indices.size() + sub.tris.size());
  for (size_t i = 0u; i + 2u < sub.tris.size(); i += 3u) {
    const uint32_t a = sub.tris[i], b = sub.tris[i + 1u], c = sub.tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
    m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
  }
}

/// Applies age-dependent mild cortical sulcal widening (age >= 70y; strictly 0.0 impact for age <= 70y!).
void apply_senile_cortical_sulcal_widening(
    std::vector<V3>& pts,
    std::vector<uint8_t>& ao,
    const std::vector<uint32_t>& tris,
    float senile_sulcus_w,
    float h_scale) {
  const size_t nv = pts.size();
  if (senile_sulcus_w <= 1e-5f || nv < 24u || tris.size() < 9u) return;

  const std::vector<V3> nrm = compute_smooth_normals_cns(pts, tris);
  std::vector<uint32_t> deg(nv, 0u);
  for (size_t t = 0u; t + 2u < tris.size(); t += 3u) {
    const uint32_t a = tris[t], b = tris[t + 1u], c = tris[t + 2u];
    if (a < nv && b < nv && c < nv) { deg[a] += 2u; deg[b] += 2u; deg[c] += 2u; }
  }
  std::vector<uint32_t> off(nv + 1u, 0u);
  for (size_t i = 0u; i < nv; ++i) off[i + 1u] = off[i] + deg[i];
  std::vector<uint32_t> adj(off[nv]);
  std::vector<uint32_t> cur = off;
  for (size_t t = 0u; t + 2u < tris.size(); t += 3u) {
    const uint32_t a = tris[t], b = tris[t + 1u], c = tris[t + 2u];
    if (a < nv && b < nv && c < nv) {
      adj[cur[a]++] = b; adj[cur[a]++] = c;
      adj[cur[b]++] = a; adj[cur[b]++] = c;
      adj[cur[c]++] = a; adj[cur[c]++] = b;
    }
  }
  float z_min = 1e9f, z_max = -1e9f;
  for (const auto& p : pts) { z_min = std::min(z_min, p.z); z_max = std::max(z_max, p.z); }

  std::vector<V3> out_pts(nv);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const uint32_t nb0 = off[i], nb1 = off[i + 1u];
      if (nb1 <= nb0) { out_pts[i] = pts[i]; continue; }
      V3 avg{};
      for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj[k]];
      const V3 lap = avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i];
      const float concav = dot3(lap, nrm[i]);  // >0 inside concave sulcus, <0 on convex gyral crown
      const float ao_s = smoothstep01(172.0f, 106.0f, static_cast<float>(ao[i]));
      const float geom_s = smoothstep01(-0.0002f, 0.0012f, concav);
      const float sulc = std::clamp(0.65f * ao_s + 0.35f * geom_s, 0.0f, 1.0f);
      // Prefrontal & Sylvian/temporal association cortices widen mildly more than occipital pole (Raz 2005)
      const float reg_w = 0.80f + 0.35f * smoothstep01(z_min, z_max, pts[i].z);
      const float in_retract = (0.00024f + 0.00086f * sulc) * senile_sulcus_w * reg_w * h_scale;
      const V3 lap_tang = lap - nrm[i] * concav;
      const float lt_len = len3(lap_tang);
      const V3 tang_open = (lt_len > 1e-6f) ? (lap_tang * std::min(0.14f, 0.00045f / lt_len) * (sulc * senile_sulcus_w)) : V3{};
      out_pts[i] = pts[i] - nrm[i] * in_retract + tang_open;
      ao[i] = static_cast<uint8_t>(std::clamp(
          static_cast<int>(ao[i]) - static_cast<int>(std::lround(18.0f * senile_sulcus_w * sulc)), 72, 255));
    }
  }, 256u);
  pts.swap(out_pts);
}

/// Applies deterministic ventricular ex-vacuo surface expansion for age >= 70y (zero impact for age <= 70y!).
void apply_ventricular_surface_pass(
    std::vector<V3>& pts,
    const std::vector<uint32_t>& tris,
    float senile_sulcus_w,
    float h_scale) {
  const size_t nv = pts.size();
  if (senile_sulcus_w <= 1e-5f || nv < 24u || tris.size() < 9u) return;
  const std::vector<V3> nrm = compute_smooth_normals_cns(pts, tris);
  V3 ctr{};
  for (const auto& p : pts) ctr = ctr + p;
  ctr = ctr * (1.0f / static_cast<float>(nv));
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      // Gently dilate bilateral lateral ventricular horns ex-vacuo while leaving midline aqueduct untouched!
      const float lat_w = smoothstep01(0.005f * h_scale, 0.020f * h_scale, std::fabs(pts[i].x - ctr.x));
      pts[i] = pts[i] + nrm[i] * (0.00055f * senile_sulcus_w * lat_w * h_scale);
    }
  }, 256u);
}

/// Clips a triangle mesh cleanly along the sagittal plane keeping `x >= x_cut` (exact edge interpolation).
void clip_mesh_sagittal_left(
    const std::vector<V3>& in_pts,
    const std::vector<uint32_t>& in_tris,
    const std::vector<uint8_t>& in_mat,
    const std::vector<uint8_t>& in_ao,
    const std::vector<uint8_t>& in_ja,
    const std::vector<uint8_t>& in_jb,
    const std::vector<float>& in_wa,
    float x_cut,
    std::vector<V3>& out_pts,
    std::vector<uint32_t>& out_tris,
    std::vector<uint8_t>& out_mat,
    std::vector<uint8_t>& out_ao,
    std::vector<uint8_t>& out_ja,
    std::vector<uint8_t>& out_jb,
    std::vector<float>& out_wa,
    std::vector<std::pair<uint32_t, uint32_t>>* out_cut_edges = nullptr) {
  out_pts = in_pts;
  out_mat = in_mat;
  out_ao = in_ao;
  out_ja = in_ja;
  out_jb = in_jb;
  out_wa = in_wa;
  out_tris.clear();
  out_tris.reserve(in_tris.size());

  auto interp = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(out_pts.size());
    V3 p = out_pts[u] + (out_pts[v] - out_pts[u]) * a;
    p.x = x_cut;
    out_pts.push_back(p);
    out_mat.push_back(a < 0.5f ? out_mat[u] : out_mat[v]);
    out_ao.push_back(static_cast<uint8_t>(std::clamp(
        std::lround(out_ao[u] * (1.0f - a) + out_ao[v] * a), 40L, 255L)));
    out_ja.push_back(a < 0.5f ? out_ja[u] : out_ja[v]);
    out_jb.push_back(a < 0.5f ? out_jb[u] : out_jb[v]);
    out_wa.push_back(out_wa[u] * (1.0f - a) + out_wa[v] * a);
    return id;
  };

  for (size_t i = 0; i + 2u < in_tris.size(); i += 3u) {
    const uint32_t t[3] = {in_tris[i], in_tris[i + 1u], in_tris[i + 2u]};
    const float sd[3] = {out_pts[t[0]].x - x_cut, out_pts[t[1]].x - x_cut, out_pts[t[2]].x - x_cut};
    uint32_t poly[4];
    int pn = 0;
    uint32_t ce[2];
    int cn = 0;
    for (int e = 0; e < 3; ++e) {
      const int ne = (e + 1) % 3;
      const bool in0 = (sd[e] >= 0.0f), in1 = (sd[ne] >= 0.0f);
      if (in0) poly[pn++] = t[e];
      if (in0 != in1) {
        const float a = std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0f, 1.0f);
        const uint32_t nid = interp(t[e], t[ne], a);
        poly[pn++] = nid;
        if (cn < 2) ce[cn++] = nid;
      }
    }
    if (pn >= 3) {
      out_tris.push_back(poly[0]); out_tris.push_back(poly[1]); out_tris.push_back(poly[2]);
      if (pn == 4) {
        out_tris.push_back(poly[0]); out_tris.push_back(poly[2]); out_tris.push_back(poly[3]);
      }
      if (out_cut_edges && cn == 2) out_cut_edges->push_back({ce[0], ce[1]});
    }
  }
}

/// Runtime fast 32x16 Endocranial Containment Shell built from live `Head` + `C1` vertices.
struct RuntimeCranialShell {
  static constexpr int kAz = 48;
  static constexpr int kEl = 24;
  V3 ctr{};
  float y_fm = 0.0f;
  float y_max = 0.0f;
  std::array<float, kAz * kEl> r_safe{};
  std::array<float, kAz * kEl> r_outer{};
  bool valid = false;

  void build(const ProceduralSkeleton& skel) {
    const ProceduralBoneMesh* head = nullptr;
    const ProceduralBoneMesh* c1 = nullptr;
    for (const auto& pt : skel.parts) {
      if (pt.name == "Head") head = &pt;
      else if (pt.name == "C1") c1 = &pt;
    }
    if (!head || head->positions.size() < 90u) return;

    V3 c1_ctr{};
    float c1_max_y = -1e9f;
    if (c1 && !c1->positions.empty()) {
      const size_t nc = c1->positions.size() / 3u;
      for (size_t i = 0; i < nc; ++i) {
        c1_ctr.x += c1->positions[i * 3u];
        c1_ctr.y += c1->positions[i * 3u + 1u];
        c1_ctr.z += c1->positions[i * 3u + 2u];
        c1_max_y = std::max(c1_max_y, c1->positions[i * 3u + 1u]);
      }
      c1_ctr = c1_ctr * (1.0f / static_cast<float>(nc));
    }

    const size_t nh = head->positions.size() / 3u;
    float hy_min = 1e9f, hy_max = -1e9f, hz_min = 1e9f, hz_max = -1e9f, hx_avg = 0.0f;
    for (size_t i = 0; i < nh; ++i) {
      const float x = head->positions[i * 3u], y = head->positions[i * 3u + 1u], z = head->positions[i * 3u + 2u];
      hx_avg += x;
      hy_min = std::min(hy_min, y); hy_max = std::max(hy_max, y);
      hz_min = std::min(hz_min, z); hz_max = std::max(hz_max, z);
    }
    hx_avg /= static_cast<float>(nh);
    if (!c1) {
      c1_max_y = hy_min + 0.25f * (hy_max - hy_min);
      c1_ctr = {hx_avg, c1_max_y - 0.010f, 0.5f * (hz_min + hz_max) - 0.012f};
    }
    const float h_vault = std::max(0.11f, hy_max - c1_max_y);
    const float y_brow = c1_max_y + 0.36f * h_vault;
    const float z_sph = c1_ctr.z + 0.018f;

    std::vector<V3> vault;
    vault.reserve(nh / 2u);
    float vz_min = 1e9f, vz_max = -1e9f;
    for (size_t i = 0; i < nh; ++i) {
      const V3 p{head->positions[i * 3u], head->positions[i * 3u + 1u], head->positions[i * 3u + 2u]};
      if (p.y >= y_brow || (p.y >= c1_max_y - 0.008f && p.z <= z_sph)) {
        vault.push_back(p);
        vz_min = std::min(vz_min, p.z); vz_max = std::max(vz_max, p.z);
      }
    }
    if (vault.size() < 40u) return;

    ctr = {hx_avg, c1_ctr.y + 0.56f * (hy_max - c1_ctr.y), 0.5f * (vz_min + vz_max) + 0.004f};
    y_fm = c1_ctr.y + 0.012f;
    y_max = hy_max;

    std::array<float, kAz * kEl> rmin{}, rmax{};
    rmin.fill(1e9f); rmax.fill(0.0f);
    for (const auto& p : vault) {
      const V3 d = p - ctr;
      const float r = len3(d);
      if (r < 0.030f) continue;
      const float az = std::atan2(d.x, d.z);
      const float el = std::asin(std::clamp(d.y / r, -1.0f, 1.0f));
      const int ia = std::clamp(static_cast<int>(std::floor((az + kPi) / (2.0f * kPi) * kAz)), 0, kAz - 1);
      const int ie = std::clamp(static_cast<int>(std::floor((el + 0.5f * kPi) / kPi * kEl)), 0, kEl - 1);
      const int idx = ie * kAz + ia;
      rmin[idx] = std::min(rmin[idx], r);
      rmax[idx] = std::max(rmax[idx], r);
    }
    bs::parallel_for(0u, static_cast<size_t>(kEl), [&](size_t ie_u) {
      const int ie = static_cast<int>(ie_u);
      for (int ia = 0; ia < kAz; ++ia) {
        const int idx = ie * kAz + ia;
        if (rmax[idx] < 0.032f) {
          float s_in = 0.0f, s_out = 0.0f; int cnt = 0;
          for (int de = -3; de <= 3; ++de) {
            const int je = std::clamp(ie + de, 0, kEl - 1);
            for (int da = -3; da <= 3; ++da) {
              const int ja = (ia + da + kAz) % kAz;
              const int j = je * kAz + ja;
              if (rmax[j] >= 0.032f) {
                s_in += std::max(0.044f, rmax[j] - 0.0068f);
                s_out += rmax[j];
                ++cnt;
              }
            }
          }
          r_safe[idx]  = (cnt > 0) ? (s_in / static_cast<float>(cnt)) : 0.078f;
          r_outer[idx] = (cnt > 0) ? (s_out / static_cast<float>(cnt)) : 0.085f;
        } else {
          r_safe[idx] = std::max(0.044f, rmax[idx] - 0.0068f);
          r_outer[idx] = rmax[idx];
        }
      }
    });
    valid = true;
  }

  float sample_arr(const std::array<float, kAz * kEl>& arr, const V3& dir) const noexcept {
    const float az = std::atan2(dir.x, dir.z);
    const float el = std::asin(std::clamp(dir.y, -1.0f, 1.0f));
    const float fa = (az + kPi) / (2.0f * kPi) * kAz - 0.5f;
    const float fe = (el + 0.5f * kPi) / kPi * kEl - 0.5f;
    const int a0 = (static_cast<int>(std::floor(fa)) % kAz + kAz) % kAz;
    const int a1 = (a0 + 1) % kAz;
    const int e0 = std::clamp(static_cast<int>(std::floor(fe)), 0, kEl - 1);
    const int e1 = std::clamp(e0 + 1, 0, kEl - 1);
    const float wa = fa - std::floor(fa);
    const float we = std::clamp(fe - std::floor(fe), 0.0f, 1.0f);
    const float r00 = arr[e0 * kAz + a0], r10 = arr[e0 * kAz + a1];
    const float r01 = arr[e1 * kAz + a0], r11 = arr[e1 * kAz + a1];
    return (r00 * (1.0f - wa) + r10 * wa) * (1.0f - we) + (r01 * (1.0f - wa) + r11 * wa) * we;
  }
};

/// Locates the exact open Vertebral Foramen (Spinal Canal) center inside a live vertebra mesh.
bool find_vertebral_canal_center(const ProceduralBoneMesh& vmesh, V3& out_ctr, float& out_ap_diam) {
  const size_t nv = vmesh.positions.size() / 3u;
  if (nv < 12u) return false;
  float sx = 0.0f, sy = 0.0f, zmin = 1e9f, zmax = -1e9f;
  for (size_t i = 0; i < nv; ++i) {
    sx += vmesh.positions[i * 3u];
    sy += vmesh.positions[i * 3u + 1u];
    zmin = std::min(zmin, vmesh.positions[i * 3u + 2u]);
    zmax = std::max(zmax, vmesh.positions[i * 3u + 2u]);
  }
  const float cx = sx / static_cast<float>(nv);
  const float cy = sy / static_cast<float>(nv);
  std::vector<float> mid_z;
  mid_z.reserve(nv / 4u);
  for (size_t i = 0; i < nv; ++i) {
    const float x = vmesh.positions[i * 3u];
    const float y = vmesh.positions[i * 3u + 1u];
    const float z = vmesh.positions[i * 3u + 2u];
    if (std::fabs(x - cx) < 0.0068f && std::fabs(y - cy) < 0.0090f) {
      mid_z.push_back(z);
    }
  }
  std::sort(mid_z.begin(), mid_z.end());
  float best_gap = 0.0f, best_zc = zmin + 0.50f * (zmax - zmin);
  for (size_t i = 0; i + 1u < mid_z.size(); ++i) {
    const float g = mid_z[i + 1u] - mid_z[i];
    const float zc = 0.5f * (mid_z[i] + mid_z[i + 1u]);
    // Must be inside posterior-to-body canal zone (not outside extreme tips!)
    if (g > best_gap && zc > zmin + 0.16f * (zmax - zmin) && zc < zmax - 0.16f * (zmax - zmin)) {
      best_gap = g;
      best_zc = zc;
    }
  }
  out_ctr = {cx, cy, (best_gap >= 0.0075f) ? best_zc : (zmin + 0.50f * (zmax - zmin))};
  out_ap_diam = std::clamp((best_gap >= 0.0075f) ? best_gap : 0.014f, 0.010f, 0.022f);
  return true;
}

V3 eval_catmull_rom(const std::vector<V3>& pts, float u) {
  if (pts.empty()) return {};
  if (pts.size() == 1u) return pts[0];
  const float t_all = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(pts.size() - 1u);
  const size_t i1 = std::min<size_t>(static_cast<size_t>(std::floor(t_all)), pts.size() - 2u);
  const float t = t_all - static_cast<float>(i1);
  const V3& p0 = pts[(i1 > 0u) ? (i1 - 1u) : 0u];
  const V3& p1 = pts[i1];
  const V3& p2 = pts[i1 + 1u];
  const V3& p3 = pts[std::min(pts.size() - 1u, i1 + 2u)];
  const float t2 = t * t, t3 = t2 * t;
  return (p1 * 2.0f + (p2 - p0) * t +
          (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
          (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
}

/// Builds a watertight tapered anatomical tube along `path` with fixed topology (`morph=1, rig=1`).
PreparedCnsSubmesh build_spinal_tube_submesh(
    const std::vector<V3>& path,
    const std::vector<float>& rx_arr,
    const std::vector<float>& rz_arr,
    int n_seg,
    bool add_fissures,
    uint8_t mat_id,
    float y_c1, float y_t1, float y_t12, float y_l5) {
  PreparedCnsSubmesh sub{};
  const size_t n_rings = path.size();
  if (n_rings < 2u || n_seg < 5) return sub;
  const size_t nv = n_rings * static_cast<size_t>(n_seg) + 2u;
  sub.pts.resize(nv);
  sub.mat.assign(nv, mat_id); sub.ao.assign(nv, 224u); sub.ja.resize(nv); sub.jb.resize(nv); sub.wa.assign(nv, 1.0f);

  constexpr uint8_t jPelv = static_cast<uint8_t>(RigJointId::PelvisRoot);
  constexpr uint8_t jLumb = static_cast<uint8_t>(RigJointId::Lumbar);
  constexpr uint8_t jThor = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jCerv = static_cast<uint8_t>(RigJointId::Cervical);
  constexpr uint8_t jCran = static_cast<uint8_t>(RigJointId::Cranium);

  auto skin_at_y = [&](float y, uint8_t& oa, uint8_t& ob, float& owa) {
    if (y >= y_c1)       { oa = jCran; ob = jCerv; owa = std::clamp((y - y_c1) / 0.025f, 0.25f, 1.0f); }
    else if (y >= y_t1)  { oa = jCerv; ob = jThor; owa = std::clamp((y - y_t1) / std::max(0.03f, y_c1 - y_t1), 0.15f, 1.0f); }
    else if (y >= y_t12) { oa = jThor; ob = jLumb; owa = std::clamp((y - y_t12) / std::max(0.04f, y_t1 - y_t12), 0.15f, 1.0f); }
    else if (y >= y_l5)  { oa = jLumb; ob = jPelv; owa = std::clamp((y - y_l5) / std::max(0.04f, y_t12 - y_l5), 0.15f, 1.0f); }
    else                 { oa = jPelv; ob = jLumb; owa = 1.0f; }
  };

  for (size_t r = 0; r < n_rings; ++r) {
    const V3& c = path[r];
    const V3 tang = norm3((r + 1u < n_rings ? path[r + 1u] : path[r]) - (r > 0u ? path[r - 1u] : path[r]));
    const V3 right = norm3(cross3(tang, V3{0.0f, 0.0f, 1.0f}));
    const V3 fwd   = norm3(cross3(right, tang));
    const float rx = rx_arr[r], rz = rz_arr[r];
    uint8_t rja = jThor, rjb = jThor; float rwa = 1.0f;
    skin_at_y(c.y, rja, rjb, rwa);
    for (int s = 0; s < n_seg; ++s) {
      const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(n_seg);
      const float cs = std::cos(ang), sn = std::sin(ang);
      float fiss = 1.0f;
      uint8_t ao_s = 232u;
      if (add_fissures) {
        const float ant_g = std::exp(-std::pow(cs / 0.18f, 2.0f)) * std::max(0.0f, sn);
        const float post_g = std::exp(-std::pow(cs / 0.14f, 2.0f)) * std::max(0.0f, -sn);
        fiss = 1.0f - 0.24f * ant_g - 0.12f * post_g;
        ao_s = static_cast<uint8_t>(std::clamp(std::lround(234.0f - 95.0f * ant_g - 55.0f * post_g), 115L, 245L));
      }
      const size_t vi = r * static_cast<size_t>(n_seg) + static_cast<size_t>(s);
      sub.pts[vi] = c + right * (cs * rx * fiss) + fwd * (sn * rz * fiss);
      sub.ao[vi] = ao_s; sub.ja[vi] = rja; sub.jb[vi] = rjb; sub.wa[vi] = rwa;
    }
  }
  const uint32_t cap0 = static_cast<uint32_t>(nv - 2u), cap1 = static_cast<uint32_t>(nv - 1u);
  sub.pts[cap0] = path.front(); sub.pts[cap1] = path.back();
  skin_at_y(sub.pts[cap0].y, sub.ja[cap0], sub.jb[cap0], sub.wa[cap0]);
  skin_at_y(sub.pts[cap1].y, sub.ja[cap1], sub.jb[cap1], sub.wa[cap1]);

  sub.tris.reserve((n_rings - 1u) * static_cast<size_t>(n_seg) * 6u + static_cast<size_t>(n_seg) * 6u);
  for (size_t r = 0; r + 1u < n_rings; ++r) {
    for (int s = 0; s < n_seg; ++s) {
      const int ns = (s + 1) % n_seg;
      const uint32_t a = static_cast<uint32_t>(r * static_cast<size_t>(n_seg) + static_cast<size_t>(s));
      const uint32_t b = static_cast<uint32_t>(r * static_cast<size_t>(n_seg) + static_cast<size_t>(ns));
      const uint32_t c = static_cast<uint32_t>((r + 1u) * static_cast<size_t>(n_seg) + static_cast<size_t>(s));
      const uint32_t d = static_cast<uint32_t>((r + 1u) * static_cast<size_t>(n_seg) + static_cast<size_t>(ns));
      sub.tris.insert(sub.tris.end(), {a, c, b, b, c, d});
    }
  }
  for (int s = 0; s < n_seg; ++s) {
    const int ns = (s + 1) % n_seg;
    sub.tris.insert(sub.tris.end(), {cap0, static_cast<uint32_t>(s), static_cast<uint32_t>(ns)});
    const uint32_t b0 = static_cast<uint32_t>((n_rings - 1u) * static_cast<size_t>(n_seg));
    sub.tris.insert(sub.tris.end(), {cap1, b0 + static_cast<uint32_t>(ns), b0 + static_cast<uint32_t>(s)});
  }
  sub.nrm = compute_smooth_normals_cns(sub.pts, sub.tris);
  sub.active = true;
  return sub;
}

}  // namespace

CnsOrganBuildResult attach_cns_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const CnsOrganOptions& opt) {
  CnsOrganBuildResult res{};
  physiology::CnsPhysiologyInput ci{};
  ci.map_mmhg = opt.map_mmhg;
  ci.paco2_mmhg = opt.paco2_mmhg;
  ci.cardiac_output_l_min = opt.cardiac_output_l_min;
  ci.cardiac_phase_01 = opt.cardiac_phase_01;
  ci.cognitive_load_01 = opt.cognitive_load_01;
  ci.intracranial_mass_ml = opt.intracranial_mass_ml;
  res.physio = physiology::evaluate_cns_physiology(genome, ci);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Idempotently replace only Wave-6 CNS parts (preserve Waves 1-5!)
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_cns_organ_part(p.name); }),
                   skel.parts.end());

  const float male_w = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float age_w = std::clamp(
      (static_cast<float>(genome.age_years) - atlas->ref_age_young) /
          std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
      0.0f, 1.0f);
  const float ref_h = atlas->ref_female_height_m + (atlas->ref_male_height_m - atlas->ref_female_height_m) * male_w;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.2f, ref_h), 0.78f, 1.32f);

  const ThoraxFrame tf = measure_live_thorax(skel);
  RuntimeCranialShell live_vault;
  live_vault.build(skel);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};

  // If isolated CraniumMandible (no Sternum/Thorax), anchor brain directly onto live `Head` vault center!
  if (!tf.valid && live_vault.valid) {
    V3 bsum{}; size_t bcnt = 0u;
    for (const auto& s : atlas->structures()) {
      if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::CentralNervous)) continue;
      const auto r = static_cast<CnsStructureRole>(s.role_id);
      if (r != CnsStructureRole::LeftCerebralHemisphere && r != CnsStructureRole::RightCerebralHemisphere) continue;
      for (size_t i = 0; i < s.num_verts; ++i) {
        V3 p{
            s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w,
            s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w,
            s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w,
        };
        bsum = bsum + (ref_med + (p - ref_med) * h_scale);
        ++bcnt;
      }
    }
    if (bcnt > 0u) {
      const V3 bctr = bsum * (1.0f / static_cast<float>(bcnt));
      anchor_shift = (live_vault.ctr + V3{0.0f, 0.008f, 0.004f}) - bctr;
    }
  }

  MeshAccum acc_cerebrum, acc_deep, acc_cbl_bstm, acc_vessels, acc_dura, acc_spinal;
  acc_cerebrum.init("FMA61817", "Organ_Cerebrum", BoneMaterialKind::CerebralCortex, 36.0f);
  acc_deep.init("FMA78448", "Organ_DeepBrainVentricles", BoneMaterialKind::VentricularCsf, 24.0f);
  acc_cbl_bstm.init("FMA67944", "Organ_CerebellumBrainstem", BoneMaterialKind::CerebellumFolia, 34.0f);
  acc_vessels.init("FMA50546", "Organ_CerebralVessels", BoneMaterialKind::SystemicArtery, 44.0f);
  acc_dura.init("FMA83899", "Organ_MeningesDura", BoneMaterialKind::MeningesDura, 38.0f);
  acc_spinal.init("FMA7647", "Organ_SpinalCord", BoneMaterialKind::BrainstemSpinalCord, 32.0f);

  const float pulse_w = res.physio.cortical_pulse_scale;
  // Mild age-dependent cortical sulcal widening & ex-vacuo ventricular pass (age >= 70y; strictly 0.0 for age <= 70y!)
  const float senile_sulcus_w = smoothstep01(70.0f, 92.0f, static_cast<float>(genome.age_years));
  const bool is_sagittal = (opt.view_mode == CnsViewMode::MidSagittalCutaway);
  const bool is_deep_only = (opt.view_mode == CnsViewMode::VentriclesAndDeepNuclei);
  const bool is_vasc_only = (opt.view_mode == CnsViewMode::CerebralVascularCast);

  // Filter active Wave-6 atlas structures in exact deterministic atlas order, then build in parallel!
  struct ActiveCnsTask {
    const OrganAtlasStructure* src = nullptr;
    int dst_group = 0;
  };
  std::vector<ActiveCnsTask> tasks;
  tasks.reserve(20u);
  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::CentralNervous)) continue;
    const auto role = static_cast<CnsStructureRole>(s.role_id);
    const bool is_hemi = (role == CnsStructureRole::LeftCerebralHemisphere ||
                          role == CnsStructureRole::RightCerebralHemisphere ||
                          role == CnsStructureRole::LeftWhiteMatter ||
                          role == CnsStructureRole::RightWhiteMatter);
    const bool is_deep = (role == CnsStructureRole::CorpusCallosum ||
                          role == CnsStructureRole::VentricularSystem ||
                          role == CnsStructureRole::ChoroidPlexus ||
                          role == CnsStructureRole::ThalamusHypothalamus ||
                          role == CnsStructureRole::BasalGanglia ||
                          role == CnsStructureRole::HippocampusAmygdala ||
                          role == CnsStructureRole::PituitaryPineal ||
                          role == CnsStructureRole::OpticApparatus);
    const bool is_cbl_bs = (role == CnsStructureRole::LeftCerebellum ||
                            role == CnsStructureRole::RightCerebellum ||
                            role == CnsStructureRole::Brainstem);
    const bool is_vasc = (role == CnsStructureRole::CircleOfWillis);
    const bool is_dura = (role == CnsStructureRole::TentoriumCerebelli);

    if (is_deep_only) {
      if (is_hemi || is_dura || is_vasc || role == CnsStructureRole::LeftCerebellum ||
          role == CnsStructureRole::RightCerebellum) continue;
    } else if (is_vasc_only) {
      if (!is_vasc && role != CnsStructureRole::Brainstem && role != CnsStructureRole::OpticApparatus &&
          role != CnsStructureRole::PituitaryPineal) continue;
    } else if (is_sagittal) {
      if (role == CnsStructureRole::RightCerebralHemisphere ||
          role == CnsStructureRole::RightWhiteMatter ||
          role == CnsStructureRole::RightCerebellum ||
          role == CnsStructureRole::TentoriumCerebelli) continue;
    } else if ((role == CnsStructureRole::LeftWhiteMatter || role == CnsStructureRole::RightWhiteMatter) &&
               !opt.include_deep_and_ventricles) {
      continue;
    }
    if (is_hemi && !opt.include_cerebrum) continue;
    if (is_deep && !opt.include_deep_and_ventricles) continue;
    if (is_cbl_bs && !opt.include_cerebellum_brainstem) continue;
    if (is_vasc && !opt.include_circle_of_willis) continue;
    if (is_dura && !opt.include_tentorium_dura) continue;

    int grp = 0;
    if (is_deep) grp = 1;
    else if (is_cbl_bs) grp = 2;
    else if (is_vasc) grp = 3;
    else if (is_dura) grp = 4;
    tasks.push_back({&s, grp});
  }

  std::vector<PreparedCnsSubmesh> prep(tasks.size());
  std::vector<size_t> task_pushes(tasks.size(), 0u);
  std::vector<V3> task_medulla_tip(tasks.size());
  std::vector<uint8_t> task_has_medulla(tasks.size(), 0u);
  std::vector<std::vector<V3>> task_lcbl(tasks.size());

  // Parallel Wave-6 morphing, cortical gyri/sulci folding + 90y sulcal widening, ventricular pass, containment & normals!
  bs::parallel_for(0u, tasks.size(), [&](size_t ti) {
    const auto& s = *tasks[ti].src;
    const auto role = static_cast<CnsStructureRole>(s.role_id);
    const size_t nv = s.num_verts;
    std::vector<V3> pts(nv);
    for (size_t i = 0; i < nv; ++i) {
      V3 p{
          s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 0u]) * s.scale_cycle * pulse_w,
          s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 1u]) * s.scale_cycle * pulse_w,
          s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 2u]) * s.scale_cycle * pulse_w,
      };
      pts[i] = ref_med + (p - ref_med) * h_scale + anchor_shift;
    }

    std::vector<uint8_t> mv = s.mat_id;
    std::vector<uint8_t> aov = s.ao;
    std::vector<uint8_t> ja = s.joint_id;
    std::vector<uint8_t> jb = s.joint_id_b;
    std::vector<float> wa(nv, 1.0f);
    for (size_t i = 0; i < nv; ++i) wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;

    // Cortical gyri/sulci folding & age >= 70y mild sulcal widening (zero impact on 22y!) + ventricular surface pass
    if (role == CnsStructureRole::LeftCerebralHemisphere || role == CnsStructureRole::RightCerebralHemisphere) {
      apply_senile_cortical_sulcal_widening(pts, aov, s.indices, senile_sulcus_w, h_scale);
    } else if (role == CnsStructureRole::VentricularSystem) {
      apply_ventricular_surface_pass(pts, s.indices, senile_sulcus_w, h_scale);
    }

    // Live runtime Endocranial Inner-Table Containment across any adult stature/age
    if (opt.enforce_endocranial_clearance && live_vault.valid && role != CnsStructureRole::OpticApparatus) {
      const bool allow_fm = (role == CnsStructureRole::Brainstem ||
                             role == CnsStructureRole::CircleOfWillis ||
                             role == CnsStructureRole::VentricularSystem);
      const float extra = (role == CnsStructureRole::TentoriumCerebelli) ? 0.0008f : 0.0020f;
      for (auto& p : pts) {
        if (allow_fm && p.y < live_vault.y_fm &&
            std::hypot(p.x - live_vault.ctr.x, p.z - live_vault.ctr.z + 0.015f) < 0.024f) {
          continue;
        }
        const V3 d = p - live_vault.ctr;
        const float r = len3(d);
        if (r < 0.014f) continue;
        const V3 dir = d * (1.0f / r);
        const float lim = std::max(0.022f, live_vault.sample_arr(live_vault.r_safe, dir) - extra);
        if (r > lim) {
          p = live_vault.ctr + dir * lim;
          ++task_pushes[ti];
        }
      }
    }

    if (role == CnsStructureRole::Brainstem && !pts.empty()) {
      float ymin = 1e9f;
      for (const auto& p : pts) ymin = std::min(ymin, p.y);
      V3 bsum{}; size_t bc = 0u;
      for (const auto& p : pts) {
        if (p.y <= ymin + 0.0045f) { bsum = bsum + p; ++bc; }
      }
      if (bc > 0u) {
        task_medulla_tip[ti] = bsum * (1.0f / static_cast<float>(bc));
        task_medulla_tip[ti].y = ymin + 0.0020f;
        task_has_medulla[ti] = 1u;
      }
    }
    if (role == CnsStructureRole::LeftCerebellum) task_lcbl[ti] = pts;

    PreparedCnsSubmesh& out = prep[ti];
    out.dst_group = tasks[ti].dst_group;

    // Mid-Sagittal Cutaway: slice midline-straddling structures cleanly on sagittal midline!
    if (is_sagittal &&
        (role == CnsStructureRole::CorpusCallosum || role == CnsStructureRole::Brainstem ||
         role == CnsStructureRole::ThalamusHypothalamus || role == CnsStructureRole::VentricularSystem ||
         role == CnsStructureRole::CircleOfWillis || role == CnsStructureRole::BasalGanglia ||
         role == CnsStructureRole::HippocampusAmygdala || role == CnsStructureRole::ChoroidPlexus ||
         role == CnsStructureRole::LeftCerebellum)) {
      std::vector<V3> cp;
      std::vector<uint32_t> ct;
      std::vector<uint8_t> cm, cao, cja, cjb;
      std::vector<float> cwa;
      std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
      float x_cut = -0.0005f;
      if (role == CnsStructureRole::CircleOfWillis) x_cut = -0.0040f;
      else if (role == CnsStructureRole::LeftCerebellum && !pts.empty()) {
        float xmn = 1e9f;
        for (const auto& p : pts) xmn = std::min(xmn, p.x);
        x_cut = xmn + 0.0032f;
      }
      const bool need_edges = (role == CnsStructureRole::CorpusCallosum || role == CnsStructureRole::Brainstem);
      clip_mesh_sagittal_left(pts, s.indices, mv, aov, ja, jb, wa, x_cut,
                              cp, ct, cm, cao, cja, cjb, cwa,
                              need_edges ? &cut_edges : nullptr);
      if (need_edges && cut_edges.size() >= 6u) {
        std::vector<V3> bpts;
        bpts.reserve(cut_edges.size() * 2u);
        for (const auto& [a, b] : cut_edges) { bpts.push_back(cp[a]); bpts.push_back(cp[b]); }
        if (role == CnsStructureRole::CorpusCallosum) {
          float zmn = 1e9f, zmx = -1e9f;
          for (const auto& p : bpts) { zmn = std::min(zmn, p.z); zmx = std::max(zmx, p.z); }
          constexpr int kBins = 44;
          std::array<float, kBins> ymax_b{}; std::array<bool, kBins> has_b{};
          ymax_b.fill(-1e9f); has_b.fill(false);
          for (const auto& p : bpts) {
            const int bi = std::clamp(static_cast<int>((p.z - zmn) / std::max(1e-4f, zmx - zmn) * kBins), 0, kBins - 1);
            ymax_b[bi] = std::max(ymax_b[bi], p.y); has_b[bi] = true;
          }
          for (int sm = 0; sm < 4; ++sm) {
            auto ty = ymax_b;
            for (int bi = 1; bi + 1 < kBins; ++bi) {
              if (has_b[bi - 1] && has_b[bi] && has_b[bi + 1]) ymax_b[bi] = 0.25f * ty[bi - 1] + 0.50f * ty[bi] + 0.25f * ty[bi + 1];
            }
          }
          std::vector<uint32_t> bot_v, top_v;
          const uint8_t wm_m = static_cast<uint8_t>(BoneMaterialKind::CerebralWhiteMatter);
          for (int bi = 0; bi < kBins; ++bi) {
            if (!has_b[bi]) continue;
            const float u = (static_cast<float>(bi) + 0.5f) / static_cast<float>(kBins);
            const float zc = zmn + u * (zmx - zmn), y_hi = ymax_b[bi];
            const float thick = 0.0072f + 0.0048f * std::exp(-std::pow((u - 0.08f) / 0.14f, 2.0f))
                                        + 0.0044f * std::exp(-std::pow((u - 0.92f) / 0.14f, 2.0f));
            const uint32_t ib = static_cast<uint32_t>(cp.size());
            cp.push_back({x_cut - 0.0002f, y_hi - thick, zc});
            cm.push_back(wm_m); cao.push_back(236u); cja.push_back(static_cast<uint8_t>(RigJointId::Cranium));
            cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            const uint32_t it = static_cast<uint32_t>(cp.size());
            cp.push_back({x_cut - 0.0002f, y_hi, zc});
            cm.push_back(wm_m); cao.push_back(248u); cja.push_back(static_cast<uint8_t>(RigJointId::Cranium));
            cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            bot_v.push_back(ib); top_v.push_back(it);
          }
          for (size_t k = 0; k + 1u < bot_v.size(); ++k) {
            ct.insert(ct.end(), {bot_v[k], top_v[k + 1u], top_v[k], bot_v[k], bot_v[k + 1u], top_v[k + 1u]});
          }
        } else {
          float ymn = 1e9f, ymx = -1e9f;
          for (const auto& p : bpts) { ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y); }
          constexpr int kBins = 44;
          std::array<float, kBins> zmin_b{}, zmax_b{}; std::array<bool, kBins> valid_b{};
          zmin_b.fill(1e9f); zmax_b.fill(-1e9f); valid_b.fill(false);
          for (const auto& p : bpts) {
            const int bi = std::clamp(static_cast<int>((p.y - ymn) / std::max(1e-4f, ymx - ymn) * kBins), 0, kBins - 1);
            zmin_b[bi] = std::min(zmin_b[bi], p.z); zmax_b[bi] = std::max(zmax_b[bi], p.z); valid_b[bi] = true;
          }
          for (int sm = 0; sm < 3; ++sm) {
            auto tmin = zmin_b, tmax = zmax_b;
            for (int bi = 1; bi + 1 < kBins; ++bi) {
              if (valid_b[bi - 1] && valid_b[bi] && valid_b[bi + 1]) {
                zmin_b[bi] = 0.25f * tmin[bi - 1] + 0.50f * tmin[bi] + 0.25f * tmin[bi + 1];
                zmax_b[bi] = 0.25f * tmax[bi - 1] + 0.50f * tmax[bi] + 0.25f * tmax[bi + 1];
              }
            }
          }
          std::vector<uint32_t> post_v, mid_v, ant_v;
          const uint8_t bs_m = static_cast<uint8_t>(BoneMaterialKind::BrainstemSpinalCord);
          for (int bi = 0; bi < kBins; ++bi) {
            if (!valid_b[bi] || zmax_b[bi] < zmin_b[bi] + 0.002f) continue;
            const float yc = ymn + (static_cast<float>(bi) + 0.5f) / static_cast<float>(kBins) * (ymx - ymn);
            const float zm = 0.5f * (zmin_b[bi] + zmax_b[bi]);
            const uint32_t ip = static_cast<uint32_t>(cp.size());
            cp.push_back({x_cut - 0.0001f, yc, zmin_b[bi]}); cm.push_back(bs_m); cao.push_back(208u);
            cja.push_back(static_cast<uint8_t>(RigJointId::Cranium)); cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            const uint32_t im = static_cast<uint32_t>(cp.size());
            cp.push_back({x_cut - 0.0009f, yc, zm}); cm.push_back(bs_m); cao.push_back(244u);
            cja.push_back(static_cast<uint8_t>(RigJointId::Cranium)); cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            const uint32_t ia = static_cast<uint32_t>(cp.size());
            cp.push_back({x_cut - 0.0001f, yc, zmax_b[bi]}); cm.push_back(bs_m); cao.push_back(228u);
            cja.push_back(static_cast<uint8_t>(RigJointId::Cranium)); cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            post_v.push_back(ip); mid_v.push_back(im); ant_v.push_back(ia);
          }
          for (size_t k = 0; k + 1u < post_v.size(); ++k) {
            ct.insert(ct.end(), {post_v[k], mid_v[k], mid_v[k + 1u], post_v[k], mid_v[k + 1u], post_v[k + 1u],
                                 mid_v[k], ant_v[k], ant_v[k + 1u], mid_v[k], ant_v[k + 1u], mid_v[k + 1u]});
          }
        }
      }
      out.pts = std::move(cp); out.tris = std::move(ct);
      out.mat = std::move(cm); out.ao = std::move(cao); out.ja = std::move(cja); out.jb = std::move(cjb); out.wa = std::move(cwa);
    } else {
      out.pts = std::move(pts); out.tris = s.indices;
      out.mat = std::move(mv); out.ao = std::move(aov); out.ja = std::move(ja); out.jb = std::move(jb); out.wa = std::move(wa);
    }
    out.nrm = compute_smooth_normals_cns(out.pts, out.tris);
    out.active = true;
  });

  // Deterministic sequential merge in exact atlas order (1T vs 8T bit-for-bit identical!)
  V3 medulla_tip{};
  bool has_medulla = false;
  std::vector<V3> lcbl_pts_saved;
  MeshAccum* dst_groups[5] = {&acc_cerebrum, &acc_deep, &acc_cbl_bstm, &acc_vessels, &acc_dura};
  for (size_t ti = 0u; ti < tasks.size(); ++ti) {
    res.clearance_pushes += task_pushes[ti];
    if (task_has_medulla[ti]) { medulla_tip = task_medulla_tip[ti]; has_medulla = true; }
    if (!task_lcbl[ti].empty()) lcbl_pts_saved = std::move(task_lcbl[ti]);
    if (prep[ti].active) {
      append_prepared_cns(*dst_groups[prep[ti].dst_group], prep[ti]);
      ++res.atlas_structures_built;
      ++res.total_structures_built;
    }
  }

  // Sculpted Mid-Sagittal Cerebellar Arbor Vitae ("Tree of Life") Cut Face when `MidSagittalCutaway` active!
  if (is_sagittal && lcbl_pts_saved.size() > 60u) {
    float x_min = 1e9f, y_min = 1e9f, y_max = -1e9f, z_min = 1e9f, z_max = -1e9f;
    for (const auto& p : lcbl_pts_saved) {
      x_min = std::min(x_min, p.x);
      y_min = std::min(y_min, p.y); y_max = std::max(y_max, p.y);
      z_min = std::min(z_min, p.z); z_max = std::max(z_max, p.z);
    }
    // Collect medial sagittal vermis contour cleanly at the clipped LeftCerebellum cut plane (`x_min + 3.2 mm`)
    const float x_face = x_min + 0.0030f;
    const float yc = 0.5f * (y_min + y_max);
    const float zc = 0.5f * (z_min + z_max);
    constexpr int kAng = 96;
    constexpr int kRad = 22;
    std::array<float, kAng> r_bin{};
    r_bin.fill(0.0f);
    for (const auto& p : lcbl_pts_saved) {
      if (p.x > x_min + 0.018f) continue;
      const float dy = p.y - yc, dz = p.z - zc;
      const float r = std::hypot(dy, dz);
      const float ang = std::atan2(dy, dz);
      const int bi = std::clamp(static_cast<int>(std::floor((ang + kPi) / (2.0f * kPi) * kAng)), 0, kAng - 1);
      r_bin[bi] = std::max(r_bin[bi], r);
    }
    const float fallback_r = 0.42f * std::min(y_max - y_min, z_max - z_min);
    for (int i = 0; i < kAng; ++i) if (r_bin[i] < 0.004f) r_bin[i] = fallback_r;
    for (int sm = 0; sm < 3; ++sm) {
      auto tmp = r_bin;
      for (int i = 0; i < kAng; ++i) {
        r_bin[i] = 0.25f * tmp[(i + kAng - 1) % kAng] + 0.50f * tmp[i] + 0.25f * tmp[(i + 1) % kAng];
      }
    }

    // 1. Rosy-tan foliated Cerebellar Vermis sagittal background disc (`DeepGrayNuclei` / `CerebellumFolia` cortex)
    const size_t nv_av = static_cast<size_t>(kAng * kRad + 1);
    std::vector<V3> av_p(nv_av);
    std::vector<uint8_t> av_m(nv_av, static_cast<uint8_t>(BoneMaterialKind::DeepGrayNuclei));
    std::vector<uint8_t> av_ao(nv_av, 210u);
    std::vector<uint8_t> av_ja(nv_av, static_cast<uint8_t>(RigJointId::Cranium));
    std::vector<uint8_t> av_jb(nv_av, static_cast<uint8_t>(RigJointId::Cervical));
    std::vector<float> av_wa(nv_av, 1.0f);

    av_p[0] = {x_face, yc, zc};
    for (int ir = 0; ir < kRad; ++ir) {
      const float u = static_cast<float>(ir + 1) / static_cast<float>(kRad);
      for (int ia = 0; ia < kAng; ++ia) {
        const float ang = -kPi + (2.0f * kPi * static_cast<float>(ia)) / static_cast<float>(kAng);
        const float rr = r_bin[ia] * u * 0.97f;
        const float dy = std::sin(ang) * rr;
        const float dz = std::cos(ang) * rr;
        const float folia_wave = 0.5f + 0.5f * std::sin(ang * 28.0f + u * 5.0f);
        const size_t vi = static_cast<size_t>(1 + ir * kAng + ia);
        av_p[vi] = {x_face + 0.00025f * (1.0f - folia_wave) * u, yc + dy, zc + dz};
        av_ao[vi] = static_cast<uint8_t>(std::clamp(std::lround(158.0f + 72.0f * folia_wave), 110L, 236L));
      }
    }
    std::vector<uint32_t> av_t;
    av_t.reserve(static_cast<size_t>(kAng * (1 + (kRad - 1) * 2) * 3));
    // Orient vermis sagittal disc strictly toward -X (right-side sagittal viewer!) so back-face culling NEVER hides it!
    for (int ia = 0; ia < kAng; ++ia) {
      const int na = (ia + 1) % kAng;
      av_t.push_back(0u); av_t.push_back(static_cast<uint32_t>(1 + ia)); av_t.push_back(static_cast<uint32_t>(1 + na));
    }
    for (int ir = 0; ir + 1 < kRad; ++ir) {
      for (int ia = 0; ia < kAng; ++ia) {
        const int na = (ia + 1) % kAng;
        const uint32_t a = static_cast<uint32_t>(1 + ir * kAng + ia);
        const uint32_t b = static_cast<uint32_t>(1 + ir * kAng + na);
        const uint32_t c = static_cast<uint32_t>(1 + (ir + 1) * kAng + ia);
        const uint32_t d = static_cast<uint32_t>(1 + (ir + 1) * kAng + na);
        av_t.push_back(a); av_t.push_back(d); av_t.push_back(b);
        av_t.push_back(a); av_t.push_back(c); av_t.push_back(d);
      }
    }
    acc_cbl_bstm.append_submesh(av_p, av_t, av_m, av_ao, av_ja, av_jb, av_wa);

    // 2. Sculpted 3D Raised Pearly-Ivory Branching ARBOR VITAE ("Tree of Life") Medullary White Matter!
    // Emitted as crisp tapered 3D half-tubes proud (-0.5 mm) of the rosy cerebellar vermis cut face so
    // every primary lobular trunk & secondary folial twig is razor-sharp with ZERO material-blending blur!
    struct Branch2D { float z0, y0, z1, y1, r0, r1; };
    const float R = std::max(0.016f, fallback_r);
    const std::array<Branch2D, 16> av_branches = {{
        // Central medullary corpus radiating from anterior fastigium hilum (+Z)
        { 0.42f * R,  0.00f * R, -0.06f * R,  0.02f * R, 0.145f * R, 0.110f * R},
        // 5 primary lobular trunks (lingula/culmen, declive, folium/tuber, pyramis, uvula/nodulus)
        { 0.24f * R,  0.05f * R,  0.14f * R,  0.72f * R, 0.088f * R, 0.032f * R},
        { 0.12f * R,  0.08f * R, -0.44f * R,  0.64f * R, 0.085f * R, 0.030f * R},
        {-0.02f * R,  0.02f * R, -0.78f * R,  0.12f * R, 0.092f * R, 0.030f * R},
        { 0.05f * R, -0.05f * R, -0.64f * R, -0.48f * R, 0.085f * R, 0.030f * R},
        { 0.18f * R, -0.08f * R, -0.10f * R, -0.68f * R, 0.082f * R, 0.030f * R},
        // 10 crisp secondary & tertiary twigs bifurcating into individual folia!
        { 0.18f * R,  0.34f * R,  0.46f * R,  0.50f * R, 0.048f * R, 0.020f * R},
        { 0.16f * R,  0.44f * R, -0.04f * R,  0.76f * R, 0.046f * R, 0.020f * R},
        {-0.14f * R,  0.34f * R, -0.18f * R,  0.74f * R, 0.046f * R, 0.020f * R},
        {-0.26f * R,  0.44f * R, -0.64f * R,  0.44f * R, 0.046f * R, 0.020f * R},
        {-0.38f * R,  0.06f * R, -0.72f * R,  0.32f * R, 0.046f * R, 0.020f * R},
        {-0.42f * R,  0.06f * R, -0.76f * R, -0.16f * R, 0.046f * R, 0.020f * R},
        {-0.28f * R, -0.24f * R, -0.72f * R, -0.28f * R, 0.046f * R, 0.020f * R},
        {-0.38f * R, -0.32f * R, -0.36f * R, -0.72f * R, 0.046f * R, 0.020f * R},
        { 0.04f * R, -0.34f * R,  0.28f * R, -0.54f * R, 0.046f * R, 0.020f * R},
        {-0.02f * R, -0.44f * R, -0.24f * R, -0.74f * R, 0.042f * R, 0.018f * R},
    }};
    for (const auto& br : av_branches) {
      constexpr int kSegL = 8;
      constexpr int kSegC = 8;
      std::vector<V3> bp;
      std::vector<uint32_t> bt;
      std::vector<uint8_t> bm, bao, bja, bjb;
      std::vector<float> bwa;
      const float dz = br.z1 - br.z0, dy = br.y1 - br.y0;
      const float len = std::max(1e-5f, std::hypot(dz, dy));
      const float nz = -dy / len, ny = dz / len;
      for (int il = 0; il <= kSegL; ++il) {
        const float t = static_cast<float>(il) / static_cast<float>(kSegL);
        const float pz = zc + br.z0 + dz * t;
        const float py = yc + br.y0 + dy * t;
        const float rad = br.r0 * (1.0f - t) + br.r1 * t;
        for (int ic = 0; ic <= kSegC; ++ic) {
          const float phi = -0.5f * kPi + kPi * (static_cast<float>(ic) / static_cast<float>(kSegC));
          // Half-cylinder bulging gently toward -X (`-cos(phi)`) cleanly proud of the vermis face
          const float px = x_face - 0.00025f - std::cos(phi) * std::min(rad * 0.42f, 0.00095f);
          const float off = std::sin(phi) * rad;
          bp.push_back({px, py + ny * off, pz + nz * off});
          bm.push_back(static_cast<uint8_t>(BoneMaterialKind::CerebralWhiteMatter));
          bao.push_back(250u);
          bja.push_back(static_cast<uint8_t>(RigJointId::Cranium));
          bjb.push_back(static_cast<uint8_t>(RigJointId::Cervical));
          bwa.push_back(1.0f);
        }
      }
      const int stride = kSegC + 1;
      for (int il = 0; il < kSegL; ++il) {
        for (int ic = 0; ic < kSegC; ++ic) {
          const uint32_t a = static_cast<uint32_t>(il * stride + ic);
          const uint32_t b = static_cast<uint32_t>(il * stride + ic + 1);
          const uint32_t c = static_cast<uint32_t>((il + 1) * stride + ic);
          const uint32_t d = static_cast<uint32_t>((il + 1) * stride + ic + 1);
          bt.push_back(a); bt.push_back(c); bt.push_back(b);
          bt.push_back(b); bt.push_back(c); bt.push_back(d);
        }
      }
      acc_cbl_bstm.append_submesh(bp, bt, bm, bao, bja, bjb, bwa);
    }
    ++res.procedural_structures_built;
    ++res.total_structures_built;
  }

  // Procedural Live C1-L2 Spinal Cord + Conus Medullaris + Filum Terminale + Cauda Equina + 16 Rootlet Pairs!
  // Built directly along the LIVE OpenSkeleton vertebral canal centerlines (`morph=1, rig=1` fixed topology!).
  if (opt.include_spinal_cord && !is_deep_only && !is_vasc_only) {
    static constexpr const char* kSpineOrder[24] = {
        "C1", "C2", "C3", "C4", "C5", "C6", "C7",
        "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12",
        "L1", "L2", "L3", "L4", "L5"};
    std::unordered_map<std::string, const ProceduralBoneMesh*> vmap;
    for (const auto& pt : skel.parts) vmap[pt.name] = &pt;

    std::vector<V3> canal_nodes;
    std::vector<float> canal_ap;
    float y_c1 = 1.50f, y_t1 = 1.38f, y_t12 = 1.07f, y_l1 = 1.03f, y_l2 = 0.995f, y_l5 = 0.89f;
    bool has_c1 = false, has_t1 = false, has_t12 = false, has_l1 = false, has_l2 = false, has_l5 = false;

    for (const char* vn : kSpineOrder) {
      auto it = vmap.find(vn);
      if (it == vmap.end()) continue;
      V3 cc{}; float ap = 0.014f;
      if (!find_vertebral_canal_center(*it->second, cc, ap)) continue;
      if (std::string(vn) == "C1")  { y_c1 = cc.y; has_c1 = true; }
      if (std::string(vn) == "T1")  { y_t1 = cc.y; has_t1 = true; }
      if (std::string(vn) == "T12") { y_t12 = cc.y; has_t12 = true; }
      if (std::string(vn) == "L1")  { y_l1 = cc.y; has_l1 = true; }
      if (std::string(vn) == "L2")  { y_l2 = cc.y; has_l2 = true; }
      if (std::string(vn) == "L5")  { y_l5 = cc.y; has_l5 = true; }
      canal_nodes.push_back(cc);
      canal_ap.push_back(ap);
    }

    if (canal_nodes.size() >= 6u) {
      // Prepend Medulla Oblongata inferior junction for seamless Foramen Magnum continuity!
      if (has_medulla) {
        canal_nodes.insert(canal_nodes.begin(), medulla_tip);
        canal_ap.insert(canal_ap.begin(), 0.016f);
      }
      // Append S1-S2 sacral canal endpoint
      V3 sac_pt = canal_nodes.back() + V3{0.0f, -0.058f * h_scale, -0.016f * h_scale};
      if (auto it = vmap.find("Sacrum"); it != vmap.end()) {
        V3 sc{}; float sap = 0.012f;
        if (find_vertebral_canal_center(*it->second, sc, sap)) {
          sac_pt = {sc.x, sc.y + 0.010f, sc.z};
        }
      }
      canal_nodes.push_back(sac_pt);
      canal_ap.push_back(0.011f);

      // Gentle 2-pass centerline smoothing preserving anatomical cervical/thoracic/lumbar curves without sharp kinks
      for (int sm = 0; sm < 2; ++sm) {
        auto tmp = canal_nodes;
        for (size_t i = 1; i + 1u < canal_nodes.size(); ++i) {
          tmp[i] = canal_nodes[i - 1u] * 0.22f + canal_nodes[i] * 0.56f + canal_nodes[i + 1u] * 0.22f;
        }
        canal_nodes.swap(tmp);
      }

      if (!has_c1) y_c1 = canal_nodes.front().y;
      if (!has_l2) y_l2 = canal_nodes.front().y - 0.44f * h_scale;
      if (!has_l1) y_l1 = y_l2 + 0.032f * h_scale;
      if (!has_t1) y_t1 = y_c1 - 0.115f * h_scale;
      if (!has_t12) y_t12 = y_l1 + 0.034f * h_scale;
      if (!has_l5) y_l5 = y_l2 - 0.105f * h_scale;

      // Locate exact normalized spline coordinate `u_conus` at L1-L2 junction (Conus Medullaris!)
      const float y_conus = 0.5f * (y_l1 + y_l2);
      float u_conus = 0.72f;
      for (int k = 0; k <= 100; ++k) {
        const float u = static_cast<float>(k) / 100.0f;
        if (eval_catmull_rom(canal_nodes, u).y <= y_conus) {
          u_conus = std::clamp(u, 0.55f, 0.84f);
          break;
        }
      }

      // Parallel build of Spinal Cord + Filum Terminale + 12 Cauda Equina roots + 32 Spinal Rootlets (46 tubes!)
      constexpr int kCaudaPairs = 6;
      constexpr int kRootPairs = 16;
      constexpr size_t kTotalSpinalTubes = 2u + static_cast<size_t>(kCaudaPairs * 2 + kRootPairs * 2);
      std::vector<PreparedCnsSubmesh> spinal_subs(kTotalSpinalTubes);
      bs::parallel_for(0u, kTotalSpinalTubes, [&](size_t ti) {
        if (ti == 0u) {
          constexpr size_t kCordRings = 64u;
          std::vector<V3> cord_path(kCordRings);
          std::vector<float> cord_rx(kCordRings), cord_rz(kCordRings);
          for (size_t r = 0; r < kCordRings; ++r) {
            const float f = static_cast<float>(r) / static_cast<float>(kCordRings - 1u);
            cord_path[r] = eval_catmull_rom(canal_nodes, f * u_conus);
            const float cerv_bump = std::exp(-std::pow((f - 0.16f) / 0.10f, 2.0f));
            const float lumb_bump = std::exp(-std::pow((f - 0.85f) / 0.075f, 2.0f));
            const float conus_tap = (f > 0.90f) ? std::max(0.18f, 1.0f - std::pow((f - 0.90f) / 0.10f, 1.45f)) : 1.0f;
            const float med_flare = std::exp(-std::pow(f / 0.045f, 2.0f)) * 0.0012f;
            cord_rx[r] = (0.0044f + 0.0020f * cerv_bump + 0.0013f * lumb_bump + med_flare) * conus_tap * (0.94f + 0.06f * male_w);
            cord_rz[r] = (0.0036f + 0.0008f * cerv_bump + 0.0007f * lumb_bump + med_flare) * conus_tap * (0.94f + 0.06f * male_w);
          }
          spinal_subs[ti] = build_spinal_tube_submesh(cord_path, cord_rx, cord_rz, 20, true,
              static_cast<uint8_t>(BoneMaterialKind::BrainstemSpinalCord), y_c1, y_t1, y_t12, y_l5);
        } else if (ti == 1u) {
          constexpr size_t kFilumRings = 16u;
          std::vector<V3> fil_path(kFilumRings);
          std::vector<float> fil_r(kFilumRings, 0.00095f);
          for (size_t r = 0; r < kFilumRings; ++r) {
            const float f = static_cast<float>(r) / static_cast<float>(kFilumRings - 1u);
            fil_path[r] = eval_catmull_rom(canal_nodes, u_conus + (1.0f - u_conus) * f);
            fil_r[r] = 0.00105f * (1.0f - 0.35f * f);
          }
          spinal_subs[ti] = build_spinal_tube_submesh(fil_path, fil_r, fil_r, 8, false,
              static_cast<uint8_t>(BoneMaterialKind::MeningesDura), y_c1, y_t1, y_t12, y_l5);
        } else if (ti < 2u + static_cast<size_t>(kCaudaPairs * 2)) {
          const size_t ci = ti - 2u;
          const int p = static_cast<int>(ci / 2u);
          const int sgn = (ci % 2u == 0u) ? -1 : +1;
          const float fp = static_cast<float>(p) / static_cast<float>(kCaudaPairs - 1);
          const float u0 = u_conus - 0.06f * (1.0f - fp);
          const float u1 = std::min(0.99f, u_conus + (1.0f - u_conus) * (0.38f + 0.60f * fp));
          constexpr size_t kCR = 14u;
          std::vector<V3> rp(kCR); std::vector<float> rr(kCR, 0.00072f);
          for (size_t r = 0; r < kCR; ++r) {
            const float fr = static_cast<float>(r) / static_cast<float>(kCR - 1u);
            const V3 c = eval_catmull_rom(canal_nodes, u0 + (u1 - u0) * fr);
            const float lat = static_cast<float>(sgn) * (0.0014f + 0.0024f * (1.0f - 0.45f * fp) + 0.0032f * fr * fr);
            const float ant = ((p % 2 == 0) ? 0.0014f : -0.0014f) * (0.5f + 0.5f * fr);
            rp[r] = c + V3{lat, 0.0f, ant};
            rr[r] = 0.00078f * (1.0f - 0.25f * fr);
          }
          spinal_subs[ti] = build_spinal_tube_submesh(rp, rr, rr, 6, false,
              static_cast<uint8_t>(BoneMaterialKind::PeripheralNerve), y_c1, y_t1, y_t12, y_l5);
        } else {
          const size_t ri = ti - (2u + static_cast<size_t>(kCaudaPairs * 2));
          const int p = static_cast<int>(ri / 2u);
          const int sgn = (ri % 2u == 0u) ? -1 : +1;
          const float f = 0.05f + 0.84f * (static_cast<float>(p) / static_cast<float>(kRootPairs - 1));
          const V3 c = eval_catmull_rom(canal_nodes, f * u_conus);
          const std::vector<V3> rp = {
              c + V3{static_cast<float>(sgn) * 0.0038f, 0.0015f, 0.0006f},
              c + V3{static_cast<float>(sgn) * 0.0085f, -0.0025f, 0.0004f},
              c + V3{static_cast<float>(sgn) * 0.0128f, -0.0068f, 0.0000f},
          };
          const std::vector<float> rr = {0.00085f, 0.00095f, 0.00075f};
          spinal_subs[ti] = build_spinal_tube_submesh(rp, rr, rr, 6, false,
              static_cast<uint8_t>(BoneMaterialKind::PeripheralNerve), y_c1, y_t1, y_t12, y_l5);
        }
      });
      for (const auto& sub : spinal_subs) {
        if (sub.active) append_prepared_cns(acc_spinal, sub);
      }
      ++res.procedural_structures_built;
      ++res.total_structures_built;
    }
  }

  for (MeshAccum* acc : {&acc_cerebrum, &acc_deep, &acc_cbl_bstm, &acc_vessels, &acc_dura, &acc_spinal}) {
    if (!acc->mesh.indices.empty()) {
      res.total_vertices_added += acc->mesh.positions.size() / 3u;
      res.total_triangles_added += acc->mesh.indices.size() / 3u;
      ++res.organ_mesh_parts_added;
      skel.parts.push_back(std::move(acc->mesh));
    }
  }

  if (opt.emit_audit_warnings) {
    (void)audit_cns_endocranial_clearance(skel, 1.5f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_cns_endocranial_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  RuntimeCranialShell vault;
  vault.build(skel);
  if (!vault.valid) return rep;

  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;
  std::vector<const ProceduralBoneMesh*> cns_parts;
  for (const auto& pt : skel.parts) {
    if (is_cns_organ_part(pt.name) && pt.name != "Organ_SpinalCord") cns_parts.push_back(&pt);
  }
  std::vector<OrganThoracicClearanceReport> part_reps(cns_parts.size());
  bs::parallel_for(0u, cns_parts.size(), [&](size_t pi) {
    const auto& pt = *cns_parts[pi];
    auto& pr = part_reps[pi];
    const size_t nv = pt.positions.size() / 3u;
    const bool allow_fm = (pt.name == "Organ_CerebellumBrainstem" || pt.name == "Organ_CerebralVessels" ||
                           pt.name == "Organ_DeepBrainVentricles");
    for (size_t i = 0; i < nv; ++i) {
      if (i < pt.vertex_material.size() &&
          pt.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::PeripheralNerve)) continue;
      ++pr.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      if (allow_fm && p.y < vault.y_fm &&
          std::hypot(p.x - vault.ctr.x, p.z - vault.ctr.z + 0.015f) < 0.025f) {
        continue;
      }
      const V3 d = p - vault.ctr;
      const float r = len3(d);
      if (r < 0.014f) continue;
      const float prot = r - vault.sample_arr(vault.r_outer, d * (1.0f / r));
      if (prot > tol_m) {
        ++pr.penetrating_verts;
        if (prot * 1000.0f > pr.max_penetration_mm) {
          pr.max_penetration_mm = prot * 1000.0f;
          pr.worst_organ_part = pt.name;
          pr.worst_bone_name = "Head";
        }
      }
    }
  });
  for (const auto& pr : part_reps) {
    rep.total_organ_verts += pr.total_organ_verts;
    rep.penetrating_verts += pr.penetrating_verts;
    if (pr.max_penetration_mm > rep.max_penetration_mm) {
      rep.max_penetration_mm = pr.max_penetration_mm;
      rep.worst_organ_part = pr.worst_organ_part;
      rep.worst_bone_name = pr.worst_bone_name;
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr, "[CNS_AUDIT_WARN] %zu/%zu cranial CNS verts protrude >%.1fmm outside Head (max=%.2fmm in %s)\n",
                 rep.penetrating_verts, rep.total_organ_verts, penetration_tol_mm,
                 rep.max_penetration_mm, rep.worst_organ_part.c_str());
  }
  return rep;
}

CnsAnatomyReport audit_cns_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  CnsAnatomyReport rep{};
  const ProceduralBoneMesh* cer = nullptr;
  const ProceduralBoneMesh* deep = nullptr;
  const ProceduralBoneMesh* cb = nullptr;
  const ProceduralBoneMesh* ves = nullptr;
  const ProceduralBoneMesh* spc = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_Cerebrum") cer = &pt;
    else if (pt.name == "Organ_DeepBrainVentricles") deep = &pt;
    else if (pt.name == "Organ_CerebellumBrainstem") cb = &pt;
    else if (pt.name == "Organ_CerebralVessels") ves = &pt;
    else if (pt.name == "Organ_SpinalCord") spc = &pt;
  }

  auto mat_vol_cm3 = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      c.x += m->positions[i * 3u]; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (filter_mat != 0u && ia < m->vertex_material.size() && m->vertex_material[ia] != filter_mat) continue;
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };

  auto collect_mat = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> std::vector<V3> {
    std::vector<V3> out;
    if (!m) return out;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      out.push_back({m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]});
    }
    return out;
  };
  auto gap_mm = [](const std::vector<V3>& a, const std::vector<V3>& b) -> float {
    if (a.empty() || b.empty()) return 999.0f;
    const size_t sa = std::max<size_t>(1u, a.size() / 550u);
    const size_t sb = std::max<size_t>(1u, b.size() / 550u);
    float best = 1e9f;
    for (size_t i = 0; i < a.size(); i += sa) {
      for (size_t j = 0; j < b.size(); j += sb) best = std::min(best, len3(a[i] - b[j]));
    }
    return best * 1000.0f;
  };

  const uint8_t m_ctx = static_cast<uint8_t>(BoneMaterialKind::CerebralCortex);
  const uint8_t m_wm  = static_cast<uint8_t>(BoneMaterialKind::CerebralWhiteMatter);
  const uint8_t m_cbl = static_cast<uint8_t>(BoneMaterialKind::CerebellumFolia);
  const uint8_t m_bs  = static_cast<uint8_t>(BoneMaterialKind::BrainstemSpinalCord);
  const uint8_t m_vnt = static_cast<uint8_t>(BoneMaterialKind::VentricularCsf);

  rep.cerebrum_volume_cm3   = mat_vol_cm3(cer, m_ctx) + mat_vol_cm3(cer, m_wm) + mat_vol_cm3(deep, m_wm);
  rep.cerebellum_volume_cm3 = mat_vol_cm3(cb, m_cbl);
  rep.brainstem_volume_cm3  = mat_vol_cm3(cb, m_bs);
  rep.ventricles_volume_cm3 = mat_vol_cm3(deep, m_vnt);

  const auto p_cer = collect_mat(cer, m_ctx);
  const auto p_cbl = collect_mat(cb, m_cbl);
  const auto p_bs  = collect_mat(cb, m_bs);
  const auto p_ves = collect_mat(ves, 0u);
  const auto p_spc = collect_mat(spc, m_bs);

  if (!p_cer.empty()) {
    float sx = 0.0f;
    for (const auto& p : p_cer) sx += p.x;
    rep.midline_symmetry_mm = std::fabs(sx / static_cast<float>(p_cer.size())) * 1000.0f;
  }
  if (!p_spc.empty()) {
    float ymn = 1e9f, ymx = -1e9f;
    for (const auto& p : p_spc) { ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y); }
    rep.spinal_cord_length_mm = (ymx - ymn) * 1000.0f;
  }

  rep.cerebrum_to_cerebellum_gap_mm = gap_mm(p_cer, p_cbl);
  rep.cerebellum_to_brainstem_gap_mm = gap_mm(p_cbl, p_bs);
  rep.brainstem_to_spinal_cord_gap_mm = gap_mm(p_bs, p_spc);
  rep.circle_of_willis_to_brainstem_gap_mm = gap_mm(p_ves, p_bs);

  const auto clr = audit_cns_endocranial_clearance(skel, 1.5f, false);
  rep.outer_skull_protruding_verts = clr.penetrating_verts;
  rep.valid = (rep.cerebrum_volume_cm3 > 300.0f && rep.cerebellum_volume_cm3 > 35.0f &&
               rep.brainstem_volume_cm3 > 12.0f && rep.ventricles_volume_cm3 > 8.0f);
  return rep;
}


}  // namespace bs::anatomy
