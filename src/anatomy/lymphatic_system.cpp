// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/lymphatic_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a * (1.0f - t) + b * t; }

inline V3 catmull_rom(const V3& p0, const V3& p1, const V3& p2, const V3& p3, float t) noexcept {
  const float t2 = t * t;
  const float t3 = t2 * t;
  return (p1 * 2.0f + (p2 - p0) * t +
          (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
          (p0 * -1.0f + p1 * 3.0f - p2 * 3.0f + p3) * t3) * 0.5f;
}

struct PartBBox {
  size_t part_idx = 0u;
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  V3 ctr{};
  bool ok = false;
};

bool is_lymph_part_name(const std::string& nm) noexcept {
  return nm.rfind("Lymph_", 0) == 0;
}

bool is_rigid_cortical_bone(const ProceduralBoneMesh& pt) noexcept {
  if (pt.positions.empty()) return false;
  if (pt.name.rfind("Organ_", 0) == 0 || pt.name.rfind("Vascular_", 0) == 0 ||
      pt.name.rfind("Muscles_", 0) == 0 || pt.name.rfind("Body_", 0) == 0 ||
      pt.name.rfind("Ligaments_", 0) == 0 || pt.name.rfind("Nerves_", 0) == 0 ||
      pt.name.rfind("Lymph_", 0) == 0 || pt.name.rfind("DriveSim_", 0) == 0 ||
      pt.name.rfind("Surgery_", 0) == 0) {
    return false;
  }
  return pt.material == BoneMaterialKind::CorticalBone ||
         pt.material == BoneMaterialKind::CostalCartilage ||
         pt.material == BoneMaterialKind::ArticularCartilage ||
         pt.material == BoneMaterialKind::IntervertebralDisc ||
         pt.material == BoneMaterialKind::PubicSymphysis;
}

struct BoneSpatialHash {
  static constexpr float kCell = 0.022f;
  struct Sample {
    V3 p;
    V3 n;
  };
  std::vector<Sample> pts;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;

  static int64_t key_of(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix + 4096) << 30) |
           (static_cast<int64_t>(iy + 4096) << 15) |
           static_cast<int64_t>(iz + 4096);
  }

  void build(const ProceduralSkeleton& skel) {
    pts.clear();
    grid.clear();
    for (const auto& pt : skel.parts) {
      if (!is_rigid_cortical_bone(pt)) continue;
      const size_t nv = pt.positions.size() / 3u;
      if (nv == 0u) continue;
      const bool has_n = (pt.normals.size() == nv * 3u);
      const size_t stride = std::max<size_t>(1u, nv / 900u);
      for (size_t i = 0; i < nv; i += stride) {
        Sample s{};
        s.p = {pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        s.n = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                    : V3{0.0f, 1.0f, 0.0f};
        const uint32_t idx = static_cast<uint32_t>(pts.size());
        pts.push_back(s);
        const int ix = static_cast<int>(std::floor(s.p.x / kCell));
        const int iy = static_cast<int>(std::floor(s.p.y / kCell));
        const int iz = static_cast<int>(std::floor(s.p.z / kCell));
        grid[key_of(ix, iy, iz)].push_back(idx);
      }
    }
  }

  bool nearest(const V3& p, float max_r, Sample& out_s, float& out_d) const {
    const int cx = static_cast<int>(std::floor(p.x / kCell));
    const int cy = static_cast<int>(std::floor(p.y / kCell));
    const int cz = static_cast<int>(std::floor(p.z / kCell));
    float best_d2 = max_r * max_r;
    bool found = false;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = grid.find(key_of(cx + dx, cy + dy, cz + dz));
          if (it == grid.end()) continue;
          for (uint32_t idx : it->second) {
            const Sample& s = pts[idx];
            const V3 d = p - s.p;
            const float d2 = dot3(d, d);
            if (d2 < best_d2) {
              best_d2 = d2;
              out_s = s;
              found = true;
            }
          }
        }
      }
    }
    if (found) out_d = std::sqrt(best_d2);
    return found;
  }

  bool push_outside_bones(V3& p, float min_clear_m) const {
    const int cx = static_cast<int>(std::floor(p.x / kCell));
    const int cy = static_cast<int>(std::floor(p.y / kCell));
    const int cz = static_cast<int>(std::floor(p.z / kCell));
    const float r2 = min_clear_m * min_clear_m;
    V3 acc_push{0.0f, 0.0f, 0.0f};
    float max_pen = 0.0f;
    V3 worst_n{0.0f, 0.0f, 1.0f};
    int hits = 0;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = grid.find(key_of(cx + dx, cy + dy, cz + dz));
          if (it == grid.end()) continue;
          for (uint32_t idx : it->second) {
            const Sample& s = pts[idx];
            const V3 diff = p - s.p;
            const float d2 = dot3(diff, diff);
            if (d2 >= r2) continue;
            const float signed_d = dot3(diff, s.n);
            const float pen = min_clear_m - signed_d;
            if (pen <= 0.0f) continue;
            V3 dir = (signed_d <= 0.0004f || d2 < 1e-9f) ? s.n : norm3(diff);
            acc_push = acc_push + dir * pen;
            if (pen > max_pen) {
              max_pen = pen;
              worst_n = dir;
            }
            ++hits;
          }
        }
      }
    }
    if (hits == 0) return false;
    V3 avg = acc_push * (1.0f / static_cast<float>(hits));
    if (len3(avg) < max_pen * 0.25f) {
      // Opposing bone walls cancelled out in a tight corridor (e.g. intercostal / intermetacarpal):
      // glide gently along worst_n + slight anterior/superior relief to exit the pinch without ping-pong!
      avg = norm3(worst_n + V3{0.0f, 0.15f, 0.35f}) * (max_pen * 0.70f);
    } else {
      avg = norm3(avg) * std::min(max_pen * 0.75f + 0.0003f, min_clear_m * 0.90f);
    }
    p = p + avg;
    return true;
  }
};

struct CtrlPt {
  V3 p{};
  float r = 0.0012f;
  uint8_t ja = 0u;
  uint8_t jb = 0u;
  float wa = 1.0f;
};

struct LymphMeshAccum {
  ProceduralBoneMesh mesh{};

  void init(const char* fma_id, const char* name, BoneMaterialKind mat, float hu) {
    mesh = {};
    mesh.fma_id = fma_id;
    mesh.name = name;
    mesh.material = mat;
    mesh.hounsfield_units = hu;
    mesh.represented_bone_count = 0u;
  }

  /// Appends a smooth C1 Catmull-Rom valved / beaded collecting lymphatic vessel with crisp
  /// periodic bicuspid lymphangion valve rings along its path (`morph=1, rig=1` fixed topology!).
  void append_beaded_vessel(
      const std::vector<CtrlPt>& ctrl,
      int samples,
      int radial_segs,
      BoneMaterialKind mat,
      float bead_amp,
      float valve_spacing_m,
      const BoneSpatialHash* bh,
      bool enforce_clear,
      size_t& push_counter) {
    if (ctrl.size() < 2u || samples < 3 || radial_segs < 5) return;
    const size_t nc = ctrl.size();
    std::vector<V3> spine(static_cast<size_t>(samples));
    std::vector<float> rad(static_cast<size_t>(samples));
    std::vector<uint8_t> j_a(static_cast<size_t>(samples));
    std::vector<uint8_t> j_b(static_cast<size_t>(samples));
    std::vector<float> w_a(static_cast<size_t>(samples));

    for (int i = 0; i < samples; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(samples - 1);
      const float sf = u * static_cast<float>(nc - 1u);
      const size_t seg = std::min(nc - 2u, static_cast<size_t>(std::floor(sf)));
      const float lt = sf - static_cast<float>(seg);
      const size_t i0 = (seg > 0u) ? (seg - 1u) : 0u;
      const size_t i1 = seg;
      const size_t i2 = seg + 1u;
      const size_t i3 = std::min(nc - 1u, seg + 2u);
      V3 q = catmull_rom(ctrl[i0].p, ctrl[i1].p, ctrl[i2].p, ctrl[i3].p, lt);
      const float r = ctrl[i1].r * (1.0f - lt) + ctrl[i2].r * lt;
      if (enforce_clear && bh) {
        const float clr = std::max(0.0038f, r + 0.0024f);
        for (int pass = 0; pass < 3; ++pass) {
          if (bh->push_outside_bones(q, clr)) {
            ++push_counter;
          } else {
            break;
          }
        }
      }
      spine[static_cast<size_t>(i)] = q;
      rad[static_cast<size_t>(i)] = r;
      const CtrlPt& src = (lt < 0.5f) ? ctrl[i1] : ctrl[i2];
      j_a[static_cast<size_t>(i)] = src.ja;
      j_b[static_cast<size_t>(i)] = src.jb;
      w_a[static_cast<size_t>(i)] = src.wa;
    }

    // Compute cumulative arc length for authentic physiological valve spacing (~10-20 mm)
    std::vector<float> arc(static_cast<size_t>(samples), 0.0f);
    for (int i = 1; i < samples; ++i) {
      arc[static_cast<size_t>(i)] = arc[static_cast<size_t>(i - 1)] +
                                    len3(spine[static_cast<size_t>(i)] - spine[static_cast<size_t>(i - 1)]);
    }
    const float inv_valv = 1.0f / std::max(0.005f, valve_spacing_m);
    for (int i = 0; i < samples; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(samples - 1);
      // Taper gently only at tips so beaded valve silhouette stays vivid along the full vessel
      const float end_env = std::clamp(std::min(t, 1.0f - t) * 8.0f, 0.0f, 1.0f);
      // Bicuspid valve pinch: sharp narrow constriction + rounded lymphangion chamber belly!
      const float phase = arc[static_cast<size_t>(i)] * inv_valv * kPi;
      const float chamber = std::pow(std::fabs(std::sin(phase)), 0.55f);
      const float bead = 1.0f + bead_amp * end_env * (chamber * 1.45f - 0.52f);
      rad[static_cast<size_t>(i)] = std::max(0.00048f, rad[static_cast<size_t>(i)] * bead);
    }

    // Parallel-transport Bishop frame for zero-twist smooth tubular sweep
    const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    V3 prev_t = norm3(spine[1] - spine[0]);
    V3 up = (std::fabs(prev_t.y) < 0.90f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
    V3 nrm = norm3(cross3(prev_t, up));
    V3 bin = norm3(cross3(prev_t, nrm));

    const uint8_t mat_u8 = static_cast<uint8_t>(mat);
    for (int i = 0; i < samples; ++i) {
      const V3 cur_t = (i == 0)
                           ? norm3(spine[1] - spine[0])
                           : ((i == samples - 1)
                                  ? norm3(spine[static_cast<size_t>(i)] - spine[static_cast<size_t>(i - 1)])
                                  : norm3(spine[static_cast<size_t>(i + 1)] - spine[static_cast<size_t>(i - 1)]));
      if (i > 0) {
        const V3 rot_ax = cross3(prev_t, cur_t);
        const float sin_a = len3(rot_ax);
        if (sin_a > 1e-5f) {
          const V3 k = rot_ax * (1.0f / sin_a);
          const float cos_a = std::clamp(dot3(prev_t, cur_t), -1.0f, 1.0f);
          auto rodrigues = [&](const V3& v) -> V3 {
            return v * cos_a + cross3(k, v) * sin_a + k * (dot3(k, v) * (1.0f - cos_a));
          };
          nrm = norm3(rodrigues(nrm));
          nrm = norm3(nrm - cur_t * dot3(nrm, cur_t));
          bin = norm3(cross3(cur_t, nrm));
        }
      }
      prev_t = cur_t;
      const float r = rad[static_cast<size_t>(i)];
      const uint8_t ja = j_a[static_cast<size_t>(i)];
      const uint8_t jb = j_b[static_cast<size_t>(i)];
      const float wa = w_a[static_cast<size_t>(i)];
      const auto f_oct = encode_oct_fiber_i8(cur_t.x, cur_t.y, cur_t.z);
      for (int s = 0; s < radial_segs; ++s) {
        const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(radial_segs);
        const V3 dir = norm3(nrm * std::cos(ang) + bin * std::sin(ang));
        V3 vp = spine[static_cast<size_t>(i)] + dir * r;
        if (enforce_clear && bh) {
          for (int pass = 0; pass < 4; ++pass) {
            if (!bh->push_outside_bones(vp, 0.0024f)) break;
          }
        }
        mesh.positions.push_back(vp.x);
        mesh.positions.push_back(vp.y);
        mesh.positions.push_back(vp.z);
        mesh.normals.push_back(dir.x);
        mesh.normals.push_back(dir.y);
        mesh.normals.push_back(dir.z);
        mesh.vertex_ao.push_back(234u);
        mesh.vertex_material.push_back(mat_u8);
        mesh.vertex_joint_id.push_back(ja);
        mesh.vertex_joint_id_b.push_back(jb);
        mesh.vertex_joint_w_a.push_back(wa);
        mesh.vertex_fiber_oct.push_back(f_oct[0]);
        mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
    }

    // Verified outward CCW triangle winding (cross(cur_t, radial_dir) matches +theta!)
    for (int i = 0; i < samples - 1; ++i) {
      for (int s = 0; s < radial_segs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % radial_segs);
        const uint32_t a = v_base + static_cast<uint32_t>(i * radial_segs + s);
        const uint32_t b = v_base + static_cast<uint32_t>(i * radial_segs) + sn;
        const uint32_t c = v_base + static_cast<uint32_t>((i + 1) * radial_segs + s);
        const uint32_t d = v_base + static_cast<uint32_t>((i + 1) * radial_segs) + sn;
        mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(d);
        mesh.indices.push_back(a); mesh.indices.push_back(d); mesh.indices.push_back(b);
      }
    }

    // End caps so every duct is watertight
    auto emit_cap = [&](int ring_idx, bool flip) {
      const uint32_t cap_c = static_cast<uint32_t>(mesh.positions.size() / 3u);
      const V3& cp = spine[static_cast<size_t>(ring_idx)];
      const V3 cn = (ring_idx == 0)
                        ? norm3(spine[0] - spine[1])
                        : norm3(spine[static_cast<size_t>(samples - 1)] - spine[static_cast<size_t>(samples - 2)]);
      const auto f_oct = encode_oct_fiber_i8(cn.x, cn.y, cn.z);
      mesh.positions.push_back(cp.x); mesh.positions.push_back(cp.y); mesh.positions.push_back(cp.z);
      mesh.normals.push_back(cn.x);   mesh.normals.push_back(cn.y);   mesh.normals.push_back(cn.z);
      mesh.vertex_ao.push_back(228u);
      mesh.vertex_material.push_back(mat_u8);
      mesh.vertex_joint_id.push_back(j_a[static_cast<size_t>(ring_idx)]);
      mesh.vertex_joint_id_b.push_back(j_b[static_cast<size_t>(ring_idx)]);
      mesh.vertex_joint_w_a.push_back(w_a[static_cast<size_t>(ring_idx)]);
      mesh.vertex_fiber_oct.push_back(f_oct[0]);
      mesh.vertex_fiber_oct.push_back(f_oct[1]);
      for (int s = 0; s < radial_segs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % radial_segs);
        const uint32_t a = v_base + static_cast<uint32_t>(ring_idx * radial_segs + s);
        const uint32_t b = v_base + static_cast<uint32_t>(ring_idx * radial_segs) + sn;
        if (flip) {
          mesh.indices.push_back(cap_c); mesh.indices.push_back(b); mesh.indices.push_back(a);
        } else {
          mesh.indices.push_back(cap_c); mesh.indices.push_back(a); mesh.indices.push_back(b);
        }
      }
    };
    emit_cap(0, false);
    emit_cap(samples - 1, true);
  }

  /// Appends an anatomically sculpted kidney-bean encapsulated lymph node (or lobulated MALT tonsil)
  /// with concave medial hilum, outward-verified smooth normals & baked bone clearance!
  void append_lymph_node(
      V3 ctr,
      const V3& long_axis,
      const V3& hilum_dir,
      float len_r,
      float wid_r,
      float thk_r,
      uint8_t ja,
      uint8_t jb,
      float wa,
      BoneMaterialKind mat,
      const BoneSpatialHash* bh,
      bool enforce_clear,
      size_t& push_counter,
      float lobule_amp = 0.0f) {
    if (enforce_clear && bh) {
      const float clr = std::max(0.0040f, std::max(wid_r, thk_r) + 0.0020f);
      for (int pass = 0; pass < 3; ++pass) {
        if (bh->push_outside_bones(ctr, clr)) {
          ++push_counter;
        } else {
          break;
        }
      }
    }

    constexpr int kLat = 7;
    constexpr int kLon = 10;
    const V3 ey = norm3(long_axis);
    V3 ex = hilum_dir - ey * dot3(hilum_dir, ey);
    if (len3(ex) < 0.15f) ex = cross3(ey, (std::fabs(ey.z) < 0.9f) ? V3{0.0f, 0.0f, 1.0f} : V3{1.0f, 0.0f, 0.0f});
    ex = norm3(ex);
    const V3 ez = norm3(cross3(ex, ey));

    const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    const uint8_t mat_u8 = static_cast<uint8_t>(mat);
    const auto f_oct = encode_oct_fiber_i8(ey.x, ey.y, ey.z);

    std::vector<V3> pts;
    pts.reserve(static_cast<size_t>(kLat + 1) * static_cast<size_t>(kLon));
    for (int i = 0; i <= kLat; ++i) {
      const float th = kPi * static_cast<float>(i) / static_cast<float>(kLat);
      const float st = std::sin(th);
      const float ct = std::cos(th);
      for (int j = 0; j < kLon; ++j) {
        const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kLon);
        const float cph = std::cos(ph);
        const float sph = std::sin(ph);
        // Concave hilum dimple along +ex, convex renal-bean arch on -ex + optional MALT crypt bossing
        const float hilum_dimple = (cph > 0.0f) ? (0.34f * std::pow(cph, 1.75f) * st * st) : 0.0f;
        const float bean_bend = -0.15f * (1.0f - ct * ct);
        const float crypt = (lobule_amp > 0.0f)
                                ? (1.0f + lobule_amp * std::sin(3.0f * ph) * std::sin(3.0f * th))
                                : 1.0f;
        const float lx = (st * cph * (1.0f - hilum_dimple) + bean_bend) * wid_r * crypt;
        const float ly = ct * len_r * crypt;
        const float lz = st * sph * thk_r * crypt;
        V3 vp = ctr + ex * lx + ey * ly + ez * lz;
        if (enforce_clear && bh) {
          for (int pass = 0; pass < 4; ++pass) {
            if (!bh->push_outside_bones(vp, 0.0024f)) break;
          }
        }
        pts.push_back(vp);
      }
    }

    const size_t nv = pts.size();
    std::vector<V3> nrms(nv, {0.0f, 0.0f, 0.0f});
    std::vector<uint32_t> tris;
    tris.reserve(static_cast<size_t>(kLat * kLon * 6));
    for (int i = 0; i < kLat; ++i) {
      for (int j = 0; j < kLon; ++j) {
        const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
        const uint32_t a = static_cast<uint32_t>(i * kLon + j);
        const uint32_t b = static_cast<uint32_t>(i * kLon) + jn;
        const uint32_t c = static_cast<uint32_t>((i + 1) * kLon + j);
        const uint32_t d = static_cast<uint32_t>((i + 1) * kLon) + jn;
        // Outward winding verified against +ex, +ey, +ez right-handed frame
        const uint32_t tri_pair[6] = {a, d, c, a, b, d};
        for (int t = 0; t < 2; ++t) {
          const uint32_t t0 = tri_pair[t * 3 + 0];
          const uint32_t t1 = tri_pair[t * 3 + 1];
          const uint32_t t2 = tri_pair[t * 3 + 2];
          const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
          nrms[t0] = nrms[t0] + fn;
          nrms[t1] = nrms[t1] + fn;
          nrms[t2] = nrms[t2] + fn;
          tris.push_back(v_base + t0);
          tris.push_back(v_base + t1);
          tris.push_back(v_base + t2);
        }
      }
    }

    for (size_t i = 0; i < nv; ++i) {
      const V3 vn = norm3(nrms[i]);
      mesh.positions.push_back(pts[i].x);
      mesh.positions.push_back(pts[i].y);
      mesh.positions.push_back(pts[i].z);
      mesh.normals.push_back(vn.x);
      mesh.normals.push_back(vn.y);
      mesh.normals.push_back(vn.z);
      mesh.vertex_ao.push_back(230u);
      mesh.vertex_material.push_back(mat_u8);
      mesh.vertex_joint_id.push_back(ja);
      mesh.vertex_joint_id_b.push_back(jb);
      mesh.vertex_joint_w_a.push_back(wa);
      mesh.vertex_fiber_oct.push_back(f_oct[0]);
      mesh.vertex_fiber_oct.push_back(f_oct[1]);
    }
    mesh.indices.insert(mesh.indices.end(), tris.begin(), tris.end());
  }

  /// Appends the saccular, multi-chambered retroperitoneal Cisterna Chyli ampulla (`ChyleLacteal`).
  void append_cisterna_chyli(
      const std::vector<V3>& ctrl,
      int samples,
      float base_r,
      float belly_r,
      uint8_t ja,
      uint8_t jb,
      float wa,
      const BoneSpatialHash* bh,
      bool enforce_clear,
      size_t& push_counter) {
    if (ctrl.size() < 2u || samples < 6) return;
    std::vector<CtrlPt> cps;
    cps.reserve(ctrl.size());
    for (size_t i = 0; i < ctrl.size(); ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(ctrl.size() - 1u);
      const float env = std::sin(kPi * std::clamp(t, 0.05f, 0.95f));
      const float r = base_r + (belly_r - base_r) * std::pow(env, 0.78f);
      cps.push_back({ctrl[i], r, ja, jb, wa});
    }
    append_beaded_vessel(cps, samples, 12, BoneMaterialKind::ChyleLacteal,
                         0.16f, 0.011f, bh, enforce_clear, push_counter);
  }
};

std::unordered_map<std::string, PartBBox> index_all_parts(const ProceduralSkeleton& skel) {
  std::unordered_map<std::string, PartBBox> pm;
  pm.reserve(skel.parts.size());
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (pt.positions.empty()) continue;
    PartBBox b{};
    b.part_idx = pi;
    const size_t nv = pt.positions.size() / 3u;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = pt.positions[i * 3u];
      const float y = pt.positions[i * 3u + 1u];
      const float z = pt.positions[i * 3u + 2u];
      b.bmin.x = std::min(b.bmin.x, x); b.bmax.x = std::max(b.bmax.x, x);
      b.bmin.y = std::min(b.bmin.y, y); b.bmax.y = std::max(b.bmax.y, y);
      b.bmin.z = std::min(b.bmin.z, z); b.bmax.z = std::max(b.bmax.z, z);
      sx += x; sy += y; sz += z;
    }
    b.ctr = {static_cast<float>(sx / static_cast<double>(nv)),
             static_cast<float>(sy / static_cast<double>(nv)),
             static_cast<float>(sz / static_cast<double>(nv))};
    b.ok = true;
    pm.emplace(pt.name, b);
  }
  return pm;
}

bool snap_to_part_vertex(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& name,
    const V3& target,
    float max_dist_m,
    V3& out_pt) {
  const auto it = pm.find(name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  const size_t stride = std::max<size_t>(1u, nv / 2500u);
  float best2 = max_dist_m * max_dist_m;
  bool hit = false;
  for (size_t i = 0; i < nv; i += stride) {
    const V3 v{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
    const float d2 = dot3(v - target, v - target);
    if (d2 < best2) {
      best2 = d2;
      out_pt = v;
      hit = true;
    }
  }
  return hit;
}

bool part_min_z_near_x(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& name,
    float x_ref,
    float half_dx,
    float& out_min_z) {
  const auto it = pm.find(name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  float min_z = 1e9f;
  bool hit = false;
  for (size_t i = 0; i < nv; ++i) {
    const float vx = pt.positions[i * 3u];
    const float vz = pt.positions[i * 3u + 2u];
    if (std::fabs(vx - x_ref) <= half_dx) {
      if (vz < min_z) min_z = vz;
      hit = true;
    }
  }
  if (hit) out_min_z = min_z;
  return hit;
}

float min_dist_between_parts_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b) {
  const size_t na = a.positions.size() / 3u;
  const size_t nb = b.positions.size() / 3u;
  if (na == 0u || nb == 0u) return 999.0f;
  const size_t sa = std::max<size_t>(1u, na / 2400u);
  const size_t sb = std::max<size_t>(1u, nb / 2400u);
  float best2 = 1e9f;
  for (size_t i = 0; i < na; i += sa) {
    const float ax = a.positions[i * 3u], ay = a.positions[i * 3u + 1u], az = a.positions[i * 3u + 2u];
    for (size_t j = 0; j < nb; j += sb) {
      const float dx = ax - b.positions[j * 3u];
      const float dy = ay - b.positions[j * 3u + 1u];
      const float dz = az - b.positions[j * 3u + 2u];
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
  }
  return std::sqrt(best2) * 1000.0f;
}

float min_dist_part_to_point_mm(const ProceduralBoneMesh& a, const V3& p) {
  const size_t na = a.positions.size() / 3u;
  if (na == 0u) return 999.0f;
  float best2 = 1e9f;
  for (size_t i = 0; i < na; ++i) {
    const float dx = a.positions[i * 3u] - p.x;
    const float dy = a.positions[i * 3u + 1u] - p.y;
    const float dz = a.positions[i * 3u + 2u] - p.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best2) best2 = d2;
  }
  return std::sqrt(best2) * 1000.0f;
}

}  // namespace

LymphaticSystemResult attach_lymphatic_system_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const LymphaticSystemOptions& opt) {
  LymphaticSystemResult res{};
  res.physio = physiology::evaluate_lymphatic_physiology(genome, opt.physio_in);

  // Remove any previous Phase 5C Lymph_* layers (and optionally stale Wave 8 Organ_LymphaticSystem
  // while preserving MRI Organ_LymphVenousConfluence Pirogoff venous angles!)
  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(), [&](const ProceduralBoneMesh& p) {
        if (is_lymph_part_name(p.name)) return true;
        if (opt.replace_wave8_placeholder && p.name == "Organ_LymphaticSystem") return true;
        return false;
      }),
      skel.parts.end());

  const auto pm = index_all_parts(skel);
  const auto rig = extract_ct_skeleton_rig(skel);

  const float h_sc = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15)) / 1.74f;
  const float sex_r = (genome.sex == BiologicalSex::Male) ? 1.05f : 1.00f;
  const float r_sc = std::sqrt(h_sc) * sex_r;
  const float n_sc = res.physio.node_scale_3d * r_sc;
  const float t_sc = res.physio.waldeyer_tonsil_scale_3d * r_sc;
  const float td_r = std::clamp(res.physio.thoracic_duct_diameter_mm * 0.0005f, 0.00125f, 0.0024f);

  BoneSpatialHash bh;
  if (opt.enforce_bone_clearance) {
    bh.build(skel);
  }
  const BoneSpatialHash* bh_ptr = opt.enforce_bone_clearance ? &bh : nullptr;

  auto get_bb = [&](const std::string& nm) -> const PartBBox* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  };
  auto vert_ant = [&](const std::string& nm, V3 fb) -> V3 {
    const PartBBox* b = get_bb(nm);
    return b ? V3{b->ctr.x, b->ctr.y, b->bmax.z + 0.0085f * h_sc} : fb;
  };
  auto hug_surface = [&](const std::string& part_nm, const V3& ref_c, const V3& q, float extra_m) -> V3 {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, part_nm, q, 0.048f * h_sc, sn)) {
      const V3 out_d = norm3(sn - ref_c);
      return sn + out_d * (extra_m * h_sc);
    }
    return q;
  };

  // Joint IDs for smooth 2-bone LBS rigging across all 20 RigJointIds
  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
  const uint8_t j_cv = static_cast<uint8_t>(RigJointId::Cervical);
  const uint8_t j_cr = static_cast<uint8_t>(RigJointId::Cranium);
  const uint8_t j_md = static_cast<uint8_t>(RigJointId::Mandible);

  // Live axial skeletal landmarks (Patient Left = +X, Patient Right = -X, Superior = +Y, Anterior = +Z)
  const PartBBox* bb_head  = get_bb("Head");
  const PartBBox* bb_jaw   = get_bb("Jaw");
  const PartBBox* bb_stern = get_bb("Sternum");
  const PartBBox* bb_sac   = get_bb("Sacrum");
  const PartBBox* bb_sym   = get_bb("PubicSymphysisFibrocartilage");

  const V3 head_c = bb_head ? bb_head->ctr : V3{0.0f, 0.655f * h_sc, 0.010f * h_sc};
  const V3 jaw_c  = bb_jaw  ? bb_jaw->ctr  : (head_c + V3{0.0f, -0.072f * h_sc, 0.044f * h_sc});
  const V3 stern_top = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmax.y, bb_stern->bmin.z}
                                : V3{0.0f, 0.410f * h_sc, 0.068f * h_sc};
  const V3 stern_bot = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmin.y, bb_stern->bmin.z}
                                : V3{0.0f, 0.255f * h_sc, 0.088f * h_sc};
  const V3 sac_c = bb_sac ? bb_sac->ctr : V3{0.0f, -0.038f * h_sc, -0.052f * h_sc};
  const V3 sym_c = bb_sym ? bb_sym->ctr : V3{0.0f, -0.058f * h_sc,  0.064f * h_sc};
  const V3 pelv_mid{0.5f * (sac_c.x + sym_c.x), 0.5f * (sac_c.y + sym_c.y), 0.5f * (sac_c.z + sym_c.z)};

  const V3 p_c2  = vert_ant("C2",  {0.0f, 0.542f * h_sc, -0.012f * h_sc});
  const V3 p_c4  = vert_ant("C4",  {0.0f, 0.506f * h_sc, -0.012f * h_sc});
  const V3 p_c6  = vert_ant("C6",  {0.0f, 0.474f * h_sc, -0.016f * h_sc});
  const V3 p_c7  = vert_ant("C7",  {0.0f, 0.456f * h_sc, -0.018f * h_sc});
  const V3 p_t2  = vert_ant("T2",  {0.0f, 0.414f * h_sc, -0.022f * h_sc});
  const V3 p_t5  = vert_ant("T5",  {0.0f, 0.342f * h_sc, -0.028f * h_sc});
  const V3 p_t8  = vert_ant("T8",  {0.0f, 0.268f * h_sc, -0.026f * h_sc});
  const V3 p_t12 = vert_ant("T12", {0.0f, 0.168f * h_sc, -0.014f * h_sc});
  const V3 p_l1  = vert_ant("L1",  {0.0f, 0.136f * h_sc, -0.008f * h_sc});
  const V3 p_l2  = vert_ant("L2",  {0.0f, 0.104f * h_sc, -0.004f * h_sc});
  const V3 p_l4  = vert_ant("L4",  {0.0f, 0.044f * h_sc, -0.002f * h_sc});

  // Locate EXACT Left (+X) and Right (-X) Pirogoff Venous Angles (IJV + SCV confluence)!
  V3 va_left {+0.028f * h_sc, stern_top.y + 0.014f * h_sc, stern_top.z - 0.020f * h_sc};
  V3 va_right{-0.028f * h_sc, stern_top.y + 0.014f * h_sc, stern_top.z - 0.020f * h_sc};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    V3& va = (si == 0) ? va_left : va_right;
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, (si == 0) ? "Clavicula_L" : "Clavicula_R", va.x, 0.022f * h_sc, cz)) {
      va.z = std::min(va.z, cz - 0.010f * h_sc);
    }
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, "Organ_LymphVenousConfluence", va, 0.045f * h_sc, sn)) {
      va = sn;
      res.bridged_live_pirogoff_veins = true;
    } else if (snap_to_part_vertex(skel, pm, "Vascular_Veins", va, 0.040f * h_sc, sn)) {
      va = sn;
      res.bridged_live_pirogoff_veins = true;
    }
    // Keep strictly on patient side
    if (s * va.x < 0.014f * h_sc) va.x = s * 0.026f * h_sc;
  }

  // Retroclavicular safe corridor hub for bilateral Subclavian Lymphatic Trunks (strictly posterior to clavicle!)
  std::array<V3, 2> subclav_hub{};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const PartBBox* bb_clav = get_bb(std::string("Clavicula") + suf);
    V3 h{s * 0.078f * h_sc,
         bb_clav ? (bb_clav->bmin.y - 0.008f * h_sc) : (stern_top.y + 0.008f * h_sc),
         bb_clav ? (bb_clav->ctr.z - 0.012f * h_sc) : (stern_top.z - 0.026f * h_sc)};
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, std::string("Clavicula") + suf, h.x, 0.024f * h_sc, cz)) {
      h.z = std::min(h.z, cz - 0.0085f * h_sc);
    }
    subclav_hub[static_cast<size_t>(si)] = h;
  }

  // Shared Cisterna Chyli & Right Lymphatic Duct anchors used across layers
  const V3 cis_bot = p_l2 + V3{-0.005f * h_sc, -0.010f * h_sc, 0.006f * h_sc};
  const V3 cis_mid = lerp3(p_l1, p_l2, 0.48f) + V3{-0.006f * h_sc, 0.0f, 0.008f * h_sc};
  const V3 cis_top = p_l1 + V3{-0.006f * h_sc,  0.018f * h_sc, 0.006f * h_sc};
  const V3 rd_root = va_right + V3{-0.008f * h_sc, -0.012f * h_sc, -0.005f * h_sc};
  const V3 td_t5_pt = p_t5 + V3{+0.002f * h_sc, 0.0f, 0.006f * h_sc};

  // Shared regional outflow targets so limb/pelvic/head layers connect seamlessly to central trunks!
  std::array<V3, 2> lumb_bot_anchor{
      p_l4 + V3{+0.018f * h_sc, 0.0f, 0.011f * h_sc},
      p_l4 + V3{-0.018f * h_sc, 0.0f, 0.011f * h_sc},
  };
  std::array<V3, 2> ext_iliac_anchor{
      V3{+0.068f * h_sc, pelv_mid.y + 0.010f * h_sc, pelv_mid.z + 0.032f * h_sc},
      V3{-0.068f * h_sc, pelv_mid.y + 0.010f * h_sc, pelv_mid.z + 0.032f * h_sc},
  };

  // View-mode layer masks
  const bool m_full = (opt.view_mode == LymphaticSystemViewMode::FullBody);
  const bool do_hn  = m_full || opt.view_mode == LymphaticSystemViewMode::HeadNeckWaldeyer;
  const bool do_td  = m_full || opt.view_mode == LymphaticSystemViewMode::ThoracicCentral ||
                      opt.view_mode == LymphaticSystemViewMode::HeadNeckWaldeyer ||
                      opt.view_mode == LymphaticSystemViewMode::Abdominopelvic;
  const bool do_med = m_full || opt.view_mode == LymphaticSystemViewMode::ThoracicCentral;
  const bool do_abd = m_full || opt.view_mode == LymphaticSystemViewMode::Abdominopelvic;
  const bool do_ul  = m_full || opt.view_mode == LymphaticSystemViewMode::UpperLimbAxillary;
  const bool do_ll  = m_full || opt.view_mode == LymphaticSystemViewMode::LowerLimbInguinal;

  // 6 individually pickable Phase 5C lymphatic layer meshes (all prefixed `Lymph_` for WebGL2 toggle!)
  LymphMeshAccum acc_hn, acc_td, acc_med, acc_abd, acc_ul, acc_ll;
  acc_hn.init("FMA5031",  "Lymph_HeadNeckWaldeyer",         BoneMaterialKind::LymphaticVessel, 18.0f);
  acc_td.init("FMA5031",  "Lymph_ThoracicDuctCentral",      BoneMaterialKind::LymphaticVessel, 15.0f);
  acc_med.init("FMA12767","Lymph_MediastinalThoracic",      BoneMaterialKind::LymphNode,       28.0f);
  acc_abd.init("FMA12792","Lymph_AbdominopelvicMesenteric", BoneMaterialKind::LymphNode,       26.0f);
  acc_ul.init("FMA14166", "Lymph_UpperLimbAxillary",        BoneMaterialKind::LymphaticVessel, 20.0f);
  acc_ll.init("FMA44225", "Lymph_LowerLimbInguinal",        BoneMaterialKind::LymphaticVessel, 20.0f);

  // Helper to emit a connected chain of kidney-bean lymph nodes + beaded collecting trunk into drain target
  auto emit_node_chain = [&](LymphMeshAccum& acc,
                             const std::vector<V3>& pts,
                             const V3& hilum_dir,
                             float r_len, float r_wid, float r_thk,
                             float duct_r,
                             uint8_t ja, uint8_t jb, float wa,
                             const V3& drain_target,
                             BoneMaterialKind duct_mat = BoneMaterialKind::LymphaticVessel,
                             bool enforce_clear = true) {
    if (pts.empty()) return;
    std::vector<CtrlPt> path;
    path.reserve(pts.size() + 1u);
    for (size_t i = 0; i < pts.size(); ++i) {
      const V3 ax = (pts.size() > 1u)
                        ? ((i == 0u) ? (pts[1] - pts[0])
                                     : ((i + 1u == pts.size()) ? (pts[i] - pts[i - 1u])
                                                               : (pts[i + 1u] - pts[i - 1u])))
                        : (drain_target - pts[0]);
      acc.append_lymph_node(pts[i], ax, hilum_dir,
                            r_len * n_sc, r_wid * n_sc, r_thk * n_sc,
                            ja, jb, wa, BoneMaterialKind::LymphNode,
                            bh_ptr, enforce_clear, res.bone_clearance_pushes);
      ++res.lymph_nodes_built;
      const float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, pts.size()));
      path.push_back({pts[i], duct_r * (0.92f + 0.22f * t), ja, jb, wa});
    }
    path.push_back({drain_target, duct_r * 1.15f, ja, jb, wa});
    const int n_samp = std::max(8, static_cast<int>(path.size()) * 5);
    acc.append_beaded_vessel(path, n_samp, 7, duct_mat, 0.16f, 0.012f,
                             bh_ptr, enforce_clear, res.bone_clearance_pushes);
    ++res.collecting_vessels_built;
  };

  // ================================================================================================
  // LAYER 1: `Lymph_ThoracicDuctCentral` — Cisterna Chyli, Thoracic Duct (T5 crossover), Right Duct
  // ================================================================================================
  if (do_td) {
    const float chyle_sw = 1.0f + 0.18f * opt.physio_in.prandial_state_01;
    const BoneMaterialKind td_mat = (opt.include_chyle_lacteals && opt.physio_in.prandial_state_01 >= 0.35f)
                                        ? BoneMaterialKind::ChyleLacteal
                                        : BoneMaterialKind::LymphaticVessel;
    // 1A. Saccular Multi-Chambered Cisterna Chyli at L1-L2 (ChyleLacteal milky-celadon ampulla!)
    acc_td.append_cisterna_chyli(
        {cis_bot, lerp3(cis_bot, cis_mid, 0.5f), cis_mid, lerp3(cis_mid, cis_top, 0.5f), cis_top},
        20, td_r * 1.18f, 0.0052f * h_sc * chyle_sw,
        j_lu, j_th, 0.85f, bh_ptr, true, res.bone_clearance_pushes);
    ++res.collecting_vessels_built;

    // 1B. Thoracic Duct (~42 cm, right of T12-T6 -> oblique T5 left-crossover -> C7 arch -> Left Pirogoff!)
    const V3 arch_rise{va_left.x * 0.54f, p_c7.y + 0.004f * h_sc, va_left.z - 0.015f * h_sc};
    const V3 arch_peak{va_left.x * 0.78f, va_left.y + 0.024f * h_sc, va_left.z - 0.009f * h_sc};
    acc_td.append_beaded_vessel(
        {{cis_top,                                                    td_r * 1.24f, j_lu, j_th, 0.50f},
         {p_t12 + V3{-0.006f * h_sc, 0.0f, 0.005f * h_sc},            td_r * 1.16f, j_th, j_lu, 0.80f},
         {p_t8  + V3{-0.006f * h_sc, 0.0f, 0.005f * h_sc},            td_r * 1.08f, j_th, j_th, 1.00f},
         {td_t5_pt,                                                   td_r * 1.05f, j_th, j_th, 1.00f},
         {p_t2  + V3{+0.012f * h_sc, 0.0f, 0.006f * h_sc},            td_r * 1.05f, j_th, j_cv, 0.75f},
         {arch_rise,                                                  td_r * 1.08f, j_cv, j_th, 0.70f},
         {arch_peak,                                                  td_r * 1.12f, j_cv, j_th, 0.82f},
         {va_left,                                                    td_r * 1.20f, j_cv, j_th, 0.75f}},
        86, 9, td_mat, 0.24f, 0.018f, bh_ptr, true, res.bone_clearance_pushes);
    ++res.collecting_vessels_built;

    // 1C. Right Lymphatic Duct (~15 mm beaded conduit draining Right Jugular + Subclavian + Bronchomediastinal -> Right Pirogoff!)
    acc_td.append_beaded_vessel(
        {{rd_root,                                                           td_r * 0.84f, j_th, j_cv, 0.60f},
         {lerp3(rd_root, va_right, 0.50f) + V3{-0.002f * h_sc, 0.003f * h_sc, 0.0f}, td_r * 0.90f, j_cv, j_th, 0.65f},
         {va_right,                                                          td_r * 0.98f, j_cv, j_th, 0.75f}},
        18, 8, BoneMaterialKind::LymphaticVessel, 0.22f, 0.007f, bh_ptr, true, res.bone_clearance_pushes);
    ++res.collecting_vessels_built;

    // 1D. Left & Right Lumbar Trunks feeding Cisterna Chyli inferiorly + Terminal Thoracic-Duct Valve Ampulla Node
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 lb = lumb_bot_anchor[static_cast<size_t>(si)];
      acc_td.append_beaded_vessel(
          {{lb,                                                                    td_r * 0.82f, j_lu, j_pe, 0.75f},
           {lerp3(lb, cis_bot, 0.55f) + V3{s * 0.005f * h_sc, 0.0f, 0.004f * h_sc}, td_r * 0.92f, j_lu, j_lu, 1.00f},
           {cis_bot,                                                               td_r * 1.05f, j_lu, j_th, 0.85f}},
          16, 8, BoneMaterialKind::LymphaticVessel, 0.16f, 0.012f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;
    }
  }

  // ================================================================================================
  // LAYER 2: `Lymph_HeadNeckWaldeyer` — Waldeyer's Ring, Pericranial Collar, Robbins Levels I-VII,
  //          Left Virchow's Supraclavicular Sentinel Node & Bone-Hugging Craniofacial Collectors
  // ================================================================================================
  if (do_hn) {
    // 2A. Waldeyer's Pharyngeal Lymphatic Ring (Pharyngeal, Tubal, Palatine, Lingual tonsils — LymphoidMalt!)
    if (opt.include_waldeyer_malt) {
      const V3 phar_t = head_c + V3{0.0f, -0.050f * h_sc, 0.012f * h_sc};
      const V3 ling_t = jaw_c  + V3{0.0f,  0.008f * h_sc, -0.014f * h_sc};
      acc_hn.append_lymph_node(phar_t, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                               0.0082f * t_sc, 0.0052f * t_sc, 0.0044f * t_sc,
                               j_cr, j_cv, 0.85f, BoneMaterialKind::LymphoidMalt,
                               nullptr, false, res.bone_clearance_pushes, 0.14f);
      acc_hn.append_lymph_node(ling_t, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                               0.0095f * t_sc, 0.0048f * t_sc, 0.0045f * t_sc,
                               j_md, j_cv, 0.70f, BoneMaterialKind::LymphoidMalt,
                               nullptr, false, res.bone_clearance_pushes, 0.14f);
      res.malt_structures_built += 2u;

      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const V3 tub_t = phar_t + V3{s * 0.012f * h_sc, -0.006f * h_sc,  0.002f * h_sc};
        const V3 pal_t = jaw_c  + V3{s * 0.017f * h_sc,  0.018f * h_sc, -0.012f * h_sc};
        acc_hn.append_lymph_node(tub_t, {0.0f, 1.0f, 0.0f}, {-s, 0.0f, 0.3f},
                                 0.0045f * t_sc, 0.0032f * t_sc, 0.0030f * t_sc,
                                 j_cr, j_cv, 0.85f, BoneMaterialKind::LymphoidMalt,
                                 nullptr, false, res.bone_clearance_pushes, 0.12f);
        acc_hn.append_lymph_node(pal_t, {0.0f, 1.0f, 0.0f}, {-s, 0.0f, 0.2f},
                                 0.0086f * t_sc, 0.0056f * t_sc, 0.0048f * t_sc,
                                 j_cr, j_md, 0.65f, BoneMaterialKind::LymphoidMalt,
                                 nullptr, false, res.bone_clearance_pushes, 0.16f);
        res.malt_structures_built += 2u;
        // Ring connecting Waldeyer tonsils -> Jugulodigastric (Level II) sentinel drainage!
        const V3 jd_node{s * 0.044f * h_sc, p_c2.y - 0.006f * h_sc, p_c2.z + 0.018f * h_sc};
        acc_hn.append_beaded_vessel(
            {{phar_t, 0.00075f * r_sc, j_cr, j_cv, 0.85f},
             {tub_t,  0.00080f * r_sc, j_cr, j_cv, 0.85f},
             {pal_t,  0.00090f * r_sc, j_cr, j_md, 0.70f},
             {ling_t, 0.00080f * r_sc, j_md, j_cv, 0.70f}},
            14, 6, BoneMaterialKind::LymphaticVessel, 0.13f, 0.009f, bh_ptr, true, res.bone_clearance_pushes);
        acc_hn.append_beaded_vessel(
            {{pal_t,   0.00085f * r_sc, j_cr, j_cv, 0.75f},
             {jd_node, 0.00100f * r_sc, j_cv, j_cr, 0.80f}},
            8, 6, BoneMaterialKind::LymphaticVessel, 0.13f, 0.009f, bh_ptr, true, res.bone_clearance_pushes);
        res.collecting_vessels_built += 2u;
      }
    }

    // 2B. Midline Anterior Compartment (Robbins Level IA Submental & Level VI Delphian/Pretracheal)
    // Curves gently along the left paratracheal groove into Left Pirogoff (no sharp triangular hairpin!)
    {
      const V3 subment = hug_surface("Jaw", jaw_c, jaw_c + V3{0.0f, -0.026f * h_sc, 0.026f * h_sc}, 0.0042f);
      const V3 delph   = p_c4 + V3{+0.003f * h_sc, -0.006f * h_sc, 0.030f * h_sc};
      const V3 pretr1  = p_c6 + V3{+0.010f * h_sc, -0.004f * h_sc, 0.026f * h_sc};
      const V3 pretr2  = lerp3(pretr1, va_left, 0.52f) + V3{+0.002f * h_sc, -0.002f * h_sc, 0.004f * h_sc};
      emit_node_chain(acc_hn, {subment, delph, pretr1, pretr2},
                      {0.0f, 0.0f, -1.0f}, 0.0050f, 0.0035f, 0.0028f,
                      td_r * 0.56f, j_cv, j_th, 0.82f, va_left);
    }

    // 2C. Bilateral Pericranial Collar + Robbins Neck Levels IB, II, III, IV, VA/VB (w/ Left Virchow Node!)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      const V3 va = (si == 0) ? va_left : va_right;

      // Pericranial collar (Occipital, Mastoid/Retroauricular, Parotid Preauricular, Submandibular IB)
      const V3 occ_n  = hug_surface("Head", head_c, head_c + V3{s * 0.032f * h_sc, -0.052f * h_sc, -0.084f * h_sc}, 0.0042f);
      const V3 mast_n = hug_surface("Head", head_c, head_c + V3{s * 0.064f * h_sc, -0.044f * h_sc, -0.022f * h_sc}, 0.0042f);
      const V3 par_n1 = hug_surface("Head", head_c, head_c + V3{s * 0.068f * h_sc, -0.034f * h_sc,  0.016f * h_sc}, 0.0042f);
      const V3 par_n2 = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.058f * h_sc,  0.010f * h_sc,  0.004f * h_sc}, 0.0045f);
      const V3 submd1 = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.028f * h_sc, -0.022f * h_sc,  0.018f * h_sc}, 0.0045f);
      const V3 submd2 = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.042f * h_sc, -0.018f * h_sc,  0.002f * h_sc}, 0.0045f);

      // Robbins Levels II (Jugulodigastric), III (Jugulo-omohyoid), IV (Lower Internal Jugular) -> Jugular Trunk -> Pirogoff!
      const V3 lvl2a{s * 0.042f * h_sc, p_c2.y - 0.004f * h_sc, p_c2.z + 0.016f * h_sc};  // Jugulodigastric (Kuttner)
      const V3 lvl2b{s * 0.040f * h_sc, p_c2.y - 0.024f * h_sc, p_c2.z + 0.015f * h_sc};
      const V3 lvl3a{s * 0.038f * h_sc, p_c4.y + 0.002f * h_sc, p_c4.z + 0.016f * h_sc};
      const V3 lvl3b{s * 0.036f * h_sc, p_c4.y - 0.018f * h_sc, p_c4.z + 0.016f * h_sc};  // Jugulo-omohyoid
      const V3 lvl4a{s * 0.034f * h_sc, p_c6.y + 0.004f * h_sc, p_c6.z + 0.018f * h_sc};
      const V3 lvl4b = va + V3{s * 0.007f * h_sc, 0.018f * h_sc, 0.000f};

      emit_node_chain(acc_hn, {lvl2a, lvl2b, lvl3a, lvl3b, lvl4a, lvl4b},
                      V3{-s, 0.0f, -0.35f}, 0.0066f, 0.0042f, 0.0033f,
                      td_r * 0.72f, j_cv, j_th, 0.85f, va);

      // Submandibular IB + Parotid -> Level II Jugulodigastric
      emit_node_chain(acc_hn, {submd1, submd2}, V3{-s, 0.2f, -0.4f}, 0.0058f, 0.0039f, 0.0030f,
                      td_r * 0.56f, j_md, j_cv, 0.55f, lvl2a);
      emit_node_chain(acc_hn, {par_n1, par_n2}, V3{-s, 0.0f, -0.3f}, 0.0056f, 0.0038f, 0.0029f,
                      td_r * 0.54f, j_cr, j_cv, 0.65f, lvl2a);

      // Robbins Level VA/VB Posterior Triangle (tucked tightly along cervical transverse processes -> Supraclavicular!)
      const V3 va_n1{s * 0.048f * h_sc, p_c2.y - 0.016f * h_sc, p_c2.z - 0.012f * h_sc};
      const V3 va_n2{s * 0.050f * h_sc, p_c4.y - 0.008f * h_sc, p_c4.z - 0.010f * h_sc};
      const V3 vb_n1{s * 0.050f * h_sc, p_c6.y - 0.002f * h_sc, p_c6.z - 0.004f * h_sc};
      const V3 supraclav_n = va + V3{s * 0.022f * h_sc, 0.014f * h_sc, -0.002f * h_sc};  // Left = Virchow's Node!
      emit_node_chain(acc_hn, {occ_n, mast_n, va_n1, va_n2, vb_n1},
                      V3{-s, 0.0f, 0.2f}, 0.0054f, 0.0037f, 0.0029f,
                      td_r * 0.55f, j_cv, j_th, 0.78f, supraclav_n);

      const float virch_mult = (si == 0) ? 1.24f : 1.00f;  // Left Virchow sentinel prominence!
      acc_hn.append_lymph_node(supraclav_n, {s, -0.25f, 0.0f}, {0.0f, -0.4f, -0.9f},
                               0.0068f * virch_mult * n_sc, 0.0046f * virch_mult * n_sc, 0.0036f * virch_mult * n_sc,
                               j_cv, j_th, 0.68f, BoneMaterialKind::LymphNode,
                               bh_ptr, true, res.bone_clearance_pushes);
      ++res.lymph_nodes_built;
      acc_hn.append_beaded_vessel(
          {{supraclav_n, td_r * 0.64f, j_cv, j_th, 0.68f},
           {va + V3{s * 0.006f * h_sc, 0.006f * h_sc, -0.002f * h_sc}, td_r * 0.72f, j_cv, j_th, 0.74f},
           {va, td_r * 0.78f, j_cv, j_th, 0.75f}},
          12, 7, BoneMaterialKind::LymphaticVessel, 0.20f, 0.010f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;

      // Dense Bone-Hugging Scalp & Facial Superficial Collectors (tightly contouring Head & Jaw!)
      const V3 fr_top = hug_surface("Head", head_c, head_c + V3{s * 0.022f * h_sc, 0.088f * h_sc, 0.056f * h_sc}, 0.0034f);
      const V3 fr_mid = hug_surface("Head", head_c, head_c + V3{s * 0.056f * h_sc, 0.044f * h_sc, 0.050f * h_sc}, 0.0034f);
      const V3 fr_zyg = hug_surface("Head", head_c, head_c + V3{s * 0.070f * h_sc, -0.004f * h_sc, 0.030f * h_sc}, 0.0036f);
      acc_hn.append_beaded_vessel(
          {{fr_top, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
           {fr_mid, 0.00074f * r_sc, j_cr, j_cr, 1.0f},
           {fr_zyg, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
           {par_n1, 0.00086f * r_sc, j_cr, j_cv, 0.85f}},
          22, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);

      const V3 par_vtx = hug_surface("Head", head_c, head_c + V3{s * 0.024f * h_sc, 0.095f * h_sc, -0.018f * h_sc}, 0.0034f);
      const V3 par_lat = hug_surface("Head", head_c, head_c + V3{s * 0.066f * h_sc, 0.035f * h_sc, -0.034f * h_sc}, 0.0034f);
      acc_hn.append_beaded_vessel(
          {{par_vtx, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
           {par_lat, 0.00076f * r_sc, j_cr, j_cr, 1.0f},
           {mast_n,  0.00084f * r_sc, j_cr, j_cv, 0.85f}},
          20, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);

      const V3 occ_top = hug_surface("Head", head_c, head_c + V3{s * 0.018f * h_sc, 0.050f * h_sc, -0.086f * h_sc}, 0.0034f);
      const V3 occ_mid = hug_surface("Head", head_c, head_c + V3{s * 0.030f * h_sc, -0.006f * h_sc, -0.094f * h_sc}, 0.0034f);
      acc_hn.append_beaded_vessel(
          {{occ_top, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
           {occ_mid, 0.00076f * r_sc, j_cr, j_cr, 1.0f},
           {occ_n,   0.00084f * r_sc, j_cr, j_cv, 0.80f}},
          18, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);

      // Facial collector hugging actual maxilla/malar/mandible contour smoothly into Submandibular IB!
      const V3 fac_nas = hug_surface("Head", head_c, head_c + V3{s * 0.014f * h_sc, -0.018f * h_sc, 0.068f * h_sc}, 0.0034f);
      const V3 fac_max = hug_surface("Head", head_c, head_c + V3{s * 0.032f * h_sc, -0.038f * h_sc, 0.058f * h_sc}, 0.0036f);
      const V3 fac_jaw = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.036f * h_sc,  0.004f * h_sc, 0.022f * h_sc}, 0.0038f);
      const V3 fac_inf = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.032f * h_sc, -0.014f * h_sc, 0.016f * h_sc}, 0.0040f);
      acc_hn.append_beaded_vessel(
          {{fac_nas, 0.00066f * r_sc, j_cr, j_cr, 1.0f},
           {fac_max, 0.00074f * r_sc, j_cr, j_md, 0.75f},
           {fac_jaw, 0.00080f * r_sc, j_md, j_md, 1.0f},
           {fac_inf, 0.00084f * r_sc, j_md, j_cv, 0.65f},
           {submd1,  0.00088f * r_sc, j_md, j_cv, 0.60f}},
          20, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.010f, bh_ptr, true, res.bone_clearance_pushes);
      res.collecting_vessels_built += 4u;
    }
  }

  // ================================================================================================
  // LAYER 3: `Lymph_MediastinalThoracic` — IASLC Stations 2-11, Subcarinal, Hilar, Parasternal
  //          (Internal Mammary 1st-6th ICS), Posterior Intercostals & Diaphragmatic Phrenic Chains
  // ================================================================================================
  if (do_med) {
    // 3A. IASLC Paratracheal (2/4), Aortopulmonary (5/6), Pulmonary Hilar (10) & Interlobar (11)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 drain = (si == 0) ? va_left : rd_root;
      V3 hilum_p{s * 0.042f * h_sc, p_t5.y - 0.012f * h_sc, p_t5.z + 0.036f * h_sc};
      const char* lung_nm = (si == 0) ? "Organ_LungLeftLobes" : "Organ_LungRightLobes";
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, lung_nm, hilum_p, 0.045f * h_sc, sn)) {
        hilum_p = lerp3(hilum_p, sn, 0.68f);
        res.bridged_live_lungs_hilum = true;
      }
      const V3 interlob = hilum_p + V3{s * 0.014f * h_sc, -0.012f * h_sc, 0.004f * h_sc};  // Station 11
      const V3 st10     = hilum_p;                                                            // Station 10 Hilar
      const V3 st4      = lerp3(st10, V3{s * 0.019f * h_sc, p_t2.y + 0.008f * h_sc, p_t2.z + 0.026f * h_sc}, 0.45f);
      const V3 st2      = V3{s * 0.018f * h_sc, p_t2.y + 0.014f * h_sc, p_t2.z + 0.025f * h_sc};
      emit_node_chain(acc_med, {interlob, st10, st4, st2},
                      V3{-s, 0.0f, -0.35f}, 0.0066f, 0.0044f, 0.0035f,
                      td_r * 0.68f, j_th, j_th, 1.0f, drain);
    }

    // 3B. IASLC Station 7 Subcarinal Cluster + Station 8/9 Paraesophageal -> Thoracic Duct (T5)
    {
      const V3 sc_l{+0.009f * h_sc, p_t5.y - 0.012f * h_sc, p_t5.z + 0.028f * h_sc};
      const V3 sc_m{ 0.000f,        p_t5.y - 0.018f * h_sc, p_t5.z + 0.025f * h_sc};
      const V3 sc_r{-0.009f * h_sc, p_t5.y - 0.012f * h_sc, p_t5.z + 0.028f * h_sc};
      const V3 st8 {+0.004f * h_sc, p_t8.y + 0.006f * h_sc, p_t8.z + 0.018f * h_sc};
      emit_node_chain(acc_med, {st8, sc_m, sc_l}, {0.0f, 0.0f, -1.0f},
                      0.0068f, 0.0046f, 0.0035f, td_r * 0.64f, j_th, j_th, 1.0f, td_t5_pt);
      acc_med.append_lymph_node(sc_r, {1.0f, 0.2f, 0.0f}, {0.0f, 0.0f, -1.0f},
                                0.0065f * n_sc, 0.0044f * n_sc, 0.0034f * n_sc,
                                j_th, j_th, 1.0f, BoneMaterialKind::LymphNode,
                                bh_ptr, true, res.bone_clearance_pushes);
      ++res.lymph_nodes_built;
      acc_med.append_beaded_vessel(
          {{sc_r, td_r * 0.58f, j_th, j_th, 1.0f},
           {sc_m, td_r * 0.62f, j_th, j_th, 1.0f},
           {td_t5_pt, td_r * 0.68f, j_th, j_th, 1.0f}},
          10, 7, BoneMaterialKind::LymphaticVessel, 0.14f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;
    }

    // 3C. Bilateral Parasternal (Internal Mammary, 1st-5th ICS) & Anterior Diaphragmatic Chains
    //     (Critical medial mammary drainage behind costal cartilages -> Bronchomediastinal Trunk -> Pirogoff!)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 drain = (si == 0) ? va_left : rd_root;
      std::vector<V3> ps_nodes;
      for (int k = 0; k < 5; ++k) {
        const float t = static_cast<float>(k) / 4.0f;  // 0 = 5th ICS/diaphragmatic, 1 = 1st ICS
        V3 q = lerp3(stern_bot, stern_top, 0.05f + 0.88f * t);
        q.x = s * (0.024f + 0.004f * (1.0f - t)) * h_sc;
        q.z -= 0.013f * h_sc;  // Strictly posterior to sternum & costal cartilages!
        ps_nodes.push_back(q);
      }
      // Anchor inferior diaphragmatic phrenic node to live Organ_Diaphragm when present
      V3 diaph_n = ps_nodes.front() + V3{s * 0.018f * h_sc, -0.028f * h_sc, -0.008f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Diaphragm", diaph_n, 0.045f * h_sc, sn)) {
        diaph_n = lerp3(diaph_n, sn, 0.65f);
      }
      std::vector<V3> full_ps;
      full_ps.push_back(diaph_n);
      full_ps.insert(full_ps.end(), ps_nodes.begin(), ps_nodes.end());
      emit_node_chain(acc_med, full_ps, V3{-s, 0.0f, -0.6f},
                      0.0052f, 0.0036f, 0.0028f, td_r * 0.56f, j_th, j_th, 1.0f, drain);
    }

    // 3D. Posterior Intercostal Nodes (Ribs 4, 6, 8, 10) curving naturally along inner posterior rib arches -> Thoracic Duct!
    const std::array<const char*, 4> ic_t{"T4", "T6", "T8", "T10"};
    const std::array<int, 4> ic_r{4, 6, 8, 10};
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      for (size_t k = 0; k < ic_t.size(); ++k) {
        const V3 tv = vert_ant(ic_t[k], lerp3(p_t2, p_t12, 0.25f + 0.20f * static_cast<float>(k)));
        const std::string rib_nm = "Rib" + std::to_string(ic_r[k]) + suf;
        const V3 ic_n = tv + V3{s * 0.028f * h_sc, -0.002f * h_sc, -0.005f * h_sc};
        const V3 td_hit = tv + V3{(k == 0u ? +0.006f : -0.006f) * h_sc, 0.010f * h_sc, 0.005f * h_sc};
        // Follow curved inner costal groove of the actual posterior rib instead of a straight horizontal pin!
        V3 rib_post = tv + V3{s * 0.062f * h_sc, -0.014f * h_sc, -0.014f * h_sc};
        V3 rib_lat  = tv + V3{s * 0.092f * h_sc, -0.028f * h_sc,  0.012f * h_sc};
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, rib_nm, rib_post, 0.040f * h_sc, sn)) {
          rib_post = sn + V3{-s * 0.004f * h_sc, -0.004f * h_sc, 0.006f * h_sc};
        }
        if (snap_to_part_vertex(skel, pm, rib_nm, rib_lat, 0.045f * h_sc, sn)) {
          rib_lat = sn + V3{-s * 0.006f * h_sc, -0.005f * h_sc, 0.004f * h_sc};
        }
        acc_med.append_lymph_node(ic_n, {s, 0.25f, 0.1f}, {-s, 0.0f, 0.5f},
                                  0.0046f * n_sc, 0.0032f * n_sc, 0.0026f * n_sc,
                                  j_th, j_th, 1.0f, BoneMaterialKind::LymphNode,
                                  bh_ptr, true, res.bone_clearance_pushes);
        ++res.lymph_nodes_built;
        acc_med.append_beaded_vessel(
            {{rib_lat,  0.00062f * r_sc, j_th, j_th, 1.0f},
             {rib_post, 0.00070f * r_sc, j_th, j_th, 1.0f},
             {ic_n,     0.00078f * r_sc, j_th, j_th, 1.0f},
             {td_hit,   0.00086f * r_sc, j_th, j_th, 1.0f}},
            18, 6, BoneMaterialKind::LymphaticVessel, 0.20f, 0.012f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }
    }
  }

  // ================================================================================================
  // LAYER 4: `Lymph_AbdominopelvicMesenteric` — Celiac/Hepatic/Splenic, 3-Tier SMA Mesenteric
  //          Milky Lacteal Arcade, Peyer/Appendiceal GALT, IMA, Para-Aortic/Aortocaval (Renal &
  //          Gonadal direct drainage!) & Common/External/Internal Iliac + Obturator + Presacral
  // ================================================================================================
  if (do_abd) {
    // 4A. Celiac Trunk Cluster + Curved Hepatic Hilar (Porta Hepatis, -X) & Splenic Hilar (+X) Arches!
    const V3 celiac_c = p_t12 + V3{0.0f, -0.016f * h_sc, 0.028f * h_sc};
    V3 liver_hil = p_t12 + V3{-0.048f * h_sc, 0.004f * h_sc, 0.040f * h_sc};
    V3 spleen_hil = p_t12 + V3{+0.082f * h_sc, 0.006f * h_sc, 0.004f * h_sc};
    {
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Liver", liver_hil, 0.055f * h_sc, sn)) {
        liver_hil = lerp3(liver_hil, sn, 0.72f);
        res.bridged_live_spleen_liver = true;
      }
      if (snap_to_part_vertex(skel, pm, "Organ_Spleen", spleen_hil, 0.055f * h_sc, sn)) {
        spleen_hil = lerp3(spleen_hil, sn, 0.80f);
        res.bridged_live_spleen_liver = true;
      }
    }
    const V3 hep_mid = lerp3(liver_hil, celiac_c, 0.50f) + V3{0.0f, -0.010f * h_sc, 0.010f * h_sc};
    const V3 spl_mid = lerp3(spleen_hil, celiac_c, 0.48f) + V3{0.0f, -0.012f * h_sc, 0.014f * h_sc};
    emit_node_chain(acc_abd,
                    {liver_hil, hep_mid, celiac_c},
                    {0.0f, 0.0f, -1.0f}, 0.0066f, 0.0044f, 0.0035f,
                    td_r * 0.72f, j_lu, j_th, 0.65f, cis_top);
    emit_node_chain(acc_abd,
                    {spleen_hil, spl_mid, lerp3(spl_mid, celiac_c, 0.62f)},
                    {0.0f, 0.0f, -1.0f}, 0.0064f, 0.0043f, 0.0034f,
                    td_r * 0.68f, j_lu, j_th, 0.65f, celiac_c);

    // 4B. Superior Mesenteric (SMA) 3-Tier Lacteal Arcade + Interconnected Marginal Arcade Web -> Cisterna Chyli!
    const BoneMaterialKind lact_mat = opt.include_chyle_lacteals
                                          ? BoneMaterialKind::ChyleLacteal
                                          : BoneMaterialKind::LymphaticVessel;
    const V3 sma_root = p_l1 + V3{0.002f * h_sc, -0.006f * h_sc, 0.028f * h_sc};
    {
      const V3 sma_c1 = sma_root + V3{+0.008f * h_sc, -0.016f * h_sc, 0.010f * h_sc};
      const V3 sma_c2 = sma_root + V3{-0.008f * h_sc, -0.012f * h_sc, 0.008f * h_sc};
      emit_node_chain(acc_abd, {sma_c1, sma_c2, sma_root}, {0.0f, 0.0f, -1.0f},
                      0.0068f, 0.0046f, 0.0036f, td_r * 0.88f, j_lu, j_th, 0.80f, cis_mid, lact_mat);

      struct RaySpec { float dx; float dy; float dz; bool has_peyer; };
      const std::array<RaySpec, 6> rays = {{
          {+0.064f, -0.026f, 0.054f, false},  // Proximal jejunal (left upper)
          {+0.056f, -0.058f, 0.062f, false},  // Mid jejunal
          {+0.032f, -0.084f, 0.064f, true},   // Distal jejunal/ileal Peyer
          {+0.004f, -0.092f, 0.062f, true},   // Mid ileal Peyer
          {-0.034f, -0.086f, 0.058f, true},   // Terminal ileal Peyer
          {-0.062f, -0.068f, 0.048f, true},   // Ileocecal & Appendiceal GALT (Right Iliac Fossa, -X!)
      }};
      std::vector<CtrlPt> marginal_arcade;
      std::vector<CtrlPt> inter_arcade;
      for (const auto& ry : rays) {
        const V3 juxta = sma_root + V3{ry.dx * h_sc, ry.dy * h_sc, ry.dz * h_sc};
        const V3 inter = lerp3(juxta, sma_root, 0.48f) + V3{0.0f, 0.0f, 0.006f * h_sc};
        marginal_arcade.push_back({juxta, td_r * 0.48f, j_lu, j_pe, 0.72f});
        inter_arcade.push_back({inter, td_r * 0.54f, j_lu, j_pe, 0.78f});
        emit_node_chain(acc_abd, {juxta, inter}, {0.0f, 0.0f, -1.0f},
                        0.0052f, 0.0036f, 0.0029f, td_r * 0.62f, j_lu, j_pe, 0.72f, sma_root, lact_mat);
        if (opt.include_waldeyer_malt && ry.has_peyer) {
          const V3 peyer_p = juxta + V3{0.0f, -0.006f * h_sc, 0.005f * h_sc};
          acc_abd.append_lymph_node(peyer_p, {0.4f, 0.8f, 0.2f}, {0.0f, 0.0f, -1.0f},
                                    0.0068f * t_sc, 0.0036f * t_sc, 0.0024f * t_sc,
                                    j_lu, j_pe, 0.65f, BoneMaterialKind::LymphoidMalt,
                                    bh_ptr, true, res.bone_clearance_pushes, 0.10f);
          ++res.malt_structures_built;
        }
      }
      // Interconnecting 1st-tier & 2nd-tier marginal lacteal arcades (authentic mesenteric web!)
      acc_abd.append_beaded_vessel(marginal_arcade, 30, 6, lact_mat, 0.18f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);
      acc_abd.append_beaded_vessel(inter_arcade,    24, 6, lact_mat, 0.18f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);
      res.collecting_vessels_built += 2u;
    }

    // 4C. Inferior Mesenteric (IMA) & Left Paracolic Chain (Descending/Sigmoid Colon -> Left Para-Aortic!)
    {
      const V3 ima_r  = p_l4 + V3{+0.016f * h_sc, 0.028f * h_sc, 0.022f * h_sc};
      const V3 para_c1 = p_l4 + V3{+0.072f * h_sc, 0.036f * h_sc, 0.034f * h_sc};
      const V3 para_c2 = p_l4 + V3{+0.062f * h_sc, -0.014f * h_sc, 0.036f * h_sc};
      emit_node_chain(acc_abd, {para_c1, para_c2, ima_r}, {-0.8f, 0.0f, -0.5f},
                      0.0056f, 0.0038f, 0.0030f, td_r * 0.60f, j_lu, j_pe, 0.75f, cis_bot);
    }

    // 4D. Para-Aortic, Interaortocaval & Precaval Lumbar Columns (L4 -> L1 -> Cisterna Chyli)
    //     + Direct Renal Hilar & Gonadal (Testis/Ovary) Lymphatic Drainage!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      std::vector<V3> pa_nodes;
      for (int k = 0; k < 6; ++k) {
        const float t = static_cast<float>(k) / 5.0f;
        V3 q = lerp3(p_l4, p_l1, t) + V3{s * (0.018f + 0.004f * std::sin(kPi * t)) * h_sc, 0.0f, 0.011f * h_sc};
        pa_nodes.push_back(q);
      }
      lumb_bot_anchor[static_cast<size_t>(si)] = pa_nodes.front();
      emit_node_chain(acc_abd, pa_nodes, V3{-s, 0.0f, -0.4f},
                      0.0068f, 0.0045f, 0.0035f, td_r * 0.76f, j_lu, j_pe, 0.80f, cis_bot);

      // Renal Hilar nodes bridged directly to live Organ_Kidneys!
      V3 kid_h = lerp3(p_l1, p_l2, 0.5f) + V3{s * 0.048f * h_sc, (si == 0 ? 0.008f : -0.006f) * h_sc, 0.002f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Kidneys", kid_h, 0.050f * h_sc, sn)) {
        kid_h = lerp3(kid_h, sn, 0.76f);
        res.bridged_live_kidneys_pelvis = true;
      }
      emit_node_chain(acc_abd, {kid_h, lerp3(kid_h, pa_nodes[4], 0.52f)},
                      V3{-s, 0.0f, -0.3f}, 0.0056f, 0.0038f, 0.0030f,
                      td_r * 0.58f, j_lu, j_lu, 1.0f, pa_nodes[4]);

      // Gonadal lymphatic collectors ascending directly from pelvic brim/gonad to Para-Aortic L1-L2 (bypassing inguinal!)
      const V3 gon_start{s * 0.036f * h_sc, pelv_mid.y + 0.004f * h_sc, pelv_mid.z + 0.022f * h_sc};
      const V3 gon_mid  {s * 0.042f * h_sc, p_l4.y + 0.010f * h_sc,     p_l4.z + 0.018f * h_sc};
      acc_abd.append_beaded_vessel(
          {{gon_start, 0.00066f * r_sc, j_pe, j_lu, 0.70f},
           {gon_mid,   0.00074f * r_sc, j_lu, j_pe, 0.75f},
           {pa_nodes[4], 0.00084f * r_sc, j_lu, j_lu, 1.00f}},
          16, 6, BoneMaterialKind::LymphaticVessel, 0.14f, 0.014f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;
    }
    // Central Interaortocaval column (3 midline nodes between aorta & IVC!)
    emit_node_chain(acc_abd,
                    {p_l4 + V3{0.0f, 0.012f * h_sc, 0.014f * h_sc},
                     lerp3(p_l4, p_l2, 0.55f) + V3{0.0f, 0.0f, 0.015f * h_sc},
                     p_l2 + V3{0.0f, 0.002f * h_sc, 0.014f * h_sc}},
                    {0.0f, 0.0f, -1.0f}, 0.0064f, 0.0042f, 0.0033f,
                    td_r * 0.70f, j_lu, j_lu, 1.0f, cis_bot);

    // 4E. Bilateral Common Iliac, External Iliac, Internal Iliac (Hypogastric), Obturator & Presacral Basins!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 target = lumb_bot_anchor[static_cast<size_t>(si)];
      const V3 ei_ant{s * 0.068f * h_sc, pelv_mid.y + 0.010f * h_sc, pelv_mid.z + 0.032f * h_sc};
      const V3 ei_mid{s * 0.056f * h_sc, pelv_mid.y + 0.044f * h_sc, pelv_mid.z + 0.008f * h_sc};
      const V3 ci_mid{s * 0.040f * h_sc, lerp3(pelv_mid, p_l4, 0.52f).y, p_l4.z + 0.010f * h_sc};
      const V3 ci_sup{s * 0.026f * h_sc, lerp3(pelv_mid, p_l4, 0.78f).y, p_l4.z + 0.010f * h_sc};
      ext_iliac_anchor[static_cast<size_t>(si)] = ei_ant;

      emit_node_chain(acc_abd, {ei_ant, lerp3(ei_ant, ei_mid, 0.5f), ei_mid, ci_mid, ci_sup},
                      V3{-s, 0.0f, -0.35f}, 0.0068f, 0.0044f, 0.0034f,
                      td_r * 0.72f, j_pe, j_lu, 0.80f, target);

      // Internal Iliac + Obturator Sentinel Node + Paravesical Bridge to Live Bladder!
      V3 paraves{s * 0.026f * h_sc, sym_c.y + 0.022f * h_sc, sym_c.z - 0.024f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_UretersBladder", paraves, 0.045f * h_sc, sn)) {
        paraves = lerp3(paraves, sn, 0.74f);
        res.bridged_live_kidneys_pelvis = true;
      }
      const V3 obt_n{s * 0.048f * h_sc, pelv_mid.y - 0.004f * h_sc, pelv_mid.z + 0.010f * h_sc};  // Obturator sentinel!
      const V3 ii_n1{s * 0.036f * h_sc, pelv_mid.y + 0.018f * h_sc, pelv_mid.z - 0.014f * h_sc};
      const V3 ii_n2{s * 0.032f * h_sc, pelv_mid.y + 0.042f * h_sc, pelv_mid.z - 0.012f * h_sc};
      emit_node_chain(acc_abd, {paraves, obt_n, ii_n1, ii_n2},
                      V3{-s, 0.0f, 0.25f}, 0.0060f, 0.0041f, 0.0032f,
                      td_r * 0.62f, j_pe, j_pe, 1.0f, ci_mid);
    }
    // Presacral / Sacral Promontory cluster draining into Common Iliac
    emit_node_chain(acc_abd,
                    {sac_c + V3{0.0f, -0.010f * h_sc, 0.022f * h_sc},
                     sac_c + V3{0.0f,  0.022f * h_sc, 0.020f * h_sc},
                     sac_c + V3{0.0f,  0.052f * h_sc, 0.024f * h_sc}},
                    {0.0f, 0.0f, 1.0f}, 0.0056f, 0.0038f, 0.0030f,
                    td_r * 0.60f, j_pe, j_lu, 0.85f, lumb_bot_anchor[0]);
  }

  // ================================================================================================
  // LAYER 5: `Lymph_UpperLimbAxillary` — Bilateral Berg Levels I-III Axillary, Rotter's,
  //          Deltopectoral (Mohrenheim), Epitrochlear & Basilic/Cephalic/Deep/Palmar Collectors
  // ================================================================================================
  if (do_ul) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const V3 va = (si == 0) ? va_left : va_right;
      const V3 sc_hub = subclav_hub[static_cast<size_t>(si)];

      const uint8_t j_sh   = static_cast<uint8_t>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
      const uint8_t j_arm  = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const uint8_t j_fore = static_cast<uint8_t>((si == 0) ? RigJointId::ForearmL  : RigJointId::ForearmR);
      const uint8_t j_hand = static_cast<uint8_t>((si == 0) ? RigJointId::HandL     : RigJointId::HandR);

      const V3 p_sh{rig.joints[j_arm].pivot[0],  rig.joints[j_arm].pivot[1],  rig.joints[j_arm].pivot[2]};
      const V3 p_el{rig.joints[j_fore].pivot[0], rig.joints[j_fore].pivot[1], rig.joints[j_fore].pivot[2]};
      const V3 p_wr{rig.joints[j_hand].pivot[0], rig.joints[j_hand].pivot[1], rig.joints[j_hand].pivot[2]};

      const PartBBox* bb_hum = get_bb(std::string("Humerus") + suf);
      const PartBBox* bb_rad = get_bb(std::string("Radius") + suf);
      const PartBBox* bb_uln = get_bb(std::string("Ulna") + suf);
      const PartBBox* bb_hm1 = get_bb(std::string("HandMeta1") + suf);
      const PartBBox* bb_hm3 = get_bb(std::string("HandMeta3") + suf);
      const PartBBox* bb_hm5 = get_bb(std::string("HandMeta5") + suf);

      const V3 arm_down  = norm3(p_el - p_sh);
      const V3 fore_down = norm3(p_wr - p_el);
      const V3 arm_lat   = norm3(V3{s, 0.0f, 0.0f} - arm_down * dot3(V3{s, 0.0f, 0.0f}, arm_down));
      const V3 arm_ant   = norm3(cross3(arm_lat * s, arm_down));
      const V3 fore_lat  = norm3(V3{s, 0.0f, 0.0f} - fore_down * dot3(V3{s, 0.0f, 0.0f}, fore_down));
      const V3 fore_ant  = norm3(cross3(fore_lat * s, fore_down));

      // Axillary anatomical pocket just medial & inferior to glenohumeral head (clear of ribs & humerus!)
      const V3 ax_base = bb_hum
                             ? V3{(si == 0 ? bb_hum->bmin.x : bb_hum->bmax.x) - s * 0.014f * h_sc,
                                  bb_hum->bmax.y - 0.048f * h_sc,
                                  bb_hum->ctr.z + 0.010f * h_sc}
                             : (p_sh + V3{-s * 0.024f * h_sc, -0.036f * h_sc, 0.012f * h_sc});

      // Berg Level I: Anterior Pectoral (Sorgius breast sentinel!), Posterior Subscapular, Lateral Humeral
      const V3 ax_pec1 = ax_base + V3{-s * 0.012f * h_sc, -0.050f * h_sc,  0.032f * h_sc};  // Sorgius anterior pectoral
      const V3 ax_pec2 = ax_base + V3{-s * 0.008f * h_sc, -0.026f * h_sc,  0.026f * h_sc};
      const V3 ax_sub1 = ax_base + V3{-s * 0.006f * h_sc, -0.034f * h_sc, -0.016f * h_sc};  // Posterior subscapular
      const V3 ax_lat1 = ax_base + V3{ s * 0.004f * h_sc, -0.036f * h_sc,  0.004f * h_sc};  // Lateral humeral 1
      const V3 ax_lat2 = ax_base + V3{ s * 0.002f * h_sc, -0.012f * h_sc,  0.006f * h_sc};  // Lateral humeral 2

      // Berg Level II: Central Axillary + Interpectoral (Rotter's)
      const V3 ax_cen1 = ax_base + V3{-s * 0.016f * h_sc, -0.006f * h_sc,  0.014f * h_sc};
      const V3 ax_cen2 = ax_base + V3{-s * 0.026f * h_sc,  0.010f * h_sc,  0.010f * h_sc};
      const V3 ax_rot  = lerp3(ax_pec2, sc_hub, 0.45f) + V3{0.0f, 0.004f * h_sc, 0.018f * h_sc};

      // Berg Level III: Apical Axillary -> Retroclavicular Subclavian Lymphatic Trunk -> Pirogoff Angle!
      const V3 ax_api1 = lerp3(ax_cen2, sc_hub, 0.52f);
      const V3 ax_api2 = sc_hub;  // Strictly posterior to clavicle!

      emit_node_chain(acc_ul, {ax_lat1, ax_lat2, ax_cen1, ax_cen2, ax_api1, ax_api2},
                      V3{-s, 0.3f, 0.0f}, 0.0072f, 0.0048f, 0.0036f,
                      td_r * 0.74f, j_sh, j_th, 0.65f, va);
      emit_node_chain(acc_ul, {ax_pec1, ax_pec2, ax_rot},
                      V3{-s, 0.2f, -0.6f}, 0.0068f, 0.0045f, 0.0035f,
                      td_r * 0.64f, j_sh, j_th, 0.55f, ax_api1);
      emit_node_chain(acc_ul, {ax_sub1}, V3{-s, 0.2f, 0.6f},
                      0.0064f, 0.0042f, 0.0033f, td_r * 0.60f, j_sh, j_th, 0.60f, ax_cen1);

      // Deltopectoral (Infraclavicular / Mohrenheim) sentinel nodes along Cephalic groove -> Apical Level III!
      const V3 dp_n1 = p_sh + V3{-s * 0.006f * h_sc, -0.018f * h_sc, 0.030f * h_sc};
      const V3 dp_n2 = lerp3(dp_n1, sc_hub, 0.46f) + V3{0.0f, 0.004f * h_sc, 0.014f * h_sc};
      emit_node_chain(acc_ul, {dp_n1, dp_n2}, V3{-s, -0.2f, -0.7f},
                      0.0056f, 0.0038f, 0.0030f, td_r * 0.58f, j_sh, j_arm, 0.70f, ax_api2);

      // Epitrochlear (Supratrochlear) sentinel nodes (~35 mm proximal to medial humeral epicondyle!)
      const V3 epi_n1 = p_el - arm_down * (0.038f * h_sc) - arm_lat * (0.024f * h_sc) + arm_ant * (0.010f * h_sc);
      const V3 epi_n2 = p_el - arm_down * (0.054f * h_sc) - arm_lat * (0.022f * h_sc) + arm_ant * (0.009f * h_sc);
      emit_node_chain(acc_ul, {epi_n1, epi_n2}, arm_lat,
                      0.0054f, 0.0037f, 0.0029f, td_r * 0.56f, j_arm, j_fore, 0.80f, ax_lat1);

      // Hand axes (live metacarpals 1, 3, 5) — tightly tracking live Radius & Ulna borders!
      const V3 h_palm = norm3(fore_ant);
      const V3 h_dist = norm3(bb_hm3 ? (bb_hm3->ctr - p_wr) : fore_down);
      const V3 wr_rad = bb_rad ? V3{(si == 0 ? bb_rad->bmax.x : bb_rad->bmin.x) + s * 0.005f * h_sc, p_wr.y, p_wr.z + 0.005f * h_sc}
                               : (p_wr + fore_lat * (0.014f * h_sc) + fore_ant * (0.005f * h_sc));
      const V3 wr_uln = bb_uln ? V3{(si == 0 ? bb_uln->bmin.x : bb_uln->bmax.x) - s * 0.005f * h_sc, p_wr.y, p_wr.z + 0.004f * h_sc}
                               : (p_wr - fore_lat * (0.014f * h_sc) + fore_ant * (0.004f * h_sc));
      const V3 wr_mid = lerp3(wr_rad, wr_uln, 0.5f) + h_palm * (0.005f * h_sc);
      const V3 palm_arch = bb_hm3 ? (bb_hm3->ctr + h_palm * (0.007f * h_sc)) : (wr_mid + h_dist * (0.048f * h_sc));
      const V3 dors_arch = bb_hm3 ? (bb_hm3->ctr - h_palm * (0.008f * h_sc)) : (wr_mid + h_dist * (0.048f * h_sc) - h_palm * (0.014f * h_sc));

      // Suami Medial (Basilic) Superficial Bundle (tightly hugging medial Ulna/Humerus alongside Basilic Vein!)
      for (int bi = 0; bi < 2; ++bi) {
        const float off = (bi == 0 ? -0.002f : 0.004f) * h_sc;
        const V3 f_mid = lerp3(wr_uln, epi_n1, 0.50f) - fore_lat * (0.004f * h_sc) + fore_ant * (0.008f * h_sc + off);
        const V3 a_mid = lerp3(epi_n1, ax_lat1, 0.50f) - arm_lat * (0.004f * h_sc) + arm_ant * (0.006f * h_sc + off);
        acc_ul.append_beaded_vessel(
            {{palm_arch - fore_lat * (0.012f * h_sc), 0.00066f * r_sc, j_hand, j_hand, 1.0f},
             {wr_uln + h_palm * (off * 0.4f),         0.00074f * r_sc, j_hand, j_fore, 0.55f},
             {f_mid,                                  0.00080f * r_sc, j_fore, j_fore, 1.0f},
             {epi_n1 + arm_ant * (off * 0.5f),        0.00086f * r_sc, j_arm,  j_fore, 0.72f},
             {a_mid,                                  0.00092f * r_sc, j_arm,  j_arm,  1.0f},
             {ax_lat1,                                0.00102f * r_sc, j_sh,   j_arm,  0.65f}},
            44, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.015f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Suami Lateral (Cephalic) Superficial Bundle (tightly hugging lateral Radius/Humerus alongside Cephalic Vein!)
      {
        const V3 el_lat = p_el + arm_lat * (0.016f * h_sc) + arm_ant * (0.012f * h_sc);
        const V3 f_lat  = lerp3(wr_rad, el_lat, 0.50f) + fore_lat * (0.005f * h_sc) + fore_ant * (0.006f * h_sc);
        const V3 a_lat  = lerp3(el_lat, dp_n1, 0.50f) + arm_lat * (0.006f * h_sc) + arm_ant * (0.010f * h_sc);
        acc_ul.append_beaded_vessel(
            {{bb_hm1 ? (bb_hm1->ctr - h_palm * (0.007f * h_sc)) : (dors_arch + fore_lat * (0.018f * h_sc)),
              0.00068f * r_sc, j_hand, j_hand, 1.0f},
             {wr_rad, 0.00076f * r_sc, j_hand, j_fore, 0.55f},
             {f_lat,  0.00082f * r_sc, j_fore, j_fore, 1.0f},
             {el_lat, 0.00086f * r_sc, j_fore, j_arm,  0.50f},
             {a_lat,  0.00090f * r_sc, j_arm,  j_arm,  1.0f},
             {dp_n1,  0.00096f * r_sc, j_sh,   j_arm,  0.65f}},
            44, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.015f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Deep Brachial Collector (Deep palm -> Cubital fossa -> Medial arm -> Lateral Axillary)
      {
        const V3 cf_mid = p_el + fore_ant * (0.016f * h_sc);
        const V3 br_mid = lerp3(p_el, p_sh, 0.50f) - arm_lat * (0.016f * h_sc) + arm_ant * (0.006f * h_sc);
        acc_ul.append_beaded_vessel(
            {{palm_arch, 0.00066f * r_sc, j_hand, j_hand, 1.0f},
             {wr_mid,    0.00074f * r_sc, j_hand, j_fore, 0.55f},
             {lerp3(wr_mid, cf_mid, 0.50f) + fore_ant * (0.008f * h_sc), 0.00080f * r_sc, j_fore, j_fore, 1.0f},
             {cf_mid,    0.00086f * r_sc, j_fore, j_arm,  0.50f},
             {br_mid,    0.00092f * r_sc, j_arm,  j_arm,  1.0f},
             {ax_lat2,   0.00102f * r_sc, j_sh,   j_arm,  0.60f}},
            28, 6, BoneMaterialKind::LymphaticVessel, 0.15f, 0.015f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Dorsal & Palmar Hand Lymphatic Arch + 5 Digital Web Collectors (hug metacarpals & proximal phalanges!)
      acc_ul.append_beaded_vessel(
          {{bb_hm1 ? (bb_hm1->ctr - h_palm * (0.008f * h_sc)) : (dors_arch + fore_lat * (0.022f * h_sc)),
            0.00064f * r_sc, j_hand, j_hand, 1.0f},
           {dors_arch, 0.00068f * r_sc, j_hand, j_hand, 1.0f},
           {bb_hm5 ? (bb_hm5->ctr - h_palm * (0.008f * h_sc)) : (dors_arch - fore_lat * (0.022f * h_sc)),
            0.00064f * r_sc, j_hand, j_hand, 1.0f},
           {wr_uln - h_palm * (0.004f * h_sc), 0.00074f * r_sc, j_hand, j_fore, 0.60f}},
          16, 6, BoneMaterialKind::LymphaticVessel, 0.14f, 0.009f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;

      for (int d = 1; d <= 5; ++d) {
        const PartBBox* bm = get_bb("HandMeta" + std::to_string(d) + suf);
        const PartBBox* bp = get_bb("HandProxP" + std::to_string(d) + suf);
        const PartBBox* bd = get_bb("HandDistP" + std::to_string(d) + suf);
        const V3 p0 = (d <= 2) ? dors_arch : palm_arch;
        const V3 pm_pt = bm ? (bm->ctr - h_palm * (0.006f * h_sc)) : lerp3(p0, p0 + h_dist * (0.040f * h_sc), 0.4f);
        const V3 pp_pt = bp ? (bp->ctr - h_palm * (0.005f * h_sc)) : (pm_pt + h_dist * (0.032f * h_sc));
        const V3 pd_pt = bd ? (bd->ctr - h_palm * (0.004f * h_sc)) : (pp_pt + h_dist * (0.026f * h_sc));
        acc_ul.append_beaded_vessel(
            {{p0,    0.00062f * r_sc, j_hand, j_hand, 1.0f},
             {pm_pt, 0.00058f * r_sc, j_hand, j_hand, 1.0f},
             {pp_pt, 0.00054f * r_sc, j_hand, j_hand, 1.0f},
             {pd_pt, 0.00050f * r_sc, j_hand, j_hand, 1.0f}},
            12, 5, BoneMaterialKind::LymphaticVessel, 0.12f, 0.008f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }
    }
  }

  // ================================================================================================
  // LAYER 6: `Lymph_LowerLimbInguinal` — Bilateral Daseler 5-Zone Superficial Inguinal T-Cluster,
  //          Deep Inguinal + Node of Cloquet (Rosenmuller), Popliteal Fossa Cluster, Anteromedial
  //          Great Saphenous, Posterolateral Small Saphenous, Deep & Dorsal/Plantar Pedal Bundles
  // ================================================================================================
  if (do_ll) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const V3 ei_target = ext_iliac_anchor[static_cast<size_t>(si)];

      const uint8_t j_thg = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL    : RigJointId::ThighR);
      const uint8_t j_leg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_ft  = static_cast<uint8_t>((si == 0) ? RigJointId::FootL     : RigJointId::FootR);

      const V3 p_hp{rig.joints[j_thg].pivot[0], rig.joints[j_thg].pivot[1], rig.joints[j_thg].pivot[2]};
      const V3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
      const V3 p_ak{rig.joints[j_ft].pivot[0],  rig.joints[j_ft].pivot[1],  rig.joints[j_ft].pivot[2]};

      const PartBBox* bb_fem = get_bb(std::string("Femur") + suf);
      const PartBBox* bb_tib = get_bb(std::string("Tibia") + suf);
      const PartBBox* bb_fib = get_bb(std::string("Fibula") + suf);
      const PartBBox* bb_fm1 = get_bb(std::string("FootMeta1") + suf);
      const PartBBox* bb_fm3 = get_bb(std::string("FootMeta3") + suf);
      const PartBBox* bb_fm5 = get_bb(std::string("FootMeta5") + suf);

      // Femoral triangle apex just anterior-medial to proximal femur
      const V3 fem_tri = bb_fem
                             ? V3{bb_fem->ctr.x - s * 0.016f * h_sc,
                                  bb_fem->bmax.y - 0.032f * h_sc,
                                  bb_fem->bmax.z + 0.022f * h_sc}
                             : (p_hp + V3{-s * 0.014f * h_sc, -0.028f * h_sc, 0.042f * h_sc});

      // Daseler 5-Zone Superficial Inguinal T-Cluster (Horizontal + Vertical along Saphenofemoral Junction!)
      const V3 ing_slat = fem_tri + V3{ s * 0.028f * h_sc,  0.014f * h_sc,  0.008f * h_sc};  // Superolateral (flank/gluteal)
      const V3 ing_smed = fem_tri + V3{-s * 0.024f * h_sc,  0.006f * h_sc,  0.012f * h_sc};  // Superomedial (perineum/genitalia!)
      const V3 ing_cen  = fem_tri + V3{ 0.000f,            -0.004f * h_sc,  0.014f * h_sc};  // Central saphenofemoral
      const V3 ing_ilat = fem_tri + V3{ s * 0.012f * h_sc, -0.034f * h_sc,  0.010f * h_sc};  // Inferolateral
      const V3 ing_imed = fem_tri + V3{-s * 0.014f * h_sc, -0.056f * h_sc,  0.008f * h_sc};  // Inferomedial vertical

      // Deep Inguinal (3 nodes inside femoral sheath) topped by Node of Cloquet (Rosenmuller) -> External Iliac!
      const V3 ding_1   = fem_tri + V3{-s * 0.008f * h_sc, -0.024f * h_sc, -0.004f * h_sc};
      const V3 ding_2   = fem_tri + V3{-s * 0.006f * h_sc, -0.004f * h_sc, -0.002f * h_sc};
      const V3 cloquet  = lerp3(ding_2, ei_target, 0.52f) + V3{0.0f, 0.0f, 0.008f * h_sc};   // Node of Cloquet!

      emit_node_chain(acc_ll, {ing_imed, ing_cen, ding_2, cloquet},
                      V3{-s * 0.3f, 0.2f, -0.9f}, 0.0076f, 0.0050f, 0.0038f,
                      td_r * 0.72f, j_pe, j_thg, 0.65f, ei_target);
      emit_node_chain(acc_ll, {ing_slat}, V3{-s, 0.0f, -0.8f},
                      0.0068f, 0.0046f, 0.0034f, td_r * 0.58f, j_pe, j_thg, 0.75f, ing_cen);
      emit_node_chain(acc_ll, {ing_smed}, V3{ s, 0.0f, -0.8f},
                      0.0068f, 0.0046f, 0.0034f, td_r * 0.58f, j_pe, j_thg, 0.75f, ing_cen);
      emit_node_chain(acc_ll, {ing_ilat, ding_1}, V3{-s * 0.4f, 0.0f, -0.8f},
                      0.0066f, 0.0044f, 0.0034f, td_r * 0.60f, j_thg, j_pe, 0.60f, ding_2);

      // Popliteal Lymph Node Cluster (5 nodes nestled cleanly inside posterior popliteal fossa!)
      const V3 pop_c = p_kn + V3{0.0f, 0.008f * h_sc, -0.044f * h_sc};
      const V3 pop_n1 = pop_c + V3{-s * 0.008f * h_sc, -0.018f * h_sc, -0.002f * h_sc};
      const V3 pop_n2 = pop_c + V3{ s * 0.007f * h_sc, -0.004f * h_sc, -0.003f * h_sc};
      const V3 pop_n3 = pop_c + V3{-s * 0.006f * h_sc,  0.014f * h_sc, -0.002f * h_sc};
      const V3 pop_n4 = pop_c + V3{ s * 0.005f * h_sc,  0.028f * h_sc,  0.002f * h_sc};

      // Deep Femoral collector ascending from Popliteal Fossa through Hunter's adductor canal -> Deep Inguinal!
      const V3 hunter_mid = lerp3(p_kn, p_hp, 0.48f) + V3{-s * 0.022f * h_sc, 0.0f, 0.002f * h_sc};
      emit_node_chain(acc_ll, {pop_n1, pop_n2, pop_n3, pop_n4}, {0.0f, 0.0f, 1.0f},
                      0.0058f, 0.0040f, 0.0031f, td_r * 0.62f, j_leg, j_thg, 0.55f, hunter_mid);
      acc_ll.append_beaded_vessel(
          {{hunter_mid, td_r * 0.64f, j_thg, j_leg, 0.72f},
           {lerp3(hunter_mid, ding_1, 0.55f) + V3{-s * 0.008f * h_sc, 0.0f, 0.012f * h_sc}, td_r * 0.68f, j_thg, j_thg, 1.0f},
           {ding_1,     td_r * 0.72f, j_thg, j_pe,  0.65f}},
          18, 7, BoneMaterialKind::LymphaticVessel, 0.16f, 0.016f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;

      // Ankle & Foot landmarks
      const V3 med_mal = bb_tib
                             ? V3{(si == 0 ? bb_tib->bmin.x : bb_tib->bmax.x) - s * 0.008f * h_sc,
                                  p_ak.y + 0.006f * h_sc, p_ak.z + 0.016f * h_sc}
                             : (p_ak + V3{-s * 0.028f * h_sc, 0.006f * h_sc, 0.016f * h_sc});
      const V3 lat_mal = bb_fib
                             ? V3{(si == 0 ? bb_fib->bmax.x : bb_fib->bmin.x) + s * 0.008f * h_sc,
                                  p_ak.y + 0.002f * h_sc, p_ak.z - 0.016f * h_sc}
                             : (p_ak + V3{ s * 0.028f * h_sc, 0.002f * h_sc, -0.016f * h_sc});
      const V3 foot_m1 = bb_fm1 ? (bb_fm1->ctr + V3{0.0f, 0.010f * h_sc, 0.012f * h_sc})
                                : (p_ak + V3{-s * 0.022f * h_sc, -0.056f * h_sc, 0.118f * h_sc});
      const V3 foot_m3 = bb_fm3 ? (bb_fm3->ctr + V3{0.0f, 0.011f * h_sc, 0.010f * h_sc})
                                : (p_ak + V3{ 0.000f,            -0.054f * h_sc, 0.115f * h_sc});
      const V3 foot_m5 = bb_fm5 ? (bb_fm5->ctr + V3{0.0f, 0.010f * h_sc, 0.008f * h_sc})
                                : (p_ak + V3{ s * 0.028f * h_sc, -0.056f * h_sc, 0.100f * h_sc});

      // Suami Anteromedial (Great Saphenous) Superficial Bundle — tightly hugging medial Tibia/Femur
      // directly alongside the Great Saphenous Vein (zero midline thigh bow-out!)
      const float tib_med_x = bb_tib ? (si == 0 ? bb_tib->bmin.x : bb_tib->bmax.x) : (p_ak.x - s * 0.020f * h_sc);
      const float fem_med_x = bb_fem ? (si == 0 ? bb_fem->bmin.x : bb_fem->bmax.x) : (p_kn.x - s * 0.024f * h_sc);
      const float kn_med_x  = (si == 0) ? std::max(0.044f * h_sc, std::min(tib_med_x, fem_med_x) - 0.005f * h_sc)
                                        : std::min(-0.044f * h_sc, std::max(tib_med_x, fem_med_x) + 0.005f * h_sc);
      for (int bi = 0; bi < 3; ++bi) {
        const float bo = (static_cast<float>(bi) - 1.0f) * 0.0038f * h_sc;
        const V3 kn_med{kn_med_x, p_kn.y, p_kn.z - 0.008f * h_sc + bo};
        const V3 calf_m{lerp3(med_mal, kn_med, 0.50f).x - s * 0.004f * h_sc,
                        lerp3(med_mal, kn_med, 0.50f).y,
                        lerp3(med_mal, kn_med, 0.50f).z + 0.004f * h_sc + bo};
        const V3 th_med{lerp3(kn_med, ing_imed, 0.52f).x - s * 0.003f * h_sc,
                        lerp3(kn_med, ing_imed, 0.52f).y,
                        lerp3(kn_med, ing_imed, 0.52f).z + 0.010f * h_sc + bo};
        const V3 start_f = (bi == 0) ? foot_m1 : ((bi == 1) ? foot_m3 : lerp3(foot_m1, foot_m3, 0.5f));
        acc_ll.append_beaded_vessel(
            {{start_f,                               0.00068f * r_sc, j_ft,  j_ft,  1.0f},
             {med_mal + V3{0.0f, 0.0f, bo * 0.5f},   0.00078f * r_sc, j_ft,  j_leg, 0.55f},
             {calf_m,                                0.00084f * r_sc, j_leg, j_leg, 1.0f},
             {kn_med,                                0.00090f * r_sc, j_leg, j_thg, 0.50f},
             {th_med,                                0.00096f * r_sc, j_thg, j_thg, 1.0f},
             {ing_imed,                              0.00106f * r_sc, j_thg, j_pe,  0.55f}},
            56, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.018f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Suami Posterolateral (Small Saphenous) Bundle — hugs posterior calf midline directly alongside
      // Small Saphenous Vein into Popliteal Fossa (ZERO lateral bow outside Fibula!)
      const float calf_mid_x = 0.5f * (p_ak.x + p_kn.x);
      for (int bi = 0; bi < 2; ++bi) {
        const float bo = (bi == 0 ? -0.0035f : 0.0035f) * h_sc;
        const V3 achil_p{lerp3(lat_mal, V3{calf_mid_x, p_ak.y, p_ak.z}, 0.55f).x + bo,
                         p_ak.y + 0.048f * h_sc, p_ak.z - 0.024f * h_sc};
        const V3 calf_p1{calf_mid_x + bo, lerp3(p_ak, pop_n1, 0.42f).y, p_ak.z - 0.028f * h_sc};
        const V3 calf_p2{calf_mid_x + bo, lerp3(p_ak, pop_n1, 0.76f).y, p_kn.z - 0.042f * h_sc};
        acc_ll.append_beaded_vessel(
            {{foot_m5,  0.00066f * r_sc, j_ft,  j_ft,  1.0f},
             {lat_mal,  0.00076f * r_sc, j_ft,  j_leg, 0.55f},
             {achil_p,  0.00080f * r_sc, j_leg, j_leg, 1.0f},
             {calf_p1,  0.00084f * r_sc, j_leg, j_leg, 1.0f},
             {calf_p2,  0.00090f * r_sc, j_leg, j_leg, 1.0f},
             {pop_n1,   0.00098f * r_sc, j_leg, j_thg, 0.72f}},
            40, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.016f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Deep Anterior/Posterior Tibial Collector (Dorsal foot -> Anterior interosseous -> Popliteal!)
      {
        const V3 ant_shin = lerp3(p_ak, p_kn, 0.50f) + V3{s * 0.012f * h_sc, 0.0f, 0.020f * h_sc};
        const V3 pop_in   = p_kn + V3{s * 0.010f * h_sc, -0.036f * h_sc, -0.022f * h_sc};
        acc_ll.append_beaded_vessel(
            {{foot_m3,                                          0.00066f * r_sc, j_ft,  j_ft,  1.0f},
             {p_ak + V3{0.0f, 0.012f * h_sc, 0.024f * h_sc},   0.00074f * r_sc, j_ft,  j_leg, 0.55f},
             {ant_shin,                                         0.00080f * r_sc, j_leg, j_leg, 1.0f},
             {pop_in,                                           0.00086f * r_sc, j_leg, j_leg, 1.0f},
             {pop_n2,                                           0.00092f * r_sc, j_leg, j_thg, 0.72f}},
            28, 6, BoneMaterialKind::LymphaticVessel, 0.15f, 0.016f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Dorsal Pedal Lymphatic Arch + 5 Pedal Digital Web Collectors!
      acc_ll.append_beaded_vessel(
          {{foot_m1, 0.00066f * r_sc, j_ft, j_ft, 1.0f},
           {foot_m3, 0.00070f * r_sc, j_ft, j_ft, 1.0f},
           {foot_m5, 0.00066f * r_sc, j_ft, j_ft, 1.0f}},
          14, 6, BoneMaterialKind::LymphaticVessel, 0.14f, 0.009f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;

      for (int d = 1; d <= 5; ++d) {
        const PartBBox* bm = get_bb("FootMeta" + std::to_string(d) + suf);
        const PartBBox* bp = get_bb("FootProxP" + std::to_string(d) + suf);
        const V3 base_f = (d <= 2) ? foot_m1 : ((d == 3) ? foot_m3 : foot_m5);
        const V3 pm_pt = bm ? (bm->ctr + V3{0.0f, 0.009f * h_sc, 0.006f * h_sc}) : base_f;
        const V3 pp_pt = bp ? (bp->ctr + V3{0.0f, 0.008f * h_sc, 0.008f * h_sc}) : (pm_pt + V3{0.0f, -0.004f * h_sc, 0.036f * h_sc});
        acc_ll.append_beaded_vessel(
            {{base_f, 0.00062f * r_sc, j_ft, j_ft, 1.0f},
             {pm_pt,  0.00058f * r_sc, j_ft, j_ft, 1.0f},
             {pp_pt,  0.00052f * r_sc, j_ft, j_ft, 1.0f}},
            10, 5, BoneMaterialKind::LymphaticVessel, 0.12f, 0.008f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }
    }
  }

  // Finalize and attach all non-empty Phase 5C layers onto `skel`
  std::array<LymphMeshAccum*, 6> layers{&acc_hn, &acc_td, &acc_med, &acc_abd, &acc_ul, &acc_ll};
  for (auto* acc : layers) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    if (opt.enforce_bone_clearance && bh_ptr) {
      const size_t nv = acc->mesh.positions.size() / 3u;
      for (int pass = 0; pass < 6; ++pass) {
        for (size_t i = 0; i < nv; ++i) {
          if (i < acc->mesh.vertex_material.size() &&
              acc->mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt)) {
            continue;
          }
          V3 p{acc->mesh.positions[i * 3u], acc->mesh.positions[i * 3u + 1u], acc->mesh.positions[i * 3u + 2u]};
          if (bh_ptr->push_outside_bones(p, 0.0024f)) {
            acc->mesh.positions[i * 3u] = p.x;
            acc->mesh.positions[i * 3u + 1u] = p.y;
            acc->mesh.positions[i * 3u + 2u] = p.z;
            ++res.bone_clearance_pushes;
          }
        }
      }
    }
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(acc->mesh));
  }
  return res;
}

LymphaticSystemContinuityReport audit_lymphatic_system_continuity(
    const ProceduralSkeleton& skel) {
  LymphaticSystemContinuityReport rep{};
  const auto pm = index_all_parts(skel);

  auto find_part = [&](const char* nm) -> const ProceduralBoneMesh* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &skel.parts[it->second.part_idx] : nullptr;
  };

  for (const auto& pt : skel.parts) {
    if (is_lymph_part_name(pt.name) && !pt.positions.empty()) ++rep.lymph_layer_count;
  }

  const auto* td  = find_part("Lymph_ThoracicDuctCentral");
  const auto* med = find_part("Lymph_MediastinalThoracic");
  const auto* abd = find_part("Lymph_AbdominopelvicMesenteric");
  const auto* ul  = find_part("Lymph_UpperLimbAxillary");
  const auto* ll  = find_part("Lymph_LowerLimbInguinal");

  // 1. Thoracic Duct & Cisterna Chyli vertical spans
  if (td && !td->positions.empty()) {
    float ymin = 1e9f, ymax = -1e9f;
    float cmin = 1e9f, cmax = -1e9f;
    const size_t nv = td->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float y = td->positions[i * 3u + 1u];
      ymin = std::min(ymin, y);
      ymax = std::max(ymax, y);
      if (i < td->vertex_material.size() &&
          td->vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::ChyleLacteal)) {
        cmin = std::min(cmin, y);
        cmax = std::max(cmax, y);
      }
    }
    rep.thoracic_duct_span_mm = (ymax > ymin) ? (ymax - ymin) * 1000.0f : 0.0f;
    rep.cisterna_chyli_span_mm = (cmax > cmin) ? (cmax - cmin) * 1000.0f : 0.0f;

    // Left & Right Pirogoff venous angle gaps against MRI Organ_LymphVenousConfluence or Vascular_Veins!
    const auto* veins = find_part("Organ_LymphVenousConfluence");
    if (!veins) veins = find_part("Vascular_Veins");
    if (veins && !veins->positions.empty()) {
      const auto it_st = pm.find("Sternum");
      const float y_ref = (it_st != pm.end() && it_st->second.ok) ? (it_st->second.bmax.y + 0.014f) : 0.42f;
      const size_t nvv = veins->positions.size() / 3u;
      float best_l = 999.0f, best_r = 999.0f;
      for (size_t i = 0; i < nvv; i += std::max<size_t>(1u, nvv / 3000u)) {
        const V3 vp{veins->positions[i * 3u], veins->positions[i * 3u + 1u], veins->positions[i * 3u + 2u]};
        if (std::fabs(vp.y - y_ref) > 0.055f) continue;
        if (vp.x > 0.012f && vp.x < 0.055f) {
          best_l = std::min(best_l, min_dist_part_to_point_mm(*td, vp));
        } else if (vp.x < -0.012f && vp.x > -0.055f) {
          best_r = std::min(best_r, min_dist_part_to_point_mm(*td, vp));
        }
      }
      rep.left_pirogoff_gap_mm = best_l;
      rep.right_pirogoff_gap_mm = best_r;
    }
  }

  // 2. Extremity collector reach (hand & foot)
  if (ul) {
    if (const auto* hp = find_part("HandDistP3_L")) {
      rep.hand_collector_reach_gap_mm = min_dist_between_parts_mm(*ul, *hp);
    } else if (const auto* hm = find_part("HandMeta3_L")) {
      rep.hand_collector_reach_gap_mm = min_dist_between_parts_mm(*ul, *hm);
    }
  }
  if (ll) {
    if (const auto* fp = find_part("FootProxP1_L")) {
      rep.foot_collector_reach_gap_mm = min_dist_between_parts_mm(*ll, *fp);
    } else if (const auto* fm = find_part("FootMeta1_L")) {
      rep.foot_collector_reach_gap_mm = min_dist_between_parts_mm(*ll, *fm);
    }
  }

  // 3. Live Phase 4 organ hilum bridges
  if (med) {
    if (const auto* lg = find_part("Organ_LungLeftLobes")) {
      rep.lung_hilum_gap_mm = min_dist_between_parts_mm(*med, *lg);
    }
  }
  if (abd) {
    if (const auto* sp = find_part("Organ_Spleen")) {
      rep.spleen_hilum_gap_mm = min_dist_between_parts_mm(*abd, *sp);
    }
    if (const auto* kd = find_part("Organ_Kidneys")) {
      rep.kidney_hilum_gap_mm = min_dist_between_parts_mm(*abd, *kd);
    }
    if (const auto* bl = find_part("Organ_UretersBladder")) {
      rep.bladder_pelvic_gap_mm = min_dist_between_parts_mm(*abd, *bl);
    }
  }

  // 4. Cortical bone clearance check (exempting deep pharyngeal MALT tonsils inside oral/nasopharynx)
  BoneSpatialHash bh;
  bh.build(skel);
  for (const auto& pt : skel.parts) {
    if (!is_lymph_part_name(pt.name) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    const size_t stride = std::max<size_t>(1u, nv / 2400u);
    for (size_t i = 0; i < nv; i += stride) {
      if (i < pt.vertex_material.size() &&
          pt.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt)) {
        continue;
      }
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample ns{};
      float d = 0.0f;
      if (bh.nearest(p, 0.0020f, ns, d)) {
        if (dot3(p - ns.p, ns.n) < -0.0012f) {
          ++rep.bone_penetration_verts;
        }
      }
    }
  }

  rep.valid = (rep.lymph_layer_count >= 1u && rep.thoracic_duct_span_mm >= 300.0f);
  return rep;
}

}  // namespace bs::anatomy
