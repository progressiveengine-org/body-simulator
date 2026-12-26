// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared geometry primitives, thoracic/pelvic spatial hashes, diaphragm ceiling heightmap,
 * and organ-part classification predicates shared across `src/anatomy/viscera/`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy::viscera_detail {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  V3 operator+(const V3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a + (b - a) * t; }

inline V3 rotate_pt_axis(const V3& p, const V3& piv, const V3& ax, float rad) noexcept {
  const V3 k = norm3(ax);
  const V3 v = p - piv;
  const float c = std::cos(rad), s = std::sin(rad);
  return piv + v * c + cross3(k, v) * s + k * (dot3(k, v) * (1.0f - c));
}

inline bool is_thoracic_bone_part(const std::string& nm) noexcept {
  if (nm == "Sternum" || nm.rfind("CostalCartilage", 0) == 0) return true;
  if (nm.rfind("Rib", 0) == 0 || nm.rfind("Clavicula_", 0) == 0) return true;
  if (nm.size() >= 2u && (nm[0] == 'T' || nm[0] == 'L' || nm[0] == 'C') &&
      std::isdigit(static_cast<unsigned char>(nm[1]))) {
    return true;
  }
  return false;
}

inline bool is_cardiac_organ_part(const std::string& nm) noexcept {
  return nm.rfind("Organ_Heart", 0) == 0 || nm == "Organ_CoronaryVessels" ||
         nm == "Organ_GreatVessels" || nm == "Organ_Pericardium" ||
         nm == "Organ_CardiacConduction";
}

inline bool is_respiratory_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_LungRightLobes" || nm == "Organ_LungLeftLobes" ||
         nm == "Organ_TracheaLarynx" || nm == "Organ_BronchialTree" ||
         nm == "Organ_Diaphragm" || nm == "Organ_ParietalPleura";
}

inline bool is_pelvic_bone_part(const std::string& nm) noexcept {
  return nm == "Pelvis_L" || nm == "Pelvis_R" || nm == "Sacrum" ||
         nm == "CoccyxCo1ToCo4" || nm == "PubicSymphysisFibrocartilage";
}

inline bool is_hepatobiliary_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_Liver" || nm == "Organ_GallbladderBiliary" ||
         nm == "Organ_PortalHepaticVessels" || nm == "Organ_Pancreas" ||
         nm == "Organ_Spleen";
}

inline bool is_gastrointestinal_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_UpperGI" || nm == "Organ_SmallIntestine" ||
         nm == "Organ_LargeIntestine" || nm == "Organ_GiMesentery" ||
         nm == "Organ_GiVessels";
}

inline bool is_renal_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_Kidneys" || nm == "Organ_AdrenalGlands" ||
         nm == "Organ_UretersBladder" || nm == "Organ_RenalVessels";
}

inline bool is_cns_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_Cerebrum" || nm == "Organ_DeepBrainVentricles" ||
         nm == "Organ_CerebellumBrainstem" || nm == "Organ_CerebralVessels" ||
         nm == "Organ_MeningesDura" || nm == "Organ_SpinalCord";
}

inline bool is_endocrine_repro_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_EndocrineGlands" ||
         nm == "Organ_ReproductiveFemale" ||
         nm == "Organ_ReproductiveMale";
}

inline bool is_lymphatic_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_LymphaticSystem" ||
         nm == "Organ_LymphVenousConfluence";
}

struct MeshAccum {
  ProceduralBoneMesh mesh;
  void init(const char* fma, const char* name, BoneMaterialKind mat, float hu) {
    mesh.fma_id = fma;
    mesh.name = name;
    mesh.material = mat;
    mesh.hounsfield_units = hu;
    mesh.represented_bone_count = 0u;
  }
  void append_submesh(
      const std::vector<V3>& pts,
      const std::vector<uint32_t>& tris,
      const std::vector<uint8_t>& mat_v,
      const std::vector<uint8_t>& ao_v,
      const std::vector<uint8_t>& ja_v,
      const std::vector<uint8_t>& jb_v,
      const std::vector<float>& wa_v) {
    const size_t nv = pts.size();
    if (nv < 3u || tris.size() < 3u) return;
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
    for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
      const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      nrm[a] = nrm[a] + cr; nrm[b] = nrm[b] + cr; nrm[c] = nrm[c] + cr;
    }
    mesh.positions.reserve(mesh.positions.size() + nv * 3u);
    mesh.normals.reserve(mesh.normals.size() + nv * 3u);
    mesh.vertex_ao.reserve(mesh.vertex_ao.size() + nv);
    mesh.vertex_material.reserve(mesh.vertex_material.size() + nv);
    mesh.vertex_joint_id.reserve(mesh.vertex_joint_id.size() + nv);
    mesh.vertex_joint_id_b.reserve(mesh.vertex_joint_id_b.size() + nv);
    mesh.vertex_joint_w_a.reserve(mesh.vertex_joint_w_a.size() + nv);
    for (size_t i = 0; i < nv; ++i) {
      const V3 n = norm3(nrm[i]);
      mesh.positions.push_back(pts[i].x);
      mesh.positions.push_back(pts[i].y);
      mesh.positions.push_back(pts[i].z);
      mesh.normals.push_back(n.x);
      mesh.normals.push_back(n.y);
      mesh.normals.push_back(n.z);
      mesh.vertex_ao.push_back((i < ao_v.size()) ? ao_v[i] : 220u);
      mesh.vertex_material.push_back((i < mat_v.size()) ? mat_v[i] : static_cast<uint8_t>(mesh.material));
      mesh.vertex_joint_id.push_back((i < ja_v.size()) ? ja_v[i] : static_cast<uint8_t>(RigJointId::Thorax));
      mesh.vertex_joint_id_b.push_back((i < jb_v.size()) ? jb_v[i] : static_cast<uint8_t>(RigJointId::Thorax));
      mesh.vertex_joint_w_a.push_back((i < wa_v.size()) ? wa_v[i] : 0.5f);
    }
    mesh.indices.reserve(mesh.indices.size() + tris.size());
    for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
      const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
      if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
      mesh.indices.push_back(base + a);
      mesh.indices.push_back(base + b);
      mesh.indices.push_back(base + c);
    }
  }
};

/// Appends a smooth capped cylindrical tube along a polyline `path` with radius tapering `r0 -> r1`.
inline void append_tube_polyline(
    MeshAccum& acc,
    const std::vector<V3>& path,
    float r0,
    float r1,
    int segs,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_a,
    uint8_t j_b,
    float w_a) {
  if (path.size() < 2u || segs < 5) return;
  const size_t np = path.size();
  std::vector<V3> pts;
  std::vector<uint32_t> tris;
  pts.reserve(np * static_cast<size_t>(segs) + 2u);

  V3 prev_u{1.0f, 0.0f, 0.0f};
  for (size_t i = 0; i < np; ++i) {
    const V3 tang = (i == 0) ? norm3(path[1] - path[0])
                             : ((i + 1u == np) ? norm3(path[np - 1u] - path[np - 2u])
                                               : norm3(path[i + 1u] - path[i - 1u]));
    V3 ref = (std::fabs(tang.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
    V3 u = (i == 0) ? norm3(cross3(tang, ref)) : norm3(prev_u - tang * dot3(prev_u, tang));
    if (len3(u) < 0.2f) u = norm3(cross3(tang, ref));
    prev_u = u;
    const V3 v = norm3(cross3(tang, u));
    const float t = static_cast<float>(i) / static_cast<float>(np - 1u);
    const float r = r0 + (r1 - r0) * t;
    for (int s = 0; s < segs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      pts.push_back(path[i] + (u * std::cos(a) + v * std::sin(a)) * r);
    }
  }
  for (size_t i = 0; i + 1u < np; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * static_cast<size_t>(segs));
    const uint32_t rB = static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs));
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      tris.push_back(rA + static_cast<uint32_t>(s));
      tris.push_back(rB + static_cast<uint32_t>(s));
      tris.push_back(rB + sn);
      tris.push_back(rA + static_cast<uint32_t>(s));
      tris.push_back(rB + sn);
      tris.push_back(rA + sn);
    }
  }
  const uint32_t c0 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.front());
  const uint32_t c1 = static_cast<uint32_t>(pts.size());
  pts.push_back(path.back());
  const uint32_t last_ring = static_cast<uint32_t>((np - 1u) * static_cast<size_t>(segs));
  for (int s = 0; s < segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
    tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
    tris.push_back(c1); tris.push_back(last_ring + static_cast<uint32_t>(s)); tris.push_back(last_ring + sn);
  }

  const size_t nv = pts.size();
  acc.append_submesh(pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)),
                     std::vector<uint8_t>(nv, ao_val),
                     std::vector<uint8_t>(nv, j_a),
                     std::vector<uint8_t>(nv, j_b),
                     std::vector<float>(nv, w_a));
}

/// Appends a smooth ovoid node (SA node / AV node).
inline void append_ellipsoid_node(
    MeshAccum& acc,
    const V3& ctr,
    const V3& rx,
    const V3& ry,
    const V3& rz,
    BoneMaterialKind mat,
    uint8_t j_a,
    uint8_t j_b,
    float w_a) {
  constexpr int kLat = 10, kLon = 16;
  std::vector<V3> pts;
  std::vector<uint32_t> tris;
  for (int i = 0; i <= kLat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(kLat);
    const float st = std::sin(th), ct = std::cos(th);
    for (int j = 0; j < kLon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kLon);
      pts.push_back(ctr + rx * (st * std::cos(ph)) + ry * ct + rz * (st * std::sin(ph)));
    }
  }
  for (int i = 0; i < kLat; ++i) {
    for (int j = 0; j < kLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
      const uint32_t a = static_cast<uint32_t>(i * kLon + j);
      const uint32_t b = static_cast<uint32_t>(i * kLon) + jn;
      const uint32_t c = static_cast<uint32_t>((i + 1) * kLon + j);
      const uint32_t d = static_cast<uint32_t>((i + 1) * kLon) + jn;
      tris.push_back(a); tris.push_back(d); tris.push_back(c);
      tris.push_back(a); tris.push_back(b); tris.push_back(d);
    }
  }
  const size_t nv = pts.size();
  acc.append_submesh(pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)),
                     std::vector<uint8_t>(nv, 238u),
                     std::vector<uint8_t>(nv, j_a),
                     std::vector<uint8_t>(nv, j_b),
                     std::vector<float>(nv, w_a));
}

struct BoneSpatialHash {
  float cell = 0.010f;
  struct Sample { V3 pos; V3 norm; uint16_t part_idx; };
  std::vector<Sample> samples;
  std::unordered_map<int64_t, std::vector<uint32_t>> bins;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
  }
  V3 pelv_ctr{0.0f, -0.02f, 0.01f};
  void build(const ProceduralSkeleton& sk, bool include_pelvis = false) {
    samples.clear();
    bins.clear();
    V3 sac_c{}, pub_c{};
    size_t ns = 0u, np = 0u;
    for (size_t pi = 0; pi < sk.parts.size(); ++pi) {
      const auto& pt = sk.parts[pi];
      if (!is_thoracic_bone_part(pt.name) && !(include_pelvis && is_pelvic_bone_part(pt.name))) continue;
      const size_t nv = pt.positions.size() / 3u;
      const size_t step = (nv > 4000u) ? 2u : 1u;
      for (size_t i = 0; i < nv; i += step) {
        V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        V3 n = (pt.normals.size() == nv * 3u)
                   ? V3{pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]}
                   : V3{0.0f, 0.0f, 1.0f};
        const uint32_t id = static_cast<uint32_t>(samples.size());
        samples.push_back({p, norm3(n), static_cast<uint16_t>(pi)});
        bins[key(static_cast<int>(std::floor(p.x / cell)),
                 static_cast<int>(std::floor(p.y / cell)),
                 static_cast<int>(std::floor(p.z / cell)))].push_back(id);
        if (pt.name == "Sacrum") { sac_c = sac_c + p; ++ns; }
        else if (pt.name == "PubicSymphysisFibrocartilage") { pub_c = pub_c + p; ++np; }
      }
    }
    if (ns > 0u && np > 0u) {
      pelv_ctr = (sac_c * (1.0f / static_cast<float>(ns)) + pub_c * (1.0f / static_cast<float>(np))) * 0.5f;
    }
  }
  bool nearest(const V3& q, float max_r, Sample& out_s, float& out_d) const {
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    float best = max_r;
    uint32_t bid = UINT32_MAX;
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = bins.find(key(cx + dx, cy + dy, cz + dz));
          if (it == bins.end()) continue;
          for (uint32_t id : it->second) {
            const float d = len3(samples[id].pos - q);
            if (d < best) { best = d; bid = id; }
          }
        }
    if (bid == UINT32_MAX) return false;
    out_s = samples[bid];
    out_d = best;
    return true;
  }
};

/// Computes live thoracic cage centroid & vertical span from Sternum + T4..T9 so custom statures map cleanly!
struct ThoraxFrame {
  bool valid = false;
  V3 sternum_ctr{};
  V3 spine_t6{};
  V3 mediastinum_ctr{};
  float height_scale = 1.0f;
  float inner_width_m = 0.24f;
};

inline ThoraxFrame measure_live_thorax(const ProceduralSkeleton& sk) {
  ThoraxFrame tf{};
  V3 st_sum{}, sp_sum{};
  size_t st_n = 0u, sp_n = 0u;
  float rib_xmin = 1e9f, rib_xmax = -1e9f;
  float st_ymin = 1e9f, st_ymax = -1e9f;
  for (const auto& pt : sk.parts) {
    const size_t nv = pt.positions.size() / 3u;
    if (pt.name == "Sternum") {
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        st_sum = st_sum + p; ++st_n;
        st_ymin = std::min(st_ymin, p.y); st_ymax = std::max(st_ymax, p.y);
      }
    } else if (pt.name == "T5" || pt.name == "T6" || pt.name == "T7" || pt.name == "T8") {
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        sp_sum = sp_sum + p; ++sp_n;
      }
    } else if (pt.name == "Rib6_L" || pt.name == "Rib7_L" || pt.name == "Rib8_L" ||
               pt.name == "Rib6_R" || pt.name == "Rib7_R" || pt.name == "Rib8_R") {
      for (size_t i = 0; i < nv; ++i) {
        const float x = pt.positions[i * 3u];
        rib_xmin = std::min(rib_xmin, x);
        rib_xmax = std::max(rib_xmax, x);
      }
    }
  }
  if (st_n > 0u && sp_n > 0u) {
    tf.valid = true;
    tf.sternum_ctr = st_sum * (1.0f / static_cast<float>(st_n));
    tf.spine_t6 = sp_sum * (1.0f / static_cast<float>(sp_n));
    tf.mediastinum_ctr = lerp3(tf.spine_t6, tf.sternum_ctr, 0.54f);
    tf.height_scale = std::clamp((st_ymax - st_ymin) / 0.165f, 0.78f, 1.32f);
    if (rib_xmax > rib_xmin + 0.12f) {
      // Subtract ~18 mm bilateral rib cortical thickness for clinical inner cardiothoracic diameter
      tf.inner_width_m = std::max(0.16f, (rib_xmax - rib_xmin) - 0.018f);
    }
  }
  return tf;
}


struct LiveDiaphCeiling {
  static constexpr int kN = 48;
  float x_mn = -0.17f, x_mx = 0.17f, z_mn = -0.15f, z_mx = 0.17f;
  std::vector<float> hm;
  bool valid = false;

  void build(const ProceduralSkeleton& sk) {
    const ProceduralBoneMesh* dp = nullptr;
    for (const auto& pt : sk.parts) if (pt.name == "Organ_Diaphragm") { dp = &pt; break; }
    if (!dp || dp->positions.empty()) return;
    const size_t nv = dp->positions.size() / 3u;
    float cz = 0.0f;
    for (size_t i = 0; i < nv; ++i) cz += dp->positions[i * 3u + 2u];
    cz /= static_cast<float>(nv);
    z_mn = cz - 0.155f; z_mx = cz + 0.155f;
    // Track the UPPER dome vault (`std::max`) minus 4.5 mm diaphragm muscle thickness — never the low costal curtain!
    hm.assign(static_cast<size_t>(kN * kN), -1e9f);
    for (size_t i = 0; i < nv; ++i) {
      const float x = dp->positions[i * 3u], y = dp->positions[i * 3u + 1u], z = dp->positions[i * 3u + 2u];
      const int ix = std::clamp(static_cast<int>(std::floor((x - x_mn) / (x_mx - x_mn) * (kN - 1))), 0, kN - 1);
      const int iz = std::clamp(static_cast<int>(std::floor((z - z_mn) / (z_mx - z_mn) * (kN - 1))), 0, kN - 1);
      float& cell = hm[static_cast<size_t>(ix * kN + iz)];
      cell = std::max(cell, y - 0.0045f);
    }
    for (int pass = 0; pass < 12; ++pass) {
      auto nxt = hm;
      for (int ix = 0; ix < kN; ++ix)
        for (int iz = 0; iz < kN; ++iz) {
          if (hm[static_cast<size_t>(ix * kN + iz)] > -100.0f) continue;
          float s = 0.0f; int c = 0;
          for (int ox = -1; ox <= 1; ++ox)
            for (int oz = -1; oz <= 1; ++oz) {
              const int x2 = ix + ox, z2 = iz + oz;
              if (x2 >= 0 && x2 < kN && z2 >= 0 && z2 < kN) {
                const float v = hm[static_cast<size_t>(x2 * kN + z2)];
                if (v > -100.0f) { s += v; ++c; }
              }
            }
          if (c > 0) nxt[static_cast<size_t>(ix * kN + iz)] = s / static_cast<float>(c);
        }
      hm.swap(nxt);
    }
    valid = true;
  }

  float eval(float x, float z) const {
    if (!valid) return 10.0f;
    const float fx = std::clamp((x - x_mn) / (x_mx - x_mn), 0.0f, 1.0f) * (kN - 1);
    const float fz = std::clamp((z - z_mn) / (z_mx - z_mn), 0.0f, 1.0f) * (kN - 1);
    const int x0 = std::min(kN - 2, static_cast<int>(std::floor(fx)));
    const int z0 = std::min(kN - 2, static_cast<int>(std::floor(fz)));
    const float tx = fx - static_cast<float>(x0), tz = fz - static_cast<float>(z0);
    const float a = hm[static_cast<size_t>(x0 * kN + z0)] * (1.0f - tx) + hm[static_cast<size_t>((x0 + 1) * kN + z0)] * tx;
    const float b = hm[static_cast<size_t>(x0 * kN + z0 + 1)] * (1.0f - tx) + hm[static_cast<size_t>((x0 + 1) * kN + z0 + 1)] * tx;
    return a * (1.0f - tz) + b * tz;
  }
};

/// Appends a smooth variable-radius capped lofted tube along a 3D spine with optional bilateral flattening.
inline void append_var_radius_tube(
    MeshAccum& acc,
    const std::vector<V3>& spine,
    const std::vector<float>& rx_list,
    const std::vector<float>& ry_list,
    int segs,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_a,
    uint8_t j_b,
    float w_a,
    bool open_end = false,
    bool sagittal_cut_r = false) {
  const size_t np = spine.size();
  if (np < 2u || rx_list.size() != np || ry_list.size() != np || segs < 6) return;
  std::vector<V3> pts;
  std::vector<uint32_t> tris;
  pts.reserve(np * static_cast<size_t>(segs) + 2u);

  V3 prev_u{1.0f, 0.0f, 0.0f};
  for (size_t i = 0; i < np; ++i) {
    const V3 tang = (i == 0u) ? norm3(spine[1] - spine[0])
                              : ((i + 1u == np) ? norm3(spine[np - 1u] - spine[np - 2u])
                                                : norm3(spine[i + 1u] - spine[i - 1u]));
    V3 u = prev_u - tang * dot3(prev_u, tang);
    if (len3(u) < 0.15f) {
      const V3 ref = (std::fabs(tang.x) < 0.85f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f};
      u = cross3(ref, tang);
    }
    u = norm3(u);
    prev_u = u;
    // Right-handed Frenet frame (u, v, tang): cross(tang, u) = v => cross(u, v) = +tang, cross(v, tang) = +u!
    const V3 v = norm3(cross3(tang, u));
    for (int s = 0; s < segs; ++s) {
      const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      pts.push_back(spine[i] + u * (rx_list[i] * std::cos(ang)) + v * (ry_list[i] * std::sin(ang)));
    }
  }
  const uint32_t c0 = static_cast<uint32_t>(pts.size());
  pts.push_back(spine.front());
  const uint32_t c1 = static_cast<uint32_t>(pts.size());
  pts.push_back(spine.back());

  auto keep_tri = [&](uint32_t a, uint32_t b, uint32_t c) -> bool {
    if (!sagittal_cut_r) return true;
    const float cx = (pts[a].x + pts[b].x + pts[c].x) / 3.0f;
    return cx >= 0.0006f;
  };
  for (size_t i = 0; i + 1u < np; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * static_cast<size_t>(segs));
    const uint32_t rB = static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs));
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      if (keep_tri(rA + static_cast<uint32_t>(s), rA + sn, rB + sn)) {
        tris.push_back(rA + static_cast<uint32_t>(s));
        tris.push_back(rA + sn);
        tris.push_back(rB + sn);
      }
      if (keep_tri(rA + static_cast<uint32_t>(s), rB + sn, rB + static_cast<uint32_t>(s))) {
        tris.push_back(rA + static_cast<uint32_t>(s));
        tris.push_back(rB + sn);
        tris.push_back(rB + static_cast<uint32_t>(s));
      }
    }
  }
  const uint32_t last_ring = static_cast<uint32_t>((np - 1u) * static_cast<size_t>(segs));
  for (int s = 0; s < segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
    if (keep_tri(c0, sn, static_cast<uint32_t>(s))) {
      tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
    }
    if (!open_end && keep_tri(c1, last_ring + static_cast<uint32_t>(s), last_ring + sn)) {
      tris.push_back(c1); tris.push_back(last_ring + static_cast<uint32_t>(s)); tris.push_back(last_ring + sn);
    }
  }
  const size_t nv = pts.size();
  acc.append_submesh(pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)),
                     std::vector<uint8_t>(nv, ao_val),
                     std::vector<uint8_t>(nv, j_a),
                     std::vector<uint8_t>(nv, j_b),
                     std::vector<float>(nv, w_a));
}


}  // namespace bs::anatomy::viscera_detail
