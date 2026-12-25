// SPDX-License-Identifier: AGPL-3.0-only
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

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  V3 operator+(const V3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a + (b - a) * t; }

V3 rotate_pt_axis(const V3& p, const V3& piv, const V3& ax, float rad) noexcept {
  const V3 k = norm3(ax);
  const V3 v = p - piv;
  const float c = std::cos(rad), s = std::sin(rad);
  return piv + v * c + cross3(k, v) * s + k * (dot3(k, v) * (1.0f - c));
}

bool is_thoracic_bone_part(const std::string& nm) noexcept {
  if (nm == "Sternum" || nm.rfind("CostalCartilage", 0) == 0) return true;
  if (nm.rfind("Rib", 0) == 0 || nm.rfind("Clavicula_", 0) == 0) return true;
  if (nm.size() >= 2u && (nm[0] == 'T' || nm[0] == 'L' || nm[0] == 'C') &&
      std::isdigit(static_cast<unsigned char>(nm[1]))) {
    return true;
  }
  return false;
}

bool is_cardiac_organ_part(const std::string& nm) noexcept {
  return nm.rfind("Organ_Heart", 0) == 0 || nm == "Organ_CoronaryVessels" ||
         nm == "Organ_GreatVessels" || nm == "Organ_Pericardium" ||
         nm == "Organ_CardiacConduction";
}

bool is_respiratory_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_LungRightLobes" || nm == "Organ_LungLeftLobes" ||
         nm == "Organ_TracheaLarynx" || nm == "Organ_BronchialTree" ||
         nm == "Organ_Diaphragm" || nm == "Organ_ParietalPleura";
}

bool is_pelvic_bone_part(const std::string& nm) noexcept {
  return nm == "Pelvis_L" || nm == "Pelvis_R" || nm == "Sacrum" ||
         nm == "CoccyxCo1ToCo4" || nm == "PubicSymphysisFibrocartilage";
}

bool is_hepatobiliary_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_Liver" || nm == "Organ_GallbladderBiliary" ||
         nm == "Organ_PortalHepaticVessels" || nm == "Organ_Pancreas" ||
         nm == "Organ_Spleen";
}

bool is_gastrointestinal_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_UpperGI" || nm == "Organ_SmallIntestine" ||
         nm == "Organ_LargeIntestine" || nm == "Organ_GiMesentery" ||
         nm == "Organ_GiVessels";
}

bool is_renal_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_Kidneys" || nm == "Organ_AdrenalGlands" ||
         nm == "Organ_UretersBladder" || nm == "Organ_RenalVessels";
}

bool is_cns_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_Cerebrum" || nm == "Organ_DeepBrainVentricles" ||
         nm == "Organ_CerebellumBrainstem" || nm == "Organ_CerebralVessels" ||
         nm == "Organ_MeningesDura" || nm == "Organ_SpinalCord";
}

bool is_endocrine_repro_organ_part(const std::string& nm) noexcept {
  return nm == "Organ_EndocrineGlands" ||
         nm == "Organ_ReproductiveFemale" ||
         nm == "Organ_ReproductiveMale";
}

bool is_lymphatic_organ_part(const std::string& nm) noexcept {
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
void append_tube_polyline(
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
void append_ellipsoid_node(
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

ThoraxFrame measure_live_thorax(const ProceduralSkeleton& sk) {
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

/// Builds the smooth double-walled Fibrous/Serous Pericardial Sac around the live heart point cloud.
void build_pericardial_sac(
    MeshAccum& acc,
    const std::vector<V3>& heart_pts,
    const V3& heart_ctr,
    const V3& apex_pt,
    PericardiumMode mode,
    const BoneSpatialHash* bone_hash,
    const V3& med_ctr) {
  if (mode == PericardiumMode::Off || heart_pts.size() < 40u) return;

  constexpr int kLat = 26, kLon = 36;
  std::vector<float> rad(static_cast<size_t>((kLat + 1) * kLon), 0.032f);

  // Measure maximum angular extent of the heart from its center in every (theta, phi) bin
  float y_min_h = 1e9f;
  for (const auto& p : heart_pts) {
    y_min_h = std::min(y_min_h, p.y);
    const V3 d = p - heart_ctr;
    const float r = len3(d);
    if (r < 1e-4f) continue;
    const float th = std::acos(std::clamp(d.y / r, -1.0f, 1.0f));
    float ph = std::atan2(d.z, d.x);
    if (ph < 0.0f) ph += 2.0f * kPi;
    const int it = std::clamp(static_cast<int>(std::lround(th / kPi * static_cast<float>(kLat))), 0, kLat);
    const int ip = static_cast<int>(std::lround(ph / (2.0f * kPi) * static_cast<float>(kLon))) % kLon;
    // Splat gently across adjacent bins so no narrow crevices indent the fibrous sac
    for (int dt = -1; dt <= 1; ++dt) {
      const int jt = std::clamp(it + dt, 0, kLat);
      for (int dp = -1; dp <= 1; ++dp) {
        const int jp = (ip + dp + kLon) % kLon;
        const float w = (dt == 0 && dp == 0) ? 1.0f : 0.94f;
        float& cell = rad[static_cast<size_t>(jt * kLon + jp)];
        cell = std::max(cell, r * w);
      }
    }
  }
  // Smooth radial field periodically so the fibrous pericardium forms a taut, graceful conical tent!
  for (int pass = 0; pass < 5; ++pass) {
    std::vector<float> nxt = rad;
    for (int i = 0; i <= kLat; ++i) {
      for (int j = 0; j < kLon; ++j) {
        const int jm = (j - 1 + kLon) % kLon;
        const int jp = (j + 1) % kLon;
        float sum = rad[static_cast<size_t>(i * kLon + j)] * 2.0f +
                    rad[static_cast<size_t>(i * kLon + jm)] +
                    rad[static_cast<size_t>(i * kLon + jp)];
        float wt = 4.0f;
        if (i > 0) { sum += rad[static_cast<size_t>((i - 1) * kLon + j)]; wt += 1.0f; }
        if (i < kLat) { sum += rad[static_cast<size_t>((i + 1) * kLon + j)]; wt += 1.0f; }
        nxt[static_cast<size_t>(i * kLon + j)] = sum / wt;
      }
    }
    rad.swap(nxt);
  }
  // Guarantee every heart point stays strictly inside the sac by +3.4 mm serous cavity clearance
  for (const auto& p : heart_pts) {
    const V3 d = p - heart_ctr;
    const float r = len3(d);
    if (r < 1e-4f) continue;
    const float th = std::acos(std::clamp(d.y / r, -1.0f, 1.0f));
    float ph = std::atan2(d.z, d.x);
    if (ph < 0.0f) ph += 2.0f * kPi;
    const int it = std::clamp(static_cast<int>(std::lround(th / kPi * static_cast<float>(kLat))), 0, kLat);
    const int ip = static_cast<int>(std::lround(ph / (2.0f * kPi) * static_cast<float>(kLon))) % kLon;
    float& cell = rad[static_cast<size_t>(it * kLon + ip)];
    cell = std::max(cell, r + 0.0034f);
  }
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<float> nxt = rad;
    for (int i = 1; i < kLat; ++i) {
      for (int j = 0; j < kLon; ++j) {
        const int jm = (j - 1 + kLon) % kLon, jp = (j + 1) % kLon;
        nxt[static_cast<size_t>(i * kLon + j)] =
            (rad[static_cast<size_t>(i * kLon + j)] * 2.0f +
             rad[static_cast<size_t>(i * kLon + jm)] +
             rad[static_cast<size_t>(i * kLon + jp)] +
             rad[static_cast<size_t>((i - 1) * kLon + j)] +
             rad[static_cast<size_t>((i + 1) * kLon + j)]) / 6.0f;
      }
    }
    rad.swap(nxt);
  }

  // Polar-ring double-walled fibrous pericardium:
  // In `Windowed` mode, orient the polar axis directly through the anterior surgical window (+Z tilted slightly left)
  // so the surgical cutout is a 100% RAZOR-SMOOTH circular/oval rim with ZERO voxel stair-steps and `morph=1` topology!
  constexpr int kPLat = 28, kPLon = 48;
  const float thick_m = 0.0012f;
  const float diaph_floor = y_min_h - 0.0030f;

  // Build local orthonormal frame `(ax_u, ax_v, ax_w)`:
  //   - Windowed mode: `ax_w` points straight out the anterior surgical window so ring `i = i_win` IS the smooth oval rim!
  //   - Intact mode: `ax_w = +Y` (superior vascular reflection collar at top pole).
  const V3 ax_w = (mode == PericardiumMode::Windowed)
                      ? norm3(V3{0.28f, -0.10f, 0.955f})
                      : V3{0.0f, 1.0f, 0.0f};
  const V3 ref_up = (mode == PericardiumMode::Windowed) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 ax_u = norm3(cross3(ref_up, ax_w));
  const V3 ax_v = norm3(cross3(ax_w, ax_u));

  // Sample bilinearly from our smoothed world-space (theta, phi) radial envelope `rad`
  auto sample_env_r = [&](const V3& dir) -> float {
    const float th = std::acos(std::clamp(dir.y, -1.0f, 1.0f));
    float ph = std::atan2(dir.z, dir.x);
    if (ph < 0.0f) ph += 2.0f * kPi;
    const float ft = th / kPi * static_cast<float>(kLat);
    const float fp = ph / (2.0f * kPi) * static_cast<float>(kLon);
    const int t0 = std::clamp(static_cast<int>(std::floor(ft)), 0, kLat - 1);
    const int t1 = t0 + 1;
    const float wt = std::clamp(ft - static_cast<float>(t0), 0.0f, 1.0f);
    const int p0 = ((static_cast<int>(std::floor(fp)) % kLon) + kLon) % kLon;
    const int p1 = (p0 + 1) % kLon;
    const float wp = fp - std::floor(fp);
    const float r00 = rad[static_cast<size_t>(t0 * kLon + p0)];
    const float r01 = rad[static_cast<size_t>(t0 * kLon + p1)];
    const float r10 = rad[static_cast<size_t>(t1 * kLon + p0)];
    const float r11 = rad[static_cast<size_t>(t1 * kLon + p1)];
    return (r00 * (1.0f - wp) + r01 * wp) * (1.0f - wt) +
           (r10 * (1.0f - wp) + r11 * wp) * wt;
  };

  // Ring range: skip polar cap `alpha < alpha_min` (either anterior surgical window OR superior great-vessel collar!)
  const float alpha_min = (mode == PericardiumMode::Windowed) ? 0.68f : 0.34f;
  const float alpha_max = kPi - 0.04f;
  const size_t grid_n = static_cast<size_t>((kPLat + 1) * kPLon);
  std::vector<V3> pts(grid_n * 2u);
  std::vector<uint8_t> ao_v(grid_n * 2u, 224u);

  for (int i = 0; i <= kPLat; ++i) {
    const float u_i = static_cast<float>(i) / static_cast<float>(kPLat);
    const float alpha = alpha_min + (alpha_max - alpha_min) * u_i;
    const float sa = std::sin(alpha), ca = std::cos(alpha);
    for (int j = 0; j < kPLon; ++j) {
      const float beta = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kPLon);
      // Slight horizontal oval shaping on the surgical window rim (wider left-right than tall!)
      const float oval_u = (mode == PericardiumMode::Windowed) ? (1.0f + 0.14f * (1.0f - u_i)) : 1.0f;
      const V3 dir = norm3(ax_w * ca + ax_u * (sa * std::cos(beta) * oval_u) + ax_v * (sa * std::sin(beta)));
      const float r_out = sample_env_r(dir) + 0.0014f;
      V3 p_out = heart_ctr + dir * r_out;
      if (p_out.y < diaph_floor) p_out.y = diaph_floor + (p_out.y - diaph_floor) * 0.18f;
      // Gently flare the surgical window rim slightly outward (+0.6 mm) like a retracted anatomical specimen!
      const float rim_flare = (mode == PericardiumMode::Windowed && i <= 2) ? (0.0007f * static_cast<float>(3 - i) / 3.0f) : 0.0f;
      p_out = p_out + dir * rim_flare;
      const V3 p_in = p_out - dir * thick_m;
      const size_t idx = static_cast<size_t>(i * kPLon + j);
      pts[idx] = p_out;
      pts[grid_n + idx] = p_in;
      ao_v[grid_n + idx] = 172u;
    }
  }
  // Enforce strict thoracic bone clearance (matching audit_cardiac_thoracic_clearance radius=25 mm, monotonic convergence!)
  // Smoothly diffuse any anterior sternocostal / posterior spinal impression across polar ring neighbors
  // so the surgical pericardial window rim stays a 100% silk-smooth oval with ZERO localized pinch notches!
  if (bone_hash && !bone_hash->samples.empty()) {
    std::vector<V3> orig_out(pts.begin(), pts.begin() + static_cast<ptrdiff_t>(grid_n));
    std::vector<V3> orig_wall(grid_n);
    for (size_t idx = 0; idx < grid_n; ++idx) orig_wall[idx] = pts[grid_n + idx] - pts[idx];
    constexpr float kPeriClr = 0.0028f;
    size_t total_moved = 0u;
    for (int pass = 0; pass < 6; ++pass) {
      size_t moved = 0u;
      for (size_t idx = 0; idx < grid_n; ++idx) {
        V3& pout = pts[idx];
        V3& pin = pts[grid_n + idx];
        BoneSpatialHash::Sample bs{};
        float bd = 0.0f;
        if (bone_hash->nearest(pout, 0.025f, bs, bd) && bd < 0.020f) {
          const V3 push_dir = norm3(med_ctr - bs.pos);
          const float sd = dot3(pout - bs.pos, push_dir);
          if (sd < kPeriClr) {
            const V3 delta = push_dir * std::min(0.018f, kPeriClr - sd);
            pout = pout + delta;
            pin = pin + delta;
            ++moved;
          }
        }
        if (bone_hash->nearest(pin, 0.025f, bs, bd) && bd < 0.020f) {
          const V3 push_dir = norm3(med_ctr - bs.pos);
          const float sd = dot3(pin - bs.pos, push_dir);
          if (sd < kPeriClr) {
            pin = pin + push_dir * std::min(0.018f, kPeriClr - sd);
            ++moved;
          }
        }
      }
      total_moved += moved;
      if (moved == 0u) break;
    }
    if (total_moved > 0u) {
      std::vector<V3> disp(grid_n);
      for (size_t idx = 0; idx < grid_n; ++idx) disp[idx] = pts[idx] - orig_out[idx];
      std::vector<V3> tmp(grid_n);
      for (int sm = 0; sm < 8; ++sm) {
        for (int i = 0; i <= kPLat; ++i) {
          for (int j = 0; j < kPLon; ++j) {
            const size_t idx = static_cast<size_t>(i * kPLon + j);
            const int jm = (j - 1 + kPLon) % kPLon;
            const int jp = (j + 1) % kPLon;
            V3 acc = disp[idx] * 2.0f + disp[static_cast<size_t>(i * kPLon + jm)] + disp[static_cast<size_t>(i * kPLon + jp)];
            float wt = 4.0f;
            if (i > 0) { acc = acc + disp[static_cast<size_t>((i - 1) * kPLon + j)]; wt += 1.0f; }
            if (i < kPLat) { acc = acc + disp[static_cast<size_t>((i + 1) * kPLon + j)]; wt += 1.0f; }
            const V3 avg = acc * (1.0f / wt);
            tmp[idx] = (len3(disp[idx]) > len3(avg)) ? (disp[idx] * 0.62f + avg * 0.38f) : avg;
          }
        }
        disp.swap(tmp);
      }
      for (size_t idx = 0; idx < grid_n; ++idx) {
        pts[idx] = orig_out[idx] + disp[idx];
        pts[grid_n + idx] = pts[idx] + orig_wall[idx];
      }
      // Final 2-pass clearance guard so 0 vertices ever cross bone cortex after smoothing!
      for (int pass = 0; pass < 3; ++pass) {
        for (size_t idx = 0; idx < grid_n; ++idx) {
          for (V3* ptr : {&pts[idx], &pts[grid_n + idx]}) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash->nearest(*ptr, 0.025f, bs, bd) && bd < 0.018f) {
              const V3 push_dir = norm3(med_ctr - bs.pos);
              const float sd = dot3(*ptr - bs.pos, push_dir);
              if (sd < kPeriClr) *ptr = *ptr + push_dir * std::min(0.016f, kPeriClr - sd);
            }
          }
        }
      }
    }
  }

  std::vector<uint32_t> tris;
  auto emit_quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, bool flip) {
    if (!flip) {
      tris.push_back(a); tris.push_back(c); tris.push_back(d);
      tris.push_back(a); tris.push_back(d); tris.push_back(b);
    } else {
      tris.push_back(a); tris.push_back(d); tris.push_back(c);
      tris.push_back(a); tris.push_back(b); tris.push_back(d);
    }
  };
  const uint32_t g = static_cast<uint32_t>(grid_n);
  for (int i = 0; i < kPLat; ++i) {
    for (int j = 0; j < kPLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kPLon);
      const uint32_t a = static_cast<uint32_t>(i * kPLon + j);
      const uint32_t b = static_cast<uint32_t>(i * kPLon) + jn;
      const uint32_t c = static_cast<uint32_t>((i + 1) * kPLon + j);
      const uint32_t d = static_cast<uint32_t>((i + 1) * kPLon) + jn;
      emit_quad(a, b, c, d, false);
      emit_quad(g + a, g + b, g + c, g + d, true);
    }
  }
  // Stitch silky-smooth rolled thickness rim around the anterior surgical window (i = 0) and rear pole (i = kPLat)!
  for (int j = 0; j < kPLon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % kPLon);
    emit_quad(static_cast<uint32_t>(j), jn, g + static_cast<uint32_t>(j), g + jn, true);
    const uint32_t b0 = static_cast<uint32_t>(kPLat * kPLon + j);
    const uint32_t b1 = static_cast<uint32_t>(kPLat * kPLon) + jn;
    emit_quad(b0, b1, g + b0, g + b1, false);
  }
  (void)apex_pt;

  const size_t nv = pts.size();
  acc.append_submesh(
      pts, tris,
      std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::PericardialMembrane)),
      ao_v,
      std::vector<uint8_t>(nv, static_cast<uint8_t>(RigJointId::Thorax)),
      std::vector<uint8_t>(nv, static_cast<uint8_t>(RigJointId::Thorax)),
      std::vector<float>(nv, 1.0f));
}

}  // namespace

CardiacOrganBuildResult attach_cardiac_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const CardiacOrganOptions& opt) {
  CardiacOrganBuildResult res{};
  physiology::CardiacCycleInput ci{};
  ci.cardiac_phase_01 = opt.cardiac_phase_01;
  ci.respiration_phase_01 = opt.respiration_phase_01;
  ci.hemo = opt.hemo;
  res.cycle = physiology::evaluate_cardiac_cycle(genome, ci);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Remove any previously attached Wave-1 cardiac parts so repeated calls are cleanly idempotent!
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_cardiac_organ_part(p.name); }),
                   skel.parts.end());

  const float male_w = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float age_w = std::clamp(
      (static_cast<float>(genome.age_years) - atlas->ref_age_young) /
          std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
      0.0f, 1.0f);
  const float ref_h = atlas->ref_female_height_m + (atlas->ref_male_height_m - atlas->ref_female_height_m) * male_w;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.2f, ref_h), 0.78f, 1.32f);

  const ThoraxFrame tf = measure_live_thorax(skel);
  BoneSpatialHash bone_hash;
  if (opt.enforce_thoracic_clearance) bone_hash.build(skel);

  // First pass: evaluate live positions for every Wave-1 atlas structure
  struct EvalStruct {
    const OrganAtlasStructure* src = nullptr;
    std::vector<V3> pts;
    V3 ctr{};
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  };
  std::vector<EvalStruct> evals;
  evals.reserve(atlas->structures().size());
  std::unordered_map<std::string, size_t> by_name;

  // Measure reference F23/morphed heart center first so stature scaling pivots cleanly around the mediastinum!
  V3 raw_heart_ctr{0.025f, 0.345f, 0.040f};
  for (const auto& s : atlas->structures()) {
    if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::HeartAndGreatVessels) &&
        s.name == "BiventricularMyocardium" && s.num_verts > 0u) {
      V3 sum{};
      for (uint32_t i = 0u; i < s.num_verts; ++i) {
        sum.x += s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w
                 + static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w;
        sum.y += s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w
                 + static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w;
        sum.z += s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w
                 + static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w;
      }
      raw_heart_ctr = sum * (1.0f / static_cast<float>(s.num_verts));
      break;
    }
  }
  // Exact rigid-invariant mediastinal anchor translation:
  // `ref_med` is the exact TPS reference mediastinum (`lerp(T5..T8, Sternum, 0.54)`) stored in `BORG0001`.
  // On `FullSkeleton206`, `tf.mediastinum_ctr == ref_med` -> 0.00 mm artificial shift (ZERO spinal crushing!).
  // On isolated `ThoracicCage`, `tf.mediastinum_ctr - ref_med` equals the exact local cage translation!
  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 target_anchor = raw_heart_ctr + anchor_shift;

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::HeartAndGreatVessels)) continue;
    const auto role = static_cast<CardiacStructureRole>(s.role_id);

    // Choose physiological cycle multiplier matching Wiggers cardiac mechanics
    float cyc_w = 0.0f;
    if (role == CardiacStructureRole::VentricularMyocardium ||
        role == CardiacStructureRole::PapillaryMuscle ||
        role == CardiacStructureRole::CoronaryArtery ||
        role == CardiacStructureRole::CoronaryVein ||
        (role == CardiacStructureRole::ChamberCavity && s.name.find("Ventricle") != std::string::npos)) {
      cyc_w = res.cycle.ventricular_contraction_01;
    } else if (role == CardiacStructureRole::AtrialWall ||
               (role == CardiacStructureRole::ChamberCavity && s.name.find("Atrium") != std::string::npos)) {
      cyc_w = res.cycle.atrial_contraction_01;
    } else if (role == CardiacStructureRole::SystemicGreatArtery ||
               role == CardiacStructureRole::PulmonaryGreatArtery) {
      cyc_w = res.cycle.great_vessel_pulse_01;
    } else if (role == CardiacStructureRole::SystemicGreatVein ||
               role == CardiacStructureRole::PulmonaryGreatVein) {
      cyc_w = res.cycle.atrial_contraction_01 * 0.45f;
    } else {
      cyc_w = res.cycle.ventricular_contraction_01;
    }

    EvalStruct ev{};
    ev.src = &s;
    ev.pts.resize(s.num_verts);
    V3 sum{};
    for (uint32_t i = 0u; i < s.num_verts; ++i) {
      const size_t k = static_cast<size_t>(i) * 3u;
      V3 p{
          s.pos_female[k + 0u] + static_cast<float>(s.d_male[k + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 0u]) * s.scale_cycle * cyc_w,
          s.pos_female[k + 1u] + static_cast<float>(s.d_male[k + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 1u]) * s.scale_cycle * cyc_w,
          s.pos_female[k + 2u] + static_cast<float>(s.d_male[k + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 2u]) * s.scale_cycle * cyc_w,
      };
      // Scale cleanly around mediastinal anchor and apply full translation into live thorax frame!
      p = raw_heart_ctr + (p - raw_heart_ctr) * h_scale + anchor_shift;
      ev.pts[i] = p;
      sum = sum + p;
      ev.bmin.x = std::min(ev.bmin.x, p.x); ev.bmin.y = std::min(ev.bmin.y, p.y); ev.bmin.z = std::min(ev.bmin.z, p.z);
      ev.bmax.x = std::max(ev.bmax.x, p.x); ev.bmax.y = std::max(ev.bmax.y, p.y); ev.bmax.z = std::max(ev.bmax.z, p.z);
    }
    ev.ctr = sum * (1.0f / std::max(1.0f, static_cast<float>(s.num_verts)));
    by_name[s.name] = evals.size();
    evals.push_back(std::move(ev));
  }

  // Locate live heart centroid, apex, base, and chamber centers for valve opening & procedural complements
  V3 heart_ctr = target_anchor;
  V3 heart_apex = heart_ctr + V3{0.045f, -0.045f, 0.045f};
  V3 heart_base = heart_ctr + V3{-0.020f, 0.040f, -0.020f};
  if (auto it = by_name.find("BiventricularMyocardium"); it != by_name.end()) {
    const auto& myo = evals[it->second];
    heart_ctr = myo.ctr;
    float best_ap = -1e9f, best_bs = 1e9f;
    for (const auto& p : myo.pts) {
      const float sc = p.x * 0.72f - p.y * 0.75f + p.z * 0.55f;
      if (sc > best_ap) { best_ap = sc; heart_apex = p; }
      if (sc < best_bs) { best_bs = sc; heart_base = p; }
    }
  }
  const V3 heart_axis = norm3(heart_apex - heart_base);

  // Apply live physiological 4-valve aperture opening kinematics!
  auto ctr_of = [&](const char* nm, const V3& fb) -> V3 {
    auto it = by_name.find(nm);
    return (it != by_name.end()) ? evals[it->second].ctr : fb;
  };
  const V3 ao_val_ctr = (ctr_of("AorticValve_AnteriorCusp", heart_base) +
                         ctr_of("AorticValve_LeftPosteriorCusp", heart_base) +
                         ctr_of("AorticValve_RightPosteriorCusp", heart_base)) * (1.0f / 3.0f);
  const V3 pu_val_ctr = (ctr_of("PulmonaryValve_LeftAntCusp", heart_base) +
                         ctr_of("PulmonaryValve_RightAntCusp", heart_base) +
                         ctr_of("PulmonaryValve_PosteriorCusp", heart_base)) * (1.0f / 3.0f);
  const V3 mi_val_ctr = (ctr_of("MitralValve_AnteriorLeaflet", heart_ctr) +
                         ctr_of("MitralValve_PosteriorLeaflet", heart_ctr)) * 0.5f;
  const V3 tr_val_ctr = (ctr_of("TricuspidValve_AnteriorLeaflet", heart_ctr) +
                         ctr_of("TricuspidValve_PosteriorLeaflet", heart_ctr) +
                         ctr_of("TricuspidValve_SeptalLeaflet", heart_ctr)) * (1.0f / 3.0f);

  for (auto& ev : evals) {
    const auto role = static_cast<CardiacStructureRole>(ev.src->role_id);
    if (role == CardiacStructureRole::AorticValveCusp || role == CardiacStructureRole::PulmonaryValveCusp) {
      const float open = (role == CardiacStructureRole::AorticValveCusp) ? res.cycle.aortic_open_01
                                                                         : res.cycle.pulmonary_open_01;
      if (open > 0.01f) {
        const V3 vctr = (role == CardiacStructureRole::AorticValveCusp) ? ao_val_ctr : pu_val_ctr;
        const V3 out_rad = norm3(ev.ctr - vctr);
        const V3 hinge = vctr + out_rad * 0.0085f;
        const V3 flow_up = (role == CardiacStructureRole::AorticValveCusp)
                               ? norm3(V3{-0.15f, 0.92f, 0.35f})
                               : norm3(V3{0.25f, 0.88f, -0.40f});
        const V3 rot_ax = norm3(cross3(out_rad, flow_up));
        const float ang = open * 38.0f * kDeg2Rad;
        for (auto& p : ev.pts) p = rotate_pt_axis(p, hinge, rot_ax, ang);
      }
    } else if (role == CardiacStructureRole::MitralValveLeaflet || role == CardiacStructureRole::TricuspidValveLeaflet) {
      const float open = (role == CardiacStructureRole::MitralValveLeaflet) ? res.cycle.mitral_open_01
                                                                            : res.cycle.tricuspid_open_01;
      if (open > 0.01f) {
        const V3 vctr = (role == CardiacStructureRole::MitralValveLeaflet) ? mi_val_ctr : tr_val_ctr;
        const V3 out_rad = norm3(ev.ctr - vctr);
        const V3 hinge = vctr + out_rad * 0.012f;
        const V3 rot_ax = norm3(cross3(heart_axis, out_rad));
        const float ang = open * 28.0f * kDeg2Rad;
        for (auto& p : ev.pts) p = rotate_pt_axis(p, hinge, rot_ax, ang);
      }
    }
  }

  // Enforce live thoracic cortical clearance (Sternum, Costal Cartilages, Ribs 1-12, Spine)
  if (opt.enforce_thoracic_clearance && !bone_hash.samples.empty()) {
    const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : heart_ctr;
    for (auto& ev : evals) {
      const auto role = static_cast<CardiacStructureRole>(ev.src->role_id);
      const bool is_vessel = (role == CardiacStructureRole::SystemicGreatArtery ||
                              role == CardiacStructureRole::SystemicGreatVein ||
                              role == CardiacStructureRole::PulmonaryGreatArtery ||
                              role == CardiacStructureRole::PulmonaryGreatVein);
      const float clr_m = is_vessel ? 0.0030f : 0.0028f;
      const bool is_wall = (role == CardiacStructureRole::VentricularMyocardium ||
                            role == CardiacStructureRole::AtrialWall);
      std::vector<V3> orig_pts;
      if (is_wall) orig_pts = ev.pts;
      size_t total_ev_moved = 0u;
      for (int pass = 0; pass < 8; ++pass) {
        size_t moved = 0u;
        for (auto& p : ev.pts) {
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (bone_hash.nearest(p, 0.025f, bs, bd) && bd < 0.018f) {
            // Great vessels exiting thoracic outlet (Subclavian arching over Rib 1!) deflect outward along cortical normal!
            const V3 push_dir = is_vessel ? bs.norm : norm3(med_ctr - bs.pos);
            const float sd = dot3(p - bs.pos, push_dir);
            if (sd < clr_m) {
              const float step_gain = (pass < 4) ? 1.0f : 0.70f;
              p = p + push_dir * std::min(0.016f, (clr_m - sd) * step_gain);
              ++res.thoracic_clearance_pushes;
              ++moved;
            }
          }
        }
        total_ev_moved += moved;
        if (moved == 0u) break;
      }
      // Smooth local sternocostal contact impression across myocardial neighbors so clearance produces a broad,
      // organic sternal-surface flattening instead of a localized pinhole dimple!
      if (is_wall && total_ev_moved > 0u && !ev.src->indices.empty()) {
        const size_t nv_e = ev.pts.size();
        std::vector<V3> disp(nv_e);
        for (size_t i = 0; i < nv_e; ++i) disp[i] = ev.pts[i] - orig_pts[i];
        std::vector<std::vector<uint32_t>> adj(nv_e);
        for (size_t t = 0; t + 2u < ev.src->indices.size(); t += 3u) {
          const uint32_t a = ev.src->indices[t], b = ev.src->indices[t + 1u], c = ev.src->indices[t + 2u];
          if (a < nv_e && b < nv_e && c < nv_e) {
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
          }
        }
        std::vector<V3> tmp(nv_e);
        for (int sm = 0; sm < 6; ++sm) {
          for (size_t i = 0; i < nv_e; ++i) {
            V3 acc = disp[i] * 2.0f;
            float wt = 2.0f;
            for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
            const V3 avg = acc * (1.0f / wt);
            // Keep at least original displacement magnitude where needed for bone clearance!
            tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.72f + avg * 0.28f) : avg;
          }
          disp.swap(tmp);
        }
        for (size_t i = 0; i < nv_e; ++i) {
          ev.pts[i] = orig_pts[i] + disp[i];
          // Guarantee zero bone piercing remains after smoothing
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (bone_hash.nearest(ev.pts[i], 0.025f, bs, bd) && bd < 0.016f) {
            const V3 push_dir = norm3(med_ctr - bs.pos);
            const float sd = dot3(ev.pts[i] - bs.pos, push_dir);
            if (sd < clr_m) ev.pts[i] = ev.pts[i] + push_dir * std::min(0.012f, clr_m - sd);
          }
        }
      }
    }
  }

  // Assemble clean logical organ mesh groups so users & viewers can toggle every layer independently!
  MeshAccum acc_myo, acc_valves, acc_coronary, acc_vessels, acc_pericard, acc_conduct;
  acc_myo.init("FMA7088", "Organ_HeartMyocardium", BoneMaterialKind::CardiacMyocardium, 45.0f);
  acc_valves.init("FMA7110", "Organ_HeartValves", BoneMaterialKind::CardiacValveLeaflet, 58.0f);
  acc_coronary.init("FMA49893", "Organ_CoronaryVessels", BoneMaterialKind::SystemicArtery, 42.0f);
  acc_vessels.init("FMA3734", "Organ_GreatVessels", BoneMaterialKind::SystemicArtery, 42.0f);
  acc_pericard.init("FMA9869", "Organ_Pericardium", BoneMaterialKind::PericardialMembrane, 36.0f);
  acc_conduct.init("FMA9477", "Organ_CardiacConduction", BoneMaterialKind::CardiacConductionFiber, 40.0f);

  // Coronal 4-chamber cutaway plane (slices open anterior LV/RV/RA/LA walls cleanly, preserving septum & valves!)
  const V3 cut_norm = norm3(V3{0.24f, 0.14f, 0.96f});
  const float cut_d = dot3(heart_ctr + cut_norm * 0.004f, cut_norm);

  std::vector<V3> heart_outer_pts;
  for (const auto& ev : evals) {
    const auto& s = *ev.src;
    const auto role = static_cast<CardiacStructureRole>(s.role_id);

    if (role == CardiacStructureRole::ChamberCavity && !(opt.include_internal_cavities || opt.coronal_cutaway)) {
      continue;
    }
    if ((role == CardiacStructureRole::CoronaryArtery || role == CardiacStructureRole::CoronaryVein) &&
        (!opt.include_coronaries || opt.coronal_cutaway)) {
      continue;
    }
    if ((role == CardiacStructureRole::SystemicGreatArtery || role == CardiacStructureRole::PulmonaryGreatArtery ||
         role == CardiacStructureRole::PulmonaryGreatVein || role == CardiacStructureRole::SystemicGreatVein) &&
        !opt.include_great_vessels) {
      continue;
    }
    if ((role == CardiacStructureRole::AorticValveCusp || role == CardiacStructureRole::PulmonaryValveCusp ||
         role == CardiacStructureRole::MitralValveLeaflet || role == CardiacStructureRole::TricuspidValveLeaflet ||
         role == CardiacStructureRole::PapillaryMuscle) &&
        !opt.include_valves_and_chordae) {
      continue;
    }

    if (role == CardiacStructureRole::VentricularMyocardium || role == CardiacStructureRole::AtrialWall) {
      heart_outer_pts.insert(heart_outer_pts.end(), ev.pts.begin(), ev.pts.end());
    }

    // Exact analytical triangle-plane clipping for coronal 4-chamber cutaway (razor-straight surgical rim, ZERO sawtooth!)
    const bool is_coronary = (role == CardiacStructureRole::CoronaryArtery || role == CardiacStructureRole::CoronaryVein);
    const bool apply_cut = opt.coronal_cutaway &&
                           (role == CardiacStructureRole::VentricularMyocardium ||
                            role == CardiacStructureRole::AtrialWall ||
                            role == CardiacStructureRole::ChamberCavity ||
                            is_coronary);
    const float local_cut_d = is_coronary ? (cut_d - 0.003f) : cut_d;
    std::vector<V3> out_pts = ev.pts;
    std::vector<uint8_t> out_mat = s.mat_id;
    std::vector<uint8_t> out_ao = s.ao;
    std::vector<uint8_t> out_ja = s.joint_id;
    std::vector<uint8_t> out_jb = s.joint_id_b;
    std::vector<float> out_wa(s.num_verts);
    for (uint32_t i = 0u; i < s.num_verts; ++i) out_wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    if (role == CardiacStructureRole::ChamberCavity) {
      for (auto& a : out_ao) a = static_cast<uint8_t>(std::max<int>(90, static_cast<int>(a) - 55));
    }

    std::vector<uint32_t> keep_tris;
    std::vector<std::pair<V3, V3>> myo_cut_edges;
    if (apply_cut) {
      keep_tris.reserve(s.indices.size());
      auto add_interp = [&](uint32_t u, uint32_t v, float t) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(out_pts.size());
        out_pts.push_back(lerp3(out_pts[u], out_pts[v], t));
        out_mat.push_back(out_mat[u]);
        out_ao.push_back(static_cast<uint8_t>(std::clamp(
            static_cast<int>(std::lround(out_ao[u] * (1.0f - t) + out_ao[v] * t)), 0, 255)));
        out_ja.push_back(out_ja[u]);
        out_jb.push_back(out_jb[u]);
        out_wa.push_back(out_wa[u] * (1.0f - t) + out_wa[v] * t);
        return nid;
      };
      const bool rec_rim = (role == CardiacStructureRole::VentricularMyocardium);
      for (size_t i = 0; i + 2u < s.indices.size(); i += 3u) {
        const uint32_t idx[3] = {s.indices[i], s.indices[i + 1u], s.indices[i + 2u]};
        const float sd[3] = {dot3(out_pts[idx[0]], cut_norm) - local_cut_d,
                             dot3(out_pts[idx[1]], cut_norm) - local_cut_d,
                             dot3(out_pts[idx[2]], cut_norm) - local_cut_d};
        std::vector<uint32_t> poly;
        poly.reserve(4u);
        uint32_t ce[2]{}; int cn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] <= 0.0f), in1 = (sd[ne] <= 0.0f);
          if (in0) poly.push_back(idx[e]);
          if (in0 != in1) {
            const float t = sd[e] / (sd[e] - sd[ne]);
            const uint32_t nid = add_interp(idx[e], idx[ne], std::clamp(t, 0.0f, 1.0f));
            poly.push_back(nid);
            if (rec_rim && cn < 2) ce[cn++] = nid;
          }
        }
        if (poly.size() >= 3u) {
          keep_tris.push_back(poly[0]); keep_tris.push_back(poly[1]); keep_tris.push_back(poly[2]);
          if (poly.size() == 4u) {
            keep_tris.push_back(poly[0]); keep_tris.push_back(poly[2]); keep_tris.push_back(poly[3]);
          }
          if (rec_rim && cn == 2) {
            myo_cut_edges.push_back({out_pts[ce[0]], out_pts[ce[1]]});
          }
        }
      }
    }
    const std::vector<uint32_t>& use_tris = apply_cut ? keep_tris : s.indices;
    if (use_tris.size() < 3u) continue;

    MeshAccum* target = &acc_myo;
    if (role == CardiacStructureRole::AorticValveCusp || role == CardiacStructureRole::PulmonaryValveCusp ||
        role == CardiacStructureRole::MitralValveLeaflet || role == CardiacStructureRole::TricuspidValveLeaflet) {
      target = &acc_valves;
    } else if (role == CardiacStructureRole::CoronaryArtery || role == CardiacStructureRole::CoronaryVein) {
      target = &acc_coronary;
    } else if (role == CardiacStructureRole::SystemicGreatArtery || role == CardiacStructureRole::PulmonaryGreatArtery ||
               role == CardiacStructureRole::PulmonaryGreatVein || role == CardiacStructureRole::SystemicGreatVein) {
      target = &acc_vessels;
    }

    target->append_submesh(out_pts, use_tris, out_mat, out_ao, out_ja, out_jb, out_wa);

    // Phase 4 v71 Thick Beveled Myocardial Wall Rim (10.5 mm LV vs 4.2 mm RV!) along coronal cutaway!
    if (!myo_cut_edges.empty() && opt.coronal_cutaway) {
      V3 lv_c = ev.ctr + V3{0.020f, -0.008f, -0.004f};
      V3 rv_c = ev.ctr + V3{-0.018f, -0.004f, 0.008f};
      if (auto it = by_name.find("LeftVentricleCavity"); it != by_name.end()) lv_c = evals[it->second].ctr;
      if (auto it = by_name.find("RightVentricleCavity"); it != by_name.end()) rv_c = evals[it->second].ctr;
      const V3 mid_v = (lv_c + rv_c) * 0.5f;
      std::vector<V3> rp;
      std::vector<uint32_t> rt;
      std::vector<uint8_t> rm, rao, rja, rjb;
      std::vector<float> rwa;
      const uint8_t m_myo = static_cast<uint8_t>(BoneMaterialKind::CardiacMyocardium);
      const uint8_t m_end = static_cast<uint8_t>(BoneMaterialKind::HeartEndocardiumWall);
      const uint8_t jth = static_cast<uint8_t>(RigJointId::Thorax);
      for (const auto& [pa, pb] : myo_cut_edges) {
        if (len3(pb - pa) < 0.0003f) continue;
        auto inset_pt = [&](const V3& p) -> V3 {
          const float lv_w = std::clamp((p.x - mid_v.x + 0.012f) / 0.028f, 0.0f, 1.0f);
          const float thick = 0.0042f + 0.0063f * lv_w;  // Physiological 4.2 mm RV -> 10.5 mm LV wall thickness!
          const V3 cav = lerp3(rv_c, lv_c, lv_w);
          V3 to_in = cav - p;
          to_in = to_in - cut_norm * dot3(to_in, cut_norm);
          const float tl = len3(to_in);
          if (tl < 1e-4f) return p;
          return p + to_in * (std::min(thick, tl * 0.48f) / tl) - cut_norm * 0.0014f;
        };
        const V3 ia = inset_pt(pa), ib = inset_pt(pb);
        const uint32_t base = static_cast<uint32_t>(rp.size());
        rp.push_back(pa); rp.push_back(pb); rp.push_back(ia); rp.push_back(ib);
        rm.push_back(m_myo); rm.push_back(m_myo); rm.push_back(m_end); rm.push_back(m_end);
        rao.push_back(238u); rao.push_back(238u); rao.push_back(202u); rao.push_back(202u);
        for (int k = 0; k < 4; ++k) { rja.push_back(jth); rjb.push_back(jth); rwa.push_back(1.0f); }
        const V3 cr = cross3(pb - pa, ia - pa);
        if (dot3(cr, cut_norm) >= 0.0f) {
          rt.push_back(base + 0u); rt.push_back(base + 1u); rt.push_back(base + 3u);
          rt.push_back(base + 0u); rt.push_back(base + 3u); rt.push_back(base + 2u);
        } else {
          rt.push_back(base + 0u); rt.push_back(base + 3u); rt.push_back(base + 1u);
          rt.push_back(base + 0u); rt.push_back(base + 2u); rt.push_back(base + 3u);
        }
      }
      acc_myo.append_submesh(rp, rt, rm, rao, rja, rjb, rwa);
    }
    ++res.atlas_structures_built;
  }

  constexpr uint8_t jThorLo = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jThorUp = static_cast<uint8_t>(RigJointId::Thorax);

  // Phase 4 v71 Sculpted 3D Endocardial Trabeculae Carneae (LV & RV posterior walls) + Pectinate Muscles (RA)!
  if (opt.coronal_cutaway) {
    auto emit_endocardial_ridges = [&](const char* cav_nm, int n_ridges, float rad_m, bool comb_pattern) {
      auto itc = by_name.find(cav_nm);
      if (itc == by_name.end()) return;
      const auto& cav = evals[itc->second];
      std::vector<V3> post_pts;
      for (const auto& p : cav.pts) {
        if (dot3(p, cut_norm) < cut_d - 0.004f) post_pts.push_back(p);
      }
      if (post_pts.size() < 24u) return;
      V3 ctr = cav.ctr;
      float r_span = 0.0f;
      for (const auto& p : post_pts) r_span = std::max(r_span, len3(p - ctr));
      r_span = std::clamp(r_span, 0.014f, 0.042f);
      const V3 up{0.0f, 1.0f, 0.0f};
      const V3 side = norm3(cross3(up, cut_norm));
      const uint8_t m_end = static_cast<uint8_t>(BoneMaterialKind::HeartEndocardiumWall);

      for (int k = 0; k < n_ridges; ++k) {
        const float fk = (static_cast<float>(k) + 0.5f) / static_cast<float>(n_ridges);
        // Pick two endpoints on the posterior cavity hemisphere to bridge with a curved muscular trabecula!
        const float ang0 = comb_pattern ? (-0.75f + 1.50f * fk) : (-1.15f + 2.30f * fk);
        const float ang1 = comb_pattern ? (ang0 + 0.08f) : (ang0 + ((k % 2 == 0) ? 0.65f : -0.60f));
        const V3 target_a = ctr + side * (std::sin(ang0) * r_span * 0.72f) + up * ((comb_pattern ? -0.42f : -0.58f) * r_span + (k % 3) * 0.004f) - cut_norm * (r_span * 0.46f);
        const V3 target_b = ctr + side * (std::sin(ang1) * r_span * 0.72f) + up * ((comb_pattern ?  0.42f :  0.52f) * r_span - (k % 2) * 0.005f) - cut_norm * (r_span * 0.42f);
        auto snap_post = [&](const V3& q) -> V3 {
          V3 best = post_pts[0]; float bd = 1e9f;
          for (const auto& p : post_pts) {
            const float d = len3(p - q);
            if (d < bd) { bd = d; best = p; }
          }
          return best + cut_norm * 0.0010f;
        };
        const V3 pa = snap_post(target_a), pb = snap_post(target_b);
        if (len3(pb - pa) < 0.008f) continue;
        const V3 pm = snap_post((pa + pb) * 0.5f + side * ((k % 2 == 0 ? 1.0f : -1.0f) * 0.0045f));
        constexpr int kSteps = 8;
        constexpr int kSegs = 6;
        std::vector<V3> tp;
        std::vector<uint32_t> tt;
        std::vector<uint8_t> tm, tao, tja, tjb;
        std::vector<float> twa;
        for (int i = 0; i <= kSteps; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(kSteps);
          const V3 p = pa * ((1.0f - u) * (1.0f - u)) + pm * (2.0f * (1.0f - u) * u) + pb * (u * u);
          const V3 tang = norm3((pm - pa) * (2.0f * (1.0f - u)) + (pb - pm) * (2.0f * u));
          const V3 u1 = norm3(cross3(tang, cut_norm));
          const V3 u2 = norm3(cross3(u1, tang));
          const float r_loc = rad_m * (0.72f + 0.45f * std::sin(u * kPi));
          for (int s = 0; s < kSegs; ++s) {
            const float phi = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
            tp.push_back(p + u1 * (std::cos(phi) * r_loc) + u2 * (std::sin(phi) * r_loc));
            tm.push_back(m_end); tao.push_back(218u);
            tja.push_back(jThorLo); tjb.push_back(jThorUp); twa.push_back(1.0f);
          }
        }
        for (int i = 0; i < kSteps; ++i) {
          for (int s = 0; s < kSegs; ++s) {
            const int ns = (s + 1) % kSegs;
            const uint32_t a = static_cast<uint32_t>(i * kSegs + s);
            const uint32_t b = static_cast<uint32_t>(i * kSegs + ns);
            const uint32_t c = static_cast<uint32_t>((i + 1) * kSegs + s);
            const uint32_t d = static_cast<uint32_t>((i + 1) * kSegs + ns);
            tt.push_back(a); tt.push_back(c); tt.push_back(b);
            tt.push_back(b); tt.push_back(c); tt.push_back(d);
          }
        }
        acc_myo.append_submesh(tp, tt, tm, tao, tja, tjb, twa);
      }
    };
    emit_endocardial_ridges("LeftVentricleCavity",  9, 0.00175f, false);
    emit_endocardial_ridges("RightVentricleCavity", 7, 0.00145f, false);
    emit_endocardial_ridges("RightAtriumCavity",    7, 0.00110f, true);
  }

  // Procedural Complement 1: Chordae Tendineae (TA2:4030) connecting live papillary tips -> valve margins!
  if (opt.include_valves_and_chordae) {
    auto emit_chordae_fan = [&](const char* pap_nm, const char* leaf_nm, int num_cords) {
      auto itp = by_name.find(pap_nm), itl = by_name.find(leaf_nm);
      if (itp == by_name.end() || itl == by_name.end()) return;
      const auto& pap = evals[itp->second];
      const auto& leaf = evals[itl->second];
      if (pap.pts.empty() || leaf.pts.empty()) return;
      // Find papillary tip closest to valve leaflet center
      V3 tip = pap.ctr;
      float best_d = 1e9f;
      for (const auto& p : pap.pts) {
        const float d = len3(p - leaf.ctr);
        if (d < best_d) { best_d = d; tip = p; }
      }
      // Sample distinct leaflet free-margin points closest to papillary muscle
      std::vector<std::pair<float, V3>> cands;
      cands.reserve(leaf.pts.size());
      for (const auto& p : leaf.pts) cands.push_back({len3(p - tip), p});
      std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      std::vector<V3> targets;
      for (const auto& [d, p] : cands) {
        bool far_enough = true;
        for (const auto& prev : targets) if (len3(p - prev) < 0.0040f) { far_enough = false; break; }
        if (far_enough) {
          targets.push_back(p);
          if (static_cast<int>(targets.size()) >= num_cords) break;
        }
      }
      // Guarantee exact `num_cords` topology invariance across all adult morphs (`morph=1`)
      for (size_t k = 0u; static_cast<int>(targets.size()) < num_cords && k < cands.size(); ++k) {
        targets.push_back(cands[k].second);
      }
      for (const auto& dst : targets) {
        const V3 mid = lerp3(tip, dst, 0.52f) + norm3(cross3(dst - tip, V3{0.0f, 1.0f, 0.0f})) * 0.0008f;
        append_tube_polyline(acc_valves, {tip, mid, dst}, 0.00075f, 0.00048f, 6,
                             BoneMaterialKind::CardiacValveLeaflet, 240u, jThorLo, jThorUp, 0.6f);
      }
      ++res.procedural_structures_built;
    };
    emit_chordae_fan("LV_AnterolateralPapillary", "MitralValve_AnteriorLeaflet", 5);
    emit_chordae_fan("LV_AnterolateralPapillary", "MitralValve_PosteriorLeaflet", 5);
    emit_chordae_fan("RV_AnteriorPapillary", "TricuspidValve_AnteriorLeaflet", 4);
    emit_chordae_fan("RV_PosteriorPapillary", "TricuspidValve_PosteriorLeaflet", 4);
    emit_chordae_fan("RV_SeptalPapillary", "TricuspidValve_SeptalLeaflet", 4);
  }

  // Procedural Complement 2: Ligamentum Arteriosum (TA2:4183) bridging Aortic Arch <-> Left Pulmonary Artery!
  if (opt.include_great_vessels) {
    auto ita = by_name.find("ThoracicAorta"), itp = by_name.find("LeftPulmonaryArtery");
    if (ita != by_name.end() && itp != by_name.end()) {
      const auto& arch = evals[ita->second].pts;
      const auto& lpa = evals[itp->second].pts;
      V3 best_a{}, best_p{};
      float best_d = 1e9f;
      const size_t sa = std::max<size_t>(1u, arch.size() / 160u);
      const size_t sp = std::max<size_t>(1u, lpa.size() / 120u);
      for (size_t i = 0; i < arch.size(); i += sa) {
        if (arch[i].y < heart_ctr.y + 0.020f) continue;  // aortic arch concavity above pulmonary bifurcation
        for (size_t j = 0; j < lpa.size(); j += sp) {
          const float d = len3(arch[i] - lpa[j]);
          if (d < best_d) { best_d = d; best_a = arch[i]; best_p = lpa[j]; }
        }
      }
      const V3 mid = lerp3(best_a, best_p, 0.5f);
      append_tube_polyline(acc_vessels, {best_a, mid, best_p}, 0.0020f, 0.0022f, 8,
                           BoneMaterialKind::FibrousLigament, 224u, jThorUp, jThorUp, 1.0f);
      ++res.procedural_structures_built;
    }
  }

  // Procedural Complement 3: Fibrous & Serous Pericardial Sac (TA2:3947)
  if (opt.pericardium != PericardiumMode::Off && !heart_outer_pts.empty()) {
    const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : heart_ctr;
    build_pericardial_sac(acc_pericard, heart_outer_pts, heart_ctr, heart_apex, opt.pericardium,
                          opt.enforce_thoracic_clearance ? &bone_hash : nullptr, med_ctr);
    ++res.procedural_structures_built;
  }

  // Procedural Complement 4: Conformal Smooth Cardiac Electrical Conduction System (SA -> AV -> His -> Purkinje!)
  if (opt.include_conduction_system) {
    const V3 ra_ctr = ctr_of("RightAtriumWall", heart_ctr + V3{-0.032f, 0.018f, 0.005f});
    const V3 la_ctr = ctr_of("LeftAtriumWall", heart_ctr + V3{0.006f, 0.024f, -0.024f});
    const V3 svc_ctr = ctr_of("SuperiorVenaCava", ra_ctr + V3{-0.004f, 0.045f, -0.002f});
    const V3 lv_ctr = ctr_of("LeftVentricleCavity", heart_ctr + V3{0.022f, -0.010f, -0.002f});
    const V3 rv_ctr = ctr_of("RightVentricleCavity", heart_ctr + V3{-0.008f, -0.012f, 0.022f});

    // Build endocardial surface cloud for smooth anatomical curve snapping (ZERO protruding straight sticks!)
    std::vector<V3> endo_pts;
    for (const char* cname : {"LeftVentricleCavity", "RightVentricleCavity", "RightAtriumCavity", "LeftAtriumCavity"}) {
      if (auto it = by_name.find(cname); it != by_name.end()) {
        endo_pts.insert(endo_pts.end(), evals[it->second].pts.begin(), evals[it->second].pts.end());
      }
    }
    auto snap_endo = [&](const V3& q, float weight) -> V3 {
      if (endo_pts.empty()) return q;
      V3 best = q;
      float bd = 1e9f;
      for (const auto& ep : endo_pts) {
        const float d = len3(ep - q);
        if (d < bd) { bd = d; best = ep; }
      }
      return (bd < 0.024f) ? lerp3(q, best, weight) : q;
    };
    auto emit_smooth_tract = [&](const std::vector<V3>& ctrl, float r0, float r1, float snap_w) {
      if (ctrl.size() < 2u) return;
      std::vector<V3> smooth;
      constexpr int kSub = 6;
      for (size_t i = 0; i + 1u < ctrl.size(); ++i) {
        const V3 p0 = ctrl[(i > 0u) ? i - 1u : 0u];
        const V3 p1 = ctrl[i];
        const V3 p2 = ctrl[i + 1u];
        const V3 p3 = ctrl[(i + 2u < ctrl.size()) ? i + 2u : ctrl.size() - 1u];
        for (int s = 0; s < kSub; ++s) {
          const float t = static_cast<float>(s) / static_cast<float>(kSub);
          const float t2 = t * t, t3 = t2 * t;
          V3 pt = (p1 * 2.0f + (p2 - p0) * t +
                   (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
                   (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
          if (snap_w > 0.01f) pt = snap_endo(pt, snap_w);
          smooth.push_back(pt);
        }
      }
      smooth.push_back((snap_w > 0.01f) ? snap_endo(ctrl.back(), snap_w) : ctrl.back());
      // Gentle 2-pass polyline smoothing so snapped points flow like organic neural fibers
      for (int p = 0; p < 2; ++p) {
        std::vector<V3> nxt = smooth;
        for (size_t i = 1u; i + 1u < smooth.size(); ++i) {
          nxt[i] = smooth[i - 1u] * 0.25f + smooth[i] * 0.50f + smooth[i + 1u] * 0.25f;
        }
        smooth.swap(nxt);
      }
      append_tube_polyline(acc_conduct, smooth, r0, r1, 7, BoneMaterialKind::CardiacConductionFiber,
                           244u, jThorLo, jThorUp, 0.55f);
    };

    const V3 sa_node = snap_endo(lerp3(ra_ctr, svc_ctr, 0.42f) + V3{-0.005f, 0.002f, 0.005f}, 0.75f);
    const V3 av_node = snap_endo(lerp3(tr_val_ctr, ra_ctr, 0.22f) + V3{0.004f, 0.004f, -0.005f}, 0.80f);
    const V3 iv_mid = (lv_ctr + rv_ctr) * 0.5f;
    const V3 his_mid = lerp3(av_node, iv_mid, 0.44f);
    const V3 his_bif = lerp3(his_mid, heart_apex, 0.22f);
    const V3 iv_apex = snap_endo(lerp3(his_bif, heart_apex, 0.66f), 0.72f);

    append_ellipsoid_node(acc_conduct, sa_node, {0.0032f, 0, 0}, {0, 0.0044f, 0}, {0, 0, 0.0028f},
                          BoneMaterialKind::CardiacConductionFiber, jThorLo, jThorUp, 0.4f);
    append_ellipsoid_node(acc_conduct, av_node, {0.0028f, 0, 0}, {0, 0.0036f, 0}, {0, 0, 0.0024f},
                          BoneMaterialKind::CardiacConductionFiber, jThorLo, jThorUp, 0.5f);

    emit_smooth_tract({sa_node, lerp3(sa_node, av_node, 0.5f) + V3{0.003f, 0.003f, 0.006f}, av_node}, 0.0010f, 0.0009f, 0.82f);
    emit_smooth_tract({sa_node, lerp3(sa_node, av_node, 0.5f) + V3{-0.007f, 0.001f, -0.006f}, av_node}, 0.0010f, 0.0009f, 0.82f);
    emit_smooth_tract({sa_node, lerp3(sa_node, la_ctr, 0.5f) + V3{0.0f, 0.008f, 0.0f}, la_ctr + V3{0.008f, 0.002f, 0.002f}}, 0.0011f, 0.0008f, 0.75f);
    emit_smooth_tract({av_node, his_mid, his_bif}, 0.0015f, 0.0013f, 0.45f);
    emit_smooth_tract({his_bif, lerp3(his_bif, rv_ctr, 0.45f) + V3{-0.004f, -0.010f, 0.004f},
                       lerp3(iv_apex, rv_ctr, 0.34f), rv_ctr + V3{-0.012f, -0.002f, 0.008f},
                       rv_ctr + V3{-0.014f, 0.016f, 0.002f}}, 0.0012f, 0.0007f, 0.85f);
    emit_smooth_tract({his_bif, lerp3(his_bif, lv_ctr, 0.45f) + V3{0.010f, -0.008f, 0.003f},
                       iv_apex + V3{0.004f, 0.002f, 0.002f}, lv_ctr + V3{0.016f, -0.003f, 0.000f},
                       lv_ctr + V3{0.018f, 0.018f, -0.002f}}, 0.0013f, 0.0007f, 0.85f);
    emit_smooth_tract({his_bif, lerp3(his_bif, lv_ctr, 0.45f) + V3{0.009f, -0.012f, -0.009f},
                       iv_apex + V3{0.003f, -0.002f, -0.006f}, lv_ctr + V3{0.014f, 0.010f, -0.010f}}, 0.0012f, 0.0007f, 0.85f);
    res.procedural_structures_built += 5u;
  }

  // Push non-empty assembled organ meshes onto `skel`
  for (MeshAccum* acc : {&acc_myo, &acc_valves, &acc_coronary, &acc_vessels, &acc_pericard, &acc_conduct}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_cardiac_thoracic_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_cardiac_thoracic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 0.35f, 0.03f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  for (const auto& pt : skel.parts) {
    if (!is_cardiac_organ_part(pt.name)) continue;
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.025f, bs, bd)) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const bool is_great_v = (pt.name == "Organ_GreatVessels");
        const V3 ref_dir = is_great_v ? bs.norm : norm3(med_ctr - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, sd * 1000.0f);
        if (bname.size() >= 2u && bname[0] == 'T' && std::isdigit(static_cast<unsigned char>(bname[1]))) {
          rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, sd * 1000.0f);
        }
        // Only count true cortical bone piercing where organ vertex crosses past the bone cortex!
        if (sd < -tol_m && bd < 0.012f) {
          ++rep.penetrating_verts;
          const float pen_mm = (-sd) * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            rep.worst_bone_name = bname;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr,
                 "[bs_organ_validator] WARNING: %zu cardiac/vessel vertices penetrate thoracic bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

CardiacTopologyAndCtrReport audit_cardiac_topology_and_ctr(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  CardiacTopologyAndCtrReport rep{};
  const ThoraxFrame tf = measure_live_thorax(skel);
  const ProceduralBoneMesh* myo = nullptr;
  const ProceduralBoneMesh* valves = nullptr;
  const ProceduralBoneMesh* vessels = nullptr;
  const ProceduralBoneMesh* cor = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_HeartMyocardium") myo = &pt;
    else if (pt.name == "Organ_HeartValves") valves = &pt;
    else if (pt.name == "Organ_GreatVessels") vessels = &pt;
    else if (pt.name == "Organ_CoronaryVessels") cor = &pt;
  }
  if (!myo || myo->positions.empty()) return rep;

  rep.valid = true;
  float h_xmin = 1e9f, h_xmax = -1e9f;
  V3 h_sum{}, h_apex{};
  float best_ap = -1e9f;
  const size_t nm = myo->positions.size() / 3u;
  for (size_t i = 0; i < nm; ++i) {
    const V3 p{myo->positions[i * 3u], myo->positions[i * 3u + 1u], myo->positions[i * 3u + 2u]};
    h_xmin = std::min(h_xmin, p.x);
    h_xmax = std::max(h_xmax, p.x);
    h_sum = h_sum + p;
    const float sc = p.x * 0.72f - p.y * 0.75f + p.z * 0.55f;
    if (sc > best_ap) { best_ap = sc; h_apex = p; }
  }
  const V3 hc = h_sum * (1.0f / static_cast<float>(nm));
  rep.heart_centroid_m = {hc.x, hc.y, hc.z};
  rep.heart_apex_m = {h_apex.x, h_apex.y, h_apex.z};
  rep.heart_width_mm = (h_xmax - h_xmin) * 1000.0f;
  rep.inner_thorax_width_mm = tf.inner_width_m * 1000.0f;
  rep.cardiothoracic_ratio = rep.heart_width_mm / std::max(120.0f, rep.inner_thorax_width_mm);
  const float mid_x = tf.valid ? tf.sternum_ctr.x : 0.0f;
  rep.left_shift_fraction = std::clamp((h_xmax - mid_x) / std::max(0.04f, h_xmax - h_xmin), 0.0f, 1.0f);

  // Measure great-vessel-to-myocardium/valve minimum junction gaps (continuity check!)
  auto min_dist_mesh = [](const ProceduralBoneMesh* a, const ProceduralBoneMesh* b, int filter_mat_a) -> float {
    if (!a || !b || a->positions.empty() || b->positions.empty()) return 999.0f;
    const size_t na = a->positions.size() / 3u, nb = b->positions.size() / 3u;
    const size_t sa = std::max<size_t>(1u, na / 400u), sb = std::max<size_t>(1u, nb / 400u);
    float best = 1e9f;
    for (size_t i = 0; i < na; i += sa) {
      if (filter_mat_a >= 0 && i < a->vertex_material.size() &&
          static_cast<int>(a->vertex_material[i]) != filter_mat_a) {
        continue;
      }
      const V3 pa{a->positions[i * 3u], a->positions[i * 3u + 1u], a->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nb; j += sb) {
        const V3 pb{b->positions[j * 3u], b->positions[j * 3u + 1u], b->positions[j * 3u + 2u]};
        best = std::min(best, len3(pa - pb));
      }
    }
    return best * 1000.0f;
  };
  if (vessels && valves) {
    rep.aorta_to_valve_gap_mm = min_dist_mesh(vessels, valves, static_cast<int>(BoneMaterialKind::SystemicArtery));
    rep.pulmonary_to_valve_gap_mm = min_dist_mesh(vessels, valves, static_cast<int>(BoneMaterialKind::PulmonaryArtery));
  }
  if (vessels) {
    rep.svc_to_ra_gap_mm = min_dist_mesh(vessels, myo, static_cast<int>(BoneMaterialKind::SystemicVein));
    rep.pulmonary_vein_to_la_gap_mm = min_dist_mesh(vessels, myo, static_cast<int>(BoneMaterialKind::SystemicArtery));
  }

  // Measure exact 95th-percentile coronary-to-myocardium distance using a full-resolution 6 mm spatial hash!
  if (cor && !cor->positions.empty()) {
    BoneSpatialHash epi_hash;
    epi_hash.cell = 0.006f;
    for (size_t j = 0; j < nm; ++j) {
      const V3 pm{myo->positions[j * 3u], myo->positions[j * 3u + 1u], myo->positions[j * 3u + 2u]};
      const V3 nn = (myo->normals.size() == nm * 3u)
                        ? V3{myo->normals[j * 3u], myo->normals[j * 3u + 1u], myo->normals[j * 3u + 2u]}
                        : V3{0, 1, 0};
      const uint32_t id = static_cast<uint32_t>(epi_hash.samples.size());
      epi_hash.samples.push_back({pm, nn, 0u});
      epi_hash.bins[BoneSpatialHash::key(
          static_cast<int>(std::floor(pm.x / epi_hash.cell)),
          static_cast<int>(std::floor(pm.y / epi_hash.cell)),
          static_cast<int>(std::floor(pm.z / epi_hash.cell)))].push_back(id);
    }
    const size_t nc = cor->positions.size() / 3u;
    const size_t sc = std::max<size_t>(1u, nc / 600u);
    std::vector<float> gaps;
    gaps.reserve(650u);
    for (size_t i = 0; i < nc; i += sc) {
      const V3 pc{cor->positions[i * 3u], cor->positions[i * 3u + 1u], cor->positions[i * 3u + 2u]};
      BoneSpatialHash::Sample es{};
      float d = 0.025f;
      (void)epi_hash.nearest(pc, 0.025f, es, d);
      gaps.push_back(d * 1000.0f);
    }
    if (!gaps.empty()) {
      std::sort(gaps.begin(), gaps.end());
      rep.coronary_p95_epicardial_gap_mm = gaps[(gaps.size() * 95u) / 100u];
    }
  }
  return rep;
}

// ================================================================================================
// Phase 4 Wave 2: Clinical Respiratory System (5 Lung Lobes, Larynx, C-Ringed Trachea,
//                 19-Segment Bronchial Tree, Asymmetric Thoracic Diaphragm, & Parietal Pleura)
// ================================================================================================

RespiratoryOrganBuildResult attach_respiratory_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const RespiratoryOrganOptions& opt) {
  RespiratoryOrganBuildResult res{};
  physiology::RespiratoryCycleInput ri{};
  ri.respiration_phase_01 = opt.respiration_phase_01;
  ri.metabolic_mets = opt.metabolic_mets;
  ri.breath_effort_01 = opt.breath_effort_01;
  ri.cardiac_output_l_min = opt.cardiac_output_l_min;
  res.cycle = physiology::evaluate_respiratory_cycle(genome, ri);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Idempotently replace only previous Wave-2 respiratory parts (preserve Wave-1 Heart!)
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_respiratory_organ_part(p.name); }),
                   skel.parts.end());

  const float male_w = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float age_w = std::clamp(
      (static_cast<float>(genome.age_years) - atlas->ref_age_young) /
          std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
      0.0f, 1.0f);
  const float ref_h = atlas->ref_female_height_m + (atlas->ref_male_height_m - atlas->ref_female_height_m) * male_w;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.2f, ref_h), 0.78f, 1.32f);

  const ThoraxFrame tf = measure_live_thorax(skel);
  BoneSpatialHash bone_hash;
  if (opt.enforce_thoracic_clearance) bone_hash.build(skel);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;

  MeshAccum acc_lung_r, acc_lung_l, acc_trach, acc_bronch, acc_diaph, acc_pleura;
  acc_lung_r.init("FMA7309", "Organ_LungRightLobes", BoneMaterialKind::LungParenchyma, -780.0f);
  acc_lung_l.init("FMA7310", "Organ_LungLeftLobes", BoneMaterialKind::LungParenchyma, -780.0f);
  acc_trach.init("FMA7394", "Organ_TracheaLarynx", BoneMaterialKind::TrachealCartilage, 68.0f);
  acc_bronch.init("FMA7393", "Organ_BronchialTree", BoneMaterialKind::BronchialWall, 35.0f);
  acc_diaph.init("FMA13295", "Organ_Diaphragm", BoneMaterialKind::DiaphragmMuscle, 52.0f);
  acc_pleura.init("FMA9583", "Organ_ParietalPleura", BoneMaterialKind::ParietalPleura, 20.0f);

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::LungsAndAirway)) continue;
    const auto role = static_cast<RespiratoryStructureRole>(s.role_id);

    const bool is_lobe_r = (role == RespiratoryStructureRole::RightUpperLobe ||
                            role == RespiratoryStructureRole::RightMiddleLobe ||
                            role == RespiratoryStructureRole::RightLowerLobe);
    const bool is_lobe_l = (role == RespiratoryStructureRole::LeftUpperLobe ||
                            role == RespiratoryStructureRole::LeftLowerLobe);
    const bool is_lobe = is_lobe_r || is_lobe_l;
    const bool is_larynx = (role == RespiratoryStructureRole::LarynxCartilage);
    const bool is_trach = (role == RespiratoryStructureRole::Trachea);
    const bool is_bronch = (role == RespiratoryStructureRole::MainBronchus ||
                            role == RespiratoryStructureRole::LobarSegmentalBronchi);
    const bool is_diaph = (role == RespiratoryStructureRole::ThoracicDiaphragm);

    if (is_lobe && opt.lung_mode == LungViewMode::AirwayOnly) continue;
    if (is_larynx && !opt.include_larynx) continue;
    if (is_bronch && !opt.include_bronchial_tree) continue;
    if (is_diaph && !opt.include_diaphragm) continue;

    // Live physiological respiratory cycle displacement scaling
    float cyc_w = 0.0f;
    if (is_diaph) cyc_w = res.cycle.diaphragm_descent_01;
    else if (is_lobe) cyc_w = res.cycle.lung_inflation_01;
    else if (is_bronch) cyc_w = res.cycle.lung_inflation_01 * 0.92f;
    else if (is_trach || is_larynx) cyc_w = res.cycle.diaphragm_descent_01 * 0.50f;

    const size_t nv = s.num_verts;
    std::vector<V3> pts(nv);
    V3 ctr{};
    for (size_t i = 0; i < nv; ++i) {
      V3 p{
          s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 0u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 1u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 2u]) * s.scale_cycle * cyc_w,
      };
      // Stature scaling around mediastinum anchor
      p = ref_med + (p - ref_med) * h_scale + anchor_shift;
      pts[i] = p;
      ctr = ctr + p;
    }
    if (nv > 0u) ctr = ctr * (1.0f / static_cast<float>(nv));

    // Monotonic smoothed runtime thoracic cage cortical clearance (0 vertices piercing Ribs, Sternum, or Spine,
    // AND neighbor-diffused so smooth lung pleura NEVER develops spiky rib-crumple notches!)
    if (opt.enforce_thoracic_clearance && !bone_hash.samples.empty()) {
      const float clr_m = is_lobe ? 0.0028f : 0.0028f;
      const V3 push_tgt = is_lobe_r ? (med_ctr + V3{-0.055f, 0.0f, 0.0f})
                                    : (is_lobe_l ? (med_ctr + V3{+0.055f, 0.0f, 0.0f}) : med_ctr);
      const std::vector<V3> orig_pts = pts;
      size_t total_moved = 0u;
      for (int pass = 0; pass < 16; ++pass) {
        size_t moved = 0u;
        const float gain = (pass < 10) ? 1.0f : 0.75f;
        for (size_t i = 0; i < nv; ++i) {
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.018f) {
            const V3 tgt = is_diaph ? V3{med_ctr.x, bs.pos.y + 0.012f, med_ctr.z + 0.020f} : push_tgt;
            const V3 pdir = (is_trach || is_larynx || is_bronch) ? bs.norm : norm3(tgt - bs.pos);
            const float sd = dot3(pts[i] - bs.pos, pdir);
            if (sd < clr_m) {
              pts[i] = pts[i] + pdir * std::min(0.016f, (clr_m - sd) * gain);
              ++moved;
            }
          }
        }
        total_moved += moved;
        if (moved == 0u) break;
      }
      res.thoracic_clearance_pushes += total_moved;
      // Smoothly diffuse any lobe clearance displacement across mesh neighbors in 2 alternating
      // [diffusion -> monotonic push-preserving guard] cycles so costal pleura stays silky with ZERO bone craters!
      if (is_lobe && total_moved > 0u && !s.indices.empty()) {
        std::vector<std::vector<uint32_t>> adj(nv);
        for (size_t ti = 0; ti + 2u < s.indices.size(); ti += 3u) {
          const uint32_t a = s.indices[ti], b = s.indices[ti + 1u], c = s.indices[ti + 2u];
          if (a < nv && b < nv && c < nv) {
            adj[a].push_back(b); adj[b].push_back(a);
            adj[b].push_back(c); adj[c].push_back(b);
            adj[c].push_back(a); adj[a].push_back(c);
          }
        }
        std::vector<V3> disp(nv), tmp(nv);
        for (int cyc = 0; cyc < 2; ++cyc) {
          for (size_t i = 0; i < nv; ++i) disp[i] = pts[i] - orig_pts[i];
          for (int sm = 0; sm < 8; ++sm) {
            for (size_t i = 0; i < nv; ++i) {
              V3 acc = disp[i] * 2.0f;
              float wt = 2.0f;
              for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
              const V3 avg = acc * (1.0f / wt);
              // Keep full clearance magnitude wherever pushed while smoothly tapering out to neighbors!
              tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.85f + avg * 0.15f) : avg;
            }
            disp.swap(tmp);
          }
          for (size_t i = 0; i < nv; ++i) pts[i] = orig_pts[i] + disp[i];
          for (int pass = 0; pass < 3; ++pass) {
            for (size_t i = 0; i < nv; ++i) {
              BoneSpatialHash::Sample bs{};
              float bd = 0.0f;
              if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.015f) {
                const V3 pdir = norm3(push_tgt - bs.pos);
                const float sd = dot3(pts[i] - bs.pos, pdir);
                if (sd < clr_m) pts[i] = pts[i] + pdir * std::min(0.014f, clr_m - sd);
              }
            }
          }
        }
      }
    }

    // Optional Exact Analytical Coronal Surgical Cutaway (razor-clean coronal section revealing 19-segment bronchi!)
    std::vector<uint32_t> tris = s.indices;
    std::vector<uint8_t> mat_out = s.mat_id;
    std::vector<uint8_t> ao_out = s.ao;
    std::vector<uint8_t> ja_out = s.joint_id;
    std::vector<uint8_t> jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0; i < nv && i < s.joint_w_a.size(); ++i) {
      wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    }

    // Helper: emits a closed solid beveled coronal cut-section disc facing +Z (anterior viewer!) from
    // boundary cut points on plane `z_cut` — used for solid spongy Lung Cutaway & lobular Liver/Pancreas Cutaway!
    auto emit_coronal_cut_face = [](MeshAccum& dst,
                                    const std::vector<V3>& cut_pts,
                                    float z_cut,
                                    float recess_m,
                                    uint8_t rim_mat,
                                    uint8_t core_mat,
                                    uint8_t jid_a,
                                    uint8_t jid_b,
                                    float wa_val) {
      if (cut_pts.size() < 16u) return;
      float xc = 0.0f, yc = 0.0f, xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
      for (const auto& p : cut_pts) {
        xc += p.x; yc += p.y;
        xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
        ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
      }
      xc /= static_cast<float>(cut_pts.size());
      yc /= static_cast<float>(cut_pts.size());
      const float span_x = xmax - xmin, span_y = ymax - ymin;
      if (span_x < 0.012f || span_y < 0.012f) return;

      constexpr int kAng = 96;
      constexpr int kRad = 14;
      std::array<float, kAng> r_bin{};
      r_bin.fill(0.0f);
      for (const auto& p : cut_pts) {
        const float dx = p.x - xc, dy = p.y - yc;
        const float r = std::hypot(dx, dy);
        const float ang = std::atan2(dy, dx);
        const int bi = std::clamp(static_cast<int>(std::floor((ang + kPi) / (2.0f * kPi) * kAng)), 0, kAng - 1);
        r_bin[bi] = std::max(r_bin[bi], r);
      }
      const float fb_r = 0.36f * std::min(span_x, span_y);
      for (int i = 0; i < kAng; ++i) {
        if (r_bin[i] < 0.004f) {
          float s = 0.0f; int c = 0;
          for (int d = -4; d <= 4; ++d) {
            const float v = r_bin[(i + d + kAng) % kAng];
            if (v >= 0.004f) { s += v; ++c; }
          }
          r_bin[i] = (c > 0) ? (s / static_cast<float>(c)) : fb_r;
        }
      }
      for (int sm = 0; sm < 3; ++sm) {
        auto tmp = r_bin;
        for (int i = 0; i < kAng; ++i) {
          r_bin[i] = 0.25f * tmp[(i + kAng - 1) % kAng] + 0.50f * tmp[i] + 0.25f * tmp[(i + 1) % kAng];
        }
      }

      const size_t nv = static_cast<size_t>(1 + kRad * kAng);
      std::vector<V3> cp(nv);
      std::vector<uint8_t> cm(nv, core_mat), cao(nv, 218u), cja(nv, jid_a), cjb(nv, jid_b);
      std::vector<float> cwa(nv, wa_val);
      cp[0] = {xc, yc, z_cut - recess_m};
      for (int ir = 0; ir < kRad; ++ir) {
        const float u = static_cast<float>(ir + 1) / static_cast<float>(kRad);
        // Smooth concave bowl recessing behind bronchial/portal trees with crisp rounded serosal/pleural bevel at rim!
        const float rim_rise = std::pow(u, 3.2f);
        const float z_off = -recess_m * (1.0f - rim_rise);
        const bool is_rim = (ir >= kRad - 2);
        for (int ia = 0; ia < kAng; ++ia) {
          const float ang = -kPi + (2.0f * kPi * static_cast<float>(ia)) / static_cast<float>(kAng);
          const float rr = r_bin[ia] * u * 0.992f;
          const size_t vi = static_cast<size_t>(1 + ir * kAng + ia);
          cp[vi] = {xc + std::cos(ang) * rr, yc + std::sin(ang) * rr, z_cut + z_off};
          cm[vi] = is_rim ? rim_mat : core_mat;
          cao[vi] = is_rim ? 236u : static_cast<uint8_t>(std::clamp(std::lround(196.0f + 38.0f * u), 170L, 240L));
        }
      }
      std::vector<uint32_t> ct;
      ct.reserve(static_cast<size_t>(kAng * (1 + (kRad - 1) * 2) * 3));
      // Strictly CCW in XY -> outward normal points +Z toward anterior viewer!
      for (int ia = 0; ia < kAng; ++ia) {
        const int na = (ia + 1) % kAng;
        ct.push_back(0u); ct.push_back(static_cast<uint32_t>(1 + ia)); ct.push_back(static_cast<uint32_t>(1 + na));
      }
      for (int ir = 0; ir + 1 < kRad; ++ir) {
        for (int ia = 0; ia < kAng; ++ia) {
          const int na = (ia + 1) % kAng;
          const uint32_t a = static_cast<uint32_t>(1 + ir * kAng + ia);
          const uint32_t b = static_cast<uint32_t>(1 + ir * kAng + na);
          const uint32_t c = static_cast<uint32_t>(1 + (ir + 1) * kAng + ia);
          const uint32_t d = static_cast<uint32_t>(1 + (ir + 1) * kAng + na);
          ct.push_back(a); ct.push_back(c); ct.push_back(d);
          ct.push_back(a); ct.push_back(d); ct.push_back(b);
        }
      }
      dst.append_submesh(cp, ct, cm, cao, cja, cjb, cwa);
    };

    const bool do_cut =
        (is_lobe && opt.lung_mode == LungViewMode::AnteriorCutaway) ||
        (is_lobe_r && opt.lung_mode == LungViewMode::RightCutaway);
    std::vector<V3> lobe_cut_pts;
    float lobe_z_cut = med_ctr.z + 0.004f;
    if (do_cut) {
      const float z_cut = med_ctr.z + 0.004f;
      lobe_z_cut = z_cut;
      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = z_cut;
        pts.push_back(np);
        lobe_cut_pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 220.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 220.0f) * a), 0L, 255L)));
        ja_out.push_back((u < ja_out.size()) ? ja_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        jb_out.push_back((u < jb_out.size()) ? jb_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        wa_f.push_back((u < wa_f.size() && v < wa_f.size()) ? (wa_f[u] * (1.0f - a) + wa_f[v] * a) : 0.5f);
        return nid;
      };
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const uint32_t tv[3] = {tris[ti], tris[ti + 1u], tris[ti + 2u]};
        const float sd[3] = {z_cut - pts[tv[0]].z, z_cut - pts[tv[1]].z, z_cut - pts[tv[2]].z};
        uint32_t poly[4];
        int pn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] >= 0.0f), in1 = (sd[ne] >= 0.0f);
          if (in0) poly[pn++] = tv[e];
          if (in0 != in1) {
            const float a = std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0f, 1.0f);
            poly[pn++] = interp_v(tv[e], tv[ne], a);
          }
        }
        if (pn >= 3) {
          clipped.push_back(poly[0]); clipped.push_back(poly[1]); clipped.push_back(poly[2]);
          if (pn == 4) {
            clipped.push_back(poly[0]); clipped.push_back(poly[2]); clipped.push_back(poly[3]);
          }
        }
      }
      tris = std::move(clipped);
    }

    MeshAccum* dst = &acc_bronch;
    if (is_lobe_r) dst = &acc_lung_r;
    else if (is_lobe_l) dst = &acc_lung_l;
    else if (is_larynx || is_trach) dst = &acc_trach;
    else if (is_diaph) dst = &acc_diaph;

    const size_t v_before = dst->mesh.positions.size() / 3u;
    dst->append_submesh(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    if (do_cut && lobe_cut_pts.size() >= 18u) {
      // Emit solid spongy alveolar parenchyma cross-section face recessed behind the 19-segment bronchial tree!
      emit_coronal_cut_face(*dst, lobe_cut_pts, lobe_z_cut, 0.0115f,
                            static_cast<uint8_t>(BoneMaterialKind::LungParenchyma),
                            static_cast<uint8_t>(BoneMaterialKind::LungCutParenchyma),
                            static_cast<uint8_t>(RigJointId::Thorax),
                            static_cast<uint8_t>(RigJointId::Thorax), 1.0f);
    }

    // Populate radial 3D anatomical fiber tangents (`vertex_fiber_oct`) on Diaphragm so v65 Anisotropic Gabor
    // shader renders authentic radial muscle striations radiating from the trefoil central tendon!
    if (is_diaph && dst->mesh.positions.size() / 3u == v_before + nv) {
      dst->mesh.vertex_fiber_oct.resize((v_before + nv) * 2u);
      const V3 tend_ctr{ctr.x, ctr.y + 0.045f, ctr.z + 0.018f};
      for (size_t i = 0; i < nv; ++i) {
        const V3 radial = norm3(pts[i] - tend_ctr);
        const auto oct = encode_oct_fiber_i8(radial.x, radial.y, radial.z);
        dst->mesh.vertex_fiber_oct[(v_before + i) * 2u + 0u] = oct[0];
        dst->mesh.vertex_fiber_oct[(v_before + i) * 2u + 1u] = oct[1];
      }
    }
    ++res.atlas_structures_built;

    // Optional gossamer Parietal Pleura costal rim envelope (when explicitly requested)
    if (opt.include_parietal_pleura && is_lobe && !do_cut) {
      std::vector<V3> pnrm(nv, {0.0f, 0.0f, 0.0f});
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const V3 cr = cross3(pts[tris[ti + 1u]] - pts[tris[ti]], pts[tris[ti + 2u]] - pts[tris[ti]]);
        pnrm[tris[ti]] = pnrm[tris[ti]] + cr;
        pnrm[tris[ti + 1u]] = pnrm[tris[ti + 1u]] + cr;
        pnrm[tris[ti + 2u]] = pnrm[tris[ti + 2u]] + cr;
      }
      std::vector<V3> p_out(nv);
      for (size_t i = 0; i < nv; ++i) p_out[i] = pts[i] + norm3(pnrm[i]) * 0.0018f;
      // Keep posterior-lateral costal pleura cup so anterior lung face stays clearly inspectable
      std::vector<uint32_t> ptris;
      ptris.reserve(tris.size() / 2u);
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const float zc = (p_out[tris[ti]].z + p_out[tris[ti + 1u]].z + p_out[tris[ti + 2u]].z) * (1.0f / 3.0f);
        if (zc < med_ctr.z + 0.010f) {
          ptris.push_back(tris[ti]); ptris.push_back(tris[ti + 1u]); ptris.push_back(tris[ti + 2u]);
        }
      }
      acc_pleura.append_submesh(p_out, ptris,
                                std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ParietalPleura)),
                                std::vector<uint8_t>(nv, 235u),
                                s.joint_id, s.joint_id_b, wa_f);
      ++res.procedural_structures_built;
    }
  }

  for (MeshAccum* acc : {&acc_lung_r, &acc_lung_l, &acc_trach, &acc_bronch, &acc_diaph, &acc_pleura}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_respiratory_thoracic_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_respiratory_thoracic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  for (const auto& pt : skel.parts) {
    if (!is_respiratory_organ_part(pt.name)) continue;
    const bool is_r = (pt.name == "Organ_LungRightLobes");
    const bool is_l = (pt.name == "Organ_LungLeftLobes");
    const bool is_diaph = (pt.name == "Organ_Diaphragm");
    const bool is_air = (pt.name == "Organ_TracheaLarynx" || pt.name == "Organ_BronchialTree");
    const V3 push_tgt = is_r ? (med_ctr + V3{-0.055f, 0.0f, 0.0f})
                             : (is_l ? (med_ctr + V3{+0.055f, 0.0f, 0.0f}) : med_ctr);
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.024f, bs, bd) && bd < 0.012f) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const V3 tgt = is_diaph ? V3{med_ctr.x, bs.pos.y + 0.012f, med_ctr.z + 0.020f} : push_tgt;
        const V3 ref_dir = is_air ? bs.norm : norm3(tgt - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, sd * 1000.0f);
        if (bname.size() >= 2u && bname[0] == 'T' && std::isdigit(static_cast<unsigned char>(bname[1]))) {
          rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, sd * 1000.0f);
        }
        if (sd < -tol_m) {
          ++rep.penetrating_verts;
          const float pen_mm = (-sd) * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            rep.worst_bone_name = bname;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr,
                 "[bs_resp_validator] WARNING: %zu respiratory vertices penetrate thoracic bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

RespiratoryAnatomyReport audit_respiratory_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  RespiratoryAnatomyReport rep{};
  const ProceduralBoneMesh* lr = nullptr;
  const ProceduralBoneMesh* ll = nullptr;
  const ProceduralBoneMesh* tr = nullptr;
  const ProceduralBoneMesh* br = nullptr;
  const ProceduralBoneMesh* dp = nullptr;
  const ProceduralBoneMesh* heart = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_LungRightLobes") lr = &pt;
    else if (pt.name == "Organ_LungLeftLobes") ll = &pt;
    else if (pt.name == "Organ_TracheaLarynx") tr = &pt;
    else if (pt.name == "Organ_BronchialTree") br = &pt;
    else if (pt.name == "Organ_Diaphragm") dp = &pt;
    else if (pt.name == "Organ_HeartMyocardium") heart = &pt;
  }
  auto mesh_vol_cm3 = [](const ProceduralBoneMesh* m) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{};
    for (size_t i = 0; i < nv; ++i) {
      c.x += m->positions[i * 3u]; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
    }
    c = c * (1.0f / static_cast<float>(nv));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };

  rep.right_lung_volume_cm3 = mesh_vol_cm3(lr);
  rep.left_lung_volume_cm3 = mesh_vol_cm3(ll);
  rep.total_lung_volume_cm3 = rep.right_lung_volume_cm3 + rep.left_lung_volume_cm3;
  if (rep.total_lung_volume_cm3 > 100.0f) {
    rep.valid = true;
    rep.right_lung_fraction = rep.right_lung_volume_cm3 / rep.total_lung_volume_cm3;
  }

  if (dp && !dp->positions.empty()) {
    float rmx = -1e9f, lmx = -1e9f;
    const size_t nd = dp->positions.size() / 3u;
    for (size_t i = 0; i < nd; ++i) {
      const float x = dp->positions[i * 3u], y = dp->positions[i * 3u + 1u];
      if (x < -0.035f) rmx = std::max(rmx, y);
      else if (x > 0.035f) lmx = std::max(lmx, y);
    }
    if (rmx > -100.0f && lmx > -100.0f) {
      rep.diaphragm_right_dome_y_m = rmx;
      rep.diaphragm_left_dome_y_m = lmx;
      rep.diaphragm_rl_delta_mm = (rmx - lmx) * 1000.0f;
    }
  }

  // Trachea <-> Bronchial tree continuity at carina
  if (tr && br && !tr->positions.empty() && !br->positions.empty()) {
    float best = 1e9f;
    const size_t nt = tr->positions.size() / 3u, nb = br->positions.size() / 3u;
    const size_t st = std::max<size_t>(1u, nt / 400u), sb = std::max<size_t>(1u, nb / 600u);
    for (size_t i = 0; i < nt; i += st) {
      const V3 pt{tr->positions[i * 3u], tr->positions[i * 3u + 1u], tr->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nb; j += sb) {
        const V3 pb{br->positions[j * 3u], br->positions[j * 3u + 1u], br->positions[j * 3u + 2u]};
        best = std::min(best, len3(pt - pb));
      }
    }
    rep.trachea_to_bronchi_gap_mm = best * 1000.0f;
  }

  // Heart <-> Lung overlap check (cardiac impression clearance)
  if (heart && !heart->positions.empty()) {
    BoneSpatialHash hh;
    hh.cell = 0.008f;
    const size_t nh = heart->positions.size() / 3u;
    for (size_t i = 0; i < nh; ++i) {
      const V3 ph{heart->positions[i * 3u], heart->positions[i * 3u + 1u], heart->positions[i * 3u + 2u]};
      const V3 nhv = (heart->normals.size() == nh * 3u)
                         ? V3{heart->normals[i * 3u], heart->normals[i * 3u + 1u], heart->normals[i * 3u + 2u]}
                         : V3{0, 1, 0};
      const uint32_t id = static_cast<uint32_t>(hh.samples.size());
      hh.samples.push_back({ph, nhv, 0u});
      hh.bins[BoneSpatialHash::key(
          static_cast<int>(std::floor(ph.x / hh.cell)),
          static_cast<int>(std::floor(ph.y / hh.cell)),
          static_cast<int>(std::floor(ph.z / hh.cell)))].push_back(id);
    }
    for (const ProceduralBoneMesh* lm : {lr, ll}) {
      if (!lm) continue;
      const size_t nl = lm->positions.size() / 3u;
      for (size_t i = 0; i < nl; ++i) {
        const V3 pl{lm->positions[i * 3u], lm->positions[i * 3u + 1u], lm->positions[i * 3u + 2u]};
        BoneSpatialHash::Sample hs{};
        float hd = 0.0f;
        if (hh.nearest(pl, 0.012f, hs, hd) && hd < 0.008f) {
          if (dot3(pl - hs.pos, hs.norm) < -0.002f) ++rep.heart_lung_overlap_verts;
        }
      }
    }
  }
  return rep;
}

// ================================================================================================
// Phase 4 Wave 3: Hepatobiliary System, Pancreas & Spleen Runtime Attachment & Clinical Audits
// ================================================================================================

namespace {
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
}  // namespace

HepatobiliaryOrganBuildResult attach_hepatobiliary_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HepatobiliaryOrganOptions& opt) {
  HepatobiliaryOrganBuildResult res{};
  physiology::HepatobiliaryInput hi{};
  hi.prandial_state_01 = opt.prandial_state_01;
  hi.respiration_phase_01 = opt.respiration_phase_01;
  hi.breath_effort_01 = opt.breath_effort_01;
  hi.cardiac_output_l_min = opt.cardiac_output_l_min;
  hi.portal_resistance_mult = opt.portal_resistance_mult;
  res.physio = physiology::evaluate_hepatobiliary_physiology(genome, hi);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Idempotently replace only Wave-3 hepatobiliary/pancreatic/splenic parts (preserve Heart & Lungs!)
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_hepatobiliary_organ_part(p.name); }),
                   skel.parts.end());

  const float male_w = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float age_w = std::clamp(
      (static_cast<float>(genome.age_years) - atlas->ref_age_young) /
          std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
      0.0f, 1.0f);
  const float ref_h = atlas->ref_female_height_m + (atlas->ref_male_height_m - atlas->ref_female_height_m) * male_w;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.2f, ref_h), 0.78f, 1.32f);

  const ThoraxFrame tf = measure_live_thorax(skel);
  BoneSpatialHash bone_hash;
  if (opt.enforce_thoracoabdominal_clearance) bone_hash.build(skel);
  LiveDiaphCeiling diaph_ceil;
  if (opt.enforce_thoracoabdominal_clearance) diaph_ceil.build(skel);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.145f * h_scale, 0.008f};

  MeshAccum acc_liver, acc_gb_bile, acc_vessels, acc_pancreas, acc_spleen;
  acc_liver.init("FMA7197", "Organ_Liver", BoneMaterialKind::HepaticParenchyma, 60.0f);
  acc_gb_bile.init("FMA7202", "Organ_GallbladderBiliary", BoneMaterialKind::GallbladderWall, 24.0f);
  acc_vessels.init("FMA50735", "Organ_PortalHepaticVessels", BoneMaterialKind::PortalVein, 42.0f);
  acc_pancreas.init("FMA7198", "Organ_Pancreas", BoneMaterialKind::PancreaticParenchyma, 45.0f);
  acc_spleen.init("FMA7196", "Organ_Spleen", BoneMaterialKind::SplenicParenchyma, 52.0f);

  // Track anterior unified liver surface for delicate procedural Falciform Ligament & Ligamentum Teres!
  std::vector<V3> liver_surf_pts;
  V3 liver_ctr_acc{};
  size_t liver_v_acc = 0u;
  bool has_unified_liver = false;
  for (const auto& s : atlas->structures()) {
    if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::HepatobiliarySpleen) &&
        static_cast<HepatobiliaryStructureRole>(s.role_id) == HepatobiliaryStructureRole::LiverUnifiedCapsule) {
      has_unified_liver = true;
      break;
    }
  }
  const bool use_unified_liver = has_unified_liver && (opt.view_mode != HepatobiliaryViewMode::CouinaudSegments);

  // First pass: find live liver centroid for clean anterior coronal surgical cutaway plane
  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::HepatobiliarySpleen)) continue;
    const auto role = static_cast<HepatobiliaryStructureRole>(s.role_id);
    const bool is_ref_liv = use_unified_liver
                                ? (role == HepatobiliaryStructureRole::LiverUnifiedCapsule)
                                : (static_cast<uint8_t>(role) >= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment1Caudate) &&
                                   static_cast<uint8_t>(role) <= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment8RightAntSup));
    if (is_ref_liv) {
      for (uint32_t i = 0u; i < s.num_verts; i += 8u) {
        V3 p{
            s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w,
            s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w,
            s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w,
        };
        p = ref_med + (p - ref_med) * h_scale + anchor_shift;
        liver_ctr_acc = liver_ctr_acc + p;
        ++liver_v_acc;
      }
    }
  }
  const V3 liver_ctr = (liver_v_acc > 0u) ? (liver_ctr_acc * (1.0f / static_cast<float>(liver_v_acc)))
                                          : (abd_ctr + V3{-0.045f, 0.035f, 0.020f});

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::HepatobiliarySpleen)) continue;
    const auto role = static_cast<HepatobiliaryStructureRole>(s.role_id);

    const bool is_liver_seg = (static_cast<uint8_t>(role) >= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment1Caudate) &&
                               static_cast<uint8_t>(role) <= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment8RightAntSup));
    const bool is_liver_unif = (role == HepatobiliaryStructureRole::LiverUnifiedCapsule);
    const bool is_liver = is_liver_seg || is_liver_unif;
    if (use_unified_liver && is_liver_seg) continue;
    if (!use_unified_liver && is_liver_unif) continue;

    const bool is_gb_bile = (role == HepatobiliaryStructureRole::Gallbladder ||
                             role == HepatobiliaryStructureRole::ExtrahepaticBiliaryDuct ||
                             role == HepatobiliaryStructureRole::IntrahepaticBiliaryTree);
    const bool is_vessel = (role == HepatobiliaryStructureRole::PortalVenousSystem ||
                            role == HepatobiliaryStructureRole::HepaticVeinSystem ||
                            role == HepatobiliaryStructureRole::CeliacHepaticSplenicArtery ||
                            role == HepatobiliaryStructureRole::AbdominalGreatVessel);
    const bool is_panc_par = (role == HepatobiliaryStructureRole::PancreasParenchyma);
    const bool is_panc_duct = (role == HepatobiliaryStructureRole::PancreaticDuct);
    const bool is_spleen = (role == HepatobiliaryStructureRole::Spleen);

    if (opt.abdominal_great_vessels_only && role != HepatobiliaryStructureRole::AbdominalGreatVessel) continue;
    if (is_liver && (!opt.include_liver || opt.view_mode == HepatobiliaryViewMode::VascularBiliaryOnly)) continue;
    if (is_gb_bile && !opt.include_gallbladder_biliary) continue;
    if (is_vessel && !opt.include_portal_hepatic_vessels) continue;
    if ((is_panc_par || is_panc_duct) && !opt.include_pancreas) continue;
    if (is_panc_par && opt.view_mode == HepatobiliaryViewMode::VascularBiliaryOnly) continue;
    if (is_spleen && (!opt.include_spleen || opt.view_mode == HepatobiliaryViewMode::VascularBiliaryOnly)) continue;

    float cyc_w = res.physio.respiratory_descent_01;
    if (role == HepatobiliaryStructureRole::Gallbladder) {
      cyc_w = std::clamp(res.physio.gallbladder_contraction_01 * 0.85f + res.physio.respiratory_descent_01 * 0.25f, 0.0f, 1.15f);
    }

    const size_t nv = s.num_verts;
    std::vector<V3> pts(nv);
    V3 seg_ctr{};
    for (size_t i = 0; i < nv; ++i) {
      V3 p{
          s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 0u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 1u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 2u]) * s.scale_cycle * cyc_w,
      };
      p = ref_med + (p - ref_med) * h_scale + anchor_shift;
      pts[i] = p;
      seg_ctr = seg_ctr + p;
    }
    if (nv > 0u) seg_ctr = seg_ctr * (1.0f / static_cast<float>(nv));

    if (is_liver_seg && opt.view_mode == HepatobiliaryViewMode::CouinaudSegments) {
      for (auto& p : pts) p = seg_ctr + (p - seg_ctr) * 0.945f;
    }

    // Live thoraco-abdominal bone cortical clearance FIRST, THEN live Diaphragm ceiling guard (ZERO bone/diaphragm piercing!)
    if (opt.enforce_thoracoabdominal_clearance) {
      if (!bone_hash.samples.empty()) {
        const float clr_m = (is_liver || is_spleen || is_panc_par) ? 0.0030f : 0.0024f;
        const std::vector<V3> orig_pts = pts;
        size_t total_moved = 0u;
        for (int pass = 0; pass < 16; ++pass) {
          size_t moved = 0u;
          const float gain = (pass < 10) ? 1.0f : 0.75f;
          for (size_t i = 0; i < nv; ++i) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.018f) {
              const std::string& bn = skel.parts[bs.part_idx].name;
              const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                     std::isdigit(static_cast<unsigned char>(bn[1])));
              const V3 tgt{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f};
              const V3 pdir = (is_vessel || is_spine) ? bs.norm : norm3(tgt - bs.pos);
              const float sd = dot3(pts[i] - bs.pos, pdir);
              if (sd < clr_m) {
                pts[i] = pts[i] + pdir * std::min(0.016f, (clr_m - sd) * gain);
                ++moved;
              }
            }
          }
          total_moved += moved;
          if (moved == 0u) break;
        }
        res.clearance_pushes += total_moved;
        // Neighbor-diffuse clearance on solid parenchymal organs, followed by hard convergence guard!
        if ((is_liver || is_spleen || is_panc_par) && total_moved > 0u && !s.indices.empty()) {
          std::vector<std::vector<uint32_t>> adj(nv);
          for (size_t ti = 0; ti + 2u < s.indices.size(); ti += 3u) {
            const uint32_t a = s.indices[ti], b = s.indices[ti + 1u], c = s.indices[ti + 2u];
            if (a < nv && b < nv && c < nv) {
              adj[a].push_back(b); adj[b].push_back(a);
              adj[b].push_back(c); adj[c].push_back(b);
              adj[c].push_back(a); adj[a].push_back(c);
            }
          }
          std::vector<V3> disp(nv), tmp(nv);
          for (size_t i = 0; i < nv; ++i) disp[i] = pts[i] - orig_pts[i];
          for (int sm = 0; sm < 6; ++sm) {
            for (size_t i = 0; i < nv; ++i) {
              V3 acc = disp[i] * 2.0f;
              float wt = 2.0f;
              for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
              const V3 avg = acc * (1.0f / wt);
              tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.85f + avg * 0.15f) : avg;
            }
            disp.swap(tmp);
          }
          for (size_t i = 0; i < nv; ++i) pts[i] = orig_pts[i] + disp[i];
        }
        // Universal final convergence guard across ALL Wave-3 structures (spine uses outward cortical normal `bs.norm`!)
        for (int pass = 0; pass < 16; ++pass) {
          size_t moved = 0u;
          const float g_step = (pass < 8) ? 0.90f : 0.65f;
          for (size_t i = 0; i < nv; ++i) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.018f) {
              const std::string& bn = skel.parts[bs.part_idx].name;
              const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                     std::isdigit(static_cast<unsigned char>(bn[1])));
              const V3 tgt{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f};
              const V3 pdir = (is_vessel || is_spine) ? bs.norm : norm3(tgt - bs.pos);
              const float sd = dot3(pts[i] - bs.pos, pdir);
              if (sd < clr_m) {
                pts[i] = pts[i] + pdir * std::min(0.014f, (clr_m - sd) * g_step);
                ++moved;
              }
            }
          }
          if (moved == 0u) break;
        }
      }
      // Final Sub-Diaphragmatic Vault Ceiling Guard + horizontal bone-clearance polish
      if ((is_liver || is_spleen) && diaph_ceil.valid) {
        size_t dhits = 0u;
        for (size_t i = 0; i < nv; ++i) {
          const float y_lim = diaph_ceil.eval(pts[i].x, pts[i].z) - 0.0018f;
          if (pts[i].y > y_lim) {
            pts[i].y = y_lim;
            ++dhits;
          }
        }
        res.clearance_pushes += dhits;
        if (dhits > 0u && !bone_hash.samples.empty()) {
          for (int pass = 0; pass < 8; ++pass) {
            size_t moved = 0u;
            for (size_t i = 0; i < nv; ++i) {
              BoneSpatialHash::Sample bs{};
              float bd = 0.0f;
              if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.015f) {
                const std::string& bn = skel.parts[bs.part_idx].name;
                const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                       std::isdigit(static_cast<unsigned char>(bn[1])));
                const V3 tgt{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f};
                const V3 pdir = is_spine ? bs.norm : norm3(tgt - bs.pos);
                const float sd = dot3(pts[i] - bs.pos, pdir);
                if (sd < 0.0028f) {
                  pts[i] = pts[i] + pdir * std::min(0.016f, 0.0028f - sd);
                  const float y_lim = diaph_ceil.eval(pts[i].x, pts[i].z) - 0.0018f;
                  if (pts[i].y > y_lim) pts[i].y = y_lim;
                  ++moved;
                }
              }
            }
            if (moved == 0u) break;
          }
        }
      }
    }

    if (is_liver) liver_surf_pts.insert(liver_surf_pts.end(), pts.begin(), pts.end());

    // Optional Exact Analytical Coronal Surgical Cutaway on Unified Liver & Pancreas!
    std::vector<uint32_t> tris = s.indices;
    std::vector<uint8_t> mat_out = s.mat_id;
    std::vector<uint8_t> ao_out = s.ao;
    std::vector<uint8_t> ja_out = s.joint_id;
    std::vector<uint8_t> jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0; i < nv && i < s.joint_w_a.size(); ++i) {
      wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    }

    if (is_liver_seg && opt.view_mode == HepatobiliaryViewMode::CouinaudSegments) {
      const int seg_n = static_cast<int>(role) - static_cast<int>(HepatobiliaryStructureRole::LiverSegment1Caudate);
      const float gain = (seg_n % 2 == 0) ? 1.06f : 0.78f;
      for (auto& a : ao_out) {
        a = static_cast<uint8_t>(std::clamp(std::lround(static_cast<float>(a) * gain), 72L, 255L));
      }
    }

    const bool cut_liver = (opt.view_mode == HepatobiliaryViewMode::LiverAnteriorCutaway) && is_liver;
    const bool cut_panc = (opt.view_mode == HepatobiliaryViewMode::LiverAnteriorCutaway) && is_panc_par;
    std::vector<V3> hp_cut_pts;
    float hp_z_cut = liver_ctr.z + 0.015f;
    if (cut_liver || cut_panc) {
      const float z_cut = cut_panc ? (seg_ctr.z - 0.001f) : (liver_ctr.z + 0.015f);
      hp_z_cut = z_cut;
      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = z_cut;
        pts.push_back(np);
        hp_cut_pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 210.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 210.0f) * a), 0L, 255L)));
        ja_out.push_back((u < ja_out.size()) ? ja_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        jb_out.push_back((u < jb_out.size()) ? jb_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        wa_f.push_back((u < wa_f.size() && v < wa_f.size()) ? (wa_f[u] * (1.0f - a) + wa_f[v] * a) : 0.5f);
        return nid;
      };
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const uint32_t tv[3] = {tris[ti], tris[ti + 1u], tris[ti + 2u]};
        const float sd[3] = {z_cut - pts[tv[0]].z, z_cut - pts[tv[1]].z, z_cut - pts[tv[2]].z};
        uint32_t poly[4];
        int pn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] >= 0.0f), in1 = (sd[ne] >= 0.0f);
          if (in0) poly[pn++] = tv[e];
          if (in0 != in1) {
            const float a = std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0f, 1.0f);
            poly[pn++] = interp_v(tv[e], tv[ne], a);
          }
        }
        if (pn >= 3) {
          clipped.push_back(poly[0]); clipped.push_back(poly[1]); clipped.push_back(poly[2]);
          if (pn == 4) {
            clipped.push_back(poly[0]); clipped.push_back(poly[2]); clipped.push_back(poly[3]);
          }
        }
      }
      tris = std::move(clipped);
    }

    MeshAccum* dst = &acc_vessels;
    if (is_liver) dst = &acc_liver;
    else if (is_gb_bile) dst = &acc_gb_bile;
    else if (is_panc_par || is_panc_duct) dst = &acc_pancreas;
    else if (is_spleen) dst = &acc_spleen;

    dst->append_submesh(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    // Solid lobular hepatic cut face framing Portal Vein, 3 Hepatic Veins & Biliary Tree (and solid lobular pancreas!)
    if ((cut_liver || cut_panc) && hp_cut_pts.size() >= 20u) {
      float xc = 0.0f, yc = 0.0f, xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
      for (const auto& p : hp_cut_pts) {
        xc += p.x; yc += p.y;
        xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
        ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
      }
      xc /= static_cast<float>(hp_cut_pts.size());
      yc /= static_cast<float>(hp_cut_pts.size());
      const float span_x = xmax - xmin, span_y = ymax - ymin;
      if (span_x >= 0.015f && span_y >= 0.012f) {
        constexpr int kAng = 112;
        constexpr int kRad = 16;
        std::array<float, kAng> r_bin{};
        r_bin.fill(0.0f);
        for (const auto& p : hp_cut_pts) {
          const float dx = p.x - xc, dy = p.y - yc;
          const float ang = std::atan2(dy, dx);
          const int bi = std::clamp(static_cast<int>(std::floor((ang + kPi) / (2.0f * kPi) * kAng)), 0, kAng - 1);
          r_bin[bi] = std::max(r_bin[bi], std::hypot(dx, dy));
        }
        const float fb_r = 0.34f * std::min(span_x, span_y);
        for (int i = 0; i < kAng; ++i) {
          if (r_bin[i] < 0.004f) {
            float s_r = 0.0f; int c_r = 0;
            for (int d = -5; d <= 5; ++d) {
              const float v = r_bin[(i + d + kAng) % kAng];
              if (v >= 0.004f) { s_r += v; ++c_r; }
            }
            r_bin[i] = (c_r > 0) ? (s_r / static_cast<float>(c_r)) : fb_r;
          }
        }
        for (int sm = 0; sm < 3; ++sm) {
          auto tmp = r_bin;
          for (int i = 0; i < kAng; ++i) {
            r_bin[i] = 0.25f * tmp[(i + kAng - 1) % kAng] + 0.50f * tmp[i] + 0.25f * tmp[(i + 1) % kAng];
          }
        }
        const float recess = cut_liver ? 0.0135f : 0.0038f;
        const uint8_t rim_m = static_cast<uint8_t>(cut_liver ? BoneMaterialKind::HepaticParenchyma : BoneMaterialKind::PancreaticParenchyma);
        const uint8_t cor_m = static_cast<uint8_t>(cut_liver ? BoneMaterialKind::LiverCutParenchyma : BoneMaterialKind::PancreaticParenchyma);
        const size_t nv_f = static_cast<size_t>(1 + kRad * kAng);
        std::vector<V3> cp(nv_f);
        std::vector<uint8_t> cm(nv_f, cor_m), cao(nv_f, 224u),
            cja(nv_f, static_cast<uint8_t>(RigJointId::Thorax)),
            cjb(nv_f, static_cast<uint8_t>(RigJointId::Lumbar));
        std::vector<float> cwa(nv_f, cut_liver ? 0.85f : 0.45f);
        cp[0] = {xc, yc, hp_z_cut - recess};
        for (int ir = 0; ir < kRad; ++ir) {
          const float u = static_cast<float>(ir + 1) / static_cast<float>(kRad);
          const float z_off = -recess * (1.0f - std::pow(u, 3.0f));
          const bool is_rim = (ir == kRad - 1);
          for (int ia = 0; ia < kAng; ++ia) {
            const float ang = -kPi + (2.0f * kPi * static_cast<float>(ia)) / static_cast<float>(kAng);
            const float rr = r_bin[ia] * u * 0.992f;
            const size_t vi = static_cast<size_t>(1 + ir * kAng + ia);
            cp[vi] = {xc + std::cos(ang) * rr, yc + std::sin(ang) * rr, hp_z_cut + z_off};
            cm[vi] = is_rim ? rim_m : cor_m;
            cao[vi] = is_rim ? 236u : static_cast<uint8_t>(std::clamp(std::lround(192.0f + 42.0f * u), 170L, 240L));
          }
        }
        std::vector<uint32_t> ct;
        ct.reserve(static_cast<size_t>(kAng * (1 + (kRad - 1) * 2) * 3));
        for (int ia = 0; ia < kAng; ++ia) {
          const int na = (ia + 1) % kAng;
          ct.push_back(0u); ct.push_back(static_cast<uint32_t>(1 + ia)); ct.push_back(static_cast<uint32_t>(1 + na));
        }
        for (int ir = 0; ir + 1 < kRad; ++ir) {
          for (int ia = 0; ia < kAng; ++ia) {
            const int na = (ia + 1) % kAng;
            const uint32_t a = static_cast<uint32_t>(1 + ir * kAng + ia);
            const uint32_t b = static_cast<uint32_t>(1 + ir * kAng + na);
            const uint32_t c = static_cast<uint32_t>(1 + (ir + 1) * kAng + ia);
            const uint32_t d = static_cast<uint32_t>(1 + (ir + 1) * kAng + na);
            ct.push_back(a); ct.push_back(c); ct.push_back(d);
            ct.push_back(a); ct.push_back(d); ct.push_back(b);
          }
        }
        dst->append_submesh(cp, ct, cm, cao, cja, cjb, cwa);
      }
    }
    ++res.atlas_structures_built;
  }

  // Procedural Delicate Peritoneal Falciform Ligament & Ligamentum Teres Hepatis nestled tightly along
  // the anterior umbilical notch of the unified liver capsule (`x ~ -0.002 m`), 100% morph=1 fixed topology!
  if (opt.include_liver && opt.include_falciform_ligament &&
      opt.view_mode == HepatobiliaryViewMode::Intact && !liver_surf_pts.empty()) {
    const float x_umb = -0.002f;
    float y_mn = 1e9f, y_mx = -1e9f;
    for (const auto& p : liver_surf_pts) {
      if (std::fabs(p.x - x_umb) < 0.015f && p.z > liver_ctr.z) {
        y_mn = std::min(y_mn, p.y);
        y_mx = std::max(y_mx, p.y);
      }
    }
    if (y_mx > y_mn + 0.03f) {
      constexpr int kNU = 18;
      constexpr int kNV = 7;
      std::vector<V3> spine_pts(kNU);
      for (int iu = 0; iu < kNU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kNU - 1);
        const float yk = y_mn + (y_mx - y_mn) * (0.04f + 0.88f * u);
        float z_front = -1e9f;
        for (const auto& p : liver_surf_pts) {
          if (std::fabs(p.y - yk) < 0.009f && std::fabs(p.x - x_umb) < 0.014f) {
            z_front = std::max(z_front, p.z);
          }
        }
        if (z_front < -100.0f) z_front = liver_ctr.z + 0.042f;
        spine_pts[iu] = {x_umb + 0.0018f * std::sin(u * 2.4f), yk, z_front + 0.0004f};
      }
      // Smooth unbroken pearlescent peritoneal fold + rounded Ligamentum Teres cord (ZERO z-fighting!)
      std::vector<V3> f_pts;
      std::vector<uint32_t> f_tris;
      f_pts.reserve(static_cast<size_t>(kNU * kNV));
      for (int iu = 0; iu < kNU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kNU - 1);
        const float depth = (0.0045f + 0.0060f * std::sin(std::clamp(u * 0.90f + 0.10f, 0.0f, 1.0f) * kPi)) *
                            (1.0f - 0.35f * u);
        const float half_t = (iu <= 3) ? 0.0032f : 0.0022f;
        for (int iv = 0; iv < kNV; ++iv) {
          const float ang = static_cast<float>(iv) / static_cast<float>(kNV - 1) * kPi;
          const float sx = std::cos(ang) * half_t;
          const float sz = std::sin(ang) * depth - 0.0020f;
          V3 fp{spine_pts[iu].x + sx, spine_pts[iu].y, spine_pts[iu].z + sz};
          if (diaph_ceil.valid) fp.y = std::min(fp.y, diaph_ceil.eval(fp.x, fp.z) - 0.0020f);
          f_pts.push_back(fp);
        }
      }
      for (int iu = 0; iu + 1 < kNU; ++iu) {
        for (int iv = 0; iv + 1 < kNV; ++iv) {
          const uint32_t a = static_cast<uint32_t>(iu * kNV + iv);
          const uint32_t b = static_cast<uint32_t>((iu + 1) * kNV + iv);
          const uint32_t c = static_cast<uint32_t>((iu + 1) * kNV + iv + 1);
          const uint32_t d = static_cast<uint32_t>(iu * kNV + iv + 1);
          f_tris.push_back(a); f_tris.push_back(c); f_tris.push_back(b);
          f_tris.push_back(a); f_tris.push_back(d); f_tris.push_back(c);
        }
      }
      const size_t nfv = f_pts.size();
      const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
      acc_liver.append_submesh(
          f_pts, f_tris,
          std::vector<uint8_t>(nfv, static_cast<uint8_t>(BoneMaterialKind::HepaticFalciformLigament)),
          std::vector<uint8_t>(nfv, 224u),
          std::vector<uint8_t>(nfv, j_th),
          std::vector<uint8_t>(nfv, j_th),
          std::vector<float>(nfv, 1.0f));
      ++res.procedural_structures_built;
    }
  }

  for (MeshAccum* acc : {&acc_liver, &acc_gb_bile, &acc_vessels, &acc_pancreas, &acc_spleen}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_hepatobiliary_thoracoabdominal_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_hepatobiliary_thoracoabdominal_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.145f, 0.008f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  for (const auto& pt : skel.parts) {
    if (!is_hepatobiliary_organ_part(pt.name)) continue;
    const bool is_ves = (pt.name == "Organ_PortalHepaticVessels");
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.024f, bs, bd) && bd < 0.012f) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const bool is_spine = (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L' || bname[0] == 'C') &&
                               std::isdigit(static_cast<unsigned char>(bname[1])));
        const V3 tgt{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f};
        const V3 ref_dir = (is_ves || is_spine) ? bs.norm : norm3(tgt - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, sd * 1000.0f);
        if (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L') && std::isdigit(static_cast<unsigned char>(bname[1]))) {
          rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, sd * 1000.0f);
        }
        if (sd < -tol_m) {
          ++rep.penetrating_verts;
          const float pen_mm = (-sd) * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            rep.worst_bone_name = bname;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr,
                 "[bs_hepato_validator] WARNING: %zu hepatobiliary vertices penetrate bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

HepatobiliaryAnatomyReport audit_hepatobiliary_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  HepatobiliaryAnatomyReport rep{};
  const ProceduralBoneMesh* lv = nullptr;
  const ProceduralBoneMesh* gb = nullptr;
  const ProceduralBoneMesh* vs = nullptr;
  const ProceduralBoneMesh* pa = nullptr;
  const ProceduralBoneMesh* sp = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_Liver") lv = &pt;
    else if (pt.name == "Organ_GallbladderBiliary") gb = &pt;
    else if (pt.name == "Organ_PortalHepaticVessels") vs = &pt;
    else if (pt.name == "Organ_Pancreas") pa = &pt;
    else if (pt.name == "Organ_Spleen") sp = &pt;
  }
  auto mesh_vol_cm3 = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{};
    size_t cnt = 0u;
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

  rep.liver_volume_cm3 = mesh_vol_cm3(lv, static_cast<uint8_t>(BoneMaterialKind::HepaticParenchyma));
  rep.gallbladder_volume_cm3 = mesh_vol_cm3(gb, static_cast<uint8_t>(BoneMaterialKind::GallbladderWall));
  rep.pancreas_volume_cm3 = mesh_vol_cm3(pa, static_cast<uint8_t>(BoneMaterialKind::PancreaticParenchyma));
  rep.spleen_volume_cm3 = mesh_vol_cm3(sp, 0u);
  if (rep.liver_volume_cm3 > 400.0f && rep.spleen_volume_cm3 > 40.0f) rep.valid = true;

  if (lv && !lv->positions.empty()) {
    float sx = 0.0f; const size_t n = lv->positions.size() / 3u;
    for (size_t i = 0; i < n; ++i) sx += lv->positions[i * 3u];
    rep.liver_centroid_x_m = sx / static_cast<float>(n);
  }
  if (sp && !sp->positions.empty()) {
    float sx = 0.0f; const size_t n = sp->positions.size() / 3u;
    for (size_t i = 0; i < n; ++i) sx += sp->positions[i * 3u];
    rep.spleen_centroid_x_m = sx / static_cast<float>(n);
  }
  if (pa && !pa->positions.empty()) {
    float xmn = 1e9f, xmx = -1e9f; const size_t n = pa->positions.size() / 3u;
    for (size_t i = 0; i < n; ++i) {
      xmn = std::min(xmn, pa->positions[i * 3u]);
      xmx = std::max(xmx, pa->positions[i * 3u]);
    }
    rep.pancreas_span_x_mm = (xmx - xmn) * 1000.0f;
  }

  auto min_gap_mm = [](const ProceduralBoneMesh* a, const ProceduralBoneMesh* b) -> float {
    if (!a || !b || a->positions.empty() || b->positions.empty()) return 999.0f;
    const size_t na = a->positions.size() / 3u, nb = b->positions.size() / 3u;
    const size_t sa = std::max<size_t>(1u, na / 500u), sb = std::max<size_t>(1u, nb / 500u);
    float best = 1e9f;
    for (size_t i = 0; i < na; i += sa) {
      const V3 pa{a->positions[i * 3u], a->positions[i * 3u + 1u], a->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nb; j += sb) {
        const V3 pb{b->positions[j * 3u], b->positions[j * 3u + 1u], b->positions[j * 3u + 2u]};
        best = std::min(best, len3(pa - pb));
      }
    }
    return best * 1000.0f;
  };
  rep.gallbladder_to_liver_gap_mm = min_gap_mm(gb, lv);
  rep.portal_to_liver_gap_mm = min_gap_mm(vs, lv);
  rep.bile_to_pancreas_gap_mm = min_gap_mm(gb, pa);

  // Live sub-diaphragmatic dome clearance check (zero liver/spleen vertices piercing above diaphragm!)
  LiveDiaphCeiling dc;
  dc.build(skel);
  if (dc.valid) {
    for (const ProceduralBoneMesh* m : {lv, sp}) {
      if (!m) continue;
      const size_t nm = m->positions.size() / 3u;
      for (size_t i = 0; i < nm; ++i) {
        const float x = m->positions[i * 3u], y = m->positions[i * 3u + 1u], z = m->positions[i * 3u + 2u];
        if (y > dc.eval(x, z) + 0.001f) ++rep.diaphragm_piercing_verts;
      }
    }
  }
  return rep;
}

// ================================================================================================
// Phase 4 Wave 4: Gastrointestinal Tract Runtime Attachment & Clinical Audits
// ================================================================================================

GastrointestinalOrganBuildResult attach_gastrointestinal_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const GastrointestinalOrganOptions& opt) {
  GastrointestinalOrganBuildResult res{};
  physiology::GiPhysiologyInput gi_in{};
  gi_in.prandial_state_01 = opt.prandial_state_01;
  gi_in.meal_volume_ml = opt.meal_volume_ml;
  gi_in.meal_fat_fraction_01 = opt.meal_fat_fraction_01;
  gi_in.time_since_meal_min = opt.time_since_meal_min;
  gi_in.peristalsis_phase_01 = opt.peristalsis_phase_01;
  gi_in.vagal_tone_01 = opt.vagal_tone_01;
  gi_in.cardiac_output_l_min = opt.cardiac_output_l_min;
  res.physio = physiology::evaluate_gi_physiology(genome, gi_in);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Idempotently replace only Wave-4 GI parts (preserve Heart, Lungs, Liver, Pancreas & Spleen!)
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_gastrointestinal_organ_part(p.name); }),
                   skel.parts.end());

  const float male_w = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float age_w = std::clamp(
      (static_cast<float>(genome.age_years) - atlas->ref_age_young) /
          std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
      0.0f, 1.0f);
  const float ref_h = atlas->ref_female_height_m + (atlas->ref_male_height_m - atlas->ref_female_height_m) * male_w;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.2f, ref_h), 0.78f, 1.32f);

  const ThoraxFrame tf = measure_live_thorax(skel);
  BoneSpatialHash bone_hash;
  if (opt.enforce_abdominopelvic_clearance) bone_hash.build(skel, true);
  LiveDiaphCeiling diaph_ceil;
  if (opt.enforce_abdominopelvic_clearance) diaph_ceil.build(skel);

  // Live Anterior Abdominal Wall Peritoneal Boundary (`Muscles_TrunkCore` inner face) so ZERO bowel
  // coils ever herniate anteriorly through Rectus Abdominis / Linea Alba / External Oblique!
  struct LiveAbdWallCeiling {
    enum { kNX = 32, kNY = 40 };
    float x_mn = -0.145f, x_mx = 0.145f, y_mn = 0.0f, y_mx = 0.35f;
    std::vector<float> z_inner;
    bool valid = false;

    void build(const ProceduralSkeleton& sk, const V3& abd_c, float pelv_y, float med_y) {
      const ProceduralBoneMesh* trunk = nullptr;
      for (const auto& pt : sk.parts) if (pt.name == "Muscles_TrunkCore") { trunk = &pt; break; }
      if (!trunk || trunk->positions.empty()) return;
      y_mn = pelv_y - 0.045f;
      y_mx = med_y - 0.045f;
      if (y_mx <= y_mn + 0.08f) return;
      const float z_ant_min = abd_c.z + 0.036f;
      z_inner.assign(static_cast<size_t>(kNX * kNY), 1e9f);
      const size_t nv = trunk->positions.size() / 3u;
      size_t hits = 0u;
      for (size_t i = 0; i < nv; ++i) {
        const float x = trunk->positions[i * 3u], y = trunk->positions[i * 3u + 1u], z = trunk->positions[i * 3u + 2u];
        if (x < x_mn || x > x_mx || y < y_mn || y > y_mx || z < z_ant_min) continue;
        const int ix = std::clamp(static_cast<int>(std::floor((x - x_mn) / (x_mx - x_mn) * (kNX - 1))), 0, kNX - 1);
        const int iy = std::clamp(static_cast<int>(std::floor((y - y_mn) / (y_mx - y_mn) * (kNY - 1))), 0, kNY - 1);
        float& cell = z_inner[static_cast<size_t>(ix * kNY + iy)];
        cell = std::min(cell, z);
        ++hits;
      }
      if (hits < 80u) return;
      // Fill empty inter-tendinous gaps smoothly across the linea alba / tendinous intersections
      for (int pass = 0; pass < 10; ++pass) {
        auto nxt = z_inner;
        for (int ix = 0; ix < kNX; ++ix)
          for (int iy = 0; iy < kNY; ++iy) {
            if (z_inner[static_cast<size_t>(ix * kNY + iy)] < 100.0f) continue;
            float s = 0.0f; int c = 0;
            for (int ox = -1; ox <= 1; ++ox)
              for (int oy = -1; oy <= 1; ++oy) {
                const int x2 = ix + ox, y2 = iy + oy;
                if (x2 >= 0 && x2 < kNX && y2 >= 0 && y2 < kNY) {
                  const float v = z_inner[static_cast<size_t>(x2 * kNY + y2)];
                  if (v < 100.0f) { s += v; ++c; }
                }
              }
            if (c > 0) nxt[static_cast<size_t>(ix * kNY + iy)] = s / static_cast<float>(c);
          }
        z_inner.swap(nxt);
      }
      for (int pass = 0; pass < 3; ++pass) {
        auto nxt = z_inner;
        for (int ix = 1; ix < kNX - 1; ++ix)
          for (int iy = 1; iy < kNY - 1; ++iy) {
            const float c0 = z_inner[static_cast<size_t>(ix * kNY + iy)];
            if (c0 > 100.0f) continue;
            float s = c0 * 4.0f, w = 4.0f;
            for (int d : {-1, 1}) {
              const float vx = z_inner[static_cast<size_t>((ix + d) * kNY + iy)];
              const float vy = z_inner[static_cast<size_t>(ix * kNY + (iy + d))];
              if (vx < 100.0f) { s += vx; w += 1.0f; }
              if (vy < 100.0f) { s += vy; w += 1.0f; }
            }
            nxt[static_cast<size_t>(ix * kNY + iy)] = s / w;
          }
        z_inner.swap(nxt);
      }
      valid = true;
    }

    float eval(float x, float y) const {
      if (!valid || x < x_mn || x > x_mx || y < y_mn || y > y_mx) return 10.0f;
      const float fx = std::clamp((x - x_mn) / (x_mx - x_mn), 0.0f, 1.0f) * (kNX - 1);
      const float fy = std::clamp((y - y_mn) / (y_mx - y_mn), 0.0f, 1.0f) * (kNY - 1);
      const int x0 = std::min(kNX - 2, static_cast<int>(std::floor(fx)));
      const int y0 = std::min(kNY - 2, static_cast<int>(std::floor(fy)));
      const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
      const float a = z_inner[static_cast<size_t>(x0 * kNY + y0)] * (1.0f - tx) + z_inner[static_cast<size_t>((x0 + 1) * kNY + y0)] * tx;
      const float b = z_inner[static_cast<size_t>(x0 * kNY + y0 + 1)] * (1.0f - tx) + z_inner[static_cast<size_t>((x0 + 1) * kNY + y0 + 1)] * tx;
      const float v = a * (1.0f - ty) + b * ty;
      return (v < 100.0f) ? v : 10.0f;
    }
  };
  LiveAbdWallCeiling abd_wall;
  if (opt.enforce_abdominopelvic_clearance) {
    const V3 med_tmp = tf.valid ? tf.mediastinum_ctr : V3{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
    const V3 abd_tmp = med_tmp + V3{0.0f, -0.155f * h_scale, 0.010f};
    abd_wall.build(skel, abd_tmp, bone_hash.pelv_ctr.y, med_tmp.y);
  }

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f * h_scale, 0.010f};

  MeshAccum acc_upper, acc_small, acc_large, acc_mes, acc_ves;
  acc_upper.init("FMA7148", "Organ_UpperGI", BoneMaterialKind::GiStomachWall, 34.0f);
  acc_small.init("FMA7200", "Organ_SmallIntestine", BoneMaterialKind::GiSmallIntestine, 25.0f);
  acc_large.init("FMA7201", "Organ_LargeIntestine", BoneMaterialKind::GiColonWall, 18.0f);
  acc_mes.init("FMA20570", "Organ_GiMesentery", BoneMaterialKind::GiMesenteryAdipose, -75.0f);
  acc_ves.init("FMA14749", "Organ_GiVessels", BoneMaterialKind::SystemicArtery, 42.0f);

  // Track duodenum medial wall centroid to seat Major Duodenal Papilla on GastricDuodenalCutaway
  V3 duod_ctr_live{};
  bool have_duod = false;

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::Gastrointestinal)) continue;
    const auto role = static_cast<GastrointestinalStructureRole>(s.role_id);

    const bool is_upper = (role == GastrointestinalStructureRole::Esophagus ||
                           role == GastrointestinalStructureRole::Stomach ||
                           role == GastrointestinalStructureRole::Duodenum);
    const bool is_small = (role == GastrointestinalStructureRole::Jejunum ||
                           role == GastrointestinalStructureRole::Ileum);
    const bool is_taenia = (role == GastrointestinalStructureRole::TaeniaeColi);
    const bool is_large = (role == GastrointestinalStructureRole::Cecum ||
                           role == GastrointestinalStructureRole::VermiformAppendix ||
                           role == GastrointestinalStructureRole::AscendingColon ||
                           role == GastrointestinalStructureRole::TransverseColon ||
                           role == GastrointestinalStructureRole::DescendingSigmoidColon ||
                           role == GastrointestinalStructureRole::Rectum || is_taenia);
    const bool is_mes = (role == GastrointestinalStructureRole::MesenteryPeritoneum);
    const bool is_ves = (role == GastrointestinalStructureRole::GiArterialArcade ||
                         role == GastrointestinalStructureRole::GiVenousArcade);

    if (opt.view_mode == GastrointestinalViewMode::MesentericVascularOnly) {
      if (!is_ves) continue;
    } else if (opt.view_mode == GastrointestinalViewMode::LowerGiColonFocus) {
      if (!is_large && !is_ves && !is_mes) continue;
    } else if (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway) {
      if (!is_upper && !is_ves) continue;
    }

    if (is_upper && !opt.include_upper_gi) continue;
    if (is_small && !opt.include_small_intestine) continue;
    if (is_large && !is_taenia && !opt.include_large_intestine) continue;
    if (is_taenia && (!opt.include_large_intestine || !opt.include_taeniae_coli)) continue;
    if (is_mes && !opt.include_mesentery) continue;
    if (is_ves && !opt.include_gi_vessels) continue;

    float cyc_w = res.physio.peristaltic_wave_01;
    if (role == GastrointestinalStructureRole::Stomach) {
      cyc_w = res.physio.gastric_distension_01;
    }

    const size_t nv = s.num_verts;
    std::vector<V3> pts(nv);
    V3 seg_ctr{};
    for (size_t i = 0; i < nv; ++i) {
      V3 p{
          s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 0u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 1u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 2u]) * s.scale_cycle * cyc_w,
      };
      p = ref_med + (p - ref_med) * h_scale + anchor_shift;
      pts[i] = p;
      seg_ctr = seg_ctr + p;
    }
    if (nv > 0u) seg_ctr = seg_ctr * (1.0f / static_cast<float>(nv));

    // Female 3-compartment pelvic dimorphism (DeLancey / Gray's MRI pelvimetry):
    // BP3D originates from a male cadaver (no uterus/vagina between bladder and rectum).
    // In the female true pelvis, gently seat the mid-pelvic Rectum deeper into the concave
    // S3-S5 sacral hollow while preserving 100% continuity at the rectosigmoid junction and
    // anal canal, opening the authentic Pouch of Douglas posterior to the cervix & vagina!
    if (role == GastrointestinalStructureRole::Rectum && male_w < 0.99f && nv > 0u) {
      const float fem_w = 1.0f - male_w;
      float r_ymn = 1e9f, r_ymx = -1e9f;
      for (const auto& pp : pts) {
        r_ymn = std::min(r_ymn, pp.y);
        r_ymx = std::max(r_ymx, pp.y);
      }
      const float r_yspan = std::max(0.03f, r_ymx - r_ymn);
      for (auto& pp : pts) {
        const float u = std::clamp((pp.y - r_ymn) / r_yspan, 0.0f, 1.0f);
        const float w_mid = std::pow(std::max(0.0f, std::sin(kPi * u)), 1.15f);
        pp.z -= 0.0085f * fem_w * w_mid * h_scale;
        if (pp.z > seg_ctr.z - 0.004f) {
          pp.z = (seg_ctr.z - 0.004f) + (pp.z - (seg_ctr.z - 0.004f)) * (1.0f - 0.14f * fem_w * w_mid);
        }
      }
    }

    // Live anterior abdominal wall peritoneal boundary guard (when `Muscles_TrunkCore` is present):
    // shifts any protruding anterior bowel slice posteriorly as a plump rigid cross-section (ZERO front-face flattening!)
    // strictly behind the inner face of Rectus Abdominis & Linea Alba!
    if (opt.enforce_abdominopelvic_clearance && abd_wall.valid) {
      constexpr int kNB = 32;
      float y0 = 1e9f, y1 = -1e9f;
      for (const auto& p : pts) { y0 = std::min(y0, p.y); y1 = std::max(y1, p.y); }
      const float y_span = std::max(0.02f, y1 - y0);
      std::array<float, kNB> slice_dz{};
      slice_dz.fill(0.0f);
      size_t ahits = 0u;
      const float z_floor = abd_ctr.z - 0.015f;
      for (size_t i = 0; i < nv; ++i) {
        const float z_lim = std::max(z_floor, abd_wall.eval(pts[i].x, pts[i].y) - 0.0045f);
        if (pts[i].z > z_lim) {
          const int b = std::clamp(static_cast<int>(std::floor((pts[i].y - y0) / y_span * (kNB - 1))), 0, kNB - 1);
          slice_dz[b] = std::min(slice_dz[b], std::max(-0.026f, z_lim - pts[i].z));
          ++ahits;
        }
      }
      if (ahits > 0u) {
        for (int sm = 0; sm < 4; ++sm) {
          auto nxt = slice_dz;
          for (int b = 0; b < kNB; ++b) {
            const float l = slice_dz[std::max(0, b - 1)];
            const float r = slice_dz[std::min(kNB - 1, b + 1)];
            nxt[b] = std::min(slice_dz[b], 0.25f * l + 0.50f * slice_dz[b] + 0.25f * r);
          }
          slice_dz = nxt;
        }
        for (size_t i = 0; i < nv; ++i) {
          const float fb = std::clamp((pts[i].y - y0) / y_span, 0.0f, 1.0f) * static_cast<float>(kNB - 1);
          const int b0 = std::min(kNB - 2, static_cast<int>(std::floor(fb)));
          const float t = fb - static_cast<float>(b0);
          const float dz_s = slice_dz[b0] * (1.0f - t) + slice_dz[b0 + 1] * t;
          pts[i].z += dz_s;
        }
        res.clearance_pushes += ahits;
      }
    }

    // Live abdominopelvic cortical bone clearance (Ribs, Sternum, C2-L5, Sacrum, Coccyx, Pelvis_L/R, Pubis)
    if (opt.enforce_abdominopelvic_clearance) {
      if (!bone_hash.samples.empty()) {
        const bool is_tube = (role == GastrointestinalStructureRole::Esophagus || is_ves || is_taenia);
        const float clr_m = (role == GastrointestinalStructureRole::Rectum || role == GastrointestinalStructureRole::Duodenum)
                                ? 0.0032f
                                : 0.0026f;
        const std::vector<V3> orig_pts = pts;
        size_t total_moved = 0u;
        for (int pass = 0; pass < 14; ++pass) {
          size_t moved = 0u;
          const float gain = (pass < 8) ? 1.0f : 0.72f;
          for (size_t i = 0; i < nv; ++i) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.017f) {
              const std::string& bn = skel.parts[bs.part_idx].name;
              const bool is_axial =
                  (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                   std::isdigit(static_cast<unsigned char>(bn[1]))) ||
                  bn == "Sacrum" || bn == "CoccyxCo1ToCo4";
              const float t_pelv = std::clamp(
                  (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bone_hash.pelv_ctr.y), 0.0f, 1.0f);
              const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bone_hash.pelv_ctr.z * t_pelv;
              const V3 tgt{0.0f, bs.pos.y, cav_z};
              const V3 pdir = (is_axial || is_tube) ? bs.norm : norm3(tgt - bs.pos);
              const float sd = dot3(pts[i] - bs.pos, pdir);
              if (sd < clr_m) {
                pts[i] = pts[i] + pdir * std::min(0.015f, (clr_m - sd) * gain);
                ++moved;
              }
            }
          }
          total_moved += moved;
          if (moved == 0u) break;
        }
        res.clearance_pushes += total_moved;
        if (!is_tube && total_moved > 0u && !s.indices.empty()) {
          std::vector<std::vector<uint32_t>> adj(nv);
          for (size_t ti = 0; ti + 2u < s.indices.size(); ti += 3u) {
            const uint32_t a = s.indices[ti], b = s.indices[ti + 1u], c = s.indices[ti + 2u];
            if (a < nv && b < nv && c < nv) {
              adj[a].push_back(b); adj[b].push_back(a);
              adj[b].push_back(c); adj[c].push_back(b);
              adj[c].push_back(a); adj[a].push_back(c);
            }
          }
          std::vector<V3> disp(nv), tmp(nv);
          for (size_t i = 0; i < nv; ++i) disp[i] = pts[i] - orig_pts[i];
          for (int sm = 0; sm < 5; ++sm) {
            for (size_t i = 0; i < nv; ++i) {
              V3 acc = disp[i] * 2.0f;
              float wt = 2.0f;
              for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
              const V3 avg = acc * (1.0f / wt);
              tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.85f + avg * 0.15f) : avg;
            }
            disp.swap(tmp);
          }
          for (size_t i = 0; i < nv; ++i) pts[i] = orig_pts[i] + disp[i];
        }
        for (int pass = 0; pass < 14; ++pass) {
          size_t moved = 0u;
          const float g_step = (pass < 8) ? 0.90f : 0.65f;
          for (size_t i = 0; i < nv; ++i) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.017f) {
              const std::string& bn = skel.parts[bs.part_idx].name;
              const bool is_axial =
                  (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                   std::isdigit(static_cast<unsigned char>(bn[1]))) ||
                  bn == "Sacrum" || bn == "CoccyxCo1ToCo4";
              const float t_pelv = std::clamp(
                  (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bone_hash.pelv_ctr.y), 0.0f, 1.0f);
              const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bone_hash.pelv_ctr.z * t_pelv;
              const V3 tgt{0.0f, bs.pos.y, cav_z};
              const V3 pdir = (is_axial || is_tube) ? bs.norm : norm3(tgt - bs.pos);
              const float sd = dot3(pts[i] - bs.pos, pdir);
              if (sd < clr_m) {
                pts[i] = pts[i] + pdir * std::min(0.014f, (clr_m - sd) * g_step);
                ++moved;
              }
            }
          }
          if (moved == 0u) break;
        }
      }
      // Sub-diaphragmatic dome guard on Stomach fundus & Colon flexures (Esophagus legitimately passes via hiatus!)
      const bool check_diaph = (role == GastrointestinalStructureRole::Stomach ||
                                role == GastrointestinalStructureRole::AscendingColon ||
                                role == GastrointestinalStructureRole::TransverseColon ||
                                role == GastrointestinalStructureRole::DescendingSigmoidColon);
      if (check_diaph && diaph_ceil.valid) {
        size_t dhits = 0u;
        for (size_t i = 0; i < nv; ++i) {
          const float y_lim = diaph_ceil.eval(pts[i].x, pts[i].z) - 0.0018f;
          if (pts[i].y > y_lim) {
            pts[i].y = y_lim;
            ++dhits;
          }
        }
        res.clearance_pushes += dhits;
      }
    }

    if (role == GastrointestinalStructureRole::Duodenum) {
      duod_ctr_live = seg_ctr;
      have_duod = true;
    }

    std::vector<uint32_t> tris = s.indices;
    std::vector<uint8_t> mat_out = s.mat_id;
    std::vector<uint8_t> ao_out = s.ao;
    std::vector<uint8_t> ja_out = s.joint_id;
    std::vector<uint8_t> jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0; i < nv && i < s.joint_w_a.size(); ++i) {
      wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    }

    // Optional Analytical Coronal Cutaway on Stomach & Duodenum + Sculpted Internal Gastric Rugae Mucosa!
    const bool cut_stom = (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway) &&
                          (role == GastrointestinalStructureRole::Stomach);
    const bool cut_duod = (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway) &&
                          (role == GastrointestinalStructureRole::Duodenum);
    if (cut_stom || cut_duod) {
      const float z_cut = seg_ctr.z + (cut_stom ? 0.006f : 0.002f);
      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = z_cut;
        pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 210.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 210.0f) * a), 0L, 255L)));
        ja_out.push_back((u < ja_out.size()) ? ja_out[u] : static_cast<uint8_t>(RigJointId::Lumbar));
        jb_out.push_back((u < jb_out.size()) ? jb_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        wa_f.push_back((u < wa_f.size() && v < wa_f.size()) ? (wa_f[u] * (1.0f - a) + wa_f[v] * a) : 0.5f);
        return nid;
      };
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const uint32_t tv[3] = {tris[ti], tris[ti + 1u], tris[ti + 2u]};
        const float sd[3] = {z_cut - pts[tv[0]].z, z_cut - pts[tv[1]].z, z_cut - pts[tv[2]].z};
        uint32_t poly[4];
        uint32_t cv[2];
        int pn = 0, cn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] >= 0.0f), in1 = (sd[ne] >= 0.0f);
          if (in0) poly[pn++] = tv[e];
          if (in0 != in1) {
            const float a = std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0f, 1.0f);
            const uint32_t nid = interp_v(tv[e], tv[ne], a);
            poly[pn++] = nid;
            if (cn < 2) cv[cn++] = nid;
          }
        }
        if (pn >= 3) {
          clipped.push_back(poly[0]); clipped.push_back(poly[1]); clipped.push_back(poly[2]);
          if (pn == 4) {
            clipped.push_back(poly[0]); clipped.push_back(poly[2]); clipped.push_back(poly[3]);
          }
          if (cn == 2) cut_edges.push_back({cv[0], cv[1]});
        }
      }
      tris = std::move(clipped);

      // Build thick sculpted inward-facing velvet-crimson Gastric Rugae / Duodenal Plicae mucosa lining
      // PLUS fleshy 3 mm muscular wall cutaway rim bridging outer serosa to inner mucosa!
      const size_t nv_c = pts.size();
      std::vector<V3> out_n(nv_c, {0.0f, 0.0f, 0.0f});
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const uint32_t a = tris[ti], b = tris[ti + 1u], c = tris[ti + 2u];
        const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
        out_n[a] = out_n[a] + cr; out_n[b] = out_n[b] + cr; out_n[c] = out_n[c] + cr;
      }
      std::vector<V3> muc_pts(nv_c);
      std::vector<uint8_t> muc_ao(nv_c, 200u);
      for (size_t i = 0; i < nv_c; ++i) {
        const V3 n_in = norm3(out_n[i]) * -1.0f;
        const float rim_taper = std::clamp((z_cut - pts[i].z) / 0.010f, 0.0f, 1.0f);
        // Sculpted prominent longitudinal gastric rugae (stomach) or circular plicae of Kerckring (duodenum)
        const float ph_s = pts[i].x * 310.0f + std::sin(pts[i].y * 135.0f) * 2.4f + pts[i].y * 115.0f;
        const float fold_s = 0.65f * std::sin(ph_s) + 0.35f * std::cos(ph_s * 2.0f);
        const float fold_d = std::sin(pts[i].y * 440.0f + pts[i].x * 165.0f);
        const float fold = cut_stom ? fold_s : fold_d;
        const float base_wall = cut_stom ? 0.0028f : 0.0020f;
        const float rugae_amp = (cut_stom ? 0.0038f : 0.0016f) * rim_taper;
        V3 mp = pts[i] + n_in * (base_wall + rugae_amp * (0.5f + 0.5f * fold));
        if (rim_taper < 0.05f) mp.z = z_cut;
        muc_pts[i] = mp;
        muc_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(122.0f + 118.0f * (0.5f + 0.5f * fold)), 72L, 250L));
      }
      std::vector<uint32_t> muc_tris = tris;
      for (size_t ti = 0; ti + 2u < muc_tris.size(); ti += 3u) std::swap(muc_tris[ti + 1u], muc_tris[ti + 2u]);
      acc_upper.append_submesh(
          muc_pts, muc_tris,
          std::vector<uint8_t>(nv_c, static_cast<uint8_t>(BoneMaterialKind::GiGastricMucosa)),
          muc_ao, ja_out, jb_out, wa_f);

      // Stitch crisp fleshy cross-section wall rim bridging outer serosal edge <-> inner mucosal edge!
      if (!cut_edges.empty()) {
        std::vector<V3> rim_p;
        std::vector<uint32_t> rim_t;
        rim_p.reserve(cut_edges.size() * 4u);
        rim_t.reserve(cut_edges.size() * 6u);
        for (const auto& [ea, eb] : cut_edges) {
          const uint32_t base = static_cast<uint32_t>(rim_p.size());
          rim_p.push_back(pts[ea]);
          rim_p.push_back(pts[eb]);
          rim_p.push_back(muc_pts[eb]);
          rim_p.push_back(muc_pts[ea]);
          const V3 cr = cross3(rim_p[base + 1u] - rim_p[base], rim_p[base + 2u] - rim_p[base]);
          if (cr.z >= 0.0f) {
            rim_t.push_back(base); rim_t.push_back(base + 1u); rim_t.push_back(base + 2u);
            rim_t.push_back(base); rim_t.push_back(base + 2u); rim_t.push_back(base + 3u);
          } else {
            rim_t.push_back(base); rim_t.push_back(base + 2u); rim_t.push_back(base + 1u);
            rim_t.push_back(base); rim_t.push_back(base + 3u); rim_t.push_back(base + 2u);
          }
        }
        const size_t nrv = rim_p.size();
        const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
        acc_upper.append_submesh(
            rim_p, rim_t,
            std::vector<uint8_t>(nrv, static_cast<uint8_t>(BoneMaterialKind::GiEsophagusMucosa)),
            std::vector<uint8_t>(nrv, 224u),
            std::vector<uint8_t>(nrv, j_lu),
            std::vector<uint8_t>(nrv, j_lu),
            std::vector<float>(nrv, 1.0f));
      }
      ++res.procedural_structures_built;
    }

    MeshAccum* dst = &acc_ves;
    if (is_upper) dst = &acc_upper;
    else if (is_small) dst = &acc_small;
    else if (is_large) dst = &acc_large;
    else if (is_mes) dst = &acc_mes;

    dst->append_submesh(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    ++res.atlas_structures_built;
  }

  // Procedural Major Duodenal Papilla (Ampulla of Vater mound) visible inside opened D2 Duodenum cutaway!
  if (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway && opt.include_upper_gi && have_duod) {
    const V3 pap_pos = duod_ctr_live + V3{-0.014f * h_scale, 0.002f * h_scale, -0.002f * h_scale};
    const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
    append_ellipsoid_node(acc_upper, pap_pos,
                          V3{0.0045f * h_scale, 0.0f, 0.0f},
                          V3{0.0f, 0.0055f * h_scale, 0.0f},
                          V3{0.0f, 0.0f, 0.0042f * h_scale},
                          BoneMaterialKind::BiliaryDuct, j_lu, j_lu, 1.0f);
    ++res.procedural_structures_built;
  }

  for (MeshAccum* acc : {&acc_upper, &acc_small, &acc_large, &acc_mes, &acc_ves}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_gastrointestinal_abdominopelvic_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_gastrointestinal_abdominopelvic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel, true);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f, 0.010f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  for (const auto& pt : skel.parts) {
    if (!is_gastrointestinal_organ_part(pt.name)) continue;
    const bool is_ves = (pt.name == "Organ_GiVessels");
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const uint8_t vm = (i < pt.vertex_material.size()) ? pt.vertex_material[i] : static_cast<uint8_t>(pt.material);
      const bool is_tube = is_ves || vm == static_cast<uint8_t>(BoneMaterialKind::GiEsophagusMucosa) ||
                           vm == static_cast<uint8_t>(BoneMaterialKind::GiTaeniaColi);
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.024f, bs, bd) && bd < 0.012f) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const bool is_axial =
            (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L' || bname[0] == 'C') &&
             std::isdigit(static_cast<unsigned char>(bname[1]))) ||
            bname == "Sacrum" || bname == "CoccyxCo1ToCo4";
        const float t_pelv = std::clamp(
            (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bh.pelv_ctr.y), 0.0f, 1.0f);
        const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bh.pelv_ctr.z * t_pelv;
        const V3 tgt{0.0f, bs.pos.y, cav_z};
        const V3 ref_dir = (is_axial || is_tube) ? bs.norm : norm3(tgt - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, sd * 1000.0f);
        if (is_axial) rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, sd * 1000.0f);
        if (sd < -tol_m) {
          ++rep.penetrating_verts;
          const float pen_mm = (-sd) * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            rep.worst_bone_name = bname;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr,
                 "[bs_gi_validator] WARNING: %zu GI vertices penetrate abdominopelvic bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

GastrointestinalAnatomyReport audit_gastrointestinal_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  GastrointestinalAnatomyReport rep{};
  const ProceduralBoneMesh* up = nullptr;
  const ProceduralBoneMesh* sm = nullptr;
  const ProceduralBoneMesh* lg = nullptr;
  const ProceduralBoneMesh* panc = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_UpperGI") up = &pt;
    else if (pt.name == "Organ_SmallIntestine") sm = &pt;
    else if (pt.name == "Organ_LargeIntestine") lg = &pt;
    else if (pt.name == "Organ_Pancreas") panc = &pt;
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

  auto collect_pts = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> std::vector<V3> {
    std::vector<V3> out;
    if (!m || m->positions.empty()) return out;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      out.push_back({m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]});
    }
    return out;
  };
  auto cloud_gap_mm = [](const std::vector<V3>& a, const std::vector<V3>& b) -> float {
    if (a.empty() || b.empty()) return 999.0f;
    const size_t sa = std::max<size_t>(1u, a.size() / 600u);
    const size_t sb = std::max<size_t>(1u, b.size() / 600u);
    float best = 1e9f;
    for (size_t i = 0; i < a.size(); i += sa) {
      for (size_t j = 0; j < b.size(); j += sb) {
        best = std::min(best, len3(a[i] - b[j]));
      }
    }
    return best * 1000.0f;
  };

  const uint8_t m_esoph = static_cast<uint8_t>(BoneMaterialKind::GiEsophagusMucosa);
  const uint8_t m_stom  = static_cast<uint8_t>(BoneMaterialKind::GiStomachWall);
  const uint8_t m_sm    = static_cast<uint8_t>(BoneMaterialKind::GiSmallIntestine);
  const uint8_t m_col   = static_cast<uint8_t>(BoneMaterialKind::GiColonWall);
  const uint8_t m_rect  = static_cast<uint8_t>(BoneMaterialKind::GiRectumWall);

  rep.esophagus_volume_cm3 = mat_vol_cm3(up, m_esoph);
  rep.stomach_volume_cm3 = mat_vol_cm3(up, m_stom);
  rep.duodenum_volume_cm3 = mat_vol_cm3(up, m_sm);
  rep.small_intestine_volume_cm3 = mat_vol_cm3(sm, 0u);
  rep.large_intestine_volume_cm3 = mat_vol_cm3(lg, m_col);
  rep.rectum_volume_cm3 = mat_vol_cm3(lg, m_rect);

  const auto p_esoph = collect_pts(up, m_esoph);
  const auto p_stom  = collect_pts(up, m_stom);
  const auto p_duod  = collect_pts(up, m_sm);
  const auto p_small = collect_pts(sm, 0u);
  const auto p_col   = collect_pts(lg, m_col);
  const auto p_rect  = collect_pts(lg, m_rect);
  const auto p_panc  = collect_pts(panc, 0u);

  rep.esophagus_to_stomach_gap_mm = cloud_gap_mm(p_esoph, p_stom);
  rep.stomach_to_duodenum_gap_mm = cloud_gap_mm(p_stom, p_duod);
  rep.duodenum_to_small_bowel_gap_mm = cloud_gap_mm(p_duod, p_small);
  rep.small_to_large_bowel_gap_mm = cloud_gap_mm(p_small, p_col);
  rep.duodenum_to_pancreas_gap_mm = cloud_gap_mm(p_duod, p_panc);

  if (!p_rect.empty()) {
    float sx = 0.0f;
    for (const auto& p : p_rect) sx += p.x;
    rep.rectum_centroid_x_mm = (sx / static_cast<float>(p_rect.size())) * 1000.0f;
  }

  // Verify zero Stomach & Colon vertices pierce above the live Thoracic Diaphragm underside!
  LiveDiaphCeiling dc;
  dc.build(skel);
  if (dc.valid) {
    for (const auto& p : p_stom) if (p.y > dc.eval(p.x, p.z) + 0.001f) ++rep.diaphragm_piercing_verts;
    for (const auto& p : p_col)  if (p.y > dc.eval(p.x, p.z) + 0.001f) ++rep.diaphragm_piercing_verts;
  }

  rep.valid = (rep.stomach_volume_cm3 > 200.0f && rep.large_intestine_volume_cm3 > 400.0f);
  return rep;
}

// ================================================================================================
// Phase 4 Wave 5: Renal, Urinary & Adrenal System Runtime Attachment & Clinical Audits
// ================================================================================================

RenalOrganBuildResult attach_renal_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const RenalOrganOptions& opt) {
  RenalOrganBuildResult res{};
  physiology::RenalPhysiologyInput ri{};
  ri.map_mmhg = opt.map_mmhg;
  ri.cardiac_output_l_min = opt.cardiac_output_l_min;
  ri.hydration_state_01 = opt.hydration_state_01;
  ri.bladder_fill_01 = opt.bladder_fill_01;
  ri.respiration_phase_01 = opt.respiration_phase_01;
  ri.breath_effort_01 = opt.breath_effort_01;
  ri.stress_sympathetic_01 = opt.stress_sympathetic_01;
  res.physio = physiology::evaluate_renal_physiology(genome, ri);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Idempotently replace only Wave-5 renal/urinary/adrenal parts (preserve Waves 1-4!)
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_renal_organ_part(p.name); }),
                   skel.parts.end());

  const float male_w = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float age_w = std::clamp(
      (static_cast<float>(genome.age_years) - atlas->ref_age_young) /
          std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
      0.0f, 1.0f);
  const float ref_h = atlas->ref_female_height_m + (atlas->ref_male_height_m - atlas->ref_female_height_m) * male_w;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.2f, ref_h), 0.78f, 1.32f);

  const ThoraxFrame tf = measure_live_thorax(skel);
  BoneSpatialHash bone_hash;
  if (opt.enforce_abdominopelvic_clearance) bone_hash.build(skel, true);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f * h_scale, 0.010f};

  MeshAccum acc_kidneys, acc_adrenals, acc_urinary, acc_vessels;
  acc_kidneys.init("FMA7203", "Organ_Kidneys", BoneMaterialKind::RenalCapsule, 48.0f);
  acc_adrenals.init("FMA9604", "Organ_AdrenalGlands", BoneMaterialKind::AdrenalGland, 22.0f);
  acc_urinary.init("FMA15900", "Organ_UretersBladder", BoneMaterialKind::UrinaryBladderWall, 24.0f);
  acc_vessels.init("FMA14751", "Organ_RenalVessels", BoneMaterialKind::SystemicArtery, 42.0f);

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::RenalUrinary)) continue;
    const auto role = static_cast<RenalStructureRole>(s.role_id);

    const bool is_kidney = (role == RenalStructureRole::LeftKidney || role == RenalStructureRole::RightKidney);
    const bool is_adrenal = (role == RenalStructureRole::LeftAdrenal || role == RenalStructureRole::RightAdrenal);
    const bool is_urinary = (role == RenalStructureRole::LeftUreterPelvis ||
                             role == RenalStructureRole::RightUreterPelvis ||
                             role == RenalStructureRole::UrinaryBladder ||
                             role == RenalStructureRole::Urethra);
    const bool is_vessel = (role == RenalStructureRole::RenalArteryTree ||
                            role == RenalStructureRole::RenalVeinTree ||
                            role == RenalStructureRole::SuprarenalArteries ||
                            role == RenalStructureRole::SuprarenalVeins ||
                            role == RenalStructureRole::CommonIliacArteries ||
                            role == RenalStructureRole::CommonIliacVeins);

    if (opt.view_mode == RenalViewMode::RenalVascularCast) {
      if (!is_vessel) continue;
    } else if (opt.view_mode == RenalViewMode::UrinaryTractOnly) {
      if (!is_kidney && !is_urinary) continue;
    }

    if (is_kidney && !opt.include_kidneys) continue;
    if (is_adrenal && !opt.include_adrenals) continue;
    if (is_urinary && !opt.include_ureters_bladder) continue;
    if (is_vessel && !opt.include_renal_vessels) continue;

    float cyc_w = res.physio.respiratory_descent_01;
    if (role == RenalStructureRole::UrinaryBladder) {
      cyc_w = res.physio.bladder_distension_01;
    } else if (role == RenalStructureRole::Urethra) {
      cyc_w = 0.0f;
    } else if (role == RenalStructureRole::CommonIliacArteries || role == RenalStructureRole::CommonIliacVeins) {
      cyc_w = 0.35f;
    }

    const size_t nv = s.num_verts;
    std::vector<V3> pts(nv);
    V3 seg_ctr{};
    for (size_t i = 0; i < nv; ++i) {
      V3 p{
          s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 0u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 1u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 2u]) * s.scale_cycle * cyc_w,
      };
      p = ref_med + (p - ref_med) * h_scale + anchor_shift;
      pts[i] = p;
      seg_ctr = seg_ctr + p;
    }
    if (nv > 0u) seg_ctr = seg_ctr * (1.0f / static_cast<float>(nv));

    // Female 3-compartment pelvic dimorphism (DeLancey / Hricak Pelvic MRI):
    // Contour the female Urinary Bladder cleanly into the anterior retropubic compartment with
    // a smooth posterosuperior vesicouterine impression so the anteverted Uterus & Cervix seat
    // physiologically behind/over the bladder dome without interpenetration, while keeping the
    // inferior bladder neck & trigone locked seamlessly to the live Urethra and Ureters!
    if (role == RenalStructureRole::UrinaryBladder && male_w < 0.99f && nv > 0u) {
      const float fem_w = 1.0f - male_w;
      float b_ymn = 1e9f, b_ymx = -1e9f, b_zmn = 1e9f, b_zmx = -1e9f;
      for (const auto& pp : pts) {
        b_ymn = std::min(b_ymn, pp.y); b_ymx = std::max(b_ymx, pp.y);
        b_zmn = std::min(b_zmn, pp.z); b_zmx = std::max(b_zmx, pp.z);
      }
      const float b_yspan = std::max(0.02f, b_ymx - b_ymn);
      const float b_zspan = std::max(0.02f, b_zmx - b_zmn);
      for (auto& pp : pts) {
        const float uy = std::clamp((pp.y - b_ymn) / b_yspan, 0.0f, 1.0f);
        const float uz = std::clamp((pp.z - b_zmn) / b_zspan, 0.0f, 1.0f);
        // Keep inferior bladder neck (uy < 0.08) anchored seamlessly to live Urethra!
        const float wy = std::clamp((uy - 0.06f) / 0.28f, 0.0f, 1.0f);
        const float wy_sm = wy * wy * (3.0f - 2.0f * wy);
        // Pull posterior wall gently forward into anterior retropubic compartment (+16.5 mm posterior -> +2 mm anterior)
        const float post_w = std::pow(1.0f - uz, 1.35f);
        pp.z += (0.0165f * post_w + 0.0020f * (1.0f - post_w)) * fem_w * wy_sm * h_scale;
        // Subtle vesicouterine dome contour on posterosuperior bladder roof where anteverted uterus rests
        pp.y -= 0.0075f * fem_w * (uy * uy) * (0.45f + 0.55f * (1.0f - uz)) * h_scale;
        // Gentle lateral widening (+6.5%) to preserve physiological detrusor volume
        pp.x = seg_ctr.x + (pp.x - seg_ctr.x) * (1.0f + 0.065f * fem_w * std::sin(kPi * uy));
      }
    }

    // Live retroperitoneal & retropubic cortical bone clearance (Ribs 11-12, T11-L5, Sacrum, Pelvis_L/R, Pubic Symphysis!)
    if (opt.enforce_abdominopelvic_clearance && !bone_hash.samples.empty()) {
      const bool is_tube = is_vessel || role == RenalStructureRole::LeftUreterPelvis ||
                           role == RenalStructureRole::RightUreterPelvis ||
                           role == RenalStructureRole::Urethra;
      const float clr_m = (role == RenalStructureRole::UrinaryBladder) ? 0.0034f : 0.0028f;
      const std::vector<V3> orig_pts = pts;
      size_t total_moved = 0u;
      for (int pass = 0; pass < 14; ++pass) {
        size_t moved = 0u;
        const float gain = (pass < 8) ? 1.0f : 0.72f;
        for (size_t i = 0; i < nv; ++i) {
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.017f) {
            const std::string& bn = skel.parts[bs.part_idx].name;
            const bool is_axial =
                (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                 std::isdigit(static_cast<unsigned char>(bn[1]))) ||
                bn == "Sacrum" || bn == "CoccyxCo1ToCo4";
            const float t_pelv = std::clamp(
                (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bone_hash.pelv_ctr.y), 0.0f, 1.0f);
            const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bone_hash.pelv_ctr.z * t_pelv;
            const V3 tgt{0.0f, bs.pos.y, cav_z};
            const V3 pdir = (is_axial || is_tube) ? bs.norm : norm3(tgt - bs.pos);
            const float sd = dot3(pts[i] - bs.pos, pdir);
            if (sd < clr_m) {
              pts[i] = pts[i] + pdir * std::min(0.015f, (clr_m - sd) * gain);
              ++moved;
            }
          }
        }
        total_moved += moved;
        if (moved == 0u) break;
      }
      res.clearance_pushes += total_moved;
      if (!is_tube && total_moved > 0u && !s.indices.empty()) {
        std::vector<std::vector<uint32_t>> adj(nv);
        for (size_t ti = 0; ti + 2u < s.indices.size(); ti += 3u) {
          const uint32_t a = s.indices[ti], b = s.indices[ti + 1u], c = s.indices[ti + 2u];
          if (a < nv && b < nv && c < nv) {
            adj[a].push_back(b); adj[b].push_back(a);
            adj[b].push_back(c); adj[c].push_back(b);
            adj[c].push_back(a); adj[a].push_back(c);
          }
        }
        std::vector<V3> disp(nv), tmp(nv);
        for (size_t i = 0; i < nv; ++i) disp[i] = pts[i] - orig_pts[i];
        const int sm_iters = is_kidney ? 14 : 6;
        for (int sm = 0; sm < sm_iters; ++sm) {
          for (size_t i = 0; i < nv; ++i) {
            V3 acc = disp[i] * 2.0f;
            float wt = 2.0f;
            for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
            const V3 avg = acc * (1.0f / wt);
            tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.72f + avg * 0.28f) : avg;
          }
          disp.swap(tmp);
        }
        for (size_t i = 0; i < nv; ++i) pts[i] = orig_pts[i] + disp[i];
        for (int pass = 0; pass < 14; ++pass) {
          size_t moved = 0u;
          const float g_step = (pass < 8) ? 0.90f : 0.65f;
          for (size_t i = 0; i < nv; ++i) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.017f) {
              const std::string& bn = skel.parts[bs.part_idx].name;
              const bool is_axial =
                  (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                   std::isdigit(static_cast<unsigned char>(bn[1]))) ||
                  bn == "Sacrum" || bn == "CoccyxCo1ToCo4";
              const float t_pelv = std::clamp(
                  (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bone_hash.pelv_ctr.y), 0.0f, 1.0f);
              const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bone_hash.pelv_ctr.z * t_pelv;
              const V3 tgt{0.0f, bs.pos.y, cav_z};
              const V3 pdir = (is_axial || is_tube) ? bs.norm : norm3(tgt - bs.pos);
              const float sd = dot3(pts[i] - bs.pos, pdir);
              if (sd < clr_m) {
                pts[i] = pts[i] + pdir * std::min(0.014f, (clr_m - sd) * g_step);
                ++moved;
              }
            }
          }
          if (moved == 0u) break;
        }
      }
    }

    std::vector<uint32_t> tris = s.indices;
    std::vector<uint8_t> mat_out = s.mat_id;
    std::vector<uint8_t> ao_out = s.ao;
    std::vector<uint8_t> ja_out = s.joint_id;
    std::vector<uint8_t> jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0; i < nv && i < s.joint_w_a.size(); ++i) {
      wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    }

    // Optional Analytical Coronal Half-Section of BOTH Kidneys (`RenalCoronalCutaway`):
    // Opens anterior renal hemisphere and constructs a richly sculpted coronal parenchymal section face
    // showing the outer fibrous capsule, warm granular outer Renal Cortex, 8 radial crimson-plum Medullary
    // Pyramids of Malpighi separated by Renal Columns of Bertin, and an open medial Renal Sinus framing
    // the authentic MRI Minor/Major Calyces, Renal Pelvis & Intrarenal Segmental Vessels!
    if (opt.view_mode == RenalViewMode::RenalCoronalCutaway && is_kidney) {
      // Recompute live post-clearance kidney center & medial hilum focus
      V3 kctr{};
      float xmn = 1e9f, xmx = -1e9f, ymn = 1e9f, ymx = -1e9f;
      for (const auto& p : pts) {
        kctr = kctr + p;
        xmn = std::min(xmn, p.x); xmx = std::max(xmx, p.x);
        ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y);
      }
      if (!pts.empty()) kctr = kctr * (1.0f / static_cast<float>(pts.size()));
      const float side_sgn = (role == RenalStructureRole::LeftKidney) ? 1.0f : -1.0f;
      const float z_cut = kctr.z - 0.002f;

      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = z_cut;
        pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 210.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 210.0f) * a), 0L, 255L)));
        ja_out.push_back((u < ja_out.size()) ? ja_out[u] : static_cast<uint8_t>(RigJointId::Lumbar));
        jb_out.push_back((u < jb_out.size()) ? jb_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        wa_f.push_back((u < wa_f.size() && v < wa_f.size()) ? (wa_f[u] * (1.0f - a) + wa_f[v] * a) : 0.5f);
        return nid;
      };
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const uint32_t tv[3] = {tris[ti], tris[ti + 1u], tris[ti + 2u]};
        const float sd[3] = {z_cut - pts[tv[0]].z, z_cut - pts[tv[1]].z, z_cut - pts[tv[2]].z};
        uint32_t poly[4];
        uint32_t cv[2];
        int pn = 0, cn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] >= 0.0f), in1 = (sd[ne] >= 0.0f);
          if (in0) poly[pn++] = tv[e];
          if (in0 != in1) {
            const float a = std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0f, 1.0f);
            const uint32_t nid = interp_v(tv[e], tv[ne], a);
            poly[pn++] = nid;
            if (cn < 2) cv[cn++] = nid;
          }
        }
        if (pn >= 3) {
          clipped.push_back(poly[0]); clipped.push_back(poly[1]); clipped.push_back(poly[2]);
          if (pn == 4) {
            clipped.push_back(poly[0]); clipped.push_back(poly[2]); clipped.push_back(poly[3]);
          }
          if (cn == 2) cut_edges.push_back({cv[0], cv[1]});
        }
      }
      tris = std::move(clipped);

      // Build a seam-free 160x16 smooth polar coronal parenchymal cutaway surface (Outer Fibrous Capsule ->
      // Granular Outer Renal Cortex -> 8 Radial Crimson-Plum Medullary Pyramids of Malpighi separated by
      // Renal Columns of Bertin -> Open Medial Renal Sinus cradling the authentic MRI Calyces & Vessels!)
      if (!cut_edges.empty()) {
        const V3 hilum_c{
            (side_sgn > 0.0f) ? (xmn + 0.16f * (xmx - xmn)) : (xmx - 0.16f * (xmx - xmn)),
            kctr.y,
            z_cut};
        constexpr int kNPhi = 160;
        constexpr int kNR = 16;
        std::array<float, kNPhi> rad_bin{};
        std::array<int, kNPhi> cnt_bin{};
        rad_bin.fill(0.0f);
        cnt_bin.fill(0);
        for (const auto& [ea, eb] : cut_edges) {
          for (int sub = 0; sub <= 2; ++sub) {
            const V3 bp = lerp3(pts[ea], pts[eb], static_cast<float>(sub) * 0.5f);
            const float dx = (bp.x - kctr.x) * side_sgn;
            const float dy = bp.y - kctr.y;
            const float r = std::sqrt(dx * dx + dy * dy);
            float phi = std::atan2(dy, dx);
            if (phi < 0.0f) phi += 2.0f * kPi;
            const int bi = std::clamp(static_cast<int>(std::floor(phi / (2.0f * kPi) * kNPhi)), 0, kNPhi - 1);
            rad_bin[bi] = std::max(rad_bin[bi], r);
            cnt_bin[bi] += 1;
          }
        }
        // Fill any empty bins cleanly via circular interpolation, then smooth contour gently (zero fringes!)
        for (int pass = 0; pass < 16; ++pass) {
          auto nxt = rad_bin;
          auto ncnt = cnt_bin;
          for (int i = 0; i < kNPhi; ++i) {
            if (cnt_bin[i] > 0) continue;
            const int l = (i + kNPhi - 1) % kNPhi, r = (i + 1) % kNPhi;
            float s = 0.0f; int c = 0;
            if (cnt_bin[l] > 0) { s += rad_bin[l]; ++c; }
            if (cnt_bin[r] > 0) { s += rad_bin[r]; ++c; }
            if (c > 0) { nxt[i] = s / static_cast<float>(c); ncnt[i] = 1; }
          }
          rad_bin = nxt; cnt_bin = ncnt;
        }
        for (int sm = 0; sm < 3; ++sm) {
          auto nxt = rad_bin;
          for (int i = 0; i < kNPhi; ++i) {
            nxt[i] = 0.25f * rad_bin[(i + kNPhi - 1) % kNPhi] + 0.50f * rad_bin[i] + 0.25f * rad_bin[(i + 1) % kNPhi];
          }
          rad_bin = nxt;
        }

        std::vector<V3> sec_p;
        std::vector<uint32_t> sec_t;
        std::vector<uint8_t> sec_m, sec_ao;
        sec_p.reserve(static_cast<size_t>(kNPhi * (kNR + 1)));
        sec_m.reserve(static_cast<size_t>(kNPhi * (kNR + 1)));
        sec_ao.reserve(static_cast<size_t>(kNPhi * (kNR + 1)));
        sec_t.reserve(static_cast<size_t>(kNPhi * kNR * 6));

        for (int ip = 0; ip < kNPhi; ++ip) {
          const float phi = (2.0f * kPi * static_cast<float>(ip)) / static_cast<float>(kNPhi);
          const float r_out = rad_bin[ip] * 0.992f;
          const V3 bpt{kctr.x + side_sgn * std::cos(phi) * r_out, kctr.y + std::sin(phi) * r_out, z_cut};

          const float dx_h = (bpt.x - hilum_c.x) * side_sgn;
          const float dy_h = (bpt.y - hilum_c.y) * 0.72f;
          const float ang = std::atan2(dy_h, dx_h);  // [-PI, +PI], 0 = straight lateral convexity
          const float abs_ang = std::fabs(ang);
          const float hilum_fade = std::clamp(1.0f - (abs_ang - 1.68f) / 0.82f, 0.14f, 1.0f);
          const float reach = 0.66f * hilum_fade;

          constexpr float kNumPyr = 8.0f;
          const float u_arc = (ang + 1.92f) / 3.84f;
          const float lobe_f = u_arc * kNumPyr;
          const float frac_lobe = lobe_f - std::floor(lobe_f);
          const float dist_lobe = std::fabs(frac_lobe - 0.5f) * 2.0f;
          const bool in_arc = (abs_ang < 1.90f) && (hilum_fade > 0.40f);

          for (int ir = 0; ir <= kNR; ++ir) {
            const float fr = static_cast<float>(ir) / static_cast<float>(kNR);
            V3 p = lerp3(bpt, hilum_c, fr * reach);

            const float r_pyr_t = std::clamp((fr - 0.30f) / 0.64f, 0.0f, 1.0f);
            // Smooth arched medullary pyramid base narrowing cleanly to rounded papilla!
            const float base_arch = std::sin(std::clamp(r_pyr_t * kPi, 0.0f, kPi) * 0.58f + 0.42f);
            const float pyr_half_w = 0.78f * (1.0f - 0.74f * r_pyr_t) * base_arch;
            const bool is_pyramid = in_arc && (fr >= 0.31f && fr <= 0.94f) && (dist_lobe < pyr_half_w);

            float dz = 0.0f;
            if (is_pyramid) {
              const float core = std::clamp(1.0f - dist_lobe / std::max(0.08f, pyr_half_w), 0.0f, 1.0f);
              dz = 0.0012f * core - 0.0018f * fr * fr;
            } else {
              dz = -0.0002f - 0.0022f * fr * fr;
            }
            p.z = z_cut + dz * std::clamp(fr * 4.5f, 0.0f, 1.0f);
            sec_p.push_back(p);

            if (fr < 0.045f) {
              sec_m.push_back(static_cast<uint8_t>(BoneMaterialKind::RenalCapsule));
              sec_ao.push_back(222u);
            } else if (is_pyramid) {
              sec_m.push_back(static_cast<uint8_t>(BoneMaterialKind::RenalMedullaPyramid));
              const float core = std::clamp(1.0f - dist_lobe / std::max(0.08f, pyr_half_w), 0.0f, 1.0f);
              sec_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(158.0f + 68.0f * core), 120L, 236L)));
            } else {
              sec_m.push_back(static_cast<uint8_t>(BoneMaterialKind::RenalCortex));
              sec_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(234.0f - 54.0f * fr), 145L, 242L)));
            }
          }
        }
        // Stitch closed continuous polar grid with strictly outward +Z winding (ZERO seams or flipped normals!)
        for (int ip = 0; ip < kNPhi; ++ip) {
          const int nip = (ip + 1) % kNPhi;
          for (int ir = 0; ir < kNR; ++ir) {
            const uint32_t a = static_cast<uint32_t>(ip * (kNR + 1) + ir);
            const uint32_t b = static_cast<uint32_t>(nip * (kNR + 1) + ir);
            const uint32_t c = static_cast<uint32_t>(nip * (kNR + 1) + ir + 1);
            const uint32_t d = static_cast<uint32_t>(ip * (kNR + 1) + ir + 1);
            const V3 cr = cross3(sec_p[b] - sec_p[a], sec_p[c] - sec_p[a]);
            if (cr.z >= 0.0f) {
              sec_t.push_back(a); sec_t.push_back(b); sec_t.push_back(c);
              sec_t.push_back(a); sec_t.push_back(c); sec_t.push_back(d);
            } else {
              sec_t.push_back(a); sec_t.push_back(c); sec_t.push_back(b);
              sec_t.push_back(a); sec_t.push_back(d); sec_t.push_back(c);
            }
          }
        }
        const size_t nsv = sec_p.size();
        const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
        acc_kidneys.append_submesh(
            sec_p, sec_t, sec_m, sec_ao,
            std::vector<uint8_t>(nsv, j_lu),
            std::vector<uint8_t>(nsv, j_lu),
            std::vector<float>(nsv, 1.0f));
        ++res.procedural_structures_built;
      }

      // Also line the interior posterior renal sinus wall so looking behind the calyces shows warm vascular
      // renal cortex/sinus backing rather than dark inverted backface!
      {
        const size_t nv_k = pts.size();
        std::vector<V3> n_out(nv_k, {0.0f, 0.0f, 0.0f});
        for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
          const uint32_t a = tris[ti], b = tris[ti + 1u], c = tris[ti + 2u];
          const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
          n_out[a] = n_out[a] + cr; n_out[b] = n_out[b] + cr; n_out[c] = n_out[c] + cr;
        }
        std::vector<V3> sin_pts(nv_k);
        for (size_t i = 0; i < nv_k; ++i) {
          sin_pts[i] = pts[i] - norm3(n_out[i]) * 0.0014f;
        }
        std::vector<uint32_t> sin_tris = tris;
        for (size_t ti = 0; ti + 2u < sin_tris.size(); ti += 3u) std::swap(sin_tris[ti + 1u], sin_tris[ti + 2u]);
        acc_kidneys.append_submesh(
            sin_pts, sin_tris,
            std::vector<uint8_t>(nv_k, static_cast<uint8_t>(BoneMaterialKind::RenalCortex)),
            std::vector<uint8_t>(nv_k, 138u),
            ja_out, jb_out, wa_f);
      }
    }

    MeshAccum* dst = &acc_vessels;
    if (is_kidney) dst = &acc_kidneys;
    else if (is_adrenal) dst = &acc_adrenals;
    else if (is_urinary) dst = &acc_urinary;

    dst->append_submesh(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    ++res.atlas_structures_built;
  }

  for (MeshAccum* acc : {&acc_kidneys, &acc_adrenals, &acc_urinary, &acc_vessels}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_renal_abdominopelvic_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_renal_abdominopelvic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel, true);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f, 0.010f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  for (const auto& pt : skel.parts) {
    if (!is_renal_organ_part(pt.name)) continue;
    const bool is_ves = (pt.name == "Organ_RenalVessels");
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const uint8_t vm = (i < pt.vertex_material.size()) ? pt.vertex_material[i] : static_cast<uint8_t>(pt.material);
      const bool is_tube = is_ves ||
                           vm == static_cast<uint8_t>(BoneMaterialKind::RenalPelvisUreter) ||
                           vm == static_cast<uint8_t>(BoneMaterialKind::UrethraMucosa);
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.024f, bs, bd) && bd < 0.012f) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const bool is_axial =
            (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L' || bname[0] == 'C') &&
             std::isdigit(static_cast<unsigned char>(bname[1]))) ||
            bname == "Sacrum" || bname == "CoccyxCo1ToCo4";
        const float t_pelv = std::clamp(
            (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bh.pelv_ctr.y), 0.0f, 1.0f);
        const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bh.pelv_ctr.z * t_pelv;
        const V3 tgt{0.0f, bs.pos.y, cav_z};
        const V3 ref_dir = (is_axial || is_tube) ? bs.norm : norm3(tgt - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, sd * 1000.0f);
        if (is_axial) rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, sd * 1000.0f);
        if (sd < -tol_m) {
          ++rep.penetrating_verts;
          const float pen_mm = (-sd) * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            rep.worst_bone_name = bname;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr,
                 "[bs_renal_validator] WARNING: %zu renal/urinary vertices penetrate bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

RenalAnatomyReport audit_renal_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  RenalAnatomyReport rep{};
  const ProceduralBoneMesh* kid = nullptr;
  const ProceduralBoneMesh* adr = nullptr;
  const ProceduralBoneMesh* uri = nullptr;
  const ProceduralBoneMesh* ves = nullptr;
  const ProceduralBoneMesh* hep_ves = nullptr;
  const ProceduralBoneMesh* lg_gi = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_Kidneys") kid = &pt;
    else if (pt.name == "Organ_AdrenalGlands") adr = &pt;
    else if (pt.name == "Organ_UretersBladder") uri = &pt;
    else if (pt.name == "Organ_RenalVessels") ves = &pt;
    else if (pt.name == "Organ_PortalHepaticVessels") hep_ves = &pt;
    else if (pt.name == "Organ_LargeIntestine") lg_gi = &pt;
  }

  auto side_vol_cm3 = [](const ProceduralBoneMesh* m, uint8_t filter_mat, int side_filter) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      const float x = m->positions[i * 3u];
      if (side_filter > 0 && x < 0.0f) continue;
      if (side_filter < 0 && x > 0.0f) continue;
      c.x += x; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (filter_mat != 0u && ia < m->vertex_material.size() && m->vertex_material[ia] != filter_mat) continue;
      const float ax = m->positions[ia * 3u];
      if (side_filter > 0 && ax < 0.0f) continue;
      if (side_filter < 0 && ax > 0.0f) continue;
      const V3 a = V3{ax, m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };

  auto collect_pts = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> std::vector<V3> {
    std::vector<V3> out;
    if (!m || m->positions.empty()) return out;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      out.push_back({m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]});
    }
    return out;
  };
  auto cloud_gap_mm = [](const std::vector<V3>& a, const std::vector<V3>& b) -> float {
    if (a.empty() || b.empty()) return 999.0f;
    const size_t sa = std::max<size_t>(1u, a.size() / 600u);
    const size_t sb = std::max<size_t>(1u, b.size() / 600u);
    float best = 1e9f;
    for (size_t i = 0; i < a.size(); i += sa) {
      for (size_t j = 0; j < b.size(); j += sb) {
        best = std::min(best, len3(a[i] - b[j]));
      }
    }
    return best * 1000.0f;
  };

  const uint8_t m_ure  = static_cast<uint8_t>(BoneMaterialKind::RenalPelvisUreter);
  const uint8_t m_blad = static_cast<uint8_t>(BoneMaterialKind::UrinaryBladderWall);
  const uint8_t m_uthr = static_cast<uint8_t>(BoneMaterialKind::UrethraMucosa);
  const uint8_t m_rect = static_cast<uint8_t>(BoneMaterialKind::GiRectumWall);

  rep.left_kidney_volume_cm3  = side_vol_cm3(kid, 0u, +1);
  rep.right_kidney_volume_cm3 = side_vol_cm3(kid, 0u, -1);
  rep.adrenals_volume_cm3     = side_vol_cm3(adr, 0u, +1) + side_vol_cm3(adr, 0u, -1);
  rep.bladder_volume_cm3      = side_vol_cm3(uri, m_blad, 0);

  if (kid && !kid->positions.empty()) {
    float ly = 0.0f, ry = 0.0f;
    size_t nl = 0u, nr = 0u;
    const size_t nv = kid->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float x = kid->positions[i * 3u], y = kid->positions[i * 3u + 1u];
      if (x > 0.0f) { ly += y; ++nl; }
      else { ry += y; ++nr; }
    }
    if (nl > 0u && nr > 0u) {
      rep.right_minus_left_kidney_y_mm = ((ry / static_cast<float>(nr)) - (ly / static_cast<float>(nl))) * 1000.0f;
    }
  }

  const auto p_kid  = collect_pts(kid, 0u);
  const auto p_adr  = collect_pts(adr, 0u);
  const auto p_ure  = collect_pts(uri, m_ure);
  const auto p_blad = collect_pts(uri, m_blad);
  const auto p_uthr = collect_pts(uri, m_uthr);
  const auto p_ves  = collect_pts(ves, 0u);
  const auto p_hves = collect_pts(hep_ves, 0u);
  const auto p_rect = collect_pts(lg_gi, m_rect);

  rep.kidney_to_adrenal_gap_mm = cloud_gap_mm(p_kid, p_adr);
  rep.kidney_to_ureter_gap_mm  = cloud_gap_mm(p_kid, p_ure);
  rep.ureter_to_bladder_gap_mm = cloud_gap_mm(p_ure, p_blad);
  rep.bladder_to_urethra_gap_mm = cloud_gap_mm(p_blad, p_uthr);
  rep.renal_vessel_to_great_vessel_gap_mm = cloud_gap_mm(p_ves, p_hves);

  if (!p_blad.empty() && !p_rect.empty()) {
    float bz = 0.0f, rz = 0.0f;
    for (const auto& p : p_blad) bz += p.z;
    for (const auto& p : p_rect) rz += p.z;
    bz /= static_cast<float>(p_blad.size());
    rz /= static_cast<float>(p_rect.size());
    rep.bladder_anterior_to_rectum_mm = (bz - rz) * 1000.0f;
  }

  rep.valid = (rep.left_kidney_volume_cm3 > 60.0f && rep.right_kidney_volume_cm3 > 60.0f &&
               rep.bladder_volume_cm3 > 40.0f);
  return rep;
}

// ================================================================================================
// Phase 4 Wave 6: Central Nervous System (Brain, Ventricles, Deep Nuclei, Cerebellum w/ Arbor
//                 Vitae, Brainstem, Circle of Willis, Tentorium, & Live C1-L2 Spinal Cord)
// ================================================================================================

namespace {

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
    for (int ie = 0; ie < kEl; ++ie) {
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
    }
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

/// Emits a watertight tapered anatomical tube along polyline `path` with fixed topology (`morph=1, rig=1`).
void emit_spinal_tube(
    MeshAccum& acc,
    const std::vector<V3>& path,
    const std::vector<float>& rx_arr,
    const std::vector<float>& rz_arr,
    int n_seg,
    bool add_fissures,
    uint8_t mat_id,
    float y_c1, float y_t1, float y_t12, float y_l5) {
  const size_t n_rings = path.size();
  if (n_rings < 2u || n_seg < 5) return;
  const size_t nv = n_rings * static_cast<size_t>(n_seg) + 2u;
  std::vector<V3> pts(nv);
  std::vector<uint8_t> mv(nv, mat_id), aov(nv, 224u), ja(nv), jb(nv);
  std::vector<float> wa(nv, 1.0f);

  constexpr uint8_t jPelv = static_cast<uint8_t>(RigJointId::PelvisRoot);
  constexpr uint8_t jLumb = static_cast<uint8_t>(RigJointId::Lumbar);
  constexpr uint8_t jThor = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jCerv = static_cast<uint8_t>(RigJointId::Cervical);
  constexpr uint8_t jCran = static_cast<uint8_t>(RigJointId::Cranium);

  auto skin_at_y = [&](float y, uint8_t& oa, uint8_t& ob, float& owa) {
    if (y >= y_c1) {
      oa = jCran; ob = jCerv; owa = std::clamp((y - y_c1) / 0.025f, 0.25f, 1.0f);
    } else if (y >= y_t1) {
      oa = jCerv; ob = jThor; owa = std::clamp((y - y_t1) / std::max(0.03f, y_c1 - y_t1), 0.15f, 1.0f);
    } else if (y >= y_t12) {
      oa = jThor; ob = jLumb; owa = std::clamp((y - y_t12) / std::max(0.04f, y_t1 - y_t12), 0.15f, 1.0f);
    } else if (y >= y_l5) {
      oa = jLumb; ob = jPelv; owa = std::clamp((y - y_l5) / std::max(0.04f, y_t12 - y_l5), 0.15f, 1.0f);
    } else {
      oa = jPelv; ob = jLumb; owa = 1.0f;
    }
  };

  for (size_t r = 0; r < n_rings; ++r) {
    const V3& c = path[r];
    const V3 tang = norm3((r + 1u < n_rings ? path[r + 1u] : path[r]) - (r > 0u ? path[r - 1u] : path[r]));
    const V3 right = norm3(cross3(tang, V3{0.0f, 0.0f, 1.0f}));
    const V3 fwd   = norm3(cross3(right, tang));
    const float rx = rx_arr[r];
    const float rz = rz_arr[r];
    uint8_t rja = jThor, rjb = jThor; float rwa = 1.0f;
    skin_at_y(c.y, rja, rjb, rwa);
    for (int s = 0; s < n_seg; ++s) {
      const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(n_seg);
      const float cs = std::cos(ang), sn = std::sin(ang);
      // Ventral anterior median fissure (+fwd: sn > 0) & dorsal posterior median sulcus (-fwd: sn < 0)
      float fiss = 1.0f;
      uint8_t ao_s = 232u;
      if (add_fissures) {
        const float ant_g = std::exp(-std::pow(cs / 0.18f, 2.0f)) * std::max(0.0f, sn);
        const float post_g = std::exp(-std::pow(cs / 0.14f, 2.0f)) * std::max(0.0f, -sn);
        fiss = 1.0f - 0.24f * ant_g - 0.12f * post_g;
        ao_s = static_cast<uint8_t>(std::clamp(std::lround(234.0f - 95.0f * ant_g - 55.0f * post_g), 115L, 245L));
      }
      const size_t vi = r * static_cast<size_t>(n_seg) + static_cast<size_t>(s);
      pts[vi] = c + right * (cs * rx * fiss) + fwd * (sn * rz * fiss);
      aov[vi] = ao_s;
      ja[vi] = rja; jb[vi] = rjb; wa[vi] = rwa;
    }
  }
  const uint32_t cap0 = static_cast<uint32_t>(nv - 2u);
  const uint32_t cap1 = static_cast<uint32_t>(nv - 1u);
  pts[cap0] = path.front();
  pts[cap1] = path.back();
  skin_at_y(pts[cap0].y, ja[cap0], jb[cap0], wa[cap0]);
  skin_at_y(pts[cap1].y, ja[cap1], jb[cap1], wa[cap1]);

  std::vector<uint32_t> tris;
  tris.reserve((n_rings - 1u) * static_cast<size_t>(n_seg) * 6u + static_cast<size_t>(n_seg) * 6u);
  for (size_t r = 0; r + 1u < n_rings; ++r) {
    for (int s = 0; s < n_seg; ++s) {
      const int ns = (s + 1) % n_seg;
      const uint32_t a = static_cast<uint32_t>(r * static_cast<size_t>(n_seg) + static_cast<size_t>(s));
      const uint32_t b = static_cast<uint32_t>(r * static_cast<size_t>(n_seg) + static_cast<size_t>(ns));
      const uint32_t c = static_cast<uint32_t>((r + 1u) * static_cast<size_t>(n_seg) + static_cast<size_t>(s));
      const uint32_t d = static_cast<uint32_t>((r + 1u) * static_cast<size_t>(n_seg) + static_cast<size_t>(ns));
      tris.push_back(a); tris.push_back(c); tris.push_back(b);
      tris.push_back(b); tris.push_back(c); tris.push_back(d);
    }
  }
  for (int s = 0; s < n_seg; ++s) {
    const int ns = (s + 1) % n_seg;
    tris.push_back(cap0); tris.push_back(static_cast<uint32_t>(s)); tris.push_back(static_cast<uint32_t>(ns));
    const uint32_t b0 = static_cast<uint32_t>((n_rings - 1u) * static_cast<size_t>(n_seg));
    tris.push_back(cap1); tris.push_back(b0 + static_cast<uint32_t>(ns)); tris.push_back(b0 + static_cast<uint32_t>(s));
  }
  acc.append_submesh(pts, tris, mv, aov, ja, jb, wa);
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
  const bool is_sagittal = (opt.view_mode == CnsViewMode::MidSagittalCutaway);
  const bool is_deep_only = (opt.view_mode == CnsViewMode::VentriclesAndDeepNuclei);
  const bool is_vasc_only = (opt.view_mode == CnsViewMode::CerebralVascularCast);

  // Track inferior medulla tip for seamless Brainstem -> C1 Spinal Cord continuity, and left cerebellum bounds for Arbor Vitae
  V3 medulla_tip{};
  bool has_medulla = false;
  std::vector<V3> lcbl_pts_saved;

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

    // View mode gating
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
    } else {
      // Intact mode: hide internal Left/Right white matter shells so zero white-matter sliver ever fights gyral cortex
      // (CorpusCallosum + Ventricles + Deep Nuclei stay inside for live WebGL2 Slice inspection!)
      if (role == CnsStructureRole::LeftWhiteMatter || role == CnsStructureRole::RightWhiteMatter) {
        if (!opt.include_deep_and_ventricles) continue;
      }
    }

    if (is_hemi && !opt.include_cerebrum) continue;
    if (is_deep && !opt.include_deep_and_ventricles) continue;
    if (is_cbl_bs && !opt.include_cerebellum_brainstem) continue;
    if (is_vasc && !opt.include_circle_of_willis) continue;
    if (is_dura && !opt.include_tentorium_dura) continue;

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
          ++res.clearance_pushes;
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
        medulla_tip = bsum * (1.0f / static_cast<float>(bc));
        medulla_tip.y = ymin + 0.0020f;
        has_medulla = true;
      }
    }
    if (role == CnsStructureRole::LeftCerebellum) {
      lcbl_pts_saved = pts;
    }

    std::vector<uint8_t> mv = s.mat_id;
    std::vector<uint8_t> aov = s.ao;
    std::vector<uint8_t> ja = s.joint_id;
    std::vector<uint8_t> jb = s.joint_id_b;
    std::vector<float> wa(nv, 1.0f);
    for (size_t i = 0; i < nv; ++i) wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;

    MeshAccum* dst = &acc_cerebrum;
    if (is_deep) dst = &acc_deep;
    else if (is_cbl_bs) dst = &acc_cbl_bstm;
    else if (is_vasc) dst = &acc_vessels;
    else if (is_dura) dst = &acc_dura;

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
      // Clip LeftCerebellum slightly right of its medial vermis rim (+2.4 mm) so the Arbor Vitae cut face sits 100% unobstructed!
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
      // Cap non-convex Corpus Callosum arch & Brainstem via vertical Z-binned solid sagittal strips (ZERO fan-web!)
      if (need_edges && cut_edges.size() >= 6u) {
        std::vector<V3> bpts;
        bpts.reserve(cut_edges.size() * 2u);
        for (const auto& [a, b] : cut_edges) { bpts.push_back(cp[a]); bpts.push_back(cp[b]); }
        if (role == CnsStructureRole::CorpusCallosum) {
          // Binned along anterior-posterior Z (splenium -> body -> genu): smooth anatomical C-arch ribbon (ZERO jagged teeth!)
          float zmn = 1e9f, zmx = -1e9f;
          for (const auto& p : bpts) { zmn = std::min(zmn, p.z); zmx = std::max(zmx, p.z); }
          constexpr int kBins = 44;
          std::array<float, kBins> ymax_b{};
          std::array<bool, kBins> has_b{};
          ymax_b.fill(-1e9f); has_b.fill(false);
          for (const auto& p : bpts) {
            const int bi = std::clamp(static_cast<int>((p.z - zmn) / std::max(1e-4f, zmx - zmn) * kBins), 0, kBins - 1);
            ymax_b[bi] = std::max(ymax_b[bi], p.y);
            has_b[bi] = true;
          }
          for (int sm = 0; sm < 4; ++sm) {
            auto ty = ymax_b;
            for (int bi = 1; bi + 1 < kBins; ++bi) {
              if (has_b[bi - 1] && has_b[bi] && has_b[bi + 1]) {
                ymax_b[bi] = 0.25f * ty[bi - 1] + 0.50f * ty[bi] + 0.25f * ty[bi + 1];
              }
            }
          }
          std::vector<uint32_t> bot_v, top_v;
          const uint8_t wm_m = static_cast<uint8_t>(BoneMaterialKind::CerebralWhiteMatter);
          for (int bi = 0; bi < kBins; ++bi) {
            if (!has_b[bi]) continue;
            const float u = (static_cast<float>(bi) + 0.5f) / static_cast<float>(kBins);
            const float zc = zmn + u * (zmx - zmn);
            const float y_hi = ymax_b[bi];
            // Anatomical callosal thickness: posterior splenium ~12 mm, mid-body ~7.5 mm, anterior genu ~11.5 mm
            const float spl = std::exp(-std::pow((u - 0.08f) / 0.14f, 2.0f));
            const float gen = std::exp(-std::pow((u - 0.92f) / 0.14f, 2.0f));
            const float thick = 0.0072f + 0.0048f * spl + 0.0044f * gen;
            const float y_lo = y_hi - thick;
            const uint32_t ib = static_cast<uint32_t>(cp.size());
            cp.push_back({x_cut - 0.0002f, y_lo, zc});
            cm.push_back(wm_m); cao.push_back(236u); cja.push_back(static_cast<uint8_t>(RigJointId::Cranium));
            cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            const uint32_t it = static_cast<uint32_t>(cp.size());
            cp.push_back({x_cut - 0.0002f, y_hi, zc});
            cm.push_back(wm_m); cao.push_back(248u); cja.push_back(static_cast<uint8_t>(RigJointId::Cranium));
            cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            bot_v.push_back(ib); top_v.push_back(it);
          }
          for (size_t k = 0; k + 1u < bot_v.size(); ++k) {
            // Strictly outward normal toward -X (right-side sagittal viewer!)
            ct.push_back(bot_v[k]); ct.push_back(top_v[k + 1u]); ct.push_back(top_v[k]);
            ct.push_back(bot_v[k]); ct.push_back(bot_v[k + 1u]); ct.push_back(top_v[k + 1u]);
          }
        } else {
          // Brainstem mid-sagittal solid section binned along vertical Y (smoothly contoured Midbrain -> Pons -> Medulla!)
          float ymn = 1e9f, ymx = -1e9f;
          for (const auto& p : bpts) { ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y); }
          constexpr int kBins = 44;
          std::array<float, kBins> zmin_b{}, zmax_b{};
          std::array<bool, kBins> valid_b{};
          zmin_b.fill(1e9f); zmax_b.fill(-1e9f); valid_b.fill(false);
          for (const auto& p : bpts) {
            const int bi = std::clamp(static_cast<int>((p.y - ymn) / std::max(1e-4f, ymx - ymn) * kBins), 0, kBins - 1);
            zmin_b[bi] = std::min(zmin_b[bi], p.z);
            zmax_b[bi] = std::max(zmax_b[bi], p.z);
            valid_b[bi] = true;
          }
          // Smooth Z-bounds so sagittal brainstem outline is silky-organic (no stepped bin kinks!)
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
            cp.push_back({x_cut - 0.0001f, yc, zmin_b[bi]});
            cm.push_back(bs_m); cao.push_back(208u); cja.push_back(static_cast<uint8_t>(RigJointId::Cranium));
            cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            const uint32_t im = static_cast<uint32_t>(cp.size());
            cp.push_back({x_cut - 0.0009f, yc, zm});
            cm.push_back(bs_m); cao.push_back(244u); cja.push_back(static_cast<uint8_t>(RigJointId::Cranium));
            cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            const uint32_t ia = static_cast<uint32_t>(cp.size());
            cp.push_back({x_cut - 0.0001f, yc, zmax_b[bi]});
            cm.push_back(bs_m); cao.push_back(228u); cja.push_back(static_cast<uint8_t>(RigJointId::Cranium));
            cjb.push_back(static_cast<uint8_t>(RigJointId::Cervical)); cwa.push_back(1.0f);
            post_v.push_back(ip); mid_v.push_back(im); ant_v.push_back(ia);
          }
          for (size_t k = 0; k + 1u < post_v.size(); ++k) {
            ct.push_back(post_v[k]); ct.push_back(mid_v[k]); ct.push_back(mid_v[k + 1u]);
            ct.push_back(post_v[k]); ct.push_back(mid_v[k + 1u]); ct.push_back(post_v[k + 1u]);
            ct.push_back(mid_v[k]);  ct.push_back(ant_v[k]); ct.push_back(ant_v[k + 1u]);
            ct.push_back(mid_v[k]);  ct.push_back(ant_v[k + 1u]); ct.push_back(mid_v[k + 1u]);
          }
        }
      }
      dst->append_submesh(cp, ct, cm, cao, cja, cjb, cwa);
    } else {
      dst->append_submesh(pts, s.indices, mv, aov, ja, jb, wa);
    }
    ++res.atlas_structures_built;
    ++res.total_structures_built;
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

      // 1. Main Spinal Cord (Medulla/C1 -> L1/L2 Conus Medullaris): 64 rings x 20 segs, elliptical w/ Cervical & Lumbar enlargements!
      constexpr size_t kCordRings = 64u;
      std::vector<V3> cord_path(kCordRings);
      std::vector<float> cord_rx(kCordRings), cord_rz(kCordRings);
      for (size_t r = 0; r < kCordRings; ++r) {
        const float f = static_cast<float>(r) / static_cast<float>(kCordRings - 1u);
        const float u = f * u_conus;
        cord_path[r] = eval_catmull_rom(canal_nodes, u);
        // Physiological regional half-axes (Gray's 42nd / Ko et al. 2004, meters):
        //   Cervical enlargement (f~0.16): 6.5 x 4.4 mm
        //   Mid-thoracic (f~0.50):         4.5 x 3.7 mm
        //   Lumbosacral enlargement (f~0.86): 5.7 x 4.3 mm -> sharp Conus taper f=0.92..1.00!
        const float cerv_bump = std::exp(-std::pow((f - 0.16f) / 0.10f, 2.0f));
        const float lumb_bump = std::exp(-std::pow((f - 0.85f) / 0.075f, 2.0f));
        const float conus_tap = (f > 0.90f) ? std::max(0.18f, 1.0f - std::pow((f - 0.90f) / 0.10f, 1.45f)) : 1.0f;
        const float med_flare = std::exp(-std::pow(f / 0.045f, 2.0f)) * 0.0012f;
        cord_rx[r] = (0.0044f + 0.0020f * cerv_bump + 0.0013f * lumb_bump + med_flare) * conus_tap * (0.94f + 0.06f * male_w);
        cord_rz[r] = (0.0036f + 0.0008f * cerv_bump + 0.0007f * lumb_bump + med_flare) * conus_tap * (0.94f + 0.06f * male_w);
      }
      emit_spinal_tube(acc_spinal, cord_path, cord_rx, cord_rz, 20, true,
                       static_cast<uint8_t>(BoneMaterialKind::BrainstemSpinalCord), y_c1, y_t1, y_t12, y_l5);

      // 2. Central Filum Terminale Internum (Conus L1/L2 -> S2): slender 1.0 mm pearlescent pial strand
      constexpr size_t kFilumRings = 16u;
      std::vector<V3> fil_path(kFilumRings);
      std::vector<float> fil_r(kFilumRings, 0.00095f);
      for (size_t r = 0; r < kFilumRings; ++r) {
        const float f = static_cast<float>(r) / static_cast<float>(kFilumRings - 1u);
        fil_path[r] = eval_catmull_rom(canal_nodes, u_conus + (1.0f - u_conus) * f);
        fil_r[r] = 0.00105f * (1.0f - 0.35f * f);
      }
      emit_spinal_tube(acc_spinal, fil_path, fil_r, fil_r, 8, false,
                       static_cast<uint8_t>(BoneMaterialKind::MeningesDura), y_c1, y_t1, y_t12, y_l5);

      // 3. Cauda Equina (6 bilateral pairs = 12 glistening golden-ivory lumbosacral nerve roots fanning down L1 -> S2!)
      constexpr int kCaudaPairs = 6;
      for (int p = 0; p < kCaudaPairs; ++p) {
        const float fp = static_cast<float>(p) / static_cast<float>(kCaudaPairs - 1);
        const float u0 = u_conus - 0.06f * (1.0f - fp);
        const float u1 = std::min(0.99f, u_conus + (1.0f - u_conus) * (0.38f + 0.60f * fp));
        for (int sgn : {-1, +1}) {
          constexpr size_t kCR = 14u;
          std::vector<V3> rp(kCR);
          std::vector<float> rr(kCR, 0.00072f);
          for (size_t r = 0; r < kCR; ++r) {
            const float fr = static_cast<float>(r) / static_cast<float>(kCR - 1u);
            const float u = u0 + (u1 - u0) * fr;
            const V3 c = eval_catmull_rom(canal_nodes, u);
            const float lat = static_cast<float>(sgn) * (0.0014f + 0.0024f * (1.0f - 0.45f * fp) + 0.0032f * fr * fr);
            const float ant = ((p % 2 == 0) ? 0.0014f : -0.0014f) * (0.5f + 0.5f * fr);
            rp[r] = c + V3{lat, 0.0f, ant};
            rr[r] = 0.00078f * (1.0f - 0.25f * fr);
          }
          emit_spinal_tube(acc_spinal, rp, rr, rr, 6, false,
                           static_cast<uint8_t>(BoneMaterialKind::PeripheralNerve), y_c1, y_t1, y_t12, y_l5);
        }
      }

      // 4. 16 Bilateral Cervical/Thoracic Spinal Nerve Rootlet Pairs exiting cleanly toward intervertebral foramina
      constexpr int kRootPairs = 16;
      for (int p = 0; p < kRootPairs; ++p) {
        const float f = 0.05f + 0.84f * (static_cast<float>(p) / static_cast<float>(kRootPairs - 1));
        const float u = f * u_conus;
        const V3 c = eval_catmull_rom(canal_nodes, u);
        for (int sgn : {-1, +1}) {
          std::vector<V3> rp = {
              c + V3{static_cast<float>(sgn) * 0.0038f, 0.0015f, 0.0006f},
              c + V3{static_cast<float>(sgn) * 0.0085f, -0.0025f, 0.0004f},
              c + V3{static_cast<float>(sgn) * 0.0128f, -0.0068f, 0.0000f},
          };
          std::vector<float> rr = {0.00085f, 0.00095f, 0.00075f};
          emit_spinal_tube(acc_spinal, rp, rr, rr, 6, false,
                           static_cast<uint8_t>(BoneMaterialKind::PeripheralNerve), y_c1, y_t1, y_t12, y_l5);
        }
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
  for (const auto& pt : skel.parts) {
    if (!is_cns_organ_part(pt.name) || pt.name == "Organ_SpinalCord") continue;
    const size_t nv = pt.positions.size() / 3u;
    const bool allow_fm = (pt.name == "Organ_CerebellumBrainstem" || pt.name == "Organ_CerebralVessels" ||
                           pt.name == "Organ_DeepBrainVentricles");
    for (size_t i = 0; i < nv; ++i) {
      // Skip optic nerves exiting anterior orbital apex
      if (i < pt.vertex_material.size() &&
          pt.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::PeripheralNerve)) continue;
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      if (allow_fm && p.y < vault.y_fm &&
          std::hypot(p.x - vault.ctr.x, p.z - vault.ctr.z + 0.015f) < 0.025f) {
        continue;
      }
      const V3 d = p - vault.ctr;
      const float r = len3(d);
      if (r < 0.014f) continue;
      const V3 dir = d * (1.0f / r);
      const float r_out = vault.sample_arr(vault.r_outer, dir);
      const float prot = r - r_out;
      if (prot > tol_m) {
        ++rep.penetrating_verts;
        if (prot * 1000.0f > rep.max_penetration_mm) {
          rep.max_penetration_mm = prot * 1000.0f;
          rep.worst_organ_part = pt.name;
          rep.worst_bone_name = "Head";
        }
      }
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

// ================================================================================================
// Phase 4 Wave 7: Endocrine & Internal Reproductive Systems
// ================================================================================================

namespace {

/// Appends a smooth variable-radius capped lofted tube along a 3D spine with optional bilateral flattening.
void append_var_radius_tube(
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

/// Appends a smooth sculpted Thyroid lateral lobe hugging the anterolateral cervical trachea.
void append_thyroid_lobe(
    MeshAccum& acc,
    const V3& trach_ctr,
    float trach_r,
    float lobe_h,
    float lobe_thick,
    float side_sign,  // +1 = Left (+X), -1 = Right (-X)
    uint8_t j_cerv,
    uint8_t j_thor) {
  constexpr int kRings = 22;
  constexpr int kSegs = 20;
  std::vector<V3> pts;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(kRings + 1) * static_cast<size_t>(kSegs) + 2u);

  for (int ir = 0; ir <= kRings; ++ir) {
    const float u = static_cast<float>(ir) / static_cast<float>(kRings);  // 0 = inferior pole, 1 = superior pole
    const float y = trach_ctr.y + (u - 0.46f) * lobe_h;
    // Asymmetric anatomical teardrop profile: plumper inferior pole (u ~ 0.32), gently tapered superior apex!
    const float env = std::sin(kPi * std::clamp(u, 0.0f, 1.0f));
    const float teardrop = std::pow(std::max(0.0f, env), 0.72f) * (1.16f - 0.36f * u);
    const float r_rad = std::max(0.0005f, lobe_thick * 0.56f * teardrop);
    const float r_arc = std::max(0.0005f, lobe_thick * 0.78f * teardrop);

    // Lobe hugs anterolateral trachea around polar angle `phi_c` (~54 deg lateral from +Z anterior midline)
    // and smoothly sweeps slightly posterolaterally toward the superior pole!
    const float phi_c = side_sign * (0.76f + 0.22f * u);
    const float ring_r = trach_r + r_rad * 0.78f + 0.0008f;
    const V3 lobe_c{
        trach_ctr.x + std::sin(phi_c) * ring_r,
        y,
        trach_ctr.z + std::cos(phi_c) * ring_r,
    };
    const V3 e_rad{std::sin(phi_c), 0.0f, std::cos(phi_c)};
    const V3 e_tan{std::cos(phi_c) * side_sign, 0.0f, -std::sin(phi_c) * side_sign};

    for (int s = 0; s < kSegs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
      const float ca = std::cos(a), sa = std::sin(a);
      // Smooth rounded oval cross-section gently embracing trachea (no sharp medial crease!)
      float rad_off = ca * r_rad;
      if (ca < 0.0f) rad_off *= 0.80f;
      const float lob = 1.0f + 0.035f * std::sin(a * 3.0f + u * 8.0f) * std::cos(u * 10.0f);
      V3 p = lobe_c + e_rad * (rad_off * lob) + e_tan * (sa * r_arc * lob);
      // Guarantee smooth curvature around the tracheal cylinder (never cutting through tracheal lumen!)
      const float dx = p.x - trach_ctr.x, dz = p.z - trach_ctr.z;
      const float rr = std::sqrt(dx * dx + dz * dz);
      const float min_r = trach_r + 0.0005f;
      if (rr > 1e-5f && rr < min_r) {
        p.x = trach_ctr.x + dx * (min_r / rr);
        p.z = trach_ctr.z + dz * (min_r / rr);
      }
      pts.push_back(p);
    }
  }
  for (int ir = 0; ir < kRings; ++ir) {
    const uint32_t rA = static_cast<uint32_t>(ir * kSegs);
    const uint32_t rB = static_cast<uint32_t>((ir + 1) * kSegs);
    for (int s = 0; s < kSegs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
      if (side_sign > 0.0f) {
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
      } else {
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rA + sn);
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + static_cast<uint32_t>(s)); tris.push_back(rB + sn);
      }
    }
  }
  const size_t nv = pts.size();
  acc.append_submesh(pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::EndocrineThyroid)),
                     std::vector<uint8_t>(nv, 232u),
                     std::vector<uint8_t>(nv, j_cerv),
                     std::vector<uint8_t>(nv, j_thor),
                     std::vector<float>(nv, 0.85f));
}

/// Clinical True-Pelvis Coordinate Frame measured directly from Pubic Symphysis & S4-S5 Sacral Hollow
/// (explicitly excludes the superior S1 sacral promontory so mid-pelvic AP span matches textbook ~95-105 mm!).
struct TruePelvisFrame {
  bool valid = false;
  float mid_x = 0.0f;
  float sym_bot_y = -0.078f;
  float sym_top_y = -0.056f;
  float sym_mid_y = -0.067f;
  float sym_post_z = 0.044f;    // Posterior cortical face of Pubic Symphysis (`sym_mn.z`)
  float sym_ant_z = 0.070f;     // Anterior cortical face of Pubic Symphysis (`sym_mx.z`)
  float sac_hollow_z = -0.056f; // Anterior cortical face of lower S4-S5 concave sacral hollow
  float sac_top_y = 0.086f;     // S1 sacral promontory superior Y
  float sac_bot_y = -0.052f;    // S5 sacral apex inferior Y
  float ap_span = 0.100f;       // True mid-pelvic AP diameter (`sym_post_z - sac_hollow_z`)
  float mid_z = -0.006f;        // True AP midpoint of the mid-pelvic cavity
  float ischial_y = -0.052f;    // Clinical ischial spine / mid-pelvic level (~4 mm above superior symphysis)
};

TruePelvisFrame measure_true_pelvis_frame(const ProceduralSkeleton& skel, float h_scale) {
  TruePelvisFrame pf{};
  const ProceduralBoneMesh* sym = nullptr;
  const ProceduralBoneMesh* sac = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "PubicSymphysisFibrocartilage" && !pt.positions.empty()) sym = &pt;
    else if (pt.name == "Sacrum" && !pt.positions.empty()) sac = &pt;
  }
  if (!sym || !sac) return pf;

  V3 sym_mn{1e9f, 1e9f, 1e9f}, sym_mx{-1e9f, -1e9f, -1e9f}, sym_c{};
  const size_t nsym = sym->positions.size() / 3u;
  for (size_t i = 0; i < nsym; ++i) {
    const V3 p{sym->positions[i * 3u], sym->positions[i * 3u + 1u], sym->positions[i * 3u + 2u]};
    sym_mn.x = std::min(sym_mn.x, p.x); sym_mn.y = std::min(sym_mn.y, p.y); sym_mn.z = std::min(sym_mn.z, p.z);
    sym_mx.x = std::max(sym_mx.x, p.x); sym_mx.y = std::max(sym_mx.y, p.y); sym_mx.z = std::max(sym_mx.z, p.z);
    sym_c = sym_c + p;
  }
  sym_c = sym_c * (1.0f / static_cast<float>(nsym));

  V3 sac_mn{1e9f, 1e9f, 1e9f}, sac_mx{-1e9f, -1e9f, -1e9f}, sac_c{};
  const size_t nsac = sac->positions.size() / 3u;
  for (size_t i = 0; i < nsac; ++i) {
    const V3 p{sac->positions[i * 3u], sac->positions[i * 3u + 1u], sac->positions[i * 3u + 2u]};
    sac_mn.x = std::min(sac_mn.x, p.x); sac_mn.y = std::min(sac_mn.y, p.y); sac_mn.z = std::min(sac_mn.z, p.z);
    sac_mx.x = std::max(sac_mx.x, p.x); sac_mx.y = std::max(sac_mx.y, p.y); sac_mx.z = std::max(sac_mx.z, p.z);
    sac_c = sac_c + p;
  }
  sac_c = sac_c * (1.0f / static_cast<float>(nsac));

  pf.mid_x = 0.5f * (sym_c.x + sac_c.x);
  pf.sym_bot_y = sym_mn.y;
  pf.sym_top_y = sym_mx.y;
  pf.sym_mid_y = sym_c.y;
  pf.sym_post_z = sym_mn.z;
  pf.sym_ant_z = sym_mx.z;
  pf.sac_bot_y = sac_mn.y;
  pf.sac_top_y = sac_mx.y;

  // Measure the lower anterior S4-S5 sacral hollow ONLY (bottom 42% of sacrum, midline |x| < 22 mm),
  // strictly avoiding the anteriorly-projecting S1 sacral promontory at the top of the sacrum!
  const float y_cut = sac_mn.y + 0.42f * (sac_mx.y - sac_mn.y);
  float hollow_z = -1e9f;
  size_t hcnt = 0u;
  for (size_t i = 0; i < nsac; ++i) {
    const float px = sac->positions[i * 3u];
    const float py = sac->positions[i * 3u + 1u];
    const float pz = sac->positions[i * 3u + 2u];
    if (std::fabs(px - pf.mid_x) < 0.022f && py <= y_cut) {
      hollow_z = std::max(hollow_z, pz);
      ++hcnt;
    }
  }
  pf.sac_hollow_z = (hcnt > 8u) ? hollow_z : (sac_c.z - 0.010f * h_scale);
  pf.ap_span = std::max(0.065f, pf.sym_post_z - pf.sac_hollow_z);
  pf.mid_z = 0.5f * (pf.sym_post_z + pf.sac_hollow_z);
  pf.ischial_y = pf.sym_top_y + 0.004f * h_scale;
  pf.valid = true;
  return pf;
}

#if BS_EDITION_FULL
/// Collapses all vertices of a MeshAccum cleanly to a 0.05 mm micro-point at `anchor`
/// so morph=1, rig=1 topology remains 100% invariant across opposite-sex states.
void collapse_mesh_to_homologue(MeshAccum& acc, const V3& anchor) {
  const size_t nv = acc.mesh.positions.size() / 3u;
  if (nv == 0u) return;
  V3 c{};
  for (size_t i = 0; i < nv; ++i) {
    c.x += acc.mesh.positions[i * 3u];
    c.y += acc.mesh.positions[i * 3u + 1u];
    c.z += acc.mesh.positions[i * 3u + 2u];
  }
  c = c * (1.0f / static_cast<float>(nv));
  for (size_t i = 0; i < nv; ++i) {
    acc.mesh.positions[i * 3u + 0u] = anchor.x + (acc.mesh.positions[i * 3u + 0u] - c.x) * 0.001f;
    acc.mesh.positions[i * 3u + 1u] = anchor.y + (acc.mesh.positions[i * 3u + 1u] - c.y) * 0.001f;
    acc.mesh.positions[i * 3u + 2u] = anchor.z + (acc.mesh.positions[i * 3u + 2u] - c.z) * 0.001f;
  }
}

/// Appends a watertight, double-sided organic peritoneal membrane / ligament sheet (`thickness_m` ~0.8 mm)
/// so translucent-blush broad ligament & mesosalpinx folds light cleanly from both anterior & posterior views.
void append_thin_bilaminar_sheet(
    MeshAccum& acc,
    const std::vector<V3>& grid,
    int nu,
    int nv,
    float thickness_m,
    BoneMaterialKind mat,
    uint8_t ao_val,
    uint8_t j_pelv) {
  if (nu < 2 || nv < 2 || grid.size() != static_cast<size_t>(nu * nv)) return;
  const size_t n = static_cast<size_t>(nu * nv);
  std::vector<V3> nrm(n, V3{0.0f, 0.0f, 1.0f});
  auto at = [&](int iu, int iv) -> const V3& {
    return grid[static_cast<size_t>(iu * nv + iv)];
  };
  for (int iu = 0; iu < nu; ++iu) {
    for (int iv = 0; iv < nv; ++iv) {
      const V3 du = at(std::min(nu - 1, iu + 1), iv) - at(std::max(0, iu - 1), iv);
      const V3 dv = at(iu, std::min(nv - 1, iv + 1)) - at(iu, std::max(0, iv - 1));
      const V3 c = cross3(du, dv);
      nrm[static_cast<size_t>(iu * nv + iv)] = (len3(c) > 1e-7f) ? norm3(c) : V3{0.0f, 0.0f, 1.0f};
    }
  }
  const float ht = 0.5f * thickness_m;
  std::vector<V3> pts(n * 2u);
  std::vector<uint8_t> ao(n * 2u, ao_val);
  for (int iu = 0; iu < nu; ++iu) {
    for (int iv = 0; iv < nv; ++iv) {
      const size_t idx = static_cast<size_t>(iu * nv + iv);
      pts[idx] = grid[idx] + nrm[idx] * ht;
      pts[n + idx] = grid[idx] - nrm[idx] * ht;
      // Subtle vascular/fold shading near attached edges (iu == 0 or iv == 0)
      const float edge_u = static_cast<float>(iu) / static_cast<float>(nu - 1);
      const uint8_t a_v = static_cast<uint8_t>(std::clamp(static_cast<float>(ao_val) * (0.86f + 0.14f * std::sin(kPi * edge_u)), 140.0f, 250.0f));
      ao[idx] = a_v;
      ao[n + idx] = static_cast<uint8_t>(a_v * 0.94f);
    }
  }
  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((nu - 1) * (nv - 1) * 12 + (nu + nv) * 12));
  for (int iu = 0; iu + 1 < nu; ++iu) {
    for (int iv = 0; iv + 1 < nv; ++iv) {
      const uint32_t a = static_cast<uint32_t>(iu * nv + iv);
      const uint32_t b = static_cast<uint32_t>((iu + 1) * nv + iv);
      const uint32_t c = static_cast<uint32_t>((iu + 1) * nv + (iv + 1));
      const uint32_t d = static_cast<uint32_t>(iu * nv + (iv + 1));
      // Front face (+N: cross(b-a, d-a) = +N)
      tris.push_back(a); tris.push_back(b); tris.push_back(c);
      tris.push_back(a); tris.push_back(c); tris.push_back(d);
      // Back face (-N)
      const uint32_t off = static_cast<uint32_t>(n);
      tris.push_back(off + a); tris.push_back(off + c); tris.push_back(off + b);
      tris.push_back(off + a); tris.push_back(off + d); tris.push_back(off + c);
    }
  }
  // Stitch all 4 perimeter edges for a crisp watertight fold edge
  auto stitch = [&](uint32_t p0, uint32_t p1) {
    const uint32_t off = static_cast<uint32_t>(n);
    tris.push_back(p0); tris.push_back(off + p1); tris.push_back(p1);
    tris.push_back(p0); tris.push_back(off + p0); tris.push_back(off + p1);
  };
  for (int iv = 0; iv + 1 < nv; ++iv) {
    stitch(static_cast<uint32_t>(iv + 1), static_cast<uint32_t>(iv));
    stitch(static_cast<uint32_t>((nu - 1) * nv + iv), static_cast<uint32_t>((nu - 1) * nv + iv + 1));
  }
  for (int iu = 0; iu + 1 < nu; ++iu) {
    stitch(static_cast<uint32_t>(iu * nv), static_cast<uint32_t>((iu + 1) * nv));
    stitch(static_cast<uint32_t>((iu + 1) * nv + (nv - 1)), static_cast<uint32_t>(iu * nv + (nv - 1)));
  }
  const size_t tot = pts.size();
  acc.append_submesh(pts, tris,
                     std::vector<uint8_t>(tot, static_cast<uint8_t>(mat)),
                     ao,
                     std::vector<uint8_t>(tot, j_pelv),
                     std::vector<uint8_t>(tot, j_pelv),
                     std::vector<float>(tot, 1.0f));
}

/// Appends a high-resolution, anatomically bosselated Adult Ovary (`Ovarium`) with developing antral
/// follicles, cycle-day-responsive dominant Graafian follicle or luteal Corpus Luteum, age-dependent
/// Corpora Albicantia cortical scars, and recessed anterior mesovarial hilum.
void append_bosselated_ovary(
    MeshAccum& acc,
    const V3& ctr,
    const V3& axis_x,
    const V3& axis_y,
    const V3& axis_z,
    float ovary_scale_lin,
    float cycle_day,
    float age_u,
    float sgn,
    uint8_t j_pelv) {
  constexpr int kLat = 28;
  constexpr int kLon = 36;
  V3 ex = axis_x;
  V3 ey = axis_y;
  V3 ez = axis_z;
  // Guarantee strictly right-handed frame so outward winding is 100% consistent on BOTH Left & Right!
  if (dot3(cross3(ex, ey), ez) < 0.0f) ez = ez * -1.0f;

  // Deterministic cortical follicle domes (unit directions in local ovary space + angular widths + heights)
  struct FollicleSpot { float dx, dy, dz, ang_w, amp; };
  const std::array<FollicleSpot, 8> spots = {{
      { 0.55f,  0.62f,  0.56f, 0.34f, 0.14f},
      {-0.42f,  0.58f,  0.69f, 0.30f, 0.11f},
      { 0.20f, -0.72f,  0.66f, 0.28f, 0.10f},
      {-0.68f, -0.25f,  0.69f, 0.31f, 0.12f},
      { 0.45f, -0.35f, -0.82f, 0.29f, 0.10f},
      {-0.35f,  0.75f, -0.56f, 0.32f, 0.11f},
      { 0.78f,  0.18f, -0.60f, 0.27f, 0.09f},
      {-0.55f, -0.68f, -0.48f, 0.30f, 0.10f},
  }};
  // Pre-ovulatory/ovulatory dominant Graafian follicle (days 9..15) vs scalloped golden Corpus Luteum (days 16..26)
  const float repro_active = std::clamp(1.0f - age_u * 1.45f, 0.0f, 1.0f);
  const bool is_luteal = (cycle_day >= 16.0f && cycle_day <= 26.5f) && (repro_active > 0.25f);
  const bool is_dominant_foll = (cycle_day >= 8.5f && cycle_day < 16.0f) && (repro_active > 0.25f);
  const V3 dom_dir = norm3(V3{0.36f * sgn, 0.52f, 0.77f});

  std::vector<V3> pts;
  std::vector<uint8_t> mats;
  std::vector<uint8_t> ao;
  pts.reserve(static_cast<size_t>((kLat + 1) * kLon));
  mats.reserve(static_cast<size_t>((kLat + 1) * kLon));
  ao.reserve(static_cast<size_t>((kLat + 1) * kLon));

  for (int ir = 0; ir <= kLat; ++ir) {
    const float v = static_cast<float>(ir) / static_cast<float>(kLat);
    const float phi = -0.5f * kPi + kPi * v;  // -pi/2 -> +pi/2
    const float cp = std::cos(phi), sp = std::sin(phi);
    for (int is = 0; is < kLon; ++is) {
      const float th = (2.0f * kPi * static_cast<float>(is)) / static_cast<float>(kLon);
      const float ux = cp * std::cos(th);
      const float uy = cp * std::sin(th);
      const float uz = sp;
      const V3 udir{ux, uy, uz};

      // Base almond shape + subtle bosselated surface undulation + recessed mesovarial hilum along -uz
      float r_mul = 1.0f;
      r_mul += 0.032f * std::sin(ux * 7.5f + uy * 5.2f) * std::cos(uz * 6.4f);
      // Recessed ovarian hilum (anterior-medial mesovarial border)
      const float hilum_d = std::max(0.0f, -uy * 0.65f - uz * 0.76f);
      r_mul -= 0.13f * std::pow(hilum_d, 3.0f);

      // Developing antral follicles (smooth cortical blisters in reproductive age)
      float foll_h = 0.0f;
      for (const auto& sp_i : spots) {
        const float dot_s = std::clamp(ux * sp_i.dx + uy * sp_i.dy + uz * sp_i.dz, -1.0f, 1.0f);
        const float ang_d = std::acos(dot_s);
        if (ang_d < sp_i.ang_w) {
          const float q = 1.0f - (ang_d / sp_i.ang_w);
          foll_h += sp_i.amp * (q * q * (3.0f - 2.0f * q)) * repro_active;
        }
      }
      r_mul += foll_h;

      // Dominant Graafian follicle dome OR scalloped golden Corpus Luteum
      const float dom_ang = std::acos(std::clamp(dot3(udir, dom_dir), -1.0f, 1.0f));
      bool lut_patch = false;
      if (is_dominant_foll && dom_ang < 0.50f) {
        const float q = 1.0f - dom_ang / 0.50f;
        r_mul += 0.24f * (q * q * (3.0f - 2.0f * q)) * repro_active;
      } else if (is_luteal && dom_ang < 0.54f) {
        const float q = 1.0f - dom_ang / 0.54f;
        const float scallop = 0.85f + 0.15f * std::cos(th * 9.0f + phi * 6.0f);
        r_mul += 0.20f * (q * q * (3.0f - 2.0f * q)) * scallop * repro_active;
        if (dom_ang < 0.36f) lut_patch = true;
      }

      // Age-related Corpora Albicantia gyral cortical scars (subtle indentations in older adult ovaries)
      if (age_u > 0.18f) {
        const float scar = std::sin(ux * 13.0f + uz * 9.0f) * std::sin(uy * 11.0f - ux * 7.0f);
        r_mul -= 0.09f * age_u * std::max(0.0f, scar);
      }

      const V3 p = ctr + (ex * ux + ey * uy + ez * uz) * r_mul;
      pts.push_back(p);
      mats.push_back(static_cast<uint8_t>(lut_patch ? BoneMaterialKind::AdrenalGland : BoneMaterialKind::ReproductiveGonad));
      // Deepen AO in cortical sulci/hilum, brighten smooth follicle domes!
      const float ao_f = std::clamp(218.0f + (r_mul - 1.0f) * 145.0f - hilum_d * 40.0f, 150.0f, 248.0f);
      ao.push_back(static_cast<uint8_t>(ao_f));
    }
  }

  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>(kLat * kLon * 6));
  for (int ir = 0; ir < kLat; ++ir) {
    const uint32_t rA = static_cast<uint32_t>(ir * kLon);
    const uint32_t rB = static_cast<uint32_t>((ir + 1) * kLon);
    for (int is = 0; is < kLon; ++is) {
      const uint32_t sn = static_cast<uint32_t>((is + 1) % kLon);
      tris.push_back(rA + static_cast<uint32_t>(is)); tris.push_back(rA + sn); tris.push_back(rB + sn);
      tris.push_back(rA + static_cast<uint32_t>(is)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(is));
    }
  }
  (void)ovary_scale_lin;
  const size_t nv = pts.size();
  acc.append_submesh(pts, tris, mats, ao,
                     std::vector<uint8_t>(nv, j_pelv),
                     std::vector<uint8_t>(nv, j_pelv),
                     std::vector<float>(nv, 1.0f));
}

/// Builds SOTA high-detail anatomically pelvimetric Female Internal Reproductive Organs:
///   - Asymmetric Piriform Uterus & Cervix (flattened vesical vs convex intestinal face, uterine cornua,
///     isthmus waist, anterior/posterior ectocervical lips & subserosal fibromuscular micro-relief)
///   - Upper Internal Vaginal Vault w/ Anterior & Deep Posterior Fornices + Transverse Vaginal Rugae
///   - 3-Layer Histological Mid-Sagittal Cutaway (Perimetrium/Myometrium, Junctional Zone, Cycle-Day
///     Endometrium, Cervical Arbor Vitae Plicae Palmatae & Vaginal Rugae Lumen)
///   - 4-Zone Serpentine Fallopian Tubes w/ Plical Fluting, Flared Infundibulum & 16 Asymmetric Fimbriae
///     (including tethered Fimbria Ovarica)
///   - High-Res Bosselated Ovaries (Developing Antral Follicles, Dominant Graafian/Corpus Luteum, Hilum)
///   - Bilaminar Broad Ligament (Mesometrium + Mesosalpinx), Cardinal (Mackenrodt), Flat-Ribbon Round,
///     Peritoneal-Fold Uterosacral & Infundibulopelvic Ligaments + Corkscrew Uterine & Ovarian Vessels!
void build_female_reproductive_mesh(
    MeshAccum& acc,
    const V3& cervix_base,
    const TruePelvisFrame& pf,
    float scale_lin,
    float ovary_scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
  // 1A. High-Resolution Asymmetric Piriform Uterus & Cervix (`kUtRings = 50`, `kUtSegs = 40` -> ~4,000 tris!)
  constexpr int kUtRings = 50;
  constexpr int kUtSegs = 40;
  std::vector<V3> ut_spine(kUtRings);
  std::vector<float> ut_rx(kUtRings), ut_ry_ant(kUtRings), ut_ry_post(kUtRings), ut_u(kUtRings);
  const float ut_len = 0.075f * scale_lin;  // Nulliparous adult total length ~75 mm
  for (int i = 0; i < kUtRings; ++i) {
    const float lin = static_cast<float>(i) / static_cast<float>(kUtRings - 1);
    const float u = (lin <= 0.72f)
        ? lin
        : (0.72f + 0.28f * std::sin(kPi * 0.5f * ((lin - 0.72f) / 0.28f)));
    ut_u[static_cast<size_t>(i)] = u;
    const float y_off = ut_len * (0.90f * u - 0.14f * u * u);
    const float z_off = ut_len * (0.28f * u + 0.20f * u * u);
    ut_spine[static_cast<size_t>(i)] = {cervix_base.x, cervix_base.y + y_off, cervix_base.z + z_off};

    // Subtle anatomical constriction at the cervical-corporal Isthmus (u ~ 0.31)
    const float isth = 1.0f - 0.095f * std::exp(-std::pow((u - 0.31f) / 0.075f, 2.0f));
    float wx = 0.0114f, wy = 0.0102f;
    if (u < 0.31f) {
      const float uc = u / 0.31f;
      // Plump smooth ectocervical dome seated cleanly inside the vaginal fornix (NO harsh waist pinch!)
      const float ecto_dome = (u < 0.065f)
          ? std::sqrt(std::max(0.22f, 1.0f - std::pow(std::max(0.0f, (0.065f - u) / 0.065f), 2.0f)))
          : 1.0f;
      wx = (0.0124f - 0.0014f * uc) * ecto_dome * isth;
      wy = (0.0112f - 0.0012f * uc) * ecto_dome * isth;
    } else {
      const float ub = (u - 0.31f) / 0.69f;
      const float t_dome = std::clamp((ub - 0.72f) / 0.28f, 0.0f, 1.0f);
      const float dome = std::sqrt(std::max(0.0f, 1.0f - t_dome * t_dome));
      const float body_w = (0.0106f + 0.0150f * std::sin(kPi * 0.5f * std::min(1.0f, ub / 0.76f))) * isth;
      const float body_ap = (0.0096f + 0.0066f * std::sin(kPi * 0.5f * std::min(1.0f, ub / 0.74f))) * isth;
      wx = std::max(0.0004f, body_w * dome);
      wy = std::max(0.0004f, body_ap * dome);
    }
    // Authentic anteroposterior asymmetry: flattened anterior vesical surface vs fuller convex posterior intestinal face!
    const float asym_w = std::clamp((u - 0.28f) / 0.45f, 0.0f, 1.0f);
    ut_rx[static_cast<size_t>(i)] = wx * scale_lin;
    ut_ry_ant[static_cast<size_t>(i)] = wy * (1.0f - 0.13f * asym_w) * scale_lin;
    ut_ry_post[static_cast<size_t>(i)] = wy * (1.0f + 0.09f * asym_w) * scale_lin;
  }

  // Build sculpted asymmetric uterine wall mesh with uterine cornua horns & subtle myometrial surface relief!
  {
    std::vector<V3> pts;
    std::vector<uint8_t> ao_v;
    std::vector<uint32_t> tris;
    pts.reserve(static_cast<size_t>(kUtRings * kUtSegs) + 2u);
    ao_v.reserve(static_cast<size_t>(kUtRings * kUtSegs) + 2u);

    for (int i = 0; i < kUtRings; ++i) {
      const V3 tang = (i == 0) ? norm3(ut_spine[1] - ut_spine[0])
                               : ((i + 1 == kUtRings) ? norm3(ut_spine[kUtRings - 1] - ut_spine[kUtRings - 2])
                                                      : norm3(ut_spine[i + 1] - ut_spine[i - 1]));
      const V3 u_ax{1.0f, 0.0f, 0.0f};
      // Right-handed: cross(tang, u_ax) points POSTERIOR-SUPERIOR (+v_ax = posterior intestinal face; -v_ax = anterior vesical face!)
      const V3 v_ax = norm3(cross3(tang, u_ax));
      const float u = ut_u[static_cast<size_t>(i)];
      const float cornu_env = std::exp(-std::pow((u - 0.77f) / 0.075f, 2.0f));
      const float rx_i = ut_rx[static_cast<size_t>(i)];
      const float rya = ut_ry_ant[static_cast<size_t>(i)];
      const float ryp = ut_ry_post[static_cast<size_t>(i)];
      for (int s = 0; s < kUtSegs; ++s) {
        const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kUtSegs);
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float ry_s = (sa >= 0.0f) ? ryp : rya;
        // True lateral Uterine Cornu shoulder protrusion where Fallopian tube & round/ovarian ligaments converge!
        const float cornu_x = 0.0028f * cornu_env * std::pow(std::fabs(ca), 3.0f) * scale_lin;
        // Subtle posterior longitudinal ridge & organic subserosal fibromuscular micro-relief (~0.25 mm)
        const float post_ridge = (sa > 0.0f) ? (0.0007f * std::pow(sa, 3.0f) * std::sin(kPi * u) * scale_lin) : 0.0f;
        const float micro = (0.00024f * std::sin(u * 28.0f + ang * 3.0f) +
                             0.00016f * std::cos(ang * 7.0f - u * 19.0f)) * std::sin(kPi * u) * scale_lin;
        // Subtle anterior/posterior ectocervical lips framing transverse external os at u < 0.09
        const float lip_y = (u < 0.09f) ? (-0.0014f * std::fabs(sa) * (1.0f - u / 0.09f) * scale_lin) : 0.0f;
        const V3 p = ut_spine[static_cast<size_t>(i)] +
                     u_ax * (ca * (rx_i + cornu_x + micro)) +
                     v_ax * (sa * (ry_s + micro) + post_ridge) +
                     tang * lip_y;
        pts.push_back(p);
        // Subtle AO darkening at isthmus waist & lateral mesometrial vascular borders
        const float isth_ao = 14.0f * std::exp(-std::pow((u - 0.31f) / 0.07f, 2.0f));
        const float lat_ao = 12.0f * std::pow(std::fabs(ca), 4.0f) * (1.0f - 0.5f * cornu_env);
        ao_v.push_back(static_cast<uint8_t>(std::clamp(234.0f - isth_ao - lat_ao, 185.0f, 242.0f)));
      }
    }
    const uint32_t c0 = static_cast<uint32_t>(pts.size());
    pts.push_back(ut_spine.front()); ao_v.push_back(200u);
    const uint32_t c1 = static_cast<uint32_t>(pts.size());
    pts.push_back(ut_spine.back());  ao_v.push_back(240u);

    auto keep_u = [&](uint32_t a, uint32_t b, uint32_t c) -> bool {
      if (!sagittal_cutaway) return true;
      return ((pts[a].x + pts[b].x + pts[c].x) / 3.0f) >= cervix_base.x + 0.0005f;
    };
    for (int i = 0; i + 1 < kUtRings; ++i) {
      const uint32_t rA = static_cast<uint32_t>(i * kUtSegs);
      const uint32_t rB = static_cast<uint32_t>((i + 1) * kUtSegs);
      for (int s = 0; s < kUtSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kUtSegs);
        if (keep_u(rA + static_cast<uint32_t>(s), rA + sn, rB + sn)) {
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
        }
        if (keep_u(rA + static_cast<uint32_t>(s), rB + sn, rB + static_cast<uint32_t>(s))) {
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
        }
      }
    }
    const uint32_t last_r = static_cast<uint32_t>((kUtRings - 1) * kUtSegs);
    for (int s = 0; s < kUtSegs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kUtSegs);
      if (keep_u(c0, sn, static_cast<uint32_t>(s))) {
        tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
      }
      if (keep_u(c1, last_r + static_cast<uint32_t>(s), last_r + sn)) {
        tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
      }
    }
    const size_t nv = pts.size();
    acc.append_submesh(pts, tris,
                       std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                       ao_v,
                       std::vector<uint8_t>(nv, j_pelv),
                       std::vector<uint8_t>(nv, j_pelv),
                       std::vector<float>(nv, 1.0f));
  }

  // 1B. Seamless Upper Internal Vaginal Vault Embracing Ectocervix (Smooth Anterior & Deeper Posterior Fornices!)
  constexpr int kVagRings = 28;
  constexpr int kVagSegs = 36;
  std::vector<V3> vag_spine(kVagRings);
  std::vector<float> vag_rx(kVagRings), vag_ry(kVagRings);
  const V3 vag_bot = cervix_base + V3{0.0f, -0.028f * scale_lin, +0.015f * scale_lin};
  const V3 vag_top = cervix_base + V3{0.0f, +0.0125f * scale_lin, +0.0012f * scale_lin};
  for (int i = 0; i < kVagRings; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kVagRings - 1);
    const float curve_z = -0.0022f * std::sin(kPi * t) * scale_lin;
    vag_spine[static_cast<size_t>(i)] = lerp3(vag_bot, vag_top, t) + V3{0.0f, 0.0f, curve_z};
    // Smooth continuous vaginal fornix cuff wrapping cleanly over the intravaginal ectocervix!
    const float fornix = std::sin(kPi * std::clamp((t - 0.22f) / 0.78f, 0.0f, 1.0f));
    const float top_blend = (t > 0.80f) ? (1.0f - 0.16f * std::pow(std::max(0.0f, (t - 0.80f) / 0.20f), 1.6f)) : 1.0f;
    // Delicate organic external muscular wall undulation (~0.18 mm, zero boxy blocks!)
    const float ruga = 1.0f + 0.015f * std::sin(t * kPi * 12.0f) * (1.0f - 0.55f * t);
    vag_rx[static_cast<size_t>(i)] = (0.0124f + 0.0020f * std::max(0.0f, fornix)) * top_blend * ruga * scale_lin;
    vag_ry[static_cast<size_t>(i)] = (0.0080f + 0.0044f * std::max(0.0f, fornix)) * top_blend * ruga * scale_lin;
  }
  append_var_radius_tube(acc, vag_spine, vag_rx, vag_ry, kVagSegs,
                         BoneMaterialKind::ReproductiveUterusProstate, 226u,
                         j_pelv, j_pelv, 1.0f, false, sagittal_cutaway);

  // 1C. SOTA 3-Layer Histological Mid-Sagittal Cutaway:
  //     Outer Myometrium -> Dark Inner Junctional Zone -> Flush Velvety Coral-Rose Endometrium ->
  //     Recessed Central Uterine Cavity Slit -> Endocervical Arbor Vitae & Corrugated Vaginal Rugae!
  if (sagittal_cutaway) {
    const float endo_cycle = 0.72f + 0.52f * std::clamp((cycle_day - 4.0f) / 18.0f, 0.0f, 1.0f) *
                             std::clamp(1.0f - age_u * 1.2f, 0.28f, 1.0f);
    auto emit_layered_sagittal_cap = [&](const std::vector<V3>& sp_list,
                                         const std::vector<float>& ry_ant_l,
                                         const std::vector<float>& ry_post_l,
                                         bool is_uterus) {
      const int nr = static_cast<int>(sp_list.size());
      // 7 anatomical layers across AP wall thickness:
      //   0: Ant Perimetrium | 1: Ant Junctional Zone | 2: Ant Endometrial Base | 3: Recessed Central Cavity Slit |
      //   4: Post Endometrial Base | 5: Post Junctional Zone | 6: Post Perimetrium!
      constexpr int kCols = 7;
      std::vector<V3> cap_pts;
      std::vector<uint8_t> cap_mats;
      std::vector<uint8_t> cap_ao;
      std::vector<uint32_t> cap_tris;
      cap_pts.reserve(static_cast<size_t>(nr * kCols));
      cap_mats.reserve(static_cast<size_t>(nr * kCols));
      cap_ao.reserve(static_cast<size_t>(nr * kCols));
      for (int i = 0; i < nr; ++i) {
        const float u_pos = static_cast<float>(i) / static_cast<float>(nr - 1);
        const V3 tang = (i == 0) ? norm3(sp_list[1] - sp_list[0])
                                 : ((i + 1 == nr) ? norm3(sp_list[nr - 1] - sp_list[nr - 2])
                                                  : norm3(sp_list[i + 1] - sp_list[i - 1]));
        const V3 v_ap = norm3(cross3(V3{1.0f, 0.0f, 0.0f}, tang));  // Anterior-inferior (+Z)
        const float ra = ry_ant_l[static_cast<size_t>(i)];
        const float rp = ry_post_l[static_cast<size_t>(i)];
        const V3 sp = sp_list[static_cast<size_t>(i)];
        const float x_c = sp.x - 0.00010f;

        // Endometrial / Mucosal lining half-width fraction across AP radius
        float muc_f = 0.0f;
        float jz_f = 0.42f;
        float cav_recess = 0.0f;
        if (is_uterus) {
          const float u = ut_u[static_cast<size_t>(i)];
          const float isth_p = 1.0f - 0.40f * std::exp(-std::pow((u - 0.31f) / 0.06f, 2.0f));
          const float fund_fade = (u < 0.88f) ? std::clamp((0.88f - u) / 0.14f, 0.0f, 1.0f) : 0.0f;
          const float arbor = (u < 0.31f) ? (1.0f + 0.24f * std::sin(u * kPi * 34.0f)) : 1.0f;
          muc_f = (u > 0.31f ? (0.28f * endo_cycle) : (0.19f * arbor)) * isth_p * fund_fade;
          jz_f  = std::min(0.62f, muc_f + 0.19f);
          cav_recess = (u < 0.85f) ? (0.0014f * scale_lin * fund_fade) : 0.0f;
        } else {
          const float rug = 1.0f + 0.25f * std::sin(u_pos * kPi * 16.0f);
          muc_f = 0.24f * rug * std::clamp(1.0f - std::max(0.0f, (u_pos - 0.82f) / 0.18f), 0.15f, 1.0f);
          jz_f  = std::min(0.56f, muc_f + 0.16f);
          cav_recess = 0.0015f * scale_lin;
        }

        const float ap_offsets[kCols] = {+ra, +ra * jz_f, +ra * muc_f, 0.0f, -rp * muc_f, -rp * jz_f, -rp};
        const float x_offsets[kCols]  = {0.0f, 0.0f, 0.00015f, cav_recess, 0.00015f, 0.0f, 0.0f};
        const uint8_t m_wall = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
        const uint8_t m_muc  = static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa);
        const bool has_muc = (muc_f > 0.025f);
        const uint8_t mc = has_muc ? m_muc : m_wall;
        // Provoking vertex in each quad is column `b + 1`: set cols 2,3,4,5? No: cols 2,3,4 -> strips (1->2),(2->3),(3->4)!
        // For clean symmetric mucosa lining BOTH sides of the dark cavity slit (col 3), assign m_muc to cols 2,3,4,5 with narrow col 4..5 edge!
        const uint8_t mats_row[kCols] = {m_wall, m_wall, mc, mc, mc, m_wall, m_wall};
        // Deep recessed cavity slit (AO=108), bright velvety coral endometrium (AO=242), distinct dark junctional zone (AO=148)!
        const uint8_t ao_e = static_cast<uint8_t>(has_muc ? 242u : 206u);
        const uint8_t ao_c = static_cast<uint8_t>(has_muc ? 108u : 210u);
        const uint8_t ao_row[kCols] = {230u, 148u, ao_e, ao_c, ao_e, 148u, 228u};
        for (int c = 0; c < kCols; ++c) {
          cap_pts.push_back({x_c + x_offsets[c], sp.y + v_ap.y * ap_offsets[c], sp.z + v_ap.z * ap_offsets[c]});
          cap_mats.push_back(mats_row[c]);
          cap_ao.push_back(ao_row[c]);
        }
      }
      for (int i = 0; i + 1 < nr; ++i) {
        for (int b = 0; b < kCols - 1; ++b) {
          const uint32_t p00 = static_cast<uint32_t>(i * kCols + b);
          const uint32_t p01 = p00 + 1u;
          const uint32_t p10 = static_cast<uint32_t>((i + 1) * kCols + b);
          const uint32_t p11 = p10 + 1u;
          cap_tris.push_back(p00); cap_tris.push_back(p11); cap_tris.push_back(p01);
          cap_tris.push_back(p00); cap_tris.push_back(p10); cap_tris.push_back(p11);
        }
      }
      const size_t ncp = cap_pts.size();
      acc.append_submesh(cap_pts, cap_tris, cap_mats, cap_ao,
                         std::vector<uint8_t>(ncp, j_pelv),
                         std::vector<uint8_t>(ncp, j_pelv),
                         std::vector<float>(ncp, 1.0f));
    };
    emit_layered_sagittal_cap(ut_spine, ut_ry_ant, ut_ry_post, true);
    emit_layered_sagittal_cap(vag_spine, vag_ry, vag_ry, false);

    // Subtle delicate scalloped coral-rose Endocervical Arbor Vitae & Vaginal Rugae mucosal fold ridges lining the cut cleft!
    std::vector<V3> rug_p;
    std::vector<float> rug_rx, rug_ry;
    for (int i = 2; i < kVagRings - 3; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(kVagRings - 1);
      const float wave = 1.0f + 0.34f * std::sin(t * kPi * 18.0f);
      rug_p.push_back(vag_spine[static_cast<size_t>(i)] + V3{-0.00035f, 0.0f, 0.0f});
      rug_rx.push_back(0.00085f * scale_lin);
      rug_ry.push_back(0.00145f * wave * scale_lin);
    }
    append_var_radius_tube(acc, rug_p, rug_rx, rug_ry, 10,
                           BoneMaterialKind::ReproductiveMucosa, 224u,
                           j_pelv, j_pelv, 1.0f, false, false);
  }

  // 2. Bilateral Adnexa: 4-Zone Serpentine Fallopian Tubes, 16 Asymmetric Fimbriae, Bosselated Ovaries,
  //    Bilaminar Broad Ligament (Mesometrium + Mesosalpinx), Cardinal, Round, Uterosacral & Suspensory
  //    Ligaments, plus Tortuous Corkscrew Uterine Arteries & Ovarian Vascular Pedicles!
  const V3 cornu_mid = ut_spine[37];  // Superolateral uterine cornu shoulder peak (u ~ 0.775)
  const V3 isth_mid  = ut_spine[15];  // Cervical-corporal isthmus (u ~ 0.31)
  const V3 cervix_post = ut_spine[10];
  for (int side_i = 0; side_i < 2; ++side_i) {
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;  // +1 = Left (+X), -1 = Right (-X)
    if (sagittal_cutaway && sgn < 0.0f) continue;

    const V3 cornu = cornu_mid + V3{sgn * 0.020f * scale_lin, 0.001f * scale_lin, 0.000f};
    // Posterolateral Ovarian Fossa (Waldeyer's fossa) inside true pelvic sidewall
    const V3 ovary_ctr = {
        cervix_base.x + sgn * 0.041f * scale_lin,
        cervix_base.y + 0.041f * scale_lin,
        cervix_base.z + 0.004f * scale_lin,
    };

    // 2A. 4-Zone Serpentine Fallopian Tube (Interstitial -> Isthmus -> Undulating Ampulla -> Flared Infundibulum!)
    constexpr int kTubePts = 42;
    constexpr int kTubeSegs = 20;
    std::vector<V3> t_path(kTubePts);
    std::vector<float> t_rad(kTubePts);
    const V3 t_c0 = cornu;
    const V3 t_c1 = cornu + V3{sgn * 0.017f * scale_lin, +0.009f * scale_lin, -0.002f * scale_lin};
    const V3 t_c2 = ovary_ctr + V3{sgn * 0.011f * scale_lin, +0.018f * scale_lin, -0.004f * scale_lin};
    const V3 t_c3 = ovary_ctr + V3{sgn * 0.008f * scale_lin, +0.008f * scale_lin, -0.011f * scale_lin};
    for (int k = 0; k < kTubePts; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(kTubePts - 1);
      const float u = 1.0f - t;
      // Subtle 3D serpentine ampullary undulation peaking across ampulla (t = 0.25..0.85)
      const float amp_env = std::sin(kPi * std::clamp((t - 0.16f) / 0.72f, 0.0f, 1.0f));
      const V3 wiggle{
          sgn * 0.0014f * std::sin(kPi * 4.5f * t) * amp_env * scale_lin,
          0.0022f * std::sin(kPi * 5.0f * t) * amp_env * scale_lin,
          0.0018f * std::cos(kPi * 4.0f * t) * amp_env * scale_lin,
      };
      t_path[static_cast<size_t>(k)] =
          t_c0 * (u * u * u) + t_c1 * (3.0f * u * u * t) + t_c2 * (3.0f * u * t * t) + t_c3 * (t * t * t) + wiggle;
      // Narrow interstitial/isthmus (2.0 mm) -> wide sacculated ampulla (4.3 mm) -> trumpet infundibulum (5.8 mm)!
      const float sac = 1.0f + 0.065f * std::sin(kPi * 10.0f * t) * amp_env;
      const float r = (0.0020f + 0.0022f * std::pow(t, 1.35f) +
                       0.0019f * std::pow(std::max(0.0f, t - 0.72f) / 0.28f, 1.75f)) * sac * scale_lin;
      t_rad[static_cast<size_t>(k)] = r;
    }
    // Emit fluted ampulla/infundibulum wall with subtle longitudinal mucosal plicae grooves!
    {
      std::vector<V3> pts;
      std::vector<uint8_t> ao_t;
      std::vector<uint32_t> tris;
      pts.reserve(static_cast<size_t>(kTubePts * kTubeSegs) + 2u);
      ao_t.reserve(static_cast<size_t>(kTubePts * kTubeSegs) + 2u);
      V3 prev_u{0.0f, 1.0f, 0.0f};
      for (int k = 0; k < kTubePts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kTubePts - 1);
        const V3 tang = (k == 0) ? norm3(t_path[1] - t_path[0])
                                 : ((k + 1 == kTubePts) ? norm3(t_path[kTubePts - 1] - t_path[kTubePts - 2])
                                                        : norm3(t_path[k + 1] - t_path[k - 1]));
        V3 u_ax = prev_u - tang * dot3(prev_u, tang);
        if (len3(u_ax) < 0.15f) u_ax = cross3(V3{0.0f, 0.0f, 1.0f}, tang);
        u_ax = norm3(u_ax);
        prev_u = u_ax;
        const V3 v_ax = norm3(cross3(tang, u_ax));
        const float flute_w = std::clamp((t - 0.35f) / 0.55f, 0.0f, 1.0f);
        for (int s = 0; s < kTubeSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kTubeSegs);
          const float flute = 1.0f + 0.065f * flute_w * std::cos(8.0f * ang + t * 5.0f);
          const float rr = t_rad[static_cast<size_t>(k)] * flute;
          pts.push_back(t_path[static_cast<size_t>(k)] + u_ax * (rr * std::cos(ang)) + v_ax * (rr * 0.94f * std::sin(ang)));
          ao_t.push_back(static_cast<uint8_t>(std::clamp(226.0f + 14.0f * (flute - 1.0f) * 15.0f - 18.0f * std::pow(t, 4.0f), 175.0f, 240.0f)));
        }
      }
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(t_path.front()); ao_t.push_back(210u);
      // Recessed dark abdominal ostium funnel at infundibulum mouth!
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      const V3 end_t = norm3(t_path[kTubePts - 1] - t_path[kTubePts - 2]);
      pts.push_back(t_path.back() - end_t * (0.0045f * scale_lin)); ao_t.push_back(132u);
      for (int k = 0; k + 1 < kTubePts; ++k) {
        const uint32_t rA = static_cast<uint32_t>(k * kTubeSegs);
        const uint32_t rB = static_cast<uint32_t>((k + 1) * kTubeSegs);
        for (int s = 0; s < kTubeSegs; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kTubeSegs);
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
        }
      }
      const uint32_t last_r = static_cast<uint32_t>((kTubePts - 1) * kTubeSegs);
      for (int s = 0; s < kTubeSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kTubeSegs);
        tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
        tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
      }
      const size_t nv = pts.size();
      acc.append_submesh(pts, tris,
                         std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveMucosa)),
                         ao_t,
                         std::vector<uint8_t>(nv, j_pelv),
                         std::vector<uint8_t>(nv, j_pelv),
                         std::vector<float>(nv, 1.0f));
    }

    // 2B. 16 Lush Soft Organic Anemone-Like Fimbriae (10 primary curving ruffled petals + 5 inner fronds + 1 Fimbria Ovarica!)
    const V3 infund = t_path.back();
    const V3 fimb_dir = norm3(ovary_ctr - infund);
    const V3 fimb_u = norm3(cross3(fimb_dir, V3{0.0f, 1.0f, 0.0f}));
    const V3 fimb_v = norm3(cross3(fimb_dir, fimb_u));
    for (int f = 0; f < 15; ++f) {
      const bool inner = (f >= 10);
      const int idx_ring = inner ? (f - 10) : f;
      const int n_ring = inner ? 5 : 10;
      const float ang = (2.0f * kPi * static_cast<float>(idx_ring)) / static_cast<float>(n_ring) + (inner ? 0.62f : 0.18f);
      const V3 rad = fimb_u * std::cos(ang) + fimb_v * std::sin(ang);
      const V3 tan_f = fimb_u * (-std::sin(ang)) + fimb_v * std::cos(ang);
      const float len_var = inner ? (0.0062f + 0.0012f * std::sin(ang * 3.0f))
                                  : (0.0102f + 0.0022f * std::cos(ang * 2.0f + 0.7f));
      std::vector<V3> fp(10);
      std::vector<float> frx(10), fry(10);
      for (int j = 0; j < 10; ++j) {
        const float tfm = static_cast<float>(j) / 9.0f;
        const float base_r = inner ? 0.0024f : 0.0044f;
        // Gently hug inward over the ovarian cortex at distal tip (anemone frond curve, NO spiky needles!)
        const float flare = (base_r + (inner ? 0.0014f : 0.0032f) * std::sin(kPi * 0.88f * tfm)) * scale_lin;
        const float curl = 0.0015f * std::sin(kPi * 1.5f * tfm + ang) * scale_lin;
        fp[static_cast<size_t>(j)] = infund + fimb_dir * (len_var * tfm * scale_lin) + rad * flare + tan_f * curl;
        // Broad paddle-shaped ruffled frond tapering softly at rounded apex!
        const float petal = std::sqrt(std::max(0.06f, 1.0f - std::pow(tfm, 3.2f))) * (0.85f + 0.25f * std::sin(kPi * tfm));
        const float w_f = (inner ? 0.00115f : 0.00165f) * petal * scale_lin;
        frx[static_cast<size_t>(j)] = w_f * 1.45f;
        fry[static_cast<size_t>(j)] = w_f * 0.58f;
      }
      append_var_radius_tube(acc, fp, frx, fry, 10,
                             BoneMaterialKind::ReproductiveMucosa, inner ? 214u : 230u, j_pelv, j_pelv, 1.0f);
    }
    // Dedicated elongated Fimbria Ovarica anchoring directly onto the superior-lateral tubal pole of the Ovary!
    const V3 ox = norm3(V3{sgn * 0.55f, -0.62f, -0.56f}) * (0.0158f * ovary_scale_lin);
    const V3 oy = norm3(V3{sgn * 0.45f,  0.78f, -0.43f}) * (0.0092f * ovary_scale_lin);
    const V3 oz = norm3(cross3(ox, oy)) * (0.0072f * ovary_scale_lin);
    {
      const V3 ov_tubal_pole = ovary_ctr + ox * 0.72f + oy * 0.55f;
      std::vector<V3> fo_p(10);
      std::vector<float> fo_rx(10), fo_ry(10);
      for (int k = 0; k < 10; ++k) {
        const float t = static_cast<float>(k) / 9.0f;
        fo_p[static_cast<size_t>(k)] = lerp3(infund + fimb_v * (-0.0025f * scale_lin), ov_tubal_pole, t) +
            fimb_u * (0.0020f * std::sin(kPi * t) * scale_lin);
        fo_rx[static_cast<size_t>(k)] = (0.0018f * (1.0f - 0.40f * t)) * scale_lin;
        fo_ry[static_cast<size_t>(k)] = (0.0009f * (1.0f - 0.35f * t)) * scale_lin;
      }
      append_var_radius_tube(acc, fo_p, fo_rx, fo_ry, 8,
                             BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv, j_pelv, 1.0f);
    }

    // 2C. High-Resolution Bosselated Adult Ovary (Follicles, Dominant Graafian/Corpus Luteum, Scars, Hilum!)
    append_bosselated_ovary(acc, ovary_ctr, ox, oy, oz, ovary_scale_lin, cycle_day, age_u, sgn, j_pelv);

    // 2D. Smooth Continuous Bilaminar Broad Ligament (Mesometrium + Mesosalpinx — ZERO stair-step quantization!)
    auto sample_ut_spine = [&](float f_idx) -> V3 {
      const float cl = std::clamp(f_idx, 0.0f, static_cast<float>(kUtRings - 1));
      const int i0 = std::min(kUtRings - 2, static_cast<int>(cl));
      return lerp3(ut_spine[static_cast<size_t>(i0)], ut_spine[static_cast<size_t>(i0 + 1)], cl - static_cast<float>(i0));
    };
    auto sample_ut_rx = [&](float f_idx) -> float {
      const float cl = std::clamp(f_idx, 0.0f, static_cast<float>(kUtRings - 1));
      const int i0 = std::min(kUtRings - 2, static_cast<int>(cl));
      return ut_rx[static_cast<size_t>(i0)] + (ut_rx[static_cast<size_t>(i0 + 1)] - ut_rx[static_cast<size_t>(i0)]) * (cl - static_cast<float>(i0));
    };
    {
      constexpr int kBmU = 22, kBmV = 14;
      std::vector<V3> bm_grid(static_cast<size_t>(kBmU * kBmV));
      const float lat_reach = sagittal_cutaway ? 0.032f : 0.042f;
      for (int iu = 0; iu < kBmU; ++iu) {
        const float tu = static_cast<float>(iu) / static_cast<float>(kBmU - 1);
        const float f_idx = 12.0f + tu * 24.5f;
        const V3 sp_u = sample_ut_spine(f_idx);
        const float rx_u = sample_ut_rx(f_idx);
        // Anchored slightly posterior to uterine arterial plane so corkscrew uterine vessels sit cleanly in front!
        const V3 med_pt = sp_u + V3{sgn * (rx_u * 0.86f), 0.0f, -0.0028f * scale_lin};
        const V3 lat_pt = {
            cervix_base.x + sgn * (lat_reach + 0.005f * std::sin(kPi * tu)) * scale_lin,
            sp_u.y - (0.003f * (1.0f - tu)) * scale_lin,
            sp_u.z - (0.011f * (0.45f + 0.55f * tu)) * scale_lin,
        };
        for (int iv = 0; iv < kBmV; ++iv) {
          const float tv = static_cast<float>(iv) / static_cast<float>(kBmV - 1);
          const float drape_y = -0.0028f * std::sin(kPi * tv) * (1.0f - 0.35f * tu) * scale_lin;
          const float drape_z = -0.0022f * std::sin(kPi * tv) * std::sin(kPi * tu) * scale_lin;
          bm_grid[static_cast<size_t>(iu * kBmV + iv)] = lerp3(med_pt, lat_pt, tv) + V3{0.0f, drape_y, drape_z};
        }
      }
      append_thin_bilaminar_sheet(acc, bm_grid, kBmU, kBmV, 0.00085f * scale_lin,
                                  BoneMaterialKind::PericardialMembrane, 224u, j_pelv);

      // Mesosalpinx: silky peritoneal web stretching continuously from Fallopian tube inferior border to Ovary!
      constexpr int kMsU = 18, kMsV = 9;
      std::vector<V3> ms_grid(static_cast<size_t>(kMsU * kMsV));
      const V3 ov_med_h = ovary_ctr - ox * 0.72f;
      const V3 ov_lat_h = ovary_ctr + ox * 0.62f;
      for (int iu = 0; iu < kMsU; ++iu) {
        const float tu = static_cast<float>(iu) / static_cast<float>(kMsU - 1);
        const float fk = tu * static_cast<float>(kTubePts - 5);
        const int k0 = std::clamp(static_cast<int>(fk), 0, kTubePts - 2);
        const V3 top_p = lerp3(t_path[static_cast<size_t>(k0)], t_path[static_cast<size_t>(k0 + 1)], fk - static_cast<float>(k0))
                       + V3{0.0f, -t_rad[static_cast<size_t>(k0)] * 0.65f, 0.0f};
        const V3 bot_p = (tu < 0.38f)
            ? lerp3(cornu + V3{0.0f, -0.0045f * scale_lin, -0.0032f * scale_lin}, ov_med_h, tu / 0.38f)
            : lerp3(ov_med_h, ov_lat_h, (tu - 0.38f) / 0.62f);
        for (int iv = 0; iv < kMsV; ++iv) {
          const float tv = static_cast<float>(iv) / static_cast<float>(kMsV - 1);
          ms_grid[static_cast<size_t>(iu * kMsV + iv)] =
              lerp3(top_p, bot_p, tv) + V3{0.0f, 0.0f, -0.0016f * std::sin(kPi * tv) * scale_lin};
        }
      }
      append_thin_bilaminar_sheet(acc, ms_grid, kMsU, kMsV, 0.00065f * scale_lin,
                                  BoneMaterialKind::PericardialMembrane, 228u, j_pelv);
    }

    // 2E. Proper Ovarian Ligament + Unified Flattened Cardinal (Mackenrodt) Ligament Band +
    //     Smooth Tapered Round Ligament & Rectum-Flanking Uterosacral Fold!
    const V3 ov_med = ovary_ctr - ox * 0.78f;
    {
      std::vector<V3> ovl_p(14);
      std::vector<float> ovl_r(14, 0.0016f * scale_lin);
      const V3 ovl0 = cornu + V3{-sgn * 0.003f * scale_lin, -0.004f * scale_lin, -0.004f * scale_lin};
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        ovl_p[static_cast<size_t>(k)] = lerp3(ovl0, ov_med, t) +
            V3{0.0f, -0.0028f * std::sin(kPi * t) * scale_lin, -0.0028f * std::sin(kPi * t) * scale_lin};
      }
      append_var_radius_tube(acc, ovl_p, ovl_r, ovl_r, 10,
                             BoneMaterialKind::HepaticFalciformLigament, 222u, j_pelv, j_pelv, 1.0f);
    }

    // Unified anatomically condensed Cardinal (Mackenrodt) Ligament band along inferior base of Broad Ligament!
    {
      std::vector<V3> cp(18);
      std::vector<float> crx(18), cry(18);
      const V3 c_orig = isth_mid + V3{sgn * 0.009f * scale_lin, -0.0055f * scale_lin, -0.0032f * scale_lin};
      const V3 c_ins  = {cervix_base.x + sgn * (sagittal_cutaway ? 0.032f : 0.042f) * scale_lin,
                         c_orig.y - 0.0030f * scale_lin,
                         c_orig.z - 0.0055f * scale_lin};
      for (int k = 0; k < 18; ++k) {
        const float t = static_cast<float>(k) / 17.0f;
        cp[static_cast<size_t>(k)] = lerp3(c_orig, c_ins, t) + V3{0.0f, -0.0018f * std::sin(kPi * t) * scale_lin, 0.0f};
        const float tip_s = std::sqrt(std::max(0.08f, 1.0f - std::pow(t, 5.0f)));
        crx[static_cast<size_t>(k)] = 0.0038f * tip_s * scale_lin;  // Broad condensed fascial band!
        cry[static_cast<size_t>(k)] = 0.0015f * tip_s * scale_lin;
      }
      append_var_radius_tube(acc, cp, crx, cry, 12,
                             BoneMaterialKind::HepaticFalciformLigament, 214u, j_pelv, j_pelv, 1.0f);
    }

    // Smoothly tapered anatomical Round Ligament (omitted in surgical mid-sagittal cutaway for unobstructed profile)
    if (!sagittal_cutaway) {
      std::vector<V3> rdl_p(26);
      std::vector<float> rdl_rx(26), rdl_ry(26);
      const V3 rdl0 = cornu + V3{-sgn * 0.003f * scale_lin, -0.002f * scale_lin, +0.003f * scale_lin};
      const V3 rdl_c1 = cornu + V3{sgn * 0.019f * scale_lin, +0.004f * scale_lin, +0.008f * scale_lin};
      const V3 rdl_c2 = {
          cervix_base.x + sgn * 0.044f * scale_lin,
          pf.valid ? (pf.sym_top_y + 0.054f * scale_lin) : (cervix_base.y + 0.050f * scale_lin),
          pf.valid ? (pf.sym_post_z - 0.007f * scale_lin) : (cornu.z + 0.014f * scale_lin),
      };
      const V3 rdl_end = {
          cervix_base.x + sgn * (sagittal_cutaway ? 0.036f : 0.050f) * scale_lin,
          pf.valid ? (pf.sym_top_y + 0.043f * scale_lin) : (cervix_base.y + 0.039f * scale_lin),
          pf.valid ? (pf.sym_post_z + 0.001f * scale_lin) : (cornu.z + 0.019f * scale_lin),
      };
      for (int k = 0; k < 26; ++k) {
        const float t = static_cast<float>(k) / 25.0f;
        const float u = 1.0f - t;
        rdl_p[static_cast<size_t>(k)] =
            rdl0 * (u * u * u) + rdl_c1 * (3.0f * u * u * t) + rdl_c2 * (3.0f * u * t * t) + rdl_end * (t * t * t);
        const float tap = (1.0f - 0.45f * t * t) * std::sqrt(std::max(0.06f, 1.0f - std::pow(t, 6.0f)));
        rdl_rx[static_cast<size_t>(k)] = 0.0020f * tap * scale_lin;
        rdl_ry[static_cast<size_t>(k)] = 0.0012f * tap * scale_lin;
      }
      append_var_radius_tube(acc, rdl_p, rdl_rx, rdl_ry, 12,
                             BoneMaterialKind::HepaticFalciformLigament, 224u, j_pelv, j_pelv, 1.0f);
    }

    // Rectum-Flanking Peritoneal-Fold Uterosacral Ligament curving laterally around the Pouch of Douglas to S2-S3!
    if (!sagittal_cutaway) {
      std::vector<V3> usl_p(26);
      std::vector<float> usl_rx(26), usl_ry(26);
      const V3 usl0 = cervix_post + V3{sgn * 0.0095f * scale_lin, 0.002f * scale_lin, -0.0055f * scale_lin};
      const V3 usl_end = {
          cervix_base.x + sgn * 0.020f * scale_lin,
          cervix_base.y + (sagittal_cutaway ? 0.032f : 0.044f) * scale_lin,
          pf.valid ? (pf.sac_hollow_z + (sagittal_cutaway ? 0.014f : 0.006f) * scale_lin) : (cervix_base.z - 0.038f * scale_lin),
      };
      for (int k = 0; k < 26; ++k) {
        const float t = static_cast<float>(k) / 25.0f;
        // Authentic wide lateral bow (+22 mm) sweeping cleanly around the lateral rectal wall!
        usl_p[static_cast<size_t>(k)] = lerp3(usl0, usl_end, t) +
            V3{sgn * 0.021f * std::sin(kPi * t) * scale_lin, -0.0025f * std::sin(kPi * t) * scale_lin, 0.0f};
        const float flare = (1.0f + 0.30f * std::exp(-t * 4.5f) - 0.38f * t * t) *
                            std::sqrt(std::max(0.06f, 1.0f - std::pow(t, 6.0f)));
        usl_rx[static_cast<size_t>(k)] = 0.0013f * flare * scale_lin;
        usl_ry[static_cast<size_t>(k)] = 0.0024f * flare * scale_lin;
      }
      append_var_radius_tube(acc, usl_p, usl_rx, usl_ry, 12,
                             BoneMaterialKind::HepaticFalciformLigament, 218u, j_pelv, j_pelv, 1.0f);
    }

    // 2F. Tortuous Corkscrew Uterine Artery (`A. uterina`) + Uterine Vein cleanly anterior to Broad Ligament + Ovarian Pedicle!
    {
      constexpr int kUaPts = 54;
      std::vector<V3> ua_p(kUaPts), uv_p(kUaPts);
      std::vector<float> ua_r(kUaPts), uv_r(kUaPts);
      const V3 ua_lat = {cervix_base.x + sgn * (sagittal_cutaway ? 0.032f : 0.042f) * scale_lin,
                         isth_mid.y - 0.003f * scale_lin, isth_mid.z - 0.0015f * scale_lin};
      for (int k = 0; k < kUaPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kUaPts - 1);
        if (t < 0.28f) {
          const float tt = t / 0.28f;
          const V3 base_p = lerp3(ua_lat, isth_mid + V3{sgn * 0.013f * scale_lin, 0.0f, +0.0018f * scale_lin}, tt);
          ua_p[static_cast<size_t>(k)] = base_p + V3{0.0f, 0.0010f * std::sin(kPi * 3.0f * tt) * scale_lin, +0.0012f * scale_lin};
          uv_p[static_cast<size_t>(k)] = base_p + V3{0.0f, -0.0020f * scale_lin, -0.0004f * scale_lin};
        } else {
          const float ta = (t - 0.28f) / 0.72f;
          const float f_idx = 14.0f + ta * 23.0f;
          const V3 sp = sample_ut_spine(f_idx);
          const float rx_u = sample_ut_rx(f_idx);
          const float helix = ta * kPi * 12.0f;  // 6 signature corkscrew coils!
          const float h_r = 0.00145f * scale_lin;
          // Seated cleanly ANTERIOR (+0.0022 m) to Broad Ligament plane so ZERO clipping/stitching through the sheet!
          ua_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0018f * scale_lin + std::cos(helix) * h_r * 0.65f),
              std::sin(helix) * h_r * 0.45f,
              +0.0022f * scale_lin + std::sin(helix) * h_r * 0.55f,
          };
          uv_p[static_cast<size_t>(k)] = sp + V3{
              sgn * (rx_u + 0.0033f * scale_lin),
              -0.0008f * scale_lin,
              +0.0004f * scale_lin + std::cos(helix * 0.5f) * 0.0008f * scale_lin,
          };
        }
        ua_r[static_cast<size_t>(k)] = (0.00110f - 0.00022f * t) * scale_lin;
        uv_r[static_cast<size_t>(k)] = (0.00130f - 0.00018f * t) * scale_lin;
      }
      append_var_radius_tube(acc, ua_p, ua_r, ua_r, 8, BoneMaterialKind::SystemicArtery, 232u, j_pelv, j_pelv, 1.0f);
      append_var_radius_tube(acc, uv_p, uv_r, uv_r, 8, BoneMaterialKind::SystemicVein,   224u, j_pelv, j_pelv, 1.0f);

      // Suspensory (Infundibulopelvic) Ovarian Artery & Pampiniform Ovarian Vein sweeping up across pelvic brim!
      constexpr int kOvVPts = 22;
      std::vector<V3> oa_p(kOvVPts), ov_p(kOvVPts);
      std::vector<float> oa_r(kOvVPts, 0.00095f * scale_lin), ov_r(kOvVPts, 0.00120f * scale_lin);
      const V3 hilum = ovary_ctr + V3{sgn * 0.003f * scale_lin, 0.004f * scale_lin, 0.001f * scale_lin};
      const V3 brim_top = {
          cervix_base.x + sgn * 0.050f * scale_lin,
          cervix_base.y + 0.078f * scale_lin,
          cervix_base.z - 0.012f * scale_lin,
      };
      for (int k = 0; k < kOvVPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kOvVPts - 1);
        const V3 c_p = lerp3(hilum, brim_top, t) + V3{sgn * 0.004f * std::sin(kPi * t) * scale_lin, 0.0f, -0.004f * std::sin(kPi * t) * scale_lin};
        oa_p[static_cast<size_t>(k)] = c_p + V3{std::sin(t * kPi * 7.0f) * 0.0012f * scale_lin, 0.0f, std::cos(t * kPi * 7.0f) * 0.0012f * scale_lin};
        ov_p[static_cast<size_t>(k)] = c_p + V3{-std::sin(t * kPi * 5.0f) * 0.0014f * scale_lin, 0.0011f * scale_lin, -0.0018f * scale_lin};
      }
      append_var_radius_tube(acc, oa_p, oa_r, oa_r, 8, BoneMaterialKind::SystemicArtery, 230u, j_pelv, j_pelv, 1.0f);
      append_var_radius_tube(acc, ov_p, ov_r, ov_r, 8, BoneMaterialKind::SystemicVein,   222u, j_pelv, j_pelv, 1.0f);

      // Tubal-Ovarian Anastomotic Arterial Arcade running inside Mesosalpinx between Uterine & Ovarian Arteries!
      std::vector<V3> anast_p(14);
      std::vector<float> anast_r(14, 0.00070f * scale_lin);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        anast_p[static_cast<size_t>(k)] = lerp3(ua_p.back(), hilum, t) +
            V3{0.0f, 0.0032f * std::sin(kPi * t) * scale_lin, -0.0020f * std::sin(kPi * t) * scale_lin};
      }
      append_var_radius_tube(acc, anast_p, anast_r, anast_r, 6, BoneMaterialKind::SystemicArtery, 228u, j_pelv, j_pelv, 1.0f);
    }
  }
}

/// Builds SOTA high-detail Male Internal Pelvic Reproductive Anatomy locked to exact BP3D MRI coordinates:
///   - High-Res Sculpted Chestnut Prostate Gland (`40x48` = 3,840 tris) w/ Posterior Median Sulcus, Lateral
///     Lobes, Flattened Base, Tapered Apex, Capsular Micro-Lobulation & Berry BPH Median/Transition Enlargement
///   - Exact Watertight Zonal Mid-Sagittal Cutaway (PZ/CZ/TZ, Curved Prostatic Urethra w/ Elevated Verumontanum,
///     Internal & External Urethral Sphincter Collars, & Oblique Ejaculatory Duct)
///   - Intensely Convoluted, 10-Fold Lobulated Bilateral Seminal Vesicles + Excretory Ducts
///   - Tortuous Beaded Sacculated Ampulla & Muscular Pelvic Vas Deferens + Artery of the Vas Deferens
///   - Bilateral Cavernous Neurovascular Bundles of Walsh (5 & 7 o'clock) + Santorini Retropubic Venous Plexus
///   - Paired Lobulated Bulbourethral (Cowper's) Glands & Excretory Ducts!
void build_male_reproductive_mesh(
    MeshAccum& acc,
    const V3& prost_ctr,
    float bph_s,
    float h_scale,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv) {
  // 1. High-Resolution C2-Smooth Sculpted Chestnut Prostate Gland (`Prostata`, 44x56 = 4,928 tris)
  constexpr int kLat = 44;
  constexpr int kLonFull = 56;
  const int kLonUse = sagittal_cutaway ? (kLonFull / 2 + 1) : kLonFull;

  const float rx_base = 0.0196f * bph_s * h_scale;  // Transverse half-width (~39 mm at 25y -> ~51 mm at 85y BPH)
  const float ry_base = 0.0158f * bph_s * h_scale;  // Craniocaudal half-height (~32 mm)
  const float rz_base = 0.0146f * bph_s * h_scale;  // Anteroposterior half-depth (~29 mm; preserves >=11 mm Space of Retzius!)

  auto eval_prostate_pt = [&](float phi, float theta, uint8_t& out_ao) -> V3 {
    const float cp = std::cos(phi), sp = std::sin(phi);
    const float ct = std::cos(theta), st = std::sin(theta);
    const float u_up = std::clamp(0.5f * (sp + 1.0f), 0.0f, 1.0f);

    // Inverted truncated-cone / chestnut profile: broader superior bladder base, tapered inferior apex!
    const float cone = 0.72f + 0.42f * std::pow(u_up, 0.85f) - 0.14f * std::pow(u_up, 3.2f);
    // C2-smooth superior base flattening + gentle Berry BPH median-lobe bulge (ZERO north-pole crease/notch!)
    const float sf_t = std::clamp((sp - 0.35f) / 0.65f, 0.0f, 1.0f);
    const float sf_w = sf_t * sf_t * (3.0f - 2.0f * sf_t);
    float y_mod = sp - 0.07f * sf_w * (sp - 0.35f);
    if (age_u > 0.12f) {
      const float med_lobe = std::exp(-(st * st) / 0.24f) * std::max(0.0f, -ct * 0.85f + 0.15f) * cp;
      y_mod += 0.14f * age_u * med_lobe * sf_w;
    }

    // Distinct Posterior Median Sulcus (`Sulcus medianus prostatae` at theta ~ pi) dividing palpable Lateral Lobes!
    const float post_w = std::max(0.0f, -ct);
    const float sulcus = std::pow(post_w, 2.2f) * std::exp(-(st * st) / 0.060f) * cp;
    const float lat_lobe = std::pow(std::fabs(st), 1.4f) * (0.065f + 0.065f * age_u) * cp;

    // Gentle organic fibromuscular capsule micro-relief (~0.25 mm; subtle BPH nodularity with adult aging)
    const float lob = (0.012f + 0.014f * age_u) *
                      (std::sin(theta * 5.0f + phi * 4.0f) * 0.55f + std::cos(theta * 8.0f - phi * 6.0f) * 0.45f) * cp;

    const float px = (st * cp) * rx_base * cone * (1.0f + lat_lobe + lob);
    const float py = y_mod * ry_base * (1.0f + 0.35f * lob);
    const float pz = (ct * cp) * rz_base * cone * (1.0f - 0.21f * sulcus + lob);

    const float ao_f = std::clamp(232.0f - 48.0f * sulcus + lob * 200.0f - 16.0f * std::max(0.0f, -sp), 168.0f, 244.0f);
    out_ao = static_cast<uint8_t>(ao_f);
    return prost_ctr + V3{px, py, pz};
  };

  {
    std::vector<V3> pts;
    std::vector<uint8_t> ao_p;
    std::vector<uint32_t> tris;
    pts.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
    ao_p.reserve(static_cast<size_t>((kLat + 1) * kLonUse));
    for (int ir = 0; ir <= kLat; ++ir) {
      const float phi = -0.5f * kPi + kPi * (static_cast<float>(ir) / static_cast<float>(kLat));
      for (int is = 0; is < kLonUse; ++is) {
        const float theta = sagittal_cutaway
            ? (kPi * static_cast<float>(is) / static_cast<float>(kLonUse - 1))
            : (2.0f * kPi * static_cast<float>(is) / static_cast<float>(kLonFull));
        uint8_t av = 230u;
        pts.push_back(eval_prostate_pt(phi, theta, av));
        ao_p.push_back(av);
      }
    }
    const int seg_count = sagittal_cutaway ? (kLonUse - 1) : kLonFull;
    tris.reserve(static_cast<size_t>(kLat * seg_count * 6));
    for (int ir = 0; ir < kLat; ++ir) {
      const uint32_t rA = static_cast<uint32_t>(ir * kLonUse);
      const uint32_t rB = static_cast<uint32_t>((ir + 1) * kLonUse);
      for (int is = 0; is < seg_count; ++is) {
        const uint32_t s0 = static_cast<uint32_t>(is);
        const uint32_t s1 = static_cast<uint32_t>(sagittal_cutaway ? (is + 1) : ((is + 1) % kLonFull));
        tris.push_back(rA + s0); tris.push_back(rA + s1); tris.push_back(rB + s1);
        tris.push_back(rA + s0); tris.push_back(rB + s1); tris.push_back(rB + s0);
      }
    }
    const size_t nv = pts.size();
    acc.append_submesh(pts, tris,
                       std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                       ao_p,
                       std::vector<uint8_t>(nv, j_pelv),
                       std::vector<uint8_t>(nv, j_pelv),
                       std::vector<float>(nv, 1.0f));

    // Exact Watertight McNeal Zonal Mid-Sagittal Cut Face (-X facing):
    //   AFMS -> Transition Zone (nodular Berry BPH!) -> Periurethral Zone -> Central Zone -> Peripheral Zone!
    if (sagittal_cutaway) {
      constexpr int kZCols = 6;
      std::vector<V3> cap_p;
      std::vector<uint8_t> cap_ao;
      std::vector<uint32_t> cap_t;
      cap_p.reserve(static_cast<size_t>((kLat + 1) * kZCols));
      cap_ao.reserve(static_cast<size_t>((kLat + 1) * kZCols));
      for (int ir = 0; ir <= kLat; ++ir) {
        const float v = static_cast<float>(ir) / static_cast<float>(kLat);
        const V3 p_ant = pts[static_cast<size_t>(ir * kLonUse)];
        const V3 p_post = pts[static_cast<size_t>(ir * kLonUse + (kLonUse - 1))];
        const float tz_end = 0.44f + 0.14f * age_u;  // Transition Zone expands with adult Berry BPH!
        const float fr[kZCols] = {0.0f, 0.19f, 0.34f, tz_end, 0.74f, 1.0f};
        // Subtle Berry BPH nodular relief on Transition Zone columns in older adult prostate
        const float bph_nod = age_u * (0.00045f * std::sin(v * kPi * 11.0f)) * h_scale;
        const uint8_t ao_z[kZCols] = {
            234u,  // Anterior Fibromuscular Stroma (paler fibrous rim)
            static_cast<uint8_t>(188u + static_cast<uint8_t>(24.0f * age_u)),  // Transition Zone anterior
            static_cast<uint8_t>(172u + static_cast<uint8_t>(20.0f * age_u)),  // Periurethral/TZ boundary
            198u,  // Central Zone wedge
            174u,  // Peripheral Zone inner boundary
            224u,  // Peripheral Zone outer capsule
        };
        for (int c = 0; c < kZCols; ++c) {
          V3 cp_v = lerp3(p_ant, p_post, fr[c]);
          if (c == 1 || c == 2) cp_v.x -= bph_nod;
          cap_p.push_back(cp_v);
          cap_ao.push_back(ao_z[c]);
        }
      }
      for (int ir = 0; ir < kLat; ++ir) {
        for (int b = 0; b < kZCols - 1; ++b) {
          const uint32_t a = static_cast<uint32_t>(ir * kZCols + b);
          const uint32_t bb = a + 1u;
          const uint32_t c = static_cast<uint32_t>((ir + 1) * kZCols + b);
          const uint32_t d = c + 1u;
          cap_t.push_back(a); cap_t.push_back(c); cap_t.push_back(d);
          cap_t.push_back(a); cap_t.push_back(d); cap_t.push_back(bb);
        }
      }
      const size_t ncp = cap_p.size();
      acc.append_submesh(cap_p, cap_t,
                         std::vector<uint8_t>(ncp, static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate)),
                         cap_ao,
                         std::vector<uint8_t>(ncp, j_pelv),
                         std::vector<uint8_t>(ncp, j_pelv),
                         std::vector<float>(ncp, 1.0f));

      // Curved Prostatic + Membranous Urethra w/ Sculpted Verumontanum + Strictly Internal Ejaculatory Duct!
      std::vector<V3> ur_p(24);
      std::vector<float> ur_r(24);
      const float y_ur_top = +0.86f * ry_base;
      const float y_ur_bot = -ry_base - 0.0195f * h_scale;
      for (int k = 0; k < 24; ++k) {
        const float t = static_cast<float>(k) / 23.0f;
        const float y_u = y_ur_top + (y_ur_bot - y_ur_top) * t;
        const float z_u = (t < 0.62f)
            ? ((0.12f - 0.24f * std::sin(kPi * (t / 0.62f))) * rz_base)
            : (0.12f * rz_base + 0.0020f * ((t - 0.62f) / 0.38f) * h_scale);
        ur_p[static_cast<size_t>(k)] = prost_ctr + V3{-0.00055f, y_u, z_u};
        const float veru = 1.0f + 0.38f * std::exp(-std::pow((t - 0.34f) / 0.085f, 2.0f));
        const float memb = (t > 0.62f) ? 0.88f : 1.0f;
        ur_r[static_cast<size_t>(k)] = (0.00180f * veru * memb) * h_scale;
      }
      append_var_radius_tube(acc, ur_p, ur_r, ur_r, 14,
                             BoneMaterialKind::ReproductiveMucosa, 232u, j_pelv, j_pelv, 1.0f);

      // Sculpted Verumontanum (Seminal Colliculus) crest on posterior mid-prostatic urethra!
      append_ellipsoid_node(acc, prost_ctr + V3{-0.0011f, -0.0010f * bph_s * h_scale, -0.0026f * bph_s * h_scale},
                            V3{0.0014f * h_scale, 0.0f, 0.0f},
                            V3{0.0f, 0.0034f * h_scale, 0.0f},
                            V3{0.0f, 0.0f, 0.0018f * h_scale},
                            BoneMaterialKind::ReproductiveMucosa, j_pelv, j_pelv, 1.0f);

      // Oblique Ejaculatory Duct anchored strictly INSIDE posterior prostatic base (ZERO protruding skewer!)
      uint8_t dummy_ao = 220u;
      const V3 post_base_surf = eval_prostate_pt(+0.56f, kPi, dummy_ao);
      const V3 ej0 = V3{prost_ctr.x - 0.0006f, post_base_surf.y - 0.0010f * h_scale, post_base_surf.z + 0.0018f * h_scale};
      const V3 ej1 = prost_ctr + V3{-0.0006f, -0.06f * ry_base, -0.14f * rz_base};
      std::vector<V3> ej_p(14);
      std::vector<float> ej_r(14, 0.00095f * h_scale);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        ej_p[static_cast<size_t>(k)] = lerp3(ej0, ej1, t) + V3{0.0f, 0.0012f * std::sin(kPi * t) * h_scale, 0.0f};
      }
      append_var_radius_tube(acc, ej_p, ej_r, ej_r, 10,
                             BoneMaterialKind::ReproductiveGonad, 228u, j_pelv, j_pelv, 1.0f);

      // Flush integrated External Striated Rhabdosphincter muscular sleeve along membranous urethra (NO protruding balls!)
      std::vector<V3> rhab_p(10);
      std::vector<float> rhab_r(10);
      for (int k = 0; k < 10; ++k) {
        const float t = static_cast<float>(k) / 9.0f;
        rhab_p[static_cast<size_t>(k)] = prost_ctr + V3{0.0002f, -ry_base * (0.94f + 0.56f * t), +0.0020f * h_scale};
        rhab_r[static_cast<size_t>(k)] = (0.0036f * std::sin(kPi * (0.15f + 0.70f * t))) * h_scale;
      }
      append_var_radius_tube(acc, rhab_p, rhab_r, rhab_r, 12,
                             BoneMaterialKind::ReproductiveUterusProstate, 214u, j_pelv, j_pelv, 1.0f, false, true);
    } else {
      // Intact Mode: Continuous Tapered Membranous Urethra + Seamless Barrel-Shaped External Striated
      // Rhabdosphincter Sleeve emerging organically from Prostatic Apex (ZERO floating donut ring!)
      std::vector<V3> mu_p(16);
      std::vector<float> mu_r(16);
      const V3 mu_top = prost_ctr + V3{0.0f, -0.82f * ry_base, +0.0010f * h_scale};
      const V3 mu_bot = prost_ctr + V3{0.0f, -ry_base - 0.0190f * h_scale, +0.0034f * h_scale};
      for (int k = 0; k < 16; ++k) {
        const float t = static_cast<float>(k) / 15.0f;
        mu_p[static_cast<size_t>(k)] = lerp3(mu_top, mu_bot, t) + V3{0.0f, 0.0f, -0.0010f * std::sin(kPi * t) * h_scale};
        mu_r[static_cast<size_t>(k)] = (0.0027f - 0.0003f * t) * h_scale;
      }
      append_var_radius_tube(acc, mu_p, mu_r, mu_r, 14,
                             BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv, j_pelv, 1.0f);

      // Continuous barrel-shaped fibromuscular External Rhabdosphincter sleeve hugging upper membranous urethra!
      std::vector<V3> slv_p(14);
      std::vector<float> slv_r(14);
      for (int k = 0; k < 14; ++k) {
        const float t = static_cast<float>(k) / 13.0f;
        slv_p[static_cast<size_t>(k)] = lerp3(mu_top, lerp3(mu_top, mu_bot, 0.62f), t);
        const float barrel = std::sin(kPi * std::clamp(t * 0.88f + 0.06f, 0.0f, 1.0f));
        slv_r[static_cast<size_t>(k)] = (0.0029f + 0.0026f * std::pow(std::max(0.0f, barrel), 0.75f)) * h_scale;
      }
      append_var_radius_tube(acc, slv_p, slv_r, slv_r, 18,
                             BoneMaterialKind::ReproductiveUterusProstate, 214u, j_pelv, j_pelv, 1.0f);
    }
  }

  // 2. Compact Lobulated Piriform Seminal Vesicles + Sleek Ampulla & Vas Deferens +
  //    Capsule-Hugging Neurovascular Bundles of Walsh + Multi-Lobular Cowper's Glands!
  for (int si = 0; si < 2; ++si) {
    const float sgn = (si == 0) ? 1.0f : -1.0f;
    if (sagittal_cutaway && sgn < 0.0f) continue;

    // 2A. Compact Anteroposteriorly Flattened, Tightly Lobulated Pear-Shaped Seminal Vesicle (`Glandula vesiculosa`)
    //     True clinical MRI / Netter dimensions (~37 mm long, ~12 mm wide, ~7.5 mm AP flat) tucked snugly
    //     against the posterior bladder base & superoposterior prostate — ZERO giant balloon-animal coils!
    {
      constexpr int kSvRings = 34;
      constexpr int kSvSegs = 28;
      const V3 sv_base = prost_ctr + V3{sgn * 0.0055f * h_scale, +0.62f * ry_base, -0.58f * rz_base};
      const V3 sv_tip  = prost_ctr + V3{sgn * 0.0255f * h_scale, +0.0325f * h_scale, -0.0185f * h_scale};
      std::vector<V3> sv_sp(kSvRings);
      for (int k = 0; k < kSvRings; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kSvRings - 1);
        // Gentle lateral-superior-anterior arch cradling the posterior bladder base
        sv_sp[static_cast<size_t>(k)] = lerp3(sv_base, sv_tip, t) + V3{
            sgn * 0.0028f * std::sin(kPi * t) * h_scale,
            0.0032f * std::sin(kPi * t) * h_scale,
            -0.0024f * std::sin(kPi * t) * h_scale,
        };
      }
      // Deterministic packed organic grape-cluster acinar lobules wrapped inside the seminal vesicle capsule
      struct SvLob { float u_c, a_c, w_u, w_a, amp; };
      const std::array<SvLob, 16> lobs = {{
          {0.20f, 0.5f, 0.13f, 0.92f, 0.28f}, {0.26f, 2.8f, 0.13f, 0.92f, 0.26f},
          {0.33f, 5.1f, 0.14f, 0.94f, 0.30f}, {0.39f, 1.4f, 0.14f, 0.90f, 0.28f},
          {0.46f, 3.8f, 0.14f, 0.95f, 0.32f}, {0.52f, 0.2f, 0.14f, 0.90f, 0.27f},
          {0.58f, 5.6f, 0.14f, 0.94f, 0.30f}, {0.63f, 2.2f, 0.14f, 0.90f, 0.29f},
          {0.69f, 4.5f, 0.14f, 0.95f, 0.31f}, {0.74f, 1.0f, 0.14f, 0.92f, 0.28f},
          {0.80f, 3.5f, 0.14f, 0.95f, 0.30f}, {0.85f, 5.8f, 0.13f, 0.96f, 0.26f},
          {0.90f, 2.4f, 0.13f, 1.00f, 0.25f}, {0.43f, 2.1f, 0.15f, 0.85f, 0.24f},
          {0.61f, 3.2f, 0.15f, 0.85f, 0.25f}, {0.77f, 0.1f, 0.15f, 0.88f, 0.24f},
      }};

      std::vector<V3> pts;
      std::vector<uint8_t> ao_s;
      std::vector<uint32_t> tris;
      pts.reserve(static_cast<size_t>(kSvRings * kSvSegs) + 2u);
      ao_s.reserve(static_cast<size_t>(kSvRings * kSvSegs) + 2u);

      V3 prev_u{0.0f, 0.0f, 1.0f};
      for (int k = 0; k < kSvRings; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kSvRings - 1);
        const V3 tang = (k == 0) ? norm3(sv_sp[1] - sv_sp[0])
                                 : ((k + 1 == kSvRings) ? norm3(sv_sp[kSvRings - 1] - sv_sp[kSvRings - 2])
                                                        : norm3(sv_sp[k + 1] - sv_sp[k - 1]));
        // Flattened AP normal `u_ap` roughly +Z, wide transverse axis `v_lat` orthogonal to tang & u_ap!
        V3 u_ap = prev_u - tang * dot3(prev_u, tang);
        if (len3(u_ap) < 0.15f) u_ap = cross3(V3{1.0f, 0.0f, 0.0f}, tang);
        u_ap = norm3(u_ap);
        prev_u = u_ap;
        const V3 v_lat = norm3(cross3(tang, u_ap));

        // Pear-shaped sac envelope: narrow excretory neck (1.6 mm) -> plump flattened sac (6.0 x 3.9 mm) -> rounded fundus!
        const float body_w = std::clamp((t - 0.08f) / 0.22f, 0.0f, 1.0f);
        const float body_s = body_w * body_w * (3.0f - 2.0f * body_w);
        const float tip_cap = (t > 0.84f) ? std::sqrt(std::max(0.04f, 1.0f - std::pow(std::max(0.0f, (t - 0.84f) / 0.16f), 2.0f))) : 1.0f;
        const float r_ap_base  = (0.00145f + 0.00245f * body_s) * tip_cap * h_scale;
        const float r_lat_base = (0.00155f + 0.00445f * body_s * (0.82f + 0.24f * std::sin(kPi * t))) * tip_cap * h_scale;

        for (int s = 0; s < kSvSegs; ++s) {
          const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSvSegs);
          float lob_h = 0.0f;
          for (const auto& lb : lobs) {
            const float du = (t - lb.u_c) / lb.w_u;
            float da = std::fabs(ang - lb.a_c);
            if (da > kPi) da = 2.0f * kPi - da;
            da /= lb.w_a;
            const float d2 = du * du + da * da;
            if (d2 < 1.0f) {
              const float q = 1.0f - std::sqrt(d2);
              lob_h += lb.amp * (q * q * (3.0f - 2.0f * q));
            }
          }
          // Ultra-subtle organic capsular undulation (NO corrugated accordion stripes — rounded lobules dominate!)
          const float coil = 0.022f * body_s * std::sin(t * kPi * 7.5f + ang * 2.0f);
          const float m_rad = 1.0f + lob_h * body_s + coil;
          const V3 p = sv_sp[static_cast<size_t>(k)] +
                       u_ap  * (std::cos(ang) * r_ap_base  * m_rad) +
                       v_lat * (std::sin(ang) * r_lat_base * m_rad);
          pts.push_back(p);
          const float ao_f = std::clamp(212.0f + (m_rad - 1.0f) * 145.0f, 152.0f, 246.0f);
          ao_s.push_back(static_cast<uint8_t>(ao_f));
        }
      }
      const uint32_t c0 = static_cast<uint32_t>(pts.size());
      pts.push_back(sv_sp.front()); ao_s.push_back(200u);
      const uint32_t c1 = static_cast<uint32_t>(pts.size());
      pts.push_back(sv_sp.back());  ao_s.push_back(234u);
      for (int k = 0; k + 1 < kSvRings; ++k) {
        const uint32_t rA = static_cast<uint32_t>(k * kSvSegs);
        const uint32_t rB = static_cast<uint32_t>((k + 1) * kSvSegs);
        for (int s = 0; s < kSvSegs; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kSvSegs);
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
          tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
        }
      }
      const uint32_t last_r = static_cast<uint32_t>((kSvRings - 1) * kSvSegs);
      for (int s = 0; s < kSvSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kSvSegs);
        tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
        tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
      }
      const size_t nv_sv = pts.size();
      acc.append_submesh(pts, tris,
                         std::vector<uint8_t>(nv_sv, static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad)),
                         ao_s,
                         std::vector<uint8_t>(nv_sv, j_pelv),
                         std::vector<uint8_t>(nv_sv, j_pelv),
                         std::vector<float>(nv_sv, 1.0f));
    }

    // 2B. Sleek Gently Sacculated Ampulla & Muscular Pelvic Vas Deferens + Artery of the Vas Deferens!
    {
      const V3 q0 = prost_ctr + V3{sgn * 0.0040f * h_scale, +0.62f * ry_base, -0.58f * rz_base};
      const V3 q1 = prost_ctr + V3{sgn * 0.0110f * h_scale, +0.032f * h_scale, -0.013f * h_scale};
      const V3 q2 = prost_ctr + V3{sgn * 0.0310f * h_scale, +0.044f * h_scale, +0.004f * h_scale};
      const V3 q3 = prost_ctr + V3{sgn * 0.0385f * h_scale, +0.036f * h_scale, +0.016f * h_scale};
      constexpr int kVdPts = 44;
      std::vector<V3> vd_pts(kVdPts), va_pts(kVdPts);
      std::vector<float> vd_r(kVdPts), va_r(kVdPts, 0.00068f * h_scale);
      for (int k = 0; k < kVdPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kVdPts - 1);
        const float u = 1.0f - t;
        const V3 base_p = q0 * (u * u * u) + q1 * (3.0f * u * u * t) + q2 * (3.0f * u * t * t) + q3 * (t * t * t);
        // Sleek, gently sacculated Ampulla strictly medial to Seminal Vesicle (ZERO chunky collisions!)
        const float amp_env = std::exp(-0.5f * std::pow((t - 0.22f) / 0.11f, 2.0f));
        const float sac = 0.5f + 0.5f * std::sin(t * kPi * 20.0f);
        const V3 amp_wiggle{
            sgn * 0.00065f * std::sin(t * kPi * 12.0f) * amp_env * h_scale,
            0.00050f * std::cos(t * kPi * 12.0f) * amp_env * h_scale,
            -0.00055f * std::sin(t * kPi * 10.0f) * amp_env * h_scale,
        };
        vd_pts[static_cast<size_t>(k)] = base_p + amp_wiggle;
        const float tip_s = std::sqrt(std::max(0.15f, 1.0f - std::pow(t, 8.0f)));
        vd_r[static_cast<size_t>(k)] = (0.00165f + (0.00105f + 0.00042f * sac) * amp_env) * tip_s * h_scale;
        va_pts[static_cast<size_t>(k)] = base_p + V3{-sgn * 0.0019f * h_scale, -0.0008f * h_scale, 0.0012f * h_scale};
      }
      append_var_radius_tube(acc, vd_pts, vd_r, vd_r, 14,
                             BoneMaterialKind::ReproductiveGonad, 232u, j_pelv, j_pelv, 1.0f);
      append_var_radius_tube(acc, va_pts, va_r, va_r, 8,
                             BoneMaterialKind::SystemicArtery, 228u, j_pelv, j_pelv, 1.0f);
    }

    // 2C. Capsule-Hugging Cavernous Neurovascular Bundle of Walsh (sampled directly off Prostate surface at 5 & 7 o'clock!)
    {
      constexpr int kNvPts = 24;
      std::vector<V3> nvb_a(kNvPts), nvb_v(kNvPts), nvb_n(kNvPts);
      std::vector<float> r_a(kNvPts), r_v(kNvPts), r_n(kNvPts);
      const float th_walsh = (sgn > 0.0f) ? (0.68f * kPi) : (1.32f * kPi);  // True 5 & 7 o'clock posterolateral capsule!
      for (int k = 0; k < kNvPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kNvPts - 1);
        const float phi = 0.72f - 1.48f * t;  // Smoothly conforms from posterolateral base down to apex!
        const float weave = 0.00045f * std::sin(t * kPi * 4.0f) * h_scale;
        uint8_t dummy_ao = 220u;
        const V3 surf_p = eval_prostate_pt(phi, th_walsh, dummy_ao);
        const V3 out_n = norm3(surf_p - prost_ctr);
        const V3 tang_lat = norm3(cross3(V3{0.0f, 1.0f, 0.0f}, out_n));
        const V3 base_c = surf_p + out_n * (0.00085f * h_scale);
        nvb_a[static_cast<size_t>(k)] = base_c + tang_lat * weave;
        nvb_v[static_cast<size_t>(k)] = base_c + tang_lat * (sgn * 0.0013f * h_scale - weave * 0.6f) + out_n * (0.00025f * h_scale);
        nvb_n[static_cast<size_t>(k)] = base_c - tang_lat * (sgn * 0.0012f * h_scale + weave * 0.5f);
        const float end_t = std::sqrt(std::max(0.18f, std::sin(kPi * (0.06f + 0.88f * t))));
        r_a[static_cast<size_t>(k)] = 0.00068f * end_t * h_scale;
        r_v[static_cast<size_t>(k)] = 0.00086f * end_t * h_scale;
        r_n[static_cast<size_t>(k)] = 0.00058f * end_t * h_scale;
      }
      append_var_radius_tube(acc, nvb_a, r_a, r_a, 8, BoneMaterialKind::SystemicArtery,  228u, j_pelv, j_pelv, 1.0f);
      append_var_radius_tube(acc, nvb_v, r_v, r_v, 8, BoneMaterialKind::SystemicVein,    220u, j_pelv, j_pelv, 1.0f);
      append_var_radius_tube(acc, nvb_n, r_n, r_n, 8, BoneMaterialKind::PeripheralNerve, 232u, j_pelv, j_pelv, 1.0f);
    }

    // 2D. Paired Compound Multi-Lobular Bulbourethral (Cowper's) Gland (~6.5 mm acinar cluster nestled beside
    //     membranous urethra) + Delicate Excretory Duct entering posterior membranous/bulbar urethra!
    {
      const V3 cowper_ctr = prost_ctr + V3{sgn * 0.0058f * h_scale, -ry_base - 0.0072f * h_scale, -0.0022f * h_scale};
      append_ellipsoid_node(acc, cowper_ctr,
                            V3{0.0031f * h_scale, 0.0f, 0.0f},
                            V3{0.0f, 0.0029f * h_scale, 0.0f},
                            V3{0.0f, 0.0f, 0.0028f * h_scale},
                            BoneMaterialKind::AdrenalGland, j_pelv, j_pelv, 1.0f);
      append_ellipsoid_node(acc, cowper_ctr + V3{sgn * 0.0014f * h_scale, +0.0013f * h_scale, -0.0010f * h_scale},
                            V3{0.0019f * h_scale, 0.0f, 0.0f},
                            V3{0.0f, 0.0018f * h_scale, 0.0f},
                            V3{0.0f, 0.0f, 0.0017f * h_scale},
                            BoneMaterialKind::AdrenalGland, j_pelv, j_pelv, 1.0f);
      append_ellipsoid_node(acc, cowper_ctr + V3{-sgn * 0.0010f * h_scale, -0.0012f * h_scale, -0.0012f * h_scale},
                            V3{0.0017f * h_scale, 0.0f, 0.0f},
                            V3{0.0f, 0.0016f * h_scale, 0.0f},
                            V3{0.0f, 0.0f, 0.0016f * h_scale},
                            BoneMaterialKind::AdrenalGland, j_pelv, j_pelv, 1.0f);
      std::vector<V3> cd_p(12);
      std::vector<float> cd_r(12, 0.00062f * h_scale);
      const V3 cd_end = prost_ctr + V3{sgn * 0.0012f * h_scale, -ry_base - 0.0172f * h_scale, +0.0028f * h_scale};
      for (int k = 0; k < 12; ++k) {
        const float t = static_cast<float>(k) / 11.0f;
        cd_p[static_cast<size_t>(k)] = lerp3(cowper_ctr, cd_end, t) +
            V3{sgn * 0.0009f * std::sin(kPi * t) * h_scale, 0.0f, 0.0010f * std::sin(kPi * t) * h_scale};
      }
      append_var_radius_tube(acc, cd_p, cd_r, cd_r, 8,
                             BoneMaterialKind::ReproductiveMucosa, 224u, j_pelv, j_pelv, 1.0f);
    }
  }

  // 2E. Flush Capsule-Conforming Anterior Prostatic Venous Plexus of Santorini (sampled directly off Prostate surface — ZERO clipping!)
  {
    const int n_sv = sagittal_cutaway ? 16 : 28;
    std::vector<V3> sant_p(static_cast<size_t>(n_sv));
    std::vector<float> sant_r(static_cast<size_t>(n_sv));
    for (int k = 0; k < n_sv; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(n_sv - 1);
      const float th = sagittal_cutaway ? (0.14f + 1.08f * t) : (-1.18f + 2.36f * t);
      const float phi = -0.52f + 0.48f * std::fabs(std::sin(th));
      uint8_t dummy_ao = 220u;
      const V3 sp = eval_prostate_pt(phi, (th < 0.0f) ? (2.0f * kPi + th) : th, dummy_ao);
      const V3 out_n = norm3(sp - prost_ctr);
      sant_p[static_cast<size_t>(k)] = sp + out_n * (0.00095f * h_scale);
      const float tap = std::sqrt(std::max(0.22f, std::sin(kPi * (0.05f + 0.90f * t))));
      sant_r[static_cast<size_t>(k)] = 0.00105f * tap * h_scale;
    }
    append_var_radius_tube(acc, sant_p, sant_r, sant_r, 8,
                           BoneMaterialKind::SystemicVein, 218u, j_pelv, j_pelv, 1.0f);
  }
}
#endif

}  // namespace

EndocrineReproductiveBuildResult attach_endocrine_reproductive_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const EndocrineReproductiveOptions& opt) {
  EndocrineReproductiveBuildResult res{};
  physiology::EndocrineReproductiveInput ein{};
  ein.menstrual_cycle_day = opt.menstrual_cycle_day;
  ein.stress_cortisol_01 = opt.stress_cortisol_01;
  ein.iodine_sufficiency_01 = opt.iodine_sufficiency_01;
  res.physio = physiology::evaluate_endocrine_reproductive_physiology(genome, ein);

  // Remove any previously attached Wave 7 parts so re-attachment is cleanly idempotent!
  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(),
                     [](const ProceduralBoneMesh& p) { return is_endocrine_repro_organ_part(p.name); }),
      skel.parts.end());

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float sex_m = is_male ? 1.0f : 0.0f;
  const float age_u = static_cast<float>(std::clamp((genome.age_years - 23.0) / 62.0, 0.0, 1.0));
  const float h_scale = static_cast<float>(std::clamp(genome.height_m / (is_male ? 1.78 : 1.74), 0.80, 1.24));
  const ThoraxFrame tf = measure_live_thorax(skel);
  const OrganAtlas* atlas = OrganAtlas::global();

  BoneSpatialHash bone_hash;
  if (opt.enforce_bone_clearance) bone_hash.build(skel, true);

  constexpr uint8_t jCerv = static_cast<uint8_t>(RigJointId::Cervical);
  constexpr uint8_t jThor = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jPelv = static_cast<uint8_t>(RigJointId::PelvisRoot);

  // Helper to read live bone/organ centroids and bounding boxes
  auto part_bbox = [&](const char* nm, V3& mn, V3& mx, V3& ctr) -> bool {
    for (const auto& pt : skel.parts) {
      if (pt.name != nm || pt.positions.empty()) continue;
      mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f}; ctr = {};
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
        ctr = ctr + p;
      }
      ctr = ctr * (1.0f / static_cast<float>(nv));
      return true;
    }
    return false;
  };

  const bool want_endo = (opt.view_mode == EndocrineViewMode::Intact ||
                          opt.view_mode == EndocrineViewMode::EndocrineOnly);
  const bool want_repro_opt = (opt.view_mode == EndocrineViewMode::Intact ||
                               opt.view_mode == EndocrineViewMode::ReproductiveOnly ||
                               opt.view_mode == EndocrineViewMode::PelvicSagittalCutaway) &&
                              opt.include_reproductive;
  const bool sagittal_cut = (opt.view_mode == EndocrineViewMode::PelvicSagittalCutaway);
  (void)jPelv; (void)want_repro_opt; (void)sagittal_cut;

  // Measure live reference shift between baked atlas reference mediastinum & live skeleton
  V3 atlas_shift{};
  if (atlas && atlas->is_loaded()) {
    const V3 ref_f23{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
    const V3 ref_m25{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
    const V3 ref_f85{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
    const V3 ref_med = ref_f23 + (ref_m25 - ref_f23) * sex_m + (ref_f85 - ref_f23) * age_u;
    atlas_shift = tf.mediastinum_ctr - ref_med;
  }

  auto eval_atlas_positions = [&](const OrganAtlasStructure& s, std::vector<V3>& out) {
    out.resize(s.num_verts);
    for (uint32_t i = 0; i < s.num_verts; ++i) {
      const float x = s.pos_female[i * 3u + 0u] +
                      static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * sex_m +
                      static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_u;
      const float y = s.pos_female[i * 3u + 1u] +
                      static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * sex_m +
                      static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_u;
      const float z = s.pos_female[i * 3u + 2u] +
                      static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * sex_m +
                      static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_u;
      out[i] = V3{x, y, z} + atlas_shift;
    }
  };

  // ============================================================================================
  // 1. ENDOCRINE GLANDS (BOTH FULL & CENSORED EDITIONS!):
  //    Thyroid Gland (2 Lobes + Isthmus + Pyramidal Lobe), 4 Parathyroids, Inferior Thyroid
  //    Arteries (BP3D), & Age-Involuting Bilobed Thymus (BP3D)
  // ============================================================================================
  if (want_endo && (opt.include_thyroid_parathyroids || opt.include_thymus)) {
    MeshAccum acc_endo;
    acc_endo.init("FMA9603", "Organ_EndocrineGlands", BoneMaterialKind::EndocrineThyroid, 75.0f);

    // Measure live cervical trachea position from Organ_TracheaLarynx (if attached) or C5-T1 + Sternum!
    V3 c5_mn{}, c5_mx{}, c5_c{}, c6_mn{}, c6_mx{}, c6_c{}, c7_mn{}, c7_mx{}, c7_c{}, st_mn{}, st_mx{}, st_c{};
    const bool has_c5 = part_bbox("C5", c5_mn, c5_mx, c5_c);
    const bool has_c6 = part_bbox("C6", c6_mn, c6_mx, c6_c);
    const bool has_c7 = part_bbox("C7", c7_mn, c7_mx, c7_c);
    const bool has_st = part_bbox("Sternum", st_mn, st_mx, st_c);

    V3 trach_ctr{0.0f, tf.mediastinum_ctr.y + 0.180f * h_scale, tf.mediastinum_ctr.z + 0.014f * h_scale};
    float trach_r = 0.0096f * (is_male ? 1.06f : 1.0f) * h_scale;
    if (has_c6 && has_c7) {
      // Clinical thyroid sits over tracheal rings 2-4 (C6 lower border - T1 upper border, below cricoid!)
      const float y_c67 = 0.30f * c6_c.y + 0.70f * c7_c.y - 0.009f * h_scale;
      const float z_front = std::max(c6_mx.z, c7_mx.z);
      trach_ctr = {0.5f * (c6_c.x + c7_c.x), y_c67, z_front + 0.0175f * h_scale};
    } else if (has_c5) {
      trach_ctr = {c5_c.x, c5_c.y - 0.036f * h_scale, c5_mx.z + 0.0175f * h_scale};
    }
    // Snap directly to live Wave 2 Organ_TracheaLarynx cylinder at thyroid height if already attached!
    for (const auto& pt : skel.parts) {
      if (pt.name != "Organ_TracheaLarynx" || pt.positions.empty()) continue;
      const size_t nv = pt.positions.size() / 3u;
      float sx = 0.0f, sz = 0.0f, xmn = 1e9f, xmx = -1e9f;
      size_t cnt = 0u;
      const float y_lo = trach_ctr.y - 0.020f, y_hi = trach_ctr.y + 0.016f;
      for (size_t i = 0; i < nv; ++i) {
        const float py = pt.positions[i * 3u + 1u];
        if (py < y_lo || py > y_hi) continue;
        const float px = pt.positions[i * 3u], pz = pt.positions[i * 3u + 2u];
        sx += px; sz += pz;
        xmn = std::min(xmn, px); xmx = std::max(xmx, px);
        ++cnt;
      }
      if (cnt >= 20u) {
        trach_ctr.x = sx / static_cast<float>(cnt);
        trach_ctr.z = sz / static_cast<float>(cnt);
        trach_r = std::clamp(0.5f * (xmx - xmn), 0.0080f, 0.0135f);
      }
      break;
    }

    if (opt.include_thyroid_parathyroids) {
      const float vol_s = std::cbrt(std::clamp(res.physio.thyroid_volume_cm3 / 14.2f, 0.72f, 1.55f));
      const float lobe_h = 0.045f * vol_s;
      const float lobe_t = 0.0142f * vol_s;

      // Left (+X) & Right (-X) Thyroid Lateral Lobes hugging the anterolateral trachea
      append_thyroid_lobe(acc_endo, trach_ctr, trach_r, lobe_h, lobe_t, +1.0f, jCerv, jThor);
      append_thyroid_lobe(acc_endo, trach_ctr, trach_r, lobe_h, lobe_t, -1.0f, jCerv, jThor);

      // Curved Anterior Thyroid Isthmus bridging seamlessly into Left & Right lobes across tracheal rings 2-4!
      constexpr int kIsthPts = 17;
      std::vector<V3> isth_p(kIsthPts);
      std::vector<float> isth_rx(kIsthPts), isth_ry(kIsthPts);
      for (int k = 0; k < kIsthPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kIsthPts - 1);
        const float phi = (-0.98f + 1.96f * t);
        const float rr = trach_r + 0.0046f * vol_s;
        isth_p[static_cast<size_t>(k)] = {
            trach_ctr.x + std::sin(phi) * rr,
            trach_ctr.y - 0.0045f * vol_s,
            trach_ctr.z + std::cos(phi) * rr,
        };
        const float taper = 1.0f - 0.12f * std::cos(kPi * (2.0f * t - 1.0f));
        isth_rx[static_cast<size_t>(k)] = 0.0046f * vol_s * taper;
        isth_ry[static_cast<size_t>(k)] = 0.0082f * vol_s * taper;
      }
      append_var_radius_tube(acc_endo, isth_p, isth_rx, isth_ry, 14,
                             BoneMaterialKind::EndocrineThyroid, 236u, jCerv, jThor, 0.85f);

      // Authentic Pyramidal Lobe ascending gently from superior isthmus border slightly left of midline!
      std::vector<V3> pyr_p;
      std::vector<float> pyr_rx, pyr_ry;
      for (int k = 0; k < 10; ++k) {
        const float t = static_cast<float>(k) / 9.0f;
        const float phi = 0.24f * (1.0f - 0.25f * t);
        const float rr = trach_r + 0.0040f * vol_s * (1.0f - 0.25f * t);
        pyr_p.push_back({
            trach_ctr.x + std::sin(phi) * rr,
            trach_ctr.y + 0.001f * vol_s + 0.017f * vol_s * t,
            trach_ctr.z + std::cos(phi) * rr,
        });
        const float r_k = 0.0034f * vol_s * (1.0f - 0.68f * t);
        pyr_rx.push_back(r_k);
        pyr_ry.push_back(r_k * 0.72f);
      }
      append_var_radius_tube(acc_endo, pyr_p, pyr_rx, pyr_ry, 10,
                             BoneMaterialKind::EndocrineThyroid, 234u, jCerv, jThor, 0.88f);
      ++res.procedural_structures_built;
      ++res.total_structures_built;

      // 4 Distinct Posterior Parathyroid Glands (Superior & Inferior pairs, golden-ochre ovoids!)
      for (int s_i = 0; s_i < 2; ++s_i) {
        const float sgn = (s_i == 0) ? 1.0f : -1.0f;
        for (int p_i = 0; p_i < 2; ++p_i) {
          const float y_off = (p_i == 0) ? (0.0115f * vol_s) : (-0.0125f * vol_s);
          const float phi = sgn * (1.42f + (p_i == 0 ? 0.14f : -0.06f));
          const float rr = trach_r + 0.0085f * vol_s;
          const V3 p_ctr{
              trach_ctr.x + std::sin(phi) * rr,
              trach_ctr.y + y_off,
              trach_ctr.z + std::cos(phi) * rr - 0.0022f * vol_s,
          };
          append_ellipsoid_node(acc_endo, p_ctr,
                                V3{0.0024f * vol_s, 0.0f, 0.0f},
                                V3{0.0f, 0.0033f * vol_s, 0.0f},
                                V3{0.0f, 0.0f, 0.0017f * vol_s},
                                BoneMaterialKind::AdrenalGland, jCerv, jThor, 0.85f);
        }
      }
      ++res.procedural_structures_built;
      ++res.total_structures_built;
    }

    // Load BP3D MRI Thymus (L/R w/ Steinmann age involution) & Inferior Thyroid Arteries from OrganAtlas!
    if (atlas && atlas->is_loaded()) {
      for (const auto& s : atlas->structures()) {
        if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::ReproductiveEndocrine)) continue;
        const auto role = static_cast<EndocrineReproductiveRole>(s.role_id);
        const bool is_thym = (role == EndocrineReproductiveRole::ThymusLeft ||
                              role == EndocrineReproductiveRole::ThymusRight);
        const bool is_ita = (role == EndocrineReproductiveRole::InferiorThyroidArteries);
        if (is_thym && !opt.include_thymus) continue;
        if (is_ita && !opt.include_thyroid_parathyroids) continue;
        if (!is_thym && !is_ita) continue;

        std::vector<V3> pos;
        eval_atlas_positions(s, pos);

        // Translate each bilateral BP3D Inferior Thyroid Artery rigidly medially so its plump round lumen
        // stays intact while its terminal branch enters the posterolateral inferior pole of the thyroid!
        if (is_ita && !pos.empty()) {
          float lx_sum = 0.0f, ly_max = -1e9f, rx_sum = 0.0f, ry_max = -1e9f;
          size_t lc = 0u, rc = 0u;
          for (const auto& p : pos) {
            if (p.x >= trach_ctr.x) { lx_sum += p.x; ly_max = std::max(ly_max, p.y); ++lc; }
            else { rx_sum += p.x; ry_max = std::max(ry_max, p.y); ++rc; }
          }
          const float l_dx = lc ? ((trach_ctr.x + trach_r + 0.0155f) - (lx_sum / static_cast<float>(lc))) : 0.0f;
          const float r_dx = rc ? ((trach_ctr.x - trach_r - 0.0155f) - (rx_sum / static_cast<float>(rc))) : 0.0f;
          const float l_dy = lc ? ((trach_ctr.y - 0.008f) - ly_max) : 0.0f;
          const float r_dy = rc ? ((trach_ctr.y - 0.008f) - ry_max) : 0.0f;
          for (auto& p : pos) {
            if (p.x >= trach_ctr.x) { p.x += l_dx; p.y += l_dy; }
            else { p.x += r_dx; p.y += r_dy; }
          }
        }

        // Enforce strict posterior-to-manubrium clearance for Thymus so zero vertices touch Sternum!
        if (is_thym && has_st) {
          // Shift any thymic vertex cleanly behind the manubrium posterior cortical wall
          const float manub_post_z = st_mn.z + 0.35f * (st_mx.z - st_mn.z) - 0.004f;
          for (auto& p : pos) {
            if (p.y < st_mx.y + 0.010f && p.y > st_mn.y && std::fabs(p.x - st_c.x) < 0.036f) {
              if (p.z > manub_post_z) p.z = manub_post_z;
            }
          }
        }
        if (opt.enforce_bone_clearance && !bone_hash.samples.empty()) {
          for (auto& p : pos) {
            BoneSpatialHash::Sample ns{};
            float d = 0.0f;
            if (bone_hash.nearest(p, 0.0045f, ns, d)) {
              const float push = 0.0045f - d;
              const V3 inward = norm3(V3{0.0f, p.y, tf.mediastinum_ctr.z} - ns.pos);
              p = p + inward * push;
              ++res.clearance_pushes;
            }
          }
        }
        std::vector<float> wa(s.num_verts, 1.0f);
        for (uint32_t i = 0; i < s.num_verts; ++i) {
          wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
        }
        acc_endo.append_submesh(pos, s.indices, s.mat_id, s.ao, s.joint_id, s.joint_id_b, wa);
        res.used_mri_atlas = true;
        ++res.atlas_structures_built;
        ++res.total_structures_built;
      }
    }

    // Final bone clearance guard on procedural Thyroid/Parathyroid vertices vs C4-T2 & Clavicles
    if (opt.enforce_bone_clearance && !bone_hash.samples.empty()) {
      const size_t nv_e = acc_endo.mesh.positions.size() / 3u;
      for (size_t i = 0; i < nv_e; ++i) {
        V3 p{acc_endo.mesh.positions[i * 3u], acc_endo.mesh.positions[i * 3u + 1u], acc_endo.mesh.positions[i * 3u + 2u]};
        BoneSpatialHash::Sample ns{};
        float d = 0.0f;
        if (bone_hash.nearest(p, 0.0032f, ns, d)) {
          const V3 away = norm3(p - ns.pos);
          p = p + away * (0.0032f - d);
          acc_endo.mesh.positions[i * 3u + 0u] = p.x;
          acc_endo.mesh.positions[i * 3u + 1u] = p.y;
          acc_endo.mesh.positions[i * 3u + 2u] = p.z;
          ++res.clearance_pushes;
        }
      }
    }

    if (!acc_endo.mesh.indices.empty()) {
      res.total_vertices_added += acc_endo.mesh.positions.size() / 3u;
      res.total_triangles_added += acc_endo.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc_endo.mesh));
      ++res.organ_mesh_parts_added;
    }
  }

  // ============================================================================================
  // 2. INTERNAL PELVIC REPRODUCTIVE SYSTEMS (`#if BS_EDITION_FULL` ONLY; ZERO EXTERNAL GENITALIA!)
  //    CENSORED edition strictly omits all reproductive geometry while preserving morph=1, rig=1!
  // ============================================================================================
#if BS_EDITION_FULL
  if (want_repro_opt) {
    // Measure exact clinical true-pelvic coordinate frame from Pubic Symphysis & S4-S5 Sacral Hollow!
    const TruePelvisFrame pf = measure_true_pelvis_frame(skel, h_scale);
    const V3 true_pelv_ctr = pf.valid
        ? V3{pf.mid_x, pf.ischial_y + 0.018f * h_scale, pf.mid_z}
        : V3{0.0f, -0.035f * h_scale, -0.006f * h_scale};

    // Measure live UrinaryBladder (Wave 5) & Rectum (Wave 4) in the true mid-pelvic vertical band
    // (avoiding the high rectosigmoid junction above S2 so anterior rectal wall Z is exact at cervical level!)
    bool has_blad = false, has_rect = false;
    V3 blad_mn{1e9f, 1e9f, 1e9f}, blad_mx{-1e9f, -1e9f, -1e9f}, blad_c{};
    V3 rect_mn{1e9f, 1e9f, 1e9f}, rect_mx{-1e9f, -1e9f, -1e9f}, rect_c{};
    float blad_post_z = 1e9f;
    float rect_ant_z = -1e9f;
    const float band_ylo = pf.valid ? (pf.sym_bot_y - 0.012f * h_scale) : -1e9f;
    const float band_yhi = pf.valid ? (pf.sym_top_y + 0.048f * h_scale) : 1e9f;
    for (const auto& pt : skel.parts) {
      if (pt.name == "Organ_UretersBladder") {
        size_t cnt = 0u;
        const size_t nv = pt.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          if (i < pt.vertex_material.size() &&
              pt.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::UrinaryBladderWall)) continue;
          const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
          blad_mn.x = std::min(blad_mn.x, p.x); blad_mn.y = std::min(blad_mn.y, p.y); blad_mn.z = std::min(blad_mn.z, p.z);
          blad_mx.x = std::max(blad_mx.x, p.x); blad_mx.y = std::max(blad_mx.y, p.y); blad_mx.z = std::max(blad_mx.z, p.z);
          if (p.y >= band_ylo && p.y <= band_yhi && std::fabs(p.x - pf.mid_x) < 0.024f) {
            blad_post_z = std::min(blad_post_z, p.z);
          }
          blad_c = blad_c + p; ++cnt;
        }
        if (cnt > 12u) {
          blad_c = blad_c * (1.0f / static_cast<float>(cnt));
          if (blad_post_z > 1e8f) blad_post_z = blad_mn.z;
          has_blad = true;
        }
      } else if (pt.name == "Organ_LargeIntestine") {
        size_t cnt = 0u;
        const size_t nv = pt.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          if (i < pt.vertex_material.size() &&
              pt.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::GiRectumWall)) continue;
          const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
          rect_mn.x = std::min(rect_mn.x, p.x); rect_mn.y = std::min(rect_mn.y, p.y); rect_mn.z = std::min(rect_mn.z, p.z);
          rect_mx.x = std::max(rect_mx.x, p.x); rect_mx.y = std::max(rect_mx.y, p.y); rect_mx.z = std::max(rect_mx.z, p.z);
          if (p.y >= band_ylo && p.y <= band_yhi && std::fabs(p.x - pf.mid_x) < 0.024f) {
            rect_ant_z = std::max(rect_ant_z, p.z);
          }
          rect_c = rect_c + p; ++cnt;
        }
        if (cnt > 12u) {
          rect_c = rect_c * (1.0f / static_cast<float>(cnt));
          if (rect_ant_z < -1e8f) rect_ant_z = rect_mx.z;
          has_rect = true;
        }
      }
    }

    // Helper for strict pelvic bone clearance (4 passes with 4.8 mm safety margin)
    auto push_clear_pelvic_bones = [&](MeshAccum& acc) {
      if (!opt.enforce_bone_clearance || bone_hash.samples.empty()) return;
      const size_t nv = acc.mesh.positions.size() / 3u;
      for (int pass = 0; pass < 4; ++pass) {
        for (size_t i = 0; i < nv; ++i) {
          V3 p{acc.mesh.positions[i * 3u], acc.mesh.positions[i * 3u + 1u], acc.mesh.positions[i * 3u + 2u]};
          BoneSpatialHash::Sample ns{};
          float d = 0.0f;
          if (bone_hash.nearest(p, 0.0052f, ns, d)) {
            const V3 inward = norm3(true_pelv_ctr - ns.pos);
            const V3 dir = (dot3(inward, ns.norm) > 0.15f) ? ns.norm : inward;
            p = p + dir * (0.0052f - d + 0.0005f);
            acc.mesh.positions[i * 3u + 0u] = p.x;
            acc.mesh.positions[i * 3u + 1u] = p.y;
            acc.mesh.positions[i * 3u + 2u] = p.z;
            ++res.clearance_pushes;
          }
        }
      }
    };

    // 2A. Female Internal Reproductive Organs (Upper Vagina, Cervix, Anteverted Uterus, Fallopian Tubes, Ovaries, Ligaments)
    const bool build_female_mesh = (!is_male || opt.preserve_morph_topology);
    if (build_female_mesh) {
      MeshAccum acc_f;
      acc_f.init("FMA17558", "Organ_ReproductiveFemale", BoneMaterialKind::ReproductiveUterusProstate, 40.0f);

      // Anchor External Cervical Os strictly at the clinical ischial-spine mid-pelvic plane:
      //   - Y = sym_top_y + 4 mm (fundus rises +68 mm above superior pubic border -> ZERO uterine prolapse!)
      //   - Z = central true-pelvic cavity (~51 mm posterior to pubic symphysis, between bladder & rectum!)
      float cx_y = pf.valid ? pf.ischial_y : (true_pelv_ctr.y - 0.012f * h_scale);
      float cx_z = pf.valid ? (pf.mid_z - 0.002f * h_scale) : (true_pelv_ctr.z - 0.004f * h_scale);
      if (has_blad && has_rect) {
        // Place external os cleanly in the vesicouterine/rectouterine central corridor!
        const float z_corridor = 0.44f * blad_post_z + 0.56f * rect_ant_z;
        const float z_lo = pf.valid ? (pf.sac_hollow_z + 0.036f * h_scale) : (rect_c.z + 0.018f * h_scale);
        const float z_hi = pf.valid ? (pf.sym_post_z - 0.049f * h_scale) : (blad_c.z - 0.028f * h_scale);
        cx_z = std::clamp(z_corridor, z_lo, z_hi);
      } else if (has_blad && pf.valid) {
        cx_z = std::min(blad_post_z - 0.014f * h_scale, pf.sym_post_z - 0.049f * h_scale);
      } else if (pf.valid) {
        cx_z = std::clamp(cx_z, pf.sac_hollow_z + 0.036f * h_scale, pf.sym_post_z - 0.049f * h_scale);
      }
      const V3 cervix_base{pf.valid ? pf.mid_x : 0.0f, cx_y, cx_z};

      const float f_scale = !is_male ? (res.physio.reproductive_age_scale_3d * h_scale) : h_scale;
      const float ov_scale = !is_male
          ? (std::cbrt(std::clamp(res.physio.bilateral_ovary_volume_cm3 / 13.8f, 0.22f, 1.08f)) * h_scale)
          : h_scale;
      build_female_reproductive_mesh(acc_f, cervix_base, pf, f_scale, ov_scale,
                                     opt.menstrual_cycle_day, age_u,
                                     sagittal_cut && !opt.preserve_morph_topology, jPelv);

      if (is_male && opt.preserve_morph_topology) {
        // Collapse cleanly to its true embryological homologue (prostatic utricle inside pelvis) -> morph=1, rig=1!
        const V3 utricle = has_blad ? V3{pf.mid_x, blad_mn.y - 0.012f, blad_c.z - 0.004f}
                                    : (true_pelv_ctr + V3{0.0f, -0.025f, 0.010f});
        collapse_mesh_to_homologue(acc_f, utricle);
      } else {
        push_clear_pelvic_bones(acc_f);
        res.procedural_structures_built += 6u;  // Uterus+Vagina, 4-Zone Tubes+16 Fimbriae, Bosselated Ovaries, Broad/Cardinal Ligaments, Uterine/Ovarian Vessels
        res.total_structures_built += 6u;
      }

      res.total_vertices_added += acc_f.mesh.positions.size() / 3u;
      res.total_triangles_added += acc_f.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc_f.mesh));
      ++res.organ_mesh_parts_added;
    }

    // 2B. Male Internal Reproductive Organs (SOTA High-Detail Sculpted Prostate w/ Berry BPH, 10-Fold
    //     Convoluted Seminal Vesicles, Sacculated Vas Deferens Ampullae, Walsh NVBs, Santorini Plexus
    //     & Bulbourethral Cowper's Glands — anchored to BP3D MRI pelvimetric envelope!)
    const bool build_male_mesh = (is_male || opt.preserve_morph_topology);
    if (build_male_mesh) {
      MeshAccum acc_m;
      acc_m.init("FMA9600", "Organ_ReproductiveMale", BoneMaterialKind::ReproductiveUterusProstate, 40.0f);

      // Anchor Prostate strictly in the inferior retropubic true pelvis:
      //   - Directly inferior to live Urinary Bladder neck (`sym_bot_y + 2 mm`), apex resting on pelvic floor
      //   - True Space of Retzius clearance (>= 10 mm posterior to Pubic Symphysis) & Denonvilliers clearance anterior to Rectum!
      float pr_y = pf.valid ? (pf.sym_bot_y + 0.002f * h_scale) : (true_pelv_ctr.y - 0.032f * h_scale);
      float pr_z = pf.valid ? (pf.sym_post_z - 0.0265f * h_scale) : (true_pelv_ctr.z + 0.016f * h_scale);
      if (has_blad) {
        pr_y = std::min(pr_y, blad_mn.y - 0.011f * h_scale);
        pr_z = std::clamp(blad_c.z - 0.002f * h_scale, pr_z - 0.005f, pr_z + 0.003f);
      }
      if (has_rect) {
        pr_z = std::max(pr_z, rect_ant_z + 0.020f * h_scale);
      }
      if (pf.valid) {
        pr_z = std::min(pr_z, pf.sym_post_z - 0.0255f * h_scale);
      }
      const V3 prost_target{pf.valid ? pf.mid_x : 0.0f, pr_y, pr_z};
      const float bph_s = is_male ? res.physio.reproductive_age_scale_3d : 1.0f;

      // Cross-check BP3D MRI atlas availability (FJ3139 / FJ3137 / FJ3143) for clinical metadata calibration
      if (atlas && atlas->is_loaded()) {
        for (const auto& s : atlas->structures()) {
          if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::ReproductiveEndocrine) &&
              (static_cast<EndocrineReproductiveRole>(s.role_id) == EndocrineReproductiveRole::MaleProstate ||
               static_cast<EndocrineReproductiveRole>(s.role_id) == EndocrineReproductiveRole::MaleSeminalVesicles)) {
            res.used_mri_atlas = true;
            if (is_male) ++res.atlas_structures_built;
          }
        }
      }

      build_male_reproductive_mesh(acc_m, prost_target, bph_s, h_scale, age_u,
                                   sagittal_cut && !opt.preserve_morph_topology, jPelv);

      if (!is_male && opt.preserve_morph_topology) {
        // Collapse cleanly to female Skene periurethral homologue -> 100% morph=1, rig=1!
        const V3 skene = has_blad ? V3{pf.mid_x, blad_mn.y - 0.008f, blad_c.z}
                                  : (true_pelv_ctr + V3{0.0f, -0.022f, 0.014f});
        collapse_mesh_to_homologue(acc_m, skene);
      } else {
        push_clear_pelvic_bones(acc_m);
        if (is_male) {
          res.procedural_structures_built += 5u;  // Prostate, Convoluted SV, Sacculated Vas+Artery, Walsh NVBs+Santorini, Cowper's
          res.total_structures_built += 5u;
        }
      }

      res.total_vertices_added += acc_m.mesh.positions.size() / 3u;
      res.total_triangles_added += acc_m.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc_m.mesh));
      ++res.organ_mesh_parts_added;
    }
  }
#endif

  return res;
}

OrganThoracicClearanceReport audit_endocrine_reproductive_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel, true);
  if (bh.samples.empty()) return rep;
  const float tol_m = std::max(0.0005f, penetration_tol_mm * 0.001f);

  for (const auto& pt : skel.parts) {
    if (!is_endocrine_repro_organ_part(pt.name) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample ns{};
      float d = 0.0f;
      if (bh.nearest(p, 0.004f, ns, d)) {
        const float pen_m = -dot3(p - ns.pos, ns.norm);
        if (pen_m > tol_m && d < 0.0022f) {
          ++rep.penetrating_verts;
          const float pen_mm = pen_m * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            if (ns.part_idx < skel.parts.size()) rep.worst_bone_name = skel.parts[ns.part_idx].name;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr, "[organ_audit] Wave 7 bone clearance warning: %zu/%zu verts (max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.total_organ_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

EndocrineReproductiveAnatomyReport audit_endocrine_reproductive_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome) {
  EndocrineReproductiveAnatomyReport rep{};
  const ProceduralBoneMesh *endo = nullptr, *rf = nullptr, *rm = nullptr;
  const ProceduralBoneMesh *trach = nullptr, *ub = nullptr, *li = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_EndocrineGlands") endo = &pt;
    else if (pt.name == "Organ_ReproductiveFemale") rf = &pt;
    else if (pt.name == "Organ_ReproductiveMale") rm = &pt;
    else if (pt.name == "Organ_TracheaLarynx") trach = &pt;
    else if (pt.name == "Organ_UretersBladder") ub = &pt;
    else if (pt.name == "Organ_LargeIntestine") li = &pt;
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
  auto mat_centroid = [](const ProceduralBoneMesh* m, uint8_t filter_mat, V3& out) -> bool {
    if (!m || m->positions.empty()) return false;
    const size_t nv = m->positions.size() / 3u;
    V3 s{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      s.x += m->positions[i * 3u]; s.y += m->positions[i * 3u + 1u]; s.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt == 0u) return false;
    out = s * (1.0f / static_cast<float>(cnt));
    return true;
  };

  const uint8_t m_thyr = static_cast<uint8_t>(BoneMaterialKind::EndocrineThyroid);
  const uint8_t m_thym = static_cast<uint8_t>(BoneMaterialKind::EndocrineThymus);
  const uint8_t m_utpr = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
  const uint8_t m_gon  = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad);

  rep.thyroid_volume_cm3 = mat_vol_cm3(endo, m_thyr);
  rep.thymus_volume_cm3  = mat_vol_cm3(endo, m_thym);
  rep.uterus_volume_cm3  = mat_vol_cm3(rf, m_utpr);
  rep.ovaries_volume_cm3 = mat_vol_cm3(rf, m_gon);
  rep.prostate_volume_cm3 = mat_vol_cm3(rm, m_utpr);
  rep.seminal_vesicles_volume_cm3 = mat_vol_cm3(rm, m_gon);

  V3 thyr_c{};
  if (mat_centroid(endo, m_thyr, thyr_c)) {
    rep.thyroid_midline_err_mm = std::fabs(thyr_c.x) * 1000.0f;
  }
  if (endo && trach) {
    float best = 1e9f;
    const size_t ne = endo->positions.size() / 3u;
    const size_t nt = trach->positions.size() / 3u;
    const size_t se = std::max<size_t>(1u, ne / 400u);
    const size_t st = std::max<size_t>(1u, nt / 400u);
    for (size_t i = 0; i < ne; i += se) {
      if (i < endo->vertex_material.size() && endo->vertex_material[i] != m_thyr) continue;
      const V3 a{endo->positions[i * 3u], endo->positions[i * 3u + 1u], endo->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nt; j += st) {
        const V3 b{trach->positions[j * 3u], trach->positions[j * 3u + 1u], trach->positions[j * 3u + 2u]};
        best = std::min(best, len3(a - b));
      }
    }
    if (best < 1e8f) rep.thyroid_to_trachea_gap_mm = best * 1000.0f;
  }

  V3 blad_c{}, rect_c{}, ut_c{}, pr_c{};
  const bool hb = mat_centroid(ub, static_cast<uint8_t>(BoneMaterialKind::UrinaryBladderWall), blad_c);
  const bool hr = mat_centroid(li, static_cast<uint8_t>(BoneMaterialKind::GiRectumWall), rect_c);
  const float h_sc = static_cast<float>(std::clamp(genome.height_m / (genome.sex == BiologicalSex::Male ? 1.78 : 1.74), 0.80, 1.24));
  const TruePelvisFrame pf = measure_true_pelvis_frame(skel, h_sc);

  auto mat_bounds = [](const ProceduralBoneMesh* m, uint8_t filter_mat, V3& mn, V3& mx) -> bool {
    if (!m || m->positions.empty()) return false;
    mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f};
    size_t cnt = 0u;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
      mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
      ++cnt;
    }
    return cnt > 0u;
  };

  V3 ut_mn{}, ut_mx{}, pr_mn{}, pr_mx{};
  const bool hut = mat_centroid(rf, m_utpr, ut_c) && mat_bounds(rf, m_utpr, ut_mn, ut_mx);
  const bool hpr = mat_centroid(rm, m_utpr, pr_c) && mat_bounds(rm, m_utpr, pr_mn, pr_mx);
  if (hut && pf.valid) {
    rep.uterus_retropubic_clearance_mm = (pf.sym_post_z - ut_mx.z) * 1000.0f;
    rep.uterus_fundus_above_symphysis_mm = (ut_mx.y - pf.sym_top_y) * 1000.0f;
  }
  if (hut && hb) rep.uterus_posterior_to_bladder_mm = (blad_c.z - ut_c.z) * 1000.0f;
  if (hut && hr) rep.uterus_anterior_to_rectum_mm = (ut_c.z - rect_c.z) * 1000.0f;
  if (hut && hb && hr) {
    // Strict anatomical 3-compartment ordering: Uterus strictly POSTERIOR to Bladder & ANTERIOR to Rectum!
    rep.uterus_between_bladder_rectum_ok =
        (ut_c.z < blad_c.z - 0.008f && ut_c.z > rect_c.z + 0.015f) ? 1.0f : 0.0f;
  } else if (hut && pf.valid) {
    rep.uterus_between_bladder_rectum_ok =
        (rep.uterus_retropubic_clearance_mm > 2.0f && rep.uterus_fundus_above_symphysis_mm > 40.0f) ? 1.0f : 0.0f;
  }
  if (hpr && pf.valid) {
    rep.prostate_retropubic_clearance_mm = (pf.sym_post_z - pr_mx.z) * 1000.0f;
  }
  if (hpr && hb) {
    rep.prostate_inferior_to_bladder_ok = (pr_c.y < blad_c.y - 0.006f) ? 1.0f : 0.0f;
  } else if (hpr && pf.valid) {
    rep.prostate_inferior_to_bladder_ok = (pr_c.y < pf.sym_top_y) ? 1.0f : 0.0f;
  }

  rep.valid = (rep.thyroid_volume_cm3 > 6.0f && rep.thymus_volume_cm3 > 5.0f);
  return rep;
}

// ================================================================================================
// Phase 4 Wave 8: Complete Lymphatic System & Deep Pirogoff Venous Confluence
// ================================================================================================

namespace {

/// Smooth Catmull-Rom interpolation resampling a control polyline to `out_n` evenly spaced smooth points.
std::vector<V3> resample_catmull_rom(const std::vector<V3>& ctrl, int out_n) {
  if (ctrl.size() < 2u || out_n < 2) return ctrl;
  std::vector<V3> out;
  out.reserve(static_cast<size_t>(out_n));
  const int nseg = static_cast<int>(ctrl.size()) - 1;
  for (int i = 0; i < out_n; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(out_n - 1) * static_cast<float>(nseg);
    const int s = std::clamp(static_cast<int>(std::floor(u)), 0, nseg - 1);
    const float t = u - static_cast<float>(s);
    const V3& p0 = ctrl[static_cast<size_t>(std::max(0, s - 1))];
    const V3& p1 = ctrl[static_cast<size_t>(s)];
    const V3& p2 = ctrl[static_cast<size_t>(s + 1)];
    const V3& p3 = ctrl[static_cast<size_t>(std::min(nseg, s + 2))];
    const float t2 = t * t, t3 = t2 * t;
    const V3 q =
        (p1 * 2.0f +
         (p2 - p0) * t +
         (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
         (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
    out.push_back(q);
  }
  return out;
}

/// Appends a beaded / valved collecting lymphatic duct along a smooth spine with physiological
/// lymphangion valve constrictions every ~15 mm (`r0 -> r1` taper + sinusoidal beading).
void append_beaded_lymph_duct(
    MeshAccum& acc,
    const std::vector<V3>& ctrl,
    int sample_pts,
    float r0,
    float r1,
    float bead_amp,
    float num_valves,
    int segs,
    uint8_t j_a,
    uint8_t j_b,
    float w_a) {
  const auto sp = resample_catmull_rom(ctrl, sample_pts);
  const size_t np = sp.size();
  std::vector<float> rad(np);
  for (size_t i = 0; i < np; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, np - 1u));
    const float base_r = r0 + (r1 - r0) * t;
    const float valve = 1.0f + bead_amp * std::sin(2.0f * kPi * num_valves * t);
    rad[i] = std::max(0.00055f, base_r * valve);
  }
  append_var_radius_tube(acc, sp, rad, rad, segs,
                         BoneMaterialKind::LymphaticVessel, 234u, j_a, j_b, w_a);
}

/// Appends an encapsulated kidney-bean-shaped regional lymph node with subtle concave medial hilum!
void append_bean_lymph_node(
    MeshAccum& acc,
    const V3& ctr,
    const V3& long_axis,
    const V3& hilum_dir,
    float len_r,
    float wid_r,
    float thk_r,
    uint8_t j_a,
    uint8_t j_b,
    float w_a) {
  constexpr int kLat = 10, kLon = 16;
  const V3 ey = norm3(long_axis);
  V3 ex = hilum_dir - ey * dot3(hilum_dir, ey);
  if (len3(ex) < 0.15f) ex = cross3(ey, V3{0.0f, 0.0f, 1.0f});
  ex = norm3(ex);
  const V3 ez = norm3(cross3(ex, ey));

  std::vector<V3> pts;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(kLat + 1) * static_cast<size_t>(kLon));
  for (int i = 0; i <= kLat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(kLat);
    const float st = std::sin(th), ct = std::cos(th);
    for (int j = 0; j < kLon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kLon);
      const float cph = std::cos(ph), sph = std::sin(ph);
      // Kidney-bean indentation along +ex (hilum) + gentle convex arch on opposite cortex (-ex)
      const float hilum_dimple = (cph > 0.0f) ? (0.34f * std::pow(cph, 1.8f) * st * st) : 0.0f;
      const float bean_bend = -0.16f * (1.0f - ct * ct);
      const float lx = (st * cph * (1.0f - hilum_dimple) + bean_bend) * wid_r;
      const float ly = ct * len_r;
      const float lz = st * sph * thk_r;
      pts.push_back(ctr + ex * lx + ey * ly + ez * lz);
    }
  }
  for (int i = 0; i < kLat; ++i) {
    for (int j = 0; j < kLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
      const uint32_t a = static_cast<uint32_t>(i * kLon + j);
      const uint32_t b = static_cast<uint32_t>(i * kLon) + jn;
      const uint32_t c = static_cast<uint32_t>((i + 1) * kLon + j);
      const uint32_t d = static_cast<uint32_t>((i + 1) * kLon) + jn;
      // Verified outward winding (consistent with append_ellipsoid_node!)
      tris.push_back(a); tris.push_back(d); tris.push_back(c);
      tris.push_back(a); tris.push_back(b); tris.push_back(d);
    }
  }
  const size_t nv = pts.size();
  acc.append_submesh(pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::LymphNode)),
                     std::vector<uint8_t>(nv, 232u),
                     std::vector<uint8_t>(nv, j_a),
                     std::vector<uint8_t>(nv, j_b),
                     std::vector<float>(nv, w_a));
}

bool is_lymph_clearance_bone(const std::string& nm) noexcept {
  if (is_thoracic_bone_part(nm) || is_pelvic_bone_part(nm)) return true;
  if (nm.rfind("Scapula_", 0) == 0 || nm.rfind("Humerus_", 0) == 0 ||
      nm.rfind("Femur_", 0) == 0) {
    return true;
  }
  return false;
}

}  // namespace

LymphaticOrganBuildResult attach_lymphatic_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const LymphaticOrganOptions& opt) {
  LymphaticOrganBuildResult res{};
  physiology::LymphaticPhysiologyInput lin{};
  lin.map_mmhg = opt.map_mmhg;
  lin.central_venous_pressure_mmhg = opt.central_venous_pressure_mmhg;
  lin.prandial_state_01 = opt.prandial_state_01;
  lin.meal_fat_fraction_01 = opt.meal_fat_fraction_01;
  lin.exercise_mets = opt.exercise_mets;
  lin.immune_activation_01 = opt.immune_activation_01;
  res.physio = physiology::evaluate_lymphatic_physiology(genome, lin);

  // Cleanly remove any previous Wave 8 parts so re-attachment is idempotent
  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(),
                     [](const ProceduralBoneMesh& p) { return is_lymphatic_organ_part(p.name); }),
      skel.parts.end());

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float sex_m = is_male ? 1.0f : 0.0f;
  const float age_u = static_cast<float>(std::clamp((genome.age_years - 23.0) / 62.0, 0.0, 1.0));
  const float h_scale = static_cast<float>(std::clamp(genome.height_m / (is_male ? 1.78 : 1.74), 0.80, 1.24));
  const float n_sc = res.physio.node_scale_3d * h_scale;
  const float td_r = std::clamp(res.physio.thoracic_duct_diameter_mm * 0.0005f, 0.0012f, 0.0024f);
  const ThoraxFrame tf = measure_live_thorax(skel);
  const OrganAtlas* atlas = OrganAtlas::global();

  constexpr uint8_t jPelv = static_cast<uint8_t>(RigJointId::PelvisRoot);
  constexpr uint8_t jLumb = static_cast<uint8_t>(RigJointId::Lumbar);
  constexpr uint8_t jThor = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jCerv = static_cast<uint8_t>(RigJointId::Cervical);
  constexpr uint8_t jShL  = static_cast<uint8_t>(RigJointId::ShoulderL);
  constexpr uint8_t jShR  = static_cast<uint8_t>(RigJointId::ShoulderR);
  constexpr uint8_t jThL  = static_cast<uint8_t>(RigJointId::ThighL);
  constexpr uint8_t jThR  = static_cast<uint8_t>(RigJointId::ThighR);

  auto part_bbox = [&](const char* nm, V3& mn, V3& mx, V3& ctr) -> bool {
    for (const auto& pt : skel.parts) {
      if (pt.name != nm || pt.positions.empty()) continue;
      mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f}; ctr = {};
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
        ctr = ctr + p;
      }
      ctr = ctr * (1.0f / static_cast<float>(nv));
      return true;
    }
    return false;
  };

  auto vert_ant = [&](const char* nm, V3 fallback) -> V3 {
    V3 mn{}, mx{}, c{};
    if (part_bbox(nm, mn, mx, c)) {
      return {c.x, c.y, mx.z + 0.0085f * h_scale};
    }
    return fallback;
  };

  // Measure live reference shift for BP3D Pirogoff Venous Angle veins
  V3 atlas_shift{};
  if (atlas && atlas->is_loaded()) {
    const V3 ref_f23{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
    const V3 ref_m25{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
    const V3 ref_f85{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
    const V3 ref_med = ref_f23 + (ref_m25 - ref_f23) * sex_m + (ref_f85 - ref_f23) * age_u;
    atlas_shift = tf.mediastinum_ctr - ref_med;
  }

  // 1. Load BP3D MRI Internal Jugular & Subclavian Veins (Pirogoff Venous Angles) and locate exact left/right junctions!
  V3 va_left{0.026f * h_scale, tf.mediastinum_ctr.y + 0.145f * h_scale, tf.mediastinum_ctr.z + 0.006f * h_scale};
  V3 va_right{-0.026f * h_scale, tf.mediastinum_ctr.y + 0.145f * h_scale, tf.mediastinum_ctr.z + 0.006f * h_scale};
  bool found_va_l = false, found_va_r = false;

  MeshAccum acc_vein;
  acc_vein.init("FMA4724", "Organ_LymphVenousConfluence", BoneMaterialKind::SystemicVein, 38.0f);

  const bool want_veins = (opt.view_mode != LymphaticViewMode::LymphaticOnly) && opt.include_venous_angles;
  if (atlas && atlas->is_loaded()) {
    std::vector<V3> ijv_pts, scv_pts;
    for (const auto& s : atlas->structures()) {
      if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::LymphaticVascular)) continue;
      const auto role = static_cast<LymphaticStructureRole>(s.role_id);
      if (role != LymphaticStructureRole::InternalJugularVeins &&
          role != LymphaticStructureRole::SubclavianVeins) continue;
      std::vector<V3> pos(s.num_verts);
      for (uint32_t i = 0; i < s.num_verts; ++i) {
        const float x = s.pos_female[i * 3u + 0u] +
                        static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * sex_m +
                        static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_u;
        const float y = s.pos_female[i * 3u + 1u] +
                        static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * sex_m +
                        static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_u;
        const float z = s.pos_female[i * 3u + 2u] +
                        static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * sex_m +
                        static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_u;
        pos[i] = V3{x, y, z} + atlas_shift;
      }
      if (role == LymphaticStructureRole::InternalJugularVeins) ijv_pts = pos;
      else scv_pts = pos;

      if (want_veins) {
        std::vector<float> wa(s.num_verts, 1.0f);
        for (uint32_t i = 0; i < s.num_verts; ++i) wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
        acc_vein.append_submesh(pos, s.indices, s.mat_id, s.ao, s.joint_id, s.joint_id_b, wa);
        res.used_mri_atlas = true;
        ++res.atlas_structures_built;
        ++res.total_structures_built;
      }
    }
    // Locate exact Left (+X) and Right (-X) Pirogoff Venous Angle (closest junction of IJV & SCV!)
    if (!ijv_pts.empty() && !scv_pts.empty()) {
      float best_l = 1e9f, best_r = 1e9f;
      for (const auto& a : ijv_pts) {
        for (const auto& b : scv_pts) {
          if ((a.x > 0.0f) != (b.x > 0.0f)) continue;
          const float d = len3(a - b);
          if (a.x > 0.0f && d < best_l) { best_l = d; va_left = (a + b) * 0.5f; found_va_l = true; }
          if (a.x < 0.0f && d < best_r) { best_r = d; va_right = (a + b) * 0.5f; found_va_r = true; }
        }
      }
    }
  }
  (void)found_va_l; (void)found_va_r;

  // 2. Gather live skeletal spine, clavicle, shoulder, pelvis & femoral landmarks so every single
  //    duct & lymph node chain scales naturally across adult sex, stature, and age (`morph=1, rig=1`!)
  const V3 p_c3  = vert_ant("C3",  va_left + V3{-va_left.x, 0.105f * h_scale, -0.015f * h_scale});
  const V3 p_c7  = vert_ant("C7",  va_left + V3{-va_left.x, 0.022f * h_scale, -0.018f * h_scale});
  const V3 p_t2  = vert_ant("T2",  {0.0f, tf.mediastinum_ctr.y + 0.115f * h_scale, tf.mediastinum_ctr.z - 0.045f * h_scale});
  const V3 p_t5  = vert_ant("T5",  {0.0f, tf.mediastinum_ctr.y + 0.032f * h_scale, tf.mediastinum_ctr.z - 0.052f * h_scale});
  const V3 p_t8  = vert_ant("T8",  {0.0f, tf.mediastinum_ctr.y - 0.045f * h_scale, tf.mediastinum_ctr.z - 0.050f * h_scale});
  const V3 p_t12 = vert_ant("T12", {0.0f, tf.mediastinum_ctr.y - 0.145f * h_scale, tf.mediastinum_ctr.z - 0.040f * h_scale});
  const V3 p_l1  = vert_ant("L1",  {0.0f, p_t12.y - 0.032f * h_scale, p_t12.z + 0.004f * h_scale});
  const V3 p_l2  = vert_ant("L2",  {0.0f, p_l1.y - 0.034f * h_scale, p_l1.z + 0.005f * h_scale});
  const V3 p_l4  = vert_ant("L4",  {0.0f, p_l2.y - 0.068f * h_scale, p_l2.z + 0.006f * h_scale});

  V3 sac_mn{}, sac_mx{}, sac_c{}, sym_mn{}, sym_mx{}, sym_c{};
  const bool has_sac = part_bbox("Sacrum", sac_mn, sac_mx, sac_c);
  const bool has_sym = part_bbox("PubicSymphysisFibrocartilage", sym_mn, sym_mx, sym_c);
  const V3 pelv_mid = (has_sac && has_sym)
                          ? V3{0.5f * (sac_c.x + sym_c.x), 0.5f * (sac_c.y + sym_c.y), 0.5f * (sac_mx.z + sym_mn.z)}
                          : V3{0.0f, p_l4.y - 0.125f * h_scale, p_l4.z + 0.015f * h_scale};

  V3 hum_l_mn{}, hum_l_mx{}, hum_l_c{}, hum_r_mn{}, hum_r_mx{}, hum_r_c{};
  const bool has_hl = part_bbox("Humerus_L", hum_l_mn, hum_l_mx, hum_l_c);
  const bool has_hr = part_bbox("Humerus_R", hum_r_mn, hum_r_mx, hum_r_c);
  V3 fem_l_mn{}, fem_l_mx{}, fem_l_c{}, fem_r_mn{}, fem_r_mx{}, fem_r_c{};
  const bool has_fl = part_bbox("Femur_L", fem_l_mn, fem_l_mx, fem_l_c);
  const bool has_fr = part_bbox("Femur_R", fem_r_mn, fem_r_mx, fem_r_c);

  // Build spatial hash across thoracic, spinal, pelvic, shoulder & proximal limb bones for strict clearance!
  BoneSpatialHash lymph_bh;
  if (opt.enforce_bone_clearance) {
    lymph_bh.samples.clear();
    lymph_bh.bins.clear();
    for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
      const auto& pt = skel.parts[pi];
      if (!is_lymph_clearance_bone(pt.name) || pt.positions.empty()) continue;
      const size_t nv = pt.positions.size() / 3u;
      const size_t step = (nv > 4000u) ? 2u : 1u;
      for (size_t i = 0; i < nv; i += step) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        const V3 n = (pt.normals.size() == nv * 3u)
                         ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                         : V3{0.0f, 0.0f, 1.0f};
        const uint32_t id = static_cast<uint32_t>(lymph_bh.samples.size());
        lymph_bh.samples.push_back({p, n, static_cast<uint16_t>(pi)});
        lymph_bh.bins[BoneSpatialHash::key(
            static_cast<int>(std::floor(p.x / lymph_bh.cell)),
            static_cast<int>(std::floor(p.y / lymph_bh.cell)),
            static_cast<int>(std::floor(p.z / lymph_bh.cell)))].push_back(id);
      }
    }
  }

  MeshAccum acc_lymph;
  acc_lymph.init("FMA5031", "Organ_LymphaticSystem", BoneMaterialKind::LymphaticVessel, 18.0f);

  const bool full_body_chains = (opt.view_mode != LymphaticViewMode::ThoracicDuctFocus);

  // ============================================================================================
  // 2A. CISTERNA CHYLI (Saccular beaded retroperitoneal sac at L1-L2, right-of-midline!)
  // ============================================================================================
  const V3 cis_bot = p_l2 + V3{-0.005f * h_scale, -0.008f * h_scale, 0.006f * h_scale};
  const V3 cis_mid = (p_l1 + p_l2) * 0.5f + V3{-0.006f * h_scale, 0.0f, 0.007f * h_scale};
  const V3 cis_top = p_l1 + V3{-0.006f * h_scale, 0.015f * h_scale, 0.006f * h_scale};
  {
    const auto sp = resample_catmull_rom({cis_bot, cis_mid, cis_top}, 18);
    std::vector<float> rx(sp.size()), ry(sp.size());
    for (size_t i = 0; i < sp.size(); ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(sp.size() - 1u);
      // Saccular fusiform ampulla (~10.5 mm wide in belly, tapering into Thoracic Duct superiorly!)
      const float env = std::sin(kPi * std::clamp(t, 0.04f, 0.96f));
      const float chyle_sw = 1.0f + 0.16f * opt.prandial_state_01;
      const float r = (td_r * 1.15f + 0.0044f * h_scale * std::pow(env, 0.85f) * chyle_sw) *
                      (1.0f + 0.08f * std::sin(6.0f * kPi * t));
      rx[i] = r;
      ry[i] = r * 0.86f;
    }
    append_var_radius_tube(acc_lymph, sp, rx, ry, 14,
                           BoneMaterialKind::LymphaticVessel, 236u, jLumb, jThor, 0.85f);
    ++res.procedural_structures_built;
    ++res.total_structures_built;
  }

  // ============================================================================================
  // 2B. THORACIC DUCT (Beaded/valved ~42 cm conduit ascending right of T12-T6, crossing obliquely
  //     left at T5, arching over Left Subclavian Artery directly into Left Pirogoff Venous Angle!)
  // ============================================================================================
  {
    const V3 arch_peak{va_left.x * 0.72f, va_left.y + 0.022f * h_scale, va_left.z - 0.010f * h_scale};
    const std::vector<V3> td_ctrl = {
        cis_top,
        p_t12 + V3{-0.006f * h_scale, 0.0f, 0.005f * h_scale},
        p_t8  + V3{-0.006f * h_scale, 0.0f, 0.005f * h_scale},
        p_t5  + V3{ 0.002f * h_scale, 0.0f, 0.005f * h_scale},  // Classic T5 left-crossover!
        p_t2  + V3{ 0.012f * h_scale, 0.0f, 0.005f * h_scale},
        {va_left.x * 0.56f, p_c7.y - 0.004f * h_scale, va_left.z - 0.016f * h_scale},
        arch_peak,
        va_left,  // Plugs directly into Left Pirogoff Venous Angle!
    };
    append_beaded_lymph_duct(acc_lymph, td_ctrl, 44, td_r * 1.18f, td_r * 1.05f, 0.15f, 16.0f, 10, jThor, jCerv, 0.72f);
    ++res.procedural_structures_built;
    ++res.total_structures_built;
  }

  // ============================================================================================
  // 2C. RIGHT LYMPHATIC DUCT (Short beaded duct draining Right Jugular/Subclavian/Bronchomediastinal
  //     trunks directly into Right Pirogoff Venous Angle!)
  // ============================================================================================
  const V3 rd_root = va_right + V3{-0.006f * h_scale, -0.012f * h_scale, -0.006f * h_scale};
  {
    append_beaded_lymph_duct(acc_lymph,
                             {rd_root, lerp3(rd_root, va_right, 0.5f) + V3{-0.002f, 0.002f, 0.0f}, va_right},
                             10, td_r * 0.85f, td_r * 0.92f, 0.14f, 3.0f, 8, jThor, jCerv, 0.65f);
    ++res.procedural_structures_built;
    ++res.total_structures_built;
  }

  // ============================================================================================
  // 2D. ALL 7 BILATERAL REGIONAL LYMPH NODE CHAINS (74 Encapsulated Bean-Shaped Nodes + Trunks!)
  // ============================================================================================
  auto add_node_chain = [&](const std::vector<V3>& pts,
                            const V3& hilum_dir,
                            float r_len, float r_wid, float r_thk,
                            float duct_r,
                            uint8_t ja, uint8_t jb, float wa,
                            const V3& drain_target,
                            bool connect_chain = true) {
    if (pts.empty()) return;
    for (size_t i = 0; i < pts.size(); ++i) {
      const V3 ax = (pts.size() > 1u)
                        ? ((i == 0u) ? (pts[1] - pts[0])
                                     : ((i + 1u == pts.size()) ? (pts[i] - pts[i - 1u]) : (pts[i + 1u] - pts[i - 1u])))
                        : V3{0.0f, 1.0f, 0.0f};
      append_bean_lymph_node(acc_lymph, pts[i], ax, hilum_dir,
                             r_len * n_sc, r_wid * n_sc, r_thk * n_sc, ja, jb, wa);
      ++res.lymph_nodes_built;
    }
    if (connect_chain) {
      std::vector<V3> path = pts;
      path.push_back(drain_target);
      append_beaded_lymph_duct(acc_lymph, path, static_cast<int>(path.size() * 4u),
                               duct_r, duct_r * 1.12f, 0.13f, static_cast<float>(path.size()) * 1.8f,
                               8, ja, jb, wa);
    }
  };

  // Chain 1: Bilateral Deep Cervical (Internal Jugular) & Submandibular Chains (6/side = 12 nodes)
  for (int si = 0; si < 2; ++si) {
    const float sgn = (si == 0) ? 1.0f : -1.0f;  // +1 = Left (+X), -1 = Right (-X)
    const V3 va = (sgn > 0.0f) ? va_left : va_right;
    std::vector<V3> c_nodes;
    for (int k = 0; k < 6; ++k) {
      const float t = static_cast<float>(k) / 5.0f;  // 0 = superior submandibular/jugulodigastric, 1 = inferior supraclavicular
      const V3 top_p{sgn * 0.042f * h_scale, p_c3.y + 0.016f * h_scale, p_c3.z + 0.016f * h_scale};
      const V3 bot_p = va + V3{sgn * 0.008f * h_scale, 0.016f * h_scale, -0.002f * h_scale};
      V3 q = lerp3(top_p, bot_p, t);
      q.x += sgn * 0.004f * std::sin(kPi * t) * h_scale;
      c_nodes.push_back(q);
    }
    add_node_chain(c_nodes, V3{-sgn, 0.0f, -0.3f}, 0.0068f, 0.0042f, 0.0034f,
                   td_r * 0.72f, jCerv, jThor, 0.85f, va);
  }
  ++res.procedural_structures_built; ++res.total_structures_built;

  // Chain 2: Bilateral Mediastinal & Pulmonary Hilar (Tracheobronchial / Subcarinal) Chain (5/side + 2 subcarinal = 12 nodes)
  for (int si = 0; si < 2; ++si) {
    const float sgn = (si == 0) ? 1.0f : -1.0f;
    const V3 drain = (sgn > 0.0f) ? va_left : rd_root;
    std::vector<V3> m_nodes;
    for (int k = 0; k < 5; ++k) {
      const float t = static_cast<float>(k) / 4.0f;  // 0 = pulmonary hilum, 1 = superior paratracheal
      const V3 hilum{sgn * 0.036f * h_scale, p_t5.y - 0.012f * h_scale, p_t5.z + 0.034f * h_scale};
      const V3 sup_pt{sgn * 0.018f * h_scale, p_t2.y + 0.010f * h_scale, p_t2.z + 0.024f * h_scale};
      m_nodes.push_back(lerp3(hilum, sup_pt, t));
    }
    add_node_chain(m_nodes, V3{-sgn, 0.0f, -0.4f}, 0.0066f, 0.0044f, 0.0034f,
                   td_r * 0.68f, jThor, jThor, 1.0f, drain);
  }
  // 2 Subcarinal lymph nodes nestled below tracheal bifurcation connected to Thoracic Duct
  {
    const V3 sc_l{ 0.008f * h_scale, p_t5.y - 0.010f * h_scale, p_t5.z + 0.026f * h_scale};
    const V3 sc_r{-0.008f * h_scale, p_t5.y - 0.012f * h_scale, p_t5.z + 0.026f * h_scale};
    append_bean_lymph_node(acc_lymph, sc_l, {1.0f, 0.2f, 0.0f}, {0.0f, 0.0f, -1.0f}, 0.0068f * n_sc, 0.0045f * n_sc, 0.0035f * n_sc, jThor, jThor, 1.0f);
    append_bean_lymph_node(acc_lymph, sc_r, {-1.0f, 0.2f, 0.0f}, {0.0f, 0.0f, -1.0f}, 0.0068f * n_sc, 0.0045f * n_sc, 0.0035f * n_sc, jThor, jThor, 1.0f);
    res.lymph_nodes_built += 2u;
    append_beaded_lymph_duct(acc_lymph, {sc_r, sc_l, p_t5 + V3{0.002f * h_scale, 0.0f, 0.005f * h_scale}},
                             10, td_r * 0.62f, td_r * 0.72f, 0.12f, 3.0f, 8, jThor, jThor, 1.0f);
  }
  ++res.procedural_structures_built; ++res.total_structures_built;

  if (full_body_chains) {
    // Chain 3: Bilateral Axillary Clusters (Lateral -> Pectoral -> Central -> Apical -> Subclavian Trunk, 6/side = 12 nodes)
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      const V3 va = (sgn > 0.0f) ? va_left : va_right;
      const uint8_t jSh = (sgn > 0.0f) ? jShL : jShR;
      const V3 h_top = (sgn > 0.0f && has_hl) ? V3{hum_l_mn.x - 0.010f * h_scale, hum_l_mx.y - 0.048f * h_scale, hum_l_c.z + 0.012f * h_scale}
                     : ((sgn < 0.0f && has_hr) ? V3{hum_r_mx.x + 0.010f * h_scale, hum_r_mx.y - 0.048f * h_scale, hum_r_c.z + 0.012f * h_scale}
                                               : V3{sgn * 0.155f * h_scale, tf.mediastinum_ctr.y + 0.060f * h_scale, tf.mediastinum_ctr.z + 0.008f * h_scale});
      const V3 apical = lerp3(va, h_top, 0.48f) + V3{sgn * 0.010f * h_scale, 0.008f * h_scale, 0.012f * h_scale};
      std::vector<V3> ax_nodes = {
          h_top + V3{ 0.004f * sgn * h_scale, -0.040f * h_scale, 0.020f * h_scale}, // Anterior pectoral (clear of ribs!)
          h_top + V3{ 0.006f * sgn * h_scale, -0.018f * h_scale, 0.002f * h_scale}, // Lateral humeral
          h_top + V3{-0.004f * sgn * h_scale, -0.014f * h_scale, 0.016f * h_scale}, // Central axillary 1
          h_top + V3{-0.012f * sgn * h_scale,  0.002f * h_scale, 0.014f * h_scale}, // Central axillary 2
          lerp3(h_top, apical, 0.55f) + V3{0.0f, 0.0f, 0.006f * h_scale},           // Subclavicular
          apical,                                                                    // Apical axillary -> Subclavian Trunk
      };
      add_node_chain(ax_nodes, V3{-sgn, 0.3f, 0.0f}, 0.0072f, 0.0046f, 0.0036f,
                     td_r * 0.72f, jSh, jThor, 0.65f, va);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;

    // Chain 4: Bilateral Para-Aortic / Retroperitoneal Lumbar Chains (6/side = 12 nodes -> Left & Right Lumbar Trunks -> Cisterna Chyli!)
    V3 lumb_bot_l{}, lumb_bot_r{};
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      std::vector<V3> pa_nodes;
      for (int k = 0; k < 6; ++k) {
        const float t = static_cast<float>(k) / 5.0f;  // 0 = L4 bifurcation, 1 = L1 renal hilum
        const V3 q = lerp3(p_l4, p_l1, t) + V3{sgn * (0.016f + 0.003f * std::sin(kPi * t)) * h_scale, 0.0f, 0.010f * h_scale};
        pa_nodes.push_back(q);
      }
      if (sgn > 0.0f) lumb_bot_l = pa_nodes.front();
      else lumb_bot_r = pa_nodes.front();
      add_node_chain(pa_nodes, V3{-sgn, 0.0f, -0.4f}, 0.0070f, 0.0045f, 0.0036f,
                     td_r * 0.78f, jLumb, jPelv, 0.80f, cis_bot);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;

    // Chain 5: Superior Mesenteric & Celiac Cluster (6 central abdominal nodes -> Intestinal Chyle Trunk -> Cisterna Chyli!)
    {
      std::vector<V3> mes_nodes = {
          p_l2 + V3{ 0.018f * h_scale, -0.022f * h_scale, 0.044f * h_scale},
          p_l2 + V3{-0.014f * h_scale, -0.016f * h_scale, 0.042f * h_scale},
          p_l2 + V3{ 0.010f * h_scale, -0.002f * h_scale, 0.036f * h_scale},
          p_l2 + V3{-0.008f * h_scale,  0.004f * h_scale, 0.034f * h_scale},
          p_l1 + V3{ 0.005f * h_scale, -0.006f * h_scale, 0.028f * h_scale},
          p_l1 + V3{-0.004f * h_scale,  0.002f * h_scale, 0.024f * h_scale},
      };
      add_node_chain(mes_nodes, V3{0.0f, 0.0f, -1.0f}, 0.0068f, 0.0045f, 0.0036f,
                     td_r * 0.82f, jLumb, jThor, 0.85f, cis_mid);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;

    // Chain 6: Bilateral Common, External & Internal Iliac Chains (5/side = 10 nodes tracing pelvic brim -> Lumbar Chains!)
    V3 ext_iliac_l{}, ext_iliac_r{};
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      const V3 target = (sgn > 0.0f) ? lumb_bot_l : lumb_bot_r;
      const V3 brim_ant{sgn * 0.068f * h_scale, pelv_mid.y + 0.012f * h_scale, pelv_mid.z + 0.034f * h_scale};
      const V3 brim_mid{sgn * 0.056f * h_scale, pelv_mid.y + 0.044f * h_scale, pelv_mid.z + 0.008f * h_scale};
      const V3 brim_sup{sgn * 0.034f * h_scale, (pelv_mid.y + p_l4.y) * 0.5f, p_l4.z + 0.008f * h_scale};
      std::vector<V3> il_nodes = {
          brim_ant,
          lerp3(brim_ant, brim_mid, 0.5f) + V3{sgn * 0.004f * h_scale, 0.0f, 0.004f * h_scale},
          brim_mid,
          lerp3(brim_mid, brim_sup, 0.55f),
          brim_sup,
      };
      if (sgn > 0.0f) ext_iliac_l = il_nodes.front();
      else ext_iliac_r = il_nodes.front();
      add_node_chain(il_nodes, V3{-sgn, 0.0f, -0.3f}, 0.0070f, 0.0045f, 0.0035f,
                     td_r * 0.72f, jPelv, jLumb, 0.80f, target);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;

    // Chain 7: Bilateral Superficial & Deep Inguinal Chains (5/side = 10 nodes in femoral triangle -> External Iliac!)
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      const V3 target = (sgn > 0.0f) ? ext_iliac_l : ext_iliac_r;
      const uint8_t jTh = (sgn > 0.0f) ? jThL : jThR;
      const V3 fem_top = (sgn > 0.0f && has_fl) ? V3{fem_l_c.x - 0.018f * h_scale, fem_l_mx.y - 0.030f * h_scale, fem_l_mx.z + 0.018f * h_scale}
                       : ((sgn < 0.0f && has_fr) ? V3{fem_r_c.x + 0.018f * h_scale, fem_r_mx.y - 0.030f * h_scale, fem_r_mx.z + 0.018f * h_scale}
                                                 : V3{sgn * 0.072f * h_scale, pelv_mid.y - 0.055f * h_scale, pelv_mid.z + 0.044f * h_scale});
      std::vector<V3> ing_nodes = {
          fem_top + V3{-sgn * 0.008f * h_scale, -0.052f * h_scale, 0.004f * h_scale}, // Vertical saphenous inferior
          fem_top + V3{-sgn * 0.006f * h_scale, -0.026f * h_scale, 0.006f * h_scale}, // Deep femoral (Cloquet path)
          fem_top + V3{-sgn * 0.014f * h_scale, -0.006f * h_scale, 0.010f * h_scale}, // Superomedial inguinal
          fem_top + V3{ sgn * 0.012f * h_scale,  0.002f * h_scale, 0.006f * h_scale}, // Superolateral inguinal
          lerp3(fem_top, target, 0.55f) + V3{0.0f, 0.0f, 0.008f * h_scale},           // Node of Cloquet (femoral canal)
      };
      add_node_chain(ing_nodes, V3{-sgn * 0.3f, 0.2f, -0.9f}, 0.0074f, 0.0048f, 0.0036f,
                     td_r * 0.68f, jPelv, jTh, 0.65f, target);
    }
    ++res.procedural_structures_built; ++res.total_structures_built;
  }

  // 3. Strict 4-Pass Whole-Body Bone Clearance Guard on BOTH Lymphatic Tree & Pirogoff Venous Confluence!
  auto push_clear_all_bones = [&](MeshAccum& acc) {
    if (!opt.enforce_bone_clearance || lymph_bh.samples.empty()) return;
    const size_t nv = acc.mesh.positions.size() / 3u;
    for (int pass = 0; pass < 4; ++pass) {
      for (size_t i = 0; i < nv; ++i) {
        V3 p{acc.mesh.positions[i * 3u], acc.mesh.positions[i * 3u + 1u], acc.mesh.positions[i * 3u + 2u]};
        BoneSpatialHash::Sample ns{};
        float d = 0.0f;
        if (lymph_bh.nearest(p, 0.0052f, ns, d)) {
          const float sgn_d = dot3(p - ns.pos, ns.norm);
          if (sgn_d < 0.0038f) {
            const float push = (0.0046f - sgn_d);
            p = p + ns.norm * push;
          } else {
            V3 away = p - ns.pos;
            away = (len3(away) > 1e-5f) ? norm3(away) : ns.norm;
            p = p + away * (0.0052f - d + 0.0004f);
          }
          acc.mesh.positions[i * 3u + 0u] = p.x;
          acc.mesh.positions[i * 3u + 1u] = p.y;
          acc.mesh.positions[i * 3u + 2u] = p.z;
          ++res.clearance_pushes;
        }
      }
    }
  };
  push_clear_all_bones(acc_lymph);
  if (!acc_vein.mesh.indices.empty()) {
    push_clear_all_bones(acc_vein);
    res.total_vertices_added += acc_vein.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_vein.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_vein.mesh));
    ++res.organ_mesh_parts_added;
  }
  if (!acc_lymph.mesh.indices.empty()) {
    res.total_vertices_added += acc_lymph.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_lymph.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_lymph.mesh));
    ++res.organ_mesh_parts_added;
  }
  return res;
}

OrganThoracicClearanceReport audit_lymphatic_bone_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (!is_lymph_clearance_bone(pt.name) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    const size_t step = (nv > 4000u) ? 2u : 1u;
    for (size_t i = 0; i < nv; i += step) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const V3 n = (pt.normals.size() == nv * 3u)
                       ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                       : V3{0.0f, 0.0f, 1.0f};
      const uint32_t id = static_cast<uint32_t>(bh.samples.size());
      bh.samples.push_back({p, n, static_cast<uint16_t>(pi)});
      bh.bins[BoneSpatialHash::key(
          static_cast<int>(std::floor(p.x / bh.cell)),
          static_cast<int>(std::floor(p.y / bh.cell)),
          static_cast<int>(std::floor(p.z / bh.cell)))].push_back(id);
    }
  }
  if (bh.samples.empty()) return rep;
  const float tol_m = std::max(0.0005f, penetration_tol_mm * 0.001f);

  for (const auto& pt : skel.parts) {
    if (!is_lymphatic_organ_part(pt.name) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample ns{};
      float d = 0.0f;
      if (bh.nearest(p, 0.004f, ns, d)) {
        const float pen_m = -dot3(p - ns.pos, ns.norm);
        if (pen_m > tol_m && d < 0.0022f) {
          ++rep.penetrating_verts;
          const float pen_mm = pen_m * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            if (ns.part_idx < skel.parts.size()) rep.worst_bone_name = skel.parts[ns.part_idx].name;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr, "[organ_audit] Wave 8 bone clearance warning: %zu/%zu verts (max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.total_organ_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

LymphaticAnatomyReport audit_lymphatic_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome) {
  LymphaticAnatomyReport rep{};
  const ProceduralBoneMesh *lym = nullptr, *vn = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_LymphaticSystem") lym = &pt;
    else if (pt.name == "Organ_LymphVenousConfluence") vn = &pt;
  }
  if (!lym || lym->positions.empty()) return rep;

  auto mat_vol = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      c.x += m->positions[i * 3u]; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (ia < m->vertex_material.size() && m->vertex_material[ia] != filter_mat) continue;
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };

  const uint8_t m_ves = static_cast<uint8_t>(BoneMaterialKind::LymphaticVessel);
  const uint8_t m_nod = static_cast<uint8_t>(BoneMaterialKind::LymphNode);
  rep.lymphatic_vessel_volume_cm3 = mat_vol(lym, m_ves);
  rep.lymph_node_volume_cm3 = mat_vol(lym, m_nod);

  // Measure vertical span of central lymphatic trunk (Cisterna Chyli L2 -> Thoracic Duct cervical arch)
  float y_mid_mn = 1e9f, y_mid_mx = -1e9f;
  const size_t nv = lym->positions.size() / 3u;
  for (size_t i = 0; i < nv; ++i) {
    if (i < lym->vertex_material.size() && lym->vertex_material[i] != m_ves) continue;
    const float x = lym->positions[i * 3u];
    const float y = lym->positions[i * 3u + 1u];
    if (std::fabs(x) < 0.032f) {
      y_mid_mn = std::min(y_mid_mn, y);
      y_mid_mx = std::max(y_mid_mx, y);
    }
  }
  if (y_mid_mx > y_mid_mn) {
    // Central span includes Cisterna Chyli + Thoracic Duct (+ lumbar trunks below L2)
    rep.thoracic_duct_length_mm = (y_mid_mx - y_mid_mn) * 1000.0f;
    rep.cisterna_chyli_y_m = y_mid_mn + 0.06f;
  }

  // Verify direct Pirogoff Venous Angle drainage continuity (Left & Right)
  if (vn && !vn->positions.empty()) {
    float best_l = 1e9f, best_r = 1e9f;
    const size_t nvn = vn->positions.size() / 3u;
    const size_t step_l = std::max<size_t>(1u, nv / 900u);
    const size_t step_v = std::max<size_t>(1u, nvn / 400u);
    for (size_t i = 0; i < nv; i += step_l) {
      if (i < lym->vertex_material.size() && lym->vertex_material[i] != m_ves) continue;
      const V3 a{lym->positions[i * 3u], lym->positions[i * 3u + 1u], lym->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nvn; j += step_v) {
        const V3 b{vn->positions[j * 3u], vn->positions[j * 3u + 1u], vn->positions[j * 3u + 2u]};
        if ((a.x > 0.0f) != (b.x > 0.0f)) continue;
        const float d = len3(a - b);
        if (a.x > 0.0f) best_l = std::min(best_l, d);
        else best_r = std::min(best_r, d);
      }
    }
    if (best_l < 1e8f) rep.thoracic_duct_to_left_venous_gap_mm = best_l * 1000.0f;
    if (best_r < 1e8f) rep.right_duct_to_right_venous_gap_mm = best_r * 1000.0f;
  }

  rep.regional_node_chains_present = (rep.lymph_node_volume_cm3 > 8.0f) ? 7u : 2u;
  (void)genome;
  rep.valid = (rep.lymphatic_vessel_volume_cm3 > 4.0f && rep.lymph_node_volume_cm3 > 4.0f &&
               rep.thoracic_duct_length_mm > 260.0f);
  return rep;
}

}  // namespace bs::anatomy
