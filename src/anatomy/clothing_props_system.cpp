// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/clothing_props_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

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
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
  return t * t * (3.0f - 2.0f * t);
}

inline std::string to_lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

// ============================================================================================
// Clean 3D Geometric Primitive Builders for Structured Collars, Lapels, Boots & Character Props
// ============================================================================================

void push_vert(
    ProceduralBoneMesh& dst,
    const V3& p,
    const V3& n,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01 = 0.90f) {
  dst.positions.push_back(p.x);
  dst.positions.push_back(p.y);
  dst.positions.push_back(p.z);
  const V3 nn = norm3(n);
  dst.normals.push_back(nn.x);
  dst.normals.push_back(nn.y);
  dst.normals.push_back(nn.z);
  dst.vertex_material.push_back(mat);
  dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_01 * 255.0f), 60L, 252L)));
  dst.vertex_joint_id.push_back(joint_id);
  dst.vertex_joint_id_b.push_back(joint_id);
  dst.vertex_joint_w_a.push_back(1.0f);
}

void emit_box(
    ProceduralBoneMesh& dst,
    const V3& ctr,
    const V3& ax_x,
    const V3& ax_y,
    const V3& ax_z,
    const V3& half_ext,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01 = 0.88f) {
  const V3 ux = norm3(ax_x), uy = norm3(ax_y), uz = norm3(ax_z);
  const std::array<std::array<float, 3>, 6> f_nrm{{
      {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
  }};
  const std::array<std::array<std::array<float, 3>, 4>, 6> f_pts{{
      {{{1, -1, -1}, {1, 1, -1}, {1, 1, 1}, {1, -1, 1}}},
      {{{-1, -1, 1}, {-1, 1, 1}, {-1, 1, -1}, {-1, -1, -1}}},
      {{{-1, 1, -1}, {-1, 1, 1}, {1, 1, 1}, {1, 1, -1}}},
      {{{-1, -1, 1}, {-1, -1, -1}, {1, -1, -1}, {1, -1, 1}}},
      {{{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}}},
      {{{1, -1, -1}, {-1, -1, -1}, {-1, 1, -1}, {1, 1, -1}}},
  }};
  for (size_t fi = 0; fi < 6u; ++fi) {
    const V3 n = ux * f_nrm[fi][0] + uy * f_nrm[fi][1] + uz * f_nrm[fi][2];
    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (size_t ci = 0; ci < 4u; ++ci) {
      const V3 p = ctr + ux * (f_pts[fi][ci][0] * half_ext.x) +
                   uy * (f_pts[fi][ci][1] * half_ext.y) +
                   uz * (f_pts[fi][ci][2] * half_ext.z);
      push_vert(dst, p, n, mat, joint_id, ao_01);
    }
    dst.indices.push_back(vb); dst.indices.push_back(vb + 1u); dst.indices.push_back(vb + 2u);
    dst.indices.push_back(vb); dst.indices.push_back(vb + 2u); dst.indices.push_back(vb + 3u);
  }
}

void emit_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float radius_x,
    float radius_y,
    int sides,
    bool closed_loop,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01 = 0.88f) {
  const size_t n = spine.size();
  if (n < 2u || sides < 3) return;
  std::vector<V3> tang(n);
  for (size_t i = 0; i < n; ++i) {
    if (closed_loop) {
      tang[i] = norm3(spine[(i + 1u) % n] - spine[(i + n - 1u) % n]);
    } else {
      tang[i] = norm3((i == 0u) ? (spine[1] - spine[0])
                                : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u])));
    }
  }
  V3 ref = (std::fabs(tang[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tang[0], ref));
  V3 e2 = norm3(cross3(tang[0], e1));

  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0; i < n; ++i) {
    if (i > 0u) {
      V3 p1 = e1 - tang[i] * dot3(e1, tang[i]);
      if (len3(p1) > 1e-5f) {
        e1 = norm3(p1);
        e2 = norm3(cross3(tang[i], e1));
      }
    }
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float ca = std::cos(ang), sa = std::sin(ang);
      const V3 p = spine[i] + e1 * (ca * radius_x) + e2 * (sa * radius_y);
      const V3 nrm = norm3(e1 * (ca / std::max(1e-5f, radius_x)) + e2 * (sa / std::max(1e-5f, radius_y)));
      push_vert(dst, p, nrm, mat, joint_id, ao_01);
    }
  }
  const size_t segs = closed_loop ? n : (n - 1u);
  for (size_t i = 0; i < segs; ++i) {
    const uint32_t r0 = vb + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t r1 = vb + static_cast<uint32_t>(((i + 1u) % n) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      dst.indices.push_back(r0 + static_cast<uint32_t>(s));
      dst.indices.push_back(r1 + static_cast<uint32_t>(s));
      dst.indices.push_back(r1 + sn);
      dst.indices.push_back(r0 + static_cast<uint32_t>(s));
      dst.indices.push_back(r1 + sn);
      dst.indices.push_back(r0 + sn);
    }
  }
}

void emit_cylinder(
    ProceduralBoneMesh& dst,
    const V3& p0,
    const V3& p1,
    float r0,
    float r1,
    int sides,
    bool cap_ends,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01 = 0.88f) {
  const V3 ax = norm3(p1 - p0);
  V3 ref = (std::fabs(ax.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 e1 = norm3(cross3(ax, ref));
  const V3 e2 = norm3(cross3(ax, e1));
  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int s = 0; s < sides; ++s) {
    const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
    const V3 rad = e1 * std::cos(ang) + e2 * std::sin(ang);
    push_vert(dst, p0 + rad * r0, rad, mat, joint_id, ao_01);
    push_vert(dst, p1 + rad * r1, rad, mat, joint_id, ao_01);
  }
  for (int s = 0; s < sides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
    const uint32_t a0 = vb + static_cast<uint32_t>(s * 2);
    const uint32_t a1 = a0 + 1u;
    const uint32_t b0 = vb + sn * 2u;
    const uint32_t b1 = b0 + 1u;
    dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
    dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
  }
  if (cap_ends) {
    const uint32_t c0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, p0, ax * -1.0f, mat, joint_id, ao_01 * 0.92f);
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      push_vert(dst, p0 + (e1 * std::cos(ang) + e2 * std::sin(ang)) * r0, ax * -1.0f, mat, joint_id, ao_01 * 0.92f);
    }
    for (int s = 0; s < sides; ++s) {
      dst.indices.push_back(c0);
      dst.indices.push_back(c0 + 1u + static_cast<uint32_t>((s + 1) % sides));
      dst.indices.push_back(c0 + 1u + static_cast<uint32_t>(s));
    }
    const uint32_t c1 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, p1, ax, mat, joint_id, ao_01);
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      push_vert(dst, p1 + (e1 * std::cos(ang) + e2 * std::sin(ang)) * r1, ax, mat, joint_id, ao_01);
    }
    for (int s = 0; s < sides; ++s) {
      dst.indices.push_back(c1);
      dst.indices.push_back(c1 + 1u + static_cast<uint32_t>(s));
      dst.indices.push_back(c1 + 1u + static_cast<uint32_t>((s + 1) % sides));
    }
  }
}

/// Emits a sculpted eyeglasses assembly (tortoiseshell OR thin wire rims + optical lenses + bridge + temple arms)
/// locked accurately onto live `eye_l`, `eye_r`, and `nose_tip` landmarks!
void emit_eyeglasses(
    ProceduralBoneMesh& dst,
    const V3& eye_l,
    const V3& eye_r,
    float h_scale,
    bool tortoiseshell_thick,
    bool include_neck_cord) {
  const float r_lens = (tortoiseshell_thick ? 0.0205f : 0.0195f) * h_scale;
  const float r_rim = (tortoiseshell_thick ? 0.0023f : 0.0010f) * h_scale;
  const uint8_t frame_mat = tortoiseshell_thick
                                ? static_cast<uint8_t>(BoneMaterialKind::GearLeather)
                                : static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const float z_plane = 0.5f * (eye_l.z + eye_r.z) + 0.0235f * h_scale;
  const float ey = 0.5f * (eye_l.y + eye_r.y) - 0.001f * h_scale;
  const float ex = 0.5f * (std::fabs(eye_l.x) + std::fabs(eye_r.x));

  for (float sx : {1.0f, -1.0f}) {
    const V3 ctr{sx * ex, ey, z_plane};
    std::vector<V3> ring;
    constexpr int kSeg = 24;
    ring.reserve(kSeg);
    for (int i = 0; i < kSeg; ++i) {
      const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kSeg);
      const float rx = r_lens * 1.12f;
      const float ry = r_lens * (tortoiseshell_thick ? 0.88f : 0.94f);
      // Slight subtle wrap curvature around temple
      const float dz = -0.0022f * h_scale * std::pow(std::cos(a), 2.0f);
      ring.push_back({ctr.x + std::cos(a) * rx, ctr.y + std::sin(a) * ry, ctr.z + dz});
    }
    emit_tube(dst, ring, r_rim, r_rim * 0.85f, 8, true, frame_mat, 4u, 0.88f);

    // True curved optical meniscus eyeglass lens (`GearOpticalLens` 196, rendered transparently in Pass 2T
    // with IOR 1.52 Fresnel + subtle emerald-cyan anti-reflective glint -> eyes stay 90%+ crystal clear!)
    {
      constexpr int kLR = 3;
      const uint32_t l_ctr = static_cast<uint32_t>(dst.positions.size() / 3u);
      const float rx = r_lens * 1.05f;
      const float ry = r_lens * (tortoiseshell_thick ? 0.82f : 0.88f);
      const float bulge = 0.0024f * h_scale;
      push_vert(dst, {ctr.x, ctr.y, ctr.z + bulge}, {0.0f, 0.0f, 1.0f},
                static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.98f);
      for (int ir = 1; ir <= kLR; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kLR);
        for (int i = 0; i < kSeg; ++i) {
          const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kSeg);
          const float ca = std::cos(a), sa = std::sin(a);
          const float dz = bulge * (1.0f - fr * fr) - 0.0020f * h_scale * fr * fr * ca * ca;
          const V3 p{ctr.x + ca * rx * fr, ctr.y + sa * ry * fr, ctr.z + dz};
          const V3 nl = norm3({ca * 0.14f * fr, sa * 0.14f * fr, 1.0f});
          push_vert(dst, p, nl, static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.96f);
        }
      }
      for (int i = 0; i < kSeg; ++i) {
        dst.indices.push_back(l_ctr);
        dst.indices.push_back(l_ctr + 1u + static_cast<uint32_t>(i));
        dst.indices.push_back(l_ctr + 1u + static_cast<uint32_t>((i + 1) % kSeg));
      }
      for (int ir = 0; ir + 1 < kLR; ++ir) {
        const uint32_t r0 = l_ctr + 1u + static_cast<uint32_t>(ir * kSeg);
        const uint32_t r1 = r0 + static_cast<uint32_t>(kSeg);
        for (int i = 0; i < kSeg; ++i) {
          const uint32_t sn = static_cast<uint32_t>((i + 1) % kSeg);
          dst.indices.push_back(r0 + static_cast<uint32_t>(i));
          dst.indices.push_back(r1 + static_cast<uint32_t>(i));
          dst.indices.push_back(r1 + sn);
          dst.indices.push_back(r0 + static_cast<uint32_t>(i));
          dst.indices.push_back(r1 + sn);
          dst.indices.push_back(r0 + sn);
        }
      }
    }

    // Temple arm sweeping cleanly back over the superior auricle!
    const V3 t0{ctr.x + sx * r_lens * 1.12f, ey + 0.003f * h_scale, z_plane - 0.001f * h_scale};
    const V3 t1{sx * 0.075f * h_scale, ey + 0.005f * h_scale, z_plane - 0.055f * h_scale};
    const V3 t2{sx * 0.077f * h_scale, ey + 0.002f * h_scale, z_plane - 0.098f * h_scale};
    const V3 t3{sx * 0.075f * h_scale, ey - 0.018f * h_scale, z_plane - 0.114f * h_scale};
    emit_tube(dst, {t0, t1, t2, t3}, r_rim * 0.82f, r_rim * 0.95f, 6, false, frame_mat, 4u, 0.84f);

    // Optional neck cord hanging cleanly from temple tips (`#08 Dr. Engelhardt`)
    if (include_neck_cord) {
      std::vector<V3> cord;
      cord.push_back(t2);
      cord.push_back({sx * 0.068f * h_scale, ey - 0.065f * h_scale, z_plane - 0.090f * h_scale});
      cord.push_back({sx * 0.058f * h_scale, ey - 0.135f * h_scale, z_plane - 0.072f * h_scale});
      emit_tube(dst, cord, 0.0011f * h_scale, 0.0011f * h_scale, 5, false,
                static_cast<uint8_t>(BoneMaterialKind::GearLeather), 3u, 0.78f);
    }
  }

  // Nasal bridge arch connecting left & right rims cleanly over nasal dorsum
  std::vector<V3> bridge;
  for (int i = 0; i <= 8; ++i) {
    const float u = static_cast<float>(i) / 8.0f;
    const float x = (-ex + r_lens * 1.05f) + u * (2.0f * (ex - r_lens * 1.05f));
    const float arch = std::sin(u * kPi) * 0.0042f * h_scale;
    bridge.push_back({x, ey + 0.0025f * h_scale + arch, z_plane + 0.0015f * h_scale});
  }
  emit_tube(dst, bridge, r_rim * 0.9f, r_rim * 0.9f, 6, false, frame_mat, 4u, 0.88f);
}

// ============================================================================================
// Body-Conformal Draped Garment Extractor (XPBD-Style Relaxation + Bust/Crotch Bridging + Hems!)
// ============================================================================================

struct SkinSubstrate {
  std::vector<V3> pos;
  std::vector<V3> nrm;
  std::vector<uint8_t> jid_a;
  std::vector<uint8_t> jid_b;
  std::vector<float> jw_a;
  std::vector<uint8_t> is_torso;  // 1=Torso, 0=Limbs
  std::vector<uint32_t> tris;
};

SkinSubstrate merge_skin_substrate(const ProceduralSkeleton& skel) {
  SkinSubstrate sub{};
  // Weld coincident shoulder & hip boundary vertices between `Skin_IntegumentTorso` and `Skin_IntegumentLimbs`
  // into ONE topologically continuous manifold graph so Laplacian cloth smoothing NEVER tears open shoulder/hip gaps!
  std::unordered_map<int64_t, uint32_t> welded_idx;
  welded_idx.reserve(16000u);
  auto quant_weld = [](const V3& p) -> int64_t {
    const int64_t ix = static_cast<int64_t>(std::llround(p.x * 600.0f)) + 100000;  // ~1.6 mm weld grid
    const int64_t iy = static_cast<int64_t>(std::llround(p.y * 600.0f)) + 100000;
    const int64_t iz = static_cast<int64_t>(std::llround(p.z * 600.0f)) + 100000;
    return ((ix & 0x1FFFFFLL) << 42) | ((iy & 0x1FFFFFLL) << 21) | (iz & 0x1FFFFFLL);
  };
  auto append = [&](const ProceduralBoneMesh* m, uint8_t tor_flag) {
    if (!m || m->positions.empty() || m->indices.empty()) return;
    const size_t nv = m->positions.size() / 3u;
    std::vector<uint32_t> local_map(nv, 0u);
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      const V3 n = (m->normals.size() == m->positions.size())
                       ? norm3({m->normals[i * 3u], m->normals[i * 3u + 1u], m->normals[i * 3u + 2u]})
                       : V3{0.0f, 1.0f, 0.0f};
      const int64_t key = quant_weld(p);
      auto it = welded_idx.find(key);
      if (it != welded_idx.end()) {
        const uint32_t dst_i = it->second;
        sub.nrm[dst_i] = sub.nrm[dst_i] + n;
        local_map[i] = dst_i;
      } else {
        const uint32_t dst_i = static_cast<uint32_t>(sub.pos.size());
        welded_idx.emplace(key, dst_i);
        sub.pos.push_back(p);
        sub.nrm.push_back(n);
        sub.jid_a.push_back(i < m->vertex_joint_id.size() ? m->vertex_joint_id[i] : 2u);
        sub.jid_b.push_back(i < m->vertex_joint_id_b.size() ? m->vertex_joint_id_b[i] : 2u);
        sub.jw_a.push_back(i < m->vertex_joint_w_a.size() ? m->vertex_joint_w_a[i] : 1.0f);
        sub.is_torso.push_back(tor_flag);
        local_map[i] = dst_i;
      }
    }
    for (size_t t = 0; t + 2u < m->indices.size(); t += 3u) {
      const uint32_t a = local_map[m->indices[t]];
      const uint32_t b = local_map[m->indices[t + 1u]];
      const uint32_t c = local_map[m->indices[t + 2u]];
      if (a == b || b == c || c == a) continue;
      sub.tris.push_back(a);
      sub.tris.push_back(b);
      sub.tris.push_back(c);
    }
  };
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentTorso") append(&p, 1u);
    else if (p.name == "Skin_IntegumentLimbs") append(&p, 0u);
  }
  for (auto& n : sub.nrm) n = norm3(n);

  // Stage 4.7 (v116) Smooth Garment Under-Substrate (Taubin volume-preserving chest/abdomen smoothing):
  // Erases small protruding nipple/areola bumps and navel dimples from the garment reference surface so
  // tailored shirts, scrubs, coats & vests NEVER print twin nipple dents onto fabric!
  {
    const size_t snv = sub.pos.size();
    std::vector<std::vector<uint32_t>> s_adj(snv);
    for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
      const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
      s_adj[a].push_back(b); s_adj[a].push_back(c);
      s_adj[b].push_back(a); s_adj[b].push_back(c);
      s_adj[c].push_back(a); s_adj[c].push_back(b);
    }
    float ymin_s = 1e9f, ymax_s = -1e9f;
    for (const auto& p : sub.pos) { ymin_s = std::min(ymin_s, p.y); ymax_s = std::max(ymax_s, p.y); }
    const float h_est = std::max(0.8f, (ymax_s - ymin_s) / 0.88f);
    for (int it = 0; it < 16; ++it) {
      // First 10 positive Laplacian passes over anterior chest flatten protruding nipple/areola peaks cleanly;
      // final 6 Taubin passes smooth abdominal & sternal contour without shrinking torso volume!
      const float lam = (it < 10) ? 0.42f : (((it & 1) == 0) ? 0.44f : -0.43f);
      auto nxt = sub.pos;
      for (size_t i = 0; i < snv; ++i) {
        if (sub.is_torso[i] == 0u || s_adj[i].empty()) continue;
        const float yh = sub.pos[i].y / h_est;
        if (yh < 0.88f || yh > 1.42f || sub.pos[i].z < 0.01f) continue;
        if (it < 10 && (yh < 1.10f || yh > 1.38f || std::fabs(sub.pos[i].x) > 0.165f * h_est)) continue;
        V3 avg{};
        for (uint32_t nb : s_adj[i]) avg = avg + sub.pos[nb];
        avg = avg * (1.0f / static_cast<float>(s_adj[i].size()));
        nxt[i] = sub.pos[i] + (avg - sub.pos[i]) * lam;
      }
      sub.pos.swap(nxt);
    }
    std::vector<V3> n_acc(snv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
      const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
      const V3 fn = cross3(sub.pos[b] - sub.pos[a], sub.pos[c] - sub.pos[a]);
      n_acc[a] = n_acc[a] + fn; n_acc[b] = n_acc[b] + fn; n_acc[c] = n_acc[c] + fn;
    }
    for (size_t i = 0; i < snv; ++i) {
      if (len3(n_acc[i]) > 1e-7f) sub.nrm[i] = norm3(n_acc[i]);
    }
  }
  return sub;
}

struct GarmentSpec {
  float y_bottom_h = 0.90f;      // Hem height in normalized (y / h_scale) meters
  float y_top_h = 1.46f;         // Collar/shoulder top height
  float sleeve_min_y_h = 0.85f;  // Lowest sleeve height (e.g. 0.85 long, 1.08 rolled, 1.24 short, 2.0 sleeveless!)
  bool is_lower_garment = false; // Trousers/jeans mode (bridges crotch & hangs down legs)
  bool open_front = false;       // Open jacket/coat/cardigan/vest with split anterior lapels
  float front_gap_m = 0.042f;    // Half-gap between left & right lapels on open front
  bool v_neck = false;           // V-neck scrub or waistcoat cut
  float v_neck_depth_m = 0.055f;
  float offset_m = 0.008f;       // Minimum radial fabric clearance above live skin
  float chest_bridge_01 = 0.72f; // 0=form-fitting, 1=flat coat bridge across bust/sternum concavity
  float waist_flare_m = 0.014f;  // Natural gravity flare below ribcage/hips
  float hem_flare_m = 0.018f;    // Skirt/coat hem looseness
  float fold_amp_m = 0.0022f;    // Soft vertical gravity drape ripples
  int smooth_iters = 5;
  uint8_t primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
  uint8_t sleeve_mat = 0u;       // Optional distinct sleeve material (e.g. Hannah olive thermal sleeves under white scrub!)
  float sleeve_split_y_h = 0.0f; // Below this height on arms, switch to `sleeve_mat` if != 0
  bool yellow_hv_stripes = false; // Nico Becker faded-yellow outer-sleeve high-voltage safety stripes!
  bool apron_bib_cut = false;    // Anna Hartmann Tafel front canvas apron bib + waist wrap
  bool high_collar_extrude = false;
  float collar_height_m = 0.048f;
  uint8_t collar_mat = 0u;
};

void append_draped_garment(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    const GarmentSpec& gs,
    float h_scale) {
  const size_t snv = sub.pos.size();
  if (snv == 0u || sub.tris.empty()) return;

  // Precompute max anterior chest Z per horizontal Y slice + downward gravity hang curtain so coats,
  // aprons, vests & scrubs hang straight under gravity from chest/bust instead of vacuum-clinging underneath!
  constexpr int kBins = 40;
  std::array<float, kBins> chest_z_max{};
  chest_z_max.fill(-1.0f);
  for (size_t i = 0; i < snv; ++i) {
    const float yh = sub.pos[i].y / h_scale;
    if (yh < 0.85f || yh > 1.48f) continue;
    if (std::fabs(sub.pos[i].x) > 0.14f * h_scale || sub.pos[i].z < 0.02f * h_scale) continue;
    const int bi = std::clamp(static_cast<int>((yh - 0.85f) / 0.63f * static_cast<float>(kBins)), 0, kBins - 1);
    chest_z_max[static_cast<size_t>(bi)] = std::max(chest_z_max[static_cast<size_t>(bi)], sub.pos[i].z);
  }
  for (int b = 1; b + 1 < kBins; ++b) {
    if (chest_z_max[static_cast<size_t>(b)] < 0.0f) {
      chest_z_max[static_cast<size_t>(b)] = 0.5f * (chest_z_max[static_cast<size_t>(b - 1)] + chest_z_max[static_cast<size_t>(b + 1)]);
    }
  }
  std::array<float, kBins> hang_z = chest_z_max;
  for (int b = kBins - 2; b >= 0; --b) {
    const float yh_b = 0.85f + (static_cast<float>(b) + 0.5f) / static_cast<float>(kBins) * 0.63f;
    if (yh_b < 1.32f) {
      hang_z[static_cast<size_t>(b)] = std::max(hang_z[static_cast<size_t>(b)], hang_z[static_cast<size_t>(b + 1)] * 0.996f);
    }
  }

  // Exact joint-based arm/leg classifier: NEVER misclassifies wide female hips (`y=0.73..0.85, |x|>0.145`) as arms!
  auto is_arm_vert = [&](size_t si) -> bool {
    const uint8_t j = sub.jid_a[si];
    if (j >= 8u && j <= 13u) return true;   // UpperArmL/R, ForearmL/R, HandL/R
    if (j >= 14u && j <= 19u) return false; // ThighL/R, LowerLegL/R, FootL/R (NEVER arms!)
    const float yh = sub.pos[si].y / h_scale;
    const float axh = std::fabs(sub.pos[si].x) / h_scale;
    return (sub.is_torso[si] == 0u && yh > 0.94f && axh > 0.145f);
  };
  auto is_leg_vert = [&](size_t si) -> bool {
    const uint8_t j = sub.jid_a[si];
    if (j >= 14u && j <= 19u) return true;
    return (sub.is_torso[si] == 0u && (sub.pos[si].y / h_scale) <= 0.88f);
  };

  auto keep_vertex = [&](size_t i) -> bool {
    const V3& p = sub.pos[i];
    const float yh = p.y / h_scale;
    const float axh = std::fabs(p.x) / h_scale;
    const float zh = p.z / h_scale;
    const bool is_arm = is_arm_vert(i);
    const bool is_leg = is_leg_vert(i);

    if (gs.is_lower_garment) {
      if (is_arm) return false;
      if (yh > gs.y_top_h || yh < gs.y_bottom_h) return false;
      return true;
    }

    // Upper-body garments
    if (gs.apron_bib_cut) {
      if (is_arm) return false;
      if (yh < gs.y_bottom_h || yh > 1.37f) return false;
      // Above waist: rectangular front bib (`z > 0.01, |x| < 0.135`); below waist: full front & side wrap!
      if (yh > 1.03f) {
        return (zh > 0.015f && axh < 0.135f);
      }
      return (zh > -0.095f);
    }

    if (is_arm) {
      if (yh < gs.sleeve_min_y_h || yh > gs.y_top_h) return false;
      return true;
    }
    if (is_leg && gs.y_bottom_h > 0.82f) return false;
    if (yh < gs.y_bottom_h || yh > gs.y_top_h) return false;

    // Neckline opening (anterior throat cutout + optional V-neck)
    const float neck_cut_y = (zh > 0.0f) ? (1.445f - (gs.v_neck ? gs.v_neck_depth_m * (1.0f - clamp01(axh / 0.088f)) : 0.018f * (1.0f - clamp01(axh / 0.075f))))
                                         : 1.485f;
    if (yh > neck_cut_y && axh < 0.088f) return false;

    // Open-front jacket/coat/cardigan/vest central split
    if (gs.open_front && zh > 0.02f) {
      const float gap_h = gs.front_gap_m * (0.65f + 0.55f * smoothstep01(1.38f, 0.90f, yh));
      if (axh < gap_h) return false;
    }
    return true;
  };

  std::vector<uint8_t> v_keep(snv, 0u);
  for (size_t i = 0; i < snv; ++i) {
    v_keep[i] = keep_vertex(i) ? 1u : 0u;
  }

  std::vector<int32_t> remap(snv, -1);
  std::vector<uint32_t> src_ids;
  std::vector<uint32_t> local_tris;
  for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
    const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
    if (!v_keep[a] || !v_keep[b] || !v_keep[c]) continue;
    auto add_v = [&](uint32_t si) -> uint32_t {
      if (remap[si] >= 0) return static_cast<uint32_t>(remap[si]);
      const uint32_t ni = static_cast<uint32_t>(src_ids.size());
      remap[si] = static_cast<int32_t>(ni);
      src_ids.push_back(si);
      return ni;
    };
    local_tris.push_back(add_v(a));
    local_tris.push_back(add_v(b));
    local_tris.push_back(add_v(c));
  }
  const size_t lnv = src_ids.size();
  if (lnv < 24u || local_tris.empty()) return;

  // Initial draped displacement over live skin with bust/waist/crotch bridging!
  std::vector<V3> base_p(lnv), base_n(lnv), cur_p(lnv);
  for (size_t li = 0; li < lnv; ++li) {
    const uint32_t si = src_ids[li];
    const V3 p0 = sub.pos[si];
    const V3 n0 = sub.nrm[si];
    base_p[li] = p0;
    base_n[li] = n0;

    const float yh = p0.y / h_scale;
    const float axh = std::fabs(p0.x) / h_scale;
    const float zh = p0.z / h_scale;
    const bool is_arm = is_arm_vert(si);

    float off = gs.offset_m * h_scale;
    if (!gs.is_lower_garment && !is_arm) {
      // Natural waist & hem gravity flare so shirts/coats don't vacuum-seal to the lower abdomen!
      const float waist_w = std::exp(-std::pow((yh - 1.03f) / 0.10f, 2.0f));
      const float hem_w = 1.0f - smoothstep01(gs.y_bottom_h, gs.y_bottom_h + 0.18f, yh);
      off += (gs.waist_flare_m * waist_w + gs.hem_flare_m * hem_w) * h_scale;
    } else if (gs.is_lower_garment) {
      // Relaxed trouser leg drape around calves & knees + gentle ankle cuff taper
      const float leg_w = 1.0f - smoothstep01(0.18f, 0.78f, yh);
      off += (0.006f + 0.008f * leg_w) * h_scale;
    }

    V3 q = p0 + n0 * off;

    // Bridge sternal/cleavage concavity + vertical gravity-hang curtain from chest/bust peak down to hem!
    if (!gs.is_lower_garment && !is_arm && gs.chest_bridge_01 > 0.05f &&
        yh > std::max(0.84f, gs.y_bottom_h) && yh < 1.40f && axh < 0.155f && zh > 0.02f) {
      const int bi = std::clamp(static_cast<int>((yh - 0.85f) / 0.63f * static_cast<float>(kBins)), 0, kBins - 1);
      const float hang_w = clamp01((gs.chest_bridge_01 - 0.52f) / 0.36f);
      const float z_ref = chest_z_max[static_cast<size_t>(bi)] * (1.0f - hang_w) +
                          hang_z[static_cast<size_t>(bi)] * hang_w;
      const float z_peak = z_ref + off;
      if (z_peak > q.z) {
        const float mid_w = 1.0f - smoothstep01(0.04f, 0.155f, axh);
        const float br_eff = std::max(gs.chest_bridge_01, 0.84f);
        q.z += (z_peak - q.z) * br_eff * mid_w;
      }
    }

    // Bridge crotch/perineal groove on trousers so jeans & cargo pants drape cleanly across the fly/inseam!
    if (gs.is_lower_garment && yh > 0.74f && yh < 0.94f && axh < 0.095f) {
      const float g_w = (1.0f - smoothstep01(0.02f, 0.095f, axh)) *
                        smoothstep01(0.74f, 0.82f, yh) * (1.0f - smoothstep01(0.86f, 0.94f, yh));
      q.y -= 0.012f * g_w * h_scale;
      q.z += (zh >= 0.0f ? 0.014f : -0.014f) * g_w * h_scale;
    }

    // Subtle organic cloth drape folds
    if (gs.fold_amp_m > 1e-5f) {
      const float ang = std::atan2(p0.x, p0.z + 0.001f);
      const float fold = (0.60f * std::sin(ang * 7.0f + yh * 10.0f) + 0.40f * std::cos(ang * 13.0f - yh * 16.0f)) *
                         gs.fold_amp_m * h_scale;
      q = q + n0 * std::max(0.0f, fold);
    }

    cur_p[li] = q;
  }

  // Build adjacency & detect open boundary edges (hems/collars/lapels) so cloth smoothing
  // erases nipple/navel/rib imprints cleanly WITHOUT shrinking or tearing open any garment edges!
  std::vector<std::vector<uint32_t>> adj(lnv);
  std::vector<uint64_t> b_edges;
  b_edges.reserve(local_tris.size());
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t a = local_tris[t], b = local_tris[t + 1u], c = local_tris[t + 2u];
    adj[a].push_back(b); adj[a].push_back(c);
    adj[b].push_back(a); adj[b].push_back(c);
    adj[c].push_back(a); adj[c].push_back(b);
    auto pe = [&](uint32_t u, uint32_t v) {
      const uint32_t mn = std::min(u, v), mx = std::max(u, v);
      b_edges.push_back((static_cast<uint64_t>(mn) << 32u) | static_cast<uint64_t>(mx));
    };
    pe(a, b); pe(b, c); pe(c, a);
  }
  std::sort(b_edges.begin(), b_edges.end());
  std::vector<uint8_t> is_open_edge(lnv, 0u);
  std::vector<std::vector<uint32_t>> b_adj(lnv);
  for (size_t e = 0; e < b_edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < b_edges.size() && b_edges[e2] == b_edges[e]) ++e2;
    if (e2 - e == 1u) {
      const uint32_t u = static_cast<uint32_t>(b_edges[e] >> 32u);
      const uint32_t v = static_cast<uint32_t>(b_edges[e] & 0xFFFFFFFFu);
      is_open_edge[u] = 1u;
      is_open_edge[v] = 1u;
      b_adj[u].push_back(v);
      b_adj[v].push_back(u);
    }
    e = e2;
  }

  // Stage 4.6 (v115) Analytical Boundary Edge Snapping & Tangential Chain Straightening:
  // Projects jagged triangle-staircase boundary vertices cleanly onto smooth tailored cut curves
  // (level hems, straight jacket lapels, crisp V-necks, clean sleeve cuffs & level waistbands)!
  const float min_clr = std::max(0.0042f, gs.offset_m * 0.78f) * h_scale;
  for (size_t li = 0; li < lnv; ++li) {
    if (!is_open_edge[li]) continue;
    const uint32_t si = src_ids[li];
    V3& p = cur_p[li];
    const float yh = p.y / h_scale;
    const float axh = std::fabs(p.x) / h_scale;
    const float zh = p.z / h_scale;
    const bool is_arm = is_arm_vert(si);
    const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;

    if (gs.is_lower_garment) {
      if (std::fabs(yh - gs.y_top_h) < 0.022f) p.y = gs.y_top_h * h_scale;
      else if (std::fabs(yh - gs.y_bottom_h) < 0.022f) p.y = gs.y_bottom_h * h_scale;
    } else if (gs.apron_bib_cut) {
      if (std::fabs(yh - gs.y_bottom_h) < 0.022f) p.y = gs.y_bottom_h * h_scale;
      else if (std::fabs(yh - 1.37f) < 0.022f) p.y = 1.37f * h_scale;
      else if (yh > 1.03f && std::fabs(axh - 0.135f) < 0.024f) p.x = sx * 0.135f * h_scale;
    } else {
      if (is_arm && std::fabs(yh - gs.sleeve_min_y_h) < 0.024f) {
        p.y = gs.sleeve_min_y_h * h_scale;
      } else if (!is_arm && std::fabs(yh - gs.y_bottom_h) < 0.024f) {
        p.y = gs.y_bottom_h * h_scale;
      } else if (!is_arm && gs.open_front && zh > 0.02f && yh < 1.40f && yh > gs.y_bottom_h + 0.014f) {
        const float gap_h = gs.front_gap_m * (0.65f + 0.55f * smoothstep01(1.38f, 0.90f, yh));
        if (std::fabs(axh - gap_h) < 0.028f) p.x = sx * gap_h * h_scale;
      } else if (!is_arm && yh > 1.31f && axh < 0.155f) {
        const float neck_cut_y = (zh > 0.0f)
                                     ? (1.445f - (gs.v_neck ? gs.v_neck_depth_m * (1.0f - clamp01(axh / 0.095f))
                                                            : 0.018f * (1.0f - clamp01(axh / 0.088f))))
                                     : 1.485f;
        if (std::fabs(yh - neck_cut_y) < 0.028f) p.y = neck_cut_y * h_scale;
      }
    }
    const float proj = dot3(p - base_p[li], base_n[li]);
    if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
  }
  for (int bit = 0; bit < 14; ++bit) {
    auto nxt = cur_p;
    for (size_t li = 0; li < lnv; ++li) {
      if (!is_open_edge[li] || b_adj[li].size() < 2u) continue;
      V3 bavg{};
      for (uint32_t nb : b_adj[li]) bavg = bavg + cur_p[nb];
      bavg = bavg * (1.0f / static_cast<float>(b_adj[li].size()));
      V3 p = cur_p[li] * 0.44f + bavg * 0.56f;
      const float proj = dot3(p - base_p[li], base_n[li]);
      if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
      nxt[li] = p;
    }
    cur_p.swap(nxt);
  }

  // Volume-preserving Taubin relaxation (lambda=+0.42 / mu=-0.43) so outer coats/aprons/vests NEVER shrink
  // inward into inner shirts/blouses (eliminates Anna apron/cardigan & Hannah vest Z-fighting 100%!)
  const int eff_iters = std::max(14, gs.smooth_iters * 2);
  for (int it = 0; it < eff_iters; ++it) {
    const float lam = ((it & 1) == 0) ? 0.42f : -0.43f;
    auto nxt = cur_p;
    for (size_t li = 0; li < lnv; ++li) {
      if (adj[li].empty() || is_open_edge[li]) continue;
      V3 avg{};
      for (uint32_t nb : adj[li]) avg = avg + cur_p[nb];
      avg = avg * (1.0f / static_cast<float>(adj[li].size()));
      V3 p = cur_p[li] + (avg - cur_p[li]) * lam;
      // Enforce strict radial clearance above live smooth substrate (zero inner-layer poke-through!)
      const float proj = dot3(p - base_p[li], base_n[li]);
      if (proj < min_clr) {
        p = p + base_n[li] * (min_clr - proj);
      }
      // Keep medial legs cleanly separated on trousers so left/right pant legs never cross x = 0!
      if (gs.is_lower_garment && base_p[li].y < 0.79f * h_scale) {
        if (base_p[li].x > 0.0f && p.x < 0.0015f * h_scale) p.x = 0.0015f * h_scale;
        if (base_p[li].x < 0.0f && p.x > -0.0015f * h_scale) p.x = -0.0015f * h_scale;
      }
      nxt[li] = p;
    }
    cur_p.swap(nxt);
  }

  // Compute crisp outward cloth normals
  std::vector<V3> n_acc(lnv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t a = local_tris[t], b = local_tris[t + 1u], c = local_tris[t + 2u];
    const V3 fn = cross3(cur_p[b] - cur_p[a], cur_p[c] - cur_p[a]);
    n_acc[a] = n_acc[a] + fn;
    n_acc[b] = n_acc[b] + fn;
    n_acc[c] = n_acc[c] + fn;
  }

  // Append cloth vertices & triangles into destination mesh
  const uint32_t dst_vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t li = 0; li < lnv; ++li) {
    const uint32_t si = src_ids[li];
    const float yh = base_p[li].y / h_scale;
    const float axh = std::fabs(base_p[li].x) / h_scale;
    const bool is_arm = is_arm_vert(si);

    uint8_t vmat = gs.primary_mat;
    if (gs.sleeve_mat != 0u && is_arm && yh < gs.sleeve_split_y_h) {
      vmat = gs.sleeve_mat;
    }
    if (gs.yellow_hv_stripes && is_arm && yh < 1.32f && yh > 0.90f &&
        ((yh > 1.18f && yh < 1.24f) || (yh > 0.96f && yh < 1.01f) || std::fabs(base_n[li].x) > 0.72f)) {
      vmat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
    }

    const V3 nn = norm3(n_acc[li]);
    dst.positions.push_back(cur_p[li].x);
    dst.positions.push_back(cur_p[li].y);
    dst.positions.push_back(cur_p[li].z);
    dst.normals.push_back(nn.x);
    dst.normals.push_back(nn.y);
    dst.normals.push_back(nn.z);
    dst.vertex_material.push_back(vmat);
    // Subtle fold & axilla ambient shading
    const float under_arm = (yh > 1.18f && yh < 1.34f && axh > 0.12f && axh < 0.21f) ? 0.14f : 0.0f;
    const float ao = clampf(0.92f - under_arm, 0.70f, 0.96f);
    dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao * 255.0f), 120L, 250L)));
    dst.vertex_joint_id.push_back(sub.jid_a[si]);
    dst.vertex_joint_id_b.push_back(sub.jid_b[si]);
    dst.vertex_joint_w_a.push_back(sub.jw_a[si]);
  }
  for (uint32_t idx : local_tris) {
    dst.indices.push_back(dst_vb + idx);
  }

  // Extrude solid thickened rim flange along every open hem/collar/lapel/cuff edge (zero paper-thin edges!)
  std::vector<uint64_t> edges;
  edges.reserve(local_tris.size());
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t tri[3] = {local_tris[t], local_tris[t + 1u], local_tris[t + 2u]};
    for (int e = 0; e < 3; ++e) {
      const uint32_t u = tri[e], v = tri[(e + 1) % 3];
      const uint32_t a = std::min(u, v), b = std::max(u, v);
      edges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
    }
  }
  std::sort(edges.begin(), edges.end());
  const float rim_in = std::min(0.0055f, gs.offset_m * 0.65f) * h_scale;
  for (size_t e = 0; e < edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
    if (e2 - e == 1u) {
      const uint32_t a = static_cast<uint32_t>(edges[e] >> 32u);
      const uint32_t b = static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu);
      const V3 pa = cur_p[a], pb = cur_p[b];
      const V3 na = norm3(n_acc[a]), nb = norm3(n_acc[b]);
      const V3 pa_in = pa - na * rim_in;
      const V3 pb_in = pb - nb * rim_in;
      const V3 edge_n = norm3(cross3(pb - pa, na));
      const uint8_t rmat = dst.vertex_material[dst_vb + a];
      const uint8_t jid = sub.jid_a[src_ids[a]];
      const uint32_t rv = static_cast<uint32_t>(dst.positions.size() / 3u);
      push_vert(dst, pa, edge_n, rmat, jid, 0.78f);
      push_vert(dst, pb, edge_n, rmat, jid, 0.78f);
      push_vert(dst, pb_in, edge_n, rmat, jid, 0.64f);
      push_vert(dst, pa_in, edge_n, rmat, jid, 0.64f);
      dst.indices.push_back(rv); dst.indices.push_back(rv + 1u); dst.indices.push_back(rv + 2u);
      dst.indices.push_back(rv); dst.indices.push_back(rv + 2u); dst.indices.push_back(rv + 3u);
    }
    e = e2;
  }

  // Stage 4.6 (v115) Tailored 3D Folded Jacket Lapels (open-front outerwear) & Center Placket/Zipper Welt (closed outerwear)!
  if (!gs.is_lower_garment && !gs.apron_bib_cut && gs.offset_m >= 0.014f) {
    const int kLP = 14;
    const float y_lo = std::max(gs.y_bottom_h + 0.02f, 0.88f);
    const float y_hi = 1.425f;
    if (gs.open_front) {
      for (float sx : {-1.0f, 1.0f}) {
        std::vector<V3> lapel;
        lapel.reserve(static_cast<size_t>(kLP + 1));
        for (int k = 0; k <= kLP; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kLP);
          const float yh = y_lo + (y_hi - y_lo) * u;
          const float gap_h = gs.front_gap_m * (0.65f + 0.55f * smoothstep01(1.38f, 0.90f, yh));
          const int bi = std::clamp(static_cast<int>((yh - 0.85f) / 0.63f * static_cast<float>(kBins)), 0, kBins - 1);
          const float z_surf = std::max(0.095f * h_scale, hang_z[static_cast<size_t>(bi)]) + (gs.offset_m + 0.0028f) * h_scale;
          lapel.push_back({sx * (gap_h + 0.006f) * h_scale, yh * h_scale, z_surf});
        }
        // Vertical tangent => e1 is along Z (depth), e2 is along X (width), so flat tailored lapel uses (3.6mm Z, 11.5mm X)!
        emit_tube(dst, lapel, 0.0036f * h_scale, 0.0115f * h_scale, 6, false, gs.primary_mat, 2u, 0.84f);
      }
    } else {
      // Crisp vertical front zipper/storm-flap placket + brushed metal pull on closed jackets/anoraks/hoodies!
      std::vector<V3> placket;
      placket.reserve(static_cast<size_t>(kLP + 1));
      for (int k = 0; k <= kLP; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kLP);
        const float yh = y_lo + (y_hi - y_lo) * u;
        const int bi = std::clamp(static_cast<int>((yh - 0.85f) / 0.63f * static_cast<float>(kBins)), 0, kBins - 1);
        const float z_surf = std::max(0.095f * h_scale, hang_z[static_cast<size_t>(bi)]) + (gs.offset_m + 0.0026f) * h_scale;
        placket.push_back({0.0f, yh * h_scale, z_surf});
      }
      emit_tube(dst, placket, 0.0030f * h_scale, 0.0095f * h_scale, 6, false, gs.primary_mat, 2u, 0.82f);
      const V3 zp = placket.back();
      emit_box(dst, zp + V3{0.0f, -0.010f * h_scale, 0.0035f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
               {0.0042f * h_scale, 0.0095f * h_scale, 0.0022f * h_scale},
               static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.94f);
    }
  }

  // Optional 3D raised standing collar / fleece roll / wool gaiter around the neck base!
  if (gs.high_collar_extrude) {
    const uint8_t cmat = (gs.collar_mat != 0u) ? gs.collar_mat : gs.primary_mat;
    const float y_c0 = 1.445f * h_scale;
    const float y_c1 = y_c0 + gs.collar_height_m * h_scale;
    const float r_x = 0.068f * h_scale;
    const float r_z = 0.066f * h_scale;
    const float z_c = -0.015f * h_scale;
    constexpr int kCS = 36;
    constexpr int kCR = 6;
    const uint32_t cvb = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (int r = 0; r <= kCR; ++r) {
      const float v = static_cast<float>(r) / static_cast<float>(kCR);
      const float y = y_c0 + (y_c1 - y_c0) * v;
      const float bulge = 1.0f + 0.14f * std::sin(v * kPi) + 0.08f * v;
      for (int s = 0; s <= kCS; ++s) {
        // Leave narrow front opening on open jackets; wrap 360 deg on high-collar windbreaker/gaiter!
        const float u = static_cast<float>(s) / static_cast<float>(kCS);
        const float a_min = gs.open_front ? (0.14f * kPi) : 0.0f;
        const float a_max = gs.open_front ? (1.86f * kPi) : (2.0f * kPi);
        const float ang = a_min + u * (a_max - a_min);
        const float px = std::sin(ang) * r_x * bulge;
        const float pz = z_c + std::cos(ang) * r_z * bulge;
        // Slightly lower front throat dip
        const float y_dip = -0.014f * h_scale * std::max(0.0f, std::cos(ang)) * (1.0f - 0.5f * v);
        const V3 nrm = norm3({std::sin(ang), 0.15f * (v - 0.5f), std::cos(ang)});
        push_vert(dst, {px, y + y_dip, pz}, nrm, cmat, 3u, 0.84f + 0.08f * v);
      }
    }
    const int stride = kCS + 1;
    for (int r = 0; r < kCR; ++r) {
      for (int s = 0; s < kCS; ++s) {
        const uint32_t a0 = cvb + static_cast<uint32_t>(r * stride + s);
        const uint32_t a1 = a0 + 1u;
        const uint32_t b0 = a0 + static_cast<uint32_t>(stride);
        const uint32_t b1 = b0 + 1u;
        dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
        dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
      }
    }
  }
}

/// Builds rugged sculpted 3D adult leather work/field boots around live `Skin_Feet` (or foot skeleton bounds)!
void emit_sculpted_boots(
    ProceduralBoneMesh& dst,
    const ProceduralSkeleton& skel,
    float h_scale,
    uint8_t upper_mat) {
  const ProceduralBoneMesh* feet = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_Feet" && !p.positions.empty()) { feet = &p; break; }
  }
  for (int side = 0; side < 2; ++side) {
    const float sx = (side == 0) ? 1.0f : -1.0f;
    const uint8_t j_foot = (side == 0) ? 18u : 19u;
    V3 fmin{1e9f, 1e9f, 1e9f}, fmax{-1e9f, -1e9f, -1e9f};
    if (feet) {
      const size_t fnv = feet->positions.size() / 3u;
      for (size_t i = 0; i < fnv; ++i) {
        const float x = feet->positions[i * 3u];
        if ((side == 0 && x < 0.0f) || (side == 1 && x >= 0.0f)) continue;
        fmin.x = std::min(fmin.x, x); fmax.x = std::max(fmax.x, x);
        fmin.y = std::min(fmin.y, feet->positions[i * 3u + 1u]); fmax.y = std::max(fmax.y, feet->positions[i * 3u + 1u]);
        fmin.z = std::min(fmin.z, feet->positions[i * 3u + 2u]); fmax.z = std::max(fmax.z, feet->positions[i * 3u + 2u]);
      }
    }
    if (fmin.x > 1e8f) {
      fmin = {sx > 0 ? 0.055f * h_scale : -0.145f * h_scale, 0.0f, -0.065f * h_scale};
      fmax = {sx > 0 ? 0.145f * h_scale : -0.055f * h_scale, 0.105f * h_scale, 0.175f * h_scale};
    }
    const float cx = 0.5f * (fmin.x + fmax.x);
    const float rx = std::max(0.048f * h_scale, 0.5f * (fmax.x - fmin.x) + 0.008f * h_scale);
    const float z0 = fmin.z - 0.010f * h_scale;
    const float z1 = fmax.z + 0.014f * h_scale;
    const float y_sole = 0.022f * h_scale;
    const float y_cuff = 0.148f * h_scale;

    // 1. Thick lugged rubber outsole (`ClothLayer2Trousers` dark charcoal rubber)
    emit_box(dst, {cx, y_sole * 0.5f, 0.5f * (z0 + z1)}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {rx * 1.05f, y_sole * 0.5f, 0.5f * (z1 - z0)},
             static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), j_foot, 0.72f);

    // 2. Contoured leather vamp & toe box covering forefoot smoothly
    constexpr int kR = 8, kS = 24;
    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (int r = 0; r <= kR; ++r) {
      const float v = static_cast<float>(r) / static_cast<float>(kR);
      const float y = y_sole + (y_cuff - y_sole) * v;
      // Smooth transition from long boot foot at bottom (`v=0`) to snug cylindrical ankle shaft (`v=1`)!
      const float z_f = z1 - (z1 - (z0 + 0.105f * h_scale)) * smoothstep01(0.18f, 0.56f, v);
      const float z_b = z0 + 0.008f * h_scale * v;
      const float zc = 0.5f * (z_f + z_b);
      const float rz = std::max(0.042f * h_scale, 0.5f * (z_f - z_b));
      const float rxl = rx * (1.02f - 0.14f * smoothstep01(0.35f, 0.90f, v));
      for (int s = 0; s < kS; ++s) {
        const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
        const float px = cx + std::cos(ang) * rxl;
        const float pz = zc + std::sin(ang) * rz;
        const V3 nrm = norm3({std::cos(ang) / rxl, 0.15f * v, std::sin(ang) / rz});
        push_vert(dst, {px, y, pz}, nrm, upper_mat, j_foot, 0.80f + 0.10f * v);
      }
    }
    for (int r = 0; r < kR; ++r) {
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        const uint32_t a0 = vb + static_cast<uint32_t>(r * kS + s);
        const uint32_t a1 = vb + static_cast<uint32_t>(r * kS) + sn;
        const uint32_t b0 = a0 + static_cast<uint32_t>(kS);
        const uint32_t b1 = a1 + static_cast<uint32_t>(kS);
        dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
        dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
      }
    }
    // Rounded front leather toe-cap dome
    const V3 toe_c{cx, y_sole + 0.022f * h_scale, z1 - 0.032f * h_scale};
    emit_cylinder(dst, toe_c - V3{0, 0, 0.030f * h_scale}, toe_c + V3{0, -0.005f * h_scale, 0.026f * h_scale},
                  rx * 0.96f, rx * 0.68f, 16, true, upper_mat, j_foot, 0.86f);
  }
}

/// Emits a sculpted leather utility belt + brushed metallic buckle around the live waist!
void emit_waist_belt(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    float h_scale,
    float y_belt_h,
    float clearance_m,
    bool cartridge_loops = false) {
  const float y_b = y_belt_h * h_scale;
  constexpr int kS = 40;
  std::array<float, kS> r_bin{};
  r_bin.fill(0.115f * h_scale);
  float z_ctr = 0.0f;
  size_t z_cnt = 0u;
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    if (std::fabs(sub.pos[i].y - y_b) < 0.030f * h_scale) {
      z_ctr += sub.pos[i].z;
      ++z_cnt;
    }
  }
  if (z_cnt > 0u) z_ctr /= static_cast<float>(z_cnt);
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    if (std::fabs(sub.pos[i].y - y_b) > 0.035f * h_scale) continue;
    const float dx = sub.pos[i].x;
    const float dz = sub.pos[i].z - z_ctr;
    const float r = std::hypot(dx, dz);
    const float a = std::atan2(dx, dz);
    const int bi = (static_cast<int>(std::floor((a + kPi) / (2.0f * kPi) * static_cast<float>(kS))) % kS + kS) % kS;
    r_bin[static_cast<size_t>(bi)] = std::max(r_bin[static_cast<size_t>(bi)], r);
  }
  // Smooth belt radius ring
  for (int p = 0; p < 3; ++p) {
    auto nxt = r_bin;
    for (int i = 0; i < kS; ++i) {
      nxt[static_cast<size_t>(i)] = 0.5f * r_bin[static_cast<size_t>(i)] +
                                    0.25f * r_bin[static_cast<size_t>((i + kS - 1) % kS)] +
                                    0.25f * r_bin[static_cast<size_t>((i + 1) % kS)];
    }
    r_bin = nxt;
  }

  std::vector<V3> ring;
  ring.reserve(kS);
  for (int i = 0; i < kS; ++i) {
    const float a = -kPi + (static_cast<float>(i) + 0.5f) / static_cast<float>(kS) * 2.0f * kPi;
    const float rr = r_bin[static_cast<size_t>(i)] + clearance_m * h_scale;
    ring.push_back({std::sin(a) * rr, y_b, z_ctr + std::cos(a) * rr});
  }
  emit_tube(dst, ring, 0.0045f * h_scale, 0.019f * h_scale, 8, true,
            static_cast<uint8_t>(BoneMaterialKind::GearLeather), 1u, 0.80f);

  // Metallic belt buckle right at anterior center (`a ~ 0`)
  const float r_front = r_bin[kS / 2] + (clearance_m + 0.0045f) * h_scale;
  emit_box(dst, {0.0f, y_b, z_ctr + r_front}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
           {0.024f * h_scale, 0.021f * h_scale, 0.0045f * h_scale},
           static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.92f);

  // Individual brass hunting cartridges on Maxim's cartridge belt!
  if (cartridge_loops) {
    for (int i = 0; i < kS; i += 2) {
      const float a = -kPi + (static_cast<float>(i) + 0.5f) / static_cast<float>(kS) * 2.0f * kPi;
      if (std::fabs(a) < 0.25f || std::fabs(a) > 1.85f) continue;
      const float rr = r_bin[static_cast<size_t>(i)] + (clearance_m + 0.0085f) * h_scale;
      const V3 cp{std::sin(a) * rr, y_b, z_ctr + std::cos(a) * rr};
      emit_cylinder(dst, cp - V3{0, 0.016f * h_scale, 0}, cp + V3{0, 0.022f * h_scale, 0},
                    0.0048f * h_scale, 0.0042f * h_scale, 8, true,
                    static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.90f);
    }
  }
}

}  // namespace

bool parse_outfit_preset(std::string_view name, CharacterOutfitPreset& out_preset) noexcept {
  const std::string s = to_lower_slug(name);
  if (s.empty() || s == "auto" || s == "full") { out_preset = CharacterOutfitPreset::AutoFromCharacter; return true; }
  if (s == "none" || s == "off") { out_preset = CharacterOutfitPreset::None; return true; }
  if (s == "lukas" || s == "lukas_weber" || s == "speaker") { out_preset = CharacterOutfitPreset::LukasCouncilCoat; return true; }
  if (s == "artjom" || s == "artjom_reichert" || s == "artjom_volkov" || s == "spindle") { out_preset = CharacterOutfitPreset::ArtjomMechanicVest; return true; }
  if (s == "kemal" || s == "kemal_keller" || s == "wrench") { out_preset = CharacterOutfitPreset::KemalGarageCoveralls; return true; }
  if (s == "marek" || s == "marek_schaefer" || s == "marek_nowak" || s == "ledger") { out_preset = CharacterOutfitPreset::MarekWarehouseQuilted; return true; }
  if (s == "anna" || s == "anna_hartmann" || s == "aunt_anna") { out_preset = CharacterOutfitPreset::AnnaTafelCardiganApron; return true; }
  if (s == "timur" || s == "timur_eckhardt" || s == "relay") { out_preset = CharacterOutfitPreset::TimurRadioHoodieRig; return true; }
  if (s == "hannah" || s == "hannah_moeller" || s == "stitch") { out_preset = CharacterOutfitPreset::HannahSurgeonScrubsVest; return true; }
  if (s == "doc" || s == "heinrich" || s == "heinrich_engelhardt") { out_preset = CharacterOutfitPreset::DocPhysicianCoatWaistcoat; return true; }
  if (s == "jonas" || s == "jonas_schilling" || s == "jonas_kaufmann" || s == "frost") { out_preset = CharacterOutfitPreset::JonasArcticParkaKnit; return true; }
  if (s == "maxim" || s == "maxim_walter" || s == "tracker") { out_preset = CharacterOutfitPreset::MaximHunterWaxedJacket; return true; }
  if (s == "nico" || s == "nico_becker" || s == "spark") { out_preset = CharacterOutfitPreset::NicoLinemanCopperJacket; return true; }
  if (s == "leon" || s == "leon_dietrich" || s == "gray" || s == "grey") { out_preset = CharacterOutfitPreset::LeonCharcoalAnorak; return true; }
  return false;
}

CharacterOutfitPreset default_outfit_for_character(CharacterGenotypePreset preset) noexcept {
  switch (preset) {
    case CharacterGenotypePreset::LukasWeber: return CharacterOutfitPreset::LukasCouncilCoat;
    case CharacterGenotypePreset::ArtjomReichert: return CharacterOutfitPreset::ArtjomMechanicVest;
    case CharacterGenotypePreset::KemalKeller: return CharacterOutfitPreset::KemalGarageCoveralls;
    case CharacterGenotypePreset::MarekSchaefer: return CharacterOutfitPreset::MarekWarehouseQuilted;
    case CharacterGenotypePreset::AnnaHartmann: return CharacterOutfitPreset::AnnaTafelCardiganApron;
    case CharacterGenotypePreset::TimurEckhardt: return CharacterOutfitPreset::TimurRadioHoodieRig;
    case CharacterGenotypePreset::HannahMoeller: return CharacterOutfitPreset::HannahSurgeonScrubsVest;
    case CharacterGenotypePreset::HeinrichEngelhardt: return CharacterOutfitPreset::DocPhysicianCoatWaistcoat;
    case CharacterGenotypePreset::JonasSchilling: return CharacterOutfitPreset::JonasArcticParkaKnit;
    case CharacterGenotypePreset::MaximWalter: return CharacterOutfitPreset::MaximHunterWaxedJacket;
    case CharacterGenotypePreset::NicoBecker: return CharacterOutfitPreset::NicoLinemanCopperJacket;
    case CharacterGenotypePreset::LeonDietrich: return CharacterOutfitPreset::LeonCharcoalAnorak;
    default: return CharacterOutfitPreset::HannahSurgeonScrubsVest;
  }
}

ClothShaderUniforms evaluate_cloth_shader_uniforms(CharacterOutfitPreset preset) noexcept {
  ClothShaderUniforms u{};
  switch (preset) {
    case CharacterOutfitPreset::LukasCouncilCoat:
      u.cloth_color0 = {0.032f, 0.048f, 0.092f, 0.30f};  // Dark-navy heavy wool jacket
      u.cloth_color1 = {0.26f, 0.27f, 0.29f, 0.72f};     // Heather-grey ribbed knit sweater
      u.cloth_color2 = {0.035f, 0.055f, 0.105f, 0.55f};  // Dark indigo denim jeans
      u.cloth_color3 = {0.16f, 0.34f, 0.14f, 0.25f};     // Green-gold Union council badge
      break;
    case CharacterOutfitPreset::ArtjomMechanicVest:
      u.cloth_color0 = {0.11f, 0.14f, 0.18f, 0.38f};     // Slate-blue mechanic work jacket
      u.cloth_color1 = {0.13f, 0.14f, 0.15f, 0.42f};     // Charcoal rolled-sleeve henley
      u.cloth_color2 = {0.08f, 0.09f, 0.10f, 0.50f};     // Dark work trousers
      u.cloth_color3 = {0.68f, 0.54f, 0.12f, 0.30f};     // Yellow wooden Zollstock accent
      u.cloth_pattern = {0.0f, 0.0f, 0.35f, 0.0f};
      break;
    case CharacterOutfitPreset::KemalGarageCoveralls:
      u.cloth_color0 = {0.09f, 0.10f, 0.11f, 0.45f};     // Dark-graphite waist-tied coveralls
      u.cloth_color1 = {0.19f, 0.20f, 0.14f, 0.28f};     // Faded olive mechanic T-shirt
      u.cloth_color2 = {0.08f, 0.09f, 0.10f, 0.55f};     // Oil-stained graphite coverall legs
      u.cloth_color3 = {0.42f, 0.09f, 0.08f, 0.30f};     // Faded red shop rag at hip
      u.cloth_pattern = {0.0f, 0.0f, 0.78f, 0.0f};       // Authentic garage oil-patina!
      break;
    case CharacterOutfitPreset::MarekWarehouseQuilted:
      u.cloth_color0 = {0.055f, 0.125f, 0.075f, 0.32f};  // Dark forest-green quilted utility vest
      u.cloth_color1 = {0.28f, 0.18f, 0.11f, 0.45f};     // Muted earth-tone plaid flannel
      u.cloth_color2 = {0.14f, 0.13f, 0.10f, 0.45f};     // Khaki-olive warehouse trousers
      u.cloth_color3 = {0.78f, 0.62f, 0.08f, 0.35f};     // Yellow carpenter's pencil
      u.cloth_pattern = {0.88f, 0.90f, 0.15f, 0.0f};     // Plaid flannel + diamond quilt!
      break;
    case CharacterOutfitPreset::AnnaTafelCardiganApron:
      u.cloth_color0 = {0.46f, 0.21f, 0.065f, 0.65f};    // Mustard-terracotta chunky knit cardigan
      u.cloth_color1 = {0.74f, 0.68f, 0.58f, 0.30f};     // Soft cream blouse
      u.cloth_color2 = {0.07f, 0.09f, 0.12f, 0.40f};     // Dark slate-navy trousers
      u.cloth_color3 = {0.16f, 0.18f, 0.20f, 0.42f};     // Slate-grey Tafel canvas apron & shawl
      u.cloth_pattern = {0.18f, 0.0f, 0.08f, 0.25f};
      break;
    case CharacterOutfitPreset::TimurRadioHoodieRig:
      u.cloth_color0 = {0.042f, 0.044f, 0.048f, 0.28f};  // Worn matte black hoodie
      u.cloth_color1 = {0.06f, 0.065f, 0.07f, 0.30f};    // Dark charcoal under-tee
      u.cloth_color2 = {0.07f, 0.075f, 0.08f, 0.45f};    // Dark tactical cargo trousers
      u.cloth_color3 = {0.18f, 0.20f, 0.15f, 0.40f};     // Olive-grey BaunaMesh chest rig pouches
      break;
    case CharacterOutfitPreset::HannahSurgeonScrubsVest:
      u.cloth_color0 = {0.035f, 0.055f, 0.105f, 0.34f};  // Navy surgical trauma utility vest
      u.cloth_color1 = {0.78f, 0.81f, 0.84f, 0.22f};     // Crisp white medical V-neck scrub top
      u.cloth_color2 = {0.065f, 0.085f, 0.115f, 0.45f};  // Dark navy clinical cargo trousers
      u.cloth_color3 = {0.34f, 0.58f, 0.78f, 0.48f};     // Pale-blue nitrile gloves + olive thermal sleeves
      break;
    case CharacterOutfitPreset::DocPhysicianCoatWaistcoat:
      u.cloth_color0 = {0.030f, 0.045f, 0.085f, 0.32f};  // Dark-navy tailored physician's coat
      u.cloth_color1 = {0.50f, 0.62f, 0.74f, 0.25f};     // Pale-blue dress shirt
      u.cloth_color2 = {0.055f, 0.060f, 0.072f, 0.40f};  // Charcoal tailored trousers
      u.cloth_color3 = {0.14f, 0.11f, 0.085f, 0.45f};    // Charcoal-brown herringbone tweed waistcoat
      u.cloth_pattern = {0.0f, 0.0f, 0.0f, 0.82f};       // Classic herringbone tweed pattern!
      break;
    case CharacterOutfitPreset::JonasArcticParkaKnit:
      u.cloth_color0 = {0.26f, 0.25f, 0.22f, 0.35f};     // Worn sand-grey arctic field parka
      u.cloth_color1 = {0.54f, 0.48f, 0.38f, 0.82f};     // Chunky oatmeal ribbed wool sweater
      u.cloth_color2 = {0.12f, 0.13f, 0.11f, 0.45f};     // Thermal olive-charcoal field trousers
      u.cloth_color3 = {0.68f, 0.63f, 0.52f, 0.65f};     // Thick cream sherpa fleece collar & canvas satchel
      break;
    case CharacterOutfitPreset::MaximHunterWaxedJacket:
      u.cloth_color0 = {0.10f, 0.125f, 0.068f, 0.68f};   // Matte olive waxed-cotton hunting jacket
      u.cloth_color1 = {0.065f, 0.070f, 0.062f, 0.65f};  // Dark charcoal wool neck gaiter & henley
      u.cloth_color2 = {0.09f, 0.10f, 0.075f, 0.48f};    // Forest field trousers
      u.cloth_color3 = {0.14f, 0.11f, 0.06f, 0.45f};     // Shoulder camo loops & leather cartridge trim
      u.cloth_pattern = {0.0f, 0.0f, 0.28f, 0.0f};
      break;
    case CharacterOutfitPreset::NicoLinemanCopperJacket:
      u.cloth_color0 = {0.11f, 0.12f, 0.11f, 0.62f};     // Weathered charcoal rubberized-canvas lineman jacket
      u.cloth_color1 = {0.08f, 0.085f, 0.09f, 0.35f};    // Dark workshop undershirt
      u.cloth_color2 = {0.085f, 0.090f, 0.085f, 0.50f};  // Insulated charcoal lineman trousers
      u.cloth_color3 = {0.72f, 0.62f, 0.10f, 0.55f};     // Faded yellow high-voltage safety stripes!
      u.cloth_pattern = {0.0f, 0.0f, 0.42f, 0.85f};
      break;
    case CharacterOutfitPreset::LeonCharcoalAnorak:
      u.cloth_color0 = {0.052f, 0.056f, 0.062f, 0.46f};  // Matte dark-charcoal high-collar windbreaker anorak
      u.cloth_color1 = {0.045f, 0.048f, 0.052f, 0.35f};  // Stealth charcoal inner collar
      u.cloth_color2 = {0.075f, 0.080f, 0.082f, 0.48f};  // Dark tactical cargo trousers
      u.cloth_color3 = {0.04f, 0.04f, 0.045f, 0.20f};    // Zero emblems — matte black hardware trim
      break;
    case CharacterOutfitPreset::AutoFromCharacter:
    case CharacterOutfitPreset::None:
      break;
  }
  return u;
}

ClothingBuildResult attach_clothing_and_props_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const ClothingBuildOptions& opt) {
  ClothingBuildResult res{};

  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Clothing_", 0) == 0;
  });

  CharacterOutfitPreset outfit = opt.outfit;
  if (outfit == CharacterOutfitPreset::AutoFromCharacter) {
    CharacterGenotypePreset cp{};
    if (parse_character_genotype_preset(genotype.preset_id, cp)) {
      outfit = default_outfit_for_character(cp);
    } else {
      outfit = (genome.sex == BiologicalSex::Male) ? CharacterOutfitPreset::LukasCouncilCoat
                                                   : CharacterOutfitPreset::HannahSurgeonScrubsVest;
    }
  }
  res.resolved_outfit = outfit;
  res.shader = evaluate_cloth_shader_uniforms(outfit);
  if (outfit == CharacterOutfitPreset::None) return res;

  const SkinSubstrate sub = merge_skin_substrate(skel);
  if (sub.pos.empty()) return res;

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);

  // Live face landmarks for precision glasses, goggles, headphones, stethoscope & pencil anchoring!
  V3 eye_l{0.031f * h_scale, 1.621f * h_scale, 0.051f * h_scale};
  V3 eye_r{-0.031f * h_scale, 1.621f * h_scale, 0.051f * h_scale};
  if (opt.has_live_face_landmarks) {
    eye_l = {opt.live_face_landmarks.eye_l[0], opt.live_face_landmarks.eye_l[1], opt.live_face_landmarks.eye_l[2]};
    eye_r = {opt.live_face_landmarks.eye_r[0], opt.live_face_landmarks.eye_r[1], opt.live_face_landmarks.eye_r[2]};
  }

  // ============================================================================================
  // 1. `Clothing_BaseLayer` — Inner Shirt / Scrub Top / Knit Sweater / Flannel / Henley
  // ============================================================================================
  if (opt.include_base_layer) {
    ProceduralBoneMesh base_mesh{};
    base_mesh.fma_id = "BS_CLOTH_BASE";
    base_mesh.name = "Clothing_BaseLayer";
    base_mesh.material = BoneMaterialKind::ClothLayer1Shirt;
    base_mesh.hounsfield_units = -420.0f;

    GarmentSpec gs{};
    gs.y_bottom_h = 0.90f;
    gs.y_top_h = 1.47f;
    gs.offset_m = 0.0068f;
    gs.chest_bridge_01 = 0.72f;
    gs.waist_flare_m = 0.012f;
    gs.hem_flare_m = 0.014f;
    gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);

    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat:
      case CharacterOutfitPreset::JonasArcticParkaKnit:
        gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        gs.sleeve_min_y_h = 0.855f;
        gs.offset_m = 0.0082f;
        break;
      case CharacterOutfitPreset::ArtjomMechanicVest:
        gs.sleeve_min_y_h = 1.04f;  // Rolled sleeves exposing muscular forearms!
        gs.v_neck = true; gs.v_neck_depth_m = 0.035f;
        break;
      case CharacterOutfitPreset::KemalGarageCoveralls:
        gs.sleeve_min_y_h = 1.22f;  // Short-sleeve faded olive mechanic T-shirt
        gs.y_bottom_h = 0.94f;
        gs.chest_bridge_01 = 0.58f;
        break;
      case CharacterOutfitPreset::MarekWarehouseQuilted:
        gs.sleeve_min_y_h = 1.03f;  // Rolled plaid flannel sleeves
        gs.high_collar_extrude = true; gs.collar_height_m = 0.034f;
        break;
      case CharacterOutfitPreset::AnnaTafelCardiganApron:
        gs.sleeve_min_y_h = 0.92f;
        gs.v_neck = true; gs.v_neck_depth_m = 0.040f;
        break;
      case CharacterOutfitPreset::HannahSurgeonScrubsVest:
        gs.v_neck = true; gs.v_neck_depth_m = 0.068f;  // Classic surgical V-neck scrub!
        gs.sleeve_min_y_h = 0.855f;
        gs.sleeve_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);  // Dark-olive/navy thermal under-sleeves!
        gs.sleeve_split_y_h = 1.21f;
        gs.y_bottom_h = 0.88f;
        break;
      case CharacterOutfitPreset::DocPhysicianCoatWaistcoat:
        gs.sleeve_min_y_h = 0.865f;
        gs.high_collar_extrude = true; gs.collar_height_m = 0.038f;
        break;
      case CharacterOutfitPreset::TimurRadioHoodieRig:
      case CharacterOutfitPreset::MaximHunterWaxedJacket:
      case CharacterOutfitPreset::NicoLinemanCopperJacket:
      case CharacterOutfitPreset::LeonCharcoalAnorak:
        gs.sleeve_min_y_h = 1.18f;
        gs.y_bottom_h = 0.95f;
        break;
      default:
        break;
    }

    append_draped_garment(base_mesh, sub, gs, h_scale);

    // Doc's charcoal-brown tweed waistcoat layer right over pale-blue dress shirt!
    if (outfit == CharacterOutfitPreset::DocPhysicianCoatWaistcoat) {
      GarmentSpec ws{};
      ws.y_bottom_h = 0.95f;
      ws.y_top_h = 1.44f;
      ws.sleeve_min_y_h = 2.0f;  // Sleeveless waistcoat
      ws.v_neck = true; ws.v_neck_depth_m = 0.135f;
      ws.offset_m = 0.0155f;
      ws.chest_bridge_01 = 0.84f;
      ws.waist_flare_m = 0.010f;
      ws.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
      append_draped_garment(base_mesh, sub, ws, h_scale);
    }

    if (!base_mesh.positions.empty()) {
      res.total_vertices_added += base_mesh.positions.size() / 3u;
      res.total_triangles_added += base_mesh.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(base_mesh));
    }
  }

  // ============================================================================================
  // 2. `Clothing_LowerLayer` — Jeans, Cargo Trousers & Garage Coveralls
  // ============================================================================================
  if (opt.include_lower_layer) {
    ProceduralBoneMesh low_mesh{};
    low_mesh.fma_id = "BS_CLOTH_LOWER";
    low_mesh.name = "Clothing_LowerLayer";
    low_mesh.material = BoneMaterialKind::ClothLayer2Trousers;
    low_mesh.hounsfield_units = -380.0f;

    GarmentSpec ls{};
    ls.is_lower_garment = true;
    ls.y_top_h = 1.035f;
    ls.y_bottom_h = 0.125f;
    ls.offset_m = 0.0115f;
    ls.fold_amp_m = 0.0028f;
    ls.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
    append_draped_garment(low_mesh, sub, ls, h_scale);

    if (!low_mesh.positions.empty()) {
      res.total_vertices_added += low_mesh.positions.size() / 3u;
      res.total_triangles_added += low_mesh.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(low_mesh));
    }
  }

  // ============================================================================================
  // 3. `Clothing_OuterLayer` — Coats, Jackets, Parkas, Hoodies, Vests, Cardigans & Apron
  // ============================================================================================
  if (opt.include_outer_layer) {
    ProceduralBoneMesh out_mesh{};
    out_mesh.fma_id = "BS_CLOTH_OUTER";
    out_mesh.name = "Clothing_OuterLayer";
    out_mesh.material = BoneMaterialKind::ClothLayer0Heavy;
    out_mesh.hounsfield_units = -360.0f;

    GarmentSpec os{};
    os.offset_m = 0.0155f;
    os.chest_bridge_01 = 0.88f;
    os.waist_flare_m = 0.014f;
    os.hem_flare_m = 0.016f;
    os.fold_amp_m = 0.0028f;
    os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);

    bool emit_outer = true;
    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat:
        os.y_bottom_h = 0.84f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.056f;
        os.high_collar_extrude = true; os.collar_height_m = 0.048f;
        break;
      case CharacterOutfitPreset::ArtjomMechanicVest:
        os.y_bottom_h = 0.89f; os.y_top_h = 1.47f; os.sleeve_min_y_h = 1.05f;
        os.open_front = true; os.front_gap_m = 0.036f;
        os.high_collar_extrude = true; os.collar_height_m = 0.040f;
        break;
      case CharacterOutfitPreset::KemalGarageCoveralls:
        emit_outer = false;  // Kemal wears his coveralls tied around his waist (sculpted in Props!)
        break;
      case CharacterOutfitPreset::MarekWarehouseQuilted:
        os.y_bottom_h = 0.90f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 2.0f;  // Sleeveless quilted vest!
        os.open_front = true; os.front_gap_m = 0.032f;
        os.offset_m = 0.0175f;  // Puffy quilted insulation loft!
        os.high_collar_extrude = true; os.collar_height_m = 0.038f;
        break;
      case CharacterOutfitPreset::AnnaTafelCardiganApron:
        os.y_bottom_h = 0.80f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 0.87f;
        os.open_front = true; os.front_gap_m = 0.068f;
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        os.offset_m = 0.0155f;
        break;
      case CharacterOutfitPreset::TimurRadioHoodieRig:
        os.y_bottom_h = 0.87f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = false;
        os.high_collar_extrude = true; os.collar_height_m = 0.055f;
        break;
      case CharacterOutfitPreset::HannahSurgeonScrubsVest:
        os.y_bottom_h = 0.91f; os.y_top_h = 1.45f; os.sleeve_min_y_h = 2.0f;  // Navy trauma vest!
        os.open_front = true; os.front_gap_m = 0.064f;
        os.offset_m = 0.0162f;
        break;
      case CharacterOutfitPreset::DocPhysicianCoatWaistcoat:
        os.y_bottom_h = 0.62f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.855f;  // Long knee-length doctor coat!
        os.open_front = true; os.front_gap_m = 0.068f;
        os.offset_m = 0.0195f;
        os.hem_flare_m = 0.026f;
        os.high_collar_extrude = true; os.collar_height_m = 0.046f;
        break;
      case CharacterOutfitPreset::JonasArcticParkaKnit:
        os.y_bottom_h = 0.74f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;  // Mid-thigh arctic field parka!
        os.open_front = true; os.front_gap_m = 0.058f;
        os.offset_m = 0.0168f;
        os.hem_flare_m = 0.024f;
        os.high_collar_extrude = true; os.collar_height_m = 0.062f;
        os.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);  // Thick cream sherpa fleece collar!
        break;
      case CharacterOutfitPreset::MaximHunterWaxedJacket:
        os.y_bottom_h = 0.85f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = false;
        os.high_collar_extrude = true; os.collar_height_m = 0.062f;
        os.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);  // Dark charcoal wool neck gaiter!
        break;
      case CharacterOutfitPreset::NicoLinemanCopperJacket:
        os.y_bottom_h = 0.86f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.87f;
        os.open_front = false;
        os.yellow_hv_stripes = true;  // Faded yellow high-voltage safety sleeve stripes!
        os.high_collar_extrude = true; os.collar_height_m = 0.048f;
        break;
      case CharacterOutfitPreset::LeonCharcoalAnorak:
        os.y_bottom_h = 0.87f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = false;
        os.high_collar_extrude = true; os.collar_height_m = 0.068f;  // Iconic tall storm windbreaker collar!
        break;
      default:
        break;
    }

    if (emit_outer) {
      append_draped_garment(out_mesh, sub, os, h_scale);
    }

    // Anna Hartmann's signature slate-grey Tafel canvas apron over her cardigan & blouse!
    if (outfit == CharacterOutfitPreset::AnnaTafelCardiganApron) {
      GarmentSpec ap{};
      ap.apron_bib_cut = true;
      ap.y_bottom_h = 0.68f;
      ap.y_top_h = 1.37f;
      ap.offset_m = 0.0245f;
      ap.chest_bridge_01 = 0.94f;
      ap.hem_flare_m = 0.020f;
      ap.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
      append_draped_garment(out_mesh, sub, ap, h_scale);
    }

    if (!out_mesh.positions.empty()) {
      res.total_vertices_added += out_mesh.positions.size() / 3u;
      res.total_triangles_added += out_mesh.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(out_mesh));
    }
  }

  // ============================================================================================
  // 4. `Clothing_Footwear` — Sculpted Leather Work/Field/Clinical Boots
  // ============================================================================================
  if (opt.include_footwear) {
    ProceduralBoneMesh boot_mesh{};
    boot_mesh.fma_id = "BS_CLOTH_BOOTS";
    boot_mesh.name = "Clothing_Footwear";
    boot_mesh.material = BoneMaterialKind::GearLeather;
    boot_mesh.hounsfield_units = -180.0f;

    emit_sculpted_boots(boot_mesh, skel, h_scale, static_cast<uint8_t>(BoneMaterialKind::GearLeather));
    if (!boot_mesh.positions.empty()) {
      res.total_vertices_added += boot_mesh.positions.size() / 3u;
      res.total_triangles_added += boot_mesh.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(boot_mesh));
    }
  }

  // ============================================================================================
  // 5. `Clothing_Props` — Curated 3D Signature Character Props Matching `08-key-characters.md` 1:1!
  // ============================================================================================
  if (opt.include_props) {
    ProceduralBoneMesh props{};
    props.fma_id = "BS_CLOTH_PROPS";
    props.name = "Clothing_Props";
    props.material = BoneMaterialKind::GearMetalHardware;
    props.hounsfield_units = 1200.0f;

    // Locate live anterior chest surface Z for flush chest prop mounting
    float chest_z = 0.135f * h_scale;
    for (size_t i = 0; i < sub.pos.size(); ++i) {
      if (sub.is_torso[i] == 1u && std::fabs(sub.pos[i].x) < 0.08f * h_scale &&
          sub.pos[i].y > 1.24f * h_scale && sub.pos[i].y < 1.38f * h_scale) {
        chest_z = std::max(chest_z, sub.pos[i].z);
      }
    }

    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat: {
        // Green-gold Union Council shield badge on left jacket chest + belt + handheld BaunaMesh radio!
        emit_box(props, {0.105f * h_scale, 1.325f * h_scale, chest_z + 0.018f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.018f * h_scale, 0.022f * h_scale, 0.004f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.92f);
        emit_waist_belt(props, sub, h_scale, 1.01f, 0.016f, false);
        // Handheld radio + whip antenna on right waist belt
        emit_box(props, {-0.145f * h_scale, 0.99f * h_scale, 0.075f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.020f * h_scale, 0.048f * h_scale, 0.015f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 1u, 0.80f);
        emit_cylinder(props, {-0.155f * h_scale, 1.035f * h_scale, 0.075f * h_scale},
                      {-0.155f * h_scale, 1.185f * h_scale, 0.075f * h_scale},
                      0.0025f * h_scale, 0.0018f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.90f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::ArtjomMechanicVest: {
        // Clear safety goggles resting on forehead above brow + steel caliper & yellow Zollstock in chest pocket!
        const float gy = eye_l.y + 0.056f * h_scale;
        const float gz = eye_l.z + 0.044f * h_scale;
        for (float sx : {1.0f, -1.0f}) {
          emit_box(props, {sx * 0.032f * h_scale, gy, gz - 0.004f * h_scale},
                   {1, 0, -sx * 0.25f}, {0, 1, 0}, {sx * 0.25f, 0, 1},
                   {0.029f * h_scale, 0.016f * h_scale, 0.005f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.96f);
        }
        // Elastic goggle strap hugging head circumference cleanly
        std::vector<V3> gstrap;
        for (int i = 0; i < 24; ++i) {
          const float a = 2.0f * kPi * static_cast<float>(i) / 24.0f;
          gstrap.push_back({std::sin(a) * 0.088f * h_scale, gy - 0.005f * h_scale,
                            (eye_l.z - 0.058f * h_scale) + std::cos(a) * 0.104f * h_scale});
        }
        emit_tube(props, gstrap, 0.003f * h_scale, 0.009f * h_scale, 6, true,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 4u, 0.78f);
        // Chest pocket steel vernier caliper + yellow folding Zollstock
        emit_box(props, {0.095f * h_scale, 1.32f * h_scale, chest_z + 0.020f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.007f * h_scale, 0.042f * h_scale, 0.003f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.94f);
        emit_box(props, {0.116f * h_scale, 1.315f * h_scale, chest_z + 0.020f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.009f * h_scale, 0.036f * h_scale, 0.005f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.92f);
        emit_waist_belt(props, sub, h_scale, 1.00f, 0.017f, false);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::KemalGarageCoveralls: {
        // Thick dark-graphite coverall sleeves wrapped horizontally around waist & knotted anteriorly + wrench & red shop rag!
        emit_waist_belt(props, sub, h_scale, 1.01f, 0.020f, false);
        std::vector<V3> knot_wrap;
        for (int i = 0; i < 36; ++i) {
          const float a = -kPi + static_cast<float>(i) / 36.0f * 2.0f * kPi;
          const float rx = 0.172f * h_scale, rz = 0.138f * h_scale;
          knot_wrap.push_back({std::sin(a) * rx, 0.985f * h_scale + 0.008f * std::sin(a * 3.0f) * h_scale,
                               0.012f * h_scale + std::cos(a) * rz});
        }
        emit_tube(props, knot_wrap, 0.024f * h_scale, 0.028f * h_scale, 10, true,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy), 1u, 0.80f);
        // Hanging knotted sleeve tails on anterior pelvis + faded red shop rag + steel wrench at hip!
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{sx * 0.035f * h_scale, 0.975f * h_scale, 0.155f * h_scale},
                     {sx * 0.055f * h_scale, 0.885f * h_scale, 0.152f * h_scale},
                     {sx * 0.062f * h_scale, 0.805f * h_scale, 0.145f * h_scale}},
                    0.020f * h_scale, 0.014f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy), 1u, 0.78f);
        }
        emit_box(props, {-0.175f * h_scale, 0.89f * h_scale, 0.045f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.016f * h_scale, 0.068f * h_scale, 0.022f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.86f);
        emit_cylinder(props, {0.172f * h_scale, 0.86f * h_scale, 0.045f * h_scale},
                      {0.180f * h_scale, 1.02f * h_scale, 0.055f * h_scale},
                      0.007f * h_scale, 0.008f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::MarekWarehouseQuilted: {
        // Yellow carpenter's pencil tucked crisply behind right ear + belt & metallic warehouse keyring!
        const V3 ear_r{-0.082f * h_scale, eye_r.y + 0.012f * h_scale, eye_r.z - 0.065f * h_scale};
        emit_cylinder(props, ear_r + V3{-0.005f * h_scale, -0.022f * h_scale, -0.058f * h_scale},
                      ear_r + V3{-0.002f * h_scale, 0.024f * h_scale, 0.058f * h_scale},
                      0.0042f * h_scale, 0.0038f * h_scale, 6, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 4u, 0.94f);
        emit_waist_belt(props, sub, h_scale, 1.00f, 0.016f, false);
        emit_cylinder(props, {-0.160f * h_scale, 0.96f * h_scale, 0.055f * h_scale},
                      {-0.160f * h_scale, 0.92f * h_scale, 0.055f * h_scale},
                      0.012f * h_scale, 0.010f * h_scale, 10, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 3u;
        break;
      }

      case CharacterOutfitPreset::AnnaTafelCardiganApron: {
        // Tafel canvas apron neck-loop strap + twin front utility pockets + keys!
        std::vector<V3> neck_strap;
        for (int i = 0; i <= 16; ++i) {
          const float u = static_cast<float>(i) / 16.0f;
          const float ang = -0.35f * kPi + u * 1.70f * kPi;
          neck_strap.push_back({std::sin(ang) * 0.088f * h_scale,
                                1.37f * h_scale + 0.115f * std::sin(u * kPi) * h_scale,
                                0.005f * h_scale + std::cos(ang) * 0.098f * h_scale});
        }
        emit_tube(props, neck_strap, 0.004f * h_scale, 0.012f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.82f);
        for (float sx : {-1.0f, 1.0f}) {
          emit_box(props, {sx * 0.072f * h_scale, 0.96f * h_scale, chest_z + 0.014f * h_scale},
                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.048f * h_scale, 0.056f * h_scale, 0.008f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.80f);
        }
        res.prop_primitives += 3u;
        break;
      }

      case CharacterOutfitPreset::TimurRadioHoodieRig: {
        // Studio boom-mic headphones around neck + olive tactical chest rig pouches & twin SMA whip antennas!
        std::vector<V3> hband;
        for (int i = 0; i <= 16; ++i) {
          const float u = static_cast<float>(i) / 16.0f;
          const float a = 0.25f * kPi + u * 1.50f * kPi;
          hband.push_back({std::sin(a) * 0.086f * h_scale, 1.465f * h_scale - 0.015f * std::cos(a) * h_scale,
                           -0.012f * h_scale + std::cos(a) * 0.092f * h_scale});
        }
        emit_tube(props, hband, 0.007f * h_scale, 0.012f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 3u, 0.78f);
        for (float sx : {-1.0f, 1.0f}) {
          const V3 cup{sx * 0.082f * h_scale, 1.455f * h_scale, 0.052f * h_scale};
          emit_cylinder(props, cup - V3{sx * 0.016f * h_scale, 0, 0}, cup + V3{sx * 0.016f * h_scale, 0, 0},
                        0.036f * h_scale, 0.032f * h_scale, 16, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), 3u, 0.76f);
        }
        // Swivel boom mic projecting subtly from left earcup
        emit_tube(props,
                  {{0.088f * h_scale, 1.455f * h_scale, 0.072f * h_scale},
                   {0.074f * h_scale, 1.488f * h_scale, 0.125f * h_scale}},
                  0.0028f * h_scale, 0.0028f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 3u, 0.85f);
        // 3 Olive chest-rig radio pouches across mid-chest + dual SMA whip antennas!
        for (int pi = -1; pi <= 1; ++pi) {
          const float px = static_cast<float>(pi) * 0.064f * h_scale;
          emit_box(props, {px, 1.24f * h_scale, chest_z + 0.034f * h_scale},
                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.028f * h_scale, 0.056f * h_scale, 0.020f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.82f);
        }
        for (float sx : {0.072f, -0.072f}) {
          emit_cylinder(props, {sx * h_scale, 1.29f * h_scale, chest_z + 0.032f * h_scale},
                        {sx * 1.08f * h_scale, 1.49f * h_scale, chest_z + 0.025f * h_scale},
                        0.0026f * h_scale, 0.0018f * h_scale, 8, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.88f);
        }
        res.prop_primitives += 9u;
        break;
      }

      case CharacterOutfitPreset::HannahSurgeonScrubsVest: {
        // Iconic Dual-Head Medical Stethoscope draped around neck + pale-blue nitrile gloves tucked at waist!
        std::vector<V3> steth;
        for (int i = 0; i <= 20; ++i) {
          const float u = static_cast<float>(i) / 20.0f;
          const float a = -0.18f * kPi + u * 2.36f * kPi;
          const float drop = (u < 0.18f || u > 0.82f) ? (0.145f * h_scale * (1.0f - std::min(u, 1.0f - u) / 0.18f)) : 0.0f;
          const float rx = (0.080f + 0.022f * std::sin(u * kPi)) * h_scale;
          const float rz = (0.088f + 0.030f * std::max(0.0f, std::cos(a))) * h_scale;
          steth.push_back({std::sin(a) * rx, 1.472f * h_scale - drop, -0.015f * h_scale + std::cos(a) * rz});
        }
        emit_tube(props, steth, 0.0044f * h_scale, 0.0044f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f);
        // Brushed stainless dual-head diaphragm chestpiece on left clavicle/upper chest!
        const V3 cp{0.082f * h_scale, 1.315f * h_scale, chest_z + 0.024f * h_scale};
        emit_cylinder(props, cp - V3{0, 0, 0.005f * h_scale}, cp + V3{0, 0, 0.007f * h_scale},
                      0.021f * h_scale, 0.021f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        // Brushed steel binaurals & eartips resting on right upper chest
        const V3 bin{-0.082f * h_scale, 1.320f * h_scale, chest_z + 0.022f * h_scale};
        emit_cylinder(props, bin, bin + V3{-0.012f * h_scale, -0.042f * h_scale, 0.004f * h_scale},
                      0.0032f * h_scale, 0.0032f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.95f);
        emit_cylinder(props, bin, bin + V3{0.014f * h_scale, -0.040f * h_scale, 0.004f * h_scale},
                      0.0032f * h_scale, 0.0032f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.95f);
        // Waist utility belt + pale-blue nitrile surgical gloves tucked at right hip!
        emit_waist_belt(props, sub, h_scale, 1.00f, 0.016f, false);
        emit_box(props, {-0.085f * h_scale, 0.935f * h_scale, chest_z + 0.010f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.032f * h_scale, 0.068f * h_scale, 0.016f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.92f);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::DocPhysicianCoatWaistcoat: {
        // Tortoiseshell eyeglasses with neck cord + waistcoat brass buttons + vintage steel wristwatch!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, true, true);
        for (int bi = 0; bi < 4; ++bi) {
          const float by = (1.23f - static_cast<float>(bi) * 0.052f) * h_scale;
          emit_cylinder(props, {0.0f, by, chest_z + 0.012f * h_scale}, {0.0f, by, chest_z + 0.017f * h_scale},
                        0.0055f * h_scale, 0.0055f * h_scale, 10, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.94f);
        }
        // Vintage steel wristwatch wrapped around left wrist!
        const V3 wr_l{0.250f * h_scale, 0.855f * h_scale, 0.005f * h_scale};
        emit_cylinder(props, wr_l + V3{0.020f * h_scale, 0, 0}, wr_l + V3{0.028f * h_scale, 0, 0},
                      0.016f * h_scale, 0.016f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 10u, 0.96f);
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::JonasArcticParkaKnit: {
        // Thin metal wire-rimmed eyeglasses + diagonal canvas field satchel strap across torso!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, false, false);
        std::vector<V3> strap;
        strap.push_back({0.115f * h_scale, 1.445f * h_scale, chest_z - 0.010f * h_scale});
        strap.push_back({0.020f * h_scale, 1.240f * h_scale, chest_z + 0.026f * h_scale});
        strap.push_back({-0.095f * h_scale, 1.035f * h_scale, chest_z + 0.022f * h_scale});
        strap.push_back({-0.185f * h_scale, 0.900f * h_scale, 0.020f * h_scale});
        emit_tube(props, strap, 0.005f * h_scale, 0.022f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.82f);
        // Canvas field satchel hanging on right hip
        emit_box(props, {-0.205f * h_scale, 0.845f * h_scale, 0.010f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.036f * h_scale, 0.095f * h_scale, 0.090f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.82f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::MaximHunterWaxedJacket: {
        // Chest binoculars on leather neck strap + brass-looped leather cartridge belt + slung hunting rifle on back!
        const V3 bin_c{0.0f, 1.245f * h_scale, chest_z + 0.048f * h_scale};
        for (float sx : {-1.0f, 1.0f}) {
          emit_cylinder(props, bin_c + V3{sx * 0.032f * h_scale, 0.048f * h_scale, 0.0f},
                        bin_c + V3{sx * 0.038f * h_scale, -0.056f * h_scale, 0.006f * h_scale},
                        0.018f * h_scale, 0.026f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f);
          emit_cylinder(props, bin_c + V3{sx * 0.038f * h_scale, -0.054f * h_scale, 0.006f * h_scale},
                        bin_c + V3{sx * 0.038f * h_scale, -0.059f * h_scale, 0.006f * h_scale},
                        0.022f * h_scale, 0.022f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        }
        emit_box(props, bin_c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.032f * h_scale, 0.016f * h_scale, 0.014f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
        // Leather cartridge belt with brass rounds!
        emit_waist_belt(props, sub, h_scale, 0.99f, 0.022f, true);
        // Classic wood-stock bolt-action rifle slung diagonally across back (muzzle rises cleanly behind left shoulder!)
        emit_cylinder(props, {-0.14f * h_scale, 0.96f * h_scale, -0.155f * h_scale},
                      {0.145f * h_scale, 1.66f * h_scale, -0.145f * h_scale},
                      0.010f * h_scale, 0.009f * h_scale, 10, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
        emit_box(props, {-0.08f * h_scale, 1.12f * h_scale, -0.155f * h_scale},
                 {0.93f, -0.37f, 0}, {0.37f, 0.93f, 0}, {0, 0, 1},
                 {0.022f * h_scale, 0.24f * h_scale, 0.018f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f);
        res.prop_primitives += 8u;
        break;
      }

      case CharacterOutfitPreset::NicoLinemanCopperJacket: {
        // Braided copper-mesh shoulder grounding strips + chest analog field meter on lanyard + belt carabiner!
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{sx * 0.105f * h_scale, 1.445f * h_scale, 0.045f * h_scale},
                     {sx * 0.165f * h_scale, 1.430f * h_scale, 0.015f * h_scale},
                     {sx * 0.185f * h_scale, 1.365f * h_scale, -0.025f * h_scale}},
                    0.007f * h_scale, 0.016f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.92f);
        }
        // Analog field meter box + glass gauge dial suspended over mid-chest!
        const V3 mc{0.0f, 1.245f * h_scale, chest_z + 0.032f * h_scale};
        emit_box(props, mc, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.028f * h_scale, 0.036f * h_scale, 0.014f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f);
        emit_cylinder(props, mc + V3{0, 0.004f * h_scale, 0.012f * h_scale},
                      mc + V3{0, 0.004f * h_scale, 0.017f * h_scale},
                      0.020f * h_scale, 0.020f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        emit_waist_belt(props, sub, h_scale, 1.00f, 0.020f, false);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::LeonCharcoalAnorak: {
        // Worn fingerless dark leather gloves conformed directly onto live `Skin_Hands` palms + matte belt!
        for (const auto& p : skel.parts) {
          if (p.name != "Skin_Hands" || p.positions.empty()) continue;
          const size_t hnv = p.positions.size() / 3u;
          std::vector<int32_t> remap(hnv, -1);
          const uint32_t vb0 = static_cast<uint32_t>(props.positions.size() / 3u);
          for (size_t t = 0; t + 2u < p.indices.size(); t += 3u) {
            const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
            // Cover wrist & palm down to proximal phalanges (`y > 0.725 * h_scale`), leaving bare fingertips & nails!
            if (p.positions[a * 3u + 1u] < 0.725f * h_scale ||
                p.positions[b * 3u + 1u] < 0.725f * h_scale ||
                p.positions[c * 3u + 1u] < 0.725f * h_scale) {
              continue;
            }
            auto add_gv = [&](uint32_t hi) -> uint32_t {
              if (remap[hi] >= 0) return static_cast<uint32_t>(remap[hi]);
              const uint32_t ni = static_cast<uint32_t>(props.positions.size() / 3u) - vb0;
              remap[hi] = static_cast<int32_t>(ni);
              const V3 hp{p.positions[hi * 3u], p.positions[hi * 3u + 1u], p.positions[hi * 3u + 2u]};
              const V3 hn = norm3({p.normals[hi * 3u], p.normals[hi * 3u + 1u], p.normals[hi * 3u + 2u]});
              const uint8_t jid = (hi < p.vertex_joint_id.size()) ? p.vertex_joint_id[hi] : 12u;
              push_vert(props, hp + hn * (0.0020f * h_scale), hn,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), jid, 0.78f);
              return ni;
            };
            props.indices.push_back(vb0 + add_gv(a));
            props.indices.push_back(vb0 + add_gv(b));
            props.indices.push_back(vb0 + add_gv(c));
          }
          ++res.prop_primitives;
        }
        emit_waist_belt(props, sub, h_scale, 1.01f, 0.018f, false);
        ++res.prop_primitives;
        break;
      }

      default:
        break;
    }

    if (!props.positions.empty()) {
      res.total_vertices_added += props.positions.size() / 3u;
      res.total_triangles_added += props.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(props));
    }
  }

  return res;
}

ClothingAuditReport audit_clothing_and_props(const ProceduralSkeleton& skel) {
  ClothingAuditReport rep{};
  for (const auto& p : skel.parts) {
    if (p.name.rfind("Clothing_", 0) != 0 || p.positions.empty()) continue;
    ++rep.clothing_layer_count;
    if (p.name == "Clothing_Props") rep.has_props = true;
    rep.total_vertices += p.positions.size() / 3u;
    rep.total_triangles += p.indices.size() / 3u;
    for (float c : p.positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (float c : p.normals) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
  }
  rep.valid = (rep.clothing_layer_count >= 3u && rep.total_vertices > 2000u &&
               rep.total_triangles > 2000u && rep.non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
