// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/histology_micro_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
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
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline uint8_t ao_u8(float v) noexcept {
  return static_cast<uint8_t>(std::clamp(std::lround(v * 255.0f), 40L, 255L));
}

inline ProceduralBoneMesh make_part(const char* fma, const char* name, BoneMaterialKind mat, float hu) {
  ProceduralBoneMesh m{};
  m.fma_id = fma;
  m.name = name;
  m.material = mat;
  m.hounsfield_units = hu;
  return m;
}

inline uint32_t push_v(ProceduralBoneMesh& m, const V3& p, const V3& n, BoneMaterialKind mat, float ao) {
  const uint32_t idx = static_cast<uint32_t>(m.positions.size() / 3u);
  const V3 nn = norm3(n);
  m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
  m.normals.push_back(nn.x);  m.normals.push_back(nn.y);  m.normals.push_back(nn.z);
  m.vertex_material.push_back(static_cast<uint8_t>(mat));
  m.vertex_ao.push_back(ao_u8(ao));
  m.vertex_joint_id.push_back(2u);
  return idx;
}

inline void push_tri(ProceduralBoneMesh& m, uint32_t a, uint32_t b, uint32_t c) {
  m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
}

void emit_ellipsoid(
    ProceduralBoneMesh& m,
    const V3& c,
    const V3& r,
    int stacks,
    int slices,
    BoneMaterialKind mat,
    float ao = 0.90f,
    bool front_cutaway = false,
    float cut_z_frac = 0.15f) {
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  const int rows = stacks + 1;
  const int cols = slices + 1;
  for (int i = 0; i <= stacks; ++i) {
    const float v = static_cast<float>(i) / static_cast<float>(stacks);
    const float phi = (v - 0.5f) * kPi;
    const float cp = std::cos(phi), sp = std::sin(phi);
    for (int j = 0; j <= slices; ++j) {
      const float u = static_cast<float>(j) / static_cast<float>(slices);
      const float th = u * 2.0f * kPi;
      const float ct = std::cos(th), st = std::sin(th);
      const V3 dir{cp * ct, sp, cp * st};
      const V3 p{c.x + dir.x * r.x, c.y + dir.y * r.y, c.z + dir.z * r.z};
      const V3 n = norm3({dir.x / std::max(r.x, 1e-5f), dir.y / std::max(r.y, 1e-5f), dir.z / std::max(r.z, 1e-5f)});
      push_v(m, p, n, mat, ao * (0.85f + 0.15f * sp));
    }
  }
  for (int i = 0; i < stacks; ++i) {
    for (int j = 0; j < slices; ++j) {
      const uint32_t a = base + static_cast<uint32_t>(i * cols + j);
      const uint32_t b = a + 1u;
      const uint32_t d = a + static_cast<uint32_t>(cols);
      const uint32_t e = d + 1u;
      if (front_cutaway) {
        const float zc = (m.positions[a * 3u + 2u] + m.positions[b * 3u + 2u] + m.positions[d * 3u + 2u]) / 3.0f;
        const float xc = (m.positions[a * 3u] + m.positions[b * 3u] + m.positions[d * 3u]) / 3.0f;
        if (zc > c.z + r.z * cut_z_frac && std::fabs(xc - c.x) < r.x * 0.88f) continue;
      }
      push_tri(m, a, d, b);
      push_tri(m, b, d, e);
    }
  }
  (void)rows;
}

void emit_tube_var(
    ProceduralBoneMesh& m,
    const std::vector<V3>& pts,
    const std::vector<float>& rads,
    int segs,
    BoneMaterialKind mat,
    float ao = 0.88f,
    bool cap_ends = true) {
  if (pts.size() < 2u || pts.size() != rads.size()) return;
  const size_t n = pts.size();
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  V3 prev_u{1.0f, 0.0f, 0.0f};
  for (size_t i = 0; i < n; ++i) {
    const V3 t = (i == 0u) ? norm3(pts[1] - pts[0])
                 : ((i + 1u == n) ? norm3(pts[n - 1u] - pts[n - 2u])
                                  : norm3(pts[i + 1u] - pts[i - 1u]));
    V3 u = prev_u - t * dot3(prev_u, t);
    if (len3(u) < 1e-4f) {
      const V3 ref = (std::fabs(t.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
      u = cross3(t, ref);
    }
    u = norm3(u);
    prev_u = u;
    const V3 v = norm3(cross3(t, u));
    const float r = std::max(0.0005f, rads[i]);
    for (int s = 0; s < segs; ++s) {
      const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(segs);
      const V3 d = u * std::cos(a) + v * std::sin(a);
      push_v(m, pts[i] + d * r, d, mat, ao);
    }
  }
  for (size_t i = 0; i + 1u < n; ++i) {
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t a0 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(s));
      const uint32_t a1 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(sn));
      const uint32_t b0 = a0 + static_cast<uint32_t>(segs);
      const uint32_t b1 = a1 + static_cast<uint32_t>(segs);
      push_tri(m, a0, b0, a1);
      push_tri(m, a1, b0, b1);
    }
  }
  if (cap_ends) {
    const V3 t0 = norm3(pts[0] - pts[1]);
    const uint32_t c0 = push_v(m, pts[0], t0, mat, ao * 0.9f);
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      push_tri(m, c0, base + static_cast<uint32_t>(sn), base + static_cast<uint32_t>(s));
    }
    const V3 t1 = norm3(pts[n - 1u] - pts[n - 2u]);
    const uint32_t last = base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(segs));
    const uint32_t c1 = push_v(m, pts[n - 1u], t1, mat, ao * 0.9f);
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      push_tri(m, c1, last + static_cast<uint32_t>(s), last + static_cast<uint32_t>(sn));
    }
  }
}

void emit_tube_const(
    ProceduralBoneMesh& m,
    const std::vector<V3>& pts,
    float r,
    int segs,
    BoneMaterialKind mat,
    float ao = 0.88f,
    bool cap_ends = true) {
  std::vector<float> rads(pts.size(), r);
  emit_tube_var(m, pts, rads, segs, mat, ao, cap_ends);
}

void emit_box(
    ProceduralBoneMesh& m,
    const V3& c,
    const V3& half,
    BoneMaterialKind mat,
    float ao = 0.86f) {
  static constexpr std::array<V3, 6> kN{{
      {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
  static constexpr std::array<V3, 6> kU{{
      {0, 0, -1}, {0, 0, 1}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0}, {-1, 0, 0}}};
  static constexpr std::array<V3, 6> kV{{
      {0, 1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0}}};
  for (size_t f = 0; f < 6u; ++f) {
    const V3 n = kN[f], u = kU[f], v = kV[f];
    const V3 fc{c.x + n.x * half.x, c.y + n.y * half.y, c.z + n.z * half.z};
    const V3 du{u.x * half.x, u.y * half.y, u.z * half.z};
    const V3 dv{v.x * half.x, v.y * half.y, v.z * half.z};
    const uint32_t i0 = push_v(m, fc - du - dv, n, mat, ao);
    const uint32_t i1 = push_v(m, fc + du - dv, n, mat, ao);
    const uint32_t i2 = push_v(m, fc + du + dv, n, mat, ao);
    const uint32_t i3 = push_v(m, fc - du + dv, n, mat, ao);
    push_tri(m, i0, i1, i2);
    push_tri(m, i0, i2, i3);
  }
}

void emit_hex_prism(
    ProceduralBoneMesh& m,
    const V3& c,
    float r_outer,
    float height,
    BoneMaterialKind mat,
    float ao,
    bool wedge_cutaway) {
  const float y0 = c.y - 0.5f * height;
  const float y1 = c.y + 0.5f * height;
  std::array<V3, 6> ring0{}, ring1{};
  for (int i = 0; i < 6; ++i) {
    const float a = static_cast<float>(i) * (kPi / 3.0f) + (kPi / 6.0f);
    ring0[static_cast<size_t>(i)] = {c.x + r_outer * std::cos(a), y0, c.z + r_outer * std::sin(a)};
    ring1[static_cast<size_t>(i)] = {c.x + r_outer * std::cos(a), y1, c.z + r_outer * std::sin(a)};
  }
  const V3 c0{c.x, y0, c.z}, c1{c.x, y1, c.z};
  for (int i = 0; i < 6; ++i) {
    // Open front two sextants (facing +Z camera!) when anterior wedge cutaway is active
    if (wedge_cutaway && (i == 0 || i == 1)) continue;
    const int j = (i + 1) % 6;
    const V3& p0 = ring0[static_cast<size_t>(i)];
    const V3& p1 = ring0[static_cast<size_t>(j)];
    const V3& q0 = ring1[static_cast<size_t>(i)];
    const V3& q1 = ring1[static_cast<size_t>(j)];
    const V3 fn = norm3(cross3(p1 - p0, q0 - p0));
    const uint32_t a = push_v(m, p0, fn, mat, ao);
    const uint32_t b = push_v(m, p1, fn, mat, ao);
    const uint32_t d = push_v(m, q1, fn, mat, ao);
    const uint32_t e = push_v(m, q0, fn, mat, ao);
    push_tri(m, a, b, d); push_tri(m, a, d, e);
    // Top & bottom triangular wedges
    const uint32_t t0 = push_v(m, c1, {0, 1, 0}, mat, ao * 1.04f);
    const uint32_t t1 = push_v(m, q0, {0, 1, 0}, mat, ao * 1.02f);
    const uint32_t t2 = push_v(m, q1, {0, 1, 0}, mat, ao * 1.02f);
    push_tri(m, t0, t2, t1);
    const uint32_t b0 = push_v(m, c0, {0, -1, 0}, mat, ao * 0.85f);
    const uint32_t b1 = push_v(m, p0, {0, -1, 0}, mat, ao * 0.85f);
    const uint32_t b2 = push_v(m, p1, {0, -1, 0}, mat, ao * 0.85f);
    push_tri(m, b0, b1, b2);
  }
  if (wedge_cutaway) {
    // Emit crisp cutaway septal walls bounding the opened anterior 120-deg wedge!
    for (int edge_idx : {0, 2}) {
      const V3& p_out0 = ring0[static_cast<size_t>(edge_idx)];
      const V3& p_out1 = ring1[static_cast<size_t>(edge_idx)];
      const V3 fn = (edge_idx == 0) ? norm3(cross3(p_out1 - c1, p_out0 - c0))
                                    : norm3(cross3(p_out0 - c0, p_out1 - c1));
      const uint32_t w0 = push_v(m, c0, fn, BoneMaterialKind::LiverCutParenchyma, 0.84f);
      const uint32_t w1 = push_v(m, p_out0, fn, BoneMaterialKind::LiverCutParenchyma, 0.86f);
      const uint32_t w2 = push_v(m, p_out1, fn, BoneMaterialKind::LiverCutParenchyma, 0.88f);
      const uint32_t w3 = push_v(m, c1, fn, BoneMaterialKind::LiverCutParenchyma, 0.86f);
      if (edge_idx == 0) { push_tri(m, w0, w2, w1); push_tri(m, w0, w3, w2); }
      else               { push_tri(m, w0, w1, w2); push_tri(m, w0, w2, w3); }
    }
  }
}

// =================================================================================================
// 1. KIDNEY NEPHRON FUNCTIONAL UNIT (Bowman's Capsule, Glomerulus, PCT, Henle, DCT, Collecting Duct)
// =================================================================================================
void build_renal_nephron_specimen(ProceduralSkeleton& sk, const HistologyBuildOptions& opt, float fib_01) {
  // Coordinates centered around origin (~0.24 m vertical span = ~1800 um real nephron!)
  const V3 bow_c{-0.068f, 0.072f, 0.0f};
  const float bow_r = 0.036f * (1.0f - 0.14f * fib_01);

  // Part 1: Cutaway Double-Walled Bowman's Capsule + Urinary Pole Neck
  auto bowman = make_part("FMA15628", "Histology_BowmansCapsule", BoneMaterialKind::RenalCapsule, 48.0f);
  emit_ellipsoid(bowman, bow_c, {bow_r, bow_r * 0.96f, bow_r * 0.94f}, 20, 28,
                 BoneMaterialKind::RenalCapsule, 0.92f, opt.anterior_cutaway, 0.05f);
  // Inner parietal epithelium lining visible inside cutaway cup
  emit_ellipsoid(bowman, bow_c, {bow_r * 0.88f, bow_r * 0.84f, bow_r * 0.82f}, 16, 24,
                 BoneMaterialKind::RenalCortex, 0.78f, opt.anterior_cutaway, -0.05f);
  sk.parts.push_back(std::move(bowman));

  // Part 2: Convoluted Fenestrated Glomerular Capillary Tuft + Wider Afferent & Narrower Efferent Arterioles!
  auto glom = make_part("FMA15624", "Histology_GlomerularTuftVessels", BoneMaterialKind::SystemicArtery, 42.0f);
  const float r_aff = 0.0068f * (1.0f - 0.25f * fib_01);
  const float r_eff = 0.0046f * (1.0f - 0.15f * fib_01);
  // Afferent arteriole entering vascular pole (-X superior) with juxtaglomerular granular cuff
  emit_tube_const(glom, {{-0.132f, 0.104f, -0.004f}, {-0.106f, 0.094f, -0.002f}, {-0.088f, 0.084f, 0.0f}},
                  r_aff, 12, BoneMaterialKind::SystemicArtery, 0.94f);
  // Efferent arteriole exiting vascular pole (-X inferior) heading to peritubular capillaries / vasa recta
  emit_tube_const(glom, {{-0.088f, 0.062f, 0.002f}, {-0.104f, 0.048f, 0.008f}, {-0.082f, 0.022f, 0.014f},
                         {-0.046f, -0.018f, 0.012f}}, r_eff, 10, BoneMaterialKind::SystemicArtery, 0.90f);
  // 7 intertwined glomerular capillary lobule loops packed cleanly inside Bowman's space
  for (int li = 0; li < 7; ++li) {
    std::vector<V3> loop;
    const float ph0 = static_cast<float>(li) * 0.92f;
    const float r_l = bow_r * (0.48f + 0.16f * std::sin(ph0 * 1.7f));
    for (int k = 0; k <= 18; ++k) {
      const float t = static_cast<float>(k) / 18.0f;
      const float a = t * 2.0f * kPi;
      const float lx = bow_c.x + r_l * (0.82f * std::cos(a + ph0) + 0.28f * std::sin(2.0f * a));
      const float ly = bow_c.y + r_l * (0.78f * std::sin(a + ph0 * 0.6f));
      const float lz = bow_c.z + r_l * (0.62f * std::sin(2.0f * a + ph0));
      loop.push_back({lx, ly, lz});
    }
    const BoneMaterialKind cap_m = (fib_01 > 0.55f && (li % 2 == 0))
                                       ? BoneMaterialKind::DenseTendon  // Glomerulosclerosis hyaline nodule!
                                       : BoneMaterialKind::SystemicArtery;
    emit_tube_const(glom, loop, 0.0036f * (1.0f - 0.18f * fib_01), 8, cap_m, 0.92f, false);
  }
  sk.parts.push_back(std::move(glom));

  // Part 3: Continuous Nephron Tubule (PCT -> Descending/Ascending Loop of Henle -> DCT & Macula Densa!)
  auto tub = make_part("FMA17693", "Histology_NephronTubuleHenle", BoneMaterialKind::RenalCortex, 45.0f);
  std::vector<V3> pct, henle_thin, henle_thick, dct;
  // Proximal Convoluted Tubule (serpentine cortical coils exiting urinary pole at +X of Bowman's capsule)
  for (int k = 0; k <= 34; ++k) {
    const float t = static_cast<float>(k) / 34.0f;
    const float x = -0.032f + t * 0.044f + 0.014f * std::sin(t * 5.2f * kPi);
    const float y = 0.072f - t * 0.088f + 0.011f * std::cos(t * 5.2f * kPi);
    const float z = 0.008f * std::sin(t * 3.5f * kPi);
    pct.push_back({x, y, z});
  }
  emit_tube_const(tub, pct, 0.0082f, 12, BoneMaterialKind::RenalCortex, 0.90f);
  // Descending & Thin Loop of Henle hairpin plunging deep into renal medulla (`y = -0.118`)
  for (int k = 0; k <= 32; ++k) {
    const float t = static_cast<float>(k) / 32.0f;
    const float ang = t * kPi;
    const float x = (t < 0.42f) ? (0.012f - t * 0.012f)
                  : (t > 0.58f) ? (0.022f + (t - 0.58f) * 0.012f)
                                : (0.014f - 0.008f * std::cos((t - 0.42f) / 0.16f * kPi));
    const float y = -0.016f - 0.102f * std::sin(ang);
    const float z = -0.006f * std::sin(ang);
    henle_thin.push_back({x, y, z});
  }
  emit_tube_const(tub, henle_thin, 0.0044f, 10, BoneMaterialKind::RenalMedullaPyramid, 0.88f);
  // Thick Ascending Limb climbing back to juxtaglomerular Macula Densa then twisting as DCT into Collecting Duct
  for (int k = 0; k <= 28; ++k) {
    const float t = static_cast<float>(k) / 28.0f;
    const float x = 0.027f + t * 0.055f + 0.012f * std::sin(t * 3.8f * kPi);
    const float y = -0.016f + t * 0.092f + 0.009f * std::cos(t * 3.8f * kPi);
    const float z = -0.008f + 0.010f * std::sin(t * 2.5f * kPi);
    dct.push_back({x, y, z});
  }
  emit_tube_const(tub, dct, 0.0066f, 12, BoneMaterialKind::UrinaryBladderWall, 0.90f);
  (void)henle_thick;
  sk.parts.push_back(std::move(tub));

  // Part 4: Vertical Collecting Duct with lateral cortical tributary stubs
  auto cd = make_part("FMA15629", "Histology_CollectingDuct", BoneMaterialKind::RenalPelvisUreter, 32.0f);
  emit_tube_const(cd, {{0.092f, 0.112f, 0.0f}, {0.092f, 0.030f, 0.0f}, {0.092f, -0.050f, 0.0f}, {0.092f, -0.122f, 0.0f}},
                  0.0115f, 14, BoneMaterialKind::RenalPelvisUreter, 0.92f);
  for (float ty : {0.076f, 0.032f, -0.015f, -0.062f}) {
    emit_tube_const(cd, {{0.092f, ty, 0.0f}, {0.112f, ty + 0.010f, 0.005f}}, 0.0052f, 8,
                    BoneMaterialKind::RenalPelvisUreter, 0.88f);
  }
  sk.parts.push_back(std::move(cd));

  // Part 5: Vasa Recta Hairpin Peritubular Venous & Arterial Counter-Current Plexus
  auto vasa = make_part("FMA69960", "Histology_VasaRectaCapillaries", BoneMaterialKind::SystemicVein, 38.0f);
  for (int vi = 0; vi < 3; ++vi) {
    const float xoff = -0.008f + static_cast<float>(vi) * 0.018f;
    const float zoff = (vi == 1) ? 0.016f : -0.014f;
    std::vector<V3> vr;
    for (int k = 0; k <= 24; ++k) {
      const float t = static_cast<float>(k) / 24.0f;
      const float ang = t * kPi;
      const float x = xoff + (t > 0.5f ? 0.012f : 0.0f) + 0.004f * std::sin(t * 6.0f * kPi);
      const float y = 0.018f - 0.122f * std::sin(ang);
      const float z = zoff + 0.006f * std::cos(t * 4.0f * kPi);
      vr.push_back({x, y, z});
    }
    emit_tube_const(vasa, vr, 0.0026f, 7,
                    (vi == 0) ? BoneMaterialKind::SystemicArtery : BoneMaterialKind::SystemicVein, 0.88f);
  }
  sk.parts.push_back(std::move(vasa));
}

// =================================================================================================
// 2. HEXAGONAL HEPATIC LOBULE (Central Vein, 6 Portal Triads, Hepatocyte Plates, Sinusoids & Bile)
// =================================================================================================
void build_hepatic_lobule_specimen(ProceduralSkeleton& sk, const HistologyBuildOptions& opt, float stea_01, float fib_01) {
  const float r_lob = 0.102f;
  const float h_lob = 0.138f;

  // Part 1: Classic 6-Sided Kiernan Hexagonal Hepatic Lobule Parenchyma (Cutaway Wedge reveals core plates!)
  auto par = make_part("FMA15839", "Histology_HepaticLobuleParenchyma", BoneMaterialKind::HepaticParenchyma, 60.0f);
  emit_hex_prism(par, {0.0f, 0.0f, 0.0f}, r_lob, h_lob,
                 (stea_01 > 0.45f) ? BoneMaterialKind::AdrenalGland : BoneMaterialKind::HepaticParenchyma,
                 0.90f, opt.anterior_cutaway);
  // Radiating hepatocyte plates (laminae) visible inside the opened anterior 120-deg wedge!
  for (int pi = 0; pi < 9; ++pi) {
    const float a = (kPi / 6.0f) + (static_cast<float>(pi) + 0.5f) * (2.0f * kPi / 3.0f) / 9.0f;
    for (int row = 0; row < 4; ++row) {
      const float y = -0.044f + static_cast<float>(row) * 0.029f;
      for (int seg = 0; seg < 4; ++seg) {
        const float rr = 0.024f + static_cast<float>(seg) * 0.019f;
        const V3 hc{rr * std::cos(a), y, rr * std::sin(a)};
        emit_box(par, hc, {0.0075f, 0.0085f, 0.0075f},
                 (stea_01 > 0.35f && ((pi + seg + row) % 2 == 0))
                     ? BoneMaterialKind::VisceralAdipose  // MASLD macrovesicular steatosis lipid vacuole!
                     : BoneMaterialKind::LiverCutParenchyma, 0.88f);
      }
    }
  }
  sk.parts.push_back(std::move(par));

  // Part 2: Central Hepatic Venule + Radiating Fenestrated Hepatic Sinusoids draining toward Central Vein!
  auto cv = make_part("FMA15714", "Histology_CentralVeinSinusoids", BoneMaterialKind::SystemicVein, 38.0f);
  emit_tube_const(cv, {{0.0f, -0.088f, 0.0f}, {0.0f, 0.095f, 0.0f}}, 0.0135f, 16, BoneMaterialKind::SystemicVein, 0.92f);
  for (int si = 0; si < 8; ++si) {
    const float a = (kPi / 6.0f) + static_cast<float>(si) * (2.0f * kPi / 3.0f) / 7.5f;
    for (float y : {-0.030f, 0.0f, 0.032f}) {
      emit_tube_const(cv, {{0.012f * std::cos(a), y, 0.012f * std::sin(a)},
                           {0.054f * std::cos(a), y + 0.004f, 0.054f * std::sin(a)},
                           {0.095f * std::cos(a), y, 0.095f * std::sin(a)}},
                      0.0028f, 7, BoneMaterialKind::PortalVein, 0.86f);
    }
  }
  sk.parts.push_back(std::move(cv));

  // Part 3: 6 Corner Portal Triads (Portal Vein + Hepatic Artery + Interlobular Bile Duct + Bile Canaliculi!)
  auto triads = make_part("FMA15843", "Histology_PortalTriadsBile", BoneMaterialKind::BiliaryDuct, 32.0f);
  for (int i = 0; i < 6; ++i) {
    const float a = static_cast<float>(i) * (kPi / 3.0f) + (kPi / 6.0f);
    const float ca = std::cos(a), sa = std::sin(a);
    const V3 base_c{(r_lob + 0.012f) * ca, 0.0f, (r_lob + 0.012f) * sa};
    const V3 tang{-sa, 0.0f, ca};
    // Portal Venule (largest, plum-indigo)
    const V3 pv = base_c + tang * (-0.008f);
    emit_tube_const(triads, {{pv.x, -0.085f, pv.z}, {pv.x, 0.092f, pv.z}}, 0.0072f, 10, BoneMaterialKind::PortalVein, 0.90f);
    // Hepatic Arteriole (crimson arterial red)
    const V3 ha = base_c + tang * (0.005f) + V3{ca * 0.004f, 0.0f, sa * 0.004f};
    emit_tube_const(triads, {{ha.x, -0.085f, ha.z}, {ha.x, 0.092f, ha.z}}, 0.0046f, 10, BoneMaterialKind::SystemicArtery, 0.94f);
    // Interlobular Bile Ductule (emerald-amber biliary duct!)
    const V3 bd = base_c + tang * (0.007f) - V3{ca * 0.005f, 0.0f, sa * 0.005f};
    emit_tube_const(triads, {{bd.x, -0.085f, bd.z}, {bd.x, 0.092f, bd.z}}, 0.0042f, 10, BoneMaterialKind::BiliaryDuct, 0.92f);
    // Counter-current Bile Canaliculi feeding outward into portal bile ductule!
    if (i == 0 || i == 1 || i == 2) {
      for (float y : {-0.018f, 0.018f}) {
        emit_tube_const(triads, {{0.025f * ca, y, 0.025f * sa}, {bd.x, y, bd.z}}, 0.0018f, 6,
                        BoneMaterialKind::BiliaryDuct, 0.94f);
      }
    }
    // Optional Cirrhosis bridging fibrous collagen septum connecting adjacent portal triads!
    if (fib_01 > 0.20f) {
      const float a2 = static_cast<float>((i + 1) % 6) * (kPi / 3.0f) + (kPi / 6.0f);
      const V3 nxt{(r_lob + 0.012f) * std::cos(a2), 0.0f, (r_lob + 0.012f) * std::sin(a2)};
      emit_tube_const(triads, {{base_c.x, 0.068f, base_c.z}, {nxt.x, 0.068f, nxt.z}},
                      0.0042f * fib_01, 8, BoneMaterialKind::DenseTendon, 0.88f);
    }
  }
  sk.parts.push_back(std::move(triads));
}

// =================================================================================================
// 3. INTESTINAL VILLUS & CRYPT OF LIEBERKUHN (Enterocytes, Goblet Cells, Lacteal & Capillary Loop)
// =================================================================================================
float build_intestinal_villus_specimen(ProceduralSkeleton& sk, const HistologyBuildOptions& opt, float atr_01) {
  // Villus height drops from ~680 um (normal finger-like) -> ~180 um (Celiac Marsh 3 total villous atrophy!)
  const float v_h = 0.145f * (1.0f - 0.68f * atr_01);
  const float v_r = 0.044f * (1.0f + 0.25f * atr_01);
  const float base_y = -0.055f;

  // Part 1: Absorptive Columnar Enterocyte Epithelium Shell (Anterior Cutaway) + Muscularis Mucosae Base + 2 Crypts!
  auto epi = make_part("FMA14963", "Histology_EnterocyteVillusEpithelium", BoneMaterialKind::GiSmallIntestine, 28.0f);
  // Muscularis mucosae & lamina propria slab
  emit_box(epi, {0.0f, base_y - 0.026f, 0.0f}, {0.115f, 0.016f, 0.068f}, BoneMaterialKind::GiGastricMucosa, 0.84f);
  // Two flanking recessed Crypts of Lieberkuhn (deepen with crypt hyperplasia in Celiac disease!)
  const float crypt_d = 0.024f * (1.0f + 0.65f * atr_01);
  for (float sx : {-0.072f, 0.072f}) {
    emit_tube_const(epi, {{sx, base_y, 0.0f}, {sx, base_y - crypt_d, 0.0f}}, 0.018f, 14,
                    BoneMaterialKind::GiSmallIntestine, 0.82f);
  }
  // Cutaway villus columnar shell (tall finger-like dome in health -> flattened blunted plateau in Celiac!)
  emit_ellipsoid(epi, {0.0f, base_y + v_h * 0.52f, 0.0f}, {v_r, v_h * 0.56f, v_r * 0.92f}, 20, 28,
                 BoneMaterialKind::GiSmallIntestine, 0.92f, opt.anterior_cutaway, 0.04f);
  // Interspersed pale mucin-filled Goblet Cells dotting the enterocyte border!
  for (int gi = 0; gi < 14; ++gi) {
    const float u = (static_cast<float>(gi) + 0.5f) / 14.0f;
    const float ang = kPi * 0.90f + u * 1.20f * kPi;
    const float y = base_y + (0.18f + 0.72f * ((gi * 37) % 11) / 10.0f) * v_h;
    const float t_y = clamp01((y - base_y) / std::max(v_h, 0.02f));
    const float rr = v_r * std::sqrt(std::max(0.15f, 1.0f - std::pow((t_y - 0.52f) / 0.56f, 2.0f)));
    emit_ellipsoid(epi, {rr * std::cos(ang), y, rr * std::sin(ang)}, {0.0055f, 0.0068f, 0.0055f},
                   8, 10, BoneMaterialKind::ReproductiveFollicleFluid, 0.96f);
  }
  sk.parts.push_back(std::move(epi));

  // Part 2: Central Milky Chyle Lacteal (Blind-Ending Axial Lymphatic Capillary!)
  auto lac = make_part("FMA14975", "Histology_CentralChyleLacteal", BoneMaterialKind::ChyleLacteal, 12.0f);
  emit_tube_const(lac, {{0.0f, base_y - 0.024f, 0.0f}, {0.0f, base_y + v_h * 0.86f, 0.0f}},
                  0.0095f, 14, BoneMaterialKind::ChyleLacteal, 0.96f);
  // Submucosal horizontal lymphatic collector beneath muscularis mucosae
  emit_tube_const(lac, {{-0.105f, base_y - 0.024f, 0.0f}, {0.105f, base_y - 0.024f, 0.0f}},
                  0.0068f, 10, BoneMaterialKind::LymphaticVessel, 0.92f);
  sk.parts.push_back(std::move(lac));

  // Part 3: Subepithelial Arteriole -> Fenestrated Capillary Arcade -> Descending Venule!
  auto vasc = make_part("FMA14977", "Histology_VillusCapillaryArcade", BoneMaterialKind::SystemicArtery, 42.0f);
  // Ascending arteriole (-X) & descending venule (+X)
  emit_tube_const(vasc, {{-0.095f, base_y - 0.015f, 0.012f}, {-0.020f, base_y - 0.010f, 0.008f},
                         {-0.020f, base_y + v_h * 0.82f, 0.006f}}, 0.0046f, 10, BoneMaterialKind::SystemicArtery, 0.94f);
  emit_tube_const(vasc, {{0.020f, base_y + v_h * 0.82f, 0.006f}, {0.020f, base_y - 0.010f, 0.008f},
                         {0.095f, base_y - 0.015f, 0.012f}}, 0.0052f, 10, BoneMaterialKind::SystemicVein, 0.92f);
  // 5 horizontal subepithelial capillary cross-rungs arching around central lacteal
  for (int ri = 0; ri < 5; ++ri) {
    const float ry = base_y + (0.20f + 0.16f * static_cast<float>(ri)) * v_h;
    const float rx = v_r * (0.62f - 0.06f * static_cast<float>(ri));
    std::vector<V3> arc;
    for (int k = 0; k <= 10; ++k) {
      const float a = kPi - (static_cast<float>(k) / 10.0f) * kPi;
      arc.push_back({rx * std::cos(a), ry + 0.004f * std::sin(a), 0.016f * std::sin(a)});
    }
    emit_tube_const(vasc, arc, 0.0026f, 7,
                    (ri % 2 == 0) ? BoneMaterialKind::SystemicArtery : BoneMaterialKind::SystemicVein, 0.92f);
  }
  sk.parts.push_back(std::move(vasc));
  return 680.0f * (1.0f - 0.72f * atr_01);
}

// =================================================================================================
// 4. PANCREATIC ISLET OF LANGERHANS (Beta/Alpha/Delta Cells) & EXOCRINE ACINAR ROSETTES + DUCTS
// =================================================================================================
float build_pancreatic_islet_specimen(ProceduralSkeleton& sk, float beta_loss_01) {
  const float keep_beta = clampf(1.0f - 0.84f * beta_loss_01, 0.14f, 1.0f);

  // Part 1: Endocrine Islet of Langerhans (Golden-lattice Beta core, Crimson Alpha mantle, Aqua Delta cells!)
  auto islet = make_part("FMA16016", "Histology_IsletOfLangerhans", BoneMaterialKind::EndocrineThyroid, 40.0f);
  const int n_beta = std::max(4, static_cast<int>(std::lround(36.0f * keep_beta)));
  // Fibonacci sphere packing for inner Beta cells (insulin)
  for (int i = 0; i < n_beta; ++i) {
    const float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(std::max(1, n_beta));
    const float y = 1.0f - 2.0f * u;
    const float r_ring = std::sqrt(std::max(0.0f, 1.0f - y * y));
    const float th = static_cast<float>(i) * 2.39996323f;
    const float rad = 0.018f + 0.028f * ((i % 3) * 0.5f);
    emit_ellipsoid(islet, {rad * r_ring * std::cos(th), rad * y, rad * r_ring * std::sin(th)},
                   {0.0095f, 0.0090f, 0.0095f}, 10, 12, BoneMaterialKind::EndocrineThymus, 0.92f);
  }
  // Peripheral mantle of Alpha cells (glucagon, 18 cells) & Delta cells (somatostatin, 8 cells)
  for (int i = 0; i < 26; ++i) {
    const float u = (static_cast<float>(i) + 0.5f) / 26.0f;
    const float y = 1.0f - 2.0f * u;
    const float r_ring = std::sqrt(std::max(0.0f, 1.0f - y * y));
    const float th = static_cast<float>(i) * 2.39996323f + 0.7f;
    const float rad = 0.052f;
    const bool is_delta = (i % 3 == 0);
    emit_ellipsoid(islet, {rad * r_ring * std::cos(th), rad * y, rad * r_ring * std::sin(th)},
                   {0.0088f, 0.0085f, 0.0088f}, 10, 12,
                   is_delta ? BoneMaterialKind::VentricularCsf : BoneMaterialKind::EndocrineThyroid, 0.94f);
  }
  sk.parts.push_back(std::move(islet));

  // Part 2: Rich Fenestrated Islet Capillary Glomerulus Network
  auto icap = make_part("FMA16022", "Histology_IsletCapillaryNetwork", BoneMaterialKind::SystemicArtery, 42.0f);
  for (int ci = 0; ci < 5; ++ci) {
    const float ph = static_cast<float>(ci) * 1.26f;
    std::vector<V3> pts;
    for (int k = 0; k <= 16; ++k) {
      const float t = static_cast<float>(k) / 16.0f;
      const float a = -0.35f * kPi + t * 1.70f * kPi;
      pts.push_back({0.062f * std::cos(a + ph), 0.056f * std::sin(a), 0.048f * std::sin(a * 1.5f + ph)});
    }
    emit_tube_const(icap, pts, 0.0032f, 8,
                    (ci < 3) ? BoneMaterialKind::SystemicArtery : BoneMaterialKind::SystemicVein, 0.92f);
  }
  sk.parts.push_back(std::move(icap));

  // Part 3: Flanking Exocrine Pancreatic Acinar Rosettes & Intercalated -> Intralobular Ducts!
  auto exo = make_part("FMA16014", "Histology_ExocrineAciniDucts", BoneMaterialKind::PancreaticParenchyma, 45.0f);
  const std::array<V3, 4> acini_c{{{-0.098f, 0.045f, -0.012f}, {-0.092f, -0.048f, 0.008f},
                                    {0.098f, 0.042f, 0.010f}, {0.092f, -0.046f, -0.010f}}};
  for (const auto& ac : acini_c) {
    for (int p = 0; p < 7; ++p) {
      const float a = static_cast<float>(p) * (2.0f * kPi / 7.0f);
      emit_ellipsoid(exo, ac + V3{0.016f * std::cos(a), 0.016f * std::sin(a), 0.004f * std::sin(2.0f * a)},
                     {0.0105f, 0.0105f, 0.0115f}, 9, 10, BoneMaterialKind::PancreaticParenchyma, 0.88f);
    }
    // Intercalated duct draining acinus lumen into main inferior intralobular duct!
    emit_tube_const(exo, {ac, {ac.x * 0.72f, -0.092f, 0.0f}}, 0.0045f, 8, BoneMaterialKind::PancreaticDuct, 0.94f);
  }
  emit_tube_const(exo, {{-0.118f, -0.092f, 0.0f}, {0.118f, -0.092f, 0.0f}}, 0.0082f, 12,
                  BoneMaterialKind::PancreaticDuct, 0.94f);
  sk.parts.push_back(std::move(exo));
  return keep_beta;
}

// =================================================================================================
// 5. SKELETAL MUSCLE SARCOMERE & NEUROMUSCULAR JUNCTION (Myosin, Actin, Z-Discs, SR/T-Tubules, NMJ)
// =================================================================================================
float build_sarcomere_nmj_specimen(ProceduralSkeleton& sk, float contraction_01) {
  const float c01 = clamp01(contraction_01);
  // Sliding-filament theory: sarcomere shortens from 2.40 um (relaxed) -> 1.72 um (peak contraction)!
  const float sarc_um = 2.40f - 0.68f * c01;
  const float half_z = 0.115f * (sarc_um / 2.40f);  // Z-disc X coordinates at +-half_z
  const float r_myof = 0.056f;

  // Part 1: Zig-Zag Z-Discs & Central M-Line Structural Scaffold
  auto zdisc = make_part("FMA67198", "Histology_SarcomereZDiscsMLine", BoneMaterialKind::DenseTendon, 72.0f);
  for (float sx : {-1.0f, 1.0f}) {
    emit_tube_const(zdisc, {{sx * half_z - 0.004f, -0.018f, 0.0f}, {sx * half_z + 0.004f, -0.018f, 0.0f}},
                    r_myof, 24, BoneMaterialKind::DenseTendon, 0.94f);
  }
  // Central M-line stabilizing myosin lattice at x = 0
  emit_tube_const(zdisc, {{-0.003f, -0.018f, 0.0f}, {0.003f, -0.018f, 0.0f}},
                  r_myof * 0.92f, 20, BoneMaterialKind::CardiacConductionFiber, 0.92f);
  sk.parts.push_back(std::move(zdisc));

  // Part 2: Hexagonal Thick Myosin Filaments (A-band, constant 1.6 um length) + Protruding S1 Cross-Bridge Heads!
  auto myosin = make_part("FMA67196", "Histology_ThickMyosinFilaments", BoneMaterialKind::SkeletalMuscleBelly, 55.0f);
  const float half_a = 0.074f;
  std::vector<V3> m_pos{{0.0f, -0.018f, 0.0f}};
  for (int i = 0; i < 6; ++i) {
    const float a = static_cast<float>(i) * (kPi / 3.0f);
    m_pos.push_back({0.0f, -0.018f + 0.028f * std::sin(a), 0.028f * std::cos(a)});
  }
  for (const auto& mp : m_pos) {
    emit_tube_const(myosin, {{-half_a, mp.y, mp.z}, {half_a, mp.y, mp.z}}, 0.0048f, 10,
                    BoneMaterialKind::SkeletalMuscleBelly, 0.92f);
    // Helical protruding myosin S1 cross-bridge heads along both halves of the A-band
    for (int hi = 0; hi < 8; ++hi) {
      const float hx = (hi < 4) ? (-0.016f - static_cast<float>(hi) * 0.014f)
                                : (0.016f + static_cast<float>(hi - 4) * 0.014f);
      const float ha = static_cast<float>(hi) * 1.15f;
      const V3 head_c{hx, mp.y + 0.0072f * std::sin(ha), mp.z + 0.0072f * std::cos(ha)};
      emit_ellipsoid(myosin, head_c, {0.0032f, 0.0026f, 0.0026f}, 6, 8,
                     BoneMaterialKind::FatiguedStrainedMuscle, 0.94f);
    }
  }
  sk.parts.push_back(std::move(myosin));

  // Part 3: Interdigitating Thin Actin Filaments anchored at +-Z-discs (slide inward as `contraction_01` rises!)
  auto actin = make_part("FMA67197", "Histology_ThinActinFilaments", BoneMaterialKind::VentricularCsf, 35.0f);
  const float actin_len = 0.088f;
  for (int i = 0; i < 12; ++i) {
    const float a = static_cast<float>(i) * (kPi / 6.0f) + (kPi / 12.0f);
    const float rr = (i % 2 == 0) ? 0.0165f : 0.041f;
    const float ay = -0.018f + rr * std::sin(a);
    const float az = rr * std::cos(a);
    // Left half thin filament (`-half_z` -> `-half_z + actin_len`)
    emit_tube_const(actin, {{-half_z, ay, az}, {std::min(-0.003f, -half_z + actin_len), ay, az}},
                    0.0022f, 7, BoneMaterialKind::VentricularCsf, 0.95f);
    // Right half thin filament (`+half_z` -> `+half_z - actin_len`)
    emit_tube_const(actin, {{half_z, ay, az}, {std::max(0.003f, half_z - actin_len), ay, az}},
                    0.0022f, 7, BoneMaterialKind::VentricularCsf, 0.95f);
  }
  sk.parts.push_back(std::move(actin));

  // Part 4: Fenestrated Sarcoplasmic Reticulum & Transverse T-Tubule Triads wrapping A-I junctions!
  auto sr = make_part("FMA67210", "Histology_SarcoplasmicReticulumTTubules", BoneMaterialKind::AdrenalGland, 30.0f);
  for (float sx : {-1.0f, 1.0f}) {
    const float tx = sx * (half_a * 0.85f);
    std::vector<V3> t_ring;
    for (int k = 0; k <= 24; ++k) {
      // Leave anterior cutaway arc open (`a in [-0.35*pi .. +0.35*pi]`) so myosin/actin stay unobstructed!
      const float a = 0.42f * kPi + (static_cast<float>(k) / 24.0f) * 1.16f * kPi;
      t_ring.push_back({tx, -0.018f + (r_myof + 0.008f) * std::sin(a), (r_myof + 0.008f) * std::cos(a)});
    }
    emit_tube_const(sr, t_ring, 0.0042f, 8, BoneMaterialKind::AdrenalGland, 0.92f);
  }
  sk.parts.push_back(std::move(sr));

  // Part 5: Motor Axon Terminal, Folded Neuromuscular End-Plate & Acetylcholine Synaptic Vesicles!
  auto nmj = make_part("FMA67450", "Histology_NeuromuscularJunction", BoneMaterialKind::PeripheralNerve, 34.0f);
  // Descending myelinated motor axon + flared presynaptic bouton hovering above sarcolemma
  emit_tube_const(nmj, {{-0.022f, 0.118f, 0.0f}, {-0.008f, 0.088f, 0.0f}, {0.0f, 0.068f, 0.0f}},
                  0.0115f, 12, BoneMaterialKind::PeripheralNerve, 0.94f);
  emit_ellipsoid(nmj, {0.0f, 0.062f, 0.0f}, {0.036f, 0.016f, 0.024f}, 14, 18,
                 BoneMaterialKind::AutonomicGanglion, 0.94f, true, 0.25f);
  // Synaptic acetylcholine vesicles docked at active zone!
  for (int vi = 0; vi < 9; ++vi) {
    const float vx = -0.022f + static_cast<float>(vi) * 0.0055f;
    const float vz = (vi % 2 == 0) ? 0.004f : -0.005f;
    emit_ellipsoid(nmj, {vx, 0.050f, vz}, {0.0032f, 0.0032f, 0.0032f}, 7, 8,
                   BoneMaterialKind::LymphaticVessel, 0.98f);
  }
  // Folded postsynaptic motor end-plate cushion atop myofibril
  emit_box(nmj, {0.0f, 0.041f, 0.0f}, {0.040f, 0.0042f, 0.026f}, BoneMaterialKind::SkeletalMuscleBelly, 0.86f);
  sk.parts.push_back(std::move(nmj));

  return sarc_um;
}

}  // namespace

bool parse_histology_specimen_kind(std::string_view name, HistologySpecimenKind& out) noexcept {
  std::string s;
  s.reserve(name.size());
  for (char c : name) {
    if (c >= 'A' && c <= 'Z') s.push_back(static_cast<char>(c - 'A' + 'a'));
    else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') s.push_back(c);
  }
  if (s == "nephron" || s == "renal_nephron" || s == "glomerulus" || s == "kidney_nephron") {
    out = HistologySpecimenKind::RenalNephron; return true;
  }
  if (s == "lobule" || s == "hepatic_lobule" || s == "liver_lobule") {
    out = HistologySpecimenKind::HepaticLobule; return true;
  }
  if (s == "villus" || s == "intestinal_villus" || s == "crypt" || s == "duodenal_villus") {
    out = HistologySpecimenKind::IntestinalVillus; return true;
  }
  if (s == "islet" || s == "pancreatic_islet" || s == "langerhans") {
    out = HistologySpecimenKind::PancreaticIslet; return true;
  }
  if (s == "sarcomere" || s == "nmj" || s == "sarcomere_nmj" || s == "myofibril") {
    out = HistologySpecimenKind::SarcomereNmj; return true;
  }
  return false;
}

const char* histology_specimen_name(HistologySpecimenKind kind) noexcept {
  switch (kind) {
    case HistologySpecimenKind::RenalNephron: return "RenalNephron";
    case HistologySpecimenKind::HepaticLobule: return "HepaticLobule";
    case HistologySpecimenKind::IntestinalVillus: return "IntestinalVillus";
    case HistologySpecimenKind::PancreaticIslet: return "PancreaticIslet";
    case HistologySpecimenKind::SarcomereNmj: return "SarcomereNmj";
  }
  return "RenalNephron";
}

HistologySpecimenResult build_histology_specimen(
    const BodyGenome& genome,
    const HistologyBuildOptions& opt) {
  HistologySpecimenResult res{};
  res.kind = opt.kind;

  // Couple optional 55-disease systemic stack mechanistically into micro-histology remodeling!
  float stea = clamp01(opt.steatosis_01);
  float fib  = clamp01(opt.fibrosis_01);
  float atr  = clamp01(opt.villous_atrophy_01);
  float blos = clamp01(opt.beta_cell_loss_01);
  if (opt.disease_stack != nullptr && opt.disease_stack->count > 0u) {
    const auto panel = physiology::evaluate_disease_panel(genome, *opt.disease_stack);
    stea = std::max(stea, clamp01((panel.liver_fat_pct - 5.0f) / 35.0f));
    if (panel.child_pugh_points > 5) fib = std::max(fib, clamp01(static_cast<float>(panel.child_pugh_points - 5) / 8.0f));
    if (panel.ckd_g_stage >= 3) fib = std::max(fib, clamp01(static_cast<float>(panel.ckd_g_stage - 2) / 3.0f));
    if (panel.marsh_villous_grade > 0) atr = std::max(atr, clamp01(static_cast<float>(panel.marsh_villous_grade) / 3.0f));
    for (uint8_t i = 0; i < opt.disease_stack->count && i < physiology::kMaxSystemicDiseases; ++i) {
      if (opt.disease_stack->items[i].kind == physiology::SystemicDiseaseKind::Type1Diabetes) {
        blos = std::max(blos, clamp01(opt.disease_stack->items[i].severity_01));
      }
    }
  }

  switch (opt.kind) {
    case HistologySpecimenKind::RenalNephron:
      res.biological_span_um = 1800.0f;
      build_renal_nephron_specimen(res.specimen, opt, fib);
      break;
    case HistologySpecimenKind::HepaticLobule:
      res.biological_span_um = 1200.0f;
      build_hepatic_lobule_specimen(res.specimen, opt, stea, fib);
      break;
    case HistologySpecimenKind::IntestinalVillus:
      res.biological_span_um = 900.0f;
      res.effective_villus_height_um = build_intestinal_villus_specimen(res.specimen, opt, atr);
      break;
    case HistologySpecimenKind::PancreaticIslet:
      res.biological_span_um = 450.0f;
      res.surviving_beta_fraction = build_pancreatic_islet_specimen(res.specimen, blos);
      break;
    case HistologySpecimenKind::SarcomereNmj:
      res.biological_span_um = 3.2f;
      res.effective_sarcomere_um = build_sarcomere_nmj_specimen(res.specimen, opt.contraction_01);
      break;
  }

  res.layers_built = res.specimen.parts.size();
  for (const auto& pt : res.specimen.parts) {
    res.total_vertices += pt.positions.size() / 3u;
    res.total_triangles += pt.indices.size() / 3u;
    for (float c : pt.positions) if (!std::isfinite(c)) ++res.non_finite_verts;
    for (float c : pt.normals) if (!std::isfinite(c)) ++res.non_finite_verts;
  }
  return res;
}

}  // namespace bs::anatomy
